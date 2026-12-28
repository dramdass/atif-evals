"""Failure-mode rates per agent from an Inspect log, with confidence intervals and outcome filters.

Each sample's metadata carries its agent, task and verifier reward (see convert --from harbor-job).
Intervals come from a bootstrap that resamples tasks, since runs of one task aren't independent.
When calibration.json matches, corrected rates include dual-uncertainty confidence intervals
(Lee et al., 2026) combining task-clustered evaluation variance and calibration TPR/TNR variance.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from . import atif, stats
from .calibrate import _grader, _record_hash, calibration_for, corrected

OUTCOME_MODE = "verifier-failed"


def _finite_reward(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def _ci(flags_by_task: dict[str, list[int]], n_boot: int, seed: int) -> tuple[float, float]:
    return stats.clustered_bootstrap_ci(flags_by_task, n_boot=n_boot, seed=seed)


def breakdown(log_path, calibration: Path | None = None, by: str = "agent", outcome: str = "all",
              given: str | None = None, n_boot: int = 1000, seed: int = 0, *, _log=None) -> list[dict]:
    """Rates per group and mode. outcome keeps only runs the verifier failed or passed; given keeps
    only runs where that mode was flagged, so rates read as "of the runs that did <given>"."""
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
    cal = None
    if calibration is not None:
        try:
            cal = atif.loads_strict_json(atif.read_regular_bytes(calibration))
        except atif.AtifError as exc:
            if not isinstance(exc.__cause__, FileNotFoundError):
                raise
    grader = _grader(log)
    flags: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    hashes: dict[str, str | None] = {}
    descriptions: dict[str, str | None] = {}
    for s in log.samples or []:
        md = s.metadata or {}
        reward = _finite_reward(md.get("reward"))
        failed = None if reward is None else reward < 1
        if outcome != "all" and (failed is None or failed != (outcome == "failed")):
            continue
        if given and not (given in (s.scores or {}) and s.scores[given].value == 1):
            continue
        group, task = str(md.get(by) or "unknown"), str(md.get("task_id") or s.id)
        for mode, sc in (s.scores or {}).items():
            if mode == given:
                continue
            flags[(group, mode)][task].append(1 if sc.value == 1 else 0)
            _record_hash(hashes, mode, sc)
            _record_hash(descriptions, mode, sc, "description_hash")
        if outcome == "all" and failed is not None:
            flags[(group, OUTCOME_MODE)][task].append(int(failed))
    rows = []
    for (group, mode), by_task in sorted(flags.items()):
        n = sum(len(v) for v in by_task.values())
        rate = sum(sum(v) for v in by_task.values()) / n
        corr, corr_ci, dual, note = None, None, False, ""
        if cal is not None and mode != OUTCOME_MODE:
            c, note = calibration_for(cal, mode, hashes.get(mode), grader, descriptions.get(mode))
            if c is not None:
                corr = corrected(rate, c.get("tpr"), c.get("tnr"))
                rg = stats.rogan_gladen_ci(
                    rate,
                    c.get("tpr"),
                    c.get("tnr"),
                    n_eval=n,
                    n_pos=c.get("n_pos"),
                    n_neg=c.get("n_neg"),
                    eval_variance=stats.clustered_rate_variance(by_task),
                )
                if rg is not None:
                    corr_ci = rg["ci"]
                    dual = rg["dual_uncertainty"]
        rows.append({
            "group": group,
            "mode": mode,
            "n": n,
            "tasks": len(by_task),
            "rate": rate,
            "ci": _ci(by_task, n_boot, seed),
            "corrected": corr,
            "corrected_ci": corr_ci,
            "dual_uncertainty": dual,
            "note": note,
        })
    return rows


def reliability_by_group(log_path, by: str = "agent", n_boot: int = 1000, seed: int = 0, *, _log=None) -> dict[str, dict]:
    """Compute multi-trial pass@k, pass^k, and task consistency per group from an Inspect log."""
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
    passes: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for s in log.samples or []:
        md = s.metadata or {}
        reward = _finite_reward(md.get("reward"))
        if reward is None:
            continue
        group = str(md.get(by) or "unknown")
        task = str(md.get("task_id") or s.id)
        passes[group][task].append(1 if reward >= 1.0 else 0)
    return {
        group: stats.reliability_summary(by_task, n_boot=n_boot, seed=seed)
        for group, by_task in sorted(passes.items())
    }


def format_rows(rows: list[dict]) -> str:
    has_corr_ci = any(r.get("corrected_ci") is not None for r in rows)
    if has_corr_ci:
        lines = [f"{'group':<34} {'mode':<32} {'n':>5} {'rate':>6} {'95% CI':>13} {'corrected':>9} {'corr 95% CI':>13}"]
    else:
        lines = [f"{'group':<34} {'mode':<32} {'n':>5} {'rate':>6} {'95% CI':>13} {'corrected':>9}"]
    for r in rows:
        lo, hi = r["ci"]
        corr = "" if r["corrected"] is None else f"{r['corrected']:.3f}"
        if has_corr_ci:
            cci = r.get("corrected_ci")
            cci_s = "" if cci is None else f"{cci[0]:.2f}-{cci[1]:.2f}"
            lines.append(
                f"{r['group']:<34} {r['mode']:<32} {r['n']:>5} {r['rate']:>6.3f} "
                f"{f'{lo:.2f}-{hi:.2f}':>13} {corr:>9} {cci_s:>13} {r['note']}".rstrip()
            )
        else:
            lines.append(
                f"{r['group']:<34} {r['mode']:<32} {r['n']:>5} {r['rate']:>6.3f} "
                f"{f'{lo:.2f}-{hi:.2f}':>13} {corr:>9} {r['note']}".rstrip()
            )
    return "\n".join(lines)


def format_reliability(by_group: dict[str, dict]) -> str:
    if not by_group:
        return "No verifier rewards found in log."
    lines = ["Multi-trial reliability (pass@k = at least 1 of k passes; pass^k = all k pass):"]
    for group, rel in by_group.items():
        lo, hi = rel["pooled_pass_ci"]
        c = rel["consistency"]
        parts = []
        for k in sorted(rel["pass_at_k"], key=int):
            pa = rel["pass_at_k"][k]
            pp = rel["pass_pow_k"][k]
            parts.append(f"pass@{k}={pa['rate']:.3f} pass^{k}={pp['rate']:.3f}")
        lines.append(
            f"  {group:<30} tasks={rel['tasks']:>3} runs={rel['runs']:>4} "
            f"pass={rel['pooled_pass_rate']:.3f} ({lo:.2f}-{hi:.2f})  "
            f"always/flaky/fail={c['always_pass']}/{c['flaky']}/{c['always_fail']}  "
            + "  ".join(parts)
        )
        lines.extend(f"    warning: {w}" for w in rel.get("warnings", []))
    return "\n".join(lines)


def coverage(
    log_path,
    *,
    by: str = "agent",
    ignore_modes: tuple[str, ...] = ("declared-done",),
    _log=None,
) -> list[dict]:
    """Failure-mode coverage: share of verifier-failed runs explained by at least one failure mode."""
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
    ignored = set(ignore_modes)
    buckets: dict[str, dict] = {}
    for s in log.samples or []:
        md = s.metadata or {}
        reward = _finite_reward(md.get("reward"))
        if reward is None:
            continue
        group = str(md.get(by) or "unknown")
        b = buckets.setdefault(group, {"total": 0, "failed": 0, "explained": 0, "unexplained_ids": []})
        b["total"] += 1
        if reward < 1:
            b["failed"] += 1
            fired = [m for m, sc in (s.scores or {}).items() if m not in ignored and sc.value == 1]
            if fired:
                b["explained"] += 1
            else:
                b["unexplained_ids"].append(str(s.id))
    rows = []
    for group, b in sorted(buckets.items()):
        failed = b["failed"]
        rows.append(
            {
                "group": group,
                "total": b["total"],
                "failed": failed,
                "explained": b["explained"],
                "unexplained": failed - b["explained"],
                "coverage": (b["explained"] / failed) if failed else None,
                "unexplained_ids": sorted(b["unexplained_ids"]),
            }
        )
    return rows


def format_coverage(rows: list[dict]) -> str:
    lines = [f"{'group':<34} {'runs':>5} {'failed':>6} {'explained':>9} {'unexplained':>11} {'coverage':>9}"]
    for r in rows:
        cov = "n/a" if r["coverage"] is None else f"{r['coverage']*100:6.1f}%"
        lines.append(
            f"{r['group']:<34} {r['total']:>5} {r['failed']:>6} {r['explained']:>9} {r['unexplained']:>11} {cov:>9}"
        )
    return "\n".join(lines)


def lift(log_path, *, by: str = "agent", ignore_modes: tuple[str, ...] = (), _log=None) -> list[dict]:
    """Conditional failure lift: P(verifier-failed | mode) vs P(verifier-failed | not mode)."""
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
    ignored = set(ignore_modes)
    grouped: dict[str, list[tuple[int, dict[str, int]]]] = defaultdict(list)
    modes_seen: dict[str, set[str]] = defaultdict(set)
    for s in log.samples or []:
        md = s.metadata or {}
        reward = _finite_reward(md.get("reward"))
        if reward is None:
            continue
        group = str(md.get(by) or "unknown")
        failed = 1 if reward < 1 else 0
        sc_map = {m: (1 if sc.value == 1 else 0) for m, sc in (s.scores or {}).items() if m not in ignored}
        grouped[group].append((failed, sc_map))
        modes_seen[group].update(sc_map.keys())
    rows = []
    for group in sorted(grouped):
        items = grouped[group]
        for mode in sorted(modes_seen[group]):
            flagged = [f for f, m in items if m.get(mode) == 1]
            clean = [f for f, m in items if m.get(mode) == 0]
            scored_n = len(flagged) + len(clean)
            if scored_n == 0:
                continue
            base_rate = (sum(flagged) + sum(clean)) / scored_n
            p_flag = (sum(flagged) / len(flagged)) if flagged else None
            p_clean = (sum(clean) / len(clean)) if clean else None
            lift_val = (p_flag / base_rate) if (p_flag is not None and base_rate > 0) else None
            rd = (p_flag - p_clean) if (p_flag is not None and p_clean is not None) else None
            if (lift_val is not None and lift_val >= 1.5) or (rd is not None and rd >= 0.25):
                signal = "high-leverage"
            elif len(flagged) >= 3 and rd is not None and abs(rd) < 0.05:
                signal = "vanity?"
            else:
                signal = "moderate"
            rows.append(
                {
                    "group": group,
                    "mode": mode,
                    "n": scored_n,
                    "n_flagged": len(flagged),
                    "base_fail_rate": base_rate,
                    "p_fail_given_mode": p_flag,
                    "p_fail_given_clean": p_clean,
                    "lift": lift_val,
                    "risk_diff": rd,
                    "signal": signal,
                }
            )
    return rows


def format_lift(rows: list[dict]) -> str:
    lines = [
        f"{'group':<28} {'mode':<28} {'flag':>4} {'P(F|M)':>7} {'P(F|~M)':>8} {'lift':>6} {'diff':>7}  signal"
    ]
    fmt_p = lambda x: "   n/a" if x is None else f"{x:7.3f}"
    fmt_l = lambda x: "  n/a" if x is None else f"{x:5.2f}x"
    fmt_d = lambda x: "    n/a" if x is None else f"{x:+7.3f}"
    for r in rows:
        lines.append(
            f"{r['group']:<28} {r['mode']:<28} {r['n_flagged']:>4} "
            f"{fmt_p(r['p_fail_given_mode']):>7} {fmt_p(r['p_fail_given_clean']):>8} "
            f"{fmt_l(r['lift']):>6} {fmt_d(r['risk_diff']):>7}  {r['signal']}"
        )
    return "\n".join(lines)
