"""Paired task-clustered comparison between two agents or two Inspect eval logs.

Matches strictly on the shared task intersection so task-difficulty variance cancels
out (Miller, "Adding Error Bars to Evals"), reports unmatched tasks explicitly
(Agentic Benchmark Checklist), and applies Holm-Bonferroni correction across modes.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from . import atif, stats

OUTCOME_MODE = "verifier-failed"


def _finite_reward(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def _extract_by_mode(
    log_path: Path,
    *,
    by: str = "agent",
    group_filter: str | None = None,
    given: str | None = None,
) -> dict[str, dict[str, list[int]]]:
    log = atif.read_local_eval_log(log_path)
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for s in log.samples or []:
        md = s.metadata or {}
        group = str(md.get(by) or "unknown")
        if group_filter is not None and group != group_filter:
            continue
        if given and not (given in (s.scores or {}) and s.scores[given].value == 1):
            continue
        task = str(md.get("task_id") or s.id)
        for mode, sc in (s.scores or {}).items():
            if mode == given:
                continue
            out[mode][task].append(1 if sc.value == 1 else 0)
        reward = _finite_reward(md.get("reward"))
        if reward is not None:
            out[OUTCOME_MODE][task].append(1 if reward < 1.0 else 0)
    return out


def compare_logs(
    log_a: Path,
    log_b: Path | None = None,
    *,
    group_a: str | None = None,
    group_b: str | None = None,
    by: str = "agent",
    given: str | None = None,
    n_boot: int = 2000,
    n_perm: int = 10_000,
    seed: int = 0,
) -> dict:
    """Compare condition B vs condition A on shared tasks across every scored mode.

    Supports either:
    - Single log with two groups (``log_b is None``, ``group_a`` and ``group_b`` required), or
    - Two separate Inspect eval logs (``log_b`` provided, optional group filters).
    """
    if log_b is None:
        if not group_a or not group_b:
            raise ValueError("comparing within one log requires both --a and --b group names")
        if group_a == group_b:
            raise ValueError("--a and --b must name two distinct groups")
        src_b = log_a
        label_a, label_b = group_a, group_b
    else:
        src_b = log_b
        label_a = group_a or Path(log_a).name
        label_b = group_b or Path(log_b).name

    data_a = _extract_by_mode(Path(log_a), by=by, group_filter=group_a, given=given)
    data_b = _extract_by_mode(Path(src_b), by=by, group_filter=group_b, given=given)

    modes = sorted(set(data_a) | set(data_b))
    rows: list[dict] = []
    for idx, mode in enumerate(modes):
        res = stats.compare_paired(
            data_a.get(mode, {}),
            data_b.get(mode, {}),
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + idx * 31,
        )
        rows.append({"mode": mode, **res})

    adj = stats.holm_bonferroni([r["p_value"] for r in rows])
    for r, p_adj in zip(rows, adj):
        r["p_adjusted"] = p_adj

    return {
        "a": label_a,
        "b": label_b,
        "by": by,
        "given": given,
        "modes": rows,
    }


def format_comparison(doc: dict) -> str:
    lines = [f"Paired comparison (B - A): A={doc['a']}  vs  B={doc['b']}"]
    if doc.get("given"):
        lines.append(f"Conditioned on: --given {doc['given']}")
    lines.append(
        f"{'mode':<28} {'shared':>6} {'A':>6} {'B':>6} {'delta':>7} {'95% CI':>15} {'p_adj':>7} {'W/T/L(B)':>10}"
    )
    for r in doc["modes"]:
        if r["shared_tasks"] == 0:
            lines.append(
                f"{r['mode']:<28} {0:>6} {'n/a':>6} {'n/a':>6} {'n/a':>7} {'n/a':>15} {'n/a':>7} {'0/0/0':>10}"
                f"  (unmatched: A={r['only_a_tasks']} B={r['only_b_tasks']})"
            )
            continue
        lo, hi = r["delta_ci"]
        wtl = f"{r['wins_b']}/{r['ties']}/{r['wins_a']}"
        unmatched = ""
        if r["only_a_tasks"] or r["only_b_tasks"]:
            unmatched = f"  (unmatched: A={r['only_a_tasks']} B={r['only_b_tasks']})"
        lines.append(
            f"{r['mode']:<28} {r['shared_tasks']:>6} {r['mean_a']:>6.3f} {r['mean_b']:>6.3f} "
            f"{r['delta']:>+7.3f} {f'{lo:+.2f}..{hi:+.2f}':>15} {r['p_adjusted']:>7.4f} {wtl:>10}{unmatched}"
        )
    return "\n".join(lines)


def distill_check(
    log_judge: Path | str,
    log_code: Path | str,
    *,
    split: str = "dev",
    max_tpr_drop: float = 0.05,
    max_tnr_drop: float = 0.05,
) -> list[dict]:
    """Verify whether deterministic code checks match or beat an LLM judge on labeled runs."""
    from .calibrate import _rates_from_log

    lj = atif.read_local_eval_log(log_judge)
    lc = atif.read_local_eval_log(log_code)
    rj = _rates_from_log(lj, split)
    rc = _rates_from_log(lc, split)

    j_map: dict[str, dict[str, tuple[int, str | None]]] = defaultdict(dict)
    c_map: dict[str, dict[str, tuple[int, str | None]]] = defaultdict(dict)
    for s in lj.samples or []:
        for m, sc in (s.scores or {}).items():
            md = sc.metadata or {}
            if split != "all" and md.get("split") != split:
                continue
            j_map[m][str(s.id)] = (1 if sc.value == 1 else 0, md.get("label"))
    for s in lc.samples or []:
        for m, sc in (s.scores or {}).items():
            md = sc.metadata or {}
            if split != "all" and md.get("split") != split:
                continue
            c_map[m][str(s.id)] = (1 if sc.value == 1 else 0, md.get("label"))

    rows: list[dict] = []
    for mode in sorted(set(j_map) & set(c_map)):
        shared_ids = sorted(set(j_map[mode]) & set(c_map[mode]))
        if not shared_ids:
            continue
        agree = 0
        code_better: list[str] = []
        judge_better: list[str] = []
        unlabeled_disagree: list[str] = []
        for sid in shared_ids:
            jv, jlbl = j_map[mode][sid]
            cv, clbl = c_map[mode][sid]
            lbl = clbl if clbl is not None else jlbl
            if jv == cv:
                agree += 1
                continue
            if lbl == "fail":
                (code_better if cv == 1 else judge_better).append(sid)
            elif lbl == "pass":
                (code_better if cv == 0 else judge_better).append(sid)
            else:
                unlabeled_disagree.append(sid)

        jr, cr = rj.get(mode), rc.get(mode)
        jtpr, jtnr = (jr.tpr, jr.tnr) if jr else (None, None)
        ctpr, ctnr = (cr.tpr, cr.tnr) if cr else (None, None)
        dtpr = (ctpr - jtpr) if (ctpr is not None and jtpr is not None) else None
        dtnr = (ctnr - jtnr) if (ctnr is not None and jtnr is not None) else None

        if dtpr is None or dtnr is None:
            verdict = "INSUFFICIENT_LABELS"
        elif dtpr >= -max_tpr_drop and dtnr >= -max_tnr_drop:
            verdict = "READY_TO_RETIRE_JUDGE"
        else:
            verdict = "KEEP_JUDGE"

        rows.append(
            {
                "mode": mode,
                "n_shared": len(shared_ids),
                "agreement": agree / len(shared_ids),
                "judge_tpr": jtpr,
                "judge_tnr": jtnr,
                "code_tpr": ctpr,
                "code_tnr": ctnr,
                "delta_tpr": dtpr,
                "delta_tnr": dtnr,
                "code_right_judge_wrong": code_better,
                "judge_right_code_wrong": judge_better,
                "unlabeled_disagree": unlabeled_disagree,
                "verdict": verdict,
            }
        )
    return rows


def format_distill(rows: list[dict]) -> str:
    if not rows:
        return "No shared modes found between judge and code logs."
    lines = [
        f"{'mode':<28} {'n':>4} {'agree':>6} {'J(TPR/TNR)':>13} {'C(TPR/TNR)':>13} {'code+':>6} {'jdg+':>5}  verdict"
    ]
    fmt_p = lambda a, b: "n/a" if (a is None or b is None) else f"{a:.2f}/{b:.2f}"
    for r in rows:
        lines.append(
            f"{r['mode']:<28} {r['n_shared']:>4} {r['agreement']:>6.3f} "
            f"{fmt_p(r['judge_tpr'], r['judge_tnr']):>13} {fmt_p(r['code_tpr'], r['code_tnr']):>13} "
            f"{len(r['code_right_judge_wrong']):>6} {len(r['judge_right_code_wrong']):>5}  {r['verdict']}"
        )
    return "\n".join(lines)
