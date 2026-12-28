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
from .calibrate import _grader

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
    _log=None,
) -> dict[str, dict[str, list[int]]]:
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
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


def _scorer_hashes(log) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for s in log.samples or []:
        for mode, sc in (s.scores or {}).items():
            digest = (getattr(sc, "metadata", None) or {}).get("hash")
            if isinstance(digest, str) and digest:
                out[mode].add(digest)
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
    _log_a=None,
    _log_b=None,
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
        loaded_a = _log_a if _log_a is not None else atif.read_local_eval_log(Path(log_a))
        loaded_b = loaded_a
    else:
        src_b = log_b
        label_a = group_a or Path(log_a).name
        label_b = group_b or Path(log_b).name
        loaded_a = _log_a if _log_a is not None else atif.read_local_eval_log(Path(log_a))
        loaded_b = _log_b if _log_b is not None else atif.read_local_eval_log(Path(src_b))

    data_a = _extract_by_mode(Path(log_a), by=by, group_filter=group_a, given=given, _log=loaded_a)
    data_b = _extract_by_mode(Path(src_b), by=by, group_filter=group_b, given=given, _log=loaded_b)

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

    hashes_a, hashes_b = _scorer_hashes(loaded_a), _scorer_hashes(loaded_b)
    warnings = [f"{m}: the two logs were scored by different versions of this scorer"
                for m in modes if m in hashes_a and m in hashes_b and hashes_a[m] != hashes_b[m]]
    if _grader(loaded_a) != _grader(loaded_b):
        warnings.append(f"judge models differ: A={_grader(loaded_a)} B={_grader(loaded_b)}")

    return {
        "warnings": warnings,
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
    lines.extend(f"warning: {w}" for w in doc.get("warnings", []))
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


def _validate_drop(name: str, value: object) -> float:
    if not stats._is_prob(value):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")
    return float(value)


def _sample_key_sort(key: tuple[str, object]) -> tuple[str, int, int, int, str]:
    sid, epoch = key
    if epoch is None:
        return (sid, 0, 0, 0, "")
    if isinstance(epoch, int) and not isinstance(epoch, bool):
        return (sid, 1, 0, epoch, "")
    return (sid, 1, 1, 0, str(epoch))


def distill_check(
    log_judge: Path | str,
    log_code: Path | str,
    *,
    split: str = "dev",
    max_tpr_drop: float = 0.05,
    max_tnr_drop: float = 0.05,
) -> list[dict]:
    """Verify whether deterministic code checks match or beat an LLM judge on labeled runs."""
    max_tpr_drop = _validate_drop("max_tpr_drop", max_tpr_drop)
    max_tnr_drop = _validate_drop("max_tnr_drop", max_tnr_drop)

    lj = atif.read_local_eval_log(log_judge)
    lc = atif.read_local_eval_log(log_code)

    j_map: dict[str, dict[tuple[str, object], tuple[int, str | None]]] = defaultdict(dict)
    c_map: dict[str, dict[tuple[str, object], tuple[int, str | None]]] = defaultdict(dict)
    for log_name, log_obj, target_map in (("judge", lj, j_map), ("code", lc, c_map)):
        for s in log_obj.samples or []:
            key = (str(s.id), getattr(s, "epoch", None))
            for m, sc in (s.scores or {}).items():
                md = sc.metadata or {}
                if split != "all" and md.get("split") != split:
                    continue
                if key in target_map[m]:
                    raise ValueError(f"duplicate sample key {key!r} for mode {m!r} in {log_name} log")
                target_map[m][key] = (1 if sc.value == 1 else 0, md.get("label"))

    rows: list[dict] = []
    for mode in sorted(set(j_map) & set(c_map)):
        shared_keys = sorted(set(j_map[mode]) & set(c_map[mode]), key=_sample_key_sort)
        if not shared_keys:
            continue
        has_multi_epoch = len({k[0] for k in shared_keys}) < len(shared_keys)
        agree = 0
        j_tp = j_fn = j_tn = j_fp = 0
        c_tp = c_fn = c_tn = c_fp = 0
        code_better: list[str] = []
        judge_better: list[str] = []
        unlabeled_disagree: list[str] = []
        for key in shared_keys:
            jv, jlbl = j_map[mode][key]
            cv, clbl = c_map[mode][key]
            if jlbl is not None and clbl is not None and jlbl != clbl:
                raise ValueError(
                    f"conflicting labels for mode {mode!r} sample {key!r}: judge={jlbl!r}, code={clbl!r}"
                )
            lbl = clbl if clbl is not None else jlbl
            if lbl == "fail":
                j_tp += jv
                j_fn += 1 - jv
                c_tp += cv
                c_fn += 1 - cv
            elif lbl == "pass":
                j_fp += jv
                j_tn += 1 - jv
                c_fp += cv
                c_tn += 1 - cv
            if jv == cv:
                agree += 1
                continue
            disp = f"{key[0]}@epoch{key[1]}" if (has_multi_epoch and key[1] is not None) else key[0]
            if lbl == "fail":
                (code_better if cv == 1 else judge_better).append(disp)
            elif lbl == "pass":
                (code_better if cv == 0 else judge_better).append(disp)
            else:
                unlabeled_disagree.append(disp)

        n_pos = j_tp + j_fn
        n_neg = j_tn + j_fp
        jtpr = (j_tp / n_pos) if n_pos else None
        jtnr = (j_tn / n_neg) if n_neg else None
        ctpr = (c_tp / n_pos) if n_pos else None
        ctnr = (c_tn / n_neg) if n_neg else None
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
                "n_shared": len(shared_keys),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "agreement": agree / len(shared_keys),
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
        f"{'mode':<28} {'n':>4} {'pos/neg':>8} {'agree':>6} {'J(TPR/TNR)':>13} {'C(TPR/TNR)':>13} {'code+':>6} {'jdg+':>5}  verdict"
    ]
    fmt_p = lambda a, b: "n/a" if (a is None or b is None) else f"{a:.2f}/{b:.2f}"
    for r in rows:
        lines.append(
            f"{r['mode']:<28} {r['n_shared']:>4} {str(r['n_pos']) + '/' + str(r['n_neg']):>8} {r['agreement']:>6.3f} "
            f"{fmt_p(r['judge_tpr'], r['judge_tnr']):>13} {fmt_p(r['code_tpr'], r['code_tnr']):>13} "
            f"{len(r['code_right_judge_wrong']):>6} {len(r['judge_right_code_wrong']):>5}  {r['verdict']}"
        )
    return "\n".join(lines)
