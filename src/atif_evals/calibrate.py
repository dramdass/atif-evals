"""Measure scorers against labels, and correct observed failure rates for scorer error."""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import __version__, atif, stats
from .review.security import write_private_json


@dataclass
class ModeRates:
    tp: int = 0
    fn: int = 0
    tn: int = 0
    fp: int = 0
    tpr: float | None = None
    tnr: float | None = None
    tpr_ci: tuple[float, float] | None = None
    tnr_ci: tuple[float, float] | None = None
    youden_j: float | None = None
    kappa: float | None = None
    mcc: float | None = None
    n_pos_tasks: int = 0
    n_neg_tasks: int = 0


def _grader(log) -> str | None:
    roles = getattr(log.eval, "model_roles", None) or {}
    g = roles.get("grader")
    return getattr(g, "model", None) if g is not None else None


def _record_hash(hashes: dict[str, str | None], mode: str, sc) -> None:
    raw = (sc.metadata or {}).get("hash")
    digest = raw if isinstance(raw, str) and raw else None
    if mode in hashes:
        if hashes[mode] != digest:
            hashes[mode] = None
    else:
        hashes[mode] = digest


def _scores_from_log(log):
    for s in log.samples or []:
        for name, sc in (s.scores or {}).items():
            yield log, s, name, sc


def _scores(log_path):
    log = atif.read_local_eval_log(log_path)
    yield from _scores_from_log(log)


def _rates_from_log(log, split: str) -> dict[str, ModeRates]:
    out: dict[str, ModeRates] = {}
    pos_tasks: dict[str, set[str]] = defaultdict(set)
    neg_tasks: dict[str, set[str]] = defaultdict(set)
    for _, sample, name, sc in _scores_from_log(log):
        md = sc.metadata or {}
        if split != "all" and md.get("split") != split:
            continue
        r = out.setdefault(name, ModeRates())
        label, flagged = md.get("label"), sc.value == 1
        s_md = getattr(sample, "metadata", None) or {}
        task = str(s_md.get("task_id") or getattr(sample, "id", ""))
        if label == "fail":
            r.tp, r.fn = r.tp + flagged, r.fn + (not flagged)
            pos_tasks[name].add(task)
        elif label == "pass":
            r.fp, r.tn = r.fp + flagged, r.tn + (not flagged)
            neg_tasks[name].add(task)
    for name, r in out.items():
        n_pos = r.tp + r.fn
        n_neg = r.tn + r.fp
        r.tpr = r.tp / n_pos if n_pos else None
        r.tnr = r.tn / n_neg if n_neg else None
        r.tpr_ci = stats.wilson_ci(r.tp, n_pos) if n_pos else None
        r.tnr_ci = stats.wilson_ci(r.tn, n_neg) if n_neg else None
        r.youden_j = stats.youden_j(r.tpr, r.tnr)
        r.kappa = stats.cohens_kappa(r.tp, r.fn, r.tn, r.fp)
        r.mcc = stats.mcc(r.tp, r.fn, r.tn, r.fp)
        r.n_pos_tasks = len(pos_tasks[name])
        r.n_neg_tasks = len(neg_tasks[name])
    return out


def rates(log_path, split: str) -> dict[str, ModeRates]:
    return _rates_from_log(atif.read_local_eval_log(log_path), split)


def corrected(observed: float, tpr: float | None, tnr: float | None) -> float | None:
    if tpr is None or tnr is None or tpr + tnr <= 1:
        return None
    return min(1.0, max(0.0, (observed + tnr - 1) / (tpr + tnr - 1)))


def calibrate(log_path, base: Path, split: str) -> dict[str, ModeRates]:
    log = atif.read_local_eval_log(log_path)
    r = _rates_from_log(log, split)
    if split == "test" and not any(v.tp + v.fn + v.tn + v.fp for v in r.values()):
        raise ValueError(f"{log_path} has no labeled test samples; calibration.json left unchanged")
    if split == "test":
        hashes: dict[str, str | None] = {}
        for _, _, name, sc in _scores_from_log(log):
            _record_hash(hashes, name, sc)
        bad_modes = sorted(m for m in r if not hashes.get(m))
        if bad_modes:
            raise ValueError(
                f"{log_path} has inconsistent or missing scorer hash for {', '.join(bad_modes)}; calibration.json left unchanged"
            )
        base_fd = atif.open_dir_nofollow(Path(base))
        try:
            write_private_json(
                Path("calibration.json"),
                {
                    "atif_evals_version": __version__,
                    "grader_model": _grader(log),
                    "modes": {
                        m: {
                            "tpr": v.tpr,
                            "tnr": v.tnr,
                            "tpr_ci": list(v.tpr_ci) if v.tpr_ci is not None else None,
                            "tnr_ci": list(v.tnr_ci) if v.tnr_ci is not None else None,
                            "youden_j": v.youden_j,
                            "kappa": v.kappa,
                            "mcc": v.mcc,
                            "n_pos": v.tp + v.fn,
                            "n_neg": v.tn + v.fp,
                            "n_pos_tasks": v.n_pos_tasks,
                            "n_neg_tasks": v.n_neg_tasks,
                            "hash": hashes.get(m),
                        }
                        for m, v in sorted(r.items())
                    },
                },
                indent=2,
                sort_keys=True,
                dir_fd=base_fd,
            )
        finally:
            os.close(base_fd)
    return r


def unlabeled_rates(log_path, calibration: Path, *, n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    cal = atif.loads_strict_json(atif.read_regular_bytes(calibration))
    flags_by_task: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    hashes: dict[str, str | None] = {}
    grader = None
    for log, sample, name, sc in _scores(log_path):
        grader = _grader(log)
        s_md = getattr(sample, "metadata", None) or {}
        task = str(s_md.get("task_id") or getattr(sample, "id", ""))
        flags_by_task[name][task].append(1 if sc.value == 1 else 0)
        _record_hash(hashes, name, sc)
    out = {}
    for m, by_task in sorted(flags_by_task.items()):
        n = sum(len(v) for v in by_task.values())
        obs = sum(sum(v) for v in by_task.values()) / n
        obs_ci = stats.clustered_bootstrap_ci(by_task, n_boot=n_boot, seed=seed)
        c, note = calibration_for(cal, m, hashes.get(m), grader)
        corr = None
        corr_ci = None
        dual = False
        var_share = None
        opt_pos = None
        if c:
            rg = stats.rogan_gladen_ci(
                obs,
                c.get("tpr"),
                c.get("tnr"),
                n_eval=n,
                n_pos=c.get("n_pos"),
                n_neg=c.get("n_neg"),
                eval_variance=stats.clustered_rate_variance(by_task),
            )
            if rg is not None:
                corr = rg["corrected"]
                corr_ci = rg["ci"]
                dual = rg["dual_uncertainty"]
                var_share = rg["variance_share"]
                opt_pos = rg["optimal_pos_share"]
        out[m] = {
            "n": n,
            "tasks": len(by_task),
            "observed": obs,
            "observed_ci": obs_ci,
            "corrected": corr,
            "corrected_ci": corr_ci,
            "dual_uncertainty": dual,
            "variance_share": var_share,
            "optimal_pos_share": opt_pos,
            "note": note,
        }
    return out


def calibration_for(cal: dict, mode: str, digest: str | None, grader: str | None) -> tuple[dict | None, str]:
    """The calibration entry for a mode if it applies to this run, else None and why not."""
    modes = cal.get("modes") if isinstance(cal, dict) else None
    c = modes.get(mode) if isinstance(modes, dict) else None
    if not isinstance(c, dict):
        return None, "not calibrated"
    if not isinstance(digest, str) or not digest or c.get("hash") != digest:
        return None, "check or prompt hash differs from calibration.json"
    if cal.get("grader_model") != grader:
        return None, f"grader {grader} differs from calibrated {cal.get('grader_model')}"
    return c, ""


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{ci[0]:.2f}-{ci[1]:.2f}"


def print_rates(r: dict[str, ModeRates]) -> None:
    print(
        f"{'mode':<40} {'TPR':>6} {'TNR':>6} {'TP':>4} {'FN':>4} {'TN':>4} {'FP':>4} "
        f"{'J':>5} {'kappa':>6} {'MCC':>6} {'TPR 95% CI':>11} {'TNR 95% CI':>11}"
    )
    fmt = lambda x: "  n/a" if x is None else f"{x:6.2f}"
    fmt5 = lambda x: "  n/a" if x is None else f"{x:5.2f}"
    warnings: list[str] = []
    for m, v in sorted(r.items()):
        print(
            f"{m:<40} {fmt(v.tpr)} {fmt(v.tnr)} {v.tp:>4} {v.fn:>4} {v.tn:>4} {v.fp:>4} "
            f"{fmt5(v.youden_j)} {fmt(v.kappa)} {fmt(v.mcc)} {_fmt_ci(v.tpr_ci):>11} {_fmt_ci(v.tnr_ci):>11}"
        )
        n_pos, n_neg = v.tp + v.fn, v.tn + v.fp
        if v.youden_j is not None and v.youden_j <= 0.2:
            warnings.append(f"{m}: weak judge separation (Youden J={v.youden_j:.2f}); Rogan-Gladen variance will be wide")
        if 0 < n_pos < 20 or 0 < n_neg < 20:
            warnings.append(f"{m}: small calibration split (n_pos={n_pos}, n_neg={n_neg}); target >=20 per class for tight CIs")
    for w in warnings:
        print(f"note: {w}")
