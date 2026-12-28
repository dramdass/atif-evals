"""Measure scorers against labels, and correct observed failure rates for scorer error."""
from __future__ import annotations

import math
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


def _record_hash(hashes: dict[str, str | None], mode: str, sc, key: str = "hash") -> None:
    raw = (sc.metadata or {}).get(key)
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
    if not stats._is_prob(observed):
        raise ValueError(f"observed must be a finite number in [0, 1], got {observed!r}")
    if tpr is not None and not stats._is_prob(tpr):
        raise ValueError(f"tpr must be a finite number in [0, 1], got {tpr!r}")
    if tnr is not None and not stats._is_prob(tnr):
        raise ValueError(f"tnr must be a finite number in [0, 1], got {tnr!r}")
    if tpr is None or tnr is None:
        return None
    obs_f, tpr_f, tnr_f = float(observed), float(tpr), float(tnr)
    if tpr_f + tnr_f <= 1.0:
        return None
    return min(1.0, max(0.0, (obs_f + tnr_f - 1.0) / (tpr_f + tnr_f - 1.0)))


def calibrate(log_path, base: Path, split: str) -> dict[str, ModeRates]:
    log = atif.read_local_eval_log(log_path)
    if split == "test" and log.status != "success":
        raise ValueError(f"{log_path}: eval status is {log.status!r}, not 'success'; calibration.json left unchanged")
    r = _rates_from_log(log, split)
    if split == "test" and not any(v.tp + v.fn + v.tn + v.fp for v in r.values()):
        raise ValueError(f"{log_path} has no labeled test samples; calibration.json left unchanged")
    if split == "test":
        hashes: dict[str, str | None] = {}
        descriptions: dict[str, str | None] = {}
        for _, _, name, sc in _scores_from_log(log):
            _record_hash(hashes, name, sc)
            _record_hash(descriptions, name, sc, "description_hash")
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
                            **({"description_hash": descriptions[m]} if descriptions.get(m) else {}),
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
    descriptions: dict[str, str | None] = {}
    grader = None
    for log, sample, name, sc in _scores(log_path):
        grader = _grader(log)
        s_md = getattr(sample, "metadata", None) or {}
        task = str(s_md.get("task_id") or getattr(sample, "id", ""))
        flags_by_task[name][task].append(1 if sc.value == 1 else 0)
        _record_hash(hashes, name, sc)
        _record_hash(descriptions, name, sc, "description_hash")
    out = {}
    for m, by_task in sorted(flags_by_task.items()):
        n = sum(len(v) for v in by_task.values())
        obs = sum(sum(v) for v in by_task.values()) / n
        obs_ci = stats.clustered_bootstrap_ci(by_task, n_boot=n_boot, seed=seed)
        c, note = calibration_for(cal, m, hashes.get(m), grader, descriptions.get(m))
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


def _validate_target_hw(target_half_width: object) -> float:
    if isinstance(target_half_width, bool) or not isinstance(target_half_width, (int, float)):
        raise ValueError(f"target_half_width must be a finite number in (0, 1], got {target_half_width!r}")
    val = float(target_half_width)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"target_half_width must be a finite number in (0, 1], got {target_half_width!r}")
    return val


def calibration_for(cal: dict, mode: str, digest: str | None, grader: str | None,
                    description: str | None = None) -> tuple[dict | None, str]:
    """The calibration entry for a mode if it applies to this run, else None and why not."""
    modes = cal.get("modes") if isinstance(cal, dict) else None
    c = modes.get(mode) if isinstance(modes, dict) else None
    if not isinstance(c, dict):
        return None, "not calibrated"
    if not isinstance(digest, str) or not digest or c.get("hash") != digest:
        return None, "check or prompt hash differs from calibration.json"
    # Logs and calibrations written before this field existed can't be compared on it.
    if description and c.get("description_hash") and c["description_hash"] != description:
        return None, "mode description differs from the calibrated one"
    if cal.get("grader_model") != grader:
        return None, f"grader {grader} differs from calibrated {cal.get('grader_model')}"
    tpr = c.get("tpr")
    tnr = c.get("tnr")
    if tpr is not None and not stats._is_prob(tpr):
        return None, "invalid calibration tpr in calibration.json"
    if tnr is not None and not stats._is_prob(tnr):
        return None, "invalid calibration tnr in calibration.json"
    n_pos = c.get("n_pos")
    n_neg = c.get("n_neg")
    if n_pos is not None:
        if not stats._is_nonneg_int(n_pos) or (tpr is not None and n_pos <= 0):
            return None, "invalid calibration n_pos in calibration.json"
    if n_neg is not None:
        if not stats._is_nonneg_int(n_neg) or (tnr is not None and n_neg <= 0):
            return None, "invalid calibration n_neg in calibration.json"
    return c, ""


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{ci[0]:.2f}-{ci[1]:.2f}"


def power_plan(
    tpr: float | None,
    tnr: float | None,
    n_pos: int,
    n_neg: int,
    *,
    observed: float = 0.30,
    n_eval: int = 500,
    target_half_width: float = 0.06,
    max_additional: int = 2000,
) -> dict:
    """Delta-method Rogan-Gladen CI half-width and label-budget recommendation."""
    if tpr is not None and not stats._is_prob(tpr):
        raise ValueError(f"tpr must be a finite number in [0, 1], got {tpr!r}")
    if tnr is not None and not stats._is_prob(tnr):
        raise ValueError(f"tnr must be a finite number in [0, 1], got {tnr!r}")
    if not stats._is_nonneg_int(n_pos):
        raise ValueError(f"n_pos must be a non-negative integer, got {n_pos!r}")
    if not stats._is_nonneg_int(n_neg):
        raise ValueError(f"n_neg must be a non-negative integer, got {n_neg!r}")
    if not stats._is_prob(observed):
        raise ValueError(f"observed must be a finite number in [0, 1], got {observed!r}")
    if not stats._is_pos_int(n_eval):
        raise ValueError(f"n_eval must be a positive integer, got {n_eval!r}")
    target_hw = _validate_target_hw(target_half_width)
    if not stats._is_nonneg_int(max_additional):
        raise ValueError(f"max_additional must be a non-negative integer, got {max_additional!r}")

    if tpr is None or tnr is None or float(tpr) + float(tnr) <= 1.0 or n_pos == 0 or n_neg == 0:
        return {
            "achievable": False,
            "current_half_width": None,
            "target_half_width": target_hw,
            "add_pos": None,
            "add_neg": None,
            "bottleneck": "insufficient calibration labels or chance-level scorer",
        }
    tpr_f, tnr_f, obs_f = float(tpr), float(tnr), float(observed)
    denom = tpr_f + tnr_f - 1.0
    theta = min(1.0, max(0.0, (obs_f + tnr_f - 1.0) / denom))
    p_eff = min(max(obs_f, 0.02), 0.98)
    tpr_eff = min(max(tpr_f, 0.5 / (n_pos + 1)), 1.0 - 0.5 / (n_pos + 1))
    tnr_eff = min(max(tnr_f, 0.5 / (n_neg + 1)), 1.0 - 0.5 / (n_neg + 1))
    theta_eff = min(max(theta, 0.05), 0.95)

    def _var_terms(np_cur: int, nn_cur: int) -> tuple[float, float, float]:
        inv_d2 = 1.0 / (denom * denom)
        v_eval = inv_d2 * (p_eff * (1.0 - p_eff) / n_eval)
        v_pos = inv_d2 * (theta_eff * theta_eff) * (tpr_eff * (1.0 - tpr_eff) / np_cur)
        v_neg = inv_d2 * ((1.0 - theta_eff) ** 2) * (tnr_eff * (1.0 - tnr_eff) / nn_cur)
        return v_eval, v_pos, v_neg

    def _hw(np_cur: int, nn_cur: int) -> float:
        ve, vp, vn = _var_terms(np_cur, nn_cur)
        return 1.96 * math.sqrt(ve + vp + vn)

    ve0, vp0, vn0 = _var_terms(n_pos, n_neg)
    cur_hw = 1.96 * math.sqrt(ve0 + vp0 + vn0)
    bottleneck = max((("eval_runs", ve0), ("positive_labels", vp0), ("negative_labels", vn0)), key=lambda x: x[1])[0]
    floor_hw = 1.96 * math.sqrt(ve0)
    if cur_hw <= target_hw:
        return {
            "achievable": True,
            "current_half_width": round(cur_hw, 4),
            "target_half_width": target_hw,
            "add_pos": 0,
            "add_neg": 0,
            "bottleneck": bottleneck,
        }
    if floor_hw >= target_hw:
        return {
            "achievable": False,
            "current_half_width": round(cur_hw, 4),
            "target_half_width": target_hw,
            "add_pos": None,
            "add_neg": None,
            "bottleneck": "eval_runs",
        }
    ap = an = 0
    while _hw(n_pos + ap, n_neg + an) > target_hw and (ap + an) < max_additional:
        if _hw(n_pos + ap + 1, n_neg + an) <= _hw(n_pos + ap, n_neg + an + 1):
            ap += 1
        else:
            an += 1
    achieved = _hw(n_pos + ap, n_neg + an) <= target_hw
    return {
        "achievable": achieved,
        "current_half_width": round(cur_hw, 4),
        "target_half_width": target_hw,
        "add_pos": ap if achieved else None,
        "add_neg": an if achieved else None,
        "bottleneck": bottleneck,
    }


def print_rates(r: dict[str, ModeRates], *, show_power: bool = False, target_hw: float = 0.06) -> None:
    if show_power:
        target_hw = _validate_target_hw(target_hw)
    hdr = (
        f"{'mode':<40} {'TPR':>6} {'TNR':>6} {'TP':>4} {'FN':>4} {'TN':>4} {'FP':>4} "
        f"{'J':>5} {'kappa':>6} {'MCC':>6} {'TPR 95% CI':>11} {'TNR 95% CI':>11}"
    )
    if show_power:
        hdr += f"  {'±CI':>6}  {'need (+pos/+neg)':>18}"
    print(hdr)
    fmt = lambda x: "  n/a" if x is None else f"{x:6.2f}"
    fmt5 = lambda x: "  n/a" if x is None else f"{x:5.2f}"
    warnings: list[str] = []
    for m, v in sorted(r.items()):
        line = (
            f"{m:<40} {fmt(v.tpr)} {fmt(v.tnr)} {v.tp:>4} {v.fn:>4} {v.tn:>4} {v.fp:>4} "
            f"{fmt5(v.youden_j)} {fmt(v.kappa)} {fmt(v.mcc)} {_fmt_ci(v.tpr_ci):>11} {_fmt_ci(v.tnr_ci):>11}"
        )
        if show_power:
            pp = power_plan(v.tpr, v.tnr, v.tp + v.fn, v.tn + v.fp, target_half_width=target_hw)
            hw_s = "  n/a" if pp["current_half_width"] is None else f"±{pp['current_half_width']*100:4.1f}%"
            if pp["achievable"] and pp["add_pos"] == 0 and pp["add_neg"] == 0:
                need_s = f"ok (<=±{target_hw*100:.0f}%)"
            elif pp["achievable"]:
                need_s = f"+{pp['add_pos']} pos, +{pp['add_neg']} neg"
            else:
                need_s = pp["bottleneck"]
            line += f"  {hw_s:>6}  {need_s:>18}"
        print(line)
        n_pos, n_neg = v.tp + v.fn, v.tn + v.fp
        if v.youden_j is not None and v.youden_j <= 0.2:
            warnings.append(f"{m}: weak judge separation (Youden J={v.youden_j:.2f}); Rogan-Gladen variance will be wide")
        if 0 < n_pos < 20 or 0 < n_neg < 20:
            warnings.append(f"{m}: small calibration split (n_pos={n_pos}, n_neg={n_neg}); target >=20 per class for tight CIs")
    for w in warnings:
        print(f"note: {w}")
