"""Measure scorers against labels, and correct observed failure rates for scorer error."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from inspect_ai.log import read_eval_log

from . import __version__


@dataclass
class ModeRates:
    tp: int = 0
    fn: int = 0
    tn: int = 0
    fp: int = 0
    tpr: float | None = None
    tnr: float | None = None


def _grader(log) -> str | None:
    roles = getattr(log.eval, "model_roles", None) or {}
    g = roles.get("grader")
    return getattr(g, "model", None) if g is not None else None


def _scores(log_path):
    log = read_eval_log(str(log_path))
    for s in log.samples or []:
        for name, sc in (s.scores or {}).items():
            yield log, name, sc


def rates(log_path, split: str) -> dict[str, ModeRates]:
    out: dict[str, ModeRates] = {}
    for _, name, sc in _scores(log_path):
        md = sc.metadata or {}
        if split != "all" and md.get("split") != split:
            continue
        r = out.setdefault(name, ModeRates())
        label, flagged = md.get("label"), sc.value == 1
        if label == "fail":
            r.tp, r.fn = r.tp + flagged, r.fn + (not flagged)
        elif label == "pass":
            r.fp, r.tn = r.fp + flagged, r.tn + (not flagged)
    for r in out.values():
        r.tpr = r.tp / (r.tp + r.fn) if r.tp + r.fn else None
        r.tnr = r.tn / (r.tn + r.fp) if r.tn + r.fp else None
    return out


def corrected(observed: float, tpr: float | None, tnr: float | None) -> float | None:
    if tpr is None or tnr is None or tpr + tnr <= 1:
        return None
    return min(1.0, max(0.0, (observed + tnr - 1) / (tpr + tnr - 1)))


def calibrate(log_path, base: Path, split: str) -> dict[str, ModeRates]:
    r = rates(log_path, split)
    if split == "test" and not any(v.tp + v.fn + v.tn + v.fp for v in r.values()):
        raise ValueError(f"{log_path} has no labeled test samples; calibration.json left unchanged")
    if split == "test":
        log = read_eval_log(str(log_path), header_only=True)
        hashes = {name: (sc.metadata or {}).get("hash") for _, name, sc in _scores(log_path)}
        (Path(base) / "calibration.json").write_text(json.dumps({
            "atif_evals_version": __version__, "grader_model": _grader(log),
            "modes": {m: {"tpr": v.tpr, "tnr": v.tnr, "n_pos": v.tp + v.fn, "n_neg": v.tn + v.fp, "hash": hashes.get(m)}
                      for m, v in sorted(r.items())}}, indent=2, sort_keys=True) + "\n")
    return r


def unlabeled_rates(log_path, calibration: Path) -> dict[str, dict]:
    cal = json.loads(Path(calibration).read_text())
    flags: dict[str, list[int]] = {}
    hashes: dict[str, str] = {}
    grader = None
    for log, name, sc in _scores(log_path):
        grader = _grader(log)
        flags.setdefault(name, []).append(1 if sc.value == 1 else 0)
        hashes[name] = (sc.metadata or {}).get("hash")
    out = {}
    for m, f in sorted(flags.items()):
        obs = sum(f) / len(f)
        c, note = calibration_for(cal, m, hashes[m], grader)
        corr = corrected(obs, c["tpr"], c["tnr"]) if c else None
        out[m] = {"n": len(f), "observed": obs, "corrected": corr, "note": note}
    return out


def calibration_for(cal: dict, mode: str, digest: str | None, grader: str | None) -> tuple[dict | None, str]:
    """The calibration entry for a mode if it applies to this run, else None and why not."""
    c = cal["modes"].get(mode)
    if c is None:
        return None, "not calibrated"
    if c.get("hash") != digest:
        return None, "check or prompt hash differs from calibration.json"
    if cal.get("grader_model") != grader:
        return None, f"grader {grader} differs from calibrated {cal.get('grader_model')}"
    return c, ""


def print_rates(r: dict[str, ModeRates]) -> None:
    print(f"{'mode':<40} {'TPR':>6} {'TNR':>6} {'TP':>4} {'FN':>4} {'TN':>4} {'FP':>4}")
    fmt = lambda x: "  n/a" if x is None else f"{x:6.2f}"
    for m, v in sorted(r.items()):
        print(f"{m:<40} {fmt(v.tpr)} {fmt(v.tnr)} {v.tp:>4} {v.fn:>4} {v.tn:>4} {v.fp:>4}")
