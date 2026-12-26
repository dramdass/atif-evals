"""Failure-mode rates per agent from an Inspect log, with confidence intervals and outcome filters.

Each sample's metadata carries its agent, task and verifier reward (see convert --from harbor-job).
Intervals come from a bootstrap that resamples tasks, since runs of one task aren't independent.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from . import atif
from .calibrate import _grader, calibration_for, corrected

OUTCOME_MODE = "verifier-failed"


def _finite_reward(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def _ci(flags_by_task: dict[str, list[int]], n_boot: int, seed: int) -> tuple[float, float]:
    tasks = sorted(flags_by_task)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        pick = [flags_by_task[rng.choice(tasks)] for _ in tasks]
        n = sum(len(p) for p in pick)
        stats.append(sum(sum(p) for p in pick) / n)
    stats.sort()
    return stats[int(0.025 * (n_boot - 1))], stats[int(0.975 * (n_boot - 1))]


def breakdown(log_path, calibration: Path | None = None, by: str = "agent", outcome: str = "all",
              given: str | None = None, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Rates per group and mode. outcome keeps only runs the verifier failed or passed; given keeps
    only runs where that mode was flagged, so rates read as "of the runs that did <given>"."""
    log = atif.read_local_eval_log(log_path)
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
            hashes[mode] = (sc.metadata or {}).get("hash")
        if outcome == "all" and failed is not None:
            flags[(group, OUTCOME_MODE)][task].append(int(failed))
    rows = []
    for (group, mode), by_task in sorted(flags.items()):
        n = sum(len(v) for v in by_task.values())
        rate = sum(sum(v) for v in by_task.values()) / n
        corr, note = None, ""
        if cal is not None and mode != OUTCOME_MODE:
            c, note = calibration_for(cal, mode, hashes.get(mode), grader)
            corr = corrected(rate, c["tpr"], c["tnr"]) if c else None
        rows.append({"group": group, "mode": mode, "n": n, "tasks": len(by_task), "rate": rate,
                     "ci": _ci(by_task, n_boot, seed), "corrected": corr, "note": note})
    return rows


def format_rows(rows: list[dict]) -> str:
    lines = [f"{'group':<34} {'mode':<32} {'n':>5} {'rate':>6} {'95% CI':>13} {'corrected':>9}"]
    for r in rows:
        lo, hi = r["ci"]
        corr = "" if r["corrected"] is None else f"{r['corrected']:.3f}"
        lines.append(f"{r['group']:<34} {r['mode']:<32} {r['n']:>5} {r['rate']:>6.3f} {f'{lo:.2f}-{hi:.2f}':>13} {corr:>9} {r['note']}".rstrip())
    return "\n".join(lines)
