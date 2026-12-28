"""Yes/no labeling: show a reviewer a scorer's verdict with the text it rests on, and record their answer.

`suggest` picks a stratified sample between flagged and unflagged runs for each mode and writes it
as pending suggestions; the review app's /api/label turns each yes or no into labels that
`calibrate` reads like any others.

Supports four selection strategies:
- ``task-diverse`` (default): half flagged / half unflagged, maximizing unique task coverage first.
- ``adaptive``: uses Lee et al. (2026) optimal calibration allocation when ``calibration.json`` is
  supplied and prioritizes verifier-vs-scorer discordant runs alongside task diversity.
- ``balanced``: uniform random half flagged / half unflagged without task-diversity prioritization.
- ``random``: uniform random runs, whatever the verdict.

The first three choose runs by the scorer's own verdict. That finds errors with few labels, but
TPR and TNR measured on such labels are biased: oversampling flagged runs raises TPR and lowers
TNR. Use ``random`` for labels that `calibrate` will read.
"""
from __future__ import annotations

import math
import os
import random
from collections import defaultdict
from pathlib import Path

from . import atif, labels, runtime, stats
from .review.security import loads_strict_json, open_private_dir, write_private_json

QUOTE_CHARS = 1200
STRATEGIES = ("task-diverse", "adaptive", "balanced", "random")


def _samples(log):
    return atif.read_local_eval_log(log).samples or []


def _anchor(t, step_id=None):
    """The text a verdict rests on: the step a check named, else the agent's last non-empty message,
    which is what {final_message} gives a judge."""
    if step_id is not None:
        for s in t.steps:
            if s.step_id == step_id:
                for field in atif.string_fields(s):
                    text = atif.field_text(s, field)
                    if text.strip():
                        return s.step_id, field, text[:QUOTE_CHARS]
    for s in reversed(t.steps):
        if s.source == "agent" and s.message and atif.field_text(s, "message").strip():
            return s.step_id, "message", atif.field_text(s, "message")[:QUOTE_CHARS]
    return None


def _resolve_sample_path(raw, eval_dir: Path | None, data_dir: Path | None = None) -> tuple[Path, Path]:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise atif.AtifError("invalid trajectory path in sample metadata")
    if eval_dir is not None:
        ev = Path(eval_dir)
        if ev.is_symlink():
            raise atif.AtifError("eval_dir must not be a symlink")
        base = ev.resolve()
        root = base.parent
    elif data_dir is not None:
        root = Path(data_dir).resolve().parent
        base = root
    else:
        root = Path.cwd().resolve()
        base = root
    p = Path(raw)
    if p.is_absolute():
        if p.is_symlink():
            raise atif.AtifError("trajectory path must not be a symlink")
        anc = next((a for a in p.parents if a.resolve() == root), None)
        if anc is None:
            raise atif.AtifError("trajectory path escapes allowed directory")
        rel_raw = p.relative_to(anc)
        if not rel_raw.parts or ".." in rel_raw.parts:
            raise atif.AtifError("trajectory path escapes allowed directory")
        if not runtime._no_symlink_in_rel(anc, rel_raw):
            raise atif.AtifError("trajectory path must not traverse symlinks")
        resolved = p.resolve()
        if not resolved.is_relative_to(root):
            raise atif.AtifError("trajectory path escapes allowed directory")
        if not runtime._no_symlink_in_rel(root, resolved.relative_to(root)):
            raise atif.AtifError("trajectory path must not traverse symlinks")
        return root, resolved
    resolved = runtime._resolve_trajectory_path(raw, base, allowed_root=root)
    return root, resolved


def _load_contained(root: Path, resolved: Path):
    rel = resolved.relative_to(root)
    if not rel.parts or ".." in rel.parts:
        raise atif.AtifError("trajectory path escapes allowed directory")
    cur_fd = atif.open_dir_nofollow(root)
    try:
        for part in rel.parts[:-1]:
            nxt_fd = atif.open_dir_nofollow(part, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return atif.load(Path(rel.name), dir_fd=cur_fd)
    finally:
        os.close(cur_fd)


def _read_json_if_exists(name: str, dir_fd: int, default):
    try:
        raw = atif.read_regular_bytes(Path(name), dir_fd=dir_fd)
    except atif.AtifError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return default
        raise
    return loads_strict_json(raw)


def _pick_task_diverse(pool: list, count: int, rng: random.Random, *, seen_tasks: set[str] | None = None,
                       priority_fn=None) -> list:
    """Select up to count samples maximizing distinct task_id coverage before repeating tasks."""
    if count <= 0 or not pool:
        return []
    by_task: dict[str, list] = defaultdict(list)
    for s in pool:
        md = getattr(s, "metadata", None) or {}
        tid = str(md.get("task_id") or getattr(s, "id", ""))
        by_task[tid].append(s)
    for lst in by_task.values():
        rng.shuffle(lst)
        if priority_fn is not None:
            lst.sort(key=priority_fn, reverse=True)

    task_ids = list(by_task)
    rng.shuffle(task_ids)
    if seen_tasks:
        task_ids.sort(key=lambda t: t in seen_tasks)
    if priority_fn is not None:
        task_ids.sort(key=lambda t: (t not in (seen_tasks or ()), priority_fn(by_task[t][0])), reverse=True)

    chosen: list = []
    while len(chosen) < count:
        progressed = False
        for t in task_ids:
            if by_task[t]:
                chosen.append(by_task[t].pop(0))
                if seen_tasks is not None:
                    seen_tasks.add(t)
                progressed = True
                if len(chosen) >= count:
                    break
        if not progressed:
            break
    return chosen


def _discordant(sample, mode: str) -> int:
    """Prioritize runs where the scorer and verifier reward disagree."""
    md = getattr(sample, "metadata", None) or {}
    reward = md.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(float(reward)):
        return 0
    verifier_failed = float(reward) < 1.0
    flagged = sample.scores[mode].value == 1
    return 1 if verifier_failed != flagged else 0


def _flagged_quota(mode: str, n: int, flagged_len: int, scored_len: int, strategy: str, cal: dict | None) -> int:
    if n <= 0:
        return 0
    if strategy != "adaptive" or cal is None or scored_len <= 0:
        return min(n // 2, flagged_len)
    modes = cal.get("modes") if isinstance(cal, dict) else None
    entry = modes.get(mode) if isinstance(modes, dict) else None
    if not isinstance(entry, dict):
        return min(n // 2, flagged_len)
    tpr, tnr = entry.get("tpr"), entry.get("tnr")
    if not (stats._is_prob(tpr) and stats._is_prob(tnr)) or float(tpr) + float(tnr) <= 1.0:
        return min(n // 2, flagged_len)
    tpr_f, tnr_f = float(tpr), float(tnr)
    obs = flagged_len / scored_len
    theta = min(1.0, max(0.0, (obs + tnr_f - 1.0) / (tpr_f + tnr_f - 1.0)))
    share = stats.optimal_calibration_pos_share(theta, tpr_f, tnr_f)
    # Keep at least 20% and at most 80% flagged so both classes remain represented.
    clamped = min(0.8, max(0.2, share))
    return min(max(1, round(n * clamped)), flagged_len)


def suggest(
    log,
    modes: list[str],
    data_dir: Path,
    n: int = 20,
    seed: str = "quick",
    eval_dir: Path | None = None,
    strategy: str = "task-diverse",
    calibration: Path | None = None,
) -> list[dict]:
    """Pick up to n runs per mode as pending yes/no suggestions."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown suggest strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
    for mode in modes:
        labels.validate_mode_name(mode)
    cal = None
    if calibration is not None:
        cal = loads_strict_json(atif.read_regular_bytes(calibration))
    data_dir = Path(data_dir)
    dir_fd = open_private_dir(data_dir)
    try:
        rng = random.Random(seed)
        samples = _samples(log)
        out = []
        for mode in modes:
            scored = [s for s in samples if mode in (s.scores or {})]
            flagged = [s for s in scored if s.scores[mode].value == 1]
            clean = [s for s in scored if s.scores[mode].value != 1]
            k = 0 if strategy == "random" else _flagged_quota(mode, n, len(flagged), len(scored), strategy, cal)
            if strategy == "random":
                pick = rng.sample(scored, min(n, len(scored)))
            elif strategy == "balanced":
                pick = rng.sample(flagged, k) + rng.sample(clean, min(n - k, len(clean)))
                if len(pick) < n:
                    rest = [x for x in scored if x not in pick]
                    pick += rng.sample(rest, min(n - len(pick), len(rest)))
            else:
                seen_tasks: set[str] = set()
                prio = (lambda s, _m=mode: _discordant(s, _m)) if strategy == "adaptive" else None
                pick = _pick_task_diverse(flagged, k, rng, seen_tasks=seen_tasks, priority_fn=prio)
                pick += _pick_task_diverse(clean, min(n - len(pick), len(clean)), rng, seen_tasks=seen_tasks, priority_fn=prio)
                if len(pick) < n:
                    picked_ids = {id(x) for x in pick}
                    rest = [x for x in scored if id(x) not in picked_ids]
                    pick += _pick_task_diverse(rest, n - len(pick), rng, seen_tasks=seen_tasks, priority_fn=prio)
            for s in pick:
                meta = s.metadata or {}
                root, path = _resolve_sample_path(meta.get("trajectory"), eval_dir, data_dir)
                t = _load_contained(root, path)
                digest = meta.get("trajectory_sha256")
                if not isinstance(digest, str) or not digest:
                    raise atif.AtifError("trajectory digest missing; rebuild the benchmark before suggesting")
                if atif.trajectory_digest(t) != digest:
                    raise atif.AtifError("trajectory content changed; rebuild the benchmark before suggesting")
                sc = s.scores[mode]
                anchor = _anchor(t, (sc.metadata or {}).get("step_id"))
                if anchor is None:
                    continue
                step_id, field, quote = anchor
                tid = atif.traj_id(t, path)
                out.append({"id": f"quick-{mode}-{tid}", "trajectory_id": tid, "mode": mode,
                            "verdict": "fail" if sc.value == 1 else "pass", "explanation": sc.explanation or "",
                            "step_id": step_id, "field": field, "quote": quote, "status": "pending"})
        cur = {s["id"]: s for s in _read_json_if_exists("suggestions.json", dir_fd, [])}
        out = [s for s in out if cur.get(s["id"], {}).get("status") != "labeled"]
        cur.update({s["id"]: s for s in out})
        write_private_json(Path("suggestions.json"), list(cur.values()), dir_fd=dir_fd)
        old = _read_json_if_exists("samples.json", dir_fd, [])
        write_private_json(Path("samples.json"), sorted(set(old) | {s["trajectory_id"] for s in out}), dir_fd=dir_fd)
        return out
    finally:
        os.close(dir_fd)


def suggest_unexplained(
    log,
    data_dir: Path,
    *,
    n: int = 20,
    ignore_modes: tuple[str, ...] = ("declared-done",),
    eval_dir: Path | None = None,
) -> list[dict]:
    """Queue verifier-failed runs where ZERO non-ignored failure modes fired (for open-coding discovery)."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    from .breakdown import _finite_reward

    data_dir = Path(data_dir)
    ignored = set(ignore_modes)
    dir_fd = open_private_dir(data_dir)
    try:
        candidates: list[tuple[int, str, object, Path, object]] = []
        for s in _samples(log):
            meta = s.metadata or {}
            reward = _finite_reward(meta.get("reward"))
            if reward is None or reward >= 1.0:
                continue
            fired = [m for m, sc in (s.scores or {}).items() if m not in ignored and sc.value == 1]
            if fired:
                continue
            root, path = _resolve_sample_path(meta.get("trajectory"), eval_dir, data_dir)
            t = _load_contained(root, path)
            digest = meta.get("trajectory_sha256")
            if not isinstance(digest, str) or not digest:
                raise atif.AtifError("trajectory digest missing; rebuild the benchmark before suggesting")
            if atif.trajectory_digest(t) != digest:
                raise atif.AtifError("trajectory content changed; rebuild the benchmark before suggesting")
            tid = atif.traj_id(t, path)
            candidates.append((-len(t.steps), tid, s, path, t))

        candidates.sort(key=lambda row: (row[0], row[1]))
        out: list[dict] = []
        for _, tid, _, _, t in candidates[:n]:
            anchor = _anchor(t, None)
            if anchor is None:
                continue
            step_id, field, quote = anchor
            out.append(
                {
                    "id": f"unexplained-{tid}",
                    "trajectory_id": tid,
                    "mode": "unexplained-failure",
                    "verdict": "fail",
                    "explanation": "Verifier failed, but no existing failure mode fired (open-coding candidate).",
                    "step_id": step_id,
                    "field": field,
                    "quote": quote,
                    "status": "pending",
                }
            )
        cur = {s["id"]: s for s in _read_json_if_exists("suggestions.json", dir_fd, [])}
        out = [s for s in out if cur.get(s["id"], {}).get("status") != "labeled"]
        cur.update({s["id"]: s for s in out})
        write_private_json(Path("suggestions.json"), list(cur.values()), dir_fd=dir_fd)
        old = _read_json_if_exists("samples.json", dir_fd, [])
        write_private_json(Path("samples.json"), sorted(set(old) | {s["trajectory_id"] for s in out}), dir_fd=dir_fd)
        return out
    finally:
        os.close(dir_fd)
