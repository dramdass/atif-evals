"""Yes/no labeling: show a reviewer a scorer's verdict with the text it rests on, and record their answer.

`suggest` picks a sample balanced between flagged and unflagged runs for each mode and writes it as
pending suggestions; the review app's /api/label turns each yes or no into labels that
`calibrate` reads like any others.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

from inspect_ai.log import read_eval_log

from . import atif, runtime
from .review.security import loads_strict_json, open_private_dir, write_private_json

QUOTE_CHARS = 1200


def _samples(log):
    return read_eval_log(str(log)).samples or []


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


def _resolve_sample_path(raw, eval_dir: Path | None) -> Path:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise atif.AtifError("invalid trajectory path in sample metadata")
    p = Path(raw)
    if not p.is_absolute():
        if eval_dir is None:
            base = Path.cwd().resolve()
            return runtime._resolve_trajectory_path(raw, base, allowed_root=base)
        base = Path(eval_dir).resolve()
        return runtime._resolve_trajectory_path(raw, base, allowed_root=base.parent)
    return p


def _read_json_if_exists(name: str, dir_fd: int, default):
    try:
        raw = atif.read_regular_bytes(Path(name), dir_fd=dir_fd)
    except atif.AtifError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return default
        raise
    return loads_strict_json(raw)


def suggest(
    log,
    modes: list[str],
    data_dir: Path,
    n: int = 20,
    seed: str = "quick",
    eval_dir: Path | None = None,
) -> list[dict]:
    """Pick up to n runs per mode, half the scorer flagged and half it didn't, as pending suggestions."""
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
            k = min(n // 2, len(flagged))
            pick = rng.sample(flagged, k) + rng.sample(clean, min(n - k, len(clean)))
            if len(pick) < n:
                rest = [x for x in scored if x not in pick]
                pick += rng.sample(rest, min(n - len(pick), len(rest)))
            for s in pick:
                meta = s.metadata or {}
                path = _resolve_sample_path(meta.get("trajectory"), eval_dir)
                t = atif.load(path)
                if "trajectory_sha256" in meta:
                    digest = meta["trajectory_sha256"]
                    if not isinstance(digest, str) or not digest or atif.trajectory_digest(t) != digest:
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
