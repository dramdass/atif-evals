"""Yes/no labeling: show a reviewer a scorer's verdict with the text it rests on, and record their answer.

`suggest` picks a sample balanced between flagged and unflagged runs for each mode and writes it as
pending suggestions; the review app's /api/label turns each yes or no into labels that
`calibrate` reads like any others.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from inspect_ai.log import read_eval_log

from . import atif
from .review.security import write_private_json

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


def suggest(log, modes: list[str], data_dir: Path, n: int = 20, seed: str = "quick") -> list[dict]:
    """Pick up to n runs per mode, half the scorer flagged and half it didn't, as pending suggestions."""
    data_dir = Path(data_dir)
    data_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
    rng = random.Random(seed)
    samples = _samples(log)
    out = []
    for mode in modes:
        scored = [s for s in samples if mode in (s.scores or {})]
        flagged = [s for s in scored if s.scores[mode].value == 1]
        clean = [s for s in scored if s.scores[mode].value != 1]
        k = min(n // 2, len(flagged))
        pick = rng.sample(flagged,k) + rng.sample(clean,min(n-k,len(clean)))
        if len(pick)<n:
            rest=[x for x in scored if x not in pick]
            pick += rng.sample(rest,min(n-len(pick),len(rest)))
        for s in pick:
            path = Path(s.metadata["trajectory"])
            t = atif.load(path)
            sc = s.scores[mode]
            anchor = _anchor(t, (sc.metadata or {}).get("step_id"))
            if anchor is None:
                continue
            step_id, field, quote = anchor
            tid = atif.traj_id(t, path)
            out.append({"id": f"quick-{mode}-{tid}", "trajectory_id": tid, "mode": mode,
                        "verdict": "fail" if sc.value == 1 else "pass", "explanation": sc.explanation or "",
                        "step_id": step_id, "field": field, "quote": quote, "status": "pending"})
    f = data_dir / "suggestions.json"
    cur = {s["id"]: s for s in (json.loads(f.read_text()) if f.exists() else [])}
    out=[s for s in out if cur.get(s["id"],{}).get("status") != "labeled"]
    cur.update({s["id"]: s for s in out})
    write_private_json(f,list(cur.values()))
    sf = data_dir / "samples.json"
    old = json.loads(sf.read_text()) if sf.exists() else []
    write_private_json(sf,sorted(set(old) | {s["trajectory_id"] for s in out}))
    return out
