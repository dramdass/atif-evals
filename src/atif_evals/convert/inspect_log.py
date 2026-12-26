"""Inspect eval logs: one trajectory per sample (and epoch)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory
from inspect_ai.log import read_eval_log

from .chat import Msg, build, text


def convert(src: Path) -> list[Trajectory]:
    log = read_eval_log(str(src))
    out = []
    for s in log.samples or []:
        msgs = [Msg(role=m.role, content=text(m.content), tool_call_id=getattr(m, "tool_call_id", None),
                    model=getattr(m, "model", None),
                    tool_calls=[(c.id, c.function, c.arguments) for c in getattr(m, "tool_calls", None) or []])
                for m in s.messages]
        tid = f"{log.eval.eval_id}-{s.id}-{s.epoch}"
        t = build(msgs, tid, "inspect", log.eval.model)
        t.extra = {"task_id": f"{log.eval.task}/{s.id}"}
        out.append(t)
    return out
