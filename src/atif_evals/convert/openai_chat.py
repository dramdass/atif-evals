"""OpenAI-style chat logs: JSONL, one {"messages": [...]} conversation per line."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif
from .chat import Msg, build, text

MAX_SESSION_BYTES = atif.MAX_SESSION_BYTES


def convert(src: Path) -> list[Trajectory]:
    out = []
    raw = atif.read_regular_bytes(src, MAX_SESSION_BYTES)
    for n, line in enumerate(atif.jsonl_lines(raw.decode("utf-8")), 1):
        if not line.strip():
            continue
        rec = atif.loads_strict_json(line)
        try:
            msgs = [Msg(role=m["role"], content=text(m.get("content")), tool_call_id=m.get("tool_call_id"),
                        tool_calls=[(c["id"], c["function"]["name"], c["function"].get("arguments"))
                                    for c in m.get("tool_calls") or []])
                    for m in rec["messages"]]
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{src}:{n}: not an OpenAI-style chat record ({type(exc).__name__}: {exc})") from exc
        out.append(build(msgs, rec.get("id") or f"{Path(src).stem}-{n}", "openai-chat", rec.get("model")))
    return out
