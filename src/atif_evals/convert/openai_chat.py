"""OpenAI-style chat logs: JSONL, one {"messages": [...]} conversation per line."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .chat import Msg, build, text


def convert(src: Path) -> list[Trajectory]:
    out = []
    for n, line in enumerate(Path(src).read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        msgs = [Msg(role=m["role"], content=text(m.get("content")), tool_call_id=m.get("tool_call_id"),
                    tool_calls=[(c["id"], c["function"]["name"], c["function"].get("arguments"))
                                for c in m.get("tool_calls") or []])
                for m in rec["messages"]]
        out.append(build(msgs, rec.get("id") or f"{Path(src).stem}-{n}", "openai-chat", rec.get("model")))
    return out
