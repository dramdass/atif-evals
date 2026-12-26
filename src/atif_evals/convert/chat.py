"""Build ATIF from chat-style messages: the shape OpenAI logs, Inspect logs and spans share."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif

ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "agent"}


@dataclass
class Msg:
    role: str  # system | user | assistant | tool
    content: str = ""
    tool_calls: list[tuple[str, str, Any]] = field(default_factory=list)  # (id, name, arguments)
    tool_call_id: str | None = None
    model: str | None = None


def args(a: Any) -> dict:
    if isinstance(a, str):
        try:
            a = atif.loads_strict_json(a)
        except json.JSONDecodeError:
            return {"input": a}
    return a if isinstance(a, dict) else {"input": a}


def text(c: Any) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(text(p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in c)
    return str(c)


def build(msgs: list[Msg], traj_id: str, agent: str, model: str | None = None) -> Trajectory:
    steps: list[dict] = []
    owner: dict[str, dict] = {}  # tool_call_id -> step that made the call
    for m in msgs:
        if m.role == "tool":
            s = owner.get(m.tool_call_id or "")
            if s is None:  # a result with no matching call still gets recorded
                s = {"source": "agent", "message": ""}
                steps.append(s)
            s.setdefault("observation", {"results": []})["results"].append(
                {"source_call_id": m.tool_call_id, "content": m.content})
            continue
        s = {"source": ROLES.get(m.role, "agent"), "message": m.content}
        if m.model and s["source"] == "agent":
            s["model_name"] = m.model
        if m.tool_calls:
            s["tool_calls"] = [{"tool_call_id": i, "function_name": n, "arguments": args(a)} for i, n, a in m.tool_calls]
            for i, _, _ in m.tool_calls:
                owner[i] = s
        steps.append(s)
    for i, s in enumerate(steps, 1):
        s["step_id"] = i
    agent_info = {"name": agent, "version": "unknown"}
    if model:
        agent_info["model_name"] = model
    return Trajectory.model_validate({"schema_version": "ATIF-v1.8", "trajectory_id": traj_id,
                                      "agent": agent_info, "steps": steps})
