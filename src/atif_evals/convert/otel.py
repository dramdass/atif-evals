"""OTLP JSON exports of OpenInference spans: one trajectory per trace."""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif
from .chat import Msg, build

MAX_SESSION_BYTES = atif.MAX_SESSION_BYTES

_MSG = re.compile(r"llm\.(input|output)_messages\.(\d+)\.message\.(.+)")
_CALL = re.compile(r"tool_calls\.(\d+)\.tool_call\.(.+)")


def _attrs(span: dict) -> dict:
    out = {}
    for a in span.get("attributes", []):
        v = a["value"]
        out[a["key"]] = next(iter(v.values())) if v else None
    return out


def _messages(at: dict, which: str) -> list[Msg]:
    by: dict[int, dict] = defaultdict(dict)
    for k, v in at.items():
        m = _MSG.fullmatch(k)
        if m and m.group(1) == which:
            by[int(m.group(2))][m.group(3)] = v
    out = []
    for i in sorted(by):
        f = by[i]
        calls: dict[int, dict] = defaultdict(dict)
        for k, v in f.items():
            c = _CALL.fullmatch(k)
            if c:
                calls[int(c.group(1))][c.group(2)] = v
        out.append(Msg(role=f.get("role", "assistant"), content=f.get("content") or "",
                       tool_calls=[(c.get("id", f"call-{j}"), c.get("function.name", "tool"), c.get("function.arguments"))
                                   for j, c in sorted(calls.items())]))
    return out


def convert(src: Path) -> list[Trajectory]:
    doc = atif.loads_strict_json(atif.read_regular_bytes(src, MAX_SESSION_BYTES))
    try:
        return _convert(doc)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{src}: not an OTLP JSON export ({type(exc).__name__}: {exc})") from exc


def _convert(doc: dict) -> list[Trajectory]:
    traces: dict[str, list[dict]] = defaultdict(list)
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for sp in ss.get("spans", []):
                traces[sp["traceId"]].append(sp)
    out = []
    for trace_id, spans in traces.items():
        spans.sort(key=lambda s: int(s.get("startTimeUnixNano", 0)))
        msgs: list[Msg] = []
        model = None
        seen_input = False
        for sp in spans:
            at = _attrs(sp)
            kind = at.get("openinference.span.kind")
            if kind == "LLM":
                model = model or at.get("llm.model_name")
                if not seen_input:  # later LLM spans repeat the history; take it once
                    msgs += [m for m in _messages(at, "input") if m.role in ("system", "user")]
                    seen_input = True
                for m in _messages(at, "output"):
                    m.role, m.model = "assistant", at.get("llm.model_name")
                    msgs.append(m)
            elif kind == "TOOL":
                msgs.append(Msg(role="tool", content=str(at.get("output.value") or ""),
                                tool_call_id=at.get("tool_call.id")))
        out.append(build(msgs, trace_id, "otel", model))
    return out
