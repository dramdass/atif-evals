"""Classify observable response windows without judging outcomes or intent."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

Capture = Literal["full", "history_only", "message_only"]
Action = Literal["not_observable", "verification_like", "tool_activity", "response_only", "no_response"]

VERIFY_TOOL = re.compile(
    r"\b(?:pytest|unittest|go test|cargo test|npm test|pnpm test|make test|ctest|benchmark|ablation|verify|eval(?:uate|s)?|validation)\b",
    re.I,
)


@dataclass(frozen=True)
class Window:
    """Zero-based human position and its response range, excluding the next input."""
    ordinal: int
    step_index: int
    end_index: int
    next_step_index: int | None
    capture: Capture
    action: Action


def _capture(data: dict, override: Capture | None) -> Capture:
    extra = data.get("extra") or {}
    kind = extra.get("capture_kind")
    inferred = "history_only" if kind == "human-input-history" else (
        "message_only" if kind in ("message-projection", "v2-review-projection", "classification-review-window", "decision-candidate-only") or extra.get("partial_capture", False) is not False else "full"
    )
    if override is not None and override not in ("full", "history_only", "message_only"):
        raise ValueError("invalid capture kind")
    if inferred != "full" and override not in (None, inferred):
        raise ValueError("cannot override explicit partial capture provenance")
    return override or inferred


def _action(steps, capture: Capture) -> Action:
    if capture != "full":
        return "not_observable"
    agent = [s for s in steps if isinstance(s, dict) and s.get("source") == "agent"]
    calls = [c for s in agent for c in (s.get("tool_calls") or [])]
    if calls or any(s.get("observation") for s in agent):
        # A lexical marker in a recorded call, not proof of passing a check.
        if any(VERIFY_TOOL.search(json.dumps(c, default=str)[:8000]) for c in calls):
            return "verification_like"
        return "tool_activity"
    return "response_only" if agent else "no_response"


def iter_windows(obj, *, capture: Capture | None = None, user_step_indices=None):
    """Yield one exclusive action state per selected recorded human input.

    Pass explicitly filtered zero-based user positions if collaboration capture
    includes wrappers or nonhuman inputs; otherwise use plain user message steps.
    The final response window extends to the end of the retained steps, not an
    inferred task completion. Partial captures cannot claim tool activity.
    """
    data = obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise ValueError("expected normalized ATIF trajectory with steps")
    coverage = _capture(data, capture)
    steps = data["steps"]
    if user_step_indices is None:
        indices = [i for i, s in enumerate(steps) if isinstance(s, dict)
                   and s.get("source") == "user" and s.get("message")
                   and not s.get("tool_calls") and not s.get("observation")]
    else:
        indices = list(user_step_indices)
        if any(type(i) is not int or i < 0 or i >= len(steps) or
               not isinstance(steps[i], dict) or steps[i].get("source") != "user"
               for i in indices) or indices != sorted(set(indices)):
            raise ValueError("user step positions must be unique, increasing user step indices")
    for ordinal, index in enumerate(indices):
        next_index = indices[ordinal + 1] if ordinal + 1 < len(indices) else None
        end = next_index if next_index is not None else len(steps)
        yield Window(ordinal, index, end, next_index, coverage, _action(steps[index + 1:end], coverage))
