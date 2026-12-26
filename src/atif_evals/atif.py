"""Load ATIF trajectories and address the text inside their steps."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from harbor.models.trajectories import Step, Trajectory
from pydantic import ValidationError


class AtifError(Exception):
    pass


def load(path: Path) -> Trajectory:
    path = Path(path)
    if path.name.endswith((".atif.jsonl", ".atif-e.jsonl")):
        raise AtifError("ATIF v2 is not supported by this release; provide a v1 trajectory.json snapshot")
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and str(data.get("schema_version", "")).startswith("ATIF-v2"):
            raise AtifError("ATIF v2 is not supported by this release; provide a v1 snapshot")
        return Trajectory.model_validate(data)
    except (OSError, json.JSONDecodeError, ValidationError) as e:
        raise AtifError(f"{path}: {e}") from e


def traj_id(t: Trajectory, path: Path) -> str:
    return t.trajectory_id or t.session_id or Path(path).stem


def first_user_text(t: Trajectory) -> str | None:
    for s in t.steps:
        if s.source == "user":
            return canonical(s.message)
    return None


def task_id(t: Trajectory, path: Path) -> str:
    if t.extra and t.extra.get("task_id"):
        return str(t.extra["task_id"])
    text = first_user_text(t)
    if text:
        return hashlib.sha256(text.encode()).hexdigest()[:12]
    return Path(path).stem


def trajectory_digest(t: Trajectory) -> str:
    """SHA-256 of the validated normalized trajectory, independent of JSON layout."""
    content = json.dumps(t.model_dump(mode="json", exclude_none=True), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def require_complete_capture(t: Trajectory) -> None:
    """Reject a deliberately partial message projection in outcome evaluation."""
    extra = t.extra or {}
    partial = extra.get("partial_capture", False)
    # Explicitly declared projections stay partial even when their companion
    # flag is missing or inconsistent. A malformed flag cannot prove completeness.
    if partial is not False or extra.get("capture_kind") in (
        "human-input-history", "message-projection", "classification-review-window", "v2-review-projection",
        "decision-candidate-only"
    ):
        raise AtifError("partial capture is for collaboration review, not outcome benchmarks")


def load_dir(d: Path) -> dict[str, tuple[Path, Trajectory]]:
    out: dict[str, tuple[Path, Trajectory]] = {}
    for p in sorted(Path(d).glob("*.atif.jsonl")):
        if not p.with_name(p.name.removesuffix(".atif.jsonl") + ".json").exists():
            raise AtifError("ATIF v2 snapshot without a v1 counterpart is not supported")
    for p in sorted(Path(d).glob("*.atif-e.jsonl")):
        if not p.with_name(p.name.removesuffix(".atif-e.jsonl") + ".json").exists():
            raise AtifError("ATIF v2 event stream without a v1 snapshot is not supported")
    for p in sorted(Path(d).glob("*.json")):
        t = load(p)
        i = traj_id(t, p)
        if i in out:
            raise AtifError(f"trajectory id {i!r} appears in both {out[i][0]} and {p}")
        out[i] = (p, t)
    return out


def _plain(v: Any) -> Any:
    if hasattr(v, "model_dump"):
        return v.model_dump(mode="json", exclude_none=True)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def _text_parts(v: Any) -> str | None:
    """Multimodal content: the text parts joined, when every part is text."""
    if isinstance(v, list) and v and all(isinstance(p, dict) and p.get("type") == "text" for p in v):
        return "\n".join(p.get("text", "") for p in v)
    return None


def canonical(v: Any) -> str:
    """The text a field shows: strings as-is, anything else as canonical JSON.

    Line endings become \n and NULs are dropped, matching what a browser shows.
    """
    if not isinstance(v, str):
        v = _plain(v)
        v = _text_parts(v) or json.dumps(v, sort_keys=True, indent=2, ensure_ascii=False)
    return v.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


_PART = re.compile(r"([A-Za-z_]+)(?:\[(\d+)\])?")


def _get(obj: Any, field: str) -> Any:
    for part in field.split("."):
        m = _PART.fullmatch(part)
        if not m:
            raise KeyError(field)
        name, idx = m.group(1), m.group(2)
        obj = obj.get(name) if isinstance(obj, dict) else getattr(obj, name)
        if idx is not None:
            obj = obj[int(idx)]
        if obj is None:
            raise KeyError(field)
    return obj


def field_text(step: Step, field: str) -> str:
    return canonical(_get(step, field))


def string_fields(step: Step) -> list[str]:
    """Every field path in a step that renders as reviewable text."""
    out = []
    if step.message is not None:
        out.append("message")
    if step.reasoning_content:
        out.append("reasoning_content")
    for i, c in enumerate(step.tool_calls or []):
        out += [f"tool_calls[{i}].function_name", f"tool_calls[{i}].arguments"]
    if step.observation:
        for i, r in enumerate(step.observation.results):
            if r.content is not None:
                out.append(f"observation.results[{i}].content")
    return out
