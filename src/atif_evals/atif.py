"""Load ATIF trajectories and address the text inside their steps."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Step, Trajectory
from pydantic import ValidationError

MAX_BYTES = 64 * 1024 * 1024
_V2_SUFFIXES = (".atif.jsonl", ".atif-e.jsonl", ".atif.jsonl.gz", ".atif-e.jsonl.gz")


class AtifError(Exception):
    pass


def read_regular_bytes(path: Path | str, limit: int = MAX_BYTES, *, dir_fd: int | None = None) -> bytes:
    """Open once without following the final symlink or blocking on FIFOs, verify regular file, read bounded bytes."""
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK")):
        raise AtifError("secure local file input requires POSIX no-follow file opens")
    fd: int | None = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AtifError(f"{path}: expected a regular local file")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            data = handle.read(limit + 1)
    except AtifError:
        raise
    except (OSError, NotImplementedError) as exc:
        raise AtifError(f"{path}: {exc}") from exc
    finally:
        if fd is not None:
            os.close(fd)
    if len(data) > limit:
        raise AtifError(f"{path}: input exceeds {limit} bytes")
    return data


def load(path: Path, *, dir_fd: int | None = None) -> Trajectory:
    path = Path(path)
    if path.name.endswith(_V2_SUFFIXES):
        raise AtifError("ATIF v2 is not supported by this release; provide a v1 trajectory.json snapshot")
    try:
        raw = read_regular_bytes(path, MAX_BYTES, dir_fd=dir_fd)
        data = json.loads(raw.decode("utf-8"))
        if isinstance(data, dict) and str(data.get("schema_version", "")).startswith("ATIF-v2"):
            raise AtifError("ATIF v2 is not supported by this release; provide a v1 snapshot")
        return Trajectory.model_validate(data)
    except AtifError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as e:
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
    d = Path(d)
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK") and hasattr(os, "O_DIRECTORY")):
        raise AtifError("secure local directory input requires POSIX directory opens")
    dir_fd: int | None = None
    try:
        dir_fd = os.open(d, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_DIRECTORY)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise AtifError(f"{d}: {exc}") from exc
    out: dict[str, tuple[Path, Trajectory]] = {}
    try:
        with os.scandir(dir_fd) as entries:
            names = sorted(entry.name for entry in entries)
        name_set = set(names)
        for suffix, msg in (
            (".atif.jsonl", "ATIF v2 snapshot without a v1 counterpart is not supported"),
            (".atif.jsonl.gz", "ATIF v2 snapshot without a v1 counterpart is not supported"),
            (".atif-e.jsonl", "ATIF v2 event stream without a v1 snapshot is not supported"),
            (".atif-e.jsonl.gz", "ATIF v2 event stream without a v1 snapshot is not supported"),
        ):
            for name in names:
                if name.endswith(suffix) and (name.removesuffix(suffix) + ".json") not in name_set:
                    raise AtifError(msg)
        for name in names:
            if not name.endswith(".json"):
                continue
            p = d / name
            try:
                t = load(Path(name), dir_fd=dir_fd)
            except AtifError as exc:
                raise AtifError(f"{p}: {exc}") from exc
            i = traj_id(t, p)
            if i in out:
                raise AtifError(f"trajectory id {i!r} appears in both {out[i][0]} and {p}")
            out[i] = (p, t)
    finally:
        os.close(dir_fd)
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


_PART = re.compile(r"([A-Za-z][A-Za-z0-9_]*)(?:\[(\d+)\])?")
_STEP_FIELD = re.compile(
    r"message|reasoning_content|tool_calls\[(\d+)\]\.(function_name|arguments)|observation\.results\[(\d+)\]\.content"
)


def is_valid_field(field: Any) -> bool:
    return isinstance(field, str) and _STEP_FIELD.fullmatch(field) is not None


def _get(obj: Any, field: str) -> Any:
    if not isinstance(field, str) or not field:
        raise KeyError(field)
    if isinstance(obj, Step) and not is_valid_field(field):
        raise KeyError(field)
    for part in field.split("."):
        m = _PART.fullmatch(part)
        if not m:
            raise KeyError(field)
        name, idx = m.group(1), m.group(2)
        if name.startswith("_"):
            raise KeyError(field)
        if isinstance(obj, dict):
            obj = obj.get(name)
        else:
            fields = getattr(type(obj), "model_fields", None)
            if not isinstance(fields, dict) or name not in fields:
                raise KeyError(field)
            obj = getattr(obj, name)
        if idx is not None:
            if not isinstance(obj, (list, tuple)):
                raise KeyError(field)
            obj = obj[int(idx)]
        if obj is None:
            raise KeyError(field)
    return obj


def field_text(step: Step, field: str) -> str:
    if not is_valid_field(field):
        raise KeyError(field)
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
