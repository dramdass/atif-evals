"""Load ATIF trajectories and address the text inside their steps."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import zipfile
import zlib
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Step, Trajectory
from pydantic import ValidationError

MAX_BYTES = 64 * 1024 * 1024
MAX_SESSION_BYTES = 200 * 1024 * 1024
MAX_EVAL_LOG_BYTES = 200 * 1024 * 1024
MAX_EVAL_LOG_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_EVAL_LOG_ENTRIES = 10_000
_V2_SUFFIXES = (".atif.jsonl", ".atif-e.jsonl", ".atif.jsonl.gz", ".atif-e.jsonl.gz")


class AtifError(Exception):
    pass


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant: {value}")


# One JSON escape: a surrogate pair, a lone surrogate, or any other escaped character.
_JSON_ESCAPE = re.compile(
    r"\\(?:u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|(u[dD][89a-fA-F][0-9a-fA-F]{2})|.)", re.S)
# str.splitlines() breaks on these, but JSON strings may hold them unescaped.
_UNICODE_BREAKS = {0x85: "\\u0085", 0x2028: "\\u2028", 0x2029: "\\u2029"}


def replace_lone_surrogates(text: str) -> str:
    """Replace escaped lone surrogates in JSON text with U+FFFD.

    Harnesses that cut strings by UTF-16 unit leave half an emoji behind. Python's parser accepts
    it, but the result can't be encoded, hashed or served. Offsets don't move: one code point
    replaces one.
    """
    if "\\ud" not in text and "\\uD" not in text:
        return text
    return _JSON_ESCAPE.sub(lambda m: "\\ufffd" if m.group(1) else m.group(0), text)


def jsonl_lines(text: str) -> list[str]:
    """Lines of JSONL text. Unlike str.splitlines(), only a newline ends a record."""
    return text.split("\n")


def escape_unicode_breaks(text: str) -> str:
    """Escape raw U+0085, U+2028 and U+2029 in JSON text, for parsers that call str.splitlines()."""
    return text.translate(_UNICODE_BREAKS)


def loads_strict_json(raw: bytes | str):
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(replace_lone_surrogates(raw), parse_constant=_reject_nonfinite)
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply") from exc


def open_dir_nofollow(path: Path | str, *, dir_fd: int | None = None) -> int:
    """Open a local directory without following the final symlink or blocking on FIFOs."""
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK") and hasattr(os, "O_DIRECTORY")):
        raise AtifError("secure local directory input requires POSIX directory opens")
    target: Path | str = path
    if dir_fd is not None:
        p = Path(path)
        if p.is_absolute() or len(p.parts) != 1 or p.name in ("", ".", ".."):
            raise AtifError(f"{path}: expected a single relative directory name")
        target = p.name
    try:
        return os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except (OSError, NotImplementedError) as exc:
        raise AtifError(f"{path}: {exc}") from exc


def read_regular_bytes(path: Path | str, limit: int = MAX_BYTES, *, dir_fd: int | None = None) -> bytes:
    """Open once without following the final symlink or blocking on FIFOs, verify regular file, read bounded bytes."""
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK")):
        raise AtifError("secure local file input requires POSIX no-follow file opens")
    target: Path | str = path
    if dir_fd is not None:
        p = Path(path)
        if p.is_absolute() or len(p.parts) != 1 or p.name in ("", ".", ".."):
            raise AtifError(f"{path}: expected a single relative filename")
        target = p.name
    fd: int | None = None
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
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


def require_complete_log(log, src) -> None:
    """Refuse a log whose run failed or that has unscored samples."""
    if log.status != "success":
        raise AtifError(f"{src}: eval status is {log.status!r}, not 'success'")
    samples = log.samples or []
    if not samples:
        raise AtifError(f"{src}: eval log has no samples")
    names = set().union(*(s.scores or {} for s in samples))
    bad = [str(s.id) for s in samples if s.error or not s.scores or set(s.scores) != names]
    if bad:
        raise AtifError(f"{src}: {len(bad)} of {len(samples)} samples have errors or missing scores")


def read_local_eval_log(
    path: Path | str,
    *,
    header_only: bool = False,
    max_bytes: int = MAX_EVAL_LOG_BYTES,
    max_uncompressed_bytes: int = MAX_EVAL_LOG_UNCOMPRESSED_BYTES,
    max_entries: int = MAX_EVAL_LOG_ENTRIES,
    dir_fd: int | None = None,
):
    """Read a local Inspect .eval/.json log safely without fsspec, symlinks, or ZIP bombs."""
    from inspect_ai.log import read_eval_log

    raw = read_regular_bytes(Path(path), max_bytes, dir_fd=dir_fd)
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                infos = zf.infolist()
                if len(infos) > max_entries:
                    raise AtifError(f"{path}: eval archive exceeds {max_entries} entries")
                declared_total = 0
                actual_total = 0
                for info in infos:
                    if info.flag_bits & 0x1:
                        raise AtifError(f"{path}: encrypted eval archive entries are not supported")
                    if info.file_size < 0:
                        raise AtifError(f"{path}: invalid eval archive entry size")
                    declared_total += info.file_size
                    if declared_total > max_uncompressed_bytes:
                        raise AtifError(f"{path}: eval archive uncompressed size exceeds {max_uncompressed_bytes} bytes")
                    with zf.open(info, "r") as member:
                        while True:
                            chunk = member.read(65536)
                            if not chunk:
                                break
                            actual_total += len(chunk)
                            if actual_total > max_uncompressed_bytes:
                                raise AtifError(f"{path}: eval archive uncompressed size exceeds {max_uncompressed_bytes} bytes")
        except AtifError:
            raise
        except (zipfile.BadZipFile, zlib.error, RuntimeError, ValueError, OSError) as exc:
            raise AtifError(f"{path}: invalid eval archive: {exc}") from exc
        fmt = "eval"
    elif raw.lstrip()[:1] == b"{":
        try:
            loads_strict_json(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise AtifError(f"{path}: invalid JSON eval log: {exc}") from exc
        fmt = "json"
    else:
        raise AtifError(f"{path}: unsupported local eval log format")
    try:
        return read_eval_log(io.BytesIO(raw), header_only=header_only, format=fmt)
    except Exception as exc:
        raise AtifError(f"{path}: unable to read eval log: {exc}") from exc


def load(path: Path, *, dir_fd: int | None = None) -> Trajectory:
    path = Path(path)
    if path.name.endswith(_V2_SUFFIXES):
        raise AtifError("ATIF v2 is not supported by this release; provide a v1 trajectory.json snapshot")
    try:
        raw = read_regular_bytes(path, MAX_BYTES, dir_fd=dir_fd)
        data = loads_strict_json(raw)
        if isinstance(data, dict) and str(data.get("schema_version", "")).startswith("ATIF-v2"):
            raise AtifError("ATIF v2 is not supported by this release; provide a v1 snapshot")
        return Trajectory.model_validate(data)
    except AtifError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, ValidationError) as e:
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
                         separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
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
    if (isinstance(v, list) and v
            and all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text", ""), str) for p in v)):
        return "\n".join(p.get("text", "") for p in v)
    return None


def canonical(v: Any) -> str:
    """The text a field shows: strings as-is, anything else as canonical JSON.

    Line endings become \n and NULs are dropped, matching what a browser shows.
    """
    if not isinstance(v, str):
        v = _plain(v)
        text = _text_parts(v)
        v = text if text is not None else json.dumps(v, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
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
