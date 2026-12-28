"""Human collaboration capture formats with explicit partial-trace provenance."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif

MAX_SESSION_BYTES = atif.MAX_SESSION_BYTES


def _project(steps: list[dict], sid: str, name: str, kind: str) -> Trajectory:
    for i, step in enumerate(steps, 1):
        step["step_id"] = i
    return Trajectory.model_validate({
        "schema_version": "ATIF-v1.8", "trajectory_id": sid,
        "agent": {"name": name, "version": "unknown"},
        "extra": {"capture_kind": kind, "partial_capture": True},
        "steps": steps,
    })


def claude_history(src: Path) -> list[Trajectory]:
    """Project indexed human display inputs, never paste contents or project paths."""
    sessions: dict[str, list[dict]] = defaultdict(list)
    raw = atif.read_regular_bytes(src, MAX_SESSION_BYTES)
    for line in atif.jsonl_lines(raw.decode("utf-8")):
        if not line.strip():
            continue
        try:
            row = atif.loads_strict_json(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        sid, message = row.get("sessionId"), row.get("display")
        if not isinstance(sid, str) or not sid or not isinstance(message, str) or not message.strip():
            continue
        step = {"source": "user", "message": message}
        ms = row.get("timestamp")
        if type(ms) in (int, float):
            try:
                step["timestamp"] = datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()
            except (ValueError, OverflowError, OSError):
                pass
        sessions[sid].append(step)
    return [_project(steps, sid, "claude-history", "human-input-history") for sid, steps in sessions.items()]


def antigravity(src: Path) -> list[Trajectory]:
    """Project documented explicit user/model messages; tool results are not reconstructed."""
    steps = []
    raw = atif.read_regular_bytes(src, MAX_SESSION_BYTES)
    for line in atif.jsonl_lines(raw.decode("utf-8")):
        if not line.strip():
            continue
        try:
            row = atif.loads_strict_json(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("content"), str):
            continue
        if row.get("source") == "USER_EXPLICIT" and row.get("type") == "USER_INPUT":
            source = "user"
        elif row.get("source") == "MODEL":
            source = "agent"
        else:
            continue
        step = {"source": source, "message": row["content"]}
        if isinstance(row.get("created_at"), str):
            step["timestamp"] = row["created_at"]
        steps.append(step)
    if not steps:
        return []
    sid = (src.parents[2].name if len(src.parents) > 2 and src.name == "transcript.jsonl" else "") or src.stem
    return [_project(steps, sid, "antigravity", "message-projection")]


def _validate_gemini_json(text: str) -> None:
    if not text.strip():
        return
    try:
        atif.loads_strict_json(text)
        return
    except json.JSONDecodeError:
        pass
    for line in atif.jsonl_lines(text):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            atif.loads_strict_json(stripped)
        except json.JSONDecodeError:
            continue


def gemini(src: Path) -> list[Trajectory]:
    """Use the pinned Harbor converter for legacy JSON and current JSONL."""
    from harbor.agents.installed.gemini_cli import GeminiCli

    src = Path(src)
    raw = atif.read_regular_bytes(src, MAX_SESSION_BYTES)
    # Harbor's loader splits on every Unicode line break and skips the halves it can't parse.
    text = atif.escape_unicode_breaks(atif.replace_lone_surrogates(raw.decode("utf-8")))
    _validate_gemini_json(text)
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        staged = tmp_path / "session.jsonl"
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(text.encode("utf-8"))
        finally:
            if fd >= 0:
                os.close(fd)
        agent = GeminiCli(logs_dir=tmp_path)
        session = agent._load_gemini_session(staged)
        if not session:
            return []
        if not session.get("sessionId") or session["sessionId"] == "unknown":
            session["sessionId"] = src.stem
        trajectory = agent._convert_gemini_to_atif(session)
        return [trajectory] if trajectory else []
