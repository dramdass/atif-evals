"""Harness session files to ATIF through Harbor's own agent converters.

These call private Harbor methods, so harbor is pinned in pyproject.toml.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif

logging.getLogger("harbor").setLevel(logging.ERROR)
# Raw agent session logs (diffs, tool outputs) routinely exceed normalized ATIF sizes.
MAX_SESSION_BYTES = atif.MAX_SESSION_BYTES


def _safe_session_component(sid: str) -> str:
    # This identifier becomes a directory under the private temp root.
    # Reject path components instead of permitting traversal or an absolute path.
    if not sid or sid in {".", ".."} or any(c in sid for c in ("/", "\\", "\x00")):
        raise ValueError("unsafe session identity")
    return sid


def _read_session(src: Path) -> bytes:
    text = atif.read_regular_bytes(src, MAX_SESSION_BYTES).decode("utf-8")
    return atif.replace_lone_surrogates(text).encode("utf-8")


def _session_id(src: Path, raw: bytes | None = None) -> str:
    """The session ID the log records, else the file name: never a temp-dir name."""
    data = raw if raw is not None else atif.read_regular_bytes(src, MAX_SESSION_BYTES)
    for line in atif.jsonl_lines(data.decode("utf-8")):
        try:
            e = atif.loads_strict_json(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(e, dict):
            continue
        sid = e.get("session_id") or e.get("sessionId")
        if sid:
            return _safe_session_component(str(sid))
    return _safe_session_component(src.stem)


def claude(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.claude_code import ClaudeCode

    raw = _read_session(src)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "sessions" / _session_id(src, raw)
        sess.mkdir(parents=True)
        (sess / "session.jsonl").write_bytes(raw)
        t = ClaudeCode(logs_dir=tmp)._convert_events_to_trajectory(sess, logs_dir=tmp)
    return [t] if t else []


def pi(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.pi import Pi

    raw = _read_session(src)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "pi" / "sessions"
        sess.mkdir(parents=True)
        (sess / src.name).write_bytes(raw)
        loaded = Pi(logs_dir=tmp)._load_trajectory()
    return [loaded[0]] if loaded else []


def codex(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.codex import Codex

    raw = _read_session(src)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "sessions" / "2026" / "01" / "01"
        sess.mkdir(parents=True)
        (sess / (src.name if src.name.startswith("rollout-") else f"rollout-{src.name}")).write_bytes(raw)
        t = Codex(logs_dir=tmp).convert_trajectory(tmp)
    return [t] if t else []


FORMATS = {"claude-session": claude, "claude-stream": claude, "pi-session": pi, "codex-session": codex}
