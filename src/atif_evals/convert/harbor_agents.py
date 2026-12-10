"""Harness session files to ATIF through Harbor's own agent converters.

These call private Harbor methods, so harbor is pinned in pyproject.toml.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path

from harbor.models.trajectories import Trajectory

logging.getLogger("harbor").setLevel(logging.ERROR)


def _session_id(src: Path) -> str:
    """The session ID the log records, else the file name: never a temp-dir name."""
    for line in src.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = e.get("session_id") or e.get("sessionId")
        if sid:
            return str(sid)
    return src.stem


def claude(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.claude_code import ClaudeCode

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "sessions" / _session_id(src)
        sess.mkdir(parents=True)
        shutil.copy(src, sess / "session.jsonl")
        t = ClaudeCode(logs_dir=tmp)._convert_events_to_trajectory(sess, logs_dir=tmp)
    return [t] if t else []


def pi(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.pi import Pi

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "pi" / "sessions"
        sess.mkdir(parents=True)
        shutil.copy(src, sess / src.name)
        loaded = Pi(logs_dir=tmp)._load_trajectory()
    return [loaded[0]] if loaded else []


def codex(src: Path) -> list[Trajectory]:
    from harbor.agents.installed.codex import Codex

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sess = tmp / "sessions" / "2026" / "01" / "01"
        sess.mkdir(parents=True)
        shutil.copy(src, sess / (src.name if src.name.startswith("rollout-") else f"rollout-{src.name}"))
        t = Codex(logs_dir=tmp).convert_trajectory(tmp)
    return [t] if t else []


FORMATS = {"claude-session": claude, "claude-stream": claude, "pi-session": pi, "codex-session": codex}
