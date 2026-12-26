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
    with src.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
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
    with src.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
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


def gemini(src: Path) -> list[Trajectory]:
    """Use the pinned Harbor converter for legacy JSON and current JSONL."""
    from harbor.agents.installed.gemini_cli import GeminiCli

    with TemporaryDirectory() as tmp:
        agent = GeminiCli(logs_dir=Path(tmp))
        session = agent._load_gemini_session(src)
        if not session:
            return []
        if not session.get("sessionId") or session["sessionId"] == "unknown":
            session["sessionId"] = src.stem
        trajectory = agent._convert_gemini_to_atif(session)
        return [trajectory] if trajectory else []
