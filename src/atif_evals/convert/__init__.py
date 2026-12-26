"""Convert agent logs to ATIF files."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif
from . import harbor_agents, harbor_job, inspect_log, interaction, openai_chat, otel

FORMATS = {**harbor_agents.FORMATS, "openai-chat": openai_chat.convert,
           "inspect-log": inspect_log.convert, "otel": otel.convert, "harbor-job": harbor_job.convert,
           "gemini-session": interaction.gemini, "antigravity-transcript": interaction.antigravity,
           "claude-history": interaction.claude_history, "atif": lambda src: [atif.load(src)]}


def _with_prompt(t: Trajectory, prompt: str) -> Trajectory:
    data = t.model_dump(mode="json", exclude_none=True)
    data["steps"] = [{"step_id": 1, "source": "user", "message": prompt}] + data["steps"]
    for i, s in enumerate(data["steps"], 1):
        s["step_id"] = i
    return Trajectory.model_validate(data)


def iter_trajectories(src: Path, fmt: str, prompt: str | None = None,
                      task_id: str | None = None):
    """Normalize to validated ATIF models in memory, without writing raw trace files."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; known: {', '.join(sorted(FORMATS))}")
    seen = set()
    for t in FORMATS[fmt](Path(src)):
        tid = atif.traj_id(t, Path(src))
        if tid in seen:
            raise ValueError("duplicate trajectory ID in conversion")
        seen.add(tid)
        if prompt is not None:
            t = _with_prompt(t, prompt)
        if task_id is not None:
            t.extra = {**(t.extra or {}), "task_id": task_id}
        yield t


def convert(src: Path, fmt: str, out_dir: Path, prompt: str | None = None,
            task_id: str | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    seen = set()
    for t in iter_trajectories(src, fmt, prompt, task_id):
        tid = atif.traj_id(t, Path(src))
        if not tid or tid in {".", ".."} or any(c in tid for c in ("/", "\\", "\x00")):
            raise ValueError("unsafe trajectory ID for output filename")
        if tid in seen:
            raise ValueError("duplicate trajectory ID in conversion")
        seen.add(tid)
        p = out_dir / f"{tid}.json"
        if p.is_symlink():
            raise ValueError("refusing to write a trajectory through a symlink")
        p.write_text(json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False) + "\n")
        atif.load(p)
        written.append(p)
    return written
