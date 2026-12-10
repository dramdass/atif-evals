"""Convert agent logs to ATIF files."""
from __future__ import annotations

import json
from pathlib import Path

from harbor.models.trajectories import Step, Trajectory

from .. import atif
from . import harbor_agents, harbor_job, inspect_log, openai_chat, otel

FORMATS = {**harbor_agents.FORMATS, "openai-chat": openai_chat.convert,
           "inspect-log": inspect_log.convert, "otel": otel.convert, "harbor-job": harbor_job.convert}


def _with_prompt(t: Trajectory, prompt: str) -> Trajectory:
    data = t.model_dump(mode="json", exclude_none=True)
    data["steps"] = [{"step_id": 1, "source": "user", "message": prompt}] + data["steps"]
    for i, s in enumerate(data["steps"], 1):
        s["step_id"] = i
    return Trajectory.model_validate(data)


def convert(src: Path, fmt: str, out_dir: Path, prompt: str | None = None,
            task_id: str | None = None) -> list[Path]:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; known: {', '.join(sorted(FORMATS))}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for t in FORMATS[fmt](Path(src)):
        if prompt is not None:
            t = _with_prompt(t, prompt)
        if task_id is not None:
            t.extra = {**(t.extra or {}), "task_id": task_id}
        p = out_dir / f"{atif.traj_id(t, Path(src))}.json"
        p.write_text(json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False) + "\n")
        atif.load(p)
        written.append(p)
    return written
