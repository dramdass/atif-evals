"""Harbor job directories: one trajectory per trial, with the verifier's outcome in extra."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from harbor.models.trajectories import Trajectory


def _result(trial: Path) -> dict:
    f = trial / "result.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _reward(trial: Path, result: dict) -> float | None:
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    if "reward" in rewards:
        return float(rewards["reward"])
    txt = trial / "verifier" / "reward.txt"
    try:
        return float(txt.read_text().strip()) if txt.exists() else None
    except ValueError:
        return None


def _agent(result: dict, t: Trajectory) -> str:
    info = result.get("agent_info") or {}
    model = (info.get("model_info") or {}).get("name")
    if info.get("name"):
        return f"{info['name']}/{model}" if model else info["name"]
    return f"{t.agent.name}/{t.agent.model_name}" if t.agent.model_name else t.agent.name


def _trials(src: Path):
    """Trial directories under src: src itself, a job, or a tree of jobs."""
    if (src / "result.json").exists() and (src / "agent").is_dir():
        yield src
        return
    for result in sorted(src.rglob("result.json")):
        trial = result.parent
        if (trial / "agent").is_dir() or (trial / "verifier").is_dir():
            yield trial


def convert(src: Path) -> list[Trajectory]:
    out = []
    for trial in _trials(Path(src)):
        traj = trial / "agent" / "trajectory.json"
        if not traj.exists():
            print(f"skipping {trial.name}: no agent/trajectory.json", file=sys.stderr)
            continue
        t = Trajectory.model_validate_json(traj.read_text())
        result = _result(trial)
        exc = (result.get("exception_info") or {}).get("exception_type")
        t.trajectory_id = result.get("trial_name") or trial.name
        t.extra = {**(t.extra or {}), "task_id": result.get("task_name") or trial.name.rsplit("__", 1)[0],
                   "harbor": {"agent": _agent(result, t), "reward": _reward(trial, result), "exception": exc}}
        out.append(t)
    return out
