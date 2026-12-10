"""Harbor job directories: one trajectory per trial, with the verifier's outcome in extra."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from harbor.models.trajectories import Trajectory
from pydantic import ValidationError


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
    model = (info.get("model_info") or {}).get("name") or t.agent.model_name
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


def _load(path: Path) -> tuple[Trajectory, list[str]]:
    """Validate against Harbor's ATIF model, dropping fields the schema forbids; returns what was dropped."""
    data = json.loads(path.read_text())
    dropped: list[str] = []
    for _ in range(50):
        try:
            return Trajectory.model_validate(data), dropped
        except ValidationError as e:
            extras = [err["loc"] for err in e.errors() if err["type"] == "extra_forbidden"]
            if not extras:
                raise
            for loc in extras:
                node = data
                for k in loc[:-1]:
                    node = node[k]
                node.pop(loc[-1], None)
                dropped.append(".".join(str(k) for k in loc))
    raise ValueError(f"{path}: too many fields outside the ATIF schema")


def convert(src: Path) -> list[Trajectory]:
    out = []
    for trial in _trials(Path(src)):
        traj = trial / "agent" / "trajectory.json"
        if not traj.exists():
            print(f"skipping {trial.name}: no agent/trajectory.json", file=sys.stderr)
            continue
        try:
            t, dropped = _load(traj)
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            print(f"skipping {trial.name}: not valid ATIF ({str(e).splitlines()[0][:120]})", file=sys.stderr)
            continue
        result = _result(trial)
        exc = (result.get("exception_info") or {}).get("exception_type")
        t.trajectory_id = result.get("trial_name") or trial.name
        t.extra = {**(t.extra or {}), "task_id": result.get("task_name") or trial.name.rsplit("__", 1)[0],
                   "harbor": {"agent": _agent(result, t), "reward": _reward(trial, result), "exception": exc,
                              **({"dropped": dropped} if dropped else {})}}
        out.append(t)
    return out
