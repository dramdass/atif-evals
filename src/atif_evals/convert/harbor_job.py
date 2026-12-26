"""Harbor job directories: one trajectory per trial, with the verifier's outcome in extra."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory
from pydantic import ValidationError

from .. import atif


def _result(trial: Path) -> dict:
    f = trial / "result.json"
    try:
        raw = atif.read_regular_bytes(f)
    except atif.AtifError as exc:
        raise ValueError(str(exc)) from exc
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("result.json must contain an object")
    return data


def _reward(trial: Path, result: dict) -> float | None:
    def finite(value):
        if isinstance(value, bool):
            return None
        try:
            n = float(value)
            return n if math.isfinite(n) else None
        except (TypeError, ValueError, OverflowError):
            return None
    verifier = result.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    if isinstance(rewards, dict) and "reward" in rewards:
        value = finite(rewards["reward"])
        if value is not None:
            return value
    txt = trial / "verifier" / "reward.txt"
    try:
        return finite(atif.read_regular_bytes(txt).decode("utf-8").strip())
    except (atif.AtifError, OSError, UnicodeDecodeError):
        return None


def _agent(result: dict, t: Trajectory) -> str:
    info = result.get("agent_info")
    info = info if isinstance(info, dict) else {}
    model_info = info.get("model_info")
    model_info = model_info if isinstance(model_info, dict) else {}
    model = model_info.get("name") or t.agent.model_name
    if info.get("name"):
        return f"{info['name']}/{model}" if model else info["name"]
    return f"{t.agent.name}/{t.agent.model_name}" if t.agent.model_name else t.agent.name


def _trials(src: Path):
    """Trial directories under src: src itself, a job, or a tree of jobs."""
    src = Path(src)
    src_resolved = src.resolve()
    found = set()
    for name in ("trajectory.json", "trajectory.atif.jsonl", "trajectory.atif-e.jsonl",
                 "trajectory.atif.jsonl.gz", "trajectory.atif-e.jsonl.gz"):
        for artifact in src.rglob(name):
            if artifact.parent.name == "agent":
                trial = artifact.parent.parent
                if trial.is_relative_to(src) and trial.resolve().is_relative_to(src_resolved):
                    found.add(trial)
    for result in src.rglob("result.json"):
        trial = result.parent
        if (trial.is_relative_to(src) and trial.resolve().is_relative_to(src_resolved)
                and ((trial / "agent").is_dir() or (trial / "verifier").is_dir())):
            found.add(trial)
    yield from sorted(found)


def _load(path: Path) -> tuple[Trajectory, list[str]]:
    """Validate against Harbor's ATIF model, dropping fields the schema forbids; returns what was dropped."""
    data = json.loads(atif.read_regular_bytes(path).decode("utf-8"))
    dropped: list[str] = []
    for _ in range(50):
        try:
            return Trajectory.model_validate(data), dropped
        except ValidationError as e:
            extras = [err["loc"] for err in e.errors() if err["type"] == "extra_forbidden"]
            if not extras:
                raise
            changed = False
            for loc in extras:
                if not loc:
                    continue
                node = data
                try:
                    for k in loc[:-1]:
                        if isinstance(node, dict):
                            node = node[k]
                        elif isinstance(node, list) and type(k) is int:
                            node = node[k]
                        else:
                            raise TypeError("unexpected node type")
                    if isinstance(node, dict) and loc[-1] in node:
                        node.pop(loc[-1], None)
                        dropped.append(".".join(str(k) for k in loc))
                        changed = True
                except (KeyError, IndexError, TypeError):
                    continue
            if not changed:
                raise
    raise ValueError(f"{path}: too many fields outside the ATIF schema")


def convert(src: Path) -> list[Trajectory]:
    src = Path(src)
    out: list[tuple[Path, Trajectory]] = []
    for trial in _trials(src):
        traj = trial / "agent" / "trajectory.json"
        if not traj.exists():
            if any((traj.parent / n).exists() for n in (
                "trajectory.atif.jsonl", "trajectory.atif-e.jsonl",
                "trajectory.atif.jsonl.gz", "trajectory.atif-e.jsonl.gz",
            )):
                print(f"skipping {trial.name}: ATIF v2-only capture is not supported; provide a v1 snapshot", file=sys.stderr)
            else:
                print(f"skipping {trial.name}: no agent/trajectory.json", file=sys.stderr)
            continue
        try:
            t, dropped = _load(traj)
        except (atif.AtifError, OSError, ValueError, ValidationError, json.JSONDecodeError):
            print(f"skipping {trial.name}: not valid ATIF", file=sys.stderr)
            continue
        result_error = False
        try:
            result = _result(trial)
        except (ValueError, OSError):
            result, result_error = {}, True
            print(f"warning: {trial.name}: missing or invalid trial result", file=sys.stderr)
        exception_info = result.get("exception_info")
        exc = exception_info.get("exception_type") if isinstance(exception_info, dict) else None
        proposed = result.get("trial_name") or trial.name
        t.trajectory_id = proposed if isinstance(proposed, str) else trial.name
        t.extra = {**(t.extra or {}), "task_id": result.get("task_name") or trial.name.rsplit("__", 1)[0],
                   "harbor": {"agent": _agent(result, t), "reward": None if result_error else _reward(trial, result),
                              "exception": exc, **({"result_error": True} if result_error else {}),
                              **({"dropped": dropped} if dropped else {})}}
        out.append((trial, t))
    counts = Counter(t.trajectory_id for _, t in out)
    for trial, t in out:
        if counts[t.trajectory_id] > 1:
            suffix = hashlib.sha256(trial.relative_to(src).as_posix().encode()).hexdigest()[:12]
            t.extra["harbor"]["trial_name"] = t.trajectory_id
            t.trajectory_id = f"{t.trajectory_id}--{suffix}"
    return [trajectory for _, trajectory in out]
