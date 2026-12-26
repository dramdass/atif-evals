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


_TRAJ_NAMES = (
    "trajectory.json",
    "trajectory.atif.jsonl",
    "trajectory.atif-e.jsonl",
    "trajectory.atif.jsonl.gz",
    "trajectory.atif-e.jsonl.gz",
)
_V2_TRAJ_NAMES = _TRAJ_NAMES[1:]
_MAX_WALK_DEPTH = 32


def _open_rel_dir(root_fd: int, rel_parts: tuple[str, ...]) -> int:
    """Walk rel_parts step-by-step from root_fd using O_NOFOLLOW | O_DIRECTORY | O_NONBLOCK."""
    cur_fd = os.dup(root_fd)
    try:
        for part in rel_parts:
            nxt_fd = atif.open_dir_nofollow(part, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _result(trial_fd: int) -> dict:
    try:
        raw = atif.read_regular_bytes(Path("result.json"), dir_fd=trial_fd)
    except atif.AtifError as exc:
        raise ValueError(str(exc)) from exc
    data = atif.loads_strict_json(raw)
    if not isinstance(data, dict):
        raise ValueError("result.json must contain an object")
    return data


def _reward(trial_fd: int, result: dict) -> float | None:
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
    verifier_fd: int | None = None
    try:
        verifier_fd = atif.open_dir_nofollow("verifier", dir_fd=trial_fd)
        return finite(atif.read_regular_bytes(Path("reward.txt"), dir_fd=verifier_fd).decode("utf-8").strip())
    except (atif.AtifError, OSError, UnicodeDecodeError):
        return None
    finally:
        if verifier_fd is not None:
            os.close(verifier_fd)


def _agent(result: dict, t: Trajectory) -> str:
    info = result.get("agent_info")
    info = info if isinstance(info, dict) else {}
    model_info = info.get("model_info")
    model_info = model_info if isinstance(model_info, dict) else {}
    model = model_info.get("name") or t.agent.model_name
    if info.get("name"):
        return f"{info['name']}/{model}" if model else info["name"]
    return f"{t.agent.name}/{t.agent.model_name}" if t.agent.model_name else t.agent.name


def _has_real_dir(parent_fd: int, name: str) -> bool:
    try:
        fd = atif.open_dir_nofollow(name, dir_fd=parent_fd)
    except atif.AtifError:
        return False
    os.close(fd)
    return True


def _is_trial_dir(dir_fd: int, names: set[str]) -> bool:
    if "agent" in names:
        try:
            agent_fd = atif.open_dir_nofollow("agent", dir_fd=dir_fd)
        except atif.AtifError:
            agent_fd = None
        if agent_fd is not None:
            try:
                with os.scandir(agent_fd) as entries:
                    if any(entry.name in _TRAJ_NAMES for entry in entries):
                        return True
            finally:
                os.close(agent_fd)
    if "result.json" in names and (_has_real_dir(dir_fd, "agent") or _has_real_dir(dir_fd, "verifier")):
        return True
    return False


def _walk_trial_rels(src_fd: int) -> list[tuple[str, ...]]:
    found: set[tuple[str, ...]] = set()
    visited: set[tuple[int, int]] = set()

    def walk(cur_fd: int, rel: tuple[str, ...], depth: int) -> None:
        if depth > _MAX_WALK_DEPTH:
            return
        st = os.fstat(cur_fd)
        key = (st.st_dev, st.st_ino)
        if key in visited:
            return
        visited.add(key)
        with os.scandir(cur_fd) as entries:
            entry_names = sorted(entry.name for entry in entries)
        name_set = set(entry_names)
        is_trial = _is_trial_dir(cur_fd, name_set)
        if is_trial:
            found.add(rel)
        for name in entry_names:
            if is_trial and name in ("agent", "verifier"):
                continue
            try:
                child_fd = atif.open_dir_nofollow(name, dir_fd=cur_fd)
            except atif.AtifError:
                continue
            try:
                walk(child_fd, rel + (name,), depth + 1)
            finally:
                os.close(child_fd)

    walk(src_fd, (), 0)
    return sorted(found)


def _trials(src: Path):
    """Trial directories under src: src itself, a job, or a tree of jobs."""
    src = Path(src)
    try:
        src_fd = atif.open_dir_nofollow(src)
    except atif.AtifError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return
        raise
    try:
        rels = _walk_trial_rels(src_fd)
    finally:
        os.close(src_fd)
    for rel in rels:
        yield src.joinpath(*rel) if rel else src


def _load(path: Path, *, dir_fd: int | None = None) -> tuple[Trajectory, list[str]]:
    """Validate against Harbor's ATIF model, dropping fields the schema forbids; returns what was dropped."""
    data = atif.loads_strict_json(atif.read_regular_bytes(path, dir_fd=dir_fd))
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
    src_fd = atif.open_dir_nofollow(src)
    out: list[tuple[Path, Trajectory]] = []
    try:
        for rel in _walk_trial_rels(src_fd):
            trial = src.joinpath(*rel) if rel else src
            try:
                trial_fd = _open_rel_dir(src_fd, rel)
            except atif.AtifError:
                print(f"skipping {trial.name}: unable to open trial directory safely", file=sys.stderr)
                continue
            try:
                try:
                    agent_fd = atif.open_dir_nofollow("agent", dir_fd=trial_fd)
                except atif.AtifError:
                    print(f"skipping {trial.name}: no agent/trajectory.json", file=sys.stderr)
                    continue
                try:
                    with os.scandir(agent_fd) as entries:
                        agent_names = {entry.name for entry in entries}
                    if "trajectory.json" not in agent_names:
                        if any(n in agent_names for n in _V2_TRAJ_NAMES):
                            print(f"skipping {trial.name}: ATIF v2-only capture is not supported; provide a v1 snapshot", file=sys.stderr)
                        else:
                            print(f"skipping {trial.name}: no agent/trajectory.json", file=sys.stderr)
                        continue
                    try:
                        t, dropped = _load(Path("trajectory.json"), dir_fd=agent_fd)
                    except (atif.AtifError, OSError, UnicodeDecodeError, ValueError, ValidationError, json.JSONDecodeError):
                        print(f"skipping {trial.name}: not valid ATIF", file=sys.stderr)
                        continue
                finally:
                    os.close(agent_fd)
                result_error = False
                try:
                    result = _result(trial_fd)
                except (ValueError, OSError, UnicodeDecodeError):
                    result, result_error = {}, True
                    print(f"warning: {trial.name}: missing or invalid trial result", file=sys.stderr)
                exception_info = result.get("exception_info")
                exc = exception_info.get("exception_type") if isinstance(exception_info, dict) else None
                proposed = result.get("trial_name") or trial.name
                t.trajectory_id = proposed if isinstance(proposed, str) else trial.name
                t.extra = {**(t.extra or {}), "task_id": result.get("task_name") or trial.name.rsplit("__", 1)[0],
                           "harbor": {"agent": _agent(result, t), "reward": None if result_error else _reward(trial_fd, result),
                                      "exception": exc, **({"result_error": True} if result_error else {}),
                                      **({"dropped": dropped} if dropped else {})}}
                out.append((trial, t))
            finally:
                os.close(trial_fd)
    finally:
        os.close(src_fd)
    counts = Counter(t.trajectory_id for _, t in out)
    for trial, t in out:
        if counts[t.trajectory_id] > 1:
            suffix = hashlib.sha256(trial.relative_to(src).as_posix().encode()).hexdigest()[:12]
            t.extra["harbor"]["trial_name"] = t.trajectory_id
            t.trajectory_id = f"{t.trajectory_id}--{suffix}"
    return [trajectory for _, trajectory in out]
