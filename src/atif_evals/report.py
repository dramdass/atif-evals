"""Observed and corrected failure rates per agent from a Harbor job directory."""
from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

from . import atif
from .calibrate import _grader, calibration_for, corrected


def _read_optional_json(name: str, dir_fd: int) -> dict | None:
    try:
        raw = atif.read_regular_bytes(Path(name), dir_fd=dir_fd)
    except atif.AtifError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise
    doc = atif.loads_strict_json(raw)
    return doc if isinstance(doc, dict) else None


def _agent(trial_fd: int, trial_name: str) -> str:
    res = _read_optional_json("result.json", trial_fd)
    if res is not None:
        info = res.get("agent_info")
        if isinstance(info, dict):
            name = info.get("name")
            if isinstance(name, str) and name:
                model_info = info.get("model_info")
                model = model_info.get("name") if isinstance(model_info, dict) else None
                return f"{name}/{model}" if isinstance(model, str) and model else name
    cfg = _read_optional_json("config.json", trial_fd)
    if cfg is not None:
        agent = cfg.get("agent")
        if isinstance(agent, dict):
            name = agent.get("name")
            if isinstance(name, str) and name:
                return name
    return trial_name


def _trial_provenance(verifier_fd: int) -> tuple[dict[str, str | None], str | None] | None:
    try:
        logs_fd = atif.open_dir_nofollow("logs", dir_fd=verifier_fd)
    except atif.AtifError:
        return None
    try:
        with os.scandir(logs_fd) as entries:
            evals = sorted(e.name for e in entries if e.name.endswith(".eval"))
        if len(evals) != 1:
            return None
        log = atif.read_local_eval_log(Path(evals[0]), dir_fd=logs_fd)
    except atif.AtifError:
        return None
    finally:
        os.close(logs_fd)
    grader = _grader(log)
    hashes: dict[str, str | None] = {}
    for s in log.samples or []:
        for mode, sc in (s.scores or {}).items():
            h = (sc.metadata or {}).get("hash")
            if mode in hashes and hashes[mode] != h:
                hashes[mode] = None
            else:
                hashes[mode] = h if isinstance(h, str) and h else None
    return hashes, grader


def report(job_dir: Path, calibration: Path) -> str:
    cal = atif.loads_strict_json(atif.read_regular_bytes(calibration))
    if not isinstance(cal, dict) or not isinstance(cal.get("modes"), dict):
        raise ValueError("calibration.json must contain a modes object")
    rewards: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    provenances: dict[tuple[str, str], set[tuple[str, str | None] | None]] = defaultdict(set)
    job_fd = atif.open_dir_nofollow(Path(job_dir))
    try:
        with os.scandir(job_fd) as entries:
            trial_names = sorted(e.name for e in entries)
        for trial_name in trial_names:
            try:
                trial_fd = atif.open_dir_nofollow(trial_name, dir_fd=job_fd)
            except atif.AtifError:
                continue
            try:
                try:
                    verifier_fd = atif.open_dir_nofollow("verifier", dir_fd=trial_fd)
                except atif.AtifError:
                    continue
                try:
                    try:
                        raw_reward = atif.read_regular_bytes(Path("reward.json"), dir_fd=verifier_fd)
                    except atif.AtifError as exc:
                        if isinstance(exc.__cause__, FileNotFoundError):
                            continue
                        raise
                    reward_doc = atif.loads_strict_json(raw_reward)
                    if not isinstance(reward_doc, dict):
                        raise ValueError("reward.json must contain an object")
                    agent = _agent(trial_fd, trial_name)
                    prov = _trial_provenance(verifier_fd)
                    for mode, v in reward_doc.items():
                        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                            raise ValueError(f"invalid reward value for mode {mode!r}")
                        rewards[agent][mode].append(int(v))
                        if prov is not None:
                            hashes, grader = prov
                            digest = hashes.get(mode)
                            provenances[(agent, mode)].add((digest, grader) if digest else None)
                        else:
                            provenances[(agent, mode)].add(None)
                finally:
                    os.close(verifier_fd)
            finally:
                os.close(trial_fd)
    finally:
        os.close(job_fd)
    lines = [f"{'agent':<32} {'mode':<32} {'n':>4} {'observed':>9} {'corrected':>9}"]
    for agent in sorted(rewards):
        for mode in sorted(rewards[agent]):
            v = rewards[agent][mode]
            obs = sum(v) / len(v)
            seen = provenances[(agent, mode)]
            corr = None
            if len(seen) == 1:
                only = next(iter(seen))
                if only is not None:
                    digest, grader = only
                    c, _ = calibration_for(cal, mode, digest, grader)
                    if c is not None:
                        corr = corrected(obs, c["tpr"], c["tnr"])
            lines.append(f"{agent:<32} {mode:<32} {len(v):>4} {obs:>9.3f} {'n/a' if corr is None else f'{corr:.3f}':>9}")
    return "\n".join(lines)
