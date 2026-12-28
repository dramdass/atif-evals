"""Observed and corrected failure rates per agent from a Harbor job directory."""
from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

from . import atif, stats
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


def _task_id(trial_fd: int, trial_name: str) -> str:
    res = _read_optional_json("result.json", trial_fd)
    if res is not None:
        for key in ("task_name", "task_id"):
            val = res.get(key)
            if isinstance(val, str) and val:
                return val
    cfg = _read_optional_json("config.json", trial_fd)
    if cfg is not None:
        task = cfg.get("task")
        if isinstance(task, dict):
            for key in ("name", "path"):
                val = task.get(key)
                if isinstance(val, str) and val:
                    return Path(val).name
        elif isinstance(task, str) and task:
            return Path(task).name
    return trial_name.split("__")[0] if "__" in trial_name else trial_name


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


def report_data(job_dir: Path, calibration: Path, *, n_boot: int = 1000, seed: int = 0,
                unscored: list[str] | None = None) -> list[dict]:
    """Structured per-agent, per-mode report with task-clustered & dual-uncertainty CIs.

    Trials without a reward.json can't be counted. Their names are appended to `unscored`."""
    unscored = [] if unscored is None else unscored
    cal = atif.loads_strict_json(atif.read_regular_bytes(calibration))
    if not isinstance(cal, dict) or not isinstance(cal.get("modes"), dict):
        raise ValueError("calibration.json must contain a modes object")
    rewards_by_task: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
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
                    unscored.append(trial_name)
                    continue
                try:
                    try:
                        raw_reward = atif.read_regular_bytes(Path("reward.json"), dir_fd=verifier_fd)
                    except atif.AtifError as exc:
                        if isinstance(exc.__cause__, FileNotFoundError):
                            unscored.append(trial_name)
                            continue
                        raise
                    reward_doc = atif.loads_strict_json(raw_reward)
                    if not isinstance(reward_doc, dict):
                        raise ValueError("reward.json must contain an object")
                    agent = _agent(trial_fd, trial_name)
                    task = _task_id(trial_fd, trial_name)
                    prov = _trial_provenance(verifier_fd)
                    for mode, v in reward_doc.items():
                        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                            raise ValueError(f"invalid reward value for mode {mode!r}")
                        rewards_by_task[(agent, mode)][task].append(int(v))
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

    rows: list[dict] = []
    for agent, mode in sorted(rewards_by_task):
        by_task = rewards_by_task[(agent, mode)]
        n = sum(len(v) for v in by_task.values())
        obs = sum(sum(v) for v in by_task.values()) / n
        obs_ci = stats.clustered_bootstrap_ci(by_task, n_boot=n_boot, seed=seed)
        seen = provenances[(agent, mode)]
        corr = None
        corr_ci = None
        dual = False
        if len(seen) == 1:
            only = next(iter(seen))
            if only is not None:
                digest, grader = only
                c, _ = calibration_for(cal, mode, digest, grader)
                if c is not None:
                    corr = corrected(obs, c.get("tpr"), c.get("tnr"))
                    rg = stats.rogan_gladen_ci(
                        obs,
                        c.get("tpr"),
                        c.get("tnr"),
                        n_eval=n,
                        n_pos=c.get("n_pos"),
                        n_neg=c.get("n_neg"),
                        eval_variance=stats.clustered_rate_variance(by_task),
                    )
                    if rg is not None:
                        corr_ci = rg["ci"]
                        dual = rg["dual_uncertainty"]
        rows.append({
            "agent": agent,
            "mode": mode,
            "n": n,
            "tasks": len(by_task),
            "observed": obs,
            "observed_ci": obs_ci,
            "corrected": corr,
            "corrected_ci": corr_ci,
            "dual_uncertainty": dual,
        })
    return rows


def report(job_dir: Path, calibration: Path) -> str:
    unscored: list[str] = []
    rows = report_data(job_dir, calibration, unscored=unscored)
    lines = [f"{'agent':<32} {'mode':<32} {'n':>4} {'observed':>9} {'obs 95% CI':>13} {'corrected':>9} {'corr 95% CI':>13}"]
    for r in rows:
        lo, hi = r["observed_ci"]
        corr_s = "n/a" if r["corrected"] is None else f"{r['corrected']:.3f}"
        cci_s = "n/a" if r["corrected_ci"] is None else f"{r['corrected_ci'][0]:.2f}-{r['corrected_ci'][1]:.2f}"
        lines.append(
            f"{r['agent']:<32} {r['mode']:<32} {r['n']:>4} {r['observed']:>9.3f} "
            f"{f'{lo:.2f}-{hi:.2f}':>13} {corr_s:>9} {cci_s:>13}"
        )
    if unscored:
        lines.append(f"{len(unscored)} trials have no reward.json and are not in these rates: "
                     + ", ".join(unscored[:5]) + (", ..." if len(unscored) > 5 else ""))
    return "\n".join(lines)
