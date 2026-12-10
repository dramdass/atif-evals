"""Observed and corrected failure rates per agent from a Harbor job directory."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .calibrate import corrected


def _agent(trial: Path) -> str:
    for name, keys in (("result.json", ("agent_info", "name")), ("config.json", ("agent", "name"))):
        f = trial / name
        if f.exists():
            v = json.loads(f.read_text())
            for k in keys:
                v = v.get(k) if isinstance(v, dict) else None
            if v:
                model = json.loads(f.read_text()).get("agent_info", {}).get("model_info", {}) if name == "result.json" else {}
                return f"{v}/{model['name']}" if isinstance(model, dict) and model.get("name") else v
    return trial.name


def report(job_dir: Path, calibration: Path) -> str:
    cal = json.loads(Path(calibration).read_text())["modes"]
    rewards: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in sorted(Path(job_dir).glob("*/verifier/reward.json")):
        agent = _agent(r.parent.parent)
        for mode, v in json.loads(r.read_text()).items():
            rewards[agent][mode].append(int(v))
    lines = [f"{'agent':<32} {'mode':<32} {'n':>4} {'observed':>9} {'corrected':>9}"]
    for agent in sorted(rewards):
        for mode in sorted(rewards[agent]):
            v = rewards[agent][mode]
            obs = sum(v) / len(v)
            c = cal.get(mode)
            corr = corrected(obs, c["tpr"], c["tnr"]) if c else None
            lines.append(f"{agent:<32} {mode:<32} {len(v):>4} {obs:>9.3f} {'n/a' if corr is None else f'{corr:.3f}':>9}")
    return "\n".join(lines)
