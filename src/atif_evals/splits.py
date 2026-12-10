"""Assign tasks to train, dev and test by a seeded hash, so assignments never move."""
from __future__ import annotations

import hashlib
from typing import Iterable

SEED = "atif-evals"
# validate-evaluator in the evals skills: train 10-20%, dev 40-45%, test 40-45%.
FRACTIONS = {"train": 0.15, "dev": 0.45, "test": 0.40}


def _unit(seed: str, task_id: str) -> float:
    return int(hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest(), 16) / 16**64


def assign(task_ids: Iterable[str], seed: str = SEED) -> dict[str, str]:
    out = {}
    for t in task_ids:
        u = _unit(seed, t)
        out[t] = "train" if u < FRACTIONS["train"] else "dev" if u < FRACTIONS["train"] + FRACTIONS["dev"] else "test"
    return out
