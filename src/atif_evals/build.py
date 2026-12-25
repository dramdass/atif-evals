"""Write an Inspect task, its dataset and its splits from ATIF files and labels."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import __version__, atif, labels, splits

TEMPLATE = Path(__file__).parent / "templates" / "task.py.tmpl"


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def build(atif_dir: Path, labels_dir: Path, out: Path, seed: str = splits.SEED) -> None:
    out = Path(out)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(exist_ok=True)
    trajs = atif.load_dir(atif_dir)
    for _, t in trajs.values():
        atif.require_complete_capture(t)
    ls = labels.load_labels(labels_dir)
    placed, unplaced = labels.resolve(ls, trajs)
    if unplaced:
        raise labels.LabelError("notes whose quote isn't in the trajectory: " + ", ".join(u.id for u in unplaced))
    matrix = labels.label_matrix(ls, placed, trajs)
    tasks = {tid: atif.task_id(t, p) for tid, (p, t) in trajs.items()}
    split_of = splits.assign(sorted(set(tasks.values())), seed)
    rows = []
    for tid in sorted(trajs):
        p, t = trajs[tid]
        target = {m: ("fail" if v else "pass") for m, v in sorted(matrix[tid].items()) if v is not None}
        rows.append({"id": tid, "input": atif.first_user_text(t) or "",
                     "target": json.dumps(target, sort_keys=True),
                     "metadata": {"trajectory": os.path.relpath(Path(p).resolve(), out.resolve()),
                                  "trajectory_sha256": atif.trajectory_digest(t),
                                  "task_id": tasks[tid], "split": split_of[tasks[tid]]}})
    (out / "dataset.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    _dump(out / "splits.json", {"atif_evals_version": __version__, "seed": seed,
                                "fractions": splits.FRACTIONS, "tasks": split_of})
    _dump(out / "modes.json", {"atif_evals_version": __version__,
                               "modes": [{"name": p.name, "description": p.description} for p in ls.patterns]})
    (out / "task.py").write_text(TEMPLATE.read_text().replace("{version}", __version__))
