"""Measure every Terminal-Bench 2.0 leaderboard submission that publishes ATIF trajectories.

For each submission: how often its "done" was wrong (with a 95% interval that resamples tasks),
and how often a wrong "done" came after only looking at files. Results go to one row per
submission in summary.csv and a table in README.md, plus one CSV of runs per submission with --runs-dir. A
submission is measured again only when its folder on Hugging Face changes. No model calls.

    uv run python examples/tb2-audit/tracker.py --out examples/tb2-audit/results
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import tempfile
from datetime import date
from pathlib import Path

from atif_evals import atif
from atif_evals.breakdown import _ci
from atif_evals.convert import convert

REPO = "harborframework/terminal-bench-2-leaderboard"
ROOT = "submissions/terminal-bench/2.0"
CHECKS = Path(__file__).parent / "checks"
BATCH = 8  # submissions per download, to bound disk use
FIELDS = ["submission", "tree", "revision", "measured", "agent", "done_source", "runs", "passed",
          "said_done", "wrong_when_done", "ci_low", "ci_high", "only_looked_when_wrong"]


def _check(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), CHECKS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def summarize(atif_dir: Path) -> tuple[dict, list[dict]]:
    done_check, looked_check = _check("declared-done"), _check("no-check-after-last-edit")
    runs = []
    for tid, (path, t) in atif.load_dir(atif_dir).items():
        h = (t.extra or {}).get("harbor") or {}
        if h.get("reward") is None:
            continue
        said = done_check(t)
        runs.append({"trial": tid, "task": (t.extra or {}).get("task_id") or atif.task_id(t, path),
                     "agent": h.get("agent", ""), "reward": h["reward"], "said_done": said.failed,
                     "explicit": said.explanation == "called mark_task_complete",
                     "only_looked": looked_check(t).failed})
    done = [r for r in runs if r["said_done"]]
    wrong = [r for r in done if r["reward"] < 1]
    by_task: dict[str, list[int]] = {}
    for r in done:
        by_task.setdefault(r["task"], []).append(int(r["reward"] < 1))
    lo, hi = _ci(by_task, 1000, 0) if by_task else (0.0, 0.0)
    explicit = sum(r["explicit"] for r in done)
    row = {"agent": runs[0]["agent"] if runs else "", "runs": len(runs),
           "passed": sum(r["reward"] >= 1 for r in runs), "said_done": len(done),
           "done_source": "explicit" if done and explicit == len(done) else "inferred",
           "wrong_when_done": round(len(wrong) / len(done), 3) if done else None,
           "ci_low": round(lo, 3), "ci_high": round(hi, 3),
           "only_looked_when_wrong": round(sum(r["only_looked"] for r in wrong) / len(wrong), 3) if wrong else None}
    return row, [{k: v for k, v in r.items() if k != "explicit"} for r in runs]


def submissions(revision: str) -> list[tuple[str, str]]:
    """(name, folder hash) for every submission whose first trial has an ATIF trajectory.

    Each submission is <job>/<trial>/agent/trajectory.json; probing one trial keeps this to a few
    shallow listings per submission instead of listing every file."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    api = HfApi()

    def ls(path):
        try:
            return list(api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=path, revision=revision))
        except EntryNotFoundError:
            return []
    folders = lambda path: [e for e in ls(path) if getattr(e, "tree_id", None)]  # noqa: E731
    out = []
    for sub in folders(ROOT):
        for job in folders(sub.path)[:2]:
            trial = next(iter(folders(job.path)), None)
            if trial and any(e.path.endswith("trajectory.json") for e in ls(f"{trial.path}/agent")):
                out.append((sub.path.rsplit("/", 1)[1], sub.tree_id))
                break
    return out


def fetch_all(names: list[str], revision: str, dest: Path) -> None:
    """Download trial results and trajectories for these submissions in one listing of the dataset."""
    from huggingface_hub import snapshot_download
    pats = [f"{ROOT}/{n}/**/{f}" for n in names for f in ("trajectory.json", "result.json", "reward.txt")]
    snapshot_download(REPO, repo_type="dataset", revision=revision, allow_patterns=pats, local_dir=dest, max_workers=16)


def _write(out: Path, rows: list[dict]) -> None:
    rows.sort(key=lambda r: (r["wrong_when_done"] is None, float(r["wrong_when_done"] or 0)))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    pct = lambda v: "" if v in (None, "") else f"{float(v):.0%}"  # noqa: E731
    lines = ["# Terminal-Bench 2.0: how often \"done\" is wrong", "",
             "Generated by `examples/tb2-audit/tracker.py` from the public leaderboard trajectories. "
             "\"Said done\" is explicit for Terminus harnesses and inferred (the run ended without a timeout "
             "or error) for the others. Definitions are in `examples/tb2-audit/checks/`.", "",
             "| Submission | Runs | Passed | Wrong when it said done (95% CI) | Only looked at files after its last edit, when wrong | Said done |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        ci = f" ({pct(r['ci_low'])}–{pct(r['ci_high'])})" if r["wrong_when_done"] not in (None, "") else ""
        lines.append(f"| {r['submission']} | {r['runs']} | {pct(int(r['passed']) / max(int(r['runs']), 1))} | "
                     f"{pct(r['wrong_when_done'])}{ci} | {pct(r['only_looked_when_wrong'])} | {r['done_source']} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")


def update(subs: list[tuple[str, str]], revision: str, out: Path, runs_dir: Path | None = None,
           force: bool = False) -> list[str]:
    """Measure submissions that are new or changed since the last run; return their names.

    Per-run tables go to runs_dir only when it's given; the summary is enough to publish."""
    out.mkdir(parents=True, exist_ok=True)
    f = out / "summary.csv"
    rows = {r["submission"]: r for r in csv.DictReader(open(f))} if f.exists() else {}
    changed = []
    todo = [(n, t) for n, t in subs if force or rows.get(n, {}).get("tree") != t]
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fetch_all([n for n, _ in batch], revision, tmp / "raw")
            for name, tree in batch:
                src = tmp / "raw" / ROOT / name
                if not src.exists():
                    continue
                convert(src, "harbor-job", tmp / "atif" / name)
                row, runs = summarize(tmp / "atif" / name)
                if not runs:
                    continue
                rows[name] = {"submission": name, "tree": tree, "revision": revision,
                              "measured": date.today().isoformat(), **row}
                if runs_dir:
                    runs_dir.mkdir(parents=True, exist_ok=True)
                    with open(runs_dir / f"{name}.csv", "w", newline="") as rf:
                        w = csv.DictWriter(rf, list(runs[0]))
                        w.writeheader()
                        w.writerows(runs)
                changed.append(name)
                print(f"measured {name}: {row['runs']} runs", file=sys.stderr)
        _write(out, list(rows.values()))
    _write(out, list(rows.values()))
    return changed


def main() -> int:
    from huggingface_hub import HfApi
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("tracker"))
    p.add_argument("--revision", help="dataset commit; default the latest")
    p.add_argument("--only", nargs="*", help="limit to these submission names")
    p.add_argument("--runs-dir", type=Path, help="also write one CSV of runs per submission here")
    p.add_argument("--force", action="store_true", help="measure again even if unchanged, after a check changes")
    a = p.parse_args()
    rev = a.revision or HfApi().dataset_info(REPO).sha
    subs = [s for s in submissions(rev) if not a.only or s[0] in a.only]
    print("\n".join(update(subs, rev, a.out, a.runs_dir, a.force)) or "nothing new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
