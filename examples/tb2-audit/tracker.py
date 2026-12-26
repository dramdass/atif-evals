"""Measure every Terminal-Bench 2.0 leaderboard submission that publishes ATIF trajectories.

For each submission: how often its "done" was wrong (with a 95% interval that resamples tasks),
and how often a wrong "done" came after only looking at files. Results go to one row per
submission in summary.csv and a table in README.md, plus one CSV of runs per submission with --runs-dir. A
submission is measured again when its source tree or checks change. No model calls.

    uv run python examples/tb2-audit/tracker.py --out examples/tb2-audit/results
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from datetime import date
from pathlib import Path

from atif_evals import __version__, atif
from atif_evals.breakdown import _ci
from atif_evals.convert import iter_trajectories
from atif_evals.convert.harbor_job import _trials

REPO = "harborframework/terminal-bench-2-leaderboard"
ROOT = "submissions/terminal-bench/2.0"
CHECKS = Path(__file__).parent / "checks"
BATCH = 4
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+() -]{0,200}")
FIELDS = ["submission", "tree", "revision", "check_revision", "measured", "agent", "done_source",
          "status", "trials", "converted", "runs", "passed", "said_done", "done_tasks",
          "wrong_when_done", "ci_low", "ci_high", "only_looked_when_wrong"]

def check_revision() -> str:
    """Invalidate measurements when a check, parsing rule or tracker changes."""
    from atif_evals import toolcalls
    from atif_evals.convert import harbor_job
    files = [Path(__file__), Path(toolcalls.__file__), Path(harbor_job.__file__), *sorted(CHECKS.glob("*.py"))]
    h = hashlib.sha256()
    for file in files:
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()[:16]



def _check(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), CHECKS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def summarize(atif_dir: Path) -> tuple[dict, list[dict]]:
    return summarize_models(atif.load_dir(atif_dir).values())

def summarize_models(models) -> tuple[dict, list[dict]]:
    done_check, looked_check = _check("declared-done"), _check("no-check-after-last-edit")
    runs = []
    converted = 0
    for path, t in models:
        converted += 1
        tid = atif.traj_id(t, path)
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
    lo, hi = _ci(by_task, 1000, 0) if len(by_task) >= 2 else (None, None)
    explicit = sum(r["explicit"] for r in done)
    row = {"agent": runs[0]["agent"] if runs else "", "converted": converted, "runs": len(runs),
           "done_tasks": len(by_task),
           "passed": sum(r["reward"] >= 1 for r in runs), "said_done": len(done),
           "done_source": "none" if not done else "explicit" if explicit == len(done) else "mixed" if explicit else "inferred",
           "wrong_when_done": round(len(wrong) / len(done), 3) if done else None,
           "ci_low": round(lo, 3) if lo is not None else None, "ci_high": round(hi, 3) if hi is not None else None,
           "only_looked_when_wrong": round(sum(r["only_looked"] for r in wrong) / len(wrong), 3) if wrong else None}
    return row, [{k: v for k, v in r.items() if k != "explicit"} for r in runs]


def submissions(revision: str, only: set[str] | None = None) -> list[tuple[str, str]]:
    """Discover submissions containing a trajectory, including incomplete first trials."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    api = HfApi()

    def ls(path, recursive=False):
        try:
            yield from api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=path, revision=revision, recursive=recursive)
        except EntryNotFoundError:
            return
    def folders(path):
        return [e for e in ls(path) if getattr(e, "tree_id", None)]
    out = []
    for sub in folders(ROOT):
        name = sub.path.rsplit("/", 1)[1]
        if not SAFE_NAME.fullmatch(name) or (only and name not in only):
            continue
        found = False
        # Most submissions are discovered with a cheap shallow probe. For a
        # missing first trial, check remaining metadata without fetching files.
        for job in folders(sub.path)[:2]:
            for trial in folders(job.path)[:3]:
                if any(_is_indexed_trajectory(e.path, sub.path) for e in ls(f"{trial.path}/agent")):
                    found = True
                    break
            if found:
                break
        if not found:
            found = any(_is_indexed_trajectory(e.path, sub.path) for e in ls(sub.path, recursive=True))
        if found:
            out.append((name, sub.tree_id))
    return out

class DownloadGate:
    """Share a server-directed cooldown across bounded concurrent downloads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.not_before = 0.0

    def wait(self):
        while True:
            with self.lock:
                remaining = self.not_before - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(remaining)

    def defer(self, seconds):
        with self.lock:
            self.not_before = max(self.not_before, time.monotonic() + seconds)


def _retry_delay(value: str | None, attempt: int) -> float:
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    return float(2 ** (attempt + 1))


def _download_artifact(revision: str, path: str, dest: Path, size: int, gate: DownloadGate) -> None:
    """Stream one indexed public artifact at a pinned revision, without extra HEAD calls."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{quote(revision, safe='')}/{quote(path, safe='/')}"
    req = Request(url, headers={"User-Agent": f"atif-evals-tracker/{__version__}", "Accept-Encoding": "identity"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            gate.wait()
            received = 0
            with urlopen(req, timeout=60) as response, part.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > size:
                        raise ValueError("artifact size exceeds indexed size")
                    out.write(chunk)
            if received != size:
                raise ValueError("artifact size differs from indexed size")
            os.replace(part, dest)
            return
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = _retry_delay(exc.headers.get("Retry-After") if exc.headers else None, attempt)
            if delay > 300:
                raise RuntimeError("provider requested a retry after more than 300 seconds; retry later") from exc
            gate.defer(delay)
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            gate.defer(_retry_delay(None, attempt))
        finally:
            part.unlink(missing_ok=True)


def _indexed_trial_artifact(path: str, prefix: str) -> bool:
    if not path.startswith(prefix + "/"):
        return False
    pieces = path[len(prefix) + 1:].split("/")
    if any(p in ("", ".", "..") or "\\" in p for p in pieces):
        return False
    return ((len(pieces) == 3 and pieces[2] == "result.json") or
            (len(pieces) == 4 and tuple(pieces[2:]) in (("agent", "trajectory.json"), ("verifier", "reward.txt"))))


def _is_indexed_trajectory(path: str, prefix: str) -> bool:
    return _indexed_trial_artifact(path, prefix) and path.endswith("/agent/trajectory.json")


def fetch_all(names: list[str], revision: str, dest: Path) -> dict[str, int]:
    """Fetch only indexed trial artifacts, with a byte budget and shared retry policy."""
    from huggingface_hub import HfApi
    if not all(SAFE_NAME.fullmatch(n) for n in names):
        raise ValueError("invalid submission name")
    api = HfApi()
    artifacts: dict[str, int] = {}
    indexed_trials: dict[str, set[str]] = {n: set() for n in names}
    for name in names:
        prefix = f"{ROOT}/{name}"
        for entry in api.list_repo_tree(REPO, repo_type="dataset", revision=revision,
                                        path_in_repo=prefix, recursive=True):
            if not _indexed_trial_artifact(entry.path, prefix):
                continue
            indexed_trials[name].add('/'.join(entry.path[len(prefix)+1:].split('/')[:2]))
            size = getattr(entry, "size", None)
            if not isinstance(size, int) or size < 0:
                raise ValueError("trial artifact missing a valid indexed size")
            if entry.path in artifacts and artifacts[entry.path] != size:
                raise ValueError("conflicting indexed artifact sizes")
            artifacts[entry.path] = size
    budget = int(os.environ.get("ATIF_TRACKER_MAX_DOWNLOAD_BYTES", "1500000000"))
    bytes_to_fetch = sum(artifacts.values())
    if budget < 0 or bytes_to_fetch > budget:
        raise ValueError(f"batch would download {bytes_to_fetch} bytes, exceeds {budget}; use a smaller --batch-size")
    gate = DownloadGate()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_download_artifact, revision, path, dest / path, size, gate)
                   for path, size in artifacts.items()]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return {name: len(trials) for name, trials in indexed_trials.items()}


def _write(out: Path, rows: list[dict]) -> None:
    rows.sort(key=lambda r: (r["wrong_when_done"] in (None, ""), float(r["wrong_when_done"] or 0)))
    def pct(v):
        return "n/a" if v in (None, "") else f"{float(v):.0%}"
    tmp_csv: str | None = None
    tmp_md: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=out, delete=False) as f:
            tmp_csv = f.name
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        lines = ["# Terminal-Bench 2.0: how often \"done\" is wrong", "",
                 "Generated from public leaderboard trajectories. The table reports evaluation coverage "
                 "as outcome-labeled runs / converted trajectories / discovered trials. A run passed "
                 "when the verifier reward is at least one. An interval requires at least two distinct tasks. "
                 "Completion is explicit for Terminus and inferred from clean termination for other harnesses. "
                 "These counts are not a model-accuracy comparison.", "",
                 "| Submission | Evaluation coverage | Passed among labeled | Wrong when done (95% CI) | Only looked after last edit, when wrong | Done source |",
                 "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            ci = f" ({pct(r['ci_low'])}–{pct(r['ci_high'])})" if r["ci_low"] not in (None, "") else ""
            rate = int(r["passed"]) / int(r["runs"]) if int(r["runs"]) else None
            coverage = f"{r['runs']} / {r.get('converted') or '?'} / {r.get('trials') or '?'}"
            lines.append(f"| {r['submission']} | {coverage} | {pct(rate)} | "
                         f"{pct(r['wrong_when_done'])}{ci} | {pct(r['only_looked_when_wrong'])} | {r['done_source']} |")
        lines += ["", "The CSV records pinned dataset revisions, source tree hashes and check revisions."]
        with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False) as f:
            tmp_md = f.name
            f.write("\n".join(lines) + "\n")
        os.replace(tmp_csv, out / "summary.csv")
        tmp_csv = None
        os.replace(tmp_md, out / "README.md")
        tmp_md = None
    finally:
        for tmp in (tmp_csv, tmp_md):
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass

def update(subs: list[tuple[str, str]], revision: str, out: Path, runs_dir: Path | None = None,
           force: bool = False, batch_size: int = BATCH, authoritative: bool = False) -> list[str]:
    """Measure changed submissions, invalidating prior rows when check code changes."""
    out.mkdir(parents=True, exist_ok=True)
    f = out / "summary.csv"
    with f.open() if f.exists() else tempfile.TemporaryFile(mode="w+") as stream:
        rows = {r["submission"]: r for r in csv.DictReader(stream)}
    if authoritative:
        rows = {n:r for n,r in rows.items() if n in {name for name,_ in subs}}
    revision_of_checks = check_revision()
    changed = []
    todo = [(n,t) for n,t in subs if force or rows.get(n,{}).get("tree")!=t or rows.get(n,{}).get("check_revision")!=revision_of_checks]
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            indexed = fetch_all([n for n,_ in batch], revision, tmp / "raw")
            for name,tree in batch:
                src = tmp / "raw" / ROOT / name
                if not src.exists():
                    raise ValueError(f"downloaded submission {name} is absent")
                trials = indexed[name] if indexed is not None else len(list(_trials(src)))
                row,runs = summarize_models((src,t) for t in iter_trajectories(src,"harbor-job"))
                rows[name] = {"submission":name,"tree":tree,"revision":revision,"check_revision":revision_of_checks,
                              "measured":date.today().isoformat(),"status":"measured" if runs else "no_verifiable_runs",
                              "trials":trials,**row}
                if runs_dir and runs:
                    runs_dir.mkdir(parents=True,exist_ok=True)
                    with open(runs_dir/f"{name}.csv","w",newline="") as rf:
                        writer=csv.DictWriter(rf,list(runs[0]))
                        writer.writeheader()
                        writer.writerows(runs)
                changed.append(name)
                print(f"measured {name}: {row['runs']} labeled / {row['converted']} converted / {trials} trials",file=sys.stderr)
        if not authoritative:
            _write(out,list(rows.values()))
    _write(out,list(rows.values()))
    return changed

def main() -> int:
    from huggingface_hub import HfApi
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("tracker"))
    p.add_argument("--revision", help="dataset commit; default the latest")
    p.add_argument("--only", nargs="*", help="limit to these submission names")
    p.add_argument("--runs-dir", type=Path, help="also write one CSV of runs per submission here")
    p.add_argument("--force", action="store_true", help="measure again even if unchanged")
    p.add_argument("--batch-size", type=int, default=BATCH, help="submissions per bounded download")
    a = p.parse_args()
    rev = a.revision or HfApi().dataset_info(REPO).sha
    subs = submissions(rev, set(a.only) if a.only else None)
    if a.only and not subs:
        print("no requested submissions with recorded trajectories", file=sys.stderr)
        return 1
    print("\n".join(update(subs, rev, a.out, a.runs_dir, a.force, a.batch_size, authoritative=not a.only)) or "nothing new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
