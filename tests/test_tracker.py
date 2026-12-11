import csv
import importlib.util
import json
from pathlib import Path

from atif_evals.convert import convert
from test_harbor_job import TRAJ, trial

EX = Path(__file__).parent.parent / "examples" / "tb2-audit"


def tracker():
    spec = importlib.util.spec_from_file_location("tracker", EX / "tracker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atif_dir(tmp_path):
    job = tmp_path / "job"
    trial(job, "build-x__AAA", 1.0)                                # said done, passed
    trial(job, "build-x__BBB", 0.0)                                # said done, failed
    trial(job, "fix-y__CCC", 0.0)                                  # said done, failed
    trial(job, "fix-y__DDD", 0.0, exception="AgentTimeoutError")   # called complete, then timed out
    convert(job, "harbor-job", tmp_path / "atif")
    return tmp_path / "atif"


def test_summarize_counts_claims_against_outcomes(tmp_path):
    row, runs = tracker().summarize(atif_dir(tmp_path))
    assert (row["runs"], row["passed"], row["said_done"]) == (4, 1, 3)
    assert row["wrong_when_done"] == round(2 / 3, 3)
    assert row["done_source"] == "explicit"
    assert 0 <= row["ci_low"] <= row["wrong_when_done"] <= row["ci_high"] <= 1
    assert {r["trial"]: r["said_done"] for r in runs}["fix-y__DDD"] is False


def test_update_appends_once_per_submission_version(tmp_path, monkeypatch):
    t = tracker()
    out = tmp_path / "results"
    monkeypatch.setattr(t, "fetch", lambda name, rev, dest: atif_dir(dest))
    subs = [("Terminus2__GLM-5", "tree1")]
    assert t.update(subs, "rev1", out) == ["Terminus2__GLM-5"]
    assert t.update(subs, "rev1", out) == []
    runs = tmp_path / "runs"
    assert t.update([("Terminus2__GLM-5", "tree2")], "rev2", out, runs_dir=runs) == ["Terminus2__GLM-5"]
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert [r["tree"] for r in rows] == ["tree2"]
    assert "Terminus2__GLM-5" in (out / "README.md").read_text()
    assert not (out / "runs").exists()
    assert len(list(csv.DictReader(open(runs / "Terminus2__GLM-5.csv")))) == 4


def test_submissions_skips_files_and_folders_without_trajectories(monkeypatch):
    from types import SimpleNamespace as NS
    import huggingface_hub
    tree = {"submissions/terminal-bench/2.0": [NS(path="submissions/terminal-bench/2.0/.gitkeep"),
                                               NS(path="submissions/terminal-bench/2.0/A__m", tree_id="t1"),
                                               NS(path="submissions/terminal-bench/2.0/B__m", tree_id="t2")],
            "submissions/terminal-bench/2.0/A__m": [NS(path="x/agent/trajectory.json")],
            "submissions/terminal-bench/2.0/B__m": [NS(path="x/stdout.txt")]}

    class Api:
        def list_repo_tree(self, repo, repo_type, path_in_repo, revision, recursive=False):
            return tree[path_in_repo]
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert tracker().submissions("rev") == [("A__m", "t1")]
