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
    fetched = []

    def fake_fetch_all(names, rev, dest):
        fetched.append(list(names))
        for n in names:
            job = dest / t.ROOT / n / "job"
            trial(job, "build-x__AAA", 1.0)
            trial(job, "build-x__BBB", 0.0)
            trial(job, "fix-y__CCC", 0.0)
            trial(job, "fix-y__DDD", 0.0, exception="AgentTimeoutError")
    monkeypatch.setattr(t, "fetch_all", fake_fetch_all)
    subs = [("Terminus2__GLM-5", "tree1"), ("Other__m", "tree9")]
    assert t.update(subs, "rev1", out) == ["Terminus2__GLM-5", "Other__m"]
    assert fetched == [["Terminus2__GLM-5", "Other__m"]]
    assert t.update(subs, "rev1", out) == []
    runs = tmp_path / "runs"
    assert t.update([("Terminus2__GLM-5", "tree2")], "rev2", out, runs_dir=runs) == ["Terminus2__GLM-5"]
    rows = {r["submission"]: r for r in csv.DictReader(open(out / "summary.csv"))}
    assert rows["Terminus2__GLM-5"]["tree"] == "tree2" and rows["Other__m"]["tree"] == "tree9"
    assert "Terminus2__GLM-5" in (out / "README.md").read_text()
    assert not (out / "runs").exists()
    assert len(list(csv.DictReader(open(runs / "Terminus2__GLM-5.csv")))) == 4


def test_submissions_probes_shallowly_then_checks_unmatched_folders(monkeypatch):
    from types import SimpleNamespace as NS
    import huggingface_hub
    R = "submissions/terminal-bench/2.0"
    tree = {R: [NS(path=f"{R}/.gitkeep"), NS(path=f"{R}/A__m", tree_id="t1"), NS(path=f"{R}/B__m", tree_id="t2")],
            f"{R}/A__m": [NS(path=f"{R}/A__m/metadata.yaml"), NS(path=f"{R}/A__m/job1", tree_id="j")],
            f"{R}/A__m/job1": [NS(path=f"{R}/A__m/job1/config.json"), NS(path=f"{R}/A__m/job1/task__X", tree_id="x")],
            f"{R}/A__m/job1/task__X/agent": [NS(path=f"{R}/A__m/job1/task__X/agent/trajectory.json")],
            f"{R}/B__m": [NS(path=f"{R}/B__m/job1", tree_id="j")],
            f"{R}/B__m/job1": [NS(path=f"{R}/B__m/job1/task__Y", tree_id="y")]}
    calls = []

    class Api:
        def list_repo_tree(self, repo, repo_type, path_in_repo, revision, recursive=False):
            calls.append(recursive)
            if path_in_repo not in tree:
                raise huggingface_hub.errors.EntryNotFoundError("missing")
            return tree[path_in_repo]
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert tracker().submissions("rev") == [("A__m", "t1")]
    assert any(calls)  # unmatched submissions receive a metadata-only recursive check

def test_tracker_reports_conversion_and_verifier_coverage(tmp_path, monkeypatch):
    t = tracker()
    def fake_fetch(names, rev, dest):
        job = dest / t.ROOT / names[0] / "job"
        trial(job, "x__A", 1.0)
        trial(job, "x__B", None)
        trial(job, "y__C", 0.0, with_traj=False)
    monkeypatch.setattr(t, "fetch_all", fake_fetch)
    out = tmp_path / "out"
    t.update([("Test__m","tree1")], "rev", out)
    [row] = list(csv.DictReader(open(out/"summary.csv")))
    assert (row["trials"],row["converted"],row["runs"]) == ("3","2","1")
    assert row["done_tasks"] == "1" and row["ci_low"] == ""
    assert "evaluation coverage" in (out/"README.md").read_text().lower()
    # Code changes invalidate old measurements even when the dataset is stable.
    monkeypatch.setattr(t, "check_revision", lambda: "new-code")
    assert t.update([("Test__m","tree1")], "rev", out) == ["Test__m"]


def test_discovery_finds_trajectory_after_initial_missing_trial_and_respects_only(monkeypatch):
    from types import SimpleNamespace as NS
    import huggingface_hub
    R="submissions/terminal-bench/2.0"
    seen=[]
    class Api:
        def list_repo_tree(self, repo, repo_type, path_in_repo, revision, recursive=False):
            seen.append(path_in_repo)
            if path_in_repo==R:return [NS(path=f"{R}/A__m", tree_id="a"),NS(path=f"{R}/B__m",tree_id="b")]
            if path_in_repo==f"{R}/A__m":
                if recursive:return [NS(path=f"{R}/A__m/job/task2/agent/trajectory.json")]
                return [NS(path=f"{R}/A__m/job",tree_id="j")]
            if path_in_repo==f"{R}/A__m/job":return [NS(path=f"{R}/A__m/job/task1",tree_id="1"),NS(path=f"{R}/A__m/job/task2",tree_id="2")]
            if path_in_repo.endswith("task2/agent"):return [NS(path=path_in_repo+"/trajectory.json")]
            return []
    monkeypatch.setattr(huggingface_hub,"HfApi",Api)
    assert tracker().submissions("rev",only={"A__m"})==[("A__m","a")]
    assert not any("/B__m" in p for p in seen)


def test_fetch_all_only_downloads_indexed_trial_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    import huggingface_hub
    t=tracker();base=f"{t.ROOT}/A__m"
    rows=[NS(path=f"{base}/job/trial/agent/trajectory.json",size=12),
          NS(path=f"{base}/job/trial/result.json",size=4),
          NS(path=f"{base}/job/result.json",size=20),
          NS(path=f"{base}/job/trial/agent/debug.txt",size=3000)]
    class Api:
        def list_repo_tree(self,*a,**kw):return rows
    monkeypatch.setattr(huggingface_hub,"HfApi",Api)
    monkeypatch.setenv("ATIF_TRACKER_MAX_DOWNLOAD_BYTES","16")
    calls=[]
    monkeypatch.setattr(t,"_download_artifact",lambda revision,path,dest,size,gate:calls.append((revision,path,size)))
    assert t.fetch_all(["A__m"],"rev",tmp_path)=={"A__m":1}
    assert {(x[1],x[2]) for x in calls}=={(rows[0].path,12),(rows[1].path,4)}
    monkeypatch.setenv("ATIF_TRACKER_MAX_DOWNLOAD_BYTES","15")
    import pytest
    with pytest.raises(ValueError,match="exceeds"):t.fetch_all(["A__m"],"rev",tmp_path)


def test_download_rejects_size_mismatch_and_leaves_no_file(tmp_path,monkeypatch):
    import io, pytest
    t=tracker()
    class Response(io.BytesIO):
        pass
    monkeypatch.setattr(t,"urlopen",lambda req,timeout:Response(b"1234"))
    target=tmp_path/"result.json"
    t._download_artifact("revision", "submissions/terminal-bench/2.0/A__m/job/trial/result.json",target,4,t.DownloadGate())
    assert target.read_bytes()==b"1234"
    dest=tmp_path/"bad.json"
    with pytest.raises(ValueError,match="size"):
        t._download_artifact("revision","submissions/terminal-bench/2.0/A__m/job/trial/result.json",dest,3,t.DownloadGate())
    assert not dest.exists()


def test_submissions_aligns_depth_with_indexed_trial_artifact_and_write_cleans_temps(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    import huggingface_hub
    import pytest

    t = tracker()
    R = t.ROOT

    class Api:
        def list_repo_tree(self, repo, repo_type, path_in_repo, revision, recursive=False):
            if path_in_repo == R:
                return [NS(path=f"{R}/BadDepth__m", tree_id="bad"), NS(path=f"{R}/Good__m", tree_id="good")]
            if path_in_repo == f"{R}/BadDepth__m":
                if recursive:
                    return [
                        NS(path=f"{R}/BadDepth__m/trial/agent/trajectory.json"),          # depth 3 (too shallow)
                        NS(path=f"{R}/BadDepth__m/a/b/c/agent/trajectory.json"),          # depth 5 (too deep)
                    ]
                return []
            if path_in_repo == f"{R}/Good__m":
                if recursive:
                    return [NS(path=f"{R}/Good__m/job1/trial1/agent/trajectory.json")]    # depth 4 (valid)
                return []
            return []

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert t.submissions("rev") == [("Good__m", "good")]

    # _write() cleans up temp files if an error occurs mid-write
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError):
        t._write(out, [{"submission": "X", "wrong_when_done": None, "unexpected_col": "boom"}])
    assert list(out.iterdir()) == []

    # Workflow uses GIT_CONFIG_* env vars instead of -c extraheader
    wf = (EX.parent.parent / ".github" / "workflows" / "tb2-tracker.yml").read_text()
    assert "GIT_CONFIG_COUNT=1" in wf
    assert "GIT_CONFIG_KEY_0=" in wf
    assert "GIT_CONFIG_VALUE_0=" in wf
    assert "git -c " not in wf
