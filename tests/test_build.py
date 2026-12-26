import json

from atif_evals import splits
from atif_evals.build import build
from atif_evals.cli import main
from test_labels import mode, note, setup_data


def test_assign_is_stable_when_tasks_added():
    a = splits.assign([f"t{i}" for i in range(50)])
    b = splits.assign([f"t{i}" for i in range(80)])
    assert all(b[k] == v for k, v in a.items())


def test_assign_fractions_near_15_45_40():
    got = splits.assign([f"task-{i}" for i in range(10_000)])
    share = {s: sum(v == s for v in got.values()) / 10_000 for s in ("train", "dev", "test")}
    assert abs(share["train"] - 0.15) < 0.02 and abs(share["dev"] - 0.45) < 0.02 and abs(share["test"] - 0.40) < 0.02


def test_runs_of_one_task_share_a_split(tmp_path):
    # r1..r3 share a first user message, so one task ID and one split
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    build(adir, ddir, tmp_path / "out")
    rows = [json.loads(l) for l in (tmp_path / "out" / "dataset.jsonl").read_text().splitlines()]
    assert len({r["metadata"]["split"] for r in rows}) == 1


def test_build_is_byte_identical_twice(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    build(adir, ddir, tmp_path / "o1")
    build(adir, ddir, tmp_path / "o2")
    for f in sorted(p.relative_to(tmp_path / "o1") for p in (tmp_path / "o1").rglob("*") if p.is_file()):
        assert (tmp_path / "o1" / f).read_bytes() == (tmp_path / "o2" / f).read_bytes(), f


def test_unlabeled_modes_absent_from_target(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    build(adir, ddir, tmp_path / "out")
    rows = {json.loads(l)["id"]: json.loads(l) for l in (tmp_path / "out" / "dataset.jsonl").read_text().splitlines()}
    assert json.loads(rows["r1"]["target"]) == {"grep": "fail"}
    assert json.loads(rows["r2"]["target"]) == {"grep": "pass"}
    assert json.loads(rows["r3"]["target"]) == {}


def test_check_prints_counts_per_split(tmp_path, capsys):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    assert main(["check", str(adir), "--labels", str(ddir)]) == 0
    out = capsys.readouterr().out
    assert any(s in out for s in ("train", "dev", "test"))


def test_build_rejects_unsafe_mode_names(tmp_path):
    adir, ddir = setup_data(tmp_path, [], [mode("../../outside", [], [])])
    out = tmp_path / "out"
    assert main(["build", str(adir), "--labels", str(ddir), "--out", str(out)]) == 1
    assert not (out / "dataset.jsonl").exists()


def test_build_default_nested_out_materializes_and_runs_e2e(tmp_path, monkeypatch):
    import stat
    from inspect_ai import eval as inspect_eval
    from atif_evals import atif, runtime
    from test_runtime import CHECK

    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    # Default CLI --out is evals/atif (not a sibling of atif/)
    monkeypatch.chdir(tmp_path)
    assert main(["build", "atif", "--labels", "error_discovery_data"]) == 0
    out = tmp_path / "evals" / "atif"
    traj_dir = out / "trajectories"
    assert traj_dir.is_dir()
    assert stat.S_IMODE(traj_dir.stat().st_mode) == 0o700
    rows = [json.loads(l) for l in (out / "dataset.jsonl").read_text().splitlines()]
    assert [r["metadata"]["trajectory"] for r in rows] == [
        "trajectories/r1.json", "trajectories/r2.json", "trajectories/r3.json",
    ]
    for r in rows:
        p = out / r["metadata"]["trajectory"]
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
        assert atif.trajectory_digest(atif.load(p)) == r["metadata"]["trajectory_sha256"]

    # End-to-end through runtime._samples and runtime.make_task + inspect_eval
    samples = runtime._samples(out, "all", None)
    assert [s.id for s in samples] == ["r1", "r2", "r3"]
    (out / "checks" / "grep.py").write_text(CHECK)
    task = runtime.make_task(out, split="all")
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    assert [s.scores["grep"].value for s in log.samples] == [1, 1, 1]

    # Sibling output keeps relative paths without creating trajectories/
    sibling = tmp_path / "sibling"
    build(adir, ddir, sibling)
    assert not (sibling / "trajectories").exists()
    sib_rows = [json.loads(l) for l in (sibling / "dataset.jsonl").read_text().splitlines()]
    assert sib_rows[0]["metadata"]["trajectory"] == "../atif/r1.json"


def test_build_nested_out_rejects_symlink_trajectories(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "evals" / "atif"
    out.mkdir(parents=True)
    target = tmp_path / "escape"
    target.mkdir()
    (out / "trajectories").symlink_to(target, target_is_directory=True)
    assert main(["build", str(adir), "--labels", str(ddir), "--out", str(out)]) == 1
    assert not (out / "dataset.jsonl").exists()
    assert list(target.iterdir()) == []

    # Symlink file inside trajectories/ is also rejected
    (out / "trajectories").unlink()
    (out / "trajectories").mkdir(mode=0o700)
    (out / "trajectories" / "r1.json").symlink_to(adir / "r1.json")
    assert main(["build", str(adir), "--labels", str(ddir), "--out", str(out)]) == 1
    assert not (out / "dataset.jsonl").exists()
