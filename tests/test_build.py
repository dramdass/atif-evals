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
