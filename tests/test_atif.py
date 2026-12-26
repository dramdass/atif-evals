import hashlib
import json

import pytest

from atif_evals import atif
from atif_evals.cli import main
from conftest import write_traj


def test_load_basic(basic):
    t = atif.load(basic / "basic.json")
    assert len(t.steps) == 4


def test_traj_id_fallbacks(tmp_path):
    p = write_traj(tmp_path, "a")
    assert atif.traj_id(atif.load(p), p) == "run-basic"
    p = write_traj(tmp_path, "b", trajectory_id=None)
    assert atif.traj_id(atif.load(p), p) == "sess-basic"
    p = write_traj(tmp_path, "c", trajectory_id=None, session_id=None)
    assert atif.traj_id(atif.load(p), p) == "c"


def test_duplicate_ids_fail(tmp_path):
    write_traj(tmp_path, "one")
    write_traj(tmp_path, "two")
    with pytest.raises(atif.AtifError) as e:
        atif.load_dir(tmp_path)
    assert "one.json" in str(e.value) and "two.json" in str(e.value)


def test_task_id_prefers_extra(tmp_path):
    p = write_traj(tmp_path, "a", extra={"task_id": "tune-recipe"})
    assert atif.task_id(atif.load(p), p) == "tune-recipe"
    p = write_traj(tmp_path, "b")
    want = hashlib.sha256("Tune recipe.yaml for throughput. 🚀".encode()).hexdigest()[:12]
    assert atif.task_id(atif.load(p), p) == want
    data = json.loads(p.read_text())
    data["steps"] = [s for s in data["steps"] if s["source"] != "user"]
    for i, s in enumerate(data["steps"], 1):
        s["step_id"] = i
    p2 = tmp_path / "nouser.json"
    p2.write_text(json.dumps(data))
    assert atif.task_id(atif.load(p2), p2) == "nouser"


def test_field_text_paths(basic):
    step = atif.load(basic / "basic.json").steps[2]
    assert atif.field_text(step, "message") == "Looking for the recipe."
    assert atif.field_text(step, "observation.results[0].content") == "no model-deployment*.yaml found"
    assert atif.field_text(step, "tool_calls[0].arguments") == json.dumps(
        {"pattern": "*.yaml", "path": "."}, sort_keys=True, indent=2, ensure_ascii=False)


def test_string_fields_lists_every_leaf(basic):
    step = atif.load(basic / "basic.json").steps[2]
    assert set(atif.string_fields(step)) >= {
        "message", "tool_calls[0].arguments", "tool_calls[0].function_name",
        "observation.results[0].content"}


def test_validate_cli(basic, capsys):
    assert main(["validate", str(basic)]) == 0
    (basic / "bad.json").write_text('{"schema_version": "ATIF-v1.8"}')
    assert main(["validate", str(basic)]) == 1
    assert "bad.json" in capsys.readouterr().err


def test_load_rejects_symlink_fifo_and_v2_gzip(tmp_path):
    import os
    p = write_traj(tmp_path, "real")
    sym = tmp_path / "sym.json"
    sym.symlink_to(p)
    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    gz = tmp_path / "run.atif.jsonl.gz"
    gz.write_bytes(b"")
    egz = tmp_path / "run.atif-e.jsonl.gz"
    egz.write_bytes(b"")

    for bad in (sym, fifo, gz, egz):
        with pytest.raises(atif.AtifError):
            atif.load(bad)

    v2dir = tmp_path / "v2only"
    v2dir.mkdir()
    (v2dir / "only.atif.jsonl.gz").write_bytes(b"")
    with pytest.raises(atif.AtifError, match="v2"):
        atif.load_dir(v2dir)

    symdir = tmp_path / "symdir"
    symdir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(atif.AtifError):
        atif.load_dir(symdir)
