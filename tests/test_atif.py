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


def test_validate_cli_hardening(tmp_path, capsys):
    import os

    # Missing dir -> exit 1
    assert main(["validate", str(tmp_path / "missing")]) == 1
    capsys.readouterr()

    # Invalid single regular file -> exit 1
    reg = tmp_path / "file.json"
    reg.write_text("{}")
    assert main(["validate", str(reg)]) == 1
    capsys.readouterr()

    # Symlink dir -> exit 1; valid single file -> exit 0; symlink single file & v2 single file -> exit 1
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    write_traj(real_dir, "a", trajectory_id="a")
    assert main(["validate", str(real_dir / "a.json")]) == 0
    sym_file = tmp_path / "sym_file.json"
    sym_file.symlink_to(real_dir / "a.json")
    assert main(["validate", str(sym_file)]) == 1
    v2_single = tmp_path / "single.atif.jsonl"
    v2_single.write_text('{"type":"header"}\n')
    assert main(["validate", str(v2_single)]) == 1
    capsys.readouterr()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir, target_is_directory=True)
    assert main(["validate", str(sym_dir)]) == 1
    capsys.readouterr()

    # Dual snapshot (v1 .json + v2 .atif.jsonl) succeeds
    (real_dir / "a.atif.jsonl").write_text('{"type":"header"}\n')
    assert main(["validate", str(real_dir)]) == 0

    # V2-only dir fails
    v2_dir = tmp_path / "v2only"
    v2_dir.mkdir()
    (v2_dir / "only.atif-e.jsonl.gz").write_bytes(b"")
    assert main(["validate", str(v2_dir)]) == 1
    assert "v2" in capsys.readouterr().err

    # Duplicate trajectory_id fails
    dup_dir = tmp_path / "dups"
    dup_dir.mkdir()
    write_traj(dup_dir, "one", trajectory_id="same")
    write_traj(dup_dir, "two", trajectory_id="same")
    assert main(["validate", str(dup_dir)]) == 1
    err = capsys.readouterr().err
    assert "one.json" in err and "two.json" in err

    # Collects ALL errors (invalid JSON + symlink + FIFO) before exiting 1
    multi = tmp_path / "multi"
    multi.mkdir()
    (multi / "bad1.json").write_text('{"schema_version": "ATIF-v1.8"}')
    (multi / "bad2.json").write_text("{broken")
    (multi / "sym.json").symlink_to(real_dir / "a.json")
    os.mkfifo(multi / "pipe.json")
    assert main(["validate", str(multi)]) == 1
    err = capsys.readouterr().err
    for name in ("bad1.json", "bad2.json", "sym.json", "pipe.json"):
        assert name in err
