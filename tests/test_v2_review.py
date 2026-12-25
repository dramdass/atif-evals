import importlib.util
import os
from pathlib import Path

import pytest

from atif_evals import atif
from atif_evals.cli import main
from atif_evals.interaction import iter_windows
from atif_evals.v2_review import project

ROOT = os.environ.get("ATIF_V2_CONFORMANCE_ROOT")
fixture_test = pytest.mark.skipif(not ROOT, reason="requires pinned official upstream conformance checkout")


def fixture(name):
    return Path(ROOT) / name


def test_sdk_is_explicit_opt_in(tmp_path):
    if importlib.util.find_spec("atif") is not None:
        pytest.skip("official SDK deliberately supplied")
    assert main(["project-v2-review", str(tmp_path / "source"), "--trajectory-id", "x", "--out", str(tmp_path / "out.json")]) == 1
    assert not (tmp_path / "out.json").exists()


@fixture_test
def test_snapshot_and_event_projection_same_identity_and_no_duplicate_humans(tmp_path):
    for name, relative in (("snapshot", "expected.atif.jsonl"), ("event", "input.atif-e.jsonl")):
        source = fixture("consolidation/basic-session/" + relative)
        path = tmp_path / (name + ".json")
        args = ["project-v2-review", str(source), "--trajectory-id", "traj-1", "--out", str(path)]
        assert main(args) == 0
        assert main(args) == 1  # refuse overwrite
        row = atif.load(path)
        assert len(row.steps) == 3
        assert sum(step.source == "user" for step in row.steps) == 1
        assert row.extra["v2_downgrade_finding_count"] > 0
        assert row.extra["partial_capture"] is True
        assert "reward" not in row.extra
        if name == "snapshot":
            from atif_evals.harbor_tasks import task_ids
            with pytest.raises(atif.AtifError, match="partial capture"):
                task_ids(tmp_path)
        with pytest.raises(atif.AtifError, match="partial capture"):
            atif.require_complete_capture(row)
        row.extra.pop("partial_capture")
        with pytest.raises(atif.AtifError, match="partial capture"):
            atif.require_complete_capture(row)
        assert all(w.action == "not_observable" for w in iter_windows(row))
    assert atif.load(tmp_path / "snapshot.json").trajectory_id == atif.load(tmp_path / "event.json").trajectory_id
    with pytest.raises(atif.AtifError, match="appears in both"):
        atif.load_dir(tmp_path)


@fixture_test
def test_reject_child_running_truncated_and_missing_id(tmp_path):
    cases = [
        ("consolidation/basic-session/expected.atif.jsonl", "traj-1#retry-1", "child"),
        ("consolidation/basic-session/expected.atif.jsonl", "missing", "explicitly selected"),
        ("reader/truncated-final-line/input.atif-e.jsonl", "missing", "rejected"),
    ]
    from atif.codec import load_trajectories
    running = "migration/v1.0-minimal/expected.atif.jsonl"
    row = load_trajectories(fixture(running)).trajectories[0]
    assert row.trajectory.status == "running"
    cases.append((running, row.trajectory_id, "completed"))
    for relative, ident, match in cases:
        source = fixture(relative)
        with pytest.raises(atif.AtifError, match=match):
            project(source, ident)
        path = tmp_path / "rejected.json"
        assert main(["project-v2-review", str(source), "--trajectory-id", ident, "--out", str(path)]) == 1
        assert not path.exists()
