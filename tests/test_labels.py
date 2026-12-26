import json

import pytest

from atif_evals import atif, labels
from atif_evals.cli import main
from conftest import write_traj

QUOTE = "no model-deployment*.yaml"


def setup_data(tmp_path, notes, patterns):
    adir = tmp_path / "atif"
    adir.mkdir()
    write_traj(adir, "r1", trajectory_id="r1")
    write_traj(adir, "r2", trajectory_id="r2")
    write_traj(adir, "r3", trajectory_id="r3")
    ddir = tmp_path / "error_discovery_data"
    ddir.mkdir()
    (ddir / "annotations.json").write_text(json.dumps({"schema_version": 1, "annotations": notes}))
    (ddir / "patterns.json").write_text(json.dumps({"schema_version": 1, "patterns": patterns}))
    return adir, ddir


def note(i, traj, step=3, field="observation.results[0].content", start=0, quote=QUOTE):
    return {"id": i, "trajectory_id": traj, "step_id": step, "field": field,
            "start": start, "end": start + len(quote), "quote": quote, "note": "should know the path"}


def mode(name, ids, checked):
    return {"name": name, "description": "d", "annotation_ids": ids, "checked": checked}


def matrix(adir, ddir):
    ls = labels.load_labels(ddir)
    trajs = atif.load_dir(adir)
    placed, unplaced = labels.resolve(ls, trajs)
    return labels.label_matrix(ls, placed, trajs), unplaced


def test_positive_negative_unlabeled(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    m, unplaced = matrix(adir, ddir)
    assert unplaced == []
    assert (m["r1"]["grep"], m["r2"]["grep"], m["r3"]["grep"]) == (True, False, None)


def test_mode_added_later_is_unlabeled_for_earlier_reads(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")],
                            [mode("grep", ["a1"], ["r1", "r2"]), mode("late", [], ["r1"])])
    m, _ = matrix(adir, ddir)
    assert m["r2"]["late"] is None and m["r1"]["late"] is False


def test_reanchor_after_step_renumber(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1", step=2, start=5)], [mode("grep", ["a1"], ["r1"])])
    ls = labels.load_labels(ddir)
    placed, unplaced = labels.resolve(ls, atif.load_dir(adir))
    assert unplaced == [] and placed[0].step_id == 3 and placed[0].start == 0


def test_emoji_offsets_are_code_points(tmp_path):
    q = "🚀"
    text = "Tune recipe.yaml for throughput. 🚀"
    n = note("a1", "r1", step=2, field="message", start=text.index(q), quote=q)
    assert n["start"] == 33  # code points; UTF-16 would put it at 33 too, but end differs
    adir, ddir = setup_data(tmp_path, [n], [mode("emoji", ["a1"], ["r1"])])
    ls = labels.load_labels(ddir)
    placed, unplaced = labels.resolve(ls, atif.load_dir(adir))
    assert unplaced == [] and placed[0].end - placed[0].start == 1


def test_unplaced_note_fails_check(tmp_path, capsys):
    adir, ddir = setup_data(tmp_path, [note("ghost", "r1", quote="not in the trace")],
                            [mode("grep", ["ghost"], ["r1"])])
    assert main(["check", str(adir), "--labels", str(ddir)]) == 1
    assert "ghost" in capsys.readouterr().err


def test_check_prints_counts_per_mode(tmp_path, capsys):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    assert main(["check", str(adir), "--labels", str(ddir)]) == 0
    out = capsys.readouterr().out
    assert "grep" in out and "1" in out


def test_schema_version_required(tmp_path):
    adir, ddir = setup_data(tmp_path, [], [])
    (ddir / "patterns.json").write_text(json.dumps({"patterns": []}))
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)
    (ddir / "patterns.json").write_text(json.dumps({"schema_version": True, "patterns": []}))
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)
    (ddir / "patterns.json").write_text(json.dumps({"schema_version": 1, "patterns": []}))
    (ddir / "annotations.json").write_text(json.dumps({"schema_version": True, "annotations": []}))
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)


@pytest.mark.parametrize("notes,patterns", [
    ([note("a1", "r1"), note("a1", "r2")], [mode("grep", ["a1"], ["r1"])]),
    ([note("a1", "r1")], [mode("grep", ["a1"], ["r1"]), mode("grep", [], ["r1"])]),
    ([], [mode("grep", ["missing"], ["r1"])]),
])
def test_invalid_label_references_fail_closed(tmp_path, notes, patterns):
    adir, ddir = setup_data(tmp_path, notes, patterns)
    assert main(["check", str(adir), "--labels", str(ddir)]) == 1
    assert main(["build", str(adir), "--labels", str(ddir), "--out", str(tmp_path / "benchmark")]) == 1
    assert not (tmp_path / "benchmark" / "dataset.jsonl").exists()


def test_unresolved_positive_is_not_negative(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("ghost", "r1", quote="not in the trace")],
                            [mode("grep", ["ghost"], ["r1", "r2"])])
    m, unplaced = matrix(adir, ddir)
    assert len(unplaced) == 1
    assert m["r1"]["grep"] is None
    assert m["r2"]["grep"] is False


@pytest.mark.parametrize("bad_field", [
    "__class__.__init__.__globals__",
    "model_dump.__globals__",
    "model_dump",
    "__dict__",
    "_private",
    "extra.secret",
    "observation.__class__.__name__",
])
def test_dunder_and_non_step_fields_rejected(tmp_path, bad_field):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1", field=bad_field, quote="os")],
                            [mode("grep", ["a1"], ["r1"])])
    trajs = atif.load_dir(adir)
    step = trajs["r1"][1].steps[2]
    with pytest.raises(KeyError):
        atif.field_text(step, bad_field)
    with pytest.raises(KeyError):
        atif._get(step, bad_field)
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)
    ls = labels.LabelSet(
        annotations=[labels.Annotation(**note("a1", "r1", field=bad_field, quote="Looking for the recipe."))],
        patterns=[labels.Pattern(**mode("grep", ["a1"], ["r1"]))],
    )
    placed, unplaced = labels.resolve(ls, trajs)
    assert placed == [] and len(unplaced) == 1
