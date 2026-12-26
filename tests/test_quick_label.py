"""Yes/no labeling: suggest a balanced sample from a scored log, label it with /api/label."""
import json
import pytest

from atif_evals import atif, labels
from atif_evals.quick import suggest
from test_labels import mode, setup_data
from test_review_server import get, post, srv  # noqa: F401

FINAL = "Done: raised max batch size."


def test_label_yes_records_an_annotation_and_checked(srv):  # noqa: F811
    base, ddir = srv
    post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "failed": True,
                               "step_id": 4, "field": "message", "quote": FINAL, "note": "judge was right"})
    pat = next(p for p in get(base + "/api/patterns")["patterns"] if p["name"] == "grep")
    ann = get(base + "/api/annotations")["annotations"]
    new = next(a for a in ann if a["trajectory_id"] == "r2")
    assert new["id"] in pat["annotation_ids"] and "r2" in pat["checked"]
    assert (new["start"], new["end"], new["by"]) == (0, len(FINAL), "human-quick")
    ls = labels.load_labels(ddir)
    placed, unplaced = labels.resolve(ls, atif.load_dir(ddir.parent / "atif"))
    assert not unplaced


def test_label_no_marks_checked_and_replaces_an_earlier_yes(srv):  # noqa: F811
    base, _ = srv
    post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "failed": True, "step_id": 4, "field": "message", "quote": FINAL})
    post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "failed": False})
    pat = next(p for p in get(base + "/api/patterns")["patterns"] if p["name"] == "grep")
    assert "r2" in pat["checked"]
    assert not [a for a in get(base + "/api/annotations")["annotations"] if a["trajectory_id"] == "r2"]


def test_label_resolves_its_suggestion(srv):  # noqa: F811
    base, _ = srv
    post(base + "/api/suggestions", [{"id": "s1", "trajectory_id": "r3", "mode": "grep", "status": "pending"}])
    post(base + "/api/label", {"trajectory_id": "r3", "mode": "grep", "failed": False, "suggestion_id": "s1"})
    assert get(base + "/api/suggestions")[0]["status"] == "labeled"


class _Score:
    def __init__(self, value, explanation, step_id=None):
        self.value, self.explanation, self.metadata = value, explanation, {"step_id": step_id}


class _Sample:
    def __init__(self, i, path, value, sha256="auto"):
        meta = {"trajectory": str(path)}
        if sha256 == "auto":
            from pathlib import Path
            p = Path(path)
            if p.is_file() and not p.is_symlink():
                meta["trajectory_sha256"] = atif.trajectory_digest(atif.load(p))
        elif sha256 is not None:
            meta["trajectory_sha256"] = sha256
        self.id, self.metadata = i, meta
        self.scores = {"grep": _Score(value, f"judge says {value}")}


def test_suggest_balances_verdicts_and_anchors_quotes(tmp_path, monkeypatch):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], [])])
    samples = [_Sample(f"r{i}", adir / f"r{i}.json", v) for i, v in ((1, 1), (2, 0), (3, 0))]
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: samples)
    out = suggest("log.eval", ["grep"], ddir, n=2, seed="s")
    assert sorted(s["verdict"] for s in out) == ["fail", "pass"]
    saved = json.loads((ddir / "suggestions.json").read_text())
    assert {s["trajectory_id"] for s in saved} == {s["trajectory_id"] for s in out}
    assert json.loads((ddir / "samples.json").read_text()) == sorted({s["trajectory_id"] for s in out})
    for s in saved:
        t = atif.load(adir / f"{s['trajectory_id']}.json")
        step = next(x for x in t.steps if x.step_id == s["step_id"])
        assert s["quote"] in atif.field_text(step, s["field"]) and s["status"] == "pending"


def test_suggest_cli(tmp_path, monkeypatch, capsys):
    from atif_evals.cli import main
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], [])])
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", adir / "r1.json", 1)])
    assert main(["suggest", "log.eval", "--mode", "grep", "--data", str(ddir), "-n", "4"]) == 0
    assert "1 runs to label" in capsys.readouterr().out


def test_label_clear_undoes_an_answer(srv):  # noqa: F811
    base, _ = srv
    post(base + "/api/suggestions", [{"id": "s1", "trajectory_id": "r2", "mode": "grep", "status": "pending"}])
    post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "failed": True, "step_id": 4,
                               "field": "message", "quote": FINAL, "suggestion_id": "s1"})
    post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "clear": True, "suggestion_id": "s1"})
    pat = next(p for p in get(base + "/api/patterns")["patterns"] if p["name"] == "grep")
    assert "r2" not in pat["checked"] and not any(a["trajectory_id"] == "r2" for a in get(base + "/api/annotations")["annotations"])
    assert get(base + "/api/suggestions")[0]["status"] == "pending"


def test_suggest_shows_the_last_agent_message_not_a_tool_name(tmp_path, monkeypatch):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], [])])
    p = adir / "r1.json"
    d = json.loads(p.read_text())
    last = len(d["steps"]) + 1
    d["steps"].append({"step_id": last, "source": "agent", "message": "",
                       "tool_calls": [{"tool_call_id": "z", "function_name": "mark_task_complete", "arguments": {}}]})
    p.write_text(json.dumps(d))
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", p, 1)])
    [s] = suggest("log.eval", ["grep"], ddir, n=2)
    assert s["field"] == "message" and s["step_id"] != last and s["quote"] != "mark_task_complete"


def test_suggest_does_not_reopen_resolved_labels(tmp_path, monkeypatch):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], [])])
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", adir / "r1.json", 1)])
    [first] = suggest("log.eval", ["grep"], ddir, n=2)
    f = ddir / "suggestions.json"
    d = json.loads(f.read_text())
    d[0]["status"] = "labeled"
    f.write_text(json.dumps(d))
    assert suggest("log.eval", ["grep"], ddir, n=2) == []
    assert json.loads(f.read_text())[0]["status"] == "labeled"


def test_review_rejects_nonlocal_host_and_cross_origin(srv):
    import urllib.request, urllib.error
    base, _ = srv
    for req in [urllib.request.Request(base+"/api/samples",headers={"Host":"untrusted.example"}),
                urllib.request.Request(base+"/api/label",data=b"{}",headers={"Content-Type":"application/json","Origin":"https://untrusted.example"},method="POST")]:
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 403


def test_suggest_resolves_relative_trajectories_and_verifies_digest(tmp_path, monkeypatch):
    import stat
    from inspect_ai import eval as inspect_eval
    from atif_evals import runtime
    from atif_evals.build import build
    from atif_evals.cli import main
    from test_labels import note
    from test_runtime import CHECK

    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "evals" / "atif"
    build(adir, ddir, out)
    (out / "checks" / "grep.py").write_text(CHECK)
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error

    # CLI with --eval-dir works on relative materialized trajectory paths
    qdir = tmp_path / "qdata"
    qdir.mkdir(mode=0o755)
    assert main(["suggest", log.location, "--mode", "grep", "--data", str(qdir), "--eval-dir", str(out), "-n", "2"]) == 0
    assert stat.S_IMODE(qdir.stat().st_mode) == 0o700
    assert len(json.loads((qdir / "suggestions.json").read_text())) == 2

    # Tampered trajectory fails digest verification
    mat = out / "trajectories" / "r1.json"
    doc = json.loads(mat.read_text())
    doc["steps"][0]["message"] = "tampered prompt"
    mat.write_text(json.dumps(doc))
    with pytest.raises(atif.AtifError, match="trajectory content changed"):
        suggest(log.location, ["grep"], tmp_path / "qdata2", n=3, eval_dir=out)


def test_suggest_rejects_symlinks_and_traversal(tmp_path, monkeypatch):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], [])])
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", adir / "r1.json", 1)])

    # Symlink data_dir rejected
    sym_dir = tmp_path / "sym_data"
    sym_dir.symlink_to(ddir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        suggest("log.eval", ["grep"], sym_dir, n=2)

    # Symlink suggestions.json rejected
    other = tmp_path / "other.json"
    other.write_text("[]")
    (ddir / "suggestions.json").symlink_to(other)
    with pytest.raises(atif.AtifError):
        suggest("log.eval", ["grep"], ddir, n=2)
    (ddir / "suggestions.json").unlink()

    # Symlink samples.json rejected
    (ddir / "samples.json").symlink_to(other)
    with pytest.raises(atif.AtifError):
        suggest("log.eval", ["grep"], ddir, n=2)
    (ddir / "samples.json").unlink()

    # Relative path escaping eval_dir parent rejected
    eval_dir = tmp_path / "sub" / "eval"
    eval_dir.mkdir(parents=True)
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", "../../atif/r1.json", 1)])
    with pytest.raises(atif.AtifError, match="escapes"):
        suggest("log.eval", ["grep"], ddir, n=2, eval_dir=eval_dir)
