"""Regression tests for the whole-branch review findings."""
import json
import shutil
import urllib.error
import urllib.request

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from atif_evals import atif, calibrate, harbor_tasks, runtime
from atif_evals.build import build
from atif_evals.convert import convert
from conftest import FIX, write_traj
from test_harbor import built as harbor_built
from test_labels import mode, note, setup_data
from test_review_server import post, srv  # noqa: F401
from test_runtime import built as runtime_built


def test_stream_conversions_get_distinct_ids(tmp_path):
    src2 = tmp_path / "other.jsonl"
    src2.write_text((FIX / "claude" / "stream.jsonl").read_text().replace(
        "11111111-2222-3333-4444-555555555555", "99999999-2222-3333-4444-555555555555"))
    a = convert(FIX / "claude" / "stream.jsonl", "claude-stream", tmp_path / "out")
    b = convert(src2, "claude-stream", tmp_path / "out")
    assert a[0] != b[0] and len(list((tmp_path / "out").glob("*.json"))) == 2
    assert a[0].stem == "11111111-2222-3333-4444-555555555555"


def test_relative_trajectories_path_from_another_cwd(tmp_path, monkeypatch):
    out = runtime_built(tmp_path)
    (out / "checks" / "grep.py").write_text((FIX.parent / "test_runtime.py").read_text().split("CHECK = '''")[1].split("'''")[0])
    # inspect eval changes into the task's folder before calling the task; the shell's PWD stays put
    monkeypatch.setenv("PWD", str(tmp_path))
    monkeypatch.chdir(out)
    task = runtime.make_task(out, trajectories="atif")
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error


def test_shared_env_keeps_subdirectories(tmp_path):
    adir, out, env = harbor_built(tmp_path)
    (env / "files").mkdir()
    (env / "files" / "app.py").write_text("print(1)\n")
    [d] = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    assert (d / "environment" / "files" / "app.py").exists()


def test_content_parts_do_not_crash(tmp_path):
    p = write_traj(tmp_path, "mm", steps=[
        {"step_id": 1, "source": "user", "message": [{"type": "text", "text": "Look at this"},
                                                     {"type": "image", "source": {"media_type": "image/png", "path": "a.png"}}]},
        {"step_id": 2, "source": "agent", "message": "ok"}])
    t = atif.load(p)
    assert "Look at this" in atif.field_text(t.steps[0], "message")
    assert "Look at this" in runtime.render(t)
    atif.task_id(t, p)


def test_carriage_returns_normalized(tmp_path):
    p = write_traj(tmp_path, "cr", steps=[{"step_id": 1, "source": "user", "message": "a\r\nb\rc\x00d"}])
    assert atif.field_text(atif.load(p).steps[0], "message") == "a\nb\ncd"


def test_server_rejects_notes_for_unknown_trajectories(srv):  # noqa: F811
    base, _ = srv
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + "/api/annotations", {"schema_version": 1, "annotations": [note("x", "not-here")]})
    assert e.value.code == 400


def test_server_rejects_non_json_posts(srv):  # noqa: F811
    base, _ = srv
    req = urllib.request.Request(base + "/api/annotations", method="POST", data=b'{"schema_version": 1, "annotations": []}',
                                 headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 415


def test_empty_test_split_keeps_calibration(tmp_path):
    from test_calibrate import seed_for
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "out"
    build(adir, ddir, out, seed=seed_for("dev"))
    (out / "checks" / "grep.py").write_text((FIX.parent / "test_runtime.py").read_text().split("CHECK = \'\'\'")[1].split("\'\'\'")[0])
    (out / "calibration.json").write_text('{"modes": {"grep": {"tpr": 0.9}}}')
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    with pytest.raises(ValueError):
        calibrate.calibrate(log.location, out, "test")
    assert json.loads((out / "calibration.json").read_text())["modes"]["grep"]["tpr"] == 0.9


def test_task_id_cannot_escape_output_dir(tmp_path):
    adir, out, env = harbor_built(tmp_path)
    write_traj(adir, "evil", trajectory_id="evil", extra={"task_id": "../victim"})
    (tmp_path / "victim").mkdir()
    (tmp_path / "victim" / "keep.txt").write_text("x")
    with pytest.raises(ValueError):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    assert (tmp_path / "victim" / "keep.txt").exists()


def test_judge_prompt_with_braces_and_markdown_verdict(tmp_path):
    out = runtime_built(tmp_path)
    (out / "prompts" / "grep.md").write_text('Example: {"path": "x"}\nMode {mode}\n{trajectory}\nAnswer PASS or FAIL.')
    grader = get_model("mockllm/model", custom_outputs=[
        ModelOutput.from_content(model="mockllm/model", content="Reasoning.\n**FAIL**") for _ in range(3)])
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model", model_roles={"grader": grader},
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    assert [s.scores["grep"].value for s in log.samples] == [1, 1, 1]
