import json
import tomllib

from harbor.models.task.config import TaskConfig

from atif_evals import harbor_tasks, report
from atif_evals.build import build
from conftest import write_traj
from test_labels import mode, note, setup_data
from test_runtime import CHECK


def built(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "evals"
    build(adir, ddir, out)
    (out / "checks" / "grep.py").write_text(CHECK)
    env = tmp_path / "env"
    env.mkdir()
    (env / "Dockerfile").write_text("FROM python:3.12-slim\n")
    return adir, out, env


def test_one_task_per_task_id(tmp_path):
    adir, out, env = built(tmp_path)
    write_traj(adir, "other", trajectory_id="other", extra={"task_id": "second-task"})
    dirs = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    assert len(dirs) == 2  # r1..r3 share one task, "other" is its own
    for d in dirs:
        assert (d / "instruction.md").read_text().strip()
        assert (d / "tests" / "test.sh").exists() and (d / "tests" / "eval" / "checks" / "grep.py").exists()


def test_no_user_step_is_skipped_with_warning(tmp_path, capsys):
    adir, out, env = built(tmp_path)
    data = json.loads((adir / "r1.json").read_text())
    data["trajectory_id"] = "nouser"
    data["extra"] = {"task_id": "nouser-task"}
    data["steps"] = [s for s in data["steps"] if s["source"] != "user"]
    for i, s in enumerate(data["steps"], 1):
        s["step_id"] = i
    (adir / "nouser.json").write_text(json.dumps(data))
    dirs = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    assert all("nouser" not in d.name for d in dirs)
    assert "nouser" in capsys.readouterr().err


def test_per_task_env_overrides_shared(tmp_path):
    adir, out, env = built(tmp_path)
    tid = harbor_tasks.task_ids(adir)[0]
    (env / tid).mkdir()
    (env / tid / "Dockerfile").write_text("FROM special\n")
    [d] = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    assert (d / "environment" / "Dockerfile").read_text() == "FROM special\n"


def test_task_toml_declares_trajectory_artifact(tmp_path):
    adir, out, env = built(tmp_path)
    [d] = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    cfg = tomllib.loads((d / "task.toml").read_text())
    TaskConfig.model_validate(cfg)
    assert cfg["verifier"]["environment_mode"] == "separate"
    assert {"source": "/logs/agent/trajectory.json", "destination": "trajectory.json"} in cfg["artifacts"]


def test_report_from_fake_job_dir(tmp_path):
    job = tmp_path / "job"
    for agent, rewards in (("claude-code", [1, 0]), ("pi", [0, 0])):
        for i, r in enumerate(rewards):
            t = job / f"task__{agent}__{i}"
            (t / "verifier").mkdir(parents=True)
            (t / "verifier" / "reward.json").write_text(json.dumps({"grep": r, "any_failure": r}))
            (t / "config.json").write_text(json.dumps({"agent": {"name": agent}}))
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"grader_model": None, "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "hash": "x"}}}))
    text = report.report(job, cal)
    assert "claude-code" in text and "pi" in text and "0.500" in text


def test_reward_command_writes_mode_rewards(tmp_path, capsys):
    from inspect_ai import eval as inspect_eval

    from atif_evals import runtime
    from atif_evals.cli import main
    adir, out, _ = built(tmp_path)
    [log] = inspect_eval(runtime.make_task(out, trajectories=str(adir / "r1.json")), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    assert main(["reward", log.location]) == 0
    assert json.loads(capsys.readouterr().out) == {"grep": 1, "any_failure": 1}


def test_verifier_runs_in_uv_image(tmp_path):
    adir, out, env = built(tmp_path)
    [d] = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    cfg = tomllib.loads((d / "task.toml").read_text())
    assert cfg["verifier"]["environment"]["docker_image"].startswith("ghcr.io/astral-sh/uv:")


def test_grader_model_valid_is_written_to_toml_and_script(tmp_path):
    adir, out, env = built(tmp_path)
    (out / "calibration.json").write_text(json.dumps({"grader_model": "anthropic/claude-sonnet-4-5:latest", "modes": {}}))
    [d] = harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor")
    cfg = tomllib.loads((d / "task.toml").read_text())
    TaskConfig.model_validate(cfg)
    assert cfg["verifier"]["env"] == {"ANTHROPIC_API_KEY": "${ANTHROPIC_API_KEY}"}
    assert "--model-role grader=anthropic/claude-sonnet-4-5:latest" in (d / "tests" / "test.sh").read_text()


def test_grader_model_rejects_shell_and_toml_injection(tmp_path):
    import pytest
    adir, out, env = built(tmp_path)
    payloads = [
        "openai/gpt-4o; id",
        "openai/$(id)",
        "openai/`id`",
        "openai/gpt-4o && echo pwned",
        "openai/gpt-4o\n[verifier]\ntimeout_sec = 1",
        "openai]\n[evil/model",
        "123bad/model",
        "bad.prov/model",
        "OPENAI/gpt-4o",
        "openai/",
        "/model",
        "",
        "openai/gpt-4o\n",
    ]
    for bad in payloads:
        (out / "calibration.json").write_text(json.dumps({"grader_model": bad, "modes": {}}))
        with pytest.raises(ValueError):
            harbor_tasks.write_tasks(adir, out, env, tmp_path / "harbor-bad")
        with pytest.raises(ValueError):
            harbor_tasks._toml("valid-task", bad)
    assert not (tmp_path / "harbor-bad").exists()
