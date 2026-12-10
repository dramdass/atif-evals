import json

from inspect_ai.dataset import Sample  # noqa: F401  (runtime returns Samples)

from atif_evals import atif, runtime
from atif_evals.convert import convert

TRAJ = {"schema_version": "ATIF-v1.5", "session_id": "SESSION", "agent": {"name": "terminus-2", "version": "2.0.0", "model_name": "openai/glm-5"},
        "steps": [{"step_id": 1, "source": "user", "message": "Fix the build."},
                  {"step_id": 2, "source": "agent", "message": "Done.",
                   "tool_calls": [{"tool_call_id": "c1", "function_name": "mark_task_complete", "arguments": {}}]}]}


def trial(job, name, reward, exception=None, with_traj=True):
    d = job / name
    (d / "verifier").mkdir(parents=True)
    task = name.rsplit("__", 1)[0]
    (d / "result.json").write_text(json.dumps({
        "task_name": task, "trial_name": name,
        "agent_info": {"name": "terminus-2", "version": "2.0.0", "model_info": {"name": "glm-5", "provider": "openai"}},
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": {"exception_type": exception} if exception else None}))
    if with_traj:
        (d / "agent").mkdir()
        (d / "agent" / "trajectory.json").write_text(json.dumps({**TRAJ, "session_id": name}))
    return d


def job_dir(tmp_path):
    job = tmp_path / "job"
    trial(job, "build-x__AAA", 1.0)
    trial(job, "build-x__BBB", 0.0, exception="AgentTimeoutError")
    trial(job, "fix-y__CCC", 0.0, with_traj=False)
    return job


def test_harbor_job_converts_each_trial_with_outcome(tmp_path, capsys):
    out = convert(job_dir(tmp_path), "harbor-job", tmp_path / "atif")
    assert sorted(p.stem for p in out) == ["build-x__AAA", "build-x__BBB"]
    t = atif.load(tmp_path / "atif" / "build-x__BBB.json")
    assert t.extra["task_id"] == "build-x"
    assert t.extra["harbor"] == {"agent": "terminus-2/glm-5", "reward": 0.0, "exception": "AgentTimeoutError"}
    assert atif.task_id(t, tmp_path / "atif" / "build-x__BBB.json") == "build-x"
    assert "fix-y__CCC" in capsys.readouterr().err


def test_harbor_job_accepts_a_directory_of_jobs(tmp_path):
    root = tmp_path / "sub"
    job_dir(root / "2026-01-01")
    assert len(convert(root, "harbor-job", tmp_path / "atif")) == 2


def test_unlabeled_samples_carry_agent_and_reward(tmp_path):
    convert(job_dir(tmp_path), "harbor-job", tmp_path / "atif")
    samples = runtime._samples(tmp_path, "unlabeled", str(tmp_path / "atif"))
    meta = {s.id: s.metadata for s in samples}
    assert meta["build-x__AAA"]["agent"] == "terminus-2/glm-5"
    assert meta["build-x__AAA"]["reward"] == 1.0
    assert meta["build-x__BBB"]["task_id"] == "build-x"


def test_unlabeled_samples_without_harbor_extra_use_the_trajectory_agent(tmp_path):
    (tmp_path / "atif").mkdir()
    (tmp_path / "atif" / "t.json").write_text(json.dumps({**TRAJ, "session_id": "t"}))
    [s] = runtime._samples(tmp_path, "unlabeled", str(tmp_path / "atif"))
    assert s.metadata["agent"] == "terminus-2/openai/glm-5" and s.metadata["reward"] is None
