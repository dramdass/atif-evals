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


def test_fields_the_schema_rejects_are_dropped_and_recorded(tmp_path):
    job = tmp_path / "job"
    d = trial(job, "build-x__AAA", 1.0)
    data = json.loads((d / "agent" / "trajectory.json").read_text())
    data["final_metrics"] = {"total_prompt_tokens": 10, "total_tokens": 99}
    (d / "agent" / "trajectory.json").write_text(json.dumps(data))
    [p] = convert(job, "harbor-job", tmp_path / "atif")
    t = atif.load(p)
    assert t.final_metrics.total_prompt_tokens == 10
    assert t.extra["harbor"]["dropped"] == ["final_metrics.total_tokens"]


def test_unloadable_trajectory_is_skipped_with_a_warning(tmp_path, capsys):
    job = tmp_path / "job"
    d = trial(job, "build-x__AAA", 1.0)
    (d / "agent" / "trajectory.json").write_text('{"steps": "nope"}')
    trial(job, "build-x__BBB", 0.0)
    assert [p.stem for p in convert(job, "harbor-job", tmp_path / "atif")] == ["build-x__BBB"]
    assert "build-x__AAA" in capsys.readouterr().err


def test_agent_label_falls_back_to_the_trajectory_model(tmp_path):
    job = tmp_path / "job"
    d = trial(job, "build-x__AAA", 1.0)
    r = json.loads((d / "result.json").read_text())
    r["agent_info"] = {"name": "nexau"}
    (d / "result.json").write_text(json.dumps(r))
    [p] = convert(job, "harbor-job", tmp_path / "atif")
    assert atif.load(p).extra["harbor"]["agent"] == "nexau/openai/glm-5"


def test_duplicate_trial_names_across_jobs_never_overwrite(tmp_path):
    root = tmp_path / "submission"
    trial(root / "job-a", "build-x__SAME", 1.0)
    trial(root / "job-b", "build-x__SAME", 0.0)
    out = convert(root, "harbor-job", tmp_path / "atif")
    assert len(out) == len(set(out)) == 2
    assert sorted(atif.load(p).extra["harbor"]["reward"] for p in out) == [0.0, 1.0]
    assert len({atif.traj_id(atif.load(p), p) for p in out}) == 2


def test_nonfinite_or_invalid_reward_is_unobserved(tmp_path):
    job = tmp_path / "job"
    trial(job, "bad-null__X", None)
    trial(job, "bad-nan__X", "NaN")
    trial(job, "bad-string__X", "not a reward")
    trial(job, "good__X", 1.0)
    rows = [atif.load(p) for p in convert(job, "harbor-job", tmp_path / "atif")]
    assert len(rows) == 4
    assert sum(t.extra["harbor"]["reward"] is None for t in rows) == 3


def test_malformed_trial_result_does_not_drop_other_trials(tmp_path):
    job = tmp_path / "job"
    bad = trial(job, "bad__X", 0.0)
    (bad / "result.json").write_text("{not json")
    trial(job, "good__X", 1.0)
    rows = [atif.load(p) for p in convert(job, "harbor-job", tmp_path / "atif")]
    assert len(rows) == 2
    bad_row = next(t for t in rows if t.trajectory_id == "bad__X")
    assert bad_row.extra["harbor"]["reward"] is None
    assert bad_row.extra["harbor"]["result_error"] is True


def test_dual_snapshot_is_counted_once_and_v2_only_is_explicit(tmp_path,capsys):
    from atif_evals.convert.harbor_job import convert
    import json
    trial=tmp_path/"job"/"task__one"
    agent=trial/"agent";agent.mkdir(parents=True)
    (trial/"result.json").write_text(json.dumps({"trial_name":"task__one","task_name":"task"}))
    (agent/"trajectory.json").write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"task__one","agent":{"name":"fake","version":"1"},"steps":[{"step_id":1,"source":"user","message":"hello"}]}))
    (agent/"trajectory.atif.jsonl").write_text('{"type":"header","schema_version":"ATIF-v2.0"}\n')
    (agent/"trajectory.atif-e.jsonl").write_text('{"type":"event"}\n')
    assert len(convert(tmp_path))==1
    (agent/"trajectory.json").unlink()
    assert convert(tmp_path)==[]
    assert "ATIF v2" in capsys.readouterr().err


def test_harbor_job_hardening_bool_reward_trials_bounds_symlinks_and_load(tmp_path, capsys):
    from atif_evals.convert import harbor_job

    # Bool rewards rejected (treated as unobserved None, not 1.0/0.0)
    job = tmp_path / "job"
    trial(job, "bool-true__X", True)
    trial(job, "bool-false__X", False)
    trial(job, "num__X", 1.0)
    rows = {t.trajectory_id: t for t in harbor_job.convert(job)}
    assert rows["bool-true__X"].extra["harbor"]["reward"] is None
    assert rows["bool-false__X"].extra["harbor"]["reward"] is None
    assert rows["num__X"].extra["harbor"]["reward"] == 1.0

    # _trials(src) when src itself is named "agent" must not escape to src.parent
    single = trial(tmp_path / "escape", "build-x__A", 1.0)
    assert list(harbor_job._trials(single / "agent")) == []

    # Symlink trajectory.json, result.json, and reward.txt are rejected / fail closed
    sym_job = tmp_path / "sym_job"
    t1 = trial(sym_job, "sym-traj__A", 1.0)
    real_traj = tmp_path / "real_traj.json"
    real_traj.write_text((t1 / "agent" / "trajectory.json").read_text())
    (t1 / "agent" / "trajectory.json").unlink()
    (t1 / "agent" / "trajectory.json").symlink_to(real_traj)
    t2 = trial(sym_job, "sym-res__B", 1.0)
    real_res = tmp_path / "real_res.json"
    real_res.write_text((t2 / "result.json").read_text())
    (t2 / "result.json").unlink()
    (t2 / "result.json").symlink_to(real_res)
    (t2 / "verifier" / "reward.txt").symlink_to(real_res)
    out = harbor_job.convert(sym_job)
    assert [t.trajectory_id for t in out] == ["sym-res__B"]
    assert out[0].extra["harbor"]["result_error"] is True
    assert out[0].extra["harbor"]["reward"] is None

    # _load handles non-dict/list extra_forbidden locations safely without TypeError
    bad_job = tmp_path / "bad_load"
    tb = trial(bad_job, "bad-extra__C", 1.0)
    doc = json.loads((tb / "agent" / "trajectory.json").read_text())
    doc["steps"][0]["observation"] = {"results": [{"content": "x", "extra_nope": 1}]}
    (tb / "agent" / "trajectory.json").write_text(json.dumps(doc))
    loaded = harbor_job.convert(bad_job)
    assert len(loaded) == 1
    assert "steps.0.observation.results.0.extra_nope" in loaded[0].extra["harbor"]["dropped"]
