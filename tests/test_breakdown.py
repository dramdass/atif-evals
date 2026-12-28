import json

import pytest

from inspect_ai import eval as inspect_eval

from atif_evals import breakdown, runtime, stats
from atif_evals.cli import main

CHECK = '''
from atif_evals.runtime import Verdict

def check(t):
    done = any(c.function_name == "mark_task_complete" for s in t.steps for c in s.tool_calls or [])
    return Verdict(failed=done, explanation="said done" if done else "did not say done")
'''


def traj(d, name, agent, task, reward, done):
    steps = [{"step_id": 1, "source": "user", "message": f"Do {task}."},
             {"step_id": 2, "source": "agent", "message": "ok",
              **({"tool_calls": [{"tool_call_id": "c", "function_name": "mark_task_complete", "arguments": {}}]} if done else {})}]
    (d / f"{name}.json").write_text(json.dumps({"schema_version": "ATIF-v1.5", "trajectory_id": name,
        "agent": {"name": agent, "version": "1"}, "steps": steps,
        "extra": {"task_id": task, "harbor": {"agent": agent, "reward": reward, "exception": None}}}))


def scored(tmp_path):
    atif_dir, ev = tmp_path / "atif", tmp_path / "ev"
    atif_dir.mkdir(); (ev / "checks").mkdir(parents=True); (ev / "prompts").mkdir()
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "said-done", "description": "Declares the task complete."}]}))
    (ev / "checks" / "said-done.py").write_text(CHECK)
    # agent a: 4 runs on 2 tasks; fails 3, says done on 3 (2 of them failures)
    traj(atif_dir, "a1", "a", "t1", 1.0, True); traj(atif_dir, "a2", "a", "t1", 0.0, True)
    traj(atif_dir, "a3", "a", "t2", 0.0, True); traj(atif_dir, "a4", "a", "t2", 0.0, False)
    # agent b: 2 runs, both fail, never says done
    traj(atif_dir, "b1", "b", "t1", 0.0, False); traj(atif_dir, "b2", "b", "t2", 0.0, False)
    [log] = inspect_eval(runtime.make_task(ev, trajectories=str(atif_dir)), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    return log.location, ev


def row(rows, group, mode):
    return next(r for r in rows if r["group"] == group and r["mode"] == mode)


def test_breakdown_by_agent(tmp_path):
    log, _ = scored(tmp_path)
    rows = breakdown.breakdown(log)
    assert row(rows, "a", "said-done")["n"] == 4 and row(rows, "a", "said-done")["rate"] == 0.75
    assert row(rows, "a", "verifier-failed")["rate"] == 0.75
    assert row(rows, "b", "said-done")["rate"] == 0.0
    lo, hi = row(rows, "a", "said-done")["ci"]
    assert 0.0 <= lo <= 0.75 <= hi <= 1.0


def test_breakdown_given_failure(tmp_path):
    log, _ = scored(tmp_path)
    rows = breakdown.breakdown(log, outcome="failed")
    assert row(rows, "a", "said-done")["n"] == 3
    assert abs(row(rows, "a", "said-done")["rate"] - 2 / 3) < 1e-9
    assert not [r for r in rows if r["mode"] == "verifier-failed"]


def test_ci_resamples_tasks_not_runs(tmp_path):
    log, _ = scored(tmp_path)
    # agent b has one run per task, both 0: every resample is 0, so the interval is Wilson's for 2 tasks
    r = row(breakdown.breakdown(log), "b", "said-done")
    assert r["tasks"] == 2 and r["ci"] == pytest.approx(stats.wilson_ci(0, 2))


def test_breakdown_corrects_only_when_calibration_matches(tmp_path):
    log, ev = scored(tmp_path)
    h = runtime.file_hash(ev / "checks" / "said-done.py")
    (ev / "calibration.json").write_text(json.dumps({"grader_model": None, "modes": {"said-done": {"tpr": 0.9, "tnr": 0.9, "hash": h}}}))
    r = row(breakdown.breakdown(log, ev / "calibration.json"), "a", "said-done")
    assert abs(r["corrected"] - (0.75 + 0.9 - 1) / 0.8) < 1e-9 and r["note"] == ""
    (ev / "calibration.json").write_text(json.dumps({"grader_model": None, "modes": {"said-done": {"tpr": 0.9, "tnr": 0.9, "hash": "other"}}}))
    r = row(breakdown.breakdown(log, ev / "calibration.json"), "a", "said-done")
    assert r["corrected"] is None and "hash" in r["note"]


def test_breakdown_cli(tmp_path, capsys):
    log, ev = scored(tmp_path)
    assert main(["breakdown", log, "--outcome", "failed"]) == 0
    out = capsys.readouterr().out
    assert "said-done" in out and "0.667" in out


NO_CALLS = '''
from atif_evals.runtime import Verdict

def check(t):
    none = not any(s.tool_calls for s in t.steps)
    return Verdict(failed=none, explanation="no tool calls" if none else "has tool calls")
'''


def test_breakdown_given_another_mode(tmp_path):
    log, ev = scored(tmp_path)
    # rescore with a second mode
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "said-done", "description": "d"}, {"name": "no-calls", "description": "n"}]}))
    (ev / "checks" / "no-calls.py").write_text(NO_CALLS)
    [log] = inspect_eval(runtime.make_task(ev, trajectories=str(tmp_path / "atif")), model="mockllm/model",
                         log_dir=str(tmp_path / "logs2"), display="none")
    rows = breakdown.breakdown(log.location, given="said-done")
    assert row(rows, "a", "no-calls")["n"] == 3 and row(rows, "a", "no-calls")["rate"] == 0.0
    assert not [r for r in rows if r["mode"] == "said-done"]
    assert not [r for r in rows if r["group"] == "b"]  # b never said done


def test_breakdown_invalidates_calibration_on_mixed_or_missing_scorer_hash(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from atif_evals import atif

    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"grader_model": None, "modes": {"said-done": {"tpr": 0.9, "tnr": 0.9, "hash": "good"}}}))

    def fake_log(hashes):
        samples = [
            SimpleNamespace(
                id=f"s{i}",
                metadata={"agent": "a", "task_id": f"t{i}", "reward": 0.0},
                scores={"said-done": SimpleNamespace(value=1, metadata={"hash": h} if h is not None else {})},
            )
            for i, h in enumerate(hashes)
        ]
        return SimpleNamespace(eval=SimpleNamespace(model_roles={}), samples=samples)

    # Consistent hash applies calibration.
    monkeypatch.setattr(atif, "read_local_eval_log", lambda *a, **kw: fake_log(["good", "good"]))
    r_ok = row(breakdown.breakdown("dummy.eval", cal), "a", "said-done")
    assert r_ok["corrected"] is not None and r_ok["note"] == ""

    # Mixed or missing hash invalidates calibration even if the last sample has the matching hash.
    for bad_hashes in (["other", "good"], [None, "good"], ["good", None], ["good", ""]):
        monkeypatch.setattr(atif, "read_local_eval_log", lambda *a, _h=bad_hashes, **kw: fake_log(_h))
        r_bad = row(breakdown.breakdown("dummy.eval", cal), "a", "said-done")
        assert r_bad["corrected"] is None and "hash" in r_bad["note"], bad_hashes
