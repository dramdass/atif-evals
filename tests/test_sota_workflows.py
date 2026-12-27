"""Integration tests for dual-uncertainty CIs in calibrate/breakdown/report and task-diverse/adaptive suggest."""
import json
from pathlib import Path

from inspect_ai import eval as inspect_eval

from atif_evals import atif, breakdown, calibrate, quick, report, runtime
from atif_evals.cli import main


CHECK = '''
from atif_evals.runtime import Verdict

def check(t):
    done = any(c.function_name == "mark_task_complete" for s in t.steps for c in s.tool_calls or [])
    return Verdict(failed=done, explanation="said done" if done else "did not say done", step_id=2)
'''


def _write_run(d: Path, tid: str, task: str, *, agent="agent-a", reward=1.0, done=False):
    steps = [
        {"step_id": 1, "source": "user", "message": f"Task {task}"},
        {
            "step_id": 2,
            "source": "agent",
            "message": f"Finished {tid}.",
            **({"tool_calls": [{"tool_call_id": "c1", "function_name": "mark_task_complete", "arguments": {}}]} if done else {}),
        },
    ]
    (d / f"{tid}.json").write_text(json.dumps({
        "schema_version": "ATIF-v1.5",
        "trajectory_id": tid,
        "agent": {"name": agent, "version": "1"},
        "steps": steps,
        "extra": {"task_id": task, "harbor": {"agent": agent, "reward": reward, "exception": None}},
    }))


def test_breakdown_dual_uncertainty_and_reliability_cli(tmp_path: Path, capsys):
    adir, ev = tmp_path / "atif", tmp_path / "ev"
    adir.mkdir()
    (ev / "checks").mkdir(parents=True)
    (ev / "prompts").mkdir()
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "said-done", "description": "d"}]}))
    (ev / "checks" / "said-done.py").write_text(CHECK)

    # 3 tasks, 2 trials each
    _write_run(adir, "t1_1", "t1", reward=1.0, done=True)
    _write_run(adir, "t1_2", "t1", reward=1.0, done=True)
    _write_run(adir, "t2_1", "t2", reward=1.0, done=True)
    _write_run(adir, "t2_2", "t2", reward=0.0, done=True)
    _write_run(adir, "t3_1", "t3", reward=0.0, done=False)
    _write_run(adir, "t3_2", "t3", reward=0.0, done=False)

    [log] = inspect_eval(runtime.make_task(ev, trajectories=str(adir)), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    h = runtime.file_hash(ev / "checks" / "said-done.py")
    (ev / "calibration.json").write_text(json.dumps({
        "grader_model": None,
        "modes": {"said-done": {"tpr": 0.9, "tnr": 0.85, "n_pos": 25, "n_neg": 25, "hash": h}},
    }))

    rows = breakdown.breakdown(log.location, ev / "calibration.json")
    sd = next(r for r in rows if r["mode"] == "said-done")
    assert sd["dual_uncertainty"] is True
    assert sd["corrected_ci"] is not None
    assert 0.0 <= sd["corrected_ci"][0] <= sd["corrected"] <= sd["corrected_ci"][1] <= 1.0

    # Unlabeled calibration report also emits dual-uncertainty CI & optimal allocation
    unl = calibrate.unlabeled_rates(log.location, ev / "calibration.json")["said-done"]
    assert unl["dual_uncertainty"] is True
    assert unl["corrected_ci"] is not None
    assert 0.0 <= unl["optimal_pos_share"] <= 1.0

    # CLI --reliability and --json
    assert main(["breakdown", log.location, "--eval-dir", str(ev), "--reliability", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    rel = parsed["reliability"]["agent-a"]
    assert rel["pass_at_k"]["2"]["rate"] == 2 / 3
    assert rel["pass_pow_k"]["2"]["rate"] == 1 / 3
    assert rel["consistency"]["always_pass"] == 1
    assert rel["consistency"]["flaky"] == 1
    assert rel["consistency"]["always_fail"] == 1


def test_suggest_task_diverse_and_adaptive_strategies(tmp_path: Path):
    adir, ev, ddir = tmp_path / "atif", tmp_path / "ev", tmp_path / "data"
    adir.mkdir()
    (ev / "checks").mkdir(parents=True)
    (ev / "prompts").mkdir()
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "said-done", "description": "d"}]}))
    (ev / "checks" / "said-done.py").write_text(CHECK)

    # Task t1 has 5 duplicate flagged runs; tasks t2, t3, t4 each have 1 flagged run (plus 4 clean on t5..t8)
    for i in range(5):
        _write_run(adir, f"t1_{i}", "t1", reward=1.0, done=True)
    for t in ("t2", "t3", "t4"):
        _write_run(adir, f"{t}_0", t, reward=0.0, done=True)  # discordant (failed reward vs done=True)
    for t in ("t5", "t6", "t7", "t8"):
        _write_run(adir, f"{t}_0", t, reward=1.0, done=False)

    [log] = inspect_eval(runtime.make_task(ev, trajectories=str(adir)), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")

    # task-diverse picking 4 flagged + 4 clean MUST cover all 4 unique flagged tasks (t1, t2, t3, t4)
    out = quick.suggest(log.location, ["said-done"], ddir, n=8, seed="s", eval_dir=ev, strategy="task-diverse")
    flagged_ids = [s["trajectory_id"] for s in out if s["verdict"] == "fail"]
    flagged_tasks = {tid.split("_")[0] for tid in flagged_ids}
    assert flagged_tasks == {"t1", "t2", "t3", "t4"}

    # adaptive with high-prevalence calibration shifts quota toward flagged runs (>50% when theta high)
    h = runtime.file_hash(ev / "checks" / "said-done.py")
    cal = ev / "calibration.json"
    cal.write_text(json.dumps({
        "grader_model": None,
        "modes": {"said-done": {"tpr": 0.75, "tnr": 0.95, "n_pos": 20, "n_neg": 20, "hash": h}},
    }))
    out_ad = quick.suggest(log.location, ["said-done"], tmp_path / "data2", n=6, seed="s",
                           eval_dir=ev, strategy="adaptive", calibration=cal)
    n_flagged_ad = sum(1 for s in out_ad if s["verdict"] == "fail")
    assert n_flagged_ad >= 4  # shifted toward positives since TPR variance dominates


def test_report_data_json_and_dual_ci(tmp_path: Path, capsys):
    job = tmp_path / "job"
    for idx, (task, r) in enumerate([("t1", 1), ("t1", 0), ("t2", 1), ("t3", 0)]):
        t = job / f"{task}__claude__{idx}"
        (t / "verifier").mkdir(parents=True)
        (t / "verifier" / "reward.json").write_text(json.dumps({"grep": r}))
        (t / "result.json").write_text(json.dumps({"task_name": task, "agent_info": {"name": "claude"}}))
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"grader_model": None, "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "n_pos": 30, "n_neg": 30, "hash": "x"}}}))
    rows = report.report_data(job, cal)
    assert len(rows) == 1
    assert rows[0]["tasks"] == 3 and rows[0]["n"] == 4
    assert rows[0]["observed"] == 0.5
    assert 0.0 <= rows[0]["observed_ci"][0] <= 0.5 <= rows[0]["observed_ci"][1] <= 1.0
    assert main(["report", str(job), "--calibration", str(cal), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed[0]["tasks"] == 3
