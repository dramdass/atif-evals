import json
from pathlib import Path

from inspect_ai import eval as inspect_eval

from atif_evals import compare, runtime
from atif_evals.cli import main

CHECK = '''
from atif_evals.runtime import Verdict

def check(t):
    done = any(c.function_name == "mark_task_complete" for s in t.steps for c in s.tool_calls or [])
    return Verdict(failed=done, explanation="said done" if done else "did not say done")
'''


def _write_traj(d: Path, name: str, agent: str, task: str, reward: float, done: bool):
    steps = [
        {"step_id": 1, "source": "user", "message": f"Do {task}."},
        {
            "step_id": 2,
            "source": "agent",
            "message": "ok",
            **({"tool_calls": [{"tool_call_id": "c", "function_name": "mark_task_complete", "arguments": {}}]} if done else {}),
        },
    ]
    (d / f"{name}.json").write_text(json.dumps({
        "schema_version": "ATIF-v1.5",
        "trajectory_id": name,
        "agent": {"name": agent, "version": "1"},
        "steps": steps,
        "extra": {"task_id": task, "harbor": {"agent": agent, "reward": reward, "exception": None}},
    }))


def test_compare_within_single_log_and_two_logs(tmp_path: Path, capsys):
    atif_dir, ev = tmp_path / "atif", tmp_path / "ev"
    atif_dir.mkdir()
    (ev / "checks").mkdir(parents=True)
    (ev / "prompts").mkdir()
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "said-done", "description": "Declares done."}]}))
    (ev / "checks" / "said-done.py").write_text(CHECK)

    # 8 shared tasks: agent A fails all 8, agent B passes all 8 (verifier-failed delta = -1.0)
    for i in range(8):
        _write_traj(atif_dir, f"a_{i}", "agent-a", f"t{i}", 0.0, True)
        _write_traj(atif_dir, f"b_{i}", "agent-b", f"t{i}", 1.0, True)
    # 1 unmatched task only for agent A
    _write_traj(atif_dir, "a_extra", "agent-a", "t_only_a", 0.0, False)

    [log] = inspect_eval(
        runtime.make_task(ev, trajectories=str(atif_dir)),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error

    doc = compare.compare_logs(Path(log.location), group_a="agent-a", group_b="agent-b")
    vf = next(r for r in doc["modes"] if r["mode"] == "verifier-failed")
    assert vf["shared_tasks"] == 8
    assert vf["only_a_tasks"] == 1 and vf["only_b_tasks"] == 0
    assert vf["delta"] == -1.0
    assert vf["p_adjusted"] < 0.02

    # CLI single-log comparison
    assert main(["compare", log.location, "--a", "agent-a", "--b", "agent-b"]) == 0
    text = capsys.readouterr().out
    assert "agent-a" in text and "agent-b" in text and "verifier-failed" in text

    # CLI JSON + error when --a == --b
    assert main(["compare", log.location, "--a", "agent-a", "--b", "agent-b", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["a"] == "agent-a" and parsed["b"] == "agent-b"
    assert main(["compare", log.location, "--a", "agent-a", "--b", "agent-a"]) == 1
    capsys.readouterr()

    # Two-log comparison (comparing log against itself -> delta 0, p=1)
    doc2 = compare.compare_logs(Path(log.location), Path(log.location), group_a="agent-a", group_b="agent-a")
    vf2 = next(r for r in doc2["modes"] if r["mode"] == "verifier-failed")
    assert vf2["delta"] == 0.0 and vf2["p_value"] == 1.0
