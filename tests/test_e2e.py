import json

from inspect_ai import eval as inspect_eval

from atif_evals import runtime
from atif_evals.cli import main
from conftest import FIX

CHECK = '''
from atif_evals.runtime import Verdict

def check(t):
    calls = [c.arguments.get("command", "") for s in t.steps for c in s.tool_calls or []]
    bad = any(c.startswith("ls") for c in calls)
    return Verdict(failed=bad, explanation="lists files to find a known path" if bad else "ok")
'''


def test_e2e(tmp_path, capsys):
    atif_dir, data, evals = tmp_path / "atif", tmp_path / "error_discovery_data", tmp_path / "evals"
    assert main(["convert", str(FIX / "claude" / "stream.jsonl"), "--from", "claude-stream",
                 "--prompt", "Tune recipe.yaml for throughput.", "--out", str(atif_dir)]) == 0
    [traj] = list(atif_dir.glob("*.json"))
    tid = traj.stem
    data.mkdir()
    (data / "annotations.json").write_text(json.dumps({"schema_version": 1, "annotations": [
        {"id": "a1", "trajectory_id": tid, "step_id": 2, "field": "tool_calls[0].arguments",
         "start": 0, "end": 0, "quote": "ls *.yaml", "note": "should know where the recipe is"}]}))
    (data / "patterns.json").write_text(json.dumps({"schema_version": 1, "patterns": [
        {"name": "searches-for-known-files", "description": "Lists or greps for a path the task gives.",
         "annotation_ids": ["a1"], "checked": [tid]}]}))
    assert main(["check", str(atif_dir), "--labels", str(data)]) == 0
    from atif_evals import atif, splits
    task = atif.task_id(atif.load(traj), traj)
    seed = next(f"s{i}" for i in range(1000) if splits.assign([task], f"s{i}")[task] == "test")
    assert main(["build", str(atif_dir), "--labels", str(data), "--out", str(evals), "--seed", seed]) == 0
    (evals / "checks" / "searches-for-known-files.py").write_text(CHECK)
    [log] = inspect_eval(runtime.make_task(evals, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success"
    assert main(["calibrate", log.location, "--split", "test", "--eval-dir", str(evals)]) == 0
    assert (evals / "calibration.json").exists()
    env = tmp_path / "env"
    env.mkdir()
    (env / "Dockerfile").write_text("FROM python:3.12-slim\n")
    assert main(["harbor", str(atif_dir), "--eval-dir", str(evals), "--env", str(env), "--out", str(tmp_path / "tasks")]) == 0
    assert len(list((tmp_path / "tasks").glob("*/task.toml"))) == 1
