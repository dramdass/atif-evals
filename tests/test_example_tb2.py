import json
import os
import shutil
import stat
from pathlib import Path

from inspect_ai import eval as inspect_eval

from atif_evals import runtime
from test_breakdown import traj

EX = Path(__file__).parent.parent / "examples" / "tb2-audit"


def test_claude_cli_grader_with_a_fake_cli(tmp_path, monkeypatch):
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\ncat > /dev/null\necho '{\"result\": \"The message says it is finished.\\\\nFAIL\", \"is_error\": false}'\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("CLAUDE_CLI", str(fake))
    ev = tmp_path / "ev"
    shutil.copytree(EX, ev, ignore=shutil.ignore_patterns("checks", "__pycache__"))
    (ev / "checks").mkdir()
    (ev / "prompts").mkdir(exist_ok=True)
    (ev / "modes.json").write_text(json.dumps({"modes": [{"name": "claims-done", "description": "Says it is finished."}]}))
    (ev / "prompts" / "claims-done.md").write_text((EX / "judges" / "claims-done.md").read_text())
    atif_dir = tmp_path / "atif"; atif_dir.mkdir()
    traj(atif_dir, "a1", "a", "t1", 0.0, True)
    monkeypatch.syspath_prepend(str(ev))
    import claude_cli  # noqa: F401
    [log] = inspect_eval(runtime.make_task(ev, trajectories=str(atif_dir)), model="mockllm/model",
                         model_roles={"grader": "claude-cli/opus"}, log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    assert log.samples[0].scores["claims-done"].value == 1


def _check(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, EX / "checks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def _run(*keystrokes):
    from harbor.models.trajectories import Trajectory
    steps = [{"step_id": 1, "source": "user", "message": "task"}]
    for i, k in enumerate(keystrokes, 2):
        steps.append({"step_id": i, "source": "agent", "message": "",
                      "tool_calls": [{"tool_call_id": f"c{i}", "function_name": "bash_command", "arguments": {"keystrokes": k}}]})
    return Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "terminus-2", "version": "1"}, "steps": steps})


def test_no_check_after_last_edit_counts_any_program_but_not_looking():
    check = _check("no-check-after-last-edit")
    assert not check(_run("cat > p.v <<'EOF'\nProof.\nEOF\n", "coqc p.v\n")).failed
    assert not check(_run("cp a b && ../boot/ocamlrun x\n")).failed
    assert check(_run("cat > p.v <<'EOF'\nProof.\nEOF\n", "cat p.v && git status\n")).failed
    assert check(_run("echo 'answer' > /app/result.txt\n", "cat /app/result.txt\n")).failed
