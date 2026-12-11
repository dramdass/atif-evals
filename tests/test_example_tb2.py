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
