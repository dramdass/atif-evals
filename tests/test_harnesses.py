import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import FIX

HOOK = Path(__file__).parent.parent / "harnesses" / "claude-code" / "atif-capture.sh"


def run_hook(cwd: Path):
    payload = {"session_id": "s", "hook_event_name": "SessionEnd", "reason": "exit",
               "transcript_path": str(FIX / "claude" / "session.jsonl"), "cwd": str(cwd)}
    env = {**os.environ, "ATIF_EVALS_CMD": f"{sys.executable} -m atif_evals"}
    return subprocess.run(["bash", str(HOOK)], input=json.dumps(payload), text=True,
                          capture_output=True, env=env, timeout=120)


def test_claude_hook_converts(tmp_path):
    (tmp_path / "atif").mkdir()
    r = run_hook(tmp_path)
    assert r.returncode == 0, r.stderr
    assert len(list((tmp_path / "atif").glob("*.json"))) == 1


def test_claude_hook_noop_without_atif_dir(tmp_path):
    r = run_hook(tmp_path)
    assert r.returncode == 0
    assert not (tmp_path / "atif").exists()


def test_claude_hook_handles_spaces_in_paths(tmp_path):
    import shutil
    src_dir = tmp_path / "my logs"
    src_dir.mkdir()
    transcript = src_dir / "my session.jsonl"
    shutil.copy(FIX / "claude" / "session.jsonl", transcript)
    proj = tmp_path / "my project dir"
    (proj / "atif").mkdir(parents=True)
    payload = {"session_id": "s", "hook_event_name": "SessionEnd", "reason": "exit",
               "transcript_path": str(transcript), "cwd": str(proj)}
    env = {**os.environ, "ATIF_EVALS_CMD": f"{sys.executable} -m atif_evals"}
    r = subprocess.run(["bash", str(HOOK)], input=json.dumps(payload), text=True,
                       capture_output=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert len(list((proj / "atif").glob("*.json"))) == 1
