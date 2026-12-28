import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_claude_hook_rejects_symlinks_and_disables_globbing(tmp_path):
    # 1. Symlink $cwd/atif is ignored (nothing written to target)
    target_dir = tmp_path / "target_dir"
    target_dir.mkdir()
    proj1 = tmp_path / "proj1"
    proj1.mkdir()
    (proj1 / "atif").symlink_to(target_dir, target_is_directory=True)
    r = run_hook(proj1)
    assert r.returncode == 0
    assert list(target_dir.iterdir()) == []

    # 2. Symlink $cwd/atif/.capture.log is ignored (nothing written to target or atif/)
    target_log = tmp_path / "victim.log"
    target_log.write_text("clean")
    proj2 = tmp_path / "proj2"
    (proj2 / "atif").mkdir(parents=True)
    (proj2 / "atif" / ".capture.log").symlink_to(target_log)
    r = run_hook(proj2)
    assert r.returncode == 0
    assert target_log.read_text() == "clean"
    assert list((proj2 / "atif").glob("*.json")) == []

    # 3. Glob characters in ATIF_EVALS_CMD are NOT expanded (set -f + array)
    proj3 = tmp_path / "proj3"
    (proj3 / "atif").mkdir(parents=True)
    (proj3 / "globmatch.txt").write_text("nope")
    args_file = tmp_path / "args.json"
    probe = tmp_path / "probe.py"
    probe.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    probe.chmod(0o700)
    payload = {"session_id": "s", "hook_event_name": "SessionEnd", "reason": "exit",
               "transcript_path": str(FIX / "claude" / "session.jsonl"), "cwd": str(proj3)}
    env = {**os.environ, "ATIF_EVALS_CMD": f"{probe} *.txt"}
    r = subprocess.run(["bash", str(HOOK)], input=json.dumps(payload), text=True,
                       capture_output=True, env=env, cwd=proj3, timeout=30)
    assert r.returncode == 0
    assert json.loads(args_file.read_text())[0] == "*.txt"


def test_claude_hook_keeps_captures_private_and_out_of_git(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    out = tmp_path / "atif"
    out.mkdir()
    assert run_hook(tmp_path).returncode == 0
    status = subprocess.run(["git", "-C", str(tmp_path), "status", "--porcelain", "-uall"],
                            capture_output=True, text=True, check=True)
    assert status.stdout == ""
    assert stat.S_IMODE((out / ".capture.log").stat().st_mode) == 0o600
    (out / ".gitignore").write_text("mine\n")
    run_hook(tmp_path)
    assert (out / ".gitignore").read_text() == "mine\n"


def _node_runs_typescript():
    node = shutil.which("node")
    if not node:
        return False
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout
    return int(re.match(r"v(\d+)", version).group(1)) >= 24


@pytest.mark.skipif(not _node_runs_typescript(), reason="needs node 24 or later")
def test_pi_extension_ignores_captures_and_survives_a_missing_command(tmp_path):
    (tmp_path / "atif").mkdir()
    ext = shutil.copy(HOOK.parents[1] / "pi" / "atif-capture.ts", tmp_path / "ext.ts")
    script = tmp_path / "run.mjs"
    script.write_text(
        f"import ext from {json.dumps(str(ext))};\nlet fn;ext({{on:(_,f)=>fn=f}});\n"
        f"await fn({{}},{{cwd:{json.dumps(str(tmp_path))},sessionManager:{{getSessionFile:()=>'s.jsonl'}}}});\n")
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=30,
                       env={"PATH": str(Path(shutil.which("node")).parent), "ATIF_EVALS_CMD": "no-such-command-here"})
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "atif" / ".gitignore").read_text() == "*\n"
