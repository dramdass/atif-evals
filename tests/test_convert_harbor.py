import pytest

from atif_evals import atif
from atif_evals.cli import main
from atif_evals.convert import convert
from conftest import FIX

CASES = [
    ("claude-session", FIX / "claude" / "session.jsonl", 2),
    ("claude-stream", FIX / "claude" / "stream.jsonl", 2),
    ("pi-session", FIX / "pi" / "session.jsonl", 1),
    ("codex-session", FIX / "codex" / "rollout.jsonl", 1),
]


def calls_and_results(t):
    calls = sum(len(s.tool_calls or []) for s in t.steps)
    results = sum(len(s.observation.results) for s in t.steps if s.observation)
    return calls, results


@pytest.mark.parametrize("fmt,src,n", CASES)
def test_converts_and_keeps_tool_calls(fmt, src, n, tmp_path):
    [out] = convert(src, fmt, tmp_path)
    t = atif.load(out)
    assert calls_and_results(t) == (n, n)
    assert out.name == f"{atif.traj_id(t, out)}.json"


def test_prompt_inserts_user_step(tmp_path):
    [out] = convert(FIX / "claude" / "stream.jsonl", "claude-stream", tmp_path, prompt="Tune it.")
    t = atif.load(out)
    assert t.steps[0].source == "user" and t.steps[0].message == "Tune it."
    assert [s.step_id for s in t.steps] == list(range(1, len(t.steps) + 1))


def test_task_id_flag(tmp_path):
    [out] = convert(FIX / "pi" / "session.jsonl", "pi-session", tmp_path, task_id="tune-recipe")
    assert atif.task_id(atif.load(out), out) == "tune-recipe"


def test_unknown_format_exits_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["convert", str(FIX / "pi" / "session.jsonl"), "--from", "nope", "--out", str(tmp_path)])
    assert e.value.code == 2


def test_convert_cli(tmp_path):
    assert main(["convert", str(FIX / "pi" / "session.jsonl"), "--from", "pi-session", "--out", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_convert_hardening_non_dict_jsonl_symlinks_and_atomic_0600(tmp_path):
    import os
    import stat
    from atif_evals.convert import harbor_agents

    # Non-dict JSONL lines in Claude session don't crash _session_id
    src = tmp_path / "mixed.jsonl"
    src.write_text("[1, 2, 3]\n\"str\"\nnull\n" + (FIX / "claude" / "session.jsonl").read_text())
    assert harbor_agents._session_id(src) == "11111111-2222-3333-4444-555555555555"

    out_dir = tmp_path / "out"
    [out] = convert(FIX / "claude" / "session.jsonl", "claude-session", out_dir)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600

    # Symlink input rejected via read_regular_bytes
    sym_in = tmp_path / "sym.jsonl"
    sym_in.symlink_to(FIX / "claude" / "session.jsonl")
    with pytest.raises(atif.AtifError):
        convert(sym_in, "claude-session", out_dir)

    # FIFO input rejected without blocking
    fifo_in = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo_in)
    with pytest.raises(atif.AtifError):
        convert(fifo_in, "pi-session", out_dir)

    # Symlink out_dir rejected
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(out_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        convert(FIX / "pi" / "session.jsonl", "pi-session", sym_out)

    # Symlink target file inside out_dir rejected
    target = tmp_path / "victim.json"
    target.write_text("keep")
    (out_dir / out.name).unlink()
    (out_dir / out.name).symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        convert(FIX / "claude" / "session.jsonl", "claude-session", out_dir)
    assert target.read_text() == "keep"


def test_harbor_agents_session_size_limit(tmp_path, monkeypatch):
    from atif_evals.convert import harbor_agents

    assert harbor_agents.MAX_SESSION_BYTES >= 200 * 1024 * 1024
    assert harbor_agents.MAX_SESSION_BYTES > atif.MAX_BYTES

    src = FIX / "claude" / "session.jsonl"
    monkeypatch.setattr(harbor_agents, "MAX_SESSION_BYTES", src.stat().st_size - 1)
    with pytest.raises(atif.AtifError, match="exceeds"):
        harbor_agents.claude(src)
