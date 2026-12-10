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
