"""JSON that harnesses and agents really produce: half emoji, Unicode line breaks, deep nesting."""
import json

import pytest

from atif_evals import atif, runtime
from atif_evals.build import build
from atif_evals.convert import convert
from conftest import FIX, write_traj
from test_labels import mode, setup_data

BREAKS = "a\u2028b\u2029c\u0085d"


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("raw,want", [
    (r'"cut \ud83d"', "cut \ufffd"),
    (r'"cut \uDE00 low"', "cut \ufffd low"),
    (r'"\ud83d\ude00"', "\U0001f600"),
    (r'"\ud83d\ud83d\ude00"', "\ufffd\U0001f600"),
    (r'"path \\ud83d"', r"path \ud83d"),
    (r'"\\\ud83d"', "\\\ufffd"),
])
def test_lone_surrogates_become_replacement_characters(raw, want):
    got = atif.loads_strict_json(raw)
    assert got == want
    got.encode("utf-8")


def test_trajectory_with_half_an_emoji_can_be_hashed_and_keeps_offsets(tmp_path):
    p = write_traj(tmp_path, "r1")
    doc = json.loads(p.read_text())
    doc["steps"][0]["message"] = "ab\ud83dcd"
    p.write_text(json.dumps(doc))
    t = atif.load(p)
    assert atif.field_text(t.steps[0], "message") == "ab\ufffdcd"
    assert atif.trajectory_digest(t) and atif.task_id(t, p)


def test_claude_session_with_half_an_emoji_converts(tmp_path):
    lines = (FIX / "claude" / "session.jsonl").read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if json.loads(l).get("type") == "user")
    row = json.loads(lines[first])
    row["message"]["content"] = "cut \ud83d"
    lines[first] = json.dumps(row)
    src = tmp_path / "session.jsonl"
    src.write_text("\n".join(lines))
    [out] = convert(src, "claude-session", tmp_path / "atif")
    assert "cut \ufffd" in [s.message for s in atif.load(out).steps]


def test_deep_nesting_is_an_input_error(tmp_path):
    (tmp_path / "deep.json").write_text("[" * 200_000 + "]" * 200_000)
    with pytest.raises(atif.AtifError, match="nested too deeply"):
        atif.load_dir(tmp_path)


def test_unicode_line_breaks_do_not_split_jsonl_records(tmp_path):
    chat = _jsonl(tmp_path / "chat.jsonl", [{"id": "c", "messages": [{"role": "user", "content": BREAKS}]}])
    history = _jsonl(tmp_path / "history.jsonl", [{"sessionId": "h", "display": m} for m in ("one", BREAKS)])
    antigravity = _jsonl(tmp_path / "ag.jsonl", [{"source": "MODEL", "content": m} for m in ("one", BREAKS)])
    stamp = "2026-01-01T00:00:00Z"
    gemini = _jsonl(tmp_path / "gemini.jsonl", [
        {"sessionId": "g", "startTime": stamp},
        {"id": "1", "type": "user", "content": "one", "timestamp": stamp},
        {"id": "2", "type": "user", "content": BREAKS, "timestamp": stamp},
    ])
    for src, fmt in ((chat, "openai-chat"), (history, "claude-history"),
                     (antigravity, "antigravity-transcript"), (gemini, "gemini-session")):
        [out] = convert(src, fmt, tmp_path / fmt)
        assert BREAKS in [s.message for s in atif.load(out).steps], fmt


def test_built_dataset_reads_back_unicode_line_breaks(tmp_path):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], ["r1"])])
    doc = json.loads((adir / "r1.json").read_text())
    next(s for s in doc["steps"] if s["source"] == "user")["message"] = BREAKS
    doc["extra"] = {"task_id": "t1"}
    (adir / "r1.json").write_text(json.dumps(doc))
    build(adir, ddir, tmp_path / "ev")
    assert BREAKS in [s.input for s in runtime.make_task(tmp_path / "ev", split="all").dataset]
