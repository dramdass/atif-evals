import json
from pathlib import Path

import pytest

from atif_evals import atif
from atif_evals.convert import convert, iter_trajectories


def test_history_projection_keeps_session_and_user_text(tmp_path):
    f = tmp_path / "history.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [
        {"sessionId": "one", "display": "test the baseline", "timestamp": 1798000000000,
         "pastedContents": {"secret": "not exported"}},
        {"sessionId": "two", "display": "compare against another model"},
        {"sessionId": "one", "display": "use a fixed seed"}]))
    rows = list(iter_trajectories(f, "claude-history"))
    assert len(rows) == 2
    assert rows[0].trajectory_id == "one"
    assert all(s.source == "user" for s in rows[0].steps)
    assert rows[0].extra["capture_kind"] == "human-input-history"
    assert "not exported" not in rows[0].model_dump_json()
    out = convert(f, "claude-history", tmp_path / "atif")
    assert len(out) == 2 and atif.load(out[0]).extra["partial_capture"] is True


def test_antigravity_explicit_user_and_model_only(tmp_path):
    f = tmp_path / "session" / ".system_generated" / "logs" / "transcript.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("\n".join(json.dumps(x) for x in [
        {"source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "benchmark"},
        {"source": "SYSTEM", "type": "GENERIC", "content": "not a human input"},
        {"source": "MODEL", "content": "running"}]))
    [t] = list(iter_trajectories(f, "antigravity-transcript"))
    assert t.trajectory_id == "session"
    assert [s.source for s in t.steps] == ["user", "agent"]
    assert t.extra["partial_capture"] is True


def test_antigravity_empty_parent_name_falls_back_to_stem(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rel = Path("a/b/transcript.jsonl")
    rel.parent.mkdir(parents=True)
    rel.write_text(json.dumps({"source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi"}) + "\n")
    assert rel.parents[2].name == ""
    [t] = list(iter_trajectories(rel, "antigravity-transcript"))
    assert t.trajectory_id == "transcript"


def test_gemini_legacy_and_jsonl(tmp_path):
    messages = [{"id":"1","type":"user","content":"run a benchmark"},
                {"id":"2","type":"gemini","content":"working","model":"gemini-test"}]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"sessionId":"session-a","messages":messages}))
    stream = tmp_path / "stream.jsonl"
    stream.write_text("\n".join(json.dumps(x) for x in [{"$set":{"sessionId":"session-a"}},*messages]))
    a, = list(iter_trajectories(legacy, "gemini-session"))
    b, = list(iter_trajectories(stream, "gemini-session"))
    assert atif.traj_id(a, legacy) == atif.traj_id(b, stream) == "session-a"
    assert [s.message for s in a.steps] == [s.message for s in b.steps]


def test_conversion_cannot_escape_output_directory(tmp_path):
    f = tmp_path / "history.jsonl"
    f.write_text(json.dumps({"sessionId":"../outside","display":"synthetic"}))
    with pytest.raises(ValueError, match="trajectory ID"):
        convert(f, "claude-history", tmp_path / "safe")
    assert not (tmp_path / "outside.json").exists()

def test_partial_capture_is_not_an_outcome_dataset(tmp_path):
    from atif_evals.build import build
    from atif_evals.harbor_tasks import task_ids
    f = tmp_path / "history.jsonl"
    f.write_text(json.dumps({"sessionId": "one", "display": "synthetic"}))
    out = tmp_path / "atif"
    convert(f, "claude-history", out)
    with pytest.raises(atif.AtifError, match="partial capture"):
        build(out, tmp_path / "labels", tmp_path / "eval")
    with pytest.raises(atif.AtifError, match="partial capture"):
        task_ids(out)
