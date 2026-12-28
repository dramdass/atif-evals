"""Commands report bad input in one line, and never report success for work they didn't do."""
import json
import os

import pytest

from atif_evals import atif
from atif_evals.cli import main
from atif_evals.convert import convert
from conftest import write_traj


def _chat(path, *rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def _user(text, **extra):
    return {"messages": [{"role": "user", "content": text}], **extra}


def test_audit_reads_a_harbor_job_directory(tmp_path, capsys):
    trial = tmp_path / "job" / "t1__a"
    (trial / "agent").mkdir(parents=True)
    write_traj(trial / "agent", "trajectory")
    (trial / "result.json").write_text(json.dumps(
        {"task_name": "t1", "trial_name": "t1__a", "verifier_result": {"rewards": {"reward": 1}}}))
    for name in ("config.json", "result.json", "lock.json"):
        (tmp_path / "job" / name).write_text("{}")
    assert main(["audit", str(tmp_path / "job"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["coverage"]["loaded"] == 1 and doc["coverage"]["with_reward"] == 1


def test_convert_fails_when_the_source_holds_no_trajectories(tmp_path, capsys):
    src = tmp_path / "history.jsonl"
    src.write_text('{"unrelated": 1}\n')
    assert main(["convert", str(src), "--from", "claude-history", "--out", str(tmp_path / "atif")]) == 1
    assert "nothing written" in capsys.readouterr().err


@pytest.mark.parametrize("fmt,body", [("openai-chat", '{"x": 1}'), ("openai-chat", "[1]"), ("openai-chat", "{"),
                                      ("otel", '{"resourceSpans": [{"scopeSpans": [{"spans": [{}]}]}]}')])
def test_convert_reports_malformed_input_without_a_traceback(tmp_path, capsys, fmt, body):
    src = tmp_path / "in.jsonl"
    src.write_text(body)
    assert main(["convert", str(src), "--from", fmt, "--out", str(tmp_path / "atif")]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1
    assert main(["convert", str(tmp_path / "missing"), "--from", fmt, "--out", str(tmp_path / "atif")]) == 1


def test_convert_errors_do_not_quote_the_transcript(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": {"k": "PRIVATE-TEXT"}, **_user("hi")}))
    assert main(["convert", str(src), "--from", "openai-chat", "--out", str(tmp_path / "atif")]) == 1
    assert "PRIVATE-TEXT" not in capsys.readouterr().err


def test_convert_never_leaves_a_file_that_load_dir_refuses(tmp_path, monkeypatch):
    out = tmp_path / "atif"
    convert(_chat(tmp_path / "ok.jsonl", _user("hi", id="ok")), "openai-chat", out)
    monkeypatch.setattr(atif, "MAX_BYTES", 2000)
    with pytest.raises(ValueError, match="the limit is 2000"):
        convert(_chat(tmp_path / "big.jsonl", _user("x" * 5000, id="big")), "openai-chat", out)
    assert set(atif.load_dir(out)) == {"ok"}


def test_a_killed_conversion_does_not_block_the_directory(tmp_path, monkeypatch):
    out = tmp_path / "atif"
    convert(_chat(tmp_path / "ok.jsonl", _user("hi", id="ok")), "openai-chat", out)

    def killed(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", killed)
    monkeypatch.setattr(os, "unlink", lambda *a, **k: None)  # SIGKILL runs no cleanup
    with pytest.raises(KeyboardInterrupt):
        convert(_chat(tmp_path / "b.jsonl", _user("hi", id="b")), "openai-chat", out)
    assert len(os.listdir(out)) == 2
    assert set(atif.load_dir(out)) == {"ok"}


def test_ids_that_differ_only_by_case_never_overwrite_each_other(tmp_path):
    out = tmp_path / "atif"
    src = _chat(tmp_path / "c.jsonl", _user("one", id="Run"), _user("two", id="run"))
    try:
        convert(src, "openai-chat", out)
    except ValueError as exc:  # case-insensitive filesystem
        assert "same file" in str(exc)
        assert [t.steps[0].message for _, t in atif.load_dir(out).values()] == ["one"]
    else:
        assert set(atif.load_dir(out)) == {"Run", "run"}
    convert(_chat(tmp_path / "again.jsonl", _user("three", id="Run")), "openai-chat", out)  # a rerun still replaces


def test_commands_reject_a_missing_directory(tmp_path, capsys):
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "annotations.json").write_text('{"schema_version": 1, "annotations": []}')
    (labels / "patterns.json").write_text('{"schema_version": 1, "patterns": []}')
    typo = str(tmp_path / "atfi")
    for argv in (["check", typo, "--labels", str(labels)],
                 ["build", typo, "--labels", str(labels), "--out", str(tmp_path / "ev")],
                 ["review", typo, "--data", str(tmp_path / "data")],
                 ["classify-review", typo], ["classify-score", typo]):
        assert main(argv) == 1, argv
        assert capsys.readouterr().err.strip(), argv
    assert not (tmp_path / "ev").exists()
