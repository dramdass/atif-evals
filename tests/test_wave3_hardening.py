"""Wave 3 security, integrity, and CI hardening regression tests."""
from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessageUser, GenerateConfig

from atif_evals import (
    atif,
    breakdown,
    calibrate,
    harbor_tasks,
    labels,
    quick,
    report,
    runtime,
    toolcalls,
)
from atif_evals.build import build
from atif_evals.classification import ReviewBundle, make_review_server
from atif_evals.cli import main
from atif_evals.convert import convert, harbor_job, inspect_log, interaction, openai_chat, otel
from atif_evals.review import server as review_server
from conftest import FIX, write_traj
from test_claude_cli import executable as make_exec, provider as claude_provider
from test_classification_review import make_bundle
from test_harbor import built as harbor_built
from test_harbor_job import TRAJ, trial as make_trial
from test_labels import mode, note, setup_data
from test_quick_label import FINAL, _Sample
from test_review_server import get, post
from test_runtime import CHECK


# ---------------------------------------------------------------------------
# 1. [P0] Intermediate-symlink escape in harbor_job.py & atif.read_regular_bytes
# ---------------------------------------------------------------------------

def test_read_regular_bytes_dir_fd_rejects_escape_and_symlinks(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "ok.json").write_text("hello")
    (sub / "sym.json").symlink_to(outside)

    fd = atif.open_dir_nofollow(sub)
    try:
        assert atif.read_regular_bytes(Path("ok.json"), dir_fd=fd) == b"hello"
        for bad in (Path("../outside.json"), outside, Path("a/b.json"), Path("sym.json")):
            with pytest.raises(atif.AtifError):
                atif.read_regular_bytes(bad, dir_fd=fd)
    finally:
        os.close(fd)


def test_harbor_job_blocks_intermediate_symlink_agent_verifier_and_trial(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "trajectory.json").write_text(json.dumps({**TRAJ, "session_id": "leaked"}))
    (outside / "reward.txt").write_text("1.0\n")

    job = tmp_path / "job"
    # Trial with symlinked agent -> outside
    t_agent = job / "sym-agent__A"
    (t_agent / "verifier").mkdir(parents=True)
    (t_agent / "result.json").write_text(json.dumps({
        "task_name": "t", "trial_name": "sym-agent__A",
        "verifier_result": {"rewards": {"reward": 1.0}},
    }))
    (t_agent / "agent").symlink_to(outside, target_is_directory=True)

    # Trial with real agent/trajectory.json + symlinked verifier -> outside
    t_ver = job / "sym-verifier__B"
    (t_ver / "agent").mkdir(parents=True)
    (t_ver / "agent" / "trajectory.json").write_text(json.dumps({**TRAJ, "session_id": "sym-verifier__B"}))
    (t_ver / "result.json").write_text(json.dumps({
        "task_name": "t", "trial_name": "sym-verifier__B",
        "verifier_result": {"rewards": {}},
    }))
    (t_ver / "verifier").symlink_to(outside, target_is_directory=True)

    # Symlinked trial directory -> outside real trial
    ext_trial = make_trial(tmp_path / "ext_job", "ext__C", 1.0)
    (job / "sym-trial__C").symlink_to(ext_trial, target_is_directory=True)

    rows = harbor_job.convert(job)
    assert [t.trajectory_id for t in rows] == ["sym-verifier__B"]
    # Verifier symlink must NOT leak outside/reward.txt
    assert rows[0].extra["harbor"]["reward"] is None

    # Symlinked root src rejected
    sym_src = tmp_path / "sym_job"
    sym_src.symlink_to(job, target_is_directory=True)
    with pytest.raises(atif.AtifError):
        harbor_job.convert(sym_src)

    # Direct single trial directory still converts cleanly
    single_rows = harbor_job.convert(ext_trial)
    assert [t.trajectory_id for t in single_rows] == ["ext__C"]
    assert single_rows[0].extra["harbor"]["reward"] == 1.0


# ---------------------------------------------------------------------------
# 2. [P1] read_local_eval_log ZIP-bomb / fsspec / symlink & unhardened reads
# ---------------------------------------------------------------------------

def test_read_local_eval_log_rejects_bombs_encrypted_symlinks_fifo_and_urls(tmp_path):
    # Real .eval log works
    adir, out, _ = harbor_built(tmp_path)
    [log] = inspect_eval(runtime.make_task(out, trajectories=str(adir / "r1.json")), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    loaded = atif.read_local_eval_log(log.location)
    assert len(loaded.samples) == 1

    # Symlink rejected
    sym = tmp_path / "sym.eval"
    sym.symlink_to(log.location)
    with pytest.raises(atif.AtifError):
        atif.read_local_eval_log(sym)

    # FIFO rejected without blocking
    fifo = tmp_path / "pipe.eval"
    os.mkfifo(fifo)
    with pytest.raises(atif.AtifError):
        atif.read_local_eval_log(fifo)

    # Remote URI rejected (no fsspec)
    with pytest.raises(atif.AtifError):
        atif.read_local_eval_log("https://example.invalid/log.eval")

    # Entry count ceiling enforced
    many = tmp_path / "many.eval"
    with zipfile.ZipFile(many, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(12):
            zf.writestr(f"e{i}.json", "{}")
    with pytest.raises(atif.AtifError, match="entries"):
        atif.read_local_eval_log(many, max_entries=10)

    # ZIP bomb uncompressed ceiling enforced
    bomb = tmp_path / "bomb.eval"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", "A" * (2 * 1024 * 1024))
    assert bomb.stat().st_size < 100_000
    with pytest.raises(atif.AtifError, match="uncompressed"):
        atif.read_local_eval_log(bomb, max_uncompressed_bytes=100_000)

    # Encrypted ZIP entry rejected
    enc = tmp_path / "enc.eval"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("header.json", "{}")
    raw_zip = bytearray(buf.getvalue())
    # Set bit 0 (encrypted) in local file header and central directory general purpose flags
    raw_zip[6] |= 0x01
    cd_idx = raw_zip.find(b"PK\x01\x02")
    assert cd_idx > 0
    raw_zip[cd_idx + 8] |= 0x01
    enc.write_bytes(bytes(raw_zip))
    with pytest.raises(atif.AtifError, match="encrypted"):
        atif.read_local_eval_log(enc)

    # JSON eval log with NaN rejected
    nan_json = tmp_path / "nan.json"
    nan_json.write_text('{"version": 2, "status": "success", "stats": {"x": NaN}}')
    with pytest.raises(atif.AtifError):
        atif.read_local_eval_log(nan_json)


def test_converters_and_cli_reject_symlinks_fifo_and_nonfinite_json(tmp_path):
    assert interaction.MAX_SESSION_BYTES == 200 * 1024 * 1024
    assert openai_chat.MAX_SESSION_BYTES == 200 * 1024 * 1024
    assert otel.MAX_SESSION_BYTES == 200 * 1024 * 1024

    # Symlink and FIFO rejected across all remaining converters
    real_openai = FIX / "openai" / "chats.jsonl"
    real_otel = FIX / "otel" / "spans.json"
    real_hist = tmp_path / "hist.jsonl"
    real_hist.write_text(json.dumps({"sessionId": "s1", "display": "hi"}) + "\n")
    real_ag = tmp_path / "ag.jsonl"
    real_ag.write_text(json.dumps({"source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi"}) + "\n")
    real_gem = tmp_path / "gem.json"
    real_gem.write_text(json.dumps({"sessionId": "g1", "messages": [{"id": "1", "type": "user", "content": "hi"}]}))

    for idx, (fn, src) in enumerate([
        (openai_chat.convert, real_openai),
        (otel.convert, real_otel),
        (interaction.claude_history, real_hist),
        (interaction.antigravity, real_ag),
        (interaction.gemini, real_gem),
    ]):
        sym = tmp_path / f"sym_{idx}_{fn.__name__}.json"
        sym.symlink_to(src)
        with pytest.raises(atif.AtifError):
            fn(sym)
        fifo = tmp_path / f"fifo_{idx}_{fn.__name__}.json"
        os.mkfifo(fifo)
        with pytest.raises(atif.AtifError):
            fn(fifo)

    # Nonfinite NaN rejected by converters
    nan_openai = tmp_path / "nan_openai.jsonl"
    nan_openai.write_text('{"id": "c1", "score": NaN, "messages": [{"role": "user", "content": "hi"}]}\n')
    with pytest.raises(ValueError):
        openai_chat.convert(nan_openai)

    nan_otel = tmp_path / "nan_otel.json"
    nan_otel.write_text('{"resourceSpans": [], "x": Infinity}')
    with pytest.raises(ValueError):
        otel.convert(nan_otel)

    nan_hist = tmp_path / "nan_hist.jsonl"
    nan_hist.write_text('{"sessionId": "s1", "display": "hi", "timestamp": NaN}\n')
    with pytest.raises(ValueError):
        interaction.claude_history(nan_hist)

    nan_gem = tmp_path / "nan_gem.json"
    nan_gem.write_text('{"sessionId": "g1", "x": NaN, "messages": []}')
    with pytest.raises(ValueError):
        interaction.gemini(nan_gem)

    # cli convert --prompt @symlink rejected
    real_prompt = tmp_path / "prompt.txt"
    real_prompt.write_text("hello")
    sym_prompt = tmp_path / "sym_prompt.txt"
    sym_prompt.symlink_to(real_prompt)
    assert main(["convert", str(FIX / "pi" / "session.jsonl"), "--from", "pi-session",
                 "--out", str(tmp_path / "out"), "--prompt", f"@{sym_prompt}"]) == 1
    assert not (tmp_path / "out").exists()


def test_labels_rejects_symlinks_fifo_invalid_utf8_and_nonfinite(tmp_path):
    _, ddir = setup_data(tmp_path, [], [])

    sym_dir = tmp_path / "sym_labels"
    sym_dir.symlink_to(ddir, target_is_directory=True)
    with pytest.raises(labels.LabelError):
        labels.load_labels(sym_dir)

    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema_version": 1, "annotations": []}))
    (ddir / "annotations.json").unlink()
    (ddir / "annotations.json").symlink_to(other)
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)

    (ddir / "annotations.json").unlink()
    (ddir / "annotations.json").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)

    (ddir / "annotations.json").write_text('{"schema_version": 1, "annotations": [], "x": NaN}')
    with pytest.raises(labels.LabelError):
        labels.load_labels(ddir)


def test_runtime_and_breakdown_reject_symlinks(tmp_path):
    adir, out, _ = harbor_built(tmp_path)
    # Symlinked modes.json rejected
    real_modes = tmp_path / "real_modes.json"
    real_modes.write_text((out / "modes.json").read_text())
    (out / "modes.json").unlink()
    (out / "modes.json").symlink_to(real_modes)
    with pytest.raises(atif.AtifError):
        runtime.make_task(out, split="all")
    (out / "modes.json").unlink()
    (out / "modes.json").write_text(real_modes.read_text())

    # Symlinked dataset.jsonl rejected
    real_ds = tmp_path / "real_ds.jsonl"
    real_ds.write_text((out / "dataset.jsonl").read_text())
    (out / "dataset.jsonl").unlink()
    (out / "dataset.jsonl").symlink_to(real_ds)
    with pytest.raises(atif.AtifError):
        runtime.make_task(out, split="all")
    (out / "dataset.jsonl").unlink()
    (out / "dataset.jsonl").write_text(real_ds.read_text())

    # Symlinked calibration.json rejected in breakdown
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    real_cal = tmp_path / "real_cal.json"
    real_cal.write_text(json.dumps({"grader_model": None, "modes": {}}))
    sym_cal = tmp_path / "sym_cal.json"
    sym_cal.symlink_to(real_cal)
    with pytest.raises(atif.AtifError):
        breakdown.breakdown(log.location, sym_cal)


# ---------------------------------------------------------------------------
# 3. [P1] quick.py containment, intermediate symlinks, mandatory digest & mode
# ---------------------------------------------------------------------------

def test_quick_enforces_containment_mandatory_digest_and_mode_name(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    adir, ddir = setup_data(proj, [], [mode("grep", [], [])])
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_traj = write_traj(outside_dir, "secret", trajectory_id="secret")
    outside_dig = atif.trajectory_digest(atif.load(outside_traj))

    # Mandatory trajectory_sha256: omitted digest must fail!
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", adir / "r1.json", 1, sha256=None)])
    with pytest.raises(atif.AtifError, match="digest missing"):
        quick.suggest("log.eval", ["grep"], ddir, n=2)

    # Arbitrary absolute path outside allowed root (data_dir.parent) must fail!
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("secret", outside_traj, 1, sha256=outside_dig)])
    with pytest.raises(atif.AtifError, match="escapes"):
        quick.suggest("log.eval", ["grep"], ddir, n=2)

    # Arbitrary absolute path outside eval_dir.parent must fail!
    eval_dir = proj / "sub" / "eval"
    eval_dir.mkdir(parents=True)
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", adir / "r1.json", 1)])
    with pytest.raises(atif.AtifError, match="escapes"):
        quick.suggest("log.eval", ["grep"], ddir, n=2, eval_dir=eval_dir)

    # Absolute path traversing an intermediate symlink inside allowed root must fail!
    sym_inside = proj / "sym_atif"
    sym_inside.symlink_to(adir, target_is_directory=True)
    r1_dig = atif.trajectory_digest(atif.load(adir / "r1.json"))
    monkeypatch.setattr("atif_evals.quick._samples", lambda log: [_Sample("r1", sym_inside / "r1.json", 1, sha256=r1_dig)])
    with pytest.raises(atif.AtifError, match="symlink"):
        quick.suggest("log.eval", ["grep"], ddir, n=2)

    # Unsafe mode name rejected
    with pytest.raises(ValueError, match="mode name"):
        quick.suggest("log.eval", ["../evil"], ddir, n=2)


# ---------------------------------------------------------------------------
# 4. [P1] harbor_tasks.py symlink dereference during copy
# ---------------------------------------------------------------------------

def test_harbor_tasks_rejects_symlinks_and_fifo_in_env_and_eval_dir(tmp_path):
    adir, out, env = harbor_built(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET")

    # Symlink file in env/
    (env / "leak.txt").symlink_to(secret)
    with pytest.raises(atif.AtifError, match="symlink"):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "h1")
    (env / "leak.txt").unlink()

    # FIFO in env/
    os.mkfifo(env / "pipe")
    with pytest.raises(atif.AtifError, match="non-regular"):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "h2")
    (env / "pipe").unlink()

    # Symlink dir in env/
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (ext_dir / "a.txt").write_text("x")
    (env / "linked_sub").symlink_to(ext_dir, target_is_directory=True)
    with pytest.raises(atif.AtifError, match="symlink"):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "h3")
    (env / "linked_sub").unlink()

    # Symlink in eval_dir/checks/
    (out / "checks" / "evil.py").symlink_to(secret)
    with pytest.raises(atif.AtifError, match="symlink"):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "h4")
    (out / "checks" / "evil.py").unlink()

    # Symlink calibration.json
    real_cal = tmp_path / "real_cal.json"
    real_cal.write_text(json.dumps({"grader_model": None, "modes": {}}))
    (out / "calibration.json").symlink_to(real_cal)
    with pytest.raises(atif.AtifError):
        harbor_tasks.write_tasks(adir, out, env, tmp_path / "h5")
    (out / "calibration.json").unlink()

    # Clean run still works
    written = harbor_tasks.write_tasks(adir, out, env, tmp_path / "h_ok")
    assert len(written) == 1


# ---------------------------------------------------------------------------
# 5. [P1] Review web servers & app.html hardening
# ---------------------------------------------------------------------------

def test_review_server_wave3_hardening(tmp_path, monkeypatch):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1"])])
    write_order: list[str] = []
    orig_write = review_server.write_private_json

    def spy_write(path, obj, **kw):
        write_order.append(Path(path).name)
        return orig_write(path, obj, **kw)

    monkeypatch.setattr(review_server, "write_private_json", spy_write)
    s = review_server.make_server(adir, ddir, 0)
    assert s.daemon_threads is True
    assert s.RequestHandlerClass.timeout == 15.0
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{s.server_address[1]}"
    try:
        # 1. /api/label write order: adding writes annotations BEFORE patterns
        write_order.clear()
        post(base + "/api/label", {
            "trajectory_id": "r2", "mode": "grep", "failed": True,
            "step_id": 4, "field": "message", "quote": FINAL,
        })
        assert write_order == ["annotations.json", "patterns.json"]

        # Removing (failed=False) writes patterns BEFORE annotations
        write_order.clear()
        post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "failed": False})
        assert write_order == ["patterns.json", "annotations.json"]

        # Undoing that "no" restores the quick note, so annotations go first again
        write_order.clear()
        post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "clear": True})
        assert write_order == ["annotations.json", "patterns.json"]

        # Removing (clear=True) writes patterns BEFORE annotations
        write_order.clear()
        post(base + "/api/label", {"trajectory_id": "r2", "mode": "grep", "clear": True})
        assert write_order == ["patterns.json", "annotations.json"]

        # 2. Referential integrity: POST /api/annotations cannot drop annotation referenced in patterns.json
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/annotations", {"schema_version": 1, "annotations": []})
        assert e.value.code == 400

        # 3. Referential integrity: POST /api/patterns rejects missing annotation_ids and unknown checked IDs
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/patterns", {
                "schema_version": 1,
                "patterns": [{"name": "grep", "annotation_ids": ["nonexistent"], "checked": ["r1"]}],
            })
        assert e.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/patterns", {
                "schema_version": 1,
                "patterns": [{"name": "grep", "annotation_ids": ["a1"], "checked": ["unknown-traj"]}],
            })
        assert e.value.code == 400

        # 4. POST /api/suggestions enforces allowed keys, string explanation, and count/size bounds
        for bad_sugg in [
            [{"id": "s1", "unexpected": "drop"}],
            [{"id": "s1", "explanation": 123}],
            [{"id": "s1", "verdict": True}],
        ]:
            with pytest.raises(urllib.error.HTTPError) as e:
                post(base + "/api/suggestions", bad_sugg)
            assert e.value.code == 400, bad_sugg

        post(base + "/api/suggestions", [{"id": "s1", "explanation": "ok", "verdict": "fail", "status": "pending"}])
        assert get(base + "/api/suggestions")[0]["explanation"] == "ok"

        monkeypatch.setattr(review_server, "MAX_SUGGESTIONS", 2)
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/suggestions", [{"id": "s2"}, {"id": "s3"}])
        assert e.value.code == 413

        # 5. Slowloris partial POST times out cleanly with 408 instead of hanging forever
        s.RequestHandlerClass.timeout = 0.2
        with socket.create_connection(("127.0.0.1", s.server_address[1]), timeout=2.0) as sock:
            hdr = (
                f"POST /api/samples HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{s.server_address[1]}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 100\r\n\r\n"
            ).encode()
            sock.sendall(hdr)
            resp = sock.recv(4096)
            assert b"408" in resp

        # 6. Malformed review data on disk returns clean JSON 500 without leaking traceback
        s.RequestHandlerClass.timeout = 15.0
        (ddir / "patterns.json").write_text('{"wrong": true}')
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/checked", {"trajectory_id": "r1", "mode": "grep", "checked": True})
        assert e.value.code == 500
        assert json.loads(e.value.read()) == {"error": "invalid review data file"}

        (ddir / "samples.json").write_text('{"not": "a list"}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/samples")
        assert e.value.code == 500
        assert json.loads(e.value.read()) == {"error": "invalid review data file"}

        # 7. app.html iterative bounds + Number.isFinite clamping + quickBusy lock
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "Math.min(...xs)" not in html
        assert "Math.max(...xs)" not in html
        assert "Number.isFinite" in html
        assert "quickBusy" in html
    finally:
        s.shutdown()
        s.server_close()
        t.join(timeout=2)


# ---------------------------------------------------------------------------
# 6. [P2] Strict finite JSON, breakdown NaN, report calibration, atif _text_parts,
#         build & classification atomic writes, toolcalls, claude_cli, test.sh
# ---------------------------------------------------------------------------

def test_atif_strict_json_and_text_parts(tmp_path):
    # NaN in ATIF JSON rejected by atif.load
    p = write_traj(tmp_path, "nan")
    p.write_text(p.read_text().replace('"ATIF-v1.8"', '"ATIF-v1.8", "extra": {"x": NaN}'))
    with pytest.raises(atif.AtifError):
        atif.load(p)

    # _text_parts handles non-string text safely and doesn't fall through on empty text parts
    assert atif._text_parts([{"type": "text", "text": None}]) is None
    assert atif._text_parts([{"type": "text", "text": 123}]) is None
    assert atif.canonical([{"type": "text", "text": None}]) == '[\n  {\n    "text": null,\n    "type": "text"\n  }\n]'
    assert atif._text_parts([{"type": "text", "text": ""}]) == ""
    assert atif.canonical([{"type": "text", "text": ""}]) == ""


def test_breakdown_treats_nan_inf_and_bool_rewards_as_unobserved(tmp_path, monkeypatch):
    def fake_sample(sid, reward, flagged):
        return SimpleNamespace(
            id=sid,
            metadata={"agent": "a", "task_id": f"t-{sid}", "reward": reward},
            scores={"m": SimpleNamespace(value=1 if flagged else 0, metadata={"hash": "abc"})},
        )

    fake_log = SimpleNamespace(
        eval=SimpleNamespace(model_roles={}),
        samples=[
            fake_sample("1", float("nan"), True),
            fake_sample("2", float("inf"), True),
            fake_sample("3", True, True),
            fake_sample("4", "0", True),
            fake_sample("5", 0.0, True),
            fake_sample("6", 1.0, False),
        ],
    )
    monkeypatch.setattr(atif, "read_local_eval_log", lambda *a, **kw: fake_log)

    rows_all = breakdown.breakdown("dummy.eval")
    vf = next(r for r in rows_all if r["mode"] == breakdown.OUTCOME_MODE)
    # Only samples 5 (0.0) and 6 (1.0) have valid finite numeric rewards -> n=2, rate=0.5
    assert vf["n"] == 2 and vf["rate"] == 0.5

    rows_passed = breakdown.breakdown("dummy.eval", outcome="passed")
    assert len(rows_passed) == 1 and rows_passed[0]["n"] == 1 and rows_passed[0]["rate"] == 0.0

    rows_failed = breakdown.breakdown("dummy.eval", outcome="failed")
    assert len(rows_failed) == 1 and rows_failed[0]["n"] == 1 and rows_failed[0]["rate"] == 1.0


def test_report_dir_fd_agent_info_none_and_calibration_verification(tmp_path):
    adir, out, _ = harbor_built(tmp_path)
    [log] = inspect_eval(runtime.make_task(out, trajectories=str(adir / "r1.json")), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    check_hash = runtime.file_hash(out / "checks" / "grep.py")

    job = tmp_path / "job"
    t1 = job / "task__a__0"
    (t1 / "verifier" / "logs").mkdir(parents=True)
    (t1 / "verifier" / "reward.json").write_text(json.dumps({"grep": 1, "any_failure": 1}))
    (t1 / "verifier" / "logs" / Path(log.location).name).write_bytes(Path(log.location).read_bytes())
    # Null agent_info must NOT crash _agent!
    (t1 / "result.json").write_text(json.dumps({"agent_info": None}))

    # Symlinked verifier dir in another trial must be ignored, not followed
    outside = tmp_path / "outside_ver"
    outside.mkdir()
    (outside / "reward.json").write_text(json.dumps({"leaked": 1}))
    t_sym = job / "task__sym__1"
    t_sym.mkdir()
    (t_sym / "verifier").symlink_to(outside, target_is_directory=True)

    # Matching hash + grader -> calibration applied
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"grader_model": None, "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "hash": check_hash}}}))
    text_ok = report.report(job, cal)
    assert "leaked" not in text_ok
    grep_line = next(l for l in text_ok.splitlines() if "grep" in l)
    assert "1.000" in grep_line and "n/a" not in grep_line

    # Mismatched hash -> calibration withheld ('n/a')
    cal.write_text(json.dumps({"grader_model": None, "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "hash": "wronghash"}}}))
    text_bad_hash = report.report(job, cal)
    grep_line_bad = next(l for l in text_bad_hash.splitlines() if "grep" in l)
    assert grep_line_bad.strip().endswith("n/a")

    # Mismatched grader_model -> calibration withheld ('n/a')
    cal.write_text(json.dumps({"grader_model": "openai/gpt-4o", "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "hash": check_hash}}}))
    text_bad_grader = report.report(job, cal)
    grep_line_grader = next(l for l in text_bad_grader.splitlines() if "grep" in l)
    assert grep_line_grader.strip().endswith("n/a")


def test_build_and_classification_atomic_0600_and_symlink_rejection(tmp_path):
    # build.py: mode 0o600 on generated files, rejects symlinked out and symlinked files
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "eval_out"
    build(adir, ddir, out)
    for fname in ("dataset.jsonl", "splits.json", "modes.json", "task.py"):
        assert stat.S_IMODE((out / fname).stat().st_mode) == 0o600

    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(out, target_is_directory=True)
    with pytest.raises(atif.AtifError):
        build(adir, ddir, sym_out)

    victim = tmp_path / "victim.py"
    victim.write_text("keep")
    (out / "task.py").unlink()
    (out / "task.py").symlink_to(victim)
    with pytest.raises(atif.AtifError, match="symlink"):
        build(adir, ddir, out)
    assert victim.read_text() == "keep"

    # classification.py: rejects symlinked bundle root, writes 0o600, daemon_threads + timeout
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    bundle = make_bundle(bdir)
    assert stat.S_IMODE((bdir / "classification-labels.json").stat().st_mode) == 0o600

    sym_bundle = tmp_path / "sym_bundle"
    sym_bundle.symlink_to(bdir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ReviewBundle(sym_bundle)

    srv = make_review_server(bundle, 0)
    try:
        assert srv.daemon_threads is True
        assert srv.RequestHandlerClass.timeout == 15.0
    finally:
        srv.server_close()


def test_toolcalls_wave3_process_sub_awk_sed_git_and_inert():
    # Process substitution rejected
    for cmd in [
        "cat <(python3 evil.py)",
        "diff <(ls) <(pytest)",
        "echo hi >(tee out.txt)",
        "rm -f <(python3 evil.py)",
        "mkdir >(cat > out.txt)",
    ]:
        assert not toolcalls.read_only(cmd), cmd
        assert not toolcalls.inert(cmd), cmd

    # awk tightening
    for bad_awk in [
        "awk 'BEGIN{system(\"pytest\")}'",
        "awk '{print \"x\" > \"out.txt\"}'",
        "awk '{print \"x\" >> \"out.txt\"}'",
        "awk '{print | \"sh\"}'",
        "awk 'BEGIN{\"id\" | getline; print}'",
        "awk -f script.awk a.txt",
    ]:
        assert not toolcalls.read_only(bad_awk), bad_awk
    assert toolcalls.read_only("awk '{print $1}' a.txt")
    assert toolcalls.read_only("awk -F: '{print $1, $2}' a.txt")

    # sed tightening
    for bad_sed in [
        "sed 'w out.txt' a.py",
        "sed -n '1,5w out.txt' a.py",
        "sed 'W out.txt' a.py",
        "sed '1e id' a.py",
        "sed 'e pytest' a.py",
        "sed 's/a/b/e' a.py",
        "sed 's|a|id|ge' a.py",
        "sed 's/a/b/w out.txt' a.py",
        "sed -f evil.sed a.py",
        "sed -ni 's/a/b/p' a.py",
    ]:
        assert not toolcalls.read_only(bad_sed), bad_sed
    for good_sed in [
        "sed -n '1,20p' a.py",
        "sed -n '/foo/p' a.py",
        "sed 's/foo/bar/g' a.py",
        "sed -e '1,5d' a.py",
    ]:
        assert toolcalls.read_only(good_sed), good_sed

    # git tightening
    for bad_git in [
        "git branch -D main",
        "git branch -d feat",
        "git branch new-branch",
        "git branch -m old new",
        "git remote add evil https://example.invalid",
        "git remote set-url origin https://example.invalid",
        "git remote rm origin",
        "git -c core.pager='sh -c id' status",
        "git --config-env=core.pager=X status",
        "git reflog expire --all",
        "git diff --ext-diff",
    ]:
        assert not toolcalls.read_only(bad_git), bad_git
    for good_git in [
        "git status",
        "git diff --stat",
        "git log --oneline -3",
        "git branch",
        "git branch -a",
        "git branch --list 'feat*'",
        "git remote -v",
        "git remote get-url origin",
        "git -C /app status",
    ]:
        assert toolcalls.read_only(good_git), good_git

    # inert() rejects command substitution and file redirects
    for bad_inert in [
        "rm -f $(pytest -q)",
        "rm -f `id`",
        "mkdir foo > out.txt",
        "touch x >> log.txt",
        "rm -f <(id)",
    ]:
        assert not toolcalls.inert(bad_inert), bad_inert


def test_claude_cli_model_name_validation_and_output_caps(tmp_path, monkeypatch):
    mod = claude_provider()
    for bad_name in ("-p", "--tools=Bash", "", "opus; id", "opus\n", "a" * 200):
        with pytest.raises(ValueError, match="model name"):
            mod.ClaudeCLI(bad_name)

    # Cap stdout
    flood_out = make_exec(tmp_path, "import sys\nsys.stdout.write('A' * 5000)\nsys.stdout.flush()\n")
    monkeypatch.setenv("CLAUDE_CLI", str(flood_out))
    monkeypatch.setattr(mod, "MAX_OUTPUT_BYTES", 1024)
    model = mod.ClaudeCLI("opus")
    with pytest.raises(RuntimeError, match="size limit"):
        asyncio.run(model.generate([ChatMessageUser(content="rubric")], [], None, GenerateConfig()))

    # Cap stderr
    flood_err = make_exec(tmp_path, "import sys\nsys.stderr.write('E' * 5000)\nsys.stderr.flush()\n")
    monkeypatch.setenv("CLAUDE_CLI", str(flood_err))
    monkeypatch.setattr(mod, "MAX_STDERR_BYTES", 1024)
    with pytest.raises(RuntimeError, match="size limit"):
        asyncio.run(model.generate([ChatMessageUser(content="rubric")], [], None, GenerateConfig()))


def test_harbor_test_sh_requires_exactly_one_eval_file(tmp_path):
    script = (Path(__file__).parent.parent / "src" / "atif_evals" / "templates" / "harbor" / "test.sh").read_text()
    assert 'if [ "${#evals[@]}" -ne 1 ]' in script

    # Exercise the exact check block with 0, 1, and 2 .eval files
    check_block = "\n".join(line for line in script.splitlines() if line.startswith(("shopt", "evals=", "if [ \"${#evals", "  echo", "  exit", "fi")))
    logs = tmp_path / "logs"
    logs.mkdir()

    def run_check():
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'OUT="{tmp_path}"\n{check_block}'],
            capture_output=True, text=True,
        )

    assert run_check().returncode == 1
    (logs / "one.eval").write_bytes(b"")
    assert run_check().returncode == 0
    (logs / "two.eval").write_bytes(b"")
    assert run_check().returncode == 1


def test_ci_workflows_wave3_hardening():
    root = Path(__file__).parent.parent / ".github" / "workflows"
    ci = (root / "ci.yml").read_text()
    tracker = (root / "tb2-tracker.yml").read_text()

    assert "timeout-minutes: 15" in ci
    assert "timeout-minutes: 10" in ci
    assert "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803" in ci
    assert "astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951" in ci
    assert "11d5960a326750d5838078e36cf38b85af677262" not in ci
    assert "d4b2f3b6ecc6e67c4457f6d3e41ec42d3d0fcb86" not in ci

    assert "permissions: {}" in tracker
    assert "measure:" in tracker and "open-pr:" in tracker
    assert "needs: measure" in tracker
    assert "timeout-minutes: 15" in tracker
    assert "timeout-minutes: 10" in tracker
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in tracker
    assert "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333" in tracker
    assert "RUN_ID: ${{ github.run_id }}" in tracker
    assert "RUN_ATTEMPT: ${{ github.run_attempt }}" in tracker
    assert "tracker/${{ github.run_id }}" not in tracker
