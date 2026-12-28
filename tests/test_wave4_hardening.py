"""Wave 4 P1 & P2 hardening regression tests."""
from __future__ import annotations

import json
import math
import os
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai import eval as inspect_eval

from atif_evals import (
    atif,
    breakdown,
    calibrate,
    compare,
    diagnostics,
    html_card,
    labels,
    quick,
    runtime,
    stats,
)
from atif_evals.build import build
from atif_evals.cli import main
from conftest import write_traj
from test_frontier_evals import _make_ab_log
from test_labels import mode, note, setup_data
from test_quick_label import _Sample


# ---------------------------------------------------------------------------
# P1-1: phase_transitions containment & mandatory digest; html_card error handling
# ---------------------------------------------------------------------------


def test_phase_transitions_enforces_containment_and_digest(tmp_path, monkeypatch):
    log_path, adir, ev = _make_ab_log(tmp_path)

    # Without eval_dir, trajectories in tmp_path escape Path.cwd() -> fail closed
    with pytest.raises(atif.AtifError, match="escapes"):
        diagnostics.phase_transitions(log_path)

    # With cwd set to tmp_path, eval_dir=None resolves safely within cwd
    monkeypatch.chdir(tmp_path)
    tr_cwd = diagnostics.phase_transitions(log_path)
    assert tr_cwd["runs_passed"] == 9 and tr_cwd["runs_failed"] == 7

    # Symlink eval_dir rejected
    sym_ev = tmp_path / "sym_ev"
    sym_ev.symlink_to(ev, target_is_directory=True)
    with pytest.raises(atif.AtifError, match="symlink"):
        diagnostics.phase_transitions(log_path, eval_dir=sym_ev)

    # Outside trajectory path rejected even with valid eval_dir
    outside_dir = tmp_path.parent / f"{tmp_path.name}_outside"
    outside_dir.mkdir(exist_ok=True)
    outside_traj = write_traj(outside_dir, "secret", trajectory_id="secret")
    outside_dig = atif.trajectory_digest(atif.load(outside_traj))
    fake_outside = SimpleNamespace(
        samples=[
            SimpleNamespace(
                id="secret",
                metadata={"trajectory": str(outside_traj), "trajectory_sha256": outside_dig, "reward": 0.0},
                scores={},
            )
        ]
    )
    with pytest.raises(atif.AtifError, match="escapes"):
        diagnostics.phase_transitions("dummy.eval", eval_dir=ev, _log=fake_outside)

    # Missing or empty trajectory_sha256 fails closed
    valid_traj = adir / "b1.json"
    for bad_digest in (None, "", 12345):
        fake_no_digest = SimpleNamespace(
            samples=[
                SimpleNamespace(
                    id="b1",
                    metadata={"trajectory": str(valid_traj), "trajectory_sha256": bad_digest, "reward": 0.0},
                    scores={},
                )
            ]
        )
        with pytest.raises(atif.AtifError, match="digest missing"):
            diagnostics.phase_transitions("dummy.eval", eval_dir=ev, _log=fake_no_digest)

    # Symlink trajectory rejected
    sym_traj = adir / "sym_b1.json"
    sym_traj.symlink_to(valid_traj)
    valid_dig = atif.trajectory_digest(atif.load(valid_traj))
    fake_sym = SimpleNamespace(
        samples=[
            SimpleNamespace(
                id="sym",
                metadata={"trajectory": str(sym_traj), "trajectory_sha256": valid_dig, "reward": 0.0},
                scores={},
            )
        ]
    )
    with pytest.raises(atif.AtifError, match="symlink"):
        diagnostics.phase_transitions("dummy.eval", eval_dir=ev, _log=fake_sym)

    # Intermediate symlink directory rejected
    sym_dir = tmp_path / "sym_atif"
    sym_dir.symlink_to(adir, target_is_directory=True)
    fake_mid_sym = SimpleNamespace(
        samples=[
            SimpleNamespace(
                id="b1",
                metadata={"trajectory": str(sym_dir / "b1.json"), "trajectory_sha256": valid_dig, "reward": 0.0},
                scores={},
            )
        ]
    )
    with pytest.raises(atif.AtifError, match="symlink"):
        diagnostics.phase_transitions("dummy.eval", eval_dir=ev, _log=fake_mid_sym)

    # Tampered trajectory content fails digest check
    doc = json.loads(valid_traj.read_text(encoding="utf-8"))
    doc["steps"][0]["message"] = "tampered"
    valid_traj.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(atif.AtifError, match="trajectory content changed"):
        diagnostics.phase_transitions(log_path, eval_dir=ev)


def test_html_card_only_suppresses_file_not_found_in_transitions(tmp_path, monkeypatch, capsys):
    log_path, adir, ev = _make_ab_log(tmp_path)

    # Containment violation (eval_dir=None while cwd != tmp_path) must NOT be swallowed
    with pytest.raises(atif.AtifError, match="escapes"):
        html_card.render_eval_card_html(log_path)

    # Symlink eval_dir must NOT be swallowed
    sym_ev = tmp_path / "sym_ev"
    sym_ev.symlink_to(ev, target_is_directory=True)
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.render_eval_card_html(log_path, eval_dir=sym_ev)

    # Missing digest must NOT be swallowed
    real_log = atif.read_local_eval_log(log_path)
    saved_dig = real_log.samples[0].metadata.pop("trajectory_sha256")
    monkeypatch.setattr(atif, "read_local_eval_log", lambda *a, **kw: real_log)
    with pytest.raises(atif.AtifError, match="digest missing"):
        html_card.render_eval_card_html(log_path, eval_dir=ev)
    real_log.samples[0].metadata["trajectory_sha256"] = saved_dig

    # Tampered trajectory digest mismatch must NOT be swallowed
    b1 = adir / "b1.json"
    orig_b1 = b1.read_text(encoding="utf-8")
    tampered = json.loads(orig_b1)
    tampered["steps"][0]["message"] = "tampered content"
    b1.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(atif.AtifError, match="trajectory content changed"):
        html_card.render_eval_card_html(log_path, eval_dir=ev)

    # Symlink trajectory must NOT be swallowed
    b1.unlink()
    other = adir / "b2.json"
    b1.symlink_to(other)
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.render_eval_card_html(log_path, eval_dir=ev)

    # Genuine FileNotFoundError (contained non-symlink trajectory with valid digest removed) IS suppressed
    b1.unlink()
    html_text = html_card.render_eval_card_html(log_path, eval_dir=ev)
    assert "ATIF Eval Card" in html_text
    assert "Agent Phase Transitions" not in html_text

    # CLI transitions and card fail cleanly with stderr and exit 1 on containment violation
    monkeypatch.undo()
    assert main(["transitions", log_path]) == 1
    assert "escapes" in capsys.readouterr().err
    assert main(["card", log_path, "--out", str(tmp_path / "out.html")]) == 1
    assert "escapes" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# P1-2: write_eval_card dir_fd + O_NOFOLLOW + lstat + atomic replace + cleanup
# ---------------------------------------------------------------------------


def test_write_eval_card_hardening(tmp_path, monkeypatch, capsys):
    # Nested missing parent directories created safely & atomically
    nested = tmp_path / "a" / "b" / "card.html"
    assert html_card.write_eval_card(nested, "<h1>v1</h1>") == nested
    assert nested.read_text(encoding="utf-8") == "<h1>v1</h1>"
    assert [p.name for p in nested.parent.iterdir()] == ["card.html"]

    # Overwriting existing regular file succeeds atomically with no leftover temp files
    html_card.write_eval_card(nested, "<h1>v2</h1>")
    assert nested.read_text(encoding="utf-8") == "<h1>v2</h1>"
    assert [p.name for p in nested.parent.iterdir()] == ["card.html"]

    # Existing symlink target rejected (victim untouched)
    victim = tmp_path / "victim.html"
    victim.write_text("KEEP", encoding="utf-8")
    sym_target = tmp_path / "sym.html"
    sym_target.symlink_to(victim)
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(sym_target, "<h1>evil</h1>")
    assert victim.read_text(encoding="utf-8") == "KEEP"

    # Dangling symlink target rejected
    dangling = tmp_path / "dangling.html"
    dangling.symlink_to(tmp_path / "does_not_exist.html")
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(dangling, "<h1>evil</h1>")
    assert not (tmp_path / "does_not_exist.html").exists()

    # Directory target rejected
    target_dir = tmp_path / "is_a_dir"
    target_dir.mkdir()
    with pytest.raises(atif.AtifError, match="directory"):
        html_card.write_eval_card(target_dir, "<h1>evil</h1>")

    # FIFO target rejected
    fifo = tmp_path / "fifo_target"
    os.mkfifo(fifo)
    with pytest.raises(atif.AtifError, match="non-regular"):
        html_card.write_eval_card(fifo, "<h1>evil</h1>")

    # Symlink parent directory rejected
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "existing_sub").mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(outside, target_is_directory=True)

    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(sym_parent / "card.html", "<h1>evil</h1>")
    assert not (outside / "card.html").exists()

    # Intermediate symlink with missing child subdir must NOT create subdir inside symlink target
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(sym_parent / "new_sub" / "card.html", "<h1>evil</h1>")
    assert not (outside / "new_sub").exists()

    # Intermediate symlink with already-existing child subdir must also be rejected
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(sym_parent / "existing_sub" / "card.html", "<h1>evil</h1>")
    assert not (outside / "existing_sub" / "card.html").exists()

    # Invalid leaf names rejected
    for bad in (Path("/"), Path("."), Path("..")):
        with pytest.raises(atif.AtifError):
            html_card.write_eval_card(bad, "<h1>bad</h1>")

    # Relative path and macOS /var/folders tempdir path both work cleanly
    with tempfile.TemporaryDirectory() as raw_td:
        p_td = Path(raw_td) / "sub" / "card.html"
        html_card.write_eval_card(p_td, "<h1>td</h1>")
        assert p_td.read_text(encoding="utf-8") == "<h1>td</h1>"

    rel_root = tmp_path / "rel_work"
    rel_root.mkdir()
    monkeypatch.chdir(rel_root)
    html_card.write_eval_card(Path("card.html"), "<h1>rel0</h1>")
    assert (rel_root / "card.html").read_text(encoding="utf-8") == "<h1>rel0</h1>"
    html_card.write_eval_card(Path("sub1/sub2/card.html"), "<h1>rel</h1>")
    assert (rel_root / "sub1/sub2/card.html").read_text(encoding="utf-8") == "<h1>rel</h1>"

    # Error during os.replace wraps OSError into AtifError and cleans up temp file
    err_dir = tmp_path / "err_replace"
    err_dir.mkdir()
    monkeypatch.setattr(os, "replace", lambda *a, **kw: (_ for _ in ()).throw(OSError("simulated replace fail")))
    with pytest.raises(atif.AtifError, match="simulated replace fail"):
        html_card.write_eval_card(err_dir / "card.html", "<h1>fail</h1>")
    assert list(err_dir.iterdir()) == []
    monkeypatch.undo()

    # Unwritable directory wraps PermissionError into AtifError and closes dir_fd
    if os.geteuid() != 0:
        ro_dir = tmp_path / "ro_dir"
        ro_dir.mkdir(mode=0o500)
        try:
            with pytest.raises(atif.AtifError):
                html_card.write_eval_card(ro_dir / "card.html", "<h1>no</h1>")
        finally:
            os.chmod(ro_dir, 0o700)

    # Verify dir_fd is closed in finally on both success and failure
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    real_open_dir = atif.open_dir_nofollow
    real_close = os.close

    def spy_open_dir(*args, **kwargs):
        fd = real_open_dir(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def spy_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(atif, "open_dir_nofollow", spy_open_dir)
    monkeypatch.setattr(os, "close", spy_close)
    html_card.write_eval_card(tmp_path / "fd_ok.html", "<h1>ok</h1>")
    with pytest.raises(atif.AtifError):
        html_card.write_eval_card(target_dir, "<h1>fail</h1>")
    assert set(opened_fds).issubset(set(closed_fds))
    monkeypatch.undo()

    # CLI card cleanly catches write_eval_card errors (directory & symlink target -> exit 1, stderr)
    cli_card_root = tmp_path / "cli_card"
    cli_card_root.mkdir()
    log_path, _, ev = _make_ab_log(cli_card_root)
    out_dir = tmp_path / "cli_out_dir"
    out_dir.mkdir()
    assert main(["card", log_path, "--eval-dir", str(ev), "--out", str(out_dir)]) == 1
    assert "directory" in capsys.readouterr().err
    assert main(["card", log_path, "--eval-dir", str(ev), "--out", str(sym_target)]) == 1
    assert "symlink" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# P1-3: compare.distill_check validation, (id, epoch) keying, shared rates, label conflicts
# ---------------------------------------------------------------------------


def _fake_distill_log(entries):
    samples = []
    for sid, epoch, val, lbl, split in entries:
        samples.append(
            SimpleNamespace(
                id=sid,
                epoch=epoch,
                scores={"m": SimpleNamespace(value=val, metadata={"label": lbl, "split": split})},
            )
        )
    return SimpleNamespace(samples=samples)


def test_distill_check_validation_epoch_keying_shared_rates_and_conflicts(monkeypatch):
    # Invalid max_tpr_drop / max_tnr_drop rejected
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01, True, False, "0.05"):
        with pytest.raises(ValueError, match="max_tpr_drop"):
            compare.distill_check("j.eval", "c.eval", max_tpr_drop=bad)
        with pytest.raises(ValueError, match="max_tnr_drop"):
            compare.distill_check("j.eval", "c.eval", max_tnr_drop=bad)

    # Extra non-shared samples in judge/code logs must NOT affect judge_tpr/tnr or code_tpr/tnr
    lj = _fake_distill_log([
        ("s1", 1, 1, "fail", "dev"),
        ("s2", 1, 0, "pass", "dev"),
        ("only_j_1", 1, 0, "fail", "dev"),  # would tank judge TPR if unshared samples leaked in
        ("only_j_2", 1, 1, "pass", "dev"),  # would tank judge TNR if unshared samples leaked in
    ])
    lc = _fake_distill_log([
        ("s1", 1, 1, "fail", "dev"),
        ("s2", 1, 0, "pass", "dev"),
        ("only_c_1", 1, 0, "fail", "dev"),  # would tank code TPR if unshared samples leaked in
    ])
    logs = {"j.eval": lj, "c.eval": lc}
    monkeypatch.setattr(atif, "read_local_eval_log", lambda p, **kw: logs[str(p)])
    [row] = compare.distill_check("j.eval", "c.eval", split="dev")
    assert row["n_shared"] == 2
    assert row["judge_tpr"] == 1.0 and row["judge_tnr"] == 1.0
    assert row["code_tpr"] == 1.0 and row["code_tnr"] == 1.0
    assert row["verdict"] == "READY_TO_RETIRE_JUDGE"

    # Multi-epoch samples keyed by (id, epoch) are kept distinct
    lj_ep = _fake_distill_log([
        ("s1", 1, 1, "fail", "dev"),
        ("s1", 2, 0, "fail", "dev"),
        ("s2", 1, 0, "pass", "dev"),
        ("s2", 2, 1, "pass", "dev"),
    ])
    lc_ep = _fake_distill_log([
        ("s1", 1, 1, "fail", "dev"),
        ("s1", 2, 1, "fail", "dev"),
        ("s2", 1, 0, "pass", "dev"),
        ("s2", 2, 0, "pass", "dev"),
    ])
    logs.update({"j_ep.eval": lj_ep, "c_ep.eval": lc_ep})
    [row_ep] = compare.distill_check("j_ep.eval", "c_ep.eval", split="dev")
    assert row_ep["n_shared"] == 4
    assert row_ep["judge_tpr"] == 0.5 and row_ep["judge_tnr"] == 0.5
    assert row_ep["code_tpr"] == 1.0 and row_ep["code_tnr"] == 1.0
    assert row_ep["code_right_judge_wrong"] == ["s1@epoch2", "s2@epoch2"]

    # Duplicate (id, epoch) raises ValueError
    lj_dup = _fake_distill_log([("s1", 1, 1, "fail", "dev"), ("s1", 1, 0, "fail", "dev")])
    logs["j_dup.eval"] = lj_dup
    with pytest.raises(ValueError, match="duplicate sample key"):
        compare.distill_check("j_dup.eval", "c.eval", split="dev")

    # Conflicting jlbl vs clbl raises ValueError
    lj_conf = _fake_distill_log([("s1", 1, 1, "fail", "dev")])
    lc_conf = _fake_distill_log([("s1", 1, 1, "pass", "dev")])
    logs.update({"j_conf.eval": lj_conf, "c_conf.eval": lc_conf})
    with pytest.raises(ValueError, match="conflicting labels"):
        compare.distill_check("j_conf.eval", "c_conf.eval", split="dev")

    # One-sided labels (present on judge log, None on code log) still evaluate both on shared labeled keys
    lj_one = _fake_distill_log([("s1", 1, 1, "fail", "dev"), ("s2", 1, 1, "pass", "dev")])
    lc_one = _fake_distill_log([("s1", 1, 1, None, "dev"), ("s2", 1, 0, None, "dev")])
    logs.update({"j_one.eval": lj_one, "c_one.eval": lc_one})
    [row_one] = compare.distill_check("j_one.eval", "c_one.eval", split="dev")
    assert row_one["judge_tpr"] == 1.0 and row_one["judge_tnr"] == 0.0
    assert row_one["code_tpr"] == 1.0 and row_one["code_tnr"] == 1.0
    assert row_one["verdict"] == "READY_TO_RETIRE_JUDGE"


# ---------------------------------------------------------------------------
# P1-4: quick.suggest & quick.suggest_unexplained n validation
# ---------------------------------------------------------------------------


def test_quick_suggest_and_unexplained_reject_invalid_n(tmp_path, capsys):
    ddir = tmp_path / "unused_data"
    for bad_n in (0, -1, -50, True, False, 1.5, "5"):
        with pytest.raises(ValueError, match="positive integer"):
            quick.suggest("dummy.eval", ["grep"], ddir, n=bad_n)
        with pytest.raises(ValueError, match="positive integer"):
            quick.suggest_unexplained("dummy.eval", ddir, n=bad_n)
    # Must fail before creating data_dir
    assert not ddir.exists()

    # CLI exits 1 cleanly on -n 0 and -n -1
    for argv in (
        ["suggest", "dummy.eval", "--mode", "grep", "--data", str(ddir), "-n", "0"],
        ["suggest", "dummy.eval", "--mode", "grep", "--data", str(ddir), "-n", "-2"],
        ["suggest", "dummy.eval", "--unexplained", "--data", str(ddir), "-n", "0"],
        ["suggest", "dummy.eval", "--unexplained", "--data", str(ddir), "-n", "-1"],
    ):
        assert main(argv) == 1
        assert "positive integer" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# P1-5: strict domain validation in calibrate & stats + CLI --target-hw
# ---------------------------------------------------------------------------


def test_calibrate_and_stats_strict_numeric_validation(tmp_path, capsys):
    # corrected()
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01, True, False, "0.5"):
        with pytest.raises(ValueError):
            calibrate.corrected(bad, 0.9, 0.9)
        with pytest.raises(ValueError):
            calibrate.corrected(0.3, bad, 0.9)
        with pytest.raises(ValueError):
            calibrate.corrected(0.3, 0.9, bad)
        with pytest.raises(ValueError):
            calibrate.corrected(0.3, bad, None)
    assert calibrate.corrected(0.3, None, 0.9) is None

    # power_plan()
    for bad_p in (float("nan"), float("inf"), -0.1, 1.1, True, False, "0.8"):
        with pytest.raises(ValueError):
            calibrate.power_plan(bad_p, 0.9, 20, 20)
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, bad_p, 20, 20)
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, 20, 20, observed=bad_p)
    for bad_hw in (0.0, -0.05, 1.05, float("nan"), float("inf"), float("-inf"), True, False, "0.06"):
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, 20, 20, target_half_width=bad_hw)
        # Still rejected even when tpr is None
        with pytest.raises(ValueError):
            calibrate.power_plan(None, None, 0, 0, target_half_width=bad_hw)
    for bad_nonneg in (-1, True, False, 1.5, "10"):
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, bad_nonneg, 20)
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, 20, bad_nonneg)
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, 20, 20, max_additional=bad_nonneg)
    for bad_pos in (0, -5, True, False, 10.5, "500"):
        with pytest.raises(ValueError):
            calibrate.power_plan(0.9, 0.9, 20, 20, n_eval=bad_pos)

    # Zero calibration labels is valid non-negative input -> unachievable
    pp0 = calibrate.power_plan(None, 0.9, 0, 20)
    assert pp0["achievable"] is False and pp0["current_half_width"] is None
    # Zero max_additional is valid
    pp_zero_budget = calibrate.power_plan(0.85, 0.90, 15, 15, target_half_width=0.05, max_additional=0)
    assert pp_zero_budget["achievable"] is False

    # stats.rogan_gladen_ci() & _regularized_rate_variance()
    for bad_p in (float("nan"), float("inf"), -0.1, 1.1, True, False):
        with pytest.raises(ValueError):
            stats._regularized_rate_variance(bad_p, 10)
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(bad_p, 0.9, 0.9, n_eval=100)
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, bad_p, 0.9, n_eval=100)
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, bad_p, n_eval=100)
    with pytest.raises(ValueError):
        stats._regularized_rate_variance(0.5, True)
    for bad_ne in (0, -1, True, False, 10.5):
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, 0.9, n_eval=bad_ne)
    for bad_cal_n in (0, -1, True, False, 5.5):
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, 0.9, n_eval=100, n_pos=bad_cal_n, n_neg=20)
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, 0.9, n_eval=100, n_pos=20, n_neg=bad_cal_n)
    # tpr=None with n_pos=0 is valid and returns None
    assert stats.rogan_gladen_ci(0.3, None, 0.9, n_eval=100, n_pos=0, n_neg=20) is None
    for bad_ev in (-0.01, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, 0.9, n_eval=100, eval_variance=bad_ev)
    for bad_z in (0.0, -1.96, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            stats.rogan_gladen_ci(0.3, 0.9, 0.9, n_eval=100, z=bad_z)

    # calibration_for() rejects corrupt calibration.json entries
    for bad_entry in (
        {"tpr": True, "tnr": 0.9, "hash": "h"},
        {"tpr": 1.2, "tnr": 0.9, "hash": "h"},
        {"tpr": float("nan"), "tnr": 0.9, "hash": "h"},
        {"tpr": 0.9, "tnr": -0.1, "hash": "h"},
        {"tpr": 0.9, "tnr": 0.9, "n_pos": True, "n_neg": 20, "hash": "h"},
        {"tpr": 0.9, "tnr": 0.9, "n_pos": 0, "n_neg": 20, "hash": "h"},
        {"tpr": 0.9, "tnr": 0.9, "n_pos": -5, "n_neg": 20, "hash": "h"},
        {"tpr": 0.9, "tnr": 0.9, "n_pos": 20, "n_neg": 1.5, "hash": "h"},
    ):
        c, note_txt = calibrate.calibration_for({"grader_model": None, "modes": {"m": bad_entry}}, "m", "h", None)
        assert c is None and "invalid calibration" in note_txt, bad_entry

    # Valid entry with tpr=None and n_pos=0 passes calibration_for
    c_ok, note_ok = calibrate.calibration_for(
        {"grader_model": None, "modes": {"m": {"tpr": None, "tnr": 0.9, "n_pos": 0, "n_neg": 20, "hash": "h"}}},
        "m", "h", None,
    )
    assert c_ok is not None and note_ok == ""

    # CLI --target-hw rejects non-finite or <= 0 or > 1
    for bad_hw in ("0", "-0.1", "nan", "inf", "1.5"):
        assert main(["calibrate", "dummy.eval", "--split", "dev", "--power", "--target-hw", bad_hw]) == 1
        assert "target_half_width" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# P2-1: phase_transitions rejects bool step_id and uses standard even-length median
# ---------------------------------------------------------------------------


def test_phase_transitions_bool_step_id_and_even_median():
    fake_log = SimpleNamespace(
        samples=[
            SimpleNamespace(id="s1", metadata={}, scores={"m": SimpleNamespace(value=1, metadata={"step_id": True})}),
            SimpleNamespace(id="s2", metadata={}, scores={"m": SimpleNamespace(value=1, metadata={"step_id": False})}),
            SimpleNamespace(id="s3", metadata={}, scores={"m": SimpleNamespace(value=1, metadata={"step_id": 2})}),
            SimpleNamespace(id="s4", metadata={}, scores={"m": SimpleNamespace(value=1, metadata={"step_id": 5})}),
            SimpleNamespace(id="s5", metadata={}, scores={"m_odd": SimpleNamespace(value=1, metadata={"step_id": 1})}),
            SimpleNamespace(id="s6", metadata={}, scores={"m_odd": SimpleNamespace(value=1, metadata={"step_id": 4})}),
            SimpleNamespace(id="s7", metadata={}, scores={"m_odd": SimpleNamespace(value=1, metadata={"step_id": 10})}),
        ]
    )
    rep = diagnostics.phase_transitions("dummy.eval", _log=fake_log)
    # bools ignored -> only [2, 5] counted, even-length median = (2 + 5) / 2 = 3.5
    assert rep["first_failure_steps"]["m"] == {"n": 2, "median_step": 3.5, "modal_step": 2, "min_step": 2}
    assert rep["first_failure_steps"]["m_odd"] == {"n": 3, "median_step": 4, "modal_step": 1, "min_step": 1}


# ---------------------------------------------------------------------------
# P2-2: criteria_drift quotes keyed by (mode, trajectory_id) & degenerate kappa
# ---------------------------------------------------------------------------


def test_criteria_drift_mode_scoped_quotes_and_degenerate_kappa(tmp_path):
    # Degenerate kappa (pe >= 1.0): matches stats.cohens_kappa (None) and formats as "degenerate"
    for pairs in ([(True, True), (True, True)], [(False, False), (False, False)]):
        ck = diagnostics.cohen_kappa(pairs)
        assert ck["kappa"] is None
        assert ck["agreement"] == 1.0
        txt = diagnostics.format_drift([{"mode": "m", **ck, "disagreements": []}])
        assert "degenerate" in txt and "insufficient" not in txt

    empty = diagnostics.cohen_kappa([])
    assert "insufficient" in diagnostics.format_drift([{"mode": "m", **empty, "disagreements": []}])

    # Multi-mode quotes must stay scoped to (mode, trajectory_id), never bleeding across modes
    adir = tmp_path / "atif"
    adir.mkdir()
    write_traj(
        adir, "r1", trajectory_id="r1",
        steps=[
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {"step_id": 2, "source": "agent", "message": "alpha evidence here and beta evidence there"},
        ],
    )
    write_traj(
        adir, "r2", trajectory_id="r2",
        steps=[
            {"step_id": 1, "source": "user", "message": "Fix bug 2"},
            {"step_id": 2, "source": "agent", "message": "alpha two and beta two"},
        ],
    )

    def _write_labels(d: Path, anns: list[dict], pats: list[dict]) -> Path:
        d.mkdir()
        (d / "annotations.json").write_text(json.dumps({"schema_version": 1, "annotations": anns}))
        (d / "patterns.json").write_text(json.dumps({"schema_version": 1, "patterns": pats}))
        return d

    # In labels_a: r1 fails m_beta ("beta evidence") and PASSES m_alpha (no m_alpha note!)
    la = _write_labels(
        tmp_path / "la",
        [{"id": "ab1", "trajectory_id": "r1", "step_id": 2, "field": "message", "start": 24, "end": 37, "quote": "beta evidence"}],
        [
            {"name": "m_alpha", "description": "a", "annotation_ids": [], "checked": ["r1", "r2"]},
            {"name": "m_beta", "description": "b", "annotation_ids": ["ab1"], "checked": ["r1", "r2"]},
        ],
    )
    # In labels_b: r1 fails BOTH m_alpha ("alpha evidence") and m_beta ("beta evidence")
    lb = _write_labels(
        tmp_path / "lb",
        [
            {"id": "ba1", "trajectory_id": "r1", "step_id": 2, "field": "message", "start": 0, "end": 14, "quote": "alpha evidence"},
            {"id": "bb1", "trajectory_id": "r1", "step_id": 2, "field": "message", "start": 24, "end": 37, "quote": "beta evidence"},
        ],
        [
            {"name": "m_alpha", "description": "a", "annotation_ids": ["ba1"], "checked": ["r1", "r2"]},
            {"name": "m_beta", "description": "b", "annotation_ids": ["bb1"], "checked": ["r1", "r2"]},
        ],
    )
    rows = {r["mode"]: r for r in diagnostics.criteria_drift(adir, la, lb)}
    dis_alpha = rows["m_alpha"]["disagreements"]
    assert len(dis_alpha) == 1
    assert dis_alpha[0]["trajectory_id"] == "r1"
    # quote_a for m_alpha must be "" (NOT m_beta's "beta evidence"!), and quote_b must be "alpha evidence"
    assert dis_alpha[0]["quote_a"] == ""
    assert dis_alpha[0]["quote_b"] == "alpha evidence"


# ---------------------------------------------------------------------------
# P2-3: breakdown.lift computes base_rate and n over scored samples per mode
# ---------------------------------------------------------------------------


def test_breakdown_lift_uses_scored_samples_per_mode():
    # Group "g": 6 samples total, but mode "partial" is only scored on 2 samples (1 failed flagged, 1 passed clean).
    # The other 4 unscored samples all passed -> group-wide fail rate would be 1/6, but scored base rate is 1/2!
    samples = [
        SimpleNamespace(id="s1", metadata={"agent": "g", "reward": 0.0}, scores={"partial": SimpleNamespace(value=1)}),
        SimpleNamespace(id="s2", metadata={"agent": "g", "reward": 1.0}, scores={"partial": SimpleNamespace(value=0)}),
        SimpleNamespace(id="s3", metadata={"agent": "g", "reward": 1.0}, scores={"full": SimpleNamespace(value=0)}),
        SimpleNamespace(id="s4", metadata={"agent": "g", "reward": 1.0}, scores={"full": SimpleNamespace(value=0)}),
        SimpleNamespace(id="s5", metadata={"agent": "g", "reward": 1.0}, scores={"full": SimpleNamespace(value=0)}),
        SimpleNamespace(id="s6", metadata={"agent": "g", "reward": 1.0}, scores={"full": SimpleNamespace(value=0)}),
    ]
    rows = {r["mode"]: r for r in breakdown.lift("dummy.eval", _log=SimpleNamespace(samples=samples))}
    p = rows["partial"]
    assert p["n"] == 2
    assert p["base_fail_rate"] == pytest.approx(0.5)
    assert p["p_fail_given_mode"] == pytest.approx(1.0)
    assert p["lift"] == pytest.approx(2.0)  # 1.0 / 0.5, NOT 1.0 / (1/6) == 6.0!

    f = rows["full"]
    assert f["n"] == 4
    assert f["base_fail_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# P2-4: calibrate --power --json, CLI error handling, single-pass HTML card, LICENSE
# ---------------------------------------------------------------------------


def test_calibrate_power_json_and_cli_clean_errors(tmp_path, capsys):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2", "r3"])])
    out = tmp_path / "eval_out"
    build(adir, ddir, out)
    (out / "checks" / "grep.py").write_text(
        "from atif_evals.runtime import Verdict\ndef check(t): return Verdict(failed=(t.trajectory_id=='r1'), explanation='x')\n"
    )
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")

    # --power --json includes power_plan
    assert main(["calibrate", log.location, "--split", "all", "--eval-dir", str(out), "--power", "--target-hw", "0.08", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "power_plan" in doc["grep"]
    assert doc["grep"]["power_plan"]["target_half_width"] == pytest.approx(0.08)

    # Without --power, --json omits power_plan
    assert main(["calibrate", log.location, "--split", "all", "--eval-dir", str(out), "--json"]) == 0
    doc_plain = json.loads(capsys.readouterr().out)
    assert "power_plan" not in doc_plain["grep"]

    # CLI commands catch AtifError / LabelError / ValueError cleanly (exit 1 + stderr, no traceback)
    missing_log = str(tmp_path / "nonexistent.eval")
    bad_labels = tmp_path / "bad_labels"
    bad_labels.mkdir()
    (bad_labels / "annotations.json").write_text("{bad json")
    (bad_labels / "patterns.json").write_text("{bad json")

    for argv in (
        ["calibrate", missing_log, "--split", "dev"],
        ["breakdown", missing_log],
        ["distill", missing_log, missing_log],
        ["errors", missing_log],
        ["drift", str(adir), "--labels", str(bad_labels), "--against", str(ddir)],
        ["drift", str(adir), "--labels", str(bad_labels), "--queue-blind"],
        ["drift", str(adir), "--labels", str(ddir), "--queue-blind", "--fraction", "0"],
        ["transitions", missing_log],
        ["reward", missing_log],
        ["report", str(tmp_path / "missing_job"), "--calibration", str(tmp_path / "missing_cal.json")],
    ):
        assert main(argv) == 1, argv
        assert capsys.readouterr().err.strip(), argv


def test_render_eval_card_reads_log_once(tmp_path, monkeypatch):
    log_path, _, ev = _make_ab_log(tmp_path)
    calls: list[str] = []
    real_read = atif.read_local_eval_log

    def spy_read(p, *args, **kwargs):
        calls.append(str(p))
        return real_read(p, *args, **kwargs)

    monkeypatch.setattr(atif, "read_local_eval_log", spy_read)
    html_txt = html_card.render_eval_card_html(
        log_path,
        calibration=ev / "calibration.json",
        by="agent",
        group_a="baseline",
        group_b="formal-plan",
        eval_dir=ev,
        include_transitions=True,
    )
    assert "Agent Phase Transitions" in html_txt
    assert "Task-Paired A/B Comparison" in html_txt
    assert len(calls) == 1, f"expected 1 read_local_eval_log call, got {len(calls)}: {calls}"


def test_license_copyright_notice():
    license_text = (Path(__file__).parent.parent / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright 2026 Dennis Ramdass" in license_text
    assert "[yyyy]" not in license_text
    assert "[name of copyright owner]" not in license_text
