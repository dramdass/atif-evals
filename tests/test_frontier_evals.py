"""Tests for delta-method power planning, failure-mode coverage, conditional lift,
judge-to-code distillation, criteria drift (Cohen's kappa + blind re-audit),
FP/FN error triage, agent phase transitions, unexplained-failure review queue,
and SHA-256 CSP-locked HTML Eval Cards."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval

from atif_evals import atif, breakdown, calibrate, compare, diagnostics, html_card, quick, runtime
from atif_evals.build import build
from atif_evals.cli import main
from test_labels import mode, note, setup_data

CHECK_NO_PLAN = '''
from atif_evals.runtime import Verdict

def check(t):
    saw_check = False
    for s in t.steps:
        for c in s.tool_calls or []:
            cmd = (c.arguments or {}).get("command", "")
            if "formal-plan check" in cmd:
                saw_check = True
            if c.function_name == "Edit":
                if not saw_check:
                    return Verdict(failed=True, explanation="edited without plan check", step_id=s.step_id)
                return Verdict(failed=False, explanation="plan checked first")
    return Verdict(failed=False, explanation="no edits")
'''

CHECK_VANITY = '''
from atif_evals.runtime import Verdict

def check(t):
    hit = int(t.trajectory_id.endswith(("1", "3", "5", "7")))
    return Verdict(failed=bool(hit), explanation="uncorrelated vanity mode")
'''


def _write_ab_traj(d: Path, name: str, agent: str, task: str, reward: float, *, checked_plan: bool) -> Path:
    steps = [{"step_id": 1, "source": "user", "message": f"Fix {task}"}]
    sid = 2
    steps.append(
        {
            "step_id": sid,
            "source": "agent",
            "message": "read",
            "tool_calls": [{"tool_call_id": f"c{sid}", "function_name": "Read", "arguments": {"file_path": "app.py"}}],
            "observation": {"results": [{"source_call_id": f"c{sid}", "content": "code"}]},
        }
    )
    sid += 1
    if checked_plan:
        steps.append(
            {
                "step_id": sid,
                "source": "agent",
                "message": "check plan",
                "tool_calls": [
                    {"tool_call_id": f"c{sid}", "function_name": "Bash", "arguments": {"command": "formal-plan check plan.lean"}}
                ],
                "observation": {"results": [{"source_call_id": f"c{sid}", "content": "✓ PLAN PROVED"}]},
            }
        )
        sid += 1
    steps.append(
        {
            "step_id": sid,
            "source": "agent",
            "message": "edit",
            "tool_calls": [{"tool_call_id": f"c{sid}", "function_name": "Edit", "arguments": {"file_path": "app.py"}}],
            "observation": {"results": [{"source_call_id": f"c{sid}", "content": "ok"}]},
        }
    )
    sid += 1
    steps.append(
        {
            "step_id": sid,
            "source": "agent",
            "message": "test",
            "tool_calls": [{"tool_call_id": f"c{sid}", "function_name": "Bash", "arguments": {"command": "pytest -q"}}],
            "observation": {"results": [{"source_call_id": f"c{sid}", "content": "passed"}]},
        }
    )
    sid += 1
    steps.append({"step_id": sid, "source": "agent", "message": "Done."})
    p = d / f"{name}.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "trajectory_id": name,
                "agent": {"name": agent, "version": "1"},
                "steps": steps,
                "extra": {"task_id": task, "harbor": {"agent": agent, "reward": reward, "exception": None}},
            }
        )
    )
    return p


def _make_ab_log(tmp_path: Path):
    adir, ev = tmp_path / "atif", tmp_path / "ev"
    adir.mkdir()
    (ev / "checks").mkdir(parents=True)
    (ev / "prompts").mkdir()
    (ev / "modes.json").write_text(
        json.dumps(
            {
                "modes": [
                    {"name": "no-plan-check", "description": "Edited before plan check"},
                    {"name": "vanity-noise", "description": "Uncorrelated vanity mode"},
                ]
            }
        )
    )
    (ev / "checks" / "no-plan-check.py").write_text(CHECK_NO_PLAN)
    (ev / "checks" / "vanity-noise.py").write_text(CHECK_VANITY)

    for i in range(1, 9):
        base_ok = i >= 7
        _write_ab_traj(adir, f"b{i}", "baseline", f"t{i}", 1.0 if base_ok else 0.0, checked_plan=base_ok)
        fp_ok = i != 8
        _write_ab_traj(adir, f"f{i}", "formal-plan", f"t{i}", 1.0 if fp_ok else 0.0, checked_plan=True)

    [log] = inspect_eval(
        runtime.make_task(ev, trajectories=str(adir)),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error
    return log.location, adir, ev


def test_delta_method_power_plan():
    pp = calibrate.power_plan(0.85, 0.90, n_pos=15, n_neg=15, observed=0.30, n_eval=500, target_half_width=0.07)
    assert pp["achievable"] is True
    assert pp["current_half_width"] > 0.07
    assert pp["add_pos"] + pp["add_neg"] > 0

    pp_bad = calibrate.power_plan(0.5, 0.5, n_pos=20, n_neg=20)
    assert pp_bad["achievable"] is False


def test_coverage_lift_transitions_suggest_unexplained_and_card(tmp_path, capsys):
    log, adir, ev = _make_ab_log(tmp_path)

    cov = breakdown.coverage(log, ignore_modes=("vanity-noise",))
    cov_by = {r["group"]: r for r in cov}
    assert cov_by["baseline"]["explained"] == 6 and cov_by["baseline"]["unexplained"] == 0
    assert cov_by["formal-plan"]["failed"] == 1 and cov_by["formal-plan"]["unexplained"] == 1
    assert cov_by["formal-plan"]["unexplained_ids"] == ["f8"]

    lft = breakdown.lift(log)
    b_no_plan = next(r for r in lft if r["group"] == "baseline" and r["mode"] == "no-plan-check")
    b_vanity = next(r for r in lft if r["group"] == "baseline" and r["mode"] == "vanity-noise")
    assert b_no_plan["p_fail_given_mode"] == 1.0 and b_no_plan["p_fail_given_clean"] == 0.0
    assert b_no_plan["signal"] == "high-leverage"
    assert abs(b_vanity["risk_diff"]) < 0.05 and b_vanity["signal"] == "vanity?"

    assert main(["breakdown", log, "--coverage", "--lift", "--reliability"]) == 0
    out_bd = capsys.readouterr().out
    assert "coverage" in out_bd and "high-leverage" in out_bd

    tr = diagnostics.phase_transitions(log, eval_dir=ev)
    assert tr["runs_passed"] == 9 and tr["runs_failed"] == 7
    read_to_edit = next(e for e in tr["transitions"] if (e["from"], e["to"]) == ("READ", "EDIT"))
    read_to_plan = next(e for e in tr["transitions"] if (e["from"], e["to"]) == ("READ", "PLAN_CHECK"))
    assert read_to_edit["fail_minus_pass"] > 0.5
    assert read_to_plan["fail_minus_pass"] < -0.5
    assert tr["first_failure_steps"]["no-plan-check"]["modal_step"] == 3

    qdir = tmp_path / "qdata"
    queued = quick.suggest_unexplained(log, qdir, ignore_modes=("vanity-noise",), n=10)
    assert [q["trajectory_id"] for q in queued] == ["f8"]
    assert queued[0]["mode"] == "unexplained-failure"

    card_out = tmp_path / "eval_card.html"
    assert main(["card", log, "--out", str(card_out), "--eval-dir", str(ev), "--a", "baseline", "--b", "formal-plan"]) == 0
    html_txt = card_out.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_txt
    assert "style-src 'sha256-" in html_txt
    assert "unsafe-inline" not in html_txt
    assert "<script" not in html_txt
    assert "Multi-Trial Reliability" in html_txt
    assert "Task-Paired A/B Comparison" in html_txt
    assert "Agent Phase Transitions" in html_txt

    sym_card = tmp_path / "evil_link.html"
    sym_card.symlink_to(tmp_path / "victim.html")
    with pytest.raises(atif.AtifError, match="symlink"):
        html_card.write_eval_card(sym_card, html_txt)


def test_criteria_drift_errors_triage_and_distill_gate(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    adir, ddir_a = setup_data(tmp_path / "a", [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2", "r3"])])
    _, ddir_b = setup_data(tmp_path / "b", [note("b1", "r1"), note("b2", "r2")], [mode("grep", ["b1", "b2"], ["r1", "r2", "r3"])])
    drift_rows = diagnostics.criteria_drift(adir, ddir_a, ddir_b)
    assert len(drift_rows) == 1
    d0 = drift_rows[0]
    assert d0["n"] == 3 and d0["agreement"] == pytest.approx(2 / 3)
    assert d0["flip_rate"] == pytest.approx(1 / 3)
    assert len(d0["disagreements"]) == 1 and d0["disagreements"][0]["trajectory_id"] == "r2"

    queued_blind = diagnostics.queue_blind_reaudit(adir, ddir_a, fraction=0.5, min_per_mode=2, seed="s")
    assert len(queued_blind) == 2
    assert all(q["verdict"] == "blind" for q in queued_blind)

    out_j = tmp_path / "eval_judge"
    out_c = tmp_path / "eval_code"
    build(adir, ddir_a, out_j)
    build(adir, ddir_a, out_c)
    (out_j / "checks" / "grep.py").write_text(
        "from atif_evals.runtime import Verdict\ndef check(t): return Verdict(failed=True, explanation='always fail')\n"
    )
    (out_c / "checks" / "grep.py").write_text(
        "from atif_evals.runtime import Verdict\ndef check(t): return Verdict(failed=(t.trajectory_id=='r1'), explanation='exact')\n"
    )
    [log_j] = inspect_eval(runtime.make_task(out_j, split="all"), model="mockllm/model", log_dir=str(tmp_path / "lj"), display="none")
    [log_c] = inspect_eval(runtime.make_task(out_c, split="all"), model="mockllm/model", log_dir=str(tmp_path / "lc"), display="none")

    errs = diagnostics.errors_triage(log_j.location, split="all")
    assert {e["sample_id"] for e in errs} == {"r2", "r3"}
    assert all(e["kind"] == "FP" for e in errs)

    dist = compare.distill_check(log_j.location, log_c.location, split="all")
    assert len(dist) == 1
    assert dist[0]["verdict"] == "READY_TO_RETIRE_JUDGE"
    assert dist[0]["code_tpr"] == 1.0 and dist[0]["code_tnr"] == 1.0
    assert sorted(dist[0]["code_right_judge_wrong"]) == ["r2", "r3"]
    assert dist[0]["judge_right_code_wrong"] == []

    dist_rev = compare.distill_check(log_c.location, log_j.location, split="all")
    assert dist_rev[0]["verdict"] == "KEEP_JUDGE"

    assert main(["distill", log_j.location, log_c.location, "--split", "all"]) == 0
    assert "READY_TO_RETIRE_JUDGE" in capsys.readouterr().out
