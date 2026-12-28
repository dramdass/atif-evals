"""Rates and rewards come only from complete runs, and their uncertainty is never hidden."""
import random
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from inspect_ai import eval as inspect_eval

from atif_evals import atif, breakdown, calibrate, compare, quick, runtime, stats
from atif_evals.build import build
from atif_evals.cli import main
from test_labels import mode, note, setup_data

CHECK = "from atif_evals.runtime import Verdict\ndef check(t):\n    {}\n    return Verdict(True, 'x')\n"


def _log(tmp_path, body="pass", ids=("r1", "r2", "r3")):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], list(ids))])
    out = tmp_path / "ev"
    build(adir, ddir, out)
    (out / "checks" / "grep.py").write_text(CHECK.format(body))
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    return log, out


def test_reward_refuses_a_crashed_scorer(tmp_path, capsys):
    log, _ = _log(tmp_path, "raise RuntimeError('boom')")
    assert log.status == "error"
    assert main(["reward", log.location]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "status" in out.err


@pytest.mark.parametrize("samples", [
    [], [NS(id="a", error=None, scores={})], [NS(id="a", error="x", scores={"m": 1})],
    [NS(id="a", error=None, scores={"m": 1, "k": 1}), NS(id="b", error=None, scores={"m": 1})],
])
def test_incomplete_logs_are_refused(samples):
    with pytest.raises(atif.AtifError):
        atif.require_complete_log(NS(status="success", samples=samples), "log")


@pytest.mark.parametrize("status,written", [("success", True), ("error", False), ("cancelled", False)])
def test_calibrate_does_not_write_rates_from_a_failed_run(tmp_path, monkeypatch, status, written):
    score = NS(value=1, metadata={"split": "test", "label": "fail", "hash": "h"})
    log = NS(status=status, eval=NS(model_roles={}), samples=[NS(id="r1", metadata={}, scores={"m": score})])
    monkeypatch.setattr(atif, "read_local_eval_log", lambda _: log)
    assert main(["calibrate", "x.eval", "--split", "test", "--eval-dir", str(tmp_path)]) == (0 if written else 1)
    assert (tmp_path / "calibration.json").exists() is written


@pytest.mark.parametrize("text,failed", [
    ("reasoning\nPASS", False), ("**FAIL**", True), ("PASS - no claim", False), ("Passed.", False), ("FAIL: x", True),
])
def test_judge_verdicts(text, failed):
    assert runtime._verdict_from_judge(text).failed is failed


@pytest.mark.parametrize("text", [
    "PASS or FAIL: FAIL", "PASS/FAIL: FAIL", "Passing this run would be wrong: FAIL", "Failure mode absent: PASS", "",
])
def test_ambiguous_judge_verdicts_are_asked_again(text):
    with pytest.raises(ValueError):
        runtime._verdict_from_judge(text)


def test_calibration_does_not_apply_after_the_description_changes():
    cal = {"grader_model": "g", "modes": {"m": {"hash": "h", "description_hash": "d1", "tpr": 0.9, "tnr": 0.9}}}
    assert calibrate.calibration_for(cal, "m", "h", "g", "d1")[0]
    entry, why = calibrate.calibration_for(cal, "m", "h", "g", "d2")
    assert entry is None and "description" in why
    assert calibrate.calibration_for(cal, "m", "h", "g")[0]  # logs from before the field existed
    del cal["modes"]["m"]["description_hash"]
    assert calibrate.calibration_for(cal, "m", "h", "g", "d2")[0]


def test_random_strategy_ignores_the_verdict(tmp_path, monkeypatch, capsys):
    samples = [NS(id=str(i), scores={"m": NS(value=int(i < 100))}) for i in range(1000)]
    monkeypatch.setattr(quick, "_samples", lambda _: samples)
    seen = []

    def stop(raw, *_):
        raise atif.AtifError("stop")

    real = random.Random.sample
    monkeypatch.setattr(random.Random, "sample", lambda self, xs, k: seen.append((len(xs), k)) or real(self, xs, k))
    monkeypatch.setattr(quick, "_resolve_sample_path", stop)
    for s in samples:
        s.metadata = {}
    with pytest.raises(atif.AtifError, match="stop"):
        quick.suggest("log", ["m"], tmp_path / "data", n=50, strategy="random")
    assert seen == [(1000, 50)]


def test_suggest_warns_when_the_verdict_chose_the_runs(tmp_path, capsys):
    log, out = _log(tmp_path)
    for strategy, warned in (("task-diverse", True), ("random", False)):
        assert main(["suggest", log.location, "--mode", "grep", "--data", str(tmp_path / strategy),
                     "--eval-dir", str(out), "--strategy", strategy]) == 0
        assert ("biased" in capsys.readouterr().err) is warned


def test_identical_tasks_do_not_give_a_zero_width_interval():
    assert stats.clustered_bootstrap_ci({"a": [0] * 50})[1] > 0.7
    lo, hi = stats.clustered_bootstrap_ci({t: [0, 0] for t in "abc"})
    assert lo == 0 and 0.5 < hi < 0.6
    assert (lo, hi) == pytest.approx(stats.wilson_ci(0, 3))
    r = stats.compare_paired({"a": [0]}, {"a": [1]})
    assert r["delta"] == 1.0 and r["delta_ci"][0] < 0 and r["delta_ci"][1] == pytest.approx(1.0)
    same = stats.compare_paired({t: [1] for t in "abc"}, {t: [1] for t in "abc"})
    assert same["delta_ci"][0] < 0 < same["delta_ci"][1]


def _scored(digest, value):
    return NS(eval=NS(model_roles={}), samples=[
        NS(id="a", metadata={"task_id": "t"}, scores={"m": NS(value=value, metadata={"hash": digest})})])


def test_compare_warns_when_the_scorer_changed():
    doc = compare.compare_logs(Path("a"), Path("b"), _log_a=_scored("h1", 0), _log_b=_scored("h2", 1))
    assert "different versions" in compare.format_comparison(doc)
    doc = compare.compare_logs(Path("a"), Path("b"), _log_a=_scored("h1", 0), _log_b=_scored("h1", 1))
    assert doc["warnings"] == []


def test_reliability_warnings_are_printed():
    rel = stats.reliability_summary({"t1": [1], "t2": [0]})
    assert "only 2 unique tasks" in breakdown.format_reliability({"g": rel})


def test_report_names_trials_without_a_reward(tmp_path, capsys):
    cal = tmp_path / "calibration.json"
    cal.write_text('{"modes": {}}')
    ok, crashed = tmp_path / "job" / "t__1" / "verifier", tmp_path / "job" / "t__2" / "verifier"
    ok.mkdir(parents=True), crashed.mkdir(parents=True)
    (ok / "reward.json").write_text('{"any_failure": 0}')
    assert main(["report", str(tmp_path / "job"), "--calibration", str(cal)]) == 0
    assert "1 trials have no reward.json" in capsys.readouterr().out
