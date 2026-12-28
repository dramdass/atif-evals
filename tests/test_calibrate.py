import json

import pytest
from inspect_ai import eval as inspect_eval

from atif_evals import calibrate, runtime, splits
from atif_evals.build import build
from test_labels import mode, note, setup_data
from test_runtime import CHECK



def seed_for(split):
    """A seed that puts the fixtures' one task into the given split."""
    from atif_evals import atif
    from conftest import FIX
    tid = atif.task_id(atif.load(FIX / "atif" / "basic.json"), FIX / "atif" / "basic.json")
    return next(f"s{i}" for i in range(1000) if splits.assign([tid], f"s{i}")[tid] == split)


def run(tmp_path, split="test", trajectories=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "out"
    build(adir, ddir, out, seed=seed_for(split))
    (out / "checks" / "grep.py").write_text(CHECK)
    task = runtime.make_task(out, split="all", trajectories=trajectories)
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    return out, log.location


def test_rates_from_known_log(tmp_path):
    out, log = run(tmp_path)
    r = calibrate.rates(log, "all")["grep"]
    # the check flags every run: r1 (labeled fail) is a TP, r2 (labeled pass) a FP, r3 unlabeled
    assert (r.tp, r.fn, r.tn, r.fp) == (1, 0, 0, 1)
    assert r.tpr == 1.0 and r.tnr == 0.0


def test_zero_positives_gives_null_tpr(tmp_path):
    adir, ddir = setup_data(tmp_path, [], [mode("grep", [], ["r2"])])
    out = tmp_path / "out"
    build(adir, ddir, out)
    (out / "checks" / "grep.py").write_text(CHECK)
    [log] = inspect_eval(runtime.make_task(out, split="all"), model="mockllm/model",
                         log_dir=str(tmp_path / "logs"), display="none")
    r = calibrate.rates(log.location, "all")["grep"]
    assert r.tpr is None and r.tp + r.fn == 0


def test_corrected_formula_and_clip():
    assert calibrate.corrected(0.3, 0.9, 0.8) == pytest.approx(0.1 / 0.7)
    assert calibrate.corrected(0.05, 0.9, 0.8) == 0.0
    assert calibrate.corrected(0.99, 0.6, 0.9) == 1.0


def test_corrected_omitted_at_chance():
    assert calibrate.corrected(0.3, 0.5, 0.5) is None
    assert calibrate.corrected(0.3, 0.4, 0.5) is None


def test_only_test_split_writes_calibration(tmp_path):
    out, log = run(tmp_path / "a", split="dev")
    calibrate.calibrate(log, out, "dev")
    assert not (out / "calibration.json").exists()
    out, log = run(tmp_path / "b", split="test")
    calibrate.calibrate(log, out, "test")
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["modes"]["grep"]["tpr"] == 1.0 and cal["modes"]["grep"]["hash"]


def test_corrected_omitted_on_model_or_hash_mismatch(tmp_path):
    out, log = run(tmp_path, split="test")
    calibrate.calibrate(log, out, "test")
    cal = json.loads((out / "calibration.json").read_text())
    cal["modes"]["grep"].update(tpr=0.9, tnr=0.8)
    (out / "calibration.json").write_text(json.dumps(cal))
    [ulog] = inspect_eval(runtime.make_task(out, trajectories=str(tmp_path / "atif")), model="mockllm/model",
                          log_dir=str(tmp_path / "ulogs"), display="none")
    unl = ulog.location
    rep = calibrate.unlabeled_rates(unl, out / "calibration.json")
    assert rep["grep"]["observed"] == 1.0 and rep["grep"]["corrected"] == 1.0
    cal["modes"]["grep"]["hash"] = "different"
    (out / "calibration.json").write_text(json.dumps(cal))
    rep = calibrate.unlabeled_rates(unl, out / "calibration.json")
    assert rep["grep"]["corrected"] is None and "hash" in rep["grep"]["note"]


def test_calibrate_and_unlabeled_rates_fail_closed_on_mixed_or_missing_hashes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from atif_evals import atif

    def fake_log(hashes):
        samples = [
            SimpleNamespace(
                id=f"s{i}",
                scores={"grep": SimpleNamespace(value=1, metadata={"split": "test", "label": "fail", **({"hash": h} if h is not None else {})})},
            )
            for i, h in enumerate(hashes)
        ]
        return SimpleNamespace(status="success", eval=SimpleNamespace(model_roles={}), samples=samples)

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps({"grader_model": None, "modes": {"grep": {"tpr": 0.9, "tnr": 0.9, "hash": "good"}}}))

    # Disagreement where last sample matches good hash still fails closed in both calibrate and unlabeled_rates.
    for bad_hashes in (["other", "good"], [None, "good"], ["good", None], ["good", ""]):
        monkeypatch.setattr(atif, "read_local_eval_log", lambda *a, _h=bad_hashes, **kw: fake_log(_h))
        out_dir = tmp_path / f"out_{len(bad_hashes)}_{bad_hashes[0]}"
        out_dir.mkdir(exist_ok=True)
        with pytest.raises(ValueError, match="hash"):
            calibrate.calibrate("dummy.eval", out_dir, "test")
        assert not (out_dir / "calibration.json").exists()

        rep = calibrate.unlabeled_rates("dummy.eval", cal_path)
        assert rep["grep"]["corrected"] is None and "hash" in rep["grep"]["note"]
