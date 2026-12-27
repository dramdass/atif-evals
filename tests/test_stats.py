import math
import pytest

from atif_evals import stats


def test_wilson_ci_boundaries_and_ordering():
    lo0, hi0 = stats.wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.15 < hi0 < 0.35
    lo1, hi1 = stats.wilson_ci(10, 10)
    assert 0.65 < lo1 < 0.85 and hi1 == 1.0
    lo, hi = stats.wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    assert stats.wilson_ci(0, 0) is None


def test_agreement_metrics():
    assert stats.youden_j(0.9, 0.8) == pytest.approx(0.7)
    assert stats.cohens_kappa(45, 5, 45, 5) == pytest.approx(0.8)
    assert stats.mcc(45, 5, 45, 5) == pytest.approx(0.8)
    # Random classifier gives kappa ~ 0 and MCC ~ 0
    assert stats.cohens_kappa(25, 25, 25, 25) == pytest.approx(0.0)
    assert stats.mcc(25, 25, 25, 25) == pytest.approx(0.0)


def test_rogan_gladen_dual_uncertainty_ci_properties():
    # Chance or worse judge returns None
    assert stats.rogan_gladen_ci(0.4, 0.5, 0.5, n_eval=100, n_pos=50, n_neg=50) is None
    assert stats.rogan_gladen_ci(0.4, 0.4, 0.5, n_eval=100, n_pos=50, n_neg=50) is None

    # Exact point estimate matches (obs + tnr - 1) / (tpr + tnr - 1)
    big_cal = stats.rogan_gladen_ci(0.3, 0.9, 0.8, n_eval=200, n_pos=200, n_neg=200)
    small_cal = stats.rogan_gladen_ci(0.3, 0.9, 0.8, n_eval=200, n_pos=10, n_neg=10)
    assert big_cal["corrected"] == pytest.approx(0.1 / 0.7)
    assert small_cal["corrected"] == pytest.approx(0.1 / 0.7)
    assert big_cal["dual_uncertainty"] is True
    # Smaller human calibration set MUST produce a strictly wider CI
    assert (small_cal["ci"][1] - small_cal["ci"][0]) > (big_cal["ci"][1] - big_cal["ci"][0])
    # Variance shares sum to 1
    assert sum(small_cal["variance_share"].values()) == pytest.approx(1.0)
    assert small_cal["variance_share"]["cal_neg"] > 0.0

    # Small perfect calibration (5/5 TPR & TNR) must NOT falsely report zero calibration uncertainty
    perfect_small = stats.rogan_gladen_ci(0.5, 1.0, 1.0, n_eval=1000, n_pos=5, n_neg=5)
    assert perfect_small["ci"][1] - perfect_small["ci"][0] > 0.25
    assert perfect_small["variance_share"]["cal_pos"] > 0.2


def test_optimal_calibration_allocation_direction():
    # High true prevalence -> allocate more calibration budget to positives
    hi = stats.optimal_calibration_pos_share(0.85, 0.85, 0.85)
    lo = stats.optimal_calibration_pos_share(0.15, 0.85, 0.85)
    assert hi > 0.75 and lo < 0.25


def test_unbiased_pass_at_k_and_pass_pow_k():
    # Exact combinatorial checks
    assert stats.pass_at_k(5, 2, 2) == pytest.approx(1.0 - math.comb(3, 2) / math.comb(5, 2))
    assert stats.pass_pow_k(5, 2, 2) == pytest.approx(math.comb(2, 2) / math.comb(5, 2))
    assert stats.pass_pow_k(5, 1, 2) == 0.0
    assert stats.pass_at_k(5, 4, 2) == 1.0
    assert stats.pass_at_k(1, 1, 2) is None

    # Jensen's inequality / cluster consistency test:
    # 5 always-pass tasks + 5 always-fail tasks (4 trials each) -> pass@1 = 0.5, pass^2 = 0.5 (NOT 0.25)
    clustered = {f"p{i}": [1, 1, 1, 1] for i in range(5)} | {f"f{i}": [0, 0, 0, 0] for i in range(5)}
    rel_c = stats.reliability_summary(clustered, ks=[1, 2, 4])
    assert rel_c["pass_at_k"]["1"]["rate"] == pytest.approx(0.5)
    assert rel_c["pass_pow_k"]["2"]["rate"] == pytest.approx(0.5)
    assert rel_c["pass_pow_k"]["4"]["rate"] == pytest.approx(0.5)
    assert rel_c["consistency"]["always_pass"] == 5
    assert rel_c["consistency"]["flaky"] == 0
    assert rel_c["consistency"]["always_fail"] == 5

    # 10 flaky 50%-pass tasks (4 trials each: 2 pass, 2 fail) -> pass^2 = C(2,2)/C(4,2) = 1/6 < 0.25
    flaky = {f"t{i}": [1, 1, 0, 0] for i in range(10)}
    rel_f = stats.reliability_summary(flaky, ks=[1, 2, 4])
    assert rel_f["pass_at_k"]["1"]["rate"] == pytest.approx(0.5)
    assert rel_f["pass_pow_k"]["2"]["rate"] == pytest.approx(1.0 / 6.0)
    assert rel_f["pass_at_k"]["2"]["rate"] == pytest.approx(5.0 / 6.0)
    assert rel_f["pass_pow_k"]["4"]["rate"] == pytest.approx(0.0)
    assert rel_f["consistency"]["flaky"] == 10
    assert rel_f["consistency"]["flaky_rate_among_multi_trial"] == pytest.approx(1.0)


def test_reliability_single_trial_warning():
    single = {f"t{i}": [i % 2] for i in range(6)}
    rel = stats.reliability_summary(single)
    assert any("1 trial" in w for w in rel["warnings"])
    assert "1" in rel["pass_at_k"] and "2" not in rel["pass_at_k"]


def test_compare_paired_and_holm_bonferroni():
    # 10 shared tasks where B improves by +0.5 on 8 tasks and ties on 2, plus 1 unmatched task each
    a = {f"t{i}": [0, 0] for i in range(8)} | {"t8": [1, 1], "t9": [0, 0], "only_a": [1]}
    b = {f"t{i}": [1, 0] for i in range(8)} | {"t8": [1, 1], "t9": [0, 0], "only_b": [0]}
    res = stats.compare_paired(a, b, n_boot=1000, seed=42)
    assert res["shared_tasks"] == 10
    assert res["only_a_tasks"] == 1 and res["only_b_tasks"] == 1
    assert res["delta"] == pytest.approx(0.4)
    assert res["delta_ci"][0] > 0.0
    assert res["wins_b"] == 8 and res["wins_a"] == 0 and res["ties"] == 2
    # Exact two-sided sign-flip p-value for 8 unanimous non-zero deltas: 2 / 2^8 = 1/128
    assert res["p_value"] == pytest.approx(2.0 / (2 ** 8))

    adj = stats.holm_bonferroni([0.01, None, 0.04, 0.03])
    assert adj[1] is None
    assert adj[0] == pytest.approx(0.03)
    assert adj[3] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.06)
