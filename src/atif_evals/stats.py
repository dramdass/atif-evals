"""Statistical inference and multi-trial reliability metrics for agent evaluations.

Implements:
- Exact finite-sample Wilson score intervals and chance-adjusted agreement (Youden's J,
  Cohen's kappa, Matthews correlation coefficient).
- Dual-uncertainty Rogan-Gladen correction and optimal calibration allocation following
  Lee et al. (arXiv:2511.21140), propagating both task-clustered evaluation variance and
  human calibration-set TPR/TNR variance with small-sample boundary regularization.
- Unbiased finite-sample combinatorial estimators for pass@k (Chen et al., 2021) and
  pass^k (Yao et al., tau-bench; Rabanser et al., 2026) with task-clustered bootstrap CIs
  and task consistency decomposition.
- Paired task-clustered agent comparison with paired bootstrap CIs, exact/Monte Carlo
  sign-flip permutation tests, and Holm-Bonferroni multiple-testing adjustment.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

Z_95 = 1.959963984540054


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def _is_prob(x: object) -> bool:
    """True iff x is a non-bool finite real number in [0, 1]."""
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= float(x) <= 1.0


def _is_pos_int(x: object) -> bool:
    """True iff x is a non-bool positive integer."""
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _is_nonneg_int(x: object) -> bool:
    """True iff x is a non-bool non-negative integer."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float, float] | None:
    """Exact Wilson score confidence interval for a binomial proportion."""
    if total <= 0 or successes < 0 or successes > total:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = 0.0 if successes == 0 else _clamp01(center - half)
    hi = 1.0 if successes == total else _clamp01(center + half)
    return lo, hi


def youden_j(tpr: float | None, tnr: float | None) -> float | None:
    if tpr is None or tnr is None:
        return None
    return tpr + tnr - 1.0


def cohens_kappa(tp: int, fn: int, tn: int, fp: int) -> float | None:
    """Chance-adjusted binary agreement between scorer verdicts and human labels."""
    n = tp + fn + tn + fp
    if n <= 0:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def mcc(tp: int, fn: int, tn: int, fp: int) -> float | None:
    """Matthews correlation coefficient (balanced even under strong class skew)."""
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq <= 0:
        return None
    return (tp * tn - fp * fn) / math.sqrt(denom_sq)


def clustered_rate_variance(flags_by_task: Mapping[str, Sequence[int | float]]) -> float:
    """Cluster-robust variance of the overall pooled ratio mean over task clusters.

    Uses the standard ratio-estimator / Taylor linearization variance across G task
    clusters (Miller, "Adding Error Bars to Evals"):
        Var(p_hat) = (G / (G - 1)) * sum_g (s_g - p_hat * n_g)^2 / N^2
    Falls back to simple binomial variance p*(1-p)/N when G == 1.
    """
    clusters = [(len(v), float(sum(v))) for v in flags_by_task.values() if v]
    if not clusters:
        return 0.0
    n_total = sum(n for n, _ in clusters)
    if n_total <= 0:
        return 0.0
    p_hat = sum(s for _, s in clusters) / n_total
    g = len(clusters)
    if g < 2:
        # Single cluster: binomial variance floor (avoid false 0 when p_hat in (0, 1)).
        return (p_hat * (1.0 - p_hat)) / n_total
    ss = sum((s - p_hat * n) ** 2 for n, s in clusters)
    var = (g / (g - 1)) * ss / (n_total * n_total)
    # Guard against degenerate zero variance on small all-0 or all-1 samples by keeping
    # the exact empirical cluster variance (callers can also report Wilson/bootstrap).
    return max(0.0, var)


def _widen_degenerate(lo: float, hi: float, m: int, bound: float = 0.0) -> tuple[float, float]:
    """Replace a zero-width bootstrap interval with a Wilson interval on the m tasks.

    When every task has the same mean, resampling tasks can't produce any other value, so the
    bootstrap reports certainty from one task or three. Values lie in [bound, 1].
    """
    if hi - lo > 1e-12 or not bound <= lo <= 1.0:
        return lo, hi
    span = 1.0 - bound
    p, z2 = (lo - bound) / span, Z_95 * Z_95
    mid = (p + z2 / (2 * m)) / (1 + z2 / m)
    half = Z_95 * math.sqrt(p * (1 - p) / m + z2 / (4 * m * m)) / (1 + z2 / m)
    low = 0.0 if p <= 0.0 else _clamp01(mid - half)
    high = 1.0 if p >= 1.0 else _clamp01(mid + half)
    return bound + span * low, bound + span * high


def clustered_bootstrap_ci(
    values_by_task: Mapping[str, Sequence[int | float]],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Task-clustered percentile bootstrap CI for a pooled ratio mean."""
    tasks = sorted(t for t, vals in values_by_task.items() if vals)
    if not tasks:
        return 0.0, 0.0
    totals = [(len(values_by_task[t]), float(sum(values_by_task[t]))) for t in tasks]
    if len(tasks) == 1:
        n, s = totals[0]
        return _widen_degenerate(s / n, s / n, 1)
    rng = random.Random(seed)
    m = len(totals)
    stats = []
    for _ in range(n_boot):
        n_sum = 0
        s_sum = 0.0
        for _ in range(m):
            n, s = totals[rng.randrange(m)]
            n_sum += n
            s_sum += s
        stats.append(s_sum / n_sum)
    stats.sort()
    lo_idx = max(0, min(n_boot - 1, int((alpha / 2.0) * (n_boot - 1))))
    hi_idx = max(0, min(n_boot - 1, int((1.0 - alpha / 2.0) * (n_boot - 1))))
    return _widen_degenerate(stats[lo_idx], stats[hi_idx], m)


def _regularized_rate_variance(rate: float, m: int) -> float:
    """Finite-sample binomial variance with Laplace boundary floor so 5/5 != 0 variance."""
    if not _is_prob(rate):
        raise ValueError(f"rate must be a finite number in [0, 1], got {rate!r}")
    if isinstance(m, bool) or not isinstance(m, int):
        raise ValueError(f"m must be an integer, got {m!r}")
    if m <= 0:
        return 0.25
    r = float(rate)
    emp = (r * (1.0 - r)) / m
    k = r * m
    q_lap = (k + 1.0) / (m + 2.0)
    lap = (q_lap * (1.0 - q_lap)) / (m + 2.0)
    return max(emp, lap)


def rogan_gladen_ci(
    observed: float,
    tpr: float | None,
    tnr: float | None,
    *,
    n_eval: int,
    n_pos: int | None = None,
    n_neg: int | None = None,
    eval_variance: float | None = None,
    z: float = Z_95,
) -> dict | None:
    """Bias-corrected Rogan-Gladen point estimate and dual-uncertainty CI (Lee et al., 2026).

    Propagates both evaluation-set variance (clustered by task when eval_variance is passed)
    and finite human calibration-set variance on TPR (m1 = n_pos) and TNR (m0 = n_neg):

        Var(theta_hat) = (1 / J^2) * [ Var(p_hat)
                                     + theta_hat^2 * Var(q1_hat)
                                     + (1 - theta_hat)^2 * Var(q0_hat) ]

    where J = tpr + tnr - 1 is Youden's J statistic.
    """
    if not _is_prob(observed):
        raise ValueError(f"observed must be a finite number in [0, 1], got {observed!r}")
    if tpr is not None and not _is_prob(tpr):
        raise ValueError(f"tpr must be a finite number in [0, 1], got {tpr!r}")
    if tnr is not None and not _is_prob(tnr):
        raise ValueError(f"tnr must be a finite number in [0, 1], got {tnr!r}")
    if not _is_pos_int(n_eval):
        raise ValueError(f"n_eval must be a positive integer, got {n_eval!r}")
    if n_pos is not None and not _is_nonneg_int(n_pos):
        raise ValueError(f"n_pos must be a non-negative integer, got {n_pos!r}")
    if n_neg is not None and not _is_nonneg_int(n_neg):
        raise ValueError(f"n_neg must be a non-negative integer, got {n_neg!r}")
    if eval_variance is not None:
        if isinstance(eval_variance, bool) or not isinstance(eval_variance, (int, float)):
            raise ValueError(f"eval_variance must be a finite non-negative number, got {eval_variance!r}")
        ev_f = float(eval_variance)
        if not math.isfinite(ev_f) or ev_f < 0.0:
            raise ValueError(f"eval_variance must be a finite non-negative number, got {eval_variance!r}")
    else:
        ev_f = None
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(float(z)) or float(z) <= 0.0:
        raise ValueError(f"z must be a finite positive number, got {z!r}")
    z_f = float(z)

    if tpr is None or tnr is None:
        return None
    if n_pos is not None and n_pos <= 0:
        raise ValueError(f"n_pos must be a positive integer when tpr is provided, got {n_pos!r}")
    if n_neg is not None and n_neg <= 0:
        raise ValueError(f"n_neg must be a positive integer when tnr is provided, got {n_neg!r}")

    obs_f, tpr_f, tnr_f = float(observed), float(tpr), float(tnr)
    j = tpr_f + tnr_f - 1.0
    if j <= 0.0:
        return None
    raw_theta = (obs_f + tnr_f - 1.0) / j
    theta = _clamp01(raw_theta)

    floor = _regularized_rate_variance(obs_f, n_eval)
    if ev_f is None:
        var_eval = floor
    else:
        var_eval = max(0.0, ev_f, floor)

    has_cal_counts = n_pos is not None and n_neg is not None
    if not has_cal_counts:
        se = math.sqrt(var_eval) / j
        return {
            "corrected": theta,
            "ci": (_clamp01(theta - z_f * se), _clamp01(theta + z_f * se)),
            "se": se,
            "youden_j": j,
            "dual_uncertainty": False,
            "variance_share": {"eval": 1.0, "cal_pos": 0.0, "cal_neg": 0.0},
            "optimal_pos_share": None,
        }

    var_q1 = _regularized_rate_variance(tpr_f, n_pos)
    var_q0 = _regularized_rate_variance(tnr_f, n_neg)
    term_eval = var_eval
    term_pos = (theta * theta) * var_q1
    term_neg = ((1.0 - theta) ** 2) * var_q0
    total_num = term_eval + term_pos + term_neg
    total_var = total_num / (j * j)
    se = math.sqrt(max(0.0, total_var))
    if total_num > 0:
        shares = {
            "eval": term_eval / total_num,
            "cal_pos": term_pos / total_num,
            "cal_neg": term_neg / total_num,
        }
    else:
        shares = {"eval": 0.0, "cal_pos": 0.0, "cal_neg": 0.0}

    return {
        "corrected": theta,
        "ci": (_clamp01(theta - z_f * se), _clamp01(theta + z_f * se)),
        "se": se,
        "youden_j": j,
        "dual_uncertainty": True,
        "variance_share": shares,
        "optimal_pos_share": optimal_calibration_pos_share(theta, tpr_f, tnr_f),
    }


def optimal_calibration_pos_share(theta: float, tpr: float, tnr: float) -> float:
    """Lee et al. (2026) variance-minimizing share of human calibration labels to draw from positives.

    Allocating calibration budget proportional to theta * sqrt(q1*(1-q1)) vs
    (1-theta) * sqrt(q0*(1-q0)) minimizes the calibration variance component of the
    Rogan-Gladen estimator. Uses mild smoothing at boundaries (0 or 1) so the ratio
    remains informative.
    """
    if not _is_prob(theta):
        raise ValueError(f"theta must be a finite number in [0, 1], got {theta!r}")
    if not _is_prob(tpr):
        raise ValueError(f"tpr must be a finite number in [0, 1], got {tpr!r}")
    if not _is_prob(tnr):
        raise ValueError(f"tnr must be a finite number in [0, 1], got {tnr!r}")
    t = _clamp01(float(theta))
    q1, q0 = float(tpr), float(tnr)
    s1 = math.sqrt(max(1e-4, q1 * (1.0 - q1)))
    s0 = math.sqrt(max(1e-4, q0 * (1.0 - q0)))
    w1 = t * s1
    w0 = (1.0 - t) * s0
    if w1 + w0 <= 0:
        return 0.5
    return w1 / (w1 + w0)


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Unbiased hypergeometric estimator of pass@k (Chen et al., 2021)."""
    if k <= 0 or n < k or c < 0 or c > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float | None:
    """Unbiased hypergeometric estimator of pass^k (all k independent trials pass)."""
    if k <= 0 or n < k or c < 0 or c > n:
        return None
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def _task_mean_bootstrap_ci(values: Sequence[float], n_boot: int, seed: int, bound: float = 0.0) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return _widen_degenerate(values[0], values[0], 1, bound)
    rng = random.Random(seed)
    m = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return _widen_degenerate(means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))], m, bound)


def reliability_summary(
    passes_by_task: Mapping[str, Sequence[int]],
    ks: Sequence[int] | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Multi-trial reliability profile: pass@k, pass^k, task consistency, and benchmark health.

    Follows Yao et al. (tau-bench), Rabanser et al. (2026) consistency decomposition, and
    Agentic Benchmark Checklist (ABC) reporting diagnostics.
    """
    clean = {t: [1 if x else 0 for x in v] for t, v in sorted(passes_by_task.items()) if v}
    if not clean:
        return {
            "tasks": 0,
            "runs": 0,
            "trials_per_task": {"min": 0, "median": 0.0, "max": 0},
            "pooled_pass_rate": None,
            "pooled_pass_ci": None,
            "macro_pass_rate": None,
            "macro_pass_ci": None,
            "pass_at_k": {},
            "pass_pow_k": {},
            "consistency": {
                "always_pass": 0,
                "flaky": 0,
                "always_fail": 0,
                "single_trial": 0,
                "multi_trial_tasks": 0,
                "flaky_rate_among_multi_trial": None,
            },
            "warnings": ["no runs with verifier outcomes"],
        }

    counts = sorted(len(v) for v in clean.values())
    n_tasks = len(clean)
    n_runs = sum(counts)
    mid = n_tasks // 2
    med = float(counts[mid]) if n_tasks % 2 else (counts[mid - 1] + counts[mid]) / 2.0
    max_n = counts[-1]

    if ks is None:
        ks = [k for k in (1, 2, 3, 5, 10) if k <= max_n]
        if 1 not in ks:
            ks = [1]

    pooled = sum(sum(v) for v in clean.values()) / n_runs
    pooled_ci = clustered_bootstrap_ci(clean, n_boot=n_boot, seed=seed)
    task_means = [sum(v) / len(v) for v in clean.values()]
    macro = sum(task_means) / n_tasks
    macro_ci = _task_mean_bootstrap_ci(task_means, n_boot=n_boot, seed=seed + 1)

    p_at: dict[str, dict] = {}
    p_pow: dict[str, dict] = {}
    for k in sorted(set(k for k in ks if k >= 1)):
        at_vals = []
        pow_vals = []
        for v in clean.values():
            n, c = len(v), sum(v)
            if n >= k:
                a = pass_at_k(n, c, k)
                p = pass_pow_k(n, c, k)
                if a is not None and p is not None:
                    at_vals.append(a)
                    pow_vals.append(p)
        if at_vals:
            p_at[str(k)] = {
                "rate": sum(at_vals) / len(at_vals),
                "ci": _task_mean_bootstrap_ci(at_vals, n_boot=n_boot, seed=seed + 10 + k),
                "eligible_tasks": len(at_vals),
                "total_tasks": n_tasks,
            }
            p_pow[str(k)] = {
                "rate": sum(pow_vals) / len(pow_vals),
                "ci": _task_mean_bootstrap_ci(pow_vals, n_boot=n_boot, seed=seed + 100 + k),
                "eligible_tasks": len(pow_vals),
                "total_tasks": n_tasks,
            }

    always_pass = flaky = always_fail = single_trial = 0
    for v in clean.values():
        if len(v) == 1:
            single_trial += 1
            if v[0] == 1:
                always_pass += 1
            else:
                always_fail += 1
        else:
            c = sum(v)
            if c == len(v):
                always_pass += 1
            elif c == 0:
                always_fail += 1
            else:
                flaky += 1
    multi = n_tasks - single_trial
    flaky_rate = (flaky / multi) if multi > 0 else None

    warnings: list[str] = []
    if multi == 0:
        warnings.append("all tasks have 1 trial; pass^k (k>1) and task flakiness cannot be measured")
    elif single_trial > 0:
        warnings.append(f"{single_trial}/{n_tasks} tasks have only 1 trial; pass^k for k>1 covers only multi-trial tasks")
    if n_tasks < 20:
        warnings.append(f"only {n_tasks} unique tasks; confidence intervals will be wide")
    if always_pass == n_tasks and n_tasks >= 5:
        warnings.append("100% task saturation; benchmark has no headroom for capability comparison")
    elif always_fail == n_tasks and n_tasks >= 5:
        warnings.append("0% task pass rate; verify task solvability and verifier wiring")

    return {
        "tasks": n_tasks,
        "runs": n_runs,
        "trials_per_task": {"min": counts[0], "median": med, "max": max_n},
        "pooled_pass_rate": pooled,
        "pooled_pass_ci": pooled_ci,
        "macro_pass_rate": macro,
        "macro_pass_ci": macro_ci,
        "pass_at_k": p_at,
        "pass_pow_k": p_pow,
        "consistency": {
            "always_pass": always_pass,
            "flaky": flaky,
            "always_fail": always_fail,
            "single_trial": single_trial,
            "multi_trial_tasks": multi,
            "flaky_rate_among_multi_trial": flaky_rate,
        },
        "warnings": warnings,
    }


def _paired_sign_flip_pvalue(deltas: Sequence[float], n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value over task-level deltas.

    Uses exact enumeration over all 2^m sign assignments when m <= 14 (non-zero deltas),
    and deterministic Monte Carlo sign flips with Phipson-Smyth (+1)/(n_perm+1) correction
    for larger m.
    """
    nz = [d for d in deltas if d != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    tol = 1e-12
    if m <= 14:
        total = 1 << m
        extreme = 0
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(nz):
                s += d if (mask & (1 << i)) else -d
            if abs(s) + tol >= obs:
                extreme += 1
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = 0.0
        for d in nz:
            s += d if rng.getrandbits(1) else -d
        if abs(s) + tol >= obs:
            extreme += 1
    return (extreme + 1) / (n_perm + 1)


def compare_paired(
    a_by_task: Mapping[str, Sequence[int | float]],
    b_by_task: Mapping[str, Sequence[int | float]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10_000,
    seed: int = 0,
) -> dict:
    """Compare condition B vs condition A on their exact shared task intersection.

    Computes task-level paired deltas d_t = mean(B_t) - mean(A_t), paired task-clustered
    bootstrap 95% CI, paired sign-flip permutation p-value, and task win/tie/loss counts.
    """
    tasks_a = {t for t, v in a_by_task.items() if v}
    tasks_b = {t for t, v in b_by_task.items() if v}
    shared = sorted(tasks_a & tasks_b)
    only_a = len(tasks_a - tasks_b)
    only_b = len(tasks_b - tasks_a)
    if not shared:
        return {
            "shared_tasks": 0,
            "only_a_tasks": only_a,
            "only_b_tasks": only_b,
            "runs_a": 0,
            "runs_b": 0,
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "delta_ci": None,
            "p_value": None,
            "wins_b": 0,
            "wins_a": 0,
            "ties": 0,
        }

    means_a = [sum(a_by_task[t]) / len(a_by_task[t]) for t in shared]
    means_b = [sum(b_by_task[t]) / len(b_by_task[t]) for t in shared]
    deltas = [mb - ma for ma, mb in zip(means_a, means_b)]
    runs_a = sum(len(a_by_task[t]) for t in shared)
    runs_b = sum(len(b_by_task[t]) for t in shared)

    mean_a = sum(means_a) / len(shared)
    mean_b = sum(means_b) / len(shared)
    delta = mean_b - mean_a
    delta_ci = _task_mean_bootstrap_ci(deltas, n_boot=n_boot, seed=seed, bound=-1.0)
    p_value = _paired_sign_flip_pvalue(deltas, n_perm=n_perm, seed=seed + 1)
    eps = 1e-12
    wins_b = sum(1 for d in deltas if d > eps)
    wins_a = sum(1 for d in deltas if d < -eps)
    ties = len(deltas) - wins_b - wins_a

    return {
        "shared_tasks": len(shared),
        "only_a_tasks": only_a,
        "only_b_tasks": only_b,
        "runs_a": runs_a,
        "runs_b": runs_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "delta_ci": delta_ci,
        "p_value": p_value,
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
    }


def holm_bonferroni(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values preserving None entries."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out
