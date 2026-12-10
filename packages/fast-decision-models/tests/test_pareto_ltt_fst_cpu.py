"""Pure-CPU tests for Theorem T3B-1 Part A (`pareto_ltt_fst`, crossover router, `calibrate_cascade_fwer`, fail-closed cascade)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

import fast_decision_models as fdm
import fast_decision_models.calibration as fdm_cal
from fast_decision_models.calibration import (
    CascadeCalibrationResult,
    DecisionCascadeScorer,
    ExactBinomialPValueTable,
    _binom_cdf_stdlib,
    _clopper_pearson_upper,
    calibrate_cascade_fwer,
    clopper_pearson_upper,
    compute_cascade_crossover_law,
    evaluate_cascade_grid,
    evaluate_cascade_single,
    exact_binom_cdf,
    mtp_bonferroni,
    mtp_cyclic_fallback,
    mtp_fixed_sequence,
    mtp_weighted_holm,
    pareto_ltt_fst,
    select_cascade_calibration_route,
    verify_binomial_table_parity,
)
import fast_shared.conformal_ltt as shared_ltt


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _normal_quantile(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * math.erfc(-mid / math.sqrt(2.0))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sample_sharp_null_corr(
    n: int,
    rng: np.random.Generator,
    *,
    r_target: float,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact global null: true conditional risk == r_target + 1e-4 EVERYWHERE with rho=0.7 error correlation."""
    q_thresh = _normal_quantile(r_target + 1e-4)
    g_sc = rng.normal(0.0, 1.0, size=n)
    s1 = _sigmoid(0.8 * g_sc + 0.6 * rng.normal(size=n))
    s2 = _sigmoid(0.8 * g_sc + 0.6 * rng.normal(size=n))
    s3 = _sigmoid(0.8 * g_sc + 0.6 * rng.normal(size=n))
    rho = 0.7
    u_c = rng.normal(0.0, 1.0, size=n)
    ok1 = (math.sqrt(rho) * u_c + math.sqrt(1.0 - rho) * rng.normal(size=n)) > q_thresh
    ok2 = (math.sqrt(rho) * u_c + math.sqrt(1.0 - rho) * rng.normal(size=n)) > q_thresh
    ok3 = (math.sqrt(rho) * u_c + math.sqrt(1.0 - rho) * rng.normal(size=n)) > q_thresh
    return (s1, s2, s3), (ok1, ok2, ok3)


def _sample_adv_non_monotone(
    n: int,
    rng: np.random.Generator,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Adversarial non-monotone trap regime with negatively correlated Stage 1/2 signals."""
    z = rng.normal(0.0, 1.0, size=n)
    s1 = _sigmoid(0.9 * z + 0.6 * rng.normal(size=n))
    s2 = _sigmoid(-0.7 * z + 0.7 * rng.normal(size=n))
    s3 = _sigmoid(0.2 * z + 0.9 * rng.normal(size=n))
    trap = (s1 >= 0.62) & (s1 <= 0.80)
    p_err1 = np.where(trap, 0.24, _sigmoid(0.9 - 4.6 * s1))
    p_err2 = np.clip(0.115 - 0.075 * np.maximum(0.0, s2 - 0.55) / 0.45, 0.04, 0.22)
    p_err3 = np.clip(0.108 - 0.088 * np.maximum(0.0, s3 - 0.45) / 0.55, 0.02, 0.20)
    ok1 = rng.random(n) >= p_err1
    ok2 = rng.random(n) >= p_err2
    ok3 = rng.random(n) >= p_err3
    return (s1, s2, s3), (ok1, ok2, ok3)


def test_zero_duplicated_ltt_core_and_top_level_exports() -> None:
    """`fast_decision_models.calibration` & package root must re-export canonical `fast_shared.conformal_ltt`."""
    for sym in (
        "pareto_ltt_fst",
        "select_cascade_calibration_route",
        "compute_cascade_crossover_law",
        "calibrate_cascade_fwer",
        "mtp_fixed_sequence",
        "mtp_weighted_holm",
        "mtp_bonferroni",
        "verify_binomial_table_parity",
        "CascadeCalibrationResult",
        "CrossoverLawDiagnostics",
    ):
        assert getattr(fdm_cal, sym) is getattr(shared_ltt, sym)
        assert getattr(fdm, sym) is getattr(shared_ltt, sym)


def test_binomial_table_parity_with_stdlib() -> None:
    """Verify exact Clopper-Pearson binomial CDF & UCB parity to < 1e-12 with zero NaN/warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        receipt = verify_binomial_table_parity(
            n_max=200,
            r0_values=(0.0, 0.05, 0.10, 0.50, 1.0),
            reference_cdf=_binom_cdf_stdlib,
        )
    assert not caught, f"Unexpected warnings during binomial parity check: {caught}"
    assert receipt["passed"] is True
    assert receipt["max_abs_diff"] < 1e-12
    assert receipt["clopper_pearson_bracket_ok"] is True
    assert receipt["checked_pairs"] >= 400

    # Verify zero-sample fail-closed p-value == 1.0 and scalar/vec exact agreement
    tbl = ExactBinomialPValueTable(200, 0.05)
    assert tbl.pvalue_scalar(0, 0) == 1.0
    assert exact_binom_cdf(0, 0, 0.05) == 1.0
    k_vec = np.array([0, 0, 1, 2, 5, 59], dtype=np.int64)
    m_vec = np.array([0, 59, 59, 59, 59, 59], dtype=np.int64)
    p_vec = tbl.pvalue_vec(k_vec, m_vec)
    for idx in range(len(k_vec)):
        assert p_vec[idx] == pytest.approx(tbl.pvalue_scalar(int(k_vec[idx]), int(m_vec[idx])), abs=1e-15)
    assert p_vec[0] == 1.0
    assert p_vec[1] <= 0.05  # exact zero-error floor m=59 at r0=0.05, alpha=0.05

    # Exact Clopper-Pearson UCB parity with calibration._clopper_pearson_upper
    for delta in (0.01, 0.05, 0.10):
        for m in (1, 12, 59, 120):
            for k in (0, 1, min(3, m), m):
                a = clopper_pearson_upper(k, m, delta)
                b = _clopper_pearson_upper(k, m, delta)
                assert abs(a - b) < 1e-12


def test_pre_data_routing_precedence_and_feasibility_diagnostics() -> None:
    """Verify all 5 routing branches, M <= M_crit BEFORE r_s1 precedence, and feasible/min_n_required."""
    # Branch 1: external dev proxy always routes to pareto_ltt_fst regardless of M or r_s1
    r_dev = select_cascade_calibration_route(
        n_total=60, grid_size_total=1, r_e2e=0.05, r_s1=0.06, has_dev_proxy=True
    )
    assert r_dev.route == "pareto_ltt_fst"
    assert r_dev.reason == "external_dev_proxy_zero_split_tax"
    assert r_dev.min_n_required == 59  # m_fst_min0 at r=0.05, alpha=0.05
    assert r_dev.feasible is True

    r_dev_infeas = select_cascade_calibration_route(
        n_total=40, grid_size_total=256, r_e2e=0.05, has_dev_proxy=True
    )
    assert r_dev_infeas.min_n_required == 59
    assert r_dev_infeas.feasible is False

    # Branch 2: M <= M_crit_kl_fst checked BEFORE r_s1 (tiny multi-risk grids never waste 25% split!)
    r_tiny = select_cascade_calibration_route(n_total=200, grid_size_total=1, r_e2e=0.10, r_s1=0.06)
    assert r_tiny.route == "grid_holm"
    assert r_tiny.reason == "tiny_grid_below_m_crit_kl"
    r_tiny2 = select_cascade_calibration_route(n_total=200, grid_size_total=2, r_e2e=0.10, r_s1=0.06)
    assert r_tiny2.route == "grid_holm"

    # Branch 3: multi-risk Berger IUT when M > M_crit_kl_fst
    r_iut = select_cascade_calibration_route(n_total=200, grid_size_total=10, r_e2e=0.10, r_s1=0.06)
    assert r_iut.route == "pareto_ltt_fst"
    assert r_iut.reason == "multi_risk_iut_stage1_subpool"

    # Branch 4: small single pool in [n_grid_viable, n_crit_design] -> grid_holm
    diag_loose = compute_cascade_crossover_law(96, 1000, alpha=0.05, design_frac=0.25, r_min=0.20)
    assert diag_loose.n_grid_viable <= 96 <= diag_loose.n_crit_design
    r_mid = select_cascade_calibration_route(n_total=96, grid_size_total=1000, r_e2e=0.20)
    assert r_mid.route == "grid_holm"
    assert r_mid.reason == "small_pool_loose_risk_grid_holm_viable"
    assert r_mid.min_n_required == diag_loose.m_grid_min0
    assert r_mid.feasible is True

    # Branch 5a: below grid_holm viability wall -> pareto_ltt_fst
    r_small = select_cascade_calibration_route(n_total=120, grid_size_total=256, r_e2e=0.05)
    assert r_small.route == "pareto_ltt_fst"
    assert r_small.reason == "below_grid_holm_viability_wall"
    assert r_small.diagnostics.m_grid_min0 == 167
    assert r_small.diagnostics.m_fst_min0 == 59
    assert r_small.diagnostics.n_fst_min0 == 79
    assert r_small.min_n_required == 79
    assert r_small.feasible is True

    # Branch 5b: above n_crit_design -> pareto_ltt_fst
    r_large = select_cascade_calibration_route(n_total=600, grid_size_total=1000, r_e2e=0.10)
    assert r_large.route == "pareto_ltt_fst"
    assert r_large.reason == "above_n_crit_design_fst_dominates"


def test_mtp_strict_boundary_and_zero_holm_drift() -> None:
    """Verify strict `<=` boundaries (no +1e-15 slack) and zero reverse-suffix Holm drift at L=1000."""
    p_exact = np.array([0.05], dtype=np.float64)
    p_above = np.array([0.05 + 5e-16], dtype=np.float64)
    for fn in (mtp_fixed_sequence, mtp_bonferroni, mtp_weighted_holm, mtp_cyclic_fallback):
        assert bool(fn(p_exact, 0.05)[0]) is True
        assert bool(fn(p_above, 0.05)[0]) is False

    # Hostile skewed weights + uniform weights at L=1000: zero upward drift on step 1000
    p_1000 = np.full(1000, 1e-6, dtype=np.float64)
    p_1000[-1] = 0.05 + 1e-15
    w_unif = np.full(1000, 1.0 / 1000.0, dtype=np.float64)
    w_skew = np.ones(1000, dtype=np.float64)
    w_skew[0] = 1e12
    assert int(np.sum(mtp_weighted_holm(p_1000, 0.05, weights=None))) == 999
    assert int(np.sum(mtp_weighted_holm(p_1000, 0.05, weights=w_unif))) == 999
    assert int(np.sum(mtp_weighted_holm(p_1000, 0.05, weights=w_skew))) == 999
    p_1000[-1] = 0.05
    assert int(np.sum(mtp_weighted_holm(p_1000, 0.05, weights=w_skew))) == 1000

    # Invalid weights rejected
    for bad_w in (np.array([-1.0, 2.0]), np.array([0.0, 0.0]), np.array([np.nan, 1.0]), np.array([1.0])):
        with pytest.raises(ValueError):
            mtp_weighted_holm(np.array([0.01, 0.02]), 0.05, weights=bad_w)


def test_500_trial_monte_carlo_fwer_sharp_null_and_non_monotone() -> None:
    """500-trial MC FWER audit (<= alpha + 2*SE) across sharp global null (both routes + fallback) and non-monotone regime."""
    alpha = 0.05
    n_trials = 500
    se = math.sqrt(alpha * (1.0 - alpha) / float(n_trials))
    fwer_cap = alpha + 2.0 * se  # 0.05 + 0.0195 = 0.0695

    grid_s = (
        np.linspace(0.35, 0.90, 5),
        np.linspace(0.35, 0.90, 5),
        np.linspace(0.35, 0.90, 4),
    )

    # 1. Exact analytical sharp global null (every certification is provably a false rejection)
    rng_fst = np.random.default_rng(202612101)
    fp_fst = 0
    for t in range(n_trials):
        sc, ok = _sample_sharp_null_corr(400, rng_fst, r_target=0.10)
        res = calibrate_cascade_fwer(sc, ok, grid_s, r_e2e=0.10, alpha=alpha, split_seed=1000 + t)
        assert res.executed_branch == "pareto_ltt_fst_split"
        if res.certified:
            fp_fst += 1
    assert (fp_fst / float(n_trials)) <= fwer_cap

    rng_holm = np.random.default_rng(202612102)
    fp_holm = 0
    for _ in range(n_trials):
        sc, ok = _sample_sharp_null_corr(96, rng_holm, r_target=0.20)
        res = calibrate_cascade_fwer(sc, ok, grid_s, r_e2e=0.20, alpha=alpha)
        assert res.executed_branch == "grid_holm"
        if res.certified:
            fp_holm += 1
    assert (fp_holm / float(n_trials)) <= fwer_cap

    rng_fb = np.random.default_rng(202612103)
    fp_fb = 0
    for t in range(n_trials):
        sc, ok = _sample_sharp_null_corr(400, rng_fb, r_target=0.10)
        res = calibrate_cascade_fwer(
            sc, ok, grid_s, r_e2e=0.10, alpha=alpha, routing="alpha_split_fallback", split_seed=2000 + t
        )
        if res.certified:
            fp_fb += 1
    assert (fp_fb / float(n_trials)) <= fwer_cap

    # 2. Adversarial non-monotone boundary regime (oracle risk via 150K MC draw)
    rng_oracle = np.random.default_rng(202612104)
    sc_pop, ok_pop = _sample_adv_non_monotone(150_000, rng_oracle)
    pop_stats = evaluate_cascade_grid(sc_pop, ok_pop, grid_s)
    pop_risk = np.where(pop_stats["n_ans"] > 0, pop_stats["n_err"] / np.maximum(pop_stats["n_ans"], 1), 0.0)
    tuple_list = [(float(t1), float(t2), float(t3)) for t1 in grid_s[0] for t2 in grid_s[1] for t3 in grid_s[2]]
    tau_to_risk = {tau: float(pop_risk[idx]) for idx, tau in enumerate(tuple_list)}

    rng_adv = np.random.default_rng(202612105)
    fp_adv = 0
    cert_adv = 0
    for t in range(n_trials):
        sc, ok = _sample_adv_non_monotone(400, rng_adv)
        res = calibrate_cascade_fwer(sc, ok, grid_s, r_e2e=0.10, alpha=alpha, split_seed=3000 + t)
        if res.certified:
            cert_adv += 1
            assert res.thresholds is not None
            if tau_to_risk[res.thresholds] > 0.10 + 2e-3:
                fp_adv += 1
    assert cert_adv > 0
    assert (fp_adv / float(n_trials)) <= fwer_cap


def test_multi_risk_iut_and_dev_proxy_full_cal_pool() -> None:
    """Verify Berger IUT multi-risk control (zero n_ans1 fails closed) and full cal pool under dev_proxy."""
    rng = np.random.default_rng(777)
    n_cal, n_dev = 320, 120

    def _draw(n: int):
        s1 = rng.uniform(0.0, 1.0, size=n)
        s2 = rng.uniform(0.0, 1.0, size=n)
        s3 = rng.uniform(0.0, 1.0, size=n)
        ok1 = rng.random(n) >= _sigmoid(0.2 - 6.0 * s1)
        ok2 = rng.random(n) >= _sigmoid(-0.2 - 6.0 * s2)
        ok3 = rng.random(n) >= _sigmoid(-0.8 - 6.0 * s3)
        return (s1, s2, s3), (ok1, ok2, ok3)

    dev_s, dev_ok = _draw(n_dev)
    cal_s, cal_ok = _draw(n_cal)
    grids = (np.linspace(0.45, 0.90, 6), np.linspace(0.45, 0.90, 6), np.linspace(0.45, 0.90, 4))

    res = calibrate_cascade_fwer(
        cal_s,
        cal_ok,
        grids,
        r_e2e=0.10,
        r_s1=0.08,
        alpha=0.05,
        dev_proxy_scores=dev_s,
        dev_proxy_correct=dev_ok,
        dev_proxy_ids=[f"dev_{i}" for i in range(n_dev)],
        cal_ids=[f"cal_{i}" for i in range(n_cal)],
    )
    assert res.executed_branch == "pareto_ltt_fst_devproxy"
    assert res.n_design_used == n_dev
    assert res.n_cal_used == n_cal
    assert res.certified is True
    assert res.thresholds is not None
    assert res.cal_summary is not None
    assert res.error_ucb is not None and res.error_ucb <= 0.10 + 1e-12
    assert res.stage1_error_ucb is not None and res.stage1_error_ucb <= 0.08 + 1e-12

    # Compare against Grid-Holm on the same cal pool (dev-proxy FST achieves >= Grid-Holm EOT)
    cal_stats = evaluate_cascade_grid(cal_s, cal_ok, grids)
    p_e2e = ExactBinomialPValueTable(n_cal, 0.10).pvalue_vec(cal_stats["n_err"], cal_stats["n_ans"])
    p_s1 = ExactBinomialPValueTable(n_cal, 0.08).pvalue_vec(cal_stats["n_err1"], cal_stats["n_ans1"])
    holm_rej = mtp_weighted_holm(np.maximum(p_e2e, p_s1), 0.05)
    holm_best_eot = float(np.max(cal_stats["eot"][holm_rej])) if bool(np.any(holm_rej)) else 0.0
    assert res.cal_summary["eot"] >= holm_best_eot - 1e-12

    # When tau1 = +inf, n_ans1 == 0 everywhere -> IUT with r_s1 MUST refuse to certify (p_s1 = 1.0)
    res_no_s1 = calibrate_cascade_fwer(
        cal_s,
        cal_ok,
        (np.array([math.inf]), np.array([0.5]), np.array([0.5])),
        r_e2e=0.10,
        r_s1=0.08,
        alpha=0.05,
    )
    assert res_no_s1.certified is False
    assert res_no_s1.thresholds is None


def test_strict_rejection_of_leaky_splits_and_invalid_inputs() -> None:
    """Reject overlapping dev/cal IDs, aliased/shared-memory arrays, copied splits, NaN/Inf, and N < 2."""
    rng = np.random.default_rng(1234)
    s1, s2, s3 = rng.uniform(0, 1, 100), rng.uniform(0, 1, 100), rng.uniform(0, 1, 100)
    ok1, ok2, ok3 = rng.random(100) > 0.05, rng.random(100) > 0.05, rng.random(100) > 0.05
    grids = (np.array([0.4, 0.7]), np.array([0.4, 0.7]), np.array([0.4, 0.7]))

    # 1. Exact same array object passed as dev_proxy and cal
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_cascade_fwer(
            (s1, s2, s3), (ok1, ok2, ok3), grids,
            dev_proxy_scores=(s1, s2, s3), dev_proxy_correct=(ok1, ok2, ok3),
        )

    # 2. Overlapping NumPy slices (`shares_memory`)
    with pytest.raises(ValueError, match="memory|disjoint"):
        calibrate_cascade_fwer(
            (s1[40:], s2[40:], s3[40:]), (ok1[40:], ok2[40:], ok3[40:]), grids,
            dev_proxy_scores=(s1[:60], s2[:60], s3[:60]),
            dev_proxy_correct=(ok1[:60], ok2[:60], ok3[:60]),
        )

    # 3. Bit-for-bit copied splits without IDs
    with pytest.raises(ValueError, match="identical|disjoint"):
        calibrate_cascade_fwer(
            (s1, s2, s3), (ok1, ok2, ok3), grids,
            dev_proxy_scores=(s1.copy(), s2.copy(), s3.copy()),
            dev_proxy_correct=(ok1.copy(), ok2.copy(), ok3.copy()),
        )

    # 4. Overlapping sample IDs even on distinct arrays
    d_s = (rng.uniform(0, 1, 40), rng.uniform(0, 1, 40), rng.uniform(0, 1, 40))
    d_ok = (np.ones(40, dtype=bool), np.ones(40, dtype=bool), np.ones(40, dtype=bool))
    with pytest.raises(ValueError, match="overlapping"):
        calibrate_cascade_fwer(
            (s1, s2, s3), (ok1, ok2, ok3), grids,
            dev_proxy_scores=d_s, dev_proxy_correct=d_ok,
            dev_proxy_ids=[f"id_{i}" for i in range(40)],
            cal_ids=[f"id_{i}" for i in range(35, 135)],
        )

    # 5. Direct `pareto_ltt_fst` rejects aliased or bit-for-bit copied p-value vectors
    p_cal = np.linspace(0.001, 0.9, 20)
    u_cal = np.linspace(0.1, 0.95, 20)
    with pytest.raises(ValueError, match="disjoint"):
        pareto_ltt_fst(p_cal, u_cal, p_cal, u_cal, alpha=0.05)
    with pytest.raises(ValueError, match="identical|disjoint"):
        pareto_ltt_fst(p_cal.copy(), u_cal.copy(), p_cal, u_cal, alpha=0.05)

    # 6. NaN / Inf scores, N < 2, invalid alpha/r_e2e/routing
    s1_nan = s1.copy()
    s1_nan[5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        calibrate_cascade_fwer((s1_nan, s2, s3), (ok1, ok2, ok3), grids)

    s1_inf = s1.copy()
    s1_inf[5] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        calibrate_cascade_fwer((s1_inf, s2, s3), (ok1, ok2, ok3), grids)

    with pytest.raises(ValueError, match="N >= 2"):
        calibrate_cascade_fwer(
            (np.array([0.9]), np.array([0.9]), np.array([0.9])),
            (np.array([True]), np.array([True]), np.array([True])),
            grids,
        )

    with pytest.raises(ValueError, match="Unsupported routing"):
        calibrate_cascade_fwer((s1, s2, s3), (ok1, ok2, ok3), grids, routing="bad_mode")


def test_unbounded_log_odds_and_fail_closed_decision_cascade_scorer() -> None:
    """Verify +/-inf sentinels on unbounded log-odds scores and fail-closed DecisionCascadeScorer abstention."""
    rng = np.random.default_rng(999)
    n = 160
    # Unbounded log-odds scores in [-10, +10]
    s1 = rng.uniform(-10.0, 10.0, size=n)
    s2 = rng.uniform(-10.0, 10.0, size=n)
    s3 = np.zeros(n, dtype=np.float64)
    ok1 = rng.random(n) >= _sigmoid(-1.2 * s1)
    ok2 = rng.random(n) >= _sigmoid(-1.5 * s2)
    ok3 = np.zeros(n, dtype=bool)

    # Canonical 2-stage with Stage-2 abstention (`grid_t3 = [math.inf]`)
    res_2s = calibrate_cascade_fwer(
        (s1, s2, s3),
        (ok1, ok2, ok3),
        (np.array([2.0, 4.0, 6.0]), np.array([1.0, 3.0, 5.0]), np.array([math.inf])),
        r_e2e=0.10,
        alpha=0.05,
        stage_costs=(1.0, 4.0, 0.0),
    )
    assert res_2s.certified is True
    assert res_2s.thresholds is not None
    assert math.isinf(res_2s.thresholds[2]) and res_2s.thresholds[2] > 0.0
    # Check evaluate_cascade_single matches grid evaluation
    ev = evaluate_cascade_single((s1, s2, s3), (ok1, ok2, ok3), res_2s.thresholds, stage_costs=(1.0, 4.0, 0.0))
    assert ev["n_ans3"] == 0.0

    # Dummy backends for DecisionCascadeScorer fail-closed binary + multiclass tests
    class _DummyPrimary:
        def encode_item(self, st, qdef, on_truncate="ignore"):
            return st

        def score_noul_batch(self, encs):
            return [0.55, 0.92, 0.60]

        def score_choice_batch(self, encs):
            return [[0.55, 0.45], [0.92, 0.08], [0.60, 0.40]]

    class _DummyTier:
        def __init__(self, p_val: float):
            self.p_val = p_val

        def score_multi_states(self, pairs, batch_docs=8):
            return [([[1.0 - self.p_val, self.p_val]],) for _ in pairs]

    class _DummyChoiceTier:
        def __init__(self, probs: list[float]):
            self.probs = probs

        def score_multi_states(self, pairs, batch_docs=8):
            return [([self.probs],) for _ in pairs]

    uncertified = CascadeCalibrationResult(
        certified=False,
        thresholds=None,
        route="pareto_ltt_fst",
        route_reason="below_grid_holm_viability_wall",
        routing_mode="pre_data",
        executed_branch="pareto_ltt_fst_split",
        n_certified_set=0,
        frontier_size=4,
        n_design_used=10,
        n_cal_used=30,
        alpha_spent_grid=0.0,
        alpha_spent_fst=0.05,
        diagnostics=compute_cascade_crossover_law(40, 256, r_min=0.05),
        feasible=False,
        min_n_required=79,
    )

    # 3-tier multiclass + binary fail-closed on uncertified result (100% abstention!)
    mc_3 = DecisionCascadeScorer(
        _DummyPrimary(),
        escalation=_DummyChoiceTier([0.75, 0.25]),
        tertiary=_DummyChoiceTier([0.80, 0.20]),
    )
    with pytest.raises(RuntimeError, match="refusing to deploy"):
        mc_3.apply_cascade_calibration(uncertified, mode="multiclass", strict=True)
    mc_3.apply_cascade_calibration(uncertified, mode="multiclass", strict=False)
    assert mc_3.stage3_abstain_threshold == math.inf
    out_mc = mc_3.score_multiclass_cascade(["a", "b", "c"], {"options": ["x", "y"]})
    assert out_mc["abstained_indices"] == [0, 1, 2]
    assert out_mc["tertiary_escalated_indices"] == [0, 1, 2]

    bin_3 = DecisionCascadeScorer(
        _DummyPrimary(),
        escalation=_DummyTier(0.75),
        tertiary=_DummyTier(0.85),
    )
    bin_3.apply_cascade_calibration(uncertified, mode="binary", strict=False)
    assert bin_3.stage3_abstain_threshold == math.inf
    assert bin_3.binary_uncertainty_margin == math.inf
    assert bin_3.binary_tertiary_margin == math.inf
    out_bin = bin_3.score_binary_cascade(["a", "b", "c"], {"id": "q"})
    assert out_bin["abstained_indices"] == [0, 1, 2]
    assert out_bin["tertiary_escalated_indices"] == [0, 1, 2]

    # 2-tier binary certified with Stage-2 abstention: tau1=0.30, tau2=0.30, tau3=+inf
    cert_2tier = CascadeCalibrationResult(
        certified=True,
        thresholds=(0.30, 0.30, math.inf),
        route="pareto_ltt_fst",
        route_reason="external_dev_proxy_zero_split_tax",
        routing_mode="pre_data",
        executed_branch="pareto_ltt_fst_devproxy",
        n_certified_set=1,
        frontier_size=2,
        n_design_used=20,
        n_cal_used=100,
        alpha_spent_grid=0.0,
        alpha_spent_fst=0.05,
        diagnostics=compute_cascade_crossover_law(100, 16, r_min=0.10),
    )
    bin_2 = DecisionCascadeScorer(_DummyPrimary(), escalation=_DummyTier(0.70))  # |0.70 - 0.5| = 0.20 < 0.30
    bin_2.apply_cascade_calibration(cert_2tier, mode="binary")
    out_bin2 = bin_2.score_binary_cascade(["a", "b", "c"], {"id": "q"})
    # Item 1 has primary p=0.92 (margin 0.42 >= 0.30 -> stays on primary, NOT abstained);
    # Items 0 and 2 escalate to Stage 2 (margin 0.20 < 0.30 -> abstained!)
    assert out_bin2["escalated_indices"] == [0, 2]
    assert out_bin2["abstained_indices"] == [0, 2]


def test_zero_mlx_imports_under_meta_path_blocker() -> None:
    """Verify `fast_shared.conformal_ltt` and `fast_decision_models.calibration` import ZERO `mlx`."""
    repo_root = Path(__file__).resolve().parents[3]
    shared_src = repo_root / "packages" / "fast-shared" / "src"
    fdm_src = repo_root / "packages" / "fast-decision-models" / "src"
    code = (
        "import sys\n"
        "class _BlockMLX:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'mlx' or fullname.startswith('mlx.'):\n"
        "            raise ImportError('mlx blocked by test')\n"
        "sys.meta_path.insert(0, _BlockMLX())\n"
        f"sys.path.insert(0, {str(shared_src)!r})\n"
        f"sys.path.insert(0, {str(fdm_src)!r})\n"
        "import fast_decision_models.calibration as cal\n"
        "assert 'numpy' not in sys.modules, 'calibration.py eagerly imported numpy!'\n"
        "fn = cal.calibrate_cascade_fwer\n"
        "assert fn is cal.calibrate_cascade_fwer\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "print('ZERO_MLX_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "ZERO_MLX_OK"


def test_blind_review_regressions_p1_and_p2() -> None:
    """Regression coverage for all P1 and P2 blind-review edge cases."""
    # P1-1: Disjoint dev & cal with identical histograms (shuffled order) + explicit disjoint IDs MUST succeed!
    rng = np.random.default_rng(2026)
    base_s1 = rng.uniform(0.6, 0.99, size=80)
    base_s2 = rng.uniform(0.6, 0.99, size=80)
    base_s3 = rng.uniform(0.6, 0.99, size=80)
    base_ok = np.ones(80, dtype=bool)
    perm = rng.permutation(80)
    res_hist = calibrate_cascade_fwer(
        (base_s1, base_s2, base_s3),
        (base_ok, base_ok, base_ok),
        (np.array([0.7, 0.85]), np.array([0.7, 0.85]), np.array([0.7, 0.85])),
        r_e2e=0.10,
        alpha=0.05,
        dev_proxy_scores=(base_s1[perm], base_s2[perm], base_s3[perm]),
        dev_proxy_correct=(base_ok[perm], base_ok[perm], base_ok[perm]),
        dev_proxy_ids=[f"d_{i}" for i in range(80)],
        cal_ids=[f"c_{i}" for i in range(80)],
    )
    assert res_hist.certified is True

    # P1-2: Intra-split duplicate IDs rejected in single-pool AND two-split modes
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_cascade_fwer(
            (base_s1, base_s2, base_s3),
            (base_ok, base_ok, base_ok),
            (np.array([0.7]), np.array([0.7]), np.array([0.7])),
            cal_ids=["dup"] * 80,
        )
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_cascade_fwer(
            (base_s1, base_s2, base_s3),
            (base_ok, base_ok, base_ok),
            (np.array([0.7]), np.array([0.7]), np.array([0.7])),
            dev_proxy_scores=(base_s1[perm], base_s2[perm], base_s3[perm]),
            dev_proxy_correct=(base_ok[perm], base_ok[perm], base_ok[perm]),
            dev_proxy_ids=["dup"] * 80,
            cal_ids=[f"c_{i}" for i in range(80)],
        )

    # P1-3: DecisionCascadeScorer all 4 topologies + tier-mismatch ValueError + P2-5 NaN fail-closed
    class _PrimNan:
        def encode_item(self, st, qdef, on_truncate="ignore"):
            return st

        def score_noul_batch(self, encs):
            return [0.90, 0.55, float("nan")]

        def score_choice_batch(self, encs):
            return [[0.85, 0.15], [0.65, 0.35], [0.75, 0.25]]

    class _TierBin:
        def __init__(self, p: float):
            self.p = p

        def score_multi_states(self, pairs, batch_docs=8):
            return [([[1.0 - self.p, self.p]],) for _ in pairs]

    class _TierMc:
        def __init__(self, probs: list[float]):
            self.probs = probs

        def score_multi_states(self, pairs, batch_docs=8):
            return [([self.probs],) for _ in pairs]

    diag_small = compute_cascade_crossover_law(100, 16, r_min=0.10)
    cert_3tier = CascadeCalibrationResult(
        certified=True, thresholds=(0.80, 0.70, 0.60), route="pareto_ltt_fst", route_reason="r",
        routing_mode="pre_data", executed_branch="pareto_ltt_fst_split", n_certified_set=1,
        frontier_size=2, n_design_used=25, n_cal_used=75, alpha_spent_grid=0.0, alpha_spent_fst=0.05,
        diagnostics=diag_small,
    )
    cert_2tier = CascadeCalibrationResult(
        certified=True, thresholds=(0.80, 0.70, math.inf), route="pareto_ltt_fst", route_reason="r",
        routing_mode="pre_data", executed_branch="pareto_ltt_fst_split", n_certified_set=1,
        frontier_size=2, n_design_used=25, n_cal_used=75, alpha_spent_grid=0.0, alpha_spent_fst=0.05,
        diagnostics=diag_small,
    )
    cert_1tier = CascadeCalibrationResult(
        certified=True, thresholds=(0.80, math.inf, math.inf), route="pareto_ltt_fst", route_reason="r",
        routing_mode="pre_data", executed_branch="pareto_ltt_fst_split", n_certified_set=1,
        frontier_size=2, n_design_used=25, n_cal_used=75, alpha_spent_grid=0.0, alpha_spent_fst=0.05,
        diagnostics=diag_small,
    )

    # Tier mismatches must raise ValueError instead of silently weakening FWER
    with pytest.raises(ValueError, match="2-tier"):
        DecisionCascadeScorer(_PrimNan(), escalation=_TierMc([0.65, 0.35])).apply_cascade_calibration(cert_3tier)
    with pytest.raises(ValueError, match="2-tier"):
        DecisionCascadeScorer(_PrimNan(), tertiary=_TierMc([0.65, 0.35])).apply_cascade_calibration(cert_3tier)
    with pytest.raises(ValueError, match="1-tier"):
        DecisionCascadeScorer(_PrimNan()).apply_cascade_calibration(cert_2tier)

    # (primary, tertiary) 2-tier scorer: tau1=0.80 compares Stage 1 via tertiary_threshold; tau2=0.70 abstains Stage 2!
    sc_pt = DecisionCascadeScorer(_PrimNan(), tertiary=_TierMc([0.65, 0.35]))
    sc_pt.apply_cascade_calibration(cert_2tier, mode="multiclass")
    assert sc_pt.tertiary_threshold == 0.80
    assert sc_pt.stage3_abstain_threshold == 0.70
    out_pt = sc_pt.score_multiclass_cascade(["a", "b", "c"], {"options": ["x", "y"]})
    # Item 0 has s1=0.85 >= 0.80 (stays primary, answered); items 1, 2 (0.65, 0.75 < 0.80) go to tertiary (0.65 < 0.70 -> abstain!)
    assert out_pt["tertiary_escalated_indices"] == [1, 2]
    assert out_pt["abstained_indices"] == [1, 2]

    # 1-tier scorer certified with (0.80, +inf, +inf)
    sc_1 = DecisionCascadeScorer(_PrimNan())
    sc_1.apply_cascade_calibration(cert_1tier, mode="multiclass")
    out_1 = sc_1.score_multiclass_cascade(["a", "b", "c"], {"options": ["x", "y"]})
    assert out_1["abstained_indices"] == [1, 2]

    # P2-5: Binary NaN probability MUST escalate and abstain (fail-closed)
    sc_bin_nan = DecisionCascadeScorer(_PrimNan(), escalation=_TierBin(float("nan")))
    sc_bin_nan.apply_cascade_calibration(
        CascadeCalibrationResult(
            certified=True, thresholds=(0.20, 0.20, math.inf), route="pareto_ltt_fst", route_reason="r",
            routing_mode="pre_data", executed_branch="pareto_ltt_fst_split", n_certified_set=1,
            frontier_size=2, n_design_used=25, n_cal_used=75, alpha_spent_grid=0.0, alpha_spent_fst=0.05,
            diagnostics=diag_small,
        ),
        mode="binary",
    )
    out_bn = sc_bin_nan.score_binary_cascade(["a", "b", "c"], {"id": "q"})
    # Item 0 (p=0.90, margin 0.40 >= 0.20) stays primary; item 1 (0.55) and item 2 (NaN) escalate -> NaN abstains!
    assert out_bn["escalated_indices"] == [1, 2]
    assert out_bn["abstained_indices"] == [1, 2]

    # P2-1: mtp_cyclic_fallback zero upward float drift at L=100
    p_cyc = np.zeros(100, dtype=np.float64)
    p_cyc[-1] = 0.05 + 3e-17
    assert int(np.sum(mtp_cyclic_fallback(p_cyc, 0.05, weights=None))) == 99
    assert int(np.sum(mtp_cyclic_fallback(p_cyc, 0.05, weights=np.ones(100)))) == 99
    p_cyc[-1] = 0.05
    assert int(np.sum(mtp_cyclic_fallback(p_cyc, 0.05, weights=None))) == 100
    assert int(np.sum(mtp_cyclic_fallback(p_cyc, 0.05, weights=np.ones(100)))) == 100

    # P2-2: Exact feasible=False <=> certified=False at n_total = n_fst_min0 - 1
    ones77 = np.ones(77, dtype=np.float64)
    ok77 = np.ones(77, dtype=bool)
    res_77 = calibrate_cascade_fwer(
        (ones77, ones77, ones77), (ok77, ok77, ok77),
        (np.array([0.5, 0.6]), np.array([0.5, 0.6]), np.array([0.5, 0.6])),
        r_e2e=0.0508, alpha=0.05, design_frac=0.25,
    )
    assert res_77.diagnostics.m_fst_min0 == 58
    assert res_77.diagnostics.n_fst_min0 == 78
    assert res_77.n_cal_used == 57
    assert res_77.feasible is False
    assert res_77.certified is False

    # P2-3: pvalue_vec strictly rejects NaN, bool, and fractional floats
    tbl = ExactBinomialPValueTable(100, 0.05)
    with pytest.raises(ValueError, match="NaN|Inf"):
        tbl.pvalue_vec(np.array([np.nan]), np.array([59]))
    with pytest.raises(ValueError, match="boolean"):
        tbl.pvalue_vec(np.array([False]), np.array([59]))
    with pytest.raises(ValueError, match="integer"):
        tbl.pvalue_vec(np.array([1.5]), np.array([59]))

    # P2-4: compute_cascade_crossover_law at design_frac=0.999 never raises OverflowError
    diag_hi = compute_cascade_crossover_law(np.int64(100), np.int64(256), alpha=0.05, design_frac=0.999)
    assert math.isinf(diag_hi.m_crit_kl_fst) and math.isinf(diag_hi.m_crit_kl_cyclic)

    # P2-6: pareto_ltt_fst handles generator IDs cleanly and rejects invalid cal_n_err > cal_n_ans
    dp = np.array([0.01, 0.04, 0.20])
    du = np.array([0.5, 0.7, 0.9])
    cp = np.array([0.02, 0.03, 0.30])
    cu = np.array([0.52, 0.72, 0.88])
    gen_res = pareto_ltt_fst(
        dp, du, cp, cu, alpha=0.05,
        dev_ids=(f"d{i}" for i in range(5)),
        cal_ids=(f"c{i}" for i in range(6)),
    )
    assert gen_res.certified is True
    with pytest.raises(ValueError, match="exceed"):
        pareto_ltt_fst(dp, du, cp, cu, alpha=0.05, cal_n_ans=[10, 10, 10], cal_n_err=[11, 0, 0])

