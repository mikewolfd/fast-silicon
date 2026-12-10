"""Pure-CPU verification suite for `fast_shared._selective_risk` and `fast_shared.croq` selective risk exports.

Covers pure-stdlib zero-numpy isolation, exact `Fraction` Split-CRC boundaries, scale invariance across
`B in {1e-13, 1e-6, 1.0, 2.5}`, lossless float64 RFC 8259 JSON roundtrips (`0.123456786` & 1-ULP ties),
knife-edge `min_n_required` feasibility, snappy 400-trial exact analytical Monte Carlo across null,
monotone strong-signal, non-monotone adversarial traps, and bounded continuous `[0, B]` regimes,
plus `< 1 ms` per-call CPU latency verification.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import gc
import inspect
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import pytest

from fast_shared import _selective_risk as sr
from fast_shared import croq
from fast_shared.croq import (
    SelectiveRiskCalibration,
    binom_cdf_le,
    build_fit_candidate_thresholds,
    calibrate_scrc_i_dkw,
    calibrate_scrc_pac,
    calibrate_scrc_pac_dkw,
    calibrate_split_crc,
    clopper_pearson_ucb,
    dkw_epsilon,
    dkw_epsilon_onesided,
    hoeffding_kl_ucb,
)

CI_MC_TRIALS: int = 300


# ---------------------------------------------------------------------------
# Reference Exact Oracles & Analytical Population Risk Helpers
# ---------------------------------------------------------------------------


def _ref_binom_cdf_lse(r: int, k: int, p: float) -> float:
    if r < 0:
        return 0.0
    if r >= k or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp = math.log(p)
    lq = math.log1p(-p)
    lg_k = math.lgamma(k + 1)
    terms = [lg_k - math.lgamma(j + 1) - math.lgamma(k - j + 1) + j * lp + (k - j) * lq for j in range(r + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def _se_binom(p: float, n_trials: int) -> float:
    return math.sqrt(max(0.0, p * (1.0 - p)) / float(n_trials))


def _se_mean(vals: list[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return statistics.stdev(vals) / math.sqrt(float(len(vals)))


def _eval_piecewise_uniform(
    res: SelectiveRiskCalibration,
    segments: list[tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Exact analytical `(coverage, uncond_risk, cond_sel_risk)` for `S ~ Uniform(0, 1)`."""
    if res.threshold_kind == "neg_inf":
        return 0.0, 0.0, 0.0
    if res.threshold_kind == "pos_inf":
        cov = sum(b - a for a, b, _ in segments)
        uncond = sum((b - a) * mu for a, b, mu in segments)
        return cov, uncond, (uncond / cov if cov > 0.0 else 0.0)
    assert res.threshold is not None
    u = max(0.0, min(1.0, float(res.threshold)))
    cov = 0.0
    uncond = 0.0
    for a, b, mu in segments:
        if u <= a:
            continue
        w = min(u, b) - a
        cov += w
        uncond += w * mu
    return cov, uncond, (uncond / cov if cov > 0.0 else 0.0)


def _sample_piecewise_binary(
    rng: random.Random,
    n: int,
    segments: list[tuple[float, float, float]],
) -> tuple[list[float], list[float]]:
    scores: list[float] = []
    losses: list[float] = []
    for _ in range(n):
        s = rng.random()
        p = segments[-1][2]
        for a, b, prob in segments:
            if a <= s < b:
                p = prob
                break
        scores.append(s)
        losses.append(1.0 if rng.random() < p else 0.0)
    return scores, losses


def _fixed_uniform_fit_grid(n_fit: int = 200, seed: int = 101) -> list[tuple[str, float | None]]:
    rng = random.Random(seed)
    return build_fit_candidate_thresholds([rng.random() for _ in range(n_fit)])


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Isolation & Re-Export Surface
# ---------------------------------------------------------------------------


def test_pure_stdlib_and_croq_reexports() -> None:
    """`_selective_risk.py` uses only stdlib, imports without numpy/mlx, and re-exports cleanly from `croq`."""
    src_path = Path(inspect.getfile(sr))
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported - stdlib == set(), f"Non-stdlib imports detected: {sorted(imported - stdlib)}"

    # Every public symbol in _selective_risk.__all__ is re-exported identically on fast_shared.croq
    assert len(sr.__all__) == 19
    for sym in sr.__all__:
        assert sym in croq.__all__, f"{sym!r} missing from fast_shared.croq.__all__"
        assert getattr(croq, sym) is getattr(sr, sym), f"{sym!r} mismatch between croq and _selective_risk"

    # Standalone _selective_risk.py must load with ZERO numpy/mlx imports; package import must stay mlx-free
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('_sr_probe', {str(src_path)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['_sr_probe'] = mod; "
                "spec.loader.exec_module(mod); "
                "assert 'numpy' not in sys.modules and 'mlx' not in sys.modules; "
                "assert hasattr(mod, 'calibrate_scrc_pac_dkw'); "
                "import fast_shared._selective_risk as pkg_m; "
                "assert 'mlx' not in sys.modules and hasattr(pkg_m, 'calibrate_scrc_pac_dkw')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# 2. Primitives, Scale Invariance (`B in {1e-13..2.5}`) & Input Validation
# ---------------------------------------------------------------------------


def test_binom_cdf_ucb_exact_parity_and_subnormal() -> None:
    for k in (1, 10, 50, 200, 500, 1500):
        r_vals = sorted({0, 1, max(0, k // 10), k // 4, k // 2, k - 1, k})
        for r in r_vals:
            for p in (1e-5, 0.01, 0.05, 0.10, 0.25, 0.50, 0.85, 0.99):
                fast = binom_cdf_le(r, k, p)
                ref = _ref_binom_cdf_lse(r, k, p)
                assert abs(fast - ref) <= 1e-12
                assert fast >= ref - 1e-13

    for k in (1, 15, 60, 400):
        for r in sorted({0, 1, min(k - 1, max(1, k // 10))}):
            for delta in (0.05, 0.0025, 1e-4):
                u_cp = clopper_pearson_ucb(r, k, delta)
                if r < k:
                    assert binom_cdf_le(r, k, u_cp) <= delta + 1e-14
                    if u_cp > 1e-8:
                        assert binom_cdf_le(r, k, max(0.0, u_cp - 1e-8)) > delta - 1e-12
                else:
                    assert u_cp == 1.0
                u_kl = hoeffding_kl_ucb(float(r) / float(k), k, delta)
                assert 0.0 <= u_cp <= u_kl + 1e-12 <= 1.0 + 1e-12
        assert abs(clopper_pearson_ucb(0, k, 0.0025) - hoeffding_kl_ucb(0.0, k, 0.0025)) <= 1e-15

    # Subnormal-range mantissa preservation via exp(log_peak + log(total))
    sub_fast = binom_cdf_le(20, 1000, 0.55)
    sub_ref = _ref_binom_cdf_lse(20, 1000, 0.55)
    assert sub_fast > 0.0
    assert abs(sub_fast - sub_ref) <= 1e-12 * max(sub_ref, 1e-320)

    with pytest.raises(ValueError):
        clopper_pearson_ucb(-1, 10, 0.05)
    with pytest.raises(ValueError):
        clopper_pearson_ucb(True, 10, 0.05)
    with pytest.raises(ValueError):
        hoeffding_kl_ucb(math.nan, 10, 0.05)
    with pytest.raises(ValueError):
        hoeffding_kl_ucb(True, 10, 0.05)
    with pytest.raises(ValueError):
        binom_cdf_le(1, 10, math.nan)


def test_scale_invariance_exact_fraction_and_validation() -> None:
    rng = random.Random(42)
    scores = [rng.random() for _ in range(420)]
    losses_1 = [0.0 if s < 0.7 else rng.uniform(0.2, 1.0) for s in scores]
    grid = _fixed_uniform_fit_grid(200, seed=7)

    for fn in (
        lambda ls, b, a: calibrate_split_crc(scores, ls, alpha=a, bound_b=b),
        lambda ls, b, a: calibrate_scrc_i_dkw(scores, ls, alpha=a, xi=0.5, delta=0.01, bound_b=b),
        lambda ls, b, a: calibrate_scrc_pac(
            scores, ls, candidate_thresholds=grid, alpha=a, delta=0.05, xi=0.0, bound_b=b, is_binary=False
        ),
        lambda ls, b, a: calibrate_scrc_pac_dkw(
            scores, ls, alpha=a, delta=0.05, xi=0.0, bound_b=b, is_binary=False, cont_slices=20
        ),
    ):
        r_ref = fn(losses_1, 1.0, 0.10)
        for scale in (1e-13, 1e-6, 2.5):
            r_sc = fn([scale * lv for lv in losses_1], scale, 0.10 * scale)
            assert r_sc.feasible == r_ref.feasible
            assert r_sc.min_n_required == r_ref.min_n_required
            assert r_sc.threshold_kind == r_ref.threshold_kind
            assert r_sc.threshold == r_ref.threshold
            assert r_sc.cal_n_accepted == r_ref.cal_n_accepted

    # Exact Fraction Split-CRC boundary checks (zero anti-conservative slack)
    r_tiny = calibrate_split_crc([i / 10.0 for i in range(10)], [1e-13] * 10, alpha=1e-14, bound_b=1e-13)
    r_unit = calibrate_split_crc([i / 10.0 for i in range(10)], [1.0] * 10, alpha=0.1, bound_b=1.0)
    assert r_unit.threshold_kind == "finite" and r_unit.cal_n_accepted == 0
    assert r_tiny.threshold_kind == "finite" and r_tiny.threshold == 0.0 and r_tiny.cal_n_accepted == 0

    # Exact (9e-13 + 1.0) / 10 > 0.1 must NOT accept pos_inf
    r_strict = calibrate_split_crc([0.1] * 9, [1e-13] * 9, alpha=0.1, bound_b=1.0)
    assert r_strict.threshold_kind == "finite" and r_strict.threshold == 0.1 and r_strict.cal_n_accepted == 0

    # Exact decimal tie (0.1 + 0.1 + 0.1 + 1.0) / 10 == 0.13 must NOT suffer float64 false rejection
    r_tie = calibrate_split_crc(
        [i / 10.0 for i in range(1, 10)], [0.1, 0.1, 0.1] + [0.0] * 6, alpha=0.13, bound_b=1.0
    )
    assert r_tie.threshold_kind == "pos_inf" and r_tie.cal_n_accepted == 9

    # Proportional tol_hi rejects OOB losses even at tiny bound_b=1e-14
    with pytest.raises(ValueError):
        calibrate_split_crc([0.1, 0.2], [50.0 * 1e-14, 50.0 * 1e-14], alpha=1e-15, bound_b=1e-14)

    # Proportional _BINARY_TOL preserves continuous classification at tiny bound_b=1e-12
    r_cont_dkw = calibrate_scrc_pac_dkw(
        [i / 500.0 for i in range(500)], [0.21e-12] * 500, alpha=0.2e-12, bound_b=1e-12
    )
    assert r_cont_dkw.details["is_binary"] is False
    assert r_cont_dkw.ucb_bound == "simultaneous_massart_dkw_20slice"

    r_cont_rcps = calibrate_scrc_pac(
        [i / 500.0 for i in range(500)], [0.21e-12] * 500, candidate_thresholds=grid, alpha=0.2e-12, bound_b=1e-12
    )
    assert r_cont_rcps.details["is_binary"] is False
    assert r_cont_rcps.ucb_bound == "hoeffding_kl"

    # Overflow-safe quantile interpolation on [-1e308, 1e308]
    extreme_grid = build_fit_candidate_thresholds([-1e308, 1e308], quantiles=(0.75, 0.5, 0.25))
    finite_extreme = [v for knd, v in extreme_grid if knd == "finite" and v is not None]
    assert len(finite_extreme) == 3 and all(math.isfinite(v) for v in finite_extreme) and 0.0 in finite_extreme

    # Layer-cake top-bin short-circuit
    assert sr._layer_cake_upper_losses([0.0, 0.9999999999999999, 1.0], 1.0, 20) == [0.0, 1.0, 1.0]

    # Core validation guards
    with pytest.raises(ValueError):
        calibrate_split_crc([], [], alpha=0.1)
    with pytest.raises(ValueError):
        calibrate_split_crc([0.1, 0.2], [0.0], alpha=0.1)
    with pytest.raises(ValueError):
        calibrate_split_crc([0.1, math.nan], [0.0, 0.0], alpha=0.1)
    with pytest.raises(ValueError):
        calibrate_split_crc([0.1], [-0.01], alpha=0.1)
    with pytest.raises(ValueError):
        calibrate_split_crc([0.1], [1.01], alpha=0.1, bound_b=1.0)
    with pytest.raises(ValueError):
        calibrate_scrc_pac([0.1], [0.5], candidate_thresholds=[0.5], alpha=0.1, is_binary=True)
    with pytest.raises(ValueError):
        calibrate_scrc_pac([0.1], [0.0], candidate_thresholds=[], alpha=0.1)
    with pytest.raises(ValueError):
        dkw_epsilon_onesided(100, 0.6)
    assert dkw_epsilon(100, 0.05) == pytest.approx(dkw_epsilon_onesided(100, 0.025), rel=1e-15)


def test_bruteforce_o_n2_parity() -> None:
    rng = random.Random(2026)
    palette = [round(i * 0.03125, 8) for i in range(16)]
    scores = [rng.choice(palette) for _ in range(420)]
    losses = [1.0 if (s > 0.30 and rng.random() < 0.45) else 0.0 for s in scores]

    alpha = 0.08
    res_crc = calibrate_split_crc(scores, losses, alpha=alpha, bound_b=1.0)
    uniq_desc = sorted(set(scores), reverse=True)
    ref_kind, ref_thr = "neg_inf", None
    rhs_frac = Fraction(str(alpha)) * (len(scores) + 1)
    if sum((Fraction(str(l)) for l in losses), Fraction(0)) + Fraction(1) <= rhs_frac:
        ref_kind, ref_thr = "pos_inf", None
    else:
        for u in uniq_desc:
            if sum((Fraction(str(l)) for s, l in zip(scores, losses) if s < u), Fraction(0)) + Fraction(1) <= rhs_frac:
                ref_kind, ref_thr = "finite", u
                break
    assert res_crc.threshold_kind == ref_kind and res_crc.threshold == ref_thr

    res_dkw = calibrate_scrc_pac_dkw(scores, losses, alpha=0.12, delta=0.05, xi=0.0, bound_b=1.0, is_binary=True)
    eps = dkw_epsilon_onesided(len(scores), 0.025)
    ref_d_kind, ref_d_thr = "neg_inf", None
    for knd, u in [("pos_inf", None)] + [("finite", u) for u in uniq_desc]:
        acc_l = losses if knd == "pos_inf" else [l for s, l in zip(scores, losses) if s < u]
        fn = len(acc_l) / len(scores)
        if fn - eps <= 0.0:
            break
        if (sum(acc_l) / len(scores) + eps) / (fn - eps) <= 0.12:
            ref_d_kind, ref_d_thr = knd, u
            break
    assert res_dkw.threshold_kind == ref_d_kind and res_dkw.threshold == ref_d_thr


# ---------------------------------------------------------------------------
# 3. Lossless Float64 Boundaries (`0.123456786` & 1-ULP), All-Ties & RFC 8259 JSON
# ---------------------------------------------------------------------------


def test_lossless_float64_near_tie_1ulp_and_json_roundtrip() -> None:
    s_safe = 0.123456785
    s_bad = 0.123456786
    s_worse = 0.123456787
    assert s_bad < round(s_bad, 6)

    cal_scores = [s_safe] * 420 + [s_bad] * 80
    cal_losses = [0.0] * 420 + [1.0] * 80
    fit_grid = [("pos_inf", None), ("finite", s_worse), ("finite", s_bad), ("finite", s_safe)]

    test_scores = [s_safe] * 50 + [s_bad] * 50 + [s_worse] * 50
    test_losses = [0.0] * 50 + [1.0] * 50 + [1.0] * 50

    for res in (
        calibrate_split_crc(cal_scores, cal_losses, alpha=0.08, bound_b=1.0),
        calibrate_scrc_i_dkw(cal_scores, cal_losses, alpha=0.10, xi=0.50, delta=0.01, bound_b=1.0),
        calibrate_scrc_pac(cal_scores, cal_losses, candidate_thresholds=fit_grid, alpha=0.10, delta=0.05, is_binary=True),
        calibrate_scrc_pac_dkw(cal_scores, cal_losses, alpha=0.10, delta=0.05, is_binary=True),
    ):
        assert res.threshold_kind == "finite" and res.threshold == s_bad
        raw_json = res.to_json()
        assert "Infinity" not in raw_json and "NaN" not in raw_json
        reloaded = SelectiveRiskCalibration.from_json(raw_json)
        assert reloaded.threshold is not None and reloaded.threshold.hex() == s_bad.hex()
        mask = reloaded.accept_mask(test_scores)
        assert sum(mask) == 50
        assert sum(lv for m, lv in zip(mask, test_losses) if m) == 0.0

    # 1-ULP adjacent float64 tie boundary survives JSON roundtrip bit-for-bit
    s_ulp = math.nextafter(s_bad, 0.0)
    res_ulp = calibrate_scrc_pac_dkw([s_ulp] * 420 + [s_bad] * 80, cal_losses, alpha=0.10, delta=0.05, is_binary=True)
    reloaded_ulp = SelectiveRiskCalibration.from_json(res_ulp.to_json())
    assert reloaded_ulp.threshold == s_bad
    assert reloaded_ulp.accepts(s_ulp) is True
    assert reloaded_ulp.accepts(s_bad) is False

    # All-ties -> clean pos_inf / neg_inf / finite RFC 8259 JSON encodings
    all_tie = [s_bad] * 400
    zeros = [0.0] * 400
    high = [1.0] * 200 + [0.0] * 200
    tie_grid = [("pos_inf", None), ("finite", s_bad)]
    for res in (
        calibrate_split_crc(all_tie, zeros, alpha=0.10),
        calibrate_scrc_i_dkw(all_tie, zeros, alpha=0.10, xi=0.50, delta=0.01),
        calibrate_scrc_pac(all_tie, zeros, candidate_thresholds=tie_grid, alpha=0.10, delta=0.05, is_binary=True),
        calibrate_scrc_pac_dkw(all_tie, zeros, alpha=0.10, delta=0.05, is_binary=True),
    ):
        assert res.threshold_kind == "pos_inf" and res.threshold is None
        j = res.to_json()
        assert "Infinity" not in j
        assert SelectiveRiskCalibration.from_json(j).accepts(s_bad) is True
        assert SelectiveRiskCalibration.from_json(j).accepts(math.nan) is False

    for res in (
        calibrate_scrc_i_dkw(all_tie, high, alpha=0.10, xi=0.50, delta=0.01),
        calibrate_scrc_pac(all_tie, high, candidate_thresholds=tie_grid, alpha=0.10, delta=0.05, is_binary=True),
        calibrate_scrc_pac_dkw(all_tie, high, alpha=0.10, delta=0.05, is_binary=True),
    ):
        assert res.threshold_kind == "neg_inf" and res.abstained is True
        j = res.to_json()
        assert "Infinity" not in j
        assert SelectiveRiskCalibration.from_json(j).accepts(s_bad) is False

    crc_tie = calibrate_split_crc(all_tie, high, alpha=0.10)
    assert crc_tie.threshold_kind == "finite" and crc_tie.threshold == s_bad and crc_tie.cal_n_accepted == 0
    assert crc_tie.accepts(s_bad) is False


# ---------------------------------------------------------------------------
# 4. Tiny-n Infeasibility & Exact Knife-Edge `min_n_required`
# ---------------------------------------------------------------------------


def test_tiny_n_infeasibility_and_knife_edge_min_n() -> None:
    grid_21 = _fixed_uniform_fit_grid(200, seed=5)
    for n_tiny in (10, 30):
        s_tiny = [i / float(n_tiny) for i in range(n_tiny)]
        l_zero = [0.0] * n_tiny

        r_crc = calibrate_split_crc(s_tiny, l_zero, alpha=0.025, bound_b=1.0)
        assert r_crc.feasible is False and r_crc.abstained is True and r_crc.min_n_required == 39 > n_tiny

        r_i = calibrate_scrc_i_dkw(s_tiny, l_zero, alpha=0.10, xi=0.50, delta=0.01, bound_b=1.0)
        assert r_i.feasible is False and r_i.abstained is True and r_i.min_n_required is not None and r_i.min_n_required > n_tiny

        r_rcps = calibrate_scrc_pac(s_tiny, l_zero, candidate_thresholds=grid_21, alpha=0.10, delta=0.05, is_binary=True)
        assert r_rcps.feasible is False and r_rcps.abstained is True and r_rcps.min_n_required == 58 > n_tiny

        r_dkw_b = calibrate_scrc_pac_dkw(s_tiny, l_zero, alpha=0.10, delta=0.05, is_binary=True)
        assert r_dkw_b.feasible is False and r_dkw_b.abstained is True and r_dkw_b.min_n_required == 224 > n_tiny

        r_dkw_c = calibrate_scrc_pac_dkw(s_tiny, l_zero, alpha=0.10, delta=0.05, is_binary=False, cont_slices=20)
        assert r_dkw_c.feasible is False and r_dkw_c.abstained is True and r_dkw_c.min_n_required == 386 > n_tiny

    # Exact knife-edge n = min_n - 1 (infeasible) vs n = min_n (feasible & certifies all-zero losses)
    configs = (
        lambda s, l: calibrate_split_crc(s, l, alpha=0.05, bound_b=1.0),
        lambda s, l: calibrate_scrc_i_dkw(s, l, alpha=0.10, xi=0.50, delta=0.01, bound_b=1.0),
        lambda s, l: calibrate_scrc_pac(s, l, candidate_thresholds=grid_21, alpha=0.10, delta=0.05, is_binary=True),
        lambda s, l: calibrate_scrc_pac(s, l, candidate_thresholds=grid_21, alpha=0.10, delta=0.05, is_binary=False),
        lambda s, l: calibrate_scrc_pac_dkw(s, l, alpha=0.10, delta=0.05, is_binary=True),
        lambda s, l: calibrate_scrc_pac_dkw(s, l, alpha=0.10, delta=0.05, is_binary=False, cont_slices=20),
    )
    for fn in configs:
        m_req = fn([0.5], [0.0]).min_n_required
        assert m_req is not None and m_req >= 2
        r_below = fn([0.5] * (m_req - 1), [0.0] * (m_req - 1))
        r_exact = fn([0.5] * m_req, [0.0] * m_req)
        assert r_below.feasible is False and r_below.abstained is True
        assert r_exact.feasible is True and r_exact.abstained is False and r_exact.cal_coverage == 1.0

    # Impossible SCRC-I-DKW parameter regime (alpha <= bound_b * delta)
    r_imp = calibrate_scrc_i_dkw([0.1] * 400, [0.0] * 400, alpha=0.05, xi=0.50, delta=0.05, bound_b=1.0)
    assert r_imp.feasible is False and r_imp.min_n_required is None and r_imp.abstained is True


# ---------------------------------------------------------------------------
# 5. Snappy 400-Trial Exact Analytical Monte Carlo Regimes
# ---------------------------------------------------------------------------


def test_mc_null_and_strong_signal_binary() -> None:
    alpha = 0.10
    delta = 0.05
    pac_limit = delta + 2.5 * _se_binom(delta, CI_MC_TRIALS)
    fit_grid = _fixed_uniform_fit_grid(200, seed=501)

    # Constant nulls p in {0.101, 0.105, 0.11} at n in {120, 400}
    for idx, (p, n) in enumerate(((0.101, 120), (0.101, 400), (0.105, 400), (0.11, 400))):
        rng = random.Random(6000 + idx)
        segs = [(0.0, 1.0, p)]
        rcps_v = 0
        dkw_v = 0
        crc_risks: list[float] = []
        i_risks: list[float] = []
        for _ in range(CI_MC_TRIALS):
            s, l = _sample_piecewise_binary(rng, n, segs)
            if not calibrate_scrc_pac(s, l, candidate_thresholds=fit_grid, alpha=alpha, delta=delta, is_binary=True).abstained:
                rcps_v += 1
            if not calibrate_scrc_pac_dkw(s, l, alpha=alpha, delta=delta, is_binary=True).abstained:
                dkw_v += 1
            _, u_c, _ = _eval_piecewise_uniform(calibrate_split_crc(s, l, alpha=alpha), segs)
            crc_risks.append(u_c)
            _, _, s_i = _eval_piecewise_uniform(calibrate_scrc_i_dkw(s, l, alpha=alpha, xi=0.50, delta=0.01), segs)
            i_risks.append(s_i)
        assert rcps_v / CI_MC_TRIALS <= pac_limit
        assert dkw_v / CI_MC_TRIALS <= pac_limit
        assert statistics.fmean(crc_risks) <= alpha + 3.0 * _se_mean(crc_risks)
        assert statistics.fmean(i_risks) <= alpha + 3.0 * _se_mean(i_risks)

    # Strong-signal monotone binary: p=0.005 on [0, 0.75), p=0.60 on [0.75, 1.0]
    segs_sig = [(0.0, 0.75, 0.005), (0.75, 1.0, 0.60)]
    for n, dkw_min_cov in ((400, 0.05), (700, 0.70)):
        rng = random.Random(6100 + n)
        rcps_v = 0
        dkw_v = 0
        rcps_covs: list[float] = []
        dkw_covs: list[float] = []
        crc_risks = []
        i_risks = []
        for _ in range(CI_MC_TRIALS):
            s, l = _sample_piecewise_binary(rng, n, segs_sig)
            r_r = calibrate_scrc_pac(s, l, candidate_thresholds=fit_grid, alpha=alpha, delta=delta, is_binary=True)
            c_r, _, s_r = _eval_piecewise_uniform(r_r, segs_sig)
            rcps_covs.append(c_r)
            if not r_r.abstained and s_r > alpha + 1e-12:
                rcps_v += 1

            r_d = calibrate_scrc_pac_dkw(s, l, alpha=alpha, delta=delta, is_binary=True)
            c_d, _, s_d = _eval_piecewise_uniform(r_d, segs_sig)
            dkw_covs.append(c_d)
            if not r_d.abstained and s_d > alpha + 1e-12:
                dkw_v += 1

            _, u_c, _ = _eval_piecewise_uniform(calibrate_split_crc(s, l, alpha=alpha), segs_sig)
            crc_risks.append(u_c)
            _, _, s_i = _eval_piecewise_uniform(calibrate_scrc_i_dkw(s, l, alpha=alpha, xi=0.50, delta=0.01), segs_sig)
            i_risks.append(s_i)
        assert rcps_v / CI_MC_TRIALS <= pac_limit and statistics.fmean(rcps_covs) >= 0.70
        assert dkw_v / CI_MC_TRIALS <= pac_limit and statistics.fmean(dkw_covs) >= dkw_min_cov
        assert statistics.fmean(crc_risks) <= alpha + 3.0 * _se_mean(crc_risks)
        assert statistics.fmean(i_risks) <= alpha + 3.0 * _se_mean(i_risks)


def test_mc_non_monotone_traps_and_continuous_bounded() -> None:
    alpha = 0.10
    delta = 0.05
    n_trials = 200
    pac_limit = delta + 2.5 * _se_binom(delta, n_trials)
    fit_grid = _fixed_uniform_fit_grid(200, seed=701)

    # Non-monotone Trap A (oscillating null, always R(u) > 0.10) & Trap B (sandwiched sweet spot)
    segs_a = [(0.0, 0.2, 0.16), (0.2, 0.6, 0.08), (0.6, 0.8, 0.25), (0.8, 1.0, 0.01)]
    segs_b = [(0.0, 0.08, 0.35), (0.08, 0.78, 0.002), (0.78, 1.0, 0.65)]
    for segs, n, rcps_min_cov, dkw_min_cov in ((segs_a, 400, 0.0, 0.0), (segs_b, 1200, 0.70, 0.55)):
        rng = random.Random(7000 + n)
        rv = dv = 0
        rcovs: list[float] = []
        dcovs: list[float] = []
        for _ in range(n_trials):
            s, l = _sample_piecewise_binary(rng, n, segs)
            r_r = calibrate_scrc_pac(s, l, candidate_thresholds=fit_grid, alpha=alpha, delta=delta, is_binary=True)
            cr, _, sr_val = _eval_piecewise_uniform(r_r, segs)
            rcovs.append(cr)
            if not r_r.abstained and sr_val > alpha + 1e-12:
                rv += 1
            r_d = calibrate_scrc_pac_dkw(s, l, alpha=alpha, delta=delta, is_binary=True)
            cd, _, sd_val = _eval_piecewise_uniform(r_d, segs)
            dcovs.append(cd)
            if not r_d.abstained and sd_val > alpha + 1e-12:
                dv += 1
        assert rv / n_trials <= pac_limit and statistics.fmean(rcovs) >= rcps_min_cov
        assert dv / n_trials <= pac_limit and statistics.fmean(dcovs) >= dkw_min_cov

    # Bounded continuous [0, B] for B = 2.5 (alpha = 0.25): null & strong-signal
    bound_b, alpha_b = 2.5, 0.25
    rng_c = random.Random(8001)
    rv = dv = 0
    for _ in range(n_trials):
        s = [rng_c.random() for _ in range(500)]
        l = [rng_c.random() * (0.21 * bound_b) for _ in range(500)]
        if not calibrate_scrc_pac(
            s, l, candidate_thresholds=fit_grid, alpha=alpha_b, delta=delta, bound_b=bound_b, is_binary=False
        ).abstained:
            rv += 1
        if not calibrate_scrc_pac_dkw(
            s, l, alpha=alpha_b, delta=delta, bound_b=bound_b, is_binary=False, cont_slices=20
        ).abstained:
            dv += 1
    assert rv / n_trials <= pac_limit and dv / n_trials <= pac_limit

    segs_csig = [(0.0, 0.80, 0.005 * bound_b), (0.80, 1.0, 0.70 * bound_b)]
    rng_cs = random.Random(8002)
    rv = dv = 0
    rcovs = []
    dcovs = []
    for _ in range(n_trials):
        s = [rng_cs.random() for _ in range(1000)]
        l = [
            ((rng_cs.random() * 0.20 * bound_b) if rng_cs.random() < 0.05 else 0.0)
            if sv < 0.80
            else ((0.40 + 0.60 * rng_cs.random()) * bound_b)
            for sv in s
        ]
        r_r = calibrate_scrc_pac(
            s, l, candidate_thresholds=fit_grid, alpha=alpha_b, delta=delta, bound_b=bound_b, is_binary=False
        )
        cr, _, sr_val = _eval_piecewise_uniform(r_r, segs_csig)
        rcovs.append(cr)
        if not r_r.abstained and sr_val > alpha_b + 1e-12:
            rv += 1

        r_d = calibrate_scrc_pac_dkw(
            s, l, alpha=alpha_b, delta=delta, bound_b=bound_b, is_binary=False, cont_slices=20
        )
        cd, _, sd_val = _eval_piecewise_uniform(r_d, segs_csig)
        dcovs.append(cd)
        if not r_d.abstained and sd_val > alpha_b + 1e-12:
            dv += 1
    assert rv / n_trials <= pac_limit and statistics.fmean(rcovs) >= 0.75
    assert dv / n_trials <= pac_limit and statistics.fmean(dcovs) >= 0.75


def test_max_threshold_noise_band_seam() -> None:
    """Verify `max_threshold=-noise_band` enforces `margin >= noise_band` cleanly for Part B consumers."""
    rng = random.Random(9001)
    noise_band = 0.05
    dists = [rng.random() for _ in range(800)]
    losses = [0.0 if (rng.random() >= (0.005 if d > 0.25 else 0.60)) else 1.0 for d in dists]
    scores = [-d for d in dists]

    r_dkw = calibrate_scrc_pac_dkw(scores, losses, alpha=0.10, delta=0.05, is_binary=True, max_threshold=-noise_band)
    assert r_dkw.threshold_kind == "finite" and r_dkw.threshold is not None
    assert -r_dkw.threshold >= noise_band - 1e-15
    assert r_dkw.cal_coverage >= 0.65

    fit_grid = build_fit_candidate_thresholds(scores[:160], max_threshold=-noise_band)
    r_rcps = calibrate_scrc_pac(scores[160:], losses[160:], candidate_thresholds=fit_grid, alpha=0.10, delta=0.05, is_binary=True)
    assert r_rcps.threshold_kind == "finite" and r_rcps.threshold is not None
    assert -r_rcps.threshold >= noise_band - 1e-15
    assert r_rcps.cal_coverage >= 0.65


# ---------------------------------------------------------------------------
# 6. Per-Call Runtime Budget (`< 1 ms` at `n = 500`)
# ---------------------------------------------------------------------------


def test_calibration_latency_under_1ms_at_n500() -> None:
    rng = random.Random(9999)
    scores = [rng.random() for _ in range(500)]
    bin_losses = [0.0 if s < 0.75 else (1.0 if rng.random() < 0.6 else 0.0) for s in scores]
    cont_losses = [0.0 if s < 0.75 else rng.uniform(0.3, 1.0) for s in scores]
    grid = _fixed_uniform_fit_grid(200, seed=999)

    cases = {
        "split_crc": lambda: calibrate_split_crc(scores, bin_losses, alpha=0.10),
        "scrc_i_dkw": lambda: calibrate_scrc_i_dkw(scores, bin_losses, alpha=0.10, xi=0.50, delta=0.01),
        "scrc_pac_binary": lambda: calibrate_scrc_pac(
            scores, bin_losses, candidate_thresholds=grid, alpha=0.10, delta=0.05, is_binary=True
        ),
        "scrc_pac_continuous": lambda: calibrate_scrc_pac(
            scores, cont_losses, candidate_thresholds=grid, alpha=0.10, delta=0.05, is_binary=False
        ),
        "scrc_pac_dkw_binary": lambda: calibrate_scrc_pac_dkw(scores, bin_losses, alpha=0.10, delta=0.05, is_binary=True),
        "scrc_pac_dkw_20slice": lambda: calibrate_scrc_pac_dkw(
            scores, cont_losses, alpha=0.10, delta=0.05, is_binary=False, cont_slices=20
        ),
    }

    repeats = 100
    gc.collect()
    for name, fn in cases.items():
        for _ in range(3):
            fn()
        gc.collect()
        samples_ms: list[float] = []
        cpu0 = time.process_time()
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_cpu_ms = ((time.process_time() - cpu0) * 1000.0) / float(repeats)
        samples_ms.sort()
        median_ms = samples_ms[repeats // 2]
        assert median_ms < 1.0, f"{name} median_ms={median_ms:.4f} >= 1.0"
        assert mean_cpu_ms < 1.0, f"{name} mean_cpu_ms={mean_cpu_ms:.4f} >= 1.0"


def test_split_crc_subnormal_and_extreme_alpha_no_overflow() -> None:
    """Subnormal alpha <= 1e-308 and huge B/alpha ratios stay O(1) and exact without overflow or hanging."""
    from fractions import Fraction

    subnormal = math.nextafter(0.0, 1.0)
    for alpha_val, bound_b in ((1e-320, 1.0), (subnormal, 1.0), (1e-100, 1e100), (1e-20, 1.0)):
        cal = calibrate_split_crc([0.1, 0.2, 0.3], [0.0, 0.0, 0.0], alpha=alpha_val, bound_b=bound_b)
        assert cal.feasible is False
        assert cal.abstained is True
        assert cal.min_n_required is not None and cal.min_n_required > 3
        fb = Fraction(str(bound_b))
        fa = Fraction(str(alpha_val))
        n_req = cal.min_n_required
        assert fb <= fa * (n_req + 1)
        assert fb > fa * n_req

    # Regression for subnormal bound_b fail-open bug: n_cal=8 < min_n_required=9 must stay infeasible & abstain.
    cal_sub = calibrate_split_crc([0.1] * 8, [0.0] * 8, alpha=1.11e-321, bound_b=1e-320)
    assert cal_sub.min_n_required == 9
    assert cal_sub.feasible is False
    assert cal_sub.abstained is True
    cal_sub_ok = calibrate_split_crc([0.1] * 9, [0.0] * 9, alpha=1.11e-321, bound_b=1e-320)
    assert cal_sub_ok.feasible is True
    assert cal_sub_ok.abstained is False

    # Subnormal delta and tiny alpha on SCRC-PAC-RCPS & SCRC-PAC-DKW must not overflow or hang.
    cal_rcps = calibrate_scrc_pac([0.1, 0.2], [0.0, 0.0], candidate_thresholds=[0.15], alpha=1e-100, delta=subnormal)
    assert cal_rcps.feasible is False and cal_rcps.abstained is True and cal_rcps.min_n_required is not None
    cal_dkw = calibrate_scrc_pac_dkw([0.1, 0.2], [0.0, 0.0], alpha=1e-100, delta=subnormal)
    assert cal_dkw.feasible is False and cal_dkw.abstained is True and cal_dkw.min_n_required is not None
    assert math.isfinite(float(cal_dkw.details["dkw_eps"]))
    assert cal_dkw.to_json()
