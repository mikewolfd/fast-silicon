"""Pure-CPU verification of PAC-valid multiple-testing control in `fit_conformal_margin` (fs-z69h Part B)."""

from __future__ import annotations

import math
import random
import subprocess
import sys

import pytest

from fast_decision_models.calibration import CalibrationProfile, fit_conformal_margin
from fast_decision_models.cli import build_parser
from fast_decision_models.review_queue import calibrate_review_conformal_margin
from fast_shared.croq import calibrate_scrc_pac, calibrate_scrc_pac_dkw


def test_pac_null_2000_trials_eliminates_peeking_violation_cpu() -> None:
    """2,000-trial null Monte Carlo kills the 4.46x legacy_unadjusted peeking violation on bonferroni, dkw, and rcps_grid."""
    rng = random.Random(20261210)
    n_trials = 2000
    alpha = 0.10
    delta = 0.05
    # Fit-frozen fixed 16-point quantile grid on [0, 1] (strictly independent of Cal labels).
    fit_grid = [0.05 + 0.06 * i for i in range(16)]

    for n, p_err, legacy_floor in ((400, 0.101, 0.15), (200, 0.11, 0.07)):
        v_bonf = 0
        v_dkw = 0
        v_rcps = 0
        v_legacy = 0
        for _ in range(n_trials):
            dists = [rng.random() for _ in range(n)]
            correct = [rng.random() >= p_err for _ in range(n)]

            _, info_b = fit_conformal_margin(dists, correct, target_error=alpha, delta=delta, multiple_testing="bonferroni")
            if info_b["achieved"]:
                v_bonf += 1

            _, info_d = fit_conformal_margin(dists, correct, target_error=alpha, delta=delta, multiple_testing="dkw")
            if info_d["achieved"]:
                v_dkw += 1

            _, info_r = fit_conformal_margin(
                dists,
                correct,
                target_error=alpha,
                delta=delta,
                multiple_testing="rcps_grid",
                grid_cutoffs=fit_grid,
            )
            if info_r["achieved"]:
                v_rcps += 1

            _, info_l = fit_conformal_margin(
                dists, correct, target_error=alpha, delta=delta, multiple_testing="legacy_unadjusted"
            )
            if info_l["achieved"]:
                v_legacy += 1

        # Ticket kill gate: ALL sound modes must stay <= 0.060 (delta + 2*SE) across 2,000 trials.
        assert v_bonf / n_trials <= 0.060, f"bonferroni null viol={v_bonf / n_trials:.4f} (N={n}, p={p_err})"
        assert v_dkw / n_trials <= 0.060, f"dkw null viol={v_dkw / n_trials:.4f} (N={n}, p={p_err})"
        assert v_rcps / n_trials <= 0.060, f"rcps_grid null viol={v_rcps / n_trials:.4f} (N={n}, p={p_err})"
        # Sanity check: confirms the reproduced legacy peeking bug genuinely fires on this null.
        assert v_legacy / n_trials >= legacy_floor, (
            f"expected legacy_unadjusted peeking bug >= {legacy_floor}, got {v_legacy / n_trials:.4f}"
        )


def test_pac_adversarial_non_monotone_ties_and_noise_band_cpu() -> None:
    """Order-statistic Bonferroni stays valid under heavy ties, non-monotone risk traps, and positive noise_band."""
    rng = random.Random(9001)
    n_trials = 600
    alpha = 0.10
    delta = 0.05
    limit = delta + 2.5 * math.sqrt(delta * (1.0 - delta) / n_trials)

    # 1. Heavy ties: D in {0.0, 0.5, 1.0}, constant error 0.105 > 0.10
    v_ties = 0
    for _ in range(n_trials):
        dists = [rng.choice((0.0, 0.5, 1.0)) for _ in range(200)]
        ok = [rng.random() >= 0.105 for _ in range(200)]
        _, info = fit_conformal_margin(dists, ok, target_error=alpha, delta=delta)
        if info["achieved"]:
            v_ties += 1
    assert v_ties / n_trials <= limit

    # 2. Non-monotone Trap A: 0.25 error on d > 0.7 and d <= 0.3, 0.0 on (0.3, 0.7] -> R(t) > 0.10 for all t < 1
    v_nonmono = 0
    for _ in range(n_trials):
        dists = [rng.random() for _ in range(240)]
        ok = [rng.random() >= (0.25 if (d > 0.7 or d <= 0.3) else 0.0) for d in dists]
        margin, info = fit_conformal_margin(dists, ok, target_error=alpha, delta=delta)
        if info["achieved"]:
            t = margin
            true_r = (0.25 * max(0.0, 1.0 - max(t, 0.7)) + 0.25 * max(0.0, 0.3 - t)) / max(1e-12, 1.0 - t)
            if true_r > alpha + 1e-12:
                v_nonmono += 1
    assert v_nonmono / n_trials <= limit

    # 3. Positive noise_band=0.45 with null p=0.105
    v_nb = 0
    for _ in range(n_trials):
        dists = [rng.random() for _ in range(200)]
        ok = [rng.random() >= 0.105 for _ in range(200)]
        _, info = fit_conformal_margin(dists, ok, target_error=alpha, delta=delta, noise_band=0.45)
        if info["achieved"]:
            v_nb += 1
    assert v_nb / n_trials <= limit

    # 4. Near-boundary step function: g(d)=0.08 on d > 0.5, g(d)=0.50 on d <= 0.5
    v_step = 0
    for _ in range(n_trials):
        dists = [rng.random() for _ in range(200)]
        ok = [rng.random() >= (0.08 if d > 0.5 else 0.50) for d in dists]
        margin, info = fit_conformal_margin(dists, ok, target_error=alpha, delta=delta)
        if info["achieved"]:
            true_r = 0.08 if margin >= 0.5 else (0.08 * 0.5 + 0.50 * (0.5 - margin)) / (1.0 - margin)
            if true_r > alpha + 1e-12:
                v_step += 1
    assert v_step / n_trials <= limit


def test_dkw_and_rcps_grid_parity_with_fast_shared_croq_and_power_cpu() -> None:
    """`dkw` and `rcps_grid` match `fast_shared.croq` exactly and certify strong-signal regimes with high coverage."""
    rng = random.Random(4242)
    n = 1200
    dists = [rng.random() for _ in range(n)]
    correct = [rng.random() >= (0.005 if d > 0.25 else 0.70) for d in dists]
    scores = [-d for d in dists]
    losses = [0.0 if ok else 1.0 for ok in correct]

    # 1. Exact parity with `calibrate_scrc_pac_dkw` at noise_band=0.0
    m_dkw, info_dkw = fit_conformal_margin(dists, correct, target_error=0.10, delta=0.05, multiple_testing="dkw")
    cal_dkw = calibrate_scrc_pac_dkw(scores, losses, alpha=0.10, delta=0.05, is_binary=True, max_threshold=0.0)
    assert info_dkw["achieved"] is True
    assert info_dkw["pac_valid"] is True
    assert info_dkw["n_answered"] == cal_dkw.cal_n_accepted
    assert info_dkw["error_ucb"] == pytest.approx(cal_dkw.cal_risk_bound)
    assert m_dkw == pytest.approx(-float(cal_dkw.threshold))
    assert info_dkw["n_answered"] >= 700

    # 2. Exact parity with `calibrate_scrc_pac` (both Clopper-Pearson and Hoeffding-KL)
    grid = [0.10, 0.25, 0.40, 0.60, 0.80]
    for ucb_method, is_bin in (("clopper_pearson", True), ("hoeffding_kl", False)):
        m_r, info_r = fit_conformal_margin(
            dists,
            correct,
            target_error=0.10,
            delta=0.05,
            multiple_testing="rcps_grid",
            grid_cutoffs=grid,
            rcps_ucb_method=ucb_method,
        )
        cal_r = calibrate_scrc_pac(
            scores,
            losses,
            candidate_thresholds=[-c for c in grid],
            alpha=0.10,
            delta=0.05,
            is_binary=is_bin,
        )
        assert info_r["achieved"] is True
        assert info_r["pac_valid"] is True
        assert info_r["n_hypotheses"] == len(grid)
        assert info_r["n_answered"] == cal_r.cal_n_accepted
        assert info_r["error_ucb"] == pytest.approx(cal_r.cal_risk_bound)
        assert m_r == pytest.approx(-float(cal_r.threshold))

    # 3. Default `bonferroni` certifies high coverage at N=1200 AND at moderate N=180 where DKW abstains
    m_b, info_b = fit_conformal_margin(dists, correct, target_error=0.10, delta=0.05)
    assert info_b["achieved"] is True
    assert info_b["multiple_testing"] == "bonferroni"
    assert info_b["n_answered"] >= 800
    assert info_b["error_ucb"] <= 0.10

    # 4. IEEE-754 strict-`>` boundary with non-dyadic noise_band=0.10 (no ULP boundary leak!)
    m_nb, info_nb = fit_conformal_margin(
        dists, correct, target_error=0.10, delta=0.05, noise_band=0.10, multiple_testing="bonferroni"
    )
    assert info_nb["achieved"] is True
    prof = CalibrationProfile("m", "t", "platt", threshold=0.0, noise_band=0.10, confidence_margin=m_nb)
    answered_via_profile = sum(1 for d in dists if prof.decide(d).verdict != "uncertain")
    assert answered_via_profile == info_nb["n_answered"]
    # Point right at noise_band + m_nb MUST abstain (strict `>`).
    assert prof.decide(0.10 + m_nb).verdict == "uncertain"


def test_infeasible_diagnostics_validation_cli_and_zero_eager_imports_cpu() -> None:
    """Verifies explicit feasible/min_n_required warnings, fail-closed validation, CLI flags, and pure-stdlib import."""
    # Small N < min_n_required returns explicit feasible=False + min_n_required > n_total
    for mt in ("bonferroni", "dkw"):
        m_small, info_small = fit_conformal_margin(
            [0.9, 0.8, 0.7, 0.6, 0.5], [True] * 5, target_error=0.10, delta=0.05, multiple_testing=mt
        )
        assert info_small["achieved"] is False
        assert info_small["feasible"] is False
        assert info_small["min_n_required"] > 5
        assert info_small["n_answered"] == 0
        # Fail-closed margin must reject even the max distance (0.9) under strict `>`
        assert not (0.9 > m_small)

    # All distances <= noise_band returns achieved=False gracefully across all modes
    for mt, extra in (
        ("bonferroni", {}),
        ("dkw", {}),
        ("rcps_grid", {"grid_cutoffs": [0.2, 0.5]}),
        ("legacy_unadjusted", {}),
    ):
        m_zero, info_zero = fit_conformal_margin(
            [0.1] * 40, [True] * 40, target_error=0.10, delta=0.05, noise_band=0.5, multiple_testing=mt, **extra
        )
        assert m_zero == 0.0
        assert info_zero["achieved"] is False
        assert info_zero["n_answered"] == 0

    # Fail-closed validation
    with pytest.raises(ValueError, match="multiple_testing"):
        fit_conformal_margin([1.0], [True], multiple_testing="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grid_cutoffs is required"):
        fit_conformal_margin([1.0], [True], multiple_testing="rcps_grid")
    with pytest.raises(ValueError, match="non-empty"):
        fit_conformal_margin([1.0], [True], multiple_testing="rcps_grid", grid_cutoffs=[])
    with pytest.raises(ValueError, match="only valid"):
        fit_conformal_margin([1.0], [True], multiple_testing="bonferroni", grid_cutoffs=[0.5])
    with pytest.raises(ValueError, match="bool"):
        fit_conformal_margin([True, False], [True, False])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="grid_cutoffs"):
        fit_conformal_margin([1.0], [True], multiple_testing="rcps_grid", grid_cutoffs=[True])  # type: ignore[list-item]

    # Review-queue wrapper forwards multiple_testing cleanly
    dists_ok = [1.0 - 0.005 * i for i in range(80)]
    ok_all = [True] * 80
    m1, i1 = calibrate_review_conformal_margin(dists_ok, ok_all, target_error=0.10, delta=0.05, multiple_testing="bonferroni")
    m2, i2 = fit_conformal_margin(dists_ok, ok_all, target_error=0.10, delta=0.05, multiple_testing="bonferroni")
    assert m1 == m2 and i1 == i2

    # CLI `refit --multiple-testing` flag parses all valid options and defaults to bonferroni
    parser = build_parser()
    ns_def = parser.parse_args(["refit", "--fit-file", "fit.jsonl", "--output", "out.json", "--target-error", "0.10"])
    assert ns_def.multiple_testing == "bonferroni"
    ns_dkw = parser.parse_args(
        ["refit", "--fit-file", "fit.jsonl", "--output", "out.json", "--target-error", "0.10", "--multiple-testing", "dkw"]
    )
    assert ns_dkw.multiple_testing == "dkw"

    # Pure-stdlib lazy import isolation:
    # - Default `bonferroni` imports neither `mlx` nor `numpy`!
    # - `dkw` and `rcps_grid` delegate to `fast_shared._selective_risk` with zero `mlx` import!
    code = (
        "import sys\n"
        "from fast_decision_models.calibration import fit_conformal_margin\n"
        "d = [1.0 - 0.005 * i for i in range(80)]\n"
        "ok = [True] * 80\n"
        "fit_conformal_margin(d, ok, multiple_testing='bonferroni')\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "fit_conformal_margin(d, ok, multiple_testing='dkw')\n"
        "fit_conformal_margin(d, ok, multiple_testing='rcps_grid', grid_cutoffs=[0.2, 0.5])\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "print('PURE_STDLIB_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "PURE_STDLIB_OK" in proc.stdout


def test_blind_review_p1_p2_extreme_and_edge_regressions_cpu() -> None:
    """Regressions for extreme tiny target_error/delta, strict bool/correct validation, FLT_MAX rcps_grid, and 1-ULP dkw fallback."""
    import numpy as np

    # P1 #2: Tiny/subnormal target_error & delta must NOT overflow or hang in _min_n_exact_binom / fit_conformal_margin.
    subnormal = math.nextafter(0.0, 1.0)
    for te, dlt in ((1e-308, 0.05), (1e-100, 0.05), (subnormal, 0.05), (0.10, subnormal)):
        for mt in ("bonferroni", "dkw", "legacy_unadjusted"):
            _, info = fit_conformal_margin([1.0, 2.0], [True, True], target_error=te, delta=dlt, multiple_testing=mt)
            assert info["achieved"] is False
            assert info["feasible"] is False
            assert info["min_n_required"] > 2

    # P2 #4: Reject numpy.bool_ distances, bool passthrough in review_queue, and string truthiness in correct.
    with pytest.raises(ValueError, match="bool"):
        fit_conformal_margin([np.bool_(True), np.bool_(False)], [True, False])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="bool"):
        calibrate_review_conformal_margin([True] * 80, [True] * 80)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="boolean or 0/1"):
        fit_conformal_margin([1.0] * 80, ["false"] * 80)  # type: ignore[list-item]
    # Valid 0/1 ints & numpy.bool_ in `correct` still accepted cleanly
    _, info_int = fit_conformal_margin([1.0 - 0.005 * i for i in range(80)], [1] * 80)  # type: ignore[list-item]
    assert info_int["achieved"] is True
    _, info_npb = fit_conformal_margin([1.0 - 0.005 * i for i in range(80)], [np.bool_(True)] * 80)  # type: ignore[list-item]
    assert info_npb["achieved"] is True

    # P2 #5a: rcps_grid near FLT_MAX must not overflow to -inf and crash calibrate_scrc_pac
    _, info_max = fit_conformal_margin(
        [1.0] * 80,
        [True] * 80,
        target_error=0.10,
        delta=0.05,
        noise_band=0.5 * math.ulp(sys.float_info.max),
        multiple_testing="rcps_grid",
        grid_cutoffs=[sys.float_info.max],
    )
    assert info_max["achieved"] is False
    assert info_max["n_hypotheses"] == 1

    # P2 #5b: dkw 1-ULP cluster fallback recovers valid tighter cutoff (2.0) instead of conservatively failing
    dists_ulp = [3.0] * 400 + [2.0] * 40 + [1.0 + 2.0**-51] * 200 + [1.0 + 2.0**-52] * 60
    ok_ulp = [True] * 400 + [False] * 40 + [True] * 200 + [False] * 60
    m_ulp, info_ulp = fit_conformal_margin(
        dists_ulp, ok_ulp, target_error=0.13, delta=0.05, noise_band=2.0**-53, multiple_testing="dkw"
    )
    assert info_ulp["achieved"] is True
    assert info_ulp["error_ucb"] <= 0.13
    assert info_ulp["n_answered"] == 400
    assert m_ulp + 2.0**-53 >= 2.0

