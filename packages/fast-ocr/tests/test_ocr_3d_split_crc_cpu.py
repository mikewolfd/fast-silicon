"""Pure-CPU tests for `[S3]` 3D OCR Split-CRC (`fast_ocr.ocr_cascade_calibration`, fs-ebg3)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fast_ocr
import fast_ocr.ocr_cascade_calibration as ocr_cal
from fast_ocr.ocr_cascade_calibration import (
    DEFAULT_OCR_D_CLUST_GRID,
    DEFAULT_OCR_MARGIN_GRID,
    DEFAULT_OCR_TABLE_DRIFT_GRID,
    Ocr3DCalibrationResult,
    Ocr3DGridSpec,
    calibrate_ocr_3d_split_crc,
    evaluate_ocr_3d_grid,
    pareto_ltt_fst,
    select_ocr_3d_calibration_route,
    should_auto_accept_ocr_page,
    should_escalate_ocr_page,
    verify_binomial_table_parity,
)
import fast_shared.conformal_ltt as shared_ltt


def _sample_ocr_pages(
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 3D OCR page generator calibrated to empirical `fs-2vja` + T2B stats (probe5 Part B)."""
    u = rng.random(n)
    is_vis_bad = u < 0.14
    is_sil_omit = (u >= 0.14) & (u < 0.21)
    is_sil_drift = (u >= 0.21) & (u < 0.25)
    is_bad = is_vis_bad | is_sil_omit | is_sil_drift
    margin = np.where(
        is_vis_bad,
        rng.uniform(0.2, 2.4, n),
        np.where(is_bad, rng.uniform(2.8, 7.0, n), rng.normal(4.8, 1.3, n).clip(0.5, 9.0)),
    )
    d_clust = np.where(
        is_sil_omit,
        rng.uniform(0.09, 0.55, n),
        rng.exponential(0.015, n).clip(0.0, 0.18),
    )
    t_drift = np.where(
        is_sil_drift,
        rng.random(n) < 0.90,
        rng.random(n) < 0.01,
    )
    return margin, d_clust, t_drift, ~is_bad


def _sample_ocr_sharp_null(
    n: int,
    rng: np.random.Generator,
    *,
    r_target: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact global null for 3D OCR: P(bad | margin, d_clust, drift) == r_target + 1e-4 EVERYWHERE."""
    margin = rng.normal(4.8, 1.3, n).clip(0.5, 9.0)
    d_clust = rng.exponential(0.02, n).clip(0.0, 0.50)
    t_drift = rng.random(n) < 0.05
    page_ok = rng.random(n) >= (r_target + 1e-4)
    return margin, d_clust, t_drift, page_ok


def test_zero_duplicated_ltt_and_binomial_parity() -> None:
    """`fast_ocr.ocr_cascade_calibration` must reuse `fast_shared.conformal_ltt` with zero duplication."""
    assert ocr_cal.pareto_ltt_fst is shared_ltt.pareto_ltt_fst
    assert ocr_cal.select_cascade_calibration_route is shared_ltt.select_cascade_calibration_route
    assert ocr_cal.verify_binomial_table_parity is shared_ltt.verify_binomial_table_parity
    assert fast_ocr.calibrate_ocr_3d_split_crc is calibrate_ocr_3d_split_crc
    assert fast_ocr.should_auto_accept_ocr_page is should_auto_accept_ocr_page

    receipt = verify_binomial_table_parity(n_max=200)
    assert receipt["passed"] is True
    assert receipt["max_abs_diff"] < 1e-12


def test_vectorized_3d_grid_exact_parity_with_scalar_loop() -> None:
    """Chunked vectorized `evaluate_ocr_3d_grid` must match scalar predicate bit-for-bit including ties."""
    rng = np.random.default_rng(4242)
    margin, d_clust, t_drift, ok = _sample_ocr_pages(137, rng)
    # Inject exact boundary ties matching grid points
    margin[0] = DEFAULT_OCR_MARGIN_GRID[3]
    d_clust[0] = DEFAULT_OCR_D_CLUST_GRID[2]  # strict `<` excludes exact tie on d_clust!
    margin[1] = DEFAULT_OCR_MARGIN_GRID[3]
    d_clust[1] = DEFAULT_OCR_D_CLUST_GRID[2] - 1e-12

    spec = Ocr3DGridSpec()
    assert spec.grid_size == 256
    assert len(DEFAULT_OCR_MARGIN_GRID) == 16
    assert len(DEFAULT_OCR_D_CLUST_GRID) == 8
    assert len(DEFAULT_OCR_TABLE_DRIFT_GRID) == 2

    n_acc, n_err, cov = evaluate_ocr_3d_grid(margin, d_clust, t_drift, ok, spec)
    tuples = spec.tuples()
    assert n_acc.shape == (256,)
    for j, (tm, td, ud) in enumerate(tuples):
        acc = (margin >= tm) & (d_clust < td) & ((~t_drift) if ud else True)
        exp_acc = int(np.sum(acc))
        exp_err = int(np.sum(acc & (~ok)))
        assert int(n_acc[j]) == exp_acc
        assert int(n_err[j]) == exp_err
        assert float(cov[j]) == pytest.approx(exp_acc / float(len(margin)), abs=1e-15)


def test_crossover_routing_and_feasibility_diagnostics() -> None:
    """Verify exact zero-error floors, automatic Grid-Bonf routing at N >= crossover_floor, and feasibility."""
    # At M=256, alpha=0.05, r0=0.05: m_grid_min0=167, m_fst_min0=59, crossover_floor=334
    r_small = select_ocr_3d_calibration_route(n_cal=120, grid_size=256, r_target=0.05, alpha=0.05)
    assert r_small.route == "pareto_ltt_fst"
    assert r_small.diagnostics.m_grid_min0 == 167
    assert r_small.diagnostics.m_fst_min0 == 59
    assert r_small.crossover_floor == 334
    assert r_small.min_n_required == 79
    assert r_small.feasible is True

    # Infeasible small sample size explicitly flagged
    r_tiny = select_ocr_3d_calibration_route(n_cal=40, grid_size=256, r_target=0.05, alpha=0.05, has_dev_proxy=True)
    assert r_tiny.min_n_required == 59
    assert r_tiny.feasible is False

    # Above crossover_floor with NO dev proxy -> automatically routes to Grid-Bonf
    r_above = select_ocr_3d_calibration_route(n_cal=350, grid_size=256, r_target=0.05, alpha=0.05, has_dev_proxy=False)
    assert r_above.route == "grid_bonf"
    assert r_above.reason == "above_crossover_floor_full_sample_grid_bonf"
    assert r_above.min_n_required == 167
    assert r_above.feasible is True

    # Above crossover_floor WITH external dev proxy -> stays on pareto_ltt_fst (zero split tax)
    r_above_dev = select_ocr_3d_calibration_route(n_cal=350, grid_size=256, r_target=0.05, alpha=0.05, has_dev_proxy=True)
    assert r_above_dev.route == "pareto_ltt_fst"

    # Execute end-to-end auto-routing at N=200, r0=0.10 (crossover_floor=164) -> executes `grid_bonf`
    rng = np.random.default_rng(314159)
    m, d, dr, ok = _sample_ocr_pages(200, rng)
    res_auto = calibrate_ocr_3d_split_crc(m, d, dr, ok, r_target=0.10, alpha=0.05)
    assert res_auto.route == "grid_bonf"
    assert res_auto.executed_branch == "grid_bonf"
    assert res_auto.n_design_used == 0
    assert res_auto.n_cal_used == 200
    assert res_auto.certified is True
    assert res_auto.cal_error_ucb is not None and res_auto.cal_error_ucb <= 0.10 + 1e-12


def test_500_trial_ocr_3d_fwer_and_cert_lift_audit() -> None:
    """500-trial MC audit across N={80, 120, 160}, r0={0.05, 0.10}: FWER <= alpha + 2*SE and >= +15 pp cert lift."""
    alpha = 0.05
    n_trials = 500
    se = math.sqrt(alpha * (1.0 - alpha) / float(n_trials))
    fwer_cap = alpha + 2.0 * se  # 0.0695
    spec = Ocr3DGridSpec()

    # High-precision population risk lookup (200K pages) for exact FWER auditing
    rng_pop = np.random.default_rng(20261209)
    m_pop, d_pop, dr_pop, ok_pop = _sample_ocr_pages(200_000, rng_pop)
    n_acc_pop, n_err_pop, _ = evaluate_ocr_3d_grid(m_pop, d_pop, dr_pop, ok_pop, spec)
    pop_risk = np.where(n_acc_pop > 0, n_err_pop / np.maximum(n_acc_pop, 1), 0.0)
    tuple_to_risk = {tup: float(pop_risk[j]) for j, tup in enumerate(spec.tuples())}

    # 1. Exact global null 500-trial audit on 3D OCR (N=120, r0=0.05, dev_proxy=64)
    rng_null = np.random.default_rng(202612111)
    null_fp = 0
    for _ in range(n_trials):
        dm, dd, ddr, dok = _sample_ocr_sharp_null(64, rng_null, r_target=0.05)
        cm, cd, cdr, cok = _sample_ocr_sharp_null(120, rng_null, r_target=0.05)
        res = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok,
            r_target=0.05, alpha=alpha, grid_spec=spec,
            dev_min_window_margins=dm, dev_d_clust_scores=dd,
            dev_table_drift_flags=ddr, dev_page_ok=dok,
        )
        if res.certified:
            null_fp += 1
    assert (null_fp / float(n_trials)) <= fwer_cap

    # 2. Realistic 3D OCR scenarios matching probe5 receipt (N = 80, 120, 160 at r0=0.05; N = 80, 120 at r0=0.10)
    rng = np.random.default_rng(202612112)
    results_table: dict[tuple[int, float, bool], dict[str, float]] = {}
    for n_cal, r0, has_dev in (
        (80, 0.05, True),
        (120, 0.05, False),
        (120, 0.05, True),
        (160, 0.05, True),
        (80, 0.10, True),
        (120, 0.10, False),
    ):
        bonf_cert = holm_cert = fst_cert = 0
        fst_fp = bonf_fp = 0
        for trial in range(n_trials):
            cm, cd, cdr, cok = _sample_ocr_pages(n_cal, rng)
            res_b = calibrate_ocr_3d_split_crc(
                cm, cd, cdr, cok, r_target=r0, alpha=alpha, grid_spec=spec, route_method="grid_bonf"
            )
            res_h = calibrate_ocr_3d_split_crc(
                cm, cd, cdr, cok, r_target=r0, alpha=alpha, grid_spec=spec, route_method="grid_holm"
            )
            if has_dev:
                dm, dd, ddr, dok = _sample_ocr_pages(64, rng)
                res_f = calibrate_ocr_3d_split_crc(
                    cm, cd, cdr, cok, r_target=r0, alpha=alpha, grid_spec=spec,
                    dev_min_window_margins=dm, dev_d_clust_scores=dd,
                    dev_table_drift_flags=ddr, dev_page_ok=dok,
                )
            else:
                res_f = calibrate_ocr_3d_split_crc(
                    cm, cd, cdr, cok, r_target=r0, alpha=alpha, grid_spec=spec, split_seed=5000 + trial
                )
            assert res_f.route == "pareto_ltt_fst"
            if res_b.certified:
                bonf_cert += 1
                assert res_b.thresholds is not None
                key_b = (res_b.thresholds.tau_margin, res_b.thresholds.tau_d_clust, res_b.thresholds.use_table_drift)
                if tuple_to_risk[key_b] > r0 + 2e-3:
                    bonf_fp += 1
            if res_h.certified:
                holm_cert += 1
            if res_f.certified:
                fst_cert += 1
                assert res_f.thresholds is not None
                key_f = (res_f.thresholds.tau_margin, res_f.thresholds.tau_d_clust, res_f.thresholds.use_table_drift)
                if tuple_to_risk[key_f] > r0 + 2e-3:
                    fst_fp += 1

        f_rate = fst_cert / float(n_trials)
        b_rate = bonf_cert / float(n_trials)
        h_rate = holm_cert / float(n_trials)
        f_fwer = fst_fp / float(n_trials)
        b_fwer = bonf_fp / float(n_trials)
        assert f_fwer <= fwer_cap, f"FWER violation at N={n_cal}, r0={r0}, dev={has_dev}: {f_fwer}"
        assert b_fwer <= fwer_cap
        results_table[(n_cal, r0, has_dev)] = {
            "bonf_cert": b_rate,
            "holm_cert": h_rate,
            "fst_cert": f_rate,
            "fst_fwer": f_fwer,
        }

    # Verify KILL gate & headline lift at N=120, r0=0.05: Grid-Bonf/Holm 0.0% vs pareto_ltt_fst >= +15 pp (and >= 40% with dev proxy!)
    s_120_dev = results_table[(120, 0.05, True)]
    assert s_120_dev["bonf_cert"] == 0.0
    assert s_120_dev["holm_cert"] == 0.0
    assert s_120_dev["fst_cert"] >= 0.40
    assert (s_120_dev["fst_cert"] - s_120_dev["bonf_cert"]) >= 0.15

    s_120_split = results_table[(120, 0.05, False)]
    assert s_120_split["bonf_cert"] == 0.0
    assert s_120_split["holm_cert"] == 0.0
    assert (s_120_split["fst_cert"] - s_120_split["bonf_cert"]) >= 0.15

    # N=80, r0=0.10 with dev proxy: Bonf/Holm 0.0% (floor=82) vs pareto_ltt_fst >= 60%
    s_80_r10 = results_table[(80, 0.10, True)]
    assert s_80_r10["bonf_cert"] == 0.0
    assert s_80_r10["holm_cert"] == 0.0
    assert s_80_r10["fst_cert"] >= 0.60


def test_strict_disjoint_dev_cal_and_input_validation() -> None:
    """Reject overlapping page IDs, aliased/shared-memory/copied splits, NaN/Inf, and partial dev inputs."""
    rng = np.random.default_rng(707)
    m, d, dr, ok = _sample_ocr_pages(120, rng)

    # 1. Same array object
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_ocr_3d_split_crc(
            m, d, dr, ok,
            dev_min_window_margins=m, dev_d_clust_scores=d, dev_table_drift_flags=dr, dev_page_ok=ok,
        )

    # 2. Overlapping NumPy views
    with pytest.raises(ValueError, match="memory|disjoint"):
        calibrate_ocr_3d_split_crc(
            m[40:], d[40:], dr[40:], ok[40:],
            dev_min_window_margins=m[:60], dev_d_clust_scores=d[:60],
            dev_table_drift_flags=dr[:60], dev_page_ok=ok[:60],
        )

    # 3. Copied identical arrays without IDs
    with pytest.raises(ValueError, match="identical|disjoint"):
        calibrate_ocr_3d_split_crc(
            m, d, dr, ok,
            dev_min_window_margins=m.copy(), dev_d_clust_scores=d.copy(),
            dev_table_drift_flags=dr.copy(), dev_page_ok=ok.copy(),
        )

    # 4. Overlapping page IDs
    dm, dd, ddr, dok = _sample_ocr_pages(40, rng)
    with pytest.raises(ValueError, match="overlapping"):
        calibrate_ocr_3d_split_crc(
            m, d, dr, ok,
            dev_min_window_margins=dm, dev_d_clust_scores=dd,
            dev_table_drift_flags=ddr, dev_page_ok=dok,
            dev_page_ids=[f"p_{i}" for i in range(40)],
            cal_page_ids=[f"p_{i}" for i in range(38, 158)],
        )

    # 5. NaN / Inf / bool / partial dev inputs
    m_nan = m.copy()
    m_nan[3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        calibrate_ocr_3d_split_crc(m_nan, d, dr, ok)

    with pytest.raises(ValueError, match="all be provided"):
        calibrate_ocr_3d_split_crc(m, d, dr, ok, dev_min_window_margins=dm)


def test_fail_closed_runtime_helpers_and_rfc8259_json_roundtrip() -> None:
    """Verify lossless float64 JSON round-trip and fail-closed auto-accept/escalate behavior."""
    rng = np.random.default_rng(808)
    dm, dd, ddr, dok = _sample_ocr_pages(64, rng)
    cm, cd, cdr, cok = _sample_ocr_pages(140, rng)
    res = calibrate_ocr_3d_split_crc(
        cm, cd, cdr, cok,
        r_target=0.05, alpha=0.05,
        dev_min_window_margins=dm, dev_d_clust_scores=dd,
        dev_table_drift_flags=ddr, dev_page_ok=dok,
        dev_page_ids=[f"dev_{i}" for i in range(64)],
        cal_page_ids=[f"cal_{i}" for i in range(140)],
    )
    assert res.certified is True and res.thresholds is not None

    # Strict RFC 8259 JSON round-trip (allow_nan=False) preserves exact float64 thresholds
    raw_json = json.dumps(res.to_dict(), allow_nan=False)
    restored = Ocr3DCalibrationResult.from_dict(json.loads(raw_json))
    assert restored == res

    th = restored.thresholds
    assert th is not None
    # Boundary acceptance & escalation semantics
    assert should_auto_accept_ocr_page(restored, min_window_margin=th.tau_margin, d_clust=th.tau_d_clust - 1e-9, table_drift=False) is True
    assert should_escalate_ocr_page(restored, min_window_margin=th.tau_margin, d_clust=th.tau_d_clust - 1e-9, table_drift=False) is False
    # Exact tie on d_clust (`d_clust == tau_d_clust`) MUST escalate (strict `<`)
    assert should_auto_accept_ocr_page(restored, min_window_margin=th.tau_margin + 1.0, d_clust=th.tau_d_clust, table_drift=False) is False
    # Missing or non-finite runtime signals MUST escalate (fail-closed)
    assert should_auto_accept_ocr_page(restored, min_window_margin=None, d_clust=0.0, table_drift=False) is False
    assert should_auto_accept_ocr_page(restored, min_window_margin=float("nan"), d_clust=0.0, table_drift=False) is False
    assert should_escalate_ocr_page(restored, min_window_margin=5.0, d_clust=float("inf"), table_drift=False) is True

    # Uncertified calibration fails closed on 100% of pages
    res_infeas = calibrate_ocr_3d_split_crc(cm[:30], cd[:30], cdr[:30], cok[:30], r_target=0.05, alpha=0.05)
    assert res_infeas.feasible is False
    assert res_infeas.certified is False
    assert res_infeas.thresholds is None
    assert should_auto_accept_ocr_page(res_infeas, min_window_margin=10.0, d_clust=0.0, table_drift=False) is False
    assert should_escalate_ocr_page(res_infeas, min_window_margin=10.0, d_clust=0.0, table_drift=False) is True


def test_zero_mlx_and_zero_decision_models_imports_under_meta_path_blocker() -> None:
    """Verify `fast_ocr.ocr_cascade_calibration` imports ZERO `mlx` and ZERO `fast_decision_models`."""
    repo_root = Path(__file__).resolve().parents[3]
    shared_src = repo_root / "packages" / "fast-shared" / "src"
    ocr_src = repo_root / "packages" / "fast-ocr" / "src"
    code = (
        "import sys\n"
        "class _BlockForbidden:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in ('mlx', 'fast_decision_models'):\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ImportError(f'{fullname} blocked by test')\n"
        "sys.meta_path.insert(0, _BlockForbidden())\n"
        f"sys.path.insert(0, {str(shared_src)!r})\n"
        f"sys.path.insert(0, {str(ocr_src)!r})\n"
        "import fast_ocr\n"
        "from fast_ocr.ocr_cascade_calibration import calibrate_ocr_3d_split_crc, pareto_ltt_fst\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "assert not any(k == 'fast_decision_models' or k.startswith('fast_decision_models.') for k in sys.modules)\n"
        "print('ZERO_MLX_ZERO_FDM_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "ZERO_MLX_ZERO_FDM_OK"


def test_ocr_3d_blind_review_regressions_p1_and_p2() -> None:
    """Regression coverage for P1-1, P1-2, P2-2, P2-4, and P2-6 in `ocr_cascade_calibration`."""
    rng = np.random.default_rng(2027)
    m, d, dr, ok = _sample_ocr_pages(120, rng)
    perm = rng.permutation(120)

    # P1-1: Disjoint dev & cal pools with identical histograms (shuffled order) + disjoint page IDs MUST succeed!
    res_hist = calibrate_ocr_3d_split_crc(
        m, d, dr, ok,
        r_target=0.10, alpha=0.05,
        dev_min_window_margins=m[perm], dev_d_clust_scores=d[perm],
        dev_table_drift_flags=dr[perm], dev_page_ok=ok[perm],
        dev_page_ids=[f"dev_{i}" for i in range(120)],
        cal_page_ids=[f"cal_{i}" for i in range(120)],
    )
    assert res_hist.executed_branch == "pareto_ltt_fst_devproxy"
    assert res_hist.certified is True

    # P1-2: Intra-split duplicate page IDs rejected in single-pool and two-split modes
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_ocr_3d_split_crc(m, d, dr, ok, cal_page_ids=["same"] * 120)
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_ocr_3d_split_crc(
            m, d, dr, ok,
            dev_min_window_margins=m[perm], dev_d_clust_scores=d[perm],
            dev_table_drift_flags=dr[perm], dev_page_ok=ok[perm],
            dev_page_ids=["same"] * 120,
            cal_page_ids=[f"cal_{i}" for i in range(120)],
        )

    # P2-2: Exact feasible=False <=> certified=False at n_cal = n_fst_min0 - 1 (n=77, r=0.0508)
    m77 = np.full(77, 6.0, dtype=np.float64)
    d77 = np.zeros(77, dtype=np.float64)
    dr77 = np.zeros(77, dtype=bool)
    ok77 = np.ones(77, dtype=bool)
    res_77 = calibrate_ocr_3d_split_crc(m77, d77, dr77, ok77, r_target=0.0508, alpha=0.05, design_frac=0.25)
    assert res_77.n_cal_used == 57
    assert res_77.feasible is False
    assert res_77.certified is False

    # P2-4 & P2-6: RFC 8259 JSON round-trip with +/-inf thresholds AND extreme design_frac=0.999
    inf_spec = Ocr3DGridSpec(
        margin_grid=(-math.inf, 2.0),
        d_clust_grid=(0.10, math.inf),
        use_table_drift_grid=(np.bool_(True), np.bool_(False)),
    )
    res_inf = calibrate_ocr_3d_split_crc(
        m77, d77, dr77, ok77,
        r_target=0.10, alpha=0.05, design_frac=0.999, grid_spec=inf_spec,
        dev_min_window_margins=np.full(20, 5.0), dev_d_clust_scores=np.zeros(20),
        dev_table_drift_flags=np.zeros(20, dtype=bool), dev_page_ok=np.ones(20, dtype=bool),
        dev_page_ids=[f"d{i}" for i in range(20)], cal_page_ids=[f"c{i}" for i in range(77)],
    )
    raw_inf_json = json.dumps(res_inf.to_dict(), allow_nan=False)
    restored_inf = Ocr3DCalibrationResult.from_dict(json.loads(raw_inf_json))
    assert restored_inf == res_inf
    assert math.isinf(restored_inf.diagnostics.m_crit_kl_fst)

    # P2-6: from_dict rejects bool schema_version and NaN r_target
    bad_sv = res_inf.to_dict()
    bad_sv["schema_version"] = True
    with pytest.raises(ValueError, match="schema_version"):
        Ocr3DCalibrationResult.from_dict(bad_sv)
    bad_rt = res_inf.to_dict()
    bad_rt["r_target"] = float("nan")
    with pytest.raises(ValueError, match="r_target"):
        Ocr3DCalibrationResult.from_dict(bad_rt)

    # P2-6: table_drift=True / None gating under use_table_drift=True vs use_table_drift=False
    spec_drift_on = Ocr3DGridSpec(margin_grid=(2.0,), d_clust_grid=(0.20,), use_table_drift_grid=(True,))
    res_on = calibrate_ocr_3d_split_crc(m77, d77, dr77, ok77, r_target=0.10, alpha=0.05, grid_spec=spec_drift_on)
    assert res_on.certified is True and res_on.thresholds is not None and res_on.thresholds.use_table_drift is True
    assert should_auto_accept_ocr_page(res_on, min_window_margin=5.0, d_clust=0.01, table_drift=False) is True
    assert should_auto_accept_ocr_page(res_on, min_window_margin=5.0, d_clust=0.01, table_drift=True) is False
    assert should_auto_accept_ocr_page(res_on, min_window_margin=5.0, d_clust=0.01, table_drift=None) is False
    assert should_escalate_ocr_page(res_on, min_window_margin=5.0, d_clust=0.01, table_drift=True) is True

    spec_drift_off = Ocr3DGridSpec(margin_grid=(2.0,), d_clust_grid=(0.20,), use_table_drift_grid=(False,))
    res_off = calibrate_ocr_3d_split_crc(m77, d77, dr77, ok77, r_target=0.10, alpha=0.05, grid_spec=spec_drift_off)
    assert res_off.certified is True and res_off.thresholds is not None and res_off.thresholds.use_table_drift is False
    assert should_auto_accept_ocr_page(res_off, min_window_margin=5.0, d_clust=0.01, table_drift=True) is True
    assert should_auto_accept_ocr_page(res_off, min_window_margin=5.0, d_clust=0.01, table_drift=None) is True

