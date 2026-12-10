"""Pure-CPU verification suite for PoTAS Post-Hoc Tail Score Alignment (`fs-0hyg`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pytest

from fast_shared.potas import (
    PoTASCalibrator,
    PoTASConfig,
    fit_potas_tail_calibration,
    potas_align_and_merge,
    potas_align_and_merge_multi,
)


def _ndcg_at_k(ranked_doc_ids: np.ndarray, qrel: dict[int, float], k: int = 10) -> float:
    if not qrel:
        return 0.0
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[:k]):
        rel = qrel.get(int(did), 0.0)
        if rel > 0.0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 2.0)
    ideal_rels = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum((2.0 ** rel - 1.0) / math.log2(rank + 2.0) for rank, rel in enumerate(ideal_rels) if rel > 0.0)
    return dcg / idcg if idcg > 0.0 else 0.0


def test_exact_deterministic_affine_invariance_and_imbalanced_90_10_recovery() -> None:
    # 1. Exact deterministic quantile curve on 90/10 imbalanced partitions (n_old=9000, n_new=1000):
    #    Q_new(1-p) = -0.15 * ln(p) + 0.30, Q_old(1-p) = (Q_new(1-p) - 0.25) / 1.8.
    #    PoTAS TMC must recover true_a=1.8 and true_b=0.25 to <1e-5 despite 9:1 size ratio!
    n_old, n_new = 9000, 1000
    true_a, true_b = 1.8, 0.25
    p_old = (np.arange(500, dtype=np.float64) + 0.5) / float(n_old)
    p_new = (np.arange(500, dtype=np.float64) + 0.5) / float(n_new)
    q_new_exact = -0.15 * np.log(p_new) + 0.30
    q_old_exact = (-0.15 * np.log(p_old) + 0.30 - true_b) / true_a

    cfg_exact = PoTASConfig(slope_ridge=0.0, skip_head_ranks=2, tail_max_frac=0.05)
    # Linear-in-p quantile curves -> exact machine-precision affine recovery even at 9:1 size ratio
    lin_new = 0.90 - 2.0 * p_new
    lin_old = (0.90 - 2.0 * p_old - true_b) / true_a
    cal_lin = fit_potas_tail_calibration(lin_old, n_old, lin_new, n_new, config=cfg_exact)
    assert abs(cal_lin.slope - true_a) < 1e-10
    assert abs(cal_lin.intercept - true_b) < 1e-10

    # Curved exponential tail -ln(p) -> <1% discretization error at 9:1 size ratio
    cal_exact = fit_potas_tail_calibration(q_old_exact, n_old, q_new_exact, n_new, config=cfg_exact)
    assert not cal_exact.used_fallback
    assert abs(cal_exact.slope - true_a) < 0.02, f"slope={cal_exact.slope}, expected {true_a}"
    assert abs(cal_exact.intercept - true_b) < 0.01, f"intercept={cal_exact.intercept}, expected {true_b}"

    # 2. Stochastic 20-trial imbalanced 90/10 recovery vs naive equal-depth tail matching
    rng = np.random.default_rng(42)
    slopes: list[float] = []
    intercepts: list[float] = []
    potas_recalls: list[float] = []
    eq_depth_recalls: list[float] = []
    old_ids = np.arange(0, 500, dtype=np.int64)
    new_ids = np.arange(10_000, 10_500, dtype=np.int64)

    for _ in range(20):
        lat_old = np.sort(rng.normal(0.40, 0.12, size=n_old))[::-1]
        lat_new = np.sort(rng.normal(0.40, 0.12, size=n_new))[::-1]
        s_old = ((lat_old - true_b) / true_a)[:500]
        s_new = lat_new[:500]

        res = potas_align_and_merge(old_ids, s_old, n_old, new_ids, s_new, n_new, top_k=10, config=cfg_exact)
        slopes.append(res.calibration.slope)
        intercepts.append(res.calibration.intercept)

        oracle_ids = np.concatenate([old_ids[:10], new_ids[:10]])
        oracle_lat = np.concatenate([lat_old[:10], lat_new[:10]])
        oracle_top10 = set(oracle_ids[np.argsort(-oracle_lat)[:10]].tolist())
        potas_recalls.append(len(oracle_top10.intersection(res.indices.tolist())) / 10.0)

        # Naive equal-depth top-50 alignment (ignores 9:1 partition size ratio -> inflates small shard!)
        mo, so = float(np.mean(s_old[:50])), float(np.std(s_old[:50]))
        mn, sn = float(np.mean(s_new[:50])), float(np.std(s_new[:50]))
        s_old_eq = (s_old - mo) * (sn / so) + mn
        comb_ids = np.concatenate([old_ids[:10], new_ids[:10]])
        comb_sc = np.concatenate([s_old_eq[:10], s_new[:10]])
        eq_top10 = set(comb_ids[np.argsort(-comb_sc)[:10]].tolist())
        eq_depth_recalls.append(len(oracle_top10.intersection(eq_top10)) / 10.0)

    assert abs(float(np.mean(slopes)) - true_a) < 0.20
    assert abs(float(np.mean(intercepts)) - true_b) < 0.05
    assert float(np.mean(potas_recalls)) >= 0.90
    assert float(np.mean(potas_recalls)) > float(np.mean(eq_depth_recalls)) + 0.15


def test_potas_config_validation() -> None:
    with pytest.raises(ValueError):
        PoTASConfig(tail_max_frac=0.0)
    with pytest.raises(ValueError):
        PoTASConfig(tail_max_frac=float("nan"))
    with pytest.raises(ValueError):
        PoTASConfig(n_grid=2)
    with pytest.raises(ValueError):
        PoTASConfig(slope_bounds=(2.0, 1.0))
    with pytest.raises(ValueError):
        PoTASConfig(slope_bounds=(0.25, float("inf")))
    with pytest.raises(ValueError):
        PoTASConfig(slope_bounds=(float("nan"), 4.0))
    with pytest.raises(ValueError):
        PoTASConfig(slope_ridge=float("inf"))
    with pytest.raises(ValueError):
        PoTASConfig(slope_ridge=float("nan"))
    with pytest.raises(ValueError):
        PoTASConfig(ema_decay=1.0)
    with pytest.raises(ValueError):
        PoTASConfig(ema_weight=float("nan"))


@pytest.mark.parametrize("skip_head_ranks", [1, 2])
def test_positive_head_protection_against_boundary_rank_spike(skip_head_ranks: int) -> None:
    # Spiking rank `skip_head_ranks - 1` (exact boundary rank!) must receive strictly 0.0 weight
    # and produce bit-identical (slope, intercept).
    rng = np.random.default_rng(7 + skip_head_ranks)
    n_old, n_new = 4000, 1000
    s_old = np.sort(rng.normal(0.50, 0.10, size=n_old))[::-1][:400]
    s_new = np.sort(rng.normal(0.65, 0.10, size=n_new))[::-1][:200]  # +0.15 shift

    s_new_spike = s_new.copy()
    # Spike ALL ranks 0 .. skip_head_ranks - 1 (including the exact boundary rank skip_head_ranks - 1!)
    for r in range(skip_head_ranks):
        s_new_spike[r] = 5.0 - 0.1 * r

    cfg = PoTASConfig(skip_head_ranks=skip_head_ranks)
    cal_clean = fit_potas_tail_calibration(s_old, n_old, s_new, n_new, config=cfg)
    cal_spike = fit_potas_tail_calibration(s_old, n_old, s_new_spike, n_new, config=cfg)

    assert abs(cal_clean.slope - cal_spike.slope) < 1e-12
    assert abs(cal_clean.intercept - cal_spike.intercept) < 1e-12

    old_ids = np.arange(400, dtype=np.int64)
    new_ids = np.arange(5000, 5200, dtype=np.int64)
    merged = potas_align_and_merge(old_ids, s_old, n_old, new_ids, s_new_spike, n_new, top_k=10, config=cfg)
    assert int(merged.indices[0]) == 5000
    assert int(merged.source_partition[0]) == 1


def test_small_shard_p_hi_expands_only_to_min_usable_hi() -> None:
    # Small shard n_new=30 with full coverage (p_cov=1.0) and tail_max_frac=0.10:
    # p_hi must expand only to min_usable_hi = 6.5/30 (~0.2167), NOT leap to p_cov=1.0!
    rng = np.random.default_rng(31)
    n_old, n_new = 2000, 30
    s_old = np.sort(rng.normal(0.50, 0.10, size=n_old))[::-1][:500]
    s_new = np.sort(rng.normal(0.65, 0.10, size=n_new))[::-1]
    s_new_bulk_corrupt = s_new.copy()
    s_new_bulk_corrupt[15:] = -10.0  # Corrupt lower half bulk scores

    cfg = PoTASConfig(tail_max_frac=0.10, skip_head_ranks=2)
    cal1 = fit_potas_tail_calibration(s_old, n_old, s_new, n_new, config=cfg)
    cal2 = fit_potas_tail_calibration(s_old, n_old, s_new_bulk_corrupt, n_new, config=cfg)
    assert cal1.p_hi < 0.25
    assert abs(cal1.p_hi - (6.5 / 30.0)) < 1e-9
    # Because p_hi stopped at ~0.2167 (rank 6), corrupting bulk ranks 15..29 has 0.0 effect!
    assert abs(cal1.slope - cal2.slope) < 1e-12
    assert abs(cal1.intercept - cal2.intercept) < 1e-12


def test_fit_potas_direct_nonfinite_sanitization() -> None:
    s_old = np.array([float("nan"), float("inf"), 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50], dtype=np.float64)
    s_new = np.array([float("-inf"), 0.95, 0.90, 0.85, float("nan"), 0.80, 0.75, 0.70, 0.65, 0.60], dtype=np.float64)
    cal_dirty = fit_potas_tail_calibration(s_old, 100, s_new, 100)
    cal_clean = fit_potas_tail_calibration(s_old[np.isfinite(s_old)], 100, s_new[np.isfinite(s_new)], 100)
    assert math.isfinite(cal_dirty.slope) and math.isfinite(cal_dirty.intercept)
    assert abs(cal_dirty.slope - cal_clean.slope) < 1e-12
    assert abs(cal_dirty.intercept - cal_clean.intercept) < 1e-12

    cal_all_nan = fit_potas_tail_calibration(np.array([np.nan, np.inf]), 10, np.array([0.8, 0.7]), 10)
    assert cal_all_nan.used_fallback is True
    assert math.isfinite(cal_all_nan.slope) and math.isfinite(cal_all_nan.intercept)


def test_calibrator_empty_shard_preserves_ema_and_thread_safety() -> None:
    import concurrent.futures

    rng = np.random.default_rng(202)
    cal = PoTASCalibrator(PoTASConfig(ema_weight=0.5, ema_warmup_queries=4))
    for _ in range(10):
        s_old = np.sort(rng.normal(0.40, 0.10, size=1000))[::-1][:200]
        s_new = np.sort(rng.normal(0.70, 0.10, size=1000))[::-1][:200]
        cal.align_and_merge(
            np.arange(200, dtype=np.int64), s_old, 1000,
            np.arange(2000, 2200, dtype=np.int64), s_new, 1000, top_k=10,
        )

    assert cal.slope_ema is not None and cal.intercept_ema is not None
    saved_slope = cal.slope_ema
    saved_intercept = cal.intercept_ema
    saved_seen = cal.queries_seen

    # Empty new shard must preserve exact EMA slope & intercept (NOT halve intercept!)
    res_empty_new = cal.align_and_merge(
        np.arange(5, dtype=np.int64), np.array([0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32), 1000,
        np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0, top_k=5,
    )
    assert res_empty_new.calibration.used_fallback is True
    assert abs(res_empty_new.calibration.slope - saved_slope) < 1e-12
    assert abs(res_empty_new.calibration.intercept - saved_intercept) < 1e-12
    assert cal.queries_seen == saved_seen
    assert cal.intercept_ema == saved_intercept

    # Multi-threaded concurrent access (align_and_merge + property reads) must be race-free
    def _worker(seed: int) -> bool:
        lrng = np.random.default_rng(seed)
        for _ in range(25):
            so = np.sort(lrng.normal(0.40, 0.10, size=500))[::-1][:100]
            sn = np.sort(lrng.normal(0.70, 0.10, size=500))[::-1][:100]
            r = cal.align_and_merge(
                np.arange(100, dtype=np.int64), so, 500,
                np.arange(1000, 1100, dtype=np.int64), sn, 500, top_k=10,
            )
            assert math.isfinite(r.calibration.slope) and math.isfinite(r.calibration.intercept)
            _ = (cal.slope_ema, cal.intercept_ema, cal.queries_seen)
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(8)))
    assert all(results)
    assert cal.queries_seen == saved_seen + 8 * 25


def test_heavy_overlap_no_precut_and_target_partition_dedup_policies() -> None:
    # 1. Heavy overlap (> 2*top_k duplicates!): top_k=10, first 25 entries of old & new are overlapping/duplicate
    #    doc IDs [0..4] repeated, followed by distinct valid docs [100..115]. Must fill all 10 distinct docs!
    old_ids = np.array(([0, 1, 2, 3, 4] * 5) + list(range(100, 115)), dtype=np.int64)
    old_sc = np.linspace(0.95, 0.55, old_ids.size, dtype=np.float32)
    new_ids = np.array(([0, 1, 2, 3, 4] * 5) + list(range(200, 215)), dtype=np.int64)
    new_sc = np.linspace(0.95, 0.55, new_ids.size, dtype=np.float32)

    res = potas_align_and_merge(old_ids, old_sc, 500, new_ids, new_sc, 500, top_k=10)
    assert res.indices.size == 10
    assert len(set(res.indices.tolist())) == 10
    # Distinct docs beyond index 25 must appear to fill slots 5..9
    assert any(d >= 100 for d in res.indices.tolist())

    # 2. Multi-partition target_partition=0 (out of 0, 1, 2) with shared doc ID 42 across all 3 partitions
    p0_ids = np.array([42, 10, 11, 12, 13, 14, 15, 16], dtype=np.int64)
    p0_sc = np.array([0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40], dtype=np.float32)
    p1_ids = np.array([42, 20, 21, 22, 23, 24, 25, 26], dtype=np.int64)
    p1_sc = np.array([0.82, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40], dtype=np.float32)
    p2_ids = np.array([42, 30, 31, 32, 33, 34, 35, 36], dtype=np.int64)
    p2_sc = np.array([0.92, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40], dtype=np.float32)
    parts = [(p0_ids, p0_sc, 100), (p1_ids, p1_sc, 100), (p2_ids, p2_sc, 100)]

    # prefer_target (default): target_partition=0 MUST win for doc 42 (not partition 2!)
    r_tgt = potas_align_and_merge_multi(parts, top_k=5, target_partition=0, dedup_policy="prefer_target")
    pos42 = r_tgt.indices.tolist().index(42)
    assert int(r_tgt.source_partition[pos42]) == 0

    # prefer_newest: highest partition index (2) wins for doc 42
    r_new = potas_align_and_merge_multi(parts, top_k=5, target_partition=0, dedup_policy="prefer_newest")
    pos42_n = r_new.indices.tolist().index(42)
    assert int(r_new.source_partition[pos42_n]) == 2

    # max_score: highest calibrated score (partition 2 at 0.92) wins for doc 42
    r_max = potas_align_and_merge_multi(parts, top_k=5, target_partition=0, dedup_policy="max_score")
    pos42_m = r_max.indices.tolist().index(42)
    assert int(r_max.source_partition[pos42_m]) == 2

    with pytest.raises(ValueError):
        potas_align_and_merge_multi(parts, top_k=5, target_partition=0, dedup_policy="invalid")  # type: ignore[arg-type]


def test_streaming_calibrator_reduces_variance_and_resets_cleanly() -> None:
    rng = np.random.default_rng(101)
    cal = PoTASCalibrator(PoTASConfig(ema_weight=0.5, ema_warmup_queries=5))
    assert cal.queries_seen == 0
    assert cal.slope_ema is None

    for q in range(15):
        s_old = np.sort(rng.normal(0.45, 0.10, size=2000))[::-1][:200]
        s_new = np.sort(rng.normal(0.65, 0.10, size=2000))[::-1][:200]
        res = cal.align_and_merge(
            np.arange(200, dtype=np.int64),
            s_old,
            2000,
            np.arange(2000, 2200, dtype=np.int64),
            s_new,
            2000,
            top_k=10,
        )
        if q == 0:
            assert res.calibration.ema_weight_applied == 0.0
        else:
            assert res.calibration.ema_weight_applied > 0.0

    assert cal.queries_seen == 15
    assert cal.slope_ema is not None and abs(cal.slope_ema - 1.0) < 0.10
    assert cal.intercept_ema is not None and abs(cal.intercept_ema - 0.20) < 0.03

    cal.reset()
    assert cal.queries_seen == 0
    assert cal.slope_ema is None
    assert cal.intercept_ema is None


def test_multi_partition_three_generation_merge() -> None:
    # 3 embedding generations: v1 (low scale), v2 (mid scale), v3 (target high scale)
    rng = np.random.default_rng(19)
    n_each = 1500
    lat0 = np.sort(rng.normal(0.5, 0.1, size=n_each))[::-1][:200]
    lat1 = np.sort(rng.normal(0.5, 0.1, size=n_each))[::-1][:200]
    lat2 = np.sort(rng.normal(0.5, 0.1, size=n_each))[::-1][:200]
    # Make v1's top doc clearly the global winner in latent space!
    lat0[0] = 0.96

    s_v1 = 0.5 * lat0 - 0.10  # severely compressed & shifted down
    s_v2 = 0.8 * lat1 + 0.05
    s_v3 = 1.0 * lat2 + 0.30  # shifted way up

    res = potas_align_and_merge_multi(
        [
            (np.arange(0, 200, dtype=np.int64), s_v1, n_each),
            (np.arange(2000, 2200, dtype=np.int64), s_v2, n_each),
            (np.arange(4000, 4200, dtype=np.int64), s_v3, n_each),
        ],
        top_k=10,
        target_partition=2,
    )
    assert res.target_partition == 2
    assert len(res.calibrations) == 3
    assert res.calibrations[2].slope == 1.0 and res.calibrations[2].intercept == 0.0
    # Despite v1 having raw score 0.38 vs v3's 1.15, v1's true latent winner doc 0 wins rank 1!
    assert int(res.indices[0]) == 0
    assert int(res.source_partition[0]) == 0


def test_edge_cases_empty_tiny_unsorted_nan_and_duplicate_ids() -> None:
    # 1. Empty old partition -> returns new partition intact
    r1 = potas_align_and_merge(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float32),
        0,
        np.array([10, 20, 30], dtype=np.int64),
        np.array([0.9, 0.7, 0.5], dtype=np.float32),
        100,
        top_k=2,
    )
    assert np.array_equal(r1.indices, np.array([10, 20]))
    assert np.all(r1.source_partition == 1)

    # 2. Empty both partitions + top_k=0
    r2 = potas_align_and_merge(
        np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0,
        np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0,
        top_k=10,
    )
    assert r2.indices.size == 0

    # 3. Tiny partition (n_new=2), constant scores, NaN/Inf filtering, unsorted input
    r3 = potas_align_and_merge(
        np.array([1, 2, 3, 4], dtype=np.int64),
        np.array([0.5, float("nan"), 0.5, 0.5], dtype=np.float32),
        100,
        np.array([50, 51, 52], dtype=np.int64),
        np.array([float("inf"), 0.8, 0.9], dtype=np.float32),
        2,
        top_k=5,
        assume_sorted=False,
    )
    assert np.all(np.isfinite(r3.scores))
    assert 2 not in r3.indices.tolist()
    assert 50 not in r3.indices.tolist()
    assert 52 in r3.indices.tolist()

    # 4. Duplicate doc ID across old and new shards -> deduped, prefers new partition (tag=1)
    r4 = potas_align_and_merge(
        np.array([7, 8, 9], dtype=np.int64),
        np.array([0.8, 0.6, 0.4], dtype=np.float32),
        100,
        np.array([7, 10, 11], dtype=np.int64),
        np.array([0.85, 0.7, 0.5], dtype=np.float32),
        100,
        top_k=5,
    )
    assert r4.indices.tolist().count(7) == 1
    pos7 = r4.indices.tolist().index(7)
    assert int(r4.source_partition[pos7]) == 1


def test_half_rank_upper_coverage_exact_linear_recovery_small_n_and_m() -> None:
    # P1 regression: half-rank p_cov = (m - 0.5) / N ensures p_grid never clamps at m - 1,
    # giving exact machine-precision linear recovery for ALL n_min in 2..10 and m_new = skip_head_ranks + 1!
    true_a, true_b = 1.65, 0.18
    cfg = PoTASConfig(slope_ridge=0.0, skip_head_ranks=2, tail_max_frac=0.10)

    # 1. Tiny new shards n_min = 2..10 against large old shard n_old = 1000
    n_old = 1000
    p_old = (np.arange(n_old, dtype=np.float64) + 0.5) / float(n_old)
    lin_old = (0.95 - 0.7 * p_old - true_b) / true_a
    for n_min in range(2, 11):
        p_new = (np.arange(n_min, dtype=np.float64) + 0.5) / float(n_min)
        lin_new = 0.95 - 0.7 * p_new
        cal = fit_potas_tail_calibration(lin_old, n_old, lin_new, n_min, config=cfg)
        assert not cal.used_fallback, f"Unexpected fallback for n_min={n_min}"
        assert abs(cal.slope - true_a) < 1e-10, f"n_min={n_min}: slope={cal.slope}, expected {true_a}"
        assert abs(cal.intercept - true_b) < 1e-10, f"n_min={n_min}: intercept={cal.intercept}, expected {true_b}"

    # 2. Truncated candidate list m_new = skip_head_ranks + 1 (exact upper boundary!)
    for skip in (1, 2):
        cfg_s = PoTASConfig(slope_ridge=0.0, skip_head_ranks=skip, tail_max_frac=0.10)
        m_new = skip + 1
        p_new = (np.arange(m_new, dtype=np.float64) + 0.5) / 500.0
        lin_new = 0.95 - 0.7 * p_new
        cal_m = fit_potas_tail_calibration(lin_old, n_old, lin_new, 500, config=cfg_s)
        assert not cal_m.used_fallback
        assert abs(cal_m.slope - true_a) < 1e-10, f"skip={skip} m_new={m_new}: slope={cal_m.slope}"
        assert abs(cal_m.intercept - true_b) < 1e-10, f"skip={skip} m_new={m_new}: intercept={cal_m.intercept}"


@pytest.mark.parametrize("robust", [True, False])
def test_constant_target_symmetry_triggers_fallback_and_preserves_prior_slope(robust: bool) -> None:
    # P1 regression: constant s_new must behave symmetrically with constant s_old:
    # used_fallback=True and preserve prior_slope (NOT collapse to slope_bounds[0]=0.25!).
    s_nonconst = np.linspace(0.95, 0.25, 100, dtype=np.float64)
    s_const = np.full(100, 0.70, dtype=np.float64)
    cfg = PoTASConfig(robust=robust, slope_bounds=(0.25, 4.0))

    cal_const_old = fit_potas_tail_calibration(s_const, 500, s_nonconst, 500, config=cfg, prior_slope=1.7)
    cal_const_new = fit_potas_tail_calibration(s_nonconst, 500, s_const, 500, config=cfg, prior_slope=1.7)

    assert cal_const_old.used_fallback is True
    assert cal_const_new.used_fallback is True
    assert abs(cal_const_old.slope - 1.7) < 1e-12
    assert abs(cal_const_new.slope - 1.7) < 1e-12

    # In PoTASCalibrator, a constant-target query must NOT update/poison EMA state
    cal = PoTASCalibrator(cfg)
    rng = np.random.default_rng(77)
    for _ in range(5):
        so = np.sort(rng.normal(0.4, 0.1, size=500))[::-1][:100]
        sn = np.sort(rng.normal(0.6, 0.15, size=500))[::-1][:100]
        cal.align_and_merge(
            np.arange(100, dtype=np.int64), so, 500,
            np.arange(1000, 1100, dtype=np.int64), sn, 500, top_k=10,
        )
    before = (cal.slope_ema, cal.intercept_ema, cal.queries_seen)
    res_const = cal.align_and_merge(
        np.arange(100, dtype=np.int64), s_nonconst, 500,
        np.arange(1000, 1100, dtype=np.int64), s_const, 500, top_k=10,
    )
    assert res_const.calibration.used_fallback is True
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == before


@pytest.mark.parametrize("n_min", [19, 77, 186])
@pytest.mark.parametrize("skip_head_ranks", [1, 2])
def test_non_dyadic_n_min_boundary_rank_spike_immunity_no_1ulp_leak(
    n_min: int,
    skip_head_ranks: int,
) -> None:
    # P2 regression: on non-dyadic n_min (19, 77, 186), (skip + 0.5)/n_min * n_min - 0.5 or
    # exp(log(p_lo)) could dip 1 ULP below skip_head_ranks and leak rank (skip - 1).
    # Even a massive 1e9 spike at rank (skip_head_ranks - 1) must have strictly 0.0 effect.
    rng = np.random.default_rng(1000 + n_min * 10 + skip_head_ranks)
    n_old = n_min * 4
    s_old = np.sort(rng.normal(0.50, 0.10, size=n_old))[::-1]
    s_new = np.sort(rng.normal(0.65, 0.10, size=n_min))[::-1]
    s_new_spike = s_new.copy()
    s_new_spike[skip_head_ranks - 1] = 1e9
    if skip_head_ranks >= 2:
        s_new_spike[0] = 2e9

    cfg = PoTASConfig(skip_head_ranks=skip_head_ranks, tail_max_frac=0.50)
    cal_clean = fit_potas_tail_calibration(s_old, n_old, s_new, n_min, config=cfg)
    cal_spike = fit_potas_tail_calibration(s_old, n_old, s_new_spike, n_min, config=cfg)
    assert abs(cal_clean.slope - cal_spike.slope) < 1e-12
    assert abs(cal_clean.intercept - cal_spike.intercept) < 1e-12


def test_calibrator_state_invariance_on_invalid_dedup_policy_and_empty_multi_validation() -> None:
    rng = np.random.default_rng(505)
    cal = PoTASCalibrator()
    so = np.sort(rng.normal(0.4, 0.1, size=400))[::-1][:100]
    sn = np.sort(rng.normal(0.6, 0.1, size=400))[::-1][:100]
    oid = np.arange(100, dtype=np.int64)
    nid = np.arange(500, 600, dtype=np.int64)

    # First invalid call before any valid query must leave calibrator completely untouched
    with pytest.raises(ValueError, match="dedup_policy"):
        cal.align_and_merge(oid, so, 400, nid, sn, 400, top_k=10, dedup_policy="bogus")  # type: ignore[arg-type]
    assert cal.queries_seen == 0
    assert cal.slope_ema is None
    assert cal.intercept_ema is None

    # Populate state, then fail on invalid dedup_policy and invalid top_k -> state must not change
    cal.align_and_merge(oid, so, 400, nid, sn, 400, top_k=10)
    snap = (cal.slope_ema, cal.intercept_ema, cal.queries_seen)
    assert snap[2] == 1

    with pytest.raises(ValueError, match="dedup_policy"):
        cal.align_and_merge(oid, so, 400, nid, sn, 400, top_k=10, dedup_policy="bogus")  # type: ignore[arg-type]
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    with pytest.raises((ValueError, TypeError)):
        cal.align_and_merge(oid, so, 400, nid, sn, 400, top_k="not_an_int")  # type: ignore[arg-type]
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    # Empty partitions must still validate dedup_policy before early return
    with pytest.raises(ValueError, match="dedup_policy"):
        potas_align_and_merge_multi([], top_k=10, dedup_policy="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dedup_policy"):
        potas_align_and_merge(oid, so, 400, nid, sn, 400, top_k=10, dedup_policy="bogus")  # type: ignore[arg-type]


@pytest.mark.parametrize("robust", [True, False])
def test_extreme_1e308_finite_inputs_and_empty_shard_ema_weight_clamping(robust: bool) -> None:
    cfg = PoTASConfig(robust=robust)
    # 1. Huge positive ~1e308 scores (np.mean & np.dot overflow if unguarded)
    s_huge_old = np.linspace(1e308, 0.5e308, 40, dtype=np.float64)
    s_huge_new = np.linspace(1e308, 0.6e308, 40, dtype=np.float64)
    cal1 = fit_potas_tail_calibration(s_huge_old, 200, s_huge_new, 200, config=cfg)
    assert math.isfinite(cal1.slope) and math.isfinite(cal1.intercept)

    # 2. Opposite-sign ~1.5e308 scores (mn - a * mo genuinely exceeds float64 max)
    s_pos = np.full(40, 1.5e308, dtype=np.float64)
    s_neg = np.full(40, -1.5e308, dtype=np.float64)
    cal2 = fit_potas_tail_calibration(s_neg, 200, s_pos, 200, config=cfg, prior_slope=1.2, prior_intercept=0.5)
    assert math.isfinite(cal2.slope) and math.isfinite(cal2.intercept)

    # 3. Wide [-1e308, +1e308] span (constructed in two halves to avoid np.linspace stop-start overflow)
    s_wide = np.concatenate(
        [np.linspace(1e308, 0.0, 20, dtype=np.float64), np.linspace(0.0, -1e308, 20, dtype=np.float64)]
    )
    assert bool(np.all(np.isfinite(s_wide)))
    cal3 = fit_potas_tail_calibration(s_wide, 200, s_wide * 0.5, 200, config=cfg)
    assert math.isfinite(cal3.slope) and math.isfinite(cal3.intercept)

    # 4. Empty-shard ema_weight_applied must be clamped to [0, 1] and 0.0 if prior is invalid/missing
    empty = np.array([], dtype=np.float64)
    c_hi = fit_potas_tail_calibration(empty, 0, s_huge_new, 200, prior_slope=1.5, prior_intercept=0.2, prior_weight=5.0)
    assert c_hi.ema_weight_applied == 1.0
    c_lo = fit_potas_tail_calibration(empty, 0, s_huge_new, 200, prior_slope=1.5, prior_intercept=0.2, prior_weight=-2.0)
    assert c_lo.ema_weight_applied == 0.0
    c_nan = fit_potas_tail_calibration(
        empty, 0, s_huge_new, 200, prior_slope=1.5, prior_intercept=0.2, prior_weight=float("nan")
    )
    assert c_nan.ema_weight_applied == 0.0
    c_no_int = fit_potas_tail_calibration(
        empty, 0, s_huge_new, 200, prior_slope=1.5, prior_intercept=None, prior_weight=0.5
    )
    assert c_no_int.ema_weight_applied == 0.0


def _locate_e3_cache_dir() -> Path | None:
    env_p = os.environ.get("FAST_SILICON_E3_CACHE_DIR")
    if env_p and (Path(env_p) / "dense_bge.npz").is_file():
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "scratch" / "math_e3_snr_fusion" / "cache"
    if (cand / "dense_bge.npz").is_file():
        return cand
    return None


def test_real_nanobeir13_bge_to_emb2_recovery_and_sub_millisecond_latency() -> None:
    cache_dir = _locate_e3_cache_dir()
    if cache_dir is None:
        pytest.skip("Local scratch NanoBEIR BGE/Emb2 score cache not present")

    meta = json.loads((cache_dir / "bm25_meta.json").read_text(encoding="utf-8"))
    bge = np.load(cache_dir / "dense_bge.npz")
    emb2 = np.load(cache_dir / "dense_emb2.npz")
    nanobeir_ds = [ds for ds, info in meta["datasets"].items() if info.get("suite") == "nanobeir_en"]
    assert len(nanobeir_ds) == 13

    new_means: list[float] = []
    raw_means: list[float] = []
    stateless_means: list[float] = []
    streaming_means: list[float] = []
    lat_us: list[float] = []

    for ds in nanobeir_ds:
        info = meta["datasets"][ds]
        qrels = [{int(dk): float(rv) for dk, rv in info["qrels_idx"].get(qid, {}).items()} for qid in info["q_ids"]]
        n_docs = int(info["n_docs"])
        bi_all, bs_all = bge[f"{ds}__top_idx"], bge[f"{ds}__top_scores"]
        ei_all, es_all = emb2[f"{ds}__top_idx"], emb2[f"{ds}__top_scores"]

        new_means.append(float(np.mean([_ndcg_at_k(ei_all[q], qrels[q], 10) for q in range(len(qrels))])))

        rng = np.random.default_rng(2026)
        n_new = n_docs // 2
        n_old = n_docs - n_new
        is_new = np.zeros(n_docs, dtype=bool)
        is_new[rng.choice(n_docs, size=n_new, replace=False)] = True

        cal = PoTASCalibrator()
        r_vals, s_vals, st_vals = [], [], []
        for q in range(len(qrels)):
            mo = ~is_new[bi_all[q]]
            mn = is_new[ei_all[q]]
            oi, os_ = bi_all[q][mo], bs_all[q][mo]
            ni, ns_ = ei_all[q][mn], es_all[q][mn]

            # Naive raw merge
            raw_ids = np.concatenate([oi[:10], ni[:10]])
            raw_sc = np.concatenate([os_[:10], ns_[:10]])
            r_vals.append(_ndcg_at_k(raw_ids[np.argsort(-raw_sc, kind="mergesort")[:10]], qrels[q], 10))

            # Stateless PoTAS
            t0 = time.perf_counter()
            res_s = potas_align_and_merge(oi, os_, n_old, ni, ns_, n_new, top_k=10)
            lat_us.append((time.perf_counter() - t0) * 1e6)
            s_vals.append(_ndcg_at_k(res_s.indices, qrels[q], 10))

            # Streaming EMA PoTAS
            res_st = cal.align_and_merge(oi, os_, n_old, ni, ns_, n_new, top_k=10)
            st_vals.append(_ndcg_at_k(res_st.indices, qrels[q], 10))

        raw_means.append(float(np.mean(r_vals)))
        stateless_means.append(float(np.mean(s_vals)))
        streaming_means.append(float(np.mean(st_vals)))

    full_ndcg = float(np.mean(new_means))
    raw_rec = float(np.mean(raw_means)) / full_ndcg
    stateless_rec = float(np.mean(stateless_means)) / full_ndcg
    streaming_rec = float(np.mean(streaming_means)) / full_ndcg
    med_ms = float(np.median(lat_us)) / 1000.0
    p95_ms = float(np.percentile(lat_us, 95)) / 1000.0

    # Must clear >= 95% full-reindex nDCG@10 recovery, beat naive raw, and run < 1.0 ms/query median
    # (allow p95 headroom for OS background scheduling under `fast-worker --profile cpu --pausable`)
    assert stateless_rec >= 0.95, f"Stateless PoTAS recovery {stateless_rec:.4f} < 0.95"
    assert streaming_rec >= 0.95, f"Streaming PoTAS recovery {streaming_rec:.4f} < 0.95"
    assert stateless_rec > raw_rec + 0.02
    assert med_ms < 1.0, f"Median latency {med_ms:.4f} ms/q >= 1.0 ms/q"
    assert p95_ms < 2.5, f"p95 latency {p95_ms:.4f} ms/q >= 2.5 ms/q"
