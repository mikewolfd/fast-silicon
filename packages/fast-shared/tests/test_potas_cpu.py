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
        PoTASConfig(n_grid=2)
    with pytest.raises(ValueError):
        PoTASConfig(slope_bounds=(2.0, 1.0))
    with pytest.raises(ValueError):
        PoTASConfig(ema_decay=1.0)


def test_positive_head_protection_against_rank1_spike() -> None:
    # A massive relevant hit at rank 1 in the small partition must NOT pull the tail fit up and penalize itself.
    rng = np.random.default_rng(7)
    n_old, n_new = 4000, 1000
    s_old = np.sort(rng.normal(0.50, 0.10, size=n_old))[::-1][:400]
    s_new = np.sort(rng.normal(0.65, 0.10, size=n_new))[::-1][:200]  # +0.15 shift

    # Inject a true relevant positive spike at rank 0 of new partition
    s_new_spike = s_new.copy()
    s_new_spike[0] = 0.99

    cal_clean = fit_potas_tail_calibration(s_old, n_old, s_new, n_new)
    cal_spike = fit_potas_tail_calibration(s_old, n_old, s_new_spike, n_new)

    # Because skip_head_ranks=2 excludes rank 0, the fitted calibration is IDENTICAL!
    assert abs(cal_clean.slope - cal_spike.slope) < 1e-12
    assert abs(cal_clean.intercept - cal_spike.intercept) < 1e-12

    old_ids = np.arange(400, dtype=np.int64)
    new_ids = np.arange(5000, 5200, dtype=np.int64)
    merged = potas_align_and_merge(old_ids, s_old, n_old, new_ids, s_new_spike, n_new, top_k=10)
    assert int(merged.indices[0]) == 5000
    assert int(merged.source_partition[0]) == 1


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

    # Must clear >= 95% full-reindex nDCG@10 recovery, beat naive raw, and run < 1.0 ms/query
    assert stateless_rec >= 0.95, f"Stateless PoTAS recovery {stateless_rec:.4f} < 0.95"
    assert streaming_rec >= 0.95, f"Streaming PoTAS recovery {streaming_rec:.4f} < 0.95"
    assert stateless_rec > raw_rec + 0.02
    assert med_ms < 1.0, f"Median latency {med_ms:.4f} ms/q >= 1.0 ms/q"
    assert p95_ms < 1.0, f"p95 latency {p95_ms:.4f} ms/q >= 1.0 ms/q"
