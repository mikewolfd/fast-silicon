"""Pure-CPU verification suite for fs-p1ec: PoTAS wiring in CompactRetrievalIndex & HybridRetrievalPipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import concurrent.futures
from dataclasses import fields as dataclass_fields
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

from fast_shared.hybrid_retrieval import (
    BM25Index,
    HybridRetrievalPipeline,
    HybridSearchHit,
    VALID_FUSION_MODES,
    rrf_fuse,
    tmm_cc_fuse,
)
import fast_shared.hybrid_retrieval as hr_mod
from fast_shared.potas import (
    PoTASCalibrator,
    PoTASConfig,
    potas_align_and_merge,
    potas_align_and_merge_multi,
)
from fast_shared.retrieval_index import (
    EMB2_Q512_QR_VECTOR_SPACE,
    CompactRetrievalIndex,
)
import fast_shared.retrieval_index as ri_mod


class _FakeLayaBackend:
    """Deterministic Laya-compatible test double for pure-CPU rerank wiring tests."""

    def __init__(self, score_fn: Any) -> None:
        self._score_fn = score_fn
        self.calls: int = 0

    def encode_items_for_state(
        self,
        state: Any,
        qdefs: Sequence[Mapping[str, Any]],
        *,
        max_len: int | None = None,
        on_truncate: str = "ignore",
    ) -> list[dict[str, Any]]:
        _ = (max_len, on_truncate)
        self.calls += 1
        return [{"state": state, "qdef": dict(qd)} for qd in qdefs]

    def score_noul_batch(self, encoded_items: Sequence[Mapping[str, Any]]) -> list[float]:
        return [float(self._score_fn(it["state"], it["qdef"])) for it in encoded_items]


class _NoFilterIndex:
    """Minimal vector index double without allow_mask/allow_ids support to test fail-closed behavior."""

    def __init__(self, n_docs: int, dim: int) -> None:
        self.num_docs = n_docs
        self.dim = dim

    def search(self, query_vecs: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        q2 = query_vecs[None, :] if query_vecs.ndim == 1 else query_vecs
        qn = int(q2.shape[0])
        take = min(k, self.num_docs)
        idx = np.full((qn, k), -1, dtype=np.int32)
        sc = np.full((qn, k), -1e30, dtype=np.float32)
        if take > 0:
            idx[:, :take] = np.arange(take, dtype=np.int32)[None, :]
            sc[:, :take] = np.linspace(0.9, 0.1, take, dtype=np.float32)[None, :]
        return idx, sc


def _ndcg_at_k(ranked_doc_ids: Sequence[int] | np.ndarray, qrel: Mapping[int, float], k: int = 10) -> float:
    if not qrel:
        return 0.0
    dcg = 0.0
    ids = ranked_doc_ids.tolist() if isinstance(ranked_doc_ids, np.ndarray) else list(ranked_doc_ids)
    for rank, did in enumerate(ids[:k]):
        if int(did) < 0:
            continue
        rel = float(qrel.get(int(did), 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 2.0)
    ideal_rels = sorted((float(v) for v in qrel.values() if float(v) > 0.0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 2.0) for rank, rel in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0.0 else 0.0


def _assert_multi_result_equal(a: Any, b: Any) -> None:
    assert np.array_equal(a.indices, b.indices)
    assert np.array_equal(a.scores, b.scores)
    assert np.array_equal(a.source_partition, b.source_partition)
    assert a.calibrations == b.calibrations
    assert a.target_partition == b.target_partition


def _unit_vecs(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    arr = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def test_imports_zero_mlx_zero_scipy_and_schema_preserved() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    assert Path(ri_mod.__file__).resolve().is_relative_to(repo_root)
    assert Path(hr_mod.__file__).resolve().is_relative_to(repo_root)

    # Preserve HybridRetrievalPipeline fusion modes & HybridSearchHit dataclass field contract
    assert VALID_FUSION_MODES == frozenset({"rrf", "tmm_cc"})
    hit_fields = [f.name for f in dataclass_fields(HybridSearchHit)]
    assert hit_fields[:4] == ["doc_idx", "doc_id", "score", "rrf_score"]
    assert hit_fields[-1] == "fusion_mode"

    # Clean subprocess audit: zero mlx and zero scipy on import and PoTAS execution
    pkg_src = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        f"import sys; sys.path.insert(0, {pkg_src!r}); "
        "import numpy as np; "
        "import fast_shared.retrieval_index as ri; "
        "import fast_shared.hybrid_retrieval as hr; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules and 'scipy' not in sys.modules; "
        "rng = np.random.default_rng(1); "
        "v0 = rng.standard_normal((40, 32)).astype(np.float32); "
        "v1 = rng.standard_normal((20, 48)).astype(np.float32); "
        "i0 = ri.CompactRetrievalIndex(v0, mode='int8', cpu_backend='numpy'); "
        "i1 = ri.CompactRetrievalIndex(v1, mode='int8', cpu_backend='numpy'); "
        "q0 = rng.standard_normal((32,)).astype(np.float32); "
        "q1 = rng.standard_normal((48,)).astype(np.float32); "
        "ids, sc = ri.CompactRetrievalIndex.search_partitions([i0, i1], [q0, q1], k=5, doc_id_maps=[np.arange(40), np.arange(40, 60)]); "
        "assert ids.shape == (5,) and sc.shape == (5,); "
        "bm25 = hr.BM25Index([f'doc {j} clause alpha' for j in range(60)], cpu_backend='numpy'); "
        "pipe = hr.HybridRetrievalPipeline(dense_partitions=[i0, i1], dense_partition_doc_ids=[np.arange(40), np.arange(40, 60)], bm25_index=bm25); "
        "h_i, h_s = pipe.search('clause alpha', [q0, q1], k=5, mode='hybrid'); "
        "assert h_i.shape == (5,) and h_s.shape == (5,); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules and 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_default_single_index_and_hybrid_bit_identical_zero_extra_bytes() -> None:
    rng = np.random.default_rng(2026)
    n_docs, dim = 96, 64
    vecs = _unit_vecs(rng, n_docs, dim)
    q = _unit_vecs(rng, 4, dim)

    # Zero extra vector bytes across all CompactRetrievalIndex modes
    idx_i8 = CompactRetrievalIndex(vecs, mode="int8", cpu_backend="numpy")
    assert idx_i8.nbytes == n_docs * dim * 1 + n_docs * 2
    idx_fp16 = CompactRetrievalIndex(vecs, mode="fp16", cpu_backend="numpy")
    assert idx_fp16.nbytes == n_docs * dim * 2
    idx_fp32 = CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy")
    assert idx_fp32.nbytes == n_docs * dim * 4

    # Single-partition search_partitions matches single-index search bit-for-bit (1D and 2D)
    s1_i, s1_s = idx_fp32.search(q[0], k=10)
    p1_i, p1_s = CompactRetrievalIndex.search_partitions([idx_fp32], q[0], k=10, candidate_k=n_docs)
    assert np.array_equal(s1_i, p1_i)
    assert np.array_equal(s1_s, p1_s)

    s2_i, s2_s = idx_fp32.search(q, k=10)
    p2_i, p2_s = CompactRetrievalIndex.search_partitions([idx_fp32], q, k=10, candidate_k=n_docs)
    assert np.array_equal(s2_i, p2_i)
    assert np.array_equal(s2_s, p2_s)

    # Default single-index HybridRetrievalPipeline remains 100% bit-identical to direct fusion
    texts = [f"standard agreement section {i} token_{i % 7}" for i in range(n_docs)]
    texts[5] = "exclusive force majeure seismic interruption clause"
    bm25 = BM25Index(texts, cpu_backend="numpy")
    pipe = HybridRetrievalPipeline(
        dense_index=idx_fp32,
        bm25_index=bm25,
        doc_texts=texts,
        dense_top_k=24,
        bm25_top_k=24,
    )
    assert pipe.potas_enabled is False
    assert pipe.dense_partitions is None
    assert pipe.last_potas_results == []

    query_str = "force majeure seismic interruption"
    d_i, d_s = idx_fp32.search(q[0], k=24)
    b_i, b_s = bm25.search(query_str, k=24, positive_only=True)
    exp_tmm = tmm_cc_fuse([(d_i, d_s), (b_i, b_s)], weights=[1.0, 0.25], top_k=10, theoretical_mins=(None, 0.0))
    exp_rrf = rrf_fuse([d_i, b_i], rrf_k=60.0, weights=[1.0, 0.25], top_k=10)

    got_tmm_i, got_tmm_s = pipe.search(query_str, q[0], k=10, mode="hybrid", fusion_mode="tmm_cc")
    assert got_tmm_i.tolist() == [di for di, _ in exp_tmm]
    assert np.array_equal(got_tmm_s, np.asarray([sc for _, sc in exp_tmm], dtype=np.float32))

    got_rrf_i, got_rrf_s = pipe.search(query_str, q[0], k=10, mode="hybrid", fusion_mode="rrf")
    assert got_rrf_i.tolist() == [di for di, _ in exp_rrf]
    assert np.array_equal(got_rrf_s, np.asarray([sc for _, sc in exp_rrf], dtype=np.float32))

    got_d_i, got_d_s = pipe.search(query_str, q[0], k=10, mode="dense")
    assert np.array_equal(got_d_i, s1_i)
    assert np.array_equal(got_d_s, s1_s)


@pytest.mark.parametrize("dedup_policy", ["prefer_target", "prefer_newest", "max_score"])
def test_merge_partition_results_bit_identical_to_standalone_potas_all_dedup_policies(
    dedup_policy: Any,
) -> None:
    rng = np.random.default_rng(77)
    n_old, n_new, n_mid = 3000, 800, 1200
    m = 160
    cfg = PoTASConfig(tail_max_frac=0.10, skip_head_ranks=2, slope_ridge=12.0)

    # Include overlapping doc IDs (500..514) across all shards to exercise every dedup policy
    overlap = np.arange(500, 515, dtype=np.int64)
    old_ids = np.concatenate([overlap, np.arange(1000, 1000 + m - overlap.size, dtype=np.int64)])
    mid_ids = np.concatenate([overlap, np.arange(2000, 2000 + m - overlap.size, dtype=np.int64)])
    new_ids = np.concatenate([overlap, np.arange(3000, 3000 + m - overlap.size, dtype=np.int64)])

    old_sc = np.sort(rng.normal(0.42, 0.09, size=n_old))[::-1][:m].astype(np.float32)
    mid_sc = np.sort(rng.normal(0.58, 0.11, size=n_mid))[::-1][:m].astype(np.float32)
    new_sc = np.sort(rng.normal(0.75, 0.14, size=n_new))[::-1][:m].astype(np.float32)

    # 1. 2-partition 1D stateless (target_partition=-1 -> 1)
    ref2 = potas_align_and_merge(
        old_ids, old_sc, n_old, new_ids, new_sc, n_new, top_k=12, config=cfg, dedup_policy=dedup_policy
    )
    ri_i, ri_s, ri_det = CompactRetrievalIndex.merge_partition_results(
        [(old_ids, old_sc, n_old), (new_ids, new_sc, n_new)],
        k=12,
        config=cfg,
        dedup_policy=dedup_policy,
        return_details=True,
    )
    hr_i, hr_s, hr_det = HybridRetrievalPipeline.merge_partition_results(
        [(old_ids, old_sc, n_old), (new_ids, new_sc, n_new)],
        k=12,
        config=cfg,
        dedup_policy=dedup_policy,
        return_details=True,
    )
    assert np.array_equal(ri_i, ref2.indices)
    assert np.array_equal(ri_s, ref2.scores)
    assert np.array_equal(ri_det.source_partition, ref2.source_partition)
    assert ri_det.calibrations[0] == ref2.calibration
    assert np.array_equal(hr_i, ref2.indices)
    assert np.array_equal(hr_s, ref2.scores)
    _assert_multi_result_equal(hr_det, ri_det)

    # 2. 3-partition 1D with target_partition=0 and target_partition=2
    for tgt in (0, 2, -1):
        ref3 = potas_align_and_merge_multi(
            [(old_ids, old_sc, n_old), (mid_ids, mid_sc, n_mid), (new_ids, new_sc, n_new)],
            top_k=12,
            target_partition=tgt,
            config=cfg,
            dedup_policy=dedup_policy,
        )
        m3_i, m3_s, m3_det = CompactRetrievalIndex.merge_partition_results(
            [(old_ids, old_sc, n_old), (mid_ids, mid_sc, n_mid), (new_ids, new_sc, n_new)],
            k=12,
            target_partition=tgt,
            config=cfg,
            dedup_policy=dedup_policy,
            return_details=True,
        )
        assert np.array_equal(m3_i, ref3.indices)
        assert np.array_equal(m3_s, ref3.scores)
        assert np.array_equal(m3_det.source_partition, ref3.source_partition)
        assert m3_det.calibrations == ref3.calibrations
        assert m3_det.target_partition == ref3.target_partition

    # 3. Trailing -1 sentinels + doc_id_maps + 2D batch + unsorted inputs
    old_local = np.concatenate([np.arange(m, dtype=np.int32), np.array([-1, -1, -1], dtype=np.int32)])
    old_sc_pad = np.concatenate([old_sc, np.array([-1e30, -1e30, float("nan")], dtype=np.float32)])
    new_local = np.concatenate([np.arange(m, dtype=np.int32), np.array([-1, -1], dtype=np.int32)])
    new_sc_pad = np.concatenate([new_sc, np.array([-1e30, -1e30], dtype=np.float32)])

    perm = rng.permutation(old_local.size)
    b_i, b_s, b_det = CompactRetrievalIndex.merge_partition_results(
        [
            (np.vstack([old_local, old_local[perm]]), np.vstack([old_sc_pad, old_sc_pad[perm]]), n_old),
            (np.vstack([new_local, new_local]), np.vstack([new_sc_pad, new_sc_pad]), n_new),
        ],
        k=12,
        config=cfg,
        dedup_policy=dedup_policy,
        assume_sorted=False,
        doc_id_maps=[old_ids, new_ids],
        return_details=True,
    )
    assert b_i.shape == (2, 12) and b_s.shape == (2, 12)
    assert len(b_det) == 2
    for qi in range(2):
        assert np.array_equal(b_i[qi], ref2.indices)
        assert np.array_equal(b_s[qi], ref2.scores)
        assert np.array_equal(b_det[qi].source_partition, ref2.source_partition)

    # 4. Large int64 external doc IDs (> int32 max) preserve exact int64 values without overflow
    big_base = (1 << 33) + 100
    big_old_ids = old_ids + big_base
    big_new_ids = new_ids + big_base
    big_i, big_s = CompactRetrievalIndex.merge_partition_results(
        [(np.arange(m, dtype=np.int32), old_sc, n_old), (np.arange(m, dtype=np.int32), new_sc, n_new)],
        k=10,
        config=cfg,
        dedup_policy=dedup_policy,
        doc_id_maps=[big_old_ids, big_new_ids],
    )
    assert big_i.dtype == np.int64
    assert np.array_equal(big_i, ref2.indices[:10] + big_base)
    assert np.array_equal(big_s, ref2.scores[:10])


@pytest.mark.parametrize("dedup_policy", ["prefer_target", "prefer_newest", "max_score"])
def test_streaming_ema_calibrator_parity_concurrency_and_update_state(dedup_policy: Any) -> None:
    rng = np.random.default_rng(314)
    cfg = PoTASConfig(ema_decay=0.85, ema_weight=0.50, ema_warmup_queries=5)
    cal_ref = PoTASCalibrator(cfg)
    cal_ri = PoTASCalibrator(cfg)
    cal_hr = PoTASCalibrator(cfg)

    n_old, n_new, m = 2500, 750, 140
    overlap = np.arange(10, 20, dtype=np.int64)
    old_ids = np.concatenate([overlap, np.arange(100, 100 + m - overlap.size, dtype=np.int64)])
    new_ids = np.concatenate([overlap, np.arange(500, 500 + m - overlap.size, dtype=np.int64)])

    q_old_scores = np.vstack(
        [np.sort(rng.normal(0.38, 0.08, size=n_old))[::-1][:m] for _ in range(15)]
    ).astype(np.float32)
    q_new_scores = np.vstack(
        [np.sort(rng.normal(0.68, 0.13, size=n_new))[::-1][:m] for _ in range(15)]
    ).astype(np.float32)

    # Batch streaming EMA through CompactRetrievalIndex & HybridRetrievalPipeline matches standalone bit-for-bit
    old_ids_2d = np.broadcast_to(old_ids[None, :], (15, m))
    new_ids_2d = np.broadcast_to(new_ids[None, :], (15, m))
    ri_i, ri_s, ri_det = CompactRetrievalIndex.merge_partition_results(
        [(old_ids_2d, q_old_scores, n_old), (new_ids_2d, q_new_scores, n_new)],
        k=10,
        calibrator=cal_ri,
        dedup_policy=dedup_policy,
        return_details=True,
    )
    hr_i, hr_s, hr_det = HybridRetrievalPipeline.merge_partition_results(
        [(old_ids_2d, q_old_scores, n_old), (new_ids_2d, q_new_scores, n_new)],
        k=10,
        calibrator=cal_hr,
        dedup_policy=dedup_policy,
        return_details=True,
    )

    for qi in range(15):
        ref = cal_ref.align_and_merge(
            old_ids, q_old_scores[qi], n_old, new_ids, q_new_scores[qi], n_new, top_k=10, dedup_policy=dedup_policy
        )
        assert np.array_equal(ri_i[qi], ref.indices)
        assert np.array_equal(ri_s[qi], ref.scores)
        assert np.array_equal(ri_det[qi].source_partition, ref.source_partition)
        assert ri_det[qi].calibrations[0] == ref.calibration
        assert np.array_equal(hr_i[qi], ref.indices)
        assert np.array_equal(hr_s[qi], ref.scores)
        _assert_multi_result_equal(hr_det[qi], ri_det[qi])

    assert cal_ri.queries_seen == cal_ref.queries_seen == 15
    assert cal_ri.slope_ema == cal_ref.slope_ema
    assert cal_ri.intercept_ema == cal_ref.intercept_ema
    assert cal_hr.slope_ema == cal_ref.slope_ema
    assert cal_hr.intercept_ema == cal_ref.intercept_ema

    # update_state=False must apply EMA prior WITHOUT mutating calibrator state
    snap = (cal_ri.slope_ema, cal_ri.intercept_ema, cal_ri.queries_seen)
    ref_ro = cal_ref.align_and_merge(
        old_ids, q_old_scores[0], n_old, new_ids, q_new_scores[0], n_new,
        top_k=10, update_state=False, dedup_policy=dedup_policy,
    )
    got_i, got_s, got_det = CompactRetrievalIndex.merge_partition_results(
        [(old_ids, q_old_scores[0], n_old), (new_ids, q_new_scores[0], n_new)],
        k=10,
        calibrator=cal_ri,
        update_state=False,
        dedup_policy=dedup_policy,
        return_details=True,
    )
    assert np.array_equal(got_i, ref_ro.indices)
    assert np.array_equal(got_s, ref_ro.scores)
    assert got_det.calibrations[0] == ref_ro.calibration
    assert (cal_ri.slope_ema, cal_ri.intercept_ema, cal_ri.queries_seen) == snap


def test_multi_partition_calibrators_target0_and_thread_safety() -> None:
    rng = np.random.default_rng(909)
    cfg = PoTASConfig(ema_weight=0.5, ema_warmup_queries=3)

    # 1. 2-partition with target_partition=0 and a single PoTASCalibrator:
    #    Verify dedup_policy distinguishes prefer_target (0) vs prefer_newest (1)!
    p0_ids = np.array([42, 10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=np.int64)
    p0_sc = np.linspace(0.75, 0.30, 10, dtype=np.float32)
    p1_ids = np.array([42, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)
    p1_sc = np.linspace(0.92, 0.45, 10, dtype=np.float32)

    cal_t0 = PoTASCalibrator(cfg)
    _, _, det_tgt = CompactRetrievalIndex.merge_partition_results(
        [(p0_ids, p0_sc, 200), (p1_ids, p1_sc, 200)],
        k=6,
        target_partition=0,
        calibrator=cal_t0,
        dedup_policy="prefer_target",
        return_details=True,
    )
    pos42_t = det_tgt.indices.tolist().index(42)
    assert int(det_tgt.source_partition[pos42_t]) == 0
    assert cal_t0.queries_seen == 1

    _, _, det_new = CompactRetrievalIndex.merge_partition_results(
        [(p0_ids, p0_sc, 200), (p1_ids, p1_sc, 200)],
        k=6,
        target_partition=0,
        calibrator=cal_t0,
        dedup_policy="prefer_newest",
        return_details=True,
    )
    pos42_n = det_new.indices.tolist().index(42)
    assert int(det_new.source_partition[pos42_n]) == 1
    assert cal_t0.queries_seen == 2

    # 2. 3-partition with per-partition calibrator mapping & sequence
    cal0_a, cal1_a = PoTASCalibrator(cfg), PoTASCalibrator(cfg)
    cal0_b, cal1_b = PoTASCalibrator(cfg), PoTASCalibrator(cfg)
    parts3 = [
        (np.arange(0, 60, dtype=np.int64), np.sort(rng.normal(0.35, 0.08, 400))[::-1][:60].astype(np.float32), 400),
        (np.arange(500, 560, dtype=np.int64), np.sort(rng.normal(0.55, 0.10, 400))[::-1][:60].astype(np.float32), 400),
        (np.arange(1000, 1060, dtype=np.int64), np.sort(rng.normal(0.75, 0.12, 400))[::-1][:60].astype(np.float32), 400),
    ]
    i_map, s_map, d_map = CompactRetrievalIndex.merge_partition_results(
        parts3, k=10, target_partition=-1, calibrator={0: cal0_a, 1: cal1_a}, return_details=True
    )
    i_seq, s_seq, d_seq = CompactRetrievalIndex.merge_partition_results(
        parts3, k=10, target_partition=-1, calibrator=[cal0_b, cal1_b, None], return_details=True
    )
    assert np.array_equal(i_map, i_seq)
    assert np.array_equal(s_map, s_seq)
    _assert_multi_result_equal(d_map, d_seq)
    assert cal0_a.queries_seen == 1 and cal1_a.queries_seen == 1

    # 3. Multi-threaded concurrent search_partitions with shared PoTASCalibrator
    v0 = _unit_vecs(rng, 240, 48)
    v1 = _unit_vecs(rng, 160, 64)
    idx0 = CompactRetrievalIndex(v0, mode="int8", cpu_backend="numpy")
    idx1 = CompactRetrievalIndex(v1, mode="int8", cpu_backend="numpy")
    dmap0 = np.arange(0, 240, dtype=np.int64)
    dmap1 = np.arange(240, 400, dtype=np.int64)
    shared_cal = PoTASCalibrator(cfg)

    def _worker(seed: int) -> bool:
        lrng = np.random.default_rng(seed)
        for _ in range(20):
            q0 = _unit_vecs(lrng, 1, 48)[0]
            q1 = _unit_vecs(lrng, 1, 64)[0]
            ids, sc = CompactRetrievalIndex.search_partitions(
                [idx0, idx1],
                [q0, q1],
                k=10,
                candidate_k=80,
                doc_id_maps=[dmap0, dmap1],
                calibrator=shared_cal,
            )
            assert ids.shape == (10,) and bool(np.all(np.isfinite(sc)))
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        assert all(ex.map(_worker, range(8)))
    assert shared_cal.queries_seen == 160


def test_search_partitions_heterogeneous_dims_modes_and_filters_parity() -> None:
    rng = np.random.default_rng(202612)
    n_global = 400
    # Shuffled non-contiguous shard assignment + 20 overlapping migration docs
    perm = rng.permutation(n_global)
    old_doc_ids = np.sort(perm[:300]).astype(np.int64)
    new_doc_ids = np.sort(perm[280:]).astype(np.int64)  # 20 docs overlap with old_doc_ids!

    v_old = _unit_vecs(rng, old_doc_ids.size, 64)
    v_new = _unit_vecs(rng, new_doc_ids.size, 96)
    old_idx = CompactRetrievalIndex(v_old, mode="int8", cpu_backend="numpy")
    new_idx = CompactRetrievalIndex(v_new, mode="binary_int8", cpu_backend="numpy")

    q_old = _unit_vecs(rng, 3, 64)
    q_new = _unit_vecs(rng, 3, 96)

    # 1. Unfiltered search_partitions matches standalone potas bit-for-bit
    cand_k = 120
    oi_raw, os_raw = old_idx.search(q_old, k=cand_k, rerank_top_r=256)
    ni_raw, ns_raw = new_idx.search(q_new, k=cand_k, rerank_top_r=256)

    for policy in ("prefer_target", "prefer_newest", "max_score"):
        got_i, got_s, got_det = CompactRetrievalIndex.search_partitions(
            [old_idx, new_idx],
            [q_old, q_new],
            k=10,
            candidate_k=cand_k,
            doc_id_maps=[old_doc_ids, new_doc_ids],
            dedup_policy=policy,
            return_details=True,
        )
        for qi in range(3):
            ref = potas_align_and_merge(
                old_doc_ids[oi_raw[qi]],
                os_raw[qi],
                old_idx.num_docs,
                new_doc_ids[ni_raw[qi]],
                ns_raw[qi],
                new_idx.num_docs,
                top_k=10,
                dedup_policy=policy,
            )
            assert np.array_equal(got_i[qi], ref.indices)
            assert np.array_equal(got_s[qi], ref.scores)
            assert np.array_equal(got_det[qi].source_partition, ref.source_partition)
            assert got_det[qi].calibrations[0] == ref.calibration

    # 2. All-True global allow_mask is bit-identical to unfiltered
    all_true = np.ones((n_global,), dtype=np.bool_)
    u_i, u_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx], [q_old, q_new], k=10, candidate_k=cand_k, doc_id_maps=[old_doc_ids, new_doc_ids]
    )
    t_i, t_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_mask=all_true,
    )
    assert np.array_equal(u_i, t_i)
    assert np.array_equal(u_s, t_s)

    # 3. Selective global allow_mask & allow_ids parity + exact filtered n_eff population counts
    global_mask = np.zeros((n_global,), dtype=np.bool_)
    allowed_set = set(rng.choice(n_global, size=90, replace=False).tolist())
    global_mask[list(allowed_set)] = True
    local_mask_old = global_mask[old_doc_ids]
    local_mask_new = global_mask[new_doc_ids]
    n_eff_old = int(np.count_nonzero(local_mask_old))
    n_eff_new = int(np.count_nonzero(local_mask_new))

    fm_i, fm_s, fm_det = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_mask=global_mask,
        return_details=True,
    )
    fi_i, fi_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_ids=sorted(allowed_set),
    )
    fp_i, fp_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_mask=[local_mask_old, local_mask_new],
    )
    fpi_i, fpi_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_ids=[np.flatnonzero(local_mask_old), np.flatnonzero(local_mask_new)],
    )
    assert np.array_equal(fm_i, fi_i) and np.array_equal(fm_s, fi_s)
    assert np.array_equal(fm_i, fp_i) and np.array_equal(fm_s, fp_s)
    assert np.array_equal(fm_i, fpi_i) and np.array_equal(fm_s, fpi_s)

    # Verify exact match against manual filtered per-shard search + PoTAS with n_eff_old / n_eff_new
    fo_i, fo_s = old_idx.search(q_old, k=min(cand_k, n_eff_old), allow_mask=local_mask_old)
    fn_i, fn_s = new_idx.search(q_new, k=min(cand_k, n_eff_new), allow_mask=local_mask_new)
    for qi in range(3):
        assert all(int(d) in allowed_set for d in fm_i[qi].tolist() if int(d) >= 0)
        assert fm_det[qi].calibrations[0].n_old == n_eff_old
        assert fm_det[qi].calibrations[0].n_new == n_eff_new
        ref_f = potas_align_and_merge(
            old_doc_ids[fo_i[qi][fo_i[qi] >= 0]],
            fo_s[qi][fo_i[qi] >= 0],
            n_eff_old,
            new_doc_ids[fn_i[qi][fn_i[qi] >= 0]],
            fn_s[qi][fn_i[qi] >= 0],
            n_eff_new,
            top_k=10,
        )
        assert np.array_equal(fm_i[qi], ref_f.indices)
        assert np.array_equal(fm_s[qi], ref_f.scores)

    # 4. Filter admitting ONLY new-shard docs -> graceful fallback without poisoning calibrator
    cal = PoTASCalibrator()
    CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx], [q_old[0], q_new[0]], k=10, doc_id_maps=[old_doc_ids, new_doc_ids], calibrator=cal
    )
    snap = (cal.slope_ema, cal.intercept_ema, cal.queries_seen)
    new_only_ids = sorted(set(new_doc_ids.tolist()) - set(old_doc_ids.tolist()))[:12]
    no_i, no_s, no_det = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old[0], q_new[0]],
        k=8,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_ids=new_only_ids,
        calibrator=cal,
        return_details=True,
    )
    assert all(int(d) in new_only_ids for d in no_i.tolist())
    assert no_det.calibrations[0].used_fallback is True
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    # 5. All-False filter -> clean (-1, -1e30) without mutating calibrator
    z_i, z_s, z_det = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old[0], q_new[0]],
        k=5,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        allow_mask=np.zeros((n_global,), dtype=np.bool_),
        calibrator=cal,
        return_details=True,
    )
    assert np.all(z_i == -1) and np.all(z_s < -1e20)
    assert z_det.indices.size == 0
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    # 6. vector_space tag enforcement via query_vector_spaces
    vs_idx = CompactRetrievalIndex(
        _unit_vecs(rng, 20, 512), mode="int8", vector_space=EMB2_Q512_QR_VECTOR_SPACE, cpu_backend="numpy"
    )
    q512 = _unit_vecs(rng, 1, 512)[0]
    with pytest.raises(ValueError, match="Vector space mismatch"):
        CompactRetrievalIndex.search_partitions([old_idx, vs_idx], [q_old[0], q512], k=5)
    ok_i, _ = CompactRetrievalIndex.search_partitions(
        [old_idx, vs_idx],
        [q_old[0], q512],
        k=5,
        doc_id_maps=[old_doc_ids, np.arange(20, dtype=np.int64)],
        query_vector_spaces=[None, EMB2_Q512_QR_VECTOR_SPACE],
    )
    assert ok_i.shape == (5,)


def test_hybrid_pipeline_mixed_partitions_all_modes_filters_and_rerank() -> None:
    rng = np.random.default_rng(404)
    n_docs = 120
    perm = rng.permutation(n_docs)
    old_doc_ids = np.sort(perm[:85]).astype(np.int64)
    new_doc_ids = np.sort(perm[75:]).astype(np.int64)  # 10 overlapping docs

    doc_texts = [f"commercial agreement clause number {i} boilerplate section" for i in range(n_docs)]
    target_doc = int(old_doc_ids[5])
    doc_texts[target_doc] = (
        "Section 14.2 Change of Control merger termination notice thirty days written consent"
    )
    doc_ids = [f"doc_{i}" for i in range(n_docs)]

    v_old = _unit_vecs(rng, old_doc_ids.size, 64)
    v_new = _unit_vecs(rng, new_doc_ids.size, 96)
    q_old = _unit_vecs(rng, 3, 64)
    q_new = _unit_vecs(rng, 3, 96)
    # Give target_doc (local row 5 in old shard) a realistic moderate dense similarity so it enters rerank_top_k
    v_t = 0.55 * q_old[0] + math.sqrt(1.0 - 0.55**2) * v_old[5]
    v_old[5] = v_t / max(float(np.linalg.norm(v_t)), 1e-12)

    old_idx = CompactRetrievalIndex(v_old, mode="fp32", cpu_backend="numpy")
    new_idx = CompactRetrievalIndex(v_new, mode="int8", cpu_backend="numpy")
    bm25 = BM25Index(doc_texts, cpu_backend="numpy")
    queries = [
        "Change of Control merger termination written consent",
        "commercial agreement boilerplate",
        "written consent section 14",
    ]

    cal_pipe = PoTASCalibrator()
    cal_ref = PoTASCalibrator()

    fake_laya = _FakeLayaBackend(
        lambda _st, qd: 0.96 if "Section 14.2 Change of Control" in qd["instructions"] else 0.14
    )
    pipe = HybridRetrievalPipeline(
        dense_partitions=[old_idx, new_idx],
        dense_partition_doc_ids=[old_doc_ids, new_doc_ids],
        bm25_index=bm25,
        doc_texts=doc_texts,
        doc_ids=doc_ids,
        reranker=fake_laya,
        dense_top_k=40,
        bm25_top_k=40,
        rerank_top_k=12,
        potas_calibrator=cal_pipe,
        potas_candidate_k=60,
        potas_dedup_policy="prefer_target",
    )
    assert pipe.potas_enabled is True
    assert pipe.num_docs == n_docs
    assert pipe.dense_partitions == (old_idx, new_idx)

    # 1. mode="dense" matches CompactRetrievalIndex.search_partitions bit-for-bit (streaming EMA parity!)
    d_i, d_s = pipe.search(queries, [q_old, q_new], k=10, mode="dense")
    ref_i, ref_s, ref_det = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=60,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        calibrator=cal_ref,
        dedup_policy="prefer_target",
        return_details=True,
    )
    assert np.array_equal(d_i, ref_i)
    assert np.array_equal(d_s, ref_s)
    assert len(pipe.last_potas_results) == len(ref_det)
    for got_r, exp_r in zip(pipe.last_potas_results, ref_det, strict=True):
        _assert_multi_result_equal(got_r, exp_r)
    assert cal_pipe.queries_seen == cal_ref.queries_seen == 3
    assert cal_pipe.slope_ema == cal_ref.slope_ema

    # 2. partition_query_vecs explicit keyword matches [q_old, q_new] bit-for-bit (with update_state=False)
    d2_i, d2_s = pipe.search(
        queries[0],
        k=10,
        mode="dense",
        partition_query_vecs=[q_old[0], q_new[0]],
        potas_update_state=False,
    )
    d2_ref_i, d2_ref_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old[0], q_new[0]],
        k=10,
        candidate_k=60,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        calibrator=cal_ref,
        update_state=False,
    )
    assert np.array_equal(d2_i, d2_ref_i)
    assert np.array_equal(d2_s, d2_ref_s)
    assert cal_pipe.queries_seen == 3

    # 3. mode="hybrid" (both tmm_cc and rrf) matches manual fusion of (PoTAS merged dense, BM25) bit-for-bit
    pd_i, pd_s = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old[0], q_new[0]],
        k=40,
        candidate_k=60,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        calibrator=cal_ref,
        update_state=False,
    )
    b_i, b_s = bm25.search(queries[0], k=40, positive_only=True)
    for fmode in ("tmm_cc", "rrf"):
        h_i, h_s = pipe.search(
            queries[0], [q_old[0], q_new[0]], k=10, mode="hybrid", fusion_mode=fmode, potas_update_state=False
        )
        if fmode == "tmm_cc":
            exp = tmm_cc_fuse([(pd_i, pd_s), (b_i, b_s)], weights=[1.0, 0.25], top_k=10, theoretical_mins=(None, 0.0))
        else:
            exp = rrf_fuse([pd_i, b_i], rrf_k=60.0, weights=[1.0, 0.25], top_k=10)
        assert h_i.tolist() == [di for di, _ in exp]
        assert np.array_equal(h_s, np.asarray([sc for _, sc in exp], dtype=np.float32))

    # 4. mode="hybrid_rerank" & search_detailed lift target_doc to rank 1 with valid HybridSearchHit provenance
    hits = pipe.search_detailed(
        queries[0], [q_old[0], q_new[0]], k=8, mode="hybrid_rerank", potas_update_state=False
    )
    assert len(hits) == 8
    assert hits[0].doc_idx == target_doc
    assert hits[0].doc_id == f"doc_{target_doc}"
    assert hits[0].laya_score == pytest.approx(0.96, abs=1e-5)
    assert all(hits[j].score >= hits[j + 1].score - 1e-9 for j in range(len(hits) - 1))

    # 5. mode="bm25" leaves potas_calibrator untouched and clears last_potas_results
    seen_before = cal_pipe.queries_seen
    b_only_i, _ = pipe.search(queries[0], k=5, mode="bm25")
    assert int(b_only_i[0]) == target_doc
    assert cal_pipe.queries_seen == seen_before
    assert pipe.last_potas_results == []

    # 6. allow_mask & allow_ids filter parity across dense, bm25, hybrid, and hybrid_rerank
    allow_set = {target_doc} | set(rng.choice(n_docs, size=24, replace=False).tolist())
    allow_mask = np.zeros((n_docs,), dtype=np.bool_)
    allow_mask[list(allow_set)] = True
    for m_name in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        fi_m, fs_m = pipe.search(
            queries[0],
            None if m_name == "bm25" else [q_old[0], q_new[0]],
            k=8,
            mode=m_name,  # type: ignore[arg-type]
            allow_mask=allow_mask,
            potas_update_state=False,
        )
        fi_id, fs_id = pipe.search(
            queries[0],
            None if m_name == "bm25" else [q_old[0], q_new[0]],
            k=8,
            mode=m_name,  # type: ignore[arg-type]
            allow_ids=sorted(allow_set),
            potas_update_state=False,
        )
        assert np.array_equal(fi_m, fi_id)
        assert np.array_equal(fs_m, fs_id)
        valid_ids = [int(x) for x in fi_m.tolist() if int(x) >= 0]
        assert len(valid_ids) > 0
        assert all(x in allow_set for x in valid_ids)

    # 7. from_corpus factory with shared MRL-style query vectors (single ndarray broadcast across partitions)
    v_mrl_full = _unit_vecs(rng, n_docs, 64)
    p_mrl_old = CompactRetrievalIndex(v_mrl_full[:70], mode="mrl_int8", mrl_dim=32, cpu_backend="numpy")
    p_mrl_new = CompactRetrievalIndex(v_mrl_full[70:], mode="int8", cpu_backend="numpy")
    pipe_mrl = HybridRetrievalPipeline.from_corpus(
        doc_texts,
        dense_partitions=[p_mrl_old, p_mrl_new],
        dense_partition_doc_ids=[np.arange(0, 70), np.arange(70, n_docs)],
        doc_ids=doc_ids,
        cpu_backend="numpy",
    )
    q_shared = _unit_vecs(rng, 2, 64)
    mrl_i, mrl_s = pipe_mrl.search(queries[:2], q_shared, k=10, mode="hybrid")
    assert mrl_i.shape == (2, 10) and mrl_s.shape == (2, 10)
    assert len(pipe_mrl.last_potas_results) == 2

    # 8. dense_rerank mode with dense_partitions + allow_mask on single-index HybridRetrievalPipeline
    dr_hits = pipe.search_detailed(
        queries[0], [q_old[0], q_new[0]], k=6, mode="dense_rerank", potas_update_state=False
    )
    assert len(dr_hits) == 6
    assert dr_hits[0].doc_idx == target_doc

    single_idx = CompactRetrievalIndex(v_mrl_full, mode="int8", cpu_backend="numpy")
    single_pipe = HybridRetrievalPipeline(
        dense_index=single_idx, bm25_index=bm25, doc_texts=doc_texts, doc_ids=doc_ids
    )
    sm_i, sm_s = single_pipe.search(queries[0], q_shared[0], k=8, mode="hybrid", allow_mask=allow_mask)
    si_i, si_s = single_pipe.search(queries[0], q_shared[0], k=8, mode="hybrid", allow_ids=sorted(allow_set))
    assert np.array_equal(sm_i, si_i) and np.array_equal(sm_s, si_s)
    assert all(int(x) in allow_set for x in sm_i.tolist() if int(x) >= 0)

    # Empty filter returns clean sentinels without mutating calibrator
    cal_before = cal_pipe.queries_seen
    ez_i, ez_s = pipe.search(
        queries[0],
        [q_old[0], q_new[0]],
        k=5,
        mode="hybrid",
        allow_mask=np.zeros((n_docs,), dtype=np.bool_),
    )
    assert np.all(ez_i == -1) and np.all(ez_s < -1e20)
    assert pipe.last_potas_results == []
    assert cal_pipe.queries_seen == cal_before

    # Identity dense_partition_doc_ids=None when all partitions have num_docs == bm25_index.num_docs
    p_full0 = CompactRetrievalIndex(v_mrl_full, mode="mrl_int8", mrl_dim=32, cpu_backend="numpy")
    p_full1 = CompactRetrievalIndex(v_mrl_full, mode="int8", cpu_backend="numpy")
    pipe_ident = HybridRetrievalPipeline(dense_partitions=[p_full0, p_full1], bm25_index=bm25)
    assert pipe_ident.dense_partition_doc_ids == (None, None)
    id_i, id_s = pipe_ident.search(queries[0], q_shared[0], k=8, mode="hybrid")
    assert id_i.shape == (8,) and id_s.shape == (8,) and len(set(id_i.tolist())) == 8


def test_strict_validation_and_degenerate_partitions_preserve_calibrator_state() -> None:
    rng = np.random.default_rng(515)
    cal = PoTASCalibrator(PoTASConfig(ema_weight=0.5))
    oid = np.arange(50, dtype=np.int64)
    nid = np.arange(100, 150, dtype=np.int64)
    osc = np.sort(rng.normal(0.4, 0.1, 200))[::-1][:50].astype(np.float32)
    nsc = np.sort(rng.normal(0.7, 0.1, 200))[::-1][:50].astype(np.float32)

    # Seed calibrator state once, then verify EVERY invalid call leaves state untouched
    CompactRetrievalIndex.merge_partition_results([(oid, osc, 200), (nid, nsc, 200)], k=10, calibrator=cal)
    snap = (cal.slope_ema, cal.intercept_ema, cal.queries_seen)
    assert snap[2] == 1

    with pytest.raises(ValueError, match="at least one partition"):
        CompactRetrievalIndex.merge_partition_results([], k=10, calibrator=cal)
    with pytest.raises(ValueError, match="k must be"):
        CompactRetrievalIndex.merge_partition_results([(oid, osc, 200), (nid, nsc, 200)], k=0, calibrator=cal)
    with pytest.raises(ValueError, match="k must be"):
        CompactRetrievalIndex.merge_partition_results([(oid, osc, 200), (nid, nsc, 200)], k=True, calibrator=cal)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dedup_policy"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200)], k=10, calibrator=cal, dedup_policy="bogus"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="target_partition"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200)], k=10, target_partition=2, calibrator=cal
        )
    with pytest.raises(ValueError, match="Conflicting"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200)],
            k=10,
            config=PoTASConfig(ema_weight=0.25),
            calibrator=cal,
        )
    with pytest.raises(ValueError, match="exactly 2 partitions"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200), (nid + 100, nsc, 200)], k=10, calibrator=cal
        )
    with pytest.raises(ValueError, match="Cannot assign a PoTASCalibrator to target_partition"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200)], k=10, calibrator={1: cal}
        )
    with pytest.raises(ValueError, match="Duplicate calibrator"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid, osc, 200), (nid, nsc, 200)], k=10, calibrator={0: cal, -2: cal}
        )
    with pytest.raises(ValueError, match="shape"):
        CompactRetrievalIndex.merge_partition_results([(oid, osc[:-1], 200), (nid, nsc, 200)], k=10, calibrator=cal)
    with pytest.raises(ValueError, match="ndim"):
        CompactRetrievalIndex.merge_partition_results(
            [(oid[None, :], osc[None, :], 200), (nid, nsc, 200)], k=10, calibrator=cal
        )
    with pytest.raises(ValueError, match="batch size"):
        CompactRetrievalIndex.merge_partition_results(
            [(np.vstack([oid, oid]), np.vstack([osc, osc]), 200), (nid[None, :], nsc[None, :], 200)],
            k=10,
            calibrator=cal,
        )
    with pytest.raises(ValueError, match=">= 0"):
        CompactRetrievalIndex.merge_partition_results([(oid, osc, -1), (nid, nsc, 200)], k=10, calibrator=cal)
    with pytest.raises(ValueError, match="out of bounds"):
        # Fail on query 1 in a 2-query batch -> must validate BEFORE query 0 mutates calibrator!
        bad_q1 = oid.copy()
        bad_q1[0] = 99
        CompactRetrievalIndex.merge_partition_results(
            [(np.vstack([oid, bad_q1]), np.vstack([osc, osc]), 200), (np.vstack([oid, oid]), np.vstack([nsc, nsc]), 200)],
            k=10,
            doc_id_maps=[np.arange(50, dtype=np.int64), np.arange(50, 100, dtype=np.int64)],
            calibrator=cal,
        )
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    # Degenerate partitions: empty shard, all -1 sentinels, constant scores, all NaN/Inf, Q=0
    d1_i, d1_s, d1_det = CompactRetrievalIndex.merge_partition_results(
        [(np.array([-1, -1], dtype=np.int32), np.array([-1e30, -1e30], dtype=np.float32), 0), (nid[:5], nsc[:5], 200)],
        k=5,
        calibrator=cal,
        return_details=True,
    )
    assert np.array_equal(d1_i, nid[:5])
    assert d1_det.calibrations[0].used_fallback is True
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    d2_i, d2_s, d2_det = CompactRetrievalIndex.merge_partition_results(
        [(oid[:10], np.full(10, float("nan"), dtype=np.float32), 50), (nid[:5], np.full(5, 0.6, dtype=np.float32), 50)],
        k=5,
        calibrator=cal,
        return_details=True,
    )
    assert bool(np.all(np.isfinite(d2_s[d2_i >= 0])))
    assert d2_det.calibrations[0].used_fallback is True
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    q0_i, q0_s, q0_det = CompactRetrievalIndex.merge_partition_results(
        [(np.empty((0, 5), dtype=np.int32), np.empty((0, 5), dtype=np.float32), 50),
         (np.empty((0, 5), dtype=np.int32), np.empty((0, 5), dtype=np.float32), 50)],
        k=5,
        calibrator=cal,
        return_details=True,
    )
    assert q0_i.shape == (0, 5) and q0_s.shape == (0, 5) and q0_det == []
    assert (cal.slope_ema, cal.intercept_ema, cal.queries_seen) == snap

    # HybridRetrievalPipeline fail-closed validation
    idx_a = CompactRetrievalIndex(_unit_vecs(rng, 20, 32), mode="int8", cpu_backend="numpy")
    idx_b = CompactRetrievalIndex(_unit_vecs(rng, 10, 32), mode="int8", cpu_backend="numpy")
    bm25_30 = BM25Index([f"doc {i}" for i in range(30)], cpu_backend="numpy")

    with pytest.raises(ValueError, match="Provide either `dense_index` or `dense_partitions`"):
        HybridRetrievalPipeline(bm25_index=bm25_30)
    with pytest.raises(ValueError, match="not both"):
        HybridRetrievalPipeline(dense_index=idx_a, dense_partitions=[idx_a, idx_b], bm25_index=bm25_30)
    with pytest.raises(ValueError, match="dense_partition_doc_ids is required"):
        HybridRetrievalPipeline(dense_partitions=[idx_a, idx_b], bm25_index=bm25_30)
    with pytest.raises(ValueError, match="max_global_id"):
        HybridRetrievalPipeline(
            dense_partitions=[idx_a, idx_b],
            dense_partition_doc_ids=[np.arange(20), np.arange(25, 35)],  # 34 >= 30!
            bm25_index=bm25_30,
        )
    bm25_20 = BM25Index([f"doc {i}" for i in range(20)], cpu_backend="numpy")
    single_pipe = HybridRetrievalPipeline(dense_index=idx_a, bm25_index=bm25_20)
    with pytest.raises(ValueError, match="dense_partitions"):
        single_pipe.search("doc 1", _unit_vecs(rng, 1, 32)[0], k=5, potas_dedup_policy="max_score")
    with pytest.raises(ValueError, match="dense_partitions"):
        single_pipe.search("doc 1", k=5, partition_query_vecs=[_unit_vecs(rng, 1, 32)[0]])

    # Unsupported filter index fails closed
    nf0 = _NoFilterIndex(10, 16)
    nf1 = _NoFilterIndex(10, 16)
    with pytest.raises(TypeError, match="does not support allow_ids/allow_mask"):
        CompactRetrievalIndex.search_partitions(
            [nf0, nf1],
            _unit_vecs(rng, 1, 16)[0],
            k=5,
            doc_id_maps=[np.arange(10), np.arange(10, 20)],
            allow_mask=np.ones((20,), dtype=np.bool_),
        )


def test_empirical_mixed_partition_recovery_and_sub_250us_latency_cpu() -> None:
    """Empirical pure-CPU sanity check: mixed-partition scale/shift + cross-encoder recovery & <0.25 ms/q."""
    rng = np.random.default_rng(20261210)
    n_docs = 2000
    n_queries = 80
    dim_new = 128
    dim_old = 96

    # Ground-truth latent topics (n_docs docs, n_queries queries, 3 planted relevant docs per query)
    docs_new = _unit_vecs(rng, n_docs, dim_new)
    q_new = _unit_vecs(rng, n_queries, dim_new)
    qrels: list[dict[int, float]] = []
    for qi in range(n_queries):
        pos_ids = rng.choice(n_docs, size=3, replace=False).tolist()
        qrel_q: dict[int, float] = {}
        for rank_i, did in enumerate(pos_ids):
            strength = 0.65 - 0.08 * rank_i
            noise = _unit_vecs(rng, 1, dim_new)[0]
            vec = strength * q_new[qi] + math.sqrt(1.0 - strength**2) * noise
            docs_new[did] = vec / max(float(np.linalg.norm(vec)), 1e-12)
            qrel_q[int(did)] = 2.0 if rank_i == 0 else 1.0
        qrels.append(qrel_q)

    # Simulate an older encoder with a DIFFERENT orthogonal embedding space (96d) + strong cosine
    # cone bias (like BGE-small's narrow high-mean cosine cone vs EmbeddingGemma-2 / FastPplx!).
    proj = rng.standard_normal((dim_new, dim_old - 1)).astype(np.float32)
    q_mat, _ = np.linalg.qr(proj)
    q_proj = q_mat[:, : dim_old - 1].astype(np.float32)

    # Cone axis shifts old-encoder cosine mean up by ~+0.55 and compresses spread by ~0.45x
    # (exact geometry of BGE-small vs Emb2/FastPplx where naive merge collapses completely!).
    cone_w = np.float32(0.75)
    body_w = np.float32(math.sqrt(1.0 - float(cone_w) ** 2))
    docs_old_body = docs_new @ q_proj
    docs_old_body /= np.maximum(np.linalg.norm(docs_old_body, axis=1, keepdims=True), 1e-12)
    docs_old = np.concatenate(
        [np.full((n_docs, 1), cone_w, dtype=np.float32), body_w * docs_old_body], axis=1
    )
    docs_old /= np.maximum(np.linalg.norm(docs_old, axis=1, keepdims=True), 1e-12)

    q_old_body = q_new @ q_proj
    q_old_body /= np.maximum(np.linalg.norm(q_old_body, axis=1, keepdims=True), 1e-12)
    q_old = np.concatenate(
        [np.full((n_queries, 1), cone_w, dtype=np.float32), body_w * q_old_body], axis=1
    )
    q_old /= np.maximum(np.linalg.norm(q_old, axis=1, keepdims=True), 1e-12)

    # 50/50 migration split: 50% old shard (1000 docs), 50% new shard (1000 docs)
    is_new = np.zeros((n_docs,), dtype=np.bool_)
    is_new[rng.choice(n_docs, size=n_docs // 2, replace=False)] = True
    old_doc_ids = np.flatnonzero(~is_new).astype(np.int64)
    new_doc_ids = np.flatnonzero(is_new).astype(np.int64)

    full_new_idx = CompactRetrievalIndex(docs_new, mode="int8", cpu_backend="portable_cpp")
    old_idx = CompactRetrievalIndex(docs_old[old_doc_ids], mode="int8", cpu_backend="portable_cpp")
    new_idx = CompactRetrievalIndex(docs_new[new_doc_ids], mode="int8", cpu_backend="portable_cpp")

    # 0 extra vector bytes vs plain CompactRetrievalIndex
    assert old_idx.nbytes == old_doc_ids.size * (dim_old + 2)
    assert new_idx.nbytes == new_doc_ids.size * (dim_new + 2)

    full_i, _ = full_new_idx.search(q_new, k=10)
    cand_k = 200
    oi_all, os_all = old_idx.search(q_old, k=cand_k)
    ni_all, ns_all = new_idx.search(q_new, k=cand_k)

    # Naive uncalibrated merge (old cone scores ~0.65..0.85 crush new scores ~0.25..0.65!)
    naive_ndcgs: list[float] = []
    full_ndcgs: list[float] = []
    for qi in range(n_queries):
        full_ndcgs.append(_ndcg_at_k(full_i[qi], qrels[qi], k=10))
        c_ids = np.concatenate([old_doc_ids[oi_all[qi, :10]], new_doc_ids[ni_all[qi, :10]]])
        c_sc = np.concatenate([os_all[qi, :10], ns_all[qi, :10]])
        naive_top10 = c_ids[np.argsort(-c_sc, kind="mergesort")[:10]]
        naive_ndcgs.append(_ndcg_at_k(naive_top10, qrels[qi], k=10))

    # CompactRetrievalIndex.search_partitions (stateless & streaming EMA)
    potas_i, _ = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
    )
    cal = PoTASCalibrator()
    potas_ema_i, _ = CompactRetrievalIndex.search_partitions(
        [old_idx, new_idx],
        [q_old, q_new],
        k=10,
        candidate_k=cand_k,
        doc_id_maps=[old_doc_ids, new_doc_ids],
        calibrator=cal,
    )

    # HybridRetrievalPipeline with dense_partitions (mode="dense" & mode="hybrid")
    doc_texts = [f"corpus document {i} domain topic_{i % 25}" for i in range(n_docs)]
    bm25 = BM25Index(doc_texts, cpu_backend="portable_cpp")
    pipe = HybridRetrievalPipeline(
        dense_partitions=[old_idx, new_idx],
        dense_partition_doc_ids=[old_doc_ids, new_doc_ids],
        bm25_index=bm25,
        potas_candidate_k=cand_k,
    )
    hyb_dense_i, _ = pipe.search(["domain query"] * n_queries, [q_old, q_new], k=10, mode="dense")
    assert np.array_equal(hyb_dense_i, potas_i)

    full_mean = float(np.mean(full_ndcgs))
    naive_mean = float(np.mean(naive_ndcgs))
    potas_mean = float(np.mean([_ndcg_at_k(potas_i[qi], qrels[qi], k=10) for qi in range(n_queries)]))
    potas_ema_mean = float(np.mean([_ndcg_at_k(potas_ema_i[qi], qrels[qi], k=10) for qi in range(n_queries)]))

    potas_rec = potas_mean / full_mean
    potas_ema_rec = potas_ema_mean / full_mean
    naive_rec = naive_mean / full_mean

    assert potas_rec >= 0.95, f"Stateless PoTAS recovery {potas_rec:.4f} < 0.95 (naive={naive_rec:.4f})"
    assert potas_ema_rec >= 0.95, f"Streaming PoTAS recovery {potas_ema_rec:.4f} < 0.95"
    assert potas_rec > naive_rec + 0.10, f"Expected PoTAS ({potas_rec:.4f}) >> naive ({naive_rec:.4f})"

    # Measure pure per-query PoTAS wiring latency (CompactRetrievalIndex.merge_partition_results)
    # Warmup
    CompactRetrievalIndex.merge_partition_results(
        [(oi_all[0], os_all[0], old_idx.num_docs), (ni_all[0], ns_all[0], new_idx.num_docs)],
        k=10,
        doc_id_maps=[old_doc_ids, new_doc_ids],
    )
    lat_us: list[float] = []
    for qi in range(n_queries):
        t0 = time.perf_counter()
        CompactRetrievalIndex.merge_partition_results(
            [(oi_all[qi], os_all[qi], old_idx.num_docs), (ni_all[qi], ns_all[qi], new_idx.num_docs)],
            k=10,
            doc_id_maps=[old_doc_ids, new_doc_ids],
        )
        lat_us.append((time.perf_counter() - t0) * 1e6)

    med_ms = float(np.median(lat_us)) / 1000.0
    assert med_ms < 0.25, f"Median PoTAS merge_partition_results latency {med_ms:.4f} ms/q >= 0.25 ms/q"


def _locate_e3_cache_dir() -> Path | None:
    env_p = os.environ.get("FAST_SILICON_E3_CACHE_DIR")
    if env_p and (Path(env_p) / "dense_bge.npz").is_file():
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "scratch" / "math_e3_snr_fusion" / "cache"
    if (cand / "dense_bge.npz").is_file():
        return cand
    return None


def test_cached_nanobeir13_via_compact_merge_partition_results_cpu() -> None:
    cache_dir = _locate_e3_cache_dir()
    if cache_dir is None:
        pytest.skip("Local scratch NanoBEIR BGE/Emb2 score cache not present")

    meta = json.loads((cache_dir / "bm25_meta.json").read_text(encoding="utf-8"))
    bge = np.load(cache_dir / "dense_bge.npz")
    emb2 = np.load(cache_dir / "dense_emb2.npz")
    nanobeir_ds = [ds for ds, info in meta["datasets"].items() if info.get("suite") == "nanobeir_en"]
    assert len(nanobeir_ds) == 13

    new_means: list[float] = []
    wired_means: list[float] = []
    lat_us: list[float] = []

    for ds in nanobeir_ds:
        info = meta["datasets"][ds]
        qrels = [
            {int(dk): float(rv) for dk, rv in info["qrels_idx"].get(qid, {}).items()}
            for qid in info["q_ids"]
        ]
        n_docs = int(info["n_docs"])
        bi_all, bs_all = bge[f"{ds}__top_idx"], bge[f"{ds}__top_scores"]
        ei_all, es_all = emb2[f"{ds}__top_idx"], emb2[f"{ds}__top_scores"]

        new_means.append(float(np.mean([_ndcg_at_k(ei_all[q], qrels[q], 10) for q in range(len(qrels))])))

        rng = np.random.default_rng(2026)
        n_new = n_docs // 2
        n_old = n_docs - n_new
        is_new = np.zeros(n_docs, dtype=bool)
        is_new[rng.choice(n_docs, size=n_new, replace=False)] = True

        cal_w = PoTASCalibrator()
        cal_ref = PoTASCalibrator()
        w_vals: list[float] = []
        for q in range(len(qrels)):
            mo = ~is_new[bi_all[q]]
            mn = is_new[ei_all[q]]
            oi, os_ = bi_all[q][mo], bs_all[q][mo]
            ni, ns_ = ei_all[q][mn], es_all[q][mn]

            t0 = time.perf_counter()
            w_i, w_s = CompactRetrievalIndex.merge_partition_results(
                [(oi, os_, n_old), (ni, ns_, n_new)],
                k=10,
                calibrator=cal_w,
            )
            lat_us.append((time.perf_counter() - t0) * 1e6)

            ref = cal_ref.align_and_merge(oi, os_, n_old, ni, ns_, n_new, top_k=10)
            assert np.array_equal(w_i[: ref.indices.size], ref.indices)
            assert np.array_equal(w_s[: ref.scores.size], ref.scores)
            w_vals.append(_ndcg_at_k(w_i, qrels[q], 10))
        wired_means.append(float(np.mean(w_vals)))

    rec = float(np.mean(wired_means)) / float(np.mean(new_means))
    med_ms = float(np.median(lat_us)) / 1000.0
    assert rec >= 0.95, f"Wired 13-NanoBEIR recovery {rec:.4f} < 0.95"
    assert med_ms < 0.25, f"Wired 13-NanoBEIR median latency {med_ms:.4f} ms/q >= 0.25 ms/q"


def test_ivfpq4d_and_compressed_vpack_partitions_filters_int64_and_vector_space_cpu() -> None:
    """P1-2, P1-4, P2-2, P2-3(a): IVFPQ4DIndex & CompressedVPackIndex partitions, filters, 64-bit IDs, vector_space."""
    from fast_shared.retrieval_index import build_compressed_index
    from fast_shared.vpack_ivf import IVFPQ4DIndex

    rng = np.random.default_rng(20261211)
    dim = 512
    n_ivf, n_vpack = 64, 48
    v_ivf = _unit_vecs(rng, n_ivf, dim)
    v_vpack = _unit_vecs(rng, n_vpack, dim)
    q = _unit_vecs(rng, 2, dim)

    big_base = (1 << 33) + 500
    ivf_64_ids = np.arange(big_base, big_base + n_ivf, dtype=np.int64)
    vpack_64_ids = np.arange(big_base + 1000, big_base + 1000 + n_vpack, dtype=np.int64)

    ivf_idx = IVFPQ4DIndex.build(
        v_ivf,
        nlist=4,
        doc_ids=ivf_64_ids,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        cpu_backend="portable_cpp",
    )
    cidx = build_compressed_index(
        v_vpack,
        codec="gw1b_fwht",
        include_rerank_fp16=True,
        use_metal=False,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
    )

    # 1. Fail closed on vector_space mismatch for BOTH IVFPQ4DIndex and CompressedVPackIndex (even when Q=0 or n_eff=0!)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        CompactRetrievalIndex.search_partitions(
            [ivf_idx, cidx],
            q,
            k=8,
            doc_id_maps=[None, vpack_64_ids],
        )
    with pytest.raises(ValueError, match="Vector space mismatch"):
        CompactRetrievalIndex.search_partitions(
            [ivf_idx, cidx],
            np.empty((0, dim), dtype=np.float32),
            k=8,
            doc_id_maps=[None, vpack_64_ids],
            query_vector_spaces=[EMB2_Q512_QR_VECTOR_SPACE, None],
        )

    # 2. Q=0 preserves np.int64 output dtype when IVFPQ4DIndex or doc_id_maps has > int32 max IDs
    q0_i, q0_s, q0_det = CompactRetrievalIndex.search_partitions(
        [ivf_idx, cidx],
        np.empty((0, dim), dtype=np.float32),
        k=8,
        doc_id_maps=[None, vpack_64_ids],
        query_vector_spaces=[EMB2_Q512_QR_VECTOR_SPACE, EMB2_Q512_QR_VECTOR_SPACE],
        return_details=True,
    )
    assert q0_i.dtype == np.int64 and q0_i.shape == (0, 8)
    assert q0_s.dtype == np.float32 and q0_s.shape == (0, 8)
    assert q0_det == []

    # 3. Unfiltered search preserves full 64-bit IDs from IVFPQ4DIndex and mapped CompressedVPackIndex
    ids_u, sc_u = CompactRetrievalIndex.search_partitions(
        [ivf_idx, cidx],
        q,
        k=10,
        candidate_k=32,
        doc_id_maps=[None, vpack_64_ids],
        query_vector_spaces=[EMB2_Q512_QR_VECTOR_SPACE, EMB2_Q512_QR_VECTOR_SPACE],
        use_metal=False,
    )
    assert "mlx" not in sys.modules
    assert ids_u.dtype == np.int64
    assert ids_u.shape == (2, 10)
    all_valid_64 = set(ivf_64_ids.tolist()) | set(vpack_64_ids.tolist())
    assert all(int(x) in all_valid_64 for row in ids_u.tolist() for x in row)

    # 4. Per-partition allow_mask AND global allow_ids (with 64-bit native IVFPQ4DIndex IDs!)
    m_ivf = np.zeros((n_ivf,), dtype=np.bool_)
    m_ivf[:12] = True
    m_vpack = np.zeros((n_vpack,), dtype=np.bool_)
    m_vpack[:10] = True
    allowed_64 = set(ivf_64_ids[:12].tolist()) | set(vpack_64_ids[:10].tolist())

    fm_i, fm_s = CompactRetrievalIndex.search_partitions(
        [ivf_idx, cidx],
        q,
        k=8,
        candidate_k=24,
        doc_id_maps=[None, vpack_64_ids],
        query_vector_spaces=[EMB2_Q512_QR_VECTOR_SPACE, EMB2_Q512_QR_VECTOR_SPACE],
        allow_mask=[m_ivf, m_vpack],
        use_metal=False,
    )
    fi_i, fi_s = CompactRetrievalIndex.search_partitions(
        [ivf_idx, cidx],
        q,
        k=8,
        candidate_k=24,
        doc_id_maps=[None, vpack_64_ids],
        query_vector_spaces=[EMB2_Q512_QR_VECTOR_SPACE, EMB2_Q512_QR_VECTOR_SPACE],
        allow_ids=sorted(allowed_64),
        use_metal=False,
    )
    assert "mlx" not in sys.modules
    assert fm_i.dtype == np.int64 and fi_i.dtype == np.int64
    assert np.array_equal(fm_i, fi_i)
    assert np.array_equal(fm_s, fi_s)
    assert all(int(x) in allowed_64 for row in fm_i.tolist() for x in row)


def test_candidate_k_less_than_k_clamps_to_k_without_truncation_cpu() -> None:
    """P1-1, P2-3(b): explicit candidate_k < k / potas_candidate_k < k must clamp to >= k."""
    rng = np.random.default_rng(1111)
    n0, n1, dim = 40, 40, 32
    v0 = _unit_vecs(rng, n0, dim)
    v1 = _unit_vecs(rng, n1, dim)
    idx0 = CompactRetrievalIndex(v0, mode="int8", cpu_backend="numpy")
    idx1 = CompactRetrievalIndex(v1, mode="int8", cpu_backend="numpy")
    dmap0 = np.arange(0, n0, dtype=np.int64)
    dmap1 = np.arange(n0, n0 + n1, dtype=np.int64)
    q = _unit_vecs(rng, 2, dim)

    # Even with candidate_k=3 and k=12, clamping eff_cand_k >= k ensures full 12 non-sentinel results
    ids_c, sc_c = CompactRetrievalIndex.search_partitions(
        [idx0, idx1], q, k=12, candidate_k=3, doc_id_maps=[dmap0, dmap1]
    )
    ids_ref, sc_ref = CompactRetrievalIndex.search_partitions(
        [idx0, idx1], q, k=12, candidate_k=12, doc_id_maps=[dmap0, dmap1]
    )
    assert ids_c.shape == (2, 12)
    assert bool(np.all(ids_c >= 0))
    assert np.array_equal(ids_c, ids_ref)
    assert np.array_equal(sc_c, sc_ref)

    # Same guarantee on HybridRetrievalPipeline (both __init__ and per-call potas_candidate_k < k)
    bm25 = BM25Index([f"doc {i} alpha" for i in range(n0 + n1)], cpu_backend="numpy")
    pipe = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1],
        dense_partition_doc_ids=[dmap0, dmap1],
        bm25_index=bm25,
        potas_candidate_k=3,
    )
    h_i, h_s = pipe.search(["alpha", "alpha"], q, k=12, mode="dense")
    assert bool(np.all(h_i >= 0))
    assert np.array_equal(h_i, ids_ref)
    assert np.array_equal(h_s, sc_ref)

    h2_i, h2_s = pipe.search(["alpha", "alpha"], q, k=12, mode="dense", potas_candidate_k=2)
    assert np.array_equal(h2_i, ids_ref)
    assert np.array_equal(h2_s, sc_ref)


def test_hybrid_maxsim_last_potas_clearing_exceptions_and_thread_safety_cpu() -> None:
    """P1-3, P2-3(c): dense_partitions + maxsim_index, last_potas_results clearing on non-PoTAS/errors, thread safety."""
    rng = np.random.default_rng(2222)
    n_docs, dim = 60, 32
    v_all = _unit_vecs(rng, n_docs, dim)
    idx0 = CompactRetrievalIndex(v_all[:35], mode="int8", cpu_backend="numpy")
    idx1 = CompactRetrievalIndex(v_all[35:], mode="int8", cpu_backend="numpy")
    dmap0 = np.arange(0, 35, dtype=np.int64)
    dmap1 = np.arange(35, n_docs, dtype=np.int64)

    # Multi-window maxsim_index (2 windows per doc)
    v_win = _unit_vecs(rng, n_docs * 2, dim)
    offs = np.arange(0, (n_docs + 1) * 2, 2, dtype=np.int32)
    ms_idx = CompactRetrievalIndex(v_win, doc_offsets=offs, mode="int8", cpu_backend="numpy")

    texts = [f"clause {i} beta token_{i % 5}" for i in range(n_docs)]
    bm25 = BM25Index(texts, cpu_backend="numpy")

    fail_flag = {"boom": False}

    def _laya_score(_st: Any, _qd: Any) -> float:
        if fail_flag["boom"]:
            raise RuntimeError("synthetic reranker failure")
        return 0.7

    pipe_with_ms = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1],
        dense_partition_doc_ids=[dmap0, dmap1],
        maxsim_index=ms_idx,
        bm25_index=bm25,
        doc_texts=texts,
        reranker=_FakeLayaBackend(_laya_score),
        margin_threshold=10.0,  # forces margin_maxsim escalation
        potas_calibrator=PoTASCalibrator(),
    )
    q = _unit_vecs(rng, 3, dim)
    q_strs = ["beta token_1", "beta token_2", "beta token_3"]

    # 1. PoTAS dense search populates last_potas_results
    pipe_with_ms.search(q_strs, q, k=6, mode="dense")
    assert len(pipe_with_ms.last_potas_results) == 3

    # 2. Non-PoTAS modes (maxsim, maxsim_rerank, margin_maxsim_rerank when maxsim_index is set, bm25, Q=0) clear it!
    for non_potas_mode in ("maxsim", "maxsim_rerank", "margin_maxsim_rerank", "bm25"):
        pipe_with_ms.search(q_strs, q, k=6, mode="dense")
        assert len(pipe_with_ms.last_potas_results) == 3
        pipe_with_ms.search(
            q_strs,
            None if non_potas_mode == "bm25" else q,
            k=6,
            mode=non_potas_mode,  # type: ignore[arg-type]
        )
        assert pipe_with_ms.last_potas_results == [], f"Stale last_potas_results after mode={non_potas_mode}"

    # 3. margin_maxsim with maxsim_index runs PoTAS probe -> populates len == q_n
    pipe_with_ms.search(q_strs, q, k=6, mode="margin_maxsim")
    assert len(pipe_with_ms.last_potas_results) == 3

    # 4. margin_maxsim WITHOUT maxsim_index (partial escalation on multi-window dense_partitions)
    v_mw0 = _unit_vecs(rng, 35 * 2, dim)
    v_mw1 = _unit_vecs(rng, 25 * 2, dim)
    mw0 = CompactRetrievalIndex(v_mw0, doc_offsets=np.arange(0, 71, 2, dtype=np.int32), mode="int8", cpu_backend="numpy")
    mw1 = CompactRetrievalIndex(v_mw1, doc_offsets=np.arange(0, 51, 2, dtype=np.int32), mode="int8", cpu_backend="numpy")
    cal_mw = PoTASCalibrator()
    pipe_mw = HybridRetrievalPipeline(
        dense_partitions=[mw0, mw1],
        dense_partition_doc_ids=[dmap0, dmap1],
        bm25_index=bm25,
        margin_threshold=10.0,
        potas_calibrator=cal_mw,
    )
    pipe_mw.search(q_strs, q, k=6, mode="margin_maxsim")
    assert len(pipe_mw.last_potas_results) == 3
    # Probe updated EMA once per query (3), escalated re-search had update_state=False (not 6!)
    assert cal_mw.queries_seen == 3

    # 5. Exception clears last_potas_results atomically (reranker exception AND validation exception)
    pipe_with_ms.search(q_strs, q, k=6, mode="dense")
    assert len(pipe_with_ms.last_potas_results) == 3
    fail_flag["boom"] = True
    with pytest.raises(RuntimeError, match="synthetic reranker failure"):
        pipe_with_ms.search(q_strs, q, k=6, mode="dense_rerank")
    assert pipe_with_ms.last_potas_results == []
    fail_flag["boom"] = False

    pipe_with_ms.search(q_strs, q, k=6, mode="dense")
    assert len(pipe_with_ms.last_potas_results) == 3
    with pytest.raises(ValueError, match="batch size"):
        pipe_with_ms.search(q_strs, q[:1], k=6, mode="dense")
    assert pipe_with_ms.last_potas_results == []

    # 6. Concurrent multi-threaded search + last_potas_results reads are race-free
    def _concurrent_worker(tid: int) -> bool:
        lrng = np.random.default_rng(500 + tid)
        modes = ("dense", "hybrid", "bm25", "margin_maxsim")
        for step in range(16):
            m = modes[(tid + step) % len(modes)]
            ql = _unit_vecs(lrng, 2, dim)
            out_i, out_s = pipe_with_ms.search(
                ["beta token_1", "beta token_2"],
                None if m == "bm25" else ql,
                k=5,
                mode=m,  # type: ignore[arg-type]
            )
            assert out_i.shape == (2, 5) and out_s.shape == (2, 5)
            snap = pipe_with_ms.last_potas_results
            assert isinstance(snap, list) and len(snap) in (0, 2)
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        assert all(ex.map(_concurrent_worker, range(8)))


def test_vector_space_filtered_empty_p2_strict_init_and_overrides_cpu() -> None:
    """P1-4, P2-1, P2-2, P2-3(d)(e): filtered-empty vector_space fail-closed, strict single-index init, P=1/3, Q=0, embedded -1, overrides."""
    rng = np.random.default_rng(3333)
    n0, n1 = 30, 20
    v0 = _unit_vecs(rng, n0, 64)
    v1_512 = _unit_vecs(rng, n1, 512)
    idx0 = CompactRetrievalIndex(v0, mode="int8", cpu_backend="numpy")
    idx1_vs = CompactRetrievalIndex(
        v1_512, mode="int8", vector_space=EMB2_Q512_QR_VECTOR_SPACE, cpu_backend="numpy"
    )
    dmap0 = np.arange(0, n0, dtype=np.int64)
    dmap1 = np.arange(n0, n0 + n1, dtype=np.int64)
    bm25_50 = BM25Index([f"doc {i} gamma" for i in range(n0 + n1)], cpu_backend="numpy")

    q0 = _unit_vecs(rng, 1, 64)[0]
    q1 = _unit_vecs(rng, 1, 512)[0]

    # 1. Filtered-empty vector_space shard STILL fails closed in BOTH CompactRetrievalIndex and HybridRetrievalPipeline
    mask_only_shard0 = np.zeros((n0 + n1,), dtype=np.bool_)
    mask_only_shard0[:n0] = True  # shard 1 (tagged vector_space) has n_eff == 0!
    with pytest.raises(ValueError, match="Vector space mismatch"):
        CompactRetrievalIndex.search_partitions(
            [idx0, idx1_vs],
            [q0, q1],
            k=5,
            doc_id_maps=[dmap0, dmap1],
            allow_mask=mask_only_shard0,
        )

    pipe_no_qvs = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1_vs],
        dense_partition_doc_ids=[dmap0, dmap1],
        bm25_index=bm25_50,
    )
    with pytest.raises(ValueError, match="Vector space mismatch"):
        pipe_no_qvs.search("gamma", [q0, q1], k=5, mode="hybrid", allow_mask=mask_only_shard0)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        pipe_no_qvs.search(
            "gamma", [q0, q1], k=5, mode="hybrid", allow_mask=np.zeros((n0 + n1,), dtype=np.bool_)
        )

    # 2. HybridRetrievalPipeline.__init__ validates dense_partition_query_vector_spaces & rejects conflicts
    with pytest.raises(ValueError, match="Vector space mismatch"):
        HybridRetrievalPipeline(
            dense_partitions=[idx0, idx1_vs],
            dense_partition_doc_ids=[dmap0, dmap1],
            bm25_index=bm25_50,
            dense_partition_query_vector_spaces=[None, None],
        )
    with pytest.raises(ValueError, match="not both"):
        HybridRetrievalPipeline(
            dense_partitions=[idx0, idx1_vs],
            dense_partition_doc_ids=[dmap0, dmap1],
            bm25_index=bm25_50,
            query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            dense_partition_query_vector_spaces=[None, EMB2_Q512_QR_VECTOR_SPACE],
        )

    pipe_vs_ok = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1_vs],
        dense_partition_doc_ids=[dmap0, dmap1],
        bm25_index=bm25_50,
        dense_partition_query_vector_spaces=[None, EMB2_Q512_QR_VECTOR_SPACE],
    )
    with pytest.raises(ValueError, match="Cannot pass per-call `query_vector_space`"):
        pipe_vs_ok.search(
            "gamma", [q0, q1], k=5, mode="dense", query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
    ok_i, ok_s = pipe_vs_ok.search("gamma", [q0, q1], k=5, mode="hybrid", allow_mask=mask_only_shard0)
    assert ok_i.shape == (5,) and all(0 <= int(x) < n0 for x in ok_i.tolist())

    # 3. P2-1: Single-index HybridRetrievalPipeline.__init__ rejects non-default PoTAS kwargs
    bm25_30 = BM25Index([f"doc {i} gamma" for i in range(n0)], cpu_backend="numpy")
    with pytest.raises(ValueError, match="potas_config requires `dense_partitions`"):
        HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30, potas_config=PoTASConfig())
    with pytest.raises(ValueError, match="potas_candidate_k requires `dense_partitions`"):
        HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30, potas_candidate_k=50)
    with pytest.raises(ValueError, match="potas_target_partition requires `dense_partitions`"):
        HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30, potas_target_partition=0)
    with pytest.raises(ValueError, match="potas_dedup_policy requires `dense_partitions`"):
        HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30, potas_dedup_policy="max_score")
    with pytest.raises(ValueError, match="potas_update_state requires `dense_partitions`"):
        HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30, potas_update_state=False)

    # 4. P2-2: nested bool ndarray inside Python list rejected; all-True allow_mask uses fast BM25 path identically
    with pytest.raises(ValueError, match="not booleans"):
        CompactRetrievalIndex.merge_partition_results(
            [([np.array([True, False])], [np.array([0.5, 0.4])], 10)], k=2
        )
    single_pipe = HybridRetrievalPipeline(dense_index=idx0, bm25_index=bm25_30)
    ub_i, ub_s = single_pipe.search("gamma", None, k=8, mode="bm25")
    orig_bm25_search = bm25_30.search
    bm25_fast_calls = 0

    def _spy_bm25_search(*args: Any, **kwargs: Any) -> Any:
        nonlocal bm25_fast_calls
        bm25_fast_calls += 1
        return orig_bm25_search(*args, **kwargs)

    bm25_30.search = _spy_bm25_search  # type: ignore[method-assign]
    try:
        atb_i, atb_s = single_pipe.search(
            "gamma", None, k=8, mode="bm25", allow_mask=np.ones((n0,), dtype=np.bool_)
        )
        assert bm25_fast_calls == 1
        assert np.array_equal(ub_i, atb_i) and np.array_equal(ub_s, atb_s)
        u_i, u_s = single_pipe.search("gamma", q0, k=8, mode="hybrid")
        at_i, at_s = single_pipe.search(
            "gamma", q0, k=8, mode="hybrid", allow_mask=np.ones((n0,), dtype=np.bool_)
        )
        assert bm25_fast_calls == 3
        assert np.array_equal(u_i, at_i) and np.allclose(u_s, at_s, atol=1e-6)
    finally:
        bm25_30.search = orig_bm25_search  # type: ignore[method-assign]

    # 5. P2-3(e): Embedded non-trailing -1 sentinels, P=1, P=3, Q=0, and per-call potas_* overrides
    emb_i, emb_s = CompactRetrievalIndex.merge_partition_results(
        [
            (np.array([0, -1, 2, -1, 1], dtype=np.int32), np.array([0.9, -1e30, 0.7, -1e30, 0.8], dtype=np.float32), 20),
            (np.array([-1, 0, 1, -1], dtype=np.int32), np.array([-1e30, 0.85, 0.65, -1e30], dtype=np.float32), 20),
        ],
        k=5,
        assume_sorted=False,
        doc_id_maps=[np.array([10, 11, 12], dtype=np.int64), np.array([20, 21], dtype=np.int64)],
    )
    assert set(emb_i.tolist()) == {10, 11, 12, 20, 21}
    assert bool(np.all(np.isfinite(emb_s)))

    # P == 1 on HybridRetrievalPipeline
    pipe_p1 = HybridRetrievalPipeline(dense_partitions=[idx0], bm25_index=bm25_30)
    p1_i, p1_s = pipe_p1.search("gamma", q0, k=6, mode="hybrid")
    s1_i, s1_s = single_pipe.search("gamma", q0, k=6, mode="hybrid")
    assert np.array_equal(p1_i, s1_i) and np.array_equal(p1_s, s1_s)

    # P == 3 on HybridRetrievalPipeline + Q == 0 + per-call potas_* overrides
    p3_a = CompactRetrievalIndex(_unit_vecs(rng, 20, 32), mode="int8", cpu_backend="numpy")
    p3_b = CompactRetrievalIndex(_unit_vecs(rng, 20, 32), mode="int8", cpu_backend="numpy")
    p3_c = CompactRetrievalIndex(_unit_vecs(rng, 10, 32), mode="int8", cpu_backend="numpy")
    cal_a, cal_b = PoTASCalibrator(), PoTASCalibrator()
    pipe_p3 = HybridRetrievalPipeline(
        dense_partitions=[p3_a, p3_b, p3_c],
        dense_partition_doc_ids=[np.arange(0, 20), np.arange(15, 35), np.arange(35, 45)],  # 5 overlap!
        bm25_index=BM25Index([f"doc {i} delta" for i in range(45)], cpu_backend="numpy"),
        potas_calibrator={0: cal_a, 1: cal_b},
    )
    q32 = _unit_vecs(rng, 2, 32)
    p3_i, p3_s = pipe_p3.search(["delta", "delta"], q32, k=8, mode="hybrid")
    assert p3_i.shape == (2, 8) and cal_a.queries_seen == 2 and cal_b.queries_seen == 2
    assert len(pipe_p3.last_potas_results) == 2

    # Q == 0 clears last_potas_results and does not mutate calibrators
    q0_hi, q0_hs = pipe_p3.search([], np.empty((0, 32), dtype=np.float32), k=8, mode="hybrid")
    assert q0_hi.shape == (0, 8) and q0_hs.shape == (0, 8)
    assert pipe_p3.last_potas_results == []
    assert cal_a.queries_seen == 2 and cal_b.queries_seen == 2

    # Per-call overrides: potas_target_partition=0, potas_dedup_policy="max_score", potas_config, potas_calibrator
    cal_ov1, cal_ov2 = PoTASCalibrator(PoTASConfig(ema_weight=0.25)), PoTASCalibrator(PoTASConfig(ema_weight=0.25))
    ov_i, ov_s = pipe_p3.search(
        "delta",
        q32[0],
        k=8,
        mode="dense",
        potas_target_partition=0,
        potas_dedup_policy="max_score",
        potas_config=PoTASConfig(ema_weight=0.25),
        potas_calibrator=[None, cal_ov1, cal_ov2],
        potas_candidate_k=15,
        potas_update_state=True,
    )
    assert ov_i.shape == (8,) and cal_ov1.queries_seen == 1 and cal_ov2.queries_seen == 1
    assert pipe_p3.last_potas_results[0].target_partition == 0
    assert cal_a.queries_seen == 2 and cal_b.queries_seen == 2


def test_round2_ivf_global_mask_per_part_ids_int64_empty_cpu_backend_and_maxsim_vpack_cpu() -> None:
    """Round-2 P1-1, P2-5, P2-6: IVF global allow_mask/per-part allow_ids, empty int64 dtype, cpu_backend, multi-vector search_maxsim."""
    from fast_shared.retrieval_index import build_compressed_index
    from fast_shared.vpack_ivf import IVFPQ4DIndex

    rng = np.random.default_rng(20261212)
    dim = 128

    # 1. P1-1(a): Global allow_mask & boolean allow_ids on sharded, PERMUTED IVF doc_ids_i64 (doc_id_maps=None)
    n_total = 80
    perm = rng.permutation(n_total).astype(np.int64)
    ids_p0 = perm[:48]
    ids_p1 = perm[48:]
    v_p0 = _unit_vecs(rng, int(ids_p0.size), dim)
    v_p1 = _unit_vecs(rng, int(ids_p1.size), dim)
    q = _unit_vecs(rng, 2, dim)

    ivf0 = IVFPQ4DIndex.build(v_p0, nlist=4, doc_ids=ids_p0, cpu_backend="portable_cpp")
    ivf1 = IVFPQ4DIndex.build(v_p1, nlist=4, doc_ids=ids_p1, cpu_backend="portable_cpp")

    g_mask = np.zeros((n_total,), dtype=np.bool_)
    allowed_global = sorted(set(ids_p0[:12].tolist()) | set(ids_p1[:8].tolist()))
    g_mask[allowed_global] = True

    gm_i, gm_s = CompactRetrievalIndex.search_partitions(
        [ivf0, ivf1], q, k=10, candidate_k=24, allow_mask=g_mask
    )
    gb_i, gb_s = CompactRetrievalIndex.search_partitions(
        [ivf0, ivf1], q, k=10, candidate_k=24, allow_ids=g_mask
    )
    gi_i, gi_s = CompactRetrievalIndex.search_partitions(
        [ivf0, ivf1], q, k=10, candidate_k=24, allow_ids=allowed_global
    )
    allowed_set = set(allowed_global)
    assert all(int(x) in allowed_set for row in gm_i.tolist() for x in row)
    assert np.array_equal(gm_i, gb_i) and np.array_equal(gm_s, gb_s)
    assert np.array_equal(gm_i, gi_i) and np.array_equal(gm_s, gi_s)

    # Out-of-range global allow_mask length against native doc_ids_i64 must fail closed
    with pytest.raises(ValueError, match="doc_ids_i64"):
        CompactRetrievalIndex.search_partitions(
            [ivf0, ivf1], q, k=5, allow_mask=np.ones((n_total - 10,), dtype=np.bool_)
        )

    # 2. P1-1(b): Per-partition allow_ids with 64-bit native IVFPQ4DIndex.doc_ids_i64 (doc_id_maps=[None, dmap1])
    big_base = (1 << 33) + 123
    ivf_64_ids = np.arange(big_base, big_base + 48, dtype=np.int64)
    c_64_ids = np.arange(big_base + 500, big_base + 532, dtype=np.int64)
    ivf64 = IVFPQ4DIndex.build(v_p0, nlist=4, doc_ids=ivf_64_ids, cpu_backend="portable_cpp")
    c_idx = CompactRetrievalIndex(_unit_vecs(rng, 32, dim), mode="int8", cpu_backend="numpy")

    m_ivf64 = np.zeros((48,), dtype=np.bool_)
    m_ivf64[:10] = True
    m_c = np.zeros((32,), dtype=np.bool_)
    m_c[:8] = True
    pp_i, pp_s = CompactRetrievalIndex.search_partitions(
        [ivf64, c_idx],
        q,
        k=8,
        candidate_k=20,
        doc_id_maps=[None, c_64_ids],
        allow_ids=[ivf_64_ids[:10].tolist(), list(range(8))],
    )
    pm_i, pm_s = CompactRetrievalIndex.search_partitions(
        [ivf64, c_idx],
        q,
        k=8,
        candidate_k=20,
        doc_id_maps=[None, c_64_ids],
        allow_mask=[m_ivf64, m_c],
    )
    pb_i, pb_s = CompactRetrievalIndex.search_partitions(
        [ivf64, c_idx],
        q,
        k=8,
        candidate_k=20,
        doc_id_maps=[None, c_64_ids],
        allow_ids=[m_ivf64, list(range(8))],
    )
    allowed_64 = set(ivf_64_ids[:10].tolist()) | set(c_64_ids[:8].tolist())
    assert pp_i.dtype == np.int64
    assert np.array_equal(pp_i, pm_i) and np.array_equal(pp_s, pm_s)
    assert np.array_equal(pp_i, pb_i) and np.array_equal(pp_s, pb_s)
    assert all(int(x) in allowed_64 for row in pp_i.tolist() for x in row)
    # Confirm 64-bit IVF hits actually survived (not silently dropped!)
    ivf_only_i, _ = CompactRetrievalIndex.search_partitions(
        [ivf64, c_idx],
        q,
        k=5,
        candidate_k=20,
        doc_id_maps=[None, c_64_ids],
        allow_ids=[ivf_64_ids[:10].tolist(), []],
    )
    assert all(int(x) in set(ivf_64_ids[:10].tolist()) for row in ivf_only_i.tolist() for x in row)

    # 3. P2-5: int64 dtype preserved on Q == 0 & all-empty partitions in BOTH merge_partition_results & search_partitions
    m0_i, m0_s = CompactRetrievalIndex.merge_partition_results(
        [
            (np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32), 32),
            (np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32), 32),
        ],
        k=4,
        doc_id_maps=[c_64_ids, c_64_ids],
    )
    assert m0_i.dtype == np.int64 and m0_i.shape == (0, 4) and m0_s.shape == (0, 4)

    me_i, _ = CompactRetrievalIndex.merge_partition_results(
        [
            (np.empty((2, 0), dtype=np.int32), np.empty((2, 0), dtype=np.float32), 0),
            (np.empty((2, 0), dtype=np.int32), np.empty((2, 0), dtype=np.float32), 0),
        ],
        k=4,
        doc_id_maps=[c_64_ids, c_64_ids],
    )
    assert me_i.dtype == np.int64 and me_i.shape == (2, 4) and bool(np.all(me_i == -1))

    # All-False allow_mask (n_eff == 0 everywhere) with native 64-bit IVF doc_ids_i64 & doc_id_maps=[None]
    se_i, se_s, se_det = CompactRetrievalIndex.search_partitions(
        [ivf64],
        q,
        k=4,
        allow_mask=[np.zeros((48,), dtype=np.bool_)],
        return_details=True,
    )
    assert se_i.dtype == np.int64 and se_i.shape == (2, 4) and bool(np.all(se_i == -1))
    assert se_s.shape == (2, 4) and len(se_det) == 2

    se1_i, se1_s = CompactRetrievalIndex.search_partitions(
        [ivf64],
        q[0],
        k=4,
        allow_mask=[np.zeros((48,), dtype=np.bool_)],
    )
    assert se1_i.dtype == np.int64 and se1_i.shape == (4,) and bool(np.all(se1_i == -1))

    # 4. P2-6(a): cpu_backend forwarding for non-"auto" IVF search_fn
    seen_backends: list[str | None] = []

    class _SpyIVFPartition:
        def __init__(self, cpu_backend: str) -> None:
            self.num_docs = 6
            self.cpu_backend = cpu_backend

        def search(
            self,
            q_2d: np.ndarray,
            *,
            top_k: int = 4,
            cpu_backend: str = "auto",
            allow_mask: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            seen_backends.append(cpu_backend)
            qn = int(q_2d.shape[0])
            valid = np.flatnonzero(allow_mask) if allow_mask is not None else np.arange(self.num_docs)
            take = min(int(top_k), int(valid.size))
            ids = np.full((qn, int(top_k)), -1, dtype=np.int64)
            scs = np.full((qn, int(top_k)), -1e30, dtype=np.float32)
            if take > 0:
                ids[:, :take] = valid[:take]
                scs[:, :take] = np.linspace(0.9, 0.2, take, dtype=np.float32)
            return scs, ids

    CompactRetrievalIndex.search_partitions(
        [_SpyIVFPartition("portable_cpp"), _SpyIVFPartition("auto")],
        q,
        k=3,
        doc_id_maps=[np.arange(0, 6), np.arange(6, 12)],
    )
    assert seen_backends == ["portable_cpp", "auto"]

    # 5. P2-6(b): Multi-vector CompressedVPackIndex dispatches via search_maxsim (not search_dense!)
    n_mv = 24
    v_mv = _unit_vecs(rng, n_mv * 2, dim)
    offs_mv = np.arange(0, (n_mv + 1) * 2, 2, dtype=np.int32)
    mv_vpack = build_compressed_index(
        v_mv,
        doc_offsets=offs_mv,
        codec="gw1b_fwht",
        include_rerank_fp16=True,
        use_metal=False,
    )
    assert mv_vpack.is_multi_vector
    dmap_mv = np.arange(100, 100 + n_mv, dtype=np.int64)
    dmap_c = np.arange(0, 32, dtype=np.int64)
    mv_mask = np.zeros((n_mv,), dtype=np.bool_)
    mv_mask[:8] = True
    mv_i, mv_s = CompactRetrievalIndex.search_partitions(
        [c_idx, mv_vpack],
        q,
        k=6,
        candidate_k=16,
        doc_id_maps=[dmap_c, dmap_mv],
        allow_mask=[m_c, mv_mask],
        use_metal=False,
    )
    assert "mlx" not in sys.modules
    assert mv_i.shape == (2, 6) and mv_s.shape == (2, 6)
    allowed_mv = set(dmap_c[:8].tolist()) | set(dmap_mv[:8].tolist())
    assert all(int(x) in allowed_mv for row in mv_i.tolist() for x in row)


def test_round2_hybrid_maxsim_vector_space_q0_and_pre_validation_potas_clear_cpu() -> None:
    """Round-2 P1-2, P2-3, P2-4: eff_ms_q_vs forwarding, Q==0 vector_space checks, pre-_run_batch last_potas_results clear."""
    rng = np.random.default_rng(20261213)
    n0, n1 = 30, 20
    n_total = n0 + n1
    v0_64 = _unit_vecs(rng, n0, 64)
    v1_512 = _unit_vecs(rng, n1, 512)
    idx0 = CompactRetrievalIndex(v0_64, mode="int8", cpu_backend="numpy")
    idx1_vs = CompactRetrievalIndex(
        v1_512, mode="int8", vector_space=EMB2_Q512_QR_VECTOR_SPACE, cpu_backend="numpy"
    )
    # Multi-window maxsim_index in EMB2_Q512_QR_VECTOR_SPACE
    v_ms = _unit_vecs(rng, n_total * 2, 512)
    offs_ms = np.arange(0, (n_total + 1) * 2, 2, dtype=np.int32)
    ms_vs = CompactRetrievalIndex(
        v_ms,
        doc_offsets=offs_ms,
        mode="int8",
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        cpu_backend="numpy",
    )
    dmap0 = np.arange(0, n0, dtype=np.int64)
    dmap1 = np.arange(n0, n_total, dtype=np.int64)
    texts = [f"clause {i} omega" for i in range(n_total)]
    bm25 = BM25Index(texts, cpu_backend="numpy")

    q0 = _unit_vecs(rng, 2, 64)
    q1 = _unit_vecs(rng, 2, 512)
    q_strs = ["omega", "omega"]

    # 1. P1-2: dense_partition_query_vector_spaces[eff_potas_tgt] forwarded to maxsim_index across all maxsim modes
    pipe_ms_vs = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1_vs],
        dense_partition_doc_ids=[dmap0, dmap1],
        maxsim_index=ms_vs,
        bm25_index=bm25,
        doc_texts=texts,
        reranker=_FakeLayaBackend(lambda _st, _qd: 0.75),
        margin_threshold=10.0,
        dense_partition_query_vector_spaces=[None, EMB2_Q512_QR_VECTOR_SPACE],
    )
    for mode_ok in ("maxsim", "margin_maxsim", "maxsim_rerank", "margin_maxsim_rerank"):
        out_i, out_s = pipe_ms_vs.search(q_strs, [q0, q1], k=5, mode=mode_ok)  # type: ignore[arg-type]
        assert out_i.shape == (2, 5) and out_s.shape == (2, 5)
        if mode_ok == "margin_maxsim":
            assert len(pipe_ms_vs.last_potas_results) == 2
        else:
            assert pipe_ms_vs.last_potas_results == []

    # When potas_target_partition=0 (vector_space=None), maxsim_index (EMB2_Q512_QR) MUST fail closed
    # on normal search, empty-filter search, AND Q == 0!
    empty_mask = np.zeros((n_total,), dtype=np.bool_)
    for mode_bad in ("maxsim", "margin_maxsim", "maxsim_rerank", "margin_maxsim_rerank"):
        with pytest.raises(ValueError, match="Vector space mismatch"):
            pipe_ms_vs.search(
                q_strs,
                [q0, q1],
                k=5,
                mode=mode_bad,  # type: ignore[arg-type]
                potas_target_partition=0,
            )
        with pytest.raises(ValueError, match="Vector space mismatch"):
            pipe_ms_vs.search(
                q_strs,
                [q0, q1],
                k=5,
                mode=mode_bad,  # type: ignore[arg-type]
                potas_target_partition=0,
                allow_mask=empty_mask,
            )
        with pytest.raises(ValueError, match="Vector space mismatch"):
            pipe_ms_vs.search(
                [],
                [np.empty((0, 64), dtype=np.float32), np.empty((0, 512), dtype=np.float32)],
                k=5,
                mode=mode_bad,  # type: ignore[arg-type]
                potas_target_partition=0,
            )

    # 2. P2-4: Q == 0 validates dense_partitions vector_space for dense/hybrid, while bm25 stays unaffected
    pipe_untagged_qvs = HybridRetrievalPipeline(
        dense_partitions=[idx0, idx1_vs],
        dense_partition_doc_ids=[dmap0, dmap1],
        bm25_index=bm25,
    )
    for dense_mode in ("dense", "hybrid"):
        with pytest.raises(ValueError, match="Vector space mismatch"):
            pipe_untagged_qvs.search(
                [],
                [np.empty((0, 64), dtype=np.float32), np.empty((0, 512), dtype=np.float32)],
                k=5,
                mode=dense_mode,  # type: ignore[arg-type]
            )
    b0_i, b0_s = pipe_untagged_qvs.search([], None, k=5, mode="bm25")
    assert b0_i.shape == (0, 5) and b0_s.shape == (0, 5)

    # 3. P2-3: Pre-_run_batch validation errors in search() & search_detailed() clear last_potas_results
    for fn_name in ("search", "search_detailed"):
        fn = getattr(pipe_ms_vs, fn_name)
        pipe_ms_vs.search(q_strs, [q0, q1], k=5, mode="dense")
        assert len(pipe_ms_vs.last_potas_results) == 2
        with pytest.raises(ValueError, match="k must be"):
            fn(q_strs, [q0, q1], k=0, mode="dense")
        assert pipe_ms_vs.last_potas_results == []

        pipe_ms_vs.search(q_strs, [q0, q1], k=5, mode="dense")
        assert len(pipe_ms_vs.last_potas_results) == 2
        with pytest.raises(ValueError, match="mode must be"):
            fn(q_strs, [q0, q1], k=5, mode="invalid_mode")
        assert pipe_ms_vs.last_potas_results == []

        pipe_ms_vs.search(q_strs, [q0, q1], k=5, mode="dense")
        assert len(pipe_ms_vs.last_potas_results) == 2
        with pytest.raises(ValueError, match="fusion_mode must be"):
            fn(q_strs, [q0, q1], k=5, mode="hybrid", fusion_mode="bogus_fusion")
        assert pipe_ms_vs.last_potas_results == []

        pipe_ms_vs.search(q_strs, [q0, q1], k=5, mode="dense")
        assert len(pipe_ms_vs.last_potas_results) == 2
        with pytest.raises(TypeError):
            fn(12345, [q0, q1], k=5, mode="dense")
        assert pipe_ms_vs.last_potas_results == []
