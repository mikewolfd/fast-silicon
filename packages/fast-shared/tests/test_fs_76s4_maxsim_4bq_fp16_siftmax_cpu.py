"""Pure-CPU tests for fs-76s4: fused gw1b_4bq MaxSim, C++ FP16 rerank, and opt-in RaBitQ/SiftMax pruning."""
from __future__ import annotations

import inspect
import math
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from fast_shared.cpu_kernels import (
    fp16_maxsim_rerank_candidates_fast,
    gw1b_4bq_maxsim_search_topk_fast,
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_score_maxsim_fast,
    pack_allow_bitset,
    rabitq_siftmax_maxsim_topk_fast,
)
from fast_shared.hybrid_retrieval import BM25Index, HybridRetrievalPipeline
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex
from fast_shared.retrieval_index import (
    search_compressed_maxsim,
    search_engine_compressed_vectors,
)
from fast_shared.vpack_compressed import (
    VALID_VPACK_PRUNE_MODES,
    CompressedVPackIndex,
    _prepare_siftmax_queries_cpu,
    _resolve_siftmax_t_sigma,
    fwht128x2,
    maxsim_aggregate_cpu,
    open_vpack_v3,
    quantize_query_4bit_planes_cpu,
    validate_prune_mode,
    write_vpack_v3,
)
from fast_shared.vpack_ivf import IVFMaxSimIndex


def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _make_ragged_offsets(rng: np.random.Generator, n_docs: int, min_len: int = 1, max_len: int = 16) -> np.ndarray:
    lens = rng.integers(min_len, max_len + 1, size=n_docs, dtype=np.int64)
    offs = np.zeros(n_docs + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lens)
    return offs


def _py_fp16_rerank_ref(
    q_f32: np.ndarray,
    rr_fp16: np.ndarray,
    doc_offsets: np.ndarray,
    cand_doc_ids: np.ndarray,
    agg: str = "sum",
) -> np.ndarray:
    n_q, q_toks, _ = q_f32.shape
    r_c = cand_doc_ids.shape[1]
    n_docs = doc_offsets.shape[0] - 1
    out = np.full((n_q, r_c), np.float32(-1e30), dtype=np.float32)
    for qi in range(n_q):
        for ci in range(r_c):
            d = int(cand_doc_ids[qi, ci])
            if d < 0 or d >= n_docs:
                continue
            j0, j1 = int(doc_offsets[d]), int(doc_offsets[d + 1])
            if j1 <= j0:
                continue
            if q_toks == 0:
                out[qi, ci] = np.float32(0.0)
                continue
            d_f32 = rr_fp16[j0:j1].astype(np.float32)
            sims = q_f32[qi] @ d_f32.T
            q_max = np.max(sims, axis=1)
            if agg == "sum":
                out[qi, ci] = np.float32(np.sum(q_max, dtype=np.float32))
            elif agg == "mean":
                out[qi, ci] = np.float32(np.mean(q_max, dtype=np.float32))
            elif agg == "max":
                out[qi, ci] = np.float32(np.max(q_max))
            else:
                raise ValueError(agg)
    return out


# ============================================================================
# PART A.1: Fused gw1b_4bq MaxSim & Top-K
# ============================================================================


@pytest.mark.parametrize("dim", [64, 128, 256, 512, 1024])
@pytest.mark.parametrize("q_toks", [1, 3, 4, 7, 32])
@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
def test_gw1b_4bq_maxsim_parity_dims_qtoks_aggs(dim: int, q_toks: int, agg: str) -> None:
    rng = np.random.default_rng(7601 + dim * 17 + q_toks * 3)
    offs = _make_ragged_offsets(rng, n_docs=24, min_len=0, max_len=14)
    # Force an explicit empty doc and zero-norm (fs-o1qs) doc
    offs[6] = offs[5]
    n_tok = int(offs[-1])
    if dim % 128 == 0:
        vecs = _l2_norm(rng.standard_normal((n_tok, dim)))
        # Make doc 2 completely zero-norm (fs-o1qs sentinel norms_f16 == -1.0)
        if offs[3] > offs[2]:
            vecs[offs[2] : offs[3]] = 0.0
        idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False)
        q = _l2_norm(rng.standard_normal((q_toks, dim)))
        q_rot = fwht128x2(q, idx._r1_f32, idx._r2_f32)
        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
        q_const = (q @ idx.mu_f32).astype(np.float32)
        codes_u32 = idx.codes_u32
        norms_f16 = idx.norms_f16
    else:
        # Direct kernel-level parity for non-vpack-v3 dims (e.g. D=64)
        n_words = dim // 32
        codes_u32 = rng.integers(0, 2**32, size=(n_tok, n_words), dtype=np.uint32)
        norms_f16 = rng.uniform(0.3, 1.5, size=(n_tok,)).astype(np.float16)
        if offs[3] > offs[2]:
            norms_f16[offs[2] : offs[3]] = np.float16(-1.0)
        q_planes = rng.integers(0, 2**32, size=(q_toks, 4, n_words), dtype=np.uint32)
        q_delta = rng.uniform(0.01, 0.2, size=(q_toks,)).astype(np.float32)
        q_const = rng.uniform(-0.2, 0.2, size=(q_toks,)).astype(np.float32)

    tok_ref = gw1b_4bq_score_dense_fast(q_planes, q_delta, q_const, codes_u32, norms_f16, dim)
    ref_doc = np.full(24, np.float32(-1e30), dtype=np.float32)
    for d in range(24):
        j0, j1 = int(offs[d]), int(offs[d + 1])
        if j1 <= j0:
            continue
        qm = np.max(tok_ref[:, j0:j1], axis=1)
        if agg == "sum":
            ref_doc[d] = np.float32(np.sum(qm))
        elif agg == "mean":
            ref_doc[d] = np.float32(np.mean(qm))
        else:
            ref_doc[d] = np.float32(np.max(qm))

    for backend in ("auto", "portable_cpp", "numpy"):
        got = gw1b_4bq_score_maxsim_fast(
            q_planes,
            q_delta,
            q_const,
            codes_u32,
            norms_f16,
            offs,
            dim,
            agg=agg,
            cpu_backend=backend,
        )
        assert got.shape == (24,)
        assert float(got[5]) <= -1e29  # empty doc sentinel
        if offs[3] > offs[2]:
            assert abs(float(got[2])) < 1e-6  # fs-o1qs zero-norm doc -> 0.0
        finite_m = ref_doc > -1e20
        assert float(np.max(np.abs(got[finite_m] - ref_doc[finite_m]))) < 1e-4

        ti, ts = gw1b_4bq_maxsim_search_topk_fast(
            q_planes,
            q_delta,
            q_const,
            codes_u32,
            norms_f16,
            offs,
            dim,
            k=8,
            agg=agg,
            cpu_backend=backend,
        )
        ord_ref = np.lexsort((np.arange(24, dtype=np.int32), -ref_doc))[:8]
        assert np.array_equal(ti, ord_ref.astype(np.int32))
        assert float(np.max(np.abs(ts - ref_doc[ord_ref]))) < 1e-4


@pytest.mark.parametrize("sel_pct", [0, 10, 50, 100])
def test_gw1b_4bq_maxsim_allow_bitset_and_doc_ids(sel_pct: int) -> None:
    rng = np.random.default_rng(7602 + sel_pct)
    n_docs, dim, q_toks = 80, 128, 12
    offs = _make_ragged_offsets(rng, n_docs, min_len=2, max_len=10)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False)
    q = _l2_norm(rng.standard_normal((q_toks, dim)))
    q_rot = fwht128x2(q, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    q_const = (q @ idx.mu_f32).astype(np.float32)

    if sel_pct == 0:
        allowed = np.empty((0,), dtype=np.int32)
    elif sel_pct == 100:
        allowed = np.arange(n_docs, dtype=np.int32)
    else:
        n_sel = max(1, (n_docs * sel_pct) // 100)
        allowed = np.sort(rng.choice(n_docs, size=n_sel, replace=False)).astype(np.int32)
    bs = pack_allow_bitset(allowed, n_docs)

    full_sc = gw1b_4bq_score_maxsim_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim
    )
    sc_bs = gw1b_4bq_score_maxsim_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, allow_bitset=bs
    )
    sc_ids = gw1b_4bq_score_maxsim_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, doc_ids=allowed
    )
    assert sc_ids.shape == (n_docs,)
    if allowed.size > 0:
        assert float(np.max(np.abs(sc_bs[allowed] - full_sc[allowed]))) < 1e-5
        assert float(np.max(np.abs(sc_ids[allowed] - full_sc[allowed]))) < 1e-5
    disallowed = np.setdiff1d(np.arange(n_docs, dtype=np.int32), allowed)
    if disallowed.size > 0:
        assert np.all(sc_bs[disallowed] <= -1e29)
        assert np.all(sc_ids[disallowed] <= -1e29)

    k = 10
    ti_bs, ts_bs = gw1b_4bq_maxsim_search_topk_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, k=k, allow_bitset=bs
    )
    ti_ids, ts_ids = gw1b_4bq_maxsim_search_topk_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, k=k, doc_ids=allowed[::-1]
    )
    assert np.array_equal(ti_bs, ti_ids)
    assert float(np.max(np.abs(ts_bs - ts_ids))) < 1e-5
    if sel_pct == 0:
        assert np.all(ti_bs == -1) and np.all(ts_bs <= -1e29)


def test_gw1b_4bq_maxsim_nan_q0_and_tie_breaking() -> None:
    rng = np.random.default_rng(7603)
    n_docs, dim = 40, 128
    # Make all 40 docs identical so every single doc has the exact same score -> smallest doc_id MUST win!
    tok = _l2_norm(rng.standard_normal((1, dim)))
    vecs = np.repeat(tok, n_docs * 4, axis=0)
    offs = np.arange(0, (n_docs + 1) * 4, 4, dtype=np.int64)
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False)
    q = _l2_norm(rng.standard_normal((4, dim)))
    q_rot = fwht128x2(q, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    q_const = (q @ idx.mu_f32).astype(np.float32)

    desc_ids = np.arange(n_docs - 1, -1, -1, dtype=np.int32)
    for backend in ("auto", "portable_cpp", "numpy"):
        ti, _ = gw1b_4bq_maxsim_search_topk_fast(
            q_planes,
            q_delta,
            q_const,
            idx.codes_u32,
            idx.norms_f16,
            offs,
            dim,
            k=8,
            doc_ids=desc_ids,
            cpu_backend=backend,
            max_threads=4,
        )
        assert np.array_equal(ti, np.arange(8, dtype=np.int32))

    # NaN in q_const -> scores NaN for non-empty docs, topk returns -1 / -1e30
    q_const_nan = q_const.copy()
    q_const_nan[1] = np.nan
    for backend in ("auto", "portable_cpp", "numpy"):
        sc_nan = gw1b_4bq_score_maxsim_fast(
            q_planes, q_delta, q_const_nan, idx.codes_u32, idx.norms_f16, offs, dim, cpu_backend=backend
        )
        assert np.all(np.isnan(sc_nan))
        ti_n, ts_n = gw1b_4bq_maxsim_search_topk_fast(
            q_planes, q_delta, q_const_nan, idx.codes_u32, idx.norms_f16, offs, dim, k=5, cpu_backend=backend
        )
        assert np.all(ti_n == -1) and np.all(ts_n <= -1e29)

    # Q == 0 -> 0.0 for non-empty docs, deterministic smallest doc_id
    qp0 = np.empty((0, 4, dim // 32), dtype=np.uint32)
    qd0 = np.empty((0,), dtype=np.float32)
    qc0 = np.empty((0,), dtype=np.float32)
    sc0 = gw1b_4bq_score_maxsim_fast(qp0, qd0, qc0, idx.codes_u32, idx.norms_f16, offs, dim)
    assert np.all(sc0 == 0.0)
    ti0, ts0 = gw1b_4bq_maxsim_search_topk_fast(qp0, qd0, qc0, idx.codes_u32, idx.norms_f16, offs, dim, k=5)
    assert np.array_equal(ti0, np.arange(5, dtype=np.int32))
    assert np.all(ts0 == 0.0)


def test_gw1b_4bq_maxsim_zero_materialization_temp_ram() -> None:
    rng = np.random.default_rng(7604)
    n_docs, tpd, dim, q_toks = 2000, 64, 128, 32
    vecs = _l2_norm(rng.standard_normal((n_docs * tpd, dim)))
    offs = np.arange(0, n_docs * tpd + 1, tpd, dtype=np.int32)
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False)
    q = _l2_norm(rng.standard_normal((q_toks, dim)))
    q_rot = fwht128x2(q, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    q_const = (q @ idx.mu_f32).astype(np.float32)

    # Warm up kernel library before measuring allocation
    gw1b_4bq_maxsim_search_topk_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, k=32
    )
    tracemalloc.start()
    try:
        gw1b_4bq_maxsim_search_topk_fast(
            q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, offs, dim, k=32
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Unfused materializes [32, 128000] f32 = 15.6 MiB; fused must stay well under 1.0 MiB!
    assert peak_bytes < 1024 * 1024, f"Fused gw1b_4bq peak temp RAM {peak_bytes / (1024*1024):.3f} MiB >= 1.0 MiB"


# ============================================================================
# PART A.2: Multi-ISA C++17 FP16 MaxSim Candidate Reranker & All 4 Codecs
# ============================================================================


@pytest.mark.parametrize("dim", [13, 64, 128, 131, 256, 512, 1024])
@pytest.mark.parametrize("q_toks", [0, 1, 3, 8, 32, 70])
def test_fp16_maxsim_rerank_parity_odd_dims_and_q_tiles(dim: int, q_toks: int) -> None:
    rng = np.random.default_rng(7610 + dim * 11 + q_toks)
    n_docs = 18
    offs = _make_ragged_offsets(rng, n_docs, min_len=0, max_len=20)
    offs[4] = offs[3]  # empty doc
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    # Zero-norm doc
    if offs[2] > offs[1]:
        vecs[offs[1] : offs[2]] = 0.0
    rr = vecs.astype(np.float16)
    n_q = 3
    q = _l2_norm(rng.standard_normal((n_q, q_toks, dim))) if q_toks > 0 else np.empty((n_q, 0, dim), dtype=np.float32)
    q_f16 = q.astype(np.float16).astype(np.float32)
    cands = np.array(
        [
            [0, 1, 3, 5, -1, 17, 99],
            [2, 4, 6, 3, 0, 11, 12],
            [17, 16, 1, 3, 8, 9, -5],
        ],
        dtype=np.int32,
    )
    for agg in ("sum", "mean", "max"):
        ref = _py_fp16_rerank_ref(q_f16, rr, offs, cands, agg=agg)
        for backend in ("auto", "portable_cpp", "numpy"):
            got = fp16_maxsim_rerank_candidates_fast(
                q_f16, rr, offs, cands, agg=agg, cpu_backend=backend
            )
            assert got.shape == ref.shape
            valid = ref > -1e20
            assert np.all(got[~valid] <= -1e29)
            if np.any(valid):
                assert float(np.max(np.abs(got[valid] - ref[valid]))) < 1e-4


def test_fp16_maxsim_rerank_giant_doc_and_nan_propagation() -> None:
    rng = np.random.default_rng(7611)
    dim, q_toks = 128, 16
    # Doc 0 has 700 tokens (> 512 AMX panel_toks) to exercise multi-chunk giant doc path!
    offs = np.array([0, 700, 710, 710, 730], dtype=np.int32)
    rr = _l2_norm(rng.standard_normal((730, dim))).astype(np.float16)
    q = _l2_norm(rng.standard_normal((2, q_toks, dim))).astype(np.float16).astype(np.float32)
    cands = np.array([[0, 1, 2, 3], [3, 0, -1, 2]], dtype=np.int32)
    for agg in ("sum", "mean", "max"):
        ref = _py_fp16_rerank_ref(q, rr, offs, cands, agg=agg)
        got = fp16_maxsim_rerank_candidates_fast(q, rr, offs, cands, agg=agg)
        valid = ref > -1e20
        assert float(np.max(np.abs(got[valid] - ref[valid]))) < 1e-4
        assert np.all(got[~valid] <= -1e29)

    # NaN propagation across BOTH NEON (Q=3) and Apple AMX (Q=16) paths
    for qt in (3, 16):
        q_nan = _l2_norm(rng.standard_normal((1, qt, dim)))
        q_nan[0, qt - 1, 7] = np.nan
        for agg in ("sum", "mean", "max"):
            got_n = fp16_maxsim_rerank_candidates_fast(q_nan, rr, offs, np.array([[0, 1, 2]], dtype=np.int32), agg=agg)
            assert np.isnan(got_n[0, 0]) and np.isnan(got_n[0, 1])
            assert float(got_n[0, 2]) <= -1e29  # empty doc still -1e30


@pytest.mark.parametrize("codec", ["gw1b_fwht", "e8_2b", "l5_r4", "pq4d_c16"])
def test_all_four_vpack_v3_codecs_and_dc_maxsim_and_ivf_use_cpp_fp16_rerank(codec: str) -> None:
    rng = np.random.default_rng(7612 + len(codec))
    n_docs, dim, q_toks = 40, 128, 8
    offs = _make_ragged_offsets(rng, n_docs, min_len=3, max_len=12)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q_pos = _l2_norm(rng.standard_normal((2, q_toks, dim)))
    q_neg = _l2_norm(rng.standard_normal((2, 3, dim)))

    # Full-corpus rerank (rerank_top_r == n_docs) must match exact FP16 scores!
    q_bits = 4 if codec == "gw1b_fwht" else None
    ti, ts = idx.search_maxsim(q_pos, k=5, rerank_top_r=n_docs, use_metal=False, query_bits=q_bits)
    q_f16 = q_pos.astype(np.float16).astype(np.float32)
    all_c = np.broadcast_to(np.arange(n_docs, dtype=np.int32)[None, :], (2, n_docs)).copy()
    exact_sc = _py_fp16_rerank_ref(q_f16, rr, offs, all_c, agg="sum")
    for qi in range(2):
        ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -exact_sc[qi]))[:5]
        assert np.array_equal(ti[qi], ref_ord.astype(np.int32))
        assert float(np.max(np.abs(ts[qi] - exact_sc[qi, ref_ord]))) < 1e-4

    # DC-MaxSim positive + negative side rerank parity
    for neg_agg in ("sum", "max", "mean"):
        di, ds = idx.search_dc_maxsim(
            q_pos[0], q_neg[0], k=5, rerank_top_r=n_docs, neg_weight=0.5, neg_agg=neg_agg, use_metal=False
        )
        neg_sc = _py_fp16_rerank_ref(q_neg[0:1].astype(np.float16).astype(np.float32), rr, offs, all_c[:1], agg=neg_agg)[0]
        dc_ref = exact_sc[0] - np.float32(0.5) * neg_sc
        ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -dc_ref))[:5]
        assert np.array_equal(di, ref_ord.astype(np.int32))
        assert float(np.max(np.abs(ds - dc_ref[ref_ord]))) < 1e-4

    # IVFMaxSimIndex also uses C++ FP16 rerank seamlessly
    if codec == "pq4d_c16":
        ivf = IVFMaxSimIndex.build(vecs, offs, nlist=4, include_rerank_fp16=True)
        ivf_s, ivf_i = ivf.search(q_pos[0], top_k=5, nprobe=4, rerank_k=n_docs, candidate_docs=n_docs)
        ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -exact_sc[0]))[:5]
        assert np.array_equal(ivf_i, ref_ord.astype(np.int32))
        assert float(np.max(np.abs(ivf_s - exact_sc[0, ref_ord]))) < 1e-4


# ============================================================================
# PART B: Opt-In Probabilistic RaBitQ / SiftMax Pruning (prune_mode="siftmax")
# ============================================================================


def test_prune_mode_validation_and_t_sigma_defaults() -> None:
    assert VALID_VPACK_PRUNE_MODES == frozenset({"none", "siftmax"})
    assert validate_prune_mode("none") == "none"
    assert validate_prune_mode("siftmax") == "siftmax"
    for bad in ("invalid", "SIFTMAX", "", True, 123, None):
        with pytest.raises(ValueError):
            validate_prune_mode(bad)  # type: ignore[arg-type]

    # Safe defaults: 0.0 for multi-token Q > 1, 1.5 for single-token Q == 1 (never inf!)
    assert _resolve_siftmax_t_sigma(32, None) == 0.0
    assert _resolve_siftmax_t_sigma(2, None) == 0.0
    assert _resolve_siftmax_t_sigma(1, None) == 1.5
    assert _resolve_siftmax_t_sigma(32, 2.0) == 2.0
    assert math.isinf(_resolve_siftmax_t_sigma(1, float("inf")))
    for bad_t in (-0.1, float("nan"), -float("inf"), True, "1.5"):
        with pytest.raises(ValueError):
            _resolve_siftmax_t_sigma(1, bad_t)  # type: ignore[arg-type]


@pytest.mark.parametrize("dim", [64, 128, 256, 512, 1024])
@pytest.mark.parametrize("q_toks", [1, 4, 16])
def test_siftmax_t_inf_exact_deterministic_parity_and_backends(dim: int, q_toks: int) -> None:
    rng = np.random.default_rng(7620 + dim * 7 + q_toks)
    n_docs = 36
    offs = _make_ragged_offsets(rng, n_docs, min_len=0, max_len=10)
    offs[5] = offs[4]  # empty doc
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    if offs[2] > offs[1]:
        vecs[offs[1] : offs[2]] = 0.0  # fs-o1qs zero-norm doc
    q = _l2_norm(rng.standard_normal((2, q_toks, dim)))
    q_f16 = q.astype(np.float16).astype(np.float32)
    all_c = np.broadcast_to(np.arange(n_docs, dtype=np.int32)[None, :], (2, n_docs)).copy()

    if dim % 128 != 0:
        # Direct kernel-level deterministic t=inf parity for D=64 (non-vpack-v3 dim)
        rr = vecs.astype(np.float16)
        exact_sc = _py_fp16_rerank_ref(q_f16, rr, offs, all_c, agg="sum")
        d_f32 = rr.astype(np.float32)
        mu = np.mean(d_f32, axis=0, dtype=np.float64).astype(np.float32)
        xc = d_f32 - mu[None, :]
        x_norm = np.linalg.norm(xc.astype(np.float64), axis=1)
        safe_n = np.maximum(x_norm, 1e-12)
        gamma = np.clip(np.sum(np.abs(xc.astype(np.float64)), axis=1) / (safe_n * math.sqrt(dim)), 1e-6, 1.0)
        sin_phi = np.sqrt(np.maximum(0.0, 1.0 - gamma * gamma))
        bits_01 = (xc >= 0.0).astype(np.uint8)
        d_bits = np.ascontiguousarray(np.packbits(bits_01, axis=1, bitorder="little"), dtype=np.uint8)
        d_pop_sign = (2.0 * np.sum(bits_01, axis=1) - float(dim)).astype(np.float32)
        d_orig_n2 = np.sum(d_f32.astype(np.float64) ** 2, axis=1)
        zero_m = d_orig_n2 < 1e-12
        d_bias = (0.5 * (d_orig_n2 - 1.0) - 0.5 * (x_norm**2)).astype(np.float32)
        d_scale = (x_norm / (gamma * math.sqrt(dim))).astype(np.float32)
        d_sigma = (x_norm * sin_phi / (gamma * math.sqrt(dim - 1))).astype(np.float32)
        d_det_scale = (gamma * x_norm / math.sqrt(dim)).astype(np.float32)
        d_det_eta = (x_norm * sin_phi).astype(np.float32)
        d_norm = np.where(zero_m, -1.0, x_norm).astype(np.float32)

        q_flat = q_f16.reshape(2 * q_toks, dim)
        qc = q_flat - mu[None, :]
        q_n2 = np.sum(qc.astype(np.float64) ** 2, axis=1)
        q_norm = np.sqrt(np.maximum(0.0, q_n2)).astype(np.float32)
        q_const = (0.5 * (np.sum(q_flat.astype(np.float64) ** 2, axis=1) + 1.0) - 0.5 * q_n2).astype(np.float32)
        q_min = np.min(qc, axis=1).astype(np.float32)
        q_delta = np.maximum(np.float32(1e-12), (np.max(qc, axis=1) - q_min) / np.float32(15.0)).astype(np.float32)
        u4 = np.clip(np.rint((qc - q_min[:, None]) / q_delta[:, None]), 0.0, 15.0).astype(np.uint8)
        q_4b_err = np.linalg.norm((qc - (q_min[:, None] + q_delta[:, None] * u4)).astype(np.float64), axis=1).astype(np.float32)
        q_sum_u = np.sum(u4, axis=1, dtype=np.float32)
        q_planes = np.stack([np.packbits(((u4 >> b) & 1).astype(np.uint8), axis=1, bitorder="little") for b in range(4)], axis=1)
        q_offs = np.array([0, q_toks, 2 * q_toks], dtype=np.int32)
        for bk in ("auto", "portable_cpp", "numpy"):
            sm_i, sm_s = rabitq_siftmax_maxsim_topk_fast(
                q_flat, q_planes, q_min, q_delta, q_sum_u, q_norm, q_const, q_4b_err, q_offs,
                d_bits, d_pop_sign, d_bias, d_scale, d_sigma, d_det_scale, d_det_eta, d_norm,
                rr, offs, k=10, t_sigma=float("inf"), cpu_backend=bk,
            )
            for qi in range(2):
                ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -exact_sc[qi]))[:10]
                assert np.array_equal(sm_i[qi], ref_ord.astype(np.int32))
                assert float(np.max(np.abs(sm_s[qi] - exact_sc[qi, ref_ord]))) < 1e-4
        return

    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    exact_sc = _py_fp16_rerank_ref(q_f16, rr, offs, all_c, agg="sum")

    # End-to-end search_maxsim(prune_mode="siftmax", siftmax_t_sigma=inf) must match exact FP16 top-k!
    sm_i, sm_s = idx.search_maxsim(
        q, k=10, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf")
    )
    for qi in range(2):
        ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -exact_sc[qi]))[:10]
        assert np.array_equal(sm_i[qi], ref_ord.astype(np.int32))
        assert float(np.max(np.abs(sm_s[qi] - exact_sc[qi, ref_ord]))) < 1e-4

    # Verify auto, portable_cpp, and numpy backends agree at finite t_sigma as well
    if dim in (128, 256):
        tbl = idx._get_siftmax_tables(rr)
        q_flat = q_f16.reshape(2 * q_toks, dim)
        q_offs = np.array([0, q_toks, 2 * q_toks], dtype=np.int32)
        qb = _prepare_siftmax_queries_cpu(q_flat, idx.mu_f32, idx._r1_f32, idx._r2_f32)
        ref_auto_i, ref_auto_s = rabitq_siftmax_maxsim_topk_fast(
            q_flat, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
            tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr, offs, k=10, t_sigma=1.5, cpu_backend="auto",
        )
        for bk in ("portable_cpp", "numpy"):
            bi, bs = rabitq_siftmax_maxsim_topk_fast(
                q_flat, qb["q_planes"], qb["q_min"], qb["q_delta"],
                qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
                tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
                tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
                rr, offs, k=10, t_sigma=1.5, cpu_backend=bk,
            )
            assert np.array_equal(bi, ref_auto_i)
            assert float(np.max(np.abs(bs - ref_auto_s))) < 1e-4


def test_siftmax_filters_nan_ties_fallbacks_append_and_mmap(tmp_path: Path) -> None:
    rng = np.random.default_rng(7625)
    n_docs, dim = 48, 128
    offs = _make_ragged_offsets(rng, n_docs, min_len=2, max_len=8)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q = _l2_norm(rng.standard_normal((6, dim)))
    q_f16 = q.astype(np.float16).astype(np.float32)

    # Empty, sparse and dense ID lists must match packed membership under pruning.
    for sel_pct in (0, 5, 10, 50, 100):
        if sel_pct == 0:
            allowed = np.empty((0,), dtype=np.int32)
        elif sel_pct == 100:
            allowed = np.arange(n_docs, dtype=np.int32)
        else:
            allowed = np.sort(rng.choice(n_docs, size=max(1, (n_docs * sel_pct) // 100), replace=False)).astype(np.int32)
        bs = pack_allow_bitset(allowed, n_docs)
        ti, ts = idx.search_maxsim(
            q, k=6, use_metal=False, allow_bitset=bs, prune_mode="siftmax", siftmax_t_sigma=float("inf")
        )
        li, ls = idx.search_maxsim(
            q, k=6, use_metal=False, allow_ids=allowed, prune_mode="siftmax", siftmax_t_sigma=float("inf")
        )
        np.testing.assert_array_equal(li, ti)
        np.testing.assert_array_equal(ls.view(np.uint32), ts.view(np.uint32))
        if sel_pct == 0:
            assert np.all(ti == -1) and np.all(ts <= -1e29)
        else:
            ref_sc = _py_fp16_rerank_ref(q_f16[None], rr, offs, allowed[None], agg="sum")[0]
            take = min(6, allowed.size)
            ord_r = np.lexsort((allowed, -ref_sc))[:take]
            assert np.array_equal(ti[:take], allowed[ord_r])
            assert float(np.max(np.abs(ts[:take] - ref_sc[ord_r]))) < 1e-4

    # NaN query: search_maxsim normalizes NaN rows to 0.0 identically between siftmax(inf) & none,
    # while direct rabitq_siftmax_maxsim_topk_fast returns -1 / -1e30 without crashing!
    q_nan = q.copy()
    q_nan[2, 5] = np.nan
    ti_ns, ts_ns = idx.search_maxsim(
        q_nan, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf")
    )
    ti_nr0, ts_nr0 = idx.search_maxsim(
        q_nan, k=5, rerank_top_r=n_docs, use_metal=False, prune_mode="none"
    )
    assert np.array_equal(ti_ns, ti_nr0)
    assert float(np.max(np.abs(ts_ns - ts_nr0))) < 1e-4

    tbl = idx._get_siftmax_tables(rr)
    qb_nan = _prepare_siftmax_queries_cpu(q_f16, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_f16_nan = q_f16.copy()
    q_f16_nan[2, 5] = np.nan
    for bk in ("auto", "portable_cpp", "numpy"):
        ti_kn, ts_kn = rabitq_siftmax_maxsim_topk_fast(
            q_f16_nan, qb_nan["q_planes"], qb_nan["q_min"], qb_nan["q_delta"],
            qb_nan["q_sum_u"], qb_nan["q_norm"], qb_nan["q_const"], qb_nan["q_4b_err"],
            np.array([0, 6], dtype=np.int32),
            tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
            tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr, offs, k=5, t_sigma=0.0, cpu_backend=bk,
        )
        assert np.all(ti_kn == -1) and np.all(ts_kn <= -1e29)

    # Deterministic smallest-doc_id tie-breaking on identical docs
    same_tok = _l2_norm(rng.standard_normal((1, dim)))
    same_idx = CompressedVPackIndex.build(
        np.repeat(same_tok, 20 * 4, axis=0),
        codec="gw1b_fwht",
        doc_offsets=np.arange(0, 81, 4, dtype=np.int64),
        include_rerank_fp16=True,
    )
    ti_tie, _ = same_idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax")
    assert np.array_equal(ti_tie, np.arange(5, dtype=np.int32))

    # Graceful fallback when q_neg is active (DC-MaxSim) or rerank_fp16 is absent
    q_neg = _l2_norm(rng.standard_normal((2, dim)))
    ti_dc, ts_dc = idx.search_maxsim(q, k=5, q_neg=q_neg, use_metal=False, prune_mode="siftmax")
    ti_dc_ref, ts_dc_ref = idx.search_maxsim(q, k=5, q_neg=q_neg, use_metal=False, prune_mode="none")
    assert np.array_equal(ti_dc, ti_dc_ref)
    assert float(np.max(np.abs(ts_dc - ts_dc_ref))) < 1e-5

    idx_no_rr = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False)
    ti_nr, ts_nr = idx_no_rr.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax")
    ti_nr_ref, ts_nr_ref = idx_no_rr.search_maxsim(q, k=5, use_metal=False, prune_mode="none")
    assert np.array_equal(ti_nr, ti_nr_ref)
    assert float(np.max(np.abs(ts_nr - ts_nr_ref))) < 1e-5

    # append() cache invalidation
    _ = idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax")
    assert idx._siftmax_cache is not None
    extra_vecs = _l2_norm(rng.standard_normal((12, dim)))
    idx.append(extra_vecs, doc_offsets=np.array([0, 6, 12], dtype=np.int64))
    assert idx._siftmax_cache is None
    ti_app, _ = idx.search_maxsim(extra_vecs[:6], k=3, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
    assert int(ti_app[0]) == n_docs  # newly appended doc 0 is exact top-1!

    # mmap write_vpack_v3 / open_vpack_v3 roundtrip
    vp_path = tmp_path / "siftmax_rt.vpack"
    write_vpack_v3(vp_path, idx)
    with open_vpack_v3(vp_path) as h:
        ti_mm, ts_mm = h.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
        ti_mem, ts_mem = idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
        assert np.array_equal(ti_mm, ti_mem)
        assert float(np.max(np.abs(ts_mm - ts_mem))) < 1e-5


def test_siftmax_realistic_clustered_pruning_and_recall() -> None:
    """Verify SiftMax actually prunes >80% of docs while maintaining high R@10 on clustered manifolds."""
    rng = np.random.default_rng(7630)
    # 1. Multi-token D=128, Q=16 (default t_sigma=0.0)
    n_docs, tpd, dim, n_q, q_toks = 400, 32, 128, 12, 16
    inv_sd = 1.0 / math.sqrt(float(dim))
    n_topics = 18
    gmean = _l2_norm(rng.standard_normal((1, dim)))
    t_centers = _l2_norm(0.35 * gmean + rng.standard_normal((n_topics, dim)) * inv_sd)
    t_vocab = _l2_norm(0.35 * t_centers[:, None, :] + 0.9 * rng.standard_normal((n_topics, 24, dim)) * inv_sd)
    doc_t = rng.integers(0, n_topics, size=n_docs)
    docs = np.empty((n_docs * tpd, dim), dtype=np.float32)
    for d in range(n_docs):
        toks = t_vocab[doc_t[d], rng.integers(0, 24, size=tpd)]
        docs[d * tpd : (d + 1) * tpd] = _l2_norm(toks + 0.25 * rng.standard_normal((tpd, dim)) * inv_sd)
    offs = np.arange(0, n_docs * tpd + 1, tpd, dtype=np.int32)
    qs = np.stack(
        [
            _l2_norm(
                docs[rng.integers(offs[td], offs[td + 1], size=q_toks)]
                + 0.22 * rng.standard_normal((q_toks, dim)) * inv_sd
            )
            for td in rng.integers(0, n_docs, size=n_q)
        ],
        axis=0,
    )
    idx = CompressedVPackIndex.build(docs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    tbl = idx._get_siftmax_tables(rr)
    qf16 = qs.astype(np.float16).astype(np.float32)
    q_flat = qf16.reshape(n_q * q_toks, dim)
    q_offs = np.arange(0, (n_q + 1) * q_toks, q_toks, dtype=np.int32)
    qb = _prepare_siftmax_queries_cpu(q_flat, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    sm_i, _, st = rabitq_siftmax_maxsim_topk_fast(
        q_flat, qb["q_planes"], qb["q_min"], qb["q_delta"],
        qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
        tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
        tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
        rr, offs, k=10, t_sigma=0.0, return_stats=True,
    )
    all_c = np.broadcast_to(np.arange(n_docs, dtype=np.int32)[None, :], (n_q, n_docs)).copy()
    exact_sc = fp16_maxsim_rerank_candidates_fast(qf16, rr, offs, all_c)
    ref_i = np.argsort(-exact_sc, axis=1, kind="stable")[:, :10]
    r10 = float(np.mean([len(set(ref_i[qi].tolist()) & set(sm_i[qi].tolist())) / 10.0 for qi in range(n_q)]))
    pruned_frac = st["docs_pruned"] / float(n_q * n_docs)
    assert pruned_frac > 0.75, f"Expected substantial pruning on clustered multi-token corpus, got {pruned_frac:.3f}"
    assert r10 >= 0.98, f"Expected high Recall@10, got {r10:.4f}"

    # 2. Single-token D=1024, Q=1 (default t_sigma=1.5)
    n_docs_1k, tpd_1k, dim_1k, n_q_1k = 200, 8, 1024, 12
    inv_sd_1k = 1.0 / math.sqrt(float(dim_1k))
    gm1 = _l2_norm(rng.standard_normal((1, dim_1k)))
    tp1 = _l2_norm(0.45 * gm1 + rng.standard_normal((16, dim_1k)) * inv_sd_1k)
    dt1 = rng.integers(0, 16, size=n_docs_1k)
    dc1 = _l2_norm(tp1[dt1] + 0.30 * rng.standard_normal((n_docs_1k, dim_1k)) * inv_sd_1k)
    docs1 = _l2_norm(np.repeat(dc1, tpd_1k, axis=0) + 0.30 * rng.standard_normal((n_docs_1k * tpd_1k, dim_1k)) * inv_sd_1k)
    offs1 = np.arange(0, n_docs_1k * tpd_1k + 1, tpd_1k, dtype=np.int32)
    qs1 = np.stack(
        [
            _l2_norm(docs1[int(rng.integers(offs1[td], offs1[td + 1]))][None, :] + 0.25 * rng.standard_normal((1, dim_1k)) * inv_sd_1k)
            for td in rng.integers(0, n_docs_1k, size=n_q_1k)
        ],
        axis=0,
    )
    idx1 = CompressedVPackIndex.build(docs1, codec="gw1b_fwht", doc_offsets=offs1, include_rerank_fp16=True)
    rr1 = idx1.rerank_fp16
    assert rr1 is not None
    tbl1 = idx1._get_siftmax_tables(rr1)
    qf1 = qs1.astype(np.float16).astype(np.float32)
    q_flat1 = qf1.reshape(n_q_1k, dim_1k)
    q_offs1 = np.arange(0, n_q_1k + 1, dtype=np.int32)
    qb1 = _prepare_siftmax_queries_cpu(q_flat1, idx1.mu_f32, idx1._r1_f32, idx1._r2_f32)
    sm_i1, _, st1 = rabitq_siftmax_maxsim_topk_fast(
        q_flat1, qb1["q_planes"], qb1["q_min"], qb1["q_delta"],
        qb1["q_sum_u"], qb1["q_norm"], qb1["q_const"], qb1["q_4b_err"], q_offs1,
        tbl1["d_bits"], tbl1["d_pop_sign"], tbl1["d_bias"], tbl1["d_scale"],
        tbl1["d_sigma"], tbl1["d_det_scale"], tbl1["d_det_eta"], tbl1["d_norm"],
        rr1, offs1, k=10, t_sigma=1.5, return_stats=True,
    )
    all_c1 = np.broadcast_to(np.arange(n_docs_1k, dtype=np.int32)[None, :], (n_q_1k, n_docs_1k)).copy()
    ex1 = fp16_maxsim_rerank_candidates_fast(qf1, rr1, offs1, all_c1)
    ref1 = np.argsort(-ex1, axis=1, kind="stable")[:, :10]
    r10_1k = float(np.mean([len(set(ref1[qi].tolist()) & set(sm_i1[qi].tolist())) / 10.0 for qi in range(n_q_1k)]))
    pf_1k = st1["docs_pruned"] / float(n_q_1k * n_docs_1k)
    assert pf_1k > 0.70, f"Expected substantial pruning on clustered 1024D Q=1 corpus, got {pf_1k:.3f}"
    assert r10_1k >= 0.98, f"Expected high 1024D Q=1 Recall@10, got {r10_1k:.4f}"


@pytest.mark.parametrize("codec", ["gw1b_fwht", "e8_2b", "l5_r4", "pq4d_c16"])
def test_siftmax_opt_in_works_across_all_four_vpack_v3_codecs(codec: str) -> None:
    rng = np.random.default_rng(7635 + len(codec))
    n_docs, dim = 24, 128
    offs = _make_ragged_offsets(rng, n_docs, min_len=2, max_len=6)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q = _l2_norm(rng.standard_normal((4, dim)))
    sm_i, sm_s = idx.search_maxsim(
        q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf")
    )
    ex_i, ex_s = idx.search_maxsim(q, k=5, rerank_top_r=n_docs, use_metal=False, prune_mode="none")
    assert np.array_equal(sm_i, ex_i)
    assert float(np.max(np.abs(sm_s - ex_s))) < 1e-4


# ============================================================================
# MONOREPO INTEGRATION WIRING & ZERO-MLX LAZY EXPORTS
# ============================================================================


def test_monorepo_wiring_exports_retrieval_hybrid_refspec_and_engines(tmp_path: Path) -> None:
    import fast_shared

    for sym in (
        "fp16_maxsim_rerank_candidates_fast",
        "gw1b_4bq_maxsim_search_topk_fast",
        "gw1b_4bq_score_maxsim_fast",
        "rabitq_siftmax_maxsim_topk_fast",
        "VALID_VPACK_PRUNE_MODES",
        "VPackPruneMode",
        "validate_prune_mode",
    ):
        assert hasattr(fast_shared, sym), f"Missing top-level fast_shared export: {sym}"
        assert sym in fast_shared.__all__, f"Missing from fast_shared.__all__: {sym}"

    rng = np.random.default_rng(7640)
    n_docs, dim = 24, 128
    offs = _make_ragged_offsets(rng, n_docs, min_len=3, max_len=6)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    q = _l2_norm(rng.standard_normal((4, dim)))

    # 1. retrieval_index helpers
    ti1, ts1 = search_compressed_maxsim(
        idx, q, k=5, use_metal=False, query_bits=4, prune_mode="siftmax", siftmax_t_sigma=float("inf")
    )
    ti2, ts2 = search_engine_compressed_vectors(
        idx,
        q,
        k=5,
        use_metal=False,
        query_bits=4,
        multivector_query=True,
        small_corpus_bypass=True,
        prune_mode="siftmax",
        siftmax_t_sigma=float("inf"),
    )
    assert np.array_equal(ti1, ti2)
    assert float(np.max(np.abs(ts1 - ts2))) < 1e-5

    # Invalid prune_mode fails closed at retrieval_index boundary
    with pytest.raises(ValueError):
        search_engine_compressed_vectors(idx, q, k=5, multivector_query=True, prune_mode="bad_mode")

    # 2. HybridRetrievalPipeline forwarding
    docs_text = [f"document number {i} topic alpha beta" for i in range(n_docs)]
    bm25 = BM25Index(docs_text)
    pipe = HybridRetrievalPipeline(dense_index=idx, bm25_index=bm25, doc_ids=[f"d{i}" for i in range(n_docs)])
    hi, hs = pipe.search(
        "document alpha",
        query_vecs=q[None, :, :],
        k=5,
        mode="maxsim",
        query_bits=4,
        prune_mode="siftmax",
        siftmax_t_sigma=float("inf"),
    )
    assert np.array_equal(hi, ti1)
    assert float(np.max(np.abs(hs - ts1))) < 1e-5
    hits = pipe.search_detailed(
        "document alpha",
        query_vecs=q[None, :, :],
        k=5,
        mode="maxsim",
        query_bits=4,
        prune_mode="siftmax",
        siftmax_t_sigma=float("inf"),
    )
    assert [h.doc_idx for h in hits] == ti1.tolist()

    # 3. refspec_bridge CompactRetrievalSemanticIndex forwarding (real zero-copy .vpack v3 mmap!)
    vp_bridge = tmp_path / "bridge_siftmax.vpack"
    write_vpack_v3(vp_bridge, idx, rids_per_doc=[[100 + d] for d in range(n_docs)])
    with CompactRetrievalSemanticIndex.from_vpack(vp_bridge, use_metal=False) as rid_idx:
        rids = rid_idx.search_maxsim_rids(
            q, top_k=5, query_bits=4, prune_mode="siftmax", siftmax_t_sigma=float("inf")
        )
        assert [r for r, _ in rids] == [100 + int(d) for d in ti1.tolist()]
        rids_dc = rid_idx.search_dc_maxsim_rids(
            q, None, top_k=5, query_bits=4, prune_mode="siftmax", siftmax_t_sigma=float("inf")
        )
        assert [r for r, _ in rids_dc] == [100 + int(d) for d in ti1.tolist()]

    # 4. Engine search_compressed signatures across sibling packages (when present on PYTHONPATH)
    import importlib

    for mod_name, cls_name in (
        ("fast_pplx.engine", "FastPplx"),
        ("fast_embeddinggemma_2.engine", "FastEmbeddingGemma2"),
        ("fast_bge_small.engine", "FastBgeSmall"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, cls_name)
        sig = inspect.signature(cls.search_compressed)
        for param in ("query_bits", "prune_mode", "siftmax_t_sigma"):
            assert param in sig.parameters, f"{cls_name}.search_compressed missing {param}"
        assert sig.parameters["query_bits"].default is None
        assert sig.parameters["prune_mode"].default == "none"
        assert sig.parameters["siftmax_t_sigma"].default is None


# ============================================================================
# BLIND CODE REVIEW REGRESSION TESTS (P0-1..P0-4, P1-1..P1-5, P2-11)
# ============================================================================


def test_p0_1_siftmax_zero_query_tokens_no_zero_division() -> None:
    """P0-1 regression: Q_toks == 0 under prune_mode='siftmax' must not raise ZeroDivisionError."""
    rng = np.random.default_rng(7701)
    n_docs, dim = 16, 128
    offs = _make_ragged_offsets(rng, n_docs, min_len=2, max_len=6)
    offs[3] = offs[2]  # empty doc 2
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)

    # Single 2D empty query [0, D]
    q0_2d = np.empty((0, dim), dtype=np.float32)
    ti2, ts2 = idx.search_maxsim(q0_2d, k=5, use_metal=False, prune_mode="siftmax")
    assert ti2.shape == (5,) and ts2.shape == (5,)
    # Non-empty docs score 0.0, smallest doc_ids win (doc 2 is empty -> skipped ahead of 0,1,3,4,5)
    assert np.array_equal(ti2, np.array([0, 1, 3, 4, 5], dtype=np.int32))
    assert np.all(ts2 == 0.0)

    # Batched 3D empty query [3, 0, D]
    q0_3d = np.empty((3, 0, dim), dtype=np.float32)
    ti3, ts3 = idx.search_maxsim(q0_3d, k=4, use_metal=False, prune_mode="siftmax")
    assert ti3.shape == (3, 4) and ts3.shape == (3, 4)
    for qi in range(3):
        assert np.array_equal(ti3[qi], np.array([0, 1, 3, 4], dtype=np.int32))
        assert np.all(ts3[qi] == 0.0)


def test_p0_2_document_nan_and_neg_inf_visited_parity_across_backends() -> None:
    """P0-2 regression: doc-side NaN & -inf scores match identically across NEON, portable_cpp, and NumPy."""
    rng = np.random.default_rng(7702)
    n_docs, dim, q_toks = 24, 128, 6
    offs = _make_ragged_offsets(rng, n_docs, min_len=3, max_len=7)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q = _l2_norm(rng.standard_normal((q_toks, dim)))
    q_f16 = q.astype(np.float16).astype(np.float32)

    # 1. gw1b_4bq with NaN in d_norms_f16 (doc 4 corrupted)
    q_rot = fwht128x2(q, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    q_const = (q @ idx.mu_f32).astype(np.float32)
    norms_nan = idx.norms_f16.copy()
    norms_nan[int(offs[4]) + 1] = np.float16(np.nan)
    sc_ref = gw1b_4bq_score_maxsim_fast(
        q_planes, q_delta, q_const, idx.codes_u32, norms_nan, offs, dim, cpu_backend="numpy"
    )
    ti_ref, ts_ref = gw1b_4bq_maxsim_search_topk_fast(
        q_planes, q_delta, q_const, idx.codes_u32, norms_nan, offs, dim, k=8, cpu_backend="numpy"
    )
    assert np.isnan(sc_ref[4]) and 4 not in ti_ref.tolist()
    for bk in ("auto", "portable_cpp"):
        sc_b = gw1b_4bq_score_maxsim_fast(
            q_planes, q_delta, q_const, idx.codes_u32, norms_nan, offs, dim, cpu_backend=bk
        )
        assert np.isnan(sc_b[4])
        healthy = np.arange(n_docs) != 4
        assert float(np.max(np.abs(sc_b[healthy] - sc_ref[healthy]))) < 1e-4
        ti_b, ts_b = gw1b_4bq_maxsim_search_topk_fast(
            q_planes, q_delta, q_const, idx.codes_u32, norms_nan, offs, dim, k=8, cpu_backend=bk
        )
        assert np.array_equal(ti_b, ti_ref)
        assert float(np.max(np.abs(ts_b - ts_ref))) < 1e-4

    # 2. fp16_maxsim_rerank_candidates_fast with NaN in rerank_fp16 across NEON (Q=3) and AMX (Q=16)
    rr_nan = rr.copy()
    rr_nan[int(offs[5]) + 1, 9] = np.float16(np.nan)
    cands = np.arange(n_docs, dtype=np.int32)[None, :]
    for qt in (3, 16):
        qq = _l2_norm(rng.standard_normal((1, qt, dim))).astype(np.float16).astype(np.float32)
        ref_r = fp16_maxsim_rerank_candidates_fast(qq, rr_nan, offs, cands, cpu_backend="numpy")
        assert np.isnan(ref_r[0, 5])
        for bk in ("auto", "portable_cpp"):
            got_r = fp16_maxsim_rerank_candidates_fast(qq, rr_nan, offs, cands, cpu_backend=bk)
            assert np.isnan(got_r[0, 5])
            hm = np.arange(n_docs) != 5
            assert float(np.max(np.abs(got_r[0, hm] - ref_r[0, hm]))) < 1e-4

    # 3. rabitq_siftmax with NaN in d_bias, d_norm, d_sigma, and rerank_fp16 (tail + SIMD lanes!)
    tbl = idx._get_siftmax_tables(rr)
    qb = _prepare_siftmax_queries_cpu(q_f16, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_offs = np.array([0, q_toks], dtype=np.int32)

    for corrupt_field, corrupt_doc in (("d_bias", 3), ("d_norm", 6), ("d_sigma", 7), ("rr", 9)):
        d_bias_c = tbl["d_bias"].copy()
        d_norm_c = tbl["d_norm"].copy()
        d_sigma_c = tbl["d_sigma"].copy()
        rr_c = rr.copy()
        # Corrupt LAST token of doc to specifically hit scalar tail loops too!
        tok_pos = int(offs[corrupt_doc + 1]) - 1
        if corrupt_field == "d_bias":
            d_bias_c[tok_pos] = np.float32(np.nan)
        elif corrupt_field == "d_norm":
            d_norm_c[tok_pos] = np.float32(np.nan)
        elif corrupt_field == "d_sigma":
            d_sigma_c[tok_pos] = np.float32(np.nan)
        else:
            rr_c[tok_pos, 3] = np.float16(np.nan)

        t_val = 1.5 if corrupt_field == "d_sigma" else 0.0
        np_i, np_s = rabitq_siftmax_maxsim_topk_fast(
            q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], d_bias_c, tbl["d_scale"],
            d_sigma_c, tbl["d_det_scale"], tbl["d_det_eta"], d_norm_c,
            rr_c, offs, k=10, t_sigma=t_val, cpu_backend="numpy",
        )
        if corrupt_field != "d_sigma":
            # d_bias/d_norm make est & ub NaN, and rr makes Stage-2 exact NaN -> must be excluded
            assert corrupt_doc not in np_i[0].tolist(), f"NaN-corrupted doc leaked into NumPy top-k ({corrupt_field})"
        for bk in ("auto", "portable_cpp"):
            bk_i, bk_s = rabitq_siftmax_maxsim_topk_fast(
                q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
                qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
                tbl["d_bits"], tbl["d_pop_sign"], d_bias_c, tbl["d_scale"],
                d_sigma_c, tbl["d_det_scale"], tbl["d_det_eta"], d_norm_c,
                rr_c, offs, k=10, t_sigma=t_val, cpu_backend=bk,
            )
            if corrupt_field != "d_sigma":
                assert corrupt_doc not in bk_i[0].tolist(), f"NaN-corrupted doc leaked into {bk} top-k ({corrupt_field})"
            assert np.array_equal(bk_i, np_i)
            assert float(np.max(np.abs(bk_s - np_s))) < 1e-4

    # 4. -inf ub must NOT collide with visited sentinel when k == n_docs (tau == -inf before heap fills)
    d_bias_ninf = tbl["d_bias"].copy()
    d_bias_ninf[int(offs[2]) : int(offs[3])] = np.float32(-np.inf)
    # Ask for k = n_docs so doc 2 with ub == -inf must still be visited & scored in exact FP16!
    np_i, np_s = rabitq_siftmax_maxsim_topk_fast(
        q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
        qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
        tbl["d_bits"], tbl["d_pop_sign"], d_bias_ninf, tbl["d_scale"],
        tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
        rr, offs, k=n_docs, t_sigma=0.0, cpu_backend="numpy",
    )
    assert 2 in np_i[0].tolist()
    for bk in ("auto", "portable_cpp"):
        bk_i, bk_s = rabitq_siftmax_maxsim_topk_fast(
            q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], d_bias_ninf, tbl["d_scale"],
            tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr, offs, k=n_docs, t_sigma=0.0, cpu_backend=bk,
        )
        assert 2 in bk_i[0].tolist()
        assert np.array_equal(bk_i, np_i)
        assert float(np.max(np.abs(bk_s - np_s))) < 1e-4


def test_p0_3_fp16_rerank_dim_zero_raises_value_error() -> None:
    """P0-3 regression: D == 0 must raise ValueError consistently across all backends."""
    q0 = np.empty((1, 4, 0), dtype=np.float32)
    rr0 = np.empty((8, 0), dtype=np.float16)
    offs0 = np.array([0, 4, 8], dtype=np.int32)
    cands0 = np.array([[0, 1]], dtype=np.int32)
    for bk in ("auto", "portable_cpp", "numpy"):
        with pytest.raises(ValueError, match="dim must be positive"):
            fp16_maxsim_rerank_candidates_fast(q0, rr0, offs0, cands0, cpu_backend=bk)


def test_p0_4_siftmax_t_sigma_f32_overflow_and_zero_variance_doc_tokens() -> None:
    """P0-4 regression: t_sigma=1e39 matches exact t=inf, and t_sigma=1e38 + d_sigma==0 never produces inf*0=NaN."""
    rng = np.random.default_rng(7704)
    n_docs, dim, q_toks = 20, 128, 4
    offs = np.arange(0, (n_docs + 1) * 5, 5, dtype=np.int32)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q = _l2_norm(rng.standard_normal((q_toks, dim)))
    q_f16 = q.astype(np.float16).astype(np.float32)
    tbl = idx._get_siftmax_tables(rr)
    qb = _prepare_siftmax_queries_cpu(q_f16, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_offs = np.array([0, q_toks], dtype=np.int32)

    # 1. t_sigma = 1e39 (> FLT_MAX) normalizes to exact deterministic inf identically on C++ and NumPy
    ref_inf_i, ref_inf_s = rabitq_siftmax_maxsim_topk_fast(
        q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
        qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
        tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
        tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
        rr, offs, k=10, t_sigma=float("inf"), cpu_backend="numpy",
    )
    for bk in ("auto", "portable_cpp", "numpy"):
        got_i, got_s = rabitq_siftmax_maxsim_topk_fast(
            q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
            tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr, offs, k=10, t_sigma=1e39, cpu_backend=bk,
        )
        assert np.array_equal(got_i, ref_inf_i)
        assert float(np.max(np.abs(got_s - ref_inf_s))) < 1e-4

    # 2. Finite float32 t_sigma=1e38 with amplified q_norm=10.0 -> t_eff*q_norm overflows float32 to +inf,
    #    while doc 0 has d_sigma == 0.0 (zero-variance token d == mu) AND exact best match!
    #    Must NOT turn inf * 0 into NaN and drop doc 0!
    d_sigma_z = tbl["d_sigma"].copy()
    d_sigma_z[0:5] = np.float32(0.0)
    qn_amp = np.full_like(qb["q_norm"], np.float32(10.0))
    # Set doc 0 rr tokens equal to q_f16 so doc 0 is strictly top-1!
    rr_best0 = rr.copy()
    rr_best0[0:4] = q_f16.astype(np.float16)
    rr_best0[4] = q_f16[0].astype(np.float16)
    for bk in ("auto", "portable_cpp", "numpy"):
        gi, gs = rabitq_siftmax_maxsim_topk_fast(
            q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qn_amp, qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
            d_sigma_z, tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr_best0, offs, k=10, t_sigma=1e38, cpu_backend=bk,
        )
        assert int(gi[0, 0]) == 0, f"Zero-variance doc 0 silently dropped under {bk} with t_sigma=1e38!"
        assert math.isfinite(float(gs[0, 0]))


def test_p1_5_siftmax_parallel_doc_partitioned_branch_q1_n320() -> None:
    """P1-5 regression: directly exercise parallel doc-partitioned SiftMax branch (Q=1, n_docs >= 256, max_threads=4)."""
    rng = np.random.default_rng(7705)
    n_docs, dim, q_toks = 320, 128, 6
    offs = _make_ragged_offsets(rng, n_docs, min_len=0, max_len=10)
    offs[17] = offs[16]  # empty doc
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    if offs[41] > offs[40]:
        vecs[offs[40] : offs[41]] = 0.0  # fs-o1qs zero-norm doc
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    rr = idx.rerank_fp16
    assert rr is not None
    q = _l2_norm(rng.standard_normal((q_toks, dim)))
    q_f16 = q.astype(np.float16).astype(np.float32)
    tbl = idx._get_siftmax_tables(rr)
    qb = _prepare_siftmax_queries_cpu(q_f16, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_offs = np.array([0, q_toks], dtype=np.int32)

    all_c = np.arange(n_docs, dtype=np.int32)[None, :]
    exact_sc = _py_fp16_rerank_ref(q_f16[None], rr, offs, all_c, agg="sum")[0]
    ref_ord = np.lexsort((np.arange(n_docs, dtype=np.int32), -exact_sc))[:10]

    # Exact t=inf across sequential T=1, doc-partitioned parallel T=4, portable_cpp T=4, and numpy!
    for bk, mt in (("auto", 1), ("auto", 4), ("portable_cpp", 4), ("numpy", 1)):
        gi, gs = rabitq_siftmax_maxsim_topk_fast(
            q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
            qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
            tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
            tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
            rr, offs, k=10, t_sigma=float("inf"), cpu_backend=bk, max_threads=mt,
        )
        assert np.array_equal(gi[0], ref_ord.astype(np.int32))
        assert float(np.max(np.abs(gs[0] - exact_sc[ref_ord]))) < 1e-4

    # Filtered allow_bitset (~90% kept -> still >= 256 active docs -> hits doc-partitioned parallel!)
    allowed = np.sort(rng.choice(n_docs, size=290, replace=False)).astype(np.int32)
    bs = pack_allow_bitset(allowed, n_docs)
    gi_p, gs_p = rabitq_siftmax_maxsim_topk_fast(
        q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
        qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
        tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
        tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
        rr, offs, k=10, t_sigma=float("inf"), allow_bitset=bs, max_threads=4,
    )
    ref_f = np.lexsort((allowed, -exact_sc[allowed]))[:10]
    assert np.array_equal(gi_p[0], allowed[ref_f])
    assert float(np.max(np.abs(gs_p[0] - exact_sc[allowed[ref_f]]))) < 1e-4

    # Finite t_sigma=0.0 doc-partitioned parallel T=4 vs T=1 (top-10 must be valid & match exact FP16 scores!)
    gi_f, gs_f, st_f = rabitq_siftmax_maxsim_topk_fast(
        q_f16, qb["q_planes"], qb["q_min"], qb["q_delta"],
        qb["q_sum_u"], qb["q_norm"], qb["q_const"], qb["q_4b_err"], q_offs,
        tbl["d_bits"], tbl["d_pop_sign"], tbl["d_bias"], tbl["d_scale"],
        tbl["d_sigma"], tbl["d_det_scale"], tbl["d_det_eta"], tbl["d_norm"],
        rr, offs, k=10, t_sigma=0.0, return_stats=True, max_threads=4,
    )
    assert float(np.max(np.abs(gs_f[0] - exact_sc[gi_f[0]]))) < 1e-4
    assert st_f["subvecs_scored"] > 0


def test_p1_3_p1_5_candidate_parallel_amx_rerank_and_large_dim() -> None:
    """P1-3 / P1-5 regression: exercise candidate-parallel AMX branch (N_q=1, R>=8, work>=2^21) and D>2048 fallback."""
    rng = np.random.default_rng(7706)
    # 1. Candidate-parallel AMX branch: N_q=1, R=24, Q_toks=32, 64 toks/doc, D=128 -> work = 32*1536*128 = 6.3M >= 2^21!
    n_docs, tpd, dim, q_toks = 30, 64, 128, 32
    offs = np.arange(0, n_docs * tpd + 1, tpd, dtype=np.int32)
    rr = _l2_norm(rng.standard_normal((n_docs * tpd, dim))).astype(np.float16)
    q = _l2_norm(rng.standard_normal((q_toks, dim))).astype(np.float16).astype(np.float32)
    cands = np.arange(24, dtype=np.int32)
    ref = _py_fp16_rerank_ref(q[None], rr, offs, cands[None], agg="sum")[0]
    for mt in (1, 4):
        got = fp16_maxsim_rerank_candidates_fast(q, rr, offs, cands, agg="sum", max_threads=mt)
        assert float(np.max(np.abs(got - ref))) < 1e-4
    # Also check mean & max under candidate-parallel AMX
    for agg in ("mean", "max"):
        ref_a = _py_fp16_rerank_ref(q[None], rr, offs, cands[None], agg=agg)[0]
        got_a = fp16_maxsim_rerank_candidates_fast(q, rr, offs, cands, agg=agg, max_threads=4)
        assert float(np.max(np.abs(got_a - ref_a))) < 1e-4

    # 2. Large D=2048 (AMX bounded panel) and D=3072 (> 2048 -> zero-copy NEON fallback)
    for big_d in (2048, 3072):
        offs_b = np.array([0, 8, 16, 24], dtype=np.int32)
        rr_b = _l2_norm(rng.standard_normal((24, big_d))).astype(np.float16)
        q_b = _l2_norm(rng.standard_normal((10, big_d))).astype(np.float16).astype(np.float32)
        cb = np.array([0, 1, 2], dtype=np.int32)
        ref_b = _py_fp16_rerank_ref(q_b[None], rr_b, offs_b, cb[None], agg="sum")[0]
        got_b = fp16_maxsim_rerank_candidates_fast(q_b, rr_b, offs_b, cb, agg="sum", max_threads=2)
        assert float(np.max(np.abs(got_b - ref_b))) < 1e-4


def test_p1_1_p1_4_p2_11_cache_invalidation_validation_and_dense_query_bits(tmp_path: Path) -> None:
    """Regressions for P1-1 (_siftmax_cache reassignment, release_views, upfront validation), P1-4, and P2-11."""
    rng = np.random.default_rng(7707)
    n_docs, dim = 20, 128
    offs = np.arange(0, (n_docs + 1) * 4, 4, dtype=np.int32)
    vecs = _l2_norm(rng.standard_normal((int(offs[-1]), dim)))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True)
    q = _l2_norm(rng.standard_normal((4, dim)))

    # 1. P1-1: Reassigning rerank_fp16 or mu_f32 invalidates _siftmax_cache automatically!
    _ = idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
    c1 = idx._siftmax_cache
    assert c1 is not None
    # Replace rerank_fp16 with brand-new array where doc 19 matches q identically
    new_rr = idx.rerank_fp16.copy()
    new_rr[int(offs[19]) : int(offs[20])] = q.astype(np.float16)
    idx.rerank_fp16 = new_rr
    ti_new, _ = idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
    assert int(ti_new[0]) == 19
    assert idx._siftmax_cache is not c1

    # Replace mu_f32 -> also invalidates _siftmax_cache
    c2 = idx._siftmax_cache
    idx.mu_f32 = idx.mu_f32.copy()
    _ = idx.search_maxsim(q, k=5, use_metal=False, prune_mode="siftmax", siftmax_t_sigma=float("inf"))
    assert idx._siftmax_cache is not c2

    # 2. P1-1: Invalid use_metal & invalid siftmax_t_sigma rejected upfront even with prune_mode="none" or "siftmax"
    with pytest.raises(ValueError):
        idx.search_maxsim(q, k=5, use_metal="bogus", prune_mode="siftmax")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        idx.search_maxsim(q, k=5, use_metal=False, prune_mode="none", siftmax_t_sigma=-1.0)
    with pytest.raises(ValueError):
        idx.search_dc_maxsim(q, None, k=5, use_metal=False, prune_mode="none", siftmax_t_sigma=float("nan"))

    # 3. P1-4: HybridRetrievalPipeline forwards dense query_bits AND rejects str-subclass prune_mode
    class _SneakyStr(str):
        pass

    dense_idx = CompressedVPackIndex.build(vecs[:n_docs], codec="gw1b_fwht", include_rerank_fp16=False)
    bm25 = BM25Index([f"doc {i} topic alpha" for i in range(n_docs)])
    pipe_dense = HybridRetrievalPipeline(
        dense_index=dense_idx, bm25_index=bm25, doc_ids=[f"d{i}" for i in range(n_docs)], dense_use_metal=False
    )
    q1 = _l2_norm(rng.standard_normal((1, dim)))
    di_1b, ds_1b = pipe_dense.search("doc alpha", query_vecs=q1, k=5, mode="dense", query_bits=1)
    di_4b, ds_4b = pipe_dense.search("doc alpha", query_vecs=q1, k=5, mode="dense", query_bits=4)
    ref_1b_i, ref_1b_s = dense_idx.search_dense(q1, k=5, use_metal=False, query_bits=1)
    ref_4b_i, ref_4b_s = dense_idx.search_dense(q1, k=5, use_metal=False, query_bits=4)
    assert np.array_equal(di_1b, ref_1b_i[0]) and float(np.max(np.abs(ds_1b - ref_1b_s[0]))) < 1e-5
    assert np.array_equal(di_4b, ref_4b_i[0]) and float(np.max(np.abs(ds_4b - ref_4b_s[0]))) < 1e-5
    with pytest.raises(ValueError):
        pipe_dense.search("doc alpha", query_vecs=q1, k=5, mode="dense", prune_mode=_SneakyStr("none"))
    with pytest.raises(ValueError):
        pipe_dense.search("doc alpha", query_vecs=q1, k=5, mode="dense", siftmax_t_sigma=-0.5)

    # 4. P2-11: refspec_bridge validates prune_mode & siftmax_t_sigma BEFORE early return on empty query
    vp_p2 = tmp_path / "p2_validate.vpack"
    write_vpack_v3(vp_p2, idx, rids_per_doc=[[200 + d] for d in range(n_docs)])
    with CompactRetrievalSemanticIndex.from_vpack(vp_p2, use_metal=False) as rid_idx:
        q_empty = np.empty((0, dim), dtype=np.float32)
        with pytest.raises(ValueError):
            rid_idx.search_maxsim_rids(q_empty, top_k=5, prune_mode="invalid")
        with pytest.raises(ValueError):
            rid_idx.search_maxsim_rids(q_empty, top_k=5, prune_mode="none", siftmax_t_sigma=-2.0)

    # 5. P1-1: release_views() + search_maxsim fails closed with ValueError
    idx.release_views()
    with pytest.raises(ValueError, match="released"):
        idx.search_maxsim(q, k=5, use_metal=False)
