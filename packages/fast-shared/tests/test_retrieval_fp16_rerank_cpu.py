"""Pure-CPU unit tests for fs-2cf3:
- CompactRetrievalIndex opt-in Stage-3 FP16 exact rerank (include_rerank_fp16 / rerank_top_f16)
- Zero-RAM / zero-regression default when include_rerank_fp16=False
- Edge cases, filtered search, multi-window aggregation, from_prequantized, and save_mmap/load_mmap
- HybridRetrievalPipeline bounded rerank_k forwarding for IVFPQ4DIndex & custom rerank_k indexes
- bench_cpu_hybrid_100k new rows (compact_binary_int8_fp16, hybrid_pipeline_binary_int8_fp16,
  hybrid_pipeline_ivfpq4d) with zero MLX imports
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import weakref

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_FAST_SHARED_SRC, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_cpu_hybrid_100k as cpu_hybrid  # type: ignore[import-not-found]
from fast_shared import (
    BM25Index,
    CompactRetrievalIndex,
    HybridRetrievalPipeline,
    IVFPQ4DIndex,
    build_contextual_subchunk_index,
    build_engine_index,
    cpu_kernels as ck,
)
import fast_shared.hybrid_retrieval as hr_mod
from fast_shared.retrieval_index import _fn_accepts_kwarg, _fn_accepts_kwarg_cached


def _make_tight_margin_corpus(
    n_docs: int = 2048,
    dim: int = 256,
    n_queries: int = 16,
    seed: int = 202612,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a tightly clustered unit-sphere corpus where top-10/11 cosine gaps fall below INT8 step."""
    rng = np.random.default_rng(seed)
    n_clusters = 8
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    # Very tight isotropic spread around each cluster center forces sub-1e-3 top-10/11 score gaps.
    doc_c = rng.integers(0, n_clusters, size=n_docs)
    docs = centers[doc_c] + np.float32(0.06) * rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-8)

    q_c = rng.integers(0, n_clusters, size=n_queries)
    queries = centers[q_c] + np.float32(0.06) * rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)
    return np.ascontiguousarray(docs, dtype=np.float32), np.ascontiguousarray(queries, dtype=np.float32)


def _recall_at_k(pred: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    p = np.asarray(pred)
    g = np.asarray(gt)
    if p.ndim == 1:
        p = p[None, :]
    if g.ndim == 1:
        g = g[None, :]
    hits = [len(set(p[i, :k].tolist()) & set(g[i, :k].tolist())) / float(k) for i in range(g.shape[0])]
    return float(np.mean(hits))


def _available_backends() -> list[str]:
    isa = ck.detect_cpu_isa(refresh=False)
    out = ["numpy", "portable_cpp"]
    if str(isa.get("machine", "")).lower() in ("arm64", "aarch64") and isa.get("arm_dotprod"):
        out.append("neon")
    return out


# ---------------------------------------------------------------------------
# 1. Default include_rerank_fp16=False zero-RAM guarantee & opt-in storage
# ---------------------------------------------------------------------------


def test_compact_index_default_include_rerank_fp16_false_zero_extra_ram_cpu() -> None:
    rng = np.random.default_rng(11)
    n_docs, dim = 256, 128
    docs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)

    for mode in ("int8", "mrl_int8", "binary_int8", "nf4_vqtbl", "binary_nf4"):
        mrl_d = 64 if mode == "mrl_int8" else None
        idx_default = CompactRetrievalIndex(docs, mode=mode, mrl_dim=mrl_d, cpu_backend="portable_cpp")
        idx_explicit_off = CompactRetrievalIndex(
            docs, mode=mode, mrl_dim=mrl_d, cpu_backend="portable_cpp", include_rerank_fp16=False
        )
        assert idx_default.rerank_fp16 is None
        assert idx_explicit_off.rerank_fp16 is None
        assert idx_default.nbytes == idx_explicit_off.nbytes

        idx_f16 = CompactRetrievalIndex(
            docs, mode=mode, mrl_dim=mrl_d, cpu_backend="portable_cpp", include_rerank_fp16=True
        )
        assert idx_f16.rerank_fp16 is not None
        assert idx_f16.rerank_fp16.dtype == np.float16
        assert idx_f16.rerank_fp16.shape == (n_docs, idx_f16.dim)
        assert idx_f16.rerank_fp16.flags.c_contiguous
        # L2-normalized rows
        norms = np.linalg.norm(idx_f16.rerank_fp16.astype(np.float32), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=5e-3)
        # Exact extra RAM equals N * eff_dim * 2 bytes
        assert idx_f16.nbytes - idx_default.nbytes == n_docs * idx_f16.dim * 2

    # Native dense modes (fp16, fp32) must NOT allocate a duplicate rerank_fp16 array
    for dense_mode in ("fp16", "fp32"):
        idx_d0 = CompactRetrievalIndex(docs, mode=dense_mode, include_rerank_fp16=False)
        idx_d1 = CompactRetrievalIndex(docs, mode=dense_mode, include_rerank_fp16=True)
        assert idx_d0.rerank_fp16 is None
        assert idx_d1.rerank_fp16 is None
        assert idx_d0.nbytes == idx_d1.nbytes


# ---------------------------------------------------------------------------
# 2. Stage-3 FP16 exact rerank recall lift & parity across backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_backends())
def test_stage3_fp16_rerank_lifts_tight_margin_recall_across_backends_cpu(backend: str) -> None:
    docs, queries = _make_tight_margin_corpus(n_docs=2048, dim=256, n_queries=16, seed=202612)
    exact_scores = queries @ docs.T
    gt_top10 = np.argsort(-exact_scores, axis=1)[:, :10]

    ref_fp16 = CompactRetrievalIndex(docs, mode="fp16", cpu_backend=backend)
    fp16_ids, fp16_sc = ref_fp16.search(queries, k=10)

    for mode in ("binary_int8", "int8"):
        idx_plain = CompactRetrievalIndex(docs, mode=mode, cpu_backend=backend, include_rerank_fp16=False)
        idx_f16 = CompactRetrievalIndex(docs, mode=mode, cpu_backend=backend, include_rerank_fp16=True)

        plain_ids, plain_sc = idx_plain.search(queries, k=10, rerank_top_r=256)
        f16_ids, f16_sc = idx_f16.search(queries, k=10, rerank_top_r=256, rerank_top_f16=64)

        rec_plain = _recall_at_k(plain_ids, gt_top10, k=10)
        rec_f16 = _recall_at_k(f16_ids, gt_top10, k=10)

        # Stage-3 FP16 rerank lifts tight-margin recall substantially and reaches >= 0.98
        assert rec_f16 >= 0.98, f"{mode}/{backend}: expected >=0.98, got {rec_f16:.4f} (plain={rec_plain:.4f})"
        assert rec_f16 >= rec_plain

        # rerank_top_f16=0 disables Stage-3 FP16 rerank and matches plain bit-identically
        off_ids, off_sc = idx_f16.search(queries, k=10, rerank_top_r=256, rerank_top_f16=0)
        assert np.array_equal(off_ids, plain_ids)
        np.testing.assert_allclose(off_sc, plain_sc, atol=1e-6)

        # When rerank_top_f16 covers the full corpus (and binary_int8 top_r covers full corpus),
        # scores and IDs match exact CompactRetrievalIndex(mode="fp16")!
        full_ids, full_sc = idx_f16.search(queries, k=10, rerank_top_r=2048, rerank_top_f16=2048)
        assert np.array_equal(full_ids, fp16_ids)
        np.testing.assert_allclose(full_sc, fp16_sc, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Safe edge cases: N==0, Q==0, k==0, k>N, rerank_top_f16<k, 1D/2D, filtered, multi-window
# ---------------------------------------------------------------------------


def test_stage3_fp16_rerank_edge_cases_cpu() -> None:
    rng = np.random.default_rng(77)
    dim = 64

    # 3a. Empty corpus N == 0
    for mode in ("binary_int8", "int8", "nf4_vqtbl"):
        empty_idx = CompactRetrievalIndex(
            np.empty((0, dim), dtype=np.float32),
            mode=mode,
            include_rerank_fp16=True,
            cpu_backend="portable_cpp",
        )
        assert empty_idx.rerank_fp16 is not None
        assert empty_idx.rerank_fp16.shape == (0, dim)
        assert empty_idx.rerank_fp16.dtype == np.float16
        q1 = rng.standard_normal((dim,)).astype(np.float32)
        q4 = rng.standard_normal((4, dim)).astype(np.float32)
        i1, s1 = empty_idx.search(q1, k=5, rerank_top_f16=64)
        assert i1.shape == (5,) and s1.shape == (5,)
        assert np.all(i1 == -1) and np.all(s1 == -1e30)
        i4, s4 = empty_idx.search(q4, k=5, rerank_top_f16=64)
        assert i4.shape == (4, 5) and s4.shape == (4, 5)
        assert np.all(i4 == -1) and np.all(s4 == -1e30)

    # 3b. Small corpus N=12: k==0 fails closed, Q==0 empty, k>N padded, rerank_top_f16<k safe
    docs = rng.standard_normal((12, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:4].copy() + np.float32(0.05) * rng.standard_normal((4, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    for mode in ("binary_int8", "int8", "mrl_int8", "nf4_vqtbl", "binary_nf4"):
        mrl_d = 32 if mode == "mrl_int8" else None
        idx = CompactRetrievalIndex(
            docs, mode=mode, mrl_dim=mrl_d, include_rerank_fp16=True, cpu_backend="portable_cpp"
        )
        # k == 0 raises ValueError cleanly
        with pytest.raises(ValueError, match="k must be positive"):
            idx.search(queries, k=0)
        # Invalid rerank_top_f16 fails closed
        with pytest.raises(ValueError, match="rerank_top_f16"):
            idx.search(queries, k=3, rerank_top_f16=-1)
        with pytest.raises(ValueError, match="rerank_top_f16"):
            idx.search(queries, k=3, rerank_top_f16=True)  # type: ignore[arg-type]

        # Q == 0
        qi0, qs0 = idx.search(np.empty((0, dim), dtype=np.float32), k=5, rerank_top_f16=64)
        assert qi0.shape == (0, 5) and qs0.shape == (0, 5)

        # k > N (k=20 > N=12)
        bi, bs = idx.search(queries, k=20, rerank_top_f16=64)
        assert bi.shape == (4, 20) and bs.shape == (4, 20)
        assert np.all(bi[:, :12] >= 0)
        assert np.all(bi[:, 12:] == -1)
        assert np.all(bs[:, 12:] == -1e30)
        # Top-1 must hit planted doc 0..3
        assert np.array_equal(bi[:, 0], np.arange(4, dtype=np.int32))
        # Scores strictly non-increasing across valid slots
        assert np.all(np.diff(bs[:, :12], axis=1) <= 1e-6)

        # Single query (D,) parity with batch (Q, D)
        si, ss = idx.search(queries[2], k=20, rerank_top_f16=64)
        assert si.shape == (20,) and ss.shape == (20,)
        assert np.array_equal(si, bi[2])
        np.testing.assert_allclose(ss, bs[2], atol=1e-6)

    # 3c. 0 < rerank_top_f16 < k (must rerank max(k, rerank_top_f16) == k, never truncate!)
    docs64 = rng.standard_normal((64, dim)).astype(np.float32)
    docs64 /= np.linalg.norm(docs64, axis=1, keepdims=True)
    idx64 = CompactRetrievalIndex(
        docs64, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp"
    )
    i_lt, s_lt = idx64.search(docs64[:3], k=15, rerank_top_r=64, rerank_top_f16=4)
    assert i_lt.shape == (3, 15) and s_lt.shape == (3, 15)
    assert np.all(i_lt >= 0)
    assert np.array_equal(i_lt[:, 0], np.arange(3, dtype=np.int32))
    # Verify scores equal exact FP16 dot products for the returned candidates
    for qi in range(3):
        expected_sc = idx64.rerank_fp16[i_lt[qi]].astype(np.float32) @ docs64[qi]
        np.testing.assert_allclose(s_lt[qi], expected_sc, atol=1e-5)

    # 3d. Filtered search (allow_ids / allow_mask, empty allow set, selective allow set)
    allow_ids = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37]
    allow_set = set(allow_ids)
    allow_mask = np.zeros((64,), dtype=np.bool_)
    allow_mask[allow_ids] = True
    fi_ids, fs_ids = idx64.search(docs64[17], k=5, allow_ids=allow_ids, rerank_top_f16=8)
    fi_mask, fs_mask = idx64.search(docs64[17], k=5, allow_mask=allow_mask, rerank_top_f16=8)
    assert int(fi_ids[0]) == 17
    assert set(fi_ids.tolist()).issubset(allow_set)
    assert np.array_equal(fi_ids, fi_mask)
    np.testing.assert_allclose(fs_ids, fs_mask, atol=1e-6)

    # Empty allow_ids returns clean -1 / -1e30 padding
    ef_i, ef_s = idx64.search(docs64[:2], k=4, allow_ids=[], rerank_top_f16=16)
    assert ef_i.shape == (2, 4) and np.all(ef_i == -1) and np.all(ef_s == -1e30)

    # Filtered search with 0 < n_allowed < k pads trailing slots with -1 / -1e30
    small_allow = [3, 19, 41]
    sf_i, sf_s = idx64.search(docs64[[19, 41]], k=6, allow_ids=small_allow, rerank_top_f16=8)
    assert sf_i.shape == (2, 6) and sf_s.shape == (2, 6)
    assert int(sf_i[0, 0]) == 19 and int(sf_i[1, 0]) == 41
    assert set(sf_i[0, :3].tolist()) == set(small_allow)
    assert set(sf_i[1, :3].tolist()) == set(small_allow)
    assert np.all(sf_i[:, 3:] == -1) and np.all(sf_s[:, 3:] == -1e30)

    # 3e. Multi-window (doc_offsets) with empty middle doc across all aggregation modes + filtered multi-window
    win_vecs = rng.standard_normal((24, dim)).astype(np.float32)
    win_vecs /= np.linalg.norm(win_vecs, axis=1, keepdims=True)
    # 5 docs: [0:6], [6:12], [12:12] (empty!), [12:18], [18:24]
    offs = np.array([0, 6, 12, 12, 18, 24], dtype=np.int32)
    q_mw = win_vecs[14:15].copy()  # planted in doc 3
    for agg_mode in ("maxsim", "hybrid", "top2_mean", "mean"):
        mw_f16 = CompactRetrievalIndex(
            win_vecs,
            doc_offsets=offs,
            mode="binary_int8",
            agg=agg_mode,  # type: ignore[arg-type]
            include_rerank_fp16=True,
            cpu_backend="portable_cpp",
        )
        mw_ref = CompactRetrievalIndex(
            win_vecs,
            doc_offsets=offs,
            mode="fp16",
            agg=agg_mode,  # type: ignore[arg-type]
            cpu_backend="portable_cpp",
        )
        got_i, got_s = mw_f16.search(q_mw, k=4, rerank_top_r=24, rerank_top_f16=10, agg=agg_mode)  # type: ignore[arg-type]
        ref_i, ref_s = mw_ref.search(q_mw, k=4, agg=agg_mode)  # type: ignore[arg-type]
        assert int(got_i[0, 0]) == 3
        assert np.array_equal(got_i, ref_i)
        np.testing.assert_allclose(got_s, ref_s, atol=1e-5)

        # Filtered multi-window search with include_rerank_fp16=True leaks zero disallowed docs & matches FP16
        mw_allow = [0, 3, 4]
        fmw_i, fmw_s = mw_f16.search(
            q_mw, k=3, allow_ids=mw_allow, rerank_top_r=24, rerank_top_f16=10, agg=agg_mode  # type: ignore[arg-type]
        )
        fmw_ref_i, fmw_ref_s = mw_ref.search(q_mw, k=3, allow_ids=mw_allow, agg=agg_mode)  # type: ignore[arg-type]
        assert int(fmw_i[0, 0]) == 3
        assert set(fmw_i[0].tolist()) == set(mw_allow)
        assert np.array_equal(fmw_i, fmw_ref_i)
        np.testing.assert_allclose(fmw_s, fmw_ref_s, atol=1e-5)

    # All-empty multi-window docs (N_windows=0, N_docs=3) emit smallest doc IDs with -1e30 matching fp16
    all_empty_offs = np.array([0, 0, 0, 0], dtype=np.int32)
    mw_all_empty_f16 = CompactRetrievalIndex(
        np.empty((0, dim), dtype=np.float32),
        doc_offsets=all_empty_offs,
        mode="int8",
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    mw_all_empty_ref = CompactRetrievalIndex(
        np.empty((0, dim), dtype=np.float32),
        doc_offsets=all_empty_offs,
        mode="fp16",
        cpu_backend="portable_cpp",
    )
    ae_i, ae_s = mw_all_empty_f16.search(q_mw, k=2, rerank_top_f16=3)
    ae_ref_i, ae_ref_s = mw_all_empty_ref.search(q_mw, k=2)
    assert np.array_equal(ae_i, ae_ref_i)
    assert np.array_equal(ae_i[0], np.array([0, 1], dtype=np.int32))
    assert np.all(ae_s == -1e30)
    assert np.array_equal(ae_s, ae_ref_s)

    # 3g. Exact deterministic smallest-doc-ID tie-breaking at rank k when take < n_c
    # All 32 docs share the exact same unit vector so every FP16 score is tied;
    # testing both single-vector (not has_sentinel & has_sentinel) and multi-window!
    base_v = np.zeros((dim,), dtype=np.float32)
    base_v[0] = 1.0
    tied_docs = np.tile(base_v, (32, 1))
    tied_idx = CompactRetrievalIndex(
        tied_docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp"
    )
    ti, ts = tied_idx.search(base_v, k=5, rerank_top_r=32, rerank_top_f16=32)
    assert np.array_equal(ti, np.array([0, 1, 2, 3, 4], dtype=np.int32))
    np.testing.assert_allclose(ts, 1.0, atol=1e-5)

    # Even with reverse-ordered cand_idx passed directly to _rerank_candidates_fp16 (take=5 < n_c=32),
    # smallest doc IDs [0, 1, 2, 3, 4] must win deterministically (never arbitrary argpartition pivot!).
    rev_cands = np.arange(31, -1, -1, dtype=np.int32)[None, :]
    rev_i, _ = tied_idx._rerank_candidates_fp16(base_v[None, :], rev_cands, k=5, eff_agg="maxsim", eff_alpha=0.7)
    assert np.array_equal(rev_i[0], np.array([0, 1, 2, 3, 4], dtype=np.int32))
    # Same check with trailing -1 sentinels (exercises has_sentinel branch)
    rev_sent = np.concatenate([rev_cands, np.full((1, 4), -1, dtype=np.int32)], axis=1)
    rev_si, _ = tied_idx._rerank_candidates_fp16(base_v[None, :], rev_sent, k=5, eff_agg="maxsim", eff_alpha=0.7)
    assert np.array_equal(rev_si[0], np.array([0, 1, 2, 3, 4], dtype=np.int32))

    # 3f. build_engine_index forwards include_rerank_fp16
    class _StubEng:
        is_mrl_trained = False

        def encode_documents(self, _docs: list[str]) -> np.ndarray:
            return docs64

    built = build_engine_index(_StubEng(), ["x"] * 64, mode="binary_int8", include_rerank_fp16=True)
    assert built.rerank_fp16 is not None and built.rerank_fp16.shape == (64, dim)


# ---------------------------------------------------------------------------
# 4. Persistence: save_mmap / load_mmap & from_prequantized zero-copy round-trip
# ---------------------------------------------------------------------------


def test_compact_index_rerank_fp16_mmap_and_from_prequantized_roundtrip_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    n_docs, dim = 192, 96
    docs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:6].copy() + np.float32(0.03) * rng.standard_normal((6, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    for mode in ("binary_int8", "int8", "mrl_int8", "nf4_vqtbl", "binary_nf4"):
        mrl_d = 64 if mode == "mrl_int8" else None
        idx = CompactRetrievalIndex(
            docs, mode=mode, mrl_dim=mrl_d, include_rerank_fp16=True, cpu_backend="portable_cpp"
        )
        ref_i, ref_s = idx.search(queries, k=10, rerank_top_f16=32)

        shard_dir = tmp_path / f"mmap_{mode}_f16"
        idx.save_mmap(shard_dir)
        manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "rerank_fp16" in manifest["sections"]
        assert manifest["sections"]["rerank_fp16"]["offset"] % 64 == 0

        with CompactRetrievalIndex.load_mmap(shard_dir, cpu_backend="portable_cpp") as loaded:
            assert loaded.rerank_fp16 is not None
            assert loaded.rerank_fp16.dtype == np.float16
            assert loaded.rerank_fp16.shape == (n_docs, idx.dim)
            assert loaded._mmap_handle is not None
            mm_u8 = np.frombuffer(loaded._mmap_handle, dtype=np.uint8)
            try:
                assert np.shares_memory(loaded.rerank_fp16, mm_u8)
                assert loaded.rerank_fp16.ctypes.data % 64 == 0
            finally:
                del mm_u8
            li, ls = loaded.search(queries, k=10, rerank_top_f16=32)
            assert np.array_equal(li, ref_i)
            assert np.array_equal(ls, ref_s)
        assert loaded.rerank_fp16 is None

    # Default include_rerank_fp16=False writes ZERO rerank_fp16 section
    idx_plain = CompactRetrievalIndex(docs, mode="binary_int8", include_rerank_fp16=False, cpu_backend="portable_cpp")
    plain_dir = tmp_path / "mmap_plain"
    idx_plain.save_mmap(plain_dir)
    plain_manifest = json.loads((plain_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "rerank_fp16" not in plain_manifest["sections"]
    with CompactRetrievalIndex.load_mmap(plain_dir, cpu_backend="portable_cpp") as loaded_plain:
        assert loaded_plain.rerank_fp16 is None

    # Empty N=0 with include_rerank_fp16=True mmap roundtrip
    empty_f16 = CompactRetrievalIndex(
        np.empty((0, dim), dtype=np.float32),
        mode="binary_int8",
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    empty_dir = tmp_path / "mmap_empty_f16"
    empty_f16.save_mmap(empty_dir)
    with CompactRetrievalIndex.load_mmap(empty_dir, cpu_backend="portable_cpp") as loaded_empty:
        assert loaded_empty.rerank_fp16 is not None and loaded_empty.rerank_fp16.shape == (0, dim)
        ei, es = loaded_empty.search(queries[0], k=5)
        assert np.all(ei == -1) and np.all(es == -1e30)

    # from_prequantized zero-copy binding + validation
    src = CompactRetrievalIndex(docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp")
    assert src.codes_i8 is not None and src.scales_f16 is not None
    assert src.binary_u8 is not None and src.rerank_fp16 is not None
    pq = CompactRetrievalIndex.from_prequantized(
        mode="binary_int8",
        dim=dim,
        codes_i8=src.codes_i8,
        scales_f16=src.scales_f16,
        binary_u8=src.binary_u8,
        rerank_fp16=src.rerank_fp16,
        cpu_backend="portable_cpp",
    )
    assert pq.rerank_fp16 is src.rerank_fp16
    assert np.shares_memory(pq.rerank_fp16, src.rerank_fp16)
    pqi, pqs = pq.search(queries, k=10, rerank_top_f16=32)
    srci, srcs = src.search(queries, k=10, rerank_top_f16=32)
    assert np.array_equal(pqi, srci) and np.array_equal(pqs, srcs)

    with pytest.raises(ValueError, match="rerank_fp16"):
        CompactRetrievalIndex.from_prequantized(
            mode="fp16",
            dim=dim,
            dense_vecs=src.rerank_fp16,
            rerank_fp16=src.rerank_fp16,
        )
    with pytest.raises(ValueError, match="shape"):
        CompactRetrievalIndex.from_prequantized(
            mode="int8",
            dim=dim,
            codes_i8=src.codes_i8,
            scales_f16=src.scales_f16,
            rerank_fp16=src.rerank_fp16[:, : dim // 2].copy(),
        )
    # Non-contiguous rerank_fp16 (Fortran order) is normalized to C-contiguous with exact parity
    noncontig_f16 = np.asfortranarray(src.rerank_fp16)
    assert not noncontig_f16.flags.c_contiguous
    pq_nc = CompactRetrievalIndex.from_prequantized(
        mode="binary_int8",
        dim=dim,
        codes_i8=src.codes_i8,
        scales_f16=src.scales_f16,
        binary_u8=src.binary_u8,
        rerank_fp16=noncontig_f16,
        cpu_backend="portable_cpp",
    )
    assert pq_nc.rerank_fp16 is not None and pq_nc.rerank_fp16.flags.c_contiguous
    nci, ncs = pq_nc.search(queries, k=10, rerank_top_f16=32)
    assert np.array_equal(nci, srci) and np.array_equal(ncs, srcs)

    # Wrong dtype (float32) & non-ndarray input fail closed
    with pytest.raises(ValueError, match="dtype"):
        CompactRetrievalIndex.from_prequantized(
            mode="int8",
            dim=dim,
            codes_i8=src.codes_i8,
            scales_f16=src.scales_f16,
            rerank_fp16=src.rerank_fp16.astype(np.float32),
        )
    with pytest.raises(TypeError, match="ndarray"):
        CompactRetrievalIndex.from_prequantized(
            mode="int8",
            dim=dim,
            codes_i8=src.codes_i8,
            scales_f16=src.scales_f16,
            rerank_fp16=src.rerank_fp16.tolist(),  # type: ignore[arg-type]
        )

    # load_mmap rejects corrupted rerank_fp16 dtype, wrong shape, and rerank_fp16 on mode="fp32"
    bad_dtype_dir = tmp_path / "mmap_bad_f16_dtype"
    src.save_mmap(bad_dtype_dir)
    m_path = bad_dtype_dir / "manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    # Reinterpret float16 [192, 96] (36864B) as float32 [192, 48] (same byte count, wrong dtype/shape)
    m_data["sections"]["rerank_fp16"]["dtype"] = "<f4"
    m_data["sections"]["rerank_fp16"]["shape"] = [n_docs, dim // 2]
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid rerank_fp16 section"):
        CompactRetrievalIndex.load_mmap(bad_dtype_dir, cpu_backend="portable_cpp")

    bad_shape_dir = tmp_path / "mmap_bad_f16_shape"
    src.save_mmap(bad_shape_dir)
    ms_path = bad_shape_dir / "manifest.json"
    ms_data = json.loads(ms_path.read_text(encoding="utf-8"))
    ms_data["sections"]["rerank_fp16"]["shape"] = [n_docs * 2, dim // 2]
    ms_path.write_text(json.dumps(ms_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid rerank_fp16 section"):
        CompactRetrievalIndex.load_mmap(bad_shape_dir, cpu_backend="portable_cpp")

    bad_fp32_dir = tmp_path / "mmap_bad_fp32_with_rerank"
    fp32_idx = CompactRetrievalIndex(docs, mode="fp32", cpu_backend="portable_cpp")
    fp32_idx.save_mmap(bad_fp32_dir)
    mf_path = bad_fp32_dir / "manifest.json"
    mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
    # Append an aligned float16 rerank_fp16 section onto an fp32 shard
    bin_path = bad_fp32_dir / "index.bin"
    raw_bin = bin_path.read_bytes()
    pad_off = ((len(raw_bin) + 63) // 64) * 64
    rr_bytes = src.rerank_fp16.tobytes()
    bin_path.write_bytes(raw_bin + b"\x00" * (pad_off - len(raw_bin)) + rr_bytes)
    mf_data["sections"]["rerank_fp16"] = {
        "offset": pad_off,
        "nbytes": len(rr_bytes),
        "dtype": src.rerank_fp16.dtype.str,
        "shape": [n_docs, dim],
    }
    mf_data["totalBytes"] = pad_off + len(rr_bytes)
    mf_path.write_text(json.dumps(mf_data), encoding="utf-8")
    with pytest.raises(ValueError, match="does not accept rerank_fp16"):
        CompactRetrievalIndex.load_mmap(bad_fp32_dir, cpu_backend="portable_cpp")


# ---------------------------------------------------------------------------
# 5. HybridRetrievalPipeline bounded IVFPQ4D rerank_k & backend forwarding
# ---------------------------------------------------------------------------


def test_hybrid_pipeline_ivfpq4d_rerank_k_bound_and_forwarding_cpu() -> None:
    docs_vec, q_vec, doc_texts, q_texts = cpu_hybrid._make_deterministic_corpus(
        n_docs=512, dim=128, n_queries=8, seed=202699
    )
    bm25 = BM25Index(doc_texts, cpu_backend="portable_cpp")
    ivf = IVFPQ4DIndex.build(
        docs_vec,
        nlist=16,
        kmeans_iters=6,
        pq_iters=6,
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    try:
        seen_calls: list[dict[str, Any]] = []
        orig_search = ivf.search

        def _spy_search(
            queries: np.ndarray,
            top_k: int = 10,
            nprobe: int = 8,
            rerank_k: int | None = None,
            cpu_backend: Any = "auto",
            query_vector_space: str | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            seen_calls.append(
                {
                    "top_k": top_k,
                    "nprobe": nprobe,
                    "rerank_k": rerank_k,
                    "cpu_backend": cpu_backend,
                }
            )
            return orig_search(
                queries,
                top_k=top_k,
                nprobe=nprobe,
                rerank_k=rerank_k,
                cpu_backend=cpu_backend,
                query_vector_space=query_vector_space,
            )

        ivf.search = _spy_search  # type: ignore[method-assign]

        # 5a. Default dense_top_k=100 & dense_rerank_top_r=256 MUST bound rerank_k to 120 (NOT 256!)
        pipe_default = HybridRetrievalPipeline(
            dense_index=ivf,
            bm25_index=bm25,
            dense_top_k=100,
            bm25_top_k=100,
        )
        got_ids, _ = pipe_default.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert seen_calls[-1]["top_k"] == 100
        assert seen_calls[-1]["rerank_k"] == 120
        assert seen_calls[-1]["cpu_backend"] == "portable_cpp"

        # Verify hybrid recall against exact NumPy oracle
        bm25_np = BM25Index(doc_texts, cpu_backend="numpy")
        gt_hyb = cpu_hybrid._numpy_exact_hybrid_topk(
            docs_vec, q_vec, bm25_np, q_texts, k=10, dense_top_k=100, bm25_top_k=100
        )
        assert _recall_at_k(got_ids, gt_hyb, k=10) >= 0.90

        # 5b. Larger dense_top_k=180 bounds rerank_k to max(120, 180) == 180
        pipe_wide = HybridRetrievalPipeline(
            dense_index=ivf,
            bm25_index=bm25,
            dense_top_k=180,
            bm25_top_k=100,
            dense_nprobe=12,
        )
        pipe_wide.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert seen_calls[-1]["top_k"] == 180
        assert seen_calls[-1]["rerank_k"] == 180
        assert seen_calls[-1]["nprobe"] == 12

        # 5c. mode="dense" k=10 bounds rerank_k to 120 (NOT 256!)
        pipe_default.search(q_texts, query_vecs=q_vec, k=10, mode="dense")
        assert seen_calls[-1]["top_k"] == 10
        assert seen_calls[-1]["rerank_k"] == 120

        # 5d. Explicit dense_rerank_k override (both positive and 0)
        pipe_override = HybridRetrievalPipeline(
            dense_index=ivf,
            bm25_index=bm25,
            dense_top_k=50,
            dense_rerank_k=160,
        )
        pipe_override.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert seen_calls[-1]["rerank_k"] == 160

        pipe_zero = HybridRetrievalPipeline(
            dense_index=ivf,
            bm25_index=bm25,
            dense_top_k=50,
            dense_rerank_k=0,
        )
        pipe_zero.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert seen_calls[-1]["rerank_k"] == 0

        # Explicit dense_rerank_k < dense_top_k is forwarded verbatim (never inflated!)
        pipe_small_rk = HybridRetrievalPipeline(
            dense_index=ivf,
            bm25_index=bm25,
            dense_top_k=100,
            dense_rerank_k=32,
        )
        pipe_small_rk.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert seen_calls[-1]["top_k"] == 100
        assert seen_calls[-1]["rerank_k"] == 32

        # 5e. Custom k-based dense index supporting rerank_k receives bounded max(120, k) and verbatim override
        custom_seen: list[int | None] = []

        class _CustomRerankKIndex:
            num_docs = 512

            def search(self, q: np.ndarray, *, k: int = 10, rerank_k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
                custom_seen.append(rerank_k)
                qn = int(q.shape[0])
                return np.zeros((qn, k), dtype=np.int32), np.ones((qn, k), dtype=np.float32)

        pipe_custom = HybridRetrievalPipeline(
            dense_index=_CustomRerankKIndex(),  # type: ignore[arg-type]
            bm25_index=bm25,
            dense_top_k=100,
        )
        pipe_custom.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert custom_seen == [120]

        pipe_custom_small = HybridRetrievalPipeline(
            dense_index=_CustomRerankKIndex(),  # type: ignore[arg-type]
            bm25_index=bm25,
            dense_top_k=100,
            dense_rerank_k=24,
        )
        pipe_custom_small.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
        assert custom_seen[-1] == 24
    finally:
        ivf.close()

    # 5f. build_contextual_subchunk_index & HybridRetrievalPipeline.from_corpus forward include_rerank_fp16=True
    class _FakeSubchunkEncoder:
        is_mrl_trained = False
        dim = 64

        def encode_documents(self, texts: list[str]) -> np.ndarray:
            rng_e = np.random.default_rng(len(texts) + 17)
            v = rng_e.standard_normal((len(texts), 64)).astype(np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
            return v

    long_docs = [f"document {i} " + ("clause detail text " * 20) for i in range(8)]
    sub_idx = build_contextual_subchunk_index(
        _FakeSubchunkEncoder(),
        long_docs,
        sub_chunk_chars=64,
        index_mode="binary_int8",
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    assert sub_idx.rerank_fp16 is not None
    assert sub_idx.rerank_fp16.shape == (sub_idx.num_windows, 64)
    assert sub_idx.doc_offsets is not None

    pipe_fc_sub = HybridRetrievalPipeline.from_corpus(
        long_docs,
        encoder=_FakeSubchunkEncoder(),
        sub_chunk_chars=64,
        index_mode="binary_int8",
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    assert pipe_fc_sub.dense_index.rerank_fp16 is not None
    assert pipe_fc_sub.maxsim_index is not None
    assert pipe_fc_sub.maxsim_index.rerank_fp16 is not None

    pipe_fc = HybridRetrievalPipeline.from_corpus(
        doc_texts,
        vectors=docs_vec,
        index_mode="binary_int8",
        include_rerank_fp16=True,
        cpu_backend="portable_cpp",
    )
    assert pipe_fc.dense_index.rerank_fp16 is not None
    fc_ids, _ = pipe_fc.search(q_texts, query_vecs=q_vec, k=10, mode="hybrid")
    assert fc_ids.shape == (8, 10)


def test_fn_accepts_kwarg_no_bound_method_pinning_and_pipeline_cached_dispatch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _fn_accepts_kwarg unwraps bound methods (zero GC pinning) and pipeline caches dispatch flags."""
    _fn_accepts_kwarg_cached.cache_clear()

    # 1. Bound method on CompactRetrievalIndex must NOT be retained by lru_cache
    vecs = np.eye(16, 32, dtype=np.float32)
    idx = CompactRetrievalIndex(vecs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp")
    ref_idx = weakref.ref(idx)
    assert _fn_accepts_kwarg(idx.search, "rerank_top_r") is True
    assert _fn_accepts_kwarg(idx.search, "rerank_k") is False
    del idx
    gc.collect()
    assert ref_idx() is None

    # 2. Unhashable @dataclass instance with bound search_dense hits cache & is NOT retained
    @dataclass
    class _UnhashableDenseIdx:
        payload: list[int]

        def search_dense(self, q: np.ndarray, *, k: int = 10, rerank_top_r: int = 64) -> tuple[np.ndarray, np.ndarray]:
            del rerank_top_r
            qn = int(q.shape[0])
            return np.zeros((qn, k), dtype=np.int32), np.ones((qn, k), dtype=np.float32)

    dc_obj = _UnhashableDenseIdx(payload=[1, 2, 3])
    ref_dc = weakref.ref(dc_obj)
    hits_before = _fn_accepts_kwarg_cached.cache_info().hits
    assert _fn_accepts_kwarg(dc_obj.search_dense, "rerank_top_r") is True
    assert _fn_accepts_kwarg(dc_obj.search_dense, "rerank_top_r") is True
    assert _fn_accepts_kwarg_cached.cache_info().hits > hits_before
    del dc_obj
    gc.collect()
    assert ref_dc() is None

    # 3. HybridRetrievalPipeline executes ZERO _fn_accepts_kwarg calls during steady-state search()
    docs_txt = [f"doc {i} alpha beta" for i in range(16)]
    idx2 = CompactRetrievalIndex(vecs, mode="binary_int8", cpu_backend="portable_cpp")
    pipe = HybridRetrievalPipeline(dense_index=idx2, bm25_index=BM25Index(docs_txt, cpu_backend="portable_cpp"))
    assert pipe._dense_dispatch is not None

    kwarg_calls = 0
    orig_accepts = hr_mod._fn_accepts_kwarg

    def _counting_accepts(fn: Any, kwarg: str) -> bool:
        nonlocal kwarg_calls
        kwarg_calls += 1
        return orig_accepts(fn, kwarg)

    monkeypatch.setattr(hr_mod, "_fn_accepts_kwarg", _counting_accepts)
    res_i, _ = pipe.search(["alpha"], query_vecs=vecs[0:1], k=3, mode="hybrid")
    assert res_i.shape == (1, 3)
    assert kwarg_calls == 0

    # Dynamic monkeypatch of idx2.search AFTER __init__ still triggers cache refresh seamlessly
    monkey_hits: list[int] = []
    orig_s = idx2.search

    def _post_init_spy(q: np.ndarray, *, k: int = 10, rerank_k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        monkey_hits.append(-1 if rerank_k is None else int(rerank_k))
        return orig_s(q, k=k)

    idx2.search = _post_init_spy  # type: ignore[method-assign]
    pipe.search(["alpha"], query_vecs=vecs[0:1], k=3, mode="hybrid")
    assert monkey_hits == [120]
    assert kwarg_calls > 0


# ---------------------------------------------------------------------------
# 6. bench_cpu_hybrid_100k new rows + zero-MLX fresh subprocess isolation
# ---------------------------------------------------------------------------


def test_bench_cpu_hybrid_100k_new_rows_and_zero_mlx_cpu() -> None:
    report = cpu_hybrid.run_cpu_hybrid_benchmark(
        cpu_backend="portable_cpp",
        smoke=True,
    )
    assert report["gpu_ram_gb"] == 0.0
    assert report["mlx_imported"] is False

    by_op = {(r["operation"], r["backend"], r["batch_q"]): r for r in report["results"]}
    expected_ops = (
        "bm25_index",
        "compact_int8",
        "compact_binary_int8",
        "compact_binary_int8_fp16",
        "ivfpq4d",
        "hybrid_pipeline_int8",
        "hybrid_pipeline_binary_int8",
        "hybrid_pipeline_binary_int8_fp16",
        "hybrid_pipeline_ivfpq4d",
    )
    for op in expected_ops:
        for bq in (1, 8):
            row = by_op[(op, "portable_cpp", bq)]
            assert row["gpu_ram_gb"] == 0.0
            assert row["p50_ms_per_q"] > 0.0
            assert row["qps"] > 0.0

    # New Stage-3 FP16 & IVFPQ4D hybrid rows hit high recall and report accurate metadata
    f16_row = by_op[("compact_binary_int8_fp16", "portable_cpp", 8)]
    plain_row = by_op[("compact_binary_int8", "portable_cpp", 8)]
    int8_row = by_op[("compact_int8", "portable_cpp", 8)]
    assert f16_row["recall_at_10"] >= 0.95
    assert f16_row["index_mb"] > plain_row["index_mb"]
    assert f16_row["include_rerank_fp16"] is True

    # Exact index_mb parity with CompactRetrievalIndex.nbytes (including binary_u8 & rerank_fp16)
    cfg = report["config"]
    smoke_vecs = np.zeros((cfg["n_docs"], cfg["dim"]), dtype=np.float32)
    exp_i8_mb = round(CompactRetrievalIndex(smoke_vecs, mode="int8", cpu_backend="portable_cpp").nbytes / (1024.0 * 1024.0), 2)
    exp_bin_mb = round(CompactRetrievalIndex(smoke_vecs, mode="binary_int8", cpu_backend="portable_cpp").nbytes / (1024.0 * 1024.0), 2)
    exp_f16_mb = round(
        CompactRetrievalIndex(smoke_vecs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp").nbytes
        / (1024.0 * 1024.0),
        2,
    )
    assert int8_row["index_mb"] == exp_i8_mb
    assert plain_row["index_mb"] == exp_bin_mb
    assert f16_row["index_mb"] == exp_f16_mb
    assert plain_row["index_mb"] > int8_row["index_mb"]  # binary_u8 is accounted for!

    hf16_row = by_op[("hybrid_pipeline_binary_int8_fp16", "portable_cpp", 8)]
    assert hf16_row["recall_at_10"] >= 0.90

    hivf_row = by_op[("hybrid_pipeline_ivfpq4d", "portable_cpp", 8)]
    assert hivf_row["recall_at_10"] >= 0.90
    assert hivf_row["rerank_k"] == 120

    svg = cpu_hybrid.render_cpu_hybrid_pareto_svg(report)
    assert "compact_binary_int8_fp16" in svg
    assert "hybrid_pipeline_ivfpq4d" in svg
    md = cpu_hybrid.render_cpu_hybrid_markdown(report)
    assert "compact_binary_int8_fp16" in md
    assert "hybrid_pipeline_binary_int8_fp16" in md
    assert "hybrid_pipeline_ivfpq4d" in md

    # Fresh subprocess with mlx blocked in sys.modules confirms zero MLX imports
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_FAST_SHARED_SRC), str(_SCRIPTS_DIR)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core'):\n"
        "    sys.modules[m] = None\n"
        "import numpy as np\n"
        "from fast_shared import CompactRetrievalIndex, HybridRetrievalPipeline, BM25Index\n"
        "vecs = np.eye(16, 64, dtype=np.float32)\n"
        "idx = CompactRetrievalIndex(vecs, mode='binary_int8', include_rerank_fp16=True, cpu_backend='portable_cpp')\n"
        "i, s = idx.search(vecs[:2], k=3)\n"
        "assert i.shape == (2, 3)\n"
        "assert 'mlx' not in sys.modules or sys.modules['mlx'] is None\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout
