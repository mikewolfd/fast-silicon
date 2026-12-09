"""Pure-CPU unit tests for fs-2cf3:
- CompactRetrievalIndex opt-in Stage-3 FP16 exact rerank (include_rerank_fp16 / rerank_top_f16)
- Zero-RAM / zero-regression default when include_rerank_fp16=False
- Edge cases, filtered search, multi-window aggregation, from_prequantized, and save_mmap/load_mmap
- HybridRetrievalPipeline bounded rerank_k forwarding for IVFPQ4DIndex & custom rerank_k indexes
- bench_cpu_hybrid_100k new rows (compact_binary_int8_fp16, hybrid_pipeline_binary_int8_fp16,
  hybrid_pipeline_ivfpq4d) with zero MLX imports
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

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
    build_engine_index,
    cpu_kernels as ck,
)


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

    # 3e. Multi-window (doc_offsets) with empty middle doc across all aggregation modes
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

        # 5e. Custom k-based dense index supporting rerank_k also receives bounded rerank_k=max(120, k)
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
    finally:
        ivf.close()

    # 5f. HybridRetrievalPipeline.from_corpus forwards include_rerank_fp16=True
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
    assert f16_row["recall_at_10"] >= 0.95
    assert f16_row["index_mb"] > plain_row["index_mb"]
    assert f16_row["include_rerank_fp16"] is True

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
