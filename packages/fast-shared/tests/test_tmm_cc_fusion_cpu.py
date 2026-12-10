"""Deterministic pure-CPU tests for default TMM+CC and opt-in RRF hybrid search fusion."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import fields as dataclass_fields
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

from fast_shared.hybrid_retrieval import (
    BM25Index,
    FusionMode,
    HybridRetrievalPipeline,
    HybridSearchHit,
    VALID_FUSION_MODES,
    rrf_fuse,
    tmm_cc_fuse,
    tmm_cc_fuse_batch,
)
from fast_shared.retrieval_index import CompactRetrievalIndex


class _FakeLayaBackend:
    """Minimal deterministic Laya-compatible test double."""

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


def test_hybrid_retrieval_zero_scipy_and_zero_eager_mlx_imports() -> None:
    import fast_shared.hybrid_retrieval as hr

    # Verify new symbols exported in submodule __all__
    for sym in ("FusionMode", "VALID_FUSION_MODES", "tmm_cc_fuse", "tmm_cc_fuse_batch"):
        assert sym in hr.__all__
    assert VALID_FUSION_MODES == frozenset({"rrf", "tmm_cc"})
    assert FusionMode is not None

    # Static AST audit: zero scipy or mlx imports anywhere in hybrid_retrieval.py
    src_path = Path(hr.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in ("scipy", "mlx"), f"Forbidden import {alias.name!r} in {src_path.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            assert root not in ("scipy", "mlx"), f"Forbidden from-import {node.module!r} in {src_path.name}"

    # Runtime clean-subprocess import audit: zero scipy & zero eager mlx
    repo_root = Path(__file__).resolve().parents[3]
    pkg_src = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        f"import sys; sys.path.insert(0, {pkg_src!r}); "
        "import fast_shared.hybrid_retrieval as hr; "
        "assert 'scipy' not in sys.modules; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "out = hr.tmm_cc_fuse([([1, 2], [0.9, 0.3]), ([2, 3], [5.0, 2.0])]); "
        "assert len(out) == 3 and 'mlx' not in sys.modules and 'scipy' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess isolation failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_tmm_cc_fuse_exact_math_and_convex_invariants() -> None:
    # Default 2-ranking hybrid mode: theoretical_mins=(None, 0.0)
    # Dense: [0.9, 0.7, 0.5] -> empirical min 0.5, max 0.9 -> [1.0, 0.5, 0.0]
    # BM25:  [8.0, 2.0]      -> theoretical min 0.0, max 8.0 -> [1.0, 0.25]
    # Weights [3.0, 1.0]     -> normalized convex weights (0.75, 0.25)
    fused = tmm_cc_fuse(
        [
            ([10, 20, 30], [0.9, 0.7, 0.5]),
            ([20, 40], [8.0, 2.0]),
        ],
        weights=[3.0, 1.0],
    )
    by_id = dict(fused)
    assert [doc for doc, _ in fused] == [10, 20, 40, 30]
    assert by_id[10] == pytest.approx(0.75 * 1.0 + 0.25 * 0.0, abs=1e-12)
    assert by_id[20] == pytest.approx(0.75 * 0.5 + 0.25 * 1.0, abs=1e-12)
    assert by_id[40] == pytest.approx(0.75 * 0.0 + 0.25 * 0.25, abs=1e-12)
    assert by_id[30] == pytest.approx(0.0, abs=1e-12)
    assert all(0.0 <= sc <= 1.0 for _, sc in fused)

    # Positive weight scaling invariance
    fused_scaled = tmm_cc_fuse(
        [
            ([10, 20, 30], [0.9, 0.7, 0.5]),
            ([20, 40], [8.0, 2.0]),
        ],
        weights=[0.75, 0.25],
    )
    assert fused_scaled == fused

    # Explicit theoretical_mins=(-1.0, 0.0)
    fused_neg1 = tmm_cc_fuse(
        [
            ([1, 2], [0.8, 0.2]),
            ([2, 3], [10.0, 5.0]),
        ],
        weights=[0.5, 0.5],
        theoretical_mins=(-1.0, 0.0),
    )
    by_neg1 = dict(fused_neg1)
    assert by_neg1[1] == pytest.approx(0.5 * ((0.8 - (-1.0)) / (0.8 - (-1.0))), abs=1e-12)
    assert by_neg1[2] == pytest.approx(0.5 * ((0.2 + 1.0) / 1.8) + 0.5 * 1.0, abs=1e-12)
    assert by_neg1[3] == pytest.approx(0.5 * 0.5, abs=1e-12)
    assert all(0.0 <= sc <= 1.0 for _, sc in fused_neg1)

    # Score below theoretical_min clamps effective floor down to min(tmin, min(s)) -> stays in [0, 1]
    fused_below = tmm_cc_fuse(
        [([1, 2], [-0.5, 0.5])],
        theoretical_mins=(0.0,),
    )
    assert dict(fused_below)[2] == pytest.approx(1.0, abs=1e-12)
    assert dict(fused_below)[1] == pytest.approx(0.0, abs=1e-12)

    # M=3 rankings: default theoretical_mins=(None, None, None) and equal weights 1/3
    fused_3 = tmm_cc_fuse(
        [
            ([1, 2], [1.0, 0.0]),
            ([2, 3], [2.0, 1.0]),
            ([1, 3], [10.0, 5.0]),
        ]
    )
    by_3 = dict(fused_3)
    assert by_3[1] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert by_3[2] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert by_3[3] == pytest.approx(0.0, abs=1e-12)

    # NumPy fast path matches list path bit-for-bit, ignoring -1 sentinels even with non-finite sentinel scores
    d_ids_np = np.asarray([10, 20, 30, -1, -1], dtype=np.int32)
    d_sc_np = np.asarray([0.9, 0.7, 0.5, -1e30, float("-inf")], dtype=np.float32)
    b_ids_np = np.asarray([20, 40, -1], dtype=np.int32)
    b_sc_np = np.asarray([8.0, 2.0, float("nan")], dtype=np.float32)
    fused_np = tmm_cc_fuse([(d_ids_np, d_sc_np), (b_ids_np, b_sc_np)], weights=[3.0, 1.0])
    assert [doc for doc, _ in fused_np] == [10, 20, 40, 30]
    for (d1, s1), (d2, s2) in zip(fused_np, fused, strict=True):
        assert d1 == d2
        assert s1 == pytest.approx(s2, abs=1e-6)


def test_tmm_cc_fuse_edge_cases_dedup_ties_and_validation() -> None:
    # All-zero BM25 contributes 0.0; dense ordering preserved
    zero_bm25 = tmm_cc_fuse(
        [
            ([5, 6, 7], [0.9, 0.6, 0.3]),
            ([7, 6, 5], [0.0, 0.0, 0.0]),
        ],
        weights=[0.75, 0.25],
    )
    assert [doc for doc, _ in zero_bm25] == [5, 6, 7]
    assert dict(zero_bm25)[5] == pytest.approx(0.75, abs=1e-12)
    assert dict(zero_bm25)[6] == pytest.approx(0.375, abs=1e-12)
    assert dict(zero_bm25)[7] == pytest.approx(0.0, abs=1e-12)

    # Constant positive scores -> 1.0 under both empirical min (None) and theoretical min (0.0)
    const_pos = tmm_cc_fuse(
        [
            ([1, 2], [0.85, 0.85]),
            ([2, 3], [4.0, 4.0]),
        ],
        weights=[0.75, 0.25],
    )
    assert dict(const_pos) == {2: pytest.approx(1.0), 1: pytest.approx(0.75), 3: pytest.approx(0.25)}

    # Constant non-positive / at-floor scores -> 0.0
    assert dict(tmm_cc_fuse([([1, 2], [0.0, 0.0])])) == {1: 0.0, 2: 0.0}
    assert dict(tmm_cc_fuse([([1, 2], [-0.5, -0.5])])) == {1: 0.0, 2: 0.0}
    assert dict(tmm_cc_fuse([([1, 2], [-1.0, -1.0])], theoretical_mins=(-1.0,))) == {1: 0.0, 2: 0.0}
    assert dict(tmm_cc_fuse([([1, 2], [-2.0, -2.0])], theoretical_mins=(-1.0,))) == {1: 0.0, 2: 0.0}

    # Tiny positive span <= eps above theoretical_min -> 1.0
    tiny_above = tmm_cc_fuse([([1], [1e-15])], theoretical_mins=(0.0,), eps=1e-12)
    assert tiny_above == [(1, pytest.approx(1.0))]

    # Duplicate doc IDs keep MAX score (both list path and NumPy fast path)
    dedup_list = tmm_cc_fuse([([10, 20, 10], [0.2, 0.5, 0.9])], theoretical_mins=(0.0,))
    assert dedup_list[0][0] == 10 and dedup_list[0][1] == pytest.approx(1.0)
    assert dedup_list[1][0] == 20 and dedup_list[1][1] == pytest.approx(0.5 / 0.9)

    dedup_np = tmm_cc_fuse(
        [(np.asarray([10, 20, 10], dtype=np.int32), np.asarray([0.2, 0.5, 0.9], dtype=np.float32))],
        theoretical_mins=(0.0,),
    )
    assert dedup_np[0][0] == 10 and dedup_np[0][1] == pytest.approx(1.0, abs=1e-6)
    assert dedup_np[1][0] == 20 and dedup_np[1][1] == pytest.approx(0.5 / 0.9, abs=1e-6)

    # Empty & sentinel-only inputs + top_k=0
    assert tmm_cc_fuse([]) == []
    assert tmm_cc_fuse([([], []), ([], [])]) == []
    assert tmm_cc_fuse([([-1, -2], [-1e30, -1e30])]) == []
    assert tmm_cc_fuse([([1, 2], [0.9, 0.5])], top_k=0) == []

    # Deterministic tie-breaking: (-score, doc_id) for int and str keys
    tied_int = tmm_cc_fuse([([5, 2], [1.0, 0.0]), ([2, 5], [1.0, 0.0])], theoretical_mins=(0.0, 0.0))
    assert [doc for doc, _ in tied_int] == [2, 5]
    assert tied_int[0][1] == pytest.approx(tied_int[1][1])

    tied_str = tmm_cc_fuse(
        [(["doc_b", "doc_a"], [1.0, 0.0]), (["doc_a", "doc_b"], [1.0, 0.0])],
        theoretical_mins=(0.0, 0.0),
    )
    assert [doc for doc, _ in tied_str] == ["doc_a", "doc_b"]

    # Batch helper with both Python sequences and 2D ndarrays
    assert tmm_cc_fuse_batch([]) == []
    assert tmm_cc_fuse_batch([([], []), ([], [])]) == []
    batch_lists = tmm_cc_fuse_batch(
        [
            ([[1, 2], [3, 4]], [[0.9, 0.4], [0.8, 0.7]]),
            ([[2, 1], [4, 3]], [[5.0, 1.0], [9.0, 0.0]]),
        ],
        weights=[0.75, 0.25],
        top_k=1,
    )
    assert [row[0][0] for row in batch_lists] == [1, 3]

    d_i2 = np.asarray([[1, 2], [3, 4]], dtype=np.int32)
    d_s2 = np.asarray([[0.9, 0.4], [0.8, 0.7]], dtype=np.float32)
    b_i2 = np.asarray([[2, 1], [4, 3]], dtype=np.int32)
    b_s2 = np.asarray([[5.0, 1.0], [9.0, 0.0]], dtype=np.float32)
    batch_np = tmm_cc_fuse_batch([(d_i2, d_s2), (b_i2, b_s2)], weights=[0.75, 0.25], top_k=1)
    assert [row[0][0] for row in batch_np] == [1, 3]
    for r1, r2 in zip(batch_lists, batch_np, strict=True):
        assert r1[0][1] == pytest.approx(r2[0][1], abs=1e-6)

    # Validation errors
    with pytest.raises(ValueError, match="length"):
        tmm_cc_fuse([([1, 2], [0.5])])
    with pytest.raises(ValueError, match="non-finite"):
        tmm_cc_fuse([([1, 2], [0.5, float("nan")])])
    with pytest.raises(ValueError, match="non-finite"):
        tmm_cc_fuse([(np.asarray([1, 2], dtype=np.int32), np.asarray([0.5, np.inf], dtype=np.float32))])
    with pytest.raises(ValueError, match="finite number"):
        tmm_cc_fuse([([1], [True])])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="weights length"):
        tmm_cc_fuse([([1], [0.5]), ([2], [0.5])], weights=[1.0])
    with pytest.raises(ValueError, match="weights\\[0\\]"):
        tmm_cc_fuse([([1], [0.5])], weights=[-0.5])
    with pytest.raises(ValueError, match="at least one positive"):
        tmm_cc_fuse([([1], [0.5]), ([2], [0.5])], weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="theoretical_mins length"):
        tmm_cc_fuse([([1], [0.5]), ([2], [0.5])], theoretical_mins=(0.0,))
    with pytest.raises(ValueError, match="theoretical_mins\\[0\\]"):
        tmm_cc_fuse([([1], [0.5])], theoretical_mins=(float("nan"),))
    with pytest.raises(ValueError, match="top_k"):
        tmm_cc_fuse([([1], [0.5])], top_k=-1)
    with pytest.raises(ValueError, match="eps"):
        tmm_cc_fuse([([1], [0.5])], eps=-1e-6)
    with pytest.raises(ValueError, match="1D"):
        tmm_cc_fuse([(np.zeros((2, 2), dtype=np.int32), np.zeros((2, 2), dtype=np.float32))])
    with pytest.raises(ValueError, match="2D"):
        tmm_cc_fuse_batch([(np.asarray([1, 2], dtype=np.int32), np.asarray([0.5, 0.4], dtype=np.float32))])
    with pytest.raises(ValueError, match="expected 2"):
        tmm_cc_fuse_batch([([[1], [2]], [[0.5], [0.4]]), ([[1]], [[0.5]])])


def test_hybrid_pipeline_rrf_bit_identical_and_tmm_cc_opt_in() -> None:
    # HybridSearchHit schema preservation: rrf_score stays at position 3, fusion_mode appended last
    hit_field_names = [f.name for f in dataclass_fields(HybridSearchHit)]
    assert hit_field_names[:4] == ["doc_idx", "doc_id", "score", "rrf_score"]
    assert hit_field_names[-1] == "fusion_mode"

    rng = np.random.default_rng(77)
    n_docs = 24
    dim = 48
    doc_texts = [f"General commercial clause number {i} governing standard terms." for i in range(n_docs)]
    doc_texts[3] = "Section 9.1 Force Majeure excuse for delay due to hurricane or earthquake."
    doc_texts[9] = "Indemnification cap limited to twelve months of subscription fees."
    doc_ids = [f"doc_{i}" for i in range(n_docs)]

    doc_vecs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    q_vec = np.zeros((dim,), dtype=np.float32)
    q_vec[0] = 1.0
    for rank_i, di in enumerate([0, 1, 2, 3, 4, 5]):
        v = np.zeros((dim,), dtype=np.float32)
        v[0] = 0.92 - 0.03 * rank_i
        v[1 + rank_i] = math.sqrt(max(0.0, 1.0 - v[0] ** 2))
        doc_vecs[di] = v
    for di in range(6, n_docs):
        doc_vecs[di, 0] = -0.25

    dense_idx = CompactRetrievalIndex(doc_vecs, mode="fp32", use_neon=False)
    bm25_idx = BM25Index(doc_texts)
    query = "Force Majeure hurricane earthquake delay excuse"

    pipe_default = HybridRetrievalPipeline(
        dense_index=dense_idx,
        bm25_index=bm25_idx,
        doc_texts=doc_texts,
        doc_ids=doc_ids,
        dense_weight=1.0,
        bm25_weight=0.25,
        dense_top_k=12,
        bm25_top_k=12,
    )
    assert pipe_default.fusion_mode == "tmm_cc"
    assert (
        HybridRetrievalPipeline.from_corpus(
            doc_texts,
            vectors=dense_idx,
            doc_ids=doc_ids,
            dense_weight=1.0,
            bm25_weight=0.25,
            dense_top_k=12,
            bm25_top_k=12,
        ).fusion_mode
        == "tmm_cc"
    )

    # Compare against direct dense/bm25 + tmm_cc_fuse and rrf_fuse
    d_row_ids, d_row_sc = dense_idx.search(q_vec[None, :], k=12)
    b_row_ids, b_row_sc = bm25_idx.search([query], k=12, positive_only=True)
    expected_tmm = tmm_cc_fuse(
        [(d_row_ids[0], d_row_sc[0]), (b_row_ids[0], b_row_sc[0])],
        weights=[1.0, 0.25],
        top_k=10,
        theoretical_mins=(None, 0.0),
    )
    expected_rrf = rrf_fuse([d_row_ids[0], b_row_ids[0]], rrf_k=60.0, weights=[1.0, 0.25], top_k=10)
    expected_rrf_map = dict(
        rrf_fuse([d_row_ids[0], b_row_ids[0]], rrf_k=60.0, weights=[1.0, 0.25])
    )

    # Default fusion_mode="tmm_cc" is 100% bit-identical to explicit fusion_mode="tmm_cc" and tmm_cc_fuse
    tmm_i_def, tmm_s_def = pipe_default.search(query, q_vec, k=10, mode="hybrid")
    tmm_i_ovr, tmm_s_ovr = pipe_default.search(query, q_vec, k=10, mode="hybrid", fusion_mode="tmm_cc")
    assert np.array_equal(tmm_i_def, tmm_i_ovr)
    assert np.array_equal(tmm_s_def, tmm_s_ovr)

    # Explicit fusion_mode="rrf" (via __init__, from_corpus, or per-call override) stays bit-identical to rrf_fuse
    pipe_rrf = HybridRetrievalPipeline(
        dense_index=dense_idx,
        bm25_index=bm25_idx,
        doc_texts=doc_texts,
        doc_ids=doc_ids,
        dense_weight=1.0,
        bm25_weight=0.25,
        dense_top_k=12,
        bm25_top_k=12,
        fusion_mode="rrf",
    )
    assert pipe_rrf.fusion_mode == "rrf"
    rrf_i_init, rrf_s_init = pipe_rrf.search(query, q_vec, k=10, mode="hybrid")
    rrf_i_exp, rrf_s_exp = pipe_default.search(query, q_vec, k=10, mode="hybrid", fusion_mode="rrf")
    assert np.array_equal(rrf_i_init, rrf_i_exp)
    assert np.array_equal(rrf_s_init, rrf_s_exp)
    assert list(rrf_i_init) == [di for di, _ in expected_rrf]
    np.testing.assert_allclose(
        rrf_s_init,
        np.asarray([sc for _, sc in expected_rrf], dtype=np.float32),
        atol=1e-6,
    )
    rrf_hits = pipe_rrf.search_detailed(query, q_vec, k=10, mode="hybrid")
    rrf_hits_ovr = pipe_default.search_detailed(query, q_vec, k=10, mode="hybrid", fusion_mode="rrf")
    assert rrf_hits == rrf_hits_ovr
    assert all(h.fusion_mode is None for h in rrf_hits)
    assert all(h.score == h.rrf_score for h in rrf_hits)

    # Explicit from_corpus(..., fusion_mode="tmm_cc") parity
    pipe_tmm = HybridRetrievalPipeline.from_corpus(
        doc_texts,
        vectors=dense_idx,
        doc_ids=doc_ids,
        dense_weight=1.0,
        bm25_weight=0.25,
        dense_top_k=12,
        bm25_top_k=12,
        fusion_mode="tmm_cc",
    )
    assert pipe_tmm.fusion_mode == "tmm_cc"
    tmm_i_init, tmm_s_init = pipe_tmm.search(query, q_vec, k=10, mode="hybrid")
    assert np.array_equal(tmm_i_ovr, tmm_i_init)
    assert np.array_equal(tmm_s_ovr, tmm_s_init)
    assert list(tmm_i_init) == [di for di, _ in expected_tmm]
    np.testing.assert_allclose(
        tmm_s_init,
        np.asarray([sc for _, sc in expected_tmm], dtype=np.float32),
        atol=1e-6,
    )

    # Detailed provenance under default tmm_cc: truthful rrf_score + fusion_mode=="tmm_cc" + score==tmm_sc
    tmm_hits = pipe_default.search_detailed(query, q_vec, k=10, mode="hybrid")
    assert tmm_hits == pipe_tmm.search_detailed(query, q_vec, k=10, mode="hybrid")
    assert len(tmm_hits) == 10
    for h, (exp_di, exp_sc) in zip(tmm_hits, expected_tmm, strict=True):
        assert h.doc_idx == exp_di
        assert h.fusion_mode == "tmm_cc"
        assert h.score == pytest.approx(exp_sc, abs=1e-7)
        assert h.rrf_score == pytest.approx(expected_rrf_map[exp_di], abs=1e-12)
        assert abs(h.score - h.rrf_score) > 1e-4 or (h.score == 0.0 and h.rrf_score == 0.0)

    # OOV query under tmm_cc preserves exact dense order
    oov_tmm_i, _ = pipe_tmm.search("zzz_unseen_oov_term", q_vec, k=6, mode="hybrid")
    oov_dense_i, _ = pipe_tmm.search("zzz_unseen_oov_term", q_vec, k=6, mode="dense")
    assert np.array_equal(oov_tmm_i, oov_dense_i)

    # Reranker compatibility (hybrid_rerank + tmm_cc without modifying _rerank_candidates)
    fake_laya = _FakeLayaBackend(
        lambda _st, qd: 0.95 if "Force Majeure" in qd["instructions"] else 0.15
    )
    pipe_rerank = HybridRetrievalPipeline(
        dense_index=dense_idx,
        bm25_index=bm25_idx,
        doc_texts=doc_texts,
        doc_ids=doc_ids,
        reranker=fake_laya,
        dense_top_k=12,
        bm25_top_k=12,
        rerank_top_k=8,
        fusion_mode="tmm_cc",
    )
    rr_hits = pipe_rerank.search_detailed(query, q_vec, k=8, mode="hybrid_rerank")
    assert rr_hits[0].doc_idx == 3
    assert rr_hits[0].fusion_mode == "tmm_cc"
    assert rr_hits[0].laya_score == pytest.approx(0.95, abs=1e-5)
    assert rr_hits[0].rrf_score == pytest.approx(expected_rrf_map[3], abs=1e-12)
    assert all(h.fusion_mode == "tmm_cc" for h in rr_hits)
    assert all(rr_hits[i].score >= rr_hits[i + 1].score - 1e-9 for i in range(len(rr_hits) - 1))

    # Validation on invalid fusion_mode and zero weights
    with pytest.raises(ValueError, match="fusion_mode"):
        HybridRetrievalPipeline(
            dense_index=dense_idx, bm25_index=bm25_idx, fusion_mode="invalid"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="fusion_mode"):
        pipe_default.search(query, q_vec, k=5, mode="dense", fusion_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fusion_mode"):
        pipe_default.search_detailed(query, q_vec, k=5, mode="hybrid", fusion_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dense_weight \\+ bm25_weight"):
        HybridRetrievalPipeline(
            dense_index=dense_idx,
            bm25_index=bm25_idx,
            dense_weight=0.0,
            bm25_weight=0.0,
        )
    with pytest.raises(ValueError, match="dense_weight \\+ bm25_weight"):
        HybridRetrievalPipeline(
            dense_index=dense_idx,
            bm25_index=bm25_idx,
            dense_weight=0.0,
            bm25_weight=0.0,
            fusion_mode="tmm_cc",
        )
    pipe_zero_rrf = HybridRetrievalPipeline(
        dense_index=dense_idx,
        bm25_index=bm25_idx,
        dense_weight=0.0,
        bm25_weight=0.0,
        fusion_mode="rrf",
    )
    assert pipe_zero_rrf.fusion_mode == "rrf"
    z_idx, z_sc = pipe_zero_rrf.search(query, q_vec, k=5, mode="hybrid")
    assert z_idx.shape == (5,) and z_sc.shape == (5,)


def test_tmm_cc_fuse_cpu_latency_budget() -> None:
    rng = np.random.default_rng(20261207)
    n_queries = 400
    k = 100
    d_ids = np.vstack([rng.choice(5000, size=k, replace=False).astype(np.int32) for _ in range(n_queries)])
    d_sc = np.sort(rng.uniform(0.45, 0.85, size=(n_queries, k)).astype(np.float32), axis=1)[:, ::-1].copy()
    b_ids = np.vstack([rng.choice(5000, size=k, replace=False).astype(np.int32) for _ in range(n_queries)])
    b_sc = np.sort(rng.uniform(0.5, 18.0, size=(n_queries, k)).astype(np.float32), axis=1)[:, ::-1].copy()

    # Warmup
    for qi in range(10):
        _ = tmm_cc_fuse([(d_ids[qi], d_sc[qi]), (b_ids[qi], b_sc[qi])], weights=[1.0, 0.25], top_k=20)

    t0 = time.process_time()
    out = tmm_cc_fuse_batch([(d_ids, d_sc), (b_ids, b_sc)], weights=[1.0, 0.25], top_k=20)
    elapsed_cpu_ms_per_q = (time.process_time() - t0) * 1000.0 / float(n_queries)

    assert len(out) == n_queries
    assert all(len(row) == 20 for row in out)
    assert elapsed_cpu_ms_per_q < 0.5, (
        f"tmm_cc_fuse took {elapsed_cpu_ms_per_q:.4f} CPU ms/q (budget < 0.5 ms/q)"
    )


def test_tmm_cc_beats_rrf_on_cached_real_corpora() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    emb_cache = repo_root / "scratch" / "steal_p1_mrl_waterfill" / "cache" / "emb2"
    subsets = (
        "NanoSciFact",
        "NanoArguAna",
        "NanoHotpotQA",
        "NanoMSMARCO",
        "NanoNFCorpus",
        "NanoFiQA2018",
    )
    required_npz = [emb_cache / f"{name}.npz" for name in subsets] + [emb_cache / "legalbench_tier2.npz"]
    if not all(p.is_file() for p in required_npz):
        pytest.skip("Cached real NanoBEIR/LegalBench embedding vectors not present on disk")

    from fast_shared.outcome_eval import (
        chunk_document_char_spans,
        dcg_at_k,
        load_legalbench_rag,
        load_lockfile,
        load_nanobeir_subset,
    )

    def _ndcg10(ranked_ids: Sequence[str], qrel: Mapping[str, float]) -> float:
        gains = [float(qrel.get(did, 0.0)) for did in ranked_ids[:10]]
        ideal = sorted((float(v) for v in qrel.values() if float(v) > 0.0), reverse=True)[:10]
        idcg = dcg_at_k(ideal, 10)
        return 0.0 if idcg <= 0.0 else dcg_at_k(gains, 10) / idcg

    try:
        lock, _ = load_lockfile(None)
        corpora: dict[str, dict[str, Any]] = {}
        lb = load_legalbench_rag(tier="tier2", lock=lock, local_files_only=True)
        lb_doc_ids = sorted(lb["corpus_texts"].keys())
        flat_chunks = [
            ch
            for did in lb_doc_ids
            for ch in chunk_document_char_spans(did, lb["corpus_texts"][did], chunk_chars=1024, overlap_chars=0)
        ]
        chunk_ids = [f"{ch.doc_id}:{ch.chunk_index}" for ch in flat_chunks]
        chunk_qrels: dict[str, dict[str, float]] = {}
        for q in lb["queries"]:
            qid = q["id"]
            for cid, ch in zip(chunk_ids, flat_chunks, strict=True):
                for fp, a, b in q["gold_spans"]:
                    if ch.doc_id == fp and min(ch.end_char, b) > max(ch.start_char, a):
                        chunk_qrels.setdefault(qid, {})[cid] = 1.0
                        break
        corpora["legalbench_tier2"] = {
            "doc_ids": chunk_ids,
            "doc_texts": [ch.text for ch in flat_chunks],
            "query_ids": [q["id"] for q in lb["queries"]],
            "query_texts": [q["query"] for q in lb["queries"]],
            "qrels": chunk_qrels,
        }
        for sub in subsets:
            pack = load_nanobeir_subset(sub, lock=lock, local_files_only=True)
            q_ids = sorted(qid for qid in pack["queries"] if pack["qrels"].get(qid))
            d_ids = sorted(pack["corpus"].keys())
            corpora[sub] = {
                "doc_ids": d_ids,
                "doc_texts": [pack["corpus"][did] for did in d_ids],
                "query_ids": q_ids,
                "query_texts": [pack["queries"][qid] for qid in q_ids],
                "qrels": pack["qrels"],
            }
    except Exception as exc:
        pytest.skip(f"Offline local datasets unavailable: {exc}")

    rrf_ndcgs: list[float] = []
    tmm_ndcgs: list[float] = []
    rrf_tax_dense: list[float] = []
    tmm_tax_dense: list[float] = []

    for name, sp in corpora.items():
        with np.load(emb_cache / f"{name}.npz") as npz:
            dv = np.ascontiguousarray(npz["docs_f32"], dtype=np.float32)
            qv = np.ascontiguousarray(npz["queries_f32"], dtype=np.float32)
        dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
        qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-12)

        pipe = HybridRetrievalPipeline.from_corpus(
            sp["doc_texts"],
            vectors=dv,
            doc_ids=sp["doc_ids"],
            index_mode="fp32",
            use_neon=False,
            dense_weight=1.0,
            bm25_weight=0.25,
            dense_top_k=100,
            bm25_top_k=100,
        )
        d_idx, _ = pipe.search(sp["query_texts"], qv, k=10, mode="dense")
        rrf_idx, _ = pipe.search(sp["query_texts"], qv, k=10, mode="hybrid", fusion_mode="rrf")
        tmm_idx, _ = pipe.search(sp["query_texts"], qv, k=10, mode="hybrid", fusion_mode="tmm_cc")

        doc_ids_list = sp["doc_ids"]
        qrels = sp["qrels"]
        ds_rrf: list[float] = []
        ds_tmm: list[float] = []
        ds_rrf_tax: list[float] = []
        ds_tmm_tax: list[float] = []
        for qi, qid in enumerate(sp["query_ids"]):
            rel = qrels.get(qid, {})
            if not rel:
                continue
            d_n = _ndcg10([doc_ids_list[int(i)] for i in d_idx[qi] if int(i) >= 0], rel)
            r_n = _ndcg10([doc_ids_list[int(i)] for i in rrf_idx[qi] if int(i) >= 0], rel)
            t_n = _ndcg10([doc_ids_list[int(i)] for i in tmm_idx[qi] if int(i) >= 0], rel)
            ds_rrf.append(r_n)
            ds_tmm.append(t_n)
            ds_rrf_tax.append(1.0 if r_n < d_n - 1e-12 else 0.0)
            ds_tmm_tax.append(1.0 if t_n < d_n - 1e-12 else 0.0)
        rrf_ndcgs.append(float(np.mean(ds_rrf)))
        tmm_ndcgs.append(float(np.mean(ds_tmm)))
        rrf_tax_dense.append(float(np.mean(ds_rrf_tax)))
        tmm_tax_dense.append(float(np.mean(ds_tmm_tax)))

    macro_rrf = float(np.mean(rrf_ndcgs))
    macro_tmm = float(np.mean(tmm_ndcgs))
    macro_rrf_tax = float(np.mean(rrf_tax_dense))
    macro_tmm_tax = float(np.mean(tmm_tax_dense))

    assert macro_tmm - macro_rrf >= 0.005, (
        f"Expected TMM+CC to beat RRF by >= +0.5 pp macro nDCG@10 on Core-7, "
        f"got TMM={macro_tmm:.5f} vs RRF={macro_rrf:.5f}"
    )
    assert macro_tmm_tax <= macro_rrf_tax * 0.75, (
        f"Expected TMM+CC to cut TaxDense by >= 25% relative on Core-7, "
        f"got TMM={macro_tmm_tax:.4f} vs RRF={macro_rrf_tax:.4f}"
    )
