"""CPU unit tests for exact Difference-of-Convex `DC-MaxSim` negation on `.vpack v3` codecs.

Covers:
  1. Bit-exact identity (`0 ULP`) vs legacy `MaxSim` when `q_neg is None`, `neg_weight == 0.0`,
     or `q_neg` is empty (`Q- == 0`) across `gw1b_fwht` (`1b`/`4b`), `pq4d_c16`, `e8_2b`, and
     `l5_r4` (both `none` and `dg_55_75`), single-doc & ragged multi-doc, single-query & batch,
     and `.vpack v3` zero-copy `mmap` round-trips (zero format change, zero extra RAM).
  2. Exact algebraic parity `S_DC(Q+, Q-, D) == S_pos(Q+, D) - alpha * Agg_neg(Q-, D)` across
     all `.vpack v3` codecs, `neg_agg in {"sum", "mean", "max"}`, `dc_maxsim_aggregate_cpu`,
     and exact FP32 / FP16 / INT8 `score_dc_maxsim_exact_cpu` (including empty-doc `-1e30`
     sentinel preservation without cancellation).
  3. Multi-clause logical exclusion (`C2` hybrid contamination: clean `A` vs contaminated `A U B`)
     proving linear single-max subtraction fails at `0.0%` while exact `DC-MaxSim` on Stage-1
     `.vpack v3` `2b` FWHT (`e8_2b`) achieves `>= 95%` Top-1 exclusion accuracy.
  4. Negative controls, NaN/Inf guards, `allow_bitset` / `allow_ids` / `allow_mask` filtering
     (sparse & dense regimes, zero leaked disallowed docs), `top_k` / `k` edge cases, and
     clean public exports in `vpack_compressed.__all__` and `fast_shared.__all__`.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pytest

import fast_shared
import fast_shared.vpack_compressed as vc
from fast_shared.retrieval_index import pack_allow_bitset, quantize_int8_symmetric
from fast_shared.vpack_compressed import (
    VALID_DC_NEG_AGGS,
    CompressedVPackIndex,
    dc_maxsim_aggregate_cpu,
    l2_normalize_f32,
    maxsim_aggregate_cpu,
    open_vpack_v3,
    score_dc_maxsim,
    score_dc_maxsim_exact_cpu,
    search_dc_maxsim,
    validate_dc_neg_agg,
    write_vpack_v3,
)


@pytest.mark.parametrize("n_docs", [0, 63, 64, 65, 2049])
def test_packed_allow_filter_clips_tail_and_zero_fills_missing_words(n_docs) -> None:
    n_words = (n_docs + 63) // 64
    for count in (0, 1, n_words, n_words + 2):
        for dense in (False, True):
            # Include strided input, bits above the final document, and bit 63.
            storage = np.zeros(2 * count, dtype=np.uint64)
            words = storage[::2]
            if dense:
                words.fill(np.iinfo(np.uint64).max)
            elif count:
                words[-1] = np.uint64((1 << 63) | 3)
            saved = words.copy()
            bits, ids = vc._resolve_dc_allow_filter(None, None, words, n_docs)
            expected = [i for i in range(n_docs) if i // 64 < count and int(words[i // 64]) >> (i % 64) & 1]
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_array_equal(bits, pack_allow_bitset(expected, n_docs))
            np.testing.assert_array_equal(words, saved)
            assert ids.dtype == np.int32 and bits.dtype == np.uint64


def test_sparse_fp16_search_preserves_ragged_spans_and_original_ids(monkeypatch) -> None:
    rng = np.random.default_rng(650)
    lengths = np.zeros(4101, dtype=np.int32)
    lengths[[0, 5, 64, 65, 4099, 4100]] = [2, 4, 3, 1, 5, 2]
    offsets = np.r_[np.int32(0), np.cumsum(lengths, dtype=np.int32)]
    docs = rng.standard_normal((offsets[-1], 128), dtype=np.float32)
    query = rng.standard_normal((3, 2, 128), dtype=np.float32)
    index = CompressedVPackIndex.build(docs, doc_offsets=offsets, codec="gw1b_fwht", use_metal=False)
    selected = np.array([0, 4, 5, 65, 4099, 4100], dtype=np.int32)
    expected = vc._rerank_maxsim_fp16_candidates_cpu(
        l2_normalize_f32(query), index.rerank_fp16, offsets, selected
    )
    score_native = vc.fp16_maxsim_rerank_candidates_fast

    def check_spans(q, store, compact, local_ids, **kwargs):
        assert np.shares_memory(store, index.rerank_fp16)
        assert len(compact) == 2 * len(selected) + 1
        np.testing.assert_array_equal(compact[local_ids], offsets[selected])
        np.testing.assert_array_equal(compact[local_ids + 1], offsets[selected + 1])
        return score_native(q, store, compact, local_ids, **kwargs)

    monkeypatch.setattr(vc, "fp16_maxsim_rerank_candidates_fast", check_spans)
    ids, scores = index.search_maxsim(
        query, k=len(selected) + 1, rerank_top_r=16,
        allow_bitset=pack_allow_bitset(selected, len(lengths)), use_metal=False,
    )
    iter_ids, iter_scores = index.search_maxsim(
        query, k=len(selected) + 1, rerank_top_r=16,
        allow_ids=iter(selected[::-1]), use_metal=False,
    )
    np.testing.assert_array_equal(iter_ids, ids)
    np.testing.assert_array_equal(iter_scores.view(np.uint32), scores.view(np.uint32))
    for row in range(len(query)):
        order = np.lexsort((selected, -expected[row]))
        np.testing.assert_array_equal(ids[row, :-1], selected[order])
        np.testing.assert_array_equal(scores[row, :-1].view(np.uint32), expected[row, order].view(np.uint32))
    assert np.all(ids[:, -1] == -1)


@pytest.mark.parametrize("refinement", [False, True])
def test_filtered_pq4d_reuses_resident_blocks_and_preserves_ties(monkeypatch, refinement):
    rng = np.random.default_rng(517)
    lengths = np.tile(np.array([0, 1, 2, 3, 4, 5, 8, 9], dtype=np.int32), 64)
    offsets = np.r_[np.int32(0), np.cumsum(lengths, dtype=np.int32)]
    distinct = rng.standard_normal((19, 128), dtype=np.float32)
    docs = distinct[rng.integers(len(distinct), size=offsets[-1])]
    queries = rng.standard_normal((2, 4, 128), dtype=np.float32)
    queries[1] = 0
    index = CompressedVPackIndex.build(
        docs, doc_offsets=offsets, codec="pq4d_c16", pq_iters=3,
        include_rerank_fp16=refinement, use_metal=False,
    )
    eligible = np.sort(rng.choice(len(lengths), size=96, replace=False)).astype(np.int32)
    options = dict(k=10, rerank_top_r=24, allow_ids=eligible, use_metal=False)
    cold_ids, cold_scores = index.search_maxsim(queries, **options)
    assert index._pq4d_fastscan_blocks is None

    packed = index._get_pq4d_fastscan_blocks()
    native, library = vc._cpu_kernels.get_cpu_retrieval_lib()
    score = vc.pq4d_c16_score_maxsim_fastscan
    used = []

    def check_layout(*args, **kwargs):
        used.append(args[3] is packed)
        if args[3] is packed:
            np.testing.assert_array_equal(kwargs["doc_ids"], eligible)
        return score(*args, **kwargs)

    monkeypatch.setattr(vc, "pq4d_c16_score_maxsim_fastscan", check_layout)
    warm_ids, warm_scores = index.search_maxsim(queries, **options)
    assert used == [library is not None] * len(queries), native
    np.testing.assert_array_equal(warm_ids, cold_ids)
    np.testing.assert_array_equal(warm_scores.view(np.uint32), cold_scores.view(np.uint32))
    assert np.isin(warm_ids, eligible).all()


def _make_ragged_corpus(
    n_docs: int,
    dim: int,
    *,
    seed: int = 1234,
    empty_doc_idx: int | None = 3,
    min_len: int = 2,
    max_len: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lengths = [int(rng.integers(min_len, max_len + 1)) for _ in range(n_docs)]
    if empty_doc_idx is not None and 0 <= empty_doc_idx < n_docs:
        lengths[empty_doc_idx] = 0
    doc_offsets = np.zeros(n_docs + 1, dtype=np.int32)
    np.cumsum(lengths, out=doc_offsets[1:])
    n_toks = int(doc_offsets[-1])
    dc = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    raw = 0.65 * dc[None, :] + 0.60 * l2_normalize_f32(
        rng.standard_normal((n_toks, dim)).astype(np.float32)
    )
    return l2_normalize_f32(raw), doc_offsets


def _build_index(
    doc_toks: np.ndarray,
    doc_offsets: np.ndarray,
    codec: str,
    *,
    include_rerank_fp16: bool = True,
    l5_compand_mode: str = "none",
) -> CompressedVPackIndex:
    return CompressedVPackIndex.build(
        doc_toks,
        codec=codec,  # type: ignore[arg-type]
        doc_offsets=doc_offsets,
        include_rerank_fp16=include_rerank_fp16,
        pq_iters=6,
        l5_compand_mode=l5_compand_mode,  # type: ignore[arg-type]
        use_metal=False,
    )


@pytest.mark.parametrize(
    "codec,l5_cm,query_bits,fastscan",
    [
        ("gw1b_fwht", "none", None, False),
        ("gw1b_fwht", "none", 1, False),
        ("gw1b_fwht", "none", 4, False),
        ("pq4d_c16", "none", None, False),
        ("pq4d_c16", "none", None, True),
        ("e8_2b", "none", None, False),
        ("l5_r4", "none", None, False),
        ("l5_r4", "dg_55_75", None, False),
    ],
)
def test_dc_maxsim_bit_exact_identity_when_neg_omitted_or_zero_or_empty(
    codec: str,
    l5_cm: str,
    query_bits: int | None,
    fastscan: bool,
) -> None:
    dim = 128
    doc_toks, offs = _make_ragged_corpus(28, dim, seed=401, empty_doc_idx=5)
    rng = np.random.default_rng(402)
    q_pos_2d = rng.standard_normal((4, dim)).astype(np.float32) * np.float32(2.5)
    q_neg_2d = rng.standard_normal((3, dim)).astype(np.float32) * np.float32(1.7)
    q_pos_3d = rng.standard_normal((3, 4, dim)).astype(np.float32)
    q_neg_3d = rng.standard_normal((3, 2, dim)).astype(np.float32)
    q_neg_empty_2d = np.empty((0, dim), dtype=np.float32)
    q_neg_empty_3d = np.empty((3, 0, dim), dtype=np.float32)

    for include_rr in (False, True):
        idx = _build_index(
            doc_toks,
            offs,
            codec,
            include_rerank_fp16=include_rr,
            l5_compand_mode=l5_cm,
        )

        # Single query [Q+, D]
        if query_bits is None:
            ref_2d = idx.score_maxsim(q_pos_2d, use_metal=False, fastscan=fastscan)
        else:
            ref_2d = idx.score_maxsim(
                q_pos_2d, use_metal=False, query_bits=query_bits, fastscan=fastscan
            )
        assert ref_2d.shape == (28,) and ref_2d.dtype == np.float32
        assert ref_2d[5] == np.float32(-1e30)

        sc_none = idx.score_dc_maxsim(
            q_pos_2d, None, use_metal=False, query_bits=query_bits, fastscan=fastscan
        )
        sc_zero = idx.score_dc_maxsim(
            q_pos_2d,
            q_neg_2d,
            neg_weight=0.0,
            use_metal=False,
            query_bits=query_bits,
            fastscan=fastscan,
        )
        sc_empty = idx.score_dc_maxsim(
            q_pos_2d,
            q_neg_empty_2d,
            neg_weight=1.5,
            use_metal=False,
            query_bits=query_bits,
            fastscan=fastscan,
        )
        sc_fn = score_dc_maxsim(
            idx, q_pos_2d, None, use_metal=False, query_bits=query_bits, fastscan=fastscan
        )
        assert np.array_equal(sc_none, ref_2d)
        assert np.array_equal(sc_zero, ref_2d)
        assert np.array_equal(sc_empty, ref_2d)
        assert np.array_equal(sc_fn, ref_2d)

        # Batched queries [N_q, Q+, D]
        ref_3d = idx.score_maxsim(
            q_pos_3d, use_metal=False, query_bits=query_bits, fastscan=fastscan
        )
        assert ref_3d.shape == (3, 28)
        assert np.array_equal(
            idx.score_dc_maxsim(
                q_pos_3d, None, use_metal=False, query_bits=query_bits, fastscan=fastscan
            ),
            ref_3d,
        )
        assert np.array_equal(
            idx.score_dc_maxsim(
                q_pos_3d,
                q_neg_3d,
                neg_weight=0.0,
                use_metal=False,
                query_bits=query_bits,
                fastscan=fastscan,
            ),
            ref_3d,
        )
        assert np.array_equal(
            idx.score_dc_maxsim(
                q_pos_3d,
                q_neg_empty_3d,
                neg_weight=1.0,
                use_metal=False,
                query_bits=query_bits,
                fastscan=fastscan,
            ),
            ref_3d,
        )
        assert np.array_equal(
            idx.score_dc_maxsim(
                q_pos_3d,
                q_neg_empty_2d,
                neg_weight=1.0,
                use_metal=False,
                query_bits=query_bits,
                fastscan=fastscan,
            ),
            ref_3d,
        )

        # Search bit-exact identity (k=7, rerank_top_r=12)
        if not fastscan:
            ti_ref, ts_ref = idx.search_maxsim(
                q_pos_2d, k=7, rerank_top_r=12, use_metal=False, query_bits=query_bits
            )
            ti_none, ts_none = idx.search_dc_maxsim(
                q_pos_2d, None, top_k=7, rerank_top_r=12, use_metal=False, query_bits=query_bits
            )
            ti_zero, ts_zero = idx.search_dc_maxsim(
                q_pos_2d,
                q_neg_2d,
                k=7,
                neg_weight=0.0,
                rerank_top_r=12,
                use_metal=False,
                query_bits=query_bits,
            )
            ti_empty, ts_empty = search_dc_maxsim(
                idx,
                q_pos_2d,
                q_neg_empty_2d,
                top_k=7,
                neg_weight=1.0,
                rerank_top_r=12,
                use_metal=False,
                query_bits=query_bits,
            )
            assert np.array_equal(ti_none, ti_ref) and np.array_equal(ts_none, ts_ref)
            assert np.array_equal(ti_zero, ti_ref) and np.array_equal(ts_zero, ts_ref)
            assert np.array_equal(ti_empty, ti_ref) and np.array_equal(ts_empty, ts_ref)


@pytest.mark.parametrize(
    "codec,l5_cm,query_bits,fastscan",
    [
        ("gw1b_fwht", "none", 1, False),
        ("gw1b_fwht", "none", 4, False),
        ("pq4d_c16", "none", None, False),
        ("pq4d_c16", "none", None, True),
        ("e8_2b", "none", None, False),
        ("l5_r4", "none", None, False),
        ("l5_r4", "dg_55_75", None, False),
    ],
)
@pytest.mark.parametrize("neg_agg", ["sum", "mean", "max"])
def test_dc_maxsim_exact_algebraic_parity_across_all_codecs_and_aggs(
    codec: str,
    l5_cm: str,
    query_bits: int | None,
    fastscan: bool,
    neg_agg: str,
) -> None:
    dim = 128
    doc_toks, offs = _make_ragged_corpus(32, dim, seed=505, empty_doc_idx=7)
    idx = _build_index(
        doc_toks,
        offs,
        codec,
        include_rerank_fp16=False,
        l5_compand_mode=l5_cm,
    )
    rng = np.random.default_rng(506)
    q_pos = rng.standard_normal((3, 5, dim)).astype(np.float32)
    q_neg = rng.standard_normal((3, 4, dim)).astype(np.float32)
    valid = np.diff(offs) > 0
    assert not valid[7]

    s_pos = idx.score_maxsim(q_pos, use_metal=False, query_bits=query_bits, fastscan=fastscan)
    if neg_agg == "sum":
        s_neg_ref = idx.score_maxsim(
            q_neg, use_metal=False, query_bits=query_bits, fastscan=fastscan
        )
    elif neg_agg == "mean":
        s_neg_sum = idx.score_maxsim(
            q_neg, use_metal=False, query_bits=query_bits, fastscan=fastscan
        )
        s_neg_ref = s_neg_sum.copy()
        s_neg_ref[:, valid] = s_neg_sum[:, valid] / np.float32(q_neg.shape[1])
    else:
        # max_j score_maxsim(q_neg[:, j:j+1, :])
        per_tok = [
            idx.score_maxsim(
                q_neg[:, j : j + 1, :], use_metal=False, query_bits=query_bits, fastscan=fastscan
            )
            for j in range(q_neg.shape[1])
        ]
        s_neg_ref = np.max(np.stack(per_tok, axis=0), axis=0)

    for alpha in (0.25, 1.0, 2.5):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_dc = idx.score_dc_maxsim(
                q_pos,
                q_neg,
                neg_weight=alpha,
                neg_agg=neg_agg,  # type: ignore[arg-type]
                use_metal=False,
                query_bits=query_bits,
                fastscan=fastscan,
            )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not runtime_warns, f"Unexpected RuntimeWarning: {runtime_warns}"

        expected = np.full_like(s_pos, np.float32(-1e30))
        expected[:, valid] = s_pos[:, valid] - np.float32(alpha) * s_neg_ref[:, valid]
        if neg_agg in ("sum", "mean"):
            assert np.array_equal(s_dc, expected)
        else:
            # Comparing Q=4 batched FastScan/SGEMM against Q=1 single-token calls has <=1e-5 int18/GEMM rounding
            tol = 2e-5 if codec in ("pq4d_c16", "e8_2b", "l5_r4") else 1e-6
            np.testing.assert_allclose(s_dc[:, valid], expected[:, valid], rtol=tol, atol=tol)
            # Empty doc 7 must NEVER cancel `-1e30 - alpha * (-1e30)`!
            assert np.all(s_dc[:, 7] == np.float32(-1e30))

        # Opt-in kwarg on score_maxsim must be bit-identical to score_dc_maxsim
        s_via_optin = idx.score_maxsim(
            q_pos,
            q_neg=q_neg,
            neg_weight=alpha,
            neg_agg=neg_agg,  # type: ignore[arg-type]
            use_metal=False,
            query_bits=query_bits,
            fastscan=fastscan,
        )
        assert np.array_equal(s_via_optin, s_dc)

    # Verify search_dc_maxsim (Stage-1 only) matches exact descending rank of s_dc
    top_i, top_s = idx.search_dc_maxsim(
        q_pos,
        q_neg,
        top_k=8,
        neg_weight=1.0,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        use_metal=False,
        query_bits=query_bits,
    )
    assert top_i.shape == (3, 8) and top_s.shape == (3, 8)
    s_dc_search = idx.score_dc_maxsim(
        q_pos,
        q_neg,
        neg_weight=1.0,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        use_metal=False,
        query_bits=query_bits,
        fastscan=True,
        fastscan_polish_top_r=64,
    )
    all_docs = np.arange(32, dtype=np.int32)
    for qi in range(3):
        order = np.lexsort((all_docs, -s_dc_search[qi]))[:8]
        assert np.array_equal(top_i[qi], order)
        assert np.array_equal(top_s[qi], s_dc_search[qi, order])
        assert 7 not in top_i[qi].tolist()


def test_dc_maxsim_exact_fp32_fp16_int8_and_aggregate_parity() -> None:
    dim = 128
    doc_toks, offs = _make_ragged_corpus(24, dim, seed=601, empty_doc_idx=4)
    rng = np.random.default_rng(602)
    q_pos_raw = rng.standard_normal((2, 4, dim)).astype(np.float32) * np.float32(2.3)
    q_neg_raw = rng.standard_normal((2, 3, dim)).astype(np.float32) * np.float32(1.9)
    q_pos = l2_normalize_f32(q_pos_raw)
    q_neg = l2_normalize_f32(q_neg_raw)
    doc_f16 = doc_toks.astype(np.float16)
    doc_i8, doc_scales = quantize_int8_symmetric(doc_toks)
    valid = np.diff(offs) > 0

    for neg_agg in ("sum", "mean", "max"):
        sc_f32 = score_dc_maxsim_exact_cpu(
            q_pos_raw, doc_toks, offs, q_neg=q_neg_raw, neg_weight=0.75, neg_agg=neg_agg
        )
        sc_f32_nonorm = score_dc_maxsim_exact_cpu(
            q_pos,
            doc_toks,
            offs,
            q_neg=q_neg,
            neg_weight=0.75,
            neg_agg=neg_agg,
            normalize_queries=False,
        )
        assert np.array_equal(sc_f32, sc_f32_nonorm)
        sc_f16 = score_dc_maxsim_exact_cpu(
            q_pos_raw, doc_f16, offs, q_neg=q_neg_raw, neg_weight=0.75, neg_agg=neg_agg
        )
        sc_i8 = score_dc_maxsim_exact_cpu(
            q_pos_raw,
            doc_i8,
            offs,
            q_neg=q_neg_raw,
            neg_weight=0.75,
            neg_agg=neg_agg,
            doc_scales=doc_scales,
        )
        assert sc_f32.shape == (2, 24)
        assert np.all(sc_f32[:, 4] == np.float32(-1e30))
        assert np.all(sc_f16[:, 4] == np.float32(-1e30))
        assert np.all(sc_i8[:, 4] == np.float32(-1e30))

        # Exact token-level parity with dc_maxsim_aggregate_cpu
        for qi in range(2):
            pos_sims = (q_pos[qi] @ doc_toks.T).astype(np.float32)
            neg_sims = (q_neg[qi] @ doc_toks.T).astype(np.float32)
            agg_ref = dc_maxsim_aggregate_cpu(
                pos_sims, neg_sims, offs, neg_weight=0.75, neg_agg=neg_agg
            )
            assert np.array_equal(sc_f32[qi], agg_ref)

        # FP16 and INT8 match FP32 tightly on non-empty docs
        assert float(np.max(np.abs(sc_f16[:, valid] - sc_f32[:, valid]))) < 3e-3
        assert float(np.max(np.abs(sc_i8[:, valid] - sc_f32[:, valid]))) < 3e-2

        # Bit-exact identity for dc_maxsim_aggregate_cpu when neg is None / weight=0 / empty
        pos_sims0 = (q_pos[0] @ doc_toks.T).astype(np.float32)
        base_agg = maxsim_aggregate_cpu(pos_sims0, offs)
        assert np.array_equal(dc_maxsim_aggregate_cpu(pos_sims0, None, offs), base_agg)
        assert np.array_equal(
            dc_maxsim_aggregate_cpu(pos_sims0, q_neg[0] @ doc_toks.T, offs, neg_weight=0.0),
            base_agg,
        )
        assert np.array_equal(
            dc_maxsim_aggregate_cpu(
                pos_sims0, np.empty((0, doc_toks.shape[0]), dtype=np.float32), offs, neg_weight=1.0
            ),
            base_agg,
        )


def test_dc_maxsim_stage2_fp16_rerank_applies_dc_not_positive_only() -> None:
    """Verify Stage-2 FP16 rerank uses exact FP16 DC-MaxSim (does NOT undo exclusion!)."""
    dim = 128
    rng = np.random.default_rng(701)
    # Construct orthogonal topic basis: topic A (wanted), topic B (excluded), topic C (noise)
    basis = np.linalg.qr(rng.standard_normal((dim, 3)).astype(np.float32))[0]
    topic_a, topic_b, topic_c = basis[:, 0], basis[:, 1], basis[:, 2]

    # Doc 0: contaminated (stronger A + strong B)
    # Doc 1: clean (slightly weaker A, no B)
    # Docs 2..15: distractors
    docs: list[np.ndarray] = [
        l2_normalize_f32(np.stack([0.99 * topic_a + 0.14 * topic_c, 0.99 * topic_b + 0.14 * topic_c])),
        l2_normalize_f32(np.stack([0.92 * topic_a + 0.39 * topic_c, topic_c])),
    ]
    for _ in range(14):
        docs.append(l2_normalize_f32(rng.standard_normal((4, dim)).astype(np.float32)))

    offs = np.zeros(len(docs) + 1, dtype=np.int32)
    np.cumsum([d.shape[0] for d in docs], out=offs[1:])
    all_vecs = np.vstack(docs)

    idx = _build_index(all_vecs, offs, "e8_2b", include_rerank_fp16=True)
    # Positive-only search ranks Doc 0 (contaminated, higher A) above Doc 1!
    pos_ids, _ = idx.search_maxsim(topic_a[None, :], k=2, rerank_top_r=16, use_metal=False)
    assert int(pos_ids[0]) == 0

    # DC-MaxSim with FP16 rerank must rank clean Doc 1 at #0 and push contaminated Doc 0 down!
    dc_ids, dc_sc = idx.search_dc_maxsim(
        topic_a, topic_b, top_k=4, neg_weight=1.0, rerank_top_r=16, use_metal=False
    )
    assert int(dc_ids[0]) == 1
    assert int(dc_ids[1]) != 0 or float(dc_sc[0]) > float(dc_sc[1]) + 0.5

    # Exact FP16 score parity on returned top_k
    ref_fp16 = score_dc_maxsim_exact_cpu(
        topic_a.astype(np.float16).astype(np.float32),
        idx.rerank_fp16,
        offs,
        q_neg=topic_b.astype(np.float16).astype(np.float32),
        neg_weight=1.0,
        normalize_queries=False,
    )
    np.testing.assert_allclose(dc_sc, ref_fp16[dc_ids], rtol=1e-5, atol=1e-5)


def test_dc_maxsim_c2_multi_clause_exclusion_on_vpack_v3_2b_fwht_vs_linear_impossibility() -> None:
    """C2 Hybrid Contamination Benchmark (Theorem 4.2(4)):

    Given clean docs containing clause A vs hybrid contaminated docs containing A U B:
      - Linear single-max subtraction `max_d <q+ - alpha*q-, d>` MUST fail at `0.0%` clean > hybrid
        (exact algebraic impossibility: `max_{D_clean U D_excl} >= max_{D_clean}`).
      - Exact `DC-MaxSim` on existing `.vpack v3` `2b` FWHT (`e8_2b`, Stage-1 only, zero extra RAM!)
        cleanly separates `A \\ B` with `>= 95%` Top-1 exclusion accuracy!
    """
    dim = 256
    n_trials = 200
    n_topics = 40
    rng = np.random.default_rng(2026)

    # Anisotropic realistic multi-clause corpus with shared DC component + spectral decay
    dc = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.35)
    topics = l2_normalize_f32(
        0.35 * dc[None, :] + 0.90 * l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32) * eig)
    )

    all_doc_blocks: list[np.ndarray] = []
    pair_meta: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for t in range(n_trials):
        ta = t % n_topics
        tb = (t * 7 + 13) % n_topics
        if tb == ta:
            tb = (tb + 1) % n_topics
        # Query pair (q_pos about A, q_neg about B)
        q_pos = l2_normalize_f32(
            topics[ta] + np.float32(0.18) * l2_normalize_f32(rng.standard_normal((dim,)).astype(np.float32))
        )
        q_neg = l2_normalize_f32(
            topics[tb] + np.float32(0.18) * l2_normalize_f32(rng.standard_normal((dim,)).astype(np.float32))
        )
        # Clean doc: 1 clause matching A + 3 neutral background clauses (unrelated to B)
        bg_topics = [
            (ta + 3 + j * 5) % n_topics
            for j in range(3)
            if (ta + 3 + j * 5) % n_topics not in (ta, tb)
        ]
        while len(bg_topics) < 3:
            cand = int(rng.integers(0, n_topics))
            if cand not in (ta, tb):
                bg_topics.append(cand)
        clean_clauses = [
            l2_normalize_f32(
                topics[ta] + np.float32(0.22) * l2_normalize_f32(rng.standard_normal((dim,)).astype(np.float32))
            )
        ] + [
            l2_normalize_f32(
                topics[bg] + np.float32(0.25) * l2_normalize_f32(rng.standard_normal((dim,)).astype(np.float32))
            )
            for bg in bg_topics
        ]
        d_clean = np.stack(clean_clauses, axis=0)
        # Hybrid doc: exact union D_clean U D_excluded (contains BOTH clause A and forbidden clause B!)
        excl_clause = l2_normalize_f32(
            topics[tb] + np.float32(0.22) * l2_normalize_f32(rng.standard_normal((dim,)).astype(np.float32))
        )
        d_hybrid = np.vstack([d_clean, excl_clause[None, :]])

        clean_id = len(all_doc_blocks)
        all_doc_blocks.append(d_clean)
        hybrid_id = len(all_doc_blocks)
        all_doc_blocks.append(d_hybrid)
        pair_meta.append((clean_id, hybrid_id, q_pos, q_neg))

    offs = np.zeros(len(all_doc_blocks) + 1, dtype=np.int32)
    np.cumsum([blk.shape[0] for blk in all_doc_blocks], out=offs[1:])
    corpus_vecs = np.ascontiguousarray(np.vstack(all_doc_blocks), dtype=np.float32)

    # Build Stage-1-only `.vpack v3` `2b` FWHT (`e8_2b`) index — ZERO FP16 rerank, ZERO extra RAM!
    idx_e8 = _build_index(corpus_vecs, offs, "e8_2b", include_rerank_fp16=False)
    assert idx_e8.rerank_fp16 is None

    q_pos_batch = np.stack([m[2][None, :] for m in pair_meta], axis=0)  # [N_trials, 1, D]
    q_neg_batch = np.stack([m[3][None, :] for m in pair_meta], axis=0)  # [N_trials, 1, D]

    # 1) Linear single-max subtraction: S_1max(D) = max_{d in D} <q+ - alpha * q-, d>
    q_lin_diff = q_pos_batch[:, 0, :] - np.float32(1.0) * q_neg_batch[:, 0, :]
    lin_clean_wins = 0
    for ti, (c_id, h_id, _, _) in enumerate(pair_meta):
        s_c = float(np.max(corpus_vecs[offs[c_id] : offs[c_id + 1]] @ q_lin_diff[ti]))
        s_h = float(np.max(corpus_vecs[offs[h_id] : offs[h_id + 1]] @ q_lin_diff[ti]))
        # Theorem 4.2(4): s_h >= s_c ALWAYS!
        assert s_h >= s_c - 1e-6
        if s_c > s_h + 1e-6:
            lin_clean_wins += 1
    assert lin_clean_wins == 0, f"Linear single-max must be 0.0%, got {lin_clean_wins}/{n_trials}"

    # 2) Exact DC-MaxSim on `.vpack v3` `e8_2b` (2b FWHT)
    dc_scores_e8 = idx_e8.score_dc_maxsim(
        q_pos_batch, q_neg_batch, neg_weight=1.0, use_metal=False
    )
    e8_clean_beats_hybrid = 0
    e8_top1_clean_in_pair = 0
    for ti, (c_id, h_id, _, _) in enumerate(pair_meta):
        if float(dc_scores_e8[ti, c_id]) > float(dc_scores_e8[ti, h_id]):
            e8_clean_beats_hybrid += 1
        # Also verify search_dc_maxsim restricted to {c_id, h_id} via allow_bitset ranks c_id Top-1
        pair_bs = pack_allow_bitset([c_id, h_id], idx_e8.num_docs)
        top_i, _ = idx_e8.search_dc_maxsim(
            q_pos_batch[ti], q_neg_batch[ti], top_k=1, neg_weight=1.0, allow_bitset=pair_bs, use_metal=False
        )
        if int(top_i[0]) == c_id:
            e8_top1_clean_in_pair += 1

    win_rate = e8_clean_beats_hybrid / float(n_trials)
    top1_rate = e8_top1_clean_in_pair / float(n_trials)
    assert win_rate >= 0.95, f"Expected >= 95% C2 clean>hybrid on e8_2b, got {win_rate:.3%}"
    assert top1_rate >= 0.95, f"Expected >= 95% C2 Top-1 exclusion on e8_2b, got {top1_rate:.3%}"

    # Also confirm multi-clause logical OR exclusion (`neg_agg="max"`) with Q- = 3 clauses
    q_neg_multi = np.stack([topics[1], topics[2], topics[3]], axis=0)
    # Build 2 docs: clean (topic 0 + topic 5) vs contaminated (topic 0 + topic 2)
    doc_clean = l2_normalize_f32(np.stack([topics[0], topics[5]]))
    doc_dirty = l2_normalize_f32(np.stack([topics[0], topics[2]]))
    idx_or = _build_index(
        np.vstack([doc_clean, doc_dirty]),
        np.array([0, 2, 4], dtype=np.int32),
        "e8_2b",
        include_rerank_fp16=False,
    )
    sc_or = idx_or.score_dc_maxsim(
        topics[0], q_neg_multi, neg_weight=1.0, neg_agg="max", use_metal=False
    )
    assert float(sc_or[0]) > float(sc_or[1]) + 0.3


def test_dc_maxsim_vpack_v3_mmap_roundtrip_zero_format_change(tmp_path: Path) -> None:
    """Prove DC-MaxSim works seamlessly over standard `.vpack v3` mmap files with zero schema change."""
    dim = 128
    doc_toks, offs = _make_ragged_corpus(20, dim, seed=801, empty_doc_idx=2)
    rng = np.random.default_rng(802)
    q_pos = rng.standard_normal((3, dim)).astype(np.float32)
    q_neg = rng.standard_normal((2, dim)).astype(np.float32)

    idx_mem = _build_index(doc_toks, offs, "e8_2b", include_rerank_fp16=True)
    vp_path = tmp_path / "dc_test_e8_2b.vpack"
    write_vpack_v3(vp_path, idx_mem, include_rerank_fp16=True, use_metal=False)

    with open_vpack_v3(vp_path) as handle:
        assert handle.header["schemaVersion"] == "3"
        assert handle.header["codec"] == "e8_2b"
        sc_mem = idx_mem.score_dc_maxsim(q_pos, q_neg, neg_weight=0.8, use_metal=False)
        sc_mm = handle.score_dc_maxsim(q_pos, q_neg, neg_weight=0.8, use_metal=False)
        sc_fn = score_dc_maxsim(handle, q_pos, q_neg, neg_weight=0.8, use_metal=False)
        assert np.array_equal(sc_mm, sc_mem)
        assert np.array_equal(sc_fn, sc_mem)

        ti_mem, ts_mem = idx_mem.search_dc_maxsim(q_pos, q_neg, top_k=5, neg_weight=0.8, use_metal=False)
        ti_mm, ts_mm = handle.search_dc_maxsim(q_pos, q_neg, top_k=5, neg_weight=0.8, use_metal=False)
        ti_fn, ts_fn = search_dc_maxsim(handle, q_pos, q_neg, top_k=5, neg_weight=0.8, use_metal=False)
        assert np.array_equal(ti_mm, ti_mem) and np.array_equal(ts_mm, ts_mem)
        assert np.array_equal(ti_fn, ti_mem) and np.array_equal(ts_fn, ts_mem)

    # Closed handle raises cleanly
    with pytest.raises(ValueError, match="closed"):
        handle.score_dc_maxsim(q_pos, q_neg, use_metal=False)
    with pytest.raises(ValueError, match="closed"):
        handle.search_dc_maxsim(q_pos, q_neg, top_k=5, use_metal=False)
    with pytest.raises(ValueError, match="closed"):
        score_dc_maxsim(handle, q_pos, q_neg, use_metal=False)


@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"])
def test_dc_maxsim_allow_bitset_sparse_and_dense_filtering(codec: str) -> None:
    """Test allow_bitset, allow_ids, and allow_mask in both sparse (<=512) and dense (>512) regimes."""
    dim = 128
    # Use 640 docs so dense filter (n_allowed=540 > 512 and > 25%) exercises the dense path too!
    doc_toks, offs = _make_ragged_corpus(640, dim, seed=901, empty_doc_idx=11, min_len=1, max_len=2)
    idx = _build_index(doc_toks, offs, codec, include_rerank_fp16=(codec == "e8_2b"))
    rng = np.random.default_rng(902)
    q_pos = rng.standard_normal((2, dim)).astype(np.float32)
    q_neg = rng.standard_normal((2, dim)).astype(np.float32)

    full_scores = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, use_metal=False)

    # 1) Sparse allow_bitset (17 allowed docs including empty doc 11)
    sparse_ids = sorted({0, 3, 11, 25, 42, 77, 100, 199, 256, 333, 411, 500, 555, 600, 610, 630, 639})
    sparse_bs = pack_allow_bitset(sparse_ids, 640)
    sparse_mask = np.zeros(640, dtype=np.bool_)
    sparse_mask[sparse_ids] = True

    sc_bs = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, allow_bitset=sparse_bs, use_metal=False)
    sc_ids = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, allow_ids=sparse_ids, use_metal=False)
    sc_msk = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, allow_mask=sparse_mask, use_metal=False)
    assert np.array_equal(sc_bs, sc_ids)
    assert np.array_equal(sc_bs, sc_msk)
    # pq4d_c16 fastscan=True uses 8-bit LUT on unpolished docs (> polish_top_r=64); exact parity verified below with fastscan=False
    tol_sp = 2e-2 if codec == "pq4d_c16" else 1e-5
    np.testing.assert_allclose(sc_bs[sparse_ids], full_scores[sparse_ids], rtol=tol_sp, atol=tol_sp)
    if codec == "pq4d_c16":
        full_exact = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, fastscan=False, use_metal=False)
        sc_bs_exact = idx.score_dc_maxsim(
            q_pos, q_neg, neg_weight=0.9, allow_bitset=sparse_bs, fastscan=False, use_metal=False
        )
        np.testing.assert_allclose(sc_bs_exact[sparse_ids], full_exact[sparse_ids], rtol=1e-5, atol=1e-5)
    assert np.all(sc_bs[~sparse_mask] == np.float32(-1e30))
    assert sc_bs[11] == np.float32(-1e30)

    ti_sp, ts_sp = idx.search_dc_maxsim(
        q_pos, q_neg, top_k=10, neg_weight=0.9, allow_bitset=sparse_bs, use_metal=False
    )
    assert set(ti_sp.tolist()).issubset(set(sparse_ids))
    assert 11 not in ti_sp.tolist()  # empty doc ranks below all 16 non-empty allowed docs
    # Exact Top-K ID & score parity for sparse filter
    sp_arr = np.asarray(sparse_ids, dtype=np.int32)
    if idx.rerank_fp16 is None:
        exp_sp_sc = idx.score_dc_maxsim(
            q_pos,
            q_neg,
            neg_weight=0.9,
            allow_bitset=sparse_bs,
            fastscan=True,
            fastscan_polish_top_r=64,
            use_metal=False,
        )
        exp_sp_order = sp_arr[np.lexsort((sp_arr, -exp_sp_sc[sp_arr]))[:10]]
        assert np.array_equal(ti_sp, exp_sp_order)
        assert np.array_equal(ts_sp, exp_sp_sc[exp_sp_order])
    else:
        q_pos_f16 = l2_normalize_f32(q_pos).astype(np.float16).astype(np.float32)
        q_neg_f16 = l2_normalize_f32(q_neg).astype(np.float16).astype(np.float32)
        ref_fp16 = score_dc_maxsim_exact_cpu(
            q_pos_f16,
            idx.rerank_fp16,
            offs,
            q_neg=q_neg_f16,
            neg_weight=0.9,
            normalize_queries=False,
            allow_bitset=sparse_bs,
        )
        exp_sp_order = sp_arr[np.lexsort((sp_arr, -ref_fp16[sp_arr]))[:10]]
        assert np.array_equal(ti_sp, exp_sp_order)
        np.testing.assert_allclose(ts_sp, ref_fp16[exp_sp_order], rtol=1e-5, atol=1e-5)

    # 2) Dense allow_bitset (540 allowed docs > 512 and > 25% of 640)
    dense_mask = np.ones(640, dtype=np.bool_)
    dense_mask[::6] = False  # disallow ~107 docs -> ~533 allowed (> 512!)
    dense_bs = pack_allow_bitset(dense_mask, 640)
    sc_dn = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, allow_bitset=dense_bs, use_metal=False)
    np.testing.assert_allclose(sc_dn[dense_mask], full_scores[dense_mask], rtol=tol_sp, atol=tol_sp)
    if codec == "pq4d_c16":
        sc_dn_exact = idx.score_dc_maxsim(
            q_pos, q_neg, neg_weight=0.9, allow_bitset=dense_bs, fastscan=False, use_metal=False
        )
        np.testing.assert_allclose(sc_dn_exact[dense_mask], full_exact[dense_mask], rtol=1e-5, atol=1e-5)
    assert np.all(sc_dn[~dense_mask] == np.float32(-1e30))

    ti_dn, ts_dn = idx.search_dc_maxsim(
        q_pos, q_neg, top_k=12, neg_weight=0.9, allow_bitset=dense_bs, use_metal=False
    )
    allowed_dense_arr = np.flatnonzero(dense_mask).astype(np.int32)
    allowed_dense_set = set(allowed_dense_arr.tolist())
    assert set(ti_dn.tolist()).issubset(allowed_dense_set)
    assert 11 not in ti_dn.tolist()
    assert np.all(np.isfinite(ts_dn))
    if idx.rerank_fp16 is None:
        exp_dn_sc = idx.score_dc_maxsim(
            q_pos,
            q_neg,
            neg_weight=0.9,
            allow_bitset=dense_bs,
            fastscan=True,
            fastscan_polish_top_r=64,
            use_metal=False,
        )
        exp_dn_order = allowed_dense_arr[np.lexsort((allowed_dense_arr, -exp_dn_sc[allowed_dense_arr]))[:12]]
        assert np.array_equal(ti_dn, exp_dn_order)
        assert np.array_equal(ts_dn, exp_dn_sc[exp_dn_order])
    else:
        q_pos_f16 = l2_normalize_f32(q_pos).astype(np.float16).astype(np.float32)
        q_neg_f16 = l2_normalize_f32(q_neg).astype(np.float16).astype(np.float32)
        ref_dn_fp16 = score_dc_maxsim_exact_cpu(
            q_pos_f16,
            idx.rerank_fp16,
            offs,
            q_neg=q_neg_f16,
            neg_weight=0.9,
            normalize_queries=False,
            allow_bitset=dense_bs,
        )
        np.testing.assert_allclose(ts_dn, ref_dn_fp16[ti_dn], rtol=1e-5, atol=1e-5)
        assert np.all(np.diff(ts_dn) <= 1e-6)

    # 3) Empty allow_bitset (0 allowed docs)
    empty_bs = pack_allow_bitset([], 640)
    sc_z = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.9, allow_bitset=empty_bs, use_metal=False)
    assert np.all(sc_z == np.float32(-1e30))
    ti_z, ts_z = idx.search_dc_maxsim(
        q_pos, q_neg, top_k=5, neg_weight=0.9, allow_bitset=empty_bs, use_metal=False
    )
    assert np.all(ti_z == -1) and np.all(ts_z == np.float32(-1e30))


def test_dc_maxsim_single_doc_vs_multi_doc_and_edge_shapes() -> None:
    dim = 128
    rng = np.random.default_rng(1001)
    # Single-doc corpus (n_docs == 1)
    toks_1doc = l2_normalize_f32(rng.standard_normal((5, dim)).astype(np.float32))
    offs_1doc = np.array([0, 5], dtype=np.int32)
    idx_1doc = _build_index(toks_1doc, offs_1doc, "e8_2b", include_rerank_fp16=True)

    q_pos_1d = rng.standard_normal((dim,)).astype(np.float32)
    q_neg_1d = rng.standard_normal((dim,)).astype(np.float32)
    sc_1d = idx_1doc.score_dc_maxsim(q_pos_1d, q_neg_1d, neg_weight=0.5, use_metal=False)
    sc_2d = idx_1doc.score_dc_maxsim(
        q_pos_1d[None, :], q_neg_1d[None, :], neg_weight=0.5, use_metal=False
    )
    assert sc_1d.shape == (1,) and np.array_equal(sc_1d, sc_2d)

    # Single-doc exact reference with doc_offsets=None
    ex_1doc = score_dc_maxsim_exact_cpu(q_pos_1d, toks_1doc, None, q_neg=q_neg_1d, neg_weight=0.5)
    assert ex_1doc.shape == (1,)

    # top_k > n_docs pads remaining slots cleanly with (-1, -1e30)
    ti_pad, ts_pad = idx_1doc.search_dc_maxsim(q_pos_1d, q_neg_1d, top_k=4, use_metal=False)
    assert ti_pad.shape == (4,) and ts_pad.shape == (4,)
    assert int(ti_pad[0]) == 0 and np.isfinite(ts_pad[0])
    assert np.all(ti_pad[1:] == -1) and np.all(ts_pad[1:] == np.float32(-1e30))

    # Empty q_pos (Q+ == 0) with non-empty q_neg -> -alpha * S_neg
    q_pos_empty = np.empty((0, dim), dtype=np.float32)
    sc_only_neg = idx_1doc.score_dc_maxsim(
        q_pos_empty, q_neg_1d[None, :], neg_weight=0.5, use_metal=False
    )
    s_neg = idx_1doc.score_maxsim(q_neg_1d[None, :], use_metal=False)
    np.testing.assert_allclose(sc_only_neg, -np.float32(0.5) * s_neg, rtol=1e-6, atol=1e-6)

    # Empty query batch (N_q == 0)
    q_batch_empty = np.empty((0, 2, dim), dtype=np.float32)
    q_neg_batch_empty = np.empty((0, 1, dim), dtype=np.float32)
    sc_eb = idx_1doc.score_dc_maxsim(q_batch_empty, q_neg_batch_empty, use_metal=False)
    assert sc_eb.shape == (0, 1)
    ti_eb, ts_eb = idx_1doc.search_dc_maxsim(q_batch_empty, q_neg_batch_empty, top_k=3, use_metal=False)
    assert ti_eb.shape == (0, 3) and ts_eb.shape == (0, 3)

    # Empty index (N_vecs == 0, n_docs == 0) & all-empty-docs index (N_vecs == 0, n_docs == 3)
    idx_empty = _build_index(
        np.empty((0, dim), dtype=np.float32), np.array([0], dtype=np.int32), "e8_2b"
    )
    assert idx_empty.score_dc_maxsim(q_pos_1d, q_neg_1d, use_metal=False).shape == (0,)
    ti_0, ts_0 = idx_empty.search_dc_maxsim(q_pos_1d, q_neg_1d, top_k=2, use_metal=False)
    assert np.all(ti_0 == -1) and np.all(ts_0 == np.float32(-1e30))

    idx_all_empty_docs = _build_index(
        np.empty((0, dim), dtype=np.float32), np.array([0, 0, 0, 0], dtype=np.int32), "e8_2b"
    )
    sc_aed = idx_all_empty_docs.score_dc_maxsim(q_pos_1d, q_neg_1d, use_metal=False)
    assert sc_aed.shape == (3,) and np.all(sc_aed == np.float32(-1e30))
    # Unfiltered and filtered search on all-empty docs must return consistent (-1, -1e30)
    ti_aed_u, ts_aed_u = idx_all_empty_docs.search_dc_maxsim(q_pos_1d, q_neg_1d, top_k=2, use_metal=False)
    ti_aed_f, ts_aed_f = idx_all_empty_docs.search_dc_maxsim(
        q_pos_1d, q_neg_1d, top_k=2, allow_ids=[0, 1, 2], use_metal=False
    )
    assert np.all(ti_aed_u == -1) and np.all(ts_aed_u == np.float32(-1e30))
    assert np.array_equal(ti_aed_u, ti_aed_f) and np.array_equal(ts_aed_u, ts_aed_f)


def test_dc_maxsim_pq4d_sparse_fastscan_and_unpolished_parity() -> None:
    """Exercise `_score_dc_maxsim_sparse_subset` PQ4D FastScan (`total_sub_toks >= 128`) AND unpolished docs (`n_docs > polish_top_r`)."""
    dim = 128
    # 96 docs x 4..6 tokens => ~480 tokens; sparse subset of 40 docs has >= 160 tokens (>= 128)!
    doc_toks, offs = _make_ragged_corpus(96, dim, seed=1201, empty_doc_idx=9, min_len=4, max_len=6)
    idx = _build_index(doc_toks, offs, "pq4d_c16", include_rerank_fp16=False)
    rng = np.random.default_rng(1202)
    q_pos = rng.standard_normal((3, dim)).astype(np.float32)
    q_neg = rng.standard_normal((3, dim)).astype(np.float32)

    sparse_ids = sorted(set(range(0, 40)))  # 40 <= 512 (sparse!), includes empty doc 9, >= 150 tokens!
    sparse_bs = pack_allow_bitset(sparse_ids, 96)
    valid_all = np.diff(offs) > 0

    for neg_agg in ("sum", "mean", "max"):
        # Unpolished full-corpus fastscan (`polish_top_r=16 < 96 docs`)
        sc_fs = idx.score_dc_maxsim(
            q_pos,
            q_neg,
            neg_weight=0.8,
            neg_agg=neg_agg,  # type: ignore[arg-type]
            fastscan=True,
            fastscan_polish_top_r=16,
            use_metal=False,
        )
        s_pos_fs = idx.score_maxsim(q_pos, fastscan=True, fastscan_polish_top_r=16, use_metal=False)
        if neg_agg == "sum":
            s_neg_fs = idx.score_maxsim(q_neg, fastscan=True, fastscan_polish_top_r=16, use_metal=False)
        elif neg_agg == "mean":
            s_neg_fs = idx.score_maxsim(q_neg, fastscan=True, fastscan_polish_top_r=16, use_metal=False)
            s_neg_fs = np.where(valid_all, s_neg_fs / np.float32(q_neg.shape[0]), np.float32(-1e30))
        else:
            s_neg_fs = np.max(
                np.stack(
                    [
                        idx.score_maxsim(
                            q_neg[j : j + 1], fastscan=True, fastscan_polish_top_r=16, use_metal=False
                        )
                        for j in range(q_neg.shape[0])
                    ],
                    axis=0,
                ),
                axis=0,
            )
        exp_fs = np.where(valid_all, s_pos_fs - np.float32(0.8) * s_neg_fs, np.float32(-1e30))
        if neg_agg in ("sum", "mean"):
            assert np.array_equal(sc_fs, exp_fs)
        else:
            # Pure unpolished FastScan (polish_top_r=0) has exact algebraic parity across all docs,
            # while partial polish_top_r=16 polishes top-16 of fused agg="max" (not per-token top-16),
            # matching exact FP32 on the top-16 neg docs and staying within 6-bit FastScan quantization floor elsewhere.
            sc_fs0 = idx.score_dc_maxsim(
                q_pos, q_neg, neg_weight=0.8, neg_agg="max",
                fastscan=True, fastscan_polish_top_r=0, use_metal=False,
            )
            s_pos_fs0 = idx.score_maxsim(q_pos, fastscan=True, fastscan_polish_top_r=0, use_metal=False)
            s_neg_fs0 = np.max(
                np.stack(
                    [idx.score_maxsim(q_neg[j : j + 1], fastscan=True, fastscan_polish_top_r=0, use_metal=False) for j in range(q_neg.shape[0])],
                    axis=0,
                ),
                axis=0,
            )
            exp_fs0 = np.where(valid_all, s_pos_fs0 - np.float32(0.8) * s_neg_fs0, np.float32(-1e30))
            np.testing.assert_allclose(sc_fs0[valid_all], exp_fs0[valid_all], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sc_fs[valid_all], exp_fs[valid_all], rtol=1e-2, atol=1e-2)
        assert sc_fs[9] == np.float32(-1e30)

        # Sparse PQ4D FastScan path (`total_sub_toks >= 128`, `fastscan=True`, `polish_top_r=64 >= 40`)
        sc_sp_fs = idx.score_dc_maxsim(
            q_pos,
            q_neg,
            neg_weight=0.8,
            neg_agg=neg_agg,  # type: ignore[arg-type]
            allow_bitset=sparse_bs,
            fastscan=True,
            fastscan_polish_top_r=64,
            use_metal=False,
        )
        sc_sp_exact = idx.score_dc_maxsim(
            q_pos,
            q_neg,
            neg_weight=0.8,
            neg_agg=neg_agg,  # type: ignore[arg-type]
            allow_bitset=sparse_bs,
            fastscan=False,
            use_metal=False,
        )
        sp_valid = [d for d in sparse_ids if d != 9]
        np.testing.assert_allclose(sc_sp_fs[sp_valid], sc_sp_exact[sp_valid], rtol=1e-4, atol=1e-4)
        assert sc_sp_fs[9] == np.float32(-1e30)
        assert np.all(sc_sp_fs[40:] == np.float32(-1e30))


@pytest.mark.parametrize("neg_agg", ["sum", "mean", "max"])
def test_dc_maxsim_stage2_fp16_rerank_all_aggs_full_sparse_and_empty_qpos(neg_agg: str) -> None:
    """Verify Stage-2 FP16 rerank (both full rerank loop and sparse FP16 fast path) for sum/mean/max and Q+==0."""
    dim = 128
    doc_toks, offs = _make_ragged_corpus(36, dim, seed=1301, empty_doc_idx=6)
    idx = _build_index(doc_toks, offs, "e8_2b", include_rerank_fp16=True)
    assert idx.rerank_fp16 is not None
    rng = np.random.default_rng(1302)
    q_pos = rng.standard_normal((3, dim)).astype(np.float32)
    q_neg = rng.standard_normal((3, dim)).astype(np.float32)
    q_pos_f16 = l2_normalize_f32(q_pos).astype(np.float16).astype(np.float32)
    q_neg_f16 = l2_normalize_f32(q_neg).astype(np.float16).astype(np.float32)

    # 1) Full Stage-2 FP16 rerank (`rerank_top_r=36` covers all docs -> must match exact FP16 DC-MaxSim!)
    ref_full = score_dc_maxsim_exact_cpu(
        q_pos_f16,
        idx.rerank_fp16,
        offs,
        q_neg=q_neg_f16,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        normalize_queries=False,
    )
    ti_full, ts_full = idx.search_dc_maxsim(
        q_pos,
        q_neg,
        top_k=8,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        rerank_top_r=36,
        use_metal=False,
    )
    all_docs = np.arange(36, dtype=np.int32)
    exp_order = np.lexsort((all_docs, -ref_full))[:8]
    assert np.array_equal(ti_full, exp_order)
    np.testing.assert_allclose(ts_full, ref_full[exp_order], rtol=1e-5, atol=1e-5)

    # 2) Opt-in `search_maxsim` delegation must be bit-identical to `search_dc_maxsim`
    ti_opt, ts_opt = idx.search_maxsim(
        q_pos,
        k=8,
        q_neg=q_neg,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        rerank_top_r=36,
        use_metal=False,
    )
    assert np.array_equal(ti_opt, ti_full) and np.array_equal(ts_opt, ts_full)

    # 3) Sparse FP16 fast path (`n_allowed=12`, `rerank_top_r=32 >= 12`, includes empty doc 6)
    sp_ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    sp_bs = pack_allow_bitset(sp_ids, 36)
    ti_sp, ts_sp = idx.search_maxsim(
        q_pos,
        k=6,
        q_neg=q_neg,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        rerank_top_r=32,
        allow_bitset=sp_bs,
        use_metal=False,
    )
    sp_arr = np.asarray(sp_ids, dtype=np.int32)
    exp_sp = sp_arr[np.lexsort((sp_arr, -ref_full[sp_arr]))[:6]]
    assert np.array_equal(ti_sp, exp_sp)
    np.testing.assert_allclose(ts_sp, ref_full[exp_sp], rtol=1e-5, atol=1e-5)

    # 4) Sparse FP16 fast path with empty q_pos (`Q+ == 0`) -> ranks by `-alpha * Agg_neg(q_neg)`
    q_pos_empty = np.empty((0, dim), dtype=np.float32)
    ti_q0, ts_q0 = idx.search_dc_maxsim(
        q_pos_empty,
        q_neg,
        top_k=5,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        rerank_top_r=32,
        allow_bitset=sp_bs,
        use_metal=False,
    )
    ref_q0 = score_dc_maxsim_exact_cpu(
        q_pos_empty,
        idx.rerank_fp16,
        offs,
        q_neg=q_neg_f16,
        neg_weight=0.7,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        normalize_queries=False,
        allow_bitset=sp_bs,
    )
    exp_q0 = sp_arr[np.lexsort((sp_arr, -ref_q0[sp_arr]))[:5]]
    assert np.array_equal(ti_q0, exp_q0)
    np.testing.assert_allclose(ts_q0, ref_q0[exp_q0], rtol=1e-5, atol=1e-5)


def test_dc_maxsim_exact_cpu_filtering_multichunk_and_overflow_guards() -> None:
    """Test `score_dc_maxsim_exact_cpu` allow filtering, multi-chunk boundary, and float32 overflow guards."""
    # 1) Allow filtering (allow_bitset, allow_ids, allow_mask) + empty allow set
    dim = 128
    doc_toks, offs = _make_ragged_corpus(20, dim, seed=1401, empty_doc_idx=3)
    rng = np.random.default_rng(1402)
    q_pos = rng.standard_normal((2, dim)).astype(np.float32)
    q_neg = rng.standard_normal((2, dim)).astype(np.float32)
    full = score_dc_maxsim_exact_cpu(q_pos, doc_toks, offs, q_neg=q_neg, neg_weight=0.6)

    allow_list = [1, 3, 5, 10, 17]
    allow_bs = pack_allow_bitset(allow_list, 20)
    allow_mask = np.zeros(20, dtype=np.bool_)
    allow_mask[allow_list] = True
    f_bs = score_dc_maxsim_exact_cpu(
        q_pos, doc_toks, offs, q_neg=q_neg, neg_weight=0.6, allow_bitset=allow_bs
    )
    f_ids = score_dc_maxsim_exact_cpu(
        q_pos, doc_toks, offs, q_neg=q_neg, neg_weight=0.6, allow_ids=allow_list
    )
    f_msk = score_dc_maxsim_exact_cpu(
        q_pos, doc_toks, offs, q_neg=q_neg, neg_weight=0.6, allow_mask=allow_mask
    )
    assert np.array_equal(f_bs, f_ids) and np.array_equal(f_bs, f_msk)
    np.testing.assert_allclose(f_bs[allow_list], full[allow_list], rtol=1e-6, atol=1e-6)
    assert np.all(f_bs[~allow_mask] == np.float32(-1e30))
    assert f_bs[3] == np.float32(-1e30)
    assert np.all(
        score_dc_maxsim_exact_cpu(
            q_pos, doc_toks, offs, q_neg=q_neg, allow_bitset=pack_allow_bitset([], 20)
        )
        == np.float32(-1e30)
    )

    # 2) Multi-chunk boundary (at dim=2048, chunk_toks = 16 MiB / 8 KiB = 2048 tokens; use 2200 tokens -> 2 chunks!)
    dim_hi = 2048
    n_docs_mc = 550
    offs_mc = np.arange(0, (n_docs_mc + 1) * 4, 4, dtype=np.int32)
    toks_mc = l2_normalize_f32(rng.standard_normal((n_docs_mc * 4, dim_hi)).astype(np.float32))
    qp_hi = l2_normalize_f32(rng.standard_normal((2, dim_hi)).astype(np.float32))
    qn_hi = l2_normalize_f32(rng.standard_normal((2, dim_hi)).astype(np.float32))
    sc_mc = score_dc_maxsim_exact_cpu(
        qp_hi, toks_mc, offs_mc, q_neg=qn_hi, neg_weight=0.5, normalize_queries=False
    )
    # Spot-check docs spanning before, across, and after chunk boundary (doc 511 -> 512 -> 549)
    for d in (0, 511, 512, 513, 549):
        sub = toks_mc[offs_mc[d] : offs_mc[d + 1]]
        exp_d = float(np.sum(np.max(qp_hi @ sub.T, axis=1))) - 0.5 * float(
            np.sum(np.max(qn_hi @ sub.T, axis=1))
        )
        assert abs(float(sc_mc[d]) - exp_d) < 1e-5

    # 3) float64 > float32.max and int8 scale overflow guards (no silent NaN/Inf!)
    with pytest.raises(ValueError, match="overflow"):
        score_dc_maxsim_exact_cpu(q_pos, np.full((4, dim), 1e40, dtype=np.float64))
    with pytest.raises(ValueError, match="non-finite|overflow"):
        score_dc_maxsim_exact_cpu(
            q_pos,
            np.full((4, dim), 100, dtype=np.int8),
            doc_scales=np.full((4,), 1e38, dtype=np.float32),
        )


def test_dc_maxsim_negative_controls_validation_and_nan_guards() -> None:
    dim = 128
    doc_toks, offs = _make_ragged_corpus(10, dim, seed=1101, empty_doc_idx=None)
    idx = _build_index(doc_toks, offs, "e8_2b", include_rerank_fp16=True)
    rng = np.random.default_rng(1102)
    q_pos = rng.standard_normal((2, dim)).astype(np.float32)
    q_neg = rng.standard_normal((2, dim)).astype(np.float32)

    # Invalid neg_weight (< 0, NaN, ±Inf, bool, float32 overflow, complex, ndarray)
    for bad_w in (
        -1.0,
        -1e-7,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        1e40,
        "1.0",
        1 + 0j,
        np.array([1.0, 2.0]),
    ):
        with pytest.raises(ValueError, match="neg_weight"):
            idx.score_dc_maxsim(q_pos, q_neg, neg_weight=bad_w, use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="neg_weight"):
            idx.search_dc_maxsim(q_pos, q_neg, top_k=3, neg_weight=bad_w, use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="neg_weight"):
            idx.score_maxsim(q_pos, neg_weight=bad_w, use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="neg_weight"):
            idx.search_maxsim(q_pos, k=3, neg_weight=bad_w, use_metal=False)  # type: ignore[arg-type]

    # Invalid neg_agg (including non-str array)
    for bad_agg in ("min", "avg", "", 1, np.array(["sum", "mean"])):
        with pytest.raises(ValueError, match="neg_agg"):
            validate_dc_neg_agg(bad_agg)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="neg_agg"):
            idx.score_dc_maxsim(q_pos, q_neg, neg_agg=bad_agg, use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="neg_agg"):
            idx.search_maxsim(q_pos, k=3, neg_agg=bad_agg, use_metal=False)  # type: ignore[arg-type]

    # Invalid query_bits
    for bad_qb in (0, 2, 8, True, False, "4"):
        with pytest.raises(ValueError, match="query_bits"):
            idx.score_dc_maxsim(q_pos, q_neg, query_bits=bad_qb, use_metal=False)  # type: ignore[arg-type]

    # Invalid k / top_k
    for bad_k in (0, -2, True, False):
        with pytest.raises(ValueError, match="k/top_k"):
            idx.search_dc_maxsim(q_pos, q_neg, top_k=bad_k, use_metal=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most one"):
        idx.search_dc_maxsim(q_pos, q_neg, k=3, top_k=5, use_metal=False)

    # Shape mismatches
    with pytest.raises(ValueError):
        idx.score_dc_maxsim(rng.standard_normal((2, dim + 1)).astype(np.float32), q_neg, use_metal=False)
    with pytest.raises(ValueError):
        idx.score_dc_maxsim(q_pos, rng.standard_normal((2, dim - 1)).astype(np.float32), use_metal=False)
    with pytest.raises(ValueError):
        idx.score_dc_maxsim(q_pos, q_neg[None, :, :], use_metal=False)  # 3D q_neg with 2D q_pos
    with pytest.raises(ValueError):
        idx.score_dc_maxsim(q_pos[None, :, :], q_neg, use_metal=False)  # 2D non-empty q_neg with 3D q_pos
    with pytest.raises(ValueError):
        idx.score_dc_maxsim(
            np.repeat(q_pos[None, :, :], 3, axis=0),
            np.repeat(q_neg[None, :, :], 2, axis=0),
            use_metal=False,
        )  # mismatched batch N_q

    # NaN / ±Inf guards on q_pos AND q_neg (even when neg_weight == 0.0!)
    for bad_val in (np.nan, np.inf, -np.inf):
        qp_bad = q_pos.copy()
        qp_bad[0, 5] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            idx.score_dc_maxsim(qp_bad, q_neg, use_metal=False)
        with pytest.raises(ValueError, match="non-finite"):
            idx.search_dc_maxsim(qp_bad, q_neg, top_k=3, use_metal=False)

        qn_bad = q_neg.copy()
        qn_bad[1, 7] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            idx.score_dc_maxsim(q_pos, qn_bad, neg_weight=1.0, use_metal=False)
        with pytest.raises(ValueError, match="non-finite"):
            idx.score_dc_maxsim(q_pos, qn_bad, neg_weight=0.0, use_metal=False)
        with pytest.raises(ValueError, match="non-finite"):
            score_dc_maxsim_exact_cpu(q_pos, doc_toks, offs, q_neg=qn_bad, neg_weight=0.0)

    # Conflicting allow filters
    bs = pack_allow_bitset([0, 1, 2], 10)
    with pytest.raises(ValueError, match="at most one"):
        idx.score_dc_maxsim(q_pos, q_neg, allow_ids=[0, 1], allow_bitset=bs, use_metal=False)

    # Dense index without doc_offsets
    idx_dense = CompressedVPackIndex.build(doc_toks, codec="e8_2b", use_metal=False)
    with pytest.raises(ValueError, match="doc_offsets"):
        idx_dense.score_dc_maxsim(q_pos, q_neg, use_metal=False)
    # Passing explicit doc_offsets on a Dense index works!
    sc_explicit = idx_dense.score_dc_maxsim(q_pos, q_neg, doc_offsets=offs, use_metal=False)
    assert sc_explicit.shape == (10,)

    # Exact scorer INT8 scale validation
    doc_i8, doc_scales = quantize_int8_symmetric(doc_toks)
    with pytest.raises(ValueError, match="doc_scales"):
        score_dc_maxsim_exact_cpu(q_pos, doc_i8, offs, q_neg=q_neg)
    with pytest.raises(ValueError, match="doc_scales"):
        score_dc_maxsim_exact_cpu(q_pos, doc_toks, offs, q_neg=q_neg, doc_scales=doc_scales)

    # Released views guard
    idx_tmp = _build_index(doc_toks, offs, "e8_2b")
    idx_tmp.release_views()
    with pytest.raises(ValueError, match="released"):
        idx_tmp.score_dc_maxsim(q_pos, q_neg, use_metal=False)

    # Signed int64 doc_offsets overflow must NOT bypass monotonicity validation!
    idx_empty = _build_index(np.empty((0, dim), dtype=np.float32), np.array([0], dtype=np.int32), "e8_2b")
    bad_i64_offs = np.array([0, (1 << 62) + 1, -(1 << 62), 0], dtype=np.int64)
    with pytest.raises(ValueError, match="doc_offsets"):
        idx_empty.score_dc_maxsim(q_pos, q_neg, doc_offsets=bad_i64_offs, use_metal=False)

    # Invalid rerank_top_r & rerank_fp16 shape/dtype
    for bad_r in (-1, True, False):
        with pytest.raises(ValueError, match="rerank_top_r"):
            idx.search_dc_maxsim(q_pos, q_neg, top_k=3, rerank_top_r=bad_r, use_metal=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rerank_fp16"):
        idx.search_dc_maxsim(
            q_pos, q_neg, top_k=3, rerank_fp16=np.zeros((2, dim), dtype=np.float16), use_metal=False
        )
    with pytest.raises(ValueError, match="rerank_fp16"):
        idx.search_dc_maxsim(
            q_pos,
            q_neg,
            top_k=3,
            rerank_fp16=np.zeros((idx.num_vectors, dim), dtype=np.int32),
            use_metal=False,
        )

    # Malformed allow_bitset dtype/shape & boolean allow_bitset path
    with pytest.raises(ValueError, match="allow_bitset"):
        idx.score_dc_maxsim(
            q_pos, q_neg, allow_bitset=np.array([1, 2], dtype=np.int32), use_metal=False
        )
    bool_bs = np.array([True, False] * 5, dtype=np.bool_)
    sc_bool_bs = idx.score_dc_maxsim(q_pos, q_neg, allow_bitset=bool_bs, use_metal=False)
    sc_mask = idx.score_dc_maxsim(q_pos, q_neg, allow_mask=bool_bs, use_metal=False)
    assert np.array_equal(sc_bool_bs, sc_mask)

    # dc_maxsim_aggregate_cpu negative controls (bool, NaN, mismatched N_toks)
    pos_ts = np.ones((2, int(offs[-1])), dtype=np.float32)
    with pytest.raises(ValueError, match="numeric"):
        dc_maxsim_aggregate_cpu(np.ones((2, int(offs[-1])), dtype=np.bool_), None, offs)
    with pytest.raises(ValueError, match="numeric"):
        dc_maxsim_aggregate_cpu(pos_ts, np.ones((2, int(offs[-1])), dtype=np.bool_), offs)
    pos_nan = pos_ts.copy()
    pos_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        dc_maxsim_aggregate_cpu(pos_nan, None, offs)
    with pytest.raises(ValueError, match="neg_token_scores"):
        dc_maxsim_aggregate_cpu(pos_ts, np.ones((2, int(offs[-1]) + 1), dtype=np.float32), offs)

    # Verify zero-copy self.doc_offsets_i32 identity preserved by _validate_doc_offsets
    assert vc._validate_doc_offsets(idx.doc_offsets_i32, idx.num_vectors) is idx.doc_offsets_i32


def test_dc_maxsim_public_exports() -> None:
    expected = {
        "DCNegAgg",
        "VALID_DC_NEG_AGGS",
        "dc_maxsim_aggregate_cpu",
        "score_dc_maxsim",
        "score_dc_maxsim_exact_cpu",
        "search_dc_maxsim",
        "validate_dc_neg_agg",
    }
    assert VALID_DC_NEG_AGGS == frozenset({"sum", "mean", "max"})
    for sym in expected:
        assert sym in vc.__all__, f"{sym} missing from vpack_compressed.__all__"
        assert sym in fast_shared.__all__, f"{sym} missing from fast_shared.__all__"
        assert getattr(fast_shared, sym) is getattr(vc, sym)


# ---------------------------------------------------------------------------
# Part B (fs-4yz3): End-to-End DC-MaxSim Wiring Tests
# ---------------------------------------------------------------------------


def _make_exclusion_fixture(dim: int = 128, seed: int = 4401) -> dict[str, np.ndarray]:
    """Build deterministic clean (topic A) vs contaminated (topic A + topic B) multi-vector corpus."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((dim, 4)).astype(np.float32))[0]
    topic_a, topic_b, topic_c, topic_d = basis[:, 0], basis[:, 1], basis[:, 2], basis[:, 3]

    # Doc 0: contaminated (stronger A + strong excluded B)
    # Doc 1: clean (slightly weaker A, neutral C)
    # Doc 2: contaminated with secondary excluded D (A + D)
    # Docs 3..11: distractors
    docs: list[np.ndarray] = [
        l2_normalize_f32(np.stack([0.99 * topic_a + 0.14 * topic_c, 0.99 * topic_b + 0.14 * topic_c])),
        l2_normalize_f32(np.stack([0.92 * topic_a + 0.39 * topic_c, topic_c])),
        l2_normalize_f32(np.stack([0.96 * topic_a + 0.28 * topic_c, 0.98 * topic_d + 0.20 * topic_c])),
    ]
    for _ in range(9):
        docs.append(l2_normalize_f32(rng.standard_normal((3, dim)).astype(np.float32)))

    offs = np.zeros(len(docs) + 1, dtype=np.int32)
    np.cumsum([d.shape[0] for d in docs], out=offs[1:])
    vecs = np.ascontiguousarray(np.vstack(docs), dtype=np.float32)
    return {
        "vecs": vecs,
        "offs": offs,
        "topic_a": topic_a.astype(np.float32),
        "topic_b": topic_b.astype(np.float32),
        "topic_c": topic_c.astype(np.float32),
        "topic_d": topic_d.astype(np.float32),
    }


def test_fs_4yz3_retrieval_index_dc_maxsim_wiring() -> None:
    """Verify `search_engine_compressed_vectors`, `score_compressed_maxsim`, and `search_compressed_maxsim`."""
    from fast_shared.retrieval_index import (  # noqa: PLC0415
        build_compressed_index,
        score_compressed_maxsim,
        search_compressed_maxsim,
        search_engine_compressed_vectors,
    )

    fx = _make_exclusion_fixture(dim=128, seed=4401)
    vecs, offs = fx["vecs"], fx["offs"]
    ta, tb, td = fx["topic_a"], fx["topic_b"], fx["topic_d"]
    doc_ids = [f"doc-{i}" for i in range(int(offs.size) - 1)]

    idx = build_compressed_index(
        vecs, codec="e8_2b", doc_offsets=offs, include_rerank_fp16=True, use_metal=False
    )
    idx.doc_ids = tuple(doc_ids)

    # 1) Backward compatibility when q_neg is None: bit-exact identity + small_corpus_bypass preserved
    ti_base, ts_base = search_engine_compressed_vectors(idx, ta, k=4, use_metal=False)
    assert int(ti_base[0]) == 0  # contaminated doc 0 has strongest A
    ti_nobp, ts_nobp = search_engine_compressed_vectors(
        idx, ta, k=4, small_corpus_bypass=False, use_metal=False
    )
    assert int(ti_nobp[0]) == 0
    assert np.allclose(ts_base, ts_nobp, atol=1e-5)

    # 2) DC-MaxSim exclusion via search_engine_compressed_vectors (1D, 2D multivector, 2D batch, 3D batch, MRL trunc)
    ti_dc, ts_dc = search_engine_compressed_vectors(
        idx, ta, k=4, q_neg=tb, neg_weight=1.0, use_metal=False
    )
    ref_i, ref_s = idx.search_dc_maxsim(ta[None, :], tb[None, :], top_k=4, neg_weight=1.0, use_metal=False)
    assert np.array_equal(ti_dc, ref_i) and np.array_equal(ts_dc, ref_s)
    assert int(ti_dc[0]) != 0  # doc 0 excluded!

    # Multi-clause OR exclusion (exclude BOTH B and D -> clean doc 1 wins!)
    qn_bd = np.stack([tb, td], axis=0)
    ids_bd, sc_bd = search_engine_compressed_vectors(
        idx,
        ta[None, :],
        k=4,
        multivector_query=True,
        q_neg=qn_bd,
        neg_weight=1.0,
        neg_agg="max",
        return_doc_ids=True,
        use_metal=False,
    )
    assert ids_bd[0] == "doc-1"
    assert np.all(np.isfinite(sc_bd))

    # Batched 2D queries + 1D broadcast q_neg & 2D paired q_neg & allow_bitset
    q_batch = np.stack([ta, ta], axis=0)
    ti_b1, ts_b1 = search_engine_compressed_vectors(
        idx, q_batch, k=3, q_neg=tb, neg_weight=1.0, use_metal=False
    )
    assert ti_b1.shape == (2, 3) and int(ti_b1[0, 0]) != 0 and int(ti_b1[1, 0]) != 0
    ti_bp, _ = search_engine_compressed_vectors(
        idx, q_batch, k=3, q_neg=np.stack([tb, td], axis=0), neg_weight=1.0, use_metal=False
    )
    assert int(ti_bp[0, 0]) == 2  # query 0 excludes B -> doc 2 (A+D) beats doc 1 (A)
    assert int(ti_bp[1, 0]) == 0  # query 1 excludes D -> doc 0 (A+B) beats doc 1 (A)

    # allow_bitset filtering through search_engine_compressed_vectors
    bs = pack_allow_bitset([0, 1, 5], idx.num_docs)
    ti_bs, _ = search_engine_compressed_vectors(
        idx, ta, k=3, q_neg=tb, neg_weight=1.0, allow_bitset=bs, use_metal=False
    )
    assert int(ti_bs[0]) == 1 and set(ti_bs.tolist()).issubset({0, 1, 5})

    # MRL prefix truncation on both q_pos & q_neg (192d -> 128d)
    ta_wide = np.concatenate([ta, np.ones(64, dtype=np.float32) * 0.01])
    tb_wide = np.concatenate([tb, np.ones(64, dtype=np.float32) * 0.01])
    ti_mrl, _ = search_engine_compressed_vectors(idx, ta_wide, k=3, q_neg=tb_wide, neg_weight=1.0, use_metal=False)
    assert int(ti_mrl[0]) != 0

    # 3) score_compressed_maxsim & search_compressed_maxsim direct parity
    sc_w = score_compressed_maxsim(
        idx, ta[None, :], q_neg=qn_bd, neg_weight=0.9, neg_agg="mean", allow_bitset=bs, use_metal=False
    )
    sc_direct = idx.score_dc_maxsim(
        ta[None, :], qn_bd, neg_weight=0.9, neg_agg="mean", allow_bitset=bs, use_metal=False
    )
    assert np.array_equal(sc_w, sc_direct)

    si_w, ss_w = search_compressed_maxsim(
        idx, ta[None, :], k=3, q_neg=qn_bd, neg_weight=1.0, neg_agg="max", use_metal=False
    )
    assert int(si_w[0]) == 1
    assert np.all(np.isfinite(ss_w))

    # 4) Fail-closed negative controls: dense index without doc_offsets & non-finite q_neg
    idx_dense = build_compressed_index(vecs, codec="e8_2b", use_metal=False)
    with pytest.raises(ValueError, match="multi-vector"):
        search_engine_compressed_vectors(idx_dense, ta, k=3, q_neg=tb, use_metal=False)
    tb_nan = tb.copy()
    tb_nan[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        search_engine_compressed_vectors(idx, ta, k=3, q_neg=tb_nan, use_metal=False)
    with pytest.raises(ValueError, match="neg_weight"):
        search_engine_compressed_vectors(idx, ta, k=3, q_neg=tb, neg_weight=-0.5, use_metal=False)


def test_fs_4yz3_hybrid_retrieval_dc_maxsim_wiring(tmp_path: Path) -> None:
    """Verify `HybridRetrievalPipeline` plumbs `q_neg`/`neg_weight`/`neg_agg` across `.vpack v3` & `CompactRetrievalIndex`."""
    from fast_shared.hybrid_retrieval import BM25Index, HybridRetrievalPipeline  # noqa: PLC0415
    from fast_shared.retrieval_index import CompactRetrievalIndex, build_ivf_index  # noqa: PLC0415

    fx = _make_exclusion_fixture(dim=128, seed=4402)
    vecs, offs = fx["vecs"], fx["offs"]
    ta, tb, td = fx["topic_a"], fx["topic_b"], fx["topic_d"]
    n_docs = int(offs.size) - 1
    doc_texts = [
        "alpha topic contaminated beta clause",
        "alpha topic clean document",
        "alpha topic delta clause",
    ] + [f"background filler passage {i}" for i in range(3, n_docs)]
    doc_ids = [f"d{i}" for i in range(n_docs)]
    qn_bd = np.stack([tb, td], axis=0)  # [2, D]

    # A) Multi-vector `.vpack v3` (both in-memory and mmap handle)
    idx_vp = _build_index(vecs, offs, "e8_2b", include_rerank_fp16=True)
    vp_path = tmp_path / "hybrid_dc.vpack"
    write_vpack_v3(vp_path, idx_vp, include_rerank_fp16=True, use_metal=False)

    with open_vpack_v3(vp_path) as handle:
        pipe_vp = HybridRetrievalPipeline(
            dense_index=handle,
            bm25_index=BM25Index(doc_texts),
            doc_texts=doc_texts,
            doc_ids=doc_ids,
            dense_use_metal=False,
        )
        # Positive-only unchanged: doc 0 leads on topic A
        base_i, _ = pipe_vp.search("alpha topic", ta, k=3, mode="maxsim")
        assert int(base_i[0]) == 0

        # Single-query multi-clause DC-MaxSim -> clean doc 1 beats contaminated docs 0 & 2!
        dc_i, dc_s = pipe_vp.search(
            "alpha topic", ta, k=3, mode="maxsim", q_neg=qn_bd, neg_weight=1.0, neg_agg="max"
        )
        assert int(dc_i[0]) == 1 and np.all(np.isfinite(dc_s))

        # margin_maxsim must NOT bypass exclusion when q_neg is provided!
        mm_i, _ = pipe_vp.search(
            "alpha topic", ta, k=3, mode="margin_maxsim", q_neg=qn_bd, neg_weight=1.0, neg_agg="max"
        )
        assert int(mm_i[0]) == 1

        # Hybrid mode (DC-MaxSim + BM25) & search_detailed
        hyb_hits = pipe_vp.search_detailed(
            "alpha topic", ta, k=3, mode="hybrid", q_neg=qn_bd, neg_weight=1.5, neg_agg="sum"
        )
        assert hyb_hits[0].doc_idx == 1 and hyb_hits[0].doc_id == "d1"

        # Batched 3D query_vecs + 3D q_neg
        q3 = np.stack([ta[None, :], ta[None, :]], axis=0)
        qn3 = np.stack([np.stack([tb, td], axis=0), np.stack([tb, td], axis=0)], axis=0)
        bi, _ = pipe_vp.search(["alpha", "alpha"], q3, k=3, mode="maxsim", q_neg=qn3, neg_weight=1.0, neg_agg="max")
        assert bi.shape == (2, 3) and int(bi[0, 0]) == 1 and int(bi[1, 0]) == 1

        # Fail-closed on bm25 mode with q_neg
        with pytest.raises(ValueError, match="bm25"):
            pipe_vp.search("alpha", ta, k=3, mode="bm25", q_neg=tb)

    # B) Multi-window CompactRetrievalIndex (int8 & binary_nf4)
    for mode_name in ("fp32", "int8", "binary_nf4"):
        c_idx = CompactRetrievalIndex(vecs, doc_offsets=offs, mode=mode_name, agg="maxsim")
        pipe_c = HybridRetrievalPipeline(
            dense_index=c_idx,
            maxsim_index=c_idx,
            bm25_index=BM25Index(doc_texts),
            doc_texts=doc_texts,
            doc_ids=doc_ids,
        )
        ci_base, _ = pipe_c.search("alpha topic", ta, k=3, mode="maxsim")
        assert int(ci_base[0]) == 0
        ci_dc, _ = pipe_c.search(
            "alpha topic", ta, k=3, mode="maxsim", q_neg=qn_bd, neg_weight=1.0, neg_agg="max"
        )
        assert int(ci_dc[0]) == 1

    # C) Fail-closed on single-vector dense index and IVF index
    single_dense = CompactRetrievalIndex(vecs[:n_docs], mode="fp32")
    pipe_sd = HybridRetrievalPipeline(
        dense_index=single_dense, bm25_index=BM25Index(doc_texts), doc_texts=doc_texts, doc_ids=doc_ids
    )
    with pytest.raises(ValueError, match="multi-vector"):
        pipe_sd.search("alpha", ta, k=3, mode="dense", q_neg=tb)

    ivf_idx = build_ivf_index(vecs[:n_docs], nlist=2)
    pipe_ivf = HybridRetrievalPipeline(
        dense_index=ivf_idx, bm25_index=BM25Index(doc_texts), doc_texts=doc_texts, doc_ids=doc_ids
    )
    with pytest.raises(ValueError, match="IVF"):
        pipe_ivf.search("alpha", ta, k=3, mode="dense", q_neg=tb)


def test_fs_4yz3_refspec_bridge_dc_maxsim_wiring(tmp_path: Path) -> None:
    """Verify `CompactRetrievalSemanticIndex.search_maxsim_rids` & `search_dc_maxsim_rids` support DC-MaxSim."""
    from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex  # noqa: PLC0415

    fx = _make_exclusion_fixture(dim=128, seed=4403)
    vecs, offs = fx["vecs"], fx["offs"]
    ta, tb, td = fx["topic_a"], fx["topic_b"], fx["topic_d"]
    n_docs = int(offs.size) - 1
    rids = [[1000 + i] for i in range(n_docs)]
    vp_path = tmp_path / "refspec_dc.vpack"
    write_vpack_v3(
        vp_path, vecs, rids, codec="e8_2b", doc_offsets=offs, include_rerank_fp16=True, use_metal=False
    )

    with CompactRetrievalSemanticIndex.from_vpack(vp_path, use_metal=False) as sidx:
        # Positive-only baseline unchanged
        hits_base = sidx.search_maxsim_rids(ta[None, :], top_k=3, use_metal=False)
        assert hits_base[0][0] == 1000  # contaminated doc 0 leads

        # DC-MaxSim via search_maxsim_rids (1D & 2D) and search_dc_maxsim_rids
        qn_bd = np.stack([tb, td], axis=0)
        hits_dc_2d = sidx.search_maxsim_rids(
            ta[None, :], top_k=3, q_neg=qn_bd, neg_weight=1.0, neg_agg="max", use_metal=False
        )
        hits_dc_1d = sidx.search_dc_maxsim_rids(
            ta, qn_bd, top_k=3, neg_weight=1.0, neg_agg="max", use_metal=False
        )
        assert hits_dc_2d[0][0] == 1001  # clean doc 1 leads!
        assert hits_dc_1d == hits_dc_2d

        # In-scan allow_bitset on search_maxsim_rids
        bs = pack_allow_bitset([0, 1, 4], n_docs)
        hits_filt = sidx.search_dc_maxsim_rids(ta, tb, top_k=3, allow_bitset=bs, use_metal=False)
        assert hits_filt[0][0] == 1001
        assert {rid for rid, _ in hits_filt}.issubset({1000, 1001, 1004})


def test_fs_4yz3_embedding_engines_and_cli_dc_maxsim_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `FastBgeSmall`, `FastEmbeddingGemma2`, `FastPplx`, and shared CLI `search` wire DC-MaxSim end-to-end."""
    import json  # noqa: PLC0415

    from fast_bge_small.cli import build_parser as build_bge_parser  # noqa: PLC0415
    from fast_bge_small.engine import FastBgeSmall  # noqa: PLC0415
    from fast_embeddinggemma_2.cli import build_parser as build_emb2_parser  # noqa: PLC0415
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2  # noqa: PLC0415
    from fast_pplx.cli import build_parser as build_pplx_parser  # noqa: PLC0415
    from fast_pplx.engine import FastPplx  # noqa: PLC0415
    from fast_shared.cli_common import run_search_command  # noqa: PLC0415
    from fast_shared.retrieval_index import save_compressed_index  # noqa: PLC0415

    fx384 = _make_exclusion_fixture(dim=384, seed=4410)
    ta, tb, td = fx384["topic_a"], fx384["topic_b"], fx384["topic_d"]
    vecs, offs = fx384["vecs"], fx384["offs"]
    n_docs = int(offs.size) - 1
    doc_ids = [f"doc-{i}" for i in range(n_docs)]
    doc_texts = [
        "alpha topic beta excluded",
        "alpha topic clean result",
        "alpha topic delta excluded",
    ] + [f"neutral filler {i}" for i in range(3, n_docs)]

    def _map_text_vec(text: str, dim: int) -> np.ndarray:
        t = text.lower()
        base = ta if "alpha" in t else (tb if "beta" in t else (td if "delta" in t else fx384["topic_c"]))
        if dim == 384:
            return base.copy()
        out = np.zeros((dim,), dtype=np.float32)
        out[: min(dim, 384)] = base[: min(dim, 384)]
        return l2_normalize_f32(out)

    # 1) FastBgeSmall stub + CLI search (--neg-query / --exclude / --neg-weight / --neg-agg)
    bge = FastBgeSmall.__new__(FastBgeSmall)
    bge.is_mrl_trained = False
    bge.dim = 384

    def _bge_encode_texts(texts, *, is_query=False, add_query_prefix=True, mode=None):
        del is_query, add_query_prefix, mode
        if isinstance(texts, str):
            return _map_text_vec(texts, 384)
        return np.stack([_map_text_vec(t, 384) for t in texts], axis=0)

    bge.encode_texts = _bge_encode_texts  # type: ignore[method-assign]

    idx_bge = _build_index(vecs, offs, "e8_2b", include_rerank_fp16=True)
    idx_bge.doc_ids = tuple(doc_ids)

    # Positive-only -> doc-0; DC-MaxSim excluding beta & delta -> doc-1!
    id_pos, _ = bge.search_compressed(idx_bge, "alpha", k=3, return_doc_ids=True, use_metal=False)
    assert id_pos[0] == "doc-0"
    id_dc, _ = bge.search_compressed(
        idx_bge, "alpha", k=3, q_neg=["beta", "delta"], neg_weight=1.0, neg_agg="max", return_doc_ids=True, use_metal=False
    )
    assert id_dc[0] == "doc-1"

    # Persist .vpack + .docs.json sidecar and drive shared CLI run_search_command!
    vp_cli = tmp_path / "bge_mv.vpack"
    save_compressed_index(vp_cli, idx_bge, doc_ids=doc_ids)
    vp_cli.with_suffix(".docs.json").write_text(
        json.dumps({"doc_ids": doc_ids, "doc_texts": doc_texts, "doc_titles": None}), encoding="utf-8"
    )

    # Verify all 3 package CLI parsers expose --neg-query / --exclude / --neg-weight / --neg-agg
    for parser_fn in (build_bge_parser, build_emb2_parser, build_pplx_parser):
        p_args = parser_fn().parse_args(
            [
                "search",
                "--index",
                str(vp_cli),
                "--retrieval-mode",
                "maxsim",
                "--neg-query",
                "beta",
                "--exclude",
                "delta",
                "--neg-weight",
                "1.25",
                "--neg-agg",
                "max",
                "--no-metal",
                "--json",
                "alpha",
            ]
        )
        assert p_args.neg_queries == ["beta", "delta"]
        assert p_args.neg_weight == 1.25
        assert p_args.neg_agg == "max"

    # Direct .vpack CLI maxsim search with --neg-query & --exclude
    cli_args = build_bge_parser().parse_args(
        [
            "search",
            "--index",
            str(vp_cli),
            "--retrieval-mode",
            "maxsim",
            "--neg-query",
            "beta",
            "--exclude",
            "delta",
            "--neg-weight",
            "1.0",
            "--neg-agg",
            "max",
            "--no-metal",
            "--top-k",
            "3",
            "--json",
            "alpha",
        ]
    )
    assert run_search_command(cli_args, lambda _a: bge) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"][0]["hits"][0]["doc_id"] == "doc-1"

    # Hybrid CLI search with --neg-query & --exclude
    cli_hyb = build_bge_parser().parse_args(
        [
            "search",
            "--index",
            str(vp_cli),
            "--retrieval-mode",
            "hybrid",
            "--neg-query",
            "beta",
            "--exclude",
            "delta",
            "--neg-weight",
            "1.5",
            "--neg-agg",
            "sum",
            "--no-metal",
            "--top-k",
            "3",
            "--json",
            "alpha",
        ]
    )
    assert run_search_command(cli_hyb, lambda _a: bge) == 0
    payload_h = json.loads(capsys.readouterr().out)
    assert payload_h["results"][0]["hits"][0]["doc_id"] == "doc-1"

    # CLI fail-closed guards: bm25 with --neg-query & negative --neg-weight
    cli_bad_bm25 = build_bge_parser().parse_args(
        ["search", "--index", str(vp_cli), "--retrieval-mode", "bm25", "--neg-query", "beta", "alpha"]
    )
    with pytest.raises(ValueError, match="bm25"):
        run_search_command(cli_bad_bm25, lambda _a: bge)
    cli_bad_w = build_bge_parser().parse_args(
        ["search", "--index", str(vp_cli), "--neg-query", "beta", "--neg-weight", "-1.0", "alpha"]
    )
    with pytest.raises(ValueError, match="neg_weight"):
        run_search_command(cli_bad_w, lambda _a: bge)

    # 2) FastEmbeddingGemma2 stub (384d MRL)
    emb2 = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    emb2.is_mrl_trained = True
    emb2.max_dim = 768

    def _emb2_encode_texts(texts, *, dimensions=768, **_kw):
        if isinstance(texts, str):
            return _map_text_vec(texts, int(dimensions))
        return np.stack([_map_text_vec(t, int(dimensions)) for t in texts], axis=0)

    emb2.encode_texts = _emb2_encode_texts  # type: ignore[method-assign]
    idx_e2 = _build_index(vecs, offs, "e8_2b", include_rerank_fp16=True)
    idx_e2.doc_ids = tuple(doc_ids)
    e2_ids, _ = emb2.search_compressed(
        idx_e2, "alpha", k=3, q_neg=["beta", "delta"], neg_weight=1.0, neg_agg="max", return_doc_ids=True, use_metal=False
    )
    assert e2_ids[0] == "doc-1"

    # 3) FastPplx stub (string, nested uniform, and ragged q_neg)
    pplx = FastPplx.__new__(FastPplx)
    pplx.is_mrl_trained = False
    pplx.max_dim = 384

    def _pplx_encode_queries(queries, *, dimensions=384, **_kw):
        return np.stack([_map_text_vec(q, int(dimensions)) for q in queries], axis=0)

    pplx.encode_queries = _pplx_encode_queries  # type: ignore[method-assign]
    p_ids, _ = pplx.search_compressed(
        idx_bge,
        [["alpha"], ["alpha"]],
        k=3,
        q_neg=[["beta", "delta"], ["delta"]],
        neg_weight=1.0,
        neg_agg="max",
        return_doc_ids=True,
        use_metal=False,
    )
    assert p_ids[0][0] == "doc-1"  # excludes beta & delta -> clean doc-1
    assert p_ids[1][0] == "doc-0"  # excludes only delta -> doc-0 (alpha+beta) leads!


def test_fs_4yz3_emb2_wproj_mrl_and_qr512_dc_maxsim() -> None:
    """Verify P0 & P1 #1: live `FastEmbeddingGemma2` with `W_proj` encodes MRL-512D with `vector_space='mrl'`
    and enforces fail-closed `NaN`/bool/untagged-512D guards on `emb2_q512_qr_v1` multi-vector indexes."""
    from fast_embeddinggemma_2._qr_subspace import (  # noqa: PLC0415
        EMB2_Q512_QR_VECTOR_SPACE,
        EMB2_SOURCE_DIM,
        EMB2_SUBSPACE_DIM,
    )
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2  # noqa: PLC0415
    from fast_shared.embeddings import truncate_and_normalize  # noqa: PLC0415

    rng = np.random.default_rng(4420)
    w_proj = np.ascontiguousarray(
        rng.standard_normal((EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM)).astype(np.float32) * np.float32(0.45)
    )
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.is_mrl_trained = True
    eng.max_dim = EMB2_SOURCE_DIM
    eng.dim = EMB2_SOURCE_DIM
    eng._gpu = None
    eng._openinfinity_dir = None
    eng._oi_handles = {}
    eng._emb_proj_T32_np = np.ascontiguousarray(w_proj.T, dtype=np.float32)
    eng._qr_subspace = None

    qr = eng.get_qr_subspace()
    # Build 4 orthogonal 512D hidden directions lifted into col(W_proj) (768D)
    h_basis = np.linalg.qr(rng.standard_normal((EMB2_SUBSPACE_DIM, 4)).astype(np.float32))[0]
    topics_768 = [l2_normalize_f32((h_basis[:, i] @ w_proj.T).astype(np.float32)) for i in range(4)]
    ta768, tb768, tc768, td768 = topics_768

    docs_768: list[np.ndarray] = [
        l2_normalize_f32(np.stack([0.99 * ta768 + 0.14 * tc768, 0.99 * tb768 + 0.14 * tc768])),
        l2_normalize_f32(np.stack([0.92 * ta768 + 0.39 * tc768, tc768])),
        l2_normalize_f32(np.stack([0.96 * ta768 + 0.28 * tc768, 0.98 * td768 + 0.20 * tc768])),
    ]
    for _ in range(9):
        h_rand = rng.standard_normal((3, EMB2_SUBSPACE_DIM)).astype(np.float32)
        docs_768.append(l2_normalize_f32(h_rand @ w_proj.T))
    offs = np.zeros(len(docs_768) + 1, dtype=np.int32)
    np.cumsum([d.shape[0] for d in docs_768], out=offs[1:])
    vecs_768 = np.ascontiguousarray(np.vstack(docs_768), dtype=np.float32)
    vecs_mrl512 = truncate_and_normalize(vecs_768, EMB2_SUBSPACE_DIM)
    vecs_qr512 = qr.project_768_to_512(vecs_768)
    doc_ids = [f"doc-{i}" for i in range(len(docs_768))]

    enc_calls: list[dict[str, object]] = []

    def _lookup_768(text: str) -> np.ndarray:
        t = text.lower()
        if "alpha" in t:
            return ta768.copy()
        if "beta" in t:
            return tb768.copy()
        if "delta" in t:
            return td768.copy()
        return tc768.copy()

    def _encode_texts(
        texts,
        *,
        is_query=False,
        add_query_prefix=True,
        prefix=None,
        prompt_name=None,
        mode=None,
        max_length=None,
        dimensions=EMB2_SOURCE_DIM,
        vector_space="auto",
    ):
        del is_query, add_query_prefix, prefix, prompt_name, mode, max_length
        enc_calls.append({"dimensions": int(dimensions), "vector_space": vector_space})
        was_str = isinstance(texts, str)
        items = [texts] if was_str else list(texts)
        mat_768 = np.stack([_lookup_768(s) for s in items], axis=0)
        # Mirror live FastEmbeddingGemma2: vector_space="auto" at dim=512 silently rotates into q512_qr!
        if int(dimensions) == EMB2_SUBSPACE_DIM and vector_space in ("auto", "q512_qr", EMB2_Q512_QR_VECTOR_SPACE):
            out = qr.project_768_to_512(mat_768)
        else:
            out = truncate_and_normalize(mat_768, int(dimensions))
        return out[0] if was_str else out

    eng.encode_texts = _encode_texts  # type: ignore[method-assign]

    # A) MRL-512D index: MUST pass vector_space="mrl" (never rotated into q512_qr!)
    idx_mrl = CompressedVPackIndex.build(
        vecs_mrl512, codec="e8_2b", doc_offsets=offs, include_rerank_fp16=True, use_metal=False
    )
    idx_mrl.doc_ids = tuple(doc_ids)
    enc_calls.clear()
    ids_mrl, _ = eng.search_compressed(
        idx_mrl,
        "alpha",
        k=3,
        q_neg=["beta", "delta"],
        neg_weight=1.0,
        neg_agg="max",
        return_doc_ids=True,
        use_metal=False,
    )
    assert ids_mrl[0] == "doc-1"
    assert enc_calls == [
        {"dimensions": 512, "vector_space": "mrl"},
        {"dimensions": 512, "vector_space": "mrl"},
    ]

    # B) Tagged emb2_q512_qr_v1 index
    idx_qr = CompressedVPackIndex.build(
        vecs_qr512,
        codec="e8_2b",
        doc_offsets=offs,
        include_rerank_fp16=True,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        use_metal=False,
    )
    idx_qr.doc_ids = tuple(doc_ids)

    # B1) String q_neg -> encodes at 768D with vector_space="mrl", then projects 768->512
    enc_calls.clear()
    ids_qr_str, _ = eng.search_compressed(
        idx_qr,
        "alpha",
        k=3,
        q_neg=["beta", "delta"],
        neg_weight=1.0,
        neg_agg="max",
        return_doc_ids=True,
        use_metal=False,
    )
    assert ids_qr_str[0] == "doc-1"
    assert enc_calls == [
        {"dimensions": 768, "vector_space": "mrl"},
        {"dimensions": 768, "vector_space": "mrl"},
    ]

    # B2) 768D ndarray q_neg (query_vector_space=None) -> projected cleanly
    qn_768 = np.stack([tb768, td768], axis=0)
    ids_qr_768, _ = eng.search_compressed(
        idx_qr, ta768, k=3, q_neg=qn_768, neg_weight=1.0, neg_agg="max", return_doc_ids=True, use_metal=False
    )
    assert ids_qr_768[0] == "doc-1"

    # B3) Tagged 512D QR ndarray q_neg with explicit query_vector_space -> accepted without re-projecting
    qa_qr512 = qr.project_768_to_512(ta768)
    qn_qr512 = qr.project_768_to_512(qn_768)
    ids_qr_512, _ = eng.search_compressed(
        idx_qr,
        qa_qr512,
        k=3,
        q_neg=qn_qr512,
        neg_weight=1.0,
        neg_agg="max",
        query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        return_doc_ids=True,
        use_metal=False,
    )
    assert ids_qr_512[0] == "doc-1"

    # B4) Untagged 512D ndarray q_neg (with string OR 768D queries) -> MUST fail closed!
    qn_mrl512 = truncate_and_normalize(qn_768, EMB2_SUBSPACE_DIM)
    with pytest.raises(ValueError, match="vector_space"):
        eng.search_compressed(idx_qr, "alpha", k=3, q_neg=qn_mrl512, use_metal=False)
    with pytest.raises(ValueError, match="vector_space"):
        eng.search_compressed(idx_qr, ta768, k=3, q_neg=qn_mrl512, use_metal=False)

    # B5) 768D NaN & bool ndarray q_neg -> MUST fail closed BEFORE qr.project_768_to_512!
    qn_nan = qn_768.copy()
    qn_nan[0, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        eng.search_compressed(idx_qr, ta768, k=3, q_neg=qn_nan, use_metal=False)
    with pytest.raises(ValueError, match="numeric"):
        eng.search_compressed(
            idx_qr, ta768, k=3, q_neg=np.ones((2, EMB2_SOURCE_DIM), dtype=np.bool_), use_metal=False
        )


def test_fs_4yz3_batched_2d_3d_and_pplx_uniform_vs_ragged_q_neg_contract() -> None:
    """Verify P1 #2: consistent 2D/3D `q_neg` batching across `search_engine_compressed_vectors` and `FastPplx`."""
    from fast_pplx.engine import FastPplx  # noqa: PLC0415
    from fast_shared.retrieval_index import search_engine_compressed_vectors  # noqa: PLC0415

    fx = _make_exclusion_fixture(dim=128, seed=4425)
    vecs, offs = fx["vecs"], fx["offs"]
    ta, tb, tc, td = fx["topic_a"], fx["topic_b"], fx["topic_c"], fx["topic_d"]
    doc_ids = [f"doc-{i}" for i in range(int(offs.size) - 1)]
    idx = _build_index(vecs, offs, "e8_2b", include_rerank_fp16=True)
    idx.doc_ids = tuple(doc_ids)

    # 1) search_engine_compressed_vectors: 3D q_pos [B, Q+, D] + 2D paired q_neg [B, D]
    q3_b2 = np.stack([np.stack([ta, ta]), np.stack([ta, ta])], axis=0)  # (2, 2, D)
    qn_pair = np.stack([tb, td], axis=0)  # (2, D)
    ti_3d_2d, _ = search_engine_compressed_vectors(idx, q3_b2, k=3, q_neg=qn_pair, use_metal=False)
    assert int(ti_3d_2d[0, 0]) == 2  # query 0 excludes B -> doc 2 (A+D) wins
    assert int(ti_3d_2d[1, 0]) == 0  # query 1 excludes D -> doc 0 (A+B) wins

    # 2) Single-item batch [1, D] and [1, Q+, D] + 2D multi-clause q_neg [2, D]
    ti_1_2d, _ = search_engine_compressed_vectors(
        idx, ta[None, :], k=3, multivector_query=False, q_neg=qn_pair, neg_agg="max", use_metal=False
    )
    assert ti_1_2d.shape == (1, 3) and int(ti_1_2d[0, 0]) == 1
    ti_1_3d, _ = search_engine_compressed_vectors(
        idx, q3_b2[:1], k=3, q_neg=qn_pair, neg_agg="max", use_metal=False
    )
    assert ti_1_3d.shape == (1, 3) and int(ti_1_3d[0, 0]) == 1

    # 3) Empty (0, D) q_neg with 3D B=2 works; mismatched M=3 with B=2 raises ValueError
    ti_empty_n, _ = search_engine_compressed_vectors(
        idx, q3_b2, k=3, q_neg=np.empty((0, 128), dtype=np.float32), use_metal=False
    )
    assert int(ti_empty_n[0, 0]) == 0 and int(ti_empty_n[1, 0]) == 0
    with pytest.raises(ValueError, match="batch size"):
        search_engine_compressed_vectors(
            idx, q3_b2, k=3, q_neg=np.stack([tb, td, tc], axis=0), use_metal=False
        )

    # 4) FastPplx uniform vs ragged alignment on 2D q_neg
    pplx = FastPplx.__new__(FastPplx)
    pplx.is_mrl_trained = False
    pplx.max_dim = 128

    def _pplx_enc(queries, *, dimensions=128, **_kw):
        del dimensions
        m = {"alpha": ta, "beta": tb, "delta": td, "neutral": tc}
        return np.stack([m[q] for q in queries], axis=0)

    pplx.encode_queries = _pplx_enc  # type: ignore[method-assign]

    # Uniform B=2 + 2D paired q_neg
    u_ids, _ = pplx.search_compressed(
        idx, [["alpha", "alpha"], ["alpha", "alpha"]], k=3, q_neg=["beta", "delta"], return_doc_ids=True, use_metal=False
    )
    assert u_ids[0][0] == "doc-2" and u_ids[1][0] == "doc-0"

    # Ragged B=2 + 2D paired q_neg -> identical contract!
    r_ids, _ = pplx.search_compressed(
        idx, [["alpha", "alpha"], ["alpha"]], k=3, q_neg=["beta", "delta"], return_doc_ids=True, use_metal=False
    )
    assert r_ids[0][0] == "doc-2" and r_ids[1][0] == "doc-0"

    # Single-item batch ["alpha"] + multi-clause q_neg=["beta", "delta"]
    s_ids, _ = pplx.search_compressed(
        idx, ["alpha"], k=3, q_neg=["beta", "delta"], neg_agg="max", return_doc_ids=True, use_metal=False
    )
    assert s_ids[0][0] == "doc-1"

    # Mismatched M=3 with B=2 -> BOTH uniform and ragged raise ValueError!
    with pytest.raises(ValueError, match="batch size"):
        pplx.search_compressed(
            idx, [["alpha", "alpha"], ["alpha", "alpha"]], k=3, q_neg=["beta", "delta", "neutral"], use_metal=False
        )
    with pytest.raises(ValueError, match="batch size"):
        pplx.search_compressed(
            idx, [["alpha", "alpha"], ["alpha"]], k=3, q_neg=["beta", "delta", "neutral"], use_metal=False
        )


def test_fs_4yz3_hybrid_empty_qneg_validation_bool_guards_and_cli_maxsim_fail_closed(
    tmp_path: Path,
) -> None:
    """Verify P1 #3 & P2s: batched empty `(0, D)` `q_neg`, unconditional `CompactRetrievalIndex` dim/vs checks,
    bool `q_neg` rejection, and CLI `--retrieval-mode maxsim` fail-closed on non-multi-vector indexes."""
    from fast_bge_small.cli import build_parser as build_bge_parser  # noqa: PLC0415
    from fast_bge_small.engine import FastBgeSmall  # noqa: PLC0415
    from fast_shared.cli_common import run_search_command  # noqa: PLC0415
    from fast_shared.hybrid_retrieval import BM25Index, HybridRetrievalPipeline  # noqa: PLC0415
    from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex  # noqa: PLC0415
    from fast_shared.retrieval_index import (  # noqa: PLC0415
        EMB2_Q512_QR_VECTOR_SPACE,
        CompactRetrievalIndex,
        build_ivf_index,
        save_compressed_index,
        save_ivf_index,
        search_engine_compressed_vectors,
    )

    fx = _make_exclusion_fixture(dim=128, seed=4430)
    vecs, offs = fx["vecs"], fx["offs"]
    ta, tb = fx["topic_a"], fx["topic_b"]
    n_docs = int(offs.size) - 1
    doc_texts = [f"alpha document {i}" for i in range(n_docs)]
    doc_ids = [f"d{i}" for i in range(n_docs)]

    # 1) Batched B=2 + empty (0, D) q_neg works cleanly on both .vpack v3 and CompactRetrievalIndex
    idx_vp = _build_index(vecs, offs, "e8_2b", include_rerank_fp16=True)
    idx_cr = CompactRetrievalIndex(vecs, doc_offsets=offs, mode="fp32", agg="maxsim")
    q_b2 = np.stack([ta, ta], axis=0)
    qn_empty = np.empty((0, 128), dtype=np.float32)

    for vec_idx in (idx_vp, idx_cr):
        pipe = HybridRetrievalPipeline(
            dense_index=vec_idx,
            maxsim_index=vec_idx,
            bm25_index=BM25Index(doc_texts),
            doc_texts=doc_texts,
            doc_ids=doc_ids,
            dense_use_metal=False,
        )
        bi, _ = pipe.search(["alpha", "alpha"], q_b2, k=3, mode="maxsim", q_neg=qn_empty)
        assert bi.shape == (2, 3) and int(bi[0, 0]) == 0 and int(bi[1, 0]) == 0

    # 2) Unconditional vector_space & trailing-dim validation on CompactRetrievalIndex
    #    even when q_pos_toks == 0, q_neg_toks == 0, or neg_weight == 0.0!
    rng = np.random.default_rng(4431)
    vecs_512 = l2_normalize_f32(rng.standard_normal((int(offs[-1]), 512)).astype(np.float32))
    idx_cr_tagged = CompactRetrievalIndex(
        vecs_512, doc_offsets=offs, mode="fp32", agg="maxsim", vector_space=EMB2_Q512_QR_VECTOR_SPACE
    )
    pipe_tag = HybridRetrievalPipeline(
        dense_index=idx_cr_tagged,
        maxsim_index=idx_cr_tagged,
        bm25_index=BM25Index(doc_texts),
        doc_texts=doc_texts,
        doc_ids=doc_ids,
    )
    q512 = l2_normalize_f32(rng.standard_normal((1, 512)).astype(np.float32))
    # Vector space mismatch must raise even with q_neg_toks == 0 or neg_weight == 0.0 or q_pos_toks == 0!
    with pytest.raises(ValueError, match="vector_space"):
        pipe_tag.search(
            ["alpha"], q512, k=3, mode="maxsim", q_neg=np.empty((0, 512), dtype=np.float32)
        )
    with pytest.raises(ValueError, match="vector_space"):
        pipe_tag.search(
            ["alpha"], np.empty((1, 0, 512), dtype=np.float32), k=3, mode="maxsim", q_neg=q512, neg_weight=0.0
        )
    # Wrong trailing dim on q_pos or q_neg must raise even when q_pos_toks == 0 / q_neg_toks == 0 / alpha == 0.0!
    with pytest.raises(ValueError, match="dim"):
        pipe_tag.search(
            ["alpha"],
            q512,
            k=3,
            mode="maxsim",
            query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            q_neg=np.empty((0, 256), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="dim"):
        pipe_tag.search(
            ["alpha"],
            np.empty((1, 0, 256), dtype=np.float32),
            k=3,
            mode="maxsim",
            query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            q_neg=q512,
            neg_weight=0.0,
        )
    with pytest.raises(ValueError, match="dim"):
        pipe_tag.search(
            ["alpha"],
            q512,
            k=3,
            mode="maxsim",
            query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            q_neg=np.ones((1, 256), dtype=np.float32),
            neg_weight=0.0,
        )

    # 3) Bool / non-numeric q_neg rejected across retrieval_index, hybrid_retrieval, and refspec_bridge
    bool_qneg = np.ones((1, 128), dtype=np.bool_)
    with pytest.raises(ValueError, match="numeric"):
        search_engine_compressed_vectors(idx_vp, ta, k=3, q_neg=bool_qneg, use_metal=False)
    pipe_vp = HybridRetrievalPipeline(
        dense_index=idx_vp, bm25_index=BM25Index(doc_texts), doc_texts=doc_texts, doc_ids=doc_ids, dense_use_metal=False
    )
    with pytest.raises(ValueError, match="numeric"):
        pipe_vp.search("alpha", ta, k=3, mode="maxsim", q_neg=bool_qneg)

    vp_ref = tmp_path / "ref_bool.vpack"
    write_vpack_v3(vp_ref, vecs, [[i] for i in range(n_docs)], codec="e8_2b", doc_offsets=offs, use_metal=False)
    with CompactRetrievalSemanticIndex.from_vpack(vp_ref, use_metal=False) as sidx:
        with pytest.raises(ValueError, match="numeric"):
            sidx.search_maxsim_rids(ta[None, :], top_k=3, q_neg=bool_qneg, use_metal=False)

    # 4) CLI `--retrieval-mode maxsim` fails closed on single-vector `.vpack` and dense IVF even WITHOUT `--neg-query`!
    bge = FastBgeSmall.__new__(FastBgeSmall)
    bge.is_mrl_trained = False
    bge.dim = 128
    bge.encode_texts = lambda texts, **_kw: np.repeat(ta[None, :], len(texts), axis=0)  # type: ignore[method-assign]

    idx_dense_vp = CompressedVPackIndex.build(vecs[:n_docs], codec="e8_2b", use_metal=False)
    dense_vp_path = tmp_path / "dense_only.vpack"
    save_compressed_index(dense_vp_path, idx_dense_vp, doc_ids=doc_ids)
    args_ms_dense = build_bge_parser().parse_args(
        ["search", "--index", str(dense_vp_path), "--retrieval-mode", "maxsim", "--no-metal", "alpha"]
    )
    with pytest.raises(ValueError, match="multi-vector"):
        run_search_command(args_ms_dense, lambda _a: bge)

    dense_ivf_dir = save_ivf_index(tmp_path / "dense_ivf", build_ivf_index(vecs[:n_docs], nlist=2), doc_ids=doc_ids)
    args_ms_ivf = build_bge_parser().parse_args(
        ["search", "--index", str(dense_ivf_dir), "--retrieval-mode", "maxsim", "--no-metal", "alpha"]
    )
    with pytest.raises(ValueError, match="multi-vector"):
        run_search_command(args_ms_ivf, lambda _a: bge)
