"""CPU + tiny-RAM Metal-parity unit tests for `.vpack v3` compressed-domain retrieval codecs.

Covers:
  1. Exact 2-pass block-128 randomized FWHT (`fwht128x2`) orthogonality & inverse across
     `D in {384, 512, 768, 1024}`.
  2. Round-trip `.vpack v3` write -> zero-copy `mmap` read -> Metal vs NumPy CPU score parity
     (`<= 1e-3`) across `D = 384, 512, 768, 1024` for `gw1b_fwht`, `pq4d_c16`, and `e8_2b`
     (both Dense and ragged multi-vector `MaxSim`, inline FP16 rerank, external sidecar rerank,
     and Stage-1-only without rerank store).
  3. Strict `.vpack v2` (`binary_i8`, `ivf_i8`, `flat_f16`) backward compatibility & bit-exact layout.
  4. Anisotropic corpus recall ablation: `gw1b_fwht` beats naive `.vpack` `pack_binary_bits` by
     `>= +15 pp` raw `R@10` and hits `>= 0.99` `R@10` & `nDCG@10` after rerank.
  5. Empty (`N=0`), corrupt-file, symlink, alignment, and zero-FD-leak invariants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

import fast_shared
from fast_shared.refspec_bridge import (
    CompactRetrievalSemanticIndex,
    _VPACK_MAGIC,
    write_vpack,
)
from fast_shared.retrieval_index import (
    VALID_COMPRESSED_CODECS,
    build_compressed_index,
    pack_binary_bits,
    quantize_int8_symmetric,
    score_compressed_dense,
    score_compressed_maxsim,
    search_compressed_dense,
    search_compressed_maxsim,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    VPACK_V2_SCHEMA_VERSION,
    VPACK_V3_SCHEMA_VERSION,
    fwht128x2,
    fwht128x2_inverse,
    l2_normalize_f32,
    make_fwht_signs,
    metal_available,
    open_vpack_v3,
    unpack_e8_2b_codes_np,
    write_vpack_v3,
)

PARITY_TOL = 1e-3


def _make_anisotropic_dense(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 48,
    n_topics: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dc = rng.standard_normal(dim).astype(np.float32)
    dc /= np.linalg.norm(dc)
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.55)
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32) * eig)

    t_ids = rng.integers(0, n_topics, size=n_docs)
    noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32) * eig)
    docs = l2_normalize_f32(0.78 * dc[None, :] + 0.36 * topics[t_ids] + 0.50 * noise)

    q_t = rng.integers(0, n_topics, size=n_queries)
    q_noise = l2_normalize_f32(rng.standard_normal((n_queries, dim)).astype(np.float32) * eig)
    queries = l2_normalize_f32(0.78 * dc[None, :] + 0.36 * topics[q_t] + 0.50 * q_noise)

    n_pos = min(10, max(1, n_docs // max(1, n_queries * 4)))
    n_hn = min(24, max(2, n_docs // max(1, n_queries * 2) - n_pos))
    for qi in range(n_queries):
        slots = rng.choice(n_docs, size=min(n_pos + n_hn, n_docs), replace=False)
        for j, idx in enumerate(slots[:n_pos]):
            alpha = np.float32(0.60 - 0.024 * j)
            v = alpha * queries[qi] + (np.float32(1.0) - alpha) * docs[idx]
            docs[idx] = v / max(float(np.linalg.norm(v)), 1e-12)
        for j, idx in enumerate(slots[n_pos:]):
            alpha = np.float32(0.34 - 0.004 * j)
            v = alpha * queries[qi] + (np.float32(1.0) - alpha) * docs[idx]
            docs[idx] = v / max(float(np.linalg.norm(v)), 1e-12)
    return docs, queries


def _recall_ndcg_at_k(
    pred_scores: np.ndarray,
    exact_scores: np.ndarray,
    *,
    k: int = 10,
    rerank_top_r: int = 100,
) -> tuple[float, float, float, float]:
    q_n, n_items = pred_scores.shape
    eff_k = min(k, n_items)
    eff_r = min(max(eff_k, rerank_top_r), n_items)
    discounts = 1.0 / np.log2(np.arange(2, eff_k + 2, dtype=np.float64))
    idcg = float(np.sum(np.arange(eff_k, 0, -1, dtype=np.float64) * discounts))

    raw_recs, raw_ndcgs, rr_recs, rr_ndcgs = [], [], [], []
    for qi in range(q_n):
        erow = exact_scores[qi]
        prow = pred_scores[qi]
        gt_part = np.argpartition(-erow, eff_k - 1)[:eff_k] if eff_k < n_items else np.arange(n_items)
        gt_ids = gt_part[np.lexsort((gt_part, -erow[gt_part]))]
        rel_map = {int(d): float(eff_k - r) for r, d in enumerate(gt_ids)}
        gt_set = set(rel_map)

        p_part = np.argpartition(-prow, eff_k - 1)[:eff_k] if eff_k < n_items else np.arange(n_items)
        p_ids = p_part[np.lexsort((p_part, -prow[p_part]))]
        raw_recs.append(len({int(x) for x in p_ids} & gt_set) / float(eff_k))
        raw_ndcgs.append(sum(rel_map.get(int(d), 0.0) * discounts[r] for r, d in enumerate(p_ids)) / idcg)

        cand = np.argpartition(-prow, eff_r - 1)[:eff_r] if eff_r < n_items else np.arange(n_items)
        rr_ids = cand[np.lexsort((cand, -erow[cand]))[:eff_k]]
        rr_recs.append(len({int(x) for x in rr_ids} & gt_set) / float(eff_k))
        rr_ndcgs.append(sum(rel_map.get(int(d), 0.0) * discounts[r] for r, d in enumerate(rr_ids)) / idcg)

    return (
        float(np.mean(raw_recs)),
        float(np.mean(raw_ndcgs)),
        float(np.mean(rr_recs)),
        float(np.mean(rr_ndcgs)),
    )


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_fwht128x2_orthogonality_and_exact_inverse(dim: int) -> None:
    rng = np.random.default_rng(100 + dim)
    x = l2_normalize_f32(rng.standard_normal((24, dim)).astype(np.float32))
    r1, r2 = make_fwht_signs(dim, seed=2026)
    y = fwht128x2(x, r1, r2)
    assert y.shape == x.shape and y.dtype == np.float32

    gram_err = float(np.max(np.abs((y @ y.T) - (x @ x.T))))
    assert gram_err < 1e-5

    x_rec = fwht128x2_inverse(y, r1, r2)
    inv_err = float(np.max(np.abs(x_rec - x)))
    assert inv_err < 1e-5

    # 1D input support
    y1 = fwht128x2(x[0], r1, r2)
    assert y1.shape == (dim,)
    assert float(np.max(np.abs(y1 - y[0]))) < 1e-5


def test_fwht128x2_rejects_invalid_dim() -> None:
    for bad_dim in (0, 70, 100, 385):
        with pytest.raises(ValueError, match="128"):
            make_fwht_signs(bad_dim)


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b"])
def test_vpack_v3_dense_roundtrip_zero_copy_and_metal_cpu_parity(
    tmp_path: Path,
    dim: int,
    codec: str,
) -> None:
    n_docs = 96
    n_q = 6
    docs, queries = _make_anisotropic_dense(n_docs, dim, n_queries=n_q, seed=500 + dim)
    rids_per_doc: list[list[int]] = [[10, 20], [55]] + [[100 + i * 3] for i in range(2, n_docs)]

    # Test both inline rerank store and external sidecar rerank store
    for use_sidecar in (False, True):
        suffix = "sidecar" if use_sidecar else "inline"
        vp_path = tmp_path / f"dense_{codec}_{dim}_{suffix}.vpack"
        digest = write_vpack(
            vp_path,
            docs,
            rids_per_doc,
            mode=codec,
            pack_sha256="sha256:" + "1" * 64,
            pack_id="urn:ref:vocabulary-pack:" + "2" * 64,
            source_manifest_digest="sha256:" + "3" * 64,
            model_id="fast-silicon/test-v3",
            fwht_seed=2026 + dim,
            include_rerank_fp16=True,
            rerank_sidecar=use_sidecar,
            pq_iters=8,
            use_metal=False,
        )
        if use_sidecar:
            assert (vp_path.parent / f"{vp_path.stem}.rerank.f16").is_file()
            # Primary .vpack file stays strictly compact (~15x for gw1b/pq4d, ~7.5x for e8_2b)
            fp16_bytes = n_docs * dim * 2
            assert vp_path.stat().st_size < fp16_bytes * 0.55

        with CompactRetrievalSemanticIndex.from_vpack(
            vp_path,
            trusted_sidecar_digest=digest,
            use_metal=False,
        ) as sidx:
            assert sidx.vpack_schema_version == VPACK_V3_SCHEMA_VERSION
            assert sidx.vpack_mode == codec
            assert sidx.mode == codec
            assert sidx.dimensions == dim
            assert sidx.num_docs == n_docs
            assert sidx.num_windows == n_docs
            assert not sidx.is_multi_window
            assert sidx.compressed_index is not None
            cidx = sidx.compressed_index

            # Verify E8 D_8 even-parity invariant on packed codes
            if codec == "e8_2b":
                u_unp, _ = unpack_e8_2b_codes_np(cidx.codes_u32)
                assert int(np.sum((np.sum(u_unp, axis=-1) & 1) != 0)) == 0

            # Prove 100% zero-copy mmap for all primary arrays
            assert sidx._mm is not None
            mm_u8 = np.frombuffer(sidx._mm, dtype=np.uint8)
            try:
                assert np.shares_memory(cidx.mu_f32, mm_u8)
                assert np.shares_memory(cidx.codes_u32, mm_u8)
                assert np.shares_memory(sidx._rid_offsets, mm_u8)
                assert np.shares_memory(sidx._rids, mm_u8)
                assert np.shares_memory(sidx._rid_to_vidx_u32, mm_u8)
                if codec == "gw1b_fwht":
                    assert cidx.norms_f16 is not None and np.shares_memory(cidx.norms_f16, mm_u8)
                elif codec == "pq4d_c16":
                    assert cidx.codebook_f32 is not None and np.shares_memory(cidx.codebook_f32, mm_u8)
                    assert cidx.scale_bias_f16 is not None and np.shares_memory(cidx.scale_bias_f16, mm_u8)
                else:
                    assert cidx.scale_bias_f16 is not None and np.shares_memory(cidx.scale_bias_f16, mm_u8)
                if not use_sidecar:
                    assert cidx.rerank_fp16 is not None and np.shares_memory(cidx.rerank_fp16, mm_u8)
                else:
                    assert sidx._vpack_handle is not None and sidx._vpack_handle._rerank_mm is not None
                    rr_u8 = np.frombuffer(sidx._vpack_handle._rerank_mm, dtype=np.uint8)
                    try:
                        assert cidx.rerank_fp16 is not None and np.shares_memory(cidx.rerank_fp16, rr_u8)
                    finally:
                        del rr_u8
            finally:
                del mm_u8

            # Score parity: CPU vs Metal (when Metal GPU is available)
            cpu_scores = cidx.score_dense(queries, use_metal=False)
            assert cpu_scores.shape == (n_q, n_docs) and cpu_scores.dtype == np.float32
            assert np.all(np.isfinite(cpu_scores))
            if metal_available():
                mtl_scores = cidx.score_dense(queries, use_metal=True)
                max_diff = float(np.max(np.abs(mtl_scores - cpu_scores)))
                assert max_diff <= PARITY_TOL, (
                    f"Dense parity failed for {codec} D={dim}: {max_diff:.3e} > {PARITY_TOL}"
                )

            # Deduplicated multi-RID retrieval on doc 0 -> rids [10, 20]
            hits0 = sidx.search_rids(docs[0], top_k=5, min_cosine=0.50)
            assert len(hits0) >= 2
            assert {hits0[0][0], hits0[1][0]} == {10, 20}
            assert hits0[0][1] > 0.99 and hits0[1][1] > 0.99

            # vector_for_rid O(1) reconstruction + invalid rid handling
            rec0 = sidx.vector_for_rid(10)
            assert rec0 is not None and rec0.shape == (dim,) and rec0.dtype == np.float32
            assert float(np.dot(rec0, docs[0])) > 0.999
            assert sidx.vector_for_rid(77) is None
            assert sidx.vector_for_rid(-1) is None
            assert sidx.vector_for_rid(True) is None

        # Post-close safety
        sidx.close()
        assert sidx.nbytes == 0
        with pytest.raises(ValueError, match="closed"):
            sidx.search_rids(docs[0], top_k=1)

    # Also verify Stage-1-only `.vpack v3` (include_rerank_fp16=False) reconstructs via inverse FWHT
    s1_path = tmp_path / f"dense_{codec}_{dim}_stage1_only.vpack"
    write_vpack_v3(s1_path, docs, rids_per_doc, codec=codec, include_rerank_fp16=False, pq_iters=6, use_metal=False)
    with CompactRetrievalSemanticIndex.from_vpack(s1_path, use_metal=False) as sidx_s1:
        assert sidx_s1.compressed_index is not None and sidx_s1.compressed_index.rerank_fp16 is None
        rec_approx = sidx_s1.vector_for_rid(10)
        assert rec_approx is not None and rec_approx.shape == (dim,)
        assert np.isclose(float(np.linalg.norm(rec_approx)), 1.0, atol=1e-4)
        assert float(np.dot(rec_approx, docs[0])) > 0.60


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b"])
def test_vpack_v3_maxsim_ragged_roundtrip_and_metal_cpu_parity(
    tmp_path: Path,
    dim: int,
    codec: str,
) -> None:
    rng = np.random.default_rng(900 + dim)
    n_docs = 40
    # Ragged lengths including a 0-token empty document at doc_idx=5!
    lengths = [int(rng.integers(2, 9)) for _ in range(n_docs)]
    lengths[5] = 0
    doc_offsets = np.zeros(n_docs + 1, dtype=np.int32)
    np.cumsum(lengths, out=doc_offsets[1:])
    n_toks = int(doc_offsets[-1])

    dc = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    raw_toks = 0.72 * dc[None, :] + 0.55 * l2_normalize_f32(rng.standard_normal((n_toks, dim)).astype(np.float32))
    doc_toks = l2_normalize_f32(raw_toks)

    # Plant strong multi-token needle in doc 12 for a 32-token query
    q32 = l2_normalize_f32(0.72 * dc[None, :] + 0.55 * l2_normalize_f32(rng.standard_normal((32, dim)).astype(np.float32)))
    j0, j1 = int(doc_offsets[12]), int(doc_offsets[13])
    for t_off in range(j1 - j0):
        doc_toks[j0 + t_off] = l2_normalize_f32(0.92 * q32[t_off % 32] + 0.08 * doc_toks[j0 + t_off])

    rids_per_doc = [[1000 + d] for d in range(n_docs)]
    vp_path = tmp_path / f"maxsim_{codec}_{dim}.vpack"
    digest = write_vpack(
        vp_path,
        doc_toks,
        rids_per_doc,
        mode=codec,
        doc_offsets=doc_offsets,
        pack_sha256="sha256:" + "a" * 64,
        source_manifest_digest="sha256:" + "b" * 64,
        model_id="fast-pplx/test-maxsim",
        include_rerank_fp16=True,
        rerank_sidecar=True,
        pq_iters=8,
        use_metal=False,
    )

    with CompactRetrievalSemanticIndex.from_vpack(vp_path, trusted_sidecar_digest=digest) as sidx:
        assert sidx.vpack_schema_version == VPACK_V3_SCHEMA_VERSION
        assert sidx.is_multi_window
        assert sidx.num_docs == n_docs
        assert sidx.num_windows == n_toks
        assert sidx._rerank_top_r == 32
        cidx = sidx.compressed_index
        assert cidx is not None and cidx.doc_offsets_i32 is not None

        # Zero-copy doc_offsets_i32 check
        assert sidx._mm is not None
        mm_u8 = np.frombuffer(sidx._mm, dtype=np.uint8)
        try:
            assert np.shares_memory(cidx.doc_offsets_i32, mm_u8)
        finally:
            del mm_u8

        # Check Q_toks = 1, 17, 32, and 40 (> 32 chunked path) for Metal vs CPU parity <= 1e-3
        q40 = np.concatenate([q32, q32[:8]], axis=0)
        for q_toks in (q32[:1], q32[:17], q32, q40):
            sc_cpu = cidx.score_maxsim(q_toks, use_metal=False)
            assert sc_cpu.shape == (n_docs,)
            assert sc_cpu[5] <= -1e29  # empty doc sentinel preserved
            if metal_available():
                sc_mtl = cidx.score_maxsim(q_toks, use_metal=True)
                valid_mask = np.arange(n_docs) != 5
                max_diff = float(np.max(np.abs(sc_mtl[valid_mask] - sc_cpu[valid_mask])))
                assert max_diff <= PARITY_TOL, (
                    f"MaxSim parity failed for {codec} D={dim} Q={q_toks.shape[0]}: "
                    f"{max_diff:.3e} > {PARITY_TOL}"
                )
                assert sc_mtl[5] <= -1e29

        # End-to-end search_maxsim_rids finds planted doc 12 (rid=1012) at rank 0
        hits = sidx.search_maxsim_rids(q32, top_k=5, rerank_top_r=32, use_metal=False)
        assert hits and hits[0][0] == 1012
        # Single-vector search_rids also works on multi-vector v3 indexes
        hits_1d = sidx.search_rids(q32[0], top_k=5, min_cosine=0.5)
        assert hits_1d and hits_1d[0][0] == 1012
        # Empty doc 5 -> vector_for_rid returns None
        assert sidx.vector_for_rid(1005) is None
        assert sidx.vector_for_rid(1012) is not None


@pytest.mark.parametrize("v2_mode,expected_idx_mode", [
    ("binary_i8", "binary_int8"),
    ("ivf_i8", "int8"),
    ("flat_f16", "fp16"),
])
def test_vpack_v2_strict_backward_compatibility_bit_identical(
    tmp_path: Path,
    v2_mode: str,
    expected_idx_mode: str,
) -> None:
    dim = 128
    n_vecs = 32
    rng = np.random.default_rng(777)
    vecs = l2_normalize_f32(rng.standard_normal((n_vecs, dim)).astype(np.float32))
    rids = [[10, 11], [20]] + [[30 + i] for i in range(2, n_vecs)]

    p_new = tmp_path / f"v2_{v2_mode}_new.vpack"
    digest = write_vpack(
        p_new,
        vecs,
        rids,
        mode=v2_mode,
        pack_sha256="sha256:" + "a" * 64,
        pack_id="urn:ref:pack:v2",
        source_manifest_digest="sha256:" + "b" * 64,
        model_id="BAAI/bge-small-en-v1.5",
    )

    raw = p_new.read_bytes()
    assert raw[:8] == _VPACK_MAGIC
    hlen = struct.unpack("<Q", raw[8:16])[0]
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    assert hdr["schemaVersion"] == VPACK_V2_SCHEMA_VERSION
    assert hdr["mode"] == v2_mode
    assert f"sha256:{hashlib.sha256(raw).hexdigest()}" == digest

    # Verify binary payload sections are bit-identical to v2 quantizers
    secs = hdr["sections"]
    if v2_mode == "binary_i8":
        q_i8, s_f16 = quantize_int8_symmetric(vecs)
        bin_u8 = pack_binary_bits(vecs, bits=dim)
        off_v = secs["vectors"]["offset"]
        off_s = secs["scales_f16"]["offset"]
        off_b = secs["binary_u8"]["offset"]
        assert raw[off_v : off_v + q_i8.nbytes] == q_i8.tobytes()
        assert raw[off_s : off_s + s_f16.nbytes] == s_f16.tobytes()
        assert raw[off_b : off_b + bin_u8.nbytes] == bin_u8.tobytes()
    elif v2_mode == "ivf_i8":
        q_i8, s_f16 = quantize_int8_symmetric(vecs)
        off_v = secs["vectors"]["offset"]
        off_s = secs["scales_f16"]["offset"]
        assert raw[off_v : off_v + q_i8.nbytes] == q_i8.tobytes()
        assert raw[off_s : off_s + s_f16.nbytes] == s_f16.tobytes()
    else:
        f16 = np.ascontiguousarray(vecs.astype(np.float16))
        off_v = secs["vectors"]["offset"]
        assert raw[off_v : off_v + f16.nbytes] == f16.tobytes()

    with CompactRetrievalSemanticIndex.from_vpack(p_new, trusted_sidecar_digest=digest) as sidx:
        assert sidx.vpack_schema_version == VPACK_V2_SCHEMA_VERSION
        assert sidx.mode == expected_idx_mode
        assert sidx.compressed_index is None
        hits = sidx.search_rids(vecs[0], top_k=4, min_cosine=0.50)
        assert {hits[0][0], hits[1][0]} == {10, 11}
        assert hits[0][1] > 0.99
        rec = sidx.vector_for_rid(10)
        assert rec is not None and float(np.dot(rec, vecs[0])) > 0.995


@pytest.mark.parametrize("dim", [384, 768])
def test_vpack_v3_anisotropic_recall_beats_naive_binary_and_hits_99_rerank(dim: int) -> None:
    docs, queries = _make_anisotropic_dense(1024, dim, n_queries=48, seed=2026 + dim)
    exact_gt = (queries @ docs.T).astype(np.float32)

    # Naive `.vpack` binary (`pack_binary_bits` Hamming similarity on raw anisotropic vectors)
    d_bits = pack_binary_bits(docs, bits=dim)
    q_bits = pack_binary_bits(queries, bits=dim)
    bitwise_count = getattr(np, "bitwise_count", None)
    naive_scores = np.empty((queries.shape[0], docs.shape[0]), dtype=np.float32)
    for qi in range(queries.shape[0]):
        x = np.bitwise_xor(d_bits, q_bits[qi : qi + 1])
        ham = np.sum(bitwise_count(x), axis=1) if bitwise_count is not None else np.unpackbits(x, axis=1).sum(axis=1)
        naive_scores[qi] = float(dim) - 2.0 * ham.astype(np.float32)
    naive_r10, _, _, _ = _recall_ndcg_at_k(naive_scores, exact_gt, k=10, rerank_top_r=100)

    for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b"):
        idx = CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=True, pq_iters=10, use_metal=False)
        scores = idx.score_dense(queries, use_metal=False)
        raw_r10, _, rr_r10, rr_ndcg = _recall_ndcg_at_k(scores, exact_gt, k=10, rerank_top_r=100)
        if codec == "gw1b_fwht":
            lift_pp = (raw_r10 - naive_r10) * 100.0
            assert lift_pp >= 15.0, (
                f"Expected gw1b_fwht >= +15 pp over naive binary at D={dim}, got +{lift_pp:.1f} pp "
                f"(gw={raw_r10:.4f}, naive={naive_r10:.4f})"
            )
            assert idx.compression_ratio_vs_fp16 >= 12.0
        assert rr_r10 >= 0.99 and rr_ndcg >= 0.99, (
            f"{codec} D={dim} failed >=0.99 rerank gate: R@10={rr_r10:.4f}, nDCG@10={rr_ndcg:.4f}"
        )


@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b"])
def test_vpack_v3_empty_and_corrupt_rejection_no_fd_leak(tmp_path: Path, codec: str) -> None:
    dim = 384
    empty_vecs = np.empty((0, dim), dtype=np.float32)
    empty_vp = tmp_path / f"empty_{codec}.vpack"
    digest = write_vpack_v3(empty_vp, empty_vecs, [], codec=codec, use_metal=False)
    with CompactRetrievalSemanticIndex.from_vpack(empty_vp, trusted_sidecar_digest=digest) as sidx:
        assert sidx.num_docs == 0
        assert sidx.search_rids(np.ones(dim, dtype=np.float32), top_k=5, min_cosine=0.0) == []
        assert sidx.vector_for_rid(0) is None

    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    vecs = l2_normalize_f32(np.random.default_rng(1).standard_normal((8, dim)).astype(np.float32))
    valid_vp = tmp_path / f"valid_{codec}.vpack"
    write_vpack_v3(valid_vp, vecs, [[i] for i in range(8)], codec=codec, use_metal=False)
    valid_bytes = valid_vp.read_bytes()

    # Corrupt digest
    with pytest.raises(ValueError, match="digest mismatch"):
        open_vpack_v3(valid_vp, trusted_sidecar_digest="sha256:" + "0" * 64)

    # Truncated file
    trunc_vp = tmp_path / f"trunc_{codec}.vpack"
    trunc_vp.write_bytes(valid_bytes[:-32])
    with pytest.raises(ValueError, match="bounds invalid"):
        CompactRetrievalSemanticIndex.from_vpack(trunc_vp)

    # Symlink rejected
    sym_vp = tmp_path / f"sym_{codec}.vpack"
    sym_vp.symlink_to(valid_vp)
    with pytest.raises(ValueError, match="symlink"):
        CompactRetrievalSemanticIndex.from_vpack(sym_vp)

    # Unaligned section offset rejected
    hlen = struct.unpack("<Q", valid_bytes[8:16])[0]
    hdr = json.loads(valid_bytes[16 : 16 + hlen].decode("utf-8"))
    orig_body = min(s["offset"] for s in hdr["sections"].values())
    hdr["sections"]["mu_f32"]["offset"] += 2
    new_h = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    unaligned_vp = tmp_path / f"unaligned_{codec}.vpack"
    unaligned_vp.write_bytes(
        _VPACK_MAGIC
        + struct.pack("<Q", len(new_h))
        + new_h
        + b"\x00" * (orig_body - (16 + len(new_h)))
        + valid_bytes[orig_body:]
        + b"\x00" * 64
    )
    with pytest.raises(ValueError, match="4-byte aligned"):
        CompactRetrievalSemanticIndex.from_vpack(unaligned_vp)

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before


def test_fast_shared_lazy_exports_and_retrieval_index_helpers() -> None:
    assert VALID_COMPRESSED_CODECS == frozenset({"gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4", "e8q_c4"})
    # Lazy exports on fast_shared
    assert fast_shared.CompressedVPackIndex is CompressedVPackIndex
    assert fast_shared.write_vpack_v3 is write_vpack_v3
    assert fast_shared.open_vpack_v3 is open_vpack_v3
    assert fast_shared.fwht128x2 is fwht128x2

    rng = np.random.default_rng(123)
    vecs = l2_normalize_f32(rng.standard_normal((40, 384)).astype(np.float32))
    offs = np.array([0, 8, 16, 24, 32, 40], dtype=np.int32)
    idx = build_compressed_index(vecs, codec="gw1b_fwht", doc_offsets=offs, use_metal=False)

    d_sc = score_compressed_dense(idx, vecs[0], use_metal=False)
    assert d_sc.shape == (40,)
    top_i, top_s = search_compressed_dense(idx, vecs[0], k=3, rerank_top_r=16, use_metal=False)
    assert int(top_i[0]) == 0 and float(top_s[0]) > 0.99

    q_toks = vecs[16:24]  # Exact tokens of doc 2
    ms_sc = score_compressed_maxsim(idx, q_toks, use_metal=False)
    assert ms_sc.shape == (5,)
    ms_i, ms_s = search_compressed_maxsim(idx, q_toks, k=2, rerank_top_r=4, use_metal=False)
    assert int(ms_i[0]) == 2 and float(ms_s[0]) > 7.9


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_gw1b_4bq_rabitq_zero_rebuild_parity_and_recall_lift(dim: int) -> None:
    """Verify `fs-moi3` 4-bit RaBitQ asymmetric query scorer matches CPU/Metal and lifts recall with zero rebuild."""
    from fast_shared.vpack_compressed import (
        gw1b_4bq_dense_score_metal,
        gw1b_4bq_score_dense_cpu,
        pack_sign_bits_u32,
        quantize_query_4bit_planes_cpu,
        quantize_query_4bit_planes_mlx,
    )

    assert fast_shared.gw1b_4bq_score_dense_cpu is gw1b_4bq_score_dense_cpu
    assert fast_shared.gw1b_4bq_dense_score_metal is gw1b_4bq_dense_score_metal
    assert fast_shared.quantize_query_4bit_planes_cpu is quantize_query_4bit_planes_cpu
    assert fast_shared.quantize_query_4bit_planes_mlx is quantize_query_4bit_planes_mlx

    docs, queries = _make_anisotropic_dense(512, dim, n_queries=32, seed=404 + dim)
    exact_gt = (queries @ docs.T).astype(np.float32)

    idx = CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=True, use_metal=False)
    # Zero-rebuild comparison: identical on-disk codes_u32 & norms_f16 scored with 1bQ vs 4bQ
    sc_1b = idx.score_dense(queries, use_metal=False, query_bits=1)
    sc_4b = idx.score_dense(queries, use_metal=False, query_bits=4)
    sc_def = idx.score_dense(queries, use_metal=False)
    assert np.array_equal(sc_def, sc_4b)

    corr_1b = float(np.mean([np.corrcoef(exact_gt[q], sc_1b[q])[0, 1] for q in range(queries.shape[0])]))
    corr_4b = float(np.mean([np.corrcoef(exact_gt[q], sc_4b[q])[0, 1] for q in range(queries.shape[0])]))
    raw_1b, _, rr_1b, _ = _recall_ndcg_at_k(sc_1b, exact_gt, k=10, rerank_top_r=64)
    raw_4b, _, rr_4b, _ = _recall_ndcg_at_k(sc_4b, exact_gt, k=10, rerank_top_r=64)
    assert (1.0 - corr_4b) < 0.65 * (1.0 - corr_1b), (
        f"Expected 4bQ to cut residual corr error >35% at D={dim}: 4b={corr_4b:.4f}, 1b={corr_1b:.4f}"
    )
    assert raw_4b >= raw_1b and rr_4b >= rr_1b

    with pytest.raises(ValueError, match="query_bits"):
        idx.score_dense(queries, use_metal=False, query_bits=2)

    # Adversarial zero-doc, zero-query, odd N, and empty-N checks
    rng = np.random.default_rng(707 + dim)
    d_adv = l2_normalize_f32(rng.standard_normal((257, dim)).astype(np.float32))
    d_adv[0] = 0.0
    q_adv = l2_normalize_f32(rng.standard_normal((3, dim)).astype(np.float32))
    q_adv[1] = 0.0
    mu = d_adv.mean(axis=0).astype(np.float32)
    xc, qc = d_adv - mu[None, :], q_adv - mu[None, :]
    d_rn = np.linalg.norm(xc, axis=1).astype(np.float16)
    q_rn = np.linalg.norm(qc, axis=1).astype(np.float32)
    q_const = (1.0 - 0.5 * q_rn * q_rn).astype(np.float32)
    d_bits = pack_sign_bits_u32(fwht128x2(xc))
    q_rot = fwht128x2(qc)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    ref_cpu = gw1b_4bq_score_dense_cpu(q_planes, q_delta, q_const, d_bits, d_rn, dim)
    assert ref_cpu.shape == (3, 257) and np.all(np.isfinite(ref_cpu))

    # Empty N=0
    empty_cpu = gw1b_4bq_score_dense_cpu(
        q_planes, q_delta, q_const, np.empty((0, dim // 32), dtype=np.uint32), np.empty((0,), dtype=np.float16), dim
    )
    assert empty_cpu.shape == (3, 0)

    if metal_available():
        import mlx.core as mx  # noqa: PLC0415

        q_planes_mx, q_delta_mx = quantize_query_4bit_planes_mlx(mx.array(q_rot, dtype=mx.float32))  # guard: allow-fp32
        mx.eval(q_planes_mx, q_delta_mx)  # guard: allow-eval
        assert np.array_equal(np.array(q_planes_mx), q_planes)
        assert float(np.max(np.abs(np.array(q_delta_mx) - q_delta))) <= 1e-6

        d_bits_mx = mx.array(d_bits, dtype=mx.uint32)
        d_rn_mx = mx.array(d_rn, dtype=mx.float16)
        for qi in range(3):
            got = gw1b_4bq_dense_score_metal(
                q_planes_mx[qi : qi + 1],
                q_delta_mx[qi : qi + 1],
                mx.array([float(q_const[qi])], dtype=mx.float32),  # guard: allow-fp32
                d_bits_mx,
                d_rn_mx,
                dim,
            )
            mx.eval(got)  # guard: allow-eval
            max_diff = float(np.max(np.abs(np.array(got) - ref_cpu[qi])))
            assert max_diff <= 1e-4, f"4bQ Metal vs CPU diff {max_diff:.3e} at D={dim}"

        # End-to-end index score_dense Metal vs CPU parity for BOTH query_bits=4 and query_bits=1
        for qb in (4, 1):
            m_sc = idx.score_dense(queries[:4], use_metal=True, query_bits=qb)
            c_sc = idx.score_dense(queries[:4], use_metal=False, query_bits=qb)
            assert float(np.max(np.abs(m_sc - c_sc))) <= PARITY_TOL


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_vpack_v3_gw1b_4bq_qtiled_and_gpu_rerank(dim: int) -> None:
    """Verify `fs-bxwc`: Q-tiled `4bQ` Stage-1 + zero-copy batched FP16 Metal rerank + `n_vecs <= eff_r` bypass."""
    import fast_shared  # noqa: PLC0415
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        gw1b_4bq_dense_batch_score_metal,
        rerank_dense_fp16_batch_metal,
    )

    assert fast_shared.gw1b_4bq_dense_batch_score_metal is gw1b_4bq_dense_batch_score_metal
    assert fast_shared.rerank_dense_fp16_batch_metal is rerank_dense_fp16_batch_metal
    if not metal_available():
        return

    import mlx.core as mx  # noqa: PLC0415

    docs, queries = _make_anisotropic_dense(512, dim, n_queries=17, seed=909 + dim)
    idx = CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=True, use_metal=False)

    # Batched Stage-1 parity across non-multiple-of-4 Q=17 + Q=1
    for q_sub in (queries[:1], queries[:17]):
        c_s1 = idx.score_dense(q_sub, use_metal=False, query_bits=4)
        m_s1 = idx.score_dense(q_sub, use_metal=True, query_bits=4)
        assert float(np.max(np.abs(m_s1 - c_s1))) <= 1e-4

        # Zero-copy batched rerank exact parity on identical candidate IDs
        cand_ids = np.stack([np.argpartition(-c_s1[i], 63)[:64].astype(np.int32) for i in range(q_sub.shape[0])], axis=0)
        assert idx.rerank_fp16 is not None
        rr_mx = mx.array(idx.rerank_fp16, dtype=mx.float16)
        got_rr = rerank_dense_fp16_batch_metal(
            mx.array(q_sub, dtype=mx.float16), rr_mx, mx.array(cand_ids, dtype=mx.uint32), dim
        )
        mx.eval(got_rr)  # guard: allow-eval
        got_rr_np = np.array(got_rr, dtype=np.float32)
        for i in range(q_sub.shape[0]):
            ref_rr = idx.rerank_fp16[cand_ids[i]].astype(np.float32) @ q_sub[i].astype(np.float16).astype(np.float32)
            assert float(np.max(np.abs(got_rr_np[i] - ref_rr))) <= 1e-3

    # End-to-end search_dense GPU vs CPU: both rerank_top_r < N (normal) and rerank_top_r >= N (exact bypass)
    for top_r in (64, 1024):
        ci, cs = idx.search_dense(queries[:9], k=10, rerank_top_r=top_r, use_metal=False, query_bits=4)
        gi, gs = idx.search_dense(queries[:9], k=10, rerank_top_r=top_r, use_metal=True, query_bits=4)
        assert ci.shape == gi.shape == (9, 10)
        assert float(np.max(np.abs(cs - gs))) <= 1e-3
        # Top-1 exact match on anisotropic queries
        assert float(np.mean(ci[:, 0] == gi[:, 0])) >= 0.99

    # Stage-1-only GPU search_dense (rerank_fp16=None)
    idx_s1 = CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    ci_s1, cs_s1 = idx_s1.search_dense(queries[:5], k=10, use_metal=False, query_bits=4)
    gi_s1, gs_s1 = idx_s1.search_dense(queries[:5], k=10, use_metal=True, query_bits=4)
    assert float(np.max(np.abs(cs_s1 - gs_s1))) <= 1e-4
    assert np.array_equal(ci_s1, gi_s1)


def test_vpack_v3_l5_r4_pack_unpack_bytes_and_lattice_cert() -> None:
    """Verify `fs-y0ei` `l5_r4` exact byte counts, bit-exact pack/unpack, and `L_5` membership."""
    from fast_shared.l5_lattice import is_in_l5_int  # noqa: PLC0415
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        L5_DIM,
        L5_R4_WORDS_PER_128D,
        VALID_VPACK_V3_CODECS,
        dequantize_l5_r4,
        encode_l5_r4,
        l5_r4_words_per_vec,
        pack_l5_r4_codes_np,
        unpack_l5_r4_codes_np,
    )

    assert "l5_r4" in VALID_VPACK_V3_CODECS

    expected_total_bytes = {128: 48, 384: 136, 512: 180, 768: 268, 1024: 356}
    for dim, exp_bytes in expected_total_bytes.items():
        n_words = l5_r4_words_per_vec(dim)
        assert n_words == (dim // 128) * L5_R4_WORDS_PER_128D
        assert n_words * 4 + 4 == exp_bytes

    rng = np.random.default_rng(202612)
    for dim, n_list in ((128, (0, 1, 7)), (384, (0, 1, 7, 64, 133)), (512, (0, 1, 17, 133)), (1024, (0, 1, 7))):
        n_words = l5_r4_words_per_vec(dim)
        for n_vecs in n_list:
            x = rng.standard_normal((n_vecs, dim)).astype(np.float32) * np.float32(0.15)
            codes, sb = encode_l5_r4(x, symmetric=True, encoder="B2_4x2", use_metal=False)
            assert codes.shape == (n_vecs, n_words) and codes.dtype == np.uint32
            assert sb.shape == (n_vecs, 2) and sb.dtype == np.float16

            p_int, z_u8, h_u8, m_u8, a_u16, q6_u8 = unpack_l5_r4_codes_np(codes, dim=dim)
            assert p_int.shape == (n_vecs, dim // L5_DIM, L5_DIM)
            repacked = pack_l5_r4_codes_np(z_u8, h_u8, m_u8, a_u16, subgain_q6=q6_u8)
            assert np.array_equal(repacked, codes)

            if n_vecs > 0:
                assert int(np.min(p_int)) >= 0 and int(np.max(p_int)) <= 15
                assert bool(np.all(is_in_l5_int(p_int.reshape(-1, L5_DIM), k_level=5)))
                d_hat, bias = dequantize_l5_r4(codes, sb, dim=dim)
                assert d_hat.shape == (n_vecs, dim) and d_hat.dtype == np.float32
                assert bias.shape == (n_vecs,) and np.all(np.isfinite(d_hat)) and np.all(np.isfinite(bias))
                # Bias must match -0.5 * ||d_hat||^2 up to FP16 rounding
                expected_bias = (-0.5 * np.sum(d_hat * d_hat, axis=-1)).astype(np.float16).astype(np.float32)
                assert float(np.max(np.abs(bias - expected_bias))) <= 1e-2

    # Fast B2_1x1 encoder also produces certified L_5 integer codewords
    x_fast = rng.standard_normal((19, 512)).astype(np.float32) * np.float32(0.15)
    c_fast, sb_fast = encode_l5_r4(x_fast, encoder="B2_1x1", use_metal=False)
    p_fast, *_ = unpack_l5_r4_codes_np(c_fast, dim=512)
    assert c_fast.shape == (19, 44) and sb_fast.shape == (19, 2)
    assert bool(np.all(is_in_l5_int(p_fast.reshape(-1, L5_DIM), k_level=5)))

    with pytest.raises(ValueError, match="128"):
        encode_l5_r4(np.zeros((2, 100), dtype=np.float32), use_metal=False)
    with pytest.raises(ValueError, match="encoder"):
        encode_l5_r4(np.zeros((2, 128), dtype=np.float32), encoder="invalid", use_metal=False)  # type: ignore[arg-type]


def test_vpack_v3_l5_r4_cpu_score_parity_and_quality_vs_e8() -> None:
    """Verify `l5_r4` CPU score parity vs exact FP32 dequant dot product and SQNR lift over `e8_2b`."""
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        dequantize_e8_2b,
        dequantize_l5_r4,
        encode_l5_r4,
        l5_r4_score_dense_cpu,
        prepare_queries_cpu,
    )

    dim = 512
    docs, queries = _make_anisotropic_dense(256, dim, n_queries=32, seed=8080)
    exact_gt = (queries @ docs.T).astype(np.float32)

    idx_e8 = CompressedVPackIndex.build(docs, codec="e8_2b", include_rerank_fp16=True, use_metal=False)
    idx_l5 = CompressedVPackIndex.build(docs, codec="l5_r4", include_rerank_fp16=True, use_metal=False)

    assert idx_l5.l5_compand_mode == "dg_55_75"
    assert idx_l5.codes_u32.shape == (256, 44)
    assert idx_l5.scale_bias_f16 is not None and idx_l5.scale_bias_f16.shape == (256, 2)
    assert idx_l5.nbytes == dim * 4 + 256 * 180

    # Exact parity between l5_r4_score_dense_cpu and FP32 dequantized dot product
    q_rot, _, _, q_const = prepare_queries_cpu(queries, idx_l5.mu_f32, idx_l5._r1_f32, idx_l5._r2_f32)
    d_hat_l5, bias_l5 = dequantize_l5_r4(
        idx_l5.codes_u32, idx_l5.scale_bias_f16, dim=dim, compand_mode=idx_l5.l5_compand_mode
    )
    ref_scores = (q_const[:, None] + q_rot @ d_hat_l5.T + bias_l5[None, :]).astype(np.float32)
    got_scores = l5_r4_score_dense_cpu(
        q_rot, q_const, idx_l5.codes_u32, idx_l5.scale_bias_f16, compand_mode=idx_l5.l5_compand_mode
    )
    assert float(np.max(np.abs(got_scores - ref_scores))) <= 1e-5

    # Compare SQNR in centered-rotated space: l5_r4 must strongly beat e8_2b
    d_c_rot = fwht128x2(docs - idx_l5.mu_f32[None, :], idx_l5._r1_f32, idx_l5._r2_f32)
    assert idx_e8.scale_bias_f16 is not None
    d_hat_e8, _ = dequantize_e8_2b(idx_e8.codes_u32, idx_e8.scale_bias_f16)
    sig_pow = float(np.sum(d_c_rot.astype(np.float64) ** 2))
    sqnr_e8 = 10.0 * np.log10(sig_pow / max(float(np.sum((d_c_rot - d_hat_e8).astype(np.float64) ** 2)), 1e-18))
    sqnr_l5 = 10.0 * np.log10(sig_pow / max(float(np.sum((d_c_rot - d_hat_l5).astype(np.float64) ** 2)), 1e-18))
    assert sqnr_l5 >= sqnr_e8 + 2.5, f"Expected l5_r4 SQNR >= e8_2b + 2.5 dB, got {sqnr_l5:.2f} vs {sqnr_e8:.2f}"

    sc_e8 = idx_e8.score_dense(queries, use_metal=False)
    sc_l5 = idx_l5.score_dense(queries, use_metal=False)
    raw_e8, _, _, _ = _recall_ndcg_at_k(sc_e8, exact_gt, k=10, rerank_top_r=64)
    raw_l5, _, rr_l5, ndcg_l5 = _recall_ndcg_at_k(sc_l5, exact_gt, k=10, rerank_top_r=64)
    assert raw_l5 >= raw_e8
    assert rr_l5 >= 0.99 and ndcg_l5 >= 0.99

    # Adversarial zero-vector row + N=0 / N=1 / N=133 boundaries
    rng = np.random.default_rng(4242)
    x_adv = rng.standard_normal((133, 384)).astype(np.float32) * np.float32(0.1)
    x_adv[0] = 0.0
    c_adv, sb_adv = encode_l5_r4(x_adv, use_metal=False)
    q_adv = rng.standard_normal((3, 384)).astype(np.float32) * np.float32(0.1)
    qc_adv = np.array([0.8, 0.9, 1.0], dtype=np.float32)
    sc_133 = l5_r4_score_dense_cpu(q_adv, qc_adv, c_adv, sb_adv)
    assert sc_133.shape == (3, 133) and np.all(np.isfinite(sc_133))
    sc_1 = l5_r4_score_dense_cpu(q_adv[:1], qc_adv[:1], c_adv[:1], sb_adv[:1])
    assert sc_1.shape == (1, 1) and float(np.max(np.abs(sc_1[0, 0] - sc_133[0, 0]))) <= 1e-6
    sc_0 = l5_r4_score_dense_cpu(q_adv, qc_adv, c_adv[:0], sb_adv[:0])
    assert sc_0.shape == (3, 0)


@pytest.mark.parametrize("dim", [128, 384, 512, 1024])
def test_vpack_v3_l5_r4_write_open_mmap_roundtrip_and_maxsim(tmp_path: Path, dim: int) -> None:
    """Verify `.vpack v3` `l5_r4` write -> zero-copy mmap read -> search -> reconstruct -> MaxSim."""
    from fast_shared.vpack_compressed import l5_r4_words_per_vec  # noqa: PLC0415

    n_docs = 36
    docs, queries = _make_anisotropic_dense(n_docs, dim, n_queries=4, seed=3100 + dim)
    rids = [[10, 20]] + [[100 + i] for i in range(1, n_docs)]

    for use_sidecar in (False, True):
        vp_path = tmp_path / f"l5_r4_{dim}_{'sidecar' if use_sidecar else 'inline'}.vpack"
        digest = write_vpack_v3(
            vp_path,
            docs,
            rids,
            codec="l5_r4",
            include_rerank_fp16=True,
            rerank_sidecar=use_sidecar,
            use_metal=False,
        )
        with open_vpack_v3(vp_path, trusted_sidecar_digest=digest) as handle:
            assert handle.header["schemaVersion"] == VPACK_V3_SCHEMA_VERSION
            assert handle.header["codec"] == "l5_r4"
            cidx = handle.index
            assert cidx.codec == "l5_r4"
            assert cidx.codes_u32.shape == (n_docs, l5_r4_words_per_vec(dim))
            assert cidx.scale_bias_f16 is not None and cidx.scale_bias_f16.shape == (n_docs, 2)

            assert handle._mm is not None
            mm_u8 = np.frombuffer(handle._mm, dtype=np.uint8)
            try:
                assert np.shares_memory(cidx.mu_f32, mm_u8)
                assert np.shares_memory(cidx.codes_u32, mm_u8)
                assert np.shares_memory(cidx.scale_bias_f16, mm_u8)
                if not use_sidecar:
                    assert cidx.rerank_fp16 is not None and np.shares_memory(cidx.rerank_fp16, mm_u8)
            finally:
                del mm_u8

            top_i, top_s = cidx.search_dense(docs[0], k=3, rerank_top_r=16, use_metal=False)
            assert int(top_i[0]) == 0 and float(top_s[0]) > 0.99
            rec0 = cidx.reconstruct_vector(0)
            assert rec0.shape == (dim,) and float(np.dot(rec0, docs[0])) > 0.999

    # Stage-1-only (no FP16 rerank) reconstructs via inverse FWHT + dequantize_l5_r4
    s1_path = tmp_path / f"l5_r4_{dim}_s1.vpack"
    write_vpack_v3(s1_path, docs, rids, codec="l5_r4", include_rerank_fp16=False, use_metal=False)
    with open_vpack_v3(s1_path) as handle:
        cidx_s1 = handle.index
        assert cidx_s1.rerank_fp16 is None
        rec_s1 = cidx_s1.reconstruct_vector(0)
        assert rec_s1.shape == (dim,) and np.isclose(float(np.linalg.norm(rec_s1)), 1.0, atol=1e-4)
        assert float(np.dot(rec_s1, docs[0])) > 0.85

    # Empty N=0 container round-trip
    empty_path = tmp_path / f"l5_r4_{dim}_empty.vpack"
    empty_digest = write_vpack_v3(empty_path, np.empty((0, dim), dtype=np.float32), [], codec="l5_r4", use_metal=False)
    with open_vpack_v3(empty_path, trusted_sidecar_digest=empty_digest) as handle:
        assert handle.index.num_vectors == 0
        assert handle.index.codes_u32.shape == (0, l5_r4_words_per_vec(dim))
        ei, es = handle.index.search_dense(queries[0], k=3, use_metal=False)
        assert ei.shape == (3,) and int(ei[0]) == -1 and float(es[0]) <= -1e29

    # Ragged multi-vector MaxSim with a 0-token empty document
    if dim == 384:
        offs = np.array([0, 4, 4, 10, 18, 24, 36], dtype=np.int32)
        ms_path = tmp_path / "l5_r4_maxsim_384.vpack"
        write_vpack_v3(ms_path, docs, codec="l5_r4", doc_offsets=offs, include_rerank_fp16=True, use_metal=False)
        with open_vpack_v3(ms_path) as handle:
            cidx_ms = handle.index
            assert cidx_ms.is_multi_vector and cidx_ms.num_docs == 6
            q_toks = docs[10:18]  # Exact tokens of doc 3
            ms_sc = cidx_ms.score_maxsim(q_toks, use_metal=False)
            assert ms_sc.shape == (6,) and ms_sc[1] <= -1e29
            ms_i, _ = cidx_ms.search_maxsim(q_toks, k=2, rerank_top_r=4, use_metal=False)
            assert int(ms_i[0]) == 3


def test_vpack_v3_l5_r4_cpu_only_fallback_to_e8(tmp_path: Path) -> None:
    """Verify AC #3: `l5_r4` cleanly falls back to `e8_2b` on CPU-only hosts when `fallback_to_e8=True`."""
    from fast_shared.vpack_compressed import l5_r4_words_per_vec, resolve_v3_codec  # noqa: PLC0415

    assert resolve_v3_codec("l5_r4", use_metal=False, fallback_to_e8=True) == "e8_2b"
    assert resolve_v3_codec("l5_r4", use_metal=False, fallback_to_e8=False) == "l5_r4"
    assert resolve_v3_codec("gw1b_fwht", use_metal=False, fallback_to_e8=True) == "gw1b_fwht"
    assert resolve_v3_codec("pq4d_c16", use_metal=False, fallback_to_e8=True) == "pq4d_c16"
    assert resolve_v3_codec("e8_2b", use_metal=False, fallback_to_e8=True) == "e8_2b"

    docs, queries = _make_anisotropic_dense(24, 384, n_queries=4, seed=7171)

    idx_fb = CompressedVPackIndex.build(docs, codec="l5_r4", fallback_to_e8=True, use_metal=False)
    assert idx_fb.codec == "e8_2b"
    assert idx_fb.codes_u32.shape == (24, 384 // 16)
    top_i, top_s = idx_fb.search_dense(docs[0], k=3, use_metal=False)
    assert int(top_i[0]) == 0 and float(top_s[0]) > 0.99

    vp_fb = tmp_path / "l5_fallback_e8.vpack"
    write_vpack_v3(vp_fb, docs, codec="l5_r4", fallback_to_e8=True, use_metal=False)
    with open_vpack_v3(vp_fb) as handle:
        assert handle.header["codec"] == "e8_2b"
        assert handle.index.codec == "e8_2b"

    # Without fallback_to_e8, CPU-only host builds and persists native l5_r4
    vp_cpu = tmp_path / "l5_native_cpu.vpack"
    write_vpack_v3(vp_cpu, docs, codec="l5_r4", fallback_to_e8=False, use_metal=False)
    with open_vpack_v3(vp_cpu) as handle:
        assert handle.header["codec"] == "l5_r4"
        assert handle.index.codec == "l5_r4"
        assert handle.index.codes_u32.shape == (24, l5_r4_words_per_vec(384))
        sc = handle.index.score_dense(queries, use_metal=False)
        assert sc.shape == (4, 24) and np.all(np.isfinite(sc))


def test_vpack_v3_l5_r4_metal_parity_and_boundaries() -> None:
    """Verify Metal GPU `l5_r4` encode + `B_sep(reg)` / `A_once` scoring parity (`<= 1e-4`) when Metal is active."""
    if not metal_available():
        return

    import mlx.core as mx  # noqa: PLC0415
    from fast_shared.l5_lattice import is_in_l5_int  # noqa: PLC0415
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        L5_DIM,
        encode_l5_r4,
        l5_r4_dense_score_metal,
        l5_r4_score_dense_cpu,
        unpack_l5_r4_codes_np,
    )

    rng = np.random.default_rng(9191)
    for dim in (128, 384, 512, 768, 1024):
        for n_vecs in (0, 1, 133):
            x = rng.standard_normal((n_vecs, dim)).astype(np.float32) * np.float32(0.15)
            codes, sb = encode_l5_r4(x, symmetric=True, encoder="B2_4x2", use_metal=True)
            if n_vecs > 0:
                p_int, *_ = unpack_l5_r4_codes_np(codes, dim=dim)
                assert bool(np.all(is_in_l5_int(p_int.reshape(-1, L5_DIM), k_level=5)))

            q_rot = rng.standard_normal((2, dim)).astype(np.float32) * np.float32(0.15)
            q_const = np.array([0.85, 0.92], dtype=np.float32)
            ref = l5_r4_score_dense_cpu(q_rot, q_const, codes, sb)

            c_mx = mx.array(codes, dtype=mx.uint32)
            sb_mx = mx.array(sb, dtype=mx.float16)
            for qi in range(2):
                got = l5_r4_dense_score_metal(
                    mx.array(q_rot[qi : qi + 1], dtype=mx.float32),  # guard: allow-fp32
                    mx.array(q_const[qi : qi + 1], dtype=mx.float32),  # guard: allow-fp32
                    c_mx,
                    sb_mx,
                )
                mx.eval(got)  # guard: allow-eval
                got_np = np.array(got, dtype=np.float32)
                assert got_np.shape == (n_vecs,)
                if n_vecs > 0:
                    max_diff = float(np.max(np.abs(got_np - ref[qi])))
                    assert max_diff <= 1e-4, f"l5_r4 Metal vs CPU diff {max_diff:.3e} (D={dim}, N={n_vecs})"

        # End-to-end CompressedVPackIndex Metal vs CPU parity
        docs, queries = _make_anisotropic_dense(133, dim, n_queries=4, seed=9200 + dim)
        idx = CompressedVPackIndex.build(docs, codec="l5_r4", include_rerank_fp16=True, use_metal=True)
        sc_cpu = idx.score_dense(queries, use_metal=False)
        sc_mtl = idx.score_dense(queries, use_metal=True)
        assert float(np.max(np.abs(sc_mtl - sc_cpu))) <= 1e-4


@pytest.mark.parametrize("codec", ["gw1b_fwht", "e8_2b", "pq4d_c16", "l5_r4"])
@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_vpack_v3_universal_qtiled_dense_and_gpu_rerank(codec: str, dim: int) -> None:
    """Verify `fs-7v2y`: Q-tiled Stage-1 & unified GPU FP16 rerank across all 4 `.vpack v3` Dense codecs."""
    if not metal_available():
        return

    docs, queries = _make_anisotropic_dense(512, dim, n_queries=17, seed=1207 + dim)
    idx = CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=True, use_metal=True)
    qb = 1 if codec == "gw1b_fwht" else 4

    # Stage-1 parity across Q=1, odd Q=7, and multi-tile Q=17
    for q_sub in (queries[:1], queries[:7], queries[:17]):
        c_s1 = idx.score_dense(q_sub, use_metal=False, query_bits=qb)
        m_s1 = idx.score_dense(q_sub, use_metal=True, query_bits=qb)
        assert c_s1.shape == m_s1.shape
        assert float(np.max(np.abs(m_s1 - c_s1))) <= 5e-4

    # Unified GPU search_dense parity: both rerank_top_r < N and rerank_top_r >= N exact bypass
    for top_r in (64, 1024):
        ci, cs = idx.search_dense(queries[:9], k=10, rerank_top_r=top_r, use_metal=False, query_bits=qb)
        gi, gs = idx.search_dense(queries[:9], k=10, rerank_top_r=top_r, use_metal=True, query_bits=qb)
        assert ci.shape == gi.shape == (9, 10)
        assert float(np.max(np.abs(cs - gs))) <= 1e-3
        assert float(np.mean(ci[:, 0] == gi[:, 0])) >= 0.99

    # Stage-1-only GPU search_dense (rerank_fp16=None) + empty corpus guard
    idx_s1 = CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=False, use_metal=True)
    ci_s1, cs_s1 = idx_s1.search_dense(queries[:5], k=10, use_metal=False, query_bits=qb)
    gi_s1, gs_s1 = idx_s1.search_dense(queries[:5], k=10, use_metal=True, query_bits=qb)
    assert float(np.max(np.abs(cs_s1 - gs_s1))) <= 5e-4
    assert ci_s1.shape == gi_s1.shape == (5, 10)

    idx_empty = CompressedVPackIndex.build(np.empty((0, dim), dtype=np.float32), codec=codec, use_metal=True)
    ei, es = idx_empty.search_dense(queries[:3], k=10, use_metal=True, query_bits=qb)
    assert ei.shape == (3, 10) and es.shape == (3, 10)


def _rewrite_v3_header(
    src_bytes: bytes,
    mutate_fn: Any,
    *,
    headroom: int = 256,
) -> bytes:
    """Rewrite a `.vpack v3` JSON header with aligned headroom while preserving binary section payloads."""
    orig_hlen = struct.unpack("<Q", src_bytes[8:16])[0]
    hdr = json.loads(src_bytes[16 : 16 + orig_hlen].decode("utf-8"))
    orig_body = min(sec["offset"] for sec in hdr["sections"].values())
    new_body = orig_body + headroom
    for sec in hdr["sections"].values():
        sec["offset"] += headroom
    mutate_fn(hdr)
    new_h = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert 16 + len(new_h) <= new_body
    return (
        _VPACK_MAGIC
        + struct.pack("<Q", len(new_h))
        + new_h
        + b"\x00" * (new_body - (16 + len(new_h)))
        + src_bytes[orig_body:]
    )


def test_vpack_v3_fail_closed_reader_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fail-closed `.vpack v3` reader guards (`nClusters`, finiteness, section overlaps, header bounds)."""
    import fast_shared.vpack_compressed as vpack_mod  # noqa: PLC0415

    dim = 384
    rng = np.random.default_rng(20261208)
    vecs = l2_normalize_f32(rng.standard_normal((8, dim)).astype(np.float32))
    rids = [[10 + i] for i in range(8)]

    base_vp = tmp_path / "base_gw1b.vpack"
    write_vpack_v3(base_vp, vecs, rids, codec="gw1b_fwht", include_rerank_fp16=True, use_metal=False)
    base_bytes = base_vp.read_bytes()

    pq_vp = tmp_path / "base_pq4d.vpack"
    write_vpack_v3(pq_vp, vecs, rids, codec="pq4d_c16", pq_iters=6, include_rerank_fp16=False, use_metal=False)
    pq_bytes = pq_vp.read_bytes()

    empty_vp = tmp_path / "empty_gw1b.vpack"
    write_vpack_v3(empty_vp, np.empty((0, dim), dtype=np.float32), [], codec="gw1b_fwht", use_metal=False)
    empty_bytes = empty_vp.read_bytes()

    opened_mmaps: list[Any] = []
    orig_mmap = vpack_mod.mmap.mmap

    def _tracked_mmap(*args: Any, **kwargs: Any) -> Any:
        mm_obj = orig_mmap(*args, **kwargs)
        opened_mmaps.append(mm_obj)
        return mm_obj

    monkeypatch.setattr(vpack_mod.mmap, "mmap", _tracked_mmap)

    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # 1. Valid nClusters == 0 and omitted nClusters (legacy v3 compatibility) open cleanly
    with open_vpack_v3(base_vp) as h_zero:
        assert h_zero.header["nClusters"] == 0
        ref_scores = h_zero.index.score_dense(vecs[0], use_metal=False)

    legacy_vp = tmp_path / "legacy_missing_nclusters.vpack"
    legacy_vp.write_bytes(_rewrite_v3_header(base_bytes, lambda h: h.pop("nClusters", None)))
    with open_vpack_v3(legacy_vp) as h_legacy:
        assert "nClusters" not in h_legacy.header
        leg_scores = h_legacy.index.score_dense(vecs[0], use_metal=False)
        np.testing.assert_array_equal(leg_scores, ref_scores)

    # 2. Mutated nClusters == 16 rejected loudly via both open_vpack_v3 and CompactRetrievalSemanticIndex
    clustered_vp = tmp_path / "bad_nclusters_16.vpack"
    clustered_vp.write_bytes(_rewrite_v3_header(base_bytes, lambda h: h.__setitem__("nClusters", 16)))
    with pytest.raises(ValueError, match="nClusters == 0"):
        open_vpack_v3(clustered_vp)
    with pytest.raises(ValueError, match="nClusters == 0"):
        CompactRetrievalSemanticIndex.from_vpack(clustered_vp)

    # 3. Negative and non-int nClusters rejected loudly
    for tag, bad_val in (
        ("neg", -1),
        ("bool_true", True),
        ("bool_false", False),
        ("str", "0"),
        ("float", 0.0),
        ("none", None),
    ):
        bad_nc_vp = tmp_path / f"bad_nclusters_{tag}.vpack"
        bad_nc_vp.write_bytes(_rewrite_v3_header(base_bytes, lambda h, v=bad_val: h.__setitem__("nClusters", v)))
        with pytest.raises(ValueError, match="nClusters"):
            open_vpack_v3(bad_nc_vp)

    # 4. Corrupted mu_f32 containing NaN / +inf / -inf rejected with zero FD/mmap leak
    base_hlen = struct.unpack("<Q", base_bytes[8:16])[0]
    base_hdr = json.loads(base_bytes[16 : 16 + base_hlen].decode("utf-8"))
    off_mu = int(base_hdr["sections"]["mu_f32"]["offset"])
    for tag, bad_float in (("nan", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf"))):
        mut = bytearray(base_bytes)
        struct.pack_into("<f", mut, off_mu + 12, bad_float)
        bad_mu_vp = tmp_path / f"bad_mu_{tag}.vpack"
        bad_mu_vp.write_bytes(bytes(mut))
        with pytest.raises(ValueError, match="mu_f32 contains non-finite values"):
            open_vpack_v3(bad_mu_vp)

    # 5. Corrupted pq4d_c16 codebook_f32 containing NaN / +inf rejected with zero FD/mmap leak
    pq_hlen = struct.unpack("<Q", pq_bytes[8:16])[0]
    pq_hdr = json.loads(pq_bytes[16 : 16 + pq_hlen].decode("utf-8"))
    off_cb = int(pq_hdr["sections"]["codebook_f32"]["offset"])
    for tag, bad_float in (("nan", float("nan")), ("pos_inf", float("inf"))):
        mut = bytearray(pq_bytes)
        struct.pack_into("<f", mut, off_cb + 4, bad_float)
        bad_cb_vp = tmp_path / f"bad_cb_{tag}.vpack"
        bad_cb_vp.write_bytes(bytes(mut))
        with pytest.raises(ValueError, match="codebook_f32 contains non-finite values"):
            open_vpack_v3(bad_cb_vp)

    # 6. Overlapping non-empty sections rejected (same start, partial overlap, oversized nbytes, extra section)
    same_start_vp = tmp_path / "overlap_same_start.vpack"
    same_start_vp.write_bytes(
        _rewrite_v3_header(
            base_bytes,
            lambda h: h["sections"]["codes_u32"].__setitem__("offset", h["sections"]["mu_f32"]["offset"]),
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        open_vpack_v3(same_start_vp)

    partial_overlap_vp = tmp_path / "overlap_partial.vpack"
    partial_overlap_vp.write_bytes(
        _rewrite_v3_header(
            base_bytes,
            lambda h: h["sections"]["codes_u32"].__setitem__(
                "offset", h["sections"]["mu_f32"]["offset"] + 1280
            ),
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        open_vpack_v3(partial_overlap_vp)

    oversized_nbytes_vp = tmp_path / "overlap_oversized_nbytes.vpack"
    oversized_nbytes_vp.write_bytes(
        _rewrite_v3_header(
            base_bytes,
            lambda h: h["sections"]["mu_f32"].__setitem__(
                "nbytes",
                (h["sections"]["codes_u32"]["offset"] - h["sections"]["mu_f32"]["offset"]) + 64,
            ),
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        open_vpack_v3(oversized_nbytes_vp)

    extra_overlap_vp = tmp_path / "overlap_extra_section.vpack"
    extra_overlap_vp.write_bytes(
        _rewrite_v3_header(
            base_bytes,
            lambda h: h["sections"].__setitem__(
                "rogue_extra", {"offset": h["sections"]["mu_f32"]["offset"] + 16, "nbytes": 16}
            ),
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        open_vpack_v3(extra_overlap_vp)

    # 7. Section starting inside the header [0, data_start) rejected (recognized, unrecognized, and empty)
    header_collide_vp = tmp_path / "header_collide_mu.vpack"
    header_collide_vp.write_bytes(
        _rewrite_v3_header(base_bytes, lambda h: h["sections"]["mu_f32"].__setitem__("offset", 16))
    )
    with pytest.raises(ValueError, match="overlaps header"):
        open_vpack_v3(header_collide_vp)

    extra_header_collide_vp = tmp_path / "header_collide_extra.vpack"
    extra_header_collide_vp.write_bytes(
        _rewrite_v3_header(
            base_bytes,
            lambda h: h["sections"].__setitem__("rogue_hdr", {"offset": 0, "nbytes": 8}),
        )
    )
    with pytest.raises(ValueError, match="overlaps header"):
        open_vpack_v3(extra_header_collide_vp)

    empty_header_collide_vp = tmp_path / "header_collide_empty_sec.vpack"
    empty_header_collide_vp.write_bytes(
        _rewrite_v3_header(empty_bytes, lambda h: h["sections"]["rids_u32"].__setitem__("offset", 16))
    )
    with pytest.raises(ValueError, match="overlaps header"):
        open_vpack_v3(empty_header_collide_vp)

    # 8. Valid empty N=0 container with zero-length sections sharing an offset opens cleanly
    empty_hlen = struct.unpack("<Q", empty_bytes[8:16])[0]
    empty_hdr = json.loads(empty_bytes[16 : 16 + empty_hlen].decode("utf-8"))
    assert empty_hdr["sections"]["codes_u32"]["nbytes"] == 0
    assert empty_hdr["sections"]["codes_u32"]["offset"] == empty_hdr["sections"]["rid_offsets_u32"]["offset"]
    with open_vpack_v3(empty_vp) as h_empty:
        assert h_empty.index.num_vectors == 0

    # Verify ZERO leaked mmap handles and ZERO leaked file descriptors across all paths
    assert len(opened_mmaps) > 0
    assert all(m.closed for m in opened_mmaps), "Detected leaked unclosed mmap handle after open_vpack_v3 error"
    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before


def test_write_vpack_v3_fixpoint_non_convergence_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `write_vpack_v3` fails loudly if the header-size/offset stabilization loop does not converge."""
    import fast_shared.vpack_compressed as vpack_mod  # noqa: PLC0415

    drift = 0

    def _diverging_align64(offset: int) -> int:
        nonlocal drift
        drift += 64
        return ((offset + 63) & ~63) + drift

    monkeypatch.setattr(vpack_mod, "_align64", _diverging_align64)
    vecs = l2_normalize_f32(np.random.default_rng(77).standard_normal((4, 384)).astype(np.float32))
    out_vp = tmp_path / "non_convergent.vpack"
    with pytest.raises(RuntimeError, match="fixpoint"):
        write_vpack_v3(out_vp, vecs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    assert not out_vp.exists()


@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"])
def test_vpack_v3_vector_space_roundtrip_and_fail_closed_mismatch(
    tmp_path: Path,
    codec: str,
) -> None:
    """Verify fail-closed `.vpack v3` `vectorSpace` tagging, zero-copy mmap round-trip, and mismatch rejection (`fs-8sy6`)."""
    from fast_shared.retrieval_index import (  # noqa: PLC0415
        CompactRetrievalIndex,
        EMB2_Q512_QR_VECTOR_SPACE,
        VALID_VECTOR_SPACES,
        search_engine_compressed_vectors,
    )
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        EMB2_Q512_QR_VECTOR_SPACE as VPACK_EMB2_VS,
        VALID_VECTOR_SPACES as VPACK_VALID_VS,
    )

    assert EMB2_Q512_QR_VECTOR_SPACE == "emb2_q512_qr_v1"
    assert VPACK_EMB2_VS is EMB2_Q512_QR_VECTOR_SPACE
    assert VPACK_VALID_VS == VALID_VECTOR_SPACES == frozenset({"emb2_q512_qr_v1"})

    dim = 512
    n_docs = 24
    docs, queries = _make_anisotropic_dense(n_docs, dim, n_queries=4, seed=4100)
    rids = [[100 + i] for i in range(n_docs)]

    # 1. Legacy untagged file omits `vectorSpace` from JSON header completely
    untagged_vp = tmp_path / f"untagged_{codec}.vpack"
    write_vpack_v3(untagged_vp, docs, rids, codec=codec, include_rerank_fp16=True, use_metal=False)
    raw_u = untagged_vp.read_bytes()
    hdr_u = json.loads(raw_u[16 : 16 + struct.unpack("<Q", raw_u[8:16])[0]].decode("utf-8"))
    assert "vectorSpace" not in hdr_u

    with open_vpack_v3(untagged_vp) as h_u:
        assert h_u.vector_space is None
        assert h_u.index.vector_space is None
        # Untagged query succeeds; tagged query fails closed!
        sc_ok = h_u.index.score_dense(queries, use_metal=False)
        assert sc_ok.shape == (4, n_docs)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            h_u.index.score_dense(queries, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            h_u.index.search_dense(queries, k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            search_engine_compressed_vectors(
                h_u, queries, k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
            )

    # 2. Tagged `emb2_q512_qr_v1` file persists `vectorSpace` and enforces matching query_vector_space
    tagged_vp = tmp_path / f"tagged_{codec}.vpack"
    digest = write_vpack_v3(
        tagged_vp,
        docs,
        rids,
        codec=codec,
        include_rerank_fp16=True,
        rerank_sidecar=(codec == "e8_2b"),
        use_metal=False,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
    )
    raw_t = tagged_vp.read_bytes()
    hdr_t = json.loads(raw_t[16 : 16 + struct.unpack("<Q", raw_t[8:16])[0]].decode("utf-8"))
    assert hdr_t["vectorSpace"] == EMB2_Q512_QR_VECTOR_SPACE

    with open_vpack_v3(tagged_vp, trusted_sidecar_digest=digest) as h_t:
        assert h_t.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        assert h_t.index.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        cidx = h_t.index

        # Matching query_vector_space succeeds across all helpers
        sc = score_compressed_dense(h_t, docs[0], use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        assert sc.shape == (n_docs,)
        ti, ts = search_compressed_dense(
            h_t, docs[0], k=3, rerank_top_r=16, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
        assert int(ti[0]) == 0 and float(ts[0]) > 0.99
        for bypass in (True, False):
            bi, bs = search_engine_compressed_vectors(
                h_t,
                docs[0],
                k=3,
                rerank_top_r=100,
                use_metal=False,
                small_corpus_bypass=bypass,
                query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            )
            assert int(bi[0]) == 0 and float(bs[0]) > 0.99

        # Untagged query (query_vector_space=None) MUST fail closed everywhere (no silent recall collapse!)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            cidx.score_dense(docs[0], use_metal=False)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            cidx.search_dense(docs[0], k=3, use_metal=False)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            score_compressed_dense(h_t, docs[0], use_metal=False)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            search_compressed_dense(h_t, docs[0], k=3, use_metal=False)
        for bypass in (True, False):
            with pytest.raises(ValueError, match="Vector space mismatch"):
                search_engine_compressed_vectors(
                    h_t, docs[0], k=3, rerank_top_r=100, use_metal=False, small_corpus_bypass=bypass
                )
        # 768D query with matching tag still fails closed (no MRL prefix truncation for tagged spaces!)
        q_768 = np.ones((768,), dtype=np.float32)
        with pytest.raises(ValueError, match="MRL prefix truncation is disallowed"):
            search_engine_compressed_vectors(
                h_t, q_768, k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
            )

    # Generic RefSpec reader opening a tagged v3 file also fails closed on untagged search_rids!
    with CompactRetrievalSemanticIndex.from_vpack(tagged_vp, trusted_sidecar_digest=digest) as sidx:
        with pytest.raises(ValueError, match="Vector space mismatch"):
            sidx.search_rids(docs[0], top_k=3)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            sidx.search_rids_batch(docs[:2], top_k=3)

    # Multi-vector MaxSim tagged index also enforces query_vector_space
    if codec == "e8_2b":
        offs = np.array([0, 4, 8, 16, 24], dtype=np.int32)
        mv_idx = CompressedVPackIndex.build(
            docs, codec=codec, doc_offsets=offs, use_metal=False, vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
        q_toks = docs[8:16]
        ms_i, _ = search_compressed_maxsim(
            mv_idx, q_toks, k=2, rerank_top_r=4, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
        assert int(ms_i[0]) == 2
        with pytest.raises(ValueError, match="Vector space mismatch"):
            score_compressed_maxsim(mv_idx, q_toks, use_metal=False)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            search_compressed_maxsim(mv_idx, q_toks, k=2, use_metal=False)

        # CompactRetrievalIndex INT8 with vector_space also fails closed on mismatch
        c_int8 = CompactRetrievalIndex(docs, mode="int8", vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        assert c_int8.vector_space == EMB2_Q512_QR_VECTOR_SPACE and c_int8.dim == 512
        ci, cs = c_int8.search(docs[0], k=3, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        assert int(ci[0]) == 0 and float(cs[0]) > 0.98
        with pytest.raises(ValueError, match="Vector space mismatch"):
            c_int8.search(docs[0], k=3)
        with pytest.raises(ValueError, match="Vector space mismatch"):
            c_int8.score_all(docs[0])
        with pytest.raises(ValueError, match="MRL prefix truncation is disallowed"):
            c_int8.search(np.ones((768,), dtype=np.float32), k=3, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        # Disallow MRL truncation during CompactRetrievalIndex build when vector_space is set
        with pytest.raises(ValueError, match="Cannot MRL-truncate"):
            CompactRetrievalIndex(
                np.ones((4, 768), dtype=np.float32),
                mode="mrl_int8",
                mrl_dim=512,
                vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            )


def test_vpack_v3_vector_space_header_corruption_and_zero_fd_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `open_vpack_v3` & `write_vpack_v3` fail closed on invalid/unknown/wrong-dim `vectorSpace` with zero FD/mmap leak."""
    import fast_shared.vpack_compressed as vpack_mod  # noqa: PLC0415
    from fast_shared.vpack_compressed import EMB2_Q512_QR_VECTOR_SPACE  # noqa: PLC0415

    vecs_512 = l2_normalize_f32(np.random.default_rng(512).standard_normal((8, 512)).astype(np.float32))
    vecs_384 = l2_normalize_f32(np.random.default_rng(384).standard_normal((8, 384)).astype(np.float32))

    # Reject invalid vector_space inputs at write time without leaving artifacts
    for bad_vs in (True, False, 123, "", "   ", " emb2_q512_qr_v1 ", "unknown_space_v1"):
        bad_out = tmp_path / "should_not_exist.vpack"
        with pytest.raises(ValueError, match="vector_space"):
            write_vpack_v3(bad_out, vecs_512, codec="gw1b_fwht", use_metal=False, vector_space=bad_vs)  # type: ignore[arg-type]
        assert not bad_out.exists()

    # Reject dim != 512 for emb2_q512_qr_v1
    with pytest.raises(ValueError, match="requires dim=512"):
        write_vpack_v3(
            tmp_path / "bad_dim.vpack",
            vecs_384,
            codec="gw1b_fwht",
            use_metal=False,
            vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        )

    # Empty N=0 tagged container still fails closed when queried with None
    empty_vp = tmp_path / "empty_tagged.vpack"
    write_vpack_v3(
        empty_vp,
        np.empty((0, 512), dtype=np.float32),
        [],
        codec="gw1b_fwht",
        use_metal=False,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
    )
    with open_vpack_v3(empty_vp) as h_empty:
        assert h_empty.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        with pytest.raises(ValueError, match="Vector space mismatch"):
            h_empty.index.score_dense(vecs_512[0], use_metal=False)

    # Header corruption checks with strict mmap & FD leak tracking
    base_512_vp = tmp_path / "base_512.vpack"
    write_vpack_v3(base_512_vp, vecs_512, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    base_512_bytes = base_512_vp.read_bytes()

    base_384_vp = tmp_path / "base_384.vpack"
    write_vpack_v3(base_384_vp, vecs_384, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    base_384_bytes = base_384_vp.read_bytes()

    opened_mmaps: list[Any] = []
    orig_mmap = vpack_mod.mmap.mmap

    def _tracked_mmap(*args: Any, **kwargs: Any) -> Any:
        mm_obj = orig_mmap(*args, **kwargs)
        opened_mmaps.append(mm_obj)
        return mm_obj

    monkeypatch.setattr(vpack_mod.mmap, "mmap", _tracked_mmap)
    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    for tag, bad_val in (
        ("none", None),
        ("bool_true", True),
        ("bool_false", False),
        ("int", 42),
        ("list", ["emb2_q512_qr_v1"]),
        ("empty", ""),
        ("ws", "   "),
        ("padded", " emb2_q512_qr_v1 "),
        ("unknown", "future_space_v9"),
    ):
        corrupt_vp = tmp_path / f"corrupt_vs_{tag}.vpack"
        corrupt_vp.write_bytes(
            _rewrite_v3_header(base_512_bytes, lambda h, v=bad_val: h.__setitem__("vectorSpace", v))
        )
        with pytest.raises(ValueError, match="vectorSpace|vector_space"):
            open_vpack_v3(corrupt_vp)
        with pytest.raises(ValueError, match="vectorSpace|vector_space"):
            CompactRetrievalSemanticIndex.from_vpack(corrupt_vp)

    # Valid vectorSpace name paired with wrong dim (384 != 512) rejected with zero leak
    wrong_dim_vp = tmp_path / "corrupt_vs_wrong_dim.vpack"
    wrong_dim_vp.write_bytes(
        _rewrite_v3_header(
            base_384_bytes, lambda h: h.__setitem__("vectorSpace", EMB2_Q512_QR_VECTOR_SPACE)
        )
    )
    with pytest.raises(ValueError, match="requires dim=512"):
        open_vpack_v3(wrong_dim_vp)

    assert len(opened_mmaps) > 0
    assert all(m.closed for m in opened_mmaps), "Leaked unclosed mmap handle after vectorSpace validation failure"
    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before


def test_vpack_v3_unbiased_rabitq_pq4d_and_e8_compat_calibration_and_parity(tmp_path: Path) -> None:
    """Verify `fs-nwnd`: unbiased RaBitQ scaling for `e8_2b` (+0 B) & `pq4d_c16` (+4 B) + legacy `.vpack v3` compat."""
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        dequantize_e8_2b,
        e8_2b_score_dense_cpu,
        encode_e8_2b,
        fit_and_encode_pq4d_c16,
        pq4d_c16_score_dense_cpu,
        prepare_queries_cpu,
        unpack_nibbles_u32,
    )

    dim = 384
    docs, queries = _make_anisotropic_dense(512, dim, n_queries=32, seed=20261210)
    exact_gt = (queries @ docs.T).astype(np.float32)

    # 1. `e8_2b` (+0 B): unbiased scale_bias_f16 cuts dot-product RMSE >= 2.5x vs legacy MMSE bias
    idx_e8 = CompressedVPackIndex.build(docs, codec="e8_2b", include_rerank_fp16=False, use_metal=False)
    assert idx_e8.scale_bias_f16 is not None and idx_e8.scale_bias_f16.shape == (512, 2)
    assert idx_e8.nbytes == dim * 4 + 512 * ((dim // 16) * 4 + 4)  # +0 B overhead
    sc_e8_unb = idx_e8.score_dense(queries, use_metal=False)

    d_c_rot = fwht128x2(docs - idx_e8.mu_f32[None, :], idx_e8._r1_f32, idx_e8._r2_f32)
    q_rot, _, _, q_const = prepare_queries_cpu(queries, idx_e8.mu_f32, idx_e8._r1_f32, idx_e8._r2_f32)
    d_hat_unb, bias_unb = dequantize_e8_2b(idx_e8.codes_u32, idx_e8.scale_bias_f16)
    expected_exact_bias = (-0.5 * np.sum(d_c_rot * d_c_rot, axis=-1)).astype(np.float16).astype(np.float32)
    assert float(np.max(np.abs(bias_unb - expected_exact_bias))) <= 1e-4

    # Compare against legacy MMSE `(s_opt, -0.5 * ||s_opt * y||^2)` on identical E8 codes
    s_unb_f32 = np.maximum(idx_e8.scale_bias_f16[:, 0].astype(np.float32), 1e-12)
    y_raw = d_hat_unb / s_unb_f32[:, None]
    y_n2 = np.sum(y_raw * y_raw, axis=-1)
    s_opt = (np.sum(d_c_rot * y_raw, axis=-1) / np.maximum(y_n2, 1e-12)).astype(np.float16)
    b_old = (-0.5 * (s_opt.astype(np.float32) ** 2) * y_n2).astype(np.float16)
    sc_e8_legacy = e8_2b_score_dense_cpu(q_rot, q_const, idx_e8.codes_u32, np.stack([s_opt, b_old], axis=-1))

    rmse_e8_unb = float(np.sqrt(np.mean((sc_e8_unb - exact_gt) ** 2)))
    rmse_e8_leg = float(np.sqrt(np.mean((sc_e8_legacy - exact_gt) ** 2)))
    assert rmse_e8_leg / max(rmse_e8_unb, 1e-12) >= 2.5, (
        f"Expected >= 2.5x RMSE cut on unbiased e8_2b, got {rmse_e8_leg:.5f} -> {rmse_e8_unb:.5f}"
    )

    # 2. `pq4d_c16` (+4 B): fit_and_encode 2-tuple compat + 3-tuple unbiased scale_bias_f16
    cb2, codes2 = fit_and_encode_pq4d_c16(d_c_rot, iters=8, seed=77, use_metal=False)
    cb3, codes3, sb3 = fit_and_encode_pq4d_c16(
        d_c_rot, iters=8, seed=77, use_metal=False, return_scale_bias=True
    )
    np.testing.assert_array_equal(cb2, cb3)
    np.testing.assert_array_equal(codes2, codes3)
    assert sb3.shape == (512, 2) and sb3.dtype == np.float16 and np.all(np.isfinite(sb3))

    idx_pq = CompressedVPackIndex.build(
        docs, codec="pq4d_c16", include_rerank_fp16=False, pq_iters=8, use_metal=False
    )
    assert idx_pq.codebook_f32 is not None and idx_pq.scale_bias_f16 is not None
    assert idx_pq.scale_bias_f16.shape == (512, 2)
    assert idx_pq.nbytes == dim * 4 + 16 * 4 * 4 + 512 * ((dim // 32) * 4 + 4)

    sc_pq_unb = idx_pq.score_dense(queries, use_metal=False)
    sc_pq_leg = pq4d_c16_score_dense_cpu(q_rot, q_const, idx_pq.codebook_f32, idx_pq.codes_u32, None)
    rmse_pq_unb = float(np.sqrt(np.mean((sc_pq_unb - exact_gt) ** 2)))
    rmse_pq_leg = float(np.sqrt(np.mean((sc_pq_leg - exact_gt) ** 2)))
    assert rmse_pq_leg / max(rmse_pq_unb, 1e-12) >= 2.5, (
        f"Expected >= 2.5x RMSE cut on unbiased pq4d_c16, got {rmse_pq_leg:.5f} -> {rmse_pq_unb:.5f}"
    )

    # Exact mathematical identity: unbiased score == q_const + b_d + s_d * <q_rot, d_hat>
    d_hat_pq = idx_pq.codebook_f32[unpack_nibbles_u32(idx_pq.codes_u32)].reshape(512, dim)
    ref_pq_unb = (
        q_const[:, None]
        + idx_pq.scale_bias_f16[:, 1].astype(np.float32)[None, :]
        + (q_rot @ d_hat_pq.T) * idx_pq.scale_bias_f16[:, 0].astype(np.float32)[None, :]
    ).astype(np.float32)
    assert float(np.max(np.abs(sc_pq_unb - ref_pq_unb))) <= 1e-5

    # 3. Strict backward compatibility: legacy `.vpack v3` `pq4d_c16` file WITHOUT `scale_bias_f16`
    pq_vp = tmp_path / "pq4d_unbiased.vpack"
    write_vpack_v3(pq_vp, idx_pq, [[i] for i in range(512)], include_rerank_fp16=False)
    with open_vpack_v3(pq_vp) as h_new:
        assert "scale_bias_f16" in h_new.header["sections"]
        assert h_new.index.scale_bias_f16 is not None
        np.testing.assert_allclose(h_new.index.score_dense(queries, use_metal=False), sc_pq_unb, atol=1e-6)

    legacy_pq_vp = tmp_path / "pq4d_legacy_no_sb.vpack"
    legacy_pq_vp.write_bytes(
        _rewrite_v3_header(pq_vp.read_bytes(), lambda h: h["sections"].pop("scale_bias_f16", None))
    )
    with open_vpack_v3(legacy_pq_vp) as h_leg:
        assert "scale_bias_f16" not in h_leg.header["sections"]
        assert h_leg.index.scale_bias_f16 is None
        sc_leg_cpu = h_leg.index.score_dense(queries, use_metal=False)
        np.testing.assert_allclose(sc_leg_cpu, sc_pq_leg, atol=1e-6)
        if metal_available():
            # Verify BOTH Q=1 and Q-tiled Metal paths preserve legacy unscaled scoring
            for q_sub in (queries[:1], queries[:9]):
                sc_leg_m = h_leg.index.score_dense(q_sub, use_metal=True)
                sc_leg_c = h_leg.index.score_dense(q_sub, use_metal=False)
                assert float(np.max(np.abs(sc_leg_m - sc_leg_c))) <= PARITY_TOL

    # 4. Adversarial zero-vector & odd-N boundaries (`N=0, 1, 133`) for both `e8_2b` and `pq4d_c16`
    rng = np.random.default_rng(20261211)
    for n_adv in (0, 1, 133):
        x_adv = rng.standard_normal((n_adv, dim)).astype(np.float32) * np.float32(0.2)
        if n_adv > 0:
            x_adv[0] = 0.0
        c_e8, sb_e8 = encode_e8_2b(x_adv, use_metal=False)
        assert c_e8.shape == (n_adv, dim // 16) and sb_e8.shape == (n_adv, 2)
        assert np.all(np.isfinite(sb_e8))
        if n_adv > 0:
            assert float(sb_e8[0, 0]) == 0.0 and float(sb_e8[0, 1]) == 0.0

        cb_p, c_p, sb_p = fit_and_encode_pq4d_c16(x_adv, iters=4, use_metal=False, return_scale_bias=True)
        assert cb_p.shape == (16, 4) and c_p.shape == (n_adv, dim // 32) and sb_p.shape == (n_adv, 2)
        assert np.all(np.isfinite(sb_p))
        if n_adv > 0:
            assert float(sb_p[0, 0]) == 0.0 and float(sb_p[0, 1]) == 0.0

        sc_p = pq4d_c16_score_dense_cpu(q_rot[:3], q_const[:3], cb_p, c_p, sb_p)
        assert sc_p.shape == (3, n_adv) and np.all(np.isfinite(sc_p))

    if metal_available():
        # Verify MLX vs NumPy encoder & Dense/Q-tiled/MaxSim Metal parity for unbiased `e8_2b` & `pq4d_c16`
        c_e8_c, sb_e8_c = encode_e8_2b(d_c_rot, use_metal=False)
        c_e8_m, sb_e8_m = encode_e8_2b(d_c_rot, use_metal=True)
        assert float(np.max(np.abs(sb_e8_m.astype(np.float32) - sb_e8_c.astype(np.float32)))) <= 5e-3

        idx_pq_m = CompressedVPackIndex.build(
            docs, codec="pq4d_c16", include_rerank_fp16=False, pq_iters=8, use_metal=True
        )
        assert idx_pq_m.scale_bias_f16 is not None and np.all(np.isfinite(idx_pq_m.scale_bias_f16))
        for q_sub in (queries[:1], queries[:17]):
            sc_m = idx_pq_m.score_dense(q_sub, use_metal=True)
            sc_c = idx_pq_m.score_dense(q_sub, use_metal=False)
            assert float(np.max(np.abs(sc_m - sc_c))) <= PARITY_TOL

        offs = np.array([0, 0, 8, 20, 64, 128, 256, 512], dtype=np.int32)
        idx_pq_ms = CompressedVPackIndex(
            codec="pq4d_c16",
            dim=dim,
            fwht_seed=idx_pq.fwht_seed,
            mu_f32=idx_pq.mu_f32,
            codes_u32=idx_pq.codes_u32,
            codebook_f32=idx_pq.codebook_f32,
            scale_bias_f16=idx_pq.scale_bias_f16,
            doc_offsets_i32=offs,
        )
        ms_c = idx_pq_ms.score_maxsim(queries[:17], use_metal=False)
        ms_m = idx_pq_ms.score_maxsim(queries[:17], use_metal=True)
        assert ms_c[0] <= -1e29 and ms_m[0] <= -1e29
        assert float(np.max(np.abs(ms_m[1:] - ms_c[1:]))) <= PARITY_TOL
        # Legacy MaxSim (scale_bias_f16=None) Metal vs CPU parity
        idx_pq_ms_leg = CompressedVPackIndex(
            codec="pq4d_c16",
            dim=dim,
            fwht_seed=idx_pq.fwht_seed,
            mu_f32=idx_pq.mu_f32,
            codes_u32=idx_pq.codes_u32,
            codebook_f32=idx_pq.codebook_f32,
            scale_bias_f16=None,
            doc_offsets_i32=offs,
        )
        ms_leg_c = idx_pq_ms_leg.score_maxsim(queries[:17], use_metal=False)
        ms_leg_m = idx_pq_ms_leg.score_maxsim(queries[:17], use_metal=True)
        assert float(np.max(np.abs(ms_leg_m[1:] - ms_leg_c[1:]))) <= PARITY_TOL







def test_cpu_bit_packing_wire_order_on_strided_input() -> None:
    from fast_shared.vpack_compressed import pack_sign_bits_u32, quantize_query_4bit_planes_cpu

    # Populate a strided view. Each pair of 16 coordinates runs through the full 4-bit grid.
    x = np.empty((2, 256), dtype=np.float32)[:, ::2]
    x[:] = np.tile(np.arange(-15, 16, 2, dtype=np.float32), 8)
    planes, delta = quantize_query_4bit_planes_cpu(x)
    expected = np.array([0xAAAAAAAA, 0xCCCCCCCC, 0xF0F0F0F0, 0xFF00FF00], dtype=np.uint32)
    np.testing.assert_array_equal(planes, np.broadcast_to(expected[None, :, None], (2, 4, 4)))
    np.testing.assert_array_equal(delta, [1, 1])
    x[:, :4] = [0.0, -0.0, np.nan, -np.inf]
    words = pack_sign_bits_u32(x)
    np.testing.assert_array_equal(words[:, 0], np.array([0xFF00FF03] * 2, dtype=np.uint32))
    np.testing.assert_array_equal(words[:, 1:], np.full((2, 3), 0xFF00FF00, dtype=np.uint32))


@pytest.mark.parametrize("codec, query_bits", [("gw1b_fwht", 1), ("gw1b_fwht", 4), ("pq4d_c16", 4)])
def test_cpu_scoring_packs_signs_only_for_one_bit_queries(monkeypatch, codec, query_bits) -> None:
    from fast_shared import vpack_compressed as vp

    rng = np.random.default_rng(752)
    docs = rng.normal(size=(64, 128)).astype(np.float32)
    queries = rng.normal(size=(4, 128)).astype(np.float32)
    index = vp.CompressedVPackIndex.build(
        docs, codec=codec, doc_offsets=np.arange(0, 65, 4), include_rerank_fp16=False, use_metal=False
    )
    original = vp.pack_sign_bits_u32
    calls = []

    def pack(values):
        calls.append(values.shape)
        return original(values)

    monkeypatch.setattr(vp, "pack_sign_bits_u32", pack)
    kwargs = dict(query_bits=query_bits, use_metal=False)
    for search in (
        lambda: index.score_dense(queries, **kwargs),
        lambda: index.search_dense(queries, k=4, allow_ids=np.arange(8), max_threads=1, **kwargs),
        lambda: index.score_maxsim(queries, **kwargs),
        lambda: index.search_maxsim(queries, k=4, allow_ids=np.arange(8), **kwargs),
    ):
        calls.clear()
        search()
        assert bool(calls) == (codec == "gw1b_fwht" and query_bits == 1)


@pytest.mark.parametrize("offsets", [None, [0, 2, 2, 5, 8], [0, 2, 3, 5, 8], [0], [0, 0, 0]])
def test_identity_rids_public_roundtrip(tmp_path, offsets):
    rows = 8 if offsets is None else offsets[-1]
    docs = np.random.default_rng(93).normal(size=(rows, 128)).astype(np.float32)
    paths = {}
    for layout in ("explicit", "identity"):
        path = tmp_path / f"{layout}.vpack"
        write_vpack(path, docs, mode="pq4d_c16", doc_offsets=offsets,
                    rid_layout=layout, pq_iters=2, use_metal=False)
        paths[layout] = path
    with open_vpack_v3(paths["explicit"]) as old, open_vpack_v3(paths["identity"]) as new:
        assert "ridLayout" not in old.header and new.header["ridLayout"] == "identity"
        assert "rids_u32" not in new.header["sections"]
        for name in ("rid_offsets_u32", "rids_u32", "rid_to_vidx_u32"):
            value = getattr(new, name)
            np.testing.assert_array_equal(value, getattr(old, name))
            assert value.dtype == np.uint32 and not value.flags.writeable
        if rows and offsets is None:
            assert np.shares_memory(new.rids_u32, new.rid_to_vidx_u32)
        elif rows and np.all(np.diff(offsets) > 0):
            assert np.shares_memory(new.index.doc_offsets_i32, new.rid_to_vidx_u32)
        del value
    with (
        CompactRetrievalSemanticIndex.from_vpack(paths["explicit"], use_metal=False) as old,
        CompactRetrievalSemanticIndex.from_vpack(paths["identity"], use_metal=False) as new,
    ):
        for rid in range(-1, new.num_docs + 1):
            np.testing.assert_array_equal(new.vector_for_rid(rid), old.vector_for_rid(rid))
        if rows and offsets is None:
            assert new.search_rids(docs[0], min_cosine=-1) == old.search_rids(docs[0], min_cosine=-1)
        elif rows:
            assert new.search_maxsim_rids(docs[:2], min_score=-1) == old.search_maxsim_rids(docs[:2], min_score=-1)


def test_identity_rids_reject_inconsistent_file(tmp_path):
    docs = np.ones((4, 128), np.float32)
    path = tmp_path / "identity.vpack"
    with pytest.raises(ValueError, match="default sequential"):
        write_vpack(path, docs, [8, 5, 2, 3], mode="gw1b_fwht", rid_layout="identity")
    with pytest.raises(ValueError, match="v3 codec"):
        write_vpack(path, docs, mode="binary_i8", rid_layout="identity")
    write_vpack_v3(path, docs, rid_layout="identity", use_metal=False)
    raw = path.read_bytes()
    for field, value in (("ridLayout", "unknown"), ("mappedResourceCount", 3), ("multiVector", True)):
        path.write_bytes(_rewrite_v3_header(raw, lambda h: h.update({field: value})))
        with pytest.raises(ValueError, match="RID"):
            open_vpack_v3(path)
    path.write_bytes(raw)
    with open_vpack_v3(path) as h:
        pos = h.header["sections"]["rid_offsets_u32"]["offset"] + 4
    with path.open("r+b") as f:
        f.seek(pos)
        f.write(struct.pack("<I", 0))
    with pytest.raises(ValueError, match="ordinals"):
        open_vpack_v3(path)


@pytest.mark.parametrize("offsets", [[0, 1, 4], [0, 0, 4]])
def test_identity_rids_reject_corrupt_reverse_mapping(tmp_path, offsets):
    path = tmp_path / "ragged.vpack"
    docs = np.ones((4, 128), np.float32)
    write_vpack_v3(path, docs, doc_offsets=offsets, rid_layout="identity", use_metal=False)
    with open_vpack_v3(path) as handle:
        sections = handle.header["sections"]
        if offsets[1]:
            # Introduce an empty document after the writer shared the primary offsets.
            pos = sections["doc_offsets_i32"]["offset"] + 4
        else:
            # Turn the missing primary vector of the first document into vector zero.
            pos = sections["rid_to_vidx_u32"]["offset"]
    with path.open("r+b") as file:
        file.seek(pos)
        file.write(struct.pack("<I", 0))
    with pytest.raises(ValueError, match="RID reverse map"):
        open_vpack_v3(path)
