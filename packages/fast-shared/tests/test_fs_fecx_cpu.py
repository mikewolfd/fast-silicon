"""Regression tests for `fs-fecx` (P0 `B > 8` retrieval bugfix).

Covers:
  1. `refspec_bridge.write_vpack(..., mode='l5_r4')` + `CompactRetrievalSemanticIndex.from_vpack`
     zero-copy mmap round-trip (Dense inline/sidecar, Stage-1-only, and ragged MaxSim).
  2. `N=1` tiny (`<= 4 KiB`) Metal buffer compilation & parity (`<= 1e-4`) for
     `e8_2b_dense_score_metal`, `e8_2b_dense_batch_score_metal`, `rerank_dense_fp16_batch_metal`,
     and 1-vector `.vpack v3` end-to-end search across all codecs.
  3. `pq4d_c16` MaxSim FP32 `T_t` LUT parity (`<= 1e-4` vs CPU) across `Q={1, 17, 32, 40}` and
     `D={384, 512, 768, 1024}` for both unbiased `scale_bias_f16` and legacy `scale_bias_f16=None`.
  4. `pq4d_c16_score_dense_cpu` chunked BLAS SGEMM (`Q >= 3`) vs scalar LUT gather (`Q <= 2`)
     parity (`<= 1e-5`) for both unbiased and legacy scoring paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fast_shared.refspec_bridge import (
    CompactRetrievalSemanticIndex,
    _VPACK_V3_CODECS,
    write_vpack,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    VPACK_V3_SCHEMA_VERSION,
    encode_e8_2b,
    fit_and_encode_pq4d_c16,
    l2_normalize_f32,
    l5_r4_words_per_vec,
    metal_available,
    pq4d_c16_score_dense_cpu,
    unpack_nibbles_u32,
)


def _make_unit_vecs(n: int, dim: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dc = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    noise = l2_normalize_f32(rng.standard_normal((n, dim)).astype(np.float32))
    return l2_normalize_f32(np.float32(0.72) * dc[None, :] + np.float32(0.55) * noise)


@pytest.mark.parametrize("dim", [128, 384, 512])
def test_refspec_bridge_write_vpack_l5_r4_roundtrip(tmp_path: Path, dim: int) -> None:
    """Verify `write_vpack(..., mode='l5_r4')` + `CompactRetrievalSemanticIndex.from_vpack` round-trip."""
    assert "l5_r4" in _VPACK_V3_CODECS

    n_docs = 32
    docs = _make_unit_vecs(n_docs, dim, seed=1300 + dim)
    rids: list[list[int]] = [[10, 20], [55]] + [[100 + i * 2] for i in range(2, n_docs)]

    for use_sidecar in (False, True):
        vp_path = tmp_path / f"bridge_l5_r4_{dim}_{'sidecar' if use_sidecar else 'inline'}.vpack"
        digest = write_vpack(
            vp_path,
            docs,
            rids,
            mode="l5_r4",
            pack_sha256="sha256:" + "1" * 64,
            pack_id="urn:ref:vocabulary-pack:" + "2" * 64,
            source_manifest_digest="sha256:" + "3" * 64,
            model_id="fast-silicon/test-l5-r4",
            include_rerank_fp16=True,
            rerank_sidecar=use_sidecar,
            use_metal=False,
        )
        assert digest.startswith("sha256:")
        if use_sidecar:
            assert (vp_path.parent / f"{vp_path.stem}.rerank.f16").is_file()

        with CompactRetrievalSemanticIndex.from_vpack(
            vp_path,
            trusted_sidecar_digest=digest,
            use_metal=False,
        ) as sidx:
            assert sidx.vpack_schema_version == VPACK_V3_SCHEMA_VERSION
            assert sidx.vpack_mode == "l5_r4"
            assert sidx.mode == "l5_r4"
            assert sidx.dimensions == dim
            assert sidx.num_docs == n_docs
            assert sidx.compressed_index is not None
            cidx = sidx.compressed_index
            assert cidx.codes_u32.shape == (n_docs, l5_r4_words_per_vec(dim))
            assert cidx.scale_bias_f16 is not None and cidx.scale_bias_f16.shape == (n_docs, 2)

            assert sidx._mm is not None
            mm_u8 = np.frombuffer(sidx._mm, dtype=np.uint8)
            try:
                assert np.shares_memory(cidx.codes_u32, mm_u8)
                assert np.shares_memory(cidx.scale_bias_f16, mm_u8)
            finally:
                del mm_u8

            hits = sidx.search_rids(docs[0], top_k=4, min_cosine=0.50)
            assert len(hits) >= 2
            assert {hits[0][0], hits[1][0]} == {10, 20}
            assert hits[0][1] > 0.99
            rec0 = sidx.vector_for_rid(10)
            assert rec0 is not None and float(np.dot(rec0, docs[0])) > 0.999

    # Stage-1-only (`include_rerank_fp16=False`) + ragged multi-vector MaxSim round-trip
    offs = np.array([0, 4, 4, 12, 20, 32], dtype=np.int32)
    ms_rids = [[200 + i] for i in range(5)]
    ms_vp = tmp_path / f"bridge_l5_r4_maxsim_{dim}.vpack"
    ms_digest = write_vpack(
        ms_vp,
        docs,
        ms_rids,
        mode="l5_r4",
        doc_offsets=offs,
        include_rerank_fp16=False,
        use_metal=False,
    )
    with CompactRetrievalSemanticIndex.from_vpack(
        ms_vp, trusted_sidecar_digest=ms_digest, use_metal=False
    ) as sidx_ms:
        assert sidx_ms.is_multi_window
        assert sidx_ms.num_docs == 5
        hits_ms = sidx_ms.search_maxsim_rids(docs[12:20], top_k=2, use_metal=False)
        assert hits_ms and hits_ms[0][0] == 203
        assert sidx_ms.vector_for_rid(201) is None  # empty doc 1


@pytest.mark.parametrize("dim", [384, 768, 1024])
def test_pq4d_c16_score_dense_cpu_blas_matches_lut_gather(dim: int) -> None:
    """Verify chunked BLAS SGEMM (`Q >= 3`) matches exact FP32 dot product & `Q=1` LUT gather."""
    rng = np.random.default_rng(7700 + dim)
    for n_docs in (0, 1, 133, 512):
        x = rng.standard_normal((n_docs, dim)).astype(np.float32) * np.float32(0.15)
        cb, codes, sb = fit_and_encode_pq4d_c16(
            x, iters=6, seed=19, use_metal=False, return_scale_bias=True
        )
        q_rot = rng.standard_normal((32, dim)).astype(np.float32) * np.float32(0.15)
        q_const = rng.standard_normal((32,)).astype(np.float32)

        for use_sb in (True, False):
            sb_arg = sb if use_sb else None
            # Q=1,2 use LUT gather; Q=3,16,32 use chunked BLAS SGEMM
            sc_1 = pq4d_c16_score_dense_cpu(q_rot[:1], q_const[:1], cb, codes, sb_arg)
            sc_2 = pq4d_c16_score_dense_cpu(q_rot[:2], q_const[:2], cb, codes, sb_arg)
            sc_3 = pq4d_c16_score_dense_cpu(q_rot[:3], q_const[:3], cb, codes, sb_arg)
            sc_32 = pq4d_c16_score_dense_cpu(q_rot, q_const, cb, codes, sb_arg)

            assert sc_1.shape == (1, n_docs) and sc_2.shape == (2, n_docs)
            assert sc_3.shape == (3, n_docs) and sc_32.shape == (32, n_docs)
            if n_docs > 0:
                assert float(np.max(np.abs(sc_32[:1] - sc_1))) <= 1e-5
                assert float(np.max(np.abs(sc_32[:2] - sc_2))) <= 1e-5
                assert float(np.max(np.abs(sc_32[:3] - sc_3))) <= 1e-5

                # Direct reference from unpacked centroids
                codes_u8 = unpack_nibbles_u32(codes)
                d_hat = cb[codes_u8].reshape(n_docs, dim)
                if use_sb:
                    ref = (
                        q_const[:, None]
                        + sb[:, 1].astype(np.float32)[None, :]
                        + (q_rot @ d_hat.T) * sb[:, 0].astype(np.float32)[None, :]
                    ).astype(np.float32)
                else:
                    c_half = np.float32(0.5) * np.sum(cb * cb, axis=-1)
                    bias_leg = -np.sum(c_half[codes_u8], axis=-1, dtype=np.float32)
                    ref = (q_const[:, None] + bias_leg[None, :] + (q_rot @ d_hat.T)).astype(np.float32)
                assert float(np.max(np.abs(sc_32 - ref))) <= 1e-5


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_n1_tiny_buffers_compile_and_parity_e8_and_fp16_rerank(tmp_path: Path, dim: int) -> None:
    """Verify `N=1` (`<= 4 KiB`) buffers compile and pass `<= 1e-4` parity on Metal without constant-ptr crashes."""
    docs1 = _make_unit_vecs(1, dim, seed=4100 + dim)
    queries = _make_unit_vecs(5, dim, seed=4200 + dim)

    # 1-vector `.vpack v3` round-trip across all 4 codecs on CPU (+ Metal when active)
    for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"):
        vp = tmp_path / f"n1_{codec}_{dim}.vpack"
        digest = write_vpack(vp, docs1, [[42]], mode=codec, pq_iters=4, use_metal=False)
        with CompactRetrievalSemanticIndex.from_vpack(vp, trusted_sidecar_digest=digest) as sidx:
            assert sidx.num_docs == 1
            cidx = sidx.compressed_index
            assert cidx is not None
            sc_cpu_1 = cidx.score_dense(queries[:1], use_metal=False)
            sc_cpu_5 = cidx.score_dense(queries, use_metal=False)
            assert sc_cpu_1.shape == (1, 1) and sc_cpu_5.shape == (5, 1)
            assert np.all(np.isfinite(sc_cpu_5))
            if metal_available():
                sc_mtl_1 = cidx.score_dense(queries[:1], use_metal=True)
                sc_mtl_5 = cidx.score_dense(queries, use_metal=True)
                assert float(np.max(np.abs(sc_mtl_1 - sc_cpu_1))) <= 1e-4
                assert float(np.max(np.abs(sc_mtl_5 - sc_cpu_5))) <= 5e-4
                gi, gs = cidx.search_dense(queries[:1], k=1, rerank_top_r=1, use_metal=True)
                ci, cs = cidx.search_dense(queries[:1], k=1, rerank_top_r=1, use_metal=False)
                assert np.array_equal(gi, ci)
                assert float(np.max(np.abs(gs - cs))) <= 1e-4

    if not metal_available():
        return

    import mlx.core as mx  # noqa: PLC0415
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        e8_2b_dense_batch_score_metal,
        e8_2b_dense_score_metal,
        e8_2b_score_dense_cpu,
        rerank_dense_fp16_batch_metal,
    )

    # Direct kernel-level N=1 tests for e8_2b_dense_score_metal, e8_2b_dense_batch_score_metal,
    # and rerank_dense_fp16_batch_metal (both Q=1 and Q=5).
    rng = np.random.default_rng(4300 + dim)
    x1 = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))
    codes_e8, sb_e8 = encode_e8_2b(x1, symmetric=True, use_metal=False)
    q_rot = l2_normalize_f32(rng.standard_normal((5, dim)).astype(np.float32))
    q_const = np.array([0.85, 0.90, 0.92, 0.88, 0.95], dtype=np.float32)
    ref_e8 = e8_2b_score_dense_cpu(q_rot, q_const, codes_e8, sb_e8, symmetric=True)

    c_mx = mx.array(codes_e8, dtype=mx.uint32)
    sb_mx = mx.array(sb_e8, dtype=mx.float16)
    got_e8_1 = e8_2b_dense_score_metal(
        mx.array(q_rot[0:1], dtype=mx.float32),  # guard: allow-fp32
        mx.array(q_const[0:1], dtype=mx.float32),  # guard: allow-fp32
        c_mx,
        sb_mx,
    )
    got_e8_5 = e8_2b_dense_batch_score_metal(
        mx.array(q_rot, dtype=mx.float32),  # guard: allow-fp32
        mx.array(q_const, dtype=mx.float32),  # guard: allow-fp32
        c_mx,
        sb_mx,
    )
    mx.eval(got_e8_1, got_e8_5)  # guard: allow-eval
    assert float(np.max(np.abs(np.array(got_e8_1, dtype=np.float32) - ref_e8[0]))) <= 1e-4
    # Q-tiled e8_2b uses FP16 q_sh in TG SRAM, so keep <= 1e-4 at unit-scale small q_rot
    assert float(np.max(np.abs(np.array(got_e8_5, dtype=np.float32) - ref_e8))) <= 1e-4

    docs1_f16 = docs1.astype(np.float16)
    docs1_mx = mx.array(docs1_f16, dtype=mx.float16)
    for q_sub in (queries[:1], queries[:5]):
        qn = int(q_sub.shape[0])
        q_f16_np = q_sub.astype(np.float16)
        cand = np.zeros((qn, 1), dtype=np.uint32)
        got_rr = rerank_dense_fp16_batch_metal(
            mx.array(q_f16_np, dtype=mx.float16),
            docs1_mx,
            mx.array(cand, dtype=mx.uint32),
            dim,
        )
        mx.eval(got_rr)  # guard: allow-eval
        ref_rr = (q_f16_np.astype(np.float32) @ docs1_f16.astype(np.float32).T).astype(np.float32)
        assert float(np.max(np.abs(np.array(got_rr, dtype=np.float32) - ref_rr))) <= 1e-4


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_pq4d_c16_maxsim_fp32_lut_strict_parity_q1_17_32_40(dim: int) -> None:
    """Verify `pq4d_c16_maxsim_score_metal` passes strict `<= 1e-4` parity vs CPU across Q={1,17,32,40}."""
    rng = np.random.default_rng(9500 + dim)
    n_docs = 32
    # Exercise empty(0), 1-tok odd tail(1), 2-tok tail(2,3,7,15), exact 16-tile(16,32),
    # and 16-tile + pair/odd tails(17,18,31,33) in the same ragged batch.
    edge_lengths = [1, 2, 3, 0, 7, 15, 16, 17, 18, 31, 32, 33]
    lengths = edge_lengths + [int(rng.integers(1, 36)) for _ in range(n_docs - len(edge_lengths))]
    doc_offsets = np.zeros(n_docs + 1, dtype=np.int32)
    np.cumsum(lengths, out=doc_offsets[1:])
    n_toks = int(doc_offsets[-1])

    doc_toks = _make_unit_vecs(n_toks, dim, seed=9600 + dim)
    q40 = _make_unit_vecs(40, dim, seed=9700 + dim)

    idx_sb = CompressedVPackIndex.build(
        doc_toks,
        codec="pq4d_c16",
        doc_offsets=doc_offsets,
        include_rerank_fp16=False,
        pq_iters=8,
        use_metal=False,
    )
    idx_leg = CompressedVPackIndex(
        codec="pq4d_c16",
        dim=dim,
        fwht_seed=idx_sb.fwht_seed,
        mu_f32=idx_sb.mu_f32,
        codes_u32=idx_sb.codes_u32,
        codebook_f32=idx_sb.codebook_f32,
        scale_bias_f16=None,
        doc_offsets_i32=doc_offsets,
    )

    valid_mask = np.arange(n_docs) != 3
    for label, idx in (("unbiased_sb", idx_sb), ("legacy_no_sb", idx_leg)):
        for q_len in (1, 16, 17, 32, 40):
            q_sub = q40[:q_len]
            sc_cpu = idx.score_maxsim(q_sub, use_metal=False)
            assert sc_cpu.shape == (n_docs,)
            assert sc_cpu[3] <= -1e29
            assert np.all(np.isfinite(sc_cpu[valid_mask]))
            if metal_available():
                sc_mtl = idx.score_maxsim(q_sub, use_metal=True)
                assert sc_mtl[3] <= -1e29
                max_diff = float(np.max(np.abs(sc_mtl[valid_mask] - sc_cpu[valid_mask])))
                assert max_diff <= 1e-4, (
                    f"pq4d_c16 MaxSim ({label}) parity failed D={dim} Q={q_len}: {max_diff:.3e} > 1e-4"
                )
