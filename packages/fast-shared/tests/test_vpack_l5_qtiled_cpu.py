"""Regression & parity tests for `fs-7hvx` exact-FP32 `Q_TILE=4` `l5_r4_dense_batch_score_metal`."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from fast_shared.vpack_compressed import (
    _L5_R4_QTILED_MAX_TG_SRAM_BYTES,
    _l5_r4_qtiled_dispatch,
    encode_l5_r4,
    fwht128x2,
    l2_normalize_f32,
    l5_r4_dense_batch_score_metal,
    l5_r4_dense_score_metal,
    l5_r4_score_dense_cpu,
    make_fwht_signs,
    metal_available,
    open_vpack_v3,
    prepare_queries_cpu,
    write_vpack_v3,
)

_CPU_ONLY = os.environ.get("FAST_SILICON_CPU_ONLY") == "1"


def _make_l5_fixture(dim: int, n_vecs: int, n_q: int, *, seed: int, compand_mode: str = "none", symmetric: bool = True):
    rng = np.random.default_rng(seed)
    docs = l2_normalize_f32(rng.standard_normal((n_vecs, dim)).astype(np.float32))
    queries = l2_normalize_f32(rng.standard_normal((n_q, dim)).astype(np.float32))
    mu = docs.mean(axis=0).astype(np.float32) if n_vecs > 0 else np.zeros((dim,), dtype=np.float32)
    r1, r2 = make_fwht_signs(dim, seed=seed + 1)
    d_rot = fwht128x2((docs - mu[None, :]).astype(np.float32), r1, r2) if n_vecs > 0 else np.zeros((0, dim), dtype=np.float32)
    codes, sb = encode_l5_r4(d_rot, symmetric=symmetric, compand_mode=compand_mode)
    q_rot, _q_bits, _q_norm, q_const = prepare_queries_cpu(queries, mu, r1, r2)
    return docs, queries, mu, r1, r2, codes, sb, q_rot, q_const


def test_l5_r4_qtiled_dispatch_sram_and_divisibility_all_valid_dims():
    for dim in range(128, 2049, 128):
        b = dim // 32
        chunk_b, lanes, tg_simds, batch_iters = _l5_r4_qtiled_dispatch(dim)
        assert b % chunk_b == 0
        assert chunk_b % lanes == 0
        assert 32 % lanes == 0
        assert tg_simds in (4, 8)
        assert batch_iters >= 1
        tg_sram = chunk_b * 128 * 16
        assert tg_sram <= _L5_R4_QTILED_MAX_TG_SRAM_BYTES


def test_l5_r4_qtiled_dual_grid_requires_symmetric():
    if _CPU_ONLY or not metal_available():
        pytest.skip("Metal disabled under FAST_SILICON_CPU_ONLY=1")
    import mlx.core as mx

    with pytest.raises(ValueError, match="requires symmetric=True"):
        l5_r4_dense_batch_score_metal(
            mx.zeros((2, 384), dtype=mx.float32),
            mx.zeros((2,), dtype=mx.float32),
            mx.zeros((4, 33), dtype=mx.uint32),
            mx.zeros((4, 2), dtype=mx.float16),
            symmetric=False,
            compand_mode="dg_55_75",
        )


@pytest.mark.parametrize("dim", [128, 256, 384, 512, 640, 768, 1024])
@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
def test_l5_r4_dense_batch_score_metal_parity_across_dims_and_compand(dim: int, compand_mode: str):
    if _CPU_ONLY or not metal_available():
        pytest.skip("Metal disabled under FAST_SILICON_CPU_ONLY=1")
    import mlx.core as mx

    _docs, _q, _mu, _r1, _r2, codes, sb, q_rot, q_const = _make_l5_fixture(
        dim, n_vecs=257, n_q=9, seed=700 + dim, compand_mode=compand_mode
    )
    ref_cpu = l5_r4_score_dense_cpu(q_rot, q_const, codes, sb, compand_mode=compand_mode)
    out_mx = l5_r4_dense_batch_score_metal(
        mx.array(q_rot, dtype=mx.float32),
        mx.array(q_const, dtype=mx.float32),
        mx.array(codes, dtype=mx.uint32),
        mx.array(sb, dtype=mx.float16),
        compand_mode=compand_mode,
    )
    mx.eval(out_mx)
    out = np.array(out_mx, dtype=np.float32)
    assert out.shape == (9, 257)
    max_err = float(np.max(np.abs(out - ref_cpu)))
    assert max_err <= 2e-5, f"dim={dim} compand={compand_mode} max_err={max_err}"
    for qi in range(9):
        top_ref = np.argsort(-ref_cpu[qi], kind="stable")[:10]
        top_got = np.argsort(-out[qi], kind="stable")[:10]
        assert np.array_equal(top_got, top_ref), f"Top-10 mismatch dim={dim} compand={compand_mode} q={qi}"


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
@pytest.mark.parametrize("n_q", [0, 1, 2, 3, 4, 5, 7, 17])
@pytest.mark.parametrize("n_vecs", [0, 1, 133])
def test_l5_r4_dense_batch_score_metal_edges_and_small_buffers(dim: int, n_q: int, n_vecs: int):
    if _CPU_ONLY or not metal_available():
        pytest.skip("Metal disabled under FAST_SILICON_CPU_ONLY=1")
    import mlx.core as mx

    _docs, _q, _mu, _r1, _r2, codes, sb, q_rot, q_const = _make_l5_fixture(
        dim, n_vecs=n_vecs, n_q=max(n_q, 1), seed=900 + dim + n_q * 7 + n_vecs
    )
    if n_q == 0:
        q_rot = q_rot[:0]
        q_const = q_const[:0]

    out_mx = l5_r4_dense_batch_score_metal(
        mx.array(q_rot, dtype=mx.float32),
        mx.array(q_const, dtype=mx.float32),
        mx.array(codes, dtype=mx.uint32),
        mx.array(sb, dtype=mx.float16),
        force_batched_q1=(n_q == 1),
    )
    mx.eval(out_mx)
    out = np.array(out_mx, dtype=np.float32)
    assert out.shape == (n_q, n_vecs)
    if n_q > 0 and n_vecs > 0:
        ref_cpu = l5_r4_score_dense_cpu(q_rot, q_const, codes, sb)
        assert float(np.max(np.abs(out - ref_cpu))) <= 2e-5
        if n_q == 1:
            ref_m = l5_r4_dense_score_metal(
                mx.array(q_rot, dtype=mx.float32),
                mx.array(q_const, dtype=mx.float32),
                mx.array(codes, dtype=mx.uint32),
                mx.array(sb, dtype=mx.float16),
            )
            mx.eval(ref_m)
            assert float(np.max(np.abs(out[0] - np.array(ref_m, dtype=np.float32)))) <= 1e-6


def test_l5_r4_dense_batch_score_metal_asymmetric_and_vpack_e2e(tmp_path: Path):
    if _CPU_ONLY or not metal_available():
        pytest.skip("Metal disabled under FAST_SILICON_CPU_ONLY=1")
    import mlx.core as mx

    # Asymmetric symmetric=False parity
    _docs, _q, _mu, _r1, _r2, codes, sb, q_rot, q_const = _make_l5_fixture(
        512, n_vecs=133, n_q=6, seed=1234, compand_mode="none", symmetric=False
    )
    ref_cpu = l5_r4_score_dense_cpu(q_rot, q_const, codes, sb, symmetric=False)
    out_mx = l5_r4_dense_batch_score_metal(
        mx.array(q_rot, dtype=mx.float32),
        mx.array(q_const, dtype=mx.float32),
        mx.array(codes, dtype=mx.uint32),
        mx.array(sb, dtype=mx.float16),
        symmetric=False,
    )
    mx.eval(out_mx)
    assert float(np.max(np.abs(np.array(out_mx, dtype=np.float32) - ref_cpu))) <= 2e-5

    # End-to-end CompressedVPackIndex batch score_dense Metal vs CPU
    rng = np.random.default_rng(4242)
    docs = l2_normalize_f32(rng.standard_normal((320, 768)).astype(np.float32))
    queries = l2_normalize_f32(rng.standard_normal((16, 768)).astype(np.float32))
    vp = tmp_path / "l5_qtiled.vpack"
    write_vpack_v3(vp, docs, codec="l5_r4", l5_compand_mode="dg_55_75")
    with open_vpack_v3(vp) as handle:
        idx = handle.index
        sc_cpu = idx.score_dense(queries, use_metal=False)
        sc_gpu = idx.score_dense(queries, use_metal=True)
        assert sc_gpu.shape == (16, 320)
        assert float(np.max(np.abs(sc_gpu - sc_cpu))) <= 2e-5
        sc_q1_cpu = idx.score_dense(queries[0], use_metal=False)
        sc_q1_gpu = idx.score_dense(queries[0], use_metal=True)
        assert sc_q1_gpu.shape == (320,)
        assert float(np.max(np.abs(sc_q1_gpu - sc_q1_cpu))) <= 2e-5


@pytest.mark.parametrize("sidecar", [False, True])
def test_l5_r512_mmap_scores_global_ids_and_append(tmp_path: Path, sidecar: bool):
    from fast_shared.retrieval_index import search_compressed_dense

    if _CPU_ONLY or not metal_available():
        pytest.skip("Requires Metal")
    rng = np.random.default_rng(876)
    docs = l2_normalize_f32(rng.standard_normal((768, 128)).astype(np.float32))
    docs[0] = 0
    path = tmp_path / "split.vpack"
    write_vpack_v3(path, docs, codec="l5_r4", l5_compand_mode="none",
                   include_rerank_fp16=sidecar, rerank_sidecar=sidecar)
    query = docs[-1]
    with open_vpack_v3(path) as handle:
        index = handle.index
        # Filters, batched queries, large depth and default calls retain full search.
        for q, options in [(query, {"allow_ids": [1, 20, 40]}), (docs[1:3], {}),
                           (query, {"k": 513}), (query, {"use_metal": False})]:
            expected = index.search_dense(q, **options)
            actual = handle.search_dense(q, l5_split_r512=True, **options)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1])
        assert "l5_sign_scan" not in index._mlx_cache

        ids, scores = search_compressed_dense(handle, query, use_metal=True, l5_split_r512=True)
        assert ids[0] == len(docs) - 1
        assert index._mlx_cache["l5_sign_scan"][1][0].item() == -1
        ref = docs @ query if sidecar else index.score_dense(query, use_metal=True)
        np.testing.assert_allclose(scores, ref[ids], atol=8e-4 if sidecar else 1e-5)

        new_doc = l2_normalize_f32(rng.standard_normal((1, 128)).astype(np.float32))
        index.append(new_doc, use_metal=True)
        assert "l5_sign_scan" not in index._mlx_cache
        ids, _ = index.search_dense(new_doc, k=1, use_metal=True, l5_split_r512=True)
        assert ids.tolist() == [[len(docs)]]
