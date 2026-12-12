"""Zero-proxy CPU-only unit tests for `fs-482y` NEON/AVX2/portable `.vpack v3` FastScan & NF4 kernels."""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fast_shared.cpu_kernels import (
    NF4_DEFAULT_RHT_SEED,
    _RETRIEVAL_CPP_SOURCE,
    cpu_compile_flags,
    e8_2b_score_dense_fastscan,
    e8_2b_topk_dense_fastscan,
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_topk_dense_fast,
    l5_r4_score_dense_fastscan,
    l5_r4_topk_dense_fastscan,
    pack_allow_bitset,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_score_dense_fastscan,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
    rht_transform_cpu,
)
from fast_shared.retrieval_index import (
    EMB2_Q512_QR_VECTOR_SPACE,
    NF4_LUT_I8,
    CompactRetrievalIndex,
    build_engine_index,
    dequantize_nf4,
    quantize_nf4,
    resolve_index_spec,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    e8_2b_score_dense_cpu,
    gw1b_4bq_score_dense_cpu,
    l5_r4_score_dense_cpu,
    l5_r4_words_per_vec,
    maxsim_aggregate_cpu,
    open_vpack_v3,
    pq4d_c16_score_dense_cpu,
    prepare_queries_cpu,
    quantize_query_4bit_planes_cpu,
    write_vpack_v3,
)


def _unit_vecs(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    x = rng.standard_normal((n, d)).astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-12), dtype=np.float32)


def test_zero_mlx_eager_import_and_cross_isa_compile(tmp_path: Path) -> None:
    """Importing CPU kernel & retrieval modules must never import MLX; C++17 source compiles cleanly across ISAs."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fast_shared.cpu_kernels, fast_shared.retrieval_index; "
            "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"MLX leaked on import: {proc.stderr}"

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    src = tmp_path / "retrieval_kernels.cpp"
    src.write_text(_RETRIEVAL_CPP_SOURCE, encoding="utf-8")
    sys_name = platform.system()
    mach = platform.machine().lower()

    targets: list[tuple[str, str]] = []
    if mach in ("arm64", "aarch64"):
        targets.extend([("arm64", "neon"), ("arm64", "neon_i8mm"), ("arm64", "portable_cpp")])
        if sys_name == "Darwin":
            targets.extend([("x86_64", "avx2"), ("x86_64", "avx512")])
    elif mach in ("x86_64", "amd64"):
        targets.extend([("x86_64", "avx2"), ("x86_64", "portable_cpp")])
    else:
        targets.append((mach, "portable_cpp"))

    for arch, mode in targets:
        flags = cpu_compile_flags(mode, system=sys_name, arch=arch, shared=False) + ["-Werror", "-c"]
        out_o = tmp_path / f"ret_{arch}_{mode}.o"
        res = subprocess.run([cxx, *flags, str(src), "-o", str(out_o)], capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed for {arch}/{mode}:\n{res.stderr}"


@pytest.mark.parametrize("dim", [32, 50, 64, 73, 96, 384, 512, 768, 1024])
def test_rht_transform_orthogonality_invertibility_and_backend_parity(dim: int) -> None:
    rng = np.random.default_rng(100 + dim)
    x = rng.standard_normal((13, dim)).astype(np.float32)

    y_auto = rht_transform_cpu(x, seed=NF4_DEFAULT_RHT_SEED, cpu_backend="auto")
    y_port = rht_transform_cpu(x, seed=NF4_DEFAULT_RHT_SEED, cpu_backend="portable_cpp")
    y_np = rht_transform_cpu(x, seed=NF4_DEFAULT_RHT_SEED, cpu_backend="numpy", use_neon=False)

    assert np.max(np.abs(y_auto - y_port)) < 1e-5
    assert np.max(np.abs(y_auto - y_np)) < 1e-5

    x_inv = rht_transform_cpu(y_auto, seed=NF4_DEFAULT_RHT_SEED, inverse=True, cpu_backend="auto")
    x_inv_np = rht_transform_cpu(y_np, seed=NF4_DEFAULT_RHT_SEED, inverse=True, cpu_backend="numpy", use_neon=False)
    assert np.max(np.abs(x_inv - x)) < 1e-4
    assert np.max(np.abs(x_inv_np - x)) < 1e-4
    # Exact inner-product isometry: <Hx, Hy> == <x, y>
    assert np.max(np.abs((y_auto @ y_auto.T) - (x @ x.T))) < 1e-3

    # 1D preservation & empty
    y1 = rht_transform_cpu(x[0], seed=NF4_DEFAULT_RHT_SEED, cpu_backend="auto")
    assert y1.shape == (dim,)
    assert np.max(np.abs(y1 - y_auto[0])) < 1e-5
    assert rht_transform_cpu(np.empty((0, dim), dtype=np.float32)).shape == (0, dim)


@pytest.mark.parametrize("dim", [128, 384, 1024])
@pytest.mark.parametrize("n_vecs", [0, 1, 31, 32, 33, 64, 133])
def test_pq4d_c16_pack_blocks_bit_exact_across_backends(dim: int, n_vecs: int) -> None:
    rng = np.random.default_rng(dim * 17 + n_vecs)
    codes_u32 = rng.integers(0, 2**32, size=(n_vecs, dim // 32), dtype=np.uint32)
    codes_u8 = codes_u32.view(np.uint8).reshape(n_vecs, dim // 8)

    p_auto = pack_pq4d_c16_fastscan_blocks(codes_u32, cpu_backend="auto")
    p_auto_u8 = pack_pq4d_c16_fastscan_blocks(codes_u8, cpu_backend="auto")
    p_port = pack_pq4d_c16_fastscan_blocks(codes_u32, cpu_backend="portable_cpp")
    p_np = pack_pq4d_c16_fastscan_blocks(codes_u32, cpu_backend="numpy", use_neon=False)

    assert p_auto.shape == ((n_vecs + 31) // 32, dim // 8, 32)
    assert p_auto.dtype == np.uint8
    assert np.array_equal(p_auto, p_auto_u8)
    assert np.array_equal(p_auto, p_port)
    assert np.array_equal(p_auto, p_np)


@pytest.mark.parametrize("dim", [4088, 4096])
def test_pq4d_lut6_packed_accumulator_carries(dim: int) -> None:
    # Adjacent bytes contribute different totals. At 4096 dimensions the
    # largest document's 6-bit sum reaches 64,512 before dequantization.
    n = 61
    pattern = np.array([0x00, 0xFF, 0xF0, 0xFF, 0x0F, 0x00, 0xFF], np.uint8)
    codes = np.resize(pattern, 64).reshape(2, 1, 32)
    blocks = np.broadcast_to(codes, (2, dim // 8, 32)).copy()
    queries = np.broadcast_to(np.array([0.5, 1, 2, 4], np.float32)[:, None], (4, dim)).copy()
    book = np.zeros((16, 4), np.float32)
    book[15] = 1
    scale_bias = np.zeros((n, 2), np.float16)
    scale_bias[:, 0] = 1
    scores = pq4d_c16_score_dense_fastscan(
        queries, np.zeros(4, np.float32), book, blocks, scale_bias,
        num_vectors=n, lut_bits=6, cpu_backend="auto", max_threads=4,
    )
    docs = codes.reshape(-1)[:n]
    groups = ((docs & 15) == 15).astype(np.int32) + ((docs >> 4) == 15)
    expected = queries[:, :1] * (groups * (dim // 2))
    np.testing.assert_allclose(scores, expected, rtol=2e-7, atol=0)


@pytest.mark.parametrize("dim", [128, 384, 1024])
@pytest.mark.parametrize("n_vecs", [1, 31, 32, 33, 133])
@pytest.mark.parametrize("use_scale_bias", [True, False])
@pytest.mark.parametrize("lut_bits", [6, 7, 8])
def test_pq4d_c16_dense_fastscan_scores_and_polished_topk_parity(
    dim: int, n_vecs: int, use_scale_bias: bool, lut_bits: int
) -> None:
    rng = np.random.default_rng(dim + n_vecs * 7 + lut_bits * 13 + int(use_scale_bias))
    docs = _unit_vecs(rng, n_vecs, dim)
    vp = CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=False, use_metal=False)
    sb = vp.scale_bias_f16 if use_scale_bias else None

    q_n = 7
    qs = _unit_vecs(rng, q_n, dim)
    q_rot, _, _, q_const = prepare_queries_cpu(qs, vp.mu_f32, vp._r1_f32, vp._r2_f32)
    ref = pq4d_c16_score_dense_cpu(q_rot, q_const, vp.codebook_f32, vp.codes_u32, sb)

    packed = pack_pq4d_c16_fastscan_blocks(vp.codes_u32)
    sc_auto = pq4d_c16_score_dense_fastscan(
        q_rot, q_const, vp.codebook_f32, packed, sb, num_vectors=n_vecs, lut_bits=lut_bits, cpu_backend="auto"
    )
    sc_port = pq4d_c16_score_dense_fastscan(
        q_rot, q_const, vp.codebook_f32, packed, sb, num_vectors=n_vecs, lut_bits=lut_bits, cpu_backend="portable_cpp"
    )
    sc_np = pq4d_c16_score_dense_fastscan(
        q_rot, q_const, vp.codebook_f32, packed, sb, num_vectors=n_vecs, lut_bits=lut_bits, cpu_backend="numpy", use_neon=False
    )

    assert sc_auto.shape == (q_n, n_vecs)
    assert np.max(np.abs(sc_auto - sc_port)) < 1e-4
    assert np.max(np.abs(sc_np - ref)) < 1e-4

    # Polished Top-K must recover exact FP32 pq4d_c16 Top-K IDs & scores (with and without raw_codes!)
    k = min(10, n_vecs)
    for raw_arg in (vp.codes_u32, None):
        ti_a, ts_a = pq4d_c16_topk_dense_fastscan(
            q_rot, q_const, vp.codebook_f32, packed, sb,
            num_vectors=n_vecs, k=k, raw_codes=raw_arg, lut_bits=lut_bits, polish_extra=48, cpu_backend="auto",
        )
        ti_p, ts_p = pq4d_c16_topk_dense_fastscan(
            q_rot, q_const, vp.codebook_f32, packed, sb,
            num_vectors=n_vecs, k=k, raw_codes=raw_arg, lut_bits=lut_bits, polish_extra=48, cpu_backend="portable_cpp",
        )
        assert np.array_equal(ti_a, ti_p)
        assert np.max(np.abs(ts_a - ts_p)) < 1e-4
        for qi in range(q_n):
            exp_ord = np.lexsort((np.arange(n_vecs, dtype=np.int32), -ref[qi]))[:k]
            assert np.array_equal(ti_a[qi], exp_ord)
            assert np.max(np.abs(ts_a[qi] - ref[qi, exp_ord])) < 1e-4


def test_pq4d_c16_batched_q16_path_edge_cases_and_vpack_v3_mmap_roundtrip(tmp_path: Path) -> None:
    """Exercise Q>=16 query-parallel branch, 1D query, k>N padding, empty N=0, and bit-exact .vpack v3 mmap."""
    rng = np.random.default_rng(482)
    n_vecs, dim = 257, 256
    docs = _unit_vecs(rng, n_vecs, dim)
    vp = CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=False, use_metal=False)

    vpack_path = tmp_path / "test_pq4d.vpack"
    write_vpack_v3(vpack_path, vp, list(range(n_vecs)))

    with open_vpack_v3(vpack_path) as handle:
        idx = handle.index
        qs = _unit_vecs(rng, 20, dim)
        q_rot, _, _, q_const = prepare_queries_cpu(qs, idx.mu_f32, idx._r1_f32, idx._r2_f32)
        ref = pq4d_c16_score_dense_cpu(q_rot, q_const, idx.codebook_f32, idx.codes_u32, idx.scale_bias_f16)
        packed = pack_pq4d_c16_fastscan_blocks(idx.codes_u32)

        # Q=20 hits the Q>=16 query-group parallel path + tail group of 4
        ti, ts = pq4d_c16_topk_dense_fastscan(
            q_rot, q_const, idx.codebook_f32, packed, idx.scale_bias_f16,
            num_vectors=n_vecs, k=16, raw_codes=idx.codes_u32, lut_bits=6, polish_extra=48,
        )
        for qi in range(20):
            exp = np.lexsort((np.arange(n_vecs, dtype=np.int32), -ref[qi]))[:16]
            assert np.array_equal(ti[qi], exp)
            assert np.max(np.abs(ts[qi] - ref[qi, exp])) < 1e-4

        # 1D query input
        ti1, ts1 = pq4d_c16_topk_dense_fastscan(
            q_rot[0], q_const[0], idx.codebook_f32, packed, idx.scale_bias_f16,
            num_vectors=n_vecs, k=5, raw_codes=idx.codes_u32,
        )
        assert ti1.shape == (5,) and ts1.shape == (5,)
        assert np.array_equal(ti1, ti[0, :5])

        # k > N padding
        ti_pad, ts_pad = pq4d_c16_topk_dense_fastscan(
            q_rot[:2], q_const[:2], idx.codebook_f32, packed, idx.scale_bias_f16,
            num_vectors=n_vecs, k=n_vecs + 5, raw_codes=idx.codes_u32,
        )
        assert np.all(ti_pad[:, n_vecs:] == -1)
        assert np.all(ts_pad[:, n_vecs:] == -1e30)

        # Empty N=0
        empty_pb = pack_pq4d_c16_fastscan_blocks(np.empty((0, dim // 32), dtype=np.uint32))
        ti_e, ts_e = pq4d_c16_topk_dense_fastscan(
            q_rot[:2], q_const[:2], idx.codebook_f32, empty_pb, None, num_vectors=0, k=4,
        )
        assert ti_e.shape == (2, 4) and np.all(ti_e == -1)
        assert np.all(ts_e == -1e30)


@pytest.mark.parametrize("q_toks", [0, 1, 3, 7, 32, 70])
@pytest.mark.parametrize("use_scale_bias", [True, False])
def test_pq4d_c16_fused_maxsim_ragged_parity(q_toks: int, use_scale_bias: bool) -> None:
    rng = np.random.default_rng(700 + q_toks + int(use_scale_bias) * 31)
    dim = 256
    doc_lens = [0, 1, 5, 32, 0, 33, 64, 77, 2, 0, 19, 31, 32, 1, 0]
    offs = np.zeros(len(doc_lens) + 1, dtype=np.int32)
    np.cumsum(doc_lens, out=offs[1:])
    n_toks = int(offs[-1])

    docs = _unit_vecs(rng, n_toks, dim)
    vp = CompressedVPackIndex.build(docs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=False, use_metal=False)
    sb = vp.scale_bias_f16 if use_scale_bias else None
    packed = pack_pq4d_c16_fastscan_blocks(vp.codes_u32)

    if q_toks == 0:
        q_rot = np.empty((0, dim), dtype=np.float32)
        q_const = np.empty((0,), dtype=np.float32)
        expected = np.array([0.0 if ln > 0 else -1e30 for ln in doc_lens], dtype=np.float32)
    else:
        qt = _unit_vecs(rng, q_toks, dim)
        q_rot, _, _, q_const = prepare_queries_cpu(qt, vp.mu_f32, vp._r1_f32, vp._r2_f32)
        expected = maxsim_aggregate_cpu(
            pq4d_c16_score_dense_cpu(q_rot, q_const, vp.codebook_f32, vp.codes_u32, sb), offs
        )

    for raw_arg in (vp.codes_u32, None):
        ms_auto = pq4d_c16_score_maxsim_fastscan(
            q_rot, q_const, vp.codebook_f32, packed, offs, sb,
            raw_codes=raw_arg, lut_bits=6, polish_top_r=len(doc_lens), cpu_backend="auto",
        )
        ms_port = pq4d_c16_score_maxsim_fastscan(
            q_rot, q_const, vp.codebook_f32, packed, offs, sb,
            raw_codes=raw_arg, lut_bits=6, polish_top_r=len(doc_lens), cpu_backend="portable_cpp",
        )
        ms_np = pq4d_c16_score_maxsim_fastscan(
            q_rot, q_const, vp.codebook_f32, packed, offs, sb,
            raw_codes=raw_arg, lut_bits=6, polish_top_r=len(doc_lens), cpu_backend="numpy", use_neon=False,
        )
        assert ms_auto.shape == (len(doc_lens),)
        assert np.max(np.abs(ms_auto - expected)) < 1e-3
        assert np.max(np.abs(ms_port - expected)) < 1e-3
        assert np.max(np.abs(ms_np - expected)) < 1e-3
        for d_idx, ln in enumerate(doc_lens):
            if ln == 0:
                assert ms_auto[d_idx] == np.float32(-1e30)


@pytest.mark.parametrize("dim", [128, 384, 1024])
@pytest.mark.parametrize("n_vecs", [0, 1, 17, 133])
def test_gw1b_4bq_fast_scores_and_topk_parity(dim: int, n_vecs: int) -> None:
    rng = np.random.default_rng(900 + dim + n_vecs)
    q_n = 5
    qs = _unit_vecs(rng, q_n, dim)
    if n_vecs == 0:
        d_bits = np.empty((0, dim // 32), dtype=np.uint32)
        d_norms = np.empty((0,), dtype=np.float16)
        qp = np.zeros((q_n, 4, dim // 32), dtype=np.uint32)
        qd = np.ones((q_n,), dtype=np.float32)
        qc = np.zeros((q_n,), dtype=np.float32)
        sc = gw1b_4bq_score_dense_fast(qp, qd, qc, d_bits, d_norms, dim)
        assert sc.shape == (q_n, 0)
        ti, ts = gw1b_4bq_topk_dense_fast(qp, qd, qc, d_bits, d_norms, dim, k=4)
        assert ti.shape == (q_n, 4) and np.all(ti == -1) and np.all(ts == -1e30)
        return

    docs = _unit_vecs(rng, n_vecs, dim)
    vp = CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    q_rot, _, _, q_const = prepare_queries_cpu(qs, vp.mu_f32, vp._r1_f32, vp._r2_f32)
    q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
    ref = gw1b_4bq_score_dense_cpu(q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim)

    sc_auto = gw1b_4bq_score_dense_fast(q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, cpu_backend="auto")
    sc_port = gw1b_4bq_score_dense_fast(q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, cpu_backend="portable_cpp")
    sc_np = gw1b_4bq_score_dense_fast(
        q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, cpu_backend="numpy", use_neon=False
    )
    assert np.max(np.abs(sc_auto - ref)) < 1e-4
    assert np.max(np.abs(sc_port - ref)) < 1e-4
    assert np.max(np.abs(sc_np - ref)) < 1e-4

    k = min(10, n_vecs)
    ti_a, ts_a = gw1b_4bq_topk_dense_fast(q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, k=k, cpu_backend="auto")
    ti_p, ts_p = gw1b_4bq_topk_dense_fast(
        q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, k=k, cpu_backend="portable_cpp"
    )
    ti_n, ts_n = gw1b_4bq_topk_dense_fast(
        q_planes, q_delta, q_const, vp.codes_u32, vp.norms_f16, dim, k=k, cpu_backend="numpy", use_neon=False
    )
    assert np.array_equal(ti_a, ti_p)
    assert np.array_equal(ti_a, ti_n)
    assert np.max(np.abs(ts_a - ts_n)) < 1e-4
    for qi in range(q_n):
        exp = np.lexsort((np.arange(n_vecs, dtype=np.int32), -ref[qi]))[:k]
        assert np.array_equal(ti_a[qi], exp)


@pytest.mark.parametrize("dim", [50, 73, 96, 384, 512, 1024])
def test_nf4_quantize_dequantize_sqnr_and_backend_parity(dim: int) -> None:
    rng = np.random.default_rng(1200 + dim)
    n = 65
    # Inject strong outlier channels to verify RHT Gaussianization restores ~20 dB SQNR!
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    vecs[:, 0] *= 18.0
    vecs[:, 1] *= 12.0
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs[0] = 0.0  # zero vector edge case

    c_auto, s_auto = quantize_nf4(vecs, use_rht=True, cpu_backend="auto")
    c_port, s_port = quantize_nf4(vecs, use_rht=True, cpu_backend="portable_cpp")
    c_np, s_np = quantize_nf4(vecs, use_rht=True, cpu_backend="numpy", use_neon=False)

    assert c_auto.shape == (n, (dim + 1) // 2) and c_auto.dtype == np.uint8
    assert s_auto.shape == (n,) and s_auto.dtype == np.float16
    assert np.array_equal(c_auto, c_port)
    assert np.array_equal(s_auto, s_port)
    # NumPy vs C++ float rounding can differ by at most 1 ULP on boundary ties
    assert float(np.mean(c_auto == c_np)) > 0.999
    assert float(np.max(np.abs(s_auto.astype(np.float32) - s_np.astype(np.float32)))) < 2e-4

    # Zero vector stays strictly zero
    assert np.all(c_auto[0] == 0) and float(s_auto[0]) == 0.0

    rec = dequantize_nf4(c_auto, s_auto, dim, use_rht=True)
    assert np.all(rec[0] == 0.0)
    if dim % 32 == 0:
        mse = float(np.mean(np.sum((vecs[1:] - rec[1:]) ** 2, axis=1)))
        sqnr_db = -10.0 * math.log10(max(mse, 1e-12))
        assert sqnr_db > 19.5, f"Expected ~20.2 dB SQNR with RHT on outlier vecs, got {sqnr_db:.2f} dB"

    # Empty array edge case
    ce, se = quantize_nf4(np.empty((0, dim), dtype=np.float32))
    assert ce.shape == (0, (dim + 1) // 2) and se.shape == (0,)
    assert dequantize_nf4(ce, se, dim).shape == (0, dim)


@pytest.mark.parametrize("mode", ["nf4_vqtbl", "binary_nf4"])
@pytest.mark.parametrize("use_rht", [True, False])
def test_compact_retrieval_index_nf4_single_vector_and_prequantized(mode: str, use_rht: bool) -> None:
    rng = np.random.default_rng(2026 + len(mode) + int(use_rht))
    n, dim = 257, 384
    docs = _unit_vecs(rng, n, dim)
    qs = _unit_vecs(rng, 12, dim)

    idx_auto = CompactRetrievalIndex(docs, mode=mode, nf4_use_rht=use_rht, cpu_backend="auto")
    idx_port = CompactRetrievalIndex(docs, mode=mode, nf4_use_rht=use_rht, cpu_backend="portable_cpp")
    idx_np = CompactRetrievalIndex(docs, mode=mode, nf4_use_rht=use_rht, cpu_backend="numpy", use_neon=False)
    idx_i8 = CompactRetrievalIndex(docs, mode="int8", cpu_backend="auto")
    idx_bi8 = CompactRetrievalIndex(docs, mode="binary_int8", cpu_backend="auto")

    # Verify ~2.0x RAM cut for nf4_vqtbl and ~1.8x RAM cut for binary_nf4
    if mode == "nf4_vqtbl":
        assert idx_i8.nbytes / idx_auto.nbytes > 1.98
    else:
        assert idx_bi8.nbytes / idx_auto.nbytes > 1.75

    sc_a = idx_auto.score_all(qs)
    sc_p = idx_port.score_all(qs)
    sc_n = idx_np.score_all(qs)
    assert sc_a.shape == (12, n)
    assert np.max(np.abs(sc_a - sc_p)) < 1e-4
    # Independent NumPy vs C++ quantization can flip <=1 midpoint-tie dim out of 98K (~1e-3 max, <1e-5 mean)
    assert float(np.mean(np.abs(sc_a - sc_n))) < 1e-5
    assert float(np.max(np.abs(sc_a - sc_n))) < 3e-3
    # Scoring the exact same prequantized NF4 codes on NumPy must match C++ to 1e-4!
    idx_same_np = CompactRetrievalIndex.from_prequantized(
        mode=mode,
        dim=dim,
        codes_nf4=idx_auto.codes_nf4,
        scales_f16=idx_auto.scales_f16,
        binary_u8=idx_auto.binary_u8 if mode == "binary_nf4" else None,
        nf4_use_rht=use_rht,
        nf4_rht_seed=idx_auto.nf4_rht_seed,
        use_neon=False,
        cpu_backend="numpy",
    )
    assert float(np.max(np.abs(sc_a - idx_same_np.score_all(qs)))) < 1e-4

    # Test Q=1, Q=4, Q=12 (hits 1q_1d, 4q_2d, and 8q_2d_sdot paths!)
    for q_cnt in (1, 4, 12):
        ti_a, ts_a = idx_auto.search(qs[:q_cnt], k=10, rerank_top_r=64)
        ti_p, ts_p = idx_port.search(qs[:q_cnt], k=10, rerank_top_r=64)
        assert np.array_equal(ti_a, ti_p)
        assert np.max(np.abs(ts_a - ts_p)) < 1e-4
        if mode == "nf4_vqtbl":
            for qi in range(q_cnt):
                exp = np.lexsort((np.arange(n, dtype=np.int32), -sc_a[qi]))[:10]
                assert np.array_equal(ti_a[qi], exp)
                assert np.max(np.abs(ts_a[qi] - sc_a[qi, exp])) < 1e-4

    # 1D query shape preservation
    ti1, ts1 = idx_auto.search(qs[0], k=5, rerank_top_r=64)
    assert ti1.shape == (5,) and ts1.shape == (5,)

    # Zero-copy from_prequantized (including read-only buffers!)
    c_ro = idx_auto.codes_nf4.copy(); c_ro.setflags(write=False)
    s_ro = idx_auto.scales_f16.copy(); s_ro.setflags(write=False)
    b_ro = None
    if mode == "binary_nf4":
        assert idx_auto.binary_u8 is not None
        b_ro = idx_auto.binary_u8.copy(); b_ro.setflags(write=False)
    idx_pq = CompactRetrievalIndex.from_prequantized(
        mode=mode,
        dim=dim,
        codes_nf4=c_ro,
        scales_f16=s_ro,
        binary_u8=b_ro,
        nf4_use_rht=use_rht,
        nf4_rht_seed=idx_auto.nf4_rht_seed,
    )
    assert idx_pq.codes_nf4 is not None and np.shares_memory(idx_pq.codes_nf4, c_ro)
    assert idx_pq.scales_f16 is not None and np.shares_memory(idx_pq.scales_f16, s_ro)
    if b_ro is not None:
        assert idx_pq.binary_u8 is not None and np.shares_memory(idx_pq.binary_u8, b_ro)
    ti_pq, ts_pq = idx_pq.search(qs[:4], k=10, rerank_top_r=64)
    ti_orig, ts_orig = idx_auto.search(qs[:4], k=10, rerank_top_r=64)
    assert np.array_equal(ti_pq, ti_orig)
    assert np.max(np.abs(ts_pq - ts_orig)) < 1e-5


@pytest.mark.parametrize("mode", ["nf4_vqtbl", "binary_nf4"])
@pytest.mark.parametrize("agg", ["maxsim", "hybrid", "top2_mean", "mean"])
def test_compact_retrieval_index_nf4_multivector_all_aggs(mode: str, agg: str) -> None:
    rng = np.random.default_rng(3000 + len(mode) + len(agg))
    doc_lens = [0, 1, 3, 2, 0, 5, 4, 1, 7, 2, 0, 3, 4, 2, 6, 1]
    offs = np.zeros(len(doc_lens) + 1, dtype=np.int32)
    np.cumsum(doc_lens, out=offs[1:])
    n_win = int(offs[-1])
    dim = 128
    vecs = _unit_vecs(rng, n_win, dim)
    qs = _unit_vecs(rng, 5, dim)

    idx_auto = CompactRetrievalIndex(vecs, doc_offsets=offs, mode=mode, agg=agg, cpu_backend="auto")
    idx_port = CompactRetrievalIndex(vecs, doc_offsets=offs, mode=mode, agg=agg, cpu_backend="portable_cpp")
    idx_np = CompactRetrievalIndex(vecs, doc_offsets=offs, mode=mode, agg=agg, cpu_backend="numpy", use_neon=False)

    sc_a = idx_auto.score_all(qs, agg=agg)
    sc_p = idx_port.score_all(qs, agg=agg)
    assert np.max(np.abs(sc_a - sc_p)) < 1e-4

    # Use large rerank_top_r so binary_nf4 shortlists all docs and matches exact score_all!
    ti_a, ts_a = idx_auto.search(qs, k=8, agg=agg, rerank_top_r=len(doc_lens))
    ti_p, ts_p = idx_port.search(qs, k=8, agg=agg, rerank_top_r=len(doc_lens))
    ti_n, ts_n = idx_np.search(qs, k=8, agg=agg, rerank_top_r=len(doc_lens))

    assert np.array_equal(ti_a, ti_p)
    assert np.max(np.abs(ts_a - ts_p)) < 1e-4
    assert np.array_equal(ti_a, ti_n)
    for qi in range(5):
        exp = np.lexsort((np.arange(len(doc_lens), dtype=np.int32), -sc_a[qi]))[:8]
        assert np.array_equal(ti_a[qi], exp)
        assert np.max(np.abs(ts_a[qi] - sc_a[qi, exp])) < 1e-4


def test_nf4_resolve_spec_guards_empty_and_engine_helper() -> None:
    assert resolve_index_spec(raw_dim=768, mode="nf4_vqtbl") == ("nf4_vqtbl", 768)
    assert resolve_index_spec(raw_dim=768, mode="nf4_vqtbl", mrl_dim=512) == ("nf4_vqtbl", 512)
    assert resolve_index_spec(raw_dim=768, mode="binary_nf4", is_mrl_trained=True) == ("binary_nf4", 512)
    assert resolve_index_spec(raw_dim=1024, mode="binary_nf4", is_mrl_trained=False) == ("binary_nf4", 1024)

    # Empty corpus N=0
    empty_idx = CompactRetrievalIndex(np.empty((0, 128), dtype=np.float32), mode="nf4_vqtbl")
    ti, ts = empty_idx.search(np.ones((2, 128), dtype=np.float32), k=3)
    assert ti.shape == (2, 3) and np.all(ti == -1) and np.all(ts == -1e30)

    # Vector space fail-closed guard
    rng = np.random.default_rng(77)
    v512 = _unit_vecs(rng, 16, 512)
    idx_vs = CompactRetrievalIndex(v512, mode="nf4_vqtbl", vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        idx_vs.search(v512[:2], k=3)
    ti_ok, _ = idx_vs.search(v512[:2], k=3, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    assert ti_ok.shape == (2, 3)

    # from_prequantized fail-closed validation
    c_bad = np.zeros((16, 10), dtype=np.uint8)
    s_ok = np.ones((16,), dtype=np.float16)
    with pytest.raises(ValueError, match="codes_nf4 must have shape"):
        CompactRetrievalIndex.from_prequantized(mode="nf4_vqtbl", dim=128, codes_nf4=c_bad, scales_f16=s_ok)
    with pytest.raises(ValueError, match="requires binary_u8"):
        CompactRetrievalIndex.from_prequantized(
            mode="binary_nf4", dim=128, codes_nf4=np.zeros((16, 64), dtype=np.uint8), scales_f16=s_ok
        )

    # build_engine_index passthrough
    class _DummyEngine:
        is_mrl_trained = False

    built = build_engine_index(_DummyEngine(), v512, mode="binary_nf4", nf4_use_rht=True)
    assert built.mode == "binary_nf4" and built.dim == 512 and built.codes_nf4 is not None
    assert NF4_LUT_I8.dtype == np.int8 and NF4_LUT_I8.shape == (16,)


# ---------------------------------------------------------------------------
# fs-p7wq: Multi-ISA C++17 SIMD FastScan + allow_bitset for e8_2b & l5_r4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symmetric", [True, False])
def test_e8_2b_fastscan_exhaustive_256_parity_nibbles_and_backends(symmetric: bool) -> None:
    """Verify all 256 byte/parity nibble patterns, non-multiple-of-32 tail (N=257), and exact backend parity."""
    rng = np.random.default_rng(7701 + int(symmetric))
    n_vecs, dim = 257, 128
    codes_u32 = np.zeros((n_vecs, dim // 16), dtype=np.uint32)
    # Exercise all 256 byte_lo/byte_hi values and all 16x16 parity nibble combinations
    for n in range(256):
        lo16 = (n & 0xFF) | (((n * 37 + 13) & 0xFF) << 8)
        hi16 = ((n * 73 + 5) & 0xFF) | ((n & 0xFF) << 8)
        codes_u32[n, :] = np.uint32(lo16 | (hi16 << 16))
    codes_u32[256, :] = np.uint32(0xFFFFFFFF)
    sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
    sb_f16[:, 0] = rng.uniform(0.015, 0.06, size=n_vecs).astype(np.float16)
    sb_f16[:, 1] = rng.uniform(-0.6, -0.2, size=n_vecs).astype(np.float16)

    q_rot = _unit_vecs(rng, 17, dim)
    q_const = rng.uniform(0.3, 0.7, size=17).astype(np.float32)

    ref = e8_2b_score_dense_cpu(q_rot, q_const, codes_u32, sb_f16, symmetric=symmetric, use_fastscan=False)
    sc_auto = e8_2b_score_dense_fastscan(q_rot, q_const, codes_u32, sb_f16, symmetric=symmetric, cpu_backend="auto")
    sc_port = e8_2b_score_dense_fastscan(
        q_rot, q_const, codes_u32, sb_f16, symmetric=symmetric, cpu_backend="portable_cpp"
    )
    sc_np = e8_2b_score_dense_fastscan(
        q_rot, q_const, codes_u32, sb_f16, symmetric=symmetric, cpu_backend="numpy", use_neon=False
    )
    sc_cpu = e8_2b_score_dense_cpu(q_rot, q_const, codes_u32, sb_f16, symmetric=symmetric)

    assert sc_auto.shape == (17, n_vecs)
    assert float(np.max(np.abs(sc_auto - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_port - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_np - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_cpu - ref))) <= 2e-5
    # SIMD (NEON/AVX2) and portable C++ share exact int18 arithmetic -> near-zero diff
    assert float(np.max(np.abs(sc_auto - sc_port))) <= 1e-6


@pytest.mark.parametrize("dim", [128, 384, 512, 1024])
@pytest.mark.parametrize("n_vecs", [0, 1, 15, 17, 31, 33, 133])
def test_e8_2b_fastscan_tails_batched_q_and_allow_bitset(dim: int, n_vecs: int) -> None:
    """Verify e8_2b FastScan scores, Top-K, Q=1/16/32, non-multiple-of-32 tails, and empty/sparse bitsets."""
    rng = np.random.default_rng(8100 + dim + n_vecs * 11)
    q_n = 16 if n_vecs == 133 else 3
    qs = _unit_vecs(rng, q_n, dim)
    q_const = rng.uniform(0.2, 0.8, size=q_n).astype(np.float32)

    if n_vecs == 0:
        empty_c = np.empty((0, dim // 16), dtype=np.uint32)
        empty_sb = np.empty((0, 2), dtype=np.float16)
        assert e8_2b_score_dense_fastscan(qs, q_const, empty_c, empty_sb).shape == (q_n, 0)
        ti, ts = e8_2b_topk_dense_fastscan(qs, q_const, empty_c, empty_sb, k=5)
        assert ti.shape == (q_n, 5) and np.all(ti == -1) and np.all(ts == -1e30)
        return

    codes_u32 = rng.integers(0, 2**32, size=(n_vecs, dim // 16), dtype=np.uint32)
    sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
    sb_f16[:, 0] = rng.uniform(0.015, 0.045, size=n_vecs).astype(np.float16)
    sb_f16[:, 1] = rng.uniform(-0.6, -0.3, size=n_vecs).astype(np.float16)
    codes_u32.setflags(write=False)
    sb_f16.setflags(write=False)

    ref = e8_2b_score_dense_cpu(qs, q_const, codes_u32, sb_f16, use_fastscan=False)
    sc = e8_2b_score_dense_fastscan(qs, q_const, codes_u32, sb_f16, cpu_backend="auto")
    assert float(np.max(np.abs(sc - ref))) <= 2e-5

    # Empty bitset -> all -1e30 / (-1, -1e30)
    bs_empty = np.zeros((0,), dtype=np.uint64)
    sc_em = e8_2b_score_dense_fastscan(qs, q_const, codes_u32, sb_f16, allow_bitset=bs_empty)
    assert np.all(sc_em == np.float32(-1e30))
    ti_em, ts_em = e8_2b_topk_dense_fastscan(qs, q_const, codes_u32, sb_f16, k=4, allow_bitset=bs_empty)
    assert np.all(ti_em == -1) and np.all(ts_em == np.float32(-1e30))

    # Sparse allow_bitset (including 1-bit / tail bits)
    sparse = np.zeros((n_vecs,), dtype=np.bool_)
    sparse[0] = True
    sparse[-1] = True
    if n_vecs > 19:
        sparse[17] = True
        sparse[n_vecs // 2] = True
    bs_sp = pack_allow_bitset(sparse, n_vecs)
    allowed_ids = np.flatnonzero(sparse).astype(np.int32)

    sc_sp_auto = e8_2b_score_dense_fastscan(qs, q_const, codes_u32, sb_f16, allow_bitset=bs_sp, cpu_backend="auto")
    sc_sp_port = e8_2b_score_dense_fastscan(qs, q_const, codes_u32, sb_f16, allow_bitset=bs_sp, cpu_backend="portable_cpp")
    assert np.all(sc_sp_auto[:, ~sparse] == np.float32(-1e30))
    assert float(np.max(np.abs(sc_sp_auto[:, sparse] - ref[:, sparse]))) <= 2e-5
    assert float(np.max(np.abs(sc_sp_auto[:, sparse] - sc_sp_port[:, sparse]))) <= 1e-6

    k = min(6, n_vecs + 2)
    ti_sp, ts_sp = e8_2b_topk_dense_fastscan(qs, q_const, codes_u32, sb_f16, k=k, allow_bitset=bs_sp, cpu_backend="auto")
    ti_sp_p, ts_sp_p = e8_2b_topk_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, k=k, allow_bitset=bs_sp, cpu_backend="portable_cpp"
    )
    assert np.array_equal(ti_sp, ti_sp_p)
    assert float(np.max(np.abs(ts_sp - ts_sp_p))) <= 1e-6
    eff_k = min(k, int(allowed_ids.size))
    for qi in range(q_n):
        valid_ids = ti_sp[qi, :eff_k]
        assert set(valid_ids.tolist()).issubset(set(allowed_ids.tolist()))
        assert np.all(ti_sp[qi, eff_k:] == -1)
        assert np.all(ts_sp[qi, eff_k:] == np.float32(-1e30))
        exp = allowed_ids[np.lexsort((allowed_ids, -ref[qi, allowed_ids]))[:eff_k]]
        assert float(np.max(np.abs(ts_sp[qi, :eff_k] - ref[qi, exp]))) <= 2e-5

    # 1D query shape preservation
    sc1 = e8_2b_score_dense_fastscan(qs[0], q_const[0], codes_u32, sb_f16)
    assert sc1.shape == (n_vecs,) and float(np.max(np.abs(sc1 - sc[0]))) <= 1e-6
    ti1, ts1 = e8_2b_topk_dense_fastscan(qs[0], q_const[0], codes_u32, sb_f16, k=min(4, n_vecs))
    assert ti1.shape == (min(4, n_vecs),) and ts1.shape == (min(4, n_vecs),)


@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
@pytest.mark.parametrize("dim", [128, 384, 512, 1024])
@pytest.mark.parametrize("n_vecs", [0, 1, 15, 17, 31, 33, 133])
def test_l5_r4_fastscan_all_compand_modes_tails_and_allow_bitset(
    compand_mode: str, dim: int, n_vecs: int
) -> None:
    """Verify l5_r4 FastScan across all compand modes, non-multiple-of-32 tails, Q=1/16, and allow_bitset."""
    rng = np.random.default_rng(9200 + dim + n_vecs * 13 + len(compand_mode) * 7)
    q_n = 16 if (n_vecs == 133 and dim in (512, 1024)) else 3
    qs = _unit_vecs(rng, q_n, dim)
    q_const = rng.uniform(0.2, 0.8, size=q_n).astype(np.float32)

    if n_vecs == 0:
        empty_c = np.empty((0, l5_r4_words_per_vec(dim)), dtype=np.uint32)
        empty_sb = np.empty((0, 2), dtype=np.float16)
        assert l5_r4_score_dense_fastscan(qs, q_const, empty_c, empty_sb, compand_mode=compand_mode).shape == (q_n, 0)
        ti, ts = l5_r4_topk_dense_fastscan(qs, q_const, empty_c, empty_sb, k=5, compand_mode=compand_mode)
        assert ti.shape == (q_n, 5) and np.all(ti == -1) and np.all(ts == -1e30)
        return

    codes_u32 = rng.integers(0, 2**32, size=(n_vecs, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
    sb_f16[:, 0] = rng.uniform(0.004, 0.015, size=n_vecs).astype(np.float16)
    sb_f16[:, 1] = rng.uniform(-0.6, -0.3, size=n_vecs).astype(np.float16)
    codes_u32.setflags(write=False)
    sb_f16.setflags(write=False)

    ref = l5_r4_score_dense_cpu(qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, use_fastscan=False)
    sc_auto = l5_r4_score_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, cpu_backend="auto"
    )
    sc_port = l5_r4_score_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, cpu_backend="portable_cpp"
    )
    sc_np = l5_r4_score_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, cpu_backend="numpy", use_neon=False
    )

    assert sc_auto.shape == (q_n, n_vecs)
    assert float(np.max(np.abs(sc_auto - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_port - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_np - ref))) <= 2e-5
    assert float(np.max(np.abs(sc_auto - sc_port))) <= 1e-6

    # Empty & sparse allow_bitset
    bs_empty = np.zeros((0,), dtype=np.uint64)
    assert np.all(
        l5_r4_score_dense_fastscan(qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, allow_bitset=bs_empty)
        == np.float32(-1e30)
    )
    ti_em, ts_em = l5_r4_topk_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, k=4, compand_mode=compand_mode, allow_bitset=bs_empty
    )
    assert np.all(ti_em == -1) and np.all(ts_em == np.float32(-1e30))

    sparse = np.zeros((n_vecs,), dtype=np.bool_)
    sparse[0] = True
    sparse[-1] = True
    if n_vecs > 20:
        sparse[16] = True
        sparse[n_vecs - 2] = True
    bs_sp = pack_allow_bitset(sparse, n_vecs)
    allowed_ids = np.flatnonzero(sparse).astype(np.int32)

    sc_sp = l5_r4_score_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, compand_mode=compand_mode, allow_bitset=bs_sp, cpu_backend="auto"
    )
    assert np.all(sc_sp[:, ~sparse] == np.float32(-1e30))
    assert float(np.max(np.abs(sc_sp[:, sparse] - ref[:, sparse]))) <= 2e-5

    k = min(6, n_vecs + 2)
    ti_sp, ts_sp = l5_r4_topk_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, k=k, compand_mode=compand_mode, allow_bitset=bs_sp, cpu_backend="auto"
    )
    ti_sp_p, ts_sp_p = l5_r4_topk_dense_fastscan(
        qs, q_const, codes_u32, sb_f16, k=k, compand_mode=compand_mode, allow_bitset=bs_sp, cpu_backend="portable_cpp"
    )
    assert np.array_equal(ti_sp, ti_sp_p)
    assert float(np.max(np.abs(ts_sp - ts_sp_p))) <= 1e-6
    eff_k = min(k, int(allowed_ids.size))
    for qi in range(q_n):
        assert set(ti_sp[qi, :eff_k].tolist()).issubset(set(allowed_ids.tolist()))
        assert np.all(ti_sp[qi, eff_k:] == -1)
        assert np.all(ts_sp[qi, eff_k:] == np.float32(-1e30))
        exp = allowed_ids[np.lexsort((allowed_ids, -ref[qi, allowed_ids]))[:eff_k]]
        assert float(np.max(np.abs(ts_sp[qi, :eff_k] - ref[qi, exp]))) <= 2e-5


def test_l5_r4_and_e8_2b_vpack_v3_end_to_end_mmap_q32_and_guards(tmp_path: Path) -> None:
    """End-to-end .vpack v3 mmap roundtrip, Q=32 batched search, allow_mask/allow_ids, and fail-closed guards."""
    rng = np.random.default_rng(7742)
    n_vecs, dim = 197, 256
    docs = _unit_vecs(rng, n_vecs, dim)
    qs = _unit_vecs(rng, 32, dim)

    for codec, cm in (("e8_2b", "none"), ("l5_r4", "none"), ("l5_r4", "dg_55_75"), ("l5_r4", "dg_65_75")):
        vp = CompressedVPackIndex.build(
            docs, codec=codec, l5_compand_mode=cm, include_rerank_fp16=False, use_metal=False
        )
        vp_path = tmp_path / f"v3_{codec}_{cm}.vpack"
        write_vpack_v3(vp_path, vp, list(range(n_vecs)))

        with open_vpack_v3(vp_path) as handle:
            idx = handle.index
            q_rot, _, _, q_const = prepare_queries_cpu(qs, idx.mu_f32, idx._r1_f32, idx._r2_f32)
            if codec == "e8_2b":
                ref = e8_2b_score_dense_cpu(q_rot, q_const, idx.codes_u32, idx.scale_bias_f16, use_fastscan=False)
            else:
                ref = l5_r4_score_dense_cpu(
                    q_rot, q_const, idx.codes_u32, idx.scale_bias_f16, compand_mode=cm, use_fastscan=False
                )

            sc = idx.score_dense(qs, use_metal=False)
            assert sc.shape == (32, n_vecs)
            assert float(np.max(np.abs(sc - ref))) <= 2e-5

            # Unfiltered Top-K search_dense (takes fused C++ FastScan Top-K path)
            ti, ts = idx.search_dense(qs, k=10, use_metal=False)
            for qi in range(32):
                exp = np.lexsort((np.arange(n_vecs, dtype=np.int32), -ref[qi]))[:10]
                assert float(np.max(np.abs(ts[qi] - ref[qi, exp]))) <= 2e-5

            # Dense allow_mask (> 50% allowed -> hits C++ in-scan allow_bitset Top-K path!)
            dense_mask = np.zeros((n_vecs,), dtype=np.bool_)
            dense_mask[::2] = True
            dense_mask[1::3] = True
            allowed_ids = np.flatnonzero(dense_mask).astype(np.int32)
            ti_f, ts_f = idx.search_dense(qs, k=8, allow_mask=dense_mask, use_metal=False)
            for qi in range(32):
                assert set(ti_f[qi].tolist()).issubset(set(allowed_ids.tolist()))
                exp_f = allowed_ids[np.lexsort((allowed_ids, -ref[qi, allowed_ids]))[:8]]
                assert float(np.max(np.abs(ts_f[qi] - ref[qi, exp_f]))) <= 2e-5

            # Empty allow_ids -> all -1 / -1e30
            ti_e, ts_e = idx.search_dense(qs[:2], k=5, allow_ids=[], use_metal=False)
            assert np.all(ti_e == -1) and np.all(ts_e == np.float32(-1e30))

    # Asymmetric l5_r4 (symmetric=False, compand_mode="none") parity + dual-grid guard
    c_l5 = rng.integers(0, 2**32, size=(67, l5_r4_words_per_vec(128)), dtype=np.uint32)
    sb_l5 = np.empty((67, 2), dtype=np.float16)
    sb_l5[:, 0] = rng.uniform(0.005, 0.015, size=67).astype(np.float16)
    sb_l5[:, 1] = rng.uniform(-0.5, -0.2, size=67).astype(np.float16)
    q128 = _unit_vecs(rng, 4, 128)
    qc4 = rng.uniform(0.2, 0.7, size=4).astype(np.float32)
    ref_asym = l5_r4_score_dense_cpu(q128, qc4, c_l5, sb_l5, symmetric=False, compand_mode="none", use_fastscan=False)
    got_asym = l5_r4_score_dense_cpu(q128, qc4, c_l5, sb_l5, symmetric=False, compand_mode="none", use_fastscan=True)
    assert float(np.max(np.abs(got_asym - ref_asym))) <= 2e-5

    with pytest.raises(ValueError, match="requires symmetric=True"):
        l5_r4_score_dense_fastscan(q128, qc4, c_l5, sb_l5, symmetric=False, compand_mode="dg_55_75")
    with pytest.raises(ValueError, match="Unsupported l5_r4 compand_mode"):
        l5_r4_topk_dense_fastscan(q128, qc4, c_l5, sb_l5, compand_mode="invalid_mode")


def test_l5_r4_and_e8_2b_fastscan_temp_ram_under_8mib() -> None:
    """Verify FastScan eliminates giant dense FP32 unpack spikes (temp RAM << 8 MiB)."""
    import tracemalloc

    rng = np.random.default_rng(7799)
    n_vecs, dim = 16_384, 1024  # Dense FP32 unpack would be 67.1 MiB!
    q1 = _unit_vecs(rng, 1, dim)
    qc1 = np.array([0.5], dtype=np.float32)
    e8_c = rng.integers(0, 2**32, size=(n_vecs, dim // 16), dtype=np.uint32)
    l5_c = rng.integers(0, 2**32, size=(n_vecs, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb = np.empty((n_vecs, 2), dtype=np.float16)
    sb[:, 0] = np.float16(0.01)
    sb[:, 1] = np.float16(-0.5)

    # Warm up library load before tracing allocations
    _ = e8_2b_score_dense_cpu(q1, qc1, e8_c[:64], sb[:64])
    _ = l5_r4_score_dense_cpu(q1, qc1, l5_c[:64], sb[:64], compand_mode="dg_55_75")

    tracemalloc.start()
    _ = e8_2b_score_dense_cpu(q1, qc1, e8_c, sb)
    _, pk_e8 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    _ = l5_r4_score_dense_cpu(q1, qc1, l5_c, sb, compand_mode="dg_55_75")
    _, pk_l5 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert pk_e8 < 8 * 1024 * 1024, f"e8_2b temp RAM exceeded 8 MiB: {pk_e8 / 1048576:.2f} MiB"
    assert pk_l5 < 8 * 1024 * 1024, f"l5_r4 temp RAM exceeded 8 MiB: {pk_l5 / 1048576:.2f} MiB"


def test_vpack_filtered_dense_in_scan_bitset_over_2048_with_and_without_rerank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise CompressedVPackIndex._search_dense_filtered C++ in-scan allow_bitset path (n_allowed > 2048)
    for both rr_store is None and rr_store is not None on e8_2b and l5_r4(dg_55_75)."""
    import fast_shared.vpack_compressed as vc

    rng = np.random.default_rng(8801)
    n_vecs, dim = 2600, 128
    docs = _unit_vecs(rng, n_vecs, dim)
    qs = _unit_vecs(rng, 5, dim)
    allow_mask = np.zeros((n_vecs,), dtype=np.bool_)
    allowed_ids = np.sort(rng.choice(n_vecs, size=2200, replace=False)).astype(np.int32)
    allow_mask[allowed_ids] = True
    allowed_set = set(allowed_ids.tolist())

    for codec, cm in (("e8_2b", "none"), ("l5_r4", "dg_55_75")):
        for include_rr in (False, True):
            idx = CompressedVPackIndex.build(
                docs,
                codec=codec,
                l5_compand_mode=cm,
                include_rerank_fp16=include_rr,
                use_metal=False,
            )
            q_rot, _, _, q_const = prepare_queries_cpu(qs, idx.mu_f32, idx._r1_f32, idx._r2_f32)
            if codec == "e8_2b":
                ref_s1 = e8_2b_score_dense_cpu(q_rot, q_const, idx.codes_u32, idx.scale_bias_f16, use_fastscan=False)
            else:
                ref_s1 = l5_r4_score_dense_cpu(
                    q_rot, q_const, idx.codes_u32, idx.scale_bias_f16, compand_mode=cm, use_fastscan=False
                )

            calls: list[bool] = []
            fn_name = "e8_2b_topk_dense_fastscan" if codec == "e8_2b" else "l5_r4_topk_dense_fastscan"
            orig_fn = getattr(vc, fn_name)

            def _spy(*args, _orig=orig_fn, **kwargs):
                calls.append(kwargs.get("allow_bitset") is not None)
                return _orig(*args, **kwargs)

            monkeypatch.setattr(vc, fn_name, _spy)
            ti, ts = idx.search_dense(qs, k=12, rerank_top_r=48, allow_mask=allow_mask, use_metal=False)
            monkeypatch.setattr(vc, fn_name, orig_fn)

            assert calls == [True], f"Expected C++ in-scan allow_bitset path for {codec} rr={include_rr}"
            assert ti.shape == (5, 12) and ts.shape == (5, 12)
            for qi in range(5):
                assert set(ti[qi].tolist()).issubset(allowed_set)
                if not include_rr:
                    exp = allowed_ids[np.lexsort((allowed_ids, -ref_s1[qi, allowed_ids]))[:12]]
                    assert float(np.max(np.abs(ts[qi] - ref_s1[qi, exp]))) <= 2e-5
                else:
                    assert idx.rerank_fp16 is not None
                    q_f16 = qs[qi].astype(np.float16).astype(np.float32)
                    exp_sc = (idx.rerank_fp16[ti[qi]].astype(np.float32) @ q_f16).astype(np.float32)
                    assert float(np.max(np.abs(ts[qi] - exp_sc))) <= 1e-6


def test_fastscan_q_chunk_boundary_and_parallel_topk_heap_merge() -> None:
    """Exercise Q > Q_CHUNK (Q=71 > 32 & 64) and multi-thread parallel Top-K heap merge (N=4099, max_threads=4)."""
    rng = np.random.default_rng(8802)
    n_vecs, dim, q_n, k = 4099, 128, 71, 13
    qs = _unit_vecs(rng, q_n, dim)
    qc = rng.uniform(0.1, 0.9, size=q_n).astype(np.float32)

    e8_c = rng.integers(0, 2**32, size=(n_vecs, dim // 16), dtype=np.uint32)
    l5_c = rng.integers(0, 2**32, size=(n_vecs, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb = np.empty((n_vecs, 2), dtype=np.float16)
    sb[:, 0] = rng.uniform(0.005, 0.02, size=n_vecs).astype(np.float16)
    sb[:, 1] = rng.uniform(-0.6, -0.1, size=n_vecs).astype(np.float16)

    allow_mask = np.zeros((n_vecs,), dtype=np.bool_)
    allow_mask[::3] = True
    allow_mask[1::5] = True
    allow_bs = pack_allow_bitset(allow_mask, n_vecs)
    allowed_ids = np.flatnonzero(allow_mask).astype(np.int32)

    # e8_2b: Q=71 crosses Q_CHUNK=32 twice; N=4099 * Q=71 * n_e8=16 = 4.65M > 2^18 forces n_tasks=4!
    e8_ref = e8_2b_score_dense_cpu(qs, qc, e8_c, sb, use_fastscan=False)
    e8_sc = e8_2b_score_dense_fastscan(qs, qc, e8_c, sb, max_threads=4)
    assert float(np.max(np.abs(e8_sc - e8_ref))) <= 2e-5
    e8_ti, e8_ts = e8_2b_topk_dense_fastscan(qs, qc, e8_c, sb, k=k, max_threads=4)
    e8_fi, e8_fs = e8_2b_topk_dense_fastscan(qs, qc, e8_c, sb, k=k, allow_bitset=allow_bs, max_threads=4)
    for qi in (0, 31, 32, 63, 64, 70):
        exp = np.lexsort((np.arange(n_vecs, dtype=np.int32), -e8_ref[qi]))[:k]
        assert float(np.max(np.abs(e8_ts[qi] - e8_ref[qi, exp]))) <= 2e-5
        assert set(e8_fi[qi].tolist()).issubset(set(allowed_ids.tolist()))
        exp_f = allowed_ids[np.lexsort((allowed_ids, -e8_ref[qi, allowed_ids]))[:k]]
        assert float(np.max(np.abs(e8_fs[qi] - e8_ref[qi, exp_f]))) <= 2e-5

    # l5_r4(dg_55_75): Q=71 crosses Q_CHUNK=64; N=4099 * Q=71 * B=4 = 1.16M > 2^17 forces n_tasks=4!
    l5_ref = l5_r4_score_dense_cpu(qs, qc, l5_c, sb, compand_mode="dg_55_75", use_fastscan=False)
    l5_sc = l5_r4_score_dense_fastscan(qs, qc, l5_c, sb, compand_mode="dg_55_75", max_threads=4)
    assert float(np.max(np.abs(l5_sc - l5_ref))) <= 2e-5
    l5_ti, l5_ts = l5_r4_topk_dense_fastscan(qs, qc, l5_c, sb, k=k, compand_mode="dg_55_75", max_threads=4)
    l5_fi, l5_fs = l5_r4_topk_dense_fastscan(
        qs, qc, l5_c, sb, k=k, compand_mode="dg_55_75", allow_bitset=allow_bs, max_threads=4
    )
    for qi in (0, 31, 32, 63, 64, 70):
        exp = np.lexsort((np.arange(n_vecs, dtype=np.int32), -l5_ref[qi]))[:k]
        assert float(np.max(np.abs(l5_ts[qi] - l5_ref[qi, exp]))) <= 2e-5
        assert set(l5_fi[qi].tolist()).issubset(set(allowed_ids.tolist()))
        exp_f = allowed_ids[np.lexsort((allowed_ids, -l5_ref[qi, allowed_ids]))[:k]]
        assert float(np.max(np.abs(l5_fs[qi] - l5_ref[qi, exp_f]))) <= 2e-5


def test_fastscan_nan_and_inf_query_propagation_and_topk_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NaN/±Inf queries never trigger llrint/comparator UB, propagate NaN in dense scores,
    and produce empty (-1, -1e30) Top-K results with zero bogus finite hits across all backends."""
    rng = np.random.default_rng(8803)
    n_vecs, dim = 67, 128
    e8_c = rng.integers(0, 2**32, size=(n_vecs, dim // 16), dtype=np.uint32)
    l5_c = rng.integers(0, 2**32, size=(n_vecs, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb = np.empty((n_vecs, 2), dtype=np.float16)
    sb[:, 0] = rng.uniform(0.005, 0.02, size=n_vecs).astype(np.float16)
    sb[:, 1] = rng.uniform(-0.5, -0.1, size=n_vecs).astype(np.float16)

    # Batch of 6 queries: [valid, NaN_coord, +Inf_coord, -Inf_coord, NaN_qconst, valid]
    qs = _unit_vecs(rng, 6, dim)
    qc = np.array([0.5, 0.5, 0.5, 0.5, np.nan, 0.4], dtype=np.float32)
    qs[1, 17] = np.nan
    qs[2, 33] = np.inf
    qs[3, 99] = -np.inf

    allow_mask = np.zeros((n_vecs,), dtype=np.bool_)
    allow_mask[::2] = True
    allow_bs = pack_allow_bitset(allow_mask, n_vecs)

    e8_ref_valid = e8_2b_score_dense_cpu(qs[[0, 5]], qc[[0, 5]], e8_c, sb, use_fastscan=False)
    l5_ref_valid = l5_r4_score_dense_cpu(qs[[0, 5]], qc[[0, 5]], l5_c, sb, compand_mode="dg_55_75", use_fastscan=False)

    for backend in ("auto", "portable_cpp", "numpy"):
        e8_sc = e8_2b_score_dense_fastscan(qs, qc, e8_c, sb, cpu_backend=backend)
        l5_sc = l5_r4_score_dense_fastscan(qs, qc, l5_c, sb, compand_mode="dg_55_75", cpu_backend=backend)
        assert float(np.max(np.abs(e8_sc[[0, 5]] - e8_ref_valid))) <= 2e-5
        assert float(np.max(np.abs(l5_sc[[0, 5]] - l5_ref_valid))) <= 2e-5
        # NaN in q_c_rot or q_const must propagate to all NaN scores
        for bad_q in (1, 4):
            assert np.all(np.isnan(e8_sc[bad_q]))
            assert np.all(np.isnan(l5_sc[bad_q]))
        if backend != "numpy":
            # C++ LUT builders also map ±Inf queries cleanly to NaN without llrint(Inf) UB
            for inf_q in (2, 3):
                assert np.all(np.isnan(e8_sc[inf_q]))
                assert np.all(np.isnan(l5_sc[inf_q]))

        # Filtered dense scores keep -1e30 on disallowed docs and NaN on allowed docs
        e8_fsc = e8_2b_score_dense_fastscan(qs, qc, e8_c, sb, allow_bitset=allow_bs, cpu_backend=backend)
        assert np.all(np.isnan(e8_fsc[1, allow_mask]))
        assert np.all(e8_fsc[1, ~allow_mask] == np.float32(-1e30))

        # Top-K must NEVER return bogus finite hits for NaN/±Inf queries
        e8_ti, e8_ts = e8_2b_topk_dense_fastscan(qs, qc, e8_c, sb, k=5, cpu_backend=backend)
        l5_ti, l5_ts = l5_r4_topk_dense_fastscan(qs, qc, l5_c, sb, k=5, compand_mode="dg_55_75", cpu_backend=backend)
        for bad_q in (1, 2, 3, 4):
            assert np.all(e8_ti[bad_q] == -1) and np.all(e8_ts[bad_q] == np.float32(-1e30))
            assert np.all(l5_ti[bad_q] == -1) and np.all(l5_ts[bad_q] == np.float32(-1e30))
        for ok_q in (0, 5):
            assert np.all(e8_ti[ok_q] >= 0) and np.all(np.isfinite(e8_ts[ok_q]))
            assert np.all(l5_ti[ok_q] >= 0) and np.all(np.isfinite(l5_ts[ok_q]))

    # End-to-end CompressedVPackIndex.search_dense with rerank_fp16 when stage-1 q_rot is NaN:
    # must drop -1 candidates instead of indexing rr_store[-1]!
    docs = _unit_vecs(rng, 48, 128)
    idx_rr = CompressedVPackIndex.build(docs, codec="l5_r4", include_rerank_fp16=True, use_metal=False)
    import fast_shared.vpack_compressed as vc
    original_rotate = vc.fwht128x2

    def rotate_first_nan(centered, r1, r2):
        rotated = original_rotate(centered, r1, r2)
        rotated[0, 5] = np.nan
        return rotated

    monkeypatch.setattr(vc, "fwht128x2", rotate_first_nan)
    ti_rr, ts_rr = idx_rr.search_dense(np.vstack([docs[0], docs[3]]), k=4, use_metal=False)
    assert np.all(ti_rr[0] == -1) and np.all(ts_rr[0] == np.float32(-1e30))
    assert int(ti_rr[1, 0]) == 3 and np.isfinite(ts_rr[1, 0])


def test_fastscan_small_dim_fallback_c_abi_guards_and_1d_query_consistency() -> None:
    """Verify D=16/32/48 e8_2b NumPy fallback, C ABI invalid-D guards, and 1D/2D query shape consistency."""
    from fast_shared.cpu_kernels import get_cpu_retrieval_lib

    rng = np.random.default_rng(8804)
    # 1. D=16, 32, 48 e8_2b_score_dense_cpu falls through cleanly to exact NumPy path
    for dim in (16, 32, 48):
        n_vecs = 25
        qs = _unit_vecs(rng, 3, dim)
        qc = rng.uniform(0.2, 0.8, size=3).astype(np.float32)
        codes = rng.integers(0, 2**32, size=(n_vecs, dim // 16), dtype=np.uint32)
        sb = np.empty((n_vecs, 2), dtype=np.float16)
        sb[:, 0] = np.float16(0.01)
        sb[:, 1] = np.float16(-0.3)
        allow_mask = (np.arange(n_vecs) % 2) == 0
        allow_bs = pack_allow_bitset(allow_mask, n_vecs)

        got = e8_2b_score_dense_cpu(qs, qc, codes, sb, allow_bitset=allow_bs, use_fastscan=True)
        ref = e8_2b_score_dense_cpu(qs, qc, codes, sb, allow_bitset=allow_bs, use_fastscan=False)
        assert np.array_equal(got, ref)

    # 2. Direct C ABI invalid-D guards (D=32 for e8_2b, D=64 for l5_r4): zero over-read, clean return/fill_empty
    _, lib = get_cpu_retrieval_lib(cpu_backend="auto")
    assert lib is not None
    q_dummy = np.zeros((2, 64), dtype=np.float32)
    qc_dummy = np.zeros((2,), dtype=np.float32)
    c_dummy = np.zeros((4, 8), dtype=np.uint32)
    sb_dummy = np.zeros((4, 2), dtype=np.uint16)

    sentinel_sc = np.full((2, 4), 123.5, dtype=np.float32)
    lib.fast_cpu_e8_2b_scores(
        q_dummy.ctypes.data, qc_dummy.ctypes.data, c_dummy.ctypes.data, sb_dummy.ctypes.data,
        2, 4, 32, 1, 1, sentinel_sc.ctypes.data,
    )
    assert np.all(sentinel_sc == np.float32(123.5))

    lib.fast_cpu_l5_r4_scores(
        q_dummy.ctypes.data, qc_dummy.ctypes.data, c_dummy.ctypes.data, sb_dummy.ctypes.data,
        2, 4, 64, 1, 0, 1, sentinel_sc.ctypes.data,
    )
    assert np.all(sentinel_sc == np.float32(123.5))

    tk_i = np.full((2, 3), 99, dtype=np.int32)
    tk_s = np.full((2, 3), 99.0, dtype=np.float32)
    lib.fast_cpu_e8_2b_topk(
        q_dummy.ctypes.data, qc_dummy.ctypes.data, c_dummy.ctypes.data, sb_dummy.ctypes.data,
        2, 4, 32, 1, 3, 1, tk_i.ctypes.data, tk_s.ctypes.data,
    )
    assert np.all(tk_i == -1) and np.all(tk_s == np.float32(-1e30))

    tk_i.fill(99)
    tk_s.fill(99.0)
    lib.fast_cpu_l5_r4_topk(
        q_dummy.ctypes.data, qc_dummy.ctypes.data, c_dummy.ctypes.data, sb_dummy.ctypes.data,
        2, 4, 64, 1, 0, 3, 1, tk_i.ctypes.data, tk_s.ctypes.data,
    )
    assert np.all(tk_i == -1) and np.all(tk_s == np.float32(-1e30))

    # 3. 1D query shape consistency across N==0, N>0, use_fastscan=True, and use_fastscan=False
    dim = 128
    q1d = _unit_vecs(rng, 1, dim)[0]
    qc_scalar = np.float32(0.5)
    e8_empty = np.empty((0, dim // 16), dtype=np.uint32)
    l5_empty = np.empty((0, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb_empty = np.empty((0, 2), dtype=np.float16)

    for use_fs in (True, False):
        assert e8_2b_score_dense_cpu(q1d, qc_scalar, e8_empty, sb_empty, use_fastscan=use_fs).shape == (0,)
        assert l5_r4_score_dense_cpu(q1d, qc_scalar, l5_empty, sb_empty, use_fastscan=use_fs).shape == (0,)
        assert e8_2b_score_dense_cpu(q1d[None, :], np.array([0.5], dtype=np.float32), e8_empty, sb_empty, use_fastscan=use_fs).shape == (1, 0)
        assert l5_r4_score_dense_cpu(q1d[None, :], np.array([0.5], dtype=np.float32), l5_empty, sb_empty, use_fastscan=use_fs).shape == (1, 0)

    e8_c16 = rng.integers(0, 2**32, size=(19, dim // 16), dtype=np.uint32)
    l5_c16 = rng.integers(0, 2**32, size=(19, l5_r4_words_per_vec(dim)), dtype=np.uint32)
    sb16 = np.empty((19, 2), dtype=np.float16)
    sb16[:, 0] = np.float16(0.01)
    sb16[:, 1] = np.float16(-0.4)

    e8_1d_fs = e8_2b_score_dense_cpu(q1d, qc_scalar, e8_c16, sb16, use_fastscan=True)
    e8_1d_np = e8_2b_score_dense_cpu(q1d, qc_scalar, e8_c16, sb16, use_fastscan=False)
    assert e8_1d_fs.shape == (19,) and e8_1d_np.shape == (19,)
    assert float(np.max(np.abs(e8_1d_fs - e8_1d_np))) <= 2e-5

    l5_1d_fs = l5_r4_score_dense_cpu(q1d, qc_scalar, l5_c16, sb16, compand_mode="dg_65_75", use_fastscan=True)
    l5_1d_np = l5_r4_score_dense_cpu(q1d, qc_scalar, l5_c16, sb16, compand_mode="dg_65_75", use_fastscan=False)
    assert l5_1d_fs.shape == (19,) and l5_1d_np.shape == (19,)
    assert float(np.max(np.abs(l5_1d_fs - l5_1d_np))) <= 2e-5

    with pytest.raises(ValueError, match="1D or 2D"):
        e8_2b_score_dense_cpu(np.zeros((1, 2, dim), dtype=np.float32), np.array([0.5], dtype=np.float32), e8_c16, sb16)
    with pytest.raises(ValueError, match="q_const size"):
        l5_r4_score_dense_cpu(q1d[None, :], np.array([0.5, 0.6], dtype=np.float32), l5_c16, sb16)


def test_compact_retrieval_index_allow_bitset_fastpath_parity_and_dispatch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-shg1` Part A: `CompactRetrievalIndex` filtered search invokes shipped C++17 `allow_bitset` kernels
    across all 4 quantized modes (`int8`, `nf4_vqtbl`, `binary_int8`, `binary_nf4`), selectivities `0%/1%/10%/50%/80%/100%`,
    1D/2D queries, backends (`neon`, `portable_cpp`, `numpy`), and deterministic smallest-doc-ID tie-breaking."""
    import functools
    import fast_shared.cpu_kernels as ck
    from fast_shared.retrieval_index import CompactRetrievalIndex

    rng = np.random.default_rng(20261210)
    n_docs, dim, k, top_r = 512, 128, 10, 32
    docs = _unit_vecs(rng, n_docs, dim)
    # Inject exact duplicate rows to exercise deterministic smallest-doc-ID tie-breaking across allowed sets
    for dup_i in (17, 91, 203, 411):
        docs[dup_i] = docs[5]
    q_16 = _unit_vecs(rng, 16, dim)
    q_1 = q_16[:1]
    q_1d = q_16[0]

    # Selectivities: 0% (empty), 1% (n_allowed=5 < k=10), 10% (51 > top_r=32), 50%, 80%, 100%
    selectivity_masks: dict[str, np.ndarray] = {}
    for name, count in (("0%", 0), ("1%", 5), ("10%", 51), ("50%", 256), ("80%", 410), ("100%", n_docs)):
        mask = np.zeros((n_docs,), dtype=np.bool_)
        if count == n_docs:
            mask[:] = True
        elif count > 0:
            # Ensure duplicate tie group is included for >= 10% so ties are actively exercised
            chosen = rng.choice(n_docs, size=count, replace=False)
            mask[chosen] = True
            if count >= 10:
                mask[[5, 17, 91, 203, 411]] = True
        selectivity_masks[name] = mask

    # Detect available C++ backends alongside numpy
    backends: list[str] = ["numpy"]
    for cand_be in ("portable_cpp", "neon"):
        eff_be, lib = ck.get_cpu_retrieval_lib(cpu_backend=cand_be, use_neon=(cand_be == "neon"))
        if lib is not None and eff_be not in backends:
            backends.append(eff_be)
    assert len(backends) >= 2, f"Expected compiled C++ backend alongside numpy, got {backends}"

    for mode, expected_fn_gt_r, expected_fn_le_r in (
        ("int8", "search_int8_topk", "search_int8_topk"),
        ("nf4_vqtbl", "search_nf4_vqtbl_topk", "search_nf4_vqtbl_topk"),
        ("binary_int8", "search_binary_int8_topk", "search_int8_topk"),
        ("binary_nf4", "search_binary_nf4_topk", "search_nf4_vqtbl_topk"),
    ):
        idx_by_be = {
            be: CompactRetrievalIndex(
                docs,
                mode=mode,  # type: ignore[arg-type]
                use_neon=(be == "neon"),
                cpu_backend=be,  # type: ignore[arg-type]
                max_threads=2,
            )
            for be in backends
        }
        # Exact reference via numpy backend (unfiltered for 100% check too)
        ref_unfilt_i, ref_unfilt_s = idx_by_be["numpy"].search(q_16, k=k, rerank_top_r=top_r)

        for sel_name, mask in selectivity_masks.items():
            allowed_ids = np.flatnonzero(mask).astype(np.int32)
            n_allowed = int(allowed_ids.size)
            allowed_set = set(allowed_ids.tolist())

            ref_i, ref_s = idx_by_be["numpy"].search(q_16, k=k, rerank_top_r=top_r, allow_mask=mask)
            assert ref_i.shape == (16, k) and ref_s.shape == (16, k)

            if n_allowed == 0:
                assert np.all(ref_i == -1) and np.all(ref_s == np.float32(-1e30))
            elif n_allowed < k:
                assert np.all(ref_i[:, :n_allowed] >= 0)
                assert np.all(ref_i[:, n_allowed:] == -1)
                assert np.all(ref_s[:, n_allowed:] == np.float32(-1e30))
            elif n_allowed == n_docs:
                np.testing.assert_array_equal(ref_i, ref_unfilt_i)
                np.testing.assert_allclose(ref_s, ref_unfilt_s, atol=1e-6, rtol=0.0)

            for be in backends:
                idx = idx_by_be[be]
                # Spy on the shipped C++ allow_bitset wrapper to PROVE it is called for every non-empty selectivity
                fn_name = expected_fn_le_r if n_allowed <= top_r else expected_fn_gt_r
                orig_fn = getattr(ck, fn_name)
                spy_calls: list[tuple[str, bool, np.dtype | None]] = []

                @functools.wraps(orig_fn)
                def _spy(*args, _orig=orig_fn, _name=fn_name, **kwargs):
                    bs = kwargs.get("allow_bitset")
                    spy_calls.append((_name, bs is not None, bs.dtype if isinstance(bs, np.ndarray) else None))
                    return _orig(*args, **kwargs)

                monkeypatch.setattr(ck, fn_name, _spy)
                got_16_i, got_16_s = idx.search(q_16, k=k, rerank_top_r=top_r, allow_mask=mask)
                got_1_i, got_1_s = idx.search(q_1, k=k, rerank_top_r=top_r, allow_ids=allowed_ids)
                got_1d_i, got_1d_s = idx.search(q_1d, k=k, rerank_top_r=top_r, allow_mask=mask)
                monkeypatch.setattr(ck, fn_name, orig_fn)

                if n_allowed > 0:
                    assert len(spy_calls) == 3, f"mode={mode} be={be} sel={sel_name} did not invoke {fn_name}"
                    assert all(ok and dt == np.uint64 for _, ok, dt in spy_calls), f"Bad allow_bitset spy: {spy_calls}"
                else:
                    assert spy_calls == []

                # Bit-exact doc-ID parity (including ties & sentinels) and <= 1e-6 (0.0 on C++ vs ref) float32 parity
                np.testing.assert_array_equal(
                    got_16_i, ref_i, err_msg=f"ID mismatch mode={mode} be={be} sel={sel_name}"
                )
                np.testing.assert_allclose(
                    got_16_s, ref_s, atol=1e-6, rtol=0.0, err_msg=f"Score mismatch mode={mode} be={be} sel={sel_name}"
                )
                # 1D and Q=1 queries match row 0 of Q=16 bit-identically
                assert got_1_i.shape == (1, k) and got_1d_i.shape == (k,)
                np.testing.assert_array_equal(got_1_i[0], got_16_i[0])
                np.testing.assert_array_equal(got_1_s[0], got_16_s[0])
                np.testing.assert_array_equal(got_1d_i, got_16_i[0])
                np.testing.assert_array_equal(got_1d_s, got_16_s[0])
                # Every returned non-sentinel ID must belong to allowed_set
                valid_ids = got_16_i[got_16_i >= 0]
                assert set(valid_ids.tolist()).issubset(allowed_set)

        # Deterministic smallest-doc-ID tie-break check when querying the duplicated vector docs[5]
        tie_mask = np.zeros((n_docs,), dtype=np.bool_)
        tie_mask[[5, 17, 91, 203, 411]] = True
        for be in backends:
            ti, ts = idx_by_be[be].search(docs[5], k=5, rerank_top_r=top_r, allow_mask=tie_mask)
            np.testing.assert_array_equal(ti, np.array([5, 17, 91, 203, 411], dtype=np.int32))
            assert float(np.max(ts) - np.min(ts)) == 0.0

    # Multi-window filtered search regression sanity check across all 4 quantized modes
    offs = np.array([0, 3, 7, 10, 14, 18, 22, 26, 30], dtype=np.int32)
    mw_docs = _unit_vecs(rng, int(offs[-1]), dim)
    mw_allow = np.array([1, 3, 5, 7], dtype=np.int32)
    for mode in ("int8", "nf4_vqtbl", "binary_int8", "binary_nf4"):
        mw_idx = CompactRetrievalIndex(mw_docs, doc_offsets=offs, mode=mode, max_threads=2)  # type: ignore[arg-type]
        mi, ms = mw_idx.search(mw_docs[10], k=3, rerank_top_r=8, allow_ids=mw_allow)
        assert mi.shape == (3,) and ms.shape == (3,)
        assert set(mi.tolist()).issubset({1, 3, 5, 7})
        assert int(mi[0]) == 3


def test_compact_retrieval_index_nan_safety_and_dense_boundary_ties_cpu() -> None:
    """Verify `_exact_topk_row` NaN-skipping and deterministic smallest-doc-ID tie-breaking across
    filtered & unfiltered `fp32`, `fp16`, and `int8` (NumPy backend)."""
    from fast_shared.retrieval_index import CompactRetrievalIndex, _exact_topk_row

    # 1. Direct _exact_topk_row edge cases: partial NaN (< eff_k finite), all NaN, and boundary ties
    ids = np.array([2, 5, 11, 17, 23, 31], dtype=np.int32)
    row_partial_nan = np.array([np.nan, 0.5, np.nan, 0.5, np.nan, np.nan], dtype=np.float32)
    ti_p, ts_p = _exact_topk_row(row_partial_nan, ids, eff_k=4)
    np.testing.assert_array_equal(ti_p, np.array([5, 17], dtype=np.int32))
    np.testing.assert_array_equal(ts_p, np.array([0.5, 0.5], dtype=np.float32))

    row_all_nan = np.full((6,), np.nan, dtype=np.float32)
    ti_a, ts_a = _exact_topk_row(row_all_nan, ids, eff_k=4)
    assert ti_a.size == 0 and ts_a.size == 0

    row_ties = np.array([0.8, 0.8, 0.8, 0.9, 0.8, 0.1], dtype=np.float32)
    ti_t, ts_t = _exact_topk_row(row_ties, ids, eff_k=3)
    np.testing.assert_array_equal(ti_t, np.array([17, 2, 5], dtype=np.int32))
    np.testing.assert_allclose(ts_t, np.array([0.9, 0.8, 0.8], dtype=np.float32), atol=0.0)

    # 2. End-to-end filtered & unfiltered dense fp32/fp16 and int8(numpy) with boundary ties + NaN scores
    rng = np.random.default_rng(20261211)
    n_docs, dim, k = 64, 64, 5
    base_docs = _unit_vecs(rng, n_docs, dim)
    # Create an exact tie group at identical vector base_docs[4] so rank k boundary sits inside the tie group
    tie_ids = [4, 12, 20, 28, 36, 44, 52]
    for tid in tie_ids[1:]:
        base_docs[tid] = base_docs[4]
    q = base_docs[4]
    allow_mask = np.zeros((n_docs,), dtype=np.bool_)
    allow_mask[[12, 20, 28, 36, 44, 52, 0, 1, 2]] = True

    for mode in ("fp32", "fp16", "int8"):
        idx = CompactRetrievalIndex(base_docs, mode=mode, cpu_backend="numpy", use_neon=False)  # type: ignore[arg-type]
        # Unfiltered: smallest 5 IDs from tie_ids MUST win deterministically
        ui, us = idx.search(q, k=k)
        np.testing.assert_array_equal(ui, np.array([4, 12, 20, 28, 36], dtype=np.int32))
        assert float(np.max(us) - np.min(us)) == 0.0
        # Filtered (excluding doc 4): smallest 5 allowed tie IDs MUST win deterministically
        fi, fs = idx.search(q, k=k, allow_mask=allow_mask)
        np.testing.assert_array_equal(fi, np.array([12, 20, 28, 36, 44], dtype=np.int32))
        assert float(np.max(fs) - np.min(fs)) == 0.0

    # 3. NaN-corrupted dense_vecs & scores: never crash, skip NaNs, pad remaining slots with (-1, -1e30)
    for mode in ("fp32", "fp16"):
        nan_docs = base_docs.copy()
        # Keep only 2 non-NaN docs (indices 10 and 30)
        nan_docs[:] = np.nan
        nan_docs[10] = base_docs[10]
        nan_docs[30] = base_docs[30]
        idx_nan = CompactRetrievalIndex(nan_docs, mode=mode, cpu_backend="numpy", use_neon=False)  # type: ignore[arg-type]
        ui, us = idx_nan.search(base_docs[10], k=k)
        assert int(ui[0]) == 10 and int(ui[1]) == 30
        assert np.all(ui[2:] == -1) and np.all(us[2:] == np.float32(-1e30))

        # Filtered subset containing only 1 non-NaN doc (30) + 3 NaN docs
        fi, fs = idx_nan.search(base_docs[10], k=k, allow_ids=[0, 1, 2, 30])
        assert int(fi[0]) == 30
        assert np.all(fi[1:] == -1) and np.all(fs[1:] == np.float32(-1e30))

        # Filtered subset with ALL NaNs -> all (-1, -1e30), zero ValueError
        ai, a_s = idx_nan.search(base_docs[10], k=k, allow_ids=[0, 1, 2, 3])
        assert np.all(ai == -1) and np.all(a_s == np.float32(-1e30))

    # 4. NaN score row in int8 unfiltered numpy fallback (via NaN scale) skips NaN rows cleanly
    idx_i8_nan = CompactRetrievalIndex(base_docs[:8], mode="int8", cpu_backend="numpy", use_neon=False)
    assert idx_i8_nan.scales_f16 is not None
    idx_i8_nan.scales_f16[:] = np.float16(np.nan)
    idx_i8_nan.scales_f16[3] = np.float16(0.01)
    ni, ns = idx_i8_nan.search(base_docs[3], k=4)
    assert int(ni[0]) == 3 and np.all(ni[1:] == -1) and np.all(ns[1:] == np.float32(-1e30))


def test_pq4d_lut6_batched_selection_matches_small_groups() -> None:
    """Exercise multiple selection slabs, tied scores, sentinels and a short final block."""
    from fast_shared.cpu_kernels import resolve_cpu_backend

    if resolve_cpu_backend("auto") != "avx2":
        pytest.skip("the AVX2 slab selection path needs native AVX2")
    rng = np.random.default_rng(92171)
    count, dim = 2051, 384
    blocks = rng.integers(0, 256, ((count + 31) // 32, dim // 8, 32), dtype=np.uint8)
    blocks[16:32] = blocks[:16]
    book = rng.standard_normal((16, 4)).astype(np.float32)
    queries = rng.standard_normal((36, dim)).astype(np.float32)
    const = rng.standard_normal(len(queries)).astype(np.float32)
    sb = np.column_stack((rng.uniform(0.9, 1.1, count), rng.uniform(-0.6, -0.4, count))).astype(np.float16)
    sb[512:1024] = sb[:512]
    sb[1025] = (0, 1)
    kwargs = dict(num_vectors=count, k=11, lut_bits=6, polish_extra=0, cpu_backend="avx2", max_threads=1)
    ids, scores = pq4d_c16_topk_dense_fastscan(queries, const, book, blocks, sb, **kwargs)
    for offset in range(0, len(queries), 4):
        group = slice(offset, offset + 4)
        want_ids, want_scores = pq4d_c16_topk_dense_fastscan(queries[group], const[group], book, blocks, sb, **kwargs)
        np.testing.assert_array_equal(ids[group], want_ids)
        np.testing.assert_array_equal(scores[group].view(np.uint32), want_scores.view(np.uint32))


def test_pq4d_short_batches_match_serial_across_worker_boundaries():
    # Enough work to enter native parallel scanning even at Q=4. Repeated
    # rows force score ties across worker partitions and a partial last block.
    rng = np.random.default_rng(4129)
    n, dim = 8195, 512
    queries = _unit_vecs(rng, 16, dim)
    constants = np.ones(16, dtype=np.float32)
    codes = rng.integers(0, 2**32, (97, dim // 32), dtype=np.uint32)
    codes = np.resize(codes, (n, dim // 32))
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    book = rng.standard_normal((16, 4), dtype=np.float32)

    def run(q, threads):
        return pq4d_c16_topk_dense_fastscan(
            queries[:q], constants[:q], book, blocks, num_vectors=n,
            k=128, polish_extra=48, raw_codes=codes, max_threads=threads,
        )

    ids, scores = run(16, 1)
    for count in (3, 4, 5, 7, 8, 12, 15, 16):
        got_ids, got_scores = run(count, 4)
        np.testing.assert_array_equal(got_ids, ids[:count])
        np.testing.assert_array_equal(got_scores, scores[:count])
