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
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_topk_dense_fast,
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
    gw1b_4bq_score_dense_cpu,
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
