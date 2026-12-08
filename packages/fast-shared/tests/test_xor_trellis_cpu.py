"""100% CPU-only unit tests for `fast_shared.xor_trellis_metal`.

Strictly forces `mx.set_default_device(mx.cpu)` across every MLX test and verifies
zero-MLX eager import in a clean subprocess so Metal GPU is NEVER touched locally.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Iterator

import numpy as np
import pytest

from fast_shared.xor_trellis_metal import (
    DEFAULT_XORT_L,
    FP4_PALETTES,
    MASKS_BY_L,
    PAL16_FP4,
    PAL16_FP4_NORM,
    PAL16_FP4_RMS,
    XORT_G128_BPW,
    XORT_G128_BYTES_PER_GROUP,
    XORT_G128_FORMAT_ID,
    XORT_G128_FORMAT_VERSION,
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    XORT_VALID_DEPTHS,
    XortQuantStats,
    _build_pal256_h2_np,
    _normalize_omega_block_np,
    build_decoded_states_np,
    dequantize_xor_trellis_metal,
    dequantize_xor_trellis_np,
    gather_qmm_xor_trellis,
    pack_xort_g128_np,
    qmm_xor_trellis,
    quantize_xor_trellis_weights,
    unpack_xort_g128_np,
    validate_xort_g128_tensors,
    viterbi_encode_xor_trellis_gpu,
    viterbi_encode_xor_trellis_np,
    xort_g128_metadata,
)


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure every test executes strictly on CPU (never touching Metal GPU)."""
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_random_xort_g128(
    shape_prefix: tuple[int, ...],
    K: int,
    L: int,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.002, 0.008),
) -> tuple[np.ndarray, np.ndarray]:
    n_g128 = (K + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    packed = rng.integers(
        0, 1 << 32, size=(*shape_prefix, n_g128 * XORT_G128_PACKED_WORDS), dtype=np.uint32
    )
    bnd = rng.integers(0, 1 << (L - 2), size=(*shape_prefix, n_g128), dtype=np.uint32)
    scales = rng.uniform(scale_range[0], scale_range[1], size=(*shape_prefix, n_g128)).astype(
        np.float16
    )
    meta = bnd | (scales.view(np.uint16).astype(np.uint32) << np.uint32(16))
    return np.ascontiguousarray(packed, dtype=np.uint32), np.ascontiguousarray(meta, dtype=np.uint32)


def _sim_u64_word16(w_lo: int, w_hi: int, L: int) -> tuple[int, int]:
    """Exact Python mirror of Metal `xort_u64_l{12,14,16}`."""
    s = (int(w_lo) & 0xFFFFFFFF) | ((int(w_hi) & 0xFFFFFFFF) << 32)
    m32 = 0xFFFFFFFF
    if L == 16:
        s1 = (s >> 1) & m32
        s2 = (s >> 2) & m32
        s4 = (s >> 4) & m32
        s5 = (s >> 5) & m32
        s7 = (s >> 7) & m32
        s9 = (s >> 9) & m32
        s11 = (s >> 11) & m32
        s13 = (s >> 13) & m32
        s14 = (s >> 14) & m32
        p = s2 ^ s5 ^ s9 ^ s14
        t7_11 = s7 ^ s11
        q0 = s4 ^ s13 ^ t7_11
        q1 = s1 ^ s14 ^ t7_11
        bp = (w_lo & m32) ^ ((q0 & 0x55555555) | (q1 & 0xAAAAAAAA))
        return p, bp
    if L == 14:
        p = ((s >> 2) ^ (s >> 5) ^ (s >> 9)) & m32
        t7_11 = ((s >> 7) ^ (s >> 11)) & m32
        q0 = ((s >> 4) ^ (s >> 13)) & m32 ^ t7_11
        q1 = ((s >> 1) & m32) ^ t7_11
        bp = (w_lo & m32) ^ ((q0 & 0x55555555) | (q1 & 0xAAAAAAAA))
        return p, bp
    if L == 12:
        s2 = (s >> 2) & m32
        s3 = (s >> 3) & m32
        s5 = (s >> 5) & m32
        s7 = (s >> 7) & m32
        s8 = (s >> 8) & m32
        s10 = (s >> 10) & m32
        s2_10 = s2 ^ s10
        p = s2_10 ^ s3 ^ s7
        bp = (w_lo & m32) ^ s2_10 ^ s5 ^ s8
        return p, bp
    raise ValueError(L)


# ---------------------------------------------------------------------------
# 1. Zero-MLX Eager Import & Pure-NumPy Isolation
# ---------------------------------------------------------------------------


def test_zero_mlx_eager_import_and_pure_numpy_path() -> None:
    """Importing `fast_shared.xor_trellis_metal` and running NumPy helpers must not load `mlx`."""
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.xor_trellis_metal as m\n"
        "assert 'mlx' not in sys.modules, f'unexpected mlx import: {list(k for k in sys.modules if \"mlx\" in k)}'\n"
        "meta_info = m.xort_g128_metadata(K=192, N=7, E=2, L=14)\n"
        "assert meta_info['format_version'] == 1 and meta_info['bpw'] == 2.25\n"
        "rng = np.random.default_rng(7)\n"
        "codes = rng.integers(0, 4, size=(2, 1, 128), dtype=np.uint8)\n"
        "bnd = rng.integers(0, 1 << 10, size=(2, 1), dtype=np.uint32)\n"
        "sc = np.full((2, 1), 0.25, dtype=np.float16)\n"
        "pk, mt = m.pack_xort_g128_np(codes, bnd, sc, L=12)\n"
        "w = m.dequantize_xor_trellis_np(pk, mt, K=128, L=12)\n"
        "assert w.shape == (2, 128) and w.dtype == np.float32\n"
        "rec, c, b = m.viterbi_encode_xor_trellis_np(w[:1], L=12)\n"
        "assert rec.shape == (1, 128)\n"
        "assert 'mlx' not in sys.modules, 'NumPy helpers unexpectedly imported mlx'\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. ABI Metadata, Exact Masks, Palette Properties & Word-Parallel Bit-Exactness
# ---------------------------------------------------------------------------


def test_abi_constants_masks_and_metadata() -> None:
    assert XORT_G128_FORMAT_VERSION == 1
    assert XORT_G128_FORMAT_ID == "xort_g128_v1"
    assert XORT_GROUP_SIZE == 128
    assert XORT_G128_BYTES_PER_GROUP == 36
    assert XORT_G128_BPW == 2.25
    assert DEFAULT_XORT_L == 14
    assert MASKS_BY_L[16] == (0x1089, 0x2112, 0x0A24, 0x2441)
    assert MASKS_BY_L[14] == (0x0089, 0x0112, 0x0A24, 0x0441)
    assert MASKS_BY_L[12] == (0x0123, 0x0246, 0x0149, 0x0292)

    assert abs(float(np.mean(PAL16_FP4))) < 1e-7
    assert abs(float(np.sqrt(np.mean(PAL16_FP4_NORM ** 2))) - 1.0) < 1e-6

    for L in XORT_VALID_DEPTHS:
        ds = build_decoded_states_np(L)
        assert ds.shape == (1 << L,)
        assert ds.dtype == np.float32
        assert abs(float(np.mean(ds))) < 1e-6
        assert abs(float(np.std(ds)) - PAL16_FP4_RMS) < 1e-5

    m_al = xort_g128_metadata(K=4096, N=11008, E=1, L=14, n_alpha=2)
    assert m_al["k_aligned"] is True
    assert m_al["n_g128"] == 32
    assert m_al["packed_shape"] == [1, 11008, 256]
    assert m_al["meta_shape"] == [1, 11008, 32]
    assert m_al["hadamard_transform"] == "none"

    m_un = xort_g128_metadata(K=192, N=133, E=3, L=12, n_alpha=1, h_diag_weighted=False)
    assert m_un["k_aligned"] is False
    assert m_un["n_g128"] == 2
    assert m_un["k_padded"] == 256
    assert m_un["packed_shape"] == [3, 133, 16]
    assert m_un["meta_shape"] == [3, 133, 2]
    assert m_un["h_diag_weighted"] is False


@pytest.mark.parametrize("L", [12, 14, 16])
def test_word_parallel_u64_and_pal256_h2_bit_exact_with_scalar_oracle(L: int) -> None:
    """Verify Metal's `xort_u64_l{L}` + `uchar4 ie/io` + `PAL256_H2` matches scalar oracle 0.0."""
    rng = np.random.default_rng(1000 + L)
    packed, meta = _make_random_xort_g128((2, 3), 256, L, rng, scale_range=(0.01, 0.25))
    oracle = dequantize_xor_trellis_np(packed, meta, K=256, L=L)
    pal256 = _build_pal256_h2_np().astype(np.float32)
    bmask = (1 << (L - 2)) - 1

    got = np.empty_like(oracle)
    p4 = packed.reshape(2, 3, 2, 8)
    for e in range(2):
        for n in range(3):
            for g in range(2):
                m_word = int(meta[e, n, g])
                bnd = m_word & bmask
                sc = float(np.uint16(m_word >> 16).view(np.float16))
                words = [int(p4[e, n, g, i]) for i in range(8)]
                for wi in range(8):
                    w_lo = words[wi]
                    w_hi = words[wi + 1] if wi < 7 else bnd
                    p_u32, bp_u32 = _sim_u64_word16(w_lo, w_hi, L)
                    ie = (p_u32 & 0x0F0F0F0F) | ((bp_u32 & 0x0F0F0F0F) << 4)
                    io = ((p_u32 >> 4) & 0x0F0F0F0F) | (bp_u32 & 0xF0F0F0F0)
                    for ci in range(4):
                        ie_b = (ie >> (ci * 8)) & 0xFF
                        io_b = (io >> (ci * 8)) & 0xFF
                        base = g * 128 + wi * 16 + ci * 4
                        got[e, n, base + 0] = pal256[ie_b, 0] * sc
                        got[e, n, base + 1] = pal256[ie_b, 1] * sc
                        got[e, n, base + 2] = pal256[io_b, 0] * sc
                        got[e, n, base + 3] = pal256[io_b, 1] * sc

    assert float(np.max(np.abs(got - oracle))) == 0.0


@pytest.mark.parametrize("L", [12, 14, 16])
@pytest.mark.parametrize("prefix,K", [((5,), 128), ((3, 7), 192), ((1, 1), 1), ((2, 5), 131)])
def test_pack_unpack_and_wire_bpw_roundtrip(
    L: int, prefix: tuple[int, ...], K: int
) -> None:
    rng = np.random.default_rng(2000 + L + K)
    n_g128 = (K + 127) // 128
    codes = rng.integers(0, 4, size=(*prefix, n_g128, 128), dtype=np.uint8)
    # Include high bits above L-2 to verify masking on pack
    bnd_raw = rng.integers(0, 1 << 16, size=(*prefix, n_g128), dtype=np.uint32)
    scales = rng.uniform(-0.5, 0.5, size=(*prefix, n_g128)).astype(np.float16)

    packed, meta = pack_xort_g128_np(codes, bnd_raw, scales, L=L)
    assert packed.dtype == np.uint32 and meta.dtype == np.uint32
    assert packed.shape == (*prefix, n_g128 * 8)
    assert meta.shape == (*prefix, n_g128)
    total_groups = int(np.prod(prefix)) * n_g128
    assert packed.nbytes + meta.nbytes == total_groups * XORT_G128_BYTES_PER_GROUP
    if K % 128 == 0:
        bpw = 8.0 * (packed.nbytes + meta.nbytes) / float(int(np.prod(prefix)) * K)
        assert bpw == XORT_G128_BPW

    c_rt, b_rt, s_rt = unpack_xort_g128_np(packed, meta, K=K, L=L)
    bmask = np.uint32((1 << (L - 2)) - 1)
    assert np.array_equal(c_rt, codes)
    assert np.array_equal(b_rt, bnd_raw & bmask)
    assert np.array_equal(s_rt.view(np.uint16), scales.view(np.uint16))


# ---------------------------------------------------------------------------
# 3. Fail-Closed Validation Guards
# ---------------------------------------------------------------------------


def test_fail_closed_validation_guards() -> None:
    import mlx.core as mx

    pk_ok = np.zeros((2, 4, 16), dtype=np.uint32)
    mt_ok = np.zeros((2, 4, 2), dtype=np.uint32)
    assert validate_xort_g128_tensors(pk_ok, mt_ok, K=192, L=14) == (2, 4, 2, False)

    # Invalid L & K
    for bad_l in (8, 10, 13, 15, 18, True, "14"):
        with pytest.raises(ValueError):
            validate_xort_g128_tensors(pk_ok, mt_ok, K=192, L=bad_l)  # type: ignore[arg-type]
    for bad_k in (0, -1, -128, True):
        with pytest.raises(ValueError):
            validate_xort_g128_tensors(pk_ok, mt_ok, K=bad_k, L=14)  # type: ignore[arg-type]

    # Wrong shapes / dtypes
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(pk_ok.astype(np.int32), mt_ok, K=192, L=14)
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(pk_ok, mt_ok.astype(np.float32), K=192, L=14)
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(pk_ok, mt_ok[0], K=192, L=14)
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(pk_ok[:, :, :8], mt_ok, K=192, L=14)
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(pk_ok, mt_ok[:, :, :1], K=192, L=14)
    with pytest.raises(ValueError):
        validate_xort_g128_tensors(np.zeros((16,), dtype=np.uint32), np.zeros((2,), dtype=np.uint32), K=192, L=14)

    # QMM / Gather-QMM guards
    x_ok = mx.zeros((1, 192), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        qmm_xor_trellis(x_ok, mx.array(pk_ok), mx.array(mt_ok), K=192, L=14)  # E=2 != 1
    with pytest.raises(ValueError):
        qmm_xor_trellis(x_ok, mx.array(pk_ok[0]), mx.array(mt_ok[0]), K=192, L=14, lut_mode="invalid")
    with pytest.raises(ValueError):
        qmm_xor_trellis(mx.zeros((1, 128), dtype=mx.bfloat16), mx.array(pk_ok[0]), mx.array(mt_ok[0]), K=192, L=14)
    with pytest.raises(ValueError):
        qmm_xor_trellis(x_ok, mx.array(pk_ok[0]), mx.array(mt_ok[0]), K=192, L=14, prefill_dequant_min_m=0)
    with pytest.raises(ValueError):
        dequantize_xor_trellis_metal(mx.array(pk_ok), mx.array(mt_ok), K=192, L=14, dtype=mx.int32)
    with pytest.raises(ValueError):
        gather_qmm_xor_trellis(
            x_ok,
            mx.array(pk_ok),
            mx.array(mt_ok),
            mx.array([0, 1], dtype=mx.uint32),
            lhs_indices=mx.array([0], dtype=mx.uint32),
            K=192,
            L=14,
        )

    # Negative / NaN h_diag & non-finite weights rejected
    w_small = np.ones((2, 128), dtype=np.float32)
    with pytest.raises(ValueError):
        quantize_xor_trellis_weights(w_small, h_diag=np.full((128,), -1.0), L=12)
    with pytest.raises(ValueError):
        quantize_xor_trellis_weights(w_small, h_diag=np.full((128,), np.nan), L=12)
    with pytest.raises(ValueError):
        quantize_xor_trellis_weights(np.full((2, 128), np.inf, dtype=np.float32), L=12)


# ---------------------------------------------------------------------------
# 4. CPU Fallback Parity: `dequantize_xor_trellis_metal`, `qmm`, `gather_qmm`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [12, 14, 16])
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_dequantize_and_qmm_cpu_parity_aligned_and_nonaligned(L: int, dtype_name: str) -> None:
    import mlx.core as mx

    dt = getattr(mx, dtype_name)
    rng = np.random.default_rng(3000 + L)

    for N, K in ((133, 192), (7, 131), (16, 256)):
        pk_np, mt_np = _make_random_xort_g128((N,), K, L, rng)
        w_ref = dequantize_xor_trellis_np(pk_np, mt_np, K=K, L=L)
        pk_mx, mt_mx = mx.array(pk_np), mx.array(mt_np)

        w_deq = dequantize_xor_trellis_metal(pk_mx, mt_mx, K=K, L=L, dtype=dt)
        mx.eval(w_deq)  # guard: allow-eval
        assert w_deq.shape == (N, K) and w_deq.dtype == dt
        w_ref_cast = mx.array(w_ref, dtype=dt)
        mx.eval(w_ref_cast)  # guard: allow-eval
        assert np.array_equal(
            np.asarray(w_deq.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(w_ref_cast.astype(mx.float32)),  # guard: allow-fp32
        )

        # Test both M=1/4 QMV range and M=16/32 prefill range
        for M in (1, 4, 16, 32):
            x_np = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
            x_mx = mx.array(x_np, dtype=dt)
            x_f32 = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            y_mx = qmm_xor_trellis(x_mx, pk_mx, mt_mx, K=K, L=L, lut_mode="auto")
            mx.eval(y_mx)  # guard: allow-eval
            assert y_mx.shape == (M, N) and y_mx.dtype == dt

            y_ref = (x_f32 @ w_ref.T).astype(np.float32)
            y_ref_c = np.asarray(mx.array(y_ref, dtype=dt).astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            y_got = np.asarray(y_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            tol = 1e-6 if dt == mx.float32 else 1e-4
            rel = float(np.linalg.norm(y_got - y_ref_c) / (float(np.linalg.norm(y_ref_c)) + 1e-12))
            assert rel <= tol

            # Also verify decoupled prefill explicit dequant_dtype path on CPU for M=16
            if M == 16:
                y_dec = qmm_xor_trellis(
                    x_mx, pk_mx, mt_mx, K=K, L=L, prefill_dequant_min_m=16, dequant_dtype=dt
                )
                mx.eval(y_dec)  # guard: allow-eval
                assert y_dec.shape == (M, N) and y_dec.dtype == dt
                w_dt_f32 = np.asarray(w_ref_cast.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
                y_dec_ref = np.asarray(
                    mx.array((x_f32 @ w_dt_f32.T).astype(np.float32), dtype=dt).astype(mx.float32),  # guard: allow-fp32
                    dtype=np.float32,
                )
                y_dec_got = np.asarray(y_dec.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
                rel_d = float(
                    np.linalg.norm(y_dec_got - y_dec_ref) / (float(np.linalg.norm(y_dec_ref)) + 1e-12)
                )
                assert rel_d <= (1e-5 if dt == mx.float32 else 1e-3)

        # Empty batch check
        y_empty = qmm_xor_trellis(mx.zeros((0, K), dtype=dt), pk_mx, mt_mx, K=K, L=L)
        assert y_empty.shape == (0, N) and y_empty.dtype == dt


@pytest.mark.parametrize("L", [12, 14])
def test_gather_qmm_xor_trellis_cpu_moe_and_empty(L: int) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(4000 + L)
    E, N, K = 3, 133, 192
    pk_np, mt_np = _make_random_xort_g128((E, N), K, L, rng)
    w_ref = dequantize_xor_trellis_np(pk_np, mt_np, K=K, L=L)
    pk_mx, mt_mx = mx.array(pk_np), mx.array(mt_np)

    for M, top_k in ((1, 2), (4, 2), (16, 2)):
        x_mx = mx.array((rng.standard_normal((M, K)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        x_f32 = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        rhs_np = np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(M)], axis=0).astype(
            np.uint32
        )
        rhs_mx = mx.array(rhs_np)

        y = gather_qmm_xor_trellis(x_mx, pk_mx, mt_mx, rhs_mx, K=K, L=L, lut_mode="dev_h2")
        mx.eval(y)  # guard: allow-eval
        assert y.shape == (M, top_k, N) and y.dtype == mx.bfloat16

        ref = np.stack(
            [[x_f32[m] @ w_ref[int(rhs_np[m, k])].T for k in range(top_k)] for m in range(M)],
            axis=0,
        ).astype(np.float32)
        ref_c = np.asarray(mx.array(ref, dtype=mx.bfloat16).astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        got = np.asarray(y.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        rel = float(np.linalg.norm(got - ref_c) / (float(np.linalg.norm(ref_c)) + 1e-12))
        assert rel <= 1e-4

        # Explicit decoupled dequant path check on M=16
        if M == 16:
            y_dec = gather_qmm_xor_trellis(
                x_mx, pk_mx, mt_mx, rhs_mx, K=K, L=L, prefill_dequant_min_m=16, dequant_dtype=mx.bfloat16
            )
            mx.eval(y_dec)  # guard: allow-eval
            assert y_dec.shape == (M, top_k, N) and y_dec.dtype == mx.bfloat16

    # Empty rhs & empty weights
    y_empty = gather_qmm_xor_trellis(
        mx.zeros((1, K), dtype=mx.float16), pk_mx, mt_mx, mx.zeros((0,), dtype=mx.uint32), K=K, L=L
    )
    assert y_empty.shape == (0, N) and y_empty.dtype == mx.float16
    w_empty = dequantize_xor_trellis_metal(
        mx.zeros((0, N, 16), dtype=mx.uint32), mx.zeros((0, N, 2), dtype=mx.uint32), K=K, L=L
    )
    assert w_empty.shape == (0, N, K) and w_empty.dtype == mx.bfloat16


# ---------------------------------------------------------------------------
# 5. Viterbi Backtrace Bit-Exactness & Extreme H_ii Normalization Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [12, 14])
def test_viterbi_backtrace_exactness_and_h_diag_extremes(L: int) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(5000 + L)
    w_blocks = (rng.standard_normal((5, 128)) * 1.5).astype(np.float32)
    # Inject a double-outlier block (large weight + 1e6 h_diag spike)
    w_blocks[3, 42] = 75.0
    w_blocks[4] = 0.0

    om_blocks = np.ones((5, 128), dtype=np.float64)
    om_blocks[0] = 0.0  # all-zero h_diag -> fallback to uniform
    om_blocks[1] = 1e-12  # tiny uniform h_diag
    om_blocks[2] = 1e6  # huge uniform h_diag
    om_blocks[3, 42] = 1e6  # extreme 1e6 dynamic-range spike + giant weight!
    om_blocks[3, 17] = 1e-3

    # Verify normalized per-block path spread stays strictly <= 32768 < 60000 FP16 cap!
    d_min, d_max = float(np.min(PAL16_FP4)), float(np.max(PAL16_FP4))
    span = d_max - d_min
    mid = 0.5 * (d_min + d_max)
    for b in range(5):
        om_n = _normalize_omega_block_np(
            w_blocks[b], om_blocks[b], d_min=d_min, d_max=d_max, normalize_omega=True
        )
        assert np.all(np.isfinite(om_n)) and np.all(om_n >= 0.0)
        tot_spread = float(
            np.sum(om_n * span * (2.0 * np.abs(w_blocks[b].astype(np.float64) - mid) + 0.5 * span))
        )
        assert tot_spread <= 32768.0 + 1e-3

    rec_mx, cod_mx, bnd_mx = viterbi_encode_xor_trellis_gpu(
        mx.array(w_blocks, dtype=mx.float32),  # guard: allow-fp32
        mx.array(om_blocks.astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
        L=L,
        normalize_omega=True,
    )
    mx.eval(rec_mx, cod_mx, bnd_mx)  # guard: allow-eval
    rec_np = np.asarray(rec_mx, dtype=np.float32)
    cod_np = np.asarray(cod_mx, dtype=np.uint8)
    bnd_np = np.asarray(bnd_mx, dtype=np.uint32)
    assert np.all(np.isfinite(rec_np))

    # Bit-exact backtrace check against scalar wire decoder (scale=1.0)
    pk, mt = pack_xort_g128_np(
        cod_np[:, None, :], bnd_np[:, None], np.ones((5, 1), dtype=np.float16), L=L
    )
    deq = dequantize_xor_trellis_np(pk, mt, K=128, L=L)
    assert float(np.max(np.abs(deq - rec_np))) == 0.0

    # Exact optimality invariance check on block 3 (1e6 spike) vs unnormalized FP64 Viterbi
    rec_exact, _, _ = viterbi_encode_xor_trellis_np(
        w_blocks[3:4], om_blocks[3:4], L=L, normalize_omega=False
    )
    cost_norm = float(np.sum(om_blocks[3] * (w_blocks[3].astype(np.float64) - rec_np[3].astype(np.float64)) ** 2))
    cost_exact = float(np.sum(om_blocks[3] * (w_blocks[3].astype(np.float64) - rec_exact[0].astype(np.float64)) ** 2))
    rel_cost_diff = abs(cost_norm - cost_exact) / max(cost_exact, 1e-12)
    assert rel_cost_diff < 1e-6

    # Empty blocks check
    r0, c0, b0 = viterbi_encode_xor_trellis_gpu(mx.zeros((0, 128), dtype=mx.float32), L=L)  # guard: allow-fp32
    assert r0.shape == (0, 128) and c0.shape == (0, 128) and b0.shape == (0,)


# ---------------------------------------------------------------------------
# 6. End-to-End `quantize_xor_trellis_weights` (1-alpha, 2-alpha, Mixed L, Non-Aligned)
# ---------------------------------------------------------------------------


def test_quantize_xor_trellis_weights_1a_2a_mixed_depth_and_outliers() -> None:
    import mlx.core as mx

    rng = np.random.default_rng(6000)
    w_np = (rng.standard_normal((4, 192)) * 0.15).astype(np.float32)
    h_diag = np.ones((192,), dtype=np.float32)
    h_diag[5] = 1e6
    h_diag[140] = 1e-12

    # 1-alpha vs 2-alpha at L=12 on non-aligned K=192
    pk1, mt1, st1 = quantize_xor_trellis_weights(
        w_np, h_diag=h_diag, L=12, n_alpha=1, return_stats=True
    )
    pk2, mt2, st2 = quantize_xor_trellis_weights(
        w_np, h_diag=h_diag, L=12, n_alpha=2, return_stats=True
    )
    mx.eval(pk1, mt1, pk2, mt2)  # guard: allow-eval
    assert isinstance(st1, XortQuantStats) and isinstance(st2, XortQuantStats)
    assert pk1.shape == (4, 16) and mt1.shape == (4, 2)
    assert pk2.shape == (4, 16) and mt2.shape == (4, 2)
    assert st1.effective_bpw == 2.25 and st2.effective_bpw == 2.25
    assert st1.n_alpha == 1 and st2.n_alpha == 2
    assert st2.weighted_sqnr_db >= st1.weighted_sqnr_db - 1e-4
    assert st2.weighted_sqnr_db > 15.0  # H_ii weighting protects outlier channel strongly

    # Mixed-depth L=14 produces exact same xort_g128 wire shape and decodes cleanly!
    pk14, mt14, st14 = quantize_xor_trellis_weights(
        w_np[:2], h_diag=h_diag, L=14, n_alpha=2, return_stats=True
    )
    mx.eval(pk14, mt14)  # guard: allow-eval
    assert pk14.shape == (2, 16) and mt14.shape == (2, 2)
    assert st14.L == 14 and st14.weighted_sqnr_db > 15.0

    # 3D MoE + all-zero h_diag + all-zero weight row -> zero NaN/Inf
    w_moe = (rng.standard_normal((2, 3, 131)) * 0.1).astype(np.float32)
    w_moe[1, 2, :] = 0.0
    h_moe = np.zeros((2, 131), dtype=np.float32)
    pk_m, mt_m, st_m = quantize_xor_trellis_weights(
        w_moe, h_diag=h_moe, L=12, n_alpha=1, return_stats=True
    )
    mx.eval(pk_m, mt_m)  # guard: allow-eval
    assert pk_m.shape == (2, 3, 16) and mt_m.shape == (2, 3, 2)
    w_dec = dequantize_xor_trellis_np(np.asarray(pk_m), np.asarray(mt_m), K=131, L=12)
    assert np.all(np.isfinite(w_dec))
    assert float(np.max(np.abs(w_dec[1, 2]))) == 0.0
    assert st_m.sqnr_db >= 9.0

    # Empty weight tensor check
    pk_e, mt_e, st_e = quantize_xor_trellis_weights(
        mx.zeros((0, 128), dtype=mx.bfloat16), L=12, return_stats=True
    )
    assert pk_e.shape == (0, 8) and mt_e.shape == (0, 1) and st_e.total_weights == 0
