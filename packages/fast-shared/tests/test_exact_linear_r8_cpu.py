"""Exact 0.0-ULP parity tests for R=2..16 multi-row QMV (2/3/4/5/6/8-bit) and BF16 GEMV."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.exact_linear_kernels import (
    _MULTI_ROW_QMV_356_KERNELS,
    _MULTI_ROW_QMV_KERNELS,
    _qmv_356_tile,
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
    try_multi_row_gemv_exact_bf16,
    try_multi_row_qmv_exact_bf16,
)


@contextmanager
def _use_device(device: mx.Device) -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(device)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _assert_bit_exact_bf16(actual: mx.array | None, expected: mx.array, label: str) -> None:
    assert actual is not None, f"Unexpected None output for {label}"
    mx.eval(actual, expected)  # guard: allow-eval
    assert actual.shape == expected.shape, f"Shape mismatch {label}: {actual.shape} vs {expected.shape}"
    assert actual.dtype == mx.bfloat16 and expected.dtype == mx.bfloat16
    got_u16 = np.asarray(actual.view(mx.uint16))
    ref_u16 = np.asarray(expected.view(mx.uint16))
    diffs = int(np.count_nonzero(got_u16 != ref_u16))
    assert diffs == 0, f"0.0 ULP parity mismatch for {label}: {diffs}/{got_u16.size} uint16 diffs"


def _ref_qmv_bf16(
    x_3d: mx.array,
    wq: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
) -> mx.array:
    bsz, seq_len, in_d = (int(d) for d in x_3d.shape)
    rows = x_3d.reshape(bsz * seq_len, 1, in_d)
    parts = [
        mx.quantized_matmul(
            rows[i : i + 1],
            wq,
            scales,
            biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        for i in range(bsz * seq_len)
    ]
    return mx.concatenate(parts, axis=0).reshape(bsz, seq_len, int(wq.shape[0]))


def _ref_gemv_bf16(x_3d: mx.array, weight: mx.array) -> mx.array:
    bsz, seq_len, in_d = (int(d) for d in x_3d.shape)
    rows = x_3d.reshape(bsz * seq_len, 1, in_d)
    wt = weight.T
    parts = [rows[i : i + 1] @ wt for i in range(bsz * seq_len)]
    return mx.concatenate(parts, axis=0).reshape(bsz, seq_len, int(weight.shape[0]))


def test_qmv_356_tile_policy() -> None:
    """Verify streaming tile selection keeps live registers spill-free for R >= 4."""
    assert _qmv_356_tile(2, 3) == (4, 2)
    assert _qmv_356_tile(3, 6) == (4, 2)
    assert _qmv_356_tile(4, 3) == (2, 4)
    assert _qmv_356_tile(5, 5) == (2, 4)
    assert _qmv_356_tile(6, 5) == (2, 4)
    assert _qmv_356_tile(7, 5) == (1, 4)
    assert _qmv_356_tile(8, 5) == (1, 4)
    assert _qmv_356_tile(8, 3) == (2, 4)
    assert _qmv_356_tile(8, 6) == (2, 4)


@pytest.mark.parametrize("bits", (2, 3, 4, 5, 6, 8))
@pytest.mark.parametrize("shape", ((1, 2), (1, 4), (1, 5), (1, 8), (2, 4), (1, 9), (1, 16)))
def test_multi_row_qmv_cpu_exact_r2_to_r16(bits: int, shape: tuple[int, int]) -> None:
    """CPU fallback preserves 0.0 ULP parity across bits={2,3,4,5,6,8} and R=2..16."""
    with _use_device(mx.cpu):
        rng = np.random.default_rng(1000 + bits * 31 + shape[0] * 7 + shape[1])
        bsz, seq_len = shape
        in_d, out_d = 256, 24
        x = mx.array(rng.normal(size=(bsz, seq_len, in_d)).astype(np.float32), dtype=mx.bfloat16)
        w = mx.array((rng.normal(size=(out_d, in_d)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=bits, mode="affine")
        got = multi_row_qmv_exact_bf16(x, wq, sc, bi, group_size=64, bits=bits)
        ref = _ref_qmv_bf16(x, wq, sc, bi, group_size=64, bits=bits)
        _assert_bit_exact_bf16(got, ref, f"cpu qmv b{bits} shape={shape}")


@pytest.mark.parametrize("shape", ((1, 2), (1, 4), (1, 5), (1, 8), (1, 9), (4, 4), (1, 16)))
def test_multi_row_gemv_cpu_exact_r2_to_r16(shape: tuple[int, int]) -> None:
    """CPU fallback preserves 0.0 ULP parity for BF16 GEMV across R=2..16."""
    with _use_device(mx.cpu):
        rng = np.random.default_rng(2000 + shape[0] * 13 + shape[1])
        bsz, seq_len = shape
        in_d, out_d = 128, 25
        x = mx.array(rng.normal(size=(bsz, seq_len, in_d)).astype(np.float32), dtype=mx.bfloat16)
        w = mx.array((rng.normal(size=(out_d, in_d)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
        got = multi_row_gemv_exact_bf16(x, w)
        ref = _ref_gemv_bf16(x, w)
        _assert_bit_exact_bf16(got, ref, f"cpu gemv shape={shape}")


@pytest.mark.parametrize("bits", (2, 4, 8))
@pytest.mark.parametrize("group_size", (32, 64, 128))
def test_gpu_qmv_248_all_variants_exact_r2_to_r16(bits: int, group_size: int) -> None:
    """Metal QMV (quad/fast/plain + streaming R=4..8 + split R=9..16) matches 1-row MLX to 0.0 ULP."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required for Metal QMV kernels")

    shapes = (
        # quad / quad_stream
        (64, 16),
        (128, 32),
        # plain / plain_stream (non-blk_fast in_d and narrow odd out_d)
        (32, 1),
        (192, 17),
        (384, 19),
        # fast / fast_stream (including out_d < 8 matching MLX qmv_fast dispatch)
        (256, 3),
        (512, 1),
        (512, 7),
        (512, 65),
    )
    row_shapes = ((1, 2), (1, 4), (1, 5), (1, 8), (2, 4), (1, 9), (3, 3), (1, 16))

    with _use_device(mx.gpu):
        mx.random.seed(3000 + bits * 100 + group_size)
        for in_d, out_d in shapes:
            if in_d < group_size or in_d % group_size != 0:
                continue
            w = (mx.random.normal((out_d, in_d)) * 0.15).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
            x16 = (mx.random.normal((16, in_d)) * 0.6).astype(mx.bfloat16)
            ref16 = _ref_qmv_bf16(x16.reshape(1, 16, in_d), wq, sc, bi, group_size=group_size, bits=bits)[0]
            mx.eval(wq, sc, bi, x16, ref16)  # guard: allow-eval

            for bsz, seq_len in row_shapes:
                n_rows = bsz * seq_len
                xr = x16[:n_rows].reshape(bsz, seq_len, in_d)
                refr = ref16[:n_rows].reshape(bsz, seq_len, out_d)
                got = try_multi_row_qmv_exact_bf16(xr, wq, sc, bi, group_size=group_size, bits=bits)
                _assert_bit_exact_bf16(
                    got,
                    refr,
                    f"gpu qmv b{bits} gs{group_size} {in_d}->{out_d} shape={(bsz, seq_len)}",
                )

    assert all(key[0] <= 8 for key in _MULTI_ROW_QMV_KERNELS), "R > 8 must split into <= 8-row passes"


@pytest.mark.parametrize("bits", (2, 4, 8))
def test_gpu_qmv_fast_stream_double_buffer_and_subnormals_exact(bits: int) -> None:
    """Multi-K double-buffered fast_stream matches 1-row MLX to 0.0 ULP on subnormals, +-0.0, and partial TGs."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required for Metal QMV kernels")

    # in_d=1536 triggers 3 K-steps (512*3) for 2/4-bit (wrapping double-buffer buf 0->1->0)
    # and 6 K-steps for 8-bit; out_d=9 triggers an active+inactive partial threadgroup.
    in_d, out_d = 1536, 9
    with _use_device(mx.gpu):
        mx.random.seed(7000 + bits)
        w = (mx.random.normal((out_d, in_d)) * 0.25).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=bits, mode="affine")

        rng = np.random.default_rng(7000 + bits)
        raw = np.zeros((1, 8, in_d), dtype=np.uint16)
        raw[0, 0] = rng.integers(0, 128, size=in_d, dtype=np.uint16)  # positive subnormals & +0.0
        raw[0, 1] = rng.integers(0, 128, size=in_d, dtype=np.uint16) | 0x8000  # negative subnormals & -0.0
        raw[0, 2] = 0x0000  # +0.0
        raw[0, 3] = 0x8000  # -0.0
        raw[0, 4:] = rng.integers(0x3A00, 0x4300, size=(4, in_d), dtype=np.uint16)
        x8 = mx.array(raw).view(mx.bfloat16)
        ref8 = _ref_qmv_bf16(x8, wq, sc, bi, group_size=64, bits=bits)
        mx.eval(wq, sc, bi, x8, ref8)  # guard: allow-eval

        for r in (4, 5, 6, 7, 8):
            xr = mx.contiguous(x8[:, :r])
            got = try_multi_row_qmv_exact_bf16(xr, wq, sc, bi, group_size=64, bits=bits)
            _assert_bit_exact_bf16(got, ref8[:, :r], f"gpu fast_stream edge b{bits} R={r}")


@pytest.mark.parametrize("bits", (3, 5, 6))
@pytest.mark.parametrize("group_size", (32, 64, 128))
def test_gpu_qmv_356_exact_r2_to_r16(bits: int, group_size: int) -> None:
    """Metal 3/5/6-bit QMV (vpt=8 & vpt=16, streaming R=4..8, split R=9..16) matches 1-row MLX to 0.0 ULP."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required for Metal 3/5/6-bit QMV kernels")

    shapes = (
        (256, 3),
        (256, 17),
        (512, 1),
        (512, 7),
        (512, 65),
    )
    row_shapes = ((1, 2), (1, 4), (1, 5), (1, 7), (1, 8), (1, 9), (1, 16))

    with _use_device(mx.gpu):
        mx.random.seed(4000 + bits * 100 + group_size)
        for in_d, out_d in shapes:
            w = (mx.random.normal((out_d, in_d)) * 0.15).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
            x16 = (mx.random.normal((16, in_d)) * 0.6).astype(mx.bfloat16)
            ref16 = _ref_qmv_bf16(x16.reshape(1, 16, in_d), wq, sc, bi, group_size=group_size, bits=bits)[0]
            mx.eval(wq, sc, bi, x16, ref16)  # guard: allow-eval

            for bsz, seq_len in row_shapes:
                n_rows = bsz * seq_len
                xr = x16[:n_rows].reshape(bsz, seq_len, in_d)
                refr = ref16[:n_rows].reshape(bsz, seq_len, out_d)
                got = try_multi_row_qmv_exact_bf16(xr, wq, sc, bi, group_size=group_size, bits=bits)
                _assert_bit_exact_bf16(
                    got,
                    refr,
                    f"gpu qmv356 b{bits} gs{group_size} {in_d}->{out_d} shape={(bsz, seq_len)}",
                )

    assert all(key[0] <= 8 for key in _MULTI_ROW_QMV_356_KERNELS), "R > 8 must split into <= 8-row passes"


def test_gpu_gemv_bf16_exact_r2_to_r16() -> None:
    """Metal BF16 GEMV (TM=4 for R<=4, TM=2 for R=5..8, TM=1 for R=9..16) matches 1-row matmul to 0.0 ULP."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required for Metal BF16 GEMV kernels")

    row_shapes = ((1, 2), (1, 4), (1, 5), (1, 8), (2, 4), (1, 9), (4, 4), (1, 16))
    with _use_device(mx.gpu):
        mx.random.seed(5000)
        for in_d, out_d in ((128, 16), (128, 17), (256, 33), (512, 64)):
            w = (mx.random.normal((out_d, in_d)) * 0.15).astype(mx.bfloat16)
            x16 = (mx.random.normal((16, in_d)) * 0.6).astype(mx.bfloat16)
            ref16 = _ref_gemv_bf16(x16.reshape(1, 16, in_d), w)[0]
            mx.eval(w, x16, ref16)  # guard: allow-eval

            for bsz, seq_len in row_shapes:
                n_rows = bsz * seq_len
                xr = x16[:n_rows].reshape(bsz, seq_len, in_d)
                refr = ref16[:n_rows].reshape(bsz, seq_len, out_d)
                got = try_multi_row_gemv_exact_bf16(xr, w)
                _assert_bit_exact_bf16(got, refr, f"gpu gemv {in_d}->{out_d} shape={(bsz, seq_len)}")


def test_try_multi_row_rejects_unsupported_shapes_cleanly() -> None:
    """Unsupported row counts (>16 or <2) and dtypes return None without launching Metal kernels."""
    with _use_device(mx.cpu):
        w = mx.zeros((16, 128), dtype=mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4, mode="affine")
        x1 = mx.zeros((1, 1, 128), dtype=mx.bfloat16)
        x17 = mx.zeros((1, 17, 128), dtype=mx.bfloat16)
        x_f32 = mx.zeros((1, 4, 128), dtype=mx.float32)

        assert try_multi_row_qmv_exact_bf16(x1, wq, sc, bi, group_size=64, bits=4) is None
        assert try_multi_row_qmv_exact_bf16(x17, wq, sc, bi, group_size=64, bits=4) is None
        assert try_multi_row_qmv_exact_bf16(x_f32, wq, sc, bi, group_size=64, bits=4) is None
        assert try_multi_row_gemv_exact_bf16(x1, w) is None
        assert try_multi_row_gemv_exact_bf16(x17, w) is None
        assert try_multi_row_gemv_exact_bf16(x_f32, w) is None
