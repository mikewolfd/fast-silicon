"""Strictly CPU-only regression tests for fs-6mte: BF16 residual norm clamp & zero-materialization MSL."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_CPU_CLAMP_CHUNK_ROWS,
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    _build_residual_norm_clamp_msl_sources,
    apply_residual_norm_clamp,
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    return (not _cpu_only_requested()) and mx.metal.is_available()


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _baseline_clamp_fp32(
    delta: mx.array, y_base: mx.array, *, max_ratio: float = DEFAULT_RESIDUAL_CLAMP_RATIO, eps: float = 1e-6
) -> mx.array:
    d_f32 = delta.astype(mx.float32)
    yb = mx.stop_gradient(y_base.astype(mx.float32))
    base_rms = mx.sqrt(mx.mean(yb * yb, axis=-1, keepdims=True) + float(eps))
    delta_rms = mx.sqrt(mx.mean(d_f32 * d_f32, axis=-1, keepdims=True) + float(eps))
    cap = mx.array(float(max_ratio), dtype=mx.float32) * base_rms
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), cap / (delta_rms + float(eps)))
    return d_f32 * scale


def test_zero_mlx_eager_import_preserved() -> None:
    code = (
        "import sys; import fast_shared.subspace_adapter as sa; "
        "fwd, bwd = sa._build_residual_norm_clamp_msl_sources(); "
        "assert 'simd_sum' in fwd and 'simd_sum' in bwd; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import: {proc.stderr}"


def test_residual_norm_clamp_msl_invariants() -> None:
    """Audit fused forward & backward MSL sources for register-FP32 RMS and zero full-tensor casts."""
    fwd, bwd = _build_residual_norm_clamp_msl_sources()
    for src in (fwd, bwd):
        assert "simd_sum(sum_d2)" in src
        assert "simd_sum(sum_y2)" in src
        assert "static_cast<T_D>" in src
        assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in src
    assert "simd_sum(sum_gd)" in bwd
    assert "raw_scale >= 1.0f" in bwd


@pytest.mark.parametrize(
    "d_dtype,y_dtype",
    [
        (mx.bfloat16, mx.bfloat16),
        (mx.float16, mx.float16),
        (mx.float32, mx.bfloat16),
        (mx.float32, mx.float32),
    ],
)
@pytest.mark.parametrize("d_dim", [17, 64, 133])
def test_apply_residual_norm_clamp_dtype_and_parity_cpu(
    d_dtype: mx.Dtype, y_dtype: mx.Dtype, d_dim: int
) -> None:
    rng = np.random.default_rng(20261210 + d_dim)
    # Mix small unclamped tokens (row 0) and huge clamped tokens (row 1)
    d_np = rng.standard_normal((2, 4, d_dim)).astype(np.float32)
    d_np[0] *= 0.02
    d_np[1] *= 15.0
    y_np = (rng.standard_normal((2, 4, d_dim)) * 1.5).astype(np.float32)

    delta = mx.array(d_np, dtype=d_dtype)
    y_base = mx.array(y_np, dtype=y_dtype)
    got = apply_residual_norm_clamp(delta, y_base, max_ratio=0.15)
    ref = _baseline_clamp_fp32(delta, y_base, max_ratio=0.15).astype(d_dtype)
    mx.eval(got, ref)

    assert got.dtype == d_dtype
    assert got.shape == delta.shape
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        rtol=1e-5,
        atol=1e-5,
    )

    # Hard clamp bound check on row 1
    g1 = got[1].astype(mx.float32)
    y1 = y_base[1].astype(mx.float32)
    ratio = mx.sqrt(mx.mean(g1 * g1, axis=-1)) / mx.sqrt(mx.mean(y1 * y1, axis=-1) + 1e-6)
    mx.eval(ratio)
    assert float(mx.max(ratio).item()) <= 0.152


def test_apply_residual_norm_clamp_cpu_chunked_and_edge_cases() -> None:
    rng = np.random.default_rng(77)
    rows = DEFAULT_CPU_CLAMP_CHUNK_ROWS + 137
    d_dim = 32
    delta = mx.array((rng.standard_normal((rows, d_dim)) * 3.0).astype(np.float32), dtype=mx.bfloat16)
    y_base = mx.array((rng.standard_normal((rows, d_dim)) * 1.0).astype(np.float32), dtype=mx.bfloat16)

    got = apply_residual_norm_clamp(delta, y_base, max_ratio=0.15)
    ref = _baseline_clamp_fp32(delta, y_base, max_ratio=0.15).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert got.dtype == mx.bfloat16
    assert np.array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))

    # Empty tensor & invalid max_ratio / eps guards (0, negative, NaN, +-inf)
    empty = mx.zeros((0, 64), dtype=mx.bfloat16)
    out_empty = apply_residual_norm_clamp(empty, empty, max_ratio=0.15)
    assert out_empty.shape == (0, 64) and out_empty.dtype == mx.bfloat16
    for bad_mr in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_ratio"):
            apply_residual_norm_clamp(delta[:2], y_base[:2], max_ratio=bad_mr)
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="eps"):
            apply_residual_norm_clamp(delta[:2], y_base[:2], max_ratio=0.15, eps=bad_eps)


def test_apply_residual_norm_clamp_autograd_matches_baseline_cpu() -> None:
    rng = np.random.default_rng(314)
    d_np = rng.standard_normal((2, 3, 24)).astype(np.float32)
    d_np[0] *= 0.02  # unclamped
    d_np[1] *= 10.0  # clamped
    y_np = rng.standard_normal((2, 3, 24)).astype(np.float32)
    w_np = rng.standard_normal((2, 3, 24)).astype(np.float32)

    d_mx = mx.array(d_np, dtype=mx.float32)
    y_mx = mx.array(y_np, dtype=mx.float32)
    w_mx = mx.array(w_np, dtype=mx.float32)

    g_new_d, g_new_y = mx.grad(
        lambda d, y: mx.sum(apply_residual_norm_clamp(d, y, max_ratio=0.15) * w_mx),
        argnums=(0, 1),
    )(d_mx, y_mx)
    g_ref_d, g_ref_y = mx.grad(
        lambda d, y: mx.sum(_baseline_clamp_fp32(d, y, max_ratio=0.15) * w_mx),
        argnums=(0, 1),
    )(d_mx, y_mx)
    mx.eval(g_new_d, g_new_y, g_ref_d, g_ref_y)

    np.testing.assert_allclose(np.asarray(g_new_d), np.asarray(g_ref_d), rtol=1e-5, atol=1e-5)
    assert float(mx.max(mx.abs(g_new_y)).item()) == 0.0
    assert float(mx.max(mx.abs(g_ref_y)).item()) == 0.0


def test_apply_residual_norm_clamp_gpu_parity_and_vjp_edge_cases() -> None:
    """GPU forward + mx.grad parity across BF16/FP16/FP32, non-contiguous slices, zero-norm, boundary, non-32 D."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20261211)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. All dtype pairs & non-multiple-of-32 D (19, 133, 259)
        for d_dt, y_dt in (
            (mx.bfloat16, mx.bfloat16),
            (mx.float16, mx.float16),
            (mx.float32, mx.bfloat16),
            (mx.float32, mx.float32),
        ):
            for d_dim in (19, 133, 259):
                d_np = rng.standard_normal((2, 6, d_dim)).astype(np.float32)
                d_np[0] *= 0.02  # unclamped
                d_np[1] *= 15.0  # clamped
                y_np = (rng.standard_normal((2, 6, d_dim)) * 1.2).astype(np.float32)
                w_np = rng.standard_normal((2, 6, d_dim)).astype(np.float32)

                d_mx = mx.array(d_np, dtype=d_dt)
                y_mx = mx.array(y_np, dtype=y_dt)
                w_mx = mx.array(w_np, dtype=mx.float32)

                got = apply_residual_norm_clamp(d_mx, y_mx, max_ratio=0.15)
                ref = _baseline_clamp_fp32(d_mx, y_mx, max_ratio=0.15).astype(d_dt)
                g_new_d, g_new_y = mx.grad(
                    lambda d, y: mx.sum(apply_residual_norm_clamp(d, y, max_ratio=0.15).astype(mx.float32) * w_mx),
                    argnums=(0, 1),
                )(d_mx, y_mx)
                g_ref_d, g_ref_y = mx.grad(
                    lambda d, y: mx.sum(_baseline_clamp_fp32(d, y, max_ratio=0.15) * w_mx),
                    argnums=(0, 1),
                )(d_mx, y_mx)
                mx.eval(got, ref, g_new_d, g_new_y, g_ref_d, g_ref_y)

                assert got.dtype == d_dt and got.shape == d_mx.shape
                tol = 1e-4 if d_dt == mx.float32 else 2e-2
                assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= tol
                ga = np.asarray(g_new_d.astype(mx.float32)).ravel()
                gb = np.asarray(g_ref_d.astype(mx.float32)).ravel()
                g_cos = float(np.dot(ga, gb) / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-12))
                assert g_cos >= 0.9998, f"GPU VJP cos={g_cos} for {d_dt}/{y_dt} D={d_dim}"
                assert float(mx.max(mx.abs(g_new_y)).item()) == 0.0

        # 2. Non-contiguous strided slice & transposed view (forward + VJP)
        d_full = mx.array((rng.standard_normal((4, 8, 73)) * 5.0).astype(np.float32), dtype=mx.bfloat16)
        y_full = mx.array((rng.standard_normal((4, 8, 73)) * 1.0).astype(np.float32), dtype=mx.bfloat16)
        d_nc = d_full[:, 1::2, :].transpose(1, 0, 2)
        y_nc = y_full[:, 1::2, :].transpose(1, 0, 2)
        w_nc = mx.array(rng.standard_normal(d_nc.shape).astype(np.float32), dtype=mx.float32)

        got_nc = apply_residual_norm_clamp(d_nc, y_nc, max_ratio=0.15)
        ref_nc = _baseline_clamp_fp32(d_nc, y_nc, max_ratio=0.15).astype(mx.bfloat16)
        g_nc_d, g_nc_y = mx.grad(
            lambda d, y: mx.sum(apply_residual_norm_clamp(d, y, max_ratio=0.15).astype(mx.float32) * w_nc),
            argnums=(0, 1),
        )(d_nc, y_nc)
        g_nc_ref_d, _ = mx.grad(
            lambda d, y: mx.sum(_baseline_clamp_fp32(d, y, max_ratio=0.15) * w_nc),
            argnums=(0, 1),
        )(d_nc, y_nc)
        mx.eval(got_nc, ref_nc, g_nc_d, g_nc_y, g_nc_ref_d)
        assert np.array_equal(np.asarray(got_nc.view(mx.uint16)), np.asarray(ref_nc.view(mx.uint16)))
        ga = np.asarray(g_nc_d.astype(mx.float32)).ravel()
        gb = np.asarray(g_nc_ref_d.astype(mx.float32)).ravel()
        assert float(np.dot(ga, gb) / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-12)) >= 0.9998
        assert float(mx.max(mx.abs(g_nc_y)).item()) == 0.0

        # 3. Zero-norm inputs & exact raw_scale == 1.0 boundary (must stay finite in fwd & bwd)
        eps_val = 1e-6
        mr_val = 0.15
        d_zero = mx.zeros((2, 37), dtype=mx.float32)
        y_zero = mx.zeros((2, 37), dtype=mx.float32)
        y_one = mx.ones((2, 37), dtype=mx.float32)
        # Solve sqrt(c^2 + eps) + eps == mr * sqrt(1 + eps) => c = sqrt((mr*sqrt(1+eps) - eps)^2 - eps)
        target_rms = mr_val * math.sqrt(1.0 + eps_val) - eps_val
        c_boundary = math.sqrt(max(target_rms * target_rms - eps_val, 0.0))
        d_boundary = mx.full((2, 37), c_boundary, dtype=mx.float32)
        d_nonzero = mx.full((2, 37), 3.0, dtype=mx.float32)
        w_edge = mx.ones((2, 37), dtype=mx.float32)

        for d_case, y_case in (
            (d_zero, y_zero),
            (d_zero, y_one),
            (d_nonzero, y_zero),
            (d_boundary, y_one),
        ):
            y_out = apply_residual_norm_clamp(d_case, y_case, max_ratio=mr_val, eps=eps_val)
            gd, gy = mx.grad(
                lambda d, y: mx.sum(apply_residual_norm_clamp(d, y, max_ratio=mr_val, eps=eps_val) * w_edge),
                argnums=(0, 1),
            )(d_case, y_case)
            mx.eval(y_out, gd, gy)
            assert bool(mx.all(mx.isfinite(y_out)).item())
            assert bool(mx.all(mx.isfinite(gd)).item())
            assert float(mx.max(mx.abs(gy)).item()) == 0.0
    finally:
        mx.set_default_device(prev)
