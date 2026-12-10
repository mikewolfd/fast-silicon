"""Pure-CPU and guarded Metal GPU parity/VJP tests for fs-0z0j fused RMS-norm & MolDisagreementClampedAdapter."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_CPU_CLAMP_CHUNK_ROWS,
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    _build_rms_normalize_msl_sources,
    apply_residual_norm_clamp,
    apply_rms_normalize,
    compute_proud_basis_fp64,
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


def _cos_f64(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-30))


def _baseline_rms_norm_fp32(x: mx.array, *, eps: float = 1e-6) -> mx.array:
    x_f32 = x.astype(mx.float32)
    return x_f32 / mx.sqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + float(eps))


def _baseline_mol_forward_fp32(adapter: Any, u: mx.array, y_base: mx.array) -> tuple[mx.array, dict[str, mx.array]]:
    u_f32 = u.astype(mx.float32)
    yb_f32 = mx.stop_gradient(y_base.astype(mx.float32))
    u_hat = u_f32 / mx.sqrt(mx.mean(u_f32 * u_f32, axis=-1, keepdims=True) + 1e-6)
    y_hat = yb_f32 / mx.sqrt(mx.mean(yb_f32 * yb_f32, axis=-1, keepdims=True) + 1e-6)

    logits_in = (mx.matmul(u_hat, adapter.w_in.T) + adapter.b_in) / adapter.tau
    logits_out = (mx.matmul(y_hat, adapter.w_out.T) + adapter.b_out) / adapter.tau
    log_p1 = logits_in - mx.logsumexp(logits_in, axis=-1, keepdims=True)
    log_p2 = logits_out - mx.logsumexp(logits_out, axis=-1, keepdims=True)
    p1 = mx.exp(log_p1)

    beta = mx.sigmoid(mx.sum(u_hat * adapter.w_beta, axis=-1, keepdims=True) + adapter.b_beta)
    log_q_unnorm = (1.0 - beta) * log_p1 + beta * log_p2
    log_q = log_q_unnorm - mx.logsumexp(log_q_unnorm, axis=-1, keepdims=True)
    q = mx.exp(log_q)

    d_kl = mx.sum(p1 * (log_p1 - log_p2), axis=-1, keepdims=True)
    w_d = mx.logaddexp(mx.array(0.0, dtype=mx.float32), adapter.w_d_raw)
    gamma = mx.sigmoid(w_d * d_kl + adapter.b_d)

    z = mx.matmul(u_f32, mx.stop_gradient(adapter.P_fixed))
    lead_shape = z.shape[:-1]
    z_grp = z.reshape(*lead_shape, adapter.num_groups, adapter.group_dim)
    z_routed = (z_grp * (q[..., :, None] * float(adapter.num_groups))).reshape(*lead_shape, adapter.rank)
    delta_raw = mx.matmul(z_routed, adapter.B.T)

    delta_clamped = apply_residual_norm_clamp(delta_raw, yb_f32, max_ratio=adapter.norm_clamp_ratio)
    delta_final = (1.0 - gamma) * delta_clamped
    return delta_final, {"reserve_gamma": gamma, "kl_disagreement": d_kl}


def test_zero_mlx_eager_import_rms_normalize() -> None:
    code = (
        "import sys; import fast_shared.subspace_adapter as sa; "
        "fwd, bwd = sa._build_rms_normalize_msl_sources(); "
        "assert 'simd_sum(sum_x2)' in fwd and 'simd_sum(sum_gx)' in bwd; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import: {proc.stderr}"


def test_rms_normalize_msl_invariants() -> None:
    """Audit fused register-FP32 RMS-norm forward & VJP MSL sources."""
    fwd, bwd = _build_rms_normalize_msl_sources()
    for src in (fwd, bwd):
        assert "simd_sum(sum_x2)" in src
        assert "static_cast<T_X>" in src
        assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in src
    assert "simd_sum(sum_gx)" in bwd
    assert "const device T_G* g_row" in bwd
    assert "float coeff = tg_gx[0];" in bwd


@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("d_dim", [1, 17, 64, 133])
def test_apply_rms_normalize_dtype_and_parity_cpu(x_dtype: mx.Dtype, d_dim: int) -> None:
    rng = np.random.default_rng(20261230 + d_dim)
    x_np = (rng.standard_normal((2, 5, d_dim)) * 2.5).astype(np.float32)
    x_mx = mx.array(x_np, dtype=x_dtype)

    got = apply_rms_normalize(x_mx, eps=1e-6)
    ref = _baseline_rms_norm_fp32(x_mx, eps=1e-6).astype(x_dtype)
    mx.eval(got, ref)

    assert got.dtype == x_dtype
    assert got.shape == x_mx.shape
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        rtol=1e-5,
        atol=1e-5,
    )


def test_apply_rms_normalize_cpu_chunked_autograd_and_edge_cases() -> None:
    rng = np.random.default_rng(9001)
    rows = DEFAULT_CPU_CLAMP_CHUNK_ROWS + 119
    d_dim = 37
    x_big = mx.array((rng.standard_normal((rows, d_dim)) * 2.0).astype(np.float32), dtype=mx.bfloat16)
    got_big = apply_rms_normalize(x_big, eps=1e-6)
    ref_big = _baseline_rms_norm_fp32(x_big, eps=1e-6).astype(mx.bfloat16)
    mx.eval(got_big, ref_big)
    assert got_big.dtype == mx.bfloat16
    assert np.array_equal(np.asarray(got_big.view(mx.uint16)), np.asarray(ref_big.view(mx.uint16)))

    # Empty & invalid eps guards
    empty = mx.zeros((0, 32), dtype=mx.bfloat16)
    out_empty = apply_rms_normalize(empty, eps=1e-6)
    assert out_empty.shape == (0, 32) and out_empty.dtype == mx.bfloat16
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="eps"):
            apply_rms_normalize(x_big[:2], eps=bad_eps)  # type: ignore[arg-type]

    # CPU autograd parity
    x_mx = mx.array(rng.standard_normal((2, 4, 29)).astype(np.float32), dtype=mx.float32)
    w_mx = mx.array(rng.standard_normal((2, 4, 29)).astype(np.float32), dtype=mx.float32)
    g_new = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6) * w_mx))(x_mx)
    g_ref = mx.grad(lambda x: mx.sum(_baseline_rms_norm_fp32(x, eps=1e-6) * w_mx))(x_mx)
    mx.eval(g_new, g_ref)
    np.testing.assert_allclose(np.asarray(g_new), np.asarray(g_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("act_dtype", [mx.float32, mx.bfloat16])
def test_mol_adapter_fused_rms_parity_and_grads_cpu(act_dtype: mx.Dtype) -> None:
    from fast_shared.subspace_adapter import MolDisagreementClampedAdapter

    rng = np.random.default_rng(4242)
    d = 48
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    c_clean = (u_true * np.linspace(30.0, 2.0, 8)) @ u_true.T + 0.05 * np.eye(d)
    proud = compute_proud_basis_fp64(c_clean, rng.standard_normal((d, d)), rank=16, gamma=0.01)

    ad = MolDisagreementClampedAdapter(proud["P"], d, num_groups=4, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO, seed=19)
    ad.B = mx.array((rng.standard_normal((d, 16)) * 2.0).astype(np.float32), dtype=mx.float32)
    ad.w_beta = mx.array((rng.standard_normal((d,)) * 0.2).astype(np.float32), dtype=mx.float32)

    u_mx = mx.array((rng.standard_normal((2, 5, d)) * 1.5).astype(np.float32), dtype=act_dtype)
    y_mx = mx.array((rng.standard_normal((2, 5, d)) * 1.2).astype(np.float32), dtype=act_dtype)

    out_new, aux_new = ad(u_mx, y_mx)
    out_ref, aux_ref = _baseline_mol_forward_fp32(ad, u_mx, y_mx)
    mx.eval(out_new, aux_new["reserve_gamma"], aux_new["kl_disagreement"], out_ref, aux_ref["reserve_gamma"], aux_ref["kl_disagreement"])

    assert out_new.dtype == act_dtype
    cos = _cos_f64(np.asarray(out_new.astype(mx.float32)), np.asarray(out_ref.astype(mx.float32)))
    assert cos >= (0.999999 if act_dtype == mx.float32 else 0.9995)

    val, grads = nn.value_and_grad(
        ad, lambda m: mx.mean((m(u_mx, y_mx)[0].astype(mx.float32) - 0.1 * y_mx.astype(mx.float32)) ** 2)
    )(ad)
    mx.eval(val, grads)
    for k, g in grads.items():
        assert bool(mx.all(mx.isfinite(g)).item()), f"Non-finite MoL grad {k} for {act_dtype}"


def test_apply_rms_normalize_gpu_vjp_parity_and_edge_cases() -> None:
    """GPU forward + exact analytical VJP parity across BF16/FP16/FP32, non-32 D, non-contiguous, zero, NaN."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20261231)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. All dtypes & non-multiple-of-32 D including D=1, 19, 31, 133, 259, 1027, 2560
        for x_dt in (mx.bfloat16, mx.float16, mx.float32):
            for d_dim in (1, 19, 31, 133, 259, 1027, 2560):
                x_np = (rng.standard_normal((2, 5, d_dim)) * 1.5).astype(np.float32)
                w_np = rng.standard_normal((2, 5, d_dim)).astype(np.float32)
                x_mx = mx.array(x_np, dtype=x_dt)
                w_f32 = mx.array(w_np, dtype=mx.float32)
                w_dt = mx.array(w_np, dtype=x_dt)

                got = apply_rms_normalize(x_mx, eps=1e-6)
                ref = _baseline_rms_norm_fp32(x_mx, eps=1e-6).astype(x_dt)
                g_new_f32 = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6).astype(mx.float32) * w_f32))(x_mx)
                g_ref_f32 = mx.grad(
                    lambda x: mx.sum(_baseline_rms_norm_fp32(x, eps=1e-6).astype(x_dt).astype(mx.float32) * w_f32)
                )(x_mx)
                g_new_dt = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6) * w_dt))(x_mx)
                g_ref_dt = mx.grad(lambda x: mx.sum(_baseline_rms_norm_fp32(x, eps=1e-6).astype(x_dt) * w_dt))(x_mx)
                mx.eval(got, ref, g_new_f32, g_ref_f32, g_new_dt, g_ref_dt)

                assert got.dtype == x_dt and got.shape == x_mx.shape
                assert g_new_f32.dtype == x_dt and g_new_dt.dtype == x_dt

                # Forward cosine >= 0.999999
                f_cos = _cos_f64(np.asarray(got.astype(mx.float32)), np.asarray(ref.astype(mx.float32)))
                assert f_cos >= 0.999999, f"GPU fwd cos={f_cos} for {x_dt} D={d_dim}"

                # VJP gradient cosine >= 0.999999 (exact FP64 analytical reference avoids MLX D=1 cancellation)
                x64 = np.asarray(x_mx.astype(mx.float32)).astype(np.float64)
                m2_64 = np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-6
                for tag, gn, gr, w_src in (
                    ("f32_cot", g_new_f32, g_ref_f32, w_f32.astype(x_dt)),
                    ("dt_cot", g_new_dt, g_ref_dt, w_dt),
                ):
                    ga = np.asarray(gn.astype(mx.float32))
                    if d_dim == 1:
                        w64 = np.asarray(w_src.astype(mx.float32)).astype(np.float64)
                        g64 = (w64 * 1e-6) / (m2_64 * np.sqrt(m2_64))
                        gb_mx = mx.array(g64.astype(np.float32), dtype=x_dt)
                        mx.eval(gb_mx)
                        gb = np.asarray(gb_mx.astype(mx.float32))
                    else:
                        gb = np.asarray(gr.astype(mx.float32))
                    g_cos = _cos_f64(ga, gb)
                    assert g_cos >= 0.999999, f"GPU VJP {tag} cos={g_cos} for {x_dt} D={d_dim}"

        # 2. Non-contiguous strided slice & transposed view (forward + VJP)
        x_full = mx.array((rng.standard_normal((4, 8, 73)) * 2.0).astype(np.float32), dtype=mx.bfloat16)
        x_nc = x_full[:, 1::2, :].transpose(1, 0, 2)
        w_nc = mx.array(rng.standard_normal(x_nc.shape).astype(np.float32), dtype=mx.float32)
        got_nc = apply_rms_normalize(x_nc, eps=1e-6)
        ref_nc = _baseline_rms_norm_fp32(x_nc, eps=1e-6).astype(mx.bfloat16)
        g_nc = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6).astype(mx.float32) * w_nc))(x_nc)
        g_nc_ref = mx.grad(
            lambda x: mx.sum(_baseline_rms_norm_fp32(x, eps=1e-6).astype(mx.bfloat16).astype(mx.float32) * w_nc)
        )(x_nc)
        mx.eval(got_nc, ref_nc, g_nc, g_nc_ref)
        assert np.array_equal(np.asarray(got_nc.view(mx.uint16)), np.asarray(ref_nc.view(mx.uint16)))
        assert _cos_f64(np.asarray(g_nc.astype(mx.float32)), np.asarray(g_nc_ref.astype(mx.float32))) >= 0.999999

        # 3. 1D input, broadcasted unit cotangent, zero-norm & NaN propagation edge cases
        x_1d = mx.array((rng.standard_normal((73,)) * 1.5).astype(np.float32), dtype=mx.bfloat16)
        y_1d = apply_rms_normalize(x_1d, eps=1e-6)
        y_1d_ref = _baseline_rms_norm_fp32(x_1d, eps=1e-6).astype(mx.bfloat16)
        g_1d = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6)))(x_1d)
        g_1d_ref = mx.grad(lambda x: mx.sum(_baseline_rms_norm_fp32(x, eps=1e-6).astype(mx.bfloat16)))(x_1d)
        mx.eval(y_1d, y_1d_ref, g_1d, g_1d_ref)
        assert y_1d.shape == (73,) and y_1d.dtype == mx.bfloat16
        assert np.array_equal(np.asarray(y_1d.view(mx.uint16)), np.asarray(y_1d_ref.view(mx.uint16)))
        assert _cos_f64(np.asarray(g_1d.astype(mx.float32)), np.asarray(g_1d_ref.astype(mx.float32))) >= 0.999999

        x_zero = mx.zeros((2, 37), dtype=mx.float32)
        w_zero = mx.ones((2, 37), dtype=mx.float32)
        y_zero = apply_rms_normalize(x_zero, eps=1e-6)
        g_zero = mx.grad(lambda x: mx.sum(apply_rms_normalize(x, eps=1e-6) * w_zero))(x_zero)
        mx.eval(y_zero, g_zero)
        assert bool(mx.all(mx.isfinite(y_zero)).item())
        assert bool(mx.all(mx.isfinite(g_zero)).item())
        np.testing.assert_allclose(np.asarray(g_zero), 1e3, rtol=1e-4, atol=1e-3)

        x_nan = mx.full((1, 37), float("nan"), dtype=mx.bfloat16)
        y_nan = apply_rms_normalize(x_nan, eps=1e-6)
        mx.eval(y_nan)
        assert bool(mx.all(mx.isnan(y_nan)).item())

        # 4. Full MolDisagreementClampedAdapter GPU forward + backward parity
        from fast_shared.subspace_adapter import MolDisagreementClampedAdapter

        d = 256
        u_true, _ = np.linalg.qr(rng.standard_normal((d, 12)))
        c_clean = (u_true * np.linspace(30.0, 2.0, 12)) @ u_true.T + 0.05 * np.eye(d)
        proud = compute_proud_basis_fp64(c_clean, rng.standard_normal((d, d)), rank=16, gamma=0.01)
        ad = MolDisagreementClampedAdapter(proud["P"], d, num_groups=4, norm_clamp_ratio=0.15, seed=23)
        ad.B = mx.array((rng.standard_normal((d, 16)) * 3.0).astype(np.float32), dtype=mx.float32)
        ad.w_beta = mx.array((rng.standard_normal((d,)) * 0.25).astype(np.float32), dtype=mx.float32)

        u_bf16 = mx.array((rng.standard_normal((4, 16, d)) * 1.3).astype(np.float32), dtype=mx.bfloat16)
        y_bf16 = mx.array((rng.standard_normal((4, 16, d)) * 1.1).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(ad.parameters(), u_bf16, y_bf16)

        val_new, g_new = nn.value_and_grad(
            ad, lambda m: mx.mean((m(u_bf16, y_bf16)[0].astype(mx.float32) - 0.1 * y_bf16.astype(mx.float32)) ** 2)
        )(ad)
        val_ref, g_ref = nn.value_and_grad(
            ad, lambda m: mx.mean((_baseline_mol_forward_fp32(m, u_bf16, y_bf16)[0] - 0.1 * y_bf16.astype(mx.float32)) ** 2)
        )(ad)
        mx.eval(val_new, val_ref, g_new, g_ref)
        assert abs(float(val_new.item()) - float(val_ref.item())) <= 5e-3
        for pname in g_new:
            assert bool(mx.all(mx.isfinite(g_new[pname])).item()), f"Non-finite GPU MoL grad {pname}"
            ga = np.asarray(g_new[pname]).ravel()
            gb = np.asarray(g_ref[pname]).ravel()
            if np.linalg.norm(gb) > 1e-6:
                g_cos = _cos_f64(ga, gb)
                assert g_cos >= 0.998, f"GPU MoL grad {pname} cos={g_cos}"
    finally:
        mx.set_default_device(prev)
