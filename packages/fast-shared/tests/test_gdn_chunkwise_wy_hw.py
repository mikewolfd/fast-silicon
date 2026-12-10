"""Guarded live Metal GPU parity tests for zero-spill associative Chunkwise WY GDN prefill."""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_chunkwise_wy_prefill,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Metal GPU device",
)


def _snr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    r64 = ref.astype(np.float64)
    e64 = cand.astype(np.float64) - r64
    sig = float(np.sum(r64 * r64))
    noise = float(np.sum(e64 * e64))
    if noise == 0.0:
        return 200.0
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / noise)


def _make_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    dtype: mx.Dtype,
    seed: int,
    s0_scale: float = 0.2,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]:
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
    q *= dk**-0.5
    k = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
    v = rng.standard_normal((b_sz, t_len, hv, dv), dtype=np.float32) * 0.5
    g = np.exp(-np.exp(rng.uniform(-4.0, -0.5, size=(b_sz, t_len, hv)))).astype(np.float32)
    for pos in (0, 17, 31, 32):
        if pos < t_len:
            g[:, pos, 0] = 0.0
    if t_len > 10:
        g[:, 5, :] = 1e-10
        g[:, 6, :] = 1e-35
        g[:, 7, :] = 1.0
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((b_sz, t_len, hv))))).astype(np.float32)
    s0 = (rng.standard_normal((b_sz, hv, dv, dk), dtype=np.float32) * s0_scale) if s0_scale > 0.0 else None
    return (
        mx.contiguous(mx.array(q, dtype=mx.float32).astype(dtype)),  # guard: allow-fp32
        mx.contiguous(mx.array(k, dtype=mx.float32).astype(dtype)),  # guard: allow-fp32
        mx.contiguous(mx.array(v, dtype=mx.float32).astype(dtype)),  # guard: allow-fp32
        mx.contiguous(mx.array(g, dtype=mx.float32)),  # guard: allow-fp32
        mx.contiguous(mx.array(beta, dtype=mx.float32).astype(dtype)),  # guard: allow-fp32
        mx.contiguous(mx.array(s0, dtype=mx.float32)) if s0 is not None else None,  # guard: allow-fp32
    )


@pytest.mark.parametrize(
    "b_sz,t_len,hk,hv,dk,dv,dtype,with_state",
    [
        (2, 127, 4, 8, 128, 128, mx.float32, True),
        (2, 256, 4, 8, 128, 128, mx.float32, False),
        (1, 35, 2, 4, 32, 37, mx.float32, True),
        (1, 35, 2, 4, 32, 40, mx.float32, True),
        (1, 33, 2, 4, 64, 1, mx.bfloat16, True),
        (1, 67, 2, 4, 64, 64, mx.float32, True),
        (1, 95, 2, 4, 96, 96, mx.float32, True),
        (1, 1, 2, 4, 128, 128, mx.float32, True),
        (1, 31, 2, 4, 128, 128, mx.float32, True),
        (1, 33, 2, 4, 128, 128, mx.float32, True),
        (2, 127, 4, 8, 128, 128, mx.bfloat16, True),
        (2, 127, 4, 8, 128, 128, mx.float16, True),
        (1, 512, 4, 8, 128, 128, mx.bfloat16, True),
    ],
)
def test_gdn_chunkwise_wy_metal_parity_hw(
    b_sz: int,
    t_len: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    dtype: mx.Dtype,
    with_state: bool,
) -> None:
    q, k, v, g, beta, s0 = _make_inputs(
        b_sz, t_len, hk=hk, hv=hv, dk=dk, dv=dv, dtype=dtype, seed=dk + t_len + int(with_state),
        s0_scale=0.2 if with_state else 0.0,
    )
    y_ref, s_ref = gated_delta_update_fallback(q, k, v, g, beta, s0, state_mode="fp32")
    y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g, beta, s0, state_mode="fp32", use_kernel=True)
    mx.eval(y_ref, s_ref, y_wy, s_wy)

    assert y_wy.shape == y_ref.shape and y_wy.dtype == dtype
    assert isinstance(s_wy, mx.array) and s_wy.shape == s_ref.shape and s_wy.dtype == mx.float32  # guard: allow-fp32
    y_wy_np = np.asarray(y_wy.astype(mx.float32))  # guard: allow-fp32
    y_ref_np = np.asarray(y_ref.astype(mx.float32))  # guard: allow-fp32
    s_wy_np = np.asarray(s_wy)
    s_ref_np = np.asarray(s_ref)
    assert np.isfinite(y_wy_np).all() and np.isfinite(s_wy_np).all()

    y_err = float(np.max(np.abs(y_wy_np - y_ref_np)))
    s_err = float(np.max(np.abs(s_wy_np - s_ref_np)))
    if dtype == mx.float32:
        assert y_err <= 8e-6, f"FP32 y_err={y_err}"
        assert s_err <= 8e-6, f"FP32 s_err={s_err}"
        assert _snr_db(y_ref_np, y_wy_np) >= 121.0
        assert _snr_db(s_ref_np, s_wy_np) >= 121.0
    else:
        assert y_err <= 5e-4, f"{dtype} y_err={y_err}"
        assert s_err <= 1e-4, f"{dtype} s_err={s_err}"


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_gdn_chunkwise_wy_metal_state_modes_hw(state_mode: str) -> None:
    q, k, v, g, beta, s0 = _make_inputs(1, 131, hk=2, hv=4, dk=128, dv=128, dtype=mx.bfloat16, seed=313)
    assert s0 is not None
    if state_mode == "int8_blk32":
        st_in: mx.array | tuple[mx.array, ...] = quantize_gdn_state_blk32(s0)
        st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)  # guard: allow-fp32
    elif state_mode == "int8_ef4":
        st_in = quantize_gdn_state_ef4(s0)
        st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)  # guard: allow-fp32
    elif state_mode == "bf16":
        st_in = s0.astype(mx.bfloat16)
        st_ref_in = st_in.astype(mx.float32)  # guard: allow-fp32
    else:
        st_in = s0
        st_ref_in = s0

    y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g, beta, st_in, state_mode=state_mode, use_kernel=True)
    y_ref, s_ref = gated_delta_update_fallback(q, k, v, g, beta, st_ref_in, state_mode="fp32")
    mx.eval(y_wy, y_ref, s_ref)
    if isinstance(s_wy, tuple):
        s_wy_f32 = dequantize_gdn_state(s_wy, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(s_wy_f32)
        assert len(s_wy) == (3 if state_mode == "int8_ef4" else 2)
    else:
        s_wy_f32 = s_wy.astype(mx.float32)  # guard: allow-fp32
        mx.eval(s_wy_f32)

    y_err = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))  # guard: allow-fp32
    assert y_err <= 5e-4
    a = np.asarray(s_wy_f32).reshape(-1)
    b = np.asarray(s_ref).reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    assert cos >= 0.999


def test_gdn_chunkwise_wy_metal_seg_flags_zero_leak_hw() -> None:
    t_len, hk, hv, dk, dv = 160, 4, 8, 128, 128
    q, k, v, g, beta, s0 = _make_inputs(1, t_len, hk=hk, hv=hv, dk=dk, dv=dv, dtype=mx.float32, seed=777, s0_scale=100.0)
    assert s0 is not None
    q_np, k_np, v_np = np.asarray(q), np.asarray(k), np.asarray(v)
    g_np, b_np = np.asarray(g), np.asarray(beta)

    seg_flags = np.ones((1, t_len), dtype=np.uint8)
    for pos in (0, 19, 32, 47, 95, 111):
        seg_flags[0, pos] = 2
    for pad in (15, 16, 31, 63, 126, 127, 155, 156, 157, 158, 159):
        seg_flags[0, pad] = 0

    st = np.asarray(s0).copy()
    y_ref = np.zeros_like(v_np)
    for ti in range(t_len):
        fl = int(seg_flags[0, ti])
        if fl == 2:
            st[0].fill(0.0)
        if fl == 0:
            continue
        for hi in range(hv):
            hki = hi // (hv // hk)
            cur = st[0, hi] * float(g_np[0, ti, hi])
            dlt = (v_np[0, ti, hi] - cur @ k_np[0, ti, hki]) * float(b_np[0, ti, hi])
            cur = cur + np.outer(dlt, k_np[0, ti, hki])
            st[0, hi] = cur
            y_ref[0, ti, hi] = cur @ q_np[0, ti, hki]

    f3 = seg_flags[:, :, None]
    g_eff = mx.contiguous(mx.array(np.where(f3 == 2, 0.0, np.where(f3 == 0, 1.0, g_np)).astype(np.float32), dtype=mx.float32))  # guard: allow-fp32
    b_eff = mx.contiguous(mx.array(np.where(f3 == 0, 0.0, b_np).astype(np.float32), dtype=mx.float32))  # guard: allow-fp32

    y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g_eff, b_eff, s0, state_mode="fp32", use_kernel=True)
    v_pert = v_np.copy()
    v_pert[0, :19] += 100.0
    y_pert, _ = gdn_chunkwise_wy_prefill(
        q, k, mx.contiguous(mx.array(v_pert, dtype=mx.float32)), g_eff, b_eff, s0, state_mode="fp32", use_kernel=True  # guard: allow-fp32
    )
    mx.eval(y_wy, s_wy, y_pert)

    active = (seg_flags != 0)[:, :, None, None]
    y_wy_np, s_wy_np, y_p_np = np.asarray(y_wy), np.asarray(s_wy), np.asarray(y_pert)
    assert np.isfinite(y_wy_np).all() and np.isfinite(s_wy_np).all()
    assert float(np.max(np.abs(np.where(active, y_wy_np - y_ref, 0.0)))) <= 8e-6
    assert float(np.max(np.abs(s_wy_np - st))) <= 8e-6
    assert float(np.max(np.abs(np.where(active[:, 19:], y_p_np[:, 19:] - y_wy_np[:, 19:], 0.0)))) == 0.0


def test_gdn_chunkwise_wy_metal_nan_decay_propagation_hw() -> None:
    """Verify live Metal prep propagates g=NaN (bitwise IEEE NaN guard) without affecting prior chunks or sibling heads."""
    q, k, v, g, beta, s0 = _make_inputs(1, 64, hk=2, hv=4, dk=64, dv=37, dtype=mx.float32, seed=808)
    assert s0 is not None
    g_np = np.asarray(g).copy()
    g_np[0, 42, 0] = np.float32(float("nan"))
    g_nan = mx.contiguous(mx.array(g_np, dtype=mx.float32))  # guard: allow-fp32

    y_ref, s_ref = gated_delta_update_fallback(q, k, v, g_nan, beta, s0, state_mode="fp32")
    y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g_nan, beta, s0, state_mode="fp32", use_kernel=True)
    mx.eval(y_ref, s_ref, y_wy, s_wy)

    y_wy_np, y_ref_np = np.asarray(y_wy), np.asarray(y_ref)
    s_wy_np, s_ref_np = np.asarray(s_wy), np.asarray(s_ref)
    assert np.isfinite(y_wy_np[0, :32, 0]).all()
    assert float(np.max(np.abs(y_wy_np[0, :32, 0] - y_ref_np[0, :32, 0]))) <= 8e-6
    assert np.isnan(y_wy_np[0, 42:, 0]).all()
    assert np.isnan(s_wy_np[0, 0]).all()
    assert np.isfinite(y_wy_np[0, :, 1:]).all() and np.isfinite(s_wy_np[0, 1:]).all()
    assert float(np.max(np.abs(y_wy_np[0, :, 1:] - y_ref_np[0, :, 1:]))) <= 8e-6
    assert float(np.max(np.abs(s_wy_np[0, 1:] - s_ref_np[0, 1:]))) <= 8e-6
