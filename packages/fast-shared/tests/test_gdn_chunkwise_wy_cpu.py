"""Pure-CPU parity, edge-case, and dispatch-guard tests for Chunkwise WY GDN prefill."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_kernels as gk
from fast_shared import (
    GDN_CHUNKWISE_WY_MIN_T,
    gdn_chunkwise_wy_prefill,
    resolve_gdn_chunkwise_wy,
)
from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)


def _make_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int = 2,
    hv: int = 4,
    dk: int = 32,
    dv: int = 32,
    seed: int = 11,
    include_zero_reset: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
    q *= dk**-0.5
    k = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
    v = rng.standard_normal((b_sz, t_len, hv, dv), dtype=np.float32) * 0.5
    g = np.exp(-np.exp(rng.uniform(-4.0, -0.5, size=(b_sz, t_len, hv)))).astype(np.float32)
    if include_zero_reset and t_len >= 20:
        g[:, 17, 0] = 0.0
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((b_sz, t_len, hv))))).astype(np.float32)
    s0 = rng.standard_normal((b_sz, hv, dv, dk), dtype=np.float32) * 0.1
    return (
        mx.array(q).astype(mx.bfloat16),
        mx.array(k).astype(mx.bfloat16),
        mx.array(v).astype(mx.bfloat16),
        mx.array(g, dtype=mx.float32),
        mx.array(beta).astype(mx.bfloat16),
        mx.array(s0, dtype=mx.float32),
    )


@pytest.mark.parametrize("t_len", [1, 32, 67, 128])
@pytest.mark.parametrize("with_state", [False, True])
def test_gdn_chunkwise_wy_parity_cpu(t_len: int, with_state: bool) -> None:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(2, t_len, seed=t_len * 7 + int(with_state))
        st_in = s0 if with_state else None
        y_ref, s_ref = gated_delta_update_fallback(q, k, v, g, beta, st_in, state_mode="fp32")
        y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g, beta, st_in, state_mode="fp32", use_kernel=False)
        mx.eval(y_ref, s_ref, y_wy, s_wy)

        assert y_wy.shape == y_ref.shape and y_wy.dtype == q.dtype
        assert s_wy.shape == s_ref.shape and s_wy.dtype == mx.float32
        y_diff = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
        s_diff = float(np.max(np.abs(np.asarray(s_wy) - np.asarray(s_ref))))
        assert np.isfinite(np.asarray(y_wy.astype(mx.float32))).all()
        assert np.isfinite(np.asarray(s_wy)).all()
        assert y_diff < 5e-4, f"y_diff={y_diff}"
        assert s_diff < 1e-4, f"s_diff={s_diff}"
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_gdn_chunkwise_wy_state_modes_and_slices_cpu(state_mode: str) -> None:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(1, 70, hk=2, hv=4, dk=32, dv=40, seed=99)
        if state_mode == "int8_blk32":
            st_in = quantize_gdn_state_blk32(s0)
            st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)
        elif state_mode == "int8_ef4":
            st_in = quantize_gdn_state_ef4(s0)
            st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)
        elif state_mode == "bf16":
            st_in = s0.astype(mx.bfloat16)
            st_ref_in = st_in.astype(mx.float32)
        else:
            st_in = s0
            st_ref_in = s0

        # Non-contiguous sliced inputs (step 2 -> length 35, non-multiple of 32).
        y_wy, s_wy = gdn_chunkwise_wy_prefill(
            q[:, ::2],
            k[:, ::2],
            v[:, ::2],
            g[:, ::2],
            beta[:, ::2],
            st_in,
            state_mode=state_mode,
            use_kernel=False,
        )
        y_ref, s_ref_f32 = gated_delta_update_fallback(
            q[:, ::2],
            k[:, ::2],
            v[:, ::2],
            g[:, ::2],
            beta[:, ::2],
            st_ref_in,
            state_mode="fp32",
        )
        mx.eval(y_wy, y_ref, s_ref_f32)
        if isinstance(s_wy, tuple):
            s_wy_f32 = dequantize_gdn_state(s_wy, dtype=mx.float32)
            mx.eval(s_wy_f32)
            assert len(s_wy) == (3 if state_mode == "int8_ef4" else 2)
        else:
            s_wy_f32 = s_wy.astype(mx.float32)
            mx.eval(s_wy_f32)

        y_diff = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
        assert y_diff < 5e-4
        # Compare cosine of final state (tolerates single terminal quantization for int8/bf16 modes).
        a = np.asarray(s_wy_f32).reshape(-1)
        b = np.asarray(s_ref_f32).reshape(-1)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        assert cos >= 0.999
    finally:
        mx.set_default_device(prev)


def test_resolve_gdn_chunkwise_wy_policy_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    # Default "auto" stays conservatively off until hardware receipt enables it.
    assert resolve_gdn_chunkwise_wy("auto", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=GDN_CHUNKWISE_WY_MIN_T, exact_order=False, has_mask=False, dk=128, dv=128) is True
    assert resolve_gdn_chunkwise_wy(True, t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True
    assert resolve_gdn_chunkwise_wy("off", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Env override activates "auto"
    monkeypatch.setenv("FAST_SILICON_GDN_CHUNKWISE_WY", "1")
    assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True
    # Explicit "off" overrides env
    assert resolve_gdn_chunkwise_wy("off", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Hard safety guards: never engage for exact_order, masked, short T, or unsupported Dk
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=True, has_mask=False, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=True, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=GDN_CHUNKWISE_WY_MIN_T - 1, exact_order=False, has_mask=False, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=False, dk=256, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=False, dk=48, dv=128) is False

    with pytest.raises(ValueError, match="chunkwise_wy"):
        resolve_gdn_chunkwise_wy("bogus", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128)


def test_gdn_delta_update_chunkwise_wy_dispatch_mocked_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gdn_delta_update & slot_indexed route to chunkwise WY only when safe."""
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    wy_calls: list[tuple[int, int, str]] = []

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        return mx.zeros_like(v), mx.zeros((int(q.shape[0]), int(v.shape[2]), int(v.shape[3]), int(q.shape[3])), dtype=mx.float32)

    def _fake_decode_kern(**kwargs):
        return [mx.zeros(sh, dtype=dt) for sh, dt in zip(kwargs["output_shapes"], kwargs["output_dtypes"])]

    monkeypatch.setattr(gk, "gdn_chunkwise_wy_prefill", _spy_wy)
    monkeypatch.setitem(gk._GDN_DECODE_SHARED, (False, "dense"), _fake_decode_kern)
    monkeypatch.setattr(gk, "_gdn_exact_decode_kernel", lambda _seg: _fake_decode_kern)
    monkeypatch.setattr(gk, "_get_gdn_slot_kernel", lambda **_kw: _fake_decode_kern)

    q = mx.zeros((1, 128, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 128, 2, 128), dtype=mx.bfloat16)
    v = mx.zeros((1, 128, 4, 128), dtype=mx.bfloat16)
    g = mx.ones((1, 128, 4), dtype=mx.float32)
    beta = mx.zeros((1, 128, 4), dtype=mx.bfloat16)

    # 1. Eligible unmasked T=128 with chunkwise_wy="on" routes to WY
    gdn_delta_update(q, k, v, g, beta, None, state_mode="fp32", exact_order=False, chunkwise_wy="on")
    assert wy_calls == [(1, 128, "fp32")]

    # 2. exact_order=True MUST NOT route to WY
    gdn_delta_update(q, k, v, g, beta, None, state_mode="fp32", exact_order=True, chunkwise_wy="on")
    assert len(wy_calls) == 1

    # 3. Slot-indexed eligible unmasked T=128 with chunkwise_wy="on" routes to WY
    pool = mx.zeros((2, 4, 128, 128), dtype=mx.float32)
    gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        mx.array([0], dtype=mx.int32),
        state_pool=pool,
        state_mode="fp32",
        exact_order=False,
        chunkwise_wy="on",
    )
    assert wy_calls == [(1, 128, "fp32"), (1, 128, "fp32")]

    # 4. Slot-indexed with valid_lengths (masked) MUST NOT route to WY
    gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        mx.array([0], dtype=mx.int32),
        state_pool=pool,
        state_mode="fp32",
        valid_lengths=[100],
        exact_order=False,
        chunkwise_wy="on",
    )
    assert len(wy_calls) == 2
