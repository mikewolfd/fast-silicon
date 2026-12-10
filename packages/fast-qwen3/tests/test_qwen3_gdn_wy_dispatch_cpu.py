"""Pure-CPU dispatch, guard, and parity tests for Chunkwise WY GDN in fast-qwen3/model.py."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.model as q3_model
import fast_shared.gdn_kernels as gk
from fast_qwen3.model import (
    _GDN_FORCE_NATIVE,
    _run_gdn_recurrence,
    chunkwise_wy_gdn,
    exact_gdn_order,
)
from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_chunkwise_wy_prefill,
    quantize_gdn_state_ef4,
)


def test_qwen3_run_gdn_recurrence_chunkwise_wy_dispatch_and_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fast-qwen3 _run_gdn_recurrence routes cleanly to WY, GdnDecodeShared, or mx.fast."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    wy_calls: list[tuple[int, int, str]] = []
    delta_calls: list[tuple[int, str, bool, object]] = []
    native_calls: list[int] = []

    def _dummy_out(q, v, state_mode: str):
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        y = mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype)
        if state_mode == "int8_ef4":
            return y, (
                mx.zeros((b_s, hv, dv, dk), dtype=mx.int8),
                mx.zeros((b_s, hv, dv, dk // 32), dtype=mx.bfloat16),
                mx.zeros((b_s, hv, dv, dk // 4), dtype=mx.uint16),
            )
        st_dt = mx.bfloat16 if state_mode == "bf16" else mx.float32
        return y, mx.zeros((b_s, hv, dv, dk), dtype=st_dt)

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        return _dummy_out(q, v, str(state_mode))

    def _spy_delta(q, k, v, g, beta, state=None, mask=None, **kw):
        delta_calls.append((int(q.shape[1]), str(kw.get("state_mode")), bool(kw.get("exact_order", False)), kw.get("chunkwise_wy")))
        return _dummy_out(q, v, str(kw.get("state_mode", "fp32")))

    def _spy_native(q, k, v, g, beta, prev_dense=None):
        native_calls.append(int(q.shape[1]))
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        return mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype), mx.zeros((b_s, hv, dv, dk), dtype=mx.float32)

    monkeypatch.setattr(q3_model, "gdn_chunkwise_wy_prefill", _spy_wy)
    monkeypatch.setattr(q3_model, "gdn_delta_update", _spy_delta)
    monkeypatch.setattr(mx.fast, "gated_delta_update", _spy_native)

    q = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    v = mx.zeros((2, 128, 4, 128), dtype=mx.bfloat16)
    g = mx.ones((2, 128, 4), dtype=mx.float32)  # guard: allow-fp32
    beta = mx.zeros((2, 128, 4), dtype=mx.bfloat16)

    # 1. Default auto stays fail-closed: fp32 -> mx.fast, int8_ef4 -> gdn_delta_update(chunkwise_wy="off")
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [] and native_calls == [128]
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="int8_ef4")
    assert wy_calls == [] and delta_calls == [(128, "int8_ef4", False, "off")]

    # 2. Explicit chunkwise_wy="on" and chunkwise_wy_gdn("on") unlock BOTH fp32 and int8_ef4
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    with chunkwise_wy_gdn("on"):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="int8_ef4")
    assert wy_calls == [(2, 128, "fp32"), (2, 128, "int8_ef4")]

    # 3. FAST_SILICON_GDN_WY=1 unlocks auto, while FAST_QWEN3_USE_GDN_METAL=0 blocks auto WY
    wy_calls.clear()
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "1")
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [(2, 128, "fp32")]

    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert len(wy_calls) == 1  # blocked by FAST_QWEN3_USE_GDN_METAL=0 in auto mode
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    # 4. Future calibration via gdn_chunkwise_wy_should_auto unlocks auto uniformly
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **kw: True)
    wy_calls.clear()
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [(2, 128, "fp32")]
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **kw: False)

    # 5. Hard safety guards: exact_order=True, _GDN_FORCE_NATIVE=True, and T < 128 NEVER route to WY
    wy_calls.clear()
    with exact_gdn_order(True):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    assert wy_calls == []

    tok = _GDN_FORCE_NATIVE.set(True)
    try:
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    finally:
        _GDN_FORCE_NATIVE.reset(tok)
    assert wy_calls == []

    _run_gdn_recurrence(q[:, :64], k[:, :64], v[:, :64], g[:, :64], beta[:, :64], None, state_mode="fp32", chunkwise_wy="on")
    assert wy_calls == []

    with pytest.raises(ValueError, match="chunkwise_wy"):
        with chunkwise_wy_gdn("bogus"):
            pass

    # 6. FastQwen3Model.set_gdn_chunkwise_wy propagates across linear layers and validates eagerly
    fake_lin_a = SimpleNamespace(gdn_chunkwise_wy="auto")
    fake_lin_b = SimpleNamespace(gdn_chunkwise_wy="auto")
    fake_model = SimpleNamespace(
        _gdn_chunkwise_wy="auto",
        layers=[
            SimpleNamespace(is_linear=True, linear_attn=fake_lin_a),
            SimpleNamespace(is_linear=False),
            SimpleNamespace(is_linear=True, linear_attn=fake_lin_b),
        ],
    )
    q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, "on")
    assert fake_model._gdn_chunkwise_wy == "on"
    assert fake_lin_a.gdn_chunkwise_wy == "on" and fake_lin_b.gdn_chunkwise_wy == "on"
    q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, "auto")
    assert fake_lin_a.gdn_chunkwise_wy == "auto" and fake_lin_b.gdn_chunkwise_wy == "auto"
    with pytest.raises(ValueError, match="chunkwise_wy"):
        q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, "bogus")


def test_qwen3_gdn_wy_padded_valid_token_scale_and_ef4_parity_cpu() -> None:
    """Pure-CPU parity for Qwen3-style padded batches (g=1, beta=0) across fp32 and int8_ef4."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(314)
        b_sz, t_len, hk, hv, dk, dv = 2, 72, 2, 4, 32, 32
        q = rng.standard_normal((b_sz, t_len, hk, dk)).astype(np.float32)
        q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
        q *= dk**-0.5
        k = rng.standard_normal((b_sz, t_len, hk, dk)).astype(np.float32)
        k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
        v = (rng.standard_normal((b_sz, t_len, hv, dv)) * 0.4).astype(np.float32)
        g = np.exp(-np.exp(rng.uniform(-4.0, -0.5, size=(b_sz, t_len, hv)))).astype(np.float32)
        beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((b_sz, t_len, hv))))).astype(np.float32)
        s0 = (rng.standard_normal((b_sz, hv, dv, dk)) * 0.15).astype(np.float32)

        # Simulate fast-qwen3 valid_token_scale right-padding on row 1 (len=45)
        vmask = np.ones((b_sz, t_len, 1), dtype=np.float32)
        vmask[1, 45:, 0] = 0.0
        g_eff = np.where(vmask > 0, g, 1.0).astype(np.float32)
        b_eff = np.where(vmask > 0, beta, 0.0).astype(np.float32)

        q_mx = mx.array(q).astype(mx.bfloat16)
        k_mx = mx.array(k).astype(mx.bfloat16)
        v_mx = mx.array(v).astype(mx.bfloat16)
        g_mx = mx.array(g_eff, dtype=mx.float32)  # guard: allow-fp32
        b_mx = mx.array(b_eff).astype(mx.bfloat16)
        s0_mx = mx.array(s0, dtype=mx.float32)  # guard: allow-fp32

        for st_mode in ("fp32", "int8_ef4"):
            st_in = quantize_gdn_state_ef4(s0_mx) if st_mode == "int8_ef4" else s0_mx
            st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32) if isinstance(st_in, tuple) else st_in  # guard: allow-fp32
            y_ref, s_ref = gated_delta_update_fallback(q_mx, k_mx, v_mx, g_mx, b_mx, st_ref_in, state_mode="fp32")
            y_wy, s_wy = gdn_chunkwise_wy_prefill(q_mx, k_mx, v_mx, g_mx, b_mx, st_in, state_mode=st_mode, use_kernel=False)
            mx.eval(y_ref, s_ref, y_wy)
            s_wy_f32 = dequantize_gdn_state(s_wy, dtype=mx.float32) if isinstance(s_wy, tuple) else s_wy  # guard: allow-fp32
            mx.eval(s_wy_f32)

            y_diff = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))  # guard: allow-fp32
            assert y_diff <= 5e-4
            if st_mode == "fp32":
                assert float(np.max(np.abs(np.asarray(s_wy_f32) - np.asarray(s_ref)))) <= 1e-4
            else:
                assert isinstance(s_wy, tuple) and len(s_wy) == 3
                a_v = np.asarray(s_wy_f32).reshape(-1)
                b_v = np.asarray(s_ref).reshape(-1)
                assert float(np.dot(a_v, b_v) / (np.linalg.norm(a_v) * np.linalg.norm(b_v) + 1e-12)) >= 0.9999
    finally:
        mx.set_default_device(prev)
