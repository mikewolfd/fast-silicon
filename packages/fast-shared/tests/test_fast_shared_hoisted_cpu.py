"""CPU parity and compatibility checks for shared decode and grammar helpers."""

from __future__ import annotations

import ctypes

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.exact_linear_kernels import multi_row_gemv_exact_bf16, multi_row_qmv_exact_bf16
from fast_shared.gdn_kernels import RMSNormGated, normalize_gdn_qk_l2, resolve_gdn_state_mode
from fast_shared.grammar import WhitespaceGuard, WhitespaceGuardedMatcher, get_whitespace_profile


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _assert_exact(actual: mx.array, expected: mx.array) -> None:
    assert actual.dtype == expected.dtype
    if actual.dtype == mx.bfloat16:
        actual, expected = actual.view(mx.uint16), expected.view(mx.uint16)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("dtype", (mx.float32, mx.bfloat16))
def test_normalize_gdn_qk_l2_matches_fp32(dtype: mx.Dtype) -> None:
    q = mx.array([[[3, 4, 0], [0, 0, 0], [0.0002, 0, -0.0001]]], dtype=dtype)
    k = mx.array([[[-12, 0, 5], [1, -2, 1], [0, 0, 0]]], dtype=dtype)
    actual = normalize_gdn_qk_l2(q, k)
    for out, value in zip(actual, (q, k), strict=True):
        x = value.astype(mx.float32)
        inv_norm = mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True) + 1e-6)
        _assert_exact(out, (x * inv_norm).astype(dtype))


@pytest.mark.parametrize("activation, gate", (("silu", nn.silu), ("sigmoid", mx.sigmoid)))
def test_rmsnorm_gated_matches_fp32(activation, gate) -> None:
    weight = mx.array([0.93751, 1.125, 0.875, 1.25])
    y = mx.array([[0.5, -0.25, 3.0, 0.75], [-1.5, 0.125, 0, -2]], dtype=mx.bfloat16)
    z = mx.array([[-2, 0, 0.5, 4], [0.5, 2, 1, -1]], dtype=mx.bfloat16)
    eps = 1e-5
    w_fp32 = weight.astype(mx.bfloat16).astype(mx.float32)
    normalized = mx.fast.rms_norm(y.astype(mx.float32), w_fp32, eps)
    expected = (normalized * gate(z.astype(mx.float32))).astype(y.dtype)
    _assert_exact(RMSNormGated(weight, eps=eps, activation=activation)(y, z), expected)
    if activation == "silu":
        _assert_exact(RMSNormGated(weight, eps=eps)(y, z), expected)


def test_resolve_gdn_state_mode_reads_only_selected_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAST_QWEN3_GDN_STATE_MODE", "bf16")
    monkeypatch.setenv("FAST_QWEN4_GDN_STATE_MODE", "int8_ef4")
    assert resolve_gdn_state_mode() == "bf16"
    opts = {"env_var": "FAST_QWEN4_GDN_STATE_MODE", "host_gb": 24.0}
    assert resolve_gdn_state_mode(**opts) == "int8_ef4"
    assert resolve_gdn_state_mode("fp32", **opts) == "fp32"
    monkeypatch.delenv("FAST_QWEN4_GDN_STATE_MODE")
    assert resolve_gdn_state_mode(**opts) == "fp32"


def test_apple10_gdn_use_kernel_false_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Apple10 GPU when `N = B * Hv > 32`, `use_kernel=False` forces Metal if capable or fails closed."""
    from types import SimpleNamespace

    import fast_shared.gdn_kernels as gk

    # 1. Helper decision table under mocked Apple10 GPU
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    # N > 32 on Apple10 GPU + use_kernel=False + Metal-capable -> forces fused Metal kernel
    assert (
        gk._resolve_gdn_use_metal_kernel(
            b_sz=2, hv=32, use_kernel=False, metal_capable=True, apple10_nax=True
        )
        is True
    )
    assert (
        gk._resolve_gdn_use_metal_kernel(
            b_sz=16, hv=4, use_kernel=False, metal_capable=True, apple10_nax=True
        )
        is True
    )
    # N > 32 on Apple10 GPU + not Metal-capable -> fails closed (no silent 6.16e-3 drift)
    with pytest.raises(RuntimeError, match="Apple10 GPU pure-MLX GDN fallback is blocked"):
        gk._resolve_gdn_use_metal_kernel(
            b_sz=2, hv=32, use_kernel=False, metal_capable=False, apple10_nax=True
        )
    with pytest.raises(RuntimeError, match="Apple10 GPU pure-MLX GDN fallback is blocked"):
        gk._resolve_gdn_use_metal_kernel(
            b_sz=16, hv=32, use_kernel=True, metal_capable=False, apple10_nax=True
        )
    # N <= 32 on Apple10 GPU + use_kernel=False -> still permits fallback
    assert (
        gk._resolve_gdn_use_metal_kernel(
            b_sz=1, hv=32, use_kernel=False, metal_capable=True, apple10_nax=True
        )
        is False
    )
    # Apple9 GPU (apple10_nax=False) + N > 32 + use_kernel=False -> permits fallback
    assert (
        gk._resolve_gdn_use_metal_kernel(
            b_sz=16, hv=32, use_kernel=False, metal_capable=True, apple10_nax=False
        )
        is False
    )

    # 2. End-to-end dispatcher checks on mocked Apple10 GPU (no real GPU launch needed)
    b_sz, t_len, hk, hv, dk_bad, dv = 2, 2, 16, 32, 48, 32
    q_bad = mx.zeros((b_sz, t_len, hk, dk_bad), dtype=mx.bfloat16)
    k_bad = mx.zeros((b_sz, t_len, hk, dk_bad), dtype=mx.bfloat16)
    v_bad = mx.zeros((b_sz, t_len, hv, dv), dtype=mx.bfloat16)
    g_bad = mx.ones((b_sz, t_len, hv), dtype=mx.float32)
    beta_bad = mx.zeros((b_sz, t_len, hv), dtype=mx.bfloat16)
    with pytest.raises(RuntimeError, match="Apple10 GPU pure-MLX GDN fallback is blocked"):
        gk.gdn_delta_update(
            q_bad, k_bad, v_bad, g_bad, beta_bad, None, state_mode="fp32", use_kernel=False, apple10_nax=True
        )
    with pytest.raises(RuntimeError, match="Apple10 GPU pure-MLX GDN fallback is blocked"):
        gk.gdn_delta_update_slot_indexed(
            q_bad,
            k_bad,
            v_bad,
            g_bad,
            beta_bad,
            mx.array([0, 1], dtype=mx.int32),
            state_pool=mx.zeros((2, hv, dv, dk_bad), dtype=mx.float32),
            state_mode="fp32",
            use_kernel=False,
            apple10_nax=True,
        )

    # 3. On Metal-capable dk=64, use_kernel=False with N > 32 on Apple10 forces the Metal kernel (never calls fallback)
    kern_hits: list[str] = []

    def _fake_kern(**kwargs):
        kern_hits.append("called")
        shapes = kwargs["output_shapes"]
        dtypes = kwargs["output_dtypes"]
        return [mx.zeros(sh, dtype=dt) for sh, dt in zip(shapes, dtypes)]

    def _forbid_fallback(*_a, **_kw):
        raise AssertionError("gated_delta_update_fallback must NOT run on Apple10 GPU for N > 32")

    monkeypatch.setitem(gk._GDN_DECODE_SHARED, (False, "dense"), _fake_kern)
    monkeypatch.setattr(gk, "gated_delta_update_fallback", _forbid_fallback)
    q_ok = mx.zeros((2, 2, 16, 64), dtype=mx.bfloat16)
    k_ok = mx.zeros((2, 2, 16, 64), dtype=mx.bfloat16)
    v_ok = mx.zeros((2, 2, 32, 32), dtype=mx.bfloat16)
    gk.gdn_delta_update(
        q_ok, k_ok, v_ok, g_bad, beta_bad, None, state_mode="fp32", use_kernel=False, apple10_nax=True
    )
    assert kern_hits == ["called"]

    # 4. On explicit CPU device, use_kernel=False with N > 32 works without raising
    monkeypatch.undo()
    y_cpu, s_cpu = gk.gdn_delta_update(
        q_ok, k_ok, v_ok, g_bad, beta_bad, None, state_mode="fp32", use_kernel=False, apple10_nax=True
    )
    mx.eval(y_cpu, s_cpu)
    assert y_cpu.shape == (2, 2, 32, 32)


class _Tokenizer:
    pieces = (b"}", b" ", b"  ", b'"', b"\\")
    vocab_size = len(pieces)

    def decode_bytes(self, ids):
        return b"".join(self.pieces[i] for i in ids)


class _Matcher:
    def __init__(self):
        self.tokens = []

    def validate_tokens(self, tokens):
        return len(tokens)

    def try_consume_tokens(self, tokens):
        self.tokens.extend(tokens)
        return len(tokens)

    def rollback(self, count):
        del self.tokens[-count:]

    def unsafe_compute_mask_ptr(self, ptr, nbytes):
        assert nbytes == ctypes.sizeof(ctypes.c_uint32)
        ctypes.c_uint32.from_address(ptr).value = 0xFFFFFFFF


def test_whitespace_matcher_masks_and_rolls_back_both_states() -> None:
    tokenizer = _Tokenizer()
    profile = get_whitespace_profile(tokenizer)
    assert get_whitespace_profile(tokenizer) is profile
    guard = WhitespaceGuard(limit=2, profile=profile)
    inner = _Matcher()
    matcher = WhitespaceGuardedMatcher(inner, guard)
    mask = ctypes.c_uint32()

    # At the limit, clear whitespace tokens and bits beyond the vocabulary in the caller's buffer.
    assert matcher.try_consume_tokens([1, 1, 1]) == 2
    assert guard.run == 2
    assert not matcher.validate_tokens([1])
    matcher.unsafe_compute_mask_ptr(ctypes.addressof(mask), ctypes.sizeof(mask))
    assert mask.value == 0b11001
    only_whitespace = np.array([0b00110], dtype=np.uint32)
    assert not guard.restrict_mask_u32(only_whitespace)
    assert only_whitespace[0] == 0b00110

    matcher.rollback(1)
    assert guard.run == 1 and inner.tokens == [1]
    matcher.unsafe_compute_mask_ptr(ctypes.addressof(mask), ctypes.sizeof(mask))
    assert mask.value == 0b11011

    assert matcher.try_consume_tokens([3, 4, 3, 2]) == 4
    assert guard.in_string and not guard.escaped
    assert matcher.validate_tokens([2])
    matcher.rollback(2)
    assert guard.in_string and guard.escaped and inner.tokens == [1, 3, 4]
    matcher.rollback(2)
    assert not guard.in_string and not guard.escaped and guard.run == 1
    assert inner.tokens == [1]


@pytest.fixture(scope="module")
def _linear_inputs():
    rng = np.random.default_rng(2017)
    return rng.normal(size=(16, 256)).astype(np.float32), rng.normal(size=(24, 256)).astype(np.float32)


@pytest.mark.parametrize("shape", ((1, 1), (2, 1), (1, 3), (2, 2), (1, 5), (1, 8), (1, 9), (1, 16)))
@pytest.mark.parametrize("bits", (2, 3, 4, 5, 6, 8))
def test_multi_row_qmv_matches_single_row_bf16(_linear_inputs, shape, bits: int) -> None:
    x_np, w_np = _linear_inputs
    bsz, seq_len = shape
    x = mx.array(x_np[: bsz * seq_len].reshape(bsz, seq_len, -1), dtype=mx.bfloat16)
    w = mx.array(w_np, dtype=mx.bfloat16)
    packed, scales, biases = mx.quantize(w, group_size=32, bits=bits)
    got = multi_row_qmv_exact_bf16(x, packed, scales, biases, group_size=32, bits=bits)
    expected = mx.stack([
        mx.quantized_matmul(x[b, t : t + 1], packed, scales, biases, group_size=32, bits=bits)
        for b in range(bsz) for t in range(seq_len)
    ]).reshape(bsz, seq_len, w.shape[0])
    assert got is not None
    _assert_exact(got, expected)


@pytest.mark.parametrize("shape", ((1, 1), (2, 1), (1, 3), (2, 2), (1, 5), (1, 8), (1, 9), (1, 16)))
def test_multi_row_gemv_matches_single_row_bf16(_linear_inputs, shape) -> None:
    x_np, w_np = _linear_inputs
    bsz, seq_len = shape
    x = mx.array(x_np[: bsz * seq_len].reshape(bsz, seq_len, -1), dtype=mx.bfloat16)
    w = mx.array(w_np, dtype=mx.bfloat16)
    got = multi_row_gemv_exact_bf16(x, w)
    expected = mx.stack([
        x[b, t : t + 1] @ w.T for b in range(bsz) for t in range(seq_len)
    ]).reshape(bsz, seq_len, w.shape[0])
    assert got is not None
    _assert_exact(got, expected)
