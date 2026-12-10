"""Threadgroup-staged `GdnDecodeShared` Metal kernels (`FP32`/`BF16`/`INT8 block-32`/`INT8+EF4`) and pure-MLX fallback.

`int8_ef4` is the `auto` quantized default for `B >= 8` (`B >= 4` on `<= 28 GB` hosts): block-32 `INT8` codes and
`BF16` scales identical to `int8_blk32`, plus the quantization residual of each element stored as a signed 4-bit nibble
in units of `scale / 14` (4 nibbles per `uint16`, `0.5 B/elem`, no extra scale arrays). The residual is added back
(times `GDN_EF4_DECAY`) when the state is loaded, so the recurrence sees roughly 12-bit state. Layer 0 stays `fp32`
(`gdn_layer_state_mode`), avoiding the `-21 dB` `int8_blk32` precision cliff; plain `int8_blk32` remains opt-in only.
"""

from __future__ import annotations

from functools import lru_cache, partial
import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hw_check import host_phys_memory_gib
from .prefix_tree import dequantize_gdn_state_block32, quantize_gdn_state_block32

VALID_GDN_STATE_MODES: tuple[str, ...] = ("fp32", "bf16", "int8_blk32", "int8_ef4")
GDN_BLK32_STATE_MODES: tuple[str, ...] = ("int8_blk32", "int8_ef4")

_STATE_MODE_ALIASES: dict[str, str] = {
    "fp32": "fp32",
    "float32": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "int8_blk32": "int8_blk32",
    "int8": "int8_blk32",
    "i8": "int8_blk32",
    "int8_ef4": "int8_ef4",
    "i8_ef4": "int8_ef4",
}

GDN_EF4_DECAY = 0.95
# fp32 value of one residual nibble step times the decay; the Metal kernels embed this exact constant.
_EF4_STEP = float(np.float32(GDN_EF4_DECAY) / np.float32(14.0))


@partial(mx.compile, shapeless=True)
def _rmsnorm_gated_compiled(
    y: mx.array,
    z: mx.array,
    weight: mx.array,
    eps: float,
    activation: str = "silu",
    bf16_exact: bool = False,
) -> mx.array:
    if activation == "sigmoid" and bf16_exact:
        yf = mx.fast.rms_norm(y, weight.astype(y.dtype), eps).astype(mx.float32)
        return (yf * mx.sigmoid(z.astype(mx.float32))).astype(y.dtype)
    yf = mx.fast.rms_norm(y.astype(mx.float32), weight.astype(mx.float32), eps)
    zf = z.astype(mx.float32)
    zf = nn.silu(zf) if activation == "silu" else mx.sigmoid(zf)
    return (yf * zf).astype(y.dtype)


class RMSNormGated(nn.Module):
    """Apply unshifted RMSNorm and an FP32 gate, with optional BF16 norm rounding."""

    def __init__(self, weight: mx.array, eps: float = 1e-6, activation: str = "silu",
                 *, bf16_exact: bool = False) -> None:
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"Unsupported RMSNormGated activation {activation!r}. Use 'silu' or 'sigmoid'.")
        self.weight = weight.astype(mx.bfloat16)
        self.eps = float(eps)
        self.activation = activation
        self.bf16_exact = bf16_exact

    def __call__(self, y: mx.array, z: mx.array) -> mx.array:
        return _rmsnorm_gated_compiled(y, z, self.weight, self.eps, self.activation, self.bf16_exact)


@partial(mx.compile, shapeless=True)
def fused_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@partial(mx.compile, shapeless=True)
def fused_sigmoid_attn_gate(attn_out: mx.array, gate: mx.array) -> mx.array:
    return (attn_out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(attn_out.dtype)


@partial(mx.compile, shapeless=True)
def compute_gdn_gates(
    A_log: mx.array,
    a: mx.array,
    dt_bias: mx.array,
    b: mx.array,
    *,
    bf16_exact: bool = False,
) -> tuple[mx.array, mx.array]:
    if bf16_exact:
        decay = nn.softplus(a + dt_bias.astype(a.dtype)).astype(mx.float32)
        return mx.exp(-mx.exp(A_log.astype(mx.float32)) * decay), mx.sigmoid(b)
    g = mx.exp(
        -mx.exp(A_log.astype(mx.float32))
        * nn.softplus(a.astype(mx.float32) + dt_bias.astype(mx.float32))
    )
    beta = mx.sigmoid(b.astype(mx.float32)).astype(a.dtype)
    return g, beta


@partial(mx.compile, shapeless=True)
def normalize_gdn_qk(
    q: mx.array,
    k: mx.array,
    inv_scale: float,
    rms_eps: float,
    *,
    bf16_exact: bool = False,
) -> tuple[mx.array, mx.array]:
    """Use Qwen3 FP32 RMS normalization or Qwen4 BF16 L2 normalization."""
    if bf16_exact:
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        return q * inv_scale, k
    qf = mx.fast.rms_norm(q.astype(mx.float32), None, rms_eps) * (inv_scale * inv_scale)
    kf = mx.fast.rms_norm(k.astype(mx.float32), None, rms_eps) * inv_scale
    return qf.astype(q.dtype), kf.astype(k.dtype)


@partial(mx.compile, shapeless=True)
def normalize_gdn_qk_l2(
    q: mx.array,
    k: mx.array,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Normalize each vector by sqrt(sum(x**2) + eps) in FP32, with no head-dimension scaling."""
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + eps)
    kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + eps)
    return qf.astype(q.dtype), kf.astype(k.dtype)


@mx.compile
def apply_partial_rope_trig(
    x: mx.array,
    cos_a: mx.array,
    sin_a: mx.array,
    rot_dims: int,
) -> mx.array:
    """Apply non-traditional (`GPT-NeoX` half-split) RoPE to the leading `rot_dims` of `x`."""
    half = rot_dims // 2
    x_rot, x_pass = mx.split(x, [rot_dims], axis=-1)
    x0, x1 = mx.split(x_rot, [half], axis=-1)
    c = cos_a.astype(x.dtype)
    s = sin_a.astype(x.dtype)
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return mx.concatenate([y0, y1, x_pass], axis=-1)


def permute_q_proj_rows_to_q_gate(
    arr: mx.array,
    num_q_heads: int,
    head_dim: int,
) -> tuple[mx.array, mx.array]:
    """Split Qwen3.5 interleaved `[num_q_heads, 2, head_dim, ...]` rows into `(query_rows, gate_rows)` (`0` ULP)."""
    tail_shape = arr.shape[1:]
    reshaped = arr.reshape((num_q_heads, 2, head_dim, *tail_shape))
    q_rows = mx.contiguous(reshaped[:, 0].reshape((num_q_heads * head_dim, *tail_shape)))
    g_rows = mx.contiguous(reshaped[:, 1].reshape((num_q_heads * head_dim, *tail_shape)))
    return q_rows, g_rows


def split_linear_q_proj_to_q_gate(
    lin: nn.Module,
    num_q_heads: int,
    head_dim: int,
) -> tuple[nn.Module, nn.Module]:
    """Split a `Linear` or `QuantizedLinear` `q_proj` along axis 0 into `(q_query_lin, q_gate_lin)` with `0.0` ULP."""
    out_half = num_q_heads * head_dim
    if isinstance(lin, nn.QuantizedLinear):
        in_dims = (int(lin.weight.shape[1]) * 32) // int(lin.bits)
        wq, wg = permute_q_proj_rows_to_q_gate(lin.weight, num_q_heads, head_dim)
        sq, sg = permute_q_proj_rows_to_q_gate(lin.scales, num_q_heads, head_dim)
        has_b = getattr(lin, "biases", None) is not None
        lq = nn.QuantizedLinear(in_dims, out_half, bias=False, group_size=lin.group_size, bits=lin.bits)
        lg = nn.QuantizedLinear(in_dims, out_half, bias=False, group_size=lin.group_size, bits=lin.bits)
        lq.weight, lq.scales = wq, sq
        lg.weight, lg.scales = wg, sg
        if has_b:
            bq, bg = permute_q_proj_rows_to_q_gate(lin.biases, num_q_heads, head_dim)
            lq.biases, lg.biases = bq, bg
        if getattr(lin, "bias", None) is not None:
            bi_q, bi_g = permute_q_proj_rows_to_q_gate(lin.bias, num_q_heads, head_dim)
            lq.bias, lg.bias = bi_q, bi_g
        return lq, lg

    if isinstance(lin, nn.Linear):
        in_dims = int(lin.weight.shape[1])
        has_bias = "bias" in lin
        wq, wg = permute_q_proj_rows_to_q_gate(lin.weight, num_q_heads, head_dim)
        lq = nn.Linear(in_dims, out_half, bias=has_bias)
        lg = nn.Linear(in_dims, out_half, bias=has_bias)
        lq.weight, lg.weight = wq, wg
        if has_bias:
            bi_q, bi_g = permute_q_proj_rows_to_q_gate(lin.bias, num_q_heads, head_dim)
            lq.bias, lg.bias = bi_q, bi_g
        return lq, lg

    raise TypeError(f"Unsupported q_proj module type: {type(lin)}")


def quantize_gdn_state_int8(state: mx.array) -> tuple[mx.array, mx.array]:
    """Block-32 symmetric `INT8` compression (`3.76x` memory reduction) via `fast_shared.prefix_tree`."""
    if int(state.shape[-1]) % 32 != 0:
        raise ValueError(f"GDN Dk must be divisible by 32 for block-32 INT8 codec, got {state.shape[-1]}")
    return quantize_gdn_state_block32(state)


def dequantize_gdn_state_int8(
    codes: mx.array,
    scales: mx.array,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Restore `[B, Hv, Dv, Dk]` GDN recurrent state from block-32 `(int8 codes, bfloat16 scales)`."""
    return dequantize_gdn_state_block32(codes, scales, out_dtype=dtype)


def _host_phys_memory_gb() -> float:
    return host_phys_memory_gib(default=24.0)


def normalize_gdn_state_mode(mode: str) -> str:
    """Normalize a canonical GDN live-state storage mode (`'fp32'`, `'bf16'`, `'int8_blk32'`, or `'int8_ef4'`)."""
    key = str(mode).strip().lower()
    norm = _STATE_MODE_ALIASES.get(key)
    if norm is None:
        raise ValueError(
            f"Unsupported GDN state mode {mode!r}; expected one of {VALID_GDN_STATE_MODES} or 'auto'"
        )
    return norm


def resolve_gdn_state_mode(
    mode: str | None = "auto",
    *,
    batch_size: int = 1,
    head_k_dim: int = 128,
    host_gb: float | None = None,
    env_var: str = "FAST_QWEN3_GDN_STATE_MODE",
) -> str:
    """Use the explicit mode, then `env_var`, then choose based on batch size and host memory."""
    metal_ok = bool(mx.metal.is_available())
    dk = int(head_k_dim)
    blk32_ok = dk >= 32 and (dk % 32 == 0)

    raw = "" if mode is None else str(mode).strip().lower()
    if raw in ("", "auto"):
        env_raw = os.environ.get(env_var, "").strip()
        if env_raw and env_raw.lower() != "auto":
            chosen = normalize_gdn_state_mode(env_raw)
            if chosen in GDN_BLK32_STATE_MODES and not blk32_ok:
                return "bf16" if metal_ok else "fp32"
            return chosen
        eff_host_gb = _host_phys_memory_gb() if host_gb is None else float(host_gb)
        b = int(batch_size)
        if metal_ok and blk32_ok and (b >= 8 or (eff_host_gb <= 28.0 and b >= 4)):
            # Default quantized auto mode to `int8_ef4` (Layer-0 FP32 via `gdn_layer_state_mode`),
            # preventing the `-21 dB` `int8_blk32` precision cliff on B >= 8 batches (`fs-qwk2`).
            return "int8_ef4"
        # At B < 8 (< 4 on 24 GB), GDN state fits comfortably in SLC and native
        # `mx.fast.gated_delta_update` avoids Metal kernel dispatch overhead on PLD T<=5 steps.
        return "fp32"

    chosen = normalize_gdn_state_mode(raw)
    if chosen in GDN_BLK32_STATE_MODES and not blk32_ok:
        return "bf16" if metal_ok else "fp32"
    return chosen


def gdn_layer_state_mode(mode: str, layer_idx: int) -> str:
    """Per-layer storage mode: `int8_ef4` keeps model layer 0 in `fp32` (its drift feeds every later layer)."""
    return "fp32" if mode == "int8_ef4" and int(layer_idx) == 0 else mode


def _quantize_blk32(state: mx.array, *, ef4: bool) -> tuple[mx.array, ...]:
    st = state.astype(mx.float32)
    b_sz, hv, dv, dk = (int(d) for d in st.shape)
    if dk < 32 or (dk % 32) != 0:
        raise ValueError(f"GDN Dk must be >= 32 and divisible by 32 for block-32 state, got {dk}")
    if st.size == 0:
        empty: tuple[mx.array, ...] = (
            mx.zeros((b_sz, hv, dv, dk), dtype=mx.int8),
            mx.zeros((b_sz, hv, dv, dk // 32), dtype=mx.bfloat16),
        )
        return (*empty, mx.zeros((b_sz, hv, dv, dk // 4), dtype=mx.uint16)) if ef4 else empty
    blocks = st.reshape(b_sz, hv, dv, dk // 32, 32)
    finite_blk = mx.all(mx.isfinite(blocks), axis=-1)
    amax = mx.max(mx.abs(mx.where(finite_blk[..., None], blocks, 0.0)), axis=-1)
    sc_bf = (amax * (1.0 / 127.0)).astype(mx.bfloat16)
    nan_bf = mx.array(float("nan"), dtype=mx.bfloat16)
    scales = mx.where(finite_blk, sc_bf, nan_bf)
    sc_f32 = scales.astype(mx.float32)[..., None]
    ok = finite_blk[..., None] & (sc_f32 > 0.0)
    denom = mx.where(ok, sc_f32, 1.0)
    scaled = mx.where(ok, blocks / denom, 0.0)
    q = mx.clip(mx.round(scaled), -127.0, 127.0)
    codes = q.astype(mx.int8).reshape(b_sz, hv, dv, dk)
    if not ef4:
        return codes, scales
    # Residual in units of scale/14 lies in [-7, 7] (|scaled - q| <= 0.5); nibble 0 is reserved for "no residual".
    nib = mx.where(ok, mx.clip(mx.round((scaled - q) * 14.0), -7.0, 7.0) + 8.0, 0.0).astype(mx.uint32)
    quads = nib.reshape(b_sz, hv, dv, dk // 4, 4)
    packed = quads[..., 0] | (quads[..., 1] << 4) | (quads[..., 2] << 8) | (quads[..., 3] << 12)
    return codes, scales, packed.astype(mx.uint16)


def quantize_gdn_state_blk32(state: mx.array) -> tuple[mx.array, mx.array]:
    """Compress `[B, Hv, Dv, Dk]` GDN state into block-32 symmetric `INT8` + `BF16` scales with `NaN`/`Inf` guard."""
    codes, scales = _quantize_blk32(state, ef4=False)
    return codes, scales


def quantize_gdn_state_ef4(state: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """`quantize_gdn_state_blk32` codes/scales plus the packed 4-bit residual (`[B, Hv, Dv, Dk // 4]` `uint16`)."""
    codes, scales, ef = _quantize_blk32(state, ef4=True)
    return codes, scales, ef


def dequantize_gdn_state_ef4(
    codes: mx.array,
    scales: mx.array,
    ef: mx.array,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Restore `[B, Hv, Dv, Dk]` state as `(code + nibble * GDN_EF4_DECAY / 14) * scale`, matching the kernels."""
    b_sz, hv, dv, dk = (int(d) for d in codes.shape)
    u = ef.astype(mx.uint32)
    nib = mx.stack([u & 0xF, (u >> 4) & 0xF, (u >> 8) & 0xF, (u >> 12) & 0xF], axis=-1).astype(mx.int32)
    resid = mx.where(nib == 0, 0, nib - 8).astype(mx.float32).reshape(b_sz, hv, dv, dk // 32, 32)
    c_blk = codes.astype(mx.float32).reshape(b_sz, hv, dv, dk // 32, 32)
    step = mx.array(_EF4_STEP, dtype=mx.float32)
    vals = (c_blk + resid * step) * scales.astype(mx.float32)[..., None]
    return vals.reshape(b_sz, hv, dv, dk).astype(dtype)


def dequantize_gdn_state(state: tuple[Any, ...], *, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Dense view of a block-32 `(codes, scales)` or `(codes, scales, ef4)` state tuple."""
    if len(state) > 2 and state[2] is not None:
        return dequantize_gdn_state_ef4(state[0], state[1], state[2], dtype=dtype)
    return dequantize_gdn_state_int8(state[0], state[1], dtype=dtype)


def _blk32_state(
    state: mx.array | tuple[Any, ...] | None,
    shape: tuple[int, int, int, int],
    *,
    ef4: bool,
) -> tuple[mx.array, ...]:
    """Coerce `None` / dense / `(codes, scales[, ef4])` state into kernel-ready block-32 arrays for one mode."""
    b_sz, hv, dv, dk = shape
    if state is not None and not isinstance(state, tuple):
        return quantize_gdn_state_ef4(state) if ef4 else quantize_gdn_state_blk32(state)
    if state is None:
        codes = mx.zeros((b_sz, hv, dv, dk), dtype=mx.int8)
        scales = mx.zeros((b_sz, hv, dv, dk // 32), dtype=mx.bfloat16)
        ef = None
    else:
        codes = state[0] if state[0].dtype == mx.int8 else state[0].astype(mx.int8)
        scales = state[1] if state[1].dtype == mx.bfloat16 else state[1].astype(mx.bfloat16)
        ef = state[2] if len(state) > 2 else None
    if not ef4:
        return codes, scales
    if ef is None:
        ef = mx.zeros((*codes.shape[:3], int(codes.shape[3]) // 4), dtype=mx.uint16)
    return codes, scales, ef


_STATE_IO_DENSE_LOAD = """
        if (rdv < Dv) {
          auto rs = @IN@ + (@ROW@ * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            if constexpr (sizeof(StT) == 4) {
              st[pb] = *reinterpret_cast<const device float4*>(rs + d0);
            } else {
              st[pb] = float4(
                  static_cast<float>(rs[d0 + 0]),
                  static_cast<float>(rs[d0 + 1]),
                  static_cast<float>(rs[d0 + 2]),
                  static_cast<float>(rs[d0 + 3]));
            }
          }
        } else {
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            st[pb] = float4(0.0f);
          }
        }
        """

_STATE_IO_DENSE_STORE = """
        if (rdv < Dv) {
          auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            float4 v4 = st[pb];
            if constexpr (sizeof(StT) == 4) {
              *reinterpret_cast<device float4*>(ws + d0) = v4;
            } else {
              ws[d0 + 0] = static_cast<StT>(v4.x);
              ws[d0 + 1] = static_cast<StT>(v4.y);
              ws[d0 + 2] = static_cast<StT>(v4.z);
              ws[d0 + 3] = static_cast<StT>(v4.w);
            }
          }
        }
        """

_STATE_IO_BLK32_LOAD = """
        if (rdv < Dv) {
          auto rc = @CODES@ + (@ROW@ * Dv + rdv) * Dk;
          auto rs = @SCALES@ + (@ROW@ * Dv + rdv) * kQuads;@EF_PTR@
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            bfloat sc_bf = rs[pb];
            ushort sc_bits = as_type<ushort>(sc_bf);
            bool sc_finite = (sc_bits & 0x7f80u) < 0x7f80u;
            int d0 = pb * 32 + int(lane_in_row) * 4;
            if (sc_finite) {
              float sc = float(sc_bf);@ST_FROM_CODES@
            } else {
              st[pb] = float4(as_type<float>(0x7fc00000u));
            }
          }
        } else {
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            st[pb] = float4(0.0f);
          }
        }
        """

_STATE_IO_BLK32_STORE = """
        if (rdv < Dv) {
          auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
          auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;@EF_PTR@
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            float4 v4 = st[pb];
            uint m0 = as_type<uint>(v4.x) & 0x7fffffffu;
            uint m1 = as_type<uint>(v4.y) & 0x7fffffffu;
            uint m2 = as_type<uint>(v4.z) & 0x7fffffffu;
            uint m3 = as_type<uint>(v4.w) & 0x7fffffffu;
            uint mag = max(max(m0, m1), max(m2, m3));
            mag = max(mag, simd_shuffle_xor(mag, 1));
            mag = max(mag, simd_shuffle_xor(mag, 2));
            mag = max(mag, simd_shuffle_xor(mag, 4));
            bfloat sc_bf = (mag < 0x7f800000u)
                ? bfloat(as_type<float>(mag) * (1.0f / 127.0f))
                : as_type<bfloat>(ushort(0x7fc0));
            if (lane_in_row == 0) {
              ws[pb] = sc_bf;
            }
            float sc_f = float(sc_bf);
            bool ok = (mag < 0x7f800000u) && (sc_f > 0.0f);
            int d0 = pb * 32 + int(lane_in_row) * 4;
            if (ok) {@CODES_FROM_ST@
            } else {
              wc[d0 + 0] = static_cast<int8_t>(0);
              wc[d0 + 1] = static_cast<int8_t>(0);
              wc[d0 + 2] = static_cast<int8_t>(0);
              wc[d0 + 3] = static_cast<int8_t>(0);@EF_ZERO@
            }
          }
        }
        """

_I8_ST_FROM_CODES = """
              st[pb] = float4(
                  static_cast<float>(rc[d0 + 0]) * sc,
                  static_cast<float>(rc[d0 + 1]) * sc,
                  static_cast<float>(rc[d0 + 2]) * sc,
                  static_cast<float>(rc[d0 + 3]) * sc);"""

_EF4_ST_FROM_CODES = """
              ushort ef_u = re[pb * 8 + int(lane_in_row)];
              int e0 = int(ef_u & 0xFu);
              int e1 = int((ef_u >> 4) & 0xFu);
              int e2 = int((ef_u >> 8) & 0xFu);
              int e3 = int((ef_u >> 12) & 0xFu);
              float4 r4 = float4(
                  e0 ? float(e0 - 8) : 0.0f,
                  e1 ? float(e1 - 8) : 0.0f,
                  e2 ? float(e2 - 8) : 0.0f,
                  e3 ? float(e3 - 8) : 0.0f);
              float4 c4 = float4(
                  static_cast<float>(rc[d0 + 0]),
                  static_cast<float>(rc[d0 + 1]),
                  static_cast<float>(rc[d0 + 2]),
                  static_cast<float>(rc[d0 + 3]));
              st[pb] = (c4 + r4 * kEfStep) * sc;"""

_I8_CODES_FROM_ST = """
              wc[d0 + 0] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.x, sc_f)), -127.0f, 127.0f));
              wc[d0 + 1] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.y, sc_f)), -127.0f, 127.0f));
              wc[d0 + 2] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.z, sc_f)), -127.0f, 127.0f));
              wc[d0 + 3] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.w, sc_f)), -127.0f, 127.0f));"""

_EF4_CODES_FROM_ST = """
              float s0 = precise::divide(v4.x, sc_f);
              float s1 = precise::divide(v4.y, sc_f);
              float s2 = precise::divide(v4.z, sc_f);
              float s3 = precise::divide(v4.w, sc_f);
              float q0 = clamp(precise::rint(s0), -127.0f, 127.0f);
              float q1 = clamp(precise::rint(s1), -127.0f, 127.0f);
              float q2 = clamp(precise::rint(s2), -127.0f, 127.0f);
              float q3 = clamp(precise::rint(s3), -127.0f, 127.0f);
              wc[d0 + 0] = static_cast<int8_t>(q0);
              wc[d0 + 1] = static_cast<int8_t>(q1);
              wc[d0 + 2] = static_cast<int8_t>(q2);
              wc[d0 + 3] = static_cast<int8_t>(q3);
              int n0 = int(clamp(precise::rint((s0 - q0) * 14.0f), -7.0f, 7.0f)) + 8;
              int n1 = int(clamp(precise::rint((s1 - q1) * 14.0f), -7.0f, 7.0f)) + 8;
              int n2 = int(clamp(precise::rint((s2 - q2) * 14.0f), -7.0f, 7.0f)) + 8;
              int n3 = int(clamp(precise::rint((s3 - q3) * 14.0f), -7.0f, 7.0f)) + 8;
              we[pb * 8 + int(lane_in_row)] = ushort(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));"""


def _gdn_state_io(state: str, *, suffix: str, row: str) -> tuple[str, str, list[str], list[str]]:
    """Metal `(load, store, input_names, output_names)` for one state layout (`dense` / `i8` / `i8_ef4`).

    `suffix` names the state inputs (`_in` in-place, `_pool` slot-indexed); `row` is the flat `batch * Hv + head`
    index the state is read from. The store always writes row `n` of the outputs.
    """
    if state == "dense":
        load = _STATE_IO_DENSE_LOAD.replace("@IN@", f"state{suffix}").replace("@ROW@", row)
        return load, _STATE_IO_DENSE_STORE, [f"state{suffix}"], ["state_out"]
    ef4 = state == "i8_ef4"
    if not ef4 and state != "i8":
        raise ValueError(f"Unknown GDN kernel state layout {state!r}")
    ef_in = f"state_ef{suffix}"
    load = (
        _STATE_IO_BLK32_LOAD.replace("@CODES@", f"state_codes{suffix}")
        .replace("@SCALES@", f"state_scales{suffix}")
        .replace("@ROW@", row)
        .replace(
            "@EF_PTR@",
            f"\n          auto re = {ef_in} + ({row} * Dv + rdv) * (kQuads * 8);"
            f"\n          constexpr float kEfStep = {_EF4_STEP:.9g}f;"
            if ef4
            else "",
        )
        .replace("@ST_FROM_CODES@", _EF4_ST_FROM_CODES if ef4 else _I8_ST_FROM_CODES)
    )
    store = (
        _STATE_IO_BLK32_STORE.replace(
            "@EF_PTR@",
            "\n          auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);" if ef4 else "",
        )
        .replace("@CODES_FROM_ST@", _EF4_CODES_FROM_ST if ef4 else _I8_CODES_FROM_ST)
        .replace("@EF_ZERO@", "\n              we[pb * 8 + int(lane_in_row)] = ushort(0);" if ef4 else "")
    )
    inputs = [f"state_codes{suffix}", f"state_scales{suffix}"] + ([ef_in] if ef4 else [])
    outputs = ["state_codes_out", "state_scales_out"] + (["state_ef_out"] if ef4 else [])
    return load, store, inputs, outputs


_STATE_KERNEL_SUFFIX: dict[str, str] = {"dense": "", "i8": "_i8", "i8_ef4": "_i8_ef4"}


def _make_gdn_decode_shared_kernel(*, segmented: bool = False, state: str = "dense",
                                   exact_order: bool = False):
    """Build threadgroup-staged `GdnDecodeShared` Metal kernel (`128` threads, `TG_DV=16`, `FP32` `g`)."""
    if not mx.metal.is_available():
        return None

    seg_decl = "threadgroup uint8_t sh_f[TILE_ROWS];" if segmented else ""
    flg_ptr = "auto flg_base = flags + size_t(b_idx) * size_t(T);" if segmented else ""
    seg_load = (
        "if (int(tid) < tile_rows) { sh_f[tid] = flg_base[t_base + int(tid)]; }"
        if segmented
        else ""
    )
    seg_open = (
        """
            uint8_t flg = sh_f[r];
            if (flg == 0) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_row[rdv] = static_cast<InT>(0);
              }
            } else {
              if (flg == 2) {
                #pragma unroll
                for (int pb = 0; pb < kQuads; ++pb) {
                  st[pb] = float4(0.0f);
                }
              }
        """
        if segmented
        else "{"
    )

    state_load_block, state_store_block, state_inputs, state_outputs = _gdn_state_io(
        state, suffix="_in", row="size_t(n)"
    )
    input_names = ["q", "k", "v", "g", "beta", *state_inputs, "T_arr"]
    output_names = ["y", *state_outputs]
    kname = f"fast_qwen3_gdn_decode_shared{'_seg' if segmented else ''}{_STATE_KERNEL_SUFFIX[state]}"

    if segmented:
        input_names.append("flags")

    # The reference gives each of 32 lanes a contiguous group. Eight physical
    # lanes can keep four adjacent groups each and perform the first two
    # butterfly levels locally before the remaining three lane shuffles.
    coord = "int(lane_in_row) * kQuads * 4 + pb * 4" if exact_order else "pb * 32 + int(lane_in_row) * 4"
    if exact_order:
        kname += "_exact_order"
        state_load_block = state_load_block.replace("pb * 32 + int(lane_in_row) * 4", coord)
        state_store_block = state_store_block.replace("pb * 32 + int(lane_in_row) * 4", coord)

    def dot_update(kind, accumulator):
        if not exact_order:
            return (f"{accumulator} += st[pb] * {kind}_reg[pb];",
                    f"({accumulator}.x + {accumulator}.y) + ({accumulator}.z + {accumulator}.w)")
        reg = f"{kind}_reg[pb]"
        return (f"""
            float accum = st[pb].x * {reg}.x;
            accum = metal::fma(st[pb].y, {reg}.y, accum);
            accum = metal::fma(st[pb].z, {reg}.z, accum);
            {accumulator}[pb] = metal::fma(st[pb].w, {reg}.w, accum);
            """, f"({accumulator}[0] + {accumulator}[1]) + ({accumulator}[2] + {accumulator}[3])")

    k_dot, k_tree = dot_update("k", "kv_sum4")
    q_dot, q_tree = dot_update("q", "out_sum4")
    dot_type = "float" if exact_order else "float4"
    dot_init = "" if exact_order else " = float4(0.0f)"

    source = f"""
        #pragma clang fp reassociate(off)
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int T = int(T_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        threadgroup InT sh_q[TILE_ROWS * Dk];
        threadgroup InT sh_k[TILE_ROWS * Dk];
        threadgroup InT sh_v[TILE_ROWS * TG_DV];
        threadgroup float sh_g[TILE_ROWS];
        threadgroup float sh_b[TILE_ROWS];
        {seg_decl}

        auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto g_base = g + size_t(b_idx) * size_t(T) * Hv + hv_idx;
        static_assert(sizeof(*g_base) == sizeof(float), "g must stay FP32 float");
        auto b_base = beta + size_t(b_idx) * size_t(T) * Hv + hv_idx;
        {flg_ptr}

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        float4 st[kQuads];
        {state_load_block}

        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        int dv_tile_base = int(row_tile) * TG_DV;
        constexpr int kQkVecs = Dk / 4;
        constexpr int kVVecs = TG_DV / 4;

        for (int t_base = 0; t_base < T; t_base += TILE_ROWS) {{
          int tile_rows = min(TILE_ROWS, T - t_base);
          int total_qk4 = tile_rows * kQkVecs;
          for (int idx4 = int(tid); idx4 < total_qk4; idx4 += kThreads) {{
            int r = idx4 / kQkVecs;
            int d = (idx4 - r * kQkVecs) * 4;
            int src_off = (t_base + r) * total_qk_stride + d;
            int dst_off = r * Dk + d;
            sh_q[dst_off + 0] = q_base[src_off + 0];
            sh_q[dst_off + 1] = q_base[src_off + 1];
            sh_q[dst_off + 2] = q_base[src_off + 2];
            sh_q[dst_off + 3] = q_base[src_off + 3];
            sh_k[dst_off + 0] = k_base[src_off + 0];
            sh_k[dst_off + 1] = k_base[src_off + 1];
            sh_k[dst_off + 2] = k_base[src_off + 2];
            sh_k[dst_off + 3] = k_base[src_off + 3];
          }}
          int total_v4 = tile_rows * kVVecs;
          for (int idx4 = int(tid); idx4 < total_v4; idx4 += kThreads) {{
            int r = idx4 / kVVecs;
            int dv_off = (idx4 - r * kVVecs) * 4;
            int grdv = dv_tile_base + dv_off;
            int dst_off = r * TG_DV + dv_off;
            if (grdv + 3 < Dv) {{
              int src_off = (t_base + r) * total_vy_stride + grdv;
              sh_v[dst_off + 0] = v_base[src_off + 0];
              sh_v[dst_off + 1] = v_base[src_off + 1];
              sh_v[dst_off + 2] = v_base[src_off + 2];
              sh_v[dst_off + 3] = v_base[src_off + 3];
            }} else {{
              #pragma unroll
              for (int j = 0; j < 4; ++j) {{
                sh_v[dst_off + j] = (grdv + j < Dv)
                    ? v_base[(t_base + r) * total_vy_stride + grdv + j]
                    : static_cast<InT>(0);
              }}
            }}
          }}
          if (int(tid) < tile_rows) {{
            sh_g[tid] = g_base[(t_base + int(tid)) * Hv];
            sh_b[tid] = static_cast<float>(b_base[(t_base + int(tid)) * Hv]);
          }}
          {seg_load}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int r = 0; r < tile_rows; ++r) {{
            auto y_row = y_base + (t_base + r) * total_vy_stride;
            {seg_open}
            float gt = sh_g[r];
            float bt = sh_b[r];
            const threadgroup InT* kr_ptr = sh_k + r * Dk;
            const threadgroup InT* qr_ptr = sh_q + r * Dk;
            float v_val = static_cast<float>(sh_v[r * TG_DV + ldv]);

            float4 k_reg[kQuads];
            float4 q_reg[kQuads];
            {dot_type} kv_sum4{"[4]" if exact_order else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = {coord};
              k_reg[pb] = float4(
                  static_cast<float>(kr_ptr[d0 + 0]),
                  static_cast<float>(kr_ptr[d0 + 1]),
                  static_cast<float>(kr_ptr[d0 + 2]),
                  static_cast<float>(kr_ptr[d0 + 3]));
              q_reg[pb] = float4(
                  static_cast<float>(qr_ptr[d0 + 0]),
                  static_cast<float>(qr_ptr[d0 + 1]),
                  static_cast<float>(qr_ptr[d0 + 2]),
                  static_cast<float>(qr_ptr[d0 + 3]));
              st[pb] *= gt;
              {k_dot}
            }}
            float kv_mem = {k_tree};
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);

            float delta = (v_val - kv_mem) * bt;

            {dot_type} out_sum4{"[4]" if exact_order else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              st[pb] += k_reg[pb] * delta;
              {q_dot}
            }}
            float out_val = {q_tree};
            out_val += simd_shuffle_xor(out_val, 1);
            out_val += simd_shuffle_xor(out_val, 2);
            out_val += simd_shuffle_xor(out_val, 4);

            if (lane_in_row == 0 && rdv < Dv) {{
              y_row[rdv] = static_cast<InT>(out_val);
            }}
            }}
          }}
          if (t_base + TILE_ROWS < T) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}

        {state_store_block}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
    )


_GDN_DECODE_SHARED: dict[tuple[bool, str], Any] = {
    (seg, st): _make_gdn_decode_shared_kernel(segmented=seg, state=st)
    for seg in (False, True)
    for st in ("dense", "i8", "i8_ef4")
}


@lru_cache(maxsize=2)
def _gdn_exact_decode_kernel(segmented):
    return _make_gdn_decode_shared_kernel(segmented=segmented, exact_order=True)


@mx.compile
def _gdn_step_ops(
    q_t: mx.array,
    k_t: mx.array,
    v_t: mx.array,
    g_t: mx.array,
    beta_t: mx.array,
    state: mx.array,
    mask_t: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    old_state = state
    qf = q_t.astype(mx.float32)
    kf = k_t.astype(mx.float32)
    vf = v_t.astype(mx.float32)
    gf = g_t.astype(mx.float32)
    bf = beta_t.astype(mx.float32)

    state = state * gf[..., None, None]
    kv_mem = (state * kf[..., None, :]).sum(axis=-1)
    delta = (vf - kv_mem) * bf[..., None]
    state = state + kf[..., None, :] * delta[..., None]
    y_t = (state * qf[..., None, :]).sum(axis=-1)

    if mask_t is not None:
        m_bool = mask_t.astype(mx.bool_)
        state = mx.where(mx.expand_dims(m_bool, axis=(1, 2, 3)), state, old_state)
        y_t = mx.where(m_bool[:, None, None], y_t, mx.zeros_like(y_t))
    return y_t.astype(q_t.dtype), state


def _state_for_mode(
    b: int,
    hv: int,
    dv: int,
    dk: int,
    state: mx.array | tuple[mx.array, ...] | None,
    mode: str,
) -> mx.array | tuple[mx.array, ...]:
    if mode in GDN_BLK32_STATE_MODES and dk >= 32 and (dk % 32 == 0):
        return _blk32_state(state, (b, hv, dv, dk), ef4=mode == "int8_ef4")
    target_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state is None:
        return mx.zeros((b, hv, dv, dk), dtype=target_dt)
    if isinstance(state, tuple):
        return dequantize_gdn_state(state, dtype=target_dt)
    return state if state.dtype == target_dt else state.astype(target_dt)


def gated_delta_update_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    mask: mx.array | None = None,
    *,
    state_mode: str = "fp32",
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Pure-MLX FP32-recurrence fallback for GatedDeltaNet when Metal is unavailable or `Dk % 32 != 0`."""
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype

    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )

    if state is None:
        st_f32 = mx.zeros((b_sz, hv, dv, dk), dtype=mx.float32)
    elif isinstance(state, tuple):
        st_f32 = dequantize_gdn_state(state, dtype=mx.float32)
    else:
        st_f32 = state.astype(mx.float32)

    if hv != hk:
        rep = hv // hk
        q_run = mx.repeat(q, rep, axis=-2)
        k_run = mx.repeat(k, rep, axis=-2)
    else:
        q_run, k_run = q, k

    ys: list[mx.array] = []
    for t in range(t_len):
        mask_t = None if mask is None else mask[:, t]
        y_t, st_f32 = _gdn_step_ops(
            q_run[:, t],
            k_run[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            st_f32,
            mask_t,
        )
        ys.append(y_t)
    y_out = mx.stack(ys, axis=1)

    if mode in GDN_BLK32_STATE_MODES and dk >= 32 and (dk % 32 == 0):
        return y_out, _blk32_state(st_f32, (b_sz, hv, dv, dk), ef4=mode == "int8_ef4")
    if mode == "bf16":
        return y_out, st_f32.astype(mx.bfloat16)
    return y_out, st_f32


_T_LEN_ARR_CACHE: dict[int, mx.array] = {}
_DENSE_GDN_TEMPLATE_CACHE: dict[tuple[Any, ...], list[tuple[str, Any]]] = {}


def _get_t_len_arr(t_len: int) -> mx.array:
    key = int(t_len)
    arr = _T_LEN_ARR_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.int32)
        if len(_T_LEN_ARR_CACHE) < 128:
            _T_LEN_ARR_CACHE[key] = arr
    return arr


def _effective_gdn_tile_rows(dk: int, dtype: Any, requested: int = 16) -> int:
    """Cap `TILE_ROWS` so threadgroup staging buffers stay safely within Metal's 32 KB limit."""
    req = max(1, int(requested))
    if req <= 1:
        return 1
    elem_bytes = 4 if dtype == mx.float32 else 2
    per_row_bytes = (2 * int(dk) + 16) * elem_bytes + 9
    max_rows = max(1, (28672 // max(1, per_row_bytes) // 4) * 4)
    return min(req, max_rows)


def _select_tile_rows(t_len: int, dk: int, in_dtype: mx.Dtype) -> int:
    if t_len <= 1:
        return 1
    return _effective_gdn_tile_rows(dk, in_dtype, min(16, int(t_len)))


_GDN_SLOT_KERNELS: dict[tuple[str, bool, bool], Any] = {}
_FUSED_PRE_KERN: Any | None = None


def _gdn_state_raw_copy(state: str) -> str:
    """Metal raw-byte copy from `*_pool[n_in]` to `*_out[n]` for zero-length frozen rows."""
    if state == "dense":
        return """
        if (rdv < Dv) {
          auto rs = state_pool + (n_in * Dv + rdv) * Dk;
          auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            ws[d0 + 0] = rs[d0 + 0];
            ws[d0 + 1] = rs[d0 + 1];
            ws[d0 + 2] = rs[d0 + 2];
            ws[d0 + 3] = rs[d0 + 3];
          }
        }
        """
    ef4 = state == "i8_ef4"
    ef_ptrs = (
        "\n          auto re = state_ef_pool + (n_in * Dv + rdv) * (kQuads * 8);"
        "\n          auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);"
        if ef4
        else ""
    )
    ef_copy = "\n            we[pb * 8 + int(lane_in_row)] = re[pb * 8 + int(lane_in_row)];" if ef4 else ""
    return f"""
        if (rdv < Dv) {{
          auto rc = state_codes_pool + (n_in * Dv + rdv) * Dk;
          auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
          auto rs = state_scales_pool + (n_in * Dv + rdv) * kQuads;
          auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;{ef_ptrs}
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            if (lane_in_row == 0) {{
              ws[pb] = rs[pb];
            }}
            int d0 = pb * 32 + int(lane_in_row) * 4;
            wc[d0 + 0] = rc[d0 + 0];
            wc[d0 + 1] = rc[d0 + 1];
            wc[d0 + 2] = rc[d0 + 2];
            wc[d0 + 3] = rc[d0 + 3];{ef_copy}
          }}
        }}
        """


def _get_gdn_slot_kernel(*, state: str, masked: bool = False, exact_order: bool = False) -> Any:
    """Lazily compile slot-indexed `GdnDecodeShared` Metal kernel (`state` = `dense` / `i8` / `i8_ef4`)."""
    eff_exact = bool(exact_order and state == "dense")
    cache_key = (state, bool(masked), eff_exact)
    cached = _GDN_SLOT_KERNELS.get(cache_key)
    if cached is not None:
        return cached
    load, state_store_block, state_inputs, state_outputs = _gdn_state_io(state, suffix="_pool", row="n_in")
    coord = "int(lane_in_row) * kQuads * 4 + pb * 4" if eff_exact else "pb * 32 + int(lane_in_row) * 4"
    if eff_exact:
        load = load.replace("pb * 32 + int(lane_in_row) * 4", coord)
        state_store_block = state_store_block.replace("pb * 32 + int(lane_in_row) * 4", coord)
    state_load_block = (
        "\n        uint slot_b = uint(slot_ids[b_idx]);\n        size_t n_in = size_t(slot_b) * Hv + hv_idx;" + load
    )
    input_names = ["q", "k", "v", "g", "beta", *state_inputs, "slot_ids", "T_arr"]
    if masked:
        input_names.append("valid_lens")
    output_names = ["y", *state_outputs]
    kname = (
        f"fast_qwen3_gdn_slot_{state}"
        f"{'_masked' if masked else ''}"
        f"{'_exact_order' if eff_exact else ''}"
    )

    def dot_update(kind: str, accumulator: str) -> tuple[str, str]:
        if not eff_exact:
            return (
                f"{accumulator} += st[pb] * {kind}_reg[pb];",
                f"({accumulator}.x + {accumulator}.y) + ({accumulator}.z + {accumulator}.w)",
            )
        reg = f"{kind}_reg[pb]"
        return (
            f"""
            float accum = st[pb].x * {reg}.x;
            accum = metal::fma(st[pb].y, {reg}.y, accum);
            accum = metal::fma(st[pb].z, {reg}.z, accum);
            {accumulator}[pb] = metal::fma(st[pb].w, {reg}.w, accum);
            """,
            f"({accumulator}[0] + {accumulator}[1]) + ({accumulator}[2] + {accumulator}[3])",
        )

    k_dot, k_tree = dot_update("k", "kv_sum4")
    q_dot, q_tree = dot_update("q", "out_sum4")
    dot_type = "float" if eff_exact else "float4"
    dot_init = "" if eff_exact else " = float4(0.0f)"

    vlen_decl = "int v_len = clamp(int(valid_lens[b_idx]), 0, T);" if masked else "int v_len = T;"
    zero_early = (
        f"""
        if (v_len <= 0) {{
          uint slot_b = uint(slot_ids[b_idx]);
          size_t n_in = size_t(slot_b) * Hv + hv_idx;
          for (int t = 0; t < T; ++t) {{
            if (lane_in_row == 0 && rdv < Dv) {{
              y_base[t * total_vy_stride + rdv] = static_cast<InT>(0);
            }}
          }}
          {_gdn_state_raw_copy(state)}
          return;
        }}
        """
        if masked
        else ""
    )
    tile_skip = (
        """
          if (t_base >= v_len) {
            for (int r = 0; r < tile_rows; ++r) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_base[(t_base + r) * total_vy_stride + rdv] = static_cast<InT>(0);
              }
            }
            continue;
          }
        """
        if masked
        else ""
    )
    row_skip = (
        """
            if (t_base + r >= v_len) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_row[rdv] = static_cast<InT>(0);
              }
              continue;
            }
        """
        if masked
        else ""
    )

    source = f"""
        #pragma clang fp reassociate(off)
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int T = int(T_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);
        {vlen_decl}

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        threadgroup InT sh_q[TILE_ROWS * Dk];
        threadgroup InT sh_k[TILE_ROWS * Dk];
        threadgroup InT sh_v[TILE_ROWS * TG_DV];
        threadgroup float sh_g[TILE_ROWS];
        threadgroup float sh_b[TILE_ROWS];

        auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto g_base = g + size_t(b_idx) * size_t(T) * Hv + hv_idx;
        auto b_base = beta + size_t(b_idx) * size_t(T) * Hv + hv_idx;

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        int dv_tile_base = int(row_tile) * TG_DV;
        constexpr int kQkVecs = Dk / 4;
        constexpr int kVVecs = TG_DV / 4;
        {zero_early}

        float4 st[kQuads];
        {state_load_block}

        for (int t_base = 0; t_base < T; t_base += TILE_ROWS) {{
          int tile_rows = min(TILE_ROWS, T - t_base);
          {tile_skip}
          int total_qk4 = tile_rows * kQkVecs;
          for (int idx4 = int(tid); idx4 < total_qk4; idx4 += kThreads) {{
            int r = idx4 / kQkVecs;
            int d = (idx4 - r * kQkVecs) * 4;
            int src_off = (t_base + r) * total_qk_stride + d;
            int dst_off = r * Dk + d;
            sh_q[dst_off + 0] = q_base[src_off + 0];
            sh_q[dst_off + 1] = q_base[src_off + 1];
            sh_q[dst_off + 2] = q_base[src_off + 2];
            sh_q[dst_off + 3] = q_base[src_off + 3];
            sh_k[dst_off + 0] = k_base[src_off + 0];
            sh_k[dst_off + 1] = k_base[src_off + 1];
            sh_k[dst_off + 2] = k_base[src_off + 2];
            sh_k[dst_off + 3] = k_base[src_off + 3];
          }}
          int total_v4 = tile_rows * kVVecs;
          for (int idx4 = int(tid); idx4 < total_v4; idx4 += kThreads) {{
            int r = idx4 / kVVecs;
            int dv_off = (idx4 - r * kVVecs) * 4;
            int grdv = dv_tile_base + dv_off;
            int dst_off = r * TG_DV + dv_off;
            if (grdv + 3 < Dv) {{
              int src_off = (t_base + r) * total_vy_stride + grdv;
              sh_v[dst_off + 0] = v_base[src_off + 0];
              sh_v[dst_off + 1] = v_base[src_off + 1];
              sh_v[dst_off + 2] = v_base[src_off + 2];
              sh_v[dst_off + 3] = v_base[src_off + 3];
            }} else {{
              #pragma unroll
              for (int j = 0; j < 4; ++j) {{
                sh_v[dst_off + j] = (grdv + j < Dv)
                    ? v_base[(t_base + r) * total_vy_stride + grdv + j]
                    : static_cast<InT>(0);
              }}
            }}
          }}
          if (int(tid) < tile_rows) {{
            sh_g[tid] = g_base[(t_base + int(tid)) * Hv];
            sh_b[tid] = static_cast<float>(b_base[(t_base + int(tid)) * Hv]);
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int r = 0; r < tile_rows; ++r) {{
            auto y_row = y_base + (t_base + r) * total_vy_stride;
            {row_skip}
            float gt = sh_g[r];
            float bt = sh_b[r];
            const threadgroup InT* kr_ptr = sh_k + r * Dk;
            const threadgroup InT* qr_ptr = sh_q + r * Dk;
            float v_val = static_cast<float>(sh_v[r * TG_DV + ldv]);

            float4 k_reg[kQuads];
            float4 q_reg[kQuads];
            {dot_type} kv_sum4{"[4]" if eff_exact else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = {coord};
              k_reg[pb] = float4(
                  static_cast<float>(kr_ptr[d0 + 0]),
                  static_cast<float>(kr_ptr[d0 + 1]),
                  static_cast<float>(kr_ptr[d0 + 2]),
                  static_cast<float>(kr_ptr[d0 + 3]));
              q_reg[pb] = float4(
                  static_cast<float>(qr_ptr[d0 + 0]),
                  static_cast<float>(qr_ptr[d0 + 1]),
                  static_cast<float>(qr_ptr[d0 + 2]),
                  static_cast<float>(qr_ptr[d0 + 3]));
              st[pb] *= gt;
              {k_dot}
            }}
            float kv_mem = {k_tree};
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);

            float delta = (v_val - kv_mem) * bt;

            {dot_type} out_sum4{"[4]" if eff_exact else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              st[pb] += k_reg[pb] * delta;
              {q_dot}
            }}
            float out_val = {q_tree};
            out_val += simd_shuffle_xor(out_val, 1);
            out_val += simd_shuffle_xor(out_val, 2);
            out_val += simd_shuffle_xor(out_val, 4);

            if (lane_in_row == 0 && rdv < Dv) {{
              y_row[rdv] = static_cast<InT>(out_val);
            }}
          }}
          if (t_base + TILE_ROWS < T) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}

        {state_store_block}
    """
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
    )
    _GDN_SLOT_KERNELS[cache_key] = kern
    return kern


def _get_fused_gdn_pre_kernel() -> Any:
    """Lazily compile fused Conv1d(k=4)+SiLU+L2-QKNorm+GDN-Gates Metal kernel with valid-length state guard."""
    global _FUSED_PRE_KERN
    if _FUSED_PRE_KERN is not None:
        return _FUSED_PRE_KERN
    source = """
        #pragma clang fp reassociate(off)
        constexpr int kD = HEAD_DIM;
        constexpr int kElems = kD / 32;
        constexpr int kConvK = 4;
        constexpr int kDepth = 3;

        uint lane = thread_index_in_simdgroup;
        uint bt = threadgroup_position_in_grid.y;
        uint head_global = threadgroup_position_in_grid.z;

        uint t_len = params[0];
        uint Hk = params[1];
        uint Hv = params[2];
        uint conv_dim = params[3];
        float inv_scale = fparams[0];
        float rms_eps = fparams[1];

        uint b_idx = bt / t_len;
        uint t_idx = bt % t_len;
        uint slot_b = uint(slot_ids[b_idx]);
        int v_len = clamp(valid_lens[b_idx], 0, int(t_len));
        bool t_valid = int(t_idx) < v_len;

        bool is_q = head_global < Hk;
        bool is_k = (head_global >= Hk) && (head_global < 2 * Hk);
        uint c_base = head_global * kD + lane * kElems;

        float vals[kElems];
        if (t_valid) {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            uint c = c_base + e;
            float acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < kConvK; ++tap) {
              int pos_in_cat = int(t_idx) + tap;
              float x_val;
              if (pos_in_cat < kDepth) {
                x_val = float(conv_pool[(size_t(slot_b) * kDepth + pos_in_cat) * conv_dim + c]);
              } else {
                x_val = float(qkv[(size_t(b_idx) * t_len + uint(pos_in_cat - kDepth)) * conv_dim + c]);
              }
              float w_val = float(conv_w[c * kConvK + tap]);
              acc += x_val * w_val;
            }
            float acc_bf = float(T(acc));
            float sig = 1.0f / (1.0f + metal::exp(-acc_bf));
            if (BF16_EXACT) {
              T den = T(1.0f + float(T(metal::precise::exp(metal::abs(acc_bf)))));
              T inv = T(1.0f / float(den));
              sig = acc_bf < 0.0f ? float(inv) : float(T(1.0f - float(inv)));
            }
            vals[e] = float(T(acc_bf * sig));
          }
        } else {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            vals[e] = 0.0f;
          }
        }

        // Write updated conv_state_out using exact per-slot valid_len (done slots retain conv_pool[slot_b]).
        if (t_idx == t_len - 1) {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            uint c = c_base + e;
            #pragma unroll
            for (int j = 0; j < kDepth; ++j) {
              int src_p = v_len + j;
              T cs_val = (src_p < kDepth)
                  ? conv_pool[(size_t(slot_b) * kDepth + src_p) * conv_dim + c]
                  : qkv[(size_t(b_idx) * t_len + uint(src_p - kDepth)) * conv_dim + c];
              conv_state_out[(size_t(b_idx) * kDepth + j) * conv_dim + c] = cs_val;
            }
          }
        }

        if (is_q || is_k) {
          if (BF16_EXACT) {
            // MLX's contiguous BF16 row sum rounds each lane's local
            // accumulation before the SIMD-wide reduction.
            T local = T(0);
            for (int e = 0; e < kElems; ++e)
              local = T(float(local) + float(T(vals[e] * vals[e])));
            T sq = T(simd_sum(float(local)));
            T denom = T(float(sq) + float(T(1.0e-6f)));
            T inv = T(metal::precise::rsqrt(float(denom)));
            size_t off = ((size_t(b_idx) * t_len + t_idx) * Hk
                          + (is_q ? head_global : head_global - Hk)) * kD + lane * kElems;
            for (int e = 0; e < kElems; ++e) {
              T norm = t_valid ? T(vals[e] * float(inv)) : T(0);
              if (is_q) q_out[off + e] = T(float(norm) * float(T(inv_scale)));
              else k_out[off + e] = norm;
            }
          } else {
          float sq = 0.0f;
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            sq += vals[e] * vals[e];
          }
          sq += simd_shuffle_xor(sq, 1);
          sq += simd_shuffle_xor(sq, 2);
          sq += simd_shuffle_xor(sq, 4);
          sq += simd_shuffle_xor(sq, 8);
          sq += simd_shuffle_xor(sq, 16);
          bool sq_finite = (as_type<uint>(sq) & 0x7f800000u) < 0x7f800000u;
          float sc = (t_valid && sq_finite)
              ? (metal::rsqrt(sq * (1.0f / float(kD)) + rms_eps) * (is_q ? (inv_scale * inv_scale) : inv_scale))
              : 0.0f;
          if (is_q) {
            uint h_idx = head_global;
            size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hk + h_idx) * kD + lane * kElems;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
              q_out[out_off + e] = T(vals[e] * sc);
            }
          } else {
            uint h_idx = head_global - Hk;
            size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hk + h_idx) * kD + lane * kElems;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
              k_out[out_off + e] = T(vals[e] * sc);
            }
          }
          }
        } else {
          uint h_idx = head_global - 2 * Hk;
          size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hv + h_idx) * kD + lane * kElems;
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            v_out[out_off + e] = T(vals[e]);
          }
          if (lane == 0) {
            size_t g_off = (size_t(b_idx) * t_len + t_idx) * Hv + h_idx;
            if (t_valid) {
              if (BF16_EXACT) {
                float a_v = float(T(float(a_gate[g_off]) + float(T(dt_bias[h_idx]))));
                T e = T(metal::exp(-metal::abs(a_v)));
                T sp = T(metal::max(a_v, 0.0f) + float(log1p(e)));
                g_out[g_off] = metal::precise::exp(
                    -metal::precise::exp(float(A_log[h_idx])) * float(sp));
                float b_v = float(b_gate[g_off]);
                T den = T(1.0f + float(T(metal::precise::exp(metal::abs(b_v)))));
                T inv = T(1.0f / float(den));
                beta_out[g_off] = b_v < 0.0f ? inv : T(1.0f - float(inv));
              } else {
                float a_v = float(a_gate[g_off]) + float(dt_bias[h_idx]);
                float sp = (a_v > 20.0f) ? a_v : metal::log(1.0f + metal::exp(a_v));
                g_out[g_off] = metal::exp(-metal::exp(float(A_log[h_idx])) * sp);
                float b_v = float(b_gate[g_off]);
                beta_out[g_off] = T(1.0f / (1.0f + metal::exp(-b_v)));
              }
            } else {
              g_out[g_off] = 1.0f;
              beta_out[g_off] = T(0.0f);
            }
          }
        }
    """
    _FUSED_PRE_KERN = mx.fast.metal_kernel(
        name="fast_qwen3_fused_conv_qknorm_gates",
        input_names=[
            "qkv",
            "conv_pool",
            "slot_ids",
            "conv_w",
            "a_gate",
            "b_gate",
            "A_log",
            "dt_bias",
            "valid_lens",
            "params",
            "fparams",
        ],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_state_out"],
        source=source,
    )
    return _FUSED_PRE_KERN


_PRE_VLENS_CACHE: dict[tuple[int, int], mx.array] = {}
_PRE_PARAMS_CACHE: dict[tuple[int, int, int, int], mx.array] = {}
_PRE_FPARAMS_CACHE: dict[tuple[float, float], mx.array] = {}


def _get_pre_vlens(b_act: int, t_len: int) -> mx.array:
    key = (int(b_act), int(t_len))
    arr = _PRE_VLENS_CACHE.get(key)
    if arr is None:
        arr = mx.full((key[0],), key[1], dtype=mx.int32)
        if len(_PRE_VLENS_CACHE) < 128:
            _PRE_VLENS_CACHE[key] = arr
    return arr


def _get_pre_params(t_len: int, hk: int, hv: int, conv_dim: int) -> mx.array:
    key = (int(t_len), int(hk), int(hv), int(conv_dim))
    arr = _PRE_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.uint32)
        if len(_PRE_PARAMS_CACHE) < 128:
            _PRE_PARAMS_CACHE[key] = arr
    return arr


def _get_pre_fparams(inv_scale: float, rms_eps: float) -> mx.array:
    key = (float(inv_scale), float(rms_eps))
    arr = _PRE_FPARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.float32)  # guard: allow-fp32
        if len(_PRE_FPARAMS_CACHE) < 64:
            _PRE_FPARAMS_CACHE[key] = arr
    return arr


def fused_gdn_pre_recurrence(
    qkv: mx.array,
    conv_pool: mx.array,
    slot_ids: mx.array,
    conv_w_2d: mx.array,
    a_gate: mx.array,
    b_gate: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    head_dim: int,
    inv_scale: float,
    rms_eps: float,
    valid_lengths: mx.array | None = None,
    use_kernel: bool = True,
    bf16_exact: bool = False,
    conv_w_contiguous: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Conv1d(k=4)+SiLU+L2-QK-Norm+GDN-Gates reading `conv_pool[slot_ids]` with pure-MLX fallback."""
    b_act, t_len, conv_dim = (int(d) for d in qkv.shape)
    dt = qkv.dtype
    conv_k = int(conv_w_2d.shape[1]) if conv_w_2d.ndim == 2 else 0
    if valid_lengths is None:
        v_lens = _get_pre_vlens(b_act, t_len)
    else:
        v_lens = valid_lengths if valid_lengths.dtype == mx.int32 else valid_lengths.astype(mx.int32)

    metal_ok = (
        use_kernel
        and b_act > 0
        and t_len > 0
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and conv_k == 4
        and int(conv_pool.shape[1]) == 3
        and int(head_dim) >= 32
        and (int(head_dim) % 32) == 0
        and dt in (mx.bfloat16, mx.float16)
        and (not bf16_exact or (head_dim == 128 and dt == a_gate.dtype == b_gate.dtype == mx.bfloat16))
    )
    if metal_ok:
        slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
        if conv_w_contiguous and conv_w_2d.dtype == dt:
            cw = conv_w_2d
        else:
            cw = mx.contiguous(conv_w_2d if conv_w_2d.dtype == dt else conv_w_2d.astype(dt))
        a_in = a_gate if a_gate.dtype == dt else a_gate.astype(dt)
        b_in = b_gate if b_gate.dtype == dt else b_gate.astype(dt)
        alog = A_log if A_log.dtype == mx.float32 else A_log.astype(mx.float32)  # guard: allow-fp32
        dtb = dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32)  # guard: allow-fp32
        params = _get_pre_params(t_len, hk, hv, conv_dim)
        fparams = _get_pre_fparams(inv_scale, rms_eps)
        kern = _get_fused_gdn_pre_kernel()
        outputs = kern(  # guard: allow-fp32
            inputs=[qkv, conv_pool, slot_idx, cw, a_in, b_in, alog, dtb, v_lens, params, fparams],
            template=[("T", dt), ("HEAD_DIM", int(head_dim)), ("BF16_EXACT", bf16_exact)],
            grid=(32, b_act * t_len, 2 * int(hk) + int(hv)),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (b_act, t_len, int(hk), int(head_dim)),
                (b_act, t_len, int(hk), int(head_dim)),
                (b_act, t_len, int(hv), int(head_dim)),
                (b_act, t_len, int(hv)),
                (b_act, t_len, int(hv)),
                (b_act, 3, conv_dim),
            ],
            output_dtypes=[dt, dt, dt, mx.float32, dt, dt],
        )
        return outputs

    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    cs_in = mx.take(conv_pool, slot_idx, axis=0).astype(dt)
    depth = int(cs_in.shape[1])
    t_pos = mx.arange(t_len, dtype=mx.int32)[None, :, None]
    v_mask_3d = t_pos < v_lens[:, None, None]
    qkv_masked = mx.where(v_mask_3d, qkv, mx.zeros_like(qkv))
    cin = mx.concatenate([cs_in, qkv_masked], axis=1)
    tap_offsets = mx.arange(depth, dtype=mx.int32)[None, :, None]
    v_clamped = mx.clip(v_lens, 0, t_len)[:, None, None]
    gather_idx = v_clamped + tap_offsets
    cs_out = mx.contiguous(mx.take_along_axis(cin, gather_idx, axis=1))

    # Depthwise conv1d via explicit tap sum over conv_w_2d (works on any conv_k without nn module state)
    w_t = conv_w_2d.astype(mx.float32)  # (conv_dim, k)  # guard: allow-fp32
    k_tap_w = int(w_t.shape[1])
    acc = mx.zeros((b_act, t_len, conv_dim), dtype=mx.float32)  # guard: allow-fp32
    for tap in range(k_tap_w):
        acc = acc + cin[:, tap : tap + t_len, :].astype(mx.float32) * w_t[:, tap][None, None, :]  # guard: allow-fp32
    conv_bf = acc.astype(dt)
    cout = nn.silu(conv_bf)
    cout = mx.where(v_mask_3d, cout, mx.zeros_like(cout))

    key_dim = int(hk) * int(head_dim)
    qr, kr, vr = mx.split(cout, [key_dim, 2 * key_dim], axis=-1)
    q_o, k_o = normalize_gdn_qk(
        qr.reshape(b_act, t_len, int(hk), int(head_dim)),
        kr.reshape(b_act, t_len, int(hk), int(head_dim)),
        float(inv_scale),
        float(rms_eps),
        bf16_exact=bf16_exact,
    )
    v_o = vr.reshape(b_act, t_len, int(hv), int(head_dim))
    q_o = mx.where(v_mask_3d[:, :, None, :], q_o, mx.zeros_like(q_o))
    k_o = mx.where(v_mask_3d[:, :, None, :], k_o, mx.zeros_like(k_o))
    v_o = mx.where(v_mask_3d[:, :, None, :], v_o, mx.zeros_like(v_o))

    g_o, beta_o = compute_gdn_gates(A_log, a_gate, dt_bias, b_gate, bf16_exact=bf16_exact)
    v_mask_h = t_pos[:, :, 0][:, :, None] < v_lens[:, None, None]
    g_o = mx.where(v_mask_h, g_o, mx.ones_like(g_o))
    beta_o = mx.where(v_mask_h, beta_o, mx.zeros_like(beta_o))
    return q_o, k_o, v_o, g_o, beta_o.astype(dt), cs_out


_APPLE10_NAX_GDN_CACHE: bool | None = None
_APPLE10_GDN_FALLBACK_MAX_N = 32


def _host_is_apple10_nax() -> bool:
    global _APPLE10_NAX_GDN_CACHE
    if _APPLE10_NAX_GDN_CACHE is not None:
        return _APPLE10_NAX_GDN_CACHE
    res = False
    try:
        from fast_shared.hw_check import probe_host_hardware, supports_apple10_nax

        res = bool(supports_apple10_nax(probe_host_hardware()))
    except Exception:
        res = False
    _APPLE10_NAX_GDN_CACHE = res
    return res


def _resolve_gdn_use_metal_kernel(
    *,
    b_sz: int,
    hv: int,
    use_kernel: bool,
    metal_capable: bool,
    apple10_nax: bool | None = None,
    context: str = "gdn_delta_update",
) -> bool:
    """Guard Apple10 GPU pure-MLX GDN fallback when `N = B * Hv > 32` (`fs-qwk2`).

    On Base M5 (`Apple10`), MLX GPU FP32 fallback drifts up to `~6.16e-3` for `N > 32` vs
    `~1.19e-7` for the fused Metal `GdnDecodeShared` kernel. When running on Apple10 GPU
    with `N > 32`, force the fused Metal kernel if eligible or fail closed instead of
    silently taking the drifting GPU fallback.
    """
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
        is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
        n_rows = int(b_sz) * int(hv)
        if is_nax and n_rows > _APPLE10_GDN_FALLBACK_MAX_N:
            if metal_capable:
                return True
            raise RuntimeError(
                f"{context}: Apple10 GPU pure-MLX GDN fallback is blocked for "
                f"N=B*Hv={n_rows} > {_APPLE10_GDN_FALLBACK_MAX_N} (drifts ~6.16e-3 vs "
                "1.19e-7 fused Metal); require fused Metal kernel (Dk % 32 == 0) or run on CPU."
            )
    return bool(use_kernel and metal_capable)


def gdn_delta_update_slot_indexed(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    slot_ids: mx.array,
    *,
    codes_pool: mx.array | None = None,
    scales_pool: mx.array | None = None,
    ef_pool: mx.array | None = None,
    state_pool: mx.array | None = None,
    state_mode: str = "int8_blk32",
    apple10_nax: bool | None = None,
    use_kernel: bool = True,
    valid_lengths: mx.array | Sequence[int] | None = None,
    exact_order: bool = False,
    chunkwise_wy: bool | str = "auto",
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Zero-copy slot-indexed `GdnDecodeShared` reading `[slot_ids]` with Apple10 `B=1,T>1` native crossover."""
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_act, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)  # guard: allow-fp32
    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    blk32 = mode in GDN_BLK32_STATE_MODES
    ef4 = mode == "int8_ef4"

    v_lens: mx.array | None = None
    if valid_lengths is not None:
        v_lens = (
            valid_lengths.astype(mx.int32)
            if isinstance(valid_lengths, mx.array)
            else mx.array(valid_lengths, dtype=mx.int32)
        )
        if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_act:
            raise ValueError(f"valid_lengths must have shape ({b_act},), got {v_lens.shape}")

    if t_len == 0 or b_act == 0:
        return mx.zeros((b_act, t_len, hv, dv), dtype=in_dtype), _state_for_mode(b_act, hv, dv, dk, None, mode)

    def _slot_state() -> mx.array | tuple[mx.array, ...] | None:
        if codes_pool is not None and scales_pool is not None and (blk32 or state_pool is None):
            pools = (codes_pool, scales_pool) if ef_pool is None else (codes_pool, scales_pool, ef_pool)
            return tuple(mx.take(p, slot_idx, axis=0) for p in pools)
        if state_pool is not None:
            return mx.take(state_pool, slot_idx, axis=0)
        return None

    is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    if (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and g_f32.ndim == 3
        and (hv % hk) == 0
        and resolve_gdn_chunkwise_wy(
            chunkwise_wy,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=(v_lens is not None),
            dk=dk,
            dv=dv,
            batch_size=b_act,
            state_mode=mode,
            apple10_nax=is_nax,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            _slot_state(),
            state_mode=mode,
            use_kernel=True,
        )
    native_b1_tgt1 = bool(
        b_act == 1
        and t_len > 1
        and v_lens is None
        and not exact_order
        and is_nax
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and g_f32.ndim == 3
    )
    if native_b1_tgt1:
        st_sub_f32 = _state_for_mode(b_act, hv, dv, dk, _slot_state(), "fp32")
        y_nat, st_nat = mx.fast.gated_delta_update(
            q, k_in, v_in, g_f32, beta.astype(in_dtype), st_sub_f32
        )
        return y_nat.astype(in_dtype), _state_for_mode(b_act, hv, dv, dk, st_nat, mode)

    shape_metal_capable = (
        mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dk >= 32
        and (dk % 32) == 0
        and (hv % hk) == 0
        and g_f32.ndim == 3
    )
    pools_ready = (
        (codes_pool is not None and scales_pool is not None and (not ef4 or ef_pool is not None))
        if blk32
        else (state_pool is not None)
    )
    if use_kernel and shape_metal_capable:
        metal_ok = True
    else:
        metal_ok = _resolve_gdn_use_metal_kernel(
            b_sz=b_act,
            hv=hv,
            use_kernel=use_kernel,
            metal_capable=bool(shape_metal_capable and pools_ready),
            apple10_nax=is_nax,
            context="gdn_delta_update_slot_indexed",
        )
    if not metal_ok:
        orig_state = _slot_state()
        t_mask = None if v_lens is None else (mx.arange(t_len, dtype=mx.int32)[None, :] < v_lens[:, None])
        y_fb, st_fb = gated_delta_update_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            orig_state,
            t_mask,
            state_mode=mode,
        )
        if v_lens is not None and orig_state is not None:
            nz = (v_lens > 0)[:, None, None, None]
            if isinstance(st_fb, tuple) and isinstance(orig_state, tuple) and len(st_fb) == len(orig_state):
                st_fb = tuple(mx.where(nz, new_p, old_p) for new_p, old_p in zip(st_fb, orig_state))
            elif not isinstance(st_fb, tuple) and not isinstance(orig_state, tuple):
                st_fb = mx.where(nz, st_fb, orig_state.astype(st_fb.dtype))
        return y_fb, st_fb

    tile_rows = _select_tile_rows(t_len, dk, in_dtype)
    t_arr = _get_t_len_arr(t_len)
    masked = v_lens is not None

    if blk32:
        if codes_pool is None or scales_pool is None or (ef4 and ef_pool is None):
            raise ValueError(f"codes_pool, scales_pool{' and ef_pool' if ef4 else ''} are required for {mode} slot update")
        pools = [codes_pool, scales_pool] + ([ef_pool] if ef4 else [])
        kern = _get_gdn_slot_kernel(state="i8_ef4" if ef4 else "i8", masked=masked)
        inputs: list[Any] = [q, k_in, v_in, g_f32, beta, *pools, slot_idx, t_arr]
        if v_lens is not None:
            inputs.append(v_lens)
        outs = kern(
            inputs=inputs,
            template=[
                ("InT", in_dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_ROWS", tile_rows),
                ("TG_DV", 16),
            ],
            grid=(128, (dv + 15) // 16, b_act * hv),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_act, t_len, hv, dv)] + [(b_act, *p.shape[1:]) for p in pools],
            output_dtypes=[in_dtype] + [p.dtype for p in pools],
        )
        return outs[0], tuple(outs[1:])

    if state_pool is None:
        raise ValueError(f"state_pool is required for {mode!r} slot update")
    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state_pool.dtype != st_dt:
        state_pool = state_pool.astype(st_dt)
    kern = _get_gdn_slot_kernel(state="dense", masked=masked, exact_order=bool(exact_order and dk == 128))
    dense_inputs: list[Any] = [q, k_in, v_in, g_f32, beta, state_pool, slot_idx, t_arr]
    if v_lens is not None:
        dense_inputs.append(v_lens)
    y_out, st_out = kern(  # guard: allow-fp32
        inputs=dense_inputs,
        template=[
            ("InT", in_dtype),
            ("StT", st_dt),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("TILE_ROWS", tile_rows),
            ("TG_DV", 16),
        ],
        grid=(128, (dv + 15) // 16, b_act * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_act, t_len, hv, dv), (b_act, hv, dv, dk)],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, st_out


def gdn_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    mask: mx.array | None = None,
    *,
    state_mode: str = "fp32",
    use_kernel: bool = True,
    exact_order: bool = False,
    apple10_nax: bool | None = None,
    chunkwise_wy: bool | str = "auto",
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Run GatedDeltaNet recurrence via `GdnDecodeShared` (`FP32` `g`; `FP32`/`BF16`/block-32 state) or fallback."""
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)

    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )

    is_seg = mask is not None
    ef4 = mode == "int8_ef4"
    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    if (
        use_kernel
        and on_gpu
        and g_f32.ndim == 3
        and (hv % hk) == 0
        and resolve_gdn_chunkwise_wy(
            chunkwise_wy,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=is_seg,
            dk=dk,
            dv=dv,
            batch_size=b_sz,
            state_mode=mode,
            apple10_nax=apple10_nax,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            state,
            state_mode=mode,
            use_kernel=True,
        )
    if on_gpu:
        if mode in GDN_BLK32_STATE_MODES:
            kern = _GDN_DECODE_SHARED[(is_seg, "i8_ef4" if ef4 else "i8")]
        else:
            kern = (
                _gdn_exact_decode_kernel(is_seg)
                if exact_order and dk == 128
                else _GDN_DECODE_SHARED[(is_seg, "dense")]
            )
    else:
        kern = None

    metal_capable = (
        on_gpu
        and dk >= 32
        and (dk % 32 == 0)
        and (hv % hk == 0)
        and g_f32.ndim == 3
        and kern is not None
    )
    metal_ok = _resolve_gdn_use_metal_kernel(
        b_sz=b_sz,
        hv=hv,
        use_kernel=use_kernel,
        metal_capable=metal_capable,
        apple10_nax=apple10_nax,
        context="gdn_delta_update",
    )
    if not metal_ok:
        return gated_delta_update_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            state,
            mask,
            state_mode=mode,
        )

    tile_rows = _select_tile_rows(t_len, dk, in_dtype)
    t_arr = _get_t_len_arr(t_len)

    if mode in GDN_BLK32_STATE_MODES:
        assert kern is not None
        state_in = _blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4)
        inputs: list[Any] = [q, k_in, v_in, g_f32, beta, *state_in, t_arr]
        if is_seg and mask is not None:
            inputs.append(mask.astype(mx.uint8))
        outs = kern(
            inputs=inputs,
            template=[
                ("InT", in_dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_ROWS", tile_rows),
                ("TG_DV", 16),
            ],
            grid=(128, (dv + 15) // 16, b_sz * hv),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_sz, t_len, hv, dv)] + [a.shape for a in state_in],
            output_dtypes=[in_dtype] + [a.dtype for a in state_in],
        )
        return outs[0], tuple(outs[1:])

    assert kern is not None
    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state is None:
        state_in = mx.zeros((b_sz, hv, dv, dk), dtype=st_dt)
    elif isinstance(state, tuple):
        state_in = dequantize_gdn_state(state, dtype=st_dt)
    else:
        state_in = state if state.dtype == st_dt else state.astype(st_dt)

    dense_inputs: list[Any] = [q, k_in, v_in, g_f32, beta, state_in, t_arr]
    if is_seg and mask is not None:
        dense_inputs.append(mask.astype(mx.uint8))
    tpl_key = (in_dtype, st_dt, dk, dv, hk, hv, tile_rows)
    tpl = _DENSE_GDN_TEMPLATE_CACHE.get(tpl_key)
    if tpl is None:
        tpl = [
            ("InT", in_dtype),
            ("StT", st_dt),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("TILE_ROWS", tile_rows),
            ("TG_DV", 16),
        ]
        if len(_DENSE_GDN_TEMPLATE_CACHE) < 128:
            _DENSE_GDN_TEMPLATE_CACHE[tpl_key] = tpl
    y_out, state_out = kern(  # guard: allow-fp32
        inputs=dense_inputs,
        template=tpl,
        grid=(128, (dv + 15) // 16, b_sz * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), state_in.shape],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, state_out


from collections.abc import Sequence

_TREE_WY_MAX_N: int = 32
_TREE_WY_MAX_RING: int = 64
_TREE_WY_LOG_G_FLOOR: float = 1e-30
_CHAIN_PARENT_CACHE: dict[tuple[int, int], mx.array] = {}
_FULL_RING_LENS_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_chain_parent_ids(b_sz: int, n_len: int) -> mx.array:
    key = (int(b_sz), int(n_len))
    arr = _CHAIN_PARENT_CACHE.get(key)
    if arr is None:
        base = mx.arange(-1, key[1] - 1, dtype=mx.int32)
        arr = mx.contiguous(mx.broadcast_to(base[None, :], key))
        if len(_CHAIN_PARENT_CACHE) < 128:
            _CHAIN_PARENT_CACHE[key] = arr
    return arr


def _get_full_ring_lens(b_sz: int, length: int) -> mx.array:
    key = (int(b_sz), int(length))
    arr = _FULL_RING_LENS_CACHE.get(key)
    if arr is None:
        arr = mx.full((key[0],), key[1], dtype=mx.int32)
        if len(_FULL_RING_LENS_CACHE) < 128:
            _FULL_RING_LENS_CACHE[key] = arr
    return arr


def _validate_dfs_parent_rows(rows: list[list[int]], n_len: int) -> None:
    for b_idx, row in enumerate(rows):
        for t in range(n_len):
            pt = int(row[t])
            if pt < -1 or pt >= t:
                raise ValueError(
                    f"parent_ids[{b_idx}, {t}]={pt} violates DFS pre-order (-1 <= parent < t)"
                )


def _normalize_tree_parent_ids(
    parent_ids: mx.array | Sequence[int] | np.ndarray | None,
    b_sz: int,
    n_len: int,
) -> mx.array:
    if parent_ids is None:
        return _get_chain_parent_ids(b_sz, n_len)
    if isinstance(parent_ids, mx.array):
        p = parent_ids if parent_ids.dtype == mx.int32 else parent_ids.astype(mx.int32)
        if p.ndim == 1:
            if int(p.shape[0]) != n_len:
                raise ValueError(f"parent_ids shape {p.shape} does not match N={n_len}")
            p_2d = mx.contiguous(mx.broadcast_to(p[None, :], (b_sz, n_len)))
        elif p.ndim == 2:
            if int(p.shape[1]) != n_len or int(p.shape[0]) not in (1, b_sz):
                raise ValueError(f"parent_ids shape {p.shape} incompatible with (B={b_sz}, N={n_len})")
            p_2d = mx.contiguous(mx.broadcast_to(p, (b_sz, n_len))) if int(p.shape[0]) != b_sz else mx.contiguous(p)
        else:
            raise ValueError(f"parent_ids must be 1D or 2D, got ndim={p.ndim}")
        if mx.default_device().type == mx.DeviceType.cpu:
            _validate_dfs_parent_rows(p_2d.tolist(), n_len)  # guard: allow-sync
        return p_2d

    p_np = np.asarray(parent_ids, dtype=np.int32)
    if p_np.ndim == 1:
        if int(p_np.shape[0]) != n_len:
            raise ValueError(f"parent_ids shape {p_np.shape} does not match N={n_len}")
        p_np = np.broadcast_to(p_np[None, :], (b_sz, n_len))
    elif p_np.ndim == 2:
        if int(p_np.shape[1]) != n_len or int(p_np.shape[0]) not in (1, b_sz):
            raise ValueError(f"parent_ids shape {p_np.shape} incompatible with (B={b_sz}, N={n_len})")
        if int(p_np.shape[0]) != b_sz:
            p_np = np.broadcast_to(p_np, (b_sz, n_len))
    else:
        raise ValueError(f"parent_ids must be 1D or 2D, got ndim={p_np.ndim}")
    _validate_dfs_parent_rows(p_np.tolist(), n_len)
    return mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)


def _select_tree_wy_max_n(n_len: int) -> int:
    if n_len <= 4:
        return 4
    if n_len <= 8:
        return 8
    if n_len <= 16:
        return 16
    return 32


@lru_cache(maxsize=24)
def _get_gdn_tree_wy_verify_kernel(*, state: str, has_state: bool, has_ring: bool):
    """Build single-launch read-only Forward Tree-WY Metal kernel (`path_log_sum`, zero S_0 writes)."""
    if not mx.metal.is_available():
        return None

    if has_state:
        state_load_block, _, state_inputs, _ = _gdn_state_io(
            state, suffix="_in", row="size_t(n)"
        )
    else:
        state_load_block = """
        #pragma unroll
        for (int pb = 0; pb < kQuads; ++pb) {
          st[pb] = float4(0.0f);
        }
        """
        state_inputs = []

    input_names = ["q", "k", "v", "g", "beta", "parent_ids", *state_inputs]
    if has_ring:
        input_names.extend(["ring_k", "ring_v_tilde", "ring_log_g", "ring_lens", "M_cap_arr"])
    input_names.append("N_arr")
    output_names = ["y", "v_tilde"]

    ring_decls = (
        """
        threadgroup float sh_ring_g2e[64];
        threadgroup float sh_ring_root_decay;
        threadgroup float sh_rk[Dk];
        threadgroup float sh_dot_k[MAX_N];
        threadgroup float sh_dot_q[MAX_N];
        """
        if has_ring
        else ""
    )

    ring_decay_block = (
        """
        int M_cap = int(M_cap_arr[0]);
        int m_ring = min(max(int(ring_lens[b_idx]), 0), min(M_cap, 64));
        if (tid == 0) {
          float acc_l = 0.0f;
          for (int r = m_ring - 1; r >= 0; --r) {
            sh_ring_g2e[r] = metal::exp(acc_l);
            acc_l += ring_log_g[(size_t(b_idx) * size_t(M_cap) + size_t(r)) * Hv + hv_idx];
          }
          sh_ring_root_decay = metal::exp(acc_l);
        }
        """
        if has_ring
        else ""
    )

    gamma_s0_expr = "sh_gamma_root[tid] * sh_ring_root_decay" if has_ring else "sh_gamma_root[tid]"

    s0_proj_block = (
        """
        for (int t = 0; t < N; ++t) {
          const threadgroup InT* kt_ptr = sh_k + t * Dk;
          const threadgroup InT* qt_ptr = sh_q + t * Dk;
          float4 sk4 = float4(0.0f);
          float4 sq4 = float4(0.0f);
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            float4 kv = float4(
                static_cast<float>(kt_ptr[d0 + 0]),
                static_cast<float>(kt_ptr[d0 + 1]),
                static_cast<float>(kt_ptr[d0 + 2]),
                static_cast<float>(kt_ptr[d0 + 3]));
            float4 qv = float4(
                static_cast<float>(qt_ptr[d0 + 0]),
                static_cast<float>(qt_ptr[d0 + 1]),
                static_cast<float>(qt_ptr[d0 + 2]),
                static_cast<float>(qt_ptr[d0 + 3]));
            sk4 += st[pb] * kv;
            sq4 += st[pb] * qv;
          }
          float sk = (sk4.x + sk4.y) + (sk4.z + sk4.w);
          sk += simd_shuffle_xor(sk, 1);
          sk += simd_shuffle_xor(sk, 2);
          sk += simd_shuffle_xor(sk, 4);
          float sq = (sq4.x + sq4.y) + (sq4.z + sq4.w);
          sq += simd_shuffle_xor(sq, 1);
          sq += simd_shuffle_xor(sq, 2);
          sq += simd_shuffle_xor(sq, 4);
          if (lane_in_row == 0) {
            float gs0 = sh_gamma_s0[t];
            sh_vt[ldv * MAX_N + t] = gs0 * sk;
            sh_out[ldv * MAX_N + t] = gs0 * sq;
          }
        }
        """
        if has_state
        else """
        if (lane_in_row == 0) {
          for (int t = 0; t < N; ++t) {
            sh_vt[ldv * MAX_N + t] = 0.0f;
            sh_out[ldv * MAX_N + t] = 0.0f;
          }
        }
        """
    )

    ring_accum_block = (
        """
        if (m_ring > 0) {
          auto rk_base = ring_k + (size_t(b_idx) * size_t(M_cap) * Hk + hk_idx) * Dk;
          auto rv_base = ring_v_tilde + (size_t(b_idx) * size_t(M_cap) * Hv + hv_idx) * Dv;
          for (int r = 0; r < m_ring; ++r) {
            for (int d = int(tid); d < Dk; d += kThreads) {
              sh_rk[d] = static_cast<float>(rk_base[size_t(r) * size_t(total_qk_stride) + d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int t_base = 0; t_base < N; t_base += 16) {
              int t = t_base + ldv;
              bool active = (t < N);
              float dk_s = 0.0f;
              float dq_s = 0.0f;
              if (active) {
                const threadgroup InT* kt_ptr = sh_k + t * Dk;
                const threadgroup InT* qt_ptr = sh_q + t * Dk;
                float4 dk4 = float4(0.0f);
                float4 dq4 = float4(0.0f);
                #pragma unroll
                for (int pb = 0; pb < kQuads; ++pb) {
                  int d0 = pb * 32 + int(lane_in_row) * 4;
                  float4 rk4 = float4(sh_rk[d0 + 0], sh_rk[d0 + 1], sh_rk[d0 + 2], sh_rk[d0 + 3]);
                  float4 kv = float4(
                      static_cast<float>(kt_ptr[d0 + 0]),
                      static_cast<float>(kt_ptr[d0 + 1]),
                      static_cast<float>(kt_ptr[d0 + 2]),
                      static_cast<float>(kt_ptr[d0 + 3]));
                  float4 qv = float4(
                      static_cast<float>(qt_ptr[d0 + 0]),
                      static_cast<float>(qt_ptr[d0 + 1]),
                      static_cast<float>(qt_ptr[d0 + 2]),
                      static_cast<float>(qt_ptr[d0 + 3]));
                  dk4 += kv * rk4;
                  dq4 += qv * rk4;
                }
                dk_s = (dk4.x + dk4.y) + (dk4.z + dk4.w);
                dq_s = (dq4.x + dq4.y) + (dq4.z + dq4.w);
              }
              dk_s += simd_shuffle_xor(dk_s, 1);
              dk_s += simd_shuffle_xor(dk_s, 2);
              dk_s += simd_shuffle_xor(dk_s, 4);
              dq_s += simd_shuffle_xor(dq_s, 1);
              dq_s += simd_shuffle_xor(dq_s, 2);
              dq_s += simd_shuffle_xor(dq_s, 4);
              if (active && lane_in_row == 0) {
                sh_dot_k[t] = dk_s;
                sh_dot_q[t] = dq_s;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane_in_row == 0 && rdv < Dv) {
              float rv = rv_base[size_t(r) * size_t(total_vy_stride) + rdv];
              float g2e_rv = sh_ring_g2e[r] * rv;
              for (int t = 0; t < N; ++t) {
                float sc = sh_gamma_root[t] * g2e_rv;
                sh_vt[ldv * MAX_N + t] += sh_dot_k[t] * sc;
                sh_out[ldv * MAX_N + t] += sh_dot_q[t] * sc;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
        """
        if has_ring
        else ""
    )

    kname = (
        f"fast_gdn_tree_wy_verify{_STATE_KERNEL_SUFFIX[state]}"
        f"{'_st' if has_state else '_nost'}"
        f"{'_ring' if has_ring else ''}"
    )

    source = f"""
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int N = int(N_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        threadgroup InT sh_q[MAX_N * Dk];
        threadgroup InT sh_k[MAX_N * Dk];
        threadgroup float sh_gamma_pair[MAX_N * MAX_N];
        threadgroup float sh_A[MAX_N * MAX_N];
        threadgroup float sh_vt[TG_DV * MAX_N];
        threadgroup float sh_out[TG_DV * MAX_N];
        threadgroup int sh_parent[MAX_N];
        threadgroup uint sh_anc_mask[MAX_N];
        threadgroup float sh_log_g[MAX_N];
        threadgroup float sh_l_root[MAX_N];
        threadgroup float sh_gamma_root[MAX_N];
        threadgroup float sh_gamma_s0[MAX_N];
        threadgroup float sh_beta[MAX_N];
        {ring_decls}

        auto q_base = q + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto vt_base = v_tilde + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto g_base = g + size_t(b_idx) * size_t(N) * Hv + hv_idx;
        static_assert(sizeof(*g_base) == sizeof(float), "g must stay FP32 float");
        auto b_base = beta + size_t(b_idx) * size_t(N) * Hv + hv_idx;
        auto p_base = parent_ids + size_t(b_idx) * size_t(N);

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        constexpr int kQkVecs = Dk / 4;

        float4 st[kQuads];
        {state_load_block}

        int total_qk4 = N * kQkVecs;
        for (int idx4 = int(tid); idx4 < total_qk4; idx4 += kThreads) {{
          int r = idx4 / kQkVecs;
          int d = (idx4 - r * kQkVecs) * 4;
          size_t src_off = size_t(r) * size_t(total_qk_stride) + d;
          int dst_off = r * Dk + d;
          sh_q[dst_off + 0] = q_base[src_off + 0];
          sh_q[dst_off + 1] = q_base[src_off + 1];
          sh_q[dst_off + 2] = q_base[src_off + 2];
          sh_q[dst_off + 3] = q_base[src_off + 3];
          sh_k[dst_off + 0] = k_base[src_off + 0];
          sh_k[dst_off + 1] = k_base[src_off + 1];
          sh_k[dst_off + 2] = k_base[src_off + 2];
          sh_k[dst_off + 3] = k_base[src_off + 3];
        }}
        if (int(tid) < N) {{
          sh_parent[tid] = int(p_base[tid]);
          sh_log_g[tid] = metal::log(max(g_base[size_t(tid) * Hv], 1e-30f));
          sh_beta[tid] = static_cast<float>(b_base[size_t(tid) * Hv]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {{
          for (int t = 0; t < N; ++t) {{
            int pt = sh_parent[t];
            if (pt < -1 || pt >= t) {{
              pt = -1;
              sh_parent[t] = -1;
            }}
            if (pt < 0) {{
              sh_anc_mask[t] = (1u << uint(t));
              sh_l_root[t] = sh_log_g[t];
            }} else {{
              sh_anc_mask[t] = sh_anc_mask[pt] | (1u << uint(t));
              sh_l_root[t] = sh_l_root[pt] + sh_log_g[t];
            }}
            sh_gamma_root[t] = metal::exp(sh_l_root[t]);
          }}
        }}
        {ring_decay_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < N) {{
          sh_gamma_s0[tid] = {gamma_s0_expr};
        }}
        int total_pairs = N * N;
        for (int idx = int(tid); idx < total_pairs; idx += kThreads) {{
          int t = idx / N;
          int i = idx - t * N;
          if (t == i) {{
            sh_gamma_pair[t * MAX_N + i] = 1.0f;
          }} else if (i < t && ((sh_anc_mask[t] & (1u << uint(i))) != 0u)) {{
            float acc = 0.0f;
            int cur = t;
            while (cur != i && cur >= 0) {{
              acc += sh_log_g[cur];
              cur = sh_parent[cur];
            }}
            sh_gamma_pair[t * MAX_N + i] = metal::exp(acc);
          }} else {{
            sh_gamma_pair[t * MAX_N + i] = 0.0f;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {s0_proj_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {ring_accum_block}

        for (int base = 0; base < total_pairs; base += 16) {{
          int pair_idx = base + ldv;
          int t = (pair_idx < total_pairs) ? (pair_idx / N) : 0;
          int i = (pair_idx < total_pairs) ? (pair_idx - t * N) : 0;
          bool active = (pair_idx < total_pairs) && (i < t) && ((sh_anc_mask[t] & (1u << uint(i))) != 0u);
          float ds = 0.0f;
          if (active) {{
            const threadgroup InT* kt_ptr = sh_k + t * Dk;
            const threadgroup InT* ki_ptr = sh_k + i * Dk;
            float4 d4 = float4(0.0f);
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = pb * 32 + int(lane_in_row) * 4;
              float4 a4 = float4(
                  static_cast<float>(kt_ptr[d0 + 0]),
                  static_cast<float>(kt_ptr[d0 + 1]),
                  static_cast<float>(kt_ptr[d0 + 2]),
                  static_cast<float>(kt_ptr[d0 + 3]));
              float4 b4 = float4(
                  static_cast<float>(ki_ptr[d0 + 0]),
                  static_cast<float>(ki_ptr[d0 + 1]),
                  static_cast<float>(ki_ptr[d0 + 2]),
                  static_cast<float>(ki_ptr[d0 + 3]));
              d4 += a4 * b4;
            }}
            ds = (d4.x + d4.y) + (d4.z + d4.w);
          }}
          ds += simd_shuffle_xor(ds, 1);
          ds += simd_shuffle_xor(ds, 2);
          ds += simd_shuffle_xor(ds, 4);
          if (active && lane_in_row == 0) {{
            sh_A[t * MAX_N + i] = sh_beta[t] * sh_gamma_pair[t * MAX_N + i] * ds;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane_in_row == 0 && rdv < Dv) {{
          for (int t = 0; t < N; ++t) {{
            float v_t = static_cast<float>(v_base[size_t(t) * size_t(total_vy_stride) + rdv]);
            float rhs = sh_beta[t] * (v_t - sh_vt[ldv * MAX_N + t]);
            uint mask = sh_anc_mask[t] & ~(1u << uint(t));
            float corr = 0.0f;
            while (mask != 0u) {{
              int i = int(metal::ctz(mask));
              mask &= (mask - 1u);
              corr += sh_A[t * MAX_N + i] * sh_vt[ldv * MAX_N + i];
            }}
            float vt = rhs - corr;
            sh_vt[ldv * MAX_N + t] = vt;
            vt_base[size_t(t) * size_t(total_vy_stride) + rdv] = vt;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int base = 0; base < total_pairs; base += 16) {{
          int pair_idx = base + ldv;
          int t = (pair_idx < total_pairs) ? (pair_idx / N) : 0;
          int i = (pair_idx < total_pairs) ? (pair_idx - t * N) : 0;
          bool active = (pair_idx < total_pairs) && (i <= t) && ((sh_anc_mask[t] & (1u << uint(i))) != 0u);
          float ds = 0.0f;
          if (active) {{
            const threadgroup InT* qt_ptr = sh_q + t * Dk;
            const threadgroup InT* ki_ptr = sh_k + i * Dk;
            float4 d4 = float4(0.0f);
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = pb * 32 + int(lane_in_row) * 4;
              float4 a4 = float4(
                  static_cast<float>(qt_ptr[d0 + 0]),
                  static_cast<float>(qt_ptr[d0 + 1]),
                  static_cast<float>(qt_ptr[d0 + 2]),
                  static_cast<float>(qt_ptr[d0 + 3]));
              float4 b4 = float4(
                  static_cast<float>(ki_ptr[d0 + 0]),
                  static_cast<float>(ki_ptr[d0 + 1]),
                  static_cast<float>(ki_ptr[d0 + 2]),
                  static_cast<float>(ki_ptr[d0 + 3]));
              d4 += a4 * b4;
            }}
            ds = (d4.x + d4.y) + (d4.z + d4.w);
          }}
          ds += simd_shuffle_xor(ds, 1);
          ds += simd_shuffle_xor(ds, 2);
          ds += simd_shuffle_xor(ds, 4);
          if (active && lane_in_row == 0) {{
            sh_A[t * MAX_N + i] = sh_gamma_pair[t * MAX_N + i] * ds;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane_in_row == 0 && rdv < Dv) {{
          for (int t = 0; t < N; ++t) {{
            float out_val = sh_out[ldv * MAX_N + t];
            uint mask = sh_anc_mask[t];
            while (mask != 0u) {{
              int i = int(metal::ctz(mask));
              mask &= (mask - 1u);
              out_val += sh_A[t * MAX_N + i] * sh_vt[ldv * MAX_N + i];
            }}
            y_base[size_t(t) * size_t(total_vy_stride) + rdv] = static_cast<InT>(out_val);
          }}
        }}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
    )


@lru_cache(maxsize=12)
def _get_gdn_replay_flush_kernel(*, state: str, has_state: bool):
    """Build single-launch rank-L ReplaySSM FP32 flush kernel (`path_log_sum` suffix decay)."""
    if not mx.metal.is_available():
        return None

    state_load_block, state_store_block, state_inputs, state_outputs = _gdn_state_io(
        state, suffix="_in", row="size_t(n)"
    )
    if not has_state:
        state_load_block = """
        #pragma unroll
        for (int pb = 0; pb < kQuads; ++pb) {
          st[pb] = float4(0.0f);
        }
        """
        state_inputs = []

    input_names = ["k_ring", "v_tilde_ring", "log_g_ring", *state_inputs, "valid_lens", "L_arr"]
    kname = f"fast_gdn_replay_ssm_flush{_STATE_KERNEL_SUFFIX[state]}{'_st' if has_state else '_nost'}"

    if has_state:
        if state == "dense":
            zero_len_copy_block = """
        if (Lb == 0) {
          if (rdv < Dv) {
            auto rs = state_in + (size_t(n) * Dv + rdv) * Dk;
            auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {
              int d0 = pb * 32 + int(lane_in_row) * 4;
              ws[d0 + 0] = rs[d0 + 0];
              ws[d0 + 1] = rs[d0 + 1];
              ws[d0 + 2] = rs[d0 + 2];
              ws[d0 + 3] = rs[d0 + 3];
            }
          }
          return;
        }
        """
        else:
            ef4_copy_ptrs = (
                "\n            auto re = state_ef_in + (size_t(n) * Dv + rdv) * (kQuads * 8);"
                "\n            auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);"
                if state == "i8_ef4"
                else ""
            )
            ef4_copy_stmt = (
                "\n              we[pb * 8 + int(lane_in_row)] = re[pb * 8 + int(lane_in_row)];"
                if state == "i8_ef4"
                else ""
            )
            zero_len_copy_block = f"""
        if (Lb == 0) {{
          if (rdv < Dv) {{
            auto rc = state_codes_in + (size_t(n) * Dv + rdv) * Dk;
            auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
            auto rs = state_scales_in + (size_t(n) * Dv + rdv) * kQuads;
            auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;{ef4_copy_ptrs}
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = pb * 32 + int(lane_in_row) * 4;
              wc[d0 + 0] = rc[d0 + 0];
              wc[d0 + 1] = rc[d0 + 1];
              wc[d0 + 2] = rc[d0 + 2];
              wc[d0 + 3] = rc[d0 + 3];
              if (lane_in_row == 0) {{
                ws[pb] = rs[pb];
              }}{ef4_copy_stmt}
            }}
          }}
          return;
        }}
        """
    else:
        zero_len_copy_block = ""

    source = f"""
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int L = int(L_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        int dv_tile_base = int(row_tile) * TG_DV;
        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        constexpr int kQkVecs = Dk / 4;

        int Lb = min(max(int(valid_lens[b_idx]), 0), L);
        {zero_len_copy_block}

        threadgroup InT sh_k[TILE_R * Dk];
        threadgroup float sh_v[TILE_R * TG_DV];
        threadgroup float sh_g2e[TILE_R];
        threadgroup float sh_suffix_acc;

        auto k_base = k_ring + (size_t(b_idx) * size_t(L) * Hk + hk_idx) * Dk;
        auto rv_base = v_tilde_ring + (size_t(b_idx) * size_t(L) * Hv + hv_idx) * Dv;
        auto lg_base = log_g_ring + size_t(b_idx) * size_t(L) * Hv + hv_idx;

        float4 st[kQuads];
        {state_load_block}

        if (Lb > 0) {{
          if (tid == 0) {{
            sh_suffix_acc = 0.0f;
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float4 upd[kQuads];
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            upd[pb] = float4(0.0f);
          }}
          for (int r_end = Lb; r_end > 0; r_end -= TILE_R) {{
            int r_start = max(0, r_end - TILE_R);
            int tile_len = r_end - r_start;
            if (tid == 0) {{
              float acc_l = sh_suffix_acc;
              for (int r = r_end - 1; r >= r_start; --r) {{
                sh_g2e[r - r_start] = metal::exp(acc_l);
                acc_l += lg_base[size_t(r) * Hv];
              }}
              sh_suffix_acc = acc_l;
            }}
            int total_k4 = tile_len * kQkVecs;
            for (int idx4 = int(tid); idx4 < total_k4; idx4 += kThreads) {{
              int tr = idx4 / kQkVecs;
              int d = (idx4 - tr * kQkVecs) * 4;
              size_t src_off = size_t(r_start + tr) * size_t(total_qk_stride) + d;
              int dst_off = tr * Dk + d;
              sh_k[dst_off + 0] = k_base[src_off + 0];
              sh_k[dst_off + 1] = k_base[src_off + 1];
              sh_k[dst_off + 2] = k_base[src_off + 2];
              sh_k[dst_off + 3] = k_base[src_off + 3];
            }}
            int total_v = tile_len * TG_DV;
            for (int idx = int(tid); idx < total_v; idx += kThreads) {{
              int tr = idx / TG_DV;
              int ldv_i = idx - tr * TG_DV;
              int grdv = dv_tile_base + ldv_i;
              sh_v[idx] = (grdv < Dv)
                  ? rv_base[size_t(r_start + tr) * size_t(total_vy_stride) + grdv]
                  : 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int tr = 0; tr < tile_len; ++tr) {{
              float vs = sh_v[tr * TG_DV + ldv] * sh_g2e[tr];
              const threadgroup InT* kr_ptr = sh_k + tr * Dk;
              #pragma unroll
              for (int pb = 0; pb < kQuads; ++pb) {{
                int d0 = pb * 32 + int(lane_in_row) * 4;
                float4 kv = float4(
                    static_cast<float>(kr_ptr[d0 + 0]),
                    static_cast<float>(kr_ptr[d0 + 1]),
                    static_cast<float>(kr_ptr[d0 + 2]),
                    static_cast<float>(kr_ptr[d0 + 3]));
                upd[pb] = metal::fma(kv, float4(vs), upd[pb]);
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
          float root_decay = metal::exp(sh_suffix_acc);
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            st[pb] = metal::fma(st[pb], float4(root_decay), upd[pb]);
          }}
        }}

        {state_store_block}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=kname,
        input_names=input_names,
        output_names=state_outputs,
        source=source,
    )


def _compute_ring_suffix_path_log_sum(
    log_g_ring: mx.array,
    ring_lengths: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Compute `(ring_root_decay [B, Hv], ring_gamma_to_end [B, Hv, M])` strictly via `path_log_sum`."""
    b_sz, m_len, hv = (int(d) for d in log_g_ring.shape)
    lg_f32 = log_g_ring if log_g_ring.dtype == mx.float32 else log_g_ring.astype(mx.float32)  # guard: allow-fp32
    if m_len == 0:
        return (
            mx.ones((b_sz, hv), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((b_sz, hv, 0), dtype=mx.float32),  # guard: allow-fp32
        )
    if ring_lengths is not None:
        r_idx = mx.arange(m_len, dtype=mx.int32)[None, :, None]
        valid = r_idx < ring_lengths[:, None, None]
        lg_eff = mx.where(valid, lg_f32, mx.zeros_like(lg_f32))
    else:
        lg_eff = lg_f32

    suffix_cols: list[mx.array] = [mx.zeros((b_sz, hv), dtype=mx.float32)] * m_len  # guard: allow-fp32
    acc_l = mx.zeros((b_sz, hv), dtype=mx.float32)  # guard: allow-fp32
    for r in range(m_len - 1, -1, -1):
        suffix_cols[r] = acc_l
        acc_l = acc_l + lg_eff[:, r, :]
    ring_root_decay = mx.exp(acc_l)
    ring_gamma_to_end = mx.exp(mx.stack(suffix_cols, axis=2))
    return ring_root_decay, ring_gamma_to_end


def _gdn_tree_wy_verify_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g_f32: mx.array,
    beta_f32: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    p_ids: mx.array,
    *,
    ring_k: mx.array | None = None,
    ring_v_tilde: mx.array | None = None,
    ring_log_g: mx.array | None = None,
    ring_lengths: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX vectorized Forward Tree-WY (`path_log_sum`, read-only `S_0`)."""
    b_sz, n_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype

    q_exp = mx.repeat(q, hv // hk, axis=2) if hv != hk else q
    k_exp = mx.repeat(k, hv // hk, axis=2) if hv != hk else k
    qf = mx.transpose(q_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dk]  # guard: allow-fp32
    kf = mx.transpose(k_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dk]  # guard: allow-fp32
    vf = mx.transpose(v.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dv]  # guard: allow-fp32
    bf = mx.transpose(beta_f32, (0, 2, 1))  # [B, Hv, N]
    floor_arr = mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)  # guard: allow-fp32
    log_g = mx.transpose(mx.log(mx.maximum(g_f32, floor_arr)), (0, 2, 1))  # [B, Hv, N]

    # Strict forward path_log_sum (ZERO prefix subtraction, ZERO backward division)
    neg_inf = mx.full((b_sz, hv, n_len), -1e9, dtype=mx.float32)  # guard: allow-fp32
    zeros_n = mx.zeros((b_sz, n_len), dtype=mx.bool_)
    zeros_hvn = mx.zeros((b_sz, hv, n_len), dtype=mx.float32)  # guard: allow-fp32
    node_range = mx.arange(n_len, dtype=mx.int32)[None, :]

    anc_rows: list[mx.array] = []
    strict_rows: list[mx.array] = []
    l_root_cols: list[mx.array] = []
    l_pair_rows: list[mx.array] = []

    for t in range(n_len):
        pt = p_ids[:, t]  # [B]
        is_root = (pt < 0) | (pt >= t)
        safe_pt = mx.clip(pt, 0, max(t - 1, 0))
        eye_t = node_range == t  # [1, N]
        lgt = log_g[:, :, t]  # [B, Hv]
        if t == 0:
            strict_row = zeros_n
            anc_row = mx.broadcast_to(eye_t, (b_sz, n_len))
            l_root_t = lgt
            l_pair_row = mx.where(eye_t[:, None, :], zeros_hvn, neg_inf)
        else:
            prev_anc = mx.stack(anc_rows, axis=1)  # [B, t, N]
            pt_anc = mx.take_along_axis(prev_anc, safe_pt[:, None, None], axis=1)[:, 0, :]
            strict_row = mx.where(is_root[:, None], zeros_n, pt_anc)
            anc_row = strict_row | eye_t

            prev_lr = mx.stack(l_root_cols, axis=2)  # [B, Hv, t]
            pt_lr = mx.take_along_axis(prev_lr, safe_pt[:, None, None], axis=2)[:, :, 0]
            l_root_t = mx.where(is_root[:, None], lgt, pt_lr + lgt)

            prev_lp = mx.stack(l_pair_rows, axis=1)  # [B, t, Hv, N]
            pt_lp = mx.take_along_axis(prev_lp, safe_pt[:, None, None, None], axis=1)[:, 0, :, :]
            cand_lp = pt_lp + lgt[:, :, None]
            l_pair_row = mx.where(
                eye_t[:, None, :],
                zeros_hvn,
                mx.where(strict_row[:, None, :], cand_lp, neg_inf),
            )
        anc_rows.append(anc_row)
        strict_rows.append(strict_row)
        l_root_cols.append(l_root_t)
        l_pair_rows.append(l_pair_row)

    anc_mask = mx.stack(anc_rows, axis=1)  # [B, N, N]
    strict_mask = mx.stack(strict_rows, axis=1)  # [B, N, N]
    gamma_root = mx.exp(mx.stack(l_root_cols, axis=2))  # [B, Hv, N]
    l_pair = mx.transpose(mx.stack(l_pair_rows, axis=1), (0, 2, 1, 3))  # [B, Hv, N, N]
    gamma_pair = mx.where(anc_mask[:, None, :, :], mx.exp(l_pair), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32

    has_ring = (
        ring_k is not None
        and ring_v_tilde is not None
        and ring_log_g is not None
        and int(ring_k.shape[1]) > 0
    )
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None
        ring_root_decay, ring_g2e = _compute_ring_suffix_path_log_sum(ring_log_g, ring_lengths)
        gamma_s0 = gamma_root * ring_root_decay[:, :, None]
    else:
        ring_g2e = None
        gamma_s0 = gamma_root

    if state is None:
        kv_base = mx.zeros((b_sz, hv, n_len, dv), dtype=mx.float32)  # guard: allow-fp32
        out_base = mx.zeros((b_sz, hv, n_len, dv), dtype=mx.float32)  # guard: allow-fp32
    else:
        if isinstance(state, tuple):
            s0_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
        else:
            s0_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32
        kq = mx.concatenate([kf, qf], axis=2)  # [B, Hv, 2N, Dk]
        s0_kq = mx.matmul(kq, mx.swapaxes(s0_f32, -1, -2))  # [B, Hv, 2N, Dv]
        s0_k, s0_q = mx.split(s0_kq, [n_len], axis=2)
        kv_base = gamma_s0[:, :, :, None] * s0_k
        out_base = gamma_s0[:, :, :, None] * s0_q

    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_g2e is not None
        m_len = int(ring_k.shape[1])
        rk_exp = mx.repeat(ring_k, hv // hk, axis=2) if hv != hk else ring_k
        rk_f = mx.transpose(rk_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, M, Dk]  # guard: allow-fp32
        rv_f = mx.transpose(ring_v_tilde.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, M, Dv]  # guard: allow-fp32
        if ring_lengths is not None:
            r_valid = mx.arange(m_len, dtype=mx.int32)[None, None, :, None] < ring_lengths[:, None, None, None]
            rv_f = mx.where(r_valid, rv_f, mx.zeros_like(rv_f))
        decay_nm = gamma_root[:, :, :, None] * ring_g2e[:, :, None, :]  # [B, Hv, N, M]
        rk_t = mx.swapaxes(rk_f, -1, -2)  # [B, Hv, Dk, M]
        ring_w_k = mx.matmul(kf, rk_t) * decay_nm
        ring_w_q = mx.matmul(qf, rk_t) * decay_nm
        kv_base = kv_base + mx.matmul(ring_w_k, rv_f)
        out_base = out_base + mx.matmul(ring_w_q, rv_f)

    rhs = bf[:, :, :, None] * (vf - kv_base)  # [B, Hv, N, Dv]

    kf_t = mx.swapaxes(kf, -1, -2)  # [B, Hv, Dk, N]
    kk = mx.matmul(kf, kf_t)  # [B, Hv, N, N]
    a_strict = bf[:, :, :, None] * mx.where(
        strict_mask[:, None, :, :],
        gamma_pair * kk,
        mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
    )

    vt_list: list[mx.array] = []
    for t in range(n_len):
        if t == 0:
            vt_t = rhs[:, :, 0, :]
        else:
            prev_vt = mx.stack(vt_list, axis=2)  # [B, Hv, t, Dv]
            corr = mx.matmul(a_strict[:, :, t : t + 1, :t], prev_vt)[:, :, 0, :]
            vt_t = rhs[:, :, t, :] - corr
        vt_list.append(vt_t)
    v_tilde_bhnd = mx.stack(vt_list, axis=2)  # [B, Hv, N, Dv]

    qk = mx.matmul(qf, kf_t)  # [B, Hv, N, N]
    m_mat = mx.where(
        anc_mask[:, None, :, :],
        gamma_pair * qk,
        mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
    )
    out_bhnd = out_base + mx.matmul(m_mat, v_tilde_bhnd)  # [B, Hv, N, Dv]

    y_out = mx.transpose(out_bhnd, (0, 2, 1, 3)).astype(in_dtype)
    v_tilde_out = mx.transpose(v_tilde_bhnd, (0, 2, 1, 3))
    return y_out, v_tilde_out


REPLAY_SSM_DEFAULT_WINDOW: int = 16
REPLAY_SSM_B16_MAX_WINDOW: int = 8


def resolve_replay_ssm_policy(
    *,
    b_slots: int,
    has_rollback: bool,
    window_size: int | None = None,
) -> tuple[bool, int]:
    """Gate ReplaySSM strictly to rollback/branching & RAM-constrained `B>=8` regimes (`fs-9sq4`).

    Returns `(enabled, replay_window)` where:
      - `enabled=False` on non-rollback active-commit paths (preserving 100% baseline B=1 / M5 throughput).
      - `replay_window` is capped at `W=8` for `b_slots >= 16` (`151-155 MiB` vs `3.75-30 GiB` clone state)
        and defaults to `W=16` for `b_slots < 16`.
    """
    bs = max(1, int(b_slots))
    cap_w = REPLAY_SSM_B16_MAX_WINDOW if bs >= 16 else REPLAY_SSM_DEFAULT_WINDOW
    eff_w = cap_w if window_size is None else min(max(1, int(window_size)), cap_w)
    return bool(has_rollback), eff_w


class ReplaySsmRingBuffer:
    """Compact ReplaySSM deferred FP32 delta ring (`Hk` native-dtype `k` + FP32 `v_tilde` & `log_g`).

    Verification stays read-only against base state `S_0` + buffered ring entries; rollback is a
    zero-cost pointer discard; state mutation & quantization happen only at flush boundaries.
    """

    def __init__(
        self,
        *,
        window_size: int = 16,
        k_dtype: mx.Dtype | None = None,
        exact_order: bool = False,
    ) -> None:
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer reassociates FP32 sums and requires exact_order=False"
            )
        if int(window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size: int = int(window_size)
        self.k_dtype: mx.Dtype | None = k_dtype
        self._k_chunks: list[mx.array] = []
        self._vt_chunks: list[mx.array] = []
        self._lg_chunks: list[mx.array] = []
        self._length: int = 0
        self._slot_lengths: list[int] | None = None
        self._cached_packed: tuple[mx.array, mx.array, mx.array] | None = None
        self.total_appended_tokens: int = 0
        self.total_flushes: int = 0
        self.total_rollbacks: int = 0

    @property
    def slot_lengths(self) -> tuple[int, ...] | None:
        return None if self._slot_lengths is None else tuple(self._slot_lengths)

    def ring_lengths_mx(self) -> mx.array | None:
        """Return `(B,)` int32 per-slot ring lengths when ragged, or `None` when uniform."""
        if self._length == 0 or self._slot_lengths is None:
            return None
        if all(l == self._length for l in self._slot_lengths):
            return None
        return mx.array(self._slot_lengths, dtype=mx.int32)

    @property
    def length(self) -> int:
        return self._length

    def __len__(self) -> int:
        return self._length

    @property
    def has_pending(self) -> bool:
        return self._length > 0

    @property
    def should_flush(self) -> bool:
        return self._length >= self.window_size

    @property
    def nbytes(self) -> int:
        if self._length == 0:
            return 0
        if self._cached_packed is not None:
            return sum(int(a.nbytes) for a in self._cached_packed)
        return (
            sum(int(a.nbytes) for a in self._k_chunks)
            + sum(int(a.nbytes) for a in self._vt_chunks)
            + sum(int(a.nbytes) for a in self._lg_chunks)
        )

    def append(
        self,
        k: mx.array,
        v_tilde: mx.array,
        *,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
    ) -> int:
        """Append accepted `(k [B, a, Hk, Dk], v_tilde [B, a, Hv, Dv], log_g/g [B, a, Hv])`."""
        if log_g is None:
            if g is None:
                raise ValueError("ReplaySsmRingBuffer.append requires either `log_g` or `g`")
            g_arr = mx.squeeze(g, axis=-1) if g.ndim == 4 and int(g.shape[-1]) == 1 else g
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_raw = mx.squeeze(log_g, axis=-1) if log_g.ndim == 4 and int(log_g.shape[-1]) == 1 else log_g
            lg_arr = lg_raw if lg_raw.dtype == mx.float32 else lg_raw.astype(mx.float32)  # guard: allow-fp32

        if k.ndim != 4 or v_tilde.ndim != 4 or lg_arr.ndim != 3:
            raise ValueError(
                f"Expected k [B,a,Hk,Dk], v_tilde [B,a,Hv,Dv], log_g [B,a,Hv]; "
                f"got {k.shape}, {v_tilde.shape}, {lg_arr.shape}"
            )
        b_k, a_len, hk, _ = (int(d) for d in k.shape)
        b_v, a_v, hv, _ = (int(d) for d in v_tilde.shape)
        if b_k != b_v or a_len != a_v or int(lg_arr.shape[0]) != b_k or int(lg_arr.shape[1]) != a_len or int(lg_arr.shape[2]) != hv:
            raise ValueError(
                f"Mismatched append shapes: k={k.shape}, v_tilde={v_tilde.shape}, log_g={lg_arr.shape}"
            )
        if hv % hk != 0:
            raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
        if a_len == 0:
            return self._length

        target_k_dt = k.dtype if self.k_dtype is None else self.k_dtype
        k_store = mx.contiguous(k if k.dtype == target_k_dt else k.astype(target_k_dt))
        vt_store = mx.contiguous(v_tilde if v_tilde.dtype == mx.float32 else v_tilde.astype(mx.float32))  # guard: allow-fp32
        lg_store = mx.contiguous(lg_arr)

        self._k_chunks.append(k_store)
        self._vt_chunks.append(vt_store)
        self._lg_chunks.append(lg_store)
        if self._slot_lengths is not None:
            if len(self._slot_lengths) != b_k:
                raise ValueError(
                    f"Batch size mismatch in append: ring has B={len(self._slot_lengths)}, got B={b_k}"
                )
            # If previously ragged, route through append_ragged so per-slot offsets stay contiguous.
            self._k_chunks.pop()
            self._vt_chunks.pop()
            self._lg_chunks.pop()
            self.append_ragged(k_store, vt_store, valid_lengths=[a_len] * b_k, log_g=lg_store)
            return self._length
        self._length += a_len
        self.total_appended_tokens += a_len
        self._cached_packed = None
        return self._length

    def append_ragged(
        self,
        k: mx.array,
        v_tilde: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
    ) -> tuple[int, ...]:
        """Append per-slot ragged accepted deltas without forcing uniform eager flushes (`fs-9sq4`)."""
        if log_g is None:
            if g is None:
                raise ValueError("ReplaySsmRingBuffer.append_ragged requires either `log_g` or `g`")
            g_arr = mx.squeeze(g, axis=-1) if g.ndim == 4 and int(g.shape[-1]) == 1 else g
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_raw = mx.squeeze(log_g, axis=-1) if log_g.ndim == 4 and int(log_g.shape[-1]) == 1 else log_g
            lg_arr = lg_raw if lg_raw.dtype == mx.float32 else lg_raw.astype(mx.float32)  # guard: allow-fp32

        b_k, a_len, hk, dk = (int(d) for d in k.shape)
        hv, dv = int(v_tilde.shape[2]), int(v_tilde.shape[3])
        if isinstance(valid_lengths, mx.array):
            mx.eval(valid_lengths)  # guard: allow-eval
            v_list = [int(x) for x in valid_lengths.tolist()]
        else:
            v_list = [int(x) for x in valid_lengths]
        if len(v_list) != b_k:
            raise ValueError(f"valid_lengths len {len(v_list)} != B={b_k}")
        v_clamped = [max(0, min(na, a_len)) for na in v_list]

        if max(v_clamped, default=0) == 0:
            if self._slot_lengths is None:
                return tuple([self._length] * b_k)
            return tuple(self._slot_lengths)

        # Fast path: completely uniform and not yet ragged.
        if (
            self._slot_lengths is None
            and all(na == v_clamped[0] for na in v_clamped)
            and v_clamped[0] == a_len
        ):
            self.append(k, v_tilde, log_g=lg_arr)
            return tuple([self._length] * b_k)

        target_k_dt = k.dtype if self.k_dtype is None else self.k_dtype
        k_store = mx.contiguous(k if k.dtype == target_k_dt else k.astype(target_k_dt))
        vt_store = mx.contiguous(v_tilde if v_tilde.dtype == mx.float32 else v_tilde.astype(mx.float32))  # guard: allow-fp32
        lg_store = mx.contiguous(lg_arr)

        old_packed = self.packed_arrays()
        if old_packed is None:
            old_lens = [0] * b_k
            old_max = 0
        else:
            old_max = int(old_packed[0].shape[1])
            old_lens = (
                list(self._slot_lengths)
                if self._slot_lengths is not None
                else [old_max] * b_k
            )
            if len(old_lens) != b_k:
                raise ValueError(f"Batch size mismatch: ring has B={len(old_lens)}, got B={b_k}")

        new_lens = [ol + na for ol, na in zip(old_lens, v_clamped)]
        new_max = max(new_lens)
        sentinel_col = old_max + a_len

        idx_np = np.full((b_k, new_max), sentinel_col, dtype=np.int32)
        for bi in range(b_k):
            ol = old_lens[bi]
            na = v_clamped[bi]
            if ol > 0:
                idx_np[bi, :ol] = np.arange(ol, dtype=np.int32)
            if na > 0:
                idx_np[bi, ol : ol + na] = old_max + np.arange(na, dtype=np.int32)
        idx_mx = mx.array(idx_np, dtype=mx.int32)

        zero_k = mx.zeros((b_k, 1, hk, dk), dtype=k_store.dtype)
        zero_vt = mx.zeros((b_k, 1, hv, dv), dtype=mx.float32)  # guard: allow-fp32
        zero_lg = mx.zeros((b_k, 1, hv), dtype=mx.float32)  # guard: allow-fp32
        if old_packed is not None:
            k_cat = mx.concatenate([old_packed[0], k_store, zero_k], axis=1)
            vt_cat = mx.concatenate([old_packed[1], vt_store, zero_vt], axis=1)
            lg_cat = mx.concatenate([old_packed[2], lg_store, zero_lg], axis=1)
        else:
            k_cat = mx.concatenate([k_store, zero_k], axis=1)
            vt_cat = mx.concatenate([vt_store, zero_vt], axis=1)
            lg_cat = mx.concatenate([lg_store, zero_lg], axis=1)

        new_k = mx.contiguous(mx.take_along_axis(k_cat, idx_mx[:, :, None, None], axis=1))
        new_vt = mx.contiguous(mx.take_along_axis(vt_cat, idx_mx[:, :, None, None], axis=1))
        new_lg = mx.contiguous(mx.take_along_axis(lg_cat, idx_mx[:, :, None], axis=1))

        self._k_chunks = [new_k]
        self._vt_chunks = [new_vt]
        self._lg_chunks = [new_lg]
        self._slot_lengths = new_lens
        self._length = new_max
        self._cached_packed = (new_k, new_vt, new_lg)
        self.total_appended_tokens += sum(v_clamped)
        return tuple(new_lens)

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        """Reset buffered ring lengths for evicted/recycled rolling slots (`fs-9sq4`)."""
        if self._length == 0:
            return
        packed = self.packed_arrays()
        if packed is None:
            self.reset()
            return
        b_sz = int(packed[0].shape[0])
        if self._slot_lengths is None:
            self._slot_lengths = [self._length] * b_sz
        for s in slot_ids:
            si = int(s)
            if 0 <= si < b_sz:
                self._slot_lengths[si] = 0
        if max(self._slot_lengths, default=0) == 0:
            self.reset()

    def slice_slots(
        self, slot_ids: Sequence[int] | mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None] | None:
        """Extract `(ring_k, ring_v_tilde, ring_log_g, ring_lengths)` for an active slot subset."""
        packed = self.packed_arrays()
        if packed is None:
            return None
        rk, rvt, rlg = packed
        b_sz = int(rk.shape[0])
        if isinstance(slot_ids, mx.array):
            mx.eval(slot_ids)  # guard: allow-eval
            s_list = [int(x) for x in slot_ids.tolist()]
        else:
            s_list = [int(x) for x in slot_ids]
        slot_lens = self._slot_lengths if self._slot_lengths is not None else [self._length] * b_sz
        sub_lens = [slot_lens[s] for s in s_list]
        sub_max = max(sub_lens, default=0)
        if sub_max == 0:
            return None
        idx_mx = mx.array(s_list, dtype=mx.int32)
        sk = mx.take(rk, idx_mx, axis=0)[:, :sub_max]
        svt = mx.take(rvt, idx_mx, axis=0)[:, :sub_max]
        slg = mx.take(rlg, idx_mx, axis=0)[:, :sub_max]
        r_lens_mx = None if all(x == sub_max for x in sub_lens) else mx.array(sub_lens, dtype=mx.int32)
        return sk, svt, slg, r_lens_mx

    def compact_slots(self, keep_rows: Sequence[int]) -> None:
        """Compact batch axis=0 in place to `keep_rows`, preserving ragged per-slot `slot_lengths`."""
        if self._length == 0:
            return
        kept = [int(r) for r in keep_rows]
        if not kept:
            self.reset()
            return
        packed = self.packed_arrays()
        if packed is None:
            return
        rk, rvt, rlg = packed
        b_sz = int(rk.shape[0])
        slot_lens = self._slot_lengths if self._slot_lengths is not None else [self._length] * b_sz
        sub_lens = [slot_lens[s] for s in kept]
        sub_max = max(sub_lens, default=0)
        if sub_max == 0:
            self.reset()
            return
        idx_mx = mx.array(kept, dtype=mx.int32)
        sk = mx.contiguous(mx.take(rk, idx_mx, axis=0)[:, :sub_max])
        svt = mx.contiguous(mx.take(rvt, idx_mx, axis=0)[:, :sub_max])
        slg = mx.contiguous(mx.take(rlg, idx_mx, axis=0)[:, :sub_max])
        self._k_chunks = [sk]
        self._vt_chunks = [svt]
        self._lg_chunks = [slg]
        self._length = sub_max
        self._slot_lengths = None if all(x == sub_max for x in sub_lens) else list(sub_lens)
        self._cached_packed = (sk, svt, slg)

    def packed_arrays(self) -> tuple[mx.array, mx.array, mx.array] | None:
        """Return contiguous `(ring_k [B, M, Hk, Dk], ring_v_tilde [B, M, Hv, Dv], ring_log_g [B, M, Hv])`."""
        if self._length == 0:
            return None
        if self._cached_packed is None:
            if len(self._k_chunks) == 1:
                self._cached_packed = (self._k_chunks[0], self._vt_chunks[0], self._lg_chunks[0])
            else:
                self._cached_packed = (
                    mx.contiguous(mx.concatenate(self._k_chunks, axis=1)),
                    mx.contiguous(mx.concatenate(self._vt_chunks, axis=1)),
                    mx.contiguous(mx.concatenate(self._lg_chunks, axis=1)),
                )
        return self._cached_packed

    def arrays(self) -> list[mx.array]:
        """Return live MLX arrays held in the ring without forcing a flush."""
        if self._length == 0:
            return []
        if self._cached_packed is not None:
            return list(self._cached_packed)
        return [*self._k_chunks, *self._vt_chunks, *self._lg_chunks]

    def snapshot(
        self,
    ) -> tuple[list[mx.array], list[mx.array], list[mx.array], int, int, int, int]:
        """Capture an O(W) zero-copy shallow snapshot of ring chunks and counters for atomic rollback."""
        return (
            list(self._k_chunks),
            list(self._vt_chunks),
            list(self._lg_chunks),
            self._length,
            self.total_appended_tokens,
            self.total_flushes,
            self.total_rollbacks,
        )

    def restore(
        self,
        snap: tuple[list[mx.array], list[mx.array], list[mx.array], int, int, int, int],
    ) -> None:
        """Restore ring chunks and counters from a prior `snapshot()`."""
        k_chunks, vt_chunks, lg_chunks, length, appended, flushes, rollbacks = snap
        self._k_chunks = list(k_chunks)
        self._vt_chunks = list(vt_chunks)
        self._lg_chunks = list(lg_chunks)
        self._length = int(length)
        self.total_appended_tokens = int(appended)
        self.total_flushes = int(flushes)
        self.total_rollbacks = int(rollbacks)
        self._cached_packed = None

    def record_rollback(self) -> None:
        """Record a zero-cost speculative rejection without mutating committed ring entries."""
        self.total_rollbacks += 1

    def reset(self) -> None:
        """Clear all buffered entries (zero-cost pointer reset)."""
        self._k_chunks.clear()
        self._vt_chunks.clear()
        self._lg_chunks.clear()
        self._length = 0
        self._slot_lengths = None
        self._cached_packed = None

    def flush(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        *,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> mx.array | tuple[mx.array, ...] | None:
        """Flush buffered deltas into `state` via single batched FP32 rank-M update and clear ring."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.flush reassociates FP32 sums and requires exact_order=False"
            )
        packed = self.packed_arrays()
        if packed is None:
            return state
        k_cat, vt_cat, lg_cat = packed
        v_lens = self.ring_lengths_mx()
        new_state = gdn_replay_ssm_flush(
            k_cat,
            vt_cat,
            None,
            None,
            state,
            valid_lengths=v_lens,
            state_mode=state_mode,
            exact_order=False,
            use_kernel=use_kernel,
            is_v_tilde=True,
            log_g_ring=lg_cat,
        )
        self.reset()
        self.total_flushes += 1
        return new_state

    def materialize(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        *,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> mx.array | tuple[mx.array, ...] | None:
        """Return logical materialized state (`S_0` + ring) without clearing buffered entries."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.materialize reassociates FP32 sums and requires exact_order=False"
            )
        packed = self.packed_arrays()
        if packed is None:
            return state
        k_cat, vt_cat, lg_cat = packed
        return gdn_replay_ssm_flush(
            k_cat,
            vt_cat,
            None,
            None,
            state,
            valid_lengths=self.ring_lengths_mx(),
            state_mode=state_mode,
            exact_order=False,
            use_kernel=use_kernel,
            is_v_tilde=True,
            log_g_ring=lg_cat,
        )

    def append_and_maybe_flush(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        k: mx.array,
        v_tilde: mx.array,
        *,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> tuple[mx.array | tuple[mx.array, ...] | None, bool]:
        """Append accepted deltas and flush into `state` iff buffered length reaches `window_size`."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.append_and_maybe_flush requires exact_order=False"
            )
        flushed = False
        a_len = int(k.shape[1])
        if self.has_pending and (self._length + a_len) > self.window_size:
            state = self.flush(
                state,
                state_mode=state_mode,
                exact_order=False,
                use_kernel=use_kernel,
            )
            flushed = True
        self.append(k, v_tilde, g=g, log_g=log_g)
        if self.should_flush:
            return (
                self.flush(
                    state,
                    state_mode=state_mode,
                    exact_order=False,
                    use_kernel=use_kernel,
                ),
                True,
            )
        return state, flushed

    def append_and_maybe_flush_ragged(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        k: mx.array,
        v_tilde: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> tuple[mx.array | tuple[mx.array, ...] | None, bool]:
        """Append per-slot ragged accepted deltas and flush only when `max(ring_lengths) >= window_size` (`fs-9sq4`)."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.append_and_maybe_flush_ragged requires exact_order=False"
            )
        if isinstance(valid_lengths, mx.array):
            mx.eval(valid_lengths)  # guard: allow-eval
            v_list = [int(x) for x in valid_lengths.tolist()]
        else:
            v_list = [int(x) for x in valid_lengths]
        b_k = int(k.shape[0])
        a_len = int(k.shape[1])
        v_clamped = [max(0, min(na, a_len)) for na in v_list]
        cur_lens = (
            list(self._slot_lengths)
            if self._slot_lengths is not None
            else [self._length] * b_k
        )
        projected_max = max((ol + na for ol, na in zip(cur_lens, v_clamped)), default=0)
        flushed = False
        if self.has_pending and projected_max > self.window_size:
            state = self.flush(
                state,
                state_mode=state_mode,
                exact_order=False,
                use_kernel=use_kernel,
            )
            flushed = True
        self.append_ragged(k, v_tilde, valid_lengths=v_clamped, g=g, log_g=log_g)
        if self.should_flush:
            return (
                self.flush(
                    state,
                    state_mode=state_mode,
                    exact_order=False,
                    use_kernel=use_kernel,
                ),
                True,
            )
        return state, flushed


def gdn_tree_wy_verify(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    parent_ids: mx.array | Sequence[int] | np.ndarray | None = None,
    *,
    state_mode: str = "fp32",
    exact_order: bool = False,
    use_kernel: bool = True,
    ring_buffer: ReplaySsmRingBuffer | None = None,
    ring_k: mx.array | None = None,
    ring_v_tilde: mx.array | None = None,
    ring_log_g: mx.array | None = None,
    ring_lengths: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Read-only `O(N * Dv)` Forward Tree-WY verification (`path_log_sum`, zero `S_0` mutation).

    Returns `(y_out [B, N, Hv, Dv], v_tilde [B, N, Hv, Dv] FP32)`.
    Strictly requires `exact_order=False`; raises `ValueError` if `exact_order=True`.
    """
    if exact_order:
        raise ValueError(
            "gdn_tree_wy_verify reassociates FP32 sums and requires exact_order=False"
        )
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, n_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    if hv % hk != 0:
        raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
    if n_len > _TREE_WY_MAX_N:
        raise ValueError(f"gdn_tree_wy_verify supports N <= {_TREE_WY_MAX_N}, got N={n_len}")
    if n_len == 0 or b_sz == 0:
        return (
            mx.zeros((b_sz, n_len, hv, dv), dtype=in_dtype),
            mx.zeros((b_sz, n_len, hv, dv), dtype=mx.float32),  # guard: allow-fp32
        )

    p_ids = _normalize_tree_parent_ids(parent_ids, b_sz, n_len)
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)  # guard: allow-fp32

    if ring_buffer is not None:
        packed = ring_buffer.packed_arrays()
        if packed is not None:
            ring_k, ring_v_tilde, ring_log_g = packed
            if ring_lengths is None:
                ring_lengths = ring_buffer.ring_lengths_mx()

    has_ring = (
        ring_k is not None
        and ring_v_tilde is not None
        and ring_log_g is not None
        and int(ring_k.shape[1]) > 0
    )
    m_cap = int(ring_k.shape[1]) if has_ring and ring_k is not None else 0
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None
        if ring_k.ndim != 4 or ring_v_tilde.ndim != 4 or ring_log_g.ndim != 3:
            raise ValueError(
                f"Expected ring_k [B,M,Hk,Dk], ring_v_tilde [B,M,Hv,Dv], ring_log_g [B,M,Hv]; "
                f"got {ring_k.shape}, {ring_v_tilde.shape}, {ring_log_g.shape}"
            )
        if (
            tuple(int(d) for d in ring_k.shape) != (b_sz, m_cap, hk, dk)
            or tuple(int(d) for d in ring_v_tilde.shape) != (b_sz, m_cap, hv, dv)
            or tuple(int(d) for d in ring_log_g.shape) != (b_sz, m_cap, hv)
        ):
            raise ValueError(
                f"Ring tensor shapes disagree with query/value geometry: "
                f"ring_k={ring_k.shape} expected {(b_sz, m_cap, hk, dk)}, "
                f"ring_v_tilde={ring_v_tilde.shape} expected {(b_sz, m_cap, hv, dv)}, "
                f"ring_log_g={ring_log_g.shape} expected {(b_sz, m_cap, hv)}"
            )
        if ring_lengths is not None:
            r_lens = ring_lengths if ring_lengths.dtype == mx.int32 else ring_lengths.astype(mx.int32)
            if r_lens.ndim != 1 or int(r_lens.shape[0]) != b_sz:
                raise ValueError(f"ring_lengths must have shape ({b_sz},), got {r_lens.shape}")
        else:
            r_lens = _get_full_ring_lens(b_sz, m_cap)
    else:
        r_lens = None

    max_n = _select_tree_wy_max_n(n_len)
    in_bytes = 2 if in_dtype in (mx.bfloat16, mx.float16) else 4
    est_sh_bytes = (
        (2 * max_n * dk * in_bytes)
        + (2 * max_n * max_n * 4)
        + (2 * 16 * max_n * 4)
        + (7 * max_n * 4)
        + ((dk * 4 + 2 * max_n * 4 + _TREE_WY_MAX_RING * 4 + 16) if has_ring else 0)
    )

    metal_ok = (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dk >= 32
        and (dk % 32) == 0
        and g_f32.ndim == 3
        and est_sh_bytes <= 30720
        and (not has_ring or m_cap <= _TREE_WY_MAX_RING)
    )
    if not metal_ok:
        beta_f32 = beta if beta.dtype == mx.float32 else beta.astype(mx.float32)  # guard: allow-fp32
        return _gdn_tree_wy_verify_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta_f32,
            state,
            p_ids,
            ring_k=ring_k if has_ring else None,
            ring_v_tilde=ring_v_tilde if has_ring else None,
            ring_log_g=ring_log_g if has_ring else None,
            ring_lengths=r_lens,
        )

    has_state = state is not None
    blk32 = mode in GDN_BLK32_STATE_MODES
    ef4 = mode == "int8_ef4"
    st_kind = ("i8_ef4" if ef4 else "i8") if (has_state and blk32) else "dense"
    kern = _get_gdn_tree_wy_verify_kernel(state=st_kind, has_state=has_state, has_ring=has_ring)
    if kern is None:
        beta_f32 = beta if beta.dtype == mx.float32 else beta.astype(mx.float32)  # guard: allow-fp32
        return _gdn_tree_wy_verify_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta_f32,
            state,
            p_ids,
            ring_k=ring_k if has_ring else None,
            ring_v_tilde=ring_v_tilde if has_ring else None,
            ring_log_g=ring_log_g if has_ring else None,
            ring_lengths=r_lens,
        )

    inputs: list[Any] = [
        mx.contiguous(q),
        mx.contiguous(k_in),
        mx.contiguous(v_in),
        mx.contiguous(g_f32),
        mx.contiguous(beta),
        p_ids,
    ]
    template: list[tuple[str, Any]] = [
        ("InT", in_dtype),
        ("Dk", dk),
        ("Dv", dv),
        ("Hk", hk),
        ("Hv", hv),
        ("MAX_N", max_n),
        ("TG_DV", 16),
    ]
    if has_state:
        if blk32:
            st_tuple = _blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4)
            inputs.extend(mx.contiguous(p) for p in st_tuple)
        else:
            st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
            if isinstance(state, tuple):
                st_dense = dequantize_gdn_state(state, dtype=st_dt)
            else:
                assert state is not None
                st_dense = state if state.dtype == st_dt else state.astype(st_dt)
            inputs.append(mx.contiguous(st_dense))
            template.append(("StT", st_dt))
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None and r_lens is not None
        rk_c = mx.contiguous(ring_k)
        rv_c = mx.contiguous(
            ring_v_tilde if ring_v_tilde.dtype == mx.float32 else ring_v_tilde.astype(mx.float32)  # guard: allow-fp32
        )
        rlg_c = mx.contiguous(
            ring_log_g if ring_log_g.dtype == mx.float32 else ring_log_g.astype(mx.float32)  # guard: allow-fp32
        )
        inputs.extend([rk_c, rv_c, rlg_c, mx.contiguous(r_lens), _get_t_len_arr(m_cap)])
    inputs.append(_get_t_len_arr(n_len))

    y_out, vt_out = kern(  # guard: allow-fp32
        inputs=inputs,
        template=template,
        grid=(128, (dv + 15) // 16, b_sz * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, n_len, hv, dv), (b_sz, n_len, hv, dv)],
        output_dtypes=[in_dtype, mx.float32],
    )
    return y_out, vt_out


def _gdn_replay_ssm_flush_vtilde(
    k_ring: mx.array,
    v_tilde_ring: mx.array,
    log_g_ring: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    *,
    valid_lengths: mx.array | None,
    mode: str,
    use_kernel: bool,
) -> mx.array | tuple[mx.array, ...]:
    b_sz, l_len, hk, dk = (int(d) for d in k_ring.shape)
    hv, dv = int(v_tilde_ring.shape[2]), int(v_tilde_ring.shape[3])
    if hv % hk != 0:
        raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
    if l_len == 0 or b_sz == 0:
        return _state_for_mode(b_sz, hv, dv, dk, state, mode)

    v_lens = (
        _get_full_ring_lens(b_sz, l_len)
        if valid_lengths is None
        else (valid_lengths if valid_lengths.dtype == mx.int32 else valid_lengths.astype(mx.int32))
    )
    if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_sz:
        raise ValueError(f"valid_lengths must have shape ({b_sz},), got {v_lens.shape}")

    vt_f32 = v_tilde_ring if v_tilde_ring.dtype == mx.float32 else v_tilde_ring.astype(mx.float32)  # guard: allow-fp32
    lg_f32 = log_g_ring if log_g_ring.dtype == mx.float32 else log_g_ring.astype(mx.float32)  # guard: allow-fp32
    k_dt = k_ring.dtype

    metal_ok = (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dk >= 32
        and (dk % 32) == 0
    )
    if metal_ok:
        blk32 = mode in GDN_BLK32_STATE_MODES
        ef4 = mode == "int8_ef4"
        st_kind = ("i8_ef4" if ef4 else "i8") if blk32 else "dense"
        has_state = state is not None
        kern = _get_gdn_replay_flush_kernel(state=st_kind, has_state=has_state)
        if kern is not None:
            tile_r = min(16, _effective_gdn_tile_rows(dk, k_dt, 16))
            inputs: list[Any] = [mx.contiguous(k_ring), mx.contiguous(vt_f32), mx.contiguous(lg_f32)]
            template: list[tuple[str, Any]] = [
                ("InT", k_dt),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_R", tile_r),
                ("TG_DV", 16),
            ]
            if blk32:
                out_shapes = [(b_sz, hv, dv, dk), (b_sz, hv, dv, dk // 32)]
                out_dtypes: list[Any] = [mx.int8, mx.bfloat16]
                if ef4:
                    out_shapes.append((b_sz, hv, dv, dk // 4))
                    out_dtypes.append(mx.uint16)
                if has_state:
                    st_tuple = _blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4)
                    inputs.extend(mx.contiguous(p) for p in st_tuple)
            else:
                st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
                template.append(("StT", st_dt))
                out_shapes = [(b_sz, hv, dv, dk)]
                out_dtypes = [st_dt]
                if has_state:
                    if isinstance(state, tuple):
                        st_dense = dequantize_gdn_state(state, dtype=st_dt)
                    else:
                        assert state is not None
                        st_dense = state if state.dtype == st_dt else state.astype(st_dt)
                    inputs.append(mx.contiguous(st_dense))
            inputs.extend([mx.contiguous(v_lens), _get_t_len_arr(l_len)])
            outs = kern(  # guard: allow-fp32
                inputs=inputs,
                template=template,
                grid=(128, (dv + 15) // 16, b_sz * hv),
                threadgroup=(128, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
            return tuple(outs) if blk32 else outs[0]

    # Pure-MLX FP32 rank-L path_log_sum flush fallback
    ring_root_decay, ring_g2e = _compute_ring_suffix_path_log_sum(lg_f32, valid_lengths)
    k_exp = mx.repeat(k_ring, hv // hk, axis=2) if hv != hk else k_ring
    kf = mx.transpose(k_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, L, Dk]  # guard: allow-fp32
    vt_bhld = mx.transpose(vt_f32, (0, 2, 1, 3))  # [B, Hv, L, Dv]
    if valid_lengths is not None:
        r_valid = mx.arange(l_len, dtype=mx.int32)[None, None, :, None] < v_lens[:, None, None, None]
        vt_bhld = mx.where(r_valid, vt_bhld, mx.zeros_like(vt_bhld))
    v_scaled = vt_bhld * ring_g2e[:, :, :, None]
    update = mx.matmul(mx.swapaxes(v_scaled, -1, -2), kf)  # [B, Hv, Dv, Dk]

    if state is None:
        new_f32 = update
    else:
        if isinstance(state, tuple):
            s0_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
        else:
            s0_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32
        new_f32 = ring_root_decay[:, :, None, None] * s0_f32 + update
    out_state = _state_for_mode(b_sz, hv, dv, dk, new_f32, mode)
    if valid_lengths is not None and state is not None:
        orig_mode_state = _state_for_mode(b_sz, hv, dv, dk, state, mode)
        nz = (v_lens > 0)[:, None, None, None]
        if isinstance(out_state, tuple) and isinstance(orig_mode_state, tuple):
            out_state = tuple(
                mx.where(nz, new_p, old_p) for new_p, old_p in zip(out_state, orig_mode_state)
            )
        elif not isinstance(out_state, tuple) and not isinstance(orig_mode_state, tuple):
            out_state = mx.where(nz, out_state, orig_mode_state)
    return out_state


def gdn_replay_ssm_flush(
    k_ring: mx.array,
    v_ring: mx.array,
    g_ring: mx.array | None,
    beta_ring: mx.array | None,
    state: mx.array | tuple[mx.array, ...] | None,
    *,
    valid_lengths: mx.array | Sequence[int] | None = None,
    state_mode: str = "fp32",
    exact_order: bool = False,
    use_kernel: bool = True,
    is_v_tilde: bool = False,
    log_g_ring: mx.array | None = None,
) -> mx.array | tuple[mx.array, ...]:
    """Batched FP32 ReplaySSM state flush (`path_log_sum`, quantizing back only at flush boundary).

    - When `is_v_tilde=True`: `v_ring` holds precomputed Tree-WY `v_tilde` and `log_g_ring` (or `g_ring`)
      provides forward decays for a single rank-L outer-product update.
    - When `is_v_tilde=False`: `v_ring`, `g_ring`, `beta_ring` hold raw accepted tokens; solves `v_tilde`
      in FP32 via `gdn_tree_wy_verify` (in chunks of `<= 32`) without intermediate re-quantization.
    Strictly requires `exact_order=False`; raises `ValueError` if `exact_order=True`.
    """
    if exact_order:
        raise ValueError(
            "gdn_replay_ssm_flush reassociates FP32 sums and requires exact_order=False"
        )
    mode = normalize_gdn_state_mode(state_mode)
    b_sz, l_len, hk, dk = (int(d) for d in k_ring.shape)
    hv, dv = int(v_ring.shape[2]), int(v_ring.shape[3])
    if l_len == 0 or b_sz == 0:
        return _state_for_mode(b_sz, hv, dv, dk, state, mode)

    v_lens: mx.array | None = None
    if valid_lengths is not None:
        v_lens = (
            valid_lengths.astype(mx.int32)
            if isinstance(valid_lengths, mx.array)
            else mx.array(valid_lengths, dtype=mx.int32)
        )
        if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_sz:
            raise ValueError(f"valid_lengths must have shape ({b_sz},), got {v_lens.shape}")

    if is_v_tilde:
        if log_g_ring is None:
            if g_ring is None:
                raise ValueError("gdn_replay_ssm_flush(is_v_tilde=True) requires `log_g_ring` or `g_ring`")
            g_arr = mx.squeeze(g_ring, axis=-1) if g_ring.ndim == 4 and int(g_ring.shape[-1]) == 1 else g_ring
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_arr = mx.squeeze(log_g_ring, axis=-1) if log_g_ring.ndim == 4 and int(log_g_ring.shape[-1]) == 1 else log_g_ring
        return _gdn_replay_ssm_flush_vtilde(
            k_ring,
            v_ring,
            lg_arr,
            state,
            valid_lengths=v_lens,
            mode=mode,
            use_kernel=use_kernel,
        )

    if g_ring is None or beta_ring is None:
        raise ValueError("gdn_replay_ssm_flush(is_v_tilde=False) requires `g_ring` and `beta_ring`")
    g_arr = mx.squeeze(g_ring, axis=-1) if g_ring.ndim == 4 and int(g_ring.shape[-1]) == 1 else g_ring
    b_arr = mx.squeeze(beta_ring, axis=-1) if beta_ring.ndim == 4 and int(beta_ring.shape[-1]) == 1 else beta_ring
    g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
    k_eff = k_ring
    v_eff = v_ring
    if v_lens is not None:
        valid_2d = mx.arange(l_len, dtype=mx.int32)[None, :] < v_lens[:, None]
        valid_mask = valid_2d[:, :, None]
        valid_4d = valid_2d[:, :, None, None]
        k_eff = mx.where(valid_4d, k_ring, mx.zeros_like(k_ring))
        v_eff = mx.where(valid_4d, v_ring, mx.zeros_like(v_ring))
        g_f32 = mx.where(valid_mask, g_f32, mx.ones_like(g_f32))
        b_arr = mx.where(valid_mask, b_arr, mx.zeros_like(b_arr))

    # Keep intermediate chunk state strictly in FP32 and quantize to `mode` ONLY once at flush exit.
    if state is None:
        cur_f32: mx.array | None = None
    elif isinstance(state, tuple):
        cur_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
    else:
        cur_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32

    floor_arr = mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)  # guard: allow-fp32
    for start in range(0, l_len, _TREE_WY_MAX_N):
        end = min(l_len, start + _TREE_WY_MAX_N)
        k_c = k_eff[:, start:end]
        v_c = v_eff[:, start:end]
        g_c = g_f32[:, start:end]
        b_c = b_arr[:, start:end]
        _, vt_c = gdn_tree_wy_verify(
            k_c,
            k_c,
            v_c,
            g_c,
            b_c,
            cur_f32,
            None,
            state_mode="fp32",
            exact_order=False,
            use_kernel=use_kernel,
        )
        lg_c = mx.log(mx.maximum(g_c, floor_arr))
        is_last = end == l_len
        cur_out = _gdn_replay_ssm_flush_vtilde(
            k_c,
            vt_c,
            lg_c,
            cur_f32,
            valid_lengths=None,
            mode=mode if is_last else "fp32",
            use_kernel=use_kernel,
        )
        if is_last:
            if v_lens is not None and state is not None:
                orig_mode_state = _state_for_mode(b_sz, hv, dv, dk, state, mode)
                nz = (v_lens > 0)[:, None, None, None]
                if isinstance(cur_out, tuple) and isinstance(orig_mode_state, tuple):
                    return tuple(
                        mx.where(nz, new_p, old_p) for new_p, old_p in zip(cur_out, orig_mode_state)
                    )
                if not isinstance(cur_out, tuple) and not isinstance(orig_mode_state, tuple):
                    return mx.where(nz, cur_out, orig_mode_state)
            return cur_out
        assert isinstance(cur_out, mx.array)
        cur_f32 = cur_out
    return _state_for_mode(b_sz, hv, dv, dk, cur_f32, mode)


# ---------------------------------------------------------------------------
# Fused 2-Kernel Metal Chunkwise WY GDN Prefill (C = 32, FP32 g & FP32 S)
# ---------------------------------------------------------------------------

GDN_CHUNKWISE_WY_MIN_T: int = 128
_GDN_CHUNK_WY_C: int = 32
_GDN_CHUNK_WY_MAX_DK: int = 128

_GDN_CHUNK_WY_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_GDN_CHUNK_WY_ZERO_LOG_G: float = -1000.0
_GDN_CHUNK_WY_FTZ_LOG_G: float = -104.0

_GDN_CHUNK_WY_PREP_SOURCE = r"""
constexpr int C = 32;
constexpr int kThreads = 128;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint lane = tid & 31u;
uint c_idx = thread_position_in_grid.y;
uint n = thread_position_in_grid.z;

int T = int(dims[0]);
int Nc = int(dims[1]);
uint b_idx = n / Hv;
uint hv_idx = n % Hv;
uint hk_idx = hv_idx / (Hv / Hk);
int t0 = int(c_idx) * C;

size_t chunk_flat = size_t(n) * size_t(Nc) + size_t(c_idx);

threadgroup float sh_a[C * C];
threadgroup float sh_b[C * C];
threadgroup float sh_log_g[C];
threadgroup float sh_beta[C];
threadgroup float sh_head[C];
threadgroup float sh_tail[C];
threadgroup float sh_chunk_decay;

int qk_t_stride = Hk * Dk;
auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto g_base = g + size_t(b_idx) * size_t(T) * Hv + hv_idx;
auto beta_base = beta + size_t(b_idx) * size_t(T) * Hv + hv_idx;

if (int(tid) < C) {
    int tt = t0 + int(tid);
    if (tt < T) {
        float gv = g_base[size_t(tt) * Hv];
        bool g_nan = (as_type<uint>(gv) & 0x7fffffffu) > 0x7f800000u;
        sh_log_g[tid] = g_nan ? gv : ((gv <= 0.0f) ? -1000.0f : metal::log((gv < 1e-30f) ? 1e-30f : gv));
        sh_beta[tid] = beta_base[size_t(tt) * Hv];
    } else {
        sh_log_g[tid] = 0.0f;
        sh_beta[tid] = 0.0f;
    }
}

simdgroup_matrix<float, 8, 8> acc_kk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

for (int kb = 0; kb < Dk; kb += 32) {
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        if (tt < T && (kb + dl) < Dk) {
            sh_a[idx] = float(q_base[size_t(tt) * qk_t_stride + kb + dl]);
            sh_b[idx] = float(k_base[size_t(tt) * qk_t_stride + kb + dl]);
        } else {
            sh_a[idx] = 0.0f;
            sh_b[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_matrix<float, 8, 8> mq;
        simdgroup_matrix<float, 8, 8> mk;
        simdgroup_load(mq, &sh_a[sg * 8 * 32 + kk], 32);
        simdgroup_load(mk, &sh_b[sg * 8 * 32 + kk], 32);
        simdgroup_matrix<float, 8, 8> mkt;
        simdgroup_load(mkt, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_0, mk, mkt, acc_kk_0);
        simdgroup_multiply_accumulate(acc_qk_0, mq, mkt, acc_qk_0);
        simdgroup_load(mkt, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_1, mk, mkt, acc_kk_1);
        simdgroup_multiply_accumulate(acc_qk_1, mq, mkt, acc_qk_1);
        simdgroup_load(mkt, &sh_b[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_2, mk, mkt, acc_kk_2);
        simdgroup_multiply_accumulate(acc_qk_2, mq, mkt, acc_qk_2);
        simdgroup_load(mkt, &sh_b[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_3, mk, mkt, acc_kk_3);
        simdgroup_multiply_accumulate(acc_qk_3, mq, mkt, acc_qk_3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

simdgroup_store(acc_kk_0, &sh_a[sg * 8 * 32 + 0], 32);
simdgroup_store(acc_qk_0, &sh_b[sg * 8 * 32 + 0], 32);
simdgroup_store(acc_kk_1, &sh_a[sg * 8 * 32 + 8], 32);
simdgroup_store(acc_qk_1, &sh_b[sg * 8 * 32 + 8], 32);
simdgroup_store(acc_kk_2, &sh_a[sg * 8 * 32 + 16], 32);
simdgroup_store(acc_qk_2, &sh_b[sg * 8 * 32 + 16], 32);
simdgroup_store(acc_kk_3, &sh_a[sg * 8 * 32 + 24], 32);
simdgroup_store(acc_qk_3, &sh_b[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);

auto qkg_out_ptr = out_QK_g + chunk_flat * size_t(C * C);
auto ab_out_ptr = out_Ab + chunk_flat * size_t(C * C);

// 4-SG load-balanced strictly-forward log-decay Gamma (0 bank conflicts, 0 prefix subtraction).
for (int p = 0; p < 4; ++p) {
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int i = (hi == 0) ? (int(sg) * 4 + p) : (31 - (int(sg) * 4 + p));
        float bi = sh_beta[i];
        float s = (int(lane) < i) ? sh_log_g[lane + 1] : 0.0f;
        #pragma unroll
        for (uint off = 1; off < 32; off <<= 1) {
            float up = simd_shuffle_down(s, off);
            if (lane + off < 32u) {
                s += up;
            }
        }
        float qkg_val;
        if (int(lane) < i) {
            float gam = metal::exp(s);
            sh_a[i * 32 + lane] = bi * gam * sh_a[i * 32 + lane];
            qkg_val = gam * sh_b[i * 32 + lane];
            if (i == 31) {
                sh_tail[lane] = gam;
            }
        } else if (int(lane) == i) {
            sh_a[i * 32 + lane] = 1.0f;
            qkg_val = sh_b[i * 32 + lane];
            if (i == 31) {
                sh_tail[31] = 1.0f;
            }
        } else {
            sh_a[i * 32 + lane] = 0.0f;
            qkg_val = 0.0f;
        }
        qkg_out_ptr[i * 32 + lane] = qkg_val;
        if (lane == 0u) {
            float head_gam = metal::exp(s + sh_log_g[0]);
            sh_head[i] = head_gam;
            if (i == 31) {
                sh_chunk_decay = head_gam;
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (int(tid) < C) {
    out_head[chunk_flat * C + tid] = sh_head[tid];
    out_tail[chunk_flat * C + tid] = sh_tail[tid];
    if (tid == 0) {
        out_chunk_decay[chunk_flat] = sh_chunk_decay;
    }
}

// 4-SG load-balanced zero-spill unit lower-triangular inversion A = M^{-1} (scalar register + simd_broadcast).
for (int p = 0; p < 4; ++p) {
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int i = (hi == 0) ? (int(sg) * 4 + p) : (31 - (int(sg) * 4 + p));
        float r = (int(lane) == i) ? 1.0f : 0.0f;
        for (int m = i; m >= 1; --m) {
            float am = simd_broadcast(r, ushort(m));
            if (int(lane) < m) {
                r = metal::fma(-am, sh_a[m * 32 + lane], r);
            }
        }
        ab_out_ptr[i * 32 + lane] = r * sh_beta[lane];
    }
}
"""


def _build_gdn_chunk_wy_scan_source(*, has_state: bool, dk: int = _GDN_CHUNK_WY_MAX_DK) -> str:
    """Emit zero-spill Associative Chunkwise WY scan MSL for `dk in {32, 64, 96, 128}`.

    Uses Python-unrolled named `S_reg_0..(dk/8-1)` tiles (`0 B` Apple9 Mach-O stack spill, `8,448 B` TG-SRAM),
    direct `.thread_elements()` scalar decay (eliminating `sh_diag[64]` and `16x` `simdgroup_multiply` FLOPs),
    and associative `Delta^T = (V^T - (S @ K^T) * head) @ Ab^T` with `10/16` lower-triangular MMA pruning
    (eliminating `out_W` and `out_U` DRAM intermediates — `4.5x` lower intermediate UMA).
    """
    dk_i = int(dk)
    if not (32 <= dk_i <= _GDN_CHUNK_WY_MAX_DK and dk_i % 32 == 0):
        raise ValueError(f"Unsupported Chunkwise WY Dk={dk_i}; expected multiple of 32 in [32, {_GDN_CHUNK_WY_MAX_DK}]")
    n_tiles = dk_i // 8
    kb_list = list(range(0, dk_i, 32))
    s_decls = "\n".join(f"simdgroup_matrix<float, 8, 8> S_reg_{i};" for i in range(n_tiles))
    if has_state:
        init_parts = ["auto st_in_ptr = state_in + size_t(n) * size_t(Dv) * size_t(Dk);"]
        for kb in kb_list:
            kt0 = kb // 8
            init_parts.append(f"""
for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {{
    int dvl = idx >> 5;
    int dkl = idx & 31;
    int gdv = dv_base + dvl;
    sh_x[idx] = (gdv < Dv) ? float(st_in_ptr[size_t(gdv) * Dk + {kb} + dkl]) : 0.0f;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_load(S_reg_{kt0 + 0}, &sh_x[sg * 8 * 32 + 0], 32);
simdgroup_load(S_reg_{kt0 + 1}, &sh_x[sg * 8 * 32 + 8], 32);
simdgroup_load(S_reg_{kt0 + 2}, &sh_x[sg * 8 * 32 + 16], 32);
simdgroup_load(S_reg_{kt0 + 3}, &sh_x[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);""")
        init_block = "\n".join(init_parts)
    else:
        init_block = "\n".join(
            f"S_reg_{i} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            for i in range(n_tiles)
        )

    sk_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for kk in range(4):
            for cb in range(4):
                muls.append(
                    f"        {{ simdgroup_matrix<float, 8, 8> kt; "
                    f"simdgroup_load(kt, &sh_x[{cb * 8 * 32 + kk * 8}], 32, ulong2(0, 0), true); "
                    f"simdgroup_multiply_accumulate(acc_z_{cb}, S_reg_{kt0 + kk}, kt, acc_z_{cb}); }}"
                )
        sk_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? float(k_base[size_t(tt) * qk_t_stride + {kb} + dl]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    ab_muls = []
    for cin in range(4):
        ab_muls.append(
            f"        {{ simdgroup_matrix<float, 8, 8> rm, abm; "
            f"simdgroup_load(rm, &sh_dt[sg * 8 * 32 + {cin * 8}], 32);"
        )
        for cout in range(cin, 4):
            ab_muls.append(
                f"          simdgroup_load(abm, &sh_x[{cout * 8 * 32 + cin * 8}], 32, ulong2(0, 0), true);"
            )
            ab_muls.append(
                f"          simdgroup_multiply_accumulate(acc_dt_{cout}, rm, abm, acc_dt_{cout});"
            )
        ab_muls.append("        }")

    sq_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for kk in range(4):
            for cb in range(4):
                muls.append(
                    f"        {{ simdgroup_matrix<float, 8, 8> qt; "
                    f"simdgroup_load(qt, &sh_x[{cb * 8 * 32 + kk * 8}], 32, ulong2(0, 0), true); "
                    f"simdgroup_multiply_accumulate(acc_y_{cb}, S_reg_{kt0 + kk}, qt, acc_y_{cb}); }}"
                )
        sq_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? (float(q_base[size_t(tt) * qk_t_stride + {kb} + dl]) * sh_head[ci]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    qkg_muls = []
    for cin in range(4):
        qkg_muls.append(
            f"        {{ simdgroup_matrix<float, 8, 8> dm, qm; "
            f"simdgroup_load(dm, &sh_dt[sg * 8 * 32 + {cin * 8}], 32);"
        )
        for cout in range(cin, 4):
            qkg_muls.append(
                f"          simdgroup_load(qm, &sh_x[{cout * 8 * 32 + cin * 8}], 32, ulong2(0, 0), true);"
            )
            qkg_muls.append(
                f"          simdgroup_multiply_accumulate(acc_y_{cout}, dm, qm, acc_y_{cout});"
            )
        qkg_muls.append("        }")

    decay_lines = "\n".join(
        f"    S_reg_{i}.thread_elements()[0] *= cdec; S_reg_{i}.thread_elements()[1] *= cdec;"
        for i in range(n_tiles)
    )

    upd_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for cb in range(4):
            muls.append(f"""        {{
            simdgroup_matrix<float, 8, 8> dtm, km;
            simdgroup_load(dtm, &sh_dt[sg * 8 * 32 + {cb * 8}], 32);
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 0}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 0}, dtm, km, S_reg_{kt0 + 0});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 8}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 1}, dtm, km, S_reg_{kt0 + 1});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 16}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 2}, dtm, km, S_reg_{kt0 + 2});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 24}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 3}, dtm, km, S_reg_{kt0 + 3});
        }}""")
        upd_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? float(k_base[size_t(tt) * qk_t_stride + {kb} + dl]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    store_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        store_parts.append(f"""
simdgroup_store(S_reg_{kt0 + 0}, &sh_x[sg * 8 * 32 + 0], 32);
simdgroup_store(S_reg_{kt0 + 1}, &sh_x[sg * 8 * 32 + 8], 32);
simdgroup_store(S_reg_{kt0 + 2}, &sh_x[sg * 8 * 32 + 16], 32);
simdgroup_store(S_reg_{kt0 + 3}, &sh_x[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {{
    int dvl = idx >> 5;
    int dkl = idx & 31;
    int gdv = dv_base + dvl;
    if (gdv < Dv) {{
        st_out_ptr[size_t(gdv) * Dk + {kb} + dkl] = static_cast<StT>(sh_x[idx]);
    }}
}}
threadgroup_barrier(mem_flags::mem_threadgroup);""")

    return f"""
constexpr int C = 32;
constexpr int kThreads = 128;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint dv_tile = thread_position_in_grid.y;
uint n = thread_position_in_grid.z;

int T = int(dims[0]);
int Nc = int(dims[1]);
uint b_idx = n / Hv;
uint hv_idx = n % Hv;
uint hk_idx = hv_idx / (Hv / Hk);
int dv_base = int(dv_tile) * 32;

threadgroup float sh_x[C * 32];
threadgroup float sh_dt[32 * C];
threadgroup float sh_head[C];
threadgroup float sh_tail[C];

int qk_t_stride = Hk * Dk;
int vy_t_stride = Hv * Dv;
auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto v_base = v + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
auto y_base = y + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;

{s_decls}
{init_block}

for (int c = 0; c < Nc; ++c) {{
    int t0 = c * C;
    size_t chunk_flat = size_t(n) * size_t(Nc) + size_t(c);

    if (int(tid) < C) {{
        sh_head[tid] = in_head[chunk_flat * C + tid];
        sh_tail[tid] = in_tail[chunk_flat * C + tid];
    }}

    {{
        simdgroup_matrix<float, 8, 8> acc_z_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{"".join(sk_parts)}
        simdgroup_store(acc_z_0, &sh_dt[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_z_1, &sh_dt[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_z_2, &sh_dt[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_z_3, &sh_dt[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        int dvl = idx >> 5;
        int ci = idx & 31;
        int tt = t0 + ci;
        int gdv = dv_base + dvl;
        float vv = (tt < T && gdv < Dv) ? float(v_base[size_t(tt) * vy_t_stride + gdv]) : 0.0f;
        sh_dt[idx] = vv - sh_head[ci] * sh_dt[idx];
        sh_x[idx] = in_Ab[chunk_flat * size_t(C * C) + idx];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {{
        simdgroup_matrix<float, 8, 8> acc_dt_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{chr(10).join(ab_muls)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc_dt_0, &sh_dt[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_dt_1, &sh_dt[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_dt_2, &sh_dt[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_dt_3, &sh_dt[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {{
        simdgroup_matrix<float, 8, 8> acc_y_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{"".join(sq_parts)}
        for (int idx = int(tid); idx < C * C; idx += kThreads) {{
            sh_x[idx] = in_QK_g[chunk_flat * size_t(C * C) + idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(qkg_muls)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc_y_0, &sh_x[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_y_1, &sh_x[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_y_2, &sh_x[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_y_3, &sh_x[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        int ci = idx >> 5;
        int dvl = idx & 31;
        int tt = t0 + ci;
        int gdv = dv_base + dvl;
        if (tt < T && gdv < Dv) {{
            y_base[size_t(tt) * vy_t_stride + gdv] = static_cast<InT>(sh_x[dvl * 32 + ci]);
        }}
    }}

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        sh_dt[idx] *= sh_tail[idx & 31];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cdec = in_chunk_decay[chunk_flat];
{decay_lines}
{"".join(upd_parts)}
}}

auto st_out_ptr = state_out + size_t(n) * size_t(Dv) * size_t(Dk);
{"".join(store_parts)}
"""


_GDN_CHUNK_WY_PREP_KERNEL: Any = None
_GDN_CHUNK_WY_SCAN_KERNELS: dict[tuple[bool, int], Any] = {}


def _get_gdn_chunk_wy_prep_kernel() -> Any:
    global _GDN_CHUNK_WY_PREP_KERNEL
    if _GDN_CHUNK_WY_PREP_KERNEL is None and mx.metal.is_available():
        _GDN_CHUNK_WY_PREP_KERNEL = mx.fast.metal_kernel(
            name="fast_gdn_chunk_wy_prep_c32",
            input_names=["q", "k", "g", "beta", "dims"],
            output_names=["out_Ab", "out_QK_g", "out_head", "out_tail", "out_chunk_decay"],
            header=_GDN_CHUNK_WY_HEADER,
            source=_GDN_CHUNK_WY_PREP_SOURCE,
        )
    return _GDN_CHUNK_WY_PREP_KERNEL


def _get_gdn_chunk_wy_scan_kernel(*, has_state: bool, dk: int = _GDN_CHUNK_WY_MAX_DK) -> Any:
    dk_i = int(dk)
    key = (bool(has_state), dk_i)
    kern = _GDN_CHUNK_WY_SCAN_KERNELS.get(key)
    if kern is None and mx.metal.is_available():
        in_names = ["q", "k", "v", "in_Ab", "in_QK_g", "in_head", "in_tail", "in_chunk_decay"]
        if key[0]:
            in_names.append("state_in")
        in_names.append("dims")
        kern = mx.fast.metal_kernel(
            name=f"fast_gdn_chunk_wy_scan_c32_d{dk_i}{'_s' if key[0] else '_z'}",
            input_names=in_names,
            output_names=["y", "state_out"],
            header=_GDN_CHUNK_WY_HEADER,
            source=_build_gdn_chunk_wy_scan_source(has_state=key[0], dk=dk_i),
        )
        _GDN_CHUNK_WY_SCAN_KERNELS[key] = kern
    return kern


def normalize_gdn_chunkwise_wy_mode(mode: bool | str) -> bool | str:
    """Validate and normalize `chunkwise_wy` (`bool`, `'auto'`, `'on'`, `'off'`, or aliases)."""
    if isinstance(mode, bool):
        return mode
    if isinstance(mode, str):
        norm = mode.strip().lower()
        if norm in ("on", "true", "1", "yes"):
            return "on"
        if norm in ("off", "false", "0", "no"):
            return "off"
        if norm == "auto":
            return "auto"
    raise ValueError(f"chunkwise_wy must be 'auto', 'on', 'off', or bool; got {mode!r}")


def gdn_chunkwise_wy_should_auto(
    *,
    t_len: int,
    dk: int,
    dv: int,
    batch_size: int = 1,
    state_mode: str = "fp32",
    apple10_nax: bool | None = None,
    has_seg_flags: bool = False,
) -> bool:
    """Auto-crossover policy for zero-spill Chunkwise WY GDN prefill (`fs-3b5m` / `fs-r4vz`).

    Stays fail-closed (`False`) on both Apple9 (M4 Pro) and Apple10 (M5 NAX):
    - **Apple9 (M4 Pro):** Live paired ABBA across 37 shapes in `fast-pplx`, `fast-qwen3`, and
      `fast-decision-models` (`B=1..8`, `T=128..4096`, FP16/BF16, unmasked & `seg_flags`,
      FP32/INT8/EF4) confirmed `0.400x–0.713x` vs register-resident `GdnDecodeShared` /
      `mx.fast.gated_delta_update`.
    - **Apple10 (Base M5, macOS 27.2.1, MLX 0.32.5, `fs-3b5m` Part B):** All 14 audited WY
      Metal variants compiled with `0 B` Apple10 Mach-O stack spill and `const_device_violation=False`
      (`prep` `8,720 B` TG, `scan` `8,448 B` TG), `y_SNR=93.3–132.3 dB`, FP32 `S_SNR=138.5–139.1 dB`,
      `int8_ef4` `S_SNR=66.99 dB` (exact match to `GdnDecodeShared`), `0.0` `seg_flags` cross-doc
      leak, and `swap_delta=-72.00 MiB`. Across 117 paired ABBA/ABC-CBA configurations
      (`B=1..16`, `T=128..4096`, `Hk in {8,16}`, `Hv in {16,32}`, `Dk=Dv=128`, FP16/BF16,
      carried & `state=None`, unmasked & `seg_flags`, `fp32`/`bf16`/`int8_blk32`/`int8_ef4`),
      **`0/117` reached the `>= 1.15x` auto-enable gate** (max `0.90x` vs `GdnDecodeShared`,
      max `0.69x` vs native `mx.fast.gated_delta_update`):
      * `fast-pplx` (`Hk=8, Hv=16, FP16`): `0.73x–0.90x` (`fp32`), `0.36x–0.73x` (`int8_blk32`),
        `0.61x–0.77x` (`seg_flags`) vs `GdnDecodeShared`.
      * `fast-pplx-0.6B` / `Kev-0.8B` (`Hk=16, Hv=16, FP16/BF16`): `0.73x–0.88x` vs
        `GdnDecodeShared`, `0.48x–0.69x` vs `mx.fast.gated_delta_update` (`0.68x` on `int8_blk32`).
      * `fast-qwen3` / `fast-qwen4` (`Hk=16, Hv=32, BF16`): `0.74x–0.82x` vs `GdnDecodeShared`
        and `0.46x–0.60x` vs `mx.fast.gated_delta_update` (`fp32`/`bf16`), and `0.16x–0.66x` vs
        fused `GdnDecodeShared` (`0.55x–0.92x` vs `mx.fast` + requant) on `int8_ef4`.
      Roofline cause: FP32 `simdgroup_matrix<float, 8, 8>` shares Apple10 FP32 SIMD ALUs with
      scalar `GdnDecodeShared` (no NAX matmul boost; at `B=8, T=1024, Hv=32`, `scan=15.69 ms`
      alone exceeds `GdnDecodeShared=14.41 ms`, plus `prep=2.89 ms` and `Ab`/`QK_g` DRAM traffic),
      native `mx.fast.gated_delta_update` (`8.54–8.69 ms`) uses reduced-precision NAX (`~60 dB`
      `S_SNR`), and `int8_*` modes incur unfused dequant/quant overhead vs register-fused
      `GdnDecodeShared`. Explicit `chunkwise_wy="on"` / `FAST_SILICON_GDN_CHUNKWISE_WY=1` remains
      supported for opt-in full-FP32 (`~139 dB`) chunked WY runs.
    """
    _ = (t_len, dk, dv, batch_size, state_mode, apple10_nax, has_seg_flags)
    return False


def resolve_gdn_chunkwise_wy(
    mode: bool | str = "auto",
    *,
    t_len: int,
    exact_order: bool,
    has_mask: bool,
    dk: int,
    dv: int,
    min_t: int = GDN_CHUNKWISE_WY_MIN_T,
    batch_size: int = 1,
    state_mode: str = "fp32",
    apple10_nax: bool | None = None,
    has_seg_flags: bool = False,
) -> bool:
    """Resolve whether to route GDN prefill through fused Chunkwise WY Metal kernels.

    Never engages when `exact_order=True`, `has_mask=True` (unmapped raw mask), `t_len < min_t`,
    or unsupported shapes. In `"auto"` mode, respects `FAST_SILICON_GDN_CHUNKWISE_WY` (or alias
    `FAST_SILICON_GDN_WY`), fails closed (`False`) on unrecognized env values, and delegates
    unset/`"auto"` to `gdn_chunkwise_wy_should_auto(...)`.
    """
    norm = normalize_gdn_chunkwise_wy_mode(mode)
    if isinstance(norm, bool):
        requested = norm
    elif norm == "on":
        requested = True
    elif norm == "off":
        requested = False
    else:
        env = os.environ.get("FAST_SILICON_GDN_CHUNKWISE_WY", "").strip().lower()
        if not env:
            env = os.environ.get("FAST_SILICON_GDN_WY", "").strip().lower()
        if env in ("1", "true", "on", "yes"):
            requested = True
        elif env in ("0", "false", "off", "no"):
            requested = False
        elif env in ("", "auto"):
            requested = gdn_chunkwise_wy_should_auto(
                t_len=int(t_len),
                dk=int(dk),
                dv=int(dv),
                batch_size=int(batch_size),
                state_mode=str(state_mode),
                apple10_nax=apple10_nax,
                has_seg_flags=bool(has_seg_flags),
            )
        else:
            requested = False

    if not requested:
        return False
    if exact_order or has_mask:
        return False
    if int(t_len) < int(min_t):
        return False
    if not (32 <= int(dk) <= _GDN_CHUNK_WY_MAX_DK and int(dk) % 32 == 0 and int(dv) >= 1):
        return False
    return True


def _gdn_chunkwise_wy_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g_f32: mx.array,
    beta_f32: mx.array,
    state_f32: mx.array | None,
    *,
    in_dtype: mx.Dtype,
    chunk_size: int = _GDN_CHUNK_WY_C,
) -> tuple[mx.array, mx.array]:
    """Exact FP32 Chunkwise WY reference (CPU/fallback) with strictly forward log-decay."""
    q_np = np.asarray(q.astype(mx.float32))  # guard: allow-fp32
    k_np = np.asarray(k.astype(mx.float32))  # guard: allow-fp32
    v_np = np.asarray(v.astype(mx.float32))  # guard: allow-fp32
    g_np = np.asarray(g_f32)
    b_np = np.asarray(beta_f32)
    b_sz, t_len, hk, dk = q_np.shape
    hv, dv = v_np.shape[2], v_np.shape[3]
    s_arr = (
        np.zeros((b_sz, hv, dv, dk), dtype=np.float32)
        if state_f32 is None
        else np.asarray(state_f32).copy()
    )
    y_arr = np.zeros((b_sz, t_len, hv, dv), dtype=np.float32)
    c_sz = int(chunk_size)
    n_chunks = (t_len + c_sz - 1) // c_sz
    ratio = hv // hk
    for b_i in range(b_sz):
        for hv_i in range(hv):
            hk_i = hv_i // ratio
            s_cur = s_arr[b_i, hv_i]
            for c_i in range(n_chunks):
                t0 = c_i * c_sz
                t1 = min(t_len, t0 + c_sz)
                seg_l = t1 - t0
                qc = np.zeros((c_sz, dk), dtype=np.float32)
                kc = np.zeros((c_sz, dk), dtype=np.float32)
                vc = np.zeros((c_sz, dv), dtype=np.float32)
                lg = np.zeros((c_sz,), dtype=np.float32)
                bc = np.zeros((c_sz,), dtype=np.float32)
                qc[:seg_l] = q_np[b_i, t0:t1, hk_i]
                kc[:seg_l] = k_np[b_i, t0:t1, hk_i]
                vc[:seg_l] = v_np[b_i, t0:t1, hv_i]
                g_seg = g_np[b_i, t0:t1, hv_i]
                lg[:seg_l] = np.where(
                    g_seg <= 0.0,
                    np.float32(_GDN_CHUNK_WY_ZERO_LOG_G),
                    np.log(np.maximum(g_seg, _TREE_WY_LOG_G_FLOOR)),
                )
                bc[:seg_l] = b_np[b_i, t0:t1, hv_i]

                kk = kc @ kc.T
                qk = qc @ kc.T
                m_mat = np.eye(c_sz, dtype=np.float32)
                qkg = np.zeros((c_sz, c_sz), dtype=np.float32)
                head = np.zeros((c_sz,), dtype=np.float32)
                tail = np.zeros((c_sz,), dtype=np.float32)
                for row_i in range(c_sz):
                    qkg[row_i, row_i] = qk[row_i, row_i]
                    acc_lg = 0.0
                    for col_j in range(row_i - 1, -1, -1):
                        acc_lg += float(lg[col_j + 1])
                        gam = 0.0 if acc_lg <= _GDN_CHUNK_WY_FTZ_LOG_G else math.exp(acc_lg)
                        m_mat[row_i, col_j] = bc[row_i] * gam * kk[row_i, col_j]
                        qkg[row_i, col_j] = gam * qk[row_i, col_j]
                        if row_i == c_sz - 1:
                            tail[col_j] = gam
                    h_lg = acc_lg + float(lg[0])
                    head[row_i] = 0.0 if h_lg <= _GDN_CHUNK_WY_FTZ_LOG_G else math.exp(h_lg)
                tail[c_sz - 1] = 1.0
                c_decay = float(head[c_sz - 1])

                a_inv = np.eye(c_sz, dtype=np.float32)
                for row_i in range(c_sz):
                    for col_j in range(row_i - 1, -1, -1):
                        a_inv[row_i, col_j] = -float(
                            np.dot(a_inv[row_i, col_j + 1 : row_i + 1], m_mat[col_j + 1 : row_i + 1, col_j])
                        )
                ab = a_inv * bc[None, :]
                delta = ab @ (vc - (kc @ s_cur.T) * head[:, None])
                y_c = (qc * head[:, None]) @ s_cur.T + qkg @ delta
                y_arr[b_i, t0:t1, hv_i] = y_c[:seg_l]
                s_cur = c_decay * s_cur + (delta * tail[:, None]).T @ kc
            s_arr[b_i, hv_i] = s_cur
    return mx.array(y_arr, dtype=mx.float32).astype(in_dtype), mx.array(s_arr, dtype=mx.float32)  # guard: allow-fp32


def gdn_chunkwise_wy_prefill(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    *,
    state_mode: str = "fp32",
    use_kernel: bool = True,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Run GatedDeltaNet prefill via zero-spill associative Metal Chunkwise WY (`C=32`, FP32 `g` & `S`).

    - Kernel 1 (`prep`, `0 B` spill, `8.7 KiB` TG): 4-SG parallel `KK^T`, `QK^T`, strictly-forward
      log-decay `Gamma` (with bitwise NaN propagation and `g <= 0 -> -1000` reset flush-to-zero),
      and SIMD-broadcast unit lower-triangular inversion `A_beta = M^{-1} * diag(beta)` without
      materializing `W` or `U`.
    - Kernel 2 (`scan`, `0 B` spill, `8.4 KiB` TG): holds `S` resident in named FP32
      `simdgroup_matrix<float, 8, 8>` registers across all `Nc` chunks with `.thread_elements()`
      scalar decay and associative `Delta^T = (V^T - (S @ K^T) * head) @ A_beta^T` + `10/16`
      lower-triangular MMA pruning (`4.5x` less intermediate DRAM than materialized `W`/`U`).
    """
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )
    if hv % hk != 0:
        raise ValueError(f"Hv ({hv}) must be divisible by Hk ({hk})")

    q_c = mx.contiguous(q)
    k_c = mx.contiguous(k if k.dtype == in_dtype else k.astype(in_dtype))
    v_c = mx.contiguous(v if v.dtype == in_dtype else v.astype(in_dtype))
    g_f32 = mx.contiguous(g if g.dtype == mx.float32 else g.astype(mx.float32))  # guard: allow-fp32
    beta_f32 = mx.contiguous(beta if beta.dtype == mx.float32 else beta.astype(mx.float32))  # guard: allow-fp32

    if state is None:
        state_f32: mx.array | None = None
    elif isinstance(state, tuple):
        state_f32 = mx.contiguous(dequantize_gdn_state(state, dtype=mx.float32))  # guard: allow-fp32
    else:
        state_f32 = mx.contiguous(state if state.dtype == mx.float32 else state.astype(mx.float32))  # guard: allow-fp32

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    can_metal = (
        use_kernel
        and on_gpu
        and 32 <= dk <= _GDN_CHUNK_WY_MAX_DK
        and (dk % 32 == 0)
        and dv >= 1
        and g_f32.ndim == 3
    )
    if not can_metal:
        y_fb, st_fb_f32 = _gdn_chunkwise_wy_fallback(
            q_c, k_c, v_c, g_f32, beta_f32, state_f32, in_dtype=in_dtype
        )
        return y_fb, _state_for_mode(b_sz, hv, dv, dk, st_fb_f32, mode)

    prep = _get_gdn_chunk_wy_prep_kernel()
    has_state = state_f32 is not None
    scan = _get_gdn_chunk_wy_scan_kernel(has_state=has_state, dk=dk)
    assert prep is not None and scan is not None

    c_sz = _GDN_CHUNK_WY_C
    n_chunks = (t_len + c_sz - 1) // c_sz
    n_heads = b_sz * hv
    dims = mx.array([t_len, n_chunks], dtype=mx.int32)

    ab_arr, qkg_arr, head_arr, tail_arr, cdec_arr = prep(  # guard: allow-fp32
        inputs=[q_c, k_c, g_f32, beta_f32, dims],
        template=[("InT", in_dtype), ("Dk", dk), ("Hk", hk), ("Hv", hv)],
        grid=(128, n_chunks, n_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (n_heads * n_chunks, c_sz, c_sz),
            (n_heads * n_chunks, c_sz, c_sz),
            (n_heads * n_chunks, c_sz),
            (n_heads * n_chunks, c_sz),
            (n_heads * n_chunks,),
        ],
        output_dtypes=[mx.float32] * 5,
    )

    st_out_dt = mx.bfloat16 if mode == "bf16" else mx.float32  # guard: allow-fp32
    scan_inputs: list[Any] = [q_c, k_c, v_c, ab_arr, qkg_arr, head_arr, tail_arr, cdec_arr]
    if has_state:
        assert state_f32 is not None
        scan_inputs.append(state_f32)
    scan_inputs.append(dims)

    y_out, st_out = scan(  # guard: allow-fp32
        inputs=scan_inputs,
        template=[("InT", in_dtype), ("StT", st_out_dt), ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv)],
        grid=(128, (dv + 31) // 32, n_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), (b_sz, hv, dv, dk)],
        output_dtypes=[in_dtype, st_out_dt],
    )
    if mode in GDN_BLK32_STATE_MODES:
        return y_out, _state_for_mode(b_sz, hv, dv, dk, st_out, mode)
    return y_out, st_out


__all__ = [
    "GDN_BLK32_STATE_MODES",
    "GDN_CHUNKWISE_WY_MIN_T",
    "GDN_EF4_DECAY",
    "RMSNormGated",
    "ReplaySsmRingBuffer",
    "VALID_GDN_STATE_MODES",
    "_effective_gdn_tile_rows",
    "apply_partial_rope_trig",
    "compute_gdn_gates",
    "dequantize_gdn_state",
    "dequantize_gdn_state_ef4",
    "dequantize_gdn_state_int8",
    "fused_gdn_pre_recurrence",
    "fused_sigmoid_attn_gate",
    "fused_swiglu",
    "gated_delta_update_fallback",
    "gdn_chunkwise_wy_prefill",
    "gdn_chunkwise_wy_should_auto",
    "gdn_delta_update",
    "gdn_delta_update_slot_indexed",
    "gdn_layer_state_mode",
    "gdn_replay_ssm_flush",
    "gdn_tree_wy_verify",
    "normalize_gdn_chunkwise_wy_mode",
    "normalize_gdn_state_mode",
    "normalize_gdn_qk",
    "normalize_gdn_qk_l2",
    "permute_q_proj_rows_to_q_gate",
    "quantize_gdn_state_blk32",
    "quantize_gdn_state_ef4",
    "quantize_gdn_state_int8",
    "resolve_gdn_chunkwise_wy",
    "resolve_gdn_state_mode",
    "split_linear_q_proj_to_q_gate",
]
