"""Threadgroup-staged `GdnDecodeShared` Metal kernels (`FP32`/`BF16`/`INT8 block-32`/`INT8+EF4`) and pure-MLX fallback.

`int8_ef4` is the `auto` quantized default for `B >= 8` (`B >= 4` on `<= 28 GB` hosts): block-32 `INT8` codes and
`BF16` scales identical to `int8_blk32`, plus the quantization residual of each element stored as a signed 4-bit nibble
in units of `scale / 14` (4 nibbles per `uint16`, `0.5 B/elem`, no extra scale arrays). The residual is added back
(times `GDN_EF4_DECAY`) when the state is loaded, so the recurrence sees roughly 12-bit state. Layer 0 stays `fp32`
(`gdn_layer_state_mode`), avoiding the `-21 dB` `int8_blk32` precision cliff; plain `int8_blk32` remains opt-in only.
"""

from __future__ import annotations

from functools import lru_cache, partial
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
            st[pb] = float4(
                static_cast<float>(rs[d0 + 0]),
                static_cast<float>(rs[d0 + 1]),
                static_cast<float>(rs[d0 + 2]),
                static_cast<float>(rs[d0 + 3]));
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
            ws[d0 + 0] = static_cast<StT>(v4.x);
            ws[d0 + 1] = static_cast<StT>(v4.y);
            ws[d0 + 2] = static_cast<StT>(v4.z);
            ws[d0 + 3] = static_cast<StT>(v4.w);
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
          threadgroup_barrier(mem_flags::mem_threadgroup);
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
          threadgroup_barrier(mem_flags::mem_threadgroup);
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
    y_out, state_out = kern(  # guard: allow-fp32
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
        grid=(128, (dv + 15) // 16, b_sz * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), state_in.shape],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, state_out


__all__ = [
    "GDN_BLK32_STATE_MODES",
    "GDN_EF4_DECAY",
    "RMSNormGated",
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
    "gdn_delta_update",
    "gdn_delta_update_slot_indexed",
    "gdn_layer_state_mode",
    "normalize_gdn_state_mode",
    "normalize_gdn_qk",
    "normalize_gdn_qk_l2",
    "permute_q_proj_rows_to_q_gate",
    "quantize_gdn_state_blk32",
    "quantize_gdn_state_ef4",
    "quantize_gdn_state_int8",
    "resolve_gdn_state_mode",
    "split_linear_q_proj_to_q_gate",
]
