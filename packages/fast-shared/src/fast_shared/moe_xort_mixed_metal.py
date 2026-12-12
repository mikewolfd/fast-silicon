"""Unified Offline-Permuted `oMX-XORT` Mixed Hot + XOR-Trellis MoE Metal Runtime.

Supports both uniform XOR-Trellis (`hot_format="none"`, `n_hot == 0`, e.g. `gpt-oss-120b`
`uniform-xort` `32.12 GiB` MVP) and offline-permuted mixed-precision MoE checkpoints
(`[0, n_hot)` hot experts in `"mxfp4"` or `"affine_q4_g64"` | `[n_hot, E)` cold experts in
`xort_g128_v1` `L in {12, 14, 16}`), sharing one exact ABI across `fast-gpt-oss`, `fast-qwen4`,
and `fast-gemma4`.

Tensor & ABI Contract:
  - Cold experts `[n_hot, E)` (`E_cold = E - n_hot`):
      * `packed`: `uint32` `(E_cold, N, n_g128 * 8)` where `n_g128 = ceil(K / 128)`
      * `meta`:   `uint32` `(E_cold, N, n_g128)` with boundary bits `[0..L-3]` and FP16 scale `[16..31]`
  - Hot experts `[0, n_hot)` (`E_hot = n_hot`):
      * `hot_format == "none"`: `n_hot == 0`, hot weight/scale/bias inputs may be `None`.
      * `hot_format == "mxfp4"`: MLX OCP MXFP4 (`group_size=32, bits=4`), `K % 32 == 0`:
          - `w_hot`: `uint32` `(E_hot, N, K // 8)` (8 little-endian E2M1 nibbles/word)
          - `s_hot`: `uint8`  `(E_hot, N, K // 32)` (OCP E8M0 exponent bytes)
      * `hot_format == "affine_q4_g64"`: MLX affine Q4 (`group_size=64, bits=4`), `K % 64 == 0`:
          - `w_hot`: `uint32` `(E_hot, N, K // 8)` (8 little-endian unsigned 4-bit nibbles/word)
          - `s_hot`: `bfloat16`/`float16` `(E_hot, N, K // 64)`
          - `b_hot`: `bfloat16`/`float16` `(E_hot, N, K // 64)`
  - `gate_up` Row Layout (`gu_layout`):
      * `"split"` (default, matching `fast-gpt-oss/model.py`, `fast-qwen4`, `fast-gemma4`):
        `N = 2 * I`, rows `[0 .. I-1]` are `gate_proj` and rows `[I .. 2*I-1]` are `up_proj`.
      * `"interleaved"`:
        `N = 2 * I`, even rows `2*i` are `gate_proj` and odd rows `2*i + 1` are `up_proj`.
  - Activations (`act`):
      * `"clamped_swiglu"`: `g = min(g, limit)`, `u = clamp(u, -limit, limit)`,
        `act = (u + 1.0) * g * sigmoid(alpha * g)` (default `limit=7.0, alpha=1.702`, exact `gpt-oss`).
      * `"swiglu"` (alias `"silu"`): `silu(g) * u`.
      * `"geglu"` (aliases `"gelu"`, `"gelu_approx"`, `"gelu_tanh"`): `gelu_tanh(g) * u`.
  - Biases & Weighted Combine:
      * Optional `gu_bias` `(E, 2*I)` (or separate `gate_bias` `(E, I)` + `up_bias` `(E, I)`) and
        optional `dn_bias` `(E, H)`.
      * When `scores` `(..., top_k)` is provided, combines `(dn + dn_bias) * scores` in FP32 and
        optionally adds to residual `h`, returning `bfloat16` `h` (matching `FastGptOssModel`).

Hardware Safety Invariants:
  - **0 B Mach-O Field-14 stack spill** and **`const_device_violation == False`** on both
    Apple9 (M4) and Apple10 (M5+): all read-only buffer helpers overload `const device` and
    `const constant`, with 0 B threadgroup SRAM and 0 barriers in QMV kernels.
  - **Bounded prefill dequant scratch (`<= 512 MiB` hard cap, `256 MiB` default):** `B > 1` /
    prefill NEVER allocates full `E`-expert dense dequantization; sparse active cold experts stay
    on zero-dequant Metal QMV while dense active cold experts are chunk-dequantized strictly under
    `prefill_dequant_max_bytes` so `E=128, M>=256` never OOMs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import struct
from typing import Any

import numpy as np

from .xor_trellis_metal import (
    DEFAULT_XORT_L,
    FP4_PALETTES,
    MASKS_BY_L,
    PAL16_FP4,
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    XORT_VALID_DEPTHS,
    _build_pal256_h2_np,
    _get_pal256_f16_dev,
    _select_xort_k_lanes,
    _validate_depth,
    _validate_positive_int,
    dequantize_xor_trellis_metal,
    dequantize_xor_trellis_np,
    validate_xort_g128_tensors,
)

VALID_HOT_FORMATS: tuple[str, ...] = ("none", "mxfp4", "affine_q4_g64")
VALID_MOE_ACTS: tuple[str, ...] = ("clamped_swiglu", "swiglu", "geglu")
VALID_GU_LAYOUTS: tuple[str, ...] = ("split", "interleaved")

DEFAULT_SWIGLU_LIMIT: float = 7.0
DEFAULT_SWIGLU_ALPHA: float = 1.702
DEFAULT_FUSED_GU_MAX_M: int = 16
DEFAULT_PREFILL_DEQUANT_MIN_M: int = 16
DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT: int = 8
DEFAULT_PREFILL_DEQUANT_MAX_BYTES: int = 256 * 1024 * 1024
HARD_MAX_PREFILL_DEQUANT_BYTES: int = 512 * 1024 * 1024

# Exact OCP MXFP4 E2M1 16-entry LUT (4-bit nibble -> float32)
E2M1_LUT_NP: np.ndarray = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
E2M1_LUT_NP.setflags(write=False)


# ---------------------------------------------------------------------------
# 1. Pure-Python / Pure-NumPy Validation & Exact FP32 Reference Oracle
# ---------------------------------------------------------------------------


def normalize_hot_format(hot_format: str | None) -> str:
    if hot_format is None:
        return "none"
    key = str(hot_format).strip().lower()
    if key in ("none", "", "uniform", "uniform_xort", "xort"):
        return "none"
    if key == "mxfp4":
        return "mxfp4"
    if key in ("affine_q4_g64", "q4_g64", "affine_q4", "q4"):
        return "affine_q4_g64"
    raise ValueError(
        f"Unsupported hot_format={hot_format!r}; expected one of {VALID_HOT_FORMATS}"
    )


def normalize_moe_act(act: str) -> str:
    key = str(act).strip().lower()
    if key in ("clamped_swiglu", "gpt_oss_swiglu", "gpt_oss"):
        return "clamped_swiglu"
    if key in ("swiglu", "silu"):
        return "swiglu"
    if key in ("geglu", "gelu", "gelu_approx", "gelu_tanh"):
        return "geglu"
    raise ValueError(
        f"Unsupported act={act!r}; expected one of {VALID_MOE_ACTS}"
    )


def normalize_gu_layout(gu_layout: str) -> str:
    key = str(gu_layout).strip().lower()
    if key in VALID_GU_LAYOUTS:
        return key
    raise ValueError(
        f"Unsupported gu_layout={gu_layout!r}; expected one of {VALID_GU_LAYOUTS}"
    )


def _validate_max_dequant_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, (int, np.integer)):
        raise ValueError(f"prefill_dequant_max_bytes must be an int, got {type(max_bytes).__name__}")
    val = int(max_bytes)
    if val <= 0:
        raise ValueError(f"prefill_dequant_max_bytes must be > 0, got {val}")
    if val > HARD_MAX_PREFILL_DEQUANT_BYTES:
        raise ValueError(
            f"prefill_dequant_max_bytes={val} exceeds hard ceiling {HARD_MAX_PREFILL_DEQUANT_BYTES} (512 MiB)"
        )
    return val


def dequantize_mxfp4_np(w_u32: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Bit-exact pure-NumPy FP32 dequantizer for MLX OCP MXFP4 (`group_size=32, bits=4`)."""
    w_arr = np.ascontiguousarray(w_u32, dtype=np.uint32)
    s_arr = np.ascontiguousarray(scales_u8, dtype=np.uint8)
    if w_arr.ndim < 2 or s_arr.shape[:-1] != w_arr.shape[:-1]:
        raise ValueError(f"Incompatible MXFP4 shapes: weight={w_arr.shape}, scales={s_arr.shape}")
    k_dim = int(w_arr.shape[-1]) * 8
    n_g32 = k_dim // 32
    if k_dim % 32 != 0 or int(s_arr.shape[-1]) != n_g32:
        raise ValueError(
            f"Incompatible MXFP4 K={k_dim} (n_g32={n_g32}) vs scales shape {s_arr.shape}"
        )
    prefix = w_arr.shape[:-1]
    raw_u8 = w_arr.view(np.uint8).reshape(*prefix, n_g32, 16)
    lo = E2M1_LUT_NP[raw_u8 & np.uint8(0x0F)]
    hi = E2M1_LUT_NP[(raw_u8 >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.stack([lo, hi], axis=-1).reshape(*prefix, n_g32, 32)
    e8m0_u32 = np.where(
        s_arr == np.uint8(0),
        np.uint32(0x00400000),
        s_arr.astype(np.uint32) << np.uint32(23),
    )
    scales_f32 = e8m0_u32.view(np.float32)
    return np.ascontiguousarray((vals * scales_f32[..., None]).reshape(*prefix, k_dim), dtype=np.float32)


def dequantize_affine_q4_g64_np(
    w_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Bit-exact pure-NumPy FP32 dequantizer for MLX affine Q4 (`group_size=64, bits=4`)."""
    w_arr = np.ascontiguousarray(w_u32, dtype=np.uint32)
    s_arr = np.asarray(scales, dtype=np.float32)
    b_arr = np.asarray(biases, dtype=np.float32)
    if w_arr.ndim < 2 or s_arr.shape != b_arr.shape or s_arr.shape[:-1] != w_arr.shape[:-1]:
        raise ValueError(
            f"Incompatible affine_q4_g64 shapes: weight={w_arr.shape}, scales={s_arr.shape}, biases={b_arr.shape}"
        )
    k_dim = int(w_arr.shape[-1]) * 8
    n_g64 = k_dim // 64
    if k_dim % 64 != 0 or int(s_arr.shape[-1]) != n_g64:
        raise ValueError(
            f"Incompatible affine_q4_g64 K={k_dim} (n_g64={n_g64}) vs scales shape {s_arr.shape}"
        )
    prefix = w_arr.shape[:-1]
    shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4)).reshape((1,) * w_arr.ndim + (8,))
    nibbles = ((w_arr[..., None] >> shifts) & np.uint32(0xF)).astype(np.float32)
    nibbles = nibbles.reshape(*prefix, n_g64, 64)
    out = nibbles * s_arr[..., None] + b_arr[..., None]
    return np.ascontiguousarray(out.reshape(*prefix, k_dim), dtype=np.float32)


def apply_moe_act_np(
    gu_f32: np.ndarray,
    *,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
) -> np.ndarray:
    """Exact FP32 NumPy reference activation matching Metal fused & unfused kernels."""
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    arr = np.asarray(gu_f32, dtype=np.float32)
    if arr.shape[-1] % 2 != 0:
        raise ValueError(f"gate_up last dim must be even, got {arr.shape}")
    if lay == "split":
        half_n = int(arr.shape[-1]) // 2
        g = arr[..., :half_n].astype(np.float64)
        u = arr[..., half_n:].astype(np.float64)
    else:
        g = arr[..., 0::2].astype(np.float64)
        u = arr[..., 1::2].astype(np.float64)

    if act_n == "clamped_swiglu":
        gc = np.minimum(g, float(swiglu_limit))
        uc = np.clip(u, -float(swiglu_limit), float(swiglu_limit))
        sig = 1.0 / (1.0 + np.exp(-np.clip(gc * float(swiglu_alpha), -80.0, 80.0)))
        out = (uc + 1.0) * (gc * sig)
    elif act_n == "swiglu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))
        out = (g * sig) * u
    else:
        inner = 0.7978845608028654 * (g + 0.044715 * (g * g * g))
        out = (0.5 * g * (1.0 + np.tanh(inner))) * u
    return out.astype(np.float32)


def reference_omx_xort_moe_np(
    x: np.ndarray,
    experts: np.ndarray,
    *,
    k_dim: int,
    interm_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    gu_w_hot: np.ndarray | None = None,
    gu_s_hot: np.ndarray | None = None,
    gu_b_hot: np.ndarray | None = None,
    gu_xort_packed: np.ndarray | None = None,
    gu_xort_meta: np.ndarray | None = None,
    dn_w_hot: np.ndarray | None = None,
    dn_s_hot: np.ndarray | None = None,
    dn_b_hot: np.ndarray | None = None,
    dn_xort_packed: np.ndarray | None = None,
    dn_xort_meta: np.ndarray | None = None,
    gu_bias: np.ndarray | None = None,
    dn_bias: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    residual: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP32 NumPy reference for offline-permuted `oMX-XORT` MoE SwitchGLU."""
    hfmt = normalize_hot_format(hot_format)
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    i_i = _validate_positive_int(interm_dim, "interm_dim")
    nh = int(n_hot)

    x_f32 = np.asarray(x, dtype=np.float32)
    eids = np.asarray(experts, dtype=np.int64)
    top_k = int(eids.shape[-1])
    x_2d = x_f32.reshape(-1, k_i)
    eids_2d = eids.reshape(-1, top_k)
    m_tok = int(x_2d.shape[0])

    # Dequantize only experts referenced by `experts` so E=128 references stay fast and bounded
    uniq_e = sorted(set(int(e) for e in eids_2d.reshape(-1).tolist()))
    gu_map: dict[int, np.ndarray] = {}
    dn_map: dict[int, np.ndarray] = {}
    for e in uniq_e:
        if e < nh:
            if hfmt == "mxfp4":
                assert gu_w_hot is not None and gu_s_hot is not None
                assert dn_w_hot is not None and dn_s_hot is not None
                gu_map[e] = dequantize_mxfp4_np(gu_w_hot[e : e + 1], gu_s_hot[e : e + 1])[0]
                dn_map[e] = dequantize_mxfp4_np(dn_w_hot[e : e + 1], dn_s_hot[e : e + 1])[0]
            elif hfmt == "affine_q4_g64":
                assert gu_w_hot is not None and gu_s_hot is not None and gu_b_hot is not None
                assert dn_w_hot is not None and dn_s_hot is not None and dn_b_hot is not None
                gu_map[e] = dequantize_affine_q4_g64_np(
                    gu_w_hot[e : e + 1], gu_s_hot[e : e + 1], gu_b_hot[e : e + 1]
                )[0]
                dn_map[e] = dequantize_affine_q4_g64_np(
                    dn_w_hot[e : e + 1], dn_s_hot[e : e + 1], dn_b_hot[e : e + 1]
                )[0]
            else:
                raise ValueError(f"Expert {e} < n_hot={nh} requires hot_format != 'none'")
        else:
            ce = e - nh
            assert gu_xort_packed is not None and gu_xort_meta is not None
            assert dn_xort_packed is not None and dn_xort_meta is not None
            gu_map[e] = dequantize_xor_trellis_np(
                gu_xort_packed[ce : ce + 1], gu_xort_meta[ce : ce + 1], K=k_i, L=depth
            )[0]
            dn_map[e] = dequantize_xor_trellis_np(
                dn_xort_packed[ce : ce + 1], dn_xort_meta[ce : ce + 1], K=i_i, L=depth
            )[0]

    gu_b_np = None if gu_bias is None else np.asarray(gu_bias, dtype=np.float32)
    dn_b_np = None if dn_bias is None else np.asarray(dn_bias, dtype=np.float32)

    out_per_exp = np.empty((m_tok, top_k, k_i), dtype=np.float32)
    for t in range(m_tok):
        xt = x_2d[t]
        for s in range(top_k):
            e = int(eids_2d[t, s])
            gu = xt @ gu_map[e].T
            if gu_b_np is not None:
                gu = gu + gu_b_np[e]
            mid = apply_moe_act_np(
                gu,
                act=act_n,
                gu_layout=lay,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
            )
            dn = mid @ dn_map[e].T
            if dn_b_np is not None:
                dn = dn + dn_b_np[e]
            out_per_exp[t, s] = dn

    if scores is None:
        return out_per_exp.reshape(*eids.shape, k_i)

    sc_f32 = np.asarray(scores, dtype=np.float32).reshape(m_tok, top_k, 1)
    comb = np.sum(out_per_exp * sc_f32, axis=1).reshape(*eids.shape[:-1], k_i)
    if residual is not None:
        comb = np.asarray(residual, dtype=np.float32) + comb
    return comb.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Lazy MLX Helpers & `const_device`-Safe Zero-Spill Metal Header
# ---------------------------------------------------------------------------

_MX_MOD: Any | None = None
_METAL_AVAILABLE: bool | None = None
_DTYPE_TAG_MAP: dict[Any, str] | None = None
_PARAMS_CACHE: dict[tuple[int, ...], Any] = {}
_LHS_REPEAT_CACHE: dict[tuple[int, int], Any] = {}
_OMX_QMV_KERNELS: dict[tuple[Any, ...], Any] = {}
_OMX_FUSED_GU_KERNELS: dict[tuple[Any, ...], Any] = {}
_COMPILED_ACT_CACHE: dict[tuple[Any, ...], Any] = {}
_COMPILED_COMBINE_CACHE: dict[bool, Any] = {}


def _import_mlx() -> Any:
    global _MX_MOD, _DTYPE_TAG_MAP
    if _MX_MOD is None:
        import mlx.core as mx

        _MX_MOD = mx
        _DTYPE_TAG_MAP = {
            mx.float16: "f16",
            mx.bfloat16: "bf16",
            mx.float32: "f32",
        }
    return _MX_MOD


def _metal_active(mx: Any | None = None) -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return False
    val2 = os.environ.get("FAST_SILICON_DISABLE_OMX_XORT_METAL", "").strip().lower()
    if val2 in ("1", "true", "yes", "on"):
        return False
    if mx is None:
        mx = _import_mlx()
    global _METAL_AVAILABLE
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE and mx.default_device() == mx.gpu


def supports_windowed_xort_prefill(mx: Any) -> bool:
    """Only the M4 Pro Metal path has end-to-end parity and timing coverage."""
    return _metal_active(mx) and mx.device_info().get("device_name") == "Apple M4 Pro"


def _dtype_tag(mx: Any, dtype: Any) -> str:
    if _DTYPE_TAG_MAP is not None:
        tag = _DTYPE_TAG_MAP.get(dtype)
        if tag is not None:
            return tag
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported float dtype {dtype}; expected float16, bfloat16, or float32")


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _get_u32_params(mx: Any, *vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
        if len(_PARAMS_CACHE) < 512:
            _PARAMS_CACHE[key] = arr
    return arr


def _get_lhs_repeat(mx: Any, b_dim: int, top_k: int) -> Any:
    key = (int(b_dim), int(top_k))
    arr = _LHS_REPEAT_CACHE.get(key)
    if arr is None:
        arr = mx.repeat(mx.arange(b_dim, dtype=mx.uint32), top_k)
        mx.eval(arr)  # guard: allow-eval
        if len(_LHS_REPEAT_CACHE) < 128:
            _LHS_REPEAT_CACHE[key] = arr
    return arr


_OMX_XORT_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

// Overloaded `device`/`constant` pointer adapters (zero `const_device_violation` on <= 4 KiB buffers)
inline const device uint4* _as_u32x4(const device uint* p) { return (const device uint4*)p; }
inline const constant uint4* _as_u32x4(const constant uint* p) { return (const constant uint4*)p; }
inline const device half2* _as_h2(const device half* p) { return (const device half2*)p; }
inline const constant half2* _as_h2(const constant half* p) { return (const constant half2*)p; }

inline float4 _load_x4(const device half* p) {
    half4 h = *(const device half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}
inline float4 _load_x4(const constant half* p) {
    half4 h = *(const constant half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}
inline float4 _load_x4(const device bfloat16_t* p) {
    uint2 raw = *(const device uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}
inline float4 _load_x4(const constant bfloat16_t* p) {
    uint2 raw = *(const constant uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}
inline float4 _load_x4(const device float* p) { return *(const device float4*)p; }
inline float4 _load_x4(const constant float* p) { return *(const constant float4*)p; }

template <typename XPtr>
inline float4 _load_x4_masked(XPtr x_base, uint col, uint K) {
    if (((K & 3u) == 0u) && (col + 4u <= K)) {
        return _load_x4(x_base + col);
    }
    return float4(
        (col + 0u < K) ? float(x_base[col + 0u]) : 0.0f,
        (col + 1u < K) ? float(x_base[col + 1u]) : 0.0f,
        (col + 2u < K) ? float(x_base[col + 2u]) : 0.0f,
        (col + 3u < K) ? float(x_base[col + 3u]) : 0.0f
    );
}

// Exact OCP MXFP4 E2M1 LUT & E8M0 scale decoder
constant half kOMX_E2M1_LUT[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline float4 _unpack4_e2m1_f4(uint packed16) {
    return float4(
        float(kOMX_E2M1_LUT[(packed16      ) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >>  4) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >>  8) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >> 12) & 0xFu])
    );
}

inline float _e8m0_to_float(uchar s) {
    return (s == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(s) << 23);
}

template <typename XPtr>
inline float _dot_mxfp4_32(uint4 w128, uchar e8m0, XPtr x_blk) {
    float4 acc = float4(0.0f);
    acc = fma(_unpack4_e2m1_f4(w128.x & 0xFFFFu), _load_x4(x_blk +  0u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.x >> 16),     _load_x4(x_blk +  4u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.y & 0xFFFFu), _load_x4(x_blk +  8u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.y >> 16),     _load_x4(x_blk + 12u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.z & 0xFFFFu), _load_x4(x_blk + 16u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.z >> 16),     _load_x4(x_blk + 20u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.w & 0xFFFFu), _load_x4(x_blk + 24u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.w >> 16),     _load_x4(x_blk + 28u), acc);
    return ((acc.x + acc.y) + (acc.z + acc.w)) * _e8m0_to_float(e8m0);
}

inline float4 _unpack4_u4_f4(uint packed16) {
    return float4(
        float((packed16      ) & 0xFu),
        float((packed16 >>  4) & 0xFu),
        float((packed16 >>  8) & 0xFu),
        float((packed16 >> 12) & 0xFu)
    );
}

inline float _dot_u4_16_x(uint2 w64, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 acc = float4(0.0f);
    acc = fma(_unpack4_u4_f4(w64.x & 0xFFFFu), x0, acc);
    acc = fma(_unpack4_u4_f4(w64.x >> 16),     x1, acc);
    acc = fma(_unpack4_u4_f4(w64.y & 0xFFFFu), x2, acc);
    acc = fma(_unpack4_u4_f4(w64.y >> 16),     x3, acc);
    return (acc.x + acc.y) + (acc.z + acc.w);
}

inline const device uint2* _as_u32x2(const device uint* p) { return (const device uint2*)p; }
inline const constant uint2* _as_u32x2(const constant uint* p) { return (const constant uint2*)p; }

// Word-parallel u64 funnel-shift XOR-Trellis decoders (exact match to xor_trellis_metal.py)
inline void _omx_xort_u64_l16(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    uint s1  = uint(S >>  1u);
    uint s2  = uint(S >>  2u);
    uint s4  = uint(S >>  4u);
    uint s5  = uint(S >>  5u);
    uint s7  = uint(S >>  7u);
    uint s9  = uint(S >>  9u);
    uint s11 = uint(S >> 11u);
    uint s13 = uint(S >> 13u);
    uint s14 = uint(S >> 14u);
    P = s2 ^ s5 ^ s9 ^ s14;
    uint t7_11 = s7 ^ s11;
    uint q0 = s4 ^ s13 ^ t7_11;
    uint q1 = s1 ^ s14 ^ t7_11;
    Bp = w_lo ^ ((q0 & 0x55555555u) | (q1 & 0xAAAAAAAAu));
}

inline void _omx_xort_u64_l14(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    P = uint(S >> 2u) ^ uint(S >> 5u) ^ uint(S >> 9u);
    uint t7_11 = uint(S >> 7u) ^ uint(S >> 11u);
    uint q0 = uint(S >> 4u) ^ uint(S >> 13u) ^ t7_11;
    uint q1 = uint(S >> 1u) ^ t7_11;
    Bp = w_lo ^ ((q0 & 0x55555555u) | (q1 & 0xAAAAAAAAu));
}

inline void _omx_xort_u64_l12(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    uint s2  = uint(S >>  2u);
    uint s3  = uint(S >>  3u);
    uint s5  = uint(S >>  5u);
    uint s7  = uint(S >>  7u);
    uint s8  = uint(S >>  8u);
    uint s10 = uint(S >> 10u);
    uint s2_10 = s2 ^ s10;
    P  = s2_10 ^ s3 ^ s7;
    Bp = w_lo ^ s2_10 ^ s5 ^ s8;
}

inline float _act_clamped_swiglu_f32(float g, float u, float limit, float alpha) {
    float gc = min(g, limit);
    float uc = clamp(u, -limit, limit);
    return (uc + 1.0f) * (gc / (1.0f + metal::precise::exp(-gc * alpha)));
}

inline float _act_swiglu_f32(float g, float u) {
    return (g / (1.0f + metal::precise::exp(-g))) * u;
}

inline float _act_geglu_f32(float g, float u) {
    float g3 = g * g * g;
    float inner = 0.7978845608028654f * metal::fma(0.044715f, g3, g);
    return (0.5f * g * (1.0f + metal::tanh(inner))) * u;
}
"""


# ---------------------------------------------------------------------------
# 3. Code Generators for Zero-Spill Mixed Hot + XORT QMV & Fused Gate-Up-Act
# ---------------------------------------------------------------------------


def _emit_xort_loop_body(
    *,
    L: int,
    row_vars: tuple[str, ...],
    acc_vars: tuple[str, ...],
    groups_per_step: int,
    k_mod64: bool,
    eid_expr: str,
    n_expr: str,
    task_suffixes: tuple[str, ...] = ("",),
) -> str:
    """Emit zero-SRAM, zero-barrier, zero-spill `xort_g128` accumulation loop for 1 or 2 rows."""
    # Tasks sharing a weight block retain independent FP32 accumulators.
    if not k_mod64 and task_suffixes != ("",):
        raise ValueError("Grouped XORT decode requires K divisible by 64")
    wfn = f"_omx_xort_u64_l{L}"
    bmask_hex = {16: "0x3FFFu", 14: "0xFFFu", 12: "0x3FFu"}[L]
    rn = len(row_vars)
    lines: list[str] = [
        f"        const uint cid = {eid_expr};",
        f"        auto w_exp = packed + (size_t)cid * ((size_t){n_expr} * n_g128 * 8u);",
        f"        auto meta_exp = meta + (size_t)cid * ((size_t){n_expr} * n_g128);",
        "        auto pal2 = _as_h2(pal_dev);",
        f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
        "            uint g = g_base + g_in_step;",
        "            bool g_valid = (g < n_g128);",
        "            uint g_clamped = g_valid ? g : 0u;",
        "            uint col_base = g_clamped * 128u + sub2 * 64u;",
    ]
    if k_mod64:
        lines.append("            bool col_valid = g_valid && (col_base < K);")
        lines.append("            float g_mask = col_valid ? 1.0f : 0.0f;")
        for t in task_suffixes:
            lines.append(f"            auto x_lane{t} = x_ptr{t} + (col_valid ? col_base : 0u);")
    else:
        lines.append("            float g_mask = g_valid ? 1.0f : 0.0f;")
        lines.append("            auto x_lane = x_ptr + col_base;")
        lines.append("            (void)x_lane;")

    for r in range(rn):
        rv = row_vars[r]
        lines.append(f"            auto p_{r} = w_exp + ((size_t){rv} * n_g128 + g_clamped) * 8u;")
        lines.append(f"            uint4 qv_{r} = *(_as_u32x4(p_{r}) + sub2);")
        lines.append(f"            uint w0_{r} = qv_{r}.x, w1_{r} = qv_{r}.y, w2_{r} = qv_{r}.z, w3_{r} = qv_{r}.w;")
        lines.append(f"            uint meta_{r} = meta_exp[(size_t){rv} * n_g128 + g_clamped];")
        lines.append(f"            uint peer_w0_{r} = simd_shuffle_xor(w0_{r}, 1u);")
        lines.append(f"            uint wnext_{r} = (sub2 == 0u) ? peer_w0_{r} : (meta_{r} & {bmask_hex});")
        lines.append(f"            float sc_{r} = float(as_type<half>(ushort(meta_{r} >> 16))) * g_mask;")
        for t in task_suffixes:
            lines.append(f"            float4 dot4_{r}{t} = float4(0.0f);")

    comps = ("x", "y", "z", "w")
    if k_mod64:
        for wi in range(4):
            lines.append(f"            {{ // w{wi}")
            for r in range(rn):
                w_lo = f"w{wi}_{r}"
                w_hi = f"w{wi + 1}_{r}" if wi < 3 else f"wnext_{r}"
                lines.append(f"                uint P_{r}, Bp_{r}; {wfn}({w_lo}, {w_hi}, P_{r}, Bp_{r});")
                lines.append(
                    f"                uchar4 ie_{r} = as_type<uchar4>((P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u));"
                )
                lines.append(
                    f"                uchar4 io_{r} = as_type<uchar4>(((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u));"
                )
            for ci in range(4):
                col_off = wi * 16 + ci * 4
                cc = comps[ci]
                lines.append("                {")
                for t in task_suffixes:
                    lines.append(f"                    float4 xv{t} = _load_x4(x_lane{t} + {col_off}u);")
                for r in range(rn):
                    lines.append(f"                    half2 a_{r} = pal2[ie_{r}.{cc}]; half2 b_{r} = pal2[io_{r}.{cc}];")
                    for t in task_suffixes:
                        lines.append(
                            f"                    dot4_{r}{t} = fma(float4(float(a_{r}.x), float(a_{r}.y), "
                            f"float(b_{r}.x), float(b_{r}.y)), xv{t}, dot4_{r}{t});"
                        )
                lines.append("                }")
            lines.append("            }")
    else:
        # Compact non-unrolled loop for arbitrary K % 64 != 0 (0 B register spill)
        lines.append("            for (uint wi = 0u; wi < 4u; ++wi) {")
        lines.append("                uint w_col = col_base + wi * 16u;")
        for r in range(rn):
            lines.append(
                f"                uint wlo_{r} = (wi == 0u) ? w0_{r} : ((wi == 1u) ? w1_{r} : ((wi == 2u) ? w2_{r} : w3_{r}));"
            )
            lines.append(
                f"                uint whi_{r} = (wi == 0u) ? w1_{r} : ((wi == 1u) ? w2_{r} : ((wi == 2u) ? w3_{r} : wnext_{r}));"
            )
            lines.append(f"                uint P_{r}, Bp_{r}; {wfn}(wlo_{r}, whi_{r}, P_{r}, Bp_{r});")
            lines.append(
                f"                uint ie_u_{r} = (P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u);"
            )
            lines.append(
                f"                uint io_u_{r} = ((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u);"
            )
        lines.append("                for (uint ci = 0u; ci < 4u; ++ci) {")
        lines.append("                    uint sh = ci * 8u;")
        lines.append("                    float4 xv = _load_x4_masked(x_ptr, w_col + ci * 4u, K);")
        for r in range(rn):
            lines.append(
                f"                    half2 a_{r} = pal2[(ie_u_{r} >> sh) & 0xFFu];"
                f" half2 b_{r} = pal2[(io_u_{r} >> sh) & 0xFFu];"
            )
            lines.append(
                f"                    dot4_{r} = fma(float4(float(a_{r}.x), float(a_{r}.y), float(b_{r}.x), float(b_{r}.y)), xv, dot4_{r});"
            )
        lines.append("                }")
        lines.append("            }")

    for r in range(rn):
        for t in task_suffixes:
            dot = f"dot4_{r}{t}"
            av = acc_vars[r] + t
            lines.append(f"            float ds_{r}{t} = ({dot}.x + {dot}.y) + ({dot}.z + {dot}.w);")
            lines.append(f"            {av} = fma(ds_{r}{t}, sc_{r}, {av});")
    lines.append("        }")
    return "\n".join(lines)


def _emit_hot_loop_body(
    *,
    hot_format: str,
    row_vars: tuple[str, ...],
    acc_vars: tuple[str, ...],
    groups_per_step: int,
    n_expr: str,
) -> str:
    """Emit zero-SRAM hot-expert accumulation loop (`mxfp4` or `affine_q4_g64`) on 64-weight lanes."""
    rn = len(row_vars)
    if hot_format == "mxfp4":
        lines = [
            "        const uint n_g32 = K >> 5;",
            f"        auto w_h_exp = _as_u32x4(w_hot + (size_t)eid * ((size_t){n_expr} * n_g32 * 4u));",
            f"        auto s_h_exp = s_hot + (size_t)eid * ((size_t){n_expr} * n_g32);",
            f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
            "            uint blk0 = (g_base + g_in_step) * 4u + sub2 * 2u;",
            "            if (blk0 < n_g32) {",
            "                auto x0 = x_ptr + blk0 * 32u;",
        ]
        for r in range(rn):
            rv, av = row_vars[r], acc_vars[r]
            lines.append(f"                size_t idx0_{r} = (size_t){rv} * n_g32 + blk0;")
            lines.append(f"                {av} += _dot_mxfp4_32(w_h_exp[idx0_{r}], s_h_exp[idx0_{r}], x0);")
        lines.append("            }")
        lines.append("            uint blk1 = blk0 + 1u;")
        lines.append("            if (blk1 < n_g32) {")
        lines.append("                auto x1 = x_ptr + blk1 * 32u;")
        for r in range(rn):
            rv, av = row_vars[r], acc_vars[r]
            lines.append(f"                size_t idx1_{r} = (size_t){rv} * n_g32 + blk1;")
            lines.append(f"                {av} += _dot_mxfp4_32(w_h_exp[idx1_{r}], s_h_exp[idx1_{r}], x1);")
        lines.append("            }")
        lines.append("        }")
        return "\n".join(lines)

    if hot_format == "affine_q4_g64":
        lines = [
            "        const uint n_g64 = K >> 6;",
            f"        auto w_h_exp = _as_u32x2(w_hot + (size_t)eid * ((size_t){n_expr} * n_g64 * 8u));",
            f"        auto s_h_exp = s_hot + (size_t)eid * ((size_t){n_expr} * n_g64);",
            f"        auto b_h_exp = b_hot + (size_t)eid * ((size_t){n_expr} * n_g64);",
            f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
            "            uint blk = (g_base + g_in_step) * 2u + sub2;",
            "            if (blk < n_g64) {",
            "                auto x_blk = x_ptr + blk * 64u;",
        ]
        for r in range(rn):
            rv = row_vars[r]
            lines.append(f"                size_t gidx_{r} = (size_t){rv} * n_g64 + blk;")
            lines.append(f"                size_t wbase_{r} = gidx_{r} * 4u;")
            lines.append(f"                float dq_{r} = 0.0f;")
        lines.append("                float sx_blk = 0.0f;")
        lines.append("                #pragma clang loop unroll(disable)")
        lines.append("                for (uint c = 0u; c < 4u; ++c) {")
        lines.append("                    auto xc = x_blk + c * 16u;")
        lines.append("                    float4 x0 = _load_x4(xc + 0u), x1 = _load_x4(xc + 4u);")
        lines.append("                    float4 x2 = _load_x4(xc + 8u), x3 = _load_x4(xc + 12u);")
        lines.append("                    float4 sx4 = (x0 + x1) + (x2 + x3);")
        lines.append("                    sx_blk += (sx4.x + sx4.y) + (sx4.z + sx4.w);")
        for r in range(rn):
            lines.append(f"                    dq_{r} += _dot_u4_16_x(w_h_exp[wbase_{r} + c], x0, x1, x2, x3);")
        lines.append("                }")
        for r in range(rn):
            av = acc_vars[r]
            lines.append(
                f"                {av} = fma(float(s_h_exp[gidx_{r}]), dq_{r}, fma(float(b_h_exp[gidx_{r}]), sx_blk, {av}));"
            )
        lines.append("            }")
        lines.append("        }")
        return "\n".join(lines)

    raise ValueError(f"Unsupported hot_format={hot_format!r}")


def _emit_k_reduce(acc_vars: tuple[str, ...], k_lanes: int) -> str:
    if k_lanes == 32:
        return "\n".join(f"    {av} = simd_sum({av});" for av in acc_vars)
    lines: list[str] = []
    step = k_lanes >> 1
    while step >= 1:
        for av in acc_vars:
            lines.append(f"    {av} += simd_shuffle_xor({av}, {step});")
        step >>= 1
    return "\n".join(lines)


def _get_omx_xort_qmv_kernel(
    mx: Any,
    *,
    L: int,
    hot_format: str,
    k_lanes: int,
    rn: int,
    tg_simds: int,
    k_mod64: bool,
    has_bias: bool,
    dtype_tag: str,
) -> Any:
    key = (L, hot_format, k_lanes, rn, tg_simds, k_mod64, has_bias, dtype_tag)
    kern = _OMX_QMV_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    groups_per_step = k_lanes // 2

    row_vars = tuple(f"r{r}_idx" for r in range(rn))
    acc_vars = tuple(f"acc{r}" for r in range(rn))
    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "    float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"

    if hot_format == "none":
        in_names = ["x", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        body_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid",
            n_expr="N",
        )
    elif hot_format == "mxfp4":
        in_names = ["x", "w_hot", "s_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="mxfp4",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "affine_q4_g64":
        in_names = ["x", "w_hot", "s_hot", "b_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="affine_q4_g64",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    else:
        raise ValueError(f"Unsupported hot_format={hot_format!r}")

    reduce_code = _emit_k_reduce(acc_vars, k_lanes)
    store_lines: list[str] = []
    for r in range(rn):
        if has_bias:
            store_lines.append(
                f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r} + float(bias[(size_t)eid * N + row0 + {r}u]));"
            )
        else:
            store_lines.append(
                f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
            )

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];
    uint n_hot = params[3];
    (void)n_hot;
    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
{row_decls}
    uint tok = lhs_indices[task_idx];
    uint eid = rhs_indices[task_idx];
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u;
    uint g_in_step = lane_k >> 1;
    auto x_ptr = x + (size_t)tok * K;
{acc_decls}
{body_code}
{reduce_code}
    if (lane_k == 0u && row0 < N) {{
        device T* y_ptr = out + (size_t)task_idx * N;
{chr(10).join(store_lines)}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"omx_xort_qmv_l{L}_{hot_format}_kl{k_lanes}_rn{rn}_sg{tg_simds}_m64{int(k_mod64)}_b{int(has_bias)}_{dtype_tag}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=_OMX_XORT_HEADER,
        ensure_row_contiguous=True,
    )
    _OMX_QMV_KERNELS[key] = kern
    return kern


def _get_omx_xort_fused_gu_act_kernel(
    mx: Any,
    *,
    L: int,
    hot_format: str,
    act: str,
    gu_layout: str,
    k_lanes: int,
    tg_simds: int,
    k_mod64: bool,
    has_bias: bool,
    dtype_tag: str,
) -> Any:
    key = (L, hot_format, act, gu_layout, k_lanes, tg_simds, k_mod64, has_bias, dtype_tag)
    kern = _OMX_FUSED_GU_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    groups_per_step = k_lanes // 2

    if gu_layout == "split":
        row_decls = (
            "    uint row_g = min(out_i, I_dim - 1u);\n"
            "    uint row_u = row_g + I_dim;"
        )
    else:
        row_decls = (
            "    uint row_g = min(out_i, I_dim - 1u) * 2u;\n"
            "    uint row_u = row_g + 1u;"
        )

    row_vars = ("row_g", "row_u")
    acc_vars = ("acc_g", "acc_u")

    if hot_format == "none":
        in_names = ["x", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        body_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid",
            n_expr="N2",
        )
    elif hot_format == "mxfp4":
        in_names = ["x", "w_hot", "s_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="mxfp4",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N2",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N2",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "affine_q4_g64":
        in_names = ["x", "w_hot", "s_hot", "b_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="affine_q4_g64",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N2",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N2",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    else:
        raise ValueError(f"Unsupported hot_format={hot_format!r}")

    reduce_code = _emit_k_reduce(acc_vars, k_lanes)
    if has_bias:
        bias_add = (
            "        acc_g += float(bias[(size_t)eid * N2 + row_g]);\n"
            "        acc_u += float(bias[(size_t)eid * N2 + row_u]);\n"
        )
    else:
        bias_add = ""

    if act == "clamped_swiglu":
        act_expr = "_act_clamped_swiglu_f32(acc_g, acc_u, as_type<float>(params[4]), as_type<float>(params[5]))"
    elif act == "swiglu":
        act_expr = "_act_swiglu_f32(acc_g, acc_u)"
    else:
        act_expr = "_act_geglu_f32(acc_g, acc_u)"

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;

    uint I_dim = params[0];
    uint K = params[1];
    uint M_tasks = params[2];
    uint n_hot = params[3];
    (void)n_hot;
    uint N2 = I_dim * 2u;
    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint out_i = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
{row_decls}
    uint tok = lhs_indices[task_idx];
    uint eid = rhs_indices[task_idx];
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u;
    uint g_in_step = lane_k >> 1;
    auto x_ptr = x + (size_t)tok * K;
    float acc_g = 0.0f, acc_u = 0.0f;
{body_code}
{reduce_code}
    if (lane_k == 0u && out_i < I_dim) {{
{bias_add}        out[(size_t)task_idx * I_dim + out_i] = static_cast<T>({act_expr});
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"omx_xort_gu_{act}_{gu_layout}_l{L}_{hot_format}_kl{k_lanes}_sg{tg_simds}_m64{int(k_mod64)}_b{int(has_bias)}_{dtype_tag}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=_OMX_XORT_HEADER,
        ensure_row_contiguous=True,
    )
    _OMX_FUSED_GU_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 4. Compiled MLX Activation & Exact FP32 Combine Helpers
# ---------------------------------------------------------------------------


def _get_compiled_act(
    mx: Any,
    act: str,
    gu_layout: str,
    swiglu_limit: float,
    swiglu_alpha: float,
) -> Any:
    key = (act, gu_layout, float(swiglu_limit), float(swiglu_alpha))
    fn = _COMPILED_ACT_CACHE.get(key)
    if fn is None:
        import mlx.nn as nn

        lim = float(swiglu_limit)
        alp = float(swiglu_alpha)

        def _fn(gu: Any) -> Any:
            out_dt = gu.dtype
            if gu_layout == "split":
                g, u = mx.split(gu, 2, axis=-1)
            else:
                g = gu[..., 0::2]
                u = gu[..., 1::2]
            gf = g.astype(mx.float32)  # guard: allow-fp32
            uf = u.astype(mx.float32)  # guard: allow-fp32
            if act == "clamped_swiglu":
                gc = mx.minimum(gf, lim)
                uc = mx.clip(uf, -lim, lim)
                res = (uc + 1.0) * (gc * mx.sigmoid(gc * alp))
            elif act == "swiglu":
                res = nn.silu(gf) * uf
            else:
                res = nn.gelu_approx(gf) * uf
            return res.astype(out_dt)

        fn = mx.compile(_fn)
        _COMPILED_ACT_CACHE[key] = fn
    return fn


def _combine_expert_outputs_f32_to_bf16(
    mx: Any,
    dn_per_exp: Any,
    scores: Any,
    *,
    dn_bias: Any | None = None,
    experts: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Exact FP32 `(dn + dn_bias) * scores` weighted combine + optional residual into BF16."""
    y_f32 = dn_per_exp.astype(mx.float32)  # guard: allow-fp32
    if dn_bias is not None:
        if experts is None:
            raise ValueError("experts is required when applying dn_bias inside weighted combine")
        b_e = dn_bias[experts.astype(mx.uint32)].astype(mx.float32)  # guard: allow-fp32
        y_f32 = y_f32 + b_e
    w_f32 = scores.astype(mx.float32)[..., None]  # guard: allow-fp32
    acc = mx.sum(y_f32 * w_f32, axis=-2)
    if residual is not None:
        return (residual.astype(mx.float32) + acc).astype(mx.bfloat16)  # guard: allow-fp32
    return acc.astype(mx.bfloat16)


def _normalize_gu_bias(
    mx: Any,
    gu_bias: Any | None,
    gate_bias: Any | None,
    up_bias: Any | None,
    *,
    gu_layout: str,
) -> Any | None:
    if gu_bias is not None:
        if gate_bias is not None or up_bias is not None:
            raise ValueError("Pass either gu_bias or (gate_bias, up_bias), not both")
        return gu_bias if isinstance(gu_bias, mx.array) else mx.array(gu_bias)
    if gate_bias is None and up_bias is None:
        return None
    if gate_bias is None or up_bias is None:
        raise ValueError("Both gate_bias and up_bias must be provided together")
    gb = gate_bias if isinstance(gate_bias, mx.array) else mx.array(gate_bias)
    ub = up_bias if isinstance(up_bias, mx.array) else mx.array(up_bias)
    if gb.shape != ub.shape:
        raise ValueError(f"gate_bias shape {gb.shape} != up_bias shape {ub.shape}")
    if gu_layout == "split":
        return mx.contiguous(mx.concatenate([gb, ub], axis=-1))
    # Interleaved: [g0, u0, g1, u1, ...]
    stacked = mx.stack([gb, ub], axis=-1)
    return mx.contiguous(stacked.reshape(*gb.shape[:-1], int(gb.shape[-1]) * 2))


def _validate_hot_tensors(
    mx: Any,
    hot_format: str,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
) -> tuple[Any | None, Any | None, Any | None]:
    if n_hot <= 0 or hot_format == "none":
        return None, None, None
    if w_hot is None or s_hot is None:
        raise ValueError(f"w_hot and s_hot are required when n_hot={n_hot} > 0 (hot_format={hot_format!r})")
    w_mx = w_hot if isinstance(w_hot, mx.array) else mx.array(w_hot, dtype=mx.uint32)
    s_mx = s_hot if isinstance(s_hot, mx.array) else mx.array(s_hot)
    if w_mx.ndim != 3 or int(w_mx.shape[0]) < n_hot or int(w_mx.shape[1]) != n_dim:
        raise ValueError(
            f"w_hot must have shape (>= {n_hot}, {n_dim}, K//8), got {tuple(w_mx.shape)}"
        )
    if hot_format == "mxfp4":
        if k_dim % 32 != 0:
            raise ValueError(f"MXFP4 hot experts require K % 32 == 0, got K={k_dim}")
        if int(w_mx.shape[2]) != k_dim // 8:
            raise ValueError(f"MXFP4 w_hot last dim {w_mx.shape[2]} != K//8 ({k_dim // 8})")
        if s_mx.dtype != mx.uint8 or tuple(s_mx.shape[:2]) != tuple(w_mx.shape[:2]) or int(s_mx.shape[2]) != k_dim // 32:
            raise ValueError(
                f"MXFP4 s_hot must be uint8 ({w_mx.shape[0]}, {n_dim}, {k_dim // 32}), got {s_mx.dtype} {tuple(s_mx.shape)}"
            )
        return w_mx, s_mx, None
    if hot_format == "affine_q4_g64":
        if b_hot is None:
            raise ValueError("b_hot is required for hot_format='affine_q4_g64'")
        if k_dim % 64 != 0:
            raise ValueError(f"affine_q4_g64 hot experts require K % 64 == 0, got K={k_dim}")
        if int(w_mx.shape[2]) != k_dim // 8:
            raise ValueError(f"affine_q4_g64 w_hot last dim {w_mx.shape[2]} != K//8 ({k_dim // 8})")
        b_mx = b_hot if isinstance(b_hot, mx.array) else mx.array(b_hot)
        exp_s = (int(w_mx.shape[0]), n_dim, k_dim // 64)
        if tuple(s_mx.shape) != exp_s or tuple(b_mx.shape) != exp_s:
            raise ValueError(
                f"affine_q4_g64 scales/biases must have shape {exp_s}, got {tuple(s_mx.shape)} / {tuple(b_mx.shape)}"
            )
        if s_mx.dtype != b_mx.dtype:
            b_mx = b_mx.astype(s_mx.dtype)
        return w_mx, s_mx, b_mx
    raise ValueError(f"Unsupported hot_format={hot_format!r}")


# ---------------------------------------------------------------------------
# 5. Low-Level Dispatchers: Zero-Dequant QMV & Memory-Bounded Active Prefill
# ---------------------------------------------------------------------------


def _get_decode_routes_kernel(mx: Any) -> Any:
    """Partition at most 32 routed tasks by expert, retaining the original output indices."""
    key = ("decode_routes",)
    if key not in _OMX_QMV_KERNELS:
        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name="omx_xort_decode_routes",
            input_names=["rhs_indices", "params"],
            output_names=["routes"],
            source="""
                uint i = thread_position_in_grid.x;
                uint count = params[0];
                if (i >= count) return;
                uint matches = 0;
                for (uint j = 0; j < count; ++j) {
                    matches |= uint(rhs_indices[j] == rhs_indices[i]) << j;
                }
                uint earlier = (1u << i) - 1u;
                uint rank = popcount(matches & earlier);
                uint remaining = popcount(matches) - rank;
                // Groups of four, then a pair and/or a singleton at the tail.
                if (rank % 4 != 0 && !(rank % 4 == 2 && remaining == 1)) {
                    routes[i] = 0;
                    return;
                }
                uint size = remaining >= 4 ? 4u : (remaining >= 2 ? 2u : 1u);
                uint members = matches & ~earlier;
                // A leader stores up to four 5-bit output indices below the group size.
                uint route = size << 20;
                for (uint j = 0; j < size; ++j) {
                    route |= uint(ctz(members)) << (5 * j);
                    members &= members - 1u;
                }
                routes[i] = route;
            """,
        )
    return _OMX_QMV_KERNELS[key]


def _emit_grouped_decode_row(size: int, has_bias: bool, fused: bool) -> str:
    """Unpack each weight once and retain a separate dot product for every task."""
    tasks = tuple(f"_s{i}" for i in range(size))
    accumulators = tuple("acc" + t for t in tasks)
    lines = []
    for i, t in enumerate(tasks):
        lines.extend([
            f"float acc{t} = 0;",
            f"uint task{t} = (route >> {5 * i}) & 31u;",
            f"auto x_ptr{t} = x + size_t(lhs_indices[task{t}]) * K;",
        ])
    lines.append(_emit_xort_loop_body(
        L=12, row_vars=("row",), acc_vars=("acc",), groups_per_step=4, k_mod64=True,
        eid_expr="eid", n_expr="N", task_suffixes=tasks,
    ))
    lines.append(_emit_k_reduce(accumulators, 8))
    for t, acc in zip(tasks, accumulators):
        if has_bias:
            lines.append(f"{acc} += float(bias[size_t(eid) * N + row]);")
        if fused:
            # Adjacent eight-lane groups compute gate and up. Exchange the finished
            # FP32 dots before applying the same activation and single output cast.
            lines.extend([
                f"float up{t} = simd_shuffle_xor({acc}, 8u);",
                f"if ((lane & 15u) == 0) out[size_t(task{t}) * (N / 2u) + row] = "
                f"T(_act_clamped_swiglu_f32({acc}, up{t}, as_type<float>(params[2]), "
                "as_type<float>(params[3])));",
            ])
        else:
            lines.append(f"if (lane_k == 0) out[size_t(task{t}) * N + row] = T({acc});")
    return "\n".join(lines)


def _get_grouped_decode_qmv_kernel(mx: Any, has_bias: bool, fused: bool = False) -> Any:
    key = ("grouped_decode", has_bias, fused)
    if key not in _OMX_QMV_KERNELS:
        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name=f"omx_xort_grouped_decode_bias{int(has_bias)}_act{int(fused)}",
            input_names=["x", "packed", "meta", "pal_dev", "lhs_indices", "rhs_indices",
                         "routes", "params"] + (["bias"] if has_bias else []),
            output_names=["out"],
            header=_OMX_XORT_HEADER,
            source=f"""
                uint N = params[0], K = params[1];
                uint task = threadgroup_position_in_grid.y;
                uint route = routes[task], size = route >> 20;
                if (size == 0) return;
                uint eid = rhs_indices[task];
                uint lane = thread_index_in_simdgroup, lane_k = lane & 7u;
                uint sub2 = lane_k & 1u, g_in_step = lane_k >> 1;
                uint index = threadgroup_position_in_grid.x * 8u
                    + (thread_position_in_threadgroup.x >> 5) * 4u + (lane >> 3);
                uint row = {"(index >> 1) + (index & 1u) * (N / 2u)" if fused else "index"};
                uint n_g128 = (K + 127u) >> 7;
                if (size == 4) {{ {_emit_grouped_decode_row(4, has_bias, fused)} }}
                else if (size == 2) {{ {_emit_grouped_decode_row(2, has_bias, fused)} }}
                else {{ {_emit_grouped_decode_row(1, has_bias, fused)} }}
            """,
            ensure_row_contiguous=True,
        )
    return _OMX_QMV_KERNELS[key]


def _launch_grouped_decode(
    mx: Any, x: Any, lhs: Any, rhs: Any, routes: Any, packed: Any, meta: Any,
    bias: Any | None, n_dim: int, k_dim: int, activation: tuple[float, float] | None = None,
) -> Any:
    # For fused gate-up the two weight rows produce one activated output.
    params = [n_dim, k_dim]
    if activation is not None:
        params.extend(_f32_to_u32_bits(value) for value in activation)
    inputs = [x, packed, meta, _get_pal256_f16_dev(mx), lhs, rhs, routes, _get_u32_params(mx, *params)]
    if bias is not None:
        inputs.append(bias)
    width = n_dim if activation is None else n_dim // 2
    return _get_grouped_decode_qmv_kernel(mx, bias is not None, activation is not None)(
        inputs=inputs, template=[("T", x.dtype)],
        grid=(n_dim // 8 * 64, int(rhs.size), 1), threadgroup=(64, 1, 1),
        output_shapes=[(int(rhs.size), width)], output_dtypes=[x.dtype],
    )[0]


def _launch_omx_qmv_metal(
    mx: Any,
    x_2d: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    n_dim: int,
    k_dim: int,
    n_hot: int,
    hot_format: str,
    L: int,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
    xort_packed: Any | None,
    xort_meta: Any | None,
    bias: Any | None = None,
    decode_routes: Any | None = None,
) -> Any:
    m_tasks = int(rhs_flat.size)
    if decode_routes is not None:
        return _launch_grouped_decode(mx, x_2d, lhs_flat, rhs_flat, decode_routes,
                                      xort_packed, xort_meta, bias, n_dim, k_dim)

    k_lanes = _select_xort_k_lanes(k_dim)
    rn = 2
    tg_simds = 2
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    rows_per_tg = tg_simds * subs_per_simd * rn
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    eff_fmt = "none" if n_hot <= 0 else hot_format
    has_bias = bias is not None
    x_tag = _dtype_tag(mx, x_2d.dtype)
    tmpl: list[tuple[str, Any]] = [("T", x_2d.dtype)]
    tag_parts = [x_tag]
    if eff_fmt == "affine_q4_g64":
        assert s_hot is not None
        tmpl.append(("ScaleT", s_hot.dtype))
        tag_parts.append(_dtype_tag(mx, s_hot.dtype))
    if has_bias:
        assert bias is not None
        tmpl.append(("ScalarT", bias.dtype))
        tag_parts.append(_dtype_tag(mx, bias.dtype))
    dtag = "_".join(tag_parts)

    kern = _get_omx_xort_qmv_kernel(
        mx,
        L=L,
        hot_format=eff_fmt,
        k_lanes=k_lanes,
        rn=rn,
        tg_simds=tg_simds,
        k_mod64=(k_dim % 64 == 0),
        has_bias=has_bias,
        dtype_tag=dtag,
    )
    pal_dev = _get_pal256_f16_dev(mx)
    params = _get_u32_params(mx, n_dim, k_dim, m_tasks, n_hot)

    if eff_fmt == "none":
        assert xort_packed is not None and xort_meta is not None
        inputs: list[Any] = [x_2d, xort_packed, xort_meta, pal_dev]
    elif eff_fmt == "mxfp4":
        assert w_hot is not None and s_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, xort_packed, xort_meta, pal_dev]
    else:
        assert w_hot is not None and s_hot is not None and b_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, b_hot, xort_packed, xort_meta, pal_dev]
    if has_bias:
        inputs.append(bias)
    inputs.extend([lhs_flat, rhs_flat, params])

    (out_flat,) = kern(
        inputs=inputs,
        template=tmpl,
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat


def _launch_omx_fused_gu_act_metal(
    mx: Any,
    x_2d: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    interm_dim: int,
    k_dim: int,
    n_hot: int,
    hot_format: str,
    L: int,
    act: str,
    gu_layout: str,
    swiglu_limit: float,
    swiglu_alpha: float,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
    xort_packed: Any | None,
    xort_meta: Any | None,
    bias: Any | None = None,
) -> Any:
    m_tasks = int(rhs_flat.size)
    k_lanes = _select_xort_k_lanes(k_dim)
    tg_simds = 2
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    items_per_tg = tg_simds * subs_per_simd
    n_tgs = (interm_dim + items_per_tg - 1) // items_per_tg

    eff_fmt = "none" if n_hot <= 0 else hot_format
    has_bias = bias is not None
    x_tag = _dtype_tag(mx, x_2d.dtype)
    tmpl: list[tuple[str, Any]] = [("T", x_2d.dtype)]
    tag_parts = [x_tag]
    if eff_fmt == "affine_q4_g64":
        assert s_hot is not None
        tmpl.append(("ScaleT", s_hot.dtype))
        tag_parts.append(_dtype_tag(mx, s_hot.dtype))
    if has_bias:
        assert bias is not None
        tmpl.append(("ScalarT", bias.dtype))
        tag_parts.append(_dtype_tag(mx, bias.dtype))
    dtag = "_".join(tag_parts)

    kern = _get_omx_xort_fused_gu_act_kernel(
        mx,
        L=L,
        hot_format=eff_fmt,
        act=act,
        gu_layout=gu_layout,
        k_lanes=k_lanes,
        tg_simds=tg_simds,
        k_mod64=(k_dim % 64 == 0),
        has_bias=has_bias,
        dtype_tag=dtag,
    )
    pal_dev = _get_pal256_f16_dev(mx)
    params = _get_u32_params(
        mx,
        interm_dim,
        k_dim,
        m_tasks,
        n_hot,
        _f32_to_u32_bits(swiglu_limit),
        _f32_to_u32_bits(swiglu_alpha),
    )

    if eff_fmt == "none":
        assert xort_packed is not None and xort_meta is not None
        inputs: list[Any] = [x_2d, xort_packed, xort_meta, pal_dev]
    elif eff_fmt == "mxfp4":
        assert w_hot is not None and s_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, xort_packed, xort_meta, pal_dev]
    else:
        assert w_hot is not None and s_hot is not None and b_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, b_hot, xort_packed, xort_meta, pal_dev]
    if has_bias:
        inputs.append(bias)
    inputs.extend([lhs_flat, rhs_flat, params])

    (out_flat,) = kern(
        inputs=inputs,
        template=tmpl,
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, interm_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat


def _get_four_token_prefill_kernel(mx: Any) -> Any:
    """Compute four routed tokens by four weight rows using the MLX GEMV reduction order."""
    key = ("four_token_prefill",)
    if key not in _OMX_QMV_KERNELS:
        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name="omx_xort_prefill_4x4",
            input_names=["x", "weights", "lhs", "groups", "params"],
            output_names=["out"],
            source="""
                uint lane = thread_index_in_simdgroup;
                uint row = (thread_position_in_grid.x / 32u) * 4u;
                uint group = thread_position_in_grid.y * 3u;
                uint first = groups[group], end = groups[group + 1], expert = groups[group + 2];
                uint N = params[0];
                constexpr uint K = 2880;
                float acc[4][4] = {};
                uint token[4];
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) token[t] = lhs[min(first + t, end - 1u)];

                // Each lane takes four consecutive inputs, then advances one SIMD group.
                // Keep its fused adds and the final shuffle tree in the same order as GEMV.
                for (uint k = lane * 4u; k < K; k += 128u) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) {
                        float value[4];
                        #pragma clang loop unroll(full)
                        for (uint t = 0; t < 4; ++t)
                            value[t] = float(x[size_t(token[t]) * K + k + j]);
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 4; ++r) {
                            float w = float(weights[(size_t(expert) * N + row + r) * K + k + j]);
                            #pragma clang loop unroll(full)
                            for (uint t = 0; t < 4; ++t) acc[t][r] = fma(value[t], w, acc[t][r]);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 4; ++r) {
                        float a = acc[t][r];
                        for (ushort s = 16; s > 0; s >>= 1) a += simd_shuffle_down(a, s);
                        if (lane == 0 && first + t < end)
                            out[size_t(first + t) * N + row + r] = half(a);
                    }
                }
            """,
        )
    return _OMX_QMV_KERNELS[key]


def _four_token_prefill(mx: Any, x: Any, weights: Any, lhs: Any, counts: np.ndarray) -> Any:
    """Group up to four sorted assignments per expert, including the last partial group."""
    ends = np.cumsum(counts)
    tiles = (counts + 3) // 4
    expert = np.repeat(np.arange(counts.size), tiles)
    tile_in_expert = np.arange(expert.size) - np.repeat(np.cumsum(tiles) - tiles, tiles)
    first = (ends - counts)[expert] + 4 * tile_in_expert
    groups = mx.array(np.column_stack((first, ends[expert], expert)), dtype=mx.uint32)
    n = int(weights.shape[1])
    return _get_four_token_prefill_kernel(mx)(
        inputs=[x, weights, lhs, groups, _get_u32_params(mx, n)],
        grid=(n // 4 * 32, int(expert.size), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(int(lhs.size), n)],
        output_dtypes=[mx.float16],
    )[0]


def _cold_xort_chunked_active_prefill(
    mx: Any,
    x_2d: Any,
    cold_packed: Any,
    cold_meta: Any,
    cold_lhs_sorted: Any,
    cold_rhs_sorted: Any,
    *,
    n_dim: int,
    k_dim: int,
    L: int,
    min_toks_per_expert: int,
    max_dequant_bytes: int,
    dequant_dtype: Any | None = None,
    dense_tasks: np.ndarray | None = None,
) -> Any:
    """Memory-bounded (`<= max_dequant_bytes <= 512 MiB`) active-expert-only XORT prefill.

    NEVER materializes all `E_cold` experts at once:
      - Active cold experts with `< min_toks_per_expert` tasks run via zero-dequant XORT QMV.
      - Active cold experts with `>= min_toks_per_expert` tasks are chunk-dequantized strictly
        under `max_dequant_bytes` and multiplied via sorted `mx.gather_mm`, flushing each chunk.
    """
    m_cold = int(cold_rhs_sorted.size)
    out_dt = x_2d.dtype
    if m_cold == 0:
        return mx.zeros((0, n_dim), dtype=out_dt)

    eff_dt = out_dt if dequant_dtype is None else dequant_dtype
    if not _metal_active(mx):
        # Pure-CPU active-expert-only exact fallback
        x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        p_np = np.asarray(cold_packed, dtype=np.uint32)
        m_np = np.asarray(cold_meta, dtype=np.uint32)
        lhs_np = np.asarray(cold_lhs_sorted, dtype=np.int64)
        rhs_np = np.asarray(cold_rhs_sorted, dtype=np.int64)
        uniq_e, starts, counts = np.unique(rhs_np, return_index=True, return_counts=True)
        out_f32 = np.empty((m_cold, n_dim), dtype=np.float32)
        elem_b = 4
        bpe = max(1, n_dim * k_dim * elem_b)
        max_ce = max(1, max_dequant_bytes // bpe)
        for c0 in range(0, len(uniq_e), max_ce):
            c1 = min(len(uniq_e), c0 + max_ce)
            ce_ids = uniq_e[c0:c1]
            w_sub = dequantize_xor_trellis_np(p_np[ce_ids], m_np[ce_ids], K=k_dim, L=L)
            for local_i, (st, cnt) in enumerate(zip(starts[c0:c1], counts[c0:c1])):
                sl = slice(int(st), int(st + cnt))
                out_f32[sl] = x_f32[lhs_np[sl]] @ w_sub[local_i].T
            del w_sub
        return mx.array(out_f32, dtype=out_dt)

    # GPU path: inspect active cold experts from sorted `cold_rhs_sorted`
    rhs_np = np.asarray(cold_rhs_sorted, dtype=np.int32)  # guard: allow-sync
    windowed_prefill = dense_tasks is not None
    if dense_tasks is None:
        _, inverse, counts = np.unique(rhs_np, return_inverse=True, return_counts=True)
        dense_tasks = counts[inverse] >= min_toks_per_expert
    four_token_prefill = (
        windowed_prefill and eff_dt == mx.float16 and L == 12 and k_dim == 2880
        and n_dim in (2880, 5760) and cold_packed.shape[0] == 32
        and supports_windowed_xort_prefill(mx)
    )
    dense_pos = np.flatnonzero(dense_tasks)
    sparse_pos = np.flatnonzero(~dense_tasks)
    if not dense_pos.size:
        return _launch_omx_qmv_metal(
            mx,
            x_2d,
            cold_lhs_sorted,
            cold_rhs_sorted,
            n_dim=n_dim,
            k_dim=k_dim,
            n_hot=0,
            hot_format="none",
            L=L,
            w_hot=None,
            s_hot=None,
            b_hot=None,
            xort_packed=cold_packed,
            xort_meta=cold_meta,
            bias=None,
        )

    elem_bytes = 4 if eff_dt == mx.float32 else 2
    bytes_per_expert = max(1, int(n_dim) * int(k_dim) * elem_bytes)
    max_chunk_e = max(1, int(max_dequant_bytes) // bytes_per_expert)
    x_mm = x_2d if x_2d.dtype == eff_dt else x_2d.astype(eff_dt)

    # Collect `(orig_slice_start, tensor)` segments and reassemble in exact sorted task order
    # Note: sparse experts can be interleaved with dense experts in sorted `rhs_np`; group all
    # sparse tasks into 1 QMV launch, then scatter/merge by task index!
    parts: list[tuple[np.ndarray, Any]] = []

    if sparse_pos.size:
        sp_pos_mx = mx.array(sparse_pos, dtype=mx.uint32)
        sp_y = _launch_omx_qmv_metal(
            mx,
            x_2d,
            cold_lhs_sorted[sp_pos_mx],
            cold_rhs_sorted[sp_pos_mx],
            n_dim=n_dim,
            k_dim=k_dim,
            n_hot=0,
            hot_format="none",
            L=L,
            w_hot=None,
            s_hot=None,
            b_hot=None,
            xort_packed=cold_packed,
            xort_meta=cold_meta,
            bias=None,
        )
        parts.append((sparse_pos, sp_y))

    dense_eids, starts, counts = np.unique(rhs_np[dense_pos], return_index=True, return_counts=True)
    n_dense = len(dense_eids)
    for c0 in range(0, n_dense, max_chunk_e):
        c1 = min(n_dense, c0 + max_chunk_e)
        chunk_eids = dense_eids[c0:c1]
        stop = starts[c1 - 1] + counts[c1 - 1]
        chunk_pos = dense_pos[starts[c0]:stop]

        eids_mx = mx.array(chunk_eids, dtype=mx.uint32)
        pos_mx = mx.array(chunk_pos, dtype=mx.uint32)
        local_lhs_mx = cold_lhs_sorted[pos_mx]

        if windowed_prefill:
            w_sub = dequantize_xor_trellis_metal(
                cold_packed, cold_meta, active_experts=eids_mx, K=k_dim, L=L, dtype=eff_dt,
            )
        else:
            w_sub = dequantize_xor_trellis_metal(
                cold_packed[eids_mx], cold_meta[eids_mx], K=k_dim, L=L, dtype=eff_dt,
            )
        if four_token_prefill:
            y_sub = _four_token_prefill(mx, x_mm, w_sub, local_lhs_mx, counts[c0:c1])
        else:
            rhs = np.repeat(np.arange(c1 - c0, dtype=np.uint32), counts[c0:c1])
            local_rhs_mx = mx.array(rhs, dtype=mx.uint32)
            y_sub = mx.gather_mm(
                x_mm[:, None, :],
                w_sub.swapaxes(-1, -2),
                lhs_indices=local_lhs_mx,
                rhs_indices=local_rhs_mx,
                sorted_indices=True,
            ).squeeze(-2)
        if y_sub.dtype != out_dt:
            y_sub = y_sub.astype(out_dt)
        del w_sub
        if n_dense > max_chunk_e:
            mx.eval(y_sub)  # guard: allow-eval
        parts.append((chunk_pos, y_sub))

    # Fast zero-scatter path when there is only 1 contiguous segment covering [0..m_cold)
    if len(parts) == 1 and int(parts[0][0].size) == m_cold:
        return parts[0][1]

    # Fast monotonic concat when all experts were dense (already contiguous chunks in ascending order)
    if not sparse_pos.size:
        return mx.concatenate([p[1] for p in parts], axis=0)

    # Reorder combined sparse + dense outputs back into exact sorted `cold_rhs_sorted` order
    all_pos = np.concatenate([p[0] for p in parts])
    all_y = mx.concatenate([p[1] for p in parts], axis=0)
    inv_pos = np.empty((m_cold,), dtype=np.int32)
    inv_pos[all_pos] = np.arange(m_cold, dtype=np.int32)
    return all_y[mx.array(inv_pos, dtype=mx.uint32)]


def _hot_gather_qmm_sorted(
    mx: Any,
    x_2d: Any,
    lhs_sorted: Any,
    rhs_sorted: Any,
    *,
    hot_format: str,
    w_hot: Any,
    s_hot: Any,
    b_hot: Any | None,
) -> Any:
    out_dt = x_2d.dtype
    x_in = x_2d[:, None, :]
    if hot_format == "mxfp4":
        y = mx.gather_qmm(
            x_in,
            w_hot,
            s_hot,
            lhs_indices=lhs_sorted,
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        ).squeeze(-2)
        return y if y.dtype == out_dt else y.astype(out_dt)
    if hot_format == "affine_q4_g64":
        s_al = s_hot if (out_dt not in (mx.bfloat16, mx.float16) or s_hot.dtype == out_dt) else s_hot.astype(out_dt)
        b_al = b_hot if (b_hot is None or out_dt not in (mx.bfloat16, mx.float16) or b_hot.dtype == out_dt) else b_hot.astype(out_dt)
        y = mx.gather_qmm(
            x_in,
            w_hot,
            s_al,
            b_al,
            lhs_indices=lhs_sorted,
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=64,
            bits=4,
            mode="affine",
            sorted_indices=True,
        ).squeeze(-2)
        return y if y.dtype == out_dt else y.astype(out_dt)
    raise ValueError(f"Unsupported hot_format={hot_format!r}")


# ---------------------------------------------------------------------------
# 6. Public Production APIs
# ---------------------------------------------------------------------------


def moe_xort_mixed_qmv(
    x: Any,
    rhs_indices: Any,
    *,
    k_dim: int,
    n_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    w_hot: Any | None = None,
    s_hot: Any | None = None,
    b_hot: Any | None = None,
    xort_packed: Any | None = None,
    xort_meta: Any | None = None,
    bias: Any | None = None,
    lhs_indices: Any | None = None,
    sorted_indices: bool = False,
    prefill_dequant_min_m: int = DEFAULT_PREFILL_DEQUANT_MIN_M,
    prefill_min_toks_per_expert: int = DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT,
    prefill_dequant_max_bytes: int = DEFAULT_PREFILL_DEQUANT_MAX_BYTES,
    dequant_dtype: Any | None = None,
    split: int | None = None,
    _dense_cold_tasks: np.ndarray | None = None,
) -> Any:
    """Single-projection offline-permuted `oMX-XORT` gathered quantized matmul.

    Routes `[0, n_hot)` hot experts to `hot_format` (`"mxfp4"` or `"affine_q4_g64"`) and
    `[n_hot, E)` cold experts to `xort_g128_v1` (`L in {12, 14, 16}`):
      - Low-batch decode (`M_tok < prefill_dequant_min_m`): zero-SRAM, zero-spill Metal QMV.
      - Prefill (`M_tok >= prefill_dequant_min_m`): native `mx.gather_qmm` for hot tasks +
        strictly `<= prefill_dequant_max_bytes` (`<= 512 MiB`) active-expert-only chunked
        dequantization for dense cold experts (and zero-dequant QMV for sparse cold tails).
    """
    mx = _import_mlx()
    hfmt = normalize_hot_format(hot_format)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    n_i = _validate_positive_int(n_dim, "n_dim")
    nh = int(n_hot)
    if nh < 0:
        raise ValueError(f"n_hot must be >= 0, got {nh}")
    if nh > 0 and hfmt == "none":
        raise ValueError(f"hot_format='none' requires n_hot == 0, got n_hot={nh}")
    max_dq_bytes = _validate_max_dequant_bytes(prefill_dequant_max_bytes)

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    if x_mx.ndim < 1 or int(x_mx.shape[-1]) != k_i:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != k_dim={k_i}")
    x_2d = mx.contiguous(x_mx if x_mx.ndim == 2 else x_mx.reshape(-1, k_i))
    m_tokens = int(x_2d.shape[0])

    rhs_mx = rhs_indices if isinstance(rhs_indices, mx.array) else mx.array(rhs_indices)
    out_prefix = rhs_mx.shape
    rhs_flat = rhs_mx.reshape(-1).astype(mx.uint32)
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        return mx.zeros((*out_prefix, n_i), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_mx.ndim == 2:
            b_dim, top_k = int(rhs_mx.shape[0]), int(rhs_mx.shape[1])
            if m_tokens != b_dim:
                raise ValueError(f"x rows ({m_tokens}) != rhs_indices batch ({b_dim})")
            lhs_flat = _get_lhs_repeat(mx, b_dim, top_k)
        elif rhs_mx.ndim == 1:
            if m_tokens == 1:
                lhs_flat = _get_lhs_repeat(mx, 1, m_tasks)
            elif m_tokens == m_tasks:
                lhs_flat = _get_lhs_repeat(mx, m_tasks, 1)
            else:
                raise ValueError(f"Ambiguous lhs_indices for x={x_mx.shape}, rhs={rhs_mx.shape}")
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_mx.ndim}")
    else:
        lhs_mx = lhs_indices if isinstance(lhs_indices, mx.array) else mx.array(lhs_indices)
        lhs_flat = lhs_mx.reshape(-1).astype(mx.uint32)
        if int(lhs_flat.size) != m_tasks:
            raise ValueError(f"lhs_indices size ({lhs_flat.size}) != rhs_indices size ({m_tasks})")

    wh_mx, sh_mx, bh_mx = _validate_hot_tensors(mx, hfmt, nh, n_i, k_i, w_hot, s_hot, b_hot)
    e_cold = 0
    xp_mx: Any | None = None
    xm_mx: Any | None = None
    if xort_packed is not None and xort_meta is not None:
        e_cold, xn, _, is_2d = validate_xort_g128_tensors(xort_packed, xort_meta, K=k_i, L=depth)
        if is_2d or xn != n_i:
            raise ValueError(f"xort_packed must be 3D (E_cold, {n_i}, n_g128*8), got {xort_packed.shape}")
        xp_mx = xort_packed if isinstance(xort_packed, mx.array) else mx.array(xort_packed, dtype=mx.uint32)
        xm_mx = xort_meta if isinstance(xort_meta, mx.array) else mx.array(xort_meta, dtype=mx.uint32)
    e_total = nh + e_cold
    if e_total <= 0:
        raise ValueError("At least one hot or cold expert must be provided")

    bias_mx = None if bias is None else (bias if isinstance(bias, mx.array) else mx.array(bias))

    # Pure hot checkpoint (all experts hot) -> direct native mx.gather_qmm
    if e_cold == 0:
        assert wh_mx is not None and sh_mx is not None
        if sorted_indices:
            y = _hot_gather_qmm_sorted(mx, x_2d, lhs_flat, rhs_flat, hot_format=hfmt, w_hot=wh_mx, s_hot=sh_mx, b_hot=bh_mx)
            if bias_mx is not None:
                y = y + bias_mx[rhs_flat].astype(y.dtype)
        else:
            order = mx.argsort(rhs_flat)
            inv = mx.argsort(order)
            rs = rhs_flat[order]
            ls = lhs_flat[order]
            ys = _hot_gather_qmm_sorted(mx, x_2d, ls, rs, hot_format=hfmt, w_hot=wh_mx, s_hot=sh_mx, b_hot=bh_mx)
            y = ys[inv]
            if bias_mx is not None:
                y = y + bias_mx[rhs_flat].astype(y.dtype)
        return y if len(out_prefix) == 1 else y.reshape(*out_prefix, n_i)

    # Low-batch Metal QMV path (zero dequant scratch, zero host sync)
    if _metal_active(mx) and m_tokens < int(prefill_dequant_min_m):
        y_flat = _launch_omx_qmv_metal(
            mx,
            x_2d,
            lhs_flat,
            rhs_flat,
            n_dim=n_i,
            k_dim=k_i,
            n_hot=nh,
            hot_format=hfmt,
            L=depth,
            w_hot=wh_mx,
            s_hot=sh_mx,
            b_hot=bh_mx,
            xort_packed=xp_mx,
            xort_meta=xm_mx,
            bias=bias_mx,
        )
        return y_flat if len(out_prefix) == 1 else y_flat.reshape(*out_prefix, n_i)

    # Prefill or CPU fallback: sort once (if not already sorted), split hot vs cold, chunk-dequant cold
    if sorted_indices:
        rhs_s, lhs_s, inv_order = rhs_flat, lhs_flat, None
    else:
        order = mx.argsort(rhs_flat)
        rhs_s = rhs_flat[order]
        lhs_s = lhs_flat[order]
        inv_order = mx.argsort(order)

    if nh == 0:
        split_idx = 0
    elif split is not None:
        split_idx = int(split)
    else:
        split_idx = int(mx.sum(rhs_s < mx.array(nh, dtype=mx.uint32)).item())  # guard: allow-sync

    y_parts: list[Any] = []
    if split_idx > 0:
        assert wh_mx is not None and sh_mx is not None
        y_hot = _hot_gather_qmm_sorted(
            mx,
            x_2d,
            lhs_s[:split_idx],
            rhs_s[:split_idx],
            hot_format=hfmt,
            w_hot=wh_mx,
            s_hot=sh_mx,
            b_hot=bh_mx,
        )
        y_parts.append(y_hot)
    if split_idx < m_tasks:
        assert xp_mx is not None and xm_mx is not None
        cold_rhs = rhs_s[split_idx:] if nh == 0 else (rhs_s[split_idx:] - mx.array(nh, dtype=mx.uint32))
        y_cold = _cold_xort_chunked_active_prefill(
            mx,
            x_2d,
            xp_mx,
            xm_mx,
            lhs_s[split_idx:],
            cold_rhs,
            n_dim=n_i,
            k_dim=k_i,
            L=depth,
            min_toks_per_expert=prefill_min_toks_per_expert,
            max_dequant_bytes=max_dq_bytes,
            dequant_dtype=dequant_dtype,
            dense_tasks=_dense_cold_tasks,
        )
        y_parts.append(y_cold)

    y_sorted = y_parts[0] if len(y_parts) == 1 else mx.concatenate(y_parts, axis=0)
    if bias_mx is not None:
        y_sorted = y_sorted + bias_mx[rhs_s].astype(y_sorted.dtype)
    y_flat = y_sorted if inv_order is None else y_sorted[inv_order]
    return y_flat if len(out_prefix) == 1 else y_flat.reshape(*out_prefix, n_i)


def moe_xort_mixed_switch_glu(
    x: Any,
    experts: Any,
    *,
    k_dim: int,
    interm_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    gu_w_hot: Any | None = None,
    gu_s_hot: Any | None = None,
    gu_b_hot: Any | None = None,
    gu_xort_packed: Any | None = None,
    gu_xort_meta: Any | None = None,
    dn_w_hot: Any | None = None,
    dn_s_hot: Any | None = None,
    dn_b_hot: Any | None = None,
    dn_xort_packed: Any | None = None,
    dn_xort_meta: Any | None = None,
    gu_bias: Any | None = None,
    gate_bias: Any | None = None,
    up_bias: Any | None = None,
    dn_bias: Any | None = None,
    scores: Any | None = None,
    residual: Any | None = None,
    fused_gu_max_m: int = DEFAULT_FUSED_GU_MAX_M,
    prefill_dequant_min_m: int = DEFAULT_PREFILL_DEQUANT_MIN_M,
    prefill_min_toks_per_expert: int = DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT,
    prefill_dequant_max_bytes: int = DEFAULT_PREFILL_DEQUANT_MAX_BYTES,
    group_decode_tasks: bool = False,
    prefill_routing_window: int | None = None,
    dequant_dtype: Any | None = None,
) -> Any:
    """Unified offline-permuted `oMX-XORT` MoE SwitchGLU (`uniform-xort`, `mxfp4|xort`, `affine_q4_g64|xort`).

    Dispatch policy:
      - **Fast `B=1` / low-batch (`M_tasks <= fused_gu_max_m` and `M_tok < prefill_dequant_min_m` on Metal):**
        Fused zero-SRAM, zero-spill `gate_up (+ bias) + act` QMV -> `down` QMV (+ exact FP32
        `dn + dn_bias` weighted combine into BF16 when `scores` is provided).
      - **Medium batch (`fused_gu_max_m < M_tasks` and `M_tok < prefill_dequant_min_m` on Metal):**
        Unfused mixed QMV `gate_up` -> compiled `act` -> mixed QMV `down`.
      - **Prefill (`M_tok >= prefill_dequant_min_m` or CPU):**
        Single hoisted `argsort` + single hoisted hot/cold `split` across `gate_up` & `down`,
        with strictly `<= prefill_dequant_max_bytes` (`<= 512 MiB`) active-expert-only chunked
        dequantization on cold XORT experts (NEVER full-`E` dense dequantization).
    """
    mx = _import_mlx()
    hfmt = normalize_hot_format(hot_format)
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    i_i = _validate_positive_int(interm_dim, "interm_dim")
    nh = int(n_hot)
    if nh < 0:
        raise ValueError(f"n_hot must be >= 0, got {nh}")
    if nh > 0 and hfmt == "none":
        raise ValueError(f"hot_format='none' requires n_hot == 0, got n_hot={nh}")
    max_dq_bytes = _validate_max_dequant_bytes(prefill_dequant_max_bytes)

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    exp_mx = experts if isinstance(experts, mx.array) else mx.array(experts)
    if x_mx.ndim < 1 or int(x_mx.shape[-1]) != k_i:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != k_dim={k_i}")
    top_k = int(exp_mx.shape[-1])
    x_2d = mx.contiguous(x_mx if x_mx.ndim == 2 else x_mx.reshape(-1, k_i))
    m_tokens = int(x_2d.shape[0])
    eid_flat = exp_mx.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_flat.size)
    if m_tasks == 0:
        if scores is not None:
            out_z = mx.zeros((*exp_mx.shape[:-1], k_i), dtype=mx.bfloat16)
            if residual is None:
                return out_z
            resid_mx = residual if isinstance(residual, mx.array) else mx.array(residual)
            return resid_mx.astype(mx.bfloat16) + out_z
        return mx.zeros((*exp_mx.shape, k_i), dtype=x_2d.dtype)
    if m_tasks != m_tokens * top_k:
        raise ValueError(f"Mismatch between x tokens ({m_tokens}) * top_k ({top_k}) and experts.size ({m_tasks})")

    gu_wh, gu_sh, gu_bh = _validate_hot_tensors(mx, hfmt, nh, 2 * i_i, k_i, gu_w_hot, gu_s_hot, gu_b_hot)
    dn_wh, dn_sh, dn_bh = _validate_hot_tensors(mx, hfmt, nh, k_i, i_i, dn_w_hot, dn_s_hot, dn_b_hot)

    e_cold = 0
    gu_xp = gu_xm = dn_xp = dn_xm = None
    if gu_xort_packed is not None and gu_xort_meta is not None:
        e_cold, gn, _, g2d = validate_xort_g128_tensors(gu_xort_packed, gu_xort_meta, K=k_i, L=depth)
        d_cold, dn_n, _, d2d = validate_xort_g128_tensors(dn_xort_packed, dn_xort_meta, K=i_i, L=depth)
        if g2d or d2d or gn != 2 * i_i or dn_n != k_i or e_cold != d_cold:
            raise ValueError(
                f"Incompatible cold XORT shapes: gu={gu_xort_packed.shape}, dn={getattr(dn_xort_packed, 'shape', None)}"
            )
        gu_xp = gu_xort_packed if isinstance(gu_xort_packed, mx.array) else mx.array(gu_xort_packed, dtype=mx.uint32)
        gu_xm = gu_xort_meta if isinstance(gu_xort_meta, mx.array) else mx.array(gu_xort_meta, dtype=mx.uint32)
        dn_xp = dn_xort_packed if isinstance(dn_xort_packed, mx.array) else mx.array(dn_xort_packed, dtype=mx.uint32)
        dn_xm = dn_xort_meta if isinstance(dn_xort_meta, mx.array) else mx.array(dn_xort_meta, dtype=mx.uint32)

    gu_b_mx = _normalize_gu_bias(mx, gu_bias, gate_bias, up_bias, gu_layout=lay)
    dn_b_mx = None if dn_bias is None else (dn_bias if isinstance(dn_bias, mx.array) else mx.array(dn_bias))
    scores_mx = None if scores is None else (scores if isinstance(scores, mx.array) else mx.array(scores))
    resid_mx = None if residual is None else (residual if isinstance(residual, mx.array) else mx.array(residual))

    # Fast zero-dequant Metal QMV path for low-batch decode (including B=1 fused gate_up + act!)
    if _metal_active(mx) and e_cold > 0 and m_tokens < int(prefill_dequant_min_m):
        lhs_gu = _get_lhs_repeat(mx, m_tokens, top_k)
        lhs_dn = _get_lhs_repeat(mx, m_tasks, 1)

        decode_routes = None
        if (group_decode_tasks and nh == 0 and depth == 12 and k_i == i_i == 2880
                and e_cold == 32 and top_k == 4 and 2 <= m_tokens <= 8
                and lay == "split" and act_n == "clamped_swiglu"):
            decode_routes = _get_decode_routes_kernel(mx)(
                inputs=[eid_flat, _get_u32_params(mx, m_tasks)],
                grid=(m_tasks, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(m_tasks,)], output_dtypes=[mx.uint32],
            )[0]

        if decode_routes is not None and m_tasks <= int(fused_gu_max_m):
            mid = _launch_grouped_decode(
                mx, x_2d, lhs_gu, eid_flat, decode_routes, gu_xp, gu_xm, gu_b_mx,
                2 * i_i, k_i, (swiglu_limit, swiglu_alpha),
            )
        elif m_tasks <= int(fused_gu_max_m):
            mid = _launch_omx_fused_gu_act_metal(
                mx,
                x_2d,
                lhs_gu,
                eid_flat,
                interm_dim=i_i,
                k_dim=k_i,
                n_hot=nh,
                hot_format=hfmt,
                L=depth,
                act=act_n,
                gu_layout=lay,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                w_hot=gu_wh,
                s_hot=gu_sh,
                b_hot=gu_bh,
                xort_packed=gu_xp,
                xort_meta=gu_xm,
                bias=gu_b_mx,
            )
        else:
            gu_out = _launch_omx_qmv_metal(
                mx,
                x_2d,
                lhs_gu,
                eid_flat,
                n_dim=2 * i_i,
                k_dim=k_i,
                n_hot=nh,
                hot_format=hfmt,
                L=depth,
                w_hot=gu_wh,
                s_hot=gu_sh,
                b_hot=gu_bh,
                xort_packed=gu_xp,
                xort_meta=gu_xm,
                bias=gu_b_mx,
                decode_routes=decode_routes,
            )
            mid = _get_compiled_act(mx, act_n, lay, swiglu_limit, swiglu_alpha)(gu_out)

        # Defer dn_bias into exact FP32 combine when `scores` is given; else apply inline in QMV
        dn_inline_bias = None if scores_mx is not None else dn_b_mx
        dn_flat = _launch_omx_qmv_metal(
            mx,
            mid,
            lhs_dn,
            eid_flat,
            n_dim=k_i,
            k_dim=i_i,
            n_hot=nh,
            hot_format=hfmt,
            L=depth,
            w_hot=dn_wh,
            s_hot=dn_sh,
            b_hot=dn_bh,
            xort_packed=dn_xp,
            xort_meta=dn_xm,
            bias=dn_inline_bias,
            decode_routes=decode_routes,
        )
        dn_per_exp = dn_flat.reshape(*exp_mx.shape, k_i)
        if scores_mx is None:
            return dn_per_exp
        return _combine_expert_outputs_f32_to_bf16(
            mx,
            dn_per_exp,
            scores_mx,
            dn_bias=dn_b_mx,
            experts=exp_mx,
            residual=resid_mx,
        )

    # Prefill (M_tok >= prefill_dequant_min_m), pure-hot, or CPU path:
    # Hoist single argsort + single hot/cold split across gate_up and down!
    order = mx.argsort(eid_flat)
    rhs_s = eid_flat[order]
    lhs_gu_s = (order // top_k).astype(mx.uint32)
    inv_order = mx.argsort(order)
    if nh == 0:
        shared_split: int | None = 0
    elif e_cold == 0:
        shared_split = m_tasks
    else:
        shared_split = int(mx.sum(rhs_s < mx.array(nh, dtype=mx.uint32)).item())  # guard: allow-sync

    # Keep the same dot product for each assignment as in the original prompt
    # windows. Reuse each dense weight slab across the complete prefill.
    dense_cold_tasks = None
    if prefill_routing_window is not None and prefill_routing_window < 1:
        raise ValueError("prefill_routing_window must be positive")
    if prefill_routing_window is not None and nh == 0 and m_tokens > prefill_routing_window:
        experts_np = np.asarray(rhs_s, dtype=np.int32)  # guard: allow-sync
        token_np = np.asarray(lhs_gu_s, dtype=np.int32)  # guard: allow-sync
        window_expert = (token_np // prefill_routing_window) * e_cold + experts_np
        counts = np.bincount(window_expert)
        dense_cold_tasks = counts[window_expert] >= prefill_min_toks_per_expert

    gu_s = moe_xort_mixed_qmv(
        x_2d,
        rhs_s,
        k_dim=k_i,
        n_dim=2 * i_i,
        n_hot=nh,
        hot_format=hfmt,
        L=depth,
        w_hot=gu_wh,
        s_hot=gu_sh,
        b_hot=gu_bh,
        xort_packed=gu_xp,
        xort_meta=gu_xm,
        bias=gu_b_mx,
        lhs_indices=lhs_gu_s,
        sorted_indices=True,
        prefill_dequant_min_m=1 if m_tokens >= int(prefill_dequant_min_m) else prefill_dequant_min_m,
        prefill_min_toks_per_expert=prefill_min_toks_per_expert,
        prefill_dequant_max_bytes=max_dq_bytes,
        dequant_dtype=dequant_dtype,
        split=shared_split,
        _dense_cold_tasks=dense_cold_tasks,
    )
    mid_s = _get_compiled_act(mx, act_n, lay, swiglu_limit, swiglu_alpha)(gu_s)
    lhs_dn_s = _get_lhs_repeat(mx, m_tasks, 1)
    dn_inline_bias = None if scores_mx is not None else dn_b_mx
    dn_s = moe_xort_mixed_qmv(
        mid_s,
        rhs_s,
        k_dim=i_i,
        n_dim=k_i,
        n_hot=nh,
        hot_format=hfmt,
        L=depth,
        w_hot=dn_wh,
        s_hot=dn_sh,
        b_hot=dn_bh,
        xort_packed=dn_xp,
        xort_meta=dn_xm,
        bias=dn_inline_bias,
        lhs_indices=lhs_dn_s,
        sorted_indices=True,
        prefill_dequant_min_m=1 if m_tokens >= int(prefill_dequant_min_m) else prefill_dequant_min_m,
        prefill_min_toks_per_expert=prefill_min_toks_per_expert,
        prefill_dequant_max_bytes=max_dq_bytes,
        dequant_dtype=dequant_dtype,
        split=shared_split,
        _dense_cold_tasks=dense_cold_tasks,
    )
    dn_per_exp = dn_s[inv_order].reshape(*exp_mx.shape, k_i)
    if scores_mx is None:
        return dn_per_exp
    return _combine_expert_outputs_f32_to_bf16(
        mx,
        dn_per_exp,
        scores_mx,
        dn_bias=dn_b_mx,
        experts=exp_mx,
        residual=resid_mx,
    )


@dataclass
class OmxXortMoEWeights:
    """Container bundling offline-permuted `oMX-XORT` layer tensors for clean engine integration."""

    k_dim: int
    interm_dim: int
    num_experts: int
    n_hot: int = 0
    hot_format: str = "none"
    L: int = DEFAULT_XORT_L
    act: str = "clamped_swiglu"
    gu_layout: str = "split"
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA
    gu_w_hot: Any | None = None
    gu_s_hot: Any | None = None
    gu_b_hot: Any | None = None
    gu_xort_packed: Any | None = None
    gu_xort_meta: Any | None = None
    dn_w_hot: Any | None = None
    dn_s_hot: Any | None = None
    dn_b_hot: Any | None = None
    dn_xort_packed: Any | None = None
    dn_xort_meta: Any | None = None
    gu_bias: Any | None = None
    dn_bias: Any | None = None

    def __call__(
        self,
        x: Any,
        experts: Any,
        scores: Any | None = None,
        *,
        residual: Any | None = None,
        group_decode_tasks: bool = False,
        prefill_routing_window: int | None = None,
        prefill_dequant_max_bytes: int = DEFAULT_PREFILL_DEQUANT_MAX_BYTES,
    ) -> Any:
        return moe_xort_mixed_switch_glu(
            x,
            experts,
            k_dim=self.k_dim,
            interm_dim=self.interm_dim,
            n_hot=self.n_hot,
            hot_format=self.hot_format,
            L=self.L,
            act=self.act,
            gu_layout=self.gu_layout,
            swiglu_limit=self.swiglu_limit,
            swiglu_alpha=self.swiglu_alpha,
            gu_w_hot=self.gu_w_hot,
            gu_s_hot=self.gu_s_hot,
            gu_b_hot=self.gu_b_hot,
            gu_xort_packed=self.gu_xort_packed,
            gu_xort_meta=self.gu_xort_meta,
            dn_w_hot=self.dn_w_hot,
            dn_s_hot=self.dn_s_hot,
            dn_b_hot=self.dn_b_hot,
            dn_xort_packed=self.dn_xort_packed,
            dn_xort_meta=self.dn_xort_meta,
            gu_bias=self.gu_bias,
            dn_bias=self.dn_bias,
            scores=scores,
            residual=residual,
            group_decode_tasks=group_decode_tasks,
            prefill_routing_window=prefill_routing_window,
            prefill_dequant_max_bytes=prefill_dequant_max_bytes,
        )


__all__ = [
    "DEFAULT_FUSED_GU_MAX_M",
    "DEFAULT_PREFILL_DEQUANT_MAX_BYTES",
    "DEFAULT_PREFILL_DEQUANT_MIN_M",
    "DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT",
    "DEFAULT_SWIGLU_ALPHA",
    "DEFAULT_SWIGLU_LIMIT",
    "E2M1_LUT_NP",
    "HARD_MAX_PREFILL_DEQUANT_BYTES",
    "OmxXortMoEWeights",
    "VALID_GU_LAYOUTS",
    "VALID_HOT_FORMATS",
    "VALID_MOE_ACTS",
    "apply_moe_act_np",
    "dequantize_affine_q4_g64_np",
    "dequantize_mxfp4_np",
    "moe_xort_mixed_qmv",
    "moe_xort_mixed_switch_glu",
    "normalize_gu_layout",
    "normalize_hot_format",
    "normalize_moe_act",
    "supports_windowed_xort_prefill",
    "reference_omx_xort_moe_np",
]
