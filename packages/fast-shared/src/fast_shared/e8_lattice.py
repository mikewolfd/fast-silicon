"""Conway-Sloane (1982) Algebraic E8 Lattice Quantization, Metal/NAX MoE Kernels & Adapters.

Implements zero-codebook-SRAM algebraic E8-2.0b / E8-3.0b quantization and high-throughput
Apple Silicon MoE execution:
  1. Exact Conway-Sloane (1982) nearest-point quantization for ``D_8`` and
     ``E_8 = D_8 U (D_8 + 1/2 * 1)`` plus Sabin-Gray (1984) per-g64 gain-shape
     encoding (`quantize_e8_block`, `quantize_e8_layer_weights`, `dequantize_e8_np`).
  2. In-register 32-lane simdgroup block-64 Walsh-Hadamard transform (`fwht64_metal`) with
     zero threadgroup memory and zero barriers.
  3. Zero-SRAM pure-register decode matmul (`gather_qmm_e8`) for low-batch decode (`M_tok <= 4`).
  4. Zero-host-sync grouped-expert and dense tiled matmul (`gather_qmm_e8_grouped`,
     `gather_qmm_e8_cl1152_grouped`, `qmm_e8`, `qmm_e8_cl1152`) with:
       - Apple10 NAX Metal 4 zero-`tg_x` direct-device `X` + bank-padded `Ws[BN x 72]`
         (`4.5-9.0 KiB` single-buffered TG SRAM, `relaxed=true`): `MPP::matmul2d` for
         small/mid dense (`M <= 32`) and scalar-register-unrolled `execution_simdgroup`
         `16x32x16` `NAXTile` for large dense (`BM=64/128`) & grouped MoE (`BM=16/32/64/128`),
       - ``simdgroup_matrix<float, 8, 8>`` (``BK = 32``) fallback on Apple9 / FP32, and
       - Pure-register ``B_tile = 4, RN = 4`` sparse grouped path for low expert reuse.
  5. Zero-SRAM in-register ``FWHT64(SiLU(gate) * up)`` fusion (`fused_swiglu_fwht64`),
     gated to ``M_rows >= 256`` by default for decode bit-exactness and prefill speedup.
  6. Drop-in MoE modules (`E8ExpertProjection`, `FastE8SwitchGLUAdapter`) and zero-spike
     per-layer safetensors discovery/loading helpers (`discover_e8_layer_files`,
     `load_e8_layer_tensors`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hw_check import supports_apple10_nax, supports_metal4_bf16

E8_DIM: int = 8
E8_GROUP_SIZE: int = 64
E8_NAX_BK_PADDED: int = 72  # 64 + 8 elements = 144 B/row (16 B aligned, zero TG bank conflicts)

E8_CL1152_TILE_ROWS: int = 4
E8_CL1152_TILE_GROUPS: int = 16
E8_CL1152_TILE_K: int = E8_CL1152_TILE_GROUPS * E8_GROUP_SIZE  # 1024
E8_CL1152_WORDS_PER_TILE: int = 288  # 256 code u32 + 32 scale u32 = 1152 B = 9 x 128 B (exact 2.250 bpw)
DEFAULT_E8_CL1152_MIN_K: int = 1024

DEFAULT_E8_ALPHA_GRID_2B: tuple[float, ...] = (0.75, 0.85, 0.95, 1.05, 1.15, 1.25)
DEFAULT_E8_ALPHA_GRID_3B: tuple[float, ...] = (1.45, 1.60, 1.75, 1.90, 2.05, 2.20)
DEFAULT_E8_GROUPED_MIN_TOKENS: int = 8
DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS: int = 256
DEFAULT_E8_DIRECT_BYPASS_MAX_AVG: float = 2.0
DEFAULT_E8_SIMDGROUP_MMA_MIN_AVG: float = 5.0
VALID_E8_BACKENDS: tuple[str, ...] = ("auto", "nax", "simdgroup")
VALID_E8_COMPAND_MODES: tuple[str, ...] = ("none", "wc1_c")
VALID_E8_INPUT_TRANSFORMS: tuple[str, ...] = ("fwht64", "none")

# Promoted E8-2b WC1_C parameters (fs-pstv): non-uniform bit-1 step c_b1=1.75
# with +-0.15625 mirrored shift encoded in IEEE-754 FP16 scales[g] sign bit
# via the exact central-negation identity C(1.75, +0.15625) == -C(1.75, -0.15625).
E8_2B_WC1_C_CB1: float = 1.75
E8_2B_WC1_C_SHIFT_OFFSET: float = 0.15625
E8_2B_WC1_C_SHIFT0: float = -1.78125  # -0.5 * (1.0 + 1.75 + 0.5) - 0.15625
E8_2B_WC1_C_SPAN_RATIO: float = 3.25 / 3.5


# ---------------------------------------------------------------------------
# Hardware Capability & Device Constant Caches
# ---------------------------------------------------------------------------

_APPLE10_NAX: bool | None = None
_METAL4_BF16: bool | None = None
_H64_NP_CACHE: np.ndarray | None = None
_H64_MX_F32_CACHE: mx.array | None = None

_PARAMS_U32_CACHE: dict[tuple[int, ...], mx.array] = {}
_DUMMY_U32: mx.array | None = None
_ZEROS_U32_CACHE: dict[int, mx.array] = {}
_LHS_REPEAT_CACHE: dict[tuple[int, int], mx.array] = {}
_ALPHA_CACHE: dict[tuple[float, ...], mx.array] = {}


def _metal_active() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _is_apple10_nax() -> bool:
    global _APPLE10_NAX
    if _APPLE10_NAX is None:
        _APPLE10_NAX = bool(supports_apple10_nax())
    return _APPLE10_NAX


def _is_metal4_bf16_supported() -> bool:
    global _METAL4_BF16
    if _METAL4_BF16 is None:
        _METAL4_BF16 = bool(supports_metal4_bf16())
    return _METAL4_BF16


def _get_h64_np() -> np.ndarray:
    global _H64_NP_CACHE
    if _H64_NP_CACHE is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        _H64_NP_CACHE = (h * np.float32(1.0 / 8.0)).astype(np.float32)
    return _H64_NP_CACHE


def _get_h64_mx_f32() -> mx.array:
    global _H64_MX_F32_CACHE
    if _H64_MX_F32_CACHE is None:
        arr = mx.array(_get_h64_np(), dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        _H64_MX_F32_CACHE = arr
    return _H64_MX_F32_CACHE


def _get_u32_params(*vals: int) -> mx.array:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_U32_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
        if len(_PARAMS_U32_CACHE) < 512:
            _PARAMS_U32_CACHE[key] = arr
    return arr


def _get_dummy_u32() -> mx.array:
    global _DUMMY_U32
    if _DUMMY_U32 is None:
        _DUMMY_U32 = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(_DUMMY_U32)  # guard: allow-eval
    return _DUMMY_U32


def _get_zeros_u32(n: int) -> mx.array:
    if n == 1:
        return _get_dummy_u32()
    arr = _ZEROS_U32_CACHE.get(n)
    if arr is None:
        arr = mx.zeros((n,), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
        if len(_ZEROS_U32_CACHE) < 128:
            _ZEROS_U32_CACHE[n] = arr
    return arr


def _get_lhs_repeat(b_dim: int, top_k: int) -> mx.array:
    key = (int(b_dim), int(top_k))
    arr = _LHS_REPEAT_CACHE.get(key)
    if arr is None:
        arr = mx.repeat(mx.arange(b_dim, dtype=mx.uint32), top_k)
        mx.eval(arr)  # guard: allow-eval
        if len(_LHS_REPEAT_CACHE) < 128:
            _LHS_REPEAT_CACHE[key] = arr
    return arr


def _get_alphas_mx(alpha_grid: tuple[float, ...]) -> mx.array:
    arr = _ALPHA_CACHE.get(alpha_grid)
    if arr is None:
        arr = mx.array(list(alpha_grid), dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        if len(_ALPHA_CACHE) < 64:
            _ALPHA_CACHE[alpha_grid] = arr
    return arr


def _dtype_tag(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _metal_type_name(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat16_t"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _mpp_type_name(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _shift_base(bits: int, symmetric: bool) -> float:
    half_m = float(1 << (bits - 1))  # 2.0 for 2-bit, 4.0 for 3-bit
    return -half_m + (0.25 if symmetric else 0.0)


def _validate_e8_compand_mode(
    compand_mode: str,
    *,
    bits: int,
    symmetric: bool = True,
) -> str:
    if compand_mode not in VALID_E8_COMPAND_MODES:
        raise ValueError(
            f"Unsupported compand_mode={compand_mode!r}; expected one of {VALID_E8_COMPAND_MODES}"
        )
    if compand_mode == "wc1_c":
        if bits != 2:
            raise ValueError(
                f"compand_mode='wc1_c' is only supported for bits=2, got bits={bits}"
            )
        if not symmetric:
            raise ValueError("compand_mode='wc1_c' requires symmetric=True")
    return compand_mode


def _e8_wc1_c_levels() -> tuple[np.ndarray, np.ndarray]:
    l0 = np.array(
        [
            E8_2B_WC1_C_SHIFT0,
            E8_2B_WC1_C_SHIFT0 + 1.0,
            E8_2B_WC1_C_SHIFT0 + E8_2B_WC1_C_CB1,
            E8_2B_WC1_C_SHIFT0 + 1.0 + E8_2B_WC1_C_CB1,
        ],
        dtype=np.float64,
    )
    return l0, l0 + 0.5


def _nearest_d8_warped_4(v2: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact nearest point in parity-constrained ``{u in {0..3}^8 : sum(u) even}`` for arbitrary 4-level table."""
    l0, l1, l2, l3 = float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3])
    d_e0 = (v2 - l0) ** 2
    d_e2 = (v2 - l2) ** 2
    u_e = np.where(d_e2 < d_e0, np.int32(2), np.int32(0))
    c_e = np.minimum(d_e0, d_e2)

    d_o1 = (v2 - l1) ** 2
    d_o3 = (v2 - l3) ** 2
    u_o = np.where(d_o3 < d_o1, np.int32(3), np.int32(1))
    c_o = np.minimum(d_o1, d_o3)

    pick_odd = c_o < c_e
    u = np.where(pick_odd, u_o, u_e)
    d2 = np.sum(np.minimum(c_e, c_o), axis=-1)

    parity_odd = (np.sum(pick_odd, axis=-1) & 1) != 0
    if np.any(parity_odd):
        delta = np.abs(c_o[parity_odd] - c_e[parity_odd])
        j = np.argmin(delta, axis=-1)
        rows = np.arange(j.shape[0])
        u_p = u[parity_odd].copy()
        u_p[rows, j] = np.where(
            pick_odd[parity_odd][rows, j],
            u_e[parity_odd][rows, j],
            u_o[parity_odd][rows, j],
        )
        u[parity_odd] = u_p
        d2[parity_odd] += delta[rows, j]

    y = levels[u]
    return y, u.astype(np.uint32), d2


def _nearest_e8_warped_2b(
    v: np.ndarray, l0: np.ndarray, l1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact nearest point in warped 2-bit ``E_8`` codebook ``L0 U L1`` preserving ``D_8`` bit-0 parity."""
    v2 = np.asarray(v, dtype=np.float64).reshape(-1, E8_DIM)
    y0, u0, d0 = _nearest_d8_warped_4(v2, l0)
    y1, u1, d1 = _nearest_d8_warped_4(v2, l1)
    coset = (d1 < d0).astype(np.uint32)
    u = np.where(coset[:, None] == 1, u1, u0).astype(np.uint32)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def _select_k_lanes(k_dim: int, max_k_lanes: int = 32) -> int:
    """Pick the optimal power-of-2 K-reduction lane count ``<= max_k_lanes``.

    Starts from the largest power-of-2 ``kl_max <= min(max_k_lanes, num_groups)``
    (preserving threadgroup parallelism, hardware ``simd_sum`` at 32 lanes, and contiguous
    DRAM burst coalescing for ``RN=4`` kernels), and steps down one octave to
    ``kl_half = kl_max // 2`` whenever doing so lifts SIMD lane utilization by ``>= 18%``
    relative (for example: ``K=2560 (40g): 32->16``, ``K=2816 (44g): 32->16``,
    ``K=1536 (24g): 16->8``, ``K=1280 (20g): 16->8``, ``K=192 (3g): 2->1``).
    Avoids dropping to ``k_lanes=4`` on large ``K`` (which starves GPU threadgroup
    occupancy and splits 128 B cache lines on ``RN=4`` decode) and keeps ``k_lanes=32``
    when already ``>= 87.5%`` utilized (``K=3584, 4096, 9216, 11008``).
    """
    num_groups = k_dim // E8_GROUP_SIZE
    cap = min(max_k_lanes, num_groups)
    if cap <= 1:
        return 1
    kl_max = 1
    while (kl_max << 1) <= cap:
        kl_max <<= 1
    if kl_max == 1:
        return 1
    iters_max = (num_groups + kl_max - 1) // kl_max
    util_max = float(num_groups) / float(iters_max * kl_max)
    kl_half = kl_max >> 1
    iters_half = (num_groups + kl_half - 1) // kl_half
    util_half = float(num_groups) / float(iters_half * kl_half)
    if util_half >= util_max * 1.18:
        return kl_half
    return kl_max


# ---------------------------------------------------------------------------
# 1. Conway & Sloane (1982) Exact Nearest-E8 Lattice Core & Bit-Packing
# ---------------------------------------------------------------------------


def e8_roots_240() -> np.ndarray:
    """Return all 240 minimal vectors (roots) of ``E_8``, each with squared norm ``||v||^2 = 2``."""
    roots: list[np.ndarray] = []
    for i in range(E8_DIM):
        for j in range(i + 1, E8_DIM):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = np.zeros(E8_DIM, dtype=np.float64)
                    v[i] = si
                    v[j] = sj
                    roots.append(v)
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            v = np.array(
                [-0.5 if (mask >> b) & 1 else 0.5 for b in range(E8_DIM)],
                dtype=np.float64,
            )
            roots.append(v)
    return np.stack(roots, axis=0)


def nearest_d8(x: np.ndarray) -> np.ndarray:
    """Conway & Sloane (1982) exact nearest point in ``D_8 = {z in Z^8 : sum(z) even}``."""
    v = np.asarray(x, dtype=np.float64)
    orig_shape = v.shape
    v2 = v.reshape(-1, E8_DIM)
    f = np.rint(v2)
    diff = v2 - f
    parity_odd = (np.sum(f.astype(np.int64), axis=-1) & 1) != 0
    if np.any(parity_odd):
        idx = np.argmax(np.abs(diff), axis=-1)
        g = f.copy()
        rows = np.arange(v2.shape[0])
        step = np.where(diff[rows, idx] >= 0.0, 1.0, -1.0)
        g[rows, idx] += step
        out = np.where(parity_odd[:, None], g, f)
    else:
        out = f
    return out.reshape(orig_shape)


def nearest_e8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conway & Sloane (1982) exact nearest point in ``E_8 = D_8 U (D_8 + 1/2 * 1)``.

    Returns ``(y, coset)`` where ``y`` is the exact nearest ``E_8`` point and ``coset in {0, 1}``.
    """
    v = np.asarray(x, dtype=np.float64)
    orig_shape = v.shape
    v2 = v.reshape(-1, E8_DIM)
    y0 = nearest_d8(v2)
    y1 = nearest_d8(v2 - 0.5) + 0.5
    d0 = np.sum((v2 - y0) ** 2, axis=-1)
    d1 = np.sum((v2 - y1) ** 2, axis=-1)
    coset = (d1 < d0).astype(np.uint8)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y.reshape(orig_shape), coset.reshape(orig_shape[:-1])


def nearest_d8_bounded(v: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Exact nearest point in ``D_8 intersect [lo, hi]^8`` via separable convex parity flip."""
    v2 = np.asarray(v, dtype=np.float64).reshape(-1, E8_DIM)
    f = np.clip(np.rint(v2), float(lo), float(hi))
    parity_odd = (np.sum(f.astype(np.int64), axis=-1) & 1) != 0
    if np.any(parity_odd):
        vp = v2[parity_odd]
        fp = f[parity_odd].copy()
        cost_plus = np.where(fp + 1.0 <= hi, 1.0 + 2.0 * (fp - vp), np.inf)
        cost_minus = np.where(fp - 1.0 >= lo, 1.0 - 2.0 * (fp - vp), np.inf)
        use_plus = cost_plus <= cost_minus
        best_cost = np.minimum(cost_plus, cost_minus)
        j = np.argmin(best_cost, axis=-1)
        rows = np.arange(vp.shape[0])
        fp[rows, j] += np.where(use_plus[rows, j], 1.0, -1.0)
        f[parity_odd] = fp
    return f.astype(np.int32)


def nearest_e8_bounded(
    v: np.ndarray,
    *,
    bits: int,
    symmetric: bool = True,
    compand_mode: str = "none",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact nearest point in the algebraic bit-packed ``E_8`` codebook for ``bits in {2, 3}``.

    For ``compand_mode == 'none'``, codebook points satisfy ``y = u + (shift_base + 0.5 * coset)``
    with ``u in {0..2^bits - 1}^8``, ``sum(u) == 0 (mod 2)``, and ``coset in {0, 1}``.
    For ``bits == 2, compand_mode == 'wc1_c'``, codebook points satisfy
    ``y = -1.78125 + (u & 1) + 1.75 * ((u >> 1) & 1) + 0.5 * coset``.
    """
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    if compand_mode == "wc1_c":
        l0, l1 = _e8_wc1_c_levels()
        return _nearest_e8_warped_2b(v, l0, l1)

    hi = (1 << bits) - 1
    shift_base = _shift_base(bits, symmetric)
    v2 = np.asarray(v, dtype=np.float64).reshape(-1, E8_DIM)

    u0 = nearest_d8_bounded(v2 - shift_base, 0, hi)
    y0 = u0.astype(np.float64) + shift_base

    u1 = nearest_d8_bounded(v2 - (shift_base + 0.5), 0, hi)
    y1 = u1.astype(np.float64) + (shift_base + 0.5)

    d0 = np.sum((v2 - y0) ** 2, axis=-1)
    d1 = np.sum((v2 - y1) ** 2, axis=-1)
    coset = (d1 < d0).astype(np.uint32)
    u = np.where(coset[:, None] == 1, u1, u0).astype(np.uint32)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def pack_e8_codes(u: np.ndarray, coset: np.ndarray, *, bits: int) -> np.ndarray:
    """Pack ``(..., 8)`` even-parity integers ``u`` + ``(...)`` coset bit into uint32 words.

    - ``bits == 2``: 16-bit codes packed 2 per uint32 -> last dim ``num_vecs // 2``.
    - ``bits == 3``: 24-bit codes packed 4 per 3 uint32 -> last dim ``(num_vecs // 4) * 3``.
    """
    u_u32 = np.asarray(u, dtype=np.uint32)
    c_u32 = np.asarray(coset, dtype=np.uint32)
    prefix = u_u32.shape[:-1]
    if u_u32.shape[-1] != E8_DIM:
        raise ValueError(f"Expected last dim {E8_DIM}, got {u_u32.shape}")
    if not np.all((np.sum(u_u32, axis=-1) & 1) == 0):
        raise ValueError("Non-D8 odd-parity vector passed to pack_e8_codes")

    if bits == 2:
        code16 = (
            (u_u32[..., 0] & 3)
            | ((u_u32[..., 1] & 3) << 2)
            | ((u_u32[..., 2] & 3) << 4)
            | ((u_u32[..., 3] & 3) << 6)
            | ((u_u32[..., 4] & 3) << 8)
            | ((u_u32[..., 5] & 3) << 10)
            | ((u_u32[..., 6] & 3) << 12)
            | (((u_u32[..., 7] >> 1) & 1) << 14)
            | ((c_u32 & 1) << 15)
        ).astype(np.uint32)
        pairs = code16.reshape(*prefix[:-1], prefix[-1] // 2, 2)
        return (pairs[..., 0] | (pairs[..., 1] << np.uint32(16))).astype(np.uint32)

    if bits == 3:
        code24 = (
            (u_u32[..., 0] & 7)
            | ((u_u32[..., 1] & 7) << 3)
            | ((u_u32[..., 2] & 7) << 6)
            | ((u_u32[..., 3] & 7) << 9)
            | ((u_u32[..., 4] & 7) << 12)
            | ((u_u32[..., 5] & 7) << 15)
            | ((u_u32[..., 6] & 7) << 18)
            | (((u_u32[..., 7] >> 1) & 3) << 21)
            | ((c_u32 & 1) << 23)
        ).astype(np.uint32)
        quads = code24.reshape(*prefix[:-1], prefix[-1] // 4, 4)
        c0, c1, c2, c3 = quads[..., 0], quads[..., 1], quads[..., 2], quads[..., 3]
        w0 = c0 | ((c1 & np.uint32(0xFF)) << np.uint32(24))
        w1 = (c1 >> np.uint32(8)) | ((c2 & np.uint32(0xFFFF)) << np.uint32(16))
        w2 = (c2 >> np.uint32(16)) | (c3 << np.uint32(8))
        triples = np.stack([w0, w1, w2], axis=-1)
        return triples.reshape(*prefix[:-1], (prefix[-1] // 4) * 3).astype(np.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


def unpack_e8_codes(packed: np.ndarray, *, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `pack_e8_codes`: returns ``(u, coset)`` with exact XOR parity recovery."""
    w = np.asarray(packed, dtype=np.uint32)
    prefix = w.shape[:-1]
    last = w.shape[-1]

    if bits == 2:
        c_lo = w & np.uint32(0xFFFF)
        c_hi = w >> np.uint32(16)
        codes = np.stack([c_lo, c_hi], axis=-1).reshape(*prefix, last * 2)
        u = np.zeros((*codes.shape, E8_DIM), dtype=np.uint32)
        for i in range(7):
            u[..., i] = (codes >> np.uint32(2 * i)) & np.uint32(3)
        p7 = np.sum(u[..., :7], axis=-1) & np.uint32(1)
        u[..., 7] = (((codes >> np.uint32(14)) & np.uint32(1)) << np.uint32(1)) | p7
        coset = (codes >> np.uint32(15)) & np.uint32(1)
        return u, coset

    if bits == 3:
        if last % 3 != 0:
            raise ValueError(f"For bits=3, packed last dim {last} must be divisible by 3")
        triples = w.reshape(*prefix, last // 3, 3)
        w0, w1, w2 = triples[..., 0], triples[..., 1], triples[..., 2]
        c0 = w0 & np.uint32(0xFFFFFF)
        c1 = (w0 >> np.uint32(24)) | ((w1 & np.uint32(0xFFFF)) << np.uint32(8))
        c2 = (w1 >> np.uint32(16)) | ((w2 & np.uint32(0xFF)) << np.uint32(16))
        c3 = w2 >> np.uint32(8)
        codes = np.stack([c0, c1, c2, c3], axis=-1).reshape(*prefix, (last // 3) * 4)
        u = np.zeros((*codes.shape, E8_DIM), dtype=np.uint32)
        for i in range(7):
            u[..., i] = (codes >> np.uint32(3 * i)) & np.uint32(7)
        p7 = np.sum(u[..., :7], axis=-1) & np.uint32(1)
        u[..., 7] = (((codes >> np.uint32(21)) & np.uint32(3)) << np.uint32(1)) | p7
        coset = (codes >> np.uint32(23)) & np.uint32(1)
        return u, coset

    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


def dequantize_e8_np(
    codes: np.ndarray,
    scales: np.ndarray,
    *,
    bits: int = 3,
    symmetric: bool = True,
    compand_mode: str = "none",
) -> np.ndarray:
    """Exact FP32 reference dequantizer for bit-packed algebraic ``E_8`` weights."""
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    u, coset = unpack_e8_codes(codes, bits=bits)
    if compand_mode == "wc1_c":
        u_lo = (u & np.uint32(1)).astype(np.float32)
        u_b1 = ((u >> np.uint32(1)) & np.uint32(1)).astype(np.float32)
        y = (
            np.float32(E8_2B_WC1_C_SHIFT0)
            + u_lo
            + np.float32(E8_2B_WC1_C_CB1) * u_b1
            + (np.float32(0.5) * coset.astype(np.float32))[..., None]
        )
    else:
        shift_base = _shift_base(bits, symmetric)
        y = u.astype(np.float32) + (shift_base + 0.5 * coset.astype(np.float32))[..., None]
    e_dim, n_dim, n_vecs, _ = y.shape
    k_dim = n_vecs * E8_DIM
    sc = np.asarray(scales, dtype=np.float16).astype(np.float32)
    yg = y.reshape(e_dim, n_dim, k_dim // E8_GROUP_SIZE, E8_GROUP_SIZE)
    return (yg * sc[..., None]).reshape(e_dim, n_dim, k_dim)


# ---------------------------------------------------------------------------
# 1B. Cache-Line-Aligned Inline-Scale `cl_r4k1024` (1152 B = 9x128 B) E8-2b Codec
# ---------------------------------------------------------------------------


def pack_e8_2b_cl1152(
    codes: np.ndarray | mx.array,
    scales: np.ndarray | mx.array,
) -> np.ndarray:
    """Losslessly pack E8-2b ``(E, N, K//16)`` codes + ``(E, N, K//64)`` FP16 scales into ``cl_r4k1024``.

    Each super-tile packs ``4`` output rows × ``1024`` weights (``16`` g64 groups) into
    ``288`` uint32 words (``1152 B = 9 × 128 B`` exact Apple Silicon cache lines, exact ``2.250 bpw``):
      - Words ``0..255`` (``1024 B = 8 × 128 B``): 4 rows × ``256 B`` unmodified 16-bit E8-2b codes.
      - Words ``256..287`` (``128 B = 1 × 128 B``): group-interleaved FP16 scales
        ``uint2(half2(sc_r0[g], sc_r1[g]), half2(sc_r2[g], sc_r3[g]))`` for ``g in 0..15``.

    Non-aligned ``N`` or ``K % 64 == 0`` (e.g., ``N=133, K=192``) are losslessly zero-scale-padded.
    """
    c_u32 = np.asarray(codes, dtype=np.uint32)
    sc = np.asarray(scales, dtype=np.float16)
    if c_u32.ndim != 3 or sc.ndim != 3:
        raise ValueError(
            f"Expected 3D (E, N, *) tensors, got codes={c_u32.shape}, scales={sc.shape}"
        )
    e_dim, n_dim, num_groups = sc.shape
    if c_u32.shape != (e_dim, n_dim, num_groups * 4):
        raise ValueError(
            f"Shape mismatch for E8-2b cl1152: codes={c_u32.shape}, scales={sc.shape}"
        )

    n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    pad_n = n_blk4 * E8_CL1152_TILE_ROWS - n_dim
    k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    pad_g = k_tiles * E8_CL1152_TILE_GROUPS - num_groups

    c_grp = c_u32.reshape(e_dim, n_dim, num_groups, 4)
    sc_u16 = sc.view(np.uint16)

    if pad_n > 0:
        c_grp = np.concatenate(
            [c_grp, np.zeros((e_dim, pad_n, num_groups, 4), dtype=np.uint32)], axis=1
        )
        sc_u16 = np.concatenate(
            [sc_u16, np.zeros((e_dim, pad_n, num_groups), dtype=np.uint16)], axis=1
        )
    if pad_g > 0:
        c_grp = np.concatenate(
            [c_grp, np.zeros((e_dim, n_blk4 * 4, pad_g, 4), dtype=np.uint32)], axis=2
        )
        sc_u16 = np.concatenate(
            [sc_u16, np.zeros((e_dim, n_blk4 * 4, pad_g), dtype=np.uint16)], axis=2
        )

    c_t = c_grp.reshape(e_dim, n_blk4, 4, k_tiles, 16, 4)
    c_t = np.transpose(c_t, (0, 1, 3, 2, 4, 5)).reshape(e_dim, n_blk4, k_tiles, 256)

    s_t = sc_u16.reshape(e_dim, n_blk4, 4, k_tiles, 16)
    s_t = np.transpose(s_t, (0, 1, 3, 4, 2)).astype(np.uint32)
    s_lo = s_t[..., 0] | (s_t[..., 1] << np.uint32(16))
    s_hi = s_t[..., 2] | (s_t[..., 3] << np.uint32(16))
    s_words = np.stack([s_lo, s_hi], axis=-1).reshape(e_dim, n_blk4, k_tiles, 32)

    out = np.concatenate([c_t, s_words], axis=-1).reshape(
        e_dim, n_blk4, k_tiles * E8_CL1152_WORDS_PER_TILE
    )
    return np.ascontiguousarray(out, dtype=np.uint32)


def unpack_e8_2b_cl1152(
    cl_fused: np.ndarray | mx.array,
    *,
    n_dim: int,
    k_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse of `pack_e8_2b_cl1152` -> ``(codes_u32, scales_f16)``."""
    w = np.asarray(cl_fused, dtype=np.uint32)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D cl1152 tensor, got shape {w.shape}")
    if n_dim <= 0 or k_dim <= 0 or k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid n_dim={n_dim}, k_dim={k_dim}; k_dim must be a positive multiple of {E8_GROUP_SIZE}"
        )
    e_dim, n_blk4, last = w.shape
    num_groups = k_dim // E8_GROUP_SIZE
    exp_n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    exp_k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    exp_last = exp_k_tiles * E8_CL1152_WORDS_PER_TILE
    if n_blk4 != exp_n_blk4 or last != exp_last:
        raise ValueError(
            f"cl1152 shape {w.shape} mismatches n_dim={n_dim}, k_dim={k_dim} "
            f"(expected ({e_dim}, {exp_n_blk4}, {exp_last}))"
        )

    wt = w.reshape(e_dim, n_blk4, exp_k_tiles, E8_CL1152_WORDS_PER_TILE)
    c_t = wt[..., :256].reshape(e_dim, n_blk4, exp_k_tiles, 4, 16, 4)
    c_full = np.transpose(c_t, (0, 1, 3, 2, 4, 5)).reshape(
        e_dim, n_blk4 * 4, exp_k_tiles * 16, 4
    )
    codes = np.ascontiguousarray(
        c_full[:, :n_dim, :num_groups, :].reshape(e_dim, n_dim, num_groups * 4),
        dtype=np.uint32,
    )

    s_w = wt[..., 256:].reshape(e_dim, n_blk4, exp_k_tiles, 16, 2)
    r0 = (s_w[..., 0] & np.uint32(0xFFFF)).astype(np.uint16)
    r1 = (s_w[..., 0] >> np.uint32(16)).astype(np.uint16)
    r2 = (s_w[..., 1] & np.uint32(0xFFFF)).astype(np.uint16)
    r3 = (s_w[..., 1] >> np.uint32(16)).astype(np.uint16)
    s_all = np.stack([r0, r1, r2, r3], axis=-1)
    s_full = np.transpose(s_all, (0, 1, 4, 2, 3)).reshape(
        e_dim, n_blk4 * 4, exp_k_tiles * 16
    )
    scales = np.ascontiguousarray(s_full[:, :n_dim, :num_groups]).view(np.float16)
    return codes, scales


def dequantize_e8_2b_cl1152_np(
    cl_fused: np.ndarray | mx.array,
    *,
    n_dim: int,
    k_dim: int,
    symmetric: bool = True,
    compand_mode: str = "none",
) -> np.ndarray:
    """Exact FP32 reference dequantizer for ``cl_r4k1024`` inline-scale E8-2b weights."""
    _validate_e8_compand_mode(compand_mode, bits=2, symmetric=symmetric)
    codes, scales = unpack_e8_2b_cl1152(cl_fused, n_dim=n_dim, k_dim=k_dim)
    return dequantize_e8_np(
        codes, scales, bits=2, symmetric=symmetric, compand_mode=compand_mode
    )


def pack_e8_2b_cl1152_mx(codes: mx.array, scales: mx.array) -> mx.array:
    """Fast zero-NumPy pure-MLX packer from existing E8-2b ``(codes, scales)`` to ``cl_r4k1024``."""
    if codes.ndim != 3 or scales.ndim != 3:
        raise ValueError(
            f"Expected 3D (E, N, *) tensors, got codes={codes.shape}, scales={scales.shape}"
        )
    e_dim, n_dim, num_groups = (
        int(scales.shape[0]),
        int(scales.shape[1]),
        int(scales.shape[2]),
    )
    if tuple(int(d) for d in codes.shape) != (e_dim, n_dim, num_groups * 4):
        raise ValueError(
            f"Shape mismatch for E8-2b cl1152: codes={codes.shape}, scales={scales.shape}"
        )

    c_u32 = codes if codes.dtype == mx.uint32 else codes.astype(mx.uint32)
    sc_f16 = scales if scales.dtype == mx.float16 else scales.astype(mx.float16)
    sc_u16 = sc_f16.view(mx.uint16)

    n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    pad_n = n_blk4 * E8_CL1152_TILE_ROWS - n_dim
    k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    pad_g = k_tiles * E8_CL1152_TILE_GROUPS - num_groups

    c_grp = c_u32.reshape(e_dim, n_dim, num_groups, 4)
    if pad_n > 0:
        c_grp = mx.pad(c_grp, [(0, 0), (0, pad_n), (0, 0), (0, 0)])
        sc_u16 = mx.pad(sc_u16, [(0, 0), (0, pad_n), (0, 0)])
    if pad_g > 0:
        c_grp = mx.pad(c_grp, [(0, 0), (0, 0), (0, pad_g), (0, 0)])
        sc_u16 = mx.pad(sc_u16, [(0, 0), (0, 0), (0, pad_g)])

    c_t = mx.transpose(
        c_grp.reshape(e_dim, n_blk4, 4, k_tiles, 16, 4), (0, 1, 3, 2, 4, 5)
    ).reshape(e_dim, n_blk4, k_tiles, 256)

    # Little-endian ARM64: 4 contiguous uint16 scales [r0, r1, r2, r3] view directly as 2 uint32s
    # word0 = r0 | (r1 << 16), word1 = r2 | (r3 << 16) with zero bit-shift overhead.
    s_u16 = mx.contiguous(
        mx.transpose(sc_u16.reshape(e_dim, n_blk4, 4, k_tiles, 16), (0, 1, 3, 4, 2))
    )
    s_words = s_u16.view(mx.uint32).reshape(e_dim, n_blk4, k_tiles, 32)

    return mx.contiguous(
        mx.concatenate([c_t, s_words], axis=-1).reshape(
            e_dim, n_blk4, k_tiles * E8_CL1152_WORDS_PER_TILE
        )
    )


def unpack_e8_2b_cl1152_mx(
    cl_fused: mx.array,
    *,
    n_dim: int,
    k_dim: int,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX inverse of `pack_e8_2b_cl1152_mx` -> ``(codes_u32, scales_f16)``."""
    if cl_fused.ndim != 3:
        raise ValueError(f"Expected 3D cl1152 tensor, got shape {cl_fused.shape}")
    if n_dim <= 0 or k_dim <= 0 or k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid n_dim={n_dim}, k_dim={k_dim}; k_dim must be a positive multiple of {E8_GROUP_SIZE}"
        )
    e_dim, n_blk4, last = (
        int(cl_fused.shape[0]),
        int(cl_fused.shape[1]),
        int(cl_fused.shape[2]),
    )
    num_groups = k_dim // E8_GROUP_SIZE
    exp_n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    exp_k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    exp_last = exp_k_tiles * E8_CL1152_WORDS_PER_TILE
    if n_blk4 != exp_n_blk4 or last != exp_last:
        raise ValueError(
            f"cl1152 shape {cl_fused.shape} mismatches n_dim={n_dim}, k_dim={k_dim} "
            f"(expected ({e_dim}, {exp_n_blk4}, {exp_last}))"
        )

    wt = cl_fused.reshape(e_dim, n_blk4, exp_k_tiles, E8_CL1152_WORDS_PER_TILE)
    c_t = wt[..., :256].reshape(e_dim, n_blk4, exp_k_tiles, 4, 16, 4)
    c_full = mx.transpose(c_t, (0, 1, 3, 2, 4, 5)).reshape(
        e_dim, n_blk4 * 4, exp_k_tiles * 16, 4
    )
    codes = mx.contiguous(
        c_full[:, :n_dim, :num_groups, :].reshape(e_dim, n_dim, num_groups * 4)
    )

    s_u32 = mx.contiguous(wt[..., 256:])
    s_f16 = s_u32.view(mx.float16).reshape(e_dim, n_blk4, exp_k_tiles, 16, 4)
    s_full = mx.transpose(s_f16, (0, 1, 4, 2, 3)).reshape(
        e_dim, n_blk4 * 4, exp_k_tiles * 16
    )
    scales = mx.contiguous(s_full[:, :n_dim, :num_groups])
    return codes, scales


def quantize_e8_block(
    w: np.ndarray | mx.array,
    *,
    bits: int = 3,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    compand_mode: str = "none",
    h_diag: Any | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Quantize ``(E, N, K)`` weights into headerless bit-packed algebraic ``E_8`` codes + g64 FP16 gains.

    For each g64 group (8 consecutive 8D vectors), searches the Sabin-Gray radial scaling factor
    ``alpha`` minimizing reconstruction MSE on the exact Conway-Sloane bounded ``E_8`` codebook,
    then stores the closed-form optimal least-squares gain ``s = <w, y> / <y, y>`` in FP16.

    Defaults to ``compand_mode="none"`` to preserve exact encode/decode symmetry with raw headerless
    decoders (`dequantize_e8_np`, `gather_qmm_e8*`). Passing ``compand_mode="auto"`` resolves to
    ``"wc1_c"`` for symmetric ``bits == 2`` and ``"none"`` for ``bits == 3`` (strictly preserving
    the Dead-End Row 70 ``E8-3b`` fence) or asymmetric ``bits == 2``; self-describing APIs
    (`save_e8_model_dir`, `quantize_e8_layer_weights`) default to ``compand_mode="auto"``.

    When ``h_diag`` is supplied (``fs-gsny`` / ``fs-qiq5`` / ``fs-kg14``), delegates directly to
    ``fast_shared.weighted_cvp.quantize_e8_weighted_cvp`` (``compand_mode='none'``) or
    ``fast_shared.weighted_cvp.quantize_e8_2b_wc1_c_weighted`` (``bits == 2, symmetric=True,
    compand_mode='wc1_c'``) emitting the identical wire format.

    When ``bits == 2`` and ``eff_compand == 'wc1_c'``, searches both signs ``(+w, -w)`` against
    the non-uniform ``c_b1 = 1.75, shift_offset = -0.15625`` codebook and stores the mirrored
    sign directly in the IEEE-754 FP16 ``scales[g]`` sign bit (zero extra bytes).
    """
    if bits not in (2, 3):
        raise ValueError(f"Expected bits in {{2, 3}}, got {bits}")
    eff_compand = (
        ("wc1_c" if (bits == 2 and symmetric) else "none")
        if compand_mode == "auto"
        else compand_mode
    )
    _validate_e8_compand_mode(eff_compand, bits=bits, symmetric=symmetric)
    if h_diag is not None:
        if eff_compand == "wc1_c":
            from .weighted_cvp import quantize_e8_2b_wc1_c_weighted

            c_mx, s_mx = quantize_e8_2b_wc1_c_weighted(
                w,
                h_diag,
                alpha_grid=alpha_grid,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                return_mlx=True,
            )
            return c_mx, s_mx
        from .weighted_cvp import quantize_e8_weighted_cvp

        c_mx, s_mx = quantize_e8_weighted_cvp(
            w,
            h_diag,
            bits=bits,
            symmetric=symmetric,
            alpha_grid=alpha_grid,
            use_esg=use_esg,
            damp_ratio=damp_ratio,
            return_mlx=True,
        )
        return c_mx, s_mx
    w_f64 = np.asarray(w, dtype=np.float64)
    if w_f64.ndim != 3:
        raise ValueError(f"Expected 3D weight tensor (E, N, K), got shape {w_f64.shape}")
    e_dim, n_dim, k_dim = w_f64.shape
    if k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {E8_GROUP_SIZE}")

    num_groups = k_dim // E8_GROUP_SIZE
    wg = w_f64.reshape(e_dim * n_dim * num_groups, E8_GROUP_SIZE // E8_DIM, E8_DIM)
    g_tot = wg.shape[0]
    g_rms = np.sqrt(np.mean(wg * wg, axis=(1, 2), keepdims=True)) + 1e-12
    wn = wg / g_rms

    best_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_u = np.zeros((g_tot, 8, E8_DIM), dtype=np.uint32)
    best_c = np.zeros((g_tot, 8), dtype=np.uint32)
    best_s = np.zeros((g_tot,), dtype=np.float16)

    if eff_compand == "wc1_c":
        l0, l1 = _e8_wc1_c_levels()
        eff_alphas = (
            tuple(a * E8_2B_WC1_C_SPAN_RATIO for a in DEFAULT_E8_ALPHA_GRID_2B)
            if alpha_grid is None
            else tuple(float(a) for a in alpha_grid)
        )
        for sign in (1.0, -1.0):
            wg_s = wg if sign > 0.0 else -wg
            wn_s = wn if sign > 0.0 else -wn
            for alpha in eff_alphas:
                y_flat, u_flat, c_flat = _nearest_e8_warped_2b(
                    (wn_s * alpha).reshape(-1, E8_DIM), l0, l1
                )
                yg = y_flat.reshape(g_tot, 8, E8_DIM)
                denom = np.sum(yg * yg, axis=(1, 2))
                s_opt = np.where(
                    denom > 1e-12,
                    np.maximum(
                        0.0,
                        np.sum(wg_s * yg, axis=(1, 2)) / np.maximum(denom, 1e-12),
                    ),
                    0.0,
                )
                s_mag_f16 = s_opt.astype(np.float16)
                s_signed = s_mag_f16 if sign > 0.0 else (-s_mag_f16)
                s_f16 = np.where(
                    s_mag_f16 == np.float16(0.0), np.float16(0.0), s_signed
                ).astype(np.float16)
                xh = yg * s_f16.astype(np.float64)[:, None, None]
                err = np.sum((wg - xh) ** 2, axis=(1, 2))
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_u[better] = u_flat.reshape(g_tot, 8, E8_DIM)[better]
                best_c[better] = c_flat.reshape(g_tot, 8)[better]
                best_s[better] = s_f16[better]
    else:
        if alpha_grid is None:
            alpha_grid = DEFAULT_E8_ALPHA_GRID_2B if bits == 2 else DEFAULT_E8_ALPHA_GRID_3B

        for alpha in alpha_grid:
            y_flat, u_flat, c_flat = nearest_e8_bounded(
                (wn * alpha).reshape(-1, E8_DIM), bits=bits, symmetric=symmetric
            )
            yg = y_flat.reshape(g_tot, 8, E8_DIM)
            denom = np.sum(yg * yg, axis=(1, 2))
            s_opt = np.where(
                denom > 1e-12,
                np.sum(wg * yg, axis=(1, 2)) / np.maximum(denom, 1e-12),
                0.0,
            )
            s_f16 = s_opt.astype(np.float16)
            xh = yg * s_f16.astype(np.float64)[:, None, None]
            err = np.sum((wg - xh) ** 2, axis=(1, 2))
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_u[better] = u_flat.reshape(g_tot, 8, E8_DIM)[better]
            best_c[better] = c_flat.reshape(g_tot, 8)[better]
            best_s[better] = s_f16[better]

    u_full = best_u.reshape(e_dim, n_dim, k_dim // E8_DIM, E8_DIM)
    c_full = best_c.reshape(e_dim, n_dim, k_dim // E8_DIM)
    packed = pack_e8_codes(u_full, c_full, bits=bits)
    scales = best_s.reshape(e_dim, n_dim, num_groups)
    return mx.array(packed, dtype=mx.uint32), mx.array(scales, dtype=mx.float16)


# ---------------------------------------------------------------------------
# 2. In-Register Block-64 FWHT (`fwht64_metal`) with Exact CPU Fallback
# ---------------------------------------------------------------------------

_FWHT_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float fwht_step(float v, ushort mask, uint lane) {
    float p = simd_shuffle_xor(v, mask);
    return ((lane & (uint)mask) == 0u) ? (v + p) : (p - v);
}
"""

_FWHT_KERNELS: dict[tuple[str, str], Any] = {}


def _get_fwht64_kernel(in_dtype: mx.Dtype, out_dtype: mx.Dtype) -> Any:
    key = (_dtype_tag(in_dtype), _dtype_tag(out_dtype))
    kern = _FWHT_KERNELS.get(key)
    if kern is not None:
        return kern
    in_t = _metal_type_name(in_dtype)
    out_t = _metal_type_name(out_dtype)
    src = f"""
uint n_blk = (uint)x_shape[0];
uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (blk >= n_blk) return;
uint lane = thread_index_in_simdgroup;
const device {in_t}* xp = x + (size_t)blk * 64u;
float a = float(xp[2u * lane]);
float b = float(xp[2u * lane + 1u]);

float a0 = a + b;
float b0 = a - b;
a = a0;
b = b0;

a = fwht_step(a, 1, lane);  b = fwht_step(b, 1, lane);
a = fwht_step(a, 2, lane);  b = fwht_step(b, 2, lane);
a = fwht_step(a, 4, lane);  b = fwht_step(b, 4, lane);
a = fwht_step(a, 8, lane);  b = fwht_step(b, 8, lane);
a = fwht_step(a, 16, lane); b = fwht_step(b, 16, lane);

device {out_t}* op = out + (size_t)blk * 64u;
op[2u * lane]      = {out_t}(a * 0.125f);
op[2u * lane + 1u] = {out_t}(b * 0.125f);
"""
    kern = mx.fast.metal_kernel(
        name=f"e8_fwht64_{key[0]}_{key[1]}",
        input_names=["x"],
        output_names=["out"],
        source=src,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )
    _FWHT_KERNELS[key] = kern
    return kern


def _fwht64_cpu(x: mx.array, out_dtype: mx.Dtype) -> mx.array:
    x_2d = x.reshape(-1, 64).astype(mx.float32)  # guard: allow-fp32
    y_2d = mx.matmul(x_2d, _get_h64_mx_f32())
    return y_2d.astype(out_dtype).reshape(x.shape)


def fwht64_metal(x: mx.array, *, out_dtype: mx.Dtype | None = None) -> mx.array:
    """Apply normalized orthogonal block-64 FWHT along the last dimension.

    Uses a zero-SRAM in-register 32-lane simdgroup Metal kernel on GPU and an exact
    Sylvester matrix fallback when executing on CPU.
    """
    if int(x.shape[-1]) % 64 != 0:
        raise ValueError(f"Last dim must be a multiple of 64, got shape={x.shape}")
    out_dt = x.dtype if out_dtype is None else out_dtype
    if int(x.size) == 0:
        return mx.zeros(x.shape, dtype=out_dt)
    if not _metal_active():
        return _fwht64_cpu(x, out_dt)
    x_2d = mx.contiguous(x).reshape(-1, 64)
    n_blk = int(x_2d.shape[0])
    n_tg = (n_blk + 3) // 4
    kern = _get_fwht64_kernel(x.dtype, out_dt)
    (out_2d,) = kern(
        inputs=[x_2d],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_blk, 64)],
        output_dtypes=[out_dt],
    )
    return out_2d.reshape(x.shape)


# ---------------------------------------------------------------------------
# 3. Fast MLX-GPU / Chunked E8 Layer Quantizer (`quantize_e8_layer_weights`)
# ---------------------------------------------------------------------------

_E8_ENC_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline void nearest_d8_bounded_3b(
    const thread float v[8],
    float shift,
    thread uint u_out[8],
    thread float& d2_out
) {
    float f[8];
    uint parity = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float x = v[i] - shift;
        float r = clamp(metal::rint(x), 0.0f, 7.0f);
        f[i] = r;
        parity ^= uint(int(r)) & 1u;
    }
    if (parity != 0u) {
        float best_cost = INFINITY;
        uint best_j = 0u;
        float best_step = 1.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float vp = v[i] - shift;
            float fp = f[i];
            float c_plus  = (fp + 1.0f <= 7.0f) ? (1.0f + 2.0f * (fp - vp)) : INFINITY;
            float c_minus = (fp - 1.0f >= 0.0f) ? (1.0f - 2.0f * (fp - vp)) : INFINITY;
            bool use_p = (c_plus <= c_minus);
            float c = use_p ? c_plus : c_minus;
            if (c < best_cost) {
                best_cost = c;
                best_j = i;
                best_step = use_p ? 1.0f : -1.0f;
            }
        }
        f[best_j] += best_step;
    }
    float d2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        u_out[i] = uint(int(f[i]));
        float diff = v[i] - (f[i] + shift);
        d2 = fma(diff, diff, d2);
    }
    d2_out = d2;
}

inline float g8_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}
"""

_E8_ENC_SOURCE = r"""
uint n_groups = params[0];
uint n_alphas = params[1];
float shift0 = as_type<float>(params[2]);
float shift1 = shift0 + 0.5f;

uint tid = thread_position_in_grid.x;
uint g = tid >> 3;
uint lane8 = tid & 7u;
if (g >= n_groups) return;

const device T* wp = w + (size_t)g * 64u + lane8 * 8u;
float wv[8];
float ss = 0.0f;
#pragma unroll
for (uint i = 0u; i < 8u; ++i) {
    float val = float(wp[i]);
    wv[i] = val;
    ss = fma(val, val, ss);
}
float g_ss = g8_sum(ss);
float g_rms = metal::sqrt(g_ss * (1.0f / 64.0f)) + 1e-12f;

float wn[8];
#pragma unroll
for (uint i = 0u; i < 8u; ++i) {
    wn[i] = wv[i] / g_rms;
}

float best_err = INFINITY;
uint best_code24 = 0u;
half best_s = half(0.0f);

for (uint ai = 0u; ai < n_alphas; ++ai) {
    float alpha = alphas[ai];
    float vv[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        vv[i] = wn[i] * alpha;
    }

    uint u0[8], u1[8];
    float d0, d1;
    nearest_d8_bounded_3b(vv, shift0, u0, d0);
    nearest_d8_bounded_3b(vv, shift1, u1, d1);

    uint coset = (d1 < d0) ? 1u : 0u;
    float sh = (coset != 0u) ? shift1 : shift0;
    uint u[8];
    float y[8];
    float num_l = 0.0f, den_l = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        u[i] = (coset != 0u) ? u1[i] : u0[i];
        y[i] = float(u[i]) + sh;
        num_l = fma(wv[i], y[i], num_l);
        den_l = fma(y[i], y[i], den_l);
    }
    float num = g8_sum(num_l);
    float den = g8_sum(den_l);
    float s_opt = (den > 1e-12f) ? (num / metal::max(den, 1e-12f)) : 0.0f;
    half s_h = half(s_opt);
    float s_f = float(s_h);

    float err_l = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float diff = wv[i] - y[i] * s_f;
        err_l = fma(diff, diff, err_l);
    }
    float err = g8_sum(err_l);
    if (err < best_err) {
        best_err = err;
        best_s = s_h;
        best_code24 =
            (u[0] & 7u)
            | ((u[1] & 7u) << 3)
            | ((u[2] & 7u) << 6)
            | ((u[3] & 7u) << 9)
            | ((u[4] & 7u) << 12)
            | ((u[5] & 7u) << 15)
            | ((u[6] & 7u) << 18)
            | (((u[7] >> 1) & 3u) << 21)
            | ((coset & 1u) << 23);
    }
}

uint lane_in_sg = thread_index_in_simdgroup;
uint quad_base = lane_in_sg & ~3u;
uint c0 = simd_shuffle(best_code24, ushort(quad_base + 0u));
uint c1 = simd_shuffle(best_code24, ushort(quad_base + 1u));
uint c2 = simd_shuffle(best_code24, ushort(quad_base + 2u));
uint c3 = simd_shuffle(best_code24, ushort(quad_base + 3u));

if ((lane8 & 3u) == 0u) {
    uint q = lane8 >> 2;
    size_t off = (size_t)g * 6u + q * 3u;
    codes[off + 0u] = c0 | ((c1 & 0xFFu) << 24);
    codes[off + 1u] = (c1 >> 8) | ((c2 & 0xFFFFu) << 16);
    codes[off + 2u] = (c2 >> 16) | (c3 << 8);
}
if (lane8 == 0u) {
    scales[g] = best_s;
    stats[(size_t)g * 2u + 0u] = g_ss;
    stats[(size_t)g * 2u + 1u] = best_err;
}
"""

_E8_ENC_KERNEL: Any = None


def _get_e8_enc_kernel() -> Any:
    global _E8_ENC_KERNEL
    if _E8_ENC_KERNEL is None:
        _E8_ENC_KERNEL = mx.fast.metal_kernel(
            name="e8_quantize_3b_g64",
            input_names=["w", "alphas", "params"],
            output_names=["codes", "scales", "stats"],
            source=_E8_ENC_SOURCE,
            header=_E8_ENC_HEADER,
            ensure_row_contiguous=True,
        )
    return _E8_ENC_KERNEL


@dataclass(frozen=True)
class E8QuantStats:
    """Quantization distortion and timing metrics for an E8 projection."""

    sig_sq: float
    err_sq: float
    sqnr_db: float
    fwht_sec: float
    quant_sec: float


def _quantize_e8_3b_gpu_single(
    w: mx.array,
    *,
    apply_fwht: bool,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
    return_stats: bool,
) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, E8QuantStats]:
    e_dim, n_dim, k_dim = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    t0 = time.perf_counter()
    if apply_fwht:
        w_in = fwht64_metal(w, out_dtype=mx.float32)  # guard: allow-fp32
    else:
        w_in = w
    t1 = time.perf_counter()

    num_groups_per_row = k_dim // E8_GROUP_SIZE
    total_groups = e_dim * n_dim * num_groups_per_row
    shift0 = float(_shift_base(3, symmetric))
    shift_bits = struct.unpack("I", struct.pack("f", shift0))[0]
    alphas_mx = _get_alphas_mx(tuple(float(a) for a in alpha_grid))
    params_mx = mx.array([total_groups, len(alpha_grid), shift_bits], dtype=mx.uint32)

    grid_x = ((total_groups * 8 + 255) // 256) * 256
    kern = _get_e8_enc_kernel()
    codes, scales, stats = kern(  # guard: allow-fp32
        inputs=[w_in.reshape(total_groups, E8_GROUP_SIZE), alphas_mx, params_mx],
        template=[("T", w_in.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (e_dim, n_dim, (k_dim * 3) // 32),
            (e_dim, n_dim, num_groups_per_row),
            (total_groups, 2),
        ],
        output_dtypes=[mx.uint32, mx.float16, mx.float32],  # guard: allow-fp32
    )
    if not return_stats:
        return codes, scales

    sig_sum = mx.sum(stats[:, 0])
    err_sum = mx.sum(stats[:, 1])
    mx.eval(codes, scales, sig_sum, err_sum)  # guard: allow-eval
    t2 = time.perf_counter()
    sig_val = float(sig_sum.item())
    err_val = float(err_sum.item())
    sqnr = 10.0 * math.log10(sig_val / max(err_val, 1e-30))
    return (
        codes,
        scales,
        E8QuantStats(
            sig_sq=sig_val,
            err_sq=err_val,
            sqnr_db=sqnr,
            fwht_sec=t1 - t0,
            quant_sec=t2 - t1,
        ),
    )


def quantize_e8_layer_weights(
    w: mx.array | np.ndarray,
    *,
    bits: int = 3,
    apply_fwht: bool = True,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    chunk_experts: int = 32,
    return_stats: bool = False,
    compand_mode: str = "auto",
    h_diag: Any | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, E8QuantStats]:
    """Quantize ``(E, N, K)`` MoE weights via optional ``fwht64_metal`` + Conway-Sloane E8.

    For symmetric 2-bit weights (``bits == 2, symmetric=True``), ``compand_mode='auto'``
    defaults to ``'wc1_c'`` (``fs-pstv`` / ``fs-4egx`` / ``fs-kg14``; pass ``compand_mode='none'``
    for legacy uncompanded codes). When ``h_diag`` is supplied (``fs-qiq5`` / ``fs-kg14``),
    delegates to diagonal-``H_ii`` weighted CVP in ``fast_shared.weighted_cvp`` (including stacked
    ``E8-2b wCVP + WC1_C`` for ``bits == 2, symmetric=True``; ``E8-3b`` companding remains blocked).
    """
    w_mx = w if isinstance(w, mx.array) else mx.array(w)
    if w_mx.ndim != 3:
        raise ValueError(f"Expected 3D weight tensor (E, N, K), got shape {w_mx.shape}")
    e_dim, _, k_dim = int(w_mx.shape[0]), int(w_mx.shape[1]), int(w_mx.shape[2])
    if k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {E8_GROUP_SIZE}")
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    if compand_mode == "auto":
        eff_compand = "wc1_c" if (bits == 2 and symmetric) else "none"
    else:
        eff_compand = compand_mode
    _validate_e8_compand_mode(eff_compand, bits=bits, symmetric=symmetric)

    if h_diag is not None:
        t0 = time.perf_counter()
        if apply_fwht:
            w_in = fwht64_metal(w_mx, out_dtype=mx.float32)  # guard: allow-fp32
            mx.eval(w_in)  # guard: allow-eval
        else:
            w_in = w_mx
        t1 = time.perf_counter()
        if eff_compand == "wc1_c":
            from .weighted_cvp import quantize_e8_2b_wc1_c_weighted

            codes, scales = quantize_e8_2b_wc1_c_weighted(
                w_in,
                h_diag,
                alpha_grid=alpha_grid,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                return_mlx=True,
            )
        else:
            from .weighted_cvp import quantize_e8_weighted_cvp

            codes, scales = quantize_e8_weighted_cvp(
                w_in,
                h_diag,
                bits=bits,
                symmetric=symmetric,
                alpha_grid=alpha_grid,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                return_mlx=True,
            )
        mx.eval(codes, scales)  # guard: allow-eval
        t2 = time.perf_counter()
        if not return_stats:
            return codes, scales
        w_f32 = w_in.astype(mx.float32)  # guard: allow-fp32
        mx.eval(w_f32)  # guard: allow-eval
        w_np = np.asarray(w_f32, dtype=np.float32)
        deq = dequantize_e8_np(
            np.asarray(codes),
            np.asarray(scales),
            bits=bits,
            symmetric=symmetric,
            compand_mode=eff_compand,
        )
        sig_val = float(np.sum(w_np.astype(np.float64) ** 2))
        err_val = float(np.sum((w_np.astype(np.float64) - deq.astype(np.float64)) ** 2))
        sqnr = 10.0 * math.log10(sig_val / max(err_val, 1e-30))
        return (
            codes,
            scales,
            E8QuantStats(
                sig_sq=sig_val,
                err_sq=err_val,
                sqnr_db=sqnr,
                fwht_sec=t1 - t0,
                quant_sec=t2 - t1,
            ),
        )

    if alpha_grid is not None:
        eff_grid: tuple[float, ...] | None = tuple(float(a) for a in alpha_grid)
    elif bits == 3:
        eff_grid = DEFAULT_E8_ALPHA_GRID_3B
    elif eff_compand == "wc1_c":
        eff_grid = None  # let quantize_e8_block apply E8_2B_WC1_C_SPAN_RATIO
    else:
        eff_grid = DEFAULT_E8_ALPHA_GRID_2B

    if bits == 3 and _metal_active():
        assert eff_grid is not None
        if chunk_experts <= 0 or chunk_experts >= e_dim:
            return _quantize_e8_3b_gpu_single(
                w_mx,
                apply_fwht=apply_fwht,
                symmetric=symmetric,
                alpha_grid=eff_grid,
                return_stats=return_stats,
            )
        c_parts: list[mx.array] = []
        s_parts: list[mx.array] = []
        tot_sig = 0.0
        tot_err = 0.0
        tot_fwht = 0.0
        tot_quant = 0.0
        for e0 in range(0, e_dim, chunk_experts):
            e1 = min(e_dim, e0 + chunk_experts)
            res = _quantize_e8_3b_gpu_single(
                w_mx[e0:e1],
                apply_fwht=apply_fwht,
                symmetric=symmetric,
                alpha_grid=eff_grid,
                return_stats=return_stats,
            )
            if return_stats:
                c_p, s_p, st = res  # type: ignore[misc]
                tot_sig += st.sig_sq
                tot_err += st.err_sq
                tot_fwht += st.fwht_sec
                tot_quant += st.quant_sec
            else:
                c_p, s_p = res  # type: ignore[misc]
                mx.eval(c_p, s_p)  # guard: allow-eval
            c_parts.append(c_p)
            s_parts.append(s_p)
        codes = mx.concatenate(c_parts, axis=0)
        scales = mx.concatenate(s_parts, axis=0)
        mx.eval(codes, scales)  # guard: allow-eval
        if not return_stats:
            return codes, scales
        sqnr = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30))
        return (
            codes,
            scales,
            E8QuantStats(
                sig_sq=tot_sig,
                err_sq=tot_err,
                sqnr_db=sqnr,
                fwht_sec=tot_fwht,
                quant_sec=tot_quant,
            ),
        )

    t0 = time.perf_counter()
    if apply_fwht:
        w_rot = fwht64_metal(w_mx, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(w_rot)  # guard: allow-eval
        w_np = np.asarray(w_rot, dtype=np.float32)
    else:
        w_f32 = w_mx.astype(mx.float32)  # guard: allow-fp32
        mx.eval(w_f32)  # guard: allow-eval
        w_np = np.asarray(w_f32, dtype=np.float32)
    t1 = time.perf_counter()
    codes, scales = quantize_e8_block(
        w_np,
        bits=bits,
        symmetric=symmetric,
        alpha_grid=eff_grid,
        compand_mode=eff_compand,
    )
    mx.eval(codes, scales)  # guard: allow-eval
    t2 = time.perf_counter()
    if not return_stats:
        return codes, scales
    deq = dequantize_e8_np(
        np.asarray(codes),
        np.asarray(scales),
        bits=bits,
        symmetric=symmetric,
        compand_mode=eff_compand,
    )
    sig_val = float(np.sum(w_np.astype(np.float64) ** 2))
    err_val = float(np.sum((w_np.astype(np.float64) - deq.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig_val / max(err_val, 1e-30))
    return (
        codes,
        scales,
        E8QuantStats(
            sig_sq=sig_val,
            err_sq=err_val,
            sqnr_db=sqnr,
            fwht_sec=t1 - t0,
            quant_sec=t2 - t1,
        ),
    )


# ---------------------------------------------------------------------------
# 4. Zero-SRAM Pure-Register Decode Kernel (`gather_qmm_e8`)
# ---------------------------------------------------------------------------

_E8_DECODE_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float4 load_x4_e8(const device half* p) {
    return float4(*(const device half4*)p);
}

inline float4 load_x4_e8(const constant half* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_e8(const device bfloat16_t* p) {
    return float4(*(const device bfloat4*)p);
}

inline float4 load_x4_e8(const constant bfloat16_t* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_e8(const device float* p) {
    return *(const device float4*)p;
}

inline float4 load_x4_e8(const constant float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline uint2 load_u2_e8(const device uint* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 load_u2_e8(const constant uint* p) {
    return uint2(p[0], p[1]);
}

inline uint4 load_u4_e8(const device uint* p) {
    return *reinterpret_cast<const device uint4*>(p);
}

inline uint4 load_u4_e8(const constant uint* p) {
    return uint4(p[0], p[1], p[2], p[3]);
}

inline float dot_e8_16b_noshift_e8(
    uint code,
    float4 px0, float4 px1, float x7,
    float xsum,
    float shift0, float shift1
) {
    // px0 = (x0, x1 * 2^-2, x2 * 2^-4, x3 * 2^-6)
    // px1 = (x4 * 2^-8, x5 * 2^-10, x6 * 2^-12, x7 * 2.0)
    // All scaling factors are exact FP32 powers of two (0.0 ULP mantissa scaling).
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float a = fma(float(code & 0x0003u), px0.x, float(code & 0x000Cu) * px0.y);
    float b = fma(float(code & 0x0030u), px0.z, float(code & 0x00C0u) * px0.w);
    float c = fma(float(code & 0x0300u), px1.x, float(code & 0x0C00u) * px1.y);
    float d7 = ((code & 0x4000u) ? px1.w : 0.0f) + (p7 ? x7 : 0.0f);
    float d = fma(float(code & 0x3000u), px1.z, d7);
    return fma(sh, xsum, (a + b) + (c + d));
}

inline float dot_e8_16b_wc1_c_e8(
    uint code,
    float4 xv0, float4 xv1, float xsum,
    float shift0, float shift1, float c_b1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float b0 = ((code & 0x0001u) ? xv0.x : 0.0f) + ((code & 0x0004u) ? xv0.y : 0.0f)
             + ((code & 0x0010u) ? xv0.z : 0.0f) + ((code & 0x0040u) ? xv0.w : 0.0f)
             + ((code & 0x0100u) ? xv1.x : 0.0f) + ((code & 0x0400u) ? xv1.y : 0.0f)
             + ((code & 0x1000u) ? xv1.z : 0.0f) + (p7 ? xv1.w : 0.0f);
    float b1 = ((code & 0x0002u) ? xv0.x : 0.0f) + ((code & 0x0008u) ? xv0.y : 0.0f)
             + ((code & 0x0020u) ? xv0.z : 0.0f) + ((code & 0x0080u) ? xv0.w : 0.0f)
             + ((code & 0x0200u) ? xv1.x : 0.0f) + ((code & 0x0800u) ? xv1.y : 0.0f)
             + ((code & 0x2000u) ? xv1.z : 0.0f) + ((code & 0x4000u) ? xv1.w : 0.0f);
    return fma(c_b1, b1, fma(sh, xsum, b0));
}

inline float dot_e8_24b_noshift(
    uint code,
    float4 px0, float4 px1, float x7,
    float xsum,
    float shift0, float shift1
) {
    // px0 = (x0 * 2^0,   x1 * 2^-3,  x2 * 2^-6,  x3 * 2^-9)
    // px1 = (x4 * 2^-12, x5 * 2^-15, x6 * 2^-18, x7 * 2^-20)
    // All scaling factors are exact FP32 powers of two (0.0 ULP mantissa scaling),
    // and every masked 24-bit integer field is < 2^23 (exact in FP32).
    uint p7 = popcount(code & 0x049249u) & 1u;
    float sh = (code & 0x800000u) ? shift1 : shift0;
    float a = fma(float(code & 0x000007u), px0.x, float(code & 0x000038u) * px0.y);
    float b = fma(float(code & 0x0001C0u), px0.z, float(code & 0x000E00u) * px0.w);
    float c = fma(float(code & 0x007000u), px1.x, float(code & 0x038000u) * px1.y);
    float d7 = fma(float(code & 0x600000u), px1.w, p7 ? x7 : 0.0f);
    float d = fma(float(code & 0x1C0000u), px1.z, d7);
    return fma(sh, xsum, (a + b) + (c + d));
}
"""

_E8_DECODE_KERNELS: dict[tuple[int, int, bool, str], Any] = {}


def _get_e8_decode_kernel(
    bits: int, k_lanes: int, symmetric: bool, compand_mode: str = "none"
) -> Any:
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    key = (bits, k_lanes, symmetric, compand_mode)
    kern = _E8_DECODE_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(bits, symmetric)
    shift1 = shift0 + 0.5

    if k_lanes == 32:
        reduce_block = """
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
"""
    elif k_lanes == 1:
        reduce_block = ""
    else:
        steps: list[str] = []
        step = k_lanes >> 1
        while step >= 1:
            steps.append(
                f"    acc0 += simd_shuffle_xor(acc0, {step});\n"
                f"    acc1 += simd_shuffle_xor(acc1, {step});\n"
                f"    acc2 += simd_shuffle_xor(acc2, {step});\n"
                f"    acc3 += simd_shuffle_xor(acc3, {step});"
            )
            step >>= 1
        reduce_block = "\n".join(steps)

    if bits == 2 and compand_mode == "wc1_c":
        k_loop = f"""
    constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;
    uint k_words = K >> 4;
    auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
    auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);

    for (uint g = lane_k; g < num_groups; g += {k_lanes}u) {{
        float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
        uint r1_idx = min(row0 + 1u, N - 1u);
        uint r2_idx = min(row0 + 2u, N - 1u);
        uint r3_idx = min(row0 + 3u, N - 1u);
        uint4 cw0 = load_u4_e8(w_exp + (size_t)row0   * k_words + (g << 2));
        uint4 cw1 = load_u4_e8(w_exp + (size_t)r1_idx * k_words + (g << 2));
        uint4 cw2 = load_u4_e8(w_exp + (size_t)r2_idx * k_words + (g << 2));
        uint4 cw3 = load_u4_e8(w_exp + (size_t)r3_idx * k_words + (g << 2));
        auto x_grp = x_ptr + (size_t)g * 64u;

        #pragma clang loop unroll(disable)
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint p0 = (widx == 0u) ? cw0.x : ((widx == 1u) ? cw0.y : ((widx == 2u) ? cw0.z : cw0.w));
            uint p1 = (widx == 0u) ? cw1.x : ((widx == 1u) ? cw1.y : ((widx == 2u) ? cw1.z : cw1.w));
            uint p2 = (widx == 0u) ? cw2.x : ((widx == 1u) ? cw2.y : ((widx == 2u) ? cw2.z : cw2.w));
            uint p3 = (widx == 0u) ? cw3.x : ((widx == 1u) ? cw3.y : ((widx == 2u) ? cw3.z : cw3.w));
            {{
                auto xv = x_grp + (widx << 4);
                float4 xv0 = load_x4_e8(xv);
                float4 xv1 = load_x4_e8(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g_acc0 += dot_e8_16b_wc1_c_e8(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc1 += dot_e8_16b_wc1_c_e8(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc2 += dot_e8_16b_wc1_c_e8(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc3 += dot_e8_16b_wc1_c_e8(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
            {{
                auto xv = x_grp + (widx << 4) + 8u;
                float4 xv0 = load_x4_e8(xv);
                float4 xv1 = load_x4_e8(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g_acc0 += dot_e8_16b_wc1_c_e8(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc1 += dot_e8_16b_wc1_c_e8(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc2 += dot_e8_16b_wc1_c_e8(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g_acc3 += dot_e8_16b_wc1_c_e8(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
        }}
        acc0 = fma(g_acc0, float(sc_exp[(size_t)row0   * num_groups + g]), acc0);
        acc1 = fma(g_acc1, float(sc_exp[(size_t)r1_idx * num_groups + g]), acc1);
        acc2 = fma(g_acc2, float(sc_exp[(size_t)r2_idx * num_groups + g]), acc2);
        acc3 = fma(g_acc3, float(sc_exp[(size_t)r3_idx * num_groups + g]), acc3);
    }}
"""
    elif bits == 2:
        k_loop = f"""
    const float4 S0 = float4(1.0f, 0.25f, 0.0625f, 0.015625f);
    const float4 S1 = float4(0.00390625f, 0.0009765625f, 0.000244140625f, 2.0f);
    uint k_words = K >> 4;
    auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
    auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);

    for (uint g = lane_k; g < num_groups; g += {k_lanes}u) {{
        float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
        uint r1_idx = min(row0 + 1u, N - 1u);
        uint r2_idx = min(row0 + 2u, N - 1u);
        uint r3_idx = min(row0 + 3u, N - 1u);
        uint4 cw0 = load_u4_e8(w_exp + (size_t)row0   * k_words + (g << 2));
        uint4 cw1 = load_u4_e8(w_exp + (size_t)r1_idx * k_words + (g << 2));
        uint4 cw2 = load_u4_e8(w_exp + (size_t)r2_idx * k_words + (g << 2));
        uint4 cw3 = load_u4_e8(w_exp + (size_t)r3_idx * k_words + (g << 2));
        auto x_grp = x_ptr + (size_t)g * 64u;

        #pragma clang loop unroll(disable)
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint p0 = (widx == 0u) ? cw0.x : ((widx == 1u) ? cw0.y : ((widx == 2u) ? cw0.z : cw0.w));
            uint p1 = (widx == 0u) ? cw1.x : ((widx == 1u) ? cw1.y : ((widx == 2u) ? cw1.z : cw1.w));
            uint p2 = (widx == 0u) ? cw2.x : ((widx == 1u) ? cw2.y : ((widx == 2u) ? cw2.z : cw2.w));
            uint p3 = (widx == 0u) ? cw3.x : ((widx == 1u) ? cw3.y : ((widx == 2u) ? cw3.z : cw3.w));
            {{
                auto xv = x_grp + (widx << 4);
                float4 xv0 = load_x4_e8(xv);
                float4 xv1 = load_x4_e8(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                g_acc0 += dot_e8_16b_noshift_e8(p0 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc1 += dot_e8_16b_noshift_e8(p1 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc2 += dot_e8_16b_noshift_e8(p2 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc3 += dot_e8_16b_noshift_e8(p3 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }}
            {{
                auto xv = x_grp + (widx << 4) + 8u;
                float4 xv0 = load_x4_e8(xv);
                float4 xv1 = load_x4_e8(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                g_acc0 += dot_e8_16b_noshift_e8(p0 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc1 += dot_e8_16b_noshift_e8(p1 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc2 += dot_e8_16b_noshift_e8(p2 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                g_acc3 += dot_e8_16b_noshift_e8(p3 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }}
        }}
        acc0 = fma(g_acc0, float(sc_exp[(size_t)row0   * num_groups + g]), acc0);
        acc1 = fma(g_acc1, float(sc_exp[(size_t)r1_idx * num_groups + g]), acc1);
        acc2 = fma(g_acc2, float(sc_exp[(size_t)r2_idx * num_groups + g]), acc2);
        acc3 = fma(g_acc3, float(sc_exp[(size_t)r3_idx * num_groups + g]), acc3);
    }}
"""
    else:
        k_loop = f"""
    uint k_words = (K >> 5) * 3u;
    auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
    auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);

    for (uint g = lane_k; g < num_groups; g += {k_lanes}u) {{
        float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
        uint r1_idx = min(row0 + 1u, N - 1u);
        uint r2_idx = min(row0 + 2u, N - 1u);
        uint r3_idx = min(row0 + 3u, N - 1u);
        auto x_grp = x_ptr + (size_t)g * 64u;
        uint g_off = g * 6u;
        uint h1a0, h1a1, h1a2, h1a3;
        {{
            auto p0 = w_exp + (size_t)row0   * k_words + g_off;
            auto p1 = w_exp + (size_t)r1_idx * k_words + g_off;
            auto p2 = w_exp + (size_t)r2_idx * k_words + g_off;
            auto p3 = w_exp + (size_t)r3_idx * k_words + g_off;

            uint2 q00 = load_u2_e8(p0), q01 = load_u2_e8(p0 + 2u);
            uint2 q10 = load_u2_e8(p1), q11 = load_u2_e8(p1 + 2u);
            uint2 q20 = load_u2_e8(p2), q21 = load_u2_e8(p2 + 2u);
            uint2 q30 = load_u2_e8(p3), q31 = load_u2_e8(p3 + 2u);
            h1a0 = q01.y; h1a1 = q11.y; h1a2 = q21.y; h1a3 = q31.y;

            #pragma clang loop unroll(disable)
            for (uint v = 0u; v < 4u; ++v) {{
                auto xv = x_grp + (v << 3);
                float4 px0 = load_x4_e8(xv);
                float4 px1 = load_x4_e8(xv + 4u);
                float xsum = ((px0.x + px0.y) + (px0.z + px0.w)) + ((px1.x + px1.y) + (px1.z + px1.w));
                float x7 = px1.w;
                px0 *= float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
                px1 *= float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-20f);
                uint c0 = (v == 0u) ? (q00.x & 0xFFFFFFu) : ((v == 1u) ? ((q00.x >> 24) | ((q00.y & 0xFFFFu) << 8)) : ((v == 2u) ? ((q00.y >> 16) | ((q01.x & 0xFFu) << 16)) : (q01.x >> 8)));
                uint c1 = (v == 0u) ? (q10.x & 0xFFFFFFu) : ((v == 1u) ? ((q10.x >> 24) | ((q10.y & 0xFFFFu) << 8)) : ((v == 2u) ? ((q10.y >> 16) | ((q11.x & 0xFFu) << 16)) : (q11.x >> 8)));
                uint c2 = (v == 0u) ? (q20.x & 0xFFFFFFu) : ((v == 1u) ? ((q20.x >> 24) | ((q20.y & 0xFFFFu) << 8)) : ((v == 2u) ? ((q20.y >> 16) | ((q21.x & 0xFFu) << 16)) : (q21.x >> 8)));
                uint c3 = (v == 0u) ? (q30.x & 0xFFFFFFu) : ((v == 1u) ? ((q30.x >> 24) | ((q30.y & 0xFFFFu) << 8)) : ((v == 2u) ? ((q30.y >> 16) | ((q31.x & 0xFFu) << 16)) : (q31.x >> 8)));
                g_acc0 += dot_e8_24b_noshift(c0, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc1 += dot_e8_24b_noshift(c1, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc2 += dot_e8_24b_noshift(c2, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc3 += dot_e8_24b_noshift(c3, px0, px1, x7, xsum, SHIFT0, SHIFT1);
            }}
        }}
        {{
            uint2 q02 = load_u2_e8(w_exp + (size_t)row0   * k_words + g_off + 4u);
            uint2 q12 = load_u2_e8(w_exp + (size_t)r1_idx * k_words + g_off + 4u);
            uint2 q22 = load_u2_e8(w_exp + (size_t)r2_idx * k_words + g_off + 4u);
            uint2 q32 = load_u2_e8(w_exp + (size_t)r3_idx * k_words + g_off + 4u);
            auto x_half = x_grp + 32u;
            #pragma clang loop unroll(disable)
            for (uint v = 0u; v < 4u; ++v) {{
                auto xv = x_half + (v << 3);
                float4 px0 = load_x4_e8(xv);
                float4 px1 = load_x4_e8(xv + 4u);
                float xsum = ((px0.x + px0.y) + (px0.z + px0.w)) + ((px1.x + px1.y) + (px1.z + px1.w));
                float x7 = px1.w;
                px0 *= float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
                px1 *= float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-20f);
                uint c0 = (v == 0u) ? (h1a0 & 0xFFFFFFu) : ((v == 1u) ? ((h1a0 >> 24) | ((q02.x & 0xFFFFu) << 8)) : ((v == 2u) ? ((q02.x >> 16) | ((q02.y & 0xFFu) << 16)) : (q02.y >> 8)));
                uint c1 = (v == 0u) ? (h1a1 & 0xFFFFFFu) : ((v == 1u) ? ((h1a1 >> 24) | ((q12.x & 0xFFFFu) << 8)) : ((v == 2u) ? ((q12.x >> 16) | ((q12.y & 0xFFu) << 16)) : (q12.y >> 8)));
                uint c2 = (v == 0u) ? (h1a2 & 0xFFFFFFu) : ((v == 1u) ? ((h1a2 >> 24) | ((q22.x & 0xFFFFu) << 8)) : ((v == 2u) ? ((q22.x >> 16) | ((q22.y & 0xFFu) << 16)) : (q22.y >> 8)));
                uint c3 = (v == 0u) ? (h1a3 & 0xFFFFFFu) : ((v == 1u) ? ((h1a3 >> 24) | ((q32.x & 0xFFFFu) << 8)) : ((v == 2u) ? ((q32.x >> 16) | ((q32.y & 0xFFu) << 16)) : (q32.y >> 8)));
                g_acc0 += dot_e8_24b_noshift(c0, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc1 += dot_e8_24b_noshift(c1, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc2 += dot_e8_24b_noshift(c2, px0, px1, x7, xsum, SHIFT0, SHIFT1);
                g_acc3 += dot_e8_24b_noshift(c3, px0, px1, x7, xsum, SHIFT0, SHIFT1);
            }}
        }}
        acc0 = fma(g_acc0, float(sc_exp[(size_t)row0   * num_groups + g]), acc0);
        acc1 = fma(g_acc1, float(sc_exp[(size_t)r1_idx * num_groups + g]), acc1);
        acc2 = fma(g_acc2, float(sc_exp[(size_t)r2_idx * num_groups + g]), acc2);
        acc3 = fma(g_acc3, float(sc_exp[(size_t)r3_idx * num_groups + g]), acc3);
    }}
"""

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = 4u;
    constexpr float SHIFT0 = {shift0:.8f}f;
    constexpr float SHIFT1 = {shift1:.8f}f;

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];

    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint row_block = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    if (row0 >= N) return;

    uint tok = lhs_indices[task_idx];
    uint exp = rhs_indices[task_idx];
    uint num_groups = K >> 6;

    auto x_ptr = x + (size_t)tok * K;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{k_loop}
{reduce_block}

    if (lane_k == 0u) {{
        device T* y_ptr = out + (size_t)task_idx * N;
        y_ptr[row0] = static_cast<T>(acc0);
        if (row0 + 1u < N) y_ptr[row0 + 1u] = static_cast<T>(acc1);
        if (row0 + 2u < N) y_ptr[row0 + 2u] = static_cast<T>(acc2);
        if (row0 + 3u < N) y_ptr[row0 + 3u] = static_cast<T>(acc3);
    }}
"""
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kern = mx.fast.metal_kernel(
        name=f"e8_gather_qmm_b{bits}_kl{k_lanes}_{sym_tag}{cmp_suffix}",
        input_names=["x", "codes", "scales", "lhs_indices", "rhs_indices", "params"],
        output_names=["out"],
        source=src,
        header=_E8_DECODE_HEADER,
        ensure_row_contiguous=True,
    )
    _E8_DECODE_KERNELS[key] = kern
    return kern


def _gather_qmm_e8_cpu(
    x_2d: mx.array,
    codes: mx.array,
    scales: mx.array,
    lhs_flat: mx.array | None,
    rhs_flat: mx.array,
    *,
    bits: int,
    symmetric: bool,
    compand_mode: str = "none",
) -> mx.array:
    x_f32 = x_2d.astype(mx.float32)  # guard: allow-fp32
    mx.eval(x_f32, codes, scales, rhs_flat)  # guard: allow-eval
    x_np = np.asarray(x_f32, dtype=np.float32)
    rhs_np = np.asarray(rhs_flat, dtype=np.int64)
    if lhs_flat is not None:
        mx.eval(lhs_flat)  # guard: allow-eval
        lhs_np = np.asarray(lhs_flat, dtype=np.int64)
    else:
        lhs_np = np.arange(rhs_np.shape[0], dtype=np.int64)
    w_deq = dequantize_e8_np(
        np.asarray(codes),
        np.asarray(scales),
        bits=bits,
        symmetric=symmetric,
        compand_mode=compand_mode,
    )
    out = np.einsum("mk,mnk->mn", x_np[lhs_np], w_deq[rhs_np], optimize=True)
    return mx.array(out, dtype=mx.float32).astype(x_2d.dtype)  # guard: allow-fp32


def _infer_e8_k_dim(codes: mx.array, bits: int) -> tuple[int, int, int]:
    if codes.ndim != 3:
        raise ValueError(f"Expected 3D packed codes (E, N, K_words), got {codes.shape}")
    e_dim, n_dim, k_words = int(codes.shape[0]), int(codes.shape[1]), int(codes.shape[2])
    if bits == 2:
        k_dim = k_words * 16
    elif bits == 3:
        if k_words % 3 != 0:
            raise ValueError(f"For bits=3, k_words={k_words} must be divisible by 3")
        k_dim = (k_words // 3) * 32
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    if k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {E8_GROUP_SIZE}")
    return e_dim, n_dim, k_dim


def gather_qmm_e8(
    x: mx.array,
    codes: mx.array,
    scales: mx.array,
    rhs_indices: mx.array,
    *,
    bits: int = 3,
    symmetric: bool = True,
    compand_mode: str = "none",
    lhs_indices: mx.array | None = None,
) -> mx.array:
    """Zero-SRAM pure-register Conway-Sloane algebraic ``E_8`` gathered quantized matmul.

    Optimal for low-batch decode (``M_tok <= 4``). Falls back cleanly on CPU devices.
    """
    _, n_dim, k_dim = _infer_e8_k_dim(codes, bits)
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    x_2d = x if x.ndim == 2 else x.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_indices.ndim == 2:
            b_dim, top_k = int(rhs_indices.shape[0]), int(rhs_indices.shape[1])
            if int(x_2d.shape[0]) != b_dim:
                raise ValueError(
                    f"x rows ({x_2d.shape[0]}) != rhs_indices batch ({b_dim})"
                )
            lhs_flat: mx.array | None = _get_lhs_repeat(b_dim, top_k)
        elif rhs_indices.ndim == 1:
            if int(x_2d.shape[0]) == 1:
                lhs_flat = _get_lhs_repeat(1, m_tasks)
            elif int(x_2d.shape[0]) == m_tasks:
                lhs_flat = _get_lhs_repeat(m_tasks, 1)
            else:
                raise ValueError(
                    f"Ambiguous lhs_indices for x.shape={x.shape} and rhs_indices.shape={rhs_indices.shape}"
                )
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_indices.ndim}")
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        out_flat = _gather_qmm_e8_cpu(
            x_2d,
            codes,
            scales,
            lhs_flat,
            rhs_flat,
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    k_lanes = _select_k_lanes(k_dim)
    subs_per_simd = 32 // k_lanes
    rows_per_tg = 4 * subs_per_simd * 4
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    params = _get_u32_params(n_dim, k_dim, m_tasks)
    kern = _get_e8_decode_kernel(bits, k_lanes, symmetric, compand_mode)
    (out_flat,) = kern(
        inputs=[x_2d, codes, scales, lhs_flat, rhs_flat, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * 128, m_tasks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 4B. Cache-Line-Aligned Inline-Scale E8-2b Decode Kernel (`gather_qmm_e8_cl1152`)
# ---------------------------------------------------------------------------

_E8_CL1152_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float4 load_x4_cl1152(const device half* p) {
    return float4(*(const device half4*)p);
}

inline float4 load_x4_cl1152(const constant half* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_cl1152(const device bfloat16_t* p) {
    return float4(*(const device bfloat4*)p);
}

inline float4 load_x4_cl1152(const constant bfloat16_t* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_cl1152(const device float* p) {
    return *(const device float4*)p;
}

inline float4 load_x4_cl1152(const constant float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline uint2 load_u2_cl1152(const device uint* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 load_u2_cl1152(const constant uint* p) {
    return uint2(p[0], p[1]);
}

inline uint4 load_u4_cl1152(const device uint* p) {
    return *reinterpret_cast<const device uint4*>(p);
}

inline uint4 load_u4_cl1152(const constant uint* p) {
    return uint4(p[0], p[1], p[2], p[3]);
}

inline float dot_e8_16b_noshift(
    uint code,
    float4 px0, float4 px1, float x7,
    float xsum,
    float shift0, float shift1
) {
    // px0 = (x0, x1 * 2^-2, x2 * 2^-4, x3 * 2^-6)
    // px1 = (x4 * 2^-8, x5 * 2^-10, x6 * 2^-12, x7 * 2.0)
    // All factors are exact powers of two in FP32 (0.0 ULP mantissa scaling).
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float a = fma(float(code & 0x0003u), px0.x, float(code & 0x000Cu) * px0.y);
    float b = fma(float(code & 0x0030u), px0.z, float(code & 0x00C0u) * px0.w);
    float c = fma(float(code & 0x0300u), px1.x, float(code & 0x0C00u) * px1.y);
    float d7 = ((code & 0x4000u) ? px1.w : 0.0f) + (p7 ? x7 : 0.0f);
    float d = fma(float(code & 0x3000u), px1.z, d7);
    return fma(sh, xsum, (a + b) + (c + d));
}

inline void accum_e8_16b_bitplane_cl1152(
    uint code,
    float4 xv0, float4 xv1, float xs,
    thread float& gb0, thread float& gb1, thread float& gc1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float b0 = ((code & 0x0001u) ? xv0.x : 0.0f) + ((code & 0x0004u) ? xv0.y : 0.0f)
             + ((code & 0x0010u) ? xv0.z : 0.0f) + ((code & 0x0040u) ? xv0.w : 0.0f)
             + ((code & 0x0100u) ? xv1.x : 0.0f) + ((code & 0x0400u) ? xv1.y : 0.0f)
             + ((code & 0x1000u) ? xv1.z : 0.0f) + (p7 ? xv1.w : 0.0f);
    float b1 = ((code & 0x0002u) ? xv0.x : 0.0f) + ((code & 0x0008u) ? xv0.y : 0.0f)
             + ((code & 0x0020u) ? xv0.z : 0.0f) + ((code & 0x0080u) ? xv0.w : 0.0f)
             + ((code & 0x0200u) ? xv1.x : 0.0f) + ((code & 0x0800u) ? xv1.y : 0.0f)
             + ((code & 0x2000u) ? xv1.z : 0.0f) + ((code & 0x4000u) ? xv1.w : 0.0f);
    gb0 += b0;
    gb1 += b1;
    if (code & 0x8000u) gc1 += xs;
}

inline float dot_e8_16b_wc1_c_cl1152(
    uint code,
    float4 xv0, float4 xv1, float xsum,
    float shift0, float shift1, float c_b1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float b0 = ((code & 0x0001u) ? xv0.x : 0.0f) + ((code & 0x0004u) ? xv0.y : 0.0f)
             + ((code & 0x0010u) ? xv0.z : 0.0f) + ((code & 0x0040u) ? xv0.w : 0.0f)
             + ((code & 0x0100u) ? xv1.x : 0.0f) + ((code & 0x0400u) ? xv1.y : 0.0f)
             + ((code & 0x1000u) ? xv1.z : 0.0f) + (p7 ? xv1.w : 0.0f);
    float b1 = ((code & 0x0002u) ? xv0.x : 0.0f) + ((code & 0x0008u) ? xv0.y : 0.0f)
             + ((code & 0x0020u) ? xv0.z : 0.0f) + ((code & 0x0080u) ? xv0.w : 0.0f)
             + ((code & 0x0200u) ? xv1.x : 0.0f) + ((code & 0x0800u) ? xv1.y : 0.0f)
             + ((code & 0x2000u) ? xv1.z : 0.0f) + ((code & 0x4000u) ? xv1.w : 0.0f);
    return fma(c_b1, b1, fma(sh, xsum, b0));
}
"""

_E8_CL1152_KERNELS: dict[tuple[int, bool, str], Any] = {}


def _get_e8_2b_cl1152_kernel(
    k_lanes: int, symmetric: bool, compand_mode: str = "none"
) -> Any:
    _validate_e8_compand_mode(compand_mode, bits=2, symmetric=symmetric)
    key = (k_lanes, symmetric, compand_mode)
    kern = _E8_CL1152_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(2, symmetric)
    shift1 = shift0 + 0.5

    if k_lanes == 32:
        reduce_block = """
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
"""
    elif k_lanes == 1:
        reduce_block = ""
    else:
        steps: list[str] = []
        step = k_lanes >> 1
        while step >= 1:
            steps.append(
                f"    acc0 += simd_shuffle_xor(acc0, {step});\n"
                f"    acc1 += simd_shuffle_xor(acc1, {step});\n"
                f"    acc2 += simd_shuffle_xor(acc2, {step});\n"
                f"    acc3 += simd_shuffle_xor(acc3, {step});"
            )
            step >>= 1
        reduce_block = "\n".join(steps)

    if compand_mode == "wc1_c":
        scale_consts = f"    constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;\n"
        inner_body = """
        float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
        auto x_grp = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {
            uint p0 = cw0[widx], p1 = cw1[widx], p2 = cw2[widx], p3 = cw3[widx];
            {
                auto xv = x_grp + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                ga0 += dot_e8_16b_wc1_c_cl1152(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga1 += dot_e8_16b_wc1_c_cl1152(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga2 += dot_e8_16b_wc1_c_cl1152(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga3 += dot_e8_16b_wc1_c_cl1152(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }
            {
                auto xv = x_grp + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                ga0 += dot_e8_16b_wc1_c_cl1152(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga1 += dot_e8_16b_wc1_c_cl1152(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga2 += dot_e8_16b_wc1_c_cl1152(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga3 += dot_e8_16b_wc1_c_cl1152(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }
        }
        acc0 = fma(ga0, sc0, acc0);
        acc1 = fma(ga1, sc1, acc1);
        acc2 = fma(ga2, sc2, acc2);
        acc3 = fma(ga3, sc3, acc3);
"""
    else:
        scale_consts = """    const float4 S0 = float4(1.0f, 0.25f, 0.0625f, 0.015625f);
    const float4 S1 = float4(0.00390625f, 0.0009765625f, 0.000244140625f, 2.0f);
"""
        inner_body = """
        float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
        auto x_grp = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {
            uint p0 = cw0[widx], p1 = cw1[widx], p2 = cw2[widx], p3 = cw3[widx];
            {
                auto xv = x_grp + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                ga0 += dot_e8_16b_noshift(p0 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga1 += dot_e8_16b_noshift(p1 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga2 += dot_e8_16b_noshift(p2 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga3 += dot_e8_16b_noshift(p3 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }
            {
                auto xv = x_grp + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                ga0 += dot_e8_16b_noshift(p0 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga1 += dot_e8_16b_noshift(p1 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga2 += dot_e8_16b_noshift(p2 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga3 += dot_e8_16b_noshift(p3 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }
        }
        acc0 = fma(ga0, sc0, acc0);
        acc1 = fma(ga1, sc1, acc1);
        acc2 = fma(ga2, sc2, acc2);
        acc3 = fma(ga3, sc3, acc3);
"""

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr float SHIFT0 = {shift0:.8f}f;
    constexpr float SHIFT1 = {shift1:.8f}f;

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];

    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint rb = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = rb * 4u;
    if (row0 >= N) return;

    uint n_blk4 = (N + 3u) >> 2;
    uint num_groups = K >> 6;
    uint k_tiles = (num_groups + 15u) >> 4;

    uint tok = lhs_indices[task_idx];
    uint exp = rhs_indices[task_idx];
    auto w_exp = cl_fused + (size_t)exp * ((size_t)n_blk4 * k_tiles * 288u);
    auto x_ptr = x + (size_t)tok * K;

{scale_consts}
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = lane_k; g < num_groups; g += K_LANES) {{
        uint t_idx = g >> 4;
        uint g_in_t = g & 15u;
        auto tb = w_exp + ((size_t)rb * k_tiles + t_idx) * 288u;
        uint4 cw0 = load_u4_cl1152(tb + (       g_in_t) * 4u);
        uint4 cw1 = load_u4_cl1152(tb + (16u  + g_in_t) * 4u);
        uint4 cw2 = load_u4_cl1152(tb + (32u  + g_in_t) * 4u);
        uint4 cw3 = load_u4_cl1152(tb + (48u  + g_in_t) * 4u);
        uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
        half2 s01 = as_type<half2>(sc4.x);
        half2 s23 = as_type<half2>(sc4.y);
        float sc0 = float(s01.x), sc1 = float(s01.y), sc2 = float(s23.x), sc3 = float(s23.y);
{inner_body}
    }}
{reduce_block}

    if (lane_k == 0u) {{
        device T* y_ptr = out + (size_t)task_idx * N;
        y_ptr[row0] = static_cast<T>(acc0);
        if (row0 + 1u < N) y_ptr[row0 + 1u] = static_cast<T>(acc1);
        if (row0 + 2u < N) y_ptr[row0 + 2u] = static_cast<T>(acc2);
        if (row0 + 3u < N) y_ptr[row0 + 3u] = static_cast<T>(acc3);
    }}
"""
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kern = mx.fast.metal_kernel(
        name=f"e8_gather_qmm_cl1152_kl{k_lanes}_{sym_tag}{cmp_suffix}",
        input_names=["x", "cl_fused", "lhs_indices", "rhs_indices", "params"],
        output_names=["out"],
        source=src,
        header=_E8_CL1152_HEADER,
        ensure_row_contiguous=True,
    )
    _E8_CL1152_KERNELS[key] = kern
    return kern


def _gather_qmm_e8_cl1152_cpu(
    x_2d: mx.array,
    cl_fused: mx.array,
    lhs_flat: mx.array | None,
    rhs_flat: mx.array,
    *,
    n_dim: int,
    k_dim: int,
    symmetric: bool,
    compand_mode: str = "none",
) -> mx.array:
    x_f32 = x_2d.astype(mx.float32)  # guard: allow-fp32
    mx.eval(x_f32, cl_fused, rhs_flat)  # guard: allow-eval
    x_np = np.asarray(x_f32, dtype=np.float32)
    rhs_np = np.asarray(rhs_flat, dtype=np.int64)
    if lhs_flat is not None:
        mx.eval(lhs_flat)  # guard: allow-eval
        lhs_np = np.asarray(lhs_flat, dtype=np.int64)
    else:
        lhs_np = np.arange(rhs_np.shape[0], dtype=np.int64)
    w_deq = dequantize_e8_2b_cl1152_np(
        np.asarray(cl_fused, dtype=np.uint32),
        n_dim=n_dim,
        k_dim=k_dim,
        symmetric=symmetric,
        compand_mode=compand_mode,
    )
    out = np.einsum("mk,mnk->mn", x_np[lhs_np], w_deq[rhs_np], optimize=True)
    return mx.array(out, dtype=mx.float32).astype(x_2d.dtype)  # guard: allow-fp32


def gather_qmm_e8_cl1152(
    x: mx.array,
    cl_fused: mx.array,
    rhs_indices: mx.array,
    *,
    n_dim: int,
    symmetric: bool = True,
    compand_mode: str = "none",
    lhs_indices: mx.array | None = None,
) -> mx.array:
    """Cache-line-aligned ``cl_r4k1024`` inline-scale E8-2b gathered quantized matmul.

    Eliminates the separate ``scales`` DRAM stream without 128-byte cache-line splits and uses
    zero-shift power-of-two activation scaling + balanced tree reduction (``+8-11%`` M=1,
    ``+22%`` M=4 MoE on Apple M5 at exact ``2.250 bpw``), or pure bitplane extraction for
    ``compand_mode='wc1_c'``. Falls back cleanly on CPU.
    """
    _validate_e8_compand_mode(compand_mode, bits=2, symmetric=symmetric)
    if cl_fused.ndim != 3:
        raise ValueError(f"Expected 3D cl1152 tensor, got shape {cl_fused.shape}")
    k_dim = int(x.shape[-1])
    if n_dim <= 0 or k_dim <= 0 or k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid n_dim={n_dim}, k_dim={k_dim}; k_dim must be a positive multiple of {E8_GROUP_SIZE}"
        )
    num_groups = k_dim // E8_GROUP_SIZE
    exp_n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    exp_k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    exp_last = exp_k_tiles * E8_CL1152_WORDS_PER_TILE
    if int(cl_fused.shape[1]) != exp_n_blk4 or int(cl_fused.shape[2]) != exp_last:
        raise ValueError(
            f"cl1152 shape {cl_fused.shape} mismatches n_dim={n_dim}, k_dim={k_dim} "
            f"(expected (*, {exp_n_blk4}, {exp_last}))"
        )

    x_2d = x if x.ndim == 2 else x.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_indices.ndim == 2:
            b_dim, top_k = int(rhs_indices.shape[0]), int(rhs_indices.shape[1])
            if int(x_2d.shape[0]) != b_dim:
                raise ValueError(
                    f"x rows ({x_2d.shape[0]}) != rhs_indices batch ({b_dim})"
                )
            lhs_flat: mx.array | None = _get_lhs_repeat(b_dim, top_k)
        elif rhs_indices.ndim == 1:
            if int(x_2d.shape[0]) == 1:
                lhs_flat = _get_lhs_repeat(1, m_tasks)
            elif int(x_2d.shape[0]) == m_tasks:
                lhs_flat = _get_lhs_repeat(m_tasks, 1)
            else:
                raise ValueError(
                    f"Ambiguous lhs_indices for x.shape={x.shape} and rhs_indices.shape={rhs_indices.shape}"
                )
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_indices.ndim}")
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        out_flat = _gather_qmm_e8_cl1152_cpu(
            x_2d,
            cl_fused,
            lhs_flat,
            rhs_flat,
            n_dim=n_dim,
            k_dim=k_dim,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    k_lanes = _select_k_lanes(k_dim)
    subs_per_simd = 32 // k_lanes
    rows_per_tg = 4 * subs_per_simd * 4
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    params = _get_u32_params(n_dim, k_dim, m_tasks)
    kern = _get_e8_2b_cl1152_kernel(k_lanes, symmetric, compand_mode)
    (out_flat,) = kern(
        inputs=[x_2d, cl_fused, lhs_flat, rhs_flat, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * 128, m_tasks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 5. Zero-Sync Sorted Expert Tile Builder (`e8_build_sorted_tiles`)
# ---------------------------------------------------------------------------

_TILE_BUILDER_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

_TILE_BUILDER_KERNELS: dict[int, Any] = {}


def _get_tile_builder_kernel(e_cap: int) -> Any:
    kern = _TILE_BUILDER_KERNELS.get(e_cap)
    if kern is not None:
        return kern

    if e_cap == 256:
        src = r"""
uint M = params[0];
uint E_NUM = params[1];
uint B_TILE = params[2];

uint tid = thread_index_in_threadgroup;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

threadgroup uint starts[256];
threadgroup uint ends[256];
threadgroup uint sg_totals[8];

starts[tid] = 0u;
ends[tid] = 0u;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = tid; i < M; i += 256u) {
    uint e = rhs[i];
    if (i == 0u || e != rhs[i - 1u]) starts[e] = i;
    if (i + 1u == M || e != rhs[i + 1u]) ends[e] = i + 1u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint st = starts[tid];
uint en = ends[tid];
uint tot = (tid < E_NUM && en > st) ? (en - st) : 0u;
uint nt = (tot > 0u) ? ((tot + B_TILE - 1u) / B_TILE) : 0u;

uint nt_sg = simd_prefix_exclusive_sum(nt);
if (lane == 31u) sg_totals[sg] = nt_sg + nt;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    uint v = (lane < 8u) ? sg_totals[lane] : 0u;
    uint p = simd_prefix_exclusive_sum(v);
    if (lane < 8u) sg_totals[lane] = p;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint base = sg_totals[sg] + nt_sg;
for (uint t = 0u; t < nt; ++t) {
    uint off = t * B_TILE;
    uint cnt = min(B_TILE, tot - off);
    uint ti = (base + t) * 3u;
    tile_meta[ti + 0u] = tid;
    tile_meta[ti + 1u] = st + off;
    tile_meta[ti + 2u] = cnt;
}
if (tid == 255u) {
    tile_count[0] = base + nt;
}
"""
    else:
        src = f"""
constexpr uint E_CAP = {e_cap}u;
uint M = params[0];
uint E_NUM = params[1];
uint B_TILE = params[2];

uint tid = thread_index_in_threadgroup;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

threadgroup uint starts[E_CAP];
threadgroup uint ends[E_CAP];
threadgroup uint sg_totals[8];
threadgroup uint chunk_offset;

for (uint e = tid; e < E_CAP; e += 256u) {{
    starts[e] = 0u;
    ends[e] = 0u;
}}
if (tid == 0u) chunk_offset = 0u;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = tid; i < M; i += 256u) {{
    uint e = rhs[i];
    if (i == 0u || e != rhs[i - 1u]) starts[e] = i;
    if (i + 1u == M || e != rhs[i + 1u]) ends[e] = i + 1u;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint e_base = 0u; e_base < E_NUM; e_base += 256u) {{
    uint e = e_base + tid;
    uint st = (e < E_NUM) ? starts[e] : 0u;
    uint en = (e < E_NUM) ? ends[e] : 0u;
    uint tot = (e < E_NUM && en > st) ? (en - st) : 0u;
    uint nt = (tot > 0u) ? ((tot + B_TILE - 1u) / B_TILE) : 0u;

    uint nt_sg = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) sg_totals[sg] = nt_sg + nt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        uint v = (lane < 8u) ? sg_totals[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_totals[lane] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint running = chunk_offset;
    uint base = running + sg_totals[sg] + nt_sg;
    for (uint t = 0u; t < nt; ++t) {{
        uint off = t * B_TILE;
        uint cnt = min(B_TILE, tot - off);
        uint ti = (base + t) * 3u;
        tile_meta[ti + 0u] = e;
        tile_meta[ti + 1u] = st + off;
        tile_meta[ti + 2u] = cnt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 255u) {{
        chunk_offset = base + nt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
}}
if (tid == 0u) {{
    tile_count[0] = chunk_offset;
}}
"""
    kern = mx.fast.metal_kernel(
        name=f"e8_sorted_tiles_cap{e_cap}",
        input_names=["rhs", "params"],
        output_names=["tile_meta", "tile_count"],
        source=src,
        header=_TILE_BUILDER_HEADER,
        ensure_row_contiguous=True,
    )
    _TILE_BUILDER_KERNELS[e_cap] = kern
    return kern


def e8_build_sorted_tiles(
    rhs_sorted: mx.array,
    *,
    num_experts: int,
    b_tile: int,
) -> tuple[mx.array, mx.array, int]:
    """Build GPU ``(expert_e, tile_start, tile_len)`` tiles from sorted ``rhs_sorted`` (zero host sync)."""
    if num_experts <= 0 or num_experts > 1024:
        raise ValueError(f"num_experts must be in 1..1024, got {num_experts}")
    if b_tile <= 0:
        raise ValueError(f"b_tile must be positive, got {b_tile}")
    m_tasks = int(rhs_sorted.size)
    if m_tasks == 0:
        return mx.zeros((0, 3), dtype=mx.uint32), mx.zeros((1,), dtype=mx.uint32), 0
    k_max = min(num_experts, m_tasks)
    max_tiles = (m_tasks - k_max) // b_tile + k_max
    if not _metal_active():
        mx.eval(rhs_sorted)  # guard: allow-eval
        rhs_np = np.asarray(rhs_sorted, dtype=np.int64).reshape(-1)
        rows: list[tuple[int, int, int]] = []
        i = 0
        while i < m_tasks:
            e = int(rhs_np[i])
            j = i + 1
            while j < m_tasks and int(rhs_np[j]) == e:
                j += 1
            tot = j - i
            for off in range(0, tot, b_tile):
                rows.append((e, i + off, min(b_tile, tot - off)))
            i = j
        meta = np.zeros((max_tiles, 3), dtype=np.uint32)
        if rows:
            meta[: len(rows)] = np.asarray(rows, dtype=np.uint32)
        return (
            mx.array(meta, dtype=mx.uint32),
            mx.array([len(rows)], dtype=mx.uint32),
            max_tiles,
        )

    e_cap = 256 if num_experts <= 256 else 1024
    params = _get_u32_params(m_tasks, num_experts, b_tile)
    kern = _get_tile_builder_kernel(e_cap)
    tile_meta, tile_count = kern(
        inputs=[rhs_sorted, params],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_tiles, 3), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return tile_meta, tile_count, max_tiles


# ---------------------------------------------------------------------------
# 6A. Apple10 NAX Zero-`tg_x` Direct-Device `MPP::matmul2d` & `NAXTile` (`BK=64`)
# ---------------------------------------------------------------------------

_NAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define E8_NAX_UNROLL _Pragma("clang loop unroll(full)")
#define E8_NAX_NO_UNROLL _Pragma("clang loop unroll(disable)")

inline void decode_e8_16b_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, threadgroup bfloat* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    d4[0] = bfloat4(float4(
        fma(float((code      ) & 3u), sc, bias),
        fma(float((code >>  2) & 3u), sc, bias),
        fma(float((code >>  4) & 3u), sc, bias),
        fma(float((code >>  6) & 3u), sc, bias)
    ));
    d4[1] = bfloat4(float4(
        fma(float((code >>  8) & 3u), sc, bias),
        fma(float((code >> 10) & 3u), sc, bias),
        fma(float((code >> 12) & 3u), sc, bias),
        fma(float((((code >> 14) & 1u) << 1) | p7), sc, bias)
    ));
}

inline void decode_e8_16b_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, threadgroup half* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(
        half(fma(float((code      ) & 3u), sc, bias)),
        half(fma(float((code >>  2) & 3u), sc, bias)),
        half(fma(float((code >>  4) & 3u), sc, bias)),
        half(fma(float((code >>  6) & 3u), sc, bias))
    );
    d4[1] = half4(
        half(fma(float((code >>  8) & 3u), sc, bias)),
        half(fma(float((code >> 10) & 3u), sc, bias)),
        half(fma(float((code >> 12) & 3u), sc, bias)),
        half(fma(float((((code >> 14) & 1u) << 1) | p7), sc, bias))
    );
}

inline void decode_e8_16b_wc1_c_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, float c_b1, threadgroup bfloat* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    float c1_sc = c_b1 * sc;
    float v0 = bias;
    float v1 = bias + sc;
    float v2 = bias + c1_sc;
    float v3 = v2 + sc;
    #define DEC2_WC1_F(u) (((u) & 2u) ? (((u) & 1u) ? v3 : v2) : (((u) & 1u) ? v1 : v0))
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    uint u0 = (code      ) & 3u;
    uint u1 = (code >>  2) & 3u;
    uint u2 = (code >>  4) & 3u;
    uint u3 = (code >>  6) & 3u;
    d4[0] = bfloat4(float4(DEC2_WC1_F(u0), DEC2_WC1_F(u1), DEC2_WC1_F(u2), DEC2_WC1_F(u3)));
    uint u4 = (code >>  8) & 3u;
    uint u5 = (code >> 10) & 3u;
    uint u6 = (code >> 12) & 3u;
    uint u7 = (((code >> 14) & 1u) << 1) | p7;
    d4[1] = bfloat4(float4(DEC2_WC1_F(u4), DEC2_WC1_F(u5), DEC2_WC1_F(u6), DEC2_WC1_F(u7)));
    #undef DEC2_WC1_F
}

inline void decode_e8_16b_wc1_c_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, float c_b1, threadgroup half* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    float c1_sc = c_b1 * sc;
    float v2_f = bias + c1_sc;
    half h0 = half(bias);
    half h1 = half(bias + sc);
    half h2 = half(v2_f);
    half h3 = half(v2_f + sc);
    #define DEC2_WC1_H(u) (((u) & 2u) ? (((u) & 1u) ? h3 : h2) : (((u) & 1u) ? h1 : h0))
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    uint u0 = (code      ) & 3u;
    uint u1 = (code >>  2) & 3u;
    uint u2 = (code >>  4) & 3u;
    uint u3 = (code >>  6) & 3u;
    d4[0] = half4(DEC2_WC1_H(u0), DEC2_WC1_H(u1), DEC2_WC1_H(u2), DEC2_WC1_H(u3));
    uint u4 = (code >>  8) & 3u;
    uint u5 = (code >> 10) & 3u;
    uint u6 = (code >> 12) & 3u;
    uint u7 = (((code >> 14) & 1u) << 1) | p7;
    d4[1] = half4(DEC2_WC1_H(u4), DEC2_WC1_H(u5), DEC2_WC1_H(u6), DEC2_WC1_H(u7));
    #undef DEC2_WC1_H
}

inline void decode_e8_24b_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, threadgroup bfloat* dst
) {
    uint p7 = popcount(code & 0x049249u) & 1u;
    float bias = ((code & 0x800000u) ? shift1 : shift0) * sc;
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    d4[0] = bfloat4(float4(
        fma(float((code      ) & 7u), sc, bias),
        fma(float((code >>  3) & 7u), sc, bias),
        fma(float((code >>  6) & 7u), sc, bias),
        fma(float((code >>  9) & 7u), sc, bias)
    ));
    d4[1] = bfloat4(float4(
        fma(float((code >> 12) & 7u), sc, bias),
        fma(float((code >> 15) & 7u), sc, bias),
        fma(float((code >> 18) & 7u), sc, bias),
        fma(float((((code >> 21) & 3u) << 1) | p7), sc, bias)
    ));
}

inline void decode_e8_24b_scaled_tg_vec(
    uint code, float sc, float shift0, float shift1, threadgroup half* dst
) {
    uint p7 = popcount(code & 0x049249u) & 1u;
    float bias = ((code & 0x800000u) ? shift1 : shift0) * sc;
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(
        half(fma(float((code      ) & 7u), sc, bias)),
        half(fma(float((code >>  3) & 7u), sc, bias)),
        half(fma(float((code >>  6) & 7u), sc, bias)),
        half(fma(float((code >>  9) & 7u), sc, bias))
    );
    d4[1] = half4(
        half(fma(float((code >> 12) & 7u), sc, bias)),
        half(fma(float((code >> 15) & 7u), sc, bias)),
        half(fma(float((code >> 18) & 7u), sc, bias)),
        half(fma(float((((code >> 21) & 3u) << 1) | p7), sc, bias))
    );
}

inline uint2 nax_load_u2(const device uint* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 nax_load_u2(const constant uint* p) {
    return uint2(p[0], p[1]);
}

inline uint4 nax_load_u4(const device uint* p) {
    return *reinterpret_cast<const device uint4*>(p);
}

inline uint4 nax_load_u4(const constant uint* p) {
    return uint4(p[0], p[1], p[2], p[3]);
}

inline short2 nax_get_coord(ushort simd_lid) {
    const short qid = short(simd_lid >> 2);
    const short fm = ((qid & 4) | (short(simd_lid >> 1) & 3));
    const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    return short2(fn, fm);
}

template <typename OpT>
inline metal::vec<OpT, 4> nax_load4(const device OpT* p) {
    return *reinterpret_cast<const device metal::vec<OpT, 4>*>(p);
}

template <typename OpT>
inline metal::vec<OpT, 4> nax_load4(const constant OpT* p) {
    return metal::vec<OpT, 4>(p[0], p[1], p[2], p[3]);
}

template <typename OpT>
inline metal::vec<OpT, 4> nax_load4(const device float* p) {
    const float4 v = *reinterpret_cast<const device float4*>(p);
    return metal::vec<OpT, 4>(OpT(v.x), OpT(v.y), OpT(v.z), OpT(v.w));
}

template <typename OpT>
inline metal::vec<OpT, 4> nax_load4(const constant float* p) {
    return metal::vec<OpT, 4>(OpT(p[0]), OpT(p[1]), OpT(p[2]), OpT(p[3]));
}

template <typename OpT, typename InPtr>
inline void nax_frag_load_dev_aligned(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c
) {
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = nax_load4<OpT>(src + (size_t)r0 * ld + c);
    const metal::vec<OpT, 4> v1 = nax_load4<OpT>(src + (size_t)r1 * ld + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <typename OpT, typename InPtr>
inline void nax_frag_load_dev_rows(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {
        const metal::vec<OpT, 4> v0 = nax_load4<OpT>(src + (size_t)r0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    } else {
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }
    if (r1 < lim_r) {
        const metal::vec<OpT, 4> v1 = nax_load4<OpT>(src + (size_t)r1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    } else {
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }
}

template <typename OpT, typename InPtr>
inline void nax_frag_load_dev_gathered(
    thread metal::vec<OpT, 8>& dst,
    InPtr src_base,
    int ld,
    const threadgroup uint* toks_sg,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {
        const size_t tok0 = size_t(toks_sg[r0]);
        const metal::vec<OpT, 4> v0 = nax_load4<OpT>(src_base + tok0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    } else {
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }
    if (r1 < lim_r) {
        const size_t tok1 = size_t(toks_sg[r1]);
        const metal::vec<OpT, 4> v1 = nax_load4<OpT>(src_base + tok1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    } else {
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }
}

template <typename OpT, int LD>
inline void nax_frag_load_tg(
    thread metal::vec<OpT, 8>& dst,
    const threadgroup OpT* src,
    short2 sc,
    short off_r,
    short off_c
) {
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r0 * LD + c);
    const metal::vec<OpT, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r1 * LD + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <typename OutT>
inline void nax_frag_store_dev_aligned(
    const thread metal::vec<float, 8>& src,
    device OutT* dst,
    int ld,
    short2 sc,
    short off_r,
    short off_c
) {
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    device OutT* p0 = dst + (size_t)r0 * ld + c;
    device OutT* p1 = dst + (size_t)r1 * ld + c;
    E8_NAX_UNROLL
    for (short j = 0; j < 4; ++j) {
        p0[j] = static_cast<OutT>(src[j]);
        p1[j] = static_cast<OutT>(src[4 + j]);
    }
}

template <typename OutT>
inline void nax_frag_store_dev_safe(
    const thread metal::vec<float, 8>& src,
    device OutT* dst,
    int ld,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r,
    short lim_c
) {
    const short c0 = sc.x + off_c;
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {
        device OutT* p0 = dst + (size_t)r0 * ld + c0;
        E8_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {
            if (c0 + j < lim_c) p0[j] = static_cast<OutT>(src[j]);
        }
    }
    if (r1 < lim_r) {
        device OutT* p1 = dst + (size_t)r1 * ld + c0;
        E8_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {
            if (c0 + j < lim_c) p1[j] = static_cast<OutT>(src[4 + j]);
        }
    }
}

template <typename AType, typename BType, bool RELAXED = true>
inline void nax_mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<AType, 8>& A,
    const thread metal::vec<BType, 8>& Bn0,
    const thread metal::vec<BType, 8>& Bn1
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, RELAXED,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    E8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = A[i];
    }
    E8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
    }
    E8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    E8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }
}
"""


@dataclass(frozen=True)
class _E8NaxPlan:
    """Tile and execution plan for Apple10 NAX zero-``tg_x`` E8 kernels."""

    kind: str  # "mpp" (Arm 1) or "naxtile" (Arm 2)
    bm: int
    bn: int
    num_sgs: int
    wm: int = 0
    wn: int = 0
    sk: int = 32
    relaxed: bool = True
    bk_padded: int = E8_NAX_BK_PADDED


def _select_e8_nax_dense_plan(m_rows: int, dtype: mx.Dtype) -> _E8NaxPlan:
    """Select the promoted Apple10 zero-``tg_x`` NAX plan for dense ``E == 1`` (`M >= 2`).

    Metal 4 ``MPP::matmul2d`` with direct-device ``tX_dev.slice<64, BM>`` is only dispatched
    when ``M == BM`` (exact ``M == 8`` or ``M == 32`` in BF16/FP16) so ``tX`` never hits
    partial-row OOB bounds clamping inside ``mm.run``. Unaligned small-batch sizes (e.g.
    ``M == 4`` MTP verify, ``M == 16`` / ``M == 24`` batching) use zero-``tg_x`` ``NAXTile``
    with explicit ``nax_frag_load_dev_rows``, avoiding the 0.41x–0.87x OOB cliff.
    """
    if dtype in (mx.bfloat16, mx.float16):
        if m_rows == 8:
            return _E8NaxPlan(kind="mpp", bm=8, bn=32, num_sgs=2)
        if m_rows == 32:
            return _E8NaxPlan(kind="mpp", bm=32, bn=64, num_sgs=4)

    if m_rows <= 16:
        return _E8NaxPlan(kind="naxtile", bm=16, bn=32, num_sgs=1, wm=1, wn=1, sk=32)
    if m_rows <= 32:
        return _E8NaxPlan(kind="naxtile", bm=32, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if m_rows <= 96:
        return _E8NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if m_rows <= 384:
        return _E8NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=4, wn=1, sk=32)
    return _E8NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=2, wn=2, sk=32)


def _select_e8_nax_grouped_plan(b_tile: int) -> _E8NaxPlan:
    """Select the promoted Apple10 zero-``tg_x`` ``NAXTile`` plan for grouped MoE tiles."""
    if b_tile <= 16:
        return _E8NaxPlan(kind="naxtile", bm=16, bn=64, num_sgs=2, wm=1, wn=2, sk=32)
    if b_tile <= 32:
        return _E8NaxPlan(kind="naxtile", bm=32, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if b_tile <= 64:
        return _E8NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    return _E8NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=4, wn=1, sk=32)


def _emit_e8_nax_weight_loader(
    *,
    bits: int,
    cl1152: bool,
    compand_mode: str,
    threads_per_row: int,
    bk_padded: int,
    op_t: str,
    use_exp_offset: bool,
) -> tuple[str, str, str, list[str], str]:
    """Emit coalesced E8 weight-unpack MSL for ``Ws[BN * bk_padded]`` (`1` or `2` threads/row)."""
    if threads_per_row not in (1, 2):
        raise ValueError(f"Unsupported threads_per_row={threads_per_row}; expected 1 or 2")
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    if cl1152 and bits != 2:
        raise ValueError(f"cl1152 layout is only supported for bits=2, got bits={bits}")

    if threads_per_row == 2:
        row_hdr = f"""
    uint rn = tid >> 1;
    uint half_idx = tid & 1u;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_padded}u + half_idx * 32u;
"""
        zero_else = """        } else {
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
        }"""
    else:
        row_hdr = f"""
    uint rn = tid;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_padded}u;
"""
        zero_else = """        } else {
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            E8_NAX_UNROLL
            for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
        }"""

    def _dec16_call(code_expr: str, off: int) -> str:
        if compand_mode == "wc1_c":
            return f"decode_e8_16b_wc1_c_scaled_tg_vec({code_expr}, sc, SHIFT0, SHIFT1, C_B1, dst_w + {off}u);"
        return f"decode_e8_16b_scaled_tg_vec({code_expr}, sc, SHIFT0, SHIFT1, dst_w + {off}u);"

    if cl1152:
        if use_exp_offset:
            w_ptr_decl = """
    uint n_blk4 = (N + 3u) >> 2;
    uint k_tiles = (num_groups + 15u) >> 4;
    auto w_exp = cl_fused + (size_t)exp * ((size_t)n_blk4 * k_tiles * 288u);
"""
        else:
            w_ptr_decl = """
    uint k_tiles = (num_groups + 15u) >> 4;
    auto w_exp = cl_fused;
"""
        c_off_expr = "(row_in_blk << 6) + (half_idx << 1)" if threads_per_row == 2 else "(row_in_blk << 6)"
        w_setup = (
            row_hdr
            + f"""    uint row_blk = row_clamped >> 2;
    uint row_in_blk = row_clamped & 3u;
    auto row_tile_base = w_exp + (size_t)row_blk * k_tiles * 288u;
    uint c_row_off = {c_off_expr};
    uint s_row_word = 256u + (row_in_blk >> 1);
    bool s_hi = (row_in_blk & 1u) != 0u;
"""
        )
        if threads_per_row == 2:
            w_body = f"""        if (row_valid) {{
            uint t_idx = g >> 4;
            uint g_in_t = g & 15u;
            auto tile_base = row_tile_base + (size_t)t_idx * 288u;
            uint2 w01 = nax_load_u2(tile_base + c_row_off + (g_in_t << 2));
            half2 sc_pair = as_type<half2>(tile_base[s_row_word + (g_in_t << 1)]);
            float sc = float(s_hi ? sc_pair.y : sc_pair.x);
            {_dec16_call("w01.x & 0xFFFFu", 0)}
            {_dec16_call("w01.x >> 16", 8)}
            {_dec16_call("w01.y & 0xFFFFu", 16)}
            {_dec16_call("w01.y >> 16", 24)}
{zero_else}"""
        else:
            w_body = f"""        if (row_valid) {{
            uint t_idx = g >> 4;
            uint g_in_t = g & 15u;
            auto tile_base = row_tile_base + (size_t)t_idx * 288u;
            uint4 wq = nax_load_u4(tile_base + c_row_off + (g_in_t << 2));
            half2 sc_pair = as_type<half2>(tile_base[s_row_word + (g_in_t << 1)]);
            float sc = float(s_hi ? sc_pair.y : sc_pair.x);
            {_dec16_call("wq.x & 0xFFFFu", 0)}
            {_dec16_call("wq.x >> 16", 8)}
            {_dec16_call("wq.y & 0xFFFFu", 16)}
            {_dec16_call("wq.y >> 16", 24)}
            {_dec16_call("wq.z & 0xFFFFu", 32)}
            {_dec16_call("wq.z >> 16", 40)}
            {_dec16_call("wq.w & 0xFFFFu", 48)}
            {_dec16_call("wq.w >> 16", 56)}
{zero_else}"""
        return w_ptr_decl, w_setup, w_body, ["cl_fused"], "cl1152_"

    if bits == 2:
        if use_exp_offset:
            w_ptr_decl = """
    uint k_words = K >> 4;
    auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
    size_t sc_base = (size_t)exp * ((size_t)N * num_groups);
"""
        else:
            w_ptr_decl = """
    uint k_words = K >> 4;
    auto w_exp = codes;
    size_t sc_base = 0u;
"""
        if threads_per_row == 2:
            w_body = f"""        if (row_valid) {{
            uint2 w01 = nax_load_u2(
                w_exp + (size_t)row_clamped * k_words + (g << 2) + (half_idx << 1)
            );
            float sc = float(scales[sc_base + (size_t)row_clamped * num_groups + g]);
            {_dec16_call("w01.x & 0xFFFFu", 0)}
            {_dec16_call("w01.x >> 16", 8)}
            {_dec16_call("w01.y & 0xFFFFu", 16)}
            {_dec16_call("w01.y >> 16", 24)}
{zero_else}"""
        else:
            w_body = f"""        if (row_valid) {{
            uint4 wq = nax_load_u4(
                w_exp + (size_t)row_clamped * k_words + (g << 2)
            );
            float sc = float(scales[sc_base + (size_t)row_clamped * num_groups + g]);
            {_dec16_call("wq.x & 0xFFFFu", 0)}
            {_dec16_call("wq.x >> 16", 8)}
            {_dec16_call("wq.y & 0xFFFFu", 16)}
            {_dec16_call("wq.y >> 16", 24)}
            {_dec16_call("wq.z & 0xFFFFu", 32)}
            {_dec16_call("wq.z >> 16", 40)}
            {_dec16_call("wq.w & 0xFFFFu", 48)}
            {_dec16_call("wq.w >> 16", 56)}
{zero_else}"""
        return w_ptr_decl, row_hdr, w_body, ["codes", "scales"], ""

    # bits == 3: coalesced zero-shuffle u2_u1 load (tpr=2) or 3x uint2 load (tpr=1)
    if use_exp_offset:
        w_ptr_decl = """
    uint k_words = (K >> 5) * 3u;
    auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
    size_t sc_base = (size_t)exp * ((size_t)N * num_groups);
"""
    else:
        w_ptr_decl = """
    uint k_words = (K >> 5) * 3u;
    auto w_exp = codes;
    size_t sc_base = 0u;
"""
    if threads_per_row == 2:
        w_body = f"""        if (row_valid) {{
            auto wp = w_exp + (size_t)row_clamped * k_words + g * 6u;
            uint2 a_pair = nax_load_u2(wp + (half_idx << 2));
            uint b_word = wp[2u + half_idx];
            uint a = (half_idx == 0u) ? a_pair.x : b_word;
            uint b = (half_idx == 0u) ? a_pair.y : a_pair.x;
            uint c = (half_idx == 0u) ? b_word   : a_pair.y;
            float sc = float(scales[sc_base + (size_t)row_clamped * num_groups + g]);
            decode_e8_24b_scaled_tg_vec(a & 0xFFFFFFu, sc, SHIFT0, SHIFT1, dst_w + 0u);
            decode_e8_24b_scaled_tg_vec((a >> 24) | ((b & 0xFFFFu) << 8), sc, SHIFT0, SHIFT1, dst_w + 8u);
            decode_e8_24b_scaled_tg_vec((b >> 16) | ((c & 0xFFu) << 16), sc, SHIFT0, SHIFT1, dst_w + 16u);
            decode_e8_24b_scaled_tg_vec(c >> 8, sc, SHIFT0, SHIFT1, dst_w + 24u);
{zero_else}"""
    else:
        w_body = f"""        if (row_valid) {{
            auto wp = w_exp + (size_t)row_clamped * k_words + g * 6u;
            uint2 p0 = nax_load_u2(wp + 0u);
            uint2 p1 = nax_load_u2(wp + 2u);
            uint2 p2 = nax_load_u2(wp + 4u);
            float sc = float(scales[sc_base + (size_t)row_clamped * num_groups + g]);
            decode_e8_24b_scaled_tg_vec(p0.x & 0xFFFFFFu, sc, SHIFT0, SHIFT1, dst_w + 0u);
            decode_e8_24b_scaled_tg_vec((p0.x >> 24) | ((p0.y & 0xFFFFu) << 8), sc, SHIFT0, SHIFT1, dst_w + 8u);
            decode_e8_24b_scaled_tg_vec((p0.y >> 16) | ((p1.x & 0xFFu) << 16), sc, SHIFT0, SHIFT1, dst_w + 16u);
            decode_e8_24b_scaled_tg_vec(p1.x >> 8, sc, SHIFT0, SHIFT1, dst_w + 24u);
            decode_e8_24b_scaled_tg_vec(p1.y & 0xFFFFFFu, sc, SHIFT0, SHIFT1, dst_w + 32u);
            decode_e8_24b_scaled_tg_vec((p1.y >> 24) | ((p2.x & 0xFFFFu) << 8), sc, SHIFT0, SHIFT1, dst_w + 40u);
            decode_e8_24b_scaled_tg_vec((p2.x >> 16) | ((p2.y & 0xFFu) << 16), sc, SHIFT0, SHIFT1, dst_w + 48u);
            decode_e8_24b_scaled_tg_vec(p2.y >> 8, sc, SHIFT0, SHIFT1, dst_w + 56u);
{zero_else}"""
    return w_ptr_decl, row_hdr, w_body, ["codes", "scales"], ""


_NAX_MPP_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}
_NAX_TILE_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


def _build_e8_nax_mpp_source(
    *,
    bm: int,
    bn: int,
    num_sgs: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    cl1152: bool = False,
    compand_mode: str = "none",
    relaxed: bool = True,
    bk_padded: int = E8_NAX_BK_PADDED,
) -> tuple[str, list[str], str]:
    """Build Arm 1 zero-``tg_x`` direct-device ``MPP::matmul2d`` MSL source for dense E8."""
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    if dtype not in (mx.bfloat16, mx.float16):
        raise ValueError(f"Zero-tg_x MPP::matmul2d requires BF16 or FP16, got {dtype}")
    threads = num_sgs * 32
    if threads % bn != 0:
        raise ValueError(f"threads={threads} must be divisible by bn={bn}")
    tpr = threads // bn
    op_t = "half" if dtype == mx.float16 else "bfloat"
    out_t = _mpp_type_name(dtype)
    rel_str = "true" if relaxed else "false"
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(bits, symmetric)
    shift1 = shift0 + 0.5

    w_ptr_decl, w_setup, w_body, w_inputs, kname_mid = _emit_e8_nax_weight_loader(
        bits=bits,
        cl1152=cl1152,
        compand_mode=compand_mode,
        threads_per_row=tpr,
        bk_padded=bk_padded,
        op_t=op_t,
        use_exp_offset=False,
    )
    input_names = ["x", *w_inputs, "params"]
    dtag = _dtype_tag(dtype)
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kname = (
        f"e8_nax_mpp_{kname_mid}bm{bm}_bn{bn}_sg{num_sgs}_b{bits}_{sym_tag}"
        f"_rel{int(relaxed)}_pad{bk_padded}_{dtag}{cmp_suffix}"
    )

    src = f"""
    constexpr int BM = {bm};
    constexpr int BN = {bn};
    constexpr float SHIFT0 = {shift0:.8f}f;
    constexpr float SHIFT1 = {shift1:.8f}f;
    constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;
    (void)C_B1;

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * (uint)BM;
    if (t_start >= M) return;
    uint t_len = min((uint)BM, M - t_start);
    uint n_base = threadgroup_position_in_grid.x * (uint)BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint num_groups = K >> 6;
{w_ptr_decl}
    threadgroup {op_t} Ws[BN * {bk_padded}];

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, {rel_str}, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<{num_sgs}>> mm;

    auto tX_dev = tensor<device {op_t}, dextents<int, 2>, tensor_inline>(
        const_cast<device {op_t}*>(x), dextents<int, 2>{{int(K), int(M)}}, array<int, 2>{{1, int(K)}}
    );
    auto tX_sample = tX_dev.slice<64, BM>(0, int(t_start));
    auto tW = tensor<threadgroup {op_t}, dextents<int, 2>, tensor_inline>(
        Ws, dextents<int, 2>{{64, BN}}, array<int, 2>{{1, {bk_padded}}}
    );

    auto cF = mm.get_destination_cooperative_tensor<decltype(tX_sample), decltype(tW), float>();
    const uint16_t CAP = cF.get_capacity();
    E8_NAX_UNROLL
    for (uint16_t i = 0; i < CAP; ++i) {{
        if (cF.is_valid_element(i)) cF[i] = 0.0f;
    }}
{w_setup}
    for (uint g = 0u; g < num_groups; ++g) {{
        uint k_off = g << 6;
        {{
{w_body}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tX_k = tX_dev.slice<64, BM>(int(k_off), int(t_start));
        mm.run(tX_k, tW, cF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    E8_NAX_UNROLL
    for (uint16_t i = 0; i < CAP; ++i) {{
        if (cF.is_valid_element(i)) {{
            auto idx = cF.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint r = uint(idx[1]);
            uint col = n_base + c;
            if (r < t_len && col < N) {{
                out[(size_t)(t_start + r) * N + col] = static_cast<{out_t}>(cF[i]);
            }}
        }}
    }}
"""
    return src, input_names, kname


def _get_e8_nax_mpp_kernel(
    *,
    bm: int,
    bn: int,
    num_sgs: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    cl1152: bool = False,
    compand_mode: str = "none",
    relaxed: bool = True,
    bk_padded: int = E8_NAX_BK_PADDED,
) -> Any:
    dtag = _dtype_tag(dtype)
    key = (bm, bn, num_sgs, bits, symmetric, dtag, cl1152, compand_mode, relaxed, bk_padded)
    kern = _NAX_MPP_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern
    src, input_names, kname = _build_e8_nax_mpp_source(
        bm=bm,
        bn=bn,
        num_sgs=num_sgs,
        bits=bits,
        symmetric=symmetric,
        dtype=dtype,
        cl1152=cl1152,
        compand_mode=compand_mode,
        relaxed=relaxed,
        bk_padded=bk_padded,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_NAX_HEADER,
        ensure_row_contiguous=True,
    )
    _NAX_MPP_KERNEL_CACHE[key] = kern
    return kern


def _build_e8_naxtile_source(
    *,
    mode_kind: str,  # "dense" or "grouped"
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool = False,
    cl1152: bool = False,
    compand_mode: str = "none",
    relaxed: bool = True,
    bk_padded: int = E8_NAX_BK_PADDED,
) -> tuple[str, list[str], str]:
    """Build Arm 2 zero-``tg_x`` scalar-register-unrolled ``16x32x16`` ``NAXTile`` MSL."""
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    if mode_kind not in ("dense", "grouped"):
        raise ValueError(f"Unsupported mode_kind={mode_kind!r}; expected 'dense' or 'grouped'")
    if bm % (wm * 16) != 0 or bn % (wn * 16) != 0:
        raise ValueError(f"Invalid NAXTile ({bm}, {bn}) for WM={wm}, WN={wn}")
    if sk not in (16, 32):
        raise ValueError(f"Unsupported sk={sk}; expected 16 or 32")

    sm = bm // wm
    sn = bn // wn
    tm = sm // 16
    tn = sn // 16
    tk = sk // 16
    if tn % 2 != 0:
        raise ValueError(f"NAXTile 16x32x16 requires even TN=SN/16, got SN={sn} (TN={tn})")
    threads = wm * wn * 32
    if threads % bn != 0:
        raise ValueError(f"threads={threads} must be divisible by bn={bn}")
    tpr = threads // bn

    op_t = "half" if dtype == mx.float16 else "bfloat"
    in_t = _mpp_type_name(dtype)
    out_t = _mpp_type_name(dtype)
    rel_str = "true" if relaxed else "false"
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(bits, symmetric)
    shift1 = shift0 + 0.5

    if mode_kind == "dense":
        tile_header = """
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * (uint)BM;
    if (t_start >= M) return;
    uint t_len = min((uint)BM, M - t_start);
"""
        tok_decl = ""
        use_gather = False
        extra_inputs: list[str] = []
        use_exp_offset = False
    else:
        tile_header = """
    uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    uint ti = tile_idx * 3u;
    uint exp = tile_meta[ti + 0u];
    uint t_start = tile_meta[ti + 1u];
    uint t_len = tile_meta[ti + 2u];
"""
        if use_explicit_lhs:
            tok_decl = f"""
    threadgroup uint tg_toks[BM];
    for (uint ti_x = tid; ti_x < (uint)BM; ti_x += {threads}u) {{
        tg_toks[ti_x] = (ti_x < t_len) ? lhs_indices[t_start + ti_x] : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            use_gather = True
        else:
            tok_decl = ""
            use_gather = False
        extra_inputs = ["lhs_indices", "tile_meta", "tile_count"]
        use_exp_offset = True

    w_ptr_decl, w_setup, w_body, w_inputs, kname_mid = _emit_e8_nax_weight_loader(
        bits=bits,
        cl1152=cl1152,
        compand_mode=compand_mode,
        threads_per_row=tpr,
        bk_padded=bk_padded,
        op_t=op_t,
        use_exp_offset=use_exp_offset,
    )
    input_names = ["x", *w_inputs, *extra_inputs, "params"]

    # Python-unrolled named scalar registers (NEVER C-arrays Dtile[TM*TN] -> zero stack spills!)
    d_decls = "\n".join(
        f"    metal::vec<float, 8> d_{mm}_{nn} = metal::vec<float, 8>(0.0f);"
        for mm in range(tm)
        for nn in range(tn)
    )
    a_decls = "\n".join(
        f"                metal::vec<{op_t}, 8> a_{mm}_{kk};"
        for mm in range(tm)
        for kk in range(tk)
    )
    b_decls = "\n".join(
        f"                metal::vec<{op_t}, 8> b_{nn}_{kk};"
        for nn in range(tn)
        for kk in range(tk)
    )
    b_loads = "\n".join(
        f"                nax_frag_load_tg<{op_t}, BK_PAD>(b_{nn}_{kk}, Ws + int(tn) * BK_PAD + kk1, sc_coord, {nn * 16}, {kk * 16});"
        for nn in range(tn)
        for kk in range(tk)
    )
    a_loads_aligned = "\n".join(
        f"                nax_frag_load_dev_aligned<{op_t}>(a_{mm}_{kk}, x_sg + k_off + kk1, int(K), sc_coord, {mm * 16}, {kk * 16});"
        for mm in range(tm)
        for kk in range(tk)
    )
    a_loads_rows = "\n".join(
        f"                nax_frag_load_dev_rows<{op_t}>(a_{mm}_{kk}, x_sg + k_off + kk1, int(K), sc_coord, {mm * 16}, {kk * 16}, sgp_sm);"
        for mm in range(tm)
        for kk in range(tk)
    )
    a_loads_gathered = "\n".join(
        f"                nax_frag_load_dev_gathered<{op_t}>(a_{mm}_{kk}, x + k_off + kk1, int(K), tg_toks + tm, sc_coord, {mm * 16}, {kk * 16}, sgp_sm);"
        for mm in range(tm)
        for kk in range(tk)
    )
    mma_stmts = "\n".join(
        f"                nax_mma_16x32x16<{op_t}, {op_t}, {rel_str}>(d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
        for mm in range(tm)
        for nn in range(0, tn, 2)
        for kk in range(tk)
    )
    store_aligned = "\n".join(
        f"            nax_frag_store_dev_aligned<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, {mm * 16}, {nn * 16});"
        for mm in range(tm)
        for nn in range(tn)
    )
    store_safe = "\n".join(
        f"            nax_frag_store_dev_safe<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, {mm * 16}, {nn * 16}, sgp_sm, sgp_sn);"
        for mm in range(tm)
        for nn in range(tn)
    )

    def _emit_k_loop(a_load_code: str, guard_active: bool) -> str:
        if guard_active:
            inner = f"""            if (sg_active) {{
{a_decls}
{b_decls}
{a_load_code}
{b_loads}
{mma_stmts}
            }}"""
        else:
            inner = f"""{a_decls}
{b_decls}
{a_load_code}
{b_loads}
{mma_stmts}"""
        return f"""    for (uint g = 0u; g < num_groups; ++g) {{
        uint k_off = g << 6;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {{
{w_body}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        E8_NAX_NO_UNROLL
        for (int kk1 = 0; kk1 < 64; kk1 += int(SK)) {{
{inner}
        }}
    }}"""

    if use_gather:
        k_loop_dispatch = _emit_k_loop(a_loads_gathered, guard_active=True)
    else:
        # Threadgroup-uniform aligned fast path hoisted outside K-loop (zero barrier divergence!)
        k_loop_dispatch = f"""    const bool tgp_aligned = (t_len == (uint)BM) && (n_base + (uint)BN <= N);
    if (tgp_aligned) {{
{_emit_k_loop(a_loads_aligned, guard_active=False)}
    }} else {{
{_emit_k_loop(a_loads_rows, guard_active=True)}
    }}"""

    dtag = _dtype_tag(dtype)
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kname = (
        f"e8_naxtile_{mode_kind}_{kname_mid}bm{bm}_bn{bn}_w{wm}x{wn}_sk{sk}_b{bits}_{sym_tag}"
        f"_rel{int(relaxed)}_pad{bk_padded}_lhs{int(use_explicit_lhs)}_{dtag}{cmp_suffix}"
    )

    src = f"""
    using OutT = {out_t};
    constexpr int BM = {bm};
    constexpr int BN = {bn};
    constexpr int BK_PAD = {bk_padded};
    constexpr short SM = {sm};
    constexpr short SN = {sn};
    constexpr short SK = {sk};
    constexpr float SHIFT0 = {shift0:.8f}f;
    constexpr float SHIFT1 = {shift1:.8f}f;
    constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;
    (void)C_B1;

    uint N = params[0];
    uint K = params[1];
{tile_header}
    uint n_base = threadgroup_position_in_grid.x * (uint)BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;
    ushort simd_lid = ushort(thread_index_in_simdgroup);
    uint num_groups = K >> 6;
{w_ptr_decl}
    threadgroup {op_t} Ws[BN * BK_PAD];
{tok_decl}
    const short tm = SM * short(simd_gid / {wn}u);
    const short tn = SN * short(simd_gid % {wn}u);
    const short sgp_sm = short(clamp(int(t_len) - int(tm), 0, int(SM)));
    const short sgp_sn = short(clamp(int(N) - int(n_base + uint(tn)), 0, int(SN)));
    const bool sg_active = (sgp_sm > 0) && (sgp_sn > 0);
    const bool sg_aligned_m = (sgp_sm == SM);
    const bool sg_aligned_n = (sgp_sn == SN);
    const short2 sc_coord = nax_get_coord(simd_lid);

    auto x_sg = x + (size_t)(t_start + uint(tm)) * K;
    (void)x_sg;

{d_decls}
{w_setup}
{k_loop_dispatch}

    if (sg_active) {{
        device OutT* y_sg = out + (size_t)(t_start + uint(tm)) * N + (n_base + uint(tn));
        if (sg_aligned_m && sg_aligned_n) {{
{store_aligned}
        }} else {{
{store_safe}
        }}
    }}
"""
    return src, input_names, kname


def _get_e8_naxtile_kernel(
    *,
    mode_kind: str,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool = False,
    cl1152: bool = False,
    compand_mode: str = "none",
    relaxed: bool = True,
    bk_padded: int = E8_NAX_BK_PADDED,
) -> Any:
    dtag = _dtype_tag(dtype)
    key = (
        mode_kind,
        bm,
        bn,
        wm,
        wn,
        sk,
        bits,
        symmetric,
        dtag,
        use_explicit_lhs,
        cl1152,
        compand_mode,
        relaxed,
        bk_padded,
    )
    kern = _NAX_TILE_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern
    src, input_names, kname = _build_e8_naxtile_source(
        mode_kind=mode_kind,
        bm=bm,
        bn=bn,
        wm=wm,
        wn=wn,
        sk=sk,
        bits=bits,
        symmetric=symmetric,
        dtype=dtype,
        use_explicit_lhs=use_explicit_lhs,
        cl1152=cl1152,
        compand_mode=compand_mode,
        relaxed=relaxed,
        bk_padded=bk_padded,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_NAX_HEADER,
        ensure_row_contiguous=True,
    )
    _NAX_TILE_KERNEL_CACHE[key] = kern
    return kern


def _get_nax_grouped_kernel(
    bm: int,
    bn: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool,
    *,
    cl1152: bool = False,
    compand_mode: str = "none",
) -> Any:
    """Return cached zero-``tg_x`` Apple10 NAXTile grouped kernel for tile ``(bm, bn)``."""
    if bm not in (16, 32, 64, 128) or bn != 64:
        raise ValueError(
            f"Unsupported NAX tile ({bm}, {bn}); expected BM in (16, 32, 64, 128), BN=64"
        )
    plan = _select_e8_nax_grouped_plan(bm)
    return _get_e8_naxtile_kernel(
        mode_kind="grouped",
        bm=plan.bm,
        bn=plan.bn,
        wm=plan.wm,
        wn=plan.wn,
        sk=plan.sk,
        bits=bits,
        symmetric=symmetric,
        dtype=dtype,
        use_explicit_lhs=use_explicit_lhs,
        cl1152=cl1152,
        compand_mode=compand_mode,
        relaxed=plan.relaxed,
        bk_padded=plan.bk_padded,
    )


def _run_e8_nax_dense(
    x_2d: mx.array,
    w_inputs: list[mx.array],
    *,
    n_dim: int,
    k_dim: int,
    bits: int,
    symmetric: bool,
    cl1152: bool = False,
    compand_mode: str = "none",
) -> mx.array:
    """Dispatch zero-``tg_x`` dense ``E == 1`` NAX matmul without ``[0]`` slicing or tile builder."""
    m_rows = int(x_2d.shape[0])
    plan = _select_e8_nax_dense_plan(m_rows, x_2d.dtype)
    threads = plan.num_sgs * 32
    n_tgs = (n_dim + plan.bn - 1) // plan.bn
    m_tgs = (m_rows + plan.bm - 1) // plan.bm
    params = _get_u32_params(n_dim, k_dim, m_rows)
    if plan.kind == "mpp":
        kern = _get_e8_nax_mpp_kernel(
            bm=plan.bm,
            bn=plan.bn,
            num_sgs=plan.num_sgs,
            bits=bits,
            symmetric=symmetric,
            dtype=x_2d.dtype,
            cl1152=cl1152,
            compand_mode=compand_mode,
            relaxed=plan.relaxed,
            bk_padded=plan.bk_padded,
        )
    else:
        kern = _get_e8_naxtile_kernel(
            mode_kind="dense",
            bm=plan.bm,
            bn=plan.bn,
            wm=plan.wm,
            wn=plan.wn,
            sk=plan.sk,
            bits=bits,
            symmetric=symmetric,
            dtype=x_2d.dtype,
            use_explicit_lhs=False,
            cl1152=cl1152,
            compand_mode=compand_mode,
            relaxed=plan.relaxed,
            bk_padded=plan.bk_padded,
        )
    (out_2d,) = kern(
        inputs=[x_2d, *w_inputs, params],
        grid=(n_tgs * threads, m_tgs, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


# ---------------------------------------------------------------------------
# 6B. Legacy `simdgroup_matrix<float, 8, 8>` Fallback Grouped Kernel (`BK=32`)
# ---------------------------------------------------------------------------

_MMA_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline void decode_e8_16b_fma(
    uint code, float sc, float shift0, float shift1, threadgroup float* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    dst[0] = fma(float((code      ) & 3u), sc, bias);
    dst[1] = fma(float((code >>  2) & 3u), sc, bias);
    dst[2] = fma(float((code >>  4) & 3u), sc, bias);
    dst[3] = fma(float((code >>  6) & 3u), sc, bias);
    dst[4] = fma(float((code >>  8) & 3u), sc, bias);
    dst[5] = fma(float((code >> 10) & 3u), sc, bias);
    dst[6] = fma(float((code >> 12) & 3u), sc, bias);
    dst[7] = fma(float((((code >> 14) & 1u) << 1) | p7), sc, bias);
}

inline void decode_e8_16b_wc1_c_fma(
    uint code, float sc, float shift0, float shift1, float c_b1, threadgroup float* dst
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float bias = ((code & 0x8000u) ? shift1 : shift0) * sc;
    float c1_sc = c_b1 * sc;
    float v0 = bias;
    float v1 = bias + sc;
    float v2 = bias + c1_sc;
    float v3 = v2 + sc;
    #define DEC2_WC1_F32(u) (((u) & 2u) ? (((u) & 1u) ? v3 : v2) : (((u) & 1u) ? v1 : v0))
    uint u0 = (code      ) & 3u; dst[0] = DEC2_WC1_F32(u0);
    uint u1 = (code >>  2) & 3u; dst[1] = DEC2_WC1_F32(u1);
    uint u2 = (code >>  4) & 3u; dst[2] = DEC2_WC1_F32(u2);
    uint u3 = (code >>  6) & 3u; dst[3] = DEC2_WC1_F32(u3);
    uint u4 = (code >>  8) & 3u; dst[4] = DEC2_WC1_F32(u4);
    uint u5 = (code >> 10) & 3u; dst[5] = DEC2_WC1_F32(u5);
    uint u6 = (code >> 12) & 3u; dst[6] = DEC2_WC1_F32(u6);
    uint u7 = (((code >> 14) & 1u) << 1) | p7; dst[7] = DEC2_WC1_F32(u7);
    #undef DEC2_WC1_F32
}

inline void decode_e8_24b_fma(
    uint code, float sc, float shift0, float shift1, threadgroup float* dst
) {
    uint p7 = popcount(code & 0x049249u) & 1u;
    float bias = ((code & 0x800000u) ? shift1 : shift0) * sc;
    dst[0] = fma(float((code      ) & 7u), sc, bias);
    dst[1] = fma(float((code >>  3) & 7u), sc, bias);
    dst[2] = fma(float((code >>  6) & 7u), sc, bias);
    dst[3] = fma(float((code >>  9) & 7u), sc, bias);
    dst[4] = fma(float((code >> 12) & 7u), sc, bias);
    dst[5] = fma(float((code >> 15) & 7u), sc, bias);
    dst[6] = fma(float((code >> 18) & 7u), sc, bias);
    dst[7] = fma(float((((code >> 21) & 3u) << 1) | p7), sc, bias);
}
"""

_MMA_KERNEL_CACHE: dict[tuple[int, int, int, bool, str, bool, bool, str], Any] = {}


def _get_mma_grouped_kernel(
    bm: int,
    bn: int,
    bits: int,
    symmetric: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool,
    *,
    cl1152: bool = False,
    compand_mode: str = "none",
) -> Any:
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    dtag = _dtype_tag(dtype)
    key = (bm, bn, bits, symmetric, dtag, use_explicit_lhs, cl1152, compand_mode)
    kern = _MMA_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    if bm not in (16, 32) or bn != 64:
        raise ValueError(f"Unsupported MMA tile ({bm}, {bn}); expected BM in (16,32), BN=64")
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    if cl1152 and bits != 2:
        raise ValueError(f"cl1152 layout is only supported for bits=2, got bits={bits}")

    n_threads = 128
    sgs_m, sgs_n = 2, 2
    sg_mt = (bm // sgs_m) // 8
    sg_nt = (bn // sgs_n) // 8
    stride = 36
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(bits, symmetric)
    shift1 = shift0 + 0.5
    t_metal = _metal_type_name(dtype)

    x_t_per_row = 4 if bm == 32 else 8
    x_chunk = 32 // x_t_per_row
    x_rows_per_pass = n_threads // x_t_per_row

    if dtype in (mx.float16, mx.bfloat16):
        if x_chunk == 8:
            x_load_body = f"""
                const device uint4* xq = reinterpret_cast<const device uint4*>(xp);
                uint4 raw = xq[0];
                const thread {t_metal}* vx = reinterpret_cast<const thread {t_metal}*>(&raw);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = float(vx[0]); dx[1] = float(vx[1]); dx[2] = float(vx[2]); dx[3] = float(vx[3]);
                dx[4] = float(vx[4]); dx[5] = float(vx[5]); dx[6] = float(vx[6]); dx[7] = float(vx[7]);
"""
        else:
            x_load_body = f"""
                const device uint2* xq = reinterpret_cast<const device uint2*>(xp);
                uint2 raw = xq[0];
                const thread {t_metal}* vx = reinterpret_cast<const thread {t_metal}*>(&raw);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = float(vx[0]); dx[1] = float(vx[1]); dx[2] = float(vx[2]); dx[3] = float(vx[3]);
"""
    else:
        if x_chunk == 8:
            x_load_body = """
                const device float4* xq = reinterpret_cast<const device float4*>(xp);
                float4 v0 = xq[0], v1 = xq[1];
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = v0.x; dx[1] = v0.y; dx[2] = v0.z; dx[3] = v0.w;
                dx[4] = v1.x; dx[5] = v1.y; dx[6] = v1.z; dx[7] = v1.w;
"""
        else:
            x_load_body = """
                const device float4* xq = reinterpret_cast<const device float4*>(xp);
                float4 v0 = xq[0];
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = v0.x; dx[1] = v0.y; dx[2] = v0.z; dx[3] = v0.w;
"""

    if cl1152:
        w_ptr_setup = """
uint n_blk4 = (N + 3u) >> 2;
uint k_tiles = (num_groups + 15u) >> 4;
const device uint* w_exp = cl_fused + (size_t)exp * ((size_t)n_blk4 * k_tiles * 288u);
"""
        w_row_setup = """
uint row_blk = min(row_g, N - 1u) >> 2;
uint row_in_blk = row_g & 3u;
const device uint* row_tile_base = w_exp + (size_t)row_blk * k_tiles * 288u;
uint c_row_off = (row_in_blk << 6) + w_lane;
uint s_row_word = 256u + (row_in_blk >> 1);
bool s_hi = (row_in_blk & 1u) != 0u;
"""
        g_sc_setup = """
    uint t_idx = g >> 4;
    uint g_in_t = g & 15u;
    const device uint* tile_base = row_tile_base + (size_t)t_idx * 288u;
    float sc = 0.0f;
    if (row_valid) {
        half2 sc_pair = as_type<half2>(tile_base[s_row_word + (g_in_t << 1)]);
        sc = float(s_hi ? sc_pair.y : sc_pair.x);
    }
"""
        half_word_off_stmt = ""
        if compand_mode == "wc1_c":
            w_decode_body = """
            uint pw = tile_base[c_row_off + (g_in_t << 2) + (half_idx << 1)];
            decode_e8_16b_wc1_c_fma(pw & 0xFFFFu, sc, SHIFT0, SHIFT1, C_B1, &sh.mat.w[rn][w_lane * 16u]);
            decode_e8_16b_wc1_c_fma(pw >> 16,     sc, SHIFT0, SHIFT1, C_B1, &sh.mat.w[rn][w_lane * 16u + 8u]);
"""
        else:
            w_decode_body = """
            uint pw = tile_base[c_row_off + (g_in_t << 2) + (half_idx << 1)];
            decode_e8_16b_fma(pw & 0xFFFFu, sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u]);
            decode_e8_16b_fma(pw >> 16,     sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u + 8u]);
"""
        input_names = ["x", "cl_fused", "lhs_indices", "tile_meta", "tile_count", "params"]
        kname_mid = "cl1152_"
    elif bits == 3:
        w_ptr_setup = """
uint k_words = (K >> 5) * 3u;
size_t w_base = (size_t)exp * ((size_t)N * k_words);
size_t sc_base = (size_t)exp * ((size_t)N * num_groups);
"""
        w_row_setup = ""
        g_sc_setup = """
    float sc = row_valid ? float(scales[sc_base + (size_t)row_g * num_groups + g]) : 0.0f;
"""
        half_word_off_stmt = "        uint half_word_off = g * 6u + half_idx * 3u;"
        w_decode_body = """
            uint pair_base = lane & ~1u;
            size_t wo = w_base + (size_t)row_g * k_words + half_word_off;
            uint w0 = codes[wo + w_lane];
            uint w2 = (w_lane == 1u) ? codes[wo + 2u] : 0u;
            uint a = simd_shuffle(w0, ushort(pair_base + 0u));
            uint b = simd_shuffle(w0, ushort(pair_base + 1u));
            uint c = simd_shuffle(w2, ushort(pair_base + 1u));
            uint c0 = (w_lane == 0u) ? (a & 0xFFFFFFu) : ((b >> 16) | ((c & 0xFFu) << 16));
            uint c1 = (w_lane == 0u) ? ((a >> 24) | ((b & 0xFFFFu) << 8)) : (c >> 8);
            decode_e8_24b_fma(c0, sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u]);
            decode_e8_24b_fma(c1, sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u + 8u]);
"""
        input_names = ["x", "codes", "scales", "lhs_indices", "tile_meta", "tile_count", "params"]
        kname_mid = ""
    else:
        w_ptr_setup = """
uint k_words = K >> 4;
size_t w_base = (size_t)exp * ((size_t)N * k_words);
size_t sc_base = (size_t)exp * ((size_t)N * num_groups);
"""
        w_row_setup = ""
        g_sc_setup = """
    float sc = row_valid ? float(scales[sc_base + (size_t)row_g * num_groups + g]) : 0.0f;
"""
        half_word_off_stmt = "        uint half_word_off = (g << 2) + (half_idx << 1);"
        if compand_mode == "wc1_c":
            w_decode_body = """
            uint pw = codes[w_base + (size_t)row_g * k_words + half_word_off + w_lane];
            decode_e8_16b_wc1_c_fma(pw & 0xFFFFu, sc, SHIFT0, SHIFT1, C_B1, &sh.mat.w[rn][w_lane * 16u]);
            decode_e8_16b_wc1_c_fma(pw >> 16,     sc, SHIFT0, SHIFT1, C_B1, &sh.mat.w[rn][w_lane * 16u + 8u]);
"""
        else:
            w_decode_body = """
            uint pw = codes[w_base + (size_t)row_g * k_words + half_word_off + w_lane];
            decode_e8_16b_fma(pw & 0xFFFFu, sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u]);
            decode_e8_16b_fma(pw >> 16,     sc, SHIFT0, SHIFT1, &sh.mat.w[rn][w_lane * 16u + 8u]);
"""
        input_names = ["x", "codes", "scales", "lhs_indices", "tile_meta", "tile_count", "params"]
        kname_mid = ""

    tok_load_expr = "lhs_indices[t_start + tid]" if use_explicit_lhs else "(t_start + tid)"

    src = f"""
constexpr uint BM = {bm}u;
constexpr uint BN = {bn}u;
constexpr uint STRIDE = {stride}u;
constexpr uint SG_MT = {sg_mt}u;
constexpr uint SG_NT = {sg_nt}u;
constexpr float SHIFT0 = {shift0:.8f}f;
constexpr float SHIFT1 = {shift1:.8f}f;
constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;

uint N = params[0];
uint K = params[1];
uint tile_idx = threadgroup_position_in_grid.y;
if (tile_idx >= tile_count[0]) return;

uint ti = tile_idx * 3u;
uint exp = tile_meta[ti + 0u];
uint t_start = tile_meta[ti + 1u];
uint t_len = tile_meta[ti + 2u];

uint n_base = threadgroup_position_in_grid.x * BN;
if (n_base >= N) return;

uint tid = thread_index_in_threadgroup;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint sg_m = sg >> 1;
uint sg_n = sg & 1u;

uint num_groups = K >> 6;
{w_ptr_setup}

union TGShared {{
    struct {{
        float x[BM][STRIDE];
        float w[BN][STRIDE];
    }} mat;
    float out[BM][BN];
}};
threadgroup TGShared sh;
threadgroup uint tg_toks[BM];

if (tid < BM) {{
    tg_toks[tid] = (tid < t_len) ? {tok_load_expr} : 0u;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_matrix<float, 8, 8> acc[SG_MT][SG_NT];
#pragma unroll
for (uint im = 0u; im < SG_MT; ++im) {{
    #pragma unroll
    for (uint in = 0u; in < SG_NT; ++in) {{
        acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
}}

uint x_lane = tid & ({x_t_per_row}u - 1u);
uint x_row0 = tid / {x_t_per_row}u;
uint x_col0 = x_lane * {x_chunk}u;

uint w_lane = tid & 1u;
uint rn = tid >> 1;
uint row_g = n_base + rn;
bool row_valid = (row_g < N);
{w_row_setup}

for (uint g = 0u; g < num_groups; ++g) {{
{g_sc_setup}

    #pragma unroll
    for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {{
        uint k_off = (g << 6) + (half_idx << 5);
{half_word_off_stmt}

        for (uint m = x_row0; m < BM; m += {x_rows_per_pass}u) {{
            if (m < t_len) {{
                const device {t_metal}* xp = x + (size_t)tg_toks[m] * K + k_off + x_col0;
                {x_load_body}
            }} else {{
                #pragma unroll
                for (uint j = 0u; j < {x_chunk}u; ++j) {{
                    sh.mat.x[m][x_col0 + j] = 0.0f;
                }}
            }}
        }}

        if (row_valid) {{
            {w_decode_body}
        }} else {{
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {{
                sh.mat.w[rn][w_lane * 16u + j] = 0.0f;
            }}
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {{
            simdgroup_matrix<float, 8, 8> ma[SG_MT];
            simdgroup_matrix<float, 8, 8> mb[SG_NT];
            #pragma unroll
            for (uint im = 0u; im < SG_MT; ++im) {{
                uint rm = sg_m * (SG_MT * 8u) + im * 8u;
                simdgroup_load(ma[im], &sh.mat.x[rm][kk], STRIDE);
            }}
            #pragma unroll
            for (uint in = 0u; in < SG_NT; ++in) {{
                uint rn_t = sg_n * (SG_NT * 8u) + in * 8u;
                simdgroup_load(mb[in], &sh.mat.w[rn_t][kk], STRIDE, ulong2(0, 0), true);
            }}
            #pragma unroll
            for (uint im = 0u; im < SG_MT; ++im) {{
                #pragma unroll
                for (uint in = 0u; in < SG_NT; ++in) {{
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }}
            }}
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}

#pragma unroll
for (uint im = 0u; im < SG_MT; ++im) {{
    uint rm = sg_m * (SG_MT * 8u) + im * 8u;
    #pragma unroll
    for (uint in = 0u; in < SG_NT; ++in) {{
        uint rn_t = sg_n * (SG_NT * 8u) + in * 8u;
        simdgroup_store(acc[im][in], &sh.out[rm][rn_t], BN);
    }}
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < t_len * BN; idx += 128u) {{
    uint m = idx / BN;
    uint col_in_tg = idx - m * BN;
    uint col = n_base + col_in_tg;
    if (col < N) {{
        out[(size_t)(t_start + m) * N + col] = {t_metal}(sh.out[m][col_in_tg]);
    }}
}}
"""
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kern = mx.fast.metal_kernel(
        name=f"e8_grp_mma_{kname_mid}bm{bm}_bn{bn}_b{bits}_{sym_tag}_{dtag}_lhs{int(use_explicit_lhs)}{cmp_suffix}",
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_MMA_HEADER,
        ensure_row_contiguous=True,
    )
    _MMA_KERNEL_CACHE[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 6C. Pure-Register Sparse Grouped Kernel (`B_tile <= 4`, `RN = 4`, zero SRAM)
# ---------------------------------------------------------------------------

_SPARSE_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float4 load_x4_grp(const device half* p) {
    return float4(*(const device half4*)p);
}

inline float4 load_x4_grp(const constant half* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_grp(const device bfloat16_t* p) {
    return float4(*(const device bfloat4*)p);
}

inline float4 load_x4_grp(const constant bfloat16_t* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_x4_grp(const device float* p) {
    return *(const device float4*)p;
}

inline float4 load_x4_grp(const constant float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline uint2 load_u2_grp(const device uint* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 load_u2_grp(const constant uint* p) {
    return uint2(p[0], p[1]);
}

inline uint4 load_u4_grp(const device uint* p) {
    return *reinterpret_cast<const device uint4*>(p);
}

inline uint4 load_u4_grp(const constant uint* p) {
    return uint4(p[0], p[1], p[2], p[3]);
}

inline float dot_e8_16b_noshift_grp(
    uint code,
    float4 px0, float4 px1, float x7,
    float xsum,
    float shift0, float shift1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float a = fma(float(code & 0x0003u), px0.x, float(code & 0x000Cu) * px0.y);
    float b = fma(float(code & 0x0030u), px0.z, float(code & 0x00C0u) * px0.w);
    float c = fma(float(code & 0x0300u), px1.x, float(code & 0x0C00u) * px1.y);
    float d7 = ((code & 0x4000u) ? px1.w : 0.0f) + (p7 ? x7 : 0.0f);
    float d = fma(float(code & 0x3000u), px1.z, d7);
    return fma(sh, xsum, (a + b) + (c + d));
}

inline float dot_e8_16b_wc1_c_grp(
    uint code,
    float4 xv0, float4 xv1, float xsum,
    float shift0, float shift1, float c_b1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float b0 = ((code & 0x0001u) ? xv0.x : 0.0f) + ((code & 0x0004u) ? xv0.y : 0.0f)
             + ((code & 0x0010u) ? xv0.z : 0.0f) + ((code & 0x0040u) ? xv0.w : 0.0f)
             + ((code & 0x0100u) ? xv1.x : 0.0f) + ((code & 0x0400u) ? xv1.y : 0.0f)
             + ((code & 0x1000u) ? xv1.z : 0.0f) + (p7 ? xv1.w : 0.0f);
    float b1 = ((code & 0x0002u) ? xv0.x : 0.0f) + ((code & 0x0008u) ? xv0.y : 0.0f)
             + ((code & 0x0020u) ? xv0.z : 0.0f) + ((code & 0x0080u) ? xv0.w : 0.0f)
             + ((code & 0x0200u) ? xv1.x : 0.0f) + ((code & 0x0800u) ? xv1.y : 0.0f)
             + ((code & 0x2000u) ? xv1.z : 0.0f) + ((code & 0x4000u) ? xv1.w : 0.0f);
    return fma(c_b1, b1, fma(sh, xsum, b0));
}

inline float dot_e8_24b_noshift_grp(
    uint code,
    float4 px0, float4 px1, float x7,
    float xsum,
    float shift0, float shift1
) {
    uint p7 = popcount(code & 0x049249u) & 1u;
    float sh = (code & 0x800000u) ? shift1 : shift0;
    float a = fma(float(code & 0x000007u), px0.x, float(code & 0x000038u) * px0.y);
    float b = fma(float(code & 0x0001C0u), px0.z, float(code & 0x000E00u) * px0.w);
    float c = fma(float(code & 0x007000u), px1.x, float(code & 0x038000u) * px1.y);
    float d7 = fma(float(code & 0x600000u), px1.w, p7 ? x7 : 0.0f);
    float d = fma(float(code & 0x1C0000u), px1.z, d7);
    return fma(sh, xsum, (a + b) + (c + d));
}

inline void decode_e8_16b_h4_grp(
    uint code, float shift0, float shift1,
    thread half4& w0, thread half4& w1, thread half& sh
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    sh = half((code & 0x8000u) ? shift1 : shift0);
    w0 = half4(
        half(code & 0x3u),
        half((code >> 2) & 0x3u),
        half((code >> 4) & 0x3u),
        half((code >> 6) & 0x3u)
    );
    w1 = half4(
        half((code >> 8) & 0x3u),
        half((code >> 10) & 0x3u),
        half((code >> 12) & 0x3u),
        half(((code & 0x4000u) ? 2u : 0u) + p7)
    );
}

inline void decode_e8_24b_h4_grp(
    uint code, float shift0, float shift1,
    thread half4& w0, thread half4& w1, thread half& sh
) {
    uint p7 = popcount(code & 0x049249u) & 1u;
    sh = half((code & 0x800000u) ? shift1 : shift0);
    w0 = half4(
        half(code & 0x7u),
        half((code >> 3) & 0x7u),
        half((code >> 6) & 0x7u),
        half((code >> 9) & 0x7u)
    );
    w1 = half4(
        half((code >> 12) & 0x7u),
        half((code >> 15) & 0x7u),
        half((code >> 18) & 0x7u),
        half(((code >> 20) & 0x6u) + p7)
    );
}

inline float dot_e8_h4_exact_grp(
    half4 w0, half4 w1, half sh,
    float4 xv0, float4 xv1, float xs
) {
    float a = fma(float(w0.x), xv0.x, float(w0.y) * xv0.y);
    float b = fma(float(w0.z), xv0.z, float(w0.w) * xv0.w);
    float c = fma(float(w1.x), xv1.x, float(w1.y) * xv1.y);
    float d = fma(float(w1.z), xv1.z, float(w1.w) * xv1.w);
    return fma(float(sh), xs, (a + b) + (c + d));
}
"""

_SPARSE_KERNEL_CACHE: dict[tuple[int, int, int, bool, bool, bool, str], Any] = {}


def _sparse_grouped_rn(
    b_tile: int, *, cl1152: bool, compand_mode: str = "none"
) -> int:
    """Output rows per subgroup for sparse grouped E8 dispatch.

    CL1152 tiles interleave 4 rows per 288-uint block so ``rn=4`` is fixed.
    Non-CL1152 ``compand_mode='none'`` ``b_tile >= 2`` uses ``rn=2`` so both
    decoded ``half4`` weight rows and all ``2 * b_tile`` accumulators stay
    resident in AGX registers (0 B spill, 0 B TG-SRAM, B_tile-x fewer weight
    decodes than decoding per token).
    """
    if cl1152 or b_tile <= 1:
        return 4
    if compand_mode == "none":
        return 2
    return 2 if b_tile > 2 else 4


def _sel_u4_lane(vec: str, idx: str, *, unrolled: bool) -> str:
    if unrolled:
        return f"{vec}[{idx}]"
    return f"(({idx} == 0u) ? {vec}.x : (({idx} == 1u) ? {vec}.y : (({idx} == 2u) ? {vec}.z : {vec}.w)))"


def _emit_sparse_multi_token_block(
    b_count: int,
    *,
    cl1152: bool,
    bits: int,
    compand_mode: str,
    use_explicit_lhs: bool,
    red: str,
    exact_len: bool,
    rn: int = 4,
    guard_m1: bool = False,
) -> str:
    """Emit zero-spill, 0-ULP bit-exact pure-register MSL for `t_len >= 2` (or `t_len != 2` if ``guard_m1``)."""
    tok_lines: list[str] = []
    acc_lines: list[str] = []
    epi_lines: list[str] = []
    min_unguarded_epi = 1 if guard_m1 else 2

    for m in range(b_count):
        tok_expr = f"lhs_indices[t_start + {m}u]" if use_explicit_lhs else f"(t_start + {m}u)"
        if m == 0:
            tok_expr = "lhs_indices[t_start]" if use_explicit_lhs else "t_start"
            tok_lines.append(f"uint tok_0 = {tok_expr};")
        elif exact_len or m < min_unguarded_epi:
            tok_lines.append(f"uint tok_{m} = {tok_expr};")
        else:
            tok_lines.append(f"uint tok_{m} = (t_len > {m}u) ? ({tok_expr}) : tok_0;")

        acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(rn))
        acc_lines.append(f"float {acc_decl};")

        acc_copy = ", ".join(f"acc{r} = a{r}_{m}" for r in range(rn))
        store_lines = ["        y_ptr[row0] = static_cast<T>(acc0);"] + [
            f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
            for r in range(1, rn)
        ]
        guard_e = "" if (exact_len or m < min_unguarded_epi) else f"if (t_len > {m}u) "
        epi_lines.append(
            f"""{guard_e}{{
    float {acc_copy};
    {red}
    if (lane_k == 0u) {{
        device T* y_ptr = out + (size_t)(t_start + {m}u) * N;
{chr(10).join(store_lines)}
    }}
}}"""
        )

    loop_parts: list[str] = []

    if cl1152 and compand_mode == "wc1_c":
        # 2-token half-pass (RN=4, 0 B spill, 0 B TG-SRAM):
        # - b_count == 2: load uint4 cw0..cw3 once, unroll widx=0..3 across both tokens.
        # - b_count > 2: stream 1 uint/row from L1-resident `tb` inside rolled widx=0..3
        #   so all 16 accumulators + 8 group accumulators stay <= 96 Apple9 GPRs (0 B spill).
        stream_w = b_count > 2
        unrolled = not stream_w
        unr_pragma = "#pragma unroll" if unrolled else "#pragma clang loop unroll(disable)"
        loop_parts.append("""    uint t_idx = g >> 4;
    uint g_in_t = g & 15u;
    auto tb = rb_base + (size_t)t_idx * 288u;""")
        if not stream_w:
            loop_parts.append("""    uint4 cw0 = load_u4_cl1152(tb + (       g_in_t) * 4u);
    uint4 cw1 = load_u4_cl1152(tb + (16u  + g_in_t) * 4u);
    uint4 cw2 = load_u4_cl1152(tb + (32u  + g_in_t) * 4u);
    uint4 cw3 = load_u4_cl1152(tb + (48u  + g_in_t) * 4u);""")
        p_ld = (
            "uint p0 = tb[(       g_in_t) * 4u + widx], "
            "p1 = tb[(16u  + g_in_t) * 4u + widx], "
            "p2 = tb[(32u  + g_in_t) * 4u + widx], "
            "p3 = tb[(48u  + g_in_t) * 4u + widx];"
            if stream_w
            else f"uint p0 = {_sel_u4_lane('cw0', 'widx', unrolled=unrolled)}, "
            f"p1 = {_sel_u4_lane('cw1', 'widx', unrolled=unrolled)}, "
            f"p2 = {_sel_u4_lane('cw2', 'widx', unrolled=unrolled)}, "
            f"p3 = {_sel_u4_lane('cw3', 'widx', unrolled=unrolled)};"
        )
        m_idx = 0
        while m_idx < b_count:
            if m_idx + 1 < b_count:
                m0, m1 = m_idx, m_idx + 1
                gd_pair = "" if (exact_len or m0 == 0) else f"if (t_len > {m0}u) "
                loop_parts.append(
                    f"""    {gd_pair}{{
        float g0_a = 0.0f, g1_a = 0.0f, g2_a = 0.0f, g3_a = 0.0f;
        float g0_b = 0.0f, g1_b = 0.0f, g2_b = 0.0f, g3_b = 0.0f;
        auto xga = x + (size_t)tok_{m0} * K + (g << 6);
        auto xgb = x + (size_t)tok_{m1} * K + (g << 6);
        {unr_pragma}
        for (uint widx = 0u; widx < 4u; ++widx) {{
            {p_ld}
            {{
                auto xv = xga + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0_a += dot_e8_16b_wc1_c_cl1152(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1_a += dot_e8_16b_wc1_c_cl1152(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2_a += dot_e8_16b_wc1_c_cl1152(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3_a += dot_e8_16b_wc1_c_cl1152(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
            {{
                auto xv = xgb + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0_b += dot_e8_16b_wc1_c_cl1152(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1_b += dot_e8_16b_wc1_c_cl1152(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2_b += dot_e8_16b_wc1_c_cl1152(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3_b += dot_e8_16b_wc1_c_cl1152(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
            {{
                auto xv = xga + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0_a += dot_e8_16b_wc1_c_cl1152(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1_a += dot_e8_16b_wc1_c_cl1152(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2_a += dot_e8_16b_wc1_c_cl1152(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3_a += dot_e8_16b_wc1_c_cl1152(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
            {{
                auto xv = xgb + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0_b += dot_e8_16b_wc1_c_cl1152(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1_b += dot_e8_16b_wc1_c_cl1152(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2_b += dot_e8_16b_wc1_c_cl1152(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3_b += dot_e8_16b_wc1_c_cl1152(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
        }}
        uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
        half2 s01 = as_type<half2>(sc4.x);
        half2 s23 = as_type<half2>(sc4.y);
        float s0 = float(s01.x), s1 = float(s01.y), s2 = float(s23.x), s3 = float(s23.y);
        a0_{m0} = fma(g0_a, s0, a0_{m0}); a1_{m0} = fma(g1_a, s1, a1_{m0});
        a2_{m0} = fma(g2_a, s2, a2_{m0}); a3_{m0} = fma(g3_a, s3, a3_{m0});
        a0_{m1} = fma(g0_b, s0, a0_{m1}); a1_{m1} = fma(g1_b, s1, a1_{m1});
        a2_{m1} = fma(g2_b, s2, a2_{m1}); a3_{m1} = fma(g3_b, s3, a3_{m1});
    }}"""
                )
                m_idx += 2
            else:
                m0 = m_idx
                gd_one = "" if (exact_len or m0 == 0) else f"if (t_len > {m0}u) "
                loop_parts.append(
                    f"""    {gd_one}{{
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        auto xg = x + (size_t)tok_{m0} * K + (g << 6);
        {unr_pragma}
        for (uint widx = 0u; widx < 4u; ++widx) {{
            {p_ld}
            {{
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0 += dot_e8_16b_wc1_c_cl1152(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1 += dot_e8_16b_wc1_c_cl1152(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2 += dot_e8_16b_wc1_c_cl1152(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3 += dot_e8_16b_wc1_c_cl1152(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
            {{
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                g0 += dot_e8_16b_wc1_c_cl1152(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g1 += dot_e8_16b_wc1_c_cl1152(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g2 += dot_e8_16b_wc1_c_cl1152(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                g3 += dot_e8_16b_wc1_c_cl1152(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }}
        }}
        uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
        half2 s01 = as_type<half2>(sc4.x);
        half2 s23 = as_type<half2>(sc4.y);
        float s0 = float(s01.x), s1 = float(s01.y), s2 = float(s23.x), s3 = float(s23.y);
        a0_{m0} = fma(g0, s0, a0_{m0}); a1_{m0} = fma(g1, s1, a1_{m0});
        a2_{m0} = fma(g2, s2, a2_{m0}); a3_{m0} = fma(g3, s3, a3_{m0});
    }}"""
                )
                m_idx += 1
    elif cl1152:
        # CL1152 compand_mode='none': token-outer 4-row-parallel with 1x coalesced uint4 loads.
        unrolled = b_count <= 2
        unr_pragma = "#pragma unroll" if unrolled else "#pragma clang loop unroll(disable)"
        p_sel = ", ".join(f"p{r} = {_sel_u4_lane(f'cw{r}', 'widx', unrolled=unrolled)}" for r in range(4))
        dlo = "\n                ".join(
            f"g{r} += dot_e8_16b_noshift(p{r} & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);"
            for r in range(4)
        )
        dhi = "\n                ".join(
            f"g{r} += dot_e8_16b_noshift(p{r} >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);"
            for r in range(4)
        )
        loop_parts.append("""    uint t_idx = g >> 4;
    uint g_in_t = g & 15u;
    auto tb = rb_base + (size_t)t_idx * 288u;
    uint4 cw0 = load_u4_cl1152(tb + (       g_in_t) * 4u);
    uint4 cw1 = load_u4_cl1152(tb + (16u  + g_in_t) * 4u);
    uint4 cw2 = load_u4_cl1152(tb + (32u  + g_in_t) * 4u);
    uint4 cw3 = load_u4_cl1152(tb + (48u  + g_in_t) * 4u);
    uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
    half2 s01 = as_type<half2>(sc4.x);
    half2 s23 = as_type<half2>(sc4.y);
    float s0 = float(s01.x), s1 = float(s01.y), s2 = float(s23.x), s3 = float(s23.y);""")
        for m in range(b_count):
            loop_parts.append(
                f"""    {{
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        auto xg = x + (size_t)tok_{m} * K + (g << 6);
        {unr_pragma}
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint {p_sel};
            {{
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                {dlo}
            }}
            {{
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv), xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                {dhi}
            }}
        }}
        a0_{m} = fma(g0, s0, a0_{m}); a1_{m} = fma(g1, s1, a1_{m});
        a2_{m} = fma(g2, s2, a2_{m}); a3_{m} = fma(g3, s3, a3_{m});
    }}"""
            )
    elif bits == 2 and compand_mode == "wc1_c":
        # Non-CL1152 wc1_c: token-outer rn-row-parallel with 1x coalesced uint4 loads + full unroll.
        row_exprs = ["row0"] + [f"min(row0 + {r}u, N - 1u)" for r in range(1, rn)]
        for r in range(rn):
            loop_parts.append(f"    uint4 cw{r} = load_u4_grp(w_exp + (size_t)({row_exprs[r]}) * k_words + (g << 2));")
        p_sel = ", ".join(f"p{r} = cw{r}[widx]" for r in range(rn))
        dlo = "\n                ".join(
            f"g{r} += dot_e8_16b_wc1_c_grp(p{r} & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);"
            for r in range(rn)
        )
        dhi = "\n                ".join(
            f"g{r} += dot_e8_16b_wc1_c_grp(p{r} >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);"
            for r in range(rn)
        )
        g_init = ", ".join(f"g{r} = 0.0f" for r in range(rn))
        for m in range(b_count):
            fma_lines = "\n        ".join(
                f"a{r}_{m} = fma(g{r}, float(sc_exp[(size_t)({row_exprs[r]}) * num_groups + g]), a{r}_{m});"
                for r in range(rn)
            )
            loop_parts.append(
                f"""    {{
        float {g_init};
        auto xg = x + (size_t)tok_{m} * K + (g << 6);
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint {p_sel};
            {{
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_grp(xv), xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                {dlo}
            }}
            {{
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_grp(xv), xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                {dhi}
            }}
        }}
        {fma_lines}
    }}"""
            )
    else:
        # Half4 decode-once (RN=2, 0 B spill on Apple9 & Apple10, 0 B TG-SRAM, 0-ULP bit-exact):
        # Decode BOTH rows once per 8-element vector into 16-bit `half4` AGX sub-registers
        # (exact for E8 integers 0..7 and quarter-integer shifts) and dot all `b_count` tokens
        # sharing 1x `x` load across both rows and 1x weight decode across all `b_count` tokens.
        row_exprs = ["row0"] + [f"min(row0 + {r}u, N - 1u)" for r in range(1, rn)]
        g_inits = ", ".join(f"g{r}_{m} = 0.0f" for m in range(b_count) for r in range(rn))
        decs_decl = (
            "half4 " + ", ".join(f"w{r}a, w{r}b" for r in range(rn)) + "; "
            + "half " + ", ".join(f"sh{r}" for r in range(rn)) + ";"
        )

        def _dot_h4_tokens(xoff_expr: str) -> str:
            blocks: list[str] = []
            for m in range(b_count):
                dots_r = "\n".join(
                    f"            g{r}_{m} += dot_e8_h4_exact_grp(w{r}a, w{r}b, sh{r}, xv0, xv1, xs);"
                    for r in range(rn)
                )
                blocks.append(
                    f"""        {{
            auto xv = x + (size_t)tok_{m} * K + {xoff_expr};
            float4 xv0 = load_x4_grp(xv), xv1 = load_x4_grp(xv + 4u);
            float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
{dots_r}
        }}"""
                )
            return "\n".join(blocks)

        loop_parts.append(f"    float {g_inits};")
        if bits == 2:
            cw_lds = "\n    ".join(
                f"uint4 cw{r} = load_u4_grp(w_exp + (size_t)({row_exprs[r]}) * k_words + (g << 2));"
                for r in range(rn)
            )
            c_exs = "\n        ".join(
                f"uint wv{r} = (v < 4u) ? ((v < 2u) ? cw{r}.x : cw{r}.y) : ((v < 6u) ? cw{r}.z : cw{r}.w); "
                f"uint c{r} = (v & 1u) ? (wv{r} >> 16) : (wv{r} & 0xFFFFu);"
                for r in range(rn)
            )
            dec_calls = "\n        ".join(
                f"decode_e8_16b_h4_grp(c{r}, SHIFT0, SHIFT1, w{r}a, w{r}b, sh{r});"
                for r in range(rn)
            )
            loop_parts.append(
                f"""    {cw_lds}
    uint xg = g << 6;
    #pragma clang loop unroll(disable)
    for (uint v = 0u; v < 8u; ++v) {{
        {c_exs}
        {decs_decl}
        {dec_calls}
{_dot_h4_tokens("xg + (v << 3)")}
    }}"""
            )
        else:
            p_lds = "\n        ".join(
                f"auto p{r} = w_exp + (size_t)({row_exprs[r]}) * k_words + ho; uint a{r} = p{r}[0], b{r} = p{r}[1], c{r}_w = p{r}[2];"
                for r in range(rn)
            )
            c_exs = "\n            ".join(
                f"uint rc{r} = (v == 0u) ? (a{r} & 0xFFFFFFu) : ((v == 1u) ? ((a{r} >> 24) | ((b{r} & 0xFFFFu) << 8)) : ((v == 2u) ? ((b{r} >> 16) | ((c{r}_w & 0xFFu) << 16)) : (c{r}_w >> 8)));"
                for r in range(rn)
            )
            dec_calls = "\n            ".join(
                f"decode_e8_24b_h4_grp(rc{r}, SHIFT0, SHIFT1, w{r}a, w{r}b, sh{r});"
                for r in range(rn)
            )
            loop_parts.append(
                f"""    uint go = g * 6u;
    #pragma clang loop unroll(disable)
    for (uint hi = 0u; hi < 2u; ++hi) {{
        uint ho = go + hi * 3u;
        {p_lds}
        uint xh = (g << 6) + (hi << 5);
        #pragma clang loop unroll(disable)
        for (uint v = 0u; v < 4u; ++v) {{
            {c_exs}
            {decs_decl}
            {dec_calls}
{_dot_h4_tokens("xh + (v << 3)")}
        }}
    }}"""
            )
        s_lds = "\n    ".join(
            f"float s{r} = float(sc_exp[(size_t)({row_exprs[r]}) * num_groups + g]);"
            for r in range(rn)
        )
        fmas = "\n    ".join(
            " ".join(f"a{r}_{m} = fma(g{r}_{m}, s{r}, a{r}_{m});" for r in range(rn))
            for m in range(b_count)
        )
        loop_parts.append(f"    {s_lds}\n    {fmas}")

    return (
        "\n".join(tok_lines)
        + "\n"
        + "\n".join(acc_lines)
        + "\nfor (uint g = lane_k; g < num_groups; g += K_LANES) {\n"
        + "\n".join(loop_parts)
        + "\n}\n"
        + "\n".join(epi_lines)
    )


def _build_sparse_grouped_source(
    b_tile: int,
    bits: int,
    k_lanes: int,
    symmetric: bool,
    use_explicit_lhs: bool,
    *,
    cl1152: bool = False,
    compand_mode: str = "none",
) -> tuple[str, list[str], str, str]:
    """Build zero-spill scalar-register MSL source for sparse grouped E8 dispatch."""
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    if b_tile < 1 or b_tile > 4:
        raise ValueError(f"Sparse grouped E8 kernel supports 1 <= b_tile <= 4, got {b_tile}")
    if cl1152 and bits != 2:
        raise ValueError(f"cl1152 layout is only supported for bits=2, got bits={bits}")

    rn = _sparse_grouped_rn(b_tile, cl1152=cl1152, compand_mode=compand_mode)
    subs_per_simd = 32 // k_lanes
    k_shift = int(math.log2(k_lanes))
    shift0 = E8_2B_WC1_C_SHIFT0 if compand_mode == "wc1_c" else _shift_base(bits, symmetric)
    shift1 = shift0 + 0.5

    if k_lanes == 32:
        red = " ".join(f"acc{r} = simd_sum(acc{r});" for r in range(rn))
    elif k_lanes == 1:
        red = ""
    else:
        steps: list[str] = []
        st = k_lanes >> 1
        while st >= 1:
            steps.append(" ".join(f"acc{r} += simd_shuffle_xor(acc{r}, {st});" for r in range(rn)))
            st >>= 1
        red = "\n        ".join(steps)

    tok_m1_expr = "lhs_indices[t_start]" if use_explicit_lhs else "t_start"

    if cl1152 and compand_mode == "wc1_c":
        w_ptr_setup = """
uint n_blk4 = (N + 3u) >> 2;
uint k_tiles = (num_groups + 15u) >> 4;
auto w_exp = cl_fused + (size_t)exp * ((size_t)n_blk4 * k_tiles * 288u);
auto rb_base = w_exp + (size_t)row_block * k_tiles * 288u;
"""
        m1_body = """
        uint t_idx = g >> 4;
        uint g_in_t = g & 15u;
        auto tb = rb_base + (size_t)t_idx * 288u;
        uint4 cw0 = load_u4_cl1152(tb + (       g_in_t) * 4u);
        uint4 cw1 = load_u4_cl1152(tb + (16u  + g_in_t) * 4u);
        uint4 cw2 = load_u4_cl1152(tb + (32u  + g_in_t) * 4u);
        uint4 cw3 = load_u4_cl1152(tb + (48u  + g_in_t) * 4u);
        uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
        half2 s01 = as_type<half2>(sc4.x);
        half2 s23 = as_type<half2>(sc4.y);
        float s0 = float(s01.x), s1 = float(s01.y), s2 = float(s23.x), s3 = float(s23.y);
        auto xg = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {
            uint p0 = cw0[widx], p1 = cw1[widx], p2 = cw2[widx], p3 = cw3[widx];
            {
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                ga0 += dot_e8_16b_wc1_c_cl1152(p0 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga1 += dot_e8_16b_wc1_c_cl1152(p1 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga2 += dot_e8_16b_wc1_c_cl1152(p2 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga3 += dot_e8_16b_wc1_c_cl1152(p3 & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }
            {
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                ga0 += dot_e8_16b_wc1_c_cl1152(p0 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga1 += dot_e8_16b_wc1_c_cl1152(p1 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga2 += dot_e8_16b_wc1_c_cl1152(p2 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
                ga3 += dot_e8_16b_wc1_c_cl1152(p3 >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);
            }
        }
        acc0 = fma(ga0, s0, acc0);
        acc1 = fma(ga1, s1, acc1);
        acc2 = fma(ga2, s2, acc2);
        acc3 = fma(ga3, s3, acc3);
"""
        input_names = ["x", "cl_fused", "lhs_indices", "tile_meta", "tile_count", "params"]
        header_src = _E8_CL1152_HEADER
        kname_mid = "cl1152_"
    elif cl1152:
        w_ptr_setup = """
uint n_blk4 = (N + 3u) >> 2;
uint k_tiles = (num_groups + 15u) >> 4;
auto w_exp = cl_fused + (size_t)exp * ((size_t)n_blk4 * k_tiles * 288u);
auto rb_base = w_exp + (size_t)row_block * k_tiles * 288u;
const float4 S0 = float4(1.0f, 0.25f, 0.0625f, 0.015625f);
const float4 S1 = float4(0.00390625f, 0.0009765625f, 0.000244140625f, 2.0f);
"""
        m1_body = """
        uint t_idx = g >> 4;
        uint g_in_t = g & 15u;
        auto tb = rb_base + (size_t)t_idx * 288u;
        uint4 cw0 = load_u4_cl1152(tb + (       g_in_t) * 4u);
        uint4 cw1 = load_u4_cl1152(tb + (16u  + g_in_t) * 4u);
        uint4 cw2 = load_u4_cl1152(tb + (32u  + g_in_t) * 4u);
        uint4 cw3 = load_u4_cl1152(tb + (48u  + g_in_t) * 4u);
        uint2 sc4 = load_u2_cl1152(tb + 256u + (g_in_t << 1));
        half2 s01 = as_type<half2>(sc4.x);
        half2 s23 = as_type<half2>(sc4.y);
        float s0 = float(s01.x), s1 = float(s01.y), s2 = float(s23.x), s3 = float(s23.y);
        auto xg = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {
            uint p0 = cw0[widx], p1 = cw1[widx], p2 = cw2[widx], p3 = cw3[widx];
            {
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                ga0 += dot_e8_16b_noshift(p0 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga1 += dot_e8_16b_noshift(p1 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga2 += dot_e8_16b_noshift(p2 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga3 += dot_e8_16b_noshift(p3 & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }
            {
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_cl1152(xv);
                float4 xv1 = load_x4_cl1152(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                ga0 += dot_e8_16b_noshift(p0 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga1 += dot_e8_16b_noshift(p1 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga2 += dot_e8_16b_noshift(p2 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
                ga3 += dot_e8_16b_noshift(p3 >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);
            }
        }
        acc0 = fma(ga0, s0, acc0);
        acc1 = fma(ga1, s1, acc1);
        acc2 = fma(ga2, s2, acc2);
        acc3 = fma(ga3, s3, acc3);
"""
        input_names = ["x", "cl_fused", "lhs_indices", "tile_meta", "tile_count", "params"]
        header_src = _E8_CL1152_HEADER
        kname_mid = "cl1152_"
    elif bits == 2 and compand_mode == "wc1_c":
        w_ptr_setup = """
uint k_words = K >> 4;
auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);
"""
        m1_row_exprs = ["row0"] + [f"min(row0 + {r}u, N - 1u)" for r in range(1, rn)]
        m1_cw_lds = "\n        ".join(
            f"uint4 cw{r} = load_u4_grp(w_exp + (size_t)({m1_row_exprs[r]}) * k_words + (g << 2));"
            for r in range(rn)
        )
        m1_ps = ", ".join(f"p{r} = cw{r}[widx]" for r in range(rn))
        m1_dlo = "\n                ".join(
            f"ga{r} += dot_e8_16b_wc1_c_grp(p{r} & 0xFFFFu, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);"
            for r in range(rn)
        )
        m1_dhi = "\n                ".join(
            f"ga{r} += dot_e8_16b_wc1_c_grp(p{r} >> 16, xv0, xv1, xs, SHIFT0, SHIFT1, C_B1);"
            for r in range(rn)
        )
        m1_fmas = "\n        ".join(
            f"acc{r} = fma(ga{r}, float(sc_exp[(size_t)({m1_row_exprs[r]}) * num_groups + g]), acc{r});"
            for r in range(rn)
        )
        m1_body = f"""
        {m1_cw_lds}
        auto xg = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint {m1_ps};
            {{
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_grp(xv);
                float4 xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                {m1_dlo}
            }}
            {{
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_grp(xv);
                float4 xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                {m1_dhi}
            }}
        }}
        {m1_fmas}
"""
        input_names = ["x", "codes", "scales", "lhs_indices", "tile_meta", "tile_count", "params"]
        header_src = _SPARSE_HEADER
        kname_mid = ""
    elif bits == 2:
        w_ptr_setup = """
uint k_words = K >> 4;
auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);
"""
        m1_row_exprs = ["row0"] + [f"min(row0 + {r}u, N - 1u)" for r in range(1, rn)]
        m1_cw_lds = "\n        ".join(
            f"uint4 cw{r} = load_u4_grp(w_exp + (size_t)({m1_row_exprs[r]}) * k_words + (g << 2));"
            for r in range(rn)
        )
        m1_ps = ", ".join(f"p{r} = cw{r}[widx]" for r in range(rn))
        m1_dlo = "\n                ".join(
            f"ga{r} += dot_e8_16b_noshift_grp(p{r} & 0xFFFFu, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);"
            for r in range(rn)
        )
        m1_dhi = "\n                ".join(
            f"ga{r} += dot_e8_16b_noshift_grp(p{r} >> 16, px0, px1, xv1.w, xs, SHIFT0, SHIFT1);"
            for r in range(rn)
        )
        m1_fmas = "\n        ".join(
            f"acc{r} = fma(ga{r}, float(sc_exp[(size_t)({m1_row_exprs[r]}) * num_groups + g]), acc{r});"
            for r in range(rn)
        )
        m1_body = f"""
        const float4 S0 = float4(1.0f, 0.25f, 0.0625f, 0.015625f);
        const float4 S1 = float4(0.00390625f, 0.0009765625f, 0.000244140625f, 2.0f);
        {m1_cw_lds}
        auto xg = x_ptr + (size_t)g * 64u;
        #pragma unroll
        for (uint widx = 0u; widx < 4u; ++widx) {{
            uint {m1_ps};
            {{
                auto xv = xg + (widx << 4);
                float4 xv0 = load_x4_grp(xv);
                float4 xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                {m1_dlo}
            }}
            {{
                auto xv = xg + (widx << 4) + 8u;
                float4 xv0 = load_x4_grp(xv);
                float4 xv1 = load_x4_grp(xv + 4u);
                float xs = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float4 px0 = xv0 * S0, px1 = xv1 * S1;
                {m1_dhi}
            }}
        }}
        {m1_fmas}
"""
        input_names = ["x", "codes", "scales", "lhs_indices", "tile_meta", "tile_count", "params"]
        header_src = _SPARSE_HEADER
        kname_mid = ""
    else:
        w_ptr_setup = """
uint k_words = (K >> 5) * 3u;
auto w_exp = codes + (size_t)exp * ((size_t)N * k_words);
auto sc_exp = scales + (size_t)exp * ((size_t)N * num_groups);
"""
        m1_row_exprs = ["row0"] + [f"min(row0 + {r}u, N - 1u)" for r in range(1, rn)]
        m1_ptrs = "\n            ".join(
            f"auto p{r} = w_exp + (size_t)({m1_row_exprs[r]}) * k_words + ho;"
            for r in range(rn)
        )
        m1_abc = "\n            ".join(
            f"uint a{r} = p{r}[0], b{r} = p{r}[1], c{r}_w = p{r}[2];"
            for r in range(rn)
        )
        m1_rcs = "\n                ".join(
            f"uint rc{r} = (v == 0u) ? (a{r} & 0xFFFFFFu) : ((v == 1u) ? ((a{r} >> 24) | ((b{r} & 0xFFFFu) << 8)) : ((v == 2u) ? ((b{r} >> 16) | ((c{r}_w & 0xFFu) << 16)) : (c{r}_w >> 8)));"
            for r in range(rn)
        )
        m1_dots = "\n                ".join(
            f"ga{r} += dot_e8_24b_noshift_grp(rc{r}, px0, px1, x7, xs, SHIFT0, SHIFT1);"
            for r in range(rn)
        )
        m1_fmas = "\n        ".join(
            f"acc{r} = fma(ga{r}, float(sc_exp[(size_t)({m1_row_exprs[r]}) * num_groups + g]), acc{r});"
            for r in range(rn)
        )
        m1_body = f"""
        uint go = g * 6u;
        auto xg = x_ptr + (size_t)g * 64u;
        #pragma clang loop unroll(disable)
        for (uint hi = 0u; hi < 2u; ++hi) {{
            uint ho = go + hi * 3u;
            {m1_ptrs}
            {m1_abc}
            auto xh = xg + (hi << 5);
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) {{
                auto xv = xh + (v << 3);
                float4 px0 = load_x4_grp(xv);
                float4 px1 = load_x4_grp(xv + 4u);
                float xs = ((px0.x + px0.y) + (px0.z + px0.w)) + ((px1.x + px1.y) + (px1.z + px1.w));
                float x7 = px1.w;
                px0 *= float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
                px1 *= float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-20f);
                {m1_rcs}
                {m1_dots}
            }}
        }}
        {m1_fmas}
"""
        input_names = ["x", "codes", "scales", "lhs_indices", "tile_meta", "tile_count", "params"]
        header_src = _SPARSE_HEADER
        kname_mid = ""

    merge_m1_into_bn = (b_tile > 2) and (not cl1152) and (compand_mode == "none")
    compact_h4_m1 = (b_tile == 2) and (not cl1152) and (compand_mode == "none")
    if b_tile == 1:
        multi_section = ""
    elif b_tile == 2:
        multi_section = _emit_sparse_multi_token_block(
            2,
            cl1152=cl1152,
            bits=bits,
            compand_mode=compand_mode,
            use_explicit_lhs=use_explicit_lhs,
            red=red,
            exact_len=True,
            rn=rn,
        )
    else:
        b2_fast = _emit_sparse_multi_token_block(
            2,
            cl1152=cl1152,
            bits=bits,
            compand_mode=compand_mode,
            use_explicit_lhs=use_explicit_lhs,
            red=red,
            exact_len=True,
            rn=rn,
        )
        bn_full = _emit_sparse_multi_token_block(
            b_tile,
            cl1152=cl1152,
            bits=bits,
            compand_mode=compand_mode,
            use_explicit_lhs=use_explicit_lhs,
            red=red,
            exact_len=False,
            rn=rn,
            guard_m1=merge_m1_into_bn,
        )
        multi_section = f"if (t_len == 2u) {{\n{b2_fast}\n    return;\n}}\n{bn_full}"

    m1_acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(rn))
    m1_ga_decl = ", ".join(f"ga{r} = 0.0f" for r in range(rn))
    m1_stores = "\n".join(
        ["        y_ptr[row0] = static_cast<T>(acc0);"]
        + [f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});" for r in range(1, rn)]
    )
    if merge_m1_into_bn:
        m1_section = ""
    elif compact_h4_m1:
        m1_h4 = _emit_sparse_multi_token_block(
            1,
            cl1152=False,
            bits=bits,
            compand_mode="none",
            use_explicit_lhs=use_explicit_lhs,
            red=red,
            exact_len=True,
            rn=rn,
        )
        m1_section = f"if (t_len == 1u) {{\n{m1_h4}\n    return;\n}}\n"
    else:
        m1_section = f"""if (t_len == 1u) {{
    uint tok = {tok_m1_expr};
    auto x_ptr = x + (size_t)tok * K;
    float {m1_acc_decl};
    for (uint g = lane_k; g < num_groups; g += K_LANES) {{
        float {m1_ga_decl};
        {m1_body}
    }}
    {red}
    if (lane_k == 0u) {{
        device T* y_ptr = out + (size_t)t_start * N;
{m1_stores}
    }}
    return;
}}
"""

    src = f"""
constexpr uint K_LANES = {k_lanes}u;
constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
constexpr uint RN = {rn}u;
constexpr float SHIFT0 = {shift0:.8f}f;
constexpr float SHIFT1 = {shift1:.8f}f;
constexpr float C_B1 = {E8_2B_WC1_C_CB1:.8f}f;
(void)C_B1;

uint N = params[0];
uint K = params[1];
uint tile_idx = threadgroup_position_in_grid.y;
if (tile_idx >= tile_count[0]) return;

uint ti = tile_idx * 3u;
uint exp = tile_meta[ti + 0u];
uint t_start = tile_meta[ti + 1u];
uint t_len = tile_meta[ti + 2u];
if (t_len == 0u) return;

uint tid = thread_position_in_threadgroup.x;
uint simd_id = tid >> 5;
uint lane = thread_index_in_simdgroup;
uint lane_k = lane & (K_LANES - 1u);
uint sub_in_simd = lane >> {k_shift}u;

uint row_block = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
uint row0 = row_block * RN;
if (row0 >= N) return;

uint num_groups = K >> 6;
{w_ptr_setup}

{m1_section}{multi_section}
"""
    sym_tag = "sym" if symmetric else "raw"
    cmp_suffix = "" if compand_mode == "none" else f"_{compand_mode}"
    kname = f"e8_grp_reg_{kname_mid}bt{b_tile}_rn{rn}_b{bits}_kl{k_lanes}_{sym_tag}_lhs{int(use_explicit_lhs)}{cmp_suffix}"
    return src, input_names, header_src, kname


def _get_sparse_grouped_kernel(
    b_tile: int,
    bits: int,
    k_lanes: int,
    symmetric: bool,
    use_explicit_lhs: bool,
    *,
    cl1152: bool = False,
    compand_mode: str = "none",
) -> Any:
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    key = (b_tile, bits, k_lanes, symmetric, use_explicit_lhs, cl1152, compand_mode)
    kern = _SPARSE_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern
    src, input_names, header_src, kname = _build_sparse_grouped_source(
        b_tile,
        bits,
        k_lanes,
        symmetric,
        use_explicit_lhs,
        cl1152=cl1152,
        compand_mode=compand_mode,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=header_src,
        ensure_row_contiguous=True,
    )
    _SPARSE_KERNEL_CACHE[key] = kern
    return kern


def resolve_e8_grouped_backend(backend: str, dtype: mx.Dtype) -> str:
    """Resolve ``backend in {'auto', 'nax', 'simdgroup'}`` to ``'nax'`` or ``'simdgroup'``."""
    if backend == "simdgroup":
        return "simdgroup"
    if backend == "nax":
        if not _is_metal4_bf16_supported():
            raise RuntimeError(
                "backend='nax' requested, but Metal 4 MPP BF16 is not supported on this host."
            )
        return "nax"
    if backend == "auto":
        if (
            _is_apple10_nax()
            and _is_metal4_bf16_supported()
            and dtype in (mx.bfloat16, mx.float16)
        ):
            return "nax"
        return "simdgroup"
    raise ValueError(
        f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
    )


def _should_e8_direct_bypass(
    *,
    e_dim: int,
    m_tasks: int,
    b_tile: int | None,
    backend: str,
) -> bool:
    """Return True when sparse MoE dispatch should bypass sorting, tile-building, and grouped kernels.

    Direct pure-register decode (`gather_qmm_e8` / `gather_qmm_e8_cl1152`) eliminates
    2x `mx.argsort` + `e8_build_sorted_tiles` + `inv_order` gather overhead and avoids
    sparse-grouped tile overhead whenever `avg_per_exp < 2.0` (`fs-n7gy`).
    """
    if b_tile is not None or backend != "auto":
        return False
    if e_dim <= 1:
        return False
    return (float(m_tasks) / float(e_dim)) < DEFAULT_E8_DIRECT_BYPASS_MAX_AVG


def _select_e8_grouped_tile_mode(
    *,
    avg_per_exp: float,
    b_tile: int | None,
    eff_backend: str,
) -> tuple[str, int]:
    """Resolve grouped MoE dispatch ``(mode, eff_bt)`` across sparse, NAX, and simdgroup."""
    if b_tile is not None:
        if b_tile <= 4:
            return "sparse", int(b_tile)
        if b_tile <= 16:
            return "mma", 16
        if b_tile <= 32 or eff_backend != "nax":
            return "mma", 32
        if b_tile <= 64:
            return "mma", 64
        return "mma", 128
    if eff_backend != "nax":
        if avg_per_exp < DEFAULT_E8_SIMDGROUP_MMA_MIN_AVG:
            return "sparse", 2
        if avg_per_exp < 28.0:
            return "mma", 16
        return "mma", 32
    if avg_per_exp < 2.0:
        return "sparse", 4
    if avg_per_exp < 28.0:
        return "mma", 16
    if avg_per_exp < 56.0:
        return "mma", 32
    if avg_per_exp < 112.0:
        return "mma", 64
    return "mma", 128


def gather_qmm_e8_grouped(
    x_rot: mx.array,
    codes: mx.array,
    scales: mx.array,
    lhs_indices: mx.array | None,
    rhs_indices: mx.array,
    *,
    bits: int = 3,
    symmetric: bool = True,
    compand_mode: str = "none",
    sorted_indices: bool = True,
    b_tile: int | None = None,
    backend: str = "auto",
) -> mx.array:
    """Grouped-expert tiled Conway-Sloane algebraic ``E_8`` quantized matmul (zero host sync).

    Uses direct zero-SRAM pure-register bypass (``gather_qmm_e8``, zero ``mx.argsort`` or
    tile-builder overhead) when ``avg_per_exp < 2.0`` (``backend='auto'``, ``b_tile=None``),
    zero-spill scalar-register sparse grouped ``B_tile=2`` on Apple9 / ``simdgroup`` for
    ``avg_per_exp < 5.0``, Apple10 NAX Metal 4 zero-``tg_x`` ``MPP::matmul2d`` / scalar-register
    ``NAXTile`` (``BK=64 == E8_GROUP_SIZE``, bank-padded ``Ws[BN x 72]``) when available on M5+,
    and ``simdgroup_matrix<float, 8, 8>`` fallback on Apple9 / FP32 (``avg_per_exp >= 5.0``).
    """
    e_dim, n_dim, k_dim = _infer_e8_k_dim(codes, bits)
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if int(x_2d.shape[0]) == m_tasks:
            lhs_flat: mx.array | None = None
        elif rhs_indices.ndim == 2 and int(x_2d.shape[0]) == int(rhs_indices.shape[0]):
            lhs_flat = _get_lhs_repeat(int(rhs_indices.shape[0]), int(rhs_indices.shape[1]))
        elif int(x_2d.shape[0]) == 1:
            lhs_flat = _get_lhs_repeat(1, m_tasks)
        else:
            raise ValueError(
                f"Ambiguous lhs_indices=None for x_rot.shape={x_rot.shape} and rhs_indices.shape={rhs_indices.shape}"
            )
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        out_flat = _gather_qmm_e8_cpu(
            x_2d,
            codes,
            scales,
            lhs_flat,
            rhs_flat,
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    eff_backend = resolve_e8_grouped_backend(backend, x_2d.dtype)

    if e_dim == 1 and lhs_flat is None and b_tile is None and eff_backend == "nax":
        # Dense E=1 on Apple10 NAX: bypass argsorts and e8_build_sorted_tiles completely,
        # keep M=1 QMV exact, and pass 3D (1, N, *) weights directly without [0] slicing.
        if m_tasks == 1:
            out_flat = gather_qmm_e8(
                x_2d,
                codes,
                scales,
                _get_dummy_u32(),
                bits=bits,
                symmetric=symmetric,
                compand_mode=compand_mode,
                lhs_indices=_get_dummy_u32(),
            )
        else:
            out_flat = _run_e8_nax_dense(
                x_2d,
                [codes, scales],
                n_dim=n_dim,
                k_dim=k_dim,
                bits=bits,
                symmetric=symmetric,
                cl1152=False,
                compand_mode=compand_mode,
            )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    if _should_e8_direct_bypass(
        e_dim=e_dim, m_tasks=m_tasks, b_tile=b_tile, backend=backend
    ):
        # Sparse MoE dispatch (`avg_per_exp < 2.0`, e.g. B=8..63 on E=256 / B=8..31 on E=128):
        # bypass mx.argsort pairs, tile-builder, and grouped kernels completely (`fs-n7gy`).
        out_flat = gather_qmm_e8(
            x_2d,
            codes,
            scales,
            rhs_flat,
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
            lhs_indices=lhs_flat if lhs_flat is not None else _get_lhs_repeat(m_tasks, 1),
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    inv_order: mx.array | None = None
    if not sorted_indices:
        order = mx.argsort(rhs_flat)
        rhs_flat = rhs_flat[order].astype(mx.uint32)
        if lhs_flat is None:
            lhs_flat = order.astype(mx.uint32)
        else:
            lhs_flat = lhs_flat[order].astype(mx.uint32)
        inv_order = mx.argsort(order).astype(mx.uint32)

    use_explicit_lhs = lhs_flat is not None
    lhs_in = lhs_flat if use_explicit_lhs else _get_dummy_u32()
    avg_per_exp = float(m_tasks) / float(max(e_dim, 1))

    mode, eff_bt = _select_e8_grouped_tile_mode(
        avg_per_exp=avg_per_exp,
        b_tile=b_tile,
        eff_backend=eff_backend,
    )

    tile_meta, tile_count, max_tiles = e8_build_sorted_tiles(
        rhs_flat, num_experts=e_dim, b_tile=eff_bt
    )
    params = _get_u32_params(n_dim, k_dim, m_tasks)

    if mode == "sparse":
        k_lanes = _select_k_lanes(k_dim)
        subs_per_simd = 32 // k_lanes
        rn = _sparse_grouped_rn(eff_bt, cl1152=False, compand_mode=compand_mode)
        rows_per_tg = 4 * subs_per_simd * rn
        n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
        kern = _get_sparse_grouped_kernel(
            eff_bt,
            bits,
            k_lanes,
            symmetric,
            use_explicit_lhs,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, codes, scales, lhs_in, tile_meta, tile_count, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    elif eff_backend == "nax":
        plan = _select_e8_nax_grouped_plan(eff_bt)
        threads = plan.num_sgs * 32
        n_tgs = (n_dim + plan.bn - 1) // plan.bn
        kern = _get_nax_grouped_kernel(
            plan.bm,
            plan.bn,
            bits,
            symmetric,
            x_2d.dtype,
            use_explicit_lhs,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, codes, scales, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * threads, max_tiles, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    else:
        bn = 64
        n_tgs = (n_dim + bn - 1) // bn
        kern = _get_mma_grouped_kernel(
            eff_bt,
            bn,
            bits,
            symmetric,
            x_2d.dtype,
            use_explicit_lhs,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, codes, scales, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )

    if inv_order is not None:
        out_flat = out_flat[inv_order]
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


def gather_qmm_e8_cl1152_grouped(
    x_rot: mx.array,
    cl_fused: mx.array,
    lhs_indices: mx.array | None,
    rhs_indices: mx.array,
    *,
    n_dim: int,
    symmetric: bool = True,
    compand_mode: str = "none",
    sorted_indices: bool = True,
    b_tile: int | None = None,
    backend: str = "auto",
) -> mx.array:
    """Zero-unpack grouped-expert tiled ``cl_r4k1024`` inline-scale E8-2b matmul.

    Reads directly from packed ``cl1152`` tiles across all grouped backends (direct decode
    bypass with zero ``mx.argsort`` overhead when ``avg_per_exp < 2.0``, zero-spill
    scalar-register sparse grouped ``B_tile=2`` on Apple9 / ``simdgroup`` for
    ``avg_per_exp < 5.0``, Apple10 NAX ``MPP::matmul2d`` / ``NAXTile``, and
    ``simdgroup_matrix`` fallback) without allocating unpacked ``(codes, scales)`` tensors.
    Falls back cleanly on CPU.
    """
    _validate_e8_compand_mode(compand_mode, bits=2, symmetric=symmetric)
    if cl_fused.ndim != 3:
        raise ValueError(f"Expected 3D cl1152 tensor, got shape {cl_fused.shape}")
    e_dim = int(cl_fused.shape[0])
    k_dim = int(x_rot.shape[-1])
    if n_dim <= 0 or k_dim <= 0 or k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid n_dim={n_dim}, k_dim={k_dim}; k_dim must be a positive multiple of {E8_GROUP_SIZE}"
        )
    num_groups = k_dim // E8_GROUP_SIZE
    exp_n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    exp_k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    exp_last = exp_k_tiles * E8_CL1152_WORDS_PER_TILE
    if int(cl_fused.shape[1]) != exp_n_blk4 or int(cl_fused.shape[2]) != exp_last:
        raise ValueError(
            f"cl1152 shape {cl_fused.shape} mismatches n_dim={n_dim}, k_dim={k_dim} "
            f"(expected (*, {exp_n_blk4}, {exp_last}))"
        )

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if int(x_2d.shape[0]) == m_tasks:
            lhs_flat: mx.array | None = None
        elif rhs_indices.ndim == 2 and int(x_2d.shape[0]) == int(rhs_indices.shape[0]):
            lhs_flat = _get_lhs_repeat(int(rhs_indices.shape[0]), int(rhs_indices.shape[1]))
        elif int(x_2d.shape[0]) == 1:
            lhs_flat = _get_lhs_repeat(1, m_tasks)
        else:
            raise ValueError(
                f"Ambiguous lhs_indices=None for x_rot.shape={x_rot.shape} and rhs_indices.shape={rhs_indices.shape}"
            )
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        out_flat = _gather_qmm_e8_cl1152_cpu(
            x_2d,
            cl_fused,
            lhs_flat,
            rhs_flat,
            n_dim=n_dim,
            k_dim=k_dim,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    eff_backend = resolve_e8_grouped_backend(backend, x_2d.dtype)

    if e_dim == 1 and lhs_flat is None and b_tile is None and eff_backend == "nax":
        if m_tasks == 1:
            out_flat = gather_qmm_e8_cl1152(
                x_2d,
                cl_fused,
                _get_dummy_u32(),
                n_dim=n_dim,
                symmetric=symmetric,
                compand_mode=compand_mode,
                lhs_indices=_get_dummy_u32(),
            )
        else:
            out_flat = _run_e8_nax_dense(
                x_2d,
                [cl_fused],
                n_dim=n_dim,
                k_dim=k_dim,
                bits=2,
                symmetric=symmetric,
                cl1152=True,
                compand_mode=compand_mode,
            )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    if _should_e8_direct_bypass(
        e_dim=e_dim, m_tasks=m_tasks, b_tile=b_tile, backend=backend
    ):
        out_flat = gather_qmm_e8_cl1152(
            x_2d,
            cl_fused,
            rhs_flat,
            n_dim=n_dim,
            symmetric=symmetric,
            compand_mode=compand_mode,
            lhs_indices=lhs_flat if lhs_flat is not None else _get_lhs_repeat(m_tasks, 1),
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    inv_order: mx.array | None = None
    if not sorted_indices:
        order = mx.argsort(rhs_flat)
        rhs_flat = rhs_flat[order].astype(mx.uint32)
        if lhs_flat is None:
            lhs_flat = order.astype(mx.uint32)
        else:
            lhs_flat = lhs_flat[order].astype(mx.uint32)
        inv_order = mx.argsort(order).astype(mx.uint32)

    use_explicit_lhs = lhs_flat is not None
    lhs_in = lhs_flat if use_explicit_lhs else _get_dummy_u32()
    avg_per_exp = float(m_tasks) / float(max(e_dim, 1))

    mode, eff_bt = _select_e8_grouped_tile_mode(
        avg_per_exp=avg_per_exp,
        b_tile=b_tile,
        eff_backend=eff_backend,
    )

    tile_meta, tile_count, max_tiles = e8_build_sorted_tiles(
        rhs_flat, num_experts=e_dim, b_tile=eff_bt
    )
    params = _get_u32_params(n_dim, k_dim, m_tasks)

    if mode == "sparse":
        k_lanes = _select_k_lanes(k_dim)
        subs_per_simd = 32 // k_lanes
        rn = _sparse_grouped_rn(eff_bt, cl1152=True, compand_mode=compand_mode)
        rows_per_tg = 4 * subs_per_simd * rn
        n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
        kern = _get_sparse_grouped_kernel(
            eff_bt,
            2,
            k_lanes,
            symmetric,
            use_explicit_lhs,
            cl1152=True,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, cl_fused, lhs_in, tile_meta, tile_count, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    elif eff_backend == "nax":
        plan = _select_e8_nax_grouped_plan(eff_bt)
        threads = plan.num_sgs * 32
        n_tgs = (n_dim + plan.bn - 1) // plan.bn
        kern = _get_nax_grouped_kernel(
            plan.bm,
            plan.bn,
            2,
            symmetric,
            x_2d.dtype,
            use_explicit_lhs,
            cl1152=True,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, cl_fused, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * threads, max_tiles, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    else:
        bn = 64
        n_tgs = (n_dim + bn - 1) // bn
        kern = _get_mma_grouped_kernel(
            eff_bt,
            bn,
            2,
            symmetric,
            x_2d.dtype,
            use_explicit_lhs,
            cl1152=True,
            compand_mode=compand_mode,
        )
        (out_flat,) = kern(
            inputs=[x_2d, cl_fused, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )

    if inv_order is not None:
        out_flat = out_flat[inv_order]
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


def _infer_e8_dense_shape(
    codes: mx.array, scales: mx.array, bits: int
) -> tuple[int, int]:
    """Validate 2D ``(N, K_words)`` or 3D ``(1, N, K_words)`` dense E8 weights without slicing."""
    if codes.ndim == 3:
        e_dim, n_dim, k_dim = _infer_e8_k_dim(codes, bits)
        if e_dim != 1:
            raise ValueError(f"qmm_e8 expects E=1 or 2D codes, got shape {codes.shape}")
    elif codes.ndim == 2:
        n_dim, k_words = int(codes.shape[0]), int(codes.shape[1])
        if bits == 2:
            k_dim = k_words * 16
        elif bits == 3:
            if k_words % 3 != 0:
                raise ValueError(f"For bits=3, k_words={k_words} must be divisible by 3")
            k_dim = (k_words // 3) * 32
        else:
            raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
        if k_dim % E8_GROUP_SIZE != 0:
            raise ValueError(f"K={k_dim} must be divisible by {E8_GROUP_SIZE}")
    else:
        raise ValueError(f"Expected 2D or 3D (E=1) codes, got shape {codes.shape}")

    num_groups = k_dim // E8_GROUP_SIZE
    sc_shape = tuple(int(d) for d in scales.shape)
    if sc_shape not in ((n_dim, num_groups), (1, n_dim, num_groups)):
        raise ValueError(
            f"scales shape {scales.shape} mismatches codes shape {codes.shape} "
            f"(expected {(n_dim, num_groups)} or {(1, n_dim, num_groups)})"
        )
    return n_dim, k_dim


def qmm_e8(
    x_rot: mx.array,
    codes: mx.array,
    scales: mx.array,
    *,
    bits: int = 3,
    symmetric: bool = True,
    compand_mode: str = "none",
    backend: str = "auto",
) -> mx.array:
    """Dense (``E == 1``) Conway-Sloane algebraic ``E_8`` quantized matmul.

    Accepts 2D ``(N, K_words)`` or 3D ``(1, N, K_words)`` weights directly without ``[0]``
    slicing (avoiding ``ensure_row_contiguous`` DRAM copies). Preserves exact zero-SRAM
    ``M == 1`` QMV decode via `gather_qmm_e8`, uses zero-``tg_x`` Apple10 NAX Arm 1
    (``M <= 32``) & scalar-register ``NAXTile`` Arm 2 (``M >= 33``) without
    ``e8_build_sorted_tiles`` on M5+, and falls back cleanly on Apple9 / FP32 / CPU.
    """
    _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
    n_dim, k_dim = _infer_e8_dense_shape(codes, scales, bits)
    if int(x_rot.shape[-1]) != k_dim:
        raise ValueError(f"x_rot last dim ({x_rot.shape[-1]}) != K ({k_dim})")
    out_prefix = x_rot.shape[:-1]
    m_rows = int(x_rot.size) // k_dim if k_dim > 0 else 0
    if m_rows == 0:
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        return mx.zeros((*out_prefix, n_dim), dtype=x_rot.dtype)

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(m_rows, k_dim)
    if not _metal_active():
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        c3 = codes if codes.ndim == 3 else codes.reshape(1, n_dim, int(codes.shape[-1]))
        s3 = scales if scales.ndim == 3 else scales.reshape(1, n_dim, int(scales.shape[-1]))
        out_2d = _gather_qmm_e8_cpu(
            x_2d,
            c3,
            s3,
            None,
            _get_zeros_u32(m_rows),
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    if m_rows == 1:
        c3 = codes if codes.ndim == 3 else codes.reshape(1, n_dim, int(codes.shape[-1]))
        s3 = scales if scales.ndim == 3 else scales.reshape(1, n_dim, int(scales.shape[-1]))
        out_2d = gather_qmm_e8(
            x_2d,
            c3,
            s3,
            _get_dummy_u32(),
            bits=bits,
            symmetric=symmetric,
            compand_mode=compand_mode,
            lhs_indices=_get_dummy_u32(),
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    eff_backend = resolve_e8_grouped_backend(backend, x_2d.dtype)
    if eff_backend == "nax":
        out_2d = _run_e8_nax_dense(
            x_2d,
            [codes, scales],
            n_dim=n_dim,
            k_dim=k_dim,
            bits=bits,
            symmetric=symmetric,
            cl1152=False,
            compand_mode=compand_mode,
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    c3 = codes if codes.ndim == 3 else codes.reshape(1, n_dim, int(codes.shape[-1]))
    s3 = scales if scales.ndim == 3 else scales.reshape(1, n_dim, int(scales.shape[-1]))
    out_2d = gather_qmm_e8_grouped(
        x_2d,
        c3,
        s3,
        None,
        _get_zeros_u32(m_rows),
        bits=bits,
        symmetric=symmetric,
        compand_mode=compand_mode,
        sorted_indices=True,
        backend="simdgroup",
    )
    return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)


def qmm_e8_cl1152(
    x_rot: mx.array,
    cl_fused: mx.array,
    *,
    n_dim: int,
    symmetric: bool = True,
    compand_mode: str = "none",
    backend: str = "auto",
) -> mx.array:
    """Dense (``E == 1``) zero-unpack ``cl_r4k1024`` inline-scale E8-2b quantized matmul."""
    _validate_e8_compand_mode(compand_mode, bits=2, symmetric=symmetric)
    k_dim = int(x_rot.shape[-1])
    if n_dim <= 0 or k_dim <= 0 or k_dim % E8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid n_dim={n_dim}, k_dim={k_dim}; k_dim must be a positive multiple of {E8_GROUP_SIZE}"
        )
    num_groups = k_dim // E8_GROUP_SIZE
    exp_n_blk4 = (n_dim + E8_CL1152_TILE_ROWS - 1) // E8_CL1152_TILE_ROWS
    exp_k_tiles = (num_groups + E8_CL1152_TILE_GROUPS - 1) // E8_CL1152_TILE_GROUPS
    exp_last = exp_k_tiles * E8_CL1152_WORDS_PER_TILE
    if cl_fused.ndim == 3:
        if int(cl_fused.shape[0]) != 1:
            raise ValueError(f"qmm_e8_cl1152 expects E=1 or 2D cl1152, got {cl_fused.shape}")
        got_blk, got_last = int(cl_fused.shape[1]), int(cl_fused.shape[2])
    elif cl_fused.ndim == 2:
        got_blk, got_last = int(cl_fused.shape[0]), int(cl_fused.shape[1])
    else:
        raise ValueError(f"Expected 2D or 3D (E=1) cl1152 tensor, got {cl_fused.shape}")
    if got_blk != exp_n_blk4 or got_last != exp_last:
        raise ValueError(
            f"cl1152 shape {cl_fused.shape} mismatches n_dim={n_dim}, k_dim={k_dim} "
            f"(expected (*, {exp_n_blk4}, {exp_last}))"
        )

    out_prefix = x_rot.shape[:-1]
    m_rows = int(x_rot.size) // k_dim
    if m_rows == 0:
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        return mx.zeros((*out_prefix, n_dim), dtype=x_rot.dtype)

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(m_rows, k_dim)
    if not _metal_active():
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        cl3 = cl_fused if cl_fused.ndim == 3 else cl_fused.reshape(1, exp_n_blk4, exp_last)
        out_2d = _gather_qmm_e8_cl1152_cpu(
            x_2d,
            cl3,
            None,
            _get_zeros_u32(m_rows),
            n_dim=n_dim,
            k_dim=k_dim,
            symmetric=symmetric,
            compand_mode=compand_mode,
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    if m_rows == 1:
        cl3 = cl_fused if cl_fused.ndim == 3 else cl_fused.reshape(1, exp_n_blk4, exp_last)
        out_2d = gather_qmm_e8_cl1152(
            x_2d,
            cl3,
            _get_dummy_u32(),
            n_dim=n_dim,
            symmetric=symmetric,
            compand_mode=compand_mode,
            lhs_indices=_get_dummy_u32(),
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    eff_backend = resolve_e8_grouped_backend(backend, x_2d.dtype)
    if eff_backend == "nax":
        out_2d = _run_e8_nax_dense(
            x_2d,
            [cl_fused],
            n_dim=n_dim,
            k_dim=k_dim,
            bits=2,
            symmetric=symmetric,
            cl1152=True,
            compand_mode=compand_mode,
        )
        return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)

    cl3 = cl_fused if cl_fused.ndim == 3 else cl_fused.reshape(1, exp_n_blk4, exp_last)
    out_2d = gather_qmm_e8_cl1152_grouped(
        x_2d,
        cl3,
        None,
        _get_zeros_u32(m_rows),
        n_dim=n_dim,
        symmetric=symmetric,
        compand_mode=compand_mode,
        sorted_indices=True,
        backend="simdgroup",
    )
    return out_2d if x_rot.ndim == 2 else out_2d.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 7. Fused Zero-SRAM `FWHT64(SiLU(gate) * up)` Kernel (`fused_swiglu_fwht64`)
# ---------------------------------------------------------------------------

_SWIGLU_FWHT_KERNELS: dict[tuple[str, str, bool], Any] = {}


def _get_swiglu_fwht64_kernel(
    in_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    fused_input: bool,
) -> Any:
    key = (_dtype_tag(in_dtype), _dtype_tag(out_dtype), fused_input)
    kern = _SWIGLU_FWHT_KERNELS.get(key)
    if kern is not None:
        return kern

    in_t = _metal_type_name(in_dtype)
    out_t = _metal_type_name(out_dtype)

    if fused_input:
        ptr_setup = f"""
const device {in_t}* gp = gate_up + (size_t)row * (2u * I) + col_blk * 64u;
const device {in_t}* up = gp + I;
"""
        input_names = ["gate_up", "params"]
        kname = f"e8_fused_swiglu_fwht64_gu_{key[0]}_{key[1]}"
    else:
        ptr_setup = f"""
const device {in_t}* gp = gate + (size_t)row * I + col_blk * 64u;
const device {in_t}* up = up_in + (size_t)row * I + col_blk * 64u;
"""
        input_names = ["gate", "up_in", "params"]
        kname = f"e8_fused_swiglu_fwht64_split_{key[0]}_{key[1]}"

    if in_dtype in (mx.float16, mx.bfloat16):
        load_pair = f"""
uint g_pair = reinterpret_cast<const device uint*>(gp)[lane];
uint u_pair = reinterpret_cast<const device uint*>(up)[lane];
const thread {in_t}* gv = reinterpret_cast<const thread {in_t}*>(&g_pair);
const thread {in_t}* uv = reinterpret_cast<const thread {in_t}*>(&u_pair);
float g0 = float(gv[0]), g1 = float(gv[1]);
float u0 = float(uv[0]), u1 = float(uv[1]);
"""
    else:
        load_pair = """
float2 gv = reinterpret_cast<const device float2*>(gp)[lane];
float2 uv = reinterpret_cast<const device float2*>(up)[lane];
float g0 = gv.x, g1 = gv.y;
float u0 = uv.x, u1 = uv.y;
"""

    src = f"""
uint n_rows = params[0];
uint I = params[1];
uint blks_per_row = I >> 6;
uint total_blks = n_rows * blks_per_row;

uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (blk >= total_blks) return;

uint row = blk / blks_per_row;
uint col_blk = blk - row * blks_per_row;
uint lane = thread_index_in_simdgroup;
{ptr_setup}
{load_pair}

float a = (g0 / (1.0f + metal::exp(-g0))) * u0;
float b = (g1 / (1.0f + metal::exp(-g1))) * u1;

float a0 = a + b;
float b0 = a - b;
a = a0;
b = b0;

a = fwht_step(a, 1, lane);  b = fwht_step(b, 1, lane);
a = fwht_step(a, 2, lane);  b = fwht_step(b, 2, lane);
a = fwht_step(a, 4, lane);  b = fwht_step(b, 4, lane);
a = fwht_step(a, 8, lane);  b = fwht_step(b, 8, lane);
a = fwht_step(a, 16, lane); b = fwht_step(b, 16, lane);

device {out_t}* op = out + (size_t)row * I + col_blk * 64u;
op[2u * lane]      = {out_t}(a * 0.125f);
op[2u * lane + 1u] = {out_t}(b * 0.125f);
"""
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )
    _SWIGLU_FWHT_KERNELS[key] = kern
    return kern


def _fused_swiglu_fwht64_cpu(
    gate: mx.array, up: mx.array, out_dtype: mx.Dtype
) -> mx.array:
    g32 = gate.astype(mx.float32)  # guard: allow-fp32
    u32 = up.astype(mx.float32)  # guard: allow-fp32
    h32 = (g32 * mx.sigmoid(g32)) * u32
    return _fwht64_cpu(h32, out_dtype)


def fused_swiglu_fwht64(
    gate_up_or_gate: mx.array,
    up: mx.array | None = None,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Compute ``FWHT64(SiLU(gate) * up)`` in a single zero-SRAM in-register kernel.

    Accepts either:
      - ``fused_swiglu_fwht64(gate_up)`` with shape ``(..., 2 * I)`` where ``I % 64 == 0``, or
      - ``fused_swiglu_fwht64(gate, up)`` with matching shapes ``(..., I)`` where ``I % 64 == 0``.
    """
    out_dt = gate_up_or_gate.dtype if out_dtype is None else out_dtype
    if up is None:
        gu = gate_up_or_gate
        last = int(gu.shape[-1])
        if last % 128 != 0:
            raise ValueError(
                f"fused gate_up last dim must be divisible by 128 (2*64), got {gu.shape}"
            )
        i_dim = last // 2
        out_shape = (*gu.shape[:-1], i_dim)
        gu_2d = gu if gu.ndim == 2 else gu.reshape(-1, last)
        n_rows = int(gu_2d.shape[0])
        if n_rows == 0:
            return mx.zeros(out_shape, dtype=out_dt)
        if not _metal_active():
            g_part, u_part = mx.split(gu_2d, 2, axis=-1)
            return _fused_swiglu_fwht64_cpu(g_part, u_part, out_dt).reshape(out_shape)
        total_blks = n_rows * (i_dim // 64)
        n_tg = (total_blks + 3) // 4
        params = _get_u32_params(n_rows, i_dim)
        kern = _get_swiglu_fwht64_kernel(gu.dtype, out_dt, fused_input=True)
        (out_2d,) = kern(
            inputs=[gu_2d, params],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, i_dim)],
            output_dtypes=[out_dt],
        )
        return out_2d.reshape(out_shape)

    gate = gate_up_or_gate
    if gate.shape != up.shape:
        raise ValueError(f"gate.shape={gate.shape} != up.shape={up.shape}")
    if up.dtype != gate.dtype:
        up = up.astype(gate.dtype)
    i_dim = int(gate.shape[-1])
    if i_dim % 64 != 0:
        raise ValueError(f"Intermediate dim must be divisible by 64, got {gate.shape}")
    out_shape = gate.shape
    g_2d = gate if gate.ndim == 2 else gate.reshape(-1, i_dim)
    u_2d = up if up.ndim == 2 else up.reshape(-1, i_dim)
    n_rows = int(g_2d.shape[0])
    if n_rows == 0:
        return mx.zeros(out_shape, dtype=out_dt)
    if not _metal_active():
        return _fused_swiglu_fwht64_cpu(g_2d, u_2d, out_dt).reshape(out_shape)
    total_blks = n_rows * (i_dim // 64)
    n_tg = (total_blks + 3) // 4
    params = _get_u32_params(n_rows, i_dim)
    kern = _get_swiglu_fwht64_kernel(gate.dtype, out_dt, fused_input=False)
    (out_2d,) = kern(
        inputs=[g_2d, u_2d, params],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_rows, i_dim)],
        output_dtypes=[out_dt],
    )
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 8. Production MoE Modules (`E8ExpertProjection`, `FastE8SwitchGLUAdapter`)
# ---------------------------------------------------------------------------


def _validate_e8_input_transform(val: Any) -> str:
    if not isinstance(val, str) or val not in VALID_E8_INPUT_TRANSFORMS:
        raise ValueError(
            f"Unsupported E8 input_transform={val!r}; expected one of {VALID_E8_INPUT_TRANSFORMS}"
        )
    return val


def _normalize_e8_glu_act(act: str) -> str:
    norm = str(act).strip().lower()
    if norm in ("swiglu", "silu"):
        return "swiglu"
    if norm in ("geglu", "gelu", "gelu_approx"):
        return "geglu"
    raise ValueError(
        f"Unsupported FastE8SwitchGLUAdapter act={act!r}; expected 'swiglu' or 'geglu'"
    )


def _lookup_e8_h_diag(h_diag_map: Mapping[str, Any] | None, stem: str) -> Any | None:
    if not h_diag_map:
        return None
    val = h_diag_map.get(stem)
    if val is not None:
        return val
    val = h_diag_map.get(f"model.{stem}")
    if val is not None:
        return val
    if stem.startswith("model."):
        val = h_diag_map.get(stem[len("model.") :])
        if val is not None:
            return val
    return None


class E8ExpertProjection(nn.Module):
    """Conway-Sloane algebraic ``E_8`` expert projection with decode + grouped NAX/MMA prefill."""

    def __init__(
        self,
        codes: mx.array | None,
        scales: mx.array | None,
        *,
        bits: int = 3,
        symmetric: bool = True,
        compand_mode: str = "none",
        input_transform: str = "fwht64",
        backend: str = "auto",
        cl1152_weights: mx.array | None = None,
        out_dim: int | None = None,
        in_dim: int | None = None,
        inline_decode: bool = False,
        release_separate: bool = False,
    ) -> None:
        super().__init__()
        if bits not in (2, 3):
            raise ValueError(f"Unsupported E8 bits={bits}; expected 2 or 3")
        _validate_e8_compand_mode(compand_mode, bits=bits, symmetric=symmetric)
        in_tf = _validate_e8_input_transform(input_transform)
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        if cl1152_weights is not None and bits != 2:
            raise ValueError(
                f"cl1152_weights is only supported for bits=2, got bits={bits}"
            )

        if codes is not None or scales is not None:
            if codes is None or scales is None or codes.ndim != 3 or scales.ndim != 3:
                raise ValueError(
                    f"Expected 3D codes & scales, got {None if codes is None else codes.shape}, "
                    f"{None if scales is None else scales.shape}"
                )
            num_experts = int(codes.shape[0])
            eff_out_dim = int(codes.shape[1])
            eff_in_dim = int(scales.shape[2]) * E8_GROUP_SIZE
        elif cl1152_weights is not None:
            if cl1152_weights.ndim != 3:
                raise ValueError(
                    f"Expected 3D cl1152_weights, got {cl1152_weights.shape}"
                )
            if out_dim is None or in_dim is None:
                raise ValueError(
                    "out_dim and in_dim must be provided when constructing from cl1152_weights alone"
                )
            num_experts = int(cl1152_weights.shape[0])
            eff_out_dim = int(out_dim)
            eff_in_dim = int(in_dim)
        else:
            raise ValueError("Provide either (codes, scales) or cl1152_weights")

        self.codes: mx.array | None = codes
        self.scales: mx.array | None = scales
        self.cl1152_weights: mx.array | None = cl1152_weights
        self.bits = int(bits)
        self.symmetric = bool(symmetric)
        self.compand_mode = str(compand_mode)
        self.input_transform = in_tf
        self.backend = str(backend)
        self.num_experts = num_experts
        self.out_dim = eff_out_dim
        self.in_dim = eff_in_dim

        if inline_decode and self.cl1152_weights is None:
            self.pack_inline_cl1152(release_separate=release_separate)

        self.spec = {
            "mode": "conway_sloane_e8",
            "bits": self.bits,
            "group_size": E8_GROUP_SIZE,
            "symmetric": self.symmetric,
            "compand_mode": self.compand_mode,
            "rotation": self.input_transform,
            "input_transform": self.input_transform,
            "backend": self.backend,
            "inline_cl1152": self.cl1152_weights is not None,
        }

    @classmethod
    def from_cl1152(
        cls,
        cl1152_weights: mx.array,
        *,
        out_dim: int,
        in_dim: int,
        symmetric: bool = True,
        compand_mode: str = "none",
        input_transform: str = "fwht64",
        backend: str = "auto",
    ) -> E8ExpertProjection:
        """Construct an E8-2b projection directly from pre-packed ``cl_r4k1024`` inline weights."""
        return cls(
            None,
            None,
            bits=2,
            symmetric=symmetric,
            compand_mode=compand_mode,
            input_transform=input_transform,
            backend=backend,
            cl1152_weights=cl1152_weights,
            out_dim=out_dim,
            in_dim=in_dim,
        )

    def transform_input(self, x: mx.array) -> mx.array:
        if self.input_transform == "fwht64":
            return fwht64_metal(x)
        return x

    def pack_inline_cl1152(self, *, release_separate: bool = True) -> bool:
        """Pack eligible ``bits == 2, K >= 1024`` weights into ``cl_r4k1024`` inline tiles.

        Returns ``True`` when inline weights are ready; returns ``False`` without modifying
        separate tensors when ``bits != 2`` or ``in_dim < DEFAULT_E8_CL1152_MIN_K``.
        When ``release_separate=True``, releases ``self.codes`` and ``self.scales`` immediately
        so steady-state weight memory stays at exact ``1.000x`` (``2.250 bpw``).
        """
        if self.bits != 2 or self.in_dim < DEFAULT_E8_CL1152_MIN_K:
            return False
        if self.cl1152_weights is None:
            if self.codes is None or self.scales is None:
                return False
            packed = pack_e8_2b_cl1152_mx(self.codes, self.scales)
            mx.eval(packed)  # guard: allow-eval
            self.cl1152_weights = packed
        if release_separate:
            self.codes = None
            self.scales = None
        if hasattr(self, "spec"):
            self.spec["inline_cl1152"] = True
        return True

    def forward_rotated(
        self,
        x_rot: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
    ) -> mx.array:
        """Execute un-grouped pure-register decode (``gather_qmm_e8_cl1152`` when eligible, else ``gather_qmm_e8``)."""
        if (
            self.cl1152_weights is not None
            and self.bits == 2
            and self.in_dim >= DEFAULT_E8_CL1152_MIN_K
            and _metal_active()
        ):
            return gather_qmm_e8_cl1152(
                x_rot,
                self.cl1152_weights,
                rhs,
                n_dim=self.out_dim,
                symmetric=self.symmetric,
                compand_mode=self.compand_mode,
                lhs_indices=lhs,
            )
        if self.codes is not None and self.scales is not None:
            return gather_qmm_e8(
                x_rot,
                self.codes,
                self.scales,
                rhs,
                bits=self.bits,
                symmetric=self.symmetric,
                compand_mode=self.compand_mode,
                lhs_indices=lhs,
            )
        assert self.cl1152_weights is not None
        return gather_qmm_e8_cl1152(
            x_rot,
            self.cl1152_weights,
            rhs,
            n_dim=self.out_dim,
            symmetric=self.symmetric,
            compand_mode=self.compand_mode,
            lhs_indices=lhs,
        )

    def forward_rotated_grouped(
        self,
        x_rot: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
        *,
        sorted_indices: bool = True,
        backend: str | None = None,
    ) -> mx.array:
        """Execute grouped-expert tiled matmul (direct zero-unpack ``cl1152`` when active)."""
        eff_backend = self.backend if backend is None else backend
        if (
            self.cl1152_weights is not None
            and (
                self.codes is None
                or self.scales is None
                or (
                    self.bits == 2
                    and self.in_dim >= DEFAULT_E8_CL1152_MIN_K
                    and _metal_active()
                )
            )
        ):
            return gather_qmm_e8_cl1152_grouped(
                x_rot,
                self.cl1152_weights,
                lhs,
                rhs,
                n_dim=self.out_dim,
                symmetric=self.symmetric,
                compand_mode=self.compand_mode,
                sorted_indices=sorted_indices,
                backend=eff_backend,
            )
        assert self.codes is not None and self.scales is not None
        return gather_qmm_e8_grouped(
            x_rot,
            self.codes,
            self.scales,
            lhs,
            rhs,
            bits=self.bits,
            symmetric=self.symmetric,
            compand_mode=self.compand_mode,
            sorted_indices=sorted_indices,
            backend=eff_backend,
        )

    def __call__(
        self,
        x: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
        *,
        sorted_indices: bool = True,
    ) -> mx.array:
        x_rot = self.transform_input(x)
        if sorted_indices and int(rhs.size) >= 64:
            return self.forward_rotated_grouped(x_rot, lhs, rhs, sorted_indices=True)
        return self.forward_rotated(x_rot, lhs, rhs)


class FastE8SwitchGLUAdapter(nn.Module):
    """Drop-in ``_SwitchGLU`` / ``Gemma4SwitchGLU`` replacement combining grouped NAX/MMA E8 prefill + gated activation.

    Dispatch policy:
      - Decode (``M_tok < grouped_min_tokens`` or ``exact=True``): ``gather_qmm_e8`` +
        activation + optional ``fwht64_metal`` (honoring per-projection ``input_transform``).
      - Prefill / batched (``M_tok >= grouped_min_tokens``): ``gather_qmm_e8_grouped``
        (Apple10 NAX ``MPP::matmul2d`` on M5+, ``simdgroup_matrix`` fallback elsewhere)
        plus ``fused_swiglu_fwht64`` gated to ``act='swiglu'``, ``down_proj.input_transform='fwht64'``,
        and ``M_rows >= fused_swiglu_min_rows`` (default ``256``).
    """

    def __init__(
        self,
        gate_up_proj: E8ExpertProjection,
        down_proj: E8ExpertProjection,
        *,
        grouped_min_tokens: int = DEFAULT_E8_GROUPED_MIN_TOKENS,
        fused_swiglu_min_rows: int = DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
        backend: str = "auto",
        fwht_fn: Any = None,
        act: str = "swiglu",
    ) -> None:
        super().__init__()
        if grouped_min_tokens < 1:
            raise ValueError(f"grouped_min_tokens must be >= 1, got {grouped_min_tokens}")
        if fused_swiglu_min_rows < 0:
            raise ValueError(
                f"fused_swiglu_min_rows must be >= 0, got {fused_swiglu_min_rows}"
            )
        if backend not in VALID_E8_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {VALID_E8_BACKENDS}"
            )
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self._offload = None
        self.grouped_min_tokens = int(grouped_min_tokens)
        self.fused_swiglu_min_rows = int(fused_swiglu_min_rows)
        self.backend = str(backend)
        self.act = _normalize_e8_glu_act(act)
        object.__setattr__(
            self, "_fwht_fn", fwht64_metal if fwht_fn is None else fwht_fn
        )

    def pack_inline_cl1152(self, *, release_separate: bool = True) -> tuple[bool, bool]:
        """Pack eligible ``bits == 2, K >= 1024`` projections in-place into ``cl_r4k1024`` tiles."""
        gu_ok = self.gate_up_proj.pack_inline_cl1152(release_separate=release_separate)
        dn_ok = self.down_proj.pack_inline_cl1152(release_separate=release_separate)
        return gu_ok, dn_ok

    def _transform_gu_input(self, x: mx.array) -> mx.array:
        if getattr(self.gate_up_proj, "input_transform", "fwht64") == "fwht64":
            return self._fwht_fn(x)
        return x

    def _swiglu_fwht(self, gu: mx.array) -> mx.array:
        dn_tf = getattr(self.down_proj, "input_transform", "fwht64")
        n_rows = int(gu.size) // int(gu.shape[-1])
        if self.act == "swiglu":
            if dn_tf == "fwht64" and n_rows >= self.fused_swiglu_min_rows:
                return fused_swiglu_fwht64(gu)
            from .gdn_kernels import fused_swiglu

            gate, up = mx.split(gu, 2, axis=-1)
            act = fused_swiglu(gate, up)
        else:
            gate, up = mx.split(gu, 2, axis=-1)
            act = (
                nn.gelu_approx(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
            ).astype(gu.dtype)
        if dn_tf == "fwht64":
            return self._fwht_fn(act)
        return act

    def _use_grouped_dispatch(self, m_tok: int, m_tasks: int) -> bool:
        """Return True iff sorted grouped dispatch should execute instead of direct bypass (`fs-n7gy`)."""
        if m_tok < self.grouped_min_tokens:
            return False
        if not _metal_active():
            return False
        e_gu = int(getattr(self.gate_up_proj, "num_experts", 0))
        e_dn = int(getattr(self.down_proj, "num_experts", 0))
        if e_gu > 1 and _should_e8_direct_bypass(
            e_dim=e_gu, m_tasks=m_tasks, b_tile=None, backend=self.backend
        ):
            return False
        if e_dn > 1 and _should_e8_direct_bypass(
            e_dim=e_dn, m_tasks=m_tasks, b_tile=None, backend=self.backend
        ):
            return False
        return True

    def forward_sorted(
        self, x: mx.array, experts: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Exact drop-in for ``_SwitchGLU.forward_sorted(x, experts)`` -> ``(down [M, 1, H], inv_order)``."""
        m_tasks = int(experts.size)
        if m_tasks == 0:
            return (
                mx.zeros((0, 1, self.down_proj.out_dim), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )
        x_2d = x if x.ndim == 2 else x.reshape(-1, int(x.shape[-1]))
        m_tok = int(x_2d.shape[0])
        top_k = int(experts.shape[-1])
        x_rot = self._transform_gu_input(x_2d)

        if not self._use_grouped_dispatch(m_tok, m_tasks):
            rhs = experts.reshape(-1).astype(mx.uint32)
            lhs = (
                _get_lhs_repeat(m_tok, top_k)
                if m_tok * top_k == m_tasks
                else (mx.arange(m_tasks, dtype=mx.uint32) // top_k).astype(mx.uint32)
            )
            gu = self.gate_up_proj.forward_rotated(x_rot, lhs, rhs)
            h_rot = self._swiglu_fwht(gu)
            down_2d = self.down_proj.forward_rotated(h_rot, None, rhs)
            inv_order = _get_lhs_repeat(m_tasks, 1)
            return down_2d[:, None, :], inv_order

        flat_exp = experts.reshape(-1)
        order = mx.argsort(flat_exp)
        rhs = flat_exp[order].astype(mx.uint32)
        lhs = (order // top_k).astype(mx.uint32)
        gu = self.gate_up_proj.forward_rotated_grouped(
            x_rot, lhs, rhs, sorted_indices=True, backend=self.backend
        )
        h_rot = self._swiglu_fwht(gu)
        down_2d = self.down_proj.forward_rotated_grouped(
            h_rot, None, rhs, sorted_indices=True, backend=self.backend
        )
        inv_order = mx.argsort(order).astype(mx.uint32)
        return down_2d[:, None, :], inv_order

    def __call__(
        self,
        x: mx.array,
        experts: mx.array,
        top_k_weights: mx.array | None = None,
        *,
        exact: bool = False,
        singleton: bool = False,
    ) -> mx.array:
        """Drop-in for ``_SwitchGLU(x, experts, exact=...)`` and ``Gemma4SwitchGLU(h, idx, w, singleton=...)``."""
        if singleton and x.ndim == 3 and int(x.shape[1]) > 1:
            cols = [
                self(
                    x[:, t : t + 1],
                    experts[:, t : t + 1],
                    None if top_k_weights is None else top_k_weights[:, t : t + 1],
                    exact=True,
                    singleton=False,
                )
                for t in range(int(x.shape[1]))
            ]
            return mx.concatenate(cols, axis=1)

        h_dim = int(x.shape[-1])
        m_tasks = int(experts.size)
        if m_tasks == 0:
            y = mx.zeros((*experts.shape, self.down_proj.out_dim), dtype=x.dtype)
        else:
            x_2d = x if x.ndim == 2 else x.reshape(-1, h_dim)
            m_tok = int(x_2d.shape[0])
            k_top = int(experts.shape[-1])
            exp_2d = experts if experts.ndim == 2 else experts.reshape(m_tok, k_top)
            if exact or singleton or not self._use_grouped_dispatch(m_tok, m_tasks):
                x_rot = self._transform_gu_input(x_2d)
                gu = self.gate_up_proj.forward_rotated(x_rot, None, exp_2d)
                h_rot = self._swiglu_fwht(gu)
                h_rot_2d = h_rot.reshape(-1, int(h_rot.shape[-1]))
                rhs_1d = exp_2d.reshape(-1).astype(mx.uint32)
                down_2d = self.down_proj.forward_rotated(h_rot_2d, None, rhs_1d)
                y = down_2d.reshape(*experts.shape, self.down_proj.out_dim)
            else:
                down, inv_order = self.forward_sorted(x_2d, exp_2d)
                y = down[inv_order].reshape(*experts.shape, self.down_proj.out_dim)

        if top_k_weights is not None:
            return (
                mx.expand_dims(top_k_weights.astype(mx.float32), -1) * y.astype(mx.float32)  # guard: allow-fp32
            ).sum(axis=-2).astype(y.dtype)
        return y


# ---------------------------------------------------------------------------
# 9. Zero-Spike E8 Layer Manifest Discovery & Safetensors Loader Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class E8LayerManifest:
    """Validated metadata and per-layer safetensors map discovered in an ``e8_dir``."""

    root: Path
    bits: int
    symmetric: bool
    layer_files: dict[int, str]
    compand_mode: str = "none"
    input_transform: str = "fwht64"
    projection_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    act: str = "swiglu"

    def resolve_projection_spec(self, key_prefix: str) -> dict[str, Any]:
        """Merge manifest defaults with any per-projection override in ``projection_specs``."""
        norm = key_prefix[len("model.") :] if key_prefix.startswith("model.") else key_prefix
        spec: dict[str, Any] = {
            "input_transform": str(self.input_transform),
            "compand_mode": str(self.compand_mode),
        }
        override = self.projection_specs.get(norm)
        if override is None:
            override = self.projection_specs.get(key_prefix)
        if override is None:
            override = self.projection_specs.get(f"model.{norm}")
        if override is not None:
            spec.update(override)
        return spec


def discover_e8_layer_files(
    e8_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
) -> E8LayerManifest:
    """Discover and validate ``e8_manifest.json`` and per-layer E8 safetensors files."""
    e8_root = Path(e8_dir).expanduser().resolve()
    manifest_p = e8_root / "e8_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing e8_manifest.json in {e8_root}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid e8_manifest.json in {e8_root}: expected JSON object")

    bits = int(manifest.get("bits", 3))
    if bits not in (2, 3):
        raise ValueError(f"Unsupported E8 bits={bits} in {manifest_p}")
    symmetric = bool(manifest.get("symmetric", True))
    compand_mode = _validate_e8_compand_mode(
        str(manifest.get("compand_mode", "none")),
        bits=bits,
        symmetric=symmetric,
    )
    input_transform = _validate_e8_input_transform(
        str(manifest.get("input_transform", "fwht64"))
    )
    act = _normalize_e8_glu_act(str(manifest.get("act", "swiglu")))

    parsed_proj_specs: dict[str, dict[str, Any]] = {}
    raw_proj_specs = manifest.get("projection_specs")
    if raw_proj_specs is not None:
        if not isinstance(raw_proj_specs, dict):
            raise ValueError(f"Invalid 'projection_specs' in {manifest_p}: expected JSON object")
        for raw_stem, raw_entry in raw_proj_specs.items():
            if not isinstance(raw_entry, Mapping):
                raise ValueError(
                    f"Invalid projection_specs[{raw_stem!r}] in {manifest_p}: expected JSON object"
                )
            norm_stem = (
                str(raw_stem)[len("model.") :]
                if str(raw_stem).startswith("model.")
                else str(raw_stem)
            )
            entry: dict[str, Any] = {}
            if "input_transform" in raw_entry:
                entry["input_transform"] = _validate_e8_input_transform(raw_entry["input_transform"])
            if "compand_mode" in raw_entry:
                entry["compand_mode"] = _validate_e8_compand_mode(
                    str(raw_entry["compand_mode"]), bits=bits, symmetric=symmetric
                )
            if entry:
                parsed_proj_specs[norm_stem] = entry

    raw_files = manifest.get("layer_files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError(f"Missing or empty 'layer_files' map in {manifest_p}")

    parsed_files: dict[int, str] = {}
    for k, v in raw_files.items():
        li = int(k)
        rel = str(v)
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts or rel_path.suffix != ".safetensors":
            raise ValueError(f"Invalid E8 layer safetensors filename: {rel!r}")
        parsed_files[li] = rel

    if layers is not None:
        want = {int(i) for i in layers}
        parsed_files = {li: rel for li, rel in parsed_files.items() if li in want}

    for li, rel in sorted(parsed_files.items()):
        fp = e8_root / rel
        if not fp.is_file():
            raise FileNotFoundError(
                f"Missing E8 layer {li} safetensors file: {fp}"
            )

    return E8LayerManifest(
        root=e8_root,
        bits=bits,
        symmetric=symmetric,
        layer_files=dict(sorted(parsed_files.items())),
        compand_mode=compand_mode,
        input_transform=input_transform,
        projection_specs=parsed_proj_specs,
        act=act,
    )


def load_e8_layer_tensors(
    e8_dir: str | Path,
    layer_idx: int,
    rel_file: str,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Load and materialize ``(gu_codes, gu_scales, dn_codes, dn_scales)`` for one E8 layer."""
    fp = Path(e8_dir) / rel_file
    tensors = mx.load(str(fp))
    prefix = f"layers.{int(layer_idx)}.mlp.switch_mlp"
    required_keys = (
        f"{prefix}.gate_up_proj.codes",
        f"{prefix}.gate_up_proj.scales",
        f"{prefix}.down_proj.codes",
        f"{prefix}.down_proj.scales",
    )
    missing = [k for k in required_keys if k not in tensors]
    if missing:
        raise ValueError(f"Missing E8 tensors in {fp}: {missing}")
    gu_codes = tensors[required_keys[0]]
    gu_scales = tensors[required_keys[1]]
    dn_codes = tensors[required_keys[2]]
    dn_scales = tensors[required_keys[3]]
    mx.eval(gu_codes, gu_scales, dn_codes, dn_scales)  # guard: allow-eval
    del tensors
    return gu_codes, gu_scales, dn_codes, dn_scales


def load_e8_switch_glu_adapter(
    e8_dir: str | Path,
    layer_idx: int,
    rel_file: str,
    *,
    bits: int = 3,
    symmetric: bool = True,
    compand_mode: str = "none",
    input_transform: str = "fwht64",
    gu_compand_mode: str | None = None,
    dn_compand_mode: str | None = None,
    gu_input_transform: str | None = None,
    dn_input_transform: str | None = None,
    manifest: E8LayerManifest | None = None,
    act: str | None = None,
    grouped_min_tokens: int = DEFAULT_E8_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
    backend: str = "auto",
    inline_2b: bool = True,
) -> FastE8SwitchGLUAdapter:
    """Load one layer from ``e8_dir`` directly into a `FastE8SwitchGLUAdapter`.

    When ``inline_2b=True`` and ``bits == 2`` on Metal GPU, projections with
    ``K >= DEFAULT_E8_CL1152_MIN_K`` are repacked layer-by-layer into ``cl_r4k1024``
    with immediate release of the separate ``(codes, scales)`` tensors (zero RAM spike).
    """
    pfx = f"layers.{int(layer_idx)}.mlp.switch_mlp"
    gu_stem = f"{pfx}.gate_up_proj"
    dn_stem = f"{pfx}.down_proj"
    if manifest is not None:
        gu_spec = manifest.resolve_projection_spec(gu_stem)
        dn_spec = manifest.resolve_projection_spec(dn_stem)
        eff_bits = int(manifest.bits)
        eff_sym = bool(manifest.symmetric)
        eff_gu_cm = gu_compand_mode if gu_compand_mode is not None else str(gu_spec["compand_mode"])
        eff_dn_cm = dn_compand_mode if dn_compand_mode is not None else str(dn_spec["compand_mode"])
        eff_gu_tf = gu_input_transform if gu_input_transform is not None else str(gu_spec["input_transform"])
        eff_dn_tf = dn_input_transform if dn_input_transform is not None else str(dn_spec["input_transform"])
        eff_act = act if act is not None else manifest.act
    else:
        eff_bits = int(bits)
        eff_sym = bool(symmetric)
        eff_gu_cm = gu_compand_mode if gu_compand_mode is not None else compand_mode
        eff_dn_cm = dn_compand_mode if dn_compand_mode is not None else compand_mode
        eff_gu_tf = gu_input_transform if gu_input_transform is not None else input_transform
        eff_dn_tf = dn_input_transform if dn_input_transform is not None else input_transform
        eff_act = act if act is not None else "swiglu"

    _validate_e8_compand_mode(eff_gu_cm, bits=eff_bits, symmetric=eff_sym)
    _validate_e8_compand_mode(eff_dn_cm, bits=eff_bits, symmetric=eff_sym)
    _validate_e8_input_transform(eff_gu_tf)
    _validate_e8_input_transform(eff_dn_tf)

    gu_codes, gu_scales, dn_codes, dn_scales = load_e8_layer_tensors(
        e8_dir, layer_idx, rel_file
    )
    use_inline = bool(inline_2b and eff_bits == 2 and _metal_active())
    gu_proj = E8ExpertProjection(
        gu_codes,
        gu_scales,
        bits=eff_bits,
        symmetric=eff_sym,
        compand_mode=eff_gu_cm,
        input_transform=eff_gu_tf,
        backend=backend,
        inline_decode=use_inline,
        release_separate=use_inline,
    )
    del gu_codes, gu_scales
    dn_proj = E8ExpertProjection(
        dn_codes,
        dn_scales,
        bits=eff_bits,
        symmetric=eff_sym,
        compand_mode=eff_dn_cm,
        input_transform=eff_dn_tf,
        backend=backend,
        inline_decode=use_inline,
        release_separate=use_inline,
    )
    del dn_codes, dn_scales
    return FastE8SwitchGLUAdapter(
        gu_proj,
        dn_proj,
        grouped_min_tokens=grouped_min_tokens,
        fused_swiglu_min_rows=fused_swiglu_min_rows,
        backend=backend,
        act=eff_act,
    )


def install_e8_adapters_from_dir(
    model: Any,
    e8_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    grouped_min_tokens: int = DEFAULT_E8_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
    backend: str = "auto",
    inline_2b: bool = True,
    release_old: bool = True,
) -> list[int]:
    """Install `FastE8SwitchGLUAdapter` layers from ``e8_dir`` onto an already-loaded model.

    Supports both ``nn.Module`` decoder layers (``layer.mlp.switch_mlp``) and Gemma-4
    dict-based decoder layers (``layer["moe_experts"]`` with ``act="geglu"``).
    """
    manifest = discover_e8_layer_files(e8_dir, layers=layers)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        inner_m = getattr(model, "model", None)
        model_layers = getattr(inner_m, "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    installed: list[int] = []
    for li, rel_file in manifest.layer_files.items():
        layer = model_layers[li]
        is_plain_dict = isinstance(layer, dict) and not isinstance(layer, nn.Module)
        eff_act = "geglu" if is_plain_dict else manifest.act
        adapter = load_e8_switch_glu_adapter(
            manifest.root,
            li,
            rel_file,
            manifest=manifest,
            act=eff_act,
            grouped_min_tokens=grouped_min_tokens,
            fused_swiglu_min_rows=fused_swiglu_min_rows,
            backend=backend,
            inline_2b=inline_2b,
        )
        if is_plain_dict:
            old_sw = layer.get("moe_experts")
            layer["moe_experts"] = adapter
        else:
            old_sw = layer.mlp.switch_mlp
            layer.mlp.switch_mlp = adapter
        installed.append(li)
        if release_old:
            del old_sw
            mx.clear_cache()
    return installed


def _extract_e8_switch_weight(proj: Any) -> mx.array:
    scales = getattr(proj, "scales", None)
    if scales is not None and hasattr(proj, "weight"):
        spec = getattr(proj, "spec", None)
        if isinstance(spec, Mapping) and "bits" in spec and "group_size" in spec:
            gs = int(spec["group_size"])
            bits = int(spec["bits"])
            mode = str(spec.get("mode", "affine"))
        else:
            gs = int(getattr(proj, "group_size", 64))
            bits = int(getattr(proj, "bits", 4))
            mode = str(getattr(proj, "mode", "affine"))
        return mx.dequantize(
            proj.weight,
            scales,
            getattr(proj, "biases", None),
            group_size=gs,
            bits=bits,
            mode=mode,
        )
    return proj.weight


def save_e8_model_dir(
    model: Any,
    e8_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    bits: int = 2,
    symmetric: bool = True,
    compand_mode: str = "auto",
    apply_fwht: bool = True,
    h_diag_map: Mapping[str, Any] | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    alpha_grid: tuple[float, ...] | None = None,
    chunk_experts: int = 32,
) -> E8LayerManifest:
    """Quantize MoE ``switch_mlp`` / Gemma-4 ``moe_experts`` layers layer-by-layer to ``e8_dir`` with ``e8_manifest.json``.

    Defaults to symmetric E8-2b with ``compand_mode='wc1_c'`` (``fs-pstv`` / ``fs-4egx``).
    When ``h_diag_map`` supplies diagonal curvature for a projection, routes through
    ``quantize_e8_layer_weights(..., h_diag=...)`` (and optional paired SwiGLU/GeGLU ``ESG_8`` permutation)
    and persists per-projection ``input_transform`` and ``compand_mode`` in ``e8_manifest.json``.
    """
    if bits not in (2, 3):
        raise ValueError(f"Unsupported E8 bits={bits}; expected 2 or 3")
    eff_compand = (
        ("wc1_c" if (bits == 2 and symmetric) else "none")
        if compand_mode == "auto"
        else compand_mode
    )
    _validate_e8_compand_mode(eff_compand, bits=bits, symmetric=symmetric)
    default_in_tf = "fwht64" if bool(apply_fwht) else "none"

    e8_root = Path(e8_dir).expanduser().resolve()
    e8_root.mkdir(parents=True, exist_ok=True)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        inner_m = getattr(model, "model", None)
        model_layers = getattr(inner_m, "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    target_layers = list(range(num_layers)) if layers is None else sorted({int(i) for i in layers})
    layer_files: dict[int, str] = {}
    projection_specs: dict[str, dict[str, Any]] = {}
    saw_dict_layer = False
    for li in target_layers:
        layer = model_layers[li]
        is_plain_dict = isinstance(layer, dict) and not isinstance(layer, nn.Module)
        mlp = layer.get("moe_experts") if is_plain_dict else getattr(layer, "mlp", None)
        sw = mlp if is_plain_dict else getattr(mlp, "switch_mlp", None)
        if sw is None:
            continue
        if is_plain_dict:
            saw_dict_layer = True
        if hasattr(sw, "gate_up_proj") and sw.gate_up_proj is not None:
            w_gu = _extract_e8_switch_weight(sw.gate_up_proj)
        elif hasattr(sw, "gate_proj") and hasattr(sw, "up_proj"):
            w_gu = mx.concatenate(
                [_extract_e8_switch_weight(sw.gate_proj), _extract_e8_switch_weight(sw.up_proj)],
                axis=1,
            )
        else:
            continue
        w_dn = _extract_e8_switch_weight(sw.down_proj)
        pfx = f"layers.{li}.mlp.switch_mlp"
        gu_stem = f"{pfx}.gate_up_proj"
        dn_stem = f"{pfx}.down_proj"
        h_gu = _lookup_e8_h_diag(h_diag_map, gu_stem)
        h_dn = _lookup_e8_h_diag(h_diag_map, dn_stem)
        if use_esg and h_dn is not None:
            from .weighted_cvp import apply_swiglu_esg_permutation

            mid = int(w_gu.shape[1]) // 2
            w_g_p, w_u_p, w_dn_p, h_dn_p = apply_swiglu_esg_permutation(
                w_gu[:, :mid, :], w_gu[:, mid:, :], w_dn, h_dn, block_dim=8
            )
            w_gu = mx.concatenate([mx.array(w_g_p), mx.array(w_u_p)], axis=1)
            w_dn = mx.array(w_dn_p)
            h_dn = h_dn_p
        gu_apply_fwht = bool(apply_fwht) if h_gu is None else False
        dn_apply_fwht = bool(apply_fwht) if h_dn is None else False
        gu_cm = eff_compand
        dn_cm = eff_compand
        gu_c, gu_s = quantize_e8_layer_weights(
            w_gu,
            bits=bits,
            apply_fwht=gu_apply_fwht,
            symmetric=symmetric,
            alpha_grid=alpha_grid,
            chunk_experts=chunk_experts,
            compand_mode=gu_cm,
            h_diag=h_gu,
            use_esg=False,
            damp_ratio=damp_ratio,
        )
        dn_c, dn_s = quantize_e8_layer_weights(
            w_dn,
            bits=bits,
            apply_fwht=dn_apply_fwht,
            symmetric=symmetric,
            alpha_grid=alpha_grid,
            chunk_experts=chunk_experts,
            compand_mode=dn_cm,
            h_diag=h_dn,
            use_esg=False,
            damp_ratio=damp_ratio,
        )
        gu_tf = "fwht64" if gu_apply_fwht else "none"
        dn_tf = "fwht64" if dn_apply_fwht else "none"
        projection_specs[gu_stem] = {"input_transform": gu_tf, "compand_mode": gu_cm}
        projection_specs[dn_stem] = {"input_transform": dn_tf, "compand_mode": dn_cm}
        rel = f"layer_{li:02d}.safetensors"
        mx.save_safetensors(
            str(e8_root / rel),
            {
                f"{gu_stem}.codes": gu_c,
                f"{gu_stem}.scales": gu_s,
                f"{dn_stem}.codes": dn_c,
                f"{dn_stem}.scales": dn_s,
            },
        )
        layer_files[li] = rel
        del w_gu, w_dn, gu_c, gu_s, dn_c, dn_s
        mx.clear_cache()

    if not layer_files:
        raise ValueError("No MoE switch_mlp layers found to pack into e8_dir")
    eff_act = "geglu" if saw_dict_layer else "swiglu"
    manifest_payload = {
        "bits": int(bits),
        "symmetric": bool(symmetric),
        "compand_mode": str(eff_compand),
        "input_transform": default_in_tf,
        "act": eff_act,
        "projection_specs": projection_specs,
        "layer_files": {str(k): v for k, v in sorted(layer_files.items())},
    }
    (e8_root / "e8_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    return E8LayerManifest(
        root=e8_root,
        bits=int(bits),
        symmetric=bool(symmetric),
        layer_files=dict(sorted(layer_files.items())),
        compand_mode=str(eff_compand),
        input_transform=default_in_tf,
        projection_specs=projection_specs,
        act=eff_act,
    )


__all__ = [
    "DEFAULT_E8_ALPHA_GRID_2B",
    "DEFAULT_E8_ALPHA_GRID_3B",
    "DEFAULT_E8_CL1152_MIN_K",
    "DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS",
    "DEFAULT_E8_GROUPED_MIN_TOKENS",
    "E8_2B_WC1_C_CB1",
    "E8_2B_WC1_C_SHIFT0",
    "E8_2B_WC1_C_SHIFT_OFFSET",
    "E8_2B_WC1_C_SPAN_RATIO",
    "E8_CL1152_TILE_GROUPS",
    "E8_CL1152_TILE_K",
    "E8_CL1152_TILE_ROWS",
    "E8_CL1152_WORDS_PER_TILE",
    "E8_DIM",
    "E8_GROUP_SIZE",
    "E8_NAX_BK_PADDED",
    "E8ExpertProjection",
    "E8LayerManifest",
    "E8QuantStats",
    "FastE8SwitchGLUAdapter",
    "VALID_E8_BACKENDS",
    "VALID_E8_COMPAND_MODES",
    "VALID_E8_INPUT_TRANSFORMS",
    "dequantize_e8_2b_cl1152_np",
    "dequantize_e8_np",
    "discover_e8_layer_files",
    "e8_build_sorted_tiles",
    "e8_roots_240",
    "fused_swiglu_fwht64",
    "fwht64_metal",
    "gather_qmm_e8",
    "gather_qmm_e8_cl1152",
    "gather_qmm_e8_cl1152_grouped",
    "gather_qmm_e8_grouped",
    "install_e8_adapters_from_dir",
    "load_e8_layer_tensors",
    "load_e8_switch_glu_adapter",
    "nearest_d8",
    "nearest_d8_bounded",
    "nearest_e8",
    "nearest_e8_bounded",
    "pack_e8_2b_cl1152",
    "pack_e8_2b_cl1152_mx",
    "pack_e8_codes",
    "qmm_e8",
    "qmm_e8_cl1152",
    "quantize_e8_block",
    "quantize_e8_layer_weights",
    "resolve_e8_grouped_backend",
    "save_e8_model_dir",
    "unpack_e8_2b_cl1152",
    "unpack_e8_2b_cl1152_mx",
    "unpack_e8_codes",
]
