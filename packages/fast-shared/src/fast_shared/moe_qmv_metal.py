"""Zero-SRAM `VPT=16` Shift-Free `Q3_g64`/`Q4_g64` Metal v2 MoE QMV (`fs-m055` & `fs-w3ie`).

Canonical shared implementation targeting `packages/fast-shared/src/fast_shared/moe_qmv_metal.py`.
Supports BOTH:
  1. Unmodified stock uniform `Q3_g64` (`bits=3`) and `Q4_g64` (`bits=4`) MoE checkpoints
     (`Qwen4-35B-A3B` `oQ3e`/`oQ4e`, `Gemma-4 26B-A4B`) with zero branch overhead, and
  2. Offline-permuted mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` checkpoints (`oQ3.2e`)
     with a single threadgroup-uniform `eid < n_hot` branch (`0%` SIMD warp divergence).

Design invariants verified on Apple M4 Pro / Base M5:
  - 0 B threadgroup SRAM, 0 barriers -> maximum SIMD occupancy on Apple9/Apple10.
  - `VPT=16` (`BLK=512`) with generalized `K % 64 == 0` tail (`TAIL_LANES = (K % 512) / 16`):
      * `K % 512 == 0` (`Qwen4-35B` `K=2048, I=512`): `REM_K == 0` compiles out completely (zero tail code).
      * `K % 64 == 0` (`Gemma-4 26B-A4B` `K=2816=5*512+256, I=704=512+192`): active tail lanes execute
        in-bounds shift-free dot products with 0 B SRAM and 0 barriers.
  - Shift-free prescaled dot-products (`uint2` for Q4, `3 x uint16_t` for Q3).
  - Split dispatch regime:
      * `M <= 16` (`B <= 2`): fused `gate_up + act` (`SiLU` or `GeGLU`) saves launch + intermediate DRAM.
      * `16 < M <= DEFAULT_MOE_QMV_MAX_M` (`M <= 256`, covering `B = 4..32` at `top_k = 8`): unfused
        `gate_up` + `act` + `down` halves register pressure with zero `.item()` GPU->CPU syncs.
      * `M > DEFAULT_MOE_QMV_MAX_M` or unsupported shape/dtype/CPU: falls back cleanly to
        `gather_qmm_mixed_prefill` (with hoisted single shared `split` across `gate_up` + `down`).
"""

from __future__ import annotations

from functools import lru_cache, partial
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "DEFAULT_MOE_QMV_FUSED_MAX_M",
    "DEFAULT_MOE_QMV_MAX_M",
    "compute_mixed_prefill_split",
    "gather_qmm_mixed_prefill",
    "moe_qmv_mixed_switch_glu",
    "moe_qmv_uniform_switch_glu",
    "supports_moe_qmv_metal",
]


DEFAULT_MOE_QMV_MAX_M: int = 256
DEFAULT_MOE_QMV_FUSED_MAX_M: int = 16


def _normalize_act(act: str) -> str:
    key = str(act).lower()
    if key == "silu":
        return "silu"
    if key in ("gelu", "geglu", "gelu_approx", "gelu_tanh"):
        return "geglu"
    raise ValueError(
        f"Unsupported MoE activation {act!r}; expected 'silu', 'gelu', or 'geglu'"
    )


@lru_cache(maxsize=256)
def _n_hot_u32_buf(n_hot: int) -> mx.array:
    """1-element uint32 buffer promoted to Metal `constant` address space (zero JIT bloat)."""
    return mx.array([int(n_hot)], dtype=mx.uint32)


@partial(mx.compile, shapeless=True)
def _fused_swiglu_f32(g: mx.array, u: mx.array) -> mx.array:
    """Single-kernel FP32-evaluated SiLU(g)*u matching the fused Metal epilogue (1 BF16 rounding)."""
    return (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(g.dtype)


@partial(mx.compile, shapeless=True)
def _fused_geglu_f32(g: mx.array, u: mx.array) -> mx.array:
    """Single-kernel FP32-evaluated GeLU_tanh(g)*u matching the fused Metal epilogue."""
    return (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(g.dtype)


def _apply_glu_act(g: mx.array, u: mx.array, act_norm: str) -> mx.array:
    return _fused_swiglu_f32(g, u) if act_norm == "silu" else _fused_geglu_f32(g, u)


def _metal_active() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def supports_moe_qmv_metal(
    *,
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
    group_size: int = 64,
    mode: str = "affine",
    m_tasks: int = 8,
    exact: bool = False,
    dtype: mx.Dtype = mx.bfloat16,
    max_m: int = DEFAULT_MOE_QMV_MAX_M,
) -> bool:
    """Return True iff the zero-SRAM Metal v2 QMV fast path supports this call safely."""
    if exact or not _metal_active():
        return False
    if mode != "affine" or int(group_size) != 64 or dtype != mx.bfloat16:
        return False
    if int(m_tasks) <= 0 or int(m_tasks) > int(max_m):
        return False
    if int(k_dim) <= 0 or int(k_dim) % 64 != 0:
        return False
    if int(n_dim) <= 0 or int(n_dim) % 32 != 0:
        return False
    if isinstance(bits, tuple):
        return bits == (4, 3)
    return int(bits) in (3, 4)


_MOE_QMV_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline const device uint8_t* _as_u8(const device uint32_t* p) { return (const device uint8_t*)p; }
inline const constant uint8_t* _as_u8(const constant uint32_t* p) { return (const constant uint8_t*)p; }
inline const device uint16_t* _as_u16(const device uint8_t* p) { return (const device uint16_t*)p; }
inline const constant uint16_t* _as_u16(const constant uint8_t* p) { return (const constant uint16_t*)p; }
inline const device uint2* _as_u32x2(const device uint8_t* p) { return (const device uint2*)p; }
inline const constant uint2* _as_u32x2(const constant uint8_t* p) { return (const constant uint2*)p; }
inline const device bfloat4* _as_bf4(const device bfloat* p) { return (const device bfloat4*)p; }
inline const constant bfloat4* _as_bf4(const constant bfloat* p) { return (const constant bfloat4*)p; }

inline float act_silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// Gemma-4 tanh-approximation GeLU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline float act_gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float inner = 0.7978845608028654f * metal::fma(0.044715f, x3, x);
    return 0.5f * x * (1.0f + metal::tanh(inner));
}

inline float dot_q4_16_prescaled(uint2 w64, const thread float* xp) {
    uint16_t w0 = uint16_t(w64.x & 0xffffu);
    uint16_t w1 = uint16_t(w64.x >> 16);
    uint16_t w2 = uint16_t(w64.y & 0xffffu);
    uint16_t w3 = uint16_t(w64.y >> 16);
    float a0 = (xp[0] * (w0 & 0x000fu) + xp[1] * (w0 & 0x00f0u)
              + xp[2] * (w0 & 0x0f00u) + xp[3] * (w0 & 0xf000u));
    float a1 = (xp[4] * (w1 & 0x000fu) + xp[5] * (w1 & 0x00f0u)
              + xp[6] * (w1 & 0x0f00u) + xp[7] * (w1 & 0xf000u));
    float a2 = (xp[8] * (w2 & 0x000fu) + xp[9] * (w2 & 0x00f0u)
              + xp[10] * (w2 & 0x0f00u) + xp[11] * (w2 & 0xf000u));
    float a3 = (xp[12] * (w3 & 0x000fu) + xp[13] * (w3 & 0x00f0u)
              + xp[14] * (w3 & 0x0f00u) + xp[15] * (w3 & 0xf000u));
    return (a0 + a1) + (a2 + a3);
}

inline float dot_q3_16_prescaled(uint16_t u0, uint16_t u1, uint16_t u2, const thread float* x3) {
    uint8_t b0 = uint8_t(u0 & 0xffu);
    uint8_t b1 = uint8_t(u0 >> 8);
    uint8_t b2 = uint8_t(u1 & 0xffu);
    uint8_t b3 = uint8_t(u1 >> 8);
    uint8_t b4 = uint8_t(u2 & 0xffu);
    uint8_t b5 = uint8_t(u2 >> 8);

    float p0 = (b0 & 0x07u) * x3[0] + (b0 & 0x38u) * x3[1] + (b0 & 0xc0u) * x3[2]
             + (b1 & 0x01u) * x3[3] + (b1 & 0x0eu) * x3[4] + (b1 & 0x70u) * x3[5]
             + (b1 & 0x80u) * x3[6] + (b2 & 0x03u) * x3[7] + (b2 & 0x1cu) * x3[8]
             + (b2 & 0xe0u) * x3[9];

    float p1 = (b3 & 0x07u) * x3[10] + (b3 & 0x38u) * x3[11] + (b3 & 0xc0u) * x3[12]
             + (b4 & 0x01u) * x3[13] + (b4 & 0x0eu) * x3[14] + (b4 & 0x70u) * x3[15]
             + (b4 & 0x80u) * x3[16] + (b5 & 0x03u) * x3[17] + (b5 & 0x1cu) * x3[18]
             + (b5 & 0xe0u) * x3[19];
    return p0 + p1;
}

template <typename BF4Ptr>
inline void load_x16_prescaled_q4(BF4Ptr xr4, thread float* xp, thread float& sx) {
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        bfloat4 xv = xr4[i];
        float v0 = float(xv[0]), v1 = float(xv[1]), v2 = float(xv[2]), v3 = float(xv[3]);
        s += (v0 + v1) + (v2 + v3);
        xp[4u * i + 0u] = v0;
        xp[4u * i + 1u] = v1 * (1.0f / 16.0f);
        xp[4u * i + 2u] = v2 * (1.0f / 256.0f);
        xp[4u * i + 3u] = v3 * (1.0f / 4096.0f);
    }
    sx = s;
}

template <typename BF4Ptr>
inline void load_x16_prescaled_q3(BF4Ptr xr4, thread float* x3, thread float& sx) {
    float s = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        bfloat4 xv0 = xr4[2u * p + 0u];
        bfloat4 xv1 = xr4[2u * p + 1u];
        float v0 = float(xv0[0]), v1 = float(xv0[1]), v2 = float(xv0[2]), v3 = float(xv0[3]);
        float v4 = float(xv1[0]), v5 = float(xv1[1]), v6 = float(xv1[2]), v7 = float(xv1[3]);
        s += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        float s2 = v2 * (1.0f / 64.0f);
        float s5 = v5 * (1.0f / 128.0f);
        uint o = p * 10u;
        x3[o + 0u] = v0;
        x3[o + 1u] = v1 * (1.0f / 8.0f);
        x3[o + 2u] = s2;
        x3[o + 3u] = s2 * 256.0f;
        x3[o + 4u] = v3 * (1.0f / 2.0f);
        x3[o + 5u] = v4 * (1.0f / 16.0f);
        x3[o + 6u] = s5;
        x3[o + 7u] = s5 * 256.0f;
        x3[o + 8u] = v6 * (1.0f / 4.0f);
        x3[o + 9u] = v7 * (1.0f / 32.0f);
    }
    sx = s;
}
"""


def _q4_loop_block(iters: int, rem_k: int) -> str:
    parts: list[str] = [
        """
        const size_t e_row = size_t(eid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q4) + e_row * IN_W4_B + sl * 8u;
        auto sp = s_q4 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q4 + e_row * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint2 w64 = *_as_u32x2(ws + size_t(r) * IN_W4_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q4_16_prescaled(w64, xp), metal::fma(bv, sx, res[r]));
            }
            ws += 256u;
            sp += 8u;
            bp += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4({tail_x}), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint2 w64 = *_as_u32x2(ws + size_t(r) * IN_W4_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q4_16_prescaled(w64, xp), metal::fma(bv, sx, res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q3_loop_block(cid_expr: str, iters: int, rem_k: int) -> str:
    parts: list[str] = [
        f"""
        const uint cid = {cid_expr};
        const size_t e_row = size_t(cid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q3) + e_row * IN_W3_B + sl * 6u;
        auto sp = s_q3 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q3 + e_row * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                auto w16 = _as_u16(ws + size_t(r) * IN_W3_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q3_16_prescaled(w16[0], w16[1], w16[2], x3), metal::fma(bv, sx, res[r]));
            }
            ws += 192u;
            sp += 8u;
            bp += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4({tail_x}), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                auto w16 = _as_u16(ws + size_t(r) * IN_W3_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q3_16_prescaled(w16[0], w16[1], w16[2], x3), metal::fma(bv, sx, res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q4_gate_up_loop_block(iters: int, rem_k: int) -> str:
    parts: list[str] = [
        """
        const size_t e_g = size_t(eid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q4) + e_g * IN_W4_B + sl * 8u;
        auto wsu = _as_u8(w_q4) + e_u * IN_W4_B + sl * 8u;
        auto spg = s_q4 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q4 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q4 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q4 + e_u * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {
                uint2 wg = *_as_u32x2(wsg + size_t(r) * IN_W4_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q4_16_prescaled(wg, xp), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                uint2 wu = *_as_u32x2(wsu + size_t(r) * IN_W4_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q4_16_prescaled(wu, xp), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }
            wsg += 256u; wsu += 256u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4({tail_x}), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                uint2 wg = *_as_u32x2(wsg + size_t(r) * IN_W4_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q4_16_prescaled(wg, xp), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                uint2 wu = *_as_u32x2(wsu + size_t(r) * IN_W4_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q4_16_prescaled(wu, xp), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q3_gate_up_loop_block(cid_expr: str, iters: int, rem_k: int) -> str:
    parts: list[str] = [
        f"""
        const uint cid = {cid_expr};
        const size_t e_g = size_t(cid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q3) + e_g * IN_W3_B + sl * 6u;
        auto wsu = _as_u8(w_q3) + e_u * IN_W3_B + sl * 6u;
        auto spg = s_q3 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q3 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q3 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q3 + e_u * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {
                auto wg16 = _as_u16(wsg + size_t(r) * IN_W3_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q3_16_prescaled(wg16[0], wg16[1], wg16[2], x3), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                auto wu16 = _as_u16(wsu + size_t(r) * IN_W3_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q3_16_prescaled(wu16[0], wu16[1], wu16[2], x3), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }
            wsg += 192u; wsu += 192u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4({tail_x}), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                auto wg16 = _as_u16(wsg + size_t(r) * IN_W3_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q3_16_prescaled(wg16[0], wg16[1], wg16[2], x3), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                auto wu16 = _as_u16(wsu + size_t(r) * IN_W3_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q3_16_prescaled(wu16[0], wu16[1], wu16[2], x3), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


@lru_cache(maxsize=64)
def _build_uniform_qmv_kernel(
    K: int,
    N: int,
    bits: int,
    *,
    rows_per_sg: int = 8,
    num_sgs: int = 4,
    lhs_div: int = 1,
    out_f32: bool = False,
) -> Any:
    """Zero-branch uniform Q3_g64 or Q4_g64 Metal v2 MoE QMV kernel (`K % 64 == 0`)."""
    assert bits in (3, 4)
    tile_n = rows_per_sg * num_sgs
    assert K > 0 and K % 64 == 0 and N % tile_n == 0
    iters = K // 512
    rem_k = K % 512
    tail_lanes = rem_k // 16
    out_t = "float" if out_f32 else "bfloat"
    out_cast = "" if out_f32 else "bfloat"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    body = _q4_loop_block(iters, rem_k) if bits == 4 else _q3_loop_block("eid", iters, rem_k)
    in_names = (
        ["x", "w_q4", "s_q4", "b_q4", "expert_ids"]
        if bits == 4
        else ["x", "w_q3", "s_q3", "b_q3", "expert_ids"]
    )
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {K}u;
    constexpr uint N = {N}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {K // 2}u;
    constexpr size_t IN_W3_B = {(K * 3) // 8}u;
    constexpr size_t IN_G = {K // 64}u;
    constexpr uint TILE_N = {tile_n}u;
    constexpr uint RPS = {rows_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    {x_row_expr}

    const uint out_row = n_tile * TILE_N + sg * RPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float res[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) res[r] = 0.0f;
    {{{body}}}

    device {out_t}* dst = out + size_t(m) * N + out_row;
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        float v = simd_sum(res[r]);
        if (sl == 0u) dst[r] = {out_cast}(v);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_qmv_u{bits}_k{K}_n{N}_r{rows_per_sg}_s{num_sgs}_ld{lhs_div}_f32{int(out_f32)}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_uniform_gate_up_act_kernel(
    K: int,
    I: int,
    bits: int,
    *,
    act: str = "silu",
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    lhs_div: int = 8,
) -> Any:
    """Zero-branch uniform Q3_g64 or Q4_g64 fused gate_up + (SiLU | GeGLU) kernel for M <= 16 (`K % 64 == 0`)."""
    act_norm = _normalize_act(act)
    assert bits in (3, 4)
    tile_i = pairs_per_sg * num_sgs
    assert K > 0 and K % 64 == 0 and I % tile_i == 0
    iters = K // 512
    rem_k = K % 512
    tail_lanes = rem_k // 16
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    if bits == 4:
        in_names = ["x", "w_q4", "s_q4", "b_q4", "expert_ids"]
        loop_code = _q4_gate_up_loop_block(iters, rem_k)
    else:
        in_names = ["x", "w_q3", "s_q3", "b_q3", "expert_ids"]
        loop_code = _q3_gate_up_loop_block("eid", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {K}u;
    constexpr uint I = {I}u;
    constexpr uint N2 = {2 * I}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {K // 2}u;
    constexpr size_t IN_W3_B = {(K * 3) // 8}u;
    constexpr size_t IN_G = {K // 64}u;
    constexpr uint TILE_I = {tile_i}u;
    constexpr uint PPS = {pairs_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint i_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    {x_row_expr}

    const uint out_row = i_tile * TILE_I + sg * PPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float g_res[PPS];
    float u_res[PPS];
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{ g_res[r] = 0.0f; u_res[r] = 0.0f; }}
    {{{loop_code}}}

    device bfloat* dst = out + size_t(m) * I + out_row;
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{
        float gv = simd_sum(g_res[r]);
        float uv = simd_sum(u_res[r]);
        if (sl == 0u) {{
            dst[r] = bfloat({act_fn}(float(bfloat(gv))) * float(bfloat(uv)));
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_gu_{act_norm}_u{bits}_k{K}_i{I}_p{pairs_per_sg}_s{num_sgs}_ld{lhs_div}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_mixed_qmv_kernel(
    k_dim: int,
    n_dim: int,
    *,
    rows_per_sg: int = 8,
    num_sgs: int = 4,
    lhs_div: int = 1,
    out_f32: bool = False,
) -> Any:
    """Zero-sync mixed-bit Q4_g64 (`eid < n_hot`) + Q3_g64 (`eid >= n_hot`) Metal v2 MoE QMV kernel (`K % 64 == 0`)."""
    tile_n = rows_per_sg * num_sgs
    assert k_dim > 0 and k_dim % 64 == 0 and n_dim % tile_n == 0
    iters = k_dim // 512
    rem_k = k_dim % 512
    tail_lanes = rem_k // 16
    out_t = "float" if out_f32 else "bfloat"
    out_cast = "" if out_f32 else "bfloat"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    q4_body = _q4_loop_block(iters, rem_k)
    q3_body = _q3_loop_block("eid - n_hot", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint N = {n_dim}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_N = {tile_n}u;
    constexpr uint RPS = {rows_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    const uint n_hot = n_hot_buf[0];
    {x_row_expr}

    const uint out_row = n_tile * TILE_N + sg * RPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float res[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) res[r] = 0.0f;

    if (eid < n_hot) {{
        {q4_body}
    }} else {{
        {q3_body}
    }}

    device {out_t}* dst = out + size_t(m) * N + out_row;
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        float v = simd_sum(res[r]);
        if (sl == 0u) dst[r] = {out_cast}(v);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_qmv_mix_k{k_dim}_n{n_dim}_r{rows_per_sg}_s{num_sgs}_ld{lhs_div}_f32{int(out_f32)}",
        input_names=["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"],
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_mixed_gate_up_act_kernel(
    k_dim: int,
    interm_dim: int,
    *,
    act: str = "silu",
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    lhs_div: int = 8,
) -> Any:
    """Zero-sync mixed-bit Q4_g64 + Q3_g64 fused gate_up + (SiLU | GeGLU) kernel for M <= 16 (`K % 64 == 0`)."""
    act_norm = _normalize_act(act)
    tile_i = pairs_per_sg * num_sgs
    assert k_dim > 0 and k_dim % 64 == 0 and interm_dim % tile_i == 0
    iters = k_dim // 512
    rem_k = k_dim % 512
    tail_lanes = rem_k // 16
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    q4_body = _q4_gate_up_loop_block(iters, rem_k)
    q3_body = _q3_gate_up_loop_block("eid - n_hot", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint I = {interm_dim}u;
    constexpr uint N2 = {2 * interm_dim}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_I = {tile_i}u;
    constexpr uint PPS = {pairs_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint i_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    const uint n_hot = n_hot_buf[0];
    {x_row_expr}

    const uint out_row = i_tile * TILE_I + sg * PPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float g_res[PPS];
    float u_res[PPS];
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{ g_res[r] = 0.0f; u_res[r] = 0.0f; }}

    if (eid < n_hot) {{
        {q4_body}
    }} else {{
        {q3_body}
    }}

    device bfloat* dst = out + size_t(m) * I + out_row;
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{
        float gv = simd_sum(g_res[r]);
        float uv = simd_sum(u_res[r]);
        if (sl == 0u) {{
            dst[r] = bfloat({act_fn}(float(bfloat(gv))) * float(bfloat(uv)));
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_gu_{act_norm}_mix_k{k_dim}_i{interm_dim}_p{pairs_per_sg}_s{num_sgs}_ld{lhs_div}",
        input_names=["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"],
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


def moe_qmv_uniform_switch_glu(
    x: mx.array,
    gu_w: mx.array,
    gu_s: mx.array,
    gu_b: mx.array,
    dn_w: mx.array,
    dn_s: mx.array,
    dn_b: mx.array,
    experts: mx.array,
    *,
    bits: int,
    k_dim: int,
    interm_dim: int,
    act: str = "silu",
) -> mx.array:
    """Drop-in zero-SRAM Metal v2 SwitchGLU for unmodified uniform Q3/Q4 MoE (`M <= DEFAULT_MOE_QMV_MAX_M`).

    Automatically selects fused `gate_up + act` for `M <= 16` (`B <= 2`) and unfused `gate_up` +
    `act` + `down` for `16 < M <= DEFAULT_MOE_QMV_MAX_M` (`B = 4..32`), skipping `argsort` / gather / scatter.
    """
    act_norm = _normalize_act(act)
    top_k = int(experts.shape[-1])
    eid_u32 = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_u32.size)
    x_flat = mx.contiguous(x.reshape(-1, k_dim))

    if m_tasks <= DEFAULT_MOE_QMV_FUSED_MAX_M:
        gu_kern = _build_uniform_gate_up_act_kernel(
            k_dim, interm_dim, bits, act=act_norm, pairs_per_sg=2, num_sgs=2, lhs_div=top_k
        )
        i_tiles = interm_dim // 4
        mid = gu_kern(
            inputs=[x_flat, gu_w, gu_s, gu_b, eid_u32],
            grid=(i_tiles * 64, m_tasks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_tasks, interm_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    else:
        gu_kern = _build_uniform_qmv_kernel(
            k_dim, 2 * interm_dim, bits, rows_per_sg=4, num_sgs=2, lhs_div=top_k
        )
        n_tiles = (2 * interm_dim) // 8
        gu = gu_kern(
            inputs=[x_flat, gu_w, gu_s, gu_b, eid_u32],
            grid=(n_tiles * 64, m_tasks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_tasks, 2 * interm_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        g, u = mx.split(gu, 2, axis=-1)
        mid = _apply_glu_act(g, u, act_norm)

    dn_kern = _build_uniform_qmv_kernel(
        interm_dim, k_dim, bits, rows_per_sg=8, num_sgs=4, lhs_div=1
    )
    dn_tiles = k_dim // 32
    down = dn_kern(
        inputs=[mid, dn_w, dn_s, dn_b, eid_u32],
        grid=(dn_tiles * 128, m_tasks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, k_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return down.reshape(*experts.shape, k_dim)


def _switch_glu_mixed_prefill_fallback(
    x_flat: mx.array,
    hot_gu: tuple[mx.array, mx.array, mx.array] | None,
    cold_gu: tuple[mx.array, mx.array, mx.array] | None,
    hot_dn: tuple[mx.array, mx.array, mx.array] | None,
    cold_dn: tuple[mx.array, mx.array, mx.array] | None,
    experts: mx.array,
    *,
    n_hot: int,
    num_experts: int,
    k_dim: int,
    interm_dim: int,
    act_norm: str,
) -> mx.array:
    """Sorted-split native `mx.gather_qmm` SwitchGLU fallback for `M > DEFAULT_MOE_QMV_MAX_M`, CPU, or disabled Metal."""
    top_k = int(experts.shape[-1])
    flat_eids = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(flat_eids.size)
    order = mx.argsort(flat_eids)
    rhs_sorted = flat_eids[order]
    lhs_sorted = (order // top_k).astype(mx.uint32)
    shared_split: int | None = (
        compute_mixed_prefill_split(rhs_sorted, n_hot)
        if (m_tasks > 0 and 0 < n_hot < num_experts)
        else None
    )
    gu = gather_qmm_mixed_prefill(
        x_flat,
        rhs_sorted,
        lhs_sorted,
        hot_tuple=hot_gu,
        cold_tuple=cold_gu,
        n_hot=n_hot,
        num_experts=num_experts,
        n_dim=2 * interm_dim,
        split=shared_split,
    )
    g, u = mx.split(gu, 2, axis=-1)
    mid = _apply_glu_act(g, u, act_norm)
    mid_lhs = mx.arange(m_tasks, dtype=mx.uint32)
    dn = gather_qmm_mixed_prefill(
        mid,
        rhs_sorted,
        mid_lhs,
        hot_tuple=hot_dn,
        cold_tuple=cold_dn,
        n_hot=n_hot,
        num_experts=num_experts,
        n_dim=k_dim,
        split=shared_split,
    )
    inv_order = mx.argsort(order).astype(mx.uint32)
    return dn[inv_order].reshape(*experts.shape, k_dim)


def moe_qmv_mixed_switch_glu(
    x: mx.array,
    gu_w_q4: mx.array | None,
    gu_s_q4: mx.array | None,
    gu_b_q4: mx.array | None,
    gu_w_q3: mx.array | None,
    gu_s_q3: mx.array | None,
    gu_b_q3: mx.array | None,
    dn_w_q4: mx.array | None,
    dn_s_q4: mx.array | None,
    dn_b_q4: mx.array | None,
    dn_w_q3: mx.array | None,
    dn_s_q3: mx.array | None,
    dn_b_q3: mx.array | None,
    experts: mx.array,
    *,
    n_hot: int,
    k_dim: int,
    interm_dim: int,
    act: str = "silu",
) -> mx.array:
    """Zero-sync mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` Metal v2 SwitchGLU (`fs-w3ie`, `fs-e3hc`).

    - `n_hot <= 0` (or `gu_w_q4 is None`): pure `Q3_g64` (`moe_qmv_uniform_switch_glu` for `M <= DEFAULT_MOE_QMV_MAX_M`,
      or sorted native `mx.gather_qmm` for `M > DEFAULT_MOE_QMV_MAX_M` / fallback).
    - `n_hot >= total_experts` (or `gu_w_q3 is None`): pure `Q4_g64` (`moe_qmv_uniform_switch_glu`
      for `M <= DEFAULT_MOE_QMV_MAX_M`, or sorted native `mx.gather_qmm` for `M > DEFAULT_MOE_QMV_MAX_M` / fallback).
    - `0 < n_hot < total_experts`:
      * `M <= DEFAULT_MOE_QMV_MAX_M` with Metal v2 active & enabled: zero-sync Metal v2 mixed-bit QMV
        (fused `gate_up + act` for `M <= 16`, unfused `gate_up` + `act` for `16 < M <= DEFAULT_MOE_QMV_MAX_M`, plus `down`).
      * `M > DEFAULT_MOE_QMV_MAX_M`, CPU, unsupported shape/dtype, or `FAST_SILICON_DISABLE_MOE_QMV_METAL=1`:
        delegates to `gather_qmm_mixed_prefill` with a single hoisted shared `split`.
    """
    act_norm = _normalize_act(act)
    top_k = int(experts.shape[-1])
    eid_u32 = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_u32.size)
    if m_tasks == 0:
        return mx.zeros((*experts.shape, int(k_dim)), dtype=x.dtype)
    x_flat = mx.contiguous(x.reshape(-1, k_dim))
    metal_disabled = os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1"

    n_q4 = int(gu_w_q4.shape[0]) if gu_w_q4 is not None else 0
    n_q3 = int(gu_w_q3.shape[0]) if gu_w_q3 is not None else 0
    total_experts = n_q4 + n_q3
    n_hot_i = int(n_hot)

    if n_hot_i <= 0 or gu_w_q4 is None or n_q4 == 0:
        if (
            gu_w_q3 is None
            or gu_s_q3 is None
            or gu_b_q3 is None
            or dn_w_q3 is None
            or dn_s_q3 is None
            or dn_b_q3 is None
        ):
            raise ValueError("Q3 weight/scale/bias tensors are required when n_hot <= 0")
        if (
            not metal_disabled
            and supports_moe_qmv_metal(
                bits=3,
                group_size=64,
                k_dim=k_dim,
                n_dim=2 * interm_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
            )
            and supports_moe_qmv_metal(
                bits=3,
                group_size=64,
                k_dim=interm_dim,
                n_dim=k_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
            )
        ):
            return moe_qmv_uniform_switch_glu(
                x,
                gu_w_q3,
                gu_s_q3,
                gu_b_q3,
                dn_w_q3,
                dn_s_q3,
                dn_b_q3,
                experts,
                bits=3,
                k_dim=k_dim,
                interm_dim=interm_dim,
                act=act_norm,
            )
        return _switch_glu_mixed_prefill_fallback(
            x_flat,
            None,
            (gu_w_q3, gu_s_q3, gu_b_q3),
            None,
            (dn_w_q3, dn_s_q3, dn_b_q3),
            experts,
            n_hot=0,
            num_experts=n_q3,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act_norm=act_norm,
        )

    if n_hot_i >= total_experts or gu_w_q3 is None or n_q3 == 0:
        if (
            gu_w_q4 is None
            or gu_s_q4 is None
            or gu_b_q4 is None
            or dn_w_q4 is None
            or dn_s_q4 is None
            or dn_b_q4 is None
        ):
            raise ValueError("Q4 weight/scale/bias tensors are required when n_hot >= total_experts")
        if (
            not metal_disabled
            and supports_moe_qmv_metal(
                bits=4,
                group_size=64,
                k_dim=k_dim,
                n_dim=2 * interm_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
            )
            and supports_moe_qmv_metal(
                bits=4,
                group_size=64,
                k_dim=interm_dim,
                n_dim=k_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
            )
        ):
            return moe_qmv_uniform_switch_glu(
                x,
                gu_w_q4,
                gu_s_q4,
                gu_b_q4,
                dn_w_q4,
                dn_s_q4,
                dn_b_q4,
                experts,
                bits=4,
                k_dim=k_dim,
                interm_dim=interm_dim,
                act=act_norm,
            )
        return _switch_glu_mixed_prefill_fallback(
            x_flat,
            (gu_w_q4, gu_s_q4, gu_b_q4),
            None,
            (dn_w_q4, dn_s_q4, dn_b_q4),
            None,
            experts,
            n_hot=n_q4,
            num_experts=n_q4,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act_norm=act_norm,
        )

    if (
        gu_s_q4 is None
        or gu_b_q4 is None
        or gu_s_q3 is None
        or gu_b_q3 is None
        or dn_w_q4 is None
        or dn_s_q4 is None
        or dn_b_q4 is None
        or dn_w_q3 is None
        or dn_s_q3 is None
        or dn_b_q3 is None
    ):
        raise ValueError("Both Q4 and Q3 weight/scale/bias tensors are required for mixed-bit dispatch")
    if n_q4 < n_hot_i or int(dn_w_q4.shape[0]) < n_hot_i:
        raise ValueError(
            f"Q4 expert count ({n_q4}, {int(dn_w_q4.shape[0])}) must be >= n_hot ({n_hot_i})"
        )

    if (
        not metal_disabled
        and supports_moe_qmv_metal(
            bits=(4, 3),
            group_size=64,
            k_dim=k_dim,
            n_dim=2 * interm_dim,
            m_tasks=m_tasks,
            dtype=x_flat.dtype,
        )
        and supports_moe_qmv_metal(
            bits=(4, 3),
            group_size=64,
            k_dim=interm_dim,
            n_dim=k_dim,
            m_tasks=m_tasks,
            dtype=x_flat.dtype,
        )
    ):
        n_hot_buf = _n_hot_u32_buf(n_hot_i)
        if m_tasks <= DEFAULT_MOE_QMV_FUSED_MAX_M:
            gu_kern = _build_mixed_gate_up_act_kernel(
                k_dim, interm_dim, act=act_norm, pairs_per_sg=2, num_sgs=2, lhs_div=top_k
            )
            i_tiles = interm_dim // 4
            mid = gu_kern(
                inputs=[x_flat, gu_w_q4, gu_s_q4, gu_b_q4, gu_w_q3, gu_s_q3, gu_b_q3, eid_u32, n_hot_buf],
                grid=(i_tiles * 64, m_tasks, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(m_tasks, interm_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        else:
            gu_kern = _build_mixed_qmv_kernel(
                k_dim, 2 * interm_dim, rows_per_sg=4, num_sgs=2, lhs_div=top_k
            )
            n_tiles = (2 * interm_dim) // 8
            gu = gu_kern(
                inputs=[x_flat, gu_w_q4, gu_s_q4, gu_b_q4, gu_w_q3, gu_s_q3, gu_b_q3, eid_u32, n_hot_buf],
                grid=(n_tiles * 64, m_tasks, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(m_tasks, 2 * interm_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
            g, u = mx.split(gu, 2, axis=-1)
            mid = _apply_glu_act(g, u, act_norm)

        dn_kern = _build_mixed_qmv_kernel(
            interm_dim, k_dim, rows_per_sg=8, num_sgs=4, lhs_div=1
        )
        dn_tiles = k_dim // 32
        down = dn_kern(
            inputs=[mid, dn_w_q4, dn_s_q4, dn_b_q4, dn_w_q3, dn_s_q3, dn_b_q3, eid_u32, n_hot_buf],
            grid=(dn_tiles * 128, m_tasks, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, k_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return down.reshape(*experts.shape, k_dim)

    return _switch_glu_mixed_prefill_fallback(
        x_flat,
        (gu_w_q4, gu_s_q4, gu_b_q4),
        (gu_w_q3, gu_s_q3, gu_b_q3),
        (dn_w_q4, dn_s_q4, dn_b_q4),
        (dn_w_q3, dn_s_q3, dn_b_q3),
        experts,
        n_hot=n_hot_i,
        num_experts=total_experts,
        k_dim=k_dim,
        interm_dim=interm_dim,
        act_norm=act_norm,
    )


def compute_mixed_prefill_split(rhs_sorted: mx.array, n_hot: int) -> int:
    """Compute the `[0, n_hot)` hot-task boundary count once for sorted `rhs_sorted` (1 host sync).

    Pass the returned scalar as `split=` to both `gate_up` and `down` `gather_qmm_mixed_prefill`
    calls on the same `rhs_sorted` to cut GPU->CPU host syncs in half with 0.0 ULP drift.
    """
    m_tasks = int(rhs_sorted.size)
    n_hot_i = int(n_hot)
    if m_tasks == 0 or n_hot_i <= 0:
        return 0
    rhs_u32 = rhs_sorted.astype(mx.uint32)
    n_hot_u32 = mx.array(n_hot_i, dtype=mx.uint32)
    return int(mx.sum(rhs_u32 < n_hot_u32).item())  # guard: allow-eval


def _align_qmm_tuple_dtype(
    wt: tuple[mx.array, mx.array, mx.array] | None,
    target_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Align affine `(weight, scales, biases)` scale/bias dtype to `target_dtype` for 16-bit activations.

    Prevents MLX mixed `bfloat16` activation x `float16` scales from silently promoting
    `mx.gather_qmm` to `float32` (BUG-2).
    """
    if wt is None or target_dtype not in (mx.bfloat16, mx.float16):
        return wt
    w, s, b = wt
    if s.dtype != target_dtype:
        s = s.astype(target_dtype)
    if b is not None and b.dtype != target_dtype:
        b = b.astype(target_dtype)
    return (w, s, b)


def gather_qmm_mixed_prefill(
    x_flat: mx.array,
    rhs_sorted: mx.array,
    lhs_sorted: mx.array,
    *,
    hot_tuple: tuple[mx.array, mx.array, mx.array] | None,
    cold_tuple: tuple[mx.array, mx.array, mx.array] | None,
    n_hot: int,
    num_experts: int,
    n_dim: int,
    group_size: int = 64,
    hot_bits: int = 4,
    cold_bits: int = 3,
    mode: str = "affine",
    split: int | None = None,
) -> mx.array:
    """Bit-exact sorted-split native `mx.gather_qmm` for uniform or mixed-bit MoE prefill (`fs-p2m7`).

    Since `rhs_sorted` is already sorted by expert ID (`[0, n_hot)` hot, `[n_hot, E)` cold),
    a single scalar boundary split dispatches ONLY hot tasks to `hot_bits` and ONLY cold tasks
    to `cold_bits` — eliminating the 2x duplicate compute of masked dual-call dispatch while
    running 0.86x vs uniform Q3 (2.08x faster than dual-call MLX) with 0.0 parity error.
    Pass `split=compute_mixed_prefill_split(rhs_sorted, n_hot)` to reuse one sync across
    `gate_up` + `down` projections on identical `rhs_sorted`.
    """
    m_tasks = int(rhs_sorted.size)
    out_dtype = x_flat.dtype
    if m_tasks == 0:
        return mx.zeros((0, int(n_dim)), dtype=out_dtype)

    hot_aligned = _align_qmm_tuple_dtype(hot_tuple, out_dtype)
    cold_aligned = _align_qmm_tuple_dtype(cold_tuple, out_dtype)

    x_in = x_flat[:, None, :]
    lhs_u32 = lhs_sorted.astype(mx.uint32)
    rhs_u32 = rhs_sorted.astype(mx.uint32)

    if n_hot <= 0:
        if cold_aligned is None:
            raise ValueError("cold_tuple required when n_hot <= 0")
        out = mx.gather_qmm(
            x_in,
            *cold_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=cold_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    if n_hot >= num_experts:
        if hot_aligned is None:
            raise ValueError("hot_tuple required when n_hot >= num_experts")
        out = mx.gather_qmm(
            x_in,
            *hot_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=hot_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    if hot_aligned is None or cold_aligned is None:
        raise ValueError("Both hot_tuple and cold_tuple required for mixed-bit dispatch")

    n_hot_u32 = mx.array(int(n_hot), dtype=mx.uint32)
    if split is None:
        split_idx = int(mx.sum(rhs_u32 < n_hot_u32).item())  # guard: allow-eval
    else:
        if isinstance(split, bool):
            raise ValueError(f"split must be an int in [0, {m_tasks}], got {split!r}")
        split_idx = int(split)
        if split_idx < 0 or split_idx > m_tasks:
            raise ValueError(f"split must lie in [0, {m_tasks}], got {split_idx}")
    if split_idx <= 0:
        out = mx.gather_qmm(
            x_in,
            *cold_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32 - n_hot_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=cold_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)
    if split_idx >= m_tasks:
        out = mx.gather_qmm(
            x_in,
            *hot_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=hot_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    yh = mx.gather_qmm(
        x_in,
        *hot_aligned,
        lhs_indices=lhs_u32[:split_idx],
        rhs_indices=rhs_u32[:split_idx],
        sorted_indices=True,
        group_size=group_size,
        bits=hot_bits,
        mode=mode,
    ).squeeze(1)
    yc = mx.gather_qmm(
        x_in,
        *cold_aligned,
        lhs_indices=lhs_u32[split_idx:],
        rhs_indices=rhs_u32[split_idx:] - n_hot_u32,
        sorted_indices=True,
        group_size=group_size,
        bits=cold_bits,
        mode=mode,
    ).squeeze(1)
    if yh.dtype != out_dtype:
        yh = yh.astype(out_dtype)
    if yc.dtype != out_dtype:
        yc = yc.astype(out_dtype)
    return mx.concatenate([yh, yc], axis=0)

