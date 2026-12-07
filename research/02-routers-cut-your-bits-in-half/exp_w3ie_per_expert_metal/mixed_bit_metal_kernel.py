#!/usr/bin/env python3
"""Zero-Sync Offline-Permuted Mixed-Bit (Q4_g64 hot + Q3_g64 cold) Metal gather_qmm Kernels (v2).

Silicon-tuned for Apple9 (M4 Pro) & Apple10 (M5):
  - ZERO threadgroup memory, ZERO threadgroup_barrier() -> maximum hardware occupancy!
  - VPT = 16 elements/lane (BLK = 512): K=2048 runs in 4 iterations; K=512 (down_proj) in 1 iteration (0 loop)!
  - Shift-free prescaled activation dot-product (both Q4 and Q3):
      * Q4: 64-bit uint2 (4 x uint16_t) coalesced loads (256B/SIMD), mask+FMA with zero bit-shifts.
      * Q3: 3 x uint16_t (6B/lane = 192B/SIMD = 75% of Q4 bytes!) coalesced loads, byte-masked FMA
        with zero bit-shifts and zero simd_shuffle stalls.
  - Uniform threadgroup-level branch on `eid < n_hot` -> 0% SIMD warp divergence.
  - Fused `mixed_q4_q3_gate_up_swiglu`: computes (gate, up) pairs sharing prescaled x registers and
    applies SiLU(gate)*up directly before writing [M, I], eliminating intermediate DRAM + launch.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn


_MIXED_V2_HEADER = r"""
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

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// Shift-free 16-element Q4 dot product from uint2 (4 x uint16_t) using prescaled x[16].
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

// Shift-free 16-element Q3 dot product from 3 x uint16_t (6 bytes = 2 x 8-val packs)
// using prescaled x3[20] (10 floats per 8-value pack: x0, s1, s2, s2h, s3, s4, s5, s5h, s6, s7).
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


@lru_cache(maxsize=64)
def _build_mixed_gather_qmm_kernel(
    K: int,
    N: int,
    *,
    rows_per_sg: int = 4,
    num_sgs: int = 2,
    use_lhs_idx: bool = False,
    lhs_div: int = 1,
    m_on_x: bool = False,
    bf16_xsh: bool = True,  # kept for API compatibility (v2 uses 0B TG SRAM!)
    out_f32: bool = False,
):
    """v2 Single-launch zero-sync Q4_g64 + Q3_g64 gather_qmm kernel (0B TG SRAM, VPT=16)."""
    assert K % 512 == 0, f"K={K} must be a multiple of 512"
    tile_n = rows_per_sg * num_sgs
    assert N % tile_n == 0, f"N={N} must be divisible by tile_n={tile_n}"
    assert rows_per_sg in (2, 4, 8), f"rows_per_sg={rows_per_sg} must be 2, 4, or 8"

    iters = K // 512
    in_w4_b = K // 2           # bytes per row in Q4
    in_w3_b = (K * 3) // 8     # bytes per row in Q3
    in_g = K // 64
    out_t = "float" if out_f32 else "bfloat"
    out_cast = "" if out_f32 else "bfloat"

    if m_on_x:
        tg_coords = """
    const uint m = threadgroup_position_in_grid.x;
    const uint n_tile = threadgroup_position_in_grid.y;
"""
    else:
        tg_coords = """
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
"""

    if use_lhs_idx:
        x_row_expr = "const uint x_row = lhs_idx[m];"
    elif lhs_div == 1:
        x_row_expr = "const uint x_row = m;"
    else:
        x_row_expr = f"const uint x_row = m / {lhs_div}u;"

    source = f"""
    constexpr uint K = {K}u;
    constexpr uint N = {N}u;
    constexpr uint ITERS = {iters}u;
    constexpr size_t IN_W4_B = {in_w4_b}u;
    constexpr size_t IN_W3_B = {in_w3_b}u;
    constexpr size_t IN_G = {in_g}u;
    constexpr uint TILE_N = {tile_n}u;
    constexpr uint RPS = {rows_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    {tg_coords}

    const uint eid = expert_ids[m];
    const uint n_hot = n_hot_buf[0];
    {x_row_expr}

    const uint out_row = n_tile * TILE_N + sg * RPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float res[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) res[r] = 0.0f;

    if (eid < n_hot) {{
        const size_t e_row = size_t(eid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q4) + e_row * IN_W4_B + sl * 8u;
        auto sp = s_q4 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q4 + e_row * IN_G + (sl >> 2u);

        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);

            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint2 w64 = *_as_u32x2(ws + size_t(r) * IN_W4_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q4_16_prescaled(w64, xp), metal::fma(bv, sx, res[r]));
            }}
            ws += 256u;
            sp += 8u;
            bp += 8u;
        }}
    }} else {{
        const uint cid = eid - n_hot;
        const size_t e_row = size_t(cid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q3) + e_row * IN_W3_B + sl * 6u;
        auto sp = s_q3 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q3 + e_row * IN_G + (sl >> 2u);

        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);

            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                auto w16 = _as_u16(ws + size_t(r) * IN_W3_B);
                uint16_t u0 = w16[0], u1 = w16[1], u2 = w16[2];
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q3_16_prescaled(u0, u1, u2, x3), metal::fma(bv, sx, res[r]));
            }}
            ws += 192u;
            sp += 8u;
            bp += 8u;
        }}
    }}

    device {out_t}* dst = out + size_t(m) * N + out_row;
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        float v = simd_sum(res[r]);
        if (sl == 0u) dst[r] = {out_cast}(v);
    }}
    """
    in_names = ["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"]
    if use_lhs_idx:
        in_names.append("lhs_idx")
    return mx.fast.metal_kernel(
        name=f"mixed_v2_qmm_k{K}_n{N}_r{rows_per_sg}_s{num_sgs}_li{int(use_lhs_idx)}_ld{lhs_div}_mx{int(m_on_x)}_f32{int(out_f32)}",
        input_names=in_names,
        output_names=["out"],
        header=_MIXED_V2_HEADER,
        source=source,
    )


@lru_cache(maxsize=32)
def _build_mixed_gate_up_swiglu_kernel(
    K: int = 2048,
    I: int = 512,
    *,
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    use_lhs_idx: bool = False,
    lhs_div: int = 8,
    m_on_x: bool = False,
    bf16_xsh: bool = True,  # kept for API compatibility (v2 uses 0B TG SRAM!)
):
    """v2 Single-launch fused Mixed-Bit Gate+Up+SwiGLU (0B TG SRAM, VPT=16, shift-free)."""
    assert K % 512 == 0
    tile_i = pairs_per_sg * num_sgs
    assert I % tile_i == 0
    assert pairs_per_sg in (2, 4)

    iters = K // 512
    in_w4_b = K // 2
    in_w3_b = (K * 3) // 8
    in_g = K // 64

    if m_on_x:
        tg_coords = """
    const uint m = threadgroup_position_in_grid.x;
    const uint i_tile = threadgroup_position_in_grid.y;
"""
    else:
        tg_coords = """
    const uint i_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
"""

    if use_lhs_idx:
        x_row_expr = "const uint x_row = lhs_idx[m];"
    elif lhs_div == 1:
        x_row_expr = "const uint x_row = m;"
    else:
        x_row_expr = f"const uint x_row = m / {lhs_div}u;"

    source = f"""
    constexpr uint K = {K}u;
    constexpr uint I = {I}u;
    constexpr uint N2 = {2 * I}u;
    constexpr uint ITERS = {iters}u;
    constexpr size_t IN_W4_B = {in_w4_b}u;
    constexpr size_t IN_W3_B = {in_w3_b}u;
    constexpr size_t IN_G = {in_g}u;
    constexpr uint TILE_I = {tile_i}u;
    constexpr uint PPS = {pairs_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    {tg_coords}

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
        const size_t e_g = size_t(eid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q4) + e_g * IN_W4_B + sl * 8u;
        auto wsu = _as_u8(w_q4) + e_u * IN_W4_B + sl * 8u;
        auto spg = s_q4 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q4 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q4 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q4 + e_u * IN_G + (sl >> 2u);

        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);

            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                uint2 wg = *_as_u32x2(wsg + size_t(r) * IN_W4_B);
                float svg = float(*(spg + size_t(r) * IN_G));
                float bvg = float(*(bpg + size_t(r) * IN_G));
                g_res[r] = metal::fma(svg, dot_q4_16_prescaled(wg, xp), metal::fma(bvg, sx, g_res[r]));

                uint2 wu = *_as_u32x2(wsu + size_t(r) * IN_W4_B);
                float svu = float(*(spu + size_t(r) * IN_G));
                float bvu = float(*(bpu + size_t(r) * IN_G));
                u_res[r] = metal::fma(svu, dot_q4_16_prescaled(wu, xp), metal::fma(bvu, sx, u_res[r]));
            }}
            wsg += 256u; wsu += 256u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }}
    }} else {{
        const uint cid = eid - n_hot;
        const size_t e_g = size_t(cid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q3) + e_g * IN_W3_B + sl * 6u;
        auto wsu = _as_u8(w_q3) + e_u * IN_W3_B + sl * 6u;
        auto spg = s_q3 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q3 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q3 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q3 + e_u * IN_G + (sl >> 2u);

        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);

            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                auto wg16 = _as_u16(wsg + size_t(r) * IN_W3_B);
                float svg = float(*(spg + size_t(r) * IN_G));
                float bvg = float(*(bpg + size_t(r) * IN_G));
                g_res[r] = metal::fma(svg, dot_q3_16_prescaled(wg16[0], wg16[1], wg16[2], x3), metal::fma(bvg, sx, g_res[r]));

                auto wu16 = _as_u16(wsu + size_t(r) * IN_W3_B);
                float svu = float(*(spu + size_t(r) * IN_G));
                float bvu = float(*(bpu + size_t(r) * IN_G));
                u_res[r] = metal::fma(svu, dot_q3_16_prescaled(wu16[0], wu16[1], wu16[2], x3), metal::fma(bvu, sx, u_res[r]));
            }}
            wsg += 192u; wsu += 192u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }}
    }}

    device bfloat* dst = out + size_t(m) * I + out_row;
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{
        float gv = simd_sum(g_res[r]);
        float uv = simd_sum(u_res[r]);
        if (sl == 0u) {{
            dst[r] = bfloat(silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
        }}
    }}
    """
    in_names = ["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"]
    if use_lhs_idx:
        in_names.append("lhs_idx")
    return mx.fast.metal_kernel(
        name=f"mixed_v2_guswiglu_k{K}_i{I}_p{pairs_per_sg}_s{num_sgs}_li{int(use_lhs_idx)}_ld{lhs_div}_mx{int(m_on_x)}",
        input_names=in_names,
        output_names=["out"],
        header=_MIXED_V2_HEADER,
        source=source,
    )


def mixed_q4_q3_gather_qmm(
    x: mx.array,
    w_q4: mx.array,
    s_q4: mx.array,
    b_q4: mx.array,
    w_q3: mx.array,
    s_q3: mx.array,
    b_q3: mx.array,
    expert_ids: mx.array,
    n_hot_buf: mx.array,
    *,
    K: int,
    N: int,
    lhs_idx: mx.array | None = None,
    lhs_div: int = 1,
    rows_per_sg: int = 4,
    num_sgs: int = 2,
    m_on_x: bool = False,
    bf16_xsh: bool = True,
    out_f32: bool = False,
) -> mx.array:
    """Invoke v2 single-launch zero-sync mixed-bit Q4_g64 + Q3_g64 gather_qmm."""
    M = int(expert_ids.size)
    eid_u32 = expert_ids.reshape(-1)
    if eid_u32.dtype != mx.uint32:
        eid_u32 = eid_u32.astype(mx.uint32)
    use_lhs = lhs_idx is not None
    kern = _build_mixed_gather_qmm_kernel(
        K, N,
        rows_per_sg=rows_per_sg,
        num_sgs=num_sgs,
        use_lhs_idx=use_lhs,
        lhs_div=lhs_div,
        m_on_x=m_on_x,
        bf16_xsh=bf16_xsh,
        out_f32=out_f32,
    )
    tile_n = rows_per_sg * num_sgs
    n_tiles = N // tile_n
    n_threads = num_sgs * 32
    inputs = [x, w_q4, s_q4, b_q4, w_q3, s_q3, b_q3, eid_u32, n_hot_buf]
    if use_lhs:
        li = lhs_idx.reshape(-1)
        if li.dtype != mx.uint32:
            li = li.astype(mx.uint32)
        inputs.append(li)
    grid = (M * n_threads, n_tiles, 1) if m_on_x else (n_tiles * n_threads, M, 1)
    return kern(
        inputs=inputs,
        grid=grid,
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32 if out_f32 else mx.bfloat16],
    )[0]


def mixed_q4_q3_gate_up_swiglu(
    x: mx.array,
    w_q4: mx.array,
    s_q4: mx.array,
    b_q4: mx.array,
    w_q3: mx.array,
    s_q3: mx.array,
    b_q3: mx.array,
    expert_ids: mx.array,
    n_hot_buf: mx.array,
    *,
    K: int = 2048,
    I: int = 512,
    lhs_idx: mx.array | None = None,
    lhs_div: int = 8,
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    m_on_x: bool = False,
    bf16_xsh: bool = True,
) -> mx.array:
    """Invoke v2 single-launch zero-sync fused mixed-bit Gate+Up+SwiGLU."""
    M = int(expert_ids.size)
    eid_u32 = expert_ids.reshape(-1)
    if eid_u32.dtype != mx.uint32:
        eid_u32 = eid_u32.astype(mx.uint32)
    use_lhs = lhs_idx is not None
    kern = _build_mixed_gate_up_swiglu_kernel(
        K, I,
        pairs_per_sg=pairs_per_sg,
        num_sgs=num_sgs,
        use_lhs_idx=use_lhs,
        lhs_div=lhs_div,
        m_on_x=m_on_x,
        bf16_xsh=bf16_xsh,
    )
    tile_i = pairs_per_sg * num_sgs
    i_tiles = I // tile_i
    n_threads = num_sgs * 32
    inputs = [x, w_q4, s_q4, b_q4, w_q3, s_q3, b_q3, eid_u32, n_hot_buf]
    if use_lhs:
        li = lhs_idx.reshape(-1)
        if li.dtype != mx.uint32:
            li = li.astype(mx.uint32)
        inputs.append(li)
    grid = (M * n_threads, i_tiles, 1) if m_on_x else (i_tiles * n_threads, M, 1)
    return kern(
        inputs=inputs,
        grid=grid,
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(M, I)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _make_dummy_q_tuple():
    return (
        mx.zeros((1,), dtype=mx.uint32),
        mx.zeros((1,), dtype=mx.bfloat16),
        mx.zeros((1,), dtype=mx.bfloat16),
    )


class ZeroSyncMixedBitSwitchGLU(nn.Module):
    """Drop-in replacement for fast_qwen4._SwitchGLU using v2 zero-sync Metal mixed-bit kernels."""

    def __init__(
        self,
        n_hot: int,
        hot_gu: tuple[mx.array, mx.array, mx.array] | None,
        hot_dn: tuple[mx.array, mx.array, mx.array] | None,
        cold_gu: tuple[mx.array, mx.array, mx.array] | None,
        cold_dn: tuple[mx.array, mx.array, mx.array] | None,
        *,
        K: int = 2048,
        I: int = 512,
        fused_swiglu_kernel: bool = True,
        sort_threshold_m: int = 64,
        dn_rows_per_sg: int = 4,
        gu_pairs_per_sg: int = 2,
        m_on_x_sorted: bool = False,
    ):
        super().__init__()
        self.n_hot = int(n_hot)
        self.K = int(K)
        self.I = int(I)
        self.fused_swiglu_kernel = bool(fused_swiglu_kernel)
        self.sort_threshold_m = int(sort_threshold_m)
        self.dn_rows_per_sg = int(dn_rows_per_sg)
        self.gu_pairs_per_sg = int(gu_pairs_per_sg)
        self.m_on_x_sorted = bool(m_on_x_sorted)
        self._gu_num_sgs = 2
        self._dn_num_sgs = 2
        self._gu_bf16_xsh = True
        self._dn_bf16_xsh = True
        self._offload = None

        self.n_hot_buf = mx.array([self.n_hot], dtype=mx.uint32)
        self.gu_w4, self.gu_s4, self.gu_b4 = hot_gu if hot_gu is not None else _make_dummy_q_tuple()
        self.dn_w4, self.dn_s4, self.dn_b4 = hot_dn if hot_dn is not None else _make_dummy_q_tuple()
        self.gu_w3, self.gu_s3, self.gu_b3 = cold_gu if cold_gu is not None else _make_dummy_q_tuple()
        self.dn_w3, self.dn_s3, self.dn_b3 = cold_dn if cold_dn is not None else _make_dummy_q_tuple()

    def _run_mid_and_down(self, x_flat: mx.array, eid_flat: mx.array, *, lhs_idx: mx.array | None, lhs_div: int, m_on_x: bool) -> mx.array:
        if self.fused_swiglu_kernel:
            mid = mixed_q4_q3_gate_up_swiglu(
                x_flat,
                self.gu_w4, self.gu_s4, self.gu_b4,
                self.gu_w3, self.gu_s3, self.gu_b3,
                eid_flat, self.n_hot_buf,
                K=self.K, I=self.I,
                lhs_idx=lhs_idx, lhs_div=lhs_div,
                pairs_per_sg=self.gu_pairs_per_sg,
                num_sgs=self._gu_num_sgs,
                m_on_x=m_on_x,
            )
        else:
            gu = mixed_q4_q3_gather_qmm(
                x_flat,
                self.gu_w4, self.gu_s4, self.gu_b4,
                self.gu_w3, self.gu_s3, self.gu_b3,
                eid_flat, self.n_hot_buf,
                K=self.K, N=2 * self.I,
                lhs_idx=lhs_idx, lhs_div=lhs_div,
                rows_per_sg=4,
                num_sgs=self._gu_num_sgs,
                m_on_x=m_on_x,
            )
            g, u = mx.split(gu, 2, axis=-1)
            mid = nn.silu(g) * u
        return mixed_q4_q3_gather_qmm(
            mid,
            self.dn_w4, self.dn_s4, self.dn_b4,
            self.dn_w3, self.dn_s3, self.dn_b3,
            eid_flat, self.n_hot_buf,
            K=self.I, N=self.K,
            lhs_idx=None, lhs_div=1,
            rows_per_sg=self.dn_rows_per_sg,
            num_sgs=self._dn_num_sgs,
            m_on_x=m_on_x,
        )

    def forward_sorted(self, x: mx.array, experts: mx.array):
        """Compatible with fast_qwen4.model.Qwen4SparseMoeBlock.components_sorted (100% zero-CPU-sync).

        Hybrid dispatch:
          - M <= 512 (T <= 64): Custom single-launch v2 Metal QMV (0.77x-0.99x of uniform Q3!).
          - M > 512  (T >  64): Single-sort clamped dual mx.gather_qmm to tap native simdgroup_matrix GEMM
            with zero CPU syncs (1.48x faster than QMV at T=256).
        """
        top_k = int(experts.shape[-1])
        flat_eid = experts.reshape(-1)
        M = int(flat_eid.size)
        order = mx.argsort(flat_eid)
        rhs = flat_eid[order]
        inv_order = mx.argsort(order).astype(mx.uint32)
        if M > 512 and 0 < self.n_hot < 256:
            xs = x[order // top_k][:, None, :]
            is_hot = rhs < self.n_hot
            # Sorted property preserved: hot stays [0..n_hot-1], cold clamped to n_hot-1 at tail;
            # cold shifted by -n_hot at tail, hot clamped to 0 at head!
            rh = mx.minimum(rhs, self.n_hot - 1)
            rc = mx.where(is_hot, mx.zeros_like(rhs), rhs - self.n_hot)
            guh = mx.gather_qmm(xs, self.gu_w4, self.gu_s4, self.gu_b4, rhs_indices=rh, sorted_indices=True, group_size=64, bits=4, mode="affine")
            gh, uh = mx.split(guh, 2, axis=-1)
            yh = mx.gather_qmm(nn.silu(gh) * uh, self.dn_w4, self.dn_s4, self.dn_b4, rhs_indices=rh, sorted_indices=True, group_size=64, bits=4, mode="affine")
            guc = mx.gather_qmm(xs, self.gu_w3, self.gu_s3, self.gu_b3, rhs_indices=rc, sorted_indices=True, group_size=64, bits=3, mode="affine")
            gc_, uc_ = mx.split(guc, 2, axis=-1)
            yc = mx.gather_qmm(nn.silu(gc_) * uc_, self.dn_w3, self.dn_s3, self.dn_b3, rhs_indices=rc, sorted_indices=True, group_size=64, bits=3, mode="affine")
            down = mx.where(is_hot[:, None, None], yh, yc)
            return down, inv_order
        lhs = (order // top_k).astype(mx.uint32)
        down = self._run_mid_and_down(x, rhs, lhs_idx=lhs, lhs_div=1, m_on_x=self.m_on_x_sorted)
        return down[:, None, :], inv_order

    def __call__(self, x: mx.array, experts: mx.array, *, exact: bool = False):
        """Compatible with fast_qwen4.model._SwitchGLU.__call__ (B=1 decode_b1 and general)."""
        top_k = int(experts.shape[-1])
        M = int(experts.size)
        if exact or M < self.sort_threshold_m:
            down = self._run_mid_and_down(
                x, experts.reshape(-1), lhs_idx=None, lhs_div=top_k, m_on_x=False
            )
            return down.reshape(*experts.shape, self.K)
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = (order // top_k).astype(mx.uint32)
        down = self._run_mid_and_down(x, rhs, lhs_idx=lhs, lhs_div=1, m_on_x=self.m_on_x_sorted)
        return down[mx.argsort(order)].reshape(*experts.shape, self.K)
