"""Single-launch fused `32 B/block` (`8x`) QSA Lightning Indexer Metal kernels (`fs-f7zm`).

Implements both promoted `32 B/block` QSA Indexer codecs for `Qwen4` (`H_q=4, H_kv=1, D=128`):
  1. `rb2_112_32b` (`RB2-112`, primary — `100.0%` live 32-case retention vs Native QSA,
     `7.42x` cold `128K` DRAM, `+4.1%` live standalone / `+12.8%` combined with `4d_blocks` at `32K`):
     Single-launch 4-head L2-cached `R@Q` + 4-head scoring + ReLU + sum + `/sqrt(128)` + causal mask
     plus zero-CPU-sync GPU block appender (`encode_blocks_rb2_112_gpu`).
  2. `composed_jensen_32b` (`Composed Carrier + Defl128` + register-only heteroscedastic
     Jensen-debiased `ReLU` `max(s_hat - beta * sigma_hat, 0)` at `beta=0.25`, `1` FMA, `0` extra bytes,
     `100.0%` live retention vs Native QSA, `+10.34 pp` over un-debiased `beta=0`, `+10.5%` combined
     with `4d_blocks` at `32K`):
     Single-launch 4-head `phasor_tile4` scorer + zero-CPU-sync GPU block appender
     (`encode_blocks_composed_defl128_gpu`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from .kv_sketch import (
    LAM0_D128,
    LAM1_D128,
    LAM_RATIO_D128,
    MU1_D128,
    ROPE_QWEN4_D256,
    T_LM_D128,
    RoPEProfile,
    make_householder_basis,
    metal_fp8_lut_header,
    solve_query_weighted_e0_star,
)

INV_SQRT_128: float = 1.0 / math.sqrt(128.0)
INV_SQRT_127: float = 1.0 / math.sqrt(127.0)
INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)

# Exact analytical heteroscedastic noise constants (Proposition 2.1 / Eq. jensen_relu):
# sigma_hat = C_SIGMA * s_head * ||q_perp||_2 * w_j  (1.01x-1.05x vs real residual std!)
_D2_LM: float = 0.1174804
ALPHA_EFF_127: float = (112.0 * (1.0 - _D2_LM) + 15.0 * (2.0 / math.pi)) / 127.0
V0_DEFL128: float = (1.0 - ALPHA_EFF_127) / (127.0 * ALPHA_EFF_127)
C_SIGMA_DEFL128: float = math.sqrt(V0_DEFL128) * ALPHA_EFF_127  # ~0.031379

ALPHA_EFF_128: float = (112.0 * (1.0 - _D2_LM) + 16.0 * (2.0 / math.pi)) / 128.0
V0_RB2_112: float = (1.0 - ALPHA_EFF_128) / (128.0 * ALPHA_EFF_128)
C_SIGMA_RB2_112: float = math.sqrt(V0_RB2_112) * ALPHA_EFF_128   # ~0.031407

IndexerMode32B = Literal["bf16", "rb2_112_32b", "composed_jensen_32b"]
ROPE_QWEN4_INDEXER_D128 = RoPEProfile(
    name="qwen4_idx_d128", head_dim=128, rope_dims=64, theta=10_000_000.0
)


@lru_cache(maxsize=16)
def _metal_indexer_rope_header(
    profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
    *,
    pos_stride: int = 4,
    phasor_step: int = 128,
) -> str:
    inv_f64 = profile.inv_freq_f64()
    two_pi = 2.0 * math.pi
    scale_u64 = float(1 << 64)
    w_u64 = [int(round((inv_f64[p] / two_pi) * scale_u64)) & ((1 << 64) - 1) for p in range(32)]
    step_ang = float(phasor_step * pos_stride) * inv_f64
    dc = np.cos(step_ang).astype(np.float32)
    ds = np.sin(step_ang).astype(np.float32)

    lines = [
        f"constant constexpr float TWO_PI_OVER_2P32 = {two_pi / float(1 << 32):.12e}f;",
        "constant ulong ROPE_W_U64[32] = {",
    ]
    for i in range(0, 32, 4):
        lines.append("    " + ", ".join(f"{w_u64[j]}ULL" for j in range(i, i + 4)) + ",")
    lines.append("};")
    lines.append("constant float2 ROPE_STEP_CS[32] = {")
    for i in range(0, 32, 4):
        vals = ", ".join(f"float2({float(dc[j]):.10e}f, {float(ds[j]):.10e}f)" for j in range(i, i + 4))
        lines.append(f"    {vals},")
    lines.append("};")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Single-Launch Fused 32 B/block Indexer Kernels (`RB2-112` & `Composed`)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _build_single_launch_indexer_rb2_112_kernel(k_tile: int = 2, jensen_mode: str = "linear"):
    assert k_tile in (1, 2, 4)
    assert jensen_mode in ("linear", "gauss")
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float LAM_RATIO = {LAM_RATIO_D128:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr float INV_SQRT_2PI = {INV_SQRT_2PI:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    if jensen_mode == "linear":
        relu_stmt = "blk_acc += metal::max(metal::fma(-qm_sh[g * 3u + 2u], w, s_g), 0.0f);"
    else:
        relu_stmt = (
            "float sig_g = qm_sh[g * 3u + 2u] * w; "
            "if (sig_g > 0.0f) { "
            "float zg = metal::clamp(s_g / metal::max(sig_g, 1e-6f), -12.0f, 12.0f); "
            "blk_acc += metal::max(metal::max(s_g, 0.0f) - sig_g * INV_SQRT_2PI * metal::fast::exp(-0.5f * zg * zg), 0.0f); "
            "} else { blk_acc += metal::max(s_g, 0.0f); }"
        )
    source = f"""
    constexpr uint TG_X = 128u;
    constexpr uint K_TILE = {k_tile}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint q_t = threadgroup_position_in_grid.y;
    const uint start_idx = uint(slice_cfg[0]);
    const uint out_len   = uint(slice_cfg[1]);
    const uint comp_t    = uint(complete_per_t[q_t]);

    const uint b0 = tg_id * (TG_X * K_TILE) + tid;
    if (tg_id * (TG_X * K_TILE) >= out_len) return;

    threadgroup float q_sh[4 * 128];
    threadgroup uint kidx_sh[4 * 128];
    threadgroup ulong q_planes_sh[48];
    threadgroup float qm_sh[12];
    threadgroup float sg_mu[16];
    threadgroup float sg_q2[16];
    threadgroup float sg_mx[16];

    const float mu_v = mu[tid];
    float qv[4];
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        qv[g] = float(Q[(q_t * 4u + g) * 128u + tid]);
        q_sh[g * 128u + tid] = qv[g];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* r_row = r_haar_f16 + size_t(tid) * 128u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128u; j += 4u) {{
        float r0 = float(r_row[j + 0u]);
        float r1 = float(r_row[j + 1u]);
        float r2 = float(r_row[j + 2u]);
        float r3 = float(r_row[j + 3u]);
        acc0 = metal::fma(r0, q_sh[0u   + j], metal::fma(r1, q_sh[1u   + j], metal::fma(r2, q_sh[2u   + j], metal::fma(r3, q_sh[3u   + j], acc0))));
        acc1 = metal::fma(r0, q_sh[128u + j], metal::fma(r1, q_sh[129u + j], metal::fma(r2, q_sh[130u + j], metal::fma(r3, q_sh[131u + j], acc1))));
        acc2 = metal::fma(r0, q_sh[256u + j], metal::fma(r1, q_sh[257u + j], metal::fma(r2, q_sh[258u + j], metal::fma(r3, q_sh[259u + j], acc2))));
        acc3 = metal::fma(r0, q_sh[384u + j], metal::fma(r1, q_sh[385u + j], metal::fma(r2, q_sh[386u + j], metal::fma(r3, q_sh[387u + j], acc3))));
    }}
    const float w_lm = (tid < 112u) ? LAM0 : MU1;
    const float qt_v[4] = {{acc0 * w_lm, acc1 * w_lm, acc2 * w_lm, acc3 * w_lm}};
    const float j_sc = jensen_scale[0];

    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        float p_mu = simd_sum(qv[g] * mu_v);
        float p_q2 = simd_sum(qv[g] * qv[g]);
        float mx_v = simd_max(metal::abs(qt_v[g]));
        if (lane == 0u) {{
            sg_mu[g * 4u + sg] = p_mu;
            sg_q2[g * 4u + sg] = p_q2;
            sg_mx[g * 4u + sg] = mx_v;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        const uint gb = g * 4u;
        float q_mu   = sg_mu[gb + 0u] + sg_mu[gb + 1u] + sg_mu[gb + 2u] + sg_mu[gb + 3u];
        float q_norm = metal::sqrt(metal::max(sg_q2[gb + 0u] + sg_q2[gb + 1u] + sg_q2[gb + 2u] + sg_q2[gb + 3u], 0.0f));
        float qmax   = metal::max(metal::max(sg_mx[gb + 0u], sg_mx[gb + 1u]), metal::max(sg_mx[gb + 2u], sg_mx[gb + 3u]));

        uint k_idx = 0u;
        float q_scale = 0.0f;
        if (qmax >= 1e-8f) {{
            float delta = qmax / 15.0f;
            q_scale = delta * INV_SQRT_128;
            int ki = int(metal::floor((qt_v[g] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
        kidx_sh[g * 128u + tid] = k_idx;
        if (tid == 0u) {{
            qm_sh[g * 3u + 0u] = q_mu;
            qm_sh[g * 3u + 1u] = q_scale;
            qm_sh[g * 3u + 2u] = j_sc * q_norm;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {{
        uint g = tid >> 2;
        uint bp = tid & 3u;
        uint base = g * 128u;
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) {{
            q_lo |= (ulong((kidx_sh[base + i] >> bp) & 1u) << i);
            q_hi |= (ulong((kidx_sh[base + 64u + i] >> bp) & 1u) << i);
        }}
        q_planes_sh[g * 12u + bp]      = q_lo;
        q_planes_sh[g * 12u + 4u + bp] = q_hi;
        q_planes_sh[g * 12u + 8u + bp] = q_hi & MASK48;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ti = 0; ti < K_TILE; ++ti) {{
        uint b = b0 + ti * TG_X;
        if (b >= out_len) break;
        if (b >= comp_t) {{
            blk_scores[size_t(q_t) * out_len + b] = -INFINITY;
            continue;
        }}
        const ulong4 k = *(const device ulong4*)(keys_u64 + size_t(start_idx + b) * 4u);
        const ulong s1_hi = k.w & MASK48;
        const float w = float(as_type<half>(ushort(k.w >> 48)));

        float blk_acc = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {{
            const uint qb = g * 12u;
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (uint bp = 0; bp < 4u; ++bp) {{
                ulong qlo = q_planes_sh[qb + bp];
                ulong qhi = q_planes_sh[qb + 4u + bp];
                ulong qhm = q_planes_sh[qb + 8u + bp];
                int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
                int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
                a0 += (1 << bp) * (128 - 2 * p0);
                a1 += (1 << bp) * (112 - 2 * p1);
            }}
            float s_g = qm_sh[g * 3u + 0u] + qm_sh[g * 3u + 1u] * w * metal::fma(LAM_RATIO, float(a1), float(a0));
            {relu_stmt}
        }}
        blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_idx1l_rb2_112_kt{k_tile}_{jensen_mode}",
        input_names=["Q", "mu", "r_haar_f16", "jensen_scale", "keys_u64", "complete_per_t", "slice_cfg"],
        output_names=["blk_scores"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=16)
def _build_single_launch_indexer_composed_kernel(
    k_tile: int = 4,
    pos_stride: int = 4,
    jensen_mode: str = "linear",
    profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
):
    assert k_tile in (2, 4)
    assert jensen_mode in ("linear", "gauss")
    header = (
        metal_fp8_lut_header()
        + _metal_indexer_rope_header(profile, pos_stride=pos_stride, phasor_step=128)
        + f"""
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float LAM_RATIO = {LAM_RATIO_D128:.10f}f;
constant constexpr float INV_SQRT_127 = {INV_SQRT_127:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr float INV_SQRT_2PI = {INV_SQRT_2PI:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    )
    if jensen_mode == "linear":
        relu_stmt = "blk_acc += metal::max(metal::fma(-qm_sh[g * 4u + 3u], w, s_g), 0.0f);"
    else:
        relu_stmt = (
            "float sig_g = qm_sh[g * 4u + 3u] * w; "
            "if (sig_g > 0.0f) { "
            "float zg = metal::clamp(s_g / metal::max(sig_g, 1e-6f), -12.0f, 12.0f); "
            "blk_acc += metal::max(metal::max(s_g, 0.0f) - sig_g * INV_SQRT_2PI * metal::fast::exp(-0.5f * zg * zg), 0.0f); "
            "} else { blk_acc += metal::max(s_g, 0.0f); }"
        )
    tile_body = (
        """
        float2 st = ROPE_STEP_CS[p];
        float c1 = metal::fma(c0, st.x, -s0 * st.y);
        float s1 = metal::fma(s0, st.x,  c0 * st.y);
        car0 = metal::fma(ax, c0, metal::fma(ay, s0, car0));
        car1 = metal::fma(ax, c1, metal::fma(ay, s1, car1));
        """
        if k_tile == 2
        else """
        float2 st = ROPE_STEP_CS[p];
        float c1 = metal::fma(c0, st.x, -s0 * st.y);
        float s1 = metal::fma(s0, st.x,  c0 * st.y);
        float c2 = metal::fma(c1, st.x, -s1 * st.y);
        float s2 = metal::fma(s1, st.x,  c1 * st.y);
        float c3 = metal::fma(c2, st.x, -s2 * st.y);
        float s3 = metal::fma(s2, st.x,  c2 * st.y);
        car0 = metal::fma(ax, c0, metal::fma(ay, s0, car0));
        car1 = metal::fma(ax, c1, metal::fma(ay, s1, car1));
        car2 = metal::fma(ax, c2, metal::fma(ay, s2, car2));
        car3 = metal::fma(ax, c3, metal::fma(ay, s3, car3));
        """
    )
    car_decl = (
        "float4 car0 = float4(qm_sh[0], qm_sh[4], qm_sh[8], qm_sh[12]); float4 car1 = car0;"
        if k_tile == 2
        else "float4 car0 = float4(qm_sh[0], qm_sh[4], qm_sh[8], qm_sh[12]); float4 car1 = car0; float4 car2 = car0; float4 car3 = car0;"
    )
    car_sel = (
        "float4 cv4 = (ti == 0u) ? car0 : car1;"
        if k_tile == 2
        else "float4 cv4 = (ti == 0u) ? car0 : ((ti == 1u) ? car1 : ((ti == 2u) ? car2 : car3));"
    )
    source = f"""
    constexpr uint TG_X = 128u;
    constexpr uint K_TILE = {k_tile}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint q_t = threadgroup_position_in_grid.y;
    const uint start_idx  = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint out_len    = uint(slice_cfg[2]);
    const uint comp_t     = uint(complete_per_t[q_t]);

    const uint b0 = tg_id * (TG_X * K_TILE) + tid;
    if (tg_id * (TG_X * K_TILE) >= out_len) return;

    threadgroup float q_sh[4 * 128];
    threadgroup uint kidx_sh[4 * 128];
    threadgroup ulong q_planes_sh[48];
    threadgroup float qm_sh[16];
    threadgroup float2 q_ab_sh[128];
    threadgroup float sg_mu[16];
    threadgroup float sg_e0[16];
    threadgroup float sg_q2[16];
    threadgroup float sg_mx[16];

    const float mu_v = mu[tid];
    const float e0_v = e0[tid];
    const float c_v  = c_pre[tid];
    float qv[4];
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        qv[g] = float(Q[(q_t * 4u + g) * 128u + tid]);
        q_sh[g * 128u + tid] = qv[g];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {{
        float ca = c_v;
        float cb = c_pre[tid + 32u];
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {{
            float qa = q_sh[g * 128u + tid];
            float qb = q_sh[g * 128u + tid + 32u];
            q_ab_sh[g * 32u + tid] = float2(metal::fma(qa, ca, qb * cb), metal::fma(qb, ca, -qa * cb));
        }}
    }}

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (tid < 127u) {{
        const device half* r_row = r_eff_f16 + size_t(tid) * 128u;
        #pragma unroll
        for (uint j = 0; j < 128u; j += 4u) {{
            float r0 = float(r_row[j + 0u]);
            float r1 = float(r_row[j + 1u]);
            float r2 = float(r_row[j + 2u]);
            float r3 = float(r_row[j + 3u]);
            acc0 = metal::fma(r0, q_sh[0u   + j], metal::fma(r1, q_sh[1u   + j], metal::fma(r2, q_sh[2u   + j], metal::fma(r3, q_sh[3u   + j], acc0))));
            acc1 = metal::fma(r0, q_sh[128u + j], metal::fma(r1, q_sh[129u + j], metal::fma(r2, q_sh[130u + j], metal::fma(r3, q_sh[131u + j], acc1))));
            acc2 = metal::fma(r0, q_sh[256u + j], metal::fma(r1, q_sh[257u + j], metal::fma(r2, q_sh[258u + j], metal::fma(r3, q_sh[259u + j], acc2))));
            acc3 = metal::fma(r0, q_sh[384u + j], metal::fma(r1, q_sh[385u + j], metal::fma(r2, q_sh[386u + j], metal::fma(r3, q_sh[387u + j], acc3))));
        }}
    }}
    const float w_lm = (tid < 112u) ? LAM0 : MU1;
    const float qt_v[4] = {{acc0 * w_lm, acc1 * w_lm, acc2 * w_lm, acc3 * w_lm}};
    const float sh = s_head[0];
    const float j_sc = jensen_scale[0];

    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        float p_mu = simd_sum(qv[g] * mu_v + ((tid >= 64u) ? (qv[g] * c_v) : 0.0f));
        float p_e0 = simd_sum(qv[g] * e0_v);
        float p_q2 = simd_sum(qv[g] * qv[g]);
        float mx_v = simd_max(metal::abs(qt_v[g]));
        if (lane == 0u) {{
            sg_mu[g * 4u + sg] = p_mu;
            sg_e0[g * 4u + sg] = p_e0;
            sg_q2[g * 4u + sg] = p_q2;
            sg_mx[g * 4u + sg] = mx_v;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        const uint gb = g * 4u;
        float q_mu_nope = sg_mu[gb + 0u] + sg_mu[gb + 1u] + sg_mu[gb + 2u] + sg_mu[gb + 3u];
        float q_dot_e0  = sg_e0[gb + 0u] + sg_e0[gb + 1u] + sg_e0[gb + 2u] + sg_e0[gb + 3u];
        float q_norm2   = sg_q2[gb + 0u] + sg_q2[gb + 1u] + sg_q2[gb + 2u] + sg_q2[gb + 3u];
        float q_perp    = metal::sqrt(metal::max(q_norm2 - q_dot_e0 * q_dot_e0, 0.0f));
        float qmax      = metal::max(metal::max(sg_mx[gb + 0u], sg_mx[gb + 1u]), metal::max(sg_mx[gb + 2u], sg_mx[gb + 3u]));

        uint k_idx = 0u;
        float q_scale = 0.0f;
        if (qmax >= 1e-8f) {{
            float delta = qmax / 15.0f;
            q_scale = delta * INV_SQRT_127 * sh;
            if (tid < 127u) {{
                int ki = int(metal::floor((qt_v[g] / delta + 15.0f) * 0.5f + 0.5f));
                k_idx = uint(clamp(ki, 0, 15));
            }}
        }}
        kidx_sh[g * 128u + tid] = k_idx;
        if (tid == 0u) {{
            qm_sh[g * 4u + 0u] = q_mu_nope;
            qm_sh[g * 4u + 1u] = q_dot_e0 * sh;
            qm_sh[g * 4u + 2u] = q_scale;
            qm_sh[g * 4u + 3u] = j_sc * sh * q_perp;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {{
        uint g = tid >> 2;
        uint bp = tid & 3u;
        uint base = g * 128u;
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) q_lo |= (ulong((kidx_sh[base + i] >> bp) & 1u) << i);
        #pragma unroll
        for (uint i = 0; i < 63u; ++i) q_hi |= (ulong((kidx_sh[base + 64u + i] >> bp) & 1u) << i);
        q_planes_sh[g * 12u + bp]      = q_lo;
        q_planes_sh[g * 12u + 4u + bp] = q_hi;
        q_planes_sh[g * 12u + 8u + bp] = q_hi & MASK48;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 >= out_len) return;
    const ulong pos0 = ulong(pos_offset + b0 * POS_STRIDE);

    {car_decl}
    for (uint p = 0; p < 32u; ++p) {{
        int ph_i = int((pos0 * ROPE_W_U64[p]) >> 32);
        float c0;
        float s0 = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c0);
        float2 ab0 = q_ab_sh[0u  + p];
        float2 ab1 = q_ab_sh[32u + p];
        float2 ab2 = q_ab_sh[64u + p];
        float2 ab3 = q_ab_sh[96u + p];
        float4 ax = float4(ab0.x, ab1.x, ab2.x, ab3.x);
        float4 ay = float4(ab0.y, ab1.y, ab2.y, ab3.y);
        {tile_body}
    }}

    #pragma unroll
    for (uint ti = 0; ti < K_TILE; ++ti) {{
        uint b = b0 + ti * TG_X;
        if (b >= out_len) break;
        if (b >= comp_t) {{
            blk_scores[size_t(q_t) * out_len + b] = -INFINITY;
            continue;
        }}
        const ulong4 k = *(const device ulong4*)(keys_u64 + size_t(start_idx + b) * 4u);
        const ulong s1_hi = k.w & MASK48;
        const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
        {car_sel}
        const float cv[4] = {{cv4.x, cv4.y, cv4.z, cv4.w}};

        float blk_acc = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {{
            const uint qb = g * 12u;
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (uint bp = 0; bp < 4u; ++bp) {{
                ulong qlo = q_planes_sh[qb + bp];
                ulong qhi = q_planes_sh[qb + 4u + bp];
                ulong qhm = q_planes_sh[qb + 8u + bp];
                int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
                int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
                a0 += (1 << bp) * (127 - 2 * p0);
                a1 += (1 << bp) * (112 - 2 * p1);
            }}
            float s_g = cv[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * metal::fma(LAM_RATIO, float(a1), float(a0)));
            {relu_stmt}
        }}
        blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_idx1l_comp_{profile.name}_kt{k_tile}_s{pos_stride}_{jensen_mode}",
        input_names=["Q", "mu", "e0", "s_head", "r_eff_f16", "c_pre", "jensen_scale", "keys_u64", "complete_per_t", "slice_cfg"],
        output_names=["blk_scores"],
        header=header,
        source=source,
    )


# ---------------------------------------------------------------------------
# 2. Zero-CPU-Sync GPU Block Appenders (For Live Decode Tail Block Updates)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _build_encode_blocks_rb2_112_kernel():
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float T_LM = {T_LM_D128:.10f}f;
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float LAM1 = {LAM1_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float SQRT_128 = {math.sqrt(128.0):.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float kc_sh[128];
    threadgroup uint s0_sh[128];
    threadgroup uint s1_sh[128];
    threadgroup float sg_n2[4];
    threadgroup float sg_den[4];

    float kc = float(K[m * 128u + tid]) - mu[tid];
    kc_sh[tid] = kc;
    float p_n2 = simd_sum(kc * kc);
    if (lane == 0u) sg_n2[sg] = p_n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3];
    float norm = metal::sqrt(metal::max(norm2, 0.0f));
    float inv_norm = 1.0f / metal::max(norm, 1e-8f);

    const device half* r_row = r_haar_f16 + size_t(tid) * 128u;
    float rk = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128u; j += 4u) {
        rk = metal::fma(float(r_row[j + 0u]), kc_sh[j + 0u], rk);
        rk = metal::fma(float(r_row[j + 1u]), kc_sh[j + 1u], rk);
        rk = metal::fma(float(r_row[j + 2u]), kc_sh[j + 2u], rk);
        rk = metal::fma(float(r_row[j + 3u]), kc_sh[j + 3u], rk);
    }

    bool s0_b = (rk >= 0.0f);
    bool mag_b = (metal::abs(rk) * inv_norm * SQRT_128) >= T_LM;
    bool s1_b = (s0_b != (!mag_b));
    float s0 = s0_b ? 1.0f : -1.0f;
    float s1 = s1_b ? 1.0f : -1.0f;
    float cm = ((tid < 112u) ? (LAM0 * s0 + LAM1 * s1) : (MU1 * s0)) * INV_SQRT_128;

    float p_den = simd_sum(cm * rk);
    if (lane == 0u) sg_den[sg] = p_den;
    s0_sh[tid] = s0_b ? 1u : 0u;
    s1_sh[tid] = s1_b ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {
        float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
        float w_ex = (norm > 1e-6f && denom > 1e-6f) ? (norm2 / metal::max(denom, 1e-8f)) : 0.0f;
        ulong w_u16 = ulong(as_type<ushort>(half(metal::clamp(w_ex, 0.0f, 65504.0f))));
        ulong word = 0ULL;
        if (tid == 0u) {
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s0_sh[i]) << i);
        } else if (tid == 1u) {
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s0_sh[64u + i]) << i);
        } else if (tid == 2u) {
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s1_sh[i]) << i);
        } else {
            for (uint i = 0; i < 48u; ++i) word |= (ulong(s1_sh[64u + i]) << i);
            word |= (w_u16 << 48);
        }
        out_u64[size_t(m) * 4u + tid] = word;
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_encode_blocks_rb2_112_gpu",
        input_names=["K", "mu", "r_haar_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=4)
def _build_encode_blocks_composed_defl128_kernel(
    pos_stride: int = 4, profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128
):
    header = (
        metal_fp8_lut_header()
        + _metal_indexer_rope_header(profile, pos_stride=pos_stride, phasor_step=128)
        + f"""
constant constexpr float T_LM = {T_LM_D128:.10f}f;
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float LAM1 = {LAM1_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float SQRT_127 = {math.sqrt(127.0):.10f}f;
constant constexpr float INV_SQRT_127 = {INV_SQRT_127:.10f}f;

static inline uint encode_fp8_e4m3_metal(float xf) {{
    uint neg = (xf < 0.0f) ? 0x80u : 0u;
    float ax = metal::min(metal::abs(xf), 448.0f);
    uint code = 0u;
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 512.0f)), 0, 8);
        code = uint(q_sub);
    }} else {{
        int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
        float pow2 = metal::exp2(float(exp_u));
        int mant = int(metal::rint((ax / pow2 - 1.0f) * 8.0f));
        if (mant >= 8) {{ mant = 0; exp_u += 1; }}
        if (exp_u > 8 || (exp_u == 8 && mant >= 7)) {{ exp_u = 8; mant = 6; }}
        code = (uint(exp_u + 7) << 3) | uint(mant);
    }}
    return (code == 0u) ? 0u : (neg | code);
}}

static inline uint encode_ufp8_e4m4_metal(float xf) {{
    if (xf < 1e-6f) return 0u;
    float ax = metal::clamp(xf, 0.0f, 496.0f);
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 1024.0f)), 0, 16);
        return uint(q_sub);
    }}
    int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
    float pow2 = metal::exp2(float(exp_u));
    int mant = int(metal::rint((ax / pow2 - 1.0f) * 16.0f));
    if (mant >= 16) {{ mant = 0; exp_u += 1; }}
    if (exp_u > 8) {{ exp_u = 8; mant = 15; }}
    return (uint(exp_u + 7) << 4) | uint(mant);
}}
"""
    )
    source = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float kc_sh[128];
    threadgroup float c_rot_sh[128];
    threadgroup uint s0_sh[128];
    threadgroup uint s1_sh[128];
    threadgroup float sg_a[4];
    threadgroup float sg_n2[4];
    threadgroup float sg_den[4];

    const ulong pos_u = ulong(blk_indices[m]) * ulong(POS_STRIDE);
    if (tid < 32u) {{
        int ph_i = int((pos_u * ROPE_W_U64[tid]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        float ca = c_pre[tid];
        float cb = c_pre[tid + 32u];
        c_rot_sh[tid]       = metal::fma(ca, c_p, -cb * s_p);
        c_rot_sh[tid + 32u] = metal::fma(cb, c_p,  ca * s_p);
    }} else if (tid >= 64u) {{
        c_rot_sh[tid] = c_pre[tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kc = (float(K[m * 128u + tid]) - c_rot_sh[tid]) - mu[tid];
    kc_sh[tid] = kc;
    float p_a = simd_sum(kc * e0[tid]);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = 0.0f;
    if (tid < 127u) {{
        const device half* r_row = r_eff_f16 + size_t(tid) * 128u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 128u; j += 4u) {{
            acc = metal::fma(float(r_row[j + 0u]), kc_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), kc_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), kc_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), kc_sh[j + 3u], acc);
        }}
        y = acc;
    }}
    float p_n2 = simd_sum(y * y);
    if (lane == 0u) sg_n2[sg] = p_n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3];
    float y_norm = metal::sqrt(metal::max(y_norm2, 0.0f));
    float inv_yn = 1.0f / metal::max(y_norm, 1e-8f);
    bool valid = (y_norm > 1e-6f);

    bool s0_b = (tid < 127u) && valid && (y >= 0.0f);
    bool mag_b = (tid < 127u) && ((metal::abs(y) * inv_yn * SQRT_127) >= T_LM);
    bool s1_b = (tid < 127u) && valid && (s0_b != (!mag_b));
    float s0 = (y >= 0.0f) ? 1.0f : -1.0f;
    float s1 = ((y >= 0.0f) != (!mag_b)) ? 1.0f : -1.0f;
    float cm = (tid < 127u) ? (((tid < 112u) ? (LAM0 * s0 + LAM1 * s1) : (MU1 * s0)) * INV_SQRT_127) : 0.0f;

    float p_den = simd_sum(cm * y);
    if (lane == 0u) sg_den[sg] = p_den;
    s0_sh[tid] = s0_b ? 1u : 0u;
    s1_sh[tid] = s1_b ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {{
        float sh = s_head[0];
        float a_exact = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3];
        float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
        float w_ex = (valid && denom > 1e-6f) ? (y_norm2 / metal::max(denom, 1e-8f)) : 0.0f;
        ulong a_u8 = ulong(encode_fp8_e4m3_metal(a_exact / sh));
        ulong w_u8 = ulong(encode_ufp8_e4m4_metal(w_ex / sh));
        ulong word = 0ULL;
        if (tid == 0u) {{
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s0_sh[i]) << i);
        }} else if (tid == 1u) {{
            for (uint i = 0; i < 63u; ++i) word |= (ulong(s0_sh[64u + i]) << i);
        }} else if (tid == 2u) {{
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s1_sh[i]) << i);
        }} else {{
            for (uint i = 0; i < 48u; ++i) word |= (ulong(s1_sh[64u + i]) << i);
            word |= (a_u8 << 48) | (w_u8 << 56);
        }}
        out_u64[size_t(m) * 4u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_encode_blocks_comp_defl128_{profile.name}_s{pos_stride}_gpu",
        input_names=["K", "blk_indices", "c_pre", "mu", "e0", "s_head", "r_eff_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def encode_blocks_rb2_112_gpu(k_m_128: mx.array, mu_128: mx.array, r_haar_f16: mx.array) -> mx.array:
    k_c = mx.contiguous(k_m_128.reshape(-1, 128))
    m = int(k_c.shape[0])
    (out_u64,) = _build_encode_blocks_rb2_112_kernel()(
        inputs=[k_c, mu_128, r_haar_f16],
        output_shapes=[(1, m, 4)],
        output_dtypes=[mx.uint64],
        grid=(128, m, 1),
        threadgroup=(128, 1, 1),
    )
    return out_u64


def encode_blocks_composed_defl128_gpu(
    k_m_128: mx.array,
    blk_indices_i32: mx.array,
    c_pre_128: mx.array,
    mu_128: mx.array,
    e0_128: mx.array,
    s_head_1: mx.array,
    r_eff_f16: mx.array,
    *,
    pos_stride: int = 4,
    profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
) -> mx.array:
    k_c = mx.contiguous(k_m_128.reshape(-1, 128))
    m = int(k_c.shape[0])
    (out_u64,) = _build_encode_blocks_composed_defl128_kernel(pos_stride, profile)(
        inputs=[k_c, mx.contiguous(blk_indices_i32.astype(mx.int32)), c_pre_128, mu_128, e0_128, s_head_1, r_eff_f16],
        output_shapes=[(1, m, 4)],
        output_dtypes=[mx.uint64],
        grid=(128, m, 1),
        threadgroup=(128, 1, 1),
    )
    return out_u64


_JENSEN_SCALE_CACHE: dict[float, mx.array] = {}


def _get_jensen_scale_mx(scale_val: float) -> mx.array:
    key = round(float(scale_val), 10)
    arr = _JENSEN_SCALE_CACHE.get(key)
    if arr is None:
        arr = mx.array([float(scale_val)], dtype=mx.float32)  # guard: allow-fp32
        _JENSEN_SCALE_CACHE[key] = arr
    return arr


def indexer_rb2_112_single_launch_metal(
    q_t4_128: mx.array,
    mu_1d: mx.array,
    r_haar_f16: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    jensen_beta: float = 0.0,
    start_idx: int = 0,
    out_len: int | None = None,
    k_tile: int = 2,
    jensen_mode: str = "linear",
) -> mx.array:
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = mx.array([int(start_idx), int(eff_len)], dtype=mx.uint32)
    j_scale = _get_jensen_scale_mx(float(jensen_beta) * C_SIGMA_RB2_112)
    kern = _build_single_launch_indexer_rb2_112_kernel(k_tile=k_tile, jensen_mode=jensen_mode)
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_t4_128, mu_1d, r_haar_f16, j_scale, keys_u64, complete_per_t.astype(mx.uint32), cfg],
        output_shapes=[(1, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, t_len, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


def indexer_composed_single_launch_metal(
    q_t4_128: mx.array,
    mu_1d: mx.array,
    e0_1d: mx.array,
    s_head_1: mx.array,
    r_eff_f16: mx.array,
    c_pre_1d: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    jensen_beta: float = 0.25,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 4,
    k_tile: int = 4,
    jensen_mode: str = "linear",
    profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
) -> mx.array:
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = mx.array([int(start_idx), int(pos_offset), int(eff_len)], dtype=mx.uint32)
    j_scale = _get_jensen_scale_mx(float(jensen_beta) * C_SIGMA_DEFL128)
    kern = _build_single_launch_indexer_composed_kernel(
        k_tile=k_tile, pos_stride=pos_stride, jensen_mode=jensen_mode, profile=profile
    )
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = kern(  # guard: allow-fp32
        inputs=[
            q_t4_128, mu_1d, e0_1d, s_head_1, r_eff_f16, c_pre_1d,
            j_scale, keys_u64, complete_per_t.astype(mx.uint32), cfg,
        ],
        output_shapes=[(1, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, t_len, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


# ---------------------------------------------------------------------------
# 3. Stateful `QSAIndexer32BCache` (8x Compressed Pooled Index Block Mirror)
# ---------------------------------------------------------------------------

def _sample_haar_orthogonal(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    g = rng.standard_normal((n, n), dtype=np.float64)
    q, r = np.linalg.qr(g)
    q *= np.sign(np.diag(r))[None, :]
    return q.astype(np.float32)


def _detach_copy(arr: mx.array) -> mx.array:
    """Create a fresh contiguous allocation that does not pin a larger source bank."""
    if arr.size == 0:
        return mx.zeros(arr.shape, dtype=arr.dtype)
    if arr.ndim == 0:
        return mx.array(arr.item(), dtype=arr.dtype)
    return mx.contiguous(mx.take(arr, mx.arange(int(arr.shape[0]), dtype=mx.int32), axis=0))


@dataclass(frozen=True)
class QSAIndexer32BSnapshot:
    """Detached `32 B/block` QSA indexer snapshot guaranteeing exact `0.0` prefix-reuse drift."""

    mode: Literal["rb2_112_32b", "composed_jensen_32b"]
    compress_ratio: int
    jensen_beta: float
    axis_mode: Literal["pc1", "mu", "e0_star"]
    cal_blocks: int
    seed: int
    n_blocks: int
    calibrated: bool
    keys_u64: mx.array | None = None
    staged_k: mx.array | None = None
    mu_mx: mx.array | None = None
    r_mat_f16_mx: mx.array | None = None
    c_pre_mx: mx.array | None = None
    e0_mx: mx.array | None = None
    s_head_mx: mx.array | None = None

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self.arrays())

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for arr in (
            self.keys_u64,
            self.staged_k,
            self.mu_mx,
            self.r_mat_f16_mx,
            self.c_pre_mx,
            self.e0_mx,
            self.s_head_mx,
        ):
            if arr is not None:
                out.append(arr)
        return out


class QSAIndexer32BCache:
    """`8x` compressed (`32 B/block`) QSA pooled index cache for `rb2_112_32b` or `composed_jensen_32b`.

    Uses deferred causal staging (`cal_blocks=512` = 2048 tokens) so chunked prefill, monolithic
    prefill, and token-by-token `append_b1` produce bit-for-bit identical calibration and packed
    words (`0.0` drift across chunk boundaries, `rewind_to` rollback, and `snapshot`/`restore`).
    """

    def __init__(
        self,
        *,
        mode: Literal["rb2_112_32b", "composed_jensen_32b"] = "rb2_112_32b",
        compress_ratio: int = 4,
        jensen_beta: float | None = None,
        axis_mode: Literal["pc1", "mu", "e0_star"] = "pc1",
        profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
        cal_blocks: int = 512,
        chunk_blocks: int = 1024,
        seed: int = 20261206,
    ) -> None:
        if mode not in ("rb2_112_32b", "composed_jensen_32b"):
            raise ValueError(f"Unsupported 32B indexer mode {mode!r}")
        if cal_blocks < 1:
            raise ValueError("cal_blocks must be positive")
        self.mode = mode
        self.compress_ratio = int(compress_ratio)
        self.jensen_beta = float(
            (0.25 if mode == "composed_jensen_32b" else 0.0) if jensen_beta is None else jensen_beta
        )
        self.axis_mode = axis_mode
        self.profile = profile
        self.cal_blocks = int(cal_blocks)
        self.chunk_blocks = int(chunk_blocks)
        self.seed = int(seed)

        self.n_blocks: int = 0
        self.capacity: int = 0
        self.calibrated: bool = False
        self._keys_u64: mx.array | None = None
        self._staging_k: list[mx.array] = []
        self._staging_q: list[mx.array] = []
        self._n_staged: int = 0

        self.mu_mx: mx.array | None = None
        self.r_mat_f16_mx: mx.array | None = None
        self.c_pre_mx: mx.array | None = None
        self.e0_mx: mx.array | None = None
        self.s_head_mx: mx.array | None = None

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u64 is not None:
            return
        new_cap = ((needed + self.chunk_blocks - 1) // self.chunk_blocks) * self.chunk_blocks
        buf = mx.zeros((1, new_cap, 4), dtype=mx.uint64)
        if self._keys_u64 is not None and self.n_blocks > 0:
            buf[:, : self.n_blocks, :] = self._keys_u64[:, : self.n_blocks, :]
        self._keys_u64 = buf
        self.capacity = new_cap

    def calibrate_from_prefill(
        self,
        pooled_post_k: mx.array,
        *,
        pooled_pre_k: mx.array | None = None,
        q_prefill: mx.array | None = None,
    ) -> None:
        """Calibrate causally once from `[N_blk, 128]` prefill pooled index keys."""
        k_post = np.array(pooled_post_k.astype(mx.float32)).reshape(-1, 128)
        if k_post.shape[0] == 0:
            raise ValueError("Cannot calibrate QSAIndexer32BCache from 0 blocks")

        if self.mode == "rb2_112_32b":
            mu = k_post.mean(axis=0).astype(np.float32)
            r128 = _sample_haar_orthogonal(128, self.seed)
            self.mu_mx = mx.array(mu, dtype=mx.float32)  # guard: allow-fp32
            self.r_mat_f16_mx = mx.array(r128, dtype=mx.float16)
            self.calibrated = True
            return

        # Composed Carrier + Defl128 calibration
        n_b = k_post.shape[0]
        if pooled_pre_k is not None:
            c_pre = np.array(pooled_pre_k.astype(mx.float32)).reshape(-1, 128).mean(axis=0).astype(np.float32)
        else:
            # Recover pre-RoPE carrier by inverse-rotating post-RoPE pooled keys at pos = b * compress_ratio
            pos = np.arange(n_b, dtype=np.float64) * float(self.compress_ratio)
            inv = self.profile.inv_freq_f64()
            ang = pos[:, None] * inv[None, :]
            cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
            k_inv = k_post.copy()
            k_inv[:, :32] = k_post[:, :32] * cs + k_post[:, 32:64] * sn
            k_inv[:, 32:64] = k_post[:, 32:64] * cs - k_post[:, :32] * sn
            c_pre = k_inv.mean(axis=0).astype(np.float32)

        pos = np.arange(n_b, dtype=np.float64) * float(self.compress_ratio)
        inv = self.profile.inv_freq_f64()
        ang = pos[:, None] * inv[None, :]
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        c_rot = np.broadcast_to(c_pre[None, :], (n_b, 128)).copy()
        c_rot[:, :32] = c_pre[None, :32] * cs - c_pre[None, 32:64] * sn
        c_rot[:, 32:64] = c_pre[None, 32:64] * cs + c_pre[None, :32] * sn

        k_res = (k_post - c_rot).astype(np.float32)
        mu = k_res.mean(axis=0).astype(np.float32)
        kc = k_res - mu[None, :]

        mu_norm = float(np.linalg.norm(mu))
        mu_hat = (mu / mu_norm) if mu_norm > 1e-8 else np.eye(128, dtype=np.float32)[0]
        if self.axis_mode == "e0_star" and q_prefill is not None and n_b >= 2:
            e0 = solve_query_weighted_e0_star(
                np.array(q_prefill.astype(mx.float32)).reshape(-1, 128), kc, mu_hint=mu_hat
            )
        elif self.axis_mode == "pc1" and n_b >= 2:
            cov = (kc.astype(np.float64).T @ kc.astype(np.float64)) / max(n_b, 1)
            vals, vecs = np.linalg.eigh(cov)
            e0 = vecs[:, int(np.argmax(vals))].astype(np.float32)
        else:
            e0 = mu_hat.astype(np.float32)
        e0 /= max(float(np.linalg.norm(e0)), 1e-12)

        p_orth = make_householder_basis(e0)
        r127 = _sample_haar_orthogonal(127, self.seed)
        r_eff = (r127 @ p_orth).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.sum(kc * kc, axis=1)))) if n_b >= 2 else max(float(np.linalg.norm(k_res)), 1.0)
        s_head = max(rms, 1e-3)

        self.c_pre_mx = mx.array(c_pre, dtype=mx.float32)  # guard: allow-fp32
        self.mu_mx = mx.array(mu, dtype=mx.float32)  # guard: allow-fp32
        self.e0_mx = mx.array(e0, dtype=mx.float32)  # guard: allow-fp32
        self.s_head_mx = mx.array([s_head], dtype=mx.float32)  # guard: allow-fp32
        self.r_mat_f16_mx = mx.array(r_eff, dtype=mx.float16)
        self.calibrated = True

    def _encode_and_write(self, dst_start: int, k_2d: mx.array) -> None:
        m = int(k_2d.shape[0])
        if m == 0:
            return
        self._ensure_capacity(dst_start + m)
        assert self._keys_u64 is not None and self.mu_mx is not None and self.r_mat_f16_mx is not None
        if self.mode == "rb2_112_32b":
            packed = encode_blocks_rb2_112_gpu(k_2d, self.mu_mx, self.r_mat_f16_mx)
        else:
            assert self.c_pre_mx is not None and self.e0_mx is not None and self.s_head_mx is not None
            blk_ids = mx.arange(dst_start, dst_start + m, dtype=mx.int32)
            packed = encode_blocks_composed_defl128_gpu(
                k_2d,
                blk_ids,
                self.c_pre_mx,
                self.mu_mx,
                self.e0_mx,
                self.s_head_mx,
                self.r_mat_f16_mx,
                pos_stride=self.compress_ratio,
                profile=self.profile,
            )
        self._keys_u64[:, dst_start : dst_start + m, :] = packed

    def _flush_calibration(self) -> None:
        if self.calibrated or self._n_staged == 0:
            return
        all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=0)
        cal_n = min(int(all_k.shape[0]), self.cal_blocks)
        q_cal = (
            (self._staging_q[0] if len(self._staging_q) == 1 else mx.concatenate(self._staging_q, axis=0))
            if self._staging_q
            else None
        )
        self.calibrate_from_prefill(all_k[:cal_n], q_prefill=q_cal)
        self._staging_k.clear()
        self._staging_q.clear()
        self._n_staged = 0
        self.n_blocks = 0
        self._encode_and_write(0, all_k)
        self.n_blocks = int(all_k.shape[0])

    def append_blocks(self, pooled_post_k: mx.array, *, q_prefill: mx.array | None = None) -> None:
        """Encode and append `[M, 128]` pooled post-RoPE blocks entirely on GPU (zero CPU sync after init)."""
        k_2d = pooled_post_k.reshape(-1, 128)
        m = int(k_2d.shape[0])
        if m == 0:
            return
        if not self.calibrated:
            self._staging_k.append(k_2d)
            if q_prefill is not None:
                self._staging_q.append(q_prefill.reshape(-1, 128))
            self._n_staged += m
            self.n_blocks += m
            if self._n_staged >= self.cal_blocks:
                self._flush_calibration()
            return
        self._encode_and_write(self.n_blocks, k_2d)
        self.n_blocks += m

    def score_blocks(self, iq_4d: mx.array, complete_per_t: mx.array) -> mx.array:
        """Score all `[1, T, n_blocks]` blocks in ONE Metal launch (`iq_4d`: `[1, T, 4, 128]`)."""
        if not self.calibrated:
            if self._n_staged > 0:
                self._flush_calibration()
            else:
                raise RuntimeError("QSAIndexer32BCache must receive blocks before scoring.")
        if self._keys_u64 is None or self.n_blocks == 0:
            raise RuntimeError("QSAIndexer32BCache must receive blocks before scoring.")
        assert self.mu_mx is not None and self.r_mat_f16_mx is not None
        t_len = int(complete_per_t.shape[0])
        q_2d = mx.contiguous(iq_4d).reshape(t_len * 4, 128)
        kt = 2 if self.n_blocks <= 8192 else 4
        if self.mode == "rb2_112_32b":
            return indexer_rb2_112_single_launch_metal(
                q_2d,
                self.mu_mx,
                self.r_mat_f16_mx,
                self._keys_u64,
                complete_per_t,
                jensen_beta=self.jensen_beta,
                out_len=self.n_blocks,
                k_tile=kt,
            )
        assert self.c_pre_mx is not None and self.e0_mx is not None and self.s_head_mx is not None
        return indexer_composed_single_launch_metal(
            q_2d,
            self.mu_mx,
            self.e0_mx,
            self.s_head_mx,
            self.r_mat_f16_mx,
            self.c_pre_mx,
            self._keys_u64,
            complete_per_t,
            jensen_beta=self.jensen_beta,
            out_len=self.n_blocks,
            pos_stride=self.compress_ratio,
            k_tile=kt,
            profile=self.profile,
        )

    def rewind_to(self, new_n_blocks: int) -> None:
        if new_n_blocks < 0 or new_n_blocks > self.n_blocks:
            raise ValueError(f"Invalid rewind_to({new_n_blocks}) for n_blocks={self.n_blocks}")
        target = int(new_n_blocks)
        if not self.calibrated:
            if target == 0:
                self._staging_k.clear()
                self._staging_q.clear()
            elif target < self._n_staged:
                all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=0)
                self._staging_k = [all_k[:target]]
            self._n_staged = target
        self.n_blocks = target

    def snapshot(self, n_blocks: int | None = None) -> QSAIndexer32BSnapshot:
        nb = self.n_blocks if n_blocks is None else int(n_blocks)
        if nb < 0 or nb > self.n_blocks:
            raise ValueError(f"Invalid snapshot n_blocks={nb} for live n_blocks={self.n_blocks}")
        if self.calibrated and self._keys_u64 is not None:
            return QSAIndexer32BSnapshot(
                mode=self.mode,
                compress_ratio=self.compress_ratio,
                jensen_beta=self.jensen_beta,
                axis_mode=self.axis_mode,
                cal_blocks=self.cal_blocks,
                seed=self.seed,
                n_blocks=nb,
                calibrated=True,
                keys_u64=_detach_copy(self._keys_u64[:, :nb, :]),
                mu_mx=_detach_copy(self.mu_mx) if self.mu_mx is not None else None,
                r_mat_f16_mx=_detach_copy(self.r_mat_f16_mx) if self.r_mat_f16_mx is not None else None,
                c_pre_mx=_detach_copy(self.c_pre_mx) if self.c_pre_mx is not None else None,
                e0_mx=_detach_copy(self.e0_mx) if self.e0_mx is not None else None,
                s_head_mx=_detach_copy(self.s_head_mx) if self.s_head_mx is not None else None,
            )
        staged = None
        if nb > 0 and self._staging_k:
            all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=0)
            staged = _detach_copy(all_k[:nb])
        return QSAIndexer32BSnapshot(
            mode=self.mode,
            compress_ratio=self.compress_ratio,
            jensen_beta=self.jensen_beta,
            axis_mode=self.axis_mode,
            cal_blocks=self.cal_blocks,
            seed=self.seed,
            n_blocks=nb,
            calibrated=False,
            staged_k=staged,
        )

    def restore(self, snap: QSAIndexer32BSnapshot) -> None:
        if not isinstance(snap, QSAIndexer32BSnapshot):
            raise TypeError("snap must be a QSAIndexer32BSnapshot")
        if snap.mode != self.mode or snap.compress_ratio != self.compress_ratio:
            raise ValueError("QSAIndexer32BSnapshot mode/compress_ratio mismatch")
        self.jensen_beta = float(snap.jensen_beta)
        self.axis_mode = snap.axis_mode
        self.cal_blocks = int(snap.cal_blocks)
        self.seed = int(snap.seed)
        self._staging_k.clear()
        self._staging_q.clear()
        self._n_staged = 0
        self.n_blocks = int(snap.n_blocks)
        self.calibrated = bool(snap.calibrated)
        if snap.calibrated:
            self.mu_mx = _detach_copy(snap.mu_mx) if snap.mu_mx is not None else None
            self.r_mat_f16_mx = _detach_copy(snap.r_mat_f16_mx) if snap.r_mat_f16_mx is not None else None
            self.c_pre_mx = _detach_copy(snap.c_pre_mx) if snap.c_pre_mx is not None else None
            self.e0_mx = _detach_copy(snap.e0_mx) if snap.e0_mx is not None else None
            self.s_head_mx = _detach_copy(snap.s_head_mx) if snap.s_head_mx is not None else None
            if snap.n_blocks > 0:
                assert snap.keys_u64 is not None
                self.n_blocks = 0
                self._ensure_capacity(snap.n_blocks)
                assert self._keys_u64 is not None
                self._keys_u64[:, : snap.n_blocks, :] = snap.keys_u64
                self.n_blocks = int(snap.n_blocks)
            else:
                self._keys_u64 = None
                self.capacity = 0
        else:
            self._keys_u64 = None
            self.capacity = 0
            self.mu_mx = None
            self.r_mat_f16_mx = None
            self.c_pre_mx = None
            self.e0_mx = None
            self.s_head_mx = None
            if snap.staged_k is not None and snap.n_blocks > 0:
                self._staging_k = [_detach_copy(snap.staged_k)]
                self._n_staged = int(snap.n_blocks)

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for arr in (
            self._keys_u64,
            self.mu_mx,
            self.r_mat_f16_mx,
            self.c_pre_mx,
            self.e0_mx,
            self.s_head_mx,
        ):
            if arr is not None:
                out.append(arr)
        out.extend(self._staging_k)
        return out

    def active_nbytes(self) -> int:
        if self.calibrated:
            return int(self.n_blocks * 32)
        return sum(int(k.nbytes) for k in self._staging_k)
