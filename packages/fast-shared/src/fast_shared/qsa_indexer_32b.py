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

from collections.abc import Sequence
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
def _build_single_launch_indexer_rb2_112_batched_kernel(k_tile: int = 2, jensen_mode: str = "linear"):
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
    const uint z_id = threadgroup_position_in_grid.z;
    const uint T_len = uint(complete_b_t_shape[1]);
    const uint cap_blk = uint(keys_u64_shape[1]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint out_len   = uint(slice_cfg[1]);
    const uint slot      = uint(slot_ids[z_id]);
    const uint comp_t    = uint(complete_b_t[size_t(z_id) * T_len + q_t]);
    const size_t out_row = (size_t(z_id) * T_len + q_t) * size_t(out_len);

    const uint tg_base = tg_id * (TG_X * K_TILE);
    if (tg_base >= out_len) return;
    const uint b0 = tg_base + tid;
    if (tg_base >= comp_t) {{
        #pragma unroll
        for (uint ti = 0; ti < K_TILE; ++ti) {{
            uint b = b0 + ti * TG_X;
            if (b >= out_len) break;
            blk_scores[out_row + b] = -INFINITY;
        }}
        return;
    }}

    threadgroup float q_sh[4 * 128];
    threadgroup uint kidx_sh[4 * 128];
    threadgroup ulong q_planes_sh[48];
    threadgroup float qm_sh[12];
    threadgroup float sg_mu[16];
    threadgroup float sg_q2[16];
    threadgroup float sg_mx[16];

    const float mu_v = mu_slots[size_t(slot) * 128u + tid];
    const size_t q_row_base = (size_t(z_id) * T_len + q_t) * 4u;
    float qv[4];
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        qv[g] = float(Q[(q_row_base + g) * 128u + tid]);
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

    const device ulong* slot_keys = keys_u64 + size_t(slot) * size_t(cap_blk) * 4u;
    #pragma unroll
    for (uint ti = 0; ti < K_TILE; ++ti) {{
        uint b = b0 + ti * TG_X;
        if (b >= out_len) break;
        if (b >= comp_t) {{
            blk_scores[out_row + b] = -INFINITY;
            continue;
        }}
        const ulong4 k = *(const device ulong4*)(slot_keys + size_t(start_idx + b) * 4u);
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
        blk_scores[out_row + b] = blk_acc * INV_SQRT_128;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_idx1l_rb2_112_batched_kt{k_tile}_{jensen_mode}",
        input_names=[
            "Q",
            "mu_slots",
            "r_haar_f16",
            "jensen_scale",
            "keys_u64",
            "complete_b_t",
            "slot_ids",
            "slice_cfg",
        ],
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
        + """
inline const device ulong4* _qsa_as_u64x4(const device ulong* p) { return (const device ulong4*)p; }
inline const constant ulong4* _qsa_as_u64x4(const constant ulong* p) { return (const constant ulong4*)p; }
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
        auto r_row = r_eff_f16 + size_t(tid) * 128u;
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
        const ulong4 k = *_qsa_as_u64x4(keys_u64 + size_t(start_idx + b) * 4u);
        const ulong s1_hi = k.w & MASK48;
        const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
        {car_sel}

        float blk_acc = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {{
            const uint qb = g * 12u;
            uint w0 = 0u, w1 = 0u;
            #pragma unroll
            for (uint bp = 0; bp < 4u; ++bp) {{
                ulong qlo = q_planes_sh[qb + bp];
                ulong qhi = q_planes_sh[qb + 4u + bp];
                ulong qhm = q_planes_sh[qb + 8u + bp];
                uint p0 = uint(metal::popcount(qlo ^ k.x)) + uint(metal::popcount(qhi ^ k.y));
                uint p1 = uint(metal::popcount(qlo ^ k.z)) + uint(metal::popcount(qhm ^ s1_hi));
                w0 += (p0 << bp);
                w1 += (p1 << bp);
            }}
            int a0 = 1905 - 2 * int(w0);
            int a1 = 1680 - 2 * int(w1);
            float s_g = cv4[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * metal::fma(LAM_RATIO, float(a1), float(a0)));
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
    threadgroup uint s0_sg[4];
    threadgroup uint s1_sg[4];
    threadgroup float sg_n2[4];
    threadgroup float sg_den[4];

    float kc = float(K[size_t(m) * 128u + tid]) - mu[tid];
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
    uint s0_32 = simd_or(s0_b ? (1u << lane) : 0u);
    uint s1_32 = simd_or((s1_b && (tid < 112u)) ? (1u << lane) : 0u);
    if (lane == 0u) {
        sg_den[sg] = p_den;
        s0_sg[sg] = s0_32;
        s1_sg[sg] = s1_32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {
        ulong word;
        if (tid == 0u) {
            word = ulong(s0_sg[0]) | (ulong(s0_sg[1]) << 32);
        } else if (tid == 1u) {
            word = ulong(s0_sg[2]) | (ulong(s0_sg[3]) << 32);
        } else if (tid == 2u) {
            word = ulong(s1_sg[0]) | (ulong(s1_sg[1]) << 32);
        } else {
            float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
            float w_ex = (norm > 1e-6f && denom > 1e-6f) ? (norm2 / metal::max(denom, 1e-8f)) : 0.0f;
            ulong w_u16 = ulong(as_type<ushort>(half(metal::clamp(w_ex, 0.0f, 65504.0f))));
            word = ulong(s1_sg[2]) | (ulong(s1_sg[3] & 0xFFFFu) << 32) | (w_u16 << 48);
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


@lru_cache(maxsize=2)
def _build_encode_blocks_rb2_112_batched_kernel():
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
    const uint z = threadgroup_position_in_grid.z;
    const uint m_len = uint(K_shape[1]);
    const size_t row = size_t(z) * size_t(m_len) + size_t(m);
    const uint slot = (uint(slot_ids_shape[0]) == uint(K_shape[0]))
        ? uint(slot_ids[z])
        : uint(slot_ids[row]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float kc_sh[128];
    threadgroup uint s0_sg[4];
    threadgroup uint s1_sg[4];
    threadgroup float sg_n2[4];
    threadgroup float sg_den[4];

    float kc = float(K[row * 128u + tid]) - mu_slots[size_t(slot) * 128u + tid];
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
    uint s0_32 = simd_or(s0_b ? (1u << lane) : 0u);
    uint s1_32 = simd_or((s1_b && (tid < 112u)) ? (1u << lane) : 0u);
    if (lane == 0u) {
        sg_den[sg] = p_den;
        s0_sg[sg] = s0_32;
        s1_sg[sg] = s1_32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {
        ulong word;
        if (tid == 0u) {
            word = ulong(s0_sg[0]) | (ulong(s0_sg[1]) << 32);
        } else if (tid == 1u) {
            word = ulong(s0_sg[2]) | (ulong(s0_sg[3]) << 32);
        } else if (tid == 2u) {
            word = ulong(s1_sg[0]) | (ulong(s1_sg[1]) << 32);
        } else {
            float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
            float w_ex = (norm > 1e-6f && denom > 1e-6f) ? (norm2 / metal::max(denom, 1e-8f)) : 0.0f;
            ulong w_u16 = ulong(as_type<ushort>(half(metal::clamp(w_ex, 0.0f, 65504.0f))));
            word = ulong(s1_sg[2]) | (ulong(s1_sg[3] & 0xFFFFu) << 32) | (w_u16 << 48);
        }
        out_u64[row * 4u + tid] = word;
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_encode_blocks_rb2_112_batched_gpu",
        input_names=["K", "mu_slots", "r_haar_f16", "slot_ids"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def _encode_blocks_rb2_112_cpu(
    k_z_m_128: mx.array,
    mu_slots_2d: mx.array,
    r_haar_f16: mx.array,
    slot_ids_u32: mx.array,
) -> mx.array:
    """Exact CPU reference encoder matching `_build_encode_blocks_rb2_112_batched_kernel`."""
    k_np = np.asarray(k_z_m_128.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    mu_np = np.asarray(mu_slots_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    r_np = np.asarray(r_haar_f16.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    slots_np = np.asarray(slot_ids_u32, dtype=np.uint32).reshape(-1)
    z_cnt, m_cnt = int(k_np.shape[0]), int(k_np.shape[1])
    k_flat = k_np.reshape(z_cnt * m_cnt, 128)
    row_slots = np.repeat(slots_np, m_cnt) if slots_np.shape[0] == z_cnt else slots_np
    kc = k_flat - mu_np[row_slots]
    norm2 = np.sum(kc * kc, axis=1, keepdims=True)
    norm = np.sqrt(np.maximum(norm2, 0.0))
    inv_norm = 1.0 / np.maximum(norm, 1e-8)
    rk = kc @ r_np.T
    s0_b = rk >= 0.0
    mag_b = (np.abs(rk) * inv_norm * math.sqrt(128.0)) >= T_LM_D128
    s1_b = s0_b != (~mag_b)
    s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
    s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)
    cm = np.empty_like(rk)
    cm[:, :112] = (LAM0_D128 * s0[:, :112] + LAM1_D128 * s1[:, :112]) * INV_SQRT_128
    cm[:, 112:] = (MU1_D128 * s0[:, 112:]) * INV_SQRT_128
    denom = np.sum(cm * rk, axis=1, keepdims=True)
    w_ex = np.where(
        (norm > 1e-6) & (denom > 1e-6),
        norm2 / np.maximum(denom, 1e-8),
        0.0,
    )
    w_u16 = np.clip(w_ex[:, 0], 0.0, 65504.0).astype(np.float16).view(np.uint16).astype(np.uint64)
    bits = (np.uint64(1) << np.arange(64, dtype=np.uint64))[None, :]
    out = np.zeros((z_cnt * m_cnt, 4), dtype=np.uint64)
    out[:, 0] = np.sum(s0_b[:, :64].astype(np.uint64) * bits, axis=1)
    out[:, 1] = np.sum(s0_b[:, 64:].astype(np.uint64) * bits, axis=1)
    out[:, 2] = np.sum(s1_b[:, :64].astype(np.uint64) * bits, axis=1)
    out[:, 3] = np.sum(s1_b[:, 64:112].astype(np.uint64) * bits[:, :48], axis=1) | (w_u16 << np.uint64(48))
    return mx.array(out.reshape(z_cnt, m_cnt, 4), dtype=mx.uint64)


def encode_blocks_rb2_112_batched_gpu(
    k_z_m_128: mx.array,
    mu_slots_2d: mx.array,
    r_haar_f16: mx.array,
    slot_ids_u32: mx.array,
) -> mx.array:
    """Encode `[Z, M, 128]` pooled blocks across `Z` slots (or `[1, M_tot, 128]` ragged) in ONE Metal launch."""
    if k_z_m_128.ndim != 3 or int(k_z_m_128.shape[2]) != 128:
        raise ValueError(f"k_z_m_128 must have shape [Z, M, 128], got {k_z_m_128.shape}")
    k_c = mx.contiguous(k_z_m_128)
    z_cnt, m_cnt = int(k_c.shape[0]), int(k_c.shape[1])
    mu_c = mx.contiguous(mu_slots_2d.astype(mx.float32))  # guard: allow-fp32
    slots_c = mx.contiguous(slot_ids_u32.astype(mx.uint32).reshape(-1))
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return _encode_blocks_rb2_112_cpu(k_c, mu_c, r_haar_f16, slots_c)
    (out_u64,) = _build_encode_blocks_rb2_112_batched_kernel()(
        inputs=[k_c, mu_c, mx.contiguous(r_haar_f16), slots_c],
        output_shapes=[(z_cnt, m_cnt, 4)],
        output_dtypes=[mx.uint64],
        grid=(128, m_cnt, z_cnt),
        threadgroup=(128, 1, 1),
    )
    return out_u64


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
    threadgroup uint s0_sg[4];
    threadgroup uint s1_sg[4];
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

    float kc = (float(K[size_t(m) * 128u + tid]) - c_rot_sh[tid]) - mu[tid];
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
    uint s0_32 = simd_or(s0_b ? (1u << lane) : 0u);
    uint s1_32 = simd_or((s1_b && (tid < 112u)) ? (1u << lane) : 0u);
    if (lane == 0u) {{
        sg_den[sg] = p_den;
        s0_sg[sg] = s0_32;
        s1_sg[sg] = s1_32;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {{
        ulong word;
        if (tid == 0u) {{
            word = ulong(s0_sg[0]) | (ulong(s0_sg[1]) << 32);
        }} else if (tid == 1u) {{
            word = ulong(s0_sg[2]) | (ulong(s0_sg[3] & 0x7FFFFFFFu) << 32);
        }} else if (tid == 2u) {{
            word = ulong(s1_sg[0]) | (ulong(s1_sg[1]) << 32);
        }} else {{
            float sh = s_head[0];
            float a_exact = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3];
            float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
            float w_ex = (valid && denom > 1e-6f) ? (y_norm2 / metal::max(denom, 1e-8f)) : 0.0f;
            ulong a_u8 = ulong(encode_fp8_e4m3_metal(a_exact / sh));
            ulong w_u8 = ulong(encode_ufp8_e4m4_metal(w_ex / sh));
            word = ulong(s1_sg[2]) | (ulong(s1_sg[3] & 0xFFFFu) << 32) | (a_u8 << 48) | (w_u8 << 56);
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
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return _encode_blocks_rb2_112_cpu(
            k_c.reshape(1, m, 128),
            mu_128.reshape(1, 128),
            r_haar_f16,
            mx.zeros((1,), dtype=mx.uint32),
        )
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


def indexer_rb2_112_batched_single_launch_metal(
    q_b_t_4_128: mx.array,
    mu_slots_2d: mx.array,
    r_haar_f16: mx.array,
    keys_u64: mx.array,
    complete_b_t: mx.array,
    slot_ids_u32: mx.array,
    *,
    jensen_beta: float = 0.0,
    start_idx: int = 0,
    out_len: int | None = None,
    k_tile: int = 2,
    jensen_mode: str = "linear",
) -> mx.array:
    """Single-launch `grid.z = len(sub_slots)` batched `RB2-112` 32 B/block Metal scorer (`fs-8uny`)."""
    b_act = int(complete_b_t.shape[0])
    t_len = int(complete_b_t.shape[1])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = mx.array([int(start_idx), int(eff_len)], dtype=mx.uint32)
    j_scale = _get_jensen_scale_mx(float(jensen_beta) * C_SIGMA_RB2_112)
    kern = _build_single_launch_indexer_rb2_112_batched_kernel(k_tile=k_tile, jensen_mode=jensen_mode)
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_b_t_4_128),
            mx.contiguous(mu_slots_2d.astype(mx.float32)),  # guard: allow-fp32
            mx.contiguous(r_haar_f16),
            j_scale,
            mx.contiguous(keys_u64),
            mx.contiguous(complete_b_t.astype(mx.uint32)),
            mx.contiguous(slot_ids_u32.astype(mx.uint32).reshape(-1)),
            cfg,
        ],
        output_shapes=[(b_act, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, t_len, b_act),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=4)
def _build_rb2_112_q_prep_kernel():
    """Decoupled `RB2-112` query prep (`R_haar @ Q` + 4-bit bitplane packing) once per `(b, t)` (`fs-pxdg`)."""
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x;  // 0..127
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint q_t = threadgroup_position_in_grid.y;
    const uint b_act = threadgroup_position_in_grid.z;
    const uint slot = uint(slot_ids[b_act]);
    const uint T = uint(Q_shape[1]);

    threadgroup float q_sh[4 * 128];
    threadgroup uint kidx_sh[4 * 128];
    threadgroup float sg_mu[16];
    threadgroup float sg_q2[16];
    threadgroup float sg_mx[16];

    const float mu_v = mu_slots[size_t(slot) * 128u + tid];
    const size_t q_off = (size_t(b_act) * size_t(T) + size_t(q_t)) * 512u;
    float qv[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        qv[g] = float(Q[q_off + g * 128u + tid]);
        q_sh[g * 128u + tid] = qv[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* r_row = r_haar_f16 + size_t(tid) * 128u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 128u; j += 4u) {
        float r0 = float(r_row[j + 0u]);
        float r1 = float(r_row[j + 1u]);
        float r2 = float(r_row[j + 2u]);
        float r3 = float(r_row[j + 3u]);
        acc0 = metal::fma(r0, q_sh[0u   + j], metal::fma(r1, q_sh[1u   + j], metal::fma(r2, q_sh[2u   + j], metal::fma(r3, q_sh[3u   + j], acc0))));
        acc1 = metal::fma(r0, q_sh[128u + j], metal::fma(r1, q_sh[129u + j], metal::fma(r2, q_sh[130u + j], metal::fma(r3, q_sh[131u + j], acc1))));
        acc2 = metal::fma(r0, q_sh[256u + j], metal::fma(r1, q_sh[257u + j], metal::fma(r2, q_sh[258u + j], metal::fma(r3, q_sh[259u + j], acc2))));
        acc3 = metal::fma(r0, q_sh[384u + j], metal::fma(r1, q_sh[385u + j], metal::fma(r2, q_sh[386u + j], metal::fma(r3, q_sh[387u + j], acc3))));
    }
    const float w_lm = (tid < 112u) ? LAM0 : MU1;
    const float qt_v[4] = {acc0 * w_lm, acc1 * w_lm, acc2 * w_lm, acc3 * w_lm};
    const float j_sc = jensen_scale[0];

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        float p_mu = simd_sum(qv[g] * mu_v);
        float p_q2 = simd_sum(qv[g] * qv[g]);
        float mx_v = simd_max(metal::abs(qt_v[g]));
        if (lane == 0u) {
            sg_mu[g * 4u + sg] = p_mu;
            sg_q2[g * 4u + sg] = p_q2;
            sg_mx[g * 4u + sg] = mx_v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t qm_base = (size_t(b_act) * size_t(T) + size_t(q_t)) * 12u;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint gb = g * 4u;
        float q_mu   = sg_mu[gb + 0u] + sg_mu[gb + 1u] + sg_mu[gb + 2u] + sg_mu[gb + 3u];
        float q_norm = metal::sqrt(metal::max(sg_q2[gb + 0u] + sg_q2[gb + 1u] + sg_q2[gb + 2u] + sg_q2[gb + 3u], 0.0f));
        float qmax   = metal::max(metal::max(sg_mx[gb + 0u], sg_mx[gb + 1u]), metal::max(sg_mx[gb + 2u], sg_mx[gb + 3u]));

        uint k_idx = 0u;
        float q_scale = 0.0f;
        if (qmax >= 1e-8f) {
            float delta = qmax / 15.0f;
            q_scale = delta * INV_SQRT_128;
            int ki = int(metal::floor((qt_v[g] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }
        kidx_sh[g * 128u + tid] = k_idx;
        if (tid == 0u) {
            q_meta[qm_base + g * 3u + 0u] = q_mu;
            q_meta[qm_base + g * 3u + 1u] = q_scale;
            q_meta[qm_base + g * 3u + 2u] = j_sc * q_norm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint g = tid >> 2;
        uint bp = tid & 3u;
        uint base = g * 128u;
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0u; i < 64u; ++i) {
            q_lo |= (ulong((kidx_sh[base + i] >> bp) & 1u) << i);
            q_hi |= (ulong((kidx_sh[base + 64u + i] >> bp) & 1u) << i);
        }
        size_t qp_base = (size_t(b_act) * size_t(T) + size_t(q_t)) * 48u;
        q_planes[qp_base + g * 12u + bp]      = q_lo;
        q_planes[qp_base + g * 12u + 4u + bp] = q_hi;
        q_planes[qp_base + g * 12u + 8u + bp] = q_hi & MASK48;
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_idx_rb2_112_q_prep",
        input_names=["Q", "mu_slots", "r_haar_f16", "jensen_scale", "slot_ids"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=16)
def _build_rb2_112_score_qt4_kernel(k_tile: int = 2, jensen_mode: str = "linear"):
    """Q_TILE=4 batched `RB2-112` scorer reusing each 32 B key load across 4 queries (`fs-pxdg`)."""
    assert k_tile in (1, 2, 4)
    assert jensen_mode in ("linear", "gauss")
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM_RATIO = {LAM_RATIO_D128:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr float INV_SQRT_2PI = {INV_SQRT_2PI:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    if jensen_mode == "linear":
        relu_stmt = "blk_acc += metal::max(metal::fma(-qm_sh[qm_q + g * 3u + 2u], w, s_g), 0.0f);"
    else:
        relu_stmt = (
            "float sig_g = qm_sh[qm_q + g * 3u + 2u] * w; "
            "if (sig_g > 0.0f) { "
            "float zg = metal::clamp(s_g / metal::max(sig_g, 1e-6f), -12.0f, 12.0f); "
            "blk_acc += metal::max(metal::max(s_g, 0.0f) - sig_g * INV_SQRT_2PI * metal::fast::exp(-0.5f * zg * zg), 0.0f); "
            "} else { blk_acc += metal::max(s_g, 0.0f); }"
        )
    source = f"""
    constexpr uint TG_X = 128u;
    constexpr uint K_TILE = {k_tile}u;
    constexpr uint Q_TILE = 4u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint qt_blk = threadgroup_position_in_grid.y;
    const uint b_act = threadgroup_position_in_grid.z;

    const uint T = uint(q_planes_shape[1]);
    const uint cap_k = uint(keys_u64_shape[1]);
    const uint slot = uint(slot_ids[b_act]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint out_len = uint(slice_cfg[1]);
    const uint t0 = qt_blk * Q_TILE;
    if (t0 >= T) return;
    const uint tmax = min(Q_TILE, T - t0);

    const uint b0 = tg_id * (TG_X * K_TILE) + tid;
    if (tg_id * (TG_X * K_TILE) >= out_len) return;

    threadgroup ulong qp_sh[Q_TILE * 48u];
    threadgroup float qm_sh[Q_TILE * 12u];
    threadgroup uint comp_sh[Q_TILE];

    for (uint i = tid; i < tmax * 48u; i += 128u) {{
        uint qt = i / 48u;
        uint off = i - qt * 48u;
        qp_sh[i] = q_planes[(size_t(b_act) * size_t(T) + size_t(t0 + qt)) * 48u + off];
    }}
    if (tid < tmax * 12u) {{
        uint qt = tid / 12u;
        uint off = tid - qt * 12u;
        qm_sh[tid] = q_meta[(size_t(b_act) * size_t(T) + size_t(t0 + qt)) * 12u + off];
    }}
    if (tid < tmax) {{
        comp_sh[tid] = uint(complete_b_t[size_t(b_act) * size_t(T) + size_t(t0 + tid)]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_comp = 0u;
    for (uint qt = 0u; qt < tmax; ++qt) max_comp = max(max_comp, comp_sh[qt]);

    const device ulong* k_slot = keys_u64 + size_t(slot) * size_t(cap_k) * 4u;
    const size_t sc_b_off = size_t(b_act) * size_t(T) * size_t(out_len);

    #pragma unroll
    for (uint ti = 0u; ti < K_TILE; ++ti) {{
        uint b = b0 + ti * TG_X;
        if (b >= out_len) break;
        if (b >= max_comp) {{
            for (uint qt = 0u; qt < tmax; ++qt) {{
                scores[sc_b_off + size_t(t0 + qt) * size_t(out_len) + size_t(b)] = -INFINITY;
            }}
            continue;
        }}
        const ulong4 k = *(const device ulong4*)(k_slot + size_t(start_idx + b) * 4u);
        const ulong s1_hi = k.w & MASK48;
        const float w = float(as_type<half>(ushort(k.w >> 48)));

        for (uint qt = 0u; qt < tmax; ++qt) {{
            if (b >= comp_sh[qt]) {{
                scores[sc_b_off + size_t(t0 + qt) * size_t(out_len) + size_t(b)] = -INFINITY;
                continue;
            }}
            float blk_acc = 0.0f;
            const uint qp_q = qt * 48u;
            const uint qm_q = qt * 12u;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {{
                const uint qb = qp_q + g * 12u;
                int a0 = 0, a1 = 0;
                #pragma unroll
                for (uint bp = 0u; bp < 4u; ++bp) {{
                    ulong qlo = qp_sh[qb + bp];
                    ulong qhi = qp_sh[qb + 4u + bp];
                    ulong qhm = qp_sh[qb + 8u + bp];
                    int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
                    int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
                    a0 += (1 << bp) * (128 - 2 * p0);
                    a1 += (1 << bp) * (112 - 2 * p1);
                }}
                float s_g = qm_sh[qm_q + g * 3u + 0u] + qm_sh[qm_q + g * 3u + 1u] * w * metal::fma(LAM_RATIO, float(a1), float(a0));
                {relu_stmt}
            }}
            scores[sc_b_off + size_t(t0 + qt) * size_t(out_len) + size_t(b)] = blk_acc * INV_SQRT_128;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_idx_rb2_112_qt4_kt{k_tile}_{jensen_mode}",
        input_names=["q_planes", "q_meta", "keys_u64", "complete_b_t", "slot_ids", "slice_cfg"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def indexer_rb2_112_prefill_qt4_metal(
    q_b_t_4_128: mx.array,
    mu_slots_2d: mx.array,
    r_haar_f16: mx.array,
    keys_u64: mx.array,
    complete_b_t: mx.array,
    slot_ids_u32: mx.array,
    *,
    jensen_beta: float = 0.0,
    start_idx: int = 0,
    out_len: int | None = None,
    k_tile: int = 2,
    jensen_mode: str = "linear",
) -> mx.array:
    """Decoupled `q_prep` + `Q_TILE=4` batched `RB2-112` prefill Metal scorer (`fs-pxdg`)."""
    b_act = int(complete_b_t.shape[0])
    t_len = int(complete_b_t.shape[1])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    if b_act == 0 or t_len == 0 or eff_len <= 0:
        return mx.full((b_act, t_len, max(eff_len, 0)), -mx.inf, dtype=mx.float32)  # guard: allow-fp32
    j_scale = _get_jensen_scale_mx(float(jensen_beta) * C_SIGMA_RB2_112)
    slots_c = mx.contiguous(slot_ids_u32.astype(mx.uint32).reshape(-1))
    q_planes, q_meta = _build_rb2_112_q_prep_kernel()(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_b_t_4_128),
            mx.contiguous(mu_slots_2d.astype(mx.float32)),  # guard: allow-fp32
            mx.contiguous(r_haar_f16),
            j_scale,
            slots_c,
        ],
        output_shapes=[(b_act, t_len, 48), (b_act, t_len, 12)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(128, t_len, b_act),
        threadgroup=(128, 1, 1),
    )
    cfg = mx.array([int(start_idx), int(eff_len)], dtype=mx.uint32)
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = _build_rb2_112_score_qt4_kernel(k_tile=k_tile, jensen_mode=jensen_mode)(  # guard: allow-fp32
        inputs=[
            q_planes,
            q_meta,
            mx.contiguous(keys_u64),
            mx.contiguous(complete_b_t.astype(mx.uint32)),
            slots_c,
            cfg,
        ],
        output_shapes=[(b_act, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, (t_len + 3) // 4, b_act),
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

@lru_cache(maxsize=64)
def _sample_haar_orthogonal_cached(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    g = rng.standard_normal((n, n), dtype=np.float64)
    q, r = np.linalg.qr(g)
    q *= np.sign(np.diag(r))[None, :]
    out = q.astype(np.float32)
    out.setflags(write=False)
    return out


def _sample_haar_orthogonal(n: int, seed: int) -> np.ndarray:
    return _sample_haar_orthogonal_cached(int(n), int(seed)).copy()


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


def _score_rb2_112_batched_cpu(
    q_b_t_4_128: mx.array,
    mu_slots_2d: mx.array,
    r_haar_f16: mx.array,
    keys_u64: mx.array,
    complete_b_t: mx.array,
    slot_ids_u32: mx.array,
    *,
    jensen_beta: float = 0.0,
    start_idx: int = 0,
    out_len: int | None = None,
) -> mx.array:
    """Exact CPU reference scorer matching `_build_single_launch_indexer_rb2_112_batched_kernel`."""
    q_np = np.asarray(q_b_t_4_128.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    mu_np = np.asarray(mu_slots_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    r_np = np.asarray(r_haar_f16.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    k_u64 = np.asarray(keys_u64, dtype=np.uint64)
    comp_np = np.asarray(complete_b_t, dtype=np.int64)
    slots_np = np.asarray(slot_ids_u32, dtype=np.int64).reshape(-1)
    b_act, t_len = int(comp_np.shape[0]), int(comp_np.shape[1])
    eff_len = (int(k_u64.shape[1]) - int(start_idx)) if out_len is None else int(out_len)
    out = np.full((b_act, t_len, eff_len), -np.inf, dtype=np.float32)
    if eff_len == 0:
        return mx.array(out, dtype=mx.float32)  # guard: allow-fp32

    w_lm = np.where(np.arange(128) < 112, LAM0_D128, MU1_D128).astype(np.float32)
    j_scale = float(jensen_beta) * C_SIGMA_RB2_112
    shifts64 = np.arange(64, dtype=np.uint64)[None, :]
    shifts48 = np.arange(48, dtype=np.uint64)[None, :]

    for z in range(b_act):
        s = int(slots_np[z])
        max_c = min(eff_len, int(np.max(comp_np[z])))
        if max_c <= 0:
            continue
        kw = k_u64[s, start_idx : start_idx + max_c, :]  # [max_c, 4]
        s0_lo = ((kw[:, 0:1] >> shifts64) & np.uint64(1)).astype(np.float32) * 2.0 - 1.0
        s0_hi = ((kw[:, 1:2] >> shifts64) & np.uint64(1)).astype(np.float32) * 2.0 - 1.0
        s1_lo = ((kw[:, 2:3] >> shifts64) & np.uint64(1)).astype(np.float32) * 2.0 - 1.0
        s1_hi = ((kw[:, 3:4] >> shifts48) & np.uint64(1)).astype(np.float32) * 2.0 - 1.0
        w_u16 = (kw[:, 3] >> np.uint64(48)).astype(np.uint16)
        w = w_u16.view(np.float16).astype(np.float32)

        k_code = np.concatenate([s0_lo, s0_hi], axis=1)
        k_code[:, :64] += LAM_RATIO_D128 * s1_lo
        k_code[:, 64:112] += LAM_RATIO_D128 * s1_hi
        kw_mat = k_code * w[:, None]  # [max_c, 128]

        qz = q_np[z]  # [T, 4, 128]
        mu_s = mu_np[s]  # [128]
        q_mu = np.einsum("tgd,d->tg", qz, mu_s)
        q_norm = np.linalg.norm(qz, axis=-1)
        qt = np.einsum("tgd,md->tgm", qz, r_np) * w_lm[None, None, :]
        qmax = np.max(np.abs(qt), axis=-1, keepdims=True)
        valid_q = qmax >= 1e-8
        delta = np.where(valid_q, qmax / 15.0, 1.0)
        k_idx = np.where(
            valid_q,
            np.clip(np.floor((qt / delta + 15.0) * 0.5 + 0.5), 0.0, 15.0),
            0.0,
        )
        q_int = np.where(valid_q, (2.0 * k_idx - 15.0) * delta * INV_SQRT_128, 0.0)
        raw = q_mu[:, :, None] + np.einsum("tgm,nm->tgn", q_int, kw_mat)
        if j_scale > 0.0:
            raw = raw - (j_scale * q_norm)[:, :, None] * w[None, None, :]
        sc = np.sum(np.maximum(raw, 0.0), axis=1) * INV_SQRT_128  # [T, max_c]
        for t in range(t_len):
            ct = min(eff_len, int(comp_np[z, t]))
            if ct > 0:
                out[z, t, :ct] = sc[t, :ct]
    return mx.array(out, dtype=mx.float32)  # guard: allow-fp32


class QSAIndexer32BCache:
    """`8x` compressed (`32 B/block`) QSA pooled index cache for `rb2_112_32b` (`b_slots >= 1`) or `composed_jensen_32b` (`b_slots == 1`).

    Uses deferred causal staging (`cal_blocks=512` = 2048 tokens) so chunked prefill, monolithic
    prefill, and token-by-token appends produce bit-for-bit identical calibration and packed
    words (`0.0` drift across chunk boundaries, `rewind_to`/`rewind_slot` rollback, `reset_slots`,
    and `snapshot_slot`/`restore_slot`).
    """

    def __init__(
        self,
        *,
        mode: Literal["rb2_112_32b", "composed_jensen_32b"] = "rb2_112_32b",
        compress_ratio: int = 4,
        jensen_beta: float | None = None,
        jensen_mode: Literal["linear"] = "linear",
        axis_mode: Literal["pc1", "mu", "e0_star"] = "pc1",
        profile: RoPEProfile = ROPE_QWEN4_INDEXER_D128,
        cal_blocks: int = 512,
        chunk_blocks: int = 1024,
        seed: int = 20261206,
        b_slots: int = 1,
    ) -> None:
        if mode not in ("rb2_112_32b", "composed_jensen_32b"):
            raise ValueError(f"Unsupported 32B indexer mode {mode!r}")
        if jensen_mode != "linear":
            raise ValueError(
                f"Unsupported jensen_mode {jensen_mode!r}; only 'linear' is supported"
            )
        if cal_blocks < 1:
            raise ValueError("cal_blocks must be positive")
        if isinstance(b_slots, bool) or not isinstance(b_slots, int) or b_slots < 1:
            raise ValueError("b_slots must be a positive integer")
        if b_slots > 1 and mode != "rb2_112_32b":
            raise ValueError(
                "Batched QSAIndexer32BCache (b_slots >= 2) only supports mode='rb2_112_32b'"
            )
        self.mode = mode
        self.compress_ratio = int(compress_ratio)
        self.jensen_beta = float(
            (0.25 if mode == "composed_jensen_32b" else 0.0) if jensen_beta is None else jensen_beta
        )
        self.jensen_mode: Literal["linear"] = jensen_mode
        self.axis_mode = axis_mode
        self.profile = profile
        self.cal_blocks = int(cal_blocks)
        self.chunk_blocks = int(chunk_blocks)
        self.seed = int(seed)
        self.b_slots: int = int(b_slots)

        self.slot_n_blocks: list[int] = [0] * self.b_slots
        self.slot_calibrated: list[bool] = [False] * self.b_slots
        self.capacity: int = 0
        self._keys_u64: mx.array | None = None
        self._slot_staging_k: list[list[mx.array]] = [[] for _ in range(self.b_slots)]
        self._slot_n_staged: list[int] = [0] * self.b_slots
        # Single-slot backward-compatible aliases
        self._staging_k: list[mx.array] = self._slot_staging_k[0]
        self._staging_q: list[mx.array] = []

        self.mu_slots_mx: mx.array | None = None
        self.mu_mx: mx.array | None = None
        self.r_mat_f16_mx: mx.array | None = None
        self.c_pre_mx: mx.array | None = None
        self.e0_mx: mx.array | None = None
        self.s_head_mx: mx.array | None = None

    @property
    def n_blocks(self) -> int:
        return self.slot_n_blocks[0] if self.b_slots == 1 else max(self.slot_n_blocks)

    @n_blocks.setter
    def n_blocks(self, value: int) -> None:
        if self.b_slots != 1:
            raise AttributeError("Use slot_n_blocks for multi-slot QSAIndexer32BCache")
        self.slot_n_blocks[0] = int(value)

    @property
    def calibrated(self) -> bool:
        return self.slot_calibrated[0] if self.b_slots == 1 else all(self.slot_calibrated)

    @calibrated.setter
    def calibrated(self, value: bool) -> None:
        if self.b_slots != 1:
            raise AttributeError("Use slot_calibrated for multi-slot QSAIndexer32BCache")
        self.slot_calibrated[0] = bool(value)

    @property
    def _n_staged(self) -> int:
        return self._slot_n_staged[0]

    @_n_staged.setter
    def _n_staged(self, value: int) -> None:
        self._slot_n_staged[0] = int(value)

    def _validate_slot_id(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or not 0 <= slot_id < self.b_slots:
            raise ValueError(f"slot_id {slot_id!r} out of range [0, {self.b_slots})")
        return int(slot_id)

    def _validate_slot_ids(self, slot_ids: Sequence[int] | None, expected_len: int | None = None) -> tuple[int, ...]:
        if slot_ids is None:
            n = self.b_slots if expected_len is None else int(expected_len)
            if n < 1 or n > self.b_slots:
                raise ValueError(f"Expected 1..{self.b_slots} slots, got {n}")
            return tuple(range(n))
        slots = tuple(self._validate_slot_id(s) for s in slot_ids)
        if expected_len is not None and len(slots) != int(expected_len):
            raise ValueError(f"slot_ids length {len(slots)} != expected {expected_len}")
        if len(set(slots)) != len(slots):
            raise ValueError(f"Duplicate slot_ids {slots!r}")
        return slots

    def slot_mu(self, slot_id: int) -> mx.array | None:
        s = self._validate_slot_id(slot_id)
        if not self.slot_calibrated[s]:
            return None
        if self.mu_slots_mx is not None:
            return self.mu_slots_mx[s]
        return self.mu_mx if s == 0 else None

    def slot_staged_blocks(self, slot_id: int) -> mx.array | None:
        s = self._validate_slot_id(slot_id)
        if self.slot_calibrated[s] or self._slot_n_staged[s] == 0:
            return None
        bufs = self._slot_staging_k[s]
        return bufs[0] if len(bufs) == 1 else mx.concatenate(bufs, axis=0)

    def _ensure_shared_r_and_mu_bank(self) -> None:
        if self.r_mat_f16_mx is None:
            self.r_mat_f16_mx = mx.array(_sample_haar_orthogonal(128, self.seed), dtype=mx.float16)
        if self.mu_slots_mx is None:
            self.mu_slots_mx = mx.zeros((self.b_slots, 128), dtype=mx.float32)  # guard: allow-fp32

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u64 is not None:
            return
        new_cap = ((needed + self.chunk_blocks - 1) // self.chunk_blocks) * self.chunk_blocks
        buf = mx.zeros((self.b_slots, new_cap, 4), dtype=mx.uint64)
        if self._keys_u64 is not None:
            max_cal = max(
                (self.slot_n_blocks[i] for i in range(self.b_slots) if self.slot_calibrated[i]),
                default=0,
            )
            copy_n = min(self.capacity, max_cal)
            if copy_n > 0:
                buf[:, :copy_n, :] = self._keys_u64[:, :copy_n, :]
        self._keys_u64 = buf
        self.capacity = new_cap

    def calibrate_slot_from_prefill(
        self,
        slot_id: int,
        pooled_post_k: mx.array,
        *,
        pooled_pre_k: mx.array | None = None,
        q_prefill: mx.array | None = None,
    ) -> None:
        """Calibrate `slot_id` causally once from `[N_blk, 128]` prefill pooled index keys."""
        s = self._validate_slot_id(slot_id)
        k_2d = pooled_post_k.reshape(-1, 128)
        n_b = int(k_2d.shape[0])
        if n_b == 0:
            raise ValueError("Cannot calibrate QSAIndexer32BCache from 0 blocks")

        if self.mode == "rb2_112_32b":
            # Pure device FP32 mean: zero GPU->CPU sync and 0.0 drift between b_slots=1 and b_slots>=2!
            mu_s = mx.mean(k_2d.astype(mx.float32), axis=0)  # guard: allow-fp32
            self._ensure_shared_r_and_mu_bank()
            assert self.mu_slots_mx is not None
            self.mu_slots_mx[s] = mu_s
            if s == 0:
                self.mu_mx = self.mu_slots_mx[0]
            self.slot_calibrated[s] = True
            return

        # Composed Carrier + Defl128 calibration (b_slots == 1 only)
        if s != 0:
            raise ValueError("composed_jensen_32b only supports slot 0")
        k_post = np.array(k_2d.astype(mx.float32)).reshape(-1, 128)  # guard: allow-fp32
        if pooled_pre_k is not None:
            c_pre = np.array(pooled_pre_k.astype(mx.float32)).reshape(-1, 128).mean(axis=0).astype(np.float32)  # guard: allow-fp32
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
                np.array(q_prefill.astype(mx.float32)).reshape(-1, 128), kc, mu_hint=mu_hat  # guard: allow-fp32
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
        self.mu_slots_mx = self.mu_mx[None, :]
        self.e0_mx = mx.array(e0, dtype=mx.float32)  # guard: allow-fp32
        self.s_head_mx = mx.array([s_head], dtype=mx.float32)  # guard: allow-fp32
        self.r_mat_f16_mx = mx.array(r_eff, dtype=mx.float16)
        self.slot_calibrated[0] = True

    def calibrate_from_prefill(
        self,
        pooled_post_k: mx.array,
        *,
        pooled_pre_k: mx.array | None = None,
        q_prefill: mx.array | None = None,
    ) -> None:
        """Calibrate slot 0 causally once from `[N_blk, 128]` prefill pooled index keys."""
        self.calibrate_slot_from_prefill(
            0, pooled_post_k, pooled_pre_k=pooled_pre_k, q_prefill=q_prefill
        )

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
        self._keys_u64[0:1, dst_start : dst_start + m, :] = packed

    def _encode_and_write_slots(self, items: Sequence[tuple[int, int, mx.array]]) -> None:
        """Encode and scatter `(slot_id, dst_start, k_2d)` entries in ONE batched GPU launch."""
        if not items:
            return
        if self.b_slots == 1 and len(items) == 1 and items[0][0] == 0:
            self._encode_and_write(items[0][1], items[0][2])
            return
        assert self.mode == "rb2_112_32b"
        max_end = max(dst + int(k.shape[0]) for _, dst, k in items)
        self._ensure_capacity(max_end)
        assert self._keys_u64 is not None and self.mu_slots_mx is not None and self.r_mat_f16_mx is not None

        counts = [int(k.shape[0]) for _, _, k in items]
        uniform_m = counts[0] if len(set(counts)) == 1 else None
        if uniform_m is not None:
            slots = [s for s, _, _ in items]
            dsts = [d for _, d, _ in items]
            k_stack = mx.stack([k for _, _, k in items], axis=0)  # [S_act, m, 128]
            slots_u32 = mx.array(slots, dtype=mx.uint32)
            packed = encode_blocks_rb2_112_batched_gpu(
                k_stack, self.mu_slots_mx, self.r_mat_f16_mx, slots_u32
            )
            if len(set(dsts)) == 1:
                d0 = dsts[0]
                if slots == list(range(self.b_slots)):
                    self._keys_u64[:, d0 : d0 + uniform_m, :] = packed
                elif len(slots) == 1:
                    s0 = slots[0]
                    self._keys_u64[s0 : s0 + 1, d0 : d0 + uniform_m, :] = packed
                else:
                    # MLX Metal GPU scatter supports uint32 (not uint64); zero-copy view preserves all 64 bits.
                    slot_i32 = mx.array(slots, dtype=mx.int32)
                    buf_u32 = self._keys_u64.view(mx.uint32)
                    buf_u32[slot_i32, d0 : d0 + uniform_m, :] = packed.view(mx.uint32)
                    self._keys_u64 = buf_u32.view(mx.uint64)
            elif uniform_m == 1:
                slot_i32 = mx.array(slots, dtype=mx.int32)
                dst_i32 = mx.array(dsts, dtype=mx.int32)
                buf_u32 = self._keys_u64.view(mx.uint32)
                buf_u32[slot_i32, dst_i32] = packed[:, 0, :].view(mx.uint32)
                self._keys_u64 = buf_u32.view(mx.uint64)
            else:
                slot_i32 = mx.array(slots, dtype=mx.int32)
                cols = mx.array(dsts, dtype=mx.int32)[:, None] + mx.arange(uniform_m, dtype=mx.int32)[None, :]
                buf_u32 = self._keys_u64.view(mx.uint32)
                buf_u32[slot_i32[:, None], cols] = packed.view(mx.uint32)
                self._keys_u64 = buf_u32.view(mx.uint64)
            return

        # Ragged multi-slot append: single flat GPU encode + single zero-copy uint32 view scatter
        k_cat = mx.concatenate([k for _, _, k in items], axis=0)[None, :, :]  # [1, M_tot, 128]
        blk_slots: list[int] = []
        blk_cols: list[int] = []
        for s, dst, k in items:
            m = int(k.shape[0])
            blk_slots.extend([s] * m)
            blk_cols.extend(range(dst, dst + m))
        blk_slots_u32 = mx.array(blk_slots, dtype=mx.uint32)
        packed = encode_blocks_rb2_112_batched_gpu(
            k_cat, self.mu_slots_mx, self.r_mat_f16_mx, blk_slots_u32
        )
        buf_u32 = self._keys_u64.view(mx.uint32)
        buf_u32[
            mx.array(blk_slots, dtype=mx.int32), mx.array(blk_cols, dtype=mx.int32)
        ] = packed[0].view(mx.uint32)
        self._keys_u64 = buf_u32.view(mx.uint64)

    def _flush_calibration_slots(self, slot_ids: Sequence[int]) -> None:
        encode_items: list[tuple[int, int, mx.array]] = []
        for s in slot_ids:
            if self.slot_calibrated[s] or self._slot_n_staged[s] == 0:
                continue
            bufs = self._slot_staging_k[s]
            all_k = bufs[0] if len(bufs) == 1 else mx.concatenate(bufs, axis=0)
            cal_n = min(int(all_k.shape[0]), self.cal_blocks)
            q_cal = (
                (self._staging_q[0] if len(self._staging_q) == 1 else mx.concatenate(self._staging_q, axis=0))
                if (s == 0 and self._staging_q)
                else None
            )
            self.calibrate_slot_from_prefill(s, all_k[:cal_n], q_prefill=q_cal)
            self._slot_staging_k[s].clear()
            if s == 0:
                self._staging_q.clear()
            self._slot_n_staged[s] = 0
            self.slot_n_blocks[s] = 0
            encode_items.append((s, 0, all_k))
        if encode_items:
            self._encode_and_write_slots(encode_items)
            for s, dst, all_k in encode_items:
                self.slot_n_blocks[s] = dst + int(all_k.shape[0])

    def _flush_calibration(self) -> None:
        self._flush_calibration_slots((0,))

    def append_slots_blocks(
        self,
        slot_blocks: Sequence[tuple[int, mx.array]],
        *,
        q_prefill: mx.array | None = None,
    ) -> None:
        """Encode and append pooled post-RoPE blocks across one or more slots in ONE batched GPU launch."""
        if not slot_blocks:
            return
        seen: set[int] = set()
        newly_ready: list[int] = []
        encode_items: list[tuple[int, int, mx.array]] = []
        for raw_s, pooled_post_k in slot_blocks:
            s = self._validate_slot_id(raw_s)
            if s in seen:
                raise ValueError(f"Duplicate slot_id {s} in append_slots_blocks")
            seen.add(s)
            k_2d = pooled_post_k.reshape(-1, 128)
            m = int(k_2d.shape[0])
            if m == 0:
                continue
            if not self.slot_calibrated[s]:
                self._slot_staging_k[s].append(k_2d)
                if s == 0 and q_prefill is not None:
                    self._staging_q.append(q_prefill.reshape(-1, 128))
                self._slot_n_staged[s] += m
                self.slot_n_blocks[s] += m
                if self._slot_n_staged[s] >= self.cal_blocks:
                    newly_ready.append(s)
            else:
                encode_items.append((s, self.slot_n_blocks[s], k_2d))

        for s in newly_ready:
            bufs = self._slot_staging_k[s]
            all_k = bufs[0] if len(bufs) == 1 else mx.concatenate(bufs, axis=0)
            cal_n = min(int(all_k.shape[0]), self.cal_blocks)
            q_cal = (
                (self._staging_q[0] if len(self._staging_q) == 1 else mx.concatenate(self._staging_q, axis=0))
                if (s == 0 and self._staging_q)
                else None
            )
            self.calibrate_slot_from_prefill(s, all_k[:cal_n], q_prefill=q_cal)
            self._slot_staging_k[s].clear()
            if s == 0:
                self._staging_q.clear()
            self._slot_n_staged[s] = 0
            self.slot_n_blocks[s] = 0
            encode_items.append((s, 0, all_k))

        if encode_items:
            self._encode_and_write_slots(encode_items)
            for s, dst, k_2d in encode_items:
                self.slot_n_blocks[s] = dst + int(k_2d.shape[0])

    def append_blocks(
        self,
        pooled_post_k: mx.array,
        *,
        q_prefill: mx.array | None = None,
        slot_id: int = 0,
    ) -> None:
        """Encode and append `[M, 128]` pooled post-RoPE blocks to `slot_id` (default 0)."""
        self.append_slots_blocks(((slot_id, pooled_post_k),), q_prefill=q_prefill)

    def score_slots(
        self,
        iq_4d: mx.array,
        complete_b_t: mx.array,
        *,
        slot_ids: Sequence[int] | None = None,
        out_len: int | None = None,
    ) -> mx.array:
        """Score `[B_act, T, out_len]` blocks across `slot_ids` in ONE batched Metal launch (`grid.z = B_act`)."""
        if iq_4d.ndim != 4 or int(iq_4d.shape[2]) != 4 or int(iq_4d.shape[3]) != 128:
            raise ValueError(f"iq_4d must have shape [B_act, T, 4, 128], got {iq_4d.shape}")
        b_act, t_len = int(iq_4d.shape[0]), int(iq_4d.shape[1])
        comp = complete_b_t[None, :] if complete_b_t.ndim == 1 else complete_b_t
        if comp.shape != (b_act, t_len):
            raise ValueError(f"complete_b_t shape {comp.shape} != {(b_act, t_len)}")
        slots = self._validate_slot_ids(slot_ids, expected_len=b_act)

        if self.b_slots == 1 and slots == (0,) and self.mode == "composed_jensen_32b":
            return self.score_blocks(iq_4d, comp[0])

        uncal = [s for s in slots if not self.slot_calibrated[s]]
        if uncal:
            for s in uncal:
                if self._slot_n_staged[s] == 0:
                    raise RuntimeError(f"QSAIndexer32BCache slot {s} must receive blocks before scoring.")
            self._flush_calibration_slots(uncal)

        max_slot_blk = max(self.slot_n_blocks[s] for s in slots)
        if self._keys_u64 is None or any(self.slot_n_blocks[s] == 0 for s in slots):
            raise RuntimeError("QSAIndexer32BCache slots must receive blocks before scoring.")
        assert self.mu_slots_mx is not None and self.r_mat_f16_mx is not None

        eff_len = max_slot_blk if out_len is None else min(int(out_len), self.capacity)
        if eff_len <= 0:
            raise RuntimeError("QSAIndexer32BCache out_len must be positive.")

        slots_u32 = mx.array(slots, dtype=mx.uint32)
        if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            return _score_rb2_112_batched_cpu(
                iq_4d,
                self.mu_slots_mx,
                self.r_mat_f16_mx,
                self._keys_u64,
                comp,
                slots_u32,
                jensen_beta=self.jensen_beta,
                out_len=eff_len,
            )
        kt = 2 if eff_len <= 8192 else 4
        if t_len >= 16 and eff_len >= 1024:
            return indexer_rb2_112_prefill_qt4_metal(
                iq_4d,
                self.mu_slots_mx,
                self.r_mat_f16_mx,
                self._keys_u64,
                comp,
                slots_u32,
                jensen_beta=self.jensen_beta,
                out_len=eff_len,
                k_tile=kt,
                jensen_mode=self.jensen_mode,
            )
        return indexer_rb2_112_batched_single_launch_metal(
            iq_4d,
            self.mu_slots_mx,
            self.r_mat_f16_mx,
            self._keys_u64,
            comp,
            slots_u32,
            jensen_beta=self.jensen_beta,
            out_len=eff_len,
            k_tile=kt,
            jensen_mode=self.jensen_mode,
        )

    def select_blocks_prefill(
        self,
        iq_4d: mx.array,
        complete_b_t: mx.array,
        *,
        block_topk: int = 512,
        slot_ids: Sequence[int] | None = None,
        out_len: int | None = None,
    ) -> mx.array:
        """Score and select exact FP32 top-`block_topk` indices using `Q_TILE=4` + `Hist11Exact` (`fs-pxdg`)."""
        from .topk_metal import hist11_fp16bin_topk_f32_metal

        if out_len is not None and int(out_len) <= 0:
            raise RuntimeError("QSAIndexer32BCache out_len must be positive.")
        comp = complete_b_t[None, :] if complete_b_t.ndim == 1 else complete_b_t
        if slot_ids is None and self.b_slots == 1 and out_len is None:
            scores = self.score_blocks(iq_4d, comp[0])
        elif slot_ids is None and self.b_slots == 1 and self.mode == "composed_jensen_32b":
            scores = self.score_blocks(iq_4d, comp[0])
            if out_len is not None and int(scores.shape[-1]) > int(out_len):
                scores = scores[..., : int(out_len)]
        else:
            scores = self.score_slots(iq_4d, comp, slot_ids=slot_ids, out_len=out_len)
        return hist11_fp16bin_topk_f32_metal(scores, comp, k=block_topk)

    def score_blocks(self, iq_4d: mx.array, complete_per_t: mx.array) -> mx.array:
        """Score all `[1, T, n_blocks]` blocks of slot 0 in ONE Metal launch (`iq_4d`: `[1, T, 4, 128]`)."""
        if not self.slot_calibrated[0]:
            if self._slot_n_staged[0] > 0:
                self._flush_calibration_slots((0,))
            else:
                raise RuntimeError("QSAIndexer32BCache must receive blocks before scoring.")
        if self._keys_u64 is None or self.slot_n_blocks[0] == 0:
            raise RuntimeError("QSAIndexer32BCache must receive blocks before scoring.")
        assert self.mu_mx is not None and self.r_mat_f16_mx is not None
        t_len = int(complete_per_t.shape[0])
        if self.mode == "rb2_112_32b" and not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            assert self.mu_slots_mx is not None
            return _score_rb2_112_batched_cpu(
                iq_4d,
                self.mu_slots_mx,
                self.r_mat_f16_mx,
                self._keys_u64,
                complete_per_t[None, :],
                mx.zeros((1,), dtype=mx.uint32),
                jensen_beta=self.jensen_beta,
                out_len=self.slot_n_blocks[0],
            )
        kt = 2 if self.slot_n_blocks[0] <= 8192 else 4
        if self.mode == "rb2_112_32b":
            if t_len >= 16 and self.slot_n_blocks[0] >= 1024:
                mu_2d = self.mu_slots_mx if self.mu_slots_mx is not None else self.mu_mx[None, :]
                return indexer_rb2_112_prefill_qt4_metal(
                    iq_4d,
                    mu_2d,
                    self.r_mat_f16_mx,
                    self._keys_u64[0:1] if self.b_slots > 1 else self._keys_u64,
                    complete_per_t[None, :],
                    mx.zeros((1,), dtype=mx.uint32),
                    jensen_beta=self.jensen_beta,
                    out_len=self.slot_n_blocks[0],
                    k_tile=kt,
                    jensen_mode=self.jensen_mode,
                )
            q_2d = mx.contiguous(iq_4d).reshape(t_len * 4, 128)
            return indexer_rb2_112_single_launch_metal(
                q_2d,
                self.mu_mx,
                self.r_mat_f16_mx,
                self._keys_u64[0:1] if self.b_slots > 1 else self._keys_u64,
                complete_per_t,
                jensen_beta=self.jensen_beta,
                out_len=self.slot_n_blocks[0],
                k_tile=kt,
                jensen_mode=self.jensen_mode,
            )
        q_2d = mx.contiguous(iq_4d).reshape(t_len * 4, 128)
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
            out_len=self.slot_n_blocks[0],
            pos_stride=self.compress_ratio,
            k_tile=kt,
            jensen_mode=self.jensen_mode,
            profile=self.profile,
        )

    def rewind_slot(self, slot_id: int, new_n_blocks: int) -> None:
        """Roll back `slot_id` to `new_n_blocks` without touching peer slots."""
        s = self._validate_slot_id(slot_id)
        cur = self.slot_n_blocks[s]
        if new_n_blocks < 0 or new_n_blocks > cur:
            raise ValueError(f"Invalid rewind_slot({s}, {new_n_blocks}) for n_blocks={cur}")
        target = int(new_n_blocks)
        if not self.slot_calibrated[s]:
            if target == 0:
                self._slot_staging_k[s].clear()
                if s == 0:
                    self._staging_q.clear()
            elif target < self._slot_n_staged[s]:
                bufs = self._slot_staging_k[s]
                all_k = bufs[0] if len(bufs) == 1 else mx.concatenate(bufs, axis=0)
                bufs[:] = [all_k[:target]]
            self._slot_n_staged[s] = target
        self.slot_n_blocks[s] = target

    def rewind_to(self, new_n_blocks: int, *, slot_id: int = 0) -> None:
        self.rewind_slot(slot_id, new_n_blocks)

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        """Reset chosen slots independently without disturbing peer slots or shared `R_haar`."""
        slots = self._validate_slot_ids(slot_ids)
        for s in slots:
            self.slot_n_blocks[s] = 0
            self.slot_calibrated[s] = False
            self._slot_staging_k[s].clear()
            self._slot_n_staged[s] = 0
            if s == 0:
                self._staging_q.clear()
                if self.b_slots == 1:
                    self.mu_mx = None
                    self.c_pre_mx = None
                    self.e0_mx = None
                    self.s_head_mx = None
                    if self.mode == "composed_jensen_32b":
                        self.r_mat_f16_mx = None
                        self.mu_slots_mx = None

    def snapshot_slot(self, slot_id: int, n_blocks: int | None = None) -> QSAIndexer32BSnapshot:
        """Capture a detached single-slot snapshot (`0.0` drift on restore to any slot)."""
        s = self._validate_slot_id(slot_id)
        live = self.slot_n_blocks[s]
        nb = live if n_blocks is None else int(n_blocks)
        if nb < 0 or nb > live:
            raise ValueError(f"Invalid snapshot n_blocks={nb} for slot {s} live n_blocks={live}")
        if self.slot_calibrated[s] and self._keys_u64 is not None:
            mu_s = self.slot_mu(s)
            return QSAIndexer32BSnapshot(
                mode=self.mode,
                compress_ratio=self.compress_ratio,
                jensen_beta=self.jensen_beta,
                axis_mode=self.axis_mode,
                cal_blocks=self.cal_blocks,
                seed=self.seed,
                n_blocks=nb,
                calibrated=True,
                keys_u64=_detach_copy(self._keys_u64[s : s + 1, :nb, :]),
                mu_mx=_detach_copy(mu_s) if mu_s is not None else None,
                r_mat_f16_mx=_detach_copy(self.r_mat_f16_mx) if self.r_mat_f16_mx is not None else None,
                c_pre_mx=_detach_copy(self.c_pre_mx) if (s == 0 and self.c_pre_mx is not None) else None,
                e0_mx=_detach_copy(self.e0_mx) if (s == 0 and self.e0_mx is not None) else None,
                s_head_mx=_detach_copy(self.s_head_mx) if (s == 0 and self.s_head_mx is not None) else None,
            )
        staged = None
        if nb > 0 and self._slot_staging_k[s]:
            bufs = self._slot_staging_k[s]
            all_k = bufs[0] if len(bufs) == 1 else mx.concatenate(bufs, axis=0)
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

    def snapshot(self, n_blocks: int | None = None) -> QSAIndexer32BSnapshot:
        return self.snapshot_slot(0, n_blocks=n_blocks)

    def restore_slot(self, slot_id: int, snap: QSAIndexer32BSnapshot) -> None:
        """Restore a detached `QSAIndexer32BSnapshot` into `slot_id` without touching peers."""
        s = self._validate_slot_id(slot_id)
        if not isinstance(snap, QSAIndexer32BSnapshot):
            raise TypeError("snap must be a QSAIndexer32BSnapshot")
        if snap.mode != self.mode or snap.compress_ratio != self.compress_ratio:
            raise ValueError("QSAIndexer32BSnapshot mode/compress_ratio mismatch")
        if self.b_slots > 1 and snap.calibrated and int(snap.seed) != self.seed:
            raise ValueError(
                f"Cannot restore snapshot with seed={snap.seed} into multi-slot cache with seed={self.seed}"
            )
        if self.b_slots == 1:
            self.jensen_beta = float(snap.jensen_beta)
            self.axis_mode = snap.axis_mode
            self.cal_blocks = int(snap.cal_blocks)
            self.seed = int(snap.seed)

        self._slot_staging_k[s].clear()
        if s == 0:
            self._staging_q.clear()
        self._slot_n_staged[s] = 0
        self.slot_n_blocks[s] = 0
        self.slot_calibrated[s] = bool(snap.calibrated)

        if snap.calibrated:
            if self.mode == "rb2_112_32b":
                if self.b_slots == 1 and snap.r_mat_f16_mx is not None:
                    self.r_mat_f16_mx = _detach_copy(snap.r_mat_f16_mx)
                self._ensure_shared_r_and_mu_bank()
                assert self.mu_slots_mx is not None
                if snap.mu_mx is not None:
                    self.mu_slots_mx[s] = _detach_copy(snap.mu_mx).astype(mx.float32)  # guard: allow-fp32
                    if s == 0:
                        self.mu_mx = self.mu_slots_mx[0]
            else:
                self.mu_mx = _detach_copy(snap.mu_mx) if snap.mu_mx is not None else None
                self.mu_slots_mx = self.mu_mx[None, :] if self.mu_mx is not None else None
                self.r_mat_f16_mx = _detach_copy(snap.r_mat_f16_mx) if snap.r_mat_f16_mx is not None else None
                self.c_pre_mx = _detach_copy(snap.c_pre_mx) if snap.c_pre_mx is not None else None
                self.e0_mx = _detach_copy(snap.e0_mx) if snap.e0_mx is not None else None
                self.s_head_mx = _detach_copy(snap.s_head_mx) if snap.s_head_mx is not None else None

            if snap.n_blocks > 0:
                assert snap.keys_u64 is not None
                self._ensure_capacity(snap.n_blocks)
                assert self._keys_u64 is not None
                self._keys_u64[s : s + 1, : snap.n_blocks, :] = snap.keys_u64
                self.slot_n_blocks[s] = int(snap.n_blocks)
            elif self.b_slots == 1:
                self._keys_u64 = None
                self.capacity = 0
        else:
            if self.b_slots == 1:
                self._keys_u64 = None
                self.capacity = 0
                self.mu_mx = None
                self.mu_slots_mx = None
                self.r_mat_f16_mx = None
                self.c_pre_mx = None
                self.e0_mx = None
                self.s_head_mx = None
            if snap.staged_k is not None and snap.n_blocks > 0:
                self._slot_staging_k[s].append(_detach_copy(snap.staged_k))
                self._slot_n_staged[s] = int(snap.n_blocks)
                self.slot_n_blocks[s] = int(snap.n_blocks)

    def restore(self, snap: QSAIndexer32BSnapshot) -> None:
        self.restore_slot(0, snap)

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for arr in (
            self._keys_u64,
            self.mu_slots_mx if self.mu_slots_mx is not None else self.mu_mx,
            self.r_mat_f16_mx,
            self.c_pre_mx,
            self.e0_mx,
            self.s_head_mx,
        ):
            if arr is not None:
                out.append(arr)
        for bufs in self._slot_staging_k:
            out.extend(bufs)
        return out

    def active_nbytes(self) -> int:
        total = 0
        for s in range(self.b_slots):
            if self.slot_calibrated[s]:
                total += int(self.slot_n_blocks[s] * 32)
            else:
                total += sum(int(k.nbytes) for k in self._slot_staging_k[s])
        return total
