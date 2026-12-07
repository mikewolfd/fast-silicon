#!/usr/bin/env python3
"""Track A2 [P2]: Single-Launch Fused 32 B/block Qwen4 Lightning Indexer Metal Kernels.

Fuses ALL 4 indexer heads' scoring + optional heteroscedastic Jensen-debiased ReLU
(`max(s_hat - beta * sigma, 0)` or exact Gaussian ReLU debiasing) + sum across 4 heads
+ `/ sqrt(128)` + causal block masking (`b < complete ? score : -INFINITY`) into ONE
single Metal kernel launch writing `[1, T, N_blk]` directly (zero `[4, N_blk]` DRAM
intermediate, 5 fewer launches vs prototype!).

Supports BOTH 32 B/block (8x compressed) codecs:
  1. `rb2_112`  : Non-deflated RB2-112-FP16-Q4 (GPU query prep + fused scorer + GPU block appender)
  2. `composed` : Composed Pre-RoPE Carrier + KeySketchDeflated32B (`phasor_tile4` with
                  `pos_stride=4` tuned for 16K..128K occupancy + `positions` mode for exact 0.0
                  rolling-ring invariance + GPU query prep + fused scorer + GPU block appender)
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from typing import Any

import mlx.core as mx
import numpy as np

WORK_DIR = Path(__file__).resolve().parent
SRC_EXP_DIR = Path(__file__).resolve().parent
for _p in (str(WORK_DIR), str(SRC_EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402
import fused_carrier_metal as fcm  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import phase2_baselines as p2  # noqa: E402

INV_SQRT_128 = 1.0 / math.sqrt(128.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

# Exact analytical constants for KeySketchDeflated32B (112 x 2-bit LM + 15 x 1-bit LM on 127 dims)
_D2_LM = 0.1174804
ALPHA_EFF_127 = (112.0 * (1.0 - _D2_LM) + 15.0 * (2.0 / math.pi)) / 127.0
V0_DEFL128 = (1.0 - ALPHA_EFF_127) / (127.0 * ALPHA_EFF_127)
C_SIGMA_DEFL128 = math.sqrt(V0_DEFL128) * ALPHA_EFF_127  # ~0.031379

# Exact analytical constants for RB2-112 (112 x 2-bit LM + 16 x 1-bit LM on 128 dims)
ALPHA_EFF_128 = (112.0 * (1.0 - _D2_LM) + 16.0 * (2.0 / math.pi)) / 128.0
V0_RB2_112 = (1.0 - ALPHA_EFF_128) / (128.0 * ALPHA_EFF_128)
C_SIGMA_RB2_112 = math.sqrt(V0_RB2_112) * ALPHA_EFF_128   # ~0.031407


# ===========================================================================
# 1. Single-Launch GPU Query Prep Kernels (RB2-112 & Composed Defl128)
# ===========================================================================

@lru_cache(maxsize=4)
def _build_q_rb2_112_prep_kernel():
    """Single-launch GPU query prep for RB2-112 (D=128, H_kv=1, arbitrary N_q = T*4)."""
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint qh = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    float qv = float(Q[qh * 128u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_mu = simd_sum(qv * float(mu[tid]));
    float p_q2 = simd_sum(qv * qv);
    threadgroup float sg_mu[4];
    threadgroup float sg_q2[4];
    if (lane == 0u) {
        sg_mu[sg] = p_mu;
        sg_q2[sg] = p_q2;
    }

    const device half* r_row = r_haar_f16 + size_t(tid) * 128u;
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128u; j += 4u) {
        acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
        acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
        acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
        acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
    }
    float rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[4];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q_norm = metal::sqrt(metal::max(sg_q2[0] + sg_q2[1] + sg_q2[2] + sg_q2[3], 0.0f));
    float qmax = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_128;
        int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
        k_idx = uint(clamp(ki, 0, 15));
    }
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        q_meta[qh * 3u + 0u] = q_mu;
        q_meta[qh * 3u + 1u] = q_scale;
        q_meta[qh * 3u + 2u] = jensen_scale[0] * q_norm;
    }
    if (tid < 4u) {
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) {
            q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
            q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        }
        q_planes[qh * 12u + tid]      = q_lo;
        q_planes[qh * 12u + 4u + tid] = q_hi;
        q_planes[qh * 12u + 8u + tid] = q_hi & MASK48;
    }
    """
    return mx.fast.metal_kernel(
        name="q_indexer_rb2_112_prep",
        input_names=["Q", "mu", "r_haar_f16", "jensen_scale"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_rb2_112_prep_metal(
    q_2d: mx.array,
    mu_1d: mx.array,
    r_haar_f16: mx.array,
    jensen_scale_arr: mx.array,
) -> tuple[mx.array, mx.array]:
    n_q = int(q_2d.shape[0])
    kern = _build_q_rb2_112_prep_kernel()
    q_planes, q_meta = kern(
        inputs=[q_2d, mu_1d, r_haar_f16, jensen_scale_arr],
        output_shapes=[(n_q, 12), (n_q, 3)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(128, n_q, 1),
        threadgroup=(128, 1, 1),
    )
    return q_planes, q_meta


@lru_cache(maxsize=4)
def _build_q_composed_indexer_prep_kernel():
    """Single-launch GPU query prep for Composed Indexer (D=128, H_kv=1, N_q=T*4) + Jensen sigma coeff."""
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint qh = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    float qv = float(Q[qh * 128u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_val  = float(c_pre[tid]);
    float p_mu   = simd_sum(qv * float(mu[tid]));
    float p_e0   = simd_sum(qv * float(e0[tid]));
    float p_nope = simd_sum((tid >= 64u) ? (qv * c_val) : 0.0f);
    float p_q2   = simd_sum(qv * qv);

    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    threadgroup float sg_nope[4];
    threadgroup float sg_q2[4];
    if (lane == 0u) {
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
        sg_q2[sg] = p_q2;
    }

    if (tid < 32u) {
        float qa = q_sh[tid];
        float qb = q_sh[tid + 32u];
        float ca = c_val;
        float cb = float(c_pre[tid + 32u]);
        q_ab[qh * 64u + tid * 2u + 0u] = metal::fma(qa, ca,  qb * cb);
        q_ab[qh * 64u + tid * 2u + 1u] = metal::fma(qb, ca, -qa * cb);
    }

    float rq_val = 0.0f;
    if (tid < 127u) {
        const device half* r_row = r_eff_f16 + size_t(tid) * 128u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 128u; j += 4u) {
            acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
        }
        rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    }
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[4];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu   = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q_nope = sg_nope[0] + sg_nope[1] + sg_nope[2] + sg_nope[3];
    float q_dot_e0 = sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3];
    float q_norm2  = sg_q2[0] + sg_q2[1] + sg_q2[2] + sg_q2[3];
    float sh = s_head[0];
    float q0 = q_dot_e0 * sh;
    float q_perp_norm = metal::sqrt(metal::max(q_norm2 - q_dot_e0 * q_dot_e0, 0.0f));
    float qmax = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_127 * sh;
        if (tid < 127u) {
            int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }
    }
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        q_meta[qh * 4u + 0u] = q_mu + q_nope;
        q_meta[qh * 4u + 1u] = q0;
        q_meta[qh * 4u + 2u] = q_scale;
        q_meta[qh * 4u + 3u] = jensen_scale[0] * sh * q_perp_norm;
    }
    if (tid < 4u) {
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) {
            q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
        }
        #pragma unroll
        for (uint i = 0; i < 63u; ++i) {
            q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        }
        q_planes[qh * 12u + tid]      = q_lo;
        q_planes[qh * 12u + 4u + tid] = q_hi;
        q_planes[qh * 12u + 8u + tid] = q_hi & MASK48;
    }
    """
    return mx.fast.metal_kernel(
        name="q_indexer_comp_defl128_prep",
        input_names=["Q", "mu", "e0", "s_head", "r_eff_f16", "c_pre", "jensen_scale"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_indexer_prep_metal(
    q_2d: mx.array,
    mu_1d: mx.array,
    e0_1d: mx.array,
    s_head_1: mx.array,
    r_eff_f16: mx.array,
    c_pre_1d: mx.array,
    jensen_scale_arr: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    n_q = int(q_2d.shape[0])
    kern = _build_q_composed_indexer_prep_kernel()
    q_planes, q_meta, q_ab = kern(
        inputs=[q_2d, mu_1d, e0_1d, s_head_1, r_eff_f16, c_pre_1d, jensen_scale_arr],
        output_shapes=[(n_q, 12), (n_q, 4), (n_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(128, n_q, 1),
        threadgroup=(128, 1, 1),
    )
    return q_planes, q_meta, q_ab


# ===========================================================================
# 2. Single-Launch Fused 4-Head ReLU + Sum + /sqrt(128) + Causal Mask Kernels
# ===========================================================================

@lru_cache(maxsize=16)
def _build_fused_indexer_rb2_112_kernel(tg_x: int = 128, jensen_mode: str = "linear"):
    """Single-launch fused 4-head RB2-112 + Jensen + ReLU + sum/sqrt(128) + causal mask -> [1, T, out_len]."""
    assert jensen_mode in ("linear", "gauss")
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
constant constexpr float INV_SQRT_2PI = {INV_SQRT_2PI:.10f}f;
"""
    if jensen_mode == "linear":
        relu_expr = "metal::max(metal::fma(-qm_sh[g * 3u + 2u], w, s_g), 0.0f)"
    else:
        relu_expr = (
            "(qm_sh[g * 3u + 2u] > 0.0f ? "
            "metal::max(metal::max(s_g, 0.0f) - (qm_sh[g * 3u + 2u] * w) * INV_SQRT_2PI * "
            "metal::fast::exp(-0.5f * metal::clamp(s_g / metal::max(qm_sh[g * 3u + 2u] * w, 1e-6f), -12.0f, 12.0f) * "
            "metal::clamp(s_g / metal::max(qm_sh[g * 3u + 2u] * w, 1e-6f), -12.0f, 12.0f)), 0.0f) : metal::max(s_g, 0.0f))"
        )

    source = f"""
    constexpr uint TG_X = {tg_x}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint b = thread_position_in_grid.x;
    const uint q_t = threadgroup_position_in_grid.y;
    const uint start_idx = uint(slice_cfg[0]);
    const uint out_len   = uint(slice_cfg[1]);
    const uint comp_t    = uint(complete_per_t[q_t]);

    threadgroup ulong q_sh[48];
    threadgroup float qm_sh[12];
    const uint qp_base = q_t * 48u;
    const uint qm_base = q_t * 12u;
    if (tid < 48u) q_sh[tid] = q_planes[qp_base + tid];
    if (tid < 12u) qm_sh[tid] = q_meta[qm_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b >= out_len) return;
    if (b >= comp_t) {{
        blk_scores[size_t(q_t) * out_len + b] = -INFINITY;
        return;
    }}

    const ulong4 k = *(const device ulong4*)(keys_u64 + size_t(start_idx + b) * 4u);
    const ulong s1_hi = k.w & MASK48;
    const float w = float(as_type<half>(ushort(k.w >> 48)));

    float blk_acc = 0.0f;
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint bp = 0; bp < 4u; ++bp) {{
            ulong qlo = q_sh[qb + bp];
            ulong qhi = q_sh[qb + 4u + bp];
            ulong qhm = q_sh[qb + 8u + bp];
            int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
            int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
            acc0 += (1 << bp) * (128 - 2 * p0);
            acc1 += (1 << bp) * (112 - 2 * p1);
        }}
        float s_g = qm_sh[g * 3u + 0u] + qm_sh[g * 3u + 1u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0));
        blk_acc += {relu_expr};
    }}
    blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
    """
    return mx.fast.metal_kernel(
        name=f"fused_idx_rb2_112_tg{tg_x}_{jensen_mode}",
        input_names=["q_planes", "q_meta", "keys_u64", "complete_per_t", "slice_cfg"],
        output_names=["blk_scores"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=32)
def _build_fused_indexer_composed_kernel(
    variant: str = "phasor_tile4",
    tg_x: int = 128,
    pos_stride: int = 4,
    jensen_mode: str = "linear",
):
    """Single-launch fused 4-head Composed Carrier + Defl128 + Jensen + ReLU + sum/sqrt(128) + causal mask."""
    assert variant in ("phasor_tile4", "spectral_split", "positions")
    assert jensen_mode in ("linear", "gauss")
    p_split = fcm._default_p_split(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + f"constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;\n"
        + f"constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;\n"
        + f"constant constexpr float INV_SQRT_2PI = {INV_SQRT_2PI:.10f}f;\n"
        + fcm._metal_rope_const_header(
            pos_stride=pos_stride,
            mode=variant,
            p_split=p_split,
            phasor_step=tg_x,
        )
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

    preload = f"""
    constexpr uint TG_X = {tg_x}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint q_t = threadgroup_position_in_grid.y;
    const uint start_idx  = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint out_len    = uint(slice_cfg[2]);
    const uint comp_t     = uint(complete_per_t[q_t]);

    threadgroup ulong q_sh[48];
    threadgroup float qm_sh[16];
    const uint qp_base = q_t * 48u;
    const uint qm_base = q_t * 16u;
    if (tid < 48u) q_sh[tid] = q_planes[qp_base + tid];
    if (tid < 16u) qm_sh[tid] = q_meta[qm_base + tid];
    """

    if variant == "phasor_tile4":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint K_TILE = 4u;
    threadgroup float2 q_ab_sh[128];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + q_t * 256u);
    for (uint i = tid; i < 128u; i += TG_X) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg_id = threadgroup_position_in_grid.x;
    const uint b0 = tg_id * (TG_X * K_TILE) + tid;
    if (b0 >= out_len) return;

    const ulong pos0 = ulong(pos_offset + b0 * POS_STRIDE);

    float4 car0 = float4(qm_sh[0], qm_sh[4], qm_sh[8], qm_sh[12]);
    float4 car1 = car0;
    float4 car2 = car0;
    float4 car3 = car0;

    for (uint p = 0; p < 32u; ++p) {{
        int ph_i = int((pos0 * ROPE_W_U64[p]) >> 32);
        float c0;
        float s0 = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c0);
        float2 st = ROPE_STEP_CS[p];
        float c1 = metal::fma(c0, st.x, -s0 * st.y);
        float s1 = metal::fma(s0, st.x,  c0 * st.y);
        float c2 = metal::fma(c1, st.x, -s1 * st.y);
        float s2 = metal::fma(s1, st.x,  c1 * st.y);
        float c3 = metal::fma(c2, st.x, -s2 * st.y);
        float s3 = metal::fma(s2, st.x,  c2 * st.y);

        float2 ab0 = q_ab_sh[0u  + p];
        float2 ab1 = q_ab_sh[32u + p];
        float2 ab2 = q_ab_sh[64u + p];
        float2 ab3 = q_ab_sh[96u + p];
        float4 ax = float4(ab0.x, ab1.x, ab2.x, ab3.x);
        float4 ay = float4(ab0.y, ab1.y, ab2.y, ab3.y);

        car0 = metal::fma(ax, c0, metal::fma(ay, s0, car0));
        car1 = metal::fma(ax, c1, metal::fma(ay, s1, car1));
        car2 = metal::fma(ax, c2, metal::fma(ay, s2, car2));
        car3 = metal::fma(ax, c3, metal::fma(ay, s3, car3));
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
        float4 cv4 = (ti == 0u) ? car0 : ((ti == 1u) ? car1 : ((ti == 2u) ? car2 : car3));
        const float cv[4] = {{cv4.x, cv4.y, cv4.z, cv4.w}};

        float blk_acc = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {{
            const uint qb = g * 12u;
            int acc0 = 0;
            int acc1 = 0;
            #pragma unroll
            for (uint bp = 0; bp < 4u; ++bp) {{
                ulong qlo = q_sh[qb + bp];
                ulong qhi = q_sh[qb + 4u + bp];
                ulong qhm = q_sh[qb + 8u + bp];
                int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
                int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
                acc0 += (1 << bp) * (127 - 2 * p0);
                acc1 += (1 << bp) * (112 - 2 * p1);
            }}
            float s_g = cv[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
            {relu_stmt}
        }}
        blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
    }}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "complete_per_t", "slice_cfg"]

    elif variant == "spectral_split":
        body = f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
    threadgroup float4 qa0_sh[P_SPLIT];
    threadgroup float4 qb0_sh[P_SPLIT];
    if (tid < P_SPLIT) {{
        uint p = tid;
        uint b_off = q_t * 256u + p * 2u;
        qa0_sh[p] = float4(q_ab[b_off + 0u], q_ab[b_off + 64u], q_ab[b_off + 128u], q_ab[b_off + 192u]);
        qb0_sh[p] = float4(q_ab[b_off + 1u], q_ab[b_off + 65u], q_ab[b_off + 129u], q_ab[b_off + 193u]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_b = b - lane;

    ulong4 k = ulong4(0ULL);
    const bool valid = (b < out_len);
    const bool in_causal = valid && (b < comp_t);
    if (in_causal) {{
        k = *(const device ulong4*)(keys_u64 + size_t(start_idx + b) * 4u);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_b * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float ang = float(ph_i) * TWO_PI_OVER_2P32;
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(ang, c_base_mine);

    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w_l = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w2_l = -0.5f * w_l * w_l;
    const float w3_l = (-1.0f / 6.0f) * w_l * w_l * w_l;

    float car_arr[4];
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        float2 ab = is_lo ? ((const device float2*)(q_ab + (q_t * 4u + g) * 64u))[lane] : float2(0.0f);
        float t0 = is_lo ? metal::fma(ab.x, c_base_mine,  ab.y * s_base_mine) : 0.0f;
        float t1 = is_lo ? metal::fma(ab.y, c_base_mine, -ab.x * s_base_mine) : 0.0f;
        float c0 = simd_sum(t0);
        float c1 = simd_sum(w_l * t1);
        float c2 = simd_sum(w2_l * t0);
        float c3 = simd_sum(w3_l * t1);
        car_arr[g] = qm_sh[g * 4u + 0u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}

    float4 car0 = float4(car_arr[0], car_arr[1], car_arr[2], car_arr[3]);
    #pragma unroll
    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        car0 = metal::fma(qa0_sh[p], c_p, metal::fma(qb0_sh[p], s_p, car0));
    }}

    if (!valid) return;
    if (!in_causal) {{
        blk_scores[size_t(q_t) * out_len + b] = -INFINITY;
        return;
    }}

    const ulong s1_hi = k.w & MASK48;
    const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
    const float cv[4] = {{car0.x, car0.y, car0.z, car0.w}};

    float blk_acc = 0.0f;
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint bp = 0; bp < 4u; ++bp) {{
            ulong qlo = q_sh[qb + bp];
            ulong qhi = q_sh[qb + 4u + bp];
            ulong qhm = q_sh[qb + 8u + bp];
            int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
            int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
            acc0 += (1 << bp) * (127 - 2 * p0);
            acc1 += (1 << bp) * (112 - 2 * p1);
        }}
        float s_g = cv[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
        {relu_stmt}
    }}
    blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "complete_per_t", "slice_cfg"]

    else:  # positions (arbitrary non-contiguous rolling ring positions!)
        body = f"""
    threadgroup float2 q_ab_sh[128];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + q_t * 256u);
    for (uint i = tid; i < 128u; i += TG_X) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = thread_position_in_grid.x;
    if (b >= out_len) return;
    if (b >= comp_t) {{
        blk_scores[size_t(q_t) * out_len + b] = -INFINITY;
        return;
    }}

    const ulong4 k = *(const device ulong4*)(keys_u64 + size_t(start_idx + b) * 4u);
    const ulong pos_u = ulong(positions[b]);

    float4 car0 = float4(qm_sh[0], qm_sh[4], qm_sh[8], qm_sh[12]);
    for (uint p = 0; p < 32u; ++p) {{
        int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        float2 ab0 = q_ab_sh[0u  + p];
        float2 ab1 = q_ab_sh[32u + p];
        float2 ab2 = q_ab_sh[64u + p];
        float2 ab3 = q_ab_sh[96u + p];
        car0 = metal::fma(float4(ab0.x, ab1.x, ab2.x, ab3.x), c_p,
                          metal::fma(float4(ab0.y, ab1.y, ab2.y, ab3.y), s_p, car0));
    }}

    const ulong s1_hi = k.w & MASK48;
    const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
    const float cv[4] = {{car0.x, car0.y, car0.z, car0.w}};

    float blk_acc = 0.0f;
    #pragma unroll
    for (uint g = 0; g < 4u; ++g) {{
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint bp = 0; bp < 4u; ++bp) {{
            ulong qlo = q_sh[qb + bp];
            ulong qhi = q_sh[qb + 4u + bp];
            ulong qhm = q_sh[qb + 8u + bp];
            int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
            int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
            acc0 += (1 << bp) * (127 - 2 * p0);
            acc1 += (1 << bp) * (112 - 2 * p1);
        }}
        float s_g = cv[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
        {relu_stmt}
    }}
    blk_scores[size_t(q_t) * out_len + b] = blk_acc * INV_SQRT_128;
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "complete_per_t", "slice_cfg", "positions"]

    return mx.fast.metal_kernel(
        name=f"fused_idx_comp_{variant}_tg{tg_x}_s{pos_stride}_{jensen_mode}",
        input_names=in_names,
        output_names=["blk_scores"],
        header=header,
        source=preload + body,
    )


# ===========================================================================
# 2B. TRUE SINGLE-LAUNCH Fused Q-Prep + 4-Head Score + Jensen + ReLU + Sum + Mask!
#     Eliminates the separate q_prep launch (~25 us dispatch overhead on M4 Pro!)
#     by fusing the 32 KB L2-cached 4-head R @ Q prologue into each threadgroup.
# ===========================================================================

@lru_cache(maxsize=16)
def _build_single_launch_indexer_rb2_112_kernel(k_tile: int = 2, jensen_mode: str = "linear"):
    """TRUE single-launch RB2-112 Indexer: Q[T*4, 128] -> blk_scores[1, T, out_len] in ONE launch!"""
    assert k_tile in (1, 2, 4)
    assert jensen_mode in ("linear", "gauss")
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;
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
    const uint tid = thread_position_in_threadgroup.x; // 0..127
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

    // Single pass over r_haar_f16[tid, 0..127] for all 4 query heads simultaneously!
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

    // Reduce all 4 heads into disjoint TG SRAM slots -> ONE single barrier!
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

    // Pack all 4 heads x 4 bit-planes in parallel (tid < 16!)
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

    // Score K_TILE blocks per thread with fused 4-head ReLU + sum + /sqrt(128) + causal mask!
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
            int a0 = 0;
            int a1 = 0;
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
        name=f"single_launch_idx_rb2_112_kt{k_tile}_{jensen_mode}",
        input_names=["Q", "mu", "r_haar_f16", "jensen_scale", "keys_u64", "complete_per_t", "slice_cfg"],
        output_names=["blk_scores"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=16)
def _build_single_launch_indexer_composed_kernel(k_tile: int = 4, pos_stride: int = 4, jensen_mode: str = "linear"):
    """TRUE single-launch Composed Carrier + Defl128 Indexer (phasor_tile4): Q[T*4,128] -> blk_scores[1,T,N] in ONE launch!"""
    assert k_tile in (2, 4)
    assert jensen_mode in ("linear", "gauss")
    header = (
        cu.metal_fp8_lut_header()
        + fcm._metal_rope_const_header(pos_stride=pos_stride, mode="phasor_tile4", phasor_step=128)
        + f"""
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;
constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;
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
    const uint tid = thread_position_in_threadgroup.x; // 0..127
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

    // Compute q_ab[4 x 32] in parallel (tid < 32)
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

    // Single L2-cached pass over r_eff_f16[tid, 0..127] for all 4 query heads simultaneously!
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

    // Reduce all 4 heads into disjoint TG SRAM slots -> ONE single barrier!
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
        for (uint i = 0; i < 64u; ++i) {{
            q_lo |= (ulong((kidx_sh[base + i] >> bp) & 1u) << i);
        }}
        #pragma unroll
        for (uint i = 0; i < 63u; ++i) {{
            q_hi |= (ulong((kidx_sh[base + 64u + i] >> bp) & 1u) << i);
        }}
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
            int a0 = 0;
            int a1 = 0;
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
        name=f"single_launch_idx_comp_kt{k_tile}_s{pos_stride}_{jensen_mode}",
        input_names=["Q", "mu", "e0", "s_head", "r_eff_f16", "c_pre", "jensen_scale", "keys_u64", "complete_per_t", "slice_cfg"],
        output_names=["blk_scores"],
        header=header,
        source=source,
    )


def indexer_rb2_112_single_launch_metal(
    q_t4_128: mx.array,
    mu_1d: mx.array,
    r_haar_f16: mx.array,
    jensen_scale_arr: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    start_idx: int = 0,
    out_len: int | None = None,
    k_tile: int = 2,
    jensen_mode: str = "linear",
) -> mx.array:
    """TRUE single-launch RB2-112 QSA Indexer: Q[T*4, 128] -> blk_scores[1, T, out_len]."""
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = _get_cfg2(start_idx, eff_len)
    kern = _build_single_launch_indexer_rb2_112_kernel(k_tile=k_tile, jensen_mode=jensen_mode)
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = kern(
        inputs=[q_t4_128, mu_1d, r_haar_f16, jensen_scale_arr, keys_u64, complete_per_t, cfg],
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
    jensen_scale_arr: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 4,
    k_tile: int = 4,
    jensen_mode: str = "linear",
) -> mx.array:
    """TRUE single-launch Composed Carrier + Defl128 QSA Indexer: Q[T*4, 128] -> blk_scores[1, T, out_len]."""
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = _get_cfg3(start_idx, pos_offset, eff_len)
    kern = _build_single_launch_indexer_composed_kernel(k_tile=k_tile, pos_stride=pos_stride, jensen_mode=jensen_mode)
    n_tg = max(1, (eff_len + (128 * k_tile) - 1) // (128 * k_tile))
    (scores,) = kern(
        inputs=[q_t4_128, mu_1d, e0_1d, s_head_1, r_eff_f16, c_pre_1d, jensen_scale_arr, keys_u64, complete_per_t, cfg],
        output_shapes=[(1, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, t_len, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


# ===========================================================================
# 3. Zero-CPU-Sync GPU Block Appenders (For Live Decode Tail Block Updates!)
# ===========================================================================

@lru_cache(maxsize=2)
def _build_encode_blocks_rb2_112_kernel():
    """Encode M pooled blocks [M, 128] -> [1, M, 4] uint64 RB2-112 entirely on GPU (zero CPU sync!)."""
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float T_LM = {cu.T_LM:.10f}f;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float LAM1 = {cu.LAM1:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float SQRT_128 = {math.sqrt(128.0):.10f}f;
constant constexpr float INV_SQRT_128 = {INV_SQRT_128:.10f}f;
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x; // 0..127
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
        name="encode_blocks_rb2_112_gpu",
        input_names=["K", "mu", "r_haar_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=2)
def _build_encode_blocks_composed_defl128_kernel(pos_stride: int = 4):
    """Encode M post-RoPE pooled blocks [M, 128] at blk_indices -> [1, M, 4] u64 Composed Defl128 on GPU!"""
    header = (
        cu.metal_fp8_lut_header()
        + fcm._metal_rope_const_header(pos_stride=pos_stride, mode="direct_sfu")
        + f"""
constant constexpr float T_LM = {cu.T_LM:.10f}f;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float LAM1 = {cu.LAM1:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float SQRT_127 = {math.sqrt(127.0):.10f}f;
constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;

static inline uint encode_fp8_e4m3_metal(float xf) {{
    uint neg = (xf < 0.0f) ? 0x80u : 0u;
    float ax = metal::min(metal::abs(xf), 448.0f);
    uint code = 0u;
    if (ax < 0.015625f) {{ // 2^-6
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
    const uint tid = thread_position_in_threadgroup.x; // 0..127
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
        name=f"encode_blocks_comp_defl128_s{pos_stride}_gpu",
        input_names=["K", "blk_indices", "c_pre", "mu", "e0", "s_head", "r_eff_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def encode_blocks_rb2_112_gpu(k_m_128: mx.array, mu_128: mx.array, r_haar_f16: mx.array) -> mx.array:
    m = int(k_m_128.shape[0])
    kern = _build_encode_blocks_rb2_112_kernel()
    (out_u64,) = kern(
        inputs=[k_m_128, mu_128, r_haar_f16],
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
    pos_stride: int = 4,
) -> mx.array:
    m = int(k_m_128.shape[0])
    kern = _build_encode_blocks_composed_defl128_kernel(pos_stride)
    (out_u64,) = kern(
        inputs=[k_m_128, blk_indices_i32, c_pre_128, mu_128, e0_128, s_head_1, r_eff_f16],
        output_shapes=[(1, m, 4)],
        output_dtypes=[mx.uint64],
        grid=(128, m, 1),
        threadgroup=(128, 1, 1),
    )
    return out_u64


# ===========================================================================
# 4. Python Launch Wrappers
# ===========================================================================

_CFG2_CACHE: dict[tuple[int, int], mx.array] = {}
_CFG3_CACHE: dict[tuple[int, int, int], mx.array] = {}
_JENSEN_SCALE_CACHE: dict[float, mx.array] = {}


def get_jensen_scale_mx(val: float) -> mx.array:
    k = round(float(val), 10)
    arr = _JENSEN_SCALE_CACHE.get(k)
    if arr is None:
        arr = mx.array([k], dtype=mx.float32)
        mx.eval(arr)
        _JENSEN_SCALE_CACHE[k] = arr
    return arr


def _get_cfg2(start_idx: int, out_len: int) -> mx.array:
    k = (int(start_idx), int(out_len))
    arr = _CFG2_CACHE.get(k)
    if arr is None:
        arr = mx.array([k[0], k[1]], dtype=mx.int32)
        mx.eval(arr)
        _CFG2_CACHE[k] = arr
    return arr


def _get_cfg3(start_idx: int, pos_offset: int, out_len: int) -> mx.array:
    k = (int(start_idx), int(pos_offset), int(out_len))
    arr = _CFG3_CACHE.get(k)
    if arr is None:
        arr = mx.array([k[0], k[1], k[2]], dtype=mx.int32)
        mx.eval(arr)
        _CFG3_CACHE[k] = arr
    return arr


def score_indexer_rb2_112_fused_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    start_idx: int = 0,
    out_len: int | None = None,
    tg_x: int = 128,
    jensen_mode: str = "linear",
) -> mx.array:
    """Single-launch fused 4-head RB2-112 + Jensen + ReLU + sum/sqrt(128) + causal mask -> [1, T, out_len]."""
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = _get_cfg2(start_idx, eff_len)
    kern = _build_fused_indexer_rb2_112_kernel(tg_x=tg_x, jensen_mode=jensen_mode)
    grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x
    (scores,) = kern(
        inputs=[q_planes, q_meta, keys_u64, complete_per_t, cfg],
        output_shapes=[(1, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, t_len, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


def score_indexer_composed_fused_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    complete_per_t: mx.array,
    *,
    variant: str = "phasor_tile4",
    positions: mx.array | None = None,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 4,
    tg_x: int = 64,
    jensen_mode: str = "linear",
) -> mx.array:
    """Single-launch fused 4-head Composed + Jensen + ReLU + sum/sqrt(128) + causal mask -> [1, T, out_len]."""
    t_len = int(complete_per_t.shape[0])
    eff_len = (int(keys_u64.shape[1]) - start_idx) if out_len is None else int(out_len)
    cfg = _get_cfg3(start_idx, pos_offset, eff_len)

    if positions is not None:
        kern = _build_fused_indexer_composed_kernel("positions", tg_x=128, pos_stride=1, jensen_mode=jensen_mode)
        grid_x = ((eff_len + 127) // 128) * 128
        (scores,) = kern(
            inputs=[q_planes, q_meta, q_ab, keys_u64, complete_per_t, cfg, positions],
            output_shapes=[(1, t_len, eff_len)],
            output_dtypes=[mx.float32],
            grid=(grid_x, t_len, 1),
            threadgroup=(128, 1, 1),
        )
        return scores

    kern = _build_fused_indexer_composed_kernel(variant, tg_x=tg_x, pos_stride=pos_stride, jensen_mode=jensen_mode)
    if variant == "phasor_tile4":
        n_tg = max(1, (eff_len + (tg_x * 4) - 1) // (tg_x * 4))
        grid_x = n_tg * tg_x
    else:
        grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x
    (scores,) = kern(
        inputs=[q_planes, q_meta, q_ab, keys_u64, complete_per_t, cfg],
        output_shapes=[(1, t_len, eff_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, t_len, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


# ===========================================================================
# 5. Parity Suite (<= 2e-5!) + 0.0 Dynamic-State Drift + 16K-128K Paired ABBA
# ===========================================================================

def _ref_rb2_112_indexer_np(
    q_t4_128: np.ndarray,
    keys_u64: np.ndarray,
    mu: np.ndarray,
    r_haar_f16: np.ndarray,
    complete_per_t: np.ndarray,
    beta: float = 0.0,
) -> np.ndarray:
    t_len = q_t4_128.shape[0]
    n_blk = keys_u64.shape[1]
    q_flat = q_t4_128.reshape(t_len * 4, 128).astype(np.float32)
    qp, qm = p2.encode_rb2_112_queries_np(q_flat, r_haar_f16.astype(np.float32), mu[None, :], gqa_ratio=t_len * 4)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    def _pop64(arr_u64: np.ndarray) -> np.ndarray:
        b = arr_u64.view(np.uint8).reshape(*arr_u64.shape, 8)
        return np.sum(pop_lut[b], axis=-1, dtype=np.int32)

    k0, k1, k2, k3 = (keys_u64[0, :, j] for j in range(4))
    s1_hi = k3 & mask48
    w = (k3 >> np.uint64(48)).astype(np.uint16).view(np.float16).astype(np.float32)
    q_norms = np.linalg.norm(q_flat, axis=1).astype(np.float32)
    jc = (beta * C_SIGMA_RB2_112) * q_norms

    out = np.empty((1, t_len, n_blk), dtype=np.float32)
    for ti in range(t_len):
        blk_acc = np.zeros(n_blk, dtype=np.float32)
        for g in range(4):
            qh = ti * 4 + g
            acc0 = np.zeros(n_blk, dtype=np.int32)
            acc1 = np.zeros(n_blk, dtype=np.int32)
            for bp in range(4):
                p0 = _pop64(k0 ^ qp[qh, bp]) + _pop64(k1 ^ qp[qh, 4 + bp])
                p1 = _pop64(k2 ^ qp[qh, bp]) + _pop64(s1_hi ^ qp[qh, 8 + bp])
                wt = 1 << bp
                acc0 += wt * (128 - 2 * p0)
                acc1 += wt * (112 - 2 * p1)
            q_mu, q_sc = qm[qh]
            s_g = q_mu + q_sc * w * (acc0.astype(np.float32) + np.float32(cu.LAM_RATIO) * acc1.astype(np.float32))
            blk_acc += np.maximum(s_g - jc[qh] * w, 0.0)
        res_t = blk_acc * np.float32(INV_SQRT_128)
        res_t[int(complete_per_t[ti]) :] = -np.inf
        out[0, ti] = res_t
    return out


def _ref_composed_indexer_np(
    q_t4_128: np.ndarray,
    pk: dict[str, np.ndarray],
    c_pre: np.ndarray,
    positions: np.ndarray,
    complete_per_t: np.ndarray,
    beta: float = 0.0,
    jensen_mode: str = "linear",
) -> np.ndarray:
    t_len = q_t4_128.shape[0]
    n_blk = pk["keys_u64"].shape[1]
    q_flat = q_t4_128.reshape(t_len * 4, 128).astype(np.float32)
    raw = fcm._compose_ref_d128_np(
        q_flat, pk, c_pre[None, :], positions, gqa_ratio=t_len * 4, exact_f64_trig=True
    )  # (T*4, n_blk)

    k3 = pk["keys_u64"][0, :, 3]
    w = cu.UFP8_E4M4_LUT[(k3 >> np.uint64(56)).astype(np.int32)].astype(np.float32)
    e0 = pk["e0s"][0].astype(np.float32)
    sh = float(pk["s_heads"][0])
    q_dot_e0 = q_flat @ e0
    q_perp = np.sqrt(np.maximum(np.sum(q_flat * q_flat, axis=1) - q_dot_e0 * q_dot_e0, 0.0)).astype(np.float32)
    sig_coeff = (beta * C_SIGMA_DEFL128 * sh) * q_perp  # (T*4,)
    sig = sig_coeff[:, None] * w[None, :]

    if jensen_mode == "linear":
        eff = np.maximum(raw - sig, 0.0)
    else:
        z = np.clip(raw / np.maximum(sig, 1e-6), -12.0, 12.0)
        bias = np.where(sig > 0.0, sig * INV_SQRT_2PI * np.exp(-0.5 * z * z), 0.0)
        eff = np.maximum(np.maximum(raw, 0.0) - bias, 0.0)

    out = np.sum(eff.reshape(t_len, 4, n_blk), axis=1) * np.float32(INV_SQRT_128)
    for ti in range(t_len):
        out[ti, int(complete_per_t[ti]) :] = -np.inf
    return out[None, :, :]


def run_parity_and_benchmarks() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    rng = np.random.default_rng(20261207)

    # CPU setup BEFORE acquiring GPU lock!
    parity_specs = []
    for tag, n_blk, t_len, beta in [
        ("odd_4107_t3_beta0.0", 4107, 3, 0.0),
        ("odd_4107_t3_beta0.4", 4107, 3, 0.4),
        ("large_32768_t1_beta0.4", 32768, 1, 0.4),
    ]:
        k_pre = cu.make_kv_regime_iib_cone(n_blk, 128, 4, seed=400 + n_blk)[0]
        pos = np.arange(n_blk, dtype=np.int32) * 4
        k_post = kvc.apply_partial_rope_np(k_pre, pos.astype(np.float32))
        c_pre = k_pre[:512].mean(axis=0).astype(np.float16).astype(np.float32)
        k_res = kvc.apply_partial_rope_np(k_pre - c_pre[None, :], pos.astype(np.float32))
        pk = h1.encode_defl128_keys_np(k_res[None, :, :], np.random.default_rng(777), prefill_len=512)
        r_haar = cu.sample_haar_orthogonal(128, np.random.default_rng(778))
        rb_u64, rb_mus = p2.encode_rb2_112_fp16_keys_np(k_post[None, :, :], r_haar, prefill_len=512)
        q_raw = rng.standard_normal((t_len, 4, 128)).astype(np.float32)
        if t_len > 1:
            q_raw[-1, -1] = 0.0  # zero-query edge
        comp_t = np.array([max(1, n_blk - (t_len - 1 - ti) * 7) for ti in range(t_len)], dtype=np.int32)

        ref_rb = _ref_rb2_112_indexer_np(q_raw, rb_u64, rb_mus[0], r_haar.astype(np.float16), comp_t, beta=beta)
        ref_cp_lin = _ref_composed_indexer_np(q_raw, pk, c_pre, pos, comp_t, beta=beta, jensen_mode="linear")
        ref_cp_g = _ref_composed_indexer_np(q_raw, pk, c_pre, pos, comp_t, beta=max(beta, 1.0), jensen_mode="gauss")
        parity_specs.append((tag, n_blk, t_len, beta, k_post, pos, c_pre, pk, r_haar, rb_u64, rb_mus[0], q_raw, comp_t, ref_rb, ref_cp_lin, ref_cp_g))

    # Dynamic-state invariance setup (rolling ring eviction + prefix reuse + GPU block appender!)
    cap_ring, n_sinks = 512, 4
    ring_len = cap_ring - n_sinks
    k_pre_r = cu.make_kv_regime_iib_cone(900, 128, 4, seed=909)[0]
    pos_all_r = np.arange(900, dtype=np.int32) * 4
    k_post_r = kvc.apply_partial_rope_np(k_pre_r, pos_all_r.astype(np.float32))
    c_pre_r = k_pre_r[:cap_ring].mean(axis=0).astype(np.float16).astype(np.float32)
    k_res_r = kvc.apply_partial_rope_np(k_pre_r - c_pre_r[None, :], pos_all_r.astype(np.float32))
    pk_r = h1.encode_defl128_keys_np(k_res_r[None, :cap_ring, :], np.random.default_rng(910), prefill_len=cap_ring)
    from exp3_scaling_and_invariance import _encode_defl128_with_frozen_params
    extra_u64 = _encode_defl128_with_frozen_params(
        k_res_r[None, cap_ring:900, :], pk_r["mus"], pk_r["e0s"], pk_r["s_heads"], pk_r["r_effs"]
    )
    ring_u64 = pk_r["keys_u64"].copy()
    ring_pos = np.arange(cap_ring, dtype=np.int32) * 4
    for ie, b_id in enumerate(range(cap_ring, 900)):
        slot = n_sinks + (ie % ring_len)
        ring_u64[:, slot, :] = extra_u64[:, ie, :]
        ring_pos[slot] = b_id * 4
    order_r = np.argsort(ring_pos)
    clean_u64 = ring_u64[:, order_r, :].copy()
    clean_pos = ring_pos[order_r]
    q_r = rng.standard_normal((1, 4, 128)).astype(np.float32)
    comp_r = np.array([cap_ring], dtype=np.int32)

    parity_out: dict[str, Any] = {}
    abba_scaling: list[dict[str, Any]] = []

    with cu.gpu_lock("fused_indexer_parity_and_abba") as lk:
        swap_start = kvc.get_swap_used_mib()

        # 1. Parity Suite (<= 2e-5!)
        for tag, n_blk, t_len, beta, k_post, pos, c_pre, pk, r_haar, rb_u64, rb_mu, q_raw, comp_t, ref_rb, ref_cp_lin, ref_cp_g in parity_specs:
            q_flat_mx = mx.array(q_raw.reshape(t_len * 4, 128), dtype=mx.float32)
            comp_mx = mx.array(comp_t, dtype=mx.int32)

            # RB2-112
            qp_rb, qm_rb = q_rb2_112_prep_metal(
                q_flat_mx, mx.array(rb_mu, dtype=mx.float32), mx.array(r_haar, dtype=mx.float16),
                get_jensen_scale_mx(beta * C_SIGMA_RB2_112),
            )
            got_rb = score_indexer_rb2_112_fused_metal(qp_rb, qm_rb, mx.array(rb_u64, dtype=mx.uint64), comp_mx)
            mx.eval(got_rb)
            got_rb_np = np.array(got_rb)
            fin_rb = np.isfinite(ref_rb)
            assert np.array_equal(fin_rb, np.isfinite(got_rb_np)), f"Mask mismatch RB2 {tag}"
            mad_rb = float(np.max(np.abs(ref_rb[fin_rb] - got_rb_np[fin_rb])))
            assert mad_rb <= 2e-5, f"RB2 parity FAILED {tag}: {mad_rb}"

            # Composed (phasor_tile4 tg64, phasor_tile4 tg128, spectral_split tg128, AND gauss mode!)
            mu_mx = mx.array(pk["mus"][0], dtype=mx.float32)
            e0_mx = mx.array(pk["e0s"][0], dtype=mx.float32)
            sh_mx = mx.array(pk["s_heads"], dtype=mx.float32)
            rf_mx = mx.array(pk["r_effs"][0], dtype=mx.float16)
            cp_mx = mx.array(c_pre, dtype=mx.float32)
            ku_mx = mx.array(pk["keys_u64"], dtype=mx.uint64)

            qp_c, qm_c, qab_c = q_composed_indexer_prep_metal(
                q_flat_mx, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx, get_jensen_scale_mx(beta * C_SIGMA_DEFL128)
            )
            got_pt64 = score_indexer_composed_fused_metal(
                qp_c, qm_c, qab_c, ku_mx, comp_mx, variant="phasor_tile4", tg_x=64, pos_stride=4
            )
            got_pt128 = score_indexer_composed_fused_metal(
                qp_c, qm_c, qab_c, ku_mx, comp_mx, variant="phasor_tile4", tg_x=128, pos_stride=4
            )
            got_ss = score_indexer_composed_fused_metal(
                qp_c, qm_c, qab_c, ku_mx, comp_mx, variant="spectral_split", tg_x=128, pos_stride=4
            )
            qp_cg, qm_cg, qab_cg = q_composed_indexer_prep_metal(
                q_flat_mx, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx, get_jensen_scale_mx(max(beta, 1.0) * C_SIGMA_DEFL128)
            )
            got_gauss = score_indexer_composed_fused_metal(
                qp_cg, qm_cg, qab_cg, ku_mx, comp_mx, variant="phasor_tile4", tg_x=64, pos_stride=4, jensen_mode="gauss"
            )
            got_rb_1l = indexer_rb2_112_single_launch_metal(
                q_flat_mx, mx.array(rb_mu, dtype=mx.float32), mx.array(r_haar, dtype=mx.float16),
                get_jensen_scale_mx(beta * C_SIGMA_RB2_112), mx.array(rb_u64, dtype=mx.uint64), comp_mx, k_tile=2,
            )
            got_cp_1l_kt2 = indexer_composed_single_launch_metal(
                q_flat_mx, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx,
                get_jensen_scale_mx(beta * C_SIGMA_DEFL128), ku_mx, comp_mx, k_tile=2, pos_stride=4,
            )
            got_cp_1l_kt4 = indexer_composed_single_launch_metal(
                q_flat_mx, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx,
                get_jensen_scale_mx(beta * C_SIGMA_DEFL128), ku_mx, comp_mx, k_tile=4, pos_stride=4,
            )
            got_cp_1l_g = indexer_composed_single_launch_metal(
                q_flat_mx, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx,
                get_jensen_scale_mx(max(beta, 1.0) * C_SIGMA_DEFL128), ku_mx, comp_mx, k_tile=4, pos_stride=4, jensen_mode="gauss",
            )
            mx.eval(got_pt64, got_pt128, got_ss, got_gauss, got_rb_1l, got_cp_1l_kt2, got_cp_1l_kt4, got_cp_1l_g)

            def _chk(ref, got, nm):
                g_np = np.array(got)
                fin = np.isfinite(ref)
                assert np.array_equal(fin, np.isfinite(g_np)), f"Mask mismatch {nm} {tag}"
                mad = float(np.max(np.abs(ref[fin] - g_np[fin])))
                assert mad <= 2e-5, f"{nm} parity FAILED {tag}: {mad}"
                return mad

            mad_pt64 = _chk(ref_cp_lin, got_pt64, "composed_phasor_tile4_tg64")
            mad_pt128 = _chk(ref_cp_lin, got_pt128, "composed_phasor_tile4_tg128")
            mad_ss = _chk(ref_cp_lin, got_ss, "composed_spectral_split")
            mad_g = _chk(ref_cp_g, got_gauss, "composed_gauss")
            mad_rb_1l = _chk(ref_rb, got_rb_1l, "rb2_112_single_launch")
            mad_cp_1l_kt2 = _chk(ref_cp_lin, got_cp_1l_kt2, "composed_single_launch_kt2")
            mad_cp_1l_kt4 = _chk(ref_cp_lin, got_cp_1l_kt4, "composed_single_launch_kt4")
            mad_cp_1l_g = _chk(ref_cp_g, got_cp_1l_g, "composed_single_launch_gauss")

            parity_out[tag] = {
                "rb2_112_2launch_max_abs_diff": mad_rb,
                "rb2_112_1launch_max_abs_diff": mad_rb_1l,
                "composed_2launch_pt64_max_abs_diff": mad_pt64,
                "composed_2launch_pt128_max_abs_diff": mad_pt128,
                "composed_2launch_ss_max_abs_diff": mad_ss,
                "composed_2launch_gauss_max_abs_diff": mad_g,
                "composed_1launch_kt2_max_abs_diff": mad_cp_1l_kt2,
                "composed_1launch_kt4_max_abs_diff": mad_cp_1l_kt4,
                "composed_1launch_gauss_max_abs_diff": mad_cp_1l_g,
                "passed_le_2e5": True,
            }
            del q_flat_mx, comp_mx, qp_rb, qm_rb, got_rb, mu_mx, e0_mx, sh_mx, rf_mx, cp_mx, ku_mx
            del qp_c, qm_c, qab_c, got_pt64, got_pt128, got_ss, qp_cg, qm_cg, qab_cg, got_gauss
            del got_rb_1l, got_cp_1l_kt2, got_cp_1l_kt4, got_cp_1l_g
            mx.clear_cache()

        # 2. GPU Block Appender Parity Check (RB2-112 & Composed Defl128 vs NumPy!)
        test_m = 32
        k_t = k_post_r[cap_ring : cap_ring + test_m].astype(np.float32)
        b_idx = np.arange(cap_ring, cap_ring + test_m, dtype=np.int32)
        r_h_t = cu.sample_haar_orthogonal(128, np.random.default_rng(333))
        mu_t = k_post_r[:cap_ring].mean(axis=0).astype(np.float16).astype(np.float32)
        ref_rb_enc = p2.encode_rb2_112_fp16_keys_np(k_post_r[None, : cap_ring + test_m, :], r_h_t.astype(np.float16).astype(np.float32), prefill_len=cap_ring)[0][:, cap_ring:, :]
        got_rb_enc = encode_blocks_rb2_112_gpu(mx.array(k_t, dtype=mx.float32), mx.array(mu_t, dtype=mx.float32), mx.array(r_h_t, dtype=mx.float16))
        got_cp_enc = encode_blocks_composed_defl128_gpu(
            mx.array(k_t, dtype=mx.float32), mx.array(b_idx, dtype=mx.int32),
            mx.array(c_pre_r, dtype=mx.float32), mx.array(pk_r["mus"][0], dtype=mx.float32),
            mx.array(pk_r["e0s"][0], dtype=mx.float32), mx.array(pk_r["s_heads"], dtype=mx.float32),
            mx.array(pk_r["r_effs"][0], dtype=mx.float16), pos_stride=4,
        )
        mx.eval(got_rb_enc, got_cp_enc)
        # Check scoring equivalence of GPU-encoded vs NumPy-encoded blocks!
        ref_cp_enc_f16 = _encode_defl128_with_frozen_params(
            k_res_r[None, cap_ring : cap_ring + test_m, :],
            pk_r["mus"], pk_r["e0s"], pk_r["s_heads"], pk_r["r_effs"].astype(np.float16).astype(np.float32),
        )
        rb_exact_u64_frac = float(np.mean(np.array(got_rb_enc) == ref_rb_enc))
        cp_exact_u64_frac = float(np.mean(np.array(got_cp_enc) == ref_cp_enc_f16))
        parity_out["gpu_block_appender"] = {
            "rb2_112_u64_exact_match_frac": round(rb_exact_u64_frac, 4),
            "composed_u64_exact_match_frac": round(cp_exact_u64_frac, 4),
        }

        # 3. Dynamic-State Invariance (0.0 Drift on Rolling Ring + Prefix Reuse!)
        qp_r, qm_r, qab_r = q_composed_indexer_prep_metal(
            mx.array(q_r.reshape(4, 128), dtype=mx.float32),
            mx.array(pk_r["mus"][0], dtype=mx.float32),
            mx.array(pk_r["e0s"][0], dtype=mx.float32),
            mx.array(pk_r["s_heads"], dtype=mx.float32),
            mx.array(pk_r["r_effs"][0], dtype=mx.float16),
            mx.array(c_pre_r, dtype=mx.float32),
            get_jensen_scale_mx(0.4 * C_SIGMA_DEFL128),
        )
        comp_r_mx = mx.array(comp_r, dtype=mx.int32)
        sc_ring = score_indexer_composed_fused_metal(
            qp_r, qm_r, qab_r, mx.array(ring_u64, dtype=mx.uint64), comp_r_mx, positions=mx.array(ring_pos, dtype=mx.int32)
        )
        sc_clean = score_indexer_composed_fused_metal(
            qp_r, qm_r, qab_r, mx.array(clean_u64, dtype=mx.uint64), comp_r_mx, positions=mx.array(clean_pos, dtype=mx.int32)
        )
        full_900_u64 = np.concatenate([pk_r["keys_u64"], extra_u64], axis=1)
        sc_pref_short = score_indexer_composed_fused_metal(
            qp_r, qm_r, qab_r, mx.array(pk_r["keys_u64"], dtype=mx.uint64), comp_r_mx, variant="phasor_tile4", tg_x=64
        )
        sc_pref_long = score_indexer_composed_fused_metal(
            qp_r, qm_r, qab_r, mx.array(full_900_u64, dtype=mx.uint64), mx.array([900], dtype=mx.int32),
            variant="phasor_tile4", tg_x=64, out_len=cap_ring,
        )
        mx.eval(sc_ring, sc_clean, sc_pref_short, sc_pref_long)
        ring_drift = float(np.max(np.abs(np.array(sc_ring)[0, 0, order_r] - np.array(sc_clean)[0, 0])))
        pref_drift = float(np.max(np.abs(np.array(sc_pref_short) - np.array(sc_pref_long))))
        parity_out["dynamic_state_invariance"] = {
            "rolling_ring_max_abs_diff": ring_drift,
            "prefix_reuse_max_abs_diff": pref_drift,
            "passed_zero_drift": bool(ring_drift == 0.0 and pref_drift == 0.0),
        }
        assert ring_drift == 0.0 and pref_drift == 0.0, f"Dynamic invariance FAILED: {ring_drift}, {pref_drift}"

        # 4. 16K - 128K (4K - 32K blocks) + 10-Layer Cold-DRAM 128K Paired ABBA vs Native BF16 Indexer+ReLU!
        for seq_toks, n_rot in ((16384, 1), (32768, 1), (65536, 1), (131072, 1), (131072, 10)):
            n_blk = seq_toks // 4
            q_bf16 = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
            q_2d = q_bf16[0, :, 0, :]
            pooled_list = [mx.random.normal((1, n_blk, 128)).astype(mx.bfloat16) for _ in range(n_rot)]
            u64_list = [
                mx.random.randint(0, 1 << 30, shape=(1, n_blk, 4), dtype=mx.int32).astype(mx.uint64)
                for _ in range(n_rot)
            ]
            mu_mx = mx.random.normal((128,)).astype(mx.float32)
            e0_mx = mx.random.normal((128,)).astype(mx.float32)
            sh_mx = mx.ones((1,), dtype=mx.float32)
            cp_mx = mx.random.normal((128,)).astype(mx.float32)
            rh_mx = mx.random.normal((128, 128)).astype(mx.float16)
            re_mx = mx.random.normal((127, 128)).astype(mx.float16)
            comp_mx = mx.array([n_blk], dtype=mx.int32)
            steps_mx = mx.arange(n_blk, dtype=mx.int32)
            j0_mx = get_jensen_scale_mx(0.0)
            j4_mx = get_jensen_scale_mx(0.4 * C_SIGMA_DEFL128)
            mx.eval(q_bf16, q_2d, *pooled_list, *u64_list, mu_mx, e0_mx, sh_mx, cp_mx, rh_mx, re_mx, comp_mx, steps_mx)
            c_ops = 10 if n_rot == 10 else 4

            def _native_idx(s: int):
                pb = pooled_list[s % n_rot]
                sc = q_bf16.astype(mx.float32) @ pb.astype(mx.float32).transpose(0, 2, 1)[:, None]
                sc = mx.sum(mx.maximum(sc, 0.0), axis=1) * INV_SQRT_128
                return mx.where(steps_mx < comp_mx[None, :, None], sc, -mx.inf)

            def _fused_rb2_2l(s: int):
                qp, qm = q_rb2_112_prep_metal(q_2d, mu_mx, rh_mx, j0_mx)
                return score_indexer_rb2_112_fused_metal(qp, qm, u64_list[s % n_rot], comp_mx, tg_x=128)

            def _fused_rb2_1l(s: int):
                kt = 2 if n_blk <= 8192 else 4
                return indexer_rb2_112_single_launch_metal(q_2d, mu_mx, rh_mx, j0_mx, u64_list[s % n_rot], comp_mx, k_tile=kt)

            def _fused_comp_2l(s: int):
                qp, qm, qab = q_composed_indexer_prep_metal(q_2d, mu_mx, e0_mx, sh_mx, re_mx, cp_mx, j4_mx)
                return score_indexer_composed_fused_metal(qp, qm, qab, u64_list[s % n_rot], comp_mx, variant="phasor_tile4", tg_x=64, pos_stride=4)

            def _fused_comp_1l(s: int):
                kt = 2 if n_blk <= 8192 else 4
                return indexer_composed_single_launch_metal(
                    q_2d, mu_mx, e0_mx, sh_mx, re_mx, cp_mx, j4_mx, u64_list[s % n_rot], comp_mx, k_tile=kt, pos_stride=4
                )

            ab_rb2 = cu.abba_bench(_native_idx, _fused_rb2_2l, chain_ops=c_ops, warmup=4, iters=12, pairs=3)
            ab_rb1 = cu.abba_bench(_native_idx, _fused_rb2_1l, chain_ops=c_ops, warmup=4, iters=12, pairs=3)
            ab_cp2 = cu.abba_bench(_native_idx, _fused_comp_2l, chain_ops=c_ops, warmup=4, iters=12, pairs=3)
            ab_cp1 = cu.abba_bench(_native_idx, _fused_comp_1l, chain_ops=c_ops, warmup=4, iters=12, pairs=3)

            row = {
                "seq_tokens": seq_toks,
                "n_blocks": n_blk,
                "n_rotating_layers": n_rot,
                "bf16_working_set_mb": round(n_rot * n_blk * 256 / 1e6, 2),
                "native_bf16_indexer_us": round(float(np.median([ab_rb2["a_med_us"], ab_rb1["a_med_us"], ab_cp2["a_med_us"], ab_cp1["a_med_us"]])), 3),
                "rb2_2launch_us": ab_rb2["b_med_us"],
                "rb2_2launch_speedup": ab_rb2["speedup"],
                "rb2_1launch_us": ab_rb1["b_med_us"],
                "rb2_1launch_speedup": ab_rb1["speedup"],
                "comp_2launch_us": ab_cp2["b_med_us"],
                "comp_2launch_speedup": ab_cp2["speedup"],
                "comp_1launch_us": ab_cp1["b_med_us"],
                "comp_1launch_speedup": ab_cp1["speedup"],
            }
            abba_scaling.append(row)
            lbl = f"{seq_toks:6d}t x{n_rot:2d}L ({n_blk:5d}b)"
            print(
                f"  [Indexer ABBA {lbl}] Native={row['native_bf16_indexer_us']:7.2f} us | "
                f"RB2-1L={row['rb2_1launch_us']:6.2f} us ({row['rb2_1launch_speedup']:.2f}x) [2L={row['rb2_2launch_us']:.1f}] | "
                f"Comp-1L={row['comp_1launch_us']:6.2f} us ({row['comp_1launch_speedup']:.2f}x) [2L={row['comp_2launch_us']:.1f}]",
                flush=True,
            )
            del q_bf16, q_2d, pooled_list, u64_list, mu_mx, e0_mx, sh_mx, cp_mx, rh_mx, re_mx, comp_mx, steps_mx
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "parity": parity_out,
        "abba_scaling_16k_128k": abba_scaling,
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(WORK_DIR / "fused_indexer_metal_receipt.json"))
    args = p.parse_args()
    res = run_parity_and_benchmarks()
    cu.save_json(Path(args.out), res)
    print(f"[Saved] {args.out} | peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
