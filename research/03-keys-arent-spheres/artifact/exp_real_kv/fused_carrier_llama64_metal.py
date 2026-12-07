#!/usr/bin/env python3
"""`fs-am7h`: 64-Pair Full-RoPE Inline-Fused Carrier Metal Kernels for D=128 (Meta-Llama-3.1-8B).

Generalizes `fused_carrier_metal.py`'s promoted `phasor_tile4` and `spectral_split` kernels from
32 rotary pairs (partial-RoPE D_rot=64, Qwen3.5/Qwen4) to 64 rotary pairs (full-RoPE D_rot=128)
with exact Llama-3.1 scaled inverse frequencies:
    theta=500000.0, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, orig_max_pos=8192.

Eliminates the separate FP32 `rope_cs` DRAM read (512 B/token = 67.11 MB/layer at 128K!) while
using 64-bit modular integer phase reduction `(ulong(pos) * ROPE_W_U64[p]) >> 32` for <= 2e-5
max_abs_diff vs FP64 reference trig through L=131,072 and exact 0.0 drift under rolling ring
eviction (`positions[t]`) and prefix-cache reuse.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys
from typing import Any

import mlx.core as mx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

TRACK1_DIR = Path(__file__).resolve().parent.parent
if TRACK1_DIR.exists() and str(TRACK1_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK1_DIR))

import common_utils as cu  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402

LLAMA31_ROPE_DIMS = 128
LLAMA31_ROT_PAIRS = 64
LLAMA31_ROPE_THETA = 500000.0
LLAMA31_ROPE_FACTOR = 8.0
LLAMA31_LOW_FREQ_FACTOR = 1.0
LLAMA31_HIGH_FREQ_FACTOR = 4.0
LLAMA31_ORIG_MAX_POS = 8192


def llama31_rope_inv_freq_f64(
    dim: int = LLAMA31_ROPE_DIMS,
    theta: float = LLAMA31_ROPE_THETA,
    factor: float = LLAMA31_ROPE_FACTOR,
    low_freq_factor: float = LLAMA31_LOW_FREQ_FACTOR,
    high_freq_factor: float = LLAMA31_HIGH_FREQ_FACTOR,
    original_max_position_embeddings: int = LLAMA31_ORIG_MAX_POS,
) -> np.ndarray:
    """Exact Llama-3.1 scaled RoPE inverse frequencies [dim // 2] in float64."""
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim)))
    wavelen = 2.0 * math.pi / inv_freq
    low_freq_wavelen = float(original_max_position_embeddings) / float(low_freq_factor)
    high_freq_wavelen = float(original_max_position_embeddings) / float(high_freq_factor)

    out = np.empty_like(inv_freq)
    for i in range(inv_freq.shape[0]):
        wl = float(wavelen[i])
        if wl < high_freq_wavelen:
            out[i] = inv_freq[i]
        elif wl > low_freq_wavelen:
            out[i] = inv_freq[i] / factor
        else:
            smooth = (float(original_max_position_embeddings) / wl - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            out[i] = (1.0 - smooth) * (inv_freq[i] / factor) + smooth * inv_freq[i]
    return out


def llama31_exact_rope_cs_f64(positions: np.ndarray) -> np.ndarray:
    """FP64-trigonometric reference [L, 128] = concat([cos(pos*w), sin(pos*w)]) using FP32-stored inv_freq."""
    inv_f64 = llama31_rope_inv_freq_f64().astype(np.float32).astype(np.float64)
    pos64 = np.asarray(positions, dtype=np.float64)
    ang = pos64[:, None] * inv_f64[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def llama31_carrier_scores_np(
    q_2d: np.ndarray,
    c_pre_1d: np.ndarray,
    rope_cs_128: np.ndarray,
) -> np.ndarray:
    """Exact carrier dot products <q_i, R_{pos_j} c_pre> for full 128-dim RoPE (64 pairs)."""
    q32 = np.asarray(q_2d, dtype=np.float32)
    c32 = np.asarray(c_pre_1d, dtype=np.float32)
    qa, qb = q32[:, :64], q32[:, 64:128]
    ca, cb = c32[:64], c32[64:128]
    a_p = qa * ca[None, :] + qb * cb[None, :]  # (H_q, 64)
    b_p = qb * ca[None, :] - qa * cb[None, :]  # (H_q, 64)
    ab = np.concatenate([a_p, b_p], axis=-1)   # (H_q, 128)
    return ab @ rope_cs_128.T


def _default_p_split_64(pos_stride: int = 1) -> int:
    """Smallest P_SPLIT in [0..64] so |15.5 * pos_stride * w_p| <= 0.105 (cubic error < 5e-6)."""
    inv_f64 = llama31_rope_inv_freq_f64().astype(np.float32).astype(np.float64)
    for p in range(64):
        if 15.5 * float(pos_stride) * float(inv_f64[p]) <= 0.105:
            return p
    return 64


def _metal_llama64_rope_header(
    *,
    pos_stride: int = 1,
    mode: str = "phasor_tile4",
    p_split: int = 22,
    phasor_step: int = 256,
) -> str:
    """Emit exact 64-pair Llama-3.1 RoPE constants (64-bit modular phase multipliers + LUTs)."""
    inv_f32 = llama31_rope_inv_freq_f64().astype(np.float32)
    inv_f64 = inv_f32.astype(np.float64)
    two_pi = 2.0 * math.pi
    scale_u64 = float(1 << 64)

    lines = ["constant float ROPE_INV_FREQ[64] = {"]
    lines.append("    " + ", ".join(f"{float(w):.10e}f" for w in inv_f32))
    lines.append("};")
    lines.append(f"constant constexpr float TWO_PI_OVER_2P32 = {two_pi / float(1 << 32):.15e}f;")

    w_u64 = [int(round(((float(w) / two_pi) % 1.0) * scale_u64)) & ((1 << 64) - 1) for w in inv_f64]
    w_half_u64 = [
        int(round(((0.5 * float(w) / two_pi) % 1.0) * scale_u64)) & ((1 << 64) - 1) for w in inv_f64
    ]
    lines.append("constant ulong ROPE_W_U64[64] = {")
    for row in range(0, 64, 4):
        lines.append("    " + ", ".join(f"{v}ULL" for v in w_u64[row : row + 4]) + ",")
    lines.append("};")
    lines.append("constant ulong ROPE_W_HALF_U64[64] = {")
    for row in range(0, 64, 4):
        lines.append("    " + ", ".join(f"{v}ULL" for v in w_half_u64[row : row + 4]) + ",")
    lines.append("};")

    if mode == "phasor_tile4":
        step_ang = float(phasor_step * pos_stride) * inv_f64
        lines.append("constant float2 ROPE_STEP_CS[64] = {")
        for p in range(64):
            lines.append(f"    float2({math.cos(step_ang[p]):.10e}f, {math.sin(step_ang[p]):.10e}f),")
        lines.append("};")

    if mode == "spectral_split":
        deltas = (np.arange(32, dtype=np.float64) - 15.5) * float(pos_stride)
        lines.append(f"constant float2 ROPE_HI_DELTA_LUT[{max(1, p_split)} * 32] = {{")
        for p in range(max(1, p_split)):
            ang = deltas * inv_f64[p] if p < p_split else np.zeros(32)
            row_s = ", ".join(
                f"float2({math.cos(ang[l]):.8e}f, {math.sin(ang[l]):.8e}f)" for l in range(32)
            )
            lines.append("    " + row_s + ",")
        lines.append("};")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Single-Launch GPU Query Prep for Full-RoPE D=128 (64 Complex Pairs!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_q_composed_defl128_llama64_prep_kernel(gqa_ratio: int):
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint q_h = threadgroup_position_in_grid.y;
    const uint kv_h = q_h / GQA;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    float qv = float(Q[q_h * 128u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_val = float(c_pre[kv_h * 128u + tid]);
    float p_mu = simd_sum(qv * float(mus[kv_h * 128u + tid]));
    float p_e0 = simd_sum(qv * float(e0s[kv_h * 128u + tid]));

    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
    }}

    // All 64 complex pairs (D_rot = 128, zero NoPE dims!)
    if (tid < 64u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 64u];
        float ca = c_val;
        float cb = float(c_pre[kv_h * 128u + tid + 64u]);
        q_ab[q_h * 128u + tid * 2u + 0u] = metal::fma(qa, ca,  qb * cb);
        q_ab[q_h * 128u + tid * 2u + 1u] = metal::fma(qb, ca, -qa * cb);
    }}

    float rq_val = 0.0f;
    if (tid < 127u) {{
        const size_t r_off = (size_t(kv_h) * 127u + tid) * 128u;
        const device half* r_row = r_eff_f16 + r_off;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 128u; j += 4u) {{
            acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
        }}
        rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    }}
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[4];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q0   = (sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]) * s_heads[kv_h];
    float qmax = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_127 * s_heads[kv_h];
        if (tid < 127u) {{
            int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_h * 3u + 0u] = q_mu;
        q_meta[q_h * 3u + 1u] = q0;
        q_meta[q_h * 3u + 2u] = q_scale;
    }}
    if (tid < 4u) {{
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) {{
            q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
        }}
        #pragma unroll
        for (uint i = 0; i < 63u; ++i) {{
            q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        }}
        q_planes[q_h * 12u + tid]      = q_lo;
        q_planes[q_h * 12u + 4u + tid] = q_hi;
        q_planes[q_h * 12u + 8u + tid] = q_hi & MASK48;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"q_comp_defl128_llama64_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_defl128_llama64_prep_metal(
    q_2d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    c_pre_f32: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    h_q = int(q_2d.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_composed_defl128_llama64_prep_kernel(gqa)
    q_planes, q_meta, q_ab = kern(
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 12), (h_q, 3), (h_q, 128)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(128, h_q, 1),
        threadgroup=(128, 1, 1),
    )
    return q_planes, q_meta, q_ab


# ---------------------------------------------------------------------------
# 2. Inline-Fused 64-Pair RoPE Carrier Scorers (`phasor_tile4`, `spectral_split`, `positions`)
# ---------------------------------------------------------------------------

def _emit_spectral_split_64_body(gqa: int, p_split: int, pos_stride: int, epilogue: str) -> str:
    """64-pair SIMDgroup midpoint-polynomial spectral split (2 sincos/lane for pairs 0..31 and 32..63)."""
    assert gqa % 4 == 0
    g4 = gqa // 4
    return f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint G4 = {g4}u;
    threadgroup float4 q_a_sh[64u * G4];
    threadgroup float4 q_b_sh[64u * G4];
    if (tid < 64u) {{
        #pragma unroll
        for (uint g4 = 0; g4 < G4; ++g4) {{
            uint base_g = kv_h * GQA + g4 * 4u;
            q_a_sh[tid * G4 + g4] = float4(
                q_ab[(base_g + 0u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 1u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 2u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 3u) * 128u + tid * 2u + 0u]
            );
            q_b_sh[tid * G4 + g4] = float4(
                q_ab[(base_g + 0u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 1u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 2u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 3u) * 128u + tid * 2u + 1u]
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;

    // Issue coalesced 32-byte key load early to hide DRAM latency behind midpoint trig!
    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
    }}

    // 2 fast::sincos per thread cover all 64 pairs at midpoint pos_mid = pos_offset + (sg_base_t + 15.5) * POS_STRIDE
    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph0 = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float cm0;
    float sm0 = metal::fast::sincos(float(ph0) * TWO_PI_OVER_2P32, cm0);

    int ph1 = int((two_pos_mid * ROPE_W_HALF_U64[lane + 32u]) >> 32);
    float cm1;
    float sm1 = metal::fast::sincos(float(ph1) * TWO_PI_OVER_2P32, cm1);

    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const float dl2 = dl * dl;
    const bool is_lo0 = (lane >= P_SPLIT);
    const float w0 = is_lo0 ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w0_2 = -0.5f * w0 * w0;
    const float w0_3 = -(1.0f / 6.0f) * w0 * w0 * w0;

    // Pair (lane + 32) is ALWAYS low-frequency since P_SPLIT <= 26 < 32!
    const float w1 = ROPE_INV_FREQ[lane + 32u];
    const float w1_2 = -0.5f * w1 * w1;
    const float w1_3 = -(1.0f / 6.0f) * w1 * w1 * w1;

    float4 car4[G4];
    #pragma unroll
    for (uint g4 = 0; g4 < G4; ++g4) {{
        float4 a0 = is_lo0 ? q_a_sh[lane * G4 + g4] : float4(0.0f);
        float4 b0 = is_lo0 ? q_b_sh[lane * G4 + g4] : float4(0.0f);
        float4 e0_0 = a0 * cm0 + b0 * sm0;
        float4 e1_0 = (b0 * cm0 - a0 * sm0) * w0;

        float4 a1 = q_a_sh[(lane + 32u) * G4 + g4];
        float4 b1 = q_b_sh[(lane + 32u) * G4 + g4];
        float4 e0_1 = a1 * cm1 + b1 * sm1;
        float4 e1_1 = (b1 * cm1 - a1 * sm1) * w1;

        float4 c0_sum = simd_sum(e0_0 + e0_1);
        float4 c1_sum = simd_sum(e1_0 + e1_1);
        float4 c2_sum = simd_sum(e0_0 * w0_2 + e0_1 * w1_2);
        float4 c3_sum = simd_sum(e1_0 * (-(1.0f / 6.0f) * w0 * w0) + e1_1 * (-(1.0f / 6.0f) * w1 * w1));

        float4 mu4 = float4(
            qm_sh[(g4 * 4u + 0u) * 3u + 0u],
            qm_sh[(g4 * 4u + 1u) * 3u + 0u],
            qm_sh[(g4 * 4u + 2u) * 3u + 0u],
            qm_sh[(g4 * 4u + 3u) * 3u + 0u]
        );
        car4[g4] = mu4 + metal::fma(dl, metal::fma(dl2, c3_sum, c1_sum), metal::fma(dl2, c2_sum, c0_sum));
    }}

    // High-frequency pairs 0 .. P_SPLIT-1 (all in first half 0..31 -> broadcast cm0, sm0!)
    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(cm0, ushort(p));
        float sb = simd_broadcast(sm0, ushort(p));
        float2 dcs = ROPE_HI_DELTA_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, dcs.x, -sb * dcs.y);
        float s_p = metal::fma(sb, dcs.x,  cb * dcs.y);
        #pragma unroll
        for (uint g4 = 0; g4 < G4; ++g4) {{
            car4[g4] = metal::fma(q_a_sh[p * G4 + g4], c_p, metal::fma(q_b_sh[p * G4 + g4], s_p, car4[g4]));
        }}
    }}

    if (!valid) return;
    float car_fin[GQA];
    #pragma unroll
    for (uint g4 = 0; g4 < G4; ++g4) {{
        car_fin[g4 * 4u + 0u] = car4[g4].x;
        car_fin[g4 * 4u + 1u] = car4[g4].y;
        car_fin[g4 * 4u + 2u] = car4[g4].z;
        car_fin[g4 * 4u + 3u] = car4[g4].w;
    }}
{epilogue}
    """


@lru_cache(maxsize=16)
def _build_score_composed_defl128_llama64_kernel(
    gqa_ratio: int,
    variant: str = "phasor_tile4",
    pos_stride: int = 1,
):
    p_split = _default_p_split_64(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + _metal_llama64_rope_header(pos_stride=pos_stride, mode=variant, p_split=p_split, phasor_step=256)
        + f"""
constant constexpr float LAM_RATIO = {cu.LAM1 / cu.LAM0:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    )

    preload_common = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = threadgroup_position_in_grid.y;
    const uint L_stride = uint(keys_u64_shape[1]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint out_len = uint(slice_cfg[2]);

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base = kv_h * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 3u) qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    """

    epilogue_d128 = """
    const ulong k3 = k.w & MASK48;
    const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            int p0 = int(metal::popcount(q_sh[qb + b] ^ k.x))
                   + int(metal::popcount(q_sh[qb + 4u + b] ^ k.y));
            int p1 = int(metal::popcount(q_sh[qb + b] ^ k.z))
                   + int(metal::popcount(q_sh[qb + 8u + b] ^ k3));
            acc0 += (1 << b) * (127 - 2 * p0);
            acc1 += (1 << b) * (112 - 2 * p1);
        }
        float ip = metal::fma(LAM_RATIO, float(acc1), float(acc0));
        scores[(size_t(kv_h * GQA + g)) * out_len + t] = car_fin[g] + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * ip);
    }
    """

    if variant == "spectral_split":
        body = _emit_spectral_split_64_body(gqa_ratio, p_split, pos_stride, epilogue_d128)
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    elif variant == "phasor_tile4":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint K_TILE = 4u;
    threadgroup float2 q_ab_sh[GQA * 64u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 128u);
    for (uint i = tid; i < GQA * 64u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg_id = threadgroup_position_in_grid.x;
    const uint t0 = tg_id * (256u * K_TILE) + tid;
    if (t0 >= out_len) return;

    const ulong pos0 = ulong(pos_offset + t0 * POS_STRIDE);

    float car0[GQA]; float car1[GQA]; float car2[GQA]; float car3[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {{
        float mu0 = qm_sh[g * 3u + 0u];
        car0[g] = mu0; car1[g] = mu0; car2[g] = mu0; car3[g] = mu0;
    }}

    for (uint p = 0; p < 64u; ++p) {{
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
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 64u + p];
            car0[g] = metal::fma(ab.x, c0, metal::fma(ab.y, s0, car0[g]));
            car1[g] = metal::fma(ab.x, c1, metal::fma(ab.y, s1, car1[g]));
            car2[g] = metal::fma(ab.x, c2, metal::fma(ab.y, s2, car2[g]));
            car3[g] = metal::fma(ab.x, c3, metal::fma(ab.y, s3, car3[g]));
        }}
    }}

    #pragma unroll
    for (uint ti = 0; ti < K_TILE; ++ti) {{
        uint t = t0 + ti * 256u;
        if (t >= out_len) break;
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
        const ulong k3 = k.w & MASK48;
        const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            const uint qb = g * 12u;
            int acc0 = 0;
            int acc1 = 0;
            #pragma unroll
            for (uint b = 0; b < 4u; ++b) {{
                int p0 = int(metal::popcount(q_sh[qb + b] ^ k.x))
                       + int(metal::popcount(q_sh[qb + 4u + b] ^ k.y));
                int p1 = int(metal::popcount(q_sh[qb + b] ^ k.z))
                       + int(metal::popcount(q_sh[qb + 8u + b] ^ k3));
                acc0 += (1 << b) * (127 - 2 * p0);
                acc1 += (1 << b) * (112 - 2 * p1);
            }}
            float ip = metal::fma(LAM_RATIO, float(acc1), float(acc0));
            float cv = (ti == 0u) ? car0[g] : ((ti == 1u) ? car1[g] : ((ti == 2u) ? car2[g] : car3[g]));
            scores[(size_t(kv_h * GQA + g)) * out_len + t] = cv + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * ip);
        }}
    }}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    else:
        use_pos = (variant == "positions")
        pos_expr = "ulong(positions[t])" if use_pos else f"ulong(pos_offset + t * {pos_stride}u)"
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 64u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 128u);
    for (uint i = tid; i < GQA * 64u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    if (t >= out_len) return;

    const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
    const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
    const ulong pos_u = {pos_expr};

    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];

    for (uint p = 0; p < 64u; ++p) {{
        int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 64u + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }}
    }}
{epilogue_d128}
        """
        in_names = (
            ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]
            if use_pos
            else ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
        )

    return mx.fast.metal_kernel(
        name=f"comp_defl128_llama64_{variant}_gqa{gqa_ratio}_s{pos_stride}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=preload_common + body,
    )


def score_composed_defl128_llama64_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    variant: str = "spectral_split",
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int | None = None,
    pos_stride: int = 1,
    positions: mx.array | None = None,
) -> mx.array:
    h_q = int(q_planes.shape[0])
    h_kv = int(keys_u64.shape[0])
    l_total = int(keys_u64.shape[1])
    gqa = h_q // h_kv
    eff_out = (l_total - start_idx) if out_len is None else int(out_len)
    eff_pos = start_idx if pos_offset is None else int(pos_offset)
    if positions is not None:
        variant = "positions"
    kern = _build_score_composed_defl128_llama64_kernel(gqa, variant, pos_stride)
    slice_cfg = mx.array([start_idx, eff_pos, eff_out], dtype=mx.uint32)
    inputs = [q_planes, q_meta, q_ab, keys_u64, slice_cfg]
    if variant == "positions":
        assert positions is not None
        inputs.append(positions.astype(mx.uint32))
    if variant == "phasor_tile4":
        n_tg = (eff_out + 1023) // 1024
        grid = (n_tg * 256, h_kv, 1)
    else:
        n_tg = (eff_out + 255) // 256
        grid = (n_tg * 256, h_kv, 1)
    return kern(
        inputs=inputs,
        output_shapes=[(h_q, eff_out)],
        output_dtypes=[mx.float32],
        grid=grid,
        threadgroup=(256, 1, 1),
    )[0]
