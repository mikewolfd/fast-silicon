#!/usr/bin/env python3
"""Inline-Fused 32-Pair RoPE Carrier Metal Kernels for Paper #3 (D=256 & D=128).

Eliminates the `rope_cs` DRAM read (`256 B/token`, `33.55 MB` at 128K!) and intermediate
`(H_q, L)` score buffer add of unfused Composed CarrierKV + Cone-Deflated KeySketch.

Math (Qwen3.5 / Qwen4 partial RoPE: rot_dims=64, 32 complex pairs, half-split layout):
    <q, R(pos) c_pre> = <q_nope, c_pre_nope>
                        + sum_{p=0}^{31} [ A_p * cos(pos * w_p) + B_p * sin(pos * w_p) ]
where:
    A_p = q[p]*c[p] + q[p+32]*c[p+32]
    B_p = q[p+32]*c[p] - q[p]*c[p+32]

Promoted Architecture (`spectral_split` — default):
  1. Single-launch fused query prep (`q_composed_defl256_prep_metal`,
     `q_composed_defl128_prep_metal`): computes `(A_p, B_p)` [H_q, 64] and folds
     `<q_nope, c_pre_nope>` straight into `q_meta[:, 0]` (`q_mu`) at zero extra launches.
  2. SIMDgroup Midpoint-Polynomial Spectral Split (`spectral_split`):
     - Each SIMDgroup of 32 consecutive tokens (`lane = 0..31`) evaluates 1 single
       `metal::fast::sincos` per thread at exact midpoint `pos_mid = pos_sg + 15.5 * S`
       using 64-bit modular phase reduction `(2*pos_mid * W_HALF_U64[lane]) >> 32`
       (32x fewer SFU trig calls AND zero FP32 range-reduction drift even at L=131,072!).
     - The 22 low-frequency RoPE pairs (`p = P_SPLIT..31`, where `|dl * w_p| <= 0.10`,
       `P_SPLIT = 10` for stride=1, `13` for stride=4) are collapsed cooperatively across
       lanes via `simd_sum` into a 4-term midpoint cubic Taylor polynomial (Horner 3 FMAs,
       worst-case truncation error `< 5e-6`!).
     - Only the `P_SPLIT` high frequencies (`p = 0..P_SPLIT-1`) execute the `simd_broadcast`
       + compact `2.5 KB` `ROPE_HI_PHASE_LUT` SoA `float4` FMA loop, overlapped with the
       early-issued coalesced 32-byte `ulong4` key load.
  3. Also provides `simd_broadcast` (all-32 exact phasor), `phasor_tile4` (K_TILE=4
     coalesced stride-256 phasor recurrence), `direct_sfu` (per-token `precise::sincos`),
     and `positions` (arbitrary non-contiguous `int32` positions at `4 B/token`, guaranteeing
     exact `0.0` dynamic-state invariance under rolling ring eviction).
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

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402

ROPE_DIMS = kvc.ROPE_DIMS  # 64
ROPE_HALF = ROPE_DIMS // 2  # 32
ROPE_THETA = kvc.ROPE_THETA  # 10_000_000.0


def _default_p_split(pos_stride: int) -> int:
    """Choose smallest P_SPLIT so max |15.5 * pos_stride * w_p| <= 0.105 (cubic error < 5e-6)."""
    inv_f64 = kvc.rope_inv_freq_np(ROPE_DIMS, ROPE_THETA).astype(np.float64)
    for p in range(32):
        if 15.5 * float(pos_stride) * float(inv_f64[p]) <= 0.105:
            return p
    return 32


def _metal_rope_const_header(
    pos_stride: int = 1,
    *,
    mode: str = "spectral_split",
    p_split: int = 10,
    phasor_step: int = 256,
) -> str:
    """Emit exact RoPE constants (FP32 inv_freq, 64-bit modular phase multipliers, phase LUTs)."""
    inv_f32 = kvc.rope_inv_freq_np(ROPE_DIMS, ROPE_THETA)
    inv_f64 = inv_f32.astype(np.float64)

    lines = ["constant float ROPE_INV_FREQ[32] = {"]
    for i in range(0, 32, 4):
        vals = ", ".join(f"{float(v):.10e}f" for v in inv_f32[i : i + 4])
        lines.append(f"    {vals},")
    lines.append("};")

    # 64-bit fixed-point modular phase multipliers: round((w / (2*pi)) * 2^64) and half-step round((w / (4*pi)) * 2^64)
    mask64 = (1 << 64) - 1
    w_u64 = [int(round((float(w) / (2.0 * math.pi)) * (1 << 64))) & mask64 for w in inv_f64]
    w_half_u64 = [int(round((float(w) / (4.0 * math.pi)) * (1 << 64))) & mask64 for w in inv_f64]

    lines.append("constant ulong ROPE_W_U64[32] = {")
    for i in range(0, 32, 4):
        lines.append("    " + ", ".join(f"{w_u64[j]}ULL" for j in range(i, i + 4)) + ",")
    lines.append("};")

    lines.append("constant ulong ROPE_W_HALF_U64[32] = {")
    for i in range(0, 32, 4):
        lines.append("    " + ", ".join(f"{w_half_u64[j]}ULL" for j in range(i, i + 4)) + ",")
    lines.append("};")
    lines.append(f"constant constexpr float TWO_PI_OVER_2P32 = {2.0 * math.pi / 4294967296.0:.12e}f;")

    if mode == "phasor_tile4":
        step_ang = float(phasor_step * pos_stride) * inv_f64
        dc = np.cos(step_ang).astype(np.float32)
        ds = np.sin(step_ang).astype(np.float32)
        lines.append("constant float2 ROPE_STEP_CS[32] = {")
        for i in range(0, 32, 4):
            vals = ", ".join(f"float2({float(dc[j]):.10e}f, {float(ds[j]):.10e}f)" for j in range(i, i + 4))
            lines.append(f"    {vals},")
        lines.append("};")

    elif mode == "simd_broadcast":
        lanes = np.arange(32, dtype=np.float64) * float(pos_stride)
        ang = inv_f64[:, None] * lanes[None, :]
        c_lut = np.cos(ang).astype(np.float32)
        s_lut = np.sin(ang).astype(np.float32)
        lines.append("constant float2 ROPE_PHASE_LUT[1024] = {")
        for p in range(32):
            for l0 in range(0, 32, 4):
                vals = ", ".join(
                    f"float2({float(c_lut[p, l]):.10e}f, {float(s_lut[p, l]):.10e}f)"
                    for l in range(l0, l0 + 4)
                )
                lines.append(f"    {vals},")
        lines.append("};")

    elif mode == "spectral_split":
        deltas = (np.arange(32, dtype=np.float64) - 15.5) * float(pos_stride)
        ang = inv_f64[:p_split, None] * deltas[None, :]
        c_lut = np.cos(ang).astype(np.float32)
        s_lut = np.sin(ang).astype(np.float32)
        lines.append(f"constant float2 ROPE_HI_PHASE_LUT[{p_split * 32}] = {{")
        for p in range(p_split):
            for l0 in range(0, 32, 4):
                vals = ", ".join(
                    f"float2({float(c_lut[p, l]):.10e}f, {float(s_lut[p, l]):.10e}f)"
                    for l in range(l0, l0 + 4)
                )
                lines.append(f"    {vals},")
        lines.append("};")

    return "\n".join(lines) + "\n"


# ===========================================================================
# 1. Single-Launch Fused Query Prep Kernels (D=256 & D=128)
# ===========================================================================

@lru_cache(maxsize=8)
def _build_q_composed_defl256_prep_kernel(gqa_ratio: int, n_sign_bits: int = 240):
    """Single-launch GPU query prep for Composed Carrier + Defl240/255 (D=256).

    Computes:
      - q_planes [H_q, 16] uint64 (4-bit Q4 bit-planes of R_eff @ q)
      - q_meta   [H_q, 3]  float32: [q_mu + <q_nope, c_pre_nope>, q0, q_scale]
      - q_ab     [H_q, 64] float32: interleaved [A_0, B_0, ..., A_31, B_31]
    """
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(float(n_sign_bits)):.10f}f;
"""
    tail_bits = n_sign_bits - 192
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint M_BITS = {n_sign_bits}u;
    constexpr uint TAIL_BITS = {tail_bits}u;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint q_h = threadgroup_position_in_grid.y;
    const uint kv_h = q_h / GQA;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[256];
    threadgroup float rq_sh[256];
    threadgroup uint kidx_sh[256];

    float qv = float(Q[q_h * 256u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_val = float(c_pre[kv_h * 256u + tid]);
    float p_mu   = simd_sum(qv * float(mus[kv_h * 256u + tid]));
    float p_e0   = simd_sum(qv * float(e0s[kv_h * 256u + tid]));
    float p_nope = simd_sum((tid >= 64u) ? (qv * c_val) : 0.0f);

    threadgroup float sg_mu[8];
    threadgroup float sg_e0[8];
    threadgroup float sg_nope[8];
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
    }}

    if (tid < 32u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 32u];
        float ca = c_val;
        float cb = float(c_pre[kv_h * 256u + tid + 32u]);
        q_ab[q_h * 64u + tid * 2u + 0u] = metal::fma(qa, ca,  qb * cb);
        q_ab[q_h * 64u + tid * 2u + 1u] = metal::fma(qb, ca, -qa * cb);
    }}

    float rq_val = 0.0f;
    if (tid < M_BITS) {{
        const size_t r_off = (size_t(kv_h) * M_BITS + tid) * 256u;
        const device half* r_row = r_eff_f16 + r_off;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 256u; j += 4u) {{
            acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
        }}
        rq_val = acc;
    }}
    rq_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[8];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = 0.0f;
    float q_nope = 0.0f;
    float q0 = 0.0f;
    float qmax = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        q_mu   += sg_mu[s];
        q_nope += sg_nope[s];
        q0     += sg_e0[s];
        qmax    = metal::max(qmax, sg_mx[s]);
    }}
    q0 *= s_heads[kv_h];

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_M * s_heads[kv_h];
        if (tid < M_BITS) {{
            int ki = int(metal::floor((rq_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_h * 3u + 0u] = q_mu + q_nope;
        q_meta[q_h * 3u + 1u] = q0;
        q_meta[q_h * 3u + 2u] = q_scale;
    }}
    if (tid < 16u) {{
        uint b = tid >> 2;
        uint w = tid & 3u;
        uint base = w * 64u;
        uint lim = (w == 3u) ? TAIL_BITS : 64u;
        ulong word = 0ULL;
        for (uint i = 0; i < lim; ++i) {{
            word |= (ulong((kidx_sh[base + i] >> b) & 1u) << i);
        }}
        q_planes[q_h * 16u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"q_comp_defl256_m{n_sign_bits}_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_defl256_prep_metal(
    q_2d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    c_pre_f32: mx.array,
    n_sign_bits: int = 240,
) -> tuple[mx.array, mx.array, mx.array]:
    h_q = int(q_2d.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_composed_defl256_prep_kernel(gqa, n_sign_bits)
    q_planes, q_meta, q_ab = kern(
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 16), (h_q, 3), (h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )
    return q_planes, q_meta, q_ab


@lru_cache(maxsize=8)
def _build_q_composed_defl128_prep_kernel(gqa_ratio: int):
    """Single-launch GPU query prep for Composed Carrier + KeySketchDeflated32B (D=128)."""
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
    float p_mu   = simd_sum(qv * float(mus[kv_h * 128u + tid]));
    float p_e0   = simd_sum(qv * float(e0s[kv_h * 128u + tid]));
    float p_nope = simd_sum((tid >= 64u) ? (qv * c_val) : 0.0f);

    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    threadgroup float sg_nope[4];
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
    }}

    if (tid < 32u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 32u];
        float ca = c_val;
        float cb = float(c_pre[kv_h * 128u + tid + 32u]);
        q_ab[q_h * 64u + tid * 2u + 0u] = metal::fma(qa, ca,  qb * cb);
        q_ab[q_h * 64u + tid * 2u + 1u] = metal::fma(qb, ca, -qa * cb);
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

    float q_mu   = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q_nope = sg_nope[0] + sg_nope[1] + sg_nope[2] + sg_nope[3];
    float q0     = (sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]) * s_heads[kv_h];
    float qmax   = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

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
        q_meta[q_h * 3u + 0u] = q_mu + q_nope;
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
        name=f"q_comp_defl128_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_defl128_prep_metal(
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
    kern = _build_q_composed_defl128_prep_kernel(gqa)
    q_planes, q_meta, q_ab = kern(
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 12), (h_q, 3), (h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(128, h_q, 1),
        threadgroup=(128, 1, 1),
    )
    return q_planes, q_meta, q_ab


# ===========================================================================
# 2. Inline-Fused RoPE Carrier Scorer Builder (Shared for D=256 & D=128!)
# ===========================================================================

def _emit_spectral_split_body(gqa: int, p_split: int, pos_stride: int, score_epilogue: str) -> str:
    """Emit promoted SIMDgroup Midpoint-Polynomial Spectral Split body for arbitrary GQA."""
    if gqa % 4 == 0:
        n_v4 = gqa // 4
        sram_decl = "\n".join(
            f"    threadgroup float4 qa{v}_sh[P_SPLIT]; threadgroup float4 qb{v}_sh[P_SPLIT];"
            for v in range(n_v4)
        )
        sram_fill = "\n".join(
            f"        qa{v}_sh[p] = float4(q_ab[b + {4*v+0}*64u], q_ab[b + {4*v+1}*64u], q_ab[b + {4*v+2}*64u], q_ab[b + {4*v+3}*64u]);\n"
            f"        qb{v}_sh[p] = float4(q_ab[b + {4*v+0}*64u + 1u], q_ab[b + {4*v+1}*64u + 1u], q_ab[b + {4*v+2}*64u + 1u], q_ab[b + {4*v+3}*64u + 1u]);"
            for v in range(n_v4)
        )
        car_init = "\n".join(
            f"    float4 car{v} = float4(car_arr[{4*v+0}], car_arr[{4*v+1}], car_arr[{4*v+2}], car_arr[{4*v+3}]);"
            for v in range(n_v4)
        )
        car_fma = "\n".join(
            f"        car{v} = metal::fma(qa{v}_sh[p], c_p, metal::fma(qb{v}_sh[p], s_p, car{v}));"
            for v in range(n_v4)
        )
        car_unpack_elems = ", ".join(
            f"car{v}.{comp}" for v in range(n_v4) for comp in ("x", "y", "z", "w")
        )
        car_unpack = f"    const float car_fin[{gqa}] = {{{car_unpack_elems}}};"
    else:
        sram_decl = f"    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];"
        sram_fill = (
            "        for (uint g = 0; g < GQA; ++g) {\n"
            "            uint b = (kv_h * GQA + g) * 64u + p * 2u;\n"
            "            q_ab_hi_sh[g * P_SPLIT + p] = float2(q_ab[b], q_ab[b + 1u]);\n"
            "        }"
        )
        car_init = ""
        car_fma = (
            "        #pragma unroll\n"
            "        for (uint g = 0; g < GQA; ++g) {\n"
            "            float2 ab = q_ab_hi_sh[g * P_SPLIT + p];\n"
            "            car_arr[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_arr[g]));\n"
            "        }"
        )
        car_unpack = f"    const float* car_fin = car_arr;"

    return f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{sram_decl}
    if (tid < P_SPLIT) {{
        uint p = tid;
        uint b = kv_h * GQA * 64u + p * 2u;
{sram_fill}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;

    // Issue coalesced 32-byte ulong4 key fetch BEFORE carrier ALU to overlap DRAM latency!
    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
    }}

    // 1 single fast::sincos per thread at exact midpoint pos_mid = pos_offset + (sg_base_t + 15.5) * POS_STRIDE!
    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float ang = float(ph_i) * TWO_PI_OVER_2P32;
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(ang, c_base_mine);

    // Cooperative midpoint cubic Taylor for ALL {32 - p_split} low frequencies (p = {p_split}..31) in parallel!
    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w_l = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w2_l = -0.5f * w_l * w_l;
    const float w3_l = (-1.0f / 6.0f) * w_l * w_l * w_l;

    float car_arr[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {{
        float2 ab = is_lo ? ((const device float2*)(q_ab + (kv_h * GQA + g) * 64u))[lane] : float2(0.0f);
        float t0 = is_lo ? metal::fma(ab.x, c_base_mine,  ab.y * s_base_mine) : 0.0f;
        float t1 = is_lo ? metal::fma(ab.y, c_base_mine, -ab.x * s_base_mine) : 0.0f;
        float c0 = simd_sum(t0);
        float c1 = simd_sum(w_l * t1);
        float c2 = simd_sum(w2_l * t0);
        float c3 = simd_sum(w3_l * t1);
        car_arr[g] = qm_sh[g * 3u + 0u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}

{car_init}
    // Exact phasor loop ONLY over the {p_split} high frequencies!
    #pragma unroll
    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
{car_fma}
    }}

    if (!valid) return;
{car_unpack}
{score_epilogue}
    """


@lru_cache(maxsize=32)
def _build_composed_defl256_score_kernel(
    gqa_ratio: int,
    variant: str = "spectral_split",
    pos_stride: int = 1,
):
    assert variant in ("spectral_split", "simd_broadcast", "phasor_tile4", "direct_sfu", "positions")
    p_split = _default_p_split(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + _metal_rope_const_header(pos_stride=pos_stride, mode=variant, p_split=p_split, phasor_step=256)
    )

    preload_common = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr int M_BITS = 240;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L_stride = keys_u64_shape[1];
    const uint out_len = uint(slice_cfg[2]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base = kv_h * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) {{
        q_sh[i] = q_planes[q_base + i];
    }}
    if (tid < GQA * 3u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    }}
    """

    epilogue_d256 = """
    const ulong k3 = k.w & MASK48;
    const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {
        const uint qb = g * 16u;
        int acc = 0;
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            uint bb = qb + b * 4u;
            int p = int(metal::popcount(q_sh[bb + 0u] ^ k.x))
                  + int(metal::popcount(q_sh[bb + 1u] ^ k.y))
                  + int(metal::popcount(q_sh[bb + 2u] ^ k.z))
                  + int(metal::popcount(q_sh[bb + 3u] ^ k3));
            acc += (1 << b) * (M_BITS - 2 * p);
        }
        scores[(size_t(kv_h * GQA + g)) * out_len + t] = car_fin[g] + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * float(acc));
    }
    """

    if variant == "spectral_split":
        body = _emit_spectral_split_body(gqa_ratio, p_split, pos_stride, epilogue_d256)
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    elif variant == "simd_broadcast":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;

    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
    }}

    const ulong pos_sg = ulong(pos_offset + sg_base_t * POS_STRIDE);
    int ph_i = int((pos_sg * ROPE_W_U64[lane]) >> 32);
    float ang = float(ph_i) * TWO_PI_OVER_2P32;
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(ang, c_base_mine);

    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];

    for (uint p = 0; p < 32u; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }}
    }}
    if (!valid) return;
{epilogue_d256}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    elif variant == "phasor_tile4":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint K_TILE = 4u;
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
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
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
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
            const uint qb = g * 16u;
            int acc = 0;
            #pragma unroll
            for (uint b = 0; b < 4u; ++b) {{
                uint bb = qb + b * 4u;
                int p = int(metal::popcount(q_sh[bb + 0u] ^ k.x))
                      + int(metal::popcount(q_sh[bb + 1u] ^ k.y))
                      + int(metal::popcount(q_sh[bb + 2u] ^ k.z))
                      + int(metal::popcount(q_sh[bb + 3u] ^ k3));
                acc += (1 << b) * (M_BITS - 2 * p);
            }}
            float cv = (ti == 0u) ? car0[g] : ((ti == 1u) ? car1[g] : ((ti == 2u) ? car2[g] : car3[g]));
            scores[(size_t(kv_h * GQA + g)) * out_len + t] = cv + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * float(acc));
        }}
    }}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    else:
        use_pos = (variant == "positions")
        pos_expr = "ulong(positions[t])" if use_pos else f"ulong(pos_offset + t * {pos_stride}u)"
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    if (t >= out_len) return;

    const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
    const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
    const ulong pos_u = {pos_expr};

    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];

    for (uint p = 0; p < 32u; ++p) {{
        int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }}
    }}
{epilogue_d256}
        """
        in_names = (
            ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]
            if use_pos
            else ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
        )

    return mx.fast.metal_kernel(
        name=f"comp_defl256_{variant}_gqa{gqa_ratio}_s{pos_stride}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=preload_common + body,
    )


@lru_cache(maxsize=32)
def _build_composed_defl128_score_kernel(
    gqa_ratio: int,
    variant: str = "spectral_split",
    pos_stride: int = 1,
):
    assert variant in ("spectral_split", "simd_broadcast", "phasor_tile4", "direct_sfu", "positions")
    p_split = _default_p_split(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + f"constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;\n"
        + _metal_rope_const_header(pos_stride=pos_stride, mode=variant, p_split=p_split, phasor_step=256)
    )

    preload_common = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L_stride = keys_u64_shape[1];
    const uint out_len = uint(slice_cfg[2]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base_u64 = kv_h * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) {{
        q_sh[i] = q_planes[q_base_u64 + i];
    }}
    if (tid < GQA * 3u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    }}
    """

    epilogue_d128 = """
    const ulong s1_hi = k.w & MASK48;
    const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            ulong qlo = q_sh[qb + b];
            ulong qhi = q_sh[qb + 4u + b];
            ulong qhm = q_sh[qb + 8u + b];
            int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
            int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
            acc0 += (1 << b) * (127 - 2 * p0);
            acc1 += (1 << b) * (112 - 2 * p1);
        }
        scores[(size_t(kv_h * GQA + g)) * out_len + t] = car_fin[g] + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
    }
    """

    if variant == "spectral_split":
        body = _emit_spectral_split_body(gqa_ratio, p_split, pos_stride, epilogue_d128)
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    elif variant == "simd_broadcast":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;

    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
    }}

    const ulong pos_sg = ulong(pos_offset + sg_base_t * POS_STRIDE);
    int ph_i = int((pos_sg * ROPE_W_U64[lane]) >> 32);
    float ang = float(ph_i) * TWO_PI_OVER_2P32;
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(ang, c_base_mine);

    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];

    for (uint p = 0; p < 32u; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }}
    }}
    if (!valid) return;
{epilogue_d128}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    elif variant == "phasor_tile4":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint K_TILE = 4u;
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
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
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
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
        const ulong s1_hi = k.w & MASK48;
        const float a_j   = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w     = float(UFP8_E4M4_LUT[k.w >> 56]);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            const uint qb = g * 12u;
            int acc0 = 0;
            int acc1 = 0;
            #pragma unroll
            for (uint b = 0; b < 4u; ++b) {{
                ulong qlo = q_sh[qb + b];
                ulong qhi = q_sh[qb + 4u + b];
                ulong qhm = q_sh[qb + 8u + b];
                int p0 = int(metal::popcount(qlo ^ k.x)) + int(metal::popcount(qhi ^ k.y));
                int p1 = int(metal::popcount(qlo ^ k.z)) + int(metal::popcount(qhm ^ s1_hi));
                acc0 += (1 << b) * (127 - 2 * p0);
                acc1 += (1 << b) * (112 - 2 * p1);
            }}
            float cv = (ti == 0u) ? car0[g] : ((ti == 1u) ? car1[g] : ((ti == 2u) ? car2[g] : car3[g]));
            scores[(size_t(kv_h * GQA + g)) * out_len + t] = cv + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
        }}
    }}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]

    else:
        use_pos = (variant == "positions")
        pos_expr = "ulong(positions[t])" if use_pos else f"ulong(pos_offset + t * {pos_stride}u)"
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    if (t >= out_len) return;

    const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
    const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
    const ulong pos_u = {pos_expr};

    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];

    for (uint p = 0; p < 32u; ++p) {{
        int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 32u + p];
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
        name=f"comp_defl128_{variant}_gqa{gqa_ratio}_s{pos_stride}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=preload_common + body,
    )


_SLICE_CFG_CACHE: dict[tuple[int, int, int], mx.array] = {}


def _get_slice_cfg(start_idx: int, pos_offset: int, out_len: int) -> mx.array:
    key = (int(start_idx), int(pos_offset), int(out_len))
    arr = _SLICE_CFG_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1], key[2]], dtype=mx.int32)
        mx.eval(arr)
        _SLICE_CFG_CACHE[key] = arr
    return arr


def score_composed_defl256_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    variant: str = "spectral_split",
    positions: mx.array | None = None,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 1,
) -> mx.array:
    """Score Composed Carrier + Defl240-Q4-32B with ZERO `rope_cs` DRAM reads!"""
    h_q = int(q_planes.shape[0])
    h_kv, l_full = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    eff_len = (l_full - start_idx) if out_len is None else int(out_len)
    slice_cfg = _get_slice_cfg(start_idx, pos_offset, eff_len)
    tg_x = 256

    if positions is not None:
        kern = _build_composed_defl256_score_kernel(gqa, "positions", 1)
        grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x
        (scores,) = kern(
            inputs=[q_planes, q_meta, q_ab, keys_u64, slice_cfg, positions],
            output_shapes=[(h_q, eff_len)],
            output_dtypes=[mx.float32],
            grid=(grid_x, h_kv, 1),
            threadgroup=(tg_x, 1, 1),
        )
        return scores

    kern = _build_composed_defl256_score_kernel(gqa, variant, pos_stride)
    if variant == "phasor_tile4":
        n_tg = (eff_len + (tg_x * 4) - 1) // (tg_x * 4)
        grid_x = max(1, n_tg) * tg_x
    else:
        grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x

    (scores,) = kern(
        inputs=[q_planes, q_meta, q_ab, keys_u64, slice_cfg],
        output_shapes=[(h_q, eff_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


def score_composed_defl128_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    variant: str = "phasor_tile4",
    positions: mx.array | None = None,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 1,
) -> mx.array:
    """Score Composed Carrier + KeySketchDeflated32B (D=128) with ZERO `rope_cs` DRAM reads!"""
    h_q = int(q_planes.shape[0])
    h_kv, l_full = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    eff_len = (l_full - start_idx) if out_len is None else int(out_len)
    slice_cfg = _get_slice_cfg(start_idx, pos_offset, eff_len)
    tg_x = 256

    if positions is not None:
        kern = _build_composed_defl128_score_kernel(gqa, "positions", 1)
        grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x
        (scores,) = kern(
            inputs=[q_planes, q_meta, q_ab, keys_u64, slice_cfg, positions],
            output_shapes=[(h_q, eff_len)],
            output_dtypes=[mx.float32],
            grid=(grid_x, h_kv, 1),
            threadgroup=(tg_x, 1, 1),
        )
        return scores

    kern = _build_composed_defl128_score_kernel(gqa, variant, pos_stride)
    if variant == "phasor_tile4":
        n_tg = (eff_len + (tg_x * 4) - 1) // (tg_x * 4)
        grid_x = max(1, n_tg) * tg_x
    else:
        grid_x = ((eff_len + tg_x - 1) // tg_x) * tg_x

    (scores,) = kern(
        inputs=[q_planes, q_meta, q_ab, keys_u64, slice_cfg],
        output_shapes=[(h_q, eff_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


# ===========================================================================
# 3. Unit Parity Suite + Variant Shootout (Run standalone under GPU lock!)
# ===========================================================================

def _exact_rope_cs_f64(positions: np.ndarray) -> np.ndarray:
    """Exact FP64-angle trig table using Qwen3.5/Qwen4's inv_freq (eliminates FP32 pos*w jitter)."""
    inv_f64 = kvc.rope_inv_freq_np(ROPE_DIMS, ROPE_THETA).astype(np.float64)
    ang64 = np.asarray(positions, dtype=np.float64)[:, None] * inv_f64[None, :]
    return np.concatenate([np.cos(ang64), np.sin(ang64)], axis=-1).astype(np.float32)


def _compose_ref_d256_np(
    q_2d: np.ndarray,
    pk: dict[str, np.ndarray],
    c_pre_kv: np.ndarray,
    positions: np.ndarray,
    gqa_ratio: int,
    exact_f64_trig: bool = True,
) -> np.ndarray:
    r_eff_f16 = pk["r_effs"].astype(np.float16).astype(np.float32)
    qp, qm = h1.encode_defl256_queries_np(
        q_2d, pk["mus"], pk["e0s"], pk["s_heads"], r_eff_f16, gqa_ratio=gqa_ratio, n_sign_bits=240
    )
    sc_defl = h1.score_defl256_numpy_ref(qp, qm, pk["keys_u64"], None, 240)
    rcs = _exact_rope_cs_f64(positions) if exact_f64_trig else kvc.precompute_rope_cs_np(positions.astype(np.float32))
    h_kv = c_pre_kv.shape[0]
    sc_car = np.empty_like(sc_defl)
    for kvh in range(h_kv):
        q_sub = q_2d[kvh * gqa_ratio : (kvh + 1) * gqa_ratio]
        sc_car[kvh * gqa_ratio : (kvh + 1) * gqa_ratio] = kvc.carrier_rope_scores_np(q_sub, c_pre_kv[kvh], rcs)
    return sc_defl + sc_car


def _compose_ref_d128_np(
    q_2d: np.ndarray,
    pk: dict[str, np.ndarray],
    c_pre_kv: np.ndarray,
    positions: np.ndarray,
    gqa_ratio: int,
    exact_f64_trig: bool = True,
) -> np.ndarray:
    r_eff_f16 = pk["r_effs"].astype(np.float16).astype(np.float32)
    qp, qm = h1.encode_defl128_queries_np(
        q_2d, pk["mus"], pk["e0s"], pk["s_heads"], r_eff_f16, gqa_ratio=gqa_ratio
    )
    sc_defl = h1.score_defl128_numpy_ref(qp, qm, pk["keys_u64"])
    rcs = _exact_rope_cs_f64(positions) if exact_f64_trig else kvc.precompute_rope_cs_np(positions.astype(np.float32))
    h_kv = c_pre_kv.shape[0]
    sc_car = np.empty_like(sc_defl)
    for kvh in range(h_kv):
        q_sub = q_2d[kvh * gqa_ratio : (kvh + 1) * gqa_ratio]
        sc_car[kvh * gqa_ratio : (kvh + 1) * gqa_ratio] = kvc.carrier_rope_scores_np(q_sub, c_pre_kv[kvh], rcs)
    return sc_defl + sc_car


def run_unit_parity_and_variant_shootout() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    parity: dict[str, Any] = {}
    variant_shootout: dict[str, Any] = {}
    all_variants = ("spectral_split", "simd_broadcast", "phasor_tile4", "direct_sfu")

    rng = np.random.default_rng(20261206)
    test_specs_256 = [
        ("L16387_odd_f32", 16387, 16, 2, mx.float32, 0, 1),
        ("L16387_odd_bf16_midslice", 16387, 16, 2, mx.bfloat16, 16, 1),
        ("L65536_f32", 65536, 16, 2, mx.float32, 0, 1),
        ("L131072_f32", 131072, 16, 2, mx.float32, 0, 1),
    ]
    prep_256 = []
    for tag, seq_len, h_q, h_kv, q_dt, start_i, p_stride in test_specs_256:
        k_pre = np.stack([
            cu.make_kv_regime_iib_cone(seq_len, 256, 4, seed=500 + h)[0] for h in range(h_kv)
        ], axis=0)
        pos_full = np.arange(seq_len, dtype=np.int32) * p_stride
        c_pre = np.stack([k_pre[h, :2048].mean(axis=0).astype(np.float16).astype(np.float32) for h in range(h_kv)], axis=0)
        k_res = kvc.apply_partial_rope_np(k_pre - c_pre[:, None, :], pos_full.astype(np.float32))
        pk = h1.encode_defl256_keys_np(k_res, np.random.default_rng(701), n_sign_bits=240, prefill_len=2048)
        q_raw = rng.standard_normal((h_q, 256)).astype(np.float32)
        q_raw[-1] = 0.0
        q_np = np.array(mx.array(q_raw, dtype=mx.bfloat16).astype(mx.float32)) if q_dt == mx.bfloat16 else q_raw
        out_len = (seq_len - start_i - 128) if start_i > 0 else seq_len
        pos_slice = pos_full[start_i : start_i + out_len]
        pk_slice = dict(pk, keys_u64=pk["keys_u64"][:, start_i : start_i + out_len, :])
        ref64 = _compose_ref_d256_np(q_np, pk_slice, c_pre, pos_slice, gqa_ratio=h_q // h_kv, exact_f64_trig=True)
        ref32 = _compose_ref_d256_np(q_np, pk_slice, c_pre, pos_slice, gqa_ratio=h_q // h_kv, exact_f64_trig=False)
        prep_256.append((tag, seq_len, h_q, h_kv, q_dt, start_i, out_len, p_stride, q_raw, c_pre, pk, ref64, ref32))

    prep_128 = []
    for tag, seq_len, h_q, h_kv, p_stride in [
        ("D128_qwen4_indexer_stride4_4107", 4107, 4, 1, 4),
        ("D128_llama_stride1_16387", 16387, 32, 8, 1),
    ]:
        k_pre = np.stack([
            cu.make_kv_regime_iib_cone(seq_len, 128, 4, seed=600 + h)[0] for h in range(h_kv)
        ], axis=0)
        pos_full = np.arange(seq_len, dtype=np.int32) * p_stride
        c_pre = np.stack([k_pre[h, :512].mean(axis=0).astype(np.float16).astype(np.float32) for h in range(h_kv)], axis=0)
        k_res = kvc.apply_partial_rope_np(k_pre - c_pre[:, None, :], pos_full.astype(np.float32))
        pk = h1.encode_defl128_keys_np(k_res, np.random.default_rng(702), prefill_len=512)
        q_raw = rng.standard_normal((h_q, 128)).astype(np.float32)
        q_raw[-1] = 0.0
        ref64 = _compose_ref_d128_np(q_raw, pk, c_pre, pos_full, gqa_ratio=h_q // h_kv, exact_f64_trig=True)
        ref32 = _compose_ref_d128_np(q_raw, pk, c_pre, pos_full, gqa_ratio=h_q // h_kv, exact_f64_trig=False)
        prep_128.append((tag, seq_len, h_q, h_kv, p_stride, q_raw, c_pre, pk, ref64, ref32))

    # Dynamic-state invariance prep: rolling ring eviction + prefix-cache reuse + speculative rollback
    cap_ring, n_sinks = 2048, 16
    ring_len = cap_ring - n_sinks
    k_pre_r = np.stack([cu.make_kv_regime_iib_cone(3500, 256, 4, seed=800 + h)[0] for h in range(2)], axis=0)
    c_pre_r = np.stack([k_pre_r[h, :cap_ring].mean(axis=0).astype(np.float16).astype(np.float32) for h in range(2)], axis=0)
    k_car_r = kvc.apply_partial_rope_np(k_pre_r - c_pre_r[:, None, :], np.arange(3500, dtype=np.float32))
    pk_r_pre = h1.encode_defl256_keys_np(k_car_r[:, :cap_ring, :], np.random.default_rng(808), n_sign_bits=240, prefill_len=cap_ring)
    ring_u64 = pk_r_pre["keys_u64"].copy()
    ring_pos = np.arange(cap_ring, dtype=np.int32)
    from exp3_scaling_and_invariance import _encode_defl256_with_frozen_params
    extra_u64 = _encode_defl256_with_frozen_params(
        k_car_r[:, cap_ring:3500, :], pk_r_pre["mus"], pk_r_pre["e0s"], pk_r_pre["s_heads"], pk_r_pre["r_effs"]
    )
    for idx_e, t in enumerate(range(cap_ring, 3500)):
        slot = n_sinks + (idx_e % ring_len)
        ring_u64[:, slot, :] = extra_u64[:, idx_e, :]
        ring_pos[slot] = t
    order_r = np.argsort(ring_pos)
    active_pos_r = ring_pos[order_r]
    clean_u64 = ring_u64[:, order_r, :].copy()
    q_r = rng.standard_normal((16, 256)).astype(np.float32)
    ref_ring_clean = _compose_ref_d256_np(
        q_r, dict(pk_r_pre, keys_u64=clean_u64), c_pre_r, active_pos_r, gqa_ratio=8, exact_f64_trig=True
    )

    with cu.gpu_lock("fused_carrier_unit_parity") as lk:
        swap_start = kvc.get_swap_used_mib()
        for tag, seq_len, h_q, h_kv, q_dt, start_i, out_len, p_stride, q_raw, c_pre, pk, ref64, ref32 in prep_256:
            q_mx = mx.array(q_raw, dtype=q_dt)
            mus_mx = mx.array(pk["mus"], dtype=mx.float32)
            e0s_mx = mx.array(pk["e0s"], dtype=mx.float32)
            sh_mx = mx.array(pk["s_heads"], dtype=mx.float32)
            reff_mx = mx.array(pk["r_effs"], dtype=mx.float16)
            c_mx = mx.array(c_pre, dtype=mx.float32)
            ku_mx = mx.array(pk["keys_u64"], dtype=mx.uint64)

            qp, qm, qab = q_composed_defl256_prep_metal(q_mx, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, 240)
            row_res = {}
            for var in all_variants:
                sc = score_composed_defl256_metal(
                    qp, qm, qab, ku_mx,
                    variant=var, start_idx=start_i, out_len=out_len,
                    pos_offset=start_i * p_stride, pos_stride=p_stride,
                )
                mx.eval(sc)
                sc_np = np.array(sc)
                assert not np.any(np.isnan(sc_np)) and not np.any(np.isinf(sc_np)), f"NaN/Inf in {tag}/{var}"
                mad64 = float(np.max(np.abs(ref64 - sc_np)))
                mad32 = float(np.max(np.abs(ref32 - sc_np)))
                z_mad = float(np.max(np.abs(sc_np[-1])))
                row_res[var] = {
                    "max_abs_diff_vs_f64_trig": mad64,
                    "max_abs_diff_vs_f32_trig": mad32,
                    "zero_query_max_abs": z_mad,
                    "passed": bool(mad64 <= 2e-4 and z_mad == 0.0),
                }
                assert row_res[var]["passed"], f"Parity FAILED {tag}/{var}: {row_res[var]}"
            parity[tag] = row_res
            del q_mx, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, ku_mx, qp, qm, qab
            mx.clear_cache()

        for tag, seq_len, h_q, h_kv, p_stride, q_raw, c_pre, pk, ref64, ref32 in prep_128:
            q_mx = mx.array(q_raw, dtype=mx.float32)
            mus_mx = mx.array(pk["mus"], dtype=mx.float32)
            e0s_mx = mx.array(pk["e0s"], dtype=mx.float32)
            sh_mx = mx.array(pk["s_heads"], dtype=mx.float32)
            reff_mx = mx.array(pk["r_effs"], dtype=mx.float16)
            c_mx = mx.array(c_pre, dtype=mx.float32)
            ku_mx = mx.array(pk["keys_u64"], dtype=mx.uint64)

            qp, qm, qab = q_composed_defl128_prep_metal(q_mx, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx)
            row_res = {}
            for var in all_variants:
                sc = score_composed_defl128_metal(
                    qp, qm, qab, ku_mx, variant=var, pos_offset=0, pos_stride=p_stride
                )
                mx.eval(sc)
                sc_np = np.array(sc)
                assert not np.any(np.isnan(sc_np)) and not np.any(np.isinf(sc_np)), f"NaN/Inf in {tag}/{var}"
                mad64 = float(np.max(np.abs(ref64 - sc_np)))
                mad32 = float(np.max(np.abs(ref32 - sc_np)))
                z_mad = float(np.max(np.abs(sc_np[-1])))
                row_res[var] = {
                    "max_abs_diff_vs_f64_trig": mad64,
                    "max_abs_diff_vs_f32_trig": mad32,
                    "zero_query_max_abs": z_mad,
                    "passed": bool(mad64 <= 2e-4 and z_mad == 0.0),
                }
                assert row_res[var]["passed"], f"Parity FAILED {tag}/{var}: {row_res[var]}"
            parity[tag] = row_res
            del q_mx, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, ku_mx, qp, qm, qab
            mx.clear_cache()

        qp_r, qm_r, qab_r = q_composed_defl256_prep_metal(
            mx.array(q_r, dtype=mx.float32),
            mx.array(pk_r_pre["mus"], dtype=mx.float32),
            mx.array(pk_r_pre["e0s"], dtype=mx.float32),
            mx.array(pk_r_pre["s_heads"], dtype=mx.float32),
            mx.array(pk_r_pre["r_effs"], dtype=mx.float16),
            mx.array(c_pre_r, dtype=mx.float32),
            240,
        )
        sc_ring = score_composed_defl256_metal(
            qp_r, qm_r, qab_r, mx.array(ring_u64, dtype=mx.uint64), positions=mx.array(ring_pos, dtype=mx.int32)
        )
        sc_clean = score_composed_defl256_metal(
            qp_r, qm_r, qab_r, mx.array(clean_u64, dtype=mx.uint64), positions=mx.array(active_pos_r, dtype=mx.int32)
        )
        sc_pref_short = score_composed_defl256_metal(
            qp_r, qm_r, qab_r, mx.array(pk_r_pre["keys_u64"], dtype=mx.uint64), variant="spectral_split"
        )
        full_3500_u64 = np.concatenate([pk_r_pre["keys_u64"], extra_u64], axis=1)
        sc_pref_long = score_composed_defl256_metal(
            qp_r, qm_r, qab_r, mx.array(full_3500_u64, dtype=mx.uint64), variant="spectral_split"
        )[:, :cap_ring]
        mx.eval(sc_ring, sc_clean, sc_pref_short, sc_pref_long)

        ring_inv_diff = float(np.max(np.abs(np.array(sc_ring)[:, order_r] - np.array(sc_clean))))
        ring_vs_ref = float(np.max(np.abs(np.array(sc_clean) - ref_ring_clean)))
        prefix_inv_diff = float(np.max(np.abs(np.array(sc_pref_short) - np.array(sc_pref_long))))
        parity["dynamic_state_invariance"] = {
            "rolling_ring_gpu_max_abs_diff": ring_inv_diff,
            "rolling_ring_vs_numpy_f64_ref_max_abs_diff": ring_vs_ref,
            "prefix_cache_spectral_split_max_abs_diff": prefix_inv_diff,
            "passed": bool(ring_inv_diff == 0.0 and prefix_inv_diff == 0.0 and ring_vs_ref <= 2e-4),
        }
        assert parity["dynamic_state_invariance"]["passed"], f"Invariance FAILED: {parity['dynamic_state_invariance']}"

        # Warmed-up 4-way variant paired ABBA shootout @ L=131072
        for geom_name, dim, h_q, h_kv in [
            ("d256_qwen4_gqa8_128k", 256, 16, 2),
            ("d128_llama_gqa4_128k", 128, 32, 8),
            ("d128_qwen4_indexer_gqa4_128k", 128, 4, 1),
        ]:
            seq_len = 131072
            q_bf = mx.random.normal((h_q, dim)).astype(mx.bfloat16)
            ku = mx.random.randint(0, 1 << 30, shape=(h_kv, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
            mus = mx.random.normal((h_kv, dim)).astype(mx.float32)
            e0s = mx.random.normal((h_kv, dim)).astype(mx.float32)
            sh = mx.ones((h_kv,), dtype=mx.float32)
            cp = mx.random.normal((h_kv, dim)).astype(mx.float32)
            if dim == 256:
                rf = mx.random.normal((h_kv, 240, 256)).astype(mx.float16)
                qp, qm, qab = q_composed_defl256_prep_metal(q_bf, mus, e0s, sh, rf, cp, 240)
                fn_base = lambda _: h1.score_defl256_metal(qp, qm, ku, None, 240)
                fn_var = {v: (lambda _, vv=v: score_composed_defl256_metal(qp, qm, qab, ku, variant=vv)) for v in all_variants}
            else:
                rf = mx.random.normal((h_kv, 127, 128)).astype(mx.float16)
                qp, qm, qab = q_composed_defl128_prep_metal(q_bf, mus, e0s, sh, rf, cp)
                fn_base = lambda _: h1.score_defl128_metal(qp, qm, ku)
                p_st = 4 if "indexer" in geom_name else 1
                fn_var = {v: (lambda _, vv=v, ps=p_st: score_composed_defl128_metal(qp, qm, qab, ku, variant=vv, pos_stride=ps)) for v in all_variants}
            mx.eval(q_bf, ku, mus, e0s, sh, cp, rf, qp, qm, qab)
            for _ in range(8):
                mx.eval(*[fn_base(s) for s in range(4)])
            cu.mx_sync()

            geom_res: dict[str, Any] = {}
            for v in all_variants:
                ab = cu.abba_bench(fn_base, fn_var[v], chain_ops=4, warmup=3, iters=12, pairs=3)
                geom_res[v] = {
                    "base_defl_us": ab["a_med_us"],
                    "fused_us": ab["b_med_us"],
                    "delta_us": round(ab["b_med_us"] - ab["a_med_us"], 3),
                    "overhead_pct": round(((ab["b_med_us"] / ab["a_med_us"]) - 1.0) * 100.0, 2),
                }
            variant_shootout[geom_name] = geom_res
            del q_bf, ku, mus, e0s, sh, cp, rf, qp, qm, qab
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "promoted_default_variant": {"d256_gqa8": "spectral_split", "d128_gqa4": "phasor_tile4"},
        "parity": parity,
        "variant_shootout_128k": variant_shootout,
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="")
    args = p.parse_args()
    res = run_unit_parity_and_variant_shootout()
    if args.out:
        cu.save_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
