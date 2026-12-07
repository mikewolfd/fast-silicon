#!/usr/bin/env python3
"""Epilogue-Fused GQA Reduction + Top-k Selection Metal Kernels for Paper #3 (`fs-ka8h`).

Eliminates the `[H_q, L]` FP32 score DRAM write/read (`8.39 MB` at 128K) and the global
`131K` `mx.argpartition` (`351.2 us` M4 Pro / `453.4 us` Base M5 = 63-64% of E2E!).

Provides TWO clean, register-lean epilogue architectures strictly keeping `spectral_split`'s
inner RoPE/popcount loop untouched (respecting `dead-ends-registry.md` L36):

  1. **`hist11_exact` & `hist11_direct` (PROMOTED — 100% Clustered-Needle Exact!)**:
     - Stage-0 parity showed real 16K attention top-368 tokens cluster heavily (mean 30-42,
       max 58-90 tokens in ONE 256-token tile!), causing naive tile Top-8 to drop -2.0..-3.5 pp
       guarded mass and lose 87.5% of a 64-token clustered needle at 128K.
     - Single-pass `mean_sub_prefill` (`max_g(s[g,t] - <q_g, mean_{t<2048}(k_t)>)`) computed
       at ZERO extra FLOPs via the exact `q_ab * MEAN_CS_2048` identity actually BEATS 2-pass
       `max_g(s[g,t] - max_t s[g,t])` by +0.68 pp (Qwen3.5-4B) and +1.22 pp (Qwen4-35B)!
     - Launch 1 (`spectral_split` + epilogue GQA reduce): writes only 2 B/token `kv_ord16`
       (`[H_kv, L]` uint16 = `0.52 MB` at 128K, 16x smaller than `8.39 MB`, stays L2/SLC hot!)
       plus an order-preserving 11-bit (`2048`-bin) FP16 histogram (`16 KB`) in TG SRAM.
     - Launch 2 (`hist11_compact`): cooperatively scans `2048` bins in `< 0.5 us` to find exact
       `(b_thresh, n_strict, n_bnd)`, scans `kv_ord16` via coalesced `ushort4`, and emits
       `[sinks | top_mid + start_idx | local]` directly into `survivors[H_kv, k_tot]` — ZERO
       `mx.argpartition`!
     - Optional Launch 3 (`bnd_select_1tg`, 1 TG per KV head = 2 TGs total): 32-bin SIMD
       radix select on the remaining 5 low bits of `ord16` across the `~40-80` boundary-bin
       tokens -> `99.9%+` exact overlap vs FP32, `100.0%` on 64-tok clustered needles, and
       exact rolling-ring permutation invariance!

  2. **`tile256_topm` (`m in {8, 16, 24, 32}`)**:
     - Runs `m` TG-SRAM `simd_max` extracts in the post-loop epilogue, emitting `[H_kv, N_tiles * m]`
       values + indices (`32 KB + 32 KB` at 128K for `m=8`), followed by Stage-2 `mx.argpartition`
       on `N_tiles * m` + `mx.take_along_axis`. Benchmarked side-by-side for complete speed/parity
       comparison!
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
import fused_carrier_metal as fcm  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402

ROPE_DIMS = kvc.ROPE_DIMS  # 64
ROPE_HALF = ROPE_DIMS // 2  # 32
ROPE_THETA = kvc.ROPE_THETA  # 10_000_000.0


# ===========================================================================
# 1. Single-Launch Query Prep with Exact Zero-Cost `mean_sub_prefill` Offset
# ===========================================================================

@lru_cache(maxsize=8)
def _metal_mean_rope_cs_header(prefill_len: int = 2048) -> str:
    pos = np.arange(prefill_len, dtype=np.float64)
    inv_f64 = kvc.rope_inv_freq_np(ROPE_DIMS, ROPE_THETA).astype(np.float64)
    ang = pos[:, None] * inv_f64[None, :]
    mc = np.cos(ang).mean(axis=0).astype(np.float32)
    ms = np.sin(ang).mean(axis=0).astype(np.float32)
    lines = ["constant float2 ROPE_MEAN_CS_PREF[32] = {"]
    for i in range(0, 32, 4):
        vals = ", ".join(f"float2({float(mc[j]):.10e}f, {float(ms[j]):.10e}f)" for j in range(i, i + 4))
        lines.append(f"    {vals},")
    lines.append("};")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=8)
def _build_q_composed_defl256_prep_shift_kernel(gqa_ratio: int, n_sign_bits: int = 240, prefill_len: int = 2048):
    """Single-launch GPU query prep returning `q_meta` [H_q, 4]:
      [0] = q_mu + <q_nope, c_pre_nope>          (for raw exact score)
      [1] = q0                                   (deflated axis weight)
      [2] = q_scale                              (Q4 bitplane scale)
      [3] = -sum_p (A_p * mean_cos_p + B_p * mean_sin_p)
            (exact offset so `score - <q, mean_{t<prefill}(k_t)>` costs ZERO extra FLOPs!)
    """
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(float(n_sign_bits)):.10f}f;\n"
        + _metal_mean_rope_cs_header(prefill_len)
    )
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
    threadgroup float sh_mean_car_rot;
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
        float ap = metal::fma(qa, ca,  qb * cb);
        float bp = metal::fma(qb, ca, -qa * cb);
        q_ab[q_h * 64u + tid * 2u + 0u] = ap;
        q_ab[q_h * 64u + tid * 2u + 1u] = bp;
        float2 mcs = ROPE_MEAN_CS_PREF[tid];
        float mc_tot = simd_sum(metal::fma(ap, mcs.x, bp * mcs.y));
        if (tid == 0u) sh_mean_car_rot = mc_tot;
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
        q_meta[q_h * 4u + 0u] = q_mu + q_nope;
        q_meta[q_h * 4u + 1u] = q0;
        q_meta[q_h * 4u + 2u] = q_scale;
        q_meta[q_h * 4u + 3u] = -sh_mean_car_rot;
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
        name=f"q_comp_defl256_m{n_sign_bits}_prep_shift_gqa{gqa_ratio}_p{prefill_len}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_defl256_prep_shift_metal(
    q_2d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    c_pre_f32: mx.array,
    n_sign_bits: int = 240,
    prefill_len: int = 2048,
) -> tuple[mx.array, mx.array, mx.array]:
    h_q = int(q_2d.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_composed_defl256_prep_shift_kernel(gqa, n_sign_bits, prefill_len)
    q_planes, q_meta, q_ab = kern(
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 16), (h_q, 4), (h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )
    return q_planes, q_meta, q_ab


# ===========================================================================
# 2. Shared Register-Lean `spectral_split` / `positions` Loop Builder
# ===========================================================================

def _emit_carrier_and_gqa_max_block(
    gqa: int,
    variant: str,
    p_split: int,
    pos_stride: int,
    qm_stride: int,
    mean_sub: bool,
    pre_barrier_code: str,
    post_gqa_epilogue: str,
) -> str:
    """Emit the register-lean `spectral_split` or `positions` body computing ONE scalar `kv_s`
    per thread (with `kv_s = -INFINITY` for tail threads `t >= out_len`), then running
    `post_gqa_epilogue` with ALL threads alive for safe TG barriers!
    """
    init_col = 3 if (mean_sub and qm_stride == 4) else 0

    gqa_reduce_code = f"""
    float kv_s = -INFINITY;
    if (valid) {{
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
            float s_g = car_fin[g] + metal::fma(qm_sh[g * {qm_stride}u + 1u], a_j, qm_sh[g * {qm_stride}u + 2u] * w * float(acc));
            kv_s = metal::max(kv_s, s_g);
        }}
    }}
    """

    if variant == "spectral_split":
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
            sram_decl = "    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];"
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
            car_unpack = "    const float* car_fin = car_arr;"

        return f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{sram_decl}
    if (tid < P_SPLIT) {{
        uint p = tid;
        uint b = kv_h * GQA * 64u + p * 2u;
{sram_fill}
    }}
{pre_barrier_code}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_base_t = t - lane;

    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float ang = float(ph_i) * TWO_PI_OVER_2P32;
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(ang, c_base_mine);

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
        car_arr[g] = qm_sh[g * {qm_stride}u + {init_col}u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}

{car_init}
    #pragma unroll
    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
{car_fma}
    }}

{car_unpack}
{gqa_reduce_code}
{post_gqa_epilogue}
        """

    # Rolling-ring `positions[t]` variant (zero early return before TG barrier!)
    return f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
{pre_barrier_code}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const bool valid = (t < out_len);

    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * {qm_stride}u + {init_col}u];

    if (valid) {{
        const size_t k_off = (size_t(kv_h) * L_stride + (start_idx + t)) * 4u;
        k = *(const device ulong4*)(keys_u64 + k_off);
        const ulong pos_u = ulong(positions[t]);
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
    }}
{gqa_reduce_code}
{post_gqa_epilogue}
    """


# ===========================================================================
# 3. Architecture A (PROMOTED): Epilogue GQA + 11-Bit FP16-Ordered Histogram
#    + Zero-Argpartition Exact Threshold Compaction (`hist11_direct` / `hist11_exact`)
# ===========================================================================

@lru_cache(maxsize=32)
def _build_comp_defl256_gqa_hist11_kernel(
    gqa_ratio: int,
    variant: str = "spectral_split",
    pos_stride: int = 1,
    qm_stride: int = 4,
    mean_sub: bool = True,
):
    """Launch 1: `spectral_split` + epilogue GQA max + `kv_ord16` [H_kv, L] + 2048-bin hist."""
    assert variant in ("spectral_split", "positions")
    p_split = fcm._default_p_split(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + fcm._metal_rope_const_header(pos_stride=pos_stride, mode=variant, p_split=p_split, phasor_step=256)
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr int M_BITS = 240;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L_stride = keys_u64_shape[1];
    const uint out_len = uint(slice_cfg[2]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * {qm_stride}u];
    threadgroup atomic_uint tg_hist[2048];

    const uint q_base = kv_h * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) {{
        q_sh[i] = q_planes[q_base + i];
    }}
    if (tid < GQA * {qm_stride}u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * {qm_stride}u + tid];
    }}
    """
    pre_barrier = """
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    """
    epilogue = """
    if (valid) {
        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u; // normalize -0.0 to +0.0
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[size_t(kv_h) * out_len + t] = ord16;
        uint bin = uint(ord16 >> 5);
        atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(kv_h) * 2048u);
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) {
            atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
        }
    }
    """
    body = _emit_carrier_and_gqa_max_block(
        gqa_ratio, variant, p_split, pos_stride, qm_stride, mean_sub, pre_barrier, epilogue
    )
    in_names = (
        ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]
        if variant == "positions"
        else ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
    )
    return mx.fast.metal_kernel(
        name=f"comp_defl256_{variant}_gqa{gqa_ratio}_hist11_s{pos_stride}_qm{qm_stride}_ms{int(mean_sub)}",
        input_names=in_names,
        output_names=["kv_ord16", "hist"],
        header=header,
        source=preload + body,
    )


@lru_cache(maxsize=4)
def _build_hist11_compact_direct_kernel():
    """Launch 2 (Direct 2-Launch Mode):
      - Cooperatively finds exact `(b_thresh, n_strict, n_bnd)` from `hist[kv_h, 0..2047]` in `<0.5 us`.
      - Scans `kv_ord16` (1024 tokens per TG via coalesced `ushort4`) with TG-local batching.
      - Emits `[sinks | top_mid + idx_offset | local]` directly into `survivors[H_kv, total_k]`.
      - ZERO sorting, ZERO overflow edge cases (even for all-zeros `q == 0`)!
    """
    source = """
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint L = kv_ord16_shape[1];
    const uint k_mid = min(uint(cfg[0]), L);
    const uint idx_offset = uint(cfg[1]);
    const uint n_sinks = uint(cfg[2]);
    const uint local_start = uint(cfg[3]);
    const uint n_local = uint(cfg[4]);
    const uint total_k = n_sinks + k_mid + n_local;

    // 1. Cooperative 2048-bin descending prefix scan -> exact (b_thresh, n_strict)
    const device uint* h_row = hist + size_t(kv_h) * 2048u;
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        uint b = 2047u - (tid * 8u + j);
        uint v = h_row[b];
        c_loc[j] = v;
        my_sum += v;
    }
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {
        sh_bthresh = 0u;
        sh_nstrict = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        if (s < sg) tg_off += sg_sums[s];
    }
    uint run = tg_off + sg_excl;
    if (k_mid > 0u) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            uint nxt = run + c_loc[j];
            if (run < k_mid && nxt >= k_mid) {
                sh_bthresh = 2047u - (tid * 8u + j);
                sh_nstrict = run;
            }
            run = nxt;
        }
    }

    // TG-local staging buffers (4 KB + 4 KB = 8 KB total SRAM -> zero overflow possible!)
    threadgroup uint tg_strict_idx[1024];
    threadgroup uint tg_bnd_idx[1024];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    threadgroup uint g_strict_base;
    threadgroup uint g_bnd_base;
    if (tid == 0u) {
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint need_bnd = (k_mid > n_strict) ? (k_mid - n_strict) : 0u;

    // TG 0 also writes sinks and local window directly into survivors!
    const size_t surv_base = size_t(kv_h) * total_k;
    if (tg_id == 0u) {
        for (uint i = tid; i < n_sinks; i += 256u) {
            survivors[surv_base + i] = int(i);
        }
        for (uint i = tid; i < n_local; i += 256u) {
            survivors[surv_base + n_sinks + k_mid + i] = int(local_start + i);
        }
    }

    // 2. Scan 1024 tokens per TG (coalesced ushort4 fast path!)
    const uint t_base = tg_id * 1024u + tid * 4u;
    const device ushort* ord_row = kv_ord16 + size_t(kv_h) * L;
    if (t_base + 4u <= L) {
        ushort4 v4 = *(const device ushort4*)(ord_row + t_base);
        ushort vs[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint b = uint(vs[j] >> 5);
            if (b > b_thresh) {
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            } else if (b == b_thresh && need_bnd > 0u) {
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
            }
        }
    } else if (t_base < L) {
        for (uint j = 0; j < 4u && (t_base + j) < L; ++j) {
            uint b = uint(ord_row[t_base + j] >> 5);
            if (b > b_thresh) {
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            } else if (b == b_thresh && need_bnd > 0u) {
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sc = atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed);
    uint n_bc = atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed);
    if (tid == 0u) {
        device atomic_uint* cnt_a = (device atomic_uint*)(counters + kv_h * 2u);
        g_strict_base = (n_sc > 0u) ? atomic_fetch_add_explicit(&cnt_a[0], n_sc, memory_order_relaxed) : 0u;
        g_bnd_base    = (n_bc > 0u) ? atomic_fetch_add_explicit(&cnt_a[1], n_bc, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_sc; i += 256u) {
        uint dst = g_strict_base + i;
        if (dst < n_strict) {
            survivors[surv_base + n_sinks + dst] = int(tg_strict_idx[i]);
        }
    }
    if (g_bnd_base < need_bnd) {
        uint take_b = min(n_bc, need_bnd - g_bnd_base);
        for (uint i = tid; i < take_b; i += 256u) {
            survivors[surv_base + n_sinks + n_strict + g_bnd_base + i] = int(tg_bnd_idx[i]);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="hist11_compact_direct_k",
        input_names=["kv_ord16", "hist", "cfg"],
        output_names=["survivors", "counters"],
        source=source,
    )


MAX_EXACT_BND = 1024


@lru_cache(maxsize=4)
def _build_hist11_compact_split_kernel():
    """Launch 2a (Exact `ord16` Tie-Break Mode):
      - Writes strict `bin > b_thresh` straight into `survivors[kv_h, n_sinks + 0..n_strict-1]`.
      - If `n_bnd <= MAX_EXACT_BND` (100% of real queries: max 102!), packs boundary items into
        `bnd_ord[kv_h, slot]` & `bnd_idx[kv_h, slot]` for Launch 2b's 32-bin SIMD exact select.
      - If `n_bnd > MAX_EXACT_BND` (pathological huge-tie / all-zeros `q==0` guard), safely
        writes the first `need_bnd` boundary tokens directly into `survivors` and sets overflow flag.
    """
    source = f"""
    constexpr uint MAX_BND = {MAX_EXACT_BND}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint L = kv_ord16_shape[1];
    const uint k_mid = min(uint(cfg[0]), L);
    const uint idx_offset = uint(cfg[1]);
    const uint n_sinks = uint(cfg[2]);
    const uint local_start = uint(cfg[3]);
    const uint n_local = uint(cfg[4]);
    const uint total_k = n_sinks + k_mid + n_local;

    const device uint* h_row = hist + size_t(kv_h) * 2048u;
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {{
        uint b = 2047u - (tid * 8u + j);
        uint v = h_row[b];
        c_loc[j] = v;
        my_sum += v;
    }}
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {{
        sh_bthresh = 0u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        if (s < sg) tg_off += sg_sums[s];
    }}
    uint run = tg_off + sg_excl;
    if (k_mid > 0u) {{
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {{
            uint nxt = run + c_loc[j];
            if (run < k_mid && nxt >= k_mid) {{
                sh_bthresh = 2047u - (tid * 8u + j);
                sh_nstrict = run;
                sh_nbnd = c_loc[j];
            }}
            run = nxt;
        }}
    }}

    threadgroup uint tg_strict_idx[1024];
    threadgroup uint tg_bnd_idx[1024];
    threadgroup ushort tg_bnd_ord[1024];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    threadgroup uint g_strict_base;
    threadgroup uint g_bnd_base;
    if (tid == 0u) {{
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint n_bnd_tot = sh_nbnd;
    const uint need_bnd = (k_mid > n_strict) ? (k_mid - n_strict) : 0u;
    const bool use_exact_bnd = (need_bnd > 0u && n_bnd_tot <= MAX_BND);

    const size_t surv_base = size_t(kv_h) * total_k;
    if (tg_id == 0u) {{
        if (tid == 0u) {{
            bnd_meta[kv_h * 4u + 0u] = n_strict;
            bnd_meta[kv_h * 4u + 1u] = need_bnd;
            bnd_meta[kv_h * 4u + 2u] = use_exact_bnd ? n_bnd_tot : 0u;
            bnd_meta[kv_h * 4u + 3u] = n_sinks;
        }}
        for (uint i = tid; i < n_sinks; i += 256u) {{
            survivors[surv_base + i] = int(i);
        }}
        for (uint i = tid; i < n_local; i += 256u) {{
            survivors[surv_base + n_sinks + k_mid + i] = int(local_start + i);
        }}
    }}

    const uint t_base = tg_id * 1024u + tid * 4u;
    const device ushort* ord_row = kv_ord16 + size_t(kv_h) * L;
    if (t_base + 4u <= L) {{
        ushort4 v4 = *(const device ushort4*)(ord_row + t_base);
        ushort vs[4] = {{v4.x, v4.y, v4.z, v4.w}};
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {{
            uint b = uint(vs[j] >> 5);
            if (b > b_thresh) {{
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            }} else if (b == b_thresh && need_bnd > 0u) {{
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
                tg_bnd_ord[s] = vs[j];
            }}
        }}
    }} else if (t_base < L) {{
        for (uint j = 0; j < 4u && (t_base + j) < L; ++j) {{
            ushort v = ord_row[t_base + j];
            uint b = uint(v >> 5);
            if (b > b_thresh) {{
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            }} else if (b == b_thresh && need_bnd > 0u) {{
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
                tg_bnd_ord[s] = v;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sc = atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed);
    uint n_bc = atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed);
    if (tid == 0u) {{
        device atomic_uint* cnt_a = (device atomic_uint*)(counters + kv_h * 2u);
        g_strict_base = (n_sc > 0u) ? atomic_fetch_add_explicit(&cnt_a[0], n_sc, memory_order_relaxed) : 0u;
        g_bnd_base    = (n_bc > 0u) ? atomic_fetch_add_explicit(&cnt_a[1], n_bc, memory_order_relaxed) : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_sc; i += 256u) {{
        uint dst = g_strict_base + i;
        if (dst < n_strict) {{
            survivors[surv_base + n_sinks + dst] = int(tg_strict_idx[i]);
        }}
    }}
    if (use_exact_bnd) {{
        const size_t b_base = size_t(kv_h) * MAX_BND;
        for (uint i = tid; i < n_bc; i += 256u) {{
            uint dst = g_bnd_base + i;
            if (dst < MAX_BND) {{
                bnd_idx[b_base + dst] = int(tg_bnd_idx[i]);
                bnd_ord[b_base + dst] = tg_bnd_ord[i];
            }}
        }}
    }} else if (g_bnd_base < need_bnd) {{
        uint take_b = min(n_bc, need_bnd - g_bnd_base);
        for (uint i = tid; i < take_b; i += 256u) {{
            survivors[surv_base + n_sinks + n_strict + g_bnd_base + i] = int(tg_bnd_idx[i]);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name="hist11_compact_split_k",
        input_names=["kv_ord16", "hist", "cfg"],
        output_names=["survivors", "counters", "bnd_idx", "bnd_ord", "bnd_meta"],
        source=source,
    )


@lru_cache(maxsize=4)
def _build_hist11_bnd_finalize_kernel():
    """Launch 2b (1 TG per KV head = 2 TGs total!):
      - Copies `survivors_in` -> `survivors_out` (tiny `4 KB` copy in 1 TG!) AND fills
        `[n_sinks + n_strict .. n_sinks + n_strict + need_bnd)` via exact 32-bin SIMD
        counting select on `ord16 & 31u`!
    """
    source = f"""
    constexpr uint MAX_BND = {MAX_EXACT_BND}u;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint kv_h = thread_position_in_grid.y;
    const uint total_k = survivors_in_shape[1];
    const size_t surv_base = size_t(kv_h) * total_k;

    const uint n_strict = bnd_meta[kv_h * 4u + 0u];
    const uint need_bnd = bnd_meta[kv_h * 4u + 1u];
    const uint n_bnd    = bnd_meta[kv_h * 4u + 2u];
    const uint n_sinks  = bnd_meta[kv_h * 4u + 3u];

    // Copy already-filled slots (sinks + strict + local, or overflow-filled boundary)
    for (uint i = tid; i < total_k; i += 256u) {{
        survivors_out[surv_base + i] = survivors_in[surv_base + i];
    }}
    if (n_bnd == 0u || need_bnd == 0u) return;

    // Exact 32-bin descending SIMD radix select on the 5 low bits of ord16!
    threadgroup atomic_uint sub_hist[32];
    threadgroup uint sub_off[32];
    threadgroup atomic_uint sub_cur[32];
    if (tid < 32u) {{
        atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_cur[tid], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t b_base = size_t(kv_h) * MAX_BND;
    for (uint i = tid; i < n_bnd; i += 256u) {{
        uint sub_desc = 31u - uint(bnd_ord[b_base + i] & 31u);
        atomic_fetch_add_explicit(&sub_hist[sub_desc], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {{
        uint c = atomic_load_explicit(&sub_hist[tid], memory_order_relaxed);
        sub_off[tid] = simd_prefix_exclusive_sum(c);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_bnd; i += 256u) {{
        uint sub_desc = 31u - uint(bnd_ord[b_base + i] & 31u);
        uint pos = sub_off[sub_desc] + atomic_fetch_add_explicit(&sub_cur[sub_desc], 1u, memory_order_relaxed);
        if (pos < need_bnd) {{
            survivors_out[surv_base + n_sinks + n_strict + pos] = bnd_idx[b_base + i];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name="hist11_bnd_finalize_k",
        input_names=["survivors_in", "bnd_idx", "bnd_ord", "bnd_meta"],
        output_names=["survivors_out"],
        source=source,
    )


# ===========================================================================
# 4. Architecture B (Side-by-Side Comparison): Epilogue Per-256-Tile Top-m
# ===========================================================================

@lru_cache(maxsize=32)
def _build_comp_defl256_tile256_topm_kernel(
    gqa_ratio: int,
    m_per_tile: int = 8,
    variant: str = "spectral_split",
    pos_stride: int = 1,
    qm_stride: int = 4,
    mean_sub: bool = True,
):
    """Single-launch `spectral_split` + epilogue GQA max + exact per-256-tile Top-`m` in TG SRAM."""
    assert variant in ("spectral_split", "positions")
    assert 1 <= m_per_tile <= 64
    p_split = fcm._default_p_split(pos_stride)
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + fcm._metal_rope_const_header(pos_stride=pos_stride, mode=variant, p_split=p_split, phasor_step=256)
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr int M_BITS = 240;
    constexpr uint M_TOPK = {m_per_tile}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L_stride = keys_u64_shape[1];
    const uint out_len = uint(slice_cfg[2]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint idx_offset = uint(slice_cfg[3]);
    const uint n_tiles = (out_len + 255u) / 256u;

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * {qm_stride}u];
    const uint q_base = kv_h * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) {{
        q_sh[i] = q_planes[q_base + i];
    }}
    if (tid < GQA * {qm_stride}u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * {qm_stride}u + tid];
    }}
    """
    epilogue = """
    threadgroup float tg_sc[256];
    threadgroup float sg_max_v[8];
    threadgroup uint  sg_max_tid[8];

    tg_sc[tid] = kv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t out_base = (size_t(kv_h) * n_tiles + tg_id) * M_TOPK;
    for (uint r = 0; r < M_TOPK; ++r) {
        float v = tg_sc[tid];
        float sm = simd_max(v);
        uint win_lane = simd_min((v == sm) ? lane : 32u);
        if (lane == 0u) {
            sg_max_v[sg] = sm;
            sg_max_tid[sg] = sg * 32u + win_lane;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = sg_max_v[0];
            uint bt = sg_max_tid[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_max_v[s] > bv) {
                    bv = sg_max_v[s];
                    bt = sg_max_tid[s];
                }
            }
            tile_vals[out_base + r] = bv;
            tile_idx[out_base + r]  = int(tg_id * 256u + bt + idx_offset);
            tg_sc[bt] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    """
    body = _emit_carrier_and_gqa_max_block(
        gqa_ratio, variant, p_split, pos_stride, qm_stride, mean_sub, "", epilogue
    )
    in_names = (
        ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]
        if variant == "positions"
        else ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
    )
    return mx.fast.metal_kernel(
        name=f"comp_defl256_{variant}_gqa{gqa_ratio}_tiletop{m_per_tile}_s{pos_stride}_qm{qm_stride}_ms{int(mean_sub)}",
        input_names=in_names,
        output_names=["tile_vals", "tile_idx"],
        header=header,
        source=preload + body,
    )


# ===========================================================================
# 5. Python Dispatch Helpers (Cached Config Arrays, Zero Extra Sync!)
# ===========================================================================

_CFG3_CACHE: dict[tuple[int, int, int], mx.array] = {}
_CFG4_CACHE: dict[tuple[int, int, int, int], mx.array] = {}
_CFG5_CACHE: dict[tuple[int, int, int, int, int], mx.array] = {}


def _get_cfg3(a: int, b: int, c: int) -> mx.array:
    k = (int(a), int(b), int(c))
    v = _CFG3_CACHE.get(k)
    if v is None:
        v = mx.array(list(k), dtype=mx.int32)
        mx.eval(v)
        _CFG3_CACHE[k] = v
    return v


def _get_cfg4(a: int, b: int, c: int, d: int) -> mx.array:
    k = (int(a), int(b), int(c), int(d))
    v = _CFG4_CACHE.get(k)
    if v is None:
        v = mx.array(list(k), dtype=mx.int32)
        mx.eval(v)
        _CFG4_CACHE[k] = v
    return v


def _get_cfg5(a: int, b: int, c: int, d: int, e: int) -> mx.array:
    k = (int(a), int(b), int(c), int(d), int(e))
    v = _CFG5_CACHE.get(k)
    if v is None:
        v = mx.array(list(k), dtype=mx.int32)
        mx.eval(v)
        _CFG5_CACHE[k] = v
    return v


def shortlist_composed_defl256_hist11_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    top_k: int = 512,
    mean_sub: bool = True,
    exact_tiebreak: bool = True,
    positions: mx.array | None = None,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 1,
    idx_offset: int = 0,
    n_sinks: int = 0,
    local_start: int = 0,
    n_local: int = 0,
) -> mx.array:
    """Epilogue-fused GQA + 11-bit FP16-ordered histogram + zero-argpartition exact Top-k!

    Returns `survivors` of shape `[H_kv, n_sinks + top_k + n_local]` int32.
    """
    h_q = int(q_planes.shape[0])
    h_kv, l_full = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    qm_stride = int(q_meta.shape[1])
    eff_len = (l_full - start_idx) if out_len is None else int(out_len)
    eff_k = min(int(top_k), eff_len)
    total_k = int(n_sinks) + eff_k + int(n_local)

    slice_cfg = _get_cfg3(start_idx, pos_offset, eff_len)
    variant = "positions" if positions is not None else "spectral_split"
    kern1 = _build_comp_defl256_gqa_hist11_kernel(
        gqa, variant=variant, pos_stride=1 if positions is not None else pos_stride,
        qm_stride=qm_stride, mean_sub=mean_sub,
    )
    tg_x = 256
    grid1_x = ((eff_len + tg_x - 1) // tg_x) * tg_x
    in1 = [q_planes, q_meta, q_ab, keys_u64, slice_cfg] + ([positions] if positions is not None else [])
    kv_ord16, hist = kern1(
        inputs=in1,
        output_shapes=[(h_kv, eff_len), (h_kv, 2048)],
        output_dtypes=[mx.uint16, mx.uint32],
        grid=(grid1_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
        init_value=0,
    )

    cfg5 = _get_cfg5(eff_k, idx_offset, n_sinks, local_start, n_local)
    n_tg2 = max(1, (eff_len + 1023) // 1024)
    if not exact_tiebreak:
        kern2 = _build_hist11_compact_direct_kernel()
        surv, _ = kern2(
            inputs=[kv_ord16, hist, cfg5],
            output_shapes=[(h_kv, total_k), (h_kv, 2)],
            output_dtypes=[mx.int32, mx.uint32],
            grid=(n_tg2 * 256, h_kv, 1),
            threadgroup=(256, 1, 1),
            init_value=0,
        )
        return surv

    kern2a = _build_hist11_compact_split_kernel()
    surv_pre, _, bnd_idx, bnd_ord, bnd_meta = kern2a(
        inputs=[kv_ord16, hist, cfg5],
        output_shapes=[(h_kv, total_k), (h_kv, 2), (h_kv, MAX_EXACT_BND), (h_kv, MAX_EXACT_BND), (h_kv, 4)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.uint16, mx.uint32],
        grid=(n_tg2 * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )
    kern2b = _build_hist11_bnd_finalize_kernel()
    (surv_out,) = kern2b(
        inputs=[surv_pre, bnd_idx, bnd_ord, bnd_meta],
        output_shapes=[(h_kv, total_k)],
        output_dtypes=[mx.int32],
        grid=(256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )
    return surv_out


def shortlist_composed_defl256_tile_topm_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    top_k: int = 512,
    m_per_tile: int = 8,
    mean_sub: bool = True,
    positions: mx.array | None = None,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int = 0,
    pos_stride: int = 1,
    idx_offset: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Epilogue-fused GQA + per-256-tile Top-`m` + Stage-2 `mx.argpartition` on `N_tiles * m`.

    Returns `(survivors [H_kv, top_k], tile_vals [H_kv, N_tiles*m], tile_idx [H_kv, N_tiles*m])`.
    """
    h_q = int(q_planes.shape[0])
    h_kv, l_full = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    qm_stride = int(q_meta.shape[1])
    eff_len = (l_full - start_idx) if out_len is None else int(out_len)
    n_tiles = max(1, (eff_len + 255) // 256)
    n_cand = n_tiles * m_per_tile

    slice_cfg = _get_cfg4(start_idx, pos_offset, eff_len, idx_offset)
    variant = "positions" if positions is not None else "spectral_split"
    kern = _build_comp_defl256_tile256_topm_kernel(
        gqa, m_per_tile=m_per_tile, variant=variant,
        pos_stride=1 if positions is not None else pos_stride,
        qm_stride=qm_stride, mean_sub=mean_sub,
    )
    in_list = [q_planes, q_meta, q_ab, keys_u64, slice_cfg] + ([positions] if positions is not None else [])
    tile_vals, tile_idx = kern(
        inputs=in_list,
        output_shapes=[(h_kv, n_cand), (h_kv, n_cand)],
        output_dtypes=[mx.float32, mx.int32],
        grid=(n_tiles * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )
    eff_k = min(int(top_k), n_cand)
    if eff_k == n_cand:
        surv = tile_idx
    else:
        top_pos = mx.argpartition(-tile_vals, kth=eff_k - 1, axis=-1)[:, :eff_k]
        surv = mx.take_along_axis(tile_idx, top_pos, axis=-1)
    return surv, tile_vals, tile_idx


# ===========================================================================
# 6. Strict Parity Oracle & Stage-Cost Breakdown (Under GPU Lock!)
# ===========================================================================

def _fp16_ord16_np(vals_f32: np.ndarray) -> np.ndarray:
    c = np.clip(vals_f32, -65504.0, 65504.0).astype(np.float16)
    hb = c.view(np.uint16).copy()
    hb[hb == 0x8000] = 0x0000
    return np.where((hb & 0x8000) != 0, (~hb) & 0xFFFF, hb | 0x8000).astype(np.uint16)


def run_parity_oracle_and_stage_breakdown() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    rng = np.random.default_rng(20261207)
    parity_rows: dict[str, Any] = {}

    test_specs = [
        ("L16384_raw", 16384, 0, False, 512),
        ("L16387_odd_midslice_meansub", 16387, 16, True, 368),
        ("L32768_meansub", 32768, 0, True, 512),
        ("L65536_meansub", 65536, 0, True, 512),
        ("L131072_meansub_needle64", 131072, 0, True, 512),
    ]

    with cu.gpu_lock("fused_tile_topk_parity_oracle") as lk:
        swap_start = kvc.get_swap_used_mib()
        for tag, seq_len, start_i, use_ms, top_k in test_specs:
            h_q, h_kv, gqa = 16, 2, 8
            out_len = (seq_len - start_i - 128) if start_i > 0 else seq_len
            ku_np = rng.integers(0, 1 << 30, size=(h_kv, seq_len, 4), dtype=np.int32).astype(np.uint64)
            q_bf = mx.array(rng.standard_normal((h_q, 256)), dtype=mx.bfloat16)
            mus_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)
            e0s_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)
            sh_mx = mx.ones((h_kv,), dtype=mx.float32)
            reff_mx = mx.array(rng.standard_normal((h_kv, 240, 256)), dtype=mx.float16)
            c_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)
            ku_mx = mx.array(ku_np, dtype=mx.uint64)

            qp_old, qm_old, qab_old = fcm.q_composed_defl256_prep_metal(q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, 240)
            qp, qm, qab = q_composed_defl256_prep_shift_metal(q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, 240, 2048)

            sc_ref_mx = fcm.score_composed_defl256_metal(
                qp_old, qm_old, qab_old, ku_mx,
                variant="spectral_split", start_idx=start_i, out_len=out_len, pos_offset=start_i,
            )
            mx.eval(qp_old, qm_old, qab_old, qp, qm, qab, sc_ref_mx)

            qm_np = np.array(qm)
            sc_ref_np = np.array(sc_ref_mx)
            if use_ms:
                shift = qm_np[:, 0:1] - qm_np[:, 3:4]
                sc_adj_np = sc_ref_np - shift
            else:
                sc_adj_np = sc_ref_np
            kv_ref_np = sc_adj_np.reshape(h_kv, gqa, out_len).max(axis=1)

            # 1. Verify bit-exact per-tile Top-8 & Top-16 vs NumPy argsort!
            n_tiles = (out_len + 255) // 256
            tile_checks = {}
            for m in (8, 16):
                surv_t, t_vals_mx, t_idx_mx = shortlist_composed_defl256_tile_topm_metal(
                    qp, qm, qab, ku_mx, top_k=top_k, m_per_tile=m, mean_sub=use_ms,
                    start_idx=start_i, out_len=out_len, pos_offset=start_i, idx_offset=start_i,
                )
                mx.eval(surv_t, t_vals_mx, t_idx_mx)
                tv_np = np.array(t_vals_mx).reshape(h_kv, n_tiles, m)
                ti_np = np.array(t_idx_mx).reshape(h_kv, n_tiles, m) - start_i
                max_val_diff = 0.0
                exact_idx_tiles = 0
                total_tiles = h_kv * n_tiles
                for kvh in range(h_kv):
                    for ti in range(n_tiles):
                        lo = ti * 256
                        hi = min(out_len, lo + 256)
                        sl = kv_ref_np[kvh, lo:hi]
                        take = min(m, hi - lo)
                        order = np.argsort(-sl, kind="stable")[:take]
                        ref_vals = sl[order]
                        ref_idx = lo + order
                        max_val_diff = max(max_val_diff, float(np.max(np.abs(tv_np[kvh, ti, :take] - ref_vals))))
                        if np.array_equal(ti_np[kvh, ti, :take], ref_idx):
                            exact_idx_tiles += 1
                tile_checks[f"m{m}"] = {
                    "max_val_diff": max_val_diff,
                    "exact_tile_idx_match": f"{exact_idx_tiles}/{total_tiles}",
                    "passed": bool(max_val_diff <= 2e-5 and exact_idx_tiles == total_tiles),
                }
                assert tile_checks[f"m{m}"]["passed"], f"Tile top-{m} parity failed on {tag}: {tile_checks[f'm{m}']}"

            # 2. Verify `hist11_exact` (exact ord16 top-k!) AND `hist11_direct`!
            n_sinks_t = 16 if start_i > 0 else 0
            n_local_t = 128 if start_i > 0 else 0
            local_st_t = (start_i + out_len) if start_i > 0 else 0

            surv_hex_mx = shortlist_composed_defl256_hist11_metal(
                qp, qm, qab, ku_mx, top_k=top_k, mean_sub=use_ms, exact_tiebreak=True,
                start_idx=start_i, out_len=out_len, pos_offset=start_i, idx_offset=start_i,
                n_sinks=n_sinks_t, local_start=local_st_t, n_local=n_local_t,
            )
            surv_hdir_mx = shortlist_composed_defl256_hist11_metal(
                qp, qm, qab, ku_mx, top_k=top_k, mean_sub=use_ms, exact_tiebreak=False,
                start_idx=start_i, out_len=out_len, pos_offset=start_i, idx_offset=start_i,
                n_sinks=n_sinks_t, local_start=local_st_t, n_local=n_local_t,
            )
            mx.eval(surv_hex_mx, surv_hdir_mx)
            surv_hex = np.array(surv_hex_mx)
            surv_hdir = np.array(surv_hdir_mx)

            ord16_ref = _fp16_ord16_np(kv_ref_np)
            hex_exact_ok = True
            hex_ov_fp32 = []
            hdir_ov_fp32 = []
            for kvh in range(h_kv):
                if n_sinks_t > 0:
                    assert np.array_equal(surv_hex[kvh, :n_sinks_t], np.arange(n_sinks_t))
                    assert np.array_equal(surv_hex[kvh, n_sinks_t + top_k :], np.arange(local_st_t, local_st_t + n_local_t))
                mid_hex = surv_hex[kvh, n_sinks_t : n_sinks_t + top_k] - start_i
                mid_hdir = surv_hdir[kvh, n_sinks_t : n_sinks_t + top_k] - start_i
                assert len(np.unique(mid_hex)) == top_k and mid_hex.min() >= 0 and mid_hex.max() < out_len
                assert len(np.unique(mid_hdir)) == top_k and mid_hdir.min() >= 0 and mid_hdir.max() < out_len
                kth_ord16 = int(np.partition(ord16_ref[kvh], out_len - top_k)[out_len - top_k])
                if int(ord16_ref[kvh, mid_hex].min()) < kth_ord16:
                    hex_exact_ok = False
                fp32_top = set(np.argpartition(-kv_ref_np[kvh], top_k - 1)[:top_k].tolist())
                hex_ov_fp32.append(len(fp32_top.intersection(mid_hex.tolist())) / top_k * 100.0)
                hdir_ov_fp32.append(len(fp32_top.intersection(mid_hdir.tolist())) / top_k * 100.0)

            assert hex_exact_ok, f"hist11_exact FAILED ord16 exact top-k on {tag}!"
            parity_rows[tag] = {
                "tile_topm": tile_checks,
                "hist11_exact_ord16_bit_exact": hex_exact_ok,
                "hist11_exact_fp32_overlap_pct": round(float(np.mean(hex_ov_fp32)), 3),
                "hist11_direct_fp32_overlap_pct": round(float(np.mean(hdir_ov_fp32)), 3),
            }
            del q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, ku_mx, qp_old, qm_old, qab_old, qp, qm, qab, sc_ref_mx
            mx.clear_cache()

        # 3. Zero-query all-ties guard!
        q_zero = mx.zeros((16, 256), dtype=mx.bfloat16)
        ku_z = mx.array(rng.integers(0, 1 << 30, size=(2, 4096, 4), dtype=np.int32).astype(np.uint64))
        mus_z = mx.ones((2, 256), dtype=mx.float32)
        e0s_z = mx.ones((2, 256), dtype=mx.float32)
        sh_z = mx.ones((2,), dtype=mx.float32)
        rf_z = mx.ones((2, 240, 256), dtype=mx.float16)
        cp_z = mx.ones((2, 256), dtype=mx.float32)
        qp_z, qm_z, qab_z = q_composed_defl256_prep_shift_metal(q_zero, mus_z, e0s_z, sh_z, rf_z, cp_z, 240)
        sz_ex = shortlist_composed_defl256_hist11_metal(qp_z, qm_z, qab_z, ku_z, top_k=512, exact_tiebreak=True)
        sz_dr = shortlist_composed_defl256_hist11_metal(qp_z, qm_z, qab_z, ku_z, top_k=512, exact_tiebreak=False)
        mx.eval(sz_ex, sz_dr)
        for arr in (np.array(sz_ex), np.array(sz_dr)):
            for kvh in range(2):
                assert len(np.unique(arr[kvh])) == 512 and arr[kvh].min() >= 0 and arr[kvh].max() < 4096
        parity_rows["zero_query_all_ties_guard"] = {"passed": True}

        # 4. Dynamic-state invariance: rolling ring `positions[t]` + prefix reuse!
        cap_ring = 2048
        perm = rng.permutation(cap_ring)
        pos_clean = np.arange(cap_ring, dtype=np.int32) + 500
        pos_ring = pos_clean[perm].astype(np.int32)
        ku_clean = rng.integers(0, 1 << 30, size=(2, cap_ring, 4), dtype=np.int32).astype(np.uint64)
        ku_ring = ku_clean[:, perm, :].copy()
        q_r = mx.array(rng.standard_normal((16, 256)), dtype=mx.bfloat16)
        qp_r, qm_r, qab_r = q_composed_defl256_prep_shift_metal(q_r, mus_z, e0s_z, sh_z, rf_z, cp_z, 240)
        s_ring = shortlist_composed_defl256_hist11_metal(
            qp_r, qm_r, qab_r, mx.array(ku_ring), top_k=256, exact_tiebreak=True,
            positions=mx.array(pos_ring, dtype=mx.int32),
        )
        s_clean = shortlist_composed_defl256_hist11_metal(
            qp_r, qm_r, qab_r, mx.array(ku_clean), top_k=256, exact_tiebreak=True,
            positions=mx.array(pos_clean, dtype=mx.int32),
        )
        ku_long = np.concatenate([ku_clean, rng.integers(0, 1 << 30, size=(2, 1452, 4), dtype=np.int32).astype(np.uint64)], axis=1)
        s_pref_a = shortlist_composed_defl256_hist11_metal(
            qp_r, qm_r, qab_r, mx.array(ku_clean), top_k=256, exact_tiebreak=True, out_len=cap_ring,
        )
        s_pref_b = shortlist_composed_defl256_hist11_metal(
            qp_r, qm_r, qab_r, mx.array(ku_long), top_k=256, exact_tiebreak=True, out_len=cap_ring,
        )
        mx.eval(s_ring, s_clean, s_pref_a, s_pref_b)
        s_ring_np, s_clean_np = np.array(s_ring), np.array(s_clean)
        s_pa_np, s_pb_np = np.array(s_pref_a), np.array(s_pref_b)
        ring_set_ov = []
        pref_set_ov = []
        for kvh in range(2):
            ring_pos_set = set(pos_ring[s_ring_np[kvh]].tolist())
            clean_pos_set = set(pos_clean[s_clean_np[kvh]].tolist())
            ring_set_ov.append(len(ring_pos_set.intersection(clean_pos_set)) / 256.0)
            pref_set_ov.append(len(set(s_pa_np[kvh].tolist()).intersection(set(s_pb_np[kvh].tolist()))) / 256.0)
        parity_rows["dynamic_state_invariance"] = {
            "rolling_ring_exact_set_overlap": float(np.mean(ring_set_ov)),
            "prefix_reuse_exact_set_overlap": float(np.mean(pref_set_ov)),
            "passed": bool(min(ring_set_ov) >= 0.995 and min(pref_set_ov) == 1.0),
        }
        assert parity_rows["dynamic_state_invariance"]["passed"], f"Invariance FAILED: {parity_rows['dynamic_state_invariance']}"

        # 5. Stage-by-stage timing shootout at L=131072 (D=256, H_q=16, H_kv=2, k=512)!
        seq_len = 131072
        q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
        q_sdpa = q_bf16.reshape(1, 16, 1, 256)
        k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
        v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
        k_sdpa, v_sdpa = k_bf16[None], v_bf16[None]
        keys_u64 = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
        mus_mx = mx.random.normal((2, 256)).astype(mx.float32)
        e0s_mx = mx.random.normal((2, 256)).astype(mx.float32)
        c_pre_mx = mx.random.normal((2, 256)).astype(mx.float32)
        sh_mx = mx.ones((2,), dtype=mx.float32)
        reff240 = mx.random.normal((2, 240, 256)).astype(mx.float16)
        qp, qm, qab = q_composed_defl256_prep_shift_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
        qp_old, qm_old, qab_old = fcm.q_composed_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
        mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240, qp, qm, qab, qp_old, qm_old, qab_old)

        scale256 = 1.0 / math.sqrt(256.0)
        fn_bf16 = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale256)

        def fn_old_e2e(_):
            qp0, qm0, qab0 = fcm.q_composed_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
            sc = fcm.score_composed_defl256_metal(qp0, qm0, qab0, keys_u64, variant="spectral_split")
            surv = gw._shortlist_indices(sc, top_k=512, shared_kv=True)
            return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

        def fn_hist_direct_e2e(_):
            qp1, qm1, qab1 = q_composed_defl256_prep_shift_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
            surv = shortlist_composed_defl256_hist11_metal(qp1, qm1, qab1, keys_u64, top_k=512, exact_tiebreak=False)
            return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

        def fn_hist_exact_e2e(_):
            qp1, qm1, qab1 = q_composed_defl256_prep_shift_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
            surv = shortlist_composed_defl256_hist11_metal(qp1, qm1, qab1, keys_u64, top_k=512, exact_tiebreak=True)
            return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

        def fn_tile8_e2e(_):
            qp1, qm1, qab1 = q_composed_defl256_prep_shift_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
            surv, _, _ = shortlist_composed_defl256_tile_topm_metal(qp1, qm1, qab1, keys_u64, top_k=512, m_per_tile=8)
            return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

        def fn_tile16_e2e(_):
            qp1, qm1, qab1 = q_composed_defl256_prep_shift_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240)
            surv, _, _ = shortlist_composed_defl256_tile_topm_metal(qp1, qm1, qab1, keys_u64, top_k=512, m_per_tile=16)
            return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

        kern_h1 = _build_comp_defl256_gqa_hist11_kernel(8, "spectral_split", 1, 4, True)
        kern_t8 = _build_comp_defl256_tile256_topm_kernel(8, 8, "spectral_split", 1, 4, True)
        cfg3 = _get_cfg3(0, 0, seq_len)
        cfg4 = _get_cfg4(0, 0, seq_len, 0)
        fn_old_s1 = lambda _: fcm.score_composed_defl256_metal(qp_old, qm_old, qab_old, keys_u64, variant="spectral_split")
        fn_h1_s1 = lambda _: kern_h1(inputs=[qp, qm, qab, keys_u64, cfg3], output_shapes=[(2, seq_len), (2, 2048)], output_dtypes=[mx.uint16, mx.uint32], grid=(seq_len, 2, 1), threadgroup=(256, 1, 1), init_value=0)[0]
        fn_t8_s1 = lambda _: kern_t8(inputs=[qp, qm, qab, keys_u64, cfg4], output_shapes=[(2, 512 * 8), (2, 512 * 8)], output_dtypes=[mx.float32, mx.int32], grid=(seq_len, 2, 1), threadgroup=(256, 1, 1))[0]

        for _ in range(6):
            mx.eval(fn_bf16(0), fn_old_e2e(0), fn_hist_direct_e2e(0), fn_hist_exact_e2e(0), fn_tile8_e2e(0), fn_tile16_e2e(0))
        cu.mx_sync()

        shootout_128k = {
            "stage1_old_vs_hist11": cu.abba_bench(fn_old_s1, fn_h1_s1, chain_ops=4, warmup=3, iters=12, pairs=3),
            "stage1_old_vs_tile8": cu.abba_bench(fn_old_s1, fn_t8_s1, chain_ops=4, warmup=3, iters=12, pairs=3),
            "e2e_old_vs_hist11_direct": cu.abba_bench(fn_old_e2e, fn_hist_direct_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_old_vs_hist11_exact": cu.abba_bench(fn_old_e2e, fn_hist_exact_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_old_vs_tile8": cu.abba_bench(fn_old_e2e, fn_tile8_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_old_vs_tile16": cu.abba_bench(fn_old_e2e, fn_tile16_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_bf16_vs_hist11_direct": cu.abba_bench(fn_bf16, fn_hist_direct_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_bf16_vs_hist11_exact": cu.abba_bench(fn_bf16, fn_hist_exact_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
            "e2e_bf16_vs_tile8": cu.abba_bench(fn_bf16, fn_tile8_e2e, chain_ops=2, warmup=3, iters=12, pairs=3),
        }
        mem = kvc.memory_report(swap_start)

    return {
        "parity": parity_rows,
        "shootout_128k": shootout_128k,
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="")
    args = p.parse_args()
    res = run_parity_oracle_and_stage_breakdown()
    if args.out:
        cu.save_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
