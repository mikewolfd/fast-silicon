#!/usr/bin/env python3
"""Experiment 2 (Non-QK-Norm Live Leak-Free E2E): Meta-Llama-3.1-8B-Instruct-4bit (D=128, GQA 4:1).

Runs the exact Leak-Free Split-Prefill RAG protocol (NoLiMa + MQAR at 8K & 16K, 32 cases):
  - Stage 1: Prefill `[Haystack]` in native FP16 and compress middle `[16 .. hay_len - 128)`
    into exact 32 B/key GPU sketches BEFORE `[Question]` enters the model.
  - Stage 2A: Feed `[Question]` (`q_suffix`) in ONE batched forward pass across all 32 layers
    using batched GPU 1-bit sketch shortlisting + batched zero-copy 4D D=128 FlashDecoding
    (`16` sinks + `k_mid` shortlisted middle keys + strictly causal local window).
  - Stage 2B: Greedy decode (`temperature=0.0`) using native single-token Track 1 Metal
    1-bit sketch scorers + zero-copy 4D D=128 Split-K FlashDecoding.
  - Negative control `zero_mid_control` (`k_mid=0`) verifies 0.0% haystack leakage.
  - Paired ABBA live decode `tok/s` benchmark at 8K & 16K (native dense SDPA vs
    `KeySketchDeflated32B`, `RB2-112`, and `Composed Carrier+Defl128`).
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402
import exp1_llama31_8b as e1  # noqa: E402
import exp2_live_e2e as e2_old  # noqa: E402
import exp2_live_leakfree as e2_lf  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import phase2_baselines as p2  # noqa: E402

from fast_qwen4.rung2_eval import (  # noqa: E402
    evaluate_gdn_retention,
    score_qwen4_gdn_suite,
)

HEAD_DIM = 128
N_SINKS = 16
N_LOCAL = 128


# ---------------------------------------------------------------------------
# 1. Zero-Copy 4D D=128 Sparse Gather SDPA Metal Kernels (Decode t=1 & Q-Batch)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_4d_ht_d128_kernel(gqa_ratio: int, num_splits: int = 4):
    """Zero-copy 4D Split-K FlashDecoding for [1, H_kv, cap, 128] KV banks (t=1 decode)."""
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_h = (survivors_shape[0] == Q_shape[0]) ? q_h : kv_h;

    const uint ALLOC = K_shape[2];
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 4u;

    float q_reg[4];
    const uint q_base = q_h * 128u + d0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;
    const size_t kv_head_base = size_t(kv_h) * size_t(ALLOC) * 128u;

    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const uint tok = uint(survivors[surv_base + j]);
        const size_t tok_base = kv_head_base + size_t(tok) * 128u + d0;

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = metal::exp(m_val - m_new);
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 128];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {{
        sh_o[sg * 128u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = sh_m[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) m_all = metal::max(m_all, sh_m[s]);

        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 128u + d0;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 128u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_sdpa_4d_ht_d128_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_ht_d128_metal(
    q_2d: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    survivors_i32: mx.array,
    num_splits: int = 4,
) -> mx.array:
    h_q = int(q_2d.shape[0])
    h_kv = int(k_4d.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_ht_d128_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_2d, k_4d, v_4d, survivors_i32],
        output_shapes=[(h_q, num_splits, HEAD_DIM), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    m_max = mx.max(m_part, axis=-1, keepdims=True)
    w = mx.where(l_part > 0.0, mx.exp(m_part - m_max), mx.zeros_like(m_part))
    l_tot = mx.sum(l_part * w, axis=-1, keepdims=True)
    o_tot = mx.sum(o_part * w[..., None], axis=1) / mx.maximum(l_tot, mx.array(1e-12, dtype=mx.float32))
    return o_tot.astype(q_2d.dtype)


@lru_cache(maxsize=4)
def _build_sparse_gather_sdpa_4d_ht_d128_qbatch_kernel(gqa_ratio: int):
    """Single-launch batched Stage-2A FlashAttention for Q[T_q, H_q, 128] over:
       [0..n_sinks-1] U top_mid[j, q_h, 0..k_mid-1] U [hay_mid_end .. start_pos + j]."""
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint j_tok = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint H_Q = Q_shape[1];
    const uint ALLOC = K_shape[2];

    const uint n_sinks = uint(meta[0]);
    const uint hay_mid_end = uint(meta[1]);
    const uint start_pos = uint(meta[2]);
    const uint k_mid = uint(meta[3]);
    const uint top_mid_stride = top_mid_shape[2];

    const uint cur_end = start_pos + j_tok + 1u;
    const uint n_local = cur_end - hay_mid_end;
    const uint total_surv = n_sinks + k_mid + n_local;
    const uint d0 = lane * 4u;

    float q_reg[4];
    const size_t q_base = (size_t(j_tok) * H_Q + q_h) * 128u + d0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) q_reg[i] = float(Q[q_base + i]);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const size_t kv_head_base = size_t(kv_h) * size_t(ALLOC) * 128u;
    const size_t mid_base = (size_t(j_tok) * H_Q + q_h) * top_mid_stride;

    for (uint idx = sg; idx < total_surv; idx += 8u) {{
        uint tok;
        if (idx < n_sinks) {{
            tok = idx;
        }} else if (idx < n_sinks + k_mid) {{
            tok = uint(top_mid[mid_base + (idx - n_sinks)]);
        }} else {{
            tok = hay_mid_end + (idx - n_sinks - k_mid);
        }}
        const size_t tok_base = kv_head_base + size_t(tok) * 128u + d0;

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = metal::exp(m_val - m_new);
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 128];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {{
        sh_o[sg * 128u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = sh_m[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) m_all = metal::max(m_all, sh_m[s]);

        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const float inv_l = 1.0f / metal::max(l_all, 1e-12f);
        const size_t o_base = (size_t(j_tok) * H_Q + q_h) * 128u + d0;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 128u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc * inv_l;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_sdpa_4d_ht_d128_qbatch_gqa{gqa_ratio}",
        input_names=["Q", "K", "V", "top_mid", "meta"],
        output_names=["o_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_ht_d128_qbatch_metal(
    q_3d: mx.array,       # (T_q, H_q, 128)
    k_4d: mx.array,       # (1, H_kv, cap, 128)
    v_4d: mx.array,       # (1, H_kv, cap, 128)
    top_mid_3d: mx.array, # (T_q, H_q, max(k_mid, 1)) int32
    *,
    n_sinks: int,
    hay_mid_end: int,
    start_pos: int,
    k_mid: int,
) -> mx.array:
    t_q, h_q, _ = q_3d.shape
    h_kv = int(k_4d.shape[1])
    gqa = h_q // h_kv
    meta = mx.array([n_sinks, hay_mid_end, start_pos, k_mid], dtype=mx.int32)
    kern = _build_sparse_gather_sdpa_4d_ht_d128_qbatch_kernel(gqa)
    (out_f32,) = kern(
        inputs=[q_3d, k_4d, v_4d, top_mid_3d, meta],
        output_shapes=[(t_q, h_q, HEAD_DIM)],
        output_dtypes=[mx.float32],
        grid=(32, 8 * t_q, h_q),
        threadgroup=(32, 8, 1),
    )
    return out_f32.astype(q_3d.dtype)


# ---------------------------------------------------------------------------
# 2. GPU Query Prep & Batched Scoring Kernels for D=128 Codecs
#    (Defl128, RB2-112, 256-bit GW — both single-token t=1 and Q-batch T_q!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _build_q_rb2_112_prep_batch_kernel(gqa_ratio: int):
    """GPU query prep for RB2-112-FP16-Q4 on Q[T_q, H_q, 128] (works for T_q=1 too!)."""
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {cu.LAM0:.10f}f;
constant constexpr float MU1  = {cu.MU1:.10f}f;
constant constexpr float INV_SQRT_128 = {1.0 / math.sqrt(128.0):.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint q_h = threadgroup_position_in_grid.y;
    const uint b_idx = threadgroup_position_in_grid.z;
    const uint H_Q = Q_shape[1];
    const uint kv_h = q_h / GQA;
    const size_t q_slot = size_t(b_idx) * H_Q + q_h;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    q_sh[tid] = float(Q[q_slot * 128u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_mu = simd_sum(q_sh[tid] * float(mus[kv_h * 128u + tid]));
    threadgroup float sg_mu[4];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0u) sg_mu[sg] = p_mu;

    // rq[tid] = dot(R_haar[kv_h, tid, :], q_sh)
    const size_t r_off = (size_t(kv_h) * 128u + tid) * 128u;
    const device half* r_row = r_haar_f16 + r_off;
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128u; j += 4u) {{
        acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
        acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
        acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
        acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
    }}
    float rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[4];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float qmax = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_128;
        int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
        k_idx = uint(clamp(ki, 0, 15));
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_slot * 2u + 0u] = q_mu;
        q_meta[q_slot * 2u + 1u] = q_scale;
    }}
    if (tid < 4u) {{
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) {{
            q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
            q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        }}
        q_planes[q_slot * 12u + tid]      = q_lo;
        q_planes[q_slot * 12u + 4u + tid] = q_hi;
        q_planes[q_slot * 12u + 8u + tid] = q_hi & MASK48;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"q_rb2_112_prep_batch_gqa{gqa_ratio}",
        input_names=["Q", "mus", "r_haar_f16"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_rb2_112_prep_metal(q_in: mx.array, mus_f32: mx.array, r_haar_f16: mx.array) -> tuple[mx.array, mx.array]:
    """Supports both 2D (H_q, 128) and 3D (T_q, H_q, 128)."""
    is_2d = (q_in.ndim == 2)
    q_3d = q_in[None, :, :] if is_2d else q_in
    t_q, h_q, _ = q_3d.shape
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_rb2_112_prep_batch_kernel(gqa)
    qp, qm = kern(
        inputs=[q_3d, mus_f32, r_haar_f16],
        output_shapes=[(t_q, h_q, 12), (t_q, h_q, 2)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(128, h_q, t_q),
        threadgroup=(128, 1, 1),
    )
    if is_2d:
        return qp[0], qm[0]
    return qp, qm


@lru_cache(maxsize=4)
def _build_q_defl128_prep_batch_kernel(gqa_ratio: int):
    """Batched GPU query prep for KeySketchDeflated32B on Q[T_q, H_q, 128]."""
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
    const uint tid = thread_position_in_threadgroup.x;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint b_idx = threadgroup_position_in_grid.z;
    const uint H_Q = Q_shape[1];
    const uint kv_h = q_h / GQA;
    const size_t q_slot = size_t(b_idx) * H_Q + q_h;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    q_sh[tid] = float(Q[q_slot * 128u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_mu = simd_sum(q_sh[tid] * float(mus[kv_h * 128u + tid]));
    float p_e0 = simd_sum(q_sh[tid] * float(e0s[kv_h * 128u + tid]));
    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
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
        q_meta[q_slot * 3u + 0u] = q_mu;
        q_meta[q_slot * 3u + 1u] = q0;
        q_meta[q_slot * 3u + 2u] = q_scale;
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
        q_planes[q_slot * 12u + tid]      = q_lo;
        q_planes[q_slot * 12u + 4u + tid] = q_hi;
        q_planes[q_slot * 12u + 8u + tid] = q_hi & MASK48;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"q_defl128_prep_batch_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_defl128_prep_batch_metal(
    q_3d: mx.array, mus_f32: mx.array, e0s_f32: mx.array, s_heads_f32: mx.array, r_eff_f16: mx.array
) -> tuple[mx.array, mx.array]:
    t_q, h_q, _ = q_3d.shape
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_defl128_prep_batch_kernel(gqa)
    return kern(
        inputs=[q_3d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(t_q, h_q, 12), (t_q, h_q, 3)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(128, h_q, t_q),
        threadgroup=(128, 1, 1),
    )


@lru_cache(maxsize=4)
def _build_score_defl128_batch_kernel(gqa_ratio: int):
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + f"constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;\n"
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint b_idx = thread_position_in_grid.z;
    const uint L = keys_u64_shape[1];
    const uint H_Q = q_planes_shape[1];

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 3u];
    const size_t q_base_u64 = (size_t(b_idx) * H_Q + kv_h * GQA) * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) {{
        q_sh[i] = q_planes[q_base_u64 + i];
    }}
    if (tid < GQA * 3u) {{
        qm_sh[tid] = q_meta[(size_t(b_idx) * H_Q + kv_h * GQA) * 3u + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= L) return;

    const size_t k_off = (size_t(kv_h) * L + t) * 4u;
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
        float q_mu    = qm_sh[g * 3u + 0u];
        float q0      = qm_sh[g * 3u + 1u];
        float q_scale = qm_sh[g * 3u + 2u];
        const size_t out_off = (size_t(b_idx) * H_Q + kv_h * GQA + g) * L + t;
        scores[out_off] = q_mu + metal::fma(q0, a_j, q_scale * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
    }}
    """
    return mx.fast.metal_kernel(
        name=f"score_defl128_batch_gqa{gqa_ratio}",
        input_names=["q_planes", "q_meta", "keys_u64"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def score_defl128_batch_metal(q_planes: mx.array, q_meta: mx.array, keys_u64: mx.array) -> mx.array:
    t_q, h_q, _ = q_planes.shape
    h_kv, seq_len = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_score_defl128_batch_kernel(gqa)
    (scores,) = kern(
        inputs=[q_planes, q_meta, keys_u64],
        output_shapes=[(t_q, h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, t_q),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


@lru_cache(maxsize=4)
def _build_score_rb2_112_batch_kernel(gqa_ratio: int):
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;
"""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint b_idx = thread_position_in_grid.z;
    const uint L = keys_u64_shape[1];
    const uint H_Q = q_planes_shape[1];

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 2u];
    const size_t q_base_u64 = (size_t(b_idx) * H_Q + kv_h * GQA) * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) {{
        q_sh[i] = q_planes[q_base_u64 + i];
    }}
    if (tid < GQA * 2u) {{
        qm_sh[tid] = q_meta[(size_t(b_idx) * H_Q + kv_h * GQA) * 2u + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= L) return;

    const size_t k_off = (size_t(kv_h) * L + t) * 4u;
    const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
    const ulong s1_hi = k.w & MASK48;
    const ushort w_bits = ushort(k.w >> 48);
    const float w = float(as_type<half>(w_bits));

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
            acc0 += (1 << b) * (128 - 2 * p0);
            acc1 += (1 << b) * (112 - 2 * p1);
        }}
        float q_mu = qm_sh[g * 2u];
        float q_scale = qm_sh[g * 2u + 1u];
        const size_t out_off = (size_t(b_idx) * H_Q + kv_h * GQA + g) * L + t;
        scores[out_off] = q_mu + q_scale * w * metal::fma(LAM_RATIO, float(acc1), float(acc0));
    }}
    """
    return mx.fast.metal_kernel(
        name=f"score_rb2_112_batch_gqa{gqa_ratio}",
        input_names=["q_planes", "q_meta", "keys_u64"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def score_rb2_112_batch_metal(q_planes: mx.array, q_meta: mx.array, keys_u64: mx.array) -> mx.array:
    t_q, h_q, _ = q_planes.shape
    h_kv, seq_len = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_score_rb2_112_batch_kernel(gqa)
    (scores,) = kern(
        inputs=[q_planes, q_meta, keys_u64],
        output_shapes=[(t_q, h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, t_q),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


@lru_cache(maxsize=4)
def _build_gw_1bit_score_batch_kernel(gqa_ratio: int):
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float kPiOver256 = {math.pi / 256.0:.10f}f;
"""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint b_idx = thread_position_in_grid.z;
    const uint L = k_norms_shape[1];
    const uint H_Q = q_bits_shape[1];

    threadgroup uint q_sh[GQA * 8u];
    const size_t qb_base = (size_t(b_idx) * H_Q + kv_h * GQA) * 8u;
    if (tid < GQA * 8u) {{
        q_sh[tid] = q_bits[qb_base + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= L) return;

    const size_t k_off = (size_t(kv_h) * L + t) * 8u;
    const uint4 k0 = *(device const uint4*)(k_bits + k_off);
    const uint4 k1 = *(device const uint4*)(k_bits + k_off + 4u);
    const float kn = float(k_norms[size_t(kv_h) * L + t]);

    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {{
        const uint qb = g * 8u;
        uint h = metal::popcount(q_sh[qb + 0u] ^ k0.x)
               + metal::popcount(q_sh[qb + 1u] ^ k0.y)
               + metal::popcount(q_sh[qb + 2u] ^ k0.z)
               + metal::popcount(q_sh[qb + 3u] ^ k0.w)
               + metal::popcount(q_sh[qb + 4u] ^ k1.x)
               + metal::popcount(q_sh[qb + 5u] ^ k1.y)
               + metal::popcount(q_sh[qb + 6u] ^ k1.z)
               + metal::popcount(q_sh[qb + 7u] ^ k1.w);
        scores[(size_t(b_idx) * H_Q + kv_h * GQA + g) * L + t] = kn * metal::precise::cos(float(h) * kPiOver256);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"gw_1bit_score_batch_gqa{gqa_ratio}",
        input_names=["q_bits", "k_bits", "k_norms"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def gw_1bit_score_batch_metal(q_bits: mx.array, k_bits: mx.array, k_norms: mx.array) -> mx.array:
    t_q, h_q, _ = q_bits.shape
    h_kv, seq_len = int(k_norms.shape[0]), int(k_norms.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_gw_1bit_score_batch_kernel(gqa)
    (scores,) = kern(
        inputs=[q_bits, k_bits, k_norms],
        output_shapes=[(t_q, h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, t_q),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


def pack_sign_bits_u32_mx(x: mx.array) -> mx.array:
    """Pack x >= 0 of shape (..., 256) into (..., 8) uint32 LSB-first on GPU."""
    bits = (x >= 0.0).astype(mx.uint32).reshape(*x.shape[:-1], 8, 32)
    shifts = mx.arange(32, dtype=mx.uint32)
    return mx.sum(bits << shifts, axis=-1).astype(mx.uint32)


def pack_bits_u64_mx(bits_bool: mx.array) -> mx.array:
    """Pack bool array of shape (..., n_bits) (n_bits <= 64) LSB-first into uint64 on GPU."""
    n_bits = int(bits_bool.shape[-1])
    shifts = mx.arange(n_bits, dtype=mx.uint64)
    return mx.sum(bits_bool.astype(mx.uint64) << shifts, axis=-1).astype(mx.uint64)


# ---------------------------------------------------------------------------
# 3. Fast GPU-Accelerated Per-Layer D=128 Sketch Bundle (Bit-Exact!)
# ---------------------------------------------------------------------------

class ModelRandomBasisD128:
    """Pre-generated per-(layer, kv_head) orthonormal Haar & Gaussian bases (drawn once!)."""

    def __init__(self, n_layers: int = 32, h_kv: int = 8, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.gmat_T = []   # per layer: (128, 256) float32 mx.array
        self.r128_np = []  # per layer: (H_kv, 128, 128) float32 np.ndarray
        self.r128_f16 = [] # per layer: (H_kv, 128, 128) float16 mx.array
        self.r127_np = []  # per layer: (H_kv, 127, 127) float32 np.ndarray (for defl_mean)
        self.r127c_np = [] # per layer: (H_kv, 127, 127) float32 np.ndarray (for composed)
        for _ in range(n_layers):
            g = rng.standard_normal((256, 128)).astype(np.float32)
            self.gmat_T.append(mx.array(g.T, dtype=mx.float32))
            r128 = np.stack([cu.sample_haar_orthogonal(128, rng) for _ in range(h_kv)], axis=0).astype(np.float32)
            self.r128_np.append(r128)
            self.r128_f16.append(mx.array(r128, dtype=mx.float16))
            self.r127_np.append(
                np.stack([cu.sample_haar_orthogonal(127, rng) for _ in range(h_kv)], axis=0).astype(np.float32)
            )
            self.r127c_np.append(
                np.stack([cu.sample_haar_orthogonal(127, rng) for _ in range(h_kv)], axis=0).astype(np.float32)
            )
        mx.eval(*self.gmat_T, *self.r128_f16)


def _encode_defl128_layer_gpu(
    k_3d_mx: mx.array,     # (H_kv, L_hay, 128) float32 on GPU
    r127_np: np.ndarray,   # (H_kv, 127, 127) float32
    *,
    mid_lo: int,
    mid_hi: int,
    prefill_len: int,
    custom_e0s_np: np.ndarray | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """GPU-accelerated bit-exact KeySketchDeflated32B encoder over middle slice [mid_lo:mid_hi]."""
    h_kv, hay_len, _ = k_3d_mx.shape
    plen = min(prefill_len, hay_len)

    # Causal prefill statistics (mean & RMS over [:plen])
    mu_mx = mx.mean(k_3d_mx[:, :plen, :], axis=1).astype(mx.float16).astype(mx.float32)  # (H_kv, 128)
    kc_pre_mx = k_3d_mx[:, :plen, :] - mu_mx[:, None, :]
    rms_mx = mx.sqrt(mx.mean(mx.sum(kc_pre_mx * kc_pre_mx, axis=-1), axis=-1))  # (H_kv,)
    mx.eval(mu_mx, rms_mx)

    mu_np = np.array(mu_mx, copy=True)
    rms_np = np.array(rms_mx, copy=True)
    e0s_np = np.empty((h_kv, 128), dtype=np.float32)
    s_heads_np = np.empty((h_kv,), dtype=np.float32)
    r_effs_np = np.empty((h_kv, 127, 128), dtype=np.float32)

    for h in range(h_kv):
        src_v = custom_e0s_np[h] if custom_e0s_np is not None else mu_np[h]
        e0 = kvc.causal_mean_axis_np(src_v)
        e0s_np[h] = e0
        s_heads_np[h] = float(np.float16(max(float(rms_np[h]), 1e-3)))
        p_orth = cu.make_householder_basis(e0)  # (127, 128)
        r_effs_np[h] = (r127_np[h] @ p_orth).astype(np.float32)

    e0s_mx = mx.array(e0s_np, dtype=mx.float32)
    s_heads_mx = mx.array(s_heads_np, dtype=mx.float32)
    r_eff_f32_mx = mx.array(r_effs_np, dtype=mx.float32)
    r_eff_f16_mx = r_eff_f32_mx.astype(mx.float16)

    # Encode ONLY the middle keys [mid_lo:mid_hi] on GPU!
    kc_mid = k_3d_mx[:, mid_lo:mid_hi, :] - mu_mx[:, None, :]  # (H_kv, L_mid, 128)
    a_exact = mx.sum(kc_mid * e0s_mx[:, None, :], axis=-1)      # (H_kv, L_mid)
    y = mx.matmul(kc_mid, mx.swapaxes(r_eff_f32_mx, 1, 2))      # (H_kv, L_mid, 127)

    y_norm = mx.sqrt(mx.sum(y * y, axis=-1))                    # (H_kv, L_mid)
    y_safe = mx.maximum(y_norm, mx.array(1e-8, dtype=mx.float32))
    y_u = y / y_safe[..., None]

    s0_b = y >= 0.0
    s0 = mx.where(s0_b, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))
    mag_b = (mx.abs(y_u) * math.sqrt(127.0)) >= cu.T_LM
    s1_b = mx.logical_xor(s0_b, mx.logical_not(mag_b))
    s1 = mx.where(s1_b, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))

    inv_s127 = 1.0 / math.sqrt(127.0)
    cm_lo = (cu.LAM0 * s0[..., :112] + cu.LAM1 * s1[..., :112]) * inv_s127
    cm_hi = (cu.MU1 * s0[..., 112:]) * inv_s127
    denom = mx.sum(cm_lo * y[..., :112], axis=-1) + mx.sum(cm_hi * y[..., 112:], axis=-1)
    valid = (y_norm > 1e-6) & (denom > 1e-6)
    w_exact = mx.where(valid, (y_norm * y_norm) / mx.maximum(denom, mx.array(1e-8, dtype=mx.float32)), mx.array(0.0, dtype=mx.float32))

    # Zero-norm guard on sign bits
    v_norm = y_norm > 1e-6
    s0_b = mx.where(v_norm[..., None], s0_b, False)
    s1_b = mx.where(v_norm[..., None], s1_b, False)

    # Exact FP8 E4M3 & UFP8 E4M4 encoding via cu LUT encoders (tiny 2x 1D scalars -> CPU < 0.5 ms!)
    a_scaled_mx = a_exact / s_heads_mx[:, None]
    w_scaled_mx = w_exact / s_heads_mx[:, None]
    w0 = pack_bits_u64_mx(s0_b[..., :64])
    w1 = pack_bits_u64_mx(s0_b[..., 64:127])   # bit 63 == 0!
    w2 = pack_bits_u64_mx(s1_b[..., :64])
    w3_lo = pack_bits_u64_mx(s1_b[..., 64:112])
    mx.eval(a_scaled_mx, w_scaled_mx, w0, w1, w2, w3_lo)

    a_u8 = cu.encode_fp8_e4m3_u8(np.array(a_scaled_mx, copy=False)).astype(np.uint64)
    w_u8 = cu.encode_ufp8_e4m4_u8(np.array(w_scaled_mx, copy=False)).astype(np.uint64)
    aw_hi_mx = mx.array((a_u8 << np.uint64(48)) | (w_u8 << np.uint64(56)), dtype=mx.uint64)
    w3 = mx.bitwise_or(w3_lo, aw_hi_mx)
    keys_u64_mx = mx.stack([w0, w1, w2, w3], axis=-1)  # (H_kv, L_mid, 4) uint64
    return keys_u64_mx, mu_mx, e0s_mx, s_heads_mx, r_eff_f16_mx


def _encode_rb2_112_layer_gpu(
    k_3d_mx: mx.array,     # (H_kv, L_hay, 128) float32 on GPU
    r128_f16_mx: mx.array, # (H_kv, 128, 128) float16
    *,
    mid_lo: int,
    mid_hi: int,
    prefill_len: int,
) -> tuple[mx.array, mx.array]:
    """GPU-accelerated bit-exact RB2-112-FP16-Q4 encoder over middle slice [mid_lo:mid_hi]."""
    hay_len = int(k_3d_mx.shape[1])
    plen = min(prefill_len, hay_len)
    mu_mx = mx.mean(k_3d_mx[:, :plen, :], axis=1).astype(mx.float16).astype(mx.float32)  # (H_kv, 128)
    kc_mid = k_3d_mx[:, mid_lo:mid_hi, :] - mu_mx[:, None, :]

    norms = mx.sqrt(mx.sum(kc_mid * kc_mid, axis=-1))
    norms_safe = mx.maximum(norms, mx.array(1e-8, dtype=mx.float32))
    r128_f32 = r128_f16_mx.astype(mx.float32)
    rk = mx.matmul(kc_mid, mx.swapaxes(r128_f32, 1, 2))  # (H_kv, L_mid, 128)
    rk_u = rk / norms_safe[..., None]

    s0_b = rk >= 0.0
    s0 = mx.where(s0_b, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))
    mag_b = (mx.abs(rk_u) * math.sqrt(128.0)) >= cu.T_LM
    s1_b = mx.logical_xor(s0_b, mx.logical_not(mag_b))
    s1 = mx.where(s1_b, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))

    inv_s128 = 1.0 / math.sqrt(128.0)
    cm_lo = (cu.LAM0 * s0[..., :112] + cu.LAM1 * s1[..., :112]) * inv_s128
    cm_hi = (cu.MU1 * s0[..., 112:]) * inv_s128
    denom = mx.sum(cm_lo * rk[..., :112], axis=-1) + mx.sum(cm_hi * rk[..., 112:], axis=-1)
    valid = (norms > 1e-6) & (denom > 1e-6)
    w_ex = mx.where(valid, (norms * norms) / mx.maximum(denom, mx.array(1e-8, dtype=mx.float32)), mx.array(0.0, dtype=mx.float32))
    w_f16 = mx.clip(w_ex, 0.0, 65504.0).astype(mx.float16)
    w_u16 = w_f16.view(mx.uint16).astype(mx.uint64)

    w0 = pack_bits_u64_mx(s0_b[..., :64])
    w1 = pack_bits_u64_mx(s0_b[..., 64:128])
    w2 = pack_bits_u64_mx(s1_b[..., :64])
    w3 = mx.bitwise_or(pack_bits_u64_mx(s1_b[..., 64:112]), w_u16 << mx.array(48, dtype=mx.uint64))
    keys_u64_mx = mx.stack([w0, w1, w2, w3], axis=-1)  # (H_kv, L_mid, 4) uint64
    return keys_u64_mx, mu_mx


class LayerSketchBundleD128:
    """Holds causal GPU 1-bit D=128 sketches over middle [N_SINKS .. hay_mid_end) for all 5 codecs."""

    def __init__(
        self,
        k_pre_mx: mx.array,     # (H_kv, L_hay, 128) float32 on GPU
        k_post_mx: mx.array,    # (H_kv, L_hay, 128) float32 on GPU
        rope_cs_hay_mx: mx.array, # (L_hay, 128) float32 on GPU
        basis: ModelRandomBasisD128,
        lid: int,
        *,
        mid_lo: int,
        mid_hi: int,
        prefill_len: int = 2048,
        only_defl_and_comp: bool = False,
    ) -> None:
        self.h_kv = int(k_post_mx.shape[0])
        self.mid_lo = mid_lo
        self.mid_hi = mid_hi
        self.mid_len = mid_hi - mid_lo
        self.gmat_T = basis.gmat_T[lid]
        self.r128_f16 = basis.r128_f16[lid]

        hay_len = int(k_post_mx.shape[1])
        plen = min(prefill_len, hay_len)

        # Post-RoPE mean (used by centered GW & composed mu_post axis)
        mu_post_mx = mx.mean(k_post_mx[:, :plen, :], axis=1).astype(mx.float16).astype(mx.float32)

        if not only_defl_and_comp:
            # 1. Raw GW (256-bit, 32B unweighted -> unit norms)
            k_mid = k_post_mx[:, mid_lo:mid_hi, :]
            self.raw_gw_bits_mx = pack_sign_bits_u32_mx(mx.matmul(k_mid, self.gmat_T))
            self.unit_norms_mx = mx.ones((self.h_kv, self.mid_len), dtype=mx.float16)

            # 2. Centered GW (256-bit, 34B with FP16 ||k - mu||)
            kc_mid = k_mid - mu_post_mx[:, None, :]
            self.cent_gw_bits_mx = pack_sign_bits_u32_mx(mx.matmul(kc_mid, self.gmat_T))
            self.cent_gw_norms_mx = mx.sqrt(mx.sum(kc_mid * kc_mid, axis=-1)).astype(mx.float16)

        # 3. Non-deflated RB2-112-FP16-Q4 (exact 32B/key ulong4)
        self.rb2_u64_mx, self.rb2_mus_mx = _encode_rb2_112_layer_gpu(
            k_post_mx, self.r128_f16, mid_lo=mid_lo, mid_hi=mid_hi, prefill_len=plen
        )

        # 4. Standalone KeySketchDeflated32B (exact 32B/key ulong4, e0 = mu/||mu||)
        (
            self.defl_u64_mx,
            self.defl_mus_mx,
            self.defl_e0s_mx,
            self.defl_sh_mx,
            self.defl_reff_mx,
        ) = _encode_defl128_layer_gpu(
            k_post_mx, basis.r127_np[lid], mid_lo=mid_lo, mid_hi=mid_hi, prefill_len=plen
        )

        # 5. Composed Pre-RoPE Carrier + Defl128 (exact 32B/key, e0 = mu_post/||mu_post|| — Part A winner!)
        c_pre_mx = mx.mean(k_pre_mx[:, :plen, :], axis=1).astype(mx.float16).astype(mx.float32)  # (H_kv, 128)
        self.c_pre_mx = c_pre_mx
        kp_c = k_pre_mx - c_pre_mx[:, None, :]
        c_cos = rope_cs_hay_mx[None, :, :64]
        c_sin = rope_cs_hay_mx[None, :, 64:]
        a, b = kp_c[..., :64], kp_c[..., 64:]
        k_res_mx = mx.concatenate([a * c_cos - b * c_sin, b * c_cos + a * c_sin], axis=-1)
        mx.eval(mu_post_mx, k_res_mx)
        mu_post_np = np.array(mu_post_mx, copy=True)

        (
            self.comp_u64_mx,
            self.comp_mus_mx,
            self.comp_e0s_mx,
            self.comp_sh_mx,
            self.comp_reff_mx,
        ) = _encode_defl128_layer_gpu(
            k_res_mx, basis.r127c_np[lid], mid_lo=mid_lo, mid_hi=mid_hi, prefill_len=plen,
            custom_e0s_np=mu_post_np,
        )

        to_eval = [
            self.rb2_u64_mx, self.rb2_mus_mx,
            self.defl_u64_mx, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx,
            self.c_pre_mx, self.comp_u64_mx, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx,
        ]
        if not only_defl_and_comp:
            to_eval.extend([self.raw_gw_bits_mx, self.unit_norms_mx, self.cent_gw_bits_mx, self.cent_gw_norms_mx])
        mx.eval(*to_eval)

    def score_middle_t1(self, codec: str, q_2d: mx.array, rope_cs_mid: mx.array) -> mx.array:
        """Single-token decode middle scores [H_q, L_mid] using native Track 1 Metal kernels."""
        h_q = int(q_2d.shape[0])
        gqa = h_q // self.h_kv
        if codec == "raw_gw_32b":
            q_bits = pack_sign_bits_u32_mx(mx.matmul(q_2d.astype(mx.float32), self.gmat_T))
            return gw.gw_1bit_score_metal(q_bits, self.raw_gw_bits_mx, self.unit_norms_mx)
        if codec == "centered_gw_34b":
            q_bits = pack_sign_bits_u32_mx(mx.matmul(q_2d.astype(mx.float32), self.gmat_T))
            return gw.gw_1bit_score_metal(q_bits, self.cent_gw_bits_mx, self.cent_gw_norms_mx)
        if codec == "rb2_112_32b":
            qp, qm = q_rb2_112_prep_metal(q_2d, self.rb2_mus_mx, self.r128_f16)
            return p2.rb2_112_score_metal(qp, qm, self.rb2_u64_mx)
        if codec == "keysketch_defl128_32b_mean":
            qp, qm = h1.q_defl128_prep_metal(
                q_2d, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx
            )
            return h1.score_defl128_metal(qp, qm, self.defl_u64_mx)
        if codec == "composed_carrier_defl128_32b":
            qp, qm = h1.q_defl128_prep_metal(
                q_2d, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx
            )
            sc = h1.score_defl128_metal(qp, qm, self.comp_u64_mx)
            c_sc = kvc.carrier_rope_scores_mlx(q_2d, self.c_pre_mx, rope_cs_mid, gqa_ratio=gqa, rot_dims=128)
            return sc + c_sc
        raise ValueError(f"Unknown codec {codec!r}")

    def score_middle_qbatch(self, codec: str, q_3d: mx.array, rope_cs_mid: mx.array) -> mx.array:
        """Batched Stage-2A question-suffix middle scores [T_q, H_q, L_mid] on Metal GPU."""
        t_q, h_q, _ = q_3d.shape
        gqa = h_q // self.h_kv
        if codec == "raw_gw_32b":
            q_bits = pack_sign_bits_u32_mx(mx.matmul(q_3d.astype(mx.float32), self.gmat_T))
            return gw_1bit_score_batch_metal(q_bits, self.raw_gw_bits_mx, self.unit_norms_mx)
        if codec == "centered_gw_34b":
            q_bits = pack_sign_bits_u32_mx(mx.matmul(q_3d.astype(mx.float32), self.gmat_T))
            return gw_1bit_score_batch_metal(q_bits, self.cent_gw_bits_mx, self.cent_gw_norms_mx)
        if codec == "rb2_112_32b":
            qp, qm = q_rb2_112_prep_metal(q_3d, self.rb2_mus_mx, self.r128_f16)
            return score_rb2_112_batch_metal(qp, qm, self.rb2_u64_mx)
        if codec == "keysketch_defl128_32b_mean":
            qp, qm = q_defl128_prep_batch_metal(
                q_3d, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx
            )
            return score_defl128_batch_metal(qp, qm, self.defl_u64_mx)
        if codec == "composed_carrier_defl128_32b":
            qp, qm = q_defl128_prep_batch_metal(
                q_3d, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx
            )
            sc = score_defl128_batch_metal(qp, qm, self.comp_u64_mx)
            q32 = q_3d.astype(mx.float32)
            c32 = mx.repeat(self.c_pre_mx.astype(mx.float32), gqa, axis=0)[None, :, :]
            qa, qb = q32[..., :64], q32[..., 64:]
            ca, cb = c32[..., :64], c32[..., 64:]
            ab = mx.concatenate([qa * ca + qb * cb, qb * ca - qa * cb], axis=-1)
            c_sc = mx.matmul(ab, rope_cs_mid.T)
            return sc + c_sc
        raise ValueError(f"Unknown codec {codec!r}")


# ---------------------------------------------------------------------------
# 4. Strict Parity Verification Suite (Run Before Any Benchmark!)
# ---------------------------------------------------------------------------

def verify_all_d128_kernels_and_encoders() -> None:
    rng = np.random.default_rng(202604)
    h_q, h_kv, gqa, cap = 32, 8, 4, 1024
    k_ht = mx.array(rng.standard_normal((1, h_kv, cap, HEAD_DIM)), dtype=mx.float16)
    v_ht = mx.array(rng.standard_normal((1, h_kv, cap, HEAD_DIM)), dtype=mx.float16)
    k32 = np.array(k_ht[0].astype(mx.float32))
    v32 = np.array(v_ht[0].astype(mx.float32))

    # A. Verify 4D HT D=128 single-token sparse gather SDPA
    q_t1 = mx.array(rng.standard_normal((h_q, HEAD_DIM)), dtype=mx.float16)
    surv_np = np.stack([rng.choice(900, size=256, replace=False) for _ in range(h_q)], axis=0).astype(np.int32)
    o_t1 = sparse_gather_sdpa_4d_ht_d128_metal(q_t1, k_ht, v_ht, mx.array(surv_np, dtype=mx.int32), num_splits=4)
    mx.eval(o_t1)
    q32 = np.array(q_t1.astype(mx.float32))
    ref1 = np.empty((h_q, HEAD_DIM), dtype=np.float32)
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    for h in range(h_q):
        kvh = h // gqa
        sc = (k32[kvh, surv_np[h]] @ q32[h]) * scale
        w = np.exp(sc - np.max(sc)); w /= np.sum(w)
        ref1[h] = w @ v32[kvh, surv_np[h]]
    diff_t1 = float(np.max(np.abs(ref1 - np.array(o_t1.astype(mx.float32)))))
    assert diff_t1 <= 1.5e-2, f"4D D=128 t=1 parity failed: {diff_t1}"

    # B. Verify 4D HT D=128 batched Q-suffix sparse gather SDPA (k_mid=112 AND k_mid=0!)
    t_q, hay_mid_end, start_pos = 12, 700, 828
    q_3d = mx.array(rng.standard_normal((t_q, h_q, HEAD_DIM)), dtype=mx.float16)
    q3d_np = np.array(q_3d.astype(mx.float32))
    for k_mid in (112, 0):
        if k_mid > 0:
            tm_np = np.stack(
                [np.stack([rng.choice(np.arange(N_SINKS, hay_mid_end), size=k_mid, replace=False) for _ in range(h_q)], axis=0)
                 for _ in range(t_q)],
                axis=0,
            ).astype(np.int32)
        else:
            tm_np = np.zeros((t_q, h_q, 1), dtype=np.int32)
        o_qb = sparse_gather_sdpa_4d_ht_d128_qbatch_metal(
            q_3d, k_ht, v_ht, mx.array(tm_np, dtype=mx.int32),
            n_sinks=N_SINKS, hay_mid_end=hay_mid_end, start_pos=start_pos, k_mid=k_mid,
        )
        mx.eval(o_qb)
        ref_qb = np.empty((t_q, h_q, HEAD_DIM), dtype=np.float32)
        for j in range(t_q):
            loc = np.arange(hay_mid_end, start_pos + j + 1, dtype=np.int32)
            snk = np.arange(0, N_SINKS, dtype=np.int32)
            for h in range(h_q):
                kvh = h // gqa
                idx = np.concatenate([snk, tm_np[j, h], loc]) if k_mid > 0 else np.concatenate([snk, loc])
                sc = (k32[kvh, idx] @ q3d_np[j, h]) * scale
                w = np.exp(sc - np.max(sc)); w /= np.sum(w)
                ref_qb[j, h] = w @ v32[kvh, idx]
        diff_qb = float(np.max(np.abs(ref_qb - np.array(o_qb.astype(mx.float32)))))
        assert diff_qb <= 1.5e-2, f"4D D=128 qbatch (k_mid={k_mid}) parity failed: {diff_qb}"

    # C. Verify GPU LayerSketchBundleD128 + Batched vs Single-Token vs NumPy Reference!
    hay_len = 640
    mid_lo, mid_hi = N_SINKS, hay_len - N_LOCAL
    k_pre_np = (rng.standard_normal((h_kv, hay_len, HEAD_DIM)) + 1.5).astype(np.float32)
    pos = np.arange(hay_len, dtype=np.float32)
    rcs_np = e1.precompute_llama31_rope_cs_np(pos)
    k_post_np = e1.apply_llama31_rope_np(k_pre_np, pos)

    basis = ModelRandomBasisD128(n_layers=1, h_kv=h_kv, seed=99)
    rcs_mx = mx.array(rcs_np, dtype=mx.float32)
    bundle = LayerSketchBundleD128(
        mx.array(k_pre_np, dtype=mx.float32),
        mx.array(k_post_np, dtype=mx.float32),
        rcs_mx,
        basis,
        lid=0,
        mid_lo=mid_lo,
        mid_hi=mid_hi,
        prefill_len=256,
    )
    rcs_mid_mx = rcs_mx[mid_lo:mid_hi]
    for cname in ("raw_gw_32b", "centered_gw_34b", "rb2_112_32b", "keysketch_defl128_32b_mean", "composed_carrier_defl128_32b"):
        sc_b = bundle.score_middle_qbatch(cname, q_3d[:3], rcs_mid_mx)
        sc_0 = bundle.score_middle_t1(cname, q_3d[0], rcs_mid_mx)
        sc_2 = bundle.score_middle_t1(cname, q_3d[2], rcs_mid_mx)
        mx.eval(sc_b, sc_0, sc_2)
        d0 = float(np.max(np.abs(np.array(sc_b[0]) - np.array(sc_0))))
        d2 = float(np.max(np.abs(np.array(sc_b[2]) - np.array(sc_2))))
        assert max(d0, d2) <= 1e-4, f"Batch vs t=1 mismatch for {cname}: {d0}, {d2}"

    # Verify GPU RB2-112 & Defl128 scores vs exact NumPy reference on head 0!
    q0_np = np.array(q_3d[0, :gqa].astype(mx.float32))
    # RB2-112 NumPy ref using exact same r128_np[0][0]
    k_rb_ref, mu_rb_ref = p2.encode_rb2_112_fp16_keys_np(k_post_np[0:1], basis.r128_np[0][0], prefill_len=256)
    qp_ref, qm_ref = p2.encode_rb2_112_queries_np(q0_np, basis.r128_np[0][0], mu_rb_ref, gqa_ratio=gqa)
    sc_rb_gpu = np.array(bundle.score_middle_t1("rb2_112_32b", q_3d[0], rcs_mid_mx))[:gqa]
    # Compare Metal-scored NumPy-encoded keys vs GPU-encoded keys
    sc_rb_ref = np.array(
        p2.rb2_112_score_metal(mx.array(qp_ref), mx.array(qm_ref), mx.array(k_rb_ref[:, mid_lo:mid_hi, :]))
    )
    rb_corr = float(np.corrcoef(sc_rb_gpu.ravel(), sc_rb_ref.ravel())[0, 1])
    assert rb_corr > 0.9999, f"RB2-112 GPU encoder vs NumPy ref correlation too low: {rb_corr}"

    # Defl128 GPU vs NumPy ref
    sc_df_gpu = np.array(bundle.score_middle_t1("keysketch_defl128_32b_mean", q_3d[0], rcs_mid_mx))[:gqa]
    qp_d_np, qm_d_np = h1.encode_defl128_queries_np(
        q0_np,
        np.array(bundle.defl_mus_mx[0:1]),
        np.array(bundle.defl_e0s_mx[0:1]),
        np.array(bundle.defl_sh_mx[0:1]),
        np.array(bundle.defl_reff_mx[0:1].astype(mx.float32)),
        gqa_ratio=gqa,
    )
    sc_df_ref = h1.score_defl128_numpy_ref(qp_d_np, qm_d_np, np.array(bundle.defl_u64_mx[0:1]))
    df_diff = float(np.max(np.abs(sc_df_gpu - sc_df_ref)))
    assert df_diff <= 1.5e-2, f"Defl128 GPU vs NumPy ref diff too high: {df_diff}"

    print(
        f"[Parity] D=128 4D SDPA t1={diff_t1:.3e}, qbatch={diff_qb:.3e}, "
        f"RB2_corr={rb_corr:.6f}, Defl128_diff={df_diff:.3e} PASS"
    )


# ---------------------------------------------------------------------------
# 5. Live Leak-Free Split-Prefill Runner + Paired ABBA Decode tok/s
# ---------------------------------------------------------------------------

def run_llama31_8b_leakfree(
    lengths: list[int],
    n_nolima: int,
    n_mqar: int,
    prefill_len: int = 2048,
    skip_abba: bool = False,
) -> dict[str, Any]:
    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # Exact 10 requested arms: k_mid = k - 144 (k=512 -> 368, k=256 -> 112, zero_mid -> 0!)
    arms = [
        ("oracle_bf16", "oracle_bf16", 0, False),
        ("zero_mid_control", "raw_gw_32b", 0, False),
        ("raw_gw_32b_k512", "raw_gw_32b", 368, False),
        ("centered_gw_34b_k512", "centered_gw_34b", 368, False),
        ("rb2_112_32b_k512", "rb2_112_32b", 368, False),
        ("keysketch_defl128_32b_mean_k512", "keysketch_defl128_32b_mean", 368, False),
        ("composed_carrier_defl128_32b_k512", "composed_carrier_defl128_32b", 368, False),
        ("rb2_112_32b_k256", "rb2_112_32b", 112, False),
        ("keysketch_defl128_32b_mean_k256", "keysketch_defl128_32b_mean", 112, False),
        ("composed_carrier_defl128_32b_k256", "composed_carrier_defl128_32b", 112, False),
    ]
    arm_names = [a[0] for a in arms]

    # CPU-only prompt & case materialization BEFORE acquiring GPU lock!
    tokenizer = e1.Llama3Tokenizer(e1.LLAMA31_DIR)
    cases = e2_old.build_eval_cases(tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
    split_cases: list[tuple[list[int], list[int]]] = []
    for c in cases:
        hay_str, q_str = e2_lf.split_haystack_and_question(c["prompt"], c["task"])
        hay_ids, q_suffix = tokenizer.encode_chat_split(hay_str, q_str)
        split_cases.append((hay_ids, q_suffix))
    print(f"[Llama-3.1-8B Leak-Free] Materialized {len(cases)} split cases across {lengths} (CPU prep done)")

    inv_freq = e1.llama31_rope_inv_freq_np()
    t0_all = time.perf_counter()

    with cu.gpu_lock("exp2_leakfree_llama31_8b") as lk:
        verify_all_d128_kernels_and_encoders()
        basis = ModelRandomBasisD128(n_layers=32, h_kv=8, seed=2026)
        model = e1.Llama3Model(e1.LLAMA31_DIR)
        kv_dtype_str = str(model.compute_dtype)
        sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
        mx.eval(sinks_arr)

        ctrl: dict[str, Any] = {
            "mode": "oracle",
            "codec": "oracle_bf16",
            "k_mid": 368,
            "shared_kv": False,
            "k_pre_chunks": {},
            "sketches": {},
            "rope_cs_mid_mx": None,
            "hay_mid_end": 0,
        }

        def _attn_hook(ly: e1.Llama3Layer, q_pre, k_pre, q, k, v, cache: e1.Llama3KVCache):
            mode = ctrl["mode"]
            t_len = int(q.shape[2])
            if mode == "capture_prefill":
                ctrl["k_pre_chunks"][ly.lid].append(k_pre[0].astype(mx.float16))
                k_all, v_all, _ = cache.update(k, v)
                mask = "causal" if t_len > 1 else None
                return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ly.scale, mask=mask)

            if mode == "oracle":
                k_all, v_all, _ = cache.update(k, v)
                mask = "causal" if t_len > 1 else None
                return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ly.scale, mask=mask)

            # Live 1-bit sketch mode!
            start_pos = cache.offset
            _, _, end_pos = cache.update(k, v)
            hay_mid_end = int(ctrl["hay_mid_end"])
            k_mid = int(ctrl["k_mid"])
            bundle: LayerSketchBundleD128 = ctrl["sketches"][ly.lid]
            rcs_mid = ctrl["rope_cs_mid_mx"]

            if t_len == 1:
                q_2d = q[0, :, 0, :]  # (H_q, 128)
                local_1d = mx.arange(hay_mid_end, end_pos, dtype=mx.int32)
                shared_kv = bool(ctrl["shared_kv"])
                n_rows = ly.n_kv_heads if shared_kv else ly.n_q_heads
                sinks_2d = mx.broadcast_to(sinks_arr[None, :], (n_rows, N_SINKS))
                local_2d = mx.broadcast_to(local_1d[None, :], (n_rows, int(local_1d.shape[0])))

                if k_mid <= 0:
                    surv = mx.concatenate([sinks_2d, local_2d], axis=-1)
                else:
                    mid_sc = bundle.score_middle_t1(ctrl["codec"], q_2d, rcs_mid)  # (H_q, L_mid)
                    if shared_kv:
                        gqa = ly.n_q_heads // ly.n_kv_heads
                        sc_g = mid_sc.reshape(ly.n_kv_heads, gqa, -1)
                        kv_sc = mx.max(sc_g - mx.max(sc_g, axis=-1, keepdims=True), axis=1)
                        top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
                    else:
                        top_m = mx.argpartition(-mid_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
                    surv = mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)

                o_2d = sparse_gather_sdpa_4d_ht_d128_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                return o_2d.reshape(1, ly.n_q_heads, 1, HEAD_DIM)

            # Stage 2A: Batched question suffix (t_len > 1) — ONE score + argpartition + FlashAttention launch!
            q_3d = q[0].transpose(1, 0, 2)  # (T_q, H_q, 128)
            if k_mid <= 0:
                top_mid_3d = mx.zeros((t_len, ly.n_q_heads, 1), dtype=mx.int32)
            else:
                mid_sc_3d = bundle.score_middle_qbatch(ctrl["codec"], q_3d, rcs_mid)  # (T_q, H_q, L_mid)
                top_mid_3d = (
                    mx.argpartition(-mid_sc_3d, kth=k_mid - 1, axis=-1)[:, :, :k_mid].astype(mx.int32) + N_SINKS
                )
            o_3d = sparse_gather_sdpa_4d_ht_d128_qbatch_metal(
                q_3d, cache.k_buf, cache.v_buf, top_mid_3d,
                n_sinks=N_SINKS, hay_mid_end=hay_mid_end, start_pos=start_pos, k_mid=k_mid,
            )
            return o_3d.transpose(1, 0, 2)[None, :, :, :]  # (1, H_q, T_q, 128)

        def _run_arm(caches: list[e1.Llama3KVCache], q_suffix: list[int], max_tokens: int) -> str:
            h_q = model.forward_hidden(mx.array([q_suffix], dtype=mx.int32), caches, attn_hook=_attn_hook)
            lg0 = model.project_logits(h_q[:, -1:, :])
            mx.eval(lg0)
            cur = int(mx.argmax(lg0[0, 0]).item())
            out_ids: list[int] = []
            for _ in range(max_tokens):
                if cur in tokenizer.stop_token_ids:
                    break
                out_ids.append(cur)
                if len(out_ids) >= max_tokens:
                    break
                h_s = model.forward_hidden(mx.array([[cur]], dtype=mx.int32), caches, attn_hook=_attn_hook)
                lg = model.project_logits(h_s)
                mx.eval(lg)
                cur = int(mx.argmax(lg[0, 0]).item())
            return tokenizer.decode(out_ids, skip_special_tokens=True)

        arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
        abba_decode: list[dict[str, Any]] = []

        try:
            t_cases0 = time.perf_counter()
            for ci, (case, (hay_ids, q_suffix)) in enumerate(zip(cases, split_cases)):
                hay_len = len(hay_ids)
                max_toks = int(case.get("max_tokens", 32))
                cap = hay_len + len(q_suffix) + max_toks + 32

                # Stage 1: Prefill HAYSTACK ONLY (100% blind to question!)
                ctrl["k_pre_chunks"] = {i: [] for i in range(model.n_layers)}
                ctrl["mode"] = "capture_prefill"
                caches = model.make_caches(cap)
                model.prefill_chunked(hay_ids, caches, chunk_size=512, attn_hook=_attn_hook)

                # Build exact GPU 1-bit sketches over middle haystack [16 .. hay_len - 128) BEFORE question enters!
                hay_mid_end = max(N_SINKS + 1, hay_len - N_LOCAL)
                ctrl["hay_mid_end"] = hay_mid_end
                rcs_hay_np = e1.precompute_llama31_rope_cs_np(np.arange(hay_len, dtype=np.float32), inv_freq=inv_freq)
                rcs_hay_mx = mx.array(rcs_hay_np, dtype=mx.float32)
                ctrl["rope_cs_mid_mx"] = rcs_hay_mx[N_SINKS:hay_mid_end]
                mx.eval(rcs_hay_mx)

                sketches: dict[int, LayerSketchBundleD128] = {}
                for lid in range(model.n_layers):
                    kp_mx = mx.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(mx.float32)  # (8, hay_len, 128)
                    ctrl["k_pre_chunks"][lid] = []
                    ko_mx = caches[lid].k_buf[0, :, :hay_len, :].astype(mx.float32)
                    sketches[lid] = LayerSketchBundleD128(
                        kp_mx, ko_mx, rcs_hay_mx, basis, lid,
                        mid_lo=N_SINKS, mid_hi=hay_mid_end, prefill_len=prefill_len,
                    )
                ctrl["sketches"] = sketches
                ctrl["k_pre_chunks"] = {}
                del rcs_hay_mx
                mx.clear_cache()

                for arm_name, codec, k_mid, shared_kv in arms:
                    for c in caches:
                        c.rewind_to(hay_len)
                    if codec == "oracle_bf16":
                        ctrl["mode"] = "oracle"
                    else:
                        ctrl["mode"] = "sketch"
                        ctrl["codec"] = codec
                        ctrl["k_mid"] = k_mid
                        ctrl["shared_kv"] = shared_kv
                    txt = _run_arm(caches, q_suffix, max_toks)
                    arm_outputs[arm_name].append(txt)

                if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                    el = time.perf_counter() - t_cases0
                    print(
                        f"[Llama-3.1-8B] {ci + 1:2d}/{len(cases)} ({case['id']}, hay={hay_len}, q={len(q_suffix)}, {el:.0f}s) | "
                        f"ora={arm_outputs['oracle_bf16'][-1][:20]!r} | "
                        f"zmid={arm_outputs['zero_mid_control'][-1][:14]!r} | "
                        f"rb2_256={arm_outputs['rb2_112_32b_k256'][-1][:20]!r} | "
                        f"dmu_256={arm_outputs['keysketch_defl128_32b_mean_k256'][-1][:20]!r} | "
                        f"cmp_256={arm_outputs['composed_carrier_defl128_32b_k256'][-1][:20]!r}"
                    )

                del caches, sketches
                ctrl["sketches"] = {}
                ctrl["rope_cs_mid_mx"] = None
                mx.clear_cache()

            # Paired ABBA Live Decode tok/s at 8K and 16K!
            if not skip_abba:
                for tlen in lengths:
                    idx_rep = next(i for i, c in enumerate(cases) if c["target_context_tokens"] == tlen)
                    hay_ids, q_suffix = split_cases[idx_rep]
                    full_ids = hay_ids + q_suffix
                    n_prompt = len(full_ids)
                    n_steps = 48

                    ctrl["k_pre_chunks"] = {i: [] for i in range(model.n_layers)}
                    ctrl["mode"] = "capture_prefill"
                    caches = model.make_caches(n_prompt + n_steps + 32)
                    model.prefill_chunked(full_ids, caches, chunk_size=512, attn_hook=_attn_hook)

                    hay_mid_end = n_prompt - N_LOCAL
                    ctrl["hay_mid_end"] = hay_mid_end
                    rcs_np = e1.precompute_llama31_rope_cs_np(np.arange(n_prompt, dtype=np.float32), inv_freq=inv_freq)
                    rcs_mx = mx.array(rcs_np, dtype=mx.float32)
                    ctrl["rope_cs_mid_mx"] = rcs_mx[N_SINKS:hay_mid_end]
                    mx.eval(rcs_mx)

                    sketches = {}
                    for lid in range(model.n_layers):
                        kp_mx = mx.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(mx.float32)
                        ctrl["k_pre_chunks"][lid] = []
                        ko_mx = caches[lid].k_buf[0, :, :n_prompt, :].astype(mx.float32)
                        sketches[lid] = LayerSketchBundleD128(
                            kp_mx, ko_mx, rcs_mx, basis, lid,
                            mid_lo=N_SINKS, mid_hi=hay_mid_end, prefill_len=prefill_len,
                            only_defl_and_comp=True,
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}
                    del rcs_mx
                    mx.clear_cache()

                    def _run_fixed(mode_s: str, codec_s: str, k_mid_s: int, sh_kv: bool) -> float:
                        for c in caches:
                            c.rewind_to(n_prompt)
                        ctrl["mode"] = mode_s
                        ctrl["codec"] = codec_s
                        ctrl["k_mid"] = k_mid_s
                        ctrl["shared_kv"] = sh_kv
                        tok = 100
                        for _ in range(4):
                            hw = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), caches, attn_hook=_attn_hook)
                            lgw = model.project_logits(hw)
                            mx.eval(lgw)
                            tok = int(mx.argmax(lgw[0, 0]).item())
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), caches, attn_hook=_attn_hook)
                            lgs = model.project_logits(hs)
                            mx.eval(lgs)
                            tok = int(mx.argmax(lgs[0, 0]).item())
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    def _abba(cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A":
                                    ta.append(_run_fixed("oracle", "oracle_bf16", 0, False))
                                else:
                                    tb.append(_run_fixed(*cfg_b))
                        return round(float(np.median(ta)), 2), round(float(np.median(tb)), 2)

                    o1, d_kv = _abba(("sketch", "keysketch_defl128_32b_mean", 368, True))
                    o2, d_q = _abba(("sketch", "keysketch_defl128_32b_mean", 368, False))
                    o3, c_kv = _abba(("sketch", "composed_carrier_defl128_32b", 368, True))
                    o4, rb_kv = _abba(("sketch", "rb2_112_32b", 368, True))
                    row = {
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_dense_tps": round(float(np.median([o1, o2, o3, o4])), 2),
                        "defl128_32b_k512_perKV_tps": d_kv,
                        "defl128_32b_k512_perKV_vs_dense": round(d_kv / max(o1, 1e-6), 4),
                        "defl128_32b_k512_perQ_tps": d_q,
                        "defl128_32b_k512_perQ_vs_dense": round(d_q / max(o2, 1e-6), 4),
                        "composed_32b_k512_perKV_tps": c_kv,
                        "composed_32b_k512_perKV_vs_dense": round(c_kv / max(o3, 1e-6), 4),
                        "rb2_112_32b_k512_perKV_tps": rb_kv,
                        "rb2_112_32b_k512_perKV_vs_dense": round(rb_kv / max(o4, 1e-6), 4),
                    }
                    print(f"[ABBA L={tlen}] {row}")
                    abba_decode.append(row)

                    del caches, sketches
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mid_mx"] = None
                    mx.clear_cache()
        finally:
            del model, basis
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    res = e2_lf._finalize_exp2(
        "Meta-Llama-3.1-8B-Instruct-4bit",
        lengths,
        cases,
        arms,
        arm_outputs,
        abba_decode,
        time.perf_counter() - t0_all,
        lk,
        mem,
    )
    res["kv_dtype"] = kv_dtype_str
    res["composed_axis_mode"] = "mu_post"
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", default="8192,16384")
    p.add_argument("--n-nolima", type=int, default=10)
    p.add_argument("--n-mqar", type=int, default=6)
    p.add_argument("--prefill-len", type=int, default=2048)
    p.add_argument("--skip-abba", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--out", default=str(EXP_DIR / "exp2_llama31_8b_leakfree.json"))
    args = p.parse_args()

    if args.verify_only:
        mx.set_default_device(mx.gpu)
        with cu.gpu_lock("exp2_llama31_verify"):
            verify_all_d128_kernels_and_encoders()
        return 0

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    res = run_llama31_8b_leakfree(
        lengths,
        n_nolima=args.n_nolima,
        n_mqar=args.n_mqar,
        prefill_len=args.prefill_len,
        skip_abba=args.skip_abba,
    )
    cu.save_json(Path(args.out), res)

    print(f"\n=== EXP 2 LEAK-FREE E2E SUMMARY: {res['model_id']} ({res['n_cases']} cases, wall={res['wall_s']}s) ===")
    print(f"Memory: peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    for name, st in res["arms"].items():
        print(
            f"  {name:38s} | NoLiMa={st['nolima_mean']:5.1f}% (ret={st['nolima_retention_pct']}%) "
            f"| MQAR={st['mqar_mean']:5.1f}% (ret={st['mqar_retention_pct']}%) "
            f"| All={st['overall_mean']:5.1f}% (ret={st['overall_retention_pct']}%)"
        )
    if res["abba_decode_tps"]:
        print("\nPaired ABBA Live Decode tok/s:")
        for row in res["abba_decode_tps"]:
            print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
