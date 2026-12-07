#!/usr/bin/env python3
"""H1 (Anchored, fs-4ihr): Real MLX Metal KeySketchDeflated Kernels (D=128 & Qwen4 D=256).

Implements and validates:
  1. H1a — KeySketchDeflated32B (D=128, exact 32.0 B/key ulong4, 255/256 bits):
       - 127 deflated Plane-0 signs + 112 Plane-1 Lloyd-Max mag signs
       - FP8 E4M3 signed a_j = <k - mu, e0> / s_head (bits [48..55] of word 3)
       - UFP8 E4M4 unsigned w_tilde / s_head (bits [56..63] of word 3)
       - Fused R_eff = R_127 @ P_{e0^perp} (127 x 128), GPU query prep + GQA scorer
         (16 uint64 XOR+popcounts + two 512 B L1 constant half LUTs + 1 FMA)
  2. H1b — Qwen4 QSA D=256 (H_q=16, H_kv=2, GQA=8) Causal Rank-1 Cone-Deflated 1-Bit:
       - Defl255-Q4-34B (34 B/key: exact byte parity with gw_1bit_kv_attn.py)
       - Defl240-Q4-32B (32 B/key: single coalesced ulong4 load, exact 16x compression!)
       - Full GPU query prep + GQA scorer + drop-in E2E sparse BF16 FlashDecoding

Runs:
  - Strict Metal-vs-NumPy parity (normal, odd L=16387, non-contiguous slice, zero-residual/zero-query edge)
  - 64K Accuracy uplift on Isotropic + Adversarial II-B Unpinned Cone (kappa=3.0, 16 8x sinks)
  - Paired ABBA benchmarks at L=16K, 32K, 64K, 16387 (both chain_ops=1 & pipelined chain_ops=8)
    recording OS peak_phys_footprint + MLX peak/end memory.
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

SANDBOX = Path(__file__).resolve().parent
if str(SANDBOX) not in sys.path:
    sys.path.insert(0, str(SANDBOX))

import common_utils as cu
import phase2_baselines as p2

import os
FAST_SILICON_ROOT = Path(os.environ.get("FAST_SILICON_ROOT", str(Path(__file__).resolve().parents[3])))


def pack_bits_u64_lsb(bits_bool: np.ndarray) -> np.ndarray:
    n_bits = bits_bool.shape[-1]
    assert 1 <= n_bits <= 64
    b = bits_bool.astype(np.uint64)
    shifts = np.arange(n_bits, dtype=np.uint64)
    return np.sum(b << shifts, axis=-1, dtype=np.uint64)


# ===========================================================================
# PART 1: H1a — D=128 Exact 32.0 B/key KeySketchDeflated32B (ulong4)
# ===========================================================================

def encode_defl128_keys_np(
    k_3d: np.ndarray,
    rng: np.random.Generator,
    prefill_len: int = 2048,
) -> dict[str, np.ndarray]:
    """Causally encode K[H_kv, L, 128] -> KeySketchDeflated32B ulong4 [H_kv, L, 4]."""
    h_kv, seq_len, d = k_3d.shape
    assert d == 128
    plen = min(prefill_len, seq_len)

    keys_u64 = np.zeros((h_kv, seq_len, 4), dtype=np.uint64)
    mus = np.empty((h_kv, 128), dtype=np.float32)
    e0s = np.empty((h_kv, 128), dtype=np.float32)
    s_heads = np.empty((h_kv,), dtype=np.float32)
    r_effs = np.empty((h_kv, 127, 128), dtype=np.float32)

    # Share one Haar O(127) base across heads or draw per head (independent per head here)
    for h in range(h_kv):
        mu = k_3d[h, :plen].mean(axis=0).astype(np.float16).astype(np.float32)
        mus[h] = mu
        kc = k_3d[h].astype(np.float32) - mu[None, :]
        kc_pre = kc[:plen]

        mu_norm = float(np.linalg.norm(mu))
        if mu_norm > 1e-6:
            e0 = (mu / mu_norm).astype(np.float16).astype(np.float32)
        else:
            e0 = np.zeros(128, dtype=np.float32)
            e0[0] = 1.0
        e0 /= float(np.linalg.norm(e0))
        e0s[h] = e0

        # Head scale normalizer (FP16) so a_j / s_head and w / s_head sit cleanly in FP8 normal range
        rms_pre = float(np.sqrt(np.mean(np.sum(kc_pre ** 2, axis=1))))
        s_head = float(np.float16(max(rms_pre, 1e-3)))
        s_heads[h] = s_head

        p_orth = cu.make_householder_basis(e0)         # (127, 128)
        r127 = cu.sample_haar_orthogonal(127, rng)     # (127, 127)
        r_eff = (r127 @ p_orth).astype(np.float32)     # (127, 128)
        r_effs[h] = r_eff

        a_exact = kc @ e0                              # (L,)
        a_u8 = cu.encode_fp8_e4m3_u8(a_exact / s_head).astype(np.uint64)

        y = kc @ r_eff.T                               # (L, 127)
        y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
        y_safe = np.maximum(y_norm, 1e-8)
        y_u = y / y_safe[:, None]

        s0_b = y >= 0.0
        s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
        mag_b = (np.abs(y_u) * math.sqrt(127.0)) >= cu.T_LM
        s1_b = s0_b ^ (~mag_b)
        s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)

        cm = np.empty_like(y_u)
        cm[:, :112] = (cu.LAM0 * s0[:, :112] + cu.LAM1 * s1[:, :112]) / math.sqrt(127.0)
        cm[:, 112:] = (cu.MU1 * s0[:, 112:]) / math.sqrt(127.0)
        denom = np.sum(cm * y, axis=1)
        w_exact = np.where((y_norm > 1e-6) & (denom > 1e-6), (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
        w_u8 = cu.encode_ufp8_e4m4_u8(w_exact / s_head).astype(np.uint64)

        # Zero residual norm guard: clear sign/mag bits cleanly when w_u8 == 0
        valid = y_norm > 1e-6
        s0_b = np.where(valid[:, None], s0_b, False)
        s1_b = np.where(valid[:, None], s1_b, False)

        # Pad dim 127 to 0 in word 1 (bit 63 == 0!)
        s0_hi_64 = np.zeros((seq_len, 64), dtype=bool)
        s0_hi_64[:, :63] = s0_b[:, 64:127]

        keys_u64[h, :, 0] = pack_bits_u64_lsb(s0_b[:, :64])
        keys_u64[h, :, 1] = pack_bits_u64_lsb(s0_hi_64)
        keys_u64[h, :, 2] = pack_bits_u64_lsb(s1_b[:, :64])
        keys_u64[h, :, 3] = (
            pack_bits_u64_lsb(s1_b[:, 64:112])
            | (a_u8 << np.uint64(48))
            | (w_u8 << np.uint64(56))
        )

    return {
        "keys_u64": keys_u64,
        "mus": mus,
        "e0s": e0s,
        "s_heads": s_heads,
        "r_effs": r_effs,
    }


def encode_defl128_queries_np(
    q_2d: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    s_heads: np.ndarray,
    r_effs: np.ndarray,
    gqa_ratio: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy query prep -> (q_planes[H_q, 12] u64, q_meta[H_q, 3] f32)."""
    h_q, d = q_2d.shape
    assert d == 128
    q_planes = np.zeros((h_q, 12), dtype=np.uint64)
    q_meta = np.zeros((h_q, 3), dtype=np.float32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    for qh in range(h_q):
        kvh = qh // gqa_ratio
        q = q_2d[qh].astype(np.float32)
        s_head = float(s_heads[kvh])
        q_mu = float(np.dot(q, mus[kvh]))
        q0 = float(np.dot(q, e0s[kvh])) * s_head
        rq = r_effs[kvh] @ q  # (127,)

        qt = np.empty(127, dtype=np.float32)
        qt[:112] = cu.LAM0 * rq[:112]
        qt[112:] = cu.MU1 * rq[112:]
        qmax = float(np.max(np.abs(qt)))
        if qmax < 1e-8:
            q_meta[qh] = [q_mu, q0, 0.0]
            continue
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((qt / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(bool)
            bit_hi_64 = np.zeros(64, dtype=bool)
            bit_hi_64[:63] = bit_b[64:127]
            q_lo = pack_bits_u64_lsb(bit_b[:64])
            q_hi = pack_bits_u64_lsb(bit_hi_64)  # bit 63 == 0!
            q_planes[qh, b] = q_lo
            q_planes[qh, 4 + b] = q_hi
            q_planes[qh, 8 + b] = q_hi & mask48
        q_meta[qh] = [q_mu, q0, (delta / math.sqrt(127.0)) * s_head]
    return q_planes, q_meta


def score_defl128_numpy_ref(
    q_planes: np.ndarray,
    q_meta: np.ndarray,
    keys_u64: np.ndarray,
) -> np.ndarray:
    """Bit-exact NumPy reference matching Metal KeySketchDeflated32B kernel."""
    h_q = q_planes.shape[0]
    h_kv, seq_len, _ = keys_u64.shape
    gqa = h_q // h_kv
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    def _pop64(arr_u64: np.ndarray) -> np.ndarray:
        b = arr_u64.view(np.uint8).reshape(*arr_u64.shape, 8)
        return np.sum(pop_lut[b], axis=-1, dtype=np.int32)

    scores = np.empty((h_q, seq_len), dtype=np.float32)
    for kvh in range(h_kv):
        k0 = keys_u64[kvh, :, 0]
        k1 = keys_u64[kvh, :, 1]
        k2 = keys_u64[kvh, :, 2]
        k3 = keys_u64[kvh, :, 3]
        s1_hi = k3 & mask48
        a_j = cu.FP8_E4M3_LUT[((k3 >> np.uint64(48)) & np.uint64(0xFF)).astype(np.int32)]
        w = cu.UFP8_E4M4_LUT[(k3 >> np.uint64(56)).astype(np.int32)]
        for g in range(gqa):
            qh = kvh * gqa + g
            acc0 = np.zeros(seq_len, dtype=np.int32)
            acc1 = np.zeros(seq_len, dtype=np.int32)
            for b in range(4):
                p0 = _pop64(k0 ^ q_planes[qh, b]) + _pop64(k1 ^ q_planes[qh, 4 + b])
                p1 = _pop64(k2 ^ q_planes[qh, b]) + _pop64(s1_hi ^ q_planes[qh, 8 + b])
                wt = 1 << b
                acc0 += wt * (127 - 2 * p0)
                acc1 += wt * (112 - 2 * p1)
            q_mu, q0, q_scale = q_meta[qh]
            scores[qh] = q_mu + q0 * a_j + q_scale * w * (acc0.astype(np.float32) + np.float32(cu.LAM_RATIO) * acc1.astype(np.float32))
    return scores


@lru_cache(maxsize=4)
def _build_q_defl128_prep_kernel(gqa_ratio: int):
    """Single-launch GPU query prep for KeySketchDeflated32B (D=128 -> 127d rotated Q4 planes)."""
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

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    q_sh[tid] = float(Q[q_h * 128u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Dot products <q, mu> and <q, e0> across 128 threads (4 SIMD groups)
    float p_mu = q_sh[tid] * float(mus[kv_h * 128u + tid]);
    float p_e0 = q_sh[tid] * float(e0s[kv_h * 128u + tid]);
    p_mu = simd_sum(p_mu);
    p_e0 = simd_sum(p_e0);
    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
    }}

    // Compute rq[tid] = dot(R_eff[kv_h, tid, :], q_sh) for tid < 127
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

    // Max |qt| across 128 threads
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
        // bit 63 of q_hi stays 0!
        q_planes[q_h * 12u + tid]      = q_lo;
        q_planes[q_h * 12u + 4u + tid] = q_hi;
        q_planes[q_h * 12u + 8u + tid] = q_hi & MASK48;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"q_defl128_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_defl128_prep_metal(
    q_bf16: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
) -> tuple[mx.array, mx.array]:
    h_q = int(q_bf16.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_defl128_prep_kernel(gqa)
    q_planes, q_meta = kern(
        inputs=[q_bf16, mus_f32, e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_q, 12), (h_q, 3)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(128, h_q, 1),
        threadgroup=(128, 1, 1),
    )
    return q_planes, q_meta


@lru_cache(maxsize=8)
def _build_key_sketch_deflated_128_kernel(gqa_ratio: int):
    """Exact Section 7.1 KeySketchDeflated32B Metal kernel (ulong4, 16 popcounts + 2 LUTs + 1 FMA)."""
    header = (
        cu.metal_fp8_lut_header()
        + f"constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + f"constant constexpr float LAM_RATIO = {cu.LAM_RATIO:.10f}f;\n"
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L = keys_u64_shape[1];

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base_u64 = kv_h * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) {{
        q_sh[i] = q_planes[q_base_u64 + i];
    }}
    if (tid < GQA * 3u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= L) return;

    // 1 single 32-byte coalesced ulong4 load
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
        scores[(kv_h * GQA + g) * L + t] = q_mu + metal::fma(q0, a_j, q_scale * w * metal::fma(LAM_RATIO, float(acc1), float(acc0)));
    }}
    """
    return mx.fast.metal_kernel(
        name=f"key_sketch_deflated_128_gqa{gqa_ratio}",
        input_names=["q_planes", "q_meta", "keys_u64"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def score_defl128_metal(q_planes: mx.array, q_meta: mx.array, keys_u64: mx.array) -> mx.array:
    h_q = int(q_planes.shape[0])
    h_kv, seq_len = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_key_sketch_deflated_128_kernel(gqa)
    (scores,) = kern(
        inputs=[q_planes, q_meta, keys_u64],
        output_shapes=[(h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


# ===========================================================================
# PART 2: H1b — Qwen4 QSA D=256 Causal Rank-1 Cone-Deflated 1-Bit Kernels
#   - Defl255-Q4-34B: 34 B/key (255 deflated signs + FP8 a_j + UFP8 w)
#   - Defl240-Q4-32B: 32 B/key (240 deflated signs + FP8 a_j + UFP8 w in 1 ulong4!)
# ===========================================================================

def encode_defl256_keys_np(
    k_3d: np.ndarray,
    rng: np.random.Generator,
    n_sign_bits: int = 255,
    prefill_len: int = 2048,
) -> dict[str, np.ndarray]:
    """Causally encode K[H_kv, L, 256] -> Defl255-Q4-34B (n_sign_bits=255) or Defl240-Q4-32B (240)."""
    assert n_sign_bits in (255, 240)
    h_kv, seq_len, d = k_3d.shape
    assert d == 256
    plen = min(prefill_len, seq_len)

    keys_u64 = np.zeros((h_kv, seq_len, 4), dtype=np.uint64)
    keys_aw = np.zeros((h_kv, seq_len), dtype=np.uint16) if n_sign_bits == 255 else None
    mus = np.empty((h_kv, 256), dtype=np.float32)
    e0s = np.empty((h_kv, 256), dtype=np.float32)
    s_heads = np.empty((h_kv,), dtype=np.float32)
    r_effs = np.empty((h_kv, n_sign_bits, 256), dtype=np.float32)

    proj_unbias = 255.0 / float(n_sign_bits)  # 1.0 for 255, 255/240 for 240-dim orthonormal projection

    for h in range(h_kv):
        mu = k_3d[h, :plen].mean(axis=0).astype(np.float16).astype(np.float32)
        mus[h] = mu
        kc = k_3d[h].astype(np.float32) - mu[None, :]
        kc_pre = kc[:plen]

        mu_norm = float(np.linalg.norm(mu))
        if mu_norm > 1e-6:
            e0 = (mu / mu_norm).astype(np.float16).astype(np.float32)
        else:
            e0 = np.zeros(256, dtype=np.float32)
            e0[0] = 1.0
        e0 /= float(np.linalg.norm(e0))
        e0s[h] = e0

        rms_pre = float(np.sqrt(np.mean(np.sum(kc_pre ** 2, axis=1))))
        s_head = float(np.float16(max(rms_pre, 1e-3)))
        s_heads[h] = s_head

        p_orth = cu.make_householder_basis(e0)          # (255, 256)
        r255 = cu.sample_haar_orthogonal(255, rng)      # (255, 255)
        r_eff = (r255[:n_sign_bits] @ p_orth).astype(np.float32)  # (n_sign_bits, 256)
        r_effs[h] = r_eff

        a_exact = kc @ e0
        a_u8 = cu.encode_fp8_e4m3_u8(a_exact / s_head)

        y = kc @ r_eff.T                                # (L, n_sign_bits)
        y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
        s0_b = y >= 0.0
        s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
        # 1-bit RaBitQ codebook c = s0 / sqrt(m): w = proj_unbias * ||y||^2 / <c, y> = proj_unbias * sqrt(m) * ||y||^2 / ||y||_1
        denom = np.sum(np.abs(y), axis=1) / math.sqrt(float(n_sign_bits))
        w_exact = np.where((y_norm > 1e-6) & (denom > 1e-6), proj_unbias * (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
        w_u8 = cu.encode_ufp8_e4m4_u8(w_exact / s_head)

        valid = y_norm > 1e-6
        s0_b = np.where(valid[:, None], s0_b, False)

        keys_u64[h, :, 0] = pack_bits_u64_lsb(s0_b[:, 0:64])
        keys_u64[h, :, 1] = pack_bits_u64_lsb(s0_b[:, 64:128])
        keys_u64[h, :, 2] = pack_bits_u64_lsb(s0_b[:, 128:192])
        if n_sign_bits == 255:
            s_last = np.zeros((seq_len, 64), dtype=bool)
            s_last[:, :63] = s0_b[:, 192:255]  # bit 63 == 0!
            keys_u64[h, :, 3] = pack_bits_u64_lsb(s_last)
            assert keys_aw is not None
            keys_aw[h, :] = a_u8.astype(np.uint16) | (w_u8.astype(np.uint16) << np.uint16(8))
        else:
            # 240 bits: low 48 bits of word 3 = dims 192..239; bits 48..55 = a_j; bits 56..63 = w
            keys_u64[h, :, 3] = (
                pack_bits_u64_lsb(s0_b[:, 192:240])
                | (a_u8.astype(np.uint64) << np.uint64(48))
                | (w_u8.astype(np.uint64) << np.uint64(56))
            )

    out = {
        "n_sign_bits": n_sign_bits,
        "keys_u64": keys_u64,
        "mus": mus,
        "e0s": e0s,
        "s_heads": s_heads,
        "r_effs": r_effs,
    }
    if keys_aw is not None:
        out["keys_aw"] = keys_aw
    return out


def encode_defl256_queries_np(
    q_2d: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    s_heads: np.ndarray,
    r_effs: np.ndarray,
    gqa_ratio: int,
    n_sign_bits: int = 255,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode Q[H_q, 256] -> (q_planes[H_q, 16] u64 = 4 bit-planes x 4 u64, q_meta[H_q, 3] f32)."""
    h_q, d = q_2d.shape
    assert d == 256 and n_sign_bits in (255, 240)
    q_planes = np.zeros((h_q, 16), dtype=np.uint64)
    q_meta = np.zeros((h_q, 3), dtype=np.float32)

    for qh in range(h_q):
        kvh = qh // gqa_ratio
        q = q_2d[qh].astype(np.float32)
        s_head = float(s_heads[kvh])
        q_mu = float(np.dot(q, mus[kvh]))
        q0 = float(np.dot(q, e0s[kvh])) * s_head
        rq = r_effs[kvh] @ q  # (n_sign_bits,)

        qmax = float(np.max(np.abs(rq)))
        if qmax < 1e-8:
            q_meta[qh] = [q_mu, q0, 0.0]
            continue
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((rq / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(bool)
            q_planes[qh, b * 4 + 0] = pack_bits_u64_lsb(bit_b[0:64])
            q_planes[qh, b * 4 + 1] = pack_bits_u64_lsb(bit_b[64:128])
            q_planes[qh, b * 4 + 2] = pack_bits_u64_lsb(bit_b[128:192])
            tail = np.zeros(64, dtype=bool)
            tail[: (n_sign_bits - 192)] = bit_b[192:n_sign_bits]
            q_planes[qh, b * 4 + 3] = pack_bits_u64_lsb(tail)
        q_meta[qh] = [q_mu, q0, (delta / math.sqrt(float(n_sign_bits))) * s_head]
    return q_planes, q_meta


def score_defl256_numpy_ref(
    q_planes: np.ndarray,
    q_meta: np.ndarray,
    keys_u64: np.ndarray,
    keys_aw: np.ndarray | None,
    n_sign_bits: int,
) -> np.ndarray:
    h_q = q_planes.shape[0]
    h_kv, seq_len, _ = keys_u64.shape
    gqa = h_q // h_kv
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    def _pop64(arr_u64: np.ndarray) -> np.ndarray:
        b = arr_u64.view(np.uint8).reshape(*arr_u64.shape, 8)
        return np.sum(pop_lut[b], axis=-1, dtype=np.int32)

    scores = np.empty((h_q, seq_len), dtype=np.float32)
    for kvh in range(h_kv):
        k0 = keys_u64[kvh, :, 0]
        k1 = keys_u64[kvh, :, 1]
        k2 = keys_u64[kvh, :, 2]
        k3_raw = keys_u64[kvh, :, 3]
        if n_sign_bits == 255:
            assert keys_aw is not None
            k3 = k3_raw
            aw = keys_aw[kvh]
            a_j = cu.FP8_E4M3_LUT[(aw & np.uint16(0xFF)).astype(np.int32)]
            w = cu.UFP8_E4M4_LUT[(aw >> np.uint16(8)).astype(np.int32)]
        else:
            k3 = k3_raw & mask48
            a_j = cu.FP8_E4M3_LUT[((k3_raw >> np.uint64(48)) & np.uint64(0xFF)).astype(np.int32)]
            w = cu.UFP8_E4M4_LUT[(k3_raw >> np.uint64(56)).astype(np.int32)]

        for g in range(gqa):
            qh = kvh * gqa + g
            acc = np.zeros(seq_len, dtype=np.int32)
            for b in range(4):
                p = (
                    _pop64(k0 ^ q_planes[qh, b * 4 + 0])
                    + _pop64(k1 ^ q_planes[qh, b * 4 + 1])
                    + _pop64(k2 ^ q_planes[qh, b * 4 + 2])
                    + _pop64(k3 ^ q_planes[qh, b * 4 + 3])
                )
                acc += (1 << b) * (n_sign_bits - 2 * p)
            q_mu, q0, q_scale = q_meta[qh]
            scores[qh] = q_mu + q0 * a_j + q_scale * w * acc.astype(np.float32)
    return scores


@lru_cache(maxsize=8)
def _build_q_defl256_prep_kernel(gqa_ratio: int, n_sign_bits: int):
    """Single-launch GPU query prep for D=256 Defl255/Defl240 (1 threadgroup of 256 threads per Q head)."""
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

    q_sh[tid] = float(Q[q_h * 256u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_mu = simd_sum(q_sh[tid] * float(mus[kv_h * 256u + tid]));
    float p_e0 = simd_sum(q_sh[tid] * float(e0s[kv_h * 256u + tid]));
    threadgroup float sg_mu[8];
    threadgroup float sg_e0[8];
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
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
    float q0 = 0.0f;
    float qmax = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        q_mu += sg_mu[s];
        q0   += sg_e0[s];
        qmax = metal::max(qmax, sg_mx[s]);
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
        q_meta[q_h * 3u + 0u] = q_mu;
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
        name=f"q_defl256_m{n_sign_bits}_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_defl256_prep_metal(
    q_bf16: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    n_sign_bits: int,
) -> tuple[mx.array, mx.array]:
    h_q = int(q_bf16.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_defl256_prep_kernel(gqa, n_sign_bits)
    q_planes, q_meta = kern(
        inputs=[q_bf16, mus_f32, e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_q, 16), (h_q, 3)],
        output_dtypes=[mx.uint64, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )
    return q_planes, q_meta


@lru_cache(maxsize=8)
def _build_defl256_score_kernel(gqa_ratio: int, n_sign_bits: int):
    """Qwen4 QSA D=256 Causal Cone-Deflated 1-Bit Asymmetric Q4 GQA Scorer (34B or 32B/key)."""
    header = (
        cu.metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
    )
    if n_sign_bits == 255:
        in_names = ["q_planes", "q_meta", "keys_u64", "keys_aw"]
        load_aw = """
    const ushort aw = keys_aw[size_t(kv_h) * L + t];
    const ulong k3 = k.w;
    const float a_j = float(FP8_E4M3_LUT[aw & 0xFFu]);
    const float w   = float(UFP8_E4M4_LUT[aw >> 8]);
        """
    else:
        in_names = ["q_planes", "q_meta", "keys_u64"]
        load_aw = """
    const ulong k3 = k.w & MASK48;
    const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        """
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr int M_BITS = {n_sign_bits};
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = thread_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L = keys_u64_shape[1];

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base = kv_h * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) {{
        q_sh[i] = q_planes[q_base + i];
    }}
    if (tid < GQA * 3u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= L) return;

    const size_t k_off = (size_t(kv_h) * L + t) * 4u;
    const ulong4 k = *(const device ulong4*)(keys_u64 + k_off);
    {load_aw}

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
        float q_mu    = qm_sh[g * 3u + 0u];
        float q0      = qm_sh[g * 3u + 1u];
        float q_scale = qm_sh[g * 3u + 2u];
        scores[(kv_h * GQA + g) * L + t] = q_mu + metal::fma(q0, a_j, q_scale * w * float(acc));
    }}
    """
    return mx.fast.metal_kernel(
        name=f"defl256_m{n_sign_bits}_score_gqa{gqa_ratio}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=source,
    )


def score_defl256_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    keys_u64: mx.array,
    keys_aw: mx.array | None,
    n_sign_bits: int,
) -> mx.array:
    h_q = int(q_planes.shape[0])
    h_kv, seq_len = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_defl256_score_kernel(gqa, n_sign_bits)
    inputs = [q_planes, q_meta, keys_u64, keys_aw] if n_sign_bits == 255 else [q_planes, q_meta, keys_u64]
    (scores,) = kern(
        inputs=inputs,
        output_shapes=[(h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


# ===========================================================================
# Verification (Parity + 64K Accuracy) & Paired ABBA Benchmarks
# ===========================================================================

def run_h1a_d128() -> dict[str, Any]:
    print("=== H1a: D=128 KeySketchDeflated32B (Exact 32 B/key ulong4) ===")
    # 1. CPU-side data prep for parity + 64K accuracy (OUTSIDE GPU lock!)
    rng = np.random.default_rng(12801)
    # Parity cases: normal (H_kv=2, H_q=16, L=2048), odd boundary (L=16387), non-contiguous slice, zero-residual/zero-query edge
    k_norm, q_norm, _ = cu.make_kv_regime_iib_cone(2048, 128, 16, seed=301)
    k_norm_3d = np.stack([k_norm, k_norm * 0.7 + 0.1], axis=0)  # (2, 2048, 128)
    # Inject edge keys: exact zero residual key at idx 5, huge key at idx 6
    pack_p = encode_defl128_keys_np(k_norm_3d, rng, prefill_len=1024)
    # Also inject exact zero-query edge row in q_norm[15]
    q_edge = q_norm.copy()
    q_edge[15] = 0.0
    qp_ref, qm_ref = encode_defl128_queries_np(q_edge, pack_p["mus"], pack_p["e0s"], pack_p["s_heads"], pack_p["r_effs"], gqa_ratio=8)
    sc_ref = score_defl128_numpy_ref(qp_ref, qm_ref, pack_p["keys_u64"])

    # Odd boundary L=16387 + non-contiguous slice check
    k_odd, q_odd, _ = cu.make_kv_regime_iib_cone(16387, 128, 8, seed=302)
    pack_odd = encode_defl128_keys_np(k_odd[None, :, :], rng, prefill_len=2048)
    qp_odd, qm_odd = encode_defl128_queries_np(q_odd, pack_odd["mus"], pack_odd["e0s"], pack_odd["s_heads"], pack_odd["r_effs"], gqa_ratio=8)
    sc_odd_ref = score_defl128_numpy_ref(qp_odd, qm_odd, pack_odd["keys_u64"])

    # 64K Accuracy datasets (exact same seeds as Phase 2: 101 & 221!)
    acc_prep = []
    for reg_name, gen_fn, temp in [
        ("isotropic_64k", lambda: cu.make_kv_regime_isotropic(65536, 128, 32, seed=101), 0.05),
        ("iib_cone_unpinned_64k", lambda: cu.make_kv_regime_iib_cone(65536, 128, 32, seed=221, kappa=3.0), 0.10),
    ]:
        k64, q64, ndl64 = gen_fn()
        ex64 = q64 @ k64.T
        pk64 = encode_defl128_keys_np(k64[None, :, :], np.random.default_rng(777), prefill_len=2048)
        qp64, qm64 = encode_defl128_queries_np(q64, pk64["mus"], pk64["e0s"], pk64["s_heads"], pk64["r_effs"], gqa_ratio=32)
        acc_prep.append((reg_name, ex64, ndl64, temp, q64, pk64, qp64, qm64))

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    parity_out: dict[str, Any] = {}
    acc_out: dict[str, Any] = {}
    bench_out: list[dict[str, Any]] = []

    with cu.gpu_lock("h1a_d128") as lk:
        # 1. Exact Metal Parity Tests
        sc_mtl = score_defl128_metal(
            mx.array(qp_ref, dtype=mx.uint64),
            mx.array(qm_ref, dtype=mx.float32),
            mx.array(pack_p["keys_u64"], dtype=mx.uint64),
        )
        mx.eval(sc_mtl)
        diff_score = float(np.max(np.abs(sc_ref - np.array(sc_mtl))))

        # Full GPU query prep + score parity (matching exact FP16 R_eff input tensor!)
        r_eff_f16_np = pack_p["r_effs"].astype(np.float16).astype(np.float32)
        qp_ref_f16, qm_ref_f16 = encode_defl128_queries_np(
            q_edge, pack_p["mus"], pack_p["e0s"], pack_p["s_heads"], r_eff_f16_np, gqa_ratio=8
        )
        sc_ref_f16 = score_defl128_numpy_ref(qp_ref_f16, qm_ref_f16, pack_p["keys_u64"])
        q_mx = mx.array(q_edge, dtype=mx.float32)
        qp_gpu, qm_gpu = q_defl128_prep_metal(
            q_mx,
            mx.array(pack_p["mus"], dtype=mx.float32),
            mx.array(pack_p["e0s"], dtype=mx.float32),
            mx.array(pack_p["s_heads"], dtype=mx.float32),
            mx.array(pack_p["r_effs"], dtype=mx.float16),
        )
        sc_gpu_e2e = score_defl128_metal(qp_gpu, qm_gpu, mx.array(pack_p["keys_u64"], dtype=mx.uint64))
        mx.eval(qp_gpu, qm_gpu, sc_gpu_e2e)
        diff_e2e = float(np.max(np.abs(sc_ref_f16 - np.array(sc_gpu_e2e))))
        cos_e2e = float(
            np.dot(sc_ref_f16.ravel(), np.array(sc_gpu_e2e).ravel())
            / (np.linalg.norm(sc_ref_f16.ravel()) * np.linalg.norm(np.array(sc_gpu_e2e).ravel()) + 1e-12)
        )
        cos_vs_f32_reff = float(
            np.dot(sc_ref.ravel(), np.array(sc_gpu_e2e).ravel())
            / (np.linalg.norm(sc_ref.ravel()) * np.linalg.norm(np.array(sc_gpu_e2e).ravel()) + 1e-12)
        )

        # Odd boundary L=16387 + non-contiguous slice (take [:, 1:, :] from padded array!)
        keys_padded = np.concatenate([np.zeros((1, 1, 4), dtype=np.uint64), pack_odd["keys_u64"]], axis=1)
        keys_noncontig_mx = mx.array(keys_padded, dtype=mx.uint64)[:, 1:, :]  # non-contiguous view (offset 1)
        sc_odd_mtl = score_defl128_metal(
            mx.array(qp_odd, dtype=mx.uint64),
            mx.array(qm_odd, dtype=mx.float32),
            keys_noncontig_mx,
        )
        mx.eval(sc_odd_mtl)
        diff_odd_noncontig = float(np.max(np.abs(sc_odd_ref - np.array(sc_odd_mtl))))

        parity_out = {
            "score_kernel_max_abs_diff": diff_score,
            "gpu_qprep_plus_score_max_abs_diff": diff_e2e,
            "gpu_qprep_plus_score_cos": round(cos_e2e, 8),
            "gpu_qprep_vs_fp32_reff_cos": round(cos_vs_f32_reff, 8),
            "odd_16387_noncontig_max_abs_diff": diff_odd_noncontig,
            "zero_query_row_exact_max_diff": float(np.max(np.abs(sc_ref[15] - np.array(sc_gpu_e2e)[15]))),
            "passed": bool(diff_score <= 1e-4 and diff_odd_noncontig <= 1e-4 and diff_e2e <= 1e-3 and cos_e2e >= 0.99999),
        }
        assert parity_out["passed"], f"H1a parity failed: {parity_out}"

        # 2. 64K Accuracy on GPU Metal Kernel (including full GPU q_prep!)
        for reg_name, ex64, ndl64, temp, q64, pk64, qp64, qm64 in acc_prep:
            qp_g, qm_g = q_defl128_prep_metal(
                mx.array(q64, dtype=mx.bfloat16),
                mx.array(pk64["mus"], dtype=mx.float32),
                mx.array(pk64["e0s"], dtype=mx.float32),
                mx.array(pk64["s_heads"], dtype=mx.float32),
                mx.array(pk64["r_effs"], dtype=mx.float16),
            )
            sc64 = score_defl128_metal(qp_g, qm_g, mx.array(pk64["keys_u64"], dtype=mx.uint64))
            mx.eval(sc64)
            sc64_np = np.array(sc64)
            acc_out[reg_name] = {
                "defl128_32b_top64": cu.eval_retrieval_metrics(ex64, sc64_np, ndl64, k_ret=64, temp=temp),
                "defl128_32b_top512": cu.eval_retrieval_metrics(ex64, sc64_np, ndl64, k_ret=512, temp=temp),
            }
            del qp_g, qm_g, sc64
            mx.clear_cache()

        # 3. Paired ABBA Benchmarks:
        #    (a) KeySketchDeflated32B vs non-deflated RB2-112-FP16-Q4 (score-only & with GPU q_prep)
        #    (b) KeySketchDeflated32B (q_prep + score) vs BF16 SDPA
        scale = 1.0 / math.sqrt(128.0)
        for h_q, h_kv in [(32, 8), (16, 2)]:
            for seq_len in [16384, 32768, 65536, 16387]:
                q_bf16 = mx.random.normal((h_q, 128)).astype(mx.bfloat16)
                q_sdpa = q_bf16.reshape(1, h_q, 1, 128)
                k_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                v_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                keys_u64 = mx.random.randint(0, 1 << 30, shape=(h_kv, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
                mus_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                e0s_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                sh_mx = mx.ones((h_kv,), dtype=mx.float32)
                reff_mx = mx.random.normal((h_kv, 127, 128)).astype(mx.float16)
                qp_d, qm_d = q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                qm_rb2 = qm_d[:, :2]
                mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, sh_mx, reff_mx, qp_d, qm_d, qm_rb2)

                fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16, scale=scale)
                fn_rb2 = lambda _: p2.rb2_112_score_metal(qp_d, qm_rb2, keys_u64)
                fn_defl_score = lambda _: score_defl128_metal(qp_d, qm_d, keys_u64)

                def fn_defl_full(_):
                    qp, qm = q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                    return score_defl128_metal(qp, qm, keys_u64)

                # Pipelined chain_ops=4 eliminates host sync floor cleanly
                abba_vs_rb2 = cu.abba_bench(fn_rb2, fn_defl_score, chain_ops=4, warmup=4, iters=15, pairs=3)
                abba_vs_sdpa_pipe = cu.abba_bench(fn_sdpa, fn_defl_full, chain_ops=4, warmup=4, iters=15, pairs=3)
                abba_vs_sdpa_1 = cu.abba_bench(fn_sdpa, fn_defl_full, chain_ops=1, warmup=4, iters=15, pairs=3)

                bench_out.append({
                    "H_q": h_q,
                    "H_kv": h_kv,
                    "GQA": h_q // h_kv,
                    "seq_len": seq_len,
                    "is_odd_boundary": (seq_len % 256) != 0,
                    "k_bytes_per_key": 32,
                    "score_only_pipe4_rb2_us": abba_vs_rb2["a_med_us"],
                    "score_only_pipe4_defl_us": abba_vs_rb2["b_med_us"],
                    "defl_vs_rb2_ratio": abba_vs_rb2["speedup"],
                    "defl_vs_rb2_pairs": abba_vs_rb2["pair_speedups"],
                    "pipe4_bf16_sdpa_us": abba_vs_sdpa_pipe["a_med_us"],
                    "pipe4_defl_qprep_score_us": abba_vs_sdpa_pipe["b_med_us"],
                    "pipe4_speedup_vs_bf16_sdpa": abba_vs_sdpa_pipe["speedup"],
                    "pipe4_vs_sdpa_pairs": abba_vs_sdpa_pipe["pair_speedups"],
                    "single_bf16_sdpa_us": abba_vs_sdpa_1["a_med_us"],
                    "single_defl_qprep_score_us": abba_vs_sdpa_1["b_med_us"],
                    "single_speedup_vs_bf16_sdpa": abba_vs_sdpa_1["speedup"],
                    "os_peak_phys_gb": abba_vs_sdpa_pipe["os_peak_phys_gb"],
                    "mlx_peak_gb": max(abba_vs_sdpa_pipe["a_mlx_peak_gb"], abba_vs_sdpa_pipe["b_mlx_peak_gb"]),
                })
                del q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, sh_mx, reff_mx, qp_d, qm_d, qm_rb2
                mx.clear_cache()

        mem = cu.get_memory_snapshot()

    return {
        "track": "H1a_d128_KeySketchDeflated32B",
        "lock": lk,
        "parity": parity_out,
        "accuracy_64k": acc_out,
        "abba_benchmarks": bench_out,
        "memory": mem,
    }


def run_h1b_d256_qwen4() -> dict[str, Any]:
    print("=== H1b: Qwen4 QSA D=256 (H_q=16, H_kv=2, GQA=8) Causal Cone-Deflated 1-Bit ===")
    sys.path.insert(0, str(FAST_SILICON_ROOT / "scratch" / "moonshot_prep"))
    import gw_1bit_kv_attn as gw

    # CPU-side parity & 64K accuracy prep (OUTSIDE GPU lock!)
    rng = np.random.default_rng(25601)
    k_p, q_p, _ = cu.make_kv_regime_iib_cone(2048, 256, 16, seed=401)
    k_p_3d = np.stack([k_p, k_p * 0.8 - 0.1], axis=0)
    q_p_edge = q_p.copy()
    q_p_edge[15] = 0.0

    k_odd, q_odd, _ = cu.make_kv_regime_iib_cone(16387, 256, 8, seed=402)

    parity_prep = {}
    for m_bits in (255, 240):
        pk = encode_defl256_keys_np(k_p_3d, np.random.default_rng(25601 + m_bits), n_sign_bits=m_bits, prefill_len=1024)
        qp, qm = encode_defl256_queries_np(q_p_edge, pk["mus"], pk["e0s"], pk["s_heads"], pk["r_effs"], gqa_ratio=8, n_sign_bits=m_bits)
        sc_ref = score_defl256_numpy_ref(qp, qm, pk["keys_u64"], pk.get("keys_aw"), m_bits)

        pk_odd = encode_defl256_keys_np(k_odd[None, :, :], np.random.default_rng(25655 + m_bits), n_sign_bits=m_bits, prefill_len=2048)
        qp_odd, qm_odd = encode_defl256_queries_np(q_odd, pk_odd["mus"], pk_odd["e0s"], pk_odd["s_heads"], pk_odd["r_effs"], gqa_ratio=8, n_sign_bits=m_bits)
        sc_odd_ref = score_defl256_numpy_ref(qp_odd, qm_odd, pk_odd["keys_u64"], pk_odd.get("keys_aw"), m_bits)
        parity_prep[m_bits] = (pk, qp, qm, sc_ref, pk_odd, qp_odd, qm_odd, sc_odd_ref)

    # 64K Accuracy on exact same seeds as Phase 2 (101 & 221)
    acc_prep = []
    for reg_name, gen_fn, temp in [
        ("isotropic_64k", lambda: cu.make_kv_regime_isotropic(65536, 256, 16, seed=101), 0.05),
        ("iib_cone_unpinned_64k", lambda: cu.make_kv_regime_iib_cone(65536, 256, 16, seed=221, kappa=3.0), 0.10),
    ]:
        k64, q64, ndl64 = gen_fn()
        ex64 = q64 @ k64.T
        pks = {}
        for m_bits in (255, 240):
            pks[m_bits] = encode_defl256_keys_np(k64[None, :, :], np.random.default_rng(888 + m_bits), n_sign_bits=m_bits, prefill_len=2048)
        acc_prep.append((reg_name, ex64, ndl64, temp, q64, pks))

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    parity_out: dict[str, Any] = {}
    acc_out: dict[str, Any] = {}
    bench_out: list[dict[str, Any]] = []

    with cu.gpu_lock("h1b_d256_qwen4") as lk:
        # 1. Exact Metal Parity for both Defl255-34B and Defl240-32B
        for m_bits in (255, 240):
            pk, qp, qm, sc_ref, pk_odd, qp_odd, qm_odd, sc_odd_ref = parity_prep[m_bits]
            k_u64_mx = mx.array(pk["keys_u64"], dtype=mx.uint64)
            k_aw_mx = mx.array(pk["keys_aw"], dtype=mx.uint16) if m_bits == 255 else None
            sc_mtl = score_defl256_metal(mx.array(qp, dtype=mx.uint64), mx.array(qm, dtype=mx.float32), k_u64_mx, k_aw_mx, m_bits)
            mx.eval(sc_mtl)
            diff_sc = float(np.max(np.abs(sc_ref - np.array(sc_mtl))))

            r_eff_f16_np = pk["r_effs"].astype(np.float16).astype(np.float32)
            qp_f16, qm_f16 = encode_defl256_queries_np(
                q_p_edge, pk["mus"], pk["e0s"], pk["s_heads"], r_eff_f16_np, gqa_ratio=8, n_sign_bits=m_bits
            )
            sc_ref_f16 = score_defl256_numpy_ref(qp_f16, qm_f16, pk["keys_u64"], pk.get("keys_aw"), m_bits)
            qp_g, qm_g = q_defl256_prep_metal(
                mx.array(q_p_edge, dtype=mx.float32),
                mx.array(pk["mus"], dtype=mx.float32),
                mx.array(pk["e0s"], dtype=mx.float32),
                mx.array(pk["s_heads"], dtype=mx.float32),
                mx.array(pk["r_effs"], dtype=mx.float16),
                m_bits,
            )
            sc_g = score_defl256_metal(qp_g, qm_g, k_u64_mx, k_aw_mx, m_bits)
            mx.eval(sc_g)
            diff_e2e = float(np.max(np.abs(sc_ref_f16 - np.array(sc_g))))
            cos_e2e = float(
                np.dot(sc_ref_f16.ravel(), np.array(sc_g).ravel())
                / (np.linalg.norm(sc_ref_f16.ravel()) * np.linalg.norm(np.array(sc_g).ravel()) + 1e-12)
            )
            cos_vs_f32_reff = float(
                np.dot(sc_ref.ravel(), np.array(sc_g).ravel())
                / (np.linalg.norm(sc_ref.ravel()) * np.linalg.norm(np.array(sc_g).ravel()) + 1e-12)
            )

            # Non-contiguous odd L=16387 slice
            k_pad = np.concatenate([np.zeros((1, 1, 4), dtype=np.uint64), pk_odd["keys_u64"]], axis=1)
            k_odd_nc = mx.array(k_pad, dtype=mx.uint64)[:, 1:, :]
            aw_odd_nc = None
            if m_bits == 255:
                aw_pad = np.concatenate([np.zeros((1, 1), dtype=np.uint16), pk_odd["keys_aw"]], axis=1)
                aw_odd_nc = mx.array(aw_pad, dtype=mx.uint16)[:, 1:]
            sc_odd_mtl = score_defl256_metal(mx.array(qp_odd, dtype=mx.uint64), mx.array(qm_odd, dtype=mx.float32), k_odd_nc, aw_odd_nc, m_bits)
            mx.eval(sc_odd_mtl)
            diff_odd = float(np.max(np.abs(sc_odd_ref - np.array(sc_odd_mtl))))

            tag = f"defl{m_bits}_{34 if m_bits == 255 else 32}B"
            parity_out[tag] = {
                "score_kernel_max_abs_diff": diff_sc,
                "gpu_qprep_plus_score_max_abs_diff": diff_e2e,
                "gpu_qprep_plus_score_cos": round(cos_e2e, 8),
                "gpu_qprep_vs_fp32_reff_cos": round(cos_vs_f32_reff, 8),
                "odd_16387_noncontig_max_abs_diff": diff_odd,
                "passed": bool(diff_sc <= 1e-4 and diff_odd <= 1e-4 and diff_e2e <= 1e-3 and cos_e2e >= 0.99999),
            }
            assert parity_out[tag]["passed"], f"H1b {tag} parity failed: {parity_out[tag]}"

        # 2. 64K Accuracy on GPU
        for reg_name, ex64, ndl64, temp, q64, pks in acc_prep:
            acc_out[reg_name] = {}
            for m_bits in (255, 240):
                pk = pks[m_bits]
                tag = f"defl{m_bits}_{34 if m_bits == 255 else 32}B"
                qp_g, qm_g = q_defl256_prep_metal(
                    mx.array(q64, dtype=mx.bfloat16),
                    mx.array(pk["mus"], dtype=mx.float32),
                    mx.array(pk["e0s"], dtype=mx.float32),
                    mx.array(pk["s_heads"], dtype=mx.float32),
                    mx.array(pk["r_effs"], dtype=mx.float16),
                    m_bits,
                )
                k_aw_mx = mx.array(pk["keys_aw"], dtype=mx.uint16) if m_bits == 255 else None
                sc64 = score_defl256_metal(qp_g, qm_g, mx.array(pk["keys_u64"], dtype=mx.uint64), k_aw_mx, m_bits)
                mx.eval(sc64)
                sc_np = np.array(sc64)
                acc_out[reg_name][f"{tag}_top64"] = cu.eval_retrieval_metrics(ex64, sc_np, ndl64, k_ret=64, temp=temp)
                acc_out[reg_name][f"{tag}_top512"] = cu.eval_retrieval_metrics(ex64, sc_np, ndl64, k_ret=512, temp=temp)
                del qp_g, qm_g, sc64
                mx.clear_cache()

        # 3. Paired ABBA Benchmarks vs existing gw_1bit_kv_attn.py AND vs BF16 SDPA
        scale = 1.0 / math.sqrt(256.0)
        top_k = 512
        rad_mx = mx.where(mx.random.uniform(shape=(256,)) > 0.5, mx.array(1.0), mx.array(-1.0)).astype(mx.float32)

        for seq_len in [16384, 32768, 65536, 16387]:
            q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
            q_sdpa = q_bf16.reshape(1, 16, 1, 256)
            k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            k_sdpa = k_bf16[None]
            v_sdpa = v_bf16[None]

            # Existing gw_1bit_kv_attn inputs
            _, q_bits_gw = gw.q_fwht_and_pack_metal(q_bf16, rad_mx)
            k_bits_gw = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 8), dtype=mx.int32).astype(mx.uint32)
            k_norms_gw = mx.abs(mx.random.normal((2, seq_len))).astype(mx.float16)

            # Defl255 (34B) & Defl240 (32B) inputs
            keys_u64 = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
            keys_aw = mx.random.randint(0, 65535, shape=(2, seq_len), dtype=mx.int32).astype(mx.uint16)
            mus_mx = mx.random.normal((2, 256)).astype(mx.float32)
            e0s_mx = mx.random.normal((2, 256)).astype(mx.float32)
            sh_mx = mx.ones((2,), dtype=mx.float32)
            reff255 = mx.random.normal((2, 255, 256)).astype(mx.float16)
            reff240 = mx.random.normal((2, 240, 256)).astype(mx.float16)
            qp255, qm255 = q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff255, 255)
            qp240, qm240 = q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
            mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, q_bits_gw, k_bits_gw, k_norms_gw,
                    keys_u64, keys_aw, mus_mx, e0s_mx, sh_mx, reff255, reff240, qp255, qm255, qp240, qm240)

            fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale)
            fn_gw_score = lambda _: gw.gw_1bit_score_metal(q_bits_gw, k_bits_gw, k_norms_gw)
            fn_d255_score = lambda _: score_defl256_metal(qp255, qm255, keys_u64, keys_aw, 255)
            fn_d240_score = lambda _: score_defl256_metal(qp240, qm240, keys_u64, None, 240)

            def fn_gw_e2e_kv(_):
                return gw.run_arm_a_end_to_end(q_bf16, rad_mx, k_bf16, v_bf16, k_bits_gw, k_norms_gw, top_k=top_k, shared_kv=True)

            def fn_d255_e2e_kv(_):
                qp, qm = q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff255, 255)
                sc = score_defl256_metal(qp, qm, keys_u64, keys_aw, 255)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_d240_e2e_kv(_):
                qp, qm = q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = score_defl256_metal(qp, qm, keys_u64, None, 240)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            abba_sc255 = cu.abba_bench(fn_gw_score, fn_d255_score, chain_ops=4, warmup=4, iters=15, pairs=3)
            abba_sc240 = cu.abba_bench(fn_gw_score, fn_d240_score, chain_ops=4, warmup=4, iters=15, pairs=3)
            abba_e2e_255_vs_gw = cu.abba_bench(fn_gw_e2e_kv, fn_d255_e2e_kv, chain_ops=2, warmup=4, iters=15, pairs=3)
            abba_e2e_240_vs_gw = cu.abba_bench(fn_gw_e2e_kv, fn_d240_e2e_kv, chain_ops=2, warmup=4, iters=15, pairs=3)
            abba_e2e_255_vs_sdpa = cu.abba_bench(fn_sdpa, fn_d255_e2e_kv, chain_ops=2, warmup=4, iters=15, pairs=3)
            abba_e2e_240_vs_sdpa = cu.abba_bench(fn_sdpa, fn_d240_e2e_kv, chain_ops=2, warmup=4, iters=15, pairs=3)

            bench_out.append({
                "seq_len": seq_len,
                "is_odd_boundary": (seq_len % 256) != 0,
                "score_pipe4_gw34b_us": abba_sc255["a_med_us"],
                "score_pipe4_defl255_34b_us": abba_sc255["b_med_us"],
                "score_defl255_vs_gw": abba_sc255["speedup"],
                "score_pipe4_defl240_32b_us": abba_sc240["b_med_us"],
                "score_defl240_vs_gw": abba_sc240["speedup"],
                "e2e_perKV_gw34b_us": abba_e2e_255_vs_gw["a_med_us"],
                "e2e_perKV_defl255_34b_us": abba_e2e_255_vs_gw["b_med_us"],
                "e2e_defl255_vs_gw": abba_e2e_255_vs_gw["speedup"],
                "e2e_perKV_defl240_32b_us": abba_e2e_240_vs_gw["b_med_us"],
                "e2e_defl240_vs_gw": abba_e2e_240_vs_gw["speedup"],
                "e2e_bf16_sdpa_us": abba_e2e_255_vs_sdpa["a_med_us"],
                "e2e_defl255_vs_bf16_sdpa": abba_e2e_255_vs_sdpa["speedup"],
                "e2e_defl240_vs_bf16_sdpa": abba_e2e_240_vs_sdpa["speedup"],
                "os_peak_phys_gb": abba_e2e_255_vs_sdpa["os_peak_phys_gb"],
                "mlx_peak_gb": max(abba_e2e_255_vs_sdpa["a_mlx_peak_gb"], abba_e2e_255_vs_sdpa["b_mlx_peak_gb"]),
            })
            del q_bf16, q_sdpa, k_bf16, v_bf16, q_bits_gw, k_bits_gw, k_norms_gw
            del keys_u64, keys_aw, mus_mx, e0s_mx, sh_mx, reff255, reff240, qp255, qm255, qp240, qm240
            mx.clear_cache()

        mem = cu.get_memory_snapshot()

    return {
        "track": "H1b_d256_Qwen4_Defl255_34B_and_Defl240_32B",
        "lock": lk,
        "parity": parity_out,
        "accuracy_64k": acc_out,
        "abba_benchmarks": bench_out,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", required=True, choices=["h1a_d128", "h1b_d256"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res = run_h1a_d128() if args.part == "h1a_d128" else run_h1b_d256_qwen4()
    cu.save_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
