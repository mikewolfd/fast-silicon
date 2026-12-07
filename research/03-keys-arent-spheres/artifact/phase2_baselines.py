#!/usr/bin/env python3
"""Phase 2 Measurement-First Baselines (Hard Gate) on Apple M4 Pro.

Modes (each run in a fresh isolated subprocess acquiring /tmp/m4_gpu_validation.lock):
  - roofline      : Effective M4 Pro DRAM BW (copy & MLX 4-bit GEMV)
  - fs4ihr_d256   : Existing gw_1bit_kv_attn.py (D=256, GQA=8, L=16K/32K/64K/16387)
                    latency, memory, AND Isotropic + II-B Cone accuracy
  - fs4ihr_d128   : Non-deflated RB2-112-FP16-Q4 (D=128, 32 B/key) vs BF16 SDPA
                    latency, memory, AND Isotropic + II-B Cone accuracy
  - fsnruz_moe    : Qwen4 MoE (E=256, K=512, N=2048, B=1 & B=8) full MLP triple
                    (native MLX 4-bit gather_qmm vs colskip_downproj + skewed stress)
  - fsnruz_dense  : Dense LLM MLP (d=4096, d_ff=14336, B=1) full MLP triple
                    (native MLX 4-bit quantized_matmul + down-only colskip ceiling)
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

SANDBOX = Path(__file__).resolve().parent
if str(SANDBOX) not in sys.path:
    sys.path.insert(0, str(SANDBOX))

import common_utils as cu

import os
FAST_SILICON_ROOT = Path(os.environ.get("FAST_SILICON_ROOT", str(Path(__file__).resolve().parents[3])))


# ---------------------------------------------------------------------------
# Baseline D=128 Non-Deflated RB2-112-FP16-Q4 Metal Kernel (32 B/key exact ulong4)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_rb2_112_fp16_q4_kernel(gqa_ratio: int):
    """Exact 32 B/key (ulong4) non-deflated RB2-112-FP16-Q4 GQA scorer.

    Layout per key (4 x uint64 = 32 bytes):
      k.x = s0_lo   (64 Plane-0 sign bits, dims 0..63)
      k.y = s0_hi   (64 Plane-0 sign bits, dims 64..127)
      k.z = s1_lo   (64 Plane-1 mag bits,  dims 0..63)
      k.w = s1_hi_w (bits [0..47]: Plane-1 mag bits dims 64..111;
                     bits [48..63]: IEEE FP16 half w_tilde)
    """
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
    const uint L = keys_u64_shape[1];

    // Load GQA query planes into threadgroup SRAM:
    // q_planes layout: [H_q, 12] uint64 -> per head: q_lo[0..3], q_hi[0..3], q_hi_m[0..3]
    // q_meta   layout: [H_q, 2]  float  -> per head: q_mu, q_scale
    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 2u];
    const uint q_base_u64 = kv_h * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) {{
        q_sh[i] = q_planes[q_base_u64 + i];
    }}
    if (tid < GQA * 2u) {{
        qm_sh[tid] = q_meta[kv_h * GQA * 2u + tid];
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
        scores[(kv_h * GQA + g) * L + t] = q_mu + q_scale * w * metal::fma(LAM_RATIO, float(acc1), float(acc0));
    }}
    """
    return mx.fast.metal_kernel(
        name=f"rb2_112_fp16_q4_gqa{gqa_ratio}",
        input_names=["q_planes", "q_meta", "keys_u64"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def pack_bits_u64_lsb(bits_bool: np.ndarray) -> np.ndarray:
    """Pack boolean/0-1 array of shape (..., n_bits) (n_bits <= 64) LSB-first into uint64."""
    n_bits = bits_bool.shape[-1]
    assert 1 <= n_bits <= 64
    b = bits_bool.astype(np.uint64)
    shifts = np.arange(n_bits, dtype=np.uint64)
    return np.sum(b << shifts, axis=-1, dtype=np.uint64)


def encode_rb2_112_fp16_keys_np(
    k_3d: np.ndarray,
    r_haar: np.ndarray,
    prefill_len: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode K[H_kv, L, 128] -> (keys_u64[H_kv, L, 4], mu[H_kv, 128]) causally."""
    h_kv, seq_len, d = k_3d.shape
    assert d == 128
    keys_u64 = np.empty((h_kv, seq_len, 4), dtype=np.uint64)
    mus = np.empty((h_kv, d), dtype=np.float32)
    plen = min(prefill_len, seq_len)
    for h in range(h_kv):
        mu = k_3d[h, :plen].mean(axis=0).astype(np.float16).astype(np.float32)
        mus[h] = mu
        kc = k_3d[h] - mu[None, :]
        norms = np.linalg.norm(kc, axis=1).astype(np.float32)
        norms_safe = np.maximum(norms, 1e-8)
        rk = kc @ r_haar.T
        rk_u = rk / norms_safe[:, None]
        s0_b = rk >= 0.0
        s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
        mag_b = (np.abs(rk_u) * math.sqrt(128.0)) >= cu.T_LM
        s1_b = s0_b ^ (~mag_b)  # +1 iff s0 and mag agree -> s0 * (2*mag - 1) > 0
        s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)

        cm = np.empty_like(rk_u)
        cm[:, :112] = (cu.LAM0 * s0[:, :112] + cu.LAM1 * s1[:, :112]) / math.sqrt(128.0)
        cm[:, 112:] = (cu.MU1 * s0[:, 112:]) / math.sqrt(128.0)
        denom = np.sum(cm * rk, axis=1)
        w_ex = np.where((norms > 1e-6) & (denom > 1e-6), (norms ** 2) / np.maximum(denom, 1e-8), 0.0)
        w_f16 = np.clip(w_ex, 0.0, 65504.0).astype(np.float16)
        w_u16 = w_f16.view(np.uint16).astype(np.uint64)

        keys_u64[h, :, 0] = pack_bits_u64_lsb(s0_b[:, :64])
        keys_u64[h, :, 1] = pack_bits_u64_lsb(s0_b[:, 64:128])
        keys_u64[h, :, 2] = pack_bits_u64_lsb(s1_b[:, :64])
        keys_u64[h, :, 3] = pack_bits_u64_lsb(s1_b[:, 64:112]) | (w_u16 << np.uint64(48))
    return keys_u64, mus


def encode_rb2_112_queries_np(
    q_2d: np.ndarray,
    r_haar: np.ndarray,
    mus: np.ndarray,
    gqa_ratio: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode Q[H_q, 128] -> (q_planes[H_q, 12] u64, q_meta[H_q, 2] f32)."""
    h_q, d = q_2d.shape
    assert d == 128
    q_planes = np.zeros((h_q, 12), dtype=np.uint64)
    q_meta = np.zeros((h_q, 2), dtype=np.float32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)
    for qh in range(h_q):
        kvh = qh // gqa_ratio
        q = q_2d[qh].astype(np.float32)
        q_mu = float(np.dot(q, mus[kvh]))
        rq = r_haar @ q
        qt = np.empty(128, dtype=np.float32)
        qt[:112] = cu.LAM0 * rq[:112]
        qt[112:] = cu.MU1 * rq[112:]
        qmax = float(np.max(np.abs(qt)))
        if qmax < 1e-8:
            q_meta[qh] = [q_mu, 0.0]
            continue
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((qt / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(bool)
            q_lo = pack_bits_u64_lsb(bit_b[:64])
            q_hi = pack_bits_u64_lsb(bit_b[64:128])
            q_planes[qh, b] = q_lo
            q_planes[qh, 4 + b] = q_hi
            q_planes[qh, 8 + b] = q_hi & mask48
        q_meta[qh] = [q_mu, delta / math.sqrt(128.0)]
    return q_planes, q_meta


def rb2_112_score_metal(q_planes: mx.array, q_meta: mx.array, keys_u64: mx.array) -> mx.array:
    h_q = int(q_planes.shape[0])
    h_kv, seq_len = int(keys_u64.shape[0]), int(keys_u64.shape[1])
    gqa = h_q // h_kv
    tg_x = 256
    grid_x = ((seq_len + tg_x - 1) // tg_x) * tg_x
    kern = _build_rb2_112_fp16_q4_kernel(gqa)
    (scores,) = kern(
        inputs=[q_planes, q_meta, keys_u64],
        output_shapes=[(h_q, seq_len)],
        output_dtypes=[mx.float32],
        grid=(grid_x, h_kv, 1),
        threadgroup=(tg_x, 1, 1),
    )
    return scores


# ---------------------------------------------------------------------------
# Mode 1: M4 Pro Roofline Probe
# ---------------------------------------------------------------------------

def run_roofline() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    with cu.gpu_lock("phase2_roofline") as lk:
        # 1. Pure DRAM read+write streaming copy (128 MB tensor -> 256 MB RW traffic)
        n_f32 = 32 * 1024 * 1024  # 128 MB
        a = mx.random.normal((n_f32,), dtype=mx.float32)
        b = mx.array(1.0001, dtype=mx.float32)
        mx.eval(a, b)
        copy_us = cu.time_chain_us(lambda _: a * b, chain_ops=4, warmup=4, iters=12)
        copy_gbs = (2 * n_f32 * 4 / 1e9) / (copy_us / 1e6)

        # 2. Pure DRAM read-only sum reduction (256 MB -> 256 MB read traffic)
        n_f32_r = 64 * 1024 * 1024  # 256 MB
        ar = mx.random.normal((n_f32_r,), dtype=mx.float32)
        mx.eval(ar)
        read_us = cu.time_chain_us(lambda _: mx.sum(ar), chain_ops=4, warmup=4, iters=12)
        read_gbs = (n_f32_r * 4 / 1e9) / (read_us / 1e6)
        del a, ar
        mx.clear_cache()

        # 3. Native MLX 4-bit g=64 QMV roofline (14336 x 4096 = 33.03 MB -> 4 matrices = 132 MB > SLC!)
        w_list = []
        for _ in range(4):
            wd = (mx.random.normal((14336, 4096)) * 0.02).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(wd, group_size=64, bits=4, mode="affine")
            mx.eval(wq, sc, bi)
            w_list.append((wq, sc, bi))
            del wd
        x = mx.random.normal((1, 4096)).astype(mx.bfloat16)
        mx.eval(x)
        bytes_per_mat = int(w_list[0][0].nbytes + w_list[0][1].nbytes + w_list[0][2].nbytes)
        qmv_us = cu.time_chain_us(
            lambda s: mx.quantized_matmul(
                x, w_list[s % 4][0], w_list[s % 4][1], w_list[s % 4][2],
                transpose=True, group_size=64, bits=4, mode="affine"
            ),
            chain_ops=8, warmup=4, iters=15,
        )
        qmv_gbs = (bytes_per_mat / 1e9) / (qmv_us / 1e6)

        mem = cu.get_memory_snapshot()
        dev = mx.device_info() if hasattr(mx, "device_info") else {}

    return {
        "mode": "roofline",
        "device": {k: str(v) for k, v in dev.items()},
        "lock": lk,
        "stream_copy_256mb_us": round(copy_us, 2),
        "stream_copy_gbs": round(copy_gbs, 2),
        "stream_read_256mb_us": round(read_us, 2),
        "stream_read_gbs": round(read_gbs, 2),
        "mlx_q4_g64_14336x4096_bytes": bytes_per_mat,
        "mlx_q4_g64_14336x4096_us": round(qmv_us, 2),
        "mlx_q4_g64_14336x4096_gbs": round(qmv_gbs, 2),
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Mode 2: fs-4ihr D=256 Baseline (existing gw_1bit_kv_attn.py + BF16 SDPA)
# ---------------------------------------------------------------------------

def run_fs4ihr_d256() -> dict[str, Any]:
    sys.path.insert(0, str(FAST_SILICON_ROOT / "scratch" / "moonshot_prep"))
    import gw_1bit_kv_attn as gw

    # CPU-only accuracy setup BEFORE acquiring GPU lock!
    rng_rad = np.random.default_rng(42)
    rad_np = rng_rad.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(256,))

    acc_results: dict[str, Any] = {}
    for regime_name, gen_fn, temp in [
        ("isotropic_64k", lambda: cu.make_kv_regime_isotropic(65536, 256, 16, seed=101), 0.05),
        ("iib_cone_unpinned_64k", lambda: cu.make_kv_regime_iib_cone(65536, 256, 16, seed=221, kappa=3.0), 0.10),
    ]:
        k_np, q_np, needles = gen_fn()
        exact_scores = q_np @ k_np.T  # (16, 65536)

        # Causal prefill mean (first 2048 tokens) & full mean for gw_1bit_kv_attn.py Arm A
        mu_causal = k_np[:2048].mean(axis=0, keepdims=True).astype(np.float16).astype(np.float32)
        kc_causal = k_np - mu_causal
        k_fwht_c = gw.fwht_last_np(kc_causal * rad_np)
        k_bits_c = gw.pack_sign_bits_u32(k_fwht_c)[None, :, :]  # (1, L, 8)
        k_norms_c = np.linalg.norm(kc_causal, axis=-1).astype(np.float16)[None, :]  # (1, L)

        q_fwht = gw.fwht_last_np(q_np * rad_np)
        q_bits = gw.pack_sign_bits_u32(q_fwht)  # (16, 8)
        sc_gw_causal = gw.gw_1bit_score_numpy_ref(q_bits, k_bits_c, k_norms_c)

        # Uncentered GW ablation
        k_fwht_raw = gw.fwht_last_np(k_np * rad_np)
        k_bits_raw = gw.pack_sign_bits_u32(k_fwht_raw)[None, :, :]
        k_norms_raw = np.linalg.norm(k_np, axis=-1).astype(np.float16)[None, :]
        sc_gw_raw = gw.gw_1bit_score_numpy_ref(q_bits, k_bits_raw, k_norms_raw)

        # Also score with top-64 and top-512
        acc_results[regime_name] = {
            "gw_1bit_sabin_gray_causal_top64": cu.eval_retrieval_metrics(exact_scores, sc_gw_causal, needles, k_ret=64, temp=temp),
            "gw_1bit_sabin_gray_causal_top512": cu.eval_retrieval_metrics(exact_scores, sc_gw_causal, needles, k_ret=512, temp=temp),
            "gw_1bit_no_dc_top64": cu.eval_retrieval_metrics(exact_scores, sc_gw_raw, needles, k_ret=64, temp=temp),
        }

    # Now acquire GPU lock strictly for Metal latency & memory benchmarking
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    bench_rows: list[dict[str, Any]] = []
    scale = 1.0 / math.sqrt(256.0)
    top_k = 512

    with cu.gpu_lock("phase2_fs4ihr_d256") as lk:
        rad_mx = mx.array(rad_np, dtype=mx.float32)
        for seq_len in [16384, 32768, 65536, 16387]:
            q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
            q_sdpa = q_bf16.reshape(1, 16, 1, 256)
            k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            k_sdpa = k_bf16[None]
            v_sdpa = v_bf16[None]
            _, q_bits = gw.q_fwht_and_pack_metal(q_bf16, rad_mx)
            k_bits = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 8), dtype=mx.int32).astype(mx.uint32)
            k_norms = mx.abs(mx.random.normal((2, seq_len))).astype(mx.float16)
            mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, q_bits, k_bits, k_norms)

            fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale)
            fn_gw_score = lambda _: gw.gw_1bit_score_metal(q_bits, k_bits, k_norms)
            fn_gw_e2e_q = lambda _: gw.run_arm_a_end_to_end(
                q_bf16, rad_mx, k_bf16, v_bf16, k_bits, k_norms, top_k=top_k, shared_kv=False
            )
            fn_gw_e2e_kv = lambda _: gw.run_arm_a_end_to_end(
                q_bf16, rad_mx, k_bf16, v_bf16, k_bits, k_norms, top_k=top_k, shared_kv=True
            )

            sc_sample = gw.gw_1bit_score_metal(q_bits, k_bits, k_norms)
            surv_q = gw._shortlist_indices(sc_sample, top_k=top_k, shared_kv=False)
            mx.eval(sc_sample, surv_q)

            abba_q = cu.abba_bench(fn_sdpa, fn_gw_e2e_q, chain_ops=1, warmup=5, iters=20, pairs=3)
            abba_kv = cu.abba_bench(fn_sdpa, fn_gw_e2e_kv, chain_ops=1, warmup=5, iters=20, pairs=3)
            score_us = cu.time_chain_us(fn_gw_score, chain_ops=4, warmup=4, iters=15)
            qfwht_us = cu.time_chain_us(lambda _: gw.q_fwht_and_pack_metal(q_bf16, rad_mx)[1], chain_ops=4, warmup=4, iters=15)
            argp_us = cu.time_chain_us(lambda _: gw._shortlist_indices(sc_sample, top_k=top_k, shared_kv=False), chain_ops=4, warmup=4, iters=15)
            gather_us = cu.time_chain_us(lambda _: gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv_q, num_splits=4), chain_ops=4, warmup=4, iters=15)

            kv_bf16_mb = 2 * 2 * seq_len * 256 * 2 / 1e6
            k_gw_mb = 2 * seq_len * 34 / 1e6
            # Effective DRAM BW of full BF16 SDPA and GW score
            sdpa_gbs = (kv_bf16_mb / 1e3) / (abba_q["a_med_us"] / 1e6)
            gw_score_rw_mb = k_gw_mb + (16 * seq_len * 4 / 1e6)
            gw_score_gbs = (gw_score_rw_mb / 1e3) / (score_us / 1e6)

            bench_rows.append({
                "seq_len": seq_len,
                "is_odd_boundary": (seq_len % 256) != 0,
                "kv_bf16_mb": round(kv_bf16_mb, 3),
                "k_gw_34b_mb": round(k_gw_mb, 3),
                "bf16_sdpa_us": abba_q["a_med_us"],
                "bf16_sdpa_gbs": round(sdpa_gbs, 2),
                "gw_score_us": round(score_us, 2),
                "gw_score_eff_gbs": round(gw_score_gbs, 2),
                "gw_stages_us": {
                    "q_fwht": round(qfwht_us, 2),
                    "score": round(score_us, 2),
                    "argpartition_perQ": round(argp_us, 2),
                    "sparse_sdpa_perQ": round(gather_us, 2),
                },
                "gw_e2e_perQ_us": abba_q["b_med_us"],
                "gw_e2e_perQ_speedup_vs_bf16": abba_q["speedup"],
                "gw_e2e_perKV_us": abba_kv["b_med_us"],
                "gw_e2e_perKV_speedup_vs_bf16": abba_kv["speedup"],
                "os_peak_phys_gb": abba_q["os_peak_phys_gb"],
                "mlx_peak_gb": max(abba_q["a_mlx_peak_gb"], abba_q["b_mlx_peak_gb"]),
            })
            del q_bf16, q_sdpa, k_bf16, v_bf16, q_bits, k_bits, k_norms, sc_sample, surv_q
            mx.clear_cache()

        mem = cu.get_memory_snapshot()

    return {
        "mode": "fs4ihr_d256",
        "lock": lk,
        "accuracy_64k": acc_results,
        "benchmarks": bench_rows,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Mode 3: fs-4ihr D=128 Baseline (Non-Deflated RB2-112-FP16-Q4 vs BF16 SDPA)
# ---------------------------------------------------------------------------

def run_fs4ihr_d128() -> dict[str, Any]:
    # CPU-only accuracy & encoding setup before acquiring GPU lock
    rng_h = np.random.default_rng(777)
    r_haar = cu.sample_haar_orthogonal(128, rng_h)

    acc_cases = []
    for regime_name, gen_fn, temp in [
        ("isotropic_64k", lambda: cu.make_kv_regime_isotropic(65536, 128, 32, seed=101), 0.05),
        ("iib_cone_unpinned_64k", lambda: cu.make_kv_regime_iib_cone(65536, 128, 32, seed=221, kappa=3.0), 0.10),
    ]:
        k_np, q_np, needles = gen_fn()
        exact = q_np @ k_np.T  # (32, 65536)
        keys_u64, mus = encode_rb2_112_fp16_keys_np(k_np[None, :, :], r_haar, prefill_len=2048)
        q_planes, q_meta = encode_rb2_112_queries_np(q_np, r_haar, mus, gqa_ratio=32)
        acc_cases.append((regime_name, exact, needles, temp, keys_u64, q_planes, q_meta))

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    acc_results: dict[str, Any] = {}
    bench_rows: list[dict[str, Any]] = []
    scale = 1.0 / math.sqrt(128.0)

    with cu.gpu_lock("phase2_fs4ihr_d128") as lk:
        # 1. Evaluate RB2-112-FP16-Q4 Metal kernel accuracy on 64K Isotropic & II-B Cone
        for regime_name, exact, needles, temp, keys_u64, q_planes, q_meta in acc_cases:
            sc_mtl = rb2_112_score_metal(
                mx.array(q_planes, dtype=mx.uint64),
                mx.array(q_meta, dtype=mx.float32),
                mx.array(keys_u64, dtype=mx.uint64),
            )
            mx.eval(sc_mtl)
            sc_np = np.array(sc_mtl)
            acc_results[regime_name] = {
                "rb2_112_fp16_q4_top64": cu.eval_retrieval_metrics(exact, sc_np, needles, k_ret=64, temp=temp),
                "rb2_112_fp16_q4_top512": cu.eval_retrieval_metrics(exact, sc_np, needles, k_ret=512, temp=temp),
            }
            del sc_mtl
            mx.clear_cache()

        # 2. Latency benchmark at H_q=32, H_kv=8, GQA=4 (Llama-3 8B) AND H_q=16, H_kv=2, GQA=8
        for h_q, h_kv in [(32, 8), (16, 2)]:
            for seq_len in [16384, 32768, 65536, 16387]:
                q_bf16 = mx.random.normal((1, h_q, 1, 128)).astype(mx.bfloat16)
                k_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                v_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                keys_u64 = mx.random.randint(0, 1 << 30, shape=(h_kv, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
                q_planes = mx.random.randint(0, 1 << 30, shape=(h_q, 12), dtype=mx.int32).astype(mx.uint64)
                q_meta = mx.random.normal((h_q, 2)).astype(mx.float32)
                mx.eval(q_bf16, k_bf16, v_bf16, keys_u64, q_planes, q_meta)

                fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16, scale=scale)
                fn_rb2 = lambda _: rb2_112_score_metal(q_planes, q_meta, keys_u64)

                abba = cu.abba_bench(fn_sdpa, fn_rb2, chain_ops=1, warmup=5, iters=20, pairs=3)
                kv_bf16_mb = 2 * h_kv * seq_len * 128 * 2 / 1e6
                k_rb2_mb = h_kv * seq_len * 32 / 1e6
                rw_mb = k_rb2_mb + (h_q * seq_len * 4 / 1e6)
                bench_rows.append({
                    "H_q": h_q,
                    "H_kv": h_kv,
                    "GQA": h_q // h_kv,
                    "seq_len": seq_len,
                    "is_odd_boundary": (seq_len % 256) != 0,
                    "kv_bf16_mb": round(kv_bf16_mb, 3),
                    "k_rb2_32b_mb": round(k_rb2_mb, 3),
                    "bf16_sdpa_us": abba["a_med_us"],
                    "rb2_112_score_us": abba["b_med_us"],
                    "score_speedup_vs_bf16_sdpa": abba["speedup"],
                    "rb2_eff_gbs": round((rw_mb / 1e3) / (abba["b_med_us"] / 1e6), 2),
                    "os_peak_phys_gb": abba["os_peak_phys_gb"],
                })
                del q_bf16, k_bf16, v_bf16, keys_u64, q_planes, q_meta
                mx.clear_cache()

        mem = cu.get_memory_snapshot()

    return {
        "mode": "fs4ihr_d128",
        "lock": lk,
        "accuracy_64k": acc_results,
        "benchmarks": bench_rows,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Mode 4: fs-nruz Qwen4 MoE Baseline (Full MLP Triple: gate + up + down)
# ---------------------------------------------------------------------------

def run_fsnruz_moe() -> dict[str, Any]:
    sys.path.insert(0, str(FAST_SILICON_ROOT / "scratch" / "runtime_prep"))
    import colskip_downproj_kernel as csk

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    e_dim, k_dim, n_dim = 256, 512, 2048
    gs, bits = 64, 4
    rows: list[dict[str, Any]] = []

    with cu.gpu_lock("phase2_fsnruz_moe") as lk:
        mx.random.seed(42)

        def _alloc_q4_experts(out_dim: int, in_dim: int, col_major: bool = False):
            wp, sp, bp = [], [], []
            for e0 in range(0, e_dim, 32):
                ce = min(32, e_dim - e0)
                w = (mx.random.normal((ce, out_dim, in_dim)) * 0.02).astype(mx.bfloat16)
                if col_major:
                    wq, sc, bi = csk.pack_column_major_weights(w, bits=bits, group_size=gs)
                else:
                    wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
                mx.eval(wq, sc, bi)
                wp.append(wq); sp.append(sc); bp.append(bi)
                del w
            w_all = mx.concatenate(wp, axis=0)
            s_all = mx.concatenate(sp, axis=0)
            b_all = mx.concatenate(bp, axis=0)
            mx.eval(w_all, s_all, b_all)
            return w_all, s_all, b_all

        # Gate [E, 512, 2048], Up [E, 512, 2048], Down row-major [E, 2048, 512], Down col-major [E, 512, 2048]
        wg, sg, bg = _alloc_q4_experts(k_dim, n_dim, col_major=False)
        wu, su, bu = _alloc_q4_experts(k_dim, n_dim, col_major=False)
        wd_r, sd_r, bd_r = _alloc_q4_experts(n_dim, k_dim, col_major=False)
        wd_c, sd_c, bd_c = _alloc_q4_experts(n_dim, k_dim, col_major=True)
        mx.clear_cache()

        bytes_per_mat_e = int(wg[0].nbytes + sg[0].nbytes + bg[0].nbytes)
        bytes_per_triple_e = 3 * bytes_per_mat_e

        chain_ops = 16
        for m_dim, mode_tag, skew_routing in [
            (8, "B=1_uniform", False),
            (64, "B=8_uniform_sorted", False),
            (64, "B=8_adversarial_skewed_unsorted", True),
        ]:
            rng = np.random.default_rng(700 + m_dim + (100 if skew_routing else 0))
            sorted_flag = (m_dim >= 64) and (not skew_routing)
            e_ids_list = []
            uniq_list = []
            for step in range(chain_ops):
                if not skew_routing:
                    base = (step * m_dim) % e_dim
                    raw_e = np.array([(base + j) % e_dim for j in range(m_dim)], dtype=np.uint32)
                    if sorted_flag:
                        raw_e = np.sort(raw_e)
                else:
                    # Skewed Zipf routing (hot experts repeated + unsorted non-contiguous IDs)
                    probs = (np.arange(1, e_dim + 1, dtype=np.float64) ** -0.9)
                    probs /= probs.sum()
                    perm = rng.permutation(e_dim)
                    raw_e = perm[rng.choice(e_dim, size=m_dim, replace=True, p=probs)].astype(np.uint32)
                uniq_list.append(int(np.unique(raw_e).size))
                e_ids_list.append(mx.array(raw_e, dtype=mx.uint32))
            mx.eval(*e_ids_list)

            x_bf = mx.random.normal((m_dim, 1, n_dim)).astype(mx.bfloat16)
            mx.eval(x_bf)

            # Stage timings for native MLX dense triple
            def _gate(s: int) -> mx.array:
                return mx.gather_qmm(x_bf, wg, sg, bg, rhs_indices=e_ids_list[s], transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=sorted_flag)

            def _up(s: int) -> mx.array:
                return mx.gather_qmm(x_bf, wu, su, bu, rhs_indices=e_ids_list[s], transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=sorted_flag)

            def _dense_triple(s: int) -> mx.array:
                g = _gate(s)
                u = _up(s)
                h = (g * mx.sigmoid(g)) * u
                return mx.gather_qmm(h, wd_r, sd_r, bd_r, rhs_indices=e_ids_list[s], transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=sorted_flag)

            gate_us = cu.time_chain_us(_gate, chain_ops=chain_ops, warmup=3, iters=10)
            up_us = cu.time_chain_us(_up, chain_ops=chain_ops, warmup=3, iters=10)

            for sp in [0.0, 0.70, 0.80, 0.85]:
                if skew_routing and sp == 0.80:
                    # Adversarial per-row skewed sparsity (mix of 10%..95% averaging ~80%)
                    h_np = np.zeros((m_dim, k_dim), dtype=np.float32)
                    for r in range(m_dim):
                        r_sp = 0.15 if r < 4 else (0.95 if r >= m_dim - 16 else 0.80)
                        h_np[r] = np.array(csk.make_sparse_activations(1, k_dim, sparsity=r_sp, seed=500 + r).astype(mx.float32))[0]
                    h_sp = mx.array(h_np, dtype=mx.bfloat16)
                else:
                    h_sp = csk.make_sparse_activations(m_dim, k_dim, sparsity=sp, seed=900 + int(sp * 100) + m_dim)
                h_3d = h_sp[:, None, :]
                tau0 = mx.array([0.0], dtype=mx.float32)
                mx.eval(h_sp, h_3d, tau0)

                def _down_dense(s: int) -> mx.array:
                    return mx.gather_qmm(h_3d, wd_r, sd_r, bd_r, rhs_indices=e_ids_list[s], transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=sorted_flag)

                def _down_colskip(s: int) -> mx.array:
                    return csk.colskip_downproj(h_sp, e_ids_list[s], wd_c, sd_c, bd_c, bits=bits, group_size=gs, tau=tau0)

                def _triple_colskip(s: int) -> mx.array:
                    # Gate + Up dense + silu(g)*u masked to target sparsity (simulates live sparsity) -> colskip down
                    g = _gate(s)[:, 0, :]
                    u = _up(s)[:, 0, :]
                    # Use zero-overhead bitmask matching target sparsity for clean down-only triple timing
                    h_live = mx.where(h_sp != 0, (g * mx.sigmoid(g)) * u, mx.zeros_like(g))
                    return csk.colskip_downproj(h_live, e_ids_list[s], wd_c, sd_c, bd_c, bits=bits, group_size=gs, tau=tau0)

                abba_down = cu.abba_bench(_down_dense, _down_colskip, chain_ops=chain_ops, warmup=3, iters=10, pairs=3)
                abba_triple = cu.abba_bench(_dense_triple, _triple_colskip, chain_ops=chain_ops, warmup=3, iters=10, pairs=3)

                mean_uniq = float(np.mean(uniq_list))
                dense_triple_mb = mean_uniq * bytes_per_triple_e / 1e6
                rows.append({
                    "case": mode_tag,
                    "M": m_dim,
                    "unique_experts_mean": round(mean_uniq, 1),
                    "sparsity": sp,
                    "dense_triple_bytes_mb": round(dense_triple_mb, 3),
                    "gate_only_us": round(gate_us, 2),
                    "up_only_us": round(up_us, 2),
                    "down_dense_us": abba_down["a_med_us"],
                    "down_colskip_us": abba_down["b_med_us"],
                    "down_only_speedup": abba_down["speedup"],
                    "triple_dense_us": abba_triple["a_med_us"],
                    "triple_dense_gbs": round((dense_triple_mb / 1e3) / (abba_triple["a_med_us"] / 1e6), 2),
                    "triple_colskip_down_us": abba_triple["b_med_us"],
                    "triple_colskip_down_speedup": abba_triple["speedup"],
                    "os_peak_phys_gb": abba_triple["os_peak_phys_gb"],
                })

        mem = cu.get_memory_snapshot()

    return {
        "mode": "fsnruz_moe",
        "dims": {"E": e_dim, "K": k_dim, "N": n_dim, "group_size": gs, "bits": bits},
        "lock": lk,
        "results": rows,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Mode 5: fs-nruz Dense LLM MLP Baseline (d=4096, d_ff=14336, B=1, Full Triple)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _build_dense_colskip_indexed_kernel(d_out: int, d_ff: int, gs: int = 64):
    """Dense B=1 column-major 4-bit down_proj taking pre-compacted active_idx[n_act], active_h[n_act]."""
    n_groups = d_out // gs
    n_packed = (d_out * 4) // 32
    source = f"""
    constexpr uint N = {d_out}u;
    constexpr uint N_GROUPS = {n_groups}u;
    constexpr uint N_PACKED = {n_packed}u;
    constexpr uint TILE_N = 256u;
    constexpr uint GROUPS_PER_TILE = TILE_N / {gs}u;
    constexpr uint PACKED_PER_TILE = (TILE_N * 4u) / 32u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint n_active = active_idx_shape[0];
    const uint g_tile_base = n_tile * GROUPS_PER_TILE;
    const ushort g_local = ushort(lane >> 3);
    const uint w_col_off = n_tile * PACKED_PER_TILE + lane;

    float acc[8] = {{0,0,0,0,0,0,0,0}};
    float acc_b = 0.0f;

    uint idx = sg;
    for (; idx + 4u < n_active; idx += 8u) {{
        const uint k0 = uint(active_idx[idx]);
        const float hv0 = active_h[idx];
        const uint k1 = uint(active_idx[idx + 4u]);
        const float hv1 = active_h[idx + 4u];

        const uint32_t w0 = w_col[size_t(k0) * N_PACKED + w_col_off];
        const uint32_t w1 = w_col[size_t(k1) * N_PACKED + w_col_off];
        const size_t s0 = size_t(k0) * N_GROUPS + g_tile_base;
        const size_t s1 = size_t(k1) * N_GROUPS + g_tile_base;

        float sc_l0 = (lane < GROUPS_PER_TILE) ? float(scales[s0 + lane]) : 0.0f;
        float bi_l0 = (lane < GROUPS_PER_TILE) ? float(biases[s0 + lane]) : 0.0f;
        float sc_l1 = (lane < GROUPS_PER_TILE) ? float(scales[s1 + lane]) : 0.0f;
        float bi_l1 = (lane < GROUPS_PER_TILE) ? float(biases[s1 + lane]) : 0.0f;

        const float hs0 = hv0 * simd_shuffle(sc_l0, g_local);
        const float hs1 = hv1 * simd_shuffle(sc_l1, g_local);
        acc_b = metal::fma(hv0, simd_shuffle(bi_l0, g_local), acc_b);
        acc_b = metal::fma(hv1, simd_shuffle(bi_l1, g_local), acc_b);

        #pragma unroll
        for (uint b = 0; b < 8u; ++b) {{
            acc[b] = metal::fma(float((w0 >> (b * 4u)) & 0xFu), hs0, acc[b]);
            acc[b] = metal::fma(float((w1 >> (b * 4u)) & 0xFu), hs1, acc[b]);
        }}
    }}
    if (idx < n_active) {{
        const uint k = uint(active_idx[idx]);
        const float hv = active_h[idx];
        const uint32_t w = w_col[size_t(k) * N_PACKED + w_col_off];
        const size_t s0 = size_t(k) * N_GROUPS + g_tile_base;
        float sc_l = (lane < GROUPS_PER_TILE) ? float(scales[s0 + lane]) : 0.0f;
        float bi_l = (lane < GROUPS_PER_TILE) ? float(biases[s0 + lane]) : 0.0f;
        const float hs = hv * simd_shuffle(sc_l, g_local);
        acc_b = metal::fma(hv, simd_shuffle(bi_l, g_local), acc_b);
        #pragma unroll
        for (uint b = 0; b < 8u; ++b) {{
            acc[b] = metal::fma(float((w >> (b * 4u)) & 0xFu), hs, acc[b]);
        }}
    }}

    threadgroup float red[4 * TILE_N];
    const uint base_red = sg * TILE_N + lane * 8u;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) red[base_red + i] = acc[i] + acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_base = n_tile * TILE_N;
    const uint j0 = tid;
    const uint j1 = tid + 128u;
    out[n_base + j0] = bfloat(red[j0] + red[TILE_N + j0] + red[2u * TILE_N + j0] + red[3u * TILE_N + j0]);
    out[n_base + j1] = bfloat(red[j1] + red[TILE_N + j1] + red[2u * TILE_N + j1] + red[3u * TILE_N + j1]);
    """
    return mx.fast.metal_kernel(
        name=f"dense_colskip_idx_n{d_out}_k{d_ff}",
        input_names=["active_idx", "active_h", "w_col", "scales", "biases"],
        output_names=["out"],
        source=source,
    )


def run_fsnruz_dense() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    d, d_ff = 4096, 14336
    gs, bits = 64, 4

    with cu.gpu_lock("phase2_fsnruz_dense") as lk:
        mx.random.seed(123)
        # Allocate 2 sets so chain_ops defeats SLC pinning (2 * 99 MB = 198 MB > SLC!)
        sets = []
        for _ in range(2):
            wg_d = (mx.random.normal((d_ff, d)) * 0.02).astype(mx.bfloat16)
            wg, sg, bg = mx.quantize(wg_d, group_size=gs, bits=bits, mode="affine")
            del wg_d
            wu_d = (mx.random.normal((d_ff, d)) * 0.02).astype(mx.bfloat16)
            wu, su, bu = mx.quantize(wu_d, group_size=gs, bits=bits, mode="affine")
            del wu_d
            wd_d = (mx.random.normal((d, d_ff)) * 0.02).astype(mx.bfloat16)
            wd_r, sd_r, bd_r = mx.quantize(wd_d, group_size=gs, bits=bits, mode="affine")
            wd_c, sd_c, bd_c = mx.quantize(mx.contiguous(wd_d.T), group_size=gs, bits=bits, mode="affine")
            del wd_d
            mx.eval(wg, sg, bg, wu, su, bu, wd_r, sd_r, bd_r, wd_c, sd_c, bd_c)
            sets.append((wg, sg, bg, wu, su, bu, wd_r, sd_r, bd_r, wd_c, sd_c, bd_c))
        mx.clear_cache()

        x = mx.random.normal((1, d)).astype(mx.bfloat16)
        mx.eval(x)

        mat_bytes = int(sets[0][0].nbytes + sets[0][1].nbytes + sets[0][2].nbytes)
        triple_bytes = 3 * mat_bytes
        kern_down = _build_dense_colskip_indexed_kernel(d, d_ff, gs)

        def _gate(s: int) -> mx.array:
            wg, sg, bg = sets[s % 2][:3]
            return mx.quantized_matmul(x, wg, sg, bg, transpose=True, group_size=gs, bits=bits, mode="affine")

        def _up(s: int) -> mx.array:
            wu, su, bu = sets[s % 2][3:6]
            return mx.quantized_matmul(x, wu, su, bu, transpose=True, group_size=gs, bits=bits, mode="affine")

        def _down_dense(s: int, h_in: mx.array) -> mx.array:
            wd_r, sd_r, bd_r = sets[s % 2][6:9]
            return mx.quantized_matmul(h_in, wd_r, sd_r, bd_r, transpose=True, group_size=gs, bits=bits, mode="affine")

        def _dense_triple(s: int) -> mx.array:
            g = _gate(s)
            u = _up(s)
            h = (g * mx.sigmoid(g)) * u
            return _down_dense(s, h)

        gate_us = cu.time_chain_us(_gate, chain_ops=4, warmup=4, iters=12)
        up_us = cu.time_chain_us(_up, chain_ops=4, warmup=4, iters=12)
        h_dummy = mx.random.normal((1, d_ff)).astype(mx.bfloat16)
        mx.eval(h_dummy)
        down_us = cu.time_chain_us(lambda s: _down_dense(s, h_dummy), chain_ops=4, warmup=4, iters=12)

        sp_rows = []
        rng = np.random.default_rng(999)
        for p_active in [0.15, 0.20, 0.22, 0.25]:
            k_act = int(round(p_active * d_ff))
            # Unsorted random active neuron indices (realistic unclustered SwiGLU!)
            act_idx_np = rng.choice(d_ff, size=k_act, replace=False).astype(np.uint32)
            act_idx = mx.array(act_idx_np, dtype=mx.uint32)
            act_h = mx.random.normal((k_act,)).astype(mx.float32)
            mx.eval(act_idx, act_h)

            def _down_colskip(s: int) -> mx.array:
                wd_c, sd_c, bd_c = sets[s % 2][9:12]
                return kern_down(
                    inputs=[act_idx, act_h, wd_c, sd_c, bd_c],
                    output_shapes=[(1, d)],
                    output_dtypes=[mx.bfloat16],
                    grid=(128 * (d // 256), 1, 1),
                    threadgroup=(128, 1, 1),
                )[0]

            def _triple_down_only(s: int) -> mx.array:
                g = _gate(s)[0]
                u = _up(s)[0]
                # Top-k_act selection from exact gate (CATS down-only baseline)
                idx = mx.argpartition(-g, kth=k_act - 1)[:k_act].astype(mx.uint32)
                gsel = g[idx].astype(mx.float32)
                usel = u[idx].astype(mx.float32)
                hsel = (gsel * mx.sigmoid(gsel)) * usel
                wd_c, sd_c, bd_c = sets[s % 2][9:12]
                return kern_down(
                    inputs=[idx, hsel, wd_c, sd_c, bd_c],
                    output_shapes=[(1, d)],
                    output_dtypes=[mx.bfloat16],
                    grid=(128 * (d // 256), 1, 1),
                    threadgroup=(128, 1, 1),
                )[0]

            abba_d = cu.abba_bench(lambda s: _down_dense(s, h_dummy), _down_colskip, chain_ops=4, warmup=4, iters=12, pairs=3)
            abba_t = cu.abba_bench(_dense_triple, _triple_down_only, chain_ops=4, warmup=4, iters=12, pairs=3)
            sp_rows.append({
                "p_active": p_active,
                "sparsity": round(1.0 - p_active, 2),
                "k_active": k_act,
                "down_dense_us": abba_d["a_med_us"],
                "down_colskip_us": abba_d["b_med_us"],
                "down_only_speedup": abba_d["speedup"],
                "triple_dense_us": abba_t["a_med_us"],
                "triple_dense_gbs": round((triple_bytes / 1e9) / (abba_t["a_med_us"] / 1e6), 2),
                "triple_down_colskip_us": abba_t["b_med_us"],
                "triple_down_colskip_speedup": abba_t["speedup"],
                "os_peak_phys_gb": abba_t["os_peak_phys_gb"],
            })

        mem = cu.get_memory_snapshot()

    return {
        "mode": "fsnruz_dense",
        "dims": {"d": d, "d_ff": d_ff, "group_size": gs, "bits": bits},
        "mat_bytes_mb": round(mat_bytes / 1e6, 3),
        "triple_bytes_mb": round(triple_bytes / 1e6, 3),
        "stage_us": {
            "gate": round(gate_us, 2),
            "up": round(up_us, 2),
            "down_dense": round(down_us, 2),
        },
        "lock": lk,
        "results": sp_rows,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["roofline", "fs4ihr_d256", "fs4ihr_d128", "fsnruz_moe", "fsnruz_dense"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    dispatch = {
        "roofline": run_roofline,
        "fs4ihr_d256": run_fs4ihr_d256,
        "fs4ihr_d128": run_fs4ihr_d128,
        "fsnruz_moe": run_fsnruz_moe,
        "fsnruz_dense": run_fsnruz_dense,
    }
    res = dispatch[args.mode]()
    cu.save_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
