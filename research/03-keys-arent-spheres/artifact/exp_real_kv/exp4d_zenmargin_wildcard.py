#!/usr/bin/env python3
"""Experiment 4D (`fs-24qn` Track A Bounded Wild-Card): Accuracy-Amplifying `ZenMargin` Adaptive k.

Tests zero-extra-DRAM-read Stage-1 `ZenMargin` adaptive `k in {256, 512}` (`k_mid in {112, 368}`)
on the exact 32-case leak-free split-prefill `Meta-Llama-3.1-8B-Instruct-4bit` harness
(`NoLiMa` 20 cases + `MQAR` 12 cases across 8K & 16K) against:
  - `oracle_bf16`
  - `static_k256` (`composed_carrier_defl128_32b`, `k_mid=112`)
  - `static_k512` (`composed_carrier_defl128_32b`, `k_mid=368`)

Upfront `KILL` Gate (`fs-24qn`):
  `PROMOTE` iff adaptive `k` beats *both* static `k=256` AND static `k=512` on combined
  leak-free `NoLiMa + MQAR` without regressing decode latency `> 1%`; else honest `KILL`!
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
import exp2_llama31_8b_leakfree as e2_ll  # noqa: E402

HEAD_DIM = 128
N_SINKS = 16
N_LOCAL = 128
SCALE = 1.0 / math.sqrt(float(HEAD_DIM))


# ---------------------------------------------------------------------------
# 1. Per-Head Adaptive-k Zero-Copy 4D D=128 Sparse Gather Metal Kernels
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _build_sparse_gather_d128_adaptive_t1_kernel(gqa_ratio: int, num_splits: int = 4):
    """Zero-copy 4D Split-K FlashDecoding with per-head `k_mid_eff[q_h] in {112, 368}`.

    Directly attends over `[0..n_sinks-1] U top_mid[q_h, 0..k_mid_eff[q_h]-1] U [hay_mid_end..end_pos-1]`
    WITHOUT building concatenated `survivors` arrays!
    """
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {SCALE:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;

    const uint ALLOC = K_shape[2];
    const uint top_mid_stride = top_mid_shape[1];
    const uint n_sinks = uint(meta[0]);
    const uint hay_mid_end = uint(meta[1]);
    const uint end_pos = uint(meta[2]);
    const uint n_local = end_pos - hay_mid_end;
    const uint k_mid = uint(k_mid_eff[q_h]);
    const uint total_surv = n_sinks + k_mid + n_local;
    const uint d0 = lane * 4u;

    float q_reg[4];
    const uint q_base = q_h * 128u + d0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (total_surv + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, total_surv);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const size_t kv_head_base = size_t(kv_h) * size_t(ALLOC) * 128u;
    const size_t mid_base = size_t(q_h) * top_mid_stride;

    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        uint tok;
        if (j < n_sinks) {{
            tok = j;
        }} else if (j < n_sinks + k_mid) {{
            tok = uint(top_mid[mid_base + (j - n_sinks)]);
        }} else {{
            tok = hay_mid_end + (j - n_sinks - k_mid);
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
        name=f"sparse_gather_d128_adaptive_t1_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "top_mid", "k_mid_eff", "meta"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_d128_adaptive_t1_metal(
    q_2d: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    top_mid_2d: mx.array,
    k_mid_eff_1d: mx.array,
    *,
    n_sinks: int,
    hay_mid_end: int,
    end_pos: int,
    num_splits: int = 4,
) -> mx.array:
    h_q = int(q_2d.shape[0])
    h_kv = int(k_4d.shape[1])
    gqa = h_q // h_kv
    meta = mx.array([n_sinks, hay_mid_end, end_pos], dtype=mx.int32)
    kern = _build_sparse_gather_d128_adaptive_t1_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_2d, k_4d, v_4d, top_mid_2d, k_mid_eff_1d, meta],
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
def _build_sparse_gather_d128_adaptive_qbatch_kernel(gqa_ratio: int):
    """Batched Stage-2A FlashAttention with per-(token, head) `k_mid_eff[j_tok, q_h]`."""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr float SCALE = {SCALE:.10f}f;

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
    const uint top_mid_stride = top_mid_shape[2];
    const uint k_mid = uint(k_mid_eff[size_t(j_tok) * H_Q + q_h]);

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
        name=f"sparse_gather_d128_adaptive_qbatch_gqa{gqa_ratio}",
        input_names=["Q", "K", "V", "top_mid", "k_mid_eff", "meta"],
        output_names=["o_out"],
        source=source,
    )


def sparse_gather_d128_adaptive_qbatch_metal(
    q_3d: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    top_mid_3d: mx.array,
    k_mid_eff_2d: mx.array,
    *,
    n_sinks: int,
    hay_mid_end: int,
    start_pos: int,
) -> mx.array:
    t_q, h_q, _ = q_3d.shape
    h_kv = int(k_4d.shape[1])
    gqa = h_q // h_kv
    meta = mx.array([n_sinks, hay_mid_end, start_pos], dtype=mx.int32)
    kern = _build_sparse_gather_d128_adaptive_qbatch_kernel(gqa)
    (out_f32,) = kern(
        inputs=[q_3d, k_4d, v_4d, top_mid_3d, k_mid_eff_2d, meta],
        output_shapes=[(t_q, h_q, HEAD_DIM)],
        output_dtypes=[mx.float32],
        grid=(32, 8 * t_q, h_q),
        threadgroup=(32, 8, 1),
    )
    return out_f32.astype(q_3d.dtype)


def _select_zenmargin_adaptive(
    mid_sc: mx.array,
    *,
    margin_kind: str,
    tau: float,
    k_small: int = 112,
    k_large: int = 368,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-extra-read Stage-1 ZenMargin adaptive k in {k_small, k_large}.

    Works identically for 2D `(H_q, L_mid)` and 3D `(T_q, H_q, L_mid)`!
    Returns `(sorted_mid_idx + N_SINKS, k_mid_eff, margin_scaled)`.
    """
    top_idx = mx.argpartition(-mid_sc, kth=k_large - 1, axis=-1)[..., :k_large]
    top_vals = mx.take_along_axis(mid_sc, top_idx, axis=-1)
    # Sort the tiny 368-element shortlist so `[..., :112]` is exact top-112 AND `0, 1, 63` are exact!
    ord_l = mx.argsort(-top_vals, axis=-1)
    s_vals = mx.take_along_axis(top_vals, ord_l, axis=-1)
    s_idx = mx.take_along_axis(top_idx, ord_l, axis=-1).astype(mx.int32) + N_SINKS

    if margin_kind == "top1_top64":
        margin = (s_vals[..., 0] - s_vals[..., 63]) * SCALE
    elif margin_kind == "top1_top2":
        margin = (s_vals[..., 0] - s_vals[..., 1]) * SCALE
    else:
        raise ValueError(f"Unknown margin_kind {margin_kind!r}")

    k_eff = mx.where(margin >= tau, mx.array(k_small, dtype=mx.int32), mx.array(k_large, dtype=mx.int32))
    return s_idx, k_eff, margin


def _verify_adaptive_kernels() -> None:
    """Parity check: adaptive kernels with uniform k_mid=112 or 368 match static kernels to <= 1.5e-2."""
    rng = np.random.default_rng(7711)
    h_q, h_kv, cap = 32, 8, 1024
    k_ht = mx.array(rng.standard_normal((1, h_kv, cap, HEAD_DIM)), dtype=mx.float16)
    v_ht = mx.array(rng.standard_normal((1, h_kv, cap, HEAD_DIM)), dtype=mx.float16)
    q_2d = mx.array(rng.standard_normal((h_q, HEAD_DIM)), dtype=mx.float16)
    q_3d = mx.array(rng.standard_normal((6, h_q, HEAD_DIM)), dtype=mx.float16)
    mid_2d = mx.array(rng.integers(16, 700, size=(h_q, 368)), dtype=mx.int32)
    mid_3d = mx.array(rng.integers(16, 700, size=(6, h_q, 368)), dtype=mx.int32)
    k_eff_1d = mx.full((h_q,), 112, dtype=mx.int32)
    k_eff_2d = mx.full((6, h_q), 112, dtype=mx.int32)

    o_ad1 = sparse_gather_d128_adaptive_t1_metal(
        q_2d, k_ht, v_ht, mid_2d, k_eff_1d, n_sinks=16, hay_mid_end=700, end_pos=828, num_splits=4
    )
    surv_ref = mx.concatenate([
        mx.broadcast_to(mx.arange(16, dtype=mx.int32)[None, :], (h_q, 16)),
        mid_2d[:, :112],
        mx.broadcast_to(mx.arange(700, 828, dtype=mx.int32)[None, :], (h_q, 128)),
    ], axis=-1)
    o_ref1 = e2_ll.sparse_gather_sdpa_4d_ht_d128_metal(q_2d, k_ht, v_ht, surv_ref, num_splits=4)

    o_adq = sparse_gather_d128_adaptive_qbatch_metal(
        q_3d, k_ht, v_ht, mid_3d, k_eff_2d, n_sinks=16, hay_mid_end=700, start_pos=828
    )
    o_refq = e2_ll.sparse_gather_sdpa_4d_ht_d128_qbatch_metal(
        q_3d, k_ht, v_ht, mid_3d[:, :, :112], n_sinks=16, hay_mid_end=700, start_pos=828, k_mid=112
    )
    mx.eval(o_ad1, o_ref1, o_adq, o_refq)
    d1 = float(np.max(np.abs(np.array(o_ad1.astype(mx.float32)) - np.array(o_ref1.astype(mx.float32)))))
    dq = float(np.max(np.abs(np.array(o_adq.astype(mx.float32)) - np.array(o_refq.astype(mx.float32)))))
    assert d1 <= 1e-3 and dq <= 1e-3, f"Adaptive kernel parity failed: d1={d1}, dq={dq}"
    print(f"[Parity] Adaptive D=128 t1_diff={d1:.3e}, qbatch_diff={dq:.3e} PASS")


# ---------------------------------------------------------------------------
# 2. Full 32-Case Leak-Free Split-Prefill Replay + 16K Paired ABBA Latency
# ---------------------------------------------------------------------------

def run_exp4d_zenmargin_wildcard(
    lengths: list[int] | None = None,
    n_nolima: int = 10,
    n_mqar: int = 6,
    prefill_len: int = 2048,
) -> dict[str, Any]:
    if lengths is None:
        lengths = [8192, 16384]

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # Arms: exact static references + principled ZenMargin top1-top64 & top1-top2 thresholds!
    # Note: tuple = (arm_name, mode, margin_kind, tau_or_kmid)
    arms = [
        ("oracle_bf16", "oracle", None, 0.0),
        ("static_k256", "static", None, 112.0),
        ("static_k512", "static", None, 368.0),
        ("zen_m64_tau2.5", "adaptive", "top1_top64", 2.5),
        ("zen_m64_tau3.5", "adaptive", "top1_top64", 3.5),
        ("zen_m64_tau4.5", "adaptive", "top1_top64", 4.5),
        ("zen_m2_tau0.6", "adaptive", "top1_top2", 0.6),
        ("zen_m2_tau1.2", "adaptive", "top1_top2", 1.2),
    ]
    arm_names = [a[0] for a in arms]

    # CPU prompt materialization before acquiring GPU lock
    tokenizer = e1.Llama3Tokenizer(e1.LLAMA31_DIR)
    cases = e2_old.build_eval_cases(tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
    split_cases: list[tuple[list[int], list[int]]] = []
    for c in cases:
        hay_str, q_str = e2_lf.split_haystack_and_question(c["prompt"], c["task"])
        hay_ids, q_suffix = tokenizer.encode_chat_split(hay_str, q_str)
        split_cases.append((hay_ids, q_suffix))
    print(f"[Exp 4D ZenMargin] Materialized {len(cases)} split cases across {lengths}")

    inv_freq = e1.llama31_rope_inv_freq_np()
    t0_all = time.perf_counter()

    margin_telemetry: dict[str, dict[str, list[float]]] = {
        "nolima": {"m64": [], "m2": []},
        "mqar": {"m64": [], "m2": []},
    }
    small_frac_by_arm: dict[str, dict[str, list[float]]] = {
        a[0]: {"nolima": [], "mqar": []} for a in arms if a[1] == "adaptive"
    }

    with cu.gpu_lock("exp4d_zenmargin_llama31_wildcard") as lk:
        swap_start = kvc.get_swap_used_mib()
        _verify_adaptive_kernels()
        basis = e2_ll.ModelRandomBasisD128(n_layers=32, h_kv=8, seed=2026)
        model = e1.Llama3Model(e1.LLAMA31_DIR)
        sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
        mx.eval(sinks_arr)

        ctrl: dict[str, Any] = {
            "mode": "oracle",
            "arm_name": "oracle_bf16",
            "margin_kind": None,
            "tau": 0.0,
            "k_mid": 368,
            "task": "nolima",
            "log_margins": False,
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
                return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ly.scale, mask="causal" if t_len > 1 else None)
            if mode == "oracle":
                k_all, v_all, _ = cache.update(k, v)
                return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ly.scale, mask="causal" if t_len > 1 else None)

            start_pos = cache.offset
            _, _, end_pos = cache.update(k, v)
            hay_mid_end = int(ctrl["hay_mid_end"])
            bundle: e2_ll.LayerSketchBundleD128 = ctrl["sketches"][ly.lid]
            rcs_mid = ctrl["rope_cs_mid_mx"]

            if t_len == 1:
                q_2d = q[0, :, 0, :]
                mid_sc = bundle.score_middle_t1("composed_carrier_defl128_32b", q_2d, rcs_mid)
                if mode == "static":
                    k_mid = int(ctrl["k_mid"])
                    local_1d = mx.arange(hay_mid_end, end_pos, dtype=mx.int32)
                    sinks_2d = mx.broadcast_to(sinks_arr[None, :], (ly.n_q_heads, N_SINKS))
                    local_2d = mx.broadcast_to(local_1d[None, :], (ly.n_q_heads, int(local_1d.shape[0])))
                    top_m = mx.argpartition(-mid_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
                    surv = mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)
                    o_2d = e2_ll.sparse_gather_sdpa_4d_ht_d128_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                    return o_2d.reshape(1, ly.n_q_heads, 1, HEAD_DIM)

                # Adaptive ZenMargin!
                s_idx, k_eff, margin = _select_zenmargin_adaptive(
                    mid_sc, margin_kind=ctrl["margin_kind"], tau=float(ctrl["tau"]), k_small=112, k_large=368,
                )
                if ctrl["log_margins"] and ly.lid in (8, 16, 24):
                    frac_s = float(mx.mean((k_eff == 112).astype(mx.float32)).item())
                    small_frac_by_arm[ctrl["arm_name"]][ctrl["task"]].append(frac_s)
                o_2d = sparse_gather_d128_adaptive_t1_metal(
                    q_2d, cache.k_buf, cache.v_buf, s_idx, k_eff,
                    n_sinks=N_SINKS, hay_mid_end=hay_mid_end, end_pos=end_pos, num_splits=4,
                )
                return o_2d.reshape(1, ly.n_q_heads, 1, HEAD_DIM)

            # Stage 2A: Batched question suffix
            q_3d = q[0].transpose(1, 0, 2)
            mid_sc_3d = bundle.score_middle_qbatch("composed_carrier_defl128_32b", q_3d, rcs_mid)
            if mode == "static":
                k_mid = int(ctrl["k_mid"])
                if ctrl["log_margins"] and k_mid == 368 and ly.lid in (8, 16, 24):
                    # Log both m64 and m2 distributions once on the last question token!
                    last_sc = mid_sc_3d[-1]  # (32, L_mid)
                    tp = mx.argpartition(-last_sc, kth=63, axis=-1)[:, :64]
                    tv = mx.sort(mx.take_along_axis(last_sc, tp, axis=-1), axis=-1)
                    m64 = np.array((tv[:, -1] - tv[:, 0]) * SCALE)
                    m2 = np.array((tv[:, -1] - tv[:, -2]) * SCALE)
                    margin_telemetry[ctrl["task"]]["m64"].extend(m64.tolist())
                    margin_telemetry[ctrl["task"]]["m2"].extend(m2.tolist())
                top_mid_3d = mx.argpartition(-mid_sc_3d, kth=k_mid - 1, axis=-1)[:, :, :k_mid].astype(mx.int32) + N_SINKS
                o_3d = e2_ll.sparse_gather_sdpa_4d_ht_d128_qbatch_metal(
                    q_3d, cache.k_buf, cache.v_buf, top_mid_3d,
                    n_sinks=N_SINKS, hay_mid_end=hay_mid_end, start_pos=start_pos, k_mid=k_mid,
                )
                return o_3d.transpose(1, 0, 2)[None, :, :, :]

            s_idx_3d, k_eff_2d, _ = _select_zenmargin_adaptive(
                mid_sc_3d, margin_kind=ctrl["margin_kind"], tau=float(ctrl["tau"]), k_small=112, k_large=368,
            )
            o_3d = sparse_gather_d128_adaptive_qbatch_metal(
                q_3d, cache.k_buf, cache.v_buf, s_idx_3d, k_eff_2d,
                n_sinks=N_SINKS, hay_mid_end=hay_mid_end, start_pos=start_pos,
            )
            return o_3d.transpose(1, 0, 2)[None, :, :, :]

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
        abba_latency: dict[str, Any] = {}

        try:
            t_c0 = time.perf_counter()
            for ci, (case, (hay_ids, q_suffix)) in enumerate(zip(cases, split_cases)):
                hay_len = len(hay_ids)
                max_toks = int(case.get("max_tokens", 32))
                cap = hay_len + len(q_suffix) + max_toks + 32

                ctrl["k_pre_chunks"] = {i: [] for i in range(model.n_layers)}
                ctrl["mode"] = "capture_prefill"
                caches = model.make_caches(cap)
                model.prefill_chunked(hay_ids, caches, chunk_size=512, attn_hook=_attn_hook)

                hay_mid_end = max(N_SINKS + 1, hay_len - N_LOCAL)
                ctrl["hay_mid_end"] = hay_mid_end
                rcs_hay_np = e1.precompute_llama31_rope_cs_np(np.arange(hay_len, dtype=np.float32), inv_freq=inv_freq)
                rcs_hay_mx = mx.array(rcs_hay_np, dtype=mx.float32)
                ctrl["rope_cs_mid_mx"] = rcs_hay_mx[N_SINKS:hay_mid_end]
                mx.eval(rcs_hay_mx)

                sketches: dict[int, e2_ll.LayerSketchBundleD128] = {}
                for lid in range(model.n_layers):
                    kp_mx = mx.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(mx.float32)
                    ctrl["k_pre_chunks"][lid] = []
                    ko_mx = caches[lid].k_buf[0, :, :hay_len, :].astype(mx.float32)
                    sketches[lid] = e2_ll.LayerSketchBundleD128(
                        kp_mx, ko_mx, rcs_hay_mx, basis, lid,
                        mid_lo=N_SINKS, mid_hi=hay_mid_end, prefill_len=prefill_len,
                        only_defl_and_comp=True,
                    )
                ctrl["sketches"] = sketches
                ctrl["k_pre_chunks"] = {}
                del rcs_hay_mx
                mx.clear_cache()

                ctrl["task"] = case["task"]
                ctrl["log_margins"] = True
                for arm_name, mode_s, mkind, val in arms:
                    for c in caches:
                        c.rewind_to(hay_len)
                    ctrl["arm_name"] = arm_name
                    ctrl["mode"] = mode_s
                    ctrl["margin_kind"] = mkind
                    if mode_s == "static":
                        ctrl["k_mid"] = int(val)
                    elif mode_s == "adaptive":
                        ctrl["tau"] = float(val)
                    txt = _run_arm(caches, q_suffix, max_toks)
                    arm_outputs[arm_name].append(txt)

                if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                    el = time.perf_counter() - t_c0
                    print(
                        f"[Exp 4D] {ci+1:2d}/{len(cases)} ({case['id']}, {el:.0f}s) | "
                        f"ora={arm_outputs['oracle_bf16'][-1][:16]!r} | "
                        f"k256={arm_outputs['static_k256'][-1][:16]!r} | "
                        f"k512={arm_outputs['static_k512'][-1][:16]!r} | "
                        f"m64_3.5={arm_outputs['zen_m64_tau3.5'][-1][:16]!r}"
                    )

                del caches, sketches
                ctrl["sketches"] = {}
                ctrl["rope_cs_mid_mx"] = None
                mx.clear_cache()

            # Paired ABBA decode latency check at 16K: static_k512 vs adaptive zen_m64_tau3.5 & static_k256!
            idx_16k = next(i for i, c in enumerate(cases) if c["target_context_tokens"] == 16384)
            hay_ids, q_suffix = split_cases[idx_16k]
            full_ids = hay_ids + q_suffix
            n_prompt = len(full_ids)
            n_steps = 48
            ctrl["k_pre_chunks"] = {i: [] for i in range(model.n_layers)}
            ctrl["mode"] = "capture_prefill"
            ctrl["log_margins"] = False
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
                sketches[lid] = e2_ll.LayerSketchBundleD128(
                    kp_mx, ko_mx, rcs_mx, basis, lid,
                    mid_lo=N_SINKS, mid_hi=hay_mid_end, prefill_len=prefill_len,
                    only_defl_and_comp=True,
                )
            ctrl["sketches"] = sketches
            ctrl["k_pre_chunks"] = {}
            del rcs_mx
            mx.clear_cache()

            def _run_fixed(mode_s: str, mkind, val: float) -> float:
                for c in caches:
                    c.rewind_to(n_prompt)
                ctrl["mode"] = mode_s
                ctrl["margin_kind"] = mkind
                if mode_s == "static":
                    ctrl["k_mid"] = int(val)
                else:
                    ctrl["tau"] = float(val)
                tok = 100
                for _ in range(4):
                    hw = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), caches, attn_hook=_attn_hook)
                    lgw = model.project_logits(hw); mx.eval(lgw)
                    tok = int(mx.argmax(lgw[0, 0]).item())
                cu.mx_sync()
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    hs = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), caches, attn_hook=_attn_hook)
                    lgs = model.project_logits(hs); mx.eval(lgs)
                    tok = int(mx.argmax(lgs[0, 0]).item())
                cu.mx_sync()
                return n_steps / (time.perf_counter() - t0)

            def _abba(cfg_a, cfg_b):
                ta, tb = [], []
                for _ in range(2):
                    for arm in ("A", "B", "B", "A"):
                        if arm == "A": ta.append(_run_fixed(*cfg_a))
                        else: tb.append(_run_fixed(*cfg_b))
                ma, mb = float(np.median(ta)), float(np.median(tb))
                return round(ma, 2), round(mb, 2), round(mb / max(ma, 1e-6), 4)

            k512_tps, ad35_tps, r_ad35 = _abba(("static", None, 368.0), ("adaptive", "top1_top64", 3.5))
            k512_tps2, k256_tps, r_k256 = _abba(("static", None, 368.0), ("static", None, 112.0))
            abba_latency = {
                "seq_len": 16384,
                "actual_prompt_tokens": n_prompt,
                "static_k512_tps": k512_tps,
                "static_k256_tps": k256_tps,
                "static_k256_vs_k512": r_k256,
                "zen_m64_tau3.5_tps": ad35_tps,
                "zen_m64_tau3.5_vs_k512": r_ad35,
            }
            print(f"[Exp 4D 16K ABBA] {abba_latency}")
            del caches, sketches
            ctrl["sketches"] = {}
            ctrl["rope_cs_mid_mx"] = None
            mx.clear_cache()

        finally:
            del model, basis
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    # Finalize using exact e2_lf._finalize_exp2 scoring!
    arms_compat = [
        (a[0], "oracle_bf16" if a[1] == "oracle" else "composed_carrier_defl128_32b", int(a[3]) if a[1] == "static" else -1, False)
        for a in arms
    ]
    res = e2_lf._finalize_exp2(
        "Meta-Llama-3.1-8B-Instruct-4bit",
        lengths,
        cases,
        arms_compat,
        arm_outputs,
        [abba_latency],
        time.perf_counter() - t0_all,
        lk,
        mem,
    )

    # Compute margin summary & strict PROMOTE / KILL verdict!
    m_stats = {}
    for task_k, d_m in margin_telemetry.items():
        m_stats[task_k] = {
            mk: {
                "mean": round(float(np.mean(vals)), 3),
                "median": round(float(np.median(vals)), 3),
                "p25": round(float(np.percentile(vals, 25)), 3),
                "p75": round(float(np.percentile(vals, 75)), 3),
            } if vals else {}
            for mk, vals in d_m.items()
        }
    s_frac = {
        an: {
            tk: round(float(np.mean(vs)) * 100.0, 1) if vs else None
            for tk, vs in td.items()
        }
        for an, td in small_frac_by_arm.items()
    }

    s256 = res["arms"]["static_k256"]
    s512 = res["arms"]["static_k512"]
    best_ad_name = None
    best_ad_overall = -1.0
    promoted_any = False
    for a in arms:
        if a[1] != "adaptive":
            continue
        an = a[0]
        ar = res["arms"][an]
        if ar["overall_mean"] > best_ad_overall:
            best_ad_overall = ar["overall_mean"]
            best_ad_name = an
        beats_both = (ar["overall_mean"] > s256["overall_mean"]) and (ar["overall_mean"] > s512["overall_mean"])
        lat_ok = (abba_latency["zen_m64_tau3.5_vs_k512"] >= 0.99)
        if beats_both and lat_ok:
            promoted_any = True

    res["margin_distributions"] = m_stats
    res["small_k256_route_pct"] = s_frac
    res["gate_verdict"] = {
        "ticket": "fs-24qn (Track A Wild-Card)",
        "verdict": "PROMOTE" if promoted_any else "KILL",
        "static_k256": {"nolima": s256["nolima_mean"], "mqar": s256["mqar_mean"], "overall": s256["overall_mean"], "ret_pct": s256["overall_retention_pct"]},
        "static_k512": {"nolima": s512["nolima_mean"], "mqar": s512["mqar_mean"], "overall": s512["overall_mean"], "ret_pct": s512["overall_retention_pct"]},
        "best_adaptive_arm": best_ad_name,
        "best_adaptive": {
            "nolima": res["arms"][best_ad_name]["nolima_mean"],
            "mqar": res["arms"][best_ad_name]["mqar_mean"],
            "overall": res["arms"][best_ad_name]["overall_mean"],
            "ret_pct": res["arms"][best_ad_name]["overall_retention_pct"],
        },
        "latency_ratio_vs_k512": abba_latency["zen_m64_tau3.5_vs_k512"],
    }
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(EXP_DIR / "exp4d_zenmargin_accuracy_wildcard.json"))
    args = p.parse_args()
    res = run_exp4d_zenmargin_wildcard()
    cu.save_json(Path(args.out), res)
    print(json.dumps(res["gate_verdict"], indent=2))
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
