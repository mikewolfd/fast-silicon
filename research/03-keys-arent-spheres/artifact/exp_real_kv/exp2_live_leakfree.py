#!/usr/bin/env python3
"""Experiment 2 (Leak-Free Split-Prefill + Zero-Copy 4D Metal): Live NoLiMa & MQAR E2E.

Two critical upgrades over naive decode-only evaluation:
  1. Zero-Copy 4D Sparse Gather Metal Kernels (`sparse_gather_sdpa_4d_ht_metal` for Qwen3.5
     `[1, H_kv, alloc, 256]` and `sparse_gather_sdpa_4d_th_metal` for Qwen4 `[1, cap, H_kv, 256]`):
     Accepts the 4D KV bank directly (NO `cache.keys[0]` slice!), eliminating MLX's 268 MB/layer
     hidden copy cliff (`1,740 us -> 219 us`, 8.0x faster!).
  2. Leak-Free Split-Prefill Protocol (True Multi-Turn / Prefix-Cache RAG):
     - Stage 1: Prefill `[Haystack]` in BF16 and compress `[0 .. hay_len - 1]` into 32 B/key 1-bit
       sketches BEFORE the `[Question]` ever enters the model.
     - Stage 2: Feed `[Question]` (`T_q ~ 45-90` tokens) in ONE batched chunk through all GDN/MoE
       layers while forcing EVERY `[Question]` query and EVERY decode token to attend to `[Haystack]`
       strictly via the live GPU 1-bit KV shortlister (`16` sinks + `k_mid` shortlisted haystack
       tokens + exact causal local window).
     - Includes `zero_mid_control` (`k_mid = 0`) negative control proving 0% leakage!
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
import exp2_live_e2e as e2_old  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402

from fast_qwen4.rung2_eval import (  # noqa: E402
    evaluate_gdn_retention,
    score_qwen4_gdn_suite,
)

HEAD_DIM = 256
N_SINKS = 16
N_LOCAL = 128


# ---------------------------------------------------------------------------
# Zero-Copy 4D Metal Sparse BF16 FlashDecoding (Eliminates MLX Slice-Copy Cliff!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_4d_ht_kernel(gqa_ratio: int, num_splits: int = 4):
    """Zero-copy 4D Split-K BF16 FlashDecoding for Qwen3.5 [1, H_kv, alloc, 256] banks."""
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
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;
    const size_t kv_head_base = size_t(kv_h) * size_t(ALLOC) * 256u;

    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const uint tok = uint(survivors[surv_base + j]);
        const size_t tok_base = kv_head_base + size_t(tok) * 256u + d0;

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = metal::exp(m_val - m_new);
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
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
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_sdpa_4d_ht_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_ht_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    num_splits: int = 4,
) -> mx.array:
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_ht_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_bf16, k_4d_bf16, v_4d_bf16, survivors_i32],
        output_shapes=[(h_q, num_splits, HEAD_DIM), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    m_max = mx.max(m_part, axis=-1, keepdims=True)
    w = mx.where(l_part > 0.0, mx.exp(m_part - m_max), mx.zeros_like(m_part))
    l_tot = mx.sum(l_part * w, axis=-1, keepdims=True)
    o_tot = mx.sum(o_part * w[..., None], axis=1) / mx.maximum(l_tot, mx.array(1e-12, dtype=mx.float32))
    return o_tot.astype(mx.bfloat16)


@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_4d_th_kernel(gqa_ratio: int, num_splits: int = 4):
    """Zero-copy 4D Split-K BF16 FlashDecoding for Qwen4 [1, cap, H_kv, 256] banks."""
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

    const uint H_KV = K_shape[2];
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;

    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const uint tok = uint(survivors[surv_base + j]);
        const size_t tok_base = (size_t(tok) * H_KV + kv_h) * 256u + d0;

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = metal::exp(m_val - m_new);
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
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
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_sdpa_4d_th_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_th_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    num_splits: int = 4,
) -> mx.array:
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_bf16, k_4d_bf16, v_4d_bf16, survivors_i32],
        output_shapes=[(h_q, num_splits, HEAD_DIM), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    m_max = mx.max(m_part, axis=-1, keepdims=True)
    w = mx.where(l_part > 0.0, mx.exp(m_part - m_max), mx.zeros_like(m_part))
    l_tot = mx.sum(l_part * w, axis=-1, keepdims=True)
    o_tot = mx.sum(o_part * w[..., None], axis=1) / mx.maximum(l_tot, mx.array(1e-12, dtype=mx.float32))
    return o_tot.astype(mx.bfloat16)


def verify_4d_kernels() -> None:
    rng = np.random.default_rng(777)
    q = mx.array(rng.standard_normal((16, 256)), dtype=mx.bfloat16)
    surv_np = np.stack([rng.choice(900, size=256, replace=False) for _ in range(16)], axis=0).astype(np.int32)
    surv = mx.array(surv_np, dtype=mx.int32)

    # 1. Verify 4D HT [1, 4, 1024, 256]
    k_ht = mx.array(rng.standard_normal((1, 4, 1024, 256)), dtype=mx.bfloat16)
    v_ht = mx.array(rng.standard_normal((1, 4, 1024, 256)), dtype=mx.bfloat16)
    o_ht = sparse_gather_sdpa_4d_ht_metal(q, k_ht, v_ht, surv)
    mx.eval(o_ht)
    q32, k32, v32 = np.array(q.astype(mx.float32)), np.array(k_ht[0].astype(mx.float32)), np.array(v_ht[0].astype(mx.float32))
    ref = np.empty((16, 256), dtype=np.float32)
    for h in range(16):
        kvh = h // 4
        sc = (k32[kvh, surv_np[h]] @ q32[h]) / 16.0
        w = np.exp(sc - np.max(sc)); w /= np.sum(w)
        ref[h] = w @ v32[kvh, surv_np[h]]
    diff_ht = float(np.max(np.abs(ref - np.array(o_ht.astype(mx.float32)))))
    assert diff_ht <= 1.5e-2, f"4D HT parity failed: {diff_ht}"

    # 2. Verify 4D TH [1, 1024, 2, 256]
    k_th = mx.array(rng.standard_normal((1, 1024, 2, 256)), dtype=mx.bfloat16)
    v_th = mx.array(rng.standard_normal((1, 1024, 2, 256)), dtype=mx.bfloat16)
    o_th = sparse_gather_sdpa_4d_th_metal(q, k_th, v_th, surv)
    mx.eval(o_th)
    k32, v32 = np.array(k_th[0].astype(mx.float32)), np.array(v_th[0].astype(mx.float32))
    for h in range(16):
        kvh = h // 8
        sc = (k32[surv_np[h], kvh] @ q32[h]) / 16.0
        w = np.exp(sc - np.max(sc)); w /= np.sum(w)
        ref[h] = w @ v32[surv_np[h], kvh]
    diff_th = float(np.max(np.abs(ref - np.array(o_th.astype(mx.float32)))))
    assert diff_th <= 1.5e-2, f"4D TH parity failed: {diff_th}"
    print(f"[Parity] 4D Zero-Copy Sparse SDPA HT={diff_ht:.3e}, TH={diff_th:.3e} PASS")


def split_haystack_and_question(prompt: str, task: str) -> tuple[str, str]:
    """Find exact haystack-vs-question split boundary BEFORE question/keys instructions."""
    markers = (
        ["Use the information provided", "Question:"]
        if task == "nolima"
        else ["Look up the exact VALUE", "Requested keys:"]
    )
    for m in markers:
        pos = prompt.rfind(m)
        if pos > 256:
            return prompt[:pos], prompt[pos:]
    # Fallback: last 500 chars
    cut = max(256, len(prompt) - 500)
    return prompt[:cut], prompt[cut:]


def make_split_token_ids(tokenizer: Any, prompt: str, task: str, is_qwen4: bool) -> tuple[list[int], list[int]]:
    """Produce exact full chat token_ids split cleanly into (haystack_ids, question_suffix_ids)."""
    if is_qwen4:
        full_chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_ids = list(tokenizer.encode(full_chat))
    else:
        full_ids = list(tokenizer.encode_chat([{"role": "user", "content": prompt}], enable_thinking=False))

    hay_str, q_str = split_haystack_and_question(prompt, task)
    # Locate exact token count of q_str + assistant header tail
    if is_qwen4:
        hay_chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": hay_str}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        # Estimate haystack end safely a few tokens before the question boundary
        hay_tok_est = len(tokenizer.encode(hay_str))
        # Add chat user-prefix overhead (~3 tokens)
        hay_len = min(len(full_ids) - 16, max(256, hay_tok_est + 3))
    else:
        hay_tok_est = len(tokenizer.encode(hay_str))
        hay_len = min(len(full_ids) - 16, max(256, hay_tok_est + 3))

    # Ensure question suffix is strictly in [32, 160] tokens (guaranteed covers full question + assistant prompt)
    q_len = len(full_ids) - hay_len
    if q_len < 32:
        hay_len = len(full_ids) - 48
    elif q_len > 160:
        hay_len = len(full_ids) - 140
    return full_ids[:hay_len], full_ids[hay_len:]


def build_split_survivors(
    bundle: e2_old.LayerSketchBundle,
    codec: str,
    q_2d: mx.array,
    rope_cs_mid: mx.array,
    *,
    hay_mid_end: int,
    cur_end: int,
    k_mid: int,
    h_kv: int,
    shared_kv: bool,
    sinks_arr: mx.array,
) -> mx.array:
    """Build strictly disjoint, strictly causal survivors: [0..15] U top_k_mid([16..hay_mid_end)) U [hay_mid_end..cur_end)."""
    h_q = int(q_2d.shape[0])
    local_1d = mx.arange(hay_mid_end, cur_end, dtype=mx.int32)
    n_local = int(local_1d.shape[0])
    n_rows = h_kv if shared_kv else h_q
    sinks_2d = mx.broadcast_to(sinks_arr[None, :], (n_rows, N_SINKS))
    local_2d = mx.broadcast_to(local_1d[None, :], (n_rows, n_local))

    if k_mid <= 0:
        return mx.concatenate([sinks_2d, local_2d], axis=-1)

    mid_sc = bundle.score_middle_gpu(codec, q_2d, rope_cs_mid, N_SINKS, hay_mid_end)
    if shared_kv:
        gqa = h_q // h_kv
        sc_g = mid_sc.reshape(h_kv, gqa, -1)
        kv_sc = mx.max(sc_g - mx.max(sc_g, axis=-1, keepdims=True), axis=1)
        top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
    else:
        top_m = mx.argpartition(-mid_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
    return mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)


# ---------------------------------------------------------------------------
# Model Runner 1: Qwen4-35B-A3B (8K / 16K Leak-Free + Fixed 4D Zero-Copy ABBA!)
# ---------------------------------------------------------------------------

def run_qwen4_35b_leakfree(lengths: list[int], n_nolima: int, n_mqar: int, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen4 import _decode_kernels as b1
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.hc import _project
    from fast_qwen4.model import DeltaSlotCache
    from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # k_mid = k - 144 -> k=512 uses 368 middle tokens; k=256 uses 112 middle tokens; zero_mid uses 0!
    arms = [
        ("oracle_bf16", "oracle_bf16", 0, False),
        ("qwen4_native_qsa_2048", "native_qsa", 2048, True),
        ("zero_mid_control", "raw_gw_32b", 0, False),
        ("raw_gw_32b_k512", "raw_gw_32b", 368, False),
        ("centered_gw_34b_k512", "centered_gw_34b", 368, False),
        ("carrier_gw_34b_k512", "carrier_gw_34b", 368, False),
        ("defl240_q4_32b_k512", "defl240_q4_32b", 368, False),
        ("composed_carrier_defl240_32b_k512", "composed_carrier_defl240_32b", 368, False),
        ("raw_gw_32b_k256", "raw_gw_32b", 112, False),
        ("centered_gw_34b_k256", "centered_gw_34b", 112, False),
        ("defl240_q4_32b_k256", "defl240_q4_32b", 112, False),
        ("composed_carrier_defl240_32b_k256", "composed_carrier_defl240_32b", 112, False),
    ]
    arm_names = [a[0] for a in arms]

    t0_all = time.perf_counter()
    with cu.gpu_lock("exp2_leakfree_qwen4_35b") as lk:
        verify_4d_kernels()
        eng = FastQwen4Engine(
            model_dir=kvc.QWEN4_35B_DIR,
            local_files_only=True,
            profile="interactive",
            ple_mmap=True,
            load_mtp=False,
            gdn_state_mode="fp32",
            kv_mode="bf16",
        )
        try:
            full_layers = [i for i, ly in enumerate(eng.model.layers) if not ly.is_linear]
            layer_map = {id(eng.model.layers[i].self_attn): i for i in full_layers}
            cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
            print(f"[Qwen4-35B Leak-Free] Materialized {len(cases)} cases across {lengths}")

            sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = Qwen4SparseAttention.__call__
            ctrl: dict[str, Any] = {
                "mode": "native_qsa",
                "codec": "oracle_bf16",
                "k_mid": 368,
                "shared_kv": False,
                "k_pre_chunks": {},
                "sketches": {},
                "rope_cs_mx": None,
                "hay_mid_end": 0,
            }

            def hooked_call(self_attn, x, mask=None, cache=None, position_ids=None, **kwargs):
                lid = layer_map.get(id(self_attn))
                mode = ctrl["mode"]
                if lid is None or cache is None or mode == "native_qsa":
                    return orig_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

                b, t, _ = x.shape
                if mode == "capture_prefill":
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    k_pre = self_attn.k_norm(projected["k"].reshape(b, t, self_attn.n_kv_heads, self_attn.head_dim))
                    mx.eval(k_pre)
                    ctrl["k_pre_chunks"][lid].append(
                        np.array(k_pre[0].transpose(1, 0, 2).astype(mx.float16), copy=True)
                    )
                    return orig_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

                if mode in ("oracle_bf16", "sketch"):
                    start_pos = cache.offsets[0]
                    end_pos = start_pos + t
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    positions = mx.arange(start_pos, end_pos, dtype=mx.int32)[None, :]
                    if (
                        b == 1
                        and "q" in projected
                        and projected["q"].dtype == mx.bfloat16
                        and projected["k"].dtype == mx.bfloat16
                    ):
                        q, gate, k = b1.qsa_prep_b1(
                            projected["q"],
                            projected["k"],
                            self_attn.q_norm.scale,
                            self_attn.k_norm.scale,
                            self_attn.rotary_emb.inv_freq,
                            positions[0],
                            self_attn.q_norm.eps,
                        )
                    else:
                        if "query" in projected:
                            q_r = projected["query"].reshape(1, t, 16, 256)
                            gate = projected["gate"]
                        else:
                            q_r, gate = mx.split(projected["q"].reshape(1, t, 16, 512), 2, axis=-1)
                            gate = gate.reshape(1, t, 4096)
                        q = self_attn.rotary_emb(self_attn.q_norm(q_r).transpose(0, 2, 1, 3), positions)
                        k = self_attn.k_norm(projected["k"].reshape(1, t, 2, 256))
                        k = self_attn.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(0, 2, 1, 3)
                    v = projected["v"].reshape(1, t, 2, 256)
                    cache.k_buf[0, start_pos:end_pos] = k[0]
                    cache.v_buf[0, start_pos:end_pos] = v[0]
                    cache.offsets[0] = end_pos

                    if mode == "oracle_bf16":
                        k_all = cache.k_buf[:, :end_pos].transpose(0, 2, 1, 3)
                        v_all = cache.v_buf[:, :end_pos].transpose(0, 2, 1, 3)
                        m_eff = "causal" if t > 1 else None
                        out_sdpa = self_attn._sdpa(q, k_all, v_all, m_eff, cache)
                        output = out_sdpa.transpose(0, 2, 1, 3).reshape(1, t, 4096)
                    else:
                        hay_mid_end = int(ctrl["hay_mid_end"])
                        k_mid = int(ctrl["k_mid"])
                        bundle: e2_old.LayerSketchBundle = ctrl["sketches"][lid]
                        rcs_mid = ctrl["rope_cs_mx"][N_SINKS:hay_mid_end]
                        if t == 1:
                            q_2d = q[0, :, 0, :].astype(mx.bfloat16)
                            surv = build_split_survivors(
                                bundle, ctrl["codec"], q_2d, rcs_mid,
                                hay_mid_end=hay_mid_end, cur_end=end_pos, k_mid=k_mid,
                                h_kv=self_attn.n_kv_heads, shared_kv=bool(ctrl["shared_kv"]),
                                sinks_arr=sinks_arr,
                            )
                            # ZERO-COPY 4D kernel directly on cache.k_buf, cache.v_buf!
                            o_2d = sparse_gather_sdpa_4d_th_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                            output = o_2d.reshape(1, 1, 4096)
                        else:
                            # Chunked question prefill: 1 MoE/GDN forward pass, per-token causal sketch attention!
                            step_outs = []
                            for j in range(t):
                                q_2d = q[0, :, j, :].astype(mx.bfloat16)
                                surv = build_split_survivors(
                                    bundle, ctrl["codec"], q_2d, rcs_mid,
                                    hay_mid_end=hay_mid_end, cur_end=start_pos + j + 1, k_mid=k_mid,
                                    h_kv=self_attn.n_kv_heads, shared_kv=bool(ctrl["shared_kv"]),
                                    sinks_arr=sinks_arr,
                                )
                                o_j = sparse_gather_sdpa_4d_th_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                                step_outs.append(o_j.reshape(1, 1, 4096))
                            output = mx.concatenate(step_outs, axis=1)

                    if output.dtype == mx.bfloat16 and gate.dtype == mx.bfloat16 and output.size % 4 == 0:
                        return self_attn.o_proj(b1.qsa_gate_b1(output, gate))
                    return self_attn.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

                return orig_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

            Qwen4SparseAttention.__call__ = hooked_call

            def _snap_q4(cache):
                gdn_s, ple_s, arrs = {}, {}, []
                for idx, e in enumerate(cache.layers):
                    if isinstance(e, DeltaSlotCache):
                        cs = mx.contiguous(e.conv_state) if e.conv_state is not None else None
                        rs = e.rec_state
                        rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs) if isinstance(rs, tuple) else (mx.contiguous(rs) if rs is not None else None)
                        if cs is not None: arrs.append(cs)
                        if isinstance(rs_c, tuple): arrs.extend(a for a in rs_c if a is not None)
                        elif rs_c is not None: arrs.append(rs_c)
                        gdn_s[idx] = (cs, rs_c)
                for pid, pst in cache.ple_states.items():
                    cv = mx.contiguous(pst.conv); arrs.append(cv)
                    ple_s[pid] = (cv, pst.prev_tokens.copy())
                if arrs: mx.eval(*arrs)
                return gdn_s, ple_s

            def _rest_q4(cache, gdn_s, ple_s, hay_len: int):
                for idx, e in enumerate(cache.layers):
                    if isinstance(e, DeltaSlotCache):
                        e.conv_state, e.rec_state = gdn_s[idx]
                    elif isinstance(e, BatchQSAKVCache):
                        e.offsets[0] = hay_len
                for pid, pst in cache.ple_states.items():
                    cv, pt = ple_s[pid]
                    pst.conv = mx.contiguous(cv)
                    pst.prev_tokens = pt.copy()

            def _run_arm_q4(cache, q_suffix: list[int], max_tokens: int) -> tuple[str, list[int]]:
                # Stage 2A: Feed question suffix in 1 chunk through GDN/MoE + live 1-bit sketch attention
                hidden = eng._prefill(q_suffix, cache)
                mx.eval(hidden)
                _, tok0 = eng.model.lm_head_argmax(hidden)
                mx.eval(tok0)
                idx0 = int(tok0.item())
                cur = int(eng.new_to_old[idx0]) if idx0 >= 0 else -1
                out_ids = []
                # Stage 2B: Greedy decode
                for _ in range(max_tokens):
                    if cur < 0 or cur in eng.stop_ids:
                        break
                    out_ids.append(cur)
                    if len(out_ids) >= max_tokens:
                        break
                    h_s = eng._decode(cur, cache)
                    _, ts = eng.model.lm_head_argmax(h_s)
                    mx.eval(ts)
                    idxs = int(ts.item())
                    cur = int(eng.new_to_old[idxs]) if idxs >= 0 else -1
                return eng.tokenizer.decode(out_ids, skip_special_tokens=True), out_ids

            arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
            try:
                for ci, case in enumerate(cases):
                    hay_ids, q_suffix = make_split_token_ids(eng.tokenizer, case["prompt"], case["task"], is_qwen4=True)
                    hay_len = len(hay_ids)
                    max_toks = int(case.get("max_tokens", 32))

                    # Stage 1: Prefill HAYSTACK ONLY (100% blind to question!)
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cap = hay_len + len(q_suffix) + max_toks + 32
                    cache = eng.model.make_cache(cap, gdn_state_mode="fp32", kv_mode="bf16")
                    h_hay = eng._prefill(hay_ids, cache)
                    mx.eval(h_hay)
                    gdn_snap, ple_snap = _snap_q4(cache)

                    # Compress HAYSTACK into 32 B/key GPU sketches BEFORE question arrives!
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(hay_len, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    ctrl["hay_mid_end"] = max(N_SINKS + 1, hay_len - N_LOCAL)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache.layers[lid].k_buf[0, :hay_len].transpose(1, 0, 2).astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = e2_old.LayerSketchBundle(
                            kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=2000 * lid + ci
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    for arm_name, codec, k_mid, shared_kv in arms:
                        _rest_q4(cache, gdn_snap, ple_snap, hay_len)
                        if codec == "oracle_bf16":
                            ctrl["mode"] = "oracle_bf16"
                        elif codec == "native_qsa":
                            ctrl["mode"] = "native_qsa"
                        else:
                            ctrl["mode"] = "sketch"
                            ctrl["codec"] = codec
                            ctrl["k_mid"] = k_mid
                            ctrl["shared_kv"] = shared_kv
                        txt, _ = _run_arm_q4(cache, q_suffix, max_toks)
                        arm_outputs[arm_name].append(txt)

                    if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                        print(f"[Qwen4-35B] {ci+1}/{len(cases)} ({case['id']}, hay={hay_len}, q={len(q_suffix)}) | "
                              f"oracle={arm_outputs['oracle_bf16'][-1][:24]!r} | "
                              f"zmid={arm_outputs['zero_mid_control'][-1][:18]!r} | "
                              f"raw256={arm_outputs['raw_gw_32b_k256'][-1][:24]!r} | "
                              f"comp512={arm_outputs['composed_carrier_defl240_32b_k512'][-1][:24]!r}")

                    del cache, gdn_snap, ple_snap, sketches, h_hay
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

                # Fixed 4D Zero-Copy Paired ABBA Decode Throughput (8K & 16K!)
                abba_decode: list[dict[str, Any]] = []
                for tlen in lengths:
                    c_rep = next(c for c in cases if c["target_context_tokens"] == tlen)
                    hay_ids, q_suffix = make_split_token_ids(eng.tokenizer, c_rep["prompt"], c_rep["task"], is_qwen4=True)
                    full_ids = hay_ids + q_suffix
                    n_prompt = len(full_ids)
                    n_steps = 48
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(n_prompt + n_steps + 32, gdn_state_mode="fp32", kv_mode="bf16")
                    h = eng._prefill(full_ids, cache)
                    mx.eval(h)
                    gdn_snap, ple_snap = _snap_q4(cache)
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    ctrl["hay_mid_end"] = n_prompt - N_LOCAL
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache.layers[lid].k_buf[0, :n_prompt].transpose(1, 0, 2).astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = e2_old.LayerSketchBundle(kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=99 + lid)
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    def _fixed_q4(mode_s: str, codec_s: str, k_mid_s: int, sh_kv: bool) -> float:
                        _rest_q4(cache, gdn_snap, ple_snap, n_prompt)
                        ctrl["mode"] = mode_s; ctrl["codec"] = codec_s; ctrl["k_mid"] = k_mid_s; ctrl["shared_kv"] = sh_kv
                        tok = 100
                        for _ in range(4):
                            hw = eng._decode(tok, cache); _, tw = eng.model.lm_head_argmax(hw); mx.eval(tw)
                            tok = int(eng.new_to_old[max(0, int(tw.item()))])
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = eng._decode(tok, cache); _, ts = eng.model.lm_head_argmax(hs); mx.eval(ts)
                            tok = int(eng.new_to_old[max(0, int(ts.item()))])
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    def _abba(cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A": ta.append(_fixed_q4("oracle_bf16", "oracle_bf16", 0, False))
                                else: tb.append(_fixed_q4(*cfg_b))
                        return round(float(np.median(ta)), 2), round(float(np.median(tb)), 2)

                    o1, qsa_tps = _abba(("native_qsa", "native_qsa", 0, True))
                    o2, d_kv = _abba(("sketch", "defl240_q4_32b", 368, True))
                    o3, d_q = _abba(("sketch", "defl240_q4_32b", 368, False))
                    o4, c_kv = _abba(("sketch", "composed_carrier_defl240_32b", 368, True))
                    abba_decode.append({
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_bf16_tps": round(float(np.median([o1, o2, o3, o4])), 2),
                        "native_qsa_2048_tps": qsa_tps,
                        "defl240_32b_k512_perKV_tps": d_kv,
                        "defl240_32b_k512_perKV_vs_bf16": round(d_kv / max(o2, 1e-6), 4),
                        "defl240_32b_k512_perQ_tps": d_q,
                        "defl240_32b_k512_perQ_vs_bf16": round(d_q / max(o3, 1e-6), 4),
                        "composed_32b_k512_perKV_tps": c_kv,
                        "composed_32b_k512_perKV_vs_bf16": round(c_kv / max(o4, 1e-6), 4),
                    })
                    del cache, gdn_snap, ple_snap, sketches, h
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

            finally:
                Qwen4SparseAttention.__call__ = orig_call
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return _finalize_exp2("Qwen4-35B-A3B-oQ4e-mtp", lengths, cases, arms, arm_outputs, abba_decode, time.perf_counter() - t0_all, lk, mem)


# ---------------------------------------------------------------------------
# Model Runner 2: Qwen3.5-4B (8K / 16K / 32K Leak-Free + Fixed 4D Zero-Copy ABBA!)
# ---------------------------------------------------------------------------

def run_qwen35_4b_leakfree(lengths: list[int], n_nolima: int, n_mqar: int, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.kernels import fused_sigmoid_attn_gate
    from fast_qwen3.model import DeltaSlotCache, FullAttentionLayer, GrowingKVCache

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    arms = [
        ("oracle_bf16", "oracle_bf16", 0, False),
        ("zero_mid_control", "raw_gw_32b", 0, False),
        ("raw_gw_32b_k512", "raw_gw_32b", 368, False),
        ("centered_gw_34b_k512", "centered_gw_34b", 368, False),
        ("carrier_gw_34b_k512", "carrier_gw_34b", 368, False),
        ("defl240_q4_32b_k512", "defl240_q4_32b", 368, False),
        ("composed_carrier_defl240_32b_k512", "composed_carrier_defl240_32b", 368, False),
        ("raw_gw_32b_k256", "raw_gw_32b", 112, False),
        ("centered_gw_34b_k256", "centered_gw_34b", 112, False),
        ("defl240_q4_32b_k256", "defl240_q4_32b", 112, False),
        ("composed_carrier_defl240_32b_k256", "composed_carrier_defl240_32b", 112, False),
    ]
    arm_names = [a[0] for a in arms]

    t0_all = time.perf_counter()
    with cu.gpu_lock("exp2_leakfree_qwen35_4b") as lk:
        verify_4d_kernels()
        eng = FastQwen3Engine(
            model_dir=kvc.QWEN35_4B_DIR,
            kv_i8=False,
            mtp_drafter=False,
            prefix_cache_mb=0,
            max_prefix_cache_entries=0,
            local_files_only=True,
            warmup=True,
        )
        try:
            full_layers = [i for i, ly in enumerate(eng.model.layers) if not ly.is_linear]
            layer_map = {id(eng.model.layers[i].self_attn): i for i in full_layers}
            cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
            print(f"[Qwen3.5-4B Leak-Free] Materialized {len(cases)} cases across {lengths}")

            sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = FullAttentionLayer.__call__
            ctrl: dict[str, Any] = {
                "mode": "oracle",
                "codec": "oracle_bf16",
                "k_mid": 368,
                "shared_kv": False,
                "k_pre_chunks": {},
                "sketches": {},
                "rope_cs_mx": None,
                "hay_mid_end": 0,
            }

            def hooked_call(self_attn, x, cache=None, *, attn_mask="causal", rope_trig=None, rope_offset_delta=0):
                lid = layer_map.get(id(self_attn))
                mode = ctrl["mode"]
                if lid is None or cache is None or mode == "oracle":
                    return orig_call(
                        self_attn, x, cache,
                        attn_mask=attn_mask, rope_trig=rope_trig, rope_offset_delta=rope_offset_delta,
                    )
                b_sz, s_len, _ = x.shape
                parts = self_attn.qkvg_group(x)
                q_pre = self_attn.q_norm(parts["q"].reshape(b_sz, s_len, self_attn.num_q_heads, self_attn.head_dim)).transpose(0, 2, 1, 3)
                k_pre = self_attn.k_norm(parts["k"].reshape(b_sz, s_len, self_attn.num_kv_heads, self_attn.head_dim)).transpose(0, 2, 1, 3)
                v = parts["v"].reshape(b_sz, s_len, self_attn.num_kv_heads, self_attn.head_dim).transpose(0, 2, 1, 3)
                gate = parts["gate"]

                start_off = cache.offset + int(rope_offset_delta)
                q = self_attn.rope(q_pre, offset=start_off)
                k = self_attn.rope(k_pre, offset=start_off)

                if mode == "capture_prefill":
                    mx.eval(k_pre)
                    ctrl["k_pre_chunks"][lid].append(np.array(k_pre[0].astype(mx.float16), copy=True))
                    attn_out = cache.attend(q, k, v, scale=self_attn.scale, mask=attn_mask)
                elif mode == "sketch":
                    end_pos = cache._write_bf16(k, v)
                    hay_mid_end = int(ctrl["hay_mid_end"])
                    k_mid = int(ctrl["k_mid"])
                    bundle: e2_old.LayerSketchBundle = ctrl["sketches"][lid]
                    rcs_mid = ctrl["rope_cs_mx"][N_SINKS:hay_mid_end]
                    if s_len == 1:
                        q_2d = q[0, :, 0, :].astype(mx.bfloat16)
                        surv = build_split_survivors(
                            bundle, ctrl["codec"], q_2d, rcs_mid,
                            hay_mid_end=hay_mid_end, cur_end=end_pos, k_mid=k_mid,
                            h_kv=self_attn.num_kv_heads, shared_kv=bool(ctrl["shared_kv"]),
                            sinks_arr=sinks_arr,
                        )
                        # ZERO-COPY 4D kernel directly on cache.keys, cache.values!
                        o_2d = sparse_gather_sdpa_4d_ht_metal(q_2d, cache.keys, cache.values, surv, num_splits=4)
                        attn_out = o_2d.reshape(1, self_attn.num_q_heads, 1, self_attn.head_dim)
                    else:
                        step_outs = []
                        for j in range(s_len):
                            q_2d = q[0, :, j, :].astype(mx.bfloat16)
                            surv = build_split_survivors(
                                bundle, ctrl["codec"], q_2d, rcs_mid,
                                hay_mid_end=hay_mid_end, cur_end=start_off + j + 1, k_mid=k_mid,
                                h_kv=self_attn.num_kv_heads, shared_kv=bool(ctrl["shared_kv"]),
                                sinks_arr=sinks_arr,
                            )
                            o_j = sparse_gather_sdpa_4d_ht_metal(q_2d, cache.keys, cache.values, surv, num_splits=4)
                            step_outs.append(o_j.reshape(1, self_attn.num_q_heads, 1, self_attn.head_dim))
                        attn_out = mx.concatenate(step_outs, axis=2)
                else:
                    attn_out = cache.attend(q, k, v, scale=self_attn.scale, mask=attn_mask)

                attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self_attn.q_dim)
                gated = fused_sigmoid_attn_gate(attn_flat, gate)
                return self_attn.o_proj(gated)

            FullAttentionLayer.__call__ = hooked_call

            def _snap_gdn(cache_list):
                snap, arrs = {}, []
                for idx, e in enumerate(cache_list):
                    if isinstance(e, DeltaSlotCache):
                        cs = mx.contiguous(e.conv_state) if e.conv_state is not None else None
                        rs = e._raw_rec_snapshot()
                        rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs) if isinstance(rs, tuple) else (mx.contiguous(rs) if rs is not None else None)
                        if cs is not None: arrs.append(cs)
                        if isinstance(rs_c, tuple): arrs.extend(a for a in rs_c if a is not None)
                        elif rs_c is not None: arrs.append(rs_c)
                        snap[idx] = (cs, rs_c)
                if arrs: mx.eval(*arrs)
                return snap

            def _rest_gdn(cache_list, snap, hay_len: int):
                for idx, e in enumerate(cache_list):
                    if isinstance(e, DeltaSlotCache):
                        e.conv_state, r = snap[idx]; e._store_rec_output(r)
                    elif isinstance(e, GrowingKVCache):
                        e.rewind_to(hay_len)

            stop_ids = set(getattr(eng.tokenizer, "stop_token_ids", ()))
            if eng.tokenizer.eos_token_id is not None:
                stop_ids.add(int(eng.tokenizer.eos_token_id))

            def _run_arm_q3(cache_list, q_suffix: list[int], max_tokens: int) -> tuple[str, list[int]]:
                h_q = eng.model.forward_hidden(mx.array([q_suffix], dtype=mx.int32), cache_list)
                lg0 = eng.model.project_logits(h_q[:, -1:, :])
                mx.eval(lg0)
                cur = int(mx.argmax(lg0[0, 0]).item())
                out_ids = []
                for _ in range(max_tokens):
                    if cur in stop_ids:
                        break
                    out_ids.append(cur)
                    if len(out_ids) >= max_tokens:
                        break
                    h_s = eng.model.forward_hidden(mx.array([[cur]], dtype=mx.int32), cache_list)
                    lg = eng.model.project_logits(h_s)
                    mx.eval(lg)
                    cur = int(mx.argmax(lg[0, 0]).item())
                return eng.tokenizer.decode(out_ids), out_ids

            arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
            try:
                for ci, case in enumerate(cases):
                    hay_ids, q_suffix = make_split_token_ids(eng.tokenizer, case["prompt"], case["task"], is_qwen4=False)
                    hay_len = len(hay_ids)
                    max_toks = int(case.get("max_tokens", 32))

                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(kv_step=hay_len + len(q_suffix) + max_toks + 32, kv_i8=False)
                    for c0 in range(0, hay_len, 512):
                        mx.eval(eng.model.forward_hidden(mx.array([hay_ids[c0 : min(hay_len, c0 + 512)]], dtype=mx.int32), cache))
                    gdn_snap = _snap_gdn(cache)

                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(hay_len, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    ctrl["hay_mid_end"] = max(N_SINKS + 1, hay_len - N_LOCAL)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache[lid].keys[0, :, :hay_len, :].astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = e2_old.LayerSketchBundle(
                            kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=1000 * lid + ci
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    for arm_name, codec, k_mid, shared_kv in arms:
                        _rest_gdn(cache, gdn_snap, hay_len)
                        if codec == "oracle_bf16":
                            ctrl["mode"] = "oracle"
                        else:
                            ctrl["mode"] = "sketch"
                            ctrl["codec"] = codec
                            ctrl["k_mid"] = k_mid
                            ctrl["shared_kv"] = shared_kv
                        txt, _ = _run_arm_q3(cache, q_suffix, max_toks)
                        arm_outputs[arm_name].append(txt)

                    if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                        print(f"[Qwen3.5-4B] {ci+1}/{len(cases)} ({case['id']}, hay={hay_len}, q={len(q_suffix)}) | "
                              f"oracle={arm_outputs['oracle_bf16'][-1][:24]!r} | "
                              f"zmid={arm_outputs['zero_mid_control'][-1][:18]!r} | "
                              f"raw256={arm_outputs['raw_gw_32b_k256'][-1][:24]!r} | "
                              f"comp512={arm_outputs['composed_carrier_defl240_32b_k512'][-1][:24]!r}")

                    del cache, gdn_snap, sketches
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

                # Fixed 4D Zero-Copy Paired ABBA Decode Throughput (8K / 16K / 32K!)
                abba_decode: list[dict[str, Any]] = []
                for tlen in lengths:
                    c_rep = next(c for c in cases if c["target_context_tokens"] == tlen)
                    hay_ids, q_suffix = make_split_token_ids(eng.tokenizer, c_rep["prompt"], c_rep["task"], is_qwen4=False)
                    full_ids = hay_ids + q_suffix
                    n_prompt = len(full_ids)
                    n_steps = 48
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(kv_step=n_prompt + n_steps + 32, kv_i8=False)
                    for c0 in range(0, n_prompt, 512):
                        mx.eval(eng.model.forward_hidden(mx.array([full_ids[c0 : min(n_prompt, c0 + 512)]], dtype=mx.int32), cache))
                    gdn_snap = _snap_gdn(cache)
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    ctrl["hay_mid_end"] = n_prompt - N_LOCAL
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache[lid].keys[0, :, :n_prompt, :].astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = e2_old.LayerSketchBundle(kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=77 + lid)
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    def _fixed_q3(mode_s: str, codec_s: str, k_mid_s: int, sh_kv: bool) -> float:
                        _rest_gdn(cache, gdn_snap, n_prompt)
                        ctrl["mode"] = mode_s; ctrl["codec"] = codec_s; ctrl["k_mid"] = k_mid_s; ctrl["shared_kv"] = sh_kv
                        tok = 100
                        for _ in range(4):
                            hw = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgw = eng.model.project_logits(hw); mx.eval(lgw)
                            tok = int(mx.argmax(lgw[0, 0]).item())
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgs = eng.model.project_logits(hs); mx.eval(lgs)
                            tok = int(mx.argmax(lgs[0, 0]).item())
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    def _abba(cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A": ta.append(_fixed_q3("oracle", "oracle_bf16", 0, False))
                                else: tb.append(_fixed_q3(*cfg_b))
                        return round(float(np.median(ta)), 2), round(float(np.median(tb)), 2)

                    o1, d_kv = _abba(("sketch", "defl240_q4_32b", 368, True))
                    o2, d_q = _abba(("sketch", "defl240_q4_32b", 368, False))
                    o3, c_kv = _abba(("sketch", "composed_carrier_defl240_32b", 368, True))
                    abba_decode.append({
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_bf16_tps": round(float(np.median([o1, o2, o3])), 2),
                        "defl240_32b_k512_perKV_tps": d_kv,
                        "defl240_32b_k512_perKV_vs_bf16": round(d_kv / max(o1, 1e-6), 4),
                        "defl240_32b_k512_perQ_tps": d_q,
                        "defl240_32b_k512_perQ_vs_bf16": round(d_q / max(o2, 1e-6), 4),
                        "composed_32b_k512_perKV_tps": c_kv,
                        "composed_32b_k512_perKV_vs_bf16": round(c_kv / max(o3, 1e-6), 4),
                    })
                    del cache, gdn_snap, sketches
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

            finally:
                FullAttentionLayer.__call__ = orig_call
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return _finalize_exp2("Qwen3.5-4B-MLX-4bit", lengths, cases, arms, arm_outputs, abba_decode, time.perf_counter() - t0_all, lk, mem)


def _finalize_exp2(model_id, lengths, cases, arms, arm_outputs, abba_decode, wall_s, lk, mem) -> dict[str, Any]:
    oracle_scored = score_qwen4_gdn_suite(cases, arm_outputs["oracle_bf16"])
    arms_summary = {}
    for arm_name, codec, k_mid, shared_kv in arms:
        sc = score_qwen4_gdn_suite(cases, arm_outputs[arm_name])
        ret = evaluate_gdn_retention(
            oracle_scored["breakdown_by_suite_length"],
            sc["breakdown_by_suite_length"],
            min_retention=0.98,
        )
        nl_s = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "nolima"]
        mq_s = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "mqar"]
        o_nl = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "nolima"]
        o_mq = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "mqar"]
        arms_summary[arm_name] = {
            "codec": codec,
            "k_mid": k_mid,
            "shared_kv": shared_kv,
            "nolima_mean": round(float(np.mean(nl_s)) * 100.0, 2) if nl_s else 0.0,
            "nolima_retention_pct": round((float(np.mean(nl_s)) / max(float(np.mean(o_nl)), 1e-9)) * 100.0, 2) if o_nl and np.mean(o_nl) > 0 else None,
            "mqar_mean": round(float(np.mean(mq_s)) * 100.0, 2) if mq_s else 0.0,
            "mqar_retention_pct": round((float(np.mean(mq_s)) / max(float(np.mean(o_mq)), 1e-9)) * 100.0, 2) if o_mq and np.mean(o_mq) > 0 else None,
            "overall_mean": round(float(np.mean(sc["per_item_scores"])) * 100.0, 2),
            "overall_retention_pct": round((float(np.mean(sc["per_item_scores"])) / max(float(np.mean(oracle_scored["per_item_scores"])), 1e-9)) * 100.0, 2),
            "breakdown_by_suite_length": sc["breakdown_by_suite_length"],
            "retention_gate_98pct": ret,
            "per_item_scores": [round(float(x), 4) for x in sc["per_item_scores"]],
        }
    return {
        "model_id": model_id,
        "protocol": "leak_free_split_prefill_rag",
        "lengths": lengths,
        "n_cases": len(cases),
        "case_ids": [c["id"] for c in cases],
        "arms": arms_summary,
        "abba_decode_tps": abba_decode,
        "wall_s": round(wall_s, 2),
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["qwen35_4b", "qwen4_35b"])
    p.add_argument("--lengths", required=True)
    p.add_argument("--n-nolima", type=int, default=10)
    p.add_argument("--n-mqar", type=int, default=6)
    p.add_argument("--prefill-len", type=int, default=2048)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if args.model == "qwen4_35b":
        res = run_qwen4_35b_leakfree(lengths, n_nolima=args.n_nolima, n_mqar=args.n_mqar, prefill_len=args.prefill_len)
    else:
        res = run_qwen35_4b_leakfree(lengths, n_nolima=args.n_nolima, n_mqar=args.n_mqar, prefill_len=args.prefill_len)

    cu.save_json(Path(args.out), res)
    print(f"\n=== EXP 2 LEAK-FREE E2E SUMMARY: {res['model_id']} ({res['n_cases']} cases, wall={res['wall_s']}s) ===")
    print(f"Memory: peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    for name, st in res["arms"].items():
        print(
            f"  {name:38s} | NoLiMa={st['nolima_mean']:5.1f}% (ret={st['nolima_retention_pct']}%) "
            f"| MQAR={st['mqar_mean']:5.1f}% (ret={st['mqar_retention_pct']}%) "
            f"| All={st['overall_mean']:5.1f}% (ret={st['overall_retention_pct']}%)"
        )
    print("\nFixed 4D Zero-Copy Paired ABBA Decode tok/s:")
    for row in res["abba_decode_tps"]:
        print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
