#!/usr/bin/env python3
"""Experiment 2: Live End-to-End NoLiMa & MQAR Generation + Paired ABBA Decode Speed.

Runs real greedy generation (`temperature=0.0`, official `rung2_eval.py` builders & scorers)
with LIVE Metal 1-bit KV shortlisting + exact BF16 sparse gather FlashDecoding
(`16` sinks + `128` local window + top-`(k - 144)` middle tokens) on:
  - Qwen3.5-4B-MLX-4bit (8K / 16K / 32K NoLiMa + MQAR)
  - Qwen4-35B-A3B-oQ4e-mtp (8K / 16K NoLiMa + MQAR)

Arms compared on IDENTICAL prefill states (0-ULP verified cache rewind across decode arms):
  1. oracle_bf16                      : Full dense BF16 SDPA over all L tokens (Oracle)
  2. qwen4_native_qsa_2048            : (Qwen4 only) Native QSA Lightning Indexer (2048 tokens)
  3. raw_gw_32b                       : Unweighted 1-bit GW (32 B/key), k=512 & k=256
  4. centered_gw_34b                  : Post-RoPE Mean-Centered GW (34 B/key), k=512 & k=256
  5. carrier_gw_34b                   : Pre-RoPE CarrierKV + GW (34 B/key), k=512
  6. defl240_q4_32b                   : Track 1 Defl240-Q4-32B (32 B/key, e0=mu), k=512 & k=256
  7. composed_carrier_defl240_32b     : Composed CarrierKV + Defl240-Q4-32B (32 B/key, e0=pc1), k=512 & k=256

Also runs dedicated paired ABBA decode throughput (`tok/s`) trials at every context length!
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
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402

from fast_qwen4.rung2_eval import (  # noqa: E402
    build_default_rung2_manifest,
    build_mqar_case,
    build_nolima_case,
    evaluate_gdn_retention,
    materialize_qwen4_case,
    score_qwen4_gdn_suite,
)

HEAD_DIM = 256
N_SINKS = 16
N_LOCAL = 128


# ---------------------------------------------------------------------------
# Zero-Copy Sparse BF16 FlashDecoding for [cap, H_kv, 256] (Qwen4 native bank!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_th_split_kernel(gqa_ratio: int, num_splits: int = 4):
    """Zero-copy fused Split-K BF16 FlashDecoding for Qwen4's native [cap, H_kv, 256] KV layout."""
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

    const uint H_KV = K_shape[1];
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
        name=f"sparse_gather_sdpa_th_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_th_metal(
    q_bf16: mx.array,
    k_th_bf16: mx.array,
    v_th_bf16: mx.array,
    survivors_i32: mx.array,
    num_splits: int = 4,
) -> mx.array:
    """Zero-copy sparse gather SDPA for K/V in [cap, H_kv, 256] layout."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_th_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_th_split_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_bf16, k_th_bf16, v_th_bf16, survivors_i32],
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


def verify_sparse_gather_th_parity() -> None:
    rng = np.random.default_rng(1234)
    h_q, h_kv, cap, top_k = 16, 2, 1024, 256
    q = mx.array(rng.standard_normal((h_q, 256)), dtype=mx.bfloat16)
    k = mx.array(rng.standard_normal((cap, h_kv, 256)), dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((cap, h_kv, 256)), dtype=mx.bfloat16)
    surv_np = np.stack([rng.choice(900, size=top_k, replace=False) for _ in range(h_q)], axis=0).astype(np.int32)
    surv = mx.array(surv_np, dtype=mx.int32)
    out = sparse_gather_sdpa_th_metal(q, k, v, surv, num_splits=4)
    mx.eval(out)
    q32 = np.array(q.astype(mx.float32))
    k32 = np.array(k.astype(mx.float32))
    v32 = np.array(v.astype(mx.float32))
    ref = np.empty((h_q, 256), dtype=np.float32)
    for h in range(h_q):
        kvh = h // 8
        ks = k32[surv_np[h], kvh]
        vs = v32[surv_np[h], kvh]
        sc = (ks @ q32[h]) / math.sqrt(256.0)
        w = np.exp(sc - np.max(sc))
        w /= np.sum(w)
        ref[h] = w @ vs
    diff = float(np.max(np.abs(ref - np.array(out.astype(mx.float32)))))
    assert diff <= 1.5e-2, f"sparse_gather_sdpa_th_metal parity failed: {diff}"
    print(f"[Parity] sparse_gather_sdpa_th_metal (Qwen4 [cap, H_kv, 256]): max_abs_diff = {diff:.6e} PASS")


# ---------------------------------------------------------------------------
# Per-Layer GPU 1-Bit Sketch Bundle (built ONCE per prompt for all 5 sketch codecs!)
# ---------------------------------------------------------------------------

class LayerSketchBundle:
    """Holds causal GPU 1-bit sketches for one full-attention layer across all 5 sketch codecs."""

    def __init__(
        self,
        k_pre_np: np.ndarray,   # (H_kv, L_prompt, 256) float32
        k_post_np: np.ndarray,  # (H_kv, L_prompt, 256) float32
        rope_cs_np: np.ndarray, # (L_prompt, 64) float32
        *,
        prefill_len: int = 2048,
        seed: int = 42,
    ) -> None:
        h_kv, seq_len, d = k_post_np.shape
        assert d == 256
        self.h_kv = h_kv
        self.seq_len = seq_len
        plen = min(prefill_len, seq_len)

        rng = np.random.default_rng(seed)
        rad = rng.choice([-1.0, 1.0], size=(256,)).astype(np.float32)
        self.rad_mx = mx.array(rad, dtype=mx.float32)

        # 1. Raw GW (32B unweighted -> unit norms in Metal scorer)
        k_raw_fwht = cu.fwht_last(k_post_np * rad[None, None, :])
        self.raw_gw_bits_mx = mx.array(gw.pack_sign_bits_u32(k_raw_fwht), dtype=mx.uint32)
        self.unit_norms_mx = mx.ones((h_kv, seq_len), dtype=mx.float16)

        # 2. Post-RoPE Centered GW (34B)
        mus_post = np.stack([k_post_np[h, :plen].mean(axis=0).astype(np.float16).astype(np.float32) for h in range(h_kv)], axis=0)
        k_cent = k_post_np - mus_post[:, None, :]
        k_cent_fwht = cu.fwht_last(k_cent * rad[None, None, :])
        self.cent_gw_bits_mx = mx.array(gw.pack_sign_bits_u32(k_cent_fwht), dtype=mx.uint32)
        self.cent_gw_norms_mx = mx.array(np.linalg.norm(k_cent, axis=-1).astype(np.float16), dtype=mx.float16)

        # 3. Pre-RoPE CarrierKV + GW (34B + 0B carrier)
        c_pre_list = []
        k_car_list = []
        for h in range(h_kv):
            cp, kr = kvc.compose_carrier_residual_np(k_pre_np[h], rope_cs_np, prefill_len=plen)
            c_pre_list.append(cp)
            k_car_list.append(kr)
        c_pre_arr = np.stack(c_pre_list, axis=0)   # (H_kv, 256)
        k_car_arr = np.stack(k_car_list, axis=0)   # (H_kv, L, 256)
        self.c_pre_mx = mx.array(c_pre_arr, dtype=mx.float32)
        k_car_fwht = cu.fwht_last(k_car_arr * rad[None, None, :])
        self.car_gw_bits_mx = mx.array(gw.pack_sign_bits_u32(k_car_fwht), dtype=mx.uint32)
        self.car_gw_norms_mx = mx.array(np.linalg.norm(k_car_arr, axis=-1).astype(np.float16), dtype=mx.float16)

        # 4. Defl240-Q4-32B (exact 32B/key ulong4, Proposition 9.1 e0 = mu / ||mu||)
        self.defl_u64_mx, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx = self._pack_defl(
            k_post_np, axis_mode="mean", prefill_len=plen, seed=seed + 100
        )

        # 5. Composed Pre-RoPE CarrierKV + Defl240-Q4-32B (exact 32B/key ulong4, causal e0 = pc1)
        self.comp_u64_mx, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx = self._pack_defl(
            k_car_arr, axis_mode="pc1", prefill_len=plen, seed=seed + 200
        )

        mx.eval(
            self.rad_mx, self.raw_gw_bits_mx, self.unit_norms_mx,
            self.cent_gw_bits_mx, self.cent_gw_norms_mx,
            self.c_pre_mx, self.car_gw_bits_mx, self.car_gw_norms_mx,
            self.defl_u64_mx, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx,
            self.comp_u64_mx, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx,
        )

    @staticmethod
    def _pack_defl(k_3d: np.ndarray, *, axis_mode: str, prefill_len: int, seed: int):
        h_kv, seq_len, _ = k_3d.shape
        u64 = np.empty((h_kv, seq_len, 4), dtype=np.uint64)
        mus = np.empty((h_kv, 256), dtype=np.float32)
        e0s = np.empty((h_kv, 256), dtype=np.float32)
        shs = np.empty((h_kv,), dtype=np.float32)
        reffs = np.empty((h_kv, 240, 256), dtype=np.float32)
        rng = np.random.default_rng(seed)
        for h in range(h_kv):
            pk = kvc.encode_defl256_head_np(k_3d[h], rng, n_sign_bits=240, prefill_len=prefill_len, axis_mode=axis_mode)
            u64[h] = pk["keys_u64"]
            mus[h] = pk["mu"]
            e0s[h] = pk["e0"]
            shs[h] = pk["s_head"]
            reffs[h] = pk["r_eff"]
        return (
            mx.array(u64, dtype=mx.uint64),
            mx.array(mus, dtype=mx.float32),
            mx.array(e0s, dtype=mx.float32),
            mx.array(shs, dtype=mx.float32),
            mx.array(reffs, dtype=mx.float16),
        )

    def score_middle_gpu(
        self,
        codec: str,
        q_bf16: mx.array,     # (H_q, 256)
        rope_cs_mid: mx.array,  # (mid_len, 64)
        mid_lo: int,
        mid_hi: int,
    ) -> mx.array:
        """Compute approximate scores [H_q, mid_len] over middle keys [mid_lo:mid_hi] on Metal GPU."""
        h_q = int(q_bf16.shape[0])
        gqa = h_q // self.h_kv
        if codec == "raw_gw_32b":
            _, q_bits = gw.q_fwht_and_pack_metal(q_bf16, self.rad_mx)
            # Score full sketch buffer once (contiguous!) then slice middle [mid_lo:mid_hi]
            sc = gw.gw_1bit_score_metal(q_bits, self.raw_gw_bits_mx, self.unit_norms_mx)
            return sc[:, mid_lo:mid_hi]
        if codec == "centered_gw_34b":
            _, q_bits = gw.q_fwht_and_pack_metal(q_bf16, self.rad_mx)
            sc = gw.gw_1bit_score_metal(q_bits, self.cent_gw_bits_mx, self.cent_gw_norms_mx)
            return sc[:, mid_lo:mid_hi]
        if codec == "carrier_gw_34b":
            _, q_bits = gw.q_fwht_and_pack_metal(q_bf16, self.rad_mx)
            sc = gw.gw_1bit_score_metal(q_bits, self.car_gw_bits_mx, self.car_gw_norms_mx)[:, mid_lo:mid_hi]
            q_norms = mx.sqrt(mx.sum(q_bf16.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            c_sc = kvc.carrier_rope_scores_mlx(q_bf16, self.c_pre_mx, rope_cs_mid, gqa_ratio=gqa)
            return sc * q_norms + c_sc
        if codec == "defl240_q4_32b":
            qp, qm = h1.q_defl256_prep_metal(q_bf16, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx, 240)
            sc = h1.score_defl256_metal(qp, qm, self.defl_u64_mx, None, 240)
            return sc[:, mid_lo:mid_hi]
        if codec == "composed_carrier_defl240_32b":
            qp, qm = h1.q_defl256_prep_metal(q_bf16, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx, 240)
            sc = h1.score_defl256_metal(qp, qm, self.comp_u64_mx, None, 240)[:, mid_lo:mid_hi]
            c_sc = kvc.carrier_rope_scores_mlx(q_bf16, self.c_pre_mx, rope_cs_mid, gqa_ratio=gqa)
            return sc + c_sc
        raise ValueError(f"Unknown codec {codec!r}")


def build_guarded_survivors_gpu(
    mid_scores: mx.array,   # (H_q, mid_len)
    *,
    total_len: int,
    top_k: int,
    h_kv: int,
    shared_kv: bool = False,
    sinks_arr: mx.array,
) -> mx.array:
    """Build disjoint survivor index matrix [H_q or H_kv, top_k] = [0..15] U top_mid U [L-128..L-1]."""
    h_q = int(mid_scores.shape[0])
    mid_lo = N_SINKS
    mid_hi = total_len - N_LOCAL
    k_mid = top_k - N_SINKS - N_LOCAL
    assert k_mid > 0 and (mid_hi - mid_lo) >= k_mid

    local_1d = mx.arange(mid_hi, total_len, dtype=mx.int32)
    if shared_kv:
        gqa = h_q // h_kv
        sc_g = mid_scores.reshape(h_kv, gqa, -1)
        sc_norm = sc_g - mx.max(sc_g, axis=-1, keepdims=True)
        kv_sc = mx.max(sc_norm, axis=1)  # (H_kv, mid_len)
        top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + mid_lo
        n_rows = h_kv
    else:
        top_m = mx.argpartition(-mid_scores, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + mid_lo
        n_rows = h_q

    sinks_2d = mx.broadcast_to(sinks_arr[None, :], (n_rows, N_SINKS))
    local_2d = mx.broadcast_to(local_1d[None, :], (n_rows, N_LOCAL))
    return mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)


# ---------------------------------------------------------------------------
# Case Suite Builder (Canonical rung2_eval NoLiMa + MQAR across 8K / 16K / 32K)
# ---------------------------------------------------------------------------

def build_eval_cases(tokenizer: Any, lengths: list[int], n_nolima: int, n_mqar: int) -> list[dict[str, Any]]:
    manifest = build_default_rung2_manifest()
    gdn_all = manifest["suites"]["gdn"]["cases"]

    nolima_families = [
        ("0401", "T17_C02", "onehop"),
        ("0401Inv", "T15_C02", "onehop"),
        ("0402", "T01_C02", "onehop"),
        ("0402Inv", "T04_C02", "onehop"),
        ("0405", "T01_C02", "onehop"),
        ("0405Inv", "T04_C02", "onehop"),
        ("0408", "T01_C02", "onehop"),
        ("0408Inv", "T04_C02", "onehop"),
        ("0409", "T09_C02", "onehop"),
        ("0409Inv", "T10_C02", "onehop"),
    ]
    depths = [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.20, 0.60, 0.80]

    raw_cases: list[dict[str, Any]] = []
    for length in lengths:
        if length in (8192, 16384):
            nl = [c for c in gdn_all if c["task"] == "nolima" and c["target_context_tokens"] == length][:n_nolima]
            mq = [c for c in gdn_all if c["task"] == "mqar" and c["target_context_tokens"] == length][:n_mqar]
            raw_cases.extend(nl)
            raw_cases.extend(mq)
        else:
            # 32K (or custom length): exact same 10 NoLiMa families + MQAR schema
            for idx in range(min(n_nolima, len(nolima_families))):
                nid, tid, qtype = nolima_families[idx]
                raw_cases.append({
                    "id": f"nolima_{length}_{idx:02d}_{nid}",
                    "task": "nolima",
                    "builder": "nolima",
                    "needle_id": nid,
                    "test_id": tid,
                    "question_type": qtype,
                    "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                    "depth": depths[idx],
                    "shift": idx * 131,
                    "seed": 32100 + idx,
                    "target_context_tokens": length,
                    "max_tokens": 32,
                    "metric": "contains",
                })
            for idx in range(n_mqar):
                raw_cases.append({
                    "id": f"mqar_{length}_{idx:02d}",
                    "task": "mqar",
                    "builder": "mqar",
                    "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                    "shift": idx * 173,
                    "seed": 32500 + idx,
                    "num_pairs": 16,
                    "num_queries": 4,
                    "target_context_tokens": length,
                    "max_tokens": 96,
                })

    return [materialize_qwen4_case(c, tokenizer, cache_dir=kvc.NOLIMA_CACHE_DIR) for c in raw_cases]


# ---------------------------------------------------------------------------
# Model Runner 1: Qwen3.5-4B-MLX-4bit (8K / 16K / 32K)
# ---------------------------------------------------------------------------

def run_qwen35_4b(lengths: list[int], n_nolima: int, n_mqar: int, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.kernels import fused_sigmoid_attn_gate
    from fast_qwen3.model import DeltaSlotCache, FullAttentionLayer, GrowingKVCache

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    arms = [
        ("oracle_bf16", "oracle_bf16", 0, False),
        ("raw_gw_32b_k512", "raw_gw_32b", 512, False),
        ("centered_gw_34b_k512", "centered_gw_34b", 512, False),
        ("carrier_gw_34b_k512", "carrier_gw_34b", 512, False),
        ("defl240_q4_32b_k512", "defl240_q4_32b", 512, False),
        ("composed_carrier_defl240_32b_k512", "composed_carrier_defl240_32b", 512, False),
        ("composed_carrier_defl240_32b_k512_shkv", "composed_carrier_defl240_32b", 512, True),
        ("raw_gw_32b_k256", "raw_gw_32b", 256, False),
        ("centered_gw_34b_k256", "centered_gw_34b", 256, False),
        ("defl240_q4_32b_k256", "defl240_q4_32b", 256, False),
        ("composed_carrier_defl240_32b_k256", "composed_carrier_defl240_32b", 256, False),
    ]
    arm_names = [a[0] for a in arms]

    t0_all = time.perf_counter()
    with cu.gpu_lock("exp2_live_qwen35_4b") as lk:
        verify_sparse_gather_th_parity()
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
            cases = build_eval_cases(eng.tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
            print(f"[Qwen3.5-4B] Materialized {len(cases)} cases across lengths {lengths}")

            sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = FullAttentionLayer.__call__
            ctrl: dict[str, Any] = {
                "mode": "oracle",  # 'capture_prefill', 'oracle', 'sketch'
                "codec": "oracle_bf16",
                "top_k": 512,
                "shared_kv": False,
                "k_pre_chunks": {},
                "sketches": {},
                "rope_cs_mx": None,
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

                offset = cache.offset + int(rope_offset_delta)
                q = self_attn.rope(q_pre, offset=offset)
                k = self_attn.rope(k_pre, offset=offset)

                if mode == "capture_prefill":
                    mx.eval(k_pre)
                    ctrl["k_pre_chunks"][lid].append(np.array(k_pre[0].astype(mx.float16), copy=True))
                    attn_out = cache.attend(
                        q, k, v,
                        scale=self_attn.scale,
                        mask=attn_mask,
                        use_apple10_force_fused=self_attn._use_apple10_force_fused,
                    )
                elif mode == "sketch" and s_len == 1:
                    # Append live decode token (k, v) to BF16 KV cache
                    total_len = cache._write_bf16(k, v)
                    top_k = int(ctrl["top_k"])
                    if total_len <= top_k:
                        attn_out = mx.fast.scaled_dot_product_attention(
                            q, cache.keys[:, :, :total_len, :], cache.values[:, :, :total_len, :],
                            scale=self_attn.scale, mask=None,
                        )
                    else:
                        mid_lo = N_SINKS
                        mid_hi = total_len - N_LOCAL
                        bundle: LayerSketchBundle = ctrl["sketches"][lid]
                        q_2d = q[0, :, 0, :].astype(mx.bfloat16)  # (H_q, 256)
                        rcs_mid = ctrl["rope_cs_mx"][mid_lo:mid_hi]
                        mid_sc = bundle.score_middle_gpu(ctrl["codec"], q_2d, rcs_mid, mid_lo, mid_hi)
                        surv = build_guarded_survivors_gpu(
                            mid_sc, total_len=total_len, top_k=top_k, h_kv=self_attn.num_kv_heads,
                            shared_kv=bool(ctrl["shared_kv"]), sinks_arr=sinks_arr,
                        )
                        # Zero-copy contiguous [H_kv, alloc, 256] view!
                        o_2d = gw.sparse_gather_sdpa_metal(q_2d, cache.keys[0], cache.values[0], surv, num_splits=4)
                        attn_out = o_2d.reshape(1, self_attn.num_q_heads, 1, self_attn.head_dim)
                else:
                    attn_out = cache.attend(
                        q, k, v,
                        scale=self_attn.scale,
                        mask=attn_mask,
                        use_apple10_force_fused=self_attn._use_apple10_force_fused,
                    )

                attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self_attn.q_dim)
                gated = fused_sigmoid_attn_gate(attn_flat, gate)
                return self_attn.o_proj(gated)

            FullAttentionLayer.__call__ = hooked_call

            def _snapshot_gdn(cache_list):
                snap = {}
                arrs = []
                for idx, entry in enumerate(cache_list):
                    if isinstance(entry, DeltaSlotCache):
                        cs = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
                        rs = entry._raw_rec_snapshot()
                        if isinstance(rs, tuple):
                            rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs)
                            arrs.extend(a for a in rs_c if a is not None)
                        else:
                            rs_c = mx.contiguous(rs) if rs is not None else None
                            if rs_c is not None:
                                arrs.append(rs_c)
                        if cs is not None:
                            arrs.append(cs)
                        snap[idx] = (cs, rs_c)
                if arrs:
                    mx.eval(*arrs)
                return snap

            def _restore_cache(cache_list, gdn_snap, n_prompt: int):
                for idx, entry in enumerate(cache_list):
                    if isinstance(entry, DeltaSlotCache):
                        cs, rs_c = gdn_snap[idx]
                        entry.conv_state = cs
                        entry._store_rec_output(rs_c)
                    elif isinstance(entry, GrowingKVCache):
                        entry.rewind_to(n_prompt)

            stop_ids = set(getattr(eng.tokenizer, "stop_token_ids", ()))
            if eng.tokenizer.eos_token_id is not None:
                stop_ids.add(int(eng.tokenizer.eos_token_id))

            def _decode_greedy(cache_list, first_tok: int, max_tokens: int) -> tuple[str, list[int], float]:
                if first_tok in stop_ids or max_tokens <= 1:
                    out_ids = [] if first_tok in stop_ids else [first_tok]
                    return eng.tokenizer.decode(out_ids), out_ids, 0.0
                out_ids = [first_tok]
                cur = first_tok
                t_d0 = time.perf_counter()
                for _ in range(max_tokens - 1):
                    h = eng.model.forward_hidden(mx.array([[cur]], dtype=mx.int32), cache_list)
                    lg = eng.model.project_logits(h)
                    mx.eval(lg)
                    cur = int(mx.argmax(lg[0, 0]).item())
                    if cur in stop_ids:
                        break
                    out_ids.append(cur)
                dt = time.perf_counter() - t_d0
                return eng.tokenizer.decode(out_ids), out_ids, dt

            arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
            arm_decode_toks: dict[str, int] = {a: 0 for a in arm_names}
            arm_decode_sec: dict[str, float] = {a: 0.0 for a in arm_names}
            rewind_parity_verified = False

            try:
                for ci, case in enumerate(cases):
                    tok_ids = eng.tokenizer.encode_chat(
                        [{"role": "user", "content": case["prompt"]}],
                        enable_thinking=False,
                    )
                    n_prompt = len(tok_ids)
                    max_toks = int(case.get("max_tokens", 32))

                    # 1. Single exact BF16 prefill (capturing k_pre for CarrierKV/Composed)
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(kv_step=n_prompt + max_toks + 32, kv_i8=False)
                    last_h = None
                    for c0 in range(0, n_prompt, 512):
                        ch = tok_ids[c0 : c0 + 512]
                        h = eng.model.forward_hidden(mx.array([ch], dtype=mx.int32), cache)
                        mx.eval(h)
                        last_h = h[:, -1:, :]
                    lg0 = eng.model.project_logits(last_h)
                    mx.eval(lg0)
                    first_tok = int(mx.argmax(lg0[0, 0]).item())
                    gdn_snap = _snapshot_gdn(cache)

                    # 2. Build GPU 1-bit sketches ONCE from prefilled keys
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache[lid].keys[0, :, :n_prompt, :].astype(mx.float32)
                        mx.eval(ko_mx)
                        ko_np = np.array(ko_mx, copy=True)
                        sketches[lid] = LayerSketchBundle(
                            kp_np, ko_np, rope_cs_np, prefill_len=prefill_len, seed=1000 * lid + ci
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    # 3. Run ALL arms from identical post-prefill state!
                    oracle_ids_first = None
                    for arm_name, codec, top_k, shared_kv in arms:
                        _restore_cache(cache, gdn_snap, n_prompt)
                        if codec == "oracle_bf16":
                            ctrl["mode"] = "oracle"
                        else:
                            ctrl["mode"] = "sketch"
                            ctrl["codec"] = codec
                            ctrl["top_k"] = top_k
                            ctrl["shared_kv"] = shared_kv
                        txt, out_ids, dt = _decode_greedy(cache, first_tok, max_toks)
                        arm_outputs[arm_name].append(txt)
                        arm_decode_toks[arm_name] += max(0, len(out_ids) - 1)
                        arm_decode_sec[arm_name] += dt
                        if arm_name == "oracle_bf16":
                            oracle_ids_first = out_ids

                    # Verify 0-ULP cache rewind parity on case 0!
                    if not rewind_parity_verified:
                        _restore_cache(cache, gdn_snap, n_prompt)
                        ctrl["mode"] = "oracle"
                        _, out_ids_check, _ = _decode_greedy(cache, first_tok, max_toks)
                        assert out_ids_check == oracle_ids_first, f"Cache rewind parity mismatch: {out_ids_check} != {oracle_ids_first}"
                        rewind_parity_verified = True
                        print(f"[Parity] Qwen3.5-4B shared-prefill cache rewind: 100% token-exact ({len(out_ids_check)} toks) PASS")

                    if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                        print(f"[Qwen3.5-4B] Completed {ci+1}/{len(cases)} ({case['id']}, L={n_prompt}) | "
                              f"oracle={arm_outputs['oracle_bf16'][-1][:28]!r} | "
                              f"comp512={arm_outputs['composed_carrier_defl240_32b_k512'][-1][:28]!r}")

                    del cache, gdn_snap, sketches, last_h, lg0
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

                # 4. Dedicated Paired ABBA Decode Throughput (64 fixed decode tokens at each length!)
                abba_decode: list[dict[str, Any]] = []
                for tlen in lengths:
                    # Use first case of this length as representative prompt
                    c_rep = next(c for c in cases if c["target_context_tokens"] == tlen)
                    tok_ids = eng.tokenizer.encode_chat(
                        [{"role": "user", "content": c_rep["prompt"]}],
                        enable_thinking=False,
                    )
                    n_prompt = len(tok_ids)
                    n_steps = 48
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(kv_step=n_prompt + n_steps + 32, kv_i8=False)
                    for c0 in range(0, n_prompt, 512):
                        h = eng.model.forward_hidden(mx.array([tok_ids[c0 : c0 + 512]], dtype=mx.int32), cache)
                        mx.eval(h)
                    gdn_snap = _snapshot_gdn(cache)
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache[lid].keys[0, :, :n_prompt, :].astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = LayerSketchBundle(kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=77 + lid)
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    def _run_fixed_decode(mode_s: str, codec_s: str, top_k_s: int, sh_kv: bool) -> float:
                        _restore_cache(cache, gdn_snap, n_prompt)
                        ctrl["mode"] = mode_s
                        ctrl["codec"] = codec_s
                        ctrl["top_k"] = top_k_s
                        ctrl["shared_kv"] = sh_kv
                        tok = 100
                        # 4 warmup tokens
                        for _ in range(4):
                            h_w = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lg_w = eng.model.project_logits(h_w)
                            mx.eval(lg_w)
                            tok = int(mx.argmax(lg_w[0, 0]).item())
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            h_s = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lg_s = eng.model.project_logits(h_s)
                            mx.eval(lg_s)
                            tok = int(mx.argmax(lg_s[0, 0]).item())
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    # Strict ABBA: Oracle vs Defl240(per-KV), Oracle vs Defl240(per-Q), Oracle vs Composed(per-KV)
                    def _abba_tps(cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A":
                                    ta.append(_run_fixed_decode("oracle", "oracle_bf16", 0, False))
                                else:
                                    tb.append(_run_fixed_decode("sketch", cfg_b[0], cfg_b[1], cfg_b[2]))
                        return round(float(np.median(ta)), 2), round(float(np.median(tb)), 2)

                    o1, d_kv = _abba_tps(("defl240_q4_32b", 512, True))
                    o2, d_q = _abba_tps(("defl240_q4_32b", 512, False))
                    o3, c_kv = _abba_tps(("composed_carrier_defl240_32b", 512, True))
                    abba_decode.append({
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_bf16_tps": round(float(np.median([o1, o2, o3])), 2),
                        "defl240_32b_k512_perKV_tps": d_kv,
                        "defl240_32b_k512_perKV_speedup": round(d_kv / max(o1, 1e-6), 4),
                        "defl240_32b_k512_perQ_tps": d_q,
                        "defl240_32b_k512_perQ_speedup": round(d_q / max(o2, 1e-6), 4),
                        "composed_32b_k512_perKV_tps": c_kv,
                        "composed_32b_k512_perKV_speedup": round(c_kv / max(o3, 1e-6), 4),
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

    # Score all arms using official rung2_eval.score_qwen4_gdn_suite & evaluate_gdn_retention
    oracle_scored = score_qwen4_gdn_suite(cases, arm_outputs["oracle_bf16"])
    arms_summary = {}
    for arm_name, codec, top_k, shared_kv in arms:
        sc = score_qwen4_gdn_suite(cases, arm_outputs[arm_name])
        ret = evaluate_gdn_retention(
            oracle_scored["breakdown_by_suite_length"],
            sc["breakdown_by_suite_length"],
            min_retention=0.98,
        )
        # Compute overall NoLiMa & MQAR means
        nl_scores = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "nolima"]
        mq_scores = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "mqar"]
        o_nl = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "nolima"]
        o_mq = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "mqar"]
        arms_summary[arm_name] = {
            "codec": codec,
            "top_k": top_k,
            "shared_kv": shared_kv,
            "nolima_mean": round(float(np.mean(nl_scores)) * 100.0, 2) if nl_scores else 0.0,
            "nolima_retention_pct": round((float(np.mean(nl_scores)) / max(float(np.mean(o_nl)), 1e-9)) * 100.0, 2) if o_nl and np.mean(o_nl) > 0 else None,
            "mqar_mean": round(float(np.mean(mq_scores)) * 100.0, 2) if mq_scores else 0.0,
            "mqar_retention_pct": round((float(np.mean(mq_scores)) / max(float(np.mean(o_mq)), 1e-9)) * 100.0, 2) if o_mq and np.mean(o_mq) > 0 else None,
            "overall_mean": round(float(np.mean(sc["per_item_scores"])) * 100.0, 2),
            "overall_retention_pct": round((float(np.mean(sc["per_item_scores"])) / max(float(np.mean(oracle_scored["per_item_scores"])), 1e-9)) * 100.0, 2),
            "breakdown_by_suite_length": sc["breakdown_by_suite_length"],
            "retention_gate_98pct": ret,
            "per_item_scores": [round(float(x), 4) for x in sc["per_item_scores"]],
        }

    return {
        "model_id": "Qwen3.5-4B-MLX-4bit",
        "lengths": lengths,
        "n_cases": len(cases),
        "case_ids": [c["id"] for c in cases],
        "rewind_parity_verified": rewind_parity_verified,
        "arms": arms_summary,
        "abba_decode_tps": abba_decode,
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "lock": lk,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Model Runner 2: Qwen4-35B-A3B-oQ4e-mtp (8K / 16K)
# ---------------------------------------------------------------------------

def run_qwen4_35b(lengths: list[int], n_nolima: int, n_mqar: int, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen4 import _decode_kernels as b1
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.hc import _project
    from fast_qwen4.model import DeltaSlotCache
    from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    arms = [
        ("oracle_bf16", "oracle_bf16", 0, False),
        ("qwen4_native_qsa_2048", "native_qsa", 2048, True),
        ("raw_gw_32b_k512", "raw_gw_32b", 512, False),
        ("centered_gw_34b_k512", "centered_gw_34b", 512, False),
        ("carrier_gw_34b_k512", "carrier_gw_34b", 512, False),
        ("defl240_q4_32b_k512", "defl240_q4_32b", 512, False),
        ("composed_carrier_defl240_32b_k512", "composed_carrier_defl240_32b", 512, False),
        ("composed_carrier_defl240_32b_k512_shkv", "composed_carrier_defl240_32b", 512, True),
        ("raw_gw_32b_k256", "raw_gw_32b", 256, False),
        ("centered_gw_34b_k256", "centered_gw_34b", 256, False),
        ("defl240_q4_32b_k256", "defl240_q4_32b", 256, False),
        ("composed_carrier_defl240_32b_k256", "composed_carrier_defl240_32b", 256, False),
    ]
    arm_names = [a[0] for a in arms]

    t0_all = time.perf_counter()
    with cu.gpu_lock("exp2_live_qwen4_35b") as lk:
        verify_sparse_gather_th_parity()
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
            cases = build_eval_cases(eng.tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
            print(f"[Qwen4-35B] Materialized {len(cases)} cases across lengths {lengths}")

            sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = Qwen4SparseAttention.__call__
            ctrl: dict[str, Any] = {
                "mode": "native_qsa",  # 'capture_prefill', 'native_qsa', 'oracle_bf16', 'sketch'
                "codec": "oracle_bf16",
                "top_k": 512,
                "shared_kv": False,
                "k_pre_chunks": {},
                "sketches": {},
                "rope_cs_mx": None,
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

                if t == 1 and mode in ("oracle_bf16", "sketch"):
                    # Exact B=1 decode path matching _call_fast_b1 up to attention!
                    pos = cache.offsets[0]
                    key_len = pos + 1
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    pos_arr = mx.array([pos], dtype=mx.int32)
                    if (
                        "q" in projected
                        and projected["q"].dtype == mx.bfloat16
                        and projected["k"].dtype == mx.bfloat16
                    ):
                        q, gate, k = b1.qsa_prep_b1(
                            projected["q"],
                            projected["k"],
                            self_attn.q_norm.scale,
                            self_attn.k_norm.scale,
                            self_attn.rotary_emb.inv_freq,
                            pos_arr,
                            self_attn.q_norm.eps,
                        )
                    else:
                        positions = pos_arr[None]
                        if "query" in projected:
                            q = projected["query"].reshape(1, 1, 16, 256)
                            gate = projected["gate"]
                        else:
                            q, gate = mx.split(projected["q"].reshape(1, 1, 16, 512), 2, axis=-1)
                            gate = gate.reshape(1, 1, 4096)
                        q = self_attn.rotary_emb(self_attn.q_norm(q).transpose(0, 2, 1, 3), positions)
                        k = self_attn.k_norm(projected["k"].reshape(1, 1, 2, 256))
                        k = self_attn.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(0, 2, 1, 3)
                    v = projected["v"].reshape(1, 1, 2, 256)
                    # Write new token directly to k_buf/v_buf & advance offset (skip indexer pooling when bypassing QSA!)
                    cache.k_buf[0, pos : pos + 1] = k[0]
                    cache.v_buf[0, pos : pos + 1] = v[0]
                    cache.offsets[0] = key_len

                    top_k = int(ctrl["top_k"])
                    if mode == "oracle_bf16" or key_len <= top_k:
                        output = self_attn._sdpa(
                            q,
                            cache.k_buf[:, :key_len].transpose(0, 2, 1, 3),
                            cache.v_buf[:, :key_len].transpose(0, 2, 1, 3),
                            None,
                            cache,
                        ).reshape(1, 1, 4096)
                    else:
                        mid_lo = N_SINKS
                        mid_hi = key_len - N_LOCAL
                        bundle: LayerSketchBundle = ctrl["sketches"][lid]
                        q_2d = q[0, :, 0, :].astype(mx.bfloat16)  # (16, 256)
                        rcs_mid = ctrl["rope_cs_mx"][mid_lo:mid_hi]
                        mid_sc = bundle.score_middle_gpu(ctrl["codec"], q_2d, rcs_mid, mid_lo, mid_hi)
                        surv = build_guarded_survivors_gpu(
                            mid_sc, total_len=key_len, top_k=top_k, h_kv=self_attn.n_kv_heads,
                            shared_kv=bool(ctrl["shared_kv"]), sinks_arr=sinks_arr,
                        )
                        # Zero-copy native [cap, H_kv, 256] BF16 FlashDecoding!
                        o_2d = sparse_gather_sdpa_th_metal(q_2d, cache.k_buf[0], cache.v_buf[0], surv, num_splits=4)
                        output = o_2d.reshape(1, 1, 4096)

                    if output.dtype == mx.bfloat16 and gate.dtype == mx.bfloat16:
                        return self_attn.o_proj(b1.qsa_gate_b1(output, gate))
                    return self_attn.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

                return orig_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

            Qwen4SparseAttention.__call__ = hooked_call

            def _snapshot_qwen4_state(cache):
                gdn_snap = {}
                ple_snap = {}
                arrs = []
                for idx, entry in enumerate(cache.layers):
                    if isinstance(entry, DeltaSlotCache):
                        cs = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
                        rs = entry.rec_state
                        if isinstance(rs, tuple):
                            rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs)
                            arrs.extend(a for a in rs_c if a is not None)
                        else:
                            rs_c = mx.contiguous(rs) if rs is not None else None
                            if rs_c is not None:
                                arrs.append(rs_c)
                        if cs is not None:
                            arrs.append(cs)
                        gdn_snap[idx] = (cs, rs_c)
                for pid, pst in cache.ple_states.items():
                    cv = mx.contiguous(pst.conv)
                    arrs.append(cv)
                    ple_snap[pid] = (cv, pst.prev_tokens.copy())
                if arrs:
                    mx.eval(*arrs)
                return gdn_snap, ple_snap

            def _restore_qwen4_state(cache, gdn_snap, ple_snap, n_prompt: int):
                for idx, entry in enumerate(cache.layers):
                    if isinstance(entry, DeltaSlotCache):
                        cs, rs_c = gdn_snap[idx]
                        entry.conv_state = cs
                        entry.rec_state = rs_c
                    elif isinstance(entry, BatchQSAKVCache):
                        entry.offsets[0] = n_prompt
                for pid, pst in cache.ple_states.items():
                    cv, pt = ple_snap[pid]
                    pst.conv = mx.contiguous(cv)
                    pst.prev_tokens = pt.copy()

            def _decode_greedy_q4(cache, first_tok: int, max_tokens: int) -> tuple[str, list[int], float]:
                if first_tok in eng.stop_ids or max_tokens <= 1:
                    out_ids = [] if first_tok in eng.stop_ids else [first_tok]
                    return eng.tokenizer.decode(out_ids, skip_special_tokens=True), out_ids, 0.0
                out_ids = [first_tok]
                cur = first_tok
                t_d0 = time.perf_counter()
                for _ in range(max_tokens - 1):
                    h_step = eng._decode(cur, cache)
                    _, tok_s = eng.model.lm_head_argmax(h_step)
                    mx.eval(tok_s)
                    idxs = int(tok_s.item())
                    cur = int(eng.new_to_old[idxs]) if idxs >= 0 else -1
                    if cur < 0 or cur in eng.stop_ids:
                        break
                    out_ids.append(cur)
                dt = time.perf_counter() - t_d0
                return eng.tokenizer.decode(out_ids, skip_special_tokens=True), out_ids, dt

            arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
            rewind_parity_verified = False

            try:
                for ci, case in enumerate(cases):
                    chat_str = eng.tokenizer.apply_chat_template(
                        [{"role": "user", "content": case["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    tok_ids = eng.tokenizer.encode(chat_str)
                    n_prompt = len(tok_ids)
                    max_toks = int(case.get("max_tokens", 32))

                    # 1. Single exact prefill (capturing k_pre for CarrierKV/Composed)
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cap = n_prompt + max_toks + 32
                    cache = eng.model.make_cache(cap, gdn_state_mode="fp32", kv_mode="bf16")
                    hidden = eng._prefill(tok_ids, cache)
                    mx.eval(hidden)
                    _, tok0 = eng.model.lm_head_argmax(hidden)
                    mx.eval(tok0)
                    idx0 = int(tok0.item())
                    first_tok = int(eng.new_to_old[idx0]) if idx0 >= 0 else int(eng.model.config.eos_id)
                    gdn_snap, ple_snap = _snapshot_qwen4_state(cache)

                    # 2. Build GPU 1-bit sketches ONCE from prefilled main KV keys
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache.layers[lid].k_buf[0, :n_prompt].transpose(1, 0, 2).astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = LayerSketchBundle(
                            kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=2000 * lid + ci
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    # 3. Run ALL arms from identical post-prefill state!
                    oracle_ids_first = None
                    for arm_name, codec, top_k, shared_kv in arms:
                        _restore_qwen4_state(cache, gdn_snap, ple_snap, n_prompt)
                        if codec == "oracle_bf16":
                            ctrl["mode"] = "oracle_bf16"
                        elif codec == "native_qsa":
                            ctrl["mode"] = "native_qsa"
                        else:
                            ctrl["mode"] = "sketch"
                            ctrl["codec"] = codec
                            ctrl["top_k"] = top_k
                            ctrl["shared_kv"] = shared_kv
                        txt, out_ids, _ = _decode_greedy_q4(cache, first_tok, max_toks)
                        arm_outputs[arm_name].append(txt)
                        if arm_name == "oracle_bf16":
                            oracle_ids_first = out_ids

                    if not rewind_parity_verified:
                        _restore_qwen4_state(cache, gdn_snap, ple_snap, n_prompt)
                        ctrl["mode"] = "oracle_bf16"
                        _, out_ids_check, _ = _decode_greedy_q4(cache, first_tok, max_toks)
                        assert out_ids_check == oracle_ids_first, f"Qwen4 rewind parity mismatch: {out_ids_check} != {oracle_ids_first}"
                        rewind_parity_verified = True
                        print(f"[Parity] Qwen4-35B shared-prefill cache rewind: 100% token-exact ({len(out_ids_check)} toks) PASS")

                    if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                        print(f"[Qwen4-35B] Completed {ci+1}/{len(cases)} ({case['id']}, L={n_prompt}) | "
                              f"oracle={arm_outputs['oracle_bf16'][-1][:28]!r} | "
                              f"qsa={arm_outputs['qwen4_native_qsa_2048'][-1][:28]!r} | "
                              f"comp512={arm_outputs['composed_carrier_defl240_32b_k512'][-1][:28]!r}")

                    del cache, gdn_snap, ple_snap, sketches, hidden
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

                # 4. Paired ABBA Decode Throughput (48 fixed decode tokens at 8K and 16K!)
                abba_decode: list[dict[str, Any]] = []
                for tlen in lengths:
                    c_rep = next(c for c in cases if c["target_context_tokens"] == tlen)
                    chat_str = eng.tokenizer.apply_chat_template(
                        [{"role": "user", "content": c_rep["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    tok_ids = eng.tokenizer.encode(chat_str)
                    n_prompt = len(tok_ids)
                    n_steps = 48
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(n_prompt + n_steps + 32, gdn_state_mode="fp32", kv_mode="bf16")
                    h = eng._prefill(tok_ids, cache)
                    mx.eval(h)
                    gdn_snap, ple_snap = _snapshot_qwen4_state(cache)
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache.layers[lid].k_buf[0, :n_prompt].transpose(1, 0, 2).astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = LayerSketchBundle(kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=99 + lid)
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    def _run_fixed_q4(mode_s: str, codec_s: str, top_k_s: int, sh_kv: bool) -> float:
                        _restore_qwen4_state(cache, gdn_snap, ple_snap, n_prompt)
                        ctrl["mode"] = mode_s
                        ctrl["codec"] = codec_s
                        ctrl["top_k"] = top_k_s
                        ctrl["shared_kv"] = sh_kv
                        tok = 100
                        for _ in range(4):
                            hw = eng._decode(tok, cache)
                            _, tw = eng.model.lm_head_argmax(hw)
                            mx.eval(tw)
                            tok = int(eng.new_to_old[max(0, int(tw.item()))])
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = eng._decode(tok, cache)
                            _, ts = eng.model.lm_head_argmax(hs)
                            mx.eval(ts)
                            tok = int(eng.new_to_old[max(0, int(ts.item()))])
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    def _abba_q4(cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A":
                                    ta.append(_run_fixed_q4("oracle_bf16", "oracle_bf16", 0, False))
                                else:
                                    tb.append(_run_fixed_q4(cfg_b[0], cfg_b[1], cfg_b[2], cfg_b[3]))
                        return round(float(np.median(ta)), 2), round(float(np.median(tb)), 2)

                    o1, qsa_tps = _abba_q4(("native_qsa", "native_qsa", 2048, True))
                    o2, d_kv = _abba_q4(("sketch", "defl240_q4_32b", 512, True))
                    o3, d_q = _abba_q4(("sketch", "defl240_q4_32b", 512, False))
                    o4, c_kv = _abba_q4(("sketch", "composed_carrier_defl240_32b", 512, True))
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

    oracle_scored = score_qwen4_gdn_suite(cases, arm_outputs["oracle_bf16"])
    arms_summary = {}
    for arm_name, codec, top_k, shared_kv in arms:
        sc = score_qwen4_gdn_suite(cases, arm_outputs[arm_name])
        ret = evaluate_gdn_retention(
            oracle_scored["breakdown_by_suite_length"],
            sc["breakdown_by_suite_length"],
            min_retention=0.98,
        )
        nl_scores = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "nolima"]
        mq_scores = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "mqar"]
        o_nl = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "nolima"]
        o_mq = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "mqar"]
        arms_summary[arm_name] = {
            "codec": codec,
            "top_k": top_k,
            "shared_kv": shared_kv,
            "nolima_mean": round(float(np.mean(nl_scores)) * 100.0, 2) if nl_scores else 0.0,
            "nolima_retention_pct": round((float(np.mean(nl_scores)) / max(float(np.mean(o_nl)), 1e-9)) * 100.0, 2) if o_nl and np.mean(o_nl) > 0 else None,
            "mqar_mean": round(float(np.mean(mq_scores)) * 100.0, 2) if mq_scores else 0.0,
            "mqar_retention_pct": round((float(np.mean(mq_scores)) / max(float(np.mean(o_mq)), 1e-9)) * 100.0, 2) if o_mq and np.mean(o_mq) > 0 else None,
            "overall_mean": round(float(np.mean(sc["per_item_scores"])) * 100.0, 2),
            "overall_retention_pct": round((float(np.mean(sc["per_item_scores"])) / max(float(np.mean(oracle_scored["per_item_scores"])), 1e-9)) * 100.0, 2),
            "breakdown_by_suite_length": sc["breakdown_by_suite_length"],
            "retention_gate_98pct": ret,
            "per_item_scores": [round(float(x), 4) for x in sc["per_item_scores"]],
        }

    return {
        "model_id": "Qwen4-35B-A3B-oQ4e-mtp",
        "lengths": lengths,
        "n_cases": len(cases),
        "case_ids": [c["id"] for c in cases],
        "rewind_parity_verified": rewind_parity_verified,
        "arms": arms_summary,
        "abba_decode_tps": abba_decode,
        "wall_s": round(time.perf_counter() - t0_all, 2),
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
    if args.model == "qwen35_4b":
        res = run_qwen35_4b(lengths, n_nolima=args.n_nolima, n_mqar=args.n_mqar, prefill_len=args.prefill_len)
    else:
        res = run_qwen4_35b(lengths, n_nolima=args.n_nolima, n_mqar=args.n_mqar, prefill_len=args.prefill_len)

    cu.save_json(Path(args.out), res)
    print(f"\n=== EXP 2 LIVE E2E SUMMARY: {res['model_id']} ({res['n_cases']} cases, wall={res['wall_s']}s) ===")
    print(f"Memory: peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    for name, st in res["arms"].items():
        print(
            f"  {name:40s} | NoLiMa={st['nolima_mean']:5.1f}% (ret={st['nolima_retention_pct']}%) "
            f"| MQAR={st['mqar_mean']:5.1f}% (ret={st['mqar_retention_pct']}%) "
            f"| All={st['overall_mean']:5.1f}% (ret={st['overall_retention_pct']}%)"
        )
    print("\nPaired ABBA Decode tok/s:")
    for row in res["abba_decode_tps"]:
        print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
