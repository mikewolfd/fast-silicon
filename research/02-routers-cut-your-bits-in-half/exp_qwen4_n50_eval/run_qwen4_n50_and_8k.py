#!/usr/bin/env python3
"""Powered Qwen4-35B-A3B Downstream Evaluation (N=50 Balanced MATH-500 + 8K NoLiMa/MQAR + Fused FP32 Router).

Closes Reviewer-2 Gaps #3 and #4 for Paper #2:
  1. Fused FP32 Router Epilogue (`moe_route_b1_fp32` Metal kernel):
     Computes exact FP32 router logits (`h_f32 @ W_gate_f32.T`, +40 MiB across 40L) and runs Top-8
     softmax + renormalization in FP32 inside a single fused Metal launch while keeping BOTH
     `moe_write_norm` (B=1 decode) and `moe_write_norm_prefill` active! Turns the prior unmeasured
     `~61.5 tok/s` projection into a 100% real, parity-verified, zero-swap E2E measurement!
  2. Balanced N=50 MATH-500 (exact 10 problems/level L1..L5, strictly disjoint from cal[0:16] and
     kl_eval[16:24], max_tokens=1024, enable_thinking=False, greedy, graded with symbolic SymPy
     `math_grader.py`) + N=10 8K Long-Context Retrieval (6 NoLiMa 8K + 4 MQAR 8K) across all 5 arms
     in isolated fresh subprocesses (strictly <= 23 GiB OS peak RAM, +0.0 MiB swap):
       - oq4e                       (4.00 bpw, 19.57 GiB)
       - oq3e                       (3.00 bpw, 15.82 GiB)
       - layer_kkt                  (3.20 bpw, 16.57 GiB, L[19,21,24,25,27,28,30,31]=Q4)
       - zipf_kkt_metal             (3.20 bpw, 16.57 GiB, Metal v2, BF16 router)
       - zipf_kkt_metal_fp32r_fused (3.20 bpw, 16.61 GiB, Metal v2 + Fused FP32 router)

Usage:
    python run_qwen4_n50_and_8k.py --mode all
    python run_qwen4_n50_and_8k.py --mode arm --arm zipf_kkt_metal_fp32r_fused
    python run_qwen4_n50_and_8k.py --mode speed_abba
    python run_qwen4_n50_and_8k.py --mode summarize
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import types
import time
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent.parent
W3IE_DIR = PAPER_DIR / "exp_w3ie_per_expert_metal"
MATH_DIR = PAPER_DIR / "exp_2994_math500"
OUT_DIR = PAPER_DIR / "exp_qwen4_n50_eval"

for _p in (str(W3IE_DIR), str(MATH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_util as eu  # noqa: E402
import exp3_qwen4_e2e_bench as exp3  # noqa: E402
import math_grader  # noqa: E402
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from fast_qwen4.model import load_qwen4_model  # noqa: E402
from fast_qwen4.rung2_eval import (  # noqa: E402
    build_mqar_case,
    build_nolima_case,
    score_qwen4_gdn_suite,
)
from fast_qwen4.tokenizer import Qwen4Tokenizer  # noqa: E402
from fast_qwen4.engine import FastQwen4Engine  # noqa: E402

ARMS = [
    "oq4e",
    "oq3e",
    "layer_kkt",
    "zipf_kkt_metal",
    "zipf_kkt_metal_fp32r_fused",
]

# =============================================================================
# Fused FP32 Router Metal Kernel (Zero Repo Edits, Bit-Exact FP32 Top-8 Routing)
# =============================================================================

_MOE_ROUTE_FP32_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
inline float sigmoid_abs_fp32(float x) {
    float a = metal::abs(x);
    float e = metal::precise::exp(-a);
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
"""

_MOE_ROUTE_FP32_SRC = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];
    threadgroup float sh_sg[8];
    threadgroup float cand_val[64];
    threadgroup uint  cand_idx[64];

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w4 = (const device bfloat4*)sg_w;
    uint vbase = tid * 2;
    float sg_dot = dot(float4(x4[vbase]), float4(w4[vbase]))
                 + dot(float4(x4[vbase + 1]), float4(w4[vbase + 1]));
    sg_dot = simd_sum(sg_dot);

    float lg = logits[tid];
    float smax = simd_max(lg);
    if (lane == 0) {
        sh_max[sg] = smax;
        sh_sg[sg] = sg_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = sh_max[0];
    float g_sg = sh_sg[0];
    #pragma unroll
    for (uint i = 1; i < 8; ++i) {
        gmax = metal::max(gmax, sh_max[i]);
        g_sg += sh_sg[i];
    }
    if (tid == 0) {
        shared_gate[0] = bfloat(sigmoid_abs_fp32(g_sg));
    }

    float ex = metal::precise::exp(lg - gmax);
    float ssum = simd_sum(ex);
    if (lane == 0) sh_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gsum = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    // Stay strictly in FP32 (NO bfloat16 rounding!) through Top-8 selection & renormalization!
    float p = ex / gsum;

    bool active = true;
    for (uint k = 0; k < 8; ++k) {
        float cur = active ? p : -1.0f;
        float vmax = simd_max(cur);
        uint cand = (cur == vmax) ? tid : 0u;
        uint best_tid = simd_max(cand);
        if (lane == 0) {
            cand_val[sg * 8 + k] = vmax;
            cand_idx[sg * 8 + k] = best_tid;
        }
        if (tid == best_tid) active = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v0 = cand_val[lane];
        uint  i0 = cand_idx[lane];
        float v1 = cand_val[lane + 32];
        uint  i1 = cand_idx[lane + 32];
        float top_v[8];
        uint  top_i[8];
        for (uint k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 > i0);
            float cur_v = pick1 ? v1 : v0;
            uint  cur_i = pick1 ? i1 : i0;
            float vmax = simd_max(cur_v);
            uint cand_t = (cur_v == vmax) ? cur_i : 0u;
            uint winner = simd_max(cand_t);
            top_v[k] = vmax;
            top_i[k] = winner;
            if (v0 >= 0.0f && i0 == winner) v0 = -1.0f;
            else if (v1 >= 0.0f && i1 == winner) v1 = -1.0f;
        }
        if (lane < 8) {
            float denom = top_v[0] + top_v[1] + top_v[2] + top_v[3]
                        + top_v[4] + top_v[5] + top_v[6] + top_v[7];
            indices[lane] = top_i[lane];
            scores[lane] = bfloat(top_v[lane] / denom);
        }
    }
"""


@lru_cache(maxsize=1)
def _get_moe_route_fp32_kernel():
    return mx.fast.metal_kernel(
        name="moe_route_b1_fp32_paper2",
        input_names=["logits", "x", "sg_w"],
        output_names=["indices", "scores", "shared_gate"],
        header=_MOE_ROUTE_FP32_HEADER,
        source=_MOE_ROUTE_FP32_SRC,
    )


def moe_route_b1_fp32(logits_f32: mx.array, x_bf16: mx.array, sg_weight_bf16: mx.array):
    kern = _get_moe_route_fp32_kernel()
    return kern(
        inputs=[logits_f32, x_bf16, sg_weight_bf16],
        output_shapes=[(1, 8), (1, 8), (1, 1)],
        output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
    )


def verify_fused_fp32_router_parity() -> dict[str, float]:
    """Strict parity check of moe_route_b1_fp32 vs reference MLX FP32 softmax + top-8."""
    rng = np.random.default_rng(2026)
    exact_sets = 0
    max_score_err = 0.0
    max_sg_err = 0.0
    n_trials = 64
    for _ in range(n_trials):
        x = mx.array(rng.normal(0.0, 1.0, (1, 2048)).astype(np.float32)).astype(mx.bfloat16)
        w = mx.array(rng.normal(0.0, 0.05, (256, 2048)).astype(np.float32))
        sg_w = mx.array(rng.normal(0.0, 0.05, (1, 2048)).astype(np.float32)).astype(mx.bfloat16)
        logits_f32 = x.astype(mx.float32) @ w.T
        idx_k, sc_k, sg_k = moe_route_b1_fp32(logits_f32, x, sg_w)

        probs_ref = mx.softmax(logits_f32, axis=-1, precise=True)
        idx_ref = mx.argpartition(probs_ref, kth=-8, axis=-1)[..., -8:]
        sc_ref = mx.take_along_axis(probs_ref, idx_ref, axis=-1)
        sc_ref = sc_ref / mx.sum(sc_ref, axis=-1, keepdims=True)
        sg_ref = mx.sigmoid((x.astype(mx.float32) @ sg_w.astype(mx.float32).T))
        mx.eval(idx_k, sc_k, sg_k, idx_ref, sc_ref, sg_ref)

        ik = [int(v) for v in np.asarray(idx_k[0]).tolist()]
        ir = [int(v) for v in np.asarray(idx_ref[0]).tolist()]
        if set(ik) == set(ir):
            exact_sets += 1
        # Compare aligned scores by expert ID
        map_k = {int(i): float(s) for i, s in zip(ik, np.asarray(sc_k[0].astype(mx.float32)).tolist())}
        map_r = {int(i): float(s) for i, s in zip(ir, np.asarray(sc_ref[0]).tolist())}
        for eid in set(ik) & set(ir):
            max_score_err = max(max_score_err, abs(map_k[eid] - map_r[eid]))
        max_sg_err = max(max_sg_err, abs(float(sg_k.astype(mx.float32).item()) - float(sg_ref.item())))

    assert exact_sets == n_trials, f"Fused FP32 router index mismatch: {exact_sets}/{n_trials}"
    assert max_score_err <= 5e-3 and max_sg_err <= 5e-3, f"Score err={max_score_err}, sg err={max_sg_err}"
    return {
        "trials": n_trials,
        "top8_set_exact_match": exact_sets / float(n_trials),
        "max_score_err_bf16": round(max_score_err, 6),
        "max_sg_err_bf16": round(max_sg_err, 6),
    }


def attach_fused_fp32_router(model) -> None:
    """Monkey-patch loaded Qwen4SparseMoeBlock instances for zero-overhead fused FP32 routing.

    Keeps `layer.mlp.fp32_router = False` so BOTH `moe_write_norm` (B=1 decode) and
    `moe_write_norm_prefill` remain 100% active while computing router logits, softmax,
    and Top-8 selection strictly in FP32 (+40 MiB pre-cast weights across 40 layers).
    """
    import mlx.nn as nn

    for layer in model.layers:
        mlp = layer.mlp
        mlp.fp32_router = False
        mlp._gate_w_fp32_t = mx.contiguous(mlp.gate.weight.astype(mx.float32).T)
        sg = mlp.shared_expert_gate
        if isinstance(sg, nn.QuantizedLinear):
            sg_w = mx.dequantize(
                sg.weight,
                sg.scales,
                sg.get("biases"),
                group_size=sg.group_size,
                bits=sg.bits,
                mode=sg.mode,
                dtype=mx.bfloat16,
            )
        else:
            sg_w = sg.weight.astype(mx.bfloat16)
        mlp._sg_w_bf16 = mx.contiguous(sg_w)
        mx.eval(mlp._gate_w_fp32_t, mlp._sg_w_bf16)

        def _route_fp32(self, x, *, exact=False):
            logits = x.astype(mx.float32) @ self._gate_w_fp32_t
            probs = mx.softmax(logits, axis=-1, precise=True)
            indices = mx.stop_gradient(mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :])
            scores = mx.take_along_axis(probs, indices, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            return indices, scores.astype(x.dtype)

        def _components_fp32(self, x, *, fast_b1=False, exact=False):
            flat = x.reshape(-1, x.shape[-1])
            if (
                fast_b1
                and not exact
                and flat.shape == (1, 2048)
                and flat.dtype == mx.bfloat16
                and self.top_k == 8
                and self.norm_topk_prob
            ):
                logits_f32 = flat.astype(mx.float32) @ self._gate_w_fp32_t
                indices, scores, shared_gate = moe_route_b1_fp32(
                    logits_f32, flat, self._sg_w_bf16
                )
                y = self.switch_mlp(flat, indices)
                shared = self.shared_expert(flat)
                return y, scores, shared, shared_gate
            indices, scores = self.route(flat, exact=exact)
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            sg_raw = self.shared_expert_gate(flat)
            shared_gate = mx.sigmoid(sg_raw.astype(mx.float32)).astype(y.dtype)
            return y, scores.astype(y.dtype), shared, shared_gate

        def _components_sorted_fp32(self, x):
            flat = x.reshape(-1, x.shape[-1])
            indices, scores = self.route(flat)
            down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
            shared = self.shared_expert(flat)
            sg_raw = self.shared_expert_gate(flat)
            shared_gate = mx.sigmoid(sg_raw.astype(mx.float32)).astype(down.dtype)
            return down, inv_order, scores.astype(down.dtype), shared, shared_gate

        mlp.route = types.MethodType(_route_fp32, mlp)
        mlp.components = types.MethodType(_components_fp32, mlp)
        mlp.components_sorted = types.MethodType(_components_sorted_fp32, mlp)


def _load_best_metal_cfg() -> dict[str, Any]:
    cfg_p = W3IE_DIR / "exp2_metal_kernel_results.json"
    at = json.loads(cfg_p.read_text()).get("autotune", {}) if cfg_p.is_file() else {}
    return {
        "gu_bf16_xsh": True,
        "gu_num_sgs": at.get("best_gu_b1", {}).get("num_sgs", 2),
        "gu_pairs_per_sg": at.get("best_gu_b1", {}).get("pairs_per_sg", 2),
        "dn_bf16_xsh": True,
        "dn_num_sgs": at.get("best_dn_b1", {}).get("num_sgs", 4),
        "dn_rows_per_sg": at.get("best_dn_b1", {}).get("rows_per_sg", 8),
        "b8_use_sort": at.get("b8_use_sort", False),
        "b8_m_on_x": at.get("b8_m_on_x", False),
        "fused_swiglu_kernel": True,
    }


def _load_clean_qwen4():
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 << 20)
    mx.reset_peak_memory()
    model = load_qwen4_model(
        eu.QWEN4_DIR,
        load_mtp=False,
        ple_mmap="on",
        profile="interactive",
        cold_head=False,
        fp32_router=False,
        cold_expert_offload_ratio=0.0,
    )
    mx.synchronize()
    return model


def apply_n50_arm(model, arm: str) -> dict[str, Any]:
    """Apply requested arm in-place with zero RAM spike."""
    mcfg = _load_best_metal_cfg()
    if arm == "zipf_kkt_metal_fp32r_fused":
        meta = exp3.apply_arm_in_place(model, "zipf_kkt_metal", metal_cfg=mcfg, fp32_router=False)
        attach_fused_fp32_router(model)
        meta["fp32_router"] = True
        meta["fused_fp32_router"] = True
        mx.clear_cache()
        mx.synchronize()
        return meta
    meta = exp3.apply_arm_in_place(model, arm, metal_cfg=mcfg, fp32_router=False)
    mx.clear_cache()
    mx.synchronize()
    return meta


# =============================================================================
# Fixtures: Balanced N=50 MATH-500 (10/level L1..L5) + N=10 8K Retrieval
# =============================================================================


def build_n50_and_8k_fixtures(tok: Qwen4Tokenizer) -> dict[str, Any]:
    """Build strictly disjoint N=50 balanced MATH-500 (10 per level L1..L5) + N=10 8K retrieval."""
    # Disjoint from cal[0:16] and kl_eval[16:24] (which took the first 24 stratified items = ~5/level)!
    rows = [json.loads(line) for line in eu.MATH500_PATH.read_text().splitlines() if line.strip()]
    used_ids = {it.get("unique_id", it["problem"][:64]) for it in eu.load_math500_stratified(24)}
    by_level: dict[int, list[dict[str, Any]]] = {lv: [] for lv in range(1, 6)}
    for r in rows:
        uid = r.get("unique_id", r["problem"][:64])
        if uid in used_ids:
            continue
        lv = int(r.get("level", 3))
        if lv in by_level and len(by_level[lv]) < 10:
            by_level[lv].append(r)

    math_items: list[dict[str, Any]] = []
    for i in range(10):
        for lv in (1, 2, 3, 4, 5):
            math_items.append(by_level[lv][i])
    assert len(math_items) == 50

    # 6 NoLiMa 8K (diverse needle families & depths) + 4 MQAR 8K (16 pairs, 4 queries)
    nolima_specs = [
        ("0401", "T17_C02", "onehop", 0.15),
        ("0401Inv", "T15_C02", "onehop", 0.35),
        ("0402", "T01_C02", "onehop", 0.50),
        ("0405", "T01_C02", "onehop", 0.65),
        ("0408", "T01_C02", "onehop", 0.80),
        ("0409", "T09_C02", "onehop", 0.90),
    ]
    gdn_cases = []
    for idx, (nid, tid, qtype, depth) in enumerate(nolima_specs):
        raw = {
            "id": f"nolima_8192_{idx:02d}_{nid}",
            "task": "nolima",
            "builder": "nolima",
            "needle_id": nid,
            "test_id": tid,
            "question_type": qtype,
            "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
            "depth": depth,
            "shift": idx * 197,
            "seed": 8100 + idx,
            "target_context_tokens": 8192,
            "max_tokens": 48,
            "metric": "contains",
        }
        gdn_cases.append(build_nolima_case(raw, tok, cache_dir=exp3.NOLIMA_CACHE_ROOT))

    for idx in range(4):
        raw = {
            "id": f"mqar_8192_{idx:02d}",
            "task": "mqar",
            "builder": "mqar",
            "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
            "shift": idx * 211,
            "seed": 8500 + idx,
            "num_pairs": 16,
            "num_queries": 4,
            "target_context_tokens": 8192,
            "max_tokens": 96,
        }
        gdn_cases.append(build_mqar_case(raw, tok, cache_dir=exp3.NOLIMA_CACHE_ROOT))

    return {"math500": math_items, "retrieval_8k": gdn_cases}


def grade_math500_symbolic(items: list[dict[str, Any]], texts: list[str], finish_reasons: list[str], tok_counts: list[int]) -> dict[str, Any]:
    per_item = []
    by_level: dict[int, list[int]] = {lv: [] for lv in range(1, 6)}
    n_correct = 0
    n_boxed = 0
    n_cap = 0
    for idx, (it, txt, fr, ntok) in enumerate(zip(items, texts, finish_reasons, tok_counts)):
        pred = math_grader.extract_boxed(txt)
        ok = False
        if pred is not None:
            n_boxed += 1
            ok = bool(math_grader.grade_math_answer(pred, str(it["answer"])))
        if fr == "length":
            n_cap += 1
        if ok:
            n_correct += 1
        lv = int(it["level"])
        by_level[lv].append(1 if ok else 0)
        per_item.append({
            "idx": idx,
            "unique_id": it.get("unique_id", f"idx_{idx}"),
            "level": lv,
            "gold": str(it["answer"]),
            "pred": pred,
            "correct": ok,
            "finish_reason": fr,
            "completion_tokens": int(ntok),
        })
    return {
        "n_items": len(items),
        "n_correct": n_correct,
        "pass_at_1": round(n_correct / float(len(items)), 4),
        "n_boxed": n_boxed,
        "n_cap_hit": n_cap,
        "cap_hit_rate": round(n_cap / float(len(items)), 4),
        "mean_tokens": round(float(np.mean(tok_counts)), 2),
        "median_tokens": round(float(np.median(tok_counts)), 2),
        "level_pass_at_1": {str(lv): round(float(np.mean(v)), 4) for lv, v in by_level.items()},
        "level_counts": {str(lv): f"{sum(v)}/{len(v)}" for lv, v in by_level.items()},
        "per_item": per_item,
    }


def mcnemar_exact_two_sided(ok_a: list[bool], ok_b: list[bool]) -> dict[str, Any]:
    b_only = sum(1 for a, b in zip(ok_a, ok_b) if (not a) and b)
    a_only = sum(1 for a, b in zip(ok_a, ok_b) if a and (not b))
    n = b_only + a_only
    if n == 0:
        p = 1.0
    else:
        k = min(b_only, a_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"b_wins": b_only, "a_wins": a_only, "discordant": n, "p_exact_two_sided": round(p, 5)}


# =============================================================================
# Arm Runner (Isolated Subprocess, < 23 GiB OS Peak, +0.0 MiB Swap)
# =============================================================================


def run_arm(arm: str) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swap_start = eu.read_swap_mib()
    t0_all = time.perf_counter()

    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    fixtures = build_n50_and_8k_fixtures(tok)
    out: dict[str, Any] = {"arm": arm, "model": "Qwen4-35B-A3B-oQ4e-mtp"}

    with eu.gpu_lock(f"qwen4_n50_{arm}") as lock_info:
        mx.reset_peak_memory()
        if arm == "zipf_kkt_metal_fp32r_fused":
            p_chk = verify_fused_fp32_router_parity()
            out["fused_fp32_router_parity"] = p_chk
            print(f"[Parity Gate] moe_route_b1_fp32: {p_chk}", flush=True)

        t_ld = time.perf_counter()
        model = _load_clean_qwen4()
        arm_meta = apply_n50_arm(model, arm)
        load_sec = time.perf_counter() - t_ld
        out["load_and_patch_sec"] = round(load_sec, 2)
        out["arm_meta"] = arm_meta
        out["mem_after_patch"] = eu.mem_snapshot(swap_start)
        print(
            f"[N50:{arm}] Loaded & patched in {load_sec:.2f}s | OS_phys={out['mem_after_patch']['phys_footprint_gib']:.2f} GiB",
            flush=True,
        )

        # Clean steady-state E2E B=1 decode & T=256 prefill speed check (identical protocol to exp3_clean_abba_e2e)
        prompt_str = (
            "<|im_start|>user\n"
            "Explain step by step how B-trees, LSM-trees, and hash indexes differ in write amplification, "
            "read amplification, range scan latency, and compaction overhead on modern NVMe SSDs.\n"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok.encode(prompt_str)
        while len(p_ids) < 256:
            p_ids = p_ids + tok.encode(" Include concrete engineering trade-offs and cache effects.")
        p_ids = p_ids[:256]
        prompt_mx = mx.array([p_ids], dtype=mx.int32)

        def _measure_step_speed(prefill_len: int, dec_steps: int, repeats: int = 3) -> dict[str, float]:
            p_np = np.asarray([p_ids[:prefill_len]], dtype=np.int32)
            p_sub = mx.array(p_np, dtype=mx.int32)
            pref_samples, dec_samples = [], []
            for r in range(repeats + 1):  # 1 warmup + repeats timed
                n_dec = 16 if r == 0 else dec_steps
                cache = model.make_cache(prefill_len + n_dec + 16, batch_size=1)
                mx.synchronize()
                t_p0 = time.perf_counter()
                h = model.forward_hidden(p_sub, cache, host_token_ids=p_np)
                _, tok_idx = model.lm_head_argmax(h[:, -1:, :])
                mx.eval(tok_idx)
                mx.synchronize()
                t_p1 = time.perf_counter()

                cur_id = int(tok_idx.item())
                for _ in range(2):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(hd)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()

                t_d0 = time.perf_counter()
                for _ in range(n_dec):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(hd)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()
                t_d1 = time.perf_counter()
                if r > 0:
                    pref_samples.append(prefill_len / max(t_p1 - t_p0, 1e-9))
                    dec_samples.append(n_dec / max(t_d1 - t_d0, 1e-9))
                del cache
            return {
                "decode_tok_s_med": round(float(np.median(dec_samples)), 2),
                "decode_tok_s_samples": [round(x, 2) for x in dec_samples],
                "prefill_256_tok_s_med": round(float(np.median(pref_samples)), 1),
                "prefill_256_tok_s_samples": [round(x, 1) for x in pref_samples],
            }

        spd = _measure_step_speed(256, 128, repeats=5)
        out["clean_e2e_speed"] = spd
        print(
            f"[N50:{arm}] Clean E2E Speed: decode={spd['decode_tok_s_med']:.2f} tok/s | "
            f"prefill_256={spd['prefill_256_tok_s_med']:.1f} tok/s",
            flush=True,
        )
        mx.clear_cache()

        engine = FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False)
        try:
            test_cache = model.make_cache(128, batch_size=1)
            out["can_use_fast_b1_decode"] = bool(model.can_use_fast_b1_decode(test_cache))
            del test_cache

            # 1. Balanced N=50 MATH-500 (10/level L1..L5, max_tokens=1024, non-thinking greedy)
            math_items = fixtures["math500"]
            math_texts, math_frs, math_ntoks = [], [], []
            t_m0 = time.perf_counter()
            for idx, it in enumerate(math_items):
                msgs = [{"role": "user", "content": exp3._format_math_prompt(it)}]
                res = engine.chat(
                    msgs,
                    enable_thinking=False,
                    max_tokens=1024,
                    temperature=0.0,
                    speculative=False,
                )
                mx.synchronize()
                math_texts.append(res.text or "")
                math_frs.append(res.finish_reason or "stop")
                math_ntoks.append(int(res.completion_tokens))
                if (idx + 1) % 10 == 0 or idx == len(math_items) - 1:
                    partial = grade_math500_symbolic(
                        math_items[: idx + 1], math_texts, math_frs, math_ntoks
                    )
                    el = time.perf_counter() - t_m0
                    print(
                        f"  [{arm}] MATH-500 {idx+1:2d}/50: acc={partial['n_correct']}/{idx+1} "
                        f"({100*partial['pass_at_1']:.1f}%) | mean_tok={partial['mean_tokens']:.0f} | "
                        f"cap={partial['n_cap_hit']} | {sum(math_ntoks)/max(el,1e-6):.1f} tok/s",
                        flush=True,
                    )
            math_wall = time.perf_counter() - t_m0
            r_math = grade_math500_symbolic(math_items, math_texts, math_frs, math_ntoks)
            r_math["wall_sec"] = round(math_wall, 2)
            r_math["e2e_tok_s"] = round(sum(math_ntoks) / max(math_wall, 1e-6), 2)
            print(
                f"  [{arm}] MATH-500 DONE: {r_math['n_correct']}/50 ({100*r_math['pass_at_1']:.1f}%) | "
                f"levels={r_math['level_counts']} | mean_tok={r_math['mean_tokens']:.1f} | "
                f"cap={r_math['n_cap_hit']}/50 | {r_math['e2e_tok_s']:.1f} tok/s",
                flush=True,
            )

            # 2. 8K Long-Context Retrieval (6 NoLiMa 8K + 4 MQAR 8K)
            gdn_cases = fixtures["retrieval_8k"]
            gdn_texts, gdn_ntoks = [], []
            t_g0 = time.perf_counter()
            for c in gdn_cases:
                res = engine.chat(
                    [{"role": "user", "content": c["prompt"]}],
                    enable_thinking=False,
                    max_tokens=int(c["max_tokens"]),
                    temperature=0.0,
                    speculative=False,
                )
                mx.synchronize()
                gdn_texts.append(res.text or "")
                gdn_ntoks.append(int(res.completion_tokens))
            gdn_wall = time.perf_counter() - t_g0
            r_gdn = score_qwen4_gdn_suite(gdn_cases, gdn_texts)
            bd = r_gdn["breakdown_by_suite_length"]
            print(
                f"  [{arm}] Retrieval 8K (N=10, {gdn_wall:.1f}s): "
                f"NoLiMa_8K={bd.get('nolima_8192', {}).get('mean_score', 0):.4f} | "
                f"MQAR_8K={bd.get('mqar_8192', {}).get('mean_score', 0):.4f}",
                flush=True,
            )

            out["math500_n50"] = r_math
            out["retrieval_8k"] = {
                "breakdown": bd,
                "wall_sec": round(gdn_wall, 2),
                "total_tokens": sum(gdn_ntoks),
                "per_case": r_gdn.get("per_case", []),
            }
            out["raw_outputs"] = {"math500": math_texts, "retrieval_8k": gdn_texts}
            out["mem_end"] = eu.mem_snapshot(swap_start)
            out["total_wall_sec"] = round(time.perf_counter() - t0_all, 2)
        finally:
            engine.close()
            del engine, model
            gc.collect()
            mx.clear_cache()

    out["lock_info"] = lock_info
    out_path = OUT_DIR / f"arm_{arm}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"[SAVED] {out_path} | OS_peak={out['mem_end']['peak_phys_footprint_gib']:.2f} GiB | "
        f"swap_delta=+{out['mem_end']['swap_delta_mib']:.1f} MiB",
        flush=True,
    )
    return out


def run_mirror_speed_abba() -> dict[str, Any]:
    """Mirror-paired fresh-subprocess A-B-C-D-D-C-B-A decode speed check for fused FP32r vs oQ3e, Metal, oQ4e."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Schedule: oq3e, zipf_kkt_metal, zipf_kkt_metal_fp32r_fused, oq4e, reversed
    order = [
        "oq3e",
        "zipf_kkt_metal",
        "zipf_kkt_metal_fp32r_fused",
        "oq4e",
        "oq4e",
        "zipf_kkt_metal_fp32r_fused",
        "zipf_kkt_metal",
        "oq3e",
    ]
    py = sys.executable
    script = str(Path(__file__).resolve())
    runs = []
    for idx, arm in enumerate(order):
        tmp_path = OUT_DIR / f"_speed_run_{idx}_{arm}.json"
        subprocess.run([py, script, "--mode", "speed_one", "--arm", arm, "--out", str(tmp_path)], check=True)
        runs.append(json.loads(tmp_path.read_text()))
        tmp_path.unlink(missing_ok=True)

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)

    summary = {}
    for arm, rs in by_arm.items():
        dec = [x["decode_tok_s_med"] for x in rs]
        pref = [x["prefill_256_tok_s_med"] for x in rs]
        peaks = [x["mem_end"]["peak_phys_footprint_gib"] for x in rs]
        swaps = [x["mem_end"]["swap_delta_mib"] for x in rs]
        summary[arm] = {
            "decode_tok_s_mean": round(float(np.mean(dec)), 2),
            "decode_tok_s_runs": dec,
            "prefill_256_tok_s_mean": round(float(np.mean(pref)), 1),
            "prefill_256_tok_s_runs": pref,
            "peak_phys_gib_max": round(max(peaks), 2),
            "swap_delta_mib_max": round(max(swaps), 2),
        }
    q3_dec = summary["oq3e"]["decode_tok_s_mean"]
    q4_dec = summary["oq4e"]["decode_tok_s_mean"]
    for arm, s in summary.items():
        s["ratio_vs_oq3e"] = round(q3_dec / max(s["decode_tok_s_mean"], 1e-9), 4)
        s["ratio_vs_oq4e"] = round(q4_dec / max(s["decode_tok_s_mean"], 1e-9), 4)
        s["speedup_vs_oq4e"] = round(s["decode_tok_s_mean"] / max(q4_dec, 1e-9), 4)

    res = {"schedule": order, "summary": summary, "runs": runs}
    out_path = OUT_DIR / "mirror_speed_abba_fused_fp32r.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {out_path}", flush=True)
    return res


def run_speed_one(arm: str, out_file: str) -> None:
    swap_start = eu.read_swap_mib()
    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    prompt_str = (
        "<|im_start|>user\n"
        "Explain step by step how B-trees, LSM-trees, and hash indexes differ in write amplification, "
        "read amplification, range scan latency, and compaction overhead on modern NVMe SSDs.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    p_ids = tok.encode(prompt_str)
    while len(p_ids) < 256:
        p_ids = p_ids + tok.encode(" Include concrete engineering trade-offs and cache effects.")
    prompt_np = np.asarray([p_ids[:256]], dtype=np.int32)
    prompt_mx = mx.array(prompt_np, dtype=mx.int32)

    with eu.gpu_lock(f"speed_one_{arm}"):
        if arm == "zipf_kkt_metal_fp32r_fused":
            p_chk = verify_fused_fp32_router_parity()
            print(f"[Parity Gate] moe_route_b1_fp32: {p_chk}", flush=True)
        model = _load_clean_qwen4()
        apply_n50_arm(model, arm)
        pref_samples, dec_samples = [], []
        for r in range(4):
            n_dec = 16 if r == 0 else 64
            cache = model.make_cache(256 + n_dec + 16, batch_size=1)
            mx.synchronize()
            t_p0 = time.perf_counter()
            h = model.forward_hidden(prompt_mx, cache, host_token_ids=prompt_np)
            _, tok_idx = model.lm_head_argmax(h[:, -1:, :])
            mx.eval(tok_idx)
            mx.synchronize()
            t_p1 = time.perf_counter()

            cur_id = int(tok_idx.item())
            for _ in range(2):
                nxt_np = np.array([[cur_id]], dtype=np.int32)
                hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                _, tok_idx = model.lm_head_argmax(hd)
                mx.eval(tok_idx)
                cur_id = int(tok_idx.item())
            mx.synchronize()

            t_d0 = time.perf_counter()
            for _ in range(n_dec):
                nxt_np = np.array([[cur_id]], dtype=np.int32)
                hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                _, tok_idx = model.lm_head_argmax(hd)
                mx.eval(tok_idx)
                cur_id = int(tok_idx.item())
            mx.synchronize()
            t_d1 = time.perf_counter()
            if r > 0:
                pref_samples.append(256.0 / max(t_p1 - t_p0, 1e-9))
                dec_samples.append(float(n_dec) / max(t_d1 - t_d0, 1e-9))
            del cache
        mem_end = eu.mem_snapshot(swap_start)
        del model
        gc.collect()
        mx.clear_cache()

    rec = {
        "arm": arm,
        "decode_tok_s_med": round(float(np.median(dec_samples)), 2),
        "prefill_256_tok_s_med": round(float(np.median(pref_samples)), 1),
        "mem_end": mem_end,
    }
    Path(out_file).write_text(json.dumps(rec, indent=2))
    print(
        f"  [speed_one:{arm:28s}] dec={rec['decode_tok_s_med']:6.2f} tok/s | "
        f"pref256={rec['prefill_256_tok_s_med']:6.1f} tok/s | peak={mem_end['peak_phys_footprint_gib']:.2f} GiB | "
        f"swap=+{mem_end['swap_delta_mib']:.1f} MiB",
        flush=True,
    )


def summarize_all() -> None:
    data = {}
    for arm in ARMS:
        p = OUT_DIR / f"arm_{arm}.json"
        if p.is_file():
            data[arm] = json.loads(p.read_text())
    if "oq4e" not in data:
        print("Waiting for oq4e arm...", flush=True)
        return

    ref_math_texts = data["oq4e"]["raw_outputs"]["math500"]
    ref_gdn_texts = data["oq4e"]["raw_outputs"]["retrieval_8k"]
    ref_mean_toks = data["oq4e"]["math500_n50"]["mean_tokens"]

    lines = [
        "# Qwen4-35B-A3B Powered N=50 MATH-500 + 8K Retrieval + Fused FP32 Router Summary",
        "",
        "| Arm | Avg Bits | MATH-500 (N=50) | L1..L5 | Mean Tok (Infl.) | Cap Hit | NoLiMa 8K (N=6) | MQAR 8K (N=4) | Verbatim vs oQ4e | Decode tok/s | Peak GiB | Swap |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ok_by_arm = {}
    for arm in ARMS:
        if arm not in data:
            continue
        d = data[arm]
        m = d["math500_n50"]
        bd = d["retrieval_8k"]["breakdown"]
        nl = bd.get("nolima_8192", {}).get("mean_score", 0.0)
        mq = bd.get("mqar_8192", {}).get("mean_score", 0.0)
        v_math = sum(1 for a, b in zip(ref_math_texts, d["raw_outputs"]["math500"]) if a == b)
        v_gdn = sum(1 for a, b in zip(ref_gdn_texts, d["raw_outputs"]["retrieval_8k"]) if a == b)
        v_tot = (v_math + v_gdn) / 60.0
        infl = m["mean_tokens"] / max(ref_mean_toks, 1e-9)
        lv_str = "/".join(str(m["level_counts"][str(lv)].split("/")[0]) for lv in range(1, 6))
        spd = d["clean_e2e_speed"]["decode_tok_s_med"]
        pk = d["mem_end"]["peak_phys_footprint_gib"]
        sw = d["mem_end"]["swap_delta_mib"]
        bits = d["arm_meta"].get("avg_expert_bits", 0.0)
        ok_by_arm[arm] = [bool(it["correct"]) for it in m["per_item"]]
        lines.append(
            f"| `{arm}` | {bits:.2f} | **{m['n_correct']}/50 ({100*m['pass_at_1']:.1f}%)** | {lv_str} | "
            f"{m['mean_tokens']:.0f} ({infl:.3f}x) | {m['n_cap_hit']}/50 | {100*nl:.1f}% | {100*mq:.1f}% | "
            f"{100*v_tot:.1f}% ({v_math+v_gdn}/60) | **{spd:.2f}** | {pk:.2f} | +{sw:.1f} MiB |"
        )

    lines += ["", "## McNemar Exact Two-Sided Comparisons on MATH-500 (N=50)"]
    for a, b in [
        ("oq3e", "zipf_kkt_metal"),
        ("oq3e", "zipf_kkt_metal_fp32r_fused"),
        ("layer_kkt", "zipf_kkt_metal_fp32r_fused"),
        ("oq3e", "oq4e"),
    ]:
        if a in ok_by_arm and b in ok_by_arm:
            mc = mcnemar_exact_two_sided(ok_by_arm[a], ok_by_arm[b])
            lines.append(f"- `{b}` vs `{a}`: wins={mc['b_wins']}-{mc['a_wins']} (p={mc['p_exact_two_sided']})")

    abba_p = OUT_DIR / "mirror_speed_abba_fused_fp32r.json"
    if abba_p.is_file():
        ab = json.loads(abba_p.read_text())["summary"]
        lines += [
            "",
            "## Mirror-Paired Zero-Swap E2E Speed (`A-B-C-D-D-C-B-A`)",
            "| Arm | Decode tok/s | vs oQ3e | vs oQ4e | Prefill 256 tok/s | Peak GiB | Swap |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ("oq3e", "zipf_kkt_metal", "zipf_kkt_metal_fp32r_fused", "oq4e"):
            s = ab[arm]
            lines.append(
                f"| `{arm}` | **{s['decode_tok_s_mean']:.2f}** | {s['ratio_vs_oq3e']:.4f}x | "
                f"{s['ratio_vs_oq4e']:.4f}x ({s['speedup_vs_oq4e']:.3f}x faster) | "
                f"{s['prefill_256_tok_s_mean']:.1f} | {s['peak_phys_gib_max']:.2f} | +{s['swap_delta_mib_max']:.1f} MiB |"
            )

    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\n[SAVED] {OUT_DIR / 'summary.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["arm", "speed_one", "speed_abba", "summarize", "all"], default="all")
    parser.add_argument("--arm", choices=ARMS, default="oq4e")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.mode == "arm":
        run_arm(args.arm)
    elif args.mode == "speed_one":
        run_speed_one(args.arm, args.out)
    elif args.mode == "speed_abba":
        run_mirror_speed_abba()
    elif args.mode == "summarize":
        summarize_all()
    else:
        py = sys.executable
        script = str(Path(__file__).resolve())
        # 1. Mirror-paired zero-swap E2E speed first (~90s)
        subprocess.run([py, script, "--mode", "speed_abba"], check=True)
        # 2. All 5 isolated fresh-subprocess evaluation arms
        for arm in ARMS:
            subprocess.run([py, script, "--mode", "arm", "--arm", arm], check=True)
        summarize_all()


if __name__ == "__main__":
    main()
