#!/usr/bin/env python3
"""Experiment 3: Real Qwen4-35B-A3B End-to-End Generation Accuracy & Paired ABBA Speed Suite.

Evaluates 4 arms derived from the exact same Qwen4-35B-A3B-oQ4e-mtp checkpoint
in isolated fresh subprocesses (strictly < 36 GiB OS peak RAM, exclusive GPU lock):
  - oq4e           : Native Q4_g64 routed experts (4.00 bpw, 19.57 GiB resident)
  - oq3e           : Uniform Q3_g64 routed experts (3.00 bpw, 15.82 GiB resident)
  - layer_kkt      : Additive KL_frozen Layer-KKT (3.20 bpw, 16.57 GiB, L[19,21,24,25,27,28,30,31]=Q4)
  - zipf_kkt_metal : Zero-Sync Offline-Permuted Per-Expert Zipf KKT (3.20 bpw, 16.57 GiB, Metal kernel)

Benchmark Slice (45 real deterministic greedy prompts + 1,024-tok held-out KL/top-1):
  1. Cat-4A LiquidAI/structured-extraction (N=10, raw unconstrained JSON -> valid_json, valid_schema, grounded_field_f1)
  2. Cat-4B BFCL v3 (N=15: 3/split x 5 splits, raw JSON -> overall_ast_acc, abstention_acc)
  3. Long-Context Retrieval: NoLiMa 2K (N=6) + MQAR 2K (N=4) -> contains / exact key-value recall
  4. Reasoning: MATH-500 (N=10 stratified L1-L4, direct step-by-step CoT -> \\boxed{} accuracy)
  5. Held-out MATH-500 1,024-token exact KL_free, KL_frozen, top-1 agreement vs oQ4e.
  6. Strict Paired ABBA E2E B=1 decode tok/s & prefill tok/s (`--arm abba_vs_oq3e`, `--arm abba_vs_oq4e`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_util as eu
import mixed_bit_metal_kernel as mbk

import numpy as np

from fast_qwen4.rung2_eval import (
    build_mqar_case,
    build_nolima_case,
    score_qwen4_gdn_suite,
)
from fast_qwen4.tokenizer import Qwen4Tokenizer
from fast_shared.outcome_eval.chat_reasoning import evaluate_math_500
from fast_shared.outcome_eval.hub_loader import load_bfcl_v3, load_liquidai_extraction
from fast_shared.outcome_eval.structured import (
    evaluate_bfcl_v3,
    evaluate_structured_extraction,
)

LAYER_KKT_TOP8 = [19, 21, 24, 25, 27, 28, 30, 31]
NOLIMA_CACHE_ROOT = Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks"


def _format_liquidai_prompt(item: dict[str, Any]) -> str:
    sch_str = json.dumps(item["schema"], ensure_ascii=False)
    return (
        f"Extract the requested fields from the document as a single valid JSON object matching this schema:\n"
        f"{sch_str}\n\nDocument:\n{item['document']}"
    )


def _format_bfcl_prompt(item: dict[str, Any]) -> str:
    q_turns = item.get("question") or []
    user_txt = ""
    if q_turns and isinstance(q_turns[0], list):
        user_txt = "\n".join(str(m.get("content") or "") for m in q_turns[0] if isinstance(m, dict))
    elif isinstance(q_turns, list):
        user_txt = "\n".join(str(m) for m in q_turns)
    tools_str = json.dumps(item.get("functions") or [], ensure_ascii=False)
    return (
        f"Available tools (JSON definitions):\n{tools_str}\n\n"
        f"User request:\n{user_txt}\n\n"
        f'Return a JSON object {{"tool_calls": [{{"name": "<tool>", "arguments": {{...}}}}]}}. '
        f'If none of the tools match the user request, return {{"tool_calls": []}}.'
    )


def _format_math_prompt(item: dict[str, Any]) -> str:
    return (
        "Solve the following math problem concisely step by step and put your final answer inside \\boxed{}.\n\n"
        f"{item['problem'].strip()}"
    )


def build_benchmark_fixtures(tok: Qwen4Tokenizer) -> dict[str, Any]:
    """Deterministically build all 45 end-to-end prompts completely offline (zero GPU)."""
    lq_items = load_liquidai_extraction(max_items=10, local_files_only=True)
    bf_items = load_bfcl_v3(per_split=3, local_files_only=True)

    # 6 NoLiMa (2K context across 6 needle families) + 4 MQAR (2K context, 12 pairs, 4 queries)
    nolima_specs = [
        ("0401", "T17_C02", "onehop", 0.20),
        ("0401Inv", "T15_C02", "onehop", 0.50),
        ("0402", "T01_C02", "onehop", 0.80),
        ("0405", "T01_C02", "onehop", 0.35),
        ("0408", "T01_C02", "onehop", 0.65),
        ("0409", "T09_C02", "onehop", 0.45),
    ]
    gdn_cases = []
    for idx, (nid, tid, qtype, depth) in enumerate(nolima_specs):
        raw = {
            "id": f"nolima_2048_{idx:02d}_{nid}",
            "task": "nolima",
            "builder": "nolima",
            "needle_id": nid,
            "test_id": tid,
            "question_type": qtype,
            "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
            "depth": depth,
            "shift": idx * 131,
            "seed": 7100 + idx,
            "target_context_tokens": 2048,
            "max_tokens": 48,
            "metric": "contains",
        }
        gdn_cases.append(build_nolima_case(raw, tok, cache_dir=NOLIMA_CACHE_ROOT))

    for idx in range(4):
        raw = {
            "id": f"mqar_2048_{idx:02d}",
            "task": "mqar",
            "builder": "mqar",
            "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
            "shift": idx * 173,
            "seed": 7500 + idx,
            "num_pairs": 12,
            "num_queries": 4,
            "target_context_tokens": 2048,
            "max_tokens": 96,
        }
        gdn_cases.append(build_mqar_case(raw, tok, cache_dir=NOLIMA_CACHE_ROOT))

    # 10 MATH-500 stratified across levels 1..4 (items 24..33, completely disjoint from cal[0:16] & kl_eval[16:24]!)
    all_math = eu.load_math500_stratified(40)
    math_items = [it for it in all_math[24:] if int(it.get("level", 3)) <= 4][:10]

    return {
        "liquidai": lq_items,
        "bfcl": bf_items,
        "gdn_retrieval": gdn_cases,
        "math500": math_items,
    }


def _strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def apply_arm_in_place(
    model,
    arm: str,
    *,
    metal_cfg: dict[str, Any] | None = None,
    fp32_router: bool = False,
) -> dict[str, Any]:
    """Mutate loaded Qwen4-35B-A3B-oQ4e-mtp in-place layer-by-layer (zero RAM spike!)."""
    import mlx.core as mx

    L = len(model.layers)
    cfg = metal_cfg or {}
    gu_pp = int(cfg.get("gu_pairs_per_sg", 2))
    gu_ns = int(cfg.get("gu_num_sgs", 4))
    gu_bf = bool(cfg.get("gu_bf16_xsh", True))
    dn_rp = int(cfg.get("dn_rows_per_sg", 8))
    dn_ns = int(cfg.get("dn_num_sgs", 4))
    dn_bf = bool(cfg.get("dn_bf16_xsh", True))
    use_sort_b8 = bool(cfg.get("b8_use_sort", True))
    m_on_x_sorted = bool(cfg.get("b8_m_on_x", True))
    fused_sw = bool(cfg.get("fused_swiglu_kernel", True))

    if fp32_router:
        for layer in model.layers:
            layer.mlp.fp32_router = True
            layer.mlp.gate.weight = layer.mlp.gate.weight.astype(mx.float32)
            mx.eval(layer.mlp.gate.weight)

    if arm == "oq4e":
        return {"avg_expert_bits": 4.0, "fp32_router": fp32_router}

    if arm in ("oq3e", "layer_kkt"):
        keep_q4 = set(LAYER_KKT_TOP8) if arm == "layer_kkt" else set()
        for l in range(L):
            if l in keep_q4:
                continue
            sw = model.layers[l].mlp.switch_mlp
            for ep in (sw.gate_up_proj, sw.down_proj):
                w_bf = mx.dequantize(
                    ep.weight, ep.scales, ep.get("biases"),
                    group_size=ep.spec["group_size"], bits=ep.spec["bits"],
                    mode=ep.spec["mode"], dtype=mx.bfloat16,
                )
                wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                mx.eval(wq, sc, bi)
                ep.weight, ep.scales, ep.biases = wq, sc, bi
                ep.spec = {"group_size": 64, "bits": 3, "mode": "affine"}
                del w_bf
            if (l + 1) % 8 == 0:
                mx.clear_cache()
        mx.clear_cache()
        return {
            "avg_expert_bits": 3.0 if arm == "oq3e" else 3.2,
            "layers_4b": sorted(keep_q4),
            "fp32_router": fp32_router,
        }

    if arm in ("zipf_kkt_metal", "zipf_kkt_metal_fp32r"):
        npz = np.load(eu.OUT_DIR / "zipf_kkt_indices.npz")
        n_hot_arr = npz["n_hot"]
        new_to_old = npz["new_to_old"]
        for l in range(L):
            layer = model.layers[l]
            sw = layer.mlp.switch_mlp
            n_hot = int(n_hot_arr[l])
            order = new_to_old[l]
            hot_ids = mx.array(order[:n_hot], dtype=mx.int32)
            cold_ids = mx.array(order[n_hot:], dtype=mx.int32)

            # 1. Permute router rows offline so [0, n_hot) are Q4 and [n_hot, 256) are Q3
            ord_mx = mx.array(order, dtype=mx.int32)
            layer.mlp.gate.weight = mx.contiguous(mx.take(layer.mlp.gate.weight, ord_mx, axis=0))
            mx.eval(layer.mlp.gate.weight)

            # 2. Extract hot Q4 slices & quantize ONLY cold experts to Q3_g64 (zero RAM spike!)
            def _split_ep(ep):
                if n_hot > 0:
                    w4 = mx.contiguous(mx.take(ep.weight, hot_ids, axis=0))
                    s4 = mx.contiguous(mx.take(ep.scales, hot_ids, axis=0))
                    b4 = mx.contiguous(mx.take(ep.biases, hot_ids, axis=0))
                    mx.eval(w4, s4, b4)
                    hot_t = (w4, s4, b4)
                else:
                    hot_t = None
                if n_hot < 256:
                    w_c_q4 = mx.take(ep.weight, cold_ids, axis=0)
                    s_c_q4 = mx.take(ep.scales, cold_ids, axis=0)
                    b_c_q4 = mx.take(ep.biases, cold_ids, axis=0)
                    w_c_bf = mx.dequantize(
                        w_c_q4, s_c_q4, b_c_q4,
                        group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
                    )
                    w3, s3, b3 = mx.quantize(w_c_bf, group_size=64, bits=3, mode="affine")
                    w3, s3, b3 = mx.contiguous(w3), mx.contiguous(s3), mx.contiguous(b3)
                    mx.eval(w3, s3, b3)
                    del w_c_q4, s_c_q4, b_c_q4, w_c_bf
                    cold_t = (w3, s3, b3)
                else:
                    cold_t = None
                return hot_t, cold_t

            hot_gu, cold_gu = _split_ep(sw.gate_up_proj)
            hot_dn, cold_dn = _split_ep(sw.down_proj)

            # Replace switch_mlp immediately so old Q4 tensors are freed before next layer!
            layer.mlp.switch_mlp = mbk.ZeroSyncMixedBitSwitchGLU(
                n_hot, hot_gu, hot_dn, cold_gu, cold_dn,
                fused_swiglu_kernel=fused_sw,
                sort_threshold_m=(64 if use_sort_b8 else 10**9),
                dn_rows_per_sg=dn_rp,
                gu_pairs_per_sg=gu_pp,
                m_on_x_sorted=m_on_x_sorted,
            )
            # Attach tuned num_sgs / bf16_xsh overrides cleanly if supported
            layer.mlp.switch_mlp._gu_num_sgs = gu_ns
            layer.mlp.switch_mlp._dn_num_sgs = dn_ns
            layer.mlp.switch_mlp._gu_bf16_xsh = gu_bf
            layer.mlp.switch_mlp._dn_bf16_xsh = dn_bf
            del sw
            if (l + 1) % 8 == 0:
                gc.collect()
                mx.clear_cache()

        gc.collect()
        mx.clear_cache()
        return {
            "avg_expert_bits": 3.2,
            "n_hot_total": int(np.sum(n_hot_arr)),
            "fp32_router": fp32_router,
            "metal_cfg": cfg,
        }

    raise ValueError(f"Unknown arm: {arm}")


def eval_heldout_kl_for_arm(model, tok: Qwen4Tokenizer, arm: str, *, save_ref: bool = False) -> dict[str, Any]:
    """Compute exact held-out 1,024-token MATH-500 KL_free, KL_frozen, and top-1 agreement vs oQ4e."""
    import mlx.core as mx
    from fast_qwen4.hc import _linear_rows, hc_write

    ref_path = eu.OUT_DIR / "_oq4e_eval_ref.npz"
    items = eu.load_math500_stratified(24)[16:24]
    rows = []
    for it in items:
        ids = tok.encode(eu.format_math500_cot_sequence(it))[:128]
        if len(ids) < 128:
            ids = ids + [tok.endoftext_id] * (128 - len(ids))
        rows.append(ids)
    hosts = [np.asarray(rows[i : i + 4], dtype=np.int32) for i in range(0, 8, 4)]
    batches = [mx.array(h, dtype=mx.int32) for h in hosts]

    ple_batches = []
    for h_arr in hosts:
        d_p = {}
        for li, table in model.ple_embeddings.items():
            emb = table.lookup_cpu(h_arr)[0]
            mx.eval(emb)
            d_p[li] = emb
        ple_batches.append(d_p)

    is_permuted = arm.startswith("zipf_kkt")
    old_to_new = np.load(eu.OUT_DIR / "zipf_kkt_indices.npz")["old_to_new"] if is_permuted else None

    def _run_fwd(ids_b, ple_b, forced_tk=None):
        c = model.config
        hidden = mx.tile(model.embed_tokens(ids_b), (1, 1, c.hc_count))
        tk_out = []
        for i, layer in enumerate(model.layers):
            if layer.ple is not None:
                hidden = hidden + layer.ple(hidden, ple_b[i].astype(hidden.dtype), None)
            mixed, streams, gates = layer.attn_hyper_connection(hidden)
            branch = layer.linear_attn(mixed, None) if layer.is_linear else layer.self_attn(mixed, cache=None)
            hidden = hc_write(streams, branch, gates)
            mixed, streams, gates = layer.mlp_hyper_connection(hidden)
            flat = mixed.reshape(-1, mixed.shape[-1])
            if forced_tk is None:
                indices, scores = layer.mlp.route(flat)
            else:
                # Recompute scores at forced topk
                if layer.mlp.fp32_router:
                    logits = flat.astype(mx.float32) @ layer.mlp.gate.weight.astype(mx.float32).T
                else:
                    logits = flat.astype(mx.bfloat16) @ layer.mlp.gate.weight.astype(mx.bfloat16).T
                probs = mx.softmax(logits, axis=-1, precise=True)
                indices = forced_tk[i]
                scores = mx.take_along_axis(probs, indices, axis=-1)
                if layer.mlp.norm_topk_prob:
                    scores = scores / scores.sum(axis=-1, keepdims=True)
            tk_out.append(indices)
            y = layer.mlp.switch_mlp(flat, indices)
            shared = layer.mlp.shared_expert(flat)
            sg_raw = _linear_rows(layer.mlp.shared_expert_gate, flat)
            shared_gate = mx.sigmoid(sg_raw)
            if layer.mlp.fp32_router:
                routed = (y.astype(mx.float32) * scores.astype(mx.float32)[..., None]).sum(axis=-2)
                mlp_out = (routed + shared.astype(mx.float32) * shared_gate.astype(mx.float32)).astype(y.dtype).reshape(mixed.shape)
            else:
                routed = (y * scores.astype(y.dtype)[..., None]).sum(axis=-2)
                mlp_out = (routed + shared * shared_gate).reshape(mixed.shape)
            hidden = hc_write(streams, mlp_out, gates)
            if (i + 1) % 8 == 0:
                mx.async_eval(hidden)
        mixed_final = model.hyper_connection_mixer(hidden)
        mx.eval(mixed_final, *tk_out)
        return mixed_final, tk_out

    if save_ref:
        z_all = []
        tk_all = []
        for ids_b, ple_b in zip(batches, ple_batches):
            hf, tks = _run_fwd(ids_b, ple_b)
            z = model.lm_head(hf.reshape(-1, model.config.hidden_size)).astype(mx.bfloat16)
            z_u16 = z.view(mx.uint16)
            mx.eval(z_u16)
            z_all.append(np.asarray(z_u16))
            tk_all.append(np.stack([np.asarray(t, dtype=np.int32) for t in tks], axis=0))
        np.savez(ref_path, z_bf16_u16=np.stack(z_all, axis=0), tk=np.stack(tk_all, axis=0))
        return {"kl_free": 0.0, "kl_frozen": 0.0, "top1_agreement": 1.0, "top1_flip": 0.0}

    ref = np.load(ref_path)
    ref_z_np = ref["z_bf16_u16"]  # [2, 512, V] uint16 raw BF16 bits
    ref_tk_np = ref["tk"]         # [2, 40, 512, 8] int32

    def _eval_mode(frozen: bool):
        kl_s, h2_s, t1_s, n_t = 0.0, 0.0, 0.0, 0
        for b_i, (ids_b, ple_b) in enumerate(zip(batches, ple_batches)):
            if frozen:
                ftk = []
                for l in range(len(model.layers)):
                    t_np = ref_tk_np[b_i, l]
                    if old_to_new is not None:
                        t_np = old_to_new[l][t_np]
                    ftk.append(mx.array(t_np, dtype=mx.uint32))
            else:
                ftk = None
            hf, _ = _run_fwd(ids_b, ple_b, forced_tk=ftk)
            h_flat = hf.reshape(-1, model.config.hidden_size)
            z_ref_b = mx.array(ref_z_np[b_i]).view(mx.bfloat16)
            N = int(h_flat.shape[0])
            for c0 in range(0, N, 256):
                c1 = min(N, c0 + 256)
                z_p = model.lm_head(h_flat[c0:c1])
                kl, h2, _, t1f = eu.compute_kl_hellinger_osc_mlx(z_ref_b[c0:c1], z_p)
                mx.eval(kl, h2, t1f)
                kl_s += float(mx.sum(kl).item())
                h2_s += float(mx.sum(h2).item())
                t1_s += float(mx.sum(t1f).item())
                n_t += (c1 - c0)
            del z_ref_b
            mx.clear_cache()
        return {
            "kl": kl_s / max(1, n_t),
            "h2": h2_s / max(1, n_t),
            "top1_flip": t1_s / max(1, n_t),
            "top1_agreement": 1.0 - (t1_s / max(1, n_t)),
        }

    m_frz = _eval_mode(frozen=True)
    m_free = _eval_mode(frozen=False)
    return {
        "kl_frozen": round(m_frz["kl"], 6),
        "kl_free": round(m_free["kl"], 6),
        "kl_flip": round(m_free["kl"] - m_frz["kl"], 6),
        "top1_agreement": round(m_free["top1_agreement"], 5),
        "top1_flip": round(m_free["top1_flip"], 5),
        "h2_free": round(m_free["h2"], 6),
    }


def run_generation_arm(arm: str, metal_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one complete isolated E2E generation arm under exclusive GPU lock."""
    import mlx.core as mx
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.model import load_qwen4_model

    t0_all = time.perf_counter()
    swap_start = eu.read_swap_mib()
    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    fixtures = build_benchmark_fixtures(tok)
    fp32_r = arm.endswith("_fp32r")

    out: dict[str, Any] = {
        "arm": arm,
        "model": "Qwen4-35B-A3B-oQ4e-mtp",
        "fp32_router": fp32_r,
    }

    with eu.gpu_lock(f"exp3_e2e_{arm}") as lock_info:
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 << 20)
        mx.reset_peak_memory()

        t_ld = time.perf_counter()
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
        arm_meta = apply_arm_in_place(model, arm, metal_cfg=metal_cfg, fp32_router=fp32_r)
        mx.synchronize()
        out["load_and_patch_sec"] = round(time.perf_counter() - t_ld, 2)
        out["arm_meta"] = arm_meta
        out["mem_after_patch"] = eu.mem_snapshot(swap_start)
        print(
            f"[Exp3:{arm}] Ready in {out['load_and_patch_sec']}s | "
            f"active={out['mem_after_patch']['mlx_active_gib']:.2f} GiB | "
            f"os_peak={out['mem_after_patch']['peak_phys_footprint_gib']:.2f} GiB",
            flush=True,
        )

        # Held-out 1,024-token KL check FIRST (exact teacher-forced parity!)
        t_kl = time.perf_counter()
        out["heldout_kl_1024"] = eval_heldout_kl_for_arm(model, tok, arm, save_ref=(arm == "oq4e"))
        print(
            f"[Exp3:{arm}] Held-out KL ({time.perf_counter()-t_kl:.1f}s): "
            f"KL_free={out['heldout_kl_1024']['kl_free']:.5f}, "
            f"KL_frz={out['heldout_kl_1024']['kl_frozen']:.5f}, "
            f"top1_agree={100*out['heldout_kl_1024']['top1_agreement']:.2f}%",
            flush=True,
        )
        mx.clear_cache()

        engine = FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False)
        try:
            # Verify fast_b1 decode is active!
            test_cache = model.make_cache(128, batch_size=1)
            out["can_use_fast_b1_decode"] = bool(model.can_use_fast_b1_decode(test_cache))
            del test_cache

            # Warmup 1 short call (excluded from tok/s stats)
            _ = engine.chat(
                [{"role": "user", "content": "Say OK."}],
                enable_thinking=False, max_tokens=8, temperature=0.0, speculative=False,
            )
            mx.synchronize()

            tot_gen_toks = 0
            tot_gen_wall = 0.0

            def _run_chat_list(prompts_msgs, max_tokens_list):
                texts, frs, tids_list = [], [], []
                toks_s, wall_s = 0, 0.0
                for msgs, mt in zip(prompts_msgs, max_tokens_list):
                    t_s = time.perf_counter()
                    res = engine.chat(
                        msgs,
                        enable_thinking=False,
                        max_tokens=int(mt),
                        temperature=0.0,
                        speculative=False,
                    )
                    mx.synchronize()
                    dt = time.perf_counter() - t_s
                    texts.append(res.text or "")
                    frs.append(res.finish_reason or "stop")
                    tids_list.append(list(res.token_ids))
                    toks_s += int(res.completion_tokens)
                    wall_s += dt
                return texts, frs, tids_list, toks_s, wall_s

            # 1. Cat-4A: LiquidAI/structured-extraction (N=10, raw unconstrained JSON!)
            lq_items = fixtures["liquidai"]
            lq_msgs = [
                [
                    {"role": "system", "content": "Extract fields strictly from the document as compact raw JSON matching the schema. Output JSON only with no markdown fences."},
                    {"role": "user", "content": _format_liquidai_prompt(it)},
                ]
                for it in lq_items
            ]
            lq_txt, lq_fr, lq_ids, lq_toks, lq_wall = _run_chat_list(lq_msgs, [384] * len(lq_items))
            lq_clean = [_strip_json_fences(t) for t in lq_txt]
            r_lq = evaluate_structured_extraction(lq_items, lq_clean, finish_reasons=lq_fr, token_ids_list=lq_ids)
            tot_gen_toks += lq_toks
            tot_gen_wall += lq_wall
            print(
                f"  [{arm}] LiquidAI (N={len(lq_items)}): valid_json={100*r_lq['valid_json_rate']:.1f}%, "
                f"valid_schema={100*r_lq['valid_schema_rate']:.1f}%, "
                f"F1={r_lq['grounded_field_f1']:.4f} | {lq_toks} toks in {lq_wall:.1f}s ({lq_toks/max(lq_wall,1e-6):.1f} tok/s)",
                flush=True,
            )

            # 2. Cat-4B: BFCL v3 (N=15, raw unconstrained JSON!)
            bf_items = fixtures["bfcl"]
            bf_msgs = [
                [
                    {"role": "system", "content": "Select matching tool calls or return empty tool_calls if none apply. Output raw JSON only with no markdown fences."},
                    {"role": "user", "content": _format_bfcl_prompt(it)},
                ]
                for it in bf_items
            ]
            bf_txt, bf_fr, bf_ids, bf_toks, bf_wall = _run_chat_list(bf_msgs, [256] * len(bf_items))
            bf_clean = [_strip_json_fences(t) for t in bf_txt]
            r_bf = evaluate_bfcl_v3(bf_items, bf_clean, finish_reasons=bf_fr, token_ids_list=bf_ids)
            tot_gen_toks += bf_toks
            tot_gen_wall += bf_wall
            print(
                f"  [{arm}] BFCL v3 (N={len(bf_items)}): valid={r_bf['n_valid']}/{r_bf['n_items']}, "
                f"AST_acc={r_bf['overall_ast_acc']:.4f}, abstention={r_bf['abstention_acc']:.4f} | "
                f"{bf_toks} toks in {bf_wall:.1f}s ({bf_toks/max(bf_wall,1e-6):.1f} tok/s)",
                flush=True,
            )

            # 3. Long-Context Retrieval: NoLiMa 2K (N=6) + MQAR 2K (N=4)
            gdn_cases = fixtures["gdn_retrieval"]
            gdn_msgs = [[{"role": "user", "content": c["prompt"]}] for c in gdn_cases]
            gdn_mt = [int(c["max_tokens"]) for c in gdn_cases]
            gdn_txt, gdn_fr, gdn_ids, gdn_toks, gdn_wall = _run_chat_list(gdn_msgs, gdn_mt)
            r_gdn = score_qwen4_gdn_suite(gdn_cases, gdn_txt)
            tot_gen_toks += gdn_toks
            tot_gen_wall += gdn_wall
            bd = r_gdn["breakdown_by_suite_length"]
            print(
                f"  [{arm}] Retrieval 2K (N={len(gdn_cases)}): NoLiMa={bd.get('nolima_2048',{}).get('mean_score',0):.4f}, "
                f"MQAR={bd.get('mqar_2048',{}).get('mean_score',0):.4f} | {gdn_toks} toks in {gdn_wall:.1f}s",
                flush=True,
            )

            # 4. Short-CoT Reasoning: MATH-500 (N=10, direct step-by-step CoT)
            math_items = fixtures["math500"]
            math_msgs = [[{"role": "user", "content": _format_math_prompt(it)}] for it in math_items]
            math_txt, math_fr, math_ids, math_toks, math_wall = _run_chat_list(math_msgs, [512] * len(math_items))
            r_math = evaluate_math_500(math_items, math_txt, finish_reasons=math_fr, token_ids_list=math_ids)
            tot_gen_toks += math_toks
            tot_gen_wall += math_wall
            print(
                f"  [{arm}] MATH-500 (N={len(math_items)}): acc={r_math['verified_accuracy']:.4f}, "
                f"valid={r_math['n_valid']}/{r_math['n_items']} | {math_toks} toks in {math_wall:.1f}s ({math_toks/max(math_wall,1e-6):.1f} tok/s)",
                flush=True,
            )

            cat4_eff = 0.5 * (float(r_lq["grounded_field_f1"]) + float(r_bf["overall_ast_acc"]))
            out["suites"] = {
                "cat4_combined_score": round(cat4_eff, 5),
                "liquidai": {k: v for k, v in r_lq.items() if not k.startswith("per_item_")},
                "bfcl_v3": {k: v for k, v in r_bf.items() if not k.startswith("per_item_")},
                "retrieval_2k": r_gdn["breakdown_by_suite_length"],
                "math500": {k: v for k, v in r_math.items() if not k.startswith("per_item_")},
            }
            out["raw_outputs"] = {
                "liquidai": lq_clean,
                "bfcl": bf_clean,
                "retrieval_2k": gdn_txt,
                "math500": math_txt,
            }
            out["throughput"] = {
                "total_completion_tokens": tot_gen_toks,
                "total_wall_sec_incl_prefill": round(tot_gen_wall, 2),
                "e2e_tok_s_incl_prefill": round(tot_gen_toks / max(tot_gen_wall, 1e-6), 2),
                "math_decode_tok_s": round(math_toks / max(math_wall, 1e-6), 2),
                "liquidai_tok_s": round(lq_toks / max(lq_wall, 1e-6), 2),
            }
            out["mem_end"] = eu.mem_snapshot(swap_start)
            out["total_wall_sec"] = round(time.perf_counter() - t0_all, 2)
        finally:
            engine.close()
            del engine, model
            gc.collect()
            mx.clear_cache()

    out["lock_info"] = lock_info
    out_path = eu.OUT_DIR / f"exp3_arm_{arm}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"[Exp3:{arm}] DONE in {out['total_wall_sec']}s | Cat4={out['suites']['cat4_combined_score']:.4f} | "
        f"OS_peak={out['mem_end']['peak_phys_footprint_gib']:.2f} GiB | swap_d={out['mem_end']['swap_delta_mib']} MiB | Saved {out_path}",
        flush=True,
    )
    return out


def run_abba_decode_speed(compare_mode: str, metal_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strict paired ABBA E2E B=1 decode tok/s & prefill tok/s inside ONE locked GPU window.

    compare_mode:
      - 'vs_oq3e': A = Uniform Q3_g64 (native MLX) vs B = Zipf-KKT 3.20b (Zero-Sync Metal)
      - 'vs_oq4e': A = Uniform Q4_g64 (native MLX) vs B = Zipf-KKT 3.20b (Zero-Sync Metal)
      - 'layer_kkt_vs_oq3e': A = Uniform Q3_g64 vs B = Layer-KKT 3.20b
    """
    import mlx.core as mx
    from fast_qwen4.model import load_qwen4_model

    swap_start = eu.read_swap_mib()
    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    prompt_str = (
        "<|im_start|>user\n"
        "Explain step by step how B-trees, LSM-trees, and hash indexes differ in write amplification, "
        "read amplification, range scan latency, and compaction overhead on modern NVMe SSDs.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids = tok.encode(prompt_str)
    # Pad/repeat to ~256 tokens for clean prefill measurement
    while len(prompt_ids) < 256:
        prompt_ids = prompt_ids + tok.encode(" Include concrete engineering trade-offs and cache effects.")
    prompt_ids = prompt_ids[:256]
    prompt_np = np.asarray([prompt_ids], dtype=np.int32)
    prompt_mx = mx.array(prompt_np, dtype=mx.int32)
    decode_steps = 64
    pairs = 3

    cfg = metal_cfg or {}
    gu_pp = int(cfg.get("gu_pairs_per_sg", 2))
    gu_ns = int(cfg.get("gu_num_sgs", 4))
    gu_bf = bool(cfg.get("gu_bf16_xsh", True))
    dn_rp = int(cfg.get("dn_rows_per_sg", 8))
    dn_ns = int(cfg.get("dn_num_sgs", 4))
    dn_bf = bool(cfg.get("dn_bf16_xsh", True))
    use_sort_b8 = bool(cfg.get("b8_use_sort", True))
    m_on_x_sorted = bool(cfg.get("b8_m_on_x", True))
    fused_sw = bool(cfg.get("fused_swiglu_kernel", True))

    res: dict[str, Any] = {
        "compare_mode": compare_mode,
        "prefill_tokens": len(prompt_ids),
        "decode_steps": decode_steps,
        "pairs": pairs,
    }

    with eu.gpu_lock(f"exp3_abba_{compare_mode}") as lock_info:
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
        L = len(model.layers)

        try:
            # Build Arm A & Arm B switch_mlp + gate pairs cleanly (< 33 GiB total OS peak!)
            arm_a_sw, arm_a_gate = [], []
            arm_b_sw, arm_b_gate = [], []

            if compare_mode == "layer_kkt_vs_oq3e":
                keep_q4 = set(LAYER_KKT_TOP8)
                for l in range(L):
                    sw = model.layers[l].mlp.switch_mlp
                    gw = model.layers[l].mlp.gate.weight
                    if l in keep_q4:
                        # Save Q4 for B (Layer-KKT), build Q3 for A (oQ3e)
                        arm_b_sw.append(sw)
                        arm_b_gate.append(gw)
                        sw_q3 = type(sw)(model.config)
                        for ep_src, ep_dst in ((sw.gate_up_proj, sw_q3.gate_up_proj), (sw.down_proj, sw_q3.down_proj)):
                            w_bf = mx.dequantize(ep_src.weight, ep_src.scales, ep_src.biases, group_size=64, bits=4, mode="affine", dtype=mx.bfloat16)
                            wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                            mx.eval(wq, sc, bi)
                            ep_dst.weight, ep_dst.scales, ep_dst.biases = wq, sc, bi
                            ep_dst.spec = {"group_size": 64, "bits": 3, "mode": "affine"}
                            del w_bf
                        arm_a_sw.append(sw_q3)
                        arm_a_gate.append(gw)
                    else:
                        # Quantize in place to Q3 (shared by A and B!)
                        for ep in (sw.gate_up_proj, sw.down_proj):
                            w_bf = mx.dequantize(ep.weight, ep.scales, ep.biases, group_size=64, bits=4, mode="affine", dtype=mx.bfloat16)
                            wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                            mx.eval(wq, sc, bi)
                            ep.weight, ep.scales, ep.biases = wq, sc, bi
                            ep.spec = {"group_size": 64, "bits": 3, "mode": "affine"}
                            del w_bf
                        arm_a_sw.append(sw)
                        arm_a_gate.append(gw)
                        arm_b_sw.append(sw)
                        arm_b_gate.append(gw)
                    if (l + 1) % 8 == 0:
                        mx.clear_cache()
            else:
                npz = np.load(eu.OUT_DIR / "zipf_kkt_indices.npz")
                n_hot_arr = npz["n_hot"]
                new_to_old = npz["new_to_old"]
                for l in range(L):
                    sw = model.layers[l].mlp.switch_mlp
                    gw = model.layers[l].mlp.gate.weight
                    n_hot = int(n_hot_arr[l])
                    order = new_to_old[l]
                    hot_ids = mx.array(order[:n_hot], dtype=mx.int32)
                    cold_ids = mx.array(order[n_hot:], dtype=mx.int32)
                    ord_mx = mx.array(order, dtype=mx.int32)
                    gw_perm = mx.contiguous(mx.take(gw, ord_mx, axis=0))
                    mx.eval(gw_perm)

                    # Extract hot Q4 slices first
                    def _hot_slice(ep):
                        if n_hot == 0:
                            return None
                        w4 = mx.contiguous(mx.take(ep.weight, hot_ids, axis=0))
                        s4 = mx.contiguous(mx.take(ep.scales, hot_ids, axis=0))
                        b4 = mx.contiguous(mx.take(ep.biases, hot_ids, axis=0))
                        mx.eval(w4, s4, b4)
                        return (w4, s4, b4)

                    hot_gu = _hot_slice(sw.gate_up_proj)
                    hot_dn = _hot_slice(sw.down_proj)

                    if compare_mode == "vs_oq3e":
                        # Convert sw in-place to full Q3 for Arm A, then slice cold Q3 for Arm B!
                        for ep in (sw.gate_up_proj, sw.down_proj):
                            w_bf = mx.dequantize(ep.weight, ep.scales, ep.biases, group_size=64, bits=4, mode="affine", dtype=mx.bfloat16)
                            wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                            mx.eval(wq, sc, bi)
                            ep.weight, ep.scales, ep.biases = wq, sc, bi
                            ep.spec = {"group_size": 64, "bits": 3, "mode": "affine"}
                            del w_bf
                        cold_gu = (
                            mx.contiguous(mx.take(sw.gate_up_proj.weight, cold_ids, axis=0)),
                            mx.contiguous(mx.take(sw.gate_up_proj.scales, cold_ids, axis=0)),
                            mx.contiguous(mx.take(sw.gate_up_proj.biases, cold_ids, axis=0)),
                        )
                        cold_dn = (
                            mx.contiguous(mx.take(sw.down_proj.weight, cold_ids, axis=0)),
                            mx.contiguous(mx.take(sw.down_proj.scales, cold_ids, axis=0)),
                            mx.contiguous(mx.take(sw.down_proj.biases, cold_ids, axis=0)),
                        )
                        mx.eval(*cold_gu, *cold_dn)
                    else:  # vs_oq4e
                        # Keep sw at Q4 for Arm A, quantize only cold slice to Q3 for Arm B
                        def _cold_q3(ep):
                            w_bf = mx.dequantize(
                                mx.take(ep.weight, cold_ids, axis=0),
                                mx.take(ep.scales, cold_ids, axis=0),
                                mx.take(ep.biases, cold_ids, axis=0),
                                group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
                            )
                            w3, s3, b3 = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                            w3, s3, b3 = mx.contiguous(w3), mx.contiguous(s3), mx.contiguous(b3)
                            mx.eval(w3, s3, b3)
                            del w_bf
                            return (w3, s3, b3)
                        cold_gu = _cold_q3(sw.gate_up_proj)
                        cold_dn = _cold_q3(sw.down_proj)

                    sw_b = mbk.ZeroSyncMixedBitSwitchGLU(
                        n_hot, hot_gu, hot_dn, cold_gu, cold_dn,
                        fused_swiglu_kernel=fused_sw,
                        sort_threshold_m=(64 if use_sort_b8 else 10**9),
                        dn_rows_per_sg=dn_rp,
                        gu_pairs_per_sg=gu_pp,
                        m_on_x_sorted=m_on_x_sorted,
                    )
                    sw_b._gu_num_sgs = gu_ns
                    sw_b._dn_num_sgs = dn_ns
                    sw_b._gu_bf16_xsh = gu_bf
                    sw_b._dn_bf16_xsh = dn_bf

                    arm_a_sw.append(sw)
                    arm_a_gate.append(gw)
                    arm_b_sw.append(sw_b)
                    arm_b_gate.append(gw_perm)
                    if (l + 1) % 8 == 0:
                        mx.clear_cache()

            mx.clear_cache()
            mem_prep = eu.mem_snapshot(swap_start)
            print(f"[ABBA:{compare_mode}] Prepared both arms | mem={mem_prep}", flush=True)
            assert mem_prep["peak_phys_footprint_gib"] < 35.5, f"RAM guardrail exceeded: {mem_prep}"

            def _install(tag: str):
                sws = arm_a_sw if tag == "A" else arm_b_sw
                gws = arm_a_gate if tag == "A" else arm_b_gate
                for l in range(L):
                    model.layers[l].mlp.switch_mlp = sws[l]
                    model.layers[l].mlp.gate.weight = gws[l]

            def _measure_once(tag: str) -> tuple[float, float]:
                _install(tag)
                cache = model.make_cache(len(prompt_ids) + decode_steps + 16, batch_size=1)
                # 1. Prefill timing
                mx.synchronize()
                t_p0 = time.perf_counter()
                h = model.forward_hidden(prompt_mx, cache, host_token_ids=prompt_np)
                _, tok_idx = model.lm_head_argmax(h[:, -1:, :])
                mx.eval(tok_idx)
                mx.synchronize()
                prefill_s = time.perf_counter() - t_p0
                prefill_tps = len(prompt_ids) / max(prefill_s, 1e-9)

                # 2. Decode timing (B=1 fast_b1 path, greedy argmax!)
                cur_id = int(tok_idx.item())
                # 2 warmup decode tokens
                for _ in range(2):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    h_d = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(h_d)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()

                t_d0 = time.perf_counter()
                for _ in range(decode_steps):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    h_d = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(h_d)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()
                decode_s = time.perf_counter() - t_d0
                decode_tps = decode_steps / max(decode_s, 1e-9)
                del cache
                return prefill_tps, decode_tps

            # Warmup both arms
            _measure_once("A")
            _measure_once("B")

            dec_a, dec_b, pre_a, pre_b = [], [], [], []
            dec_ratios, pre_ratios = [], []
            for _ in range(pairs):
                pa1, da1 = _measure_once("A")
                pb1, db1 = _measure_once("B")
                pb2, db2 = _measure_once("B")
                pa2, da2 = _measure_once("A")
                dec_a.extend([da1, da2])
                dec_b.extend([db1, db2])
                pre_a.extend([pa1, pa2])
                pre_b.extend([pb1, pb2])
                # Latency ratio B/A = tok_s_A / tok_s_B (so <= 1.05 means B is within 5% of A; < 1.00 means B is FASTER!)
                dec_ratios.append((0.5 * (da1 + da2)) / max(0.5 * (db1 + db2), 1e-9))
                pre_ratios.append((0.5 * (pa1 + pa2)) / max(0.5 * (pb1 + pb2), 1e-9))

            res["decode_tok_s"] = {
                "a_med_tok_s": round(float(np.median(dec_a)), 2),
                "b_med_tok_s": round(float(np.median(dec_b)), 2),
                "latency_ratio_b_over_a": round(float(np.median(dec_ratios)), 4),
                "speedup_b_over_a": round(float(np.median(dec_b) / max(np.median(dec_a), 1e-9)), 4),
                "a_samples": [round(x, 2) for x in dec_a],
                "b_samples": [round(x, 2) for x in dec_b],
            }
            res["prefill_tok_s"] = {
                "a_med_tok_s": round(float(np.median(pre_a)), 2),
                "b_med_tok_s": round(float(np.median(pre_b)), 2),
                "latency_ratio_b_over_a": round(float(np.median(pre_ratios)), 4),
                "speedup_b_over_a": round(float(np.median(pre_b) / max(np.median(pre_a), 1e-9)), 4),
                "a_samples": [round(x, 2) for x in pre_a],
                "b_samples": [round(x, 2) for x in pre_b],
            }
            res["mem_end"] = eu.mem_snapshot(swap_start)
            print(
                f"[ABBA:{compare_mode}] Decode: A={res['decode_tok_s']['a_med_tok_s']} vs B={res['decode_tok_s']['b_med_tok_s']} tok/s "
                f"(lat_ratio={res['decode_tok_s']['latency_ratio_b_over_a']:.4f}x) | "
                f"Prefill: A={res['prefill_tok_s']['a_med_tok_s']} vs B={res['prefill_tok_s']['b_med_tok_s']} tok/s "
                f"(lat_ratio={res['prefill_tok_s']['latency_ratio_b_over_a']:.4f}x) | "
                f"OS_peak={res['mem_end']['peak_phys_footprint_gib']:.2f} GiB",
                flush=True,
            )
        finally:
            model.close()
            del model
            gc.collect()
            mx.clear_cache()

    res["lock_info"] = lock_info
    out_path = eu.OUT_DIR / f"exp3_abba_{compare_mode}.json"
    out_path.write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=[
        "dry_run", "oq4e", "oq3e", "layer_kkt", "zipf_kkt_metal", "zipf_kkt_metal_fp32r",
        "abba_vs_oq3e", "abba_vs_oq4e", "abba_layer_kkt_vs_oq3e",
    ])
    ap.add_argument("--metal-cfg", type=str, default=None, help="JSON string or path to exp2 results for autotuned Metal config")
    args = ap.parse_args()

    if args.arm == "dry_run":
        tok = Qwen4Tokenizer(eu.QWEN4_DIR)
        fx = build_benchmark_fixtures(tok)
        print(
            f"[DryRun] Loaded fixtures: LiquidAI={len(fx['liquidai'])}, BFCL={len(fx['bfcl'])}, "
            f"Retrieval={len(fx['gdn_retrieval'])}, MATH-500={len(fx['math500'])}",
            flush=True,
        )
        return

    metal_cfg = None
    if args.metal_cfg:
        p = Path(args.metal_cfg)
        if p.is_file():
            d = json.loads(p.read_text())
            at = d.get("autotune", {})
            metal_cfg = {
                "gu_bf16_xsh": at.get("best_gu_b1", {}).get("bf16_xsh", True),
                "gu_num_sgs": at.get("best_gu_b1", {}).get("num_sgs", 4),
                "gu_pairs_per_sg": at.get("best_gu_b1", {}).get("pairs_per_sg", 2),
                "dn_bf16_xsh": at.get("best_dn_b1", {}).get("bf16_xsh", True),
                "dn_num_sgs": at.get("best_dn_b1", {}).get("num_sgs", 4),
                "dn_rows_per_sg": at.get("best_dn_b1", {}).get("rows_per_sg", 8),
                "b8_use_sort": at.get("b8_use_sort", True),
                "b8_m_on_x": at.get("b8_m_on_x", True),
                "fused_swiglu_kernel": True,
            }
        else:
            metal_cfg = json.loads(args.metal_cfg)

    if args.arm.startswith("abba_"):
        run_abba_decode_speed(args.arm[len("abba_"):], metal_cfg=metal_cfg)
    else:
        run_generation_arm(args.arm, metal_cfg=metal_cfg)


if __name__ == "__main__":
    main()
