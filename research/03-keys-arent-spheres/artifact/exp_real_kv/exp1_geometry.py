#!/usr/bin/env python3
"""Experiment 1: Stage-0 Real-LLM Key Geometry Taxonomy & Offline Real-Key Codec Shootout.

Extracts real pre-RoPE and post-RoPE keys + live decode queries from real 8K/16K NoLiMa
prompts across ALL full-attention layers of:
  - Qwen3.5-4B-MLX-4bit (8 full-attn layers, D=256, H_q=16, H_kv=4)
  - Qwen4-35B-A3B-oQ4e-mtp (10 QSA layers: D=256 main KV [H_q=16, H_kv=2]
    AND D=128 Lightning Indexer pooled/token index_keys [H_q=4, H_kv=1])

Acquires /tmp/m4_gpu_validation.lock ONLY during model load + prefill/decode extraction,
releases GPU lock immediately, and runs full geometric diagnostics + 32B/34B codec shootout
on CPU.
"""

from __future__ import annotations

import argparse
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

from fast_qwen4.rung2_eval import build_nolima_case, score_nolima_response  # noqa: E402


def _make_nolima_prompt(tokenizer: Any, target_len: int, seed: int = 16100) -> dict[str, Any]:
    case = {
        "id": f"nolima_{target_len}_geom",
        "task": "nolima",
        "builder": "nolima",
        "needle_id": "0401",
        "test_id": "T17_C02",
        "question_type": "onehop",
        "book": "haystack/rand_shuffle/rand_book_1.txt",
        "depth": 0.45,
        "shift": 131,
        "seed": seed,
        "target_context_tokens": target_len,
        "max_tokens": 32,
        "metric": "contains",
    }
    return build_nolima_case(case, tokenizer, cache_dir=kvc.NOLIMA_CACHE_DIR)


# ---------------------------------------------------------------------------
# Extraction: Qwen3.5-4B-MLX-4bit
# ---------------------------------------------------------------------------

def extract_qwen35_4b(lengths: list[int], n_decode_steps: int = 8) -> dict[str, Any]:
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.model import FullAttentionLayer

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    extracted: dict[int, dict[str, Any]] = {}
    t0_all = time.perf_counter()

    with cu.gpu_lock("exp1_extract_qwen35_4b") as lk:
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
            print(f"[Qwen3.5-4B] Loaded. Full-attention layers ({len(full_layers)}): {full_layers}")

            orig_call = FullAttentionLayer.__call__
            capture_state: dict[str, Any] = {
                "enabled": False,
                "mode": "prefill",
                "k_pre": {},
                "k_post": {},
                "q_dec": {},
                "layer_map": {id(eng.model.layers[i].self_attn): i for i in full_layers},
            }

            def hooked_call(self_attn, x, cache=None, *, attn_mask="causal", rope_trig=None, rope_offset_delta=0):
                lid = capture_state["layer_map"].get(id(self_attn))
                if not capture_state["enabled"] or lid is None:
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

                offset = cache.offset + int(rope_offset_delta) if cache is not None else 0
                q = self_attn.rope(q_pre, offset=offset)
                k = self_attn.rope(k_pre, offset=offset)

                if capture_state["mode"] == "prefill":
                    mx.eval(k_pre, k)
                    capture_state["k_pre"][lid].append(np.array(k_pre[0].astype(mx.float16), copy=True))
                    capture_state["k_post"][lid].append(np.array(k[0].astype(mx.float16), copy=True))
                elif capture_state["mode"] == "decode":
                    mx.eval(q)
                    capture_state["q_dec"][lid].append(np.array(q[0, :, 0, :].astype(mx.float32), copy=True))

                attn_out = cache.attend(
                    q, k, v,
                    scale=self_attn.scale,
                    mask=attn_mask,
                    use_apple10_force_fused=self_attn._use_apple10_force_fused,
                )
                attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self_attn.q_dim)
                from fast_qwen3.kernels import fused_sigmoid_attn_gate
                gated = fused_sigmoid_attn_gate(attn_flat, gate)
                return self_attn.o_proj(gated)

            FullAttentionLayer.__call__ = hooked_call
            try:
                for target_len in lengths:
                    case = _make_nolima_prompt(eng.tokenizer, target_len, seed=16100 + target_len)
                    tok_ids = eng.tokenizer.encode_chat(
                        [{"role": "user", "content": case["prompt"]}],
                        enable_thinking=False,
                    )
                    n_prompt = len(tok_ids)
                    print(f"[Qwen3.5-4B] Extracting L={target_len} (actual prompt tokens={n_prompt})...")

                    capture_state["k_pre"] = {i: [] for i in full_layers}
                    capture_state["k_post"] = {i: [] for i in full_layers}
                    capture_state["q_dec"] = {i: [] for i in full_layers}
                    capture_state["enabled"] = True
                    capture_state["mode"] = "prefill"

                    cache = eng.model.make_cache(kv_step=n_prompt + n_decode_steps + 32, kv_i8=False)
                    chunk_sz = 512
                    last_h = None
                    for c0 in range(0, n_prompt, chunk_sz):
                        ch = tok_ids[c0 : c0 + chunk_sz]
                        h = eng.model.forward_hidden(mx.array([ch], dtype=mx.int32), cache)
                        mx.eval(h)
                        last_h = h[:, -1:, :]
                    logits = eng.model.project_logits(last_h)
                    mx.eval(logits)
                    next_tok = int(mx.argmax(logits[0, 0]).item())
                    gen_ids = [next_tok]

                    # Also capture decode queries across n_decode_steps greedy steps (ignoring EOS for query diversity)
                    capture_state["mode"] = "decode"
                    stop_ids = set(getattr(eng.tokenizer, "stop_token_ids", ()))
                    ans_ids = [] if next_tok in stop_ids else [next_tok]
                    stopped = next_tok in stop_ids
                    cur_tok = next_tok
                    for _ in range(n_decode_steps):
                        h = eng.model.forward_hidden(mx.array([[cur_tok]], dtype=mx.int32), cache)
                        lg = eng.model.project_logits(h)
                        mx.eval(lg)
                        cur_tok = int(mx.argmax(lg[0, 0]).item())
                        gen_ids.append(cur_tok)
                        if not stopped:
                            if cur_tok in stop_ids:
                                stopped = True
                            else:
                                ans_ids.append(cur_tok)

                    capture_state["enabled"] = False
                    ans_text = eng.tokenizer.decode(ans_ids) if ans_ids else eng.tokenizer.decode(gen_ids[:8])
                    nolima_ok = score_nolima_response(ans_text, case["gold_answers"])
                    print(f"[Qwen3.5-4B] L={target_len} answer={ans_text!r} gold={case['gold_answers']} score={nolima_ok}")

                    layer_data = {}
                    for lid in full_layers:
                        kp = np.concatenate(capture_state["k_pre"][lid], axis=1)   # (H_kv, L, 256) f16
                        ko = np.concatenate(capture_state["k_post"][lid], axis=1)  # (H_kv, L, 256) f16
                        qd = np.stack(capture_state["q_dec"][lid], axis=0)         # (N_dec, H_q, 256) f32
                        layer_data[lid] = {"k_pre": kp, "k_post": ko, "q_dec": qd}

                    extracted[target_len] = {
                        "actual_prompt_tokens": n_prompt,
                        "gold_answers": case["gold_answers"],
                        "answer_text": ans_text,
                        "nolima_score": nolima_ok,
                        "full_layers": full_layers,
                        "layers": layer_data,
                    }
                    del cache, last_h, logits
                    mx.clear_cache()
            finally:
                FullAttentionLayer.__call__ = orig_call
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "model_id": "Qwen3.5-4B-MLX-4bit",
        "extract_wall_s": round(time.perf_counter() - t0_all, 3),
        "lock": lk,
        "memory": mem,
        "extracted": extracted,
    }


# ---------------------------------------------------------------------------
# Extraction: Qwen4-35B-A3B-oQ4e-mtp (Main D=256 KV + D=128 Lightning Indexer!)
# ---------------------------------------------------------------------------

def extract_qwen4_35b(lengths: list[int], n_decode_steps: int = 8) -> dict[str, Any]:
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.hc import _project
    from fast_qwen4.qsa import Qwen4SparseAttention

    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    extracted: dict[int, dict[str, Any]] = {}
    t0_all = time.perf_counter()

    with cu.gpu_lock("exp1_extract_qwen4_35b") as lk:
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
            full_layers = [
                i for i, ly in enumerate(eng.model.layers)
                if not ly.is_linear
            ]
            print(f"[Qwen4-35B] Loaded. QSA layers ({len(full_layers)}): {full_layers}")

            orig_call = Qwen4SparseAttention.__call__
            orig_fast_b1 = Qwen4SparseAttention._call_fast_b1
            capture_state: dict[str, Any] = {
                "enabled": False,
                "mode": "prefill",
                "k_pre": {},
                "q_dec": {},
                "iq_dec": {},
                "layer_map": {id(eng.model.layers[i].self_attn): i for i in full_layers},
            }

            def hooked_call(self_attn, x, mask=None, cache=None, position_ids=None, **kwargs):
                lid = capture_state["layer_map"].get(id(self_attn))
                if capture_state["enabled"] and lid is not None and capture_state["mode"] == "prefill":
                    b, t, _ = x.shape
                    projected = _project(x, self_attn._projections(), self_attn._packed, exact=bool(kwargs.get("exact", False)))
                    k_pre = self_attn.k_norm(projected["k"].reshape(b, t, self_attn.n_kv_heads, self_attn.head_dim))
                    mx.eval(k_pre)
                    # Store as (H_kv, t, 256) float16
                    capture_state["k_pre"][lid].append(
                        np.array(k_pre[0].transpose(1, 0, 2).astype(mx.float16), copy=True)
                    )
                elif capture_state["enabled"] and lid is not None and capture_state["mode"] == "decode":
                    b, t, _ = x.shape
                    pos = cache.offsets[0] if cache is not None else 0
                    positions = mx.array([[pos]], dtype=mx.int32)
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    if "query" in projected:
                        q_raw = projected["query"].reshape(1, 1, self_attn.n_heads, self_attn.head_dim)
                    else:
                        q_raw, _ = mx.split(projected["q"].reshape(1, 1, self_attn.n_heads, -1), 2, axis=-1)
                    q_post = self_attn.rotary_emb(self_attn.q_norm(q_raw).transpose(0, 2, 1, 3), positions)
                    iq_raw, _ = self_attn.indexer.unpack(projected["index"])
                    iq_post = self_attn.indexer.rotary_emb(
                        self_attn.indexer.q_layernorm(iq_raw).transpose(0, 2, 1, 3), positions
                    )
                    mx.eval(q_post, iq_post)
                    capture_state["q_dec"][lid].append(np.array(q_post[0, :, 0, :].astype(mx.float32), copy=True))
                    capture_state["iq_dec"][lid].append(np.array(iq_post[0, :, 0, :].astype(mx.float32), copy=True))
                return orig_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

            Qwen4SparseAttention.__call__ = hooked_call
            try:
                for target_len in lengths:
                    case = _make_nolima_prompt(eng.tokenizer, target_len, seed=16100 + target_len)
                    chat_str = eng.tokenizer.apply_chat_template(
                        [{"role": "user", "content": case["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    tok_ids = eng.tokenizer.encode(chat_str)
                    n_prompt = len(tok_ids)
                    print(f"[Qwen4-35B] Extracting L={target_len} (actual prompt tokens={n_prompt})...")

                    capture_state["k_pre"] = {i: [] for i in full_layers}
                    capture_state["q_dec"] = {i: [] for i in full_layers}
                    capture_state["iq_dec"] = {i: [] for i in full_layers}
                    capture_state["enabled"] = True
                    capture_state["mode"] = "prefill"

                    cap = n_prompt + n_decode_steps + 32
                    cache = eng.model.make_cache(cap, gdn_state_mode="fp32", kv_mode="bf16")
                    hidden = eng._prefill(tok_ids, cache)
                    mx.eval(hidden)

                    # Compute first decode token via exact Qwen4 lm_head_argmax
                    _, tok_arr = eng.model.lm_head_argmax(hidden)
                    mx.eval(tok_arr)
                    idx0 = int(tok_arr.item())
                    next_tok = int(eng.new_to_old[idx0]) if idx0 >= 0 else int(eng.model.config.eos_id)
                    gen_ids = [next_tok]

                    # Snapshot post-RoPE main K and indexer keys right after prefill (before decode appends)
                    post_prefill_kv = {}
                    for lid in full_layers:
                        c_entry = cache.layers[lid]
                        k_post_mx = c_entry.k_buf[0, :n_prompt].transpose(1, 0, 2)  # (H_kv, L, 256)
                        raw_ik_mx = c_entry.index_keys[0, :n_prompt]                 # (L, 128)
                        n_comp = n_prompt // c_entry.compress_ratio
                        pooled_post_mx = c_entry.pooled_keys[0, :n_comp]             # (L//4, 128)

                        # Compute exact pre-RoPE pooled index keys: k_layernorm(mean_4(raw_ik))
                        indexer = eng.model.layers[lid].self_attn.indexer
                        ratio = c_entry.compress_ratio
                        mean4 = mx.mean(
                            raw_ik_mx[: n_comp * ratio].astype(mx.float32).reshape(n_comp, ratio, -1),
                            axis=1,
                        ).astype(raw_ik_mx.dtype)
                        pooled_pre_mx = indexer.k_layernorm(mean4)

                        # Also compute token-level pre-RoPE & post-RoPE index keys
                        tok_pre_mx = indexer.k_layernorm(raw_ik_mx)
                        tok_pos_mx = mx.arange(n_prompt, dtype=mx.int32)[None, :]
                        tok_post_mx = indexer.rotary_emb(tok_pre_mx[None, None, :, :], tok_pos_mx)[0, 0]

                        mx.eval(k_post_mx, pooled_pre_mx, pooled_post_mx, tok_pre_mx, tok_post_mx)
                        post_prefill_kv[lid] = {
                            "k_post": np.array(k_post_mx.astype(mx.float16), copy=True),
                            "idx_pool_pre": np.array(pooled_pre_mx.astype(mx.float16), copy=True),
                            "idx_pool_post": np.array(pooled_post_mx.astype(mx.float16), copy=True),
                            "idx_tok_pre": np.array(tok_pre_mx.astype(mx.float16), copy=True),
                            "idx_tok_post": np.array(tok_post_mx.astype(mx.float16), copy=True),
                            "compress_ratio": ratio,
                        }

                    # Decode n_decode_steps to capture real decode queries (main Q & indexer IQ)
                    capture_state["mode"] = "decode"
                    ans_ids = [] if next_tok in eng.stop_ids else [next_tok]
                    stopped = next_tok in eng.stop_ids
                    cur_tok = next_tok
                    for _ in range(n_decode_steps):
                        h_step = eng._decode(cur_tok, cache)
                        _, tok_s = eng.model.lm_head_argmax(h_step)
                        mx.eval(tok_s)
                        idxs = int(tok_s.item())
                        cur_tok = int(eng.new_to_old[idxs]) if idxs >= 0 else int(eng.model.config.eos_id)
                        gen_ids.append(cur_tok)
                        if not stopped:
                            if cur_tok in eng.stop_ids:
                                stopped = True
                            else:
                                ans_ids.append(cur_tok)

                    capture_state["enabled"] = False
                    ans_text = eng.tokenizer.decode(ans_ids, skip_special_tokens=True) if ans_ids else eng.tokenizer.decode(gen_ids[:8], skip_special_tokens=True)
                    nolima_ok = score_nolima_response(ans_text, case["gold_answers"])
                    print(f"[Qwen4-35B] L={target_len} answer={ans_text!r} gold={case['gold_answers']} score={nolima_ok}")

                    layer_data = {}
                    for lid in full_layers:
                        kp = np.concatenate(capture_state["k_pre"][lid], axis=1)  # (H_kv, L, 256)
                        qd = np.stack(capture_state["q_dec"][lid], axis=0)        # (N_dec, H_q, 256)
                        iqd = np.stack(capture_state["iq_dec"][lid], axis=0)      # (N_dec, 4, 128)
                        layer_data[lid] = {
                            "k_pre": kp,
                            "k_post": post_prefill_kv[lid]["k_post"],
                            "q_dec": qd,
                            "idx_pool_pre": post_prefill_kv[lid]["idx_pool_pre"],
                            "idx_pool_post": post_prefill_kv[lid]["idx_pool_post"],
                            "idx_tok_pre": post_prefill_kv[lid]["idx_tok_pre"],
                            "idx_tok_post": post_prefill_kv[lid]["idx_tok_post"],
                            "iq_dec": iqd,
                            "compress_ratio": post_prefill_kv[lid]["compress_ratio"],
                        }

                    extracted[target_len] = {
                        "actual_prompt_tokens": n_prompt,
                        "gold_answers": case["gold_answers"],
                        "answer_text": ans_text,
                        "nolima_score": nolima_ok,
                        "full_layers": full_layers,
                        "layers": layer_data,
                    }
                    del cache, hidden, post_prefill_kv
                    mx.clear_cache()
            finally:
                Qwen4SparseAttention.__call__ = orig_call
                Qwen4SparseAttention._call_fast_b1 = orig_fast_b1
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "model_id": "Qwen4-35B-A3B-oQ4e-mtp",
        "extract_wall_s": round(time.perf_counter() - t0_all, 3),
        "lock": lk,
        "memory": mem,
        "extracted": extracted,
    }


# ---------------------------------------------------------------------------
# CPU Analysis: Geometry Taxonomy & Full Codec Shootout (Zero GPU!)
# ---------------------------------------------------------------------------

def _summarize_dicts(dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(dicts[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 5),
            "median": round(float(np.median(vals)), 5),
            "p10": round(float(np.percentile(vals, 10)), 5),
            "p90": round(float(np.percentile(vals, 90)), 5),
            "min": round(float(np.min(vals)), 5),
            "max": round(float(np.max(vals)), 5),
        }
    return out


def analyze_d256_kv(
    model_tag: str,
    extracted: dict[int, dict[str, Any]],
    *,
    eval_len: int = 16384,
    prefill_len: int = 2048,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full geometry taxonomy across all lengths AND 9-codec shootout at eval_len."""
    geom_by_len: dict[str, Any] = {}
    for tlen, rec in sorted(extracted.items()):
        n_prompt = rec["actual_prompt_tokens"]
        pos = np.arange(n_prompt, dtype=np.float32)
        per_head: list[dict[str, Any]] = []
        rope_max_err = 0.0
        for lid in rec["full_layers"]:
            ld = rec["layers"][lid]
            k_pre = ld["k_pre"].astype(np.float32)    # (H_kv, L, 256)
            k_post = ld["k_post"].astype(np.float32)  # (H_kv, L, 256)
            h_kv = k_post.shape[0]
            # Verify RoPE alignment on first head
            k_check = kvc.apply_partial_rope_np(k_pre[0, :256], pos[:256])
            rope_max_err = max(rope_max_err, float(np.max(np.abs(k_check - k_post[0, :256]))))
            for h in range(h_kv):
                st = kvc.build_single_head_geometry_stats(k_pre[h], k_post[h], prefill_len=prefill_len)
                st_meta = {"layer": int(lid), "kv_head": int(h), **st}
                per_head.append(st_meta)

        geom_by_len[str(tlen)] = {
            "actual_prompt_tokens": n_prompt,
            "answer_text": rec["answer_text"],
            "gold_answers": rec["gold_answers"],
            "nolima_score": rec["nolima_score"],
            "rope_alignment_max_abs_diff": round(rope_max_err, 6),
            "aggregate": _summarize_dicts([{k: v for k, v in d.items() if k not in ("layer", "kv_head")} for d in per_head]),
            "per_head": per_head,
        }

    # Codec shootout on real eval_len (16K) extracted keys & decode queries!
    rec = extracted[eval_len]
    n_prompt = rec["actual_prompt_tokens"]
    pos = np.arange(n_prompt, dtype=np.float32)
    rope_cs = kvc.precompute_rope_cs_np(pos, rot_dims=kvc.ROPE_DIMS)
    scale = 1.0 / math.sqrt(256.0)

    codec_names = [
        "raw_gw_unweighted_32b",
        "raw_gw_norm_34b",
        "centered_gw_34b",
        "carrier_gw_34b",
        "rabitq248_q4_32b",
        "defl240_q4_32b_mean",
        "defl240_q4_32b_pc1",
        "composed_carrier_defl240_32b_pc1",
        "composed_carrier_defl240_32b_mu",
    ]
    per_head_metrics: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}
    per_kv_shared_metrics: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}

    # Also save ZenMargin probe arrays (exact + defl240_mean + composed_pc1 scores across all layers/queries)
    zen_exact_list = []
    zen_defl_list = []
    zen_comp_list = []

    for lid in rec["full_layers"]:
        ld = rec["layers"][lid]
        k_pre = ld["k_pre"].astype(np.float32)    # (H_kv, L, 256)
        k_post = ld["k_post"].astype(np.float32)  # (H_kv, L, 256)
        q_dec = ld["q_dec"].astype(np.float32)    # (N_dec, H_q, 256)
        h_kv = k_post.shape[0]
        n_dec, h_q, _ = q_dec.shape
        gqa = h_q // h_kv

        for kvh in range(h_kv):
            kp_h = k_pre[kvh]   # (L, 256)
            ko_h = k_post[kvh]  # (L, 256)
            # Gather all queries mapped to this KV head: (N_dec * GQA, 256)
            q_sub = q_dec[:, kvh * gqa : (kvh + 1) * gqa, :].reshape(n_dec * gqa, 256)
            exact_scores = q_sub @ ko_h.T  # (N_q, L)

            seed_base = 1000 * lid + 37 * kvh + 7
            # 1-4: GW baselines
            ap_map: dict[str, np.ndarray] = {}
            ap_map["raw_gw_unweighted_32b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="raw_unweighted", prefill_len=prefill_len, seed=seed_base + 1
            )
            ap_map["raw_gw_norm_34b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="raw_norm", prefill_len=prefill_len, seed=seed_base + 1
            )
            ap_map["centered_gw_34b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="centered", prefill_len=prefill_len, seed=seed_base + 2
            )
            ap_map["carrier_gw_34b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="carrier", prefill_len=prefill_len, seed=seed_base + 3,
                k_pre=kp_h, rope_cs=rope_cs, rot_dims=kvc.ROPE_DIMS,
            )

            # 5: Non-deflated centered Haar-RaBitQ Q4 (32B/key)
            pk_rb = kvc.encode_defl256_head_np(
                ko_h, np.random.default_rng(seed_base + 4), axis_mode="none", prefill_len=prefill_len
            )
            ap_map["rabitq248_q4_32b"] = kvc.score_defl256_head_np(q_sub, pk_rb)

            # 6: Our Defl240-Q4-32B (mean axis)
            pk_dm = kvc.encode_defl256_head_np(
                ko_h, np.random.default_rng(seed_base + 5), n_sign_bits=240, axis_mode="mean", prefill_len=prefill_len
            )
            ap_map["defl240_q4_32b_mean"] = kvc.score_defl256_head_np(q_sub, pk_dm)

            # 7: Our Defl240-Q4-32B (causal prefill PC1 axis)
            pk_dp = kvc.encode_defl256_head_np(
                ko_h, np.random.default_rng(seed_base + 6), n_sign_bits=240, axis_mode="pc1", prefill_len=prefill_len
            )
            ap_map["defl240_q4_32b_pc1"] = kvc.score_defl256_head_np(q_sub, pk_dp)

            # 8 & 9: Composed Pre-RoPE CarrierKV + Defl240-Q4-32B (exact 32B/key!)
            c_pre, k_res = kvc.compose_carrier_residual_np(kp_h, rope_cs, prefill_len=prefill_len, rot_dims=kvc.ROPE_DIMS)
            c_scores = kvc.carrier_rope_scores_np(q_sub, c_pre, rope_cs, rot_dims=kvc.ROPE_DIMS)

            pk_cp = kvc.encode_defl256_head_np(
                k_res, np.random.default_rng(seed_base + 7), n_sign_bits=240, axis_mode="pc1", prefill_len=prefill_len
            )
            ap_map["composed_carrier_defl240_32b_pc1"] = c_scores + kvc.score_defl256_head_np(q_sub, pk_cp)

            mu_post = ko_h[: min(prefill_len, n_prompt)].mean(axis=0)
            pk_cm = kvc.encode_defl256_head_np(
                k_res, np.random.default_rng(seed_base + 8), n_sign_bits=240, axis_mode="custom",
                custom_e0=mu_post, prefill_len=prefill_len,
            )
            ap_map["composed_carrier_defl240_32b_mu"] = c_scores + kvc.score_defl256_head_np(q_sub, pk_cm)

            # Collect ZenMargin subset (first 4 decode steps per head to keep .npz compact)
            n_z = min(4, n_dec) * gqa
            zen_exact_list.append((exact_scores[:n_z] * scale).astype(np.float16))
            zen_defl_list.append((ap_map["defl240_q4_32b_mean"][:n_z] * scale).astype(np.float16))
            zen_comp_list.append((ap_map["composed_carrier_defl240_32b_pc1"][:n_z] * scale).astype(np.float16))

            for cname in codec_names:
                ap = ap_map[cname]
                per_head_metrics[cname].append(
                    kvc.eval_real_attention_metrics(exact_scores, ap, scale=scale)
                )
                # Also measure GQA shared-KV shortlisting (max across the GQA group per decode step!)
                ap_g = ap.reshape(n_dec, gqa, n_prompt)
                ex_g = exact_scores.reshape(n_dec, gqa, n_prompt)
                # Shared-KV shortlist: max across GQA group (after centering per Q head so high-offset Q doesn't drown peers)
                ap_gc = ap_g - np.max(ap_g, axis=-1, keepdims=True)
                shared_sc = np.max(ap_gc, axis=1)  # (n_dec, L)
                # Broadcast shared shortlist score to all GQA heads in the group and measure guarded Mass@256/512
                shared_masses_256 = []
                shared_masses_512 = []
                mid_lo, mid_hi = 16, n_prompt - 128
                for s_i in range(n_dec):
                    ex_s = ex_g[s_i] * scale
                    ex_s = ex_s - np.max(ex_s, axis=-1, keepdims=True)
                    p_s = np.exp(np.clip(ex_s, -60.0, 0.0))
                    p_s /= np.maximum(np.sum(p_s, axis=-1, keepdims=True), 1e-12)
                    g_mass = np.sum(p_s[:, :mid_lo], axis=-1) + np.sum(p_s[:, mid_hi:], axis=-1)
                    sc_mid = shared_sc[s_i, mid_lo:mid_hi]
                    for k_tot, out_l in ((256, shared_masses_256), (512, shared_masses_512)):
                        k_mid = k_tot - 144
                        idx_m = np.argpartition(-sc_mid, k_mid - 1)[:k_mid] + mid_lo
                        out_l.append(float(np.mean(g_mass + np.sum(p_s[:, idx_m], axis=-1))))
                per_kv_shared_metrics[cname].append({
                    "shared_kv_guarded_256_mass_pct": round(float(np.mean(shared_masses_256)) * 100.0, 2),
                    "shared_kv_guarded_512_mass_pct": round(float(np.mean(shared_masses_512)) * 100.0, 2),
                })

    shootout_summary = {}
    for cname in codec_names:
        agg_q = _summarize_dicts(per_head_metrics[cname])
        agg_kv = _summarize_dicts(per_kv_shared_metrics[cname])
        shootout_summary[cname] = {
            **{k: v["mean"] for k, v in agg_q.items()},
            **{k: v["mean"] for k, v in agg_kv.items()},
            "median_mid_rec_at_64_pct": agg_q["mid_rec_at_64_pct"]["median"],
            "p10_guarded_512_mass_pct": agg_q["guarded_total_512_mass_pct"]["p10"],
            "p10_shared_kv_512_mass_pct": agg_kv["shared_kv_guarded_512_mass_pct"]["p10"],
        }

    # Save compact ZenMargin dataset
    zen_path = kvc.OUT_ROOT / f"zen_real_16k_{model_tag}.npz"
    np.savez_compressed(
        zen_path,
        exact_scaled=np.concatenate(zen_exact_list, axis=0),
        defl_scaled=np.concatenate(zen_defl_list, axis=0),
        comp_scaled=np.concatenate(zen_comp_list, axis=0),
    )

    return geom_by_len, {
        "eval_len": eval_len,
        "actual_prompt_tokens": n_prompt,
        "prefill_len": prefill_len,
        "n_kv_heads_total": len(rec["full_layers"]) * rec["layers"][rec["full_layers"][0]]["k_post"].shape[0],
        "zen_npz_path": str(zen_path),
        "codecs": shootout_summary,
    }


def analyze_qwen4_d128_indexer(
    extracted: dict[int, dict[str, Any]],
    *,
    eval_len: int = 16384,
    prefill_len: int = 2048,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Geometry taxonomy + D=128 codec shootout for Qwen4 Lightning Indexer (pooled & token index_keys)."""
    geom_by_len: dict[str, Any] = {}
    for tlen, rec in sorted(extracted.items()):
        n_prompt = rec["actual_prompt_tokens"]
        per_layer_pool = []
        per_layer_tok = []
        rope_pool_err = 0.0
        for lid in rec["full_layers"]:
            ld = rec["layers"][lid]
            ratio = int(ld["compress_ratio"])
            ppre = ld["idx_pool_pre"].astype(np.float32)   # (N_blk, 128)
            ppost = ld["idx_pool_post"].astype(np.float32) # (N_blk, 128)
            blk_pos = np.arange(0, ppre.shape[0] * ratio, ratio, dtype=np.float32)
            pchk = kvc.apply_partial_rope_np(ppre[:128], blk_pos[:128])
            rope_pool_err = max(rope_pool_err, float(np.max(np.abs(pchk - ppost[:128]))))

            st_p = kvc.build_single_head_geometry_stats(ppre, ppost, prefill_len=prefill_len // ratio)
            per_layer_pool.append({"layer": int(lid), **st_p})

            tpre = ld["idx_tok_pre"].astype(np.float32)
            tpost = ld["idx_tok_post"].astype(np.float32)
            st_t = kvc.build_single_head_geometry_stats(tpre, tpost, prefill_len=prefill_len)
            per_layer_tok.append({"layer": int(lid), **st_t})

        geom_by_len[str(tlen)] = {
            "actual_prompt_tokens": n_prompt,
            "n_pooled_blocks": int(rec["layers"][rec["full_layers"][0]]["idx_pool_post"].shape[0]),
            "rope_pool_alignment_max_abs_diff": round(rope_pool_err, 6),
            "pooled_blocks_aggregate": _summarize_dicts([{k: v for k, v in d.items() if k != "layer"} for d in per_layer_pool]),
            "token_index_keys_aggregate": _summarize_dicts([{k: v for k, v in d.items() if k != "layer"} for d in per_layer_tok]),
            "pooled_blocks_per_layer": per_layer_pool,
        }

    # Shootout at eval_len on EXACT QSA Lightning Indexer pooled_keys (N_blk ~ 4096, H_q=4, H_kv=1, D=128)
    rec = extracted[eval_len]
    ratio = int(rec["layers"][rec["full_layers"][0]]["compress_ratio"])
    n_blk = int(rec["layers"][rec["full_layers"][0]]["idx_pool_post"].shape[0])
    blk_pos = np.arange(0, n_blk * ratio, ratio, dtype=np.float32)
    blk_rope_cs = kvc.precompute_rope_cs_np(blk_pos, rot_dims=kvc.ROPE_DIMS)
    plen_blk = max(64, prefill_len // ratio)
    scale = 1.0 / math.sqrt(128.0)

    codec_names = [
        "raw_gw_256b_unweighted_32b",
        "raw_gw_256b_norm_34b",
        "centered_gw_256b_34b",
        "carrier_gw_256b_34b",
        "rb2_112_32b",
        "keysketch_defl128_32b_mean",
        "keysketch_defl128_32b_pc1",
        "composed_carrier_defl128_32b_pc1",
    ]
    per_layer_metrics: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}
    per_layer_qsa_block: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}

    for lid in rec["full_layers"]:
        ld = rec["layers"][lid]
        ppre = ld["idx_pool_pre"].astype(np.float32)    # (N_blk, 128)
        ppost = ld["idx_pool_post"].astype(np.float32)  # (N_blk, 128)
        iq_dec = ld["iq_dec"].astype(np.float32)        # (N_dec, 4, 128)
        n_dec = iq_dec.shape[0]
        q_flat = iq_dec.reshape(n_dec * 4, 128)
        exact_scores = q_flat @ ppost.T                 # (N_dec*4, N_blk)

        # Exact QSA Lightning Indexer block score: sum_{h=0..3} relu(dot_h) / sqrt(128)
        exact_blk = np.sum(np.maximum(exact_scores.reshape(n_dec, 4, n_blk), 0.0), axis=1) * scale

        seed_base = 7000 + 101 * lid
        ap_map: dict[str, np.ndarray] = {}
        ap_map["raw_gw_256b_unweighted_32b"] = kvc.score_gw_head_np(
            q_flat, ppost, mode="raw_unweighted", prefill_len=plen_blk, seed=seed_base + 1, n_hyperplanes=256
        )
        ap_map["raw_gw_256b_norm_34b"] = kvc.score_gw_head_np(
            q_flat, ppost, mode="raw_norm", prefill_len=plen_blk, seed=seed_base + 1, n_hyperplanes=256
        )
        ap_map["centered_gw_256b_34b"] = kvc.score_gw_head_np(
            q_flat, ppost, mode="centered", prefill_len=plen_blk, seed=seed_base + 2, n_hyperplanes=256
        )
        ap_map["carrier_gw_256b_34b"] = kvc.score_gw_head_np(
            q_flat, ppost, mode="carrier", prefill_len=plen_blk, seed=seed_base + 3,
            k_pre=ppre, rope_cs=blk_rope_cs, rot_dims=kvc.ROPE_DIMS, n_hyperplanes=256,
        )
        ap_map["rb2_112_32b"] = kvc.score_rb2_112_head_np(
            q_flat, ppost, np.random.default_rng(seed_base + 4), prefill_len=plen_blk
        )
        pk_dm = kvc.encode_defl128_head_np(
            ppost, np.random.default_rng(seed_base + 5), prefill_len=plen_blk, axis_mode="mean"
        )
        ap_map["keysketch_defl128_32b_mean"] = kvc.score_defl128_head_np(q_flat, pk_dm)

        pk_dp = kvc.encode_defl128_head_np(
            ppost, np.random.default_rng(seed_base + 6), prefill_len=plen_blk, axis_mode="pc1"
        )
        ap_map["keysketch_defl128_32b_pc1"] = kvc.score_defl128_head_np(q_flat, pk_dp)

        c_pre, k_res = kvc.compose_carrier_residual_np(ppre, blk_rope_cs, prefill_len=plen_blk, rot_dims=kvc.ROPE_DIMS)
        c_scores = kvc.carrier_rope_scores_np(q_flat, c_pre, blk_rope_cs, rot_dims=kvc.ROPE_DIMS)
        pk_cp = kvc.encode_defl128_head_np(
            k_res, np.random.default_rng(seed_base + 7), prefill_len=plen_blk, axis_mode="pc1"
        )
        ap_map["composed_carrier_defl128_32b_pc1"] = c_scores + kvc.score_defl128_head_np(q_flat, pk_cp)

        for cname in codec_names:
            ap = ap_map[cname]
            per_layer_metrics[cname].append(
                kvc.eval_real_attention_metrics(
                    exact_scores, ap, scale=scale, ks=(64, 128, 256, 512), n_sinks=4, n_local=32
                )
            )
            # Exact QSA ReLU-sum block selection recall at k=64 and k=512 (Qwen4's actual block_topk=512!)
            ap_blk = np.sum(np.maximum(ap.reshape(n_dec, 4, n_blk), 0.0), axis=1) * scale
            r64_l, r512_l = [], []
            for s_i in range(n_dec):
                t64 = set(np.argpartition(-exact_blk[s_i], 63)[:64].tolist())
                p64 = set(np.argpartition(-ap_blk[s_i], 63)[:64].tolist())
                t512 = set(np.argpartition(-exact_blk[s_i], 511)[:512].tolist())
                p512 = set(np.argpartition(-ap_blk[s_i], 511)[:512].tolist())
                r64_l.append(len(t64 & p64) / 64.0)
                r512_l.append(len(t512 & p512) / 512.0)
            blk_mse = float(np.mean((ap_blk - exact_blk) ** 2))
            per_layer_qsa_block[cname].append({
                "qsa_relu_block_rec_at_64_pct": round(float(np.mean(r64_l)) * 100.0, 2),
                "qsa_relu_block_rec_at_512_pct": round(float(np.mean(r512_l)) * 100.0, 2),
                "qsa_relu_block_score_mse": round(blk_mse, 6),
            })

    shootout_summary = {}
    for cname in codec_names:
        agg_q = _summarize_dicts(per_layer_metrics[cname])
        agg_b = _summarize_dicts(per_layer_qsa_block[cname])
        shootout_summary[cname] = {
            **{k: v["mean"] for k, v in agg_q.items()},
            **{k: v["mean"] for k, v in agg_b.items()},
        }

    return geom_by_len, {
        "eval_len": eval_len,
        "n_pooled_blocks": n_blk,
        "prefill_blocks": plen_blk,
        "codecs": shootout_summary,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["qwen35_4b", "qwen4_35b"])
    p.add_argument("--lengths", default="8192,16384")
    p.add_argument("--decode-steps", type=int, default=8)
    p.add_argument("--prefill-len", type=int, default=2048)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    eval_len = max(lengths)

    if args.model == "qwen35_4b":
        raw = extract_qwen35_4b(lengths, n_decode_steps=args.decode_steps)
        geom_256, shoot_256 = analyze_d256_kv(
            "qwen35_4b", raw["extracted"], eval_len=eval_len, prefill_len=args.prefill_len
        )
        res = {
            "model_id": raw["model_id"],
            "extract_wall_s": raw["extract_wall_s"],
            "lock": raw["lock"],
            "memory": raw["memory"],
            "main_kv_d256_geometry": geom_256,
            "main_kv_d256_shootout": shoot_256,
        }
    else:
        raw = extract_qwen4_35b(lengths, n_decode_steps=args.decode_steps)
        geom_256, shoot_256 = analyze_d256_kv(
            "qwen4_35b", raw["extracted"], eval_len=eval_len, prefill_len=args.prefill_len
        )
        geom_128, shoot_128 = analyze_qwen4_d128_indexer(
            raw["extracted"], eval_len=eval_len, prefill_len=args.prefill_len
        )
        res = {
            "model_id": raw["model_id"],
            "extract_wall_s": raw["extract_wall_s"],
            "lock": raw["lock"],
            "memory": raw["memory"],
            "main_kv_d256_geometry": geom_256,
            "main_kv_d256_shootout": shoot_256,
            "indexer_d128_geometry": geom_128,
            "indexer_d128_shootout": shoot_128,
        }

    cu.save_json(Path(args.out), res)
    # Print compact executive summary
    print(f"\n=== EXP 1 SUMMARY: {res['model_id']} ===")
    print(f"Memory: peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    g16 = res["main_kv_d256_geometry"][str(eval_len)]["aggregate"]
    print("Main KV D=256 Geometry (16K, mean / median / p90):")
    for k in (
        "pre_rope_carrier_frac", "pre_rope_carrier_frac_rot", "pre_rope_carrier_frac_nope",
        "rope_energy_share", "post_rope_centroid_frac", "post_rope_cone_e0_frac",
        "post_rope_cone_e0_vs_iso_x", "post_rope_pc1_frac", "post_rope_pc1_e0_abs_cos",
        "post_carrier_pc1_frac", "kappa_eff", "radial_cv_all", "sink_max_to_median_ratio",
    ):
        print(f"  {k:30s}: mean={g16[k]['mean']:.4f}  med={g16[k]['median']:.4f}  p90={g16[k]['p90']:.4f}")
    print("\nMain KV D=256 Codec Shootout (16K):")
    for cname, m in res["main_kv_d256_shootout"]["codecs"].items():
        print(
            f"  {cname:34s} | MSE={m['score_mse']:8.2f} | corr={m['centered_score_corr']:.4f} "
            f"| Rec@64={m['rec_at_64_pct']:5.1f}% | MidRec@64={m['mid_rec_at_64_pct']:5.1f}% "
            f"| Mass@64={m['mass_at_64_pct']:5.1f}% | Guard256={m['guarded_total_256_mass_pct']:5.1f}% "
            f"| Guard512={m['guarded_total_512_mass_pct']:5.1f}% | ShKV512={m['shared_kv_guarded_512_mass_pct']:5.1f}%"
        )
    if "indexer_d128_geometry" in res:
        gi = res["indexer_d128_geometry"][str(eval_len)]["pooled_blocks_aggregate"]
        print("\nQwen4 Lightning Indexer D=128 Pooled Geometry (16K, mean / median / p90):")
        for k in (
            "pre_rope_carrier_frac", "pre_rope_carrier_frac_rot", "pre_rope_carrier_frac_nope",
            "post_rope_centroid_frac", "post_rope_cone_e0_frac", "post_rope_cone_e0_vs_iso_x",
            "post_rope_pc1_frac", "post_rope_pc1_e0_abs_cos", "kappa_eff", "radial_cv_all",
            "sink_max_to_median_ratio",
        ):
            print(f"  {k:30s}: mean={gi[k]['mean']:.4f}  med={gi[k]['median']:.4f}  p90={gi[k]['p90']:.4f}")
        print("\nQwen4 Lightning Indexer D=128 Codec Shootout (16K pooled blocks):")
        for cname, m in res["indexer_d128_shootout"]["codecs"].items():
            print(
                f"  {cname:34s} | MSE={m['score_mse']:8.2f} | corr={m['centered_score_corr']:.4f} "
                f"| Rec@64={m['rec_at_64_pct']:5.1f}% | QSA_BlkRec@64={m['qsa_relu_block_rec_at_64_pct']:5.1f}% "
                f"| QSA_BlkRec@512={m['qsa_relu_block_rec_at_512_pct']:5.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
