#!/usr/bin/env python3
"""Experiment 1: Real Qwen4-35B-A3B FP32 Router Matmul Ablation + Exact Zipf KKT Extraction.

Measures on real Qwen4-35B-A3B-oQ4e-mtp (40 layers, 256 experts, top-8) under exclusive GPU lock:
  1. Router logit margin distribution (top8 - top9) across all 40 layers for:
     - BF16 router matmul (x_bf @ w_bf.T)
     - FP32 router matmul (x.astype(f32) @ w.astype(f32).T)
     Reporting p10, median, mean, exact-tie fraction (margin == 0), near-tie fraction (<= 1e-4).
  2. Exact routing & KL difference between oQ4e(BF16 router) and oQ4e(FP32 router).
  3. Joint Uniform 3-bit (oQ3e) experts AND Per-Expert Zipf KKT 3.20b experts under:
     - BF16 router (vs oQ4e_bf16)
     - FP32 router (vs oQ4e_fp32 AND cross-checked vs oQ4e_bf16)
     Reporting KL_frozen, KL_free, KL_flip, flip_share, flip_frac_set, flip_frac_slot, top1_flip.
  4. Exact offline expert-ID permutation bit-exact parity check (max_diff == 0.0).
  5. Paired ABBA latency micro-benchmark of BF16 vs FP32 router matmul ([B, 2048] @ [2048, 256]).
  6. Exports exact per-layer Zipf KKT indices (hot IDs, perm, inv_perm, n_hot, cal_pi, eval_pi)
     to zipf_kkt_indices.npz for Experiments 2 and 3.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_util as eu

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from fast_qwen4.hc import _linear_rows, hc_write
from fast_qwen4.model import load_qwen4_model
from fast_qwen4.tokenizer import Qwen4Tokenizer
from fast_shared.gdn_kernels import fused_swiglu


def route_qwen4_ablation(
    mlp,
    flat: mx.array,
    *,
    router_dtype: str = "bf16",
    forced_topk: mx.array | None = None,
    return_margin: bool = False,
):
    """Exact BF16 vs FP32 router matmul matching fast_qwen4.model.Qwen4SparseMoeBlock.route."""
    gate = mlp.gate
    w = gate.weight
    if router_dtype == "fp32":
        logits = flat.astype(mx.float32) @ w.astype(mx.float32).T
        if gate.get("bias") is not None:
            logits = logits + gate.bias.astype(mx.float32)
    else:
        logits = flat.astype(mx.bfloat16) @ w.astype(mx.bfloat16).T
        if gate.get("bias") is not None:
            logits = logits + gate.bias.astype(mx.bfloat16)

    probs = mx.softmax(logits, axis=-1, precise=True)
    if forced_topk is None:
        indices = mx.stop_gradient(
            mx.argpartition(probs, kth=-mlp.top_k, axis=-1)[..., -mlp.top_k :]
        )
    else:
        indices = forced_topk
    scores = mx.take_along_axis(probs, indices, axis=-1)
    if mlp.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    if return_margin:
        lf = logits.astype(mx.float32)
        top9 = mx.sort(
            mx.partition(lf, kth=-mlp.top_k - 1, axis=-1)[..., -mlp.top_k - 1 :],
            axis=-1,
        )
        margin = top9[:, 1] - top9[:, 0]
        return indices, scores, margin
    return indices, scores


def call_switch_uniform(switch_mlp, flat: mx.array, indices: mx.array) -> mx.array:
    order = mx.argsort(indices.reshape(-1))
    rhs = indices.reshape(-1)[order]
    lhs = order // indices.shape[-1]
    x_sorted = flat[lhs][:, None, :]
    gu = mx.gather_qmm(
        x_sorted,
        switch_mlp.gate_up_proj.weight,
        switch_mlp.gate_up_proj.scales,
        switch_mlp.gate_up_proj.get("biases"),
        lhs_indices=None,
        rhs_indices=rhs,
        sorted_indices=True,
        **switch_mlp.gate_up_proj.spec,
    )
    g, u = mx.split(gu, 2, axis=-1)
    dn = mx.gather_qmm(
        fused_swiglu(g, u),
        switch_mlp.down_proj.weight,
        switch_mlp.down_proj.scales,
        switch_mlp.down_proj.get("biases"),
        lhs_indices=None,
        rhs_indices=rhs,
        sorted_indices=True,
        **switch_mlp.down_proj.spec,
    )
    return dn[mx.argsort(order)].reshape(*indices.shape, flat.shape[-1])


class ZeroSyncPermutedDualSwitchGLU:
    """Zero-CPU-sync GPU-clamped dual-call SwitchGLU on offline-permuted [hot Q4 | cold Q3]."""

    def __init__(self, n_hot: int, hot_gu, hot_dn, cold_gu, cold_dn):
        self.n_hot = int(n_hot)
        self.n_cold = 256 - self.n_hot
        self.hot_gu = hot_gu
        self.hot_dn = hot_dn
        self.cold_gu = cold_gu
        self.cold_dn = cold_dn

    @staticmethod
    def _run_sorted(gu_t, dn_t, x_flat: mx.array, rhs_local: mx.array, tok_idx: mx.array) -> mx.array:
        order = mx.argsort(rhs_local)
        rhs_s = rhs_local[order]
        x_s = x_flat[tok_idx[order]][:, None, :]
        w_gu, s_gu, b_gu, sp_gu = gu_t
        w_dn, s_dn, b_dn, sp_dn = dn_t
        gu = mx.gather_qmm(x_s, w_gu, s_gu, b_gu, lhs_indices=None, rhs_indices=rhs_s, sorted_indices=True, **sp_gu)
        g, u = mx.split(gu, 2, axis=-1)
        dn = mx.gather_qmm(fused_swiglu(g, u), w_dn, s_dn, b_dn, lhs_indices=None, rhs_indices=rhs_s, sorted_indices=True, **sp_dn)
        return dn[mx.argsort(order)].squeeze(1)

    def __call__(self, flat: mx.array, indices: mx.array) -> mx.array:
        T_len, k = indices.shape
        flat_idx = indices.reshape(-1)
        tok_idx = mx.arange(T_len * k, dtype=mx.int32) // k
        if self.n_hot == 0:
            return self._run_sorted(self.cold_gu, self.cold_dn, flat, flat_idx, tok_idx).reshape(T_len, k, flat.shape[-1])
        if self.n_cold == 0:
            return self._run_sorted(self.hot_gu, self.hot_dn, flat, flat_idx, tok_idx).reshape(T_len, k, flat.shape[-1])
        is_hot = flat_idx < self.n_hot
        eid_hot = mx.where(is_hot, flat_idx, mx.zeros_like(flat_idx))
        eid_cold = mx.where(is_hot, mx.zeros_like(flat_idx), flat_idx - self.n_hot)
        y_hot = self._run_sorted(self.hot_gu, self.hot_dn, flat, eid_hot, tok_idx)
        y_cold = self._run_sorted(self.cold_gu, self.cold_dn, flat, eid_cold, tok_idx)
        out = mx.where(is_hot[:, None], y_hot, y_cold)
        return out.reshape(T_len, k, flat.shape[-1])


def forward_qwen4_custom(
    model,
    inputs: mx.array,
    ple_embeds: dict[int, mx.array],
    *,
    router_dtype: str = "bf16",
    forced_topk_by_layer: list[mx.array] | None = None,
    record_routing: bool = False,
    record_margins: bool = False,
    permuted_layers: list[ZeroSyncPermutedDualSwitchGLU] | None = None,
    inv_perm_mx: list[mx.array] | None = None,
) -> dict[str, Any]:
    c = model.config
    hidden = mx.tile(model.embed_tokens(inputs), (1, 1, c.hc_count))
    topk_list: list[mx.array] = []
    margins_list: list[mx.array] = []

    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            hidden = hidden + layer.ple(hidden, ple_embeds[i].astype(hidden.dtype), None)
        mixed, streams, gates = layer.attn_hyper_connection(hidden)
        branch = layer.linear_attn(mixed, None) if layer.is_linear else layer.self_attn(mixed, cache=None)
        hidden = hc_write(streams, branch, gates)

        mixed, streams, gates = layer.mlp_hyper_connection(hidden)
        flat = mixed.reshape(-1, mixed.shape[-1])
        ftk = None if forced_topk_by_layer is None else forced_topk_by_layer[i]
        if record_margins:
            indices, scores, mrg = route_qwen4_ablation(
                layer.mlp, flat, router_dtype=router_dtype, forced_topk=ftk, return_margin=True
            )
            margins_list.append(mrg)
        else:
            indices, scores = route_qwen4_ablation(
                layer.mlp, flat, router_dtype=router_dtype, forced_topk=ftk, return_margin=False
            )
        if record_routing:
            # Map permuted indices back to original expert IDs if inv_perm_mx is provided
            rec_idx = inv_perm_mx[i][indices] if inv_perm_mx is not None else indices
            topk_list.append(rec_idx)

        if permuted_layers is not None:
            y = permuted_layers[i](flat, indices)
        else:
            y = call_switch_uniform(layer.mlp.switch_mlp, flat, indices)

        shared = layer.mlp.shared_expert(flat)
        sg_raw = _linear_rows(layer.mlp.shared_expert_gate, flat)
        shared_gate = mx.sigmoid(sg_raw)
        if router_dtype == "fp32":
            routed = (y.astype(mx.float32) * scores.astype(mx.float32)[..., None]).sum(axis=-2)
            mlp_out = (routed + shared.astype(mx.float32) * shared_gate.astype(mx.float32)).astype(y.dtype).reshape(mixed.shape)
        else:
            routed = (y * scores.astype(y.dtype)[..., None]).sum(axis=-2)
            mlp_out = (routed + shared * shared_gate).reshape(mixed.shape)
        hidden = hc_write(streams, mlp_out, gates)
        if (i + 1) % 8 == 0:
            mx.async_eval(hidden)

    mixed_final = model.hyper_connection_mixer(hidden)
    to_eval = [mixed_final]
    if record_routing:
        to_eval.extend(topk_list)
    if record_margins:
        to_eval.extend(margins_list)
    mx.eval(*to_eval)
    return {"mixed_final": mixed_final, "topk": topk_list, "margins": margins_list}


def precompute_ref(model, batches, ple_batches, *, router_dtype: str, record_margins: bool = False):
    z_list, tk_list, tk_s_list, mrg_list = [], [], [], []
    for ids_b, ple_b in zip(batches, ple_batches):
        out = forward_qwen4_custom(
            model, ids_b, ple_b,
            router_dtype=router_dtype,
            record_routing=True,
            record_margins=record_margins,
        )
        hf = out["mixed_final"].reshape(-1, model.config.hidden_size)
        z = model.lm_head(hf).astype(mx.bfloat16)
        mx.eval(z)
        z_list.append(z)
        tk_list.append(out["topk"])
        tk_s_list.append([np.sort(np.asarray(t), axis=-1) for t in out["topk"]])
        if record_margins:
            mrg_list.append([np.asarray(m, dtype=np.float32) for m in out["margins"]])
    return z_list, tk_list, tk_s_list, mrg_list


def eval_against_ref(
    model,
    batches,
    ple_batches,
    ref_z_batches,
    ref_tk_batches,
    ref_tk_s_batches,
    *,
    router_dtype: str,
    frozen: bool,
    permuted_layers=None,
    perm_mx=None,
    inv_perm_mx=None,
    chunk_toks: int = 256,
) -> dict[str, float]:
    kl_sum, h2_sum, top1_sum, n_tok = 0.0, 0.0, 0.0, 0
    osc_max = 0.0
    set_flips, slot_flips, total_tok_layers = 0, 0, 0
    L = len(model.layers)

    for ids_b, ple_b, z_ref_flat, tk_ref, tk_ref_s in zip(
        batches, ple_batches, ref_z_batches, ref_tk_batches, ref_tk_s_batches
    ):
        if frozen:
            if perm_mx is not None:
                ftk = [perm_mx[l][tk_ref[l]] for l in range(L)]
            else:
                ftk = tk_ref
        else:
            ftk = None
        out = forward_qwen4_custom(
            model, ids_b, ple_b,
            router_dtype=router_dtype,
            forced_topk_by_layer=ftk,
            record_routing=(not frozen),
            permuted_layers=permuted_layers,
            inv_perm_mx=inv_perm_mx,
        )
        h_flat = out["mixed_final"].reshape(-1, model.config.hidden_size)
        N = int(h_flat.shape[0])
        for c0 in range(0, N, chunk_toks):
            c1 = min(N, c0 + chunk_toks)
            z_p = model.lm_head(h_flat[c0:c1])
            kl, h2, osc, t1f = eu.compute_kl_hellinger_osc_mlx(z_ref_flat[c0:c1], z_p)
            mx.eval(kl, h2, osc, t1f)
            kl_sum += float(mx.sum(kl).item())
            h2_sum += float(mx.sum(h2).item())
            top1_sum += float(mx.sum(t1f).item())
            osc_max = max(osc_max, float(mx.max(osc).item()))
            n_tok += (c1 - c0)

        if not frozen:
            tk_new = out["topk"]
            for l in range(L):
                a = tk_ref_s[l]
                b = np.sort(np.asarray(tk_new[l]), axis=-1)
                set_flips += int(np.sum(np.any(a != b, axis=-1)))
                matched = int(np.sum(np.any(a[:, :, None] == b[:, None, :], axis=-1)))
                slot_flips += (a.shape[0] * 8 - matched)
                total_tok_layers += a.shape[0]

    return {
        "kl": kl_sum / max(1, n_tok),
        "h2": h2_sum / max(1, n_tok),
        "osc_max": round(osc_max, 4),
        "top1_flip": round(top1_sum / max(1, n_tok), 5),
        "flip_frac_set": round(set_flips / max(1, total_tok_layers), 5) if not frozen else 0.0,
        "flip_frac_slot": round(slot_flips / max(1, total_tok_layers * 8), 5) if not frozen else 0.0,
    }


def summarize_margins(mrg_batches: list[list[np.ndarray]]) -> dict[str, Any]:
    L = len(mrg_batches[0])
    per_layer = []
    all_vals = []
    for l in range(L):
        m = np.concatenate([mb[l].ravel() for mb in mrg_batches])
        all_vals.append(m)
        per_layer.append({
            "layer": l,
            "p10": round(float(np.quantile(m, 0.10)), 6),
            "median": round(float(np.median(m)), 6),
            "mean": round(float(np.mean(m)), 6),
            "exact_tie_frac": round(float(np.mean(m == 0.0)), 5),
            "le_1e4_frac": round(float(np.mean(m <= 1e-4)), 5),
            "le_1ulp_bf16_frac": round(float(np.mean(m <= 0.03125)), 5),
        })
    cat = np.concatenate(all_vals)
    return {
        "global": {
            "n_token_layers": int(cat.size),
            "p10": round(float(np.quantile(cat, 0.10)), 6),
            "p25": round(float(np.quantile(cat, 0.25)), 6),
            "median": round(float(np.median(cat)), 6),
            "mean": round(float(np.mean(cat)), 6),
            "exact_tie_frac": round(float(np.mean(cat == 0.0)), 5),
            "le_1e4_frac": round(float(np.mean(cat <= 1e-4)), 5),
            "le_1ulp_bf16_frac": round(float(np.mean(cat <= 0.03125)), 5),
        },
        "per_layer": per_layer,
    }


def _slice_proj(ep, ids: np.ndarray):
    idx = mx.array(ids, dtype=mx.int32)
    w = mx.take(ep.weight, idx, axis=0)
    s = mx.take(ep.scales, idx, axis=0)
    b = mx.take(ep.get("biases"), idx, axis=0) if ep.get("biases") is not None else None
    mx.eval(w, s) if b is None else mx.eval(w, s, b)
    return (w, s, b, dict(ep.spec))


def main():
    t0_all = time.perf_counter()
    swap_start = eu.read_swap_mib()
    eu.OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Track 2 exact 40-layer single-layer KL_frozen profile
    t2_json = json.loads((eu.TRACK2_DIR / "qwen4_h2_h3_results.json").read_text())
    t2_profile = t2_json["h2_b_qwen4_40layer_and_zipf_kkt"]["single_layer_3bit_profile"]
    kl_frz_arr = np.array([r["kl_frozen"] for r in t2_profile], dtype=np.float64)
    expected_hot_counts = t2_json["h2_b_qwen4_40layer_and_zipf_kkt"]["joint_alloc_eval_heldout"]["per_expert_zipf_kkt_3.20b"]["hot_experts_per_layer"]

    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    items = eu.load_math500_stratified(24)
    cal_items, eval_items = items[:16], items[16:24]

    def encode_batches(item_list, batch_size=4, seq_len=128):
        rows = []
        for it in item_list:
            ids = tok.encode(eu.format_math500_cot_sequence(it))[:seq_len]
            if len(ids) < seq_len:
                ids = ids + [tok.endoftext_id] * (seq_len - len(ids))
            rows.append(ids)
        hosts = [np.asarray(rows[i : i + batch_size], dtype=np.int32) for i in range(0, len(rows), batch_size)]
        return [mx.array(h, dtype=mx.int32) for h in hosts], hosts

    cal_b4, cal_hosts = encode_batches(cal_items, 4, 128)
    eval_b4, eval_hosts = encode_batches(eval_items, 4, 128)

    results: dict[str, Any] = {
        "experiment": "exp1_fp32_router_ablation",
        "model": "Qwen4-35B-A3B-oQ4e-mtp",
        "checkpoint": str(eu.QWEN4_DIR),
        "n_cal_tokens": len(cal_items) * 128,
        "n_eval_tokens": len(eval_items) * 128,
    }

    with eu.gpu_lock("exp1_fp32_router_ablation") as lock_info:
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
        load_s = time.perf_counter() - t_ld
        results["load_sec"] = round(load_s, 3)
        results["mem_after_load"] = eu.mem_snapshot(swap_start)
        print(f"[Exp1] Loaded Qwen4-35B-A3B in {load_s:.2f}s | mem={results['mem_after_load']}", flush=True)

        try:
            L = len(model.layers)
            E = int(model.config.num_experts)

            def build_ple(hosts):
                out = []
                for h_arr in hosts:
                    d_p = {}
                    for li, table in model.ple_embeddings.items():
                        emb = table.lookup_cpu(h_arr)[0]
                        mx.eval(emb)
                        d_p[li] = emb
                    out.append(d_p)
                return out

            cal_ple = build_ple(cal_hosts)
            eval_ple = build_ple(eval_hosts)

            # 1. Precompute oQ4e baselines under BOTH BF16 router and FP32 router
            print("\n[Exp1.1] Recording oQ4e BF16 vs FP32 router margins across all 40 layers...", flush=True)
            z_q4_bf16, tk_q4_bf16, tks_q4_bf16, mrg_bf16 = precompute_ref(
                model, eval_b4, eval_ple, router_dtype="bf16", record_margins=True
            )
            z_q4_fp32, tk_q4_fp32, tks_q4_fp32, mrg_fp32 = precompute_ref(
                model, eval_b4, eval_ple, router_dtype="fp32", record_margins=True
            )

            mrg_bf16_sum = summarize_margins(mrg_bf16)
            mrg_fp32_sum = summarize_margins(mrg_fp32)
            results["margins_bf16_router"] = mrg_bf16_sum
            results["margins_fp32_router"] = mrg_fp32_sum

            # Measure oQ4e_bf16 vs oQ4e_fp32 divergence directly
            kl_s, h2_s, t1_s, n_t = 0.0, 0.0, 0.0, 0
            set_f, slot_f, tot_tl = 0, 0, 0
            for b_i in range(len(eval_b4)):
                N = int(z_q4_bf16[b_i].shape[0])
                for c0 in range(0, N, 256):
                    c1 = min(N, c0 + 256)
                    kl, h2, _, t1f = eu.compute_kl_hellinger_osc_mlx(z_q4_bf16[b_i][c0:c1], z_q4_fp32[b_i][c0:c1])
                    mx.eval(kl, h2, t1f)
                    kl_s += float(mx.sum(kl).item())
                    h2_s += float(mx.sum(h2).item())
                    t1_s += float(mx.sum(t1f).item())
                    n_t += (c1 - c0)
                for l in range(L):
                    a, b = tks_q4_bf16[b_i][l], tks_q4_fp32[b_i][l]
                    set_f += int(np.sum(np.any(a != b, axis=-1)))
                    matched = int(np.sum(np.any(a[:, :, None] == b[:, None, :], axis=-1)))
                    slot_f += (a.shape[0] * 8 - matched)
                    tot_tl += a.shape[0]
            results["oq4e_bf16_vs_fp32_router"] = {
                "kl": kl_s / max(1, n_t),
                "h2": h2_s / max(1, n_t),
                "top1_flip": round(t1_s / max(1, n_t), 5),
                "flip_frac_set": round(set_f / max(1, tot_tl), 5),
                "flip_frac_slot": round(slot_f / max(1, tot_tl * 8), 5),
            }
            print(
                f"  BF16 router margins: p10={mrg_bf16_sum['global']['p10']:.6f}, "
                f"med={mrg_bf16_sum['global']['median']:.6f}, "
                f"exact_tie={100*mrg_bf16_sum['global']['exact_tie_frac']:.2f}%, "
                f"<=1ULP={100*mrg_bf16_sum['global']['le_1ulp_bf16_frac']:.2f}%",
                flush=True,
            )
            print(
                f"  FP32 router margins: p10={mrg_fp32_sum['global']['p10']:.6f}, "
                f"med={mrg_fp32_sum['global']['median']:.6f}, "
                f"exact_tie={100*mrg_fp32_sum['global']['exact_tie_frac']:.2f}%, "
                f"<=1e-4={100*mrg_fp32_sum['global']['le_1e4_frac']:.2f}%",
                flush=True,
            )
            print(
                f"  oQ4e BF16 vs FP32 router: KL={results['oq4e_bf16_vs_fp32_router']['kl']:.5f}, "
                f"top1_flip={100*results['oq4e_bf16_vs_fp32_router']['top1_flip']:.2f}%, "
                f"set_flip={100*results['oq4e_bf16_vs_fp32_router']['flip_frac_set']:.2f}%, "
                f"slot_flip={100*results['oq4e_bf16_vs_fp32_router']['flip_frac_slot']:.2f}%",
                flush=True,
            )

            # 2. Router Matmul Micro-Benchmark (ABBA, chain_ops=32)
            print("\n[Exp1.2] Paired ABBA router matmul latency benchmark (BF16 vs FP32)...", flush=True)
            router_ws_bf16 = [model.layers[l].mlp.gate.weight.astype(mx.bfloat16) for l in range(L)]
            router_ws_fp32 = [w.astype(mx.float32) for w in router_ws_bf16]
            mx.eval(*router_ws_bf16, *router_ws_fp32)
            router_bench: dict[str, Any] = {}
            for tag, B_tok in [("B1", 1), ("B8", 8), ("T128", 128)]:
                mx.random.seed(42 + B_tok)
                x_bf = mx.random.normal((B_tok, 2048)).astype(mx.bfloat16)
                mx.eval(x_bf)

                def _fn_bf16(step):
                    w = router_ws_bf16[step % L]
                    return x_bf @ w.T

                def _fn_fp32_precast(step):
                    w = router_ws_fp32[step % L]
                    return x_bf.astype(mx.float32) @ w.T

                def _fn_fp32_onthefly(step):
                    w = router_ws_bf16[step % L]
                    return x_bf.astype(mx.float32) @ w.astype(mx.float32).T

                r_pre = eu.abba_bench(_fn_bf16, _fn_fp32_precast, chain_ops=40, warmup=3, iters=12, pairs=3)
                r_otf = eu.abba_bench(_fn_bf16, _fn_fp32_onthefly, chain_ops=40, warmup=3, iters=12, pairs=3)
                router_bench[tag] = {
                    "bf16_us_per_layer": r_pre["a_med_us"],
                    "fp32_precast_us_per_layer": r_pre["b_med_us"],
                    "fp32_precast_delta_us_per_layer": round(r_pre["b_med_us"] - r_pre["a_med_us"], 3),
                    "fp32_precast_delta_40layers_ms": round(40.0 * (r_pre["b_med_us"] - r_pre["a_med_us"]) / 1000.0, 4),
                    "fp32_precast_ratio": r_pre["ratio_b_over_a"],
                    "fp32_onthefly_us_per_layer": r_otf["b_med_us"],
                    "fp32_onthefly_delta_us_per_layer": round(r_otf["b_med_us"] - r_otf["a_med_us"], 3),
                    "fp32_onthefly_delta_40layers_ms": round(40.0 * (r_otf["b_med_us"] - r_otf["a_med_us"]) / 1000.0, 4),
                    "fp32_onthefly_ratio": r_otf["ratio_b_over_a"],
                }
                print(
                    f"  Router {tag:4s}: BF16={r_pre['a_med_us']:.2f} us/L | "
                    f"FP32(precast)={r_pre['b_med_us']:.2f} us/L (delta={router_bench[tag]['fp32_precast_delta_40layers_ms']:+.3f} ms/40L) | "
                    f"FP32(cast)={r_otf['b_med_us']:.2f} us/L (delta={router_bench[tag]['fp32_onthefly_delta_40layers_ms']:+.3f} ms/40L)",
                    flush=True,
                )
            results["router_latency_abba"] = router_bench
            del router_ws_bf16, router_ws_fp32
            mx.clear_cache()

            # 3. Extract exact Zipf KKT calibration frequencies & expert_D (matches Track 2 100%)
            print("\n[Exp1.3] Computing exact calibration Zipf traffic & Per-Expert KKT indices...", flush=True)
            cal_counts = np.zeros((L, E), dtype=np.float64)
            for ids_b, ple_b in zip(cal_b4, cal_ple):
                o = forward_qwen4_custom(model, ids_b, ple_b, router_dtype="bf16", record_routing=True)
                for l in range(L):
                    np.add.at(cal_counts[l], np.asarray(o["topk"][l]).ravel(), 1.0)
            cal_pi = cal_counts / float(len(cal_items) * 128)

            eval_counts = np.zeros((L, E), dtype=np.float64)
            for b_i in range(len(eval_b4)):
                for l in range(L):
                    np.add.at(eval_counts[l], tks_q4_bf16[b_i][l].ravel(), 1.0)
            eval_pi = eval_counts / float(len(eval_items) * 128)

            expert_D = np.zeros((L, E), dtype=np.float64)
            for l in range(L):
                sw = model.layers[l].mlp.switch_mlp
                s_gu = sw.gate_up_proj.scales.astype(mx.float32)
                s_dn = sw.down_proj.scales.astype(mx.float32)
                d_exp = (mx.sum(mx.square(15.0 * s_gu), axis=(1, 2)) + mx.sum(mx.square(15.0 * s_dn), axis=(1, 2))) / 12.0
                mx.eval(d_exp)
                expert_D[l] = np.asarray(d_exp, dtype=np.float64)

            D_norm = expert_D / np.maximum(np.mean(expert_D, axis=1, keepdims=True), 1e-12)
            score_exp_kkt = (cal_pi / 8.0) * kl_frz_arr[:, None] * D_norm
            K_exp_4b = 8 * E  # 2,048 of 10,240 experts = exact 3.20 bpw
            flat_hot_kkt = np.argsort(score_exp_kkt.ravel())[-K_exp_4b:]
            hot_by_layer_kkt = [
                np.sort((flat_hot_kkt[flat_hot_kkt // E == l] % E).astype(np.int32))
                for l in range(L)
            ]
            hot_counts = [int(h.size) for h in hot_by_layer_kkt]
            exact_match_track2 = (hot_counts == expected_hot_counts)
            print(f"  Exact match with Track 2 hot_experts_per_layer: {exact_match_track2}", flush=True)
            if not exact_match_track2:
                print(f"    got:      {hot_counts[:10]}...", flush=True)
                print(f"    expected: {expected_hot_counts[:10]}...", flush=True)

            # Build offline permutation arrays: new_to_old[l, new_id] = old_id; old_to_new[l, old_id] = new_id
            # Hot experts occupy [0, n_hot[l]), cold experts occupy [n_hot[l], 256)
            new_to_old = np.zeros((L, E), dtype=np.int32)
            old_to_new = np.zeros((L, E), dtype=np.int32)
            for l in range(L):
                hot_ids = hot_by_layer_kkt[l]
                hot_mask = np.zeros(E, dtype=bool)
                hot_mask[hot_ids] = True
                cold_ids = np.where(~hot_mask)[0].astype(np.int32)
                order = np.concatenate([hot_ids, cold_ids])
                new_to_old[l] = order
                old_to_new[l, order] = np.arange(E, dtype=np.int32)

            np.savez(
                eu.OUT_DIR / "zipf_kkt_indices.npz",
                n_hot=np.array(hot_counts, dtype=np.int32),
                new_to_old=new_to_old,
                old_to_new=old_to_new,
                cal_pi=cal_pi,
                eval_pi=eval_pi,
                kl_frozen_layer=kl_frz_arr,
                expert_D=expert_D,
            )
            results["zipf_kkt_extraction"] = {
                "n_hot_total": int(sum(hot_counts)),
                "exact_match_track2": exact_match_track2,
                "hot_experts_per_layer": hot_counts,
            }

            # 4. Bit-Exact Offline Permutation Verification on Layer 24 (peak sensitivity layer)
            print("\n[Exp1.4] Verifying bit-exact offline permutation invariance on Layer 24...", flush=True)
            l_test = 24
            mlp_test = model.layers[l_test].mlp
            mx.random.seed(123)
            x_perm_test = mx.random.normal((16, 2048)).astype(mx.bfloat16)
            idx_orig, sc_orig = route_qwen4_ablation(mlp_test, x_perm_test, router_dtype="bf16")
            y_orig = call_switch_uniform(mlp_test.switch_mlp, x_perm_test, idx_orig)
            out_orig = (y_orig * sc_orig.astype(y_orig.dtype)[..., None]).sum(axis=-2)
            mx.eval(idx_orig, sc_orig, out_orig)

            # Permute gate rows and switch_mlp experts by new_to_old[l_test]
            n2o_mx = mx.array(new_to_old[l_test], dtype=mx.int32)
            o2n_mx = mx.array(old_to_new[l_test], dtype=mx.int32)
            w_gate_perm = mx.take(mlp_test.gate.weight, n2o_mx, axis=0)
            logits_perm = x_perm_test @ w_gate_perm.T
            probs_perm = mx.softmax(logits_perm, axis=-1, precise=True)
            idx_perm = mx.argpartition(probs_perm, kth=-8, axis=-1)[..., -8:]
            sc_perm = mx.take_along_axis(probs_perm, idx_perm, axis=-1)
            sc_perm = sc_perm / sc_perm.sum(axis=-1, keepdims=True)
            # Check expert set equivalence (map back via n2o)
            idx_perm_orig = n2o_mx[idx_perm]
            mx.eval(idx_perm_orig, sc_perm)
            # Compare routed weighted output using permuted weights
            # Note: order of top-8 in argpartition can differ when ties exist, so compare sorted set + weighted sum!
            w_gu_p = mx.take(mlp_test.switch_mlp.gate_up_proj.weight, n2o_mx, axis=0)
            s_gu_p = mx.take(mlp_test.switch_mlp.gate_up_proj.scales, n2o_mx, axis=0)
            b_gu_p = mx.take(mlp_test.switch_mlp.gate_up_proj.biases, n2o_mx, axis=0)
            w_dn_p = mx.take(mlp_test.switch_mlp.down_proj.weight, n2o_mx, axis=0)
            s_dn_p = mx.take(mlp_test.switch_mlp.down_proj.scales, n2o_mx, axis=0)
            b_dn_p = mx.take(mlp_test.switch_mlp.down_proj.biases, n2o_mx, axis=0)
            # Use exact mapped indices for projection parity check
            idx_mapped = o2n_mx[idx_orig]
            order_p = mx.argsort(idx_mapped.reshape(-1))
            rhs_p = idx_mapped.reshape(-1)[order_p]
            lhs_p = order_p // 8
            gu_p = mx.gather_qmm(x_perm_test[lhs_p][:, None, :], w_gu_p, s_gu_p, b_gu_p, lhs_indices=None, rhs_indices=rhs_p, sorted_indices=True, **mlp_test.switch_mlp.gate_up_proj.spec)
            gp, up = mx.split(gu_p, 2, axis=-1)
            dn_p = mx.gather_qmm(fused_swiglu(gp, up), w_dn_p, s_dn_p, b_dn_p, lhs_indices=None, rhs_indices=rhs_p, sorted_indices=True, **mlp_test.switch_mlp.down_proj.spec)
            y_perm_mapped = dn_p[mx.argsort(order_p)].reshape(16, 8, 2048)
            out_perm_mapped = (y_perm_mapped * sc_orig.astype(y_perm_mapped.dtype)[..., None]).sum(axis=-2)
            # Also check logits exact bit equality after inverse permutation
            logits_orig = x_perm_test @ mlp_test.gate.weight.T
            logits_unperm = mx.take(logits_perm, o2n_mx, axis=-1)
            mx.eval(y_perm_mapped, out_perm_mapped, logits_orig, logits_unperm)
            logit_max_diff = float(mx.max(mx.abs(logits_orig.astype(mx.float32) - logits_unperm.astype(mx.float32))).item())
            proj_max_diff = float(mx.max(mx.abs(y_orig.astype(mx.float32) - y_perm_mapped.astype(mx.float32))).item())
            out_max_diff = float(mx.max(mx.abs(out_orig.astype(mx.float32) - out_perm_mapped.astype(mx.float32))).item())
            results["offline_permutation_parity"] = {
                "layer": l_test,
                "logit_max_abs_diff": logit_max_diff,
                "expert_proj_max_abs_diff": proj_max_diff,
                "routed_sum_max_abs_diff": out_max_diff,
                "bit_exact": (logit_max_diff == 0.0 and proj_max_diff == 0.0 and out_max_diff == 0.0),
            }
            print(
                f"  Permutation parity L{l_test}: logit_diff={logit_max_diff:.1e}, "
                f"proj_diff={proj_max_diff:.1e}, out_diff={out_max_diff:.1e}",
                flush=True,
            )
            del w_gate_perm, w_gu_p, s_gu_p, b_gu_p, w_dn_p, s_dn_p, b_dn_p
            mx.clear_cache()

            # 5. Save hot Q4 slices for Per-Expert Zipf KKT, then quantize all 40 layers to Q3_g64
            print("\n[Exp1.5] Converting experts to Q3_g64 (retaining 2,048 hot Q4 slices)...", flush=True)
            saved_hot_q4: list[tuple[Any, Any] | None] = [None] * L
            for l in range(L):
                sw = model.layers[l].mlp.switch_mlp
                hot_ids = hot_by_layer_kkt[l]
                if hot_ids.size > 0:
                    saved_hot_q4[l] = (
                        _slice_proj(sw.gate_up_proj, hot_ids),
                        _slice_proj(sw.down_proj, hot_ids),
                    )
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

            results["mem_after_q3_convert"] = eu.mem_snapshot(swap_start)
            print(f"  Converted all 40 layers to Q3_g64 | mem={results['mem_after_q3_convert']}", flush=True)

            # 6. Evaluate Joint Uniform 3-bit under BF16 router vs FP32 router!
            print("\n[Exp1.6] Evaluating Joint Uniform 3-bit (oQ3e): BF16 router vs FP32 router...", flush=True)
            u3_bf16_frz = eval_against_ref(model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16, router_dtype="bf16", frozen=True)
            u3_bf16_free = eval_against_ref(model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16, router_dtype="bf16", frozen=False)

            u3_fp32_frz = eval_against_ref(model, eval_b4, eval_ple, z_q4_fp32, tk_q4_fp32, tks_q4_fp32, router_dtype="fp32", frozen=True)
            u3_fp32_free = eval_against_ref(model, eval_b4, eval_ple, z_q4_fp32, tk_q4_fp32, tks_q4_fp32, router_dtype="fp32", frozen=False)
            # Cross-check: oQ3e(FP32 router) against oQ4e(BF16 router) too!
            u3_fp32_vs_bf16ref_free = eval_against_ref(model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16, router_dtype="fp32", frozen=False)

            def _pack_pair(frz, free):
                kflip = free["kl"] - frz["kl"]
                return {
                    "kl_frozen": frz["kl"],
                    "kl_free": free["kl"],
                    "kl_flip": kflip,
                    "flip_share": round(kflip / max(free["kl"], 1e-15), 4),
                    "flip_frac_set": free["flip_frac_set"],
                    "flip_frac_slot": free["flip_frac_slot"],
                    "top1_flip_free": free["top1_flip"],
                    "h2_free": free["h2"],
                }

            res_u3_bf16 = _pack_pair(u3_bf16_frz, u3_bf16_free)
            res_u3_fp32 = _pack_pair(u3_fp32_frz, u3_fp32_free)
            print(
                f"  Uniform 3b | BF16 router (vs oQ4e_bf16): KL_free={res_u3_bf16['kl_free']:.5f} "
                f"(frz={res_u3_bf16['kl_frozen']:.5f}, flip={res_u3_bf16['kl_flip']:.5f} [{100*res_u3_bf16['flip_share']:.1f}%]), "
                f"set_ff={100*res_u3_bf16['flip_frac_set']:.2f}%, slot_ff={100*res_u3_bf16['flip_frac_slot']:.2f}%, top1={100*res_u3_bf16['top1_flip_free']:.2f}%",
                flush=True,
            )
            print(
                f"  Uniform 3b | FP32 router (vs oQ4e_fp32): KL_free={res_u3_fp32['kl_free']:.5f} "
                f"(frz={res_u3_fp32['kl_frozen']:.5f}, flip={res_u3_fp32['kl_flip']:.5f} [{100*res_u3_fp32['flip_share']:.1f}%]), "
                f"set_ff={100*res_u3_fp32['flip_frac_set']:.2f}%, slot_ff={100*res_u3_fp32['flip_frac_slot']:.2f}%, top1={100*res_u3_fp32['top1_flip_free']:.2f}%",
                flush=True,
            )
            print(
                f"  Uniform 3b | FP32 router (vs oQ4e_bf16): KL_free={u3_fp32_vs_bf16ref_free['kl']:.5f}, "
                f"top1={100*u3_fp32_vs_bf16ref_free['top1_flip']:.2f}%",
                flush=True,
            )

            # 7. Also evaluate Offline-Permuted Zero-Sync Per-Expert Zipf KKT 3.20b under BF16 vs FP32 router!
            print("\n[Exp1.7] Evaluating Offline-Permuted Per-Expert Zipf KKT 3.20b: BF16 vs FP32 router...", flush=True)
            perm_layers: list[ZeroSyncPermutedDualSwitchGLU] = []
            orig_gates = []
            perm_mx_list = []
            inv_perm_mx_list = []
            for l in range(L):
                sw = model.layers[l].mlp.switch_mlp
                n_hot = hot_counts[l]
                cold_ids = new_to_old[l, n_hot:]
                cold_gu = _slice_proj(sw.gate_up_proj, cold_ids) if cold_ids.size > 0 else None
                cold_dn = _slice_proj(sw.down_proj, cold_ids) if cold_ids.size > 0 else None
                # Free the full Q3 projection immediately after slicing cold experts to keep OS peak < 25 GiB!
                sw.gate_up_proj.weight = mx.zeros((1,), dtype=mx.uint32)
                sw.gate_up_proj.scales = mx.zeros((1,), dtype=mx.bfloat16)
                sw.gate_up_proj.biases = mx.zeros((1,), dtype=mx.bfloat16)
                sw.down_proj.weight = mx.zeros((1,), dtype=mx.uint32)
                sw.down_proj.scales = mx.zeros((1,), dtype=mx.bfloat16)
                sw.down_proj.biases = mx.zeros((1,), dtype=mx.bfloat16)
                hot_gu, hot_dn = saved_hot_q4[l] if n_hot > 0 else (None, None)
                saved_hot_q4[l] = None
                perm_layers.append(ZeroSyncPermutedDualSwitchGLU(n_hot, hot_gu, hot_dn, cold_gu, cold_dn))
                if (l + 1) % 8 == 0:
                    mx.clear_cache()

                # Permute router rows offline to match [hot | cold]!
                orig_gates.append(model.layers[l].mlp.gate.weight)
                n2o_mx = mx.array(new_to_old[l], dtype=mx.int32)
                o2n_mx = mx.array(old_to_new[l], dtype=mx.int32)
                model.layers[l].mlp.gate.weight = mx.take(orig_gates[l], n2o_mx, axis=0)
                mx.eval(model.layers[l].mlp.gate.weight)
                perm_mx_list.append(o2n_mx)
                inv_perm_mx_list.append(n2o_mx)
            del saved_hot_q4
            mx.clear_cache()

            pe_bf16_frz = eval_against_ref(
                model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16,
                router_dtype="bf16", frozen=True,
                permuted_layers=perm_layers, perm_mx=perm_mx_list, inv_perm_mx=inv_perm_mx_list,
            )
            pe_bf16_free = eval_against_ref(
                model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16,
                router_dtype="bf16", frozen=False,
                permuted_layers=perm_layers, perm_mx=perm_mx_list, inv_perm_mx=inv_perm_mx_list,
            )
            pe_fp32_frz = eval_against_ref(
                model, eval_b4, eval_ple, z_q4_fp32, tk_q4_fp32, tks_q4_fp32,
                router_dtype="fp32", frozen=True,
                permuted_layers=perm_layers, perm_mx=perm_mx_list, inv_perm_mx=inv_perm_mx_list,
            )
            pe_fp32_free = eval_against_ref(
                model, eval_b4, eval_ple, z_q4_fp32, tk_q4_fp32, tks_q4_fp32,
                router_dtype="fp32", frozen=False,
                permuted_layers=perm_layers, perm_mx=perm_mx_list, inv_perm_mx=inv_perm_mx_list,
            )
            pe_fp32_vs_bf16ref_free = eval_against_ref(
                model, eval_b4, eval_ple, z_q4_bf16, tk_q4_bf16, tks_q4_bf16,
                router_dtype="fp32", frozen=False,
                permuted_layers=perm_layers, perm_mx=perm_mx_list, inv_perm_mx=inv_perm_mx_list,
            )

            res_pe_bf16 = _pack_pair(pe_bf16_frz, pe_bf16_free)
            res_pe_fp32 = _pack_pair(pe_fp32_frz, pe_fp32_free)
            print(
                f"  Zipf-KKT 3.2b | BF16 router (vs oQ4e_bf16): KL_free={res_pe_bf16['kl_free']:.5f} "
                f"(frz={res_pe_bf16['kl_frozen']:.5f}, flip={res_pe_bf16['kl_flip']:.5f} [{100*res_pe_bf16['flip_share']:.1f}%]), "
                f"set_ff={100*res_pe_bf16['flip_frac_set']:.2f}%, slot_ff={100*res_pe_bf16['flip_frac_slot']:.2f}%, top1={100*res_pe_bf16['top1_flip_free']:.2f}%",
                flush=True,
            )
            print(
                f"  Zipf-KKT 3.2b | FP32 router (vs oQ4e_fp32): KL_free={res_pe_fp32['kl_free']:.5f} "
                f"(frz={res_pe_fp32['kl_frozen']:.5f}, flip={res_pe_fp32['kl_flip']:.5f} [{100*res_pe_fp32['flip_share']:.1f}%]), "
                f"set_ff={100*res_pe_fp32['flip_frac_set']:.2f}%, slot_ff={100*res_pe_fp32['flip_frac_slot']:.2f}%, top1={100*res_pe_fp32['top1_flip_free']:.2f}%",
                flush=True,
            )
            print(
                f"  Zipf-KKT 3.2b | FP32 router (vs oQ4e_bf16): KL_free={pe_fp32_vs_bf16ref_free['kl']:.5f}, "
                f"top1={100*pe_fp32_vs_bf16ref_free['top1_flip']:.2f}%",
                flush=True,
            )

            results["joint_quant_router_ablation"] = {
                "uniform_3b_bf16_router_vs_oq4e_bf16": res_u3_bf16,
                "uniform_3b_fp32_router_vs_oq4e_fp32": res_u3_fp32,
                "uniform_3b_fp32_router_vs_oq4e_bf16": u3_fp32_vs_bf16ref_free,
                "per_expert_kkt_3.20b_bf16_router_vs_oq4e_bf16": res_pe_bf16,
                "per_expert_kkt_3.20b_fp32_router_vs_oq4e_fp32": res_pe_fp32,
                "per_expert_kkt_3.20b_fp32_router_vs_oq4e_bf16": pe_fp32_vs_bf16ref_free,
            }

            del perm_layers, orig_gates, z_q4_bf16, z_q4_fp32
            gc.collect()
            mx.clear_cache()
            results["mem_end"] = eu.mem_snapshot(swap_start)
            results["total_wall_sec"] = round(time.perf_counter() - t0_all, 2)
        finally:
            model.close()
            del model
            gc.collect()
            mx.clear_cache()

    results["lock_info"] = lock_info
    out_path = eu.OUT_DIR / "exp1_fp32_router_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Exp1] Complete in {results['total_wall_sec']}s | peak_os={results['mem_end']['peak_phys_footprint_gib']:.2f} GiB | Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
