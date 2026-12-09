"""End-to-end MixQuant/QEP Sequential GPTQ Calibrator for Gemma-4 Checkpoints (`fs-m8nv`, `fs-9q0e`).

Lazy-loaded by `fast_gemma4.packager` ONLY when `--gptq-sequential` runs on a real Gemma-4
checkpoint with `tokenizer.json`, preserving zero-MLX pure-CPU behavior for normal packaging.
Propagates quantized upstream activations layer-by-layer through `FastGemma4Model`, applying
damped MixQuant/QEP cross-layer drift compensation (`qep_alpha=0.25` default) and bit-exact
MLX `uint32` packing (`repack_max_err == 0.0`).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.gptq_mlx_packer import (
    DEFAULT_GPTQ_DAMP_RATIO,
    compute_mixquant_qep_target,
    quantize_gptq_linear,
)

from .model import (
    FastGemma4Model,
    _fuse_linears,
    _select_sdpa_mask,
    fused_geglu_split,
    fused_norm_add_norm,
    fused_ple_geglu_indexed,
    fused_q_norm_rope_ragged,
    fused_qkv_packed_norm_rope_ragged,
    fused_res_rms_norm,
)
from .packager import RawTensor, f32_to_bf16_u16

DEFAULT_CAL_PROMPTS: tuple[str, ...] = (
    "Solve step by step: A train travels 180 km at 60 km/h and returns at 90 km/h. What is the average speed for the entire round trip? Explain harmonic mean carefully.",
    "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Show the completing-the-square factorization cleanly.",
    "Compute the definite integral from 0 to pi/2 of sin^3(x) cos^2(x) dx using u-substitution and verify by differentiating the antiderivative.",
    "Prove that for all integers k >= 1, 7^k - 2^k is divisible by 5 using mathematical induction and modular arithmetic.",
    "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals in O(n log n) time with type hints.",
    "Implement an LRU cache in Python using `collections.OrderedDict` supporting O(1) `get(key)` and `put(key, value)` with capacity eviction.",
    "Write a clean SQL query using a CTE and window function `ROW_NUMBER()` to select the top 3 highest-revenue products per category from table `sales(category, product_id, revenue)`.",
    "Explain how Python's asyncio event loop schedules coroutines, Tasks, and Futures, and write a bounded semaphore worker pool fetching 50 URLs with concurrency 8.",
    'Extract structured JSON with keys `vendor`, `invoice_id`, `total_usd`, `line_items` from: "Invoice #INV-8841 from Northstar Cloud LLC dated 2026-04-12. Items: 4x GPU Node @ $310.00, 1x Support Plan @ $180.00. Grand Total: $1,420.00."',
    'Convert the following API call request into a JSON tool call `{"name": "create_calendar_event", "arguments": {...}}`: Schedule a 45-minute architecture review with Dana and Priya next Tuesday at 2:30 PM Eastern in Room 4B.',
    'Parse this shipping manifest into strict JSON with `carrier`, `tracking`, `weight_kg`, `destination_city`: "FedEx Priority #794612098812 — 14.6 kg — Deliver to Austin, TX 78701 before 10:30 AM."',
    'Return ONLY valid JSON matching schema `{"patient_age": int, "medications": [str], "allergies": [str]}` for: "58-year-old male taking lisinopril 10mg daily and metformin 500mg BID; documented penicillin allergy."',
    "Summarize the architectural trade-offs between LSM-trees and B+ trees for write-heavy time-series storage engines, covering write amplification, compaction, and range scans.",
    "Explain why uniform affine quantization suffers higher quantization error on heavy-tailed weight matrices than on Gaussian matrices, and how group-wise scaling mitigates outliers.",
    "Describe the difference between sliding-window local attention and full global attention in hybrid transformer architectures, focusing on KV-cache memory scaling.",
    "Outline the clinical workflow for triaging acute chest pain in an emergency department, distinguishing ECG findings, serial troponin kinetics, and risk stratification scores.",
)


def load_cal_prompts(path: str | Path | None = None) -> list[str]:
    """Load calibration prompt strings from JSON/JSONL file, or return the 16-prompt 4-domain default."""
    if path is None:
        return list(DEFAULT_CAL_PROMPTS)
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        obj = json.loads(text)
        return [str(x["prompt"] if isinstance(x, dict) else x) for x in obj]
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out.append(str(obj["prompt"] if isinstance(obj, dict) else obj))
    return out


def _ql_to_raw_tuple(ql: nn.QuantizedLinear, bits: int) -> tuple[RawTensor, RawTensor, RawTensor, int]:
    mx.eval(ql.weight, ql.scales, ql.biases)  # guard: allow-eval
    w_np = np.ascontiguousarray(np.asarray(ql.weight, dtype=np.uint32), dtype=np.dtype("<u4"))
    s_f32 = np.asarray(ql.scales.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    b_f32 = np.asarray(ql.biases.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    s_u16 = np.ascontiguousarray(f32_to_bf16_u16(s_f32), dtype=np.dtype("<u2"))
    b_u16 = np.ascontiguousarray(f32_to_bf16_u16(b_f32), dtype=np.dtype("<u2"))
    return (
        RawTensor(dtype="U32", shape=tuple(int(d) for d in w_np.shape), array=w_np),
        RawTensor(dtype="BF16", shape=tuple(int(d) for d in s_u16.shape), array=s_u16),
        RawTensor(dtype="BF16", shape=tuple(int(d) for d in b_u16.shape), array=b_u16),
        int(bits),
    )


def _lookup_bits(
    prefix: str,
    bits_map: Mapping[str, int],
    *,
    default_bits: int,
) -> int | None:
    """Resolve explicit bitwidth override for a module prefix (returns None if not targeted)."""
    if prefix in bits_map:
        return int(bits_map[prefix])
    for strip in ("language_model.model.", "model."):
        if prefix.startswith(strip):
            short = prefix[len(strip) :]
            if short in bits_map:
                return int(bits_map[short])
    return int(default_bits)


def _split_fused_linear_f32(lin: nn.Module, splits: Sequence[int]) -> list[np.ndarray]:
    """Slice a fused BF16 `nn.Linear` weight `[sum(splits), in_d]` into float32 NumPy blocks."""
    w_f32 = lin.weight.astype(mx.float32)  # guard: allow-fp32
    mx.eval(w_f32)  # guard: allow-eval
    w_np = np.asarray(w_f32, dtype=np.float32)
    out: list[np.ndarray] = []
    off = 0
    for sz in splits:
        out.append(w_np[off : off + sz].copy())
        off += sz
    return out


def calibrate_gemma4_gptq_sequential(
    src_dir: str | Path,
    *,
    module_bits_override: Mapping[str, int] | None = None,
    default_bits: int = 3,
    group_size: int = 64,
    qep_alpha: float = 0.25,
    qep_damp_ratio: float = 0.05,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    prompts: Sequence[str] | None = None,
    seq_len: int = 64,
    max_layers: int | None = None,
    warn_underdetermined: bool = True,
    deduplicate_shared_prefix: bool = True,
) -> tuple[dict[str, tuple[RawTensor, RawTensor, RawTensor, int]], dict[str, Any]]:
    """Run MixQuant/QEP sequential quantized-upstream GPTQ on a Gemma-4 checkpoint.

    Returns `(prequantized_modules, summary)` where `prequantized_modules` maps exact
    safetensors module prefixes (e.g. `language_model.model.layers.0.mlp.gate_proj`) to
    `(weight_u32, scales_bf16, biases_bf16, bits)` `RawTensor` tuples ready for `pack_checkpoint_dir`.
    """
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    sdir = Path(src_dir)
    tok = Tokenizer.from_file(str(sdir / "tokenizer.json"))
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0
    cal_prompts = list(prompts) if prompts is not None else list(DEFAULT_CAL_PROMPTS)

    rows: list[list[int]] = []
    for p in cal_prompts:
        ids = list(tok.encode(p, add_special_tokens=True).ids)
        if len(ids) >= seq_len:
            ids = ids[:seq_len]
        else:
            ids = ids + [pad_id] * (seq_len - len(ids))
        rows.append(ids)
    cal_toks = mx.array(np.asarray(rows, dtype=np.int32), dtype=mx.int32)

    model = FastGemma4Model(model_dir=sdir, ple_mmap=False, use_mpp=False, mlp_dtype="quantized")
    model.use_mpp = False
    model.mlp_dtype_name = "quantized"
    for ld in model.layers:
        for mk in ("w_g", "w_u", "w_gu", "w_dn"):
            ld.pop(mk, None)

    # Detect safetensors key prefix (`language_model.model.` vs `model.`)
    from .packager import inspect_safetensors_headers

    hdrs = inspect_safetensors_headers(sdir)
    base_prefix = "language_model.model" if any(k.startswith("language_model.model.") for k in hdrs) else "model"
    bits_map = dict(module_bits_override or {})

    B, L = int(cal_toks.shape[0]), int(cal_toks.shape[1])
    dedup_flat_idx: mx.array | None = None
    shared_pfx_toks = 0
    if deduplicate_shared_prefix and B > 1:
        from fast_shared.mixed_bit_calibrator import build_prefix_dedup_mask

        dedup_mask_2d, shared_pfx_toks = build_prefix_dedup_mask(rows)
        if shared_pfx_toks > 0:
            kept_flat = np.flatnonzero(dedup_mask_2d.reshape(-1)).astype(np.int32)
            dedup_flat_idx = mx.array(kept_flat, dtype=mx.int32)
    off_b = mx.zeros((B,), dtype=mx.int32)
    h_fp, pli = model._compute_embed_and_pli(cal_toks)
    x_fp_in = mx.fast.rms_norm(h_fp, model.layers[0]["w_in"], model.eps)
    mx.eval(h_fp, pli, x_fp_in)  # guard: allow-eval
    h_hat = h_fp
    x_hat_in = x_fp_in

    kv_fp: dict[int, tuple[mx.array, mx.array]] = {}
    kv_hat: dict[int, tuple[mx.array, mx.array]] = {}
    masks: dict[tuple[str, int], Any] = {}

    prequantized: dict[str, tuple[RawTensor, RawTensor, RawTensor, int]] = {}
    max_repack_err = 0.0
    n_underdetermined = 0
    n_layers_run = min(model.num_layers, int(max_layers)) if max_layers is not None else model.num_layers

    def _quant_one(
        prefix: str,
        w0_np: np.ndarray,
        x_hat_3d: mx.array,
        x_fp_3d: mx.array,
    ) -> nn.QuantizedLinear:
        nonlocal max_repack_err, n_underdetermined
        bits = _lookup_bits(prefix, bits_map, default_bits=default_bits) or int(default_bits)
        xh = x_hat_3d.reshape(-1, int(x_hat_3d.shape[-1])).astype(mx.float32)  # guard: allow-fp32
        xf = x_fp_3d.reshape(-1, int(x_fp_3d.shape[-1])).astype(mx.float32)  # guard: allow-fp32
        if dedup_flat_idx is not None:
            xh = mx.take(xh, dedup_flat_idx, axis=0)
            xf = mx.take(xf, dedup_flat_idx, axis=0)
        w_target, _ = compute_mixquant_qep_target(
            w0_np, xh, xf, alpha=qep_alpha, qep_damp_ratio=qep_damp_ratio
        )
        ql, st = quantize_gptq_linear(
            w_target,
            xh,
            bits=bits,
            group_size=group_size,
            act_dtype=model.act_dtype,
            damp_ratio=damp_ratio,
            drq_beta=drq_beta,
            warn_underdetermined=warn_underdetermined,
        )
        max_repack_err = max(max_repack_err, float(st["repack_max_err"]))
        if st.get("n_cal_underdetermined"):
            n_underdetermined += 1
        prequantized[prefix] = _ql_to_raw_tuple(ql, bits)
        return ql

    for i in range(n_layers_run):
        l = model.layers[i]
        lp = f"{base_prefix}.layers.{i}"
        D = l["head_dim"]
        n_q = l.get("n_q_heads", getattr(model, "n_q_heads", 8))
        n_kv = l.get("n_kv_heads", getattr(model, "n_kv_heads", 1))
        mk = ("full" if l["is_full"] else "swa", L)
        if mk not in masks:
            masks[mk] = _select_sdpa_mask(
                L,
                0,
                is_full=bool(l["is_full"]),
                window_size=(None if l["is_full"] else model.window_size),
                dtype=model.act_dtype,
            )

        # 1. Teacher FP pass through layer i (capture all intra-layer teacher inputs)
        if not l["is_shared"]:
            qkv_fp = l["qkv_proj"](x_fp_in)
            q_fp, k_fp, v_fp = fused_qkv_packed_norm_rope_ragged(
                qkv_fp, l["w_qn"], l["w_kn"], l["inv_freq"], off_b, model.eps, n_q=n_q, n_kv=n_kv
            )
            kv_fp[i] = (k_fp, v_fp)
        else:
            q_fp = fused_q_norm_rope_ragged(l["q_proj"](x_fp_in), l["w_qn"], l["inv_freq"], off_b, model.eps, n_q=n_q)
            k_fp, v_fp = kv_fp[l["prev_kv"]]
        att_fp = (
            mx.fast.scaled_dot_product_attention(
                q_fp.transpose(0, 2, 1, 3), k_fp.transpose(0, 2, 1, 3), v_fp.transpose(0, 2, 1, 3), scale=1.0, mask=masks[mk]
            )
            .transpose(0, 2, 1, 3)
            .reshape(B, L, n_q * D)
        )
        attn_out_fp = l["o_proj"](att_fp)
        h_mid_fp, mlp_in_fp = fused_norm_add_norm(h_fp, attn_out_fp, l["w_post_attn"], l["w_pre_ff"], model.eps, None)
        mlp_act_fp = fused_geglu_split(l["gate_up_proj"](mlp_in_fp))
        mlp_out_fp = l["down_proj"](mlp_act_fp)
        if pli is not None and l.get("ple_gate") is not None:
            h_ff_fp = fused_res_rms_norm(h_mid_fp, mlp_out_fp, l["w_post_ff"], model.eps)
            ple_g_fp = fused_ple_geglu_indexed(l["ple_gate"](h_ff_fp), pli, model._layer_idx_mx[i])
            h_fp_next, x_fp_next = fused_norm_add_norm(
                h_ff_fp, l["ple_proj"](ple_g_fp), l["w_post_ple"], l["w_next_norm"], model.eps, l["layer_scalar"]
            )
        else:
            h_fp_next, x_fp_next = fused_norm_add_norm(
                h_mid_fp, mlp_out_fp, l["w_post_ff"], l["w_next_norm"], model.eps, l["layer_scalar"]
            )
        mx.eval(h_fp_next, x_fp_next, att_fp, mlp_in_fp, mlp_act_fp)  # guard: allow-eval

        # 2. Quantize each on-disk projection sequentially using quantized upstream activations
        if not l["is_shared"]:
            q_dim = n_q * D
            kv_dim = n_kv * D
            if l.get("k_eq_v", False):
                w_q, w_k = _split_fused_linear_f32(l["qkv_proj"], (q_dim, kv_dim))
                ql_q = _quant_one(f"{lp}.self_attn.q_proj", w_q, x_hat_in, x_fp_in)
                ql_k = _quant_one(f"{lp}.self_attn.k_proj", w_k, x_hat_in, x_fp_in)
                l["qkv_proj"] = _fuse_linears([ql_q, ql_k], model.act_dtype)
            else:
                w_q, w_k, w_v = _split_fused_linear_f32(l["qkv_proj"], (q_dim, kv_dim, kv_dim))
                ql_q = _quant_one(f"{lp}.self_attn.q_proj", w_q, x_hat_in, x_fp_in)
                ql_k = _quant_one(f"{lp}.self_attn.k_proj", w_k, x_hat_in, x_fp_in)
                ql_v = _quant_one(f"{lp}.self_attn.v_proj", w_v, x_hat_in, x_fp_in)
                l["qkv_proj"] = _fuse_linears([ql_q, ql_k, ql_v], model.act_dtype)
            q_hat, k_hat, v_hat = fused_qkv_packed_norm_rope_ragged(
                l["qkv_proj"](x_hat_in), l["w_qn"], l["w_kn"], l["inv_freq"], off_b, model.eps, n_q=n_q, n_kv=n_kv
            )
            kv_hat[i] = (k_hat, v_hat)
        else:
            w_q = _split_fused_linear_f32(l["q_proj"], (n_q * D,))[0]
            l["q_proj"] = _quant_one(f"{lp}.self_attn.q_proj", w_q, x_hat_in, x_fp_in)
            q_hat = fused_q_norm_rope_ragged(l["q_proj"](x_hat_in), l["w_qn"], l["inv_freq"], off_b, model.eps, n_q=n_q)
            k_hat, v_hat = kv_hat[l["prev_kv"]]

        att_hat = (
            mx.fast.scaled_dot_product_attention(
                q_hat.transpose(0, 2, 1, 3), k_hat.transpose(0, 2, 1, 3), v_hat.transpose(0, 2, 1, 3), scale=1.0, mask=masks[mk]
            )
            .transpose(0, 2, 1, 3)
            .reshape(B, L, n_q * D)
        )
        mx.eval(att_hat)  # guard: allow-eval

        w_o = _split_fused_linear_f32(l["o_proj"], (int(l["o_proj"].weight.shape[0]),))[0]
        l["o_proj"] = _quant_one(f"{lp}.self_attn.o_proj", w_o, att_hat, att_fp)
        h_mid_hat, mlp_in_hat = fused_norm_add_norm(h_hat, l["o_proj"](att_hat), l["w_post_attn"], l["w_pre_ff"], model.eps, None)
        mx.eval(h_mid_hat, mlp_in_hat)  # guard: allow-eval

        mid_d = int(l["gate_up_proj"].weight.shape[0]) // 2
        w_g, w_u = _split_fused_linear_f32(l["gate_up_proj"], (mid_d, mid_d))
        ql_g = _quant_one(f"{lp}.mlp.gate_proj", w_g, mlp_in_hat, mlp_in_fp)
        ql_u = _quant_one(f"{lp}.mlp.up_proj", w_u, mlp_in_hat, mlp_in_fp)
        l["gate_up_proj"] = _fuse_linears([ql_g, ql_u], model.act_dtype)
        mlp_act_hat = fused_geglu_split(l["gate_up_proj"](mlp_in_hat))
        mx.eval(mlp_act_hat)  # guard: allow-eval

        w_dn = _split_fused_linear_f32(l["down_proj"], (int(l["down_proj"].weight.shape[0]),))[0]
        l["down_proj"] = _quant_one(f"{lp}.mlp.down_proj", w_dn, mlp_act_hat, mlp_act_fp)
        mlp_out_hat = l["down_proj"](mlp_act_hat)
        if pli is not None and l.get("ple_gate") is not None:
            h_ff_hat = fused_res_rms_norm(h_mid_hat, mlp_out_hat, l["w_post_ff"], model.eps)
            ple_g_hat = fused_ple_geglu_indexed(l["ple_gate"](h_ff_hat), pli, model._layer_idx_mx[i])
            h_hat, x_hat_in = fused_norm_add_norm(
                h_ff_hat, l["ple_proj"](ple_g_hat), l["w_post_ple"], l["w_next_norm"], model.eps, l["layer_scalar"]
            )
        else:
            h_hat, x_hat_in = fused_norm_add_norm(
                h_mid_hat, mlp_out_hat, l["w_post_ff"], l["w_next_norm"], model.eps, l["layer_scalar"]
            )
        mx.eval(h_hat, x_hat_in)  # guard: allow-eval
        h_fp, x_fp_in = h_fp_next, x_fp_next
        if i % 8 == 7:
            mx.clear_cache()

    summary = {
        "num_layers": n_layers_run,
        "num_projections": len(prequantized),
        "max_repack_err": float(max_repack_err),
        "qep_alpha": float(qep_alpha),
        "damp_ratio": float(damp_ratio),
        "drq_beta": float(drq_beta),
        "n_prompts": len(cal_prompts),
        "seq_len": int(seq_len),
        "n_cal_tokens": int(B * L),
        "n_underdetermined_projections": int(n_underdetermined),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return prequantized, summary


__all__ = [
    "DEFAULT_CAL_PROMPTS",
    "calibrate_gemma4_gptq_sequential",
    "load_cal_prompts",
]
