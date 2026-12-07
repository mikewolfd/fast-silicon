#!/usr/bin/env python3
"""Standalone CLI: Forking-Token O(V) Hutchinson KKT Mixed-Bit Calibrator + Prop 9.1 Certificate.

Computes unbiased per-layer Fisher quantization sensitivity weights Lambda_l in <= 20s on Apple Silicon
using exact-variance O(V) Rademacher logit-Fisher probes restricted to high-entropy forking tokens
(H(p_t) >= 0.3 nats), solves both continuous box-constrained KKT water-filling and exact discrete
{3b, 4b} bit allocation (Theorem 1), and optionally certifies Proposition 9.1's singularity-free
Hellinger-geodesic chord bound on the checkpoint's full vocabulary.

Example:
    python hutchinson_kkt_calibrator.py \
        --target-bpw 3.25 \
        --n-cal 16 --seq-len 128 --batch-size 4 \
        --verify-prop91 \
        --out calibration_receipt.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Default to Metal GDN outside autograd; flipped dynamically inside mx.grad
os.environ.setdefault("FAST_QWEN3_USE_GDN_METAL", "1")

_FAST_SILICON = Path("/Users/mikewolfd/Work/fast-silicon")
for _p in (
    _FAST_SILICON / "packages" / "fast-shared" / "src",
    _FAST_SILICON / "packages" / "fast-qwen3" / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer
from fast_qwen3.model import FastQwen3Model

DEFAULT_MODEL_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit"
    "/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
)
DEFAULT_MATH500 = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500"
    "/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
)
DEFAULT_LOCK = Path("/tmp/m4_gpu_validation.lock")


@contextmanager
def gpu_lock(label: str, lock_path: Path = DEFAULT_LOCK):
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    t0 = time.perf_counter()
    fcntl.flock(fd, fcntl.LOCK_EX)
    wait_s = time.perf_counter() - t0
    print(f"[GPU_LOCK] Acquired {lock_path} for {label} (waited {wait_s:.2f}s)", flush=True)
    t_acq = time.perf_counter()
    try:
        yield wait_s
    finally:
        held_s = time.perf_counter() - t_acq
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        print(f"[GPU_LOCK] Released {lock_path} for {label} (held {held_s:.2f}s)", flush=True)


def sharp_c_H(w: float) -> float:
    """Exact Proposition 9.1 constant c_H(w) = (e^w (w - 1) + 1) / (2 (e^{w/2} - 1)^2)."""
    if w <= 1e-7:
        return 1.0
    if w > 50.0:
        return 0.5 * (w - 1.0)
    ew = math.exp(w)
    eh = math.exp(0.5 * w)
    return (ew * (w - 1.0) + 1.0) / (2.0 * (eh - 1.0) ** 2)


class _CastLinear(nn.Module):
    """Plain Linear wrapper preserving residual dtype for continuous chord perturbation checks."""

    def __init__(self, weight: mx.array) -> None:
        super().__init__()
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return (x.astype(self.weight.dtype) @ self.weight.T).astype(x.dtype)


def dequant_linear_f32(lin: nn.Module) -> mx.array:
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(
            lin.weight,
            lin.scales,
            getattr(lin, "biases", None),
            group_size=lin.group_size,
            bits=lin.bits,
            mode=lin.mode,
            dtype=mx.float32,
        )
    return lin.weight.astype(mx.float32)


def group_range_var_f32(w_f32: mx.array, group_size: int = 64) -> mx.array:
    """Group-wise affine quantization variance factor (max - min)^2 / 12."""
    out_d, in_d = w_f32.shape
    wg = w_f32.reshape(out_d, in_d // group_size, group_size)
    rng = mx.max(wg, axis=-1) - mx.min(wg, axis=-1)
    return (rng * rng) / 12.0


def get_mlp_linears(layer) -> list[tuple[str, nn.QuantizedLinear]]:
    return [
        ("gate_proj", layer.mlp.gate_up.buckets[0]),
        ("up_proj", layer.mlp.gate_up.buckets[1]),
        ("down_proj", layer.mlp.down_proj),
    ]


def load_stratified_math500(path: Path, n_total: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_level: dict[int, list[dict[str, Any]]] = {lv: [] for lv in range(1, 6)}
    for r in rows:
        lv = int(r.get("level", 3))
        if lv in by_level:
            by_level[lv].append(r)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < n_total:
        added = False
        for lv in (1, 2, 3, 4, 5):
            if idx < len(by_level[lv]) and len(selected) < n_total:
                selected.append(by_level[lv][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def format_cot_calib_seq(item: dict[str, Any]) -> str:
    return (
        "<|im_start|>user\n"
        f"Solve the following math problem step by step:\n{item['problem'].strip()}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"
        f"{item['solution'].strip()}\n"
        "</think>\n"
        f"Final Answer: \\boxed{{{item['answer']}}}<|im_end|>"
    )


def verify_output_hook_grad_parity(seed: int = 2026) -> float:
    """Algebraically verify output-hook weight-gradient identity to <= 1e-5."""
    rng = np.random.default_rng(seed)
    x_chk = mx.array(rng.normal(0.0, 1.0, (2, 8, 64)).astype(np.float32))
    w_chk = mx.array(rng.normal(0.0, 0.2, (32, 64)).astype(np.float32))
    v_chk = mx.array(rng.normal(0.0, 1.0, (2, 8, 32)).astype(np.float32))
    g_w_dir = mx.grad(lambda w_: mx.sum((x_chk @ w_.T) * v_chk))(w_chk)
    g_d_hk = mx.grad(lambda d_: mx.sum(((x_chk @ w_chk.T) + d_) * v_chk))(mx.zeros((2, 8, 32)))
    g_w_hk = g_d_hk.reshape(-1, 32).T @ x_chk.reshape(-1, 64)
    mx.eval(g_w_dir, g_w_hk)
    err = float(mx.max(mx.abs(g_w_dir - g_w_hk)).item())
    if err > 1e-5:
        raise AssertionError(f"Output-hook gradient parity failed: err={err:.3e} > 1e-5")
    return err


def solve_kkt_allocation(
    lambdas: np.ndarray,
    *,
    target_bpw: float = 3.25,
    r_min: float = 3.0,
    r_max: float = 4.0,
) -> dict[str, Any]:
    """Closed-form box-constrained KKT water-filling + exact discrete binary {3b, 4b} solution."""
    lam = np.maximum(np.asarray(lambdas, dtype=np.float64), 1e-30)
    L = lam.size
    B = target_bpw * L
    # Bisection for unique water-level tau*
    lo = r_min - float(np.max(0.5 * np.log2(lam))) - 1.0
    hi = r_max - float(np.min(0.5 * np.log2(lam))) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot = float(np.sum(np.clip(0.5 * np.log2(lam) + mid, r_min, r_max)))
        if tot < B:
            lo = mid
        else:
            hi = mid
    tau_star = 0.5 * (lo + hi)
    r_cont = np.clip(0.5 * np.log2(lam) + tau_star, r_min, r_max)

    # Exact discrete binary {3, 4}-bit optimum (Theorem 1b(3))
    k_4b = int(round((target_bpw - 3.0) * L))
    k_4b = max(0, min(L, k_4b))
    top_k = sorted(np.argsort(lam)[-k_4b:].tolist()) if k_4b > 0 else []
    r_disc = np.full(L, 3, dtype=int)
    for idx in top_k:
        r_disc[idx] = 4

    am_gm = float(np.mean(lam) / np.exp(np.mean(np.log(lam))))
    j_u3 = float(np.sum(lam * (2.0 ** (-6.0))))
    j_disc = float(np.sum(lam * (2.0 ** (-2.0 * r_disc))))
    j_cont = float(np.sum(lam * (2.0 ** (-2.0 * r_cont))))
    return {
        "target_bpw": target_bpw,
        "k_layers_4b": k_4b,
        "layers_4b": top_k,
        "discrete_bits": r_disc.tolist(),
        "continuous_bits": [round(float(x), 4) for x in r_cont],
        "tau_star": round(tau_star, 6),
        "am_gm_theoretical_gain": round(am_gm, 4),
        "pred_kl_ratio_u3_over_disc": round(j_u3 / max(j_disc, 1e-30), 4),
        "pred_kl_ratio_u3_over_cont": round(j_u3 / max(j_cont, 1e-30), 4),
    }


def calibrate_hutchinson_kkt(
    model: FastQwen3Model,
    ids_batches: list[mx.array],
    *,
    fork_threshold: float = 0.3,
    use_fork_mask: bool = True,
    k_probes: int = 1,
    seed: int = 2026,
    group_size: int = 64,
) -> dict[str, Any]:
    """Exact unbiased batched O(V) Forking-Token Hutchinson Fisher sensitivity across all MLP layers."""
    from fast_shared.gdn_kernels import fused_swiglu

    grad_parity_err = verify_output_hook_grad_parity(seed)

    # Precompute reference hidden states & BF16 logits once (fast Metal GDN)
    os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
    t_ref0 = time.perf_counter()
    ref_h_batches, ref_z_batches = [], []
    for ids_b in ids_batches:
        h = model.forward_hidden(ids_b, None)
        z = model.project_logits(h.reshape(-1, h.shape[-1])).astype(mx.bfloat16)
        mx.eval(h, z)
        ref_h_batches.append(h)
        ref_z_batches.append(z)
    ref_sec = time.perf_counter() - t_ref0

    # Precompute group-wise affine quantization variance factor D_{l,g} = (max - min)^2 / 12
    L = len(model.layers)
    t_pre0 = time.perf_counter()
    mlp_D: list[dict[str, mx.array]] = []
    for l in range(L):
        md = {}
        for nm, mod in get_mlp_linears(model.layers[l]):
            md[nm] = group_range_var_f32(dequant_linear_f32(mod), group_size)
        mlp_D.append(md)
    mx.eval(mlp_D)
    pre_sec = time.perf_counter() - t_pre0

    mlp_specs: list[tuple[int, str, int]] = []
    for l in range(L):
        for nm, mod in get_mlp_linears(model.layers[l]):
            mlp_specs.append((l, nm, int(mod.weight.shape[0])))

    os.environ["FAST_QWEN3_USE_GDN_METAL"] = "0"
    mx.random.seed(seed)
    t_h0 = time.perf_counter()
    lam_acc = np.zeros(L, dtype=np.float64)
    masked_acc = 0.0
    n_batches_done = 0

    for _ in range(k_probes):
        for ids_b, h_ref, z_ref_flat in zip(ids_batches, ref_h_batches, ref_z_batches):
            B, T_len = int(ids_b.shape[0]), int(ids_b.shape[1])
            H_dim = int(h_ref.shape[-1])
            h_flat = h_ref.reshape(B * T_len, H_dim)
            g_h_chunks = []
            masked_total = 0
            for b_i in range(B):
                z_seq = z_ref_flat[b_i * T_len : (b_i + 1) * T_len].astype(mx.float32)
                lse = mx.logsumexp(z_seq, axis=-1, keepdims=True)
                log_p = z_seq - lse
                p = mx.exp(log_p)
                ent = -mx.sum(p * log_p, axis=-1)
                mx.eval(p, ent)
                ent_np = np.asarray(ent)
                if use_fork_mask:
                    m_idx = np.where(ent_np >= fork_threshold)[0]
                    if m_idx.size == 0:
                        m_idx = np.argsort(ent_np)[-max(1, T_len // 5) :]
                else:
                    m_idx = np.arange(T_len)
                m_cnt = int(m_idx.size)
                masked_total += m_cnt
                m_mx = mx.array(m_idx.astype(np.int32))
                p_m = mx.take(p, m_mx, axis=0)
                eps_m = (mx.random.randint(0, 2, shape=p_m.shape) * 2 - 1).astype(mx.float32)
                sp = mx.sqrt(mx.maximum(p_m, 0.0)) * eps_m
                v_m = (sp - p_m * mx.sum(sp, axis=-1, keepdims=True)) / math.sqrt(float(B * m_cnt))
                h_m = mx.take(h_flat[b_i * T_len : (b_i + 1) * T_len], m_mx, axis=0)
                g_hm = mx.grad(lambda hm_: mx.sum(model.project_logits(hm_).astype(mx.float32) * v_m))(h_m)
                g_seq = mx.zeros((T_len, H_dim), dtype=mx.float32)
                g_seq[m_mx] = g_hm.astype(mx.float32)
                mx.eval(g_seq)
                g_h_chunks.append(g_seq)
            g_h_batch = mx.stop_gradient(mx.stack(g_h_chunks, axis=0))
            mx.eval(g_h_batch)

            saved_x: list[mx.array] = [None] * len(mlp_specs)  # type: ignore[list-item]
            zeros_deltas = [mx.zeros((B, T_len, out_d), dtype=mx.bfloat16) for (_, _, out_d) in mlp_specs]

            def scalar_phi(deltas):
                h = model.embed_tokens(ids_b)
                ptr = 0
                for layer in model.layers:
                    if layer.is_linear:
                        h = h + layer.linear_attn(layer.input_layernorm(h), None)
                    else:
                        h = h + layer.self_attn(layer.input_layernorm(h), None)
                    x_mlp = layer.post_attention_layernorm(h)
                    mlp = layer.mlp
                    saved_x[ptr] = mx.stop_gradient(x_mlp)
                    g_out = mlp.gate_up.buckets[0](x_mlp) + deltas[ptr]
                    ptr += 1
                    saved_x[ptr] = mx.stop_gradient(x_mlp)
                    u_out = mlp.gate_up.buckets[1](x_mlp) + deltas[ptr]
                    ptr += 1
                    mid = fused_swiglu(g_out, u_out)
                    saved_x[ptr] = mx.stop_gradient(mid)
                    mlp_res = mlp.down_proj(mid) + deltas[ptr]
                    ptr += 1
                    h = h + mlp_res
                h_final = model.norm(h)
                return mx.sum(h_final.astype(mx.float32) * g_h_batch)

            grads_d = mx.grad(scalar_phi)(zeros_deltas)
            mx.eval(grads_d, saved_x)

            for p_idx, (l_idx, nm, out_d) in enumerate(mlp_specs):
                g_y = grads_d[p_idx].reshape(-1, out_d).astype(mx.float32)
                x_i = saved_x[p_idx].reshape(-1, saved_x[p_idx].shape[-1]).astype(mx.float32)
                g_w = g_y.T @ x_i
                g_w2_grp = mx.sum(mx.square(g_w).reshape(out_d, -1, group_size), axis=-1)
                lam_acc[l_idx] += 0.5 * float(mx.sum(g_w2_grp * mlp_D[l_idx][nm]).item())
            masked_acc += masked_total / float(B)
            n_batches_done += 1
            mx.clear_cache()

    hutch_wall_sec = time.perf_counter() - t_h0
    os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
    lam_acc /= float(max(1, n_batches_done))
    return {
        "lambda_mlp": lam_acc.tolist(),
        "grad_parity_err": grad_parity_err,
        "ref_precompute_sec": round(ref_sec, 3),
        "precompute_D_sec": round(pre_sec, 3),
        "hutch_wall_sec": round(hutch_wall_sec, 3),
        "n_batches": n_batches_done,
        "mean_masked_tokens_per_seq": round(masked_acc / max(1, n_batches_done), 2),
    }


def certify_prop91_chord(
    model: FastQwen3Model,
    ids_b4: mx.array,
    bits_list: list[int],
    *,
    group_size: int = 64,
) -> list[dict[str, Any]]:
    """Verify Proposition 9.1 singularity-free Hellinger-geodesic chord bound along down_proj perturbations."""
    os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
    L = len(model.layers)
    orig_states = []
    w_orig_f32 = []
    r_g_list = []
    for l in range(L):
        lin = model.layers[l].mlp.down_proj
        orig_states.append((lin.weight, lin.scales, getattr(lin, "biases", None), lin.bits, lin.group_size, lin.mode))
        w = dequant_linear_f32(lin)
        w_orig_f32.append(w)
        wg = w.reshape(w.shape[0], -1, group_size)
        r_g_list.append(mx.max(wg, axis=-1, keepdims=True) - mx.min(wg, axis=-1, keepdims=True))
    mx.eval(w_orig_f32, r_g_list)

    plain_downs = []
    for l in range(L):
        pl = _CastLinear(w_orig_f32[l].astype(mx.float16))
        model.layers[l].mlp.down_proj = pl
        plain_downs.append(pl)

    h_ref = model.forward_hidden(ids_b4, None).reshape(-1, model.cfg.hidden_size)
    z_ref_flat = model.project_logits(h_ref).astype(mx.bfloat16)
    mx.eval(z_ref_flat)

    gl_x, gl_w = np.polynomial.legendre.leggauss(3)
    t_nodes = 0.5 * (gl_x + 1.0)
    w_nodes = 0.5 * gl_w

    rows = []
    mx.random.seed(777)
    try:
        for R in bits_list:
            levels = float((1 << R) - 1)
            dW_list = []
            dtheta_norm2 = 0.0
            for l in range(L):
                u = mx.random.uniform(-0.5, 0.5, shape=w_orig_f32[l].shape).reshape(w_orig_f32[l].shape[0], -1, group_size)
                dw = (u * (r_g_list[l] / levels)).reshape(w_orig_f32[l].shape)
                dW_list.append(dw)
                dtheta_norm2 += float(mx.sum(mx.square(dw)).item())
            mx.eval(dW_list)

            for l in range(L):
                plain_downs[l].weight = (w_orig_f32[l] + dW_list[l]).astype(mx.float16)
            h_p = model.forward_hidden(ids_b4, None).reshape(-1, model.cfg.hidden_size)
            mx.eval(h_p)
            N_tot = int(h_p.shape[0])
            kl_sum, h2_sum, osc_max = 0.0, 0.0, 0.0
            for c0 in range(0, N_tot, 256):
                c1 = min(N_tot, c0 + 256)
                zr = z_ref_flat[c0:c1].astype(mx.float32)
                zp = model.project_logits(h_p[c0:c1]).astype(mx.float32)
                lse_r = mx.logsumexp(zr, axis=-1, keepdims=True)
                lse_p = mx.logsumexp(zp, axis=-1, keepdims=True)
                pr = mx.exp(zr - lse_r)
                pp = mx.exp(zp - lse_p)
                dz = zp - zr
                kl = mx.maximum((lse_p - lse_r).squeeze(-1) - mx.sum(pr * dz, axis=-1), 0.0)
                h2 = mx.maximum(mx.sum(mx.square(mx.sqrt(pr) - mx.sqrt(pp)), axis=-1), 0.0)
                osc = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
                mx.eval(kl, h2, osc)
                kl_sum += float(mx.sum(kl).item())
                h2_sum += float(mx.sum(h2).item())
                osc_max = max(osc_max, float(mx.max(osc).item()))
            kl_mean = kl_sum / max(1, N_tot)
            h2_mean = h2_sum / max(1, N_tot)

            eps_t = 0.02
            E_F = 0.0
            for tn, wn in zip(t_nodes, w_nodes):
                for l in range(L):
                    plain_downs[l].weight = (w_orig_f32[l] + tn * dW_list[l]).astype(mx.float16)
                h_c = model.forward_hidden(ids_b4, None).reshape(-1, model.cfg.hidden_size)
                for l in range(L):
                    plain_downs[l].weight = (w_orig_f32[l] + (tn + eps_t) * dW_list[l]).astype(mx.float16)
                h_hi = model.forward_hidden(ids_b4, None).reshape(-1, model.cfg.hidden_size)
                for l in range(L):
                    plain_downs[l].weight = (w_orig_f32[l] + (tn - eps_t) * dW_list[l]).astype(mx.float16)
                h_lo = model.forward_hidden(ids_b4, None).reshape(-1, model.cfg.hidden_size)
                mx.eval(h_c, h_hi, h_lo)
                quad_sum = 0.0
                for c0 in range(0, N_tot, 128):
                    c1 = min(N_tot, c0 + 128)
                    z_c = model.project_logits(h_c[c0:c1]).astype(mx.float32)
                    z_hi = model.project_logits(h_hi[c0:c1]).astype(mx.float32)
                    z_lo = model.project_logits(h_lo[c0:c1]).astype(mx.float32)
                    dz_dt = (z_hi - z_lo) / (2.0 * eps_t)
                    p_c = mx.softmax(z_c, axis=-1, precise=True)
                    mean_dz = mx.sum(p_c * dz_dt, axis=-1, keepdims=True)
                    var_dz = mx.sum(p_c * mx.square(dz_dt - mean_dz), axis=-1)
                    mx.eval(var_dz)
                    quad_sum += float(mx.sum(var_dz).item())
                E_F += float(wn) * 0.5 * (quad_sum / max(1, N_tot))

            cH_s = sharp_c_H(osc_max)
            ub_sharp = cH_s * E_F
            ub_linear = (1.0 + 0.5 * osc_max) * E_F
            rows.append({
                "R": R,
                "dtheta_l2": round(math.sqrt(dtheta_norm2), 4),
                "kl_exact": kl_mean,
                "h2_exact": h2_mean,
                "omega_max": round(osc_max, 4),
                "E_F": E_F,
                "cH_sharp": round(cH_s, 4),
                "ub_sharp": ub_sharp,
                "ub_linear": ub_linear,
                "bound_holds_sharp": bool(kl_mean <= ub_sharp * 1.02),
                "bound_holds_h2": bool(h2_mean <= 0.5 * E_F * 1.02),
            })
            del dW_list
            mx.clear_cache()
    finally:
        for l in range(L):
            w, s, b, bits, gs, mode = orig_states[l]
            ql = nn.QuantizedLinear(w_orig_f32[l].shape[1], w_orig_f32[l].shape[0], bias=False, group_size=gs, bits=bits, mode=mode)
            ql.weight, ql.scales = w, s
            if b is not None:
                ql.biases = b
            model.layers[l].mlp.down_proj = ql
        del w_orig_f32, r_g_list, plain_downs, z_ref_flat
        mx.clear_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Forking-Token O(V) Hutchinson KKT Calibrator + Prop 9.1 Certifier")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_MATH500)
    parser.add_argument("--n-cal", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fork-threshold", type=float, default=0.3)
    parser.add_argument("--target-bpw", type=float, default=3.25)
    parser.add_argument("--k-probes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verify-prop91", action="store_true")
    parser.add_argument("--prop91-bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--out", type=Path, default=Path("calibration_receipt.json"))
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    cal_items = load_stratified_math500(args.dataset, args.n_cal)
    rows = []
    for it in cal_items:
        ids = tok.encode(format_cot_calib_seq(it)).ids[: args.seq_len]
        if len(ids) < args.seq_len:
            ids = ids + [248044] * (args.seq_len - len(ids))
        rows.append(ids)
    ids_batches = [
        mx.array(rows[i : i + args.batch_size], dtype=mx.int32)
        for i in range(0, len(rows), args.batch_size)
    ]

    with gpu_lock("hutchinson_kkt_calibrator") as wait_s:
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 << 20)
        t_ld0 = time.perf_counter()
        model, _ = FastQwen3Model.from_pretrained(args.model_dir, enable_fusion=False, load_mtp_tensors=False)
        mx.eval(model.parameters())
        load_sec = time.perf_counter() - t_ld0
        # Warmup one forward
        _ = model.forward_hidden(ids_batches[0], None)
        mx.synchronize()

        calib = calibrate_hutchinson_kkt(
            model,
            ids_batches,
            fork_threshold=args.fork_threshold,
            use_fork_mask=True,
            k_probes=args.k_probes,
            seed=args.seed,
        )
        kkt = solve_kkt_allocation(np.asarray(calib["lambda_mlp"]), target_bpw=args.target_bpw)

        prop91 = None
        if args.verify_prop91:
            prop91 = certify_prop91_chord(model, ids_batches[0], bits_list=args.prop91_bits)

    receipt = {
        "model_dir": str(args.model_dir),
        "n_cal": args.n_cal,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "fork_threshold": args.fork_threshold,
        "cal_unique_ids": [it["unique_id"] for it in cal_items],
        "lock_wait_s": round(wait_s, 3),
        "load_sec": round(load_sec, 3),
        "calibration": calib,
        "kkt_allocation": kkt,
        "prop91_certificate": prop91,
        "gates": {
            "hutch_under_20s": bool(calib["hutch_wall_sec"] <= 20.0),
            "grad_parity_le_1e5": bool(calib["grad_parity_err"] <= 1e-5),
            "prop91_all_hold": (all(r["bound_holds_sharp"] and r["bound_holds_h2"] for r in prop91) if prop91 else None),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2))
    print(
        f"[CALIBRATOR] wall={calib['hutch_wall_sec']:.2f}s (<=20s: {receipt['gates']['hutch_under_20s']}) | "
        f"grad_parity={calib['grad_parity_err']:.2e} | top-{kkt['k_layers_4b']} 4b layers={kkt['layers_4b']} | "
        f"prop91_pass={receipt['gates']['prop91_all_hold']} | saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
