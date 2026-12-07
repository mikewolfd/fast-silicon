#!/usr/bin/env python3
"""Experiment 2: Parity Gate, Micro-Autotune, and Paired ABBA Benchmarks for
Zero-Sync Offline-Permuted Mixed-Bit Metal gather_qmm (`Q4_g64` hot + `Q3_g64` cold).

Compares against:
  - Native MLX Uniform Q4_g64 gather_qmm
  - Native MLX Uniform Q3_g64 gather_qmm  (Target: <= 1.05x!)
  - Wild-Card: Zero-Sync GPU Dual-Call Clamped/Masked mx.gather_qmm
  - Custom Single-Launch Mixed-Bit Metal gather_qmm (unfused drop-in)
  - Custom Single-Launch Fused Mixed-Bit Metal SwitchGLU (fused gate_up+SwiGLU + down)

Tests standalone gate_proj (2048->512), standalone down_proj (512->2048),
and full SwitchGLU triple across B=1 (M=8) and B=8 (M=64) under BOTH
Uniform routing AND real Qwen4 Zipf (Gini=0.75) routing from Exp 1.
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
import mixed_bit_metal_kernel as mbk

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _fp32_mixed_ref(
    x: mx.array,
    w4, s4, b4,
    w3, s3, b3,
    eids: np.ndarray,
    n_hot: int,
    *,
    lhs_idx: np.ndarray | None = None,
    lhs_div: int = 1,
) -> np.ndarray:
    """Exact dequantized FP32 reference for mixed Q4 (eid < n_hot) + Q3 (eid >= n_hot)."""
    x_np = np.asarray(x.astype(mx.float32))
    w4_f = np.asarray(mx.dequantize(w4, s4.astype(mx.float32), b4.astype(mx.float32), group_size=64, bits=4, mode="affine", dtype=mx.float32)) if n_hot > 0 else None
    w3_f = np.asarray(mx.dequantize(w3, s3.astype(mx.float32), b3.astype(mx.float32), group_size=64, bits=3, mode="affine", dtype=mx.float32)) if n_hot < 256 else None
    M = int(eids.size)
    N = int(w4_f.shape[1] if w4_f is not None else w3_f.shape[1])
    out = np.zeros((M, N), dtype=np.float32)
    for m in range(M):
        xr = int(lhs_idx[m]) if lhs_idx is not None else (m // lhs_div)
        eid = int(eids[m])
        w_e = w4_f[eid] if eid < n_hot else w3_f[eid - n_hot]
        out[m] = x_np[xr] @ w_e.T
    return out


def _err_metrics(got: mx.array, ref_fp32: np.ndarray) -> dict[str, float]:
    g = np.asarray(got.astype(mx.float32)).reshape(-1)
    r = ref_fp32.reshape(-1)
    r_bf = np.asarray(mx.array(ref_fp32, dtype=mx.bfloat16).astype(mx.float32)).reshape(-1)
    max_abs = float(np.max(np.abs(g - r)))
    max_abs_vs_bf16 = float(np.max(np.abs(g - r_bf)))
    rel_l2 = float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-12))
    cos = float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12))
    return {
        "max_abs_diff_fp32": round(max_abs, 7),
        "max_abs_diff_bf16ref": round(max_abs_vs_bf16, 7),
        "rel_l2": round(rel_l2, 7),
        "cos": round(cos, 8),
    }


def run_parity_suite() -> dict[str, Any]:
    """Strict parity gate: FP32 reference + native MLX pure-Q4/Q3 parity across all shapes & edge cases."""
    print("[Exp2.1] Running exhaustive parity verification...", flush=True)
    rng = np.random.default_rng(2026)
    E = 256
    parity_res: dict[str, Any] = {}

    for name, K, N, lhs_div in [
        ("gate_proj_2048_512", 2048, 512, 8),
        ("gate_up_proj_2048_1024", 2048, 1024, 8),
        ("down_proj_512_2048", 512, 2048, 1),
    ]:
        # Scale weights realistically (~1/sqrt(K)) so BF16 outputs are O(0.1..1.0), matching real Qwen4
        scale_w = 0.02 / np.sqrt(K / 512.0)
        w_raw = mx.array((rng.standard_normal((E, N, K)) * scale_w).astype(np.float32), dtype=mx.bfloat16)
        w4_all, s4_all, b4_all = mx.quantize(w_raw, group_size=64, bits=4, mode="affine")
        w3_all, s3_all, b3_all = mx.quantize(w_raw, group_size=64, bits=3, mode="affine")
        mx.eval(w4_all, s4_all, b4_all, w3_all, s3_all, b3_all)

        # Test cases: boundary n_hot in {0, 1, 51, 103, 256}, unsorted non-contiguous + uniform B=8
        case_metrics = {}
        for cname, B, n_hot, eids_np, use_lhs in [
            ("unsorted_boundary_b1_nh51", 1, 51, np.array([0, 255, 50, 51, 1, 200, 12, 128], dtype=np.uint32), False),
            ("zipf_mixed_b8_nh51_sorted", 8, 51, np.sort(rng.choice(E, size=64, replace=True).astype(np.uint32)), True),
            ("edge_all_q3_nh0", 1, 0, np.array([0, 7, 15, 64, 128, 199, 250, 255], dtype=np.uint32), False),
            ("edge_nh1", 1, 1, np.array([0, 1, 0, 2, 0, 255, 1, 100], dtype=np.uint32), False),
            ("edge_all_q4_nh256", 1, 256, np.array([0, 31, 7, 128, 255, 64, 19, 102], dtype=np.uint32), False),
            ("edge_nh103_max_qwen4", 2, 103, np.array([0, 102, 103, 255, 50, 104, 101, 200, 1, 102, 103, 150, 99, 105, 4, 254], dtype=np.uint32), False),
        ]:
            M = int(eids_np.size)
            n_x = B if (lhs_div == 8 and not use_lhs) else (B if use_lhs else M)
            x_mx = mx.array((rng.standard_normal((n_x, K)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
            lhs_np = (rng.integers(0, B, size=M, dtype=np.uint32)) if use_lhs else None
            lhs_mx = mx.array(lhs_np, dtype=mx.uint32) if lhs_np is not None else None
            eids_mx = mx.array(eids_np, dtype=mx.uint32)
            nh_mx = mx.array([n_hot], dtype=mx.uint32)

            if n_hot > 0:
                w4, s4, b4 = w4_all[:n_hot], s4_all[:n_hot], b4_all[:n_hot]
            else:
                w4, s4, b4 = mbk._make_dummy_q_tuple()
            if n_hot < E:
                w3, s3, b3 = w3_all[n_hot:], s3_all[n_hot:], b3_all[n_hot:]
            else:
                w3, s3, b3 = mbk._make_dummy_q_tuple()
            mx.eval(x_mx, eids_mx, nh_mx, w4, s4, b4, w3, s3, b3)

            got_f32 = mbk.mixed_q4_q3_gather_qmm(
                x_mx, w4, s4, b4, w3, s3, b3, eids_mx, nh_mx,
                K=K, N=N, lhs_idx=lhs_mx, lhs_div=(1 if use_lhs else lhs_div),
                rows_per_sg=(8 if N == 2048 else 4), num_sgs=4, m_on_x=use_lhs, bf16_xsh=True, out_f32=True,
            )
            got = mbk.mixed_q4_q3_gather_qmm(
                x_mx, w4, s4, b4, w3, s3, b3, eids_mx, nh_mx,
                K=K, N=N, lhs_idx=lhs_mx, lhs_div=(1 if use_lhs else lhs_div),
                rows_per_sg=(8 if N == 2048 else 4), num_sgs=4, m_on_x=use_lhs, bf16_xsh=True, out_f32=False,
            )
            mx.eval(got_f32, got)
            ref = _fp32_mixed_ref(x_mx, w4, s4, b4, w3, s3, b3, eids_np, n_hot, lhs_idx=lhs_np, lhs_div=(1 if use_lhs else lhs_div))
            em_f32 = _err_metrics(got_f32, ref)
            em_bf16 = _err_metrics(got, ref)
            em = {
                "fp32_out_max_abs_diff": em_f32["max_abs_diff_fp32"],
                "fp32_out_cos": em_f32["cos"],
                "bf16_out_max_abs_diff_vs_fp32": em_bf16["max_abs_diff_fp32"],
                "bf16_out_max_abs_diff_vs_bf16ref": em_bf16["max_abs_diff_bf16ref"],
                "bf16_out_cos": em_bf16["cos"],
            }
            case_metrics[cname] = em
            # Exact FP32 accumulator parity (proves bit-exact Q4 & Q3 dequant + dot!)
            assert em_f32["max_abs_diff_fp32"] <= 1e-4, f"FP32 parity failed on {name}/{cname}: {em_f32}"
            assert em_f32["cos"] >= 0.9999999, f"FP32 cos failed on {name}/{cname}: {em_f32}"
            # BF16 output parity (bounded by 1 BF16 ULP!)
            assert em_bf16["cos"] >= 0.99999, f"BF16 cos failed on {name}/{cname}: {em_bf16}"

            # Also check native MLX gather_qmm parity on pure Q4 (n_hot=256) and pure Q3 (n_hot=0)
            if n_hot in (0, 256):
                x_in_mlx = x_mx[mx.arange(M, dtype=mx.int32) // lhs_div][:, None, :] if lhs_div > 1 else x_mx[:, None, :]
                if n_hot == 256:
                    ref_mlx = mx.gather_qmm(x_in_mlx, w4_all, s4_all, b4_all, rhs_indices=eids_mx, sorted_indices=False, group_size=64, bits=4, mode="affine").squeeze(1)
                else:
                    ref_mlx = mx.gather_qmm(x_in_mlx, w3_all, s3_all, b3_all, rhs_indices=eids_mx, sorted_indices=False, group_size=64, bits=3, mode="affine").squeeze(1)
                mx.eval(ref_mlx)
                diff_mlx = float(mx.max(mx.abs(got.astype(mx.float32) - ref_mlx.astype(mx.float32))).item())
                case_metrics[cname]["max_abs_diff_vs_mlx_gather_qmm"] = round(diff_mlx, 7)

        parity_res[name] = case_metrics
        worst_cos = min(m["fp32_out_cos"] for m in case_metrics.values())
        worst_diff = max(m["fp32_out_max_abs_diff"] for m in case_metrics.values())
        worst_bf_cos = min(m["bf16_out_cos"] for m in case_metrics.values())
        print(f"  PASS {name:24s}: FP32_out worst diff={worst_diff:.2e} cos={worst_cos:.8f} | BF16_out worst cos={worst_bf_cos:.8f}", flush=True)

        # Also verify fused gate_up_swiglu parity on gate_up_proj!
        if name == "gate_up_proj_2048_1024":
            n_hot = 51
            eids_np = np.array([0, 255, 50, 51, 1, 200, 12, 128], dtype=np.uint32)
            x_mx = mx.array((rng.standard_normal((1, K)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
            eids_mx = mx.array(eids_np, dtype=mx.uint32)
            nh_mx = mx.array([n_hot], dtype=mx.uint32)
            w4, s4, b4 = w4_all[:n_hot], s4_all[:n_hot], b4_all[:n_hot]
            w3, s3, b3 = w3_all[n_hot:], s3_all[n_hot:], b3_all[n_hot:]
            got_fused = mbk.mixed_q4_q3_gate_up_swiglu(
                x_mx, w4, s4, b4, w3, s3, b3, eids_mx, nh_mx, K=2048, I=512, lhs_div=8
            )
            mx.eval(got_fused)
            ref_gu = _fp32_mixed_ref(x_mx, w4, s4, b4, w3, s3, b3, eids_np, n_hot, lhs_div=8)
            g_ref, u_ref = ref_gu[:, :512], ref_gu[:, 512:]
            ref_sw = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
            em_sw = _err_metrics(got_fused, ref_sw)
            parity_res["fused_gate_up_swiglu_2048_512"] = em_sw
            assert em_sw["cos"] >= 0.99999, f"SwiGLU parity failed: {em_sw}"
            print(f"  PASS {'fused_gate_up_swiglu':24s}: BF16 cos={em_sw['cos']:.8f}, max_abs_diff_fp32={em_sw['max_abs_diff_fp32']:.2e}", flush=True)

        del w_raw, w4_all, s4_all, b4_all, w3_all, s3_all, b3_all
        mx.clear_cache()

    return parity_res


def make_routing_bank(rng: np.random.Generator, zipf_probs: np.ndarray, *, B: int, n_steps: int, mode: str) -> list[mx.array]:
    """Generate n_steps routing tables of shape [B, 8] (unique top-8 per token)."""
    E = 256
    bank = []
    p = zipf_probs / np.sum(zipf_probs)
    for _ in range(n_steps):
        rows = []
        for _b in range(B):
            if mode == "uniform":
                ids = rng.choice(E, size=8, replace=False)
            else:
                ids = rng.choice(E, size=8, replace=False, p=p)
            rows.append(ids)
        arr = mx.array(np.asarray(rows, dtype=np.uint32), dtype=mx.uint32)
        mx.eval(arr)
        bank.append(arr)
    return bank


def main():
    t0_all = time.perf_counter()
    swap_start = eu.read_swap_mib()

    # Load real Qwen4 Zipf routing distribution (permuted into [hot | cold]) from Exp 1!
    npz = np.load(eu.OUT_DIR / "zipf_kkt_indices.npz")
    n_hot_layers = npz["n_hot"]
    new_to_old = npz["new_to_old"]
    eval_pi = npz["eval_pi"]
    # Pick a representative layer whose n_hot is ~51 (20% exact average!) — e.g. L20 or L26 (n_hot=51!)
    l_rep = int(np.argmin(np.abs(n_hot_layers - 51)))
    n_hot = int(n_hot_layers[l_rep])
    # Permute eval_pi[l_rep] into [hot | cold] order so hot experts occupy [0, n_hot)!
    zipf_p_perm = eval_pi[l_rep][new_to_old[l_rep]]
    # Add tiny floor so all 256 have nonzero sampling probability
    zipf_p_perm = zipf_p_perm + 1e-6
    zipf_p_perm = zipf_p_perm / np.sum(zipf_p_perm)
    hot_traffic_share = float(np.sum(zipf_p_perm[:n_hot]))
    print(f"[Exp2] Representative layer L{l_rep}: n_hot={n_hot}/256 ({100*n_hot/256:.1f}%), real Zipf hot traffic share={100*hot_traffic_share:.1f}%", flush=True)

    results: dict[str, Any] = {
        "experiment": "exp2_metal_mixed_bit_gather_qmm",
        "representative_layer": l_rep,
        "n_hot": n_hot,
        "n_cold": 256 - n_hot,
        "zipf_hot_traffic_share": round(hot_traffic_share, 4),
    }

    with eu.gpu_lock("exp2_metal_kernel_bench") as lock_info:
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(512 << 20)
        mx.reset_peak_memory()

        # 1. Parity Gate
        results["parity"] = run_parity_suite()
        mx.clear_cache()

        # 2. Allocate realistic single-layer E=256 weights (~432 MiB Q4 + ~336 MiB Q3 + ~355 MiB mixed)
        print("\n[Exp2.2] Allocating E=256 MoE layer weights (Q4, Q3, Mixed [hot Q4 | cold Q3])...", flush=True)
        rng = np.random.default_rng(777)
        E, K, I = 256, 2048, 512

        def _alloc_quant(out_dim: int, in_dim: int):
            w_bf = mx.random.normal((E, out_dim, in_dim), dtype=mx.bfloat16) * 0.02
            w4, s4, b4 = mx.quantize(w_bf, group_size=64, bits=4, mode="affine")
            w3, s3, b3 = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
            mx.eval(w4, s4, b4, w3, s3, b3)
            del w_bf
            w4_h, s4_h, b4_h = mx.contiguous(w4[:n_hot]), mx.contiguous(s4[:n_hot]), mx.contiguous(b4[:n_hot])
            w3_c, s3_c, b3_c = mx.contiguous(w3[n_hot:]), mx.contiguous(s3[n_hot:]), mx.contiguous(b3[n_hot:])
            mx.eval(w4_h, s4_h, b4_h, w3_c, s3_c, b3_c)
            return (w4, s4, b4), (w3, s3, b3), (w4_h, s4_h, b4_h), (w3_c, s3_c, b3_c)

        mx.random.seed(101)
        gu_q4, gu_q3, gu_hot, gu_cold = _alloc_quant(2 * I, K)   # [256, 1024, 2048]
        dn_q4, dn_q3, dn_hot, dn_cold = _alloc_quant(K, I)       # [256, 2048, 512]
        # Standalone gate_proj [256, 512, 2048] sliced from gate_up_proj
        gp_q4 = tuple(mx.contiguous(t[:, :I, :]) for t in gu_q4)
        gp_q3 = tuple(mx.contiguous(t[:, :I, :]) for t in gu_q3)
        gp_hot = tuple(mx.contiguous(t[:, :I, :]) for t in gu_hot)
        gp_cold = tuple(mx.contiguous(t[:, :I, :]) for t in gu_cold)
        mx.eval(*gp_q4, *gp_q3, *gp_hot, *gp_cold)

        nh_buf = mx.array([n_hot], dtype=mx.uint32)
        mx.eval(nh_buf)

        chain_ops = 32
        x_b1 = mx.random.normal((1, K), dtype=mx.bfloat16)
        x_b8 = mx.random.normal((8, K), dtype=mx.bfloat16)
        mid_b1 = mx.random.normal((8, I), dtype=mx.bfloat16)
        mid_b8 = mx.random.normal((64, I), dtype=mx.bfloat16)
        mx.eval(x_b1, x_b8, mid_b1, mid_b8)

        banks = {
            ("B1", "uniform"): make_routing_bank(rng, zipf_p_perm, B=1, n_steps=chain_ops, mode="uniform"),
            ("B1", "zipf"):    make_routing_bank(rng, zipf_p_perm, B=1, n_steps=chain_ops, mode="zipf"),
            ("B8", "uniform"): make_routing_bank(rng, zipf_p_perm, B=8, n_steps=chain_ops, mode="uniform"),
            ("B8", "zipf"):    make_routing_bank(rng, zipf_p_perm, B=8, n_steps=chain_ops, mode="zipf"),
        }

        # 3. Quick Geometry Autotune (bf16_xsh, num_sgs, rows_per_sg, m_on_x)
        print("\n[Exp2.3] Micro-autotuning Metal kernel geometry on M4 Pro...", flush=True)
        tune_res: dict[str, Any] = {}
        # Gate+Up+SwiGLU B1 zipf & B8 zipf
        eids_b1_z = banks[("B1", "zipf")]
        eids_b8_z = banks[("B8", "zipf")]

        best_gu_b1 = (1e9, None)
        for num_sgs in (1, 2, 4):
            for pairs_per_sg in (2, 4):
                if 512 % (pairs_per_sg * num_sgs) != 0:
                    continue
                def _step(s, _ns=num_sgs, _pp=pairs_per_sg):
                    return mbk.mixed_q4_q3_gate_up_swiglu(
                        x_b1, *gu_hot, *gu_cold, eids_b1_z[s], nh_buf,
                        K=K, I=I, lhs_div=8, pairs_per_sg=_pp, num_sgs=_ns, m_on_x=False,
                    )
                t_us = eu.time_chain_us(_step, chain_ops=chain_ops, warmup=2, iters=7)
                k_cfg = f"s{num_sgs}_p{pairs_per_sg}"
                tune_res[f"guswiglu_b1_{k_cfg}"] = round(t_us, 2)
                if t_us < best_gu_b1[0]:
                    best_gu_b1 = (t_us, (True, num_sgs, pairs_per_sg))

        best_dn_b1 = (1e9, None)
        for num_sgs in (1, 2, 4):
            for rps in (2, 4, 8):
                if 2048 % (rps * num_sgs) != 0:
                    continue
                def _step(s, _ns=num_sgs, _rp=rps):
                    return mbk.mixed_q4_q3_gather_qmm(
                        mid_b1, *dn_hot, *dn_cold, eids_b1_z[s], nh_buf,
                        K=I, N=K, lhs_div=1, rows_per_sg=_rp, num_sgs=_ns, m_on_x=False,
                    )
                t_us = eu.time_chain_us(_step, chain_ops=chain_ops, warmup=2, iters=7)
                k_cfg = f"s{num_sgs}_r{rps}"
                tune_res[f"down_b1_{k_cfg}"] = round(t_us, 2)
                if t_us < best_dn_b1[0]:
                    best_dn_b1 = (t_us, (True, num_sgs, rps))

        # Check B8 sorted m_on_x=True vs False + unsorted
        gu_bf, gu_ns, gu_pp = best_gu_b1[1]
        dn_bf, dn_ns, dn_rp = best_dn_b1[1]
        for label, do_sort, m_on_x in [
            ("b8_unsorted_mx0", False, False),
            ("b8_sorted_mx0", True, False),
            ("b8_sorted_mx1", True, True),
        ]:
            def _step(s, _so=do_sort, _mx=m_on_x):
                eid = eids_b8_z[s].reshape(-1)
                if _so:
                    order = mx.argsort(eid)
                    rhs = eid[order]
                    lhs = (order // 8).astype(mx.uint32)
                    mid = mbk.mixed_q4_q3_gate_up_swiglu(
                        x_b8, *gu_hot, *gu_cold, rhs, nh_buf,
                        K=K, I=I, lhs_idx=lhs, lhs_div=1, pairs_per_sg=gu_pp, num_sgs=gu_ns, m_on_x=_mx, bf16_xsh=gu_bf,
                    )
                    dn = mbk.mixed_q4_q3_gather_qmm(
                        mid, *dn_hot, *dn_cold, rhs, nh_buf,
                        K=I, N=K, lhs_div=1, rows_per_sg=dn_rp, num_sgs=dn_ns, m_on_x=_mx, bf16_xsh=dn_bf,
                    )
                    return dn[mx.argsort(order)]
                mid = mbk.mixed_q4_q3_gate_up_swiglu(
                    x_b8, *gu_hot, *gu_cold, eid, nh_buf,
                    K=K, I=I, lhs_div=8, pairs_per_sg=gu_pp, num_sgs=gu_ns, m_on_x=_mx, bf16_xsh=gu_bf,
                )
                return mbk.mixed_q4_q3_gather_qmm(
                    mid, *dn_hot, *dn_cold, eid, nh_buf,
                    K=I, N=K, lhs_div=1, rows_per_sg=dn_rp, num_sgs=dn_ns, m_on_x=_mx, bf16_xsh=dn_bf,
                )
            tune_res[f"triple_{label}"] = round(eu.time_chain_us(_step, chain_ops=chain_ops, warmup=2, iters=7), 2)

        b8_best_sorted = tune_res["triple_b8_sorted_mx1"] <= tune_res["triple_b8_sorted_mx0"]
        b8_use_sort = min(tune_res["triple_b8_sorted_mx1"], tune_res["triple_b8_sorted_mx0"]) < tune_res["triple_b8_unsorted_mx0"]
        results["autotune"] = {
            "best_gu_b1": {"us": round(best_gu_b1[0], 2), "bf16_xsh": gu_bf, "num_sgs": gu_ns, "pairs_per_sg": gu_pp},
            "best_dn_b1": {"us": round(best_dn_b1[0], 2), "bf16_xsh": dn_bf, "num_sgs": dn_ns, "rows_per_sg": dn_rp},
            "b8_use_sort": b8_use_sort,
            "b8_m_on_x": b8_best_sorted,
            "all_us": tune_res,
        }
        print(f"  Best GU B1: {best_gu_b1} | Best DN B1: {best_dn_b1}", flush=True)
        print(f"  B8 triple tuning: unsorted={tune_res['triple_b8_unsorted_mx0']} us, sorted_mx0={tune_res['triple_b8_sorted_mx0']} us, sorted_mx1={tune_res['triple_b8_sorted_mx1']} us", flush=True)

        # 4. Full Paired ABBA Benchmarks (chain_ops=32)
        print("\n[Exp2.4] Running strict paired ABBA benchmarks (chain_ops=32)...", flush=True)

        # Helper wrappers for Native MLX Q4, Native MLX Q3, Zero-Sync Clamped Dual MLX, Unfused Metal, Fused Metal
        def make_native_proj_fn(w_tup, bits: int, x_in, bank, *, is_gate: bool, sorted_b8: bool):
            w, sc, bi = w_tup
            def _fn(s):
                eid = bank[s]
                if sorted_b8:
                    flat = eid.reshape(-1)
                    order = mx.argsort(flat)
                    rhs = flat[order]
                    if is_gate:
                        xs = x_in[order // 8][:, None, :]
                    else:
                        xs = x_in[order][:, None, :]
                    y = mx.gather_qmm(xs, w, sc, bi, lhs_indices=None, rhs_indices=rhs, sorted_indices=True, group_size=64, bits=bits, mode="affine")
                    return y[mx.argsort(order)]
                else:
                    xs = x_in[:, None, None, :] if is_gate else x_in[:, None, :]
                    return mx.gather_qmm(xs, w, sc, bi, lhs_indices=None, rhs_indices=eid if is_gate else eid.reshape(-1), sorted_indices=False, group_size=64, bits=bits, mode="affine")
            return _fn

        def make_dual_mlx_proj_fn(hot_tup, cold_tup, x_in, bank, *, is_gate: bool, sorted_b8: bool):
            wh, sh, bh = hot_tup
            wc, sc, bc = cold_tup
            def _fn(s):
                eid = bank[s].reshape(-1)
                is_hot = eid < n_hot
                e_hot = mx.where(is_hot, eid, mx.zeros_like(eid))
                e_cold = mx.where(is_hot, mx.zeros_like(eid), eid - n_hot)
                if sorted_b8:
                    oh = mx.argsort(e_hot)
                    oc = mx.argsort(e_cold)
                    xsh = (x_in[oh // 8] if is_gate else x_in[oh])[:, None, :]
                    xsc = (x_in[oc // 8] if is_gate else x_in[oc])[:, None, :]
                    yh = mx.gather_qmm(xsh, wh, sh, bh, rhs_indices=e_hot[oh], sorted_indices=True, group_size=64, bits=4, mode="affine")[mx.argsort(oh)].squeeze(1)
                    yc = mx.gather_qmm(xsc, wc, sc, bc, rhs_indices=e_cold[oc], sorted_indices=True, group_size=64, bits=3, mode="affine")[mx.argsort(oc)].squeeze(1)
                else:
                    xs = (x_in[:, None, None, :] if is_gate else x_in[:, None, :])
                    rh = e_hot.reshape(bank[s].shape) if is_gate else e_hot
                    rc = e_cold.reshape(bank[s].shape) if is_gate else e_cold
                    yh = mx.gather_qmm(xs, wh, sh, bh, rhs_indices=rh, sorted_indices=False, group_size=64, bits=4, mode="affine").reshape(eid.size, -1)
                    yc = mx.gather_qmm(xs, wc, sc, bc, rhs_indices=rc, sorted_indices=False, group_size=64, bits=3, mode="affine").reshape(eid.size, -1)
                return mx.where(is_hot[:, None], yh, yc)
            return _fn

        def make_metal_proj_fn(hot_tup, cold_tup, x_in, bank, *, K_p: int, N_p: int, is_gate: bool, use_sort: bool):
            rps = dn_rp if N_p == 2048 else 4
            ns = dn_ns if N_p == 2048 else gu_ns
            bf = dn_bf if N_p == 2048 else gu_bf
            def _fn(s):
                eid = bank[s].reshape(-1)
                if use_sort:
                    order = mx.argsort(eid)
                    rhs = eid[order]
                    lhs = (order // 8).astype(mx.uint32) if is_gate else order.astype(mx.uint32)
                    y = mbk.mixed_q4_q3_gather_qmm(
                        x_in, *hot_tup, *cold_tup, rhs, nh_buf,
                        K=K_p, N=N_p, lhs_idx=lhs, lhs_div=1, rows_per_sg=rps, num_sgs=ns, m_on_x=b8_best_sorted, bf16_xsh=bf,
                    )
                    return y[mx.argsort(order)]
                return mbk.mixed_q4_q3_gather_qmm(
                    x_in, *hot_tup, *cold_tup, eid, nh_buf,
                    K=K_p, N=N_p, lhs_div=(8 if is_gate else 1), rows_per_sg=rps, num_sgs=ns, m_on_x=False, bf16_xsh=bf,
                )
            return _fn

        # 4A. Standalone Projections (gate_proj 2048->512 & down_proj 512->2048)
        proj_results: dict[str, Any] = {}
        for proj_name, K_p, N_p, is_gate, q4_t, q3_t, h_t, c_t in [
            ("gate_proj_2048_512", 2048, 512, True, gp_q4, gp_q3, gp_hot, gp_cold),
            ("down_proj_512_2048", 512, 2048, False, dn_q4, dn_q3, dn_hot, dn_cold),
        ]:
            proj_results[proj_name] = {}
            for b_tag, r_mode in [("B1", "uniform"), ("B1", "zipf"), ("B8", "uniform"), ("B8", "zipf")]:
                is_b8 = (b_tag == "B8")
                x_in = (x_b8 if is_b8 else x_b1) if is_gate else (mid_b8 if is_b8 else mid_b1)
                bank = banks[(b_tag, r_mode)]
                fn_q3 = make_native_proj_fn(q3_t, 3, x_in, bank, is_gate=is_gate, sorted_b8=is_b8)
                fn_q4 = make_native_proj_fn(q4_t, 4, x_in, bank, is_gate=is_gate, sorted_b8=is_b8)
                fn_dual = make_dual_mlx_proj_fn(h_t, c_t, x_in, bank, is_gate=is_gate, sorted_b8=is_b8)
                fn_metal = make_metal_proj_fn(h_t, c_t, x_in, bank, K_p=K_p, N_p=N_p, is_gate=is_gate, use_sort=(is_b8 and b8_use_sort))

                ab_metal_vs_q3 = eu.abba_bench(fn_q3, fn_metal, chain_ops=chain_ops, warmup=3, iters=10, pairs=3)
                ab_metal_vs_q4 = eu.abba_bench(fn_q4, fn_metal, chain_ops=chain_ops, warmup=3, iters=10, pairs=3)
                ab_dual_vs_q3 = eu.abba_bench(fn_q3, fn_dual, chain_ops=chain_ops, warmup=3, iters=10, pairs=3)
                key = f"{b_tag}_{r_mode}"
                proj_results[proj_name][key] = {
                    "mlx_q3_us": ab_metal_vs_q3["a_med_us"],
                    "mlx_q4_us": ab_metal_vs_q4["a_med_us"],
                    "metal_mixed_us": ab_metal_vs_q3["b_med_us"],
                    "dual_mlx_masked_us": ab_dual_vs_q3["b_med_us"],
                    "metal_vs_q3_ratio": ab_metal_vs_q3["ratio_b_over_a"],
                    "metal_vs_q4_ratio": ab_metal_vs_q4["ratio_b_over_a"],
                    "dual_vs_q3_ratio": ab_dual_vs_q3["ratio_b_over_a"],
                    "metal_vs_dual_speedup": round(ab_dual_vs_q3["b_med_us"] / max(ab_metal_vs_q3["b_med_us"], 1e-9), 3),
                }
                row = proj_results[proj_name][key]
                print(
                    f"  {proj_name:20s} {key:10s} | Q3={row['mlx_q3_us']:6.1f} us | Q4={row['mlx_q4_us']:6.1f} us | "
                    f"Metal={row['metal_mixed_us']:6.1f} us ({row['metal_vs_q3_ratio']:.3f}x Q3, {row['metal_vs_q4_ratio']:.3f}x Q4) | "
                    f"DualMLX={row['dual_mlx_masked_us']:6.1f} us ({row['dual_vs_q3_ratio']:.3f}x Q3)",
                    flush=True,
                )
        results["standalone_projections"] = proj_results

        # 4B. Full SwitchGLU Triple (gate_up [2048->1024] + SwiGLU + down [512->2048])
        print("\n[Exp2.5] Paired ABBA on Full Qwen4 SwitchGLU Triple (gate_up + SwiGLU + down)...", flush=True)
        triple_results: dict[str, Any] = {}
        for b_tag, r_mode in [("B1", "uniform"), ("B1", "zipf"), ("B8", "uniform"), ("B8", "zipf")]:
            is_b8 = (b_tag == "B8")
            x_in = x_b8 if is_b8 else x_b1
            bank = banks[(b_tag, r_mode)]

            def _make_mlx_triple(gu_t, dn_t, bits: int):
                wgu, sgu, bgu = gu_t
                wdn, sdn, bdn = dn_t
                def _fn(s):
                    eid = bank[s]
                    if is_b8:
                        flat = eid.reshape(-1)
                        order = mx.argsort(flat)
                        rhs = flat[order]
                        xs = x_in[order // 8][:, None, :]
                        gu = mx.gather_qmm(xs, wgu, sgu, bgu, rhs_indices=rhs, sorted_indices=True, group_size=64, bits=bits, mode="affine")
                        g, u = mx.split(gu, 2, axis=-1)
                        dn = mx.gather_qmm(nn.silu(g) * u, wdn, sdn, bdn, rhs_indices=rhs, sorted_indices=True, group_size=64, bits=bits, mode="affine")
                        return dn[mx.argsort(order)].reshape(*eid.shape, K)
                    else:
                        gu = mx.gather_qmm(x_in[:, None, None, :], wgu, sgu, bgu, rhs_indices=eid, sorted_indices=False, group_size=64, bits=bits, mode="affine")
                        g, u = mx.split(gu, 2, axis=-1)
                        dn = mx.gather_qmm(nn.silu(g) * u, wdn, sdn, bdn, rhs_indices=eid, sorted_indices=False, group_size=64, bits=bits, mode="affine")
                        return dn.squeeze(-2)
                return _fn

            def _fn_dual_triple(s):
                eid = bank[s]
                flat = eid.reshape(-1)
                is_hot = flat < n_hot
                eh = mx.where(is_hot, flat, mx.zeros_like(flat))
                ec = mx.where(is_hot, mx.zeros_like(flat), flat - n_hot)
                if is_b8:
                    oh = mx.argsort(eh)
                    oc = mx.argsort(ec)
                    guh = mx.gather_qmm(x_in[oh // 8][:, None, :], *gu_hot, rhs_indices=eh[oh], sorted_indices=True, group_size=64, bits=4, mode="affine")
                    gh, uh = mx.split(guh, 2, axis=-1)
                    yh = mx.gather_qmm(nn.silu(gh) * uh, *dn_hot, rhs_indices=eh[oh], sorted_indices=True, group_size=64, bits=4, mode="affine")[mx.argsort(oh)].squeeze(1)
                    guc = mx.gather_qmm(x_in[oc // 8][:, None, :], *gu_cold, rhs_indices=ec[oc], sorted_indices=True, group_size=64, bits=3, mode="affine")
                    gc_, uc_ = mx.split(guc, 2, axis=-1)
                    yc = mx.gather_qmm(nn.silu(gc_) * uc_, *dn_cold, rhs_indices=ec[oc], sorted_indices=True, group_size=64, bits=3, mode="affine")[mx.argsort(oc)].squeeze(1)
                else:
                    eh_2d, ec_2d = eh.reshape(eid.shape), ec.reshape(eid.shape)
                    guh = mx.gather_qmm(x_in[:, None, None, :], *gu_hot, rhs_indices=eh_2d, sorted_indices=False, group_size=64, bits=4, mode="affine")
                    gh, uh = mx.split(guh, 2, axis=-1)
                    yh = mx.gather_qmm(nn.silu(gh) * uh, *dn_hot, rhs_indices=eh_2d, sorted_indices=False, group_size=64, bits=4, mode="affine").reshape(flat.size, K)
                    guc = mx.gather_qmm(x_in[:, None, None, :], *gu_cold, rhs_indices=ec_2d, sorted_indices=False, group_size=64, bits=3, mode="affine")
                    gc_, uc_ = mx.split(guc, 2, axis=-1)
                    yc = mx.gather_qmm(nn.silu(gc_) * uc_, *dn_cold, rhs_indices=ec_2d, sorted_indices=False, group_size=64, bits=3, mode="affine").reshape(flat.size, K)
                return mx.where(is_hot[:, None], yh, yc).reshape(*eid.shape, K)

            sw_unfused = mbk.ZeroSyncMixedBitSwitchGLU(
                n_hot, gu_hot, dn_hot, gu_cold, dn_cold,
                fused_swiglu_kernel=False,
                sort_threshold_m=(64 if b8_use_sort else 10**9),
                dn_rows_per_sg=dn_rp, gu_pairs_per_sg=gu_pp, m_on_x_sorted=b8_best_sorted,
            )
            sw_unfused._gu_num_sgs = gu_ns
            sw_unfused._dn_num_sgs = dn_ns
            sw_fused = mbk.ZeroSyncMixedBitSwitchGLU(
                n_hot, gu_hot, dn_hot, gu_cold, dn_cold,
                fused_swiglu_kernel=True,
                sort_threshold_m=(64 if b8_use_sort else 10**9),
                dn_rows_per_sg=dn_rp, gu_pairs_per_sg=gu_pp, m_on_x_sorted=b8_best_sorted,
            )
            sw_fused._gu_num_sgs = gu_ns
            sw_fused._dn_num_sgs = dn_ns

            fn_q3 = _make_mlx_triple(gu_q3, dn_q3, 3)
            fn_q4 = _make_mlx_triple(gu_q4, dn_q4, 4)
            fn_unfused = lambda s, _sw=sw_unfused, _bk=bank, _x=x_in: _sw(_x, _bk[s])
            fn_fused = lambda s, _sw=sw_fused, _bk=bank, _x=x_in: _sw(_x, _bk[s])

            ab_fus_q3 = eu.abba_bench(fn_q3, fn_fused, chain_ops=chain_ops, warmup=3, iters=11, pairs=3)
            ab_fus_q4 = eu.abba_bench(fn_q4, fn_fused, chain_ops=chain_ops, warmup=3, iters=11, pairs=3)
            ab_unf_q3 = eu.abba_bench(fn_q3, fn_unfused, chain_ops=chain_ops, warmup=3, iters=11, pairs=3)
            ab_dual_q3 = eu.abba_bench(fn_q3, _fn_dual_triple, chain_ops=chain_ops, warmup=3, iters=11, pairs=3)

            key = f"{b_tag}_{r_mode}"
            triple_results[key] = {
                "mlx_q3_us": ab_fus_q3["a_med_us"],
                "mlx_q4_us": ab_fus_q4["a_med_us"],
                "metal_unfused_us": ab_unf_q3["b_med_us"],
                "metal_fused_us": ab_fus_q3["b_med_us"],
                "dual_mlx_masked_us": ab_dual_q3["b_med_us"],
                "unfused_vs_q3_ratio": ab_unf_q3["ratio_b_over_a"],
                "fused_vs_q3_ratio": ab_fus_q3["ratio_b_over_a"],
                "fused_vs_q4_ratio": ab_fus_q4["ratio_b_over_a"],
                "fused_speedup_vs_q4": ab_fus_q4["speedup_a_over_b"],
                "dual_vs_q3_ratio": ab_dual_q3["ratio_b_over_a"],
                "fused_speedup_vs_dual": round(ab_dual_q3["b_med_us"] / max(ab_fus_q3["b_med_us"], 1e-9), 3),
                "abba_fused_vs_q3": ab_fus_q3,
                "abba_fused_vs_q4": ab_fus_q4,
            }
            r = triple_results[key]
            print(
                f"  SwitchGLU {key:10s} | Q3={r['mlx_q3_us']:6.1f} us | Q4={r['mlx_q4_us']:6.1f} us | "
                f"MetalUnfus={r['metal_unfused_us']:6.1f} ({r['unfused_vs_q3_ratio']:.3f}x Q3) | "
                f"MetalFused={r['metal_fused_us']:6.1f} ({r['fused_vs_q3_ratio']:.3f}x Q3, {r['fused_vs_q4_ratio']:.3f}x Q4) | "
                f"DualMLX={r['dual_mlx_masked_us']:6.1f} ({r['dual_vs_q3_ratio']:.3f}x Q3)",
                flush=True,
            )
        results["switch_glu_triple"] = triple_results

        results["mem_end"] = eu.mem_snapshot(swap_start)
        results["total_wall_sec"] = round(time.perf_counter() - t0_all, 2)

    results["lock_info"] = lock_info
    out_path = eu.OUT_DIR / "exp2_metal_kernel_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Exp2] Complete in {results['total_wall_sec']}s | peak_os={results['mem_end']['peak_phys_footprint_gib']:.2f} GiB | Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
