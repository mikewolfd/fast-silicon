#!/usr/bin/env python3
"""True-BF16 Google Gemma-4-E2B Validation + AWQ/GPTQ Orthogonality on Gemma-4-E2B & Qwen3.5-4B.

Closes Reviewer-2 Gaps #1 and #2 for Paper #2:
  1. True BF16 (zero prior quantization) non-Qwen architecture validation on Google Gemma-4-E2B-it-bf16
     (35 layers, 262K vocab, sandwich RMSNorm, 20 KV-shared layers, PLE, double-wide L15..34 MLPs,
     final logit softcap=30.0):
       - Theorem 1(1) / Prop 9.1 singularity-free Fisher-Rao chord bound from true BF16 across R in {2..6}.
       - 35-layer single-layer 3-bit RTN sensitivity sweep + weight kurtosis falsification.
       - Forking-Token (H >= 0.3) O(V) Hutchinson KKT with exact 0-1 knapsack for heterogeneous P_l.
       - Parameter-matched 3.2545 bpw (14/55 MLP param-units) comparison across RTN, AWQ, and GPTQ.
  2. Orthogonality to AWQ (activation-aware salient-channel scaling) & GPTQ (exact block-64 Cholesky
     Hessian column error compensation) on BOTH true-BF16 Gemma-4-E2B AND Qwen3.5-4B.

Usage:
    python run_bf16_gemma4_and_awq_gptq.py --mode all
    python run_bf16_gemma4_and_awq_gptq.py --mode gemma4_bf16
    python run_bf16_gemma4_and_awq_gptq.py --mode qwen35_awq_gptq
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("FAST_QWEN3_USE_GDN_METAL", "1")

FAST_SILICON = Path("/Users/mikewolfd/Work/fast-silicon")
for _p in (
    FAST_SILICON / "packages" / "fast-shared" / "src",
    FAST_SILICON / "packages" / "fast-gemma4" / "src",
    FAST_SILICON / "packages" / "fast-qwen3" / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PAPER_DIR = Path(__file__).resolve().parent.parent
EXP_UTIL_DIR = PAPER_DIR / "exp_w3ie_per_expert_metal"
if str(EXP_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_UTIL_DIR))

from exp_util import (  # noqa: E402
    MATH500_PATH,
    gpu_lock,
    load_math500_stratified,
    mem_snapshot,
    read_swap_mib,
)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

OUT_DIR = PAPER_DIR / "exp_bf16_gemma4_awq_gptq"
GEMMA4_BF16_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--gemma-4-e2b-it-bf16"
    "/snapshots/fb0b166bbb9a0eb4b37915bfc515a197c9122f39"
)
QWEN35_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit"
    "/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
)
QWEN35_CALIB_RECEIPT = PAPER_DIR / "exp_2994_math500" / "calibration_receipt.json"


# =============================================================================
# Shared Math, Knapsack, Metrics, and Quantizers (RTN, AWQ, GPTQ)
# =============================================================================


def sharp_c_H(w: float) -> float:
    """Exact Theorem 1(1) / Prop 9.1 constant c_H(w) = (e^w (w - 1) + 1) / (2 (e^{w/2} - 1)^2)."""
    if w <= 1e-7:
        return 1.0
    if w > 50.0:
        return 0.5 * (w - 1.0)
    ew = math.exp(w)
    eh = math.exp(0.5 * w)
    return (ew * (w - 1.0) + 1.0) / (2.0 * (eh - 1.0) ** 2)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-18 else 0.0


def solve_exact_knapsack_01(values: np.ndarray, costs: list[int], budget: int) -> list[int]:
    """Exact 0-1 knapsack selecting layers maximizing sum(values[l]) subject to sum(costs[l]) <= budget."""
    n = len(costs)
    dp = np.full((n + 1, budget + 1), -1e30, dtype=np.float64)
    dp[0, :] = 0.0
    take = np.zeros((n, budget + 1), dtype=bool)
    for i in range(n):
        c = int(costs[i])
        v = float(values[i])
        for b in range(budget + 1):
            best = dp[i, b]
            if b >= c and dp[i, b - c] + v > best + 1e-15:
                best = dp[i, b - c] + v
                take[i, b] = True
            dp[i + 1, b] = best
    chosen: list[int] = []
    rem = budget
    for i in range(n - 1, -1, -1):
        if take[i, rem]:
            chosen.append(i)
            rem -= int(costs[i])
    return sorted(chosen)


def weight_kurtosis_excess(w_f32: mx.array) -> float:
    """Excess kurtosis E[(w - mu)^4] / Var(w)^2 - 3."""
    wf = w_f32.reshape(-1)
    mu = mx.mean(wf)
    d = wf - mu
    var = mx.mean(d * d)
    m4 = mx.mean((d * d) * (d * d))
    mx.eval(var, m4)
    v = float(var.item())
    return float(m4.item()) / max(v * v, 1e-30) - 3.0


def group_range_var_f32(w_f32: mx.array, group_size: int = 64) -> mx.array:
    out_d, in_d = w_f32.shape
    wg = w_f32.reshape(out_d, in_d // group_size, group_size)
    rng = mx.max(wg, axis=-1) - mx.min(wg, axis=-1)
    return (rng * rng) / 12.0


def dequant_linear_f32(lin: nn.Module) -> mx.array:
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(
            lin.weight,
            lin.scales.astype(mx.float32),
            lin.biases.astype(mx.float32) if getattr(lin, "biases", None) is not None else None,
            group_size=lin.group_size,
            bits=lin.bits,
            mode=lin.mode,
            dtype=mx.float32,
        )
    return lin.weight.astype(mx.float32)


class ScaledQuantizedLinear(nn.Module):
    """Exact zero-overhead AWQ quantized linear: applies pre-input scaling (1/s) then QuantizedLinear(Q(W*s))."""

    def __init__(self, q_lin: nn.QuantizedLinear, inv_scale: mx.array) -> None:
        super().__init__()
        self.q_lin = q_lin
        self.inv_scale = inv_scale  # shape [in_features], bfloat16/float16

    def __call__(self, x: mx.array) -> mx.array:
        return self.q_lin(x * self.inv_scale.astype(x.dtype))


class CastLinear(nn.Module):
    """Plain Linear wrapper preserving activation dtype for continuous chord perturbation checks."""

    def __init__(self, weight: mx.array) -> None:
        super().__init__()
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return (x.astype(self.weight.dtype) @ self.weight.T).astype(x.dtype)


def make_qlinear_from_weight(
    w_bf16: mx.array,
    *,
    bits: int,
    group_size: int = 64,
) -> nn.QuantizedLinear:
    out_d, in_d = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    wq, sc, bi = mx.quantize(w_bf16, group_size=group_size, bits=bits, mode="affine")
    ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=group_size, bits=bits, mode="affine")
    ql.weight = wq
    ql.scales = sc
    ql.biases = bi
    return ql


def eval_output_mse(w_ref_f32: mx.array, w_hat_f32: mx.array, x_f32: mx.array) -> float:
    """Exact calibration output MSE mean((X @ (W - W_hat)^T)^2) computed in chunks to bound peak RAM."""
    diff = w_ref_f32 - w_hat_f32  # [O, I]
    n_tok = int(x_f32.shape[0])
    acc = 0.0
    chunk = 512
    for s in range(0, n_tok, chunk):
        xc = x_f32[s : s + chunk]
        err = xc @ diff.T
        val = mx.sum(err * err)
        mx.eval(val)
        acc += float(val.item())
    return acc / float(max(1, n_tok * int(w_ref_f32.shape[0])))


def quantize_rtn_linear(
    w_f32: mx.array,
    x_cal_f32: mx.array | None,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[nn.Module, dict[str, float]]:
    ql = make_qlinear_from_weight(w_f32.astype(act_dtype), bits=bits, group_size=group_size)
    mx.eval(ql.weight, ql.scales, ql.biases)
    info: dict[str, float] = {}
    if x_cal_f32 is not None:
        w_hat = dequant_linear_f32(ql)
        info["cal_mse"] = eval_output_mse(w_f32, w_hat, x_cal_f32)
    return ql, info


def quantize_awq_linear(
    w_f32: mx.array,
    x_cal_f32: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> tuple[nn.Module, dict[str, float]]:
    """Exact AWQ (Lin et al., MLSys 2024): salient-channel scaling grid search minimizing output MSE."""
    sx = mx.maximum(mx.mean(mx.abs(x_cal_f32), axis=0), mx.array(1e-5, dtype=mx.float32))
    mx.eval(sx)

    best_mse = float("inf")
    best_alpha = 0.0
    best_s = mx.ones_like(sx)
    best_ql: nn.QuantizedLinear | None = None

    for alpha in alphas:
        if alpha == 0.0:
            s = mx.ones_like(sx)
        else:
            s_raw = mx.power(sx, alpha)
            s_norm = mx.sqrt(mx.max(s_raw) * mx.min(s_raw))
            s = mx.clip(s_raw / mx.maximum(s_norm, mx.array(1e-8, dtype=mx.float32)), 1e-4, 1e4)
        w_scaled = (w_f32 * s[None, :]).astype(act_dtype)
        ql = make_qlinear_from_weight(w_scaled, bits=bits, group_size=group_size)
        w_hat = dequant_linear_f32(ql) / s[None, :]
        mse = eval_output_mse(w_f32, w_hat, x_cal_f32)
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_s = s
            best_ql = ql

    assert best_ql is not None
    inv_s = (1.0 / best_s).astype(act_dtype)
    mx.eval(best_ql.weight, best_ql.scales, best_ql.biases, inv_s)
    mod = ScaledQuantizedLinear(best_ql, inv_s) if best_alpha > 0.0 else best_ql
    return mod, {"cal_mse": best_mse, "best_alpha": best_alpha}


def compute_gptq_cholesky_hinv(x_cal_f32: mx.array, damp_ratio: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact upper-triangular Cholesky factor U of damped H^{-1} where H = (2/N) X^T X."""
    n_tok = int(x_cal_f32.shape[0])
    # Compute H = (2/N) X^T X on GPU in float32, transfer once to CPU float32 Accelerate LAPACK
    h_mx = (2.0 / float(max(1, n_tok))) * (x_cal_f32.T @ x_cal_f32)
    mx.eval(h_mx)
    H = np.array(h_mx, dtype=np.float32, copy=True)
    del h_mx
    diag = np.diag(H)
    dead = diag <= 1e-12
    if np.any(dead):
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))
    base_damp = max(damp_ratio * mean_diag, 1e-6)

    # Exact Cholesky with progressive damping guard (Frantar et al., ICLR 2023)
    in_d = H.shape[0]
    idx = np.arange(in_d)
    U: np.ndarray | None = None
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 100.0):
        try:
            Hd = H.copy()
            Hd[idx, idx] += np.float32(base_damp * mult)
            L = np.linalg.cholesky(Hd)
            # Invert lower-triangular L via triangular solve -> H_inv = L^{-T} @ L^{-1}
            Linv = np.linalg.solve(L, np.eye(in_d, dtype=np.float32))
            Hinv = Linv.T @ Linv
            # Symmetrize and take upper Cholesky factor U such that U^T U = Hinv (equivalently L_inv^T? Wait:
            # in Frantar et al. Alg 1, we need upper-triangular U with Hinv = U^T U!
            # Wait: check algebra! If Hinv = U^T U where U is upper-triangular, then
            # Hinv[0, 0] = U[0,0]^2, and Schur complement after eliminating col 0 matches U[0, 1:] / U[0,0]!
            # Let's verify: np.linalg.cholesky(Hinv[::-1, ::-1])[::-1, ::-1].T gives exact upper U with U^T U = Hinv!
            # Wait: let's double-check! Standard Cholesky gives C lower-tri with C C^T = A.
            # If we compute C = cholesky(Hinv) lower-tri, then C^T is upper-tri and (C^T)^T (C^T) = C C^T = Hinv!
            # YES!! C = cholesky(Hinv) is lower-triangular, so U = C.T is UPPER-triangular and U.T @ U = C @ C.T = Hinv!!
            # Wait: check the 2x2 Schur complement!
            # Hinv = [[a, b], [b, d]]. C = [[sqrt(a), 0], [b/sqrt(a), sqrt(d - b^2/a)]].
            # U = C.T = [[sqrt(a), b/sqrt(a)], [0, sqrt(d - b^2/a)]].
            # Look at row 0 of U: U[0,0] = sqrt(a), U[0,1] = b/sqrt(a), so U[0,1] / U[0,0] = b / a = Hinv[0,1] / Hinv[0,0]!!
            # AND the Schur complement of Hinv w.r.t. (0,0) is d - b^2/a = U[1,1]^2!!
            # EXACT!! That's the famous Frantar et al. Lemma / Alg 1 identity!
            Hinv = 0.5 * (Hinv + Hinv.T)
            U = np.linalg.cholesky(Hinv).T
            break
        except np.linalg.LinAlgError:
            continue
    if U is None:
        raise RuntimeError("GPTQ Cholesky failed even with 100x damping")
    return U, dead


def pack_q_int_mlx(
    q_int: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> nn.QuantizedLinear:
    """Bit-exact MLX affine uint32 packer for GPTQ integer codes (zero repacking loss)."""
    out_d, in_d = q_int.shape
    q_u32 = np.ascontiguousarray(q_int, dtype=np.uint32)
    if bits == 4:
        q = q_u32.reshape(out_d, in_d // 8, 8)
        w = np.zeros((out_d, in_d // 8), dtype=np.uint32)
        for k in range(8):
            w |= q[:, :, k] << np.uint32(4 * k)
    elif bits == 3:
        # Pack 32 x 3-bit values = 96 bits into 3 uint32 words
        q = q_u32.reshape(out_d, in_d // 32, 32)
        w0 = np.zeros((out_d, in_d // 32), dtype=np.uint32)
        w1 = np.zeros((out_d, in_d // 32), dtype=np.uint32)
        w2 = np.zeros((out_d, in_d // 32), dtype=np.uint32)
        for k in range(32):
            bitpos = 3 * k
            word = bitpos // 32
            sh = np.uint32(bitpos % 32)
            val = q[:, :, k]
            if word == 0:
                w0 |= val << sh
                if bitpos % 32 > 29:
                    w1 |= val >> np.uint32(32 - (bitpos % 32))
            elif word == 1:
                w1 |= val << sh
                if bitpos % 32 > 29:
                    w2 |= val >> np.uint32(32 - (bitpos % 32))
            else:
                w2 |= val << sh
        w = np.stack([w0, w1, w2], axis=-1).reshape(out_d, (in_d * 3) // 32)
    else:
        raise ValueError(f"Unsupported bits={bits}")

    ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=group_size, bits=bits, mode="affine")
    ql.weight = mx.array(w, dtype=mx.uint32)
    ql.scales = mx.array(scales, dtype=act_dtype)
    ql.biases = mx.array(biases, dtype=act_dtype)
    mx.eval(ql.weight, ql.scales, ql.biases)
    return ql


def quantize_gptq_linear(
    w_f32: mx.array,
    x_cal_f32: mx.array,
    U_hinv: np.ndarray,
    dead: np.ndarray,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[nn.Module, dict[str, float]]:
    """Exact Block-64 GPTQ (Frantar et al., ICLR 2023) with bit-exact MLX g=64 affine packing."""
    W = np.array(w_f32, dtype=np.float32, copy=True)  # [O, I]
    if np.any(dead):
        W[:, dead] = 0.0
    out_d, in_d = W.shape
    n_groups = in_d // group_size
    Q_int = np.zeros((out_d, in_d), dtype=np.uint32)
    Q_val = np.zeros((out_d, in_d), dtype=np.float32)
    scales_arr = np.zeros((out_d, n_groups), dtype=np.float32)
    biases_arr = np.zeros((out_d, n_groups), dtype=np.float32)
    maxq = float((1 << bits) - 1)

    for g_idx, i1 in enumerate(range(0, in_d, group_size)):
        i2 = min(i1 + group_size, in_d)
        cnt = i2 - i1
        W1 = W[:, i1:i2].copy()
        Err1 = np.zeros_like(W1)
        U1 = U_hinv[i1:i2, i1:i2]

        # Fit exact MLX affine group scale & bias rounded to act_dtype BEFORE compensation!
        w_min = np.min(W1, axis=1)
        w_max = np.max(W1, axis=1)
        sc_raw = np.maximum((w_max - w_min) / maxq, np.float32(1e-8))
        bi_raw = w_min
        # Round (scale, bias) through act_dtype so GPTQ compensates the exact runtime grid!
        sc_act = np.asarray(mx.array(sc_raw, dtype=act_dtype).astype(mx.float32))
        bi_act = np.asarray(mx.array(bi_raw, dtype=act_dtype).astype(mx.float32))
        sc_act = np.where(sc_act > 0.0, sc_act, np.float32(1e-6))
        scales_arr[:, g_idx] = sc_act
        biases_arr[:, g_idx] = bi_act

        inv_scale = 1.0 / sc_act
        for j in range(cnt):
            w_col = W1[:, j]
            d = U1[j, j]
            q_k = np.clip(np.round((w_col - bi_act) * inv_scale), 0.0, maxq)
            q_v = bi_act + sc_act * q_k
            Q_int[:, i1 + j] = q_k.astype(np.uint32)
            Q_val[:, i1 + j] = q_v
            err = (w_col - q_v) / d
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= np.outer(err, U1[j, j + 1 :])

        if i2 < in_d:
            W[:, i2:] -= Err1 @ U_hinv[i1:i2, i2:]

    ql = pack_q_int_mlx(Q_int, scales_arr, biases_arr, bits=bits, group_size=group_size, act_dtype=act_dtype)
    w_hat = dequant_linear_f32(ql)
    mse = eval_output_mse(w_f32, w_hat, x_cal_f32)
    repack_err = float(mx.max(mx.abs(w_hat - mx.array(Q_val, dtype=mx.float32))).item())
    return ql, {"cal_mse": mse, "repack_max_err": repack_err}


@mx.compile
def eval_logit_metrics_chunk(z_ref_f32: mx.array, z_q_f32: mx.array):
    """Compiled exact KL, Hellinger^2, osc, top-1 match, and reference entropy per token."""
    lse_r = mx.logsumexp(z_ref_f32, axis=-1, keepdims=True)
    log_p = z_ref_f32 - lse_r
    p = mx.exp(log_p)
    ent = -mx.sum(p * log_p, axis=-1)

    lse_q = mx.logsumexp(z_q_f32, axis=-1, keepdims=True)
    log_q = z_q_f32 - lse_q
    q = mx.exp(log_q)

    kl = mx.maximum(mx.sum(p * (log_p - log_q), axis=-1), 0.0)
    hell2 = mx.maximum(1.0 - mx.sum(mx.sqrt(mx.maximum(p * q, 0.0)), axis=-1), 0.0)
    dz = z_q_f32 - z_ref_f32
    osc = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
    top1_eq = (mx.argmax(z_ref_f32, axis=-1) == mx.argmax(z_q_f32, axis=-1)).astype(mx.float32)
    return kl, hell2, osc, top1_eq, ent


def aggregate_metrics(
    z_ref_list: list[mx.array],
    z_q_list: list[mx.array],
    *,
    fork_threshold: float = 0.3,
) -> dict[str, float]:
    kls, h2s, oscs, t1s, ents = [], [], [], [], []
    for zr, zq in zip(z_ref_list, z_q_list):
        zr2 = zr.reshape(-1, zr.shape[-1]).astype(mx.float32)
        zq2 = zq.reshape(-1, zq.shape[-1]).astype(mx.float32)
        # Process in chunks of 128 rows so 262K vocab stays lightweight
        for s in range(0, int(zr2.shape[0]), 128):
            kl, h2, osc, t1, ent = eval_logit_metrics_chunk(zr2[s : s + 128], zq2[s : s + 128])
            mx.eval(kl, h2, osc, t1, ent)
            kls.append(np.asarray(kl, dtype=np.float64))
            h2s.append(np.asarray(h2, dtype=np.float64))
            oscs.append(np.asarray(osc, dtype=np.float64))
            t1s.append(np.asarray(t1, dtype=np.float64))
            ents.append(np.asarray(ent, dtype=np.float64))
    kl_a = np.concatenate(kls)
    h2_a = np.concatenate(h2s)
    osc_a = np.concatenate(oscs)
    t1_a = np.concatenate(t1s)
    ent_a = np.concatenate(ents)
    fork_mask = ent_a >= fork_threshold
    kl_fork = float(np.mean(kl_a[fork_mask])) if np.any(fork_mask) else float(np.mean(kl_a))
    t1_fork = float(np.mean(t1_a[fork_mask])) if np.any(fork_mask) else float(np.mean(t1_a))
    return {
        "kl_mean": round(float(np.mean(kl_a)), 6),
        "kl_fork_mean": round(kl_fork, 6),
        "fork_frac": round(float(np.mean(fork_mask)), 4),
        "hell2_mean": round(float(np.mean(h2_a)), 6),
        "osc_max": round(float(np.max(osc_a)), 4),
        "osc_p95": round(float(np.percentile(osc_a, 95)), 4),
        "top1_agree": round(float(np.mean(t1_a)), 5),
        "top1_flip": round(float(1.0 - np.mean(t1_a)), 5),
        "top1_fork_flip": round(float(1.0 - t1_fork), 5),
        "n_tokens": int(kl_a.size),
    }


# =============================================================================
# Pure-MLX Differentiable Gemma-4 Forward Pass (100% Parity-Verified)
# =============================================================================


def _apply_gemma4_rope(x: mx.array, inv_freq: mx.array, pos: mx.array) -> mx.array:
    """Apply Gemma-4 half-split RoPE (supports partial rotary where inv_freq == 0)."""
    # x: [B, T, n_h, D], inv_freq: [D//2], pos: [T]
    half_d = int(x.shape[-1]) // 2
    angles = pos.astype(mx.float32)[:, None] * inv_freq.astype(mx.float32)[None, :]  # [T, D//2]
    cos_a = mx.cos(angles)[None, :, None, :]  # [1, T, 1, D//2]
    sin_a = mx.sin(angles)[None, :, None, :]
    x_f32 = x.astype(mx.float32)
    x0 = x_f32[..., :half_d]
    x1 = x_f32[..., half_d:]
    y0 = x0 * cos_a - x1 * sin_a
    y1 = x1 * cos_a + x0 * sin_a
    return mx.concatenate([y0, y1], axis=-1).astype(x.dtype)


def gemma4_forward_hidden_diff(
    model: Any,
    toks: mx.array,
    *,
    deltas: list[mx.array] | None = None,
    saved_x: list[mx.array] | None = None,
    collect_mlp_x: list[dict[str, list[mx.array]]] | None = None,
) -> mx.array:
    """Pure-MLX differentiable Gemma-4 forward pass (no custom Metal kernels without VJP).

    Returns final pre-LM-head normalized hidden states `x_in` of shape `[B, T, H]`.
    Supports `T <= model.window_size` (512), where both SWA and Full layers use standard causal mask.
    """
    B, T = int(toks.shape[0]), int(toks.shape[1])
    assert T <= int(model.window_size), f"Expected T <= sliding_window ({model.window_size}), got {T}"
    pos = mx.arange(T, dtype=mx.int32)

    h, pli = model._compute_embed_and_pli(toks)
    x_in = mx.fast.rms_norm(h, model.layers[0]["w_in"], model.eps)

    kv_cache_layers: dict[int, tuple[mx.array, mx.array]] = {}
    ptr = 0

    for i, l in enumerate(model.layers):
        n_q = int(l["n_q_heads"])
        n_kv = int(l["n_kv_heads"])
        head_dim = int(l["head_dim"])
        kv_idx = int(l["prev_kv"])

        if not l["is_shared"]:
            qkv = l["qkv_proj"](x_in)
            q_dim = n_q * head_dim
            kv_dim = n_kv * head_dim
            q_raw = qkv[..., :q_dim].reshape(B, T, n_q, head_dim)
            k_raw = qkv[..., q_dim : q_dim + kv_dim].reshape(B, T, n_kv, head_dim)
            if l.get("k_eq_v", False):
                v_raw = k_raw
            else:
                v_raw = qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim].reshape(B, T, n_kv, head_dim)
            q_rot = _apply_gemma4_rope(mx.fast.rms_norm(q_raw, l["w_qn"], model.eps), l["inv_freq"], pos)
            k_rot = _apply_gemma4_rope(mx.fast.rms_norm(k_raw, l["w_kn"], model.eps), l["inv_freq"], pos)
            v_norm = mx.fast.rms_norm(v_raw, None, model.eps)
            k_t = k_rot.transpose(0, 2, 1, 3)  # [B, n_kv, T, D]
            v_t = v_norm.transpose(0, 2, 1, 3)
            kv_cache_layers[kv_idx] = (k_t, v_t)
        else:
            q_raw = l["q_proj"](x_in).reshape(B, T, n_q, head_dim)
            q_rot = _apply_gemma4_rope(mx.fast.rms_norm(q_raw, l["w_qn"], model.eps), l["inv_freq"], pos)
            k_t, v_t = kv_cache_layers[kv_idx]

        q_t = q_rot.transpose(0, 2, 1, 3)  # [B, n_q, T, D]
        att = mx.fast.scaled_dot_product_attention(q_t, k_t, v_t, scale=1.0, mask="causal")
        att_flat = att.transpose(0, 2, 1, 3).reshape(B, T, n_q * head_dim)
        attn_out = l["o_proj"](att_flat)

        h_mid = h + mx.fast.rms_norm(attn_out, l["w_post_attn"], model.eps)
        mlp_in = mx.fast.rms_norm(h_mid, l["w_pre_ff"], model.eps)

        if saved_x is not None:
            saved_x[ptr] = mx.stop_gradient(mlp_in)
        if collect_mlp_x is not None:
            collect_mlp_x[i]["gate_up_proj"].append(mx.stop_gradient(mlp_in).reshape(-1, int(mlp_in.shape[-1])))

        gu_out = l["gate_up_proj"](mlp_in)
        if deltas is not None:
            gu_out = gu_out + deltas[ptr]
        ptr += 1

        h_interm = int(gu_out.shape[-1]) // 2
        g_part = gu_out[..., :h_interm]
        u_part = gu_out[..., h_interm:]
        mlp_act = nn.gelu_approx(g_part) * u_part

        if saved_x is not None:
            saved_x[ptr] = mx.stop_gradient(mlp_act)
        if collect_mlp_x is not None:
            collect_mlp_x[i]["down_proj"].append(mx.stop_gradient(mlp_act).reshape(-1, int(mlp_act.shape[-1])))

        mlp_out = l["down_proj"](mlp_act)
        if deltas is not None:
            mlp_out = mlp_out + deltas[ptr]
        ptr += 1

        if pli is not None and l.get("ple_gate") is not None:
            h_ff = h_mid + mx.fast.rms_norm(mlp_out, l["w_post_ff"], model.eps)
            pg_raw = l["ple_gate"](h_ff)
            ple_g = nn.gelu_approx(pg_raw) * pli[:, :, i, :]
            ple_out = l["ple_proj"](ple_g)
            h = (h_ff + mx.fast.rms_norm(ple_out, l["w_post_ple"], model.eps)) * l["layer_scalar"]
        else:
            h = (h_mid + mx.fast.rms_norm(mlp_out, l["w_post_ff"], model.eps)) * l["layer_scalar"]

        x_in = mx.fast.rms_norm(h, l["w_next_norm"], model.eps)

    return x_in


def gemma4_project_logits(model: Any, x_in: mx.array) -> mx.array:
    from fast_gemma4.model import logit_softcap

    lg = model.lm_head(x_in)
    return logit_softcap(model.softcap, lg)


def format_gemma4_cot_seq(item: dict[str, Any]) -> str:
    from fast_gemma4.tokenizer import format_gemma4_chat

    prompt = format_gemma4_chat(
        [{"role": "user", "content": f"Solve the following math problem step by step:\n{item['problem'].strip()}"}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return f"{prompt}{item['solution'].strip()}\nFinal Answer: \\boxed{{{item['answer']}}}<turn|>\n"


def format_qwen35_cot_seq(item: dict[str, Any]) -> str:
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


def build_token_batches(
    tok: Tokenizer,
    items: list[dict[str, Any]],
    formatter,
    *,
    seq_len: int = 128,
    batch_size: int = 4,
    pad_id: int = 0,
) -> list[mx.array]:
    seqs = []
    for it in items:
        ids = tok.encode(formatter(it)).ids
        if len(ids) >= seq_len:
            ids = ids[:seq_len]
        else:
            ids = ids + [pad_id] * (seq_len - len(ids))
        seqs.append(ids)
    batches = []
    for s in range(0, len(seqs), batch_size):
        batches.append(mx.array(seqs[s : s + batch_size], dtype=mx.int32))
    return batches


# =============================================================================
# Mode 1: True-BF16 Google Gemma-4-E2B Validation + RTN / AWQ / GPTQ
# =============================================================================


def run_gemma4_bf16() -> dict[str, Any]:
    from fast_gemma4.model import FastGemma4Model

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swap_start = read_swap_mib()
    t_total0 = time.perf_counter()

    print("\n" + "=" * 76, flush=True)
    print("SUBPROCESS A1: True-BF16 Google Gemma-4-E2B Validation + RTN/AWQ/GPTQ", flush=True)
    print("=" * 76, flush=True)

    with gpu_lock("gemma4_bf16_full"):
        mx.reset_peak_memory()
        t_ld0 = time.perf_counter()
        model = FastGemma4Model(
            model_dir=GEMMA4_BF16_DIR,
            mlp_dtype="quantized",
            use_mpp=False,
            ple_mmap=False,
            local_files_only=True,
        )
        load_sec = time.perf_counter() - t_ld0
        tok = Tokenizer.from_file(str(GEMMA4_BF16_DIR / "tokenizer.json"))
        L = model.num_layers
        assert L == 35, f"Expected 35 layers, got {L}"
        # Confirm EVERY MLP linear is true unquantized nn.Linear (bfloat16)!
        for l_idx, ld in enumerate(model.layers):
            assert isinstance(ld["gate_up_proj"], nn.Linear), f"L{l_idx} gate_up_proj is not BF16 nn.Linear"
            assert isinstance(ld["down_proj"], nn.Linear), f"L{l_idx} down_proj is not BF16 nn.Linear"
            assert ld["gate_up_proj"].weight.dtype == mx.bfloat16
            assert ld["down_proj"].weight.dtype == mx.bfloat16
        assert isinstance(model.lm_head, nn.Linear) and model.lm_head.weight.dtype == mx.bfloat16
        print(
            f"[Gemma-4-E2B-BF16] Loaded in {load_sec:.2f}s | L={L} | V={model.vocab_size} | "
            f"param_gb={model.param_gb:.2f} | ALL MLPs + LM head verified true BF16!",
            flush=True,
        )

        # Stratified MATH-500: cal[0:16] (2048 tok), eval[16:24] (1024 tok) — disjoint!
        all_items = load_math500_stratified(24)
        cal_batches = build_token_batches(tok, all_items[:16], format_gemma4_cot_seq, seq_len=128, batch_size=4)
        eval_batches = build_token_batches(tok, all_items[16:24], format_gemma4_cot_seq, seq_len=128, batch_size=4)

        # -----------------------------------------------------------------
        # Gate 0: Parity verify pure-MLX differentiable forward vs FastGemma4Model.forward_step_slot
        # -----------------------------------------------------------------
        prefix_kv = model.prefill_prefix([])
        slot_cache = model.make_slot_cache(prefix_kv, batch_size=4, doc_cap_full=512, swa_ring_cap=512)
        b0 = eval_batches[0]
        off_b = mx.zeros((4,), dtype=mx.int32)
        slot_idx = mx.arange(4, dtype=mx.int32)
        z_fast = model.forward_step_slot(b0, slot_cache, off_b, slot_idx, apply_softcap=True).astype(mx.float32)
        h_diff = gemma4_forward_hidden_diff(model, b0)
        z_diff = gemma4_project_logits(model, h_diff).astype(mx.float32)
        mx.eval(z_fast, z_diff)
        max_abs = float(mx.max(mx.abs(z_fast - z_diff)).item())
        mean_abs = float(mx.mean(mx.abs(z_fast - z_diff)).item())
        cos_sim = float(
            (mx.sum(z_fast * z_diff) / (mx.sqrt(mx.sum(z_fast * z_fast)) * mx.sqrt(mx.sum(z_diff * z_diff)))).item()
        )
        p_metrics = aggregate_metrics([z_fast], [z_diff])
        t1_eq_p = p_metrics["top1_agree"]
        kl_p = p_metrics["kl_mean"]
        del prefix_kv, slot_cache, z_fast, z_diff, h_diff
        mx.clear_cache()
        print(
            f"[Parity Gate] gemma4_forward_hidden_diff vs FastGemma4Model: "
            f"mean_abs={mean_abs:.5f}, max_abs={max_abs:.4f}, cos={cos_sim:.8f}, KL={kl_p:.6f}, top1_eq={t1_eq_p:.5f}",
            flush=True,
        )
        assert kl_p <= 0.005 and cos_sim >= 0.9999, f"Parity failed: kl={kl_p}, cos={cos_sim}"

        # Save original BF16 MLP module references + layer parameter counts (in units of base-width layer)
        orig_mlp = [(ld["gate_up_proj"], ld["down_proj"]) for ld in model.layers]
        layer_interm = [int(ld["down_proj"].weight.shape[1]) for ld in model.layers]
        base_interm = min(layer_interm)
        layer_units = [int(round(interm / base_interm)) for interm in layer_interm]
        total_units = sum(layer_units)
        budget_units = 14  # 14/55 = 0.254545 -> exact 3.2545 bpw!
        target_bpw = 3.0 + float(budget_units) / float(total_units)
        print(
            f"[Gemma-4 Geometry] base_interm={base_interm} | units={layer_units[:3]}..{layer_units[-3:]} | "
            f"total_units={total_units} | 4b budget={budget_units} units -> exact {target_bpw:.4f} bpw",
            flush=True,
        )

        # Precompute TRUE BF16 reference logits on eval[16:24] and cal[0:16] (+ collect MLP input activations)
        z_eval_ref: list[mx.array] = []
        for eb in eval_batches:
            h_e = gemma4_forward_hidden_diff(model, eb)
            z_e = gemma4_project_logits(model, h_e).astype(mx.bfloat16)
            mx.eval(z_e)
            z_eval_ref.append(z_e)

        collect_x: list[dict[str, list[mx.array]]] = [{"gate_up_proj": [], "down_proj": []} for _ in range(L)]
        cal_h_ref: list[mx.array] = []
        cal_z_ref: list[mx.array] = []
        for cb in cal_batches:
            h_c = gemma4_forward_hidden_diff(model, cb, collect_mlp_x=collect_x)
            z_c = gemma4_project_logits(model, h_c).astype(mx.bfloat16)
            mx.eval(h_c, z_c)
            cal_h_ref.append(h_c)
            cal_z_ref.append(z_c)
            for l_idx in range(L):
                mx.eval(collect_x[l_idx]["gate_up_proj"][-1], collect_x[l_idx]["down_proj"][-1])

        # Concatenate calibration activations per layer (kept in bfloat16 to save RAM: ~1.1 GB total)
        cal_x_gu = [mx.concatenate(collect_x[l]["gate_up_proj"], axis=0) for l in range(L)]
        cal_x_dn = [mx.concatenate(collect_x[l]["down_proj"], axis=0) for l in range(L)]
        mx.eval(cal_x_gu, cal_x_dn)
        del collect_x
        mx.clear_cache()

        # -----------------------------------------------------------------
        # Experiment 1: Theorem 1(1) / Prop 9.1 Chord Bound from TRUE BF16 (Exact Analytical mx.jvp)
        # -----------------------------------------------------------------
        print("\n[Gemma-4 Test 1] Theorem 1(1) Fisher-Rao Chord Bound from TRUE BF16 (exact mx.jvp)...", flush=True)
        b_chord = eval_batches[0]  # 4 x 128 = 512 tokens

        w_dn_orig_f32 = [orig_mlp[l][1].weight.astype(mx.float32) for l in range(L)]
        r_g_dn = []
        for l in range(L):
            wg = w_dn_orig_f32[l].reshape(w_dn_orig_f32[l].shape[0], -1, 64)
            r_g_dn.append(mx.max(wg, axis=-1, keepdims=True) - mx.min(wg, axis=-1, keepdims=True))
        mx.eval(w_dn_orig_f32, r_g_dn)

        cast_downs = [CastLinear(w_dn_orig_f32[l]) for l in range(L)]
        for l in range(L):
            model.layers[l]["down_proj"] = cast_downs[l]

        def _forward_chord_at_t(t_scalar: mx.array, dW_l: list[mx.array]) -> mx.array:
            for l_i in range(L):
                cast_downs[l_i].weight = w_dn_orig_f32[l_i] + t_scalar * dW_l[l_i]
            return gemma4_project_logits(model, gemma4_forward_hidden_diff(model, b_chord)).reshape(
                -1, model.vocab_size
            ).astype(mx.float32)

        z_chord_ref = gemma4_project_logits(model, gemma4_forward_hidden_diff(model, b_chord)).reshape(
            -1, model.vocab_size
        ).astype(mx.float32)
        log_p_chord_ref = z_chord_ref - mx.logsumexp(z_chord_ref, axis=-1, keepdims=True)
        p_chord_ref = mx.exp(log_p_chord_ref)
        mx.eval(z_chord_ref, p_chord_ref, log_p_chord_ref)

        gl_x, gl_w = np.polynomial.legendre.leggauss(3)
        t_nodes = 0.5 * (gl_x + 1.0)
        w_nodes = 0.5 * gl_w

        chord_rows = []
        mx.random.seed(2026)
        try:
            for R in (2, 3, 4, 5, 6):
                levels = float((1 << R) - 1)
                dW_list = []
                for l in range(L):
                    u = mx.random.uniform(-0.5, 0.5, shape=w_dn_orig_f32[l].shape).reshape(
                        w_dn_orig_f32[l].shape[0], -1, 64
                    )
                    dw = (u * (r_g_dn[l] / levels)).reshape(w_dn_orig_f32[l].shape)
                    dW_list.append(dw)
                mx.eval(dW_list)

                # Endpoint t=1
                z_end = _forward_chord_at_t(mx.array(1.0, dtype=mx.float32), dW_list)
                log_q_end = z_end - mx.logsumexp(z_end, axis=-1, keepdims=True)
                kl_vec = mx.maximum(mx.sum(p_chord_ref * (log_p_chord_ref - log_q_end), axis=-1), 0.0)
                dz = z_end - z_chord_ref
                osc_vec = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
                mx.eval(kl_vec, osc_vec)
                exact_kl = float(mx.mean(kl_vec).item())
                w_max = float(mx.max(osc_vec).item())
                w_mean = float(mx.mean(osc_vec).item())

                # Exact analytical forward-mode AD (mx.jvp) at 3-point Gauss-Legendre nodes (zero FD noise!)
                chord_int = 0.0
                for tn, wn in zip(t_nodes, w_nodes):
                    t_arr = mx.array(float(tn), dtype=mx.float32)
                    one_arr = mx.array(1.0, dtype=mx.float32)
                    outs, tangents = mx.jvp(lambda tt: _forward_chord_at_t(tt, dW_list), [t_arr], [one_arr])
                    z_t, dz_dt = outs[0], tangents[0]
                    p_t = mx.softmax(z_t, axis=-1)
                    mean_v = mx.sum(p_t * dz_dt, axis=-1, keepdims=True)
                    var_t = mx.sum(p_t * mx.square(dz_dt - mean_v), axis=-1)
                    mx.eval(var_t)
                    chord_int += float(wn) * 0.5 * float(mx.mean(var_t).item())
                    del outs, tangents, z_t, dz_dt, p_t, var_t
                    mx.clear_cache()

                cH = sharp_c_H(w_max)
                sharp_bnd = cH * chord_int
                fable_bnd = math.exp(w_max) * chord_int
                row = {
                    "bits": R,
                    "exact_kl": round(exact_kl, 6),
                    "chord_int_base": round(chord_int, 6),
                    "w_max": round(w_max, 4),
                    "w_mean": round(w_mean, 4),
                    "c_H_wmax": round(cH, 4),
                    "sharp_bound": round(sharp_bnd, 6),
                    "fable_bound": round(fable_bnd, 6),
                    "ratio_sharp_over_exact": round(sharp_bnd / max(exact_kl, 1e-12), 4),
                    "ratio_fable_over_exact": round(fable_bnd / max(exact_kl, 1e-12), 4),
                    "valid": bool(sharp_bnd >= exact_kl * 0.99),
                }
                chord_rows.append(row)
                print(
                    f"  R={R}b: exact_KL={exact_kl:.5f} | E_F={chord_int:.5f} | w_max={w_max:.2f} | "
                    f"Sharp={sharp_bnd:.5f} ({row['ratio_sharp_over_exact']:.2f}x) | "
                    f"Fable={fable_bnd:.4e} ({row['ratio_fable_over_exact']:.1e}x)",
                    flush=True,
                )
        finally:
            for l in range(L):
                model.layers[l]["down_proj"] = orig_mlp[l][1]
        del w_dn_orig_f32, r_g_dn, cast_downs, z_chord_ref, p_chord_ref, log_p_chord_ref
        mx.clear_cache()

        # -----------------------------------------------------------------
        # Experiment 2: Forking-Token O(V) Hutchinson KKT + Weight Kurtosis + Ground-Truth 35L Sweep
        # -----------------------------------------------------------------
        print("\n[Gemma-4 Test 2] Forking-Token O(V) Hutchinson KKT (35L, 262K vocab)...", flush=True)
        # Precompute D_{l,g} = (max - min)^2 / 12 and per-layer excess kurtosis
        mlp_D: list[dict[str, mx.array]] = []
        layer_kurtosis = np.zeros(L, dtype=np.float64)
        layer_kurtosis_density = np.zeros(L, dtype=np.float64)
        for l in range(L):
            w_gu = orig_mlp[l][0].weight.astype(mx.float32)
            w_dn = orig_mlp[l][1].weight.astype(mx.float32)
            mlp_D.append({
                "gate_up_proj": group_range_var_f32(w_gu, 64),
                "down_proj": group_range_var_f32(w_dn, 64),
            })
            # Parameter-weighted excess kurtosis across gate_up + down
            k_gu = weight_kurtosis_excess(w_gu)
            k_dn = weight_kurtosis_excess(w_dn)
            k_avg = (2.0 * k_gu + 1.0 * k_dn) / 3.0
            layer_kurtosis[l] = k_avg
            layer_kurtosis_density[l] = k_avg / float(layer_units[l])
        mx.eval(mlp_D)

        # Verify output-hook algebraic gradient parity
        rng_p = np.random.default_rng(2026)
        x_chk = mx.array(rng_p.normal(0.0, 1.0, (2, 8, 64)).astype(np.float32))
        w_chk = mx.array(rng_p.normal(0.0, 0.2, (32, 64)).astype(np.float32))
        v_chk = mx.array(rng_p.normal(0.0, 1.0, (2, 8, 32)).astype(np.float32))
        g_w_dir = mx.grad(lambda w_: mx.sum((x_chk @ w_.T) * v_chk))(w_chk)
        g_d_hk = mx.grad(lambda d_: mx.sum(((x_chk @ w_chk.T) + d_) * v_chk))(mx.zeros((2, 8, 32)))
        g_w_hk = g_d_hk.reshape(-1, 32).T @ x_chk.reshape(-1, 64)
        mx.eval(g_w_dir, g_w_hk)
        grad_parity_err = float(mx.max(mx.abs(g_w_dir - g_w_hk)).item())
        assert grad_parity_err <= 1e-5, f"Grad parity error {grad_parity_err}"

        mlp_specs: list[tuple[int, str, int]] = []
        for l in range(L):
            mlp_specs.append((l, "gate_up_proj", int(orig_mlp[l][0].weight.shape[0])))
            mlp_specs.append((l, "down_proj", int(orig_mlp[l][1].weight.shape[0])))

        mx.random.seed(2026)
        t_h0 = time.perf_counter()
        lam_fork = np.zeros(L, dtype=np.float64)
        masked_tok_sum = 0.0
        n_batches_h = 0

        for cb, h_ref, z_ref in zip(cal_batches, cal_h_ref, cal_z_ref):
            B, T_len = int(cb.shape[0]), int(cb.shape[1])
            H_dim = int(h_ref.shape[-1])
            g_h_chunks = []
            masked_b = 0
            for b_i in range(B):
                z_seq = z_ref[b_i].astype(mx.float32)  # [T, 262144]
                lse = mx.logsumexp(z_seq, axis=-1, keepdims=True)
                log_p = z_seq - lse
                p = mx.exp(log_p)
                ent = -mx.sum(p * log_p, axis=-1)
                mx.eval(p, ent)
                ent_np = np.asarray(ent)
                m_idx = np.where(ent_np >= 0.3)[0]
                if m_idx.size == 0:
                    m_idx = np.argsort(ent_np)[-max(1, T_len // 5) :]
                m_cnt = int(m_idx.size)
                masked_b += m_cnt
                m_mx = mx.array(m_idx.astype(np.int32))
                p_m = mx.take(p, m_mx, axis=0)
                eps_m = (mx.random.randint(0, 2, shape=p_m.shape) * 2 - 1).astype(mx.float32)
                sp = mx.sqrt(mx.maximum(p_m, 0.0)) * eps_m
                v_m = (sp - p_m * mx.sum(sp, axis=-1, keepdims=True)) / math.sqrt(float(B * m_cnt))
                h_m = mx.take(h_ref[b_i], m_mx, axis=0)  # [m_cnt, H]
                g_hm = mx.grad(lambda hm_: mx.sum(gemma4_project_logits(model, hm_).astype(mx.float32) * v_m))(h_m)
                g_seq = mx.zeros((T_len, H_dim), dtype=mx.float32)
                g_seq[m_mx] = g_hm.astype(mx.float32)
                mx.eval(g_seq)
                g_h_chunks.append(g_seq)
            g_h_batch = mx.stop_gradient(mx.stack(g_h_chunks, axis=0))
            mx.eval(g_h_batch)

            saved_x_b: list[mx.array] = [None] * len(mlp_specs)  # type: ignore[list-item]
            zeros_deltas = [mx.zeros((B, T_len, out_d), dtype=mx.bfloat16) for (_, _, out_d) in mlp_specs]

            def scalar_phi(deltas_):
                x_out = gemma4_forward_hidden_diff(model, cb, deltas=deltas_, saved_x=saved_x_b)
                return mx.sum(x_out.astype(mx.float32) * g_h_batch)

            grads_d = mx.grad(scalar_phi)(zeros_deltas)
            mx.eval(grads_d, saved_x_b)

            for p_idx, (l_idx, nm, out_d) in enumerate(mlp_specs):
                g_y = grads_d[p_idx].reshape(-1, out_d).astype(mx.float32)
                x_i = saved_x_b[p_idx].reshape(-1, int(saved_x_b[p_idx].shape[-1])).astype(mx.float32)
                g_w = g_y.T @ x_i
                g_w2_grp = mx.sum(mx.square(g_w).reshape(out_d, -1, 64), axis=-1)
                lam_fork[l_idx] += 0.5 * float(mx.sum(g_w2_grp * mlp_D[l_idx][nm]).item())
            masked_tok_sum += masked_b / float(B)
            n_batches_h += 1
            mx.clear_cache()

        hutch_wall_sec = time.perf_counter() - t_h0
        lam_fork /= float(max(1, n_batches_h))
        lam_density = lam_fork / np.asarray(layer_units, dtype=np.float64)
        print(
            f"[Gemma-4 Hutchinson KKT] Done in {hutch_wall_sec:.2f}s | grad_parity={grad_parity_err:.2e} | "
            f"mean_fork_toks={masked_tok_sum / max(1, n_batches_h):.1f}/128",
            flush=True,
        )
        del mlp_D, cal_h_ref, cal_z_ref
        mx.clear_cache()

        # Single-layer 3-bit RTN ground-truth sweep on eval[16:24]
        print("\n[Gemma-4 Test 2b] Single-layer 3-bit RTN sweep (35 layers, ground truth)...", flush=True)
        t_sw0 = time.perf_counter()
        single_layer_kl = np.zeros(L, dtype=np.float64)
        for l in range(L):
            q_gu = make_qlinear_from_weight(orig_mlp[l][0].weight, bits=3, group_size=64)
            q_dn = make_qlinear_from_weight(orig_mlp[l][1].weight, bits=3, group_size=64)
            mx.eval(q_gu.weight, q_gu.scales, q_gu.biases, q_dn.weight, q_dn.scales, q_dn.biases)
            model.layers[l]["gate_up_proj"] = q_gu
            model.layers[l]["down_proj"] = q_dn
            z_q_l = []
            for eb in eval_batches:
                z_q_l.append(gemma4_project_logits(model, gemma4_forward_hidden_diff(model, eb)).astype(mx.bfloat16))
            mx.eval(z_q_l)
            m_l = aggregate_metrics(z_eval_ref, z_q_l)
            single_layer_kl[l] = m_l["kl_mean"]
            model.layers[l]["gate_up_proj"] = orig_mlp[l][0]
            model.layers[l]["down_proj"] = orig_mlp[l][1]
        sweep_sec = time.perf_counter() - t_sw0
        single_kl_density = single_layer_kl / np.asarray(layer_units, dtype=np.float64)

        rho_hutch_raw = spearman_corr(lam_fork, single_layer_kl)
        rho_hutch_den = spearman_corr(lam_density, single_kl_density)
        rho_kurt_raw = spearman_corr(layer_kurtosis, single_layer_kl)
        rho_kurt_den = spearman_corr(layer_kurtosis_density, single_kl_density)
        print(
            f"[Gemma-4 35L Sweep ({sweep_sec:.1f}s)] "
            f"Spearman(Hutch_KKT, KL_gt): raw={rho_hutch_raw:+.4f}, density={rho_hutch_den:+.4f} | "
            f"Spearman(Kurtosis, KL_gt): raw={rho_kurt_raw:+.4f}, density={rho_kurt_den:+.4f}",
            flush=True,
        )
        top8_gt = np.argsort(single_kl_density)[-8:][::-1].tolist()
        top8_hk = np.argsort(lam_density)[-8:][::-1].tolist()
        print(f"  Top-8 GT density layers:   {top8_gt}", flush=True)
        print(f"  Top-8 KKT density layers:  {top8_hk}", flush=True)

        # Solve exact 0-1 knapsack policies for budget_units = 14 (exact 3.2545 bpw)
        # Note: Blind Symmetric Boundary = L0..5 (6 units) + L31..34 (4 * 2 = 8 units) = 14 units exact!
        pol_boundary = [0, 1, 2, 3, 4, 5, 31, 32, 33, 34]
        assert sum(layer_units[i] for i in pol_boundary) == budget_units
        pol_kurtosis = solve_exact_knapsack_01(layer_kurtosis, layer_units, budget_units)
        pol_hutch_kkt = solve_exact_knapsack_01(lam_fork, layer_units, budget_units)
        pol_oracle = solve_exact_knapsack_01(single_layer_kl, layer_units, budget_units)
        policies = {
            "uniform_3b": [],
            "blind_boundary_3.255b": pol_boundary,
            "weight_kurtosis_3.255b": pol_kurtosis,
            "fork_hutch_kkt_3.255b": pol_hutch_kkt,
            "oracle_gt_3.255b": pol_oracle,
            "uniform_4b": list(range(L)),
        }
        print("[Gemma-4 Policies (14/55 units = 3.2545 bpw)]:", flush=True)
        for pname, plist in policies.items():
            u = sum(layer_units[i] for i in plist)
            bpw = 3.0 + u / total_units
            print(f"  {pname:24s}: units={u:2d}/{total_units} ({bpw:.4f} bpw) | layers={plist[:12]}{'...' if len(plist) > 12 else ''}", flush=True)

        # -----------------------------------------------------------------
        # Experiment 3: Quantizer Orthogonality (RTN, AWQ, GPTQ) across ALL Policies
        # -----------------------------------------------------------------
        quantizer_results: dict[str, Any] = {}

        for qmethod in ("rtn", "awq", "gptq"):
            print(f"\n[Gemma-4 Test 3 — Quantizer: {qmethod.upper()} (g=64)] Quantizing 35L at 3b & 4b...", flush=True)
            t_q0 = time.perf_counter()
            q3_layers: list[tuple[nn.Module, nn.Module]] = []
            q4_layers: list[tuple[nn.Module, nn.Module]] = []
            mse3_gu_list, mse3_dn_list = [], []
            mse4_gu_list, mse4_dn_list = [], []
            alphas_gu3, alphas_dn3 = [], []
            max_repack_err = 0.0

            for l in range(L):
                w_gu_f32 = orig_mlp[l][0].weight.astype(mx.float32)
                w_dn_f32 = orig_mlp[l][1].weight.astype(mx.float32)
                x_gu_f32 = cal_x_gu[l].astype(mx.float32)
                x_dn_f32 = cal_x_dn[l].astype(mx.float32)

                if qmethod == "rtn":
                    m_gu3, i_gu3 = quantize_rtn_linear(w_gu_f32, x_gu_f32, bits=3, group_size=64)
                    m_dn3, i_dn3 = quantize_rtn_linear(w_dn_f32, x_dn_f32, bits=3, group_size=64)
                    m_gu4, i_gu4 = quantize_rtn_linear(w_gu_f32, x_gu_f32, bits=4, group_size=64)
                    m_dn4, i_dn4 = quantize_rtn_linear(w_dn_f32, x_dn_f32, bits=4, group_size=64)
                elif qmethod == "awq":
                    m_gu3, i_gu3 = quantize_awq_linear(w_gu_f32, x_gu_f32, bits=3, group_size=64)
                    m_dn3, i_dn3 = quantize_awq_linear(w_dn_f32, x_dn_f32, bits=3, group_size=64)
                    m_gu4, i_gu4 = quantize_awq_linear(w_gu_f32, x_gu_f32, bits=4, group_size=64)
                    m_dn4, i_dn4 = quantize_awq_linear(w_dn_f32, x_dn_f32, bits=4, group_size=64)
                    alphas_gu3.append(i_gu3["best_alpha"])
                    alphas_dn3.append(i_dn3["best_alpha"])
                else:  # gptq
                    U_gu, dead_gu = compute_gptq_cholesky_hinv(x_gu_f32, damp_ratio=0.01)
                    m_gu3, i_gu3 = quantize_gptq_linear(w_gu_f32, x_gu_f32, U_gu, dead_gu, bits=3, group_size=64)
                    m_gu4, i_gu4 = quantize_gptq_linear(w_gu_f32, x_gu_f32, U_gu, dead_gu, bits=4, group_size=64)
                    del U_gu, dead_gu
                    U_dn, dead_dn = compute_gptq_cholesky_hinv(x_dn_f32, damp_ratio=0.01)
                    m_dn3, i_dn3 = quantize_gptq_linear(w_dn_f32, x_dn_f32, U_dn, dead_dn, bits=3, group_size=64)
                    m_dn4, i_dn4 = quantize_gptq_linear(w_dn_f32, x_dn_f32, U_dn, dead_dn, bits=4, group_size=64)
                    del U_dn, dead_dn
                    max_repack_err = max(
                        max_repack_err,
                        i_gu3["repack_max_err"],
                        i_dn3["repack_max_err"],
                        i_gu4["repack_max_err"],
                        i_dn4["repack_max_err"],
                    )

                q3_layers.append((m_gu3, m_dn3))
                q4_layers.append((m_gu4, m_dn4))
                mse3_gu_list.append(i_gu3["cal_mse"])
                mse3_dn_list.append(i_dn3["cal_mse"])
                mse4_gu_list.append(i_gu4["cal_mse"])
                mse4_dn_list.append(i_dn4["cal_mse"])
                if (l + 1) % 7 == 0 or l == L - 1:
                    print(
                        f"    [{qmethod.upper()}] L{l:02d}/{L-1}: 3b MSE gu={i_gu3['cal_mse']:.4e} dn={i_dn3['cal_mse']:.4e}",
                        flush=True,
                    )
                mx.clear_cache()

            q_wall_sec = time.perf_counter() - t_q0
            pol_metrics: dict[str, Any] = {}
            try:
                for pname, p4_layers in policies.items():
                    p4_set = set(p4_layers)
                    for l in range(L):
                        gu_m, dn_m = q4_layers[l] if l in p4_set else q3_layers[l]
                        model.layers[l]["gate_up_proj"] = gu_m
                        model.layers[l]["down_proj"] = dn_m
                    z_q_eval = []
                    for eb in eval_batches:
                        z_q_eval.append(
                            gemma4_project_logits(model, gemma4_forward_hidden_diff(model, eb)).astype(mx.bfloat16)
                        )
                    mx.eval(z_q_eval)
                    m = aggregate_metrics(z_eval_ref, z_q_eval)
                    u_4b = sum(layer_units[i] for i in p4_layers)
                    m["bpw"] = round(3.0 + u_4b / float(total_units), 4)
                    m["units_4b"] = u_4b
                    m["layers_4b"] = p4_layers
                    pol_metrics[pname] = m
                    print(
                        f"  [{qmethod.upper():4s}] {pname:24s} ({m['bpw']:.4f}b): "
                        f"KL={m['kl_mean']:.5f} | KL_fork={m['kl_fork_mean']:.5f} | "
                        f"top1_agree={m['top1_agree']*100:.2f}% | flip={m['top1_flip']*100:.2f}%",
                        flush=True,
                    )
            finally:
                for l in range(L):
                    model.layers[l]["gate_up_proj"] = orig_mlp[l][0]
                    model.layers[l]["down_proj"] = orig_mlp[l][1]

            u3_kl = pol_metrics["uniform_3b"]["kl_mean"]
            kkt_kl = pol_metrics["fork_hutch_kkt_3.255b"]["kl_mean"]
            bnd_kl = pol_metrics["blind_boundary_3.255b"]["kl_mean"]
            krt_kl = pol_metrics["weight_kurtosis_3.255b"]["kl_mean"]
            quantizer_results[qmethod] = {
                "quant_wall_sec": round(q_wall_sec, 2),
                "mean_cal_mse_3b_gu": float(np.mean(mse3_gu_list)),
                "mean_cal_mse_3b_dn": float(np.mean(mse3_dn_list)),
                "mean_cal_mse_4b_gu": float(np.mean(mse4_gu_list)),
                "mean_cal_mse_4b_dn": float(np.mean(mse4_dn_list)),
                "awq_mean_alpha_3b_gu": round(float(np.mean(alphas_gu3)), 3) if alphas_gu3 else None,
                "awq_mean_alpha_3b_dn": round(float(np.mean(alphas_dn3)), 3) if alphas_dn3 else None,
                "gptq_max_repack_err": round(max_repack_err, 6) if qmethod == "gptq" else None,
                "policies": pol_metrics,
                "kkt_gain_vs_u3": round(u3_kl / max(kkt_kl, 1e-12), 4),
                "kkt_gain_vs_boundary": round(bnd_kl / max(kkt_kl, 1e-12), 4),
                "kkt_gain_vs_kurtosis": round(krt_kl / max(kkt_kl, 1e-12), 4),
            }
            del q3_layers, q4_layers
            gc.collect()
            mx.clear_cache()

        mem_end = mem_snapshot(swap_start)

    out = {
        "model": "mlx-community/gemma-4-e2b-it-bf16",
        "source_precision": "true_bf16",
        "num_layers": L,
        "vocab_size": int(model.vocab_size),
        "layer_interm": layer_interm,
        "layer_units": layer_units,
        "total_units": total_units,
        "budget_units_4b": budget_units,
        "target_bpw": round(target_bpw, 4),
        "diff_forward_parity": {"mean_abs": round(mean_abs, 6), "max_abs": round(max_abs, 6), "cos": round(cos_sim, 8), "kl": round(kl_p, 6), "top1_eq": round(t1_eq_p, 6)},
        "chord_bound_bf16": chord_rows,
        "calibration": {
            "hutch_wall_sec": round(hutch_wall_sec, 3),
            "grad_parity_err": grad_parity_err,
            "mean_fork_tokens_per_seq": round(masked_tok_sum / max(1, n_batches_h), 2),
            "sweep_wall_sec": round(sweep_sec, 2),
            "spearman_hutch_vs_gt_raw": round(rho_hutch_raw, 4),
            "spearman_hutch_vs_gt_density": round(rho_hutch_den, 4),
            "spearman_kurtosis_vs_gt_raw": round(rho_kurt_raw, 4),
            "spearman_kurtosis_vs_gt_density": round(rho_kurt_den, 4),
            "single_layer_kl_3b": [round(float(x), 6) for x in single_layer_kl],
            "lambda_fork_hutch": [round(float(x), 6) for x in lam_fork],
            "weight_kurtosis_excess": [round(float(x), 4) for x in layer_kurtosis],
            "top8_gt_density_layers": top8_gt,
            "top8_hutch_density_layers": top8_hk,
        },
        "quantizers": quantizer_results,
        "mem_snapshot": mem_end,
        "total_wall_sec": round(time.perf_counter() - t_total0, 2),
    }
    out_path = OUT_DIR / "gemma4_bf16_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {out_path} | peak_phys={mem_end['peak_phys_footprint_gib']:.2f} GiB | swap_delta={mem_end['swap_delta_mib']:.1f} MiB", flush=True)
    return out


# =============================================================================
# Mode 2: Qwen3.5-4B Orthogonality (RTN vs AWQ vs GPTQ)
# =============================================================================


def run_qwen35_awq_gptq() -> dict[str, Any]:
    from fast_qwen3.model import FastQwen3Model
    from fast_shared.gdn_kernels import fused_swiglu

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swap_start = read_swap_mib()
    t_total0 = time.perf_counter()

    print("\n" + "=" * 76, flush=True)
    print("SUBPROCESS A2: Qwen3.5-4B Orthogonality (RTN vs AWQ vs GPTQ at 3.25 bpw)", flush=True)
    print("=" * 76, flush=True)

    with gpu_lock("qwen35_awq_gptq"):
        mx.reset_peak_memory()
        os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
        t_ld0 = time.perf_counter()
        model, _ = FastQwen3Model.from_pretrained(QWEN35_DIR, enable_fusion=False, load_mtp_tensors=False)
        mx.eval(model.parameters())
        load_sec = time.perf_counter() - t_ld0
        tok = Tokenizer.from_file(str(QWEN35_DIR / "tokenizer.json"))
        L = len(model.layers)
        assert L == 32

        all_items = load_math500_stratified(24)
        cal_batches = build_token_batches(tok, all_items[:16], format_qwen35_cot_seq, seq_len=128, batch_size=4)
        eval_batches = build_token_batches(tok, all_items[16:24], format_qwen35_cot_seq, seq_len=128, batch_size=4)
        print(f"[Qwen3.5-4B] Loaded in {load_sec:.2f}s | L={L} | V={model.cfg.vocab_size}", flush=True)

        # Save original 4-bit MLP module references + compute weight kurtosis
        orig_mlp = [
            (layer.mlp.gate_up.buckets[0], layer.mlp.gate_up.buckets[1], layer.mlp.down_proj)
            for layer in model.layers
        ]
        layer_kurtosis = np.zeros(L, dtype=np.float64)
        for l in range(L):
            wg = dequant_linear_f32(orig_mlp[l][0])
            wu = dequant_linear_f32(orig_mlp[l][1])
            wd = dequant_linear_f32(orig_mlp[l][2])
            layer_kurtosis[l] = (weight_kurtosis_excess(wg) + weight_kurtosis_excess(wu) + weight_kurtosis_excess(wd)) / 3.0

        # Load exact verified Forking-Token KKT 3.25b allocation from calibration_receipt.json (L0..7)
        cal_rec = json.loads(QWEN35_CALIB_RECEIPT.read_text())
        pol_hutch_kkt = sorted(int(x) for x in np.argsort(cal_rec["calibration"]["lambda_mlp"])[-8:].tolist())
        pol_boundary = [0, 1, 2, 3, 28, 29, 30, 31]
        pol_kurtosis = sorted(np.argsort(layer_kurtosis)[-8:].tolist())
        policies = {
            "uniform_3b": [],
            "blind_boundary_3.25b": pol_boundary,
            "weight_kurtosis_3.25b": pol_kurtosis,
            "fork_hutch_kkt_3.25b": pol_hutch_kkt,
        }
        print("[Qwen3.5-4B Policies (8/32 layers = 3.2500 bpw)]:", flush=True)
        for pname, plist in policies.items():
            print(f"  {pname:24s}: layers={plist}", flush=True)

        # Reference logits on eval[16:24]
        z_eval_ref: list[mx.array] = []
        for eb in eval_batches:
            h_e = model.forward_hidden(eb, None)
            z_e = model.project_logits(h_e.reshape(-1, h_e.shape[-1])).astype(mx.bfloat16)
            mx.eval(z_e)
            z_eval_ref.append(z_e)

        # Collect calibration MLP activations on cal[0:16]
        cal_x_gu_parts: list[list[mx.array]] = [[] for _ in range(L)]
        cal_x_dn_parts: list[list[mx.array]] = [[] for _ in range(L)]
        for cb in cal_batches:
            h = model.embed_tokens(cb)
            for l_idx, layer in enumerate(model.layers):
                if layer.is_linear:
                    h = h + layer.linear_attn(layer.input_layernorm(h), None)
                else:
                    h = h + layer.self_attn(layer.input_layernorm(h), None)
                x_mlp = layer.post_attention_layernorm(h)
                cal_x_gu_parts[l_idx].append(x_mlp.reshape(-1, int(x_mlp.shape[-1])))
                g_out = layer.mlp.gate_up.buckets[0](x_mlp)
                u_out = layer.mlp.gate_up.buckets[1](x_mlp)
                mid = fused_swiglu(g_out, u_out)
                cal_x_dn_parts[l_idx].append(mid.reshape(-1, int(mid.shape[-1])))
                h = h + layer.mlp.down_proj(mid)
            mx.eval(h)
            for l_idx in range(L):
                mx.eval(cal_x_gu_parts[l_idx][-1], cal_x_dn_parts[l_idx][-1])

        cal_x_gu = [mx.concatenate(cal_x_gu_parts[l], axis=0) for l in range(L)]
        cal_x_dn = [mx.concatenate(cal_x_dn_parts[l], axis=0) for l in range(L)]
        mx.eval(cal_x_gu, cal_x_dn)
        del cal_x_gu_parts, cal_x_dn_parts
        mx.clear_cache()

        # Helper to run eval forward respecting ScaledQuantizedLinear wrappers cleanly
        def eval_qwen35_logits() -> list[mx.array]:
            outs = []
            for eb in eval_batches:
                h = model.embed_tokens(eb)
                for layer in model.layers:
                    if layer.is_linear:
                        h = h + layer.linear_attn(layer.input_layernorm(h), None)
                    else:
                        h = h + layer.self_attn(layer.input_layernorm(h), None)
                    x_mlp = layer.post_attention_layernorm(h)
                    g_out = layer.mlp.gate_up.buckets[0](x_mlp)
                    u_out = layer.mlp.gate_up.buckets[1](x_mlp)
                    mid = fused_swiglu(g_out, u_out)
                    h = h + layer.mlp.down_proj(mid)
                h_final = model.norm(h)
                z_e = model.project_logits(h_final.reshape(-1, h_final.shape[-1])).astype(mx.bfloat16)
                mx.eval(z_e)
                outs.append(z_e)
            return outs

        quantizer_results: dict[str, Any] = {}
        for qmethod in ("rtn", "awq", "gptq"):
            print(f"\n[Qwen3.5-4B — Quantizer: {qmethod.upper()} (g=64)] Quantizing 32L to 3-bit...", flush=True)
            t_q0 = time.perf_counter()
            q3_layers: list[tuple[nn.Module, nn.Module, nn.Module]] = []
            mse_g_list, mse_u_list, mse_d_list = [], [], []
            alphas_gu, alphas_dn = [], []
            max_repack_err = 0.0

            for l in range(L):
                wg_f32 = dequant_linear_f32(orig_mlp[l][0])
                wu_f32 = dequant_linear_f32(orig_mlp[l][1])
                wd_f32 = dequant_linear_f32(orig_mlp[l][2])
                x_gu_f32 = cal_x_gu[l].astype(mx.float32)
                x_dn_f32 = cal_x_dn[l].astype(mx.float32)

                if qmethod == "rtn":
                    mg3, ig3 = quantize_rtn_linear(wg_f32, x_gu_f32, bits=3, group_size=64, act_dtype=mx.float16)
                    mu3, iu3 = quantize_rtn_linear(wu_f32, x_gu_f32, bits=3, group_size=64, act_dtype=mx.float16)
                    md3, id3 = quantize_rtn_linear(wd_f32, x_dn_f32, bits=3, group_size=64, act_dtype=mx.float16)
                elif qmethod == "awq":
                    # Shared salient scale for gate+up (fuses into post_attention_layernorm with zero runtime overhead!)
                    w_gu_stack = mx.concatenate([wg_f32, wu_f32], axis=0)
                    m_stack, i_stack = quantize_awq_linear(w_gu_stack, x_gu_f32, bits=3, group_size=64, act_dtype=mx.float16)
                    # Extract optimal scale s and apply identically to gate & up so it matches real fused AWQ
                    if isinstance(m_stack, ScaledQuantizedLinear):
                        inv_s = m_stack.inv_scale
                        s_f32 = 1.0 / inv_s.astype(mx.float32)
                        ql_g = make_qlinear_from_weight((wg_f32 * s_f32[None, :]).astype(mx.float16), bits=3, group_size=64)
                        ql_u = make_qlinear_from_weight((wu_f32 * s_f32[None, :]).astype(mx.float16), bits=3, group_size=64)
                        mg3 = ScaledQuantizedLinear(ql_g, inv_s)
                        mu3 = ScaledQuantizedLinear(ql_u, inv_s)
                    else:
                        mg3 = make_qlinear_from_weight(wg_f32.astype(mx.float16), bits=3, group_size=64)
                        mu3 = make_qlinear_from_weight(wu_f32.astype(mx.float16), bits=3, group_size=64)
                    ig3 = {"cal_mse": i_stack["cal_mse"]}
                    iu3 = {"cal_mse": i_stack["cal_mse"]}
                    alphas_gu.append(i_stack["best_alpha"])
                    md3, id3 = quantize_awq_linear(wd_f32, x_dn_f32, bits=3, group_size=64, act_dtype=mx.float16)
                    alphas_dn.append(id3["best_alpha"])
                else:  # gptq
                    U_gu, dead_gu = compute_gptq_cholesky_hinv(x_gu_f32, damp_ratio=0.01)
                    mg3, ig3 = quantize_gptq_linear(wg_f32, x_gu_f32, U_gu, dead_gu, bits=3, group_size=64, act_dtype=mx.float16)
                    mu3, iu3 = quantize_gptq_linear(wu_f32, x_gu_f32, U_gu, dead_gu, bits=3, group_size=64, act_dtype=mx.float16)
                    del U_gu, dead_gu
                    U_dn, dead_dn = compute_gptq_cholesky_hinv(x_dn_f32, damp_ratio=0.01)
                    md3, id3 = quantize_gptq_linear(wd_f32, x_dn_f32, U_dn, dead_dn, bits=3, group_size=64, act_dtype=mx.float16)
                    del U_dn, dead_dn
                    max_repack_err = max(max_repack_err, ig3["repack_max_err"], iu3["repack_max_err"], id3["repack_max_err"])

                q3_layers.append((mg3, mu3, md3))
                mse_g_list.append(ig3["cal_mse"])
                mse_u_list.append(iu3["cal_mse"])
                mse_d_list.append(id3["cal_mse"])
                if (l + 1) % 8 == 0 or l == L - 1:
                    print(
                        f"    [{qmethod.upper()}] L{l:02d}/{L-1}: 3b MSE g={ig3['cal_mse']:.4e} d={id3['cal_mse']:.4e}",
                        flush=True,
                    )
                mx.clear_cache()

            q_wall_sec = time.perf_counter() - t_q0
            pol_metrics: dict[str, Any] = {}
            try:
                for pname, p4_layers in policies.items():
                    p4_set = set(p4_layers)
                    for l in range(L):
                        g_m, u_m, d_m = orig_mlp[l] if l in p4_set else q3_layers[l]
                        model.layers[l].mlp.gate_up.buckets[0] = g_m
                        model.layers[l].mlp.gate_up.buckets[1] = u_m
                        model.layers[l].mlp.down_proj = d_m
                    z_q_eval = eval_qwen35_logits()
                    m = aggregate_metrics(z_eval_ref, z_q_eval)
                    m["bpw"] = round(3.0 + len(p4_layers) / float(L), 4)
                    m["layers_4b"] = p4_layers
                    pol_metrics[pname] = m
                    print(
                        f"  [{qmethod.upper():4s}] {pname:24s} ({m['bpw']:.4f}b): "
                        f"KL={m['kl_mean']:.5f} | KL_fork={m['kl_fork_mean']:.5f} | "
                        f"top1_agree={m['top1_agree']*100:.2f}% | flip={m['top1_flip']*100:.2f}%",
                        flush=True,
                    )
            finally:
                for l in range(L):
                    model.layers[l].mlp.gate_up.buckets[0] = orig_mlp[l][0]
                    model.layers[l].mlp.gate_up.buckets[1] = orig_mlp[l][1]
                    model.layers[l].mlp.down_proj = orig_mlp[l][2]

            u3_kl = pol_metrics["uniform_3b"]["kl_mean"]
            kkt_kl = pol_metrics["fork_hutch_kkt_3.25b"]["kl_mean"]
            bnd_kl = pol_metrics["blind_boundary_3.25b"]["kl_mean"]
            krt_kl = pol_metrics["weight_kurtosis_3.25b"]["kl_mean"]
            quantizer_results[qmethod] = {
                "quant_wall_sec": round(q_wall_sec, 2),
                "mean_cal_mse_3b_gate": float(np.mean(mse_g_list)),
                "mean_cal_mse_3b_up": float(np.mean(mse_u_list)),
                "mean_cal_mse_3b_down": float(np.mean(mse_d_list)),
                "awq_mean_alpha_3b_gu": round(float(np.mean(alphas_gu)), 3) if alphas_gu else None,
                "awq_mean_alpha_3b_dn": round(float(np.mean(alphas_dn)), 3) if alphas_dn else None,
                "gptq_max_repack_err": round(max_repack_err, 6) if qmethod == "gptq" else None,
                "policies": pol_metrics,
                "kkt_gain_vs_u3": round(u3_kl / max(kkt_kl, 1e-12), 4),
                "kkt_gain_vs_boundary": round(bnd_kl / max(kkt_kl, 1e-12), 4),
                "kkt_gain_vs_kurtosis": round(krt_kl / max(kkt_kl, 1e-12), 4),
            }
            del q3_layers
            gc.collect()
            mx.clear_cache()

        mem_end = mem_snapshot(swap_start)

    out = {
        "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "num_layers": L,
        "vocab_size": int(model.cfg.vocab_size),
        "policies": policies,
        "quantizers": quantizer_results,
        "mem_snapshot": mem_end,
        "total_wall_sec": round(time.perf_counter() - t_total0, 2),
    }
    out_path = OUT_DIR / "qwen35_awq_gptq_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {out_path} | peak_phys={mem_end['peak_phys_footprint_gib']:.2f} GiB | swap_delta={mem_end['swap_delta_mib']:.1f} MiB", flush=True)
    write_summary()
    return out


def write_summary() -> None:
    g4_path = OUT_DIR / "gemma4_bf16_results.json"
    q35_path = OUT_DIR / "qwen35_awq_gptq_results.json"
    if not (g4_path.is_file() and q35_path.is_file()):
        return
    g4 = json.loads(g4_path.read_text())
    q35 = json.loads(q35_path.read_text())

    lines = [
        "# True-BF16 Google Gemma-4-E2B & AWQ/GPTQ Orthogonality Summary",
        "",
        "## 1. True-BF16 Google Gemma-4-E2B (35L, 262K vocab, Double-Wide L15..34)",
        f"- Forward parity vs `FastGemma4Model`: max_abs=`{g4['diff_forward_parity']['max_abs']}`, cos=`{g4['diff_forward_parity']['cos']}`, top1=`{g4['diff_forward_parity']['top1_eq']}`",
        f"- Forking-Token O(V) Hutchinson KKT: `{g4['calibration']['hutch_wall_sec']}s`, grad parity=`{g4['calibration']['grad_parity_err']:.2e}`",
        f"- Spearman(Hutch KKT, GT 3b KL): raw=`{g4['calibration']['spearman_hutch_vs_gt_raw']:+.4f}`, density=`{g4['calibration']['spearman_hutch_vs_gt_density']:+.4f}`",
        f"- Spearman(Weight Kurtosis, GT 3b KL): raw=`{g4['calibration']['spearman_kurtosis_vs_gt_raw']:+.4f}`, density=`{g4['calibration']['spearman_kurtosis_vs_gt_density']:+.4f}`",
        f"- Peak OS RAM: `{g4['mem_snapshot']['peak_phys_footprint_gib']:.2f} GiB`, swap delta: `+{g4['mem_snapshot']['swap_delta_mib']:.1f} MiB`",
        "",
        "### Theorem 1(1) Chord Bound from True BF16 (`Gemma-4-E2B`)",
        "| Bits | Exact KL | $w_{\\max}$ | Sharp Bound | Sharp/Exact | Fable/Exact |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in g4["chord_bound_bf16"]:
        lines.append(
            f"| {r['bits']}b | {r['exact_kl']:.5f} | {r['w_max']:.2f} | {r['sharp_bound']:.5f} | "
            f"{r['ratio_sharp_over_exact']:.2f}x | {r['ratio_fable_over_exact']:.2e}x |"
        )
    lines += [
        "",
        "### Gemma-4-E2B (True BF16): RTN vs AWQ vs GPTQ (`3.2545 bpw` = 14/55 MLP units)",
        "| Quantizer | Uniform 3b KL | Blind Bound 3.255b KL | Kurtosis 3.255b KL | Fork-KKT 3.255b KL | Oracle 3.255b KL | Uniform 4b KL | KKT vs U3 | KKT vs Bound |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for qm in ("rtn", "awq", "gptq"):
        qr = g4["quantizers"][qm]
        pm = qr["policies"]
        lines.append(
            f"| **{qm.upper()}** | {pm['uniform_3b']['kl_mean']:.5f} | {pm['blind_boundary_3.255b']['kl_mean']:.5f} | "
            f"{pm['weight_kurtosis_3.255b']['kl_mean']:.5f} | **{pm['fork_hutch_kkt_3.255b']['kl_mean']:.5f}** | "
            f"{pm['oracle_gt_3.255b']['kl_mean']:.5f} | {pm['uniform_4b']['kl_mean']:.5f} | "
            f"**{qr['kkt_gain_vs_u3']:.2f}x** | **{qr['kkt_gain_vs_boundary']:.2f}x** |"
        )
    lines += [
        "",
        "## 2. Qwen3.5-4B Orthogonality: RTN vs AWQ vs GPTQ (`3.2500 bpw` = 8/32 layers)",
        f"- Peak OS RAM: `{q35['mem_snapshot']['peak_phys_footprint_gib']:.2f} GiB`, swap delta: `+{q35['mem_snapshot']['swap_delta_mib']:.1f} MiB`",
        "",
        "| Quantizer | Uniform 3b KL | Blind Bound 3.25b KL | Kurtosis 3.25b KL | Fork-KKT 3.25b KL | KKT vs U3 | KKT vs Bound |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for qm in ("rtn", "awq", "gptq"):
        qr = q35["quantizers"][qm]
        pm = qr["policies"]
        lines.append(
            f"| **{qm.upper()}** | {pm['uniform_3b']['kl_mean']:.5f} | {pm['blind_boundary_3.25b']['kl_mean']:.5f} | "
            f"{pm['weight_kurtosis_3.25b']['kl_mean']:.5f} | **{pm['fork_hutch_kkt_3.25b']['kl_mean']:.5f}** | "
            f"**{qr['kkt_gain_vs_u3']:.2f}x** | **{qr['kkt_gain_vs_boundary']:.2f}x** |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\n[SAVED] {OUT_DIR / 'summary.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gemma4_bf16", "qwen35_awq_gptq", "all"], default="all")
    args = parser.parse_args()

    if args.mode == "gemma4_bf16":
        run_gemma4_bf16()
    elif args.mode == "qwen35_awq_gptq":
        run_qwen35_awq_gptq()
    else:
        py = sys.executable
        script = str(Path(__file__).resolve())
        for sub in ("gemma4_bf16", "qwen35_awq_gptq"):
            subprocess.run([py, script, "--mode", sub], check=True)
        write_summary()


if __name__ == "__main__":
    main()
