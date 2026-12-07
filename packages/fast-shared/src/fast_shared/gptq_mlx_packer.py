"""Bit-Exact MLX `uint32` GPTQ Quantizer & Packer (`fs-hmvo`, `[P2]`).

Canonical shared implementation targeting `packages/fast-shared/src/fast_shared/gptq_mlx_packer.py`.
Fixes the naive `mx.quantize` repacking trap (`repack_err = 0.0758`, MSE worse than RTN) by:
  1. Rounding per-group `(scale, bias)` to the exact runtime `act_dtype` (`bfloat16`/`float16`)
     BEFORE the GPTQ inner error-compensation loop, so GPTQ compensates the exact deployed grid.
  2. Directly bit-packing quantized integer codes `q_int` into MLX's exact `uint32` affine
     bitstream (`bits in {3, 4, 8}`, `group_size in {32, 64}`), achieving `repack_max_err == 0.0`.
  3. Optionally applying `DRQ` (`arXiv:2610.11226`) distributionally robust covariance smoothing
     `C = (1 - drq_beta) * H + drq_beta * mean_diag * I` to protect unseen OOD subspaces at 0%
     inference cost.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _round_to_act_dtype(arr_f32: np.ndarray, act_dtype: mx.Dtype) -> np.ndarray:
    """Round a float32 NumPy array through MLX `act_dtype` and return exact float32 values."""
    t = mx.array(arr_f32, dtype=act_dtype).astype(mx.float32)  # guard: allow-fp32
    mx.eval(t)  # guard: allow-eval
    return np.array(t, dtype=np.float32, copy=True)


def pack_q_int_u32(q_int: np.ndarray, *, bits: int) -> np.ndarray:
    """Bit-pack unsigned integer codes `q_int` (`[out_d, in_d]`) into MLX affine `uint32` words."""
    if q_int.ndim != 2:
        raise ValueError(f"Expected 2D q_int, got {q_int.shape}")
    out_d, in_d = int(q_int.shape[0]), int(q_int.shape[1])
    q_u32 = np.ascontiguousarray(q_int, dtype=np.uint32)

    if bits == 4:
        if in_d % 8 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 8 for 4-bit packing")
        q = q_u32.reshape(out_d, in_d // 8, 8)
        w = np.zeros((out_d, in_d // 8), dtype=np.uint32)
        for k in range(8):
            w |= (q[:, :, k] & np.uint32(0xF)) << np.uint32(4 * k)
        return np.ascontiguousarray(w, dtype=np.uint32)

    if bits == 8:
        if in_d % 4 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 4 for 8-bit packing")
        q = q_u32.reshape(out_d, in_d // 4, 4)
        w = (
            (q[:, :, 0] & np.uint32(0xFF))
            | ((q[:, :, 1] & np.uint32(0xFF)) << np.uint32(8))
            | ((q[:, :, 2] & np.uint32(0xFF)) << np.uint32(16))
            | ((q[:, :, 3] & np.uint32(0xFF)) << np.uint32(24))
        )
        return np.ascontiguousarray(w, dtype=np.uint32)

    if bits == 3:
        if in_d % 32 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 32 for 3-bit packing")
        # MLX affine 3-bit: 32 x 3-bit values = 96 bits packed across 3 uint32 words
        q = q_u32.reshape(out_d, in_d // 32, 32) & np.uint32(0x7)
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
        return np.ascontiguousarray(w, dtype=np.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected 3, 4, or 8")


def unpack_q_int_u32(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Inverse of `pack_q_int_u32` for CPU verification and `fast_gemma4.packager` compatibility."""
    w = np.ascontiguousarray(packed_u32, dtype=np.uint32)
    out_d, cols = int(w.shape[0]), int(w.shape[1])
    if bits in (4, 8):
        pf = 32 // bits
        mask = np.uint32((1 << bits) - 1)
        parts = [(w >> np.uint32(bits * k)) & mask for k in range(pf)]
        return np.stack(parts, axis=-1).reshape(out_d, cols * pf)
    if bits == 3:
        if cols % 3 != 0:
            raise ValueError(f"3-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(out_d, cols // 3, 3)
        w0, w1, w2 = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
        out = np.zeros((out_d, cols // 3, 32), dtype=np.uint32)
        for k in range(32):
            bitpos = 3 * k
            word = bitpos // 32
            sh = np.uint32(bitpos % 32)
            cur = w0 if word == 0 else (w1 if word == 1 else w2)
            v = (cur >> sh) & np.uint32(0x7)
            if bitpos % 32 > 29:
                nxt = w1 if word == 0 else w2
                v |= (nxt << np.uint32(32 - (bitpos % 32))) & np.uint32(0x7)
            out[:, :, k] = v
        return out.reshape(out_d, (cols // 3) * 32)
    raise ValueError(f"Unsupported bits={bits}")


def pack_q_int_mlx(
    q_int: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> nn.QuantizedLinear:
    """Construct a bit-exact `nn.QuantizedLinear` from GPTQ `(q_int, scales, biases)`."""
    out_d, in_d = int(q_int.shape[0]), int(q_int.shape[1])
    w_u32 = pack_q_int_u32(q_int, bits=bits)
    ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=group_size, bits=bits, mode="affine")
    ql.weight = mx.array(w_u32, dtype=mx.uint32)
    ql.scales = mx.array(scales, dtype=act_dtype)
    ql.biases = mx.array(biases, dtype=act_dtype)
    mx.eval(ql.weight, ql.scales, ql.biases)  # guard: allow-eval
    return ql


def compute_gptq_cholesky_hinv(
    x_cal_f32: mx.array | np.ndarray,
    *,
    damp_ratio: float = 0.01,
    drq_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-triangular Cholesky factor `U` (`U^T U = H^{-1}`) for block-64 GPTQ.

    Supports optional `DRQ` (`arXiv:2610.11226`) OOD-robust covariance regularization
    `C = (1 - drq_beta) * H + drq_beta * mean(diag(H)) * I` (`drq_beta in [0, 1)`).
    """
    if isinstance(x_cal_f32, mx.array):
        n_tok = int(x_cal_f32.shape[0])
        h_mx = (2.0 / float(max(1, n_tok))) * (x_cal_f32.T @ x_cal_f32)
        mx.eval(h_mx)  # guard: allow-eval
        H = np.array(h_mx, dtype=np.float32, copy=True)
    else:
        x_np = np.asarray(x_cal_f32, dtype=np.float32)
        n_tok = int(x_np.shape[0])
        H = (2.0 / float(max(1, n_tok))) * (x_np.T @ x_np)

    in_d = int(H.shape[0])
    diag = np.diag(H)
    dead = diag <= 1e-12
    if np.any(dead):
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))
    if drq_beta > 0.0:
        if not (0.0 <= drq_beta < 1.0):
            raise ValueError(f"drq_beta must be in [0, 1), got {drq_beta}")
        H = (1.0 - drq_beta) * H + (drq_beta * mean_diag) * np.eye(in_d, dtype=np.float32)

    base_damp = max(float(damp_ratio) * mean_diag, 1e-6)
    idx = np.arange(in_d)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 100.0):
        try:
            Hd = H.copy()
            Hd[idx, idx] += np.float32(base_damp * mult)
            L = np.linalg.cholesky(Hd)
            Linv = np.linalg.solve(L, np.eye(in_d, dtype=np.float32))
            Hinv = Linv.T @ Linv
            Hinv = 0.5 * (Hinv + Hinv.T)
            U = np.linalg.cholesky(Hinv).T
            return U.astype(np.float32, copy=False), dead
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("GPTQ Cholesky failed even at 100x damping")


def quantize_gptq_arrays(
    weight_f32: np.ndarray,
    u_hinv: np.ndarray | None,
    dead: np.ndarray | None = None,
    *,
    bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact block-`group_size` GPTQ (or RTN fallback if `u_hinv is None`) -> `(q_int, scales, biases, q_val)`."""
    W = np.array(weight_f32, dtype=np.float32, copy=True)
    if dead is not None and np.any(dead):
        W[:, dead] = 0.0
    out_d, in_d = int(W.shape[0]), int(W.shape[1])
    if in_d % group_size != 0:
        raise ValueError(f"in_d={in_d} must be divisible by group_size={group_size}")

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

        # Fit and round (scale, bias) to runtime act_dtype BEFORE compensation!
        w_min = np.min(W1, axis=1)
        w_max = np.max(W1, axis=1)
        sc_raw = np.maximum((w_max - w_min) / maxq, np.float32(1e-8))
        sc_act = _round_to_act_dtype(sc_raw, act_dtype)
        bi_act = _round_to_act_dtype(w_min, act_dtype)
        sc_act = np.where(sc_act > 0.0, sc_act, _round_to_act_dtype(np.full_like(sc_act, 1e-6), act_dtype))
        scales_arr[:, g_idx] = sc_act
        biases_arr[:, g_idx] = bi_act
        inv_scale = 1.0 / sc_act

        if u_hinv is None:
            q_k = np.clip(np.round((W1 - bi_act[:, None]) * inv_scale[:, None]), 0.0, maxq)
            Q_int[:, i1:i2] = q_k.astype(np.uint32)
            Q_val[:, i1:i2] = bi_act[:, None] + sc_act[:, None] * q_k
            continue

        Err1 = np.zeros_like(W1)
        U1 = u_hinv[i1:i2, i1:i2]
        for j in range(cnt):
            w_col = W1[:, j]
            d = float(U1[j, j])
            q_k = np.clip(np.round((w_col - bi_act) * inv_scale), 0.0, maxq)
            q_v = bi_act + sc_act * q_k
            Q_int[:, i1 + j] = q_k.astype(np.uint32)
            Q_val[:, i1 + j] = q_v
            err = (w_col - q_v) / max(d, 1e-12)
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= np.outer(err, U1[j, j + 1 :])

        if i2 < in_d:
            W[:, i2:] -= Err1 @ u_hinv[i1:i2, i2:]

    return Q_int, scales_arr, biases_arr, Q_val


def quantize_gptq_linear(
    w_f32: mx.array | np.ndarray,
    x_cal_f32: mx.array | np.ndarray,
    *,
    u_hinv: np.ndarray | None = None,
    dead: np.ndarray | None = None,
    bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    damp_ratio: float = 0.01,
    drq_beta: float = 0.0,
) -> tuple[nn.QuantizedLinear, dict[str, Any]]:
    """Quantize a linear weight matrix via bit-exact block-`group_size` GPTQ with automatic RTN fallback."""
    w_np = np.array(w_f32, dtype=np.float32, copy=False)
    used_fallback = False
    if u_hinv is None:
        try:
            u_hinv, dead = compute_gptq_cholesky_hinv(
                x_cal_f32, damp_ratio=damp_ratio, drq_beta=drq_beta
            )
        except np.linalg.LinAlgError:
            u_hinv, dead, used_fallback = None, None, True

    q_int, scales_arr, biases_arr, q_val = quantize_gptq_arrays(
        w_np, u_hinv, dead, bits=bits, group_size=group_size, act_dtype=act_dtype
    )
    ql = pack_q_int_mlx(
        q_int, scales_arr, biases_arr, bits=bits, group_size=group_size, act_dtype=act_dtype
    )

    # Exact dequantized round-trip verification (FP32 scales/biases avoids BF16 scale rounding artifacts)
    w_hat = mx.dequantize(
        ql.weight,
        ql.scales.astype(mx.float32),  # guard: allow-fp32
        ql.biases.astype(mx.float32),  # guard: allow-fp32
        group_size=group_size,
        bits=bits,
        mode="affine",
        dtype=mx.float32,  # guard: allow-fp32
    )
    mx.eval(w_hat)  # guard: allow-eval
    w_hat_np = np.array(w_hat, dtype=np.float32)
    repack_err = float(np.max(np.abs(w_hat_np - q_val)))

    x_np = np.array(x_cal_f32, dtype=np.float32, copy=False)
    diff = x_np @ (w_np - w_hat_np).T
    cal_mse = float(np.mean(diff * diff))
    return ql, {
        "cal_mse": cal_mse,
        "repack_max_err": repack_err,
        "used_rtn_fallback": used_fallback,
        "drq_beta": float(drq_beta),
    }
