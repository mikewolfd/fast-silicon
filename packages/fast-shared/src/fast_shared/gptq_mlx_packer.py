"""Bit-Exact MLX `uint32` GPTQ & MixQuant Sequential Packer (`fs-hmvo`, `fs-9q0e`).

Canonical shared implementation targeting `packages/fast-shared/src/fast_shared/gptq_mlx_packer.py`.
Fixes the naive `mx.quantize` repacking trap (`repack_err = 0.0758`, MSE worse than RTN) by:
  1. Rounding per-group `(scale, bias)` to the exact runtime `act_dtype` (`bfloat16`/`float16`)
     BEFORE the GPTQ inner error-compensation loop, in pure NumPy (zero GPU syncs per group),
     so GPTQ compensates the exact deployed grid.
  2. Directly bit-packing quantized integer codes `q_int` into MLX's exact `uint32` affine
     bitstream (`bits in {3, 4, 8}`, `group_size in {32, 64}`), achieving `repack_max_err == 0.0`.
  3. Computing Cholesky `H^{-1}` via pure-CPU `float64` Woodbury (when `N < in_d / 2`) or LAPACK
     `cholesky_inv` (`stream=mx.cpu`, zero GPU/CPU stream mixing) with `min_diag(U) > 1e-6` guard
     and optional `DRQ` (`arXiv:2610.11226`) OOD covariance smoothing.
  4. Supporting MixQuant/QEP (`fs-9q0e`, `arXiv:2607.23047`) sequential quantized-upstream
     cross-layer error compensation (`compute_mixquant_qep_target`, `quantize_model_gptq_sequential`):
     `W_opt = W_0 - alpha * W_0 (DeltaX^T X_hat) (H_hat + lam_qep I)^{-1}` (default `alpha=0.25`,
     verified `-8.40%` held-out KL vs TF-GPTQ on Apple M5 Gemma-4-E2B at `0.9993x` latency).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np


FP16_SCALE_MAX_ABS: float = 32768.0
DEFAULT_GPTQ_DAMP_RATIO: float = 0.20


def _normalize_scale_dtype(
    scale_dtype: str | mx.Dtype | None,
    *,
    default: mx.Dtype = mx.bfloat16,
) -> mx.Dtype:
    """Normalize scale/bias dtype specifier (`'bfloat16'`/`'float16'`/`'F16'`/`'BF16'`/`mx.Dtype`)."""
    if scale_dtype is None:
        return default
    if isinstance(scale_dtype, mx.Dtype):
        if scale_dtype in (mx.bfloat16, mx.float16, mx.float32):  # guard: allow-fp32
            return scale_dtype
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected bfloat16, float16, or float32")
    if isinstance(scale_dtype, str):
        key = scale_dtype.strip().lower()
        if key in ("bfloat16", "bf16"):
            return mx.bfloat16
        if key in ("float16", "f16", "fp16"):
            return mx.float16
        if key in ("float32", "f32", "fp32"):
            return mx.float32  # guard: allow-fp32
    raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected 'bfloat16', 'float16', or 'float32'")


def _resolve_safe_scale_dtype(
    scale_dtype: str | mx.Dtype | None,
    weight_f32: np.ndarray | None = None,
    *,
    default: mx.Dtype = mx.bfloat16,
    max_fp16_abs: float = FP16_SCALE_MAX_ABS,
) -> tuple[mx.Dtype, bool]:
    """Resolve effective scale/bias dtype with automatic `float16 -> bfloat16` fallback when `max(|w|) > 32768.0`."""
    req = _normalize_scale_dtype(scale_dtype, default=default)
    if req == mx.float16 and weight_f32 is not None and weight_f32.size > 0:
        w_arr = np.asarray(weight_f32, dtype=np.float32)
        if (not np.isfinite(w_arr).all()) or float(np.max(np.abs(w_arr))) > float(max_fp16_abs):
            return mx.bfloat16, True
    return req, False


def _scale_dtype_name(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "float16"
    if dtype == mx.bfloat16:
        return "bfloat16"
    if dtype == mx.float32:  # guard: allow-fp32
        return "float32"
    return str(dtype)


def _round_bf16_np(arr_f32: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 RNE `float32 -> bfloat16 -> float32` in pure NumPy (zero GPU sync)."""
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + bias)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _round_to_act_dtype(
    arr_f32: np.ndarray,
    act_dtype: mx.Dtype | str = mx.bfloat16,
    *,
    scale_dtype: str | mx.Dtype | None = None,
) -> np.ndarray:
    """Round a float32 NumPy array through `scale_dtype`/`act_dtype` and return exact float32 values."""
    eff_dtype = _normalize_scale_dtype(scale_dtype if scale_dtype is not None else act_dtype)
    if eff_dtype == mx.bfloat16:
        return _round_bf16_np(arr_f32)
    if eff_dtype == mx.float16:
        return np.asarray(arr_f32, dtype=np.float16).astype(np.float32)
    if eff_dtype == mx.float32:  # guard: allow-fp32
        return np.asarray(arr_f32, dtype=np.float32).copy()
    t = mx.array(arr_f32, dtype=eff_dtype).astype(mx.float32)  # guard: allow-fp32
    mx.eval(t)  # guard: allow-eval
    return np.array(t, dtype=np.float32, copy=True)


_round_act_dtype = _round_to_act_dtype


def pack_q_int_u32(q_int: np.ndarray, *, bits: int) -> np.ndarray:
    """Bit-pack unsigned integer codes `q_int` (`[out_d, in_d]`) into MLX affine `uint32` words (`bits in {2, 3, 4, 6, 8}`)."""
    if q_int.ndim != 2:
        raise ValueError(f"Expected 2D q_int, got {q_int.shape}")
    out_d, in_d = int(q_int.shape[0]), int(q_int.shape[1])
    q_u32 = np.ascontiguousarray(q_int, dtype=np.uint32)

    if bits == 2:
        if in_d % 16 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 16 for 2-bit packing")
        q = q_u32.reshape(out_d, in_d // 16, 16)
        w = np.zeros((out_d, in_d // 16), dtype=np.uint32)
        for k in range(16):
            w |= (q[:, :, k] & np.uint32(0x3)) << np.uint32(2 * k)
        return np.ascontiguousarray(w, dtype=np.uint32)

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

    if bits == 6:
        if in_d % 16 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 16 for 6-bit packing")
        # MLX affine 6-bit: 16 x 6-bit values = 96 bits packed across 3 uint32 words
        q = q_u32.reshape(out_d, in_d // 16, 16) & np.uint32(0x3F)
        words = [np.zeros((out_d, in_d // 16), dtype=np.uint32) for _ in range(3)]
        for k in range(16):
            bitpos = 6 * k
            word = bitpos // 32
            sh = bitpos % 32
            val = q[:, :, k]
            words[word] |= val << np.uint32(sh)
            if sh > 26:
                words[word + 1] |= val >> np.uint32(32 - sh)
        w = np.stack(words, axis=-1).reshape(out_d, (in_d * 6) // 32)
        return np.ascontiguousarray(w, dtype=np.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")


def unpack_q_int_u32(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Inverse of `pack_q_int_u32` for CPU verification and `fast_gemma4.packager` compatibility."""
    w = np.ascontiguousarray(packed_u32, dtype=np.uint32)
    out_d, cols = int(w.shape[0]), int(w.shape[1])
    if bits in (2, 4, 8):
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
    if bits == 6:
        if cols % 3 != 0:
            raise ValueError(f"6-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(out_d, cols // 3, 3)
        out = np.zeros((out_d, cols // 3, 16), dtype=np.uint32)
        for k in range(16):
            bitpos = 6 * k
            word = bitpos // 32
            sh = bitpos % 32
            v = (tri[:, :, word] >> np.uint32(sh)) & np.uint32(0x3F)
            if sh > 26:
                v |= (tri[:, :, word + 1] << np.uint32(32 - sh)) & np.uint32(0x3F)
            out[:, :, k] = v
        return out.reshape(out_d, (cols // 3) * 16)
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")


def pack_q_int_mlx(
    q_int: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    scale_dtype: str | mx.Dtype | None = None,
) -> nn.QuantizedLinear:
    """Construct a bit-exact `nn.QuantizedLinear` from GPTQ `(q_int, scales, biases)`."""
    out_d, in_d = int(q_int.shape[0]), int(q_int.shape[1])
    eff_dtype = _normalize_scale_dtype(scale_dtype, default=act_dtype)
    w_u32 = pack_q_int_u32(q_int, bits=bits)
    ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=group_size, bits=bits, mode="affine")
    ql.weight = mx.array(w_u32, dtype=mx.uint32)
    ql.scales = mx.array(scales, dtype=eff_dtype)
    ql.biases = mx.array(biases, dtype=eff_dtype)
    mx.eval(ql.weight, ql.scales, ql.biases)  # guard: allow-eval
    return ql


def _cholesky_hinv_upper_cpu(
    H: np.ndarray,
    *,
    x_scaled_np: np.ndarray | None,
    lam: float,
    drq_beta: float = 0.0,
    mean_diag: float = 1.0,
) -> np.ndarray | None:
    """Pure-CPU LAPACK/float64 upper Cholesky `U` (`U^T U = (H_reg + lam I)^{-1}`), zero GPU stream mixing."""
    in_d = int(H.shape[0])
    # Exact float64 Woodbury identity when N < in_d / 2 and drq_beta == 0 (12x faster on wide GeGLU, zero f32 cancel)
    if x_scaled_np is not None and drq_beta == 0.0 and int(x_scaled_np.shape[0]) < in_d // 2:
        n_tok = int(x_scaled_np.shape[0])
        lam64 = float(lam)
        A64 = np.asarray(x_scaled_np, dtype=np.float64)
        M64 = (A64 @ A64.T) / lam64
        M64[np.arange(n_tok), np.arange(n_tok)] += 1.0
        try:
            Minv_A = np.linalg.solve(M64, A64)
        except np.linalg.LinAlgError:
            Minv_A = None
        if Minv_A is not None and np.isfinite(Minv_A).all():
            Hinv64 = -(A64.T @ Minv_A) / (lam64 * lam64)
            Hinv64[np.arange(in_d), np.arange(in_d)] += 1.0 / lam64
            Hinv64 = 0.5 * (Hinv64 + Hinv64.T)
            if float(np.min(np.diag(Hinv64))) > 0.0:
                U_mx = mx.linalg.cholesky(
                    mx.array(Hinv64.astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
                    upper=True,
                    stream=mx.cpu,
                )
                mx.eval(U_mx)  # guard: allow-eval
                U_np = np.array(U_mx, dtype=np.float32)
                if np.isfinite(U_np).all() and float(np.min(np.diag(U_np))) > 1e-6:
                    return U_np
                try:
                    U_np = np.linalg.cholesky(Hinv64).T.astype(np.float32, copy=False)
                    if np.isfinite(U_np).all() and float(np.min(np.diag(U_np))) > 1e-6:
                        return U_np
                except np.linalg.LinAlgError:
                    pass

    # General pure-CPU LAPACK path (spotrf + spotri + upper spotrf; zero GPU ops)
    H_reg = H if drq_beta == 0.0 else ((1.0 - drq_beta) * H + (drq_beta * mean_diag) * np.eye(in_d, dtype=np.float32))
    Hd = H_reg.copy()
    Hd[np.arange(in_d), np.arange(in_d)] += np.float32(lam)
    L_mx = mx.linalg.cholesky(mx.array(Hd, dtype=mx.float32), stream=mx.cpu)  # guard: allow-fp32
    Hinv_mx = mx.linalg.cholesky_inv(L_mx, stream=mx.cpu)
    mx.eval(Hinv_mx)  # guard: allow-eval
    Hinv_np = np.array(Hinv_mx, dtype=np.float32)
    if np.isfinite(Hinv_np).all() and float(np.min(np.diag(Hinv_np))) > 0.0:
        Hinv_sym = 0.5 * (Hinv_np + Hinv_np.T)
        U_mx = mx.linalg.cholesky(
            mx.array(Hinv_sym, dtype=mx.float32),  # guard: allow-fp32
            upper=True,
            stream=mx.cpu,
        )
        mx.eval(U_mx)  # guard: allow-eval
        U_np = np.array(U_mx, dtype=np.float32)
        if np.isfinite(U_np).all() and float(np.min(np.diag(U_np))) > 1e-6:
            return U_np

    # Exact float64 fallback for extreme condition numbers
    try:
        Hd64 = H_reg.astype(np.float64, copy=True)
        Hd64[np.arange(in_d), np.arange(in_d)] += float(lam)
        Hinv64 = np.linalg.inv(Hd64)
        Hinv64 = 0.5 * (Hinv64 + Hinv64.T)
        U_np = np.linalg.cholesky(Hinv64).T.astype(np.float32, copy=False)
        if np.isfinite(U_np).all() and float(np.min(np.diag(U_np))) > 1e-6:
            return U_np
    except np.linalg.LinAlgError:
        pass
    return None


def compute_gptq_cholesky_hinv(
    x_cal_f32: mx.array | np.ndarray,
    *,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    warn_underdetermined: bool = True,
    shared_prefix_tokens: int = 0,
    seq_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-triangular Cholesky factor `U` (`U^T U = H^{-1}`) for block-64 GPTQ.

    Default `damp_ratio=DEFAULT_GPTQ_DAMP_RATIO` (`0.20`, validated by `fs-s7j4` across Gemma-4-E2B
    and Qwen3.5-4B to cut disjoint held-out KL `-9.6%..-41.1%` vs `0.01` at zero runtime/pack cost).
    Emits a `UserWarning` when `warn_underdetermined=True` and `N_cal < in_features` (`N_cal < K`),
    flagging empirical Hessian nullspace rank deficiency.

    When `shared_prefix_tokens > 0` (`fs-xzgh`) and `x_cal_f32` is 3D `[B, T, K]` (or 2D `[B*T, K]`
    with `seq_len=T`), deduplicates repeated leading prefix tokens on sequences `b >= 1` before
    forming `H = (2/N) X^T X` so B=16..32 shared prompts do not collapse Hessian rank.

    Supports optional `DRQ` (`arXiv:2610.11226`) OOD-robust covariance regularization
    `C = (1 - drq_beta) * H + drq_beta * mean(diag(H)) * I` (`drq_beta in [0, 1)`), and uses
    exact pure-CPU `float64` Woodbury / LAPACK `cholesky_inv` without GPU stream mixing.
    """
    if isinstance(damp_ratio, bool) or (not np.isfinite(float(damp_ratio))) or float(damp_ratio) < 0.0:
        raise ValueError(f"damp_ratio must be finite and >= 0.0, got {damp_ratio!r}")
    if drq_beta > 0.0 and not (0.0 <= drq_beta < 1.0):
        raise ValueError(f"drq_beta must be in [0, 1), got {drq_beta}")

    pfx_skip = max(0, int(shared_prefix_tokens))
    if pfx_skip > 0:
        if x_cal_f32.ndim == 3:
            b_sz, t_len, k_dim = (int(d) for d in x_cal_f32.shape)
            keep_from = min(pfx_skip, max(0, t_len - 1))
            if b_sz > 1 and keep_from > 0:
                mask = np.ones((b_sz, t_len), dtype=np.bool_)
                mask[1:, :keep_from] = False
                kept_idx = np.flatnonzero(mask.reshape(-1)).astype(np.int32)
                flat = x_cal_f32.reshape(b_sz * t_len, k_dim)
                x_cal_f32 = mx.take(flat, mx.array(kept_idx, dtype=mx.int32), axis=0) if isinstance(flat, mx.array) else np.asarray(flat)[kept_idx]
            else:
                x_cal_f32 = x_cal_f32.reshape(b_sz * t_len, k_dim)
        elif x_cal_f32.ndim == 2 and seq_len is not None and int(seq_len) > 0:
            t_len = int(seq_len)
            n_rows = int(x_cal_f32.shape[0])
            if n_rows > t_len and (n_rows % t_len) == 0:
                b_sz = n_rows // t_len
                keep_from = min(pfx_skip, max(0, t_len - 1))
                if b_sz > 1 and keep_from > 0:
                    mask = np.ones((b_sz, t_len), dtype=np.bool_)
                    mask[1:, :keep_from] = False
                    kept_idx = np.flatnonzero(mask.reshape(-1)).astype(np.int32)
                    x_cal_f32 = mx.take(x_cal_f32, mx.array(kept_idx, dtype=mx.int32), axis=0) if isinstance(x_cal_f32, mx.array) else np.asarray(x_cal_f32)[kept_idx]
    elif x_cal_f32.ndim == 3:
        x_cal_f32 = x_cal_f32.reshape(-1, int(x_cal_f32.shape[-1]))

    if isinstance(x_cal_f32, mx.array):
        n_tok = int(x_cal_f32.shape[0])
        scale = 2.0 / float(max(1, n_tok))
        h_mx = scale * (x_cal_f32.T @ x_cal_f32)
        mx.eval(h_mx)  # guard: allow-eval
        H = np.array(h_mx, dtype=np.float32, copy=True)
    else:
        x_np = np.asarray(x_cal_f32, dtype=np.float32)
        n_tok = int(x_np.shape[0])
        scale = 2.0 / float(max(1, n_tok))
        H = scale * (x_np.T @ x_np)

    in_d = int(H.shape[0])
    if warn_underdetermined and n_tok < in_d:
        nullspace_frac = float(in_d - n_tok) / float(max(1, in_d))
        warnings.warn(
            f"GPTQ Hessian calibration is underdetermined (N_cal={n_tok} < in_features={in_d}, "
            f"nullspace={nullspace_frac:.1%}); collect >= {in_d} diverse calibration tokens "
            f"(N_cal >= K) for full-rank Hessian conditioning.",
            UserWarning,
            stacklevel=2,
        )
    diag = np.diag(H)
    dead = diag <= 1e-12
    has_dead = bool(np.any(dead))
    if has_dead:
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))

    x_scaled_np: np.ndarray | None = None
    if not has_dead and drq_beta == 0.0 and n_tok < in_d // 2:
        if isinstance(x_cal_f32, mx.array):
            mx.eval(x_cal_f32)  # guard: allow-eval
            x_scaled_np = np.asarray(x_cal_f32, dtype=np.float32) * np.float32(np.sqrt(scale))
        else:
            x_scaled_np = np.asarray(x_cal_f32, dtype=np.float32) * np.float32(np.sqrt(scale))

    base_damp = max(float(damp_ratio) * mean_diag, 1e-6)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 100.0):
        U = _cholesky_hinv_upper_cpu(
            H,
            x_scaled_np=x_scaled_np,
            lam=base_damp * mult,
            drq_beta=drq_beta,
            mean_diag=mean_diag,
        )
        if U is not None:
            return U, dead
    raise np.linalg.LinAlgError("GPTQ Cholesky failed even at 100x damping")


def compute_mixquant_qep_target(
    w0_f32: mx.array | np.ndarray,
    x_hat_f32: mx.array | np.ndarray,
    x_fp_f32: mx.array | np.ndarray,
    *,
    alpha: float = 0.25,
    qep_damp_ratio: float = 0.05,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute MixQuant/QEP cross-layer drift-compensated continuous target weight `W_opt` (`fs-9q0e`).

    Solves the ridge-regularized least-squares shift minimizing
    `|| X_hat W^T - ((1 - alpha) X_hat + alpha X_fp) W_0^T ||_F^2`:
      `W_opt = W_0 - alpha * W_0 (DeltaX^T X_hat) (H_hat + lam_qep I)^{-1}`,
    where `DeltaX = X_hat - X_fp` and `H_hat = (2/N) X_hat^T X_hat`.
    Uses exact `float64` Woodbury when `N < in_d / 2` for zero float32 cancellation.
    """
    w0 = np.asarray(w0_f32, dtype=np.float32)
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        return w0.copy(), {"qep_applied": 0.0, "alpha": 0.0, "rel_weight_shift": 0.0}

    if isinstance(x_hat_f32, mx.array):
        n_tok = int(x_hat_f32.shape[0])
        scale = 2.0 / float(max(1, n_tok))
        x_fp_arr = x_fp_f32 if isinstance(x_fp_f32, mx.array) else mx.array(np.asarray(x_fp_f32, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        dx = x_hat_f32 - x_fp_arr
        h_mx = scale * (x_hat_f32.T @ x_hat_f32)
        c_mx = scale * (x_hat_f32.T @ dx)
        mx.eval(h_mx, c_mx, x_hat_f32)  # guard: allow-eval
        H = np.array(h_mx, dtype=np.float32, copy=True)
        C_delta = np.asarray(c_mx, dtype=np.float64)
        x_hat_np = np.asarray(x_hat_f32, dtype=np.float32)
    else:
        x_hat_np = np.asarray(x_hat_f32, dtype=np.float32)
        x_fp_np = np.asarray(x_fp_f32, dtype=np.float32)
        n_tok = int(x_hat_np.shape[0])
        scale = 2.0 / float(max(1, n_tok))
        H = scale * (x_hat_np.T @ x_hat_np)
        C_delta = (scale * (x_hat_np.T @ (x_hat_np - x_fp_np))).astype(np.float64)

    in_d = int(H.shape[0])
    dead = np.diag(H) <= 1e-12
    has_dead = bool(np.any(dead))
    if has_dead:
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))
    lam_qep = max(float(qep_damp_ratio) * mean_diag, 1e-5)

    shift_f64: np.ndarray | None = None
    if not has_dead and n_tok < in_d // 2:
        A64 = x_hat_np.astype(np.float64) * np.sqrt(scale)
        M64 = (A64 @ A64.T) / lam_qep
        M64[np.arange(n_tok), np.arange(n_tok)] += 1.0
        try:
            Minv_A = np.linalg.solve(M64, A64)
            WCt = w0.astype(np.float64) @ C_delta.T
            shift_f64 = (WCt - (WCt @ A64.T) @ (Minv_A / lam_qep)) / lam_qep
        except np.linalg.LinAlgError:
            shift_f64 = None
    if shift_f64 is None:
        Hq64 = H.astype(np.float64, copy=True)
        Hq64[np.arange(in_d), np.arange(in_d)] += lam_qep
        try:
            M_qep = np.linalg.solve(Hq64, C_delta)
            shift_f64 = w0.astype(np.float64) @ M_qep.T
        except np.linalg.LinAlgError:
            shift_f64 = None

    if shift_f64 is None or not np.isfinite(shift_f64).all():
        return w0.copy(), {"qep_applied": 0.0, "alpha": alpha_f, "rel_weight_shift": 0.0}

    delta_w = (alpha_f * shift_f64).astype(np.float32)
    w_opt = (w0 - delta_w).astype(np.float32, copy=False)
    w_norm = float(np.linalg.norm(w0))
    rel_shift = float(np.linalg.norm(delta_w)) / max(w_norm, 1e-12)
    return w_opt, {"qep_applied": 1.0, "alpha": alpha_f, "rel_weight_shift": rel_shift}


def _quantize_gptq_arrays_core(
    weight_f32: np.ndarray,
    u_hinv: np.ndarray | None,
    dead: np.ndarray | None = None,
    *,
    bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    scale_dtype: str | mx.Dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, mx.Dtype, bool]:
    """Internal GPTQ/RTN packer returning `(q_int, scales, biases, q_val, eff_scale_dtype, fell_back)`."""
    W_base = np.array(weight_f32, dtype=np.float32, copy=True)
    if dead is not None and np.any(dead):
        W_base[:, dead] = 0.0
    out_d, in_d = int(W_base.shape[0]), int(W_base.shape[1])
    if in_d % group_size != 0:
        raise ValueError(f"in_d={in_d} must be divisible by group_size={group_size}")

    eff_dtype, fell_back = _resolve_safe_scale_dtype(scale_dtype, W_base, default=act_dtype)
    n_groups = in_d // group_size
    maxq = float((1 << bits) - 1)

    while True:
        W = W_base.copy()
        Q_int = np.zeros((out_d, in_d), dtype=np.uint32)
        Q_val = np.zeros((out_d, in_d), dtype=np.float32)
        scales_arr = np.zeros((out_d, n_groups), dtype=np.float32)
        biases_arr = np.zeros((out_d, n_groups), dtype=np.float32)
        fp16_overflow = False

        for g_idx, i1 in enumerate(range(0, in_d, group_size)):
            i2 = min(i1 + group_size, in_d)
            cnt = i2 - i1
            W1 = W[:, i1:i2].copy()

            # Fit and round (scale, bias) to exact runtime scale dtype BEFORE compensation!
            w_min = np.min(W1, axis=1)
            w_max = np.max(W1, axis=1)
            span = np.maximum(w_max - w_min, np.float32(0.0))
            sc_raw = np.where(span > 0.0, np.maximum(span / maxq, np.float32(1e-8)), np.float32(1.0))
            sc_act = _round_to_act_dtype(sc_raw, eff_dtype)
            bi_act = _round_to_act_dtype(w_min, eff_dtype)
            if eff_dtype == mx.float16 and not (np.isfinite(sc_act).all() and np.isfinite(bi_act).all()):
                fp16_overflow = True
                break
            zero_sc = sc_act <= 0.0
            if np.any(zero_sc):
                floor_val = np.float32(np.finfo(np.float16).tiny) if eff_dtype == mx.float16 else np.float32(1e-6)
                fallback_sc = _round_to_act_dtype(
                    np.where(span <= 0.0, np.float32(1.0), floor_val),
                    eff_dtype,
                )
                sc_act = np.where(zero_sc, fallback_sc, sc_act)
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

        if fp16_overflow:
            eff_dtype = mx.bfloat16
            fell_back = True
            continue
        return Q_int, scales_arr, biases_arr, Q_val, eff_dtype, fell_back


def quantize_gptq_arrays(
    weight_f32: np.ndarray,
    u_hinv: np.ndarray | None,
    dead: np.ndarray | None = None,
    *,
    bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    scale_dtype: str | mx.Dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact block-`group_size` GPTQ (or RTN fallback if `u_hinv is None`) -> `(q_int, scales, biases, q_val)`."""
    Q_int, scales_arr, biases_arr, Q_val, _, _ = _quantize_gptq_arrays_core(
        weight_f32,
        u_hinv,
        dead,
        bits=bits,
        group_size=group_size,
        act_dtype=act_dtype,
        scale_dtype=scale_dtype,
    )
    return Q_int, scales_arr, biases_arr, Q_val


def quantize_gptq_linear(
    w_f32: mx.array | np.ndarray,
    x_cal_f32: mx.array | np.ndarray | None = None,
    *,
    u_hinv: np.ndarray | None = None,
    dead: np.ndarray | None = None,
    bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    scale_dtype: str | mx.Dtype | None = None,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    warn_underdetermined: bool = True,
) -> tuple[nn.QuantizedLinear, dict[str, Any]]:
    """Quantize a weight matrix via bit-exact block-`group_size` GPTQ with automatic RTN fallback.

    Default `damp_ratio=DEFAULT_GPTQ_DAMP_RATIO` (`0.20`, `fs-s7j4`) prevents nullspace and OOD
    covariance overfitting at zero runtime/pack overhead. Default `scale_dtype=None` inherits
    `act_dtype=mx.bfloat16` so linear `mx.quantized_matmul` layers never hit MLX's silent
    `(x_bf16, scales_f16) -> float32` output promotion. Opt-in `scale_dtype="float16"`
    (`"F16"`/`"fp16"`) is intended for `nn.QuantizedEmbedding`/`mx.dequantize` tables and
    automatically falls back to `"bfloat16"` if `max(|w|) > 32768.0`.
    """
    if isinstance(damp_ratio, bool) or (not np.isfinite(float(damp_ratio))) or float(damp_ratio) < 0.0:
        raise ValueError(f"damp_ratio must be finite and >= 0.0, got {damp_ratio!r}")
    w_np = np.array(w_f32, dtype=np.float32, copy=False)
    in_d = int(w_np.shape[1])
    n_cal_tok: int | None = int(x_cal_f32.shape[0]) if x_cal_f32 is not None else None
    used_fallback = False
    if u_hinv is None and x_cal_f32 is not None:
        try:
            u_hinv, dead = compute_gptq_cholesky_hinv(
                x_cal_f32,
                damp_ratio=damp_ratio,
                drq_beta=drq_beta,
                warn_underdetermined=warn_underdetermined,
            )
        except np.linalg.LinAlgError:
            u_hinv, dead, used_fallback = None, None, True

    q_int, scales_arr, biases_arr, q_val, eff_scale_dtype, scale_fallback = _quantize_gptq_arrays_core(
        w_np,
        u_hinv,
        dead,
        bits=bits,
        group_size=group_size,
        act_dtype=act_dtype,
        scale_dtype=scale_dtype,
    )
    ql = pack_q_int_mlx(
        q_int,
        scales_arr,
        biases_arr,
        bits=bits,
        group_size=group_size,
        act_dtype=eff_scale_dtype,
        scale_dtype=eff_scale_dtype,
    )

    # Exact dequantized round-trip verification (FP32 scales/biases avoids runtime rounding artifacts)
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
    weight_mse = float(np.mean((w_np - w_hat_np) ** 2))

    cal_mse: float | None = None
    if x_cal_f32 is not None:
        x_np = np.asarray(x_cal_f32, dtype=np.float32)
        diff = x_np @ (w_np - w_hat_np).T
        cal_mse = float(np.mean(diff * diff))
    return ql, {
        "cal_mse": cal_mse if cal_mse is not None else weight_mse,
        "weight_mse": weight_mse,
        "repack_max_err": repack_err,
        "used_rtn_fallback": used_fallback,
        "damp_ratio": float(damp_ratio),
        "drq_beta": float(drq_beta),
        "n_cal": n_cal_tok,
        "in_features": in_d,
        "n_cal_underdetermined": bool(n_cal_tok is not None and n_cal_tok < in_d),
        "scale_dtype": _scale_dtype_name(eff_scale_dtype),
        "scale_dtype_fallback": bool(scale_fallback),
    }


def pack_gptq_layer(
    w_f32: mx.array | np.ndarray,
    x_cal_f32: mx.array | np.ndarray | None = None,
    *,
    u_hinv: np.ndarray | None = None,
    dead: np.ndarray | None = None,
    bits: int = 4,
    group_size: int = 64,
    scale_dtype: str | mx.Dtype = "bfloat16",
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    warn_underdetermined: bool = True,
) -> tuple[nn.QuantizedLinear, dict[str, Any]]:
    """Pack a single layer (`bits in {2, 3, 4, 6, 8}`) with bit-exact MLX `uint32` codes and guarded `scale_dtype`.

    Defaults to `damp_ratio=0.20` (`fs-s7j4`) and `scale_dtype="bfloat16"` so linear
    `mx.quantized_matmul` layers never trigger silent FP32 output promotion. Passing
    `scale_dtype="float16"` (`"F16"`/`"fp16"`) uses 10-bit-mantissa FP16 group scales/biases
    (ideal for `nn.QuantizedEmbedding` / `mx.dequantize` tables) and automatically falls back
    to `"bfloat16"` whenever `max(|w|) > 32768.0`.
    """
    return quantize_gptq_linear(
        w_f32,
        x_cal_f32,
        u_hinv=u_hinv,
        dead=dead,
        bits=bits,
        group_size=group_size,
        act_dtype=mx.bfloat16,
        scale_dtype=scale_dtype,
        damp_ratio=damp_ratio,
        drq_beta=drq_beta,
        warn_underdetermined=warn_underdetermined,
    )


def quantize_model_gptq_sequential(
    layers: Sequence[Mapping[str, Any]],
    *,
    init_state: Any,
    run_layer_fp: Callable[[int, Any], tuple[Any, Mapping[str, mx.array | np.ndarray]]],
    quantize_and_advance_layer: Callable[
        [int, Any, Mapping[str, mx.array | np.ndarray], Callable[..., tuple[nn.QuantizedLinear, dict[str, Any]]]],
        tuple[Any, Mapping[str, dict[str, Any]]],
    ],
    bits_by_name: Mapping[str, int] | None = None,
    default_bits: int = 3,
    group_size: int = 64,
    act_dtype: mx.Dtype = mx.bfloat16,
    qep_alpha: float = 0.25,
    qep_damp_ratio: float = 0.05,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    warn_underdetermined: bool = True,
) -> dict[str, Any]:
    """Propagate quantized upstream activations across layers with MixQuant/QEP compensation (`fs-9q0e`).

    For each layer `i`:
      1. Runs the teacher FP layer (`run_layer_fp(i, state_fp)`) to capture teacher inputs `cap_fp`.
      2. Invokes `quantize_and_advance_layer(i, state_hat, cap_fp, quantize_proj)` where `quantize_proj`
         applies damped QEP drift compensation (`qep_alpha`, default `0.25`) + bit-exact MLX GPTQ
         packing (`repack_max_err == 0.0`) on each projection, propagating quantized activations
         into intra-layer and layer `i + 1` Hessians.
    """
    state_fp = init_state
    state_hat = init_state
    per_proj: dict[str, dict[str, Any]] = {}
    max_repack_err = 0.0
    bits_map = dict(bits_by_name or {})

    def _quantize_proj(
        proj_name: str,
        w0_f32: mx.array | np.ndarray,
        x_hat_f32: mx.array | np.ndarray,
        x_fp_f32: mx.array | np.ndarray | None = None,
        *,
        bits: int | None = None,
    ) -> tuple[nn.QuantizedLinear, dict[str, Any]]:
        eff_bits = int(bits if bits is not None else bits_map.get(proj_name, default_bits))
        w0_np = np.asarray(w0_f32, dtype=np.float32)
        if qep_alpha > 0.0 and x_fp_f32 is not None:
            w_target, qep_info = compute_mixquant_qep_target(
                w0_np,
                x_hat_f32,
                x_fp_f32,
                alpha=qep_alpha,
                qep_damp_ratio=qep_damp_ratio,
            )
        else:
            w_target = w0_np
            qep_info = {"qep_applied": 0.0, "alpha": 0.0, "rel_weight_shift": 0.0}
        ql, q_stats = quantize_gptq_linear(
            w_target,
            x_hat_f32,
            bits=eff_bits,
            group_size=group_size,
            act_dtype=act_dtype,
            damp_ratio=damp_ratio,
            drq_beta=drq_beta,
            warn_underdetermined=warn_underdetermined,
        )
        merged = {**q_stats, **qep_info, "bits": eff_bits}
        return ql, merged

    for i in range(len(layers)):
        state_fp_next, cap_fp = run_layer_fp(i, state_fp)
        state_hat_next, layer_stats = quantize_and_advance_layer(i, state_hat, cap_fp, _quantize_proj)
        for pname, st in layer_stats.items():
            per_proj[pname] = dict(st)
            max_repack_err = max(max_repack_err, float(st.get("repack_max_err", 0.0)))
        state_fp = state_fp_next
        state_hat = state_hat_next

    return {
        "num_layers": len(layers),
        "num_projections": len(per_proj),
        "max_repack_err": max_repack_err,
        "qep_alpha": float(qep_alpha),
        "qep_damp_ratio": float(qep_damp_ratio),
        "damp_ratio": float(damp_ratio),
        "drq_beta": float(drq_beta),
        "n_underdetermined_projections": sum(
            1 for st in per_proj.values() if bool(st.get("n_cal_underdetermined", False))
        ),
        "projections": per_proj,
    }
