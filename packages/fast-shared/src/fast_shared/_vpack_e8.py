"""E8 two-bit lattice encoding and dense scoring for vpack."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np

from . import cpu_kernels as _cpu_kernels
from ._vpack_common import (
    _METAL_COMMON_HEADER,
    _resolve_use_metal,
    validate_v3_dim,
)
from .cpu_kernels import CpuBackendMode, e8_2b_score_dense_fastscan

E8_DIM: int = 8


def e8_shift_base(bits: int = 2, symmetric: bool = True) -> float:
    """Return Conway-Sloane base lattice shift (`-1.75` for 2-bit symmetric)."""
    half_m = float(1 << (int(bits) - 1))
    return -half_m + (0.25 if symmetric else 0.0)


def _nearest_d8_bounded_np(v: np.ndarray, hi: int) -> np.ndarray:
    f = np.clip(np.rint(v), 0.0, float(hi)).astype(np.float32)
    f_i = f.astype(np.int32)
    parity_odd = (np.sum(f_i, axis=-1) & 1) != 0
    inf = np.float32(1e30)
    cost_plus = np.where(f + 1.0 <= float(hi), 1.0 + 2.0 * (f - v), inf)
    cost_minus = np.where(f - 1.0 >= 0.0, 1.0 - 2.0 * (f - v), inf)
    use_plus = cost_plus <= cost_minus
    best_cost = np.minimum(cost_plus, cost_minus)
    j = np.argmin(best_cost, axis=-1)
    rows = np.arange(v.shape[0])
    f_fixed = f_i.copy()
    delta = np.where(use_plus[rows, j], np.int32(1), np.int32(-1))
    f_fixed[rows, j] += delta
    return np.where(parity_odd[:, None], f_fixed, f_i).astype(np.uint32)


def _nearest_e8_bounded_np(
    v: np.ndarray, *, bits: int = 2, symmetric: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hi = (1 << bits) - 1
    sh0 = np.float32(e8_shift_base(bits, symmetric))
    sh1 = np.float32(sh0 + 0.5)
    v2 = v.reshape(-1, E8_DIM).astype(np.float32, copy=False)

    u0 = _nearest_d8_bounded_np(v2 - sh0, hi)
    y0 = u0.astype(np.float32) + sh0
    u1 = _nearest_d8_bounded_np(v2 - sh1, hi)
    y1 = u1.astype(np.float32) + sh1

    d0 = np.sum((v2 - y0) ** 2, axis=-1)
    d1 = np.sum((v2 - y1) ** 2, axis=-1)
    coset = (d1 < d0).astype(np.uint32)
    u = np.where(coset[:, None] == 1, u1, u0)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def pack_e8_2b_codes_np(u: np.ndarray, coset: np.ndarray) -> np.ndarray:
    """Pack `(N, D // 8, 8)` even-parity `u` + `(N, D // 8)` `coset` into `(N, D // 16)` uint32."""
    n_vecs, n_e8 = int(u.shape[0]), int(u.shape[1])
    code16 = (
        (u[:, :, 0] & np.uint32(3))
        | ((u[:, :, 1] & np.uint32(3)) << np.uint32(2))
        | ((u[:, :, 2] & np.uint32(3)) << np.uint32(4))
        | ((u[:, :, 3] & np.uint32(3)) << np.uint32(6))
        | ((u[:, :, 4] & np.uint32(3)) << np.uint32(8))
        | ((u[:, :, 5] & np.uint32(3)) << np.uint32(10))
        | ((u[:, :, 6] & np.uint32(3)) << np.uint32(12))
        | (((u[:, :, 7] >> np.uint32(1)) & np.uint32(1)) << np.uint32(14))
        | ((coset & np.uint32(1)) << np.uint32(15))
    ).astype(np.uint32)
    pairs = code16.reshape(n_vecs, n_e8 // 2, 2)
    return np.ascontiguousarray(pairs[:, :, 0] | (pairs[:, :, 1] << np.uint32(16)), dtype=np.uint32)


def unpack_e8_2b_codes_np(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy inverse of `pack_e8_2b_codes_np` -> `(u [N, D // 8, 8], coset [N, D // 8])`."""
    w = np.asarray(packed, dtype=np.uint32)
    n_vecs, n_words = int(w.shape[0]), int(w.shape[1])
    if n_vecs == 0:
        return (
            np.empty((0, n_words * 2, E8_DIM), dtype=np.uint32),
            np.empty((0, n_words * 2), dtype=np.uint32),
        )
    c_lo = w & np.uint32(0xFFFF)
    c_hi = w >> np.uint32(16)
    codes = np.stack([c_lo, c_hi], axis=-1).reshape(n_vecs, n_words * 2)
    u = np.zeros((n_vecs, n_words * 2, E8_DIM), dtype=np.uint32)
    for i in range(7):
        u[:, :, i] = (codes >> np.uint32(2 * i)) & np.uint32(3)
    p7 = np.sum(u[:, :, :7], axis=-1) & np.uint32(1)
    u[:, :, 7] = (((codes >> np.uint32(14)) & np.uint32(1)) << np.uint32(1)) | p7
    coset = (codes >> np.uint32(15)) & np.uint32(1)
    return u, coset


def _nearest_d8_bounded_mlx(mx: Any, v: Any, hi: int) -> Any:
    f = mx.clip(mx.round(v), 0.0, float(hi))
    f_i = f.astype(mx.int32)
    parity_odd = (mx.sum(f_i, axis=-1) & 1) != 0
    inf = mx.array(1e30, dtype=mx.float32)  # guard: allow-fp32
    cost_plus = mx.where(f + 1.0 <= float(hi), 1.0 + 2.0 * (f - v), inf)
    cost_minus = mx.where(f - 1.0 >= 0.0, 1.0 - 2.0 * (f - v), inf)
    use_plus = cost_plus <= cost_minus
    best_cost = mx.minimum(cost_plus, cost_minus)
    j = mx.argmin(best_cost, axis=-1)
    one_hot = mx.arange(E8_DIM, dtype=mx.int32)[None, :] == j[:, None]
    delta = mx.where(use_plus, mx.array(1, dtype=mx.int32), mx.array(-1, dtype=mx.int32))
    f_fixed = mx.where(one_hot, f_i + delta, f_i)
    return mx.where(parity_odd[:, None], f_fixed, f_i).astype(mx.uint32)


def _nearest_e8_bounded_mlx(mx: Any, v: Any, *, bits: int = 2, symmetric: bool = True) -> tuple[Any, Any, Any]:
    hi = (1 << bits) - 1
    sh0 = e8_shift_base(bits, symmetric)
    sh1 = sh0 + 0.5
    v2 = v.reshape(-1, E8_DIM).astype(mx.float32)  # guard: allow-fp32
    u0 = _nearest_d8_bounded_mlx(mx, v2 - sh0, hi)
    y0 = u0.astype(mx.float32) + sh0  # guard: allow-fp32
    u1 = _nearest_d8_bounded_mlx(mx, v2 - sh1, hi)
    y1 = u1.astype(mx.float32) + sh1  # guard: allow-fp32
    d0 = mx.sum((v2 - y0) ** 2, axis=-1)
    d1 = mx.sum((v2 - y1) ** 2, axis=-1)
    coset = (d1 < d0).astype(mx.uint32)
    u = mx.where(coset[:, None] == 1, u1, u0)
    y = mx.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def encode_e8_2b(
    d_centered_rot: np.ndarray,
    *,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] = (0.85, 0.95, 1.05, 1.15),
    use_metal: bool | Literal["auto"] | None = "auto",
    fused: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` centered-rotated vectors into Conway-Sloane `E8-2.0b` codes + FP16 `(scale, bias)`.

    Returns `(codes_u32 [N, D // 16], scale_bias_f16 [N, 2])` (`0 B` codebook!).
    Set `fused=True` to use the guarded Metal encoder on supported normalized
    default-grid batches. Other shapes, grids and numeric ranges use the stock path.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    n_words = dim // 16
    n_e8 = dim // E8_DIM
    if n_vecs == 0:
        return np.empty((0, n_words), dtype=np.uint32), np.empty((0, 2), dtype=np.float16)

    mx = _resolve_use_metal(use_metal)
    chunk_vecs = max(256, min(n_vecs, 4096))
    codes_out = np.empty((n_vecs, n_words), dtype=np.uint32)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16)

    if mx is not None and n_vecs >= 256:
        fuse_chunks = (fused and symmetric and tuple(alpha_grid) == (0.85, 0.95, 1.05, 1.15)
                       and dim in (128, 384, 512, 768, 1024))
        for st in range(0, n_vecs, chunk_vecs):
            ed = min(st + chunk_vecs, n_vecs)
            c_n = ed - st
            if fuse_chunks and np.min(arr[st:ed]) >= -2.0 and np.max(arr[st:ed]) <= 2.0:
                from ._vpack_e8_encode_metal import encode_chunk
                codes_out[st:ed], sb_out[st:ed] = encode_chunk(mx, arr[st:ed], alpha_grid)
                continue
            x = mx.array(arr[st:ed], dtype=mx.float32)  # guard: allow-fp32
            x_n2 = mx.sum(x * x, axis=-1)
            rms = mx.sqrt(x_n2 / float(dim))[:, None] + 1e-12
            xn = x / rms

            best_err = mx.full((c_n,), 1e30, dtype=mx.float32)  # guard: allow-fp32
            best_u = mx.zeros((c_n, n_e8, E8_DIM), dtype=mx.uint32)
            best_c = mx.zeros((c_n, n_e8), dtype=mx.uint32)
            best_s = mx.zeros((c_n,), dtype=mx.float16)
            exact_b = mx.clip(-0.5 * x_n2, -65504.0, 0.0).astype(mx.float16)

            for alpha in alpha_grid:
                y_flat, u_flat, c_flat = _nearest_e8_bounded_mlx(mx, xn * alpha, bits=2, symmetric=symmetric)
                y = y_flat.reshape(c_n, dim)
                y_n2 = mx.sum(y * y, axis=-1)
                dot_xy = mx.sum(x * y, axis=-1)
                s_opt = mx.where(y_n2 > 1e-12, dot_xy / mx.maximum(y_n2, 1e-12), 0.0)
                s_opt_f32 = s_opt.astype(mx.float16).astype(mx.float32)  # guard: allow-fp32
                err = mx.sum((x - y * s_opt_f32[:, None]) ** 2, axis=-1)
                better = err < best_err
                min_dot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(x_n2 * y_n2, 0.0)), 1e-12)
                s_unb = mx.where(
                    (x_n2 > 1e-12) & (dot_xy > min_dot),
                    mx.minimum(x_n2 / mx.maximum(dot_xy, 1e-12), 65504.0),
                    mx.clip(s_opt, 0.0, 65504.0),
                )
                s_unb_f16 = s_unb.astype(mx.float16)

                best_err = mx.where(better, err, best_err)
                best_u = mx.where(better[:, None, None], u_flat.reshape(c_n, n_e8, E8_DIM), best_u)
                best_c = mx.where(better[:, None], c_flat.reshape(c_n, n_e8), best_c)
                best_s = mx.where(better, s_unb_f16, best_s)

            code16 = (
                (best_u[:, :, 0] & 3)
                | ((best_u[:, :, 1] & 3) << 2)
                | ((best_u[:, :, 2] & 3) << 4)
                | ((best_u[:, :, 3] & 3) << 6)
                | ((best_u[:, :, 4] & 3) << 8)
                | ((best_u[:, :, 5] & 3) << 10)
                | ((best_u[:, :, 6] & 3) << 12)
                | (((best_u[:, :, 7] >> 1) & 1) << 14)
                | ((best_c & 1) << 15)
            ).astype(mx.uint32)
            pairs = code16.reshape(c_n, n_words, 2)
            pk = (pairs[:, :, 0] | (pairs[:, :, 1] << 16)).astype(mx.uint32)
            sb = mx.stack([best_s, exact_b], axis=-1)
            mx.eval(pk, sb)  # guard: allow-eval
            codes_out[st:ed] = np.array(pk, dtype=np.uint32)
            sb_out[st:ed] = np.array(sb, dtype=np.float16)
        return codes_out, sb_out

    # Pure-NumPy path
    for st in range(0, n_vecs, chunk_vecs):
        ed = min(st + chunk_vecs, n_vecs)
        c_n = ed - st
        x = arr[st:ed]
        x64 = x.astype(np.float64)
        x_n2 = np.sum(x64 * x64, axis=-1)
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True)) + np.float32(1e-12)
        xn = x / rms

        best_err = np.full((c_n,), np.float32(1e30), dtype=np.float32)
        best_u = np.zeros((c_n, n_e8, E8_DIM), dtype=np.uint32)
        best_c = np.zeros((c_n, n_e8), dtype=np.uint32)
        best_s = np.zeros((c_n,), dtype=np.float16)
        exact_b = np.clip(-0.5 * x_n2, -65504.0, 0.0).astype(np.float16)

        for alpha in alpha_grid:
            y_flat, u_flat, c_flat = _nearest_e8_bounded_np(
                xn * np.float32(alpha), bits=2, symmetric=symmetric
            )
            y = y_flat.reshape(c_n, dim)
            y64 = y.astype(np.float64)
            y_n2 = np.sum(y64 * y64, axis=-1)
            dot_xy = np.sum(x64 * y64, axis=-1)
            s_opt = np.where(y_n2 > 1e-12, dot_xy / np.maximum(y_n2, 1e-12), 0.0)
            s_opt_f32 = s_opt.astype(np.float16).astype(np.float32)
            err = np.sum((x - y * s_opt_f32[:, None]) ** 2, axis=-1)
            better = err < best_err
            min_dot = np.maximum(1e-6 * np.sqrt(np.maximum(x_n2 * y_n2, 0.0)), 1e-12)
            s_unb = np.where(
                (x_n2 > 1e-12) & (dot_xy > min_dot),
                np.minimum(x_n2 / np.maximum(dot_xy, 1e-12), 65504.0),
                np.clip(s_opt, 0.0, 65504.0),
            )
            s_unb_f16 = s_unb.astype(np.float16)

            best_err = np.where(better, err, best_err)
            best_u = np.where(better[:, None, None], u_flat.reshape(c_n, n_e8, E8_DIM), best_u)
            best_c = np.where(better[:, None], c_flat.reshape(c_n, n_e8), best_c)
            best_s = np.where(better, s_unb_f16, best_s)

        codes_out[st:ed] = pack_e8_2b_codes_np(best_u, best_c)
        sb_out[st:ed, 0] = best_s
        sb_out[st:ed, 1] = exact_b
    return codes_out, sb_out


def dequantize_e8_2b(
    packed: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize Conway-Sloane `E8-2.0b` codes -> `(d_hat [N, D] f32, bias_f32 [N])`."""
    u, coset = unpack_e8_2b_codes_np(packed)
    sh0 = np.float32(e8_shift_base(2, symmetric))
    y = u.astype(np.float32) + (sh0 + np.float32(0.5) * coset.astype(np.float32))[..., None]
    y2 = y.reshape(y.shape[0], -1)
    scales = scale_bias_f16[:, 0].astype(np.float32)
    biases = scale_bias_f16[:, 1].astype(np.float32)
    return np.ascontiguousarray(y2 * scales[:, None], dtype=np.float32), biases


def e8_2b_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_u32: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    symmetric: bool = True,
    allow_bitset: np.ndarray | None = None,
    use_fastscan: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """CPU scorer for Conway-Sloane `e8_2b` (`[Q, N]` or `[N]` float32) via C++17 SIMD FastScan (`fs-p7wq`)."""
    qr = np.asarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    qc = np.asarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    n_docs = int(codes_u32.shape[0])
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty
    if use_fastscan and dim > 0 and (dim % 64) == 0:
        out = e8_2b_score_dense_fastscan(
            qr,
            qc,
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            allow_bitset=allow_bitset,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return out[0] if was_1d else out
    d_hat, biases = dequantize_e8_2b(codes_u32, scale_bias_f16, symmetric=symmetric)
    out = np.ascontiguousarray(
        qc[:, None] + biases[None, :].astype(np.float32) + (qr @ d_hat.T),
        dtype=np.float32,
    )
    zero_m = biases > np.float32(0.0)
    if np.any(zero_m):
        q_bad = (~np.all(np.isfinite(qr), axis=-1)) | np.isnan(qc)
        out[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
    if allow_bitset is not None:
        allowed_mask = _cpu_kernels._unpack_allow_bitset_mask(allow_bitset, n_docs)
        if allowed_mask is not None:
            out[:, ~allowed_mask] = np.float32(-1e30)
    return out[0] if was_1d else out


@lru_cache(maxsize=16)
def _build_e8_2b_dense_kernel(dim: int, symmetric: bool = True, batch_iters: int = 16) -> tuple[Any, int]:
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_words = d // 16
    n_e8 = d // 8
    lanes = 16 if (n_words % 16 == 0) else 8
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    sh0 = e8_shift_base(2, symmetric)
    sh1 = sh0 + 0.5

    src = f"""
    constexpr uint D = {d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint N_E8 = {n_e8}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SHIFT0 = {sh0:.6f}f;
    constexpr float SHIFT1 = {sh1:.6f}f;

    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    threadgroup float q_sh[D];
    threadgroup float qsum_sh[N_E8];
    for (uint i = tid; i < D; i += 128u) q_sh[i] = q_c_rot[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < N_E8; idx += 128u) {{
        uint d0 = idx * 8u;
        qsum_sh[idx] = ((q_sh[d0+0u] + q_sh[d0+1u]) + (q_sh[d0+2u] + q_sh[d0+3u]))
                     + ((q_sh[d0+4u] + q_sh[d0+5u]) + (q_sh[d0+6u] + q_sh[d0+7u]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_c = q_const[0];
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = codes + (size_t)n * N_WORDS;
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
            const uint v0 = wi * 2u;
            const uint d0 = wi * 16u;
            acc += dot_e8_16b(
                w & 0xFFFFu,
                q_sh[d0+0u], q_sh[d0+1u], q_sh[d0+2u], q_sh[d0+3u],
                q_sh[d0+4u], q_sh[d0+5u], q_sh[d0+6u], q_sh[d0+7u],
                qsum_sh[v0], SHIFT0, SHIFT1
            );
            acc += dot_e8_16b(
                w >> 16,
                q_sh[d0+8u], q_sh[d0+9u], q_sh[d0+10u], q_sh[d0+11u],
                q_sh[d0+12u], q_sh[d0+13u], q_sh[d0+14u], q_sh[d0+15u],
                qsum_sh[v0 + 1u], SHIFT0, SHIFT1
            );
        }}
        acc = subwarp_sum_f32<LANES>(acc);
        if (lane_k == 0u) {{
            const float sb_x = float(scale_bias[(size_t)n * 2u]);
            const float sb_y = float(scale_bias[(size_t)n * 2u + 1u]);
            scores[n] = (sb_y > 0.0f) ? ((isnan(q_c) || isnan(acc)) ? NAN : 0.0f) : (q_c + fma(acc, sb_x, sb_y));
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_e8_2b_dense_d{dim}_s{int(symmetric)}_b{batch_iters}",
        input_names=["q_c_rot", "q_const", "codes", "scale_bias"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def e8_2b_dense_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
) -> Any:
    """Metal Conway-Sloane `e8_2b` (0 B codebook) Dense scorer -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_vecs = int(codes_u32.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    kern, vecs_per_tg = _build_e8_2b_dense_kernel(dim, symmetric=symmetric)
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_c_rot.reshape(-1), q_const.reshape(-1), codes_u32, scale_bias_f16],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=32)
def _build_e8_2b_dense_qtiled_kernel(
    dim: int, symmetric: bool = True, q_tile: int = 4, batch_iters: int = 16
) -> tuple[Any, int]:
    """2D Q-tiled `e8_2b` Metal kernel with `<= 9 KiB` FP16 TG SRAM `q_sh` & shared E8 decode (`fs-7v2y`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_words = d // 16
    n_e8 = d // 8
    lanes = 16 if (n_words % 16 == 0) else 8
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    sh0 = e8_shift_base(2, symmetric)
    sh1 = sh0 + 0.5

    acc_decls = "\n".join(f"        float acc_{q} = 0.0f;" for q in range(q_tile))
    dot_lo = "\n".join(
        f"""            {{
                const uint qb = {q}u * D + d0;
                float dv = sh_lo * qsum_sh[{q}u * N_E8 + v0];
                dv = fma(f0, float(q_sh[qb+0u]), dv);
                dv = fma(f1, float(q_sh[qb+1u]), dv);
                dv = fma(f2, float(q_sh[qb+2u]), dv);
                dv = fma(f3, float(q_sh[qb+3u]), dv);
                dv = fma(f4, float(q_sh[qb+4u]), dv);
                dv = fma(f5, float(q_sh[qb+5u]), dv);
                dv = fma(f6, float(q_sh[qb+6u]), dv);
                dv = fma(f7, float(q_sh[qb+7u]), dv);
                acc_{q} += dv;
            }}"""
        for q in range(q_tile)
    )
    dot_hi = "\n".join(
        f"""            {{
                const uint qb = {q}u * D + d0 + 8u;
                float dv = sh_hi * qsum_sh[{q}u * N_E8 + v0 + 1u];
                dv = fma(g0, float(q_sh[qb+0u]), dv);
                dv = fma(g1, float(q_sh[qb+1u]), dv);
                dv = fma(g2, float(q_sh[qb+2u]), dv);
                dv = fma(g3, float(q_sh[qb+3u]), dv);
                dv = fma(g4, float(q_sh[qb+4u]), dv);
                dv = fma(g5, float(q_sh[qb+5u]), dv);
                dv = fma(g6, float(q_sh[qb+6u]), dv);
                dv = fma(g7, float(q_sh[qb+7u]), dv);
                acc_{q} += dv;
            }}"""
        for q in range(q_tile)
    )
    red_body = "\n".join(
        f"""        acc_{q} = subwarp_sum_f32<LANES>(acc_{q});
        if (lane_k == 0u && {q}u < q_cnt) {{
            scores[(size_t)(q_base + {q}u) * N + n] = (sb_y > 0.0f) ? ((isnan(q_c[{q}]) || isnan(acc_{q})) ? NAN : 0.0f) : (q_c[{q}] + fma(acc_{q}, sb_x, sb_y));
        }}"""
        for q in range(q_tile)
    )

    src = f"""
    constexpr uint D = {d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint N_E8 = {n_e8}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SHIFT0 = {sh0:.6f}f;
    constexpr float SHIFT1 = {sh1:.6f}f;

    const uint Q_TOT = (uint)q_const_shape[0];
    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    const uint q_base = threadgroup_position_in_grid.y * Q_TILE;
    if (q_base >= Q_TOT) return;
    const uint q_cnt = min(Q_TILE, Q_TOT - q_base);

    threadgroup half q_sh[Q_TILE * D];
    threadgroup float qsum_sh[Q_TILE * N_E8];
    const uint tot_qd = q_cnt * D;
    auto q_src = q_c_rot + (size_t)q_base * D;
    for (uint i = tid; i < tot_qd; i += 128u) q_sh[i] = half(q_src[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tot_qe = q_cnt * N_E8;
    for (uint idx = tid; idx < tot_qe; idx += 128u) {{
        uint d0 = idx * 8u;
        qsum_sh[idx] = ((float(q_sh[d0+0u]) + float(q_sh[d0+1u])) + (float(q_sh[d0+2u]) + float(q_sh[d0+3u])))
                     + ((float(q_sh[d0+4u]) + float(q_sh[d0+5u])) + (float(q_sh[d0+6u]) + float(q_sh[d0+7u])));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_c[Q_TILE];
    #pragma unroll
    for (uint qt = 0u; qt < Q_TILE; ++qt) {{
        q_c[qt] = (qt < q_cnt) ? q_const[q_base + qt] : 0.0f;
    }}

    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);
    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = codes + (size_t)n * N_WORDS;
{acc_decls}
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
            const uint v0 = wi * 2u;
            const uint d0 = wi * 16u;

            const uint c_lo = w & 0xFFFFu;
            const uint p7_lo = popcount(c_lo & 0x1555u) & 1u;
            const float f0 = float((c_lo      ) & 3u);
            const float f1 = float((c_lo >>  2) & 3u);
            const float f2 = float((c_lo >>  4) & 3u);
            const float f3 = float((c_lo >>  6) & 3u);
            const float f4 = float((c_lo >>  8) & 3u);
            const float f5 = float((c_lo >> 10) & 3u);
            const float f6 = float((c_lo >> 12) & 3u);
            const float f7 = float((((c_lo >> 14) & 1u) << 1) | p7_lo);
            const float sh_lo = (c_lo & 0x8000u) ? SHIFT1 : SHIFT0;
{dot_lo}

            const uint c_hi = w >> 16;
            const uint p7_hi = popcount(c_hi & 0x1555u) & 1u;
            const float g0 = float((c_hi      ) & 3u);
            const float g1 = float((c_hi >>  2) & 3u);
            const float g2 = float((c_hi >>  4) & 3u);
            const float g3 = float((c_hi >>  6) & 3u);
            const float g4 = float((c_hi >>  8) & 3u);
            const float g5 = float((c_hi >> 10) & 3u);
            const float g6 = float((c_hi >> 12) & 3u);
            const float g7 = float((((c_hi >> 14) & 1u) << 1) | p7_hi);
            const float sh_hi = (c_hi & 0x8000u) ? SHIFT1 : SHIFT0;
{dot_hi}
        }}
        float sb_x = 0.0f, sb_y = 0.0f;
        if (lane_k == 0u) {{
            sb_x = float(scale_bias[(size_t)n * 2u]);
            sb_y = float(scale_bias[(size_t)n * 2u + 1u]);
        }}
{red_body}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_e8_2b_dense_qt{q_tile}_f16q_d{d}_s{int(symmetric)}_b{batch_iters}",
        input_names=["q_c_rot", "q_const", "codes", "scale_bias"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def e8_2b_dense_batch_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
) -> Any:
    """Single-launch Q-tiled Metal `e8_2b` Dense scorer -> `[Q, N]` float32 (`fs-7v2y`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q = int(q_const.shape[0])
    n_vecs = int(codes_u32.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1:
        return e8_2b_dense_score_metal(
            q_c_rot[0:1], q_const[0:1], codes_u32, scale_bias_f16, symmetric=symmetric
        )[None, :]
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    q_tile = 4 if dim <= 1024 else 2
    kern, vecs_per_tg = _build_e8_2b_dense_qtiled_kernel(dim, symmetric=symmetric, q_tile=q_tile)
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + q_tile - 1) // q_tile
    (scores,) = kern(  # guard: allow-fp32
        inputs=[mx.contiguous(q_c_rot), mx.contiguous(q_const), codes_u32, scale_bias_f16],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_tg_y, 1),
        threadgroup=(128, 1, 1),
    )
    return scores
