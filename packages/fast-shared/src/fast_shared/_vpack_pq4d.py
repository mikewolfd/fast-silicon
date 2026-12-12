"""Four-dimensional product quantization, encoding and scoring for vpack."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np

from ._vpack_common import (
    _METAL_COMMON_HEADER,
    DEFAULT_FWHT_SEED,
    _cached_fwht_signs,
    _resolve_use_metal,
    fwht128x2,
    fwht128x2_mlx,
    l2_normalize_f32,
    validate_v3_dim,
)


def pack_nibbles_u32(codes_u8: np.ndarray) -> np.ndarray:
    """Pack `(..., G)` 4-bit codes (`G % 8 == 0`) into `(..., G // 8)` uint32 words."""
    arr = np.asarray(codes_u8, dtype=np.uint8)
    g = int(arr.shape[-1])
    if g <= 0 or g % 8 != 0:
        raise ValueError(f"Number of 4D subspaces G={g} must be a positive multiple of 8")
    if arr.size == 0:
        return np.empty((*arr.shape[:-1], g // 8), dtype=np.uint32)
    c = (arr.astype(np.uint32) & np.uint32(0xF)).reshape(*arr.shape[:-1], g // 8, 8)
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    return np.ascontiguousarray(np.sum(c << shifts, axis=-1, dtype=np.uint32), dtype=np.uint32)


def unpack_nibbles_u32(packed_u32: np.ndarray) -> np.ndarray:
    """Unpack `(..., W)` uint32 words into `(..., W * 8)` uint8 4-bit codes."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    n_words = int(w.shape[-1])
    if w.size == 0:
        return np.empty((*w.shape[:-1], n_words * 8), dtype=np.uint8)
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    c = (w[..., None] >> shifts) & np.uint32(0xF)
    return np.ascontiguousarray(c.reshape(*w.shape[:-1], n_words * 8), dtype=np.uint8)


def encode_pq4d_c16_with_codebook(
    vecs: np.ndarray,
    codebook_f32: np.ndarray,
    *,
    mu_f32: np.ndarray | None = None,
    r1_f32: np.ndarray | None = None,
    r2_f32: np.ndarray | None = None,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    normalize: bool | None = None,
    apply_fwht: bool | None = None,
    return_scale_bias: bool = True,
    use_metal: bool | Literal["auto"] | None = "auto",
    chunk_vecs: int = 4096,
    _metal_min_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Encode `(N, D)` vectors against a frozen `(16, 4)` codebook (+ optional frozen `mu_f32` & FWHT).

    When `mu_f32` is provided, defaults to `normalize=True` and `apply_fwht=True` (accepting raw
    embedding vectors for O(1)-refit incremental ingestion). When `mu_f32 is None`, defaults to
    `normalize=False` and `apply_fwht=False` (accepting pre-centered rotated vectors).
    Returns `(packed_u32 [N, D // 32], scale_bias_f16 [N, 2])` when `return_scale_bias=True`,
    or `packed_u32` alone when `return_scale_bias=False`.
    """
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    if cb.shape != (16, 4):
        raise ValueError(f"codebook_f32 must have shape (16, 4), got {cb.shape}")

    g = dim // 4
    n_words = dim // 32
    if n_vecs == 0:
        empty_codes = np.empty((0, n_words), dtype=np.uint32)
        if return_scale_bias:
            return empty_codes, np.empty((0, 2), dtype=np.float16)
        return empty_codes

    mu: np.ndarray | None = None
    if mu_f32 is not None:
        mu = np.ascontiguousarray(mu_f32, dtype=np.float32)
        if mu.shape != (dim,):
            raise ValueError(f"mu_f32 must have shape ({dim},), got {mu.shape}")
        eff_norm = True if normalize is None else bool(normalize)
        eff_fwht = True if apply_fwht is None else bool(apply_fwht)
    else:
        eff_norm = False if normalize is None else bool(normalize)
        eff_fwht = False if apply_fwht is None else bool(apply_fwht)

    r1: np.ndarray | None = None
    r2: np.ndarray | None = None
    if eff_fwht:
        if r1_f32 is None or r2_f32 is None:
            r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        else:
            r1 = np.ascontiguousarray(r1_f32, dtype=np.float32)
            r2 = np.ascontiguousarray(r2_f32, dtype=np.float32)
            if r1.shape != (dim,) or r2.shape != (dim,):
                raise ValueError(f"r1_f32/r2_f32 must have shape ({dim},), got {r1.shape}/{r2.shape}")

    step = max(256, min(n_vecs, int(chunk_vecs)))
    packed_out = np.empty((n_vecs, n_words), dtype=np.uint32)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16) if return_scale_bias else None

    mx = _resolve_use_metal(use_metal)
    if mx is not None and n_vecs >= _metal_min_rows:
        cent_mx = mx.array(cb, dtype=mx.float32)  # guard: allow-fp32
        c_n2_mx = mx.sum(cent_mx * cent_mx, axis=-1)[None, :]
        cent_t_mx = cent_mx.T
        shifts4 = mx.arange(8, dtype=mx.uint32) * mx.array(4, dtype=mx.uint32)
        mu_mx = mx.array(mu, dtype=mx.float32) if mu is not None else None  # guard: allow-fp32
        r1_mx = mx.array(r1, dtype=mx.float32) if r1 is not None else None  # guard: allow-fp32
        r2_mx = mx.array(r2, dtype=mx.float32) if r2 is not None else None  # guard: allow-fp32
        for st in range(0, n_vecs, step):
            ed = min(st + step, n_vecs)
            c_n = ed - st
            x_np = l2_normalize_f32(arr[st:ed]) if eff_norm else arr[st:ed]
            x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
            if mu_mx is not None:
                x_mx = x_mx - mu_mx[None, :]
            if eff_fwht:
                assert r1_mx is not None and r2_mx is not None
                x_mx = fwht128x2_mlx(x_mx, r1_mx, r2_mx, chunk_rows=step)
            blk = x_mx.reshape(-1, 4)
            cid = mx.argmin(c_n2_mx - 2.0 * mx.matmul(blk, cent_t_mx), axis=-1).astype(mx.uint32)
            pk = mx.sum(cid.reshape(c_n, n_words, 8) << shifts4, axis=-1).astype(mx.uint32)
            if sb_out is not None:
                d_hat = mx.take(cent_mx, cid, axis=0).reshape(c_n, dim)
                x_n2 = mx.sum(x_mx * x_mx, axis=-1)
                dh_n2 = mx.sum(d_hat * d_hat, axis=-1)
                dot_xd = mx.sum(x_mx * d_hat, axis=-1)
                min_dot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(x_n2 * dh_n2, 0.0)), 1e-12)
                s_opt = mx.where(dh_n2 > 1e-12, mx.clip(dot_xd / mx.maximum(dh_n2, 1e-12), 0.0, 65504.0), 0.0)
                s_unb = mx.where(
                    (x_n2 > 1e-12) & (dot_xd > min_dot),
                    mx.minimum(x_n2 / mx.maximum(dot_xd, 1e-12), 65504.0),
                    s_opt,
                )
                b_exact = mx.clip(-0.5 * x_n2, -65504.0, 0.0)
                sb_mx = mx.stack([s_unb.astype(mx.float16), b_exact.astype(mx.float16)], axis=-1)
                mx.eval(pk, sb_mx)  # guard: allow-eval
                packed_out[st:ed] = np.array(pk, dtype=np.uint32)
                sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
            else:
                mx.eval(pk)  # guard: allow-eval
                packed_out[st:ed] = np.array(pk, dtype=np.uint32)
        if sb_out is not None:
            return packed_out, sb_out
        return packed_out

    # Pure-NumPy CPU path (reuses block dot products for zero-copy exact unbiased RaBitQ rescaling)
    c_n2_1d = np.sum(cb.astype(np.float64) * cb.astype(np.float64), axis=-1)
    c_n2_np = c_n2_1d.astype(np.float32)[None, :]
    cent_t = np.ascontiguousarray(cb.T, dtype=np.float32)
    for st in range(0, n_vecs, step):
        ed = min(st + step, n_vecs)
        c_n = ed - st
        x_blk = arr[st:ed]
        if eff_norm:
            x_blk = l2_normalize_f32(x_blk)
        if mu is not None:
            x_blk = x_blk - mu[None, :]
        if eff_fwht:
            assert r1 is not None and r2 is not None
            x_blk = fwht128x2(x_blk, r1, r2)
        x_blk = np.ascontiguousarray(x_blk, dtype=np.float32)
        blk = x_blk.reshape(-1, 4)
        dots_blk = blk @ cent_t
        cid_flat = np.argmin(c_n2_np - np.float32(2.0) * dots_blk, axis=-1)
        cid_2d = cid_flat.astype(np.uint8).reshape(c_n, g)
        packed_out[st:ed] = pack_nibbles_u32(cid_2d)
        if sb_out is not None:
            x64 = x_blk.astype(np.float64)
            x_n2 = np.sum(x64 * x64, axis=-1)
            dot_xd = dots_blk[np.arange(cid_flat.size), cid_flat].reshape(c_n, g).sum(axis=-1, dtype=np.float64)
            dh_n2 = c_n2_1d[cid_flat].reshape(c_n, g).sum(axis=-1, dtype=np.float64)
            min_dot = np.maximum(1e-6 * np.sqrt(np.maximum(x_n2 * dh_n2, 0.0)), 1e-12)
            s_opt = np.where(dh_n2 > 1e-12, np.clip(dot_xd / np.maximum(dh_n2, 1e-12), 0.0, 65504.0), 0.0)
            s_unb = np.where(
                (x_n2 > 1e-12) & (dot_xd > min_dot),
                np.minimum(x_n2 / np.maximum(dot_xd, 1e-12), 65504.0),
                s_opt,
            )
            b_exact = np.clip(-0.5 * x_n2, -65504.0, 0.0)
            sb_out[st:ed, 0] = s_unb.astype(np.float16)
            sb_out[st:ed, 1] = b_exact.astype(np.float16)
    if sb_out is not None:
        return packed_out, sb_out
    return packed_out


def _train_pq4d_centroids(samp_np, rng, iters, mx):
    """Train exactly 16 shared centroids on a seeded sample of four-coordinate blocks."""
    n_samp, n_centroids = len(samp_np), 16
    # K-means++ seeded initialization on CPU sample
    cent = np.zeros((n_centroids, 4), dtype=np.float32)
    cent[0] = samp_np[int(rng.integers(0, n_samp))]
    min_d2 = np.sum((samp_np - cent[0]) ** 2, axis=-1)
    for ci in range(1, n_centroids):
        tot = float(np.sum(min_d2))
        if tot > 1e-12:
            probs = min_d2 / tot
            pick = int(rng.choice(n_samp, p=probs))
        else:
            pick = int(rng.integers(0, n_samp))
        cent[ci] = samp_np[pick]
        d2_new = np.sum((samp_np - cent[ci]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2_new)

    if mx is not None:
        samp_mx = mx.array(samp_np, dtype=mx.float32)  # guard: allow-fp32
        cent_mx = mx.array(cent, dtype=mx.float32)  # guard: allow-fp32
        for _ in range(int(iters)):
            c_n2 = mx.sum(cent_mx * cent_mx, axis=-1)[None, :]
            cid = mx.argmin(c_n2 - 2.0 * mx.matmul(samp_mx, cent_mx.T), axis=-1)
            mx.eval(cid)  # guard: allow-eval
            cid_np = np.array(cid, dtype=np.int32)
            counts = np.bincount(cid_np, minlength=n_centroids).astype(np.float32)
            new_cent = np.array(cent_mx, dtype=np.float32)
            for col in range(4):
                sums = np.bincount(cid_np, weights=samp_np[:, col], minlength=n_centroids).astype(
                    np.float32
                )
                non_empty = counts > 0
                new_cent[non_empty, col] = sums[non_empty] / counts[non_empty]
            cent_mx = mx.array(new_cent, dtype=mx.float32)  # guard: allow-fp32

        cent_np = np.ascontiguousarray(np.array(cent_mx, dtype=np.float32), dtype=np.float32)
    else:
        # Pure-NumPy Lloyd iterations
        for _ in range(int(iters)):
            c_n2 = np.sum(cent * cent, axis=-1)[None, :]
            cid_np = np.argmin(c_n2 - np.float32(2.0) * (samp_np @ cent.T), axis=-1).astype(np.int32)
            counts = np.bincount(cid_np, minlength=n_centroids).astype(np.float32)
            new_cent = cent.copy()
            for col in range(4):
                sums = np.bincount(cid_np, weights=samp_np[:, col], minlength=n_centroids).astype(
                    np.float32
                )
                non_empty = counts > 0
                new_cent[non_empty, col] = sums[non_empty] / counts[non_empty]
            cent = new_cent
        cent_np = np.ascontiguousarray(cent, dtype=np.float32)

    return cent_np


def fit_and_encode_pq4d_c16(
    d_centered_rot: np.ndarray,
    *,
    iters: int = 12,
    sample_blocks: int = 65536,
    seed: int = DEFAULT_FWHT_SEED + 1,
    use_metal: bool | Literal["auto"] | None = "auto",
    return_scale_bias: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit shared 4D codebook `Q[16, 4]` float32 and encode `(N, D)` -> `(codebook, packed_u32[, scale_bias_f16])`.

    Returns `(codebook_f32 [16, 4], packed_u32 [N, D // 32])` by default, or a 3-tuple appending
    unbiased RaBitQ per-vector `scale_bias_f16 [N, 2]` (`(s_unb = ||x||^2 / <x, d_hat>, -0.5 * ||x||^2)`)
    when `return_scale_bias=True`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    g = dim // 4
    n_words = dim // 32
    n_centroids = 16
    if n_vecs == 0:
        empty_cb = np.zeros((n_centroids, 4), dtype=np.float32)
        empty_codes = np.empty((0, n_words), dtype=np.uint32)
        if return_scale_bias:
            return empty_cb, empty_codes, np.empty((0, 2), dtype=np.float16)
        return empty_cb, empty_codes

    total_blocks = n_vecs * g
    blocks_all = arr.reshape(total_blocks, 4)
    rng = np.random.default_rng(int(seed))

    if total_blocks >= n_centroids:
        n_samp = min(total_blocks, max(int(sample_blocks), n_centroids * 64))
        samp_idx = rng.choice(total_blocks, size=n_samp, replace=False)
        samp_np = np.ascontiguousarray(blocks_all[samp_idx], dtype=np.float32)
    else:
        n_samp = total_blocks
        samp_np = np.ascontiguousarray(blocks_all, dtype=np.float32)

    mx = _resolve_use_metal(use_metal)
    cent_np = _train_pq4d_centroids(samp_np, rng, iters, mx if n_vecs >= 256 else None)
    enc = encode_pq4d_c16_with_codebook(
        arr,
        cent_np,
        mu_f32=None,
        normalize=False,
        apply_fwht=False,
        return_scale_bias=return_scale_bias,
        use_metal=use_metal,
    )
    if return_scale_bias:
        packed_out, sb_out = enc  # type: ignore[misc]
        return cent_np, packed_out, sb_out
    return cent_np, enc  # type: ignore[return-value]


def pq4d_c16_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codebook_f32: np.ndarray,
    codes_packed_u32: np.ndarray,
    scale_bias_f16: np.ndarray | None = None,
) -> np.ndarray:
    """Exact NumPy CPU scorer for `pq4d_c16` (`[Q, N]` float32).

    When `scale_bias_f16` (`[N, 2]`, `(s_unb, -0.5 * ||d_c||^2)`) is provided, uses the unbiased
    RaBitQ per-vector rescaling path (`q_const + bias_d + scale_d * <q_rot, d_hat>`, `0` extra
    inner-loop ops). When `scale_bias_f16 is None`, preserves exact legacy `.vpack v3` scoring.
    """
    q_n, dim = int(q_c_rot.shape[0]), int(q_c_rot.shape[1])
    n_docs = int(codes_packed_u32.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)

    # Chunked BLAS SGEMM (`q_rot @ d_hat.T`) beats Python LUT gather by 1.3x-12.8x for Q >= 3
    # (batched retrieval & MaxSim) while bounding temporary dequant working memory to <= 16 MiB.
    if q_n >= 3:
        q_f32 = np.ascontiguousarray(q_c_rot, dtype=np.float32)
        qc_f32 = np.asarray(q_const, dtype=np.float32)[:, None]
        cb_f32 = np.ascontiguousarray(codebook_f32, dtype=np.float32)
        c_half_n2 = (
            None
            if scale_bias_f16 is not None
            else (np.float32(0.5) * np.sum(cb_f32 * cb_f32, axis=-1))
        )
        chunk_docs = max(256, min(n_docs, (16 << 20) // max(dim * 4, 1)))
        scores = np.empty((q_n, n_docs), dtype=np.float32)
        for st in range(0, n_docs, chunk_docs):
            ed = min(st + chunk_docs, n_docs)
            codes_u8 = unpack_nibbles_u32(codes_packed_u32[st:ed])
            d_hat = cb_f32[codes_u8].reshape(ed - st, dim)
            dots = q_f32 @ d_hat.T
            if scale_bias_f16 is not None:
                scales = scale_bias_f16[st:ed, 0].astype(np.float32)[None, :]
                biases_1d = scale_bias_f16[st:ed, 1].astype(np.float32)
                blk = qc_f32 + biases_1d[None, :] + dots * scales
                zero_m = biases_1d > np.float32(0.0)
                if np.any(zero_m):
                    q_bad = (~np.all(np.isfinite(q_f32), axis=-1)) | np.isnan(qc_f32[:, 0])
                    blk[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
                scores[:, st:ed] = blk
            else:
                assert c_half_n2 is not None
                bias_leg = -np.sum(c_half_n2[codes_u8], axis=-1, dtype=np.float32)[None, :]
                scores[:, st:ed] = qc_f32 + bias_leg + dots
        return scores

    g = dim // 4
    codes_u8 = unpack_nibbles_u32(codes_packed_u32)
    g_ar = np.arange(g)[None, :]
    scores = np.empty((q_n, n_docs), dtype=np.float32)
    if scale_bias_f16 is not None:
        t_lut = np.einsum("qgd,cd->qgc", q_c_rot.reshape(q_n, g, 4), codebook_f32).astype(np.float32)
        scales = scale_bias_f16[:, 0].astype(np.float32)
        biases = scale_bias_f16[:, 1].astype(np.float32)
        zero_m = biases > np.float32(0.0)
        has_zero = bool(np.any(zero_m))
        for qi in range(q_n):
            acc = np.sum(t_lut[qi, g_ar, codes_u8], axis=-1, dtype=np.float32)
            scores[qi] = np.float32(q_const[qi]) + biases + scales * acc
            if has_zero:
                q_bad = bool((not np.all(np.isfinite(q_c_rot[qi]))) or np.isnan(q_const[qi]))
                scores[qi, zero_m] = np.float32(np.nan) if q_bad else np.float32(0.0)
        return scores

    c_half_n2 = np.float32(0.5) * np.sum(codebook_f32 * codebook_f32, axis=-1)
    t_lut = (
        np.einsum("qgd,cd->qgc", q_c_rot.reshape(q_n, g, 4), codebook_f32)
        - c_half_n2[None, None, :]
    ).astype(np.float32)
    for qi in range(q_n):
        scores[qi] = np.float32(q_const[qi]) + np.sum(
            t_lut[qi, g_ar, codes_u8], axis=-1, dtype=np.float32
        )
    return scores


def _nibble_scan_layout(dim: int) -> tuple[int, int, int]:
    # C4 uses two packed words per 128 actual dimensions, PQ uses four.
    if dim <= 0 or dim % 64:
        raise ValueError("Nibble scan layout dimension must be a positive multiple of 64")
    words = dim // 32
    lanes = 8 if words % 8 == 0 else (4 if words % 4 == 0 else 2)
    return dim // 4, words, lanes


@lru_cache(maxsize=32)
def _build_pq4d_c16_dense_kernel(
    dim: int, batch_iters: int = 16, use_scale_bias: bool = False
) -> tuple[Any, int]:
    mx = _resolve_use_metal(True)
    assert mx is not None
    g, n_words, lanes = _nibble_scan_layout(dim)
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    t_elems = g * 16

    if t_elems * 4 <= 24576:
        lut_prep = f"""
    threadgroup float T_sh[T_ELEMS];
    for (uint idx = tid; idx < T_ELEMS; idx += 128u) {{
        T_sh[idx] = T[idx];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        lut_name = "T_sh"
    else:
        lut_prep = ""
        lut_name = "T"

    if use_scale_bias:
        write_score = """        if (lane_k == 0u) {
            const float sd = float(scale_bias[(size_t)n * 2u]);
            const float bd = float(scale_bias[(size_t)n * 2u + 1u]);
            scores[n] = (bd > 0.0f) ? ((isnan(q_c) || isnan(acc)) ? NAN : 0.0f) : fma(acc, sd, q_c + bd);
        }"""
        in_names = ["T", "q_const", "codes", "scale_bias"]
        k_suffix = "_sb"
    else:
        write_score = """        if (lane_k == 0u) {
            scores[n] = acc + q_c;
        }"""
        in_names = ["T", "q_const", "codes"]
        k_suffix = ""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr uint T_ELEMS = {t_elems}u;

    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;
{lut_prep}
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
            const uint g0 = wi * 8u;
            acc += {lut_name}[((g0 + 0u) << 4) + ( w        & 0xFu)];
            acc += {lut_name}[((g0 + 1u) << 4) + ((w >>  4) & 0xFu)];
            acc += {lut_name}[((g0 + 2u) << 4) + ((w >>  8) & 0xFu)];
            acc += {lut_name}[((g0 + 3u) << 4) + ((w >> 12) & 0xFu)];
            acc += {lut_name}[((g0 + 4u) << 4) + ((w >> 16) & 0xFu)];
            acc += {lut_name}[((g0 + 5u) << 4) + ((w >> 20) & 0xFu)];
            acc += {lut_name}[((g0 + 6u) << 4) + ((w >> 24) & 0xFu)];
            acc += {lut_name}[((g0 + 7u) << 4) + ((w >> 28) & 0xFu)];
        }}
        acc = subwarp_sum_f32<LANES>(acc);
{write_score}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_dense{k_suffix}_d{dim}_b{batch_iters}",
        input_names=in_names,
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def _pq4d_build_lut_mlx(q_g4: Any, codebook_f32: Any) -> Any:
    """Exact IEEE-754 FP32 4D dot product `[..., G, 4] x [16, 4]^T -> [..., G, 16]` (avoids Apple10 TF32 matmul drift)."""
    return (
        q_g4[..., 0:1] * codebook_f32[:, 0]
        + q_g4[..., 1:2] * codebook_f32[:, 1]
        + q_g4[..., 2:3] * codebook_f32[:, 2]
        + q_g4[..., 3:4] * codebook_f32[:, 3]
    )


def pq4d_c16_dense_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
    scale_bias_f16: Any | None = None,
) -> Any:
    """Metal `pq4d_c16` Dense scorer (TG SRAM LUT, zero inner-loop multiplies) -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_vecs = int(codes_packed_u32.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    g = dim // 4
    use_sb = scale_bias_f16 is not None
    t_lut = _pq4d_build_lut_mlx(q_c_rot.reshape(g, 4), codebook_f32)
    if not use_sb:
        t_lut = t_lut - cb_half_n2[None, :]
    kern, vecs_per_tg = _build_pq4d_c16_dense_kernel(dim, use_scale_bias=use_sb)
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    k_inputs = [t_lut, q_const.reshape(-1), codes_packed_u32]
    if use_sb:
        k_inputs.append(scale_bias_f16)
    (scores,) = kern(  # guard: allow-fp32
        inputs=k_inputs,
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=64)
def _build_pq4d_c16_dense_qtiled_kernel(
    dim: int,
    q_tile: int = 2,
    use_fp16_sram: bool = True,
    batch_iters: int = 16,
    use_scale_bias: bool = False,
) -> tuple[Any, int]:
    """2D Q-tiled `pq4d_c16` Dense Metal kernel with `<= 16 KiB` TG SRAM LUT (`fs-7v2y`, `fs-nwnd`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    g, n_words, lanes = _nibble_scan_layout(dim)
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    t_elems = g * 16

    sram_bytes = q_tile * t_elems * (2 if use_fp16_sram else 4)
    use_sram = sram_bytes <= 24576
    if use_sram:
        t_type = "half" if use_fp16_sram else "float"
        cast_load = "half(T_src[idx])" if use_fp16_sram else "T_src[idx]"
        lut_prep = f"""
    threadgroup {t_type} T_sh[Q_TILE * T_ELEMS];
    const uint tot_t = q_cnt * T_ELEMS;
    auto T_src = T + (size_t)q_base * T_ELEMS;
    for (uint idx = tid; idx < tot_t; idx += 128u) {{
        T_sh[idx] = {cast_load};
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        lut_expr = (
            (lambda q, off: f"float(T_sh[{q}u * T_ELEMS + ({off})])")
            if use_fp16_sram
            else (lambda q, off: f"T_sh[{q}u * T_ELEMS + ({off})]")
        )
    else:
        lut_prep = "    auto T_src = T + (size_t)q_base * T_ELEMS;"
        lut_expr = lambda q, off: f"T_src[{q}u * T_ELEMS + ({off})]"

    acc_decls = "\n".join(f"        float acc_{q} = 0.0f;" for q in range(q_tile))
    lut_body = "\n".join(
        f"""            if ({q}u < q_cnt) {{
                acc_{q} += {lut_expr(q, '((g0 + 0u) << 4) + n0')};
                acc_{q} += {lut_expr(q, '((g0 + 1u) << 4) + n1')};
                acc_{q} += {lut_expr(q, '((g0 + 2u) << 4) + n2')};
                acc_{q} += {lut_expr(q, '((g0 + 3u) << 4) + n3')};
                acc_{q} += {lut_expr(q, '((g0 + 4u) << 4) + n4')};
                acc_{q} += {lut_expr(q, '((g0 + 5u) << 4) + n5')};
                acc_{q} += {lut_expr(q, '((g0 + 6u) << 4) + n6')};
                acc_{q} += {lut_expr(q, '((g0 + 7u) << 4) + n7')};
            }}"""
        for q in range(q_tile)
    )
    if use_scale_bias:
        sb_load = """        const float sd = (lane_k == 0u) ? float(scale_bias[(size_t)n * 2u]) : 0.0f;
        const float bd = (lane_k == 0u) ? float(scale_bias[(size_t)n * 2u + 1u]) : 0.0f;"""
        red_body = "\n".join(
            f"""        acc_{q} = subwarp_sum_f32<LANES>(acc_{q});
        if (lane_k == 0u && {q}u < q_cnt) {{
            scores[(size_t)(q_base + {q}u) * N + n] = (bd > 0.0f) ? ((isnan(q_c[{q}]) || isnan(acc_{q})) ? NAN : 0.0f) : fma(acc_{q}, sd, q_c[{q}] + bd);
        }}"""
            for q in range(q_tile)
        )
        in_names = ["T", "q_const", "codes", "scale_bias"]
        k_suffix = "_sb"
    else:
        sb_load = ""
        red_body = "\n".join(
            f"""        acc_{q} = subwarp_sum_f32<LANES>(acc_{q});
        if (lane_k == 0u && {q}u < q_cnt) {{
            scores[(size_t)(q_base + {q}u) * N + n] = acc_{q} + q_c[{q}];
        }}"""
            for q in range(q_tile)
        )
        in_names = ["T", "q_const", "codes"]
        k_suffix = ""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr uint T_ELEMS = {t_elems}u;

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
{lut_prep}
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
        #pragma unroll(4)
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
            const uint g0 = wi * 8u;
            const uint n0 =  w        & 0xFu;
            const uint n1 = (w >>  4) & 0xFu;
            const uint n2 = (w >>  8) & 0xFu;
            const uint n3 = (w >> 12) & 0xFu;
            const uint n4 = (w >> 16) & 0xFu;
            const uint n5 = (w >> 20) & 0xFu;
            const uint n6 = (w >> 24) & 0xFu;
            const uint n7 = (w >> 28) & 0xFu;
{lut_body}
        }}
{sb_load}
{red_body}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_dense{k_suffix}_qt{q_tile}_f16s{int(use_fp16_sram)}_sr{int(use_sram)}_d{dim}_b{batch_iters}",
        input_names=in_names,
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def pq4d_c16_dense_batch_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
    scale_bias_f16: Any | None = None,
) -> Any:
    """Single-launch Q-tiled Metal `pq4d_c16` Dense scorer -> `[Q, N]` float32 (`fs-7v2y`, `fs-nwnd`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q = int(q_const.shape[0])
    n_vecs = int(codes_packed_u32.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1:
        return pq4d_c16_dense_score_metal(
            q_c_rot[0:1], q_const[0:1], codebook_f32, cb_half_n2, codes_packed_u32, scale_bias_f16
        )[None, :]
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    g = dim // 4
    use_sb = scale_bias_f16 is not None
    t_lut = _pq4d_build_lut_mlx(q_c_rot.reshape(n_q, g, 4), codebook_f32)
    if not use_sb:
        t_lut = t_lut - cb_half_n2[None, None, :]
    if dim <= 512:
        q_tile, use_fp16_sram = 4, True
    elif dim <= 1024:
        q_tile, use_fp16_sram = 2, True
    else:
        q_tile, use_fp16_sram = 4, False
    kern, vecs_per_tg = _build_pq4d_c16_dense_qtiled_kernel(
        dim, q_tile=q_tile, use_fp16_sram=use_fp16_sram, use_scale_bias=use_sb
    )
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + q_tile - 1) // q_tile
    k_inputs = [mx.contiguous(t_lut), mx.contiguous(q_const), codes_packed_u32]
    if use_sb:
        k_inputs.append(scale_bias_f16)
    (scores,) = kern(  # guard: allow-fp32
        inputs=k_inputs,
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_tg_y, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=32)
def _build_pq4d_c16_maxsim_lut_kernel(dim: int, subtract_cb_half_n2: bool = False, *, q_tile: int = 16) -> Any:
    """Exact IEEE-754 FP32 `[B_q, G, 16, q_tile]` LUT builder for `pq4d_c16` MaxSim.

    Computes the 4-term FMA dot product in FP32 (avoiding Apple10 NAX TF32 matmul truncation)
    and outputs `[B_q, G, 16, q_tile]` (`<= 256 KiB` per query at `D=1024`) so each query LUT stays hot in cache.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    if q_tile not in (8, 16):
        raise ValueError("PQ4D MaxSim LUT width must be 8 or 16")
    g = d // 4
    if subtract_cb_half_n2:
        cbh_decl = """    threadgroup float cbh_sh[16];
    if (tid < 16u) cbh_sh[tid] = cb_half_n2[tid];"""
        cbh_sub = " - cbh_sh[c]"
        in_names = ["q_pad", "codebook", "cb_half_n2"]
        k_suffix = "_sub"
    else:
        cbh_decl = ""
        cbh_sub = ""
        in_names = ["q_pad", "codebook"]
        k_suffix = ""

    src = f"""
    constexpr uint G = {g}u;
    constexpr uint QT = {q_tile}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint qy = threadgroup_position_in_grid.y;
    threadgroup float cb_sh[64];
    if (tid < 64u) cb_sh[tid] = codebook[tid];
{cbh_decl}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint idx = thread_position_in_grid.x;
    const uint total = G * QT;
    if (idx >= total) return;

    const uint q = idx % QT;
    const uint gi = idx / QT;
    const size_t qb = ((size_t)qy * QT + (size_t)q) * (G * 4u) + gi * 4u;
    const float q0 = q_pad[qb + 0u];
    const float q1 = q_pad[qb + 1u];
    const float q2 = q_pad[qb + 2u];
    const float q3 = q_pad[qb + 3u];
    const size_t dst = ((size_t)qy * G + (size_t)gi) * (16u * QT) + q;
    #pragma unroll(16)
    for (uint c = 0u; c < 16u; ++c) {{
        const uint cb = c * 4u;
        T_t[dst + (c * QT)] = fma(q0, cb_sh[cb + 0u],
                              fma(q1, cb_sh[cb + 1u],
                              fma(q2, cb_sh[cb + 2u],
                                  q3 * cb_sh[cb + 3u]))){cbh_sub};
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_maxsim_lut{q_tile}{k_suffix}_d{d}",
        input_names=in_names,
        output_names=["T_t"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=32)
def _build_pq4d_c16_maxsim_q8_kernel(dim: int, use_scale_bias: bool, agg_max: bool) -> Any:
    """One SIMD group scores four document tokens against eight query tokens at a time."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    if d > 1024:
        raise ValueError(f"Metal pq4d_c16 MaxSim supports dim <= 1024, got {d}")
    inputs = ["T_t", "q_const", "codes", "doc_offsets", "q_toks_param"]
    scale = ""
    if use_scale_bias:
        inputs.append("scale_bias")
        scale = """
            const float bias = float(scale_bias[(size_t)j * 2u + 1u]);
            acc = bias > 0.0f ? (isnan(acc) ? acc : -qc)
                              : fma(acc, float(scale_bias[(size_t)j * 2u]), bias);
        """
    neutral = "-INFINITY" if agg_max else "0.0f"
    combine = "(isnan(v) || isnan(peer)) ? NAN : max(v, peer)" if agg_max else "v + peer"
    src = f"""
        constexpr uint WORDS = {d // 32}u;
        const uint lane = thread_index_in_simdgroup;
        const uint doc = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint batch = threadgroup_position_in_grid.y;
        const uint n_docs = uint(doc_offsets_shape[0]) - 1u;
        if (doc >= n_docs) return;
        const int start = doc_offsets[doc], end = doc_offsets[doc + 1u];
        const size_t out = (size_t)batch * n_docs + doc;
        if (start == end) {{
            if (lane == 0u) doc_scores[out] = -1e30f;
            return;
        }}
        const uint token = lane & 7u;
        const float qc = q_const[(size_t)batch * 8u + token];
        auto lut = T_t + (size_t)batch * WORDS * 1024u + token;
        float best = -1e30f;
        for (int j = start + int(lane >> 3); j < end; j += 4) {{
            float acc = 0.0f;
            for (uint wi = 0; wi < WORDS; ++wi) {{
                uint w = codes[(size_t)j * WORDS + wi];
                auto t = lut + wi * 1024u;
                acc += (t[  0u + ( w        & 15u) * 8u] + t[128u + ((w >>  4) & 15u) * 8u])
                     + (t[256u + ((w >>  8) & 15u) * 8u] + t[384u + ((w >> 12) & 15u) * 8u])
                     + (t[512u + ((w >> 16) & 15u) * 8u] + t[640u + ((w >> 20) & 15u) * 8u])
                     + (t[768u + ((w >> 24) & 15u) * 8u] + t[896u + ((w >> 28) & 15u) * 8u]);
            }}
            {scale}
            best = (isnan(acc) || acc > best) ? acc : best;
        }}
        #pragma unroll
        for (ushort off = 16u; off >= 8u; off >>= 1) {{
            float peer = simd_shuffle_xor(best, off);
            best = (isnan(best) || isnan(peer)) ? NAN : max(best, peer);
        }}
        float v = token < q_toks_param[0] ? best + qc : {neutral};
        #pragma unroll
        for (ushort off = 4u; off >= 1u; off >>= 1) {{
            float peer = simd_shuffle_xor(v, off);
            v = {combine};
        }}
        if (lane == 0u) doc_scores[out] = v;
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_maxsim_q8_sb{int(use_scale_bias)}_max{int(agg_max)}_d{d}",
        input_names=inputs,
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=64)
def _build_pq4d_c16_maxsim_kernel(dim: int, use_scale_bias: bool = False, agg_max: bool = False) -> Any:
    """Cache-tiled `Q_CHUNK=16`, 2-token/simdgroup FP32-LUT `pq4d_c16` MaxSim kernel (supports 2D `grid.y = B_q`).

    Uses a `[B_q, G, 16, 16]` FP32 LUT (`<= 256 KiB` per query at `D=1024`) and per-simdgroup
    `codes_sh[4][16][N_WORDS]` (`<= 8 KiB` TG SRAM) with zero cross-simdgroup barriers, keeping every
    16-token doc tile resident in L1/mid-level cache while preserving exact IEEE-754 FP32 parity across all `Q >= 1`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    g = d // 4
    n_words = d // 32
    if n_words > 32:
        raise ValueError(f"Metal pq4d_c16 MaxSim supports dim <= 1024, got {d}")

    k_half = 8  # J_TILE = 16 tokens split 8/8 across the two 16-lane halves of a simdgroup
    acc_inits = " ".join(f"float acc{k} = 0.0f;" for k in range(k_half))
    tile_body_lines: list[str] = []
    for k in range(k_half):
        tile_body_lines.append(
            f"""            {{
                const uint w = codes_sh[sg][{k * 2}u + h_id][wi];
                acc{k} += (t_w[   0u + (( w        & 0xFu) << 4)] + t_w[ 256u + (((w >>  4) & 0xFu) << 4)])
                        + (t_w[ 512u + (((w >>  8) & 0xFu) << 4)] + t_w[ 768u + (((w >> 12) & 0xFu) << 4)])
                        + (t_w[1024u + (((w >> 16) & 0xFu) << 4)] + t_w[1280u + (((w >> 20) & 0xFu) << 4)])
                        + (t_w[1536u + (((w >> 24) & 0xFu) << 4)] + t_w[1792u + (((w >> 28) & 0xFu) << 4)]);
            }}"""
        )
    tile_body = "\n".join(tile_body_lines)

    if use_scale_bias:
        upd_tile = "\n".join(
            f"""        {{
            const int jj = j + {k * 2} + (int)h_id;
            const float bd = float(scale_bias[(size_t)jj * 2u + 1u]);
            const float sc = (bd > 0.0f) ? (isnan(acc{k}) ? acc{k} : -q_c) : fma(acc{k}, float(scale_bias[(size_t)jj * 2u]), bd);
            max_i = (isnan(sc) || sc > max_i) ? sc : max_i;
        }}"""
            for k in range(k_half)
        )
        upd_pair = """        {
            const int jj = j + (int)h_id;
            const float bd = float(scale_bias[(size_t)jj * 2u + 1u]);
            const float sc = (bd > 0.0f) ? (isnan(acc) ? acc : -q_c) : fma(acc, float(scale_bias[(size_t)jj * 2u]), bd);
            max_i = (isnan(sc) || sc > max_i) ? sc : max_i;
        }"""
        upd_odd = """            const float bd = float(scale_bias[(size_t)j * 2u + 1u]);
            const float sc = (bd > 0.0f) ? (isnan(acc) ? acc : -q_c) : fma(acc, float(scale_bias[(size_t)j * 2u]), bd);
            max_i = (isnan(sc) || sc > max_i) ? sc : max_i;"""
        in_names = ["T_t", "q_const", "codes", "doc_offsets", "q_toks_param", "scale_bias"]
        k_suffix = "_sb"
    else:
        upd_tile = "\n".join(f"        max_i = (isnan(acc{k}) || acc{k} > max_i) ? acc{k} : max_i;" for k in range(k_half))
        upd_pair = "        max_i = (isnan(acc) || acc > max_i) ? acc : max_i;"
        upd_odd = "            max_i = (isnan(acc) || acc > max_i) ? acc : max_i;"
        in_names = ["T_t", "q_const", "codes", "doc_offsets", "q_toks_param"]
        k_suffix = ""

    if agg_max:
        reduce_tail = """
    const float other_half = simd_shuffle_xor(max_i, ushort(16));
    max_i = (isnan(max_i) || isnan(other_half)) ? NAN : max(max_i, other_half);
    float v = (ql < Q_TOKS) ? (max_i + q_c) : -INFINITY;
    #pragma unroll
    for (ushort off = 8u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(v, off);
        v = (isnan(v) || isnan(ov)) ? NAN : max(v, ov);
    }
    if (lane == 0u) doc_scores[(size_t)qy * N_DOCS + d] = v;"""
        k_suffix += "_max"
    else:
        reduce_tail = """
    const float other_half = simd_shuffle_xor(max_i, ushort(16));
    max_i = (isnan(max_i) || isnan(other_half)) ? NAN : max(max_i, other_half);
    float v = (ql < Q_TOKS) ? (max_i + q_c) : 0.0f;
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    if (lane == 0u) doc_scores[(size_t)qy * N_DOCS + d] = v;"""

    src = f"""
    constexpr uint G = {g}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint J_TILE = 16u;
    constexpr uint TG_SIMDS = 4u;

    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;
    const uint Q_TOKS = q_toks_param[0];
    const uint qy = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint h_id = lane >> 4;
    const uint ql = lane & 15u;
    const uint d = threadgroup_position_in_grid.x * TG_SIMDS + sg;
    if (d >= N_DOCS) return;

    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (lane == 0u) doc_scores[(size_t)qy * N_DOCS + d] = -1e30f;
        return;
    }}

    threadgroup uint codes_sh[TG_SIMDS][J_TILE][N_WORDS];
    const float q_c = q_const[(size_t)qy * 16u + ql];
    auto t_lane = T_t + (size_t)qy * (G * 256u) + ql;
    float max_i = -1e30f;

    int j = j0;
    for (; j + (int)J_TILE - 1 < j1; j += (int)J_TILE) {{
        for (uint k = 0u; k < J_TILE; ++k) {{
            if (lane < N_WORDS) codes_sh[sg][k][lane] = codes[(size_t)(j + (int)k) * N_WORDS + lane];
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {acc_inits}
        for (uint wi = 0u; wi < N_WORDS; ++wi) {{
            auto t_w = t_lane + (wi << 11);
{tile_body}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
{upd_tile}
    }}

    for (; j + 1 < j1; j += 2) {{
        if (lane < N_WORDS) {{
            codes_sh[sg][0u][lane] = codes[(size_t)j * N_WORDS + lane];
            codes_sh[sg][1u][lane] = codes[(size_t)(j + 1) * N_WORDS + lane];
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        for (uint wi = 0u; wi < N_WORDS; ++wi) {{
            const uint w = codes_sh[sg][h_id][wi];
            auto t_w = t_lane + (wi << 11);
            acc += (t_w[   0u + (( w        & 0xFu) << 4)] + t_w[ 256u + (((w >>  4) & 0xFu) << 4)])
                 + (t_w[ 512u + (((w >>  8) & 0xFu) << 4)] + t_w[ 768u + (((w >> 12) & 0xFu) << 4)])
                 + (t_w[1024u + (((w >> 16) & 0xFu) << 4)] + t_w[1280u + (((w >> 20) & 0xFu) << 4)])
                 + (t_w[1536u + (((w >> 24) & 0xFu) << 4)] + t_w[1792u + (((w >> 28) & 0xFu) << 4)]);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
{upd_pair}
    }}

    if (j < j1) {{
        if (lane < N_WORDS) codes_sh[sg][0u][lane] = codes[(size_t)j * N_WORDS + lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (h_id == 0u) {{
            float acc = 0.0f;
            for (uint wi = 0u; wi < N_WORDS; ++wi) {{
                const uint w = codes_sh[sg][0u][wi];
                auto t_w = t_lane + (wi << 11);
                acc += (t_w[   0u + (( w        & 0xFu) << 4)] + t_w[ 256u + (((w >>  4) & 0xFu) << 4)])
                     + (t_w[ 512u + (((w >>  8) & 0xFu) << 4)] + t_w[ 768u + (((w >> 12) & 0xFu) << 4)])
                     + (t_w[1024u + (((w >> 16) & 0xFu) << 4)] + t_w[1280u + (((w >> 20) & 0xFu) << 4)])
                     + (t_w[1536u + (((w >> 24) & 0xFu) << 4)] + t_w[1792u + (((w >> 28) & 0xFu) << 4)]);
            }}
{upd_odd}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
{reduce_tail}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_maxsim_q16{k_suffix}_d{d}",
        input_names=in_names,
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
