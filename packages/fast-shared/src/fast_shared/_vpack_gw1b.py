"""One-bit dense and MaxSim scoring for vpack."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from . import cpu_kernels as _cpu_kernels
from ._vpack_common import (
    _METAL_COMMON_HEADER,
    _resolve_use_metal,
    validate_v3_dim,
)
from .cpu_kernels import CpuBackendMode, gw1b_1bq_score_dense

_POPCOUNT_U8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


def quantize_query_4bit_planes_cpu(q_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack `[Q, D]` (or `[D]`) rotated query into 4 unsigned RaBitQ bitplanes `[Q, 4, D//32]` + `delta` `[Q]`.

    Uses the odd symmetric 4-bit grid `{-15, -13, ..., +13, +15}` via `k_idx in 0..15` (`2*k_idx - 15`)
    so the asymmetric inner product over existing `.vpack v3` `gw1b_fwht` 1-bit `d_bits` requires
    zero index rebuild, zero extra disk/DRAM bytes, and zero trigonometric calls (`fs-moi3`).
    """
    q = np.asarray(q_rot, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    n_q, d = int(q.shape[0]), validate_v3_dim(int(q.shape[1]))
    n_words = d // 32
    if n_q == 0:
        return np.empty((0, 4, n_words), dtype=np.uint32), np.empty((0,), dtype=np.float32)
    q_max = np.max(np.abs(q), axis=-1)
    delta = np.where(q_max >= np.float32(1e-12), q_max / np.float32(15.0), np.float32(0.0)).astype(np.float32)
    safe_delta = np.maximum(delta[:, None], np.float32(1e-12))
    k_idx = np.where(
        delta[:, None] > np.float32(0.0),
        np.clip(np.floor((q / safe_delta + np.float32(15.0)) * np.float32(0.5) + np.float32(0.5)), 0.0, 15.0),
        0.0,
    ).astype(np.uint8)
    planes = np.empty((n_q, 4, n_words), dtype=np.uint32)
    for bp in range(4):
        bits = k_idx & np.uint8(1 << bp)
        packed = np.packbits(bits, axis=-1, bitorder="little")
        planes[:, bp, :] = np.ascontiguousarray(packed).view("<u4")
    return np.ascontiguousarray(planes, dtype=np.uint32), np.ascontiguousarray(delta, dtype=np.float32)


def quantize_query_4bit_planes_mlx(q_rot: Any) -> tuple[Any, Any]:
    """MLX GPU counterpart of `quantize_query_4bit_planes_cpu` (`[Q, 4, D//32]` uint32, `[Q]` float32)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q = q_rot[None, :] if q_rot.ndim == 1 else q_rot
    n_q, d = int(q.shape[0]), validate_v3_dim(int(q.shape[1]))
    n_words = d // 32
    if n_q == 0:
        return (
            mx.zeros((0, 4, n_words), dtype=mx.uint32),
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
        )
    q_f = q.astype(mx.float32)  # guard: allow-fp32
    q_max = mx.max(mx.abs(q_f), axis=-1)
    delta = mx.where(q_max >= 1e-12, q_max / 15.0, 0.0).astype(mx.float32)  # guard: allow-fp32
    safe_delta = mx.maximum(delta[:, None], 1e-12)
    scaled = mx.floor((q_f / safe_delta + 15.0) * 0.5 + 0.5)
    k_idx = mx.where(delta[:, None] > 0.0, mx.clip(scaled, 0.0, 15.0), 0.0).astype(mx.uint32)
    k_blk = k_idx.reshape(n_q, n_words, 32)
    shifts = mx.arange(32, dtype=mx.uint32)
    one_u32 = mx.array(1, dtype=mx.uint32)
    planes = mx.stack(
        [mx.sum(((k_blk >> bp) & one_u32) << shifts, axis=-1) for bp in range(4)],
        axis=1,
    ).astype(mx.uint32)
    return mx.contiguous(planes), mx.contiguous(delta)


def gw1b_4bq_score_dense_cpu(
    q_planes_u32: np.ndarray,
    q_delta: np.ndarray,
    q_const: np.ndarray,
    d_bits: np.ndarray,
    d_norms_f16: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Zero-rebuild 4-bit RaBitQ asymmetric query CPU scorer over existing `gw1b_fwht` `d_bits` (`[Q, N]` float32)."""
    q_n = int(q_planes_u32.shape[0])
    n_docs = int(d_bits.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    d_valid = validate_v3_dim(dim)
    n_bytes = d_valid // 8
    scale_c = np.float32(math.sqrt(math.pi / 2.0) / math.sqrt(float(d_valid)))
    d_rn = d_norms_f16.astype(np.float32)
    half_rd2 = np.float32(0.5) * d_rn * d_rn
    bitwise_count = getattr(np, "bitwise_count", None)
    d_bytes = None if bitwise_count is not None else np.ascontiguousarray(d_bits).view(np.uint8).reshape(n_docs, n_bytes)

    scores = np.empty((q_n, n_docs), dtype=np.float32)
    for qi in range(q_n):
        acc = np.zeros((n_docs,), dtype=np.int32)
        for bp in range(4):
            if bitwise_count is not None:
                ham = np.sum(bitwise_count(np.bitwise_xor(d_bits, q_planes_u32[qi, bp : bp + 1])), axis=-1, dtype=np.int32)
            else:
                assert d_bytes is not None
                qb = np.ascontiguousarray(q_planes_u32[qi, bp]).view(np.uint8)
                ham = np.sum(_POPCOUNT_U8[np.bitwise_xor(d_bytes, qb[None, :])], axis=-1, dtype=np.int32)
            acc += (1 << bp) * (d_valid - 2 * ham)
        est_ip = (scale_c * np.float32(q_delta[qi])) * acc.astype(np.float32) * d_rn
        scores[qi] = np.float32(q_const[qi]) + est_ip - half_rd2
        if np.any(d_rn < np.float32(0.0)):
            q_bad = bool(np.isnan(q_const[qi]) or np.isnan(q_delta[qi]))
            scores[qi, d_rn < np.float32(0.0)] = np.float32(np.nan) if q_bad else np.float32(0.0)
    return scores


def gw1b_score_dense_cpu(
    q_bits: np.ndarray,
    q_norm: np.ndarray,
    q_const: np.ndarray,
    d_bits: np.ndarray,
    d_norms_f16: np.ndarray,
    dim: int,
    *,
    allow_bitset: np.ndarray | None = None,
    use_fastscan: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Multi-ISA C++17 SIMD (`gw1b_1bq`) / NumPy CPU scorer for `gw1b_fwht` (`[Q, N]` float32)."""
    q_n = int(q_bits.shape[0])
    n_docs = int(d_bits.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    if use_fastscan and dim > 0 and (dim % 32) == 0:
        return gw1b_1bq_score_dense(
            q_bits,
            q_norm,
            q_const,
            d_bits,
            d_norms_f16,
            dim,
            allow_bitset=allow_bitset,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
    n_bytes = dim // 8
    d_rn = d_norms_f16.astype(np.float32)
    half_rd2 = np.float32(0.5) * d_rn * d_rn
    pi_over_d = np.float32(math.pi / float(dim))
    bitwise_count = getattr(np, "bitwise_count", None)
    zero_m = d_rn < np.float32(0.0)
    has_zero = bool(np.any(zero_m))

    scores = np.empty((q_n, n_docs), dtype=np.float32)
    for qi in range(q_n):
        xor_words = np.bitwise_xor(d_bits, q_bits[qi : qi + 1])
        if bitwise_count is not None:
            ham = np.sum(bitwise_count(xor_words), axis=-1, dtype=np.uint32)
        else:
            xor_bytes = np.ascontiguousarray(xor_words).view(np.uint8).reshape(n_docs, n_bytes)
            ham = np.sum(_POPCOUNT_U8[xor_bytes], axis=-1, dtype=np.uint32)
        cos_v = np.cos(ham.astype(np.float32) * pi_over_d)
        scores[qi] = np.float32(q_const[qi]) + np.float32(q_norm[qi]) * d_rn * cos_v - half_rd2
        if has_zero:
            q_bad = bool(np.isnan(q_const[qi]) or np.isnan(q_norm[qi]))
            scores[qi, zero_m] = np.float32(np.nan) if q_bad else np.float32(0.0)
    if allow_bitset is not None:
        allowed_mask = _cpu_kernels._unpack_allow_bitset_mask(allow_bitset, n_docs)
        if allowed_mask is not None:
            scores[:, ~allowed_mask] = np.float32(-1e30)
    return scores


@lru_cache(maxsize=16)
def _build_gw1b_4bq_dense_kernel(dim: int, batch_iters: int = 16) -> tuple[Any, int]:
    """Single-launch Metal 4-bit RaBitQ asymmetric query scorer over existing `gw1b_fwht` `d_bits` (`fs-moi3`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    n_words = d_valid // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    scale_c = math.sqrt(math.pi / 2.0) / math.sqrt(float(d_valid))

    src = f"""
    constexpr uint DIM = {d_valid}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SCALE_C = {scale_c:.10e}f;

    const uint N = (uint)d_norms_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    // 4 query bitplanes in threadgroup SRAM (512 B at D=1024; zero extra DRAM traffic on docs)
    threadgroup uint q_sh[4u * N_WORDS];
    for (uint i = tid; i < 4u * N_WORDS; i += 128u) {{
        q_sh[i] = q_planes[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_sc = q_delta[0] * SCALE_C;
    const float q_c = q_const[0];
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = d_bits + (size_t)n * N_WORDS;
        uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        #pragma unroll(4)
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
            h0 += popcount(q_sh[0u * N_WORDS + wi] ^ w);
            h1 += popcount(q_sh[1u * N_WORDS + wi] ^ w);
            h2 += popcount(q_sh[2u * N_WORDS + wi] ^ w);
            h3 += popcount(q_sh[3u * N_WORDS + wi] ^ w);
        }}
        h0 = subwarp_sum_u32<LANES>(h0);
        h1 = subwarp_sum_u32<LANES>(h1);
        h2 = subwarp_sum_u32<LANES>(h2);
        h3 = subwarp_sum_u32<LANES>(h3);
        if (lane_k == 0u) {{
            int acc = (int(DIM) - 2 * int(h0))
                    + 2 * (int(DIM) - 2 * int(h1))
                    + 4 * (int(DIM) - 2 * int(h2))
                    + 8 * (int(DIM) - 2 * int(h3));
            float rd = float(d_norms[n]);
            scores[n] = (rd < 0.0f) ? ((isnan(q_c) || isnan(q_sc)) ? NAN : 0.0f) : (q_c + fma(q_sc * rd, float(acc), -0.5f * rd * rd));
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_4bq_dense_d{d_valid}_b{batch_iters}",
        input_names=["q_planes", "q_delta", "q_const", "d_bits", "d_norms"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def gw1b_4bq_dense_score_metal(
    q_planes: Any,
    q_delta: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    dim: int,
) -> Any:
    """Metal zero-rebuild 4-bit RaBitQ `gw1b_fwht` Dense scorer -> `[N]` float32 (`fs-moi3`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_vecs = int(d_norms_f16.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    kern, vecs_per_tg = _build_gw1b_4bq_dense_kernel(dim)
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_planes.reshape(-1), q_delta.reshape(-1), q_const.reshape(-1), d_bits, d_norms_f16],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=32)
def _build_gw1b_4bq_dense_qtiled_kernel(dim: int, q_tile: int = 4, batch_iters: int = 16) -> tuple[Any, int]:
    """2D Q-tiled 4-bit RaBitQ Dense Metal kernel sharing each `d_bits` load across `q_tile` queries (`fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    if q_tile not in (4, 8):
        raise ValueError(f"q_tile must be 4 or 8, got {q_tile}")
    n_words = d_valid // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    scale_c = math.sqrt(math.pi / 2.0) / math.sqrt(float(d_valid))

    acc_decls = "\n".join(
        f"        uint h0_{q} = 0u, h1_{q} = 0u, h2_{q} = 0u, h3_{q} = 0u;" for q in range(q_tile)
    )
    acc_body = "\n".join(
        f"""            h0_{q} += popcount(q_sh[({q}u * 4u + 0u) * N_WORDS + wi] ^ w);
            h1_{q} += popcount(q_sh[({q}u * 4u + 1u) * N_WORDS + wi] ^ w);
            h2_{q} += popcount(q_sh[({q}u * 4u + 2u) * N_WORDS + wi] ^ w);
            h3_{q} += popcount(q_sh[({q}u * 4u + 3u) * N_WORDS + wi] ^ w);"""
        for q in range(q_tile)
    )
    red_body = "\n".join(
        f"""        h0_{q} = subwarp_sum_u32<LANES>(h0_{q});
        h1_{q} = subwarp_sum_u32<LANES>(h1_{q});
        h2_{q} = subwarp_sum_u32<LANES>(h2_{q});
        h3_{q} = subwarp_sum_u32<LANES>(h3_{q});
        if (lane_k == 0u && {q}u < q_cnt) {{
            int acc = (int(DIM) - 2 * int(h0_{q}))
                    + 2 * (int(DIM) - 2 * int(h1_{q}))
                    + 4 * (int(DIM) - 2 * int(h2_{q}))
                    + 8 * (int(DIM) - 2 * int(h3_{q}));
            scores[(size_t)(q_base + {q}u) * N + n] = (rd < 0.0f) ? ((isnan(q_c[{q}]) || isnan(q_sc[{q}])) ? NAN : 0.0f) : (q_c[{q}] + fma(q_sc[{q}] * rd, float(acc), half_rd2));
        }}"""
        for q in range(q_tile)
    )

    src = f"""
    constexpr uint DIM = {d_valid}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SCALE_C = {scale_c:.10e}f;

    const uint Q_TOT = (uint)q_delta_shape[0];
    const uint N = (uint)d_norms_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    const uint q_base = threadgroup_position_in_grid.y * Q_TILE;
    if (q_base >= Q_TOT) return;
    const uint q_cnt = min(Q_TILE, Q_TOT - q_base);

    threadgroup uint q_sh[Q_TILE * 4u * N_WORDS];
    const uint total_qw = q_cnt * 4u * N_WORDS;
    auto qp_src = q_planes + (size_t)q_base * (4u * N_WORDS);
    for (uint i = tid; i < total_qw; i += 128u) {{
        q_sh[i] = qp_src[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_sc[Q_TILE];
    float q_c[Q_TILE];
    #pragma unroll
    for (uint qt = 0u; qt < Q_TILE; ++qt) {{
        if (qt < q_cnt) {{
            q_sc[qt] = q_delta[q_base + qt] * SCALE_C;
            q_c[qt]  = q_const[q_base + qt];
        }} else {{
            q_sc[qt] = 0.0f;
            q_c[qt]  = 0.0f;
        }}
    }}

    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);
    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = d_bits + (size_t)n * N_WORDS;
{acc_decls}
        #pragma unroll(4)
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
{acc_body}
        }}
        const float rd = float(d_norms[n]);
        const float half_rd2 = -0.5f * rd * rd;
{red_body}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_4bq_dense_qt{q_tile}_d{d_valid}_b{batch_iters}",
        input_names=["q_planes", "q_delta", "q_const", "d_bits", "d_norms"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def gw1b_4bq_dense_batch_score_metal(
    q_planes: Any,
    q_delta: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    dim: int,
    *,
    q_tile: int = 4,
) -> Any:
    """Single-launch Q-tiled Metal 4-bit RaBitQ `gw1b_fwht` Dense scorer -> `[Q, N]` float32 (`fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q = int(q_delta.shape[0])
    n_vecs = int(d_norms_f16.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1:
        return gw1b_4bq_dense_score_metal(
            q_planes[0:1], q_delta[0:1], q_const[0:1], d_bits, d_norms_f16, dim
        )[None, :]
    kern, vecs_per_tg = _build_gw1b_4bq_dense_qtiled_kernel(dim, q_tile=q_tile)
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + q_tile - 1) // q_tile
    (scores,) = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_planes),
            mx.contiguous(q_delta),
            mx.contiguous(q_const),
            d_bits,
            d_norms_f16,
        ],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_tg_y, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=16)
def _build_gw1b_dense_kernel(dim: int, batch_iters: int = 16) -> tuple[Any, int]:
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_words = validate_v3_dim(dim) // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    pi_over_d = math.pi / float(dim)

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float PI_OVER_D = {pi_over_d:.10f}f;

    const uint N = (uint)d_norms_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    threadgroup uint q_sh[N_WORDS];
    if (tid < N_WORDS) q_sh[tid] = q_bits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_rn = q_norm[0];
    const float q_c = q_const[0];
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = d_bits + (size_t)n * N_WORDS;
        uint h = 0u;
        #pragma unroll
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            h += popcount(q_sh[wi] ^ row[wi]);
        }}
        h = subwarp_sum_u32<LANES>(h);
        if (lane_k == 0u) {{
            float rd = float(d_norms[n]);
            float cos_v = metal::fast::cos(float(h) * PI_OVER_D);
            scores[n] = (rd < 0.0f) ? ((isnan(q_c) || isnan(q_rn)) ? NAN : 0.0f) : (q_c + fma(q_rn * rd, cos_v, -0.5f * rd * rd));
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_dense_d{dim}_b{batch_iters}",
        input_names=["q_bits", "q_norm", "q_const", "d_bits", "d_norms"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def gw1b_dense_score_metal(
    q_bits: Any,
    q_norm: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    dim: int,
) -> Any:
    """Metal `gw1b_fwht` Dense scorer -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_vecs = int(d_norms_f16.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    kern, vecs_per_tg = _build_gw1b_dense_kernel(dim)
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_bits.reshape(-1), q_norm.reshape(-1), q_const.reshape(-1), d_bits, d_norms_f16],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=32)
def _build_gw1b_dense_qtiled_kernel(dim: int, q_tile: int = 8, batch_iters: int = 16) -> tuple[Any, int]:
    """2D Q-tiled 1-bit `gw1b_fwht` Dense Metal kernel sharing each `d_bits` load across `q_tile` queries (`fs-7v2y`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    if q_tile not in (4, 8):
        raise ValueError(f"q_tile must be 4 or 8, got {q_tile}")
    n_words = d_valid // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = 4 * vecs_per_sg
    pi_over_d = math.pi / float(d_valid)

    acc_decls = "\n".join(f"        uint h_{q} = 0u;" for q in range(q_tile))
    acc_body = "\n".join(
        f"            h_{q} += popcount(q_sh[{q}u * N_WORDS + wi] ^ w);" for q in range(q_tile)
    )
    red_body = "\n".join(
        f"""        h_{q} = subwarp_sum_u32<LANES>(h_{q});
        if (lane_k == 0u && {q}u < q_cnt) {{
            scores[(size_t)(q_base + {q}u) * N + n] = (rd < 0.0f) ? ((isnan(q_c[{q}]) || isnan(q_rn[{q}])) ? NAN : 0.0f) : (q_c[{q}] + fma(q_rn[{q}] * rd, metal::fast::cos(float(h_{q}) * PI_OVER_D), half_rd2));
        }}"""
        for q in range(q_tile)
    )

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float PI_OVER_D = {pi_over_d:.10f}f;

    const uint Q_TOT = (uint)q_norm_shape[0];
    const uint N = (uint)d_norms_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    const uint q_base = threadgroup_position_in_grid.y * Q_TILE;
    if (q_base >= Q_TOT) return;
    const uint q_cnt = min(Q_TILE, Q_TOT - q_base);

    threadgroup uint q_sh[Q_TILE * N_WORDS];
    const uint total_qw = q_cnt * N_WORDS;
    auto qb_src = q_bits + (size_t)q_base * N_WORDS;
    for (uint i = tid; i < total_qw; i += 128u) {{
        q_sh[i] = qb_src[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_rn[Q_TILE];
    float q_c[Q_TILE];
    #pragma unroll
    for (uint qt = 0u; qt < Q_TILE; ++qt) {{
        if (qt < q_cnt) {{
            q_rn[qt] = q_norm[q_base + qt];
            q_c[qt]  = q_const[q_base + qt];
        }} else {{
            q_rn[qt] = 0.0f;
            q_c[qt]  = 0.0f;
        }}
    }}

    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);
    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = d_bits + (size_t)n * N_WORDS;
{acc_decls}
        #pragma unroll(4)
        for (uint it = 0u; it < ITERS_K; ++it) {{
            const uint wi = lane_k + it * LANES;
            const uint w = row[wi];
{acc_body}
        }}
        const float rd = float(d_norms[n]);
        const float half_rd2 = -0.5f * rd * rd;
{red_body}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_1bq_dense_qt{q_tile}_d{d_valid}_b{batch_iters}",
        input_names=["q_bits", "q_norm", "q_const", "d_bits", "d_norms"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def gw1b_dense_batch_score_metal(
    q_bits: Any,
    q_norm: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    dim: int,
    *,
    q_tile: int = 8,
) -> Any:
    """Single-launch Q-tiled Metal 1-bit `gw1b_fwht` Dense scorer -> `[Q, N]` float32 (`fs-7v2y`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q = int(q_norm.shape[0])
    n_vecs = int(d_norms_f16.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1:
        return gw1b_dense_score_metal(
            q_bits[0:1], q_norm[0:1], q_const[0:1], d_bits, d_norms_f16, dim
        )[None, :]
    kern, vecs_per_tg = _build_gw1b_dense_qtiled_kernel(dim, q_tile=q_tile)
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + q_tile - 1) // q_tile
    (scores,) = kern(  # guard: allow-fp32
        inputs=[mx.contiguous(q_bits), mx.contiguous(q_norm), mx.contiguous(q_const), d_bits, d_norms_f16],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_tg_y, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


@lru_cache(maxsize=32)
def _build_gw1b_maxsim_kernel(dim: int, agg_max: bool = False) -> Any:
    """Zero-cliff register-resident `uint4` broadcast GW 1-bit MaxSim kernel (0 B TG SRAM)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_words = d // 32
    n_u4 = d // 128
    pi_over_d = math.pi / float(d)

    if n_u4 <= 8:
        q_prep = """
    auto q_row = q_bits + (size_t)lane * N_WORDS;
    uint4 q_reg[N_U4];
    #pragma unroll
    for (uint w4 = 0u; w4 < N_U4; ++w4) {
        const uint b = w4 * 4u;
        q_reg[w4] = uint4(q_row[b + 0u], q_row[b + 1u], q_row[b + 2u], q_row[b + 3u]);
    }"""
        inner_loop = """
        #pragma unroll
        for (uint w4 = 0u; w4 < N_U4; ++w4) {
            const uint b = w4 * 4u;
            const uint4 dv = uint4(d_row[b + 0u], d_row[b + 1u], d_row[b + 2u], d_row[b + 3u]);
            const uint4 xv = q_reg[w4] ^ dv;
            h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
        }"""
    else:
        q_prep = """
    auto q_row = q_bits + (size_t)lane * N_WORDS;"""
        inner_loop = """
        #pragma unroll(4)
        for (uint w4 = 0u; w4 < N_U4; ++w4) {
            const uint b = w4 * 4u;
            const uint4 qv = uint4(q_row[b + 0u], q_row[b + 1u], q_row[b + 2u], q_row[b + 3u]);
            const uint4 dv = uint4(d_row[b + 0u], d_row[b + 1u], d_row[b + 2u], d_row[b + 3u]);
            const uint4 xv = qv ^ dv;
            h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
        }"""

    if agg_max:
        reduce_tail = """
    float val_i = (lane < Q_TOKS) ? (max_i + q_c) : -INFINITY;
    #pragma unroll
    for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(val_i, off);
        val_i = (isnan(val_i) || isnan(ov)) ? NAN : max(val_i, ov);
    }
    if (lane == 0u) doc_scores[d] = val_i;"""
        k_suffix = "_max"
    else:
        reduce_tail = """
    const float final_i = (lane < Q_TOKS) ? (max_i + q_c) : 0.0f;
    const float total = simd_sum(final_i);
    if (lane == 0u) doc_scores[d] = total;"""
        k_suffix = ""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint N_U4 = {n_u4}u;
    constexpr float PI_OVER_D = {pi_over_d:.10f}f;

    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;
    const uint Q_TOKS = q_toks_param[0];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint d = threadgroup_position_in_grid.x * 4u + sg;
    if (d >= N_DOCS) return;

    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (lane == 0u) doc_scores[d] = -1e30f;
        return;
    }}
{q_prep}
    const float q_rn = q_norm[lane];
    const float q_c = q_const[lane];
    float max_i = -1e30f;

    for (int j = j0; j < j1; ++j) {{
        auto d_row = d_bits + (size_t)j * N_WORDS;
        uint h = 0u;
{inner_loop}
        const float rd = float(d_norms[j]);
        const float sc = (rd < 0.0f) ? (isnan(q_rn) ? q_rn : -q_c) : fma(q_rn * rd, metal::fast::cos(float(h) * PI_OVER_D), -0.5f * rd * rd);
        max_i = (isnan(sc) || sc > max_i) ? sc : max_i;
    }}
{reduce_tail}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_maxsim_u4{k_suffix}_d{d}",
        input_names=["q_bits", "q_norm", "q_const", "d_bits", "d_norms", "doc_offsets", "q_toks_param"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=32)
def _build_gw1b_maxsim_batch_kernel(dim: int, agg_max: bool = False) -> Any:
    """Multi-query batched GW 1-bit MaxSim kernel (4 queries/TG sharing `d_bits`/`d_norms` in TG SRAM)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_words = d // 32
    n_u4 = d // 128
    j_tile = 16 if n_words <= 32 else 8
    pi_over_d = math.pi / float(d)

    if n_u4 <= 8:
        q_prep = """
    auto q_row = q_bits + q_off * N_WORDS;
    uint4 q_reg[N_U4];
    #pragma unroll
    for (uint w4 = 0u; w4 < N_U4; ++w4) {
        const uint b = w4 * 4u;
        q_reg[w4] = uint4(q_row[b + 0u], q_row[b + 1u], q_row[b + 2u], q_row[b + 3u]);
    }"""
        inner_loop = """
                #pragma unroll
                for (uint w4 = 0u; w4 < N_U4; ++w4) {
                    const uint b = w4 * 4u;
                    const uint4 dv = uint4(d_sh[k][b + 0u], d_sh[k][b + 1u], d_sh[k][b + 2u], d_sh[k][b + 3u]);
                    const uint4 xv = q_reg[w4] ^ dv;
                    h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
                }"""
    else:
        q_prep = """
    auto q_row = q_bits + q_off * N_WORDS;"""
        inner_loop = """
                #pragma unroll(4)
                for (uint w4 = 0u; w4 < N_U4; ++w4) {
                    const uint b = w4 * 4u;
                    const uint4 qv = uint4(q_row[b + 0u], q_row[b + 1u], q_row[b + 2u], q_row[b + 3u]);
                    const uint4 dv = uint4(d_sh[k][b + 0u], d_sh[k][b + 1u], d_sh[k][b + 2u], d_sh[k][b + 3u]);
                    const uint4 xv = qv ^ dv;
                    h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
                }"""

    if agg_max:
        reduce_tail = """
    float val_i = (lane < Q_TOKS) ? (max_i + q_c) : -INFINITY;
    #pragma unroll
    for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(val_i, off);
        val_i = (isnan(val_i) || isnan(ov)) ? NAN : max(val_i, ov);
    }
    if (lane == 0u) doc_scores[(size_t)qi * N_DOCS + d] = val_i;"""
        k_suffix = "_max"
    else:
        reduce_tail = """
    const float final_i = (lane < Q_TOKS) ? (max_i + q_c) : 0.0f;
    const float total = simd_sum(final_i);
    if (lane == 0u) doc_scores[(size_t)qi * N_DOCS + d] = total;"""
        k_suffix = ""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint N_U4 = {n_u4}u;
    constexpr uint J_TILE = {j_tile}u;
    constexpr float PI_OVER_D = {pi_over_d:.10f}f;

    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;
    const uint N_Q = q_toks_param[1];
    const uint Q_TOKS = q_toks_param[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint d = threadgroup_position_in_grid.x;
    if (d >= N_DOCS) return;
    const uint qi = threadgroup_position_in_grid.y * 4u + sg;
    const bool q_active = (qi < N_Q);

    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (q_active && lane == 0u) doc_scores[(size_t)qi * N_DOCS + d] = -1e30f;
        return;
    }}

    const size_t q_off = q_active ? ((size_t)qi * 32u + lane) : 0u;
{q_prep}
    const float q_rn = q_norm[q_off];
    const float q_c = q_const[q_off];
    float max_i = -1e30f;

    threadgroup uint d_sh[J_TILE][N_WORDS];
    threadgroup float rd_sh[J_TILE];

    for (int j = j0; j < j1; j += (int)J_TILE) {{
        const uint tile_cnt = (uint)min((int)J_TILE, j1 - j);
        for (uint k = sg; k < tile_cnt; k += 4u) {{
            auto d_src = d_bits + (size_t)(j + (int)k) * N_WORDS;
            for (uint w = lane; w < N_WORDS; w += 32u) {{
                d_sh[k][w] = d_src[w];
            }}
        }}
        if (tid < tile_cnt) {{
            rd_sh[tid] = float(d_norms[j + (int)tid]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_active) {{
            for (uint k = 0u; k < tile_cnt; ++k) {{
                uint h = 0u;
{inner_loop}
                const float rd = rd_sh[k];
                const float sc = (rd < 0.0f) ? (isnan(q_rn) ? q_rn : -q_c) : fma(q_rn * rd, metal::fast::cos(float(h) * PI_OVER_D), -0.5f * rd * rd);
                max_i = (isnan(sc) || sc > max_i) ? sc : max_i;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (!q_active) return;
{reduce_tail}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_maxsim_batch_u4{k_suffix}_d{d}",
        input_names=["q_bits", "q_norm", "q_const", "d_bits", "d_norms", "doc_offsets", "q_toks_param"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
