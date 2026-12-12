"""Shared validation, FWHT rotation and Metal primitives for vpack codecs."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any, Literal, get_args

import numpy as np

VPackV3Codec = Literal["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4", "e8q_c4"]
VALID_VPACK_V3_CODECS: frozenset[str] = frozenset(get_args(VPackV3Codec))
DCNegAgg = Literal["sum", "mean", "max"]

DEFAULT_FWHT_SEED: int = 2026
_MAXSIM_METAL_SCRATCH_CAP_BYTES: int = 64 * 1024 * 1024  # 64 MiB hard cap (fs-pr2h H3 / fs-ux5e)
_MISSING_VIDX: int = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Lazy MLX / Metal Probe (Zero Top-Level MLX Import)
# ---------------------------------------------------------------------------


def _try_import_mlx() -> Any | None:
    try:
        import mlx.core as mx  # noqa: PLC0415

        return mx
    except (ImportError, OSError):
        return None


def _has_mlx() -> bool:
    """Return True iff `mlx.core` can be imported in the current runtime."""
    return _try_import_mlx() is not None


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def metal_available() -> bool:
    """Return True iff `mlx.core` is importable, its default device is GPU, and `FAST_SILICON_CPU_ONLY` is not enabled."""
    if _cpu_only_env():
        return False
    mx = _try_import_mlx()
    if mx is None:
        return False
    try:
        dev = mx.default_device()
        return getattr(dev, "type", None) == mx.DeviceType.gpu
    except Exception:
        return False


def _resolve_use_metal(use_metal: bool | Literal["auto"] | None) -> Any | None:
    if use_metal is False:
        return None
    if use_metal not in (None, True, "auto"):
        raise ValueError(f"use_metal must be True, False, 'auto', or None; got {use_metal!r}")
    if _cpu_only_env():
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but FAST_SILICON_CPU_ONLY=1 disables Metal")
        return None
    mx = _try_import_mlx()
    if mx is None:
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but `mlx.core` is not installed")
        return None
    try:
        is_gpu = getattr(mx.default_device(), "type", None) == mx.DeviceType.gpu
    except Exception:
        is_gpu = False
    if not is_gpu:
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but MLX default device is not Metal GPU")
        return None
    return mx


# ---------------------------------------------------------------------------
# Validation & Normalization Helpers
# ---------------------------------------------------------------------------


def validate_v3_dim(dim: int) -> int:
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
        raise ValueError(f"dim must be a positive multiple of 128, got {dim!r}")
    d = int(dim)
    if d <= 0 or d % 128 != 0:
        raise ValueError(f"vpack v3 codecs require dim > 0 divisible by 128, got {d}")
    return d


def l2_normalize_f32(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis in float32 (zero vectors remain zero)."""
    f32 = np.ascontiguousarray(vecs, dtype=np.float32)
    if f32.size == 0:
        return f32
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    return np.ascontiguousarray(
        np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0)),
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# 1. Exact 2-Pass Block-128 Randomized Orthogonal FWHT (`fwht128x2`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_fwht_signs(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    r1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,)).astype(np.float32)
    r2 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,)).astype(np.float32)
    r1.setflags(write=False)
    r2.setflags(write=False)
    return r1, r2


def make_fwht_signs(dim: int, seed: int = DEFAULT_FWHT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic `(r1, r2)` Rademacher +-1 float32 sign vectors of length `dim`."""
    d = validate_v3_dim(dim)
    r1, r2 = _cached_fwht_signs(d, int(seed))
    return r1.copy(), r2.copy()


@lru_cache(maxsize=1)
def _h128_unscaled_matrix_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = np.ascontiguousarray(h, dtype=np.float32)
    h.setflags(write=False)
    return h


@lru_cache(maxsize=1)
def _h128_matrix_np() -> np.ndarray:
    h = np.ascontiguousarray(
        _h128_unscaled_matrix_np() * np.float32(1.0 / math.sqrt(128.0)),
        dtype=np.float32,
    )
    h.setflags(write=False)
    return h


_FWHT_BUILD_ROWS = 16384
_FWHT_BLAS_BLOCKS = 65536


def _fwht128_np(x: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy orthonormal 128-point Hadamard transform along the last axis (`D % 128 == 0`)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for _fwht128_np, got shape {arr.shape}")
    validate_v3_dim(int(arr.shape[-1]))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    h_unscaled = _h128_unscaled_matrix_np()
    inv_sqrt_128 = np.float32(1.0 / math.sqrt(128.0))
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 128)
    n_blocks = int(flat.shape[0])
    # Bound temporary matmul chunk size for large batches while keeping BLAS SGEMM saturated.
    # Multiply by unscaled +-1 H_128 first and apply 1/sqrt(128) once after summation to avoid
    # accumulating 128 irrational scale rounding errors.
    chunk = _FWHT_BLAS_BLOCKS
    if n_blocks <= chunk:
        out = flat @ h_unscaled
        out *= inv_sqrt_128
        return np.ascontiguousarray(out, dtype=np.float32).reshape(orig_shape)
    out = np.empty_like(flat)
    for st in range(0, n_blocks, chunk):
        ed = min(st + chunk, n_blocks)
        blk = flat[st:ed] @ h_unscaled
        blk *= inv_sqrt_128
        out[st:ed] = blk
    return out.reshape(orig_shape)


def _h128_blocks_np(arr: np.ndarray) -> np.ndarray:
    return _fwht128_np(arr)


def fwht128x2(
    x: np.ndarray,
    r1: np.ndarray | None = None,
    r2: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal 2-pass block-128 randomized FWHT along the last axis (`D % 128 == 0`).

    Computes `U(x) = H_128 @ diag(r2) @ P_interleave @ H_128 @ diag(r1) @ x` with zero padding.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for fwht128x2, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]))
    if r1 is None or r2 is None:
        r1, r2 = _cached_fwht_signs(d, int(seed))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    n_blk = d // 128
    y = _h128_blocks_np(arr * r1)
    y = y.reshape(*orig_shape[:-1], n_blk, 128).swapaxes(-2, -1).reshape(orig_shape)
    return np.ascontiguousarray(_h128_blocks_np(y * r2), dtype=np.float32)


def fwht128x2_inverse(
    z: np.ndarray,
    r1: np.ndarray | None = None,
    r2: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal inverse `U^T(z)` of `fwht128x2` along the last axis."""
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for fwht128x2_inverse, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]))
    if r1 is None or r2 is None:
        r1, r2 = _cached_fwht_signs(d, int(seed))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    n_blk = d // 128
    y = _h128_blocks_np(arr) * r2
    y = y.reshape(*orig_shape[:-1], 128, n_blk).swapaxes(-2, -1).reshape(orig_shape)
    return np.ascontiguousarray(_h128_blocks_np(y) * r1, dtype=np.float32)


def fwht128x2_mlx(x: Any, r1: Any, r2: Any, *, chunk_rows: int = 16384) -> Any:
    """GPU 2-pass block-128 FWHT using MLX matmul with orthonormal `H_128`."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    orig_shape = x.shape
    d = validate_v3_dim(int(orig_shape[-1]))
    n_blk = d // 128
    x2 = x.reshape(-1, d).astype(mx.float32)  # guard: allow-fp32
    n_rows = int(x2.shape[0])
    if n_rows == 0:
        return mx.zeros(orig_shape, dtype=mx.float32)  # guard: allow-fp32

    h_mat = mx.array(_h128_matrix_np(), dtype=mx.float32)  # guard: allow-fp32
    out_chunks: list[Any] = []
    for st in range(0, n_rows, chunk_rows):
        ed = min(st + chunk_rows, n_rows)
        xc = x2[st:ed] * r1
        y = mx.matmul(xc.reshape(-1, n_blk, 128), h_mat)
        y = mx.swapaxes(y, -2, -1).reshape(-1, d) * r2
        z = mx.matmul(y.reshape(-1, n_blk, 128), h_mat).reshape(-1, d)
        mx.eval(z)  # guard: allow-eval
        out_chunks.append(z)
    out = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Codec Bit-Packing, Fitting, Encoding & CPU Reference Scorers
# ---------------------------------------------------------------------------


def pack_sign_bits_u32(x: np.ndarray) -> np.ndarray:
    """Pack `x >= 0` of shape `(..., D)` (`D % 32 == 0`) into `(..., D // 32)` uint32 words."""
    arr = np.asarray(x)
    d = int(arr.shape[-1])
    if d <= 0 or d % 32 != 0:
        raise ValueError(f"Last dim must be a positive multiple of 32, got {d}")
    n_words = d // 32
    if arr.size == 0:
        return np.empty((*arr.shape[:-1], n_words), dtype=np.uint32)
    packed = np.packbits(arr >= 0.0, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u4").astype(np.uint32, copy=False)


def unpack_sign_bits_u32(packed_u32: np.ndarray) -> np.ndarray:
    """Unpack `(..., W)` uint32 sign bits back to `(..., W * 32)` float32 in `{-1.0, +1.0}`."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    n_words = int(w.shape[-1])
    if w.size == 0:
        return np.empty((*w.shape[:-1], n_words * 32), dtype=np.float32)
    shifts = np.arange(32, dtype=np.uint32)
    bits = ((w[..., None] >> shifts) & np.uint32(1)).reshape(*w.shape[:-1], n_words * 32)
    return np.where(bits != 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)


def pack_sign_bits_u32_mlx(x: Any, *, chunk_rows: int = 32768) -> Any:
    """GPU sign-bit packer `(N, D)` -> `(N, D // 32)` uint32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n, d = int(x.shape[0]), int(x.shape[1])
    n_words = d // 32
    if n == 0:
        return mx.zeros((0, n_words), dtype=mx.uint32)
    shifts = mx.arange(32, dtype=mx.uint32)
    chunks: list[Any] = []
    for st in range(0, n, chunk_rows):
        ed = min(st + chunk_rows, n)
        b = (x[st:ed] >= 0.0).astype(mx.uint32).reshape(-1, n_words, 32)
        w = mx.sum(b << shifts, axis=-1).astype(mx.uint32)
        mx.eval(w)  # guard: allow-eval
        chunks.append(w)
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# 3. Parity-Verified Metal Kernels (Lazily Built When MLX GPU Is Active)
# ---------------------------------------------------------------------------

_METAL_COMMON_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <uint LANES>
inline float subwarp_sum_f32(float v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

template <uint LANES>
inline uint subwarp_sum_u32(uint v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

// Conway-Sloane (1982) 16-bit algebraic E_8 decode + shifted-integer dot (0 B codebook)
inline float dot_e8_16b(
    uint code,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float xsum,
    float shift0, float shift1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    uint u0 = (code      ) & 3u;
    uint u1 = (code >>  2) & 3u;
    uint u2 = (code >>  4) & 3u;
    uint u3 = (code >>  6) & 3u;
    uint u4 = (code >>  8) & 3u;
    uint u5 = (code >> 10) & 3u;
    uint u6 = (code >> 12) & 3u;
    uint u7 = (((code >> 14) & 1u) << 1) | p7;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float d = sh * xsum;
    d = fma(float(u0), x0, d);
    d = fma(float(u1), x1, d);
    d = fma(float(u2), x2, d);
    d = fma(float(u3), x3, d);
    d = fma(float(u4), x4, d);
    d = fma(float(u5), x5, d);
    d = fma(float(u6), x6, d);
    d = fma(float(u7), x7, d);
    return d;
}
"""


def _pad_q32_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 32:
        raise ValueError(f"Metal MaxSim chunk expects 1 <= Q_toks <= 32, got {q_toks}")
    if q_toks == 32:
        return arr, 32
    pad_shape = (32 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


def _pad_q16_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 16:
        raise ValueError(f"Metal MaxSim Q16 chunk expects 1 <= Q_toks <= 16, got {q_toks}")
    if q_toks == 16:
        return mx.contiguous(arr), 16
    pad_shape = (16 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


def _pad_q32_batch_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[1])
    if q_toks <= 0 or q_toks > 32:
        raise ValueError(f"Metal MaxSim Q32 batch chunk expects 1 <= Q_toks <= 32, got {q_toks}")
    if q_toks == 32:
        return mx.contiguous(arr), 32
    pad_shape = (int(arr.shape[0]), 32 - q_toks, *arr.shape[2:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=1), q_toks


def _pad_q16_batch_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    return _pad_query_batch_mx(mx, arr, 16)


def _pad_query_batch_mx(mx: Any, arr: Any, width: int) -> tuple[Any, int]:
    q_toks = int(arr.shape[1])
    if q_toks <= 0 or q_toks > width:
        raise ValueError(f"Metal MaxSim Q{width} batch chunk expects 1 <= Q_toks <= {width}, got {q_toks}")
    if q_toks == width:
        return mx.contiguous(arr), width
    pad_shape = (int(arr.shape[0]), width - q_toks, *arr.shape[2:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=1), q_toks
