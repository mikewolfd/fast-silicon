"""Production `.vpack v3` compressed-domain retrieval codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`).

Dependency-light (`numpy` + lazy `mlx`) implementation of compressed-domain Dense and
multi-vector `MaxSim` retrieval across Apple Silicon Metal GPU and portable NumPy CPU:

  1. Exact 2-pass block-128 randomized orthogonal FWHT (`fwht128x2`) for ANY `D % 128 == 0`
     (`384`, `512`, `768`, `1024`, ...), with zero zero-padding overhead.
  2. Two-sided Sabin-Gray DC-mean centering (`d' = d - mu`, `q' = q - mu`) via the exact
     unit-sphere identity:
         <q, d> = (1 - 0.5 * ||q - mu||^2) - 0.5 * ||d - mu||^2 + <q - mu, d - mu>
  3. Three backward-compatible `.vpack v3` codecs (`schemaVersion = "3"`, magic `RFVP0001`):
     - `gw1b_fwht`: `~15.7x` vs FP16, Goemans-Williamson 1-bit `XOR+popcount` + register-resident
       `uint4` broadcast `MaxSim` kernel (`0 B` TG SRAM, `metal::fast::cos`, zero `D=1024` cliff).
     - `pq4d_c16`: `~16.0x` vs FP16, Homomorphic 4D-PQ `C=16` (`256 B` shared codebook, TG SRAM
       L2-folded ADC LUT `T[G, 16]`, zero multiplies in inner loop, Dense + `MaxSim`).
     - `e8_2b`: `~7.9x` vs FP16, `0 B` codebook Conway-Sloane algebraic `E8-2.0b` pure-register
       lattice decode (`Dense` + `MaxSim`).
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Literal

import numpy as np

VPACK_MAGIC: bytes = b"RFVP0001"
VPACK_V2_SCHEMA_VERSION: str = "2"
VPACK_V3_SCHEMA_VERSION: str = "3"
VALID_VPACK_V3_CODECS: frozenset[str] = frozenset({"gw1b_fwht", "pq4d_c16", "e8_2b"})
VPackV3Codec = Literal["gw1b_fwht", "pq4d_c16", "e8_2b"]

DEFAULT_FWHT_SEED: int = 2026
DEFAULT_DENSE_RERANK_TOP_R: int = 100
DEFAULT_MAXSIM_RERANK_TOP_R: int = 32
E8_DIM: int = 8
_MISSING_VIDX: int = 0xFFFFFFFF

_POPCOUNT_U8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


# ---------------------------------------------------------------------------
# Lazy MLX / Metal Probe (Zero Top-Level MLX Import)
# ---------------------------------------------------------------------------


def _try_import_mlx() -> Any | None:
    try:
        import mlx.core as mx  # noqa: PLC0415

        return mx
    except ImportError:
        return None


def metal_available() -> bool:
    """Return True iff `mlx.core` is importable and its default device is GPU."""
    mx = _try_import_mlx()
    if mx is None:
        return False
    try:
        dev = mx.default_device()
        return getattr(dev, "type", None) == mx.DeviceType.gpu
    except Exception:
        return False


def _resolve_use_metal(use_metal: bool | None) -> Any | None:
    if use_metal is False:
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


def validate_v3_codec(codec: str) -> VPackV3Codec:
    if codec not in VALID_VPACK_V3_CODECS:
        raise ValueError(
            f"Unsupported vpack v3 codec {codec!r}; expected one of {sorted(VALID_VPACK_V3_CODECS)}"
        )
    return codec  # type: ignore[return-value]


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _align64(offset: int) -> int:
    rem = offset % 64
    return offset if rem == 0 else offset + (64 - rem)


def _mk_tmp_path(directory: Path, prefix: str, suffix: str = ".tmp") -> Path:
    fd, raw_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(directory))
    os.close(fd)
    return Path(raw_name)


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
def _h128_matrix_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = np.ascontiguousarray(h * np.float32(1.0 / math.sqrt(128.0)), dtype=np.float32)
    h.setflags(write=False)
    return h


def _h128_blocks_np(arr: np.ndarray) -> np.ndarray:
    orig_shape = arr.shape
    d = orig_shape[-1]
    n_blk = d // 128
    h = arr.reshape(-1, n_blk, 128).astype(np.float32, copy=True)
    step = 1
    while step < 128:
        h = h.reshape(-1, n_blk, 128 // (2 * step), 2, step)
        u = h[..., 0, :]
        v = h[..., 1, :]
        h = np.stack([u + v, u - v], axis=-2).reshape(-1, n_blk, 128)
        step *= 2
    return (h * np.float32(1.0 / math.sqrt(128.0))).reshape(orig_shape)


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
    bits = (arr >= 0.0).astype(np.uint32).reshape(*arr.shape[:-1], n_words, 32)
    shifts = np.arange(32, dtype=np.uint32)
    return np.ascontiguousarray(np.sum(bits << shifts, axis=-1, dtype=np.uint32), dtype=np.uint32)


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


def fit_and_encode_pq4d_c16(
    d_centered_rot: np.ndarray,
    *,
    iters: int = 12,
    sample_blocks: int = 65536,
    seed: int = DEFAULT_FWHT_SEED + 1,
    use_metal: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit shared 4D codebook `Q[16, 4]` float32 and encode `(N, D)` -> `(codebook, packed_u32)`.

    Returns `(codebook_f32 [16, 4], packed_u32 [N, D // 32])`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    g = dim // 4
    n_words = dim // 32
    n_centroids = 16
    if n_vecs == 0:
        return np.zeros((n_centroids, 4), dtype=np.float32), np.empty((0, n_words), dtype=np.uint32)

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

    mx = _resolve_use_metal(use_metal)
    if mx is not None and n_vecs >= 256:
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
        c_n2_mx = mx.sum(cent_mx * cent_mx, axis=-1)[None, :]
        cent_t_mx = cent_mx.T
        shifts4 = mx.arange(8, dtype=mx.uint32) * mx.array(4, dtype=mx.uint32)
        chunk_vecs = max(256, min(n_vecs, 4096))
        packed_out = np.empty((n_vecs, n_words), dtype=np.uint32)
        for st in range(0, n_vecs, chunk_vecs):
            ed = min(st + chunk_vecs, n_vecs)
            blk = mx.array(arr[st:ed].reshape(-1, 4), dtype=mx.float32)  # guard: allow-fp32
            cid = mx.argmin(c_n2_mx - 2.0 * mx.matmul(blk, cent_t_mx), axis=-1).astype(mx.uint32)
            pk = mx.sum(cid.reshape(ed - st, n_words, 8) << shifts4, axis=-1).astype(mx.uint32)
            mx.eval(pk)  # guard: allow-eval
            packed_out[st:ed] = np.array(pk, dtype=np.uint32)
        return cent_np, packed_out

    # Pure-NumPy Lloyd iterations + chunked encoding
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
    c_n2_np = np.sum(cent_np * cent_np, axis=-1)[None, :]
    cent_t = cent_np.T
    chunk_vecs = max(256, min(n_vecs, 4096))
    packed_out = np.empty((n_vecs, n_words), dtype=np.uint32)
    for st in range(0, n_vecs, chunk_vecs):
        ed = min(st + chunk_vecs, n_vecs)
        blk = arr[st:ed].reshape(-1, 4)
        cid_u8 = np.argmin(c_n2_np - np.float32(2.0) * (blk @ cent_t), axis=-1).astype(np.uint8)
        packed_out[st:ed] = pack_nibbles_u32(cid_u8.reshape(ed - st, g))
    return cent_np, packed_out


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
    use_metal: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` centered-rotated vectors into Conway-Sloane `E8-2.0b` codes + FP16 `(scale, bias)`.

    Returns `(codes_u32 [N, D // 16], scale_bias_f16 [N, 2])` (`0 B` codebook!).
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
        for st in range(0, n_vecs, chunk_vecs):
            ed = min(st + chunk_vecs, n_vecs)
            c_n = ed - st
            x = mx.array(arr[st:ed], dtype=mx.float32)  # guard: allow-fp32
            rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True)) + 1e-12
            xn = x / rms

            best_err = mx.full((c_n,), 1e30, dtype=mx.float32)  # guard: allow-fp32
            best_u = mx.zeros((c_n, n_e8, E8_DIM), dtype=mx.uint32)
            best_c = mx.zeros((c_n, n_e8), dtype=mx.uint32)
            best_s = mx.zeros((c_n,), dtype=mx.float16)
            best_b = mx.zeros((c_n,), dtype=mx.float16)

            for alpha in alpha_grid:
                y_flat, u_flat, c_flat = _nearest_e8_bounded_mlx(mx, xn * alpha, bits=2, symmetric=symmetric)
                y = y_flat.reshape(c_n, dim)
                y_n2 = mx.sum(y * y, axis=-1)
                s_opt = mx.where(y_n2 > 1e-12, mx.sum(x * y, axis=-1) / mx.maximum(y_n2, 1e-12), 0.0)
                s_f16 = s_opt.astype(mx.float16)
                s_f32 = s_f16.astype(mx.float32)  # guard: allow-fp32
                err = mx.sum((x - y * s_f32[:, None]) ** 2, axis=-1)
                better = err < best_err
                b_f16 = (-0.5 * (s_f32 * s_f32) * y_n2).astype(mx.float16)

                best_err = mx.where(better, err, best_err)
                best_u = mx.where(better[:, None, None], u_flat.reshape(c_n, n_e8, E8_DIM), best_u)
                best_c = mx.where(better[:, None], c_flat.reshape(c_n, n_e8), best_c)
                best_s = mx.where(better, s_f16, best_s)
                best_b = mx.where(better, b_f16, best_b)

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
            sb = mx.stack([best_s, best_b], axis=-1)
            mx.eval(pk, sb)  # guard: allow-eval
            codes_out[st:ed] = np.array(pk, dtype=np.uint32)
            sb_out[st:ed] = np.array(sb, dtype=np.float16)
        return codes_out, sb_out

    # Pure-NumPy path
    for st in range(0, n_vecs, chunk_vecs):
        ed = min(st + chunk_vecs, n_vecs)
        c_n = ed - st
        x = arr[st:ed]
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True)) + np.float32(1e-12)
        xn = x / rms

        best_err = np.full((c_n,), np.float32(1e30), dtype=np.float32)
        best_u = np.zeros((c_n, n_e8, E8_DIM), dtype=np.uint32)
        best_c = np.zeros((c_n, n_e8), dtype=np.uint32)
        best_s = np.zeros((c_n,), dtype=np.float16)
        best_b = np.zeros((c_n,), dtype=np.float16)

        for alpha in alpha_grid:
            y_flat, u_flat, c_flat = _nearest_e8_bounded_np(
                xn * np.float32(alpha), bits=2, symmetric=symmetric
            )
            y = y_flat.reshape(c_n, dim)
            y_n2 = np.sum(y * y, axis=-1)
            s_opt = np.where(
                y_n2 > 1e-12, np.sum(x * y, axis=-1) / np.maximum(y_n2, 1e-12), np.float32(0.0)
            )
            s_f16 = s_opt.astype(np.float16)
            s_f32 = s_f16.astype(np.float32)
            err = np.sum((x - y * s_f32[:, None]) ** 2, axis=-1)
            better = err < best_err
            b_f16 = (np.float32(-0.5) * (s_f32 * s_f32) * y_n2).astype(np.float16)

            best_err = np.where(better, err, best_err)
            best_u = np.where(better[:, None, None], u_flat.reshape(c_n, n_e8, E8_DIM), best_u)
            best_c = np.where(better[:, None], c_flat.reshape(c_n, n_e8), best_c)
            best_s = np.where(better, s_f16, best_s)
            best_b = np.where(better, b_f16, best_b)

        codes_out[st:ed] = pack_e8_2b_codes_np(best_u, best_c)
        sb_out[st:ed, 0] = best_s
        sb_out[st:ed, 1] = best_b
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


def prepare_queries_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center, 2-pass FWHT rotate, sign-pack, and compute sphere constants on CPU."""
    q2 = np.asarray(q_f32, dtype=np.float32)
    if q2.ndim == 1:
        q2 = q2[None, :]
    q_c = q2 - mu_f32[None, :]
    q_rot = fwht128x2(q_c, r1_f32, r2_f32)
    q_bits = pack_sign_bits_u32(q_rot)
    q_sq = np.sum(q_c * q_c, axis=-1, dtype=np.float32)
    q_norm = np.sqrt(q_sq).astype(np.float32)
    q_const = (np.float32(1.0) - np.float32(0.5) * q_sq).astype(np.float32)
    return q_rot, q_bits, q_norm, q_const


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
    ).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)
    planes = np.empty((n_q, 4, n_words), dtype=np.uint32)
    k_blk = k_idx.reshape(n_q, n_words, 32)
    for bp in range(4):
        bits = (k_blk >> np.uint32(bp)) & np.uint32(1)
        planes[:, bp, :] = np.sum(bits << shifts, axis=-1, dtype=np.uint32)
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
    return scores


def gw1b_score_dense_cpu(
    q_bits: np.ndarray,
    q_norm: np.ndarray,
    q_const: np.ndarray,
    d_bits: np.ndarray,
    d_norms_f16: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Exact NumPy CPU scorer for `gw1b_fwht` (`[Q, N]` float32)."""
    q_n = int(q_bits.shape[0])
    n_docs = int(d_bits.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    n_bytes = dim // 8
    d_rn = d_norms_f16.astype(np.float32)
    half_rd2 = np.float32(0.5) * d_rn * d_rn
    pi_over_d = np.float32(math.pi / float(dim))
    bitwise_count = getattr(np, "bitwise_count", None)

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
    return scores


def pq4d_c16_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codebook_f32: np.ndarray,
    codes_packed_u32: np.ndarray,
) -> np.ndarray:
    """Exact NumPy CPU scorer for `pq4d_c16` (`[Q, N]` float32)."""
    q_n, dim = int(q_c_rot.shape[0]), int(q_c_rot.shape[1])
    n_docs = int(codes_packed_u32.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    g = dim // 4
    c_half_n2 = np.float32(0.5) * np.sum(codebook_f32 * codebook_f32, axis=-1)
    t_lut = (
        np.einsum("qgd,cd->qgc", q_c_rot.reshape(q_n, g, 4), codebook_f32)
        - c_half_n2[None, None, :]
    ).astype(np.float32)
    codes_u8 = unpack_nibbles_u32(codes_packed_u32)
    g_ar = np.arange(g)[None, :]
    scores = np.empty((q_n, n_docs), dtype=np.float32)
    for qi in range(q_n):
        scores[qi] = np.float32(q_const[qi]) + np.sum(
            t_lut[qi, g_ar, codes_u8], axis=-1, dtype=np.float32
        )
    return scores


def e8_2b_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_u32: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    symmetric: bool = True,
) -> np.ndarray:
    """Exact NumPy CPU scorer for Conway-Sloane `e8_2b` (`[Q, N]` float32)."""
    q_n = int(q_c_rot.shape[0])
    n_docs = int(codes_u32.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    d_hat, biases = dequantize_e8_2b(codes_u32, scale_bias_f16, symmetric=symmetric)
    return np.ascontiguousarray(
        q_const[:, None].astype(np.float32)
        + biases[None, :].astype(np.float32)
        + (q_c_rot.astype(np.float32) @ d_hat.T),
        dtype=np.float32,
    )


def maxsim_aggregate_cpu(token_scores: np.ndarray, doc_offsets: np.ndarray) -> np.ndarray:
    """Aggregate `[Q_toks, N_doc_toks]` token scores into `[N_docs]` MaxSim float32 scores."""
    ts = np.asarray(token_scores, dtype=np.float32)
    offs = np.asarray(doc_offsets, dtype=np.int64)
    n_docs = int(offs.size) - 1
    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    counts = np.diff(offs)
    if bool(np.all(counts > 0)):
        max_per_q = np.maximum.reduceat(ts, offs[:-1], axis=1)
        return np.ascontiguousarray(np.sum(max_per_q, axis=0, dtype=np.float32), dtype=np.float32)
    out = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
    for d in range(n_docs):
        j0, j1 = int(offs[d]), int(offs[d + 1])
        if j1 > j0:
            out[d] = np.float32(np.sum(np.max(ts[:, j0:j1], axis=1), dtype=np.float32))
    return out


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


@lru_cache(maxsize=16)
def _build_q_center_fwht_pack_kernel(dim: int) -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    validate_v3_dim(dim)
    if dim > 2048:
        raise ValueError(f"Metal query FWHT kernel supports dim <= 2048, got {dim}")
    n_blk = dim // 128
    half_d = dim // 2
    n_words = dim // 32
    inv_sqrt128 = 1.0 / math.sqrt(128.0)

    src = f"""
    constexpr uint D = {dim}u;
    constexpr uint B = {n_blk}u;
    constexpr uint HALF_D = {half_d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr float INV_SQRT128 = {inv_sqrt128:.10f}f;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint q_idx = threadgroup_position_in_grid.y;

    threadgroup float buf[D];
    threadgroup float tmp[D];
    threadgroup float sg_sq[8];

    const size_t q_base = (size_t)q_idx * D;
    float local_sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {{
        float qc = Q[q_base + i] - mu[i];
        local_sq = fma(qc, qc, local_sq);
        buf[i] = qc * r1[i];
    }}
    float sg_sum = simd_sum(local_sq);
    if (lane == 0u) sg_sq[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float v = (lane < 8u) ? sg_sq[lane] : 0.0f;
        float tot_sq = simd_sum(v);
        if (lane == 0u) {{
            q_norm[q_idx] = metal::sqrt(tot_sq);
            q_const[q_idx] = 1.0f - 0.5f * tot_sq;
        }}
    }}

    for (uint step = 1u; step < 128u; step <<= 1) {{
        for (uint p = tid; p < HALF_D; p += 256u) {{
            uint b_id = p >> 6;
            uint p_in_b = p & 63u;
            uint blk = p_in_b / step;
            uint off = p_in_b % step;
            uint i0 = b_id * 128u + blk * (step << 1) + off;
            uint i1 = i0 + step;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint i = tid; i < D; i += 256u) {{
        uint b_id = i >> 7;
        uint k = i & 127u;
        uint dst = k * B + b_id;
        tmp[dst] = buf[i] * INV_SQRT128 * r2[dst];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 128u; step <<= 1) {{
        for (uint p = tid; p < HALF_D; p += 256u) {{
            uint b_id = p >> 6;
            uint p_in_b = p & 63u;
            uint blk = p_in_b / step;
            uint off = p_in_b % step;
            uint i0 = b_id * 128u + blk * (step << 1) + off;
            uint i1 = i0 + step;
            float a = tmp[i0];
            float b = tmp[i1];
            tmp[i0] = a + b;
            tmp[i1] = a - b;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint i = tid; i < D; i += 256u) {{
        q_c_rot[q_base + i] = tmp[i] * INV_SQRT128;
    }}

    if (tid < N_WORDS) {{
        uint word = 0u;
        uint w_off = tid * 32u;
        #pragma unroll
        for (uint b = 0u; b < 32u; ++b) {{
            if (tmp[w_off + b] >= 0.0f) word |= (1u << b);
        }}
        q_bits[(size_t)q_idx * N_WORDS + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_q_fwht_pack_d{dim}",
        input_names=["Q", "mu", "r1", "r2"],
        output_names=["q_c_rot", "q_bits", "q_norm", "q_const"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def q_center_fwht_pack_metal(q_f32: Any, mu_f32: Any, r1_f32: Any, r2_f32: Any) -> tuple[Any, Any, Any, Any]:
    """Fused Metal query Sabin-Gray centering + 2-pass `H_128` FWHT + 1-bit sign pack."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q2 = q_f32[None, :] if q_f32.ndim == 1 else q_f32
    q_n, dim = int(q2.shape[0]), validate_v3_dim(int(q2.shape[1]))
    if q_n == 0:
        return (
            mx.zeros((0, dim), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, dim // 32), dtype=mx.uint32),
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
        )
    kern = _build_q_center_fwht_pack_kernel(dim)
    q_c_rot, q_bits, q_norm, q_const = kern(  # guard: allow-fp32
        inputs=[q2.astype(mx.float32), mu_f32, r1_f32, r2_f32],  # guard: allow-fp32
        output_shapes=[(q_n, dim), (q_n, dim // 32), (q_n,), (q_n,)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.float32],
        grid=(256, q_n, 1),
        threadgroup=(256, 1, 1),
    )
    return q_c_rot, q_bits, q_norm, q_const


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

        const device uint* row = d_bits + (size_t)n * N_WORDS;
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
            scores[n] = q_c + fma(q_sc * rd, float(acc), -0.5f * rd * rd);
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
            scores[(size_t)(q_base + {q}u) * N + n] = q_c[{q}] + fma(q_sc[{q}] * rd, float(acc), half_rd2);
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
    const device uint* qp_src = q_planes + (size_t)q_base * (4u * N_WORDS);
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

        const device uint* row = d_bits + (size_t)n * N_WORDS;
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

        const device uint* row = d_bits + (size_t)n * N_WORDS;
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
            scores[n] = q_c + fma(q_rn * rd, cos_v, -0.5f * rd * rd);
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


@lru_cache(maxsize=16)
def _build_pq4d_c16_dense_kernel(dim: int, batch_iters: int = 16) -> tuple[Any, int]:
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    g = d // 4
    n_words = d // 32
    lanes = 8 if (n_words % 8 == 0) else 4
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

        const device uint* row = codes + (size_t)n * N_WORDS;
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
        if (lane_k == 0u) {{
            scores[n] = acc + q_c;
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_dense_d{dim}_b{batch_iters}",
        input_names=["T", "q_const", "codes"],
        output_names=["scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )
    return kern, vecs_per_tg_iter * batch_iters


def pq4d_c16_dense_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
) -> Any:
    """Metal `pq4d_c16` Dense scorer (TG SRAM LUT, zero multiplies) -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_vecs = int(codes_packed_u32.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    g = dim // 4
    t_lut = mx.matmul(q_c_rot.reshape(g, 4), codebook_f32.T) - cb_half_n2[None, :]
    kern, vecs_per_tg = _build_pq4d_c16_dense_kernel(dim)
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[t_lut, q_const.reshape(-1), codes_packed_u32],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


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
    const device half2* sb2 = reinterpret_cast<const device half2*>(scale_bias);
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi = 0u; bi < BATCH_ITERS; ++bi) {{
        const uint n = tg_base + bi * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        const device uint* row = codes + (size_t)n * N_WORDS;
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
            half2 sb = sb2[n];
            scores[n] = q_c + fma(acc, float(sb.x), float(sb.y));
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


def _pad_q32_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 32:
        raise ValueError(f"Metal MaxSim chunk expects 1 <= Q_toks <= 32, got {q_toks}")
    if q_toks == 32:
        return arr, 32
    pad_shape = (32 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


@lru_cache(maxsize=16)
def _build_gw1b_maxsim_kernel(dim: int) -> Any:
    """Zero-cliff register-resident `uint4` broadcast GW 1-bit MaxSim kernel (0 B TG SRAM)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_u4 = d // 128
    pi_over_d = math.pi / float(d)

    if n_u4 <= 8:
        q_prep = """
    const device uint4* q_row = reinterpret_cast<const device uint4*>(q_bits) + (size_t)lane * N_U4;
    uint4 q_reg[N_U4];
    #pragma unroll
    for (uint w4 = 0u; w4 < N_U4; ++w4) {
        q_reg[w4] = q_row[w4];
    }"""
        inner_loop = """
        #pragma unroll
        for (uint w4 = 0u; w4 < N_U4; ++w4) {
            const uint4 xv = q_reg[w4] ^ row4[w4];
            h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
        }"""
    else:
        q_prep = """
    const device uint4* q_row = reinterpret_cast<const device uint4*>(q_bits) + (size_t)lane * N_U4;"""
        inner_loop = """
        #pragma unroll(4)
        for (uint w4 = 0u; w4 < N_U4; ++w4) {
            const uint4 xv = q_row[w4] ^ row4[w4];
            h += popcount(xv.x) + popcount(xv.y) + popcount(xv.z) + popcount(xv.w);
        }"""

    src = f"""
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
    const device uint4* d_u4 = reinterpret_cast<const device uint4*>(d_bits);
    const float q_rn = q_norm[lane];
    const float q_c = q_const[lane];
    float max_i = -1e30f;

    for (int j = j0; j < j1; ++j) {{
        const device uint4* row4 = d_u4 + (size_t)j * N_U4;
        uint h = 0u;
{inner_loop}
        const float rd = float(d_norms[j]);
        const float sc = fma(q_rn * rd, metal::fast::cos(float(h) * PI_OVER_D), -0.5f * rd * rd);
        max_i = max(max_i, sc);
    }}

    const float final_i = (lane < Q_TOKS) ? (max_i + q_c) : 0.0f;
    const float total = simd_sum(final_i);
    if (lane == 0u) doc_scores[d] = total;
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_gw1b_maxsim_u4_d{d}",
        input_names=["q_bits", "q_norm", "q_const", "d_bits", "d_norms", "doc_offsets", "q_toks_param"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def gw1b_maxsim_score_metal(
    q_bits: Any,
    q_norm: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    doc_offsets_i32: Any,
    dim: int,
) -> Any:
    """Metal `gw1b_fwht` MaxSim scorer (supports arbitrary `Q_toks >= 1`) -> `[N_docs]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    if n_docs <= 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    total_q = int(q_bits.shape[0])
    if total_q <= 0:
        return mx.zeros((n_docs,), dtype=mx.float32)  # guard: allow-fp32

    kern = _build_gw1b_maxsim_kernel(dim)
    n_tg = (n_docs + 3) // 4
    acc: Any | None = None
    for st in range(0, total_q, 32):
        ed = min(st + 32, total_q)
        qb_pad, qt = _pad_q32_mx(mx, q_bits[st:ed])
        qn_pad, _ = _pad_q32_mx(mx, q_norm[st:ed])
        qc_pad, _ = _pad_q32_mx(mx, q_const[st:ed])
        q_param = mx.array([qt], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[qb_pad, qn_pad, qc_pad, d_bits, d_norms_f16, doc_offsets_i32, q_param],
            output_shapes=[(n_docs,)],
            output_dtypes=[mx.float32],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        acc = part if acc is None else (acc + part)
    assert acc is not None
    return acc


@lru_cache(maxsize=16)
def _build_pq4d_c16_maxsim_kernel(dim: int) -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_words = d // 32
    if n_words > 32:
        raise ValueError(f"Metal pq4d_c16 MaxSim supports dim <= 1024, got {d}")

    src = f"""
    constexpr uint N_WORDS = {n_words}u;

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

    const float q_c = q_const[lane];
    float max_i = -1e30f;

    for (int j = j0; j < j1; ++j) {{
        const uint dw = (lane < N_WORDS) ? codes[(size_t)j * N_WORDS + lane] : 0u;
        float acc = 0.0f;
        #pragma unroll(4)
        for (uint wi = 0u; wi < N_WORDS; ++wi) {{
            const uint w = simd_shuffle(dw, ushort(wi));
            const uint g0 = wi * 8u;
            acc += float(T_t[(((g0 + 0u) << 4) + ( w        & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 1u) << 4) + ((w >>  4) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 2u) << 4) + ((w >>  8) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 3u) << 4) + ((w >> 12) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 4u) << 4) + ((w >> 16) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 5u) << 4) + ((w >> 20) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 6u) << 4) + ((w >> 24) & 0xFu)) * 32u + lane]);
            acc += float(T_t[(((g0 + 7u) << 4) + ((w >> 28) & 0xFu)) * 32u + lane]);
        }}
        max_i = max(max_i, acc);
    }}

    const float final_i = (lane < Q_TOKS) ? (max_i + q_c) : 0.0f;
    const float total = simd_sum(final_i);
    if (lane == 0u) doc_scores[d] = total;
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_maxsim_d{d}",
        input_names=["T_t", "q_const", "codes", "doc_offsets", "q_toks_param"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def pq4d_c16_maxsim_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
    doc_offsets_i32: Any,
) -> Any:
    """Metal `pq4d_c16` MaxSim scorer (supports arbitrary `Q_toks >= 1`) -> `[N_docs]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    if n_docs <= 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    total_q = int(q_c_rot.shape[0])
    if total_q <= 0:
        return mx.zeros((n_docs,), dtype=mx.float32)  # guard: allow-fp32

    dim = validate_v3_dim(int(q_c_rot.shape[1]))
    g = dim // 4
    kern = _build_pq4d_c16_maxsim_kernel(dim)
    n_tg = (n_docs + 3) // 4
    acc: Any | None = None
    for st in range(0, total_q, 32):
        ed = min(st + 32, total_q)
        q_pad, qt = _pad_q32_mx(mx, q_c_rot[st:ed])
        qc_pad, _ = _pad_q32_mx(mx, q_const[st:ed])
        t_qgc = mx.matmul(q_pad.reshape(32, g, 4), codebook_f32.T) - cb_half_n2[None, None, :]
        t_t_f16 = mx.contiguous(mx.transpose(t_qgc, (1, 2, 0)).astype(mx.float16))
        q_param = mx.array([qt], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[t_t_f16, qc_pad, codes_packed_u32, doc_offsets_i32, q_param],
            output_shapes=[(n_docs,)],
            output_dtypes=[mx.float32],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        acc = part if acc is None else (acc + part)
    assert acc is not None
    return acc


@lru_cache(maxsize=16)
def _build_fp16_maxsim_rerank_kernel(dim: int) -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_h4 = d // 4

    src = f"""
    constexpr uint N_H4 = {n_h4}u;

    const uint TOP_R = (uint)cand_docs_shape[0];
    const uint Q_TOKS = q_toks_param[0];
    const uint lane = thread_index_in_simdgroup;
    const uint ci = threadgroup_position_in_grid.x;
    if (ci >= TOP_R) return;

    const uint d = cand_docs[ci];
    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (lane == 0u) cand_scores[ci] = -1e30f;
        return;
    }}

    const device half4* toks_h4 = reinterpret_cast<const device half4*>(doc_toks_f16);
    const device half4* q_row = reinterpret_cast<const device half4*>(Q_pad) + (size_t)lane * N_H4;
    float max_i = -1e30f;

    for (int j = j0; j < j1; ++j) {{
        const device half4* d_row = toks_h4 + (size_t)j * N_H4;
        float4 acc4 = float4(0.0f);
        #pragma unroll(4)
        for (uint c = 0u; c < N_H4; ++c) {{
            acc4 = fma(float4(d_row[c]), float4(q_row[c]), acc4);
        }}
        float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        max_i = max(max_i, acc);
    }}

    const float total = simd_sum((lane < Q_TOKS) ? max_i : 0.0f);
    if (lane == 0u) cand_scores[ci] = total;
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_fp16_maxsim_rerank_h4_d{d}",
        input_names=["Q_pad", "doc_toks_f16", "doc_offsets", "cand_docs", "q_toks_param"],
        output_names=["cand_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=16)
def _build_fp16_dense_rerank_batch_kernel(dim: int) -> Any:
    """Zero-copy batched FP16 Dense rerank kernel (`0 B` `[Q, R, D]` gather buffer, `fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    n_h4 = d_valid // 4
    src = f"""
    constexpr uint N_H4 = {n_h4}u;
    const uint Q_TOT = (uint)Q_f16_shape[0];
    const uint R_TOT = (uint)cand_idx_shape[1];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.x * 4u + sg;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= Q_TOT || r >= R_TOT) return;

    const uint doc_id = cand_idx[(size_t)qi * R_TOT + r];
    const device half4* q4 = reinterpret_cast<const device half4*>(Q_f16) + (size_t)qi * N_H4;
    const device half4* d4 = reinterpret_cast<const device half4*>(docs_f16) + (size_t)doc_id * N_H4;

    float acc = 0.0f;
    #pragma unroll(4)
    for (uint i = lane; i < N_H4; i += 32u) {{
        float4 qv = float4(q4[i]);
        float4 dv = float4(d4[i]);
        acc = fma(qv.x, dv.x, acc);
        acc = fma(qv.y, dv.y, acc);
        acc = fma(qv.z, dv.z, acc);
        acc = fma(qv.w, dv.w, acc);
    }}
    float tot = simd_sum(acc);
    if (lane == 0u) {{
        cand_scores[(size_t)qi * R_TOT + r] = tot;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_fp16_dense_rerank_batch_d{d_valid}",
        input_names=["Q_f16", "docs_f16", "cand_idx"],
        output_names=["cand_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def rerank_dense_fp16_batch_metal(
    q_f16: Any,
    docs_f16: Any,
    cand_idx_u32: Any,
    dim: int,
) -> Any:
    """Zero-copy batched FP16 dot-product rerank for `[Q, R]` candidate IDs -> `[Q, R]` float32 (`fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q, n_r = int(cand_idx_u32.shape[0]), int(cand_idx_u32.shape[1])
    if n_q == 0 or n_r == 0:
        return mx.zeros((n_q, n_r), dtype=mx.float32)  # guard: allow-fp32
    kern = _build_fp16_dense_rerank_batch_kernel(dim)
    n_tg_x = (n_r + 3) // 4
    (scores,) = kern(  # guard: allow-fp32
        inputs=[mx.contiguous(q_f16), docs_f16, mx.contiguous(cand_idx_u32.astype(mx.uint32))],
        output_shapes=[(n_q, n_r)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_q, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


def rerank_dense_fp16_metal(
    stage1_scores: Any,
    q_f16: Any,
    docs_f16: Any,
    *,
    top_r: int = DEFAULT_DENSE_RERANK_TOP_R,
    top_k: int = 10,
) -> tuple[Any, Any]:
    """GPU top-R shortlist + exact FP16 Dense rerank -> `(top_k_idx, top_k_scores)`."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n = int(stage1_scores.shape[0])
    if n == 0 or top_k <= 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    eff_r = min(max(int(top_k), int(top_r)), n)
    eff_k = min(int(top_k), eff_r)
    if eff_r < n:
        cand_idx = mx.argpartition(-stage1_scores, kth=eff_r - 1)[:eff_r]
    else:
        cand_idx = mx.arange(n, dtype=mx.uint32)
    q2 = q_f16[None, :] if q_f16.ndim == 1 else q_f16
    cand_scores = mx.matmul(docs_f16[cand_idx], q2.T).squeeze(-1).astype(mx.float32)  # guard: allow-fp32
    order = mx.argsort(-cand_scores)[:eff_k]
    return cand_idx[order], cand_scores[order]


def rerank_maxsim_fp16_metal(
    stage1_doc_scores: Any,
    q_f16: Any,
    doc_toks_f16: Any,
    doc_offsets_i32: Any,
    *,
    top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
    top_k: int = 10,
) -> tuple[Any, Any]:
    """GPU top-R document shortlist + fused exact FP16 MaxSim rerank -> `(top_k_docs, top_k_scores)`."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_docs = int(stage1_doc_scores.shape[0])
    if n_docs == 0 or top_k <= 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    eff_r = min(max(int(top_k), int(top_r)), n_docs)
    eff_k = min(int(top_k), eff_r)
    if eff_r < n_docs:
        cand_docs = mx.argpartition(-stage1_doc_scores, kth=eff_r - 1)[:eff_r].astype(mx.uint32)
    else:
        cand_docs = mx.arange(n_docs, dtype=mx.uint32)

    dim = validate_v3_dim(int(doc_toks_f16.shape[1]))
    total_q = int(q_f16.shape[0])
    kern = _build_fp16_maxsim_rerank_kernel(dim)
    cand_scores: Any | None = None
    for st in range(0, total_q, 32):
        ed = min(st + 32, total_q)
        q_pad, qt = _pad_q32_mx(mx, q_f16[st:ed].astype(mx.float16))
        q_param = mx.array([qt], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[q_pad, doc_toks_f16, doc_offsets_i32, cand_docs, q_param],
            output_shapes=[(eff_r,)],
            output_dtypes=[mx.float32],
            grid=(eff_r * 32, 1, 1),
            threadgroup=(32, 1, 1),
        )
        cand_scores = part if cand_scores is None else (cand_scores + part)
    assert cand_scores is not None
    order = mx.argsort(-cand_scores)[:eff_k]
    return cand_docs[order], cand_scores[order]


# ---------------------------------------------------------------------------
# 4. High-Level `CompressedVPackIndex` (Unified CPU + Lazy Metal Scorer)
# ---------------------------------------------------------------------------


@dataclass
class CompressedVPackIndex:
    """Compressed-domain retrieval index backing `.vpack v3` (`gw1b_fwht`, `pq4d_c16`, `e8_2b`).

    Holds contiguous or zero-copy `mmap`-backed NumPy buffers and lazily caches Metal GPU
    mirrors when queried with `use_metal=True` (or `use_metal=None` on Apple Silicon GPU).
    """

    codec: VPackV3Codec
    dim: int
    fwht_seed: int
    mu_f32: np.ndarray
    codes_u32: np.ndarray
    norms_f16: np.ndarray | None = None
    codebook_f32: np.ndarray | None = None
    scale_bias_f16: np.ndarray | None = None
    doc_offsets_i32: np.ndarray | None = None
    rerank_fp16: np.ndarray | None = None
    rerank_sidecar_name: str | None = None
    _r1_f32: np.ndarray = field(init=False, repr=False)
    _r2_f32: np.ndarray = field(init=False, repr=False)
    _mlx_cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.codec = validate_v3_codec(self.codec)
        self.dim = validate_v3_dim(self.dim)
        self.fwht_seed = int(self.fwht_seed)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32 = r1
        self._r2_f32 = r2

    @property
    def num_vectors(self) -> int:
        return 0 if self.codes_u32 is None else int(self.codes_u32.shape[0])

    @property
    def num_docs(self) -> int:
        if self.doc_offsets_i32 is not None:
            return max(0, int(self.doc_offsets_i32.size) - 1)
        return self.num_vectors

    @property
    def is_multi_vector(self) -> bool:
        return self.doc_offsets_i32 is not None

    @property
    def default_rerank_top_r(self) -> int:
        return DEFAULT_MAXSIM_RERANK_TOP_R if self.is_multi_vector else DEFAULT_DENSE_RERANK_TOP_R

    @property
    def nbytes(self) -> int:
        """Compressed Stage-1 hot index bytes (excluding optional FP16 rerank store)."""
        total = 0
        for buf in (
            self.mu_f32,
            self.codes_u32,
            self.norms_f16,
            self.codebook_f32,
            self.scale_bias_f16,
            self.doc_offsets_i32,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        """Total bytes including optional FP16 rerank store."""
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr

    @property
    def compression_ratio_vs_fp16(self) -> float:
        fp16_b = self.num_vectors * self.dim * 2
        if fp16_b <= 0 or self.nbytes <= 0:
            return 1.0
        return float(fp16_b) / float(self.nbytes)

    @property
    def compression_ratio_vs_fp32(self) -> float:
        fp32_b = self.num_vectors * self.dim * 4
        if fp32_b <= 0 or self.nbytes <= 0:
            return 1.0
        return float(fp32_b) / float(self.nbytes)

    def release_views(self) -> None:
        """Drop all buffer references (used before closing backing `mmap` handles)."""
        self._mlx_cache.clear()
        self.mu_f32 = None  # type: ignore[assignment]
        self.codes_u32 = None  # type: ignore[assignment]
        self.norms_f16 = None
        self.codebook_f32 = None
        self.scale_bias_f16 = None
        self.doc_offsets_i32 = None
        self.rerank_fp16 = None

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        *,
        codec: VPackV3Codec = "gw1b_fwht",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        include_rerank_fp16: bool = True,
        pq_iters: int = 12,
        use_metal: bool | None = None,
    ) -> CompressedVPackIndex:
        """Build a `CompressedVPackIndex` from `[N, D]` embeddings (L2-normalized automatically)."""
        eff_codec = validate_v3_codec(codec)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a 2D array [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))

        offs_i32: np.ndarray | None = None
        if doc_offsets is not None:
            offs_i32 = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if (
                offs_i32.ndim != 1
                or offs_i32.size < 1
                or int(offs_i32[0]) != 0
                or int(offs_i32[-1]) != n_vecs
                or bool(np.any(np.diff(offs_i32) < 0))
            ):
                raise ValueError(
                    f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={n_vecs}"
                )

        normed = l2_normalize_f32(arr)
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16
            else None
        )

        if n_vecs == 0:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
            if eff_codec == "gw1b_fwht":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                    norms_f16=np.empty((0,), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                )
            if eff_codec == "pq4d_c16":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                    codebook_f32=np.zeros((16, 4), dtype=np.float32),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                )
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=np.empty((0, dim // 16), dtype=np.uint32),
                scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
            )

        mu_f32 = np.ascontiguousarray(
            np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
        )
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        mx = _resolve_use_metal(use_metal)

        # Center + 2-pass FWHT in bounded chunks
        chunk = 16384
        d_c_rot = np.empty((n_vecs, dim), dtype=np.float32)
        norms_f16: np.ndarray | None = (
            np.empty((n_vecs,), dtype=np.float16) if eff_codec == "gw1b_fwht" else None
        )

        if mx is not None and n_vecs >= 512:
            mu_mx = mx.array(mu_f32, dtype=mx.float32)  # guard: allow-fp32
            r1_mx = mx.array(r1, dtype=mx.float32)  # guard: allow-fp32
            r2_mx = mx.array(r2, dtype=mx.float32)  # guard: allow-fp32
            for st in range(0, n_vecs, chunk):
                ed = min(st + chunk, n_vecs)
                xc = mx.array(normed[st:ed], dtype=mx.float32) - mu_mx[None, :]  # guard: allow-fp32
                if norms_f16 is not None:
                    rn = mx.sqrt(mx.sum(xc * xc, axis=-1)).astype(mx.float16)
                    mx.eval(rn)  # guard: allow-eval
                    norms_f16[st:ed] = np.array(rn, dtype=np.float16)
                xr = fwht128x2_mlx(xc, r1_mx, r2_mx, chunk_rows=chunk)
                mx.eval(xr)  # guard: allow-eval
                d_c_rot[st:ed] = np.array(xr, dtype=np.float32)
        else:
            for st in range(0, n_vecs, chunk):
                ed = min(st + chunk, n_vecs)
                xc = normed[st:ed] - mu_f32[None, :]
                if norms_f16 is not None:
                    norms_f16[st:ed] = np.linalg.norm(xc, axis=-1).astype(np.float16)
                d_c_rot[st:ed] = fwht128x2(xc, r1, r2)

        if eff_codec == "gw1b_fwht":
            codes_u32 = pack_sign_bits_u32(d_c_rot)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                norms_f16=norms_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
            )

        if eff_codec == "pq4d_c16":
            cb_f32, codes_u32 = fit_and_encode_pq4d_c16(
                d_c_rot, iters=pq_iters, seed=int(fwht_seed) + 1, use_metal=use_metal
            )
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                codebook_f32=cb_f32,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
            )

        codes_u32, sb_f16 = encode_e8_2b(d_c_rot, symmetric=True, use_metal=use_metal)
        return cls(
            codec=eff_codec,
            dim=dim,
            fwht_seed=fwht_seed,
            mu_f32=mu_f32,
            codes_u32=codes_u32,
            scale_bias_f16=sb_f16,
            doc_offsets_i32=offs_i32,
            rerank_fp16=rerank_f16,
        )

    def _get_mlx_buffers(self, mx: Any, *, need_rerank: bool = False) -> dict[str, Any]:
        c = self._mlx_cache
        if "codes" not in c:
            c["mu"] = mx.array(self.mu_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r1"] = mx.array(self._r1_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r2"] = mx.array(self._r2_f32, dtype=mx.float32)  # guard: allow-fp32
            c["codes"] = mx.array(self.codes_u32, dtype=mx.uint32)
            if self.norms_f16 is not None:
                c["norms"] = mx.array(self.norms_f16, dtype=mx.float16)
            if self.codebook_f32 is not None:
                cb_mx = mx.array(self.codebook_f32, dtype=mx.float32)  # guard: allow-fp32
                c["codebook"] = cb_mx
                c["cb_half_n2"] = mx.array(
                    0.5 * np.sum(self.codebook_f32 * self.codebook_f32, axis=-1),
                    dtype=mx.float32,  # guard: allow-fp32
                )
            if self.scale_bias_f16 is not None:
                c["scale_bias"] = mx.array(self.scale_bias_f16, dtype=mx.float16)
            if self.doc_offsets_i32 is not None:
                c["doc_offsets"] = mx.array(self.doc_offsets_i32, dtype=mx.int32)
            mx.eval(*c.values())  # guard: allow-eval
        if need_rerank and "rerank_fp16" not in c and self.rerank_fp16 is not None:
            c["rerank_fp16"] = mx.array(self.rerank_fp16, dtype=mx.float16)
            mx.eval(c["rerank_fp16"])  # guard: allow-eval
        return c

    def _normalize_queries(self, query_vecs: np.ndarray) -> tuple[np.ndarray, bool]:
        q = np.asarray(query_vecs, dtype=np.float32)
        was_1d = q.ndim == 1
        if was_1d:
            q = q[None, :]
        if q.ndim != 2 or int(q.shape[1]) != self.dim:
            raise ValueError(f"Expected query shape [Q, {self.dim}] or [{self.dim}], got {q.shape}")
        return l2_normalize_f32(q), was_1d

    def score_dense(
        self,
        query_vecs: np.ndarray,
        *,
        use_metal: bool | None = None,
        query_bits: int = 4,
    ) -> np.ndarray:
        """Compute Stage-1 compressed Dense similarity scores `[Q, N]` (`[N]` if 1D query).

        For `gw1b_fwht`, `query_bits=4` (default, `fs-moi3`) applies zero-rebuild 4-bit RaBitQ
        asymmetric query scoring over existing on-disk 1-bit `d_bits` (`2x-5.3x` smaller rerank
        budget at `~1.00x` Stage-1 time), while `query_bits=1` selects the legacy 1-bit symmetric scorer.
        """
        if query_bits not in (1, 4):
            raise ValueError(f"query_bits must be 1 or 4, got {query_bits!r}")
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        if q_n == 0 or n_vecs == 0:
            empty = np.empty((q_n, n_vecs), dtype=np.float32)
            return empty[0] if was_1d else empty

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048:
            bufs = self._get_mlx_buffers(mx)
            q_mx = mx.array(q2, dtype=mx.float32)  # guard: allow-fp32
            q_rot, q_bits, q_norm, q_const = q_center_fwht_pack_metal(
                q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
            )
            if self.codec == "gw1b_fwht" and query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_mlx(q_rot)
                sc_all = gw1b_4bq_dense_batch_score_metal(
                    q_planes, q_delta, q_const, bufs["codes"], bufs["norms"], self.dim
                )
                mx.eval(sc_all)  # guard: allow-eval
                out = np.array(sc_all, dtype=np.float32)
                return out[0] if was_1d else out
            out = np.empty((q_n, n_vecs), dtype=np.float32)
            for qi in range(q_n):
                if self.codec == "gw1b_fwht":
                    sc_mx = gw1b_dense_score_metal(
                        q_bits[qi : qi + 1],
                        q_norm[qi : qi + 1],
                        q_const[qi : qi + 1],
                        bufs["codes"],
                        bufs["norms"],
                        self.dim,
                    )
                elif self.codec == "pq4d_c16":
                    sc_mx = pq4d_c16_dense_score_metal(
                        q_rot[qi : qi + 1],
                        q_const[qi : qi + 1],
                        bufs["codebook"],
                        bufs["cb_half_n2"],
                        bufs["codes"],
                    )
                else:
                    sc_mx = e8_2b_dense_score_metal(
                        q_rot[qi : qi + 1],
                        q_const[qi : qi + 1],
                        bufs["codes"],
                        bufs["scale_bias"],
                    )
                mx.eval(sc_mx)  # guard: allow-eval
                out[qi] = np.array(sc_mx, dtype=np.float32)
            return out[0] if was_1d else out

        q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
            q2, self.mu_f32, self._r1_f32, self._r2_f32
        )
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                out = gw1b_4bq_score_dense_cpu(
                    q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim
                )
            else:
                out = gw1b_score_dense_cpu(q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, self.dim)
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            out = pq4d_c16_score_dense_cpu(q_rot, q_const, self.codebook_f32, self.codes_u32)
        else:
            assert self.scale_bias_f16 is not None
            out = e8_2b_score_dense_cpu(q_rot, q_const, self.codes_u32, self.scale_bias_f16)
        return out[0] if was_1d else out

    def score_maxsim(
        self,
        query_toks: np.ndarray,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | None = None,
    ) -> np.ndarray:
        """Compute Stage-1 compressed `MaxSim` document scores.

        Accepts `[Q_toks, D]` (returns `[N_docs]`) or `[N_q, Q_toks, D]` (returns `[N_q, N_docs]`).
        """
        offs = (
            np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("score_maxsim requires `doc_offsets` on the index or as an argument")
        if (
            offs.ndim != 1
            or offs.size < 1
            or int(offs[0]) != 0
            or int(offs[-1]) != self.num_vectors
            or bool(np.any(np.diff(offs) < 0))
        ):
            raise ValueError(
                f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={self.num_vectors}"
            )
        n_docs = int(offs.size) - 1

        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        if q_arr.ndim != 3 or int(q_arr.shape[2]) != self.dim:
            raise ValueError(
                f"Expected query_toks shape [Q_toks, {self.dim}] or [N_q, Q_toks, {self.dim}], got {q_arr.shape}"
            )
        n_q = int(q_arr.shape[0])
        if n_q == 0 or n_docs == 0:
            empty = np.empty((n_q, n_docs), dtype=np.float32)
            return empty[0] if was_2d else empty

        q_normed = l2_normalize_f32(q_arr)
        mx = _resolve_use_metal(use_metal)
        can_metal_ms = (
            mx is not None
            and self.dim <= 2048
            and (self.codec == "gw1b_fwht" or (self.codec == "pq4d_c16" and self.dim <= 1024))
        )

        if can_metal_ms:
            assert mx is not None
            bufs = self._get_mlx_buffers(mx)
            offs_mx = (
                bufs["doc_offsets"]
                if (doc_offsets is None and "doc_offsets" in bufs)
                else mx.array(offs, dtype=mx.int32)
            )
            out = np.empty((n_q, n_docs), dtype=np.float32)
            for qi in range(n_q):
                q_mx = mx.array(q_normed[qi], dtype=mx.float32)  # guard: allow-fp32
                q_rot, q_bits, q_norm, q_const = q_center_fwht_pack_metal(
                    q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                )
                if self.codec == "gw1b_fwht":
                    sc_mx = gw1b_maxsim_score_metal(
                        q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], offs_mx, self.dim
                    )
                else:
                    sc_mx = pq4d_c16_maxsim_score_metal(
                        q_rot, q_const, bufs["codebook"], bufs["cb_half_n2"], bufs["codes"], offs_mx
                    )
                mx.eval(sc_mx)  # guard: allow-eval
                out[qi] = np.array(sc_mx, dtype=np.float32)
            return out[0] if was_2d else out

        # CPU fallback (covers all 3 codecs including `e8_2b`; match Metal `gw1b_maxsim_score_metal` 1bQ)
        out = np.empty((n_q, n_docs), dtype=np.float32)
        for qi in range(n_q):
            tok_scores = self.score_dense(
                q_normed[qi],
                use_metal=use_metal if self.codec == "e8_2b" else False,
                query_bits=1 if self.codec == "gw1b_fwht" else 4,
            )
            out[qi] = maxsim_aggregate_cpu(tok_scores, offs)
        return out[0] if was_2d else out

    def search_dense(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
        *,
        rerank_top_r: int = DEFAULT_DENSE_RERANK_TOP_R,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | None = None,
        query_bits: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Dense index returning `(top_k_indices [Q, k], top_k_scores [Q, k])`."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        if q_n == 0 or n_vecs == 0:
            ei = np.full((q_n, k), -1, dtype=np.int32)
            es = np.full((q_n, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_1d else (ei, es)

        eff_k = min(int(k), n_vecs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_vecs)
        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048 and self.codec == "gw1b_fwht" and query_bits == 4:
            bufs = self._get_mlx_buffers(mx, need_rerank=(rerank_fp16 is None and self.rerank_fp16 is not None))
            rr_mx = (
                mx.array(rerank_fp16, dtype=mx.float16)
                if rerank_fp16 is not None
                else bufs.get("rerank_fp16")
            )
            q_mx = mx.array(q2, dtype=mx.float32)  # guard: allow-fp32
            if rr_mx is not None and eff_r >= n_vecs:
                q_f16 = q_mx.astype(mx.float16)
                all_sc = mx.matmul(q_f16, rr_mx.T).astype(mx.float32)  # guard: allow-fp32
                if eff_k < n_vecs:
                    cand_mx = mx.argpartition(-all_sc, kth=eff_k - 1, axis=-1)[:, :eff_k].astype(mx.int32)
                    cand_sc_mx = mx.take_along_axis(all_sc, cand_mx, axis=-1)
                else:
                    cand_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.int32)[None, :], (q_n, n_vecs))
                    cand_sc_mx = all_sc
            else:
                q_rot, _qb, _qn, q_const = q_center_fwht_pack_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
                q_planes, q_delta = quantize_query_4bit_planes_mlx(q_rot)
                stage1_mx = gw1b_4bq_dense_batch_score_metal(
                    q_planes, q_delta, q_const, bufs["codes"], bufs["norms"], self.dim
                )
                if rr_mx is not None:
                    cand_mx = mx.argpartition(-stage1_mx, kth=eff_r - 1, axis=-1)[:, :eff_r].astype(mx.uint32)
                    cand_sc_mx = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, cand_mx, self.dim)
                elif eff_k < n_vecs:
                    cand_mx = mx.argpartition(-stage1_mx, kth=eff_k - 1, axis=-1)[:, :eff_k].astype(mx.int32)
                    cand_sc_mx = mx.take_along_axis(stage1_mx, cand_mx, axis=-1)
                else:
                    cand_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.int32)[None, :], (q_n, n_vecs))
                    cand_sc_mx = stage1_mx
            mx.eval(cand_mx, cand_sc_mx)  # guard: allow-eval
            cand_ids = np.array(cand_mx, dtype=np.int32)
            cand_sc = np.array(cand_sc_mx, dtype=np.float32)
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            for qi in range(q_n):
                order = np.lexsort((cand_ids[qi], -cand_sc[qi]))[:eff_k]
                out_idx[qi, :eff_k] = cand_ids[qi, order]
                out_sc[qi, :eff_k] = cand_sc[qi, order]
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        stage1 = self.score_dense(q2, use_metal=use_metal, query_bits=query_bits)
        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
        all_ids = np.arange(n_vecs, dtype=np.int32)

        for qi in range(q_n):
            row = stage1[qi]
            if rr_store is not None:
                cand_ids = (
                    np.argpartition(-row, eff_r - 1)[:eff_r].astype(np.int32)
                    if eff_r < n_vecs
                    else all_ids
                )
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cand_ids].astype(np.float32) @ q_f16).astype(np.float32)
                order = np.lexsort((cand_ids, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_ids[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                part = np.argpartition(-row, eff_k - 1)[:eff_k] if eff_k < n_vecs else all_ids
                sub_sc = row[part]
                order = np.lexsort((part, -sub_sc))
                out_idx[qi, :eff_k] = part[order]
                out_sc[qi, :eff_k] = sub_sc[order]
        return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

    def search_maxsim(
        self,
        query_toks: np.ndarray,
        k: int = 10,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Multi-Vector `MaxSim` index returning `(top_k_docs, top_k_scores)`."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        offs = (
            np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_maxsim requires `doc_offsets` on the index or as an argument")
        n_docs = max(0, int(offs.size) - 1)
        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        n_q = int(q_arr.shape[0])
        if n_q == 0 or n_docs == 0:
            ei = np.full((n_q, k), -1, dtype=np.int32)
            es = np.full((n_q, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_2d else (ei, es)

        q_normed = l2_normalize_f32(q_arr)
        eff_k = min(int(k), n_docs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_docs)
        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16

        stage1 = self.score_maxsim(q_normed, doc_offsets=offs, use_metal=use_metal)
        out_idx = np.full((n_q, k), -1, dtype=np.int32)
        out_sc = np.full((n_q, k), -1e30, dtype=np.float32)
        all_docs = np.arange(n_docs, dtype=np.int32)

        for qi in range(n_q):
            row = stage1[qi]
            if rr_store is not None:
                cand_docs = (
                    np.argpartition(-row, eff_r - 1)[:eff_r].astype(np.int32)
                    if eff_r < n_docs
                    else all_docs
                )
                q_f16 = q_normed[qi].astype(np.float16).astype(np.float32)
                cand_sc = np.empty((cand_docs.size,), dtype=np.float32)
                for ci, d_id in enumerate(cand_docs.tolist()):
                    j0, j1 = int(offs[d_id]), int(offs[d_id + 1])
                    if j1 <= j0:
                        cand_sc[ci] = np.float32(-1e30)
                    else:
                        tok_f32 = rr_store[j0:j1].astype(np.float32)
                        sims = q_f16 @ tok_f32.T
                        cand_sc[ci] = np.float32(np.sum(np.max(sims, axis=1), dtype=np.float32))
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                part = np.argpartition(-row, eff_k - 1)[:eff_k] if eff_k < n_docs else all_docs
                sub_sc = row[part]
                order = np.lexsort((part, -sub_sc))
                out_idx[qi, :eff_k] = part[order]
                out_sc[qi, :eff_k] = sub_sc[order]
        return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

    def reconstruct_vector(self, vidx: int) -> np.ndarray:
        """Reconstruct a unit-L2 float32 vector for window/vector index `vidx`."""
        if vidx < 0 or vidx >= self.num_vectors:
            raise IndexError(f"vidx={vidx} out of range [0, {self.num_vectors})")
        if self.rerank_fp16 is not None:
            return l2_normalize_f32(self.rerank_fp16[vidx].astype(np.float32))
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            signs = unpack_sign_bits_u32(self.codes_u32[vidx])
            scale = float(self.norms_f16[vidx]) / math.sqrt(float(self.dim))
            d_rot_hat = signs * np.float32(scale)
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            nibbles = unpack_nibbles_u32(self.codes_u32[vidx])
            d_rot_hat = self.codebook_f32[nibbles].reshape(-1).astype(np.float32)
        else:
            assert self.scale_bias_f16 is not None
            d_hat, _ = dequantize_e8_2b(self.codes_u32[vidx : vidx + 1], self.scale_bias_f16[vidx : vidx + 1])
            d_rot_hat = d_hat[0]
        approx = self.mu_f32 + fwht128x2_inverse(d_rot_hat, self._r1_f32, self._r2_f32)
        return l2_normalize_f32(approx)


# ---------------------------------------------------------------------------
# 5. `.vpack v3` Writer & Zero-Copy `mmap` Reader
# ---------------------------------------------------------------------------


def write_vpack_v3(
    out_path: Path | str,
    vectors: np.ndarray | CompressedVPackIndex,
    rids_per_doc: Sequence[int | Sequence[int]] | None = None,
    *,
    codec: VPackV3Codec = "gw1b_fwht",
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    include_rerank_fp16: bool = True,
    rerank_sidecar: bool = False,
    pq_iters: int = 12,
    pack_sha256: str = "sha256:" + "0" * 64,
    source_manifest_digest: str = "sha256:" + "0" * 64,
    model_id: str = "unknown",
    pack_id: str = "",
    use_metal: bool | None = None,
) -> str:
    """Write a backward-compatible `.vpack v3` (`RFVP0001`, `schemaVersion = "3"`) container.

    Returns the `sha256:...` digest of the written `.vpack` file.
    When `rerank_sidecar=True` and `include_rerank_fp16=True`, the FP16 rerank vectors are written
    to a sibling `<stem>.rerank.f16` file so the primary `.vpack` remains 15.7x-16.0x compressed.
    """
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(vectors, CompressedVPackIndex):
        cidx = vectors
        eff_codec = cidx.codec
    else:
        eff_codec = validate_v3_codec(codec)
        cidx = CompressedVPackIndex.build(
            vectors,
            codec=eff_codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            pq_iters=pq_iters,
            use_metal=use_metal,
        )

    n_vecs = cidx.num_vectors
    n_docs = cidx.num_docs
    dim = cidx.dim

    # Normalize RID mappings (default 1:1 rid == doc_idx when omitted).
    if rids_per_doc is None:
        norm_rids: list[tuple[int, ...]] = [(i,) for i in range(n_docs)]
    else:
        if len(rids_per_doc) != n_docs:
            raise ValueError(f"len(rids_per_doc)={len(rids_per_doc)} != n_docs={n_docs}")
        norm_rids = []
        for entry in rids_per_doc:
            if isinstance(entry, (int, np.integer)) and not isinstance(entry, bool):
                norm_rids.append((int(entry),))
            else:
                norm_rids.append(tuple(int(r) for r in entry))  # type: ignore[union-attr]

    rid_offsets = np.zeros(n_docs + 1, dtype=np.uint32)
    flat_rids: list[int] = []
    max_rid = 0
    for i, rids in enumerate(norm_rids):
        for r in rids:
            if r < 0 or r >= _MISSING_VIDX:
                raise ValueError(f"rid must be in [0, {_MISSING_VIDX - 1}], got {r}")
            flat_rids.append(r)
            if r > max_rid:
                max_rid = r
        rid_offsets[i + 1] = len(flat_rids)

    rids_u32 = np.asarray(flat_rids, dtype=np.uint32)
    rid_to_vidx = np.full(max_rid + 1, _MISSING_VIDX, dtype=np.uint32)
    for d_idx, rids in enumerate(norm_rids):
        if cidx.doc_offsets_i32 is not None:
            j0, j1 = int(cidx.doc_offsets_i32[d_idx]), int(cidx.doc_offsets_i32[d_idx + 1])
            primary = j0 if j1 > j0 else _MISSING_VIDX
        else:
            primary = d_idx
        for r in rids:
            if rid_to_vidx[r] == _MISSING_VIDX:
                rid_to_vidx[r] = primary

    sections: list[tuple[str, bytes]] = [
        ("mu_f32", np.ascontiguousarray(cidx.mu_f32, dtype=np.float32).tobytes()),
        ("codes_u32", np.ascontiguousarray(cidx.codes_u32, dtype=np.uint32).tobytes()),
    ]
    if eff_codec == "gw1b_fwht":
        assert cidx.norms_f16 is not None
        sections.append(("norms_f16", np.ascontiguousarray(cidx.norms_f16, dtype=np.float16).tobytes()))
    elif eff_codec == "pq4d_c16":
        assert cidx.codebook_f32 is not None
        sections.append(("codebook_f32", np.ascontiguousarray(cidx.codebook_f32, dtype=np.float32).tobytes()))
    else:
        assert cidx.scale_bias_f16 is not None
        sections.append(
            ("scale_bias_f16", np.ascontiguousarray(cidx.scale_bias_f16, dtype=np.float16).tobytes())
        )

    if cidx.doc_offsets_i32 is not None:
        sections.append(
            ("doc_offsets_i32", np.ascontiguousarray(cidx.doc_offsets_i32, dtype=np.int32).tobytes())
        )

    sidecar_name: str | None = None
    sidecar_sha256: str | None = None
    has_inline_rerank = False
    if include_rerank_fp16 and cidx.rerank_fp16 is not None:
        rr_bytes = np.ascontiguousarray(cidx.rerank_fp16, dtype=np.float16).tobytes()
        if rerank_sidecar:
            sidecar_name = f"{target.stem}.rerank.f16"
            sidecar_path = target.parent / sidecar_name
            sc_tmp = _mk_tmp_path(target.parent, f".{sidecar_name}.")
            try:
                sc_tmp.write_bytes(rr_bytes)
                os.replace(sc_tmp, sidecar_path)
            except BaseException:
                sc_tmp.unlink(missing_ok=True)
                raise
            sidecar_sha256 = f"sha256:{hashlib.sha256(rr_bytes).hexdigest()}"
        else:
            sections.append(("rerank_f16", rr_bytes))
            has_inline_rerank = True

    sections.append(("rid_offsets_u32", rid_offsets.tobytes()))
    sections.append(("rids_u32", rids_u32.tobytes()))
    sections.append(("rid_to_vidx_u32", rid_to_vidx.tobytes()))

    base_header: dict[str, Any] = {
        "recordType": "AtlasSemanticSidecar",
        "schemaVersion": VPACK_V3_SCHEMA_VERSION,
        "packId": pack_id,
        "packSha256": pack_sha256,
        "sourceManifestDigest": source_manifest_digest,
        "modelId": model_id,
        "mode": eff_codec,
        "codec": eff_codec,
        "dimensions": int(dim),
        "uniqueVectorCount": int(n_vecs),
        "docCount": int(n_docs),
        "multiVector": bool(cidx.doc_offsets_i32 is not None),
        "mappedResourceCount": int(rids_u32.size),
        "maxRid": int(max_rid),
        "nClusters": 0,
        "fwhtSeed": int(cidx.fwht_seed),
        "defaultRerankTopR": int(cidx.default_rerank_top_r),
        "hasRerankFp16": bool(has_inline_rerank),
        "rerankSidecar": sidecar_name,
        "rerankSidecarSha256": sidecar_sha256,
        "builtAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sections": {},
    }

    sec_meta: dict[str, dict[str, int]] = {}
    header_bytes = b""
    for _ in range(8):
        cand = dict(base_header, sections=sec_meta)
        header_bytes = json.dumps(cand, sort_keys=True, separators=(",", ":")).encode("utf-8")
        cursor = _align64(len(VPACK_MAGIC) + 8 + len(header_bytes))
        new_meta: dict[str, dict[str, int]] = {}
        for name, payload in sections:
            off = _align64(cursor)
            new_meta[name] = {"offset": off, "nbytes": len(payload)}
            cursor = off + len(payload)
        if new_meta == sec_meta:
            break
        sec_meta = new_meta

    tmp_path = _mk_tmp_path(target.parent, f".{target.name}.")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(VPACK_MAGIC)
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for name, payload in sections:
                pad = sec_meta[name]["offset"] - handle.tell()
                if pad > 0:
                    handle.write(b"\x00" * pad)
                handle.write(payload)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return _sha256_file(target)


class VPackV3MmapHandle:
    """Zero-copy `mmap` handle for a `.vpack v3` container + optional FP16 rerank sidecar."""

    def __init__(
        self,
        *,
        path: Path,
        header: dict[str, Any],
        index: CompressedVPackIndex,
        rid_offsets_u32: np.ndarray,
        rids_u32: np.ndarray,
        rid_to_vidx_u32: np.ndarray,
        mm: mmap.mmap,
        file_obj: Any,
        rerank_mm: mmap.mmap | None = None,
        rerank_file: Any | None = None,
    ) -> None:
        self.path = path
        self.header = header
        self.index = index
        self.rid_offsets_u32 = rid_offsets_u32
        self.rids_u32 = rids_u32
        self.rid_to_vidx_u32 = rid_to_vidx_u32
        self._mm: mmap.mmap | None = mm
        self._file: Any | None = file_obj
        self._rerank_mm: mmap.mmap | None = rerank_mm
        self._rerank_file: Any | None = rerank_file
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.index is not None:
            self.index.release_views()
        self.rid_offsets_u32 = None  # type: ignore[assignment]
        self.rids_u32 = None  # type: ignore[assignment]
        self.rid_to_vidx_u32 = None  # type: ignore[assignment]
        try:
            if self._rerank_mm is not None:
                with contextlib.suppress(BufferError):
                    self._rerank_mm.close()
                self._rerank_mm = None
        finally:
            if self._rerank_file is not None:
                self._rerank_file.close()
                self._rerank_file = None
            try:
                if self._mm is not None:
                    with contextlib.suppress(BufferError):
                        self._mm.close()
                    self._mm = None
            finally:
                if self._file is not None:
                    self._file.close()
                    self._file = None

    def __enter__(self) -> VPackV3MmapHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_vpack_v3(
    vpack_path: Path | str,
    *,
    trusted_sidecar_digest: str | None = None,
    load_rerank_sidecar: bool = True,
) -> VPackV3MmapHandle:
    """Open a `.vpack v3` container with strict bounds/alignment validation and zero-copy `mmap`."""
    raw_path = Path(vpack_path).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"vpack path must not be a symlink: {vpack_path}")
    try:
        resolved = raw_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"vpack file not found: {vpack_path}") from exc
    if not resolved.is_file():
        raise ValueError(f"vpack path is not a regular file: {resolved}")

    if trusted_sidecar_digest is not None:
        if not isinstance(trusted_sidecar_digest, str) or not trusted_sidecar_digest.strip():
            raise ValueError("`trusted_sidecar_digest` must be a non-empty string when provided")
        norm_digest = trusted_sidecar_digest.strip().lower()
        if not norm_digest.startswith("sha256:"):
            norm_digest = f"sha256:{norm_digest}"
        actual = _sha256_file(resolved)
        if actual != norm_digest:
            raise ValueError(
                f"vpack digest mismatch for {resolved}: expected {norm_digest}, got {actual}"
            )

    try:
        file_obj = resolved.open("rb")
    except OSError as exc:
        raise ValueError(f"Unable to open vpack file {resolved}: {exc}") from exc

    mm: mmap.mmap | None = None
    rerank_file: Any | None = None
    rerank_mm: mmap.mmap | None = None
    rid_offsets_u32: np.ndarray | None = None
    rids_u32: np.ndarray | None = None
    rid_to_vidx_u32: np.ndarray | None = None
    mu_view: np.ndarray | None = None
    codes_view: np.ndarray | None = None
    norms_view: np.ndarray | None = None
    cb_view: np.ndarray | None = None
    sb_view: np.ndarray | None = None
    doc_offs_view: np.ndarray | None = None
    rerank_view: np.ndarray | None = None
    cidx: CompressedVPackIndex | None = None

    try:
        file_size = resolved.stat().st_size
        min_prefix = len(VPACK_MAGIC) + 8
        if file_size < min_prefix:
            raise ValueError(f"vpack file is empty or truncated ({file_size} bytes): {resolved}")
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        mm_len = len(mm)
        if mm_len < min_prefix or mm[: len(VPACK_MAGIC)] != VPACK_MAGIC:
            raise ValueError(f"Invalid vpack magic header in {resolved}")

        header_len = struct.unpack("<Q", mm[len(VPACK_MAGIC) : min_prefix])[0]
        h_start = min_prefix
        h_end = h_start + header_len
        if header_len == 0 or h_end > mm_len:
            raise ValueError(f"Truncated or invalid vpack header length ({header_len}) in {resolved}")

        try:
            header = json.loads(mm[h_start:h_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed vpack JSON header in {resolved}: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError(f"vpack JSON header must be an object in {resolved}")

        schema_version = header.get("schemaVersion")
        if schema_version != VPACK_V3_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported vpack v3 schemaVersion {schema_version!r} "
                f"(expected {VPACK_V3_SCHEMA_VERSION!r}) in {resolved}"
            )

        codec_raw = header.get("codec") or header.get("mode")
        if not isinstance(codec_raw, str) or codec_raw not in VALID_VPACK_V3_CODECS:
            raise ValueError(f"Unsupported vpack v3 codec {codec_raw!r} in {resolved}")
        codec = validate_v3_codec(codec_raw)

        def _req_int(key: str, *, min_val: int = 0) -> int:
            val = header.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise ValueError(
                    f"Invalid vpack v3 header field {key!r}: expected int >= {min_val}, got {val!r}"
                )
            return val

        dim = validate_v3_dim(_req_int("dimensions", min_val=128))
        n_vecs = _req_int("uniqueVectorCount", min_val=0)
        n_docs = _req_int("docCount", min_val=0) if "docCount" in header else n_vecs
        mapped_count = _req_int("mappedResourceCount", min_val=0)
        max_rid = _req_int("maxRid", min_val=0)
        fwht_seed = _req_int("fwhtSeed", min_val=0) if "fwhtSeed" in header else DEFAULT_FWHT_SEED

        secs = header.get("sections")
        if not isinstance(secs, dict):
            raise ValueError(f"vpack v3 header 'sections' must be a mapping in {resolved}")

        def _checked_section(name: str, expected_bytes: int, *, align: int = 1) -> int:
            meta = secs.get(name)
            if not isinstance(meta, dict):
                raise ValueError(f"vpack v3 missing or invalid section {name!r} in {resolved}")
            offset = meta.get("offset")
            nbytes = meta.get("nbytes")
            if (
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or isinstance(nbytes, bool)
                or not isinstance(nbytes, int)
            ):
                raise ValueError(f"vpack v3 section {name!r} offset/nbytes must be integers")
            if (
                offset < h_end
                or nbytes < expected_bytes
                or offset + expected_bytes > mm_len
                or offset + nbytes > mm_len
            ):
                raise ValueError(
                    f"vpack v3 section {name!r} bounds invalid "
                    f"(offset={offset}, nbytes={nbytes}, expected={expected_bytes}, file_size={mm_len})"
                )
            if align > 1 and offset % align != 0:
                raise ValueError(
                    f"vpack v3 section {name!r} offset {offset} is not {align}-byte aligned"
                )
            return offset

        # Validate ALL section bounds and alignments BEFORE creating any np.frombuffer views!
        off_mu = _checked_section("mu_f32", dim * 4, align=4)
        off_rid_offsets = _checked_section("rid_offsets_u32", (n_docs + 1) * 4, align=4)
        off_rids = _checked_section("rids_u32", mapped_count * 4, align=4)
        off_rid_to_vidx = _checked_section("rid_to_vidx_u32", (max_rid + 1) * 4, align=4)

        off_codes: int
        off_norms: int | None = None
        off_cb: int | None = None
        off_sb: int | None = None
        if codec == "gw1b_fwht":
            code_words = dim // 32
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_norms = _checked_section("norms_f16", n_vecs * 2, align=2)
        elif codec == "pq4d_c16":
            code_words = dim // 32
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_cb = _checked_section("codebook_f32", 16 * 4 * 4, align=4)
        else:
            code_words = dim // 16
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)

        off_doc_offs: int | None = None
        if "doc_offsets_i32" in secs:
            off_doc_offs = _checked_section("doc_offsets_i32", (n_docs + 1) * 4, align=4)

        off_rerank: int | None = None
        if "rerank_f16" in secs:
            off_rerank = _checked_section("rerank_f16", n_vecs * dim * 2, align=2)

        # Bind ZERO-COPY mmap views
        rid_offsets_u32 = np.frombuffer(mm, dtype=np.uint32, count=n_docs + 1, offset=off_rid_offsets)
        rids_u32 = np.frombuffer(mm, dtype=np.uint32, count=mapped_count, offset=off_rids)
        rid_to_vidx_u32 = np.frombuffer(mm, dtype=np.uint32, count=max_rid + 1, offset=off_rid_to_vidx)
        if int(rid_offsets_u32[0]) != 0 or int(rid_offsets_u32[-1]) != mapped_count:
            raise ValueError("vpack v3 rid_offsets_u32 endpoints invalid")
        if n_docs > 0 and bool(np.any(rid_offsets_u32[1:] < rid_offsets_u32[:-1])):
            raise ValueError("vpack v3 rid_offsets_u32 must be monotonically non-decreasing")

        mu_view = np.frombuffer(mm, dtype=np.float32, count=dim, offset=off_mu)
        codes_view = np.frombuffer(mm, dtype=np.uint32, count=n_vecs * code_words, offset=off_codes).reshape(
            n_vecs, code_words
        )
        if off_norms is not None:
            norms_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs, offset=off_norms)
        if off_cb is not None:
            cb_view = np.frombuffer(mm, dtype=np.float32, count=16 * 4, offset=off_cb).reshape(16, 4)
        if off_sb is not None:
            sb_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs * 2, offset=off_sb).reshape(n_vecs, 2)
        if off_doc_offs is not None:
            doc_offs_view = np.frombuffer(mm, dtype=np.int32, count=n_docs + 1, offset=off_doc_offs)
            if (
                int(doc_offs_view[0]) != 0
                or int(doc_offs_view[-1]) != n_vecs
                or (n_docs > 0 and bool(np.any(doc_offs_view[1:] < doc_offs_view[:-1])))
            ):
                raise ValueError("vpack v3 doc_offsets_i32 endpoints or monotonicity invalid")

        sidecar_name = header.get("rerankSidecar")
        if off_rerank is not None:
            rerank_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs * dim, offset=off_rerank).reshape(
                n_vecs, dim
            )
        elif load_rerank_sidecar and isinstance(sidecar_name, str) and sidecar_name.strip():
            # Reject directory traversal or symlinks on sidecar path
            sc_clean = Path(sidecar_name).name
            if sc_clean != sidecar_name:
                raise ValueError(f"Invalid rerankSidecar filename {sidecar_name!r}")
            sc_path = resolved.parent / sc_clean
            if sc_path.is_symlink():
                raise ValueError(f"vpack v3 rerank sidecar must not be a symlink: {sc_path}")
            if sc_path.is_file():
                expected_sc_bytes = n_vecs * dim * 2
                if sc_path.stat().st_size < expected_sc_bytes:
                    raise ValueError(f"vpack v3 rerank sidecar truncated: {sc_path}")
                exp_sc_sha = header.get("rerankSidecarSha256")
                if isinstance(exp_sc_sha, str) and exp_sc_sha.strip():
                    act_sc_sha = _sha256_file(sc_path)
                    if act_sc_sha != exp_sc_sha.strip().lower():
                        raise ValueError(
                            f"vpack v3 rerank sidecar digest mismatch: expected {exp_sc_sha}, got {act_sc_sha}"
                        )
                if expected_sc_bytes > 0:
                    rerank_file = sc_path.open("rb")
                    rerank_mm = mmap.mmap(rerank_file.fileno(), 0, access=mmap.ACCESS_READ)
                    rerank_view = np.frombuffer(
                        rerank_mm, dtype=np.float16, count=n_vecs * dim, offset=0
                    ).reshape(n_vecs, dim)
                else:
                    rerank_view = np.empty((0, dim), dtype=np.float16)

        cidx = CompressedVPackIndex(
            codec=codec,
            dim=dim,
            fwht_seed=fwht_seed,
            mu_f32=mu_view,
            codes_u32=codes_view,
            norms_f16=norms_view,
            codebook_f32=cb_view,
            scale_bias_f16=sb_view,
            doc_offsets_i32=doc_offs_view,
            rerank_fp16=rerank_view,
            rerank_sidecar_name=sidecar_name if isinstance(sidecar_name, str) else None,
        )
        return VPackV3MmapHandle(
            path=resolved,
            header=header,
            index=cidx,
            rid_offsets_u32=rid_offsets_u32,
            rids_u32=rids_u32,
            rid_to_vidx_u32=rid_to_vidx_u32,
            mm=mm,
            file_obj=file_obj,
            rerank_mm=rerank_mm,
            rerank_file=rerank_file,
        )
    except BaseException:
        if cidx is not None:
            cidx.release_views()
        rid_offsets_u32 = None
        rids_u32 = None
        rid_to_vidx_u32 = None
        mu_view = None
        codes_view = None
        norms_view = None
        cb_view = None
        sb_view = None
        doc_offs_view = None
        rerank_view = None
        if rerank_mm is not None:
            with contextlib.suppress(BufferError):
                rerank_mm.close()
        if rerank_file is not None:
            rerank_file.close()
        if mm is not None:
            with contextlib.suppress(BufferError):
                mm.close()
        file_obj.close()
        raise


__all__ = [
    "DEFAULT_DENSE_RERANK_TOP_R",
    "DEFAULT_FWHT_SEED",
    "DEFAULT_MAXSIM_RERANK_TOP_R",
    "E8_DIM",
    "VALID_VPACK_V3_CODECS",
    "VPACK_MAGIC",
    "VPACK_V2_SCHEMA_VERSION",
    "VPACK_V3_SCHEMA_VERSION",
    "CompressedVPackIndex",
    "VPackV3Codec",
    "VPackV3MmapHandle",
    "dequantize_e8_2b",
    "e8_2b_dense_score_metal",
    "e8_2b_score_dense_cpu",
    "e8_shift_base",
    "encode_e8_2b",
    "fit_and_encode_pq4d_c16",
    "fwht128x2",
    "fwht128x2_inverse",
    "fwht128x2_mlx",
    "gw1b_4bq_dense_batch_score_metal",
    "gw1b_4bq_dense_score_metal",
    "gw1b_4bq_score_dense_cpu",
    "gw1b_dense_score_metal",
    "gw1b_maxsim_score_metal",
    "gw1b_score_dense_cpu",
    "l2_normalize_f32",
    "make_fwht_signs",
    "maxsim_aggregate_cpu",
    "metal_available",
    "open_vpack_v3",
    "pack_e8_2b_codes_np",
    "pack_nibbles_u32",
    "pack_sign_bits_u32",
    "pack_sign_bits_u32_mlx",
    "pq4d_c16_dense_score_metal",
    "pq4d_c16_maxsim_score_metal",
    "pq4d_c16_score_dense_cpu",
    "prepare_queries_cpu",
    "q_center_fwht_pack_metal",
    "quantize_query_4bit_planes_cpu",
    "quantize_query_4bit_planes_mlx",
    "rerank_dense_fp16_batch_metal",
    "rerank_dense_fp16_metal",
    "rerank_maxsim_fp16_metal",
    "unpack_e8_2b_codes_np",
    "unpack_nibbles_u32",
    "unpack_sign_bits_u32",
    "validate_v3_codec",
    "validate_v3_dim",
    "write_vpack_v3",
]
