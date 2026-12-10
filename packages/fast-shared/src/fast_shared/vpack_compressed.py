"""Production `.vpack v3` compressed-domain retrieval codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`).

Dependency-light (`numpy` + lazy `mlx`) implementation of compressed-domain Dense and
multi-vector `MaxSim` retrieval across Apple Silicon Metal GPU and portable NumPy CPU:

  1. Exact 2-pass block-128 randomized orthogonal FWHT (`fwht128x2`) for ANY `D % 128 == 0`
     (`384`, `512`, `768`, `1024`, ...), with zero zero-padding overhead.
  2. Two-sided Sabin-Gray DC-mean centering (`d' = d - mu`, `q' = q - mu`) via the exact
     unit-sphere identity:
         <q, d> = (1 - 0.5 * ||q - mu||^2) - 0.5 * ||d - mu||^2 + <q - mu, d - mu>
  3. Four backward-compatible `.vpack v3` codecs (`schemaVersion = "3"`, magic `RFVP0001`):
     - `gw1b_fwht`: `~15.7x` vs FP16, Goemans-Williamson 1-bit `XOR+popcount` + register-resident
       `uint4` broadcast `MaxSim` kernel (`0 B` TG SRAM, `metal::fast::cos`, zero `D=1024` cliff).
     - `pq4d_c16`: `~16.0x` vs FP16, Homomorphic 4D-PQ `C=16` (`256 B` shared codebook, TG SRAM
       L2-folded ADC LUT `T[G, 16]`, zero multiplies in inner loop, Dense + `MaxSim`).
     - `e8_2b`: `~7.9x` vs FP16, `0 B` codebook Conway-Sloane algebraic `E8-2.0b` pure-register
       lattice decode (`Dense` + `MaxSim`).
     - `l5_r4`: `~5.7x` vs FP16 (`~2.9x` smaller than `INT8`, `136 / 180 / 356 B` for
       `384 / 512 / 1024D`), 32D `L_5` Zador-breaking lattice (`R=4`, `2.75 bpw` payload =
       `11 uint32 / 128D` SoA with zero cross-word fields + separate FP16 `(scale, bias)` +
       6-bit per-64D log-ratio sub-gain), delivering `+7.4 to +9.8 pp` Raw Stage-1 `R@10` over
       `e8_2b` with zero-barrier Metal decode (`B_sep(reg)` / `A_once`) and fused `B2_4x2`/`B2_1x1`
       Metal encoding (`28.6x` faster than `e8_2b` CPU).
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
import mmap
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Literal

import numpy as np

from . import cpu_kernels as _cpu_kernels
from .cpu_kernels import (
    CpuBackendMode,
    e8_2b_maxsim_search_topk_fastscan,
    e8_2b_score_dense_fastscan,
    e8_2b_score_maxsim_fastscan,
    e8_2b_topk_dense_fastscan,
    fp16_maxsim_rerank_candidates_fast,
    gw1b_1bq_maxsim_search_topk_fast,
    gw1b_1bq_score_dense,
    gw1b_1bq_score_maxsim_fast,
    gw1b_1bq_topk_dense,
    gw1b_4bq_maxsim_search_topk_fast,
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_score_maxsim_fast,
    gw1b_4bq_topk_dense_fast,
    l5_r4_maxsim_search_topk_fastscan,
    l5_r4_score_dense_fastscan,
    l5_r4_score_maxsim_fastscan,
    l5_r4_topk_dense_fastscan,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_maxsim_search_topk_fastscan,
    pq4d_c16_score_dense_fastscan,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
    rabitq_siftmax_maxsim_topk_fast,
)
from .retrieval_index import (
    EMB2_Q512_QR_VECTOR_SPACE,
    L5_R4_DEFAULT_COMPAND_MODE,
    VALID_VECTOR_SPACES,
    VectorSpace,
    _fn_accepts_kwarg,
    _resolve_allow_filter,
    _safe_madvise,
    pack_allow_bitset,
    validate_vector_space,
    validate_vector_space_match,
)

VPACK_MAGIC: bytes = b"RFVP0001"
VPACK_V2_SCHEMA_VERSION: str = "2"
VPACK_V3_SCHEMA_VERSION: str = "3"
VALID_VPACK_V3_CODECS: frozenset[str] = frozenset({"gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"})
VPackV3Codec = Literal["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"]
VALID_L5_R4_COMPAND_MODES: frozenset[str] = frozenset({"none", "dg_55_75", "dg_65_75"})
L5R4CompandMode = Literal["none", "dg_55_75", "dg_65_75"]
VALID_L5_R4_ALPHA_MODES: frozenset[str] = frozenset({"1a", "4a"})
L5R4AlphaMode = Literal["1a", "4a"]
VALID_DC_NEG_AGGS: frozenset[str] = frozenset({"sum", "mean", "max"})
DCNegAgg = Literal["sum", "mean", "max"]
VALID_VPACK_PRUNE_MODES: frozenset[str] = frozenset({"none", "siftmax"})
VPackPruneMode = Literal["none", "siftmax"]

DEFAULT_FWHT_SEED: int = 2026
DEFAULT_DENSE_RERANK_TOP_R: int = 100
DEFAULT_MAXSIM_RERANK_TOP_R: int = 32
E8_DIM: int = 8
L5_DIM: int = 32
L5_R4_WORDS_PER_128D: int = 11
L5_R4_DEFAULT_ALPHA: float = 3.65
L5_R4_DEFAULT_ALPHA_MODE: L5R4AlphaMode = "1a"
_MISSING_VIDX: int = 0xFFFFFFFF

_POPCOUNT_U8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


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


def validate_v3_codec(codec: str) -> VPackV3Codec:
    if codec not in VALID_VPACK_V3_CODECS:
        raise ValueError(
            f"Unsupported vpack v3 codec {codec!r}; expected one of {sorted(VALID_VPACK_V3_CODECS)}"
        )
    return codec  # type: ignore[return-value]


def validate_dc_neg_agg(neg_agg: str) -> DCNegAgg:
    """Validate DC-MaxSim negative-query aggregation mode (`'sum'`, `'mean'`, or `'max'`)."""
    if not isinstance(neg_agg, str) or neg_agg not in VALID_DC_NEG_AGGS:
        raise ValueError(
            f"Unsupported neg_agg {neg_agg!r}; expected one of {sorted(VALID_DC_NEG_AGGS)}"
        )
    return neg_agg  # type: ignore[return-value]


def _validate_neg_weight(neg_weight: float) -> float:
    if isinstance(neg_weight, (bool, np.bool_)) or not isinstance(
        neg_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"neg_weight must be a finite non-negative float, got {neg_weight!r}")
    w = float(neg_weight)
    if not math.isfinite(w) or w < 0.0 or w > float(np.finfo(np.float32).max):
        raise ValueError(
            f"neg_weight must be finite, >= 0.0, and representable in float32, got {neg_weight!r}"
        )
    return w


def _validate_query_bits_opt(query_bits: int | None) -> int | None:
    if query_bits is None:
        return None
    if isinstance(query_bits, (bool, np.bool_)) or not isinstance(query_bits, (int, np.integer)):
        raise ValueError(f"query_bits must be 1, 4, or None, got {query_bits!r}")
    qb = int(query_bits)
    if qb not in (1, 4):
        raise ValueError(f"query_bits must be 1, 4, or None, got {query_bits!r}")
    return qb


def validate_prune_mode(prune_mode: str) -> VPackPruneMode:
    """Validate MaxSim pruning mode (`'none'` default or opt-in `'siftmax'`)."""
    if type(prune_mode) is not str or prune_mode not in VALID_VPACK_PRUNE_MODES:
        raise ValueError(
            f"Unsupported prune_mode {prune_mode!r}; expected one of {sorted(VALID_VPACK_PRUNE_MODES)}"
        )
    return prune_mode  # type: ignore[return-value]


def _resolve_siftmax_t_sigma(q_toks: int, t_sigma: float | None) -> float:
    """Resolve safe probabilistic RaBitQ/SiftMax `t_sigma` (`0.0` multi-token, `1.5` single-token; never defaults to `inf`)."""
    if t_sigma is None:
        return 0.0 if int(q_toks) > 1 else 1.5
    if isinstance(t_sigma, (bool, np.bool_)) or not isinstance(
        t_sigma, (int, float, np.floating, np.integer)
    ):
        raise ValueError(f"siftmax_t_sigma must be a non-negative float or None, got {t_sigma!r}")
    val = float(t_sigma)
    if math.isnan(val) or val < 0.0:
        raise ValueError(f"siftmax_t_sigma must be >= 0.0 (or None), got {t_sigma!r}")
    return val


def _resolve_dc_top_k(k: int | None, top_k: int | None) -> int:
    if k is not None and top_k is not None:
        raise ValueError("Specify at most one of k or top_k, not both")
    raw = 10 if (k is None and top_k is None) else (k if k is not None else top_k)
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"k/top_k must be a positive integer, got {raw!r}")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"k/top_k must be positive, got {val}")
    return val


def _validate_doc_offsets(
    doc_offsets: np.ndarray | Sequence[int],
    n_vecs: int,
) -> np.ndarray:
    raw = np.asarray(doc_offsets)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"doc_offsets must contain integers, got dtype={raw.dtype}")
    if raw.ndim != 1 or raw.size < 1:
        raise ValueError(f"doc_offsets must be 1D with length >= 1, got shape {raw.shape}")
    # Overflow-free monotonicity & endpoint checks (never uses signed np.diff!)
    if (
        int(raw[0]) != 0
        or int(raw[-1]) != int(n_vecs)
        or (raw.size > 1 and bool(np.any(raw[1:] < raw[:-1])))
    ):
        raise ValueError(
            f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={n_vecs}"
        )
    if int(raw[-1]) > int(np.iinfo(np.int32).max):
        raise ValueError(f"doc_offsets[-1]={int(raw[-1])} exceeds int32 range")
    if raw.dtype == np.int32 and raw.flags.c_contiguous:
        return raw
    return np.ascontiguousarray(raw, dtype=np.int32)


def _resolve_dc_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    allow_bitset: np.ndarray | None,
    n_docs: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate and resolve `(allow_ids, allow_mask, allow_bitset)` -> `(allow_bitset_u64, allowed_ids_i32)`."""
    n_spec = int(allow_ids is not None) + int(allow_mask is not None) + int(allow_bitset is not None)
    if n_spec == 0:
        return None, None
    if n_spec > 1:
        raise ValueError("Specify at most one of allow_ids, allow_mask, or allow_bitset")
    if allow_bitset is not None:
        arr = np.asarray(allow_bitset)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or int(arr.shape[0]) != int(n_docs):
                raise ValueError(
                    f"Boolean allow_bitset must be 1D of length {n_docs}, got shape {arr.shape}"
                )
            mask = np.ascontiguousarray(arr, dtype=np.bool_)
        elif arr.dtype == np.uint64:
            if arr.ndim != 1:
                raise ValueError(f"allow_bitset must be 1D uint64 array, got shape {arr.shape}")
            mask = _cpu_kernels._unpack_allow_bitset_mask(arr, int(n_docs))
            assert mask is not None
        else:
            raise ValueError(f"allow_bitset must have dtype uint64 or bool, got {arr.dtype}")
        bitset = pack_allow_bitset(mask, int(n_docs))
        allowed_i32 = np.flatnonzero(mask).astype(np.int32)
        return bitset, allowed_i32
    return _resolve_allow_filter(allow_ids, allow_mask, int(n_docs))


def _validate_dc_queries_raw(
    q_pos: np.ndarray,
    q_neg: np.ndarray | None,
    dim: int,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Validate positive/negative DC-MaxSim query shapes & finiteness -> 3D `[N_q, Q, D]` float32 (unnormalized)."""
    qp_raw = np.asarray(q_pos)
    if qp_raw.dtype == np.bool_ or not (
        np.issubdtype(qp_raw.dtype, np.floating) or np.issubdtype(qp_raw.dtype, np.integer)
    ):
        raise ValueError(f"q_pos must be a numeric array, got dtype={qp_raw.dtype}")
    qp = np.asarray(qp_raw, dtype=np.float32)
    if qp.ndim == 1:
        if int(qp.shape[0]) != dim:
            raise ValueError(f"Expected 1D q_pos shape [{dim}], got {qp.shape}")
        was_single = True
        qp = qp[None, None, :]
    elif qp.ndim == 2:
        if int(qp.shape[1]) != dim:
            raise ValueError(f"Expected 2D q_pos shape [Q+, {dim}], got {qp.shape}")
        was_single = True
        qp = qp[None, :, :]
    elif qp.ndim == 3:
        if int(qp.shape[2]) != dim:
            raise ValueError(f"Expected 3D q_pos shape [N_q, Q+, {dim}], got {qp.shape}")
        was_single = False
    else:
        raise ValueError(
            f"Expected q_pos shape [{dim}], [Q+, {dim}], or [N_q, Q+, {dim}], got {qp.shape}"
        )
    if qp.size > 0 and not bool(np.all(np.isfinite(qp))):
        raise ValueError("q_pos contains non-finite values (NaN or Inf)")

    n_q = int(qp.shape[0])
    qn: np.ndarray | None = None
    if q_neg is not None:
        qn_raw = np.asarray(q_neg)
        if qn_raw.dtype == np.bool_ or not (
            np.issubdtype(qn_raw.dtype, np.floating) or np.issubdtype(qn_raw.dtype, np.integer)
        ):
            raise ValueError(f"q_neg must be a numeric array, got dtype={qn_raw.dtype}")
        qn_f32 = np.asarray(qn_raw, dtype=np.float32)
        if was_single:
            if qn_f32.ndim == 1:
                if int(qn_f32.shape[0]) != dim:
                    raise ValueError(f"Expected 1D q_neg shape [{dim}], got {qn_f32.shape}")
                qn = qn_f32[None, None, :]
            elif qn_f32.ndim == 2:
                if int(qn_f32.shape[1]) != dim:
                    raise ValueError(f"Expected 2D q_neg shape [Q-, {dim}], got {qn_f32.shape}")
                qn = qn_f32[None, :, :]
            else:
                raise ValueError(
                    f"Expected 1D [{dim}] or 2D [Q-, {dim}] q_neg for single-query q_pos, got {qn_f32.shape}"
                )
        else:
            if qn_f32.ndim == 3:
                if int(qn_f32.shape[2]) != dim:
                    raise ValueError(f"Expected 3D q_neg shape [{n_q}, Q-, {dim}], got {qn_f32.shape}")
                if int(qn_f32.shape[0]) != n_q:
                    raise ValueError(
                        f"q_neg batch size ({qn_f32.shape[0]}) != q_pos batch size ({n_q})"
                    )
                qn = qn_f32
            elif qn_f32.ndim == 2 and int(qn_f32.shape[0]) == 0 and int(qn_f32.shape[1]) == dim:
                qn = np.empty((n_q, 0, dim), dtype=np.float32)
            else:
                raise ValueError(
                    f"Expected 3D [{n_q}, Q-, {dim}] q_neg for batched 3D q_pos, got {qn_f32.shape}"
                )
        if qn.size > 0 and not bool(np.all(np.isfinite(qn))):
            raise ValueError("q_neg contains non-finite values (NaN or Inf)")

    return (
        np.ascontiguousarray(qp, dtype=np.float32),
        np.ascontiguousarray(qn, dtype=np.float32) if qn is not None else None,
        was_single,
    )


def _combine_dc_scores(
    s_pos: np.ndarray,
    s_neg: np.ndarray,
    alpha: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute `s_pos - alpha * s_neg` in float32 while preserving sentinel `-1e30` on invalid/empty docs."""
    a32 = np.float32(alpha)
    if valid_mask is None or bool(np.all(valid_mask)):
        return np.ascontiguousarray(s_pos - a32 * s_neg, dtype=np.float32)
    out = np.full(s_pos.shape, np.float32(-1e30), dtype=np.float32)
    if bool(np.any(valid_mask)):
        out[..., valid_mask] = s_pos[..., valid_mask] - a32 * s_neg[..., valid_mask]
    return out


def resolve_v3_codec(
    codec: str,
    *,
    use_metal: bool | Literal["auto"] | None = "auto",
    fallback_to_e8: bool = False,
) -> VPackV3Codec:
    """Validate `codec` and optionally fall back from `l5_r4` to `e8_2b` on CPU-only hosts.

    When `fallback_to_e8=True` and Metal GPU is unavailable (or `use_metal=False`), `l5_r4`
    cleanly degrades to `e8_2b` for fast CPU-only builds while keeping `l5_r4` on Metal GPUs.
    """
    eff = validate_v3_codec(codec)
    if eff == "l5_r4" and fallback_to_e8 and _resolve_use_metal(use_metal) is None:
        return "e8_2b"
    return eff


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
    chunk = 65536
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
    if mx is not None and n_vecs >= 256:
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


# ---------------------------------------------------------------------------
# 2b. `l5_r4` 32D L_5 Lattice Codec (`l5_r4_p128_sub6`: 11 u32 / 128D + FP16 scale/bias)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class L5R4CompandSpec:
    """Zero-byte `l5_r4` bitplane companding profile (`fs-mlla`).

    - `"none"`: legacy uniform `c_z1 = 8.0` with 6-bit per-64D `subgain_q6` (`step = 1/24`).
    - `"dg_55_75"`: 1-bit per-64D Dual-Grid `c_z1 in {5.5, 7.5}` (primary full-scan winner).
    - `"dg_65_75"`: 1-bit per-64D Dual-Grid `c_z1 in {6.5, 7.5}` (`fs-l4w5`-safe progressive 1-bit `z_msb`).
    """

    mode: L5R4CompandMode
    dual_grid: bool
    c_z1_mode0: float
    c_z1_mode1: float
    alpha_mode0_1a: float
    alpha_mode1_1a: float
    alphas_mode0_4a: tuple[float, ...]
    alphas_mode1_4a: tuple[float, ...]
    scale_mode0: float
    scale_mode1: float
    subgain_step: float = 1.0 / 24.0


_L5_R4_COMPAND_SPECS: dict[L5R4CompandMode, L5R4CompandSpec] = {
    "none": L5R4CompandSpec(
        mode="none",
        dual_grid=False,
        c_z1_mode0=8.0,
        c_z1_mode1=8.0,
        alpha_mode0_1a=L5_R4_DEFAULT_ALPHA,
        alpha_mode1_1a=L5_R4_DEFAULT_ALPHA,
        alphas_mode0_4a=(3.00, 3.43, 3.86, 4.30),
        alphas_mode1_4a=(3.00, 3.43, 3.86, 4.30),
        scale_mode0=1.0,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
    "dg_55_75": L5R4CompandSpec(
        mode="dg_55_75",
        dual_grid=True,
        c_z1_mode0=5.5,
        c_z1_mode1=7.5,
        alpha_mode0_1a=2.92,
        alpha_mode1_1a=3.53,
        alphas_mode0_4a=(2.40, 2.75, 3.10, 3.45),
        alphas_mode1_4a=(2.90, 3.31, 3.74, 4.16),
        scale_mode0=3.53 / 2.92,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
    "dg_65_75": L5R4CompandSpec(
        mode="dg_65_75",
        dual_grid=True,
        c_z1_mode0=6.5,
        c_z1_mode1=7.5,
        alpha_mode0_1a=3.29,
        alpha_mode1_1a=3.53,
        alphas_mode0_4a=(2.70, 3.09, 3.49, 3.88),
        alphas_mode1_4a=(2.90, 3.31, 3.74, 4.16),
        scale_mode0=3.53 / 3.29,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
}


def validate_l5_r4_compand_mode(compand_mode: str) -> L5R4CompandMode:
    if not isinstance(compand_mode, str) or compand_mode not in VALID_L5_R4_COMPAND_MODES:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(VALID_L5_R4_COMPAND_MODES)}"
        )
    return str(compand_mode)  # type: ignore[return-value]


def _resolve_l5_compand_mode_for_codec(
    raw_codec: VPackV3Codec,
    l5_compand_mode: str | None,
) -> L5R4CompandMode:
    """Resolve `l5_compand_mode` for `raw_codec` (`None` -> `L5_R4_DEFAULT_COMPAND_MODE` for `l5_r4`, `'none'` otherwise)."""
    if l5_compand_mode is None:
        return L5_R4_DEFAULT_COMPAND_MODE if raw_codec == "l5_r4" else "none"
    eff = validate_l5_r4_compand_mode(l5_compand_mode)
    if raw_codec != "l5_r4" and eff != "none":
        raise ValueError(
            f"l5_compand_mode={eff!r} is only valid for codec='l5_r4', got codec={raw_codec!r}"
        )
    return eff


def validate_l5_r4_alpha_mode(alpha_mode: str) -> L5R4AlphaMode:
    if not isinstance(alpha_mode, str) or alpha_mode not in VALID_L5_R4_ALPHA_MODES:
        raise ValueError(
            f"Unsupported l5_r4 alpha_mode {alpha_mode!r}; expected one of {sorted(VALID_L5_R4_ALPHA_MODES)}"
        )
    return alpha_mode  # type: ignore[return-value]


def l5_r4_compand_spec(compand_mode: L5R4CompandMode = "none") -> L5R4CompandSpec:
    """Return the immutable `L5R4CompandSpec` for `compand_mode`."""
    return _L5_R4_COMPAND_SPECS[validate_l5_r4_compand_mode(compand_mode)]


@lru_cache(maxsize=4)
def l5_r4_subgain_lut(compand_mode: L5R4CompandMode = "none") -> np.ndarray:
    """Return read-only 64-entry float32 per-64D sub-gain LUT indexed by `sg6` (`m4w` bits 20..25 / 26..31).

    For `"none"`, `sg6` is 6-bit `q6 in 0..63` (`2^((q6 - 32)/24.0)`).
    For dual-grid modes (`"dg_55_75"`, `"dg_65_75"`), `sg6 = (mode << 5) | q5` (`q5 in 0..31`),
    absorbing the nominal `alpha_hi / alpha_lo` mode-scale offset directly in `LUT[0..31]` vs `LUT[32..63]`
    at zero extra decode instructions.
    """
    spec = l5_r4_compand_spec(compand_mode)
    if not spec.dual_grid:
        return _l5_vpack_tables()["subgain6_lut"]
    q = np.arange(32, dtype=np.float64) - 16.0
    g = np.exp2(q * float(spec.subgain_step))
    g[16] = 1.0
    lut = np.empty((64,), dtype=np.float32)
    lut[:32] = (g * float(spec.scale_mode0)).astype(np.float32)
    lut[32:] = (g * float(spec.scale_mode1)).astype(np.float32)
    lut.setflags(write=False)
    return lut


def l5_r4_shift_base(symmetric: bool = True, *, c_z1: float = 8.0) -> float:
    """Return `L_5` `R=4` box shift (`-0.5 * (7 + c_z1)` symmetric, `-7.5` at `c_z1=8.0`; `0.0` asymmetric)."""
    return -0.5 * (7.0 + float(c_z1)) if symmetric else 0.0


def l5_r4_words_per_vec(dim: int) -> int:
    """Return `uint32` code words per vector for `l5_r4` (`11` words / `128D` = `2.75 bpw`)."""
    d = validate_v3_dim(dim)
    return (d // 128) * L5_R4_WORDS_PER_128D


def _l5_gf32_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101  # irreducible polynomial t^5 + t^2 + 1
        b >>= 1
    return res


def _l5_gf32_pow(a: int, exp: int) -> int:
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = _l5_gf32_mul(res, base)
        base = _l5_gf32_mul(base, base)
        exp >>= 1
    return res


def _l5_gf32_trace(a: int) -> int:
    t = a
    acc = a
    for _ in range(4):
        t = _l5_gf32_mul(t, t)
        acc ^= t
    return acc & 1


def _l5_popcount_u32(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.uint32)


@lru_cache(maxsize=1)
def _l5_vpack_tables() -> dict[str, Any]:
    """Build exact canonical RM(2,5), eBCH[32,21,6] coset, Plotkin, and 6-bit sub-gain tables."""
    idx32 = np.arange(L5_DIM, dtype=np.uint32)
    vs = np.array([(idx32 >> bit) & 1 for bit in range(5)], dtype=np.uint8)
    g_rows = [np.ones(L5_DIM, dtype=np.uint8)]
    for deg in (1, 2):
        for comb in combinations(range(5), deg):
            v = np.ones(L5_DIM, dtype=np.uint8)
            for bit in comb:
                v &= vs[bit]
            g_rows.append(v)
    g25 = np.array(g_rows, dtype=np.uint8)
    g_masks = np.sum(g25.astype(np.uint32) << idx32[None, :], axis=-1, dtype=np.uint32)

    rm_lo = np.zeros((256,), dtype=np.uint32)
    rm_hi = np.zeros((256,), dtype=np.uint32)
    for b in range(256):
        mlo = np.uint32(0)
        mhi = np.uint32(0)
        for bit in range(8):
            if (b >> bit) & 1:
                mlo ^= g_masks[bit]
                mhi ^= g_masks[bit + 8]
        rm_lo[b] = mlo
        rm_hi[b] = mhi

    u_gens = np.array(
        [
            [_l5_gf32_trace(_l5_gf32_mul(1 << bit, _l5_gf32_pow(x, 11))) for x in range(L5_DIM)]
            for bit in range(5)
        ],
        dtype=np.int64,
    )
    shifts = np.zeros((32, L5_DIM), dtype=np.int64)
    for m in range(32):
        acc = np.zeros(L5_DIM, dtype=np.int64)
        for bit in range(5):
            if (m >> bit) & 1:
                acc += 2 * u_gens[bit]
        shifts[m] = acc
    u_bin = ((shifts >> 1) & 1).astype(np.uint8)
    u_tab = np.sum(u_bin.astype(np.uint32) << idx32[None, :], axis=-1, dtype=np.uint32)
    p_bits = (np.sum(shifts >> 2, axis=1) & 1).astype(np.uint8)
    p_mask = int(np.sum(p_bits.astype(np.uint32) << idx32))

    # Plotkin-Dumer RM(1,4) and RM(1,3) masks
    idx16 = np.arange(16, dtype=np.uint32)
    lin16 = [int(np.sum(((idx16 >> b) & 1) << idx16)) for b in range(4)]
    rm14_mask = np.zeros((32,), dtype=np.uint32)
    for idx in range(32):
        m16 = 0xFFFF if (idx & 1) else 0
        k = idx >> 1
        for b in range(4):
            if (k >> b) & 1:
                m16 ^= lin16[b]
        rm14_mask[idx] = np.uint32(m16)
    rm14_bin = ((rm14_mask[:, None] >> idx16[None, :]) & np.uint32(1)).astype(np.uint8)

    idx8 = np.arange(8, dtype=np.uint32)
    lin8 = [int(np.sum(((idx8 >> b) & 1) << idx8)) for b in range(3)]
    rm13_mask = np.zeros((16,), dtype=np.uint32)
    for idx in range(16):
        m8 = 0xFF if (idx & 1) else 0
        k = idx >> 1
        for b in range(3):
            if (k >> b) & 1:
                m8 ^= lin8[b]
        rm13_mask[idx] = np.uint32(m8)
    rm13_bin = ((rm13_mask[:, None] >> idx8[None, :]) & np.uint32(1)).astype(np.uint8)

    # 6-bit per-64D log-ratio sub-gain LUT: q in 0..63 -> 2^((q - 32) / 24.0), q=32 -> 1.0f exact
    subgain6_lut = np.array([2.0 ** ((q - 32) / 24.0) for q in range(64)], dtype=np.float32)
    subgain6_lut[32] = np.float32(1.0)

    for arr in (rm_lo, rm_hi, u_bin, u_tab, p_bits, rm14_mask, rm14_bin, rm13_mask, rm13_bin, subgain6_lut):
        arr.setflags(write=False)

    return {
        "rm_lo": rm_lo,
        "rm_hi": rm_hi,
        "u_bin": u_bin,
        "u_tab": u_tab,
        "p_bits": p_bits,
        "p_mask": p_mask,
        "rm14_mask": rm14_mask,
        "rm14_bin": rm14_bin,
        "rm13_mask": rm13_mask,
        "rm13_bin": rm13_bin,
        "subgain6_lut": subgain6_lut,
    }


def _c_mask_to_rm_msg_np(c_mask: np.ndarray) -> np.ndarray:
    """Canonical 16-bit RM(2,5) message extraction via 5-stage bitwise Mobius (ANF) transform."""
    anf = np.asarray(c_mask, dtype=np.uint32).copy()
    anf ^= (anf & np.uint32(0x55555555)) << np.uint32(1)
    anf ^= (anf & np.uint32(0x33333333)) << np.uint32(2)
    anf ^= (anf & np.uint32(0x0F0F0F0F)) << np.uint32(4)
    anf ^= (anf & np.uint32(0x00FF00FF)) << np.uint32(8)
    anf ^= (anf & np.uint32(0x0000FFFF)) << np.uint32(16)
    bit_pos = (0, 1, 2, 4, 8, 16, 3, 5, 9, 17, 6, 10, 18, 12, 20, 24)
    msg = np.zeros_like(anf, dtype=np.uint32)
    for out_bit, in_bit in enumerate(bit_pos):
        msg |= ((anf >> np.uint32(in_bit)) & np.uint32(1)) << np.uint32(out_bit)
    return msg


def pack_l5_r4_codes_np(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    subgain_q6: np.ndarray | None = None,
    *,
    compand_mode_bits: np.ndarray | None = None,
) -> np.ndarray:
    """Pack `L_5` `R=4` codes into zero-cross-word SoA `11 uint32 / 128D` layout (`l5_r4_p128_sub6`).

    Inputs:
      z_tilde:           `[N, B, 32]` uint8/uint32 in `0..3` (`B = D // 32`, `B % 4 == 0`)
      half_bit:          `[N, B]` in `{0, 1}`
      coset_idx:         `[N, B]` in `0..31`
      rm_msg:            `[N, B]` in `0..65535`
      subgain_q6:        optional `[N, B // 2]` in `0..63` (`32 -> 1.0f` exact for `"none"`;
                         or `q5 in 0..31` when `compand_mode_bits` is passed)
      compand_mode_bits: optional `[N, B // 2]` in `{0, 1}` packed into `m4w` bits `25` & `31`
                         alongside 5-bit `subgain_q5` in bits `20..24` & `26..30` (`fs-mlla`)

    Returns:
      `codes_u32`: `[N, 11 * (D // 128)]` contiguous uint32.
    """
    z = np.asarray(z_tilde, dtype=np.uint32)
    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    if z.ndim != 3 or z.shape[2] != L5_DIM or z.shape[1] % 4 != 0:
        raise ValueError(f"Expected z_tilde shape [N, B, 32] with B % 4 == 0, got {z.shape}")
    n_vecs, b = int(z.shape[0]), int(z.shape[1])
    c = b // 4
    if n_vecs == 0:
        return np.empty((0, c * L5_R4_WORDS_PER_128D), dtype=np.uint32)
    if h.shape != (n_vecs, b) or m.shape != (n_vecs, b) or a.shape != (n_vecs, b):
        raise ValueError("Mismatched L_5 metadata shapes")

    shifts31 = np.arange(31, dtype=np.uint32)
    shifts32 = np.arange(32, dtype=np.uint32)
    z_lsb_31 = np.sum((z[:, :, :31] & np.uint32(1)) << shifts31, axis=-1, dtype=np.uint32)
    w0 = z_lsb_31 | ((h & np.uint32(1)) << np.uint32(31))
    w2 = np.sum(((z >> np.uint32(1)) & np.uint32(1)) << shifts32, axis=-1, dtype=np.uint32)
    a16 = a & np.uint32(0xFFFF)
    a_pair = a16[:, 0::2] | (a16[:, 1::2] << np.uint32(16))

    m4 = (m & np.uint32(31)).reshape(n_vecs, c, 4)
    if compand_mode_bits is not None:
        mb_raw = np.asarray(compand_mode_bits)
        if mb_raw.shape != (n_vecs, b // 2):
            raise ValueError(f"Expected compand_mode_bits shape {(n_vecs, b // 2)}, got {mb_raw.shape}")
        if bool(np.any((mb_raw < 0) | (mb_raw > 1))):
            raise ValueError("compand_mode_bits values must be in {0, 1}")
        mb = mb_raw.astype(np.uint32, copy=False)
        if subgain_q6 is None:
            q5 = np.full((n_vecs, b // 2), 16, dtype=np.uint32)
        else:
            q_raw = np.asarray(subgain_q6)
            if q_raw.shape != (n_vecs, b // 2):
                raise ValueError(f"Expected subgain_q6 shape {(n_vecs, b // 2)}, got {q_raw.shape}")
            if bool(np.any((q_raw < 0) | (q_raw > 31))):
                raise ValueError("subgain_q6 values must be in [0, 31] when compand_mode_bits is set")
            q5 = q_raw.astype(np.uint32, copy=False)
        q64 = ((mb << np.uint32(5)) | q5).reshape(n_vecs, c, 2)
    elif subgain_q6 is None:
        q64 = np.full((n_vecs, c, 2), 32, dtype=np.uint32)
    else:
        q_arr = np.asarray(subgain_q6, dtype=np.uint32)
        if q_arr.shape != (n_vecs, b // 2):
            raise ValueError(f"Expected subgain_q6 shape {(n_vecs, b // 2)}, got {q_arr.shape}")
        q64 = (q_arr & np.uint32(0x3F)).reshape(n_vecs, c, 2)

    m4_sub = (
        m4[:, :, 0]
        | (m4[:, :, 1] << np.uint32(5))
        | (m4[:, :, 2] << np.uint32(10))
        | (m4[:, :, 3] << np.uint32(15))
        | (q64[:, :, 0] << np.uint32(20))
        | (q64[:, :, 1] << np.uint32(26))
    )
    return np.ascontiguousarray(np.concatenate([w0, w2, a_pair, m4_sub], axis=1), dtype=np.uint32)


def unpack_l5_r4_codes_np(
    packed: np.ndarray,
    dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy algebraic inverse of `pack_l5_r4_codes_np`.

    Returns `(p_int [N, B, 32] int16, z_tilde [N, B, 32] uint8, half_bit [N, B] uint8,
    coset_idx [N, B] uint8, rm_msg [N, B] uint16, subgain_q6 [N, B // 2] uint8)`.
    """
    w = np.asarray(packed, dtype=np.uint32)
    if w.ndim != 2 or int(w.shape[1]) % L5_R4_WORDS_PER_128D != 0:
        raise ValueError(f"Expected packed shape [N, 11*(D//128)], got {w.shape}")
    n_vecs, n_words = int(w.shape[0]), int(w.shape[1])
    inferred_dim = (n_words // L5_R4_WORDS_PER_128D) * 128
    d = validate_v3_dim(inferred_dim if dim is None else dim)
    if d != inferred_dim:
        raise ValueError(f"packed words {n_words} implies dim={inferred_dim}, got dim={d}")
    b = d // L5_DIM
    c = b // 4
    if n_vecs == 0:
        return (
            np.empty((0, b, L5_DIM), dtype=np.int16),
            np.empty((0, b, L5_DIM), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint16),
            np.empty((0, b // 2), dtype=np.uint8),
        )

    tables = _l5_vpack_tables()
    w0 = w[:, 0:b]
    w2 = w[:, b : 2 * b]
    a_pair = w[:, 2 * b : 2 * b + b // 2]
    m4_sub = w[:, 2 * b + b // 2 : 2 * b + b // 2 + c]

    h = (w0 >> np.uint32(31)) & np.uint32(1)
    z_lsb_31 = w0 & np.uint32(0x7FFFFFFF)
    a = np.stack([a_pair & np.uint32(0xFFFF), (a_pair >> np.uint32(16)) & np.uint32(0xFFFF)], axis=-1).reshape(
        n_vecs, b
    )
    m = np.stack(
        [
            m4_sub & np.uint32(31),
            (m4_sub >> np.uint32(5)) & np.uint32(31),
            (m4_sub >> np.uint32(10)) & np.uint32(31),
            (m4_sub >> np.uint32(15)) & np.uint32(31),
        ],
        axis=-1,
    ).reshape(n_vecs, b)
    q6 = np.stack(
        [(m4_sub >> np.uint32(20)) & np.uint32(0x3F), (m4_sub >> np.uint32(26)) & np.uint32(0x3F)],
        axis=-1,
    ).reshape(n_vecs, b // 2)

    c_mask = tables["rm_lo"][a & np.uint32(0xFF)] ^ tables["rm_hi"][(a >> np.uint32(8)) & np.uint32(0xFF)]
    u_m = tables["u_tab"][m]
    b_mask = c_mask ^ u_m
    p_mask = np.uint32(tables["p_mask"])
    t_par = ((p_mask >> m) & np.uint32(1)) ^ (_l5_popcount_u32(c_mask & u_m) & np.uint32(1))
    z31_bit = (_l5_popcount_u32(z_lsb_31) & np.uint32(1)) ^ t_par
    z_lsb = z_lsb_31 | (z31_bit << np.uint32(31))

    shifts = np.arange(L5_DIM, dtype=np.uint32)
    b_bits = ((b_mask[..., None] >> shifts) & np.uint32(1)).astype(np.int16)
    z_bits = ((z_lsb[..., None] >> shifts) & np.uint32(1)).astype(np.uint8)
    z_bits |= (((w2[..., None] >> shifts) & np.uint32(1)).astype(np.uint8) << np.uint8(1))
    p_int = h.astype(np.int16)[..., None] + np.int16(2) * b_bits + np.int16(4) * z_bits.astype(np.int16)
    return (
        p_int,
        z_bits,
        h.astype(np.uint8),
        m.astype(np.uint8),
        a.astype(np.uint16),
        q6.astype(np.uint8),
    )


def dequantize_l5_r4(
    packed: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    dim: int | None = None,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize `.vpack v3` `l5_r4` codes -> `(d_hat [N, D] f32, bias_f32 [N])`."""
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    n_vecs = int(packed.shape[0])
    inferred_dim = (int(packed.shape[1]) // L5_R4_WORDS_PER_128D) * 128
    d = validate_v3_dim(inferred_dim if dim is None else dim)
    if n_vecs == 0:
        return np.empty((0, d), dtype=np.float32), np.empty((0,), dtype=np.float32)

    p_int, z_bits, _, _, _, sg6 = unpack_l5_r4_codes_np(packed, dim=d)
    lut = l5_r4_subgain_lut(spec.mode)
    g64 = lut[sg6]  # [N, B // 2]
    g_blk = np.repeat(g64, 2, axis=-1)  # [N, B]
    if not spec.dual_grid:
        sh0 = np.float32(l5_r4_shift_base(symmetric))
        y_blk = p_int.astype(np.float32) + sh0  # [N, B, 32]
    else:
        m1_blk = np.repeat(((sg6 >> np.uint8(5)) & np.uint8(1)) != 0, 2, axis=-1)
        cz1_blk = np.where(m1_blk, np.float32(spec.c_z1_mode1), np.float32(spec.c_z1_mode0))
        sh0_blk = np.where(
            m1_blk,
            np.float32(l5_r4_shift_base(True, c_z1=spec.c_z1_mode1)),
            np.float32(l5_r4_shift_base(True, c_z1=spec.c_z1_mode0)),
        )
        z1_bits = ((z_bits >> np.uint8(1)) & np.uint8(1)).astype(np.float32)
        # Exact algebraic identity: h + 2*b + 4*z0 + cz1*z1 == p_int + (cz1 - 8)*z1
        y_blk = sh0_blk[..., None] + p_int.astype(np.float32) + (cz1_blk[..., None] - np.float32(8.0)) * z1_bits
    y_scaled = (y_blk * g_blk[..., None]).reshape(n_vecs, d)
    scales = scale_bias_f16[:, 0].astype(np.float32)
    biases = scale_bias_f16[:, 1].astype(np.float32)
    return np.ascontiguousarray(y_scaled * scales[:, None], dtype=np.float32), np.ascontiguousarray(
        biases, dtype=np.float32
    )


def _fht_last_axis_np(a: np.ndarray) -> np.ndarray:
    """In-place-style exact unnormalized Fast Hadamard Transform along last axis (power-of-2)."""
    h = np.array(a, dtype=np.float32, copy=True)
    n = int(h.shape[-1])
    step = 1
    while step < n:
        h = h.reshape(*h.shape[:-1], n // (2 * step), 2, step)
        u = h[..., 0, :]
        v = h[..., 1, :]
        h = np.stack([u + v, u - v], axis=-2).reshape(*a.shape)
        step *= 2
    return h


def _encode_l5_r4_blocks_cpu(
    v_scaled: np.ndarray,
    x_raw: np.ndarray,
    *,
    l1: int = 4,
    l2: int = 2,
    symmetric: bool = True,
    c_z1: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy 2-level Plotkin-Dumer L_5 R=4 block encoder (100% certified L_5 parity).

    Supports both uniform `c_z1=8.0` and warped overlapping-MSB bitplane weights (`c_z1 in {5.5, 6.5, 7.5}`).
    Returns `(z_tilde [M,32] u8, h [M] u8, m [M] u8, rm_msg [M] u16, xy [M] f32, yy [M] f32)`.
    """
    m_total = int(v_scaled.shape[0])
    tables = _l5_vpack_tables()
    u_bin = tables["u_bin"]  # (32, 32)
    u_masks = tables["u_tab"]  # (32,)
    p_bits = tables["p_bits"].astype(np.uint32)  # (32,)
    rm14_mask = tables["rm14_mask"]  # (32,)
    rm14_bin = tables["rm14_bin"]  # (32, 16)
    rm13_mask = tables["rm13_mask"]  # (16,)
    rm13_bin = tables["rm13_bin"]  # (16, 8)

    cz1_f = np.float32(c_z1)
    is_warped = float(c_z1) != 8.0
    sh_base = np.float32(l5_r4_shift_base(symmetric, c_z1=c_z1))
    z_hi = np.float32(3.0)
    inf = np.float32(1e30)
    shifts32 = np.arange(32, dtype=np.uint32)
    shifts8 = np.arange(8, dtype=np.uint32)

    out_z = np.empty((m_total, 32), dtype=np.uint8)
    out_h = np.empty((m_total,), dtype=np.uint8)
    out_m = np.empty((m_total,), dtype=np.uint8)
    out_a = np.empty((m_total,), dtype=np.uint16)
    out_xy = np.empty((m_total,), dtype=np.float32)
    out_yy = np.empty((m_total,), dtype=np.float32)

    chunk_m = 256
    for st in range(0, m_total, chunk_m):
        ed = min(st + chunk_m, m_total)
        mc = ed - st
        v_my = v_scaled[st:ed].astype(np.float32, copy=False) - sh_base
        xr = x_raw[st:ed].astype(np.float32, copy=False)

        best_err = np.full((mc, 32), inf, dtype=np.float32)
        best_h = np.zeros((mc, 32), dtype=np.uint8)
        best_cmask = np.zeros((mc, 32), dtype=np.uint32)
        best_fidx = np.full((mc, 32), -1, dtype=np.int32)

        z0_arr = np.empty((2, mc, 32), dtype=np.int32)
        z1_arr = np.empty((2, mc, 32), dtype=np.int32)
        s0_arr = np.empty((2, mc, 32), dtype=np.int32)
        s1_arr = np.empty((2, mc, 32), dtype=np.int32)

        for h in (0, 1):
            y = v_my - np.float32(h)
            if not is_warped:
                u0 = np.float32(0.25) * y
                u1 = u0 - np.float32(0.5)
                z0f = np.clip(np.rint(u0), np.float32(0.0), z_hi)
                z1f = np.clip(np.rint(u1), np.float32(0.0), z_hi)
                res0 = np.float32(4.0) * z0f - y
                res1 = (np.float32(2.0) + np.float32(4.0) * z1f) - y
                e0 = res0 * res0
                e1 = res1 * res1

                c0_p = np.where(z0f + np.float32(1.0) <= z_hi, np.float32(16.0) + np.float32(8.0) * res0, inf)
                c0_m = np.where(z0f - np.float32(1.0) >= np.float32(0.0), np.float32(16.0) - np.float32(8.0) * res0, inf)
                u0_p = c0_p <= c0_m
                d0 = np.where(u0_p, c0_p, c0_m)

                c1_p = np.where(z1f + np.float32(1.0) <= z_hi, np.float32(16.0) + np.float32(8.0) * res1, inf)
                c1_m = np.where(z1f - np.float32(1.0) >= np.float32(0.0), np.float32(16.0) - np.float32(8.0) * res1, inf)
                u1_p = c1_p <= c1_m
                d1 = np.where(u1_p, c1_p, c1_m)

                z0i = z0f.astype(np.int32)
                z1i = z1f.astype(np.int32)
                z0_arr[h] = z0i
                z1_arr[h] = z1i
                s0_arr[h] = np.where(u0_p, np.int32(1), np.int32(-1))
                s1_arr[h] = np.where(u1_p, np.int32(1), np.int32(-1))
            else:
                cz1_p4 = np.float32(4.0) + cz1_f
                # b = 0: z in {0, 1, 2, 3} -> values {0, 4, cz1, 4 + cz1}
                e00 = y * y
                e02 = (cz1_f - y) ** 2
                e01 = (np.float32(4.0) - y) ** 2
                e03 = (cz1_p4 - y) ** 2
                ev0 = np.minimum(e00, e02)
                zev0 = np.where(e00 <= e02, np.int32(0), np.int32(2))
                od0 = np.minimum(e01, e03)
                zod0 = np.where(e01 <= e03, np.int32(1), np.int32(3))
                pick_ev0 = ev0 <= od0
                e0 = np.where(pick_ev0, ev0, od0)
                d0 = np.abs(od0 - ev0)
                z0i = np.where(pick_ev0, zev0, zod0)
                z0_alt = np.where(pick_ev0, zod0, zev0)

                # b = 1: y1 = y - 2.0
                y1 = y - np.float32(2.0)
                e10 = y1 * y1
                e12 = (cz1_f - y1) ** 2
                e11 = (np.float32(4.0) - y1) ** 2
                e13 = (cz1_p4 - y1) ** 2
                ev1 = np.minimum(e10, e12)
                zev1 = np.where(e10 <= e12, np.int32(0), np.int32(2))
                od1 = np.minimum(e11, e13)
                zod1 = np.where(e11 <= e13, np.int32(1), np.int32(3))
                pick_ev1 = ev1 <= od1
                e1 = np.where(pick_ev1, ev1, od1)
                d1 = np.abs(od1 - ev1)
                z1i = np.where(pick_ev1, zev1, zod1)
                z1_alt = np.where(pick_ev1, zod1, zev1)

                z0_arr[h] = z0i
                z1_arr[h] = z1i
                # Store exact alternate z directly in s0_arr/s1_arr when warped
                s0_arr[h] = z0_alt
                s1_arr[h] = z1_alt

            diff = np.float32(0.5) * (e1 - e0)
            p0_mask = np.sum((z0i.astype(np.uint32) & np.uint32(1)) << shifts32[None, :], axis=-1, dtype=np.uint32)
            p1_mask = np.sum((z1i.astype(np.uint32) & np.uint32(1)) << shifts32[None, :], axis=-1, dtype=np.uint32)
            dp_mask = p0_mask ^ p1_mask

            mu = dp_mask[:, None] ^ u_masks[None, :]
            pi_m = (
                _l5_popcount_u32(p0_mask)[:, None]
                ^ p_bits[None, :]
                ^ _l5_popcount_u32(u_masks[None, :] & dp_mask[:, None])
            ) & np.uint32(1)

            xd = np.where(u_bin[None, :, :] == 1, -diff[:, None, :], diff[:, None, :])  # (mc, 32, 32)
            a1 = xd[:, :, :16]
            b1 = xd[:, :, 16:]
            dv = np.where(a1 * b1 < np.float32(0.0), np.float32(-1.0), np.float32(1.0)) * np.minimum(
                np.abs(a1), np.abs(b1)
            )
            dv_fht = _fht_last_axis_np(dv)
            abs_dv = np.abs(dv_fht)
            if l1 == 1:
                k1_all = np.argmax(abs_dv, axis=-1, keepdims=True)
            else:
                k1_all = np.argpartition(-abs_dv, l1 - 1, axis=-1)[:, :, :l1]

            for i1 in range(l1):
                bk = k1_all[:, :, i1].astype(np.uint32)
                v1 = np.take_along_axis(dv_fht, bk[..., None], axis=-1)[..., 0]
                ba0 = (v1 < np.float32(0.0)).astype(np.uint32)
                idx1 = (bk << np.uint32(1)) | ba0
                vm16 = rm14_mask[idx1]
                vm16_b = rm14_bin[idx1]
                du = a1 + np.where(vm16_b == 1, -b1, b1)

                a2 = du[:, :, :8]
                b2 = du[:, :, 8:]
                dv2 = np.where(a2 * b2 < np.float32(0.0), np.float32(-1.0), np.float32(1.0)) * np.minimum(
                    np.abs(a2), np.abs(b2)
                )
                dv2_fht = _fht_last_axis_np(dv2)
                abs_dv2 = np.abs(dv2_fht)
                if l2 == 1:
                    k2_all = np.argmax(abs_dv2, axis=-1, keepdims=True)
                else:
                    k2_all = np.argpartition(-abs_dv2, l2 - 1, axis=-1)[:, :, :l2]

                for i2 in range(l2):
                    bk2 = k2_all[:, :, i2].astype(np.uint32)
                    v2 = np.take_along_axis(dv2_fht, bk2[..., None], axis=-1)[..., 0]
                    ba2 = (v2 < np.float32(0.0)).astype(np.uint32)
                    idx2 = (bk2 << np.uint32(1)) | ba2
                    vm8 = rm13_mask[idx2]
                    vm8_b = rm13_bin[idx2]
                    du2 = a2 + np.where(vm8_b == 1, -b2, b2)

                    u8_bits = (du2 < np.float32(0.0)).astype(np.uint32)
                    odd = (np.sum(u8_bits, axis=-1) & np.uint32(1)) != 0
                    min_i = np.argmin(np.abs(du2), axis=-1)
                    u8 = np.sum(u8_bits << shifts8[None, None, :], axis=-1, dtype=np.uint32)
                    u8 = np.where(odd, u8 ^ (np.uint32(1) << min_i.astype(np.uint32)), u8)

                    c_left = u8 | ((u8 ^ vm8) << np.uint32(8))
                    c_mask = c_left | ((c_left ^ vm16) << np.uint32(16))
                    b_mask = c_mask ^ u_masks[None, :]
                    b_bits = (b_mask[..., None] >> shifts32[None, None, :]) & np.uint32(1)
                    e_cand = np.sum(np.where(b_bits == 1, e1[:, None, :], e0[:, None, :]), axis=-1)
                    nf = pi_m ^ (_l5_popcount_u32(c_mask & mu) & np.uint32(1))

                    d_cand = np.where(b_bits == 1, d1[:, None, :], d0[:, None, :])
                    fidx_raw = np.argmin(d_cand, axis=-1).astype(np.int32)
                    d_min = np.take_along_axis(d_cand, fidx_raw[..., None], axis=-1)[..., 0]
                    e_tot = np.where(nf != 0, e_cand + d_min, e_cand)
                    fidx_tot = np.where(nf != 0, fidx_raw, np.int32(-1))

                    better = e_tot < best_err
                    best_err = np.where(better, e_tot, best_err)
                    best_h = np.where(better, np.uint8(h), best_h)
                    best_cmask = np.where(better, c_mask, best_cmask)
                    best_fidx = np.where(better, fidx_tot, best_fidx)

        win_m = np.argmin(best_err, axis=-1)
        row_ar = np.arange(mc)
        win_h = best_h[row_ar, win_m]
        win_cm = best_cmask[row_ar, win_m]
        win_fi = best_fidx[row_ar, win_m]
        win_bm = win_cm ^ u_masks[win_m]
        win_b = ((win_bm[:, None] >> shifts32[None, :]) & np.uint32(1)).astype(np.int32)

        z0_sel = z0_arr[win_h, row_ar]
        z1_sel = z1_arr[win_h, row_ar]
        s0_sel = s0_arr[win_h, row_ar]
        s1_sel = s1_arr[win_h, row_ar]
        my_z = np.where(win_b == 1, z1_sel, z0_sel)
        has_flip = win_fi >= 0
        if bool(np.any(has_flip)):
            fi_rows = row_ar[has_flip]
            fi_cols = win_fi[has_flip]
            step_or_alt = np.where(
                win_b[fi_rows, fi_cols] == 1, s1_sel[fi_rows, fi_cols], s0_sel[fi_rows, fi_cols]
            )
            if not is_warped:
                my_z[fi_rows, fi_cols] += step_or_alt
            else:
                my_z[fi_rows, fi_cols] = step_or_alt

        if not is_warped:
            my_y = (
                win_h.astype(np.float32)[:, None]
                + np.float32(2.0) * win_b.astype(np.float32)
                + np.float32(4.0) * my_z.astype(np.float32)
            ) + sh_base
        else:
            my_y = (
                sh_base
                + win_h.astype(np.float32)[:, None]
                + np.float32(2.0) * win_b.astype(np.float32)
                + np.float32(4.0) * (my_z & np.int32(1)).astype(np.float32)
                + cz1_f * ((my_z >> np.int32(1)) & np.int32(1)).astype(np.float32)
            )
        out_z[st:ed] = my_z.astype(np.uint8)
        out_h[st:ed] = win_h.astype(np.uint8)
        out_m[st:ed] = win_m.astype(np.uint8)
        out_a[st:ed] = _c_mask_to_rm_msg_np(win_cm).astype(np.uint16)
        out_xy[st:ed] = np.sum(xr * my_y, axis=-1, dtype=np.float32)
        out_yy[st:ed] = np.sum(my_y * my_y, axis=-1, dtype=np.float32)

    return out_z, out_h, out_m, out_a, out_xy, out_yy


_L5_METAL_ENC_HEADER_CACHE: str | None = None


def _build_l5_r4_encoder_header() -> str:
    global _L5_METAL_ENC_HEADER_CACHE
    if _L5_METAL_ENC_HEADER_CACHE is not None:
        return _L5_METAL_ENC_HEADER_CACHE

    tables = _l5_vpack_tables()
    u_masks_str = ", ".join(f"0x{int(x):08x}u" for x in tables["u_tab"])
    rm14_str = ", ".join(f"0x{int(x):04x}u" for x in tables["rm14_mask"])
    rm13_str = ", ".join(f"0x{int(x):02x}u" for x in tables["rm13_mask"])
    p_bits_mask = int(tables["p_mask"])

    _L5_METAL_ENC_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;

constant uint U_MASKS[32] = {{ {u_masks_str} }};
constant uint P_BITS_MASK = 0x{p_bits_mask:08x}u;
constant ushort RM14_MASK16[32] = {{ {rm14_str} }};
constant uchar RM13_MASK8[16] = {{ {rm13_str} }};

inline uint c_mask_to_rm_msg(uint c_mask) {{
    uint anf = c_mask;
    anf ^= (anf & 0x55555555u) << 1;
    anf ^= (anf & 0x33333333u) << 2;
    anf ^= (anf & 0x0F0F0F0Fu) << 4;
    anf ^= (anf & 0x00FF00FFu) << 8;
    anf ^= (anf & 0x0000FFFFu) << 16;
    uint msg = 0u;
    msg |= ((anf >>  0u) & 1u) <<  0u;
    msg |= ((anf >>  1u) & 1u) <<  1u;
    msg |= ((anf >>  2u) & 1u) <<  2u;
    msg |= ((anf >>  4u) & 1u) <<  3u;
    msg |= ((anf >>  8u) & 1u) <<  4u;
    msg |= ((anf >> 16u) & 1u) <<  5u;
    msg |= ((anf >>  3u) & 1u) <<  6u;
    msg |= ((anf >>  5u) & 1u) <<  7u;
    msg |= ((anf >>  9u) & 1u) <<  8u;
    msg |= ((anf >> 17u) & 1u) <<  9u;
    msg |= ((anf >>  6u) & 1u) << 10u;
    msg |= ((anf >> 10u) & 1u) << 11u;
    msg |= ((anf >> 18u) & 1u) << 12u;
    msg |= ((anf >> 12u) & 1u) << 13u;
    msg |= ((anf >> 20u) & 1u) << 14u;
    msg |= ((anf >> 24u) & 1u) << 15u;
    return msg;
}}

inline void fht8_f32(thread float a[8]) {{
    float t0, t1;
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {{ t0 = a[i]; t1 = a[i+1u]; a[i] = t0 + t1; a[i+1u] = t0 - t1; }}
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {{
        t0 = a[i]; t1 = a[i+2u]; a[i] = t0 + t1; a[i+2u] = t0 - t1;
        t0 = a[i+1u]; t1 = a[i+3u]; a[i+1u] = t0 + t1; a[i+3u] = t0 - t1;
    }}
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {{ t0 = a[i]; t1 = a[i+4u]; a[i] = t0 + t1; a[i+4u] = t0 - t1; }}
}}

inline void fht16_f32(thread float a[16]) {{
    float t0, t1;
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 2u) {{ t0 = a[i]; t1 = a[i+1u]; a[i] = t0 + t1; a[i+1u] = t0 - t1; }}
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 4u) {{
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {{ t0 = a[i+j]; t1 = a[i+j+2u]; a[i+j] = t0 + t1; a[i+j+2u] = t0 - t1; }}
    }}
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 8u) {{
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {{ t0 = a[i+j]; t1 = a[i+j+4u]; a[i+j] = t0 + t1; a[i+j+4u] = t0 - t1; }}
    }}
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {{ t0 = a[j]; t1 = a[j+8u]; a[j] = t0 + t1; a[j+8u] = t0 - t1; }}
}}

inline float minsum_comb(float a, float b) {{
    float s = (a * b < 0.0f) ? -1.0f : 1.0f;
    return s * min(fabs(a), fabs(b));
}}

inline float compute_dmin_tg(
    uint b_mask, const threadgroup float* d0_tg, const threadgroup float* d1_tg, thread int& flip_idx_out
) {{
    float dmin = INFINITY;
    int fidx = 0;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        float dv = ((b_mask >> i) & 1u) ? d1_tg[i] : d0_tg[i];
        if (dv < dmin) {{ dmin = dv; fidx = int(i); }}
    }}
    flip_idx_out = fidx;
    return dmin;
}}

inline float compute_exact_e_tg(
    uint b_mask, const threadgroup float* e0_tg, const threadgroup float* e1_tg
) {{
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        s += ((b_mask >> i) & 1u) ? e1_tg[i] : e0_tg[i];
    }}
    return s;
}}
"""
    return _L5_METAL_ENC_HEADER_CACHE


@lru_cache(maxsize=8)
def _build_l5_r4_block_encoder_kernel(l1: int = 4, l2: int = 2) -> Any:
    """Fused 32D L_5 R=4 Plotkin-Dumer Metal block encoder (`B2_4x2` / `B2_1x1`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = f"""
    constexpr uint NUM_SG = 4u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_blks_total = params[0];
    uint blks_per_norm = params[1];
    float z_hi = float(params[2]);
    float shift_base = as_type<float>(params[3]);
    float alpha = as_type<float>(params[4]);

    uint tid = thread_position_in_grid.x;
    uint blk_id = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (blk_id >= n_blks_total) return;

    float x_raw = x_in[(size_t)blk_id * 32u + lane];
    uint norm_id = blk_id / blks_per_norm;
    float scale_in = alpha * inv_rms[norm_id];
    float v_my = x_raw * scale_in - shift_base;

    uchar z0_h[2], z1_h[2];
    char s0_h[2], s1_h[2];

    float best_err = INFINITY;
    uint best_h = 0u;
    uint best_cmask = 0u;
    int best_fidx = -1;

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

    for (uint h = 0u; h < 2u; ++h) {{
        float y = v_my - float(h);
        float u0 = 0.25f * y;
        float u1 = u0 - 0.5f;
        float z0f = clamp(metal::rint(u0), 0.0f, z_hi);
        float z1f = clamp(metal::rint(u1), 0.0f, z_hi);
        float res0 = 4.0f * z0f - y;
        float res1 = (2.0f + 4.0f * z1f) - y;
        float e0_my = res0 * res0;
        float e1_my = res1 * res1;

        float c0_p = (z0f + 1.0f <= z_hi) ? (16.0f + 8.0f * res0) : INFINITY;
        float c0_m = (z0f - 1.0f >= 0.0f) ? (16.0f - 8.0f * res0) : INFINITY;
        bool u0_p = (c0_p <= c0_m);
        float d0_my = u0_p ? c0_p : c0_m;

        float c1_p = (z1f + 1.0f <= z_hi) ? (16.0f + 8.0f * res1) : INFINITY;
        float c1_m = (z1f - 1.0f >= 0.0f) ? (16.0f - 8.0f * res1) : INFINITY;
        bool u1_p = (c1_p <= c1_m);
        float d1_my = u1_p ? c1_p : c1_m;

        uchar z0i = uchar(int(z0f));
        uchar z1i = uchar(int(z1f));
        z0_h[h] = z0i;
        z1_h[h] = z1i;
        s0_h[h] = u0_p ? char(1) : char(-1);
        s1_h[h] = u1_p ? char(1) : char(-1);

        tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
        tg_e0[sg][lane] = e0_my;
        tg_e1[sg][lane] = e1_my;
        tg_d0[sg][lane] = d0_my;
        tg_d1[sg][lane] = d1_my;

        float base = simd_sum(0.5f * (e0_my + e1_my));
        float d_lo = simd_min(min(d0_my, d1_my));
        uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
        uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint dp_mask = p0_mask ^ p1_mask;
        uint mu = dp_mask ^ um;
        uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);

        float shared_best = simd_min(best_err);
        float eps = max(2e-3f, 2e-4f * base);
        uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

        float xd[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {{
            xd[i] = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
        }}

        float dv[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {{
            dv[i] = minsum_comb(xd[i], xd[i + 16u]);
        }}
        fht16_f32(dv);

        uint picked1 = 0u;
        for (uint l1_i = 0u; l1_i < {l1}u; ++l1_i) {{
            float bv = -1.0f;
            uint bk = 0u;
            uint ba0 = 0u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {{
                if ((picked1 & (1u << k)) == 0u) {{
                    float av = fabs(dv[k]);
                    if (av > bv) {{ bv = av; bk = k; ba0 = (dv[k] < 0.0f) ? 1u : 0u; }}
                }}
            }}
            picked1 |= (1u << bk);
            uint vm16 = uint(RM14_MASK16[(bk << 1u) | ba0]);
            float du[16];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {{
                du[i] = xd[i] + (((vm16 >> i) & 1u) ? -xd[i + 16u] : xd[i + 16u]);
            }}

            float dv2[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {{
                dv2[i] = minsum_comb(du[i], du[i + 8u]);
            }}
            fht8_f32(dv2);

            uint picked2 = 0u;
            for (uint l2_i = 0u; l2_i < {l2}u; ++l2_i) {{
                float bv2 = -1.0f;
                uint bk2 = 0u;
                uint ba2 = 0u;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {{
                    if ((picked2 & (1u << k)) == 0u) {{
                        float av = fabs(dv2[k]);
                        if (av > bv2) {{ bv2 = av; bk2 = k; ba2 = (dv2[k] < 0.0f) ? 1u : 0u; }}
                    }}
                }}
                picked2 |= (1u << bk2);
                uint vm8 = uint(RM13_MASK8[(bk2 << 1u) | ba2]);

                float du2[8];
                uint u8 = 0u;
                float min_a = INFINITY;
                uint min_i = 0u;
                float corr = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {{
                    float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
                    du2[i] = val;
                    if (val < 0.0f) u8 |= (1u << i);
                    float av = fabs(val);
                    corr += av;
                    if (av < min_a) {{ min_a = av; min_i = i; }}
                }}
                if (popcount(u8) & 1u) {{
                    u8 ^= (1u << min_i);
                    corr -= 2.0f * min_a;
                }}
                float e_unc = base - corr;
                if (e_unc >= shared_best + eps) continue;

                uint cL = u8 | ((u8 ^ vm8) << 8u);
                uint c_mask = cL | ((cL ^ vm16) << 16u);
                uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                if (nf == 0u) {{
                    float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                    if (e < best_err) {{
                        best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                        if (e < shared_best) shared_best = e;
                    }}
                }} else {{
                    if (e_unc + d_lo < shared_best + eps) {{
                        uint b_mask = c_mask ^ um;
                        int fidx = -1;
                        float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                        if (e < best_err) {{
                            best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                            if (e < shared_best) shared_best = e;
                        }}
                    }}
                    if (par_toggle != 0u && par_toggle != 0xFFu) {{
                        float c1 = INFINITY, c0 = INFINITY;
                        uint i1 = 0u, i0 = 0u;
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {{
                            float cf = 2.0f * (((u8 >> i) & 1u) ? -du2[i] : du2[i]);
                            if ((par_toggle >> i) & 1u) {{ if (cf < c1) {{ c1 = cf; i1 = i; }} }}
                            else                        {{ if (cf < c0) {{ c0 = cf; i0 = i; }} }}
                        }}
                        float e_alt = e_unc + c1 + c0;
                        if (e_alt < shared_best + eps) {{
                            uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                            uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                            uint cMa = cLa | ((cLa ^ vm16) << 16u);
                            float ea = compute_exact_e_tg(cMa ^ um, tg_e0[sg], tg_e1[sg]);
                            if (ea < best_err) {{
                                best_err = ea; best_h = h; best_cmask = cMa; best_fidx = -1;
                                if (ea < shared_best) shared_best = ea;
                            }}
                        }}
                    }}
                }}
            }}
            if ({l1}u >= 4u) {{
                shared_best = simd_min(best_err);
            }}
        }}
    }}

    float g_min_err = simd_min(best_err);
    uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);

    uint win_h = simd_shuffle(best_h, win_lane);
    uint win_cmask = simd_shuffle(best_cmask, win_lane);
    int win_fidx = simd_shuffle(best_fidx, win_lane);

    uint win_bmask = win_cmask ^ U_MASKS[win_lane];
    uint my_b = (win_bmask >> lane) & 1u;
    int my_z = int(my_b ? z1_h[win_h] : z0_h[win_h]);
    if (int(lane) == win_fidx) {{
        my_z += int(my_b ? s1_h[win_h] : s0_h[win_h]);
    }}

    float my_y = float(int(win_h) + 2 * int(my_b) + 4 * my_z) + shift_base;
    float xy_blk = simd_sum(x_raw * my_y);
    float yy_blk = simd_sum(my_y * my_y);

    uint z_lsb_31 = simd_or((((uint(my_z) & 1u) != 0u) && (lane < 31u)) ? (1u << lane) : 0u);
    uint z_msb_32 = simd_or((((uint(my_z) >> 1u) & 1u) != 0u) ? (1u << lane) : 0u);

    if (lane == 0u) {{
        uint rm_msg = c_mask_to_rm_msg(win_cmask);
        out_w0[blk_id] = z_lsb_31 | ((win_h & 1u) << 31u);
        out_w1[blk_id] = (rm_msg & 0xFFFFu) | ((win_lane & 31u) << 16u);
        out_w2[blk_id] = z_msb_32;
        out_stats[(size_t)blk_id * 2u] = xy_blk;
        out_stats[(size_t)blk_id * 2u + 1u] = yy_blk;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_blkenc_b2_{l1}x{l2}",
        input_names=["x_in", "inv_rms", "params"],
        output_names=["out_w0", "out_w1", "out_w2", "out_stats"],
        source=src,
        header=_build_l5_r4_encoder_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _build_l5_r4_pack_finalize_kernel(dim: int) -> Any:
    """Single-launch GPU finalizer: per-64D 6-bit sub-gain + FP16 (scale, bias) + 11 u32/128D pack."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    g = b // 2
    c = b // 4
    out_words = c * L5_R4_WORDS_PER_128D
    src = f"""
    uint N = params[0];
    uint n = thread_position_in_grid.x;
    if (n >= N) return;
    auto w0_row = w0_in + (size_t)n * {b}u;
    auto w1_row = w1_in + (size_t)n * {b}u;
    auto w2_row = w2_in + (size_t)n * {b}u;
    auto st = stats_in + (size_t)n * {2 * b}u;

    float log_sum = 0.0f;
    float s_g[{g}];
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float xy = st[(gi * 2u) * 2u] + st[(gi * 2u + 1u) * 2u];
        float yy = st[(gi * 2u) * 2u + 1u] + st[(gi * 2u + 1u) * 2u + 1u];
        float sgv = (yy > 1e-12f && xy > 0.0f) ? (xy / yy) : 1e-6f;
        s_g[gi] = sgv;
        log_sum += log2(max(sgv, 1e-7f));
    }}
    float log_ref = log_sum / float({g}u);
    float sum_gxy = 0.0f, sum_g2yy = 0.0f;
    uint q_g[{g}];
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float lrat = log2(max(s_g[gi], 1e-7f)) - log_ref;
        int qi = clamp(int(metal::rint(32.0f + 24.0f * lrat)), 0, 63);
        q_g[gi] = uint(qi);
        float gf = exp2(float(qi - 32) / 24.0f);
        float xy = st[(gi * 2u) * 2u] + st[(gi * 2u + 1u) * 2u];
        float yy = st[(gi * 2u) * 2u + 1u] + st[(gi * 2u + 1u) * 2u + 1u];
        sum_gxy += gf * xy;
        sum_g2yy += (gf * gf) * yy;
    }}
    float s_opt = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 0.0f;
    half s_h = half(s_opt);
    float sf = float(s_h);
    half b_h = half(-0.5f * sf * sf * sum_g2yy);

    device uint* row = codes_out + (size_t)n * {out_words}u;
    #pragma unroll
    for (uint bi = 0u; bi < {b}u; ++bi) {{
        row[bi] = w0_row[bi];
        row[{b}u + bi] = w2_row[bi];
    }}
    #pragma unroll
    for (uint pi = 0u; pi < {b // 2}u; ++pi) {{
        uint a0 = w1_row[pi * 2u] & 0xFFFFu;
        uint a1 = w1_row[pi * 2u + 1u] & 0xFFFFu;
        row[{2 * b}u + pi] = a0 | (a1 << 16u);
    }}
    #pragma unroll
    for (uint ci = 0u; ci < {c}u; ++ci) {{
        uint m0 = (w1_row[ci * 4u + 0u] >> 16u) & 31u;
        uint m1 = (w1_row[ci * 4u + 1u] >> 16u) & 31u;
        uint m2 = (w1_row[ci * 4u + 2u] >> 16u) & 31u;
        uint m3 = (w1_row[ci * 4u + 3u] >> 16u) & 31u;
        row[{2 * b + b // 2}u + ci] =
            m0 | (m1 << 5u) | (m2 << 10u) | (m3 << 15u) | (q_g[ci * 2u] << 20u) | (q_g[ci * 2u + 1u] << 26u);
    }}
    sb_out[(size_t)n * 2u] = s_h;
    sb_out[(size_t)n * 2u + 1u] = b_h;
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_packfin_d{d}",
        input_names=["w0_in", "w1_in", "w2_in", "stats_in", "params"],
        output_names=["codes_out", "sb_out"],
        source=src,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _build_l5_r4_warped_block_encoder_kernel(l1: int = 4, l2: int = 2) -> Any:
    """Fused 32D warped-`c_z1` L_5 R=4 Plotkin-Dumer Metal block encoder (`fs-mlla`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = f"""
    constexpr uint NUM_SG = 4u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_blks_total = params[0];
    uint blks_per_norm = params[1];
    float shift_base = as_type<float>(params[2]);
    float alpha = as_type<float>(params[3]);
    float cz1 = as_type<float>(params[4]);
    float cz1_p4 = 4.0f + cz1;

    uint tid = thread_position_in_grid.x;
    uint blk_id = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (blk_id >= n_blks_total) return;

    float x_raw = x_in[(size_t)blk_id * 32u + lane];
    uint norm_id = blk_id / blks_per_norm;
    float scale_in = alpha * inv_rms[norm_id];
    float v_my = x_raw * scale_in - shift_base;

    uchar z0_h[2], z1_h[2], z0_alt_h[2], z1_alt_h[2];

    float best_err = INFINITY;
    uint best_h = 0u;
    uint best_cmask = 0u;
    int best_fidx = -1;

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

    for (uint h = 0u; h < 2u; ++h) {{
        float y0 = v_my - float(h);
        float r00 = 0.0f - y0,   e00 = r00 * r00;
        float r02 = cz1 - y0,    e02 = r02 * r02;
        float r01 = 4.0f - y0,   e01 = r01 * r01;
        float r03 = cz1_p4 - y0, e03 = r03 * r03;
        float ev0 = (e00 <= e02) ? e00 : e02;
        uchar zev0 = (e00 <= e02) ? uchar(0) : uchar(2);
        float od0 = (e01 <= e03) ? e01 : e03;
        uchar zod0 = (e01 <= e03) ? uchar(1) : uchar(3);
        bool pick_ev0 = (ev0 <= od0);
        float e0_my = pick_ev0 ? ev0 : od0;
        float d0_my = pick_ev0 ? (od0 - ev0) : (ev0 - od0);
        uchar z0i = pick_ev0 ? zev0 : zod0;
        uchar z0a = pick_ev0 ? zod0 : zev0;

        float y1 = y0 - 2.0f;
        float r10 = 0.0f - y1,   e10 = r10 * r10;
        float r12 = cz1 - y1,    e12 = r12 * r12;
        float r11 = 4.0f - y1,   e11 = r11 * r11;
        float r13 = cz1_p4 - y1, e13 = r13 * r13;
        float ev1 = (e10 <= e12) ? e10 : e12;
        uchar zev1 = (e10 <= e12) ? uchar(0) : uchar(2);
        float od1 = (e11 <= e13) ? e11 : e13;
        uchar zod1 = (e11 <= e13) ? uchar(1) : uchar(3);
        bool pick_ev1 = (ev1 <= od1);
        float e1_my = pick_ev1 ? ev1 : od1;
        float d1_my = pick_ev1 ? (od1 - ev1) : (ev1 - od1);
        uchar z1i = pick_ev1 ? zev1 : zod1;
        uchar z1a = pick_ev1 ? zod1 : zev1;

        z0_h[h] = z0i; z1_h[h] = z1i;
        z0_alt_h[h] = z0a; z1_alt_h[h] = z1a;

        tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
        tg_e0[sg][lane] = e0_my;
        tg_e1[sg][lane] = e1_my;
        tg_d0[sg][lane] = d0_my;
        tg_d1[sg][lane] = d1_my;

        float base = simd_sum(0.5f * (e0_my + e1_my));
        float d_lo = simd_min(min(d0_my, d1_my));
        uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
        uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint dp_mask = p0_mask ^ p1_mask;
        uint mu = dp_mask ^ um;
        uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);

        float shared_best = simd_min(best_err);
        float eps = max(2e-3f, 2e-4f * base);
        uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

        float xd[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {{
            xd[i] = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
        }}
        float dv[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) dv[i] = minsum_comb(xd[i], xd[i + 16u]);
        fht16_f32(dv);

        uint picked1 = 0u;
        for (uint l1_i = 0u; l1_i < {l1}u; ++l1_i) {{
            float bv = -1.0f; uint bk = 0u; uint ba0 = 0u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {{
                if ((picked1 & (1u << k)) == 0u) {{
                    float av = fabs(dv[k]);
                    if (av > bv) {{ bv = av; bk = k; ba0 = (dv[k] < 0.0f) ? 1u : 0u; }}
                }}
            }}
            picked1 |= (1u << bk);
            uint vm16 = uint(RM14_MASK16[(bk << 1u) | ba0]);
            float du[16];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) du[i] = xd[i] + (((vm16 >> i) & 1u) ? -xd[i + 16u] : xd[i + 16u]);

            float dv2[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dv2[i] = minsum_comb(du[i], du[i + 8u]);
            fht8_f32(dv2);

            uint picked2 = 0u;
            for (uint l2_i = 0u; l2_i < {l2}u; ++l2_i) {{
                float bv2 = -1.0f; uint bk2 = 0u; uint ba2 = 0u;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {{
                    if ((picked2 & (1u << k)) == 0u) {{
                        float av = fabs(dv2[k]);
                        if (av > bv2) {{ bv2 = av; bk2 = k; ba2 = (dv2[k] < 0.0f) ? 1u : 0u; }}
                    }}
                }}
                picked2 |= (1u << bk2);
                uint vm8 = uint(RM13_MASK8[(bk2 << 1u) | ba2]);

                float du2[8]; uint u8 = 0u; float min_a = INFINITY; uint min_i = 0u; float corr = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {{
                    float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
                    du2[i] = val;
                    if (val < 0.0f) u8 |= (1u << i);
                    float av = fabs(val);
                    corr += av;
                    if (av < min_a) {{ min_a = av; min_i = i; }}
                }}
                if (popcount(u8) & 1u) {{ u8 ^= (1u << min_i); corr -= 2.0f * min_a; }}
                float e_unc = base - corr;
                if (e_unc >= shared_best + eps) continue;

                uint cL = u8 | ((u8 ^ vm8) << 8u);
                uint c_mask = cL | ((cL ^ vm16) << 16u);
                uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                if (nf == 0u) {{
                    float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                    if (e < best_err) {{
                        best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                        if (e < shared_best) shared_best = e;
                    }}
                }} else {{
                    if (e_unc + d_lo < shared_best + eps) {{
                        uint b_mask = c_mask ^ um;
                        int fidx = -1;
                        float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                        if (e < best_err) {{
                            best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                            if (e < shared_best) shared_best = e;
                        }}
                    }}
                    if (par_toggle != 0u && par_toggle != 0xFFu) {{
                        float c1 = INFINITY, c0 = INFINITY; uint i1 = 0u, i0 = 0u;
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {{
                            float cf = 2.0f * (((u8 >> i) & 1u) ? -du2[i] : du2[i]);
                            if ((par_toggle >> i) & 1u) {{ if (cf < c1) {{ c1 = cf; i1 = i; }} }}
                            else                        {{ if (cf < c0) {{ c0 = cf; i0 = i; }} }}
                        }}
                        float e_alt = e_unc + c1 + c0;
                        if (e_alt < shared_best + eps) {{
                            uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                            uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                            uint cMa = cLa | ((cLa ^ vm16) << 16u);
                            float ea = compute_exact_e_tg(cMa ^ um, tg_e0[sg], tg_e1[sg]);
                            if (ea < best_err) {{
                                best_err = ea; best_h = h; best_cmask = cMa; best_fidx = -1;
                                if (ea < shared_best) shared_best = ea;
                            }}
                        }}
                    }}
                }}
            }}
            if ({l1}u >= 4u) shared_best = simd_min(best_err);
        }}
    }}

    float g_min_err = simd_min(best_err);
    uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);

    uint win_h = simd_shuffle(best_h, win_lane);
    uint win_cmask = simd_shuffle(best_cmask, win_lane);
    int win_fidx = simd_shuffle(best_fidx, win_lane);

    uint win_bmask = win_cmask ^ U_MASKS[win_lane];
    uint my_b = (win_bmask >> lane) & 1u;
    uint my_z = uint(my_b ? z1_h[win_h] : z0_h[win_h]);
    if (int(lane) == win_fidx) {{
        my_z = uint(my_b ? z1_alt_h[win_h] : z0_alt_h[win_h]);
    }}

    float my_y = shift_base + float(win_h) + (my_b ? 2.0f : 0.0f)
               + ((my_z & 1u) ? 4.0f : 0.0f) + (((my_z >> 1u) & 1u) ? cz1 : 0.0f);
    float xy_blk = simd_sum(x_raw * my_y);
    float yy_blk = simd_sum(my_y * my_y);

    uint z_lsb_31 = simd_or((((my_z & 1u) != 0u) && (lane < 31u)) ? (1u << lane) : 0u);
    uint z_msb_32 = simd_or((((my_z >> 1u) & 1u) != 0u) ? (1u << lane) : 0u);

    if (lane == 0u) {{
        uint rm_msg = c_mask_to_rm_msg(win_cmask);
        out_w0[blk_id] = z_lsb_31 | ((win_h & 1u) << 31u);
        out_w1[blk_id] = (rm_msg & 0xFFFFu) | ((win_lane & 31u) << 16u);
        out_w2[blk_id] = z_msb_32;
        out_stats[(size_t)blk_id * 2u] = xy_blk;
        out_stats[(size_t)blk_id * 2u + 1u] = yy_blk;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_warped_blkenc_b2_{l1}x{l2}",
        input_names=["x_in", "inv_rms", "params"],
        output_names=["out_w0", "out_w1", "out_w2", "out_stats"],
        source=src,
        header=_build_l5_r4_encoder_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _build_l5_r4_dual_pack_finalize_kernel(dim: int, compand_mode: L5R4CompandMode) -> Any:
    """Single-launch GPU finalizer for 1-bit Per-64D Dual-Grid (`m4w` bits 20..24+25, 26..30+31)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if not spec.dual_grid:
        raise ValueError(f"Expected dual-grid compand_mode, got {compand_mode!r}")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    g = b // 2
    c = b // 4
    out_words = c * L5_R4_WORDS_PER_128D
    lut64 = l5_r4_subgain_lut(spec.mode)
    lut_str = ",\n    ".join(
        ", ".join(f"{float(v):.9e}f" for v in lut64[i : i + 8]) for i in range(0, 64, 8)
    )
    hdr = f"""
#include <metal_stdlib>
using namespace metal;
constant float DUAL_LUT[64] = {{
    {lut_str}
}};
"""
    src = f"""
    uint N = params[0];
    uint n = thread_position_in_grid.x;
    if (n >= N) return;

    auto w0_0 = w0_a + (size_t)n * {b}u;
    auto w1_0 = w1_a + (size_t)n * {b}u;
    auto w2_0 = w2_a + (size_t)n * {b}u;
    auto st_0 = stats_a + (size_t)n * {2 * b}u;

    auto w0_1 = w0_b + (size_t)n * {b}u;
    auto w1_1 = w1_b + (size_t)n * {b}u;
    auto w2_1 = w2_b + (size_t)n * {b}u;
    auto st_1 = stats_b + (size_t)n * {2 * b}u;

    constexpr float NOM0 = {spec.scale_mode0:.9e}f;
    constexpr float NOM1 = {spec.scale_mode1:.9e}f;

    float log_sum = 0.0f;
    float s_rel[{g}];
    float xy0_a[{g}], yy0_a[{g}], xy1_a[{g}], yy1_a[{g}];
    uint pk_g[{g}];

    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float xy0 = st_0[(gi * 2u) * 2u] + st_0[(gi * 2u + 1u) * 2u];
        float yy0 = st_0[(gi * 2u) * 2u + 1u] + st_0[(gi * 2u + 1u) * 2u + 1u];
        float xy1 = st_1[(gi * 2u) * 2u] + st_1[(gi * 2u + 1u) * 2u];
        float yy1 = st_1[(gi * 2u) * 2u + 1u] + st_1[(gi * 2u + 1u) * 2u + 1u];
        xy0_a[gi] = xy0; yy0_a[gi] = yy0;
        xy1_a[gi] = xy1; yy1_a[gi] = yy1;

        float obj0 = (yy0 > 1e-12f && xy0 > 0.0f) ? (xy0 * xy0 / yy0) : -1.0f;
        float obj1 = (yy1 > 1e-12f && xy1 > 0.0f) ? (xy1 * xy1 / yy1) : -1.0f;
        uint p1 = (obj1 > obj0) ? 1u : 0u;
        pk_g[gi] = p1;

        float xy = p1 ? xy1 : xy0;
        float yy = p1 ? yy1 : yy0;
        float sgv = (yy > 1e-12f && xy > 0.0f) ? (xy / yy) : 1e-6f;
        float sr = sgv / (p1 ? NOM1 : NOM0);
        s_rel[gi] = sr;
        log_sum += log2(max(sr, 1e-7f));
    }}
    float log_ref = log_sum / float({g}u);

    float sum_gxy = 0.0f, sum_g2yy = 0.0f;
    uint sg6_g[{g}];
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float lrat = log2(max(s_rel[gi], 1e-7f)) - log_ref;
        int qi = clamp(int(metal::rint(16.0f + 24.0f * lrat)), 0, 31);
        uint sg6 = (pk_g[gi] << 5u) | uint(qi);
        sg6_g[gi] = sg6;
        float gf = DUAL_LUT[sg6];
        float xy = pk_g[gi] ? xy1_a[gi] : xy0_a[gi];
        float yy = pk_g[gi] ? yy1_a[gi] : yy0_a[gi];
        sum_gxy += gf * xy;
        sum_g2yy += (gf * gf) * yy;
    }}

    // 1-pass joint (mode, q5) refinement at fixed global s_opt
    float s_glob = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 1e-6f;
    sum_gxy = 0.0f;
    sum_g2yy = 0.0f;
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float best_l = INFINITY;
        uint best_sg6 = sg6_g[gi];
        for (uint idx = 0u; idx < 32u; ++idx) {{
            float sg_v0 = s_glob * DUAL_LUT[idx];
            float l0 = (sg_v0 * sg_v0) * yy0_a[gi] - 2.0f * sg_v0 * xy0_a[gi];
            if (l0 < best_l) {{ best_l = l0; best_sg6 = idx; }}
            float sg_v1 = s_glob * DUAL_LUT[32u + idx];
            float l1 = (sg_v1 * sg_v1) * yy1_a[gi] - 2.0f * sg_v1 * xy1_a[gi];
            if (l1 < best_l) {{ best_l = l1; best_sg6 = 32u + idx; }}
        }}
        sg6_g[gi] = best_sg6;
        uint p1 = (best_sg6 >> 5u) & 1u;
        pk_g[gi] = p1;
        float gf = DUAL_LUT[best_sg6];
        float xy = p1 ? xy1_a[gi] : xy0_a[gi];
        float yy = p1 ? yy1_a[gi] : yy0_a[gi];
        sum_gxy += gf * xy;
        sum_g2yy += (gf * gf) * yy;
    }}

    float s_opt = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 0.0f;
    half s_h = half(s_opt);
    float sf = float(s_h);
    half b_h = half(-0.5f * sf * sf * sum_g2yy);

    device uint* row = codes_out + (size_t)n * {out_words}u;
    #pragma unroll
    for (uint bi = 0u; bi < {b}u; ++bi) {{
        uint p1 = pk_g[bi >> 1u];
        row[bi] = p1 ? w0_1[bi] : w0_0[bi];
        row[{b}u + bi] = p1 ? w2_1[bi] : w2_0[bi];
    }}
    #pragma unroll
    for (uint pi = 0u; pi < {b // 2}u; ++pi) {{
        uint p1 = pk_g[pi];
        uint a0 = (p1 ? w1_1[pi * 2u] : w1_0[pi * 2u]) & 0xFFFFu;
        uint a1 = (p1 ? w1_1[pi * 2u + 1u] : w1_0[pi * 2u + 1u]) & 0xFFFFu;
        row[{2 * b}u + pi] = a0 | (a1 << 16u);
    }}
    #pragma unroll
    for (uint ci = 0u; ci < {c}u; ++ci) {{
        uint p0 = pk_g[ci * 2u];
        uint p1 = pk_g[ci * 2u + 1u];
        uint m0 = ((p0 ? w1_1[ci * 4u + 0u] : w1_0[ci * 4u + 0u]) >> 16u) & 31u;
        uint m1 = ((p0 ? w1_1[ci * 4u + 1u] : w1_0[ci * 4u + 1u]) >> 16u) & 31u;
        uint m2 = ((p1 ? w1_1[ci * 4u + 2u] : w1_0[ci * 4u + 2u]) >> 16u) & 31u;
        uint m3 = ((p1 ? w1_1[ci * 4u + 3u] : w1_0[ci * 4u + 3u]) >> 16u) & 31u;
        row[{2 * b + b // 2}u + ci] =
            m0 | (m1 << 5u) | (m2 << 10u) | (m3 << 15u) | (sg6_g[ci * 2u] << 20u) | (sg6_g[ci * 2u + 1u] << 26u);
    }}
    sb_out[(size_t)n * 2u] = s_h;
    sb_out[(size_t)n * 2u + 1u] = b_h;
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_dg_packfin_{spec.mode}_d{d}",
        input_names=["w0_a", "w1_a", "w2_a", "stats_a", "w0_b", "w1_b", "w2_b", "stats_b", "params"],
        output_names=["codes_out", "sb_out"],
        source=src,
        header=hdr,
        ensure_row_contiguous=True,
    )


def _encode_l5_r4_warped_blocks_metal(
    mx: Any,
    enc_kern: Any,
    x_mx: Any,
    inv_rms: Any,
    *,
    c_z1: float,
    alphas: tuple[float, ...],
    symmetric: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Run 1-alpha or multi-alpha per-64D warped Metal block encoder, keeping max `xy_g^2 / yy_g`."""
    c_n, dim = int(x_mx.shape[0]), int(x_mx.shape[1])
    b = dim // L5_DIM
    g = b // 2
    n_blks = c_n * b
    grid_enc = ((n_blks * 32 + 127) // 128) * 128
    sh_bits = struct.unpack("I", struct.pack("f", float(l5_r4_shift_base(symmetric, c_z1=c_z1))))[0]
    cz_bits = struct.unpack("I", struct.pack("f", float(c_z1)))[0]

    best: tuple[Any, Any, Any, Any] | None = None
    best_obj: Any = None
    for al in alphas:
        al_bits = struct.unpack("I", struct.pack("f", float(al)))[0]
        params = mx.array([n_blks, 2, sh_bits, al_bits, cz_bits], dtype=mx.uint32)
        w0, w1, w2, st = enc_kern(  # guard: allow-fp32
            inputs=[x_mx, inv_rms, params],
            grid=(grid_enc, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(c_n, b), (c_n, b), (c_n, b), (c_n, b, 2)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
        )
        if len(alphas) == 1:
            return w0, w1, w2, st
        st_g = st.reshape(c_n, g, 2, 2).sum(axis=2)
        xy = st_g[:, :, 0]
        yy = st_g[:, :, 1]
        obj = mx.where((yy > 1e-12) & (xy > 0.0), (xy * xy) / mx.maximum(yy, 1e-12), -1.0)
        if best is None:
            best = (w0, w1, w2, st)
            best_obj = obj
        else:
            better = obj > best_obj
            best_obj = mx.where(better, obj, best_obj)
            bb = mx.repeat(better, 2, axis=1)
            best = (
                mx.where(bb, w0, best[0]),
                mx.where(bb, w1, best[1]),
                mx.where(bb, w2, best[2]),
                mx.where(bb[:, :, None], st, best[3]),
            )
    assert best is not None
    return best


def _encode_l5_r4_blocks_multialpha_cpu(
    arr: np.ndarray,
    inv_rms_g64: np.ndarray,
    *,
    c_z1: float,
    alphas: tuple[float, ...],
    l1: int,
    l2: int,
    symmetric: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 1-alpha or multi-alpha per-64D CPU block encoder, returning `[N, B, ...]` arrays."""
    n_vecs, dim = int(arr.shape[0]), int(arr.shape[1])
    b = dim // L5_DIM
    g = b // 2
    x_g64 = arr.reshape(n_vecs, g, 64)
    x_blks = arr.reshape(n_vecs * b, L5_DIM)

    best: list[np.ndarray] | None = None
    best_obj: np.ndarray | None = None
    for al in alphas:
        v_scaled = (x_g64 * inv_rms_g64 * np.float32(al)).reshape(n_vecs * b, L5_DIM)
        z_f, h_f, m_f, a_f, xy_f, yy_f = _encode_l5_r4_blocks_cpu(
            v_scaled, x_blks, l1=l1, l2=l2, symmetric=symmetric, c_z1=c_z1
        )
        cand = [
            z_f.reshape(n_vecs, b, L5_DIM),
            h_f.reshape(n_vecs, b),
            m_f.reshape(n_vecs, b),
            a_f.reshape(n_vecs, b),
            xy_f.reshape(n_vecs, b),
            yy_f.reshape(n_vecs, b),
        ]
        if len(alphas) == 1:
            return tuple(cand)  # type: ignore[return-value]
        xy_g = cand[4].reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        yy_g = cand[5].reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        obj = np.where((yy_g > 1e-12) & (xy_g > 0.0), (xy_g * xy_g) / np.maximum(yy_g, 1e-12), -1.0)
        if best is None:
            best = cand
            best_obj = obj
        else:
            assert best_obj is not None
            better = obj > best_obj
            if bool(np.any(better)):
                best_obj = np.where(better, obj, best_obj)
                bb = np.repeat(better, 2, axis=-1)
                best[0] = np.where(bb[..., None], cand[0], best[0])
                for k in range(1, 6):
                    best[k] = np.where(bb, cand[k], best[k])
    assert best is not None
    return tuple(best)  # type: ignore[return-value]


def _finalize_l5_r4_dual_cpu(
    cand0: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cand1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    spec: L5R4CompandSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Finalize 1-bit per-64D Dual-Grid (`m4w` bits 20..24+25, 26..30+31) with 1-pass joint refinement."""
    z0, h0, m0, a0, xy0, yy0 = cand0
    z1, h1, m1, a1, xy1, yy1 = cand1
    n_vecs, b = int(h0.shape[0]), int(h0.shape[1])
    g = b // 2

    xy0_g = xy0.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    yy0_g = yy0.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    xy1_g = xy1.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    yy1_g = yy1.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)

    obj0 = np.where((yy0_g > 1e-12) & (xy0_g > 0.0), (xy0_g * xy0_g) / np.maximum(yy0_g, 1e-12), -1.0)
    obj1 = np.where((yy1_g > 1e-12) & (xy1_g > 0.0), (xy1_g * xy1_g) / np.maximum(yy1_g, 1e-12), -1.0)
    pick1 = obj1 > obj0

    lut = l5_r4_subgain_lut(spec.mode).astype(np.float64)
    nom_m = np.where(pick1, float(spec.scale_mode1), float(spec.scale_mode0))
    xy_g = np.where(pick1, xy1_g, xy0_g)
    yy_g = np.where(pick1, yy1_g, yy0_g)
    s_g = np.where((yy_g > 1e-12) & (xy_g > 0.0), xy_g / np.maximum(yy_g, 1e-12), 1e-6)
    log_s = np.log2(np.maximum(s_g / nom_m, 1e-7))
    log_ref = np.mean(log_s, axis=-1, keepdims=True)
    q5 = np.clip(np.rint(16.0 + (log_s - log_ref) / float(spec.subgain_step)), 0.0, 31.0).astype(np.uint32)

    sg6_init = (pick1.astype(np.uint32) << np.uint32(5)) | q5
    gf = lut[sg6_init]
    sum_gxy_init = np.sum(gf * xy_g, axis=-1, keepdims=True)
    sum_g2yy_init = np.sum((gf * gf) * yy_g, axis=-1, keepdims=True)
    s_glob = np.where(sum_g2yy_init > 1e-12, sum_gxy_init / np.maximum(sum_g2yy_init, 1e-12), 1e-6)

    # 1-pass joint (mode, q5) refinement at fixed global s_glob (matches GPU finalizer identically)
    sg0 = s_glob[:, :, None] * lut[:32][None, None, :]
    sg1 = s_glob[:, :, None] * lut[32:][None, None, :]
    loss0 = (sg0 * sg0) * yy0_g[:, :, None] - 2.0 * sg0 * xy0_g[:, :, None]
    loss1 = (sg1 * sg1) * yy1_g[:, :, None] - 2.0 * sg1 * xy1_g[:, :, None]
    q5_0 = np.argmin(loss0, axis=-1).astype(np.uint32)
    q5_1 = np.argmin(loss1, axis=-1).astype(np.uint32)
    pick1 = np.min(loss1, axis=-1) < np.min(loss0, axis=-1)
    q5 = np.where(pick1, q5_1, q5_0)
    xy_g = np.where(pick1, xy1_g, xy0_g)
    yy_g = np.where(pick1, yy1_g, yy0_g)

    sg6 = (pick1.astype(np.uint32) << np.uint32(5)) | q5
    gf = lut[sg6]
    sum_gxy = np.sum(gf * xy_g, axis=-1)
    sum_g2yy = np.sum((gf * gf) * yy_g, axis=-1)
    s_opt = np.where(sum_g2yy > 1e-12, sum_gxy / np.maximum(sum_g2yy, 1e-12), 0.0)
    s_f16 = s_opt.astype(np.float16)
    sf64 = s_f16.astype(np.float64)
    b_f16 = (-0.5 * (sf64 * sf64) * sum_g2yy).astype(np.float16)

    pick1_blk = np.repeat(pick1, 2, axis=-1)
    z_win = np.where(pick1_blk[..., None], z1, z0)
    h_win = np.where(pick1_blk, h1, h0)
    m_win = np.where(pick1_blk, m1, m0)
    a_win = np.where(pick1_blk, a1, a0)

    codes_out = pack_l5_r4_codes_np(
        z_win, h_win, m_win, a_win, subgain_q6=q5, compand_mode_bits=pick1.astype(np.uint32)
    )
    sb_out = np.ascontiguousarray(np.stack([s_f16, b_f16], axis=-1), dtype=np.float16)
    return codes_out, sb_out


def encode_l5_r4(
    d_centered_rot: np.ndarray,
    *,
    symmetric: bool = True,
    alpha: float = L5_R4_DEFAULT_ALPHA,
    encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
    compand_mode: L5R4CompandMode = "none",
    alpha_mode: L5R4AlphaMode = "1a",
    use_metal: bool | Literal["auto"] | None = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` centered-rotated vectors into `.vpack v3` `l5_r4` (`11 u32/128D` + FP16 `(scale, bias)`).

    Uses fused 32-coset SIMDgroup Plotkin-Dumer Metal encoding (`B2_4x2` default, `B2_1x1` fast
    mode) when Metal GPU is active, with an exact vectorized pure-NumPy Plotkin-Dumer fallback on
    CPU-only hosts.

    Companding profiles (`fs-mlla`, zero extra bytes):
      - `compand_mode="none"`: legacy uniform `c_z1=8.0` + 6-bit per-64D `subgain_q6`.
      - `compand_mode="dg_55_75"`: 1-bit per-64D Dual-Grid `c_z1 in {5.5, 7.5}` (primary full-scan winner).
      - `compand_mode="dg_65_75"`: 1-bit per-64D Dual-Grid `c_z1 in {6.5, 7.5}` (`fs-l4w5`-safe 1-bit `z_msb`).
      - `alpha_mode="1a"` (fast single-alpha) or `"4a"` (encode-only 4-alpha per-64D Sabin-Gray HQ).
    """
    if encoder not in ("B2_4x2", "B2_1x1"):
        raise ValueError(f"encoder must be 'B2_4x2' or 'B2_1x1', got {encoder!r}")
    spec = l5_r4_compand_spec(compand_mode)
    eff_am = validate_l5_r4_alpha_mode(alpha_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    n_words = l5_r4_words_per_vec(dim)
    if n_vecs == 0:
        return np.empty((0, n_words), dtype=np.uint32), np.empty((0, 2), dtype=np.float16)

    l1, l2 = (4, 2) if encoder == "B2_4x2" else (1, 1)
    b = dim // L5_DIM
    g = b // 2
    mx = _resolve_use_metal(use_metal)

    if not spec.dual_grid:
        if eff_am == "1a":
            alphas0: tuple[float, ...] = (float(alpha),)
        else:
            ratio = float(alpha) / float(L5_R4_DEFAULT_ALPHA)
            alphas0 = tuple(float(a) * ratio for a in spec.alphas_mode0_4a)

        if mx is not None:
            chunk_vecs = min(n_vecs, 16384)
            codes_out = np.empty((n_vecs, n_words), dtype=np.uint32)
            sb_out = np.empty((n_vecs, 2), dtype=np.float16)
            fin_kern = _build_l5_r4_pack_finalize_kernel(dim)
            if eff_am == "1a":
                enc_kern = _build_l5_r4_block_encoder_kernel(l1=l1, l2=l2)
                shift_bits = struct.unpack("I", struct.pack("f", float(l5_r4_shift_base(symmetric))))[0]
                alpha_bits = struct.unpack("I", struct.pack("f", float(alpha)))[0]
                for st in range(0, n_vecs, chunk_vecs):
                    ed = min(st + chunk_vecs, n_vecs)
                    c_n = ed - st
                    x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                    inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
                    n_blks = c_n * b
                    grid_enc = ((n_blks * 32 + 127) // 128) * 128
                    params_enc = mx.array([n_blks, 2, 3, shift_bits, alpha_bits], dtype=mx.uint32)
                    w0, w1, w2, stats = enc_kern(  # guard: allow-fp32
                        inputs=[x_mx, inv_rms, params_enc],
                        grid=(grid_enc, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, b), (c_n, b), (c_n, b), (c_n, b, 2)],
                        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
                    )
                    grid_fin = ((c_n + 127) // 128) * 128
                    params_fin = mx.array([c_n], dtype=mx.uint32)
                    c_mx, sb_mx = fin_kern(
                        inputs=[w0, w1, w2, stats, params_fin],
                        grid=(grid_fin, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, n_words), (c_n, 2)],
                        output_dtypes=[mx.uint32, mx.float16],
                    )
                    mx.eval(c_mx, sb_mx)  # guard: allow-eval
                    codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
                    sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
            else:
                warped_enc = _build_l5_r4_warped_block_encoder_kernel(l1=l1, l2=l2)
                for st in range(0, n_vecs, chunk_vecs):
                    ed = min(st + chunk_vecs, n_vecs)
                    c_n = ed - st
                    x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                    inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
                    w0, w1, w2, stats = _encode_l5_r4_warped_blocks_metal(
                        mx, warped_enc, x_mx, inv_rms, c_z1=8.0, alphas=alphas0, symmetric=symmetric
                    )
                    grid_fin = ((c_n + 127) // 128) * 128
                    params_fin = mx.array([c_n], dtype=mx.uint32)
                    c_mx, sb_mx = fin_kern(
                        inputs=[w0, w1, w2, stats, params_fin],
                        grid=(grid_fin, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, n_words), (c_n, 2)],
                        output_dtypes=[mx.uint32, mx.float16],
                    )
                    mx.eval(c_mx, sb_mx)  # guard: allow-eval
                    codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
                    sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
            return codes_out, sb_out

        # Pure-NumPy CPU path (per-64D RMS norm + Plotkin-Dumer + 6-bit sub-gain finalizer)
        x_g64 = arr.reshape(n_vecs, g, 64)
        inv_rms_g64 = np.float32(1.0) / np.sqrt(
            np.mean(x_g64 * x_g64, axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-24)
        )
        z_b, h_b, m_b, a_b, xy_b, yy_b = _encode_l5_r4_blocks_multialpha_cpu(
            arr, inv_rms_g64, c_z1=8.0, alphas=alphas0, l1=l1, l2=l2, symmetric=symmetric
        )
        xy_g = xy_b.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        yy_g = yy_b.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        s_g = np.where((yy_g > 1e-12) & (xy_g > 0.0), xy_g / np.maximum(yy_g, 1e-12), 1e-6)
        log_s = np.log2(np.maximum(s_g, 1e-7))
        log_ref = np.mean(log_s, axis=-1, keepdims=True)
        q_g = np.clip(np.rint(32.0 + 24.0 * (log_s - log_ref)), 0.0, 63.0).astype(np.uint32)
        gf = _l5_vpack_tables()["subgain6_lut"][q_g].astype(np.float64)
        sum_gxy = np.sum(gf * xy_g, axis=-1)
        sum_g2yy = np.sum((gf * gf) * yy_g, axis=-1)
        s_opt = np.where(sum_g2yy > 1e-12, sum_gxy / np.maximum(sum_g2yy, 1e-12), 0.0)
        s_f16 = s_opt.astype(np.float16)
        sf64 = s_f16.astype(np.float64)
        b_f16 = (-0.5 * (sf64 * sf64) * sum_g2yy).astype(np.float16)

        codes_out = pack_l5_r4_codes_np(z_b, h_b, m_b, a_b, subgain_q6=q_g)
        sb_out = np.ascontiguousarray(np.stack([s_f16, b_f16], axis=-1), dtype=np.float16)
        return codes_out, sb_out

    # Dual-Grid 1-bit per-64D companding path (`dg_55_75`, `dg_65_75`)
    alphas0 = (spec.alpha_mode0_1a,) if eff_am == "1a" else spec.alphas_mode0_4a
    alphas1 = (spec.alpha_mode1_1a,) if eff_am == "1a" else spec.alphas_mode1_4a

    if mx is not None:
        warped_enc = _build_l5_r4_warped_block_encoder_kernel(l1=l1, l2=l2)
        fin_dg = _build_l5_r4_dual_pack_finalize_kernel(dim, spec.mode)
        chunk_vecs = min(n_vecs, 16384)
        codes_out = np.empty((n_vecs, n_words), dtype=np.uint32)
        sb_out = np.empty((n_vecs, 2), dtype=np.float16)
        for st in range(0, n_vecs, chunk_vecs):
            ed = min(st + chunk_vecs, n_vecs)
            c_n = ed - st
            x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
            inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
            w0_a, w1_a, w2_a, st_a = _encode_l5_r4_warped_blocks_metal(
                mx, warped_enc, x_mx, inv_rms, c_z1=spec.c_z1_mode0, alphas=alphas0, symmetric=True
            )
            w0_b, w1_b, w2_b, st_b = _encode_l5_r4_warped_blocks_metal(
                mx, warped_enc, x_mx, inv_rms, c_z1=spec.c_z1_mode1, alphas=alphas1, symmetric=True
            )
            grid_fin = ((c_n + 127) // 128) * 128
            params_fin = mx.array([c_n], dtype=mx.uint32)
            c_mx, sb_mx = fin_dg(
                inputs=[w0_a, w1_a, w2_a, st_a, w0_b, w1_b, w2_b, st_b, params_fin],
                grid=(grid_fin, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(c_n, n_words), (c_n, 2)],
                output_dtypes=[mx.uint32, mx.float16],
            )
            mx.eval(c_mx, sb_mx)  # guard: allow-eval
            codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
            sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
        return codes_out, sb_out

    x_g64 = arr.reshape(n_vecs, g, 64)
    inv_rms_g64 = np.float32(1.0) / np.sqrt(
        np.mean(x_g64 * x_g64, axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-24)
    )
    cand0 = _encode_l5_r4_blocks_multialpha_cpu(
        arr, inv_rms_g64, c_z1=spec.c_z1_mode0, alphas=alphas0, l1=l1, l2=l2, symmetric=True
    )
    cand1 = _encode_l5_r4_blocks_multialpha_cpu(
        arr, inv_rms_g64, c_z1=spec.c_z1_mode1, alphas=alphas1, l1=l1, l2=l2, symmetric=True
    )
    return _finalize_l5_r4_dual_cpu(cand0, cand1, spec=spec)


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
    q_raw_sq = np.sum(q2 * q2, axis=-1, dtype=np.float32)
    q_norm = np.sqrt(q_sq).astype(np.float32)
    q_const = np.where(
        q_raw_sq < np.float32(1e-12),
        np.float32(0.5) - np.float32(0.5) * q_sq,
        np.float32(1.0) - np.float32(0.5) * q_sq,
    ).astype(np.float32)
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


def _build_siftmax_tables_cpu(
    rr_store: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> dict[str, np.ndarray]:
    """Lazily compute per-token RaBitQ/SiftMax metadata against `rr_store` (bounded-RAM chunked build, zero format change)."""
    n_vecs, dim = int(rr_store.shape[0]), int(rr_store.shape[1])
    n_bytes = dim // 8
    d_bits = np.empty((n_vecs, n_bytes), dtype=np.uint8)
    d_pop_sign = np.empty((n_vecs,), dtype=np.float32)
    d_bias = np.empty((n_vecs,), dtype=np.float32)
    d_scale = np.empty((n_vecs,), dtype=np.float32)
    d_sigma = np.empty((n_vecs,), dtype=np.float32)
    d_det_scale = np.empty((n_vecs,), dtype=np.float32)
    d_det_eta = np.empty((n_vecs,), dtype=np.float32)
    d_norm = np.empty((n_vecs,), dtype=np.float32)
    if n_vecs == 0:
        return {
            "d_bits": d_bits,
            "d_pop_sign": d_pop_sign,
            "d_bias": d_bias,
            "d_scale": d_scale,
            "d_sigma": d_sigma,
            "d_det_scale": d_det_scale,
            "d_det_eta": d_det_eta,
            "d_norm": d_norm,
        }

    sqrt_d = math.sqrt(float(dim))
    sqrt_dm1 = math.sqrt(float(max(1, dim - 1)))
    bitwise_count = getattr(np, "bitwise_count", None)
    chunk = 8192
    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        df32 = rr_store[st:ed].astype(np.float32)
        d_orig_n2 = np.sum(df32.astype(np.float64) ** 2, axis=1)
        zero_m = d_orig_n2 < 1e-12
        xc = df32 - mu_f32[None, :]
        xrot = fwht128x2(xc, r1_f32, r2_f32)
        xrot64 = xrot.astype(np.float64)
        x_norm = np.linalg.norm(xrot64, axis=1)
        safe_n = np.maximum(x_norm, 1e-12)
        gamma = np.clip(np.sum(np.abs(xrot64), axis=1) / (safe_n * sqrt_d), 1e-6, 1.0)
        sin_phi = np.sqrt(np.maximum(0.0, 1.0 - gamma * gamma))

        bits_u32 = pack_sign_bits_u32(xrot)
        bits_u8 = bits_u32.view(np.uint8).reshape(ed - st, n_bytes)
        if bitwise_count is not None:
            d_pop = np.sum(bitwise_count(bits_u8), axis=1, dtype=np.int32)
        else:
            d_pop = np.sum(_POPCOUNT_U8[bits_u8], axis=1, dtype=np.int32)

        pop_s = (2.0 * d_pop.astype(np.float64) - float(dim)).astype(np.float32)
        bias_c = (0.5 * (d_orig_n2 - 1.0) - 0.5 * (x_norm * x_norm)).astype(np.float32)
        scale_c = (x_norm / (gamma * sqrt_d)).astype(np.float32)
        sigma_c = (x_norm * sin_phi / (gamma * sqrt_dm1)).astype(np.float32)
        det_sc_c = (gamma * x_norm / sqrt_d).astype(np.float32)
        det_eta_c = (x_norm * sin_phi).astype(np.float32)
        norm_c = x_norm.astype(np.float32)

        if bool(np.any(zero_m)):
            bits_u8 = bits_u8.copy()
            bits_u8[zero_m] = np.uint8(0)
            pop_s[zero_m] = np.float32(0.0)
            bias_c[zero_m] = np.float32(0.0)
            scale_c[zero_m] = np.float32(0.0)
            sigma_c[zero_m] = np.float32(0.0)
            det_sc_c[zero_m] = np.float32(0.0)
            det_eta_c[zero_m] = np.float32(0.0)
            norm_c[zero_m] = np.float32(-1.0)

        d_bits[st:ed] = bits_u8
        d_pop_sign[st:ed] = pop_s
        d_bias[st:ed] = bias_c
        d_scale[st:ed] = scale_c
        d_sigma[st:ed] = sigma_c
        d_det_scale[st:ed] = det_sc_c
        d_det_eta[st:ed] = det_eta_c
        d_norm[st:ed] = norm_c

    return {
        "d_bits": d_bits,
        "d_pop_sign": d_pop_sign,
        "d_bias": d_bias,
        "d_scale": d_scale,
        "d_sigma": d_sigma,
        "d_det_scale": d_det_scale,
        "d_det_eta": d_det_eta,
        "d_norm": d_norm,
    }


def _prepare_siftmax_queries_cpu(
    q_f16: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> dict[str, np.ndarray]:
    """Prepare 4-bit asymmetric RaBitQ/SiftMax query bitplanes & bounds for `[N_qtok, D]` FP16-rounded queries."""
    q2 = np.ascontiguousarray(q_f16, dtype=np.float32)
    n_qt, dim = int(q2.shape[0]), int(q2.shape[1])
    n_bytes = dim // 8
    if n_qt == 0:
        return {
            "q_planes": np.empty((0, 4, n_bytes), dtype=np.uint8),
            "q_min": np.empty((0,), dtype=np.float32),
            "q_delta": np.empty((0,), dtype=np.float32),
            "q_sum_u": np.empty((0,), dtype=np.float32),
            "q_norm": np.empty((0,), dtype=np.float32),
            "q_const": np.empty((0,), dtype=np.float32),
            "q_4b_err": np.empty((0,), dtype=np.float32),
        }
    qc = q2 - mu_f32[None, :]
    qrot = fwht128x2(qc, r1_f32, r2_f32)
    q_orig_n2 = np.sum(q2.astype(np.float64) ** 2, axis=1)
    q_n2 = np.sum(qrot.astype(np.float64) ** 2, axis=1)
    q_norm = np.ascontiguousarray(np.sqrt(np.maximum(0.0, q_n2)).astype(np.float32))
    q_const = np.ascontiguousarray((0.5 * (q_orig_n2 + 1.0) - 0.5 * q_n2).astype(np.float32))

    q_min = np.min(qrot, axis=1).astype(np.float32)
    q_max = np.max(qrot, axis=1).astype(np.float32)
    q_delta = np.maximum(np.float32(1e-12), (q_max - q_min) / np.float32(15.0)).astype(np.float32)
    u4_f = np.clip(np.rint((qrot - q_min[:, None]) / q_delta[:, None]), 0.0, 15.0)
    u4 = np.where(np.isfinite(u4_f), u4_f, 0.0).astype(np.uint8)
    q_hat_4b = q_min[:, None] + q_delta[:, None] * u4.astype(np.float32)
    q_4b_err = np.ascontiguousarray(
        np.linalg.norm((qrot - q_hat_4b).astype(np.float64), axis=1).astype(np.float32)
    )
    q_sum_u = np.ascontiguousarray(np.sum(u4, axis=1, dtype=np.float32))

    n_words = dim // 32
    shifts = np.arange(32, dtype=np.uint32)
    u4_blk = u4.astype(np.uint32).reshape(n_qt, n_words, 32)
    planes_u32 = np.empty((n_qt, 4, n_words), dtype=np.uint32)
    for bp in range(4):
        bits = (u4_blk >> np.uint32(bp)) & np.uint32(1)
        planes_u32[:, bp, :] = np.sum(bits << shifts, axis=-1, dtype=np.uint32)
    q_planes = np.ascontiguousarray(planes_u32.view(np.uint8).reshape(n_qt, 4, n_bytes), dtype=np.uint8)
    return {
        "q_planes": q_planes,
        "q_min": np.ascontiguousarray(q_min, dtype=np.float32),
        "q_delta": np.ascontiguousarray(q_delta, dtype=np.float32),
        "q_sum_u": q_sum_u,
        "q_norm": q_norm,
        "q_const": q_const,
        "q_4b_err": q_4b_err,
    }


def _rerank_maxsim_fp16_candidates_cpu(
    q_normed: np.ndarray,
    rr_store: np.ndarray,
    offs: np.ndarray,
    cand_docs: np.ndarray,
    *,
    q_neg_normed: np.ndarray | None = None,
    alpha: float = 0.0,
    neg_agg: DCNegAgg = "sum",
) -> np.ndarray:
    """SIMD C++17 FP16 Stage-2 MaxSim (or DC-MaxSim) candidate reranker matching exact FP16 query rounding."""
    q_f16 = q_normed.astype(np.float16).astype(np.float32)
    c_i32 = np.ascontiguousarray(cand_docs, dtype=np.int32)
    s_pos = fp16_maxsim_rerank_candidates_fast(q_f16, rr_store, offs, c_i32, agg="sum")
    if q_neg_normed is None or alpha == 0.0 or int(q_neg_normed.shape[-2]) == 0:
        return s_pos
    q_neg_f16 = q_neg_normed.astype(np.float16).astype(np.float32)
    s_neg = fp16_maxsim_rerank_candidates_fast(q_neg_f16, rr_store, offs, c_i32, agg=neg_agg)
    n_docs = max(0, int(offs.size) - 1)
    if n_docs == 0:
        return np.full_like(s_pos, np.float32(-1e30))
    safe_c = np.clip(c_i32, 0, n_docs - 1)
    valid = (c_i32 >= 0) & (c_i32 < n_docs) & ((offs[safe_c + 1] - offs[safe_c]) > 0)
    return np.where(valid, s_pos - np.float32(alpha) * s_neg, np.float32(-1e30)).astype(np.float32)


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


def l5_r4_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_u32: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
    allow_bitset: np.ndarray | None = None,
    use_fastscan: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """CPU scorer for `.vpack v3` `l5_r4` (`[Q, N]` or `[N]` float32) via C++17 SIMD FastScan (`fs-p7wq`)."""
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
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
    if use_fastscan and dim > 0 and (dim % 128) == 0:
        out = l5_r4_score_dense_fastscan(
            qr,
            qc,
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            compand_mode=spec.mode,
            allow_bitset=allow_bitset,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return out[0] if was_1d else out
    d_hat, biases = dequantize_l5_r4(
        codes_u32,
        scale_bias_f16,
        dim=dim,
        symmetric=symmetric,
        compand_mode=spec.mode,
    )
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


def _maxsim_aggregate_with_mode_cpu(
    token_scores: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    agg: DCNegAgg = "sum",
) -> np.ndarray:
    """Aggregate `[Q_toks, N_doc_toks]` token scores into `[N_docs]` float32 via `sum`, `mean`, or `max`."""
    eff_agg = validate_dc_neg_agg(agg)
    if eff_agg == "sum":
        return maxsim_aggregate_cpu(token_scores, doc_offsets)
    ts = np.asarray(token_scores, dtype=np.float32)
    if ts.ndim != 2:
        raise ValueError(f"token_scores must be 2D [Q_toks, N_doc_toks], got shape {ts.shape}")
    offs = np.asarray(doc_offsets, dtype=np.int64)
    n_docs = int(offs.size) - 1
    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    q_toks = int(ts.shape[0])
    counts = np.diff(offs)
    if q_toks == 0:
        return np.where(counts > 0, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
    if bool(np.all(counts > 0)):
        max_per_q = np.maximum.reduceat(ts, offs[:-1], axis=1)
        if eff_agg == "mean":
            return np.ascontiguousarray(
                np.sum(max_per_q, axis=0, dtype=np.float32) / np.float32(q_toks),
                dtype=np.float32,
            )
        return np.ascontiguousarray(np.max(max_per_q, axis=0), dtype=np.float32)
    out = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
    for d in range(n_docs):
        j0, j1 = int(offs[d]), int(offs[d + 1])
        if j1 > j0:
            per_q = np.max(ts[:, j0:j1], axis=1)
            if eff_agg == "mean":
                out[d] = np.float32(np.sum(per_q, dtype=np.float32) / np.float32(q_toks))
            else:
                out[d] = np.float32(np.max(per_q))
    return out


def dc_maxsim_aggregate_cpu(
    pos_token_scores: np.ndarray,
    neg_token_scores: np.ndarray | None,
    doc_offsets: np.ndarray | Sequence[int],
    *,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
) -> np.ndarray:
    """Aggregate exact Difference-of-Convex `DC-MaxSim` document scores from token similarity matrices.

    Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} s(q-, d))`
    where `Agg_neg` is `'sum'` (exact `MaxSim(Q-, D)`), `'mean'`, or `'max'`. Empty documents
    (`doc_offsets[d+1] == doc_offsets[d]`) preserve `-1e30` without sentinel cancellation.
    When `neg_token_scores is None`, `neg_weight == 0.0`, or `Q- == 0`, returns the exact
    bit-identical `maxsim_aggregate_cpu(pos_token_scores, doc_offsets)` output.
    """
    alpha = _validate_neg_weight(neg_weight)
    eff_agg = validate_dc_neg_agg(neg_agg)
    pos_raw = np.asarray(pos_token_scores)
    if pos_raw.dtype == np.bool_ or not (
        np.issubdtype(pos_raw.dtype, np.floating) or np.issubdtype(pos_raw.dtype, np.integer)
    ):
        raise ValueError(f"pos_token_scores must be numeric, got dtype={pos_raw.dtype}")
    pos_ts = np.asarray(pos_raw, dtype=np.float32)
    if pos_ts.ndim != 2:
        raise ValueError(
            f"pos_token_scores must be 2D [Q+, N_doc_toks], got shape {pos_ts.shape}"
        )
    if pos_ts.size > 0 and not bool(np.all(np.isfinite(pos_ts))):
        raise ValueError("pos_token_scores contains non-finite values (NaN or Inf)")
    n_toks = int(pos_ts.shape[1])
    offs = _validate_doc_offsets(doc_offsets, n_toks)
    n_docs = int(offs.size) - 1

    neg_ts: np.ndarray | None = None
    if neg_token_scores is not None:
        neg_raw = np.asarray(neg_token_scores)
        if neg_raw.dtype == np.bool_ or not (
            np.issubdtype(neg_raw.dtype, np.floating) or np.issubdtype(neg_raw.dtype, np.integer)
        ):
            raise ValueError(f"neg_token_scores must be numeric, got dtype={neg_raw.dtype}")
        neg_ts = np.asarray(neg_raw, dtype=np.float32)
        if neg_ts.ndim != 2 or int(neg_ts.shape[1]) != n_toks:
            raise ValueError(
                f"neg_token_scores must be 2D [Q-, {n_toks}], got shape {neg_ts.shape}"
            )
        if neg_ts.size > 0 and not bool(np.all(np.isfinite(neg_ts))):
            raise ValueError("neg_token_scores contains non-finite values (NaN or Inf)")

    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    s_pos = maxsim_aggregate_cpu(pos_ts, offs)
    if neg_ts is None or alpha == 0.0 or int(neg_ts.shape[0]) == 0:
        return s_pos

    s_neg = _maxsim_aggregate_with_mode_cpu(neg_ts, offs, agg=eff_agg)
    return _combine_dc_scores(s_pos, s_neg, alpha, valid_mask=(np.diff(offs) > 0))


def score_dc_maxsim_exact_cpu(
    q_pos: np.ndarray,
    doc_vecs: np.ndarray,
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    *,
    q_neg: np.ndarray | None = None,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_scales: np.ndarray | None = None,
    normalize_queries: bool = True,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
) -> np.ndarray:
    """Exact CPU `DC-MaxSim` scorer over FP32, FP16, or symmetric INT8 (`doc_scales`) document sub-vectors.

    Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} <q-, d>)`.
    Supports single-doc (`doc_offsets=None` -> `[0, N_toks]`) and ragged multi-doc corpora,
    single queries (`[D]` or `[Q+, D]` -> `[N_docs]`) and batched queries (`[N_q, Q+, D]` -> `[N_q, N_docs]`),
    plus `allow_ids` / `allow_mask` / `allow_bitset` filtering (`-1e30` on empty or disallowed docs).
    """
    alpha = _validate_neg_weight(neg_weight)
    eff_agg = validate_dc_neg_agg(neg_agg)
    d_arr = np.asarray(doc_vecs)
    if d_arr.ndim != 2:
        raise ValueError(f"doc_vecs must be 2D [N_toks, D], got shape {d_arr.shape}")
    n_toks, dim = int(d_arr.shape[0]), int(d_arr.shape[1])
    if dim <= 0:
        raise ValueError(f"doc_vecs embedding dim must be > 0, got {dim}")

    is_int8 = d_arr.dtype == np.int8
    scales_f32: np.ndarray | None = None
    if is_int8:
        if doc_scales is None:
            raise ValueError("doc_scales is required when doc_vecs has dtype int8")
        sc_raw = np.asarray(doc_scales)
        if sc_raw.dtype == np.bool_ or not (
            np.issubdtype(sc_raw.dtype, np.floating) or np.issubdtype(sc_raw.dtype, np.integer)
        ):
            raise ValueError(f"doc_scales must be numeric, got dtype={sc_raw.dtype}")
        scales_f32 = np.ascontiguousarray(sc_raw, dtype=np.float32)
        if scales_f32.ndim != 1 or int(scales_f32.shape[0]) != n_toks:
            raise ValueError(f"doc_scales must have shape ({n_toks},), got {scales_f32.shape}")
        if scales_f32.size > 0 and not bool(np.all(np.isfinite(scales_f32))):
            raise ValueError("doc_scales contains non-finite values (NaN or Inf)")
    else:
        if doc_scales is not None:
            raise ValueError("doc_scales is only valid when doc_vecs has dtype int8")
        if d_arr.dtype == np.bool_ or not np.issubdtype(d_arr.dtype, np.floating):
            raise ValueError(
                f"doc_vecs must have floating or int8 dtype, got {d_arr.dtype}"
            )
        if d_arr.size > 0 and not bool(np.all(np.isfinite(d_arr))):
            raise ValueError("doc_vecs contains non-finite values (NaN or Inf)")
        if (
            d_arr.size > 0
            and d_arr.dtype.itemsize > 4
            and float(np.max(np.abs(d_arr))) > float(np.finfo(np.float32).max)
        ):
            raise ValueError("doc_vecs contains values that overflow float32")

    offs = (
        np.array([0, n_toks], dtype=np.int32)
        if doc_offsets is None
        else _validate_doc_offsets(doc_offsets, n_toks)
    )
    n_docs = int(offs.size) - 1
    allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
    qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, dim)
    qp = l2_normalize_f32(qp_raw) if normalize_queries else qp_raw
    qn = (
        (l2_normalize_f32(qn_raw) if normalize_queries else qn_raw)
        if qn_raw is not None
        else None
    )

    n_q = int(qp.shape[0])
    if n_q == 0 or n_docs == 0:
        empty = np.empty((n_q, n_docs), dtype=np.float32)
        return empty[0] if was_single else empty

    out = np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)
    if allow_bs is not None:
        assert allowed_docs is not None
        active_docs = allowed_docs
    else:
        active_docs = np.arange(n_docs, dtype=np.int32)
    n_active = int(active_docs.size)
    if n_active == 0:
        return out[0] if was_single else out

    has_neg = qn is not None and alpha > 0.0 and int(qn.shape[1]) > 0
    q_pos_toks = int(qp.shape[1])
    chunk_toks = max(256, (16 << 20) // max(dim * 4, 1))

    # Walk active_docs in memory-bounded token chunks (<= 16 MiB float32 temporary matrix)
    a_starts = offs[active_docs]
    a_ends = offs[active_docs + 1]
    a_lens = a_ends - a_starts
    a_lens_list = a_lens.tolist()
    pos_idx = 0
    while pos_idx < n_active:
        tok_acc = 0
        end_idx = pos_idx
        while end_idx < n_active:
            doc_len = a_lens_list[end_idx]
            if end_idx > pos_idx and tok_acc + doc_len > chunk_toks:
                break
            tok_acc += doc_len
            end_idx += 1

        blk_docs = active_docs[pos_idx:end_idx]
        blk_lens = a_lens[pos_idx:end_idx]
        blk_offs = np.zeros((blk_docs.size + 1,), dtype=np.int32)
        np.cumsum(blk_lens, out=blk_offs[1:])
        if tok_acc > 0:
            blk_starts = a_starts[pos_idx:end_idx]
            blk_ends = a_ends[pos_idx:end_idx]
            if allow_bs is None:
                t0, t1 = int(blk_starts[0]), int(blk_ends[-1])
                d_slice = d_arr[t0:t1]
                sc_slice = scales_f32[t0:t1] if scales_f32 is not None else None
            else:
                spans = [
                    np.arange(int(s), int(e), dtype=np.int32)
                    for s, e in zip(blk_starts.tolist(), blk_ends.tolist())
                    if e > s
                ]
                flat_t = np.concatenate(spans)
                d_slice = d_arr[flat_t]
                sc_slice = scales_f32[flat_t] if scales_f32 is not None else None

            d_f32 = np.ascontiguousarray(d_slice, dtype=np.float32)
            if is_int8:
                assert sc_slice is not None
                with np.errstate(over="ignore"):
                    d_f32 *= sc_slice[:, None]
            if not bool(np.all(np.isfinite(d_f32))):
                raise ValueError("doc_vecs produced non-finite float32 values (overflow)")
            valid_blk = blk_lens > 0
            for qi in range(n_q):
                if q_pos_toks == 0:
                    s_pos_b = np.where(valid_blk, np.float32(0.0), np.float32(-1e30)).astype(
                        np.float32
                    )
                else:
                    pos_sims = (qp[qi] @ d_f32.T).astype(np.float32, copy=False)
                    s_pos_b = maxsim_aggregate_cpu(pos_sims, blk_offs)
                if not has_neg:
                    out[qi, blk_docs] = s_pos_b
                else:
                    assert qn is not None
                    neg_sims = (qn[qi] @ d_f32.T).astype(np.float32, copy=False)
                    s_neg_b = _maxsim_aggregate_with_mode_cpu(neg_sims, blk_offs, agg=eff_agg)
                    out[qi, blk_docs] = _combine_dc_scores(
                        s_pos_b, s_neg_b, alpha, valid_mask=valid_blk
                    )
        pos_idx = end_idx

    return out[0] if was_single else out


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
    threadgroup float sg_raw_sq[8];

    const size_t q_base = (size_t)q_idx * D;
    float local_sq = 0.0f;
    float local_raw_sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {{
        float qv = Q[q_base + i];
        float qc = qv - mu[i];
        local_sq = fma(qc, qc, local_sq);
        local_raw_sq = fma(qv, qv, local_raw_sq);
        buf[i] = qc * r1[i];
    }}
    float sg_sum = simd_sum(local_sq);
    float sg_raw_sum = simd_sum(local_raw_sq);
    if (lane == 0u) {{
        sg_sq[sg] = sg_sum;
        sg_raw_sq[sg] = sg_raw_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float v = (lane < 8u) ? sg_sq[lane] : 0.0f;
        float vr = (lane < 8u) ? sg_raw_sq[lane] : 0.0f;
        float tot_sq = simd_sum(v);
        float tot_raw_sq = simd_sum(vr);
        if (lane == 0u) {{
            q_norm[q_idx] = metal::sqrt(tot_sq);
            q_const[q_idx] = ((tot_raw_sq < 1e-12f) ? 0.5f : 1.0f) - 0.5f * tot_sq;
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
            scores[(size_t)(q_base + {q}u) * N + n] = (rd < 0.0f) ? ((isnan(q_c[{q}]) || isnan(q_rn[{q}])) ? NAN : 0.0f) : (q_c[{q}] + fma(q_rn[{q}] * rd, cos(float(h_{q}) * PI_OVER_D), half_rd2));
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
def _build_pq4d_c16_dense_kernel(
    dim: int, batch_iters: int = 16, use_scale_bias: bool = False
) -> tuple[Any, int]:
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
    d = validate_v3_dim(dim)
    g = d // 4
    n_words = d // 32
    lanes = 8 if (n_words % 8 == 0) else 4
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
        name=f"vpack_v3_pq4d_c16_dense{k_suffix}_qt{q_tile}_f16s{int(use_fp16_sram)}_sr{int(use_sram)}_d{d}_b{batch_iters}",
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


@lru_cache(maxsize=4)
def _build_l5_r4_query_header(compand_mode: L5R4CompandMode = "none") -> str:
    eff_cm = validate_l5_r4_compand_mode(compand_mode)
    tables = _l5_vpack_tables()
    lut64 = l5_r4_subgain_lut(eff_cm)

    def _fmt_u32(arr: np.ndarray, per_line: int = 8) -> str:
        vals = [f"0x{int(v):08x}u" for v in arr.reshape(-1)]
        return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))

    def _fmt_f32(arr: np.ndarray, per_line: int = 8) -> str:
        vals = [f"{float(v):.9e}f" for v in arr.reshape(-1)]
        return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))

    return f"""
#include <metal_stdlib>
using namespace metal;

constant uint RM_LO[256] = {{
    {_fmt_u32(tables['rm_lo'])}
}};

constant uint RM_HI[256] = {{
    {_fmt_u32(tables['rm_hi'])}
}};

constant uint U_TAB[32] = {{
    {_fmt_u32(tables['u_tab'])}
}};

constant float SUBGAIN6_LUT[64] = {{
    {_fmt_f32(lut64)}
}};

constant uint L5_P_MASK = 0x{int(tables['p_mask']):08x}u;

template <uint LANES>
inline float subwarp_sum_f32(float v) {{
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}}

inline void recover_l5_const(
    uint a,
    uint m,
    uint z_lsb_31,
    thread uint& b_mask_out,
    thread uint& z_lsb_out
) {{
    uint c_mask = RM_LO[a & 0xFFu] ^ RM_HI[(a >> 8u) & 0xFFu];
    uint u_m = U_TAB[m];
    b_mask_out = c_mask ^ u_m;
    uint z31 = (popcount(z_lsb_31) ^ popcount(c_mask & u_m) ^ (L5_P_MASK >> m)) & 1u;
    z_lsb_out = z_lsb_31 | (z31 << 31u);
}}

inline float dot4_select_f4(uint nib, float4 xv) {{
    float a = ((nib & 1u) ? xv.x : 0.0f) + ((nib & 2u) ? xv.y : 0.0f);
    float b = ((nib & 4u) ? xv.z : 0.0f) + ((nib & 8u) ? xv.w : 0.0f);
    return a + b;
}}

inline float dot_l5_r4_bsep_reg(
    uint w0, uint z_msb, uint a, uint m,
    float4 q0, float4 q1, float4 q2, float4 q3,
    float4 q4, float4 q5, float4 q6, float4 q7,
    float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db  = dot4_select_f4(b_mask,        q0) + dot4_select_f4(b_mask  >>  4u, q1)
              + dot4_select_f4(b_mask  >>  8u, q2) + dot4_select_f4(b_mask  >> 12u, q3)
              + dot4_select_f4(b_mask  >> 16u, q4) + dot4_select_f4(b_mask  >> 20u, q5)
              + dot4_select_f4(b_mask  >> 24u, q6) + dot4_select_f4(b_mask  >> 28u, q7);
    float dz0 = dot4_select_f4(z0_mask,       q0) + dot4_select_f4(z0_mask >>  4u, q1)
              + dot4_select_f4(z0_mask >>  8u, q2) + dot4_select_f4(z0_mask >> 12u, q3)
              + dot4_select_f4(z0_mask >> 16u, q4) + dot4_select_f4(z0_mask >> 20u, q5)
              + dot4_select_f4(z0_mask >> 24u, q6) + dot4_select_f4(z0_mask >> 28u, q7);
    float dz1 = dot4_select_f4(z_msb,         q0) + dot4_select_f4(z_msb   >>  4u, q1)
              + dot4_select_f4(z_msb   >>  8u, q2) + dot4_select_f4(z_msb   >> 12u, q3)
              + dot4_select_f4(z_msb   >> 16u, q4) + dot4_select_f4(z_msb   >> 20u, q5)
              + dot4_select_f4(z_msb   >> 24u, q6) + dot4_select_f4(z_msb   >> 28u, q7);
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}

inline float dot_l5_r4_bsep_tg(
    uint w0, uint z_msb, uint a, uint m,
    const threadgroup float4* q4, float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db = 0.0f, dz0 = 0.0f, dz1 = 0.0f;
    #pragma unroll
    for (uint ch = 0u; ch < 8u; ++ch) {{
        float4 xv = q4[ch];
        uint sh = ch << 2u;
        db  += dot4_select_f4(b_mask  >> sh, xv);
        dz0 += dot4_select_f4(z0_mask >> sh, xv);
        dz1 += dot4_select_f4(z_msb   >> sh, xv);
    }}
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}

inline void fill_nibble_lut16(float x0, float x1, float x2, float x3, threadgroup float* dst) {{
    float s01 = x0 + x1;
    float s23 = x2 + x3;
    dst[ 0] = 0.0f;      dst[ 1] = x0;        dst[ 2] = x1;        dst[ 3] = s01;
    dst[ 4] = x2;        dst[ 5] = x0 + x2;   dst[ 6] = x1 + x2;   dst[ 7] = s01 + x2;
    dst[ 8] = x3;        dst[ 9] = x0 + x3;   dst[10] = x1 + x3;   dst[11] = s01 + x3;
    dst[12] = s23;       dst[13] = x0 + s23;  dst[14] = x1 + s23;  dst[15] = s01 + s23;
}}

inline float dot_mask_tg_lut(uint mask, const threadgroup float* t_base) {{
    float s0 = t_base[  0u + ((mask      ) & 0xFu)] + t_base[ 16u + ((mask >>  4u) & 0xFu)];
    float s1 = t_base[ 32u + ((mask >>  8u) & 0xFu)] + t_base[ 48u + ((mask >> 12u) & 0xFu)];
    float s2 = t_base[ 64u + ((mask >> 16u) & 0xFu)] + t_base[ 80u + ((mask >> 20u) & 0xFu)];
    float s3 = t_base[ 96u + ((mask >> 24u) & 0xFu)] + t_base[112u + ((mask >> 28u)       )];
    return (s0 + s1) + (s2 + s3);
}}

inline float dot_l5_r4_lut(
    uint w0, uint z_msb, uint a, uint m,
    const threadgroup float* t_base, float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db = dot_mask_tg_lut(b_mask, t_base);
    float dz0 = dot_mask_tg_lut(z0_mask, t_base);
    float dz1 = dot_mask_tg_lut(z_msb, t_base);
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}
"""


@lru_cache(maxsize=32)
def _build_l5_r4_dense_kernel(
    dim: int,
    symmetric: bool = True,
    batch_iters: int = 16,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[Any, int, int]:
    """Build zero-barrier-in-N-loop Metal Dense scorer for `.vpack v3` `l5_r4` (`fs-y0ei`, `fs-mlla`).

    Dispatch policy:
      - `D in {512, 1024}` (`B in {16, 32}`): pure-register `B_sep(reg)` (0 B TG SRAM, 0 barriers,
        8 `float4` query registers pinned per lane; `tg_simds=4` at 512D, `8` at 1024D).
      - `D <= 1536` (`B <= 48`, e.g. `128, 256, 384, 768`): one-time prologue Four-Russians 4-bit
        Nibble LUT `A_once(tg)` (`lanes=4`, `lut_stride=132`, 0 idle lanes, 0 barriers in N loop).
      - `D > 1536` (e.g. `2048`): TG-resident `B_sep(tg)` (`D <= 4096`) or direct scalar `B_sep`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    n_words = l5_r4_words_per_vec(d)
    dual = spec.dual_grid
    sh0_0 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode0)
    sh1_0 = sh0_0 + 1.0
    sh0_1 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode1)
    sh1_1 = sh0_1 + 1.0

    if b in (16, 32):
        mode = "bsep_reg"
        lanes = b
        tg_simds = 8 if b == 32 else 4
        tg_threads = tg_simds * 32
        vecs_per_sg = 32 // lanes
        vecs_per_tg_iter = tg_simds * vecs_per_sg
        prologue = """
    const uint q_base = lane_k * 32u;
    float4 rq0 = float4(q_c_rot[q_base +  0u], q_c_rot[q_base +  1u], q_c_rot[q_base +  2u], q_c_rot[q_base +  3u]);
    float4 rq1 = float4(q_c_rot[q_base +  4u], q_c_rot[q_base +  5u], q_c_rot[q_base +  6u], q_c_rot[q_base +  7u]);
    float4 rq2 = float4(q_c_rot[q_base +  8u], q_c_rot[q_base +  9u], q_c_rot[q_base + 10u], q_c_rot[q_base + 11u]);
    float4 rq3 = float4(q_c_rot[q_base + 12u], q_c_rot[q_base + 13u], q_c_rot[q_base + 14u], q_c_rot[q_base + 15u]);
    float4 rq4 = float4(q_c_rot[q_base + 16u], q_c_rot[q_base + 17u], q_c_rot[q_base + 18u], q_c_rot[q_base + 19u]);
    float4 rq5 = float4(q_c_rot[q_base + 20u], q_c_rot[q_base + 21u], q_c_rot[q_base + 22u], q_c_rot[q_base + 23u]);
    float4 rq6 = float4(q_c_rot[q_base + 24u], q_c_rot[q_base + 25u], q_c_rot[q_base + 26u], q_c_rot[q_base + 27u]);
    float4 rq7 = float4(q_c_rot[q_base + 28u], q_c_rot[q_base + 29u], q_c_rot[q_base + 30u], q_c_rot[q_base + 31u]);
    float4 s01 = (rq0 + rq1) + (rq2 + rq3);
    float4 s23 = (rq4 + rq5) + (rq6 + rq7);
    float4 st = s01 + s23;
    float my_qsum = (st.x + st.y) + (st.z + st.w);
    const uint m_shift = (lane_k & 3u) * 5u;
    const uint sg_shift = 20u + (((lane_k >> 1u) & 1u) * 6u);
"""
        if dual:
            body_sel = """
            uint sg6 = (m4w >> sg_shift) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_bsep_reg(
                w0, z_msb, a, m, rq0, rq1, rq2, rq3, rq4, rq5, rq6, rq7, my_qsum,
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
        else:
            body_sel = """
            float sub_m = SUBGAIN6_LUT[(m4w >> sg_shift) & 0x3Fu];
            float dv = dot_l5_r4_bsep_reg(
                w0, z_msb, a, m, rq0, rq1, rq2, rq3, rq4, rq5, rq6, rq7, my_qsum, SH0_0, SH1_0
            );"""
        inner_loop = f"""
        {{
            uint w0 = row[lane_k];
            uint z_msb = row[{b}u + lane_k];
            uint ap = row[{2 * b}u + (lane_k >> 1u)];
            uint a = ((lane_k & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (lane_k >> 2u)];
            uint m = (m4w >> m_shift) & 31u;{body_sel}
            acc = dv * sub_m;
        }}"""
    elif b <= 48:
        mode = "aonce_tg"
        lanes = 4
        tg_simds = 4
        tg_threads = 128
        vecs_per_sg = 8
        vecs_per_tg_iter = 32
        iters_b = b // lanes
        lut_stride = 132
        prologue = f"""
    threadgroup float tg_lut[{b * lut_stride}];
    threadgroup float qsum_sh[{b}];
    for (uint nb = tid; nb < {b * 8}u; nb += {tg_threads}u) {{
        uint bi = nb >> 3u;
        uint nib = nb & 7u;
        uint q_off = (bi * 8u + nib) * 4u;
        fill_nibble_lut16(
            q_c_rot[q_off + 0u],
            q_c_rot[q_off + 1u],
            q_c_rot[q_off + 2u],
            q_c_rot[q_off + 3u],
            tg_lut + bi * {lut_stride}u + (nib << 4u)
        );
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        const threadgroup float* t = tg_lut + bi * {lut_stride}u;
        qsum_sh[bi] = ((t[15] + t[31]) + (t[47] + t[63])) + ((t[79] + t[95]) + (t[111] + t[127]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if dual:
            body_sel = f"""
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_lut(
                w0, z_msb, a, m, tg_lut + bi * {lut_stride}u, qsum_sh[bi],
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
        else:
            body_sel = f"""
            float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
            float dv = dot_l5_r4_lut(
                w0, z_msb, a, m, tg_lut + bi * {lut_stride}u, qsum_sh[bi], SH0_0, SH1_0
            );"""
        inner_loop = f"""
        #pragma unroll
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{body_sel}
            acc = fma(dv, sub_m, acc);
        }}"""
    else:
        mode = "bsep_tg" if d <= 4096 else "bsep_direct"
        lanes = 16 if (b % 16 == 0) else (8 if (b % 8 == 0) else 4)
        tg_simds = 4
        tg_threads = 128
        vecs_per_sg = 32 // lanes
        vecs_per_tg_iter = tg_simds * vecs_per_sg
        iters_b = b // lanes
        if d <= 4096:
            prologue = f"""
    threadgroup float4 q_sh[{d // 4}];
    threadgroup float qsum_sh[{b}];
    for (uint i = tid; i < {d // 4}u; i += {tg_threads}u) {{
        uint q_off = i * 4u;
        q_sh[i] = float4(q_c_rot[q_off + 0u], q_c_rot[q_off + 1u], q_c_rot[q_off + 2u], q_c_rot[q_off + 3u]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        float s = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {{
            float4 v = q_sh[bi * 8u + ch];
            s += (v.x + v.y) + (v.z + v.w);
        }}
        qsum_sh[bi] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if dual:
                body_sel = """
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_bsep_tg(
                w0, z_msb, a, m, q_sh + bi * 8u, qsum_sh[bi],
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
            else:
                body_sel = """
            float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
            float dv = dot_l5_r4_bsep_tg(
                w0, z_msb, a, m, q_sh + bi * 8u, qsum_sh[bi], SH0_0, SH1_0
            );"""
            inner_loop = f"""
        #pragma unroll
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{body_sel}
            acc = fma(dv, sub_m, acc);
        }}"""
        else:
            prologue = f"""
    threadgroup float qsum_sh[{b}];
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        float s = 0.0f;
        uint q_base = bi * 32u;
        #pragma unroll
        for (uint k = 0u; k < 32u; ++k) s += q_c_rot[q_base + k];
        qsum_sh[bi] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if dual:
                dv_tail = """
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float sh0_b = is_m1 ? SH0_1 : SH0_0;
            float sh1_b = is_m1 ? SH1_1 : SH1_0;
            float cz1_b = is_m1 ? CZ1_1 : CZ1_0;
            float dv = fma((w0 >> 31u) ? sh1_b : sh0_b, qsum_sh[bi], fma(2.0f, db, fma(4.0f, dz0, cz1_b * dz1)));"""
            else:
                dv_tail = """
            float dv = fma((w0 >> 31u) ? SH1_0 : SH0_0, qsum_sh[bi], fma(2.0f, db, fma(4.0f, dz0, 8.0f * dz1)));"""
            inner_loop = f"""
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            uint b_mask, z0_mask;
            recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
            float db = 0.0f, dz0 = 0.0f, dz1 = 0.0f;
            uint q_base = bi * 32u;
            #pragma unroll
            for (uint ch = 0u; ch < 8u; ++ch) {{
                uint off = q_base + ch * 4u;
                float4 xv = float4(q_c_rot[off], q_c_rot[off + 1u], q_c_rot[off + 2u], q_c_rot[off + 3u]);
                uint sh = ch << 2u;
                db  += dot4_select_f4(b_mask  >> sh, xv);
                dz0 += dot4_select_f4(z0_mask >> sh, xv);
                dz1 += dot4_select_f4(z_msb   >> sh, xv);
            }}{dv_tail}
            acc = fma(dv, sub_m, acc);
        }}"""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SH0_0 = {sh0_0:.6f}f;
    constexpr float SH1_0 = {sh1_0:.6f}f;
    constexpr float CZ1_0 = {spec.c_z1_mode0:.6f}f;
    constexpr float SH0_1 = {sh0_1:.6f}f;
    constexpr float SH1_1 = {sh1_1:.6f}f;
    constexpr float CZ1_1 = {spec.c_z1_mode1:.6f}f;

    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;
{prologue}
    const float q_c = q_const[0];
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi_it = 0u; bi_it < BATCH_ITERS; ++bi_it) {{
        const uint n = tg_base + bi_it * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = codes + (size_t)n * N_WORDS;
        float acc = 0.0f;
{inner_loop}
        acc = subwarp_sum_f32<LANES>(acc);
        if (lane_k == 0u) {{
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            scores[n] = (bi_v > 0.0f) ? ((isnan(q_c) || isnan(acc)) ? NAN : 0.0f) : (q_c + fma(acc, sc, bi_v));
        }}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_dense_{mode}_{spec.mode}_d{d}_s{int(symmetric)}_b{batch_iters}",
        input_names=["q_c_rot", "q_const", "codes", "scale_bias"],
        output_names=["scores"],
        header=_build_l5_r4_query_header(spec.mode),
        source=src,
        ensure_row_contiguous=True,
    )
    return kern, vecs_per_tg_iter * batch_iters, tg_threads


def l5_r4_dense_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> Any:
    """Metal `l5_r4` (`11 u32/128D`, 0 B codebook, optional Dual-Grid companding) Dense scorer -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    n_vecs = int(codes_u32.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    kern, vecs_per_tg, tg_threads = _build_l5_r4_dense_kernel(
        dim, symmetric=symmetric, compand_mode=spec.mode
    )
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_c_rot.reshape(-1), q_const.reshape(-1), codes_u32, scale_bias_f16],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * tg_threads, 1, 1),
        threadgroup=(tg_threads, 1, 1),
    )
    return scores


_L5_R4_QTILED_MAX_TG_SRAM_BYTES = 24 * 1024

# Apple10-tuned exact-FP32 Four-Russians Q_TILE=4 dispatch policy (fs-7hvx):
# (chunk_b, lanes, tg_simds, batch_iters), each strictly <= 24 KiB TG SRAM
# with 0-byte XOR nibble bank-swizzle (2.69x-3.05x vs Q-loop, err <= 1.13e-6, 1.0000 Top-10).
_L5_R4_QTILED_DISPATCH_BY_DIM: dict[int, tuple[int, int, int, int]] = {
    384: (12, 4, 8, 16),
    512: (8, 2, 4, 8),
    768: (12, 4, 8, 16),
    1024: (8, 2, 4, 8),
}

_L5_R4_QTILED_F4_HEADER = r"""
template <uint LANES>
inline float4 subwarp_sum_f4(float4 v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

inline void fill_nibble_lut16_f4(
    float4 x0, float4 x1, float4 x2, float4 x3,
    uint swz,
    threadgroup float4* dst
) {
    float4 s01 = x0 + x1;
    float4 s23 = x2 + x3;
    dst[ 0u ^ swz] = float4(0.0f);
    dst[ 1u ^ swz] = x0;
    dst[ 2u ^ swz] = x1;
    dst[ 3u ^ swz] = s01;
    dst[ 4u ^ swz] = x2;
    dst[ 5u ^ swz] = x0 + x2;
    dst[ 6u ^ swz] = x1 + x2;
    dst[ 7u ^ swz] = s01 + x2;
    dst[ 8u ^ swz] = x3;
    dst[ 9u ^ swz] = x0 + x3;
    dst[10u ^ swz] = x1 + x3;
    dst[11u ^ swz] = s01 + x3;
    dst[12u ^ swz] = s23;
    dst[13u ^ swz] = x0 + s23;
    dst[14u ^ swz] = x1 + s23;
    dst[15u ^ swz] = s01 + s23;
}

inline float4 dot_mask_tg_lut_f4(uint mask, const threadgroup float4* t_base) {
    float4 s0 = t_base[  0u + ((mask      ) & 0xFu)] + t_base[ 16u + ((mask >>  4u) & 0xFu)];
    float4 s1 = t_base[ 32u + ((mask >>  8u) & 0xFu)] + t_base[ 48u + ((mask >> 12u) & 0xFu)];
    float4 s2 = t_base[ 64u + ((mask >> 16u) & 0xFu)] + t_base[ 80u + ((mask >> 20u) & 0xFu)];
    float4 s3 = t_base[ 96u + ((mask >> 24u) & 0xFu)] + t_base[112u + ((mask >> 28u)       )];
    return (s0 + s1) + (s2 + s3);
}

inline float4 dot_l5_r4_lut_f4(
    uint w0, uint z_msb, uint a, uint m, uint swz32,
    const threadgroup float4* t_base, float4 qsum,
    float shift0, float shift1, float cz1 = 8.0f
) {
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float4 dz1 = dot_mask_tg_lut_f4(z_msb ^ swz32, t_base);
    float4 db  = dot_mask_tg_lut_f4(b_mask ^ swz32, t_base);
    float4 dz0 = dot_mask_tg_lut_f4(z0_mask ^ swz32, t_base);
    float sh = (w0 >> 31u) ? shift1 : shift0;
    return fma(float4(sh), qsum, fma(float4(2.0f), db, fma(float4(4.0f), dz0, float4(cz1) * dz1)));
}
"""


def _l5_r4_qtiled_dispatch(dim: int) -> tuple[int, int, int, int]:
    """Return `(chunk_b, lanes, tg_simds, batch_iters)` for `Q_TILE=4` `float4` `l5_r4` (`<= 24 KiB` TG SRAM)."""
    d = validate_v3_dim(dim)
    if d in _L5_R4_QTILED_DISPATCH_BY_DIM:
        return _L5_R4_QTILED_DISPATCH_BY_DIM[d]
    b = d // L5_DIM
    if b % 12 == 0:
        return (12, 4, 8, 16)
    if b % 8 == 0:
        return (8, 2, 4, 8)
    return (4, 2, 4, 8)


@lru_cache(maxsize=4)
def _build_l5_r4_qtiled_header(compand_mode: L5R4CompandMode = "none") -> str:
    return _build_l5_r4_query_header(compand_mode) + "\n" + _L5_R4_QTILED_F4_HEADER


@lru_cache(maxsize=64)
def _build_l5_r4_dense_qtiled_kernel(
    dim: int,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[tuple[Any, ...], int, int, int]:
    """Build exact-FP32 `float4` Four-Russians `Q_TILE=4` Metal kernel tuple for `l5_r4` (`fs-7hvx`).

    Uses single-pass execution when `chunk_b == B` (`D in {128, 256, 384}`) and multi-pass Split-K
    (`K = B // chunk_b`) otherwise (`D in {512, 768, 1024, ...}`), keeping TG SRAM strictly `<= 24 KiB`,
    zero `const device T*` casts (safe at `N=1`/`Q=1`), and `#pragma unroll <= 4`.
    Returns `(pass_kernels, vecs_per_tg, tg_threads, tg_sram_bytes)`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    n_words = l5_r4_words_per_vec(d)
    chunk_b, lanes, tg_simds, batch_iters = _l5_r4_qtiled_dispatch(d)
    tg_sram_bytes = chunk_b * 128 * 16  # chunk_b * 128 * sizeof(float4)
    if tg_sram_bytes > _L5_R4_QTILED_MAX_TG_SRAM_BYTES:
        raise ValueError(f"l5_r4 qtiled TG SRAM {tg_sram_bytes} B > {_L5_R4_QTILED_MAX_TG_SRAM_BYTES} B")

    n_chunks = b // chunk_b
    iters_c = chunk_b // lanes
    tg_threads = tg_simds * 32
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = tg_simds * vecs_per_sg
    vecs_per_tg = vecs_per_tg_iter * batch_iters
    n_nibs = chunk_b * 8
    dual = spec.dual_grid
    sh0_0 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode0)
    sh1_0 = sh0_0 + 1.0
    sh0_1 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode1)
    sh1_1 = sh0_1 + 1.0
    unroll_c = f"#pragma unroll({min(iters_c, 4)})" if iters_c > 1 else ""

    def _make_pass(pass_idx: int) -> Any:
        is_first = pass_idx == 0
        is_last = pass_idx == (n_chunks - 1)
        bi_base = f"{pass_idx * chunk_b}u"
        bi_expr = f"{bi_base} + lane_k" if iters_c == 1 else f"{bi_base} + lane_k + it * {lanes}u"
        lbi_expr = "lane_k" if iters_c == 1 else f"lane_k + it * {lanes}u"
        qsum_idx = "0" if iters_c == 1 else "it"
        swz32_expr = f"((({lbi_expr}) & 0xFu) * 0x11111111u)"

        if dual:
            dot_call = f"""
                uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
                float sub_m = SUBGAIN6_LUT[sg6];
                bool is_m1 = (sg6 & 0x20u) != 0u;
                float4 dv = dot_l5_r4_lut_f4(
                    w0, z_msb, a, m, {swz32_expr}, tg_lut + ({lbi_expr}) * 128u, my_qsum[{qsum_idx}],
                    is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
                );"""
        else:
            dot_call = f"""
                float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
                float4 dv = dot_l5_r4_lut_f4(
                    w0, z_msb, a, m, {swz32_expr}, tg_lut + ({lbi_expr}) * 128u, my_qsum[{qsum_idx}], SH0_0, SH1_0
                );"""

        blk_eval = f"""
                uint bi = {bi_expr};
                uint w0 = row[bi];
                uint z_msb = row[{b}u + bi];
                uint ap = row[{2 * b}u + (bi >> 1u)];
                uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
                uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
                uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{dot_call}
                acc = fma(dv, float4(sub_m), acc);"""

        blk_loop = (
            blk_eval
            if iters_c == 1
            else f"""
        {unroll_c}
        for (uint it = 0u; it < {iters_c}u; ++it) {{{blk_eval}
        }}"""
        )

        if is_first and is_last:
            inp_names = ["q_c_rot", "q_const", "codes", "scale_bias"]
            out_names = ["scores"]
            qc_init = """
    float4 q_c = float4(
        (0u < q_cnt) ? float(q_const[q_base + 0u]) : 0.0f,
        (1u < q_cnt) ? float(q_const[q_base + 1u]) : 0.0f,
        (2u < q_cnt) ? float(q_const[q_base + 2u]) : 0.0f,
        (3u < q_cnt) ? float(q_const[q_base + 3u]) : 0.0f
    );"""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            float4 out = (bi_v > 0.0f) ? select(float4(0.0f), float4(NAN), isnan(q_c) || isnan(red)) : (q_c + fma(red, float4(sc), float4(bi_v)));
            if (0u < q_cnt) scores[(size_t)(q_base + 0u) * N + n] = out.x;
            if (1u < q_cnt) scores[(size_t)(q_base + 1u) * N + n] = out.y;
            if (2u < q_cnt) scores[(size_t)(q_base + 2u) * N + n] = out.z;
            if (3u < q_cnt) scores[(size_t)(q_base + 3u) * N + n] = out.w;
        }"""
        elif is_first:
            inp_names = ["q_c_rot", "q_const", "codes"]
            out_names = ["partial_out"]
            qc_init = ""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            if (0u < q_cnt) partial_out[(size_t)(q_base + 0u) * N + n] = red.x;
            if (1u < q_cnt) partial_out[(size_t)(q_base + 1u) * N + n] = red.y;
            if (2u < q_cnt) partial_out[(size_t)(q_base + 2u) * N + n] = red.z;
            if (3u < q_cnt) partial_out[(size_t)(q_base + 3u) * N + n] = red.w;
        }"""
        elif not is_last:
            inp_names = ["q_c_rot", "q_const", "codes", "partial_in"]
            out_names = ["partial_out"]
            qc_init = ""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float4 prev = float4(
                (0u < q_cnt) ? partial_in[(size_t)(q_base + 0u) * N + n] : 0.0f,
                (1u < q_cnt) ? partial_in[(size_t)(q_base + 1u) * N + n] : 0.0f,
                (2u < q_cnt) ? partial_in[(size_t)(q_base + 2u) * N + n] : 0.0f,
                (3u < q_cnt) ? partial_in[(size_t)(q_base + 3u) * N + n] : 0.0f
            );
            float4 tot = prev + red;
            if (0u < q_cnt) partial_out[(size_t)(q_base + 0u) * N + n] = tot.x;
            if (1u < q_cnt) partial_out[(size_t)(q_base + 1u) * N + n] = tot.y;
            if (2u < q_cnt) partial_out[(size_t)(q_base + 2u) * N + n] = tot.z;
            if (3u < q_cnt) partial_out[(size_t)(q_base + 3u) * N + n] = tot.w;
        }"""
        else:
            inp_names = ["q_c_rot", "q_const", "codes", "scale_bias", "partial_in"]
            out_names = ["scores"]
            qc_init = """
    float4 q_c = float4(
        (0u < q_cnt) ? float(q_const[q_base + 0u]) : 0.0f,
        (1u < q_cnt) ? float(q_const[q_base + 1u]) : 0.0f,
        (2u < q_cnt) ? float(q_const[q_base + 2u]) : 0.0f,
        (3u < q_cnt) ? float(q_const[q_base + 3u]) : 0.0f
    );"""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float4 prev = float4(
                (0u < q_cnt) ? partial_in[(size_t)(q_base + 0u) * N + n] : 0.0f,
                (1u < q_cnt) ? partial_in[(size_t)(q_base + 1u) * N + n] : 0.0f,
                (2u < q_cnt) ? partial_in[(size_t)(q_base + 2u) * N + n] : 0.0f,
                (3u < q_cnt) ? partial_in[(size_t)(q_base + 3u) * N + n] : 0.0f
            );
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            float4 tot = prev + red;
            float4 out = (bi_v > 0.0f) ? select(float4(0.0f), float4(NAN), isnan(q_c) || isnan(tot)) : (q_c + fma(tot, float4(sc), float4(bi_v)));
            if (0u < q_cnt) scores[(size_t)(q_base + 0u) * N + n] = out.x;
            if (1u < q_cnt) scores[(size_t)(q_base + 1u) * N + n] = out.y;
            if (2u < q_cnt) scores[(size_t)(q_base + 2u) * N + n] = out.z;
            if (3u < q_cnt) scores[(size_t)(q_base + 3u) * N + n] = out.w;
        }"""

        src = f"""
    constexpr uint D = {d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint Q_TILE = 4u;
    constexpr uint LANES = {lanes}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SH0_0 = {sh0_0:.6f}f;
    constexpr float SH1_0 = {sh1_0:.6f}f;
    constexpr float CZ1_0 = {spec.c_z1_mode0:.6f}f;
    constexpr float SH0_1 = {sh0_1:.6f}f;
    constexpr float SH1_1 = {sh1_1:.6f}f;
    constexpr float CZ1_1 = {spec.c_z1_mode1:.6f}f;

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

    threadgroup float4 tg_lut[{chunk_b * 128}];
    for (uint nb = tid; nb < {n_nibs}u; nb += {tg_threads}u) {{
        uint lbi = nb >> 3u;
        uint bi = {bi_base} + lbi;
        uint nib = nb & 7u;
        uint d_off = bi * 32u + (nib << 2u);
        size_t base0 = (size_t)q_base * D + d_off;
        float4 q0v = (0u < q_cnt) ? float4(float(q_c_rot[base0]), float(q_c_rot[base0 + 1u]), float(q_c_rot[base0 + 2u]), float(q_c_rot[base0 + 3u])) : float4(0.0f);
        float4 q1v = (1u < q_cnt) ? float4(float(q_c_rot[base0 + D]), float(q_c_rot[base0 + D + 1u]), float(q_c_rot[base0 + D + 2u]), float(q_c_rot[base0 + D + 3u])) : float4(0.0f);
        float4 q2v = (2u < q_cnt) ? float4(float(q_c_rot[base0 + 2u * D]), float(q_c_rot[base0 + 2u * D + 1u]), float(q_c_rot[base0 + 2u * D + 2u]), float(q_c_rot[base0 + 2u * D + 3u])) : float4(0.0f);
        float4 q3v = (3u < q_cnt) ? float4(float(q_c_rot[base0 + 3u * D]), float(q_c_rot[base0 + 3u * D + 1u]), float(q_c_rot[base0 + 3u * D + 2u]), float(q_c_rot[base0 + 3u * D + 3u])) : float4(0.0f);
        fill_nibble_lut16_f4(
            float4(q0v.x, q1v.x, q2v.x, q3v.x),
            float4(q0v.y, q1v.y, q2v.y, q3v.y),
            float4(q0v.z, q1v.z, q2v.z, q3v.z),
            float4(q0v.w, q1v.w, q2v.w, q3v.w),
            (lbi & 0xFu),
            tg_lut + lbi * 128u + (nib << 4u)
        );
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 my_qsum[{iters_c}];
    {unroll_c}
    for (uint it = 0u; it < {iters_c}u; ++it) {{
        uint lbi = lane_k + it * {lanes}u;
        uint s15 = 15u ^ (lbi & 0xFu);
        const threadgroup float4* t = tg_lut + lbi * 128u;
        my_qsum[it] = ((t[  0u + s15] + t[ 16u + s15]) + (t[ 32u + s15] + t[ 48u + s15]))
                    + ((t[ 64u + s15] + t[ 80u + s15]) + (t[ 96u + s15] + t[112u + s15]));
    }}{qc_init}
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);
    for (uint bi_it = 0u; bi_it < BATCH_ITERS; ++bi_it) {{
        const uint n = tg_base + bi_it * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;
        auto row = codes + (size_t)n * N_WORDS;
        float4 acc = float4(0.0f);{blk_loop}{wb}
    }}
"""
        return mx.fast.metal_kernel(
            name=f"vpack_l5_r4_f4_sk{n_chunks}p{pass_idx}_c{chunk_b}_l{lanes}_s{tg_simds}_b{batch_iters}_{spec.mode}_d{d}_sym{int(symmetric)}",
            input_names=inp_names,
            output_names=out_names,
            header=_build_l5_r4_qtiled_header(spec.mode),
            source=src,
            ensure_row_contiguous=True,
        )

    return tuple(_make_pass(p) for p in range(n_chunks)), vecs_per_tg, tg_threads, tg_sram_bytes


def l5_r4_dense_batch_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
    force_batched_q1: bool = False,
) -> Any:
    """Exact-FP32 `float4` Four-Russians `Q_TILE=4` batched Metal `l5_r4` scorer -> `[Q, N]` float32 (`fs-7hvx`).

    Delegates `Q == 1` directly to `l5_r4_dense_score_metal` (zero `Q=1` regression) unless
    `force_batched_q1=True` (used for testing small-buffer Metal paths).
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    q_rot_2d = q_c_rot[None, :] if q_c_rot.ndim == 1 else q_c_rot
    q_const_1d = q_const.reshape(-1)
    n_q = int(q_const_1d.shape[0])
    n_vecs = int(codes_u32.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1 and not force_batched_q1:
        return l5_r4_dense_score_metal(
            q_rot_2d[0:1],
            q_const_1d[0:1],
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            compand_mode=spec.mode,
        )[None, :]

    dim = validate_v3_dim(int(q_rot_2d.shape[-1]))
    pass_kerns, vecs_per_tg, tg_threads, _sram = _build_l5_r4_dense_qtiled_kernel(
        dim, symmetric=symmetric, compand_mode=spec.mode
    )
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + 3) // 4

    if len(pass_kerns) == 1:
        (scores,) = pass_kerns[0](  # guard: allow-fp32
            inputs=[q_rot_2d, q_const_1d, codes_u32, scale_bias_f16],
            output_shapes=[(n_q, n_vecs)],
            output_dtypes=[mx.float32],
            grid=(n_tg_x * tg_threads, n_tg_y, 1),
            threadgroup=(tg_threads, 1, 1),
        )
        return scores

    (partial,) = pass_kerns[0](  # guard: allow-fp32
        inputs=[q_rot_2d, q_const_1d, codes_u32],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * tg_threads, n_tg_y, 1),
        threadgroup=(tg_threads, 1, 1),
    )
    for mid_k in pass_kerns[1:-1]:
        (partial,) = mid_k(  # guard: allow-fp32
            inputs=[q_rot_2d, q_const_1d, codes_u32, partial],
            output_shapes=[(n_q, n_vecs)],
            output_dtypes=[mx.float32],
            grid=(n_tg_x * tg_threads, n_tg_y, 1),
            threadgroup=(tg_threads, 1, 1),
        )
    (scores,) = pass_kerns[-1](  # guard: allow-fp32
        inputs=[q_rot_2d, q_const_1d, codes_u32, scale_bias_f16, partial],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * tg_threads, n_tg_y, 1),
        threadgroup=(tg_threads, 1, 1),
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


def _pad_q16_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 16:
        raise ValueError(f"Metal MaxSim Q16 chunk expects 1 <= Q_toks <= 16, got {q_toks}")
    if q_toks == 16:
        return mx.contiguous(arr), 16
    pad_shape = (16 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


@lru_cache(maxsize=16)
def _build_gw1b_maxsim_kernel(dim: int) -> Any:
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
        nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
        return mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )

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
        acc = part if acc is None else mx.where(part <= -1e29, -1e30, acc + part)
    assert acc is not None
    return acc


@lru_cache(maxsize=32)
def _build_pq4d_c16_maxsim_lut_kernel(dim: int, subtract_cb_half_n2: bool = False) -> Any:
    """Exact IEEE-754 FP32 `[G, 16, 16]` LUT builder for `pq4d_c16` MaxSim.

    Computes the 4-term FMA dot product in FP32 (avoiding Apple10 NAX TF32 matmul truncation)
    and outputs `[G, 16, 16]` (`<= 256 KiB` at `D=1024`) so the LUT stays hot in Apple GPU cache.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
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
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup float cb_sh[64];
    if (tid < 64u) cb_sh[tid] = codebook[tid];
{cbh_decl}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint idx = thread_position_in_grid.x;
    const uint total = G * 16u;
    if (idx >= total) return;

    const uint q = idx & 15u;
    const uint gi = idx >> 4;
    const size_t qb = (size_t)q * (G * 4u) + gi * 4u;
    const float q0 = q_pad[qb + 0u];
    const float q1 = q_pad[qb + 1u];
    const float q2 = q_pad[qb + 2u];
    const float q3 = q_pad[qb + 3u];
    const size_t dst = (size_t)gi * 256u + q;
    #pragma unroll(16)
    for (uint c = 0u; c < 16u; ++c) {{
        const uint cb = c * 4u;
        T_t[dst + (c << 4)] = fma(q0, cb_sh[cb + 0u],
                              fma(q1, cb_sh[cb + 1u],
                              fma(q2, cb_sh[cb + 2u],
                                  q3 * cb_sh[cb + 3u]))){cbh_sub};
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_maxsim_lut16{k_suffix}_d{d}",
        input_names=in_names,
        output_names=["T_t"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=32)
def _build_pq4d_c16_maxsim_kernel(dim: int, use_scale_bias: bool = False) -> Any:
    """Cache-tiled `Q_CHUNK=16`, 2-token/simdgroup FP32-LUT `pq4d_c16` MaxSim kernel.

    Uses a `[G, 16, 16]` FP32 LUT (`<= 256 KiB` at `D=1024`) and per-simdgroup `codes_sh[4][16][N_WORDS]`
    (`<= 8 KiB` TG SRAM) with zero cross-simdgroup barriers, keeping every 16-token doc tile
    resident in L1/mid-level cache while preserving exact IEEE-754 FP32 parity across all `Q >= 1`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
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

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint J_TILE = 16u;
    constexpr uint TG_SIMDS = 4u;

    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;
    const uint Q_TOKS = q_toks_param[0];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint h_id = lane >> 4;
    const uint ql = lane & 15u;
    const uint d = threadgroup_position_in_grid.x * TG_SIMDS + sg;
    if (d >= N_DOCS) return;

    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (lane == 0u) doc_scores[d] = -1e30f;
        return;
    }}

    threadgroup uint codes_sh[TG_SIMDS][J_TILE][N_WORDS];
    const float q_c = q_const[ql];
    auto t_lane = T_t + ql;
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

    max_i = max(max_i, simd_shuffle_xor(max_i, ushort(16)));
    float v = (ql < Q_TOKS) ? (max_i + q_c) : 0.0f;
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    if (lane == 0u) doc_scores[d] = v;
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_pq4d_c16_maxsim_q16{k_suffix}_d{d}",
        input_names=in_names,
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
    scale_bias_f16: Any | None = None,
) -> Any:
    """Metal `pq4d_c16` MaxSim scorer (supports arbitrary `Q_toks >= 1`) -> `[N_docs]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    if n_docs <= 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    total_q = int(q_c_rot.shape[0])
    if total_q <= 0:
        nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
        return mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )

    dim = validate_v3_dim(int(q_c_rot.shape[1]))
    g = dim // 4
    use_sb = scale_bias_f16 is not None
    lut_kern = _build_pq4d_c16_maxsim_lut_kernel(dim, subtract_cb_half_n2=(not use_sb))
    kern = _build_pq4d_c16_maxsim_kernel(dim, use_scale_bias=use_sb)
    lut_grid_x = ((g * 16 + 255) // 256) * 256
    n_tg = (n_docs + 3) // 4
    acc: Any | None = None
    for st in range(0, total_q, 16):
        ed = min(st + 16, total_q)
        q_pad, qt = _pad_q16_mx(mx, q_c_rot[st:ed])
        qc_pad, _ = _pad_q16_mx(mx, q_const[st:ed])
        lut_inputs = [q_pad, codebook_f32] if use_sb else [q_pad, codebook_f32, cb_half_n2]
        (t_t_f32,) = lut_kern(  # guard: allow-fp32
            inputs=lut_inputs,
            output_shapes=[(g, 16, 16)],
            output_dtypes=[mx.float32],
            grid=(lut_grid_x, 1, 1),
            threadgroup=(256, 1, 1),
        )
        q_param = mx.array([qt], dtype=mx.uint32)
        k_inputs = [t_t_f32, qc_pad, codes_packed_u32, doc_offsets_i32, q_param]
        if use_sb:
            k_inputs.append(scale_bias_f16)
        (part,) = kern(  # guard: allow-fp32
            inputs=k_inputs,
            output_shapes=[(n_docs,)],
            output_dtypes=[mx.float32],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        acc = part if acc is None else mx.where(part <= -1e29, -1e30, acc + part)
    assert acc is not None
    return acc


@lru_cache(maxsize=16)
def _build_fp16_maxsim_rerank_kernel(dim: int) -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    n_h4 = d // 4

    src = f"""
    constexpr uint D = {d}u;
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

    auto q_row = Q_pad + (size_t)lane * D;
    float max_i = -1e30f;

    for (int j = j0; j < j1; ++j) {{
        auto d_row = doc_toks_f16 + (size_t)j * D;
        float4 acc4 = float4(0.0f);
        #pragma unroll(4)
        for (uint c = 0u; c < N_H4; ++c) {{
            const uint off = c * 4u;
            const float4 dv = float4(d_row[off + 0u], d_row[off + 1u], d_row[off + 2u], d_row[off + 3u]);
            const float4 qv = float4(q_row[off + 0u], q_row[off + 1u], q_row[off + 2u], q_row[off + 3u]);
            acc4 = fma(dv, qv, acc4);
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
    constexpr uint D = {d_valid}u;
    constexpr uint N_H4 = {n_h4}u;
    const uint Q_TOT = (uint)Q_f16_shape[0];
    const uint R_TOT = (uint)cand_idx_shape[1];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.x * 4u + sg;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= Q_TOT || r >= R_TOT) return;

    const uint doc_id = cand_idx[(size_t)qi * R_TOT + r];
    auto q_row = Q_f16 + (size_t)qi * D;
    auto d_row = docs_f16 + (size_t)doc_id * D;

    float acc = 0.0f;
    #pragma unroll(4)
    for (uint i = lane; i < N_H4; i += 32u) {{
        const uint off = i * 4u;
        float4 qv = float4(q_row[off + 0u], q_row[off + 1u], q_row[off + 2u], q_row[off + 3u]);
        float4 dv = float4(d_row[off + 0u], d_row[off + 1u], d_row[off + 2u], d_row[off + 3u]);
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
    if total_q <= 0:
        c_i32 = cand_docs.astype(mx.int32)
        nonempty = doc_offsets_i32[c_i32 + 1] > doc_offsets_i32[c_i32]
        cand_scores = mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        order = mx.argsort(-cand_scores)[:eff_k]
        return cand_docs[order], cand_scores[order]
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
        cand_scores = part if cand_scores is None else mx.where(part <= -1e29, -1e30, cand_scores + part)
    assert cand_scores is not None
    order = mx.argsort(-cand_scores)[:eff_k]
    return cand_docs[order], cand_scores[order]


def _select_topk_indices_2d_metal(
    mx: Any,
    scores_2d: Any,
    k: int,
    *,
    out_dtype: Any,
) -> Any:
    """Select unsorted top-`k` indices along axis -1 of `[Q, N]` FP32 scores.

    Routes qualifying batched shapes (`Q >= 16, N >= 8192` or `Q >= 64, N >= 2048`) to
    single-launch `Hist11Exact` while strictly bypassing `Q == 1` (`B == 1`, Dead-End Row 58)
    and CPU-only mode onto stock `mx.argpartition`.
    """
    n_rows = int(scores_2d.shape[0])
    n_cols = int(scores_2d.shape[-1])
    k_eff = int(k)
    if k_eff <= 0:
        return mx.zeros((n_rows, 0), dtype=out_dtype)
    if k_eff >= n_cols:
        return mx.broadcast_to(mx.arange(n_cols, dtype=out_dtype)[None, :], (n_rows, n_cols))
    if n_rows > 1 and not _cpu_only_env():
        from .topk_metal import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal  # noqa: PLC0415

        if should_use_hist11_topk_metal(n_rows, n_cols, k_eff):
            idx = hist11_fp16bin_topk_f32_metal(scores_2d, k=k_eff)
            return idx if idx.dtype == out_dtype else idx.astype(out_dtype)
    return mx.argpartition(scores_2d, kth=-k_eff, axis=-1)[:, -k_eff:].astype(out_dtype)


# ---------------------------------------------------------------------------
# 4. High-Level `CompressedVPackIndex` (Unified CPU + Lazy Metal Scorer)
# ---------------------------------------------------------------------------


@dataclass
class CompressedVPackIndex:
    """Compressed-domain retrieval index backing `.vpack v3` (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`).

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
    vector_space: str | None = None
    l5_compand_mode: L5R4CompandMode = "none"
    _r1_f32: np.ndarray = field(init=False, repr=False)
    _r2_f32: np.ndarray = field(init=False, repr=False)
    _mlx_cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _pq4d_fastscan_blocks: np.ndarray | None = field(default=None, init=False, repr=False)
    _siftmax_cache: tuple[np.ndarray, np.ndarray, tuple[int, ...], dict[str, np.ndarray]] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.codec = validate_v3_codec(self.codec)
        self.dim = validate_v3_dim(self.dim)
        self.vector_space = validate_vector_space(self.vector_space, dim=self.dim)
        self.l5_compand_mode = validate_l5_r4_compand_mode(self.l5_compand_mode)
        if self.codec != "l5_r4" and self.l5_compand_mode != "none":
            raise ValueError(
                f"l5_compand_mode={self.l5_compand_mode!r} is only valid for codec='l5_r4', got codec={self.codec!r}"
            )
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

    def _get_pq4d_fastscan_blocks(self) -> np.ndarray:
        """Lazily transpose `[N, D/32] uint32` on-disk codes into `[ceil(N/32), D/8, 32]` (<1 ms for 100K×1024D)."""
        if self._pq4d_fastscan_blocks is None:
            self._pq4d_fastscan_blocks = pack_pq4d_c16_fastscan_blocks(self.codes_u32)
        return self._pq4d_fastscan_blocks

    def _get_siftmax_tables(self, rr_store: np.ndarray) -> dict[str, np.ndarray]:
        """Lazily build & cache per-token RaBitQ/SiftMax pruning tables when `prune_mode='siftmax'` is requested."""
        if rr_store is self.rerank_fp16:
            cached = self._siftmax_cache
            if (
                cached is not None
                and cached[0] is rr_store
                and cached[1] is self.mu_f32
                and cached[2] == rr_store.shape
            ):
                return cached[3]
            tables = _build_siftmax_tables_cpu(
                rr_store, self.mu_f32, self._r1_f32, self._r2_f32
            )
            self._siftmax_cache = (rr_store, self.mu_f32, rr_store.shape, tables)
            return tables
        return _build_siftmax_tables_cpu(rr_store, self.mu_f32, self._r1_f32, self._r2_f32)

    def _search_maxsim_siftmax_cpu(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        k: int,
        *,
        rr_store: np.ndarray,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray | None,
        t_sigma: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run opt-in C++17 SIMD probabilistic RaBitQ/SiftMax pruning over exact FP16 Stage-2."""
        n_q, q_toks, dim = int(q_normed.shape[0]), int(q_normed.shape[1]), int(q_normed.shape[2])
        n_docs = max(0, int(offs.size) - 1)
        if n_q == 0 or n_docs == 0 or (allowed_docs is not None and int(allowed_docs.size) == 0):
            return (
                np.full((n_q, k), -1, dtype=np.int32),
                np.full((n_q, k), np.float32(-1e30), dtype=np.float32),
            )
        tables = self._get_siftmax_tables(rr_store)
        q_f16 = np.ascontiguousarray(
            q_normed.astype(np.float16).astype(np.float32).reshape(n_q * q_toks, dim),
            dtype=np.float32,
        )
        q_offs = np.arange(n_q + 1, dtype=np.int32) * np.int32(q_toks)
        q_prep = _prepare_siftmax_queries_cpu(q_f16, self.mu_f32, self._r1_f32, self._r2_f32)
        use_doc_ids = allowed_docs is not None and (
            int(allowed_docs.size) * 4 <= n_docs or int(allowed_docs.size) <= 512
        )
        res_i, res_s = rabitq_siftmax_maxsim_topk_fast(
            q_f16,
            q_prep["q_planes"],
            q_prep["q_min"],
            q_prep["q_delta"],
            q_prep["q_sum_u"],
            q_prep["q_norm"],
            q_prep["q_const"],
            q_prep["q_4b_err"],
            q_offs,
            tables["d_bits"],
            tables["d_pop_sign"],
            tables["d_bias"],
            tables["d_scale"],
            tables["d_sigma"],
            tables["d_det_scale"],
            tables["d_det_eta"],
            tables["d_norm"],
            rr_store,
            offs,
            k=int(k),
            t_sigma=float(t_sigma),
            allow_bitset=None if use_doc_ids else allow_bitset,
            doc_ids=allowed_docs if use_doc_ids else None,
        )
        return res_i, res_s

    def release_views(self) -> None:
        """Drop all buffer references (used before closing backing `mmap` handles)."""
        self._mlx_cache.clear()
        self._pq4d_fastscan_blocks = None
        self._siftmax_cache = None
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
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        vector_space: str | None = None,
    ) -> CompressedVPackIndex:
        """Build a `CompressedVPackIndex` from `[N, D]` embeddings (L2-normalized automatically)."""
        validate_vector_space(vector_space)
        raw_codec = validate_v3_codec(codec)
        eff_l5_cm = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        eff_l5_am = validate_l5_r4_alpha_mode(l5_alpha_mode)
        eff_codec = resolve_v3_codec(raw_codec, use_metal=use_metal, fallback_to_e8=fallback_to_e8)
        applied_l5_cm: L5R4CompandMode = eff_l5_cm if eff_codec == "l5_r4" else "none"
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a 2D array [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        eff_vs = validate_vector_space(vector_space, dim=dim)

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
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)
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
                    vector_space=eff_vs,
                )
            if eff_codec == "pq4d_c16":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                    codebook_f32=np.zeros((16, 4), dtype=np.float32),
                    scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                    vector_space=eff_vs,
                )
            if eff_codec == "l5_r4":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, l5_r4_words_per_vec(dim)), dtype=np.uint32),
                    scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                    vector_space=eff_vs,
                    l5_compand_mode=applied_l5_cm,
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
                vector_space=eff_vs,
            )

        if not has_zero:
            mu_f32 = np.ascontiguousarray(
                np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
            )
        elif bool(np.any(~zero_mask)):
            mu_f32 = np.ascontiguousarray(
                np.mean(normed[~zero_mask], axis=0, dtype=np.float64).astype(np.float32),
                dtype=np.float32,
            )
        else:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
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
            if has_zero:
                assert norms_f16 is not None
                codes_u32[zero_mask] = np.uint32(0)
                norms_f16[zero_mask] = np.float16(-1.0)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                norms_f16=norms_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
            )

        if eff_codec == "pq4d_c16":
            if not has_zero:
                cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
                    d_c_rot,
                    iters=pq_iters,
                    seed=int(fwht_seed) + 1,
                    use_metal=use_metal,
                    return_scale_bias=True,
                )
            elif bool(np.any(~zero_mask)):
                nz_idx = np.flatnonzero(~zero_mask)
                cb_f32, nz_codes, nz_sb = fit_and_encode_pq4d_c16(
                    np.ascontiguousarray(d_c_rot[nz_idx], dtype=np.float32),
                    iters=pq_iters,
                    seed=int(fwht_seed) + 1,
                    use_metal=use_metal,
                    return_scale_bias=True,
                )
                codes_u32 = np.zeros((n_vecs, dim // 32), dtype=np.uint32)
                codes_u32[nz_idx] = nz_codes
                sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
                sb_f16[:, 0] = np.float16(0.0)
                sb_f16[:, 1] = np.float16(1.0)
                sb_f16[nz_idx] = nz_sb
            else:
                cb_f32 = np.zeros((16, 4), dtype=np.float32)
                codes_u32 = np.zeros((n_vecs, dim // 32), dtype=np.uint32)
                sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
                sb_f16[:, 0] = np.float16(0.0)
                sb_f16[:, 1] = np.float16(1.0)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                codebook_f32=cb_f32,
                scale_bias_f16=sb_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
            )

        if eff_codec == "l5_r4":
            codes_u32, sb_f16 = encode_l5_r4(
                d_c_rot,
                symmetric=True,
                encoder=l5_encoder,
                compand_mode=applied_l5_cm,
                alpha_mode=eff_l5_am,
                use_metal=use_metal,
            )
            if has_zero:
                codes_u32[zero_mask] = np.uint32(0)
                sb_f16[zero_mask, 0] = np.float16(0.0)
                sb_f16[zero_mask, 1] = np.float16(1.0)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                scale_bias_f16=sb_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
                l5_compand_mode=applied_l5_cm,
            )

        codes_u32, sb_f16 = encode_e8_2b(d_c_rot, symmetric=True, use_metal=use_metal)
        if has_zero:
            codes_u32[zero_mask] = np.uint32(0)
            sb_f16[zero_mask, 0] = np.float16(0.0)
            sb_f16[zero_mask, 1] = np.float16(1.0)
        return cls(
            codec=eff_codec,
            dim=dim,
            fwht_seed=fwht_seed,
            mu_f32=mu_f32,
            codes_u32=codes_u32,
            scale_bias_f16=sb_f16,
            doc_offsets_i32=offs_i32,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
        )

    @classmethod
    def from_vectors(
        cls,
        vectors: np.ndarray,
        *,
        codec: VPackV3Codec = "gw1b_fwht",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        include_rerank_fp16: bool = True,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        vector_space: str | None = None,
    ) -> CompressedVPackIndex:
        """Build a `.vpack v3` index from `[N, D]` vectors (alias for `build`, works with zero MLX)."""
        return cls.build(
            vectors,
            codec=codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=l5_compand_mode,
            l5_alpha_mode=l5_alpha_mode,
            fallback_to_e8=fallback_to_e8,
            use_metal=use_metal,
            vector_space=vector_space,
        )

    @classmethod
    def open_mmap(
        cls,
        vpack_path: Path | str,
        *,
        trusted_sidecar_digest: str | None = None,
        load_rerank_sidecar: bool = True,
        madvise: bool = True,
        willneed: bool = False,
    ) -> VPackV3MmapHandle:
        """Open a `.vpack v3` container via read-only zero-copy `mmap` with safe `madvise` hints."""
        return open_vpack_v3(
            vpack_path,
            trusted_sidecar_digest=trusted_sidecar_digest,
            load_rerank_sidecar=load_rerank_sidecar,
            madvise=madvise,
            willneed=willneed,
        )

    def append(
        self,
        vectors: np.ndarray,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
    ) -> int:
        """Incrementally append `[M, D]` vectors against frozen `mu_f32` and `codebook_f32` (O(1) refit)."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or int(arr.shape[1]) != self.dim:
            raise ValueError(f"Expected vectors shape [M, {self.dim}], got {arr.shape}")
        n_new = int(arr.shape[0])

        new_offs_i32: np.ndarray | None = None
        if self.is_multi_vector:
            if doc_offsets is None:
                new_offs_i32 = np.arange(n_new + 1, dtype=np.int32)
            else:
                new_offs_i32 = np.ascontiguousarray(doc_offsets, dtype=np.int32)
                if (
                    new_offs_i32.ndim != 1
                    or new_offs_i32.size < 1
                    or int(new_offs_i32[0]) != 0
                    or int(new_offs_i32[-1]) != n_new
                    or bool(np.any(np.diff(new_offs_i32) < 0))
                ):
                    raise ValueError(
                        f"doc_offsets must be 1D, non-decreasing, start at 0, and end at M={n_new}"
                    )
        elif doc_offsets is not None:
            raise ValueError("Cannot pass doc_offsets when appending to a single-vector Dense index")

        if n_new == 0:
            if self.doc_offsets_i32 is not None and new_offs_i32 is not None and new_offs_i32.size > 1:
                tail = np.full((new_offs_i32.size - 1,), self.num_vectors, dtype=np.int32)
                self.doc_offsets_i32 = np.ascontiguousarray(
                    np.concatenate([self.doc_offsets_i32, tail], axis=0), dtype=np.int32
                )
            return 0

        old_n = self.num_vectors
        if old_n == 0 and bool(np.all(self.mu_f32 == np.float32(0.0))):
            built = CompressedVPackIndex.build(
                arr,
                codec=self.codec,
                doc_offsets=new_offs_i32,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                pq_iters=pq_iters,
                l5_encoder=l5_encoder,
                l5_compand_mode=self.l5_compand_mode,
                l5_alpha_mode=l5_alpha_mode,
                use_metal=use_metal,
                vector_space=self.vector_space,
            )
            self.mu_f32 = built.mu_f32
            self.codes_u32 = built.codes_u32
            self.norms_f16 = built.norms_f16
            self.codebook_f32 = built.codebook_f32
            self.scale_bias_f16 = built.scale_bias_f16
            self.rerank_fp16 = built.rerank_fp16
            if self.doc_offsets_i32 is not None and built.doc_offsets_i32 is not None:
                if self.doc_offsets_i32.size > 1:
                    self.doc_offsets_i32 = np.ascontiguousarray(
                        np.concatenate([self.doc_offsets_i32, built.doc_offsets_i32[1:]], axis=0),
                        dtype=np.int32,
                    )
                else:
                    self.doc_offsets_i32 = built.doc_offsets_i32
            self._pq4d_fastscan_blocks = None
            self._siftmax_cache = None
            self._mlx_cache.clear()
            return n_new

        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)
        if self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            has_sb = self.scale_bias_f16 is not None
            if (
                has_sb
                and bool(np.all(self.codebook_f32 == np.float32(0.0)))
                and bool(np.all(self.scale_bias_f16[:, 1] > np.float16(0.0)))
                and bool(np.any(~zero_mask))
            ):
                nz_idx = np.flatnonzero(~zero_mask)
                self.mu_f32 = np.ascontiguousarray(
                    np.mean(normed[nz_idx], axis=0, dtype=np.float64).astype(np.float32),
                    dtype=np.float32,
                )
                d_c_rot_nz = fwht128x2(normed[nz_idx] - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                cb_f32, nz_codes, nz_sb = fit_and_encode_pq4d_c16(
                    d_c_rot_nz,
                    iters=pq_iters,
                    seed=int(self.fwht_seed) + 1,
                    use_metal=use_metal,
                    return_scale_bias=True,
                )
                self.codebook_f32 = cb_f32
                new_codes = np.zeros((n_new, self.dim // 32), dtype=np.uint32)
                new_codes[nz_idx] = nz_codes
                new_sb = np.empty((n_new, 2), dtype=np.float16)
                new_sb[:, 0] = np.float16(0.0)
                new_sb[:, 1] = np.float16(1.0)
                new_sb[nz_idx] = nz_sb
                assert self.scale_bias_f16 is not None
                self.scale_bias_f16 = np.ascontiguousarray(
                    np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
                )
                self.codes_u32 = np.ascontiguousarray(
                    np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
                )
            else:
                enc = encode_pq4d_c16_with_codebook(
                    normed,
                    self.codebook_f32,
                    mu_f32=self.mu_f32,
                    r1_f32=self._r1_f32,
                    r2_f32=self._r2_f32,
                    normalize=False,
                    apply_fwht=True,
                    return_scale_bias=has_sb,
                    use_metal=use_metal,
                )
                if has_sb:
                    new_codes, new_sb = enc  # type: ignore[misc]
                    if has_zero:
                        new_codes[zero_mask] = np.uint32(0)
                        new_sb[zero_mask, 0] = np.float16(0.0)
                        new_sb[zero_mask, 1] = np.float16(1.0)
                    assert self.scale_bias_f16 is not None
                    self.scale_bias_f16 = np.ascontiguousarray(
                        np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
                    )
                else:
                    new_codes = enc  # type: ignore[assignment]
                self.codes_u32 = np.ascontiguousarray(
                    np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
                )
        elif self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            xc = normed - self.mu_f32[None, :]
            new_norms = np.linalg.norm(xc, axis=-1).astype(np.float16)
            new_rot = fwht128x2(xc, self._r1_f32, self._r2_f32)
            new_codes = pack_sign_bits_u32(new_rot)
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_norms[zero_mask] = np.float16(-1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.norms_f16 = np.ascontiguousarray(
                np.concatenate([self.norms_f16, new_norms], axis=0), dtype=np.float16
            )
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            new_rot = fwht128x2(normed - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
            new_codes, new_sb = encode_l5_r4(
                new_rot,
                symmetric=True,
                encoder=l5_encoder,
                compand_mode=self.l5_compand_mode,
                alpha_mode=l5_alpha_mode,
                use_metal=use_metal,
            )
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_sb[zero_mask, 0] = np.float16(0.0)
                new_sb[zero_mask, 1] = np.float16(1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )
        else:
            assert self.scale_bias_f16 is not None
            new_rot = fwht128x2(normed - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
            new_codes, new_sb = encode_e8_2b(new_rot, symmetric=True, use_metal=use_metal)
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_sb[zero_mask, 0] = np.float16(0.0)
                new_sb[zero_mask, 1] = np.float16(1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )

        if self.rerank_fp16 is not None:
            new_rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            self.rerank_fp16 = np.ascontiguousarray(
                np.concatenate([self.rerank_fp16, new_rr], axis=0), dtype=np.float16
            )
        if self.doc_offsets_i32 is not None and new_offs_i32 is not None:
            shifted = new_offs_i32[1:] + np.int32(old_n)
            self.doc_offsets_i32 = np.ascontiguousarray(
                np.concatenate([self.doc_offsets_i32, shifted], axis=0), dtype=np.int32
            )
        self._pq4d_fastscan_blocks = None
        self._siftmax_cache = None
        self._mlx_cache.clear()
        return n_new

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

    def _score_dense_stage1_metal(self, mx: Any, bufs: dict[str, Any], q_mx: Any, *, query_bits: int) -> Any:
        """Single-graph Metal Stage-1 Dense scorer `[Q, N]` across all `.vpack v3` codecs (`fs-bxwc`, `fs-7v2y`)."""
        q_rot, q_bits, q_norm, q_const = q_center_fwht_pack_metal(
            q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
        )
        if self.codec == "gw1b_fwht":
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_mlx(q_rot)
                return gw1b_4bq_dense_batch_score_metal(
                    q_planes, q_delta, q_const, bufs["codes"], bufs["norms"], self.dim
                )
            return gw1b_dense_batch_score_metal(
                q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], self.dim
            )
        if self.codec == "pq4d_c16":
            return pq4d_c16_dense_batch_score_metal(
                q_rot,
                q_const,
                bufs["codebook"],
                bufs["cb_half_n2"],
                bufs["codes"],
                bufs.get("scale_bias"),
            )
        if self.codec == "l5_r4":
            return l5_r4_dense_batch_score_metal(
                q_rot,
                q_const,
                bufs["codes"],
                bufs["scale_bias"],
                compand_mode=self.l5_compand_mode,
            )
        return e8_2b_dense_batch_score_metal(q_rot, q_const, bufs["codes"], bufs["scale_bias"])

    def score_dense(
        self,
        query_vecs: np.ndarray,
        *,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int = 4,
        query_vector_space: str | None = None,
        fastscan: bool = True,
    ) -> np.ndarray:
        """Compute Stage-1 compressed Dense similarity scores `[Q, N]` (`[N]` if 1D query).

        For `gw1b_fwht`, `query_bits=4` (default, `fs-moi3`) applies zero-rebuild 4-bit RaBitQ
        asymmetric query scoring over existing on-disk 1-bit `d_bits` (`2x-5.3x` smaller rerank
        budget at `~1.00x` Stage-1 time), while `query_bits=1` selects the legacy 1-bit symmetric scorer.
        """
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_dense",
        )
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
            sc_all = self._score_dense_stage1_metal(mx, bufs, q_mx, query_bits=query_bits)
            mx.eval(sc_all)  # guard: allow-eval
            out = np.array(sc_all, dtype=np.float32)
            return out[0] if was_1d else out

        q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
            q2, self.mu_f32, self._r1_f32, self._r2_f32
        )
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                out = gw1b_4bq_score_dense_fast(
                    q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim
                )
            else:
                out = gw1b_score_dense_cpu(
                    q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, self.dim, use_fastscan=fastscan
                )
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            if fastscan:
                out = pq4d_c16_score_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self._get_pq4d_fastscan_blocks(),
                    self.scale_bias_f16,
                    num_vectors=self.num_vectors,
                    lut_bits=21,
                )
            else:
                out = pq4d_c16_score_dense_cpu(
                    q_rot, q_const, self.codebook_f32, self.codes_u32, self.scale_bias_f16
                )
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            out = l5_r4_score_dense_cpu(
                q_rot,
                q_const,
                self.codes_u32,
                self.scale_bias_f16,
                compand_mode=self.l5_compand_mode,
                use_fastscan=fastscan,
            )
        else:
            assert self.scale_bias_f16 is not None
            out = e8_2b_score_dense_cpu(
                q_rot, q_const, self.codes_u32, self.scale_bias_f16, use_fastscan=fastscan
            )
        return out[0] if was_1d else out

    def _score_maxsim_agg_raw(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        *,
        agg: DCNegAgg,
        use_metal: bool | Literal["auto"] | None,
        eff_qbits: int,
        query_vector_space: str | None,
        fastscan: bool,
        fastscan_polish_top_r: int,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray | None,
    ) -> np.ndarray:
        """Internal multi-vector MaxSim / negative-agg scorer over validated 3D `[N_q, Q, D]` queries."""
        n_q, q_toks = int(q_normed.shape[0]), int(q_normed.shape[1])
        n_docs = int(offs.size) - 1
        if n_q == 0 or n_docs == 0:
            return np.empty((n_q, n_docs), dtype=np.float32)

        nonempty_mask = np.diff(offs) > 0
        if (allowed_docs is not None and int(allowed_docs.size) == 0) or self.num_vectors == 0:
            return np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)

        if q_toks == 0:
            valid = nonempty_mask.copy()
            if allowed_docs is not None:
                allow_m = np.zeros((n_docs,), dtype=np.bool_)
                allow_m[allowed_docs] = True
                valid &= allow_m
            row = np.where(valid, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            return np.ascontiguousarray(np.broadcast_to(row[None, :], (n_q, n_docs)).copy(), dtype=np.float32)

        mx = _resolve_use_metal(use_metal)
        prefer_cpu_filtered_fs = (
            fastscan
            and use_metal is not True
            and allow_bitset is not None
            and allowed_docs is not None
            and int(allowed_docs.size) < n_docs
        )
        can_metal_ms = (
            mx is not None
            and not prefer_cpu_filtered_fs
            and self.dim <= 2048
            and (
                (self.codec == "gw1b_fwht" and eff_qbits == 1)
                or (self.codec == "pq4d_c16" and self.dim <= 1024)
            )
        )

        out = np.empty((n_q, n_docs), dtype=np.float32)
        if can_metal_ms:
            assert mx is not None
            bufs = self._get_mlx_buffers(mx)
            offs_mx = (
                bufs["doc_offsets"]
                if (offs is self.doc_offsets_i32 and "doc_offsets" in bufs)
                else mx.array(offs, dtype=mx.int32)
            )

            def _metal_doc_scores(q_toks_2d: np.ndarray) -> np.ndarray:
                q_mx = mx.array(q_toks_2d, dtype=mx.float32)  # guard: allow-fp32
                q_rot, q_bits, q_norm, q_const = q_center_fwht_pack_metal(
                    q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                )
                if self.codec == "gw1b_fwht":
                    sc_mx = gw1b_maxsim_score_metal(
                        q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], offs_mx, self.dim
                    )
                else:
                    sc_mx = pq4d_c16_maxsim_score_metal(
                        q_rot,
                        q_const,
                        bufs["codebook"],
                        bufs["cb_half_n2"],
                        bufs["codes"],
                        offs_mx,
                        bufs.get("scale_bias"),
                    )
                mx.eval(sc_mx)  # guard: allow-eval
                return np.array(sc_mx, dtype=np.float32)

            for qi in range(n_q):
                if agg == "max" and q_toks > 1:
                    best = _metal_doc_scores(q_normed[qi, 0:1])
                    for tj in range(1, q_toks):
                        best = np.maximum(best, _metal_doc_scores(q_normed[qi, tj : tj + 1]))
                    out[qi] = best
                else:
                    sc = _metal_doc_scores(q_normed[qi])
                    if agg == "mean" and q_toks > 1:
                        sc = sc.copy()
                        sc[nonempty_mask] = sc[nonempty_mask] / np.float32(q_toks)
                    out[qi] = sc
        elif fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            valid_div = nonempty_mask.copy()
            if allowed_docs is not None:
                allow_m = np.zeros((n_docs,), dtype=np.bool_)
                allow_m[allowed_docs] = True
                valid_div &= allow_m
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if agg == "max" and q_toks > 1:
                    best = pq4d_c16_score_maxsim_fastscan(
                        q_rot[0:1],
                        q_const[0:1],
                        self.codebook_f32,
                        packed,
                        offs,
                        self.scale_bias_f16,
                        raw_codes=self.codes_u32,
                        polish_top_r=int(fastscan_polish_top_r),
                        allow_bitset=allow_bitset,
                    )
                    for tj in range(1, q_toks):
                        sc_j = pq4d_c16_score_maxsim_fastscan(
                            q_rot[tj : tj + 1],
                            q_const[tj : tj + 1],
                            self.codebook_f32,
                            packed,
                            offs,
                            self.scale_bias_f16,
                            raw_codes=self.codes_u32,
                            polish_top_r=int(fastscan_polish_top_r),
                            allow_bitset=allow_bitset,
                        )
                        best = np.maximum(best, sc_j)
                    out[qi] = best
                else:
                    sc = pq4d_c16_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        packed,
                        offs,
                        self.scale_bias_f16,
                        raw_codes=self.codes_u32,
                        polish_top_r=int(fastscan_polish_top_r),
                        allow_bitset=allow_bitset,
                    )
                    if agg == "mean" and q_toks > 1:
                        sc = sc.copy()
                        sc[valid_div] = sc[valid_div] / np.float32(q_toks)
                    out[qi] = sc
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 1:
            assert self.norms_f16 is not None
            for qi in range(n_q):
                _, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = gw1b_1bq_score_maxsim_fast(
                    q_bits,
                    q_norm,
                    q_const,
                    self.codes_u32,
                    self.norms_f16,
                    offs,
                    self.dim,
                    agg=agg,
                    allow_bitset=allow_bitset,
                )
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 4:
            assert self.norms_f16 is not None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                out[qi] = gw1b_4bq_score_maxsim_fast(
                    q_planes,
                    q_delta,
                    q_const,
                    self.codes_u32,
                    self.norms_f16,
                    offs,
                    self.dim,
                    agg=agg,
                    allow_bitset=allow_bitset,
                )
        elif fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = e8_2b_score_maxsim_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    offs,
                    agg=agg,
                    allow_bitset=allow_bitset,
                )
        elif fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = l5_r4_score_maxsim_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    offs,
                    compand_mode=self.l5_compand_mode,
                    agg=agg,
                    allow_bitset=allow_bitset,
                )
        else:
            use_metal_dense = (
                use_metal
                if (
                    self.codec in ("e8_2b", "l5_r4")
                    or (self.codec == "gw1b_fwht" and eff_qbits == 4)
                )
                else False
            )
            for qi in range(n_q):
                tok_scores = self.score_dense(
                    q_normed[qi],
                    use_metal=use_metal_dense,
                    query_bits=eff_qbits,
                    query_vector_space=query_vector_space,
                    fastscan=fastscan,
                )
                out[qi] = _maxsim_aggregate_with_mode_cpu(tok_scores, offs, agg=agg)

        if not bool(np.all(nonempty_mask)):
            out[:, ~nonempty_mask] = np.float32(-1e30)
        if allowed_docs is not None:
            allow_m = np.zeros((n_docs,), dtype=np.bool_)
            allow_m[allowed_docs] = True
            out[:, ~allow_m] = np.float32(-1e30)
        return out

    def _score_dc_maxsim_sparse_subset(
        self,
        qp_norm: np.ndarray,
        qn_norm: np.ndarray | None,
        offs: np.ndarray,
        allowed_docs: np.ndarray,
        *,
        alpha: float,
        neg_agg: DCNegAgg,
        eff_qbits: int,
        fastscan: bool,
        fastscan_polish_top_r: int,
    ) -> np.ndarray:
        """O(n_allowed) sparse-filtered DC-MaxSim scorer sharing gathered subset tokens across `q_pos`/`q_neg`."""
        n_q = int(qp_norm.shape[0])
        n_docs = int(offs.size) - 1
        n_allowed = int(allowed_docs.size)
        out = np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)
        if n_q == 0 or n_allowed == 0 or self.num_vectors == 0:
            return out

        starts = offs[allowed_docs]
        ends = offs[allowed_docs + 1]
        lens = ends - starts
        sub_offsets = np.zeros((n_allowed + 1,), dtype=np.int32)
        np.cumsum(lens, out=sub_offsets[1:])
        total_sub_toks = int(sub_offsets[-1])
        if total_sub_toks == 0:
            return out

        valid_sub = lens > 0
        q_pos_toks = int(qp_norm.shape[1])
        has_neg = qn_norm is not None and alpha > 0.0 and int(qn_norm.shape[1]) > 0

        use_fused_docids = (
            fastscan
            and n_docs <= 262144
            and (
                (self.codec == "gw1b_fwht" and eff_qbits in (1, 4))
                or self.codec in ("e8_2b", "l5_r4")
            )
        )
        if use_fused_docids:
            def _score_fused_one(q_2d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
                qt = int(q_2d.shape[0])
                if qt == 0:
                    return np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_2d, self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        full_sc = gw1b_4bq_score_maxsim_fast(
                            q_planes,
                            q_delta,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            agg=agg,
                            doc_ids=allowed_docs,
                        )
                    else:
                        full_sc = gw1b_1bq_score_maxsim_fast(
                            q_bits,
                            q_norm,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            agg=agg,
                            doc_ids=allowed_docs,
                        )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    full_sc = l5_r4_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        compand_mode=self.l5_compand_mode,
                        agg=agg,
                        doc_ids=allowed_docs,
                    )
                else:
                    assert self.scale_bias_f16 is not None
                    full_sc = e8_2b_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        agg=agg,
                        doc_ids=allowed_docs,
                    )
                return np.ascontiguousarray(full_sc[allowed_docs], dtype=np.float32)

            for qi in range(n_q):
                s_pos_sub = (
                    np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                    if q_pos_toks == 0
                    else _score_fused_one(qp_norm[qi], "sum")
                )
                if not has_neg:
                    out[qi, allowed_docs] = s_pos_sub
                else:
                    assert qn_norm is not None
                    s_neg_sub = _score_fused_one(qn_norm[qi], neg_agg)
                    out[qi, allowed_docs] = _combine_dc_scores(
                        s_pos_sub, s_neg_sub, alpha, valid_mask=valid_sub
                    )
            return out

        spans = [
            np.arange(int(s), int(e), dtype=np.int32)
            for s, e in zip(starts.tolist(), ends.tolist())
            if e > s
        ]
        flat_toks = np.concatenate(spans)

        use_pq_fs = fastscan and self.codec == "pq4d_c16" and total_sub_toks >= 128
        sub_codes_u32 = (
            np.ascontiguousarray(self.codes_u32[flat_toks], dtype=np.uint32) if use_pq_fs else None
        )
        sub_packed = (
            pack_pq4d_c16_fastscan_blocks(sub_codes_u32) if sub_codes_u32 is not None else None
        )
        sub_sb_f16 = (
            np.ascontiguousarray(self.scale_bias_f16[flat_toks], dtype=np.float16)
            if (use_pq_fs and self.scale_bias_f16 is not None)
            else None
        )

        def _score_sub_one(q_2d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
            qt = int(q_2d.shape[0])
            if qt == 0:
                return np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                q_2d, self.mu_f32, self._r1_f32, self._r2_f32
            )
            if sub_packed is not None:
                assert self.codebook_f32 is not None
                if agg == "max" and qt > 1:
                    best = pq4d_c16_score_maxsim_fastscan(
                        q_rot[0:1],
                        q_const[0:1],
                        self.codebook_f32,
                        sub_packed,
                        sub_offsets,
                        sub_sb_f16,
                        raw_codes=sub_codes_u32,
                        polish_top_r=int(fastscan_polish_top_r),
                    )
                    for tj in range(1, qt):
                        sc_j = pq4d_c16_score_maxsim_fastscan(
                            q_rot[tj : tj + 1],
                            q_const[tj : tj + 1],
                            self.codebook_f32,
                            sub_packed,
                            sub_offsets,
                            sub_sb_f16,
                            raw_codes=sub_codes_u32,
                            polish_top_r=int(fastscan_polish_top_r),
                        )
                        best = np.maximum(best, sc_j)
                    return best
                sc = pq4d_c16_score_maxsim_fastscan(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    sub_packed,
                    sub_offsets,
                    sub_sb_f16,
                    raw_codes=sub_codes_u32,
                    polish_top_r=int(fastscan_polish_top_r),
                )
                if agg == "mean" and qt > 1:
                    sc = sc.copy()
                    sc[valid_sub] = sc[valid_sub] / np.float32(qt)
                return sc
            tok_sc = self._score_dense_subset_cpu(
                q_rot, q_bits, q_norm, q_const, flat_toks, query_bits=eff_qbits, fastscan=fastscan
            )
            return _maxsim_aggregate_with_mode_cpu(tok_sc, sub_offsets, agg=agg)

        for qi in range(n_q):
            s_pos_sub = (
                np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                if q_pos_toks == 0
                else _score_sub_one(qp_norm[qi], "sum")
            )
            if not has_neg:
                out[qi, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_sub_one(qn_norm[qi], neg_agg)
                out[qi, allowed_docs] = _combine_dc_scores(
                    s_pos_sub, s_neg_sub, alpha, valid_mask=valid_sub
                )
        return out

    def score_dc_maxsim(
        self,
        q_pos: np.ndarray,
        q_neg: np.ndarray | None = None,
        *,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        fastscan: bool = True,
        fastscan_polish_top_r: int = 64,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact Difference-of-Convex `DC-MaxSim` document scores over existing `.vpack v3` codecs.

        Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} s(q-, d))`
        with zero index format changes and zero extra index RAM across `gw1b_fwht` (`query_bits=1`
        or `4`), `pq4d_c16`, `e8_2b`, and `l5_r4`. When `q_neg is None`, `neg_weight == 0.0`, or
        `q_neg` is empty (`Q- == 0`), returns exact bit-identical `score_maxsim` scores.
        """
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_dc_maxsim",
        )
        alpha = _validate_neg_weight(neg_weight)
        eff_agg = validate_dc_neg_agg(neg_agg)
        qb_opt = _validate_query_bits_opt(query_bits)
        eff_qbits = qb_opt if qb_opt is not None else (1 if self.codec == "gw1b_fwht" else 4)
        _resolve_use_metal(use_metal)

        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("score_dc_maxsim requires `doc_offsets` on the index or as an argument")
        if doc_offsets is None:
            offs = _validate_doc_offsets(offs, self.num_vectors)
        n_docs = int(offs.size) - 1

        allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
        qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, self.dim)
        n_q = int(qp_raw.shape[0])
        if n_q == 0 or n_docs == 0:
            empty = np.empty((n_q, n_docs), dtype=np.float32)
            return empty[0] if was_single else empty

        has_neg = qn_raw is not None and alpha > 0.0 and int(qn_raw.shape[1]) > 0
        # Zero-overhead bit-identical identity path when positive-only & unfiltered
        if (
            not has_neg
            and allow_bs is None
            and qb_opt is None
            and int(qp_raw.shape[1]) > 0
            and self.num_vectors > 0
        ):
            out = self.score_maxsim(
                qp_raw,
                doc_offsets=None if doc_offsets is None else offs,
                use_metal=use_metal,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
            )
            return out[0] if was_single else out

        qp_norm = l2_normalize_f32(qp_raw)
        qn_norm = l2_normalize_f32(qn_raw) if has_neg and qn_raw is not None else None

        if allowed_docs is not None and (int(allowed_docs.size) * 4 <= n_docs or int(allowed_docs.size) <= 512):
            out = self._score_dc_maxsim_sparse_subset(
                qp_norm,
                qn_norm,
                offs,
                allowed_docs,
                alpha=alpha,
                neg_agg=eff_agg,
                eff_qbits=eff_qbits,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
            )
            return out[0] if was_single else out

        s_pos = self._score_maxsim_agg_raw(
            qp_norm,
            offs,
            agg="sum",
            use_metal=use_metal,
            eff_qbits=eff_qbits,
            query_vector_space=query_vector_space,
            fastscan=fastscan,
            fastscan_polish_top_r=fastscan_polish_top_r,
            allow_bitset=allow_bs,
            allowed_docs=allowed_docs,
        )
        if not has_neg:
            return s_pos[0] if was_single else s_pos

        assert qn_norm is not None
        s_neg = self._score_maxsim_agg_raw(
            qn_norm,
            offs,
            agg=eff_agg,
            use_metal=use_metal,
            eff_qbits=eff_qbits,
            query_vector_space=query_vector_space,
            fastscan=fastscan,
            fastscan_polish_top_r=fastscan_polish_top_r,
            allow_bitset=allow_bs,
            allowed_docs=allowed_docs,
        )
        valid_mask = np.diff(offs) > 0
        if allowed_docs is not None:
            allow_m = np.zeros((n_docs,), dtype=np.bool_)
            allow_m[allowed_docs] = True
            valid_mask &= allow_m
        out = _combine_dc_scores(s_pos, s_neg, alpha, valid_mask=valid_mask)
        return out[0] if was_single else out

    def score_maxsim(
        self,
        query_toks: np.ndarray,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        fastscan: bool = True,
        fastscan_polish_top_r: int = 64,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute Stage-1 compressed `MaxSim` (or opt-in `DC-MaxSim` when `q_neg` is given) document scores.

        Accepts `[Q_toks, D]` (returns `[N_docs]`) or `[N_q, Q_toks, D]` (returns `[N_q, N_docs]`).
        When `q_neg is None` and optional DC/filter arguments are omitted, executes the zero-overhead
        bit-identical legacy `MaxSim` fast path.
        """
        if (
            q_neg is not None
            or type(neg_weight) not in (int, float)
            or neg_weight != 1.0
            or type(neg_agg) is not str
            or neg_agg != "sum"
            or query_bits is not None
            or allow_ids is not None
            or allow_mask is not None
            or allow_bitset is not None
        ):
            return self.score_dc_maxsim(
                query_toks,
                q_neg,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                doc_offsets=doc_offsets,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                allow_bitset=allow_bitset,
            )
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_maxsim",
        )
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
                        q_rot,
                        q_const,
                        bufs["codebook"],
                        bufs["cb_half_n2"],
                        bufs["codes"],
                        offs_mx,
                        bufs.get("scale_bias"),
                    )
                mx.eval(sc_mx)  # guard: allow-eval
                out[qi] = np.array(sc_mx, dtype=np.float32)
            return out[0] if was_2d else out

        # CPU fallback (covers all 4 codecs including `e8_2b` & `l5_r4`; match Metal `gw1b_maxsim_score_metal` 1bQ)
        out = np.empty((n_q, n_docs), dtype=np.float32)
        if fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = pq4d_c16_score_maxsim_fastscan(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    packed,
                    offs,
                    self.scale_bias_f16,
                    raw_codes=self.codes_u32,
                    polish_top_r=int(fastscan_polish_top_r),
                )
            return out[0] if was_2d else out
        if fastscan and self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            for qi in range(n_q):
                _, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = gw1b_1bq_score_maxsim_fast(
                    q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, offs, self.dim, agg="sum"
                )
            return out[0] if was_2d else out
        if fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = e8_2b_score_maxsim_fastscan(
                    q_rot, q_const, self.codes_u32, self.scale_bias_f16, offs, agg="sum"
                )
            return out[0] if was_2d else out
        if fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                out[qi] = l5_r4_score_maxsim_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    offs,
                    compand_mode=self.l5_compand_mode,
                    agg="sum",
                )
            return out[0] if was_2d else out
        for qi in range(n_q):
            tok_scores = self.score_dense(
                q_normed[qi],
                use_metal=use_metal if self.codec in ("e8_2b", "l5_r4") else False,
                query_bits=1 if self.codec == "gw1b_fwht" else 4,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
            )
            out[qi] = maxsim_aggregate_cpu(tok_scores, offs)
        return out[0] if was_2d else out

    def _score_dense_subset_cpu(
        self,
        q_rot: np.ndarray,
        q_bits: np.ndarray,
        q_norm: np.ndarray,
        q_const: np.ndarray,
        subset_ids: np.ndarray,
        *,
        query_bits: int = 4,
        fastscan: bool = True,
    ) -> np.ndarray:
        """Score `[Q, M]` strictly over the indexed `subset_ids` without touching disallowed rows."""
        sub_codes = np.ascontiguousarray(self.codes_u32[subset_ids], dtype=np.uint32)
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            sub_norms = np.ascontiguousarray(self.norms_f16[subset_ids], dtype=np.float16)
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                return gw1b_4bq_score_dense_fast(
                    q_planes, q_delta, q_const, sub_codes, sub_norms, self.dim
                )
            return gw1b_score_dense_cpu(
                q_bits, q_norm, q_const, sub_codes, sub_norms, self.dim, use_fastscan=fastscan
            )
        if self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            sub_sb = (
                np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
                if self.scale_bias_f16 is not None
                else None
            )
            return pq4d_c16_score_dense_cpu(q_rot, q_const, self.codebook_f32, sub_codes, sub_sb)
        if self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            sub_sb = np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
            return l5_r4_score_dense_cpu(
                q_rot, q_const, sub_codes, sub_sb, compand_mode=self.l5_compand_mode, use_fastscan=fastscan
            )
        assert self.scale_bias_f16 is not None
        sub_sb = np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
        return e8_2b_score_dense_cpu(q_rot, q_const, sub_codes, sub_sb, use_fastscan=fastscan)

    def _search_dense_filtered(
        self,
        q2: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        rr_store: np.ndarray | None,
        use_metal: bool | Literal["auto"] | None,
        query_bits: int,
        query_vector_space: str | None,
        allow_bitset: np.ndarray,
        allowed_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """In-scan filtered Dense Top-K (never post-filters Top-K; 0 leaked disallowed IDs)."""
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        n_allowed = int(allowed_ids.size)
        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
        if q_n == 0 or n_allowed == 0:
            return out_idx, out_sc

        eff_k = min(int(k), n_allowed)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_allowed)

        # Direct exact FP16 fast path when allowed set fits within rerank budget
        if rr_store is not None and eff_r >= n_allowed and n_allowed <= 4096:
            sub_rr = rr_store[allowed_ids].astype(np.float32)
            q_f16 = q2.astype(np.float16).astype(np.float32)
            exact_sc = (q_f16 @ sub_rr.T).astype(np.float32)
            for qi in range(q_n):
                row = exact_sc[qi]
                part = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                sub_ids = allowed_ids[part]
                sub_vals = row[part]
                order = np.lexsort((sub_ids, -sub_vals))
                out_idx[qi, :eff_k] = sub_ids[order]
                out_sc[qi, :eff_k] = sub_vals[order]
            return out_idx, out_sc

        mx = _resolve_use_metal(use_metal)

        # Sparse CPU filter: score ONLY allowed_ids in O(n_allowed)
        if mx is None and (n_allowed * 4 <= n_vecs or n_allowed <= 2048):
            q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            sub_stage1 = self._score_dense_subset_cpu(
                q_rot, q_bits, q_norm, q_const, allowed_ids, query_bits=query_bits
            )
            for qi in range(q_n):
                row = sub_stage1[qi]
                if rr_store is not None:
                    loc_c = (
                        np.argpartition(-row, eff_r - 1)[:eff_r]
                        if eff_r < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_ids[loc_c]
                    q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                    cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                    order = np.lexsort((cids, -cand_sc))[:eff_k]
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = cand_sc[order]
                else:
                    loc_c = (
                        np.argpartition(-row, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_ids[loc_c]
                    sub_vals = row[loc_c]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
            return out_idx, out_sc

        # Dense CPU filter: take Wave 1 C++ in-scan allow_bitset fast-path when available
        stage1_k = eff_r if rr_store is not None else eff_k
        if mx is None and self.codec == "pq4d_c16":
            pq_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", None)
            if not _fn_accepts_kwarg(pq_fn, "allow_bitset"):
                pq_fn = pq4d_c16_topk_dense_fastscan
            if _fn_accepts_kwarg(pq_fn, "allow_bitset"):
                assert self.codebook_f32 is not None
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q2, self.mu_f32, self._r1_f32, self._r2_f32
                )
                cand_ids_all, cand_sc_all = pq_fn(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self._get_pq4d_fastscan_blocks(),
                    self.scale_bias_f16,
                    num_vectors=n_vecs,
                    k=stage1_k,
                    raw_codes=self.codes_u32,
                    allow_bitset=allow_bitset,
                )
                if rr_store is None:
                    out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                    out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                    return out_idx, out_sc
                for qi in range(q_n):
                    cids = cand_ids_all[qi, :eff_r]
                    cids = cids[cids >= 0]
                    if cids.size == 0:
                        continue
                    q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                    cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                    take = min(eff_k, int(cids.size))
                    order = np.lexsort((cids, -cand_sc))[:take]
                    out_idx[qi, :take] = cids[order]
                    out_sc[qi, :take] = cand_sc[order]
                return out_idx, out_sc

        if mx is None and self.codec == "gw1b_fwht" and query_bits == 4 and _fn_accepts_kwarg(
            gw1b_4bq_topk_dense_fast, "allow_bitset"
        ):
            assert self.norms_f16 is not None
            q_rot, _, _, q_const = prepare_queries_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            cand_ids_all, cand_sc_all = gw1b_4bq_topk_dense_fast(
                q_planes,
                q_delta,
                q_const,
                self.codes_u32,
                self.norms_f16,
                self.dim,
                k=stage1_k,
                allow_bitset=allow_bitset,
            )
            if rr_store is None:
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if mx is None and self.codec == "gw1b_fwht" and query_bits == 1:
            assert self.norms_f16 is not None
            _, q_bits, q_norm, q_const = prepare_queries_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            cand_ids_all, cand_sc_all = gw1b_1bq_topk_dense(
                q_bits,
                q_norm,
                q_const,
                self.codes_u32,
                self.norms_f16,
                self.dim,
                k=stage1_k,
                allow_bitset=allow_bitset,
            )
            if rr_store is None:
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if mx is None and self.codec in ("l5_r4", "e8_2b"):
            assert self.scale_bias_f16 is not None
            q_rot, _, _, q_const = prepare_queries_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            if self.codec == "l5_r4":
                cand_ids_all, cand_sc_all = l5_r4_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    compand_mode=self.l5_compand_mode,
                    allow_bitset=allow_bitset,
                )
            else:
                cand_ids_all, cand_sc_all = e8_2b_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    allow_bitset=allow_bitset,
                )
            if rr_store is None:
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        # General in-scan mask before top-R/top-K (strictly indexes allowed_ids so 0 disallowed IDs can leak)
        stage1 = self.score_dense(
            q2,
            use_metal=use_metal,
            query_bits=query_bits,
            query_vector_space=query_vector_space,
            fastscan=True,
        )
        for qi in range(q_n):
            row_allowed = stage1[qi, allowed_ids]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row_allowed, eff_r - 1)[:eff_r]
                    if eff_r < n_allowed
                    else np.arange(n_allowed)
                )
                cids = allowed_ids[loc_c]
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                order = np.lexsort((cids, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cids[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row_allowed, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                cids = allowed_ids[loc_c]
                sub_vals = row_allowed[loc_c]
                order = np.lexsort((cids, -sub_vals))
                out_idx[qi, :eff_k] = cids[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return out_idx, out_sc

    def search_dense(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
        *,
        rerank_top_r: int = DEFAULT_DENSE_RERANK_TOP_R,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int = 4,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Dense index returning `(top_k_indices [Q, k], top_k_scores [Q, k])`."""
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_dense",
        )
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        allow_bitset, allowed_ids = _resolve_allow_filter(allow_ids, allow_mask, n_vecs)
        if q_n == 0 or n_vecs == 0:
            ei = np.full((q_n, k), -1, dtype=np.int32)
            es = np.full((q_n, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_1d else (ei, es)

        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16
        if allow_bitset is not None:
            assert allowed_ids is not None
            f_idx, f_sc = self._search_dense_filtered(
                q2,
                int(k),
                rerank_top_r=rerank_top_r,
                rr_store=rr_store,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                allow_bitset=allow_bitset,
                allowed_ids=allowed_ids,
            )
            return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)

        eff_k = min(int(k), n_vecs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_vecs)

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048:
            bufs = self._get_mlx_buffers(mx, need_rerank=(rerank_fp16 is None and self.rerank_fp16 is not None))
            rr_mx = (
                mx.array(rerank_fp16, dtype=mx.float16)
                if rerank_fp16 is not None
                else bufs.get("rerank_fp16")
            )
            q_mx = mx.array(q2, dtype=mx.float32)  # guard: allow-fp32
            if rr_mx is not None and eff_r >= n_vecs:
                all_ids_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.uint32)[None, :], (q_n, n_vecs))
                all_sc = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, all_ids_mx, self.dim)
                if eff_k < n_vecs:
                    cand_mx = _select_topk_indices_2d_metal(mx, all_sc, eff_k, out_dtype=mx.int32)
                    cand_sc_mx = mx.take_along_axis(all_sc, cand_mx, axis=-1)
                else:
                    cand_mx = all_ids_mx.astype(mx.int32)
                    cand_sc_mx = all_sc
            else:
                stage1_mx = self._score_dense_stage1_metal(mx, bufs, q_mx, query_bits=query_bits)
                if rr_mx is not None:
                    cand_mx = _select_topk_indices_2d_metal(mx, stage1_mx, eff_r, out_dtype=mx.uint32)
                    cand_sc_mx = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, cand_mx, self.dim)
                elif eff_k < n_vecs:
                    cand_mx = _select_topk_indices_2d_metal(mx, stage1_mx, eff_k, out_dtype=mx.int32)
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

        if self.codec in ("pq4d_c16", "l5_r4", "e8_2b", "gw1b_fwht"):
            q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(q2, self.mu_f32, self._r1_f32, self._r2_f32)
            stage1_k = eff_r if rr_store is not None else eff_k
            if self.codec == "pq4d_c16":
                assert self.codebook_f32 is not None
                cand_ids_all, cand_sc_all = pq4d_c16_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self._get_pq4d_fastscan_blocks(),
                    self.scale_bias_f16,
                    num_vectors=n_vecs,
                    k=stage1_k,
                    raw_codes=self.codes_u32,
                )
            elif self.codec == "l5_r4":
                assert self.scale_bias_f16 is not None
                cand_ids_all, cand_sc_all = l5_r4_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    compand_mode=self.l5_compand_mode,
                )
            elif self.codec == "e8_2b":
                assert self.scale_bias_f16 is not None
                cand_ids_all, cand_sc_all = e8_2b_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                )
            elif query_bits == 4:
                assert self.norms_f16 is not None
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                cand_ids_all, cand_sc_all = gw1b_4bq_topk_dense_fast(
                    q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim, k=stage1_k
                )
            else:
                assert self.norms_f16 is not None
                cand_ids_all, cand_sc_all = gw1b_1bq_topk_dense(
                    q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, self.dim, k=stage1_k
                )
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            if rr_store is None:
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        stage1 = self.score_dense(
            q2,
            use_metal=use_metal,
            query_bits=query_bits,
            query_vector_space=query_vector_space,
        )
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

    def _search_maxsim_filtered(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        rr_store: np.ndarray | None,
        use_metal: bool | Literal["auto"] | None,
        query_vector_space: str | None,
        allow_bitset: np.ndarray,
        allowed_docs: np.ndarray,
        query_bits: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """In-scan filtered Multi-Vector MaxSim Top-K (0 leaked disallowed docs)."""
        n_q = int(q_normed.shape[0])
        n_docs = max(0, int(offs.size) - 1)
        n_allowed = int(allowed_docs.size)
        out_idx = np.full((n_q, k), -1, dtype=np.int32)
        out_sc = np.full((n_q, k), -1e30, dtype=np.float32)
        if n_q == 0 or n_allowed == 0:
            return out_idx, out_sc

        eff_qbits = int(query_bits) if query_bits is not None else (1 if self.codec == "gw1b_fwht" else 4)
        eff_k = min(int(k), n_allowed)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_allowed)

        # Sparse filter: gather ONLY tokens of allowed_docs for O(n_allowed) scoring!
        if n_allowed * 4 <= n_docs or n_allowed <= 512:
            starts = offs[allowed_docs]
            ends = offs[allowed_docs + 1]
            lens = ends - starts
            sub_offsets = np.zeros((n_allowed + 1,), dtype=np.int32)
            np.cumsum(lens, out=sub_offsets[1:])
            total_sub_toks = int(sub_offsets[-1])
            if total_sub_toks == 0:
                return out_idx, out_sc

            # Exact FP16 MaxSim fast path when allowed docs fit in rerank budget
            if rr_store is not None and eff_r >= n_allowed and total_sub_toks <= 8192:
                all_doc_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, allowed_docs)
                for qi in range(n_q):
                    doc_sc = all_doc_sc[qi]
                    part = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_docs[part]
                    sub_vals = doc_sc[part]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
                return out_idx, out_sc

            # Zero-copy C++ fused MaxSim Top-K over allowed_docs (avoids token gather copy)
            if self.codec in ("gw1b_fwht", "e8_2b", "l5_r4"):
                stage1_k = eff_r if rr_store is not None else eff_k
                c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
                for qi in range(n_q):
                    q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                        q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                    )
                    if self.codec == "gw1b_fwht":
                        assert self.norms_f16 is not None
                        if eff_qbits == 4:
                            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                            c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                                q_planes,
                                q_delta,
                                q_const,
                                self.codes_u32,
                                self.norms_f16,
                                offs,
                                self.dim,
                                k=stage1_k,
                                agg="sum",
                                doc_ids=allowed_docs,
                            )
                        else:
                            c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                                q_bits,
                                q_norm,
                                q_const,
                                self.codes_u32,
                                self.norms_f16,
                                offs,
                                self.dim,
                                k=stage1_k,
                                agg="sum",
                                doc_ids=allowed_docs,
                            )
                    elif self.codec == "l5_r4":
                        assert self.scale_bias_f16 is not None
                        c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                            q_rot,
                            q_const,
                            self.codes_u32,
                            self.scale_bias_f16,
                            offs,
                            k=stage1_k,
                            compand_mode=self.l5_compand_mode,
                            agg="sum",
                            doc_ids=allowed_docs,
                        )
                    else:
                        assert self.scale_bias_f16 is not None
                        c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                            q_rot,
                            q_const,
                            self.codes_u32,
                            self.scale_bias_f16,
                            offs,
                            k=stage1_k,
                            agg="sum",
                            doc_ids=allowed_docs,
                        )
                    if rr_store is None:
                        take = min(eff_k, int(c_ids.size))
                        out_idx[qi, :take] = c_ids[:take]
                        out_sc[qi, :take] = c_sc[:take]
                    else:
                        assert c_ids_all is not None
                        c_ids_all[qi, : int(c_ids.size)] = c_ids
                if rr_store is not None:
                    assert c_ids_all is not None
                    all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                    for qi in range(n_q):
                        valid_m = c_ids_all[qi] >= 0
                        valid_c = c_ids_all[qi, valid_m]
                        if valid_c.size == 0:
                            continue
                        cand_sc = all_cand_sc[qi, valid_m]
                        take = min(eff_k, int(valid_c.size))
                        order = np.lexsort((valid_c, -cand_sc))[:take]
                        out_idx[qi, :take] = valid_c[order]
                        out_sc[qi, :take] = cand_sc[order]
                return out_idx, out_sc

            spans = [
                np.arange(int(s), int(e), dtype=np.int32)
                for s, e in zip(starts.tolist(), ends.tolist())
                if e > s
            ]
            flat_toks = np.concatenate(spans)

            # Score ONLY the allowed tokens via compressed codec
            sub_packed = (
                pack_pq4d_c16_fastscan_blocks(self.codes_u32[flat_toks])
                if (self.codec == "pq4d_c16" and total_sub_toks >= 128)
                else None
            )
            sub_codes_u32 = (
                np.ascontiguousarray(self.codes_u32[flat_toks], dtype=np.uint32)
                if sub_packed is not None
                else None
            )
            sub_sb_f16 = (
                np.ascontiguousarray(self.scale_bias_f16[flat_toks], dtype=np.float16)
                if (sub_packed is not None and self.scale_bias_f16 is not None)
                else None
            )
            for qi in range(n_q):
                q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if sub_packed is not None:
                    assert self.codebook_f32 is not None
                    doc_sc = pq4d_c16_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        sub_packed,
                        sub_offsets,
                        sub_sb_f16,
                        raw_codes=sub_codes_u32,
                        polish_top_r=max(64, eff_r),
                    )
                else:
                    tok_sc = self._score_dense_subset_cpu(
                        q_rot,
                        q_bits,
                        q_norm,
                        q_const,
                        flat_toks,
                        query_bits=eff_qbits,
                    )
                    doc_sc = maxsim_aggregate_cpu(tok_sc, sub_offsets)

                if rr_store is not None:
                    loc_c = (
                        np.argpartition(-doc_sc, eff_r - 1)[:eff_r]
                        if eff_r < n_allowed
                        else np.arange(n_allowed)
                    )
                    cand_docs = allowed_docs[loc_c]
                    cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
                    order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                    out_idx[qi, :eff_k] = cand_docs[order]
                    out_sc[qi, :eff_k] = cand_sc[order]
                else:
                    loc_c = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cand_docs = allowed_docs[loc_c]
                    sub_vals = doc_sc[loc_c]
                    order = np.lexsort((cand_docs, -sub_vals))
                    out_idx[qi, :eff_k] = cand_docs[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
            return out_idx, out_sc

        # Dense filter: feature-detect Wave 1 C++ MaxSim topk allow_bitset fast-path if available.
        # Note: `e8_2b`, `l5_r4`, and `gw1b_4bq` have no Metal MaxSim kernel, and `gw1b_1bq`/`pq4d_c16` Metal
        # kernels cannot skip disallowed docs via `allow_bitset`; preserve Metal when explicitly
        # requested (`use_metal is True`) or when no docs are excluded and a Metal MaxSim kernel exists.
        mx = _resolve_use_metal(use_metal)
        prefer_metal_filtered = (
            mx is not None
            and (use_metal is True or n_allowed >= n_docs)
            and self.dim <= 2048
            and (
                (self.codec == "gw1b_fwht" and eff_qbits == 1)
                or (self.codec == "pq4d_c16" and self.dim <= 1024)
            )
        )
        ms_topk_fn = getattr(_cpu_kernels, "pq4d_c16_maxsim_search_topk_fastscan", None)
        if (
            not prefer_metal_filtered
            and self.codec == "pq4d_c16"
            and _fn_accepts_kwarg(ms_topk_fn, "allow_bitset")
        ):
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            stage1_k = eff_r if rr_store is not None else eff_k
            ms_extra: dict[str, Any] = {}
            if _fn_accepts_kwarg(ms_topk_fn, "polish_top_r"):
                ms_extra["polish_top_r"] = max(64, eff_r)
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            for qi in range(n_q):
                q_rot, _, _, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                c_ids, c_sc = ms_topk_fn(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    packed,
                    offs,
                    self.scale_bias_f16,
                    k=stage1_k,
                    raw_codes=self.codes_u32,
                    allow_bitset=allow_bitset,
                    **ms_extra,
                )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
            if rr_store is not None:
                assert c_ids_all is not None
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if not prefer_metal_filtered and self.codec in ("gw1b_fwht", "e8_2b", "l5_r4"):
            stage1_k = eff_r if rr_store is not None else eff_k
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            for qi in range(n_q):
                q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                            q_planes,
                            q_delta,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            k=stage1_k,
                            agg="sum",
                            allow_bitset=allow_bitset,
                        )
                    else:
                        c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                            q_bits,
                            q_norm,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            k=stage1_k,
                            agg="sum",
                            allow_bitset=allow_bitset,
                        )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        compand_mode=self.l5_compand_mode,
                        agg="sum",
                        allow_bitset=allow_bitset,
                    )
                else:
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        agg="sum",
                        allow_bitset=allow_bitset,
                    )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
            if rr_store is not None:
                assert c_ids_all is not None
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        stage1 = self.score_maxsim(
            q_normed,
            doc_offsets=offs,
            use_metal=use_metal,
            query_bits=query_bits,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
        )
        for qi in range(n_q):
            row_allowed = stage1[qi, allowed_docs]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row_allowed, eff_r - 1)[:eff_r]
                    if eff_r < n_allowed
                    else np.arange(n_allowed)
                )
                cand_docs = allowed_docs[loc_c]
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row_allowed, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                cand_docs = allowed_docs[loc_c]
                sub_vals = row_allowed[loc_c]
                order = np.lexsort((cand_docs, -sub_vals))
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return out_idx, out_sc

    def search_dc_maxsim(
        self,
        q_pos: np.ndarray,
        q_neg: np.ndarray | None = None,
        k: int | None = None,
        *,
        top_k: int | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        prune_mode: VPackPruneMode = "none",
        siftmax_t_sigma: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Multi-Vector index with exact Difference-of-Convex `DC-MaxSim` returning `(top_k_docs, top_k_scores)`.

        Computes Stage-1 compressed DC-MaxSim (`MaxSim(q_pos, D) - neg_weight * Agg_neg(q_neg, D)`)
        across all allowed documents and optionally reranks the top `rerank_top_r` candidates using
        exact FP16 DC-MaxSim. Supports `allow_ids`, `allow_mask`, and packed `allow_bitset` with
        strict in-scan filtering (0 leaked disallowed docs). When `q_neg is None`, `neg_weight == 0.0`,
        or `q_neg` is empty, delegates to the zero-overhead bit-identical `search_maxsim` path.
        """
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_dc_maxsim",
        )
        eff_k_req = _resolve_dc_top_k(k, top_k)
        alpha = _validate_neg_weight(neg_weight)
        eff_agg = validate_dc_neg_agg(neg_agg)
        qb_opt = _validate_query_bits_opt(query_bits)
        eff_prune_mode = validate_prune_mode(prune_mode)
        if siftmax_t_sigma is not None:
            _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
        if isinstance(rerank_top_r, (bool, np.bool_)) or not isinstance(
            rerank_top_r, (int, np.integer)
        ) or int(rerank_top_r) < 0:
            raise ValueError(f"rerank_top_r must be a non-negative integer, got {rerank_top_r!r}")
        _resolve_use_metal(use_metal)

        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_dc_maxsim requires `doc_offsets` on the index or as an argument")
        if doc_offsets is None:
            offs = _validate_doc_offsets(offs, self.num_vectors)
        n_docs = int(offs.size) - 1

        allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
        qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, self.dim)
        n_q = int(qp_raw.shape[0])

        rr_store: np.ndarray | None = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16
        if rr_store is not None:
            rr_arr = np.asarray(rr_store)
            if rr_arr.dtype == np.bool_ or not np.issubdtype(rr_arr.dtype, np.floating):
                raise ValueError(f"rerank_fp16 must have floating dtype, got {rr_arr.dtype}")
            if rr_arr.ndim != 2 or rr_arr.shape != (self.num_vectors, self.dim):
                raise ValueError(
                    f"rerank_fp16 must have shape ({self.num_vectors}, {self.dim}), got {rr_arr.shape}"
                )
            rr_store = (
                rr_arr
                if (rr_arr.dtype == np.float16 and rr_arr.flags.c_contiguous)
                else np.ascontiguousarray(rr_arr, dtype=np.float16)
            )

        if n_q == 0 or n_docs == 0:
            ei = np.full((n_q, eff_k_req), -1, dtype=np.int32)
            es = np.full((n_q, eff_k_req), np.float32(-1e30), dtype=np.float32)
            return (ei[0], es[0]) if was_single else (ei, es)

        has_neg = qn_raw is not None and alpha > 0.0 and int(qn_raw.shape[1]) > 0
        if (
            not has_neg
            and int(qp_raw.shape[1]) > 0
            and self.num_vectors > 0
        ):
            top_i, top_s = self.search_maxsim(
                qp_raw,
                k=eff_k_req,
                doc_offsets=None if doc_offsets is None else offs,
                rerank_top_r=int(rerank_top_r),
                rerank_fp16=rr_store if rerank_fp16 is not None else None,
                use_metal=use_metal,
                query_bits=qb_opt,
                query_vector_space=query_vector_space,
                allow_ids=allowed_docs if allow_bs is not None else None,
                prune_mode=eff_prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
            )
            return (top_i[0], top_s[0]) if was_single else (top_i, top_s)

        cand_pool = allowed_docs if allowed_docs is not None else np.arange(n_docs, dtype=np.int32)
        n_cand = int(cand_pool.size)
        out_idx = np.full((n_q, eff_k_req), -1, dtype=np.int32)
        out_sc = np.full((n_q, eff_k_req), np.float32(-1e30), dtype=np.float32)
        if n_cand == 0:
            return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        # Consistent across unfiltered, sparse, and dense filters: if all candidate docs are empty, return (-1, -1e30)
        cand_starts = offs[cand_pool]
        cand_ends = offs[cand_pool + 1]
        cand_lens = cand_ends - cand_starts
        total_cand_toks = int(np.sum(cand_lens, dtype=np.int64))
        if total_cand_toks == 0:
            return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        eff_k = min(eff_k_req, n_cand)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_cand)
        qp_norm = l2_normalize_f32(qp_raw)
        qn_norm = l2_normalize_f32(qn_raw) if has_neg and qn_raw is not None else None

        # Sparse filter exact FP16 fast path when all allowed docs fit within rerank budget
        if allowed_docs is not None and (n_cand * 4 <= n_docs or n_cand <= 512):
            sub_offsets = np.zeros((n_cand + 1,), dtype=np.int32)
            np.cumsum(cand_lens, out=sub_offsets[1:])
            if rr_store is not None and eff_r >= n_cand and total_cand_toks <= 8192:
                spans = [
                    np.arange(int(s), int(e), dtype=np.int32)
                    for s, e in zip(cand_starts.tolist(), cand_ends.tolist())
                    if e > s
                ]
                flat_toks = np.concatenate(spans)
                rr_sub = rr_store[flat_toks].astype(np.float32)
                valid_sub = cand_lens > 0
                q_pos_toks = int(qp_norm.shape[1])
                for qi in range(n_q):
                    if q_pos_toks == 0:
                        s_pos_sub = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(
                            np.float32
                        )
                    else:
                        q_pos_f16 = qp_norm[qi].astype(np.float16).astype(np.float32)
                        s_pos_sub = maxsim_aggregate_cpu(
                            (q_pos_f16 @ rr_sub.T).astype(np.float32), sub_offsets
                        )
                    if not has_neg:
                        doc_sc = s_pos_sub
                    else:
                        assert qn_norm is not None
                        q_neg_f16 = qn_norm[qi].astype(np.float16).astype(np.float32)
                        s_neg_sub = _maxsim_aggregate_with_mode_cpu(
                            (q_neg_f16 @ rr_sub.T).astype(np.float32), sub_offsets, agg=eff_agg
                        )
                        doc_sc = _combine_dc_scores(s_pos_sub, s_neg_sub, alpha, valid_mask=valid_sub)
                    part = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_cand
                        else np.arange(n_cand)
                    )
                    cids = allowed_docs[part]
                    sub_vals = doc_sc[part]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
                return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        stage1 = self.score_dc_maxsim(
            qp_raw,
            qn_raw if has_neg else None,
            neg_weight=alpha,
            neg_agg=eff_agg,
            doc_offsets=None if doc_offsets is None else offs,
            use_metal=use_metal,
            query_bits=qb_opt,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
            allow_bitset=allow_bs,
        )
        for qi in range(n_q):
            row = stage1[qi, cand_pool]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row, eff_r - 1)[:eff_r]
                    if eff_r < n_cand
                    else np.arange(n_cand)
                )
                cand_docs = cand_pool[loc_c]
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(
                    qp_norm[qi],
                    rr_store,
                    offs,
                    cand_docs,
                    q_neg_normed=qn_norm[qi] if (has_neg and qn_norm is not None) else None,
                    alpha=alpha,
                    neg_agg=eff_agg,
                )
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_cand
                    else np.arange(n_cand)
                )
                cand_docs = cand_pool[loc_c]
                sub_vals = row[loc_c]
                order = np.lexsort((cand_docs, -sub_vals))
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

    def search_maxsim(
        self,
        query_toks: np.ndarray,
        k: int = 10,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        prune_mode: VPackPruneMode = "none",
        siftmax_t_sigma: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Multi-Vector `MaxSim` (or opt-in `DC-MaxSim` when `q_neg` is given) returning `(top_k_docs, top_k_scores)`."""
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        eff_prune_mode = validate_prune_mode(prune_mode)
        if siftmax_t_sigma is not None:
            _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
        if (
            q_neg is not None
            or type(neg_weight) not in (int, float)
            or neg_weight != 1.0
            or type(neg_agg) is not str
            or neg_agg != "sum"
        ):
            return self.search_dc_maxsim(
                query_toks,
                q_neg,
                k=k,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                doc_offsets=doc_offsets,
                rerank_top_r=rerank_top_r,
                rerank_fp16=rerank_fp16,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                allow_bitset=allow_bitset,
                prune_mode=eff_prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
            )
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_maxsim",
        )
        qb_opt = _validate_query_bits_opt(query_bits)
        eff_qbits = qb_opt if qb_opt is not None else (1 if self.codec == "gw1b_fwht" else 4)
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        mx = _resolve_use_metal(use_metal)
        offs = (
            np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_maxsim requires `doc_offsets` on the index or as an argument")
        n_docs = max(0, int(offs.size) - 1)
        allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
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
        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16
        if rr_store is not None:
            rr_arr = np.asarray(rr_store)
            if rr_arr.dtype == np.bool_ or not np.issubdtype(rr_arr.dtype, np.floating):
                raise ValueError(f"rerank_fp16 must have floating dtype, got {rr_arr.dtype}")
            if rr_arr.ndim != 2 or rr_arr.shape != (self.num_vectors, self.dim):
                raise ValueError(
                    f"rerank_fp16 must have shape ({self.num_vectors}, {self.dim}), got {rr_arr.shape}"
                )
            rr_store = (
                rr_arr
                if (rr_arr.dtype == np.float16 and rr_arr.flags.c_contiguous)
                else np.ascontiguousarray(rr_arr, dtype=np.float16)
            )

        # Opt-in Probabilistic RaBitQ/SiftMax pruning (Paper #7) over exact FP16 Stage-2.
        if (
            eff_prune_mode == "siftmax"
            and rr_store is not None
            and use_metal is not True
            and self.num_vectors > 0
        ):
            eff_t = _resolve_siftmax_t_sigma(int(q_normed.shape[1]), siftmax_t_sigma)
            sf_idx, sf_sc = self._search_maxsim_siftmax_cpu(
                q_normed,
                offs,
                int(k),
                rr_store=rr_store,
                allow_bitset=allow_bs,
                allowed_docs=allowed_docs,
                t_sigma=eff_t,
            )
            return (sf_idx[0], sf_sc[0]) if was_2d else (sf_idx, sf_sc)

        if allow_bs is not None:
            assert allowed_docs is not None
            f_idx, f_sc = self._search_maxsim_filtered(
                q_normed,
                offs,
                int(k),
                rerank_top_r=rerank_top_r,
                rr_store=rr_store,
                use_metal=use_metal,
                query_vector_space=query_vector_space,
                allow_bitset=allow_bs,
                allowed_docs=allowed_docs,
                query_bits=qb_opt,
            )
            return (f_idx[0], f_sc[0]) if was_2d else (f_idx, f_sc)

        eff_k = min(int(k), n_docs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_docs)
        out_idx = np.full((n_q, k), -1, dtype=np.int32)
        out_sc = np.full((n_q, k), -1e30, dtype=np.float32)

        can_metal_ms = (
            (self.codec == "gw1b_fwht" and eff_qbits == 1)
            or (self.codec == "pq4d_c16" and self.dim <= 1024)
        )
        if mx is not None and rr_store is not None and self.dim <= 2048:
            bufs = self._get_mlx_buffers(mx, need_rerank=(rerank_fp16 is None and self.rerank_fp16 is not None))
            rr_mx = (
                mx.array(rerank_fp16, dtype=mx.float16)
                if rerank_fp16 is not None
                else bufs.get("rerank_fp16")
            )
            if rr_mx is not None:
                offs_mx = (
                    bufs["doc_offsets"]
                    if (doc_offsets is None and "doc_offsets" in bufs)
                    else mx.array(offs, dtype=mx.int32)
                )
                stage1_np: np.ndarray | None = None
                if not can_metal_ms:
                    stage1_np = self.score_maxsim(
                        q_normed,
                        doc_offsets=offs,
                        use_metal=use_metal,
                        query_bits=qb_opt,
                        query_vector_space=query_vector_space,
                        fastscan=True,
                        fastscan_polish_top_r=max(64, eff_r),
                    )
                for qi in range(n_q):
                    q_mx = mx.array(q_normed[qi], dtype=mx.float32)  # guard: allow-fp32
                    if can_metal_ms:
                        q_rot, q_bits, q_norm, q_const = q_center_fwht_pack_metal(
                            q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                        )
                        if self.codec == "gw1b_fwht":
                            s1_mx = gw1b_maxsim_score_metal(
                                q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], offs_mx, self.dim
                            )
                        else:
                            s1_mx = pq4d_c16_maxsim_score_metal(
                                q_rot,
                                q_const,
                                bufs["codebook"],
                                bufs["cb_half_n2"],
                                bufs["codes"],
                                offs_mx,
                                bufs.get("scale_bias"),
                            )
                    else:
                        assert stage1_np is not None
                        s1_mx = mx.array(stage1_np[qi], dtype=mx.float32)  # guard: allow-fp32
                    top_d_mx, top_s_mx = rerank_maxsim_fp16_metal(
                        s1_mx,
                        q_mx.astype(mx.float16),
                        rr_mx,
                        offs_mx,
                        top_r=eff_r,
                        top_k=eff_r,
                    )
                    mx.eval(top_d_mx, top_s_mx)  # guard: allow-eval
                    c_ids = np.array(top_d_mx, dtype=np.int32)
                    c_sc = np.array(top_s_mx, dtype=np.float32)
                    take = min(eff_k, int(c_ids.size))
                    if take > 0:
                        order = np.lexsort((c_ids, -c_sc))[:take]
                        out_idx[qi, :take] = c_ids[order]
                        out_sc[qi, :take] = c_sc[order]
                return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

        can_metal_ms_s1 = mx is not None and self.dim <= 2048 and can_metal_ms
        if not can_metal_ms_s1 and self.codec in ("gw1b_fwht", "e8_2b", "l5_r4", "pq4d_c16"):
            stage1_k = eff_r if rr_store is not None else eff_k
            packed = self._get_pq4d_fastscan_blocks() if self.codec == "pq4d_c16" else None
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            for qi in range(n_q):
                q_rot, q_bits, q_norm, q_const = prepare_queries_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                            q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, offs, self.dim, k=stage1_k, agg="sum"
                        )
                    else:
                        c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                            q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, offs, self.dim, k=stage1_k, agg="sum"
                        )
                elif self.codec == "e8_2b":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                        q_rot, q_const, self.codes_u32, self.scale_bias_f16, offs, k=stage1_k, agg="sum"
                    )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        compand_mode=self.l5_compand_mode,
                        agg="sum",
                    )
                else:
                    assert self.codebook_f32 is not None and packed is not None
                    c_ids, c_sc = pq4d_c16_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        packed,
                        offs,
                        self.scale_bias_f16,
                        k=stage1_k,
                        raw_codes=self.codes_u32,
                        polish_top_r=max(64, eff_r),
                    )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
            if rr_store is not None:
                assert c_ids_all is not None
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

        stage1 = self.score_maxsim(
            q_normed,
            doc_offsets=offs,
            use_metal=use_metal,
            query_bits=qb_opt,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
        )
        all_docs = np.arange(n_docs, dtype=np.int32)

        for qi in range(n_q):
            row = stage1[qi]
            if rr_store is not None:
                cand_docs = (
                    np.argpartition(-row, eff_r - 1)[:eff_r].astype(np.int32)
                    if eff_r < n_docs
                    else all_docs
                )
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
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
            if float(self.norms_f16[vidx]) < 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            signs = unpack_sign_bits_u32(self.codes_u32[vidx])
            scale = float(self.norms_f16[vidx]) / math.sqrt(float(self.dim))
            d_rot_hat = signs * np.float32(scale)
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            if self.scale_bias_f16 is not None and float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            nibbles = unpack_nibbles_u32(self.codes_u32[vidx])
            d_rot_hat = self.codebook_f32[nibbles].reshape(-1).astype(np.float32)
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            if float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            d_hat, _ = dequantize_l5_r4(
                self.codes_u32[vidx : vidx + 1],
                self.scale_bias_f16[vidx : vidx + 1],
                dim=self.dim,
                compand_mode=self.l5_compand_mode,
            )
            d_rot_hat = d_hat[0]
        else:
            assert self.scale_bias_f16 is not None
            if float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            d_hat, _ = dequantize_e8_2b(self.codes_u32[vidx : vidx + 1], self.scale_bias_f16[vidx : vidx + 1])
            d_rot_hat = d_hat[0]
        approx = self.mu_f32 + fwht128x2_inverse(d_rot_hat, self._r1_f32, self._r2_f32)
        return l2_normalize_f32(approx)


VPackV3Index = CompressedVPackIndex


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
    l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
    l5_compand_mode: L5R4CompandMode | None = None,
    l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
    fallback_to_e8: bool = False,
    pack_sha256: str = "sha256:" + "0" * 64,
    source_manifest_digest: str = "sha256:" + "0" * 64,
    model_id: str = "unknown",
    pack_id: str = "",
    use_metal: bool | Literal["auto"] | None = "auto",
    vector_space: str | None = None,
) -> str:
    """Write a backward-compatible `.vpack v3` (`RFVP0001`, `schemaVersion = "3"`) container.

    Returns the `sha256:...` digest of the written `.vpack` file.
    When `rerank_sidecar=True` and `include_rerank_fp16=True`, the FP16 rerank vectors are written
    to a sibling `<stem>.rerank.f16` file so the primary `.vpack` remains 15.7x-16.0x compressed.
    """
    validate_vector_space(vector_space)
    eff_l5_am_arg = validate_l5_r4_alpha_mode(l5_alpha_mode)
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(vectors, CompressedVPackIndex):
        cidx = vectors
        eff_codec = cidx.codec
        if l5_compand_mode is not None:
            eff_l5_cm_arg = validate_l5_r4_compand_mode(l5_compand_mode)
            if eff_l5_cm_arg != cidx.l5_compand_mode:
                raise ValueError(
                    f"write_vpack_v3 l5_compand_mode ({eff_l5_cm_arg!r}) disagrees with "
                    f"index.l5_compand_mode ({cidx.l5_compand_mode!r})"
                )
        cidx_vs = validate_vector_space(cidx.vector_space, dim=cidx.dim)
        arg_vs = validate_vector_space(vector_space, dim=cidx.dim) if vector_space is not None else None
        if arg_vs is not None and cidx_vs is not None and arg_vs != cidx_vs:
            raise ValueError(
                f"write_vpack_v3 vector_space ({arg_vs!r}) disagrees with index.vector_space ({cidx_vs!r})"
            )
        eff_vector_space = arg_vs if arg_vs is not None else cidx_vs
    else:
        raw_codec = validate_v3_codec(codec)
        eff_l5_cm_arg = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        eff_codec = resolve_v3_codec(raw_codec, use_metal=use_metal, fallback_to_e8=fallback_to_e8)
        applied_l5_cm: L5R4CompandMode = eff_l5_cm_arg if eff_codec == "l5_r4" else "none"
        cidx = CompressedVPackIndex.build(
            vectors,
            codec=eff_codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=applied_l5_cm,
            l5_alpha_mode=eff_l5_am_arg,
            fallback_to_e8=False,
            use_metal=use_metal,
            vector_space=vector_space,
        )
        eff_vector_space = cidx.vector_space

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
        if cidx.scale_bias_f16 is not None:
            sections.append(
                ("scale_bias_f16", np.ascontiguousarray(cidx.scale_bias_f16, dtype=np.float16).tobytes())
            )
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
    if eff_vector_space is not None:
        base_header["vectorSpace"] = eff_vector_space
    if eff_codec == "l5_r4" and cidx.l5_compand_mode != "none":
        base_header["l5CompandMode"] = cidx.l5_compand_mode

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
    else:
        raise RuntimeError(
            "vpack v3 header layout failed to converge to a stable offset fixpoint within 8 iterations"
        )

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
        self.vector_space: str | None = index.vector_space
        self.l5_compand_mode: L5R4CompandMode = index.l5_compand_mode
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

    def score_dense(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self.index.score_dense(*args, **kwargs)

    def score_maxsim(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self.index.score_maxsim(*args, **kwargs)

    def score_dc_maxsim(self, *args: Any, **kwargs: Any) -> np.ndarray:
        if self._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        return self.index.score_dc_maxsim(*args, **kwargs)

    def search_dense(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search_dense(*args, **kwargs)

    def search_maxsim(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search_maxsim(*args, **kwargs)

    def search_dc_maxsim(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        if self._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        return self.index.search_dc_maxsim(*args, **kwargs)


def _unwrap_vpack_index(index: CompressedVPackIndex | VPackV3MmapHandle) -> CompressedVPackIndex:
    if isinstance(index, VPackV3MmapHandle):
        if index._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        return index.index
    if isinstance(index, CompressedVPackIndex):
        return index
    raise TypeError(
        f"Expected CompressedVPackIndex or VPackV3MmapHandle, got {type(index).__name__}"
    )


def score_dc_maxsim(
    index: CompressedVPackIndex | VPackV3MmapHandle,
    q_pos: np.ndarray,
    q_neg: np.ndarray | None = None,
    *,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    use_metal: bool | Literal["auto"] | None = "auto",
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    fastscan: bool = True,
    fastscan_polish_top_r: int = 64,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact Difference-of-Convex `DC-MaxSim` scores on a `.vpack v3` index or mmap handle."""
    return _unwrap_vpack_index(index).score_dc_maxsim(
        q_pos,
        q_neg,
        neg_weight=neg_weight,
        neg_agg=neg_agg,
        doc_offsets=doc_offsets,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        fastscan=fastscan,
        fastscan_polish_top_r=fastscan_polish_top_r,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
    )


def search_dc_maxsim(
    index: CompressedVPackIndex | VPackV3MmapHandle,
    q_pos: np.ndarray,
    q_neg: np.ndarray | None = None,
    k: int | None = None,
    *,
    top_k: int | None = None,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    rerank_top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
    rerank_fp16: np.ndarray | None = None,
    use_metal: bool | Literal["auto"] | None = "auto",
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
    prune_mode: VPackPruneMode = "none",
    siftmax_t_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a `.vpack v3` index or mmap handle with exact `DC-MaxSim` negation."""
    return _unwrap_vpack_index(index).search_dc_maxsim(
        q_pos,
        q_neg,
        k=k,
        top_k=top_k,
        neg_weight=neg_weight,
        neg_agg=neg_agg,
        doc_offsets=doc_offsets,
        rerank_top_r=rerank_top_r,
        rerank_fp16=rerank_fp16,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
        prune_mode=prune_mode,
        siftmax_t_sigma=siftmax_t_sigma,
    )


def open_vpack_v3(
    vpack_path: Path | str,
    *,
    trusted_sidecar_digest: str | None = None,
    load_rerank_sidecar: bool = True,
    madvise: bool = True,
    willneed: bool = False,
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
        if madvise:
            hints = ("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_SEQUENTIAL",)
            _safe_madvise(mm, hints)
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
        n_clusters = _req_int("nClusters", min_val=0) if "nClusters" in header else 0
        if n_clusters != 0:
            raise ValueError(
                f"Unsupported vpack v3 header field 'nClusters'={n_clusters}: "
                f"vpack v3 requires nClusters == 0 (multi-chart containers require a future schema version) "
                f"in {resolved}"
            )
        fwht_seed = _req_int("fwhtSeed", min_val=0) if "fwhtSeed" in header else DEFAULT_FWHT_SEED
        if "vectorSpace" in header:
            raw_vs = header["vectorSpace"]
            if raw_vs is None:
                raise ValueError(
                    f"Invalid vpack v3 header field 'vectorSpace': must be a non-empty string "
                    f"when present (omit for untagged default), got None in {resolved}"
                )
            vector_space = validate_vector_space(raw_vs, dim=dim)
        else:
            vector_space = None
        if "l5CompandMode" in header:
            raw_cm = header["l5CompandMode"]
            if not isinstance(raw_cm, str) or raw_cm not in VALID_L5_R4_COMPAND_MODES:
                raise ValueError(
                    f"Invalid vpack v3 header field 'l5CompandMode': expected one of "
                    f"{sorted(VALID_L5_R4_COMPAND_MODES)}, got {raw_cm!r} in {resolved}"
                )
            l5_compand_mode = validate_l5_r4_compand_mode(raw_cm)
            if codec != "l5_r4" and l5_compand_mode != "none":
                raise ValueError(
                    f"Invalid vpack v3 header field 'l5CompandMode'={l5_compand_mode!r} "
                    f"for non-l5_r4 codec {codec!r} in {resolved}"
                )
        else:
            l5_compand_mode = "none"

        secs = header.get("sections")
        if not isinstance(secs, dict):
            raise ValueError(f"vpack v3 header 'sections' must be a mapping in {resolved}")

        checked_sections: set[str] = set()
        section_intervals: list[tuple[int, int, str]] = []

        def _validate_section_meta(
            name: str,
            meta: Any,
            *,
            expected_bytes: int = 0,
            align: int = 1,
        ) -> tuple[int, int]:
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
            if offset < h_end:
                raise ValueError(
                    f"vpack v3 section {name!r} bounds invalid: overlaps header "
                    f"(offset={offset}, header_end={h_end}, nbytes={nbytes}, file_size={mm_len})"
                )
            if (
                nbytes < expected_bytes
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
            return offset, nbytes

        def _checked_section(name: str, expected_bytes: int, *, align: int = 1) -> int:
            offset, nbytes = _validate_section_meta(
                name, secs.get(name), expected_bytes=expected_bytes, align=align
            )
            checked_sections.add(name)
            if nbytes > 0:
                section_intervals.append((offset, offset + nbytes, name))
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
            if "scale_bias_f16" in secs:
                off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
        elif codec == "l5_r4":
            code_words = l5_r4_words_per_vec(dim)
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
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

        # Validate any extra/unrecognized declared sections so none collide with the header or exceed EOF.
        for sec_name, sec_meta in secs.items():
            if not isinstance(sec_name, str):
                raise ValueError(f"vpack v3 section key must be a string, got {sec_name!r}")
            if sec_name in checked_sections:
                continue
            off_extra, nb_extra = _validate_section_meta(sec_name, sec_meta, expected_bytes=0, align=1)
            if nb_extra > 0:
                section_intervals.append((off_extra, off_extra + nb_extra, sec_name))

        # Reject overlapping byte ranges across all non-empty declared sections.
        section_intervals.sort(key=lambda item: (item[0], item[1], item[2]))
        for idx in range(1, len(section_intervals)):
            prev_start, prev_end, prev_name = section_intervals[idx - 1]
            curr_start, curr_end, curr_name = section_intervals[idx]
            if curr_start < prev_end:
                raise ValueError(
                    f"vpack v3 sections {prev_name!r} [{prev_start}, {prev_end}) and "
                    f"{curr_name!r} [{curr_start}, {curr_end}) overlap"
                )

        # Bind ZERO-COPY mmap views
        rid_offsets_u32 = np.frombuffer(mm, dtype=np.uint32, count=n_docs + 1, offset=off_rid_offsets)
        rids_u32 = np.frombuffer(mm, dtype=np.uint32, count=mapped_count, offset=off_rids)
        rid_to_vidx_u32 = np.frombuffer(mm, dtype=np.uint32, count=max_rid + 1, offset=off_rid_to_vidx)
        if int(rid_offsets_u32[0]) != 0 or int(rid_offsets_u32[-1]) != mapped_count:
            raise ValueError("vpack v3 rid_offsets_u32 endpoints invalid")
        if n_docs > 0 and bool(np.any(rid_offsets_u32[1:] < rid_offsets_u32[:-1])):
            raise ValueError("vpack v3 rid_offsets_u32 must be monotonically non-decreasing")

        mu_view = np.frombuffer(mm, dtype=np.float32, count=dim, offset=off_mu)
        if not bool(np.all(np.isfinite(mu_view))):
            raise ValueError("vpack v3 mu_f32 contains non-finite values")
        codes_view = np.frombuffer(mm, dtype=np.uint32, count=n_vecs * code_words, offset=off_codes).reshape(
            n_vecs, code_words
        )
        if off_norms is not None:
            norms_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs, offset=off_norms)
        if off_cb is not None:
            cb_view = np.frombuffer(mm, dtype=np.float32, count=16 * 4, offset=off_cb).reshape(16, 4)
            if not bool(np.all(np.isfinite(cb_view))):
                raise ValueError("vpack v3 codebook_f32 contains non-finite values")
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
                    if madvise:
                        _safe_madvise(rerank_mm, ("MADV_RANDOM",))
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
            vector_space=vector_space,
            l5_compand_mode=l5_compand_mode,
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
    "EMB2_Q512_QR_VECTOR_SPACE",
    "L5_DIM",
    "L5_R4_DEFAULT_ALPHA",
    "L5_R4_DEFAULT_ALPHA_MODE",
    "L5_R4_DEFAULT_COMPAND_MODE",
    "L5_R4_WORDS_PER_128D",
    "VALID_DC_NEG_AGGS",
    "VALID_L5_R4_ALPHA_MODES",
    "VALID_L5_R4_COMPAND_MODES",
    "VALID_VECTOR_SPACES",
    "VALID_VPACK_PRUNE_MODES",
    "VALID_VPACK_V3_CODECS",
    "VPACK_MAGIC",
    "VPACK_V2_SCHEMA_VERSION",
    "VPACK_V3_SCHEMA_VERSION",
    "CompressedVPackIndex",
    "DCNegAgg",
    "L5R4AlphaMode",
    "L5R4CompandMode",
    "L5R4CompandSpec",
    "VPackPruneMode",
    "VPackV3Codec",
    "VPackV3Index",
    "VPackV3MmapHandle",
    "VectorSpace",
    "_fwht128_np",
    "_has_mlx",
    "dc_maxsim_aggregate_cpu",
    "dequantize_e8_2b",
    "dequantize_l5_r4",
    "e8_2b_dense_score_metal",
    "e8_2b_score_dense_cpu",
    "e8_shift_base",
    "encode_e8_2b",
    "encode_l5_r4",
    "encode_pq4d_c16_with_codebook",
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
    "l5_r4_compand_spec",
    "l5_r4_dense_batch_score_metal",
    "l5_r4_dense_score_metal",
    "l5_r4_score_dense_cpu",
    "l5_r4_shift_base",
    "l5_r4_subgain_lut",
    "l5_r4_words_per_vec",
    "make_fwht_signs",
    "maxsim_aggregate_cpu",
    "metal_available",
    "open_vpack_v3",
    "pack_allow_bitset",
    "pack_e8_2b_codes_np",
    "pack_l5_r4_codes_np",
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
    "resolve_v3_codec",
    "score_dc_maxsim",
    "score_dc_maxsim_exact_cpu",
    "search_dc_maxsim",
    "unpack_e8_2b_codes_np",
    "unpack_l5_r4_codes_np",
    "unpack_nibbles_u32",
    "unpack_sign_bits_u32",
    "validate_dc_neg_agg",
    "validate_l5_r4_alpha_mode",
    "validate_l5_r4_compand_mode",
    "validate_prune_mode",
    "validate_v3_codec",
    "validate_v3_dim",
    "validate_vector_space",
    "validate_vector_space_match",
    "write_vpack_v3",
]
