"""Production `.vpack v3` compressed-domain retrieval codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, dense-only `e8q_c4`).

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
from itertools import combinations as combinations
import json
import weakref
import math
import mmap
import os
import re
from pathlib import Path
import struct
import tempfile
from typing import Any, Literal
import numpy as np
from . import cpu_kernels as _cpu_kernels
from .cpu_kernels import (
    CpuBackendMode as CpuBackendMode,
    e8_2b_maxsim_search_topk_fastscan,
    e8_2b_score_dense_fastscan as e8_2b_score_dense_fastscan,
    e8_2b_score_maxsim_fastscan,
    e8_2b_topk_dense_fastscan,
    fp16_maxsim_rerank_candidates_fast,
    gw1b_1bq_maxsim_search_topk_fast,
    gw1b_1bq_score_dense as gw1b_1bq_score_dense,
    gw1b_1bq_score_maxsim_fast,
    gw1b_1bq_topk_dense,
    gw1b_4bq_maxsim_search_topk_fast,
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_score_maxsim_fast,
    gw1b_4bq_topk_dense_fast,
    l5_r4_maxsim_search_topk_fastscan,
    l5_r4_score_dense_fastscan as l5_r4_score_dense_fastscan,
    l5_r4_score_maxsim_fastscan,
    l5_r4_topk_dense_fastscan,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_maxsim_search_topk_fastscan,
    pq4d_c16_score_dense_fastscan,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
    rabitq_siftmax_maxsim_topk_fast,
    rerank_dense_fp16_candidates_fast,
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

# Keep codec helpers importable from their original module.
from ._vpack_common import (  # noqa: F401
    DCNegAgg,
    DEFAULT_FWHT_SEED,
    VPackV3Codec,
    VALID_VPACK_V3_CODECS,
    _MAXSIM_METAL_SCRATCH_CAP_BYTES,
    _METAL_COMMON_HEADER,
    _MISSING_VIDX,
    _cached_fwht_signs,
    _cpu_only_env,
    _FWHT_BUILD_ROWS,
    _fwht128_np,
    _h128_blocks_np,
    _h128_matrix_np,
    _h128_unscaled_matrix_np,
    _has_mlx,
    _pad_q16_batch_mx,
    _pad_query_batch_mx,
    _pad_q16_mx,
    _pad_q32_batch_mx,
    _pad_q32_mx,
    _resolve_use_metal,
    _try_import_mlx,
    fwht128x2,
    fwht128x2_inverse,
    fwht128x2_mlx,
    l2_normalize_f32,
    make_fwht_signs,
    metal_available,
    pack_sign_bits_u32,
    pack_sign_bits_u32_mlx,
    unpack_sign_bits_u32,
    validate_v3_dim,
)
from ._vpack_e8 import (  # noqa: F401
    E8_DIM,
    _build_e8_2b_dense_kernel,
    _build_e8_2b_dense_qtiled_kernel,
    _nearest_d8_bounded_mlx,
    _nearest_d8_bounded_np,
    _nearest_e8_bounded_mlx,
    _nearest_e8_bounded_np,
    dequantize_e8_2b,
    e8_2b_dense_batch_score_metal,
    e8_2b_dense_score_metal,
    e8_2b_score_dense_cpu,
    e8_shift_base,
    encode_e8_2b,
    pack_e8_2b_codes_np,
    unpack_e8_2b_codes_np,
)
from ._vpack_gw1b import (  # noqa: F401
    _POPCOUNT_U8,
    _build_gw1b_4bq_dense_kernel,
    _build_gw1b_4bq_dense_qtiled_kernel,
    _build_gw1b_dense_kernel,
    _build_gw1b_dense_qtiled_kernel,
    _build_gw1b_maxsim_batch_kernel,
    _build_gw1b_maxsim_kernel,
    gw1b_4bq_dense_batch_score_metal,
    gw1b_4bq_dense_score_metal,
    gw1b_4bq_score_dense_cpu,
    gw1b_dense_batch_score_metal,
    gw1b_dense_score_metal,
    gw1b_score_dense_cpu,
    quantize_query_4bit_planes_cpu,
    quantize_query_4bit_planes_mlx,
)
from ._vpack_l5 import (  # noqa: F401
    L5R4AlphaMode,
    L5R4CompandMode,
    L5R4CompandSpec,
    L5_DIM,
    L5_R4_DEFAULT_ALPHA,
    L5_R4_DEFAULT_ALPHA_MODE,
    L5_R4_WORDS_PER_128D,
    VALID_L5_R4_ALPHA_MODES,
    VALID_L5_R4_COMPAND_MODES,
    _L5_R4_COMPAND_SPECS,
    _L5_R4_QTILED_DISPATCH_BY_DIM,
    _L5_R4_QTILED_F4_HEADER,
    _L5_R4_QTILED_MAX_TG_SRAM_BYTES,
    _build_l5_r4_block_encoder_kernel,
    _build_l5_r4_dense_kernel,
    _build_l5_r4_dense_qtiled_kernel,
    _build_l5_r4_dual_pack_finalize_kernel,
    _build_l5_r4_encoder_header,
    _build_l5_r4_pack_finalize_kernel,
    _build_l5_r4_qtiled_header,
    _build_l5_r4_query_header,
    _build_l5_r4_warped_block_encoder_kernel,
    _c_mask_to_rm_msg_np,
    _encode_l5_r4_blocks_cpu,
    _encode_l5_r4_blocks_multialpha_cpu,
    _encode_l5_r4_warped_blocks_metal,
    _fht_last_axis_np,
    _finalize_l5_r4_dual_cpu,
    _l5_gf32_mul,
    _l5_gf32_pow,
    _l5_gf32_trace,
    _l5_popcount_u32,
    _l5_r4_qtiled_dispatch,
    _l5_vpack_tables,
    _resolve_l5_compand_mode_for_codec,
    dequantize_l5_r4,
    encode_l5_r4,
    l5_r4_compand_spec,
    l5_r4_dense_batch_score_metal,
    l5_r4_dense_score_metal,
    l5_r4_score_dense_cpu,
    l5_r4_shift_base,
    l5_r4_subgain_lut,
    l5_r4_words_per_vec,
    pack_l5_r4_codes_np,
    unpack_l5_r4_codes_np,
    validate_l5_r4_alpha_mode,
    validate_l5_r4_compand_mode,
)
from . import _vpack_packed10, _vpack_pq4d_builder
from ._vpack_grouped9 import Grouped9, PACKED_TYPES
from ._vpack_e8q_c4 import C4_ROOTS, e8q_c4_score_cpu, e8q_c4_score_metal, encode_e8q_c4
from ._vpack_pq4d import (  # noqa: F401
    _build_pq4d_c16_dense_kernel,
    _build_pq4d_c16_dense_qtiled_kernel,
    _build_pq4d_c16_maxsim_kernel,
    _build_pq4d_c16_maxsim_q8_kernel,
    _build_pq4d_c16_maxsim_lut_kernel,
    _pq4d_build_lut_mlx,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    pack_nibbles_u32,
    pq4d_c16_dense_batch_score_metal,
    pq4d_c16_dense_score_metal,
    pq4d_c16_score_dense_cpu,
    unpack_nibbles_u32,
)

def __getattr__(name: str) -> Any:
    if name == "_L5_METAL_ENC_HEADER_CACHE":
        from . import _vpack_l5

        return _vpack_l5._L5_METAL_ENC_HEADER_CACHE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


VPACK_MAGIC: bytes = b"RFVP0001"
VPACK_V2_SCHEMA_VERSION: str = "2"
VPACK_V3_SCHEMA_VERSION: str = "3"
VALID_DC_NEG_AGGS: frozenset[str] = frozenset({"sum", "mean", "max"})
VALID_VPACK_PRUNE_MODES: frozenset[str] = frozenset({"none", "siftmax"})
VPackPruneMode = Literal["none", "siftmax"]
DEFAULT_DENSE_RERANK_TOP_R: int = 100
DEFAULT_MAXSIM_RERANK_TOP_R: int = 32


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


def _validate_query_bits(query_bits: int) -> int:
    if isinstance(query_bits, (bool, np.bool_)) or not isinstance(query_bits, (int, np.integer)):
        raise ValueError(f"query_bits must be 1 or 4, got {query_bits!r}")
    qb = int(query_bits)
    if qb not in (1, 4):
        raise ValueError(f"query_bits must be 1 or 4, got {query_bits!r}")
    return qb


def _validate_non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return ival


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return ival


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
    *,
    skip_sparse_words: bool = False,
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
            n_words = (n_docs + 63) // 64
            words = np.zeros(n_words, dtype=np.uint64)
            count = min(n_words, arr.size)
            words[:count] = arr[:count]
            tail = n_docs % 64
            if tail:
                words[-1] &= np.uint64((1 << tail) - 1)
            # Unpack only occupied words for sparse filters. In the dense case
            # each bit position is already a document ID, so skip remapping.
            occupied = np.flatnonzero(words)
            if occupied.size * 10 < n_words:
                raw = words[occupied].astype("<u8", copy=False).view(np.uint8)
                positions = np.flatnonzero(np.unpackbits(raw, bitorder="little").view(np.bool_))
                ids = occupied[positions >> 6] * 64 + (positions & 63)
            else:
                raw = words.astype("<u8", copy=False).view(np.uint8)
                ids = np.flatnonzero(np.unpackbits(raw, bitorder="little").view(np.bool_))
            return words, ids.astype(np.int32)
        else:
            raise ValueError(f"allow_bitset must have dtype uint64 or bool, got {arr.dtype}")
        bitset = pack_allow_bitset(mask, int(n_docs))
        allowed_i32 = np.flatnonzero(mask).astype(np.int32)
        return bitset, allowed_i32
    return _resolve_allow_filter(allow_ids, allow_mask, int(n_docs), skip_sparse_words=skip_sparse_words)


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


def _rotate_query_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q2 = np.asarray(q_f32, dtype=np.float32)
    if q2.ndim == 1:
        q2 = q2[None, :]
    q_c = q2 - mu_f32[None, :]
    q_rot = fwht128x2(q_c, r1_f32, r2_f32)
    q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
    q_raw_sq = (q2 * q2).sum(axis=-1, dtype=np.float32)
    # Select the offset before subtracting, avoiding a second copy of
    # the same float32 norm calculation for zero and nonzero queries.
    offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
    q_const = offset - np.float32(0.5) * q_sq
    return q_rot, q_sq, q_const


def prepare_queries_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center, 2-pass FWHT rotate, sign-pack, and compute sphere constants on CPU."""
    q_rot, q_sq, q_const = _rotate_query_cpu(q_f32, mu_f32, r1_f32, r2_f32)
    return q_rot, pack_sign_bits_u32(q_rot), np.sqrt(q_sq), q_const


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
    rr_store: np.ndarray | Grouped9,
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

    def score(query, agg):
        if isinstance(rr_store, Grouped9):
            return rr_store.maxsim_scores(query, offs, c_i32, agg)
        return fp16_maxsim_rerank_candidates_fast(query, rr_store, offs, c_i32, agg=agg)

    s_pos = score(q_f16, "sum")
    if q_neg_normed is None or alpha == 0.0 or int(q_neg_normed.shape[-2]) == 0:
        return s_pos
    q_neg_f16 = q_neg_normed.astype(np.float16).astype(np.float32)
    s_neg = score(q_neg_f16, neg_agg)
    n_docs = max(0, int(offs.size) - 1)
    if n_docs == 0:
        return np.full_like(s_pos, np.float32(-1e30))
    safe_c = np.clip(c_i32, 0, n_docs - 1)
    valid = (c_i32 >= 0) & (c_i32 < n_docs) & ((offs[safe_c + 1] - offs[safe_c]) > 0)
    return np.where(valid, s_pos - np.float32(alpha) * s_neg, np.float32(-1e30)).astype(np.float32)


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


@lru_cache(maxsize=48)
def _build_q_center_fwht_pack_kernel(dim: int, *, output: Literal["full", "rotate", "signs"] = "full") -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    validate_v3_dim(dim)
    if dim > 2048:
        raise ValueError(f"Metal query FWHT kernel supports dim <= 2048, got {dim}")
    n_blk = dim // 128
    half_d = dim // 2
    n_words = dim // 32
    inv_sqrt128 = 1.0 / math.sqrt(128.0)

    norm_store = "" if output == "rotate" else "q_norm[q_idx] = metal::sqrt(tot_sq);"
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
            {norm_store}
            q_const[q_idx] = ((tot_raw_sq < 1e-12f) ? 0.5f : 1.0f) - 0.5f * tot_sq;
        }}
    }}

    """
    if output != "full":
        if output == "rotate":
            store = "q_c_rot[q_base + base + 32u * j] = v[j] * INV_SQRT128;"
            names = ["q_c_rot", "q_const"]
        else:
            # The sign test uses the unscaled result, just as the full pack does.
            store = """
                uint word = simd_or(v[j] >= 0.0f ? (1u << lane) : 0u);
                if (lane == 0u) q_bits[(size_t)q_idx * N_WORDS + 4u * block + j] = word;
            """
            names = ["q_bits", "q_norm", "q_const"]
        # One SIMD group owns a block. Its 32 lanes hold four coordinates each.
        src += """
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(buf, base, lane) * INV_SQRT128;
            for (uint j = 0; j < 4u; ++j) {
                uint dst = (lane + 32u * j) * B + block;
                tmp[dst] = v[j] * r2[dst];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(tmp, base, lane);
            for (uint j = 0; j < 4u; ++j) {
        """ + store + """
            }
        }
        """
        return mx.fast.metal_kernel(
            name=f"vpack_v3_q_fwht_{output}_d{dim}",
            input_names=["Q", "mu", "r1", "r2"],
            output_names=names,
            header=_METAL_COMMON_HEADER + """
            inline float4 vpack_h128(threadgroup const float* data, uint base, uint lane) {
                float4 v(data[base], data[base + 32], data[base + 64], data[base + 96]);
                #pragma unroll
                for (ushort step = 1; step < 32; step <<= 1) {
                    float4 other = simd_shuffle_xor(v, step);
                    v = (lane & step) ? other - v : v + other;
                }
                v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
                return float4(v.xy + v.zw, v.xy - v.zw);
            }
            """,
            source=src,
        )

    src += f"""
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


def _q_center_fwht_rotate_metal(q: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any]:
    """Rotate normalized query vectors and compute their scoring constants."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q = q[None, :] if q.ndim == 1 else q
    n, dim = q.shape
    validate_v3_dim(dim)
    if not n:
        return mx.zeros((0, dim), mx.float32), mx.zeros((0,), mx.float32)  # guard: allow-fp32
    # Dense scorers consume FP32 rotations and constants from the original packed kernel.
    rot, const = _build_q_center_fwht_pack_kernel(dim, output="rotate")(  # guard: allow-fp32
        inputs=[q.astype(mx.float32), mu, r1, r2],  # guard: allow-fp32
        output_shapes=[(n, dim), (n,)],
        output_dtypes=[mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
    )
    return rot, const


def _q_center_fwht_signs_metal(q: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any, Any]:
    """Return only the packed signs, norms and constants consumed by the one-bit scorer."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n, dim = q.shape
    bits, norms, const = _build_q_center_fwht_pack_kernel(dim, output="signs")(  # guard: allow-fp32
        inputs=[q.astype(mx.float32), mu, r1, r2],  # guard: allow-fp32
        output_shapes=[(n, dim // 32), (n,), (n,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
    )
    return bits, norms, const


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


def gw1b_maxsim_score_metal(
    q_bits: Any,
    q_norm: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    doc_offsets_i32: Any,
    dim: int,
    *,
    agg: DCNegAgg = "sum",
) -> Any:
    """Metal `gw1b_fwht` MaxSim scorer (`[Q_toks, W]` -> `[N_docs]` or `[N_q, Q_toks, W]` -> `[N_q, N_docs]`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    if agg not in ("sum", "mean", "max"):
        raise ValueError(f"Unsupported agg {agg!r}; expected 'sum', 'mean', or 'max'")
    agg_max = agg == "max"
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    is_batched = len(q_bits.shape) == 3
    if is_batched:
        n_q = int(q_bits.shape[0])
        total_q = int(q_bits.shape[1])
        if n_docs <= 0 or n_q <= 0:
            return mx.zeros((n_q, max(0, n_docs)), dtype=mx.float32)  # guard: allow-fp32
        nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
        if total_q <= 0:
            row0 = mx.where(
                nonempty,
                mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
                mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
            )
            return mx.broadcast_to(row0[None, :], (n_q, n_docs))
        if n_q == 1:
            res_1d = gw1b_maxsim_score_metal(
                q_bits[0], q_norm[0], q_const[0], d_bits, d_norms_f16, doc_offsets_i32, dim, agg=agg
            )
            return res_1d[None, :]
        kern = _build_gw1b_maxsim_batch_kernel(dim, agg_max=agg_max)
        n_qy_tg = (n_q + 3) // 4
        acc: Any | None = None
        nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
        neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
        nonempty_2d = nonempty[None, :]
        for st in range(0, total_q, 32):
            ed = min(st + 32, total_q)
            qb_pad, qt = _pad_q32_batch_mx(mx, q_bits[:, st:ed, :])
            qn_pad, _ = _pad_q32_batch_mx(mx, q_norm[:, st:ed])
            qc_pad, _ = _pad_q32_batch_mx(mx, q_const[:, st:ed])
            q_param = mx.array([qt, n_q], dtype=mx.uint32)
            (part,) = kern(  # guard: allow-fp32
                inputs=[qb_pad, qn_pad, qc_pad, d_bits, d_norms_f16, doc_offsets_i32, q_param],
                output_shapes=[(n_q, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_docs * 128, n_qy_tg, 1),
                threadgroup=(128, 1, 1),
            )
            if acc is None:
                acc = part
            elif agg_max:
                comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
                acc = mx.where(nonempty_2d, comb, neg_inf_mx)
            else:
                acc = mx.where(nonempty_2d, acc + part, neg_inf_mx)
        assert acc is not None
        if agg == "mean" and total_q > 1:
            acc = mx.where(nonempty_2d, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
        return acc

    if n_docs <= 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    total_q = int(q_bits.shape[0])
    nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
    if total_q <= 0:
        return mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )

    kern = _build_gw1b_maxsim_kernel(dim, agg_max=agg_max)
    n_tg = (n_docs + 3) // 4
    acc = None
    nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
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
        if acc is None:
            acc = part
        elif agg_max:
            comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
            acc = mx.where(nonempty, comb, neg_inf_mx)
        else:
            acc = mx.where(nonempty, acc + part, neg_inf_mx)
    assert acc is not None
    if agg == "mean" and total_q > 1:
        acc = mx.where(nonempty, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
    return acc


def pq4d_c16_maxsim_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
    doc_offsets_i32: Any,
    scale_bias_f16: Any | None = None,
    *,
    agg: DCNegAgg = "sum",
) -> Any:
    """Metal `pq4d_c16` MaxSim scorer (`[Q_toks, D]` -> `[N_docs]` or `[N_q, Q_toks, D]` -> `[N_q, N_docs]`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    if agg not in ("sum", "mean", "max"):
        raise ValueError(f"Unsupported agg {agg!r}; expected 'sum', 'mean', or 'max'")
    agg_max = agg == "max"
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    is_batched = len(q_c_rot.shape) == 3
    if not is_batched:
        q_c_rot = q_c_rot[None, :, :]
        q_const = q_const[None, :]
    n_q, total_q, dim = q_c_rot.shape
    validate_v3_dim(dim)
    if n_docs <= 0 or n_q <= 0:
        empty = mx.zeros((n_q, max(0, n_docs)), dtype=mx.float32)  # guard: allow-fp32
        return empty if is_batched else empty[0]
    nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
    if total_q <= 0:
        row0 = mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        return mx.broadcast_to(row0[None, :], (n_q, n_docs)) if is_batched else row0
    g = dim // 4
    use_sb = scale_bias_f16 is not None
    q_tile = 8 if total_q <= 8 else 16
    lut_kern = _build_pq4d_c16_maxsim_lut_kernel(dim, subtract_cb_half_n2=not use_sb, q_tile=q_tile)
    builder = _build_pq4d_c16_maxsim_q8_kernel if q_tile == 8 else _build_pq4d_c16_maxsim_kernel
    kern = builder(dim, use_scale_bias=use_sb, agg_max=agg_max)
    lut_grid_x = ((g * q_tile + 255) // 256) * 256
    n_tg = (n_docs + 3) // 4
    nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
    nonempty_2d = nonempty[None, :]
    q_batch_cap = 64
    out_chunks: list[Any] = []
    for q0 in range(0, n_q, q_batch_cap):
        q1 = min(q0 + q_batch_cap, n_q)
        b_q = q1 - q0
        acc: Any | None = None
        for st in range(0, total_q, q_tile):
            ed = min(st + q_tile, total_q)
            q_pad, qt = _pad_query_batch_mx(mx, q_c_rot[q0:q1, st:ed, :], q_tile)
            qc_pad, _ = _pad_query_batch_mx(mx, q_const[q0:q1, st:ed], q_tile)
            lut_inputs = [q_pad, codebook_f32] if use_sb else [q_pad, codebook_f32, cb_half_n2]
            (t_t_f32,) = lut_kern(  # guard: allow-fp32
                inputs=lut_inputs,
                output_shapes=[(b_q, g, 16, q_tile)],
                output_dtypes=[mx.float32],
                grid=(lut_grid_x, b_q, 1),
                threadgroup=(256, 1, 1),
            )
            q_param = mx.array([qt], dtype=mx.uint32)
            k_inputs = [t_t_f32, qc_pad, codes_packed_u32, doc_offsets_i32, q_param]
            if use_sb:
                k_inputs.append(scale_bias_f16)
            (part,) = kern(  # guard: allow-fp32
                inputs=k_inputs,
                output_shapes=[(b_q, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_tg * 128, b_q, 1),
                threadgroup=(128, 1, 1),
            )
            if acc is None:
                acc = part
            elif agg_max:
                comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
                acc = mx.where(nonempty_2d, comb, neg_inf_mx)
            else:
                acc = mx.where(nonempty_2d, acc + part, neg_inf_mx)
        assert acc is not None
        if agg == "mean" and total_q > 1:
            acc = mx.where(nonempty_2d, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
        out_chunks.append(acc)
    scores = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    return scores if is_batched else scores[0]


@lru_cache(maxsize=32)
def _build_fp16_maxsim_rerank_kernel(dim: int, q_tile: int = 32, *, grouped9: bool = False) -> Any:
    """Coalesced `simdgroup_half8x8 -> simdgroup_float8x8` batched FP16 MaxSim rerank kernel (`fs-ux5e`).

    - `q_tile=16`: 4 simdgroups (128 threads) tile `Q[16] x J[32]` (`8.75 KiB` TG SRAM).
    - `q_tile=32`: 4 simdgroups (128 threads) tile `Q[32] x J[16]` (`8.75 KiB` TG SRAM).
    Zero padding buffers, zero `const device` casts, 0 B AGX stack spill on Apple9 & Apple10.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    if q_tile not in (16, 32):
        raise ValueError(f"q_tile must be 16 or 32, got {q_tile}")
    j_tile = 32 if q_tile == 16 else 16

    if grouped9:
        load_docs = """
                const size_t base = (size_t)(j + (int)r) * D + k + col;
                const uint lower = low[base / 8u];
                const float scale = float(scales[base / 16u]);
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    const int value = 2 * int(high[base + u]) + int((lower >> u) & 1u);
                    d_sh[dst + u] = half(float(value) * scale);
                }
        """
        doc_inputs = ["high", "low", "scales"]
    else:
        load_docs = """
                auto d_src = doc_toks_f16 + (size_t)(j + (int)r) * D + k + col;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = d_src[u];
        """
        doc_inputs = ["doc_toks_f16"]

    if q_tile == 16:
        mma_and_store = """
        const uint sg_q = sg & 1u;
        const uint sg_j = sg >> 1;
        simdgroup_float8x8 acc0(0.0f);
        simdgroup_float8x8 acc1(0.0f);

        for (uint k = 0u; k < D; k += BK) {
            {
                const uint r = tid >> 3;
                const uint col = (tid & 7u) * 8u;
                const bool q_ok = (r < Q_TOKS);
                const uint q_tok = Q_OFF + (q_ok ? r : 0u);
                auto q_src = Q_f16 + ((size_t)qi * Q_STRIDE + q_tok) * D + k + col;
                const uint dst = r * BK_PAD + col;
                if (q_ok) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = q_src[u];
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = half(0.0h);
                }
            }
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = p * 16u + (tid >> 3);
                const uint col = (tid & 7u) * 8u;
                const bool d_ok = (r < tile_j);
                const uint dst = r * BK_PAD + col;
                if (d_ok) {
                    """ + load_docs + """
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_half8x8 mq, md0, md1;
                simdgroup_load(mq,  q_sh + (sg_q * 8u) * BK_PAD + ks, BK_PAD);
                simdgroup_load(md0, d_sh + (sg_j * 16u + 0u) * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(md1, d_sh + (sg_j * 16u + 8u) * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mq, md0, acc0);
                simdgroup_multiply_accumulate(acc1, mq, md1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, s_sh + (sg_q * 8u) * 32u + (sg_j * 16u + 0u), 32u);
        simdgroup_store(acc1, s_sh + (sg_q * 8u) * 32u + (sg_j * 16u + 8u), 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < Q_TOKS) {
            const uint base = tid * 32u;
            for (uint t = 0u; t < tile_j; ++t) {
                const float v = s_sh[base + t];
                my_max = (isnan(v) || v > my_max) ? v : my_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        mma_and_store = """
        simdgroup_float8x8 acc0(0.0f);
        simdgroup_float8x8 acc1(0.0f);

        for (uint k = 0u; k < D; k += BK) {
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = p * 16u + (tid >> 3);
                const uint col = (tid & 7u) * 8u;
                const bool q_ok = (r < Q_TOKS);
                const uint q_tok = Q_OFF + (q_ok ? r : 0u);
                auto q_src = Q_f16 + ((size_t)qi * Q_STRIDE + q_tok) * D + k + col;
                const uint dst = r * BK_PAD + col;
                if (q_ok) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = q_src[u];
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = half(0.0h);
                }
            }
            {
                const uint r = tid >> 3;
                const uint col = (tid & 7u) * 8u;
                const bool d_ok = (r < tile_j);
                const uint dst = r * BK_PAD + col;
                if (d_ok) {
                    """ + load_docs + """
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_half8x8 mq, md0, md1;
                simdgroup_load(mq,  q_sh + (sg * 8u) * BK_PAD + ks, BK_PAD);
                simdgroup_load(md0, d_sh + 0u * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(md1, d_sh + 8u * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mq, md0, acc0);
                simdgroup_multiply_accumulate(acc1, mq, md1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, s_sh + (sg * 8u) * 16u + 0u, 16u);
        simdgroup_store(acc1, s_sh + (sg * 8u) * 16u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < Q_TOKS) {
            const uint base = tid * 16u;
            for (uint t = 0u; t < tile_j; ++t) {
                const float v = s_sh[base + t];
                my_max = (isnan(v) || v > my_max) ? v : my_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    src = f"""
    constexpr uint D = {d}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint J_TILE = {j_tile}u;
    constexpr uint BK = 64u;
    constexpr uint BK_PAD = 72u;

    const uint Q_TOKS = q_toks_param[0];
    const uint B_Q = q_toks_param[1];
    const uint TOP_R = q_toks_param[2];
    const uint Q_STRIDE = q_toks_param[3];
    const uint Q_OFF = q_toks_param[4];
    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint ci = threadgroup_position_in_grid.x;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= B_Q || ci >= TOP_R) return;

    const size_t out_i = (size_t)qi * TOP_R + ci;
    const uint d = cand_docs[out_i];
    if (d >= N_DOCS) {{
        if (tid == 0u) cand_scores[out_i] = -1e30f;
        return;
    }}
    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (tid == 0u) cand_scores[out_i] = -1e30f;
        return;
    }}

    threadgroup half q_sh[Q_TILE * BK_PAD];
    threadgroup half d_sh[J_TILE * BK_PAD];
    threadgroup float s_sh[512];

    float my_max = -1e30f;

    for (int j = j0; j < j1; j += (int)J_TILE) {{
        const uint tile_j = (uint)min((int)J_TILE, j1 - j);
{mma_and_store}
    }}

    if (sg == 0u) {{
        const float total = simd_sum((lane < Q_TOKS) ? my_max : 0.0f);
        if (lane == 0u) cand_scores[out_i] = total;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_{'grouped9' if grouped9 else 'fp16'}_maxsim_rerank_mma_qt{q_tile}_d{d}",
        input_names=["Q_f16", *doc_inputs, "doc_offsets", "cand_docs", "q_toks_param"],
        output_names=["cand_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _build_fp16_maxsim_sims_reduce_kernel() -> Any:
    """Coalesced ragged segment-max + query-token sum over `[B_q, Q_toks, N_toks]` FP16 sims (`fs-ux5e`).

    4 simdgroups (128 threads) per threadgroup; each simdgroup reduces 1 `(qi, doc)` pair with
    contiguous 32-lane coalesced reads across `[j0, j1)` and IEEE-754 NaN-propagating `simd_max`.
    0 B TG SRAM, 0 B AGX stack spill, `const_device_violation=False` on Apple9 & Apple10.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = """
    const uint B_Q = params[0];
    const uint Q_TOKS = params[1];
    const uint N_DOCS = params[2];
    const uint N_TOKS = params[3];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint d = threadgroup_position_in_grid.x * 4u + sg;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= B_Q || d >= N_DOCS) return;

    const size_t out_i = (size_t)qi * N_DOCS + d;
    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {
        if (lane == 0u) doc_scores[out_i] = -1e30f;
        return;
    }

    const size_t q_base = (size_t)qi * Q_TOKS;
    float total = 0.0f;
    for (uint qt = 0u; qt < Q_TOKS; ++qt) {
        auto s_row = sims_f16 + (q_base + qt) * N_TOKS;
        float m = -1e30f;
        for (int j = j0 + (int)lane; j < j1; j += 32) {
            const float v = float(s_row[j]);
            m = (isnan(v) || v > m) ? v : m;
        }
        #pragma unroll
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(m, off);
            m = (isnan(m) || isnan(ov)) ? NAN : max(m, ov);
        }
        if (lane == 0u) total += m;
    }
    if (lane == 0u) doc_scores[out_i] = total;
    """
    return mx.fast.metal_kernel(
        name="vpack_v3_fp16_maxsim_sims_reduce",
        input_names=["sims_f16", "doc_offsets", "params"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


_APPLE10_GPU_CACHE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _is_apple10_gpu(mx: Any) -> bool:
    """Return True when `mx` targets an Apple10+ (M5+ NAX) GPU (weak-cached per MLX module)."""
    try:
        cached = _APPLE10_GPU_CACHE.get(mx)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    fn = getattr(mx, "device_info", None)
    if not callable(fn):
        return False
    try:
        info = fn()
        arch = str(info.get("architecture", "")).lower()
        name = str(info.get("device_name", "")).lower()
        res = ("apple m5" in name) or ("apple m6" in name) or ("g17" in arch) or ("g18" in arch)
    except Exception:
        res = False
    try:
        _APPLE10_GPU_CACHE[mx] = res
    except TypeError:
        pass
    return res


def _direct_fp16_maxsim_metal(
    mx: Any,
    q_f16_3d: Any,
    doc_toks_f16: Any,
    doc_offsets_i32: Any,
    *,
    max_scratch_bytes: int = _MAXSIM_METAL_SCRATCH_CAP_BYTES,
) -> Any:
    """Exact small-corpus GPU FP16 MaxSim (`mx.matmul` + ragged segment-max+sum) capped at `<= 64 MiB` sims (`fs-ux5e`)."""
    b_q, q_toks, dim = int(q_f16_3d.shape[0]), int(q_f16_3d.shape[1]), int(q_f16_3d.shape[2])
    n_toks = int(doc_toks_f16.shape[0])
    n_docs = max(0, int(doc_offsets_i32.shape[0]) - 1)
    if b_q == 0 or n_docs == 0:
        return mx.zeros((b_q, n_docs), dtype=mx.float32)  # guard: allow-fp32
    doc_offs_c = mx.contiguous(doc_offsets_i32)
    if q_toks == 0 or n_toks == 0:
        nonempty = doc_offs_c[1:] > doc_offs_c[:-1]
        row0 = mx.where(
            nonempty,
            mx.array(0.0 if q_toks == 0 else -1e30, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        return mx.broadcast_to(row0[None, :], (b_q, n_docs))

    kern = _build_fp16_maxsim_sims_reduce_kernel()
    n_tg_x = (n_docs + 3) // 4
    # sims_f16 uses 2 bytes/elem; cap strictly <= max_scratch_bytes (64 MiB default)
    max_elems = max(1, int(max_scratch_bytes) // 2)
    per_q_elems = q_toks * n_toks
    q_c = mx.contiguous(q_f16_3d if q_f16_3d.dtype == mx.float16 else q_f16_3d.astype(mx.float16))
    d_f16 = doc_toks_f16 if doc_toks_f16.dtype == mx.float16 else doc_toks_f16.astype(mx.float16)
    d_t = d_f16.T

    if per_q_elems <= max_elems:
        b_chunk = max(1, min(b_q, max_elems // per_q_elems))
        chunks: list[Any] = []
        for q0 in range(0, b_q, b_chunk):
            q1 = min(q0 + b_chunk, b_q)
            cb = q1 - q0
            q_sub = q_c if (q0 == 0 and q1 == b_q) else q_c[q0:q1]
            sims = mx.matmul(q_sub.reshape(cb * q_toks, dim), d_t)
            params = mx.array([cb, q_toks, n_docs, n_toks], dtype=mx.uint32)
            (sc_chunk,) = kern(  # guard: allow-fp32
                inputs=[sims, doc_offs_c, params],
                output_shapes=[(cb, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_tg_x * 128, cb, 1),
                threadgroup=(128, 1, 1),
            )
            if b_chunk < b_q:
                mx.eval(sc_chunk)  # guard: allow-eval
            chunks.append(sc_chunk)
        return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)

    qt_chunk = max(1, max_elems // n_toks)
    nonempty_2d = (doc_offs_c[1:] > doc_offs_c[:-1])[None, :]
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
    row_chunks: list[Any] = []
    for qi in range(b_q):
        acc: Any | None = None
        for qt0 in range(0, q_toks, qt_chunk):
            qt1 = min(qt0 + qt_chunk, q_toks)
            cqt = qt1 - qt0
            sims = mx.matmul(q_c[qi, qt0:qt1, :], d_t)
            params = mx.array([1, cqt, n_docs, n_toks], dtype=mx.uint32)
            (part,) = kern(  # guard: allow-fp32
                inputs=[sims, doc_offs_c, params],
                output_shapes=[(1, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_tg_x * 128, 1, 1),
                threadgroup=(128, 1, 1),
            )
            acc = part if acc is None else mx.where(nonempty_2d, acc + part, neg_inf_mx)
            mx.eval(acc)  # guard: allow-eval
        assert acc is not None
        row_chunks.append(acc)
    return row_chunks[0] if len(row_chunks) == 1 else mx.concatenate(row_chunks, axis=0)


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
    max_scratch_bytes: int = _MAXSIM_METAL_SCRATCH_CAP_BYTES,
    sort_output: bool = True,
) -> tuple[Any, Any]:
    """GPU top-R document shortlist + fused exact FP16 MaxSim rerank (`fs-ux5e`).

    Supports both unbatched (`stage1_doc_scores [N_docs]`, `q_f16 [Q_toks, D]` -> `([eff_k], [eff_k])`)
    and batched (`stage1_doc_scores [B_q, N_docs]`, `q_f16 [B_q, Q_toks, D]` -> `([B_q, eff_k], [B_q, eff_k])`)
    inputs in a single Metal dispatch, enforcing `<= max_scratch_bytes` (default `64 MiB`) chunking.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    grouped9 = isinstance(doc_toks_f16, Grouped9)
    dim = validate_v3_dim(int((doc_toks_f16.high if grouped9 else doc_toks_f16).shape[1]))
    kernel_options = {"grouped9": True} if grouped9 else {}
    s1_ndim = len(stage1_doc_scores.shape)
    q_ndim = len(q_f16.shape)
    is_batched = s1_ndim == 2 or q_ndim == 3

    if is_batched:
        if s1_ndim != 2 or q_ndim != 3:
            raise ValueError(
                f"Batched rerank_maxsim_fp16_metal expects stage1_doc_scores [B_q, N_docs] and "
                f"q_f16 [B_q, Q_toks, D], got {tuple(stage1_doc_scores.shape)} and {tuple(q_f16.shape)}"
            )
        b_q = int(stage1_doc_scores.shape[0])
        n_docs = int(stage1_doc_scores.shape[1])
        if int(q_f16.shape[0]) != b_q:
            raise ValueError(
                f"Batch mismatch in rerank_maxsim_fp16_metal: stage1 B_q={b_q} != q_f16 B_q={int(q_f16.shape[0])}"
            )
        if b_q == 0 or n_docs == 0 or top_k <= 0:
            return (
                mx.zeros((b_q, 0), dtype=mx.uint32),
                mx.zeros((b_q, 0), dtype=mx.float32),  # guard: allow-fp32
            )
        eff_r = min(max(int(top_k), int(top_r)), n_docs)
        eff_k = min(int(top_k), eff_r)
        total_q = int(q_f16.shape[1])
        if int(q_f16.shape[2]) != dim:
            raise ValueError(f"q_f16 dim {int(q_f16.shape[2])} != doc_toks_f16 dim {dim}")

        doc_inputs = doc_toks_f16.metal_buffers(mx) if grouped9 else (mx.contiguous(doc_toks_f16),)
        doc_offs_c = mx.contiguous(doc_offsets_i32)
        q_tile = 16 if total_q <= 16 else 32
        kern = _build_fp16_maxsim_rerank_kernel(dim, q_tile=q_tile, **kernel_options) if total_q > 0 else None
        per_q_bytes = max(
            1,
            (n_docs * 8 if eff_r < n_docs else 0)
            + eff_r * 28
            + max(1, total_q) * dim * 2,
        )
        b_chunk = max(1, min(b_q, max(1, int(max_scratch_bytes)) // per_q_bytes))
        out_d_chunks: list[Any] = []
        out_s_chunks: list[Any] = []

        for q0 in range(0, b_q, b_chunk):
            q1 = min(q0 + b_chunk, b_q)
            cb = q1 - q0
            if eff_r < n_docs:
                s1_slice = stage1_doc_scores if (q0 == 0 and q1 == b_q) else stage1_doc_scores[q0:q1]
                cand_docs = mx.contiguous(
                    mx.argpartition(-s1_slice, kth=eff_r - 1, axis=-1)[:, :eff_r].astype(mx.uint32)
                )
            else:
                cand_docs = mx.contiguous(
                    mx.broadcast_to(mx.arange(n_docs, dtype=mx.uint32)[None, :], (cb, n_docs))
                )

            if total_q <= 0:
                c_i32 = cand_docs.astype(mx.int32)
                nonempty = doc_offs_c[c_i32 + 1] > doc_offs_c[c_i32]
                cand_scores = mx.where(
                    nonempty,
                    mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
                    mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
                )
            else:
                assert kern is not None
                q_src = q_f16 if (q0 == 0 and q1 == b_q) else q_f16[q0:q1]
                q_c = mx.contiguous(q_src if q_src.dtype == mx.float16 else q_src.astype(mx.float16))
                cand_scores = None
                for st in range(0, total_q, q_tile):
                    qt = min(q_tile, total_q - st)
                    q_param = mx.array([qt, cb, eff_r, total_q, st], dtype=mx.uint32)
                    (part,) = kern(  # guard: allow-fp32
                        inputs=[q_c, *doc_inputs, doc_offs_c, cand_docs, q_param],
                        output_shapes=[(cb, eff_r)],
                        output_dtypes=[mx.float32],
                        grid=(eff_r * 128, cb, 1),
                        threadgroup=(128, 1, 1),
                    )
                    cand_scores = (
                        part if cand_scores is None else mx.where(part <= -1e29, -1e30, cand_scores + part)
                    )
            assert cand_scores is not None
            if not sort_output and eff_k == eff_r:
                chunk_d, chunk_s = cand_docs, cand_scores
            else:
                order = mx.argsort(-cand_scores, axis=-1)[:, :eff_k]
                chunk_d = mx.take_along_axis(cand_docs, order, axis=-1)
                chunk_s = mx.take_along_axis(cand_scores, order, axis=-1)
            if b_chunk < b_q:
                mx.eval(chunk_d, chunk_s)  # guard: allow-eval
            out_d_chunks.append(chunk_d)
            out_s_chunks.append(chunk_s)

        if len(out_d_chunks) == 1:
            return out_d_chunks[0], out_s_chunks[0]
        return mx.concatenate(out_d_chunks, axis=0), mx.concatenate(out_s_chunks, axis=0)

    if s1_ndim != 1 or q_ndim != 2:
        raise ValueError(
            f"Unbatched rerank_maxsim_fp16_metal expects stage1_doc_scores [N_docs] and "
            f"q_f16 [Q_toks, D], got {tuple(stage1_doc_scores.shape)} and {tuple(q_f16.shape)}"
        )
    n_docs = int(stage1_doc_scores.shape[0])
    if n_docs == 0 or top_k <= 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    eff_r = min(max(int(top_k), int(top_r)), n_docs)
    eff_k = min(int(top_k), eff_r)
    if eff_r < n_docs:
        cand_docs = mx.contiguous(mx.argpartition(-stage1_doc_scores, kth=eff_r - 1)[:eff_r].astype(mx.uint32))
    else:
        cand_docs = mx.arange(n_docs, dtype=mx.uint32)

    total_q = int(q_f16.shape[0])
    if int(q_f16.shape[1]) != dim:
        raise ValueError(f"q_f16 dim {int(q_f16.shape[1])} != doc_toks_f16 dim {dim}")
    doc_offs_c = mx.contiguous(doc_offsets_i32)
    if total_q <= 0:
        c_i32 = cand_docs.astype(mx.int32)
        nonempty = doc_offs_c[c_i32 + 1] > doc_offs_c[c_i32]
        cand_scores = mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        order = mx.argsort(-cand_scores)[:eff_k]
        return cand_docs[order], cand_scores[order]
    doc_inputs = doc_toks_f16.metal_buffers(mx) if grouped9 else (mx.contiguous(doc_toks_f16),)
    q_c = mx.contiguous(q_f16 if q_f16.dtype == mx.float16 else q_f16.astype(mx.float16))
    q_tile = 16 if total_q <= 16 else 32
    kern = _build_fp16_maxsim_rerank_kernel(dim, q_tile=q_tile, **kernel_options)
    cand_scores = None
    for st in range(0, total_q, q_tile):
        qt = min(q_tile, total_q - st)
        q_param = mx.array([qt, 1, eff_r, total_q, st], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[q_c, *doc_inputs, doc_offs_c, cand_docs, q_param],
            output_shapes=[(eff_r,)],
            output_dtypes=[mx.float32],
            grid=(eff_r * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        cand_scores = part if cand_scores is None else mx.where(part <= -1e29, -1e30, cand_scores + part)
    assert cand_scores is not None
    if not sort_output and eff_k == eff_r:
        return cand_docs, cand_scores
    order = mx.argsort(-cand_scores)[:eff_k]
    return cand_docs[order], cand_scores[order]


_DEFAULT_RERANK_MAXSIM_FP16_METAL = rerank_maxsim_fp16_metal


def _select_topk_indices_2d_metal(
    mx: Any,
    scores_2d: Any,
    k: int,
    *,
    out_dtype: Any,
    grouped9_pq4d_1024: bool = False,
) -> Any:
    """Select unsorted top-`k` indices along axis -1 of `[Q, N]` FP32 scores.

    Match the scalar partition's cutoff membership even when equal scores
    span the shortlist boundary. Keep single queries on `mx.argpartition`.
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

        # Smaller batches only qualified on unfiltered PQ4D with grouped9
        # refinement. Leave the shared selector thresholds unchanged.
        short_batch = grouped9_pq4d_1024 and 8 <= n_rows < 16 and 65536 <= n_cols <= 131072 and k_eff == 128
        if short_batch or should_use_hist11_topk_metal(n_rows, n_cols, k_eff):
            idx = hist11_fp16bin_topk_f32_metal(
                scores_2d, k=k_eff, force_metal=short_batch, stable_ties=True
            )
            return idx if idx.dtype == out_dtype else idx.astype(out_dtype)
    return mx.argpartition(scores_2d, kth=-k_eff, axis=-1)[:, -k_eff:].astype(out_dtype)


# ---------------------------------------------------------------------------
# 4. High-Level `CompressedVPackIndex` (Unified CPU + Lazy Metal Scorer)
# ---------------------------------------------------------------------------


@dataclass
class CompressedVPackIndex:
    """Compressed-domain retrieval index backing `.vpack v3` (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, dense-only `e8q_c4`).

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
    rerank_packed10: _vpack_packed10.Packed10 | None = None
    rerank_grouped9: Grouped9 | None = None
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
        if self.codec == "e8q_c4":
            if self.doc_offsets_i32 is not None:
                raise ValueError("e8q_c4 supports dense indexes only")
            if self.norms_f16 is not None or self.codebook_f32 is not None:
                raise ValueError("e8q_c4 uses fixed roots and per-vector scale/bias")
            if (
                self.codes_u32.ndim != 2
                or self.codes_u32.shape[1] != self.dim // 64
                or self.codes_u32.dtype != np.uint32
                or self.scale_bias_f16 is None
                or self.scale_bias_f16.shape != (len(self.codes_u32), 2)
                or self.scale_bias_f16.dtype != np.float16
            ):
                raise ValueError("Invalid e8q_c4 packed codes or scale_bias_f16")
        if self.rerank_grouped9 is not None and self.rerank_packed10 is not None:
            raise ValueError("An index can carry only one packed refinement precision")
        if self.packed_refinement is not None and (
            self.codec != "pq4d_c16"
            or (self.is_multi_vector and self.rerank_packed10 is not None)
            or self.rerank_fp16 is not None
            or self.packed_refinement.high.shape != (self.num_vectors, self.dim)
        ):
            raise ValueError(f"{self.packed_refinement.precision} refinement requires a compatible PQ4D index with matching rows")
        self.fwht_seed = int(self.fwht_seed)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32 = r1
        self._r2_f32 = r2

    @property
    def packed_refinement(self) -> _vpack_packed10.Packed10 | None:
        return self.rerank_grouped9 if self.rerank_grouped9 is not None else self.rerank_packed10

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
        return self.nbytes + rr + (self.packed_refinement.nbytes if self.packed_refinement is not None else 0)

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
        self.rerank_packed10 = None
        self.rerank_grouped9 = None

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        *,
        codec: VPackV3Codec = "gw1b_fwht",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        include_rerank_fp16: bool = True,
        rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        e8_fused_encode: bool = False,
        vector_space: str | None = None,
    ) -> CompressedVPackIndex:
        """Build a `CompressedVPackIndex` from `[N, D]` embeddings (L2-normalized automatically)."""
        validate_vector_space(vector_space)
        raw_codec = validate_v3_codec(codec)
        eff_l5_cm = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        eff_l5_am = validate_l5_r4_alpha_mode(l5_alpha_mode)
        eff_codec = resolve_v3_codec(raw_codec, use_metal=use_metal, fallback_to_e8=fallback_to_e8)
        if e8_fused_encode and eff_codec != "e8_2b":
            raise ValueError("e8_fused_encode requires codec=e8_2b")
        applied_l5_cm: L5R4CompandMode = eff_l5_cm if eff_codec == "l5_r4" else "none"
        arr = np.asarray(vectors)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a 2D array [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        eff_vs = validate_vector_space(vector_space, dim=dim)

        offs_i32: np.ndarray | None = None
        if doc_offsets is not None:
            if eff_codec == "e8q_c4":
                raise ValueError("e8q_c4 supports dense indexes only")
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

        if rerank_precision not in (None, "fp16", *PACKED_TYPES):
            raise ValueError(f"Unsupported rerank_precision {rerank_precision!r}")
        if rerank_precision == "packed10" and (eff_codec != "pq4d_c16" or offs_i32 is not None):
            raise ValueError("packed10 refinement requires a dense pq4d_c16 index")
        if rerank_precision == "grouped9" and eff_codec != "pq4d_c16":
            raise ValueError("grouped9 refinement requires a pq4d_c16 index")
        if eff_codec == "pq4d_c16" and n_vecs * dim * 4 > _vpack_pq4d_builder.BOUNDED_BUILD_THRESHOLD_BYTES:
            buffers = _vpack_pq4d_builder.build_rows(
                arr, seed=fwht_seed, iters=pq_iters, use_metal=use_metal,
                precision=rerank_precision, include_fp16=include_rerank_fp16,
            )
            return cls(codec=eff_codec, dim=dim, fwht_seed=fwht_seed, doc_offsets_i32=offs_i32,
                       vector_space=eff_vs, **buffers)
        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)
        row_type = PACKED_TYPES.get(rerank_precision)
        packed_store = row_type.encode(normed) if row_type is not None else None
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16 and packed_store is None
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
                    rerank_packed10=packed_store if rerank_precision == "packed10" else None,
                    rerank_grouped9=packed_store if rerank_precision == "grouped9" else None,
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
                codes_u32=np.empty((0, dim // (64 if eff_codec == "e8q_c4" else 16)), dtype=np.uint32),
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
        chunk = _FWHT_BUILD_ROWS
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
                rerank_packed10=packed_store if rerank_precision == "packed10" else None,
                rerank_grouped9=packed_store if rerank_precision == "grouped9" else None,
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

        if eff_codec == "e8q_c4":
            codes_u32, sb_f16 = encode_e8q_c4(d_c_rot)
        else:
            codes_u32, sb_f16 = encode_e8_2b(d_c_rot, symmetric=True, use_metal=use_metal, fused=e8_fused_encode)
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
        rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        e8_fused_encode: bool = False,
        vector_space: str | None = None,
    ) -> CompressedVPackIndex:
        """Build a `.vpack v3` index from `[N, D]` vectors (alias for `build`, works with zero MLX)."""
        return cls.build(
            vectors,
            codec=codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            rerank_precision=rerank_precision,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=l5_compand_mode,
            l5_alpha_mode=l5_alpha_mode,
            fallback_to_e8=fallback_to_e8,
            use_metal=use_metal,
            e8_fused_encode=e8_fused_encode,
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
        e8_fused_encode: bool = False,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
    ) -> int:
        """Incrementally append `[M, D]` vectors against frozen `mu_f32` and `codebook_f32` (O(1) refit)."""
        if e8_fused_encode and self.codec != "e8_2b":
            raise ValueError("e8_fused_encode requires codec=e8_2b")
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
                self._mlx_cache.clear()
            return 0

        old_n = self.num_vectors
        if old_n == 0 and bool(np.all(self.mu_f32 == np.float32(0.0))):
            built = CompressedVPackIndex.build(
                arr,
                codec=self.codec,
                doc_offsets=new_offs_i32,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                rerank_precision=self.packed_refinement.precision if self.packed_refinement is not None else None,
                pq_iters=pq_iters,
                l5_encoder=l5_encoder,
                l5_compand_mode=self.l5_compand_mode,
                l5_alpha_mode=l5_alpha_mode,
                e8_fused_encode=e8_fused_encode,
                use_metal=use_metal,
                vector_space=self.vector_space,
            )
            self.mu_f32 = built.mu_f32
            self.codes_u32 = built.codes_u32
            self.norms_f16 = built.norms_f16
            self.codebook_f32 = built.codebook_f32
            self.scale_bias_f16 = built.scale_bias_f16
            self.rerank_fp16 = built.rerank_fp16
            self.rerank_packed10 = built.rerank_packed10
            self.rerank_grouped9 = built.rerank_grouped9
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
        packed_appended = self.packed_refinement.append(normed) if self.packed_refinement is not None else None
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
            if self.codec == "e8q_c4":
                new_codes, new_sb = encode_e8q_c4(new_rot)
            else:
                new_codes, new_sb = encode_e8_2b(new_rot, symmetric=True, use_metal=use_metal, fused=e8_fused_encode)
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

        if self.rerank_grouped9 is not None:
            self.rerank_grouped9 = packed_appended
        else:
            self.rerank_packed10 = packed_appended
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
            if self.codec == "e8q_c4":
                c["c4_roots"] = mx.array(C4_ROOTS)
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

    def _score_l5_split_r512_metal(self, mx: Any, bufs: dict[str, Any], q_mx: Any) -> tuple[Any, Any]:
        """Return global row IDs and full L5 scores for the single-query sign shortlist."""
        if "l5_sign_scan" not in bufs:
            words = self.dim // 32
            signs = mx.contiguous(bufs["codes"][:, words : 2 * words])
            bias = bufs["scale_bias"][:, 1].astype(mx.float32)  # guard: allow-fp32
            # L5 stores +1 bias for zero embeddings. The sign scorer uses a negative norm.
            norms = mx.where(bias > 0, -1, mx.sqrt(mx.maximum(-2 * bias, 0))).astype(mx.float16)
            mx.eval(signs, norms)  # guard: allow-eval
            bufs["l5_sign_scan"] = (signs, norms)
        signs, norms = bufs["l5_sign_scan"]
        rot, const = _q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
        planes, delta = quantize_query_4bit_planes_mlx(rot)
        coarse = gw1b_4bq_dense_batch_score_metal(planes, delta, const, signs, norms, self.dim)
        rows = _select_topk_indices_2d_metal(mx, coarse, 512, out_dtype=mx.uint32)
        scores = l5_r4_dense_batch_score_metal(rot, const, bufs["codes"][rows[0]], bufs["scale_bias"][rows[0]])
        return rows, scores

    def _score_dense_stage1_metal(self, mx: Any, bufs: dict[str, Any], q_mx: Any, *, query_bits: int) -> Any:
        """Single-graph Metal Stage-1 Dense scorer `[Q, N]` across all `.vpack v3` codecs (`fs-bxwc`, `fs-7v2y`)."""
        if self.codec == "gw1b_fwht" and query_bits == 1:
            q_bits, q_norm, q_const = _q_center_fwht_signs_metal(
                q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
            )
            return gw1b_dense_batch_score_metal(
                q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], self.dim
            )
        q_rot, q_const = _q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
        if self.codec == "gw1b_fwht":
            q_planes, q_delta = quantize_query_4bit_planes_mlx(q_rot)
            return gw1b_4bq_dense_batch_score_metal(
                q_planes, q_delta, q_const, bufs["codes"], bufs["norms"], self.dim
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
        if self.codec == "e8q_c4":
            return e8q_c4_score_metal(mx, q_rot, q_const, bufs["codes"], bufs["scale_bias"], bufs["c4_roots"])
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
        query_bits = _validate_query_bits(query_bits)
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

        q_rot, q_sq, q_const = _rotate_query_cpu(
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
                q_bits = pack_sign_bits_u32(q_rot)
                q_norm = np.sqrt(q_sq)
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
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            out = e8q_c4_score_cpu(q_rot, q_const, self.codes_u32, self.scale_bias_f16)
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

    def _score_maxsim_stage1_metal(
        self, bufs: dict[str, Any], q: Any, offsets: Any, *, agg: DCNegAgg = "sum"
    ) -> Any:
        """Score normalized tokens. Preserve the leading batch axis if supplied."""
        token_shape = q.shape[:-1]
        flat = q.reshape(-1, self.dim)
        if self.codec == "gw1b_fwht":
            bits, norms, const = _q_center_fwht_signs_metal(flat, bufs["mu"], bufs["r1"], bufs["r2"])
            return gw1b_maxsim_score_metal(
                bits.reshape(*token_shape, self.dim // 32), norms.reshape(*token_shape),
                const.reshape(*token_shape), bufs["codes"], bufs["norms"], offsets, self.dim, agg=agg,
            )
        rotated, const = _q_center_fwht_rotate_metal(flat, bufs["mu"], bufs["r1"], bufs["r2"])
        return pq4d_c16_maxsim_score_metal(
            rotated.reshape(*q.shape), const.reshape(*token_shape), bufs["codebook"],
            bufs["cb_half_n2"], bufs["codes"], offsets, bufs.get("scale_bias"), agg=agg,
        )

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

        if can_metal_ms:
            assert mx is not None
            bufs = self._get_mlx_buffers(mx)
            offs_mx = (
                bufs["doc_offsets"]
                if (offs is self.doc_offsets_i32 and "doc_offsets" in bufs)
                else mx.array(offs, dtype=mx.int32)
            )
            tokens = q_normed[0] if n_q == 1 else q_normed
            q_mx = mx.array(np.ascontiguousarray(tokens), dtype=mx.float32)  # guard: allow-fp32
            sc_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx, agg=agg)
            mx.eval(sc_mx)  # guard: allow-eval
            out = np.array(sc_mx, dtype=np.float32).reshape(n_q, n_docs)
        elif fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = pq4d_c16_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codebook_f32,
                packed,
                offs,
                self.scale_bias_f16,
                raw_codes=self.codes_u32,
                polish_top_r=int(fastscan_polish_top_r),
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 1:
            assert self.norms_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            _, q_bits, q_norm, q_const = prepare_queries_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = gw1b_1bq_score_maxsim_fast(
                q_bits.reshape(n_q, q_toks, self.dim // 32),
                q_norm.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 4:
            assert self.norms_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            out = gw1b_4bq_score_maxsim_fast(
                q_planes.reshape(n_q, q_toks, *q_planes.shape[1:]),
                q_delta.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = e8_2b_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = l5_r4_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                compand_mode=self.l5_compand_mode,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        else:
            out = np.empty((n_q, n_docs), dtype=np.float32)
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
            def _score_fused_batch(q_3d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
                qt = int(q_3d.shape[1])
                if qt == 0:
                    row0 = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                    return np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_allowed)).copy(), dtype=np.float32)
                q_flat = np.ascontiguousarray(q_3d.reshape(n_q * qt, self.dim), dtype=np.float32)
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_flat, self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        full_sc = gw1b_4bq_score_maxsim_fast(
                            q_planes.reshape(n_q, qt, *q_planes.shape[1:]),
                            q_delta.reshape(n_q, qt),
                            q_const.reshape(n_q, qt),
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            agg=agg,
                            doc_ids=allowed_docs,
                        )
                    else:
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
                        full_sc = gw1b_1bq_score_maxsim_fast(
                            q_bits.reshape(n_q, qt, self.dim // 32),
                            q_norm.reshape(n_q, qt),
                            q_const.reshape(n_q, qt),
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
                        q_rot.reshape(n_q, qt, self.dim),
                        q_const.reshape(n_q, qt),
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
                        q_rot.reshape(n_q, qt, self.dim),
                        q_const.reshape(n_q, qt),
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        agg=agg,
                        doc_ids=allowed_docs,
                    )
                return np.ascontiguousarray(full_sc[:, allowed_docs], dtype=np.float32)

            s_pos_sub = _score_fused_batch(qp_norm, "sum")
            if not has_neg:
                out[:, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_fused_batch(qn_norm, neg_agg)
                for qi in range(n_q):
                    out[qi, allowed_docs] = _combine_dc_scores(
                        s_pos_sub[qi], s_neg_sub[qi], alpha, valid_mask=valid_sub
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

        if sub_packed is not None:
            assert self.codebook_f32 is not None

            def _score_pq_sub_batch(q_3d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
                qt = int(q_3d.shape[1])
                if qt == 0:
                    row0 = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                    return np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_allowed)).copy(), dtype=np.float32)
                q_flat = np.ascontiguousarray(q_3d.reshape(n_q * qt, self.dim), dtype=np.float32)
                q_rot, _, q_const = _rotate_query_cpu(
                    q_flat, self.mu_f32, self._r1_f32, self._r2_f32
                )
                return pq4d_c16_score_maxsim_fastscan(
                    q_rot.reshape(n_q, qt, self.dim),
                    q_const.reshape(n_q, qt),
                    self.codebook_f32,
                    sub_packed,
                    sub_offsets,
                    sub_sb_f16,
                    raw_codes=sub_codes_u32,
                    polish_top_r=int(fastscan_polish_top_r),
                    agg=agg,
                )

            s_pos_sub = _score_pq_sub_batch(qp_norm, "sum")
            if not has_neg:
                out[:, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_pq_sub_batch(qn_norm, neg_agg)
                for qi in range(n_q):
                    out[qi, allowed_docs] = _combine_dc_scores(
                        s_pos_sub[qi], s_neg_sub[qi], alpha, valid_mask=valid_sub
                    )
            return out

        def _score_sub_one(q_2d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
            qt = int(q_2d.shape[0])
            if qt == 0:
                return np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            q_rot, q_sq, q_const = _rotate_query_cpu(
                q_2d, self.mu_f32, self._r1_f32, self._r2_f32
            )
            tok_sc = self._score_dense_subset_cpu(
                q_rot, q_sq, q_const, flat_toks, query_bits=eff_qbits, fastscan=fastscan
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
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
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
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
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
            _validate_doc_offsets(doc_offsets, self.num_vectors)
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
        q_toks = int(q_arr.shape[1])
        if n_q == 0 or n_docs == 0:
            empty = np.empty((n_q, n_docs), dtype=np.float32)
            return empty[0] if was_2d else empty
        if q_toks == 0:
            nonempty_m = np.diff(offs) > 0
            row0 = np.where(nonempty_m, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            out0 = np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_docs)).copy(), dtype=np.float32)
            return out0[0] if was_2d else out0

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
            tokens = q_normed[0] if n_q == 1 else q_normed
            q_mx = mx.array(np.ascontiguousarray(tokens), dtype=mx.float32)  # guard: allow-fp32
            sc_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx)
            mx.eval(sc_mx)  # guard: allow-eval
            out = np.array(sc_mx, dtype=np.float32).reshape(n_q, n_docs)
            return out[0] if was_2d else out

        # CPU fallback (covers all 4 codecs including `e8_2b` & `l5_r4`; match Metal `gw1b_maxsim_score_metal` 1bQ)
        if fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = pq4d_c16_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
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
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            _, q_bits, q_norm, q_const = prepare_queries_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = gw1b_1bq_score_maxsim_fast(
                q_bits.reshape(n_q, q_toks, self.dim // 32),
                q_norm.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg="sum",
            )
            return out[0] if was_2d else out
        if fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = e8_2b_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                agg="sum",
            )
            return out[0] if was_2d else out
        if fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = l5_r4_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                compand_mode=self.l5_compand_mode,
                agg="sum",
            )
            return out[0] if was_2d else out
        out = np.empty((n_q, n_docs), dtype=np.float32)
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
        q_sq: np.ndarray,
        q_const: np.ndarray,
        subset_ids: np.ndarray,
        *,
        query_bits: int = 4,
        fastscan: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> np.ndarray:
        """Score `[Q, M]` strictly over the indexed `subset_ids` without touching disallowed rows."""
        sub_codes = np.ascontiguousarray(self.codes_u32[subset_ids], dtype=np.uint32)
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            sub_norms = np.ascontiguousarray(self.norms_f16[subset_ids], dtype=np.float16)
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                return gw1b_4bq_score_dense_fast(
                    q_planes, q_delta, q_const, sub_codes, sub_norms, self.dim,
                    cpu_backend=cpu_backend, max_threads=max_threads,
                )
            q_bits = pack_sign_bits_u32(q_rot)
            q_norm = np.sqrt(q_sq)
            return gw1b_score_dense_cpu(
                q_bits, q_norm, q_const, sub_codes, sub_norms, self.dim, use_fastscan=fastscan,
                cpu_backend=cpu_backend, max_threads=max_threads,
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
                q_rot, q_const, sub_codes, sub_sb, compand_mode=self.l5_compand_mode, use_fastscan=fastscan,
                cpu_backend=cpu_backend, max_threads=max_threads,
            )
        assert self.scale_bias_f16 is not None
        sub_sb = np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
        if self.codec == "e8q_c4":
            return e8q_c4_score_cpu(q_rot, q_const, sub_codes, sub_sb)
        return e8_2b_score_dense_cpu(
            q_rot, q_const, sub_codes, sub_sb, use_fastscan=fastscan,
            cpu_backend=cpu_backend, max_threads=max_threads,
        )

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
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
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
            q_rot, q_sq, q_const = _rotate_query_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            sub_stage1 = self._score_dense_subset_cpu(
                q_rot, q_sq, q_const, allowed_ids, query_bits=query_bits,
                cpu_backend=cpu_backend, max_threads=max_threads,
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
                q_rot, _, q_const = _rotate_query_cpu(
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
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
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
            q_rot, _, q_const = _rotate_query_cpu(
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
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
            q_rot, _, q_const = _rotate_query_cpu(
                q2, self.mu_f32, self._r1_f32, self._r2_f32
            )
            if self.codec == "l5_r4":
                cand_ids_all, cand_sc_all = l5_r4_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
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
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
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
        use_rerank: bool = True,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int = 4,
        l5_split_r512: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k row indices and scores.

        CPU kernels use `cpu_backend` and at most `max_threads` worker threads
        (zero selects the kernel default). NumPy and BLAS manage their own threads.
        Set `use_rerank=False` to return compressed scores even with an FP16 store.

        With `l5_split_r512=True`, a single unfiltered Metal query on a uniform L5
        index scans its sign bits, then scores 512 candidates with full L5. This
        approximate shortlist can change recall. Other shapes, codecs, filters,
        CPU searches and requests needing over 512 candidates use the regular path.
        The first eligible call caches a sign mirror and FP16 norms on the GPU.
        """
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_dense",
        )
        k = _validate_positive_int(k, name="k")
        rerank_top_r = _validate_non_negative_int(rerank_top_r, name="rerank_top_r")
        max_threads = _validate_non_negative_int(max_threads, name="max_threads")
        query_bits = _validate_query_bits(query_bits)
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        allow_bitset, allowed_ids = _resolve_allow_filter(allow_ids, allow_mask, n_vecs)
        packed = self.packed_refinement if use_rerank else None
        if packed is not None and rerank_fp16 is not None:
            raise ValueError(f"Cannot combine {packed.precision} refinement with a rerank_fp16 override")
        if q_n == 0 or n_vecs == 0:
            ei = np.full((q_n, k), -1, dtype=np.int32)
            es = np.full((q_n, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_1d else (ei, es)

        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16
        if not use_rerank:
            rr_store = None
        if allow_bitset is not None:
            assert allowed_ids is not None
            if packed is not None:
                depth = min(max(k, rerank_top_r), allowed_ids.size)
                if depth == allowed_ids.size:
                    ids = np.broadcast_to(allowed_ids, (q_n, depth))
                else:
                    ids, _ = self._search_dense_filtered(
                        q2, depth, rerank_top_r=0, rr_store=None, use_metal=use_metal,
                        query_bits=query_bits, query_vector_space=query_vector_space,
                        allow_bitset=allow_bitset, allowed_ids=allowed_ids,
                        cpu_backend=cpu_backend, max_threads=max_threads,
                    )
                f_idx, f_sc = packed.topk(
                    q2, ids, k, mx=_resolve_use_metal(use_metal), backend=cpu_backend, max_threads=max_threads
                )
                return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)

        eff_k = min(int(k), n_vecs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_vecs)

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048:
            bufs = self._get_mlx_buffers(mx, need_rerank=(rerank_fp16 is None and rr_store is not None))
            rr_mx = None
            if rr_store is not None:
                rr_mx = mx.array(rr_store, dtype=mx.float16) if rerank_fp16 is not None else bufs.get("rerank_fp16")
            q_mx = mx.array(q2, dtype=mx.float32)  # guard: allow-fp32
            if (rr_mx is not None or packed is not None) and eff_r >= n_vecs:
                all_ids_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.uint32)[None, :], (q_n, n_vecs))
                all_sc = (packed.metal_scores(mx, q_mx, all_ids_mx) if packed is not None else
                          rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, all_ids_mx, self.dim))
                if eff_k < n_vecs and packed is None:
                    cand_mx = _select_topk_indices_2d_metal(mx, all_sc, eff_k, out_dtype=mx.int32)
                    cand_sc_mx = mx.take_along_axis(all_sc, cand_mx, axis=-1)
                else:
                    cand_mx = all_ids_mx.astype(mx.int32)
                    cand_sc_mx = all_sc
            else:
                shortlist = None
                depth = eff_r if rr_mx is not None or packed is not None else eff_k
                if (
                    l5_split_r512
                    and self.codec == "l5_r4"
                    and self.l5_compand_mode == "none"
                    and q_n == 1
                    and depth <= 512 < n_vecs
                ):
                    shortlist, stage1_mx = self._score_l5_split_r512_metal(mx, bufs, q_mx)
                else:
                    stage1_mx = self._score_dense_stage1_metal(mx, bufs, q_mx, query_bits=query_bits)
                local_ids = _select_topk_indices_2d_metal(
                    mx, stage1_mx, depth, out_dtype=mx.uint32,
                    grouped9_pq4d_1024=(
                        self.codec == "pq4d_c16" and self.dim == 1024 and isinstance(packed, Grouped9)
                    ),
                )
                cand_mx = local_ids if shortlist is None else mx.take_along_axis(shortlist, local_ids, axis=-1)
                if packed is not None:
                    cand_sc_mx = packed.metal_scores(mx, q_mx, cand_mx)
                elif rr_mx is not None:
                    cand_sc_mx = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, cand_mx, self.dim)
                elif depth == n_vecs:
                    cand_sc_mx = stage1_mx
                else:
                    cand_sc_mx = mx.take_along_axis(stage1_mx, local_ids, axis=-1)
            mx.eval(cand_mx, cand_sc_mx)  # guard: allow-eval
            cand_ids = np.array(cand_mx, dtype=np.int32)
            cand_sc = np.array(cand_sc_mx, dtype=np.float32)
            if packed is not None:
                out_idx, out_sc = _vpack_packed10.sorted_topk(cand_ids, cand_sc, k, n_vecs)
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            for qi in range(q_n):
                order = np.lexsort((cand_ids[qi], -cand_sc[qi]))[:eff_k]
                out_idx[qi, :eff_k] = cand_ids[qi, order]
                out_sc[qi, :eff_k] = cand_sc[qi, order]
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        q_rot, q_sq, q_const = _rotate_query_cpu(q2, self.mu_f32, self._r1_f32, self._r2_f32)
        stage1_k = eff_r if rr_store is not None or packed is not None else eff_k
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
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
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            stage1 = e8q_c4_score_cpu(q_rot, q_const, self.codes_u32, self.scale_bias_f16)
            cand_ids_all, cand_sc_all = _cpu_kernels._numpy_exact_topk_from_scores(
                stage1, np.arange(n_vecs, dtype=np.int32), stage1_k
            )
        elif query_bits == 4:
            assert self.norms_f16 is not None
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            cand_ids_all, cand_sc_all = gw1b_4bq_topk_dense_fast(
                q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim,
                k=stage1_k, cpu_backend=cpu_backend, max_threads=max_threads,
            )
        else:
            assert self.norms_f16 is not None
            cand_ids_all, cand_sc_all = gw1b_1bq_topk_dense(
                pack_sign_bits_u32(q_rot), np.sqrt(q_sq), q_const, self.codes_u32, self.norms_f16, self.dim,
                k=stage1_k, cpu_backend=cpu_backend, max_threads=max_threads,
            )
        if packed is not None:
            rr_i, rr_s = packed.topk(q2, cand_ids_all, k, mx=None, backend=cpu_backend, max_threads=max_threads)
            return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
        if rr_store is None:
            if eff_k == k:
                return (cand_ids_all[0], cand_sc_all[0]) if was_1d else (cand_ids_all, cand_sc_all)
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
            out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
        q_f16_all = np.ascontiguousarray(q2.astype(np.float16).astype(np.float32), dtype=np.float32)
        rr_i, rr_s = rerank_dense_fp16_candidates_fast(
            q_f16_all,
            rr_store,
            cand_ids_all[:, :eff_r],
            k=int(k),
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)

    def _search_maxsim_filtered(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        rr_store: np.ndarray | Grouped9 | None,
        use_metal: bool | Literal["auto"] | None,
        query_vector_space: str | None,
        allow_bitset: np.ndarray | None,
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

        # Score eligible documents directly, using compact token spans when needed.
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
                score_offsets, score_ids = offs, allowed_docs
                if isinstance(rr_store, np.ndarray) and n_docs >= max(4096, 8 * n_allowed):
                    # Point into the original FP16 rows. Odd local IDs are the selected
                    # documents, with gaps between them represented by even IDs.
                    score_offsets = np.empty(2 * n_allowed + 1, dtype=np.int32)
                    score_offsets[0] = 0
                    score_offsets[1::2] = starts
                    score_offsets[2::2] = ends
                    score_ids = np.arange(1, 2 * n_allowed, 2, dtype=np.int32)
                all_doc_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, score_offsets, score_ids)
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
                    q_rot, q_sq, q_const = _rotate_query_cpu(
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
                            q_bits = pack_sign_bits_u32(q_rot)
                            q_norm = np.sqrt(q_sq)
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

            use_fastscan = self.codec == "pq4d_c16" and total_sub_toks >= 128
            packed = None
            scan_docs = None
            # Reuse the full token layout for substantial multi-token queries only if
            # it is already resident. A first filtered query packs just its own rows.
            if (
                use_fastscan
                and self._pq4d_fastscan_blocks is not None
                and q_normed.shape[1] > 1
                and n_allowed * 8 >= n_docs
                and _cpu_kernels.get_cpu_retrieval_lib()[1] is not None
            ):
                packed = self._pq4d_fastscan_blocks
                scan_docs = allowed_docs
                scan_offsets, codes, scales = offs, self.codes_u32, self.scale_bias_f16
            else:
                if np.all(lens == 1):
                    flat_toks = starts
                else:
                    # Translate compact token positions back into their original document spans.
                    flat_toks = np.arange(total_sub_toks, dtype=np.int32)
                    flat_toks += np.repeat(starts - sub_offsets[:-1], lens)
                if use_fastscan:
                    scan_offsets = sub_offsets
                    codes = self.codes_u32[flat_toks]
                    scales = self.scale_bias_f16[flat_toks] if self.scale_bias_f16 is not None else None
                    packed = pack_pq4d_c16_fastscan_blocks(codes)
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if packed is not None:
                    assert self.codebook_f32 is not None
                    doc_sc = pq4d_c16_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        packed,
                        scan_offsets,
                        scales,
                        raw_codes=codes,
                        doc_ids=scan_docs,
                        polish_top_r=max(64, eff_r),
                    )
                    if scan_docs is not None:
                        doc_sc = doc_sc[scan_docs]
                else:
                    tok_sc = self._score_dense_subset_cpu(
                        q_rot,
                        q_sq,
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

        assert allow_bitset is not None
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
                q_rot, _, q_const = _rotate_query_cpu(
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
                q_rot, q_sq, q_const = _rotate_query_cpu(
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
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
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

    def _check_maxsim_refinement(self, doc_offsets: Any) -> None:
        packed = self.packed_refinement
        if packed is not None and (self.rerank_packed10 is not None or (
            self.doc_offsets_i32 is None and doc_offsets is None
        )):
            raise ValueError(f"{packed.precision} refinement on this index supports dense search only")

    def _maxsim_refinement(self, override: np.ndarray | None) -> Grouped9 | np.ndarray | None:
        if self.rerank_grouped9 is not None:
            if override is not None:
                raise ValueError("Cannot override grouped9 refinement with rerank_fp16")
            return self.rerank_grouped9
        rows = override if override is not None else self.rerank_fp16
        if rows is None:
            return None
        rows = np.asarray(rows)
        if not np.issubdtype(rows.dtype, np.floating):
            raise ValueError(f"rerank_fp16 must have floating dtype, got {rows.dtype}")
        if rows.shape != (self.num_vectors, self.dim):
            raise ValueError(f"rerank_fp16 must have shape ({self.num_vectors}, {self.dim}), got {rows.shape}")
        return np.ascontiguousarray(rows, dtype=np.float16)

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
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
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

        rr_store = self._maxsim_refinement(rerank_fp16)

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
                rr_sub = (
                    rr_store._decode_selected_rows(flat_toks) if isinstance(rr_store, Grouped9)
                    else rr_store[flat_toks]
                ).astype(np.float32)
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
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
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
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_maxsim requires `doc_offsets` on the index or as an argument")
        n_docs = max(0, int(offs.size) - 1)
        allow_bs, allowed_docs = _resolve_dc_allow_filter(
            allow_ids, allow_mask, allow_bitset, n_docs, skip_sparse_words=eff_prune_mode == "none"
        )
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
        rr_store = self._maxsim_refinement(rerank_fp16)

        # Opt-in Probabilistic RaBitQ/SiftMax pruning (Paper #7) over exact FP16 Stage-2.
        if (
            eff_prune_mode == "siftmax"
            and rr_store is not None and not isinstance(rr_store, Grouped9)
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

        if allowed_docs is not None:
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
            rr_mx = rr_store if isinstance(rr_store, Grouped9) else (
                mx.array(rr_store, dtype=mx.float16) if rerank_fp16 is not None else bufs.get("rerank_fp16")
            )
            if rr_mx is not None:
                offs_mx = (
                    bufs["doc_offsets"]
                    if (doc_offsets is None and "doc_offsets" in bufs)
                    else mx.array(offs, dtype=mx.int32)
                )
                q_toks = int(q_normed.shape[1])
                is_default_rerank = rerank_maxsim_fp16_metal is _DEFAULT_RERANK_MAXSIM_FP16_METAL
                skip_stage1 = eff_r >= n_docs

                # Direct exact GPU FP16 MaxSim (`mx.matmul` + coalesced ragged segment-max+sum, <= 64 MiB sims)
                # for small corpora when not mocked (`fs-ux5e`). On Apple10 (M5+ NAX), batched FP16 matmul
                # stays faster up to 6400 tokens; on Apple9 (M4), Stage-1 + MMA wins above 3200 tokens.
                direct_tok_cap = 6400 if (n_q >= 8 and _is_apple10_gpu(mx)) else 3200
                if (
                    is_default_rerank and not isinstance(rr_mx, Grouped9)
                    and self.num_vectors > 0
                    and self.num_vectors <= 8192
                    and (skip_stage1 or self.num_vectors <= direct_tok_cap)
                ):
                    q_in_f16 = mx.array(q_normed.astype(np.float16, copy=False), dtype=mx.float16)
                    doc_sc_mx = _direct_fp16_maxsim_metal(
                        mx,
                        q_in_f16,
                        rr_mx,
                        offs_mx,
                        max_scratch_bytes=_MAXSIM_METAL_SCRATCH_CAP_BYTES,
                    )
                    mx.eval(doc_sc_mx)  # guard: allow-eval
                    doc_sc_np = np.array(doc_sc_mx, dtype=np.float32)
                    all_docs = np.arange(n_docs, dtype=np.int32)
                    for qi in range(n_q):
                        row = doc_sc_np[qi]
                        order = np.lexsort((all_docs, -row))[:eff_k]
                        out_idx[qi, :eff_k] = all_docs[order]
                        out_sc[qi, :eff_k] = row[order]
                    return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

                def _dummy_s1(shape: tuple[int, ...]) -> Any:
                    zeros_fn = getattr(mx, "zeros", None)
                    if zeros_fn is not None:
                        return zeros_fn(shape, dtype=mx.float32)  # guard: allow-fp32
                    return mx.array(np.zeros(shape, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32

                if n_q == 1:
                    if skip_stage1:
                        q_f16_mx = mx.array(q_normed[0].astype(np.float16, copy=False), dtype=mx.float16)
                        s1_mx = _dummy_s1((n_docs,))
                    else:
                        q_mx = mx.array(q_normed[0], dtype=mx.float32)  # guard: allow-fp32
                        if can_metal_ms:
                            s1_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx)
                        else:
                            stage1_np = self.score_maxsim(
                                q_normed,
                                doc_offsets=offs,
                                use_metal=use_metal,
                                query_bits=qb_opt,
                                query_vector_space=query_vector_space,
                                fastscan=True,
                                fastscan_polish_top_r=max(64, eff_r),
                            )
                            s1_mx = mx.array(stage1_np[0], dtype=mx.float32)  # guard: allow-fp32
                        q_f16_mx = q_mx.astype(mx.float16)
                    rerank_kw: dict[str, Any] = {"top_r": eff_r, "top_k": eff_r}
                    if is_default_rerank:
                        rerank_kw["sort_output"] = False
                    top_d_mx, top_s_mx = rerank_maxsim_fp16_metal(
                        s1_mx,
                        q_f16_mx,
                        rr_mx,
                        offs_mx,
                        **rerank_kw,
                    )
                    mx.eval(top_d_mx, top_s_mx)  # guard: allow-eval
                    c_ids = np.array(top_d_mx, dtype=np.int32)
                    c_sc = np.array(top_s_mx, dtype=np.float32)
                    take = min(eff_k, int(c_ids.size))
                    if take > 0:
                        order = np.lexsort((c_ids, -c_sc))[:take]
                        out_idx[0, :take] = c_ids[order]
                        out_sc[0, :take] = c_sc[order]
                    return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

                # Batched Metal Stage-1 + Stage-2 rerank in ONE dispatch per <= 64 MiB chunk (fs-ux5e)
                est_bytes_per_q = max(
                    1,
                    (n_docs * 4 if skip_stage1 else n_docs * 8)
                    + eff_r * 28
                    + max(1, q_toks) * self.dim * 8
                    + (self.dim * 256 if (not skip_stage1 and can_metal_ms and self.codec == "pq4d_c16") else 0),
                )
                q_chunk = max(1, min(n_q, _MAXSIM_METAL_SCRATCH_CAP_BYTES // est_bytes_per_q))

                for q0 in range(0, n_q, q_chunk):
                    q1 = min(q0 + q_chunk, n_q)
                    cb = q1 - q0
                    q_slice = q_normed if (q0 == 0 and q1 == n_q) else q_normed[q0:q1]
                    q_chunk_np = (
                        q_slice
                        if (q_slice.dtype == np.float32 and q_slice.flags.c_contiguous)
                        else np.ascontiguousarray(q_slice, dtype=np.float32)
                    )
                    if skip_stage1:
                        q_f16_mx = mx.array(q_chunk_np.astype(np.float16, copy=False), dtype=mx.float16)
                        s1_mx = _dummy_s1((cb, n_docs))
                    elif can_metal_ms:
                        q_chunk_mx = mx.array(q_chunk_np, dtype=mx.float32)  # guard: allow-fp32
                        s1_mx = self._score_maxsim_stage1_metal(bufs, q_chunk_mx, offs_mx)
                        q_f16_mx = q_chunk_mx.astype(mx.float16)
                    else:
                        stage1_chunk_np = self.score_maxsim(
                            q_chunk_np,
                            doc_offsets=offs,
                            use_metal=use_metal,
                            query_bits=qb_opt,
                            query_vector_space=query_vector_space,
                            fastscan=True,
                            fastscan_polish_top_r=max(64, eff_r),
                        )
                        s1_mx = mx.array(stage1_chunk_np, dtype=mx.float32)  # guard: allow-fp32
                        q_f16_mx = mx.array(q_chunk_np.astype(np.float16, copy=False), dtype=mx.float16)

                    rerank_kw: dict[str, Any] = {"top_r": eff_r, "top_k": eff_r}
                    if is_default_rerank:
                        rerank_kw["sort_output"] = False
                    top_d_mx, top_s_mx = rerank_maxsim_fp16_metal(
                        s1_mx,
                        q_f16_mx,
                        rr_mx,
                        offs_mx,
                        **rerank_kw,
                    )
                    mx.eval(top_d_mx, top_s_mx)  # guard: allow-eval
                    c_ids_2d = np.array(top_d_mx, dtype=np.int32)
                    c_sc_2d = np.array(top_s_mx, dtype=np.float32)
                    take = min(eff_k, int(c_ids_2d.shape[1])) if c_ids_2d.ndim == 2 else 0
                    if take > 0:
                        for li in range(cb):
                            c_ids_r = c_ids_2d[li]
                            c_sc_r = c_sc_2d[li]
                            order = np.lexsort((c_ids_r, -c_sc_r))[:take]
                            out_idx[q0 + li, :take] = c_ids_r[order]
                            out_sc[q0 + li, :take] = c_sc_r[order]
                return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

        can_metal_ms_s1 = mx is not None and self.dim <= 2048 and can_metal_ms
        if not can_metal_ms_s1 and self.codec in ("gw1b_fwht", "e8_2b", "l5_r4", "pq4d_c16"):
            stage1_k = eff_r if rr_store is not None else eff_k
            packed = self._get_pq4d_fastscan_blocks() if self.codec == "pq4d_c16" else None
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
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
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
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
        if self.packed_refinement is not None:
            return l2_normalize_f32(self.packed_refinement.reconstruct(vidx))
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
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            scale, bias = self.scale_bias_f16[vidx]
            if bias > 0:
                return np.zeros(self.dim, dtype=np.float32)
            d_rot_hat = C4_ROOTS[unpack_nibbles_u32(self.codes_u32[vidx])].reshape(-1) * scale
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
    rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
    rerank_sidecar: bool = False,
    rid_layout: Literal["explicit", "identity"] = "explicit",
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
    e8_fused_encode: bool = False,
    vector_space: str | None = None,
) -> str:
    """Write a `.vpack v3` (`RFVP0001`, `schemaVersion = "3"`) container.

    The default explicit RID layout supports older readers. The opt-in identity
    layout shares sequential resource IDs with their offsets and needs an identity-aware reader.
    Returns the `sha256:...` digest of the written `.vpack` file.
    When `rerank_sidecar=True` and `include_rerank_fp16=True`, the FP16 rerank vectors are written
    to a sibling `<stem>.rerank.f16` file so the primary `.vpack` remains 15.7x-16.0x compressed.
    """
    if rid_layout not in ("explicit", "identity"):
        raise ValueError(f"Unknown vpack RID layout {rid_layout!r}")
    if rid_layout == "identity" and rids_per_doc is not None:
        raise ValueError("The identity RID layout requires default sequential resource IDs")
    validate_vector_space(vector_space)
    eff_l5_am_arg = validate_l5_r4_alpha_mode(l5_alpha_mode)
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(vectors, CompressedVPackIndex):
        if e8_fused_encode:
            raise ValueError("e8_fused_encode applies when building from vectors")
        cidx = vectors
        if rerank_precision not in (None, "fp16", *PACKED_TYPES):
            raise ValueError(f"Unsupported rerank_precision {rerank_precision!r}")
        built_precision = cidx.packed_refinement.precision if cidx.packed_refinement is not None else "fp16"
        if rerank_precision is not None and rerank_precision != built_precision:
            raise ValueError("rerank_precision disagrees with the built index")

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
            rerank_precision=rerank_precision,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=applied_l5_cm,
            l5_alpha_mode=eff_l5_am_arg,
            fallback_to_e8=False,
            use_metal=use_metal,
            e8_fused_encode=e8_fused_encode,
            vector_space=vector_space,
        )
        eff_vector_space = cidx.vector_space

    n_vecs = cidx.num_vectors
    n_docs = cidx.num_docs
    dim = cidx.dim

    if rids_per_doc is None:
        if n_docs > _MISSING_VIDX:
            raise ValueError("Default document RIDs exceed the v3 uint32 range")
        rid_offsets = np.arange(n_docs + 1, dtype=np.uint32)
        rids_u32 = rid_offsets[:-1]
        max_rid = max(n_docs - 1, 0)
        if n_docs == 0:
            rid_to_vidx = np.array([_MISSING_VIDX], dtype=np.uint32)
        elif cidx.doc_offsets_i32 is None:
            rid_to_vidx = None if rid_layout == "identity" else rids_u32
        else:
            offsets = cidx.doc_offsets_i32
            empty = offsets[1:] == offsets[:-1]
            if rid_layout == "identity" and not np.any(empty):
                # Every primary vector is already the first offset of its document.
                rid_to_vidx = None
            else:
                rid_to_vidx = offsets[:-1].astype(np.uint32)
                rid_to_vidx[empty] = _MISSING_VIDX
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

    sections: dict[str, tuple[memoryview, ...]] = {}

    def add_array(name: str, array: np.ndarray, dtype: Any) -> None:
        # Flatten before casting so empty multidimensional arrays also work.
        buf = np.ascontiguousarray(array, dtype=dtype).reshape(-1)
        sections[name] = (memoryview(buf).cast("B"),)

    add_array("mu_f32", cidx.mu_f32, np.float32)
    add_array("codes_u32", cidx.codes_u32, np.uint32)
    if eff_codec == "gw1b_fwht":
        assert cidx.norms_f16 is not None
        add_array("norms_f16", cidx.norms_f16, np.float16)
    elif eff_codec == "pq4d_c16":
        assert cidx.codebook_f32 is not None
        add_array("codebook_f32", cidx.codebook_f32, np.float32)
        if cidx.scale_bias_f16 is not None:
            add_array("scale_bias_f16", cidx.scale_bias_f16, np.float16)
    else:
        assert cidx.scale_bias_f16 is not None
        add_array("scale_bias_f16", cidx.scale_bias_f16, np.float16)
    if cidx.doc_offsets_i32 is not None:
        add_array("doc_offsets_i32", cidx.doc_offsets_i32, np.int32)

    sidecar_name: str | None = None
    sidecar_sha256: str | None = None
    has_inline_rerank = False
    if include_rerank_fp16 and cidx.rerank_fp16 is not None:
        add_array("rerank_f16", cidx.rerank_fp16, np.float16)
        if rerank_sidecar:
            sidecar_name = f"{target.stem}.rerank.f16"
            sidecar_path = target.parent / sidecar_name
            sc_tmp = _mk_tmp_path(target.parent, f".{sidecar_name}.")
            try:
                with sc_tmp.open("wb") as f:
                    f.writelines(sections.pop("rerank_f16"))
                sidecar_sha256 = _sha256_file(sc_tmp)
                os.replace(sc_tmp, sidecar_path)
            except BaseException:
                sc_tmp.unlink(missing_ok=True)
                raise
        else:
            has_inline_rerank = True

    packed_digest: str | None = None
    packed_store = cidx.packed_refinement
    if packed_store is not None and (include_rerank_fp16 or rerank_precision in PACKED_TYPES):
        parts = packed_store.payload_parts()
        if rerank_sidecar:
            # A content-addressed sibling keeps the previous index readable until replacement.
            sc_tmp = _mk_tmp_path(target.parent, f".{target.name}.")
            try:
                with sc_tmp.open("wb") as f:
                    f.writelines(parts)
                packed_digest = _sha256_file(sc_tmp)
                sidecar_name = f"{target.stem}.{packed_digest[7:]}.{packed_store.suffix}"
                os.replace(sc_tmp, target.parent / sidecar_name)
            finally:
                sc_tmp.unlink(missing_ok=True)
            sidecar_sha256 = packed_digest
        else:
            sections[packed_store.section] = parts
            digest = hashlib.sha256()
            for part in parts:
                digest.update(part)
            packed_digest = "sha256:" + digest.hexdigest()

    add_array("rid_offsets_u32", rid_offsets, np.uint32)
    if rid_layout == "explicit":
        add_array("rids_u32", rids_u32, np.uint32)
    if rid_to_vidx is not None:
        add_array("rid_to_vidx_u32", rid_to_vidx, np.uint32)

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
    if rid_layout == "identity":
        base_header["ridLayout"] = "identity"
    if packed_digest is not None:
        base_header["rerankPrecision"] = packed_store.precision
        base_header[packed_store.digest_key] = packed_digest
    if eff_vector_space is not None:
        base_header["vectorSpace"] = eff_vector_space
    if eff_codec == "l5_r4" and cidx.l5_compand_mode != "none":
        base_header["l5CompandMode"] = cidx.l5_compand_mode

    sec_meta: dict[str, dict[str, int]] = {}
    section_sizes = {name: sum(map(len, parts)) for name, parts in sections.items()}
    header_bytes = b""
    for _ in range(8):
        cand = dict(base_header, sections=sec_meta)
        header_bytes = json.dumps(cand, sort_keys=True, separators=(",", ":")).encode("utf-8")
        cursor = _align64(len(VPACK_MAGIC) + 8 + len(header_bytes))
        new_meta: dict[str, dict[str, int]] = {}
        for name, size in section_sizes.items():
            off = _align64(cursor)
            new_meta[name] = {"offset": off, "nbytes": size}
            cursor = off + size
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
            for name, parts in sections.items():
                pad = sec_meta[name]["offset"] - handle.tell()
                if pad > 0:
                    handle.write(b"\x00" * pad)
                handle.writelines(parts)
        file_digest = _sha256_file(tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return file_digest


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
    packed_view: _vpack_packed10.Packed10 | None = None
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
        if "e8q_c4" in (header.get("codec"), header.get("mode")) and any(
            name in header and header[name] != "e8q_c4" for name in ("codec", "mode")
        ):
            raise ValueError("Inconsistent e8q_c4 codec and mode in vpack header")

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
        if codec == "e8q_c4" and (header.get("multiVector", False) is not False or n_docs != n_vecs):
            raise ValueError("e8q_c4 requires one vector per document")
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
        rid_layout = header.get("ridLayout", "explicit")
        if rid_layout not in ("identity", "explicit"):
            raise ValueError(f"Unknown vpack RID layout {rid_layout!r}")
        has_spans = "doc_offsets_i32" in secs
        dense_identity = rid_layout == "identity" and n_docs > 0 and not has_spans
        if rid_layout == "identity":
            if (
                mapped_count != n_docs
                or max_rid != max(n_docs - 1, 0)
                or header.get("multiVector") is not has_spans
                or (not has_spans and n_docs != n_vecs)
            ):
                raise ValueError("Inconsistent identity RID counts or document layout")
            if "rids_u32" in secs or (dense_identity and "rid_to_vidx_u32" in secs):
                raise ValueError("Identity RID layout declares redundant RID sections")
            off_rids = off_rid_offsets
        else:
            off_rids = _checked_section("rids_u32", mapped_count * 4, align=4)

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
            code_words = dim // (64 if codec == "e8q_c4" else 16)
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
            if codec == "e8q_c4" and (
                secs["codes_u32"]["nbytes"] != n_vecs * code_words * 4
                or secs["scale_bias_f16"]["nbytes"] != n_vecs * 4
                or "norms_f16" in secs
                or "codebook_f32" in secs
            ):
                raise ValueError("e8q_c4 file has incompatible packed codes or metadata")

        off_doc_offs: int | None = None
        if "doc_offsets_i32" in secs:
            if codec == "e8q_c4":
                raise ValueError("e8q_c4 supports dense indexes only")
            off_doc_offs = _checked_section("doc_offsets_i32", (n_docs + 1) * 4, align=4)

        share_spans = (
            rid_layout == "identity" and n_docs > 0 and off_doc_offs is not None
            and "rid_to_vidx_u32" not in secs
        )
        if dense_identity:
            off_rid_to_vidx = off_rid_offsets
        elif share_spans:
            assert off_doc_offs is not None
            off_rid_to_vidx = off_doc_offs
        else:
            off_rid_to_vidx = _checked_section("rid_to_vidx_u32", (max_rid + 1) * 4, align=4)

        off_rerank: int | None = None
        if "rerank_f16" in secs:
            off_rerank = _checked_section("rerank_f16", n_vecs * dim * 2, align=2)

        precision = header.get("rerankPrecision")
        row_type = PACKED_TYPES.get(precision) if isinstance(precision, str) else None
        for declared in PACKED_TYPES.values():
            if declared is not row_type and (declared.section in secs or declared.digest_key in header):
                raise ValueError("Inconsistent vpack packed refinement metadata")
        off_packed = None
        packed_digest = None
        if row_type is not None:
            multi = off_doc_offs is not None
            if (codec != "pq4d_c16" or (multi and precision != "grouped9") or header.get("multiVector") is not multi
                or (not multi and n_docs != n_vecs) or off_rerank is not None or header.get("hasRerankFp16") is not False):
                raise ValueError(f"{precision} refinement requires compatible PQ4D document metadata without FP16 refinement")
            packed_digest = header.get(row_type.digest_key)
            if not isinstance(packed_digest,str) or re.fullmatch(r"sha256:[0-9a-f]{64}",packed_digest) is None:
                raise ValueError(f"Missing or invalid {precision} digest")
            external = header.get("rerankSidecar")
            if (row_type.section in secs) == (external is not None):
                raise ValueError(f"{precision} refinement requires exactly one inline or external payload")
            if external is None:
                size = n_vecs * row_type.bytes_per_row(dim)
                off_packed = _checked_section(row_type.section, size, align=2)
                if secs[row_type.section]["nbytes"] != size:
                    raise ValueError(f"Incorrect {precision} section length")
            elif (not isinstance(external, str) or Path(external).name != external
                  or not external.endswith("." + packed_digest[7:] + "." + row_type.suffix)
                  or header.get("rerankSidecarSha256") != packed_digest):
                raise ValueError(f"Invalid {precision} sidecar identity")
        elif precision is not None:
            raise ValueError("Unknown vpack rerank precision")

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
        if rid_layout == "identity":
            # With endpoints 0 and N, N strictly increasing steps must each equal one.
            if np.any(rid_offsets_u32[1:] <= rid_offsets_u32[:-1]):
                raise ValueError("Identity RID offsets must equal the document ordinals")
            if n_docs == 0 and rid_to_vidx_u32[0] != _MISSING_VIDX:
                raise ValueError("Invalid empty identity RID mapping")
        elif n_docs > 0 and bool(np.any(rid_offsets_u32[1:] < rid_offsets_u32[:-1])):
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

        if share_spans:
            assert doc_offs_view is not None
            if np.any(doc_offs_view[1:] == doc_offs_view[:-1]):
                raise ValueError("Empty documents require an explicit identity RID reverse map")
        elif rid_layout == "identity" and doc_offs_view is not None:
            for start in range(0, n_docs, 65536):
                stop = min(start + 65536, n_docs)
                first = doc_offs_view[start:stop].astype(np.uint32)
                first[doc_offs_view[start + 1:stop + 1] == first] = _MISSING_VIDX
                if not np.array_equal(rid_to_vidx_u32[start:stop], first):
                    raise ValueError("Identity RID reverse map disagrees with document spans")

        sidecar_name = header.get("rerankSidecar")
        if row_type is not None:
            if off_packed is not None:
                packed_view = _vpack_packed10.load_buffer(mm, off_packed, n_vecs, dim, packed_digest, row_type)
            elif load_rerank_sidecar:
                packed_view, rerank_file, rerank_mm = _vpack_packed10.open_external(
                    resolved.parent / sidecar_name, n_vecs, dim, packed_digest, row_type)
        elif off_rerank is not None:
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
            rerank_packed10=packed_view if precision == "packed10" else None,
            rerank_grouped9=packed_view if precision == "grouped9" else None,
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
        packed_view = None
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
