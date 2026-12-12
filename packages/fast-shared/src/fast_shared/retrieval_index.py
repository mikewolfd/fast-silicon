"""Compact MRL/INT8/Binary retrieval index and multi-vector MaxSim document scoring.

Implements the empirically validated retrieval winners across `fast-silicon` encoders:
  1. Universal lossless full-dim symmetric `INT8` (`int8` + `fp16` scale = `4.0x` compression,
     `|delta nDCG@10| <= 0.0007` across `FastBgeSmall` `384d`, `FastEmbeddingGemma2` `768d`,
     and `FastPplx` `1024d`).
  2. Model-aware `MRL` truncation (`512d int8` = `6.0x` compression, `+0.38 pp` `LegalBench-RAG`
     on MRL-trained `FastEmbeddingGemma2`, while protecting non-MRL `FastPplx` & `FastBgeSmall`
     from premature dimension truncation).
  3. Two-stage `1-bit` packed binary Hamming pre-filter + exact `INT8` dot-product rerank via
     cross-platform C++17 SIMD kernels (`neon` `vdotq_s32`/`vcntq_u8`, `avx512` VNNI+VPOPCNTDQ,
     `avx2`, `portable_cpp` multi-core scalar) with pure-NumPy fallback.
  4. Fused C++ multi-vector `MaxSim` / `Hybrid` / `Top-2` / `Mean` document scoring over
     `[doc_offsets[d]:doc_offsets[d+1]]`, lifting `32K` `LongEmbed` passkey `nDCG@10` from
     `0.047 -> 1.000` (`0.7510 -> 0.9923` combined).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import contextlib
from functools import lru_cache
import inspect
import json
import mmap
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import numpy as np

from . import cpu_kernels as _cpu_kernels
from ._vpack_common import VALID_VPACK_V3_CODECS as VALID_COMPRESSED_CODECS, VPackV3Codec as CompressedCodec
from .cpu_kernels import (
    NF4_DEFAULT_RHT_SEED,
    CpuBackendMode,
    get_cpu_retrieval_lib,
    rerank_dense_fp16_candidates_fast,
    resolve_cpu_backend,
    rht_transform_cpu,
)
from .embeddings import truncate_and_normalize
from .potas import (
    VALID_DEDUP_POLICIES,
    DedupPolicy,
    MergedTopKResult,
    MultiMergedTopKResult,
    PoTASCalibrator,
    PoTASConfig,
    TailCalibrationParams,
    _merge_calibrated_lists,
    _sanitize_sorted_candidates,
    fit_potas_tail_calibration,
    potas_align_and_merge,
    potas_align_and_merge_multi,
)

IndexMode = Literal[
    "auto", "int8", "mrl_int8", "binary_int8", "nf4_vqtbl", "binary_nf4", "fp16", "fp32"
]
WindowAgg = Literal["maxsim", "hybrid", "top2_mean", "mean"]

VALID_INDEX_MODES: frozenset[str] = frozenset(
    {"auto", "int8", "mrl_int8", "binary_int8", "nf4_vqtbl", "binary_nf4", "fp16", "fp32"}
)
NF4_LUT_I8: np.ndarray = np.array(
    [-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127],
    dtype=np.int8,
)
NF4_MIDPOINTS_I8: np.ndarray = np.array(
    [-111.5, -85.5, -66.5, -51.0, -37.5, -24.5, -12.0, 0.0, 12.0, 24.5, 37.5, 51.0, 66.5, 85.5, 111.5],
    dtype=np.float32,
)
NF4_GAUSS_SCALE: float = 46.47600
EMB2_Q512_QR_VECTOR_SPACE: str = "emb2_q512_qr_v1"
VALID_VECTOR_SPACES: frozenset[str] = frozenset({EMB2_Q512_QR_VECTOR_SPACE})
VectorSpace = Literal["emb2_q512_qr_v1"]
_VECTOR_SPACE_EXPECTED_DIM: dict[str, int] = {
    EMB2_Q512_QR_VECTOR_SPACE: 512,
}
L5EncoderMode = Literal["B2_4x2", "B2_1x1"]
L5_R4_DEFAULT_COMPAND_MODE: Literal["none", "dg_55_75", "dg_65_75"] = "dg_55_75"
_SMALL_CORPUS_BYPASS_MAX_VECS: int = 8192
_MAXSIM_ALL_SIMS_CAP_BYTES: int = 64 * 1024 * 1024  # 64 MiB hard cap (fs-pr2h H3 / fs-ux5e)
VALID_WINDOW_AGGS: frozenset[str] = frozenset({"maxsim", "hybrid", "top2_mean", "mean"})
_AGG_MODE_TO_ID: dict[str, int] = {
    "maxsim": 0,
    "hybrid": 1,
    "top2_mean": 2,
    "mean": 3,
}

_POPCOUNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_BINARY_POPCOUNT_CHUNK_ROWS: int = 32_768
_COMPACT_MMAP_MAGIC: bytes = b"FSCRMM01"
_COMPACT_MMAP_SCHEMA_VERSION: str = "1"
_COMPACT_MMAP_ALIGN: int = 64


def _align64(offset: int) -> int:
    rem = offset % 64
    return offset if rem == 0 else offset + (64 - rem)


def _write_aligned_shard(
    out_dir: Path,
    magic: bytes,
    arrays: list[tuple[str, np.ndarray | None]],
    *,
    filename: str = "index.bin",
) -> tuple[dict[str, dict[str, Any]], int]:
    """Atomically write contiguous array sections with 64-byte alignment."""
    sections: dict[str, dict[str, Any]] = {}
    fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(magic.ljust(64, b"\x00"))
            cursor = fh.tell()
            for name, arr in arrays:
                if arr is None:
                    continue
                contig = np.ascontiguousarray(arr)
                offset = _align64(cursor)
                fh.write(bytes(offset - cursor))
                fh.write(contig)
                sections[name] = {
                    "offset": offset,
                    "nbytes": contig.nbytes,
                    "dtype": contig.dtype.str,
                    "shape": list(contig.shape),
                }
                cursor = offset + contig.nbytes
                # Release a strided section's copy before converting the next one.
                del contig
            total_bytes = _align64(cursor)
            fh.write(bytes(total_bytes - cursor))
        os.replace(tmp_name, out_dir / filename)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return sections, total_bytes


def _exact_topk_row(
    row: np.ndarray,
    doc_ids: np.ndarray,
    eff_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to `eff_k` non-NaN hits sorted by descending score then ascending doc ID.

    Matches C++ `FlatTopK::push` NaN-skipping and deterministic smallest-doc-ID tie-breaking.
    `doc_ids` must be sorted in strictly ascending order.
    """
    n = int(row.size)
    if eff_k <= 0 or n == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    if bool(np.isnan(row).any()):
        finite_mask = ~np.isnan(row)
        row = row[finite_mask]
        doc_ids = doc_ids[finite_mask]
        n = int(row.size)
        if n == 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    take = min(int(eff_k), n)
    if take < n:
        thresh = np.partition(row, n - take)[n - take]
        gt_pos = np.flatnonzero(row > thresh)
        eq_pos = np.flatnonzero(row == thresh)
        need_eq = take - int(gt_pos.size)
        sel_pos = np.concatenate((gt_pos, eq_pos[:need_eq])) if need_eq > 0 else gt_pos[:take]
        sub_ids = doc_ids[sel_pos].astype(np.int32, copy=False)
        sub_vals = row[sel_pos].astype(np.float32, copy=False)
    else:
        sub_ids = doc_ids.astype(np.int32, copy=False)
        sub_vals = row.astype(np.float32, copy=False)

    order = np.lexsort((sub_ids, -sub_vals))
    return sub_ids[order], sub_vals[order]


@lru_cache(maxsize=128)
def _fn_accepts_kwarg_cached(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters


def _fn_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Feature-detect optional keyword arguments on sibling kernel wrappers via cached `inspect.signature`."""
    if fn is None:
        return False
    target = getattr(fn, "__func__", fn)
    try:
        return _fn_accepts_kwarg_cached(target, kwarg)
    except TypeError:
        try:
            return kwarg in inspect.signature(target).parameters
        except (TypeError, ValueError):
            return False


def _safe_madvise(
    mm: mmap.mmap,
    advice_names: Sequence[str] = ("MADV_SEQUENTIAL", "MADV_WILLNEED"),
) -> None:
    """Apply POSIX `madvise` hints safely across Linux/macOS/containers (never raises)."""
    madvise_fn = getattr(mm, "madvise", None)
    if not callable(madvise_fn):
        return
    for name in advice_names:
        flag = getattr(mmap, name, None)
        if flag is None:
            continue
        try:
            madvise_fn(flag)
        except (OSError, ValueError):
            pass


def pack_allow_bitset(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | Iterable[int] | np.ndarray,
    n_docs: int,
) -> np.ndarray:
    """Pack integer doc IDs or a boolean `allow_mask` of length `n_docs` into `uint64[(n_docs + 63) // 64]`.

    Bit `(doc_id % 64)` of word `(doc_id // 64)` is `1` iff `doc_id` is allowed.
    Integer IDs outside `[0, n_docs)` are ignored; duplicates are idempotent.
    """
    words, _ = _pack_allow_filter(allow_ids, n_docs, include_ids=False)
    assert words is not None
    return words


def _pack_allow_filter(
    allow_ids: Iterable[int] | np.ndarray,
    n_docs: int,
    *,
    include_ids: bool,
    skip_sparse_words: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pack membership and optionally enumerate it from the same validated input."""
    if isinstance(n_docs, (bool, np.bool_)) or not isinstance(n_docs, (int, np.integer)) or int(n_docs) < 0:
        raise ValueError(f"n_docs must be a non-negative integer, got {n_docs!r}")
    n = int(n_docs)
    n_words = (n + 63) // 64
    if n == 0:
        ids = np.empty(0, dtype=np.int32) if include_ids else None
        return np.empty(0, dtype=np.uint64), ids

    if isinstance(allow_ids, np.ndarray):
        arr = allow_ids
    elif isinstance(allow_ids, Sequence) and not isinstance(allow_ids, (str, bytes, bytearray)):
        arr = np.asarray(allow_ids)
    elif isinstance(allow_ids, Iterable) and not isinstance(allow_ids, (str, bytes, bytearray)):
        arr = np.asarray(list(allow_ids))
    else:
        raise TypeError(
            f"allow_ids must be an iterable of integer doc IDs or boolean ndarray, got {type(allow_ids).__name__}"
        )

    if arr.dtype == np.bool_:
        if arr.ndim != 1 or int(arr.shape[0]) != n:
            raise ValueError(
                f"Boolean allow_mask must be 1D of length n_docs={n}, got shape {arr.shape}"
            )
        mask = arr
    else:
        if arr.ndim > 1:
            raise ValueError(f"allow_ids must be 1D, got shape {arr.shape}")
        if arr.size == 0:
            ids = np.empty(0, dtype=np.int32) if include_ids else None
            words = None if skip_sparse_words else np.zeros(n_words, dtype=np.uint64)
            return words, ids
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"allow_ids must contain integers or booleans, got dtype={arr.dtype}")
        valid = arr[(arr >= 0) & (arr < n)].astype(np.int64, copy=False)
        if valid.size * 16 < n:
            ids = np.unique(valid).astype(np.int32) if include_ids else None
            if skip_sparse_words:
                return None, ids
            words = np.zeros(n_words, dtype=np.uint64)
            if valid.size:
                bits = np.uint64(1) << (valid & 63).astype(np.uint64)
                np.bitwise_or.at(words, valid >> 6, bits)
            return words, ids
        mask = np.zeros(n, dtype=np.bool_)
        mask[valid] = True

    packed = np.packbits(mask, bitorder="little")
    tail_bytes = (-packed.size) % 8
    if tail_bytes:
        packed = np.pad(packed, (0, tail_bytes))
    words = packed.view("<u8").astype(np.uint64, copy=False)
    ids = np.flatnonzero(mask).astype(np.int32) if include_ids else None
    return words, ids


def _resolve_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    n_docs: int,
    *,
    skip_sparse_words: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return sorted IDs and packed words. ID-driven scans can omit sparse words."""
    if allow_mask is not None:
        if allow_ids is not None:
            raise ValueError("Specify at most one of allow_ids or allow_mask, not both")
        mask = np.asarray(allow_mask)
        if mask.dtype != np.bool_ or mask.ndim != 1 or mask.size != n_docs:
            raise ValueError(
                f"allow_mask must be a 1D bool array of length {n_docs}, "
                f"got shape={mask.shape}, dtype={mask.dtype}"
            )
        return _pack_allow_filter(mask, n_docs, include_ids=True)
    if allow_ids is None:
        return None, None
    if isinstance(allow_ids, np.ndarray) and allow_ids.dtype == np.bool_:
        if allow_ids.ndim != 1 or allow_ids.size != n_docs:
            raise ValueError(f"Boolean allow_ids must be 1D of length {n_docs}, got shape {allow_ids.shape}")
    return _pack_allow_filter(allow_ids, n_docs, include_ids=True, skip_sparse_words=skip_sparse_words)


def validate_vector_space(
    vector_space: str | None,
    *,
    dim: int | None = None,
) -> str | None:
    """Validate an optional `.vpack v3` / retrieval index vector space tag (fail-closed)."""
    if vector_space is None:
        return None
    if isinstance(vector_space, (bool, np.bool_)) or not isinstance(vector_space, str):
        raise ValueError(f"vector_space must be a non-empty string or None, got {vector_space!r}")
    if not vector_space or not vector_space.strip() or vector_space != vector_space.strip():
        raise ValueError(
            f"vector_space must be a non-empty string without surrounding whitespace, got {vector_space!r}"
        )
    if vector_space not in VALID_VECTOR_SPACES:
        raise ValueError(
            f"Unsupported vector_space {vector_space!r}; expected None or one of {sorted(VALID_VECTOR_SPACES)}"
        )
    if dim is not None:
        exp_dim = _VECTOR_SPACE_EXPECTED_DIM.get(vector_space)
        if exp_dim is not None and int(dim) != exp_dim:
            raise ValueError(
                f"vector_space={vector_space!r} requires dim={exp_dim}, got dim={int(dim)}"
            )
    return vector_space


def validate_vector_space_match(
    index_vector_space: str | None,
    query_vector_space: str | None,
    *,
    context: str = "index",
) -> None:
    """Fail closed whenever index and query vector spaces disagree (prevents silent recall collapse)."""
    idx_vs = validate_vector_space(index_vector_space)
    qry_vs = validate_vector_space(query_vector_space)
    if idx_vs != qry_vs:
        raise ValueError(
            f"Vector space mismatch in {context}: index vector_space={idx_vs!r} != "
            f"query_vector_space={qry_vs!r}. Project queries into the index's vector space "
            f"to prevent silent similarity collapse."
        )


def quantize_int8_symmetric(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize 2D embeddings `[N, D]` to L2-normalized symmetric `int8` + per-row `float16` scale."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")
    if arr.dtype == np.int8:
        q = np.ascontiguousarray(arr, dtype=np.int8)
        scales = np.full((q.shape[0],), np.float16(1.0 / 127.0), dtype=np.float16)
        return q, scales
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.shape[0] == 0:
        return np.empty(f32.shape, dtype=np.int8), np.empty((0,), dtype=np.float16)
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    normed = np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0))
    absmax = np.max(np.abs(normed), axis=-1)
    raw_scale = np.where(absmax > 1e-12, absmax / np.float32(127.0), np.float32(1.0 / 127.0))
    scales_f16 = np.ascontiguousarray(raw_scale.astype(np.float16), dtype=np.float16)
    eff_scale = np.where(
        scales_f16.astype(np.float32) > 1e-12,
        scales_f16.astype(np.float32),
        np.float32(1.0 / 127.0),
    )
    q_i8 = np.clip(np.rint(normed / eff_scale[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q_i8, dtype=np.int8), scales_f16


def dequantize_int8_symmetric(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize symmetric `int8` codes `[N, D]` + `float16` scales `[N]` back to `float32`."""
    c = np.asarray(codes, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    return np.ascontiguousarray(c * s, dtype=np.float32)


def _quantize_nf4_impl(
    vecs: np.ndarray,
    *,
    use_rht: bool = True,
    rht_seed: int = NF4_DEFAULT_RHT_SEED,
    binary_bits: int | None = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    n, dim = int(f32.shape[0]), int(f32.shape[1])
    n_bytes = (dim + 1) // 2
    if binary_bits is not None:
        if binary_bits <= 0 or binary_bits > dim:
            raise ValueError(f"binary_bits must be in [1, {dim}], got {binary_bits}")
        bin_bytes = (binary_bits + 7) // 8
    else:
        bin_bytes = 0
    if n == 0:
        empty_c = np.empty((0, n_bytes), dtype=np.uint8)
        empty_s = np.empty((0,), dtype=np.float16)
        empty_b = np.empty((0, bin_bytes), dtype=np.uint8) if binary_bits is not None else None
        return empty_c, empty_s, empty_b

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        codes = np.empty((n, n_bytes), dtype=np.uint8)
        scales_u16 = np.empty((n,), dtype=np.uint16)
        bin_u8 = np.empty((n, bin_bytes), dtype=np.uint8) if binary_bits is not None else None
        lib.fast_cpu_nf4_quantize(
            f32.ctypes.data,
            int(n),
            int(dim),
            1 if use_rht else 0,
            int(rht_seed) & 0xFFFFFFFFFFFFFFFF,
            int(max_threads),
            codes.ctypes.data,
            scales_u16.ctypes.data,
            int(bin_u8.ctypes.data) if bin_u8 is not None else 0,
            int(binary_bits) if binary_bits is not None else 0,
        )
        return codes, scales_u16.view(np.float16), bin_u8

    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    zero_mask = norms[:, 0] <= 1e-12
    normed = np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0))
    rot = (
        rht_transform_cpu(
            normed,
            seed=rht_seed,
            inverse=False,
            use_neon=False,
            cpu_backend="numpy",
            max_threads=max_threads,
        )
        if use_rht
        else normed
    )
    mul = np.float32(NF4_GAUSS_SCALE / np.sqrt(1.0 / float(max(1, dim))))
    idx = np.searchsorted(NF4_MIDPOINTS_I8, rot * mul, side="right").astype(np.uint8)
    idx = np.clip(idx, 0, 15).astype(np.uint8)
    lut_f64 = NF4_LUT_I8.astype(np.float64)[idx]
    rot_f64 = rot.astype(np.float64)
    dot_xv = np.sum(rot_f64 * lut_f64, axis=-1)
    v_n2 = np.sum(lut_f64 * lut_f64, axis=-1)
    s_opt = np.where((~zero_mask) & (v_n2 > 1e-12), dot_xv / np.maximum(v_n2, 1e-12), 0.0)
    s_opt = np.clip(s_opt, 0.0, 65504.0).astype(np.float16)
    idx[zero_mask] = 0
    if dim % 2 == 1:
        idx_pad = np.pad(idx, ((0, 0), (0, 1)), mode="constant", constant_values=0)
    else:
        idx_pad = idx
    codes = np.ascontiguousarray(
        (idx_pad[:, 0::2] & np.uint8(0x0F)) | ((idx_pad[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)),
        dtype=np.uint8,
    )
    bin_u8 = pack_binary_bits(rot, bits=binary_bits) if binary_bits is not None else None
    if bin_u8 is not None and np.any(zero_mask):
        bin_u8[zero_mask] = 0
    return codes, np.ascontiguousarray(s_opt, dtype=np.float16), bin_u8


def quantize_nf4(
    vecs: np.ndarray,
    *,
    use_rht: bool = True,
    rht_seed: int = NF4_DEFAULT_RHT_SEED,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[N, D]` embeddings to 4-bit Gaussian Lloyd-Max NF4 (`[N, ceil(D/2)] uint8`, `[N] fp16`)."""
    codes, scales, _ = _quantize_nf4_impl(
        vecs,
        use_rht=use_rht,
        rht_seed=rht_seed,
        binary_bits=None,
        use_neon=use_neon,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
    )
    return codes, scales


def dequantize_nf4(
    codes_nf4: np.ndarray,
    scales: np.ndarray,
    dim: int,
    *,
    use_rht: bool = True,
    rht_seed: int = NF4_DEFAULT_RHT_SEED,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Dequantize packed 4-bit NF4 `[N, ceil(D/2)] uint8` + `[N] fp16` scales back to `[N, D] float32`."""
    c = np.ascontiguousarray(codes_nf4, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    if c.ndim != 2:
        raise ValueError(f"codes_nf4 must be 2D, got shape {c.shape}")
    if c.shape[0] == 0:
        return np.empty((0, int(dim)), dtype=np.float32)
    lo = NF4_LUT_I8[c & np.uint8(0x0F)]
    hi = NF4_LUT_I8[c >> np.uint8(4)]
    unpacked = np.empty((c.shape[0], c.shape[1] * 2), dtype=np.int8)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi
    rec = np.ascontiguousarray(unpacked[:, : int(dim)].astype(np.float32) * s, dtype=np.float32)
    if use_rht:
        return rht_transform_cpu(
            rec,
            seed=rht_seed,
            inverse=True,
            use_neon=use_neon,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
    return rec


def pack_binary_bits(vecs: np.ndarray, bits: int | None = None) -> np.ndarray:
    """Pack sign bits (`x > 0`) of `[N, D]` embeddings into `[N, ceil(bits / 8)]` `uint8` bytes."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if bits is not None:
        if bits <= 0 or bits > arr.shape[1]:
            raise ValueError(f"bits must be in [1, {arr.shape[1]}], got {bits}")
        arr = arr[:, :bits]
    if arr.shape[0] == 0:
        n_bytes = (arr.shape[1] + 7) // 8
        return np.empty((0, n_bytes), dtype=np.uint8)
    return np.ascontiguousarray(np.packbits(arr > 0, axis=-1), dtype=np.uint8)


def _int8_dot_scores(
    q_i8: np.ndarray,
    q_sc: np.ndarray,
    d_i8: np.ndarray,
    d_sc: np.ndarray,
    *,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    q_n, dim = q_i8.shape
    d_n = d_i8.shape[0]
    if q_n == 0 or d_n == 0:
        return np.empty((q_n, d_n), dtype=np.float32)
    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
        dc = np.ascontiguousarray(d_i8, dtype=np.int8)
        ds_u16 = np.ascontiguousarray(d_sc, dtype=np.float16).view(np.uint16)
        out = np.empty((q_n, d_n), dtype=np.float32)
        lib.fast_cpu_int8_scores(
            qc.ctypes.data,
            qs_u16.ctypes.data,
            dc.ctypes.data,
            ds_u16.ctypes.data,
            int(q_n),
            int(d_n),
            int(dim),
            int(max_threads),
            out.ctypes.data,
        )
        return out
    q_f32 = dequantize_int8_symmetric(q_i8, q_sc)
    d_f32 = dequantize_int8_symmetric(d_i8, d_sc)
    return np.ascontiguousarray(q_f32 @ d_f32.T, dtype=np.float32)


def _binary_topr_rerank_int8(
    q_bits: np.ndarray,
    q_i8: np.ndarray,
    q_sc: np.ndarray,
    d_bits: np.ndarray,
    d_i8: np.ndarray,
    d_sc: np.ndarray,
    *,
    top_r: int,
    top_k: int,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    q_n = q_i8.shape[0]
    d_n, dim = d_i8.shape
    if q_n == 0 or top_k <= 0:
        return np.empty((q_n, max(0, top_k)), dtype=np.int32), np.empty((q_n, max(0, top_k)), dtype=np.float32)
    if d_n == 0:
        return np.full((q_n, top_k), -1, dtype=np.int32), np.full((q_n, top_k), -1e30, dtype=np.float32)

    eff_r = min(max(top_k, int(top_r)), d_n)
    eff_k = min(int(top_k), eff_r)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
        db = np.ascontiguousarray(d_bits, dtype=np.uint8)
        dc = np.ascontiguousarray(d_i8, dtype=np.int8)
        ds_u16 = np.ascontiguousarray(d_sc, dtype=np.float16).view(np.uint16)
        out_idx = np.empty((q_n, top_k), dtype=np.int32)
        out_sc = np.empty((q_n, top_k), dtype=np.float32)
        lib.fast_cpu_binary_topr_rerank_int8(
            qb.ctypes.data,
            qc.ctypes.data,
            qs_u16.ctypes.data,
            db.ctypes.data,
            dc.ctypes.data,
            ds_u16.ctypes.data,
            int(q_n),
            int(d_n),
            int(qb.shape[1]),
            int(dim),
            int(eff_r),
            int(top_k),
            int(max_threads),
            out_idx.ctypes.data,
            out_sc.ctypes.data,
        )
        return out_idx, out_sc

    out_idx = np.full((q_n, top_k), -1, dtype=np.int32)
    out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
    doc_arange = np.arange(d_n, dtype=np.uint64)
    bitwise_count = getattr(np, "bitwise_count", None)
    chunk_rows = max(1, int(_BINARY_POPCOUNT_CHUNK_ROWS))
    dists = np.empty(d_n, dtype=np.uint32)
    for qi in range(q_n):
        qb_row = q_bits[qi : qi + 1]
        for start in range(0, d_n, chunk_rows):
            end = min(start + chunk_rows, d_n)
            xor_bytes = np.bitwise_xor(d_bits[start:end], qb_row)
            if bitwise_count is not None:
                dists[start:end] = bitwise_count(xor_bytes).sum(axis=1, dtype=np.uint32)
            else:
                dists[start:end] = _POPCOUNT_LUT[xor_bytes].sum(axis=1, dtype=np.uint32)
        packed = (dists.astype(np.uint64) << np.uint64(32)) | doc_arange
        if eff_r < d_n:
            cand_pos = np.argpartition(packed, eff_r - 1)[:eff_r]
        else:
            cand_pos = np.arange(d_n, dtype=np.int64)
        cand_ids = (packed[cand_pos] & np.uint64(0xFFFFFFFF)).astype(np.int32)
        dots = (d_i8[cand_ids].astype(np.int32) @ q_i8[qi].astype(np.int32)).astype(np.float32)
        sc = dots * (float(q_sc[qi]) * d_sc[cand_ids].astype(np.float32))
        order = np.lexsort((cand_ids, -sc))[:eff_k]
        out_idx[qi, :eff_k] = cand_ids[order]
        out_sc[qi, :eff_k] = sc[order]
    return out_idx, out_sc


def _nf4_dot_scores(
    q_i8: np.ndarray,
    q_sc: np.ndarray,
    d_nf4: np.ndarray,
    d_sc: np.ndarray,
    dim: int,
    *,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    q_n = int(q_i8.shape[0])
    d_n = int(d_nf4.shape[0])
    if q_n == 0 or d_n == 0:
        return np.empty((q_n, d_n), dtype=np.float32)
    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
        dc = np.ascontiguousarray(d_nf4, dtype=np.uint8)
        ds_u16 = np.ascontiguousarray(d_sc, dtype=np.float16).view(np.uint16)
        out = np.empty((q_n, d_n), dtype=np.float32)
        lib.fast_cpu_nf4_scores(
            qc.ctypes.data,
            qs_u16.ctypes.data,
            dc.ctypes.data,
            ds_u16.ctypes.data,
            int(q_n),
            int(d_n),
            int(dim),
            int(max_threads),
            out.ctypes.data,
        )
        return out
    q_f32 = dequantize_int8_symmetric(q_i8, q_sc)
    d_f32 = dequantize_nf4(d_nf4, d_sc, dim, use_rht=False)
    return np.ascontiguousarray(q_f32 @ d_f32.T, dtype=np.float32)


def _binary_topr_rerank_nf4(
    q_bits: np.ndarray,
    q_i8: np.ndarray,
    q_sc: np.ndarray,
    d_bits: np.ndarray,
    d_nf4: np.ndarray,
    d_sc: np.ndarray,
    dim: int,
    *,
    top_r: int,
    top_k: int,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    q_n = int(q_i8.shape[0])
    d_n = int(d_nf4.shape[0])
    if q_n == 0 or top_k <= 0:
        return np.empty((q_n, max(0, top_k)), dtype=np.int32), np.empty((q_n, max(0, top_k)), dtype=np.float32)
    if d_n == 0:
        return np.full((q_n, top_k), -1, dtype=np.int32), np.full((q_n, top_k), -1e30, dtype=np.float32)

    eff_r = min(max(top_k, int(top_r)), d_n)
    eff_k = min(int(top_k), eff_r)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
        db = np.ascontiguousarray(d_bits, dtype=np.uint8)
        dc = np.ascontiguousarray(d_nf4, dtype=np.uint8)
        ds_u16 = np.ascontiguousarray(d_sc, dtype=np.float16).view(np.uint16)
        out_idx = np.empty((q_n, top_k), dtype=np.int32)
        out_sc = np.empty((q_n, top_k), dtype=np.float32)
        lib.fast_cpu_binary_topr_rerank_nf4(
            qb.ctypes.data,
            qc.ctypes.data,
            qs_u16.ctypes.data,
            db.ctypes.data,
            dc.ctypes.data,
            ds_u16.ctypes.data,
            int(q_n),
            int(d_n),
            int(qb.shape[1]),
            int(dim),
            int(eff_r),
            int(top_k),
            int(max_threads),
            out_idx.ctypes.data,
            out_sc.ctypes.data,
        )
        return out_idx, out_sc

    out_idx = np.full((q_n, top_k), -1, dtype=np.int32)
    out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
    doc_arange = np.arange(d_n, dtype=np.uint64)
    bitwise_count = getattr(np, "bitwise_count", None)
    chunk_rows = max(1, int(_BINARY_POPCOUNT_CHUNK_ROWS))
    dists = np.empty(d_n, dtype=np.uint32)
    for qi in range(q_n):
        qb_row = q_bits[qi : qi + 1]
        for start in range(0, d_n, chunk_rows):
            end = min(start + chunk_rows, d_n)
            xor_bytes = np.bitwise_xor(d_bits[start:end], qb_row)
            if bitwise_count is not None:
                dists[start:end] = bitwise_count(xor_bytes).sum(axis=1, dtype=np.uint32)
            else:
                dists[start:end] = _POPCOUNT_LUT[xor_bytes].sum(axis=1, dtype=np.uint32)
        packed = (dists.astype(np.uint64) << np.uint64(32)) | doc_arange
        if eff_r < d_n:
            cand_pos = np.argpartition(packed, eff_r - 1)[:eff_r]
        else:
            cand_pos = np.arange(d_n, dtype=np.int64)
        cand_ids = (packed[cand_pos] & np.uint64(0xFFFFFFFF)).astype(np.int32)
        cand_f32 = dequantize_nf4(d_nf4[cand_ids], d_sc[cand_ids], dim, use_rht=False)
        q_f32 = dequantize_int8_symmetric(q_i8[qi : qi + 1], q_sc[qi : qi + 1])[0]
        sc = (cand_f32 @ q_f32).astype(np.float32)
        order = np.lexsort((cand_ids, -sc))[:eff_k]
        out_idx[qi, :eff_k] = cand_ids[order]
        out_sc[qi, :eff_k] = sc[order]
    return out_idx, out_sc


def score_document_windows(
    window_scores: np.ndarray,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...],
    *,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
) -> np.ndarray:
    """Aggregate `[Q, W]` window similarity scores into `[Q, N_docs]` using ragged `doc_offsets`."""
    if agg not in VALID_WINDOW_AGGS:
        raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")
    ws = np.asarray(window_scores, dtype=np.float32)
    was_1d = ws.ndim == 1
    if was_1d:
        ws = ws[None, :]
    offsets = np.asarray(doc_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 1:
        raise ValueError("doc_offsets must be a 1D cumulative offset array of length N_docs + 1")
    n_docs = int(offsets.size) - 1
    q_n = int(ws.shape[0])
    if n_docs <= 0 or q_n == 0:
        res = np.empty((q_n, max(0, n_docs)), dtype=np.float32)
        return res[0] if was_1d else res
    if int(offsets[0]) != 0 or int(offsets[-1]) != int(ws.shape[1]) or np.any(np.diff(offsets) < 0):
        raise ValueError(
            f"doc_offsets must start at 0, be non-decreasing, and end at W={ws.shape[1]} "
            f"(got start={offsets[0]}, end={offsets[-1]})"
        )

    counts = np.diff(offsets)
    non_empty = counts > 0
    if np.all(non_empty) and agg in ("maxsim", "mean", "hybrid"):
        starts = offsets[:-1]
        max_s = np.maximum.reduceat(ws, starts, axis=1)
        if agg == "maxsim":
            return max_s[0] if was_1d else max_s
        mean_s = np.add.reduceat(ws, starts, axis=1) / counts.astype(np.float32)[None, :]
        if agg == "mean":
            return mean_s[0] if was_1d else mean_s
        alpha = float(hybrid_alpha)
        hyb = alpha * max_s + (1.0 - alpha) * mean_s
        return hyb[0] if was_1d else hyb

    out = np.full((q_n, n_docs), -1e30, dtype=np.float32)
    alpha = float(hybrid_alpha)
    for d_idx in range(n_docs):
        w0 = int(offsets[d_idx])
        w1 = int(offsets[d_idx + 1])
        if w1 <= w0:
            continue
        sl = ws[:, w0:w1]
        if agg == "maxsim":
            out[:, d_idx] = np.max(sl, axis=1)
        elif agg == "mean":
            out[:, d_idx] = np.mean(sl, axis=1)
        elif agg == "hybrid":
            out[:, d_idx] = alpha * np.max(sl, axis=1) + (1.0 - alpha) * np.mean(sl, axis=1)
        else:
            if (w1 - w0) == 1:
                out[:, d_idx] = sl[:, 0]
            else:
                part = np.partition(sl, (w1 - w0) - 2, axis=1)[:, -2:]
                out[:, d_idx] = 0.5 * (part[:, 0] + part[:, 1])
    return out[0] if was_1d else out


def resolve_index_spec(
    *,
    raw_dim: int,
    mode: IndexMode = "auto",
    is_mrl_trained: bool = False,
    mrl_dim: int | None = None,
    prefer_binary: bool = False,
) -> tuple[str, int]:
    """Resolve `(resolved_mode, effective_dim)` honoring whether the encoder is MRL-trained."""
    if mode not in VALID_INDEX_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_INDEX_MODES)}, got {mode!r}")
    if raw_dim <= 0:
        raise ValueError(f"raw_dim must be positive, got {raw_dim}")

    if mode == "auto":
        if is_mrl_trained and raw_dim > 512:
            eff_dim = min(int(mrl_dim or 512), raw_dim)
            eff_mode = "binary_int8" if prefer_binary else "mrl_int8"
            return eff_mode, eff_dim
        eff_dim = min(int(mrl_dim), raw_dim) if mrl_dim is not None else raw_dim
        eff_mode = "binary_int8" if prefer_binary else ("mrl_int8" if eff_dim < raw_dim else "int8")
        return eff_mode, eff_dim

    if mode == "mrl_int8":
        target = int(mrl_dim) if mrl_dim is not None else min(512, raw_dim)
        if target <= 0 or target > raw_dim:
            raise ValueError(f"mrl_dim must be in [1, {raw_dim}], got {target}")
        return "mrl_int8", target

    if mode in ("binary_int8", "binary_nf4"):
        default_d = min(512, raw_dim) if (is_mrl_trained and raw_dim > 512) else raw_dim
        target = int(mrl_dim) if mrl_dim is not None else default_d
        if target <= 0 or target > raw_dim:
            raise ValueError(f"mrl_dim must be in [1, {raw_dim}], got {target}")
        return mode, target

    eff_d = int(mrl_dim) if mrl_dim is not None else raw_dim
    if eff_d <= 0 or eff_d > raw_dim:
        raise ValueError(f"mrl_dim must be in [1, {raw_dim}], got {eff_d}")
    return mode, eff_d


class CompactRetrievalIndex:
    """In-memory retrieval index supporting `INT8`, `MRL+INT8`, `Binary+INT8`, and `MaxSim` windows."""

    def __init__(
        self,
        vectors: np.ndarray,
        *,
        doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
        mode: IndexMode = "auto",
        is_mrl_trained: bool = False,
        mrl_dim: int | None = None,
        binary_bits: int | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        use_neon: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        vector_space: str | None = None,
        nf4_use_rht: bool = True,
        nf4_rht_seed: int = NF4_DEFAULT_RHT_SEED,
        include_rerank_fp16: bool = False,
    ) -> None:
        arr = np.asarray(vectors)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a 2D array [N, D], got shape {arr.shape}")
        if agg not in VALID_WINDOW_AGGS:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")
        validate_vector_space(vector_space)
        resolved_backend = resolve_cpu_backend(cpu_backend, use_neon=bool(use_neon))

        self.raw_dim: int = int(arr.shape[1])
        self.num_windows: int = int(arr.shape[0])
        self.is_mrl_trained: bool = bool(is_mrl_trained)
        self.default_agg: WindowAgg = agg
        self.default_hybrid_alpha: float = float(hybrid_alpha)
        self.use_neon: bool = bool(use_neon)
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        self.resolved_cpu_backend: str = resolved_backend

        if doc_offsets is not None:
            off_arr = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if off_arr.ndim != 1 or off_arr.size < 1 or int(off_arr[0]) != 0 or int(off_arr[-1]) != self.num_windows:
                raise ValueError(
                    f"doc_offsets must start at 0 and end at num_windows={self.num_windows}"
                )
            self.doc_offsets: np.ndarray | None = off_arr
            self.window_to_doc: np.ndarray | None = np.repeat(
                np.arange(off_arr.size - 1, dtype=np.int32),
                np.diff(off_arr),
            )
            self.num_docs: int = int(off_arr.size) - 1
        else:
            self.doc_offsets = None
            self.window_to_doc = None
            self.num_docs = self.num_windows

        prefer_bin = self.num_windows >= 16384 and self.doc_offsets is None
        resolved_mode, eff_dim = resolve_index_spec(
            raw_dim=self.raw_dim,
            mode=mode,
            is_mrl_trained=self.is_mrl_trained,
            mrl_dim=mrl_dim,
            prefer_binary=prefer_bin,
        )
        self.mode: str = resolved_mode
        self.dim: int = eff_dim
        eff_vs = validate_vector_space(vector_space, dim=eff_dim)
        if eff_vs is not None and eff_dim != self.raw_dim:
            raise ValueError(
                f"Cannot MRL-truncate vectors from raw_dim={self.raw_dim} to dim={eff_dim} "
                f"when vector_space={eff_vs!r}; pass pre-projected {eff_dim}D vectors"
            )
        self.vector_space: str | None = eff_vs

        work = (
            truncate_and_normalize(arr.astype(np.float32, copy=False), eff_dim)
            if eff_dim < self.raw_dim
            else truncate_and_normalize(arr.astype(np.float32, copy=False), self.raw_dim)
        )

        self.codes_i8: np.ndarray | None = None
        self.codes_nf4: np.ndarray | None = None
        self.scales_f16: np.ndarray | None = None
        self.binary_u8: np.ndarray | None = None
        self.dense_vecs: np.ndarray | None = None
        self.rerank_fp16: np.ndarray | None = None
        self.binary_bits: int = 0
        self.nf4_use_rht: bool = bool(nf4_use_rht)
        self.nf4_rht_seed: int = int(nf4_rht_seed)
        self._mmap_handle: mmap.mmap | None = None
        self._mmap_file: Any | None = None

        if resolved_mode in ("int8", "mrl_int8", "binary_int8"):
            self.codes_i8, self.scales_f16 = quantize_int8_symmetric(work)
            if resolved_mode == "binary_int8":
                b_bits = int(binary_bits) if binary_bits is not None else eff_dim
                if b_bits > self.raw_dim or b_bits <= 0:
                    raise ValueError(f"binary_bits must be in [1, {self.raw_dim}], got {b_bits}")
                src_for_bits = arr if b_bits > eff_dim else work
                self.binary_u8 = pack_binary_bits(src_for_bits, bits=b_bits)
                self.binary_bits = b_bits
        elif resolved_mode in ("nf4_vqtbl", "binary_nf4"):
            b_bits_opt: int | None = None
            if resolved_mode == "binary_nf4":
                b_bits = int(binary_bits) if binary_bits is not None else eff_dim
                if b_bits > eff_dim or b_bits <= 0:
                    raise ValueError(f"binary_bits for binary_nf4 must be in [1, {eff_dim}], got {b_bits}")
                b_bits_opt = b_bits
                self.binary_bits = b_bits
            self.codes_nf4, self.scales_f16, self.binary_u8 = _quantize_nf4_impl(
                work,
                use_rht=self.nf4_use_rht,
                rht_seed=self.nf4_rht_seed,
                binary_bits=b_bits_opt,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
        elif resolved_mode == "fp16":
            self.dense_vecs = np.ascontiguousarray(work, dtype=np.float16)
        else:
            self.dense_vecs = np.ascontiguousarray(work, dtype=np.float32)

        if include_rerank_fp16 and resolved_mode not in ("fp16", "fp32"):
            self.rerank_fp16 = np.ascontiguousarray(work, dtype=np.float16)

    @classmethod
    def from_prequantized(
        cls,
        *,
        mode: Literal["binary_int8", "int8", "nf4_vqtbl", "binary_nf4", "fp16", "fp32"],
        dim: int,
        codes_i8: np.ndarray | None = None,
        codes_nf4: np.ndarray | None = None,
        scales_f16: np.ndarray | None = None,
        binary_u8: np.ndarray | None = None,
        binary_bits: int | None = None,
        dense_vecs: np.ndarray | None = None,
        rerank_fp16: np.ndarray | None = None,
        doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
        raw_dim: int | None = None,
        is_mrl_trained: bool = False,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        use_neon: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        vector_space: str | None = None,
        nf4_use_rht: bool = True,
        nf4_rht_seed: int = NF4_DEFAULT_RHT_SEED,
    ) -> "CompactRetrievalIndex":
        """Construct a ``CompactRetrievalIndex`` directly from pre-quantized arrays with zero copying.

        Arrays that are already C-contiguous with the expected dtype (including read-only ``mmap``
        views from ``np.frombuffer``) are bound directly with zero vector copying or re-quantization.
        """
        resolved_backend = resolve_cpu_backend(cpu_backend, use_neon=bool(use_neon))
        valid_prequant_modes = ("binary_int8", "int8", "nf4_vqtbl", "binary_nf4", "fp16", "fp32")
        if mode not in valid_prequant_modes:
            raise ValueError(f"mode must be one of {valid_prequant_modes}, got {mode!r}")
        if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        eff_dim = int(dim)
        eff_vs = validate_vector_space(vector_space, dim=eff_dim)

        if raw_dim is None:
            eff_raw_dim = eff_dim
        else:
            if (
                isinstance(raw_dim, (bool, np.bool_))
                or not isinstance(raw_dim, (int, np.integer))
                or int(raw_dim) < eff_dim
            ):
                raise ValueError(f"raw_dim must be an integer >= dim ({eff_dim}), got {raw_dim!r}")
            eff_raw_dim = int(raw_dim)
        if eff_vs is not None and eff_raw_dim != eff_dim:
            raise ValueError(
                f"raw_dim ({eff_raw_dim}) must equal dim ({eff_dim}) when vector_space={eff_vs!r}"
            )

        if agg not in VALID_WINDOW_AGGS:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")
        alpha_f = float(hybrid_alpha)
        if not np.isfinite(alpha_f):
            raise ValueError(f"hybrid_alpha must be finite, got {hybrid_alpha!r}")

        def _bind_array(arr: np.ndarray, expected_dtype: Any, name: str) -> np.ndarray:
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
            exp_dt = np.dtype(expected_dtype)
            if arr.dtype != exp_dt:
                raise ValueError(f"{name} must have dtype {exp_dt}, got {arr.dtype}")
            if not arr.flags.c_contiguous:
                return np.ascontiguousarray(arr)
            return arr

        bound_codes_i8: np.ndarray | None = None
        bound_codes_nf4: np.ndarray | None = None
        bound_scales_f16: np.ndarray | None = None
        bound_binary_u8: np.ndarray | None = None
        bound_dense_vecs: np.ndarray | None = None
        bound_rerank_fp16: np.ndarray | None = None
        eff_binary_bits = 0

        if mode in ("int8", "binary_int8"):
            if codes_i8 is None or scales_f16 is None:
                raise ValueError(f"mode={mode!r} requires both codes_i8 and scales_f16")
            if dense_vecs is not None or codes_nf4 is not None:
                raise ValueError(f"mode={mode!r} does not accept dense_vecs or codes_nf4")
            bound_codes_i8 = _bind_array(codes_i8, np.int8, "codes_i8")
            bound_scales_f16 = _bind_array(scales_f16, np.float16, "scales_f16")
            if bound_codes_i8.ndim != 2 or int(bound_codes_i8.shape[1]) != eff_dim:
                raise ValueError(
                    f"codes_i8 must have shape [N, {eff_dim}], got {bound_codes_i8.shape}"
                )
            num_windows = int(bound_codes_i8.shape[0])
            if num_windows < 0:
                raise ValueError(f"codes_i8 row count must be non-negative, got {num_windows}")
            if bound_scales_f16.ndim != 1 or int(bound_scales_f16.shape[0]) != num_windows:
                raise ValueError(
                    f"scales_f16 must have shape [{num_windows}], got {bound_scales_f16.shape}"
                )
            if mode == "binary_int8":
                if binary_u8 is None:
                    raise ValueError("mode='binary_int8' requires binary_u8")
                if binary_bits is None:
                    eff_binary_bits = eff_dim
                else:
                    if (
                        isinstance(binary_bits, (bool, np.bool_))
                        or not isinstance(binary_bits, (int, np.integer))
                        or int(binary_bits) <= 0
                        or int(binary_bits) > eff_dim
                    ):
                        raise ValueError(
                            f"binary_bits must be an integer in [1, {eff_dim}], got {binary_bits!r}"
                        )
                    eff_binary_bits = int(binary_bits)
                expected_bytes = (eff_binary_bits + 7) // 8
                bound_binary_u8 = _bind_array(binary_u8, np.uint8, "binary_u8")
                if bound_binary_u8.ndim != 2 or bound_binary_u8.shape != (num_windows, expected_bytes):
                    raise ValueError(
                        f"binary_u8 must have shape ({num_windows}, {expected_bytes}), "
                        f"got {bound_binary_u8.shape}"
                    )
            else:
                if binary_u8 is not None:
                    raise ValueError("mode='int8' does not accept binary_u8")
                if binary_bits is not None:
                    raise ValueError("mode='int8' does not accept binary_bits")
        elif mode in ("nf4_vqtbl", "binary_nf4"):
            if codes_nf4 is None or scales_f16 is None:
                raise ValueError(f"mode={mode!r} requires both codes_nf4 and scales_f16")
            if dense_vecs is not None or codes_i8 is not None:
                raise ValueError(f"mode={mode!r} does not accept dense_vecs or codes_i8")
            exp_nf4_bytes = (eff_dim + 1) // 2
            bound_codes_nf4 = _bind_array(codes_nf4, np.uint8, "codes_nf4")
            bound_scales_f16 = _bind_array(scales_f16, np.float16, "scales_f16")
            if bound_codes_nf4.ndim != 2 or int(bound_codes_nf4.shape[1]) != exp_nf4_bytes:
                raise ValueError(
                    f"codes_nf4 must have shape [N, {exp_nf4_bytes}], got {bound_codes_nf4.shape}"
                )
            num_windows = int(bound_codes_nf4.shape[0])
            if num_windows < 0:
                raise ValueError(f"codes_nf4 row count must be non-negative, got {num_windows}")
            if bound_scales_f16.ndim != 1 or int(bound_scales_f16.shape[0]) != num_windows:
                raise ValueError(
                    f"scales_f16 must have shape [{num_windows}], got {bound_scales_f16.shape}"
                )
            if mode == "binary_nf4":
                if binary_u8 is None:
                    raise ValueError("mode='binary_nf4' requires binary_u8")
                if binary_bits is None:
                    eff_binary_bits = eff_dim
                else:
                    if (
                        isinstance(binary_bits, (bool, np.bool_))
                        or not isinstance(binary_bits, (int, np.integer))
                        or int(binary_bits) <= 0
                        or int(binary_bits) > eff_dim
                    ):
                        raise ValueError(
                            f"binary_bits must be an integer in [1, {eff_dim}], got {binary_bits!r}"
                        )
                    eff_binary_bits = int(binary_bits)
                expected_bytes = (eff_binary_bits + 7) // 8
                bound_binary_u8 = _bind_array(binary_u8, np.uint8, "binary_u8")
                if bound_binary_u8.ndim != 2 or bound_binary_u8.shape != (num_windows, expected_bytes):
                    raise ValueError(
                        f"binary_u8 must have shape ({num_windows}, {expected_bytes}), "
                        f"got {bound_binary_u8.shape}"
                    )
            else:
                if binary_u8 is not None:
                    raise ValueError("mode='nf4_vqtbl' does not accept binary_u8")
                if binary_bits is not None:
                    raise ValueError("mode='nf4_vqtbl' does not accept binary_bits")
        else:
            if dense_vecs is None:
                raise ValueError(f"mode={mode!r} requires dense_vecs")
            if (
                codes_i8 is not None
                or codes_nf4 is not None
                or scales_f16 is not None
                or binary_u8 is not None
                or binary_bits is not None
                or rerank_fp16 is not None
            ):
                raise ValueError(
                    f"mode={mode!r} does not accept codes_i8, codes_nf4, scales_f16, binary_u8, binary_bits, or rerank_fp16"
                )
            exp_dt = np.float16 if mode == "fp16" else np.float32
            bound_dense_vecs = _bind_array(dense_vecs, exp_dt, "dense_vecs")
            if bound_dense_vecs.ndim != 2 or int(bound_dense_vecs.shape[1]) != eff_dim:
                raise ValueError(
                    f"dense_vecs must have shape [N, {eff_dim}], got {bound_dense_vecs.shape}"
                )
            num_windows = int(bound_dense_vecs.shape[0])
            if num_windows < 0:
                raise ValueError(f"dense_vecs row count must be non-negative, got {num_windows}")

        if rerank_fp16 is not None:
            bound_rerank_fp16 = _bind_array(rerank_fp16, np.float16, "rerank_fp16")
            if bound_rerank_fp16.ndim != 2 or bound_rerank_fp16.shape != (num_windows, eff_dim):
                raise ValueError(
                    f"rerank_fp16 must have shape ({num_windows}, {eff_dim}), got {bound_rerank_fp16.shape}"
                )

        bound_doc_offsets: np.ndarray | None
        bound_window_to_doc: np.ndarray | None
        if doc_offsets is not None:
            if (
                isinstance(doc_offsets, np.ndarray)
                and doc_offsets.dtype == np.int32
                and doc_offsets.flags.c_contiguous
            ):
                off_arr = doc_offsets
            else:
                off_arr = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if (
                off_arr.ndim != 1
                or off_arr.size < 1
                or int(off_arr[0]) != 0
                or int(off_arr[-1]) != num_windows
                or bool(np.any(np.diff(off_arr) < 0))
            ):
                raise ValueError(
                    f"doc_offsets must be 1D, non-decreasing, start at 0, and end at num_windows={num_windows}"
                )
            bound_doc_offsets = off_arr
            bound_window_to_doc = np.repeat(
                np.arange(off_arr.size - 1, dtype=np.int32),
                np.diff(off_arr),
            )
            num_docs = int(off_arr.size) - 1
        else:
            bound_doc_offsets = None
            bound_window_to_doc = None
            num_docs = num_windows

        obj = cls.__new__(cls)
        obj.raw_dim = eff_raw_dim
        obj.num_windows = num_windows
        obj.is_mrl_trained = bool(is_mrl_trained)
        obj.default_agg = agg
        obj.default_hybrid_alpha = alpha_f
        obj.use_neon = bool(use_neon)
        obj.cpu_backend = cpu_backend
        obj.max_threads = int(max_threads)
        obj.resolved_cpu_backend = resolved_backend
        obj.doc_offsets = bound_doc_offsets
        obj.window_to_doc = bound_window_to_doc
        obj.num_docs = num_docs
        obj.mode = mode
        obj.dim = eff_dim
        obj.vector_space = eff_vs
        obj.codes_i8 = bound_codes_i8
        obj.codes_nf4 = bound_codes_nf4
        obj.scales_f16 = bound_scales_f16
        obj.binary_u8 = bound_binary_u8
        obj.dense_vecs = bound_dense_vecs
        obj.rerank_fp16 = bound_rerank_fp16
        obj.binary_bits = eff_binary_bits
        obj.nf4_use_rht = bool(nf4_use_rht)
        obj.nf4_rht_seed = int(nf4_rht_seed)
        obj._mmap_handle = None
        obj._mmap_file = None
        return obj

    def close(self) -> None:
        """Release any read-only `mmap` backing views and close file handles."""
        if getattr(self, "_mmap_handle", None) is None and getattr(self, "_mmap_file", None) is None:
            return
        self.codes_i8 = None
        self.codes_nf4 = None
        self.scales_f16 = None
        self.binary_u8 = None
        self.dense_vecs = None
        self.rerank_fp16 = None
        self.doc_offsets = None
        self.window_to_doc = None
        mm = self._mmap_handle
        self._mmap_handle = None
        fobj = self._mmap_file
        self._mmap_file = None
        try:
            if mm is not None:
                with contextlib.suppress(BufferError):
                    mm.close()
        finally:
            if fobj is not None:
                fobj.close()

    def __enter__(self) -> "CompactRetrievalIndex":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def save_mmap(self, dir_path: Path | str) -> Path:
        """Persist this index as a 64-byte-aligned binary shard + JSON header for zero-copy multi-worker `mmap`."""
        out_dir = Path(dir_path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"

        raw_arrays: list[tuple[str, np.ndarray | None]] = [
            ("codes_i8", self.codes_i8),
            ("codes_nf4", self.codes_nf4),
            ("scales_f16", self.scales_f16),
            ("binary_u8", self.binary_u8),
            ("dense_vecs", self.dense_vecs),
            ("rerank_fp16", self.rerank_fp16),
            ("doc_offsets", self.doc_offsets),
            ("window_to_doc", self.window_to_doc),
        ]

        sections, total_bytes = _write_aligned_shard(out_dir, _COMPACT_MMAP_MAGIC, raw_arrays)

        manifest: dict[str, Any] = {
            "schemaVersion": _COMPACT_MMAP_SCHEMA_VERSION,
            "format": "compact_retrieval_mmap_v1",
            "alignment": _COMPACT_MMAP_ALIGN,
            "totalBytes": int(total_bytes),
            "mode": str(self.mode),
            "dim": int(self.dim),
            "rawDim": int(self.raw_dim),
            "numWindows": int(self.num_windows),
            "numDocs": int(self.num_docs),
            "isMrlTrained": bool(self.is_mrl_trained),
            "defaultAgg": str(self.default_agg),
            "defaultHybridAlpha": float(self.default_hybrid_alpha),
            "binaryBits": int(self.binary_bits),
            "vectorSpace": self.vector_space,
            "nf4UseRht": bool(self.nf4_use_rht),
            "nf4RhtSeed": int(self.nf4_rht_seed),
            "sections": sections,
        }
        raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fd_m, tmp_m_name = tempfile.mkstemp(prefix=".manifest.json.", suffix=".tmp", dir=str(out_dir))
        os.close(fd_m)
        tmp_m = Path(tmp_m_name)
        try:
            tmp_m.write_bytes(raw_manifest)
            os.replace(tmp_m, manifest_path)
        except BaseException:
            tmp_m.unlink(missing_ok=True)
            raise
        return out_dir

    @classmethod
    def load_mmap(
        cls,
        dir_path: Path | str,
        *,
        use_neon: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        madvise: bool = True,
        willneed: bool = False,
    ) -> "CompactRetrievalIndex":
        """Open a 64-byte-aligned `CompactRetrievalIndex` via read-only zero-copy `mmap` (`madvise`)."""
        base = Path(dir_path).expanduser()
        if base.is_symlink():
            raise ValueError(f"CompactRetrievalIndex mmap directory must not be a symlink: {dir_path}")
        resolved_dir = base.resolve(strict=True)
        if not resolved_dir.is_dir():
            raise ValueError(f"CompactRetrievalIndex mmap path is not a directory: {resolved_dir}")

        manifest_path = resolved_dir / "manifest.json"
        bin_path = resolved_dir / "index.bin"
        if manifest_path.is_symlink() or bin_path.is_symlink():
            raise ValueError(f"CompactRetrievalIndex mmap shards must not be symlinks in {resolved_dir}")
        if not manifest_path.is_file() or not bin_path.is_file():
            raise ValueError(f"Missing manifest.json or index.bin in {resolved_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schemaVersion") != _COMPACT_MMAP_SCHEMA_VERSION:
            raise ValueError(f"Unsupported CompactRetrievalIndex mmap manifest in {manifest_path}")
        mode = str(manifest["mode"])
        if mode not in VALID_INDEX_MODES or mode == "auto":
            raise ValueError(f"Invalid CompactRetrievalIndex mode {mode!r} in {manifest_path}")

        dim = int(manifest["dim"])
        raw_dim = int(manifest["rawDim"])
        num_windows = int(manifest["numWindows"])
        num_docs = int(manifest["numDocs"])
        default_agg = str(manifest["defaultAgg"])
        if default_agg not in VALID_WINDOW_AGGS:
            raise ValueError(f"Invalid defaultAgg {default_agg!r} in {manifest_path}")
        vector_space = validate_vector_space(manifest.get("vectorSpace"), dim=dim)
        sections = manifest.get("sections")
        if not isinstance(sections, dict):
            raise ValueError(f"Invalid sections mapping in {manifest_path}")

        file_obj = bin_path.open("rb")
        mm: mmap.mmap | None = None
        views: dict[str, np.ndarray] = {}
        try:
            file_size = bin_path.stat().st_size
            if file_size < _COMPACT_MMAP_ALIGN:
                raise ValueError(f"Truncated CompactRetrievalIndex shard ({file_size}B): {bin_path}")
            mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
            if mm[: len(_COMPACT_MMAP_MAGIC)] != _COMPACT_MMAP_MAGIC:
                raise ValueError(f"Invalid CompactRetrievalIndex mmap magic in {bin_path}")
            if madvise:
                hints = ("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_SEQUENTIAL",)
                _safe_madvise(mm, hints)
            mm_len = len(mm)

            intervals: list[tuple[int, int, str]] = []
            for sec_name, meta in sections.items():
                if not isinstance(meta, dict):
                    raise ValueError(f"Malformed section {sec_name!r} in {manifest_path}")
                off = meta.get("offset")
                nb = meta.get("nbytes")
                dt_str = meta.get("dtype")
                shape_raw = meta.get("shape")
                if (
                    isinstance(off, bool)
                    or not isinstance(off, int)
                    or isinstance(nb, bool)
                    or not isinstance(nb, int)
                    or not isinstance(dt_str, str)
                    or not isinstance(shape_raw, list)
                ):
                    raise ValueError(f"Malformed metadata for section {sec_name!r} in {manifest_path}")
                if off < _COMPACT_MMAP_ALIGN or off % _COMPACT_MMAP_ALIGN != 0:
                    raise ValueError(
                        f"Section {sec_name!r} offset {off} is not 64-byte aligned in {bin_path}"
                    )
                if nb < 0 or off + nb > mm_len:
                    raise ValueError(
                        f"Section {sec_name!r} bounds [{off}, {off + nb}) exceed shard size {mm_len}"
                    )
                dt = np.dtype(dt_str)
                shape = tuple(int(s) for s in shape_raw)
                count = 1
                for s in shape:
                    if s < 0:
                        raise ValueError(f"Negative shape dim in section {sec_name!r}: {shape}")
                    count *= s
                if count * dt.itemsize != nb:
                    raise ValueError(
                        f"Section {sec_name!r} byte count {nb} != shape {shape} * {dt.itemsize}"
                    )
                if nb > 0:
                    intervals.append((off, off + nb, sec_name))
            intervals.sort()
            for idx in range(1, len(intervals)):
                if intervals[idx][0] < intervals[idx - 1][1]:
                    raise ValueError(
                        f"Overlapping sections {intervals[idx - 1][2]!r} and {intervals[idx][2]!r}"
                    )

            for sec_name, meta in sections.items():
                dt = np.dtype(meta["dtype"])
                shape = tuple(int(s) for s in meta["shape"])
                count = 1
                for s in shape:
                    count *= s
                views[sec_name] = np.frombuffer(
                    mm, dtype=dt, count=count, offset=int(meta["offset"])
                ).reshape(shape)

            resolved_backend = resolve_cpu_backend(cpu_backend, use_neon=bool(use_neon))
            obj = cls.__new__(cls)
            obj.raw_dim = raw_dim
            obj.num_windows = num_windows
            obj.is_mrl_trained = bool(manifest.get("isMrlTrained", False))
            obj.default_agg = default_agg  # type: ignore[assignment]
            obj.default_hybrid_alpha = float(manifest.get("defaultHybridAlpha", 0.7))
            obj.use_neon = bool(use_neon)
            obj.cpu_backend = cpu_backend
            obj.max_threads = int(max_threads)
            obj.resolved_cpu_backend = resolved_backend
            obj.doc_offsets = views.get("doc_offsets")
            obj.window_to_doc = views.get("window_to_doc")
            if obj.doc_offsets is not None and obj.window_to_doc is None:
                obj.window_to_doc = np.repeat(
                    np.arange(obj.doc_offsets.size - 1, dtype=np.int32),
                    np.diff(obj.doc_offsets),
                )
            obj.num_docs = num_docs
            obj.mode = mode
            obj.dim = dim
            obj.vector_space = vector_space
            obj.codes_i8 = views.get("codes_i8")
            obj.codes_nf4 = views.get("codes_nf4")
            obj.scales_f16 = views.get("scales_f16")
            obj.binary_u8 = views.get("binary_u8")
            obj.dense_vecs = views.get("dense_vecs")
            rerank_fp16_view = views.get("rerank_fp16")
            if rerank_fp16_view is not None:
                if mode in ("fp16", "fp32"):
                    raise ValueError(
                        f"Invalid rerank_fp16 section in {manifest_path}: mode={mode!r} does not accept rerank_fp16"
                    )
                if rerank_fp16_view.dtype != np.float16 or rerank_fp16_view.shape != (num_windows, dim):
                    raise ValueError(
                        f"Invalid rerank_fp16 section in {manifest_path}: expected float16[{num_windows}, {dim}], "
                        f"got {rerank_fp16_view.dtype}{tuple(rerank_fp16_view.shape)}"
                    )
            obj.rerank_fp16 = rerank_fp16_view
            obj.binary_bits = int(manifest.get("binaryBits", 0))
            obj.nf4_use_rht = bool(manifest.get("nf4UseRht", True))
            obj.nf4_rht_seed = int(manifest.get("nf4RhtSeed", NF4_DEFAULT_RHT_SEED))
            obj._mmap_handle = mm
            obj._mmap_file = file_obj
            return obj
        except BaseException:
            views.clear()
            if mm is not None:
                with contextlib.suppress(BufferError):
                    mm.close()
            file_obj.close()
            raise

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (
            self.codes_i8,
            self.codes_nf4,
            self.scales_f16,
            self.binary_u8,
            self.dense_vecs,
            self.rerank_fp16,
            self.doc_offsets,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def compression_ratio_vs_fp32(self) -> float:
        fp32_bytes = self.num_windows * self.raw_dim * 4
        if fp32_bytes <= 0 or self.nbytes <= 0:
            return 1.0
        return float(fp32_bytes) / float(self.nbytes)

    def _prepare_queries(
        self,
        query_vecs: np.ndarray,
        *,
        query_vector_space: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        idx_vs = getattr(self, "vector_space", None)
        validate_vector_space_match(idx_vs, query_vector_space, context="CompactRetrievalIndex")
        raw_q = np.asarray(query_vecs)
        was_1d = raw_q.ndim == 1
        if was_1d:
            raw_q = raw_q[None, :]
        if raw_q.ndim != 2:
            raise ValueError(f"query_vecs must be 1D or 2D, got shape {raw_q.shape}")
        if idx_vs is not None:
            if raw_q.shape[1] != self.dim:
                raise ValueError(
                    f"query_vecs dim {raw_q.shape[1]} != index dim {self.dim} for "
                    f"vector_space={idx_vs!r} (MRL prefix truncation is disallowed)"
                )
        elif raw_q.shape[1] < self.dim:
            raise ValueError(f"query_vecs dim {raw_q.shape[1]} < index dim {self.dim}")
        q_trunc = truncate_and_normalize(raw_q.astype(np.float32, copy=False), self.dim)
        return raw_q, q_trunc, was_1d

    def score_all(
        self,
        query_vecs: np.ndarray,
        *,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        query_vector_space: str | None = None,
    ) -> np.ndarray:
        """Compute exact `[Q, N_docs]` (`[N_docs]` if 1D query) similarity scores across all docs."""
        _, q_trunc, was_1d = self._prepare_queries(query_vecs, query_vector_space=query_vector_space)
        if self.codes_nf4 is not None and self.scales_f16 is not None:
            q_eff = (
                rht_transform_cpu(
                    q_trunc,
                    seed=self.nf4_rht_seed,
                    inverse=False,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                if self.nf4_use_rht
                else q_trunc
            )
            q_i8, q_sc = quantize_int8_symmetric(q_eff)
            win_scores = _nf4_dot_scores(
                q_i8,
                q_sc,
                self.codes_nf4,
                self.scales_f16,
                self.dim,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
        elif self.codes_i8 is not None and self.scales_f16 is not None:
            q_i8, q_sc = quantize_int8_symmetric(q_trunc)
            win_scores = _int8_dot_scores(
                q_i8,
                q_sc,
                self.codes_i8,
                self.scales_f16,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
        else:
            assert self.dense_vecs is not None
            win_scores = np.ascontiguousarray(
                q_trunc @ self.dense_vecs.astype(np.float32, copy=False).T, dtype=np.float32
            )

        if self.doc_offsets is not None:
            doc_scores = score_document_windows(
                win_scores,
                self.doc_offsets,
                agg=agg or self.default_agg,
                hybrid_alpha=self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha),
            )
        else:
            doc_scores = win_scores
        return doc_scores[0] if was_1d else doc_scores

    def _search_filtered(
        self,
        raw_q: np.ndarray,
        q_trunc: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        eff_agg: WindowAgg,
        eff_alpha: float,
        allow_bitset: np.ndarray,
        allowed_docs: np.ndarray,
        query_vector_space: str | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact in-scan filtered Top-K across all single-vector and multi-window modes."""
        q_n = int(q_trunc.shape[0])
        n_allowed = int(allowed_docs.size)
        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
        if q_n == 0 or n_allowed == 0:
            return out_idx, out_sc

        eff_k = min(int(k), n_allowed)

        # Single-vector index
        if self.doc_offsets is None:
            if self.mode == "binary_nf4" and self.binary_u8 is not None:
                assert self.codes_nf4 is not None and self.scales_f16 is not None
                eff_be, _ = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                q_eff = (
                    rht_transform_cpu(
                        q_trunc,
                        seed=self.nf4_rht_seed,
                        inverse=False,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    if self.nf4_use_rht
                    else q_trunc
                )
                q_i8, q_sc = quantize_int8_symmetric(q_eff)
                eff_r = max(int(rerank_top_r), int(k))
                if n_allowed <= eff_r:
                    nf4_fn = getattr(_cpu_kernels, "search_nf4_vqtbl_topk", None)
                    if _fn_accepts_kwarg(nf4_fn, "allow_bitset"):
                        return nf4_fn(
                            q_i8,
                            q_sc,
                            self.codes_nf4,
                            self.scales_f16,
                            self.dim,
                            k=k,
                            allow_bitset=allow_bitset,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
                    sub_nf4 = np.ascontiguousarray(self.codes_nf4[allowed_docs], dtype=np.uint8)
                    sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                    scores = _nf4_dot_scores(
                        q_i8,
                        q_sc,
                        sub_nf4,
                        sub_sc,
                        self.dim,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    for qi in range(q_n):
                        top_ids, top_vals = _exact_topk_row(scores[qi], allowed_docs, eff_k)
                        n_fill = int(top_ids.size)
                        if n_fill > 0:
                            out_idx[qi, :n_fill] = top_ids
                            out_sc[qi, :n_fill] = top_vals
                    return out_idx, out_sc
                q_bits = pack_binary_bits(q_eff, bits=self.binary_bits)
                bin_nf4_fn = getattr(_cpu_kernels, "search_binary_nf4_topk", None)
                if _fn_accepts_kwarg(bin_nf4_fn, "allow_bitset"):
                    return bin_nf4_fn(
                        q_bits,
                        q_i8,
                        q_sc,
                        self.binary_u8,
                        self.codes_nf4,
                        self.scales_f16,
                        self.dim,
                        top_r=eff_r,
                        k=k,
                        allow_bitset=allow_bitset,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                sub_nf4 = np.ascontiguousarray(self.codes_nf4[allowed_docs], dtype=np.uint8)
                sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                sub_bits = np.ascontiguousarray(self.binary_u8[allowed_docs], dtype=np.uint8)
                loc_i, loc_s = _binary_topr_rerank_nf4(
                    q_bits,
                    q_i8,
                    q_sc,
                    sub_bits,
                    sub_nf4,
                    sub_sc,
                    self.dim,
                    top_r=min(eff_r, n_allowed),
                    top_k=eff_k,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                valid = loc_i >= 0
                out_idx[:, :eff_k] = np.where(valid, allowed_docs[np.maximum(loc_i, 0)], np.int32(-1))
                out_sc[:, :eff_k] = np.where(valid, loc_s, np.float32(-1e30))
                return out_idx, out_sc

            if self.mode == "binary_int8" and self.binary_u8 is not None:
                assert self.codes_i8 is not None and self.scales_f16 is not None
                eff_be, _ = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                q_i8, q_sc = quantize_int8_symmetric(q_trunc)
                eff_r = max(int(rerank_top_r), int(k))
                if n_allowed <= eff_r:
                    i8_fn = getattr(_cpu_kernels, "search_int8_topk", None)
                    if _fn_accepts_kwarg(i8_fn, "allow_bitset"):
                        return i8_fn(
                            q_i8,
                            q_sc,
                            self.codes_i8,
                            self.scales_f16,
                            k=k,
                            allow_bitset=allow_bitset,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
                    sub_i8 = np.ascontiguousarray(self.codes_i8[allowed_docs], dtype=np.int8)
                    sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                    scores = _int8_dot_scores(
                        q_i8,
                        q_sc,
                        sub_i8,
                        sub_sc,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    for qi in range(q_n):
                        top_ids, top_vals = _exact_topk_row(scores[qi], allowed_docs, eff_k)
                        n_fill = int(top_ids.size)
                        if n_fill > 0:
                            out_idx[qi, :n_fill] = top_ids
                            out_sc[qi, :n_fill] = top_vals
                    return out_idx, out_sc
                src_q = raw_q if self.binary_bits > self.dim else q_trunc
                q_bits = pack_binary_bits(src_q, bits=self.binary_bits)
                bin_i8_fn = getattr(_cpu_kernels, "search_binary_int8_topk", None)
                if _fn_accepts_kwarg(bin_i8_fn, "allow_bitset"):
                    return bin_i8_fn(
                        q_bits,
                        q_i8,
                        q_sc,
                        self.binary_u8,
                        self.codes_i8,
                        self.scales_f16,
                        top_r=eff_r,
                        k=k,
                        allow_bitset=allow_bitset,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                sub_i8 = np.ascontiguousarray(self.codes_i8[allowed_docs], dtype=np.int8)
                sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                sub_bits = np.ascontiguousarray(self.binary_u8[allowed_docs], dtype=np.uint8)
                loc_i, loc_s = _binary_topr_rerank_int8(
                    q_bits,
                    q_i8,
                    q_sc,
                    sub_bits,
                    sub_i8,
                    sub_sc,
                    top_r=min(eff_r, n_allowed),
                    top_k=eff_k,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                valid = loc_i >= 0
                out_idx[:, :eff_k] = np.where(valid, allowed_docs[np.maximum(loc_i, 0)], np.int32(-1))
                out_sc[:, :eff_k] = np.where(valid, loc_s, np.float32(-1e30))
                return out_idx, out_sc

            if self.codes_nf4 is not None and self.scales_f16 is not None:
                eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                q_eff = (
                    rht_transform_cpu(
                        q_trunc,
                        seed=self.nf4_rht_seed,
                        inverse=False,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    if self.nf4_use_rht
                    else q_trunc
                )
                q_i8, q_sc = quantize_int8_symmetric(q_eff)
                nf4_fn = getattr(_cpu_kernels, "search_nf4_vqtbl_topk", None)
                if _fn_accepts_kwarg(nf4_fn, "allow_bitset"):
                    return nf4_fn(
                        q_i8,
                        q_sc,
                        self.codes_nf4,
                        self.scales_f16,
                        self.dim,
                        k=k,
                        allow_bitset=allow_bitset,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                if n_allowed * 4 <= self.num_docs * 3:
                    sub_nf4 = np.ascontiguousarray(self.codes_nf4[allowed_docs], dtype=np.uint8)
                    sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                    if lib is not None:
                        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                        ds_u16 = sub_sc.view(np.uint16)
                        loc_i = np.empty((q_n, eff_k), dtype=np.int32)
                        loc_s = np.empty((q_n, eff_k), dtype=np.float32)
                        lib.fast_cpu_nf4_topk(
                            qc.ctypes.data,
                            qs_u16.ctypes.data,
                            sub_nf4.ctypes.data,
                            ds_u16.ctypes.data,
                            int(q_n),
                            int(n_allowed),
                            int(self.dim),
                            int(eff_k),
                            int(self.max_threads),
                            loc_i.ctypes.data,
                            loc_s.ctypes.data,
                        )
                        valid = loc_i >= 0
                        out_idx[:, :eff_k] = np.where(valid, allowed_docs[np.maximum(loc_i, 0)], np.int32(-1))
                        out_sc[:, :eff_k] = np.where(valid, loc_s, np.float32(-1e30))
                        return out_idx, out_sc
                    scores_sub = _nf4_dot_scores(
                        q_i8,
                        q_sc,
                        sub_nf4,
                        sub_sc,
                        self.dim,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                else:
                    scores_all = _nf4_dot_scores(
                        q_i8,
                        q_sc,
                        self.codes_nf4,
                        self.scales_f16,
                        self.dim,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    scores_sub = scores_all[:, allowed_docs]
                for qi in range(q_n):
                    top_ids, top_vals = _exact_topk_row(scores_sub[qi], allowed_docs, eff_k)
                    n_fill = int(top_ids.size)
                    if n_fill > 0:
                        out_idx[qi, :n_fill] = top_ids
                        out_sc[qi, :n_fill] = top_vals
                return out_idx, out_sc

            if self.codes_i8 is not None and self.scales_f16 is not None:
                eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                q_i8, q_sc = quantize_int8_symmetric(q_trunc)
                i8_fn = getattr(_cpu_kernels, "search_int8_topk", None)
                if _fn_accepts_kwarg(i8_fn, "allow_bitset"):
                    return i8_fn(
                        q_i8,
                        q_sc,
                        self.codes_i8,
                        self.scales_f16,
                        k=k,
                        allow_bitset=allow_bitset,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                if n_allowed * 4 <= self.num_docs * 3:
                    sub_i8 = np.ascontiguousarray(self.codes_i8[allowed_docs], dtype=np.int8)
                    sub_sc = np.ascontiguousarray(self.scales_f16[allowed_docs], dtype=np.float16)
                    if lib is not None:
                        qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                        qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                        ds_u16 = sub_sc.view(np.uint16)
                        loc_i = np.empty((q_n, eff_k), dtype=np.int32)
                        loc_s = np.empty((q_n, eff_k), dtype=np.float32)
                        lib.fast_cpu_int8_topk(
                            qc.ctypes.data,
                            qs_u16.ctypes.data,
                            sub_i8.ctypes.data,
                            ds_u16.ctypes.data,
                            int(q_n),
                            int(n_allowed),
                            int(self.dim),
                            int(eff_k),
                            int(self.max_threads),
                            loc_i.ctypes.data,
                            loc_s.ctypes.data,
                        )
                        valid = loc_i >= 0
                        out_idx[:, :eff_k] = np.where(valid, allowed_docs[np.maximum(loc_i, 0)], np.int32(-1))
                        out_sc[:, :eff_k] = np.where(valid, loc_s, np.float32(-1e30))
                        return out_idx, out_sc
                    scores_sub = _int8_dot_scores(
                        q_i8,
                        q_sc,
                        sub_i8,
                        sub_sc,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                else:
                    scores_all = _int8_dot_scores(
                        q_i8,
                        q_sc,
                        self.codes_i8,
                        self.scales_f16,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    scores_sub = scores_all[:, allowed_docs]
                for qi in range(q_n):
                    top_ids, top_vals = _exact_topk_row(scores_sub[qi], allowed_docs, eff_k)
                    n_fill = int(top_ids.size)
                    if n_fill > 0:
                        out_idx[qi, :n_fill] = top_ids
                        out_sc[qi, :n_fill] = top_vals
                return out_idx, out_sc

            assert self.dense_vecs is not None
            eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                if self.dense_vecs.dtype == np.float16:
                    fp16_fn = getattr(_cpu_kernels, "search_fp16_topk", None)
                    if _fn_accepts_kwarg(fp16_fn, "allow_bitset"):
                        return fp16_fn(
                            q_trunc,
                            self.dense_vecs,
                            k=k,
                            allow_bitset=allow_bitset,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
                elif self.dense_vecs.dtype == np.float32:
                    fp32_fn = getattr(_cpu_kernels, "search_fp32_topk", None)
                    if _fn_accepts_kwarg(fp32_fn, "allow_bitset"):
                        return fp32_fn(
                            q_trunc,
                            self.dense_vecs,
                            k=k,
                            allow_bitset=allow_bitset,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
            sub_dense = self.dense_vecs[allowed_docs].astype(np.float32, copy=False)
            scores_sub = np.ascontiguousarray(q_trunc @ sub_dense.T, dtype=np.float32)
            for qi in range(q_n):
                top_ids, top_vals = _exact_topk_row(scores_sub[qi], allowed_docs, eff_k)
                n_fill = int(top_ids.size)
                if n_fill > 0:
                    out_idx[qi, :n_fill] = top_ids
                    out_sc[qi, :n_fill] = top_vals
            return out_idx, out_sc

        # Multi-window index: gather ONLY windows of allowed documents for 100% in-scan filtering
        starts = self.doc_offsets[allowed_docs]
        ends = self.doc_offsets[allowed_docs + 1]
        lens = ends - starts
        sub_offsets = np.zeros((n_allowed + 1,), dtype=np.int32)
        np.cumsum(lens, out=sub_offsets[1:])
        total_sub_w = int(sub_offsets[-1])
        if total_sub_w == 0:
            return out_idx, out_sc

        spans = [
            np.arange(int(s), int(e), dtype=np.int32)
            for s, e in zip(starts.tolist(), ends.tolist())
            if e > s
        ]
        flat_w = np.concatenate(spans)

        # For binary modes with high selectivity (n_allowed <= rerank_top_r), bypass binary Hamming for exact recall!
        prequant_mode = "int8" if self.mode == "mrl_int8" else self.mode
        bypass_binary = prequant_mode in ("binary_int8", "binary_nf4") and n_allowed <= max(
            int(rerank_top_r), int(k)
        )
        eff_sub_mode = (
            "int8"
            if (bypass_binary and prequant_mode == "binary_int8")
            else ("nf4_vqtbl" if (bypass_binary and prequant_mode == "binary_nf4") else prequant_mode)
        )
        sub_idx = CompactRetrievalIndex.from_prequantized(
            mode=eff_sub_mode,  # type: ignore[arg-type]
            dim=self.dim,
            codes_i8=np.ascontiguousarray(self.codes_i8[flat_w], dtype=np.int8)
            if self.codes_i8 is not None
            else None,
            codes_nf4=np.ascontiguousarray(self.codes_nf4[flat_w], dtype=np.uint8)
            if self.codes_nf4 is not None
            else None,
            scales_f16=np.ascontiguousarray(self.scales_f16[flat_w], dtype=np.float16)
            if self.scales_f16 is not None
            else None,
            binary_u8=np.ascontiguousarray(self.binary_u8[flat_w], dtype=np.uint8)
            if (self.binary_u8 is not None and not bypass_binary)
            else None,
            binary_bits=self.binary_bits if (self.binary_u8 is not None and not bypass_binary) else None,
            dense_vecs=np.ascontiguousarray(self.dense_vecs[flat_w])
            if self.dense_vecs is not None
            else None,
            doc_offsets=sub_offsets,
            raw_dim=self.raw_dim,
            is_mrl_trained=self.is_mrl_trained,
            agg=eff_agg,
            hybrid_alpha=eff_alpha,
            use_neon=self.use_neon,
            cpu_backend=self.cpu_backend,
            max_threads=self.max_threads,
            vector_space=self.vector_space,
            nf4_use_rht=self.nf4_use_rht,
            nf4_rht_seed=self.nf4_rht_seed,
        )
        loc_i, loc_s = sub_idx.search(
            raw_q,
            k=eff_k,
            rerank_top_r=rerank_top_r,
            agg=eff_agg,
            hybrid_alpha=eff_alpha,
            query_vector_space=query_vector_space,
        )
        valid = loc_i >= 0
        out_idx[:, :eff_k] = np.where(valid, allowed_docs[np.maximum(loc_i, 0)], np.int32(-1))
        out_sc[:, :eff_k] = np.where(valid, loc_s, np.float32(-1e30))
        return out_idx, out_sc

    def _rerank_candidates_fp16(
        self,
        q_trunc: np.ndarray,
        cand_idx: np.ndarray,
        k: int,
        *,
        eff_agg: WindowAgg,
        eff_alpha: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage-3 exact FP16 dot-product rerank over shortlisted candidate doc IDs `[Q, C]`."""
        assert self.rerank_fp16 is not None
        rr_f16 = self.rerank_fp16
        q_n = int(q_trunc.shape[0])
        if q_n == 0 or int(cand_idx.shape[1]) == 0:
            return np.full((q_n, k), -1, dtype=np.int32), np.full((q_n, k), -1e30, dtype=np.float32)

        if self.doc_offsets is None:
            return rerank_dense_fp16_candidates_fast(
                q_trunc,
                rr_f16,
                cand_idx,
                k=int(k),
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )

        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), -1e30, dtype=np.float32)

        offs = self.doc_offsets
        for qi in range(q_n):
            row_c = cand_idx[qi]
            valid_c = row_c[row_c >= 0]
            n_c = int(valid_c.size)
            if n_c == 0:
                continue
            spans = [np.arange(int(offs[d]), int(offs[d + 1]), dtype=np.int32) for d in valid_c.tolist()]
            sub_offsets = np.zeros((n_c + 1,), dtype=np.int32)
            np.cumsum([sp.size for sp in spans], out=sub_offsets[1:])
            if int(sub_offsets[-1]) == 0:
                d_sc = np.full((n_c,), -1e30, dtype=np.float32)
            else:
                flat_w = np.concatenate(spans)
                w_sc = (rr_f16[flat_w].astype(np.float32) @ q_trunc[qi]).astype(np.float32, copy=False)
                d_sc = score_document_windows(w_sc[None, :], sub_offsets, agg=eff_agg, hybrid_alpha=eff_alpha)[0]
            take = min(k, n_c)
            order = np.lexsort((valid_c, -d_sc))[:take]
            out_idx[qi, :take] = valid_c[order]
            out_sc[qi, :take] = d_sc[order]
        return out_idx, out_sc

    def search(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
        *,
        rerank_top_r: int = 256,
        rerank_top_f16: int = 64,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(top_indices, top_scores)` of shape `[Q, k]` (`[k]` when `query_vecs` is 1D)."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if type(rerank_top_f16) is int:
            if rerank_top_f16 < 0:
                raise ValueError(f"rerank_top_f16 must be a non-negative integer, got {rerank_top_f16!r}")
        elif (
            isinstance(rerank_top_f16, (bool, np.bool_))
            or not isinstance(rerank_top_f16, np.integer)
            or int(rerank_top_f16) < 0
        ):
            raise ValueError(f"rerank_top_f16 must be a non-negative integer, got {rerank_top_f16!r}")
        eff_agg = agg or self.default_agg
        if eff_agg not in _AGG_MODE_TO_ID:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {eff_agg!r}")
        eff_alpha = self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)

        raw_q, q_trunc, was_1d = self._prepare_queries(query_vecs, query_vector_space=query_vector_space)
        q_n = int(q_trunc.shape[0])

        allow_bitset, allowed_docs = _resolve_allow_filter(allow_ids, allow_mask, self.num_docs)

        if self.num_docs == 0 or q_n == 0:
            empty_i = np.full((q_n, k), -1, dtype=np.int32)
            empty_s = np.full((q_n, k), -1e30, dtype=np.float32)
            return (empty_i[0], empty_s[0]) if was_1d else (empty_i, empty_s)

        use_f16_rerank = self.rerank_fp16 is not None and int(rerank_top_f16) > 0

        if allow_bitset is not None:
            assert allowed_docs is not None
            n_allowed = int(allowed_docs.size)
            if n_allowed == 0:
                empty_i = np.full((q_n, k), -1, dtype=np.int32)
                empty_s = np.full((q_n, k), -1e30, dtype=np.float32)
                return (empty_i[0], empty_s[0]) if was_1d else (empty_i, empty_s)
            f_stage_k = min(max(int(k), int(rerank_top_f16)), n_allowed) if use_f16_rerank else int(k)
            f_idx, f_sc = self._search_filtered(
                raw_q,
                q_trunc,
                f_stage_k,
                rerank_top_r=rerank_top_r,
                eff_agg=eff_agg,
                eff_alpha=eff_alpha,
                allow_bitset=allow_bitset,
                allowed_docs=allowed_docs,
                query_vector_space=query_vector_space,
            )
            if use_f16_rerank:
                f_idx, f_sc = self._rerank_candidates_fp16(
                    q_trunc, f_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                )
            return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)

        stage_k = min(max(int(k), int(rerank_top_f16)), self.num_docs) if use_f16_rerank else int(k)
        eff_stage_k = min(stage_k, self.num_docs)

        if self.mode == "binary_nf4" and self.binary_u8 is not None and self.doc_offsets is None:
            assert self.codes_nf4 is not None and self.scales_f16 is not None
            eff_be, _ = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            q_eff = (
                rht_transform_cpu(
                    q_trunc,
                    seed=self.nf4_rht_seed,
                    inverse=False,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                if self.nf4_use_rht
                else q_trunc
            )
            q_i8, q_sc = quantize_int8_symmetric(q_eff)
            q_bits = pack_binary_bits(q_eff, bits=self.binary_bits)
            idx, sc = _binary_topr_rerank_nf4(
                q_bits,
                q_i8,
                q_sc,
                self.binary_u8,
                self.codes_nf4,
                self.scales_f16,
                self.dim,
                top_r=max(int(rerank_top_r), stage_k),
                top_k=stage_k,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            if use_f16_rerank:
                idx, sc = self._rerank_candidates_fp16(
                    q_trunc, idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                )
            return (idx[0], sc[0]) if was_1d else (idx, sc)

        if (
            self.mode == "binary_nf4"
            and self.binary_u8 is not None
            and self.doc_offsets is not None
            and self.window_to_doc is not None
        ):
            assert self.codes_nf4 is not None and self.scales_f16 is not None
            mean_w = max(1, int(np.ceil(self.num_windows / max(1, self.num_docs))))
            win_top_r = min(self.num_windows, max(int(rerank_top_r), stage_k * 4) * mean_w)
            q_eff = (
                rht_transform_cpu(
                    q_trunc,
                    seed=self.nf4_rht_seed,
                    inverse=False,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                if self.nf4_use_rht
                else q_trunc
            )
            q_i8, q_sc = quantize_int8_symmetric(q_eff)
            q_bits = pack_binary_bits(q_eff, bits=self.binary_bits)
            if self.num_windows > 0:
                eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                if lib is not None:
                    qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
                    qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                    qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                    db = np.ascontiguousarray(self.binary_u8, dtype=np.uint8)
                    dc = np.ascontiguousarray(self.codes_nf4, dtype=np.uint8)
                    ds_u16 = np.ascontiguousarray(self.scales_f16, dtype=np.float16).view(np.uint16)
                    doc_offs = np.ascontiguousarray(self.doc_offsets, dtype=np.int32)
                    win_to_doc = np.ascontiguousarray(self.window_to_doc, dtype=np.int32)
                    out_idx = np.empty((q_n, stage_k), dtype=np.int32)
                    out_sc = np.empty((q_n, stage_k), dtype=np.float32)
                    lib.fast_cpu_binary_doc_rerank_nf4(
                        qb.ctypes.data,
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        db.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        doc_offs.ctypes.data,
                        win_to_doc.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.num_windows),
                        int(qb.shape[1]),
                        int(self.dim),
                        int(win_top_r),
                        int(_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                    if use_f16_rerank:
                        out_idx, out_sc = self._rerank_candidates_fp16(
                            q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                        )
                    return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

            cand_win_idx, _ = _binary_topr_rerank_nf4(
                q_bits,
                q_i8,
                q_sc,
                self.binary_u8,
                self.codes_nf4,
                self.scales_f16,
                self.dim,
                top_r=win_top_r,
                top_k=win_top_r,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            out_idx = np.full((q_n, stage_k), -1, dtype=np.int32)
            out_sc = np.full((q_n, stage_k), -1e30, dtype=np.float32)
            for qi in range(q_n):
                valid_w = cand_win_idx[qi][cand_win_idx[qi] >= 0]
                cand_docs = np.unique(self.window_to_doc[valid_w])
                if cand_docs.size == 0:
                    continue
                spans = [np.arange(self.doc_offsets[d], self.doc_offsets[d + 1], dtype=np.int32) for d in cand_docs]
                sub_offsets = np.zeros((cand_docs.size + 1,), dtype=np.int32)
                np.cumsum([sp.size for sp in spans], out=sub_offsets[1:])
                flat_w = np.concatenate(spans) if sub_offsets[-1] > 0 else np.empty((0,), dtype=np.int32)
                w_sc = _nf4_dot_scores(
                    q_i8[qi : qi + 1],
                    q_sc[qi : qi + 1],
                    self.codes_nf4[flat_w],
                    self.scales_f16[flat_w],
                    self.dim,
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                d_sc = score_document_windows(w_sc, sub_offsets, agg=eff_agg, hybrid_alpha=eff_alpha)[0]
                take = min(stage_k, cand_docs.size)
                order = np.lexsort((cand_docs, -d_sc))[:take]
                out_idx[qi, :take] = cand_docs[order]
                out_sc[qi, :take] = d_sc[order]
            if use_f16_rerank:
                out_idx, out_sc = self._rerank_candidates_fp16(
                    q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                )
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        if self.codes_nf4 is not None and self.scales_f16 is not None and self.num_windows > 0:
            eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                q_eff = (
                    rht_transform_cpu(
                        q_trunc,
                        seed=self.nf4_rht_seed,
                        inverse=False,
                        use_neon=self.use_neon,
                        cpu_backend=self.cpu_backend,
                        max_threads=self.max_threads,
                    )
                    if self.nf4_use_rht
                    else q_trunc
                )
                q_i8, q_sc = quantize_int8_symmetric(q_eff)
                qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                dc = np.ascontiguousarray(self.codes_nf4, dtype=np.uint8)
                ds_u16 = np.ascontiguousarray(self.scales_f16, dtype=np.float16).view(np.uint16)
                out_idx = np.empty((q_n, stage_k), dtype=np.int32)
                out_sc = np.empty((q_n, stage_k), dtype=np.float32)
                if self.doc_offsets is None:
                    lib.fast_cpu_nf4_topk(
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.dim),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                else:
                    doc_offs = np.ascontiguousarray(self.doc_offsets, dtype=np.int32)
                    lib.fast_cpu_nf4_doc_topk(
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        doc_offs.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.dim),
                        int(_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                if use_f16_rerank:
                    out_idx, out_sc = self._rerank_candidates_fp16(
                        q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                    )
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        if self.mode == "binary_int8" and self.binary_u8 is not None and self.doc_offsets is None:
            assert self.codes_i8 is not None and self.scales_f16 is not None
            eff_be, _ = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            q_i8, q_sc = quantize_int8_symmetric(q_trunc)
            src_q = raw_q if self.binary_bits > self.dim else q_trunc
            q_bits = pack_binary_bits(src_q, bits=self.binary_bits)
            idx, sc = _binary_topr_rerank_int8(
                q_bits,
                q_i8,
                q_sc,
                self.binary_u8,
                self.codes_i8,
                self.scales_f16,
                top_r=max(int(rerank_top_r), stage_k),
                top_k=stage_k,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            if use_f16_rerank:
                idx, sc = self._rerank_candidates_fp16(
                    q_trunc, idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                )
            return (idx[0], sc[0]) if was_1d else (idx, sc)

        if (
            self.mode == "binary_int8"
            and self.binary_u8 is not None
            and self.doc_offsets is not None
            and self.window_to_doc is not None
        ):
            assert self.codes_i8 is not None and self.scales_f16 is not None
            mean_w = max(1, int(np.ceil(self.num_windows / max(1, self.num_docs))))
            win_top_r = min(self.num_windows, max(int(rerank_top_r), stage_k * 4) * mean_w)
            q_i8, q_sc = quantize_int8_symmetric(q_trunc)
            src_q = raw_q if self.binary_bits > self.dim else q_trunc
            q_bits = pack_binary_bits(src_q, bits=self.binary_bits)
            if self.num_windows > 0:
                eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
                self.resolved_cpu_backend = eff_be
                if lib is not None:
                    qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
                    qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                    qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                    db = np.ascontiguousarray(self.binary_u8, dtype=np.uint8)
                    dc = np.ascontiguousarray(self.codes_i8, dtype=np.int8)
                    ds_u16 = np.ascontiguousarray(self.scales_f16, dtype=np.float16).view(np.uint16)
                    doc_offs = np.ascontiguousarray(self.doc_offsets, dtype=np.int32)
                    win_to_doc = np.ascontiguousarray(self.window_to_doc, dtype=np.int32)
                    out_idx = np.empty((q_n, stage_k), dtype=np.int32)
                    out_sc = np.empty((q_n, stage_k), dtype=np.float32)
                    lib.fast_cpu_binary_doc_rerank_int8(
                        qb.ctypes.data,
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        db.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        doc_offs.ctypes.data,
                        win_to_doc.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.num_windows),
                        int(qb.shape[1]),
                        int(self.dim),
                        int(win_top_r),
                        int(_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                    if use_f16_rerank:
                        out_idx, out_sc = self._rerank_candidates_fp16(
                            q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                        )
                    return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

            cand_win_idx, _ = _binary_topr_rerank_int8(
                q_bits,
                q_i8,
                q_sc,
                self.binary_u8,
                self.codes_i8,
                self.scales_f16,
                top_r=win_top_r,
                top_k=win_top_r,
                use_neon=self.use_neon,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            out_idx = np.full((q_n, stage_k), -1, dtype=np.int32)
            out_sc = np.full((q_n, stage_k), -1e30, dtype=np.float32)
            for qi in range(q_n):
                valid_w = cand_win_idx[qi][cand_win_idx[qi] >= 0]
                cand_docs = np.unique(self.window_to_doc[valid_w])
                if cand_docs.size == 0:
                    continue
                # Score all windows of shortlisted parent documents so hybrid/top2/maxsim stays exact.
                spans = [np.arange(self.doc_offsets[d], self.doc_offsets[d + 1], dtype=np.int32) for d in cand_docs]
                sub_offsets = np.zeros((cand_docs.size + 1,), dtype=np.int32)
                np.cumsum([sp.size for sp in spans], out=sub_offsets[1:])
                flat_w = np.concatenate(spans) if sub_offsets[-1] > 0 else np.empty((0,), dtype=np.int32)
                w_sc = _int8_dot_scores(
                    q_i8[qi : qi + 1],
                    q_sc[qi : qi + 1],
                    self.codes_i8[flat_w],
                    self.scales_f16[flat_w],
                    use_neon=self.use_neon,
                    cpu_backend=self.cpu_backend,
                    max_threads=self.max_threads,
                )
                d_sc = score_document_windows(w_sc, sub_offsets, agg=eff_agg, hybrid_alpha=eff_alpha)[0]
                take = min(stage_k, cand_docs.size)
                order = np.lexsort((cand_docs, -d_sc))[:take]
                out_idx[qi, :take] = cand_docs[order]
                out_sc[qi, :take] = d_sc[order]
            if use_f16_rerank:
                out_idx, out_sc = self._rerank_candidates_fp16(
                    q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                )
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        if self.codes_i8 is not None and self.scales_f16 is not None and self.num_windows > 0:
            eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                q_i8, q_sc = quantize_int8_symmetric(q_trunc)
                qc = np.ascontiguousarray(q_i8, dtype=np.int8)
                qs_u16 = np.ascontiguousarray(q_sc, dtype=np.float16).view(np.uint16)
                dc = np.ascontiguousarray(self.codes_i8, dtype=np.int8)
                ds_u16 = np.ascontiguousarray(self.scales_f16, dtype=np.float16).view(np.uint16)
                out_idx = np.empty((q_n, stage_k), dtype=np.int32)
                out_sc = np.empty((q_n, stage_k), dtype=np.float32)
                if self.doc_offsets is None:
                    lib.fast_cpu_int8_topk(
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.dim),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                else:
                    doc_offs = np.ascontiguousarray(self.doc_offsets, dtype=np.int32)
                    lib.fast_cpu_int8_doc_topk(
                        qc.ctypes.data,
                        qs_u16.ctypes.data,
                        dc.ctypes.data,
                        ds_u16.ctypes.data,
                        doc_offs.ctypes.data,
                        int(q_n),
                        int(self.num_docs),
                        int(self.dim),
                        int(_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        int(stage_k),
                        int(self.max_threads),
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                if use_f16_rerank:
                    out_idx, out_sc = self._rerank_candidates_fp16(
                        q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                    )
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        if self.doc_offsets is None and self.dense_vecs is not None and self.num_windows > 0:
            eff_be, lib = get_cpu_retrieval_lib(cpu_backend=self.cpu_backend, use_neon=self.use_neon)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                out_idx_dense: np.ndarray | None = None
                out_sc_dense: np.ndarray | None = None
                if self.dense_vecs.dtype == np.float16:
                    fp16_fn = getattr(_cpu_kernels, "search_fp16_topk", None)
                    if callable(fp16_fn):
                        out_idx_dense, out_sc_dense = fp16_fn(
                            q_trunc,
                            self.dense_vecs,
                            k=stage_k,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
                elif self.dense_vecs.dtype == np.float32:
                    fp32_fn = getattr(_cpu_kernels, "search_fp32_topk", None)
                    if callable(fp32_fn):
                        out_idx_dense, out_sc_dense = fp32_fn(
                            q_trunc,
                            self.dense_vecs,
                            k=stage_k,
                            use_neon=self.use_neon,
                            cpu_backend=self.cpu_backend,
                            max_threads=self.max_threads,
                        )
                if out_idx_dense is not None and out_sc_dense is not None:
                    if use_f16_rerank:
                        out_idx_dense, out_sc_dense = self._rerank_candidates_fp16(
                            q_trunc, out_idx_dense, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
                        )
                    return (out_idx_dense[0], out_sc_dense[0]) if was_1d else (out_idx_dense, out_sc_dense)

        scores = self.score_all(
            q_trunc,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            query_vector_space=query_vector_space,
        )
        out_idx = np.full((q_n, stage_k), -1, dtype=np.int32)
        out_sc = np.full((q_n, stage_k), -1e30, dtype=np.float32)
        doc_ids = np.arange(self.num_docs, dtype=np.int32)
        for qi in range(q_n):
            top_ids, top_vals = _exact_topk_row(scores[qi], doc_ids, eff_stage_k)
            n_fill = int(top_ids.size)
            if n_fill > 0:
                out_idx[qi, :n_fill] = top_ids
                out_sc[qi, :n_fill] = top_vals
        if use_f16_rerank:
            out_idx, out_sc = self._rerank_candidates_fp16(
                q_trunc, out_idx, int(k), eff_agg=eff_agg, eff_alpha=eff_alpha
            )
        return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

    @staticmethod
    def merge_partition_results(
        partitions: Sequence[tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[float], int]],
        *,
        k: int = 10,
        target_partition: int = -1,
        config: PoTASConfig | None = None,
        calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        dedup_policy: DedupPolicy = "prefer_target",
        assume_sorted: bool = True,
        update_state: bool = True,
        doc_id_maps: Sequence[np.ndarray | Sequence[int] | None] | None = None,
        return_details: bool = False,
    ) -> (
        tuple[np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, MultiMergedTopKResult | list[MultiMergedTopKResult]]
    ):
        """Merge mixed-generation partition search results via PoTAS Tail-Matched Calibration (`fs-p1ec`).

        Each element of ``partitions`` is ``(indices, scores, n_total)`` where ``indices`` and
        ``scores`` are 1D ``[M]`` (single query) or 2D ``[Q, M]`` (batched queries) and ``n_total``
        is the total eligible document count in that partition. Negative sentinel indices (such as
        ``-1`` padding from :meth:`search`) are stripped before optional ``doc_id_maps`` translation
        and PoTAS calibration.
        """
        eff_k = _validate_potas_int_arg(k, "k", min_value=1)
        if dedup_policy not in VALID_DEDUP_POLICIES:
            raise ValueError(
                f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
            )
        if isinstance(partitions, (str, bytes, bytearray)) or not isinstance(partitions, Sequence):
            raise TypeError("partitions must be a non-empty sequence of (indices, scores, n_total) tuples")
        n_parts = len(partitions)
        if n_parts == 0:
            raise ValueError("partitions must contain at least one partition")

        raw_tgt = _validate_potas_int_arg(target_partition, "target_partition")
        tgt = raw_tgt if raw_tgt >= 0 else n_parts + raw_tgt
        if not (0 <= tgt < n_parts):
            raise ValueError(
                f"target_partition={target_partition} out of range for {n_parts} partitions"
            )

        cal_map, eff_cfg = _resolve_partition_calibrators(calibrator, n_parts, tgt, config)

        if doc_id_maps is not None:
            if isinstance(doc_id_maps, (str, bytes, bytearray)) or not isinstance(doc_id_maps, Sequence):
                raise TypeError("doc_id_maps must be a sequence matching partitions length")
            if len(doc_id_maps) != n_parts:
                raise ValueError(
                    f"doc_id_maps length ({len(doc_id_maps)}) != partitions length ({n_parts})"
                )
            norm_maps: list[np.ndarray | None] = [
                _normalize_doc_id_map(m, name=f"doc_id_maps[{pid}]")
                for pid, m in enumerate(doc_id_maps)
            ]
        else:
            norm_maps = [None] * n_parts

        # Validate every partition tensor and doc_id_map bound upfront before touching any calibrator state.
        parsed_parts: list[tuple[np.ndarray, np.ndarray, int]] = []
        expected_ndim: int | None = None
        q_n: int = 1
        max_global_id = 0
        for pid, entry in enumerate(partitions):
            if isinstance(entry, (str, bytes, bytearray)) or not isinstance(entry, Sequence) or len(entry) != 3:
                raise ValueError(
                    f"partitions[{pid}] must be a (indices, scores, n_total) 3-tuple"
                )
            raw_ids, raw_sc, raw_n_tot = entry
            n_tot = _validate_potas_int_arg(raw_n_tot, f"partitions[{pid}][2]", min_value=0)
            ids_arr = _coerce_partition_indices_array(raw_ids, name=f"partitions[{pid}][0]")
            sc_arr = _coerce_partition_scores_array(raw_sc, name=f"partitions[{pid}][1]")
            if ids_arr.ndim not in (1, 2):
                raise ValueError(
                    f"partitions[{pid}] indices must be 1D or 2D, got shape {ids_arr.shape}"
                )
            if ids_arr.shape != sc_arr.shape:
                raise ValueError(
                    f"partitions[{pid}] indices shape {ids_arr.shape} != scores shape {sc_arr.shape}"
                )
            if expected_ndim is None:
                expected_ndim = ids_arr.ndim
                q_n = 1 if expected_ndim == 1 else int(ids_arr.shape[0])
            else:
                if ids_arr.ndim != expected_ndim:
                    raise ValueError(
                        f"partitions[{pid}] ndim ({ids_arr.ndim}) != partitions[0] ndim ({expected_ndim})"
                    )
                if expected_ndim == 2 and int(ids_arr.shape[0]) != q_n:
                    raise ValueError(
                        f"partitions[{pid}] batch size ({ids_arr.shape[0]}) != partitions[0] batch size ({q_n})"
                    )

            dmap = norm_maps[pid]
            if dmap is not None and dmap.size > 0:
                dm_max = int(dmap.max())
                if dm_max > max_global_id:
                    max_global_id = dm_max
            if ids_arr.size > 0:
                max_local = int(ids_arr.max())
                if dmap is not None:
                    if max_local >= int(dmap.size):
                        raise ValueError(
                            f"partitions[{pid}] local doc index {max_local} out of bounds for "
                            f"doc_id_maps[{pid}] of length {dmap.size}"
                        )
                elif max_local > max_global_id:
                    max_global_id = max_local

            ids_2d = ids_arr[None, :] if expected_ndim == 1 else ids_arr
            sc_2d = sc_arr[None, :] if expected_ndim == 1 else sc_arr
            parsed_parts.append((ids_2d, sc_2d, n_tot))

        was_1d = expected_ndim == 1
        out_id_dtype = np.int64 if max_global_id > _INT32_MAX else np.int32
        out_idx = np.full((q_n, eff_k), -1, dtype=out_id_dtype)
        out_sc = np.full((q_n, eff_k), np.float32(-1e30), dtype=np.float32)
        details_list: list[MultiMergedTopKResult] | None = [] if return_details else None

        if q_n == 0:
            if details_list is not None:
                return out_idx, out_sc, details_list
            return out_idx, out_sc

        fast_pair_stateless = cal_map is None and n_parts == 2 and tgt == 1
        fast_pair_calibrator = (
            cal_map is not None and n_parts == 2 and tgt == 1 and 0 in cal_map
        )

        for qi in range(q_n):
            q_ids_list: list[np.ndarray] = []
            q_sc_list: list[np.ndarray] = []
            q_ntot_list: list[int] = []
            for pid, (ids_2d, sc_2d, n_tot) in enumerate(parsed_parts):
                ci, cs = _strip_partition_sentinels(ids_2d[qi], sc_2d[qi], norm_maps[pid])
                q_ids_list.append(ci)
                q_sc_list.append(cs)
                q_ntot_list.append(n_tot)

            if fast_pair_stateless:
                pair_res: MergedTopKResult = potas_align_and_merge(
                    q_ids_list[0],
                    q_sc_list[0],
                    q_ntot_list[0],
                    q_ids_list[1],
                    q_sc_list[1],
                    q_ntot_list[1],
                    top_k=eff_k,
                    config=eff_cfg,
                    assume_sorted=assume_sorted,
                    dedup_policy=dedup_policy,
                )
                take = int(pair_res.indices.size)
                if take > 0:
                    out_idx[qi, :take] = pair_res.indices
                    out_sc[qi, :take] = pair_res.scores
                if details_list is not None:
                    tgt_cal = TailCalibrationParams(
                        slope=1.0,
                        intercept=0.0,
                        p_lo=0.0,
                        p_hi=0.0,
                        n_old=max(0, q_ntot_list[1]),
                        n_new=max(0, q_ntot_list[1]),
                        effective_tail_ranks=0.0,
                        used_fallback=False,
                    )
                    details_list.append(
                        MultiMergedTopKResult(
                            indices=pair_res.indices,
                            scores=pair_res.scores,
                            source_partition=pair_res.source_partition,
                            calibrations=(pair_res.calibration, tgt_cal),
                            target_partition=1,
                        )
                    )
            elif fast_pair_calibrator:
                assert cal_map is not None
                pair_res = cal_map[0].align_and_merge(
                    q_ids_list[0],
                    q_sc_list[0],
                    q_ntot_list[0],
                    q_ids_list[1],
                    q_sc_list[1],
                    q_ntot_list[1],
                    top_k=eff_k,
                    assume_sorted=assume_sorted,
                    update_state=bool(update_state),
                    dedup_policy=dedup_policy,
                )
                take = int(pair_res.indices.size)
                if take > 0:
                    out_idx[qi, :take] = pair_res.indices
                    out_sc[qi, :take] = pair_res.scores
                if details_list is not None:
                    tgt_cal = TailCalibrationParams(
                        slope=1.0,
                        intercept=0.0,
                        p_lo=0.0,
                        p_hi=0.0,
                        n_old=max(0, q_ntot_list[1]),
                        n_new=max(0, q_ntot_list[1]),
                        effective_tail_ranks=0.0,
                        used_fallback=False,
                    )
                    details_list.append(
                        MultiMergedTopKResult(
                            indices=pair_res.indices,
                            scores=pair_res.scores,
                            source_partition=pair_res.source_partition,
                            calibrations=(pair_res.calibration, tgt_cal),
                            target_partition=1,
                        )
                    )
            elif cal_map is None:
                multi_res = potas_align_and_merge_multi(
                    [
                        (q_ids_list[p], q_sc_list[p], q_ntot_list[p])
                        for p in range(n_parts)
                    ],
                    top_k=eff_k,
                    target_partition=tgt,
                    config=eff_cfg,
                    assume_sorted=assume_sorted,
                    dedup_policy=dedup_policy,
                )
                take = int(multi_res.indices.size)
                if take > 0:
                    out_idx[qi, :take] = multi_res.indices
                    out_sc[qi, :take] = multi_res.scores
                if details_list is not None:
                    details_list.append(multi_res)
            else:
                multi_res = _merge_multi_with_calibrators(
                    q_ids_list,
                    q_sc_list,
                    q_ntot_list,
                    top_k=eff_k,
                    target_partition=tgt,
                    config=eff_cfg,
                    cal_map=cal_map,
                    assume_sorted=assume_sorted,
                    update_state=bool(update_state),
                    dedup_policy=dedup_policy,
                )
                take = int(multi_res.indices.size)
                if take > 0:
                    out_idx[qi, :take] = multi_res.indices
                    out_sc[qi, :take] = multi_res.scores
                if details_list is not None:
                    details_list.append(multi_res)

        if details_list is not None:
            if was_1d:
                return out_idx[0], out_sc[0], details_list[0]
            return out_idx, out_sc, details_list
        return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

    @classmethod
    def search_partitions(
        cls,
        partitions: Sequence[Any],
        query_vecs: np.ndarray | Sequence[np.ndarray | Sequence[float]],
        k: int = 10,
        *,
        candidate_k: int | None = None,
        doc_id_maps: Sequence[np.ndarray | Sequence[int] | None] | None = None,
        target_partition: int = -1,
        potas_config: PoTASConfig | None = None,
        calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        dedup_policy: DedupPolicy = "prefer_target",
        update_state: bool = True,
        rerank_top_r: int = 256,
        rerank_top_f16: int = 64,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        query_vector_spaces: Sequence[str | None] | None = None,
        allow_ids: Any | None = None,
        allow_mask: Any | None = None,
        use_metal: bool | None = None,
        return_details: bool = False,
    ) -> (
        tuple[np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, MultiMergedTopKResult | list[MultiMergedTopKResult]]
    ):
        """Search ``P >= 1`` mixed-generation partition indexes and merge via PoTAS (`fs-p1ec`).

        Supports heterogeneous embedding dimensions/models across shards via per-partition
        ``query_vecs`` (e.g. ``[q_old_384d, q_new_768d]``) or shared ``query_vecs`` (e.g. MRL
        ``256d -> 768d``), global or per-partition ``allow_ids`` / ``allow_mask`` filtering with
        exact filtered exceedance population counts, and streaming EMA reuse via ``calibrator``.
        """
        eff_k = _validate_potas_int_arg(k, "k", min_value=1)
        eff_cand_k = (
            max(eff_k, _validate_potas_int_arg(candidate_k, "candidate_k", min_value=1))
            if candidate_k is not None
            else max(eff_k, 200)
        )
        if dedup_policy not in VALID_DEDUP_POLICIES:
            raise ValueError(
                f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
            )
        if isinstance(partitions, (str, bytes, bytearray)) or not isinstance(partitions, Sequence):
            raise TypeError("partitions must be a non-empty sequence of retrieval indexes")
        n_parts = len(partitions)
        if n_parts == 0:
            raise ValueError("partitions must contain at least one index")

        unwrapped_parts: list[Any] = []
        for pid, raw_p in enumerate(partitions):
            p_obj = raw_p
            if not hasattr(p_obj, "num_docs") and hasattr(p_obj, "index") and hasattr(p_obj.index, "num_docs"):
                p_obj = p_obj.index
            if not hasattr(p_obj, "num_docs") or (
                not callable(getattr(p_obj, "search", None))
                and not callable(getattr(p_obj, "search_dense", None))
                and not callable(getattr(p_obj, "search_maxsim", None))
            ):
                raise TypeError(
                    f"partitions[{pid}] of type {type(raw_p).__name__!r} must expose .num_docs and .search()/.search_dense()/.search_maxsim()"
                )
            unwrapped_parts.append(p_obj)

        raw_tgt = _validate_potas_int_arg(target_partition, "target_partition")
        tgt = raw_tgt if raw_tgt >= 0 else n_parts + raw_tgt
        if not (0 <= tgt < n_parts):
            raise ValueError(
                f"target_partition={target_partition} out of range for {n_parts} partitions"
            )
        _resolve_partition_calibrators(calibrator, n_parts, tgt, potas_config)

        if doc_id_maps is not None:
            if isinstance(doc_id_maps, (str, bytes, bytearray)) or not isinstance(doc_id_maps, Sequence):
                raise TypeError("doc_id_maps must be a sequence matching partitions length")
            if len(doc_id_maps) != n_parts:
                raise ValueError(
                    f"doc_id_maps length ({len(doc_id_maps)}) != partitions length ({n_parts})"
                )
            norm_maps: list[np.ndarray | None] = [
                _normalize_doc_id_map(
                    m,
                    expected_len=int(unwrapped_parts[pid].num_docs),
                    name=f"doc_id_maps[{pid}]",
                )
                for pid, m in enumerate(doc_id_maps)
            ]
        else:
            norm_maps = [None] * n_parts

        if query_vector_spaces is not None:
            if isinstance(query_vector_spaces, (str, bytes, bytearray)) or not isinstance(
                query_vector_spaces, Sequence
            ):
                raise TypeError("query_vector_spaces must be a sequence matching partitions length")
            if len(query_vector_spaces) != n_parts:
                raise ValueError(
                    f"query_vector_spaces length ({len(query_vector_spaces)}) != partitions length ({n_parts})"
                )
            eff_qvs: list[str | None] = list(query_vector_spaces)
        else:
            eff_qvs = [None] * n_parts

        part_queries, was_1d, q_n = _normalize_partition_queries(query_vecs, n_parts)
        local_masks, n_eff_list = _resolve_partition_filters(
            unwrapped_parts, norm_maps, allow_ids=allow_ids, allow_mask=allow_mask
        )

        # Fail closed on vector_space / query dim / filter support even if q_n == 0 or n_eff == 0.
        for pid, (part_obj, q_p, qvs_p, lmask_p) in enumerate(
            zip(unwrapped_parts, part_queries, eff_qvs, local_masks, strict=True)
        ):
            validate_vector_space_match(
                getattr(part_obj, "vector_space", None),
                qvs_p,
                context=f"partitions[{pid}]",
            )
            if lmask_p is not None and not _partition_supports_filter(part_obj):
                raise TypeError(
                    f"partitions[{pid}] of type {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                )
            if isinstance(part_obj, CompactRetrievalIndex):
                part_obj._prepare_queries(q_p, query_vector_space=qvs_p)

        has_i64_ids = any(
            dm is not None and dm.size > 0 and int(dm.max()) > _INT32_MAX for dm in norm_maps
        ) or any(
            isinstance(getattr(p, "doc_ids_i64", None), np.ndarray)
            and getattr(p, "doc_ids_i64").size > 0
            and int(getattr(p, "doc_ids_i64").max()) > _INT32_MAX
            for p in unwrapped_parts
        )
        if q_n == 0:
            empty_id_dtype = np.int64 if has_i64_ids else np.int32
            empty_i = np.empty((0, eff_k), dtype=empty_id_dtype)
            empty_s = np.empty((0, eff_k), dtype=np.float32)
            if return_details:
                return empty_i, empty_s, []
            return empty_i, empty_s

        part_results: list[tuple[np.ndarray, np.ndarray, int]] = []
        for part_obj, q_p, qvs_p, lmask_p, n_eff in zip(
            unwrapped_parts, part_queries, eff_qvs, local_masks, n_eff_list, strict=True
        ):
            if n_eff == 0:
                part_results.append(
                    (
                        np.empty((q_n, 0), dtype=np.int32),
                        np.empty((q_n, 0), dtype=np.float32),
                        0,
                    )
                )
                continue
            k_p = min(eff_cand_k, n_eff)
            eff_lmask = None if (lmask_p is not None and n_eff == int(part_obj.num_docs)) else lmask_p
            p_idx, p_sc = _search_single_partition_index(
                part_obj,
                q_p,
                k=k_p,
                rerank_top_r=max(int(rerank_top_r), k_p),
                rerank_top_f16=rerank_top_f16,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                query_vector_space=qvs_p,
                allow_mask=eff_lmask,
                use_metal=use_metal,
            )
            part_results.append((p_idx, p_sc, n_eff))

        merged = cls.merge_partition_results(
            part_results,
            k=eff_k,
            target_partition=tgt,
            config=potas_config,
            calibrator=calibrator,
            dedup_policy=dedup_policy,
            assume_sorted=True,
            update_state=update_state,
            doc_id_maps=norm_maps,
            return_details=return_details,
        )
        if return_details:
            m_idx, m_sc, m_det = merged  # type: ignore[misc]
            if has_i64_ids and m_idx.dtype != np.int64:
                m_idx = m_idx.astype(np.int64, copy=False)
            return (m_idx[0], m_sc[0], m_det[0]) if was_1d else (m_idx, m_sc, m_det)
        m_idx, m_sc = merged  # type: ignore[misc]
        if has_i64_ids and m_idx.dtype != np.int64:
            m_idx = m_idx.astype(np.int64, copy=False)
        return (m_idx[0], m_sc[0]) if was_1d else (m_idx, m_sc)


_INT32_MAX: int = int(np.iinfo(np.int32).max)


def _validate_potas_int_arg(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _normalize_doc_id_map(
    doc_id_map: Any,
    *,
    expected_len: int | None = None,
    max_global_id: int | None = None,
    name: str = "doc_id_map",
) -> np.ndarray | None:
    if doc_id_map is None:
        return None
    if isinstance(doc_id_map, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1D integer sequence or ndarray, not {type(doc_id_map).__name__}")
    if isinstance(doc_id_map, np.ndarray):
        arr = doc_id_map
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must contain integer doc IDs, got dtype={arr.dtype}")
        out = np.ascontiguousarray(arr, dtype=np.int64)
    elif isinstance(doc_id_map, Sequence):
        if len(doc_id_map) == 0:
            out = np.empty((0,), dtype=np.int64)
        else:
            for item in doc_id_map:
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                    raise ValueError(f"{name} must contain integer doc IDs, got {item!r}")
            out = np.asarray(doc_id_map, dtype=np.int64)
    else:
        raise TypeError(f"{name} must be a 1D integer sequence or ndarray, got {type(doc_id_map).__name__}")

    if expected_len is not None and int(out.shape[0]) != int(expected_len):
        raise ValueError(f"{name} length ({out.shape[0]}) != expected partition num_docs ({expected_len})")
    if out.size > 0:
        if int(out.min()) < 0:
            raise ValueError(f"{name} must contain non-negative integer doc IDs, got min={int(out.min())}")
        if max_global_id is not None and int(out.max()) >= int(max_global_id):
            raise ValueError(
                f"{name} contains doc ID {int(out.max())} >= max_global_id ({max_global_id})"
            )
    return out


def _contains_bool_element(seq: Sequence[Any]) -> bool:
    for item in seq:
        if isinstance(item, (bool, np.bool_)):
            return True
        if isinstance(item, np.ndarray):
            if item.dtype == np.bool_:
                return True
            continue
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            if _contains_bool_element(item):
                return True
    return False


def _coerce_partition_indices_array(raw_ids: Any, *, name: str) -> np.ndarray:
    if isinstance(raw_ids, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1D or 2D integer array/sequence, not {type(raw_ids).__name__}")
    if isinstance(raw_ids, np.ndarray):
        if raw_ids.dtype == np.bool_ or not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError(f"{name} must have integer dtype, got {raw_ids.dtype}")
        return np.asarray(raw_ids, dtype=np.int64)
    if isinstance(raw_ids, Sequence):
        if len(raw_ids) == 0:
            return np.empty((0,), dtype=np.int64)
        if _contains_bool_element(raw_ids):
            raise ValueError(f"{name} must contain integer doc IDs, not booleans")
        arr = np.asarray(raw_ids)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.int64)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must contain integer doc IDs, got dtype={arr.dtype}")
        return np.asarray(arr, dtype=np.int64)
    raise TypeError(f"{name} must be a 1D or 2D integer array/sequence, got {type(raw_ids).__name__}")


def _coerce_partition_scores_array(raw_sc: Any, *, name: str) -> np.ndarray:
    if isinstance(raw_sc, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1D or 2D numeric array/sequence, not {type(raw_sc).__name__}")
    if isinstance(raw_sc, np.ndarray):
        if raw_sc.dtype == np.bool_ or not (
            np.issubdtype(raw_sc.dtype, np.floating) or np.issubdtype(raw_sc.dtype, np.integer)
        ):
            raise ValueError(f"{name} must have numeric dtype, got {raw_sc.dtype}")
        return np.asarray(raw_sc, dtype=np.float64)
    if isinstance(raw_sc, Sequence):
        if len(raw_sc) == 0:
            return np.empty((0,), dtype=np.float64)
        if _contains_bool_element(raw_sc):
            raise ValueError(f"{name} must contain numeric scores, not booleans")
        arr = np.asarray(raw_sc)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.float64)
        if arr.dtype == np.bool_ or not (
            np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(f"{name} must contain numeric scores, got dtype={arr.dtype}")
        return np.asarray(arr, dtype=np.float64)
    raise TypeError(f"{name} must be a 1D or 2D numeric array/sequence, got {type(raw_sc).__name__}")


def _resolve_partition_calibrators(
    calibrator: Any,
    n_parts: int,
    tgt: int,
    config: PoTASConfig | None,
) -> tuple[dict[int, PoTASCalibrator] | None, PoTASConfig | None]:
    if config is not None and not isinstance(config, PoTASConfig):
        raise TypeError(f"potas_config/config must be PoTASConfig or None, got {type(config).__name__}")
    if calibrator is None:
        return None, config

    if isinstance(calibrator, PoTASCalibrator):
        if n_parts != 2:
            raise ValueError(
                f"A single PoTASCalibrator requires exactly 2 partitions, got {n_parts}; "
                "pass a sequence or mapping of per-partition PoTASCalibrator instances"
            )
        if config is not None and config != calibrator.config:
            raise ValueError(
                "Conflicting potas_config/config and calibrator.config; omit config or pass matching PoTASConfig"
            )
        src_pid = 1 - tgt
        return {src_pid: calibrator}, config

    cal_map: dict[int, PoTASCalibrator] = {}
    if isinstance(calibrator, Mapping):
        seen_keys: set[int] = set()
        for raw_pid, cal_obj in calibrator.items():
            pid_i = _validate_potas_int_arg(raw_pid, "calibrator key")
            pid = pid_i if pid_i >= 0 else n_parts + pid_i
            if not (0 <= pid < n_parts):
                raise ValueError(
                    f"calibrator partition key {raw_pid!r} out of range for {n_parts} partitions"
                )
            if pid in seen_keys:
                raise ValueError(f"Duplicate calibrator entry for partition {pid}")
            seen_keys.add(pid)
            if cal_obj is None:
                continue
            if not isinstance(cal_obj, PoTASCalibrator):
                raise TypeError(
                    f"calibrator[{raw_pid!r}] must be PoTASCalibrator or None, got {type(cal_obj).__name__}"
                )
            if pid == tgt:
                raise ValueError(f"Cannot assign a PoTASCalibrator to target_partition={tgt}")
            if config is not None and config != cal_obj.config:
                raise ValueError(
                    f"Conflicting potas_config/config and calibrator[{raw_pid!r}].config"
                )
            cal_map[pid] = cal_obj
        return (cal_map if cal_map else None), config

    if isinstance(calibrator, Sequence) and not isinstance(calibrator, (str, bytes, bytearray)):
        if len(calibrator) != n_parts:
            raise ValueError(
                f"calibrator sequence length ({len(calibrator)}) != partitions length ({n_parts})"
            )
        for pid, cal_obj in enumerate(calibrator):
            if cal_obj is None:
                continue
            if not isinstance(cal_obj, PoTASCalibrator):
                raise TypeError(
                    f"calibrator[{pid}] must be PoTASCalibrator or None, got {type(cal_obj).__name__}"
                )
            if pid == tgt:
                raise ValueError(f"Cannot assign a PoTASCalibrator to target_partition={tgt}")
            if config is not None and config != cal_obj.config:
                raise ValueError(
                    f"Conflicting potas_config/config and calibrator[{pid}].config"
                )
            cal_map[pid] = cal_obj
        return (cal_map if cal_map else None), config

    raise TypeError(
        f"calibrator must be PoTASCalibrator, sequence/mapping of PoTASCalibrator, or None, got {type(calibrator).__name__}"
    )


def _strip_partition_sentinels(
    idx_row: np.ndarray,
    sc_row: np.ndarray,
    doc_id_map: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if idx_row.size > 0 and int(idx_row.min()) < 0:
        valid = idx_row >= 0
        idx_row = idx_row[valid]
        sc_row = sc_row[valid]
    if doc_id_map is not None and idx_row.size > 0:
        idx_row = doc_id_map[idx_row]
    return idx_row, sc_row


def _merge_multi_with_calibrators(
    part_ids: list[np.ndarray],
    part_scores: list[np.ndarray],
    part_totals: list[int],
    *,
    top_k: int,
    target_partition: int,
    config: PoTASConfig | None,
    cal_map: Mapping[int, PoTASCalibrator],
    assume_sorted: bool,
    update_state: bool,
    dedup_policy: DedupPolicy,
) -> MultiMergedTopKResult:
    cleaned: list[tuple[np.ndarray, np.ndarray]] = [
        _sanitize_sorted_candidates(ci, cs, assume_sorted=assume_sorted)
        for ci, cs in zip(part_ids, part_scores, strict=True)
    ]
    tgt_ids, tgt_sc = cleaned[target_partition]
    tgt_n = part_totals[target_partition]
    aligned_ids: list[np.ndarray] = []
    aligned_scores: list[np.ndarray] = []
    tags: list[int] = []
    cals: list[TailCalibrationParams] = []

    for pid, ((ci, cs), n_tot) in enumerate(zip(cleaned, part_totals, strict=True)):
        if pid == target_partition:
            cal = TailCalibrationParams(
                slope=1.0,
                intercept=0.0,
                p_lo=0.0,
                p_hi=0.0,
                n_old=max(0, n_tot),
                n_new=max(0, tgt_n),
                effective_tail_ranks=0.0,
                used_fallback=False,
            )
            aligned_scores.append(cs.astype(np.float32, copy=False))
        else:
            cal_obj = cal_map.get(pid)
            if cal_obj is not None:
                step_res = cal_obj.align_and_merge(
                    ci,
                    cs,
                    n_tot,
                    tgt_ids,
                    tgt_sc,
                    tgt_n,
                    top_k=0,
                    assume_sorted=True,
                    update_state=update_state,
                    dedup_policy=dedup_policy,
                )
                cal = step_res.calibration
            else:
                cal = fit_potas_tail_calibration(cs, n_tot, tgt_sc, tgt_n, config=config)
            aligned_scores.append(cal.apply(cs))
        aligned_ids.append(ci)
        tags.append(pid)
        cals.append(cal)

    out_ids, out_sc, out_src = _merge_calibrated_lists(
        aligned_ids,
        aligned_scores,
        tags,
        top_k=top_k,
        target_tag=target_partition,
        dedup_policy=dedup_policy,
    )
    return MultiMergedTopKResult(
        indices=out_ids,
        scores=out_sc,
        source_partition=out_src,
        calibrations=tuple(cals),
        target_partition=target_partition,
    )


def _normalize_partition_queries(
    query_vecs: Any,
    n_parts: int,
) -> tuple[list[np.ndarray], bool, int]:
    if isinstance(query_vecs, np.ndarray):
        if query_vecs.ndim == 1:
            q2 = query_vecs[None, :]
            return [q2] * n_parts, True, 1
        if query_vecs.ndim == 2:
            return [query_vecs] * n_parts, False, int(query_vecs.shape[0])
        raise ValueError(f"query_vecs must be 1D or 2D, got shape {query_vecs.shape}")

    if isinstance(query_vecs, (str, bytes, bytearray)) or not isinstance(query_vecs, Sequence):
        raise TypeError(f"query_vecs must be an ndarray or sequence of ndarrays, got {type(query_vecs).__name__}")
    if len(query_vecs) == 0:
        raise ValueError("query_vecs must not be empty")

    if all(
        isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_))
        for x in query_vecs
    ):
        q1 = np.asarray(query_vecs, dtype=np.float32)
        return [q1[None, :]] * n_parts, True, 1

    if len(query_vecs) != n_parts:
        raise ValueError(
            f"Per-partition query_vecs length ({len(query_vecs)}) != partitions length ({n_parts})"
        )

    out_qs: list[np.ndarray] = []
    expected_ndim: int | None = None
    q_n: int = 1
    for pid, raw_q in enumerate(query_vecs):
        q_arr = np.asarray(raw_q)
        if q_arr.ndim not in (1, 2):
            raise ValueError(f"query_vecs[{pid}] must be 1D or 2D, got shape {q_arr.shape}")
        if expected_ndim is None:
            expected_ndim = q_arr.ndim
            q_n = 1 if expected_ndim == 1 else int(q_arr.shape[0])
        else:
            if q_arr.ndim != expected_ndim:
                raise ValueError(
                    f"query_vecs[{pid}] ndim ({q_arr.ndim}) != query_vecs[0] ndim ({expected_ndim})"
                )
            if expected_ndim == 2 and int(q_arr.shape[0]) != q_n:
                raise ValueError(
                    f"query_vecs[{pid}] batch size ({q_arr.shape[0]}) != query_vecs[0] batch size ({q_n})"
                )
        out_qs.append(q_arr[None, :] if expected_ndim == 1 else q_arr)
    return out_qs, (expected_ndim == 1), q_n


def _resolve_partition_filters(
    partitions: Sequence[Any],
    doc_id_maps: Sequence[np.ndarray | None],
    *,
    allow_ids: Any | None,
    allow_mask: Any | None,
) -> tuple[list[np.ndarray | None], list[int]]:
    n_parts = len(partitions)
    if allow_ids is not None and allow_mask is not None:
        raise ValueError("Specify at most one of allow_ids or allow_mask, not both")
    if allow_ids is None and allow_mask is None:
        return [None] * n_parts, [int(p.num_docs) for p in partitions]

    local_masks: list[np.ndarray | None] = []
    n_eff_list: list[int] = []

    if allow_mask is not None:
        is_per_part_mask = (
            isinstance(allow_mask, (list, tuple))
            and not (len(allow_mask) > 0 and all(isinstance(x, (bool, np.bool_)) for x in allow_mask))
        )
        if is_per_part_mask:
            if len(allow_mask) != n_parts:
                raise ValueError(
                    f"Per-partition allow_mask length ({len(allow_mask)}) != partitions length ({n_parts})"
                )
            for pid, (part_obj, raw_m) in enumerate(zip(partitions, allow_mask, strict=True)):
                n_p = int(part_obj.num_docs)
                if raw_m is None:
                    local_masks.append(None)
                    n_eff_list.append(n_p)
                    continue
                m_arr = np.asarray(raw_m)
                if m_arr.dtype != np.bool_ or m_arr.ndim != 1 or int(m_arr.shape[0]) != n_p:
                    raise ValueError(
                        f"allow_mask[{pid}] must be a 1D bool array of length {n_p}, "
                        f"got shape={m_arr.shape}, dtype={m_arr.dtype}"
                    )
                local_masks.append(np.ascontiguousarray(m_arr, dtype=np.bool_))
                n_eff_list.append(int(np.count_nonzero(m_arr)))
            return local_masks, n_eff_list

        g_mask = np.asarray(allow_mask)
        if g_mask.dtype != np.bool_ or g_mask.ndim != 1:
            raise ValueError(
                f"allow_mask must be a 1D bool array, got shape={g_mask.shape}, dtype={g_mask.dtype}"
            )
        g_len = int(g_mask.shape[0])
        for pid, (part_obj, dmap) in enumerate(zip(partitions, doc_id_maps, strict=True)):
            n_p = int(part_obj.num_docs)
            part_native_ids = getattr(part_obj, "doc_ids_i64", None)
            if dmap is not None:
                if dmap.size == 0:
                    lm = np.empty((0,), dtype=np.bool_)
                else:
                    max_id = int(dmap.max())
                    if max_id >= g_len:
                        raise ValueError(
                            f"Global allow_mask length ({g_len}) is smaller than max doc_id_maps[{pid}] ({max_id})"
                        )
                    lm = np.ascontiguousarray(g_mask[dmap], dtype=np.bool_)
            elif (
                isinstance(part_native_ids, np.ndarray)
                and part_native_ids.ndim == 1
                and int(part_native_ids.shape[0]) == n_p
            ):
                if n_p == 0:
                    lm = np.empty((0,), dtype=np.bool_)
                else:
                    min_id = int(part_native_ids.min())
                    max_id = int(part_native_ids.max())
                    if min_id < 0 or max_id >= g_len:
                        raise ValueError(
                            f"Global allow_mask length ({g_len}) cannot index partitions[{pid}].doc_ids_i64 "
                            f"(range [{min_id}, {max_id}])"
                        )
                    lm = np.ascontiguousarray(g_mask[part_native_ids], dtype=np.bool_)
            else:
                if g_len != n_p:
                    raise ValueError(
                        f"allow_mask length ({g_len}) != partitions[{pid}].num_docs ({n_p}); "
                        "provide doc_id_maps or per-partition allow_mask"
                    )
                lm = np.ascontiguousarray(g_mask, dtype=np.bool_)
            local_masks.append(lm)
            n_eff_list.append(int(np.count_nonzero(lm)))
        return local_masks, n_eff_list

    assert allow_ids is not None
    if isinstance(allow_ids, np.ndarray) and allow_ids.dtype == np.bool_:
        return _resolve_partition_filters(partitions, doc_id_maps, allow_ids=None, allow_mask=allow_ids)

    is_per_part_ids = (
        isinstance(allow_ids, (list, tuple))
        and len(allow_ids) > 0
        and any(x is None or isinstance(x, (set, frozenset, list, tuple, np.ndarray)) for x in allow_ids)
    )
    if is_per_part_ids:
        if len(allow_ids) != n_parts:
            raise ValueError(
                f"Per-partition allow_ids length ({len(allow_ids)}) != partitions length ({n_parts})"
            )
        for pid, (part_obj, dmap, raw_ids) in enumerate(
            zip(partitions, doc_id_maps, allow_ids, strict=True)
        ):
            n_p = int(part_obj.num_docs)
            if raw_ids is None:
                local_masks.append(None)
                n_eff_list.append(n_p)
                continue
            part_native_ids = getattr(part_obj, "doc_ids_i64", None)
            has_native_ids = (
                dmap is None
                and isinstance(part_native_ids, np.ndarray)
                and part_native_ids.ndim == 1
                and int(part_native_ids.shape[0]) == n_p
            )
            if has_native_ids:
                if isinstance(raw_ids, (str, bytes, bytearray)):
                    raise TypeError(
                        f"allow_ids[{pid}] must be an iterable of integer doc IDs or boolean ndarray, "
                        f"not {type(raw_ids).__name__}"
                    )
                if isinstance(raw_ids, np.ndarray):
                    raw_arr_p = raw_ids
                elif isinstance(raw_ids, (set, frozenset)):
                    raw_arr_p = np.asarray(list(raw_ids)) if raw_ids else np.empty((0,), dtype=np.int64)
                elif isinstance(raw_ids, Sequence):
                    raw_arr_p = np.asarray(raw_ids) if len(raw_ids) > 0 else np.empty((0,), dtype=np.int64)
                elif isinstance(raw_ids, Iterable):
                    vals_p = list(raw_ids)
                    raw_arr_p = np.asarray(vals_p) if vals_p else np.empty((0,), dtype=np.int64)
                else:
                    raise TypeError(
                        f"allow_ids[{pid}] must be an iterable of integer doc IDs or boolean ndarray, "
                        f"got {type(raw_ids).__name__}"
                    )
                if raw_arr_p.dtype == np.bool_:
                    _, allowed_local = _resolve_allow_filter(None, raw_arr_p, n_p)
                    assert allowed_local is not None
                    lm = np.zeros((n_p,), dtype=np.bool_)
                    if allowed_local.size > 0:
                        lm[allowed_local] = True
                    local_masks.append(lm)
                    n_eff_list.append(int(allowed_local.size))
                    continue
                if raw_arr_p.ndim > 1:
                    raise ValueError(f"allow_ids[{pid}] must be 1D, got shape {raw_arr_p.shape}")
                if raw_arr_p.size > 0 and not np.issubdtype(raw_arr_p.dtype, np.integer):
                    raise ValueError(
                        f"allow_ids[{pid}] must contain integers or booleans, got dtype={raw_arr_p.dtype}"
                    )
                valid_p = (
                    np.unique(raw_arr_p.astype(np.int64, copy=False)[raw_arr_p >= 0])
                    if raw_arr_p.size > 0
                    else np.empty((0,), dtype=np.int64)
                )
                lm = (
                    np.ascontiguousarray(np.isin(part_native_ids, valid_p), dtype=np.bool_)
                    if (n_p > 0 and valid_p.size > 0)
                    else np.zeros((n_p,), dtype=np.bool_)
                )
                local_masks.append(lm)
                n_eff_list.append(int(np.count_nonzero(lm)))
                continue
            _, allowed_local = _resolve_allow_filter(raw_ids, None, n_p)
            assert allowed_local is not None
            lm = np.zeros((n_p,), dtype=np.bool_)
            if allowed_local.size > 0:
                lm[allowed_local] = True
            local_masks.append(lm)
            n_eff_list.append(int(allowed_local.size))
        return local_masks, n_eff_list

    # Global allow_ids across all partitions
    if isinstance(allow_ids, (str, bytes, bytearray)):
        raise TypeError(f"allow_ids must be an iterable of integer doc IDs, not {type(allow_ids).__name__}")
    if isinstance(allow_ids, np.ndarray):
        raw_arr = allow_ids
    elif isinstance(allow_ids, (set, frozenset)):
        raw_arr = np.asarray(list(allow_ids)) if allow_ids else np.empty((0,), dtype=np.int64)
    elif isinstance(allow_ids, Sequence):
        raw_arr = np.asarray(allow_ids) if len(allow_ids) > 0 else np.empty((0,), dtype=np.int64)
    elif isinstance(allow_ids, Iterable):
        vals = list(allow_ids)
        raw_arr = np.asarray(vals) if vals else np.empty((0,), dtype=np.int64)
    else:
        raise TypeError(
            f"allow_ids must be an iterable of integer doc IDs or boolean ndarray, got {type(allow_ids).__name__}"
        )

    if raw_arr.dtype == np.bool_:
        return _resolve_partition_filters(partitions, doc_id_maps, allow_ids=None, allow_mask=raw_arr)
    if raw_arr.ndim > 1:
        raise ValueError(f"allow_ids must be 1D, got shape {raw_arr.shape}")
    if raw_arr.size > 0 and not np.issubdtype(raw_arr.dtype, np.integer):
        raise ValueError(f"allow_ids must contain integers or booleans, got dtype={raw_arr.dtype}")

    valid_global = (
        np.unique(raw_arr.astype(np.int64, copy=False)[raw_arr >= 0])
        if raw_arr.size > 0
        else np.empty((0,), dtype=np.int64)
    )
    for part_obj, dmap in zip(partitions, doc_id_maps, strict=True):
        n_p = int(part_obj.num_docs)
        part_native_ids = getattr(part_obj, "doc_ids_i64", None)
        if n_p == 0 or valid_global.size == 0:
            lm = np.zeros((n_p,), dtype=np.bool_)
        elif dmap is not None:
            lm = np.ascontiguousarray(np.isin(dmap, valid_global), dtype=np.bool_)
        elif (
            isinstance(part_native_ids, np.ndarray)
            and part_native_ids.ndim == 1
            and int(part_native_ids.shape[0]) == n_p
        ):
            lm = np.ascontiguousarray(np.isin(part_native_ids, valid_global), dtype=np.bool_)
        else:
            in_range = valid_global[valid_global < n_p]
            lm = np.zeros((n_p,), dtype=np.bool_)
            if in_range.size > 0:
                lm[in_range] = True
        local_masks.append(lm)
        n_eff_list.append(int(np.count_nonzero(lm)))
    return local_masks, n_eff_list


def _partition_supports_filter(part_obj: Any) -> bool:
    if isinstance(part_obj, CompactRetrievalIndex):
        return True
    search_fn = getattr(part_obj, "search", None)
    if callable(search_fn):
        return _fn_accepts_kwarg(search_fn, "allow_mask") or _fn_accepts_kwarg(search_fn, "allow_ids")
    if bool(getattr(part_obj, "is_multi_vector", False)):
        search_maxsim_fn = getattr(part_obj, "search_maxsim", None)
        if callable(search_maxsim_fn):
            return _fn_accepts_kwarg(search_maxsim_fn, "allow_mask") or _fn_accepts_kwarg(
                search_maxsim_fn, "allow_ids"
            )
    search_dense_fn = getattr(part_obj, "search_dense", None)
    if callable(search_dense_fn):
        return _fn_accepts_kwarg(search_dense_fn, "allow_mask") or _fn_accepts_kwarg(
            search_dense_fn, "allow_ids"
        )
    return False


def _search_single_partition_index(
    part_obj: Any,
    q_2d: np.ndarray,
    *,
    k: int,
    rerank_top_r: int,
    rerank_top_f16: int,
    agg: WindowAgg | None,
    hybrid_alpha: float | None,
    query_vector_space: str | None,
    allow_mask: np.ndarray | None,
    use_metal: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(part_obj, CompactRetrievalIndex):
        return part_obj.search(
            q_2d,
            k=k,
            rerank_top_r=rerank_top_r,
            rerank_top_f16=rerank_top_f16,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            query_vector_space=query_vector_space,
            allow_mask=allow_mask,
        )

    search_fn = getattr(part_obj, "search", None)
    if callable(search_fn):
        is_ivf_search = _fn_accepts_kwarg(search_fn, "top_k") and not _fn_accepts_kwarg(search_fn, "k")
        if is_ivf_search:
            kw_ivf: dict[str, Any] = {"top_k": k}
            if _fn_accepts_kwarg(search_fn, "rerank_k"):
                kw_ivf["rerank_k"] = max(int(k), min(int(rerank_top_r), max(120, int(k))))
            if _fn_accepts_kwarg(search_fn, "cpu_backend"):
                idx_cpu_be = getattr(part_obj, "cpu_backend", None)
                if isinstance(idx_cpu_be, str) and idx_cpu_be and idx_cpu_be != "auto":
                    kw_ivf["cpu_backend"] = idx_cpu_be
            if query_vector_space is not None and _fn_accepts_kwarg(search_fn, "query_vector_space"):
                kw_ivf["query_vector_space"] = query_vector_space
            if allow_mask is not None:
                if _fn_accepts_kwarg(search_fn, "allow_mask"):
                    kw_ivf["allow_mask"] = allow_mask
                elif _fn_accepts_kwarg(search_fn, "allow_ids"):
                    part_native_ids = getattr(part_obj, "doc_ids_i64", None)
                    if (
                        isinstance(part_native_ids, np.ndarray)
                        and part_native_ids.ndim == 1
                        and int(part_native_ids.shape[0]) == int(allow_mask.shape[0])
                    ):
                        kw_ivf["allow_ids"] = part_native_ids[allow_mask].astype(np.int64, copy=False)
                    else:
                        kw_ivf["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                else:
                    raise TypeError(
                        f"Partition index {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                    )
            scs, ids = search_fn(q_2d, **kw_ivf)
        else:
            kw: dict[str, Any] = {"k": k}
            if _fn_accepts_kwarg(search_fn, "rerank_top_r"):
                kw["rerank_top_r"] = rerank_top_r
            if _fn_accepts_kwarg(search_fn, "rerank_top_f16"):
                kw["rerank_top_f16"] = rerank_top_f16
            if _fn_accepts_kwarg(search_fn, "cpu_backend"):
                idx_cpu_be = getattr(part_obj, "cpu_backend", None)
                if isinstance(idx_cpu_be, str) and idx_cpu_be and idx_cpu_be != "auto":
                    kw["cpu_backend"] = idx_cpu_be
            if agg is not None and _fn_accepts_kwarg(search_fn, "agg"):
                kw["agg"] = agg
            if hybrid_alpha is not None and _fn_accepts_kwarg(search_fn, "hybrid_alpha"):
                kw["hybrid_alpha"] = hybrid_alpha
            if query_vector_space is not None and _fn_accepts_kwarg(search_fn, "query_vector_space"):
                kw["query_vector_space"] = query_vector_space
            if use_metal is not None and _fn_accepts_kwarg(search_fn, "use_metal"):
                kw["use_metal"] = use_metal
            if allow_mask is not None:
                if _fn_accepts_kwarg(search_fn, "allow_mask"):
                    kw["allow_mask"] = allow_mask
                elif _fn_accepts_kwarg(search_fn, "allow_ids"):
                    kw["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                else:
                    raise TypeError(
                        f"Partition index {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                    )
            ids, scs = search_fn(q_2d, **kw)
    elif bool(getattr(part_obj, "is_multi_vector", False)) and callable(
        getattr(part_obj, "search_maxsim", None)
    ):
        search_maxsim_fn = part_obj.search_maxsim
        q_ms = q_2d[:, None, :] if q_2d.ndim == 2 else q_2d
        kw_ms: dict[str, Any] = {"k": k}
        if _fn_accepts_kwarg(search_maxsim_fn, "rerank_top_r"):
            kw_ms["rerank_top_r"] = rerank_top_r
        if query_vector_space is not None and _fn_accepts_kwarg(search_maxsim_fn, "query_vector_space"):
            kw_ms["query_vector_space"] = query_vector_space
        if use_metal is not None and _fn_accepts_kwarg(search_maxsim_fn, "use_metal"):
            kw_ms["use_metal"] = use_metal
        if allow_mask is not None:
            if _fn_accepts_kwarg(search_maxsim_fn, "allow_mask"):
                kw_ms["allow_mask"] = allow_mask
            elif _fn_accepts_kwarg(search_maxsim_fn, "allow_ids"):
                kw_ms["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
            else:
                raise TypeError(
                    f"Partition index {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                )
        ids, scs = search_maxsim_fn(q_ms, **kw_ms)
    else:
        search_dense_fn = getattr(part_obj, "search_dense", None)
        if not callable(search_dense_fn):
            raise TypeError(
                f"Partition index {type(part_obj).__name__!r} has neither .search(), .search_dense(), nor .search_maxsim()"
            )
        kw_d: dict[str, Any] = {"k": k}
        if _fn_accepts_kwarg(search_dense_fn, "rerank_top_r"):
            kw_d["rerank_top_r"] = rerank_top_r
        if query_vector_space is not None and _fn_accepts_kwarg(search_dense_fn, "query_vector_space"):
            kw_d["query_vector_space"] = query_vector_space
        if use_metal is not None and _fn_accepts_kwarg(search_dense_fn, "use_metal"):
            kw_d["use_metal"] = use_metal
        if allow_mask is not None:
            if _fn_accepts_kwarg(search_dense_fn, "allow_mask"):
                kw_d["allow_mask"] = allow_mask
            elif _fn_accepts_kwarg(search_dense_fn, "allow_ids"):
                kw_d["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
            else:
                raise TypeError(
                    f"Partition index {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                )
        ids, scs = search_dense_fn(q_2d, **kw_d)

    ids_arr = np.asarray(ids, dtype=np.int64)
    scs_arr = np.asarray(scs, dtype=np.float32)
    if ids_arr.ndim == 1:
        ids_arr = ids_arr[None, :]
        scs_arr = scs_arr[None, :]
    return ids_arr, scs_arr


def build_engine_index(
    engine: Any,
    corpus: Any,
    *,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
    mode: IndexMode = "auto",
    mrl_dim: int | None = None,
    binary_bits: int | None = None,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    encode_mode: str | None = None,
    vector_space: str | None = None,
    nf4_use_rht: bool = True,
    nf4_rht_seed: int = NF4_DEFAULT_RHT_SEED,
    include_rerank_fp16: bool = False,
    **encode_kwargs: Any,
) -> CompactRetrievalIndex:
    """DRY helper that encodes `corpus` (or accepts pre-encoded `np.ndarray`) and builds `CompactRetrievalIndex`."""
    is_mrl = bool(getattr(engine, "is_mrl_trained", False))
    if isinstance(corpus, np.ndarray):
        vecs = corpus
    else:
        kw = dict(encode_kwargs)
        if encode_mode is not None:
            kw["mode"] = encode_mode
        if hasattr(engine, "encode_documents"):
            vecs = engine.encode_documents(corpus, **kw)
        else:
            vecs = engine.encode_corpus(corpus, **kw)
    return CompactRetrievalIndex(
        vecs,
        doc_offsets=doc_offsets,
        mode=mode,
        is_mrl_trained=is_mrl,
        mrl_dim=mrl_dim,
        binary_bits=binary_bits,
        agg=agg,
        hybrid_alpha=hybrid_alpha,
        use_neon=use_neon,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
        vector_space=vector_space,
        nf4_use_rht=nf4_use_rht,
        nf4_rht_seed=nf4_rht_seed,
        include_rerank_fp16=include_rerank_fp16,
    )


def _unwrap_compressed_index(index: Any) -> Any:
    from .vpack_compressed import CompressedVPackIndex, VPackV3MmapHandle  # noqa: PLC0415

    if isinstance(index, VPackV3MmapHandle):
        return index.index
    if isinstance(index, CompressedVPackIndex):
        return index
    raise TypeError(
        f"Expected CompressedVPackIndex or VPackV3MmapHandle, got {type(index).__name__}"
    )


def _resolve_compressed_target_dim(
    raw_dim: int,
    *,
    is_mrl_trained: bool,
    mrl_dim: int | None = None,
) -> int:
    """Resolve target `.vpack v3` dim respecting MRL rules and block-128 divisibility."""
    from .vpack_compressed import validate_v3_dim  # noqa: PLC0415

    if mrl_dim is not None:
        if isinstance(mrl_dim, (bool, np.bool_)) or not isinstance(mrl_dim, (int, np.integer)):
            raise ValueError(f"mrl_dim must be a positive integer divisible by 128, got {mrl_dim!r}")
        target = int(mrl_dim)
        if target <= 0 or target > raw_dim:
            raise ValueError(f"mrl_dim must be in [1, {raw_dim}], got {target}")
        return validate_v3_dim(target)
    if is_mrl_trained and raw_dim > 512:
        return validate_v3_dim(512)
    return validate_v3_dim(raw_dim)


def _normalize_and_validate_doc_metadata(
    num_docs: int,
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
) -> tuple[tuple[str, ...] | None, tuple[str | None, ...] | None]:
    norm_ids: tuple[str, ...] | None = None
    norm_titles: tuple[str | None, ...] | None = None
    if doc_ids is not None:
        ids_list = [str(d) for d in doc_ids]
        if len(ids_list) != num_docs:
            raise ValueError(f"doc_ids length ({len(ids_list)}) != num_docs ({num_docs})")
        norm_ids = tuple(ids_list)
    if doc_titles is not None:
        titles_list = [None if t is None else str(t) for t in doc_titles]
        if len(titles_list) != num_docs:
            raise ValueError(f"doc_titles length ({len(titles_list)}) != num_docs ({num_docs})")
        norm_titles = tuple(titles_list)
    return norm_ids, norm_titles


def _attach_compressed_metadata(
    index: Any,
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
) -> Any:
    norm_ids, norm_titles = _normalize_and_validate_doc_metadata(
        index.num_docs, doc_ids=doc_ids, doc_titles=doc_titles
    )
    index.doc_ids = norm_ids
    index.doc_titles = norm_titles
    return index


def _meta_sidecar_path(vpack_path: Path) -> Path:
    return vpack_path.parent / f"{vpack_path.stem}.meta.json"


def build_compressed_index(
    vectors: np.ndarray,
    *,
    codec: CompressedCodec = "gw1b_fwht",
    doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
    fwht_seed: int = 2026,
    include_rerank_fp16: bool = True,
    rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
    pq_iters: int = 12,
    l5_encoder: L5EncoderMode = "B2_4x2",
    l5_compand_mode: Literal["none", "dg_55_75", "dg_65_75"] | None = None,
    fallback_to_e8: bool = False,
    e8_fused_encode: bool = False,
    use_metal: bool | Literal["auto"] | None = None,
    vector_space: str | None = None,
) -> Any:
    """Build a `.vpack v3` `CompressedVPackIndex` (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, or dense-only `e8q_c4`)."""
    from .vpack_compressed import CompressedVPackIndex  # noqa: PLC0415

    return CompressedVPackIndex.build(
        vectors,
        codec=codec,
        doc_offsets=doc_offsets,
        fwht_seed=fwht_seed,
        include_rerank_fp16=include_rerank_fp16,
        rerank_precision=rerank_precision,
        pq_iters=pq_iters,
        l5_encoder=l5_encoder,
        l5_compand_mode=l5_compand_mode,
        fallback_to_e8=fallback_to_e8,
        use_metal=use_metal,
        e8_fused_encode=e8_fused_encode,
        vector_space=vector_space,
    )


def score_compressed_dense(
    index: Any,
    query_vecs: np.ndarray,
    *,
    use_metal: bool | Literal["auto"] | None = None,
    query_bits: int = 4,
    query_vector_space: str | None = None,
) -> np.ndarray:
    """Compute Stage-1 compressed Dense similarity scores over a `CompressedVPackIndex`."""
    cidx = _unwrap_compressed_index(index)
    return cidx.score_dense(
        query_vecs,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
    )


def search_compressed_dense(
    index: Any,
    query_vecs: np.ndarray,
    k: int = 10,
    *,
    rerank_top_r: int = 100,
    rerank_fp16: np.ndarray | None = None,
    use_metal: bool | Literal["auto"] | None = None,
    query_bits: int = 4,
    use_rerank: bool = True,
    l5_split_r512: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    query_vector_space: str | None = None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a `CompressedVPackIndex` for Dense top-k (optional Stage-2 FP16 rerank, default R=100)."""
    cidx = _unwrap_compressed_index(index)
    return cidx.search_dense(
        query_vecs,
        k=k,
        rerank_top_r=rerank_top_r,
        rerank_fp16=rerank_fp16,
        use_metal=use_metal,
        query_bits=query_bits,
        use_rerank=use_rerank,
        l5_split_r512=l5_split_r512,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
        query_vector_space=query_vector_space,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
    )


def save_compressed_index(
    out_path: Path | str,
    index: Any,
    rids_per_doc: Sequence[int | Sequence[int]] | None = None,
    *,
    include_rerank_fp16: bool = True,
    rerank_sidecar: bool = False,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
    model_id: str = "unknown",
    pack_id: str = "",
    vector_space: str | None = None,
) -> str:
    """Save a `CompressedVPackIndex` as a `.vpack v3` container + optional `.meta.json` sidecar."""
    from .vpack_compressed import write_vpack_v3  # noqa: PLC0415

    cidx = _unwrap_compressed_index(index)
    target = Path(out_path).expanduser().resolve()

    cidx_vs = validate_vector_space(getattr(cidx, "vector_space", None), dim=cidx.dim)
    arg_vs = validate_vector_space(vector_space, dim=cidx.dim) if vector_space is not None else None
    if arg_vs is not None and cidx_vs is not None and arg_vs != cidx_vs:
        raise ValueError(
            f"vector_space ({arg_vs!r}) disagrees with index.vector_space ({cidx_vs!r})"
        )
    eff_vs = arg_vs if arg_vs is not None else cidx_vs

    eff_ids = doc_ids if doc_ids is not None else getattr(cidx, "doc_ids", None)
    eff_titles = doc_titles if doc_titles is not None else getattr(cidx, "doc_titles", None)
    norm_ids, norm_titles = _normalize_and_validate_doc_metadata(
        cidx.num_docs, doc_ids=eff_ids, doc_titles=eff_titles
    )

    digest = write_vpack_v3(
        target,
        cidx,
        rids_per_doc=rids_per_doc,
        include_rerank_fp16=include_rerank_fp16,
        rerank_sidecar=rerank_sidecar,
        model_id=model_id,
        pack_id=pack_id,
        vector_space=eff_vs,
    )

    meta_path = _meta_sidecar_path(target)
    if norm_ids is not None or norm_titles is not None or eff_vs is not None:
        payload: dict[str, Any] = {
            "schemaVersion": "1",
            "vpackName": target.name,
            "vpackSha256": digest,
            "docCount": cidx.num_docs,
            "docIds": list(norm_ids) if norm_ids is not None else None,
            "docTitles": list(norm_titles) if norm_titles is not None else None,
        }
        if eff_vs is not None:
            payload["vectorSpace"] = eff_vs
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{meta_path.name}.", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw)
            os.replace(tmp_path, meta_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    elif meta_path.exists() and not meta_path.is_symlink():
        meta_path.unlink(missing_ok=True)
    return digest


def open_compressed_index(
    vpack_path: Path | str,
    *,
    trusted_sidecar_digest: str | None = None,
    load_rerank_sidecar: bool = True,
    load_metadata_sidecar: bool = True,
) -> Any:
    """Open a `.vpack v3` index via zero-copy `mmap`, restoring optional `doc_ids`/`doc_titles`."""
    from .vpack_compressed import open_vpack_v3  # noqa: PLC0415

    handle = open_vpack_v3(
        vpack_path,
        trusted_sidecar_digest=trusted_sidecar_digest,
        load_rerank_sidecar=load_rerank_sidecar,
    )
    try:
        doc_ids: tuple[str, ...] | None = None
        doc_titles: tuple[str | None, ...] | None = None
        if load_metadata_sidecar:
            meta_path = _meta_sidecar_path(handle.path)
            if meta_path.is_symlink():
                raise ValueError(f"compressed metadata sidecar must not be a symlink: {meta_path}")
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError(f"Malformed metadata sidecar JSON in {meta_path}")
                if meta.get("docCount") != handle.index.num_docs:
                    raise ValueError(
                        f"Metadata sidecar docCount ({meta.get('docCount')}) != index.num_docs ({handle.index.num_docs})"
                    )
                if "vectorSpace" in meta:
                    raw_meta_vs = meta["vectorSpace"]
                    if raw_meta_vs is None:
                        raise ValueError(
                            f"Invalid metadata sidecar 'vectorSpace' in {meta_path}: must be a non-empty string when present, got None"
                        )
                    meta_vs = validate_vector_space(raw_meta_vs, dim=handle.index.dim)
                else:
                    meta_vs = None
                if meta_vs != handle.index.vector_space:
                    raise ValueError(
                        f"Metadata sidecar vectorSpace ({meta_vs!r}) disagrees with "
                        f"vpack header vectorSpace ({handle.index.vector_space!r}) in {meta_path}"
                    )
                if trusted_sidecar_digest is not None:
                    norm_d = trusted_sidecar_digest.strip().lower()
                    if not norm_d.startswith("sha256:"):
                        norm_d = f"sha256:{norm_d}"
                    meta_sha = meta.get("vpackSha256")
                    if isinstance(meta_sha, str) and meta_sha.strip().lower() != norm_d:
                        raise ValueError(
                            f"Metadata sidecar vpackSha256 mismatch: expected {norm_d}, got {meta_sha}"
                        )
                raw_ids = meta.get("docIds")
                raw_titles = meta.get("docTitles")
                doc_ids, doc_titles = _normalize_and_validate_doc_metadata(
                    handle.index.num_docs,
                    doc_ids=raw_ids,
                    doc_titles=raw_titles,
                )
        handle.index.doc_ids = doc_ids
        handle.index.doc_titles = doc_titles
        return handle
    except BaseException:
        handle.close()
        raise


def _prepare_query_array_for_index(
    q_arr: np.ndarray,
    target_dim: int,
    *,
    allow_truncate: bool = True,
) -> np.ndarray:
    from .vpack_compressed import l2_normalize_f32  # noqa: PLC0415

    arr = np.asarray(q_arr, dtype=np.float32)
    if arr.ndim not in (1, 2, 3):
        raise ValueError(f"Query array must be 1D, 2D, or 3D, got shape {arr.shape}")
    in_dim = int(arr.shape[-1])
    if not allow_truncate and in_dim != target_dim:
        raise ValueError(
            f"Query embedding dim {in_dim} != index dim {target_dim} "
            f"(MRL prefix truncation is disallowed for tagged vector spaces)"
        )
    if in_dim < target_dim:
        raise ValueError(f"Query embedding dim {in_dim} < index dim {target_dim}")
    if in_dim == target_dim:
        return l2_normalize_f32(arr)
    flat = arr.reshape(-1, in_dim)
    trunc = truncate_and_normalize(flat, target_dim)
    return trunc.reshape(*arr.shape[:-1], target_dim)


def _exact_fp16_dense_small_bypass(
    q2: np.ndarray,
    rr_store: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP16 dot-product bypass when `eff_r >= n_vecs` (`fs-pr2h` small-corpus fast path)."""
    q_n = int(q2.shape[0])
    n_vecs = int(rr_store.shape[0])
    eff_k = min(int(k), n_vecs)
    q_f16 = q2.astype(np.float16).astype(np.float32)
    rr_f32 = rr_store.astype(np.float32)
    scores = (q_f16 @ rr_f32.T).astype(np.float32)
    out_idx = np.full((q_n, k), -1, dtype=np.int32)
    out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
    all_ids = np.arange(n_vecs, dtype=np.int32)
    for qi in range(q_n):
        row = scores[qi]
        if eff_k < n_vecs:
            part = np.argpartition(-row, eff_k - 1)[:eff_k].astype(np.int32)
            sub_sc = row[part]
            order = np.lexsort((part, -sub_sc))
            out_idx[qi, :eff_k] = part[order]
            out_sc[qi, :eff_k] = sub_sc[order]
        else:
            order = np.lexsort((all_ids, -row))
            out_idx[qi, :eff_k] = all_ids[order]
            out_sc[qi, :eff_k] = row[order]
    return out_idx, out_sc


def _exact_fp16_maxsim_small_bypass(
    q3: np.ndarray,
    rr_store: np.ndarray,
    offs: np.ndarray,
    k: int,
    *,
    max_all_sims_bytes: int = _MAXSIM_ALL_SIMS_CAP_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized FP16 MaxSim bypass when `eff_r >= n_docs` and `n_vecs <= 8192` (`fs-pr2h` H3 / `fs-ux5e`).

    Chunks `all_sims` across query batches (and query tokens for very long queries) so peak
    similarity-matrix scratch never exceeds `max_all_sims_bytes` (default `64 MiB`).
    """
    n_q, q_toks, dim = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
    n_docs = max(0, int(offs.size) - 1)
    n_vecs = int(rr_store.shape[0])
    eff_k = min(int(k), n_docs)
    out_idx = np.full((n_q, k), -1, dtype=np.int32)
    out_sc = np.full((n_q, k), -1e30, dtype=np.float32)
    if n_q == 0 or n_docs == 0:
        return out_idx, out_sc

    lens = np.diff(offs)
    has_empty = bool(np.any(lens == 0))
    doc_scores = np.full((n_q, n_docs), -1e30, dtype=np.float32)
    nonempty = np.flatnonzero(lens > 0) if has_empty else None
    if q_toks == 0:
        if not has_empty:
            doc_scores.fill(np.float32(0.0))
        elif nonempty is not None and nonempty.size > 0:
            doc_scores[:, nonempty] = np.float32(0.0)
    elif n_vecs > 0:
        rr_f32 = rr_store.astype(np.float32)
        max_elems = max(1, int(max_all_sims_bytes) // 4)
        per_q_elems = q_toks * n_vecs
        starts = offs[nonempty].tolist() if (has_empty and nonempty is not None and nonempty.size > 0) else []
        ends = offs[nonempty + 1].tolist() if (has_empty and nonempty is not None and nonempty.size > 0) else []
        nonempty_list = nonempty.tolist() if (has_empty and nonempty is not None and nonempty.size > 0) else []

        if per_q_elems <= max_elems:
            q_chunk = max(1, min(n_q, max_elems // per_q_elems))
            for q0 in range(0, n_q, q_chunk):
                q1 = min(q0 + q_chunk, n_q)
                cq = q1 - q0
                q_f16 = q3[q0:q1].astype(np.float16).astype(np.float32).reshape(cq * q_toks, dim)
                all_sims = (q_f16 @ rr_f32.T).astype(np.float32).reshape(cq, q_toks, n_vecs)
                if not has_empty:
                    per_tok_max = np.maximum.reduceat(all_sims, offs[:-1], axis=2)
                    doc_scores[q0:q1] = np.sum(per_tok_max, axis=1, dtype=np.float32)
                elif nonempty_list:
                    for d_id, j0, j1 in zip(nonempty_list, starts, ends):
                        doc_scores[q0:q1, d_id] = np.sum(
                            np.max(all_sims[:, :, j0:j1], axis=2), axis=1, dtype=np.float32
                        )
        else:
            qt_chunk = max(1, max_elems // n_vecs)
            if not has_empty:
                doc_scores.fill(np.float32(0.0))
            elif nonempty is not None and nonempty.size > 0:
                doc_scores[:, nonempty] = np.float32(0.0)
            for qi in range(n_q):
                for qt0 in range(0, q_toks, qt_chunk):
                    qt1 = min(qt0 + qt_chunk, q_toks)
                    q_f16 = q3[qi, qt0:qt1].astype(np.float16).astype(np.float32)
                    all_sims_2d = (q_f16 @ rr_f32.T).astype(np.float32)
                    if not has_empty:
                        per_tok_max = np.maximum.reduceat(all_sims_2d, offs[:-1], axis=1)
                        doc_scores[qi] += np.sum(per_tok_max, axis=0, dtype=np.float32)
                    elif nonempty_list:
                        for d_id, j0, j1 in zip(nonempty_list, starts, ends):
                            doc_scores[qi, d_id] += np.float32(
                                np.sum(np.max(all_sims_2d[:, j0:j1], axis=1), dtype=np.float32)
                            )

    all_docs = np.arange(n_docs, dtype=np.int32)
    for qi in range(n_q):
        row = doc_scores[qi]
        order = np.lexsort((all_docs, -row))[:eff_k]
        out_idx[qi, :eff_k] = all_docs[order]
        out_sc[qi, :eff_k] = row[order]
    return out_idx, out_sc


def _map_indices_to_doc_ids(
    top_idx: np.ndarray,
    doc_ids: Sequence[str] | None,
) -> list[str | None] | list[list[str | None]]:
    if doc_ids is None:
        raise ValueError("return_doc_ids=True requires `doc_ids` metadata attached to the index")
    n_docs = len(doc_ids)
    if top_idx.ndim == 1:
        return [doc_ids[int(i)] if 0 <= int(i) < n_docs else None for i in top_idx.tolist()]
    return [
        [doc_ids[int(i)] if 0 <= int(i) < n_docs else None for i in row]
        for row in top_idx.tolist()
    ]


def search_engine_compressed_vectors(
    index: Any,
    query_vecs: np.ndarray,
    *,
    k: int = 10,
    is_mrl_trained: bool = False,
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    rerank_top_r: int | None = None,
    rerank_fp16: np.ndarray | None = None,
    use_metal: bool | Literal["auto"] | None = None,
    query_bits: int | None = None,
    multivector_query: bool = False,
    return_doc_ids: bool = False,
    small_corpus_bypass: bool = True,
    query_vector_space: str | None = None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
    q_neg: np.ndarray | None = None,
    neg_weight: float = 1.0,
    neg_agg: str = "sum",
    prune_mode: str = "none",
    siftmax_t_sigma: float | None = None,
) -> tuple[Any, np.ndarray]:
    """Unified Dense / Multi-Vector MaxSim (and optional `DC-MaxSim` / SiftMax pruning) search over a `CompressedVPackIndex` or `VPackV3MmapHandle` (`fs-pr2h`, `fs-4yz3`, `fs-76s4`)."""
    del is_mrl_trained  # Kept in signature for caller symmetry; truncation follows index.dim
    cidx = _unwrap_compressed_index(index)
    idx_vs = getattr(cidx, "vector_space", None)
    validate_vector_space_match(
        idx_vs,
        query_vector_space,
        context="search_engine_compressed_vectors",
    )
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    from .vpack_compressed import (  # noqa: PLC0415
        _resolve_siftmax_t_sigma,
        _validate_neg_weight,
        validate_dc_neg_agg,
        validate_prune_mode,
    )

    eff_prune_mode = validate_prune_mode(prune_mode)
    if siftmax_t_sigma is not None:
        _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
    has_dc_args = (
        q_neg is not None
        or type(neg_weight) not in (int, float)
        or neg_weight != 1.0
        or type(neg_agg) is not str
        or neg_agg != "sum"
    )
    if has_dc_args:
        _validate_neg_weight(neg_weight)
        validate_dc_neg_agg(neg_agg)
    has_filter = allow_ids is not None or allow_mask is not None or allow_bitset is not None
    is_mv = cidx.is_multi_vector or doc_offsets is not None
    eff_top_r = int(rerank_top_r) if rerank_top_r is not None else int(cidx.default_rerank_top_r)
    q_norm = _prepare_query_array_for_index(
        query_vecs,
        cidx.dim,
        allow_truncate=(idx_vs is None),
    )

    if not is_mv:
        if q_neg is not None:
            raise ValueError(
                "DC-MaxSim `q_neg` requires a multi-vector index or explicit `doc_offsets`"
            )
        if allow_bitset is not None:
            raise ValueError(
                "`allow_bitset` in search_engine_compressed_vectors requires a multi-vector index or `doc_offsets`; use `allow_ids` or `allow_mask` for dense search"
            )
        if q_norm.ndim == 3:
            raise ValueError(
                f"3D multi-token query shape {q_norm.shape} requires a multi-vector index or `doc_offsets`"
            )
        was_1d = q_norm.ndim == 1
        q2 = q_norm[None, :] if was_1d else q_norm
        rr_store = rerank_fp16 if rerank_fp16 is not None else cidx.rerank_fp16
        eff_k = min(int(k), cidx.num_vectors)
        eff_r = min(max(eff_k, eff_top_r), cidx.num_vectors)
        if (
            not has_filter
            and small_corpus_bypass
            and rr_store is not None
            and cidx.num_vectors > 0
            and q2.shape[0] > 0
            and eff_r >= cidx.num_vectors
            and cidx.num_vectors <= _SMALL_CORPUS_BYPASS_MAX_VECS
        ):
            top_i, top_s = _exact_fp16_dense_small_bypass(q2, rr_store, k)
            if was_1d:
                top_i, top_s = top_i[0], top_s[0]
        else:
            top_i, top_s = cidx.search_dense(
                q_norm,
                k=k,
                rerank_top_r=eff_top_r,
                rerank_fp16=rerank_fp16,
                use_metal=use_metal,
                query_bits=4 if query_bits is None else query_bits,
                query_vector_space=query_vector_space,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
            )
    else:
        offs = (
            np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if doc_offsets is not None
            else cidx.doc_offsets_i32
        )
        assert offs is not None
        n_docs = max(0, int(offs.size) - 1)
        if q_norm.ndim == 1:
            q_in = q_norm[None, :]
            squeeze_single = True
        elif q_norm.ndim == 2:
            if multivector_query:
                q_in = q_norm
                squeeze_single = True
            else:
                q_in = q_norm[:, None, :]
                squeeze_single = False
        else:
            q_in = q_norm
            squeeze_single = False

        q_neg_in: np.ndarray | None = None
        if q_neg is not None:
            q_neg_arr = np.asarray(q_neg)
            if q_neg_arr.dtype == np.bool_ or not (
                np.issubdtype(q_neg_arr.dtype, np.floating)
                or np.issubdtype(q_neg_arr.dtype, np.integer)
            ):
                raise ValueError(f"q_neg must have numeric dtype, got {q_neg_arr.dtype}")
            q_neg_raw = np.asarray(q_neg_arr, dtype=np.float32)
            if not bool(np.all(np.isfinite(q_neg_raw))):
                raise ValueError("q_neg contains non-finite values")
            q_neg_norm = _prepare_query_array_for_index(
                q_neg_raw,
                cidx.dim,
                allow_truncate=(idx_vs is None),
            )
            if squeeze_single:
                q_neg_in = q_neg_norm[None, :] if q_neg_norm.ndim == 1 else q_neg_norm
            elif q_neg_norm.ndim == 1:
                q_neg_in = np.ascontiguousarray(
                    np.broadcast_to(q_neg_norm[None, None, :], (int(q_in.shape[0]), 1, cidx.dim)).copy(),
                    dtype=np.float32,
                )
            elif q_neg_norm.ndim == 2:
                if int(q_neg_norm.shape[0]) == 0:
                    q_neg_in = q_neg_norm
                elif int(q_neg_norm.shape[0]) == int(q_in.shape[0]):
                    q_neg_in = q_neg_norm[:, None, :]
                elif int(q_in.shape[0]) == 1:
                    q_neg_in = q_neg_norm[None, :, :]
                else:
                    raise ValueError(
                        f"q_neg batch size ({q_neg_norm.shape[0]}) != queries batch size ({q_in.shape[0]})"
                    )
            else:
                q_neg_in = q_neg_norm

        rr_store = rerank_fp16 if rerank_fp16 is not None else cidx.rerank_fp16
        eff_k = min(int(k), n_docs) if n_docs > 0 else int(k)
        eff_r = min(max(eff_k, eff_top_r), n_docs) if n_docs > 0 else 0
        q3 = q_in[None, :, :] if q_in.ndim == 2 else q_in
        if (
            not has_filter
            and not has_dc_args
            and eff_prune_mode == "none"
            and small_corpus_bypass
            and rr_store is not None
            and n_docs > 0
            and q3.shape[0] > 0
            and eff_r >= n_docs
            and cidx.num_vectors <= _SMALL_CORPUS_BYPASS_MAX_VECS
        ):
            top_i, top_s = _exact_fp16_maxsim_small_bypass(q3, rr_store, offs, k)
            if squeeze_single:
                top_i, top_s = top_i[0], top_s[0]
        elif (
            has_dc_args
            or allow_bitset is not None
            or query_bits is not None
            or eff_prune_mode != "none"
            or siftmax_t_sigma is not None
        ):
            top_i, top_s = cidx.search_maxsim(
                q_in,
                k=k,
                doc_offsets=doc_offsets,
                rerank_top_r=eff_top_r,
                rerank_fp16=rerank_fp16,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                allow_bitset=allow_bitset,
                q_neg=q_neg_in,
                neg_weight=neg_weight,
                neg_agg=neg_agg,  # type: ignore[arg-type]
                prune_mode=eff_prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
            )
        else:
            top_i, top_s = cidx.search_maxsim(
                q_in,
                k=k,
                doc_offsets=doc_offsets,
                rerank_top_r=eff_top_r,
                rerank_fp16=rerank_fp16,
                use_metal=use_metal,
                query_vector_space=query_vector_space,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
            )

    if return_doc_ids:
        return _map_indices_to_doc_ids(top_i, getattr(cidx, "doc_ids", None)), top_s
    return top_i, top_s


def score_compressed_maxsim(
    index: Any,
    query_toks: np.ndarray,
    *,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
    use_metal: bool | Literal["auto"] | None = None,
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    fastscan: bool = True,
    fastscan_polish_top_r: int = 64,
    q_neg: np.ndarray | None = None,
    neg_weight: float = 1.0,
    neg_agg: str = "sum",
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Stage-1 compressed multi-vector `MaxSim` (or `DC-MaxSim` when `q_neg` is given) document scores."""
    cidx = _unwrap_compressed_index(index)
    return cidx.score_maxsim(
        query_toks,
        doc_offsets=doc_offsets,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        fastscan=fastscan,
        fastscan_polish_top_r=fastscan_polish_top_r,
        q_neg=q_neg,
        neg_weight=neg_weight,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
    )


def search_compressed_maxsim(
    index: Any,
    query_toks: np.ndarray,
    k: int = 10,
    *,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
    rerank_top_r: int = 32,
    rerank_fp16: np.ndarray | None = None,
    use_metal: bool | Literal["auto"] | None = None,
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
    q_neg: np.ndarray | None = None,
    neg_weight: float = 1.0,
    neg_agg: str = "sum",
    prune_mode: str = "none",
    siftmax_t_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a `CompressedVPackIndex` for `MaxSim` (or `DC-MaxSim` / SiftMax pruning) top-k."""
    cidx = _unwrap_compressed_index(index)
    return cidx.search_maxsim(
        query_toks,
        k=k,
        doc_offsets=doc_offsets,
        rerank_top_r=rerank_top_r,
        rerank_fp16=rerank_fp16,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
        q_neg=q_neg,
        neg_weight=neg_weight,
        neg_agg=neg_agg,  # type: ignore[arg-type]
        prune_mode=prune_mode,
        siftmax_t_sigma=siftmax_t_sigma,
    )


def as_ivf_query_batch(index: Any, vectors: np.ndarray) -> np.ndarray:
    """Adapt one embedding per query to the token axis expected by IVF MaxSim."""
    from .vpack_ivf import IVFMaxSimIndex

    if isinstance(index, IVFMaxSimIndex):
        return vectors[:, None, :] if vectors.ndim == 2 else vectors
    if vectors.ndim == 3:
        raise ValueError(f"3D multi-token query_vecs shape {vectors.shape} is not supported on this IVF search path")
    return vectors


def build_ivf_index(
    vecs: np.ndarray | Sequence[np.ndarray],
    *,
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    nlist: int | None = None,
    doc_ids: Sequence[int] | np.ndarray | None = None,
    fwht_seed: int = 2026,
    kmeans_iters: int = 15,
    pq_iters: int = 12,
    max_train_samples: int = 32768,
    include_rerank_fp16: bool = True,
    vector_space: str | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> Any:
    """Build a pure-CPU sublinear `IVFPQ4DIndex` (dense) or `IVFMaxSimIndex` (multi-vector)."""
    from .vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex

    is_multi = doc_offsets is not None or not isinstance(vecs, np.ndarray)
    if is_multi:
        n_vecs = int(vecs.shape[0]) if isinstance(vecs, np.ndarray) else sum(int(np.asarray(v).shape[0]) for v in vecs)
    else:
        n_vecs = int(vecs.shape[0])
    eff_nlist = max(1, min(128, max(1, int(round(max(1, n_vecs) ** 0.5))))) if nlist is None else int(nlist)
    eff_nlist = max(1, min(eff_nlist, max(1, n_vecs)))

    if is_multi:
        return IVFMaxSimIndex.build(
            vecs,
            doc_offsets=doc_offsets,
            nlist=eff_nlist,
            doc_ids=doc_ids,
            fwht_seed=fwht_seed,
            kmeans_iters=kmeans_iters,
            pq_iters=pq_iters,
            max_train_samples=max_train_samples,
            include_rerank_fp16=include_rerank_fp16,
            vector_space=vector_space,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
    return IVFPQ4DIndex.build(
        vecs,
        nlist=eff_nlist,
        doc_ids=doc_ids,
        fwht_seed=fwht_seed,
        kmeans_iters=kmeans_iters,
        pq_iters=pq_iters,
        max_train_samples=max_train_samples,
        include_rerank_fp16=include_rerank_fp16,
        vector_space=vector_space,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
    )


def save_ivf_index(
    dir_path: Path | str,
    index: Any,
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
) -> Path:
    """Persist an `IVFPQ4DIndex` or `IVFMaxSimIndex` via 64B-aligned mmap shards + optional string metadata."""
    out_dir = Path(index.save_mmap(dir_path))
    if doc_ids is not None or doc_titles is not None:
        meta = {
            "doc_ids": list(doc_ids) if doc_ids is not None else None,
            "doc_titles": list(doc_titles) if doc_titles is not None else None,
        }
        (out_dir / "doc_meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    return out_dir


def open_ivf_index(
    dir_path: Path | str,
    *,
    load_rerank: bool = True,
    madvise: bool = True,
    willneed: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> Any:
    """Open a persisted pure-CPU `IVFPQ4DIndex` or `IVFMaxSimIndex` by inspecting `manifest.json`."""
    from .vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex

    base = Path(dir_path).expanduser().resolve()
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing IVF manifest.json in {base}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = manifest.get("format")
    if fmt == "ivf_pq4d_mmap_v1":
        idx: Any = IVFPQ4DIndex.load_mmap(
            base,
            load_rerank=load_rerank,
            madvise=madvise,
            willneed=willneed,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
    elif fmt == "ivf_maxsim_mmap_v1":
        idx = IVFMaxSimIndex.load_mmap(
            base,
            load_rerank=load_rerank,
            madvise=madvise,
            willneed=willneed,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
    else:
        raise ValueError(f"Unsupported IVF manifest format {fmt!r} in {manifest_path}")

    meta_path = base / "doc_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta.get("doc_ids"), list):
            idx.str_doc_ids = tuple(str(x) for x in meta["doc_ids"])
        if isinstance(meta.get("doc_titles"), list):
            idx.doc_titles = tuple(meta["doc_titles"])
    return idx
