"""Sublinear pure-CPU IVF-FastScan (`IVFPQ4DIndex` & `IVFMaxSimIndex`) for Linux x64 & Apple Silicon.

100% pure-CPU (ZERO `mlx` imports) sublinear retrieval over `.vpack v3` `pq4d_c16` codes:
  1. `IVFPQ4DIndex`: Coarse spherical k-means++ inverted lists (`nlist`), shared 4D codebook
     `Q[16, 4]`, 64-byte-aligned transposed 32-doc FastScan blocks, adaptive in-scan bitset
     metadata filtering with 32-doc block-skipping, O(1)-refit incremental `append()` that
     refills partial tail blocks without re-encoding the corpus, and zero-copy `save_mmap()` /
     `load_mmap()` with safe `madvise` hints for multi-worker page-cache sharing.
  2. `IVFMaxSimIndex`: Multi-vector ColBERT/PLAID-style token-centroid inverted lists solving
     the single-vector sign-rank wall at droplet scale, with coarse centroid-interaction routing,
     in-scan doc bitset filtering, zero-temp `pq4d_c16` Fused MaxSim FastScan + optional exact
     FP16 polish, incremental `append()`, and zero-copy `save_mmap()` / `load_mmap()`.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import json
import math
import mmap
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from . import cpu_kernels as _cpu_kernels
from .cpu_kernels import (
    CpuBackendMode,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
)
from .retrieval_index import (
    _align64,
    _fn_accepts_kwarg,
    _resolve_allow_filter,
    _safe_madvise,
    pack_allow_bitset,
    validate_vector_space,
    validate_vector_space_match,
)
from .vpack_compressed import (
    DEFAULT_FWHT_SEED,
    _cached_fwht_signs,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    fwht128x2,
    l2_normalize_f32,
    maxsim_aggregate_cpu,
    pq4d_c16_score_dense_cpu,
    validate_v3_dim,
)

_IVF_PQ4D_MAGIC: bytes = b"FSIVFPQ1"
_IVF_MAXSIM_MAGIC: bytes = b"FSIVFMS1"
_IVF_SCHEMA_VERSION: str = "1"
_IVF_ALIGN: int = 64
_PAD_BIAS_F16: np.float16 = np.float16(-65504.0)


# ---------------------------------------------------------------------------
# Pure-CPU Coarse Spherical K-Means++ & Shared Helpers
# ---------------------------------------------------------------------------


def _prepare_pq4d_queries_cpu(
    q_norm: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast query centering + 2-pass FWHT for `pq4d_c16` (skips unused sign-bit packing & norm sqrt)."""
    q_c = q_norm - mu_f32[None, :]
    q_rot = fwht128x2(q_c, r1_f32, r2_f32)
    q_sq = np.einsum("ij,ij->i", q_c, q_c, dtype=np.float32)
    q_const = (np.float32(1.0) - np.float32(0.5) * q_sq).astype(np.float32)
    return q_rot, q_const


def _map_local_slots_to_global(
    loc_slots: np.ndarray,
    ranges: list[tuple[int, int]],
) -> np.ndarray:
    """Map local slot IDs from concatenated block ranges back to global slot IDs in O(k log nprobe)."""
    if loc_slots.size == 0:
        return np.empty((0,), dtype=np.int32)
    if len(ranges) == 1:
        return (loc_slots.astype(np.int32, copy=False) + np.int32(ranges[0][0] * 32)).astype(np.int32)
    n_r = len(ranges)
    cum = np.empty((n_r + 1,), dtype=np.int32)
    starts = np.empty((n_r,), dtype=np.int32)
    cum[0] = 0
    acc = 0
    for idx, (b0, b1) in enumerate(ranges):
        starts[idx] = b0
        acc += b1 - b0
        cum[idx + 1] = acc
    loc_i32 = loc_slots.astype(np.int32, copy=False)
    loc_blk = loc_i32 >> np.int32(5)
    lane = loc_i32 & np.int32(31)
    ri = np.searchsorted(cum, loc_blk, side="right") - 1
    glob_blk = starts[ri] + (loc_blk - cum[ri])
    return ((glob_blk << np.int32(5)) | lane).astype(np.int32)


def _train_spherical_kmeans_pp(
    normed: np.ndarray,
    nlist: int,
    *,
    iters: int = 15,
    max_train_samples: int = 32768,
    seed: int = DEFAULT_FWHT_SEED + 7,
) -> np.ndarray:
    """Train L2-normalized spherical k-means++ centroids `[eff_nlist, D]` float32 on pure CPU."""
    n_vecs, dim = int(normed.shape[0]), int(normed.shape[1])
    if n_vecs == 0:
        return np.empty((0, dim), dtype=np.float32)
    eff_nlist = max(1, min(int(nlist), n_vecs))
    rng = np.random.default_rng(int(seed))

    n_samp = min(n_vecs, max(int(max_train_samples), eff_nlist * 32))
    if n_samp < n_vecs:
        samp_idx = rng.choice(n_vecs, size=n_samp, replace=False)
        samp = np.ascontiguousarray(normed[samp_idx], dtype=np.float32)
    else:
        samp = np.ascontiguousarray(normed, dtype=np.float32)
        n_samp = n_vecs

    # Spherical k-means++ seeding: ||x - c||^2 = 2 - 2 <x, c> (1 SGEMV per centroid!)
    centroids = np.empty((eff_nlist, dim), dtype=np.float32)
    first = int(rng.integers(0, n_samp))
    centroids[0] = samp[first]
    max_sim = samp @ centroids[0]
    for ci in range(1, eff_nlist):
        d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * max_sim)
        tot = float(np.sum(d2, dtype=np.float64))
        if tot > 1e-12:
            probs = d2.astype(np.float64) / tot
            pick = int(rng.choice(n_samp, p=probs))
        else:
            pick = int(rng.integers(0, n_samp))
        centroids[ci] = samp[pick]
        new_sim = samp @ centroids[ci]
        max_sim = np.maximum(max_sim, new_sim)

    centroids = l2_normalize_f32(centroids)
    if eff_nlist == 1:
        mean_v = np.mean(samp, axis=0, dtype=np.float64).astype(np.float32)
        norm = float(np.linalg.norm(mean_v))
        if norm > 1e-12:
            centroids[0] = mean_v / np.float32(norm)
        return centroids

    # Vectorized spherical Lloyd iterations (argsort + np.add.reduceat avoids slow np.add.at)
    chunk = 8192
    assign = np.empty((n_samp,), dtype=np.int32)
    best_sim = np.empty((n_samp,), dtype=np.float32)
    for _ in range(max(1, int(iters))):
        cent_t = np.ascontiguousarray(centroids.T, dtype=np.float32)
        for st in range(0, n_samp, chunk):
            ed = min(st + chunk, n_samp)
            sims = samp[st:ed] @ cent_t
            a_blk = np.argmax(sims, axis=1).astype(np.int32)
            assign[st:ed] = a_blk
            best_sim[st:ed] = sims[np.arange(ed - st), a_blk]

        counts = np.bincount(assign, minlength=eff_nlist)
        order = np.argsort(assign, kind="mergesort")
        non_empty = np.flatnonzero(counts > 0)
        if non_empty.size > 0:
            starts = np.zeros((non_empty.size,), dtype=np.int64)
            if non_empty.size > 1:
                np.cumsum(counts[non_empty[:-1]], out=starts[1:])
            sums = np.add.reduceat(samp[order], starts, axis=0)
            centroids[non_empty] = l2_normalize_f32(sums)

        empty_c = np.flatnonzero(counts == 0)
        if empty_c.size > 0:
            # Re-seed empty centroids from the worst-represented sample vectors
            worst_idx = np.argpartition(best_sim, min(empty_c.size, n_samp - 1))[: empty_c.size]
            centroids[empty_c] = samp[worst_idx]
            centroids[empty_c] = l2_normalize_f32(centroids[empty_c])

    return np.ascontiguousarray(centroids, dtype=np.float32)


def _assign_to_centroids_chunked(
    normed: np.ndarray,
    centroids_f32: np.ndarray,
    *,
    chunk: int = 16384,
) -> np.ndarray:
    """Assign L2-normalized `[N, D]` vectors to nearest unit centroids `[nlist, D]` -> `int32[N]`."""
    n_vecs = int(normed.shape[0])
    if n_vecs == 0:
        return np.empty((0,), dtype=np.int32)
    if int(centroids_f32.shape[0]) <= 1:
        return np.zeros((n_vecs,), dtype=np.int32)
    cent_t = np.ascontiguousarray(centroids_f32.T, dtype=np.float32)
    out = np.empty((n_vecs,), dtype=np.int32)
    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        out[st:ed] = np.argmax(normed[st:ed] @ cent_t, axis=1).astype(np.int32)
    return out


def _validate_doc_ids_for_insert(
    doc_ids: Sequence[int] | np.ndarray | None,
    count: int,
    start_default: int,
) -> tuple[np.ndarray, bool]:
    if doc_ids is None:
        return np.arange(start_default, start_default + count, dtype=np.int64), True
    arr = np.ascontiguousarray(doc_ids, dtype=np.int64)
    if arr.ndim != 1 or int(arr.shape[0]) != int(count):
        raise ValueError(f"doc_ids must be 1D of length {count}, got shape {arr.shape}")
    if count > 0 and bool(np.any(arr < 0)):
        raise ValueError("doc_ids must be non-negative integers (-1 is reserved for empty slots)")
    is_identity = bool(
        count == 0 or np.array_equal(arr, np.arange(start_default, start_default + count, dtype=np.int64))
    )
    return arr, is_identity


def _write_aligned_shard(
    out_dir: Path,
    magic: bytes,
    arrays: list[tuple[str, np.ndarray | None]],
    *,
    filename: str = "index.bin",
) -> tuple[dict[str, dict[str, Any]], int]:
    """Atomically write 64-byte-aligned binary arrays with a 64-byte magic prefix."""
    sections: dict[str, dict[str, Any]] = {}
    payloads: list[tuple[int, bytes]] = []
    cursor = _IVF_ALIGN
    for name, arr in arrays:
        if arr is None:
            continue
        contig = np.ascontiguousarray(arr)
        off = _align64(cursor)
        raw = contig.tobytes()
        sections[name] = {
            "offset": int(off),
            "nbytes": int(len(raw)),
            "dtype": contig.dtype.str,
            "shape": [int(s) for s in contig.shape],
        }
        payloads.append((off, raw))
        cursor = off + len(raw)
    total_bytes = _align64(cursor)

    target = out_dir / filename
    fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=str(out_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as fh:
            fh.write(magic + b"\x00" * (_IVF_ALIGN - len(magic)))
            for off, raw in payloads:
                pad = off - fh.tell()
                if pad > 0:
                    fh.write(b"\x00" * pad)
                fh.write(raw)
            tail = total_bytes - fh.tell()
            if tail > 0:
                fh.write(b"\x00" * tail)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sections, total_bytes


def _open_aligned_shard(
    bin_path: Path,
    expected_magic: bytes,
    sections: dict[str, Any],
    *,
    madvise: bool = True,
    advice_names: Sequence[str] = ("MADV_SEQUENTIAL", "MADV_WILLNEED"),
) -> tuple[Any, mmap.mmap, dict[str, np.ndarray]]:
    """Open and validate a 64-byte-aligned read-only mmap shard returning `(file_obj, mm, views)`."""
    if bin_path.is_symlink():
        raise ValueError(f"IVF mmap shard must not be a symlink: {bin_path}")
    if not bin_path.is_file():
        raise ValueError(f"IVF mmap shard not found: {bin_path}")
    file_obj = bin_path.open("rb")
    mm: mmap.mmap | None = None
    views: dict[str, np.ndarray] = {}
    try:
        file_size = bin_path.stat().st_size
        if file_size < _IVF_ALIGN:
            raise ValueError(f"Truncated IVF mmap shard ({file_size}B): {bin_path}")
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        if mm[: len(expected_magic)] != expected_magic:
            raise ValueError(f"Invalid IVF mmap magic in {bin_path}")
        if madvise:
            _safe_madvise(mm, advice_names)
        mm_len = len(mm)

        intervals: list[tuple[int, int, str]] = []
        for sec_name, meta in sections.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Malformed section {sec_name!r} in {bin_path}")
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
                raise ValueError(f"Malformed section metadata for {sec_name!r}")
            if off < _IVF_ALIGN or off % _IVF_ALIGN != 0:
                raise ValueError(f"Section {sec_name!r} offset {off} is not 64-byte aligned")
            if nb < 0 or off + nb > mm_len:
                raise ValueError(f"Section {sec_name!r} bounds [{off}, {off + nb}) exceed {mm_len}")
            dt = np.dtype(dt_str)
            shape = tuple(int(s) for s in shape_raw)
            count = 1
            for s in shape:
                if s < 0:
                    raise ValueError(f"Negative shape dim in {sec_name!r}: {shape}")
                count *= s
            if count * dt.itemsize != nb:
                raise ValueError(f"Section {sec_name!r} byte count {nb} != shape {shape} * {dt.itemsize}")
            if nb > 0:
                intervals.append((off, off + nb, sec_name))
        intervals.sort()
        for idx in range(1, len(intervals)):
            if intervals[idx][0] < intervals[idx - 1][1]:
                raise ValueError(
                    f"Overlapping IVF sections {intervals[idx - 1][2]!r} and {intervals[idx][2]!r}"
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
        return file_obj, mm, views
    except BaseException:
        views.clear()
        if mm is not None:
            with contextlib.suppress(BufferError):
                mm.close()
        file_obj.close()
        raise


def _resolve_custom_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    n_items: int,
    doc_ids_i64: np.ndarray,
    identity_doc_ids: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve `(allow_ids, allow_mask)` against either identity `[0..N)` or custom `doc_ids_i64`."""
    if allow_ids is None and allow_mask is None:
        return None, None
    if allow_ids is not None and allow_mask is not None:
        raise ValueError("Specify at most one of allow_ids or allow_mask, not both")

    if allow_mask is not None or identity_doc_ids:
        return _resolve_allow_filter(allow_ids, allow_mask, n_items)

    # Custom non-identity doc IDs: map allow_ids onto internal item indices [0..n_items)
    assert allow_ids is not None
    if isinstance(allow_ids, np.ndarray) and allow_ids.dtype == np.bool_:
        return _resolve_allow_filter(None, allow_ids, n_items)
    if isinstance(allow_ids, (set, frozenset)):
        id_arr = np.asarray(list(allow_ids), dtype=np.int64) if allow_ids else np.empty((0,), dtype=np.int64)
    else:
        id_arr = np.asarray(allow_ids)
        if id_arr.dtype == np.bool_:
            return _resolve_allow_filter(None, id_arr, n_items)
        id_arr = id_arr.astype(np.int64, copy=False) if id_arr.size > 0 else np.empty((0,), dtype=np.int64)
    if id_arr.size == 0 or n_items == 0:
        return pack_allow_bitset(np.empty((0,), dtype=np.int64), n_items), np.empty((0,), dtype=np.int32)
    mask = np.isin(doc_ids_i64, id_arr)
    return _resolve_allow_filter(None, mask, n_items)


# ---------------------------------------------------------------------------
# 1. Sublinear Dense IVF-FastScan (`IVFPQ4DIndex`)
# ---------------------------------------------------------------------------


class IVFPQ4DIndex:
    """Pure-CPU sublinear IVF-FastScan Dense retrieval index over `.vpack v3` `pq4d_c16` blocks.

    Each inverted list is stored as a contiguous slice of 64-byte-aligned 32-doc FastScan blocks
    `[total_blocks, D // 8, 32] uint8` alongside aligned per-slot `(scale, bias)` and `doc_ids`.
    """

    def __init__(
        self,
        *,
        dim: int,
        nlist: int,
        fwht_seed: int,
        centroids_f32: np.ndarray,
        mu_f32: np.ndarray,
        codebook_f32: np.ndarray,
        packed_blocks: np.ndarray,
        list_block_offsets: np.ndarray,
        list_sizes: np.ndarray,
        slot_doc_ids: np.ndarray,
        slot_vec_idx: np.ndarray,
        slot_scale_bias_f16: np.ndarray,
        vec_to_slot: np.ndarray,
        doc_ids_i64: np.ndarray,
        rerank_fp16: np.ndarray | None = None,
        vector_space: str | None = None,
        identity_doc_ids: bool = True,
        default_nlist: int | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> None:
        self.dim: int = validate_v3_dim(dim)
        self.nlist: int = int(nlist)
        self.default_nlist: int = int(default_nlist) if default_nlist is not None else max(1, int(nlist))
        self.fwht_seed: int = int(fwht_seed)
        self.vector_space: str | None = validate_vector_space(vector_space, dim=self.dim)
        self.centroids_f32: np.ndarray = centroids_f32
        self.mu_f32: np.ndarray = mu_f32
        self.codebook_f32: np.ndarray = codebook_f32
        self.packed_blocks: np.ndarray = packed_blocks
        self.list_block_offsets: np.ndarray = list_block_offsets
        self.list_sizes: np.ndarray = list_sizes
        self.slot_doc_ids: np.ndarray = slot_doc_ids
        self.slot_vec_idx: np.ndarray = slot_vec_idx
        self.slot_scale_bias_f16: np.ndarray = slot_scale_bias_f16
        self.vec_to_slot: np.ndarray = vec_to_slot
        self.doc_ids_i64: np.ndarray = doc_ids_i64
        self.rerank_fp16: np.ndarray | None = rerank_fp16
        self._identity_doc_ids: bool = bool(identity_doc_ids)
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32: np.ndarray = r1
        self._r2_f32: np.ndarray = r2
        self._mmap_handle: mmap.mmap | None = None
        self._mmap_file: Any | None = None
        self._rerank_mmap_handle: mmap.mmap | None = None
        self._rerank_mmap_file: Any | None = None

    @property
    def num_vectors(self) -> int:
        return 0 if self.doc_ids_i64 is None else int(self.doc_ids_i64.shape[0])

    @property
    def num_docs(self) -> int:
        return self.num_vectors

    @property
    def total_blocks(self) -> int:
        return 0 if self.packed_blocks is None else int(self.packed_blocks.shape[0])

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (
            self.centroids_f32,
            self.mu_f32,
            self.codebook_f32,
            self.packed_blocks,
            self.list_block_offsets,
            self.list_sizes,
            self.slot_doc_ids,
            self.slot_vec_idx,
            self.slot_scale_bias_f16,
            self.vec_to_slot,
            self.doc_ids_i64,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr

    def close(self) -> None:
        """Release zero-copy `mmap` views and close underlying file descriptors."""
        if (
            self._mmap_handle is None
            and self._mmap_file is None
            and self._rerank_mmap_handle is None
            and self._rerank_mmap_file is None
        ):
            return
        self.centroids_f32 = None  # type: ignore[assignment]
        self.mu_f32 = None  # type: ignore[assignment]
        self.codebook_f32 = None  # type: ignore[assignment]
        self.packed_blocks = None  # type: ignore[assignment]
        self.list_block_offsets = None  # type: ignore[assignment]
        self.list_sizes = None  # type: ignore[assignment]
        self.slot_doc_ids = None  # type: ignore[assignment]
        self.slot_vec_idx = None  # type: ignore[assignment]
        self.slot_scale_bias_f16 = None  # type: ignore[assignment]
        self.vec_to_slot = None  # type: ignore[assignment]
        self.doc_ids_i64 = None  # type: ignore[assignment]
        self.rerank_fp16 = None

        rmm, rf = self._rerank_mmap_handle, self._rerank_mmap_file
        mm, fobj = self._mmap_handle, self._mmap_file
        self._rerank_mmap_handle = None
        self._rerank_mmap_file = None
        self._mmap_handle = None
        self._mmap_file = None
        try:
            if rmm is not None:
                with contextlib.suppress(BufferError):
                    rmm.close()
        finally:
            if rf is not None:
                rf.close()
            try:
                if mm is not None:
                    with contextlib.suppress(BufferError):
                        mm.close()
            finally:
                if fobj is not None:
                    fobj.close()

    def __enter__(self) -> IVFPQ4DIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        vecs: np.ndarray,
        *,
        nlist: int = 128,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        kmeans_iters: int = 15,
        pq_iters: int = 12,
        max_train_samples: int = 32768,
        include_rerank_fp16: bool = True,
        vector_space: str | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFPQ4DIndex:
        """Build an `IVFPQ4DIndex` on pure CPU (ZERO MLX)."""
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vecs must be 2D [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
            raise ValueError(f"nlist must be a positive integer, got {nlist!r}")
        eff_vs = validate_vector_space(vector_space, dim=dim)
        doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_vecs, 0)
        n_bytes = dim // 8

        if n_vecs == 0:
            return cls(
                dim=dim,
                nlist=0,
                default_nlist=int(nlist),
                fwht_seed=fwht_seed,
                centroids_f32=np.empty((0, dim), dtype=np.float32),
                mu_f32=np.zeros((dim,), dtype=np.float32),
                codebook_f32=np.zeros((16, 4), dtype=np.float32),
                packed_blocks=np.empty((0, n_bytes, 32), dtype=np.uint8),
                list_block_offsets=np.zeros((1,), dtype=np.int32),
                list_sizes=np.empty((0,), dtype=np.int32),
                slot_doc_ids=np.empty((0,), dtype=np.int64),
                slot_vec_idx=np.empty((0,), dtype=np.int32),
                slot_scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                vec_to_slot=np.empty((0,), dtype=np.int32),
                doc_ids_i64=doc_ids_i64,
                rerank_fp16=np.empty((0, dim), dtype=np.float16) if include_rerank_fp16 else None,
                vector_space=eff_vs,
                identity_doc_ids=is_identity,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )

        normed = l2_normalize_f32(arr)
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16
            else None
        )

        # 1. Train coarse spherical k-means++ centroids on pure CPU
        centroids = _train_spherical_kmeans_pp(
            normed,
            nlist=int(nlist),
            iters=kmeans_iters,
            max_train_samples=max_train_samples,
            seed=int(fwht_seed) + 7,
        )
        eff_nlist = int(centroids.shape[0])
        list_assign = _assign_to_centroids_chunked(normed, centroids)

        # 2. Global centering + 2-pass FWHT + shared pq4d_c16 codebook (ZERO MLX!)
        mu_f32 = np.ascontiguousarray(
            np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
        )
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        d_c_rot = np.empty((n_vecs, dim), dtype=np.float32)
        chunk = 16384
        for st in range(0, n_vecs, chunk):
            ed = min(st + chunk, n_vecs)
            d_c_rot[st:ed] = fwht128x2(normed[st:ed] - mu_f32[None, :], r1, r2)

        cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
            d_c_rot,
            iters=pq_iters,
            seed=int(fwht_seed) + 1,
            use_metal=False,
            return_scale_bias=True,
        )

        # 3. Pack each inverted list into 64-byte-aligned 32-doc FastScan blocks
        order = np.argsort(list_assign, kind="stable").astype(np.int32)
        list_sizes = np.bincount(list_assign, minlength=eff_nlist).astype(np.int32)
        blocks_per_list = ((list_sizes + 31) // 32).astype(np.int32)
        list_block_offsets = np.zeros((eff_nlist + 1,), dtype=np.int32)
        np.cumsum(blocks_per_list, out=list_block_offsets[1:])
        total_blocks = int(list_block_offsets[-1])
        total_slots = total_blocks * 32

        packed_blocks = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
        slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
        slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
        slot_sb = np.empty((total_slots, 2), dtype=np.float16)
        slot_sb[:, 0] = np.float16(0.0)
        slot_sb[:, 1] = _PAD_BIAS_F16
        vec_to_slot = np.empty((n_vecs,), dtype=np.int32)

        cursor = 0
        for cid in range(eff_nlist):
            sz = int(list_sizes[cid])
            if sz == 0:
                continue
            vidx_c = order[cursor : cursor + sz]
            cursor += sz
            b0 = int(list_block_offsets[cid])
            b1 = int(list_block_offsets[cid + 1])
            packed_blocks[b0:b1] = pack_pq4d_c16_fastscan_blocks(
                codes_u32[vidx_c], cpu_backend=cpu_backend, max_threads=max_threads
            )
            s0 = b0 * 32
            s1 = s0 + sz
            slot_doc_ids[s0:s1] = doc_ids_i64[vidx_c]
            slot_vec_idx[s0:s1] = vidx_c
            slot_sb[s0:s1] = sb_f16[vidx_c]
            vec_to_slot[vidx_c] = np.arange(s0, s1, dtype=np.int32)

        return cls(
            dim=dim,
            nlist=eff_nlist,
            default_nlist=int(nlist),
            fwht_seed=fwht_seed,
            centroids_f32=centroids,
            mu_f32=mu_f32,
            codebook_f32=cb_f32,
            packed_blocks=packed_blocks,
            list_block_offsets=list_block_offsets,
            list_sizes=list_sizes,
            slot_doc_ids=slot_doc_ids,
            slot_vec_idx=slot_vec_idx,
            slot_scale_bias_f16=slot_sb,
            vec_to_slot=vec_to_slot,
            doc_ids_i64=doc_ids_i64,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
            identity_doc_ids=is_identity,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    from_vectors = build

    def append(
        self,
        vecs: np.ndarray,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        *,
        cpu_backend: CpuBackendMode | None = None,
        max_threads: int | None = None,
    ) -> int:
        """Incrementally append new vectors using frozen centroids & codebook (refills tail blocks cleanly)."""
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or int(arr.shape[1]) != self.dim:
            raise ValueError(f"Expected vecs shape [M, {self.dim}], got {arr.shape}")
        n_new = int(arr.shape[0])
        if n_new == 0:
            if doc_ids is not None:
                _validate_doc_ids_for_insert(doc_ids, 0, self.num_vectors)
            return 0

        eff_be = self.cpu_backend if cpu_backend is None else cpu_backend
        eff_thr = self.max_threads if max_threads is None else int(max_threads)
        old_n = self.num_vectors

        # Bootstrap empty index cleanly on first non-empty append
        if old_n == 0 and self.nlist == 0:
            built = IVFPQ4DIndex.build(
                arr,
                nlist=self.default_nlist,
                doc_ids=doc_ids,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                vector_space=self.vector_space,
                cpu_backend=eff_be,
                max_threads=eff_thr,
            )
            self.nlist = built.nlist
            self.centroids_f32 = built.centroids_f32
            self.mu_f32 = built.mu_f32
            self.codebook_f32 = built.codebook_f32
            self.packed_blocks = built.packed_blocks
            self.list_block_offsets = built.list_block_offsets
            self.list_sizes = built.list_sizes
            self.slot_doc_ids = built.slot_doc_ids
            self.slot_vec_idx = built.slot_vec_idx
            self.slot_scale_bias_f16 = built.slot_scale_bias_f16
            self.vec_to_slot = built.vec_to_slot
            self.doc_ids_i64 = built.doc_ids_i64
            self.rerank_fp16 = built.rerank_fp16
            self._identity_doc_ids = built._identity_doc_ids
            return n_new

        new_doc_ids, new_is_id = _validate_doc_ids_for_insert(doc_ids, n_new, old_n)
        normed = l2_normalize_f32(arr)
        new_lists = _assign_to_centroids_chunked(normed, self.centroids_f32)

        # Encode ONLY the new vectors against frozen mu_f32 + codebook_f32 (ZERO MLX!)
        new_codes_u32, new_sb = encode_pq4d_c16_with_codebook(
            normed,
            self.codebook_f32,
            mu_f32=self.mu_f32,
            r1_f32=self._r1_f32,
            r2_f32=self._r2_f32,
            normalize=False,
            apply_fwht=True,
            return_scale_bias=True,
            use_metal=False,
        )
        new_codes_u8 = np.ascontiguousarray(new_codes_u32, dtype=np.uint32).view(np.uint8).reshape(
            n_new, self.dim // 8
        )

        # Group new vectors by inverted list
        order = np.argsort(new_lists, kind="stable").astype(np.int32)
        add_counts = np.bincount(new_lists, minlength=self.nlist).astype(np.int32)
        old_sizes = self.list_sizes.astype(np.int32, copy=False)
        new_sizes = old_sizes + add_counts
        old_b_offs = self.list_block_offsets
        new_blocks_per_list = ((new_sizes + 31) // 32).astype(np.int32)
        old_blocks_per_list = np.diff(old_b_offs).astype(np.int32)

        # Fast in-place tail refill when writable AND no inverted list needs extra blocks!
        is_writable = bool(
            self.packed_blocks.flags.writeable
            and self.slot_doc_ids.flags.writeable
            and self.slot_vec_idx.flags.writeable
            and self.slot_scale_bias_f16.flags.writeable
            and self.list_sizes.flags.writeable
        )
        needs_realloc = (not is_writable) or bool(np.any(new_blocks_per_list > old_blocks_per_list))

        new_vidx_all = np.arange(old_n, old_n + n_new, dtype=np.int32)
        if not needs_realloc:
            new_vec_to_slot = np.empty((old_n + n_new,), dtype=np.int32)
            new_vec_to_slot[:old_n] = self.vec_to_slot
            cursor = 0
            for cid in range(self.nlist):
                add_n = int(add_counts[cid])
                if add_n == 0:
                    continue
                loc_idx = order[cursor : cursor + add_n]
                cursor += add_n
                old_sz = int(old_sizes[cid])
                b1 = int(old_b_offs[cid + 1])
                tail_blk = b1 - 1
                lane0 = old_sz % 32
                lane1 = lane0 + add_n
                self.packed_blocks[tail_blk, :, lane0:lane1] = new_codes_u8[loc_idx].T
                s0 = tail_blk * 32 + lane0
                s1 = s0 + add_n
                self.slot_doc_ids[s0:s1] = new_doc_ids[loc_idx]
                self.slot_vec_idx[s0:s1] = new_vidx_all[loc_idx]
                self.slot_scale_bias_f16[s0:s1] = new_sb[loc_idx]
                new_vec_to_slot[new_vidx_all[loc_idx]] = np.arange(s0, s1, dtype=np.int32)
            self.list_sizes = new_sizes
            self.vec_to_slot = new_vec_to_slot
        else:
            new_b_offs = np.zeros((self.nlist + 1,), dtype=np.int32)
            np.cumsum(new_blocks_per_list, out=new_b_offs[1:])
            total_blocks = int(new_b_offs[-1])
            total_slots = total_blocks * 32
            n_bytes = self.dim // 8

            new_packed = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
            new_slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
            new_slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
            new_slot_sb = np.empty((total_slots, 2), dtype=np.float16)
            new_slot_sb[:, 0] = np.float16(0.0)
            new_slot_sb[:, 1] = _PAD_BIAS_F16
            new_vec_to_slot = np.empty((old_n + n_new,), dtype=np.int32)

            cursor = 0
            for cid in range(self.nlist):
                ob0, ob1 = int(old_b_offs[cid]), int(old_b_offs[cid + 1])
                nb0, nb1 = int(new_b_offs[cid]), int(new_b_offs[cid + 1])
                old_sz = int(old_sizes[cid])
                old_nb = ob1 - ob0

                # Copy existing packed blocks raw (zero re-encoding!)
                if old_nb > 0:
                    new_packed[nb0 : nb0 + old_nb] = self.packed_blocks[ob0:ob1]
                    os0 = ob0 * 32
                    ns0 = nb0 * 32
                    if old_sz > 0:
                        new_slot_doc_ids[ns0 : ns0 + old_sz] = self.slot_doc_ids[os0 : os0 + old_sz]
                        old_v = self.slot_vec_idx[os0 : os0 + old_sz]
                        new_slot_vec_idx[ns0 : ns0 + old_sz] = old_v
                        new_slot_sb[ns0 : ns0 + old_sz] = self.slot_scale_bias_f16[os0 : os0 + old_sz]
                        new_vec_to_slot[old_v] = np.arange(ns0, ns0 + old_sz, dtype=np.int32)

                add_n = int(add_counts[cid])
                if add_n == 0:
                    continue
                loc_idx = order[cursor : cursor + add_n]
                cursor += add_n

                # 1. Refill partial tail block if any lanes remain
                cap_old = old_nb * 32
                free_tail = cap_old - old_sz
                fill_n = min(add_n, free_tail)
                if fill_n > 0:
                    tail_blk = nb0 + old_nb - 1
                    lane0 = old_sz % 32
                    lane1 = lane0 + fill_n
                    fill_loc = loc_idx[:fill_n]
                    new_packed[tail_blk, :, lane0:lane1] = new_codes_u8[fill_loc].T
                    s0 = tail_blk * 32 + lane0
                    s1 = s0 + fill_n
                    new_slot_doc_ids[s0:s1] = new_doc_ids[fill_loc]
                    new_slot_vec_idx[s0:s1] = new_vidx_all[fill_loc]
                    new_slot_sb[s0:s1] = new_sb[fill_loc]
                    new_vec_to_slot[new_vidx_all[fill_loc]] = np.arange(s0, s1, dtype=np.int32)

                # 2. Pack overflow into fresh 32-doc FastScan blocks
                rem_n = add_n - fill_n
                if rem_n > 0:
                    rem_loc = loc_idx[fill_n:]
                    extra_start_b = nb0 + old_nb
                    new_packed[extra_start_b:nb1] = pack_pq4d_c16_fastscan_blocks(
                        new_codes_u32[rem_loc], cpu_backend=eff_be, max_threads=eff_thr
                    )
                    s0 = extra_start_b * 32
                    s1 = s0 + rem_n
                    new_slot_doc_ids[s0:s1] = new_doc_ids[rem_loc]
                    new_slot_vec_idx[s0:s1] = new_vidx_all[rem_loc]
                    new_slot_sb[s0:s1] = new_sb[rem_loc]
                    new_vec_to_slot[new_vidx_all[rem_loc]] = np.arange(s0, s1, dtype=np.int32)

            self.packed_blocks = new_packed
            self.list_block_offsets = new_b_offs
            self.list_sizes = new_sizes
            self.slot_doc_ids = new_slot_doc_ids
            self.slot_vec_idx = new_slot_vec_idx
            self.slot_scale_bias_f16 = new_slot_sb
            self.vec_to_slot = new_vec_to_slot

        self.doc_ids_i64 = np.ascontiguousarray(
            np.concatenate([self.doc_ids_i64, new_doc_ids], axis=0), dtype=np.int64
        )
        self._identity_doc_ids = bool(self._identity_doc_ids and new_is_id)
        if self.rerank_fp16 is not None:
            new_rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            self.rerank_fp16 = np.ascontiguousarray(
                np.concatenate([self.rerank_fp16, new_rr], axis=0), dtype=np.float16
            )
        return n_new

    def _score_allowed_direct(
        self,
        q_norm: np.ndarray,
        q_rot: np.ndarray,
        q_const: np.ndarray,
        allowed_vidx: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        polish_extra: int = 48,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact / C++ zero-copy bitset FastScan scorer for high-selectivity filters (high recall, zero leaks)."""
        q_n = int(q_norm.shape[0])
        n_allowed = int(allowed_vidx.size)
        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        if q_n == 0 or n_allowed == 0:
            return out_sc, out_id
        eff_k = min(int(top_k), n_allowed)
        allowed_doc_ids = self.doc_ids_i64[allowed_vidx]

        # Tiny allowed sets (<= max(eff_rerank_k, 128) rows): direct FP16 scoring takes < 0.05 ms and is 100% exact.
        direct_fp16_cap = max(int(eff_rerank_k), 128)
        if self.rerank_fp16 is not None and (eff_rerank_k >= n_allowed or (eff_rerank_k > 0 and n_allowed <= direct_fp16_cap)):
            sub_rr = self.rerank_fp16[allowed_vidx].astype(np.float32)
            q_f16 = q_norm.astype(np.float16).astype(np.float32)
            exact_sc = (q_f16 @ sub_rr.T).astype(np.float32)
            for qi in range(q_n):
                row = exact_sc[qi]
                part = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                c_ids = allowed_doc_ids[part]
                c_sc = row[part]
                order = np.lexsort((c_ids, -c_sc))
                out_sc[qi, :eff_k] = c_sc[order]
                out_id[qi, :eff_k] = c_ids[order]
            return out_sc, out_id

        # Zero-copy C++ bitset FastScan across allowed slots + top-stage1_k FP16 polish
        # (avoids copying thousands of scattered FP16 mmap rows into Python/NumPy).
        pq_filt_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", pq4d_c16_topk_dense_fastscan)
        if cpu_backend != "numpy" and _fn_accepts_kwarg(pq_filt_fn, "allow_bitset"):
            total_slots = int(self.slot_doc_ids.shape[0])
            allowed_slots = self.vec_to_slot[allowed_vidx]
            slot_bitset = pack_allow_bitset(allowed_slots, total_slots)
            stage1_k = (
                min(n_allowed, max(eff_k, int(eff_rerank_k), 128))
                if (self.rerank_fp16 is not None and eff_rerank_k > 0)
                else eff_k
            )
            eff_polish = max(int(polish_extra), 48)
            slot_i, slot_s = pq_filt_fn(
                q_rot,
                q_const,
                self.codebook_f32,
                self.packed_blocks,
                self.slot_scale_bias_f16,
                num_vectors=total_slots,
                k=stage1_k,
                polish_extra=eff_polish,
                allow_bitset=slot_bitset,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            for qi in range(q_n):
                s_row = slot_i[qi]
                valid = (s_row >= 0) & (self.slot_doc_ids[np.maximum(s_row, 0)] >= 0)
                v_slots = s_row[valid]
                if v_slots.size == 0:
                    continue
                c_ids = self.slot_doc_ids[v_slots]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    c_vidx = self.slot_vec_idx[v_slots]
                    q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                    c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                else:
                    c_sc = slot_s[qi][valid]
                take = min(eff_k, int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]
            return out_sc, out_id

        # Pure-NumPy fallback: direct pq4d_c16 extraction strictly from allowed slots
        slots = self.vec_to_slot[allowed_vidx]
        blk_idx = slots >> 5
        lane_idx = slots & 31
        codes_u8 = np.ascontiguousarray(self.packed_blocks[blk_idx, :, lane_idx], dtype=np.uint8)
        codes_u32 = codes_u8.view(np.uint32).reshape(n_allowed, self.dim // 32)
        sub_sb = np.ascontiguousarray(self.slot_scale_bias_f16[slots], dtype=np.float16)
        stage1 = pq4d_c16_score_dense_cpu(q_rot, q_const, self.codebook_f32, codes_u32, sub_sb)

        eff_r = min(max(eff_k, eff_rerank_k), n_allowed)
        for qi in range(q_n):
            row = stage1[qi]
            if self.rerank_fp16 is not None and eff_rerank_k > 0:
                loc_c = (
                    np.argpartition(-row, eff_r - 1)[:eff_r]
                    if eff_r < n_allowed
                    else np.arange(n_allowed)
                )
                c_vidx = allowed_vidx[loc_c]
                c_ids = allowed_doc_ids[loc_c]
                q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                order = np.lexsort((c_ids, -c_sc))[:eff_k]
                out_sc[qi, :eff_k] = c_sc[order]
                out_id[qi, :eff_k] = c_ids[order]
            else:
                loc_c = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                c_ids = allowed_doc_ids[loc_c]
                c_sc = row[loc_c]
                order = np.lexsort((c_ids, -c_sc))
                out_sc[qi, :eff_k] = c_sc[order]
                out_id[qi, :eff_k] = c_ids[order]
        return out_sc, out_id

    def search(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int = 8,
        rerank_k: int | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        cpu_backend: CpuBackendMode = "auto",
        *,
        max_threads: int | None = None,
        query_vector_space: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sublinear IVF-FastScan Dense search returning `(scores, doc_ids)`."""
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="IVFPQ4DIndex.search",
        )
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if nprobe <= 0:
            raise ValueError(f"nprobe must be positive, got {nprobe}")
        q_arr = np.asarray(queries, dtype=np.float32)
        was_1d = q_arr.ndim == 1
        if was_1d:
            q_arr = q_arr[None, :]
        if q_arr.ndim != 2 or int(q_arr.shape[1]) != self.dim:
            raise ValueError(f"Expected queries shape [Q, {self.dim}] or [{self.dim}], got {q_arr.shape}")

        q_n = int(q_arr.shape[0])
        n_vecs = self.num_vectors
        allow_bitset, allowed_vidx = _resolve_custom_allow_filter(
            allow_ids, allow_mask, n_vecs, self.doc_ids_i64, self._identity_doc_ids
        )
        if q_n == 0 or n_vecs == 0 or self.nlist == 0:
            es = np.full((q_n, top_k), -1e30, dtype=np.float32)
            ei = np.full((q_n, top_k), -1, dtype=np.int64)
            return (es[0], ei[0]) if was_1d else (es, ei)

        if allow_bitset is not None:
            assert allowed_vidx is not None
            if allowed_vidx.size == 0:
                es = np.full((q_n, top_k), -1e30, dtype=np.float32)
                ei = np.full((q_n, top_k), -1, dtype=np.int64)
                return (es[0], ei[0]) if was_1d else (es, ei)

        eff_thr_cfg = self.max_threads if max_threads is None else int(max_threads)
        eff_nprobe = min(int(nprobe), self.nlist)
        if self.rerank_fp16 is not None:
            eff_rerank_k = max(int(top_k) * 4, 64) if rerank_k is None else max(0, int(rerank_k))
        else:
            eff_rerank_k = 0
        stage1_k = max(int(top_k), eff_rerank_k)
        polish_extra = 48 if (self.rerank_fp16 is not None or rerank_k is None) else max(48, int(rerank_k))

        q_norm = l2_normalize_f32(q_arr)
        q_rot, q_const = _prepare_pq4d_queries_cpu(q_norm, self.mu_f32, self._r1_f32, self._r2_f32)

        # Selective filter direct exact path: faster than IVF probing AND guarantees 1.00 recall at 1% selectivity!
        if allow_bitset is not None:
            assert allowed_vidx is not None
            n_allowed = int(allowed_vidx.size)
            avg_probed = (n_vecs * eff_nprobe) // max(1, self.nlist)
            if n_allowed <= max(int(top_k) * 8, 512, avg_probed) or (
                eff_nprobe >= self.nlist and n_allowed * 4 <= n_vecs
            ):
                sc_d, id_d = self._score_allowed_direct(
                    q_norm,
                    q_rot,
                    q_const,
                    allowed_vidx,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                    polish_extra=polish_extra,
                )
                return (sc_d[0], id_d[0]) if was_1d else (sc_d, id_d)

        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        total_slots = int(self.slot_doc_ids.shape[0])

        # Full-scan zero-copy fast path when nprobe == nlist and unfiltered
        if eff_nprobe >= self.nlist and allow_bitset is None:
            k_req = min(stage1_k, total_slots)
            slot_i, slot_s = pq4d_c16_topk_dense_fastscan(
                q_rot,
                q_const,
                self.codebook_f32,
                self.packed_blocks,
                self.slot_scale_bias_f16,
                num_vectors=total_slots,
                k=k_req,
                polish_extra=polish_extra,
                cpu_backend=cpu_backend,
                max_threads=eff_thr_cfg,
            )
            for qi in range(q_n):
                s_row = slot_i[qi]
                valid_mask = (s_row >= 0) & (self.slot_doc_ids[np.maximum(s_row, 0)] >= 0)
                v_slots = s_row[valid_mask]
                if v_slots.size == 0:
                    continue
                c_ids = self.slot_doc_ids[v_slots]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    c_vidx = self.slot_vec_idx[v_slots]
                    q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                    c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                else:
                    c_sc = slot_s[qi][valid_mask]
                take = min(int(top_k), int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]
            return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        # Coarse centroid scoring (1 batched BLAS SGEMM for all Q queries!)
        coarse_sims = q_norm @ self.centroids_f32.T
        b_offs = self.list_block_offsets
        slot_vidx_2d = self.slot_vec_idx.reshape(self.total_blocks, 32)
        slot_doc_2d = self.slot_doc_ids.reshape(self.total_blocks, 32)
        slot_sb_3d = self.slot_scale_bias_f16.reshape(self.total_blocks, 32, 2)

        # Feature-detect Wave 1 C++ block_ids & allow_bitset fast-paths
        pq_block_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", None)
        if not _fn_accepts_kwarg(pq_block_fn, "block_ids"):
            pq_block_fn = pq4d_c16_topk_dense_fastscan
        has_cpp_block_ids = _fn_accepts_kwarg(pq_block_fn, "block_ids") and allow_bitset is None
        has_cpp_filtered_block_ids = (
            allow_bitset is not None
            and cpu_backend != "numpy"
            and _fn_accepts_kwarg(pq_block_fn, "block_ids")
            and _fn_accepts_kwarg(pq_block_fn, "allow_bitset")
        )
        slot_bitset_shared: np.ndarray | None = None
        if has_cpp_filtered_block_ids:
            assert allowed_vidx is not None
            slot_bitset_shared = pack_allow_bitset(self.vec_to_slot[allowed_vidx], total_slots)

        if allow_bitset is not None:
            assert allowed_vidx is not None
            selectivity = float(allowed_vidx.size) / float(max(1, n_vecs))
            probe_n = min(self.nlist, max(eff_nprobe, int(math.ceil(eff_nprobe / max(selectivity, 0.05)))))
        else:
            probe_n = eff_nprobe

        for qi in range(q_n):
            c_row = coarse_sims[qi]
            if probe_n < self.nlist:
                probed_lists = np.argpartition(-c_row, probe_n - 1)[:probe_n]
            else:
                probed_lists = np.arange(self.nlist, dtype=np.int32)

            ranges: list[tuple[int, int]] = []
            n_pb = 0
            for cid in probed_lists.tolist():
                b0 = int(b_offs[cid])
                b1 = int(b_offs[cid + 1])
                if b1 > b0:
                    ranges.append((b0, b1))
                    n_pb += b1 - b0
            if n_pb == 0:
                continue

            if allow_bitset is None:
                if has_cpp_block_ids:
                    probed_blks = np.concatenate(
                        [np.arange(b0, b1, dtype=np.int32) for b0, b1 in ranges]
                    )
                    sub_slots = int(probed_blks.size) * 32
                    k_req = min(stage1_k, sub_slots)
                    eff_thr = 1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg
                    loc_i, loc_s = pq_block_fn(
                        q_rot[qi],
                        q_const[qi],
                        self.codebook_f32,
                        self.packed_blocks,
                        self.slot_scale_bias_f16,
                        num_vectors=total_slots,
                        k=k_req,
                        polish_extra=polish_extra,
                        block_ids=probed_blks,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    valid = (loc_i >= 0) & (self.slot_doc_ids[np.maximum(loc_i, 0)] >= 0)
                    v_slots = loc_i[valid]
                    if v_slots.size == 0:
                        continue
                    c_ids = self.slot_doc_ids[v_slots]
                    if self.rerank_fp16 is not None and eff_rerank_k > 0:
                        c_vidx = self.slot_vec_idx[v_slots]
                        q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                        c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                    else:
                        c_sc = loc_s[valid]
                else:
                    # Contiguous list-slice concat (ONLY packed_blocks + scale_bias!) -> 1 C++ FastScan call!
                    if len(ranges) == 1:
                        b0, b1 = ranges[0]
                        sub_pb = self.packed_blocks[b0:b1]
                        sub_sb = self.slot_scale_bias_f16[b0 * 32 : b1 * 32]
                    else:
                        sub_pb = np.concatenate([self.packed_blocks[b0:b1] for b0, b1 in ranges], axis=0)
                        sub_sb = np.concatenate(
                            [self.slot_scale_bias_f16[b0 * 32 : b1 * 32] for b0, b1 in ranges], axis=0
                        )
                    sub_slots = int(sub_sb.shape[0])
                    k_req = min(stage1_k, sub_slots)
                    eff_thr = 1 if (eff_thr_cfg == 0 and sub_slots <= 16384) else eff_thr_cfg
                    loc_i, loc_s = pq4d_c16_topk_dense_fastscan(
                        q_rot[qi],
                        q_const[qi],
                        self.codebook_f32,
                        sub_pb,
                        sub_sb,
                        num_vectors=sub_slots,
                        k=k_req,
                        polish_extra=polish_extra,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    pos_mask = loc_i >= 0
                    loc_pos = loc_i[pos_mask]
                    if loc_pos.size == 0:
                        continue
                    glob_slots = _map_local_slots_to_global(loc_pos, ranges)
                    non_pad = self.slot_doc_ids[glob_slots] >= 0
                    v_slots = glob_slots[non_pad]
                    if v_slots.size == 0:
                        continue
                    c_ids = self.slot_doc_ids[v_slots]
                    if self.rerank_fp16 is not None and eff_rerank_k > 0:
                        c_vidx = self.slot_vec_idx[v_slots]
                        q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                        c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                    else:
                        c_sc = loc_s[pos_mask][non_pad]

                take = min(int(top_k), int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]
            else:
                # Zero-copy C++ in-scan bitset + block_ids fast-path (no packed_blocks/scale_bias copy!)
                assert allowed_vidx is not None
                probed_blks = np.concatenate(
                    [np.arange(b0, b1, dtype=np.int32) for b0, b1 in ranges]
                )
                target_k = min(int(top_k), int(allowed_vidx.size))
                if has_cpp_filtered_block_ids and slot_bitset_shared is not None:
                    sub_slots = int(probed_blks.size) * 32
                    k_req = min(stage1_k, sub_slots, int(allowed_vidx.size))
                    eff_thr = 1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg
                    loc_i, loc_s = pq_block_fn(
                        q_rot[qi],
                        q_const[qi],
                        self.codebook_f32,
                        self.packed_blocks,
                        self.slot_scale_bias_f16,
                        num_vectors=total_slots,
                        k=k_req,
                        polish_extra=polish_extra,
                        allow_bitset=slot_bitset_shared,
                        block_ids=probed_blks,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    valid = (loc_i >= 0) & (self.slot_doc_ids[np.maximum(loc_i, 0)] >= 0)
                    v_slots = loc_i[valid]
                    if int(v_slots.size) < target_k:
                        fb_sc, fb_id = self._score_allowed_direct(
                            q_norm[qi : qi + 1],
                            q_rot[qi : qi + 1],
                            q_const[qi : qi + 1],
                            allowed_vidx,
                            top_k=int(top_k),
                            eff_rerank_k=eff_rerank_k,
                            cpu_backend=cpu_backend,
                            max_threads=eff_thr_cfg,
                            polish_extra=polish_extra,
                        )
                        out_sc[qi] = fb_sc[0]
                        out_id[qi] = fb_id[0]
                        continue
                    c_ids = self.slot_doc_ids[v_slots]
                    if self.rerank_fp16 is not None and eff_rerank_k > 0:
                        c_vidx = self.slot_vec_idx[v_slots]
                        q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                        c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                    else:
                        c_sc = loc_s[valid]
                    take = min(int(top_k), int(c_ids.size))
                    order = np.lexsort((c_ids, -c_sc))[:take]
                    out_sc[qi, :take] = c_sc[order]
                    out_id[qi, :take] = c_ids[order]
                    continue

                # Fallback pure-NumPy in-scan bitset filter with 32-doc block-skipping
                blk_vidx = slot_vidx_2d[probed_blks]
                safe_u64 = np.maximum(blk_vidx, 0).astype(np.uint64)
                lane_ok = (blk_vidx >= 0) & (
                    ((allow_bitset[safe_u64 >> np.uint64(6)] >> (safe_u64 & np.uint64(63))) & np.uint64(1))
                    != 0
                )
                keep_blk = np.any(lane_ok, axis=1)
                surv_blks = probed_blks[keep_blk]
                surv_ok = lane_ok[keep_blk]
                n_allowed_here = int(np.sum(surv_ok))

                # Adversarial filter safety: if probed lists contain fewer than min(top_k, n_allowed), backfill directly!
                if n_allowed_here < target_k:
                    fb_sc, fb_id = self._score_allowed_direct(
                        q_norm[qi : qi + 1],
                        q_rot[qi : qi + 1],
                        q_const[qi : qi + 1],
                        allowed_vidx,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr_cfg,
                        polish_extra=polish_extra,
                    )
                    out_sc[qi] = fb_sc[0]
                    out_id[qi] = fb_id[0]
                    continue

                sub_pb = np.ascontiguousarray(self.packed_blocks[surv_blks], dtype=np.uint8)
                sub_sb = slot_sb_3d[surv_blks].copy()
                sub_doc = slot_doc_2d[surv_blks].copy()
                sub_vidx = slot_vidx_2d[surv_blks].copy()
                disallowed_lanes = ~surv_ok
                sub_sb[disallowed_lanes, 0] = np.float16(0.0)
                sub_sb[disallowed_lanes, 1] = _PAD_BIAS_F16
                sub_doc[disallowed_lanes] = -1
                sub_vidx[disallowed_lanes] = -1

                sub_slots = int(surv_blks.size) * 32
                sub_sb_flat = sub_sb.reshape(sub_slots, 2)
                sub_doc_flat = sub_doc.reshape(sub_slots)
                sub_vidx_flat = sub_vidx.reshape(sub_slots)

                k_req = min(stage1_k, n_allowed_here)
                eff_thr = 1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg
                loc_i, loc_s = pq4d_c16_topk_dense_fastscan(
                    q_rot[qi],
                    q_const[qi],
                    self.codebook_f32,
                    sub_pb,
                    sub_sb_flat,
                    num_vectors=sub_slots,
                    k=k_req,
                    polish_extra=polish_extra,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
                valid = (loc_i >= 0) & (sub_doc_flat[np.maximum(loc_i, 0)] >= 0)
                v_loc = loc_i[valid]
                if v_loc.size == 0:
                    continue
                c_ids = sub_doc_flat[v_loc]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    c_vidx = sub_vidx_flat[v_loc]
                    q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                    c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                else:
                    c_sc = loc_s[valid]
                take = min(int(top_k), int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]

        return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

    def save_mmap(self, dir_path: Path | str) -> Path:
        """Persist `IVFPQ4DIndex` as 64-byte-aligned binary shards + JSON manifest for zero-copy `mmap`."""
        out_dir = Path(dir_path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        sections, total_bytes = _write_aligned_shard(
            out_dir,
            _IVF_PQ4D_MAGIC,
            [
                ("centroids_f32", self.centroids_f32),
                ("mu_f32", self.mu_f32),
                ("codebook_f32", self.codebook_f32),
                ("packed_blocks", self.packed_blocks),
                ("list_block_offsets", self.list_block_offsets),
                ("list_sizes", self.list_sizes),
                ("slot_doc_ids", self.slot_doc_ids),
                ("slot_vec_idx", self.slot_vec_idx),
                ("slot_scale_bias_f16", self.slot_scale_bias_f16),
                ("vec_to_slot", self.vec_to_slot),
                ("doc_ids_i64", self.doc_ids_i64),
            ],
            filename="index.bin",
        )

        rerank_sections: dict[str, dict[str, Any]] | None = None
        rerank_path = out_dir / "rerank.f16"
        if self.rerank_fp16 is not None:
            rerank_sections, _ = _write_aligned_shard(
                out_dir,
                _IVF_PQ4D_MAGIC,
                [("rerank_fp16", self.rerank_fp16)],
                filename="rerank.f16",
            )
        elif rerank_path.exists() and not rerank_path.is_symlink():
            rerank_path.unlink(missing_ok=True)

        manifest: dict[str, Any] = {
            "schemaVersion": _IVF_SCHEMA_VERSION,
            "format": "ivf_pq4d_mmap_v1",
            "alignment": _IVF_ALIGN,
            "totalBytes": int(total_bytes),
            "dim": int(self.dim),
            "nlist": int(self.nlist),
            "defaultNlist": int(self.default_nlist),
            "numVectors": int(self.num_vectors),
            "totalBlocks": int(self.total_blocks),
            "fwhtSeed": int(self.fwht_seed),
            "vectorSpace": self.vector_space,
            "identityDocIds": bool(self._identity_doc_ids),
            "sections": sections,
            "rerankSections": rerank_sections,
        }
        raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest_path = out_dir / "manifest.json"
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest.json.", suffix=".tmp", dir=str(out_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw_manifest)
            os.replace(tmp_path, manifest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_dir

    @classmethod
    def load_mmap(
        cls,
        dir_path: Path | str,
        *,
        load_rerank: bool = True,
        madvise: bool = True,
        willneed: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFPQ4DIndex:
        """Open a 64-byte-aligned `IVFPQ4DIndex` via read-only zero-copy `mmap` (`madvise`)."""
        base = Path(dir_path).expanduser()
        if base.is_symlink():
            raise ValueError(f"IVFPQ4DIndex mmap directory must not be a symlink: {dir_path}")
        resolved_dir = base.resolve(strict=True)
        if not resolved_dir.is_dir():
            raise ValueError(f"IVFPQ4DIndex mmap path is not a directory: {resolved_dir}")

        manifest_path = resolved_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Missing or invalid manifest.json in {resolved_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schemaVersion") != _IVF_SCHEMA_VERSION
            or manifest.get("format") != "ivf_pq4d_mmap_v1"
        ):
            raise ValueError(f"Unsupported IVFPQ4DIndex manifest in {manifest_path}")

        file_obj, mm, views = _open_aligned_shard(
            resolved_dir / "index.bin",
            _IVF_PQ4D_MAGIC,
            manifest["sections"],
            madvise=madvise,
            advice_names=("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_RANDOM",),
        )
        rr_file: Any | None = None
        rr_mm: mmap.mmap | None = None
        rr_view: np.ndarray | None = None
        try:
            rr_secs = manifest.get("rerankSections")
            if load_rerank and isinstance(rr_secs, dict):
                rr_file, rr_mm, rr_views = _open_aligned_shard(
                    resolved_dir / "rerank.f16",
                    _IVF_PQ4D_MAGIC,
                    rr_secs,
                    madvise=madvise,
                    advice_names=("MADV_RANDOM",),
                )
                rr_view = rr_views.get("rerank_fp16")

            obj = cls(
                dim=int(manifest["dim"]),
                nlist=int(manifest["nlist"]),
                default_nlist=int(manifest.get("defaultNlist", max(1, int(manifest["nlist"])))),
                fwht_seed=int(manifest["fwhtSeed"]),
                centroids_f32=views["centroids_f32"],
                mu_f32=views["mu_f32"],
                codebook_f32=views["codebook_f32"],
                packed_blocks=views["packed_blocks"],
                list_block_offsets=views["list_block_offsets"],
                list_sizes=views["list_sizes"],
                slot_doc_ids=views["slot_doc_ids"],
                slot_vec_idx=views["slot_vec_idx"],
                slot_scale_bias_f16=views["slot_scale_bias_f16"],
                vec_to_slot=views["vec_to_slot"],
                doc_ids_i64=views["doc_ids_i64"],
                rerank_fp16=rr_view,
                vector_space=manifest.get("vectorSpace"),
                identity_doc_ids=bool(manifest.get("identityDocIds", True)),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            obj._mmap_handle = mm
            obj._mmap_file = file_obj
            obj._rerank_mmap_handle = rr_mm
            obj._rerank_mmap_file = rr_file
            return obj
        except BaseException:
            views.clear()
            if rr_mm is not None:
                with contextlib.suppress(BufferError):
                    rr_mm.close()
            if rr_file is not None:
                rr_file.close()
            with contextlib.suppress(BufferError):
                mm.close()
            file_obj.close()
            raise


# ---------------------------------------------------------------------------
# 2. Sublinear Multi-Vector ColBERT IVF + MaxSim (`IVFMaxSimIndex`)
# ---------------------------------------------------------------------------


def _normalize_multivector_input(
    vecs: np.ndarray | Sequence[np.ndarray],
    doc_offsets: np.ndarray | Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize `(vecs, doc_offsets)` or `list[doc_tokens]` into `(flat_f32 [N_toks, D], offs_i32 [N_docs+1])`."""
    if isinstance(vecs, np.ndarray):
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vecs must be 2D [N_toks, D] when passed as ndarray, got shape {arr.shape}")
        n_toks = int(arr.shape[0])
        if doc_offsets is None:
            return arr, np.arange(n_toks + 1, dtype=np.int32)
        offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        if (
            offs.ndim != 1
            or offs.size < 1
            or int(offs[0]) != 0
            or int(offs[-1]) != n_toks
            or bool(np.any(np.diff(offs) < 0))
        ):
            raise ValueError(f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N_toks={n_toks}")
        return arr, offs

    if doc_offsets is not None:
        arr = np.asarray(vecs, dtype=np.float32)
        return _normalize_multivector_input(arr, doc_offsets)

    doc_mats = [np.asarray(m, dtype=np.float32) for m in vecs]
    if not doc_mats:
        raise ValueError("Cannot infer embedding dim from an empty list of docs; pass an ndarray of shape (0, D)")
    dim: int | None = None
    offs_list = [0]
    norm_mats: list[np.ndarray] = []
    for m in doc_mats:
        if m.ndim == 1:
            m = m[None, :]
        if m.ndim != 2:
            raise ValueError(f"Each document token matrix must be 2D [T_d, D], got shape {m.shape}")
        if dim is None:
            dim = int(m.shape[1])
        elif int(m.shape[1]) != dim:
            raise ValueError(f"Inconsistent token dim {m.shape[1]} != {dim}")
        offs_list.append(offs_list[-1] + int(m.shape[0]))
        if m.shape[0] > 0:
            norm_mats.append(m)
    assert dim is not None
    flat = np.concatenate(norm_mats, axis=0) if norm_mats else np.empty((0, dim), dtype=np.float32)
    return np.ascontiguousarray(flat, dtype=np.float32), np.asarray(offs_list, dtype=np.int32)


def _build_token_centroid_postings(
    tok_centroids: np.ndarray,
    doc_offsets: np.ndarray,
    nlist: int,
    *,
    doc_id_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR inverted lists mapping each token centroid `c in [0, nlist)` -> sorted unique doc indices."""
    n_docs = max(0, int(doc_offsets.size) - 1)
    if nlist <= 0 or n_docs == 0 or tok_centroids.size == 0:
        return np.zeros((max(0, nlist) + 1,), dtype=np.int32), np.empty((0,), dtype=np.int32)

    tok_lens = np.diff(doc_offsets)
    tok_to_doc = np.repeat(np.arange(n_docs, dtype=np.int32) + np.int32(doc_id_offset), tok_lens)
    # Deduplicate (centroid, doc_idx) pairs in a single vectorized sort!
    keys = (tok_centroids.astype(np.uint64) << np.uint64(32)) | tok_to_doc.astype(np.uint64)
    uniq = np.unique(keys)
    u_cent = (uniq >> np.uint64(32)).astype(np.int32)
    u_docs = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)

    counts = np.bincount(u_cent, minlength=nlist).astype(np.int32)
    c_offs = np.zeros((nlist + 1,), dtype=np.int32)
    np.cumsum(counts, out=c_offs[1:])
    return c_offs, np.ascontiguousarray(u_docs, dtype=np.int32)


class IVFMaxSimIndex:
    """Pure-CPU sublinear Multi-Vector ColBERT IVF + Doc-Filter Fused MaxSim index (ZERO MLX).

    Indexes document tokens into token-level spherical k-means++ inverted lists (`nlist`), routes
    multi-token queries via PLAID-style coarse centroid interaction + optional in-scan doc bitset,
    and scores ONLY shortlisted candidate docs using zero-temp `pq4d_c16` Fused MaxSim FastScan.
    """

    def __init__(
        self,
        *,
        dim: int,
        nlist: int,
        fwht_seed: int,
        centroids_f32: np.ndarray,
        mu_f32: np.ndarray,
        codebook_f32: np.ndarray,
        codes_u32: np.ndarray,
        scale_bias_f16: np.ndarray,
        doc_offsets_i32: np.ndarray,
        doc_ids_i64: np.ndarray,
        centroid_doc_offsets_i32: np.ndarray,
        centroid_doc_ids_i32: np.ndarray,
        rerank_fp16: np.ndarray | None = None,
        vector_space: str | None = None,
        identity_doc_ids: bool = True,
        default_nlist: int | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> None:
        self.dim: int = validate_v3_dim(dim)
        self.nlist: int = int(nlist)
        self.default_nlist: int = int(default_nlist) if default_nlist is not None else max(1, int(nlist))
        self.fwht_seed: int = int(fwht_seed)
        self.vector_space: str | None = validate_vector_space(vector_space, dim=self.dim)
        self.centroids_f32: np.ndarray = centroids_f32
        self.mu_f32: np.ndarray = mu_f32
        self.codebook_f32: np.ndarray = codebook_f32
        self.codes_u32: np.ndarray = codes_u32
        self.scale_bias_f16: np.ndarray = scale_bias_f16
        self.doc_offsets_i32: np.ndarray = doc_offsets_i32
        self.doc_ids_i64: np.ndarray = doc_ids_i64
        self.centroid_doc_offsets_i32: np.ndarray = centroid_doc_offsets_i32
        self.centroid_doc_ids_i32: np.ndarray = centroid_doc_ids_i32
        self.rerank_fp16: np.ndarray | None = rerank_fp16
        self._identity_doc_ids: bool = bool(identity_doc_ids)
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32: np.ndarray = r1
        self._r2_f32: np.ndarray = r2
        self._packed_blocks: np.ndarray | None = None
        self._mmap_handle: mmap.mmap | None = None
        self._mmap_file: Any | None = None
        self._rerank_mmap_handle: mmap.mmap | None = None
        self._rerank_mmap_file: Any | None = None

    @property
    def num_tokens(self) -> int:
        return 0 if self.codes_u32 is None else int(self.codes_u32.shape[0])

    @property
    def num_docs(self) -> int:
        return 0 if self.doc_ids_i64 is None else int(self.doc_ids_i64.shape[0])

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (
            self.centroids_f32,
            self.mu_f32,
            self.codebook_f32,
            self.codes_u32,
            self.scale_bias_f16,
            self.doc_offsets_i32,
            self.doc_ids_i64,
            self.centroid_doc_offsets_i32,
            self.centroid_doc_ids_i32,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr

    def _get_packed_blocks(self, *, cpu_backend: CpuBackendMode = "auto", max_threads: int = 0) -> np.ndarray:
        if self._packed_blocks is None:
            self._packed_blocks = pack_pq4d_c16_fastscan_blocks(
                self.codes_u32, cpu_backend=cpu_backend, max_threads=max_threads
            )
        return self._packed_blocks

    def close(self) -> None:
        if (
            self._mmap_handle is None
            and self._mmap_file is None
            and self._rerank_mmap_handle is None
            and self._rerank_mmap_file is None
        ):
            return
        self._packed_blocks = None
        self.centroids_f32 = None  # type: ignore[assignment]
        self.mu_f32 = None  # type: ignore[assignment]
        self.codebook_f32 = None  # type: ignore[assignment]
        self.codes_u32 = None  # type: ignore[assignment]
        self.scale_bias_f16 = None  # type: ignore[assignment]
        self.doc_offsets_i32 = None  # type: ignore[assignment]
        self.doc_ids_i64 = None  # type: ignore[assignment]
        self.centroid_doc_offsets_i32 = None  # type: ignore[assignment]
        self.centroid_doc_ids_i32 = None  # type: ignore[assignment]
        self.rerank_fp16 = None

        rmm, rf = self._rerank_mmap_handle, self._rerank_mmap_file
        mm, fobj = self._mmap_handle, self._mmap_file
        self._rerank_mmap_handle = None
        self._rerank_mmap_file = None
        self._mmap_handle = None
        self._mmap_file = None
        try:
            if rmm is not None:
                with contextlib.suppress(BufferError):
                    rmm.close()
        finally:
            if rf is not None:
                rf.close()
            try:
                if mm is not None:
                    with contextlib.suppress(BufferError):
                        mm.close()
            finally:
                if fobj is not None:
                    fobj.close()

    def __enter__(self) -> IVFMaxSimIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        vecs: np.ndarray | Sequence[np.ndarray],
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        *,
        nlist: int = 128,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        kmeans_iters: int = 15,
        pq_iters: int = 12,
        max_train_samples: int = 32768,
        include_rerank_fp16: bool = True,
        vector_space: str | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFMaxSimIndex:
        """Build an `IVFMaxSimIndex` from multi-vector documents on pure CPU (ZERO MLX)."""
        flat_arr, offs_i32 = _normalize_multivector_input(vecs, doc_offsets)
        n_toks, dim = int(flat_arr.shape[0]), validate_v3_dim(int(flat_arr.shape[1]))
        n_docs = max(0, int(offs_i32.size) - 1)
        if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
            raise ValueError(f"nlist must be a positive integer, got {nlist!r}")
        eff_vs = validate_vector_space(vector_space, dim=dim)
        doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_docs, 0)

        if n_toks == 0:
            return cls(
                dim=dim,
                nlist=0,
                default_nlist=int(nlist),
                fwht_seed=fwht_seed,
                centroids_f32=np.empty((0, dim), dtype=np.float32),
                mu_f32=np.zeros((dim,), dtype=np.float32),
                codebook_f32=np.zeros((16, 4), dtype=np.float32),
                codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                doc_offsets_i32=offs_i32,
                doc_ids_i64=doc_ids_i64,
                centroid_doc_offsets_i32=np.zeros((1,), dtype=np.int32),
                centroid_doc_ids_i32=np.empty((0,), dtype=np.int32),
                rerank_fp16=np.empty((0, dim), dtype=np.float16) if include_rerank_fp16 else None,
                vector_space=eff_vs,
                identity_doc_ids=is_identity,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )

        normed = l2_normalize_f32(flat_arr)
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16
            else None
        )

        # 1. Token-level spherical k-means++ centroids + unique doc postings per centroid
        centroids = _train_spherical_kmeans_pp(
            normed,
            nlist=int(nlist),
            iters=kmeans_iters,
            max_train_samples=max_train_samples,
            seed=int(fwht_seed) + 11,
        )
        eff_nlist = int(centroids.shape[0])
        tok_centroids = _assign_to_centroids_chunked(normed, centroids)
        c_offs, c_docs = _build_token_centroid_postings(tok_centroids, offs_i32, eff_nlist)

        # 2. Global centering + 2-pass FWHT + shared pq4d_c16 codebook (ZERO MLX!)
        mu_f32 = np.ascontiguousarray(
            np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
        )
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        d_c_rot = np.empty((n_toks, dim), dtype=np.float32)
        chunk = 16384
        for st in range(0, n_toks, chunk):
            ed = min(st + chunk, n_toks)
            d_c_rot[st:ed] = fwht128x2(normed[st:ed] - mu_f32[None, :], r1, r2)

        cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
            d_c_rot,
            iters=pq_iters,
            seed=int(fwht_seed) + 1,
            use_metal=False,
            return_scale_bias=True,
        )

        return cls(
            dim=dim,
            nlist=eff_nlist,
            default_nlist=int(nlist),
            fwht_seed=fwht_seed,
            centroids_f32=centroids,
            mu_f32=mu_f32,
            codebook_f32=cb_f32,
            codes_u32=codes_u32,
            scale_bias_f16=sb_f16,
            doc_offsets_i32=offs_i32,
            doc_ids_i64=doc_ids_i64,
            centroid_doc_offsets_i32=c_offs,
            centroid_doc_ids_i32=c_docs,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
            identity_doc_ids=is_identity,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    from_vectors = build

    def append(
        self,
        vecs: np.ndarray | Sequence[np.ndarray],
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        doc_ids: Sequence[int] | np.ndarray | None = None,
    ) -> int:
        """Incrementally append new multi-vector documents against frozen centroids & codebook (O(1) refit)."""
        flat_arr, new_offs = _normalize_multivector_input(vecs, doc_offsets)
        n_new_toks, dim = int(flat_arr.shape[0]), int(flat_arr.shape[1])
        if dim != self.dim:
            raise ValueError(f"Expected token dim {self.dim}, got {dim}")
        n_new_docs = max(0, int(new_offs.size) - 1)
        if n_new_docs == 0:
            if doc_ids is not None:
                _validate_doc_ids_for_insert(doc_ids, 0, self.num_docs)
            return 0

        old_docs = self.num_docs
        old_toks = self.num_tokens

        if old_toks == 0 and self.nlist == 0 and n_new_toks > 0:
            built = IVFMaxSimIndex.build(
                flat_arr,
                new_offs,
                nlist=self.default_nlist,
                doc_ids=doc_ids,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                vector_space=self.vector_space,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            self.nlist = built.nlist
            self.centroids_f32 = built.centroids_f32
            self.mu_f32 = built.mu_f32
            self.codebook_f32 = built.codebook_f32
            self.codes_u32 = built.codes_u32
            self.scale_bias_f16 = built.scale_bias_f16
            if old_docs > 0:
                self.doc_offsets_i32 = np.ascontiguousarray(
                    np.concatenate([self.doc_offsets_i32, built.doc_offsets_i32[1:]], axis=0),
                    dtype=np.int32,
                )
                self.doc_ids_i64 = np.ascontiguousarray(
                    np.concatenate([self.doc_ids_i64, built.doc_ids_i64], axis=0), dtype=np.int64
                )
                self._identity_doc_ids = bool(
                    np.array_equal(self.doc_ids_i64, np.arange(self.doc_ids_i64.size, dtype=np.int64))
                )
                self.centroid_doc_ids_i32 = built.centroid_doc_ids_i32 + np.int32(old_docs)
            else:
                self.doc_offsets_i32 = built.doc_offsets_i32
                self.doc_ids_i64 = built.doc_ids_i64
                self._identity_doc_ids = built._identity_doc_ids
                self.centroid_doc_ids_i32 = built.centroid_doc_ids_i32
            self.centroid_doc_offsets_i32 = built.centroid_doc_offsets_i32
            self.rerank_fp16 = built.rerank_fp16
            self._packed_blocks = None
            return n_new_docs

        new_doc_ids, new_is_id = _validate_doc_ids_for_insert(doc_ids, n_new_docs, old_docs)
        if n_new_toks > 0:
            normed = l2_normalize_f32(flat_arr)
            new_codes_u32, new_sb = encode_pq4d_c16_with_codebook(
                normed,
                self.codebook_f32,
                mu_f32=self.mu_f32,
                r1_f32=self._r1_f32,
                r2_f32=self._r2_f32,
                normalize=False,
                apply_fwht=True,
                return_scale_bias=True,
                use_metal=False,
            )
            tok_c = _assign_to_centroids_chunked(normed, self.centroids_f32)
            add_c_offs, add_c_docs = _build_token_centroid_postings(
                tok_c, new_offs, self.nlist, doc_id_offset=old_docs
            )

            # Merge per-centroid sorted postings (append new higher doc indices to each list)
            old_c_offs = self.centroid_doc_offsets_i32
            old_c_docs = self.centroid_doc_ids_i32
            merged_offs = np.zeros((self.nlist + 1,), dtype=np.int32)
            chunks: list[np.ndarray] = []
            for cid in range(self.nlist):
                o0, o1 = int(old_c_offs[cid]), int(old_c_offs[cid + 1])
                a0, a1 = int(add_c_offs[cid]), int(add_c_offs[cid + 1])
                if o1 > o0:
                    chunks.append(old_c_docs[o0:o1])
                if a1 > a0:
                    chunks.append(add_c_docs[a0:a1])
                merged_offs[cid + 1] = merged_offs[cid] + (o1 - o0) + (a1 - a0)
            self.centroid_doc_offsets_i32 = merged_offs
            self.centroid_doc_ids_i32 = (
                np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.int32)
                if chunks
                else np.empty((0,), dtype=np.int32)
            )

            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes_u32], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )
            if self.rerank_fp16 is not None:
                new_rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
                self.rerank_fp16 = np.ascontiguousarray(
                    np.concatenate([self.rerank_fp16, new_rr], axis=0), dtype=np.float16
                )

        shifted_offs = new_offs[1:] + np.int32(old_toks)
        self.doc_offsets_i32 = np.ascontiguousarray(
            np.concatenate([self.doc_offsets_i32, shifted_offs], axis=0), dtype=np.int32
        )
        self.doc_ids_i64 = np.ascontiguousarray(
            np.concatenate([self.doc_ids_i64, new_doc_ids], axis=0), dtype=np.int64
        )
        self._identity_doc_ids = bool(self._identity_doc_ids and new_is_id)
        self._packed_blocks = None
        return n_new_docs

    def _score_candidate_docs_maxsim(
        self,
        q_norm_single: np.ndarray,
        q_rot_single: np.ndarray,
        q_const_single: np.ndarray,
        cand_internal_docs: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode,
        max_threads: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score ONLY `cand_internal_docs` using zero-temp `pq4d_c16` Fused MaxSim + optional FP16 polish."""
        n_cand = int(cand_internal_docs.size)
        out_sc = np.full((top_k,), -1e30, dtype=np.float32)
        out_id = np.full((top_k,), -1, dtype=np.int64)
        if n_cand == 0:
            return out_sc, out_id

        eff_k = min(int(top_k), n_cand)
        eff_r = min(max(eff_k, eff_rerank_k), n_cand)
        offs = self.doc_offsets_i32

        # Full-corpus zero-copy path when all docs are candidates
        if n_cand == self.num_docs and bool(
            np.array_equal(cand_internal_docs, np.arange(self.num_docs, dtype=np.int32))
        ):
            packed = self._get_packed_blocks(cpu_backend=cpu_backend, max_threads=max_threads)
            doc_sc = pq4d_c16_score_maxsim_fastscan(
                q_rot_single,
                q_const_single,
                self.codebook_f32,
                packed,
                offs,
                self.scale_bias_f16,
                raw_codes=self.codes_u32,
                polish_top_r=max(64, eff_r),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        else:
            # Feature-detect Wave 1 C++ doc_ids MaxSim FastScan if available
            ms_fn = getattr(_cpu_kernels, "pq4d_c16_maxsim_search_topk_fastscan", None)
            if _fn_accepts_kwarg(ms_fn, "doc_ids"):
                packed = self._get_packed_blocks(cpu_backend=cpu_backend, max_threads=max_threads)
                stage1_k = eff_r if (self.rerank_fp16 is not None and eff_rerank_k > 0) else eff_k
                extra_kw: dict[str, Any] = {}
                if _fn_accepts_kwarg(ms_fn, "polish_top_r"):
                    extra_kw["polish_top_r"] = max(64, eff_r)
                c_loc_ids, c_loc_sc = ms_fn(
                    q_rot_single,
                    q_const_single,
                    self.codebook_f32,
                    packed,
                    offs,
                    self.scale_bias_f16,
                    k=stage1_k,
                    raw_codes=self.codes_u32,
                    doc_ids=cand_internal_docs,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    **extra_kw,
                )
                valid = c_loc_ids >= 0
                sel_docs = c_loc_ids[valid].astype(np.int32)
                if sel_docs.size == 0:
                    return out_sc, out_id
                c_ext_ids = self.doc_ids_i64[sel_docs]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
                    rr_sc = np.empty((sel_docs.size,), dtype=np.float32)
                    for ci, d_int in enumerate(sel_docs.tolist()):
                        j0, j1 = int(offs[d_int]), int(offs[d_int + 1])
                        if j1 <= j0:
                            rr_sc[ci] = np.float32(-1e30)
                        else:
                            rr_sc[ci] = np.float32(
                                np.sum(np.max(q_f16 @ self.rerank_fp16[j0:j1].astype(np.float32).T, axis=1))
                            )
                else:
                    rr_sc = c_loc_sc[valid]
                take = min(eff_k, int(sel_docs.size))
                order = np.lexsort((c_ext_ids, -rr_sc))[:take]
                out_sc[:take] = rr_sc[order]
                out_id[:take] = c_ext_ids[order]
                return out_sc, out_id

            starts = offs[cand_internal_docs]
            ends = offs[cand_internal_docs + 1]
            lens = ends - starts
            sub_offsets = np.zeros((n_cand + 1,), dtype=np.int32)
            np.cumsum(lens, out=sub_offsets[1:])
            total_sub_toks = int(sub_offsets[-1])
            if total_sub_toks == 0:
                return out_sc, out_id

            spans = [
                np.arange(int(s), int(e), dtype=np.int32)
                for s, e in zip(starts.tolist(), ends.tolist())
                if e > s
            ]
            flat_toks = np.concatenate(spans)

            # Exact FP16 MaxSim direct fast-path when candidate set already fits inside rerank budget
            if self.rerank_fp16 is not None and eff_rerank_k >= n_cand and total_sub_toks <= 8192:
                q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
                rr_sub = self.rerank_fp16[flat_toks].astype(np.float32)
                tok_sims = (q_f16 @ rr_sub.T).astype(np.float32)
                doc_sc = maxsim_aggregate_cpu(tok_sims, sub_offsets)
                c_ext_ids = self.doc_ids_i64[cand_internal_docs]
                part = (
                    np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                    if eff_k < n_cand
                    else np.arange(n_cand)
                )
                sub_ids = c_ext_ids[part]
                sub_vals = doc_sc[part]
                order = np.lexsort((sub_ids, -sub_vals))
                out_sc[:eff_k] = sub_vals[order]
                out_id[:eff_k] = sub_ids[order]
                return out_sc, out_id

            sub_codes = np.ascontiguousarray(self.codes_u32[flat_toks], dtype=np.uint32)
            sub_sb = np.ascontiguousarray(self.scale_bias_f16[flat_toks], dtype=np.float16)
            eff_thr = 1 if (max_threads == 0 and total_sub_toks <= 4096) else max_threads
            if total_sub_toks >= 64:
                sub_packed = pack_pq4d_c16_fastscan_blocks(
                    sub_codes, cpu_backend=cpu_backend, max_threads=eff_thr
                )
                doc_sc = pq4d_c16_score_maxsim_fastscan(
                    q_rot_single,
                    q_const_single,
                    self.codebook_f32,
                    sub_packed,
                    sub_offsets,
                    sub_sb,
                    raw_codes=sub_codes,
                    polish_top_r=max(64, eff_r),
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
            else:
                tok_sc = pq4d_c16_score_dense_cpu(
                    q_rot_single, q_const_single, self.codebook_f32, sub_codes, sub_sb
                )
                doc_sc = maxsim_aggregate_cpu(tok_sc, sub_offsets)

        if self.rerank_fp16 is not None and eff_rerank_k > 0:
            loc_c = (
                np.argpartition(-doc_sc, eff_r - 1)[:eff_r]
                if eff_r < n_cand
                else np.arange(n_cand)
            )
            sel_docs = cand_internal_docs[loc_c]
            sel_ext = self.doc_ids_i64[sel_docs]
            q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
            rr_sc = np.empty((sel_docs.size,), dtype=np.float32)
            for ci, d_int in enumerate(sel_docs.tolist()):
                j0, j1 = int(offs[d_int]), int(offs[d_int + 1])
                if j1 <= j0:
                    rr_sc[ci] = np.float32(-1e30)
                else:
                    rr_sc[ci] = np.float32(
                        np.sum(np.max(q_f16 @ self.rerank_fp16[j0:j1].astype(np.float32).T, axis=1))
                    )
            order = np.lexsort((sel_ext, -rr_sc))[:eff_k]
            out_sc[:eff_k] = rr_sc[order]
            out_id[:eff_k] = sel_ext[order]
            return out_sc, out_id

        loc_c = (
            np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
            if eff_k < n_cand
            else np.arange(n_cand)
        )
        sel_ext = self.doc_ids_i64[cand_internal_docs[loc_c]]
        sub_vals = doc_sc[loc_c]
        order = np.lexsort((sel_ext, -sub_vals))
        out_sc[:eff_k] = sub_vals[order]
        out_id[:eff_k] = sel_ext[order]
        return out_sc, out_id

    def search(
        self,
        query_toks: np.ndarray,
        top_k: int = 10,
        nprobe: int = 8,
        rerank_k: int | None = None,
        candidate_docs: int | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        cpu_backend: CpuBackendMode = "auto",
        *,
        max_threads: int | None = None,
        query_vector_space: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sublinear multi-vector MaxSim search returning `(scores, doc_ids)`."""
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="IVFMaxSimIndex.search",
        )
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if nprobe <= 0:
            raise ValueError(f"nprobe must be positive, got {nprobe}")

        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        if q_arr.ndim != 3 or int(q_arr.shape[2]) != self.dim:
            raise ValueError(
                f"Expected query_toks shape [Q_toks, {self.dim}] or [N_q, Q_toks, {self.dim}], got {q_arr.shape}"
            )
        n_q = int(q_arr.shape[0])
        n_docs = self.num_docs
        allow_bitset, allowed_docs = _resolve_custom_allow_filter(
            allow_ids, allow_mask, n_docs, self.doc_ids_i64, self._identity_doc_ids
        )
        if n_q == 0 or n_docs == 0 or self.nlist == 0:
            es = np.full((n_q, top_k), -1e30, dtype=np.float32)
            ei = np.full((n_q, top_k), -1, dtype=np.int64)
            return (es[0], ei[0]) if was_2d else (es, ei)

        if allow_bitset is not None:
            assert allowed_docs is not None
            if allowed_docs.size == 0:
                es = np.full((n_q, top_k), -1e30, dtype=np.float32)
                ei = np.full((n_q, top_k), -1, dtype=np.int64)
                return (es[0], ei[0]) if was_2d else (es, ei)

        eff_thr = self.max_threads if max_threads is None else int(max_threads)
        eff_nprobe = min(int(nprobe), self.nlist)
        if self.rerank_fp16 is not None:
            eff_rerank_k = max(int(top_k) * 4, 32) if rerank_k is None else max(0, int(rerank_k))
        else:
            eff_rerank_k = 0
        eff_cand_budget = (
            max(int(top_k) * 16, eff_rerank_k * 4, 256)
            if candidate_docs is None
            else max(int(top_k), eff_rerank_k, int(candidate_docs))
        )

        q_normed = l2_normalize_f32(q_arr)
        out_sc = np.full((n_q, top_k), -1e30, dtype=np.float32)
        out_id = np.full((n_q, top_k), -1, dtype=np.int64)

        # Direct allowed bypass when filter is highly selective (guarantees 1.00 exact recall at 1% selectivity!)
        direct_all_allowed = False
        if allow_bitset is not None:
            assert allowed_docs is not None
            if int(allowed_docs.size) <= max(eff_cand_budget, 512) or eff_nprobe >= self.nlist:
                direct_all_allowed = True

        full_unfiltered = allow_bitset is None and eff_nprobe >= self.nlist and candidate_docs is None
        all_docs_arange = np.arange(n_docs, dtype=np.int32) if full_unfiltered else None

        c_offs = self.centroid_doc_offsets_i32
        c_docs = self.centroid_doc_ids_i32
        cent_t = np.ascontiguousarray(self.centroids_f32.T, dtype=np.float32)
        doc_coarse = np.zeros((n_docs,), dtype=np.float32)
        tok_gain = np.zeros((n_docs,), dtype=np.float32)

        for qi in range(n_q):
            q_mat = q_normed[qi]
            q_rot, q_const = _prepare_pq4d_queries_cpu(
                q_mat, self.mu_f32, self._r1_f32, self._r2_f32
            )

            if direct_all_allowed:
                assert allowed_docs is not None
                sc_q, id_q = self._score_candidate_docs_maxsim(
                    q_mat,
                    q_rot,
                    q_const,
                    allowed_docs,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
                out_sc[qi] = sc_q
                out_id[qi] = id_q
                continue

            if full_unfiltered:
                assert all_docs_arange is not None
                sc_q, id_q = self._score_candidate_docs_maxsim(
                    q_mat,
                    q_rot,
                    q_const,
                    all_docs_arange,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
                out_sc[qi] = sc_q
                out_id[qi] = id_q
                continue

            # PLAID-style coarse token-centroid interaction routing
            q_c_sims = q_mat @ cent_t  # [Q_toks, nlist]
            doc_coarse.fill(np.float32(0.0))
            touched_any = False

            for ti in range(int(q_mat.shape[0])):
                sim_row = q_c_sims[ti]
                if eff_nprobe < self.nlist:
                    top_c = np.argpartition(-sim_row, eff_nprobe - 1)[:eff_nprobe]
                else:
                    top_c = np.arange(self.nlist, dtype=np.int32)
                # Sort ASCENDING by centroid similarity so highest-sim centroid overwrites lower ones per doc!
                asc = np.argsort(sim_row[top_c])
                top_c_asc = top_c[asc]
                floor_s = float(np.min(sim_row)) - 1e-4

                tok_gain.fill(np.float32(0.0))
                for cid in top_c_asc.tolist():
                    p0, p1 = int(c_offs[cid]), int(c_offs[cid + 1])
                    if p1 > p0:
                        gain = np.float32(float(sim_row[cid]) - floor_s)
                        tok_gain[c_docs[p0:p1]] = gain
                        touched_any = True
                doc_coarse += tok_gain

            if allow_bitset is not None:
                assert allowed_docs is not None
                n_allowed = int(allowed_docs.size)
                row_allowed = doc_coarse[allowed_docs]
                eff_c = min(eff_cand_budget, n_allowed)
                if eff_c < n_allowed:
                    loc_top = np.argpartition(-row_allowed, eff_c - 1)[:eff_c]
                    cand_int = np.sort(allowed_docs[loc_top])
                else:
                    cand_int = allowed_docs
            else:
                if not touched_any:
                    continue
                hit_docs = np.flatnonzero(doc_coarse > np.float32(0.0)).astype(np.int32)
                if hit_docs.size == 0:
                    continue
                if hit_docs.size > eff_cand_budget:
                    hit_scores = doc_coarse[hit_docs]
                    loc_top = np.argpartition(-hit_scores, eff_cand_budget - 1)[:eff_cand_budget]
                    cand_int = np.sort(hit_docs[loc_top])
                else:
                    cand_int = hit_docs

            sc_q, id_q = self._score_candidate_docs_maxsim(
                q_mat,
                q_rot,
                q_const,
                cand_int,
                top_k=int(top_k),
                eff_rerank_k=eff_rerank_k,
                cpu_backend=cpu_backend,
                max_threads=eff_thr,
            )
            out_sc[qi] = sc_q
            out_id[qi] = id_q

        return (out_sc[0], out_id[0]) if was_2d else (out_sc, out_id)

    def save_mmap(self, dir_path: Path | str) -> Path:
        """Persist `IVFMaxSimIndex` as 64-byte-aligned binary shards + JSON manifest for zero-copy `mmap`."""
        out_dir = Path(dir_path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        sections, total_bytes = _write_aligned_shard(
            out_dir,
            _IVF_MAXSIM_MAGIC,
            [
                ("centroids_f32", self.centroids_f32),
                ("mu_f32", self.mu_f32),
                ("codebook_f32", self.codebook_f32),
                ("codes_u32", self.codes_u32),
                ("scale_bias_f16", self.scale_bias_f16),
                ("doc_offsets_i32", self.doc_offsets_i32),
                ("doc_ids_i64", self.doc_ids_i64),
                ("centroid_doc_offsets_i32", self.centroid_doc_offsets_i32),
                ("centroid_doc_ids_i32", self.centroid_doc_ids_i32),
            ],
            filename="index.bin",
        )

        rerank_sections: dict[str, dict[str, Any]] | None = None
        rerank_path = out_dir / "rerank.f16"
        if self.rerank_fp16 is not None:
            rerank_sections, _ = _write_aligned_shard(
                out_dir,
                _IVF_MAXSIM_MAGIC,
                [("rerank_fp16", self.rerank_fp16)],
                filename="rerank.f16",
            )
        elif rerank_path.exists() and not rerank_path.is_symlink():
            rerank_path.unlink(missing_ok=True)

        manifest: dict[str, Any] = {
            "schemaVersion": _IVF_SCHEMA_VERSION,
            "format": "ivf_maxsim_mmap_v1",
            "alignment": _IVF_ALIGN,
            "totalBytes": int(total_bytes),
            "dim": int(self.dim),
            "nlist": int(self.nlist),
            "defaultNlist": int(self.default_nlist),
            "numDocs": int(self.num_docs),
            "numTokens": int(self.num_tokens),
            "fwhtSeed": int(self.fwht_seed),
            "vectorSpace": self.vector_space,
            "identityDocIds": bool(self._identity_doc_ids),
            "sections": sections,
            "rerankSections": rerank_sections,
        }
        raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest_path = out_dir / "manifest.json"
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest.json.", suffix=".tmp", dir=str(out_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw_manifest)
            os.replace(tmp_path, manifest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_dir

    @classmethod
    def load_mmap(
        cls,
        dir_path: Path | str,
        *,
        load_rerank: bool = True,
        madvise: bool = True,
        willneed: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFMaxSimIndex:
        """Open a 64-byte-aligned `IVFMaxSimIndex` via read-only zero-copy `mmap` (`madvise`)."""
        base = Path(dir_path).expanduser()
        if base.is_symlink():
            raise ValueError(f"IVFMaxSimIndex mmap directory must not be a symlink: {dir_path}")
        resolved_dir = base.resolve(strict=True)
        if not resolved_dir.is_dir():
            raise ValueError(f"IVFMaxSimIndex mmap path is not a directory: {resolved_dir}")

        manifest_path = resolved_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Missing or invalid manifest.json in {resolved_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schemaVersion") != _IVF_SCHEMA_VERSION
            or manifest.get("format") != "ivf_maxsim_mmap_v1"
        ):
            raise ValueError(f"Unsupported IVFMaxSimIndex manifest in {manifest_path}")

        file_obj, mm, views = _open_aligned_shard(
            resolved_dir / "index.bin",
            _IVF_MAXSIM_MAGIC,
            manifest["sections"],
            madvise=madvise,
            advice_names=("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_RANDOM",),
        )
        rr_file: Any | None = None
        rr_mm: mmap.mmap | None = None
        rr_view: np.ndarray | None = None
        try:
            rr_secs = manifest.get("rerankSections")
            if load_rerank and isinstance(rr_secs, dict):
                rr_file, rr_mm, rr_views = _open_aligned_shard(
                    resolved_dir / "rerank.f16",
                    _IVF_MAXSIM_MAGIC,
                    rr_secs,
                    madvise=madvise,
                    advice_names=("MADV_RANDOM",),
                )
                rr_view = rr_views.get("rerank_fp16")

            obj = cls(
                dim=int(manifest["dim"]),
                nlist=int(manifest["nlist"]),
                default_nlist=int(manifest.get("defaultNlist", max(1, int(manifest["nlist"])))),
                fwht_seed=int(manifest["fwhtSeed"]),
                centroids_f32=views["centroids_f32"],
                mu_f32=views["mu_f32"],
                codebook_f32=views["codebook_f32"],
                codes_u32=views["codes_u32"],
                scale_bias_f16=views["scale_bias_f16"],
                doc_offsets_i32=views["doc_offsets_i32"],
                doc_ids_i64=views["doc_ids_i64"],
                centroid_doc_offsets_i32=views["centroid_doc_offsets_i32"],
                centroid_doc_ids_i32=views["centroid_doc_ids_i32"],
                rerank_fp16=rr_view,
                vector_space=manifest.get("vectorSpace"),
                identity_doc_ids=bool(manifest.get("identityDocIds", True)),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            obj._mmap_handle = mm
            obj._mmap_file = file_obj
            obj._rerank_mmap_handle = rr_mm
            obj._rerank_mmap_file = rr_file
            return obj
        except BaseException:
            views.clear()
            if rr_mm is not None:
                with contextlib.suppress(BufferError):
                    rr_mm.close()
            if rr_file is not None:
                rr_file.close()
            with contextlib.suppress(BufferError):
                mm.close()
            file_obj.close()
            raise


__all__ = [
    "IVFMaxSimIndex",
    "IVFPQ4DIndex",
    "pack_allow_bitset",
]
