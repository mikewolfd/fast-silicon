"""Packed 10-bit dense document refinement for PQ4D v3 indexes."""

from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import stat
import subprocess
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from . import cpu_kernels as ck

SHIFTS = np.array([0, 2, 4, 6], np.uint8)


def encode_rows(docs):
    n, dim = docs.shape
    if dim % 4:
        raise ValueError("packed row width must be divisible by four")
    high = np.empty((n, dim), np.int8)
    low = np.empty((n, dim // 4), np.uint8)
    scales = np.empty(n, np.float16)
    for offset in range(0, n, 1024):
        sl = slice(offset, offset + 1024)
        rows = docs[sl]
        max_abs = np.max(np.abs(rows), axis=1)
        scales[sl] = np.where(max_abs > 0, max_abs / 511, 1 / 511)
        values = np.rint(rows / scales[sl, None].astype(np.float32)).clip(-511, 511).astype(np.int16)
        high[sl] = (values >> 2).astype(np.int8)
        bits = (values & 3).astype(np.uint8).reshape(len(values), dim // 4, 4)
        low[sl] = np.bitwise_or.reduce(bits << SHIFTS, axis=-1)
    return high, low, scales


def unpack_rows(high, low):
    bits = ((low[..., None] >> SHIFTS) & 3).reshape(high.shape)
    return high.astype(np.int16) * 4 + bits


@cache
def _metal_source(dim):
    name = f"packed10_gather_dot_d{dim}"
    source = f"""
        constexpr uint dim = {dim}u;
        const uint row = threadgroup_position_in_grid.y;
        const uint rank = 4u * threadgroup_position_in_grid.x + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint depth = ids_shape[1];
        if (rank >= depth) return;
        const size_t cand = (size_t)row * depth + rank;
        const uint doc = ids[cand];
        if (doc >= uint(high_shape[0])) {{
            if (!lane) scores[cand] = -INFINITY;
            return;
        }}
        const size_t offset = (size_t)doc * dim;
        const size_t query_offset = (size_t)row * dim;
        float acc = 0;
        for (uint j = lane; j < dim / 4u; j += 32u) {{
            const uint byte = (uint)low[offset / 4u + j];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {{
                const uint coord = 4u * j + k;
                const int v = 4 * int(high[offset + coord]) + int((byte >> (k * 2u)) & 3u);
                acc = fma(float(q[query_offset + coord]), float(v), acc);
            }}
        }}
        const float total = simd_sum(acc);
        if (!lane) scores[cand] = total * float(scales[doc]);
    """
    return name, source


_REFINEMENT_COMMON_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// Scales are finite non-negative IEEE binary16 values, validated when opening the index.
static inline float fp16_scale(uint16_t v) {
    const uint32_t exp = v >> 10;
    if (exp == 0) return float(v & 1023) * 0x1p-24f;
    const uint32_t bits = ((exp + 112) << 23) | ((uint32_t(v) & 1023) << 13);
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template<class Work>
static void refinement_ranges(int nq, int depth, int dim, int max_threads, Work work) {
    int threshold = 256 * 1024;
#if defined(__APPLE__) && defined(__aarch64__)
    // A single 128 x 1024 shortlist can already amortize dispatch on Apple Silicon.
    if (nq == 1) threshold = 128 * 1024;
#endif
    if (max_threads == 1 || int64_t(nq) * depth * dim < threshold) {
        work(0, nq, 0, depth);
        return;
    }
    const int chunks = std::min(detect_worker_threads(max_threads), nq == 1 ? depth : nq);
    parallel_for_chunks(chunks, [&](int t) {
        if (nq == 1) {
            work(0, 1, int(int64_t(depth) * t / chunks), int(int64_t(depth) * (t + 1) / chunks));
        } else {
            work(int(int64_t(nq) * t / chunks), int(int64_t(nq) * (t + 1) / chunks), 0, depth);
        }
    });
}
"""

_CPP_SOURCE = r"""
// Called after stage-one scanning completes. Each worker owns disjoint scores.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

using F4 = float __attribute__((vector_size(16)));
using I4 = int32_t __attribute__((vector_size(16)));
using C4 = int8_t __attribute__((vector_size(4)));

static void score_candidates(const float* queries, const int32_t* ids,
                                const int8_t* high, const uint8_t* low, const uint16_t* scales,
                                int n_queries, int depth, int dim, int n_docs, float* scores) {
    for (int qi = 0; qi < n_queries; ++qi) {
        const float* query = queries + size_t(qi) * dim;
        for (int r = 0; r < depth; ++r) {
            size_t candidate = size_t(qi) * depth + r;
            const int32_t id = ids[candidate];
            if (id < 0 || id >= n_docs) {
                scores[candidate] = -INFINITY;
                continue;
            }
            const int8_t* h = high + size_t(id) * dim;
            const uint8_t* l = low + size_t(id) * (dim / 4);
            F4 sum = {};
            for (int d = 0; d < dim; d += 4) {
                F4 q;
                C4 top;
                std::memcpy(&q, query + d, sizeof(q));
                std::memcpy(&top, h + d, sizeof(top));
                const int bottom = l[d / 4];
                I4 bits = I4{bottom, bottom, bottom, bottom} >> I4{0, 2, 4, 6};
                I4 values = __builtin_convertvector(top, I4) * 4 + (bits & 3);
                sum += q * __builtin_convertvector(values, F4);
            }
            scores[candidate] = (sum[0] + sum[1] + sum[2] + sum[3]) * fp16_scale(scales[id]);
        }
    }
}
extern "C" __attribute__((visibility("default"))) void packed10_scores(
        const float* queries, const int32_t* ids, const int8_t* high, const uint8_t* low,
        const uint16_t* scales, int nq, int depth, int dim, int docs, int max_threads, float* scores) {
    refinement_ranges(nq, depth, dim, max_threads, [&](int qb, int qe, int rb, int re) {
        const size_t offset = size_t(qb) * depth + rb;
        score_candidates(queries + size_t(qb) * dim, ids + offset, high, low, scales,
                         qe - qb, re - rb, dim, docs, scores + offset);
    });
}

"""


@cache
def _cpu_kernel(mode="portable_cpp"):
    try:
        lib = ck._compile_shared_kernel(
            "vpack_packed10",
            ck._COMMON_RUNTIME_CPP + _REFINEMENT_COMMON_CPP + _CPP_SOURCE,
            mode,
            isa_info=ck.detect_cpu_isa() if mode == "avx2" else None,
            extra_flags=["-ffp-contract=off"] if mode == "avx2" else None,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if lib is None:
        return None
    fn = lib.packed10_scores
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn.restype = None
    return fn


@cache
def _metal_kernel(dim):
    import mlx.core as mx

    name, source = _metal_source(dim)
    return mx.fast.metal_kernel(
        name=name, input_names=["q", "ids", "high", "low", "scales"], output_names=["scores"], source=source
    )


@dataclass
class Packed10:
    precision = "packed10"
    section = "rerank_p10"
    suffix = "p10"
    digest_key = "packed10Sha256"
    low_divisor = 4
    group_width = 4
    encode_planes = staticmethod(encode_rows)

    @staticmethod
    def scale_shape(count, dim):
        return (count,)

    @classmethod
    def bytes_per_row(cls, dim):
        return dim + dim // cls.low_divisor + 2 * int(np.prod(cls.scale_shape(1, dim)))

    @staticmethod
    def native_kernel(mode="portable_cpp"):
        return _cpu_kernel(mode)

    @staticmethod
    def gpu_kernel(dim):
        return _metal_kernel(dim)

    def fallback_dot(self, query, ids):
        values = unpack_rows(self.high[ids], self.low[ids])
        return np.einsum("d,rd->r", query, values, dtype=np.float32) * self.scales[ids]

    high: np.ndarray
    low: np.ndarray
    scales: np.ndarray
    _device: tuple[Any, ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        n, dim = self.high.shape
        if (
            dim <= 0
            or dim % self.group_width
            or self.high.dtype != np.int8
            or self.low.shape != (n, dim // self.low_divisor)
            or self.low.dtype != np.uint8
            or self.scales.shape != self.scale_shape(n, dim)
            or self.scales.dtype != np.float16
            or not all(a.flags.c_contiguous for a in (self.high, self.low, self.scales))
            or not np.all(np.isfinite(self.scales))
            or not np.all(self.scales > 0)
        ):
            raise ValueError(f"Invalid {self.precision} row planes or scales")

    @classmethod
    def encode(cls, docs):
        if not np.all(np.isfinite(docs)):
            raise ValueError(f"{cls.precision} requires finite normalized document vectors")
        return cls(*cls.encode_planes(docs))

    def append(self, docs):
        extra = self.encode_planes(docs)
        return type(self)(
            *(
                np.concatenate((a, b), axis=0)
                for a, b in zip((self.high, self.low, self.scales), extra, strict=True)
            )
        )

    @property
    def nbytes(self):
        return self.high.nbytes + self.low.nbytes + self.scales.nbytes

    def payload_parts(self) -> tuple[memoryview, ...]:
        # memoryview.cast rejects empty multidimensional shapes.
        return tuple(memoryview(a.reshape(-1)).cast("B") for a in (self.high, self.low, self.scales))

    def reconstruct(self, vidx):
        values = unpack_rows(self.high[vidx], self.low[vidx]).astype(np.float32)
        return values * self.scales[vidx][..., None]

    def cpu_scores(self, queries, ids, backend, max_threads=0):
        q = np.ascontiguousarray(queries, dtype=np.float32)
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        self._check_shapes(q, ids)
        if len(self.scales) == 0:
            return np.full(ids.shape, -np.inf, np.float32)
        mode = ck.resolve_cpu_backend(backend)
        fn = None if mode == "numpy" else self.native_kernel("avx2" if mode == "avx2" else "portable_cpp")
        if fn is None and mode == "avx2":
            fn = self.native_kernel("portable_cpp")
        if fn is None:
            # Bound temporary gathers even when a caller requests an exhaustive rerank.
            scores = np.empty(ids.shape, np.float32)
            for qi, row in enumerate(ids):
                for start in range(0, len(row), 64):
                    c = row[start : start + 64]
                    valid = (c >= 0) & (c < len(self.scales))
                    partial = self.fallback_dot(q[qi], np.where(valid, c, 0))
                    scores[qi, start : start + len(c)] = np.where(valid, partial, -np.inf)
            return scores
        out = np.empty(ids.shape, np.float32)
        fn(
            *(a.ctypes.data for a in (q, ids, self.high, self.low, self.scales)),
            *ids.shape,
            q.shape[1],
            len(self.scales),
            max_threads,
            out.ctypes.data,
        )
        return out

    def _check_shapes(self, q, ids):
        if q.ndim != 2 or ids.ndim != 2 or q.shape[0] != ids.shape[0] or q.shape[1] != self.high.shape[1]:
            raise ValueError(f"{self.precision} expects one candidate row per matching query vector")

    def metal_buffers(self, mx):
        if self._device is None:
            self._device = tuple(mx.array(a) for a in (self.high, self.low, self.scales))
        return self._device

    def metal_scores(self, mx, q, ids):
        self._check_shapes(q, ids)
        n, depth = ids.shape
        kern = self.gpu_kernel(q.shape[1])
        # Refined dot scores accumulate in float32 to preserve near-tie ranking.
        (out,) = kern(  # guard: allow-fp32
            inputs=[q.astype(mx.float16), ids.astype(mx.uint32), *self.metal_buffers(mx)],
            output_shapes=[(n, depth)],
            output_dtypes=[mx.float32],  # guard: allow-fp32
            grid=(((depth + 3) // 4) * 128, n, 1),
            threadgroup=(128, 1, 1),
        )
        return out

    def topk(self, q, ids, k, *, mx, backend, max_threads=0):
        if ids.shape[1] == 0:
            scores = np.empty(ids.shape, np.float32)
        elif mx is None:
            scores = self.cpu_scores(q, ids, backend, max_threads)
        else:
            device_scores = self.metal_scores(mx, mx.array(q), mx.array(ids))
            mx.eval(device_scores)  # guard: allow-eval
            scores = np.asarray(device_scores)
        return sorted_topk(ids, scores, k, len(self.scales))


def sorted_topk(ids, scores, k, n_docs):
    valid = (ids >= 0) & (ids < n_docs) & np.isfinite(scores)
    ranked_scores = np.where(valid, scores, -np.inf)
    best = np.lexsort((ids, -ranked_scores), axis=1)[:, :k]
    # Gather just the winners. Only allocate padded outputs when there
    # are fewer candidate columns than the requested width.
    rows = np.arange(len(ids))[:, None]
    keep = valid[rows, best]
    chosen = np.where(keep, ids[rows, best].astype(np.int32, copy=False), -1)
    values = np.where(keep, scores[rows, best], -1e30).astype(np.float32, copy=False)
    if best.shape[1] == k:
        return chosen, values
    out_i = np.full((len(ids), k), -1, np.int32)
    out_s = np.full((len(ids), k), -1e30, np.float32)
    out_i[:, : best.shape[1]] = chosen
    out_s[:, : best.shape[1]] = values
    return out_i, out_s


def load_buffer(buffer, offset, count, dim, digest, row_type=Packed10):
    high_bytes = count * dim
    low_bytes = high_bytes // row_type.low_divisor
    size = count * row_type.bytes_per_row(dim)
    with memoryview(buffer)[offset : offset + size] as payload:
        actual = "sha256:" + hashlib.sha256(payload).hexdigest()
    if actual != digest:
        raise ValueError(f"{row_type.precision} refinement digest mismatch")
    high = np.frombuffer(buffer, dtype=np.int8, count=high_bytes, offset=offset).reshape(count, dim)
    low = np.frombuffer(buffer, dtype=np.uint8, count=low_bytes, offset=offset + high_bytes).reshape(
        count, dim // row_type.low_divisor
    )
    shape = row_type.scale_shape(count, dim)
    scales = np.frombuffer(
        buffer, dtype="<f2", count=int(np.prod(shape)), offset=offset + high_bytes + low_bytes
    ).reshape(shape)
    return row_type(high, low, scales)


def open_external(path: Path, count, dim, digest, row_type=Packed10):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"Cannot open {row_type.precision} refinement sidecar {path.name!r}") from exc
    handle = os.fdopen(fd, "rb")
    mapped = None
    try:
        st = os.fstat(fd)
        size = count * row_type.bytes_per_row(dim)
        if not stat.S_ISREG(st.st_mode) or st.st_size != size:
            raise ValueError(f"Invalid {row_type.precision} refinement sidecar size or type")
        mapped = mmap.mmap(fd, 0, access=mmap.ACCESS_READ) if size else None
        rows = load_buffer(mapped if mapped is not None else b"", 0, count, dim, digest, row_type)
        return rows, handle, mapped
    except BaseException:
        if mapped is not None:
            try:
                mapped.close()
            except BufferError:
                pass
        handle.close()
        raise
