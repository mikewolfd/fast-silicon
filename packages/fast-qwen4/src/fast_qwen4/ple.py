"""CPU-ahead Qwen4 N-gram lookup and stateful per-layer embedding (PLE)."""

from bisect import bisect_right
from collections import OrderedDict
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.hw_check import host_phys_memory_gib

from .hc import Qwen4RMSNorm, _pack_into, _project

_EOS = 248044
_GAMMA = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1
_PREFIX = "layers.1.ple.ple_embedding.ngram_embedding"
_DTYPES = {
    "U32": "<u4",
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "F8_E4M3": "u1",
}
_Q4 = ("U32", "BF16", "BF16")
_MAGIC = b"QW4PLE01"
_HEADER = struct.Struct("<8sQQ32s")
_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)


def should_use_ple_mmap(ple_mmap="auto", profile="batch", host_ram_gib=None) -> bool:
    if ple_mmap is True or ple_mmap == "on":
        return True
    if ple_mmap is False or ple_mmap == "off":
        return False
    if ple_mmap != "auto":
        raise ValueError("ple_mmap must be auto, on, off, or a bool")
    ram = host_phys_memory_gib(default=48.0) if host_ram_gib is None else host_ram_gib
    return profile == "interactive" or ram < 64


def _host_ints(value):
    if isinstance(value, mx.array):
        raise TypeError("provide CPU token IDs/history, not an MLX array")
    a = np.asarray(value)
    if a.dtype.kind not in "iu" and a.size:
        raise TypeError("token IDs/history must be integers")
    return a.astype(np.int64, copy=False)


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _shift_right_ignore_eos(token_ids, shift: int, eos_token_id: int = _EOS):
    if shift < 0:
        raise ValueError("negative shift")
    if not shift or not token_ids.shape[1]:
        return token_ids
    positions = np.arange(token_ids.shape[1], dtype=np.int64)
    eos = np.maximum.accumulate(
        np.where(token_ids == eos_token_id, positions, -1), axis=1
    )
    previous_eos = np.pad(eos[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    source = positions - shift
    # EOS itself can see the preceding segment. The following token cannot.
    return np.where(
        source > previous_eos, token_ids[:, np.maximum(source, 0)], eos_token_id
    )


def _is_prime(value):
    return value == 2 or (
        value > 2
        and value % 2
        and all(value % d for d in range(3, math.isqrt(value) + 1, 2))
    )


class NGramHasher:
    def __init__(
        self,
        *,
        vocab_size=248320,
        ngram_size=3,
        heads_per_ngram=8,
        vocab_size_base=10_000_000,
        ple_layer_index=0,
        seed=1234,
        eos_token_id=_EOS,
        vocab_divisor=512,
    ):
        if (
            ngram_size < 2
            or heads_per_ngram < 1
            or ple_layer_index < 0
            or vocab_divisor < 1
        ):
            raise ValueError("invalid N-gram layout")
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = self.context_len * heads_per_ngram
        self.eos_token_id = (
            eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        )
        half_bound = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
        seed += 10007 * ple_layer_index
        self.layer_multipliers = np.array(
            [
                2 * (_splitmix64(seed + _GAMMA * i) % half_bound) + 1
                for i in range(1, ngram_size + 1)
            ],
            dtype=np.int64,
        )
        primes = []
        candidate = max(2, vocab_size_base)
        while len(primes) < (ple_layer_index + 1) * self.ngram_heads:
            if _is_prime(candidate):
                primes.append(candidate)
            candidate += 1
        self.moduli = np.array(primes[-self.ngram_heads :], dtype=np.int64)
        self.offsets = np.cumsum(self.moduli) - self.moduli
        self.row_count = (
            (int(self.moduli.sum()) + vocab_divisor - 1) // vocab_divisor
        ) * vocab_divisor

    def hash(self, token_ids, prev_tokens=None):
        """Return (row_ids [B,T,heads], next_history [B,2] by default)."""
        tokens = _host_ints(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        shape = (tokens.shape[0], self.context_len)
        prev = (
            np.full(shape, self.eos_token_id, dtype=np.int64)
            if prev_tokens is None
            else _host_ints(prev_tokens)
        )
        if prev.shape != shape:
            raise ValueError(f"prev_tokens must have shape {shape}")
        history = np.concatenate([prev, tokens], axis=1)
        mixed = tokens * self.layer_multipliers[0]
        blocks = []
        for shift in range(1, self.context_len + 1):
            shifted = _shift_right_ignore_eos(history, shift, self.eos_token_id)[
                :, self.context_len :
            ]
            mixed ^= shifted * self.layer_multipliers[shift]
            heads = slice(
                (shift - 1) * self.heads_per_ngram, shift * self.heads_per_ngram
            )
            blocks.append(mixed[..., None] % self.moduli[heads] + self.offsets[heads])
        return np.concatenate(blocks, axis=-1), history[:, -self.context_len :].copy()


@dataclass(frozen=True)
class _TensorRange:
    file: "SafeTensorMMap"
    offset: int
    shape: tuple
    kind: str

    @property
    def row_bytes(self):
        return math.prod(self.shape[1:]) * np.dtype(_DTYPES[self.kind]).itemsize

    def read(self, row=0, count=1):
        if row < 0 or count < 0 or row + count > (self.shape[0] if self.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        return self.file.read(
            self.offset + row * self.row_bytes, count * self.row_bytes
        )


class SafeTensorMMap:
    """Read only the header and requested byte ranges. Positional reads share no cursor."""

    def __init__(self, path, *, use_mmap=True):
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(self._fd, 45, 0)  # F_RDAHEAD = 0 for random row reads
            except OSError:
                pass
        self._map = None
        try:
            st = os.fstat(self._fd)
            self.size = st.st_size
            self.identity = self._identity(st)
            (header_size,) = struct.unpack("<Q", self.read(0, 8))
            if not 0 < header_size <= min(self.size - 8, 100_000_000):
                raise ValueError("invalid safetensors header size")
            header = self.read(8, header_size)
            self.header_digest = hashlib.sha256(header).hexdigest()
            self.tensors = json.loads(header)
            if not isinstance(self.tensors, dict):
                raise ValueError("invalid safetensors header")
            self.data_offset = 8 + header_size
            if use_mmap:
                self.map()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _identity(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def unchanged(self):
        return self.identity == self._identity(os.fstat(self._fd))

    def read(self, offset, size):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if self._map is not None:
            return self._map[offset : offset + size]
        data = os.pread(self._fd, size, offset)
        if len(data) != size:
            raise OSError("short safetensors read")
        return data

    def map(self):
        """Use read-only mmap instead of pread for this file."""
        if self._map is None:
            self._map = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        return self

    def tensor(self, name):
        info = self.tensors[name]
        kind = info["dtype"]
        shape = tuple(info["shape"])
        lo, hi = info["data_offsets"]
        if (
            kind not in _DTYPES
            or any(
                not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape
            )
            or lo < 0
            or hi - lo != math.prod(shape) * np.dtype(_DTYPES[kind]).itemsize
            or self.data_offset + hi > self.size
        ):
            raise ValueError(f"unsupported or invalid safetensors range for {name}")
        return _TensorRange(self, self.data_offset + lo, shape, kind)

    def close(self):
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf16_bits(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    upper = (bits >> 16).astype(np.uint16)
    return np.where(np.isnan(x), upper | np.uint16(0x40), rounded)


def _decode(data, kind):
    a = np.frombuffer(data, dtype=_DTYPES[kind])
    if kind == "F8_E4M3":
        exp = (a >> 3) & 15
        frac = a & 7
        magnitude = np.ldexp(
            frac / 8.0 + (exp != 0), np.maximum(exp, 1).astype(int) - 7
        )
        magnitude[(exp == 15) & (frac == 7)] = np.nan
        return np.where(a & 128, -magnitude, magnitude).astype(np.float32)
    return _from_bf16(a) if kind == "BF16" else a.astype(np.float32)


def _dequant_rows(packed, scales, biases):
    codes = (packed[..., None] >> _SHIFTS) & 15
    codes = codes.reshape(packed.shape[0], -1, 32).astype(np.float32)
    return (
        codes * _from_bf16(scales)[..., None] + _from_bf16(biases)[..., None]
    ).reshape(packed.shape[0], -1)


def _read_qos():
    if sys.platform == "darwin":
        # USER_INITIATED favors performance cores without pinning worker threads.
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x19, 0)


class DiskBackedShardedEmbedding:
    """Row-addressable PLE table. No checkpoint-sized MLX arrays are created.

    Accept a directory of safetensors, a single file, or an iterable of files.
    Mapped mode defaults to parallel pread for random reads. Resident mode
    keeps just the selected table's packed/dense bytes in CPU memory.
    """

    def __init__(
        self,
        source,
        *,
        prefix=_PREFIX,
        use_mmap=True,
        sidecar=None,
        workers=8,
        hasher=None,
        row_width=None,
        scale_quantized=True,
        max_entries=65536,
    ):
        self.hasher = hasher
        self.use_mmap = use_mmap
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("workers must be positive")
        self._files = []
        self._pool = None
        self._pool_pid = None
        self._side_fd = None
        self._resident = {}
        self._resident_side = None
        self._closed = False
        self._row_cache = OrderedDict()
        self._row_cache_lock = Lock()
        if max_entries < 0:
            raise ValueError("row cache capacity must be nonnegative")
        self._max_entries = max_entries
        self._expected_row_width = row_width
        self._scale_quantized = scale_quantized
        if isinstance(source, (str, os.PathLike)):
            path = Path(source)
            source = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        try:
            self._open(source, prefix)
            if sidecar is not None:
                self._open_sidecar(sidecar)
            if not use_mmap:
                if self._side_fd is not None:
                    self._rows_per_chunk = (64 << 20) // self.row_stride
                    self._resident_side = [
                        self._read_at(
                            self._side_fd,
                            _HEADER.size + start * self.row_stride,
                            min(self._rows_per_chunk, self.row_count - start)
                            * self.row_stride,
                        )
                        for start in range(0, self.row_count, self._rows_per_chunk)
                    ]
                else:
                    for shard in self._shards:
                        for tensor in shard:
                            self._resident[tensor] = tensor.read(count=tensor.shape[0])
        except BaseException:
            self.close()
            raise

    def _open(self, source, prefix):
        root = (
            r"(?:(?:language_model|model)\.)*" if prefix.startswith("layers.") else ""
        )
        prefix_re = root + re.escape(prefix)
        marker = re.compile(
            prefix_re
            + r"\.(?:shards\.(\d+)\.(weight|scales|biases)|shard_(\d+)(?:\.(weight))?)"
        )
        scale_re = re.compile(prefix_re + r"\.weight_scale")
        entries = {}
        scale = None
        for path in source:
            with_file = SafeTensorMMap(path, use_mmap=False)
            matched = False
            try:
                for name in with_file.tensors:
                    if match := marker.fullmatch(name):
                        index = (
                            match.group(1)
                            if match.group(1) is not None
                            else match.group(3)
                        )
                        column = (
                            match.group(2) if match.group(2) is not None else "weight"
                        )
                        shard = entries.setdefault(int(index), {})
                        if column in shard:
                            raise ValueError(f"duplicate PLE tensor {name}")
                        shard[column] = with_file.tensor(name)
                        matched = True
                    elif scale_re.fullmatch(name):
                        if scale is not None:
                            raise ValueError("duplicate PLE weight_scale")
                        scale = with_file.tensor(name)
                        matched = True
            except BaseException:
                with_file.close()
                raise
            if matched:
                self._files.append(with_file)
            else:
                with_file.close()
        if not entries or sorted(entries) != list(range(len(entries))):
            raise ValueError("PLE shards must be contiguous starting at zero")

        self._scale = None
        if scale is not None:
            if math.prod(scale.shape) != 1 or scale.kind not in ("BF16", "F16", "F32"):
                raise ValueError("PLE weight_scale must be a floating scalar")
            self._scale = _decode(scale.read(), scale.kind)[0]

        self._shards = []
        self._layouts = []
        offsets = [0]
        for i in range(len(entries)):
            shard = entries[i]
            w = shard.get("weight")
            if w is None or len(w.shape) != 2:
                raise ValueError("PLE weight must be a row matrix")
            if w.kind == "U32":
                if set(shard) != {"weight", "scales", "biases"}:
                    raise ValueError("affine PLE requires scales and biases")
                tensors = tuple(shard[k] for k in ("weight", "scales", "biases"))
                scale, bias = tensors[1:]
                if len(scale.shape) != 2:
                    raise ValueError("invalid PLE affine scale matrix")
                width = self._expected_row_width or scale.shape[1] * 32
                group, group_remainder = divmod(width, scale.shape[1])
                bits, leftover = divmod(w.shape[1] * 32, width)
                if (
                    leftover
                    or bits not in (3, 4, 6, 8)
                    or group_remainder
                    or group not in (32, 64, 128)
                    or scale.kind not in ("BF16", "F16", "F32")
                    or bias.kind != scale.kind
                    or bias.shape != scale.shape
                    or scale.shape[0] != w.shape[0]
                ):
                    raise ValueError("invalid affine g32 PLE shard")
            elif (
                w.kind in ("BF16", "F16", "F32", "I8", "F8_E4M3", "U8")
                and len(shard) == 1
            ):
                tensors = (w,)
                width = w.shape[1]
                bits = group = None
            else:
                raise ValueError("unsupported PLE shard dtype/layout")
            if (i and self.row_width != width) or (
                self._expected_row_width is not None
                and self._expected_row_width != width
            ):
                raise ValueError("inconsistent PLE shard widths")
            self.row_width = width
            self._shards.append(tensors)
            self._layouts.append(
                (
                    tuple(t.kind for t in tensors),
                    tuple(t.row_bytes for t in tensors),
                    bits,
                    group,
                )
            )
            offsets.append(offsets[-1] + w.shape[0])
        self._offsets = tuple(offsets)
        self.row_count = offsets[-1]
        self._all_q4 = all(
            kinds == _Q4 and bits == 4 and group == 32
            for kinds, _, bits, group in self._layouts
        )
        self.row_stride = self.row_width // 2 + 4 * (self.row_width // 32)
        if self.hasher is not None and self.hasher.row_count != self.row_count:
            raise ValueError(
                "PLE table row count does not match the hash configuration"
            )
        ranges = [t for shard in self._shards for t in shard]
        if scale is not None:
            ranges.append(scale)
        manifest = [
            (t.file.identity, t.file.header_digest, t.offset, t.shape, t.kind)
            for t in ranges
        ]
        self.fingerprint = hashlib.sha256(json.dumps(manifest).encode()).digest()

    @staticmethod
    def _read_at(fd, start, length):
        data = os.pread(fd, length, start)
        if len(data) != length:
            raise OSError("short PLE sidecar read")
        return data

    def _header(self):
        return _HEADER.pack(_MAGIC, self.row_count, self.row_stride, self.fingerprint)

    def _open_sidecar(self, path):
        self._side_fd = os.open(path, os.O_RDONLY)
        if (
            not self._all_q4
            or os.fstat(self._side_fd).st_size
            != _HEADER.size + self.row_count * self.row_stride
            or self._read_at(self._side_fd, 0, _HEADER.size) != self._header()
        ):
            raise ValueError("invalid or stale PLE row sidecar")

    def _read_tensor(self, tensor, row, count=1):
        if tensor in self._resident:
            start = row * tensor.row_bytes
            return memoryview(self._resident[tensor])[
                start : start + count * tensor.row_bytes
            ]
        return tensor.read(row, count)

    def _read_row(self, row):
        if self._side_fd is not None:
            start = row * self.row_stride
            if self._resident_side is not None:
                chunk, local = divmod(row, self._rows_per_chunk)
                start = local * self.row_stride
                return memoryview(self._resident_side[chunk])[
                    start : start + self.row_stride
                ]
            return self._read_at(self._side_fd, _HEADER.size + start, self.row_stride)
        shard = bisect_right(self._offsets, row) - 1
        return b"".join(
            self._read_tensor(t, row - self._offsets[shard])
            for t in self._shards[shard]
        )

    def _read_group(self, rows):
        return [self._read_row(int(row)) for row in rows]

    def _pool_for_process(self):
        pid = os.getpid()
        if self._pool_pid != pid:
            self._pool = ThreadPoolExecutor(
                max_workers=self.workers, initializer=_read_qos
            )
            self._pool_pid = pid
        return self._pool

    def lookup_rows_cpu(self, row_ids):
        """Return contiguous BF16 bit patterns. This method never calls MLX."""
        if self._closed:
            raise RuntimeError("PLE table is closed")
        ids = _host_ints(row_ids)
        unique, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if unique.size and (unique[0] < 0 or unique[-1] >= self.row_count):
            raise IndexError("PLE row outside table")
        result = np.empty((unique.size, self.row_width), dtype=np.uint16)
        misses = []
        with self._row_cache_lock:
            for i, row in enumerate(unique):
                key = int(row)
                cached = self._row_cache.get(key)
                if cached is None:
                    misses.append(i)
                else:
                    self._row_cache.move_to_end(key)
                    result[i] = cached
        if misses:
            rows = self._load_rows(unique[misses])
            result[misses] = rows
            if self._max_entries:
                with self._row_cache_lock:
                    if not self._closed:
                        for row, bits in zip(unique[misses], rows):
                            key = int(row)
                            self._row_cache[key] = bits
                            self._row_cache.move_to_end(key)
                            if len(self._row_cache) > self._max_entries:
                                self._row_cache.popitem(last=False)
        return result[inverse].reshape(*ids.shape, self.row_width)

    def _load_rows(self, unique):
        result = np.empty((unique.size, self.row_width), dtype=np.uint16)
        shard_ids = np.searchsorted(self._offsets[1:], unique, side="right")
        if unique.size > 1 and self.workers > 1 and self.use_mmap:
            if unique.size <= self.workers:
                records = list(
                    self._pool_for_process().map(self._read_row, unique.tolist())
                )
            else:
                groups = np.array_split(unique, self.workers)
                records = [
                    record
                    for group in self._pool_for_process().map(self._read_group, groups)
                    for record in group
                ]
        else:
            records = self._read_group(unique)

        layouts = {}
        for i, shard in enumerate(shard_ids):
            layouts.setdefault(self._layouts[shard], []).append(i)
        for (kinds, sizes, width_bits, group), positions in layouts.items():
            payload = b"".join(records[i] for i in positions)
            if width_bits == 4 and group == 32 and kinds == _Q4:
                raw = np.frombuffer(payload, dtype=np.uint8).reshape(
                    -1, self.row_stride
                )
                w, s, b = np.split(
                    raw,
                    [self.row_width // 2, self.row_width // 2 + self.row_width // 16],
                    axis=1,
                )
                values = _dequant_rows(w.view("<u4"), s.view("<u2"), b.view("<u2"))
                bits = _bf16_bits(values)
                if self._scale is not None and self._scale_quantized:
                    bits = _bf16_bits(_from_bf16(bits) * self._scale)
            elif width_bits is not None:
                raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, sum(sizes))
                w, s, b = np.split(raw, np.cumsum(sizes)[:-1], axis=1)
                packed = np.ascontiguousarray(w).view("<u4")
                pos = np.arange(self.row_width, dtype=np.uint32) * width_bits
                words = np.pad(packed, ((0, 0), (0, 1)))
                shift = pos % 32
                lo = words[:, pos // 32] >> shift
                hi = words[:, pos // 32 + 1] << (32 - shift)
                codes = ((lo | hi) & ((1 << width_bits) - 1)).reshape(
                    len(positions), -1, group
                )
                s = _decode(s.tobytes(), kinds[1]).reshape(len(positions), -1, 1)
                b = _decode(b.tobytes(), kinds[2]).reshape(len(positions), -1, 1)
                bits = _bf16_bits(
                    (codes * s + b).reshape(len(positions), self.row_width)
                )
                if self._scale is not None and self._scale_quantized:
                    bits = _bf16_bits(_from_bf16(bits) * self._scale)
            elif kinds[0] == "BF16" and self._scale is None:
                bits = np.frombuffer(payload, dtype="<u2").reshape(-1, self.row_width)
            else:
                kind = (
                    "F8_E4M3"
                    if kinds[0] == "U8" and self._scale is not None
                    else kinds[0]
                )
                values = _decode(payload, kind).reshape(-1, self.row_width)
                bits = _bf16_bits(
                    values if self._scale is None else values * self._scale
                )
            result[positions] = bits
        return result

    def prefetch_cpu(self, token_ids, prev_tokens=None):
        """Return (contiguous BF16 bits [B,T,D], next_history) without touching MLX."""
        if self.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        ids, next_history = self.hasher.hash(token_ids, prev_tokens)
        rows = self.lookup_rows_cpu(ids)
        return rows.reshape(
            *ids.shape[:2], self.hasher.ngram_heads * self.row_width
        ), next_history

    def lookup_cpu(self, token_ids, prev_tokens=None):
        """Submit the prefetched CPU data to MLX as one contiguous BF16 array."""
        bits, history = self.prefetch_cpu(token_ids, prev_tokens)
        return _mlx_bf16(bits), history

    def close(self):
        if self._pool is not None and self._pool_pid == os.getpid():
            self._pool.shutdown(wait=True)
        self._pool = None
        with self._row_cache_lock:
            self._closed = True
            self._row_cache.clear()
        self._resident.clear()
        self._resident_side = None
        if self._side_fd is not None:
            os.close(self._side_fd)
            self._side_fd = None
        for file in self._files:
            file.close()
        self._files.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _mlx_bf16(bits):
    return mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)


def build_ple_sidecar(
    embedding: DiskBackedShardedEmbedding, destination, *, chunk_rows=65536
):
    """Atomically pack affine Q4 rows in checkpoint order, using bounded RAM."""
    if not embedding._all_q4 or chunk_rows < 1:
        raise ValueError("sidecar requires affine Q4 shards and positive chunk_rows")
    destination = Path(destination)
    if any(destination.resolve() == file.path.resolve() for file in embedding._files):
        raise ValueError("sidecar destination cannot replace a checkpoint")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(embedding._header())
            for shard in embedding._shards:
                for start in range(0, shard[0].shape[0], chunk_rows):
                    count = min(chunk_rows, shard[0].shape[0] - start)
                    columns = [
                        np.frombuffer(
                            embedding._read_tensor(t, start, count), dtype=np.uint8
                        ).reshape(count, t.row_bytes)
                        for t in shard
                    ]
                    out.write(np.concatenate(columns, axis=1).tobytes())
            if not all(file.unchanged() for file in embedding._files):
                raise ValueError("source safetensors changed since opening PLE table")
            out.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


class PrefillPLEPrefetcher:
    """Yield one chunk while a CPU worker prepares the next. Use as a context manager."""

    def __init__(self, embedding, token_ids, prev_tokens=None, *, chunk_size=512):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.embedding = embedding
        self.tokens = _host_ints(token_ids).copy()
        if self.tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        self.prev_tokens = (
            None if prev_tokens is None else _host_ints(prev_tokens).copy()
        )
        self.chunk_size = chunk_size
        self._pool = None

    def __enter__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, initializer=_read_qos)
        return self

    def __exit__(self, *_):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pool = None

    def __iter__(self):
        if self._pool is None:
            raise RuntimeError("use PrefillPLEPrefetcher as a context manager")

        def submit(start, history):
            return self._pool.submit(
                self.embedding.prefetch_cpu,
                self.tokens[:, start : start + self.chunk_size],
                history,
            )

        length = self.tokens.shape[1]
        if not length:
            return
        future = submit(0, self.prev_tokens)
        for start in range(0, length, self.chunk_size):
            bits, history = future.result()
            stop = min(start + self.chunk_size, length)
            if stop < length:
                future = submit(stop, history)
            yield slice(start, stop), _mlx_bf16(bits), history.copy()


def _slot_ids(slot_ids, batch, slots):
    ids = tuple(range(batch)) if slot_ids is None else tuple(slot_ids)
    if (
        len(ids) != batch
        or len(set(ids)) != batch
        or any(not isinstance(i, (int, np.integer)) or not 0 <= i < slots for i in ids)
    ):
        raise ValueError("provide one unique valid host slot ID per row")
    return ids


@dataclass(frozen=True)
class PLESnapshot:
    conv: mx.array
    prev_tokens: np.ndarray

    @property
    def nbytes(self):
        """Let PrefixTree account for both the device window and host history."""
        return self.conv.nbytes + self.prev_tokens.nbytes


class PLEState:
    """Short convolution window and CPU token history for each live slot."""

    def __init__(
        self,
        b_slots,
        channels=8192,
        *,
        state_len=9,
        context_len=2,
        eos_token_id=_EOS,
        dtype=mx.bfloat16,
    ):
        self.conv = mx.zeros((b_slots, state_len, channels), dtype=dtype)
        self.prev_tokens = np.full((b_slots, context_len), eos_token_id, dtype=np.int64)
        self.eos_token_id = eos_token_id

    def lookup_cpu(self, embedding, token_ids, *, slot_ids=None):
        tokens = _host_ints(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        slots = _slot_ids(slot_ids, tokens.shape[0], self.conv.shape[0])
        x, history = embedding.lookup_cpu(tokens, self.prev_tokens[list(slots)])
        self.prev_tokens[list(slots)] = history
        return x

    def snapshot(self, *, slot_ids=None):
        # A separate MLX handle preserves the current lazy value across scatter.
        if slot_ids is None:
            return PLESnapshot(self.conv[...], self.prev_tokens.copy())
        slots = _slot_ids(slot_ids, len(slot_ids), self.conv.shape[0])
        return PLESnapshot(
            self.conv[mx.array(slots, dtype=mx.int32)], self.prev_tokens[list(slots)]
        )

    def restore(self, snapshot, *, slot_ids=None):
        batch = self.conv.shape[0] if slot_ids is None else len(slot_ids)
        if (
            snapshot.conv.shape != (batch, *self.conv.shape[1:])
            or snapshot.conv.dtype != self.conv.dtype
            or snapshot.prev_tokens.shape != (batch, self.prev_tokens.shape[1])
        ):
            raise ValueError("PLE snapshot has a different slot layout")
        if slot_ids is None:
            self.conv = snapshot.conv[...]
            self.prev_tokens[:] = snapshot.prev_tokens
        else:
            slots = _slot_ids(slot_ids, batch, self.conv.shape[0])
            self.conv[mx.array(slots, dtype=mx.int32)] = snapshot.conv
            self.prev_tokens[list(slots)] = snapshot.prev_tokens


@lru_cache(maxsize=1)
def _conv_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_ple_depthwise",
        input_names=["x", "weight"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint channels = x_shape[2];
            uint length = x_shape[1];
            uint time = length - (K - 1) * D;
            if (i >= x_shape[0] * time * channels) return;
            uint c = i % channels;
            uint t = (i / channels) % time;
            uint b = i / (channels * time);
            uint start = (b * length + t) * channels + c;
            float sum = 0.0f;
            for (uint k = 0; k < K; ++k) {
                sum = metal::fma(float(x[start + k * D * channels]), float(weight[c * K + k]), sum);
            }
            out[i] = static_cast<ACT>(sum);
        """,
    )


def dilated_depthwise_conv1d(x, weight, *, dilation=3):
    """Valid convolution on [B,history+T,C] with checkpoint weights [C,K,1]."""
    b, length, c = x.shape
    k = weight.shape[1]
    t = length - (k - 1) * dilation
    if weight.shape != (c, k, 1) or t <= 0 or dilation <= 0:
        raise ValueError("invalid depthwise convolution layout")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        # CPU grouped convolution accepts FP32 even when activation storage is BF16.
        return mx.conv1d(
            x.astype(mx.float32), weight.astype(mx.float32), dilation=dilation, groups=c
        ).astype(x.dtype)
    return _conv_kernel()(
        inputs=[x, weight],
        template=[
            ("ACT", x.dtype),
            ("K", k),
            ("D", dilation),
        ],
        grid=(b * t * c, 1, 1),
        threadgroup=(min(256, b * t * c), 1, 1),
        output_shapes=[(b, t, c)],
        output_dtypes=[x.dtype],
    )[0]


class Qwen4PLELayer(nn.Module):
    """Consume already-looked-up embeddings, with no device-to-host token read."""

    def __init__(
        self,
        hidden_size=2048,
        *,
        ple_embed_dim=None,
        hc_count=4,
        eps=1e-6,
        kernel_size=4,
        dilation=3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        dims = hidden_size * hc_count
        embed_dim = hidden_size if ple_embed_dim is None else ple_embed_dim
        self.key_proj = nn.Linear(embed_dim, dims, bias=False)
        self.value_proj = nn.Linear(embed_dim, hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.norm_query = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.norm_conv = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.conv_dilation = dilation
        self.short_conv_state_len = (kernel_size - 1) * dilation
        self.conv1d = nn.Conv1d(
            dims,
            dims,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=dims,
            bias=False,
        )
        self._packed = None

    def _projections(self):
        return [("key", self.key_proj), ("value", self.value_proj)]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, "key_proj"), (self, "value_proj")],
        )
        return self

    fuse = pack

    def _short_conv(self, x, state=None, slot_ids=None):
        batch, _, channels = x.shape
        n = self.short_conv_state_len
        if state is None:
            previous = mx.zeros((batch, n, channels), dtype=x.dtype)
            idx = None
        else:
            if state.conv.shape[1:] != (n, channels) or state.conv.dtype != x.dtype:
                raise ValueError("PLE convolution state does not match input")
            if slot_ids is None and batch == state.conv.shape[0]:
                previous = state.conv
                idx = None
            else:
                slots = _slot_ids(slot_ids, batch, state.conv.shape[0])
                idx = mx.array(slots, dtype=mx.int32)
                previous = state.conv[idx]
        window = mx.concatenate([previous, x], axis=1)
        if state is not None and n:
            if idx is None:
                state.conv = window[:, -n:]
            else:
                state.conv[idx] = window[:, -n:]
        return nn.silu(
            dilated_depthwise_conv1d(
                window, self.conv1d.weight, dilation=self.conv_dilation
            )
        )

    def __call__(
        self, hidden_states, embeddings, state=None, mask=None, *, slot_ids=None
    ):
        shape = (*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
        projected = _project(embeddings, self._projections(), self._packed)
        keys = self.norm_key(projected["key"]).reshape(shape)
        queries = self.norm_query(hidden_states).reshape(shape)
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated = (mx.sigmoid(gate) * projected["value"][..., None, :]).reshape(
            hidden_states.shape
        )
        normed = self.norm_conv(gated)
        if mask is not None:
            if mask.ndim != 2 or mask.dtype != mx.bool_:
                raise ValueError("PLE mask must be a [B,T] boolean array")
            gated = mx.where(mask[..., None], gated, 0)
            normed = mx.where(mask[..., None], normed, 0)
        return gated + self._short_conv(normed, state, slot_ids)
