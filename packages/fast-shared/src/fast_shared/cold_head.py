"""Shared zero-VRAM mmap safetensors reader, aligned `HeadRows`, and disk-backed `ColdLMHead` (`fs-ag7o`)."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)

SAFETENSORS_DTYPES: dict[str, str] = {
    "U32": "<u4",
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "F8_E4M3": "u1",
}
_TILE_ROWS = 4096


@dataclass(frozen=True)
class SafeTensorRange:
    """Typed row-addressable slice view into a `SafeTensorMMap` file."""

    file: "SafeTensorMMap"
    offset: int
    shape: tuple[int, ...]
    kind: str

    @property
    def row_bytes(self) -> int:
        return math.prod(self.shape[1:]) * np.dtype(SAFETENSORS_DTYPES[self.kind]).itemsize

    def read(self, row: int = 0, count: int = 1) -> bytes:
        if row < 0 or count < 0 or row + count > (self.shape[0] if self.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        return self.file.read(self.offset + row * self.row_bytes, count * self.row_bytes)

    def read_row_into(self, row: int, dst: np.ndarray) -> None:
        if row < 0 or row >= (self.shape[0] if self.shape else 1):
            raise ValueError("row index outside safetensors tensor")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        row_shape = self.shape[1:]
        if dst.dtype != dt or dst.shape != row_shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {row_shape}/{dt}"
            )
        byte_off = self.offset + row * self.row_bytes
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=math.prod(row_shape), offset=byte_off
            ).reshape(row_shape)
            np.copyto(dst, view)
            del view
            return
        raw = self.file.read(byte_off, self.row_bytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(row_shape))

    def read_all_into(self, dst: np.ndarray) -> None:
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        if dst.dtype != dt or dst.shape != self.shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {self.shape}/{dt}"
            )
        n_elem = math.prod(self.shape)
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=n_elem, offset=self.offset
            ).reshape(self.shape)
            np.copyto(dst, view)
            del view
            return
        raw = self.file.read(self.offset, n_elem * dt.itemsize)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(self.shape))


class SafeTensorMMap:
    """Read only the safetensors header and requested byte ranges. Positional reads share no cursor."""

    def __init__(self, path: str | Path, *, use_mmap: bool = True) -> None:
        self.path = Path(path)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(self._fd, 45, 0)  # F_RDAHEAD = 0 for random row reads
            except OSError:
                pass
        self._map: mmap.mmap | None = None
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
    def _identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def unchanged(self) -> bool:
        assert self._fd is not None
        return self.identity == self._identity(os.fstat(self._fd))

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if self._map is not None:
            return self._map[offset : offset + size]
        assert self._fd is not None
        data = os.pread(self._fd, size, offset)
        if len(data) != size:
            raise OSError("short safetensors read")
        return data

    def map(self) -> "SafeTensorMMap":
        """Use read-only mmap instead of pread for this file."""
        if self._map is None:
            assert self._fd is not None
            self._map = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        return self

    def tensor(self, name: str) -> SafeTensorRange:
        info = self.tensors[name]
        kind = info["dtype"]
        shape = tuple(info["shape"])
        lo, hi = info["data_offsets"]
        if (
            kind not in SAFETENSORS_DTYPES
            or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            or lo < 0
            or hi - lo != math.prod(shape) * np.dtype(SAFETENSORS_DTYPES[kind]).itemsize
            or self.data_offset + hi > self.size
        ):
            raise ValueError(f"unsupported or invalid safetensors range for {name}")
        return SafeTensorRange(self, self.data_offset + lo, shape, kind)

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "SafeTensorMMap":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HeadRows(nn.Module):
    """Subset-selectable, QMV-8-aligned LM head supporting affine quantized & BF16 exact_row."""

    def __init__(self, weight, scales=None, biases=None, *, spec=None, bias=None):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = spec
        self.bias = bias
        self._active_size = weight.shape[0]

    @property
    def size(self) -> int:
        return self._active_size

    def pad_for_qmv(self, multiple: int = 8) -> "HeadRows":
        """Align affine weights to the fast QMV kernel without adding logical token IDs."""
        if multiple < 1:
            raise ValueError("row alignment must be positive")
        count = (-self.size) % multiple
        if self.spec is None or self.spec["mode"] != "affine" or not count:
            return self
        if self.weight.shape[0] == self.size + count:
            return self

        def pad(x):
            if x is None:
                return None
            return mx.pad(x[: self.size], [(0, count), *[(0, 0)] * (x.ndim - 1)])

        head = HeadRows(
            pad(self.weight),
            pad(self.scales),
            pad(self.biases),
            spec=self.spec,
            bias=pad(self.bias),
        )
        head._active_size = self.size
        return head

    def select(self, indices) -> "HeadRows":
        if not isinstance(indices, (slice, mx.array)):
            indices = mx.array(np.asarray(indices, dtype=np.int32))

        def rows(x):
            return None if x is None else x[: self.size][indices]

        return HeadRows(
            rows(self.weight),
            rows(self.scales),
            rows(self.biases),
            spec=self.spec,
            bias=rows(self.bias),
        )

    def __call__(self, x):
        if self.spec is not None:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                **self.spec,
            )
        else:
            y = x @ self.weight.T
        y = y if self.bias is None else y + self.bias
        return y[..., : self.size]

    def exact_row(self, x):
        """Use shared decode kernels on the native formats they support."""
        row = x.reshape(1, 1, -1)
        result = None
        if self.spec is None:
            result = multi_row_gemv_exact_bf16(row, self.weight)
        elif self.spec["mode"] == "affine" and self.biases is not None:
            result = multi_row_qmv_exact_bf16(
                row,
                self.weight,
                self.scales,
                self.biases,
                group_size=self.spec["group_size"],
                bits=self.spec["bits"],
            )
        if result is None:
            return self(x)
        result = result.reshape(-1)
        if self.bias is not None:
            result = result + self.bias
        return result[: self.size]


def _mlx_tensor(payload: bytes, kind: str, shape: tuple[int, ...]) -> mx.array:
    values = mx.array(np.frombuffer(payload, dtype=SAFETENSORS_DTYPES[kind]).reshape(shape))
    return values.view(mx.bfloat16) if kind == "BF16" else values


def restore_fp8(weight, scale, block_size, row_ids=None):
    br, bc = block_size
    r = (
        mx.arange(weight.shape[-2])
        if row_ids is None
        else mx.array(np.asarray(row_ids, dtype=np.int32))
    )
    c = mx.arange(weight.shape[-1])
    return (
        mx.from_fp8(weight, dtype=mx.bfloat16)
        * scale[..., (r // br)[:, None], (c // bc)[None, :]]
    ).astype(mx.bfloat16)


class ColdLMHead:
    """Zero-wired-RAM mmap LM head holding only file mappings until fallback needs output rows."""

    wired_bytes = 0

    def __init__(self, sources, active_vocab_size: int, *, spec=None, fp8_block_size=None):
        self.size = active_vocab_size
        self.spec = spec
        self.fp8_block_size = fp8_block_size
        self._files = ExitStack()
        files: dict[Path, SafeTensorMMap] = {}
        self._tensors: dict[str, SafeTensorRange] = {}
        try:
            for field, (path, key) in sources.items():
                p = Path(path)
                if p not in files:
                    files[p] = self._files.enter_context(SafeTensorMMap(p))
                self._tensors[field] = files[p].tensor(key)
        except BaseException:
            self.close()
            raise

    def _read_fields(self, runs):
        fields = {}
        count = sum(len(run) for run in runs)
        for name, t in self._tensors.items():
            if name != "weight_scale_inv":
                data = b"".join(
                    t.read(int(run[0]), len(run)) for run in runs if len(run)
                )
                fields[name] = _mlx_tensor(data, t.kind, (count, *t.shape[1:]))
        return fields

    def _restore(self, fields, ordered):
        if self.fp8_block_size is not None:
            scale = self._tensors["weight_scale_inv"]
            values = _mlx_tensor(
                scale.read(count=scale.shape[0]), scale.kind, scale.shape
            )
            fields["weight"] = restore_fp8(
                fields["weight"], values, self.fp8_block_size, ordered
            )
        return HeadRows(**fields, spec=self.spec)

    def rows(self, indices) -> HeadRows:
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.size)
            if step == 1:
                run = range(start, stop)
                return self._restore(self._read_fields([run]), run)
            indices = range(start, stop, step)
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or np.any((idx < 0) | (idx >= self.size)):
            raise IndexError("LM head row outside the active vocabulary")
        if idx.size == 0:
            return self.rows(slice(0, 0))
        ordered, inverse = np.unique(idx, return_inverse=True)
        runs = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1) + 1)
        head = self._restore(self._read_fields(runs), ordered)
        return head if np.array_equal(ordered, idx) else head.select(inverse)

    def compute_full_logits_1d(self, hidden) -> mx.array:
        x = hidden.reshape(-1)
        tiles = []
        for start in range(0, self.size, _TILE_ROWS):
            y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
            mx.eval(y)  # guard: allow-eval
            tiles.append(y)
        return mx.concatenate(tiles)

    def close(self) -> None:
        self._files.close()

    def __enter__(self) -> "ColdLMHead":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "ColdLMHead",
    "HeadRows",
    "SAFETENSORS_DTYPES",
    "SafeTensorMMap",
    "SafeTensorRange",
    "restore_fp8",
]
