"""Clean-room `F_NOCACHE` 16 KiB-aligned disk L2 spill/reload store for `PrefixTree`.

Design invariants (Dead-Ends Rows 42 & 48; SARIA / Gandalf / py-kvcache / FlatCake):
1. Sequential 16 KiB-aligned `os.pwritev`/`os.preadv` with `fcntl(fd, F_NOCACHE, 1)`
   into reusable page-aligned `mmap` buffers — bypasses macOS UBC so RSS/UBC & swap stay flat.
2. Atomic write-temp + `os.replace`, explicit `PFXD0001` binary framing, zero `pickle`,
   and independent CRC32 checksums over header, chunks payload, and snapshot payload
   (fail-closed on any corruption/truncation: unlink corrupt file and return clean miss).
3. Persistence-aware write admission (`admission_min_hits >= 2` or explicit `pin_session=True`),
   `min_disk_tokens >= 1024` (default `2048`), bounded `disk_byte_budget` LRU eviction with
   linked-segment orphan cascade, and write-wear / hit / miss / eviction telemetry.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields as dc_fields, is_dataclass
import fcntl
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
import threading
from typing import Any, Sequence
import zlib

PAGE_ALIGN: int = 16384  # Apple Silicon arm64 OS page size (16 KiB)
BLOB_ALIGN: int = 64
MAGIC: bytes = b"PFXD0001"
FORMAT_VERSION: int = 1
FILE_EXT: str = ".pfxd"
SNAPSHOT_EXT: str = ".pfxs"
_PREAMBLE_FMT: str = "<8sIIIQQQQIII"
_PREAMBLE_SIZE: int = struct.calcsize(_PREAMBLE_FMT)  # 64 bytes
assert _PREAMBLE_SIZE == 64

_FLAG_HAS_SNAPSHOT: int = 1 << 0
_FLAG_PINNED: int = 1 << 1
_FLAG_SNAPSHOT_ONLY: int = 1 << 2

DEFAULT_DISK_BYTE_BUDGET: int = 2 * (1 << 30)  # 2 GiB
DEFAULT_MIN_DISK_TOKENS: int = 2048
MIN_ALLOWED_DISK_TOKENS: int = 1024
DEFAULT_DISK_ADMISSION_MIN_HITS: int = 2
MIN_ALLOWED_ADMISSION_HITS: int = 2
DEFAULT_IO_CHUNK_BYTES: int = 8 * (1 << 20)  # 8 MiB (<= 16 MiB staging cap; 512 x 16 KiB pages)
DEFAULT_SIGHTING_WINDOW: int = 4096

DEFAULT_BF16_CODEC: str = "auto"
VALID_BF16_CODECS: frozenset[str] = frozenset({"auto", "loomkv", "none"})
LOOMKV_BLOB_CODEC: str = "loomkv_exp8_v1"
DEFAULT_LOOMKV_MIN_BYTES: int = 1 << 20  # 1 MiB threshold (strictly BF16 slabs >= 1 MiB)
_LOOMKV_MAX_ACCEPT_RATIO: float = 0.95  # Keep blob raw if compression saves < 5%

# StateTier (arXiv:2612.07603v2) + RHT-128 (`fs-u342`): resting GDN snapshot compression.
# MLX/fast-silicon GDN recurrent state layout is `[..., Dv, Dk]`; value axis is `-2` (reducing
# across key axis `-1`), NEVER key axis.
# - `statetier_vint8` (`fs-vfzc`): unrotated g=128 value-axis int8 + FP32 scale (~3.28x shrink,
#   37.39 dB L1..L23 SNR on heavy-tailed states -> opt-in).
# - `rht128_vint8_g32_fp16` (`fs-u342`): deterministic SplitMix64 +/-1 Rademacher sign-flip +
#   orthonormal FWHT-128 along Dk=128 + g=32 FP16 value-axis scales + 1-bit per-layer FP16
#   passthrough guard (Layer 0 or encode SNR < 45.0 dB), >= 45 dB SNR across all 7 regimes,
#   ~3.4x-3.76x shrink, ~1.0-1.9 ms 8T NEON on 48 MiB.
# `_AUTO_SNAPSHOT_CODEC` remains `"none"` until live GPU Qwen3.5-4B & Qwen4-35B Stage-2 SNR +
# reasoning parity benchmarks pass under `fast-worker --profile bench` (1-line flip once verified).
DEFAULT_SNAPSHOT_CODEC: str = "auto"
VALID_SNAPSHOT_CODECS: frozenset[str] = frozenset(
    {"auto", "statetier_vint8", "rht128_vint8_g32_fp16", "none"}
)
STATETIER_BLOB_CODEC: str = "statetier_vint8_v1"
RHT128_STATETIER_BLOB_CODEC: str = "rht128_vint8_g32_fp16"
STATETIER_MIN_MATRIX_DIM: int = 32
STATETIER_VALUE_AXIS: int = -2
RHT128_MIN_KEY_DIM: int = 128
RHT128_MIN_SNR_DB: float = 45.0
_AUTO_SNAPSHOT_CODEC: str = "none"


def resolve_snapshot_codec(snapshot_codec: str) -> str:
    """Validate and resolve `snapshot_codec` (`'auto' | 'statetier_vint8' | 'rht128_vint8_g32_fp16' | 'none'`)."""
    norm = str(snapshot_codec).strip().lower()
    if norm not in VALID_SNAPSHOT_CODECS:
        raise ValueError(
            f"snapshot_codec must be one of {sorted(VALID_SNAPSHOT_CODECS)}, got {snapshot_codec!r}"
        )
    return _AUTO_SNAPSHOT_CODEC if norm == "auto" else norm


def _import_state_codec() -> Any | None:
    """Lazily import `fast_shared._state_codec_neon` without introducing top-level MLX/NumPy imports."""
    try:
        if __package__:
            from . import _state_codec_neon as sc
        else:
            import fast_shared._state_codec_neon as sc
    except Exception:
        return None
    return sc


def _import_loomkv_codec() -> Any | None:
    """Lazily import `fast_shared.cpu_kernels` without introducing top-level MLX/NumPy imports."""
    try:
        if __package__:
            from . import cpu_kernels as ck
        else:
            import fast_shared.cpu_kernels as ck
    except Exception:
        return None
    return ck


def _loomkv_codec_available() -> bool:
    ck = _import_loomkv_codec()
    if ck is None:
        return False
    try:
        return bool(ck.loomkv_available())
    except Exception:
        return False

_F_NOCACHE: int | None = getattr(fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None)
_F_RDAHEAD: int | None = getattr(fcntl, "F_RDAHEAD", 45 if sys.platform == "darwin" else None)
_F_PREALLOCATE: int | None = getattr(fcntl, "F_PREALLOCATE", 42 if sys.platform == "darwin" else None)
_F_ALLOCATECONTIG: int = 0x00000002
_F_ALLOCATEALL: int = 0x00000004
_F_PEOFPOSMODE: int = 3
_FSTORE_FMT: str = "<Iiqqq"  # fstore_t: fst_flags, fst_posmode, fst_offset, fst_length, fst_bytesalloc (32 B)

# Explicit allow-listed MLX dtype table (name -> attribute name on mlx.core).
_MLX_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "bool_",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "complex64",
    }
)

_MLX_DTYPE_ALIAS: dict[str, str] = {
    "bool": "bool_",
    "mlx.core.bool": "bool_",
    "mlx.core.bool_": "bool_",
}

# Explicit allow-listed snapshot dataclass registry (tag -> lazy loader or class).
_DATACLASS_REGISTRY: dict[str, type[Any]] = {}
_DATACLASS_TAG_BY_QUAL: dict[tuple[str, str], str] = {
    ("fast_qwen4.qsa", "QSASnapshot"): "qsa_snap",
    ("fast_shared.qsa_indexer_32b", "QSAIndexer32BSnapshot"): "qsa_idx32_snap",
    ("fast_qwen4.model", "DeltaSlotSnapshot"): "delta_slot_snap",
    ("fast_qwen4.ple", "PLESnapshot"): "ple_snap",
}
_BUILTIN_DATACLASS_IMPORT: dict[str, tuple[str, str]] = {
    "qsa_snap": ("fast_qwen4.qsa", "QSASnapshot"),
    "qsa_idx32_snap": ("fast_shared.qsa_indexer_32b", "QSAIndexer32BSnapshot"),
    "delta_slot_snap": ("fast_qwen4.model", "DeltaSlotSnapshot"),
    "ple_snap": ("fast_qwen4.ple", "PLESnapshot"),
}
_REGISTRY_LOCK = threading.RLock()


def register_snapshot_dataclass(tag: str, cls: type[Any]) -> None:
    """Explicitly allow-list a dataclass for typed zero-pickle binary serialization."""
    if not isinstance(tag, str) or not tag:
        raise ValueError("tag must be a non-empty string")
    if not is_dataclass(cls) or not isinstance(cls, type):
        raise TypeError(f"Expected a dataclass type, got {cls!r}")
    with _REGISTRY_LOCK:
        _DATACLASS_REGISTRY[tag] = cls
        _DATACLASS_TAG_BY_QUAL[(cls.__module__, cls.__name__)] = tag


def _resolve_dataclass(tag: str) -> type[Any]:
    with _REGISTRY_LOCK:
        cls = _DATACLASS_REGISTRY.get(tag)
        if cls is not None:
            return cls
        spec = _BUILTIN_DATACLASS_IMPORT.get(tag)
        if spec is None:
            raise ValueError(f"Unknown or unallow-listed snapshot dataclass tag: {tag!r}")
        mod_name, cls_name = spec
        import importlib

        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        if not is_dataclass(cls):
            raise TypeError(f"{mod_name}.{cls_name} is not a dataclass")
        _DATACLASS_REGISTRY[tag] = cls
        return cls


def _align_up(n: int, align: int) -> int:
    if n <= 0:
        return 0
    rem = n % align
    return n if rem == 0 else (n + align - rem)


def _set_nocache(fd: int, *, disable_rdahead: bool = False) -> bool:
    """Enable macOS `F_NOCACHE` (and optionally `F_RDAHEAD=0`) to bypass UBC; returns True when enabled."""
    ok = False
    if _F_NOCACHE is not None:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
            ok = True
        except OSError:
            pass
    if disable_rdahead and _F_RDAHEAD is not None:
        try:
            fcntl.fcntl(fd, _F_RDAHEAD, 0)
        except OSError:
            pass
    return ok


def _preallocate_contiguous(fd: int, total_bytes: int) -> bool:
    """Preallocate contiguous APFS extents via macOS `F_PREALLOCATE` (`F_ALLOCATECONTIG` -> `F_ALLOCATEALL`)."""
    if _F_PREALLOCATE is None or total_bytes <= 0:
        return False
    for flags in (_F_ALLOCATECONTIG | _F_ALLOCATEALL, _F_ALLOCATEALL):
        req = struct.pack(_FSTORE_FMT, flags, _F_PEOFPOSMODE, 0, int(total_bytes), 0)
        try:
            fcntl.fcntl(fd, _F_PREALLOCATE, req)
            return True
        except OSError:
            continue
    return False


class _AlignedPosixIOBackend:
    """16 KiB-aligned `F_NOCACHE` POSIX block I/O backend (`os.pwritev`/`os.preadv` + `mmap` staging).

    Clean backend seam: if future profiling shows Python buffer copies or VFS overhead become
    a bottleneck below NVMe ceiling, swap this class for a native Obj-C++ `MTLIOCommandQueue`
    + `MTLDevice.newBufferWithBytesNoCopy:` backend implementing the same 4 methods.
    """

    @staticmethod
    def configure_write_fd(fd: int, total_bytes: int) -> bool:
        nocache = _set_nocache(fd, disable_rdahead=False)
        _preallocate_contiguous(fd, total_bytes)
        return nocache

    @staticmethod
    def configure_read_fd(fd: int) -> bool:
        return _set_nocache(fd, disable_rdahead=True)

    @staticmethod
    def write_aligned(fd: int, buf: mmap.mmap, nbytes: int, file_off: int) -> None:
        _pwrite_all_aligned(fd, buf, nbytes, file_off)

    @staticmethod
    def read_aligned(fd: int, buf: mmap.mmap, nbytes: int, file_off: int) -> int:
        return _pread_all_aligned(fd, buf, nbytes, file_off)


_DEFAULT_IO_BACKEND = _AlignedPosixIOBackend()


def _pwrite_all_aligned(fd: int, buf: mmap.mmap, nbytes: int, file_off: int) -> None:
    """Write `nbytes` (multiple of PAGE_ALIGN) from aligned `buf` at `file_off`."""
    mv = memoryview(buf)[:nbytes]
    try:
        done = 0
        if hasattr(os, "pwritev"):
            while done < nbytes:
                w = os.pwritev(fd, [mv[done:]], file_off + done)
                if w <= 0:
                    raise OSError("Short pwritev on PrefixDiskStore spill file")
                done += w
        else:
            while done < nbytes:
                w = os.pwrite(fd, mv[done:], file_off + done)
                if w <= 0:
                    raise OSError("Short pwrite on PrefixDiskStore spill file")
                done += w
    finally:
        mv.release()


def _pread_all_aligned(fd: int, buf: mmap.mmap, nbytes: int, file_off: int) -> int:
    """Read up to `nbytes` (multiple of PAGE_ALIGN) into aligned `buf` at `file_off`."""
    mv = memoryview(buf)[:nbytes]
    try:
        done = 0
        if hasattr(os, "preadv"):
            while done < nbytes:
                r = os.preadv(fd, [mv[done:]], file_off + done)
                if r == 0:
                    break
                done += r
        else:
            while done < nbytes:
                chunk = os.pread(fd, nbytes - done, file_off + done)
                if not chunk:
                    break
                mv[done : done + len(chunk)] = chunk
                done += len(chunk)
        return done
    finally:
        mv.release()


def _is_mlx_array(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "array" and str(getattr(cls, "__module__", "")).startswith("mlx.")


def _is_mlx_dtype(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "Dtype" and str(getattr(cls, "__module__", "")).startswith("mlx.")


def _is_np_array(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "ndarray" and str(getattr(cls, "__module__", "")).startswith("numpy")


def _is_np_dtype(obj: Any) -> bool:
    cls = type(obj)
    return "dtype" in cls.__name__.lower() and str(getattr(cls, "__module__", "")).startswith("numpy")


def _mlx_dtype_to_name(dt: Any) -> str:
    s = str(dt)
    if s in _MLX_DTYPE_ALIAS:
        return _MLX_DTYPE_ALIAS[s]
    if s.startswith("mlx.core."):
        s = s[len("mlx.core.") :]
    if s in _MLX_DTYPE_ALIAS:
        s = _MLX_DTYPE_ALIAS[s]
    if s not in _MLX_DTYPE_NAMES:
        raise ValueError(f"Unsupported MLX dtype for PrefixDiskStore: {dt!r}")
    return s


def _name_to_mlx_dtype(name: str) -> Any:
    import mlx.core as mx

    norm = _MLX_DTYPE_ALIAS.get(name, name)
    if norm not in _MLX_DTYPE_NAMES:
        raise ValueError(f"Unsupported MLX dtype name in PrefixDiskStore: {name!r}")
    return getattr(mx, norm)


@dataclass
class _BlobEntry:
    offset: int
    nbytes: int
    source: Any  # memoryview, bytes, bytearray, or contiguous mx.array/np.ndarray
    schema_node: dict[str, Any] | None = None
    bf16_loomkv_eligible: bool = False
    statetier_eligible: bool = False
    statetier_value_axis: int = STATETIER_VALUE_AXIS
    statetier_scales_offset: int = 0
    statetier_scales_nbytes: int = 0
    rht128_eligible: bool = False
    rht128_layer_idx: int = -1


class _SectionEncoder:
    """Collects typed schema tree and 64-byte-aligned binary blobs (optional LoomKV BF16 & StateTier GDN coding)."""

    def __init__(
        self,
        *,
        bf16_codec: str = "none",
        loomkv_min_bytes: int = DEFAULT_LOOMKV_MIN_BYTES,
        snapshot_codec: str = "none",
        statetier_value_axis: int = STATETIER_VALUE_AXIS,
    ) -> None:
        self.blobs: list[_BlobEntry] = []
        self.mx_arrays: list[Any] = []
        self.cursor: int = 0
        self.bf16_codec: str = bf16_codec
        self.loomkv_min_bytes: int = max(0, int(loomkv_min_bytes))
        self.snapshot_codec: str = snapshot_codec
        if statetier_value_axis not in (-2, -1):
            raise ValueError(f"statetier_value_axis must be -2 or -1, got {statetier_value_axis!r}")
        self.statetier_value_axis: int = int(statetier_value_axis)
        self.has_loomkv_candidates: bool = False
        self.loomkv_encoded_tensors: int = 0
        self.loomkv_raw_bytes: int = 0
        self.loomkv_compressed_bytes: int = 0
        self._statetier_eligible_seen: int = 0
        self.statetier_encoded_tensors: int = 0
        self.statetier_fp16_passthrough_tensors: int = 0
        self.statetier_raw_bytes: int = 0
        self.statetier_compressed_bytes: int = 0
        self.rht128_encoded_any: bool = False
        self.rht128_fp16_passthrough_mask: int = 0
        self.rht128_fp16_passthrough_layers: list[int] = []

    def _alloc_blob(
        self,
        source: Any,
        nbytes: int,
        *,
        schema_node: dict[str, Any] | None = None,
        bf16_loomkv_eligible: bool = False,
        statetier_eligible: bool = False,
        statetier_value_axis: int = STATETIER_VALUE_AXIS,
        rht128_eligible: bool = False,
        rht128_layer_idx: int = -1,
    ) -> int:
        if nbytes == 0:
            return 0
        off = _align_up(self.cursor, BLOB_ALIGN)
        self.blobs.append(
            _BlobEntry(
                offset=off,
                nbytes=nbytes,
                source=source,
                schema_node=schema_node,
                bf16_loomkv_eligible=bf16_loomkv_eligible,
                statetier_eligible=statetier_eligible,
                statetier_value_axis=statetier_value_axis,
                rht128_eligible=rht128_eligible,
                rht128_layer_idx=rht128_layer_idx,
            )
        )
        self.cursor = off + nbytes
        return off

    def encode(self, obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, str)):
            return obj
        if isinstance(obj, int):
            return int(obj)
        if isinstance(obj, float):
            if math.isfinite(obj) and obj != 0.0:
                return obj
            # Preserve -0.0, NaN, +Inf, -Inf bit-exact via IEEE-754 uint64 bits.
            bits = struct.unpack("<Q", struct.pack("<d", obj))[0]
            return {"__t": "f64", "b": bits}
        if isinstance(obj, bytes):
            node: dict[str, Any] = {"__t": "bytes", "o": 0, "n": len(obj)}
            node["o"] = self._alloc_blob(obj, len(obj), schema_node=node)
            return node
        if isinstance(obj, bytearray):
            raw_b = bytes(obj)
            node = {"__t": "bytearray", "o": 0, "n": len(raw_b)}
            node["o"] = self._alloc_blob(raw_b, len(raw_b), schema_node=node)
            return node
        if isinstance(obj, memoryview):
            raw = obj.tobytes()
            node = {"__t": "bytes", "o": 0, "n": len(raw)}
            node["o"] = self._alloc_blob(raw, len(raw), schema_node=node)
            return node
        if isinstance(obj, tuple):
            return {"__t": "tup", "v": [self.encode(item) for item in obj]}
        if isinstance(obj, list):
            return {"__t": "lst", "v": [self.encode(item) for item in obj]}
        if isinstance(obj, dict):
            return {"__t": "dct", "v": [[self.encode(k), self.encode(v)] for k, v in obj.items()]}
        if _is_mlx_array(obj):
            dt_name = _mlx_dtype_to_name(obj.dtype)
            shape = [int(d) for d in obj.shape]
            nbytes = int(obj.nbytes)
            if nbytes > 0:
                self.mx_arrays.append(obj)
            eligible = (
                self.bf16_codec != "none"
                and dt_name == "bfloat16"
                and nbytes > 0
                and nbytes >= self.loomkv_min_bytes
                and (nbytes % 2) == 0
            )
            st_eligible = False
            rht_eligible = False
            rht_layer_idx = -1
            if (
                self.snapshot_codec == "statetier_vint8"
                and dt_name == "float32"
                and nbytes > 0
                and len(shape) in (3, 4)
                and shape[-2] >= STATETIER_MIN_MATRIX_DIM
                and shape[-1] >= STATETIER_MIN_MATRIX_DIM
            ):
                # Keep Layer-0 (first eligible FP32 GDN matrix in the snapshot) 100% lossless!
                st_idx = self._statetier_eligible_seen
                self._statetier_eligible_seen += 1
                st_eligible = st_idx >= 1
            elif (
                self.snapshot_codec == RHT128_STATETIER_BLOB_CODEC
                and dt_name == "float32"
                and nbytes > 0
                and len(shape) in (3, 4)
                and shape[-2] >= STATETIER_MIN_MATRIX_DIM
                and shape[-1] >= RHT128_MIN_KEY_DIM
                and (shape[-1] % RHT128_MIN_KEY_DIM) == 0
            ):
                rht_layer_idx = self._statetier_eligible_seen
                self._statetier_eligible_seen += 1
                rht_eligible = True
            node = {"__t": "mx", "dt": dt_name, "sh": shape, "o": 0, "n": nbytes}
            node["o"] = self._alloc_blob(
                obj,
                nbytes,
                schema_node=node,
                bf16_loomkv_eligible=eligible,
                statetier_eligible=st_eligible,
                statetier_value_axis=self.statetier_value_axis,
                rht128_eligible=rht_eligible,
                rht128_layer_idx=rht_layer_idx,
            )
            if eligible:
                self.has_loomkv_candidates = True
            return node
        if _is_np_array(obj):
            import numpy as np

            arr = np.ascontiguousarray(obj)
            dt_str = arr.dtype.str
            shape = [int(d) for d in arr.shape]
            nbytes = int(arr.nbytes)
            node = {"__t": "np", "dt": dt_str, "sh": shape, "o": 0, "n": nbytes}
            node["o"] = self._alloc_blob(arr, nbytes, schema_node=node)
            return node
        if _is_mlx_dtype(obj):
            return {"__t": "mx_dt", "dt": _mlx_dtype_to_name(obj)}
        if _is_np_dtype(obj):
            return {"__t": "np_dt", "dt": str(obj.str)}
        if is_dataclass(obj) and not isinstance(obj, type):
            cls = type(obj)
            with _REGISTRY_LOCK:
                tag = _DATACLASS_TAG_BY_QUAL.get((cls.__module__, cls.__name__))
            if tag is None:
                raise TypeError(
                    f"Unsupported dataclass {cls.__module__}.{cls.__name__} in PrefixDiskStore; "
                    "register explicitly via register_snapshot_dataclass()."
                )
            field_vals = [[f.name, self.encode(getattr(obj, f.name))] for f in dc_fields(obj)]
            return {"__t": "dc", "tag": tag, "f": field_vals}
        # Handle numpy scalar types cleanly
        if str(getattr(type(obj), "__module__", "")).startswith("numpy"):
            import numpy as np

            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return self.encode(float(obj))
        raise TypeError(f"Unsupported payload type for PrefixDiskStore: {type(obj).__module__}.{type(obj).__name__}")

    def prepare_views(self) -> list[tuple[int, int, Any]]:
        """Batch-materialize MLX arrays, optionally LoomKV/StateTier-encode slabs, and return `(offset, nbytes, memoryview)` triples."""
        u8_map: dict[int, Any] = {}
        st_map: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
        if self.mx_arrays:
            import mlx.core as mx

            # Convert to contiguous uint8 views (and StateTier value-axis int8 + FP32 scales) in one batched eval.
            to_eval: list[Any] = []
            for blob in self.blobs:
                if _is_mlx_array(blob.source) and blob.nbytes > 0:
                    bid = id(blob.source)
                    if blob.statetier_eligible:
                        st_key = (bid, blob.statetier_value_axis)
                        if st_key not in st_map:
                            x_f32 = mx.contiguous(blob.source)
                            red_ax = -1 if blob.statetier_value_axis == -2 else -2
                            amax = mx.max(mx.abs(x_f32), axis=red_ax, keepdims=True)
                            raw_scale = amax / 127.0
                            scale = mx.where(raw_scale > 0.0, raw_scale, 1.0).astype(mx.float32)  # guard: allow-fp32
                            q_i8 = mx.clip(mx.round(x_f32 / scale), -127.0, 127.0).astype(mx.int8)
                            all_fin = mx.all(mx.isfinite(x_f32))
                            q_u8 = mx.contiguous(q_i8).reshape(-1).view(mx.uint8)
                            s_u8 = mx.contiguous(scale).reshape(-1).view(mx.uint8)
                            st_map[st_key] = (q_u8, s_u8, all_fin)
                            to_eval.extend((q_u8, s_u8, all_fin))
                    elif bid not in u8_map:
                        v8 = mx.contiguous(blob.source).reshape(-1).view(mx.uint8)
                        u8_map[bid] = v8
                        to_eval.append(v8)
            if to_eval:
                mx.eval(*to_eval)  # guard: allow-eval

        ck = None
        if self.has_loomkv_candidates and self.bf16_codec != "none":
            cand_ck = _import_loomkv_codec()
            if cand_ck is not None and cand_ck.loomkv_available():
                ck = cand_ck
            elif self.bf16_codec == "loomkv":
                raise RuntimeError("bf16_codec='loomkv' requested but native C++17 LoomKV codec is unavailable")

        enc_cache: dict[int, Any] = {}
        any_compressed = False
        raw_views: list[tuple[_BlobEntry, Any, Any | None]] = []
        for blob in self.blobs:
            if blob.nbytes == 0:
                continue
            if _is_mlx_array(blob.source):
                bid = id(blob.source)
                if blob.statetier_eligible:
                    q_u8, s_u8, all_fin = st_map[(bid, blob.statetier_value_axis)]
                    if bool(all_fin.item()):
                        raw_n = blob.nbytes
                        q_n = int(q_u8.nbytes)
                        s_n = int(s_u8.nbytes)
                        blob.nbytes = q_n
                        blob.statetier_scales_nbytes = s_n
                        if blob.schema_node is not None:
                            blob.schema_node["n"] = q_n
                            blob.schema_node["c"] = STATETIER_BLOB_CODEC
                            blob.schema_node["ax"] = blob.statetier_value_axis
                            blob.schema_node["s_n"] = s_n
                            blob.schema_node["raw_n"] = raw_n
                        self.statetier_encoded_tensors += 1
                        self.statetier_raw_bytes += raw_n
                        self.statetier_compressed_bytes += q_n + s_n
                        any_compressed = True
                        raw_views.append((blob, memoryview(q_u8), memoryview(s_u8)))
                        continue
                    # Non-finite values (NaN/Inf): fall back to raw FP32 so bit patterns survive exact.
                    if bid not in u8_map:
                        import mlx.core as mx

                        v8_fb = mx.contiguous(blob.source).reshape(-1).view(mx.uint8)
                        mx.eval(v8_fb)  # guard: allow-eval
                        u8_map[bid] = v8_fb
                    raw_views.append((blob, memoryview(u8_map[bid]), None))
                    continue
                v8 = u8_map[bid]
                if blob.rht128_eligible:
                    sc = _import_state_codec()
                    if sc is None:
                        raise RuntimeError(
                            "fast_shared._state_codec_neon is required for snapshot_codec='rht128_vint8_g32_fp16'"
                        )
                    import numpy as np

                    shape_t = tuple(int(d) for d in blob.schema_node["sh"]) if blob.schema_node is not None else ()
                    src_mv = memoryview(v8)
                    src_f32 = None
                    try:
                        src_f32 = np.frombuffer(src_mv, dtype=np.float32).reshape(shape_t)
                        pkt = sc.encode_resting_state(
                            src_f32,
                            layer_idx=blob.rht128_layer_idx,
                            min_snr_db=RHT128_MIN_SNR_DB,
                            layer0_passthrough="fp16",
                        )
                    finally:
                        src_f32 = None
                        src_mv.release()
                    if pkt.mode == RHT128_STATETIER_BLOB_CODEC:
                        raw_n = blob.nbytes
                        q_n = int(pkt.codes_i8.nbytes)
                        s_n = int(pkt.scales_u16.nbytes)
                        blob.nbytes = q_n
                        blob.statetier_scales_nbytes = s_n
                        if blob.schema_node is not None:
                            blob.schema_node["n"] = q_n
                            blob.schema_node["c"] = RHT128_STATETIER_BLOB_CODEC
                            blob.schema_node["g"] = 32
                            blob.schema_node["seed"] = int(pkt.seed)
                            blob.schema_node["rph"] = int(pkt.rows_per_head)
                            blob.schema_node["s_n"] = s_n
                            blob.schema_node["raw_n"] = raw_n
                        self.statetier_encoded_tensors += 1
                        self.statetier_raw_bytes += raw_n
                        self.statetier_compressed_bytes += q_n + s_n
                        self.rht128_encoded_any = True
                        any_compressed = True
                        raw_views.append(
                            (blob, memoryview(pkt.codes_i8).cast("B"), memoryview(pkt.scales_u16).cast("B"))
                        )
                        continue
                    if pkt.mode == "fp16":
                        raw_n = blob.nbytes
                        f16_n = int(pkt.raw_payload.nbytes)
                        blob.nbytes = f16_n
                        blob.statetier_scales_nbytes = 0
                        if blob.schema_node is not None:
                            blob.schema_node["n"] = f16_n
                            blob.schema_node["c"] = RHT128_STATETIER_BLOB_CODEC
                            blob.schema_node["fp16"] = 1
                            blob.schema_node["raw_n"] = raw_n
                        self.statetier_encoded_tensors += 1
                        self.statetier_fp16_passthrough_tensors += 1
                        self.statetier_raw_bytes += raw_n
                        self.statetier_compressed_bytes += f16_n
                        self.rht128_fp16_passthrough_mask |= 1 << blob.rht128_layer_idx
                        self.rht128_fp16_passthrough_layers.append(int(blob.rht128_layer_idx))
                        self.rht128_encoded_any = True
                        any_compressed = True
                        raw_views.append((blob, memoryview(pkt.raw_payload).cast("B"), None))
                        continue
                    # Lossless raw FP32 fallback (non-finite values or outside FP16 representable range).
                    raw_views.append((blob, memoryview(v8), None))
                    continue
                if ck is not None and blob.bf16_loomkv_eligible:
                    if bid in enc_cache:
                        enc_u8 = enc_cache[bid]
                    else:
                        raw_mv = memoryview(v8)
                        try:
                            cand_u8 = ck.loomkv_bf16_encode_u16(raw_mv, mode=ck.LOOMKV_MODE_EXP8)
                        finally:
                            raw_mv.release()
                        enc_u8 = cand_u8 if int(cand_u8.nbytes) <= int(blob.nbytes * _LOOMKV_MAX_ACCEPT_RATIO) else None
                        enc_cache[bid] = enc_u8
                    if enc_u8 is not None:
                        raw_n = blob.nbytes
                        comp_n = int(enc_u8.nbytes)
                        blob.nbytes = comp_n
                        if blob.schema_node is not None:
                            blob.schema_node["n"] = comp_n
                            blob.schema_node["codec"] = LOOMKV_BLOB_CODEC
                            blob.schema_node["raw_n"] = raw_n
                        self.loomkv_encoded_tensors += 1
                        self.loomkv_raw_bytes += raw_n
                        self.loomkv_compressed_bytes += comp_n
                        any_compressed = True
                        raw_views.append((blob, memoryview(enc_u8).cast("B"), None))
                        continue
                raw_views.append((blob, memoryview(v8), None))
            elif _is_np_array(blob.source):
                raw_views.append((blob, memoryview(blob.source).cast("B"), None))
            else:
                raw_views.append((blob, memoryview(blob.source), None))

        if any_compressed:
            out_views: list[tuple[int, int, Any]] = []
            cur = 0
            for blob, mv, s_mv in raw_views:
                off = _align_up(cur, BLOB_ALIGN)
                blob.offset = off
                if blob.schema_node is not None:
                    blob.schema_node["o"] = off
                out_views.append((off, blob.nbytes, mv))
                cur = off + blob.nbytes
                if s_mv is not None:
                    s_off = _align_up(cur, BLOB_ALIGN)
                    blob.statetier_scales_offset = s_off
                    if blob.schema_node is not None:
                        blob.schema_node["s_o"] = s_off
                    out_views.append((s_off, blob.statetier_scales_nbytes, s_mv))
                    cur = s_off + blob.statetier_scales_nbytes
            self.cursor = cur
            return out_views

        return [(blob.offset, blob.nbytes, mv) for blob, mv, _ in raw_views]


def _stream_write_section(
    fd: int,
    file_off: int,
    section_len: int,
    views: list[tuple[int, int, Any]],
    stage: mmap.mmap,
    stage_size: int,
) -> tuple[int, int]:
    """Stream `views` into 16 KiB-aligned `F_NOCACHE` writes; return `(crc32, aligned_bytes_written)`."""
    if section_len <= 0:
        return 0, 0
    aligned_total = _align_up(section_len, PAGE_ALIGN)
    crc = 0
    stage_mv = memoryview(stage)
    # Use a zero buffer slice only when padding gaps/tail
    pos = 0
    view_idx = 0
    view_pos = 0
    try:
        while pos < aligned_total:
            win_end = min(pos + stage_size, aligned_total)
            win_len = win_end - pos
            # Zero out staging window region needed for gaps/tail cleanly (or only gaps!)
            # Track last written cursor inside the staging window so we only zero gaps & tail.
            w_cur = 0
            while view_idx < len(views):
                b_off, b_len, b_mv = views[view_idx]
                if b_off >= win_end:
                    break
                if b_off + view_pos > pos + w_cur:
                    gap_end = min(b_off + view_pos - pos, win_len)
                    if gap_end > w_cur:
                        stage_mv[w_cur:gap_end] = bytes(gap_end - w_cur)
                        w_cur = gap_end
                avail_src = b_len - view_pos
                avail_dst = win_len - w_cur
                take = min(avail_src, avail_dst)
                if take > 0:
                    stage_mv[w_cur : w_cur + take] = b_mv[view_pos : view_pos + take]
                    w_cur += take
                    view_pos += take
                if view_pos >= b_len:
                    view_idx += 1
                    view_pos = 0
                if w_cur >= win_len:
                    break
            if w_cur < win_len:
                stage_mv[w_cur:win_len] = bytes(win_len - w_cur)

            valid_in_win = max(0, min(section_len - pos, win_len))
            if valid_in_win > 0:
                crc = zlib.crc32(stage_mv[:valid_in_win], crc) & 0xFFFFFFFF

            _DEFAULT_IO_BACKEND.write_aligned(fd, stage, win_len, file_off + pos)
            pos = win_end
    finally:
        stage_mv.release()
        for _, _, b_mv in views:
            try:
                b_mv.release()
            except Exception:
                pass
    return crc, aligned_total


def _release_views(views: list[tuple[int, int, Any]]) -> None:
    for _, _, b_mv in views:
        try:
            b_mv.release()
        except Exception:
            pass


@dataclass
class _ReadBlobSpec:
    idx: int
    kind: str  # "mx" | "np" | "bytes" | "bytearray"
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    codec: str = "none"
    raw_nbytes: int = 0
    q_nbytes: int = 0
    scales_rel_offset: int = 0
    scales_nbytes: int = 0
    scales_shape: tuple[int, ...] = ()
    rht128_seed: int = 0
    rht128_rows_per_head: int = 0
    rht128_fp16_passthrough: bool = False


def _collect_read_blobs(schema: Any, specs: list[_ReadBlobSpec]) -> None:
    if not isinstance(schema, dict):
        return
    tag = schema.get("__t")
    if tag in ("mx", "np", "bytes", "bytearray"):
        o = int(schema["o"])
        n = int(schema["n"])
        if o < 0 or n < 0:
            raise ValueError("Negative blob offset/length in schema")
        raw_c = schema.get("c")
        codec = str(raw_c if raw_c is not None else schema.get("codec", "none"))
        dt_str = str(schema.get("dt", ""))
        shape = tuple(int(d) for d in schema.get("sh", ()))
        span_n = n
        q_n = 0
        s_rel = 0
        s_n = 0
        s_shape: tuple[int, ...] = ()
        rht_seed = 0
        rht_rph = 0
        rht_fp16 = False
        if codec == "none":
            raw_n = n
        elif codec == LOOMKV_BLOB_CODEC:
            if tag != "mx" or dt_str != "bfloat16":
                raise ValueError(f"Unsupported LoomKV blob target: kind={tag!r} dt={dt_str!r}")
            raw_n = int(schema["raw_n"])
            if raw_n <= 0 or (raw_n % 2) != 0:
                raise ValueError(f"Invalid LoomKV raw_n in schema: {raw_n}")
            if n <= 0:
                raise ValueError(f"Invalid LoomKV compressed byte length in schema: {n}")
        elif codec == STATETIER_BLOB_CODEC:
            if tag != "mx" or dt_str != "float32":
                raise ValueError(f"Unsupported StateTier blob target: kind={tag!r} dt={dt_str!r}")
            if len(shape) not in (3, 4) or any(d <= 0 for d in shape):
                raise ValueError(f"Invalid StateTier tensor shape in schema: {shape!r}")
            ax_raw = int(schema["ax"])
            norm_ax = ax_raw if ax_raw >= 0 else (len(shape) + ax_raw)
            if norm_ax == len(shape) - 2:
                s_shape = shape[:-1] + (1,)
            elif norm_ax == len(shape) - 1:
                s_shape = shape[:-2] + (1, shape[-1])
            else:
                raise ValueError(f"Invalid StateTier value axis {ax_raw!r} for shape {shape!r}")
            expected_q = math.prod(shape)
            expected_raw = expected_q * 4
            expected_s = math.prod(s_shape) * 4
            if n != expected_q:
                raise ValueError(f"StateTier int8 byte-length mismatch: expected {expected_q}, got {n}")
            if "raw_n" in schema and int(schema["raw_n"]) != expected_raw:
                raise ValueError(
                    f"StateTier raw_n mismatch: expected {expected_raw}, got {schema['raw_n']!r}"
                )
            s_o = int(schema["s_o"])
            s_n = int(schema["s_n"])
            if s_n != expected_s or s_n <= 0:
                raise ValueError(f"StateTier scales byte-length mismatch: expected {expected_s}, got {s_n}")
            if s_o < (o + n) or (s_o - (o + n)) >= BLOB_ALIGN or (s_o % 4) != 0:
                raise ValueError(f"Invalid StateTier scales offset {s_o} for codes range [{o}, {o + n})")
            raw_n = expected_raw
            q_n = n
            s_rel = s_o - o
            span_n = (s_o + s_n) - o
        elif codec == RHT128_STATETIER_BLOB_CODEC:
            if tag != "mx" or dt_str != "float32":
                raise ValueError(f"Unsupported RHT-128 blob target: kind={tag!r} dt={dt_str!r}")
            if (o % 2) != 0:
                raise ValueError(f"Misaligned RHT-128 blob offset in schema: {o}")
            if len(shape) not in (3, 4) or any(d <= 0 for d in shape):
                raise ValueError(f"Invalid RHT-128 tensor shape in schema: {shape!r}")
            expected_elems = math.prod(shape)
            expected_raw = expected_elems * 4
            if "raw_n" in schema and int(schema["raw_n"]) != expected_raw:
                raise ValueError(
                    f"RHT-128 raw_n mismatch: expected {expected_raw}, got {schema['raw_n']!r}"
                )
            fp16_raw = schema.get("fp16", 0)
            if isinstance(fp16_raw, bool):
                rht_fp16 = fp16_raw
            elif isinstance(fp16_raw, int) and fp16_raw in (0, 1):
                rht_fp16 = bool(fp16_raw)
            else:
                raise ValueError(f"Invalid RHT-128 fp16 flag in schema: {fp16_raw!r}")
            if rht_fp16:
                if "s_o" in schema or "s_n" in schema:
                    raise ValueError("Unexpected scales metadata on RHT-128 FP16 passthrough blob")
                expected_f16 = expected_elems * 2
                if n != expected_f16:
                    raise ValueError(
                        f"RHT-128 FP16 byte-length mismatch: expected {expected_f16}, got {n}"
                    )
                raw_n = expected_raw
            else:
                if shape[-1] < RHT128_MIN_KEY_DIM or (shape[-1] % RHT128_MIN_KEY_DIM) != 0:
                    raise ValueError(f"Invalid RHT-128 key dim in schema shape: {shape!r}")
                g_raw = schema.get("g", 32)
                if isinstance(g_raw, bool) or not isinstance(g_raw, int) or g_raw != 32:
                    raise ValueError(f"Unsupported RHT-128 group size in schema: {g_raw!r}")
                seed_raw = schema.get("seed")
                if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0 or seed_raw > 0xFFFFFFFFFFFFFFFF:
                    raise ValueError(f"Invalid RHT-128 seed in schema: {seed_raw!r}")
                rph_raw = schema.get("rph")
                if (
                    isinstance(rph_raw, bool)
                    or not isinstance(rph_raw, int)
                    or rph_raw < 0
                    or rph_raw > 0x7FFFFFFFFFFFFFFF
                ):
                    raise ValueError(f"Invalid RHT-128 rows_per_head in schema: {rph_raw!r}")
                expected_q = expected_elems
                expected_s = (expected_elems // 32) * 2
                if n != expected_q:
                    raise ValueError(f"RHT-128 int8 byte-length mismatch: expected {expected_q}, got {n}")
                s_o = int(schema["s_o"])
                s_n = int(schema["s_n"])
                if s_n != expected_s or s_n <= 0:
                    raise ValueError(f"RHT-128 scales byte-length mismatch: expected {expected_s}, got {s_n}")
                if s_o < (o + n) or (s_o - (o + n)) >= BLOB_ALIGN or (s_o % 2) != 0:
                    raise ValueError(f"Invalid RHT-128 scales offset {s_o} for codes range [{o}, {o + n})")
                raw_n = expected_raw
                q_n = n
                s_rel = s_o - o
                span_n = (s_o + s_n) - o
                rht_seed = int(seed_raw)
                rht_rph = int(rph_raw)
        else:
            raise ValueError(f"Unsupported blob codec in PrefixDiskStore schema: {codec!r}")
        specs.append(
            _ReadBlobSpec(
                idx=len(specs),
                kind=tag,
                offset=o,
                nbytes=span_n,
                dtype=dt_str,
                shape=shape,
                codec=codec,
                raw_nbytes=raw_n,
                q_nbytes=q_n,
                scales_rel_offset=s_rel,
                scales_nbytes=s_n,
                scales_shape=s_shape,
                rht128_seed=rht_seed,
                rht128_rows_per_head=rht_rph,
                rht128_fp16_passthrough=rht_fp16,
            )
        )
        return
    if tag in ("tup", "lst"):
        for item in schema["v"]:
            _collect_read_blobs(item, specs)
    elif tag == "dct":
        for k, v in schema["v"]:
            _collect_read_blobs(k, specs)
            _collect_read_blobs(v, specs)
    elif tag == "dc":
        for _, v in schema["f"]:
            _collect_read_blobs(v, specs)


def _validate_mx_shape_bytes(shape: tuple[int, ...], elem_size: int, expected_nbytes: int) -> None:
    expected = int(elem_size)
    for d in shape:
        if d < 0:
            raise ValueError("Negative dimension in mx.array shape")
        expected *= d
    if expected != expected_nbytes:
        raise ValueError(f"mx.array byte-length mismatch: expected {expected}, got {expected_nbytes}")


def _ensure_loomkv_scratch(scratch_holder: list[Any], min_bytes: int) -> Any:
    import numpy as np

    buf = scratch_holder[0]
    if buf is None or int(buf.size) < min_bytes:
        buf = np.empty((min_bytes,), dtype=np.uint8)
        scratch_holder[0] = buf
    return buf


def _decode_blob_from_buffer(
    spec: _ReadBlobSpec,
    buf: Any,
    mx_out: list[Any],
    *,
    loomkv_scratch: list[Any] | None = None,
    decode_stats: dict[str, int] | None = None,
) -> Any:
    if spec.kind == "bytes":
        return bytes(buf)
    if spec.kind == "bytearray":
        return bytearray(buf)
    if spec.kind == "np":
        import numpy as np

        dt = np.dtype(spec.dtype)
        expected = int(dt.itemsize)
        for d in spec.shape:
            if d < 0:
                raise ValueError("Negative dimension in ndarray shape")
            expected *= d
        if expected != spec.nbytes:
            raise ValueError(f"ndarray byte-length mismatch: expected {expected}, got {spec.nbytes}")
        if spec.nbytes == 0:
            return np.empty(spec.shape, dtype=dt)
        return np.frombuffer(buf, dtype=dt).copy().reshape(spec.shape)
    if spec.kind == "mx":
        import mlx.core as mx
        import numpy as np

        dt = _name_to_mlx_dtype(spec.dtype)
        if spec.codec == STATETIER_BLOB_CODEC:
            _validate_mx_shape_bytes(spec.shape, int(dt.size), spec.raw_nbytes)
            q_u8 = np.frombuffer(buf, dtype=np.uint8, count=spec.q_nbytes, offset=0)
            s_u8 = np.frombuffer(buf, dtype=np.uint8, count=spec.scales_nbytes, offset=spec.scales_rel_offset)
            q_i8 = mx.array(q_u8).view(mx.int8).reshape(spec.shape)
            s_f32 = mx.array(s_u8).view(mx.float32).reshape(spec.scales_shape)
            arr = q_i8.astype(mx.float32) * s_f32  # guard: allow-fp32
            mx_out.append(arr)
            if decode_stats is not None:
                decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1
            return arr
        if spec.codec == RHT128_STATETIER_BLOB_CODEC:
            _validate_mx_shape_bytes(spec.shape, int(dt.size), spec.raw_nbytes)
            if spec.rht128_fp16_passthrough:
                f16_u8 = np.frombuffer(buf, dtype=np.uint8, count=spec.nbytes, offset=0)
                arr = mx.array(f16_u8).view(mx.float16).reshape(spec.shape).astype(mx.float32)  # guard: allow-fp32
                mx_out.append(arr)
                if decode_stats is not None:
                    decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1
                    decode_stats["statetier_fp16_passthrough_tensors"] = (
                        decode_stats.get("statetier_fp16_passthrough_tensors", 0) + 1
                    )
                return arr
            sc = _import_state_codec()
            if sc is None:
                raise RuntimeError(
                    "fast_shared._state_codec_neon is required to decode rht128_vint8_g32_fp16 PrefixDiskStore entry"
                )
            if loomkv_scratch is not None:
                scratch = _ensure_loomkv_scratch(loomkv_scratch, spec.raw_nbytes)
                dst_u8 = scratch[: spec.raw_nbytes]
            else:
                dst_u8 = np.empty((spec.raw_nbytes,), dtype=np.uint8)
            q_i8 = np.frombuffer(buf, dtype=np.int8, count=spec.q_nbytes, offset=0)
            s_u16 = np.frombuffer(buf, dtype=np.uint16, count=spec.scales_nbytes // 2, offset=spec.scales_rel_offset)
            sc.rht128_decode(
                q_i8,
                s_u16,
                shape=spec.shape,
                seed=spec.rht128_seed,
                rows_per_head=spec.rht128_rows_per_head,
                out=dst_u8.view(np.float32).reshape(spec.shape),
            )
            arr = mx.array(dst_u8).view(mx.float32).reshape(spec.shape)
            mx_out.append(arr)
            if decode_stats is not None:
                decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1
            return arr
        if spec.codec == LOOMKV_BLOB_CODEC:
            _validate_mx_shape_bytes(spec.shape, int(dt.size), spec.raw_nbytes)
            ck = _import_loomkv_codec()
            if ck is None or not ck.loomkv_available():
                raise RuntimeError("Native C++17 LoomKV codec is required to decode loomkv_exp8_v1 PrefixDiskStore entry")
            if loomkv_scratch is not None:
                scratch = _ensure_loomkv_scratch(loomkv_scratch, spec.raw_nbytes)
                dst_u8 = scratch[: spec.raw_nbytes]
            else:
                dst_u8 = np.empty((spec.raw_nbytes,), dtype=np.uint8)
            ck.loomkv_bf16_decode_u16(
                buf,
                expected_elems=spec.raw_nbytes // 2,
                out=dst_u8.view(np.uint16),
            )
            arr = mx.array(dst_u8).view(dt).reshape(spec.shape)
            mx_out.append(arr)
            if decode_stats is not None:
                decode_stats["tensors"] = decode_stats.get("tensors", 0) + 1
            return arr
        if spec.nbytes == 0:
            arr = mx.zeros(spec.shape, dtype=dt)
            mx_out.append(arr)
            return arr
        _validate_mx_shape_bytes(spec.shape, int(dt.size), spec.nbytes)
        u8 = np.frombuffer(buf, dtype=np.uint8)
        arr = mx.array(u8).view(dt).reshape(spec.shape)
        mx_out.append(arr)
        return arr
    raise ValueError(f"Unknown blob kind {spec.kind!r}")


def _decode_window_blobs(
    win_mv: memoryview,
    pos: int,
    win_len: int,
    non_empty: list[_ReadBlobSpec],
    spec_i: int,
    active_span: list[tuple[_ReadBlobSpec, bytearray, int]],
    decoded: list[Any],
    mx_out: list[Any],
    loomkv_scratch: list[Any],
    decode_stats: dict[str, int],
) -> tuple[int, list[tuple[_ReadBlobSpec, bytearray, int]]]:
    """Decode all blobs falling in `[pos, pos + win_len)` using contiguous MLX slabs + pipelined LoomKV NEON."""
    win_end = pos + win_len

    # 1. Continue any blobs spanning from previous window
    still_active: list[tuple[_ReadBlobSpec, bytearray, int]] = []
    for sp, acc, filled in active_span:
        rem = sp.nbytes - filled
        take = min(rem, win_len)
        acc[filled : filled + take] = win_mv[:take]
        filled += take
        if filled >= sp.nbytes:
            decoded[sp.idx] = _decode_blob_from_buffer(
                sp, acc, mx_out, loomkv_scratch=loomkv_scratch, decode_stats=decode_stats
            )
        else:
            still_active.append((sp, acc, filled))

    # 2. Partition blobs starting in [pos, win_end) into raw MLX vs LoomKV vs StateTier vs RHT-128 vs other vs spanning
    mx_local: list[tuple[_ReadBlobSpec, int]] = []
    loomkv_local: list[tuple[_ReadBlobSpec, int]] = []
    statetier_local: list[tuple[_ReadBlobSpec, int]] = []
    rht128_local: list[tuple[_ReadBlobSpec, int]] = []
    rht128_fp16_local: list[tuple[_ReadBlobSpec, int]] = []
    min_mx_rel = win_len
    max_mx_end = 0
    min_st_rel = win_len
    max_st_end = 0
    min_f16_rel = win_len
    max_f16_end = 0
    while spec_i < len(non_empty):
        sp = non_empty[spec_i]
        if sp.offset >= win_end:
            break
        rel = sp.offset - pos
        if rel + sp.nbytes <= win_len:
            if sp.kind == "mx" and sp.codec == LOOMKV_BLOB_CODEC:
                loomkv_local.append((sp, rel))
            elif sp.kind == "mx" and sp.codec == STATETIER_BLOB_CODEC:
                statetier_local.append((sp, rel))
                if rel < min_st_rel:
                    min_st_rel = rel
                end_s = rel + sp.nbytes
                if end_s > max_st_end:
                    max_st_end = end_s
            elif sp.kind == "mx" and sp.codec == RHT128_STATETIER_BLOB_CODEC:
                if sp.rht128_fp16_passthrough:
                    rht128_fp16_local.append((sp, rel))
                    if rel < min_f16_rel:
                        min_f16_rel = rel
                    end_f = rel + sp.nbytes
                    if end_f > max_f16_end:
                        max_f16_end = end_f
                else:
                    rht128_local.append((sp, rel))
            elif sp.kind == "mx" and len(sp.shape) > 0:
                mx_local.append((sp, rel))
                if rel < min_mx_rel:
                    min_mx_rel = rel
                end_r = rel + sp.nbytes
                if end_r > max_mx_end:
                    max_mx_end = end_r
            else:
                sub_mv = win_mv[rel : rel + sp.nbytes]
                try:
                    decoded[sp.idx] = _decode_blob_from_buffer(
                        sp, sub_mv, mx_out, loomkv_scratch=loomkv_scratch, decode_stats=decode_stats
                    )
                finally:
                    sub_mv.release()
        else:
            acc = bytearray(sp.nbytes)
            take = win_len - rel
            acc[:take] = win_mv[rel:win_len]
            still_active.append((sp, acc, take))
        spec_i += 1

    # 3. Single contiguous MLX slab copy for all raw MLX tensors inside this window (64-byte aligned offsets)
    if mx_local:
        import mlx.core as mx
        import numpy as np

        slab_mv = win_mv[min_mx_rel:max_mx_end]
        try:
            u8 = np.frombuffer(slab_mv, dtype=np.uint8)
            slab_mx = mx.array(u8)
            del u8
        finally:
            slab_mv.release()
        mx_out.append(slab_mx)
        for sp, rel in mx_local:
            dt = _name_to_mlx_dtype(sp.dtype)
            _validate_mx_shape_bytes(sp.shape, int(dt.size), sp.nbytes)
            loc = rel - min_mx_rel
            arr = slab_mx[loc : loc + sp.nbytes].view(dt).reshape(sp.shape)
            decoded[sp.idx] = arr
            mx_out.append(arr)

    # 4. Pipelined multi-threaded C++17 NEON decode for all LoomKV BF16 tensors inside this window -> 1 MLX slab
    if loomkv_local:
        import mlx.core as mx
        import numpy as np

        ck = _import_loomkv_codec()
        if ck is None or not ck.loomkv_available():
            raise RuntimeError("Native C++17 LoomKV codec is required to decode loomkv_exp8_v1 PrefixDiskStore entry")
        total_raw = 0
        for sp, _ in loomkv_local:
            _validate_mx_shape_bytes(sp.shape, 2, sp.raw_nbytes)
            total_raw += sp.raw_nbytes
        scratch = _ensure_loomkv_scratch(loomkv_scratch, total_raw)
        cur_off = 0
        offsets: list[tuple[_ReadBlobSpec, int]] = []
        for sp, rel in loomkv_local:
            sub_mv = win_mv[rel : rel + sp.nbytes]
            try:
                dst_u16 = scratch[cur_off : cur_off + sp.raw_nbytes].view(np.uint16)
                ck.loomkv_bf16_decode_u16(sub_mv, expected_elems=sp.raw_nbytes // 2, out=dst_u16)
            finally:
                sub_mv.release()
            offsets.append((sp, cur_off))
            cur_off += sp.raw_nbytes
            decode_stats["tensors"] = decode_stats.get("tensors", 0) + 1
        slab_mx = mx.array(scratch[:total_raw])
        mx_out.append(slab_mx)
        for sp, loc in offsets:
            arr = slab_mx[loc : loc + sp.raw_nbytes].view(mx.bfloat16).reshape(sp.shape)
            decoded[sp.idx] = arr
            mx_out.append(arr)

    # 5. Single contiguous MLX slab copy + batched lazy FP32 dequantize for StateTier value-axis int8 tensors
    if statetier_local:
        import mlx.core as mx
        import numpy as np

        st_slab_mv = win_mv[min_st_rel:max_st_end]
        try:
            u8 = np.frombuffer(st_slab_mv, dtype=np.uint8)
            st_slab_mx = mx.array(u8)
            del u8
        finally:
            st_slab_mv.release()
        for sp, rel in statetier_local:
            _validate_mx_shape_bytes(sp.shape, 4, sp.raw_nbytes)
            loc = rel - min_st_rel
            q_i8 = st_slab_mx[loc : loc + sp.q_nbytes].view(mx.int8).reshape(sp.shape)
            s_loc = loc + sp.scales_rel_offset
            s_f32 = st_slab_mx[s_loc : s_loc + sp.scales_nbytes].view(mx.float32).reshape(sp.scales_shape)
            arr = q_i8.astype(mx.float32) * s_f32  # guard: allow-fp32
            decoded[sp.idx] = arr
            mx_out.append(arr)
            decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1

    # 6. Multi-threaded C++17 NEON RHT-128 + StateTier decode for all compressed GDN layers -> 1 MLX slab
    if rht128_local:
        import mlx.core as mx
        import numpy as np

        sc = _import_state_codec()
        if sc is None:
            raise RuntimeError(
                "fast_shared._state_codec_neon is required to decode rht128_vint8_g32_fp16 PrefixDiskStore entry"
            )
        total_raw = 0
        for sp, _ in rht128_local:
            _validate_mx_shape_bytes(sp.shape, 4, sp.raw_nbytes)
            total_raw += sp.raw_nbytes
        scratch = _ensure_loomkv_scratch(loomkv_scratch, total_raw)
        cur_off = 0
        rht_offsets: list[tuple[_ReadBlobSpec, int]] = []
        for sp, rel in rht128_local:
            sub_mv = win_mv[rel : rel + sp.nbytes]
            q_i8 = None
            s_u16 = None
            dst_f32 = None
            try:
                q_i8 = np.frombuffer(sub_mv, dtype=np.int8, count=sp.q_nbytes, offset=0)
                s_u16 = np.frombuffer(
                    sub_mv, dtype=np.uint16, count=sp.scales_nbytes // 2, offset=sp.scales_rel_offset
                )
                dst_f32 = scratch[cur_off : cur_off + sp.raw_nbytes].view(np.float32).reshape(sp.shape)
                sc.rht128_decode(
                    q_i8,
                    s_u16,
                    shape=sp.shape,
                    seed=sp.rht128_seed,
                    rows_per_head=sp.rht128_rows_per_head,
                    out=dst_f32,
                )
            finally:
                q_i8 = None
                s_u16 = None
                dst_f32 = None
                sub_mv.release()
            rht_offsets.append((sp, cur_off))
            cur_off += sp.raw_nbytes
            decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1
        rht_slab_mx = mx.array(scratch[:total_raw])
        mx_out.append(rht_slab_mx)
        for sp, loc in rht_offsets:
            arr = rht_slab_mx[loc : loc + sp.raw_nbytes].view(mx.float32).reshape(sp.shape)
            decoded[sp.idx] = arr
            mx_out.append(arr)

    # 7. Single contiguous MLX slab copy + lazy FP16->FP32 widen for RHT-128 FP16 passthrough layers
    if rht128_fp16_local:
        import mlx.core as mx
        import numpy as np

        f16_slab_mv = win_mv[min_f16_rel:max_f16_end]
        u8 = None
        try:
            u8 = np.frombuffer(f16_slab_mv, dtype=np.uint8)
            f16_slab_mx = mx.array(u8)
        finally:
            u8 = None
            f16_slab_mv.release()
        for sp, rel in rht128_fp16_local:
            _validate_mx_shape_bytes(sp.shape, 4, sp.raw_nbytes)
            loc = rel - min_f16_rel
            arr = (
                f16_slab_mx[loc : loc + sp.nbytes]
                .view(mx.float16)
                .reshape(sp.shape)
                .astype(mx.float32)  # guard: allow-fp32
            )
            decoded[sp.idx] = arr
            mx_out.append(arr)
            decode_stats["statetier_tensors"] = decode_stats.get("statetier_tensors", 0) + 1
            decode_stats["statetier_fp16_passthrough_tensors"] = (
                decode_stats.get("statetier_fp16_passthrough_tensors", 0) + 1
            )

    return spec_i, still_active


def _stream_read_section(
    fd: int,
    file_off: int,
    section_len: int,
    expected_crc32: int,
    schema: Any,
    stage: mmap.mmap,
    stage_size: int,
    mx_out: list[Any],
    decode_stats: dict[str, int] | None = None,
) -> tuple[list[Any], int]:
    """Stream-read section with 16 KiB-aligned `F_NOCACHE` `preadv`, verify CRC32, and decode blobs.

    For multi-window sections (`> stage_size`), overlaps NVMe `preadv`, sequential `zlib.crc32`,
    and single-slab `mx.array` materialization / LoomKV NEON decode across 2 page-aligned `mmap`
    buffers (`<= 16 MiB`).
    """
    specs: list[_ReadBlobSpec] = []
    _collect_read_blobs(schema, specs)
    for sp in specs:
        if sp.offset + sp.nbytes > section_len:
            raise ValueError("Blob extends past section_len")

    stats = decode_stats if decode_stats is not None else {}
    loomkv_scratch: list[Any] = [None]
    decoded: list[Any] = [None] * len(specs)
    non_empty: list[_ReadBlobSpec] = []
    for sp in specs:
        if sp.nbytes == 0:
            decoded[sp.idx] = _decode_blob_from_buffer(
                sp, b"", mx_out, loomkv_scratch=loomkv_scratch, decode_stats=stats
            )
        else:
            non_empty.append(sp)
    non_empty.sort(key=lambda s: s.offset)

    if section_len <= 0:
        if expected_crc32 != 0:
            raise ValueError("Non-zero CRC32 for empty section")
        return decoded, 0

    aligned_total = _align_up(section_len, PAGE_ALIGN)
    crc = 0
    spec_i = 0
    active_span: list[tuple[_ReadBlobSpec, bytearray, int]] = []

    if aligned_total <= stage_size:
        # Fast synchronous single-window path (zero thread overhead for <= 8 MiB sections).
        got = _DEFAULT_IO_BACKEND.read_aligned(fd, stage, aligned_total, file_off)
        if got != aligned_total:
            raise EOFError(f"Truncated section read: expected {aligned_total}, got {got}")
        stage_mv = memoryview(stage)
        win_mv = stage_mv[:aligned_total]
        try:
            crc = zlib.crc32(stage_mv[:section_len], 0) & 0xFFFFFFFF
            spec_i, active_span = _decode_window_blobs(
                win_mv, 0, aligned_total, non_empty, spec_i, active_span, decoded, mx_out, loomkv_scratch, stats
            )
        finally:
            win_mv.release()
            stage_mv.release()
    else:
        # Double-buffered 3-way pipeline: io_pool(preadv) || crc_pool(crc32) || main(slab mx.array / LoomKV NEON).
        stage2 = mmap.mmap(-1, stage_size)
        bufs = (stage, stage2)
        mvs = (memoryview(stage), memoryview(stage2))
        crc_state = [0]

        def _upd_crc(buf_idx: int, valid_n: int) -> int:
            sub = mvs[buf_idx][:valid_n]
            try:
                c = zlib.crc32(sub, crc_state[0]) & 0xFFFFFFFF
                crc_state[0] = c
                return c
            finally:
                sub.release()

        n_wins = (aligned_total + stage_size - 1) // stage_size
        fut_io = None
        fut_crc = None
        try:
            with ThreadPoolExecutor(max_workers=1) as io_pool, ThreadPoolExecutor(max_workers=1) as crc_pool:
                w0 = min(stage_size, aligned_total)
                fut_io = io_pool.submit(_DEFAULT_IO_BACKEND.read_aligned, fd, bufs[0], w0, file_off)
                for idx in range(n_wins):
                    cur_slot = idx & 1
                    pos = idx * stage_size
                    win_len = min(stage_size, aligned_total - pos)
                    got = fut_io.result()
                    fut_io = None
                    if got != win_len:
                        raise EOFError(f"Truncated section read: expected {win_len}, got {got}")
                    # Ensure previous CRC on nxt_slot completed before scheduling next NVMe write into nxt_slot.
                    if fut_crc is not None:
                        fut_crc.result()
                        fut_crc = None
                    if idx + 1 < n_wins:
                        nxt_slot = (idx + 1) & 1
                        nxt_pos = (idx + 1) * stage_size
                        nxt_len = min(stage_size, aligned_total - nxt_pos)
                        fut_io = io_pool.submit(
                            _DEFAULT_IO_BACKEND.read_aligned, fd, bufs[nxt_slot], nxt_len, file_off + nxt_pos
                        )
                    valid_len = max(0, min(section_len - pos, win_len))
                    if valid_len > 0:
                        fut_crc = crc_pool.submit(_upd_crc, cur_slot, valid_len)
                    win_mv = mvs[cur_slot][:win_len]
                    try:
                        spec_i, active_span = _decode_window_blobs(
                            win_mv,
                            pos,
                            win_len,
                            non_empty,
                            spec_i,
                            active_span,
                            decoded,
                            mx_out,
                            loomkv_scratch,
                            stats,
                        )
                    finally:
                        win_mv.release()
                if fut_crc is not None:
                    fut_crc.result()
                    fut_crc = None
                crc = crc_state[0]
        finally:
            if fut_io is not None:
                try:
                    fut_io.result()
                except Exception:
                    pass
            if fut_crc is not None:
                try:
                    fut_crc.result()
                except Exception:
                    pass
            for mv in mvs:
                mv.release()
            stage2.close()

    if active_span or spec_i != len(non_empty):
        raise ValueError("Incomplete blob decode across section")
    if (crc & 0xFFFFFFFF) != (expected_crc32 & 0xFFFFFFFF):
        raise ValueError(f"CRC32 mismatch: computed {crc:#010x}, expected {expected_crc32:#010x}")
    return decoded, aligned_total


def _reconstruct_from_schema(schema: Any, blobs: list[Any], cursor: list[int]) -> Any:
    if schema is None or isinstance(schema, (bool, int, float, str)):
        return schema
    if not isinstance(schema, dict):
        raise ValueError(f"Unexpected schema node type: {type(schema).__name__}")
    tag = schema.get("__t")
    if tag == "f64":
        return struct.unpack("<d", struct.pack("<Q", int(schema["b"])))[0]
    if tag in ("mx", "np", "bytes", "bytearray"):
        idx = cursor[0]
        cursor[0] = idx + 1
        return blobs[idx]
    if tag == "tup":
        return tuple(_reconstruct_from_schema(item, blobs, cursor) for item in schema["v"])
    if tag == "lst":
        return [_reconstruct_from_schema(item, blobs, cursor) for item in schema["v"]]
    if tag == "dct":
        return {
            _reconstruct_from_schema(k, blobs, cursor): _reconstruct_from_schema(v, blobs, cursor)
            for k, v in schema["v"]
        }
    if tag == "mx_dt":
        return _name_to_mlx_dtype(str(schema["dt"]))
    if tag == "np_dt":
        import numpy as np

        return np.dtype(str(schema["dt"]))
    if tag == "dc":
        cls = _resolve_dataclass(str(schema["tag"]))
        kwargs = {str(fname): _reconstruct_from_schema(fval, blobs, cursor) for fname, fval in schema["f"]}
        return cls(**kwargs)
    raise ValueError(f"Unknown schema tag {tag!r}")


@dataclass(frozen=True)
class DiskEntryMeta:
    """In-memory metadata for one `.pfxd` chain segment on disk."""

    chain_key: str
    parent_chain_key: str
    first_chunk_key: str
    start_depth: int
    end_depth: int
    chunk_tokens: int
    total_tokens: int
    has_snapshot: bool
    pinned: bool
    file_bytes: int
    payload_bytes: int


@dataclass(frozen=True)
class DiskSnapshotMeta:
    """In-memory metadata for one snapshot-only `.pfxs` checkpoint on disk."""

    chain_key: str
    first_chunk_key: str
    depth: int
    chunk_tokens: int
    total_tokens: int
    pinned: bool
    file_bytes: int
    payload_bytes: int


@dataclass(frozen=True)
class DiskLoadedSegment:
    """Decoded payload of one `.pfxd` chain segment."""

    meta: DiskEntryMeta
    tokens: tuple[tuple[int, ...], ...]
    chunks: tuple[Any, ...]
    snapshot: Any = None


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not key or len(key) > 128:
        raise ValueError(f"Invalid chain_key: {key!r}")
    # Strictly allow hex / safe ASCII filename characters (prevent path traversal).
    for ch in key:
        if not (ch.isalnum() or ch in ("_", "-")):
            raise ValueError(f"Unsafe character in chain_key: {key!r}")
    return key


class PrefixDiskStore:
    """`F_NOCACHE` 16 KiB-aligned content-addressed L2 spill/reload store for `PrefixTree`."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        disk_byte_budget: int = DEFAULT_DISK_BYTE_BUDGET,
        min_disk_tokens: int = DEFAULT_MIN_DISK_TOKENS,
        admission_min_hits: int = DEFAULT_DISK_ADMISSION_MIN_HITS,
        pin_session: bool = False,
        io_chunk_bytes: int = DEFAULT_IO_CHUNK_BYTES,
        sighting_window: int = DEFAULT_SIGHTING_WINDOW,
        bf16_codec: str = DEFAULT_BF16_CODEC,
        loomkv_min_bytes: int = DEFAULT_LOOMKV_MIN_BYTES,
        snapshot_codec: str = DEFAULT_SNAPSHOT_CODEC,
    ) -> None:
        if int(disk_byte_budget) < 0:
            raise ValueError(f"disk_byte_budget must be non-negative, got {disk_byte_budget}")
        if int(min_disk_tokens) < MIN_ALLOWED_DISK_TOKENS:
            raise ValueError(
                f"min_disk_tokens must be >= {MIN_ALLOWED_DISK_TOKENS} "
                f"(short prefixes recompute faster than SSD reload), got {min_disk_tokens}"
            )
        if int(admission_min_hits) < MIN_ALLOWED_ADMISSION_HITS:
            raise ValueError(
                f"admission_min_hits must be >= {MIN_ALLOWED_ADMISSION_HITS} "
                "(use pin_session=True for explicit 1st-turn SSD persistence), "
                f"got {admission_min_hits}"
            )
        io_sz = int(io_chunk_bytes)
        if io_sz < PAGE_ALIGN or (io_sz % PAGE_ALIGN) != 0:
            raise ValueError(f"io_chunk_bytes must be a positive multiple of {PAGE_ALIGN}, got {io_chunk_bytes}")
        norm_codec = str(bf16_codec).strip().lower()
        if norm_codec not in VALID_BF16_CODECS:
            raise ValueError(
                f"bf16_codec must be one of {sorted(VALID_BF16_CODECS)}, got {bf16_codec!r}"
            )
        min_loom_b = int(loomkv_min_bytes)
        if min_loom_b < 0:
            raise ValueError(f"loomkv_min_bytes must be non-negative, got {loomkv_min_bytes}")
        if norm_codec == "loomkv" and not _loomkv_codec_available():
            raise RuntimeError("bf16_codec='loomkv' requested but native C++17 LoomKV codec is unavailable")
        norm_snap_codec = str(snapshot_codec).strip().lower()
        eff_snap_codec = resolve_snapshot_codec(norm_snap_codec)

        self.root_dir: Path = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.disk_byte_budget: int = int(disk_byte_budget)
        self.min_disk_tokens: int = int(min_disk_tokens)
        self.admission_min_hits: int = int(admission_min_hits)
        self.pin_session_default: bool = bool(pin_session)
        self.io_chunk_bytes: int = io_sz
        self.sighting_window: int = max(1, int(sighting_window))
        self.bf16_codec: str = norm_codec
        self.loomkv_min_bytes: int = min_loom_b
        self.snapshot_codec: str = norm_snap_codec
        self.effective_snapshot_codec: str = eff_snap_codec

        self._lock = threading.RLock()
        self._index: OrderedDict[str, DiskEntryMeta] = OrderedDict()
        self._children: dict[str, set[str]] = {}
        self._snapshots: OrderedDict[str, DiskSnapshotMeta] = OrderedDict()
        self._access_clock: int = 0
        self._segment_access: dict[str, int] = {}
        self._snapshot_access: dict[str, int] = {}
        # Optional session-completion ownership tracking (zero overhead when session_id=None).
        self._entry_sessions: dict[tuple[str, str], set[str]] = {}
        self._session_entries: dict[str, set[tuple[str, str]]] = {}
        self._reclaimable_entries: set[tuple[str, str]] = set()
        self._disk_bytes_held: int = 0
        self._sightings: OrderedDict[str, int] = OrderedDict()
        self._pinned_sessions: set[str] = set()
        self._tmp_seq: int = 0

        # Telemetry
        self.written_bytes: int = 0
        self.read_bytes: int = 0
        self.disk_hits: int = 0
        self.disk_misses: int = 0
        self.disk_evictions: int = 0
        self.disk_corruptions: int = 0
        self.disk_writes: int = 0
        self.disk_admission_rejects: int = 0
        self.disk_session_reclaimed: int = 0
        self.loomkv_encoded_tensors: int = 0
        self.loomkv_decoded_tensors: int = 0
        self.loomkv_raw_bytes: int = 0
        self.loomkv_compressed_bytes: int = 0
        self.loomkv_bytes_saved: int = 0
        self.statetier_encoded_tensors: int = 0
        self.statetier_decoded_tensors: int = 0
        self.statetier_fp16_passthrough_tensors: int = 0
        self.statetier_fp16_passthrough_decoded_tensors: int = 0
        self.statetier_raw_bytes: int = 0
        self.statetier_compressed_bytes: int = 0
        self.statetier_bytes_saved: int = 0

        self._scan_existing()

    def _entry_path(self, key: str) -> Path:
        return self.root_dir / f"{_validate_key(key)}{FILE_EXT}"

    def _snapshot_path(self, key: str) -> Path:
        return self.root_dir / f"{_validate_key(key)}{SNAPSHOT_EXT}"

    def _read_header_from_fd(
        self, fd: int, path: Path
    ) -> tuple[DiskEntryMeta, dict[str, Any], tuple[int, int, int, int, int, int]]:
        """Verify preamble + header CRC32 + file length on an already-opened `F_NOCACHE` fd."""
        st = os.fstat(fd)
        fsize = int(st.st_size)
        if fsize < PAGE_ALIGN or (fsize % PAGE_ALIGN) != 0:
            raise ValueError(f"Unaligned or truncated file size: {fsize}")

        stage = mmap.mmap(-1, PAGE_ALIGN)
        try:
            got = _DEFAULT_IO_BACKEND.read_aligned(fd, stage, PAGE_ALIGN, 0)
            if got != PAGE_ALIGN:
                raise EOFError("Truncated header page")
            preamble = stage[:_PREAMBLE_SIZE]
            (
                magic,
                version,
                flags,
                hdr_json_len,
                chunks_off,
                chunks_len,
                snap_off,
                snap_len,
                chunks_crc,
                snap_crc,
                hdr_crc,
            ) = struct.unpack(_PREAMBLE_FMT, preamble)
            if magic != MAGIC or version != FORMAT_VERSION:
                raise ValueError(f"Bad magic/version: {magic!r} v{version}")
            if hdr_json_len == 0 or hdr_json_len > (16 * 1024 * 1024):
                raise ValueError(f"Invalid header_json_len: {hdr_json_len}")
            hdr_aligned = _align_up(_PREAMBLE_SIZE + hdr_json_len, PAGE_ALIGN)
            if hdr_aligned > fsize:
                raise ValueError("Header extends past EOF")
            if hdr_aligned == PAGE_ALIGN:
                hdr_json_bytes = stage[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_json_len]
            else:
                stage.close()
                stage = mmap.mmap(-1, hdr_aligned)
                got2 = _DEFAULT_IO_BACKEND.read_aligned(fd, stage, hdr_aligned, 0)
                if got2 != hdr_aligned:
                    raise EOFError("Truncated multi-page header")
                preamble = stage[:_PREAMBLE_SIZE]
                hdr_json_bytes = stage[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_json_len]
        finally:
            stage.close()

        calc_hdr_crc = zlib.crc32(preamble[: _PREAMBLE_SIZE - 4]) & 0xFFFFFFFF
        calc_hdr_crc = zlib.crc32(hdr_json_bytes, calc_hdr_crc) & 0xFFFFFFFF
        if calc_hdr_crc != hdr_crc:
            raise ValueError(f"Header CRC32 mismatch: {calc_hdr_crc:#010x} != {hdr_crc:#010x}")

        # Validate section offsets, alignments, and bounds
        has_snap = bool(flags & _FLAG_HAS_SNAPSHOT)
        pinned = bool(flags & _FLAG_PINNED)
        is_snap_only = bool(flags & _FLAG_SNAPSHOT_ONLY)
        if path.suffix == SNAPSHOT_EXT and not is_snap_only:
            raise ValueError("Non-snapshot payload stored with .pfxs extension")
        if path.suffix == FILE_EXT and is_snap_only:
            raise ValueError("Snapshot-only payload stored with .pfxd extension")
        if is_snap_only and (not has_snap or chunks_len != 0 or chunks_crc != 0):
            raise ValueError("Invalid snapshot-only framing")
        if chunks_off != hdr_aligned or (chunks_off % PAGE_ALIGN) != 0:
            raise ValueError("Misaligned chunks_offset")
        chunks_aligned = _align_up(chunks_len, PAGE_ALIGN)
        expected_end = chunks_off + chunks_aligned
        if has_snap:
            if snap_off != expected_end or (snap_off % PAGE_ALIGN) != 0:
                raise ValueError("Misaligned snapshot_offset")
            expected_end = snap_off + _align_up(snap_len, PAGE_ALIGN)
        else:
            if snap_off != 0 or snap_len != 0:
                raise ValueError("Non-zero snapshot fields when has_snapshot=False")
        if fsize != expected_end:
            raise ValueError(f"File size mismatch: actual {fsize}, expected {expected_end}")

        hdr = json.loads(hdr_json_bytes.decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError("Header JSON is not an object")
        ckey = _validate_key(str(hdr["chain_key"]))
        if path.stem != ckey:
            raise ValueError(f"Filename key {path.stem!r} != header chain_key {ckey!r}")

        meta = DiskEntryMeta(
            chain_key=ckey,
            parent_chain_key=str(hdr["parent_chain_key"]),
            first_chunk_key=str(hdr["first_chunk_key"]),
            start_depth=int(hdr["start_depth"]),
            end_depth=int(hdr["end_depth"]),
            chunk_tokens=int(hdr["chunk_tokens"]),
            total_tokens=int(hdr["total_tokens"]),
            has_snapshot=has_snap,
            pinned=pinned,
            file_bytes=fsize,
            payload_bytes=int(hdr.get("payload_bytes", 0)),
        )
        if meta.start_depth < 1 or meta.end_depth < meta.start_depth or meta.chunk_tokens <= 0:
            raise ValueError("Invalid depth/chunk_tokens metadata")
        return meta, hdr, (chunks_off, chunks_len, snap_off, snap_len, chunks_crc, snap_crc)

    def _read_header_only(self, path: Path) -> tuple[DiskEntryMeta, dict[str, Any], tuple[int, int, int, int, int, int]]:
        """Open `path` with `F_NOCACHE` + `F_RDAHEAD=0`, verify preamble + header CRC32 + file length."""
        fd = os.open(str(path), os.O_RDONLY)
        try:
            _DEFAULT_IO_BACKEND.configure_read_fd(fd)
            return self._read_header_from_fd(fd, path)
        finally:
            os.close(fd)

    def _scan_existing(self) -> None:
        with self._lock:
            entries: list[tuple[float, Path]] = []
            for p in self.root_dir.iterdir():
                if p.name.startswith(".tmp."):
                    _safe_unlink(p)
                    continue
                if p.is_file() and p.suffix in (FILE_EXT, SNAPSHOT_EXT):
                    try:
                        entries.append((p.stat().st_mtime, p))
                    except OSError:
                        continue
            entries.sort(key=lambda item: item[0])
            for _, p in entries:
                try:
                    meta, hdr, _ = self._read_header_only(p)
                except Exception:
                    _safe_unlink(p)
                    self.disk_corruptions += 1
                    continue
                if p.suffix == SNAPSHOT_EXT:
                    if not hdr.get("snapshot_only", False):
                        _safe_unlink(p)
                        self.disk_corruptions += 1
                        continue
                    smeta = DiskSnapshotMeta(
                        chain_key=meta.chain_key,
                        first_chunk_key=meta.first_chunk_key,
                        depth=meta.end_depth,
                        chunk_tokens=meta.chunk_tokens,
                        total_tokens=meta.total_tokens,
                        pinned=meta.pinned,
                        file_bytes=meta.file_bytes,
                        payload_bytes=meta.payload_bytes,
                    )
                    self._snapshot_insert_unlocked(smeta)
                else:
                    self._index_insert_unlocked(meta)
            # Prune orphan segments whose parent segment is missing on disk
            self._prune_orphans_unlocked()
            # Enforce budget on startup
            self._evict_to_budget_unlocked(0, protected=frozenset())

    def _touch_access_unlocked(self, kind: str, key: str) -> None:
        self._access_clock += 1
        if kind == "seg":
            self._segment_access[key] = self._access_clock
            if key in self._index:
                self._index.move_to_end(key)
        else:
            self._snapshot_access[key] = self._access_clock
            if key in self._snapshots:
                self._snapshots.move_to_end(key)

    def _clear_entry_sessions_unlocked(self, eid: tuple[str, str]) -> None:
        self._reclaimable_entries.discard(eid)
        sids = self._entry_sessions.pop(eid, None)
        if sids:
            for sid in sids:
                sset = self._session_entries.get(sid)
                if sset is not None:
                    sset.discard(eid)
                    if not sset:
                        self._session_entries.pop(sid, None)

    def _bind_new_entry_sessions_unlocked(
        self,
        eid: tuple[str, str],
        *,
        session_id: str | None = None,
        sessions: Sequence[str] | set[str] | None = None,
    ) -> None:
        if session_id is None and not sessions:
            return
        sids: set[str] = set()
        if session_id is not None:
            sids.add(str(session_id))
        if sessions:
            for s in sessions:
                if s is not None:
                    sids.add(str(s))
        if not sids:
            return
        self._entry_sessions[eid] = sids
        self._reclaimable_entries.discard(eid)
        for sid in sids:
            self._session_entries.setdefault(sid, set()).add(eid)

    def _attach_existing_entry_sessions_unlocked(
        self,
        eid: tuple[str, str],
        *,
        session_id: str | None = None,
        sessions: Sequence[str] | set[str] | None = None,
    ) -> None:
        existing = self._entry_sessions.get(eid)
        if existing is None:
            return
        if session_id is None and not sessions:
            # Untagged touch upgrades entry to shared untagged ownership.
            self._clear_entry_sessions_unlocked(eid)
            return
        if session_id is not None:
            sid = str(session_id)
            existing.add(sid)
            self._session_entries.setdefault(sid, set()).add(eid)
        if sessions:
            for s in sessions:
                if s is not None:
                    sid = str(s)
                    existing.add(sid)
                    self._session_entries.setdefault(sid, set()).add(eid)
        if existing:
            self._reclaimable_entries.discard(eid)

    def _index_insert_unlocked(self, meta: DiskEntryMeta) -> None:
        old = self._index.pop(meta.chain_key, None)
        if old is not None:
            self._disk_bytes_held = max(0, self._disk_bytes_held - old.file_bytes)
            p_set = self._children.get(old.parent_chain_key)
            if p_set is not None:
                p_set.discard(old.chain_key)
        self._index[meta.chain_key] = meta
        self._disk_bytes_held += meta.file_bytes
        self._access_clock += 1
        self._segment_access[meta.chain_key] = self._access_clock
        if meta.parent_chain_key and meta.parent_chain_key != "root":
            self._children.setdefault(meta.parent_chain_key, set()).add(meta.chain_key)

    def _snapshot_insert_unlocked(self, meta: DiskSnapshotMeta) -> None:
        old = self._snapshots.pop(meta.chain_key, None)
        if old is not None:
            self._disk_bytes_held = max(0, self._disk_bytes_held - old.file_bytes)
        self._snapshots[meta.chain_key] = meta
        self._disk_bytes_held += meta.file_bytes
        self._access_clock += 1
        self._snapshot_access[meta.chain_key] = self._access_clock

    def _remove_snapshot_unlocked(self, key: str, *, unlink_file: bool, count_eviction: bool) -> bool:
        meta = self._snapshots.pop(key, None)
        self._snapshot_access.pop(key, None)
        self._clear_entry_sessions_unlocked(("snap", key))
        if meta is None:
            if unlink_file:
                _safe_unlink(self._snapshot_path(key))
            return False
        self._disk_bytes_held = max(0, self._disk_bytes_held - meta.file_bytes)
        if unlink_file:
            _safe_unlink(self._snapshot_path(key))
        if count_eviction:
            self.disk_evictions += 1
        return True

    def _remove_entry_unlocked(self, key: str, *, unlink_file: bool, count_eviction: bool) -> list[str]:
        """Remove `key` and cascade-remove any dependent child segments."""
        removed: list[str] = []
        stack = [key]
        while stack:
            cur = stack.pop()
            meta = self._index.pop(cur, None)
            self._segment_access.pop(cur, None)
            self._clear_entry_sessions_unlocked(("seg", cur))
            if meta is None:
                continue
            self._disk_bytes_held = max(0, self._disk_bytes_held - meta.file_bytes)
            p_set = self._children.get(meta.parent_chain_key)
            if p_set is not None:
                p_set.discard(cur)
                if not p_set:
                    self._children.pop(meta.parent_chain_key, None)
            kids = self._children.pop(cur, None)
            if kids:
                stack.extend(kids)
            if unlink_file:
                _safe_unlink(self._entry_path(cur))
            if count_eviction:
                self.disk_evictions += 1
            removed.append(cur)
        return removed

    def _prune_orphans_unlocked(self) -> None:
        # Iteratively unlink entries whose parent_chain_key != "root" and not in self._index
        changed = True
        while changed:
            changed = False
            for k, meta in list(self._index.items()):
                if meta.parent_chain_key != "root" and meta.parent_chain_key not in self._index:
                    self._remove_entry_unlocked(k, unlink_file=True, count_eviction=True)
                    changed = True

    def _evict_to_budget_unlocked(self, incoming_bytes: int, *, protected: frozenset[str]) -> bool:
        if incoming_bytes > self.disk_byte_budget:
            return False
        while self._disk_bytes_held + incoming_bytes > self.disk_byte_budget:
            # Priority 1 (Part C): Evict completed single-session reclaimable leaves/snapshots first.
            if self._reclaimable_entries:
                rec_victim: tuple[str, str] | None = None
                rec_clock = 0
                for eid in self._reclaimable_entries:
                    ekind, ekey = eid
                    if ekey in protected:
                        continue
                    if ekind == "snap":
                        if ekey not in self._snapshots:
                            continue
                        clk = self._snapshot_access.get(ekey, 0)
                    else:
                        if ekey not in self._index or self._children.get(ekey):
                            continue
                        clk = self._segment_access.get(ekey, 0)
                    if rec_victim is None or clk < rec_clock or (clk == rec_clock and eid < rec_victim):
                        rec_victim = eid
                        rec_clock = clk
                if rec_victim is not None:
                    ekind, ekey = rec_victim
                    if ekind == "snap":
                        self._remove_snapshot_unlocked(ekey, unlink_file=True, count_eviction=True)
                        self.disk_session_reclaimed += 1
                    else:
                        rem = self._remove_entry_unlocked(ekey, unlink_file=True, count_eviction=True)
                        self.disk_session_reclaimed += len(rem)
                    continue

            # Priority 2: Evict LRU leaf segment or snapshot-only entry (not in protected).
            if not self._snapshots:
                victim: str | None = None
                for k in self._index:
                    if k in protected:
                        continue
                    if not self._children.get(k):
                        victim = k
                        break
                if victim is None:
                    for k in self._index:
                        if k not in protected:
                            victim = k
                            break
                if victim is None:
                    return False
                self._remove_entry_unlocked(victim, unlink_file=True, count_eviction=True)
                continue

            best_kind: str | None = None
            best_key: str | None = None
            best_clock = 0
            for k in self._snapshots:
                if k in protected:
                    continue
                clk = self._snapshot_access.get(k, 0)
                if best_key is None or clk < best_clock or (clk == best_clock and k < best_key):
                    best_kind = "snap"
                    best_key = k
                    best_clock = clk
            for k in self._index:
                if k in protected or self._children.get(k):
                    continue
                clk = self._segment_access.get(k, 0)
                if best_key is None or clk < best_clock or (clk == best_clock and k < best_key):
                    best_kind = "seg"
                    best_key = k
                    best_clock = clk
            if best_key is None:
                for k in self._index:
                    if k not in protected:
                        best_kind = "seg"
                        best_key = k
                        break
            if best_key is None:
                return False
            if best_kind == "snap":
                self._remove_snapshot_unlocked(best_key, unlink_file=True, count_eviction=True)
            else:
                self._remove_entry_unlocked(best_key, unlink_file=True, count_eviction=True)
        return (self._disk_bytes_held + incoming_bytes) <= self.disk_byte_budget

    def _chain_ancestors_unlocked(self, key: str) -> frozenset[str]:
        out: set[str] = set()
        cur = key
        for _ in range(len(self._index) + 1):
            if not cur or cur == "root":
                break
            meta = self._index.get(cur)
            if meta is None:
                break
            out.add(cur)
            cur = meta.parent_chain_key
        return frozenset(out)

    # --- Public admission / pinning / inspection API ---

    def observe(self, first_chunk_key: str, *, count: int = 1) -> int:
        """Record `count` sightings for session `first_chunk_key` and return updated hit count."""
        step = max(1, int(count))
        with self._lock:
            cnt = self._sightings.get(first_chunk_key, 0) + step
            self._sightings[first_chunk_key] = cnt
            self._sightings.move_to_end(first_chunk_key)
            while len(self._sightings) > self.sighting_window:
                self._sightings.popitem(last=False)
            return cnt

    def sightings(self, first_chunk_key: str) -> int:
        with self._lock:
            return self._sightings.get(first_chunk_key, 0)

    def pin_session(self, first_chunk_key: str, *, pinned: bool = True) -> None:
        with self._lock:
            if pinned:
                self._pinned_sessions.add(first_chunk_key)
            else:
                self._pinned_sessions.discard(first_chunk_key)

    def is_pinned(self, first_chunk_key: str) -> bool:
        with self._lock:
            return self.pin_session_default or (first_chunk_key in self._pinned_sessions)

    def is_admitted(
        self,
        *,
        first_chunk_key: str,
        total_tokens: int,
        hits: int | None = None,
        pin_session: bool = False,
    ) -> bool:
        if self.disk_byte_budget <= 0:
            return False
        if int(total_tokens) < self.min_disk_tokens:
            return False
        if pin_session or self.is_pinned(first_chunk_key):
            return True
        eff_hits = self.sightings(first_chunk_key) if hits is None else int(hits)
        return eff_hits >= self.admission_min_hits

    def contains(self, chain_key: str) -> bool:
        with self._lock:
            return chain_key in self._index

    def peek(self, chain_key: str) -> DiskEntryMeta | None:
        with self._lock:
            return self._index.get(chain_key)

    def peek_snapshot(self, chain_key: str) -> DiskSnapshotMeta | None:
        with self._lock:
            return self._snapshots.get(chain_key)

    def has_snapshot(self, chain_key: str) -> bool:
        """Return True if `chain_key` has a snapshot-only `.pfxs` OR a full `.pfxd` with snapshot."""
        with self._lock:
            if chain_key in self._snapshots:
                return True
            meta = self._index.get(chain_key)
            return bool(meta is not None and meta.has_snapshot)

    def tag_session(self, chain_key: str, session_id: str) -> None:
        """Associate an active `session_id` with existing session-owned disk entry/snapshot at `chain_key`."""
        if not session_id:
            return
        with self._lock:
            if chain_key in self._index:
                self._attach_existing_entry_sessions_unlocked(("seg", chain_key), session_id=session_id)
            if chain_key in self._snapshots:
                self._attach_existing_entry_sessions_unlocked(("snap", chain_key), session_id=session_id)

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        """Mark single-session entries owned solely by `session_id` reclaimable without disturbing shared prefixes."""
        if not session_id:
            return 0
        sid = str(session_id)
        with self._lock:
            eids = self._session_entries.pop(sid, None)
            if not eids:
                return 0
            marked = 0
            newly_reclaimable: list[tuple[str, str]] = []
            for eid in list(eids):
                sids = self._entry_sessions.get(eid)
                if sids is None:
                    continue
                sids.discard(sid)
                if not sids:
                    self._reclaimable_entries.add(eid)
                    newly_reclaimable.append(eid)
                    marked += 1
            if not evict or not newly_reclaimable:
                return marked
            reclaimed = 0
            # Reclaim snapshot-only entries first, then peel reclaimable leaf segments upward.
            for ekind, ekey in newly_reclaimable:
                if ekind == "snap" and ("snap", ekey) in self._reclaimable_entries:
                    if self._remove_snapshot_unlocked(ekey, unlink_file=True, count_eviction=True):
                        self.disk_session_reclaimed += 1
                        reclaimed += 1
            changed = True
            while changed:
                changed = False
                for eid in list(self._reclaimable_entries):
                    ekind, ekey = eid
                    if ekind != "seg":
                        continue
                    if ekey in self._index and not self._children.get(ekey):
                        rem = self._remove_entry_unlocked(ekey, unlink_file=True, count_eviction=True)
                        self.disk_session_reclaimed += len(rem)
                        reclaimed += len(rem)
                        changed = True
            return reclaimed

    def is_chain_intact(self, chain_key: str) -> bool:
        """Return True iff `chain_key` and all its disk ancestors reach `root` contiguously."""
        with self._lock:
            cur = chain_key
            seen: set[str] = set()
            while cur and cur != "root":
                if cur in seen:
                    return False
                seen.add(cur)
                meta = self._index.get(cur)
                if meta is None:
                    return False
                if meta.parent_chain_key == "root":
                    return meta.start_depth == 1
                parent_meta = self._index.get(meta.parent_chain_key)
                if parent_meta is None or parent_meta.end_depth != meta.start_depth - 1:
                    return False
                cur = meta.parent_chain_key
            return False

    def collect_chain_keys(self, chain_key: str) -> list[DiskEntryMeta] | None:
        """Return ordered root-to-leaf list of `DiskEntryMeta` for `chain_key`, or `None` if incomplete."""
        with self._lock:
            chain: list[DiskEntryMeta] = []
            cur = chain_key
            seen: set[str] = set()
            while cur and cur != "root":
                if cur in seen:
                    return None
                seen.add(cur)
                meta = self._index.get(cur)
                if meta is None:
                    return None
                chain.append(meta)
                if meta.parent_chain_key == "root":
                    if meta.start_depth != 1:
                        return None
                    chain.reverse()
                    return chain
                parent_meta = self._index.get(meta.parent_chain_key)
                if parent_meta is None or parent_meta.end_depth != meta.start_depth - 1:
                    return None
                cur = meta.parent_chain_key
            return None

    # --- Core Spill (`put`) & Reload (`get`) ---

    def put(
        self,
        *,
        chain_key: str,
        parent_chain_key: str = "root",
        first_chunk_key: str | None = None,
        start_depth: int = 1,
        end_depth: int,
        chunk_tokens: int,
        tokens: Sequence[Sequence[int]],
        chunks: Sequence[Any],
        snapshot: Any = None,
        payload_bytes: int = 0,
        hits: int | None = None,
        pin_session: bool = False,
        session_id: str | None = None,
        sessions: Sequence[str] | set[str] | None = None,
    ) -> bool:
        """Atomically spill a prefix chain segment to SSD via 16 KiB-aligned `F_NOCACHE` `pwritev`."""
        ckey = _validate_key(chain_key)
        pkey = "root" if not parent_chain_key or parent_chain_key == "root" else _validate_key(parent_chain_key)
        fkey = ckey if first_chunk_key is None else _validate_key(first_chunk_key)
        s_depth = int(start_depth)
        e_depth = int(end_depth)
        ct = int(chunk_tokens)
        n_segs = e_depth - s_depth + 1
        if s_depth < 1 or e_depth < s_depth or ct <= 0:
            raise ValueError(f"Invalid segment range [{s_depth}..{e_depth}] chunk_tokens={ct}")
        if len(tokens) != n_segs or len(chunks) != n_segs:
            raise ValueError(f"Expected {n_segs} token/chunk entries, got {len(tokens)}/{len(chunks)}")

        total_tokens = e_depth * ct
        with self._lock:
            if ckey in self._index:
                self._touch_access_unlocked("seg", ckey)
                if session_id is not None or sessions or ("seg", ckey) in self._entry_sessions:
                    self._attach_existing_entry_sessions_unlocked(
                        ("seg", ckey), session_id=session_id, sessions=sessions
                    )
                return True
            if not self.is_admitted(
                first_chunk_key=fkey,
                total_tokens=total_tokens,
                hits=hits,
                pin_session=pin_session,
            ):
                self.disk_admission_rejects += 1
                return False
            if pkey != "root" and not self.is_chain_intact(pkey):
                self.disk_admission_rejects += 1
                return False

        # Pack token IDs as compact int32 matrix in the Chunks Section so Header JSON stays tiny (<=16 KiB).
        import numpy as np

        tok_arr = np.asarray(tokens, dtype=np.int32)
        if tok_arr.shape != (n_segs, ct):
            raise ValueError(f"Token matrix shape mismatch: {tok_arr.shape} vs {(n_segs, ct)}")

        chunks_enc = _SectionEncoder(
            bf16_codec=self.bf16_codec,
            loomkv_min_bytes=self.loomkv_min_bytes,
            snapshot_codec="none",
        )
        chunks_schema = chunks_enc.encode((tok_arr, tuple(chunks)))

        has_snap = snapshot is not None
        snap_enc = (
            _SectionEncoder(
                bf16_codec=self.bf16_codec,
                loomkv_min_bytes=self.loomkv_min_bytes,
                snapshot_codec=self.effective_snapshot_codec,
            )
            if has_snap
            else None
        )
        snap_schema = snap_enc.encode(snapshot) if snap_enc is not None else None

        # Batch-eval MLX views & optionally LoomKV-encode BF16 slabs before finalizing header JSON offsets/lengths.
        chunk_views = chunks_enc.prepare_views()
        snap_views = snap_enc.prepare_views() if snap_enc is not None else []
        views_released = False
        try:
            chunks_len = chunks_enc.cursor
            chunks_aligned = _align_up(chunks_len, PAGE_ALIGN)
            snap_len = snap_enc.cursor if snap_enc is not None else 0
            snap_aligned = _align_up(snap_len, PAGE_ALIGN) if has_snap else 0

            eff_pinned = bool(pin_session) or self.is_pinned(fkey)
            hdr_dict = {
                "chain_key": ckey,
                "parent_chain_key": pkey,
                "first_chunk_key": fkey,
                "start_depth": s_depth,
                "end_depth": e_depth,
                "chunk_tokens": ct,
                "total_tokens": total_tokens,
                "payload_bytes": int(payload_bytes),
                "chunks_schema": chunks_schema,
                "snapshot_schema": snap_schema,
            }
            if snap_enc is not None and snap_enc.rht128_encoded_any:
                hdr_dict["snapshot_codec"] = RHT128_STATETIER_BLOB_CODEC
                hdr_dict["rht128_fp16_passthrough_layers"] = sorted(snap_enc.rht128_fp16_passthrough_layers)
                hdr_dict["rht128_fp16_passthrough_mask"] = f"0x{snap_enc.rht128_fp16_passthrough_mask:x}"
            hdr_json_bytes = json.dumps(hdr_dict, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            hdr_aligned = _align_up(_PREAMBLE_SIZE + len(hdr_json_bytes), PAGE_ALIGN)
            chunks_off = hdr_aligned
            snap_off = (chunks_off + chunks_aligned) if has_snap else 0
            total_file_bytes = (snap_off + snap_aligned) if has_snap else (chunks_off + chunks_aligned)

            if total_file_bytes > self.disk_byte_budget:
                with self._lock:
                    self.disk_admission_rejects += 1
                return False

            with self._lock:
                self._tmp_seq += 1
                tmp_path = self.root_dir / f".tmp.{ckey}.{os.getpid()}.{threading.get_ident()}.{self._tmp_seq}"
            final_path = self._entry_path(ckey)

            stage = mmap.mmap(-1, max(self.io_chunk_bytes, hdr_aligned))
            try:
                fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                try:
                    _DEFAULT_IO_BACKEND.configure_write_fd(fd, total_file_bytes)
                    chunks_crc, w_chunks = _stream_write_section(
                        fd, chunks_off, chunks_len, chunk_views, stage, self.io_chunk_bytes
                    )
                    assert w_chunks == chunks_aligned
                    snap_crc = 0
                    if has_snap:
                        snap_crc, w_snap = _stream_write_section(
                            fd, snap_off, snap_len, snap_views, stage, self.io_chunk_bytes
                        )
                        assert w_snap == snap_aligned
                    views_released = True

                    flags = (_FLAG_HAS_SNAPSHOT if has_snap else 0) | (_FLAG_PINNED if eff_pinned else 0)
                    pre_no_crc = struct.pack(
                        "<8sIIIQQQQII",
                        MAGIC,
                        FORMAT_VERSION,
                        flags,
                        len(hdr_json_bytes),
                        chunks_off,
                        chunks_len,
                        snap_off,
                        snap_len,
                        chunks_crc,
                        snap_crc,
                    )
                    hdr_crc = zlib.crc32(pre_no_crc) & 0xFFFFFFFF
                    hdr_crc = zlib.crc32(hdr_json_bytes, hdr_crc) & 0xFFFFFFFF
                    preamble = pre_no_crc + struct.pack("<I", hdr_crc)
                    assert len(preamble) == _PREAMBLE_SIZE

                    stage_mv = memoryview(stage)
                    try:
                        stage_mv[:_PREAMBLE_SIZE] = preamble
                        end_j = _PREAMBLE_SIZE + len(hdr_json_bytes)
                        stage_mv[_PREAMBLE_SIZE:end_j] = hdr_json_bytes
                        if end_j < hdr_aligned:
                            stage_mv[end_j:hdr_aligned] = bytes(hdr_aligned - end_j)
                    finally:
                        stage_mv.release()
                    _DEFAULT_IO_BACKEND.write_aligned(fd, stage, hdr_aligned, 0)
                finally:
                    os.close(fd)

                with self._lock:
                    # Re-check parent chain integrity and budget right before atomic publish
                    if pkey != "root" and not self.is_chain_intact(pkey):
                        _safe_unlink(tmp_path)
                        self.disk_admission_rejects += 1
                        return False
                    protected = self._chain_ancestors_unlocked(pkey) | frozenset((ckey,))
                    if not self._evict_to_budget_unlocked(total_file_bytes, protected=protected):
                        _safe_unlink(tmp_path)
                        self.disk_admission_rejects += 1
                        return False
                    os.replace(str(tmp_path), str(final_path))
                    meta = DiskEntryMeta(
                        chain_key=ckey,
                        parent_chain_key=pkey,
                        first_chunk_key=fkey,
                        start_depth=s_depth,
                        end_depth=e_depth,
                        chunk_tokens=ct,
                        total_tokens=total_tokens,
                        has_snapshot=has_snap,
                        pinned=eff_pinned,
                        file_bytes=total_file_bytes,
                        payload_bytes=int(payload_bytes),
                    )
                    self._index_insert_unlocked(meta)
                    if session_id is not None or sessions:
                        self._bind_new_entry_sessions_unlocked(
                            ("seg", ckey), session_id=session_id, sessions=sessions
                        )
                    self.written_bytes += total_file_bytes
                    self.disk_writes += 1
                    enc_t = chunks_enc.loomkv_encoded_tensors + (snap_enc.loomkv_encoded_tensors if snap_enc else 0)
                    enc_raw = chunks_enc.loomkv_raw_bytes + (snap_enc.loomkv_raw_bytes if snap_enc else 0)
                    enc_comp = chunks_enc.loomkv_compressed_bytes + (
                        snap_enc.loomkv_compressed_bytes if snap_enc else 0
                    )
                    if enc_t > 0:
                        self.loomkv_encoded_tensors += enc_t
                        self.loomkv_raw_bytes += enc_raw
                        self.loomkv_compressed_bytes += enc_comp
                        self.loomkv_bytes_saved += max(0, enc_raw - enc_comp)
                    if snap_enc is not None and snap_enc.statetier_encoded_tensors > 0:
                        self.statetier_encoded_tensors += snap_enc.statetier_encoded_tensors
                        self.statetier_fp16_passthrough_tensors += snap_enc.statetier_fp16_passthrough_tensors
                        self.statetier_raw_bytes += snap_enc.statetier_raw_bytes
                        self.statetier_compressed_bytes += snap_enc.statetier_compressed_bytes
                        self.statetier_bytes_saved += max(
                            0, snap_enc.statetier_raw_bytes - snap_enc.statetier_compressed_bytes
                        )
                    return True
            except Exception:
                _safe_unlink(tmp_path)
                raise
            finally:
                stage.close()
        finally:
            if not views_released:
                _release_views(chunk_views)
                _release_views(snap_views)

    def put_snapshot(
        self,
        *,
        chain_key: str,
        first_chunk_key: str | None = None,
        depth: int,
        chunk_tokens: int,
        tokens: Sequence[int],
        snapshot: Any,
        payload_bytes: int = 0,
        total_tokens: int | None = None,
        hits: int | None = None,
        pin_session: bool = False,
        session_id: str | None = None,
        sessions: Sequence[str] | set[str] | None = None,
    ) -> bool:
        """Atomically write ONLY a node's recurrent snapshot section (`.pfxs`) via `F_NOCACHE` `pwritev`."""
        if snapshot is None:
            return False
        ckey = _validate_key(chain_key)
        fkey = ckey if first_chunk_key is None else _validate_key(first_chunk_key)
        d = int(depth)
        ct = int(chunk_tokens)
        if d < 1 or ct <= 0:
            raise ValueError(f"Invalid snapshot depth={d} chunk_tokens={ct}")
        tok_list = [int(t) for t in tokens]
        if len(tok_list) != ct:
            raise ValueError(f"Expected {ct} tokens for snapshot node, got {len(tok_list)}")

        eff_tokens = max(d * ct, int(total_tokens or 0))
        with self._lock:
            if ckey in self._snapshots:
                self._touch_access_unlocked("snap", ckey)
                if session_id is not None or sessions or ("snap", ckey) in self._entry_sessions:
                    self._attach_existing_entry_sessions_unlocked(
                        ("snap", ckey), session_id=session_id, sessions=sessions
                    )
                return True
            if not self.is_admitted(
                first_chunk_key=fkey,
                total_tokens=eff_tokens,
                hits=hits,
                pin_session=pin_session,
            ):
                self.disk_admission_rejects += 1
                return False

        snap_enc = _SectionEncoder(
            bf16_codec=self.bf16_codec,
            loomkv_min_bytes=self.loomkv_min_bytes,
            snapshot_codec=self.effective_snapshot_codec,
        )
        snap_schema = snap_enc.encode(snapshot)
        snap_views = snap_enc.prepare_views()
        views_released = False
        try:
            snap_len = snap_enc.cursor
            snap_aligned = _align_up(snap_len, PAGE_ALIGN)

            eff_pinned = bool(pin_session) or self.is_pinned(fkey)
            hdr_dict = {
                "snapshot_only": True,
                "chain_key": ckey,
                "parent_chain_key": "root",
                "first_chunk_key": fkey,
                "start_depth": d,
                "end_depth": d,
                "chunk_tokens": ct,
                "total_tokens": d * ct,
                "payload_bytes": int(payload_bytes),
                "tokens": tok_list,
                "chunks_schema": None,
                "snapshot_schema": snap_schema,
            }
            if snap_enc.rht128_encoded_any:
                hdr_dict["snapshot_codec"] = RHT128_STATETIER_BLOB_CODEC
                hdr_dict["rht128_fp16_passthrough_layers"] = sorted(snap_enc.rht128_fp16_passthrough_layers)
                hdr_dict["rht128_fp16_passthrough_mask"] = f"0x{snap_enc.rht128_fp16_passthrough_mask:x}"
            hdr_json_bytes = json.dumps(hdr_dict, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            hdr_aligned = _align_up(_PREAMBLE_SIZE + len(hdr_json_bytes), PAGE_ALIGN)
            chunks_off = hdr_aligned
            chunks_len = 0
            snap_off = hdr_aligned
            total_file_bytes = snap_off + snap_aligned

            if total_file_bytes > self.disk_byte_budget:
                with self._lock:
                    self.disk_admission_rejects += 1
                return False

            with self._lock:
                self._tmp_seq += 1
                tmp_path = self.root_dir / f".tmp.snap.{ckey}.{os.getpid()}.{threading.get_ident()}.{self._tmp_seq}"
            final_path = self._snapshot_path(ckey)

            stage = mmap.mmap(-1, max(self.io_chunk_bytes, hdr_aligned))
            try:
                fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                try:
                    _DEFAULT_IO_BACKEND.configure_write_fd(fd, total_file_bytes)
                    snap_crc, w_snap = _stream_write_section(
                        fd, snap_off, snap_len, snap_views, stage, self.io_chunk_bytes
                    )
                    assert w_snap == snap_aligned
                    views_released = True

                    flags = _FLAG_HAS_SNAPSHOT | _FLAG_SNAPSHOT_ONLY | (_FLAG_PINNED if eff_pinned else 0)
                    pre_no_crc = struct.pack(
                        "<8sIIIQQQQII",
                        MAGIC,
                        FORMAT_VERSION,
                        flags,
                        len(hdr_json_bytes),
                        chunks_off,
                        chunks_len,
                        snap_off,
                        snap_len,
                        0,
                        snap_crc,
                    )
                    hdr_crc = zlib.crc32(pre_no_crc) & 0xFFFFFFFF
                    hdr_crc = zlib.crc32(hdr_json_bytes, hdr_crc) & 0xFFFFFFFF
                    preamble = pre_no_crc + struct.pack("<I", hdr_crc)
                    assert len(preamble) == _PREAMBLE_SIZE

                    stage_mv = memoryview(stage)
                    try:
                        stage_mv[:_PREAMBLE_SIZE] = preamble
                        end_j = _PREAMBLE_SIZE + len(hdr_json_bytes)
                        stage_mv[_PREAMBLE_SIZE:end_j] = hdr_json_bytes
                        if end_j < hdr_aligned:
                            stage_mv[end_j:hdr_aligned] = bytes(hdr_aligned - end_j)
                    finally:
                        stage_mv.release()
                    _DEFAULT_IO_BACKEND.write_aligned(fd, stage, hdr_aligned, 0)
                finally:
                    os.close(fd)

                with self._lock:
                    protected = frozenset((ckey,))
                    if not self._evict_to_budget_unlocked(total_file_bytes, protected=protected):
                        _safe_unlink(tmp_path)
                        self.disk_admission_rejects += 1
                        return False
                    os.replace(str(tmp_path), str(final_path))
                    smeta = DiskSnapshotMeta(
                        chain_key=ckey,
                        first_chunk_key=fkey,
                        depth=d,
                        chunk_tokens=ct,
                        total_tokens=d * ct,
                        pinned=eff_pinned,
                        file_bytes=total_file_bytes,
                        payload_bytes=int(payload_bytes),
                    )
                    self._snapshot_insert_unlocked(smeta)
                    if session_id is not None or sessions:
                        self._bind_new_entry_sessions_unlocked(
                            ("snap", ckey), session_id=session_id, sessions=sessions
                        )
                    self.written_bytes += total_file_bytes
                    self.disk_writes += 1
                    if snap_enc.loomkv_encoded_tensors > 0:
                        self.loomkv_encoded_tensors += snap_enc.loomkv_encoded_tensors
                        self.loomkv_raw_bytes += snap_enc.loomkv_raw_bytes
                        self.loomkv_compressed_bytes += snap_enc.loomkv_compressed_bytes
                        self.loomkv_bytes_saved += max(0, snap_enc.loomkv_raw_bytes - snap_enc.loomkv_compressed_bytes)
                    if snap_enc.statetier_encoded_tensors > 0:
                        self.statetier_encoded_tensors += snap_enc.statetier_encoded_tensors
                        self.statetier_fp16_passthrough_tensors += snap_enc.statetier_fp16_passthrough_tensors
                        self.statetier_raw_bytes += snap_enc.statetier_raw_bytes
                        self.statetier_compressed_bytes += snap_enc.statetier_compressed_bytes
                        self.statetier_bytes_saved += max(
                            0, snap_enc.statetier_raw_bytes - snap_enc.statetier_compressed_bytes
                        )
                    return True
            except Exception:
                _safe_unlink(tmp_path)
                raise
            finally:
                stage.close()
        finally:
            if not views_released:
                _release_views(snap_views)

    def get_snapshot(
        self,
        chain_key: str,
        *,
        expected_depth: int | None = None,
        expected_tokens: Sequence[int] | None = None,
    ) -> Any | None:
        """O(1) single-snapshot `F_NOCACHE` reload reading ONLY the snapshot section (zero chunk I/O)."""
        try:
            ckey = _validate_key(chain_key)
        except ValueError:
            with self._lock:
                self.disk_misses += 1
            return None

        with self._lock:
            is_snap_file = ckey in self._snapshots
            seg_has_snap = (ckey in self._index) and self._index[ckey].has_snapshot

        if is_snap_file:
            path = self._snapshot_path(ckey)
            kind = "snap"
        elif seg_has_snap:
            path = self._entry_path(ckey)
            kind = "seg"
        else:
            # Check disk directly in case a `.pfxs` exists externally
            cand = self._snapshot_path(ckey)
            if cand.is_file():
                path = cand
                kind = "snap"
            else:
                with self._lock:
                    self.disk_misses += 1
                return None

        if not path.is_file():
            with self._lock:
                if kind == "snap":
                    self._remove_snapshot_unlocked(ckey, unlink_file=False, count_eviction=False)
                else:
                    self._remove_entry_unlocked(ckey, unlink_file=False, count_eviction=False)
                self.disk_misses += 1
            return None

        stage = mmap.mmap(-1, self.io_chunk_bytes)
        mx_out: list[Any] = []
        fd = -1
        try:
            fd = os.open(str(path), os.O_RDONLY)
            _DEFAULT_IO_BACKEND.configure_read_fd(fd)
            meta, hdr, (chunks_off, _chunks_len, snap_off, snap_len, _chunks_crc, snap_crc) = (
                self._read_header_from_fd(fd, path)
            )
            if not meta.has_snapshot:
                raise ValueError("Entry does not contain a snapshot section")
            if expected_depth is not None and meta.end_depth != int(expected_depth):
                raise ValueError(f"Snapshot depth mismatch: {meta.end_depth} != {expected_depth}")
            if kind == "snap" and expected_tokens is not None:
                hdr_toks = hdr.get("tokens")
                if not isinstance(hdr_toks, list) or len(hdr_toks) != len(expected_tokens):
                    raise ValueError("Snapshot token length mismatch")
                if tuple(int(t) for t in hdr_toks) != tuple(int(t) for t in expected_tokens):
                    raise ValueError("Snapshot token content mismatch")

            bytes_read = chunks_off  # aligned header bytes already read
            dec_stats: dict[str, int] = {"tensors": 0}
            snap_blobs, r_snap = _stream_read_section(
                fd,
                snap_off,
                snap_len,
                snap_crc,
                hdr["snapshot_schema"],
                stage,
                self.io_chunk_bytes,
                mx_out,
                dec_stats,
            )
            bytes_read += r_snap
            snap_obj = _reconstruct_from_schema(hdr["snapshot_schema"], snap_blobs, [0])
            if mx_out:
                import mlx.core as mx

                mx.eval(*mx_out)  # guard: allow-eval
        except Exception:
            if fd >= 0:
                os.close(fd)
                fd = -1
            _safe_unlink(path)
            with self._lock:
                if kind == "snap":
                    self._remove_snapshot_unlocked(ckey, unlink_file=False, count_eviction=False)
                else:
                    self._remove_entry_unlocked(ckey, unlink_file=False, count_eviction=False)
                self.disk_corruptions += 1
                self.disk_misses += 1
            return None
        finally:
            if fd >= 0:
                os.close(fd)
            stage.close()

        with self._lock:
            self._touch_access_unlocked(kind, ckey)
            self.read_bytes += bytes_read
            self.disk_hits += 1
            self.loomkv_decoded_tensors += dec_stats.get("tensors", 0)
            self.statetier_decoded_tensors += dec_stats.get("statetier_tensors", 0)
            self.statetier_fp16_passthrough_decoded_tensors += dec_stats.get(
                "statetier_fp16_passthrough_tensors", 0
            )
        return snap_obj

    def get(
        self,
        chain_key: str,
        *,
        load_snapshot: bool = True,
        verify_snapshot_crc: bool = False,
    ) -> DiskLoadedSegment | None:
        """Reload one segment with `F_NOCACHE` 16 KiB-aligned `preadv` + fail-closed CRC32 verification."""
        try:
            ckey = _validate_key(chain_key)
        except ValueError:
            with self._lock:
                self.disk_misses += 1
            return None

        path = self._entry_path(ckey)
        if not path.is_file():
            with self._lock:
                self._remove_entry_unlocked(ckey, unlink_file=False, count_eviction=False)
                self.disk_misses += 1
            return None

        stage = mmap.mmap(-1, self.io_chunk_bytes)
        mx_out: list[Any] = []
        fd = -1
        try:
            fd = os.open(str(path), os.O_RDONLY)
            _DEFAULT_IO_BACKEND.configure_read_fd(fd)
            meta, hdr, (chunks_off, chunks_len, snap_off, snap_len, chunks_crc, snap_crc) = self._read_header_from_fd(
                fd, path
            )
            bytes_read = chunks_off  # header aligned bytes already read
            dec_stats: dict[str, int] = {"tensors": 0}
            chunk_blobs, r_chunks = _stream_read_section(
                fd,
                chunks_off,
                chunks_len,
                chunks_crc,
                hdr["chunks_schema"],
                stage,
                self.io_chunk_bytes,
                mx_out,
                dec_stats,
            )
            bytes_read += r_chunks

            snap_obj: Any = None
            if meta.has_snapshot and (load_snapshot or verify_snapshot_crc):
                snap_blobs, r_snap = _stream_read_section(
                    fd,
                    snap_off,
                    snap_len,
                    snap_crc,
                    hdr["snapshot_schema"],
                    stage,
                    self.io_chunk_bytes,
                    mx_out,
                    dec_stats,
                )
                bytes_read += r_snap
                if load_snapshot:
                    snap_obj = _reconstruct_from_schema(hdr["snapshot_schema"], snap_blobs, [0])

            tok_and_chunks = _reconstruct_from_schema(hdr["chunks_schema"], chunk_blobs, [0])
            if not (isinstance(tok_and_chunks, tuple) and len(tok_and_chunks) == 2):
                raise ValueError("Corrupt chunks payload container")
            tok_arr, chunks_tup = tok_and_chunks
            if not isinstance(chunks_tup, tuple):
                raise ValueError("Corrupt chunks tuple")
            n_segs = meta.end_depth - meta.start_depth + 1
            if getattr(tok_arr, "shape", None) != (n_segs, meta.chunk_tokens) or len(chunks_tup) != n_segs:
                raise ValueError("Decoded token/chunk count mismatch")

            if mx_out:
                import mlx.core as mx

                mx.eval(*mx_out)  # guard: allow-eval

            tokens_tup = tuple(tuple(int(t) for t in row) for row in tok_arr.tolist())
        except Exception:
            if fd >= 0:
                os.close(fd)
                fd = -1
            _safe_unlink(path)
            with self._lock:
                self._remove_entry_unlocked(ckey, unlink_file=False, count_eviction=False)
                self.disk_corruptions += 1
                self.disk_misses += 1
            return None
        finally:
            if fd >= 0:
                os.close(fd)
            stage.close()

        with self._lock:
            if ckey in self._index:
                self._touch_access_unlocked("seg", ckey)
            self.read_bytes += bytes_read
            self.disk_hits += 1
            self.loomkv_decoded_tensors += dec_stats.get("tensors", 0)
            self.statetier_decoded_tensors += dec_stats.get("statetier_tensors", 0)
            self.statetier_fp16_passthrough_decoded_tensors += dec_stats.get(
                "statetier_fp16_passthrough_tensors", 0
            )
        return DiskLoadedSegment(meta=meta, tokens=tokens_tup, chunks=chunks_tup, snapshot=snap_obj)

    def delete(self, chain_key: str) -> int:
        """Delete `chain_key` (dependent child segments and any snapshot-only file) from disk; return count removed."""
        with self._lock:
            removed = self._remove_entry_unlocked(chain_key, unlink_file=True, count_eviction=False)
            snap_rem = 1 if self._remove_snapshot_unlocked(chain_key, unlink_file=True, count_eviction=False) else 0
            return len(removed) + snap_rem

    def clear(self) -> int:
        """Unlink all `.pfxd` and `.pfxs` spill files in this store; return freed disk bytes."""
        with self._lock:
            freed = self._disk_bytes_held
            for k in list(self._index.keys()):
                _safe_unlink(self._entry_path(k))
            for k in list(self._snapshots.keys()):
                _safe_unlink(self._snapshot_path(k))
            self._index.clear()
            self._children.clear()
            self._snapshots.clear()
            self._segment_access.clear()
            self._snapshot_access.clear()
            self._entry_sessions.clear()
            self._session_entries.clear()
            self._reclaimable_entries.clear()
            self._disk_bytes_held = 0
            return freed

    @property
    def disk_bytes_held(self) -> int:
        with self._lock:
            return self._disk_bytes_held

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._index) + len(self._snapshots)

    @property
    def snapshot_entry_count(self) -> int:
        with self._lock:
            return len(self._snapshots)

    def stats(self) -> dict[str, int | float | bool | str]:
        with self._lock:
            rec_bytes = 0
            if self._reclaimable_entries:
                for ekind, ekey in self._reclaimable_entries:
                    if ekind == "snap":
                        sm = self._snapshots.get(ekey)
                        if sm is not None:
                            rec_bytes += sm.file_bytes
                    else:
                        em = self._index.get(ekey)
                        if em is not None:
                            rec_bytes += em.file_bytes
            return {
                "root_dir": str(self.root_dir),
                "disk_entries": len(self._index) + len(self._snapshots),
                "disk_segment_entries": len(self._index),
                "disk_snapshot_entries": len(self._snapshots),
                "disk_bytes_held": self._disk_bytes_held,
                "disk_byte_budget": self.disk_byte_budget,
                "min_disk_tokens": self.min_disk_tokens,
                "admission_min_hits": self.admission_min_hits,
                "pin_session": self.pin_session_default,
                "written_bytes": self.written_bytes,
                "read_bytes": self.read_bytes,
                "disk_hits": self.disk_hits,
                "disk_misses": self.disk_misses,
                "disk_evictions": self.disk_evictions,
                "disk_corruptions": self.disk_corruptions,
                "disk_writes": self.disk_writes,
                "disk_admission_rejects": self.disk_admission_rejects,
                "disk_reclaimable_entries": len(self._reclaimable_entries),
                "disk_reclaimable_bytes": rec_bytes,
                "disk_session_reclaimed": self.disk_session_reclaimed,
                "bf16_codec": self.bf16_codec,
                "loomkv_min_bytes": self.loomkv_min_bytes,
                "loomkv_encoded_tensors": self.loomkv_encoded_tensors,
                "loomkv_decoded_tensors": self.loomkv_decoded_tensors,
                "loomkv_raw_bytes": self.loomkv_raw_bytes,
                "loomkv_compressed_bytes": self.loomkv_compressed_bytes,
                "loomkv_bytes_saved": self.loomkv_bytes_saved,
                "snapshot_codec": self.snapshot_codec,
                "effective_snapshot_codec": self.effective_snapshot_codec,
                "statetier_encoded_tensors": self.statetier_encoded_tensors,
                "statetier_decoded_tensors": self.statetier_decoded_tensors,
                "statetier_fp16_passthrough_tensors": self.statetier_fp16_passthrough_tensors,
                "statetier_fp16_passthrough_decoded_tensors": self.statetier_fp16_passthrough_decoded_tensors,
                "statetier_raw_bytes": self.statetier_raw_bytes,
                "statetier_compressed_bytes": self.statetier_compressed_bytes,
                "statetier_bytes_saved": self.statetier_bytes_saved,
            }


__all__ = [
    "BLOB_ALIGN",
    "DEFAULT_BF16_CODEC",
    "DEFAULT_DISK_ADMISSION_MIN_HITS",
    "DEFAULT_DISK_BYTE_BUDGET",
    "DEFAULT_IO_CHUNK_BYTES",
    "DEFAULT_LOOMKV_MIN_BYTES",
    "DEFAULT_MIN_DISK_TOKENS",
    "DEFAULT_SNAPSHOT_CODEC",
    "FILE_EXT",
    "FORMAT_VERSION",
    "LOOMKV_BLOB_CODEC",
    "MAGIC",
    "MIN_ALLOWED_ADMISSION_HITS",
    "MIN_ALLOWED_DISK_TOKENS",
    "PAGE_ALIGN",
    "RHT128_MIN_KEY_DIM",
    "RHT128_MIN_SNR_DB",
    "RHT128_STATETIER_BLOB_CODEC",
    "SNAPSHOT_EXT",
    "STATETIER_BLOB_CODEC",
    "STATETIER_MIN_MATRIX_DIM",
    "STATETIER_VALUE_AXIS",
    "VALID_BF16_CODECS",
    "VALID_SNAPSHOT_CODECS",
    "DiskEntryMeta",
    "DiskLoadedSegment",
    "DiskSnapshotMeta",
    "PrefixDiskStore",
    "register_snapshot_dataclass",
    "resolve_snapshot_codec",
]
