"""Pure Python + NumPy Zero-QAT checkpoint packager and multimodal tower stripper.

Zero GPU / Metal / MLX runtime calls: operates directly on raw `safetensors`
8-byte uint64 header lengths, JSON indices, and contiguous tensor byte buffers.

Supports:
  1. Multimodal tower stripping (`vision_tower`, `audio_tower`, `embed_vision`,
     `embed_audio`, `multi_modal_projector`, etc.) with exact byte accounting
     and updated `model.safetensors.index.json`.
  2. Zero-QAT Mixed-Precision Packing (`M4_PRO_MAX_HW_LESSONS_LEARNED.md#L125-L127`):
     - Non-MLP 2D matrices & embeddings -> MLX `uint32` `8-bit g64 affine`
       (`weight` `U32 [out, in//4]`, `scales` `BF16 [out, in//64]`, `biases` `BF16 [out, in//64]`)
     - MLP projections (`.mlp.{gate,up,down}_proj`) -> unquantized `BF16`
     - 1D norms & `layer_scalar` -> unquantized `BF16`
  3. Optional `vocab_out=150,786` output-row remapping via `VocabRemapper` (`kept_old_ids` / `old_ids`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid
import warnings

import numpy as np

from fast_shared.bench import (
    InsufficientUmaHeadroomError,
    optional_locked_swap_window,
)
from fast_shared.moe_router_preprocess import (
    center_softmax_moe_router_weights,
    is_moe_router_weight_key,
    resolve_router_activation,
)

DEFAULT_GROUP_SIZE = 64
DEFAULT_BITS = 8
DEFAULT_KEPT_VOCAB_SIZE = 150786
DEFAULT_MAX_SHARD_BYTES = 4 * 1024 * 1024 * 1024
FP16_SCALE_MAX_ABS = 32768.0
DEFAULT_GPTQ_DAMP_RATIO = 0.20  # synced with fast_shared.gptq_mlx_packer.DEFAULT_GPTQ_DAMP_RATIO (fs-s7j4)
_FLOAT_SAFETENSORS_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_BF16_ONE_U16 = np.uint16(0x3F80)
_BF16_MIN_POS_NORMAL_U16 = np.uint16(0x0080)

MULTIMODAL_PREFIXES: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "mm_projector",
    "vision_model",
    "audio_model",
    "vision_proj",
    "audio_proj",
)

_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

_SIMPLE_NP_DTYPES: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}


@dataclass
class RawTensor:
    """In-memory raw tensor holding exact wire dtype (`BF16` stored as `<u2` bit-patterns)."""

    dtype: str
    shape: tuple[int, ...]
    array: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(math.prod(self.shape)) * _DTYPE_ITEMSIZE[self.dtype]

    def to_float32(self) -> np.ndarray:
        if self.dtype == "BF16":
            return bf16_u16_to_f32(self.array).reshape(self.shape)
        if self.dtype in ("F16", "F32", "F64"):
            return np.asarray(self.array, dtype=np.float32).reshape(self.shape)
        raise TypeError(
            f"Refusing implicit cast from non-float dtype {self.dtype!r} to float32 "
            "(packed/quantized integer tensors must not be decoded via to_float32)."
        )

    def to_bf16_u16(self) -> np.ndarray:
        if self.dtype == "BF16":
            return np.ascontiguousarray(self.array, dtype=np.dtype("<u2")).reshape(self.shape)
        return f32_to_bf16_u16(self.to_float32()).reshape(self.shape)

    def to_bytes(self) -> bytes:
        arr = np.ascontiguousarray(self.array)
        if self.dtype == "BF16":
            arr = arr.astype(np.dtype("<u2"), copy=False)
        elif self.dtype in _SIMPLE_NP_DTYPES:
            arr = arr.astype(_SIMPLE_NP_DTYPES[self.dtype], copy=False)
        return arr.tobytes(order="C")


@dataclass
class StripReport:
    bytes_before: int
    bytes_after: int
    bytes_removed: int
    removed_keys: list[str] = field(default_factory=list)
    kept_keys: list[str] = field(default_factory=list)
    bytes_by_prefix: dict[str, int] = field(default_factory=dict)

    @property
    def gib_removed(self) -> float:
        return self.bytes_removed / float(1024**3)


@dataclass
class PackReport:
    strip_report: StripReport
    quantized_modules: list[str] = field(default_factory=list)
    bf16_mlp_keys: list[str] = field(default_factory=list)
    unquantized_other_keys: list[str] = field(default_factory=list)
    remapped_vocab_keys: list[str] = field(default_factory=list)
    vocab_out_size: int | None = None
    output_shards: list[str] = field(default_factory=list)
    output_total_bytes: int = 0
    provenance_path: str | None = None
    quant_mode: str = "8bit_bf16_mlp"
    module_quant_meta: dict[str, dict[str, int]] = field(default_factory=dict)
    ple_sidecar_path: str | None = None
    ple_tiered_meta: dict[str, Any] | None = None
    router_centering_receipts: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock_telemetry: dict[str, Any] | None = None


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even `float32 -> uint16` BF16 bit-patterns."""
    arr = np.ascontiguousarray(f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def array_to_raw_tensor(arr: np.ndarray, dtype: str) -> RawTensor:
    if dtype == "BF16":
        if arr.dtype == np.uint16:
            u16 = np.ascontiguousarray(arr, dtype=np.dtype("<u2"))
        else:
            u16 = f32_to_bf16_u16(arr.astype(np.float32)).astype(np.dtype("<u2"), copy=False)
        return RawTensor(dtype="BF16", shape=tuple(int(d) for d in arr.shape), array=u16)
    if dtype not in _SIMPLE_NP_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}")
    casted = np.ascontiguousarray(arr, dtype=_SIMPLE_NP_DTYPES[dtype])
    return RawTensor(dtype=dtype, shape=tuple(int(d) for d in casted.shape), array=casted)


# ---------------------------------------------------------------------------
# Key classification helpers
# ---------------------------------------------------------------------------

def _strip_model_prefix(key: str) -> str:
    if key.startswith("model."):
        return key[len("model.") :]
    return key


def is_multimodal_key(key: str, prefixes: Sequence[str] = MULTIMODAL_PREFIXES) -> str | None:
    """Return matching multimodal tower prefix if `key` belongs to unused vision/audio towers."""
    stripped = _strip_model_prefix(key)
    head = stripped.split(".", 1)[0]
    for p in prefixes:
        if head == p or stripped.startswith(f"{p}."):
            return p
    return None


def is_mlp_weight_key(key: str) -> bool:
    return key.endswith(
        (
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
            ".mlp.gate_up_proj.weight",
        )
    )


def is_input_embedding_key(key: str) -> bool:
    return key.endswith(
        (
            ".embed_tokens.weight",
            ".embed_tokens_per_layer.weight",
            "embed_tokens.weight",
            "embed_tokens_per_layer.weight",
        )
    )


def is_lm_head_key(key: str) -> bool:
    return key == "lm_head.weight" or key.endswith(".lm_head.weight")


def is_embed_tokens_key(key: str) -> bool:
    """Return True for main `embed_tokens.weight` (excluding `embed_tokens_per_layer.weight`)."""
    return key == "embed_tokens.weight" or key.endswith(".embed_tokens.weight")


def is_sensitive_vocab_weight_key(key: str) -> bool:
    """Return True for main `embed_tokens.weight` or `lm_head.weight` (`>= 8-bit` precision floor)."""
    return is_embed_tokens_key(key) or is_lm_head_key(key)


def is_moe_router_key(key: str) -> bool:
    """Return True for MoE router projection weights (`>= BF16`, never quantized by default)."""
    return is_moe_router_weight_key(key)


def _resolve_packager_router_activation(
    key: str,
    *,
    router_activation: str | None,
    model_config: Mapping[str, Any] | None,
) -> str | None:
    """Resolve verified router activation, failing closed on unknown configs or ambiguous keys."""
    fallback: str | None = None
    if model_config is None and router_activation is None:
        if key in ("router.proj.weight", "mlp.router.weight") or key.endswith(
            (".router.proj.weight", ".mlp.router.weight")
        ):
            fallback = "topk_softmax"
    return resolve_router_activation(
        model_config,
        explicit_activation=router_activation,
        default=fallback,
    )


def _prepare_quantized_router_f32(
    key: str,
    tensor: RawTensor,
    *,
    bits: int,
    center_quantized_router: bool,
    router_activation: str | None,
    model_config: Mapping[str, Any] | None,
    min_router_common_mode_energy_frac: float | None,
    router_centering_receipts: dict[str, dict[str, Any]] | None,
) -> np.ndarray:
    """Return FP32 weight for quantization, applying S2 row-centering on eligible MoE routers."""
    w_f32 = tensor.to_float32()
    if not (center_quantized_router and is_moe_router_key(key)):
        return w_f32
    eff_act = _resolve_packager_router_activation(
        key,
        router_activation=router_activation,
        model_config=model_config,
    )
    res = center_softmax_moe_router_weights(
        w_f32,
        router_activation=eff_act,
        target_path="quantized",
        tensor_key=key,
        model_config=model_config,
        min_common_mode_energy_frac=min_router_common_mode_energy_frac,
        bits=int(bits),
    )
    if router_centering_receipts is not None:
        router_centering_receipts[key] = res.to_receipt_dict()
    return res.weight.astype(np.float32, copy=False)


def is_vocab_table_key(key: str) -> bool:
    return is_input_embedding_key(key) or is_lm_head_key(key)


def is_ple_table_key(key: str) -> bool:
    return key.endswith((".embed_tokens_per_layer.weight", "embed_tokens_per_layer.weight"))


def is_ple_gate_or_proj_key(key: str) -> bool:
    return key.endswith(
        (
            ".per_layer_input_gate.weight",
            ".per_layer_projection.weight",
            "per_layer_input_gate.weight",
            "per_layer_projection.weight",
        )
    )


def _list_shard_names(model_dir: Path) -> list[str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        # Preserve index encounter order (deduped) so streaming writes shards predictably
        seen: dict[str, None] = {}
        for sname in idx["weight_map"].values():
            seen.setdefault(str(sname), None)
        shard_names = list(seen.keys())
    else:
        shard_names = [p.name for p in sorted(model_dir.glob("model*.safetensors"))]
        if not shard_names:
            shard_names = [p.name for p in sorted(model_dir.glob("*.safetensors"))]
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return shard_names


# ---------------------------------------------------------------------------
# Pure Python + NumPy Raw Safetensors I/O
# ---------------------------------------------------------------------------

def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read `<Q` 8-byte header length + JSON index from a `.safetensors` file."""
    p = Path(path)
    with p.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fp.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {p}")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
    return hdr, 8 + int(hdr_len)


def inspect_safetensors_headers(model_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Inspect all tensor metadata (`dtype`, `shape`, `nbytes`, `shard`) without loading payloads."""
    mdir = Path(model_dir)
    index_path = mdir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        shard_names = [p.name for p in sorted(mdir.glob("*.safetensors"))]
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors files found in {mdir}")

    out: dict[str, dict[str, Any]] = {}
    for sname in shard_names:
        hdr, _ = read_safetensors_header(mdir / sname)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b0, b1 = v["data_offsets"]
            out[k] = {
                "dtype": v["dtype"],
                "shape": list(v["shape"]),
                "nbytes": int(b1 - b0),
                "shard": sname,
            }
    return out


def load_safetensors_file(path: str | Path) -> tuple[dict[str, RawTensor], dict[str, str]]:
    p = Path(path)
    hdr, base = read_safetensors_header(p)
    meta = dict(hdr.get("__metadata__") or {})  # mx.save_safetensors writes `"__metadata__": null`
    tensors: dict[str, RawTensor] = {}
    with p.open("rb") as fp:
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            dt = str(info["dtype"])
            shape = tuple(int(d) for d in info["shape"])
            b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            expected_bytes = int(math.prod(shape)) * _DTYPE_ITEMSIZE[dt]
            if (b1 - b0) != expected_bytes:
                raise ValueError(
                    f"Tensor {k!r} byte length mismatch in {p}: got {b1 - b0}, expected {expected_bytes}"
                )
            fp.seek(base + b0)
            buf = fp.read(b1 - b0)
            if len(buf) != b1 - b0:
                raise ValueError(f"Truncated payload for {k!r} in {p}")
            if dt == "BF16":
                arr = np.frombuffer(buf, dtype=np.dtype("<u2")).reshape(shape).copy()
            elif dt in _SIMPLE_NP_DTYPES:
                arr = np.frombuffer(buf, dtype=_SIMPLE_NP_DTYPES[dt]).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r}")
            tensors[k] = RawTensor(dtype=dt, shape=shape, array=arr)
    return tensors, meta


def write_safetensors_file(
    path: str | Path,
    tensors: dict[str, RawTensor],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a single `.safetensors` file with 8-byte `<Q` header length + JSON + tensor bytes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_chunks: list[bytes] = []
    offset = 0
    for k in sorted(tensors.keys()):
        t = tensors[k]
        raw = t.to_bytes()
        n = len(raw)
        header[k] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + n],
        }
        payload_chunks.append(raw)
        offset += n

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes = hdr_bytes + (b" " * pad)

    with p.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for chunk in payload_chunks:
            fp.write(chunk)
    return offset


def load_safetensors_dir(model_dir: str | Path) -> tuple[dict[str, RawTensor], dict[str, str], dict[str, Any] | None]:
    mdir = Path(model_dir)
    index_path = mdir / "model.safetensors.index.json"
    idx_data: dict[str, Any] | None = None
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data["weight_map"].values()))
    else:
        shard_names = [p.name for p in sorted(mdir.glob("model*.safetensors"))]
        if not shard_names:
            shard_names = [p.name for p in sorted(mdir.glob("*.safetensors"))]
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors files in {mdir}")

    all_tensors: dict[str, RawTensor] = {}
    merged_meta: dict[str, str] = {}
    for sname in shard_names:
        tmap, meta = load_safetensors_file(mdir / sname)
        all_tensors.update(tmap)
        merged_meta.update(meta)
    return all_tensors, merged_meta, idx_data


def write_safetensors_dir(
    out_dir: str | Path,
    tensors: dict[str, RawTensor],
    *,
    metadata: dict[str, str] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    write_index: bool = True,
) -> tuple[list[str], int]:
    """Write single or sharded `.safetensors` plus `model.safetensors.index.json`."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors.keys())
    total_bytes = sum(tensors[k].nbytes for k in keys)

    shards: list[dict[str, RawTensor]] = []
    if total_bytes <= max_shard_bytes or len(keys) <= 1:
        shards.append({k: tensors[k] for k in keys})
    else:
        cur: dict[str, RawTensor] = {}
        cur_bytes = 0
        for k in keys:
            kb = tensors[k].nbytes
            if cur and (cur_bytes + kb) > max_shard_bytes:
                shards.append(cur)
                cur = {}
                cur_bytes = 0
            cur[k] = tensors[k]
            cur_bytes += kb
        if cur:
            shards.append(cur)

    weight_map: dict[str, str] = {}
    shard_files: list[str] = []
    n_shards = len(shards)
    for i, smap in enumerate(shards, start=1):
        fname = "model.safetensors" if n_shards == 1 else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        write_safetensors_file(odir / fname, smap, metadata=metadata)
        shard_files.append(fname)
        for k in smap:
            weight_map[k] = fname

    if write_index:
        idx_obj = {
            "metadata": {"total_size": int(total_bytes)},
            "weight_map": {k: weight_map[k] for k in sorted(weight_map.keys())},
        }
        (odir / "model.safetensors.index.json").write_text(
            json.dumps(idx_obj, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return shard_files, int(total_bytes)


# ---------------------------------------------------------------------------
# Multimodal Tower Stripper
# ---------------------------------------------------------------------------

def strip_multimodal_tensors(
    tensors: dict[str, RawTensor],
    *,
    prefixes: Sequence[str] = MULTIMODAL_PREFIXES,
) -> tuple[dict[str, RawTensor], StripReport]:
    """Strip unused vision/audio tower tensors and return kept tensors + exact byte report."""
    kept: dict[str, RawTensor] = {}
    removed_keys: list[str] = []
    kept_keys: list[str] = []
    by_prefix: dict[str, int] = {}
    bytes_before = 0
    bytes_removed = 0

    for k in sorted(tensors.keys()):
        t = tensors[k]
        nb = t.nbytes
        bytes_before += nb
        matched = is_multimodal_key(k, prefixes=prefixes)
        if matched is not None:
            removed_keys.append(k)
            bytes_removed += nb
            by_prefix[matched] = by_prefix.get(matched, 0) + nb
        else:
            kept[k] = t
            kept_keys.append(k)

    report = StripReport(
        bytes_before=bytes_before,
        bytes_after=bytes_before - bytes_removed,
        bytes_removed=bytes_removed,
        removed_keys=removed_keys,
        kept_keys=kept_keys,
        bytes_by_prefix=by_prefix,
    )
    return kept, report


# ---------------------------------------------------------------------------
# MLX `uint32` `8-bit g64` Affine Quantizer / Dequantizer
# ---------------------------------------------------------------------------

def quantize_affine_8bit_u32(
    weight_f32: np.ndarray,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[RawTensor, RawTensor, RawTensor]:
    """Quantize 2D `(out_f, in_f)` weights into MLX `uint32` `8-bit g64` `(weight, scales, biases)`."""
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix for quantization, got shape {weight_f32.shape}")
    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if in_f % group_size != 0 or in_f % 4 != 0:
        raise ValueError(f"Input dim {in_f} must be divisible by group_size={group_size} and 4")

    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    n_groups = in_f // group_size
    wg = w.reshape(out_f, n_groups, group_size)

    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)

    biases_u16 = f32_to_bf16_u16(w_min)
    biases_f32 = bf16_u16_to_f32(biases_u16)

    span = np.maximum(w_max - biases_f32, 0.0)
    raw_scale = np.where(span > 0.0, span / 255.0, 1.0).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(raw_scale)
    scales_f32 = bf16_u16_to_f32(scales_u16)
    # Apply BF16 scale floor to serialized `scales_u16` BEFORE quantizing `q` so the
    # encoded scale on disk strictly matches the divisor used to compute `q`.
    zero_mask = scales_f32 == 0.0
    if np.any(zero_mask):
        fallback_u16 = np.where(span <= 0.0, _BF16_ONE_U16, _BF16_MIN_POS_NORMAL_U16)
        scales_u16 = np.where(zero_mask, fallback_u16, scales_u16).astype(np.uint16)
        scales_f32 = bf16_u16_to_f32(scales_u16)

    q = np.clip(
        np.rint((wg - biases_f32[:, :, None]) / scales_f32[:, :, None]),
        0.0,
        255.0,
    ).astype(np.uint8)

    # Pack 4 x uint8 little-endian into 1 x uint32 -> [out_f, in_f // 4]
    q4 = q.reshape(out_f, in_f // 4, 4).astype(np.uint32)
    packed_u32 = q4[..., 0] | (q4[..., 1] << np.uint32(8)) | (q4[..., 2] << np.uint32(16)) | (q4[..., 3] << np.uint32(24))

    return (
        RawTensor(dtype="U32", shape=(out_f, in_f // 4), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(scales_u16, dtype=np.dtype("<u2"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(biases_u16, dtype=np.dtype("<u2"))),
    )


def quantize_q4_0_sym_u32(
    weight_f32: np.ndarray,
    *,
    group_size: int = 32,
) -> tuple[RawTensor, RawTensor, RawTensor]:
    """Quantize 2D `(out_f, in_f)` weights onto `ggml q4_0` symmetric signed INT4 (`[-8, 7]`, `group_size=32`).

    Encoded identically into MLX `mode='affine'`, `bits=4`, `group_size=32` via unsigned nibbles
    `u = q_s + 8 in [0..15]`, `scales = d` (`BF16`), and `biases = -8 * d` (`BF16`, exact exponent shift).
    """
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix for q4_0 quantization, got shape {weight_f32.shape}")
    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if in_f % group_size != 0 or in_f % 8 != 0:
        raise ValueError(f"Input dim {in_f} must be divisible by group_size={group_size} and 8")

    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    n_groups = in_f // group_size
    wg = w.reshape(out_f, n_groups, group_size)

    neg_part = np.maximum(0.0, -wg.min(axis=-1)) / 8.0
    pos_part = np.maximum(0.0, wg.max(axis=-1)) / 7.0
    d_raw = np.maximum(neg_part, pos_part).astype(np.float32)
    nonzero_span = d_raw > 0.0
    raw_scale = np.where(nonzero_span, d_raw, 1.0).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(raw_scale)
    scales_f32 = bf16_u16_to_f32(scales_u16)
    zero_mask = scales_f32 == 0.0
    if np.any(zero_mask):
        fallback_u16 = np.where(~nonzero_span, _BF16_ONE_U16, _BF16_MIN_POS_NORMAL_U16)
        scales_u16 = np.where(zero_mask, fallback_u16, scales_u16).astype(np.uint16)
        scales_f32 = bf16_u16_to_f32(scales_u16)

    biases_u16 = f32_to_bf16_u16((-8.0 * scales_f32).astype(np.float32))
    q_s = np.clip(np.rint(wg / scales_f32[:, :, None]), -8.0, 7.0).astype(np.int32)
    u = (q_s + 8).astype(np.uint32)

    u8 = u.reshape(out_f, in_f // 8, 8)
    packed_u32 = np.zeros((out_f, in_f // 8), dtype=np.uint32)
    for idx_n in range(8):
        packed_u32 |= u8[..., idx_n] << np.uint32(4 * idx_n)

    return (
        RawTensor(dtype="U32", shape=(out_f, in_f // 8), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(scales_u16, dtype=np.dtype("<u2"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(biases_u16, dtype=np.dtype("<u2"))),
    )


def _pack_q_int_u32_any(q_int: np.ndarray, *, bits: int) -> np.ndarray:
    """Bit-pack unsigned integer codes `q_int` (`[out_d, in_d]`) into MLX affine `uint32` words (`bits in {2,3,4,6,8}`)."""
    if q_int.ndim != 2:
        raise ValueError(f"Expected 2D q_int, got {q_int.shape}")
    out_d, in_d = int(q_int.shape[0]), int(q_int.shape[1])
    q_u32 = np.ascontiguousarray(q_int, dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)

    if bits in (2, 4, 8):
        pf = 32 // bits
        if in_d % pf != 0:
            raise ValueError(f"in_d={in_d} must be divisible by {pf} for {bits}-bit packing")
        q = q_u32.reshape(out_d, in_d // pf, pf) & mask
        w = np.zeros((out_d, in_d // pf), dtype=np.uint32)
        for k in range(pf):
            w |= q[:, :, k] << np.uint32(bits * k)
        return np.ascontiguousarray(w, dtype=np.uint32)

    if bits == 3:
        if in_d % 32 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 32 for 3-bit packing")
        q = q_u32.reshape(out_d, in_d // 32, 32) & mask
        words = [np.zeros((out_d, in_d // 32), dtype=np.uint32) for _ in range(3)]
        for k in range(32):
            bp = 3 * k
            wd = bp // 32
            sh = bp % 32
            words[wd] |= q[:, :, k] << np.uint32(sh)
            if sh > 29:
                words[wd + 1] |= q[:, :, k] >> np.uint32(32 - sh)
        return np.ascontiguousarray(np.stack(words, axis=-1).reshape(out_d, (in_d * 3) // 32), dtype=np.uint32)

    if bits == 6:
        if in_d % 16 != 0:
            raise ValueError(f"in_d={in_d} must be divisible by 16 for 6-bit packing")
        # MLX affine 6-bit: 16 x 6-bit values = 96 bits packed across 3 uint32 words
        q = q_u32.reshape(out_d, in_d // 16, 16) & mask
        words = [np.zeros((out_d, in_d // 16), dtype=np.uint32) for _ in range(3)]
        for k in range(16):
            bp = 6 * k
            wd = bp // 32
            sh = bp % 32
            words[wd] |= q[:, :, k] << np.uint32(sh)
            if sh > 26:
                words[wd + 1] |= q[:, :, k] >> np.uint32(32 - sh)
        return np.ascontiguousarray(np.stack(words, axis=-1).reshape(out_d, (in_d * 6) // 32), dtype=np.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")


def _unpack_q_int_u32_any(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Inverse of `_pack_q_int_u32_any` for `bits in {2, 3, 4, 6, 8}`."""
    w = np.ascontiguousarray(packed_u32, dtype=np.uint32)
    out_d, cols = int(w.shape[0]), int(w.shape[1])
    mask = np.uint32((1 << bits) - 1)
    if bits in (2, 4, 8):
        pf = 32 // bits
        parts = [(w >> np.uint32(bits * k)) & mask for k in range(pf)]
        return np.stack(parts, axis=-1).reshape(out_d, cols * pf)
    if bits == 3:
        if cols % 3 != 0:
            raise ValueError(f"3-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(out_d, cols // 3, 3)
        out = np.zeros((out_d, cols // 3, 32), dtype=np.uint32)
        for k in range(32):
            bp = 3 * k
            wd = bp // 32
            sh = bp % 32
            v = (tri[:, :, wd] >> np.uint32(sh)) & mask
            if sh > 29:
                v |= (tri[:, :, wd + 1] << np.uint32(32 - sh)) & mask
            out[:, :, k] = v
        return out.reshape(out_d, (cols // 3) * 32)
    if bits == 6:
        if cols % 3 != 0:
            raise ValueError(f"6-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(out_d, cols // 3, 3)
        out = np.zeros((out_d, cols // 3, 16), dtype=np.uint32)
        for k in range(16):
            bp = 6 * k
            wd = bp // 32
            sh = bp % 32
            v = (tri[:, :, wd] >> np.uint32(sh)) & mask
            if sh > 26:
                v |= (tri[:, :, wd + 1] << np.uint32(32 - sh)) & mask
            out[:, :, k] = v
        return out.reshape(out_d, (cols // 3) * 16)
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")


def _resolve_effective_scale_dtype(
    scale_dtype: str,
    weight_f32: np.ndarray | None = None,
    *,
    max_fp16_abs: float = FP16_SCALE_MAX_ABS,
) -> str:
    """Normalize `scale_dtype` (`'BF16'`/`'F16'`) and guard `F16` with automatic `BF16` fallback when `max(|w|) > 32768.0`."""
    norm = str(scale_dtype).strip().lower()
    if norm in ("bf16", "bfloat16"):
        return "BF16"
    if norm in ("f16", "fp16", "float16"):
        if weight_f32 is not None and weight_f32.size > 0:
            w = np.asarray(weight_f32, dtype=np.float32)
            if (not np.isfinite(w).all()) or float(np.max(np.abs(w))) > float(max_fp16_abs):
                return "BF16"
        return "F16"
    raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected 'BF16' or 'F16'")


def quantize_affine_bits_u32(
    weight_f32: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = DEFAULT_GROUP_SIZE,
    x_cal_f32: np.ndarray | None = None,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    scale_dtype: str = "BF16",
    warn_underdetermined: bool = True,
    shared_prefix_tokens: int = 0,
    seq_len: int | None = None,
) -> tuple[RawTensor, RawTensor, RawTensor]:
    """Quantize 2D `(out_f, in_f)` weights into bit-exact MLX `uint32` `bits in {2, 3, 4, 6, 8}` affine tuples.

    Delegates GPTQ (`x_cal_f32 is not None`) to `fast_shared.gptq_mlx_packer` using
    `damp_ratio=DEFAULT_GPTQ_DAMP_RATIO` (`0.20`, `fs-s7j4`) and packs RTN directly
    with pre-rounded `BF16` or `F16` `(scales, biases)` guaranteeing `repack_max_err == 0.0`.
    Requests for `F16` automatically fall back to `BF16` whenever `max(|w|) > 32768.0`.
    """
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix for quantization, got shape {weight_f32.shape}")
    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")
    if in_f % group_size != 0 or (in_f * bits) % 32 != 0:
        raise ValueError(f"Input dim {in_f} incompatible with bits={bits}, group_size={group_size}")

    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    eff_scale_dtype = _resolve_effective_scale_dtype(scale_dtype, w)
    n_groups = in_f // group_size
    if x_cal_f32 is not None:
        from fast_shared.gptq_mlx_packer import (
            _quantize_gptq_arrays_core,
            compute_gptq_cholesky_hinv,
            pack_q_int_u32,
        )

        if bits not in (2, 3, 4, 6, 8):
            raise ValueError(f"GPTQ path supports bits in (2, 3, 4, 6, 8), got {bits}")
        try:
            u_hinv, dead = compute_gptq_cholesky_hinv(
                x_cal_f32,
                damp_ratio=damp_ratio,
                drq_beta=drq_beta,
                warn_underdetermined=warn_underdetermined,
                shared_prefix_tokens=shared_prefix_tokens,
                seq_len=seq_len,
            )
        except np.linalg.LinAlgError:
            u_hinv, dead = None, None
        q_int, scales_f32, biases_f32, _, used_mx_dtype, _ = _quantize_gptq_arrays_core(
            w,
            u_hinv,
            dead,
            bits=bits,
            group_size=group_size,
            scale_dtype=("float16" if eff_scale_dtype == "F16" else "bfloat16"),
        )
        packed_u32 = pack_q_int_u32(q_int, bits=bits)
        if str(used_mx_dtype).endswith("float16") and "bfloat16" not in str(used_mx_dtype):
            scales_f16 = np.ascontiguousarray(scales_f32.astype(np.float16), dtype=np.dtype("<f2"))
            biases_f16 = np.ascontiguousarray(biases_f32.astype(np.float16), dtype=np.dtype("<f2"))
            return (
                RawTensor(dtype="U32", shape=tuple(int(d) for d in packed_u32.shape), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
                RawTensor(dtype="F16", shape=(out_f, n_groups), array=scales_f16),
                RawTensor(dtype="F16", shape=(out_f, n_groups), array=biases_f16),
            )
        scales_u16 = f32_to_bf16_u16(scales_f32)
        biases_u16 = f32_to_bf16_u16(biases_f32)
        return (
            RawTensor(dtype="U32", shape=tuple(int(d) for d in packed_u32.shape), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
            RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(scales_u16, dtype=np.dtype("<u2"))),
            RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(biases_u16, dtype=np.dtype("<u2"))),
        )

    # RTN path with pre-rounded BF16 or F16 scales/biases (repack_max_err == 0.0)
    maxq = float((1 << bits) - 1)
    wg = w.reshape(out_f, n_groups, group_size)
    if eff_scale_dtype == "F16":
        biases_f16 = np.ascontiguousarray(wg.min(axis=-1).astype(np.float16), dtype=np.dtype("<f2"))
        biases_f32 = biases_f16.astype(np.float32)
        span = np.maximum(wg.max(axis=-1) - biases_f32, 0.0)
        raw_scale = np.where(span > 0.0, span / maxq, 1.0).astype(np.float32)
        scales_f16 = np.ascontiguousarray(raw_scale.astype(np.float16), dtype=np.dtype("<f2"))
        scales_f32 = scales_f16.astype(np.float32)
        zero_mask = scales_f32 == 0.0
        if np.any(zero_mask):
            fp16_min_norm = np.float16(np.finfo(np.float16).tiny)
            fallback_f16 = np.where(span <= 0.0, np.float16(1.0), fp16_min_norm)
            scales_f16 = np.ascontiguousarray(np.where(zero_mask, fallback_f16, scales_f16), dtype=np.dtype("<f2"))
            scales_f32 = scales_f16.astype(np.float32)
        q_int = np.clip(
            np.rint((wg - biases_f32[:, :, None]) / scales_f32[:, :, None]),
            0.0,
            maxq,
        ).astype(np.uint32).reshape(out_f, in_f)
        packed_u32 = _pack_q_int_u32_any(q_int, bits=bits)
        return (
            RawTensor(dtype="U32", shape=tuple(int(d) for d in packed_u32.shape), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
            RawTensor(dtype="F16", shape=(out_f, n_groups), array=scales_f16),
            RawTensor(dtype="F16", shape=(out_f, n_groups), array=biases_f16),
        )

    biases_u16 = f32_to_bf16_u16(wg.min(axis=-1))
    biases_f32 = bf16_u16_to_f32(biases_u16)
    span = np.maximum(wg.max(axis=-1) - biases_f32, 0.0)
    raw_scale = np.where(span > 0.0, span / maxq, 1.0).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(raw_scale)
    scales_f32 = bf16_u16_to_f32(scales_u16)
    zero_mask = scales_f32 == 0.0
    if np.any(zero_mask):
        fallback_u16 = np.where(span <= 0.0, _BF16_ONE_U16, _BF16_MIN_POS_NORMAL_U16)
        scales_u16 = np.where(zero_mask, fallback_u16, scales_u16).astype(np.uint16)
        scales_f32 = bf16_u16_to_f32(scales_u16)
    q_int = np.clip(
        np.rint((wg - biases_f32[:, :, None]) / scales_f32[:, :, None]),
        0.0,
        maxq,
    ).astype(np.uint32).reshape(out_f, in_f)
    packed_u32 = _pack_q_int_u32_any(q_int, bits=bits)
    return (
        RawTensor(dtype="U32", shape=tuple(int(d) for d in packed_u32.shape), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(scales_u16, dtype=np.dtype("<u2"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(biases_u16, dtype=np.dtype("<u2"))),
    )


def dequantize_affine_u32(
    packed_u32: RawTensor | np.ndarray,
    scales: RawTensor | np.ndarray,
    biases: RawTensor | np.ndarray | None = None,
    *,
    bits: int = 8,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Dequantize MLX `uint32` `bits in {2, 3, 4, 6, 8}` affine `(weight, scales, biases)` -> `float32 [out_f, in_f]`."""
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8")
    w_arr = packed_u32.array if isinstance(packed_u32, RawTensor) else packed_u32
    w_u32 = np.ascontiguousarray(w_arr, dtype=np.uint32)
    out_f, packed_cols = w_u32.shape
    q_u32 = _unpack_q_int_u32_any(w_u32, bits=bits)
    in_f = int(q_u32.shape[1])
    n_groups = in_f // group_size
    q = q_u32.astype(np.float32).reshape(out_f, n_groups, group_size)

    s_f32 = (scales.to_float32() if isinstance(scales, RawTensor) else np.asarray(scales, dtype=np.float32)).reshape(
        out_f, n_groups, 1
    )
    if biases is not None:
        b_f32 = (
            biases.to_float32() if isinstance(biases, RawTensor) else np.asarray(biases, dtype=np.float32)
        ).reshape(out_f, n_groups, 1)
    else:
        b_f32 = np.zeros((out_f, n_groups, 1), dtype=np.float32)
    return (q * s_f32 + b_f32).reshape(out_f, in_f)


def dequantize_affine_8bit_u32(
    packed_u32: RawTensor | np.ndarray,
    scales: RawTensor | np.ndarray,
    biases: RawTensor | np.ndarray | None = None,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Dequantize MLX `uint32` `8-bit g64` `(weight, scales, biases)` -> `float32 [out_f, in_f]`."""
    return dequantize_affine_u32(packed_u32, scales, biases, bits=8, group_size=group_size)


def write_ple_int8_sidecar(
    dst_dir: Path,
    ple_f32: np.ndarray,
    *,
    scale_mode: str = "g64_sym_fp16",
    group_size: int = DEFAULT_GROUP_SIZE,
) -> str:
    """Write clean-page mmap-ready symmetric INT8 `embed_tokens_per_layer` sidecar (`fs-ih24`).

    Default `scale_mode="g64_sym_fp16"` stores one FP16 scale per `group_size=64` block
    (`+3.1%` size on Gemma-4-E2B) to avoid the 42x Cat-4 JSON quote-outlier KL collapse of
    single-scale `per_row_fp16`. Falls back to `per_row_fp16` when `total_ple_dim % group_size != 0`.
    """
    if ple_f32.ndim != 2:
        raise ValueError(f"Expected 2D embed_tokens_per_layer matrix, got shape {ple_f32.shape}")
    if scale_mode not in ("g64_sym_fp16", "per_row_fp16"):
        raise ValueError(f"Unsupported PLE sidecar scale_mode={scale_mode!r}")
    vocab_rows, total_ple_dim = int(ple_f32.shape[0]), int(ple_f32.shape[1])
    arr = np.ascontiguousarray(ple_f32, dtype=np.float32)

    eff_mode = scale_mode
    eff_gs = int(group_size)
    if eff_mode == "g64_sym_fp16" and (eff_gs <= 0 or total_ple_dim % eff_gs != 0):
        eff_mode = "per_row_fp16"

    if eff_mode == "g64_sym_fp16":
        n_groups = total_ple_dim // eff_gs
        arr_g = arr.reshape(vocab_rows, n_groups, eff_gs)
        amax = np.max(np.abs(arr_g), axis=2)
        scales_f16 = np.maximum(amax / 127.0, 1e-6).astype(np.float16)
        scales_f32 = np.maximum(scales_f16.astype(np.float32), 1e-8)
        q_i8 = np.clip(np.rint(arr_g / scales_f32[:, :, None]), -127.0, 127.0).astype(np.int8).reshape(
            vocab_rows, total_ple_dim
        )
        scales_shape = [vocab_rows, n_groups]
    else:
        amax = np.max(np.abs(arr), axis=1)
        scales_f16 = np.maximum(amax / 127.0, 1e-6).astype(np.float16)
        scales_f32 = np.maximum(scales_f16.astype(np.float32), 1e-8)
        q_i8 = np.clip(np.rint(arr / scales_f32[:, None]), -127.0, 127.0).astype(np.int8)
        scales_shape = [vocab_rows]

    bin_name = "embed_tokens_per_layer_i8.bin"
    sc_name = "embed_tokens_per_layer_scales.bin"
    meta_name = "embed_tokens_per_layer_i8.json"
    (dst_dir / bin_name).write_bytes(q_i8.tobytes(order="C"))
    (dst_dir / sc_name).write_bytes(scales_f16.tobytes(order="C"))
    meta_obj: dict[str, Any] = {
        "shape": [vocab_rows, total_ple_dim],
        "dtype": "int8",
        "data_file": bin_name,
        "scales_file": sc_name,
        "scales_dtype": "float16",
        "scales_shape": scales_shape,
        "scale_mode": eff_mode,
    }
    if eff_mode == "g64_sym_fp16":
        meta_obj["group_size"] = eff_gs
    (dst_dir / meta_name).write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
    return meta_name


def pack_asymmetric_ple_tensors(
    ple_key: str,
    ple_tensor: RawTensor,
    *,
    split_cols: int,
    head_bits: int = 8,
    tail_bits: int = 4,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_dtype: str = "F16",
) -> tuple[dict[str, RawTensor], dict[str, dict[str, Any]]]:
    """Split `embed_tokens_per_layer.weight` into `head` (`L0..split-1`, 8-bit) and `tail` (`Lsplit..end`, 3/4-bit).

    Defaults to `scale_dtype="F16"` (`0` extra bytes, `-30.9%` 4dom KL on Gemma-4 PLE tables),
    automatically falling back to `"BF16"` if `max(|arr_f32|) > 32768.0`, while honoring explicit
    `scale_dtype="BF16"` overrides.
    """
    if not ple_key.endswith(".weight"):
        raise ValueError(f"Expected PLE .weight key, got {ple_key!r}")
    if tail_bits not in (3, 4):
        raise ValueError(f"Unsupported ple tail_bits={tail_bits}; expected 3 or 4")
    prefix = ple_key[: -len(".weight")]
    arr_f32 = ple_tensor.to_float32()
    total_cols = int(arr_f32.shape[1])
    if split_cols <= 0 or split_cols >= total_cols:
        raise ValueError(f"split_cols={split_cols} must satisfy 0 < split_cols < {total_cols}")
    if split_cols % group_size != 0 or (total_cols - split_cols) % group_size != 0:
        raise ValueError(f"split_cols={split_cols} and tail={total_cols - split_cols} must be divisible by {group_size}")

    eff_scale_dtype = _resolve_effective_scale_dtype(scale_dtype, arr_f32)
    hw, hs, hb = quantize_affine_bits_u32(
        arr_f32[:, :split_cols], bits=head_bits, group_size=group_size, scale_dtype=eff_scale_dtype
    )
    tw, ts, tb = quantize_affine_bits_u32(
        arr_f32[:, split_cols:], bits=tail_bits, group_size=group_size, scale_dtype=eff_scale_dtype
    )
    head_p = f"{prefix}_head"
    tail_p = f"{prefix}_tail"
    tensors = {
        f"{head_p}.weight": hw,
        f"{head_p}.scales": hs,
        f"{head_p}.biases": hb,
        f"{tail_p}.weight": tw,
        f"{tail_p}.scales": ts,
        f"{tail_p}.biases": tb,
    }
    meta: dict[str, dict[str, Any]] = {
        head_p: {"bits": int(head_bits), "group_size": int(group_size), "scale_dtype": eff_scale_dtype},
        tail_p: {"bits": int(tail_bits), "group_size": int(group_size), "scale_dtype": eff_scale_dtype},
    }
    return tensors, meta


pack_split_ple_tensors = pack_asymmetric_ple_tensors


# ---------------------------------------------------------------------------
# Importance-Ranked Tiered GPU-Resident PLE Profiles (`fs-w6xi`, 35L Gemma-4-E2B)
# ---------------------------------------------------------------------------
# All 35-layer profiles keep `L0..L13` strictly contiguous & unpermuted in slots `0..13`
# so EarlyExit14 and CoreML ANE draft export stay 100.000% bit-exact (`max_abs_diff == 0.0`).
# Using `float16` scales/biases (10-bit mantissa vs BF16 7-bit, identical 2 bytes/group)
# cuts OOD multilingual/4-domain KL by 21-42% at zero extra RAM because PLE weights sit in [-1.13, +0.99].
_E2B_EARLY14: tuple[int, ...] = tuple(range(14))
_E2B_DEAD10: tuple[int, ...] = (14, 15, 16, 17, 18, 19, 26, 27, 30, 31)
_E2B_DEAD14: tuple[int, ...] = (14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 29, 30, 31)
_E2B_WARM5: tuple[int, ...] = (21, 22, 28, 33, 34)
_E2B_WARM7: tuple[int, ...] = (21, 22, 23, 28, 32, 33, 34)
_E2B_WARM11: tuple[int, ...] = (20, 21, 22, 23, 24, 25, 28, 29, 32, 33, 34)
_E2B_HOT_LATE2: tuple[int, ...] = (23, 32)

PLE_TIER_PROFILES: dict[str, dict[str, Any]] = {
    # Balanced (default): 1,404 MiB (-336 MiB vs fs-ih24, -3.00 GiB vs BF16).
    # Stage-0b M5: 4dom 0.0303/95.70%, Cat-4 0.0133/96.10%, Multi OOD 0.0163/96.13%, Rare OOD 0.0162/94.99%.
    "balanced": {
        "tiers": (
            ("head", (*_E2B_EARLY14, *_E2B_HOT_LATE2), 6),
            ("mid", _E2B_WARM5, 4),
            ("tail", _E2B_DEAD14, 3),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    # Compact (3-tier Q6+Q4+Q2): 1,324 MiB (-416 MiB vs fs-ih24, -3.08 GiB vs BF16).
    # Stage-0b M5: 4dom 0.0326/94.99%, Cat-4 0.0182/96.65%, Multi OOD 0.0188/97.54%, Rare OOD 0.0258/94.11%.
    "compact": {
        "tiers": (
            ("head", _E2B_EARLY14, 6),
            ("mid", _E2B_WARM11, 4),
            ("tail", _E2B_DEAD10, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    # Ultra-compact (3-tier 16Q6+5Q4+14Q2): 1,292 MiB (-448 MiB vs fs-ih24, -3.11 GiB vs BF16).
    # Stage-0b M5: 4dom 0.0346/94.63%, Cat-4 0.0188/95.93%, Multi OOD 0.0252/96.13%, Rare OOD 0.0287/94.70%.
    "ultra": {
        "tiers": (
            ("head", (*_E2B_EARLY14, *_E2B_HOT_LATE2), 6),
            ("mid", _E2B_WARM5, 4),
            ("tail", _E2B_DEAD14, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    # Quality (equal-RAM 1,740 MiB vs fs-ih24: swaps cold L14 for hot L23 in I8 head).
    "quality": {
        "tiers": (
            ("head", (*_E2B_EARLY14, 23), 8),
            ("tail", tuple(i for i in range(14, 35) if i != 23), 4),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    # I8+Q4+Q2 reference profile: 1,484 MiB (-256 MiB vs fs-ih24).
    "i8_q4_q2": {
        "tiers": (
            ("head", _E2B_EARLY14, 8),
            ("mid", _E2B_WARM7, 4),
            ("tail", _E2B_DEAD14, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
}

DEFAULT_PLE_TIER_PROFILE = "balanced"


def resolve_ple_tier_profile(
    profile: str,
    *,
    num_layers: int,
    first_kv_shared: int,
    ple_dim: int,
) -> dict[str, Any] | None:
    """Resolve a canonical 35-layer Gemma-4-E2B tiered PLE profile, returning `None` on non-35L models."""
    norm = str(profile or "").strip().lower()
    if norm == "auto":
        norm = DEFAULT_PLE_TIER_PROFILE
    if norm not in PLE_TIER_PROFILES:
        valid = ", ".join(sorted(("auto", *PLE_TIER_PROFILES.keys())))
        raise ValueError(f"Unsupported ple_tier_profile={profile!r}; expected one of: {valid}")

    spec = PLE_TIER_PROFILES[norm]
    gs = int(spec["group_size"])
    ee_layers = int(spec["early_exit_layers"])
    # Strict architectural gate: only apply 35L E2B importance map when geometry matches.
    if int(num_layers) != 35 or int(first_kv_shared) != (ee_layers + 1) or int(ple_dim) <= 0 or int(ple_dim) % gs != 0:
        return None

    tiers_norm: list[dict[str, Any]] = []
    layer_order: list[int] = []
    for t_name, t_layers, t_bits in spec["tiers"]:
        l_tuple = tuple(int(x) for x in t_layers)
        if not l_tuple:
            raise ValueError(f"Empty layer list in PLE tier {t_name!r}")
        if (len(l_tuple) * int(ple_dim) * int(t_bits)) % 32 != 0:
            raise ValueError(f"Tier {t_name!r} column count incompatible with bits={t_bits}")
        tiers_norm.append(
            {
                "name": str(t_name),
                "layers": l_tuple,
                "bits": int(t_bits),
                "cols": len(l_tuple) * int(ple_dim),
            }
        )
        layer_order.extend(l_tuple)

    if len(layer_order) != int(num_layers) or sorted(layer_order) != list(range(int(num_layers))):
        raise ValueError(f"PLE tier profile {norm!r} is not a valid permutation of 0..{num_layers - 1}")
    if tuple(layer_order[:ee_layers]) != tuple(range(ee_layers)):
        raise ValueError(f"PLE tier profile {norm!r} violates EarlyExit{ee_layers} contiguous prefix invariant")

    slot_of = [0] * int(num_layers)
    for slot_i, orig_l in enumerate(layer_order):
        slot_of[orig_l] = slot_i
    return {
        "profile": norm,
        "tiers": tuple(tiers_norm),
        "layer_order": tuple(layer_order),
        "slot_of": tuple(slot_of),
        "group_size": gs,
        "scale_dtype": str(spec["scale_dtype"]),
        "early_exit_layers": ee_layers,
        "ple_dim": int(ple_dim),
    }


def pack_tiered_ple_tensors(
    ple_key: str,
    ple_tensor: RawTensor,
    *,
    tier_spec: Mapping[str, Any],
    ple_dim: int,
) -> tuple[dict[str, RawTensor], dict[str, dict[str, int]], dict[str, Any]]:
    """Permute and quantize `embed_tokens_per_layer.weight` into zero-copy tiered MLX affine tensors (`fs-w6xi`)."""
    if not ple_key.endswith(".weight"):
        raise ValueError(f"Expected PLE .weight key, got {ple_key!r}")
    prefix = ple_key[: -len(".weight")]
    arr_f32 = ple_tensor.to_float32()
    if arr_f32.ndim != 2:
        raise ValueError(f"Expected 2D PLE matrix, got shape {arr_f32.shape}")
    vocab_rows, total_cols = int(arr_f32.shape[0]), int(arr_f32.shape[1])
    layer_order = tuple(int(x) for x in tier_spec["layer_order"])
    num_layers = len(layer_order)
    if total_cols != num_layers * int(ple_dim):
        raise ValueError(f"PLE cols={total_cols} != num_layers({num_layers}) * ple_dim({ple_dim})")

    gs = int(tier_spec["group_size"])
    sd_name = str(tier_spec.get("scale_dtype", "float16")).strip().lower()
    st_scale_dtype = _resolve_effective_scale_dtype(
        "F16" if sd_name in ("float16", "f16", "fp16") else "BF16",
        arr_f32,
    )
    arr_3d = arr_f32.reshape(vocab_rows, num_layers, int(ple_dim))

    tensors: dict[str, RawTensor] = {}
    meta: dict[str, dict[str, int]] = {}
    tiers_cfg: list[dict[str, Any]] = []
    for t_info in tier_spec["tiers"]:
        t_name = str(t_info["name"])
        t_layers = [int(x) for x in t_info["layers"]]
        t_bits = int(t_info["bits"])
        t_cols = len(t_layers) * int(ple_dim)
        sub_f32 = np.ascontiguousarray(arr_3d[:, t_layers, :].reshape(vocab_rows, t_cols), dtype=np.float32)
        qw, qs, qb = quantize_affine_bits_u32(sub_f32, bits=t_bits, group_size=gs, scale_dtype=st_scale_dtype)
        t_prefix = f"{prefix}_{t_name}"
        tensors[f"{t_prefix}.weight"] = qw
        tensors[f"{t_prefix}.scales"] = qs
        tensors[f"{t_prefix}.biases"] = qb
        meta[t_prefix] = {"bits": t_bits, "group_size": gs}
        tiers_cfg.append({"name": t_name, "layers": t_layers, "bits": t_bits, "cols": t_cols})

    ple_tiered_cfg: dict[str, Any] = {
        "profile": str(tier_spec.get("profile", "custom")),
        "layer_order": list(layer_order),
        "early_exit_layers": int(tier_spec.get("early_exit_layers", 14)),
        "group_size": gs,
        "scale_dtype": "float16" if st_scale_dtype == "F16" else "bfloat16",
        "ple_dim": int(ple_dim),
        "tiers": tiers_cfg,
    }
    return tensors, meta, ple_tiered_cfg


# ---------------------------------------------------------------------------
# Vocab Remapping (`vocab_out = 150,786` via `VocabRemapper` / `.npz`)
# ---------------------------------------------------------------------------

def load_kept_old_ids(
    *,
    kept_old_ids: Sequence[int] | np.ndarray | None = None,
    vocab_remap_npz: str | Path | None = None,
    tokenizer_json: str | Path | None = None,
    vocab_out: int | None = DEFAULT_KEPT_VOCAB_SIZE,
) -> np.ndarray | None:
    if kept_old_ids is not None:
        return np.asarray(kept_old_ids, dtype=np.int32)
    if vocab_remap_npz is not None:
        data = np.load(vocab_remap_npz)
        if "kept_old_ids" in data:
            return np.asarray(data["kept_old_ids"], dtype=np.int32)
        if "old_ids" in data:
            return np.asarray(data["old_ids"], dtype=np.int32)
        raise KeyError(f"Expected 'kept_old_ids' or 'old_ids' in {vocab_remap_npz}, got {list(data.keys())}")
    if tokenizer_json is not None and vocab_out is not None:
        fg4_src = Path(__file__).resolve().parents[1]
        if fg4_src.exists() and str(fg4_src) not in sys.path:
            sys.path.insert(0, str(fg4_src))
        from fast_gemma4.tokenizer import build_kept_vocab

        kept_sorted, _, _, _, _ = build_kept_vocab(tokenizer_json, target_size=int(vocab_out))
        return np.asarray(kept_sorted, dtype=np.int32)
    return None


# ---------------------------------------------------------------------------
# Fail-Closed Validation, Per-Layer Quant Metadata & Transform Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            blk = fp.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _resolve_quant_mode(quant_mode: str, src_dir: str | Path | None = None) -> str:
    mode = str(quant_mode or "auto").strip().lower()
    if mode == "auto":
        hint = str(src_dir or "").lower()
        if "qat-q4_0" in hint or "qat_q4_0" in hint:
            return "qat_q4_0"
        return "8bit_bf16_mlp"
    if mode in ("8bit_bf16_mlp", "qat_q4_0"):
        return mode
    raise ValueError(f"Unsupported quant_mode={quant_mode!r}; expected 'auto', '8bit_bf16_mlp', or 'qat_q4_0'")


def _validate_source_config(cfg: dict[str, Any] | None, *, enable_quant: bool) -> None:
    if not cfg or not enable_quant:
        return
    if cfg.get("quantization") or cfg.get("quantization_config"):
        raise ValueError(
            "Source checkpoint already contains `quantization` / `quantization_config` in config.json; "
            "refusing to double-quantize an already-quantized checkpoint."
        )


def _validate_source_tensor_meta(key: str, dtype: str, *, enable_quant: bool) -> None:
    if not enable_quant:
        return
    if key.endswith((".scales", ".biases")):
        raise ValueError(
            f"Source checkpoint already contains quantized parameter `{key}`; "
            "refusing to re-pack already-quantized safetensors."
        )
    if dtype not in _FLOAT_SAFETENSORS_DTYPES:
        raise TypeError(
            f"Source weight `{key}` has non-float dtype `{dtype}` (expected one of {sorted(_FLOAT_SAFETENSORS_DTYPES)}); "
            "refusing to silently cast packed integers or non-float buffers during quantization."
        )


def _lm_head_key_for_embed(embed_key: str) -> str:
    if embed_key.startswith("language_model.model."):
        return "language_model.lm_head.weight"
    if embed_key.startswith("model."):
        return "lm_head.weight"
    return "lm_head.weight"


def _transform_kept_tensor(
    k: str,
    t: RawTensor,
    *,
    quant_mode: str,
    quantize_non_mlp_8bit: bool,
    keep_mlp_bf16: bool,
    group_size: int,
    kept_old_ids: np.ndarray | None,
    inferred_vocab: int | None,
    quantized_modules: list[str],
    module_quant_meta: dict[str, dict[str, int]],
    bf16_mlp_keys: list[str],
    unquantized_other_keys: list[str],
    remapped_vocab_keys: list[str],
    module_bits_override: Mapping[str, int] | None = None,
    gptq_hessians: Mapping[str, np.ndarray] | None = None,
    gptq_damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    allow_unsafe_low_bit_sensitive: bool = False,
    center_quantized_router: bool = True,
    center_router_for_bf16_output: bool = False,
    router_activation: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    min_router_common_mode_energy_frac: float | None = None,
    router_centering_receipts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, RawTensor]:
    """Transform one kept source tensor into output tensor(s) (preserving full input embeddings)."""
    if center_router_for_bf16_output and allow_unsafe_low_bit_sensitive:
        raise ValueError(
            "center_router_for_bf16_output=True cannot be combined with allow_unsafe_low_bit_sensitive=True."
        )
    enable_quant = bool(quantize_non_mlp_8bit or quant_mode == "qat_q4_0")
    _validate_source_tensor_meta(k, t.dtype, enable_quant=enable_quant)
    out: dict[str, RawTensor] = {}

    # 1. Vocab row remapping: keep `embed_tokens` & `embed_tokens_per_layer` FULL (262,144 rows)
    #    matching FastGemma4Tokenizer.encode(); ONLY slice explicit `lm_head.weight`.
    if kept_old_ids is not None and is_lm_head_key(k):
        if inferred_vocab is None or (t.shape and int(t.shape[0]) == inferred_vocab):
            sliced = t.array[kept_old_ids]
            t = RawTensor(
                dtype=t.dtype,
                shape=tuple(int(d) for d in sliced.shape),
                array=np.ascontiguousarray(sliced),
            )
            remapped_vocab_keys.append(k)

    # 2. Keep MLPs unquantized in bit-exact BF16 when requested
    if keep_mlp_bf16 and is_mlp_weight_key(k):
        if t.dtype != "BF16":
            t = array_to_raw_tensor(t.to_float32(), "BF16")
        out[k] = t
        bf16_mlp_keys.append(k)
        return out

    # 2b. Enforce >= BF16 (no quantization) on MoE router projections (3 dB/bit router tie-cliff)
    if not allow_unsafe_low_bit_sensitive and is_moe_router_key(k):
        prefix = k[: -len(".weight")]
        if module_bits_override is not None:
            canon = prefix
            while canon.startswith(("language_model.", "model.")):
                canon = canon.split(".", 1)[1]
            cand_keys = (prefix, _strip_model_prefix(prefix), canon)
            ov_router = next((module_bits_override[ck] for ck in cand_keys if ck in module_bits_override), None)
            if ov_router is not None:
                warnings.warn(
                    f"Refusing to quantize MoE router '{k}' to {ov_router}-bit; keeping unquantized BF16 "
                    "(3 dB/bit router tie-cliff, dead-ends-registry.md:L39). "
                    "Pass allow_unsafe_low_bit_sensitive=True to override.",
                    UserWarning,
                    stacklevel=2,
                )
        if center_router_for_bf16_output:
            eff_act = _resolve_packager_router_activation(
                k,
                router_activation=router_activation,
                model_config=model_config,
            )
            res = center_softmax_moe_router_weights(
                t.to_float32(),
                router_activation=eff_act,
                target_path="bf16_output_export",
                tensor_key=k,
                model_config=model_config,
                min_common_mode_energy_frac=min_router_common_mode_energy_frac,
            )
            if router_centering_receipts is not None:
                router_centering_receipts[k] = res.to_receipt_dict()
            if res.applied:
                t = array_to_raw_tensor(res.weight, "BF16")
            elif t.dtype in ("F16", "F32", "F64"):
                t = array_to_raw_tensor(t.to_float32(), "BF16")
        elif t.dtype in ("F16", "F32", "F64"):
            t = array_to_raw_tensor(t.to_float32(), "BF16")
        out[k] = t
        unquantized_other_keys.append(k)
        return out

    # 3. Explicit per-module mixed-bit / GPTQ override (Fork-KKT / DuoRate allocation map)
    if (
        module_bits_override is not None
        and k.endswith(".weight")
        and len(t.shape) == 2
        and t.shape[1] % group_size == 0
        and t.dtype in _FLOAT_SAFETENSORS_DTYPES
    ):
        prefix = k[: -len(".weight")]
        canon = prefix
        while canon.startswith(("language_model.", "model.")):
            canon = canon.split(".", 1)[1]
        cand_keys = (prefix, _strip_model_prefix(prefix), canon)
        ov_bits = next((module_bits_override[ck] for ck in cand_keys if ck in module_bits_override), None)
        if ov_bits in (3, 4, 6, 8):
            eff_ov_bits = int(ov_bits)
            if not allow_unsafe_low_bit_sensitive and is_sensitive_vocab_weight_key(k) and eff_ov_bits < 8:
                warnings.warn(
                    f"Clamping sensitive vocab weight '{k}' override from {eff_ov_bits}-bit up to 8-bit floor; "
                    "pass allow_unsafe_low_bit_sensitive=True to allow <8-bit embed_tokens/lm_head.",
                    UserWarning,
                    stacklevel=2,
                )
                eff_ov_bits = 8
            if (t.shape[1] * eff_ov_bits) % 32 == 0:
                h_mat = (
                    next((gptq_hessians[ck] for ck in cand_keys if ck in gptq_hessians), None)
                    if gptq_hessians is not None
                    else None
                )
                w_f32_ov = _prepare_quantized_router_f32(
                    k,
                    t,
                    bits=eff_ov_bits,
                    center_quantized_router=center_quantized_router,
                    router_activation=router_activation,
                    model_config=model_config,
                    min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
                    router_centering_receipts=router_centering_receipts,
                )
                qw, qs, qb = quantize_affine_bits_u32(
                    w_f32_ov,
                    bits=eff_ov_bits,
                    group_size=group_size,
                    x_cal_f32=h_mat,
                    damp_ratio=gptq_damp_ratio,
                    drq_beta=drq_beta,
                )
                out[f"{prefix}.weight"] = qw
                out[f"{prefix}.scales"] = qs
                out[f"{prefix}.biases"] = qb
                quantized_modules.append(prefix)
                module_quant_meta[prefix] = {"group_size": int(group_size), "bits": eff_ov_bits}
                return out

    # 3a. QAT symmetric `q4_0` `g32` mode (`bits=4, group_size=32`, with `8-bit` PLE gate/proj & >=8-bit embed/lm_head)
    if (
        quant_mode == "qat_q4_0"
        and enable_quant
        and k.endswith(".weight")
        and len(t.shape) == 2
        and t.shape[1] % group_size == 0
        and t.dtype in _FLOAT_SAFETENSORS_DTYPES
    ):
        prefix = k[: -len(".weight")]
        if (
            is_ple_gate_or_proj_key(k)
            or (not allow_unsafe_low_bit_sensitive and is_sensitive_vocab_weight_key(k))
        ) and t.shape[1] % 4 == 0:
            qw, qs, qb = quantize_affine_8bit_u32(t.to_float32(), group_size=group_size)
            out[f"{prefix}.weight"] = qw
            out[f"{prefix}.scales"] = qs
            out[f"{prefix}.biases"] = qb
            quantized_modules.append(prefix)
            module_quant_meta[prefix] = {"group_size": int(group_size), "bits": 8}
            return out
        if t.shape[1] % 8 == 0:
            w_f32_q4 = _prepare_quantized_router_f32(
                k,
                t,
                bits=4,
                center_quantized_router=center_quantized_router,
                router_activation=router_activation,
                model_config=model_config,
                min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
                router_centering_receipts=router_centering_receipts,
            )
            qw, qs, qb = quantize_q4_0_sym_u32(w_f32_q4, group_size=group_size)
            out[f"{prefix}.weight"] = qw
            out[f"{prefix}.scales"] = qs
            out[f"{prefix}.biases"] = qb
            quantized_modules.append(prefix)
            module_quant_meta[prefix] = {"group_size": int(group_size), "bits": 4}
            return out

    # 3b. Quantize eligible 2D linear / embedding `.weight` matrices to 8-bit g64 affine
    is_quant_target = (
        quant_mode != "qat_q4_0"
        and quantize_non_mlp_8bit
        and k.endswith(".weight")
        and len(t.shape) == 2
        and t.shape[1] % group_size == 0
        and t.shape[1] % 4 == 0
        and t.dtype in _FLOAT_SAFETENSORS_DTYPES
    )
    if is_quant_target:
        prefix = k[: -len(".weight")]
        w_f32_q8 = _prepare_quantized_router_f32(
            k,
            t,
            bits=DEFAULT_BITS,
            center_quantized_router=center_quantized_router,
            router_activation=router_activation,
            model_config=model_config,
            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
            router_centering_receipts=router_centering_receipts,
        )
        qw, qs, qb = quantize_affine_8bit_u32(w_f32_q8, group_size=group_size)
        out[f"{prefix}.weight"] = qw
        out[f"{prefix}.scales"] = qs
        out[f"{prefix}.biases"] = qb
        quantized_modules.append(prefix)
        module_quant_meta[prefix] = {"group_size": int(group_size), "bits": DEFAULT_BITS}
        return out

    # 4. Norms, layer_scalar, or incompatible shapes remain unquantized (BF16 for floats)
    if t.dtype in ("F16", "F32", "F64"):
        t = array_to_raw_tensor(t.to_float32(), "BF16")
    out[k] = t
    unquantized_other_keys.append(k)
    return out


def _build_quantization_config(
    *,
    group_size: int,
    bits: int,
    quantized_modules: Sequence[str],
    module_quant_meta: dict[str, dict[str, int]] | None,
    bf16_mlp_keys: Sequence[str],
    unquantized_other_keys: Sequence[str],
) -> dict[str, Any]:
    """Emit global defaults + per-layer overrides keeping BF16 MLPs unquantized (`False`)."""
    qcfg: dict[str, Any] = {
        "group_size": int(group_size),
        "bits": int(bits),
        "mode": "affine",
    }
    for k in sorted(bf16_mlp_keys):
        prefix = k[: -len(".weight")] if k.endswith(".weight") else k
        qcfg[prefix] = False
    for k in sorted(unquantized_other_keys):
        if k.endswith(".weight") and (
            ".mlp." in k
            or ".self_attn." in k
            or ".per_layer_" in k
            or ".lm_head." in k
            or is_lm_head_key(k)
            or "embed_tokens" in k
            or is_moe_router_key(k)
        ):
            qcfg[k[: -len(".weight")]] = False
    meta_lookup = module_quant_meta or {}
    for prefix in sorted(quantized_modules):
        p_meta = meta_lookup.get(prefix)
        if p_meta is not None:
            qcfg[prefix] = {
                "group_size": int(p_meta["group_size"]),
                "bits": int(p_meta["bits"]),
            }
        else:
            qcfg[prefix] = {
                "group_size": int(group_size),
                "bits": int(bits),
            }
    return qcfg


def _atomic_publish_dir(staging_dir: Path, dst_dir: Path) -> None:
    """Atomically publish `staging_dir` to `dst_dir` with rollback if target exists."""
    if not dst_dir.exists():
        os.replace(staging_dir, dst_dir)
        return
    backup_dir = dst_dir.parent / f".{dst_dir.name}.backup.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    os.replace(dst_dir, backup_dir)
    try:
        os.replace(staging_dir, dst_dir)
    except Exception:
        if not dst_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, dst_dir)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def pack_checkpoint_tensors(
    raw_tensors: dict[str, RawTensor],
    *,
    strip_multimodal: bool = True,
    quantize_non_mlp_8bit: bool = True,
    keep_mlp_bf16: bool | None = None,
    group_size: int | None = None,
    quant_mode: str = "8bit_bf16_mlp",
    kept_old_ids: np.ndarray | None = None,
    full_vocab_size: int | None = None,
    materialize_pruned_lm_head: bool = False,
    module_bits_override: Mapping[str, int] | None = None,
    gptq_hessians: Mapping[str, np.ndarray] | None = None,
    gptq_damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    drq_beta: float = 0.0,
    allow_unsafe_low_bit_sensitive: bool = False,
    center_quantized_router: bool = True,
    center_router_for_bf16_output: bool = False,
    router_activation: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    min_router_common_mode_energy_frac: float | None = None,
) -> tuple[dict[str, RawTensor], PackReport]:
    """Transform a raw BF16/multi-dtype tensor dict into a stripped, packed dict."""
    if center_router_for_bf16_output and allow_unsafe_low_bit_sensitive:
        raise ValueError(
            "center_router_for_bf16_output=True cannot be combined with allow_unsafe_low_bit_sensitive=True."
        )
    eff_mode = _resolve_quant_mode(quant_mode, None)
    eff_gs = int(group_size) if group_size is not None else (32 if eff_mode == "qat_q4_0" else DEFAULT_GROUP_SIZE)
    eff_keep_mlp_bf16 = (False if eff_mode == "qat_q4_0" else True) if keep_mlp_bf16 is None else bool(keep_mlp_bf16)

    if strip_multimodal:
        working, strip_rep = strip_multimodal_tensors(raw_tensors)
    else:
        working = dict(raw_tensors)
        tot = sum(t.nbytes for t in working.values())
        strip_rep = StripReport(bytes_before=tot, bytes_after=tot, bytes_removed=0, kept_keys=sorted(working.keys()))

    inferred_vocab = full_vocab_size
    if inferred_vocab is None and kept_old_ids is not None:
        for k, t in working.items():
            if is_vocab_table_key(k) and t.shape:
                inferred_vocab = int(t.shape[0])
                break

    if kept_old_ids is not None and inferred_vocab is not None and len(kept_old_ids) > 0:
        max_id = int(np.max(kept_old_ids))
        if max_id >= inferred_vocab or int(np.min(kept_old_ids)) < 0:
            raise IndexError(f"kept_old_ids out of range [0, {inferred_vocab}): min={int(np.min(kept_old_ids))}, max={max_id}")

    has_explicit_lm_head = any(is_lm_head_key(k) for k in working)
    packed: dict[str, RawTensor] = {}
    quantized_modules: list[str] = []
    module_quant_meta: dict[str, dict[str, int]] = {}
    bf16_mlp_keys: list[str] = []
    unquantized_other_keys: list[str] = []
    remapped_vocab_keys: list[str] = []
    router_centering_receipts: dict[str, dict[str, Any]] = {}

    for k in sorted(working.keys()):
        t = working[k]
        transformed = _transform_kept_tensor(
            k,
            t,
            quant_mode=eff_mode,
            quantize_non_mlp_8bit=quantize_non_mlp_8bit,
            keep_mlp_bf16=eff_keep_mlp_bf16,
            group_size=eff_gs,
            kept_old_ids=kept_old_ids,
            inferred_vocab=inferred_vocab,
            quantized_modules=quantized_modules,
            module_quant_meta=module_quant_meta,
            bf16_mlp_keys=bf16_mlp_keys,
            unquantized_other_keys=unquantized_other_keys,
            remapped_vocab_keys=remapped_vocab_keys,
            module_bits_override=module_bits_override,
            gptq_hessians=gptq_hessians,
            gptq_damp_ratio=gptq_damp_ratio,
            drq_beta=drq_beta,
            allow_unsafe_low_bit_sensitive=allow_unsafe_low_bit_sensitive,
            center_quantized_router=center_quantized_router,
            center_router_for_bf16_output=center_router_for_bf16_output,
            router_activation=router_activation,
            model_config=model_config,
            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
            router_centering_receipts=router_centering_receipts,
        )
        packed.update(transformed)

        if materialize_pruned_lm_head and kept_old_ids is not None and not has_explicit_lm_head and k.endswith("embed_tokens.weight"):
            lm_key = _lm_head_key_for_embed(k)
            lm_items = _transform_kept_tensor(
                lm_key,
                t,
                quant_mode=eff_mode,
                quantize_non_mlp_8bit=quantize_non_mlp_8bit,
                keep_mlp_bf16=eff_keep_mlp_bf16,
                group_size=eff_gs,
                kept_old_ids=kept_old_ids,
                inferred_vocab=inferred_vocab,
                quantized_modules=quantized_modules,
                module_quant_meta=module_quant_meta,
                bf16_mlp_keys=bf16_mlp_keys,
                unquantized_other_keys=unquantized_other_keys,
                remapped_vocab_keys=remapped_vocab_keys,
                module_bits_override=module_bits_override,
                gptq_hessians=gptq_hessians,
                gptq_damp_ratio=gptq_damp_ratio,
                drq_beta=drq_beta,
                allow_unsafe_low_bit_sensitive=allow_unsafe_low_bit_sensitive,
                center_quantized_router=center_quantized_router,
                center_router_for_bf16_output=center_router_for_bf16_output,
                router_activation=router_activation,
                model_config=model_config,
                min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
                router_centering_receipts=router_centering_receipts,
            )
            packed.update(lm_items)

    report = PackReport(
        strip_report=strip_rep,
        quantized_modules=quantized_modules,
        bf16_mlp_keys=bf16_mlp_keys,
        unquantized_other_keys=unquantized_other_keys,
        remapped_vocab_keys=remapped_vocab_keys,
        vocab_out_size=(int(len(kept_old_ids)) if kept_old_ids is not None else None),
        quant_mode=eff_mode,
        module_quant_meta=module_quant_meta,
        router_centering_receipts=router_centering_receipts,
    )
    return packed, report


def load_allocation_json(path: str | Path) -> dict[str, int]:
    """Load per-module mixed-bit allocation JSON (`{module: bits}` or `{"module_bits": {...}}`, `bits in {3, 4, 6, 8}`)."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("module_bits"), dict):
        raw_map = obj["module_bits"]
    elif isinstance(obj, dict):
        raw_map = obj
    else:
        raise ValueError(f"Expected JSON object in allocation file {path}")
    out: dict[str, int] = {}
    for k, v in raw_map.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        bits = int(v)
        if bits not in (3, 4, 6, 8):
            raise ValueError(f"Unsupported bitwidth {bits} for {k!r} in {path}; expected 3, 4, 6, or 8")
        out[str(k)] = bits
    return out


def pack_checkpoint_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    strip_multimodal: bool = True,
    quantize_non_mlp_8bit: bool = True,
    keep_mlp_bf16: bool | None = None,
    group_size: int | None = None,
    quant_mode: str = "auto",
    ple_sidecar_int8: bool = False,
    ple_sidecar_scale_mode: str = "g64_sym_fp16",
    ple_asym_tail_bits: int | None = None,
    ple_split_layer: int | None = None,
    ple_tier_profile: str | None = None,
    kept_old_ids: Sequence[int] | np.ndarray | None = None,
    vocab_remap_npz: str | Path | None = None,
    vocab_out: int | None = DEFAULT_KEPT_VOCAB_SIZE,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    prune_multimodal_config: bool = True,
    materialize_pruned_lm_head: bool = False,
    extra_files: Sequence[str] = (),
    module_bits_override: Mapping[str, int] | None = None,
    allocation_json: str | Path | None = None,
    gptq_hessians: Mapping[str, np.ndarray] | None = None,
    gptq_sequential: bool = False,
    gptq_damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    qep_alpha: float = 0.25,
    drq_beta: float = 0.0,
    cal_prompts_json: str | Path | None = None,
    prequantized_modules: Mapping[str, tuple[RawTensor, RawTensor, RawTensor, int]] | None = None,
    allow_unsafe_low_bit_sensitive: bool = False,
    center_quantized_router: bool = True,
    center_router_for_bf16_output: bool = False,
    router_activation: str | None = None,
    min_router_common_mode_energy_frac: float | None = None,
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> PackReport:
    """Stream-pack a safetensors checkpoint shard-by-shard with atomic staging & provenance manifest."""
    if center_router_for_bf16_output and allow_unsafe_low_bit_sensitive:
        raise ValueError(
            "center_router_for_bf16_output=True cannot be combined with allow_unsafe_low_bit_sensitive=True."
        )
    sdir = Path(src_dir)
    ddir = Path(dst_dir)

    eff_mode = _resolve_quant_mode(quant_mode, sdir)
    eff_gs = int(group_size) if group_size is not None else (32 if eff_mode == "qat_q4_0" else DEFAULT_GROUP_SIZE)
    eff_bits = 4 if eff_mode == "qat_q4_0" else DEFAULT_BITS
    eff_keep_mlp_bf16 = (False if eff_mode == "qat_q4_0" else True) if keep_mlp_bf16 is None else bool(keep_mlp_bf16)
    enable_quant = bool(quantize_non_mlp_8bit) if eff_mode != "qat_q4_0" else True

    eff_bits_override: dict[str, int] = {}
    if allocation_json is not None:
        eff_bits_override.update(load_allocation_json(allocation_json))
    if module_bits_override is not None:
        eff_bits_override.update({str(k): int(v) for k, v in module_bits_override.items()})
    bits_override_arg: Mapping[str, int] | None = eff_bits_override if eff_bits_override else None
    if gptq_sequential and not (0.0 <= float(qep_alpha) <= 1.0):
        raise ValueError(f"qep_alpha must be in [0, 1], got {qep_alpha}")
    if ple_asym_tail_bits is not None and int(ple_asym_tail_bits) not in (3, 4):
        raise ValueError(f"ple_asym_tail_bits must be 3 or 4, got {ple_asym_tail_bits}")
    if ple_tier_profile is not None and ple_sidecar_int8:
        raise ValueError("ple_tier_profile cannot be combined with ple_sidecar_int8")
    if ple_tier_profile is not None and ple_asym_tail_bits is not None:
        raise ValueError("ple_tier_profile cannot be combined with explicit ple_asym_tail_bits")
    if isinstance(min_free_mem_gib, bool):
        raise ValueError(
            f"min_free_mem_gib must be a finite float >= 0.0 or None, not bool ({min_free_mem_gib!r})"
        )

    with optional_locked_swap_window(
        lock_path,
        label="fast_gemma4_pack",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ) as lock_info:
        return _pack_checkpoint_dir_guarded(
            sdir=sdir,
            ddir=ddir,
            strip_multimodal=strip_multimodal,
            eff_mode=eff_mode,
            eff_gs=eff_gs,
            eff_bits=eff_bits,
            eff_keep_mlp_bf16=eff_keep_mlp_bf16,
            enable_quant=enable_quant,
            ple_sidecar_int8=ple_sidecar_int8,
            ple_sidecar_scale_mode=ple_sidecar_scale_mode,
            ple_asym_tail_bits=ple_asym_tail_bits,
            ple_split_layer=ple_split_layer,
            ple_tier_profile=ple_tier_profile,
            kept_old_ids=kept_old_ids,
            vocab_remap_npz=vocab_remap_npz,
            vocab_out=vocab_out,
            max_shard_bytes=max_shard_bytes,
            prune_multimodal_config=prune_multimodal_config,
            materialize_pruned_lm_head=materialize_pruned_lm_head,
            extra_files=extra_files,
            eff_bits_override=eff_bits_override,
            bits_override_arg=bits_override_arg,
            allocation_json=allocation_json,
            gptq_hessians=gptq_hessians,
            gptq_sequential=gptq_sequential,
            gptq_damp_ratio=gptq_damp_ratio,
            qep_alpha=qep_alpha,
            drq_beta=drq_beta,
            cal_prompts_json=cal_prompts_json,
            prequantized_modules=prequantized_modules,
            allow_unsafe_low_bit_sensitive=allow_unsafe_low_bit_sensitive,
            center_quantized_router=center_quantized_router,
            center_router_for_bf16_output=center_router_for_bf16_output,
            router_activation=router_activation,
            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
            lock_info=lock_info,
        )


def _pack_checkpoint_dir_guarded(
    *,
    sdir: Path,
    ddir: Path,
    strip_multimodal: bool,
    eff_mode: str,
    eff_gs: int,
    eff_bits: int,
    eff_keep_mlp_bf16: bool,
    enable_quant: bool,
    ple_sidecar_int8: bool,
    ple_sidecar_scale_mode: str,
    ple_asym_tail_bits: int | None,
    ple_split_layer: int | None,
    ple_tier_profile: str | None,
    kept_old_ids: Sequence[int] | np.ndarray | None,
    vocab_remap_npz: str | Path | None,
    vocab_out: int | None,
    max_shard_bytes: int,
    prune_multimodal_config: bool,
    materialize_pruned_lm_head: bool,
    extra_files: Sequence[str],
    eff_bits_override: dict[str, int],
    bits_override_arg: Mapping[str, int] | None,
    allocation_json: str | Path | None,
    gptq_hessians: Mapping[str, np.ndarray] | None,
    gptq_sequential: bool,
    gptq_damp_ratio: float,
    qep_alpha: float,
    drq_beta: float,
    cal_prompts_json: str | Path | None,
    prequantized_modules: Mapping[str, tuple[RawTensor, RawTensor, RawTensor, int]] | None,
    allow_unsafe_low_bit_sensitive: bool,
    center_quantized_router: bool,
    center_router_for_bf16_output: bool,
    router_activation: str | None,
    min_router_common_mode_energy_frac: float | None,
    lock_info: Any,
) -> PackReport:
    ddir.parent.mkdir(parents=True, exist_ok=True)

    cfg_src = sdir / "config.json"
    cfg: dict[str, Any] | None = None
    cfg_sha256: str | None = None
    if cfg_src.exists():
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        cfg_sha256 = _sha256_file(cfg_src)
        _validate_source_config(cfg, enable_quant=enable_quant)

    # Resolve tiered (`fs-w6xi`, 35L E2B) or asymmetric split (`fs-ih24`) PLE policy from config
    eff_ple_tier_spec: dict[str, Any] | None = None
    eff_ple_split_layer: int | None = None
    eff_ple_asym_tail_bits: int | None = int(ple_asym_tail_bits) if ple_asym_tail_bits is not None else None
    eff_ple_dim: int = 0
    if ple_tier_profile is not None or eff_ple_asym_tail_bits is not None:
        tcfg_src = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
        eff_ple_dim = int(tcfg_src.get("hidden_size_per_layer_input") or 256)
        n_l_src = int(tcfg_src.get("num_hidden_layers") or 0)
        n_shared_src = int(tcfg_src.get("num_kv_shared_layers") or 0)
        first_shared_src = (n_l_src - n_shared_src) if n_l_src > n_shared_src > 0 else 0
        if ple_tier_profile is not None:
            eff_ple_tier_spec = resolve_ple_tier_profile(
                ple_tier_profile,
                num_layers=n_l_src,
                first_kv_shared=first_shared_src,
                ple_dim=eff_ple_dim,
            )
            if eff_ple_tier_spec is None and first_shared_src > 0:
                # Non-35-layer Gemma-4 (e.g. E4B/12B/31B) cleanly falls back to fs-ih24 split PLE
                eff_ple_asym_tail_bits = 4
                eff_ple_split_layer = int(ple_split_layer) if ple_split_layer is not None else first_shared_src
        if eff_ple_tier_spec is None and eff_ple_asym_tail_bits is not None:
            if ple_split_layer is not None:
                eff_ple_split_layer = int(ple_split_layer)
            elif first_shared_src > 0:
                eff_ple_split_layer = first_shared_src
            else:
                raise ValueError("ple_asym_tail_bits requires config num_hidden_layers/num_kv_shared_layers or explicit --ple-split-layer")

    # End-to-end MixQuant/QEP sequential calibration runner (`fs-m8nv`): lazy MLX import ONLY on real checkpoints
    eff_prequant: dict[str, tuple[RawTensor, RawTensor, RawTensor, int]] = dict(prequantized_modules or {})
    gptq_seq_summary: dict[str, Any] | None = None
    if (
        gptq_sequential
        and not eff_prequant
        and gptq_hessians is None
        and (sdir / "tokenizer.json").is_file()
        and isinstance(cfg, dict)
        and "num_hidden_layers" in cfg.get("text_config", cfg)
    ):
        from .gptq_calibrate import calibrate_gemma4_gptq_sequential, load_cal_prompts

        eff_prequant, gptq_seq_summary = calibrate_gemma4_gptq_sequential(
            sdir,
            module_bits_override=bits_override_arg,
            default_bits=3,
            group_size=eff_gs,
            qep_alpha=qep_alpha,
            damp_ratio=gptq_damp_ratio,
            drq_beta=drq_beta,
            prompts=load_cal_prompts(cal_prompts_json),
        )

    # Pre-validate all kept headers before allocating staging artifacts
    hdr_meta = inspect_safetensors_headers(sdir)
    kept_headers: dict[str, dict[str, Any]] = {}
    for k, info in hdr_meta.items():
        if strip_multimodal and is_multimodal_key(k) is not None:
            continue
        _validate_source_tensor_meta(k, str(info["dtype"]), enable_quant=enable_quant)
        kept_headers[k] = info

    tok_json = sdir / "tokenizer.json"
    remap_ids = load_kept_old_ids(
        kept_old_ids=kept_old_ids,
        vocab_remap_npz=vocab_remap_npz,
        tokenizer_json=(tok_json if tok_json.exists() and vocab_out is not None and vocab_remap_npz is None and kept_old_ids is None else None),
        vocab_out=vocab_out,
    )

    inferred_vocab: int | None = None
    for k, info in kept_headers.items():
        if is_vocab_table_key(k) and info["shape"]:
            inferred_vocab = int(info["shape"][0])
            break
    if remap_ids is not None and inferred_vocab is not None and len(remap_ids) > 0:
        max_id = int(np.max(remap_ids))
        if max_id >= inferred_vocab or int(np.min(remap_ids)) < 0:
            raise IndexError(f"kept_old_ids out of range [0, {inferred_vocab}): max={max_id}")

    has_explicit_lm_head = any(is_lm_head_key(k) for k in kept_headers)
    shard_names = _list_shard_names(sdir)

    staging_dir = ddir.parent / f".{ddir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Streaming bookkeeping & shard writer
        bytes_before = 0
        bytes_removed = 0
        removed_keys: list[str] = []
        kept_keys: list[str] = []
        by_prefix: dict[str, int] = {}

        quantized_modules: list[str] = []
        module_quant_meta: dict[str, dict[str, int]] = {}
        bf16_mlp_keys: list[str] = []
        unquantized_other_keys: list[str] = []
        remapped_vocab_keys: list[str] = []
        router_centering_receipts: dict[str, dict[str, Any]] = {}
        ple_sidecar_meta_name: str | None = None
        ple_split_meta: dict[str, int] | None = None
        ple_tiered_meta: dict[str, Any] | None = None

        merged_meta: dict[str, str] = {}
        part_files: list[tuple[str, list[str], int]] = []
        cur_shard: dict[str, RawTensor] = {}
        cur_bytes = 0
        output_total_bytes = 0

        def _flush_cur_shard() -> None:
            nonlocal cur_shard, cur_bytes, output_total_bytes
            if not cur_shard:
                return
            part_name = f".part-{len(part_files) + 1:05d}.safetensors"
            meta_out = dict(merged_meta)
            meta_out["format"] = meta_out.get("format", "mlx")
            write_safetensors_file(staging_dir / part_name, cur_shard, metadata=meta_out)
            part_files.append((part_name, sorted(cur_shard.keys()), cur_bytes))
            output_total_bytes += cur_bytes
            cur_shard = {}
            cur_bytes = 0

        for sname in shard_names:
            shard_tensors, shard_meta = load_safetensors_file(sdir / sname)
            merged_meta.update(shard_meta)
            for k in sorted(shard_tensors.keys()):
                t = shard_tensors[k]
                nb = t.nbytes
                bytes_before += nb
                matched_mm = is_multimodal_key(k) if strip_multimodal else None
                if matched_mm is not None:
                    removed_keys.append(k)
                    bytes_removed += nb
                    by_prefix[matched_mm] = by_prefix.get(matched_mm, 0) + nb
                    continue

                if ple_sidecar_int8 and is_ple_table_key(k):
                    kept_keys.append(k)
                    ple_sidecar_meta_name = write_ple_int8_sidecar(
                        staging_dir,
                        t.to_float32(),
                        scale_mode=ple_sidecar_scale_mode,
                        group_size=eff_gs,
                    )
                    continue

                if eff_ple_tier_spec is not None and is_ple_table_key(k):
                    kept_keys.append(k)
                    ple_tensors, ple_qmeta, ple_tiered_meta = pack_tiered_ple_tensors(
                        k,
                        t,
                        tier_spec=eff_ple_tier_spec,
                        ple_dim=int(eff_ple_dim),
                    )
                    for pm_k, pm_v in ple_qmeta.items():
                        quantized_modules.append(pm_k)
                        module_quant_meta[pm_k] = pm_v
                    add_bytes = sum(vt.nbytes for vt in ple_tensors.values())
                    if cur_shard and (cur_bytes + add_bytes) > max_shard_bytes:
                        _flush_cur_shard()
                    cur_shard.update(ple_tensors)
                    cur_bytes += add_bytes
                    continue

                if eff_ple_asym_tail_bits is not None and eff_ple_split_layer is not None and is_ple_table_key(k):
                    kept_keys.append(k)
                    split_cols = int(eff_ple_split_layer) * int(eff_ple_dim)
                    ple_tensors, ple_qmeta = pack_asymmetric_ple_tensors(
                        k,
                        t,
                        split_cols=split_cols,
                        head_bits=8,
                        tail_bits=int(eff_ple_asym_tail_bits),
                        group_size=eff_gs,
                    )
                    for pm_k, pm_v in ple_qmeta.items():
                        quantized_modules.append(pm_k)
                        module_quant_meta[pm_k] = pm_v
                    ple_split_meta = {
                        "split_layer": int(eff_ple_split_layer),
                        "head_bits": 8,
                        "tail_bits": int(eff_ple_asym_tail_bits),
                        "group_size": int(eff_gs),
                    }
                    add_bytes = sum(vt.nbytes for vt in ple_tensors.values())
                    if cur_shard and (cur_bytes + add_bytes) > max_shard_bytes:
                        _flush_cur_shard()
                    cur_shard.update(ple_tensors)
                    cur_bytes += add_bytes
                    continue

                if k.endswith(".weight") and k[: -len(".weight")] in eff_prequant:
                    mod_p = k[: -len(".weight")]
                    pw, ps, pb, pbits = eff_prequant[mod_p]
                    if not allow_unsafe_low_bit_sensitive:
                        if is_moe_router_key(k):
                            raise ValueError(
                                f"Refusing prequantized MoE router '{k}' ({pbits}-bit); keep >= BF16 "
                                "or pass allow_unsafe_low_bit_sensitive=True."
                            )
                        if is_sensitive_vocab_weight_key(k) and int(pbits) < 8:
                            raise ValueError(
                                f"Refusing <8-bit prequantized vocab weight '{k}' ({pbits}-bit); "
                                "require >= 8-bit or pass allow_unsafe_low_bit_sensitive=True."
                            )
                    kept_keys.append(k)
                    quantized_modules.append(mod_p)
                    module_quant_meta[mod_p] = {"bits": int(pbits), "group_size": int(eff_gs)}
                    item_map = {f"{mod_p}.weight": pw, f"{mod_p}.scales": ps, f"{mod_p}.biases": pb}
                    add_bytes = sum(vt.nbytes for vt in item_map.values())
                    if cur_shard and (cur_bytes + add_bytes) > max_shard_bytes:
                        _flush_cur_shard()
                    cur_shard.update(item_map)
                    cur_bytes += add_bytes
                    continue

                kept_keys.append(k)
                transformed = _transform_kept_tensor(
                    k,
                    t,
                    quant_mode=eff_mode,
                    quantize_non_mlp_8bit=enable_quant,
                    keep_mlp_bf16=eff_keep_mlp_bf16,
                    group_size=eff_gs,
                    kept_old_ids=remap_ids,
                    inferred_vocab=inferred_vocab,
                    quantized_modules=quantized_modules,
                    module_quant_meta=module_quant_meta,
                    bf16_mlp_keys=bf16_mlp_keys,
                    unquantized_other_keys=unquantized_other_keys,
                    remapped_vocab_keys=remapped_vocab_keys,
                    module_bits_override=bits_override_arg,
                    gptq_hessians=gptq_hessians,
                    gptq_damp_ratio=gptq_damp_ratio,
                    drq_beta=drq_beta,
                    allow_unsafe_low_bit_sensitive=allow_unsafe_low_bit_sensitive,
                    center_quantized_router=center_quantized_router,
                    center_router_for_bf16_output=center_router_for_bf16_output,
                    router_activation=router_activation,
                    model_config=cfg,
                    min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
                    router_centering_receipts=router_centering_receipts,
                )

                items_list: list[dict[str, RawTensor]] = [transformed]
                if materialize_pruned_lm_head and remap_ids is not None and not has_explicit_lm_head and k.endswith("embed_tokens.weight"):
                    lm_key = _lm_head_key_for_embed(k)
                    items_list.append(
                        _transform_kept_tensor(
                            lm_key,
                            t,
                            quant_mode=eff_mode,
                            quantize_non_mlp_8bit=enable_quant,
                            keep_mlp_bf16=eff_keep_mlp_bf16,
                            group_size=eff_gs,
                            kept_old_ids=remap_ids,
                            inferred_vocab=inferred_vocab,
                            quantized_modules=quantized_modules,
                            module_quant_meta=module_quant_meta,
                            bf16_mlp_keys=bf16_mlp_keys,
                            unquantized_other_keys=unquantized_other_keys,
                            remapped_vocab_keys=remapped_vocab_keys,
                            module_bits_override=bits_override_arg,
                            gptq_hessians=gptq_hessians,
                            gptq_damp_ratio=gptq_damp_ratio,
                            drq_beta=drq_beta,
                            allow_unsafe_low_bit_sensitive=allow_unsafe_low_bit_sensitive,
                            center_quantized_router=center_quantized_router,
                            center_router_for_bf16_output=center_router_for_bf16_output,
                            router_activation=router_activation,
                            model_config=cfg,
                            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
                            router_centering_receipts=router_centering_receipts,
                        )
                    )

                for item_map in items_list:
                    add_bytes = sum(vt.nbytes for vt in item_map.values())
                    if cur_shard and (cur_bytes + add_bytes) > max_shard_bytes:
                        _flush_cur_shard()
                    cur_shard.update(item_map)
                    cur_bytes += add_bytes

            del shard_tensors

        _flush_cur_shard()

        # Finalize canonical shard filenames inside staging_dir & record index + SHA-256
        n_shards = len(part_files)
        output_shards: list[str] = []
        weight_map: dict[str, str] = {}
        shard_sha256s: dict[str, str] = {}
        for idx_s, (part_name, skeys, _) in enumerate(part_files, start=1):
            final_name = "model.safetensors" if n_shards == 1 else f"model-{idx_s:05d}-of-{n_shards:05d}.safetensors"
            final_path = staging_dir / final_name
            os.replace(staging_dir / part_name, final_path)
            output_shards.append(final_name)
            shard_sha256s[final_name] = _sha256_file(final_path)
            for sk in skeys:
                weight_map[sk] = final_name

        idx_obj = {
            "metadata": {"total_size": int(output_total_bytes)},
            "weight_map": {k: weight_map[k] for k in sorted(weight_map.keys())},
        }
        (staging_dir / "model.safetensors.index.json").write_text(
            json.dumps(idx_obj, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        strip_rep = StripReport(
            bytes_before=bytes_before,
            bytes_after=bytes_before - bytes_removed,
            bytes_removed=bytes_removed,
            removed_keys=removed_keys,
            kept_keys=kept_keys,
            bytes_by_prefix=by_prefix,
        )
        report = PackReport(
            strip_report=strip_rep,
            quantized_modules=quantized_modules,
            bf16_mlp_keys=bf16_mlp_keys,
            unquantized_other_keys=unquantized_other_keys,
            remapped_vocab_keys=remapped_vocab_keys,
            vocab_out_size=(int(len(remap_ids)) if remap_ids is not None else None),
            output_shards=output_shards,
            output_total_bytes=output_total_bytes,
            provenance_path="provenance.json",
            quant_mode=eff_mode,
            module_quant_meta=module_quant_meta,
            ple_sidecar_path=ple_sidecar_meta_name,
            ple_tiered_meta=ple_tiered_meta,
            router_centering_receipts=router_centering_receipts,
        )

        # Write config.json preserving full input-embedding `vocab_size` (for tokenizer parity)
        # while emitting per-layer quantization metadata.
        cfg_out_obj: dict[str, Any] | None = None
        if cfg is not None:
            cfg_out_obj = json.loads(json.dumps(cfg))
            if prune_multimodal_config and strip_multimodal:
                for mk in ("vision_config", "audio_config"):
                    cfg_out_obj.pop(mk, None)
            if enable_quant:
                qcfg = _build_quantization_config(
                    group_size=eff_gs,
                    bits=eff_bits,
                    quantized_modules=quantized_modules,
                    module_quant_meta=module_quant_meta,
                    bf16_mlp_keys=bf16_mlp_keys,
                    unquantized_other_keys=unquantized_other_keys,
                )
                cfg_out_obj["quantization"] = qcfg
                cfg_out_obj.pop("quantization_config", None)
            else:
                cfg_out_obj.pop("quantization", None)
                cfg_out_obj.pop("quantization_config", None)
            if ple_sidecar_meta_name is not None:
                cfg_out_obj["ple_sidecar"] = ple_sidecar_meta_name
            if ple_split_meta is not None:
                cfg_out_obj["ple_split"] = ple_split_meta
            if ple_tiered_meta is not None:
                cfg_out_obj["ple_tiered"] = ple_tiered_meta
            if materialize_pruned_lm_head and not has_explicit_lm_head and remap_ids is not None:
                cfg_out_obj["tie_word_embeddings"] = False
                if isinstance(cfg_out_obj.get("text_config"), dict):
                    cfg_out_obj["text_config"]["tie_word_embeddings"] = False
            (staging_dir / "config.json").write_text(
                json.dumps(cfg_out_obj, indent=4, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if remap_ids is not None:
            np.savez(staging_dir / "vocab_remap.npz", kept_old_ids=remap_ids, old_ids=remap_ids)

        base_extras = (
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        )
        for extra_name in dict.fromkeys((*base_extras, *extra_files)):
            src_extra = sdir / extra_name
            if src_extra.exists():
                shutil.copy2(src_extra, staging_dir / Path(extra_name).name)

        provenance = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_dir": str(sdir),
            "source_shards": shard_names,
            "source_config_sha256": cfg_sha256,
            "quantization_policy": {
                "enabled": bool(enable_quant),
                "quant_mode": eff_mode,
                "bits": eff_bits if enable_quant else None,
                "group_size": int(eff_gs) if enable_quant else None,
                "mode": "affine" if enable_quant else None,
                "keep_mlp_bf16": bool(eff_keep_mlp_bf16),
                "allow_unsafe_low_bit_sensitive": bool(allow_unsafe_low_bit_sensitive),
                "center_quantized_router": bool(center_quantized_router),
                "center_router_for_bf16_output": bool(center_router_for_bf16_output),
                "router_centering_applied_count": sum(
                    1 for rec in router_centering_receipts.values() if rec.get("applied")
                ),
                "router_centering_receipts": router_centering_receipts,
                "ple_sidecar": ple_sidecar_meta_name,
                "ple_sidecar_scale_mode": (ple_sidecar_scale_mode if ple_sidecar_meta_name is not None else None),
                "ple_split": ple_split_meta,
                "ple_tiered": ple_tiered_meta,
                "allocation_json": (str(allocation_json) if allocation_json is not None else None),
                "module_bits_override_count": len(eff_bits_override),
                "gptq_sequential": bool(gptq_sequential),
                "gptq_sequential_summary": gptq_seq_summary,
                "gptq_damp_ratio": float(gptq_damp_ratio),
                "qep_alpha": float(qep_alpha) if gptq_sequential else 0.0,
                "drq_beta": float(drq_beta),
                "quantized_module_count": len(quantized_modules),
                "bf16_mlp_count": len(bf16_mlp_keys),
                "unquantized_other_count": len(unquantized_other_keys),
            },
            "vocab_policy": {
                "input_embeddings_full_rows_preserved": True,
                "full_vocab_size": inferred_vocab,
                "lm_head_vocab_out": report.vocab_out_size,
                "remapped_lm_head_keys": remapped_vocab_keys,
                "materialize_pruned_lm_head": bool(materialize_pruned_lm_head),
            },
            "strip_summary": {
                "strip_multimodal": bool(strip_multimodal),
                "bytes_before": strip_rep.bytes_before,
                "bytes_removed": strip_rep.bytes_removed,
                "bytes_after": strip_rep.bytes_after,
                "bytes_by_prefix": strip_rep.bytes_by_prefix,
                "removed_key_count": len(strip_rep.removed_keys),
            },
            "output_shards": output_shards,
            "output_total_bytes": output_total_bytes,
            "shard_sha256": shard_sha256s,
        }
        final_lock_telemetry = lock_info.finalize() if lock_info is not None else None
        if final_lock_telemetry is not None:
            report.lock_telemetry = final_lock_telemetry
            provenance["lock_telemetry"] = final_lock_telemetry
        (staging_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        _atomic_publish_dir(staging_dir, ddir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return report


def reload_and_dequantize_dir_cpu(ckpt_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, RawTensor], dict[str, Any]]:
    """Pure-CPU reload helper unpacking `U32` `affine` (`2`/`4`/`8`-bit) -> `float32` alongside raw tensors."""
    cdir = Path(ckpt_dir)
    raw, _, _ = load_safetensors_dir(cdir)
    cfg = json.loads((cdir / "config.json").read_text(encoding="utf-8")) if (cdir / "config.json").exists() else {}
    qcfg = cfg.get("quantization", {}) if isinstance(cfg.get("quantization"), dict) else {}
    default_gs = int(qcfg.get("group_size", DEFAULT_GROUP_SIZE))
    default_bits = int(qcfg.get("bits", DEFAULT_BITS))

    deq: dict[str, np.ndarray] = {}
    for k, t in raw.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        if k.endswith(".weight"):
            prefix = k[: -len(".weight")]
            s_key = f"{prefix}.scales"
            b_key = f"{prefix}.biases"
            if s_key in raw:
                raw_meta = qcfg.get(prefix, {})
                meta = raw_meta if isinstance(raw_meta, dict) else {}
                gs = int(meta.get("group_size", default_gs))
                bits = int(meta.get("bits", default_bits))
                deq[k] = dequantize_affine_u32(t, raw[s_key], raw.get(b_key), bits=bits, group_size=gs)
                continue
        deq[k] = t.to_float32()
    return deq, raw, cfg


def _parse_nonneg_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {raw!r}")
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-CPU Gemma-4 Checkpoint Packager & Multimodal Stripper")
    parser.add_argument("src_dir", type=Path, help="Input safetensors checkpoint directory")
    parser.add_argument("dst_dir", nargs="?", type=Path, default=None, help="Output packed directory (omit for --inspect-only)")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect headers & multimodal bytes only")
    parser.add_argument("--vocab-remap-npz", type=Path, default=None)
    parser.add_argument("--vocab-out", type=int, default=DEFAULT_KEPT_VOCAB_SIZE)
    parser.add_argument("--no-vocab-remap", action="store_true")
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument(
        "--quant-mode",
        choices=("auto", "8bit_bf16_mlp", "qat_q4_0"),
        default="auto",
        help="Quantization policy ('auto' selects qat_q4_0 for *-qat-q4_0-* checkpoints)",
    )
    parser.add_argument("--qat-q4-0", action="store_true", help="Alias for --quant-mode qat_q4_0")
    parser.add_argument("--ple-sidecar-int8", action="store_true", help="Emit clean-page mmap INT8 embed_tokens_per_layer sidecar")
    parser.add_argument(
        "--ple-sidecar-scale-mode",
        choices=("g64_sym_fp16", "per_row_fp16"),
        default="g64_sym_fp16",
        help="INT8 PLE sidecar scale granularity (default: g64_sym_fp16, 42x lower Cat-4 KL than per_row_fp16)",
    )
    parser.add_argument(
        "--ple-asym-tail-bits",
        type=int,
        choices=(3, 4),
        default=None,
        help="Split GPU-resident PLE into L0..(split-1) I8-g64 + L(split)..end Q3/Q4-g64 (saves 500-660 MiB vs INT8)",
    )
    parser.add_argument(
        "--ple-split-layer",
        type=int,
        default=None,
        help="Override asymmetric PLE split layer (default: first_kv_shared from config.json)",
    )
    parser.add_argument(
        "--ple-tier-profile",
        choices=("auto", *sorted(PLE_TIER_PROFILES.keys())),
        default=None,
        help="Pack importance-ranked EarlyExit14-invariant tiered GPU-resident PLE (fs-w6xi; falls back to split PLE on non-35L models)",
    )
    parser.add_argument(
        "--allocation-json",
        type=Path,
        default=None,
        help="Per-module mixed-bit allocation JSON ({module_key: bits} or {'module_bits': {...}}, bits in {3, 4, 8})",
    )
    parser.add_argument(
        "--gptq-sequential",
        action="store_true",
        help="Run MixQuant/QEP sequential quantized-upstream GPTQ propagation (fs-9q0e, fs-m8nv)",
    )
    parser.add_argument(
        "--cal-prompts-json",
        type=Path,
        default=None,
        help="Optional JSON/JSONL calibration prompts for --gptq-sequential (default: built-in 16-prompt 4-domain set)",
    )
    parser.add_argument(
        "--qep-alpha",
        type=float,
        default=0.25,
        help="Damped MixQuant/QEP cross-layer error compensation strength in [0, 1] (default: 0.25)",
    )
    parser.add_argument(
        "--gptq-damp-ratio",
        type=float,
        default=DEFAULT_GPTQ_DAMP_RATIO,
        help=f"GPTQ Hessian ridge damping ratio >= 0.0 (default: {DEFAULT_GPTQ_DAMP_RATIO:.2f}, fs-s7j4)",
    )
    parser.add_argument(
        "--drq-beta",
        type=float,
        default=0.0,
        help="Optional DRQ OOD-robust Hessian diagonal smoothing in [0, 1) (default: 0.0)",
    )
    parser.add_argument(
        "--allow-unsafe-low-bit-sensitive",
        action="store_true",
        help="Explicitly override >=BF16 MoE router and >=8-bit embed_tokens/lm_head precision guards",
    )
    parser.add_argument(
        "--extra-file",
        action="append",
        default=[],
        help="Optional sidecar file inside src_dir to copy into dst_dir (repeatable)",
    )
    parser.add_argument(
        "--lock-path",
        default=None,
        help="Optional exclusive flock path wrapped with post-lock swap telemetry (fs-7c1l)",
    )
    parser.add_argument(
        "--min-free-mem-gib",
        type=_parse_nonneg_float,
        default=None,
        help="Optional pre-load minimum available host UMA memory in GiB required before loading weights (0 disables)",
    )
    args = parser.parse_args(argv)

    if args.inspect_only or args.dst_dir is None:
        hdrs = inspect_safetensors_headers(args.src_dir)
        tot = sum(v["nbytes"] for v in hdrs.values())
        mm = sum(v["nbytes"] for k, v in hdrs.items() if is_multimodal_key(k) is not None)
        print(f"Total tensors={len(hdrs)} bytes={tot:,} ({tot / 1024**3:.3f} GiB) | multimodal={mm:,} ({mm / 1024**3:.3f} GiB)")
        return 0

    eff_qmode = "qat_q4_0" if args.qat_q4_0 else args.quant_mode
    try:
        rep = pack_checkpoint_dir(
            args.src_dir,
            args.dst_dir,
            quantize_non_mlp_8bit=not args.no_quantize,
            quant_mode=eff_qmode,
            ple_sidecar_int8=args.ple_sidecar_int8,
            ple_sidecar_scale_mode=args.ple_sidecar_scale_mode,
            ple_asym_tail_bits=args.ple_asym_tail_bits,
            ple_split_layer=args.ple_split_layer,
            ple_tier_profile=args.ple_tier_profile,
            vocab_remap_npz=args.vocab_remap_npz,
            vocab_out=None if args.no_vocab_remap else args.vocab_out,
            extra_files=args.extra_file,
            allocation_json=args.allocation_json,
            gptq_sequential=args.gptq_sequential,
            gptq_damp_ratio=args.gptq_damp_ratio,
            cal_prompts_json=args.cal_prompts_json,
            qep_alpha=args.qep_alpha,
            drq_beta=args.drq_beta,
            allow_unsafe_low_bit_sensitive=bool(args.allow_unsafe_low_bit_sensitive),
            lock_path=args.lock_path,
            min_free_mem_gib=args.min_free_mem_gib,
        )
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    print(
        f"Packed -> {args.dst_dir}: mode={rep.quant_mode}, shards={rep.output_shards}, bytes={rep.output_total_bytes:,}, "
        f"stripped={rep.strip_report.bytes_removed:,} ({rep.strip_report.gib_removed:.3f} GiB), "
        f"quant_modules={len(rep.quantized_modules)}, bf16_mlps={len(rep.bf16_mlp_keys)}, vocab_out={rep.vocab_out_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
