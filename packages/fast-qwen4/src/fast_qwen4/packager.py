"""Streaming offline `oQ3.25e` Zipf-KKT mixed-bit checkpoint packager for Qwen4 (`fs-oskt`).

Converts a uniform `Q4_g64` (e.g. `Qwen4-35B-A3B-oQ4e-mtp`) or dense `BF16`/`FP16` Qwen4
checkpoint into a resident offline-permuted `[0, n_hot[l]) Q4_g64 | [n_hot[l], E) Q3_g64`
checkpoint loadable directly by `fast_qwen4._checkpoint.load_qwen4_model` and executed at
full Metal bandwidth by `fast_shared.moe_qmv_metal.moe_qmv_mixed_switch_glu`.

Key guarantees:
  1. **Zero double-quantization on hot Q4 experts:** When source MoE experts are already
     affine `Q4_g64`, hot experts `[0, n_hot[l])` are gathered directly in packed `uint32`
     + `scales` + `biases` form with 0 bits of drift; ONLY cold experts `[n_hot[l], E)` are
     dequantized and re-quantized to affine `Q3_g64`.
  2. **Bit-exact router invariance (`max_abs_diff == 0.0`):** `layers.{l}.mlp.gate.weight`
     (and `.bias` if present) rows are permuted by the exact same `perm[l] = new_to_old[l]`
     ordering as the experts, verified per layer via :func:`verify_permutation_invariance`.
  3. **Router precision floor (`mlp.gate >= BF16`):** Refuses to pack checkpoints with
     quantized MoE routers unless `allow_quantized_router=True` is explicitly set.
  4. **DuoRate / RTAQ / Task-Phase sharpened allocation:** Delegates to
     `fast_shared.mixed_bit_calibrator.allocate_moe_zipf_kkt`, enforcing per-expert
     quantization distortion, `L24-25` factual floor (`DEFAULT_FACTUAL_FLOOR_LAYERS`),
     `DuoRate` p.156 median imputation for unvisited experts, storage vs decode-read
     regimes, and optional `RTAQ` `</think>`-termination expert reserve.
  5. **Streaming bounded memory (`< 24 GiB` peak RAM):** Reads source safetensors tensors
     on demand by raw byte offset, processes one decoder layer at a time, and flushes
     bounded output shards (`max_shard_bytes`) directly to disk.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import shutil
import struct
from typing import TYPE_CHECKING, Any

import numpy as np

from fast_shared.bench import optional_locked_swap_window
from fast_shared.moe_router_preprocess import (
    ALLOWED_QUANT_BITS,
    center_softmax_moe_router_weights,
    resolve_router_activation,
)

if TYPE_CHECKING:
    from .model import Qwen4Config

DEFAULT_TARGET_AVG_BITS: float = 3.25
DEFAULT_GROUP_SIZE: int = 64
DEFAULT_MAX_SHARD_BYTES: int = 4 * 1024 * 1024 * 1024
DEFAULT_FACTUAL_FLOOR_LAYERS: tuple[int, ...] = (24, 25)
DEFAULT_PI_GAMMA: float = 0.5
DEFAULT_RTAQ_RESERVE_FRAC: float = 0.02
FP16_SCALE_MAX_ABS: float = 32768.0
DEFAULT_GPTQ_DAMP_RATIO: float = 0.20  # synced with fast_gemma4.packager & fast_shared.gptq_mlx_packer (fs-s7j4, fs-3mre)

DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS: tuple[str, ...] = (
    # Domain 1: Math / CoT with explicit <think>...</think> boundary for RTAQ reserve
    "<|im_start|>user\nSolve step by step: Find all real x such that x^2 - 7x + 12 = 0.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nFactor as (x - 3)(x - 4) = 0, yielding x = 3 or x = 4.\n"
    "</think>\nFinal Answer: \\boxed{3, 4}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Compute the remainder when 3^12 is divided by 7.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nBy Fermat's Little Theorem, 3^6 = 1 (mod 7), so 3^12 = (3^6)^2 = 1 (mod 7).\n"
    "</think>\nFinal Answer: \\boxed{1}<|im_end|>",
    # Domain 2: Systems / Python coding
    "<|im_start|>user\nWrite a Python function merge_intervals(intervals) in O(n log n) time.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nSort intervals by start time, then scan linearly merging overlaps.\n"
    "</think>\n```python\ndef merge_intervals(intervals):\n"
    "    if not intervals:\n        return []\n"
    "    intervals = sorted(intervals)\n    out = [list(intervals[0])]\n"
    "    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
    "        else:\n            out.append([s, e])\n    return out\n```<|im_end|>",
    # Domain 3: Structured JSON extraction & tool-call formatting
    "<|im_start|>user\nExtract JSON {\"vendor\": str, \"invoice\": str, \"total\": float} from: "
    "\"Invoice #8841 from Northstar Cloud LLC, Total: $1,420.50.\"\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nIdentify vendor Northstar Cloud LLC, invoice 8841, total 1420.50.\n"
    "</think>\n{\"vendor\": \"Northstar Cloud LLC\", \"invoice\": \"8841\", \"total\": 1420.5}<|im_end|>",
    # Domain 4: Factual / technical architecture recall
    "<|im_start|>user\nExplain the difference between linear Gated DeltaNet layers and sparse full attention layers.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nLinear GDN maintains a fixed-size recurrent state matrix per head with O(1) decode cost, "
    "while sparse attention indexes historical KV blocks for exact long-range retrieval.\n"
    "</think>\nGated DeltaNet layers maintain a constant-size recurrent state for O(1) per-token memory bandwidth, "
    "whereas sparse attention layers retrieve exact KV cache blocks for long-context recall.<|im_end|>",
    # Domain 5: Associative long-context retrieval & tool-use / document reasoning
    "<|im_start|>user\nNotes: Clara works near the Danube Bridge in Budapest; Owen manages the warehouse in Porto; "
    "Priya audited the ledger in Osaka. Which person has visited Hungary?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nBudapest is the capital of Hungary, and Clara works near the Danube Bridge in Budapest.\n"
    "</think>\nClara has visited Hungary because she works in Budapest.<|im_end|>",
    "<|im_start|>user\nCall the weather API for Seattle on 2026-06-15 using Celsius units.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nSelect get_weather with city='Seattle', date='2026-06-15', unit='celsius'.\n"
    "</think>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Seattle\", \"date\": \"2026-06-15\", \"unit\": \"celsius\"}}\n</tool_call><|im_end|>",
)

_LAYER_KEY_RE = re.compile(r"^(?P<prefix>(?:language_model\.)?(?:model\.)?)layers\.(?P<layer>\d+)\.(?P<field>.+)$")
_PER_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)$")
_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})

_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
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

_NP_DTYPES: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "F8_E4M3": np.dtype("<u1"),
    "F8_E5M2": np.dtype("<u1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}


@dataclass(frozen=True)
class _TensorLocation:
    shard: Path
    key: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return int(self.data_end - self.data_start)


@dataclass(frozen=True)
class MixedBitCalibration:
    """Per-layer / per-expert calibration signals consumed by `allocate_moe_zipf_kkt`."""

    traffic_counts: np.ndarray
    expert_distortion: np.ndarray | None
    kl_frozen_layer: np.ndarray | None = None
    rtaq_mask: np.ndarray | None = None
    rtaq_scores: np.ndarray | None = None
    source: str = "calibrated"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "traffic_counts": np.asarray(self.traffic_counts, dtype=np.float64).tolist(),
            "metadata": dict(self.metadata),
        }
        if self.expert_distortion is not None:
            out["expert_distortion"] = np.asarray(self.expert_distortion, dtype=np.float64).tolist()
        if self.kl_frozen_layer is not None:
            out["kl_frozen_layer"] = np.asarray(self.kl_frozen_layer, dtype=np.float64).tolist()
        if self.rtaq_mask is not None:
            out["rtaq_mask"] = np.asarray(self.rtaq_mask, dtype=bool).tolist()
        if self.rtaq_scores is not None:
            out["rtaq_scores"] = np.asarray(self.rtaq_scores, dtype=np.float64).tolist()
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        num_layers: int | None = None,
        num_experts: int | None = None,
        source: str = "json",
    ) -> "MixedBitCalibration":
        traffic_raw = None
        for k in ("traffic_counts", "pi_counts", "pi_probs", "traffic"):
            if k in data and data[k] is not None:
                traffic_raw = data[k]
                break
        if traffic_raw is None:
            raise ValueError(
                "Calibration payload must provide 'traffic_counts' (or 'pi_counts'/'pi_probs')"
            )
        traffic = np.asarray(traffic_raw, dtype=np.float64)
        if traffic.ndim != 2:
            raise ValueError(f"traffic_counts must be 2D [L, E], got shape {traffic.shape}")
        if not np.all(np.isfinite(traffic)) or np.any(traffic < 0.0):
            raise ValueError("traffic_counts must be finite and non-negative")
        l_cnt, e_cnt = int(traffic.shape[0]), int(traffic.shape[1])
        if num_layers is not None and l_cnt != int(num_layers):
            raise ValueError(f"traffic_counts layer dim {l_cnt} != expected {num_layers}")
        if num_experts is not None and e_cnt != int(num_experts):
            raise ValueError(f"traffic_counts expert dim {e_cnt} != expected {num_experts}")

        dist: np.ndarray | None = None
        for k in ("expert_distortion", "distortion", "mse_delta"):
            if k in data and data[k] is not None:
                dist = np.asarray(data[k], dtype=np.float64)
                break
        if dist is not None:
            if dist.shape != (l_cnt, e_cnt):
                raise ValueError(f"expert_distortion shape {dist.shape} != {(l_cnt, e_cnt)}")
            if not np.all(np.isfinite(dist)) or np.any(dist < 0.0):
                raise ValueError("expert_distortion must be finite and non-negative")

        kl_l: np.ndarray | None = None
        for k in ("kl_frozen_layer", "layer_kl", "kl_layer"):
            if k in data and data[k] is not None:
                kl_l = np.asarray(data[k], dtype=np.float64)
                break
        if kl_l is not None:
            if kl_l.shape != (l_cnt,):
                raise ValueError(f"kl_frozen_layer shape {kl_l.shape} != {(l_cnt,)}")
            if not np.all(np.isfinite(kl_l)) or np.any(kl_l < 0.0):
                raise ValueError("kl_frozen_layer must be finite and non-negative")

        rtaq_mask: np.ndarray | None = None
        for k in ("rtaq_mask", "rtaq_reserve_mask"):
            if k in data and data[k] is not None:
                rtaq_mask = np.asarray(data[k], dtype=bool)
                break
        if rtaq_mask is not None and rtaq_mask.shape != (l_cnt, e_cnt):
            raise ValueError(f"rtaq_mask shape {rtaq_mask.shape} != {(l_cnt, e_cnt)}")

        rtaq_scores: np.ndarray | None = None
        for k in ("rtaq_scores", "think_end_counts"):
            if k in data and data[k] is not None:
                rtaq_scores = np.asarray(data[k], dtype=np.float64)
                break
        if rtaq_scores is not None:
            if rtaq_scores.shape != (l_cnt, e_cnt):
                raise ValueError(f"rtaq_scores shape {rtaq_scores.shape} != {(l_cnt, e_cnt)}")
            if not np.all(np.isfinite(rtaq_scores)) or np.any(rtaq_scores < 0.0):
                raise ValueError("rtaq_scores must be finite and non-negative")

        meta = dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), Mapping) else {}
        return cls(
            traffic_counts=traffic,
            expert_distortion=dist,
            kl_frozen_layer=kl_l,
            rtaq_mask=rtaq_mask,
            rtaq_scores=rtaq_scores,
            source=str(data.get("source") or source),
            metadata=meta,
        )

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        num_layers: int | None = None,
        num_experts: int | None = None,
    ) -> "MixedBitCalibration":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Calibration JSON {p} must contain a JSON object")
        return cls.from_dict(
            raw,
            num_layers=num_layers,
            num_experts=num_experts,
            source=f"file:{p.name}",
        )


@dataclass(frozen=True)
class PermutationVerificationReport:
    """Bit-exact router permutation invariance verification receipt."""

    layer_idx: int
    num_experts: int
    n_hot: int
    top_k: int
    num_probes: int
    max_full_logit_abs_diff: float
    max_topk_logit_abs_diff: float
    exact_mapped_id_match_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "n_hot": self.n_hot,
            "top_k": self.top_k,
            "num_probes": self.num_probes,
            "max_full_logit_abs_diff": self.max_full_logit_abs_diff,
            "max_topk_logit_abs_diff": self.max_topk_logit_abs_diff,
            "exact_mapped_id_match_rate": self.exact_mapped_id_match_rate,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PackMixedReport:
    """Summary receipt returned by :func:`pack_mixed_bit_checkpoint`."""

    source_dir: str
    output_dir: str
    num_layers: int
    num_experts: int
    target_avg_bits: float
    achieved_avg_bits: float
    budget_regime: str
    pi_gamma: float
    impute_unvisited: str
    force_full_layers: list[int]
    rtaq_reserve_count: int
    n_hot_per_layer: list[int]
    hot_q4_preserved_bit_exact_layers: int
    cold_q3_requantized_experts: int
    output_shards: list[str]
    output_total_bytes: int
    source_total_bytes: int
    bytes_saved: int
    permutation_max_abs_diff: float
    all_routers_verified_exact: bool
    calibration_source: str
    manifest_path: str
    router_centering_applied_layers: int = 0
    quantize_router_bits: int | None = None
    lock_telemetry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_dir": self.source_dir,
            "output_dir": self.output_dir,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "target_avg_bits": self.target_avg_bits,
            "achieved_avg_bits": self.achieved_avg_bits,
            "budget_regime": self.budget_regime,
            "pi_gamma": self.pi_gamma,
            "impute_unvisited": self.impute_unvisited,
            "force_full_layers": list(self.force_full_layers),
            "rtaq_reserve_count": self.rtaq_reserve_count,
            "n_hot_per_layer": list(self.n_hot_per_layer),
            "hot_q4_preserved_bit_exact_layers": self.hot_q4_preserved_bit_exact_layers,
            "cold_q3_requantized_experts": self.cold_q3_requantized_experts,
            "output_shards": list(self.output_shards),
            "output_total_bytes": self.output_total_bytes,
            "source_total_bytes": self.source_total_bytes,
            "bytes_saved": self.bytes_saved,
            "permutation_max_abs_diff": self.permutation_max_abs_diff,
            "all_routers_verified_exact": self.all_routers_verified_exact,
            "calibration_source": self.calibration_source,
            "manifest_path": self.manifest_path,
            "router_centering_applied_layers": self.router_centering_applied_layers,
            "quantize_router_bits": self.quantize_router_bits,
        }
        if self.lock_telemetry is not None:
            out["lock_telemetry"] = dict(self.lock_telemetry)
        return out


# ---------------------------------------------------------------------------
# Raw safetensors streaming reader & writer (zero full-shard RAM copies)
# ---------------------------------------------------------------------------


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fp.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
    return hdr, 8 + int(hdr_len)


def _scan_checkpoint_tensors(
    source_dir: Path,
) -> tuple[dict[str, _TensorLocation], dict[str, str]]:
    """Index all source tensor byte offsets without reading tensor payloads."""
    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map") or {}
        if not weight_map:
            raise ValueError(f"Empty weight_map in {index_path}")
        seen_shards: dict[str, None] = {}
        for name in weight_map.values():
            p = Path(str(name))
            if p.is_absolute() or ".." in p.parts or p.suffix != ".safetensors":
                raise ValueError(f"Invalid shard name in index: {name!r}")
            seen_shards.setdefault(str(name), None)
        shard_paths = [source_dir / s for s in seen_shards]
    else:
        shard_paths = sorted(source_dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {source_dir}")

    locations: dict[str, _TensorLocation] = {}
    metadata: dict[str, str] = {}
    for sp in shard_paths:
        hdr, base = _read_safetensors_header(sp)
        raw_meta = hdr.get("__metadata__")
        if isinstance(raw_meta, Mapping):
            for mk, mv in raw_meta.items():
                metadata[str(mk)] = str(mv)
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            dt = str(info["dtype"])
            if dt not in _DTYPE_ITEMSIZE:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r} in {sp}")
            shape = tuple(int(d) for d in info["shape"])
            b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            expected = int(math.prod(shape)) * _DTYPE_ITEMSIZE[dt]
            if (b1 - b0) != expected:
                raise ValueError(
                    f"Byte size mismatch for {k!r} in {sp}: {b1 - b0} != {expected}"
                )
            if k in locations:
                raise ValueError(f"Duplicate tensor key {k!r} across shards in {source_dir}")
            locations[k] = _TensorLocation(
                shard=sp,
                key=k,
                dtype=dt,
                shape=shape,
                data_start=base + b0,
                data_end=base + b1,
            )
    return locations, metadata


def _read_raw_bytes(loc: _TensorLocation, fp_cache: dict[Path, Any] | None = None) -> bytes:
    if fp_cache is not None and loc.shard in fp_cache:
        fp = fp_cache[loc.shard]
        fp.seek(loc.data_start)
        buf = fp.read(loc.nbytes)
    else:
        with loc.shard.open("rb") as fp:
            fp.seek(loc.data_start)
            buf = fp.read(loc.nbytes)
    if len(buf) != loc.nbytes:
        raise ValueError(f"Truncated tensor payload for {loc.key!r} in {loc.shard}")
    return buf


def _read_tensor_mx(loc: _TensorLocation, fp_cache: dict[Path, Any] | None = None):
    import mlx.core as mx

    buf = _read_raw_bytes(loc, fp_cache)
    np_dt = _NP_DTYPES[loc.dtype]
    arr = np.frombuffer(buf, dtype=np_dt).reshape(loc.shape).copy()
    if loc.dtype == "BF16":
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    if loc.dtype == "F16":
        return mx.array(arr, dtype=mx.float16)
    if loc.dtype == "F32":
        return mx.array(arr, dtype=mx.float32)  # guard: allow-fp32
    if loc.dtype == "U32":
        return mx.array(arr, dtype=mx.uint32)
    if loc.dtype == "I32":
        return mx.array(arr, dtype=mx.int32)
    if loc.dtype == "U16":
        return mx.array(arr, dtype=mx.uint16)
    if loc.dtype == "I16":
        return mx.array(arr, dtype=mx.int16)
    if loc.dtype in ("U8", "F8_E4M3", "F8_E5M2"):
        return mx.array(arr, dtype=mx.uint8)
    if loc.dtype == "I8":
        return mx.array(arr, dtype=mx.int8)
    if loc.dtype == "U64":
        return mx.array(arr, dtype=mx.uint64)
    if loc.dtype == "I64":
        return mx.array(arr, dtype=mx.int64)
    if loc.dtype == "BOOL":
        return mx.array(arr, dtype=mx.bool_)
    raise ValueError(f"Unsupported MLX decode dtype {loc.dtype!r} for {loc.key!r}")


def _mx_float_to_np_f32(arr, *, wire_dtype: str | None = None) -> np.ndarray:
    """Bit-exact float MLX array (`bfloat16`/`float16`/`float32`) -> NumPy `float32`."""
    import mlx.core as mx

    if wire_dtype is not None and wire_dtype not in _FLOAT_DTYPES:
        raise TypeError(f"Expected floating-point router tensor, got wire_dtype={wire_dtype!r}")
    if arr.dtype == mx.bfloat16:
        u16 = np.asarray(arr.view(mx.uint16), dtype=np.uint16)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()
    raw_np = np.asarray(arr)
    if not np.issubdtype(raw_np.dtype, np.floating):
        raise TypeError(f"Expected floating-point router tensor, got dtype={arr.dtype}")
    return np.asarray(raw_np, dtype=np.float32).copy()


def _np_f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even `float32` NumPy array -> little-endian `BF16` wire bytes."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + bias)
    return (rounded >> np.uint32(16)).astype(np.dtype("<u2")).tobytes(order="C")


def _mx_to_wire(arr) -> tuple[str, tuple[int, ...], bytes]:
    import mlx.core as mx

    mx.eval(arr)  # guard: allow-eval
    shape = tuple(int(d) for d in arr.shape)
    dt = arr.dtype
    if dt == mx.bfloat16:
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint16)), dtype=np.dtype("<u2")).tobytes(order="C")
        return "BF16", shape, raw
    if dt == mx.float16:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<f2")).tobytes(order="C")
        return "F16", shape, raw
    if dt == mx.float32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<f4")).tobytes(order="C")
        return "F32", shape, raw
    if dt == mx.uint32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u4")).tobytes(order="C")
        return "U32", shape, raw
    if dt == mx.int32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<i4")).tobytes(order="C")
        return "I32", shape, raw
    if dt == mx.uint16:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u2")).tobytes(order="C")
        return "U16", shape, raw
    if dt == mx.uint8:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u1")).tobytes(order="C")
        return "U8", shape, raw
    if dt == mx.int8:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<i1")).tobytes(order="C")
        return "I8", shape, raw
    raise ValueError(f"Unsupported MLX wire dtype {dt!r}")


class _StreamingSafetensorsWriter:
    """Bounded-RAM multi-shard `.safetensors` writer emitting `model.safetensors.index.json`."""

    def __init__(
        self,
        output_dir: Path,
        *,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        if int(max_shard_bytes) <= 0:
            raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self.metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
        self._buf: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        self._buf_bytes: int = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.total_bytes: int = 0
        self._seen_keys: set[str] = set()

    def add_raw(self, key: str, dtype: str, shape: tuple[int, ...], data: bytes) -> None:
        if key in self._seen_keys:
            raise ValueError(f"Duplicate output tensor key {key!r}")
        expected = int(math.prod(shape)) * _DTYPE_ITEMSIZE[dtype]
        if len(data) != expected:
            raise ValueError(f"Tensor {key!r} payload length {len(data)} != expected {expected}")
        if self._buf and (self._buf_bytes + len(data)) > self.max_shard_bytes:
            self._flush_shard()
        self._seen_keys.add(key)
        self._buf[key] = (dtype, tuple(int(d) for d in shape), data)
        self._buf_bytes += len(data)
        self.total_bytes += len(data)

    def add_mx(self, key: str, arr) -> None:
        dtype, shape, raw = _mx_to_wire(arr)
        self.add_raw(key, dtype, shape, raw)

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".shard-{idx:05d}.tmp.safetensors"
        header: dict[str, Any] = {}
        if self.metadata:
            header["__metadata__"] = dict(self.metadata)
        keys = sorted(self._buf.keys())
        offset = 0
        chunks: list[bytes] = []
        for k in keys:
            dt, shape, raw = self._buf[k]
            n = len(raw)
            header[k] = {
                "dtype": dt,
                "shape": list(shape),
                "data_offsets": [offset, offset + n],
            }
            chunks.append(raw)
            offset += n
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad
        with tmp_path.open("wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for chunk in chunks:
                fp.write(chunk)
        self._temp_shards.append((tmp_path, keys))
        self._buf.clear()
        self._buf_bytes = 0

    def cleanup(self) -> None:
        """Remove any uncommitted temporary shard files after an aborted write."""
        for tmp_path, _ in self._temp_shards:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_shards.clear()
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> tuple[list[str], dict[str, str], int]:
        self._flush_shard()
        n_shards = len(self._temp_shards)
        if n_shards == 0:
            raise ValueError("Cannot finalize an empty checkpoint with zero tensors")

        shard_names: list[str] = []
        weight_map: dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            )
            dst = self.output_dir / fname
            tmp_path.replace(dst)
            shard_names.append(fname)
            for k in keys:
                weight_map[k] = fname

        index_obj = {
            "metadata": {"total_size": int(self.total_bytes)},
            "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
        }
        (self.output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )
        return shard_names, weight_map, int(self.total_bytes)


# ---------------------------------------------------------------------------
# Bit-exact router permutation invariance verifier
# ---------------------------------------------------------------------------


def _as_np_f32_and_mx(arr):
    import mlx.core as mx

    if isinstance(arr, mx.array):
        mx.eval(arr)  # guard: allow-eval
        return arr, np.asarray(arr.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    np_arr = np.asarray(arr, dtype=np.float32)
    return mx.array(np_arr, dtype=mx.float32), np_arr  # guard: allow-fp32


def verify_permutation_invariance(
    w_gate_orig,
    w_gate_perm,
    perm_new_to_old: Sequence[int] | np.ndarray,
    *,
    bias_orig=None,
    bias_perm=None,
    top_k: int = 8,
    num_probes: int = 16,
    seed: int = 20261207,
    layer_idx: int = 0,
    n_hot: int = 0,
) -> PermutationVerificationReport:
    """Prove `W_gate_perm @ x` produces bit-identical sorted top-k logits & mapped expert IDs (`max_abs_diff == 0.0`)."""
    import mlx.core as mx

    perm = np.asarray(perm_new_to_old, dtype=np.int32).reshape(-1)
    w_orig_mx, w_orig_np = _as_np_f32_and_mx(w_gate_orig)
    w_perm_mx, w_perm_np = _as_np_f32_and_mx(w_gate_perm)
    if w_orig_np.ndim != 2 or w_perm_np.shape != w_orig_np.shape:
        raise ValueError(
            f"Router weights must share 2D shape [E, H]; got {w_orig_np.shape} vs {w_perm_np.shape}"
        )
    e_cnt, h_dim = int(w_orig_np.shape[0]), int(w_orig_np.shape[1])
    if perm.shape != (e_cnt,) or not np.array_equal(np.sort(perm), np.arange(e_cnt, dtype=np.int32)):
        raise ValueError(f"perm_new_to_old must be a bijection of 0..{e_cnt - 1}")
    k_eff = min(int(top_k), e_cnt)
    if k_eff < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    old_to_new = np.argsort(perm).astype(np.int32)

    rng = np.random.default_rng(int(seed) + int(layer_idx) * 997)
    x_np = (rng.standard_normal((int(num_probes), h_dim)) * 0.5).astype(np.float32)

    # Evaluate in the router's actual wire dtype (BF16/F16/F32) on MLX so BF16 router
    # matmul invariance is certified directly alongside FP32.
    eval_dtype = w_orig_mx.dtype if w_orig_mx.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32  # guard: allow-fp32
    x_mx = mx.array(x_np, dtype=eval_dtype)
    wo = w_orig_mx.astype(eval_dtype)
    wp = w_perm_mx.astype(eval_dtype)
    logits_orig_mx = x_mx @ wo.T
    logits_perm_mx = x_mx @ wp.T
    if bias_orig is not None:
        bo_mx, _ = _as_np_f32_and_mx(bias_orig)
        logits_orig_mx = logits_orig_mx + bo_mx.astype(eval_dtype)
    if bias_perm is not None:
        bp_mx, _ = _as_np_f32_and_mx(bias_perm)
        logits_perm_mx = logits_perm_mx + bp_mx.astype(eval_dtype)
    mx.eval(logits_orig_mx, logits_perm_mx)  # guard: allow-eval

    lo = np.asarray(logits_orig_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    lp = np.asarray(logits_perm_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    lp_unperm = lp[:, old_to_new]
    max_full_diff = float(np.max(np.abs(lp_unperm - lo)))

    max_topk_diff = 0.0
    matched_slots = 0
    total_slots = int(num_probes) * k_eff
    for row in range(int(num_probes)):
        # Stable canonical order: descending logit, ascending original expert ID
        ord_o = sorted(range(e_cnt), key=lambda eid: (-float(lo[row, eid]), int(eid)))[:k_eff]
        ord_p = sorted(range(e_cnt), key=lambda new_id: (-float(lp[row, new_id]), int(perm[new_id])))[:k_eff]
        vals_o = np.asarray([lo[row, eid] for eid in ord_o], dtype=np.float32)
        vals_p = np.asarray([lp[row, nid] for nid in ord_p], dtype=np.float32)
        max_topk_diff = max(max_topk_diff, float(np.max(np.abs(vals_p - vals_o))))
        mapped_p = [int(perm[nid]) for nid in ord_p]
        matched_slots += sum(1 for a, b in zip(ord_o, mapped_p) if a == b)

    match_rate = matched_slots / float(max(1, total_slots))
    passed = (max_full_diff == 0.0) and (max_topk_diff == 0.0) and (match_rate == 1.0)
    return PermutationVerificationReport(
        layer_idx=int(layer_idx),
        num_experts=e_cnt,
        n_hot=int(n_hot),
        top_k=k_eff,
        num_probes=int(num_probes),
        max_full_logit_abs_diff=max_full_diff,
        max_topk_logit_abs_diff=max_topk_diff,
        exact_mapped_id_match_rate=match_rate,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Layer source parsing, router guard, and distortion / calibration helpers
# ---------------------------------------------------------------------------


def _group_layer_tensors(
    locations: Mapping[str, _TensorLocation],
    num_layers: int,
) -> tuple[dict[int, str], dict[int, dict[str, _TensorLocation]], dict[int, dict[str, _TensorLocation]], list[str]]:
    """Split checkpoint tensors into per-layer router, per-layer MoE expert, and pass-through keys."""
    prefixes: dict[int, str] = {}
    router_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    moe_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    passthrough_keys: list[str] = []

    for orig_key, loc in locations.items():
        m = _LAYER_KEY_RE.match(orig_key)
        if m is not None:
            li = int(m.group("layer"))
            if 0 <= li < int(num_layers):
                fld = m.group("field")
                prefixes.setdefault(li, m.group("prefix"))
                if fld.startswith("mlp.gate."):
                    router_by_layer[li][fld[len("mlp.gate.") :]] = loc
                    continue
                if fld.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                    moe_by_layer[li][fld] = loc
                    continue
        passthrough_keys.append(orig_key)

    return prefixes, router_by_layer, moe_by_layer, passthrough_keys


def _validate_routers(
    router_by_layer: Mapping[int, Mapping[str, _TensorLocation]],
    num_layers: int,
    *,
    allow_quantized_router: bool,
) -> None:
    """Enforce `mlp.gate >= BF16` across all decoder layers before packing starts."""
    for li in range(int(num_layers)):
        r_map = router_by_layer.get(li)
        if not r_map or "weight" not in r_map:
            raise ValueError(f"Layer {li}: missing required router tensor mlp.gate.weight")
        w_loc = r_map["weight"]
        has_quant_aux = any(k in r_map for k in ("scales", "biases", "weight_scale_inv"))
        is_float_weight = w_loc.dtype in _FLOAT_DTYPES
        if has_quant_aux or not is_float_weight:
            if not allow_quantized_router:
                raise ValueError(
                    f"Layer {li}: quantized MoE router detected at {w_loc.key!r} "
                    f"(dtype={w_loc.dtype}, fields={sorted(r_map)}); "
                    "mlp.gate must be >= BF16 (never quantize MoE routers). "
                    "Pass allow_quantized_router=True only if explicitly overriding."
                )


def _infer_affine_spec(
    w_loc: _TensorLocation,
    s_loc: _TensorLocation,
    b_loc: _TensorLocation | None,
    logical_in_dim: int,
) -> dict[str, Any]:
    if (
        b_loc is None
        or logical_in_dim % s_loc.shape[-1] != 0
        or w_loc.shape[:-1] != s_loc.shape[:-1]
        or b_loc.shape != s_loc.shape
        or (w_loc.shape[-1] * 32) % logical_in_dim != 0
    ):
        raise ValueError(f"Invalid quantized expert layout for {w_loc.key!r}")
    return {
        "group_size": int(logical_in_dim // s_loc.shape[-1]),
        "bits": int((w_loc.shape[-1] * 32) // logical_in_dim),
        "mode": "affine",
    }


def _load_layer_experts(
    config: Qwen4Config,
    layer_idx: int,
    moe_locs: Mapping[str, _TensorLocation],
    fp_cache: dict[Path, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ONE layer's `(gate_up_src, down_src)` into `{weight[,scales,biases], spec}` dicts.

    Supports fused stacked (`gate_up_proj`), split stacked (`gate_proj` + `up_proj`), and
    per-expert (`mlp.experts.{e}.{gate,up,down}_proj`) layouts in both affine quantized and dense formats.
    """
    import mlx.core as mx

    e_cnt = int(config.num_experts)
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)

    # Reject already-mixed source layers clearly
    if any(
        k.endswith("_q4.weight") or k.endswith("_q3.weight") or k.endswith(".n_hot")
        for k in moe_locs
    ):
        raise ValueError(
            f"Layer {layer_idx}: source checkpoint already contains mixed-bit SwitchGLU tensors; "
            "re-pack from the uniform Q4 or BF16 base checkpoint to avoid double quantization."
        )

    # Check per-expert unstacked layout first
    per_exp: dict[str, dict[int, dict[str, _TensorLocation]]] = defaultdict(lambda: defaultdict(dict))
    stacked: dict[str, _TensorLocation] = {}
    for fld, loc in moe_locs.items():
        m = _PER_EXPERT_RE.fullmatch(fld)
        if m is not None:
            idx_s, proj, sub = m.groups()
            per_exp[proj][int(idx_s)][sub] = loc
            continue
        dest = fld
        if dest.startswith("mlp.experts."):
            dest = dest.replace("mlp.experts.", "mlp.switch_mlp.", 1)
            if dest.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                dest += ".weight"
        stacked[dest] = loc

    if per_exp:
        if set(per_exp) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Layer {layer_idx}: incomplete per-expert SwitchGLU projections")

        def _stack_proj(proj_name: str, logical_in: int) -> dict[str, Any]:
            exps = per_exp[proj_name]
            if sorted(exps) != list(range(e_cnt)):
                raise ValueError(f"Layer {layer_idx}: non-contiguous per-expert IDs for {proj_name}")
            first = exps[0]
            if "weight_scale_inv" in first:
                raise ValueError(f"Layer {layer_idx}: FP8 per-expert source packing is not yet supported")
            fields_set = set(first)
            out: dict[str, Any] = {}
            for sub in ("weight", "scales", "biases"):
                if sub in fields_set:
                    out[sub] = mx.stack([_read_tensor_mx(exps[e][sub], fp_cache) for e in range(e_cnt)], axis=0)
            if "scales" in out:
                spec = _infer_affine_spec(first["weight"], first["scales"], first.get("biases"), logical_in)
                out["spec"] = spec
                out["scale_dtype"] = first["scales"].dtype
            else:
                out["spec"] = None
            return out

        gate_d = _stack_proj("gate_proj", h_dim)
        up_d = _stack_proj("up_proj", h_dim)
        if gate_d["spec"] != up_d["spec"]:
            raise ValueError(f"Layer {layer_idx}: gate_proj and up_proj quantization mismatch")
        gu_d: dict[str, Any] = {"spec": gate_d["spec"]}
        if "scale_dtype" in gate_d:
            gu_d["scale_dtype"] = gate_d["scale_dtype"]
        for sub in ("weight", "scales", "biases"):
            if sub in gate_d:
                gu_d[sub] = mx.concatenate([gate_d[sub], up_d[sub]], axis=-2)
        dn_d = _stack_proj("down_proj", i_dim)
        return gu_d, dn_d

    prefix = "mlp.switch_mlp."

    def _collect_stacked(proj_name: str, logical_in: int) -> dict[str, Any] | None:
        sub_locs = {
            sub: stacked[prefix + proj_name + "." + sub]
            for sub in ("weight", "scales", "biases", "weight_scale_inv")
            if prefix + proj_name + "." + sub in stacked
        }
        if not sub_locs:
            return None
        if "weight_scale_inv" in sub_locs:
            raise ValueError(f"Layer {layer_idx}: FP8 source packing is not yet supported")
        out: dict[str, Any] = {
            sub: _read_tensor_mx(loc, fp_cache) for sub, loc in sub_locs.items()
        }
        if "scales" in sub_locs:
            out["spec"] = _infer_affine_spec(
                sub_locs["weight"], sub_locs["scales"], sub_locs.get("biases"), logical_in
            )
            out["scale_dtype"] = sub_locs["scales"].dtype
        else:
            out["spec"] = None
        return out

    gu_d = _collect_stacked("gate_up_proj", h_dim)
    if gu_d is None:
        gate_d = _collect_stacked("gate_proj", h_dim)
        up_d = _collect_stacked("up_proj", h_dim)
        if gate_d is None or up_d is None:
            raise ValueError(f"Layer {layer_idx}: missing gate_up_proj or gate_proj+up_proj tensors")
        if gate_d["spec"] != up_d["spec"]:
            raise ValueError(f"Layer {layer_idx}: gate_proj and up_proj quantization settings differ")
        gu_d = {"spec": gate_d["spec"]}
        if "scale_dtype" in gate_d:
            gu_d["scale_dtype"] = gate_d["scale_dtype"]
        for sub in ("weight", "scales", "biases"):
            if sub in gate_d:
                gu_d[sub] = mx.concatenate([gate_d[sub], up_d[sub]], axis=-2)
    dn_d = _collect_stacked("down_proj", i_dim)
    if dn_d is None:
        raise ValueError(f"Layer {layer_idx}: missing down_proj tensors")
    return gu_d, dn_d


def _is_bit_exact_q4_g64(proj: Mapping[str, Any]) -> bool:
    spec = proj.get("spec")
    return (
        isinstance(spec, Mapping)
        and spec.get("mode") == "affine"
        and int(spec.get("bits", 0)) == 4
        and int(spec.get("group_size", 0)) == DEFAULT_GROUP_SIZE
        and "biases" in proj
        and proj.get("scale_dtype", "BF16") == "BF16"
    )


def _dequantize_subset_bf16(proj: Mapping[str, Any], indices):
    import mlx.core as mx

    spec = proj.get("spec")
    if spec is None:
        w = proj["weight"][indices]
        return w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16)
    return mx.dequantize(
        proj["weight"][indices],
        proj["scales"][indices],
        proj.get("biases")[indices] if proj.get("biases") is not None else None,
        group_size=int(spec["group_size"]),
        bits=int(spec["bits"]),
        mode=str(spec["mode"]),
        dtype=mx.bfloat16,
    )


def _slice_or_quantize_experts(
    proj: Mapping[str, Any],
    indices_np: np.ndarray,
    *,
    target_bits: int,
    scale_dtype: str = "bfloat16",
) -> tuple[tuple[Any, Any, Any], bool]:
    """Return `((weight, scales, biases), preserved_bit_exact)` for selected experts.

    Defaults to `scale_dtype='bfloat16'` on newly quantized `bits <= 4` BF16-activation MoE
    experts (keeping `float16` scales strictly for `bits >= 6` tables or explicit opt-in, with
    safe `max(|w|) > FP16_SCALE_MAX_ABS` fallback), while preserving bit-exact hot Q4_g64
    tensors verbatim (0 double-quantization drift).
    """
    import mlx.core as mx

    idx_mx = mx.array(indices_np.astype(np.int32), dtype=mx.int32)
    if int(target_bits) == 4 and _is_bit_exact_q4_g64(proj):
        # ZERO double-quantization: gather packed Q4_g64 tensors verbatim!
        w_hot = proj["weight"][idx_mx]
        s_hot = proj["scales"][idx_mx]
        b_hot = proj["biases"][idx_mx]
        mx.eval(w_hot, s_hot, b_hot)  # guard: allow-eval
        return (w_hot, s_hot, b_hot), True

    w_bf16 = _dequantize_subset_bf16(proj, idx_mx)
    dt_norm = str(scale_dtype).strip().lower()
    want_fp16 = dt_norm in ("float16", "f16", "fp16") or (
        dt_norm == "auto" and int(target_bits) >= 6
    )
    q_in = w_bf16
    if want_fp16 and w_bf16.size > 0:
        max_abs = float(mx.max(mx.abs(w_bf16.astype(mx.float32))).item())  # guard: allow-fp32
        if math.isfinite(max_abs) and max_abs <= FP16_SCALE_MAX_ABS:
            q_in = w_bf16.astype(mx.float16)
    wq, sq, bq = mx.quantize(
        q_in,
        group_size=DEFAULT_GROUP_SIZE,
        bits=int(target_bits),
        mode="affine",
    )
    mx.eval(wq, sq, bq)  # guard: allow-eval
    return (wq, sq, bq), False


def _validate_min_free_mem_gib_arg(min_free_mem_gib: float | None) -> float | None:
    if isinstance(min_free_mem_gib, bool):
        raise ValueError(
            f"min_free_mem_gib must be a finite float >= 0.0 or None, not bool ({min_free_mem_gib!r})"
        )
    return min_free_mem_gib


def compute_expert_distortion_from_shards(
    source_dir: str | Path,
    *,
    device: str = "cpu",
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> np.ndarray:
    """Stream source shards layer-by-layer to compute exact `[L, E]` `(Q4 -> Q3)` distortion.

    Peak RAM is bounded to a single decoder layer (~400 MiB on Qwen4-35B).
    """
    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_distortion",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ):
        return _compute_expert_distortion_from_shards_guarded(source_dir, device=device)


def _compute_expert_distortion_from_shards_guarded(
    source_dir: str | Path,
    *,
    device: str = "cpu",
) -> np.ndarray:
    import mlx.core as mx

    from .model import Qwen4Config

    sdir = Path(source_dir)
    config = Qwen4Config.from_model_dir(sdir)
    locations, _ = _scan_checkpoint_tensors(sdir)
    _, _, moe_by_layer, _ = _group_layer_tensors(locations, config.num_hidden_layers)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)
    distortion = np.zeros((config.num_hidden_layers, config.num_experts), dtype=np.float64)
    all_idx = mx.arange(config.num_experts, dtype=mx.int32)

    try:
        with ExitStack() as stack:
            fp_cache = {
                sp: stack.enter_context(sp.open("rb"))
                for sp in sorted({loc.shard for loc in locations.values()})
            }
            for li in range(config.num_hidden_layers):
                gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                layer_err = np.zeros((config.num_experts,), dtype=np.float64)
                for proj in (gu_src, dn_src):
                    w_ref_bf16 = _dequantize_subset_bf16(proj, all_idx)
                    w_ref_f32 = w_ref_bf16.astype(mx.float32)  # guard: allow-fp32
                    q3_w, q3_s, q3_b = mx.quantize(
                        w_ref_bf16, group_size=DEFAULT_GROUP_SIZE, bits=3, mode="affine"
                    )
                    w_q3_f32 = mx.dequantize(
                        q3_w,
                        q3_s,
                        q3_b,
                        group_size=DEFAULT_GROUP_SIZE,
                        bits=3,
                        mode="affine",
                        dtype=mx.float32,  # guard: allow-fp32
                    )
                    err_q3 = mx.sum(mx.square(w_ref_f32 - w_q3_f32), axis=(-2, -1))
                    if _is_bit_exact_q4_g64(proj):
                        # Source is already Q4_g64, so err_q4 == 0.0 relative to source.
                        delta = err_q3
                    else:
                        q4_w, q4_s, q4_b = mx.quantize(
                            w_ref_bf16, group_size=DEFAULT_GROUP_SIZE, bits=4, mode="affine"
                        )
                        w_q4_f32 = mx.dequantize(
                            q4_w,
                            q4_s,
                            q4_b,
                            group_size=DEFAULT_GROUP_SIZE,
                            bits=4,
                            mode="affine",
                            dtype=mx.float32,  # guard: allow-fp32
                        )
                        err_q4 = mx.sum(mx.square(w_ref_f32 - w_q4_f32), axis=(-2, -1))
                        delta = mx.maximum(err_q3 - err_q4, 0.0)
                    mx.eval(delta)  # guard: allow-eval
                    layer_err += np.asarray(delta, dtype=np.float64)
                distortion[li] = np.maximum(layer_err, 1e-12)
                del gu_src, dn_src
                mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)
    return distortion


def _build_rtaq_mask_from_scores(
    rtaq_scores: np.ndarray,
    *,
    reserve_count: int,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pin the top `reserve_count` `</think>`-termination experts (`RTAQ`)."""
    scores = np.asarray(rtaq_scores, dtype=np.float64)
    mask = np.zeros(scores.shape, dtype=bool)
    k = int(reserve_count)
    if k <= 0 or float(np.max(scores)) <= 0.0:
        return mask
    cand = scores.copy()
    if exclude_mask is not None:
        cand = np.where(exclude_mask, -1.0, cand)
    flat = cand.reshape(-1)
    pos_idx = np.where(flat > 0.0)[0]
    if pos_idx.size == 0:
        return mask
    k = min(k, int(pos_idx.size))
    top_local = pos_idx[np.argsort(flat[pos_idx])[::-1][:k]]
    mask.reshape(-1)[top_local] = True
    return mask


def calibrate_qwen4_mixed_bit(
    model_dir: str | Path,
    *,
    prompts: Sequence[str] | None = None,
    token_sequences: Sequence[Sequence[int]] | None = None,
    max_seq_len: int = 192,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    ple_mmap: str = "auto",
    device: str = "cpu",
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> MixedBitCalibration:
    """Lightweight multi-domain Zipf traffic, `</think>` RTAQ, and shard distortion calibrator.

    Hooks `layer.mlp.route` across all decoder layers on multi-domain prompts (math CoT with
    `</think>`, coding, structured JSON, factual prose) to measure `(traffic_counts[L, E],
    think_end_counts[L, E])`, then streams source shards layer-by-layer for exact `(Q4 -> Q3)`
    distortion `expert_distortion[L, E]`.
    """
    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_calibrate",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ):
        return _calibrate_qwen4_mixed_bit_guarded(
            model_dir,
            prompts=prompts,
            token_sequences=token_sequences,
            max_seq_len=max_seq_len,
            rtaq_reserve_frac=rtaq_reserve_frac,
            ple_mmap=ple_mmap,
            device=device,
        )


def _calibrate_qwen4_mixed_bit_guarded(
    model_dir: str | Path,
    *,
    prompts: Sequence[str] | None = None,
    token_sequences: Sequence[Sequence[int]] | None = None,
    max_seq_len: int = 192,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    ple_mmap: str = "auto",
    device: str = "cpu",
) -> MixedBitCalibration:
    import mlx.core as mx

    from ._checkpoint import load_qwen4_model
    from .chat import THINK_C
    from .model import Qwen4Config
    from .tokenizer import Qwen4Tokenizer

    sdir = Path(model_dir)
    config = Qwen4Config.from_model_dir(sdir)
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)

    traffic = np.zeros((l_cnt, e_cnt), dtype=np.float64)
    think_end_counts = np.zeros((l_cnt, e_cnt), dtype=np.float64)
    think_close_ids: set[int] = set()

    try:
        if token_sequences is not None:
            encoded_seqs = [list(seq)[: int(max_seq_len)] for seq in token_sequences if len(seq) > 0]
        else:
            tok = Qwen4Tokenizer(sdir)
            think_close_ids = set(tok.encode(THINK_C, allow_special=True))
            prompt_list = list(prompts) if prompts is not None else list(DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS)
            encoded_seqs = [
                tok.encode(p, allow_special=True)[: int(max_seq_len)] for p in prompt_list
            ]
        if not encoded_seqs:
            raise ValueError("Calibration requires at least one non-empty prompt or token sequence")

        model = load_qwen4_model(
            sdir,
            load_mtp=False,
            ple_mmap=ple_mmap,
            cold_head=False,
            cold_expert_offload_ratio=0.0,
        )
        try:
            captured_indices: list[Any] = [None] * l_cnt
            orig_routes: list[Any] = []
            for li, layer in enumerate(model.layers):
                orig_fn = layer.mlp.route
                orig_routes.append(orig_fn)

                def _make_hook(layer_i: int, fn):
                    def _hooked_route(x, *, exact=False):
                        indices, scores = fn(x, exact=exact)
                        captured_indices[layer_i] = indices.astype(mx.int32)
                        return indices, scores

                    return _hooked_route

                layer.mlp.route = _make_hook(li, orig_fn)

            for seq in encoded_seqs:
                think_pos: list[int] = []
                if think_close_ids:
                    for pos, tid in enumerate(seq):
                        if tid in think_close_ids:
                            # Mark </think> token and immediate neighbor tokens (RTAQ termination window)
                            for off in (-1, 0, 1):
                                if 0 <= pos + off < len(seq):
                                    think_pos.append(pos + off)
                captured_indices[:] = [None] * l_cnt
                tok_mx = mx.array(np.asarray([seq], dtype=np.int32), dtype=mx.int32)
                h = model.forward_hidden(tok_mx)
                eval_targets = [h, *(arr for arr in captured_indices if arr is not None)]
                mx.eval(*eval_targets)  # guard: allow-eval
                for li, arr in enumerate(captured_indices):
                    if arr is None:
                        continue
                    idx_np = np.asarray(arr)  # guard: allow-sync
                    np.add.at(traffic[li], idx_np.reshape(-1), 1.0)
                    if think_pos:
                        rows = idx_np.reshape(-1, idx_np.shape[-1])
                        for pos in think_pos:
                            if 0 <= pos < rows.shape[0]:
                                np.add.at(think_end_counts[li], rows[pos], 1.0)
                captured_indices[:] = [None] * l_cnt
                del h
                mx.clear_cache()

            for layer, orig_fn in zip(model.layers, orig_routes):
                layer.mlp.route = orig_fn
        finally:
            model.close()
            del model
            gc.collect()
            mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)

    distortion = compute_expert_distortion_from_shards(sdir, device=device)
    # Layer sensitivity weight proportional to expected Q4->Q3 distortion under empirical routing
    pi_norm = traffic / np.maximum(np.sum(traffic, axis=1, keepdims=True), 1.0)
    kl_layer = np.maximum(np.sum(pi_norm * distortion, axis=1), 1e-12)

    reserve_n = int(round(max(0.0, float(rtaq_reserve_frac)) * float(l_cnt * e_cnt)))
    rtaq_mask = _build_rtaq_mask_from_scores(think_end_counts, reserve_count=reserve_n)

    return MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=distortion,
        kl_frozen_layer=kl_layer,
        rtaq_mask=rtaq_mask if np.any(rtaq_mask) else None,
        rtaq_scores=think_end_counts if np.any(think_end_counts > 0.0) else None,
        source="multidomain_calibrated",
        metadata={
            "num_sequences": len(encoded_seqs),
            "total_tokens": int(sum(len(s) for s in encoded_seqs)),
            "max_seq_len": int(max_seq_len),
            "rtaq_reserve_frac": float(rtaq_reserve_frac),
            "rtaq_pinned": int(np.sum(rtaq_mask)),
        },
    )


def _solve_allocation_plan(
    config: Qwen4Config,
    cal: MixedBitCalibration,
    *,
    target_avg_bits: float,
    budget_regime: str,
    pi_gamma: float,
    impute_unvisited: str,
    force_full_layers: Sequence[int] | None,
    rtaq_reserve_frac: float,
    n_hot_per_layer: Sequence[int] | None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None,
) -> dict[str, Any]:
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    if not (3.0 <= float(target_avg_bits) <= 4.0):
        raise ValueError(f"target_avg_bits must be in [3.0, 4.0], got {target_avg_bits}")

    # Direct explicit plan (n_hot_per_layer + permutations)
    if n_hot_per_layer is not None and permutations is not None:
        n_hot = np.asarray(n_hot_per_layer, dtype=np.int32).reshape(-1)
        perm = np.asarray(permutations, dtype=np.int32)
        if n_hot.shape != (l_cnt,) or np.any((n_hot < 0) | (n_hot > e_cnt)):
            raise ValueError(f"Invalid n_hot_per_layer {n_hot.tolist()} for L={l_cnt}, E={e_cnt}")
        if perm.shape != (l_cnt, e_cnt):
            raise ValueError(f"permutations shape {perm.shape} != {(l_cnt, e_cnt)}")
        old_to_new = np.zeros_like(perm)
        for li in range(l_cnt):
            if not np.array_equal(np.sort(perm[li]), np.arange(e_cnt, dtype=np.int32)):
                raise ValueError(f"Layer {li}: invalid expert permutation")
            old_to_new[li] = np.argsort(perm[li]).astype(np.int32)
        return {
            "n_hot": n_hot,
            "new_to_old": perm,
            "old_to_new": old_to_new,
            "avg_bits": round(3.0 + float(np.sum(n_hot)) / float(l_cnt * e_cnt), 4),
            "force_full_layers": [int(li) for li in range(l_cnt) if int(n_hot[li]) == e_cnt],
            "rtaq_reserve_count": 0,
            "budget_regime": budget_regime,
        }

    if cal.expert_distortion is None:
        raise ValueError("expert_distortion must be computed before solving Zipf-KKT allocation")

    kl_layer = (
        cal.kl_frozen_layer
        if cal.kl_frozen_layer is not None
        else np.maximum(np.mean(cal.expert_distortion, axis=1), 1e-12)
    )

    # Resolve factual floor layers (default L24-25 when checkpoint has >= 26 layers)
    if force_full_layers is None:
        default_floor = [li for li in DEFAULT_FACTUAL_FLOOR_LAYERS if 0 <= li < l_cnt]
        total_slots_cand = (
            int(sum(int(v) for v in n_hot_per_layer))
            if n_hot_per_layer is not None
            else int(round((float(target_avg_bits) - 3.0) * float(l_cnt * e_cnt)))
        )
        eff_floor = (
            default_floor
            if (default_floor and n_hot_per_layer is None and len(default_floor) * e_cnt <= total_slots_cand)
            else []
        )
    else:
        eff_floor = sorted({int(li) for li in force_full_layers})
        for li in eff_floor:
            if not 0 <= li < l_cnt:
                raise ValueError(f"force_full_layers index {li} out of range [0, {l_cnt})")

    # Resolve total_hot_slots and RTAQ reserve mask
    from fast_shared.mixed_bit_calibrator import allocate_moe_zipf_kkt

    if n_hot_per_layer is not None:
        n_hot_override = [int(v) for v in n_hot_per_layer]
        if len(n_hot_override) != l_cnt or any(v < 0 or v > e_cnt for v in n_hot_override):
            raise ValueError(f"Invalid n_hot_per_layer={n_hot_override} for L={l_cnt}, E={e_cnt}")
        # Rank experts within each layer using canonical Zipf-KKT scores
        alloc_full = allocate_moe_zipf_kkt(
            cal.traffic_counts,
            kl_layer,
            cal.expert_distortion,
            total_hot_slots=sum(n_hot_override),
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=(),
            rtaq_reserve_mask=None,
        )
        scores = alloc_full["scores"]
        n_hot = np.asarray(n_hot_override, dtype=np.int32)
        new_to_old = np.zeros((l_cnt, e_cnt), dtype=np.int32)
        old_to_new = np.zeros((l_cnt, e_cnt), dtype=np.int32)
        for li in range(l_cnt):
            order = np.argsort(scores[li])[::-1].astype(np.int32)
            new_to_old[li] = order
            old_to_new[li] = np.argsort(order).astype(np.int32)
        return {
            "n_hot": n_hot,
            "new_to_old": new_to_old,
            "old_to_new": old_to_new,
            "avg_bits": round(3.0 + float(np.sum(n_hot)) / float(l_cnt * e_cnt), 4),
            "force_full_layers": eff_floor,
            "rtaq_reserve_count": 0,
            "budget_regime": budget_regime,
        }

    total_hot_slots = int(round((float(target_avg_bits) - 3.0) * float(l_cnt * e_cnt)))
    total_hot_slots = max(0, min(l_cnt * e_cnt, total_hot_slots))

    floor_mask = np.zeros((l_cnt, e_cnt), dtype=bool)
    for li in eff_floor:
        floor_mask[li, :] = True

    rtaq_mask: np.ndarray | None = None
    if cal.rtaq_mask is not None:
        rtaq_mask = np.asarray(cal.rtaq_mask, dtype=bool)
    elif cal.rtaq_scores is not None and float(rtaq_reserve_frac) > 0.0:
        rem_after_floor = max(0, total_hot_slots - int(np.sum(floor_mask)))
        req_rtaq = min(rem_after_floor, int(round(float(rtaq_reserve_frac) * float(l_cnt * e_cnt))))
        rtaq_mask = _build_rtaq_mask_from_scores(
            cal.rtaq_scores, reserve_count=req_rtaq, exclude_mask=floor_mask
        )

    # Guard against auto-calibrated RTAQ overflow when total_hot_slots is tight (e.g. target=3.0)
    if rtaq_mask is not None and cal.source == "multidomain_calibrated":
        rem_after_floor = max(0, total_hot_slots - int(np.sum(floor_mask)))
        extra_rtaq = rtaq_mask & (~floor_mask)
        if int(np.sum(extra_rtaq)) > rem_after_floor:
            if cal.rtaq_scores is not None and rem_after_floor > 0:
                rtaq_mask = _build_rtaq_mask_from_scores(
                    cal.rtaq_scores, reserve_count=rem_after_floor, exclude_mask=floor_mask
                )
            else:
                rtaq_mask = None

    alloc = allocate_moe_zipf_kkt(
        cal.traffic_counts,
        kl_layer,
        cal.expert_distortion,
        total_hot_slots=total_hot_slots,
        budget_regime=budget_regime,
        pi_gamma=pi_gamma,
        impute_unvisited=impute_unvisited,
        force_full_layers=eff_floor,
        rtaq_reserve_mask=rtaq_mask,
    )
    rtaq_count = int(np.sum(rtaq_mask)) if rtaq_mask is not None else 0
    return {
        "n_hot": alloc["n_hot"],
        "new_to_old": alloc["new_to_old"],
        "old_to_new": alloc["old_to_new"],
        "avg_bits": alloc["avg_bits"],
        "force_full_layers": eff_floor,
        "rtaq_reserve_count": rtaq_count,
        "budget_regime": budget_regime,
    }


def _clean_config_quantization_overrides(cfg_raw: dict[str, Any], num_layers: int) -> None:
    """Drop stale per-layer `switch_mlp` quantization overrides replaced by mixed-bit tensors."""
    replaced_suffixes = (
        ".mlp.switch_mlp.gate_proj",
        ".mlp.switch_mlp.up_proj",
        ".mlp.switch_mlp.gate_up_proj",
        ".mlp.switch_mlp.down_proj",
        ".mlp.experts.gate_proj",
        ".mlp.experts.up_proj",
        ".mlp.experts.gate_up_proj",
        ".mlp.experts.down_proj",
    )
    for tbl_key in ("quantization", "quantization_config"):
        tbl = cfg_raw.get(tbl_key)
        if not isinstance(tbl, dict):
            continue
        for k in list(tbl.keys()):
            if any(k.endswith(sfx) or k.endswith(sfx + ".weight") for sfx in replaced_suffixes):
                m = _LAYER_KEY_RE.match(k)
                if m is not None and 0 <= int(m.group("layer")) < int(num_layers):
                    tbl.pop(k, None)


def _copy_auxiliary_files(source_dir: Path, output_dir: Path) -> None:
    """Copy tokenizer, chat template, and auxiliary JSON/Python metadata files verbatim."""
    skip_exact = {"config.json", "model.safetensors.index.json", "expert_permutation.json"}
    for item in sorted(source_dir.iterdir()):
        if item.name in skip_exact or item.name.endswith(".safetensors") or item.name.startswith("."):
            continue
        if item.is_file():
            shutil.copy2(item, output_dir / item.name)


def pack_mixed_bit_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    target_avg_bits: float = DEFAULT_TARGET_AVG_BITS,
    calibration_path: str | Path | None = None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None = None,
    run_calibration: bool | None = None,
    calibration_prompts: Sequence[str] | None = None,
    n_hot_per_layer: Sequence[int] | None = None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None = None,
    budget_regime: str = "storage",
    pi_gamma: float = DEFAULT_PI_GAMMA,
    impute_unvisited: str = "median",
    force_full_layers: Sequence[int] | None = None,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    allow_quantized_router: bool = False,
    quantize_router_bits: int | None = None,
    center_quantized_router: bool = True,
    center_router_for_bf16_output: bool = False,
    min_router_common_mode_energy_frac: float | None = None,
    strip_vision: bool = False,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    verify_routing: bool = True,
    device: str = "cpu",
    scale_dtype: str = "bfloat16",
    gptq_damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> PackMixedReport:
    """Stream-pack a Qwen4 checkpoint into offline-permuted `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64`."""
    sdir = Path(source_dir).resolve()
    odir = Path(output_dir).resolve()
    if sdir == odir:
        raise ValueError("output_dir must differ from source_dir (never overwrite source in place)")
    if not (sdir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {sdir}")
    if calibration_path is not None and calibration is not None:
        raise ValueError("Provide at most one of calibration_path or calibration")
    if quantize_router_bits is not None:
        if not allow_quantized_router:
            raise ValueError(
                "quantize_router_bits requires allow_quantized_router=True "
                "(default mlp.gate floor is unquantized >= BF16)."
            )
        if isinstance(quantize_router_bits, bool) or not isinstance(quantize_router_bits, int):
            raise ValueError(
                f"quantize_router_bits must be an int in {sorted(ALLOWED_QUANT_BITS)}, got {quantize_router_bits!r}"
            )
        if quantize_router_bits not in ALLOWED_QUANT_BITS:
            raise ValueError(
                f"Unsupported quantize_router_bits={quantize_router_bits}; expected one of {sorted(ALLOWED_QUANT_BITS)}"
            )
        if center_router_for_bf16_output:
            raise ValueError(
                "quantize_router_bits and center_router_for_bf16_output=True are mutually exclusive."
            )

    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_pack_mixed",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ) as lock_info:
        return _pack_mixed_bit_checkpoint_guarded(
            sdir=sdir,
            odir=odir,
            target_avg_bits=target_avg_bits,
            calibration_path=calibration_path,
            calibration=calibration,
            run_calibration=run_calibration,
            calibration_prompts=calibration_prompts,
            n_hot_per_layer=n_hot_per_layer,
            permutations=permutations,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=rtaq_reserve_frac,
            allow_quantized_router=allow_quantized_router,
            quantize_router_bits=quantize_router_bits,
            center_quantized_router=center_quantized_router,
            center_router_for_bf16_output=center_router_for_bf16_output,
            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
            strip_vision=strip_vision,
            max_shard_bytes=max_shard_bytes,
            verify_routing=verify_routing,
            device=device,
            scale_dtype=scale_dtype,
            gptq_damp_ratio=gptq_damp_ratio,
            lock_info=lock_info,
        )


def _pack_mixed_bit_checkpoint_guarded(
    *,
    sdir: Path,
    odir: Path,
    target_avg_bits: float,
    calibration_path: str | Path | None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None,
    run_calibration: bool | None,
    calibration_prompts: Sequence[str] | None,
    n_hot_per_layer: Sequence[int] | None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None,
    budget_regime: str,
    pi_gamma: float,
    impute_unvisited: str,
    force_full_layers: Sequence[int] | None,
    rtaq_reserve_frac: float,
    allow_quantized_router: bool,
    quantize_router_bits: int | None,
    center_quantized_router: bool,
    center_router_for_bf16_output: bool,
    min_router_common_mode_energy_frac: float | None,
    strip_vision: bool,
    max_shard_bytes: int,
    verify_routing: bool,
    device: str,
    scale_dtype: str,
    gptq_damp_ratio: float,
    lock_info: Any,
) -> PackMixedReport:
    import mlx.core as mx

    from .model import Qwen4Config

    cfg_raw = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    eff_scale_dtype = (
        "float16"
        if str(scale_dtype).strip().lower() in ("float16", "f16", "fp16")
        else "bfloat16"
    )
    config = Qwen4Config.from_model_dir(sdir)
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    locations, src_meta = _scan_checkpoint_tensors(sdir)
    source_total_bytes = sum(loc.nbytes for loc in locations.values())
    prefixes, router_by_layer, moe_by_layer, passthrough_keys = _group_layer_tensors(locations, l_cnt)

    # 1. Fail-fast router precision check (`mlp.gate >= BF16`!) + S2 opt-in pre-flight checks
    _validate_routers(router_by_layer, l_cnt, allow_quantized_router=allow_quantized_router)
    if min_router_common_mode_energy_frac is not None:
        if isinstance(min_router_common_mode_energy_frac, bool):
            raise ValueError(
                "min_router_common_mode_energy_frac must be a float in [0.0, 1.0], not bool"
            )
        min_cm_val = float(min_router_common_mode_energy_frac)
        if not math.isfinite(min_cm_val) or not (0.0 <= min_cm_val <= 1.0):
            raise ValueError(
                f"min_router_common_mode_energy_frac must be finite in [0.0, 1.0], got {min_router_common_mode_energy_frac!r}"
            )
    if quantize_router_bits is not None or center_router_for_bf16_output:
        if (quantize_router_bits is not None and center_quantized_router) or center_router_for_bf16_output:
            # Fail-fast G3 config guard BEFORE calibration or output_dir creation!
            resolve_router_activation(cfg_raw, explicit_activation="softmax")
        for li in range(l_cnt):
            r_map = router_by_layer[li]
            w_loc = r_map["weight"]
            has_quant_aux = any(k in r_map for k in ("scales", "biases", "weight_scale_inv"))
            if has_quant_aux or w_loc.dtype not in _FLOAT_DTYPES:
                raise ValueError(
                    f"Layer {li}: refusing router centering/re-quantization on already-quantized "
                    f"or non-float router {w_loc.key!r} (dtype={w_loc.dtype}, fields={sorted(r_map)}; "
                    "no double quantization)."
                )
            if len(w_loc.shape) != 2 or int(w_loc.shape[0]) < 2:
                raise ValueError(
                    f"Layer {li}: invalid MoE router shape {w_loc.shape} for {w_loc.key!r} (expected 2D with E >= 2)"
                )
            if quantize_router_bits is not None and int(w_loc.shape[1]) % DEFAULT_GROUP_SIZE != 0:
                raise ValueError(
                    f"Layer {li}: router hidden_size={int(w_loc.shape[1])} not divisible by group_size={DEFAULT_GROUP_SIZE}"
                )

    # 2. Resolve calibration & Zipf-KKT allocation plan
    eff_regime = str(budget_regime)
    if n_hot_per_layer is not None and permutations is not None:
        cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=np.ones((l_cnt, e_cnt), dtype=np.float64),
            source="explicit_plan",
        )
    elif calibration_path is not None:
        cal = MixedBitCalibration.from_json_file(
            calibration_path, num_layers=l_cnt, num_experts=e_cnt
        )
        if cal.expert_distortion is None:
            dist = compute_expert_distortion_from_shards(sdir, device=device)
            cal = MixedBitCalibration(
                traffic_counts=cal.traffic_counts,
                expert_distortion=dist,
                kl_frozen_layer=cal.kl_frozen_layer,
                rtaq_mask=cal.rtaq_mask,
                rtaq_scores=cal.rtaq_scores,
                source=f"{cal.source}+shard_distortion",
                metadata=cal.metadata,
            )
    elif calibration is not None:
        cal = (
            calibration
            if isinstance(calibration, MixedBitCalibration)
            else MixedBitCalibration.from_dict(
                calibration, num_layers=l_cnt, num_experts=e_cnt, source="in_memory"
            )
        )
        if cal.expert_distortion is None:
            dist = compute_expert_distortion_from_shards(sdir, device=device)
            cal = MixedBitCalibration(
                traffic_counts=cal.traffic_counts,
                expert_distortion=dist,
                kl_frozen_layer=cal.kl_frozen_layer,
                rtaq_mask=cal.rtaq_mask,
                rtaq_scores=cal.rtaq_scores,
                source=f"{cal.source}+shard_distortion",
                metadata=cal.metadata,
            )
    elif run_calibration is True or (
        run_calibration is None
        and n_hot_per_layer is None
        and (sdir / "tiktoken.model").is_file()
        and (sdir / "tokenizer_config.json").is_file()
    ):
        cal = calibrate_qwen4_mixed_bit(
            sdir,
            prompts=calibration_prompts,
            rtaq_reserve_frac=rtaq_reserve_frac,
            device=device,
        )
    else:
        # Distortion-only shard streaming (DuoRate decode-read regime: never raw frequency without distortion!)
        dist = compute_expert_distortion_from_shards(sdir, device=device)
        cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=dist,
            kl_frozen_layer=np.maximum(np.mean(dist, axis=1), 1e-12),
            source="shard_distortion_only",
        )
        eff_regime = "decode_read"

    plan = _solve_allocation_plan(
        config,
        cal,
        target_avg_bits=target_avg_bits,
        budget_regime=eff_regime,
        pi_gamma=pi_gamma,
        impute_unvisited=impute_unvisited,
        force_full_layers=force_full_layers,
        rtaq_reserve_frac=rtaq_reserve_frac,
        n_hot_per_layer=n_hot_per_layer,
        permutations=permutations,
    )
    n_hot_arr: np.ndarray = plan["n_hot"]
    new_to_old: np.ndarray = plan["new_to_old"]
    old_to_new: np.ndarray = plan["old_to_new"]

    # 3. Stream pass-through tensors and layer-by-layer permuted mixed-bit MoE layers
    odir.mkdir(parents=True, exist_ok=True)
    out_meta = dict(src_meta)
    out_meta["format"] = "pt"
    out_meta["fast_qwen4_mixed_bit_format"] = "qwen4_mixed_q4_q3_g64_v1"
    writer = _StreamingSafetensorsWriter(
        odir, max_shard_bytes=max_shard_bytes, metadata=out_meta
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)

    hot_bit_exact_layers = 0
    cold_requant_experts = 0
    perm_reports: list[PermutationVerificationReport] = []
    router_centering_receipts: list[dict[str, Any]] = []
    router_centering_applied = 0
    max_perm_diff = 0.0

    if quantize_router_bits is not None:
        from fast_shared.gptq_mlx_packer import _quantize_gptq_arrays_core, pack_q_int_u32

    try:
        with ExitStack() as stack:
            fp_cache = {
                sp: stack.enter_context(sp.open("rb"))
                for sp in sorted({loc.shard for loc in locations.values()})
            }

            # Stream pass-through tensors in shard/offset order for sequential disk I/O
            ordered_pt = sorted(
                passthrough_keys,
                key=lambda k: (str(locations[k].shard), locations[k].data_start),
            )
            for k in ordered_pt:
                if strip_vision and k.startswith(("visual.", "vision_tower.", "vision_model.")):
                    continue
                loc = locations[k]
                writer.add_raw(loc.key, loc.dtype, loc.shape, _read_raw_bytes(loc, fp_cache))

            # Stream decoder layers one at a time (peak ~1 layer in RAM)
            for li in range(l_cnt):
                prefix = prefixes.get(li, "")
                perm_l = new_to_old[li]
                n_hot_l = int(n_hot_arr[li])
                perm_mx = mx.array(perm_l, dtype=mx.int32)

                # 3a. Permute router (`mlp.gate`) rows by exact `perm_l`
                r_locs = router_by_layer[li]
                r_w_loc = r_locs["weight"]
                w_gate_orig = _read_tensor_mx(r_w_loc, fp_cache)
                w_gate_perm = w_gate_orig[perm_mx]
                mx.eval(w_gate_orig, w_gate_perm)  # guard: allow-eval

                b_gate_orig = None
                b_gate_perm = None
                if "bias" in r_locs:
                    b_gate_orig = _read_tensor_mx(r_locs["bias"], fp_cache)
                    b_gate_perm = b_gate_orig[perm_mx]
                    mx.eval(b_gate_orig, b_gate_perm)  # guard: allow-eval

                if "scales" in r_locs or r_w_loc.dtype not in _FLOAT_DTYPES:
                    if quantize_router_bits is not None or center_router_for_bf16_output:
                        raise ValueError(
                            f"Layer {li}: refusing router centering/re-quantization on already-quantized "
                            f"or non-float router {r_w_loc.key!r} (dtype={r_w_loc.dtype}; no double quantization)."
                        )
                    # Only reachable when allow_quantized_router=True
                    if "scales" in r_locs:
                        s_perm = _read_tensor_mx(r_locs["scales"], fp_cache)[perm_mx]
                        writer.add_mx(r_locs["scales"].key, s_perm)
                    if "biases" in r_locs:
                        bi_perm = _read_tensor_mx(r_locs["biases"], fp_cache)[perm_mx]
                        writer.add_mx(r_locs["biases"].key, bi_perm)
                    writer.add_mx(r_w_loc.key, w_gate_perm)
                else:
                    if verify_routing:
                        rep = verify_permutation_invariance(
                            w_gate_orig,
                            w_gate_perm,
                            perm_l,
                            bias_orig=b_gate_orig,
                            bias_perm=b_gate_perm,
                            top_k=config.num_experts_per_tok,
                            layer_idx=li,
                            n_hot=n_hot_l,
                        )
                        perm_reports.append(rep)
                        max_perm_diff = max(
                            max_perm_diff, rep.max_full_logit_abs_diff, rep.max_topk_logit_abs_diff
                        )
                        if not rep.passed:
                            raise RuntimeError(
                                f"Layer {li}: router permutation invariance check failed: {rep.to_dict()}"
                            )

                    if quantize_router_bits is not None:
                        w_gate_perm_np = _mx_float_to_np_f32(w_gate_perm, wire_dtype=r_w_loc.dtype)
                        b_gate_perm_np = (
                            _mx_float_to_np_f32(b_gate_perm, wire_dtype=r_locs["bias"].dtype)
                            if b_gate_perm is not None
                            else None
                        )
                        if center_quantized_router:
                            c_res = center_softmax_moe_router_weights(
                                w_gate_perm_np,
                                bias=b_gate_perm_np,
                                router_activation="softmax",
                                target_path="quantized",
                                tensor_key=r_w_loc.key,
                                model_config=cfg_raw,
                                min_common_mode_energy_frac=min_router_common_mode_energy_frac,
                                bits=int(quantize_router_bits),
                            )
                            w_for_quant_np = c_res.weight.astype(np.float32, copy=False)
                            router_centering_receipts.append(
                                {"layer_idx": li, "key": r_w_loc.key, **c_res.to_receipt_dict()}
                            )
                            if c_res.applied:
                                router_centering_applied += 1
                        else:
                            w_for_quant_np = w_gate_perm_np

                        q_int, q_sc_f32, q_bi_f32, _, used_q_dtype, _ = _quantize_gptq_arrays_core(
                            w_for_quant_np,
                            None,
                            bits=int(quantize_router_bits),
                            group_size=DEFAULT_GROUP_SIZE,
                            scale_dtype=eff_scale_dtype,
                        )
                        w_packed_u32 = pack_q_int_u32(q_int, bits=int(quantize_router_bits))
                        r_prefix = r_w_loc.key[: -len(".weight")]
                        writer.add_raw(
                            r_w_loc.key,
                            "U32",
                            tuple(int(d) for d in w_packed_u32.shape),
                            np.ascontiguousarray(w_packed_u32, dtype=np.dtype("<u4")).tobytes(order="C"),
                        )
                        if used_q_dtype == mx.float16:
                            sc_wire = np.ascontiguousarray(q_sc_f32, dtype=np.dtype("<f2")).tobytes(order="C")
                            bi_wire = np.ascontiguousarray(q_bi_f32, dtype=np.dtype("<f2")).tobytes(order="C")
                            sc_dt = "F16"
                        else:
                            sc_wire = _np_f32_to_bf16_bytes(q_sc_f32)
                            bi_wire = _np_f32_to_bf16_bytes(q_bi_f32)
                            sc_dt = "BF16"
                        writer.add_raw(
                            f"{r_prefix}.scales",
                            sc_dt,
                            tuple(int(d) for d in q_sc_f32.shape),
                            sc_wire,
                        )
                        writer.add_raw(
                            f"{r_prefix}.biases",
                            sc_dt,
                            tuple(int(d) for d in q_bi_f32.shape),
                            bi_wire,
                        )
                    elif center_router_for_bf16_output:
                        w_gate_perm_np = _mx_float_to_np_f32(w_gate_perm, wire_dtype=r_w_loc.dtype)
                        b_gate_perm_np = (
                            _mx_float_to_np_f32(b_gate_perm, wire_dtype=r_locs["bias"].dtype)
                            if b_gate_perm is not None
                            else None
                        )
                        c_res = center_softmax_moe_router_weights(
                            w_gate_perm_np,
                            bias=b_gate_perm_np,
                            router_activation="softmax",
                            target_path="bf16_output_export",
                            tensor_key=r_w_loc.key,
                            model_config=cfg_raw,
                            min_common_mode_energy_frac=min_router_common_mode_energy_frac,
                        )
                        router_centering_receipts.append(
                            {"layer_idx": li, "key": r_w_loc.key, **c_res.to_receipt_dict()}
                        )
                        if c_res.applied:
                            router_centering_applied += 1
                            writer.add_raw(
                                r_w_loc.key,
                                "BF16",
                                tuple(int(d) for d in c_res.weight.shape),
                                _np_f32_to_bf16_bytes(c_res.weight),
                            )
                        else:
                            writer.add_mx(r_w_loc.key, w_gate_perm)
                    else:
                        # Default path: bit-exact uncentered BF16 router (fs-n9uj exclusion fence!)
                        writer.add_mx(r_w_loc.key, w_gate_perm)

                if b_gate_perm is not None:
                    writer.add_mx(r_locs["bias"].key, b_gate_perm)
                del w_gate_orig, w_gate_perm, b_gate_orig, b_gate_perm

                # 3b. Permute & pack SwitchGLU experts: [0, n_hot) Q4_g64 | [n_hot, E) Q3_g64
                gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                sw_prefix = f"{prefix}layers.{li}.mlp.switch_mlp."

                hot_ids = perm_l[:n_hot_l]
                cold_ids = perm_l[n_hot_l:]
                layer_hot_exact = True

                if n_hot_l > 0:
                    (gu4_w, gu4_s, gu4_b), gu_exact = _slice_or_quantize_experts(
                        gu_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                    )
                    (dn4_w, dn4_s, dn4_b), dn_exact = _slice_or_quantize_experts(
                        dn_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                    )
                    layer_hot_exact = bool(gu_exact and dn_exact)
                    if layer_hot_exact:
                        hot_bit_exact_layers += 1
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.weight", gu4_w)
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.scales", gu4_s)
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.biases", gu4_b)
                    writer.add_mx(sw_prefix + "down_proj_q4.weight", dn4_w)
                    writer.add_mx(sw_prefix + "down_proj_q4.scales", dn4_s)
                    writer.add_mx(sw_prefix + "down_proj_q4.biases", dn4_b)
                    del gu4_w, gu4_s, gu4_b, dn4_w, dn4_s, dn4_b

                if n_hot_l < e_cnt:
                    (gu3_w, gu3_s, gu3_b), _ = _slice_or_quantize_experts(
                        gu_src, cold_ids, target_bits=3, scale_dtype=scale_dtype
                    )
                    (dn3_w, dn3_s, dn3_b), _ = _slice_or_quantize_experts(
                        dn_src, cold_ids, target_bits=3, scale_dtype=scale_dtype
                    )
                    cold_requant_experts += int(cold_ids.size)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.weight", gu3_w)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.scales", gu3_s)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.biases", gu3_b)
                    writer.add_mx(sw_prefix + "down_proj_q3.weight", dn3_w)
                    writer.add_mx(sw_prefix + "down_proj_q3.scales", dn3_s)
                    writer.add_mx(sw_prefix + "down_proj_q3.biases", dn3_b)
                    del gu3_w, gu3_s, gu3_b, dn3_w, dn3_s, dn3_b

                writer.add_mx(sw_prefix + "n_hot", mx.array([n_hot_l], dtype=mx.uint32))
                del gu_src, dn_src
                mx.clear_cache()

        shard_names, _, output_total_bytes = writer.finalize()
    except Exception:
        writer.cleanup()
        raise
    finally:
        mx.set_default_device(prev_dev)
        gc.collect()
        mx.clear_cache()

    # 4. Copy auxiliary files + write config.json (`mixed_bit_experts`) & `expert_permutation.json`
    _copy_auxiliary_files(sdir, odir)

    n_hot_list = [int(v) for v in n_hot_arr.tolist()]
    new_to_old_list = [[int(x) for x in row] for row in new_to_old.tolist()]
    old_to_new_list = [[int(x) for x in row] for row in old_to_new.tolist()]
    created_utc = datetime.now(timezone.utc).isoformat()

    manifest: dict[str, Any] = {
        "format": "qwen4_mixed_q4_q3_g64_v1",
        "created_utc": created_utc,
        "source_dir": str(sdir),
        "num_layers": l_cnt,
        "num_experts": e_cnt,
        "hot_bits": 4,
        "cold_bits": 3,
        "group_size": DEFAULT_GROUP_SIZE,
        "mode": "affine",
        "scale_dtype": eff_scale_dtype,
        "gptq_damp_ratio": float(gptq_damp_ratio),
        "target_avg_bits": float(target_avg_bits),
        "achieved_avg_bits": float(plan["avg_bits"]),
        "budget_regime": str(plan["budget_regime"]),
        "pi_gamma": float(pi_gamma),
        "impute_unvisited": str(impute_unvisited),
        "force_full_layers": list(plan["force_full_layers"]),
        "rtaq_reserve_count": int(plan["rtaq_reserve_count"]),
        "calibration_source": cal.source,
        "n_hot_per_layer": n_hot_list,
        "new_to_old": new_to_old_list,
        "old_to_new": old_to_new_list,
        "router_verification": [r.to_dict() for r in perm_reports],
    }
    if router_centering_receipts or quantize_router_bits is not None or center_router_for_bf16_output:
        manifest["router_centering"] = router_centering_receipts
        manifest["quantize_router_bits"] = (
            int(quantize_router_bits) if quantize_router_bits is not None else None
        )
    final_lock_telemetry = lock_info.finalize() if lock_info is not None else None
    if final_lock_telemetry is not None:
        manifest["lock_telemetry"] = final_lock_telemetry
    manifest_path = odir / "expert_permutation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    _clean_config_quantization_overrides(cfg_raw, l_cnt)
    if quantize_router_bits is not None:
        r_override = {
            "group_size": DEFAULT_GROUP_SIZE,
            "bits": int(quantize_router_bits),
            "mode": "affine",
        }
        q_tables: list[dict[str, Any]] = []
        for tbl_src in (cfg_raw, cfg_raw.get("text_config")):
            if isinstance(tbl_src, dict):
                for qk in ("quantization", "quantization_config"):
                    if isinstance(tbl_src.get(qk), dict):
                        q_tables.append(tbl_src[qk])
        for tbl in q_tables:
            for li in range(l_cnt):
                r_prefix = router_by_layer[li]["weight"].key[: -len(".weight")]
                r_canon = f"layers.{li}.mlp.gate"
                tbl.pop(f"{r_prefix}.weight", None)
                if r_canon != r_prefix:
                    tbl.pop(r_canon, None)
                    tbl.pop(f"{r_canon}.weight", None)
                tbl[r_prefix] = dict(r_override)
    mixed_meta = {
        "format": "qwen4_mixed_q4_q3_g64_v1",
        "hot_bits": 4,
        "cold_bits": 3,
        "group_size": DEFAULT_GROUP_SIZE,
        "mode": "affine",
        "scale_dtype": eff_scale_dtype,
        "gptq_damp_ratio": float(gptq_damp_ratio),
        "target_avg_bits": float(target_avg_bits),
        "achieved_avg_bits": float(plan["avg_bits"]),
        "budget_regime": str(plan["budget_regime"]),
        "pi_gamma": float(pi_gamma),
        "impute_unvisited": str(impute_unvisited),
        "force_full_layers": list(plan["force_full_layers"]),
        "rtaq_reserve_count": int(plan["rtaq_reserve_count"]),
        "n_hot_per_layer": n_hot_list,
        "expert_permutation": new_to_old_list,
        "expert_permutation_file": manifest_path.name,
    }
    cfg_raw["mixed_bit_experts"] = mixed_meta
    if isinstance(cfg_raw.get("text_config"), dict):
        cfg_raw["text_config"]["mixed_bit_experts"] = mixed_meta
    (odir / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")

    all_verified = bool(perm_reports) and all(r.passed for r in perm_reports)
    return PackMixedReport(
        source_dir=str(sdir),
        output_dir=str(odir),
        num_layers=l_cnt,
        num_experts=e_cnt,
        target_avg_bits=float(target_avg_bits),
        achieved_avg_bits=float(plan["avg_bits"]),
        budget_regime=str(plan["budget_regime"]),
        pi_gamma=float(pi_gamma),
        impute_unvisited=str(impute_unvisited),
        force_full_layers=list(plan["force_full_layers"]),
        rtaq_reserve_count=int(plan["rtaq_reserve_count"]),
        n_hot_per_layer=n_hot_list,
        hot_q4_preserved_bit_exact_layers=hot_bit_exact_layers,
        cold_q3_requantized_experts=cold_requant_experts,
        output_shards=shard_names,
        output_total_bytes=output_total_bytes,
        source_total_bytes=source_total_bytes,
        bytes_saved=int(source_total_bytes - output_total_bytes),
        permutation_max_abs_diff=max_perm_diff,
        all_routers_verified_exact=all_verified,
        calibration_source=cal.source,
        manifest_path=str(manifest_path),
        router_centering_applied_layers=router_centering_applied,
        quantize_router_bits=(int(quantize_router_bits) if quantize_router_bits is not None else None),
        lock_telemetry=final_lock_telemetry,
    )


__all__ = [
    "DEFAULT_FACTUAL_FLOOR_LAYERS",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_MAX_SHARD_BYTES",
    "DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS",
    "DEFAULT_PI_GAMMA",
    "DEFAULT_RTAQ_RESERVE_FRAC",
    "DEFAULT_TARGET_AVG_BITS",
    "MixedBitCalibration",
    "PackMixedReport",
    "PermutationVerificationReport",
    "calibrate_qwen4_mixed_bit",
    "compute_expert_distortion_from_shards",
    "pack_mixed_bit_checkpoint",
    "verify_permutation_invariance",
]
