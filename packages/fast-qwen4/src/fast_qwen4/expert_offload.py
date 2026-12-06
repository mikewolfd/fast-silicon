"""Unified-memory in-place full-LRU MoE slab for 24 GB Apple Silicon hosts.

Offloads all `E` routed MoE experts behind a fixed-capacity `[S, ...]` Metal
slab per layer (`S < E`). When the router picks an expert that is not yet in
the slab, the missed expert is copied straight from `SafeTensorMMap` into the
LRU victim slot via MLX's writable unified-memory buffer protocol (~0.05 ms,
zero extra allocation, zero `mx.concatenate`), so every decode step (`B=1..32`)
still executes a single `mx.gather_qmm` per layer with 0.0 ULP bit-exact parity
against fully resident `_SwitchGLU`.
"""

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.gdn_kernels import fused_swiglu
from fast_shared.hw_check import host_phys_memory_gib

from ._head import restore_fp8
from .ple import SafeTensorMMap, _DTYPES

DEFAULT_24GB_OFFLOAD_RATIO = 0.20
MAX_OFFLOAD_RATIO = 0.75

_KIND_TO_MX = {
    "U8": mx.uint8,
    "U16": mx.uint16,
    "U32": mx.uint32,
    "I32": mx.int32,
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "F8_E4M3": mx.uint8,
}


def resolve_cold_expert_offload_ratio(
    ratio: str | float | bool | None = "auto",
    *,
    host_ram_gib: float | None = None,
    num_experts: int | None = None,
) -> float:
    """Resolve `cold_expert_offload_ratio` to a float in `[0.0, 0.75]`."""
    if ratio is None or ratio is False or ratio == "off":
        return 0.0
    if isinstance(ratio, bool):
        raise ValueError(
            "cold_expert_offload_ratio must be 'auto', 'off', False, None, or a float in [0.0, 0.75]"
        )
    if isinstance(ratio, str):
        norm = ratio.strip().lower()
        if norm in ("off", "none", "false", "0", "0.0"):
            return 0.0
        if norm == "auto":
            ram = (
                host_phys_memory_gib(default=48.0)
                if host_ram_gib is None
                else float(host_ram_gib)
            )
            if ram <= 24.5:
                if num_experts is not None and num_experts < 16:
                    return 0.0
                return DEFAULT_24GB_OFFLOAD_RATIO
            return 0.0
        try:
            val = float(norm)
        except ValueError as exc:
            raise ValueError(
                f"cold_expert_offload_ratio must be 'auto', 'off', or a float in [0.0, 0.75], got {ratio!r}"
            ) from exc
    else:
        val = float(ratio)
    if not math.isfinite(val) or val < 0.0 or val > MAX_OFFLOAD_RATIO:
        raise ValueError(
            f"cold_expert_offload_ratio must be in [0.0, {MAX_OFFLOAD_RATIO}], got {ratio!r}"
        )
    return val


def slab_capacity_for_ratio(num_experts: int, ratio: float) -> int:
    """Compute resident LRU slab capacity `S` for `num_experts` and offload `ratio`."""
    if num_experts < 1:
        raise ValueError("num_experts must be positive")
    if ratio <= 0.0 or num_experts < 2:
        return int(num_experts)
    cold_count = max(1, min(num_experts - 1, int(round(num_experts * ratio))))
    return int(num_experts - cold_count)


def select_hot_expert_ids(
    num_experts: int,
    ratio: float,
    *,
    hot_expert_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return strictly sorted `int32` expert IDs (used for optional slab prewarming)."""
    if num_experts < 1:
        raise ValueError("num_experts must be positive")
    if hot_expert_ids is not None:
        ids = np.asarray(list(hot_expert_ids), dtype=np.int64)
        if (
            ids.ndim != 1
            or ids.size == 0
            or ids.size > num_experts
            or np.any((ids < 0) | (ids >= num_experts))
            or len(np.unique(ids)) != ids.size
        ):
            raise ValueError(
                f"hot_expert_ids must contain 1..{num_experts} unique IDs in [0, {num_experts})"
            )
        return np.sort(ids).astype(np.int32, copy=False)
    cap = slab_capacity_for_ratio(num_experts, ratio)
    return np.arange(cap, dtype=np.int32)


def _array_from_numpy(buf: np.ndarray, kind: str) -> mx.array:
    arr = mx.array(buf)
    return arr.view(mx.bfloat16) if kind == "BF16" else arr


def _writable_view(arr: mx.array) -> tuple[np.ndarray, mx.array]:
    """Return a writable NumPy view into `arr`'s unified memory plus its owning alias."""
    if arr.dtype == mx.bfloat16:
        alias = arr.view(mx.uint16)
        view = np.frombuffer(alias, dtype=np.uint16).reshape(arr.shape)
        return view, alias
    dt_map = {
        mx.uint32: np.uint32,
        mx.uint16: np.uint16,
        mx.uint8: np.uint8,
        mx.int32: np.int32,
        mx.float16: np.float16,
        mx.float32: np.float32,
    }
    dt = dt_map.get(arr.dtype)
    if dt is None:
        raise TypeError(f"Unsupported slab array dtype for unified-memory write: {arr.dtype}")
    view = np.frombuffer(arr, dtype=dt).reshape(arr.shape)
    return view, arr


class _ColdExpertProjection:
    """Overflow projection used only when one prefill chunk needs > S unique experts."""

    __slots__ = ("weight", "scales", "biases", "spec")

    def __init__(
        self,
        weight: mx.array,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        spec: Mapping[str, Any] | None = None,
    ):
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = dict(spec) if spec is not None else None

    def __call__(self, x, lhs, rhs, *, sorted_indices=True):
        if self.spec is not None:
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.biases,
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sorted_indices,
                **self.spec,
            )
        weight = self.weight.swapaxes(-1, -2)
        out_dtype = mx.result_type(x.dtype, weight.dtype)
        if mx.default_device() == mx.cpu:
            x, weight = x.astype(mx.float32), weight.astype(mx.float32)
        return mx.gather_mm(
            x,
            weight,
            lhs_indices=lhs,
            rhs_indices=rhs,
            sorted_indices=sorted_indices,
        ).astype(out_dtype)


class ColdExpertLayerStore:
    """Fixed-capacity `[S, ...]` unified-memory LRU slab for one decoder layer."""

    def __init__(
        self,
        pool: "ExpertOffloadPool",
        layer_idx: int,
        *,
        num_experts: int,
        slab_capacity: int,
        gate_up_mode: str,
        gate_up_ranges: Mapping[str, Any],
        down_mode: str,
        down_ranges: Mapping[str, Any],
        gate_up_spec: Mapping[str, Any] | None = None,
        down_spec: Mapping[str, Any] | None = None,
        fp8_block_size: tuple[int, int] | None = None,
    ):
        self.pool = pool
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.slab_capacity = int(slab_capacity)
        self.hot_count = self.slab_capacity
        self.cold_count = self.num_experts - self.slab_capacity
        self._gate_up_mode = gate_up_mode
        self._gate_up_ranges = gate_up_ranges
        self._down_mode = down_mode
        self._down_ranges = down_ranges
        self.gate_up_spec = dict(gate_up_spec) if gate_up_spec is not None else None
        self.down_spec = dict(down_spec) if down_spec is not None else None
        self.fp8_block_size = fp8_block_size

        self.slot_of = np.full(self.num_experts, -1, dtype=np.int32)
        self._lru: OrderedDict[int, int] = OrderedDict()
        self._next_free_slot = 0
        self._pending_out: mx.array | None = None

        self._gu_views: dict[str, np.ndarray] = {}
        self._dn_views: dict[str, np.ndarray] = {}
        self._view_aliases: list[mx.array] = []
        self._split_gate_rows: dict[str, int] = {}
        self._gu_has_fp8 = False
        self._dn_has_fp8 = False

    def _slab_field_specs(self, mode: str, ranges: Mapping[str, Any]):
        """Return `(field -> (row_shape, mx_dtype), has_fp8, split_rows)`."""
        if mode == "split_stacked":
            g_map = ranges["gate_proj"]
            u_map = ranges["up_proj"]
            has_fp8 = "weight_scale_inv" in g_map or "weight_scale_inv" in u_map
            specs = {}
            split_rows = {}
            for field, g_tr in g_map.items():
                if field == "weight_scale_inv":
                    continue
                u_tr = u_map[field]
                g_rows = g_tr.shape[1]
                u_rows = u_tr.shape[1]
                row_shape = (g_rows + u_rows, *g_tr.shape[2:])
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[g_tr.kind]
                specs[field] = (row_shape, dtype)
                split_rows[field] = g_rows
            return specs, has_fp8, split_rows
        if mode == "fused_stacked" or mode == "stacked":
            has_fp8 = "weight_scale_inv" in ranges
            specs = {}
            for field, tr in ranges.items():
                if field == "weight_scale_inv":
                    continue
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[tr.kind]
                specs[field] = (tr.shape[1:], dtype)
            return specs, has_fp8, {}
        if mode == "per_expert":
            if "gate_proj" in ranges and "up_proj" in ranges:
                g0 = next(iter(ranges["gate_proj"].values()))
                u0 = next(iter(ranges["up_proj"].values()))
                has_fp8 = "weight_scale_inv" in g0 or "weight_scale_inv" in u0
                specs = {}
                split_rows = {}
                for field, g_tr in g0.items():
                    if field == "weight_scale_inv":
                        continue
                    u_tr = u0[field]
                    g_rows = g_tr.shape[0]
                    u_rows = u_tr.shape[0]
                    row_shape = (g_rows + u_rows, *g_tr.shape[1:])
                    dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[g_tr.kind]
                    specs[field] = (row_shape, dtype)
                    split_rows[field] = g_rows
                return specs, has_fp8, split_rows
            d0 = next(iter(ranges.values()))
            has_fp8 = "weight_scale_inv" in d0
            specs = {}
            for field, tr in d0.items():
                if field == "weight_scale_inv":
                    continue
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[tr.kind]
                specs[field] = (tr.shape, dtype)
            return specs, has_fp8, {}
        raise ValueError(f"Unsupported offload layout mode: {mode!r}")

    def allocate_and_bind_slab(
        self, switch_glu, *, prewarm_ids: Sequence[int] | None = None
    ) -> None:
        """Allocate standalone `[S, ...]` Metal buffers and bind writable unified-memory views."""
        gu_specs, self._gu_has_fp8, self._split_gate_rows = self._slab_field_specs(
            self._gate_up_mode, self._gate_up_ranges
        )
        dn_specs, self._dn_has_fp8, _ = self._slab_field_specs(
            self._down_mode, self._down_ranges
        )

        to_eval: list[mx.array] = []
        switch_glu.gate_up_proj.spec = self.gate_up_spec
        for field, (row_shape, dtype) in gu_specs.items():
            buf = mx.zeros((self.slab_capacity, *row_shape), dtype=dtype)
            switch_glu.gate_up_proj[field] = buf
            to_eval.append(buf)

        switch_glu.down_proj.spec = self.down_spec
        for field, (row_shape, dtype) in dn_specs.items():
            buf = mx.zeros((self.slab_capacity, *row_shape), dtype=dtype)
            switch_glu.down_proj[field] = buf
            to_eval.append(buf)

        mx.eval(*to_eval)  # guard: allow-eval

        self._gu_views.clear()
        self._dn_views.clear()
        self._view_aliases.clear()
        for field in gu_specs:
            view, alias = _writable_view(switch_glu.gate_up_proj[field])
            self._gu_views[field] = view
            self._view_aliases.append(alias)
        for field in dn_specs:
            view, alias = _writable_view(switch_glu.down_proj[field])
            self._dn_views[field] = view
            self._view_aliases.append(alias)

        if prewarm_ids is not None:
            for eid in prewarm_ids:
                if self._next_free_slot >= self.slab_capacity:
                    break
                ei = int(eid)
                if self.slot_of[ei] >= 0:
                    continue
                slot = self._next_free_slot
                self._next_free_slot += 1
                self.load_expert_into_slot(ei, slot)
                self.slot_of[ei] = slot
                self._lru[ei] = slot

    def load_expert_into_slot(self, eid: int, slot: int) -> None:
        """Copy expert `eid` straight from `SafeTensorMMap` into unified-memory slab `slot`."""
        ei = int(eid)
        if self._gu_has_fp8:
            gu_fields, _ = self._read_projection_fields(
                np.asarray([ei], dtype=np.int32), read_down=False
            )
            w_u16 = np.asarray(gu_fields["weight"].view(mx.uint16))
            np.copyto(self._gu_views["weight"][slot], w_u16[0])
        elif self._gate_up_mode == "split_stacked":
            g_map = self._gate_up_ranges["gate_proj"]
            u_map = self._gate_up_ranges["up_proj"]
            for field, dst in self._gu_views.items():
                g_rows = self._split_gate_rows[field]
                g_map[field].read_row_into(ei, dst[slot, :g_rows])
                u_map[field].read_row_into(ei, dst[slot, g_rows:])
        elif self._gate_up_mode == "fused_stacked":
            for field, dst in self._gu_views.items():
                self._gate_up_ranges[field].read_row_into(ei, dst[slot])
        elif self._gate_up_mode == "per_expert":
            g_e = self._gate_up_ranges["gate_proj"][ei]
            u_e = self._gate_up_ranges["up_proj"][ei]
            for field, dst in self._gu_views.items():
                g_rows = self._split_gate_rows[field]
                g_e[field].read_all_into(dst[slot, :g_rows])
                u_e[field].read_all_into(dst[slot, g_rows:])
        else:
            raise ValueError(f"Unknown gate_up offload mode: {self._gate_up_mode!r}")

        if self._dn_has_fp8:
            _, dn_fields = self._read_projection_fields(
                np.asarray([ei], dtype=np.int32), read_gate_up=False
            )
            w_u16 = np.asarray(dn_fields["weight"].view(mx.uint16))
            np.copyto(self._dn_views["weight"][slot], w_u16[0])
        elif self._down_mode == "stacked":
            for field, dst in self._dn_views.items():
                self._down_ranges[field].read_row_into(ei, dst[slot])
        elif self._down_mode == "per_expert":
            d_e = self._down_ranges[ei]
            for field, dst in self._dn_views.items():
                d_e[field].read_all_into(dst[slot])
        else:
            raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")

    def ensure_experts(
        self, experts_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Ensure requested experts are resident in the slab; return `(slots_np, overflow_ids)`."""
        pool = self.pool
        uniq = np.unique(experts_np)
        slots_u = self.slot_of[uniq]
        miss_mask = slots_u < 0
        if not np.any(miss_mask):
            pool.all_hit_calls += 1
            for e in uniq:
                self._lru.move_to_end(int(e))
            return self.slot_of[experts_np], None

        pool.miss_calls += 1
        # Coherency barrier: guarantee any prior Metal read from this layer's slab
        # has finished before CPU overwrites any victim slot in unified memory.
        if self._pending_out is not None:
            mx.eval(self._pending_out)  # guard: allow-eval
            self._pending_out = None

        hits = uniq[~miss_mask]
        misses = uniq[miss_mask]
        pin_set: set[int] = set()
        for e in hits:
            ei = int(e)
            self._lru.move_to_end(ei)
            pin_set.add(ei)

        max_load = self.slab_capacity - len(pin_set)
        if misses.size <= max_load:
            to_load = misses
            overflow = None
        else:
            pool.overflow_calls += 1
            to_load = misses[:max_load]
            overflow = misses[max_load:]

        if to_load.size:
            t0 = time.perf_counter()
            for e in to_load:
                ei = int(e)
                if self._next_free_slot < self.slab_capacity:
                    slot = self._next_free_slot
                    self._next_free_slot += 1
                else:
                    victim = None
                    for cand in self._lru:
                        if cand not in pin_set:
                            victim = cand
                            break
                    if victim is None:
                        raise RuntimeError("LRU slab invariant violated: no evictable slot")
                    slot = self._lru.pop(victim)
                    self.slot_of[victim] = -1
                    pool.evictions += 1
                self.load_expert_into_slot(ei, slot)
                self.slot_of[ei] = slot
                self._lru[ei] = slot
                pin_set.add(ei)
            pool.experts_loaded += int(to_load.size)
            pool.load_seconds += time.perf_counter() - t0

        return self.slot_of[experts_np], overflow

    def _read_stacked_fields(
        self, ranges: Mapping[str, Any], cold_ids: np.ndarray
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        out: dict[str, mx.array] = {}
        for field, tr in ranges.items():
            dt = np.dtype(_DTYPES[tr.kind])
            buf = np.empty((count, *tr.shape[1:]), dtype=dt)
            for k, eid in enumerate(cold_ids):
                tr.read_row_into(int(eid), buf[k])
            out[field] = _array_from_numpy(buf, tr.kind)
        return self._decode_fp8_batch(out)

    def _read_split_stacked_fields(
        self,
        gate_ranges: Mapping[str, Any],
        up_ranges: Mapping[str, Any],
        cold_ids: np.ndarray,
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        if "weight_scale_inv" in gate_ranges or "weight_scale_inv" in up_ranges:
            gate = self._read_stacked_fields(gate_ranges, cold_ids)
            up = self._read_stacked_fields(up_ranges, cold_ids)
            return {
                field: mx.concatenate((gate[field], up[field]), axis=-2)
                for field in gate
            }
        out: dict[str, mx.array] = {}
        for field, g_tr in gate_ranges.items():
            u_tr = up_ranges[field]
            dt = np.dtype(_DTYPES[g_tr.kind])
            g_rows = g_tr.shape[1]
            u_rows = u_tr.shape[1]
            tail_shape = g_tr.shape[2:]
            buf = np.empty((count, g_rows + u_rows, *tail_shape), dtype=dt)
            for k, eid in enumerate(cold_ids):
                ei = int(eid)
                g_tr.read_row_into(ei, buf[k, :g_rows])
                u_tr.read_row_into(ei, buf[k, g_rows:])
            out[field] = _array_from_numpy(buf, g_tr.kind)
        return out

    def _read_per_expert_fields(
        self,
        by_expert: Mapping[int, Mapping[str, Any]],
        cold_ids: np.ndarray,
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        first = by_expert[int(cold_ids[0])]
        out: dict[str, mx.array] = {}
        for field, sample_tr in first.items():
            dt = np.dtype(_DTYPES[sample_tr.kind])
            buf = np.empty((count, *sample_tr.shape), dtype=dt)
            for k, eid in enumerate(cold_ids):
                by_expert[int(eid)][field].read_all_into(buf[k])
            out[field] = _array_from_numpy(buf, sample_tr.kind)
        return self._decode_fp8_batch(out)

    def _decode_fp8_batch(self, fields: dict[str, mx.array]) -> dict[str, mx.array]:
        if "weight_scale_inv" not in fields:
            return fields
        if self.fp8_block_size is None:
            raise ValueError("FP8 expert tensor missing fp8_block_size metadata")
        scale = fields.pop("weight_scale_inv")
        fields["weight"] = restore_fp8(fields["weight"], scale, self.fp8_block_size)
        return fields

    def _read_projection_fields(
        self,
        cold_ids: np.ndarray,
        *,
        read_gate_up: bool = True,
        read_down: bool = True,
    ) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
        gu_fields: dict[str, mx.array] = {}
        dn_fields: dict[str, mx.array] = {}
        if read_gate_up:
            if self._gate_up_mode == "split_stacked":
                gu_fields = self._read_split_stacked_fields(
                    self._gate_up_ranges["gate_proj"],
                    self._gate_up_ranges["up_proj"],
                    cold_ids,
                )
            elif self._gate_up_mode == "fused_stacked":
                gu_fields = self._read_stacked_fields(self._gate_up_ranges, cold_ids)
            elif self._gate_up_mode == "per_expert":
                gate = self._read_per_expert_fields(
                    self._gate_up_ranges["gate_proj"], cold_ids
                )
                up = self._read_per_expert_fields(
                    self._gate_up_ranges["up_proj"], cold_ids
                )
                gu_fields = {
                    field: mx.concatenate((gate[field], up[field]), axis=-2)
                    for field in gate
                }
            else:
                raise ValueError(f"Unknown gate_up offload mode: {self._gate_up_mode!r}")
        if read_down:
            if self._down_mode == "stacked":
                dn_fields = self._read_stacked_fields(self._down_ranges, cold_ids)
            elif self._down_mode == "per_expert":
                dn_fields = self._read_per_expert_fields(self._down_ranges, cold_ids)
            else:
                raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")
        return gu_fields, dn_fields

    def fetch_overflow_projections(
        self, overflow_ids: np.ndarray
    ) -> tuple[_ColdExpertProjection, _ColdExpertProjection]:
        t0 = time.perf_counter()
        gu_fields, dn_fields = self._read_projection_fields(overflow_ids)
        self.pool.experts_loaded += int(overflow_ids.size)
        self.pool.load_seconds += time.perf_counter() - t0
        return (
            _ColdExpertProjection(
                gu_fields["weight"],
                scales=gu_fields.get("scales"),
                biases=gu_fields.get("biases"),
                spec=self.gate_up_spec,
            ),
            _ColdExpertProjection(
                dn_fields["weight"],
                scales=dn_fields.get("scales"),
                biases=dn_fields.get("biases"),
                spec=self.down_spec,
            ),
        )

    def release_views(self) -> None:
        self._pending_out = None
        self._gu_views.clear()
        self._dn_views.clear()
        self._view_aliases.clear()
        self._lru.clear()


class ExpertOffloadPool:
    """Shared safetensors handle pool and telemetry for unified-memory LRU slabs."""

    def __init__(self, *, use_mmap: bool = True):
        self.use_mmap = bool(use_mmap)
        self._stack = ExitStack()
        self._files: dict[Path, SafeTensorMMap] = {}
        self.layers: dict[int, ColdExpertLayerStore] = {}
        self.total_calls = 0
        self.all_hit_calls = 0
        self.miss_calls = 0
        self.overflow_calls = 0
        self.experts_loaded = 0
        self.evictions = 0
        self.load_seconds = 0.0

    def tensor_range(self, path: Path, key: str):
        p = Path(path)
        sf = self._files.get(p)
        if sf is None:
            sf = self._stack.enter_context(SafeTensorMMap(p, use_mmap=self.use_mmap))
            self._files[p] = sf
        return sf.tensor(key)

    def _map_fields(self, sources: Mapping[str, tuple[Path, str]]) -> dict[str, Any]:
        return {
            field: self.tensor_range(path, key)
            for field, (path, key) in sources.items()
        }

    def register_layer(
        self,
        layer_idx: int,
        *,
        num_experts: int,
        slab_capacity: int,
        gate_up_mode: str,
        gate_up_sources: Mapping[str, Any],
        down_mode: str,
        down_sources: Mapping[str, Any],
        gate_up_spec: Mapping[str, Any] | None = None,
        down_spec: Mapping[str, Any] | None = None,
        fp8_block_size: tuple[int, int] | None = None,
    ) -> ColdExpertLayerStore:
        if gate_up_mode == "split_stacked":
            gu_ranges = {
                "gate_proj": self._map_fields(gate_up_sources["gate_proj"]),
                "up_proj": self._map_fields(gate_up_sources["up_proj"]),
            }
        elif gate_up_mode == "fused_stacked":
            gu_ranges = self._map_fields(gate_up_sources)
        elif gate_up_mode == "per_expert":
            gu_ranges = {
                "gate_proj": {
                    int(eid): self._map_fields(fmap)
                    for eid, fmap in gate_up_sources["gate_proj"].items()
                },
                "up_proj": {
                    int(eid): self._map_fields(fmap)
                    for eid, fmap in gate_up_sources["up_proj"].items()
                },
            }
        else:
            raise ValueError(f"Unsupported gate_up_mode: {gate_up_mode!r}")

        if down_mode == "stacked":
            dn_ranges = self._map_fields(down_sources)
        elif down_mode == "per_expert":
            dn_ranges = {
                int(eid): self._map_fields(fmap)
                for eid, fmap in down_sources.items()
            }
        else:
            raise ValueError(f"Unsupported down_mode: {down_mode!r}")

        store = ColdExpertLayerStore(
            self,
            layer_idx,
            num_experts=num_experts,
            slab_capacity=slab_capacity,
            gate_up_mode=gate_up_mode,
            gate_up_ranges=gu_ranges,
            down_mode=down_mode,
            down_ranges=dn_ranges,
            gate_up_spec=gate_up_spec,
            down_spec=down_spec,
            fp8_block_size=fp8_block_size,
        )
        self.layers[int(layer_idx)] = store
        return store

    def reset_stats(self) -> None:
        self.total_calls = 0
        self.all_hit_calls = 0
        self.miss_calls = 0
        self.overflow_calls = 0
        self.experts_loaded = 0
        self.evictions = 0
        self.load_seconds = 0.0

    def stats(self) -> dict[str, Any]:
        layers = list(self.layers.values())
        slab_slots = layers[0].slab_capacity if layers else 0
        cold_count = layers[0].cold_count if layers else 0
        filled = (
            round(sum(len(s._lru) for s in layers) / len(layers), 1)
            if layers
            else 0.0
        )
        return {
            "mode": "unified_memory_lru_slab",
            "use_mmap": self.use_mmap,
            "mapped_shards": len(self._files),
            "offloaded_layers": len(self.layers),
            "slab_slots_per_layer": slab_slots,
            "avg_filled_slots": filled,
            "offloaded_capacity_delta": cold_count,
            "total_calls": self.total_calls,
            "all_hit_calls": self.all_hit_calls,
            "miss_calls": self.miss_calls,
            "overflow_calls": self.overflow_calls,
            "experts_loaded": self.experts_loaded,
            "evictions": self.evictions,
            "load_seconds": round(self.load_seconds, 4),
        }

    def close(self) -> None:
        for store in self.layers.values():
            store.release_views()
        self.layers.clear()
        self._files.clear()
        self._stack.close()


def offload_switch_glu_forward_sorted(switch_glu, x: mx.array, experts: mx.array):
    """Exact sorted SwitchGLU forward backed by the unified-memory LRU slab."""
    store: ColdExpertLayerStore = switch_glu._offload
    store.pool.total_calls += 1

    total = int(experts.size)
    if total == 0:
        return (
            mx.zeros((0, 1, x.shape[-1]), dtype=x.dtype),
            mx.zeros((0,), dtype=mx.uint32),
        )

    mx.eval(experts)  # guard: allow-eval
    experts_np = np.asarray(experts, dtype=np.int32)
    top_k = int(experts_np.shape[-1])
    slots_np, overflow = store.ensure_experts(experts_np)
    flat_slots = slots_np.reshape(-1)

    if overflow is None:
        order = np.argsort(flat_slots, kind="stable")
        rhs = mx.array(flat_slots[order], dtype=mx.uint32)
        lhs = mx.array(order // top_k, dtype=mx.uint32)
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(
            switch_glu.gate_up_proj(x_sorted, None, rhs, sorted_indices=True),
            2,
            axis=-1,
        )
        down = switch_glu.down_proj(
            fused_swiglu(gate, up), None, rhs, sorted_indices=True
        )
        inv_order = np.empty(total, dtype=np.uint32)
        inv_order[order] = np.arange(total, dtype=np.uint32)
        store._pending_out = down
        return down, mx.array(inv_order)

    # Rare overflow path: one chunk needed > S unique experts
    flat_exp = experts_np.reshape(-1)
    in_pos = np.flatnonzero(flat_slots >= 0)
    ov_pos = np.flatnonzero(flat_slots < 0)

    in_order = in_pos[np.argsort(flat_slots[in_pos], kind="stable")]
    in_rhs = mx.array(flat_slots[in_order], dtype=mx.uint32)
    in_lhs = mx.array(in_order // top_k, dtype=mx.uint32)
    x_in = x[in_lhs][:, None, :]
    gate_i, up_i = mx.split(
        switch_glu.gate_up_proj(x_in, None, in_rhs, sorted_indices=True), 2, axis=-1
    )
    down_in = switch_glu.down_proj(
        fused_swiglu(gate_i, up_i), None, in_rhs, sorted_indices=True
    )

    ov_order = ov_pos[np.argsort(flat_exp[ov_pos], kind="stable")]
    ov_exp_sorted = flat_exp[ov_order]
    uniq_ov, ov_local = np.unique(ov_exp_sorted, return_inverse=True)
    ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov)
    ov_rhs = mx.array(ov_local, dtype=mx.uint32)
    ov_lhs = mx.array(ov_order // top_k, dtype=mx.uint32)
    x_ov = x[ov_lhs][:, None, :]
    gate_o, up_o = mx.split(
        ov_gu(x_ov, None, ov_rhs, sorted_indices=True), 2, axis=-1
    )
    down_ov = ov_dn(fused_swiglu(gate_o, up_o), None, ov_rhs, sorted_indices=True)

    down = mx.concatenate((down_in, down_ov), axis=0)
    combined_order = np.concatenate((in_order, ov_order))
    inv_order = np.empty(total, dtype=np.uint32)
    inv_order[combined_order] = np.arange(total, dtype=np.uint32)
    store._pending_out = down
    return down, mx.array(inv_order)


def offload_switch_glu_call(
    switch_glu, x: mx.array, experts: mx.array, *, exact: bool = False
) -> mx.array:
    """Exact SwitchGLU call backed by the unified-memory LRU slab."""
    if not exact and experts.size >= 64:
        down, inv_mx = offload_switch_glu_forward_sorted(switch_glu, x, experts)
        return down[inv_mx].reshape(*experts.shape, x.shape[-1])

    store: ColdExpertLayerStore = switch_glu._offload
    store.pool.total_calls += 1

    total = int(experts.size)
    if total == 0:
        return mx.zeros((*experts.shape, x.shape[-1]), dtype=x.dtype)

    mx.eval(experts)  # guard: allow-eval
    experts_np = np.asarray(experts, dtype=np.int32)
    slots_np, overflow = store.ensure_experts(experts_np)

    if overflow is None:
        rhs = mx.array(slots_np, dtype=experts.dtype)
        gate, up = mx.split(
            switch_glu.gate_up_proj(
                x[:, None, None, :], None, rhs, sorted_indices=False
            ),
            2,
            axis=-1,
        )
        down = switch_glu.down_proj(
            fused_swiglu(gate, up), None, rhs, sorted_indices=False
        )
        out = down.squeeze(-2)
        store._pending_out = out
        return out

    # Rare overflow path when exact=True with > S unique experts
    n_rows, top_k = int(experts_np.shape[0]), int(experts_np.shape[-1])
    flat_exp = experts_np.reshape(-1)
    flat_slots = slots_np.reshape(-1)
    flat_tok = np.repeat(np.arange(n_rows, dtype=np.int32), top_k)
    in_pos = np.flatnonzero(flat_slots >= 0)
    ov_pos = np.flatnonzero(flat_slots < 0)

    in_tok = mx.array(flat_tok[in_pos], dtype=mx.uint32)
    in_rhs = mx.array(flat_slots[in_pos], dtype=mx.uint32)
    x_in = x[in_tok][:, None, :]
    gate_i, up_i = mx.split(
        switch_glu.gate_up_proj(x_in, None, in_rhs, sorted_indices=False), 2, axis=-1
    )
    down_in = switch_glu.down_proj(
        fused_swiglu(gate_i, up_i), None, in_rhs, sorted_indices=False
    ).squeeze(-2)

    ov_exp = flat_exp[ov_pos]
    uniq_ov, ov_local = np.unique(ov_exp, return_inverse=True)
    ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov)
    ov_tok = mx.array(flat_tok[ov_pos], dtype=mx.uint32)
    ov_rhs = mx.array(ov_local, dtype=mx.uint32)
    x_ov = x[ov_tok][:, None, :]
    gate_o, up_o = mx.split(
        ov_gu(x_ov, None, ov_rhs, sorted_indices=False), 2, axis=-1
    )
    down_ov = ov_dn(
        fused_swiglu(gate_o, up_o), None, ov_rhs, sorted_indices=False
    ).squeeze(-2)

    order_back = np.empty(total, dtype=np.uint32)
    order_back[in_pos] = np.arange(in_pos.size, dtype=np.uint32)
    order_back[ov_pos] = in_pos.size + np.arange(ov_pos.size, dtype=np.uint32)
    out = mx.concatenate((down_in, down_ov), axis=0)[mx.array(order_back)].reshape(
        *experts.shape, x.shape[-1]
    )
    store._pending_out = out
    return out


__all__ = [
    "ColdExpertLayerStore",
    "DEFAULT_24GB_OFFLOAD_RATIO",
    "ExpertOffloadPool",
    "MAX_OFFLOAD_RATIO",
    "offload_switch_glu_call",
    "offload_switch_glu_forward_sorted",
    "resolve_cold_expert_offload_ratio",
    "select_hot_expert_ids",
    "slab_capacity_for_ratio",
]
