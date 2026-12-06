"""Opt-in SafeTensorMMap cold-expert offload for 24 GB Apple Silicon hosts.

Keeps the hot `(1 - ratio)` fraction of routed MoE experts wired in GPU memory
and streams cold experts on demand from the original safetensors shards with
0.0 ULP numerical parity against fully resident `_SwitchGLU`.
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
MAX_OFFLOAD_RATIO = 0.50


def resolve_cold_expert_offload_ratio(
    ratio: str | float | bool | None = "auto",
    *,
    host_ram_gib: float | None = None,
    num_experts: int | None = None,
) -> float:
    """Resolve `cold_expert_offload_ratio` to a float in `[0.0, 0.5]`."""
    if ratio is None or ratio is False or ratio == "off":
        return 0.0
    if isinstance(ratio, bool):
        raise ValueError(
            "cold_expert_offload_ratio must be 'auto', 'off', False, None, or a float in [0.0, 0.5]"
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
                f"cold_expert_offload_ratio must be 'auto', 'off', or a float in [0.0, 0.5], got {ratio!r}"
            ) from exc
    else:
        val = float(ratio)
    if not math.isfinite(val) or val < 0.0 or val > MAX_OFFLOAD_RATIO:
        raise ValueError(
            f"cold_expert_offload_ratio must be in [0.0, {MAX_OFFLOAD_RATIO}], got {ratio!r}"
        )
    return val


def select_hot_expert_ids(
    num_experts: int,
    ratio: float,
    *,
    hot_expert_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return strictly sorted `int32` hot expert IDs kept resident in GPU memory."""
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
    if ratio <= 0.0 or num_experts < 2:
        return np.arange(num_experts, dtype=np.int32)
    cold_count = max(1, min(num_experts - 1, int(round(num_experts * ratio))))
    hot_count = num_experts - cold_count
    return np.arange(hot_count, dtype=np.int32)


def _array_from_numpy(buf: np.ndarray, kind: str) -> mx.array:
    arr = mx.array(buf)
    return arr.view(mx.bfloat16) if kind == "BF16" else arr


class _ColdExpertProjection:
    """Temporary cold-expert projection matching `_ExpertProjection.__call__`."""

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
    """Safetensors range descriptor for one decoder layer's cold MoE experts."""

    def __init__(
        self,
        pool: "ExpertOffloadPool",
        layer_idx: int,
        *,
        num_experts: int,
        hot_ids: np.ndarray,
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
        self.hot_ids = np.asarray(hot_ids, dtype=np.int32)
        self.hot_slot = np.full(self.num_experts, -1, dtype=np.int32)
        self.hot_slot[self.hot_ids] = np.arange(self.hot_ids.size, dtype=np.int32)
        self.hot_count = int(self.hot_ids.size)
        self.cold_count = self.num_experts - self.hot_count
        self._gate_up_mode = gate_up_mode
        self._gate_up_ranges = gate_up_ranges
        self._down_mode = down_mode
        self._down_ranges = down_ranges
        self.gate_up_spec = dict(gate_up_spec) if gate_up_spec is not None else None
        self.down_spec = dict(down_spec) if down_spec is not None else None
        self.fp8_block_size = fp8_block_size
        self.lru_slots = max(0, int(pool.lru_slots))
        self._lru: OrderedDict[int, tuple[dict[str, mx.array], dict[str, mx.array]]] = (
            OrderedDict()
        )

    def _read_stacked_fields(
        self,
        ranges: Mapping[str, Any],
        cold_ids: np.ndarray,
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
        self, cold_ids: np.ndarray
    ) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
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

        if self._down_mode == "stacked":
            dn_fields = self._read_stacked_fields(self._down_ranges, cold_ids)
        elif self._down_mode == "per_expert":
            dn_fields = self._read_per_expert_fields(self._down_ranges, cold_ids)
        else:
            raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")
        return gu_fields, dn_fields

    def _put_lru(
        self, eid: int, gu_1: dict[str, mx.array], dn_1: dict[str, mx.array]
    ) -> None:
        if self.lru_slots <= 0:
            return
        self._lru[eid] = (gu_1, dn_1)
        self._lru.move_to_end(eid)
        while len(self._lru) > self.lru_slots:
            self._lru.popitem(last=False)

    def clear_lru(self) -> None:
        self._lru.clear()

    def fetch_cold_projections(
        self, cold_ids: np.ndarray
    ) -> tuple[_ColdExpertProjection, _ColdExpertProjection]:
        t0 = time.perf_counter()
        if self.lru_slots <= 0:
            gu_fields, dn_fields = self._read_projection_fields(cold_ids)
            self.pool.cold_experts_fetched += int(cold_ids.size)
            self.pool.fetch_seconds += time.perf_counter() - t0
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

        ids_list = [int(e) for e in cold_ids]
        if len(ids_list) == 1:
            eid = ids_list[0]
            cached = self._lru.get(eid)
            if cached is not None:
                self._lru.move_to_end(eid)
                self.pool.lru_hits += 1
                gu_fields, dn_fields = cached
            else:
                self.pool.lru_misses += 1
                gu_fields, dn_fields = self._read_projection_fields(cold_ids)
                self._put_lru(eid, gu_fields, dn_fields)
                self.pool.cold_experts_fetched += 1
            self.pool.fetch_seconds += time.perf_counter() - t0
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

        resolved: dict[int, tuple[dict[str, mx.array], dict[str, mx.array]]] = {}
        missing: list[int] = []
        for eid in ids_list:
            cached = self._lru.get(eid)
            if cached is not None:
                self._lru.move_to_end(eid)
                self.pool.lru_hits += 1
                resolved[eid] = cached
            else:
                self.pool.lru_misses += 1
                missing.append(eid)

        if missing:
            miss_arr = np.asarray(missing, dtype=np.int32)
            miss_gu, miss_dn = self._read_projection_fields(miss_arr)
            self.pool.cold_experts_fetched += len(missing)
            # Only cache up to `lru_slots` tail misses so we never thrash-evict
            # inside one call, and copy 1-expert slices to drop parent batch buffers.
            keep_from = max(0, len(missing) - self.lru_slots)
            for idx_m, eid in enumerate(missing):
                gu_1 = {
                    f: mx.contiguous(arr[idx_m : idx_m + 1])
                    for f, arr in miss_gu.items()
                }
                dn_1 = {
                    f: mx.contiguous(arr[idx_m : idx_m + 1])
                    for f, arr in miss_dn.items()
                }
                resolved[eid] = (gu_1, dn_1)
                if idx_m >= keep_from:
                    self._put_lru(eid, gu_1, dn_1)

        entries = [resolved[eid] for eid in ids_list]
        gu_keys = tuple(entries[0][0].keys())
        dn_keys = tuple(entries[0][1].keys())
        gu_fields = {
            f: mx.concatenate([e[0][f] for e in entries], axis=0) for f in gu_keys
        }
        dn_fields = {
            f: mx.concatenate([e[1][f] for e in entries], axis=0) for f in dn_keys
        }
        self.pool.fetch_seconds += time.perf_counter() - t0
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


class ExpertOffloadPool:
    """Shared safetensors handle pool and telemetry for cold MoE experts."""

    def __init__(self, *, use_mmap: bool = True, lru_slots: int = 0):
        if int(lru_slots) < 0:
            raise ValueError(f"lru_slots must be non-negative, got {lru_slots!r}")
        self.use_mmap = bool(use_mmap)
        self.lru_slots = int(lru_slots)
        self._stack = ExitStack()
        self._files: dict[Path, SafeTensorMMap] = {}
        self.layers: dict[int, ColdExpertLayerStore] = {}
        self.total_calls = 0
        self.all_hot_calls = 0
        self.cold_calls = 0
        self.cold_experts_fetched = 0
        self.lru_hits = 0
        self.lru_misses = 0
        self.fetch_seconds = 0.0

    def _tensor_range(self, path: Path, key: str):
        p = Path(path)
        sf = self._files.get(p)
        if sf is None:
            sf = self._stack.enter_context(SafeTensorMMap(p, use_mmap=self.use_mmap))
            self._files[p] = sf
        return sf.tensor(key)

    def _map_fields(self, sources: Mapping[str, tuple[Path, str]]) -> dict[str, Any]:
        return {
            field: self._tensor_range(path, key)
            for field, (path, key) in sources.items()
        }

    def register_layer(
        self,
        layer_idx: int,
        *,
        num_experts: int,
        hot_ids: np.ndarray,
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
            hot_ids=hot_ids,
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
        self.all_hot_calls = 0
        self.cold_calls = 0
        self.cold_experts_fetched = 0
        self.lru_hits = 0
        self.lru_misses = 0
        self.fetch_seconds = 0.0

    def stats(self) -> dict[str, Any]:
        layers = list(self.layers.values())
        hot_experts = layers[0].hot_count if layers else 0
        cold_experts = layers[0].cold_count if layers else 0
        return {
            "use_mmap": self.use_mmap,
            "lru_slots_per_layer": self.lru_slots,
            "mapped_shards": len(self._files),
            "offloaded_layers": len(self.layers),
            "hot_experts_per_layer": hot_experts,
            "cold_experts_per_layer": cold_experts,
            "total_calls": self.total_calls,
            "all_hot_calls": self.all_hot_calls,
            "cold_calls": self.cold_calls,
            "cold_experts_fetched": self.cold_experts_fetched,
            "lru_hits": self.lru_hits,
            "lru_misses": self.lru_misses,
            "fetch_seconds": round(self.fetch_seconds, 4),
        }

    def close(self) -> None:
        for store in self.layers.values():
            store.clear_lru()
        self.layers.clear()
        self._files.clear()
        self._stack.close()


def offload_switch_glu_forward_sorted(switch_glu, x: mx.array, experts: mx.array):
    """Exact sorted SwitchGLU forward with hot-resident + cold-mmap split."""
    store: ColdExpertLayerStore = switch_glu._offload
    pool = store.pool
    pool.total_calls += 1

    total = int(experts.size)
    if total == 0:
        return (
            mx.zeros((0, 1, x.shape[-1]), dtype=x.dtype),
            mx.zeros((0,), dtype=mx.uint32),
        )

    mx.eval(experts)  # guard: allow-eval
    experts_np = np.asarray(experts, dtype=np.int32)
    top_k = int(experts_np.shape[-1])
    flat_exp = experts_np.reshape(-1)
    flat_slots = store.hot_slot[flat_exp]

    hot_pos = np.flatnonzero(flat_slots >= 0)
    cold_pos = np.flatnonzero(flat_slots < 0)

    down_hot = None
    hot_order = None
    if hot_pos.size:
        hot_order = hot_pos[np.argsort(flat_slots[hot_pos], kind="stable")]
        hot_rhs = mx.array(flat_slots[hot_order], dtype=mx.uint32)
        hot_lhs = mx.array(hot_order // top_k, dtype=mx.uint32)
        x_hot = x[hot_lhs][:, None, :]
        gate_h, up_h = mx.split(
            switch_glu.gate_up_proj(x_hot, None, hot_rhs, sorted_indices=True),
            2,
            axis=-1,
        )
        down_hot = switch_glu.down_proj(
            fused_swiglu(gate_h, up_h), None, hot_rhs, sorted_indices=True
        )

    if cold_pos.size == 0:
        pool.all_hot_calls += 1
        inv_order = np.empty(total, dtype=np.uint32)
        inv_order[hot_order] = np.arange(total, dtype=np.uint32)
        return down_hot, mx.array(inv_order)

    pool.cold_calls += 1
    cold_order = cold_pos[np.argsort(flat_exp[cold_pos], kind="stable")]
    cold_exp_sorted = flat_exp[cold_order]
    uniq_cold, cold_local = np.unique(cold_exp_sorted, return_inverse=True)
    cold_gu, cold_dn = store.fetch_cold_projections(uniq_cold)
    cold_rhs = mx.array(cold_local, dtype=mx.uint32)
    cold_lhs = mx.array(cold_order // top_k, dtype=mx.uint32)
    x_cold = x[cold_lhs][:, None, :]
    gate_c, up_c = mx.split(
        cold_gu(x_cold, None, cold_rhs, sorted_indices=True), 2, axis=-1
    )
    down_cold = cold_dn(
        fused_swiglu(gate_c, up_c), None, cold_rhs, sorted_indices=True
    )

    if hot_pos.size == 0:
        down = down_cold
        combined_order = cold_order
    else:
        down = mx.concatenate((down_hot, down_cold), axis=0)
        combined_order = np.concatenate((hot_order, cold_order))

    inv_order = np.empty(total, dtype=np.uint32)
    inv_order[combined_order] = np.arange(total, dtype=np.uint32)
    return down, mx.array(inv_order)


def offload_switch_glu_call(
    switch_glu, x: mx.array, experts: mx.array, *, exact: bool = False
) -> mx.array:
    """Exact SwitchGLU call with hot-resident + cold-mmap split."""
    if not exact and experts.size >= 64:
        down, inv_mx = offload_switch_glu_forward_sorted(switch_glu, x, experts)
        return down[inv_mx].reshape(*experts.shape, x.shape[-1])

    store: ColdExpertLayerStore = switch_glu._offload
    pool = store.pool
    pool.total_calls += 1

    total = int(experts.size)
    if total == 0:
        return mx.zeros((*experts.shape, x.shape[-1]), dtype=x.dtype)

    mx.eval(experts)  # guard: allow-eval
    experts_np = np.asarray(experts, dtype=np.int32)
    slots_np = store.hot_slot[experts_np]

    if np.all(slots_np >= 0):
        pool.all_hot_calls += 1
        hot_rhs = mx.array(slots_np, dtype=experts.dtype)
        gate, up = mx.split(
            switch_glu.gate_up_proj(
                x[:, None, None, :], None, hot_rhs, sorted_indices=False
            ),
            2,
            axis=-1,
        )
        down = switch_glu.down_proj(
            fused_swiglu(gate, up), None, hot_rhs, sorted_indices=False
        )
        return down.squeeze(-2)

    pool.cold_calls += 1
    n_rows, top_k = int(experts_np.shape[0]), int(experts_np.shape[-1])
    flat_exp = experts_np.reshape(-1)
    flat_slots = slots_np.reshape(-1)
    flat_tok = np.repeat(np.arange(n_rows, dtype=np.int32), top_k)
    hot_pos = np.flatnonzero(flat_slots >= 0)
    cold_pos = np.flatnonzero(flat_slots < 0)

    down_hot = None
    if hot_pos.size:
        hot_tok = mx.array(flat_tok[hot_pos], dtype=mx.uint32)
        hot_rhs = mx.array(flat_slots[hot_pos], dtype=mx.uint32)
        x_hot = x[hot_tok][:, None, :]
        gate_h, up_h = mx.split(
            switch_glu.gate_up_proj(x_hot, None, hot_rhs, sorted_indices=False),
            2,
            axis=-1,
        )
        down_hot = switch_glu.down_proj(
            fused_swiglu(gate_h, up_h), None, hot_rhs, sorted_indices=False
        ).squeeze(-2)

    cold_exp = flat_exp[cold_pos]
    uniq_cold, cold_local = np.unique(cold_exp, return_inverse=True)
    cold_gu, cold_dn = store.fetch_cold_projections(uniq_cold)
    cold_tok = mx.array(flat_tok[cold_pos], dtype=mx.uint32)
    cold_rhs = mx.array(cold_local, dtype=mx.uint32)
    x_cold = x[cold_tok][:, None, :]
    gate_c, up_c = mx.split(
        cold_gu(x_cold, None, cold_rhs, sorted_indices=False), 2, axis=-1
    )
    down_cold = cold_dn(
        fused_swiglu(gate_c, up_c), None, cold_rhs, sorted_indices=False
    ).squeeze(-2)

    if hot_pos.size == 0:
        out = down_cold
    else:
        order_back = np.empty(total, dtype=np.uint32)
        order_back[hot_pos] = np.arange(hot_pos.size, dtype=np.uint32)
        order_back[cold_pos] = hot_pos.size + np.arange(cold_pos.size, dtype=np.uint32)
        out = mx.concatenate((down_hot, down_cold), axis=0)[mx.array(order_back)]
    return out.reshape(*experts.shape, x.shape[-1])


__all__ = [
    "ColdExpertLayerStore",
    "DEFAULT_24GB_OFFLOAD_RATIO",
    "ExpertOffloadPool",
    "MAX_OFFLOAD_RATIO",
    "offload_switch_glu_call",
    "offload_switch_glu_forward_sorted",
    "resolve_cold_expert_offload_ratio",
    "select_hot_expert_ids",
]
