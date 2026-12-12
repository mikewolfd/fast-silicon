"""Continuous rolling-batch engine for Qwen4 with hybrid prefix caching and B=1 handoff."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared._codec_trace import engine_trace
from fast_shared.gdn_kernels import normalize_gdn_state_mode
from fast_shared.hw_check import host_phys_memory_bytes, host_phys_memory_gib
from fast_shared.prefix_tree import (
    ROOT_KEY,
    PrefixTree,
    chain_key,
    payload_nbytes,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)

from ._head import _logit_tile
from ._slots import maximum_slots
from .chat import THINK_C, THINK_O, Qwen4ChatEncoder
from .engine import (
    FastQwen4Engine,
    GenerationItem,
    _is_repeat_abort,
    _populate_json_validity,
)
from .grammar import PerDocGrammarHelper, Qwen4GrammarHelper, compute_rolling_doc_order
from .model import DeltaSlotSnapshot, Qwen4Cache, RollingDeltaSlotCache
from .ple import PLESnapshot, ZipfianPackedPLECache, recommended_ple_cache_bytes
from .qsa import BatchQSAKVCache, QSASnapshot, _detach_copy

_PREFIX_CHUNK = 256
_MAX_RAM_PREFIX_CHUNKS = 128
_SEEN_CHAIN_WINDOW = 4096
_ALLOWED_GDN_MODES = frozenset(("fp32", "int8_blk32", "int8_ef4"))
_COMPACT_24G_MAX_WEIGHT_GIB = 15.0


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any]


@dataclass(frozen=True)
class Qwen4B1State:
    doc_index: int
    phase: Literal["think", "answer"]
    cache: Qwen4Cache
    next_position: int
    last_streams: mx.array  # [1, 1, hc_count * hidden_size]
    context_ids: tuple[int, ...]  # Exactly what the model has consumed
    output_ids: tuple[int, ...]  # Current phase, excluding stop IDs
    remaining_tokens: int
    grammar: Qwen4GrammarHelper | None
    matcher: Any | None
    rng: np.random.Generator
    temperature: float
    top_p: float
    stop_ids: frozenset[int]
    loop_abort: bool
    telemetry: tuple[dict[str, float] | tuple[float, ...], ...] | None
    think_close_id: int | None = None


@dataclass
class _SlotState:
    slot_id: int
    doc_index: int
    phase: Literal["think", "answer"]
    next_position: int
    remaining_tokens: int
    stop_ids: frozenset[int]
    think_close_id: int | None
    helper: Qwen4GrammarHelper | None
    matcher: Any | None
    rng: np.random.Generator
    context_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    ff_q: deque[int] = field(default_factory=deque)
    pending_input: int | None = None
    last_streams: mx.array | None = None
    telemetry: list[dict[str, float]] | list[list[float]] | None = None
    finished: bool = False
    finish_reason: str = "length"


@dataclass
class _ActivePass:
    phase: Literal["think", "answer"]
    cache: Qwen4Cache
    capacity: int
    slots: list[_SlotState | None]
    pending: list[int]
    temperature: float
    top_p: float
    loop_abort: bool
    collect_telemetry: bool


def _default_b_slots(host_gib: float) -> int:
    if host_gib <= 24.0:
        return 2
    if host_gib < 48.0:
        return 4
    return 8


def _estimate_resident_weight_gib(model: Any) -> float | None:
    """Estimate GPU-resident model weights in GiB without allocating or syncing (`fs-rc5q`).

    Returns ``None`` (fail-closed to the conservative ``B=4`` cap on ``<36 GiB`` Macs)
    when the model uses cold-expert offload or has no inspectable MLX weight arrays.
    """
    if model is None:
        return None
    if (
        float(getattr(model, "_cold_expert_offload_ratio", 0.0) or 0.0) > 0.0
        or getattr(model, "_expert_offload_pool", None) is not None
    ):
        return None
    seen_leaves: set[int] = set()
    seen_visit_containers: set[int] = set()
    seen_buf_containers: set[int] = set()
    total_bytes = 0

    def _visit(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            if isinstance(obj, mx.array):
                oid = id(obj)
                if oid not in seen_leaves:
                    seen_leaves.add(oid)
                    total_bytes += int(obj.nbytes)
                continue
            if isinstance(obj, Mapping):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers.add(cid)
                stack.extend(obj.values())
                continue
            if isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers.add(cid)
                stack.extend(obj)

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        _visit(params_fn())

    apply_fn = getattr(model, "apply_to_modules", None)
    if callable(apply_fn):
        def _visit_module(_path: Any, child: Any) -> None:
            groups = getattr(child, "_packed", None)
            if groups is not None:
                for grp in groups:
                    grp_params = getattr(grp, "parameters", None)
                    if callable(grp_params):
                        _visit(grp_params())
            for mapping in (
                child if isinstance(child, Mapping) else None,
                getattr(child, "__dict__", None),
            ):
                if isinstance(mapping, Mapping):
                    for attr_name, attr_val in mapping.items():
                        if isinstance(attr_name, str) and attr_name.startswith("_") and attr_name != "_packed":
                            if isinstance(attr_val, mx.array):
                                _visit(attr_val)
                            elif isinstance(attr_val, (list, tuple, Mapping)):
                                _visit(attr_val)

        apply_fn(_visit_module)

    def _visit_buf(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            buf = stack.pop()
            if buf is None:
                continue
            if isinstance(buf, (bytes, bytearray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves.add(oid)
                    total_bytes += len(buf)
                continue
            if isinstance(buf, (memoryview, mx.array, np.ndarray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves.add(oid)
                    total_bytes += int(buf.nbytes)
                continue
            if isinstance(buf, Mapping):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers.add(cid)
                stack.extend(buf.values())
                continue
            if isinstance(buf, (list, tuple)):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers.add(cid)
                stack.extend(buf)

    ple_tables = getattr(model, "ple_embeddings", None)
    if isinstance(ple_tables, Mapping):
        for tbl in ple_tables.values():
            tbl_dict = getattr(tbl, "__dict__", None)
            if isinstance(tbl_dict, dict):
                for attr_val in tbl_dict.values():
                    if isinstance(attr_val, mx.array):
                        _visit(attr_val)
            # Count CPU-resident PLE byte buffers when loaded with ple_mmap=False (`fs-rc5q`).
            _visit_buf(getattr(tbl, "_resident", None))
            _visit_buf(getattr(tbl, "_resident_side", None))

    if total_bytes <= 0:
        return None
    return float(total_bytes) / float(1 << 30)


def _max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
) -> int:
    compact = (
        host_gib < 36.0
        and not isinstance(resident_weight_gib, bool)
        and isinstance(resident_weight_gib, (int, float, np.number))
        and 0.0 < float(resident_weight_gib) <= _COMPACT_24G_MAX_WEIGHT_GIB
    )
    return maximum_slots(host_gib, compact=compact)


def _resolve_max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
) -> int:
    """Invoke `_max_b_slots` while staying compatible with legacy 1-arg test monkeypatches."""
    if resident_weight_gib is not None and host_gib < 36.0:
        try:
            return int(_max_b_slots(host_gib, resident_weight_gib=resident_weight_gib))
        except TypeError:
            return int(_max_b_slots(host_gib))
    return int(_max_b_slots(host_gib))


def _make_doc_rng(seed: int | None, doc_index: int) -> np.random.Generator:
    if seed is None:
        return np.random.default_rng()
    if doc_index == 0:
        return np.random.default_rng(int(seed))
    return np.random.default_rng([int(seed), int(doc_index)])


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _validate_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _collect_cache_arrays(cache: Qwen4Cache) -> list[mx.array]:
    arrs: list[mx.array] = []
    for layer_cache in cache.layers:
        if isinstance(layer_cache, BatchQSAKVCache):
            arrs.extend(
                layer_cache.k_buf
                if isinstance(layer_cache.k_buf, tuple)
                else (layer_cache.k_buf,)
            )
            arrs.extend(
                layer_cache.v_buf
                if isinstance(layer_cache.v_buf, tuple)
                else (layer_cache.v_buf,)
            )
            arrs.extend(
                (layer_cache.index_keys, layer_cache.pooled_keys, layer_cache._positions)
            )
            for win_arr in (
                layer_cache.k_sink_bf16,
                layer_cache.v_sink_bf16,
                layer_cache.k_hot_bf16,
                layer_cache.v_hot_bf16,
            ):
                if win_arr is not None:
                    arrs.append(win_arr)
            if layer_cache._indexer_32b is not None:
                arrs.extend(layer_cache._indexer_32b.arrays())
        else:
            conv = getattr(layer_cache, "conv_state", None)
            if conv is not None:
                arrs.append(conv)
            raw_base_fn = getattr(layer_cache, "_raw_rec_base", None)
            rec = (
                raw_base_fn()
                if callable(raw_base_fn)
                else getattr(layer_cache, "rec_state", None)
            )
            if isinstance(rec, tuple):
                arrs.extend(rec)
            elif rec is not None:
                arrs.append(rec)
            ring = getattr(layer_cache, "replay_ring", None)
            if ring is not None and ring.has_pending:
                arrs.extend(ring.arrays())
    for ple in cache.ple_states.values():
        conv = getattr(ple, "conv", None)
        if conv is not None:
            arrs.append(conv)
    return arrs


def continue_b1_state(engine: FastQwen4Engine, state: Qwen4B1State) -> GenerationItem:
    """Resume ordinary B=1 decode from an extracted `Qwen4B1State` without refeeding."""
    with engine._lock:
        if engine._closed:
            raise RuntimeError("Qwen4 engine is closed")
        model = engine.model
        output = list(state.output_ids)
        remaining = int(state.remaining_tokens)
        helper = state.grammar
        matcher = state.matcher
        rng = state.rng
        stop_ids = state.stop_ids
        telemetry = (
            [dict(row) if isinstance(row, Mapping) else list(row) for row in state.telemetry]
            if state.telemetry is not None
            else None
        )
        last_streams = state.last_streams.reshape(1, 1, -1)
        reason = "length"
        while remaining > 0:
            if matcher is not None and matcher.is_stopped():
                reason = "stop"
                break
            mixed = model.hyper_connection_mixer(last_streams)[:, 0, :]
            picked, step = engine._choose(
                mixed[0],
                output,
                helper,
                matcher,
                temperature=state.temperature,
                top_p=state.top_p,
                rng=rng,
                telemetry=telemetry is not None,
                loop_abort=state.loop_abort,
            )
            if picked < 0:
                reason = "invalid_logits"
                break
            if matcher is not None and not matcher.validate_tokens([picked]):
                reason = "no_valid_token"
                break
            if picked in stop_ids:
                if (
                    state.phase == "think"
                    and state.think_close_id is not None
                    and picked == state.think_close_id
                ):
                    reason = "think_close"
                else:
                    reason = "stop"
                break
            if matcher is not None:
                matcher.consume_token(picked)
            output.append(picked)
            remaining -= 1
            if telemetry is not None and step is not None:
                telemetry.append(step)
            if state.loop_abort and _is_repeat_abort(output, matcher, engine.tokenizer):
                reason = "loop"
                break
            if matcher is not None and matcher.is_stopped():
                reason = "stop"
                break
            if remaining > 0:
                tok_np = np.asarray([[picked]], dtype=np.int32)
                last_streams = model.forward_streams(
                    mx.array(tok_np, dtype=mx.int32),
                    state.cache,
                    host_token_ids=tok_np,
                    exact=True,
                )[:, -1:, :]
        if remaining <= 0 and matcher is not None and matcher.is_accepting():
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        return GenerationItem(text, output, reason, telemetry)


class FastQwen4RollingEngine:
    """Continuous-batching rolling scheduler borrowing a loaded `FastQwen4Engine`."""

    def __init__(
        self,
        engine: FastQwen4Engine,
        *,
        b_slots: int | None = None,
        capacity: int | None = None,
        gdn_state_mode: Literal["fp32", "int8_blk32", "int8_ef4"] = "int8_ef4",
        prefix_budget_bytes: int | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_bytes: int | None = None,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_codec: str = "auto",
        prefix_disk_store: Any | None = None,
        ple_cache_bytes: int | None = None,
        refill_min: int | None = None,
        max_ff_drain: int = 8,
        tail_ff_max_b: int = 2,
        speculative: bool | str | None = None,
        resident_weight_gib: float | None = None,
    ) -> None:
        if engine is None or getattr(engine, "model", None) is None:
            raise ValueError("FastQwen4RollingEngine requires a live FastQwen4Engine")
        if speculative == "auto":
            speculative = None
        if speculative is not None and not isinstance(speculative, bool):
            raise ValueError(
                f"speculative must be None, 'auto', False, or True; got {speculative!r}"
            )
        norm_gdn = normalize_gdn_state_mode(gdn_state_mode)
        if norm_gdn not in _ALLOWED_GDN_MODES:
            raise ValueError(
                f"gdn_state_mode must be one of {sorted(_ALLOWED_GDN_MODES)}, got {gdn_state_mode!r}"
            )
        host_bytes = host_phys_memory_bytes()
        host_gib = host_phys_memory_gib()
        if b_slots is None:
            eff_b_slots = _default_b_slots(host_gib)
        else:
            eff_b_slots = _validate_pos_int(b_slots, "b_slots")
            eff_weight_gib = (
                _estimate_resident_weight_gib(engine.model)
                if resident_weight_gib is None
                else resident_weight_gib
            )
            max_allowed = _resolve_max_b_slots(
                host_gib, resident_weight_gib=eff_weight_gib
            )
            if eff_b_slots > max_allowed:
                raise ValueError(
                    f"b_slots={eff_b_slots} exceeds host cap {max_allowed} for {host_gib:.1f} GiB RAM"
                )
        eff_cap = None if capacity is None else _validate_pos_int(capacity, "capacity")
        eff_prefix_budget = (
            recommended_prefix_budget_bytes(host_bytes)
            if prefix_budget_bytes is None
            else _validate_nonneg_int(prefix_budget_bytes, "prefix_budget_bytes")
        )
        eff_ple_budget = (
            recommended_ple_cache_bytes(host_bytes)
            if ple_cache_bytes is None
            else _validate_nonneg_int(ple_cache_bytes, "ple_cache_bytes")
        )
        eff_refill_min = (
            max(1, eff_b_slots // 4)
            if refill_min is None
            else _validate_pos_int(refill_min, "refill_min")
        )
        eff_max_ff_drain = _validate_pos_int(max_ff_drain, "max_ff_drain")
        eff_tail_ff_max_b = _validate_nonneg_int(tail_ff_max_b, "tail_ff_max_b")

        self.engine = engine
        self._router_profile = b"fp32" if getattr(engine.model, "_fp32_router", False) else b"bf16"
        self.b_slots = eff_b_slots
        self.capacity = eff_cap
        self.gdn_state_mode: Literal["fp32", "int8_blk32", "int8_ef4"] = norm_gdn  # type: ignore[assignment]
        self.prefix_budget_bytes = eff_prefix_budget
        self.ple_cache_bytes = eff_ple_budget
        self.refill_min = eff_refill_min
        self.max_ff_drain = eff_max_ff_drain
        self.tail_ff_max_b = eff_tail_ff_max_b
        self.speculative = speculative

        self.prefix_disk_snapshot_stride: int = _validate_nonneg_int(
            prefix_disk_snapshot_stride, "prefix_disk_snapshot_stride"
        )
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prefix_disk_store: Any | None = None
        if eff_prefix_budget > 0:
            if prefix_disk_store is not None:
                self.prefix_disk_store = prefix_disk_store
            elif prefix_disk_dir is not None:
                from fast_shared.prefix_disk import (
                    DEFAULT_DISK_BYTE_BUDGET,
                    PrefixDiskStore,
                )

                eff_disk_budget = (
                    DEFAULT_DISK_BYTE_BUDGET
                    if prefix_disk_budget_bytes is None
                    else _validate_nonneg_int(
                        prefix_disk_budget_bytes, "prefix_disk_budget_bytes"
                    )
                )
                self.prefix_disk_store = PrefixDiskStore(
                    prefix_disk_dir,
                    disk_byte_budget=eff_disk_budget,
                    min_disk_tokens=int(prefix_disk_min_tokens),
                    admission_min_hits=int(prefix_disk_admission_min_hits),
                    pin_session=bool(prefix_disk_pin_sessions),
                    snapshot_codec=self.prefix_disk_snapshot_codec,
                )
            elif getattr(engine, "prefix_disk_store", None) is not None:
                self.prefix_disk_store = engine.prefix_disk_store
        self.prefix_tree: PrefixTree | None = (
            PrefixTree(
                chunk_tokens=_PREFIX_CHUNK,
                byte_budget=eff_prefix_budget,
                admission_min_hits=2,
                disk_store=self.prefix_disk_store,
            )
            if eff_prefix_budget > 0
            else None
        )
        # Bounded 2-hit sighting LRU for multi-chunk RAM prefix boundaries (depths >= 2, fs-xjs9).
        self._seen_chunk_chains: OrderedDict[str, int] = OrderedDict()
        self.ple_packed_caches: dict[int, ZipfianPackedPLECache] = {}
        if eff_ple_budget > 0 and engine.model.ple_embeddings:
            shared_getter = getattr(engine, "_get_ple_packed_caches", None)
            if ple_cache_bytes is None and callable(shared_getter):
                shared = shared_getter()
                if shared and sum(c.budget_bytes for c in shared.values()) == eff_ple_budget:
                    self.ple_packed_caches = dict(shared)
            if not self.ple_packed_caches:
                eligible = [
                    (layer_idx, tbl)
                    for layer_idx, tbl in engine.model.ple_embeddings.items()
                    if getattr(tbl, "_all_q4", False)
                    and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
                ]
                if eligible:
                    per_table = eff_ple_budget // len(eligible)
                    for layer_idx, tbl in eligible:
                        if per_table > 0:
                            self.ple_packed_caches[layer_idx] = (
                                ZipfianPackedPLECache.for_table(
                                    tbl, budget_bytes=per_table
                                )
                            )

        self._active_pass: _ActivePass | None = None
        # Internal hooks for parity controls and B=1 tail handoff (`fs-5bns` / tests).
        self._enable_mid_ff: bool = True
        self._b1_handoff_fn: (
            Callable[[FastQwen4RollingEngine, int], GenerationItem] | None
        ) = None
        self._after_wave_hook: Callable[[FastQwen4RollingEngine], None] | None = None

    def ple_cache_stats(self) -> dict[int, dict[str, int]]:
        return {
            layer_idx: cache.stats()
            for layer_idx, cache in self.ple_packed_caches.items()
        }

    def pin_prefix_session(
        self, token_ids: Sequence[int], *, pinned: bool = True
    ) -> bool:
        """Explicitly pin or unpin a prompt prefix for 1st-turn L2 disk persistence."""
        if self.prefix_tree is None:
            return False
        return bool(self.prefix_tree.pin_session(token_ids, pinned=pinned))

    def release_prefix_session(
        self, session_id: str, *, evict: bool = False
    ) -> int:
        """Mark completed single-session prefix leaves reclaimable without disturbing shared prefixes."""
        if self.prefix_tree is None:
            return 0
        return int(self.prefix_tree.release_session(session_id, evict=evict))

    def _reset_slot_banks(
        self, cache: Qwen4Cache, slot_id: int, *, left_padding: int = 0
    ) -> None:
        for layer_cache in cache.layers:
            if isinstance(layer_cache, RollingDeltaSlotCache):
                layer_cache.reset_slots((slot_id,))
            elif isinstance(layer_cache, BatchQSAKVCache):
                layer_cache.reset_slots((slot_id,), left_padding=left_padding)
        for ple_state in cache.ple_states.values():
            ple_state.reset_slots((slot_id,))

    def _capture_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        last_streams_row: mx.array,
        *,
        prefix_len: int = _PREFIX_CHUNK,
    ) -> tuple[dict[int, QSASnapshot], dict[str, Any]]:
        model = self.engine.model
        qsa_snaps: dict[int, QSASnapshot] = {}
        gdn_snaps: dict[int, DeltaSlotSnapshot] = {}
        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                gdn_snaps[i] = layer_cache.snapshot_slot(slot_id, materialize=False)
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                local_prefix_len = max(
                    0, int(prefix_len) - int(layer_cache.shared_prefix_len)
                )
                stop = layer_cache.left_padding[slot_id] + local_prefix_len
                qsa_snaps[i] = layer_cache.snapshot_slot(
                    slot_id, stop=stop, materialize=False
                )
        ple_snaps: dict[int, PLESnapshot] = {
            i: ple_state.snapshot(slot_ids=(slot_id,), materialize=False)
            for i, ple_state in cache.ple_states.items()
        }
        streams_copy = _detach_copy(last_streams_row.reshape(1, -1))
        snap_payload = {
            "router_profile": self._router_profile,
            "gdn": gdn_snaps,
            "ple": ple_snaps,
            "last_streams": streams_copy,
        }
        return qsa_snaps, snap_payload

    def _matches_router_profile(self, snapshot: Any) -> bool:
        # Older snapshots did not identify the router that produced their state.
        return isinstance(snapshot, dict) and snapshot.get("router_profile") == self._router_profile

    def _restore_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        qsa_snaps: Any,
        snap_payload: dict[str, Any],
    ) -> mx.array:
        model = self.engine.model
        if (
            not isinstance(qsa_snaps, dict)
            and isinstance(snap_payload, dict)
            and isinstance(snap_payload.get("qsa"), dict)
        ):
            qsa_snaps = snap_payload["qsa"]
        gdn_snaps = snap_payload.get("gdn") if isinstance(snap_payload, dict) else None
        ple_snaps = snap_payload.get("ple") if isinstance(snap_payload, dict) else None
        last_streams = (
            snap_payload.get("last_streams") if isinstance(snap_payload, dict) else None
        )
        if (
            not isinstance(qsa_snaps, dict)
            or not isinstance(gdn_snaps, dict)
            or not isinstance(ple_snaps, dict)
            or not isinstance(last_streams, mx.array)
        ):
            raise ValueError("Invalid prefix snapshot payload structure")
        expected_streams_width = model.config.hc_count * model.config.hidden_size
        if last_streams.shape != (1, expected_streams_width):
            raise ValueError("Prefix snapshot last_streams shape mismatch")

        # Validate every layer's snapshot keys before mutating any bank.
        for i, layer in enumerate(model.layers):
            if layer.is_linear:
                if i not in gdn_snaps:
                    raise ValueError(f"Missing GDN snapshot for layer {i}")
            else:
                if i not in qsa_snaps:
                    raise ValueError(f"Missing QSA snapshot for layer {i}")
        for i in cache.ple_states:
            if i not in ple_snaps:
                raise ValueError(f"Missing PLE snapshot for layer {i}")

        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                layer_cache.restore_slot(slot_id, gdn_snaps[i])
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                if layer_cache._shared_prefix is not qsa_snaps[i]:
                    layer_cache.restore_slot(
                        slot_id, qsa_snaps[i], indexer=layer.self_attn.indexer
                    )
        for i, ple_state in cache.ple_states.items():
            ple_state.restore(ple_snaps[i], slot_ids=(slot_id,))
        return _detach_copy(last_streams).reshape(1, -1)

    def extract_b1_state(self, slot_id: int) -> Qwen4B1State:
        """Extract the sole surviving slot into an isolated `B=1` state and release it."""
        run = self._active_pass
        if run is None:
            raise RuntimeError("No active rolling pass to extract B=1 state from")
        if run.pending:
            raise RuntimeError(
                "Cannot extract B=1 state while documents await admission"
            )
        live = [slot for slot in run.slots if slot is not None]
        if len(live) != 1:
            raise RuntimeError(
                f"Cannot extract B=1 state with {len(live)} live slots; expected 1"
            )
        slot = live[0]
        if slot.slot_id != int(slot_id):
            raise ValueError(
                f"Slot {slot_id} is not the sole live slot (live slot is {slot.slot_id})"
            )
        if slot.finished:
            raise RuntimeError("Cannot extract B=1 state from a finished slot")
        if slot.ff_q or slot.pending_input is not None:
            raise RuntimeError(
                "Cannot extract B=1 state while inputs remain queued for forwarding"
            )
        if slot.last_streams is None:
            raise RuntimeError("Cannot extract B=1 state without ready last_streams")

        model = self.engine.model
        b1_cap = max(slot.next_position + max(slot.remaining_tokens, 0), 1)
        b1_layers = []
        for i, (layer, layer_cache) in enumerate(zip(model.layers, run.cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                b1_layers.append(layer_cache.extract_b1_cache(slot.slot_id))
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                b1_layers.append(
                    layer_cache.extract_b1_cache(
                        slot.slot_id, b1_cap, indexer=layer.self_attn.indexer
                    )
                )
        b1_ple = {
            i: ple_state.extract_b1_state(slot.slot_id)
            for i, ple_state in run.cache.ple_states.items()
        }
        b1_cache = Qwen4Cache(b1_layers, b1_ple)
        b1_streams = _detach_copy(slot.last_streams.reshape(1, 1, -1))
        detached = _collect_cache_arrays(b1_cache) + [b1_streams]
        mx.eval(*detached)  # guard: allow-eval

        state = Qwen4B1State(
            doc_index=slot.doc_index,
            phase=slot.phase,
            cache=b1_cache,
            next_position=slot.next_position,
            last_streams=b1_streams,
            context_ids=tuple(slot.context_ids),
            output_ids=tuple(slot.output_ids),
            remaining_tokens=slot.remaining_tokens,
            grammar=slot.helper,
            matcher=slot.matcher,
            rng=slot.rng,
            temperature=run.temperature,
            top_p=run.top_p,
            stop_ids=slot.stop_ids,
            loop_abort=run.loop_abort,
            telemetry=(
                tuple(
                    dict(row) if isinstance(row, Mapping) else tuple(row)
                    for row in slot.telemetry
                )
                if slot.telemetry is not None
                else None
            ),
            think_close_id=slot.think_close_id,
        )
        # Release slot from rolling scheduler so source banks cannot alias extracted state.
        run.slots[slot.slot_id] = None
        self._reset_slot_banks(run.cache, slot.slot_id)
        return state

    def _encode_prompts(
        self,
        prompts: Sequence[str | Sequence[int]],
        *,
        use_chat_template: bool,
        think_enabled: Sequence[bool],
        enable_thinking: bool | None,
        reasoning_effort: str | None,
        preserve_thinking: bool | None,
        think_open_ids: list[int],
    ) -> list[list[int]]:
        tok = self.engine.tokenizer
        fallback_tok = tok.bos_token_id or self.engine.model.config.eos_id
        encoded: list[list[int]] = []
        for idx, prompt in enumerate(prompts):
            wants_think = bool(think_enabled[idx])
            if isinstance(prompt, str):
                if use_chat_template:
                    doc_enable = True if wants_think else False
                    doc_effort = reasoning_effort if wants_think else None
                    ids = list(
                        tok.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=True,
                            enable_thinking=doc_enable,
                            reasoning_effort=doc_effort,
                            preserve_thinking=preserve_thinking,
                        )
                    )
                else:
                    ids = list(tok.encode(prompt))
                    if not ids:
                        ids = [fallback_tok]
                    if wants_think and (
                        len(ids) < len(think_open_ids)
                        or ids[-len(think_open_ids) :] != think_open_ids
                    ):
                        ids = ids + list(think_open_ids)
            else:
                ids = [int(t) for t in prompt]
                if not ids:
                    ids = [fallback_tok]
                if wants_think and (
                    len(ids) < len(think_open_ids)
                    or ids[-len(think_open_ids) :] != think_open_ids
                ):
                    ids = ids + list(think_open_ids)
            encoded.append(ids)
        return encoded

    def _finalize_slot(
        self,
        slot: _SlotState,
        results: list[GenerationItem | None],
        run: _ActivePass,
    ) -> None:
        text = self.engine.tokenizer.decode(slot.output_ids, skip_special_tokens=True)
        n_out = len(slot.output_ids)
        results[slot.doc_index] = GenerationItem(
            text=text,
            token_ids=list(slot.output_ids),
            finish_reason=slot.finish_reason,
            telemetry=slot.telemetry,
            completion_tokens=n_out,
            answer_tokens=n_out,
        )
        run.slots[slot.slot_id] = None

    def _observe_ram_prefix_target(
        self,
        orig_ids: Sequence[int],
        *,
        full_limit: int,
        reused_len: int,
        d1_admitted: bool,
        in_flight_keys: set[str],
    ) -> tuple[str, int] | None:
        """Track chained chunk sightings (2-hit admission) and return deepest new `(key, target_len)` (`fs-xjs9`)."""
        ptree = self.prefix_tree
        if (
            ptree is None
            or full_limit < _PREFIX_CHUNK
            or not ptree.should_write_snapshots()
        ):
            return None
        max_chunks = min(full_limit // _PREFIX_CHUNK, _MAX_RAM_PREFIX_CHUNKS)
        if max_chunks <= 0:
            return None
        cur_k = chain_key(ROOT_KEY, orig_ids[:_PREFIX_CHUNK])
        best_depth = 1 if d1_admitted else 0
        best_key = cur_k if d1_admitted else ""
        contig_admitted = d1_admitted
        for d_idx in range(2, max_chunks + 1):
            c_toks = orig_ids[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
            cur_k = chain_key(cur_k, c_toks)
            if d_idx * _PREFIX_CHUNK <= reused_len:
                if contig_admitted:
                    best_depth = d_idx
                    best_key = cur_k
                continue
            cnt = self._seen_chunk_chains.get(cur_k, 0) + 1
            self._seen_chunk_chains[cur_k] = cnt
            self._seen_chunk_chains.move_to_end(cur_k)
            while len(self._seen_chunk_chains) > _SEEN_CHAIN_WINDOW:
                self._seen_chunk_chains.popitem(last=False)
            if contig_admitted and cnt >= 2:
                best_depth = d_idx
                best_key = cur_k
            else:
                contig_admitted = False
        best_len = best_depth * _PREFIX_CHUNK
        if (
            best_len > reused_len
            and best_key
            and not ptree.has_snapshot(best_key)
            and best_key not in in_flight_keys
        ):
            return best_key, best_len
        return None

    def _publish_ram_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot: _SlotState,
        *,
        key: str,
        toks: list[int],
        target_len: int,
        stats: dict[str, Any],
    ) -> bool:
        """Capture and publish a multi-chunk QSA + exact GDN/PLE leaf snapshot into RAM `PrefixTree`."""
        ptree = self.prefix_tree
        if ptree is None or slot.last_streams is None or ptree.has_snapshot(key):
            return False
        qsa_snaps, snap_payload = self._capture_prefix_snapshot(
            cache, slot.slot_id, slot.last_streams, prefix_len=target_len
        )
        total_bytes = payload_nbytes(qsa_snaps) + payload_nbytes(snap_payload)
        if total_bytes > ptree.byte_budget:
            stats["prefix_publish_rejected"] += 1
            return False

        all_arrs: list[mx.array] = []
        for qsnap in qsa_snaps.values():
            all_arrs.extend(qsnap.arrays())
        for gsnap in snap_payload["gdn"].values():
            all_arrs.extend(gsnap.arrays())
        for psnap in snap_payload["ple"].values():
            all_arrs.append(psnap.conv)
        all_arrs.append(snap_payload["last_streams"])
        mx.eval(*all_arrs)  # guard: allow-eval

        n_chunks = target_len // _PREFIX_CHUNK
        # Hold `ptree._lock` (re-entrant `threading.RLock`) continuously across the
        # `has_snapshot` re-check, RAM-only chain inspection, `insert`, `rollback_keys`,
        # and `attach_snapshot` so concurrent `clear()`/`insert()` cannot interleave
        # (lock order stays strictly `engine._lock -> ptree._lock -> disk_store._lock`).
        ram_nodes = getattr(ptree, "_nodes", None)
        ram_lock = getattr(ptree, "_lock", None)
        lock_ctx = ram_lock if ram_lock is not None else contextlib.nullcontext()
        with lock_ctx:
            if ptree.has_snapshot(key):
                return False

            existing_keys: set[str] = set()
            leaf_exists_without_qsa = False
            if isinstance(ram_nodes, dict):
                cur_k = ROOT_KEY
                for d_idx in range(1, n_chunks + 1):
                    c_tup = tuple(
                        int(t)
                        for t in toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                    )
                    cur_k = chain_key(cur_k, c_tup)
                    nd = ram_nodes.get(cur_k)
                    if nd is not None and nd.tokens == c_tup:
                        existing_keys.add(cur_k)
                        if d_idx == n_chunks and not isinstance(nd.chunk, dict):
                            leaf_exists_without_qsa = True
            else:
                pre_exist = ptree.match(toks, limit=target_len, needs_snapshot=False)
                existing_keys = set(pre_exist.keys)
                leaf_exists_without_qsa = (
                    len(pre_exist.chunks) == n_chunks
                    and not isinstance(pre_exist.chunks[-1], dict)
                )

            inserted_keys: list[str] = []
            parent_k: str | None = None
            ok_ins = True
            for d_idx in range(1, n_chunks + 1):
                c_toks = toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                c_payload: Any = (
                    qsa_snaps
                    if (d_idx == n_chunks and not leaf_exists_without_qsa)
                    else ()
                )
                nk = ptree.insert(
                    parent=parent_k,
                    depth=d_idx,
                    tokens=c_toks,
                    chunk=c_payload,
                )
                if nk is None:
                    ok_ins = False
                    break
                if nk not in existing_keys:
                    inserted_keys.append(nk)
                parent_k = nk

            if not ok_ins or parent_k is None:
                if inserted_keys:
                    ptree.rollback_keys(inserted_keys)
                stats["prefix_publish_rejected"] += 1
                return False

            attach_payload = (
                dict(snap_payload, qsa=qsa_snaps)
                if leaf_exists_without_qsa
                else snap_payload
            )
            ok_att = ptree.attach_snapshot(
                parent_k,
                attach_payload,
                rollback_keys_on_fail=inserted_keys,
            )
            if ok_att:
                stats["prefix_published"] += 1
                return True
            stats["prefix_publish_rejected"] += 1
            return False

    def _prefill_window(
        self,
        window_slots: list[_SlotState],
        orig_prompts: dict[int, list[int]],
        prefix_eligible_lens: dict[int, int],
        upfront_by_slot: dict[int, list[int]],
        schema_group_by_slot: dict[int, int | None],
        cache: Qwen4Cache,
        stats: dict[str, Any],
    ) -> None:
        model = self.engine.model
        chunk_size = self.engine.prefill_chunk_size
        cold_prefix_slots: list[_SlotState] = []
        publish_meta: dict[int, tuple[str, list[int]]] = {}
        # slot_id -> (key, target_len, prefix_toks) for multi-chunk RAM snapshot publish (> 256 tok)
        ram_deep_publish_meta: dict[int, tuple[str, int, list[int]]] = {}
        # slot_id -> [targets_queue[(key, target_len, is_deepest)], deep_toks, session_total_len, committed_depth]
        deep_publish_meta: dict[int, list[Any]] = {}
        suffix_queues: dict[int, list[int]] = {}
        in_flight_keys: set[str] = set()
        shared_qsa_len = max(
            (
                int(lc.shared_prefix_len)
                for lc in cache.layers
                if isinstance(lc, BatchQSAKVCache) and lc.shared_prefix_len > 0
            ),
            default=0,
        )
        has_shared_qsa = shared_qsa_len > 0
        disk_on = (self.prefix_disk_store is not None) and (not has_shared_qsa)

        for slot in window_slots:
            orig_ids = orig_prompts[slot.slot_id]
            prefix_elig = prefix_eligible_lens[slot.slot_id]
            upfront = upfront_by_slot[slot.slot_id]
            self._reset_slot_banks(cache, slot.slot_id)

            hit = False
            reused_len = 0
            if self.prefix_tree is not None and prefix_elig >= _PREFIX_CHUNK:
                if (
                    self.prefix_tree.node_count == 0
                    and int(self.prefix_tree.stats().get("seen_first_chunks", 0)) == 0
                    and self._seen_chunk_chains
                ):
                    self._seen_chunk_chains.clear()
                full_limit = (prefix_elig // _PREFIX_CHUNK) * _PREFIX_CHUNK
                match_limit = shared_qsa_len if has_shared_qsa else full_limit
                match = (
                    self.prefix_tree.match(
                        orig_ids,
                        limit=match_limit,
                        needs_snapshot=True,
                        restore_deepest_snapshot_from_disk=True,
                    )
                    if disk_on
                    else self.prefix_tree.match(
                        orig_ids, limit=match_limit, needs_snapshot=True
                    )
                )
                d1_admitted = False
                if (
                    not match.is_empty
                    and match.reused_tokens >= _PREFIX_CHUNK
                    and match.chunks
                    and self._matches_router_profile(match.snapshot)
                ):
                    reused_len = int(match.reused_tokens)
                    restored_streams = self._restore_prefix_snapshot(
                        cache, slot.slot_id, match.chunks[-1], match.snapshot
                    )
                    slot.next_position = reused_len
                    slot.context_ids = list(orig_ids[:reused_len])
                    slot.last_streams = restored_streams
                    self.prefix_tree.record(
                        match, restored=True, count_for_circuit_breaker=False
                    )
                    stats["prefix_hits"] += 1
                    stats["prefix_reused_tokens"] += reused_len
                    hit = True
                    d1_admitted = True
                else:
                    d1_admitted = bool(
                        self.prefix_tree.admit_prefix(orig_ids, admission_min_hits=2)
                    )
                    self.prefix_tree.record(
                        match, restored=False, count_for_circuit_breaker=False
                    )
                    stats["prefix_misses"] += 1

                if (
                    disk_on
                    and self.prefix_disk_store is not None
                    and full_limit >= self.prefix_disk_store.min_disk_tokens
                    and full_limit > reused_len
                ):
                    fkey = chain_key(ROOT_KEY, orig_ids[:_PREFIX_CHUNK])
                    if self.prefix_disk_store.is_admitted(
                        first_chunk_key=fkey, total_tokens=full_limit
                    ):
                        if self.prefix_disk_snapshot_stride > 0:
                            b_positions = snapshot_boundaries(
                                reused_len,
                                full_limit,
                                chunk_tokens=_PREFIX_CHUNK,
                                snapshot_stride=self.prefix_disk_snapshot_stride,
                                include_deepest=True,
                            )
                        else:
                            b_positions = [full_limit]
                        keys_by_pos: dict[int, str] = {}
                        cur_k = ROOT_KEY
                        for d_i in range(full_limit // _PREFIX_CHUNK):
                            cur_k = chain_key(
                                cur_k,
                                orig_ids[
                                    d_i * _PREFIX_CHUNK : (d_i + 1) * _PREFIX_CHUNK
                                ],
                            )
                            keys_by_pos[(d_i + 1) * _PREFIX_CHUNK] = cur_k
                        targets: list[tuple[str, int, bool]] = []
                        for pos in b_positions:
                            if pos <= _PREFIX_CHUNK:
                                continue
                            tk = keys_by_pos[pos]
                            if (
                                not self.prefix_tree.has_snapshot(tk)
                                and tk not in in_flight_keys
                            ):
                                in_flight_keys.add(tk)
                                targets.append((tk, pos, pos == full_limit))
                        if targets:
                            deep_publish_meta[slot.slot_id] = [
                                targets,
                                list(orig_ids[:full_limit]),
                                full_limit,
                                reused_len // _PREFIX_CHUNK,
                            ]

                # RAM multi-chunk 2-hit admission (`fs-xjs9`): schedule exact shared boundary
                # when disk deep-publish is not already handling this slot.
                if slot.slot_id not in deep_publish_meta:
                    ram_target = self._observe_ram_prefix_target(
                        orig_ids,
                        full_limit=full_limit,
                        reused_len=reused_len,
                        d1_admitted=d1_admitted,
                        in_flight_keys=in_flight_keys,
                    )
                    if ram_target is not None:
                        tgt_key, tgt_len = ram_target
                        in_flight_keys.add(tgt_key)
                        if tgt_len == _PREFIX_CHUNK:
                            publish_meta[slot.slot_id] = (
                                tgt_key,
                                list(orig_ids[:_PREFIX_CHUNK]),
                            )
                        else:
                            ram_deep_publish_meta[slot.slot_id] = (
                                tgt_key,
                                tgt_len,
                                list(orig_ids[:tgt_len]),
                            )

            if has_shared_qsa and (not hit or reused_len != shared_qsa_len):
                raise RuntimeError(
                    f"Shared-prefix QSA cache attached ({shared_qsa_len} tokens) but slot {slot.slot_id} "
                    f"missed prefix tree (reused={reused_len}, prefix_elig={prefix_elig}, prompt_len={len(orig_ids)})"
                )
            if hit:
                suffix_queues[slot.slot_id] = list(orig_ids[reused_len:]) + upfront
            elif prefix_elig >= _PREFIX_CHUNK:
                cold_prefix_slots.append(slot)
                suffix_queues[slot.slot_id] = list(orig_ids[_PREFIX_CHUNK:]) + upfront
            else:
                suffix_queues[slot.slot_id] = list(orig_ids) + upfront

        # Stage A: uniform 256-token cold prefix prefill (always split at 256 for boundary parity).
        if cold_prefix_slots:
            step = min(chunk_size, _PREFIX_CHUNK)
            for start in range(0, _PREFIX_CHUNK, step):
                stop = min(start + step, _PREFIX_CHUNK)
                width = stop - start
                toks_np = np.asarray(
                    [orig_prompts[s.slot_id][start:stop] for s in cold_prefix_slots],
                    dtype=np.int32,
                )
                s_ids = tuple(s.slot_id for s in cold_prefix_slots)
                out = model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    cache,
                    host_token_ids=toks_np,
                    ple_packed_caches=self.ple_packed_caches,
                    slot_ids=s_ids,
                    exact=None,
                )
                stats["prefill_waves"] += 1
                for r, s in enumerate(cold_prefix_slots):
                    s.context_ids.extend(orig_prompts[s.slot_id][start:stop])
                    s.next_position += width
                    s.last_streams = out[r, width - 1 : width, :]
                wave_arrs = _collect_cache_arrays(cache)
                wave_arrs.extend(
                    s.last_streams
                    for s in cold_prefix_slots
                    if s.last_streams is not None
                )
                del out
                if wave_arrs:
                    mx.eval(*wave_arrs)  # guard: allow-eval

            # Publish admitted prefixes at exact logical position 256 (one candidate at a time).
            if self.prefix_tree is not None and publish_meta:
                for s in cold_prefix_slots:
                    meta = publish_meta.get(s.slot_id)
                    if meta is None or s.last_streams is None:
                        continue
                    key, tok_chunk = meta
                    self._publish_ram_prefix_snapshot(
                        cache,
                        s,
                        key=key,
                        toks=tok_chunk,
                        target_len=_PREFIX_CHUNK,
                        stats=stats,
                    )

        # Stage B: prefill remaining suffixes, packed within the admitted window by schema & length.
        remaining_slots = [s for s in window_slots if suffix_queues[s.slot_id]]
        if not remaining_slots:
            if len(window_slots) == 1 and all(
                lc.b_slots == 1 for lc in cache.layers if isinstance(lc, BatchQSAKVCache)
            ):
                cache.release_prefill_pooled_bf16()
            return
        remaining_slots.sort(
            key=lambda s: (
                -1
                if schema_group_by_slot[s.slot_id] is None
                else int(schema_group_by_slot[s.slot_id]),  # type: ignore[arg-type]
                -len(suffix_queues[s.slot_id]),
                s.slot_id,
            )
        )
        cursors = {s.slot_id: 0 for s in remaining_slots}
        while True:
            wave = [
                s
                for s in remaining_slots
                if cursors[s.slot_id] < len(suffix_queues[s.slot_id])
            ]
            if not wave:
                break
            lens = []
            for s in wave:
                rem_w = min(chunk_size, len(suffix_queues[s.slot_id]) - cursors[s.slot_id])
                dmeta = deep_publish_meta.get(s.slot_id)
                if dmeta is not None and dmeta[0]:
                    next_target = dmeta[0][0][1]
                    if s.next_position < next_target:
                        rem_w = min(rem_w, next_target - s.next_position)
                rmeta = ram_deep_publish_meta.get(s.slot_id)
                if rmeta is not None:
                    r_target = rmeta[1]
                    if s.next_position < r_target:
                        rem_w = min(rem_w, r_target - s.next_position)
                lens.append(rem_w)
            max_w = max(lens)
            toks_np = np.zeros((len(wave), max_w), dtype=np.int32)
            for r, (s, width) in enumerate(zip(wave, lens)):
                pos = cursors[s.slot_id]
                toks_np[r, :width] = suffix_queues[s.slot_id][pos : pos + width]
            s_ids = tuple(s.slot_id for s in wave)
            v_lens = tuple(lens) if any(w != max_w for w in lens) else None
            out = model.forward_streams(
                mx.array(toks_np, dtype=mx.int32),
                cache,
                host_token_ids=toks_np,
                ple_packed_caches=self.ple_packed_caches,
                slot_ids=s_ids,
                valid_lengths=v_lens,
                exact=None,
            )
            stats["prefill_waves"] += 1
            for r, (s, width) in enumerate(zip(wave, lens)):
                pos = cursors[s.slot_id]
                chunk_toks = suffix_queues[s.slot_id][pos : pos + width]
                cursors[s.slot_id] = pos + width
                s.context_ids.extend(chunk_toks)
                s.next_position += width
                s.last_streams = out[r, width - 1 : width, :]
            wave_arrs = _collect_cache_arrays(cache)
            wave_arrs.extend(
                s.last_streams for s in wave if s.last_streams is not None
            )
            del out
            if wave_arrs:
                mx.eval(*wave_arrs)  # guard: allow-eval
            if ram_deep_publish_meta and self.prefix_tree is not None:
                for s in wave:
                    rmeta = ram_deep_publish_meta.get(s.slot_id)
                    if rmeta is None or s.last_streams is None:
                        continue
                    r_key, r_target_len, r_toks = rmeta
                    if s.next_position != r_target_len:
                        continue
                    ram_deep_publish_meta.pop(s.slot_id, None)
                    self._publish_ram_prefix_snapshot(
                        cache,
                        s,
                        key=r_key,
                        toks=r_toks,
                        target_len=r_target_len,
                        stats=stats,
                    )
            if deep_publish_meta and self.prefix_tree is not None:
                for s in wave:
                    dmeta = deep_publish_meta.get(s.slot_id)
                    if dmeta is None or not dmeta[0] or s.last_streams is None:
                        continue
                    targets_q, deep_toks, session_total_len, committed_depth = dmeta
                    if s.next_position != targets_q[0][1]:
                        continue
                    deep_k, target_len, is_deepest = targets_q.pop(0)
                    if not targets_q:
                        deep_publish_meta.pop(s.slot_id, None)
                    if self.prefix_tree.has_snapshot(deep_k):
                        dmeta[3] = max(committed_depth, target_len // _PREFIX_CHUNK)
                        continue
                    qsa_snaps, snap_payload = self._capture_prefix_snapshot(
                        cache, s.slot_id, s.last_streams, prefix_len=target_len
                    )
                    all_arrs: list[mx.array] = []
                    for qsnap in qsa_snaps.values():
                        all_arrs.extend(qsnap.arrays())
                    for gsnap in snap_payload["gdn"].values():
                        all_arrs.extend(gsnap.arrays())
                    for psnap in snap_payload["ple"].values():
                        all_arrs.append(psnap.conv)
                    all_arrs.append(snap_payload["last_streams"])
                    mx.eval(*all_arrs)  # guard: allow-eval
                    n_chunks = target_len // _PREFIX_CHUNK
                    qsa_bytes = payload_nbytes(qsa_snaps)
                    snap_bytes = payload_nbytes(snap_payload)
                    total_bytes = qsa_bytes + snap_bytes

                    # Intermediate fine-grained checkpoint (`disk_snapshot_stride=2`): keep lightweight QSA KV
                    # in RAM when it fits and demote recurrent GDN+PLE snapshot straight to SSD (`fs-h2bc`).
                    if not is_deepest:
                        if qsa_bytes > self.prefix_tree.byte_budget:
                            if (
                                self.prefix_disk_store is not None
                                and target_len >= self.prefix_disk_store.min_disk_tokens
                            ):
                                tok_chunks = [
                                    deep_toks[
                                        i * _PREFIX_CHUNK : (i + 1) * _PREFIX_CHUNK
                                    ]
                                    for i in range(n_chunks)
                                ]
                                chunk_list = [() for _ in range(n_chunks - 1)] + [
                                    qsa_snaps
                                ]
                                if self.prefix_disk_store.put(
                                    chain_key=deep_k,
                                    parent_chain_key=ROOT_KEY,
                                    first_chunk_key=chain_key(ROOT_KEY, tok_chunks[0]),
                                    start_depth=1,
                                    end_depth=n_chunks,
                                    chunk_tokens=_PREFIX_CHUNK,
                                    tokens=tok_chunks,
                                    chunks=chunk_list,
                                    snapshot=snap_payload,
                                    payload_bytes=total_bytes,
                                ):
                                    stats["prefix_published"] += 1
                                    dmeta[3] = max(committed_depth, n_chunks)
                            continue
                        new_keys: list[str] = []
                        parent_k: str | None = None
                        ok_ins = True
                        for d_idx in range(1, n_chunks + 1):
                            c_toks = deep_toks[
                                (d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK
                            ]
                            c_payload = qsa_snaps if d_idx == n_chunks else ()
                            nk = self.prefix_tree.insert(
                                parent=parent_k,
                                depth=d_idx,
                                tokens=c_toks,
                                chunk=c_payload,
                            )
                            if nk is None:
                                ok_ins = False
                                break
                            if d_idx > committed_depth:
                                new_keys.append(nk)
                            parent_k = nk
                        if not ok_ins or parent_k is None:
                            if new_keys:
                                self.prefix_tree.rollback_keys(new_keys)
                            continue
                        ok_dem = self.prefix_tree.demote_snapshot_to_disk(
                            parent_k,
                            snapshot=snap_payload,
                            session_tokens=session_total_len,
                        )
                        if ok_dem:
                            stats["prefix_published"] += 1
                            dmeta[3] = max(committed_depth, n_chunks)
                        elif new_keys:
                            self.prefix_tree.rollback_keys(new_keys)
                        continue

                    if (
                        total_bytes > self.prefix_tree.byte_budget
                        and self.prefix_disk_store is not None
                    ):
                        tok_chunks = [
                            deep_toks[
                                i * _PREFIX_CHUNK : (i + 1) * _PREFIX_CHUNK
                            ]
                            for i in range(n_chunks)
                        ]
                        chunk_list = [() for _ in range(n_chunks - 1)] + [
                            qsa_snaps
                        ]
                        ok_disk = self.prefix_disk_store.put(
                            chain_key=deep_k,
                            parent_chain_key=ROOT_KEY,
                            first_chunk_key=chain_key(ROOT_KEY, tok_chunks[0]),
                            start_depth=1,
                            end_depth=n_chunks,
                            chunk_tokens=_PREFIX_CHUNK,
                            tokens=tok_chunks,
                            chunks=chunk_list,
                            snapshot=snap_payload,
                            payload_bytes=total_bytes,
                        )
                        if ok_disk:
                            stats["prefix_published"] += 1
                        else:
                            stats["prefix_publish_rejected"] += 1
                        continue
                    inserted_keys: list[str] = []
                    parent_k = None
                    ok_ins = True
                    for d_idx in range(1, n_chunks + 1):
                        c_toks = deep_toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                        c_payload = qsa_snaps if d_idx == n_chunks else ()
                        nk = self.prefix_tree.insert(
                            parent=parent_k,
                            depth=d_idx,
                            tokens=c_toks,
                            chunk=c_payload,
                        )
                        if nk is None:
                            ok_ins = False
                            break
                        if d_idx > committed_depth:
                            inserted_keys.append(nk)
                        parent_k = nk
                    if not ok_ins or parent_k is None:
                        if inserted_keys:
                            self.prefix_tree.rollback_keys(inserted_keys)
                        stats["prefix_publish_rejected"] += 1
                        continue
                    ok_att = self.prefix_tree.attach_snapshot(
                        parent_k,
                        snap_payload,
                        rollback_keys_on_fail=inserted_keys,
                    )
                    if ok_att:
                        stats["prefix_published"] += 1
                    else:
                        stats["prefix_publish_rejected"] += 1
        if len(window_slots) == 1 and all(
            lc.b_slots == 1 for lc in cache.layers if isinstance(lc, BatchQSAKVCache)
        ):
            cache.release_prefill_pooled_bf16()

    def _run_pass(
        self,
        prompt_ids_list: list[list[int]],
        max_tokens_per_doc: list[int],
        *,
        phase: Literal["think", "answer"],
        per_doc_grammar: PerDocGrammarHelper | None,
        stop_ids_per_doc: list[frozenset[int]],
        think_close_id: int | None,
        temperature: float,
        top_p: float,
        seed: int | None,
        collect_telemetry: bool,
        loop_abort: bool,
        pass_capacity: int,
        stats: dict[str, Any],
        prefix_eligible_lens: list[int] | None = None,
        rng_doc_indices: list[int] | None = None,
    ) -> list[GenerationItem]:
        n_docs = len(prompt_ids_list)
        if n_docs == 0:
            return []
        eff_prefix_lens = (
            [len(p) for p in prompt_ids_list]
            if prefix_eligible_lens is None
            else prefix_eligible_lens
        )
        eff_rng_indices = (
            list(range(n_docs)) if rng_doc_indices is None else rng_doc_indices
        )
        model = self.engine.model
        eff_b_slots = min(self.b_slots, n_docs)
        trace = engine_trace(self.engine)
        gov = getattr(self.engine, "_memory_governor", None)
        if trace is not None and gov is None:
            trace.error("governor_unavailable")
        elif trace is not None and eff_b_slots >= 1:
            try:
                # Observe the admission limit without changing process-wide MLX settings.
                decision = gov.adapt(eff_b_slots, base_cache_limit_mb=256, apply_mlx=False)
                admitted = decision.b_slots
                if isinstance(admitted, int) and not isinstance(admitted, bool) and 1 <= admitted <= eff_b_slots:
                    eff_b_slots = admitted
                else:
                    trace.error("invalid_governor_slots")
            except Exception as exc:
                trace.error(f"governor_failed:{type(exc).__name__}")
        resolve_idx = getattr(self.engine, "resolve_indexer_mode", None)
        if callable(resolve_idx):
            eff_idx_mode = resolve_idx(pass_capacity, b_slots=eff_b_slots)
        else:
            from .engine import resolve_qsa_indexer_mode

            cfg = getattr(model, "config", None)
            eff_idx_mode = resolve_qsa_indexer_mode(
                getattr(self.engine, "indexer_mode", "bf16"),
                capacity=pass_capacity,
                b_slots=eff_b_slots,
                index_head_dim=int(getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128))),
            )
        resolve_kv = getattr(self.engine, "resolve_kv_mode", None)
        if callable(resolve_kv):
            eff_kv_mode = resolve_kv(pass_capacity, b_slots=eff_b_slots)
        else:
            from .engine import resolve_qsa_kv_mode

            cfg = getattr(model, "config", None)
            eff_kv_mode = resolve_qsa_kv_mode(
                getattr(self.engine, "kv_mode", "auto"),
                capacity=pass_capacity,
                b_slots=eff_b_slots,
                head_dim=int(getattr(cfg, "head_dim", 256)),
            )
        shared_qsa_snaps: dict[int, QSASnapshot] | None = None
        shared_qsa_len = 0
        if (
            eff_b_slots >= 8
            and eff_idx_mode == "bf16"
            and self.prefix_tree is not None
            and self.prefix_disk_store is None
            and n_docs >= 2
            and all(len(p) >= _PREFIX_CHUNK for p in prompt_ids_list)
            and all(el >= _PREFIX_CHUNK for el in eff_prefix_lens)
        ):
            max_common_elig = min(
                min(len(p) for p in prompt_ids_list),
                min(eff_prefix_lens),
            )
            max_common_chunks = min(
                max_common_elig // _PREFIX_CHUNK, _MAX_RAM_PREFIX_CHUNKS
            )
            p0 = prompt_ids_list[0]
            common_chunks = 0
            for c_idx in range(max_common_chunks):
                s0 = c_idx * _PREFIX_CHUNK
                s1 = s0 + _PREFIX_CHUNK
                ref_chunk = p0[s0:s1]
                if all(p[s0:s1] == ref_chunk for p in prompt_ids_list[1:]):
                    common_chunks = c_idx + 1
                else:
                    break
            common_len = common_chunks * _PREFIX_CHUNK
            if common_len >= _PREFIX_CHUNK:
                pre_match = self.prefix_tree.match(
                    p0, limit=common_len, needs_snapshot=True
                )
                if (
                    not pre_match.is_empty
                    and pre_match.reused_tokens >= _PREFIX_CHUNK
                    and pre_match.chunks
                    and self._matches_router_profile(pre_match.snapshot)
                ):
                    cand_len = int(pre_match.reused_tokens)
                    cand_qsa = (
                        pre_match.chunks[-1]
                        if isinstance(pre_match.chunks[-1], dict)
                        else (
                            pre_match.snapshot.get("qsa")
                            if isinstance(pre_match.snapshot, dict)
                            else None
                        )
                    )
                    # Do not downgrade a batch if any doc has a deeper cached snapshot than cand_len.
                    no_deeper = all(
                        (
                            (el // _PREFIX_CHUNK) * _PREFIX_CHUNK <= cand_len
                            or int(
                                self.prefix_tree.match(
                                    p,
                                    limit=(el // _PREFIX_CHUNK) * _PREFIX_CHUNK,
                                    needs_snapshot=True,
                                ).reused_tokens
                            )
                            == cand_len
                        )
                        for p, el in zip(prompt_ids_list, eff_prefix_lens)
                    )
                    if isinstance(cand_qsa, dict) and no_deeper:
                        qsa_ok = True
                        for li, layer in enumerate(model.layers):
                            if layer.is_linear:
                                continue
                            qs = cand_qsa.get(li)
                            if (
                                not isinstance(qs, QSASnapshot)
                                or qs.kv_mode != eff_kv_mode
                                or int(qs.positions.shape[1]) != cand_len
                                or (cand_len % int(qs.compress_ratio) != 0)
                                or int(qs.pooled_keys.shape[1])
                                != (cand_len // int(qs.compress_ratio))
                            ):
                                qsa_ok = False
                                break
                        if qsa_ok:
                            shared_qsa_snaps = cand_qsa
                            shared_qsa_len = cand_len

        alloc_cap = (
            max(1, pass_capacity - shared_qsa_len)
            if shared_qsa_snaps is not None
            else pass_capacity
        )
        if eff_idx_mode == "bf16":
            cache = model.make_rolling_cache(
                alloc_cap,
                eff_b_slots,
                gdn_state_mode=self.gdn_state_mode,
                kv_mode=eff_kv_mode,
            )
        else:
            cache = model.make_rolling_cache(
                alloc_cap,
                eff_b_slots,
                gdn_state_mode=self.gdn_state_mode,
                kv_mode=eff_kv_mode,
                indexer_mode=eff_idx_mode,
                indexer_jensen_beta=getattr(self.engine, "indexer_jensen_beta", None),
                indexer_seed=getattr(self.engine, "indexer_seed", None),
                indexer_transient_bf16_prefill=bool(
                    getattr(self.engine, "indexer_transient_bf16_prefill", True)
                )
                and eff_b_slots == 1,
            )
        if trace is not None:
            trace.admit(
                cache,
                requested=trace.requested_slots or self.b_slots,
                configured=self.b_slots,
                admitted=eff_b_slots,
                capacity=pass_capacity,
                gdn=self.gdn_state_mode,
                stage=phase,
            )
        if shared_qsa_snaps is not None:
            for li, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
                if not layer.is_linear:
                    assert isinstance(layer_cache, BatchQSAKVCache)
                    layer_cache.attach_shared_prefix(shared_qsa_snaps[li])
        base_order = compute_rolling_doc_order(
            prompt_ids_list, b_slots=eff_b_slots, sort_by_length=True
        )
        run = _ActivePass(
            phase=phase,
            cache=cache,
            capacity=pass_capacity,
            slots=[None] * eff_b_slots,
            pending=list(base_order),
            temperature=temperature,
            top_p=top_p,
            loop_abort=loop_abort,
            collect_telemetry=collect_telemetry,
        )
        results: list[GenerationItem | None] = [None] * n_docs
        used_slot_counts = [0] * eff_b_slots
        mtp_tail_checked = False
        self._active_pass = run

        def _maybe_b1_handoff(cur_active: list[_SlotState]) -> bool:
            nonlocal mtp_tail_checked
            if run.pending or len(cur_active) != 1:
                return False
            sole = cur_active[0]
            if sole.ff_q or sole.pending_input is not None or sole.finished:
                return False
            if self._b1_handoff_fn is not None:
                doc_idx = sole.doc_index
                results[doc_idx] = self._b1_handoff_fn(self, sole.slot_id)
                stats["b1_handoffs"] += 1
                return True
            if (
                mtp_tail_checked
                or self.speculative is False
                or run.temperature > 0.0
                or run.collect_telemetry
                or sole.remaining_tokens <= 1
            ):
                return False
            mtp_tail_checked = True
            draft_k = self.engine._resolve_mtp_draft_k(
                has_grammar=(sole.helper is not None),
                speculative=self.speculative,
            )
            if draft_k <= 0:
                return False
            from .mtp import run_decode_mtp

            doc_idx = sole.doc_index
            b1_state = self.extract_b1_state(sole.slot_id)
            results[doc_idx] = run_decode_mtp(
                self.engine,
                b1_state,
                draft_k=draft_k,
                adaptive_circuit_breaker=(self.speculative in (None, "auto")),
                ple_packed_caches=self.ple_packed_caches,
            )
            stats["b1_handoffs"] += 1
            stats["b1_mtp_handoffs"] += 1
            return True

        try:
            while True:
                # 1. Admit / refill window when threshold reached.
                free_ids = [i for i, slot in enumerate(run.slots) if slot is None]
                n_active = eff_b_slots - len(free_ids)
                if run.pending and free_ids and (
                    n_active == 0
                    or len(free_ids) >= self.refill_min
                    or len(run.pending) <= len(free_ids)
                ):
                    take_n = min(len(free_ids), len(run.pending))
                    window_docs = run.pending[:take_n]
                    del run.pending[:take_n]
                    stats["admission_order"].extend(window_docs)
                    stats["refill_windows"] += 1

                    to_prefill: list[_SlotState] = []
                    orig_prompts: dict[int, list[int]] = {}
                    slot_prefix_lens: dict[int, int] = {}
                    upfront_by_slot: dict[int, list[int]] = {}
                    schema_group_by_slot: dict[int, int | None] = {}

                    for slot_id, doc_idx in zip(free_ids[:take_n], window_docs):
                        if used_slot_counts[slot_id] > 0:
                            stats["slot_reuses"] += 1
                        used_slot_counts[slot_id] += 1

                        orig_ids = prompt_ids_list[doc_idx]
                        doc_budget = max_tokens_per_doc[doc_idx]
                        helper = (
                            per_doc_grammar.helper_for_doc(doc_idx)
                            if per_doc_grammar is not None
                            else None
                        )
                        matcher = (
                            per_doc_grammar.new_matcher_for_doc(
                                doc_idx, consume_upfront=False
                            )
                            if per_doc_grammar is not None
                            else None
                        )
                        doc_stops = stop_ids_per_doc[doc_idx]
                        rng_idx = eff_rng_indices[doc_idx]
                        rng_seed = (
                            None
                            if seed is None
                            else (int(seed) if phase == "answer" else int(seed) ^ 0x51A7)
                        )
                        slot = _SlotState(
                            slot_id=slot_id,
                            doc_index=doc_idx,
                            phase=phase,
                            next_position=0,
                            remaining_tokens=doc_budget,
                            stop_ids=doc_stops,
                            think_close_id=think_close_id,
                            helper=helper,
                            matcher=matcher,
                            rng=_make_doc_rng(rng_seed, rng_idx),
                            telemetry=[] if collect_telemetry else None,
                        )
                        run.slots[slot_id] = slot

                        upfront_accepted: list[int] = []
                        if matcher is not None and per_doc_grammar is not None:
                            raw_up = per_doc_grammar.upfront_ff_for_doc(doc_idx)
                            if raw_up:
                                free_cap = max(0, pass_capacity - len(orig_ids))
                                up_limit = min(doc_budget, free_cap)
                                stop_pos = None
                                for j, tid in enumerate(raw_up):
                                    if int(tid) in doc_stops:
                                        stop_pos = j
                                        break
                                cand = (
                                    raw_up[:stop_pos]
                                    if stop_pos is not None
                                    else raw_up
                                )
                                cand = cand[:up_limit]
                                if cand:
                                    n_acc = int(matcher.try_consume_tokens(cand))
                                    if n_acc > 0:
                                        upfront_accepted = [
                                            int(t) for t in cand[:n_acc]
                                        ]
                                        slot.output_ids.extend(upfront_accepted)
                                        slot.remaining_tokens -= n_acc
                                        stats["upfront_ff_tokens"] += n_acc
                                        if matcher.is_stopped():
                                            slot.finish_reason = "stop"
                                            slot.finished = True
                                        elif slot.remaining_tokens <= 0:
                                            slot.finish_reason = (
                                                "stop"
                                                if matcher.is_accepting()
                                                else "length"
                                            )
                                            slot.finished = True
                                elif stop_pos == 0:
                                    slot.finish_reason = "stop"
                                    slot.finished = True
                        if slot.remaining_tokens <= 0 and not slot.finished:
                            slot.finish_reason = (
                                "stop"
                                if (matcher is not None and matcher.is_accepting())
                                else "length"
                            )
                            slot.finished = True

                        if slot.finished:
                            self._finalize_slot(slot, results, run)
                            continue

                        to_prefill.append(slot)
                        orig_prompts[slot_id] = orig_ids
                        slot_prefix_lens[slot_id] = eff_prefix_lens[doc_idx]
                        upfront_by_slot[slot_id] = upfront_accepted
                        schema_group_by_slot[slot_id] = (
                            per_doc_grammar.schema_group_for_doc(doc_idx)
                            if per_doc_grammar is not None
                            else None
                        )

                    if to_prefill:
                        if trace is not None:
                            trace.phase = "prefill"
                        self._prefill_window(
                            to_prefill,
                            orig_prompts,
                            slot_prefix_lens,
                            upfront_by_slot,
                            schema_group_by_slot,
                            cache,
                            stats,
                        )
                    continue

                active_slots = [slot for slot in run.slots if slot is not None]
                if not active_slots:
                    break

                if trace is not None:
                    trace.phase = "decode"

                # Boundary handoff when finite batch drains to 1 live slot at an ordinary boundary.
                if _maybe_b1_handoff(active_slots):
                    break

                # 2. Decide: harvest mid-decode forced tokens for ready slots.
                any_finished = False
                for slot in active_slots:
                    if (
                        slot.finished
                        or slot.ff_q
                        or slot.pending_input is not None
                    ):
                        continue
                    if slot.matcher is not None and slot.matcher.is_stopped():
                        slot.finish_reason = "stop"
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.remaining_tokens <= 0:
                        slot.finish_reason = (
                            "stop"
                            if (
                                slot.matcher is not None
                                and slot.matcher.is_accepting()
                            )
                            else "length"
                        )
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.matcher is not None and self._enable_mid_ff:
                        raw_ff = list(slot.matcher.compute_ff_tokens())
                        if raw_ff:
                            free_cap = max(0, pass_capacity - slot.next_position)
                            ff_limit = min(slot.remaining_tokens, free_cap)
                            stop_pos = None
                            for j, tid in enumerate(raw_ff):
                                if int(tid) in slot.stop_ids:
                                    stop_pos = j
                                    break
                            if stop_pos == 0:
                                slot.finish_reason = "stop"
                                slot.finished = True
                                any_finished = True
                                continue
                            cand = (
                                raw_ff[:stop_pos]
                                if stop_pos is not None
                                else raw_ff
                            )
                            cand = cand[:ff_limit]
                            if cand:
                                n_acc = int(slot.matcher.try_consume_tokens(cand))
                                if n_acc > 0:
                                    accepted = [int(t) for t in cand[:n_acc]]
                                    loop_cut = None
                                    if loop_abort:
                                        probe_out = list(slot.output_ids)
                                        for j, tid in enumerate(accepted):
                                            probe_out.append(tid)
                                            if _is_repeat_abort(
                                                probe_out,
                                                slot.matcher,
                                                self.engine.tokenizer,
                                            ):
                                                loop_cut = j + 1
                                                break
                                    if loop_cut is not None:
                                        extra = n_acc - loop_cut
                                        if extra > 0:
                                            slot.matcher.rollback(extra)
                                        accepted = accepted[:loop_cut]
                                        slot.output_ids.extend(accepted)
                                        slot.remaining_tokens -= len(accepted)
                                        stats["ff_tokens"] += len(accepted)
                                        slot.finish_reason = "loop"
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    slot.output_ids.extend(accepted)
                                    slot.remaining_tokens -= len(accepted)
                                    stats["ff_tokens"] += len(accepted)
                                    if slot.matcher.is_stopped():
                                        slot.finish_reason = "stop"
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    if slot.remaining_tokens <= 0:
                                        slot.finish_reason = (
                                            "stop"
                                            if slot.matcher.is_accepting()
                                            else "length"
                                        )
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    slot.ff_q.extend(accepted)

                if any_finished:
                    for slot in active_slots:
                        if slot.finished:
                            self._finalize_slot(slot, results, run)
                    active_slots = [slot for slot in run.slots if slot is not None]
                    if not active_slots:
                        continue
                    if _maybe_b1_handoff(active_slots):
                        break

                # 3. Sample for slots that need a prediction (skip mixer & head if M_samp == 0).
                sample_slots = [
                    slot
                    for slot in active_slots
                    if not slot.finished
                    and not slot.ff_q
                    and slot.pending_input is None
                ]
                m_samp = len(sample_slots)
                if m_samp == 0:
                    stats["head_skips"] += 1
                elif m_samp == 1:
                    slot = sample_slots[0]
                    assert slot.last_streams is not None
                    mixed = model.hyper_connection_mixer(
                        slot.last_streams.reshape(1, 1, -1)
                    )[:, 0, :]
                    picked, step_tel = self.engine._choose(
                        mixed[0],
                        slot.output_ids,
                        slot.helper,
                        slot.matcher,
                        temperature=temperature,
                        top_p=top_p,
                        rng=slot.rng,
                        telemetry=collect_telemetry,
                        loop_abort=loop_abort,
                    )
                    stats["head_calls"] += 1
                    stats["sampled_tokens"] += 1
                    self._apply_sampled_token(
                        slot, picked, step_tel, loop_abort=loop_abort
                    )
                else:
                    streams = mx.concatenate(
                        [s.last_streams.reshape(1, 1, -1) for s in sample_slots],  # type: ignore[union-attr]
                        axis=0,
                    )
                    mixed = model.hyper_connection_mixer(streams)[:, 0, :]
                    batch_logits = model.lm_head(mixed)
                    stats["head_calls"] += 1
                    stats["sampled_tokens"] += m_samp
                    batch_argmax_host: list[int] | None = None
                    batch_stats_host: list[list[float]] | None = None
                    if collect_telemetry:
                        tile_idxs = []
                        tile_stats = []
                        for r, slot in enumerate(sample_slots):
                            allowed = (
                                slot.helper.active_valid_mask(slot.matcher)
                                if slot.helper is not None
                                else None
                            )
                            mask = mx.array(allowed) if allowed is not None else None
                            idx_r, summary_r = _logit_tile(
                                batch_logits[r], 0, True, mask
                            )
                            st_r = mx.stack(
                                (
                                    summary_r[2],
                                    summary_r[3],
                                    summary_r[0] - summary_r[1],
                                    summary_r[4],
                                )
                            )
                            st_r = mx.where(
                                idx_r < 0, mx.full_like(st_r, mx.nan), st_r
                            )
                            tile_idxs.append(idx_r)
                            tile_stats.append(st_r)
                        idx_all = mx.stack(tile_idxs)
                        stats_all = mx.stack(tile_stats)
                        mx.eval(idx_all, stats_all)  # guard: allow-eval
                        batch_argmax_host = [int(v) for v in idx_all.tolist()]
                        batch_stats_host = stats_all.tolist()
                    elif temperature == 0:
                        batch_argmax_mx = mx.where(
                            mx.any(mx.isnan(batch_logits), axis=-1),
                            -1,
                            mx.argmax(batch_logits, axis=-1).astype(mx.int32),
                        )
                        mx.eval(batch_argmax_mx)  # guard: allow-eval
                        batch_argmax_host = [int(v) for v in batch_argmax_mx.tolist()]
                    for r, slot in enumerate(sample_slots):
                        picked, step_tel = self.engine._choose(
                            mixed[r],
                            slot.output_ids,
                            slot.helper,
                            slot.matcher,
                            temperature=temperature,
                            top_p=top_p,
                            rng=slot.rng,
                            telemetry=collect_telemetry,
                            loop_abort=loop_abort,
                            scored_logits=batch_logits[r],
                            scored_argmax=(
                                None
                                if batch_argmax_host is None
                                else batch_argmax_host[r]
                            ),
                            scored_stats=(
                                None
                                if batch_stats_host is None
                                else batch_stats_host[r]
                            ),
                        )
                        self._apply_sampled_token(
                            slot, picked, step_tel, loop_abort=loop_abort
                        )

                for slot in sample_slots:
                    if slot.finished:
                        self._finalize_slot(slot, results, run)

                active_slots = [slot for slot in run.slots if slot is not None]
                if not active_slots:
                    continue

                # 4. Tail drain (`exact=False`) when no docs await admission, narrow tail, and >= 3 queued FF.
                if (
                    not run.pending
                    and 0 < len(active_slots) <= self.tail_ff_max_b
                    and self.max_ff_drain > 1
                ):
                    drain_slots = [s for s in active_slots if len(s.ff_q) >= 3]
                    if drain_slots:
                        ks = [
                            min(self.max_ff_drain, len(s.ff_q) - 1)
                            for s in drain_slots
                        ]
                        max_k = max(ks)
                        toks_np = np.zeros((len(drain_slots), max_k), dtype=np.int32)
                        for r, (s, k) in enumerate(zip(drain_slots, ks)):
                            q_list = list(s.ff_q)
                            toks_np[r, :k] = q_list[:k]
                        s_ids = tuple(s.slot_id for s in drain_slots)
                        v_lens = tuple(ks) if any(k != max_k for k in ks) else None
                        out = model.forward_streams(
                            mx.array(toks_np, dtype=mx.int32),
                            cache,
                            host_token_ids=toks_np,
                            ple_packed_caches=self.ple_packed_caches,
                            slot_ids=s_ids,
                            valid_lengths=v_lens,
                            exact=False,
                        )
                        stats["tail_drains"] += 1
                        stats["tail_drained_tokens"] += sum(ks)
                        for r, (s, k) in enumerate(zip(drain_slots, ks)):
                            drained = [s.ff_q.popleft() for _ in range(k)]
                            s.context_ids.extend(drained)
                            s.next_position += k
                            s.last_streams = out[r, k - 1 : k, :]

                # 5. Normal stepwise advance (`T = 1`, `exact = True`).
                adv_slots: list[_SlotState] = []
                adv_toks: list[int] = []
                adv_from_ff: list[bool] = []
                for slot in active_slots:
                    if slot.pending_input is not None:
                        adv_slots.append(slot)
                        adv_toks.append(slot.pending_input)
                        adv_from_ff.append(False)
                    elif slot.ff_q:
                        adv_slots.append(slot)
                        adv_toks.append(slot.ff_q[0])
                        adv_from_ff.append(True)

                if adv_slots:
                    toks_np = np.asarray([[t] for t in adv_toks], dtype=np.int32)
                    s_ids = tuple(s.slot_id for s in adv_slots)
                    out = model.forward_streams(
                        mx.array(toks_np, dtype=mx.int32),
                        cache,
                        host_token_ids=toks_np,
                        ple_packed_caches=self.ple_packed_caches,
                        slot_ids=s_ids,
                        exact=True,
                    )
                    if mx.default_device() == mx.gpu:
                        mx.async_eval(out)
                    stats["decode_waves"] += 1
                    stats["decode_slot_steps"] += len(adv_slots)
                    for r, (s, tok, from_ff) in enumerate(
                        zip(adv_slots, adv_toks, adv_from_ff)
                    ):
                        if from_ff:
                            s.ff_q.popleft()
                        else:
                            s.pending_input = None
                        s.context_ids.append(tok)
                        s.next_position += 1
                        s.last_streams = out[r, 0:1, :]

                if self._after_wave_hook is not None:
                    self._after_wave_hook(self)
        finally:
            self._active_pass = None

        return [item for item in results if item is not None]

    def _apply_sampled_token(
        self,
        slot: _SlotState,
        picked: int,
        step_tel: dict[str, float] | list[float] | None,
        *,
        loop_abort: bool,
    ) -> None:
        if picked < 0:
            slot.finish_reason = "invalid_logits"
            slot.finished = True
            return
        if slot.matcher is not None and not slot.matcher.validate_tokens([picked]):
            slot.finish_reason = "no_valid_token"
            slot.finished = True
            return
        if picked in slot.stop_ids:
            if slot.phase == "think" and picked == slot.think_close_id:
                slot.finish_reason = "think_close"
            else:
                slot.finish_reason = "stop"
            slot.finished = True
            return
        if slot.matcher is not None:
            slot.matcher.consume_token(picked)
        slot.output_ids.append(picked)
        slot.remaining_tokens -= 1
        if slot.telemetry is not None and step_tel is not None:
            slot.telemetry.append(step_tel)
        if loop_abort and _is_repeat_abort(
            slot.output_ids, slot.matcher, self.engine.tokenizer
        ):
            slot.finish_reason = "loop"
            slot.finished = True
            return
        if slot.matcher is not None and slot.matcher.is_stopped():
            slot.finish_reason = "stop"
            slot.finished = True
            return
        if slot.remaining_tokens <= 0:
            slot.finish_reason = (
                "stop"
                if (slot.matcher is not None and slot.matcher.is_accepting())
                else "length"
            )
            slot.finished = True
            return
        slot.pending_input = picked

    def generate_batch(
        self,
        prompts: Sequence[str | Sequence[int]],
        *,
        max_tokens: int = 512,
        json_schema: str | dict | None = None,
        json_schemas: Sequence[str | dict | None] | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        use_chat_template: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        collect_telemetry: bool = False,
        loop_abort: bool = True,
    ) -> GenerationBatchResult:
        """Generate a finite batch of prompts with continuous slot refill, in input order."""
        max_tok = _validate_nonneg_int(max_tokens, "max_tokens")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid sampling parameters")
        eff_temp = float(temperature)
        eff_top_p = float(top_p)
        think_budget = (
            None
            if thinking_budget_tokens is None
            else _validate_nonneg_int(thinking_budget_tokens, "thinking_budget_tokens")
        )
        ans_max = (
            None
            if answer_max_tokens is None
            else _validate_nonneg_int(answer_max_tokens, "answer_max_tokens")
        )
        if enable_thinking is not None or reasoning_effort is not None:
            Qwen4ChatEncoder.normalize_thinking_controls(
                enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
            )

        n_docs = len(prompts)
        if json_schemas is not None:
            if len(json_schemas) != n_docs:
                raise ValueError(
                    f"json_schemas length ({len(json_schemas)}) must match prompts ({n_docs})"
                )
            resolved_schemas = list(json_schemas)
        else:
            resolved_schemas = [json_schema] * n_docs

        stats: dict[str, Any] = {
            "b_slots": self.b_slots,
            "gdn_state_mode": self.gdn_state_mode,
            "n_docs": n_docs,
            "admission_order": [],
            "refill_windows": 0,
            "slot_reuses": 0,
            "prefill_waves": 0,
            "decode_waves": 0,
            "decode_slot_steps": 0,
            "head_calls": 0,
            "head_skips": 0,
            "sampled_tokens": 0,
            "upfront_ff_tokens": 0,
            "ff_tokens": 0,
            "tail_drains": 0,
            "tail_drained_tokens": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_reused_tokens": 0,
            "prefix_published": 0,
            "prefix_publish_rejected": 0,
            "thinking_passes": 0,
            "b1_handoffs": 0,
            "b1_mtp_handoffs": 0,
        }
        if n_docs == 0:
            stats["ple_cache"] = self.ple_cache_stats()
            return GenerationBatchResult(items=[], stats=stats)

        with self.engine._lock:
            if self.engine._closed:
                raise RuntimeError("Qwen4 engine is closed")

            tok = self.engine.tokenizer
            model = self.engine.model
            max_pos = int(model.config.max_position_embeddings)
            cap_limit = (
                max_pos if self.capacity is None else min(self.capacity, max_pos)
            )

            explicit_disable = (enable_thinking is False) or (
                reasoning_effort == "off"
            )
            pos_budget = think_budget is not None and think_budget > 0
            think_enabled = [
                (
                    (enable_thinking is True and pos_budget)
                    if schema is not None
                    else (pos_budget and not explicit_disable)
                )
                for schema in resolved_schemas
            ]
            any_thinking = any(think_enabled)

            think_open_ids: list[int] = []
            think_close_ids: list[int] = []
            think_close_id: int | None = None
            if any_thinking:
                think_open_ids = list(tok.encode(THINK_O, allow_special=True))
                think_close_ids = list(tok.encode(THINK_C, allow_special=True))
                if not think_open_ids or len(think_close_ids) != 1:
                    raise ValueError(
                        "Tokenizer must encode <think> and </think> as valid control IDs"
                    )
                think_close_id = int(think_close_ids[0])

            encoded_prompts = self._encode_prompts(
                prompts,
                use_chat_template=use_chat_template,
                think_enabled=think_enabled,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
                think_open_ids=think_open_ids,
            )

            # Validate ALL prompt + generation budgets upfront before mutating any slot.
            ans_budget_for_thinking = max_tok if ans_max is None else ans_max
            for idx, (p_ids, does_think) in enumerate(
                zip(encoded_prompts, think_enabled)
            ):
                if does_think:
                    assert think_budget is not None
                    p1_need = len(p_ids) + think_budget + len(think_close_ids)
                    p2_min_need = (
                        len(p_ids) + len(think_close_ids) + ans_budget_for_thinking
                    )
                    if p1_need > cap_limit or p2_min_need > cap_limit:
                        raise ValueError(
                            f"Prompt {idx} thinking/answer budget exceeds capacity ({cap_limit})"
                        )
                else:
                    need = len(p_ids) + max_tok
                    if need > cap_limit:
                        raise ValueError(
                            f"Prompt {idx} length + max_tokens ({need}) exceeds capacity ({cap_limit})"
                        )

            if not any_thinking:
                t_pass0 = time.perf_counter()
                has_any_schema = any(s is not None for s in resolved_schemas)
                grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                }
                if max_whitespace_run is not None:
                    grammar_kw["max_whitespace_run"] = int(max_whitespace_run)
                per_doc_grammar = (
                    PerDocGrammarHelper.from_schemas(
                        tok,
                        resolved_schemas,
                        self.engine.new_to_old,
                        **grammar_kw,
                    )
                    if has_any_schema
                    else None
                )
                stop_ids_per_doc = [
                    (
                        frozenset((per_doc_grammar.helper_for_doc(i).eos_token_id,))  # type: ignore[union-attr]
                        if (
                            per_doc_grammar is not None
                            and per_doc_grammar.helper_for_doc(i) is not None
                        )
                        else self.engine.stop_ids
                    )
                    for i in range(n_docs)
                ]
                pass_cap = max(
                    max(len(p) + max_tok for p in encoded_prompts),
                    1,
                )
                items = self._run_pass(
                    encoded_prompts,
                    [max_tok] * n_docs,
                    phase="answer",
                    per_doc_grammar=per_doc_grammar,
                    stop_ids_per_doc=stop_ids_per_doc,
                    think_close_id=None,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    seed=seed,
                    collect_telemetry=collect_telemetry,
                    loop_abort=loop_abort,
                    pass_capacity=pass_cap,
                    stats=stats,
                )
                for idx, (it, spec) in enumerate(zip(items, resolved_schemas)):
                    it.prompt_tokens = len(encoded_prompts[idx])
                    it.answer_tokens = len(it.token_ids)
                    it.completion_tokens = len(it.token_ids)
                    it.thinking_tokens = 0
                    it.protocol_tokens = 0
                    doc_helper = (
                        per_doc_grammar.helper_for_doc(idx)
                        if per_doc_grammar is not None
                        else None
                    )
                    _populate_json_validity(
                        it, json_schema=spec, grammar_helper=doc_helper
                    )
                stats["decode_sec"] = round(time.perf_counter() - t_pass0, 6)
                stats["docs"] = n_docs
                stats["prompt_tokens"] = sum(it.prompt_tokens for it in items)
                stats["completion_tokens"] = sum(it.completion_tokens for it in items)
                stats["thinking_tokens"] = 0
                stats["answer_tokens"] = sum(it.answer_tokens for it in items)
                stats["protocol_tokens"] = 0
                stats["valid_json_count"] = sum(1 for it in items if it.valid_json)
                stats["valid_schema_count"] = sum(1 for it in items if it.valid_schema)
                stats["ple_cache"] = self.ple_cache_stats()
                if self.prefix_tree is not None:
                    stats["prefix_tree"] = self.prefix_tree.stats()
                if self.prefix_disk_store is not None:
                    stats["prefix_disk"] = self.prefix_disk_store.stats()
                return GenerationBatchResult(items=items, stats=stats)

            # Two-pass bounded thinking.
            assert think_budget is not None and think_close_id is not None
            t_pass0 = time.perf_counter()
            stats["thinking_passes"] = 1
            think_doc_indices = [i for i, flag in enumerate(think_enabled) if flag]
            p1_prompts = [encoded_prompts[i] for i in think_doc_indices]
            p1_stop = self.engine.stop_ids | frozenset((think_close_id,))
            p1_cap = max(
                max(len(p) + think_budget + len(think_close_ids) for p in p1_prompts),
                1,
            )
            p1_items = self._run_pass(
                p1_prompts,
                [think_budget] * len(think_doc_indices),
                phase="think",
                per_doc_grammar=None,
                stop_ids_per_doc=[p1_stop] * len(think_doc_indices),
                think_close_id=think_close_id,
                temperature=eff_temp,
                top_p=eff_top_p,
                seed=seed,
                collect_telemetry=False,
                loop_abort=loop_abort,
                pass_capacity=p1_cap,
                stats=stats,
                prefix_eligible_lens=[len(p) for p in p1_prompts],
                rng_doc_indices=think_doc_indices,
            )

            # Release Pass 1 resources and clear MLX cache once before Pass 2.
            mx.clear_cache()

            final_items: list[GenerationItem | None] = [None] * n_docs
            p2_doc_indices: list[int] = []
            p2_prompts: list[list[int]] = []
            p2_prefix_lens: list[int] = []
            p2_schemas: list[str | dict | None] = []
            p2_budgets: list[int] = []
            reasoning_by_doc: dict[int, tuple[list[int], str, int, int]] = {}

            think_result_by_doc = dict(zip(think_doc_indices, p1_items))
            for idx in range(n_docs):
                if not think_enabled[idx]:
                    p2_doc_indices.append(idx)
                    p2_prompts.append(encoded_prompts[idx])
                    p2_prefix_lens.append(len(encoded_prompts[idx]))
                    p2_schemas.append(resolved_schemas[idx])
                    p2_budgets.append(max_tok)
                    continue
                t_item = think_result_by_doc[idx]
                t_ids = list(t_item.token_ids)
                t_text = tok.decode(t_ids, skip_special_tokens=True)
                gen_close = (
                    len(think_close_ids) if t_item.finish_reason == "think_close" else 0
                )
                ins_close = (
                    len(think_close_ids) if t_item.finish_reason == "length" else 0
                )
                if t_item.finish_reason not in ("think_close", "length"):
                    # Ordinary EOS, invalid_logits, or loop before close is terminal.
                    final_items[idx] = GenerationItem(
                        text="",
                        token_ids=[],
                        finish_reason=t_item.finish_reason,
                        telemetry=[] if collect_telemetry else None,
                        message={
                            "reasoning_content": t_text,
                            "content": None,
                            "tool_calls": [],
                        },
                        prompt_tokens=len(encoded_prompts[idx]),
                        completion_tokens=len(t_ids),
                        reasoning=t_text,
                        thinking_tokens=len(t_ids),
                        answer_tokens=0,
                        protocol_tokens=0,
                    )
                    continue
                if ans_budget_for_thinking == 0:
                    final_items[idx] = GenerationItem(
                        text="",
                        token_ids=[],
                        finish_reason="length",
                        telemetry=[] if collect_telemetry else None,
                        message={
                            "reasoning_content": t_text,
                            "content": None,
                            "tool_calls": [],
                        },
                        prompt_tokens=len(encoded_prompts[idx]),
                        completion_tokens=len(t_ids) + gen_close,
                        reasoning=t_text,
                        thinking_tokens=len(t_ids),
                        answer_tokens=0,
                        protocol_tokens=ins_close,
                    )
                    continue
                p2_prompt = encoded_prompts[idx] + t_ids + list(think_close_ids)
                if len(p2_prompt) + ans_budget_for_thinking > cap_limit:
                    raise ValueError(
                        f"Prompt {idx} pass-2 length + answer budget exceeds capacity ({cap_limit})"
                    )
                reasoning_by_doc[idx] = (t_ids, t_text, gen_close, ins_close)
                p2_doc_indices.append(idx)
                p2_prompts.append(p2_prompt)
                p2_prefix_lens.append(len(encoded_prompts[idx]))
                p2_schemas.append(resolved_schemas[idx])
                p2_budgets.append(ans_budget_for_thinking)

            if p2_doc_indices:
                has_p2_schema = any(s is not None for s in p2_schemas)
                p2_grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                }
                if max_whitespace_run is not None:
                    p2_grammar_kw["max_whitespace_run"] = int(max_whitespace_run)
                p2_grammar = (
                    PerDocGrammarHelper.from_schemas(
                        tok,
                        p2_schemas,
                        self.engine.new_to_old,
                        **p2_grammar_kw,
                    )
                    if has_p2_schema
                    else None
                )
                p2_stops = [
                    (
                        frozenset((p2_grammar.helper_for_doc(j).eos_token_id,))  # type: ignore[union-attr]
                        if (
                            p2_grammar is not None
                            and p2_grammar.helper_for_doc(j) is not None
                        )
                        else self.engine.stop_ids
                    )
                    for j in range(len(p2_doc_indices))
                ]
                p2_cap = max(
                    max(len(p) + b for p, b in zip(p2_prompts, p2_budgets)),
                    1,
                )
                p2_items = self._run_pass(
                    p2_prompts,
                    p2_budgets,
                    phase="answer",
                    per_doc_grammar=p2_grammar,
                    stop_ids_per_doc=p2_stops,
                    think_close_id=None,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    seed=seed,
                    collect_telemetry=collect_telemetry,
                    loop_abort=loop_abort,
                    pass_capacity=p2_cap,
                    stats=stats,
                    prefix_eligible_lens=p2_prefix_lens,
                    rng_doc_indices=p2_doc_indices,
                )
                for p2_pos, (orig_idx, ans_item) in enumerate(
                    zip(p2_doc_indices, p2_items)
                ):
                    ans_item.prompt_tokens = len(encoded_prompts[orig_idx])
                    ans_item.answer_tokens = len(ans_item.token_ids)
                    if orig_idx in reasoning_by_doc:
                        r_ids, r_text, gen_close, ins_close = reasoning_by_doc[orig_idx]
                        ans_item.reasoning = r_text
                        ans_item.thinking_tokens = len(r_ids)
                        ans_item.protocol_tokens = ins_close
                        ans_item.completion_tokens = (
                            len(r_ids) + gen_close + len(ans_item.token_ids)
                        )
                        ans_item.message = {
                            "reasoning_content": r_text,
                            "content": ans_item.text or None,
                            "tool_calls": [],
                        }
                    else:
                        ans_item.thinking_tokens = 0
                        ans_item.protocol_tokens = 0
                        ans_item.completion_tokens = len(ans_item.token_ids)
                    doc_helper = (
                        p2_grammar.helper_for_doc(p2_pos)
                        if p2_grammar is not None
                        else None
                    )
                    _populate_json_validity(
                        ans_item,
                        json_schema=p2_schemas[p2_pos],
                        grammar_helper=doc_helper,
                    )
                    final_items[orig_idx] = ans_item

            out_items = [item for item in final_items if item is not None]
            stats["decode_sec"] = round(time.perf_counter() - t_pass0, 6)
            stats["docs"] = n_docs
            stats["prompt_tokens"] = sum(it.prompt_tokens for it in out_items)
            stats["completion_tokens"] = sum(it.completion_tokens for it in out_items)
            stats["thinking_tokens"] = sum(it.thinking_tokens for it in out_items)
            stats["answer_tokens"] = sum(it.answer_tokens for it in out_items)
            stats["protocol_tokens"] = sum(it.protocol_tokens for it in out_items)
            stats["valid_json_count"] = sum(1 for it in out_items if it.valid_json)
            stats["valid_schema_count"] = sum(1 for it in out_items if it.valid_schema)
            stats["ple_cache"] = self.ple_cache_stats()
            if self.prefix_tree is not None:
                stats["prefix_tree"] = self.prefix_tree.stats()
            if self.prefix_disk_store is not None:
                stats["prefix_disk"] = self.prefix_disk_store.stats()
            return GenerationBatchResult(
                items=out_items,
                stats=stats,
            )


__all__ = [
    "FastQwen4RollingEngine",
    "GenerationBatchResult",
    "Qwen4B1State",
    "continue_b1_state",
]
