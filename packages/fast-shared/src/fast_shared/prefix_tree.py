"""Hard-RAM-bounded `PrefixTree` (`256`-token KV + hybrid GDN state caching), optional L2 `PrefixDiskStore`, and block-32 `INT8` GDN codec."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import math
import struct
import threading
import time
from typing import Any, Callable, Sequence

ROOT_KEY: str = "root"
DEFAULT_CHUNK_TOKENS: int = 256
DEFAULT_MAX_HEADER_ENTRIES: int = 4
DEFAULT_MAX_HEADER_BYTES: int = 8 * 1024 * 1024
DEFAULT_MIN_HEADER_TOKENS: int = 8
DEFAULT_ROLLING_WINDOW: int = 32
DEFAULT_MIN_HIT_RATE: float = 0.15
DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS: int = 16
DEFAULT_ADMISSION_MIN_HITS: int = 1
DEFAULT_ADMISSION_WINDOW: int = 4096
DEFAULT_MAX_PINNED_RATIO: float = 0.50
HARD_MAX_PINNED_RATIO: float = 0.50
CACHE_CONTROL_TTL_SECONDS: dict[str, float] = {
    "5m": 300.0,
    "1h": 3600.0,
}
_MIB = 1 << 20
_GIB = 1 << 30
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class CacheControlDirective:
    """Validated Anthropic `cache_control` directive (`ephemeral`, TTL `5m` or `1h`)."""

    type: str = "ephemeral"
    ttl: str = "5m"
    ttl_seconds: float = 300.0


@dataclass(frozen=True)
class PinOutcome:
    """Structured outcome returned by `PrefixTree.pin_key` / `PrefixTree.pin_tokens`."""

    admitted: bool
    key: str | None
    pinned_bytes_held: int
    pin_byte_budget: int
    demoted_keys: tuple[str, ...] = ()
    reason: str = "ok"


@dataclass
class _PinEntry:
    key: str
    first_chunk_key: str
    pinned_clock: int
    expires_at_mono: float
    ttl_seconds: float
    anonymous_pinned: bool = True
    session_slots: set[tuple[str, str]] = field(default_factory=set)


def parse_cache_control(raw: Any) -> CacheControlDirective | None:
    """Strictly validate an Anthropic `cache_control` mapping; fail-closed with `ValueError`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"cache_control must be a mapping, got {type(raw).__name__}")
    allowed = {"type", "ttl"}
    extra = set(raw.keys()) - allowed
    if extra:
        raise ValueError(f"Unsupported cache_control field(s): {', '.join(sorted(map(str, extra)))}")
    ctype = raw.get("type")
    if ctype != "ephemeral":
        raise ValueError(f"cache_control.type must be 'ephemeral', got {ctype!r}")
    raw_ttl = raw.get("ttl", "5m")
    if raw_ttl is None:
        ttl = "5m"
    elif isinstance(raw_ttl, str) and raw_ttl in CACHE_CONTROL_TTL_SECONDS:
        ttl = raw_ttl
    else:
        raise ValueError(
            f"cache_control.ttl must be one of {sorted(CACHE_CONTROL_TTL_SECONDS)}, got {raw_ttl!r}"
        )
    return CacheControlDirective(
        type="ephemeral",
        ttl=ttl,
        ttl_seconds=CACHE_CONTROL_TTL_SECONDS[ttl],
    )


def validate_max_pinned_ratio(ratio: float) -> float:
    """Enforce SALT bounded pinning ratio in `[0.0, 0.50]` (arXiv:2612.11196v1)."""
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ValueError(f"max_pinned_ratio must be a float in [0.0, 0.50], got {ratio!r}")
    val = float(ratio)
    if not math.isfinite(val) or val < 0.0 or val > HARD_MAX_PINNED_RATIO:
        raise ValueError(
            f"max_pinned_ratio must satisfy 0.0 <= ratio <= {HARD_MAX_PINNED_RATIO:.2f} "
            f"(SALT overload guard), got {ratio!r}"
        )
    return val


def recommended_prefix_budget_bytes(host_ram_bytes: int) -> int:
    """Return conservative hard RAM budget for hybrid KV+GDN prefix caching (`128 MiB` on `<=24 GiB`, `512 MiB` on `>=48 GiB`)."""
    ram = int(host_ram_bytes)
    if ram <= 0:
        return 128 * _MIB
    if ram <= 24 * _GIB:
        return 128 * _MIB
    if ram <= 36 * _GIB:
        return 256 * _MIB
    return 512 * _MIB


def quantize_gdn_state_block32(state_f32: Any) -> tuple[Any, Any]:
    """Compress `[B, Hv, Dv, Dk]` `FP32` GatedDeltaNet state `3.76x` into block-32 symmetric `INT8` + `BF16` scales."""
    import mlx.core as mx

    st = state_f32.astype(mx.float32)
    b_sz, hv, dv, dk = (int(x) for x in st.shape)
    if dk >= 32 and dk % 32 == 0:
        blocks = st.reshape(b_sz, hv, dv, dk // 32, 32)
        amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
        scales = mx.maximum(amax / 127.0, 1e-8)
        q = mx.clip(mx.round(blocks / scales), -127.0, 127.0).astype(mx.int8).reshape(b_sz, hv, dv, dk)
        return q, mx.squeeze(scales, axis=-1).astype(mx.bfloat16)
    amax = mx.max(mx.abs(st), axis=(-2, -1), keepdims=True)
    scales = mx.maximum(amax / 127.0, 1e-8)
    q = mx.clip(mx.round(st / scales), -127.0, 127.0).astype(mx.int8)
    return q, scales.astype(mx.bfloat16)


def dequantize_gdn_state_block32(q_i8: Any, scales: Any, *, out_dtype: Any = None) -> Any:
    """Restore `[B, Hv, Dv, Dk]` GatedDeltaNet state from block-32 `INT8` + `BF16` scales."""
    import mlx.core as mx

    target_dt = mx.float32 if out_dtype is None else out_dtype
    b_sz, hv, dv, dk = (int(x) for x in q_i8.shape)
    if scales.ndim == 4 and int(scales.shape[-1]) == dk // 32 and dk >= 32 and dk % 32 == 0:
        qf = q_i8.reshape(b_sz, hv, dv, dk // 32, 32).astype(mx.float32)
        sf = scales.astype(mx.float32)[..., None]
        return (qf * sf).reshape(b_sz, hv, dv, dk).astype(target_dt)
    return (q_i8.astype(mx.float32) * scales.astype(mx.float32)).astype(target_dt)


def _is_dtype_metadata(obj: Any) -> bool:
    """Return True for MLX/NumPy dtype descriptor objects stored alongside quantized tensors."""
    cls = type(obj)
    return cls.__name__.lower().endswith("dtype") and str(getattr(cls, "__module__", "")).startswith(("mlx", "numpy"))


def payload_nbytes(obj: Any) -> int:
    """Recursively measure exact payload bytes for bytes-like objects, array-likes (`.nbytes`), or nested containers."""
    if obj is None or _is_dtype_metadata(obj):
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return int(obj.nbytes)
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(obj, (tuple, list)):
        return sum(payload_nbytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(payload_nbytes(val) for val in obj.values())
    raise TypeError(
        f"Cannot determine exact byte size for prefix cache payload of type {type(obj).__name__}; "
        "pass explicit `byte_size` or store bytes/array-like containers."
    )


def chain_key(parent_key: str, tokens: Sequence[int]) -> str:
    """Compute chained SHA-256 hex digest extending `parent_key` with one chunk of `int32` token IDs."""
    h = hashlib.sha256()
    h.update(parent_key.encode("utf-8"))
    ints = [int(t) for t in tokens]
    if any(t < _INT32_MIN or t > _INT32_MAX for t in ints):
        raise ValueError("Token IDs must fit in signed int32 range for PrefixTree hashing.")
    h.update(struct.pack(f"<{len(ints)}i", *ints))
    return h.hexdigest()


def snapshot_boundaries(
    start: int,
    total_tokens: int,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    snapshot_stride: int = 1,
    include_deepest: bool = True,
) -> list[int]:
    """Return sorted absolute token positions in `(start, total_tokens]` where hybrid GDN snapshots should be taken."""
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if snapshot_stride <= 0:
        raise ValueError(f"snapshot_stride must be positive, got {snapshot_stride}")
    if total_tokens <= start or total_tokens < chunk_tokens:
        return []
    first_depth = (max(0, start) // chunk_tokens) + 1
    last_depth = total_tokens // chunk_tokens
    if first_depth > last_depth:
        return []
    out = [d * chunk_tokens for d in range(first_depth, last_depth + 1) if d % snapshot_stride == 0]
    deepest = last_depth * chunk_tokens
    if include_deepest and deepest > start and (not out or out[-1] != deepest):
        out.append(deepest)
    return out


@dataclass(frozen=True)
class PrefixMatch:
    """Result of walking a token sequence down a `PrefixTree` without mutating LRU counters."""

    keys: tuple[str, ...] = ()
    chunks: tuple[Any, ...] = ()
    snapshot: Any = None
    reused_tokens: int = 0
    replayed_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return self.reused_tokens == 0


@dataclass
class _PrefixNode:
    depth: int
    parent: str | None
    tokens: tuple[int, ...]
    chunk: Any
    chunk_bytes: int
    snapshot: Any = None
    snapshot_bytes: int = 0
    children: int = 0
    last_used: int = 0
    first_chunk_key: str = ""
    spilled_descendant: bool = False
    snapshot_on_disk: bool = False
    sessions: set[str] | None = None
    reclaimable: bool = False

    @property
    def total_bytes(self) -> int:
        return self.chunk_bytes + self.snapshot_bytes


class PrefixTree:
    """Chained SHA-256 `256`-token prefix tree holding KV chunks + hybrid recurrent/conv state snapshots."""

    def __init__(
        self,
        *,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        byte_budget: int = 256 * _MIB,
        rolling_window: int = DEFAULT_ROLLING_WINDOW,
        min_hit_rate: float = DEFAULT_MIN_HIT_RATE,
        circuit_breaker_min_lookups: int = DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS,
        admission_min_hits: int = DEFAULT_ADMISSION_MIN_HITS,
        admission_window: int = DEFAULT_ADMISSION_WINDOW,
        max_header_entries: int = DEFAULT_MAX_HEADER_ENTRIES,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        min_header_tokens: int = DEFAULT_MIN_HEADER_TOKENS,
        disk_store: Any | None = None,
        max_pinned_ratio: float = DEFAULT_MAX_PINNED_RATIO,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        if int(chunk_tokens) <= 0:
            raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
        if int(byte_budget) < 0:
            raise ValueError(f"byte_budget must be non-negative, got {byte_budget}")
        if int(rolling_window) <= 0:
            raise ValueError(f"rolling_window must be positive, got {rolling_window}")
        if int(admission_min_hits) < 1:
            raise ValueError(f"admission_min_hits must be >= 1, got {admission_min_hits}")
        if int(admission_window) < 1:
            raise ValueError(f"admission_window must be >= 1, got {admission_window}")
        if int(max_header_entries) < 0:
            raise ValueError(f"max_header_entries must be non-negative, got {max_header_entries}")
        if int(max_header_bytes) < 0:
            raise ValueError(f"max_header_bytes must be non-negative, got {max_header_bytes}")
        self.chunk_tokens = int(chunk_tokens)
        self.byte_budget = int(byte_budget)
        self.rolling_window = int(rolling_window)
        self.min_hit_rate = float(min_hit_rate)
        self.circuit_breaker_min_lookups = max(1, int(circuit_breaker_min_lookups))
        self.admission_min_hits = int(admission_min_hits)
        self.admission_window = int(admission_window)
        self.max_header_entries = int(max_header_entries)
        self.max_header_bytes = int(max_header_bytes)
        self.min_header_tokens = max(1, int(min_header_tokens))
        self.disk_store: Any | None = disk_store
        self.max_pinned_ratio: float = validate_max_pinned_ratio(max_pinned_ratio)
        self._now_fn: Callable[[], float] = now_fn if now_fn is not None else time.monotonic

        self._lock = threading.RLock()
        self._nodes: dict[str, _PrefixNode] = {}
        self._clock: int = 0
        self._bytes_held: int = 0
        self._recent_outcomes: deque[bool] = deque(maxlen=self.rolling_window)
        self._seen_first_chunks: OrderedDict[str, int] = OrderedDict()
        self._last_admitted_disk_key: str | None = None
        # Optional session-completion tracking (zero allocation when session_id=None).
        self._session_nodes: dict[str, set[str]] = {}
        self._reclaimable_nodes: set[str] = set()

        # SALT-bounded `cache_control` breakpoint pins (arXiv:2612.11196v1 + plain LRU arXiv:2609.28870v3).
        self._pinned_entries: dict[str, _PinEntry] = {}
        self._session_pin_keys: dict[tuple[str, str], str] = {}
        self.pin_admissions: int = 0
        self.pin_rejections: int = 0
        self.pin_demotions: int = 0
        self.pin_expirations: int = 0
        self.pin_supersessions: int = 0

        # Bounded <=4-entry, <chunk_tokens (<256-tok), <8 MiB LRU header cache (fs-xzgh).
        self._headers: OrderedDict[str, tuple[int, Any, int]] = OrderedDict()
        self._header_bytes_held: int = 0
        self.header_hits: int = 0
        self.header_misses: int = 0
        self.header_evictions: int = 0

        self.hits: int = 0
        self.misses: int = 0
        self.reused_tokens: int = 0
        self.matched_but_replayed_tokens: int = 0
        self.evicted_nodes: int = 0
        self.demoted_snapshots: int = 0
        self.reclaimed_nodes: int = 0

    @property
    def bytes_held(self) -> int:
        with self._lock:
            return self._bytes_held

    @property
    def node_count(self) -> int:
        with self._lock:
            return len(self._nodes)

    @property
    def disk_snapshot_codec(self) -> str | None:
        """Return configured `snapshot_codec` of the attached `PrefixDiskStore`, if any."""
        ds = self.disk_store
        return getattr(ds, "snapshot_codec", None) if ds is not None else None

    @property
    def snapshot_count(self) -> int:
        with self._lock:
            return sum(1 for n in self._nodes.values() if n.snapshot is not None)

    @property
    def rolling_hit_rate(self) -> float:
        with self._lock:
            if not self._recent_outcomes:
                return 0.0
            return sum(1 for ok in self._recent_outcomes if ok) / len(self._recent_outcomes)

    @property
    def circuit_breaker_open(self) -> bool:
        with self._lock:
            if len(self._recent_outcomes) < self.circuit_breaker_min_lookups:
                return False
            hits_w = sum(1 for ok in self._recent_outcomes if ok)
            return (hits_w / len(self._recent_outcomes)) < self.min_hit_rate

    def should_write_snapshots(self, profile: str = "auto") -> bool:
        if self.byte_budget <= 0:
            return False
        if str(profile).strip().lower() == "interactive":
            return True
        return not self.circuit_breaker_open

    def reset_circuit_breaker(self) -> None:
        with self._lock:
            self._recent_outcomes.clear()

    def pin_session(self, tokens_or_key: Sequence[int] | str, *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a session prefix for 1st-turn L2 disk persistence."""
        ds = self.disk_store
        if ds is None:
            return False
        if isinstance(tokens_or_key, str):
            fkey = tokens_or_key
        else:
            if len(tokens_or_key) < self.chunk_tokens:
                return False
            fkey = chain_key(ROOT_KEY, tokens_or_key[: self.chunk_tokens])
        ds.pin_session(fkey, pinned=pinned)
        return True

    @property
    def pin_byte_budget(self) -> int:
        return int(self.byte_budget * self.max_pinned_ratio)

    def _sync_disk_unpin_unlocked(self, first_chunk_key: str) -> None:
        if self.disk_store is None or not first_chunk_key:
            return
        still_pinned = any(e.first_chunk_key == first_chunk_key for e in self._pinned_entries.values())
        if not still_pinned:
            self.pin_session(first_chunk_key, pinned=False)

    def _remove_pin_entry_unlocked(self, key: str) -> _PinEntry | None:
        entry = self._pinned_entries.pop(key, None)
        if entry is not None and entry.session_slots:
            for slot_ref in entry.session_slots:
                if self._session_pin_keys.get(slot_ref) == key:
                    self._session_pin_keys.pop(slot_ref, None)
        return entry

    def _prune_expired_pins_unlocked(self) -> list[str]:
        if not self._pinned_entries:
            return []
        now = float(self._now_fn())
        removed: list[str] = []
        ds = self.disk_store
        for k, entry in list(self._pinned_entries.items()):
            expired = now >= entry.expires_at_mono
            missing_ram = k not in self._nodes
            if expired or missing_ram:
                self._remove_pin_entry_unlocked(k)
                removed.append(k)
                if expired:
                    self.pin_expirations += 1
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                elif ds is None or not ds.contains(k):
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
        return removed

    def _closure_for_keys_unlocked(self, keys: Sequence[str]) -> set[str]:
        closure: set[str] = set()
        for k in keys:
            if k in self._nodes:
                closure.update(self._ancestors(k))
        return closure

    def _closure_bytes_unlocked(self, closure: set[str]) -> int:
        return sum(self._nodes[k].total_bytes for k in closure if k in self._nodes)

    def _active_pinned_closure_unlocked(self) -> set[str]:
        if not self._pinned_entries:
            return set()
        self._prune_expired_pins_unlocked()
        if not self._pinned_entries:
            return set()
        return self._closure_for_keys_unlocked(list(self._pinned_entries.keys()))

    @property
    def pinned_keys(self) -> tuple[str, ...]:
        with self._lock:
            self._prune_expired_pins_unlocked()
            return tuple(self._pinned_entries.keys())

    @property
    def pinned_bytes_held(self) -> int:
        with self._lock:
            closure = self._active_pinned_closure_unlocked()
            return self._closure_bytes_unlocked(closure)

    def _lru_demotion_order_unlocked(self, *, exclude: set[str] = frozenset()) -> list[str]:
        """Order pinned keys from least-recently-used to most-recently-used (plain LRU)."""
        candidates = [
            (self._nodes[k].last_used, entry.pinned_clock, k)
            for k, entry in self._pinned_entries.items()
            if k in self._nodes and k not in exclude
        ]
        candidates.sort()
        return [k for _, _, k in candidates]

    def pin_key(
        self,
        key: str,
        *,
        cache_control: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> PinOutcome:
        """Pin an existing prefix node (and its ancestor chain) against LRU eviction up to `max_pinned_ratio`.

        Fails closed on malformed `cache_control` or if the single chain exceeds `pin_byte_budget`.
        When `session_id` is provided, tracks the active breakpoint key per `(session_id, pin_slot)`
        and atomically supersedes any stale prior pin owned exclusively by that same session slot
        BEFORE checking `pin_byte_budget`, without ever unpinning keys still held by another session
        or anonymous pin (refcount-safe for shared multi-session system ancestors).
        When combined pins still exceed `pin_byte_budget`, demotes the oldest LRU pins first
        (leaving demoted nodes in RAM as ordinary LRU-evictable entries).
        """
        directive = parse_cache_control(cache_control) if cache_control is not None else CacheControlDirective()
        assert directive is not None
        eff_ttl = directive.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if not math.isfinite(eff_ttl) or eff_ttl <= 0.0:
            raise ValueError(f"ttl_seconds must be positive and finite, got {ttl_seconds!r}")

        eff_sid = (str(session_id).strip() or None) if session_id is not None else None
        eff_slot = (str(pin_slot).strip() or "default") if pin_slot is not None else "default"
        slot_ref: tuple[str, str] | None = (eff_sid, eff_slot) if eff_sid is not None else None

        with self._lock:
            self._prune_expired_pins_unlocked()
            budget = self.pin_byte_budget
            node = self._nodes.get(key)
            if node is None:
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    reason="missing_key",
                )

            chain = self._ancestors(key)
            chain_bytes = self._closure_bytes_unlocked(chain)
            if budget <= 0 or chain_bytes > budget:
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    reason="exceeds_pin_byte_budget",
                )

            now = float(self._now_fn())
            self._clock += 1
            node.last_used = self._clock
            fkey = node.first_chunk_key or key

            superseded_disk_fkey: str | None = None
            old_key: str | None = None
            old_entry_removed: _PinEntry | None = None
            old_entry_shared: _PinEntry | None = None
            if slot_ref is not None:
                old_key = self._session_pin_keys.get(slot_ref)
                if old_key is not None and old_key != key:
                    self._session_pin_keys.pop(slot_ref, None)
                    old_entry = self._pinned_entries.get(old_key)
                    if old_entry is not None:
                        old_entry.session_slots.discard(slot_ref)
                        if not old_entry.anonymous_pinned and not old_entry.session_slots:
                            old_entry_removed = self._pinned_entries.pop(old_key, None)
                            self.pin_supersessions += 1
                            superseded_disk_fkey = old_entry.first_chunk_key
                        else:
                            old_entry_shared = old_entry

            if key in self._pinned_entries:
                existing = self._pinned_entries[key]
                if slot_ref is None:
                    other_held = bool(existing.session_slots)
                    existing.anonymous_pinned = True
                else:
                    other_held = existing.anonymous_pinned or any(s != slot_ref for s in existing.session_slots)
                    existing.session_slots.add(slot_ref)
                    self._session_pin_keys[slot_ref] = key
                existing.pinned_clock = self._clock
                new_exp = now + eff_ttl
                existing.expires_at_mono = max(existing.expires_at_mono, new_exp) if other_held else new_exp
                existing.ttl_seconds = max(existing.ttl_seconds, eff_ttl) if other_held else eff_ttl
                if superseded_disk_fkey:
                    self._sync_disk_unpin_unlocked(superseded_disk_fkey)
                cur_bytes = self._closure_bytes_unlocked(self._active_pinned_closure_unlocked())
                return PinOutcome(
                    admitted=True,
                    key=key,
                    pinned_bytes_held=cur_bytes,
                    pin_byte_budget=budget,
                    reason="refreshed",
                )

            demoted: list[str] = []
            projected_keys = list(self._pinned_entries.keys()) + [key]
            projected_bytes = self._closure_bytes_unlocked(self._closure_for_keys_unlocked(projected_keys))
            if projected_bytes > budget:
                for vic_key in self._lru_demotion_order_unlocked():
                    if projected_bytes <= budget:
                        break
                    vic_entry = self._remove_pin_entry_unlocked(vic_key)
                    if vic_entry is not None:
                        demoted.append(vic_key)
                        self.pin_demotions += 1
                        self._sync_disk_unpin_unlocked(vic_entry.first_chunk_key)
                    projected_keys = list(self._pinned_entries.keys()) + [key]
                    projected_bytes = self._closure_bytes_unlocked(self._closure_for_keys_unlocked(projected_keys))

            if projected_bytes > budget:
                if slot_ref is not None and old_key is not None and old_key != key:
                    if old_entry_removed is not None:
                        old_entry_removed.session_slots.add(slot_ref)
                        self._pinned_entries[old_key] = old_entry_removed
                        self._session_pin_keys[slot_ref] = old_key
                        self.pin_supersessions = max(0, self.pin_supersessions - 1)
                    elif old_entry_shared is not None:
                        old_entry_shared.session_slots.add(slot_ref)
                        self._session_pin_keys[slot_ref] = old_key
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    demoted_keys=tuple(demoted),
                    reason="exceeds_pin_byte_budget",
                )

            self._pinned_entries[key] = _PinEntry(
                key=key,
                first_chunk_key=fkey,
                pinned_clock=self._clock,
                expires_at_mono=now + eff_ttl,
                ttl_seconds=eff_ttl,
                anonymous_pinned=(slot_ref is None),
                session_slots=({slot_ref} if slot_ref is not None else set()),
            )
            if slot_ref is not None:
                self._session_pin_keys[slot_ref] = key
            self.pin_admissions += 1
            if self.disk_store is not None:
                self.pin_session(fkey, pinned=True)
            if superseded_disk_fkey:
                self._sync_disk_unpin_unlocked(superseded_disk_fkey)

            return PinOutcome(
                admitted=True,
                key=key,
                pinned_bytes_held=projected_bytes,
                pin_byte_budget=budget,
                demoted_keys=tuple(demoted),
                reason="pinned",
            )

    def unpin_key(
        self,
        key: str,
        *,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> bool:
        """Explicitly unpin `key` (or detach a single `(session_id, pin_slot)` reference)."""
        with self._lock:
            if session_id is None:
                entry = self._remove_pin_entry_unlocked(key)
                if entry is None:
                    return False
                self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                return True
            eff_sid = str(session_id).strip()
            if not eff_sid:
                return False
            eff_slot = (str(pin_slot).strip() or "default") if pin_slot is not None else "default"
            slot_ref = (eff_sid, eff_slot)
            entry = self._pinned_entries.get(key)
            if entry is None or slot_ref not in entry.session_slots:
                return False
            entry.session_slots.discard(slot_ref)
            if self._session_pin_keys.get(slot_ref) == key:
                self._session_pin_keys.pop(slot_ref, None)
            if not entry.anonymous_pinned and not entry.session_slots:
                self._pinned_entries.pop(key, None)
                self._sync_disk_unpin_unlocked(entry.first_chunk_key)
            return True

    def pin_tokens(
        self,
        tokens: Sequence[int],
        *,
        breakpoint_tokens: int | None = None,
        cache_control: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> PinOutcome:
        """Resolve deepest cached chunk `<= breakpoint_tokens` and pin it under `cache_control`."""
        directive = parse_cache_control(cache_control)
        if cache_control is not None and directive is None:
            raise ValueError("cache_control must be a valid ephemeral directive")
        eff_dir = directive if directive is not None else CacheControlDirective()

        with self._lock:
            self._prune_expired_pins_unlocked()
            ct = self.chunk_tokens
            eff_len = len(tokens) if breakpoint_tokens is None else min(len(tokens), int(breakpoint_tokens))
            max_chunks = eff_len // ct
            if max_chunks <= 0:
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=None,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=self.pin_byte_budget,
                    reason="below_chunk_tokens",
                )
            cur_key = ROOT_KEY
            deepest_key: str | None = None
            for depth in range(max_chunks):
                chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                cur_key = chain_key(cur_key, chunk_tup)
                node = self._nodes.get(cur_key)
                if node is None or node.tokens != chunk_tup:
                    break
                deepest_key = cur_key

            if deepest_key is None:
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=None,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=self.pin_byte_budget,
                    reason="prefix_not_cached",
                )
            return self.pin_key(
                deepest_key,
                ttl_seconds=eff_dir.ttl_seconds,
                session_id=session_id,
                pin_slot=pin_slot,
            )

    def pin_stats(self) -> dict[str, int | float]:
        with self._lock:
            closure = self._active_pinned_closure_unlocked()
            p_bytes = self._closure_bytes_unlocked(closure)
            return {
                "pinned_keys_count": len(self._pinned_entries),
                "pinned_nodes_count": len(closure),
                "pinned_bytes_held": p_bytes,
                "pin_byte_budget": self.pin_byte_budget,
                "max_pinned_ratio": self.max_pinned_ratio,
                "pin_admissions": self.pin_admissions,
                "pin_rejections": self.pin_rejections,
                "pin_demotions": self.pin_demotions,
                "pin_expirations": self.pin_expirations,
                "pin_supersessions": self.pin_supersessions,
                "session_pin_slots_count": len(self._session_pin_keys),
            }

    def admit_prefix(
        self,
        tokens: Sequence[int],
        *,
        profile: str = "auto",
        sightings: int = 1,
        admission_min_hits: int | None = None,
    ) -> bool:
        """Gate prefix snapshot writes on repeated chunk sightings to block cold-cache thrash.

        When ``profile == "interactive"`` and ``byte_budget > 0``, returns ``True`` immediately
        (bypassing ``admission_min_hits`` and ``circuit_breaker_open`` while still calling
        ``disk_store.observe(...)`` when a disk store is attached and ``len(tokens) >= self.chunk_tokens``).
        Callers should still check ``len(tokens) >= self.chunk_tokens`` before calling ``insert()``.
        """
        prof_norm = str(profile).strip().lower()
        if prof_norm in ("off", "never", "disabled", "none"):
            return False
        if not self.should_write_snapshots(profile):
            return False
        ct = self.chunk_tokens
        step = max(1, int(sightings))
        if prof_norm == "interactive":
            if self.disk_store is not None and ct > 0 and len(tokens) >= ct:
                key = chain_key(ROOT_KEY, tokens[:ct])
                with self._lock:
                    ds = self.disk_store
                    if ds is not None:
                        ds.observe(key, count=step)
                        self._last_admitted_disk_key = key
            return True
        if ct <= 0 or len(tokens) < ct:
            return False
        key = chain_key(ROOT_KEY, tokens[:ct])
        eff_min = self.admission_min_hits if admission_min_hits is None else max(1, int(admission_min_hits))
        with self._lock:
            ds = self.disk_store
            if ds is not None:
                ds.observe(key, count=step)
                self._last_admitted_disk_key = key
            if key in self._nodes:
                return True
            cnt = self._seen_first_chunks.get(key, 0) + step
            self._seen_first_chunks[key] = cnt
            self._seen_first_chunks.move_to_end(key)
            while len(self._seen_first_chunks) > self.admission_window:
                self._seen_first_chunks.popitem(last=False)
            return cnt >= eff_min

    def _tag_node_and_ancestors_unlocked(self, key: str, session_id: str) -> None:
        sid = str(session_id)
        cur: str | None = key
        ds = self.disk_store
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                if ds is not None:
                    seg_metas = ds.collect_chain_keys(cur)
                    if seg_metas:
                        for sm in seg_metas:
                            ds.tag_session(sm.chain_key, sid)
                    else:
                        ds.tag_session(cur, sid)
                break
            if node.sessions is None:
                break
            if sid in node.sessions and not node.reclaimable:
                break
            node.sessions.add(sid)
            self._session_nodes.setdefault(sid, set()).add(cur)
            if node.reclaimable:
                node.reclaimable = False
                self._reclaimable_nodes.discard(cur)
            if node.snapshot_on_disk and ds is not None:
                ds.tag_session(cur, sid)
            cur = node.parent

    def _untag_node_unlocked(self, key: str, node: _PrefixNode) -> None:
        if node.reclaimable:
            node.reclaimable = False
            self._reclaimable_nodes.discard(key)
        if node.sessions is not None:
            for sid in node.sessions:
                sset = self._session_nodes.get(sid)
                if sset is not None:
                    sset.discard(key)
                    if not sset:
                        self._session_nodes.pop(sid, None)
            node.sessions = None

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        """Mark single-session nodes/entries owned solely by `session_id` immediately reclaimable without disturbing shared prefixes."""
        if not session_id:
            return 0
        sid = str(session_id)
        with self._lock:
            keys = self._session_nodes.pop(sid, None)
            marked = 0
            if keys:
                for k in list(keys):
                    node = self._nodes.get(k)
                    if node is None or node.sessions is None:
                        continue
                    node.sessions.discard(sid)
                    if not node.sessions:
                        node.reclaimable = True
                        self._reclaimable_nodes.add(k)
                        marked += 1
            reclaimed_ram = 0
            if evict and self._reclaimable_nodes:
                pinned_closure = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                changed = True
                while changed and self._reclaimable_nodes:
                    changed = False
                    for k in list(self._reclaimable_nodes):
                        if k in pinned_closure:
                            continue
                        node = self._nodes.get(k)
                        if node is None:
                            self._reclaimable_nodes.discard(k)
                            continue
                        if node.children == 0 and node.reclaimable:
                            self._nodes.pop(k)
                            self._reclaimable_nodes.discard(k)
                            if node.parent is not None and node.parent in self._nodes:
                                self._nodes[node.parent].children = max(0, self._nodes[node.parent].children - 1)
                            self._bytes_held = max(0, self._bytes_held - node.total_bytes)
                            self.evicted_nodes += 1
                            self.reclaimed_nodes += 1
                            reclaimed_ram += 1
                            changed = True
            ds = self.disk_store
            disk_count = int(ds.release_session(sid, evict=evict)) if ds is not None else 0
            return (reclaimed_ram if evict else marked) + disk_count

    def _demote_snapshot_unlocked(
        self,
        node_key: str,
        *,
        snapshot: Any = None,
        byte_size: int | None = None,
        session_tokens: int | None = None,
        pin_session: bool = False,
    ) -> bool:
        ds = self.disk_store
        if ds is None:
            return False
        node = self._nodes.get(node_key)
        if node is None:
            return False

        if snapshot is None:
            if node.snapshot is None:
                return bool(node.snapshot_on_disk and ds.peek_snapshot(node_key) is not None)
            snap_obj = node.snapshot
            snap_sz = node.snapshot_bytes
            clear_ram = True
        else:
            actual = payload_nbytes(snapshot)
            snap_sz = actual if byte_size is None else int(byte_size)
            if snap_sz < 0:
                raise ValueError(f"byte_size must be non-negative, got {snap_sz}")
            if snap_sz != actual:
                raise ValueError(f"Snapshot byte_size mismatch: declared {snap_sz}, actual {actual}")
            snap_obj = snapshot
            clear_ram = node.snapshot is not None

        wrote = ds.put_snapshot(
            chain_key=node_key,
            first_chunk_key=node.first_chunk_key or node_key,
            depth=node.depth,
            chunk_tokens=self.chunk_tokens,
            tokens=node.tokens,
            snapshot=snap_obj,
            payload_bytes=snap_sz,
            total_tokens=session_tokens,
            pin_session=pin_session,
            sessions=node.sessions,
        )
        if not wrote:
            return False
        if clear_ram:
            self._bytes_held = max(0, self._bytes_held - node.snapshot_bytes)
            node.snapshot = None
            node.snapshot_bytes = 0
        node.snapshot_on_disk = True
        self.demoted_snapshots += 1
        return True

    def demote_snapshot_to_disk(
        self,
        node_key: str,
        *,
        snapshot: Any = None,
        byte_size: int | None = None,
        session_tokens: int | None = None,
        pin_session: bool = False,
    ) -> bool:
        """Write ONLY `node_key`'s recurrent snapshot section to `PrefixDiskStore` and clear in-RAM `node.snapshot`, keeping KV `node.chunk` hot in RAM."""
        with self._lock:
            return self._demote_snapshot_unlocked(
                node_key,
                snapshot=snapshot,
                byte_size=byte_size,
                session_tokens=session_tokens,
                pin_session=pin_session,
            )

    def _ram_or_disk_chain_intact_unlocked(self, key: str) -> bool:
        cur: str | None = key
        seen: set[str] = set()
        ds = self.disk_store
        while cur is not None:
            if cur in seen:
                return False
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is not None:
                if node.parent is None:
                    return node.depth == 1
                cur = node.parent
                continue
            if ds is None:
                return False
            return bool(ds.is_chain_intact(cur))
        return False

    def has_snapshot(self, key: str) -> bool:
        with self._lock:
            node = self._nodes.get(key)
            if node is not None and node.snapshot is not None:
                return True
            ds = self.disk_store
            if ds is None:
                return False
            if node is not None and ds.has_snapshot(key):
                return self._ram_or_disk_chain_intact_unlocked(key)
            meta = ds.peek(key)
            if meta is not None and (meta.has_snapshot or ds.peek_snapshot(key) is not None):
                return bool(ds.is_chain_intact(key))
            return False

    def _assemble_chain_from_ram_or_disk(
        self,
        tip_key: str,
        cand_tokens: list[tuple[int, ...]],
        cand_keys: list[str],
        *,
        needs_snapshot: bool,
        restore_deepest_snapshot_from_disk: bool = True,
    ) -> tuple[tuple[str, ...], tuple[Any, ...], Any] | None:
        """Assemble full root-to-`tip_key` `(keys, chunks, snapshot)` across RAM + disk; fail-closed on any corruption."""
        ds = self.disk_store
        assert ds is not None
        # Walk RAM nodes backward from tip_key
        ram_nodes: list[_PrefixNode] = []
        cur: str | None = tip_key
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                return None
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                break
            d_idx = node.depth - 1
            if d_idx < 0 or d_idx >= len(cand_tokens) or node.tokens != cand_tokens[d_idx]:
                return None
            ram_nodes.append(node)
            cur = node.parent

        ram_nodes.reverse()
        if ram_nodes:
            # Verify endpoint snapshot availability (in-RAM OR O(1) single-snapshot SSD reload)
            tip_node = ram_nodes[-1]
            load_snap_from_disk = False
            if needs_snapshot and tip_node.snapshot is None:
                if not restore_deepest_snapshot_from_disk or not ds.has_snapshot(tip_key):
                    return None
                load_snap_from_disk = True
            disk_tail_key = cur  # None if RAM reaches root, else disk parent key
            if disk_tail_key is None:
                if ram_nodes[0].depth != 1:
                    return None
                all_chunks = tuple(n.chunk for n in ram_nodes)
                depth = tip_node.depth
            else:
                seg_metas = ds.collect_chain_keys(disk_tail_key)
                if not seg_metas or seg_metas[-1].end_depth != ram_nodes[0].depth - 1:
                    return None
                disk_chunks: list[Any] = []
                for sm in seg_metas:
                    seg = ds.get(sm.chain_key, load_snapshot=False)
                    if seg is None:
                        return None
                    expected_toks = tuple(cand_tokens[sm.start_depth - 1 : sm.end_depth])
                    if seg.tokens != expected_toks:
                        return None
                    disk_chunks.extend(seg.chunks)
                all_chunks = tuple(disk_chunks) + tuple(n.chunk for n in ram_nodes)
                depth = tip_node.depth
                if len(all_chunks) != depth:
                    return None
            if needs_snapshot:
                if load_snap_from_disk:
                    snap_val = ds.get_snapshot(
                        tip_key,
                        expected_depth=depth,
                        expected_tokens=cand_tokens[depth - 1],
                    )
                    if snap_val is None:
                        tip_node.snapshot_on_disk = False
                        return None
                else:
                    snap_val = tip_node.snapshot
            else:
                snap_val = None
            return (tuple(cand_keys[:depth]), all_chunks, snap_val)

        # Entire chain lives on disk ending at tip_key
        seg_metas = ds.collect_chain_keys(tip_key)
        if not seg_metas:
            return None
        term_meta = seg_metas[-1]
        snap_in_sidecar = False
        if needs_snapshot and not term_meta.has_snapshot:
            if not restore_deepest_snapshot_from_disk or ds.peek_snapshot(tip_key) is None:
                return None
            snap_in_sidecar = True
        disk_chunks = []
        snap_val = None
        for i, sm in enumerate(seg_metas):
            is_last = i == len(seg_metas) - 1
            seg = ds.get(sm.chain_key, load_snapshot=(needs_snapshot and is_last and not snap_in_sidecar))
            if seg is None:
                return None
            expected_toks = tuple(cand_tokens[sm.start_depth - 1 : sm.end_depth])
            if seg.tokens != expected_toks:
                return None
            disk_chunks.extend(seg.chunks)
            if is_last and not snap_in_sidecar:
                snap_val = seg.snapshot if needs_snapshot else None
        depth = term_meta.end_depth
        if len(disk_chunks) != depth:
            return None
        if needs_snapshot and snap_in_sidecar:
            snap_val = ds.get_snapshot(
                tip_key,
                expected_depth=depth,
                expected_tokens=cand_tokens[depth - 1],
            )
            if snap_val is None:
                return None
        return (tuple(cand_keys[:depth]), tuple(disk_chunks), snap_val)

    def match(
        self,
        tokens: Sequence[int],
        *,
        limit: int | None = None,
        needs_snapshot: bool = True,
        restore_deepest_snapshot_from_disk: bool = True,
    ) -> PrefixMatch:
        with self._lock:
            eff_limit = len(tokens) if limit is None else min(int(limit), len(tokens))
            ds = self.disk_store
            if ds is None:
                # Zero-overhead original RAM-only fast path.
                if not self._nodes or eff_limit < self.chunk_tokens:
                    return PrefixMatch()

                key = ROOT_KEY
                path: list[str] = []
                snapshot_depth = 0
                ct = self.chunk_tokens
                max_chunks = eff_limit // ct
                for depth in range(max_chunks):
                    chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                    key = chain_key(key, chunk_tup)
                    node = self._nodes.get(key)
                    if node is None or node.tokens != chunk_tup:
                        break
                    path.append(key)
                    if node.snapshot is not None:
                        snapshot_depth = len(path)

                usable_depth = snapshot_depth if needs_snapshot else len(path)
                if usable_depth == 0:
                    return PrefixMatch(replayed_tokens=len(path) * ct)

                usable_keys = tuple(path[:usable_depth])
                usable_chunks = tuple(self._nodes[k].chunk for k in usable_keys)
                snap = self._nodes[usable_keys[-1]].snapshot if needs_snapshot else None
                return PrefixMatch(
                    keys=usable_keys,
                    chunks=usable_chunks,
                    snapshot=snap,
                    reused_tokens=usable_depth * ct,
                    replayed_tokens=(len(path) - usable_depth) * ct,
                )

            # L1 RAM + L2 F_NOCACHE Disk lookup path (with O(1) single-snapshot reload).
            ct = self.chunk_tokens
            if eff_limit < ct or (not self._nodes and ds.entry_count == 0):
                return PrefixMatch()

            max_chunks = eff_limit // ct
            cand_tokens: list[tuple[int, ...]] = []
            cand_keys: list[str] = []
            key = ROOT_KEY
            for depth in range(max_chunks):
                chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                key = chain_key(key, chunk_tup)
                cand_tokens.append(chunk_tup)
                cand_keys.append(key)

            # Track deepest intact prefix (even without snapshot) for accurate replayed_tokens.
            deepest_any_depth = 0
            for idx in range(max_chunks - 1, -1, -1):
                k = cand_keys[idx]
                d = idx + 1
                n = self._nodes.get(k)
                if n is not None and n.depth == d and n.tokens == cand_tokens[idx]:
                    if deepest_any_depth == 0:
                        deepest_any_depth = d
                    can_use_snap = (
                        (not needs_snapshot)
                        or (n.snapshot is not None)
                        or (restore_deepest_snapshot_from_disk and ds.has_snapshot(k))
                    )
                    if can_use_snap:
                        assembled = self._assemble_chain_from_ram_or_disk(
                            k,
                            cand_tokens,
                            cand_keys,
                            needs_snapshot=needs_snapshot,
                            restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
                        )
                        if assembled is not None:
                            u_keys, u_chunks, u_snap = assembled
                            return PrefixMatch(
                                keys=u_keys,
                                chunks=u_chunks,
                                snapshot=u_snap,
                                reused_tokens=d * ct,
                                replayed_tokens=max(0, deepest_any_depth - d) * ct,
                            )
                meta = ds.peek(k)
                if meta is not None and meta.end_depth == d:
                    if deepest_any_depth == 0 and ds.is_chain_intact(k):
                        deepest_any_depth = d
                    disk_snap_ok = meta.has_snapshot or (
                        restore_deepest_snapshot_from_disk and ds.peek_snapshot(k) is not None
                    )
                    if (not needs_snapshot) or disk_snap_ok:
                        assembled = self._assemble_chain_from_ram_or_disk(
                            k,
                            cand_tokens,
                            cand_keys,
                            needs_snapshot=needs_snapshot,
                            restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
                        )
                        if assembled is not None:
                            u_keys, u_chunks, u_snap = assembled
                            return PrefixMatch(
                                keys=u_keys,
                                chunks=u_chunks,
                                snapshot=u_snap,
                                reused_tokens=d * ct,
                                replayed_tokens=max(0, deepest_any_depth - d) * ct,
                            )

            return PrefixMatch(replayed_tokens=deepest_any_depth * ct)

    def record(
        self,
        match: PrefixMatch,
        *,
        restored: bool,
        count_for_circuit_breaker: bool = True,
        session_id: str | None = None,
    ) -> None:
        with self._lock:
            if match.keys:
                self._clock += 1
                for k in match.keys:
                    node = self._nodes.get(k)
                    if node is not None:
                        node.last_used = self._clock
                        if session_id is None and node.reclaimable:
                            self._untag_node_unlocked(k, node)
                if session_id is not None:
                    self._tag_node_and_ancestors_unlocked(match.keys[-1], session_id)
                    ds = self.disk_store
                    if ds is not None:
                        for k in match.keys:
                            ds.tag_session(k, session_id)
            if restored:
                self.hits += 1
                self.reused_tokens += match.reused_tokens
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(True)
                ds = self.disk_store
                if ds is not None and match.keys:
                    ds.observe(match.keys[0], count=1)
            elif match.is_empty:
                self.misses += 1
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(False)

    def _collect_ram_segment_unlocked(self, tip_key: str) -> tuple[list[tuple[str, _PrefixNode]], str] | None:
        """Collect contiguous RAM nodes ending at `tip_key` back to `ROOT_KEY` or a disk-resident parent."""
        seg: list[tuple[str, _PrefixNode]] = []
        cur: str | None = tip_key
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                return None
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                break
            seg.append((cur, node))
            cur = node.parent
        if not seg:
            return None
        seg.reverse()
        parent_disk_key = ROOT_KEY if cur is None else cur
        if parent_disk_key == ROOT_KEY:
            if seg[0][1].depth != 1:
                return None
        else:
            ds = self.disk_store
            if ds is None:
                return None
            pmeta = ds.peek(parent_disk_key)
            if pmeta is None or pmeta.end_depth != seg[0][1].depth - 1 or not ds.is_chain_intact(parent_disk_key):
                return None
        return seg, parent_disk_key

    def _spill_segment_unlocked(
        self,
        tip_key: str,
        *,
        evict_from_ram: bool = False,
        override_snapshot: Any = None,
        override_snapshot_bytes: int = 0,
        require_snapshot_if_tree_has_snapshots: bool = True,
    ) -> bool:
        """Spill the contiguous RAM chain ending at `tip_key` to `disk_store`; optionally evict spilled nodes from RAM."""
        ds = self.disk_store
        if ds is None:
            return False

        # If tip has no snapshot (and no override), walk up to deepest snapshotted RAM ancestor when appropriate.
        target_key = tip_key
        tip_node = self._nodes.get(target_key)
        if tip_node is None:
            return False
        tip_has_disk_snap = bool(tip_node.snapshot_on_disk and ds.peek_snapshot(target_key) is not None)
        if (
            override_snapshot is None
            and tip_node.snapshot is None
            and not tip_has_disk_snap
            and require_snapshot_if_tree_has_snapshots
        ):
            # Check if any RAM ancestor has a snapshot (in RAM or demoted to SSD); if so spill at that ancestor instead.
            cur_k: str | None = tip_node.parent
            found_snap_k: str | None = None
            seen_w: set[str] = set()
            while cur_k is not None and cur_k not in seen_w:
                seen_w.add(cur_k)
                anc = self._nodes.get(cur_k)
                if anc is None:
                    break
                if anc.snapshot is not None or (anc.snapshot_on_disk and ds.peek_snapshot(cur_k) is not None):
                    found_snap_k = cur_k
                    break
                cur_k = anc.parent
            if found_snap_k is not None:
                target_key = found_snap_k
                tip_node = self._nodes[target_key]
            elif any(n.snapshot is not None or n.snapshot_on_disk for n in self._nodes.values()):
                return False

        if tip_node.spilled_descendant and not evict_from_ram:
            return False

        collected = self._collect_ram_segment_unlocked(target_key)
        if collected is None:
            return False
        seg, parent_disk_key = collected
        if evict_from_ram:
            # Guarantee no sibling branch in RAM would be orphaned by evicting seg[:-1] or seg[-1].
            for _, nd in seg[:-1]:
                if nd.children > 1:
                    return False
            if seg[-1][1].children > 1:
                return False

        start_depth = seg[0][1].depth
        end_depth = seg[-1][1].depth
        fkey = seg[-1][1].first_chunk_key or seg[0][0]
        snap_obj = override_snapshot if override_snapshot is not None else seg[-1][1].snapshot
        snap_sz = override_snapshot_bytes if override_snapshot is not None else seg[-1][1].snapshot_bytes
        p_bytes = sum(nd.chunk_bytes for _, nd in seg) + snap_sz

        if ds.contains(target_key):
            wrote = True
        else:
            wrote = ds.put(
                chain_key=target_key,
                parent_chain_key=parent_disk_key,
                first_chunk_key=fkey,
                start_depth=start_depth,
                end_depth=end_depth,
                chunk_tokens=self.chunk_tokens,
                tokens=[nd.tokens for _, nd in seg],
                chunks=[nd.chunk for _, nd in seg],
                snapshot=snap_obj,
                payload_bytes=p_bytes,
                sessions=seg[-1][1].sessions,
            )
        if not wrote:
            return False

        for _, nd in seg:
            nd.spilled_descendant = True

        if evict_from_ram:
            for k, nd in seg:
                self._untag_node_unlocked(k, nd)
                self._nodes.pop(k, None)
                self._bytes_held = max(0, self._bytes_held - nd.total_bytes)
                self.evicted_nodes += 1
        return True

    def flush_to_disk(self) -> int:
        """Spill all eligible unspilled RAM leaf chains to `disk_store` without evicting them from RAM."""
        with self._lock:
            if self.disk_store is None:
                return 0
            wrote = 0
            leaves = [k for k, n in self._nodes.items() if n.children == 0 and not n.spilled_descendant]
            for k in leaves:
                if self._spill_segment_unlocked(k, evict_from_ram=False):
                    wrote += 1
            return wrote

    def insert(
        self,
        *,
        parent: str | None,
        tokens: Sequence[int],
        depth: int,
        chunk: Any | Callable[[], Any],
        byte_size: int | None = None,
        session_id: str | None = None,
    ) -> str | None:
        with self._lock:
            if depth <= 0 or len(tokens) != self.chunk_tokens:
                return None

            tok_tup = tuple(int(t) for t in tokens)
            key = chain_key(parent if parent is not None else ROOT_KEY, tok_tup)

            first_chunk_key: str
            if parent is None:
                if depth != 1:
                    return None
                first_chunk_key = key
            else:
                pnode = self._nodes.get(parent)
                if pnode is not None:
                    if pnode.depth != depth - 1:
                        return None
                    first_chunk_key = pnode.first_chunk_key or parent
                elif self.disk_store is not None:
                    pmeta = self.disk_store.peek(parent)
                    if pmeta is None or pmeta.end_depth != depth - 1 or not self.disk_store.is_chain_intact(parent):
                        return None
                    first_chunk_key = pmeta.first_chunk_key
                else:
                    return None

            ds = self.disk_store
            if ds is not None and depth == 1:
                if self._last_admitted_disk_key == key:
                    self._last_admitted_disk_key = None
                else:
                    ds.observe(key, count=1)

            existing = self._nodes.get(key)
            if existing is not None:
                if existing.tokens != tok_tup:
                    return None
                self._clock += 1
                existing.last_used = self._clock
                if session_id is not None:
                    self._tag_node_and_ancestors_unlocked(key, session_id)
                elif existing.sessions is not None:
                    self._untag_node_unlocked(key, existing)
                return key

            def _ensure_room(req_bytes: int) -> bool:
                if self._make_room(req_bytes, self._ancestors(parent)):
                    return True
                if ds is not None and parent is not None and parent in self._nodes:
                    # Over-RAM-budget single chain: spill RAM ancestor segment to disk and evict from RAM.
                    if self._spill_segment_unlocked(parent, evict_from_ram=True):
                        return self._make_room(req_bytes, self._ancestors(parent))
                return False

            if callable(chunk):
                if byte_size is None:
                    raise ValueError("byte_size is required when `chunk` is a lazy factory callable.")
                size = int(byte_size)
                if size < 0:
                    raise ValueError(f"byte_size must be non-negative, got {size}")
                if not _ensure_room(size):
                    return None
                payload = chunk()
                actual = payload_nbytes(payload)
                if actual != size:
                    raise ValueError(f"Chunk byte_size mismatch: declared {size}, actual {actual}")
            else:
                payload = chunk
                actual = payload_nbytes(payload)
                size = actual if byte_size is None else int(byte_size)
                if size < 0:
                    raise ValueError(f"byte_size must be non-negative, got {size}")
                if size != actual:
                    raise ValueError(f"Chunk byte_size mismatch: declared {size}, actual {actual}")
                if not _ensure_room(size):
                    return None

            self._clock += 1
            node_sessions = {str(session_id)} if session_id is not None else None
            self._nodes[key] = _PrefixNode(
                depth=depth,
                parent=parent,
                tokens=tok_tup,
                chunk=payload,
                chunk_bytes=size,
                last_used=self._clock,
                first_chunk_key=first_chunk_key,
                sessions=node_sessions,
            )
            self._bytes_held += size
            if parent is not None and parent in self._nodes:
                self._nodes[parent].children += 1
            if session_id is not None:
                sid = str(session_id)
                self._session_nodes.setdefault(sid, set()).add(key)
                if parent is not None:
                    self._tag_node_and_ancestors_unlocked(parent, sid)
            return key

    def rollback_keys(self, keys: Sequence[str]) -> int:
        """Remove newly inserted leaf keys in reverse order (aborting if a key gained children)."""
        removed = 0
        with self._lock:
            for key in reversed(keys):
                node = self._nodes.get(key)
                if node is None or node.children > 0:
                    continue
                self._untag_node_unlocked(key, node)
                self._nodes.pop(key)
                entry = self._remove_pin_entry_unlocked(key)
                if entry is not None:
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                self._bytes_held = max(0, self._bytes_held - node.total_bytes)
                if node.parent is not None and node.parent in self._nodes:
                    self._nodes[node.parent].children = max(0, self._nodes[node.parent].children - 1)
                removed += 1
        return removed

    def attach_snapshot(
        self,
        key: str,
        snapshot: Any,
        *,
        keeping_chain_to: str | None = None,
        byte_size: int | None = None,
        rollback_keys_on_fail: Sequence[str] = (),
        session_id: str | None = None,
    ) -> bool:
        with self._lock:
            node = self._nodes.get(key)
            if node is None or node.snapshot is not None:
                return False
            actual = payload_nbytes(snapshot)
            size = actual if byte_size is None else int(byte_size)
            if size < 0:
                raise ValueError(f"byte_size must be non-negative, got {size}")
            if size != actual:
                raise ValueError(f"Snapshot byte_size mismatch: declared {size}, actual {actual}")

            # Ensure attaching `size` bytes to a pinned node never breaches `max_pinned_ratio`.
            if self._pinned_entries:
                closure = self._active_pinned_closure_unlocked()
                if key in closure:
                    budget = self.pin_byte_budget
                    while self._closure_bytes_unlocked(closure) + size > budget and self._pinned_entries:
                        lru_order = self._lru_demotion_order_unlocked()
                        other_lru = [pk for pk in lru_order if key not in self._ancestors(pk)]
                        covering_lru = [pk for pk in lru_order if key in self._ancestors(pk)]
                        vic_key = other_lru[0] if other_lru else covering_lru[0]
                        vic_entry = self._remove_pin_entry_unlocked(vic_key)
                        if vic_entry is not None:
                            self.pin_demotions += 1
                            self._sync_disk_unpin_unlocked(vic_entry.first_chunk_key)
                        closure = self._active_pinned_closure_unlocked()
                        if key not in closure:
                            break

            if session_id is not None:
                self._tag_node_and_ancestors_unlocked(key, session_id)

            protected = self._ancestors(key) | self._ancestors(keeping_chain_to)
            has_room = self._make_room(size, protected)
            ds = self.disk_store
            if not has_room and ds is not None:
                # 1. Try spilling ancestor chain in RAM (freeing RAM while keeping `key` alive).
                if node.parent is not None and node.parent in self._nodes:
                    if self._spill_segment_unlocked(node.parent, evict_from_ram=True):
                        protected = self._ancestors(key) | self._ancestors(keeping_chain_to)
                        has_room = self._make_room(size, protected)
                # 2. If `key` + `snapshot` still exceeds RAM budget, spill `[... -> key]` directly to disk and evict.
                if not has_room:
                    if self._spill_segment_unlocked(
                        key,
                        evict_from_ram=True,
                        override_snapshot=snapshot,
                        override_snapshot_bytes=size,
                        require_snapshot_if_tree_has_snapshots=False,
                    ):
                        return True

            if not has_room:
                if rollback_keys_on_fail:
                    self.rollback_keys(rollback_keys_on_fail)
                return False
            self._clock += 1
            node.snapshot = snapshot
            node.snapshot_bytes = size
            node.last_used = self._clock
            self._bytes_held += size
            return True

    def clear(self) -> int:
        with self._lock:
            for entry in list(self._pinned_entries.values()):
                if self.disk_store is not None and entry.first_chunk_key:
                    self.pin_session(entry.first_chunk_key, pinned=False)
            self._pinned_entries.clear()
            self._session_pin_keys.clear()
            freed = self._bytes_held
            self.evicted_nodes += len(self._nodes)
            self._nodes.clear()
            self._session_nodes.clear()
            self._reclaimable_nodes.clear()
            self._bytes_held = 0
            self._recent_outcomes.clear()
            self._seen_first_chunks.clear()
            self._last_admitted_disk_key = None
            freed += self._header_bytes_held
            self._headers.clear()
            self._header_bytes_held = 0
            return freed

    shed = clear

    def match_header(self, token_ids: Sequence[int]) -> Any | None:
        """Look up an exact `<chunk_tokens` (`8 <= L < 256`) shared header payload in the LRU header cache."""
        n_tok = len(token_ids)
        if (
            self.max_header_entries <= 0
            or self.max_header_bytes <= 0
            or n_tok < self.min_header_tokens
            or n_tok >= self.chunk_tokens
        ):
            return None
        key = chain_key(ROOT_KEY, token_ids)
        with self._lock:
            entry = self._headers.get(key)
            if entry is None:
                self.header_misses += 1
                return None
            self._headers.move_to_end(key)
            self.header_hits += 1
            self.hits += 1
            self.reused_tokens += int(entry[0])
            return entry[1]

    @staticmethod
    def _header_payload_nbytes(obj: Any) -> int:
        if obj is None or isinstance(obj, (int, float, bool, str)) or _is_dtype_metadata(obj):
            return 0
        if isinstance(obj, (bytes, bytearray)):
            return len(obj)
        if isinstance(obj, memoryview):
            return int(obj.nbytes)
        nb = getattr(obj, "nbytes", None)
        if isinstance(nb, int):
            return nb
        if isinstance(obj, (tuple, list)):
            return sum(PrefixTree._header_payload_nbytes(item) for item in obj)
        if isinstance(obj, dict):
            return sum(PrefixTree._header_payload_nbytes(val) for val in obj.values())
        return payload_nbytes(obj)

    def put_header(
        self,
        token_ids: Sequence[int],
        payload: Any,
        *,
        nbytes: int | None = None,
    ) -> bool:
        """Store an exact `<chunk_tokens` (`8 <= L < 256`) shared header payload under `<=4` entries & `<8 MiB`."""
        n_tok = len(token_ids)
        if (
            self.max_header_entries <= 0
            or self.max_header_bytes <= 0
            or n_tok < self.min_header_tokens
            or n_tok >= self.chunk_tokens
        ):
            return False
        size = self._header_payload_nbytes(payload) if nbytes is None else max(0, int(nbytes))
        if size > self.max_header_bytes:
            return False
        key = chain_key(ROOT_KEY, token_ids)
        with self._lock:
            old = self._headers.pop(key, None)
            if old is not None:
                self._header_bytes_held -= int(old[2])
            while self._headers and (
                len(self._headers) >= self.max_header_entries
                or (self._header_bytes_held + size) > self.max_header_bytes
            ):
                _, (_, _, vic_bytes) = self._headers.popitem(last=False)
                self._header_bytes_held -= int(vic_bytes)
                self.header_evictions += 1
            if (self._header_bytes_held + size) > self.max_header_bytes:
                return False
            self._headers[key] = (n_tok, payload, size)
            self._header_bytes_held += size
            return True

    def header_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "header_entries": len(self._headers),
                "max_header_entries": self.max_header_entries,
                "header_bytes_held": self._header_bytes_held,
                "max_header_bytes": self.max_header_bytes,
                "header_hits": self.header_hits,
                "header_misses": self.header_misses,
                "header_evictions": self.header_evictions,
            }

    def stats(self) -> dict[str, int | float | bool]:
        with self._lock:
            reqs = self.hits + self.misses
            hit_rate = (self.hits / reqs) if reqs > 0 else 0.0
            out: dict[str, int | float | bool] = {
                "chunk_tokens": self.chunk_tokens,
                "node_count": len(self._nodes),
                "snapshot_count": sum(1 for n in self._nodes.values() if n.snapshot is not None),
                "bytes_held": self._bytes_held,
                "byte_budget": self.byte_budget,
                "header_entries": len(self._headers),
                "header_bytes_held": self._header_bytes_held,
                "header_hits": self.header_hits,
                "header_misses": self.header_misses,
                "header_evictions": self.header_evictions,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "rolling_hit_rate": self.rolling_hit_rate,
                "circuit_breaker_open": self.circuit_breaker_open,
                "reused_tokens": self.reused_tokens,
                "matched_but_replayed_tokens": self.matched_but_replayed_tokens,
                "evicted_nodes": self.evicted_nodes,
                "demoted_snapshots": self.demoted_snapshots,
                "reclaimed_nodes": self.reclaimed_nodes,
                "reclaimable_nodes": len(self._reclaimable_nodes),
                "reclaimable_bytes": (
                    sum(self._nodes[k].total_bytes for k in self._reclaimable_nodes if k in self._nodes)
                    if self._reclaimable_nodes
                    else 0
                ),
                "seen_first_chunks": len(self._seen_first_chunks),
                "admission_min_hits": self.admission_min_hits,
            }
            out.update(self.pin_stats())
            ds = self.disk_store
            if ds is not None:
                dst = ds.stats()
                out.update(
                    {
                        "disk_entries": int(dst["disk_entries"]),
                        "disk_snapshot_entries": int(dst.get("disk_snapshot_entries", 0)),
                        "disk_bytes_held": int(dst["disk_bytes_held"]),
                        "disk_byte_budget": int(dst["disk_byte_budget"]),
                        "disk_hits": int(dst["disk_hits"]),
                        "disk_misses": int(dst["disk_misses"]),
                        "disk_evictions": int(dst["disk_evictions"]),
                        "disk_corruptions": int(dst["disk_corruptions"]),
                        "disk_writes": int(dst["disk_writes"]),
                        "disk_admission_rejects": int(dst["disk_admission_rejects"]),
                        "disk_reclaimable_entries": int(dst.get("disk_reclaimable_entries", 0)),
                        "disk_reclaimable_bytes": int(dst.get("disk_reclaimable_bytes", 0)),
                        "disk_session_reclaimed": int(dst.get("disk_session_reclaimed", 0)),
                        "written_bytes": int(dst["written_bytes"]),
                        "read_bytes": int(dst["read_bytes"]),
                        "statetier_encoded_tensors": int(dst.get("statetier_encoded_tensors", 0)),
                        "statetier_decoded_tensors": int(dst.get("statetier_decoded_tensors", 0)),
                        "statetier_raw_bytes": int(dst.get("statetier_raw_bytes", 0)),
                        "statetier_compressed_bytes": int(dst.get("statetier_compressed_bytes", 0)),
                        "statetier_bytes_saved": int(dst.get("statetier_bytes_saved", 0)),
                    }
                )
            return out

    def summary(self) -> str:
        st = self.stats()
        reqs = int(st["hits"]) + int(st["misses"])
        base = (
            f"{st['node_count']} node(s), {st['snapshot_count']} snapshot(s), "
            f"{float(st['bytes_held']) / _MIB:.1f} of {float(st['byte_budget']) / _MIB:.1f} MiB, "
            f"{st['hits']}/{reqs} hit ({float(st['hit_rate']) * 100.0:.0f}%), "
            f"{st['reused_tokens']} token(s) reused, "
            f"{st['matched_but_replayed_tokens']} replayed, {st['evicted_nodes']} evicted"
        )
        if "disk_entries" in st:
            base += (
                f"; disk {st['disk_entries']} entry(s), "
                f"{float(st['disk_bytes_held']) / _MIB:.1f} MiB, "
                f"{st['disk_hits']} hit(s), {st['disk_evictions']} evicted"
            )
        return base

    def _ancestors(self, key: str | None) -> set[str]:
        out: set[str] = set()
        cur = key
        for _ in range(len(self._nodes) + 1):
            if cur is None:
                break
            node = self._nodes.get(cur)
            if node is None:
                break
            out.add(cur)
            cur = node.parent
        return out

    def _make_room(self, needed_bytes: int, protected: set[str]) -> bool:
        pinned_closure: set[str] = set()
        if self._pinned_entries:
            pinned_closure = self._active_pinned_closure_unlocked()
            if pinned_closure:
                protected = set(protected) | pinned_closure
        if self._bytes_held + needed_bytes <= self.byte_budget:
            return True

        ds = self.disk_store
        if ds is None:
            protected_bytes = sum(self._nodes[k].total_bytes for k in protected if k in self._nodes)
            if protected_bytes + needed_bytes > self.byte_budget:
                return False
        else:
            # Pinned nodes retain their RAM snapshots; non-pinned protected ancestors may demote snapshots.
            min_protected_bytes = sum(
                (self._nodes[k].total_bytes if k in pinned_closure else self._nodes[k].chunk_bytes)
                for k in protected
                if k in self._nodes
            )
            if min_protected_bytes + needed_bytes > self.byte_budget:
                return False

        # Priority 1 (Part C): Evict completed single-session reclaimable leaves first (never spill dead leaves to SSD).
        if self._reclaimable_nodes:
            for _ in range(len(self._nodes) + 1):
                if self._bytes_held + needed_bytes <= self.byte_budget:
                    return True
                rec_key: str | None = None
                rec_used = 0
                for k in self._reclaimable_nodes:
                    n = self._nodes.get(k)
                    if n is not None and n.children == 0 and k not in protected and n.reclaimable:
                        if rec_key is None or n.last_used < rec_used or (n.last_used == rec_used and k < rec_key):
                            rec_key = k
                            rec_used = n.last_used
                if rec_key is None:
                    break
                victim = self._nodes.pop(rec_key)
                self._untag_node_unlocked(rec_key, victim)
                if victim.parent is not None and victim.parent in self._nodes:
                    self._nodes[victim.parent].children -= 1
                self._bytes_held -= victim.total_bytes
                self.evicted_nodes += 1
                self.reclaimed_nodes += 1

        if self._bytes_held + needed_bytes <= self.byte_budget:
            return True

        # Priority 2 (Part A - HiState): Demote LRU non-pinned heavy RAM snapshots (`snapshot_bytes > chunk_bytes`
        # or non-leaf/protected nodes) to SSD before evicting live KV chunks, strictly when snapshot demotion alone
        # satisfies the RAM deficit (avoiding double-writes when whole small sessions must be evicted anyway).
        if ds is not None:
            deficit = (self._bytes_held + needed_bytes) - self.byte_budget
            snap_cands: list[tuple[int, str, int]] = []
            avail_snap_bytes = 0
            for k, n in self._nodes.items():
                if (
                    n.snapshot is not None
                    and not n.reclaimable
                    and k not in pinned_closure
                    and (n.snapshot_bytes > n.chunk_bytes or n.children > 0 or k in protected)
                ):
                    snap_cands.append((n.last_used, k, n.snapshot_bytes))
                    avail_snap_bytes += n.snapshot_bytes
            if avail_snap_bytes >= deficit:
                snap_cands.sort(key=lambda item: (item[0], item[1]))
                for _, sk, _ in snap_cands:
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True
                    self._demote_snapshot_unlocked(sk)
                if self._bytes_held + needed_bytes <= self.byte_budget:
                    return True

        protected_bytes = sum(self._nodes[k].total_bytes for k in protected if k in self._nodes)
        if protected_bytes + needed_bytes > self.byte_budget:
            return False

        # Priority 3: Standard LRU leaf eviction (with optional spill-before-evict to disk).
        for _ in range(len(self._nodes) + 1):
            if self._bytes_held + needed_bytes <= self.byte_budget:
                return True
            victim_key: str | None = None
            victim_used = 0
            for k, n in self._nodes.items():
                if n.children == 0 and k not in protected:
                    if victim_key is None or n.last_used < victim_used or (n.last_used == victim_used and k < victim_key):
                        victim_key = k
                        victim_used = n.last_used
            if victim_key is None:
                return False
            if ds is not None and not self._nodes[victim_key].spilled_descendant:
                self._spill_segment_unlocked(victim_key, evict_from_ram=False)
            victim = self._nodes.pop(victim_key)
            self._untag_node_unlocked(victim_key, victim)
            if victim.parent is not None and victim.parent in self._nodes:
                self._nodes[victim.parent].children -= 1
            self._bytes_held -= victim.total_bytes
            self.evicted_nodes += 1
        return self._bytes_held + needed_bytes <= self.byte_budget


__all__ = [
    "CACHE_CONTROL_TTL_SECONDS",
    "DEFAULT_ADMISSION_MIN_HITS",
    "DEFAULT_ADMISSION_WINDOW",
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS",
    "DEFAULT_MAX_PINNED_RATIO",
    "DEFAULT_MIN_HIT_RATE",
    "DEFAULT_ROLLING_WINDOW",
    "HARD_MAX_PINNED_RATIO",
    "ROOT_KEY",
    "CacheControlDirective",
    "PinOutcome",
    "PrefixMatch",
    "PrefixTree",
    "chain_key",
    "dequantize_gdn_state_block32",
    "parse_cache_control",
    "payload_nbytes",
    "quantize_gdn_state_block32",
    "recommended_prefix_budget_bytes",
    "snapshot_boundaries",
    "validate_max_pinned_ratio",
]
