"""Hard-RAM-bounded `PrefixTree` (`256`-token KV + hybrid GDN state caching) and block-32 `INT8` GDN state codec."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import struct
import threading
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
_MIB = 1 << 20
_GIB = 1 << 30
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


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
    ) -> None:
        if int(chunk_tokens) <= 0:
            raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
        if int(byte_budget) < 0:
            raise ValueError(f"byte_budget must be non-negative, got {byte_budget}")
        if int(rolling_window) <= 0:
            raise ValueError(f"rolling_window must be positive, got {rolling_window}")
        if int(max_header_entries) < 0:
            raise ValueError(f"max_header_entries must be non-negative, got {max_header_entries}")
        if int(max_header_bytes) < 0:
            raise ValueError(f"max_header_bytes must be non-negative, got {max_header_bytes}")
        self.chunk_tokens = int(chunk_tokens)
        self.byte_budget = int(byte_budget)
        self.rolling_window = int(rolling_window)
        self.min_hit_rate = float(min_hit_rate)
        self.circuit_breaker_min_lookups = max(1, int(circuit_breaker_min_lookups))
        self.admission_min_hits = max(1, int(admission_min_hits))
        self.admission_window = max(1, int(admission_window))
        self.max_header_entries = int(max_header_entries)
        self.max_header_bytes = int(max_header_bytes)
        self.min_header_tokens = max(1, int(min_header_tokens))

        self._lock = threading.RLock()
        self._nodes: dict[str, _PrefixNode] = {}
        self._clock: int = 0
        self._bytes_held: int = 0
        self._recent_outcomes: deque[bool] = deque(maxlen=self.rolling_window)
        self._seen_first_chunks: OrderedDict[str, int] = OrderedDict()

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

    @property
    def bytes_held(self) -> int:
        with self._lock:
            return self._bytes_held

    @property
    def node_count(self) -> int:
        with self._lock:
            return len(self._nodes)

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

    def admit_prefix(
        self,
        tokens: Sequence[int],
        *,
        profile: str = "auto",
        sightings: int = 1,
        admission_min_hits: int | None = None,
    ) -> bool:
        """Gate prefix snapshot writes on repeated chunk sightings to block cold-cache thrash."""
        prof_norm = str(profile).strip().lower()
        if prof_norm in ("off", "never", "disabled", "none"):
            return False
        if not self.should_write_snapshots(profile):
            return False
        ct = self.chunk_tokens
        if ct <= 0 or len(tokens) < ct:
            return False
        key = chain_key("", tokens[:ct])
        eff_min = self.admission_min_hits if admission_min_hits is None else max(1, int(admission_min_hits))
        step = max(1, int(sightings))
        with self._lock:
            if key in self._nodes:
                return True
            cnt = self._seen_first_chunks.get(key, 0) + step
            self._seen_first_chunks[key] = cnt
            self._seen_first_chunks.move_to_end(key)
            while len(self._seen_first_chunks) > self.admission_window:
                self._seen_first_chunks.popitem(last=False)
            return cnt >= eff_min

    def has_snapshot(self, key: str) -> bool:
        with self._lock:
            node = self._nodes.get(key)
            return node is not None and node.snapshot is not None

    def match(
        self,
        tokens: Sequence[int],
        *,
        limit: int | None = None,
        needs_snapshot: bool = True,
    ) -> PrefixMatch:
        with self._lock:
            eff_limit = len(tokens) if limit is None else min(int(limit), len(tokens))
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

    def record(
        self,
        match: PrefixMatch,
        *,
        restored: bool,
        count_for_circuit_breaker: bool = True,
    ) -> None:
        with self._lock:
            if match.keys:
                self._clock += 1
                for k in match.keys:
                    node = self._nodes.get(k)
                    if node is not None:
                        node.last_used = self._clock
            if restored:
                self.hits += 1
                self.reused_tokens += match.reused_tokens
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(True)
            elif match.is_empty:
                self.misses += 1
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(False)

    def insert(
        self,
        *,
        parent: str | None,
        tokens: Sequence[int],
        depth: int,
        chunk: Any | Callable[[], Any],
        byte_size: int | None = None,
    ) -> str | None:
        with self._lock:
            if depth <= 0 or len(tokens) != self.chunk_tokens:
                return None
            if parent is None:
                if depth != 1:
                    return None
            else:
                pnode = self._nodes.get(parent)
                if pnode is None or pnode.depth != depth - 1:
                    return None

            tok_tup = tuple(int(t) for t in tokens)
            key = chain_key(parent if parent is not None else ROOT_KEY, tok_tup)
            existing = self._nodes.get(key)
            if existing is not None:
                if existing.tokens != tok_tup:
                    return None
                self._clock += 1
                existing.last_used = self._clock
                return key

            if callable(chunk):
                if byte_size is None:
                    raise ValueError("byte_size is required when `chunk` is a lazy factory callable.")
                size = int(byte_size)
                if size < 0:
                    raise ValueError(f"byte_size must be non-negative, got {size}")
                if not self._make_room(size, self._ancestors(parent)):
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
                if not self._make_room(size, self._ancestors(parent)):
                    return None

            self._clock += 1
            self._nodes[key] = _PrefixNode(
                depth=depth,
                parent=parent,
                tokens=tok_tup,
                chunk=payload,
                chunk_bytes=size,
                last_used=self._clock,
            )
            self._bytes_held += size
            if parent is not None:
                self._nodes[parent].children += 1
            return key

    def rollback_keys(self, keys: Sequence[str]) -> int:
        """Remove newly inserted leaf keys in reverse order (aborting if a key gained children)."""
        removed = 0
        with self._lock:
            for key in reversed(keys):
                node = self._nodes.get(key)
                if node is None or node.children > 0:
                    continue
                self._nodes.pop(key)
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

            protected = self._ancestors(key) | self._ancestors(keeping_chain_to)
            if not self._make_room(size, protected):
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
            freed = self._bytes_held
            self.evicted_nodes += len(self._nodes)
            self._nodes.clear()
            self._bytes_held = 0
            self._recent_outcomes.clear()
            self._seen_first_chunks.clear()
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
            return {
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
                "seen_first_chunks": len(self._seen_first_chunks),
                "admission_min_hits": self.admission_min_hits,
            }

    def summary(self) -> str:
        st = self.stats()
        reqs = int(st["hits"]) + int(st["misses"])
        return (
            f"{st['node_count']} node(s), {st['snapshot_count']} snapshot(s), "
            f"{float(st['bytes_held']) / _MIB:.1f} of {float(st['byte_budget']) / _MIB:.1f} MiB, "
            f"{st['hits']}/{reqs} hit ({float(st['hit_rate']) * 100.0:.0f}%), "
            f"{st['reused_tokens']} token(s) reused, "
            f"{st['matched_but_replayed_tokens']} replayed, {st['evicted_nodes']} evicted"
        )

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
        protected_bytes = sum(self._nodes[k].total_bytes for k in protected if k in self._nodes)
        if protected_bytes + needed_bytes > self.byte_budget:
            return False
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
            victim = self._nodes.pop(victim_key)
            if victim.parent is not None and victim.parent in self._nodes:
                self._nodes[victim.parent].children -= 1
            self._bytes_held -= victim.total_bytes
            self.evicted_nodes += 1
        return self._bytes_held + needed_bytes <= self.byte_budget


__all__ = [
    "DEFAULT_ADMISSION_MIN_HITS",
    "DEFAULT_ADMISSION_WINDOW",
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS",
    "DEFAULT_MIN_HIT_RATE",
    "DEFAULT_ROLLING_WINDOW",
    "ROOT_KEY",
    "PrefixMatch",
    "PrefixTree",
    "chain_key",
    "dequantize_gdn_state_block32",
    "payload_nbytes",
    "quantize_gdn_state_block32",
    "recommended_prefix_budget_bytes",
    "snapshot_boundaries",
]
