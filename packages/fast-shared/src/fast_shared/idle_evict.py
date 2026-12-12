"""Subprocess-isolated idle-UMA auto-eviction and single-flight reload manager (`fs-sgzx` Part B).

Why subprocess isolation is mandatory on macOS Apple Silicon:
  Empirical 5-cycle verification on M4 Pro (macOS 26.6, MLX 0.32.4, Gemma-4 E2B 4-bit;
  `scratch/steal_competitors/p2_rolling_sse/receipt.json` & `subproc_idle_receipt.json`)
  proved that in-process ``engine.close() + clear_mlx_arena(0) + gc.collect()`` zeroes
  MLX's internal counters (``mlx_active_mb = 0.0``, ``mlx_cache_mb = 0.0``), yet macOS
  ``IOAccelerator`` / Metal heaps retain ``3.2-3.6 GiB`` in OS ``phys_footprint``
  (``< 16%`` recovery) and leak ``+386 MiB`` ``phys_footprint`` / ``+479 MiB`` RSS across
  5 reload cycles.

  Hosting the inference engine inside a killable worker subprocess controlled by a
  lightweight parent manager (``~45 MiB`` idle footprint, zero top-level MLX import)
  lets the XNU kernel destroy the entire Mach task and ``IOAccelerator`` Metal heap upon
  idle worker exit:
    - ``98.78%`` UMA recovery (``3,769.67 MiB`` active -> ``45.84 MiB`` idle)
    - ``0.09 MiB`` 5-cycle parent footprint drift (``17.81 MiB`` active drift)
    - ``1.6248 s`` P50 cold respawn + warmup
    - ``100%`` bit-exact greedy SHA-256 parity, ``0`` zombie workers, ``0.0 MiB`` swap delta

IPC framing:
  The worker entrypoint (``python -m fast_shared.idle_evict --factory <module:qualname>``)
  redirects normal ``sys.stdout`` to ``sys.stderr`` after capturing the original pipe and
  emits every JSON control/data frame prefixed with ``_IPC_MARKER``. Stray prints or
  library warnings from MLX/HuggingFace tokenizers can never corrupt IPC framing.
"""

from __future__ import annotations

import argparse
import atexit
import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Literal
import weakref

from fast_shared.bench import (
    get_unified_memory_footprint,
    read_process_rusage_v6,
)

LifecycleState = Literal["UNLOADED", "STARTING", "READY", "EVICTING", "CLOSED"]

_IPC_MARKER: str = "__FAST_IDLE_IPC__:"
_DEFAULT_IDLE_UNLOAD_SEC: float = 300.0
_DEFAULT_STARTUP_TIMEOUT_SEC: float = 120.0
_DEFAULT_SHUTDOWN_TIMEOUT_SEC: float = 5.0


class WorkerCrashError(RuntimeError):
    """Raised when the isolated engine worker subprocess terminates unexpectedly."""


class WorkerStartupError(RuntimeError):
    """Raised when the isolated engine worker subprocess fails to start or load its factory."""


class CapacityExhaustedError(RuntimeError):
    """Raised when spawning another model would exceed the configured UMA or model-slot ceiling."""

    def __init__(self, message: str, *, retry_after_sec: int = 5, status_code: int = 429) -> None:
        super().__init__(message)
        self.retry_after_sec: int = max(1, int(retry_after_sec))
        self.status_code: int = int(status_code)


@dataclass
class SubprocessGenerationItem:
    """``GenerationItem``-compatible result reconstructed across subprocess IPC."""

    text: str
    parsed: Any | None = None
    token_ids: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    valid_json: bool = False
    valid_schema: bool = True
    finish_reason: str = "stop"
    telemetry: list[dict[str, float]] | None = None
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    ttft_ms: float | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


@dataclass
class SubprocessGenerationBatchResult:
    """``GenerationBatchResult``-compatible container reconstructed across subprocess IPC."""

    items: list[SubprocessGenerationItem]
    stats: dict[str, Any] = field(default_factory=dict)


def _json_safe(obj: Any) -> Any:
    """Recursively coerce values (e.g. numpy scalars, Paths, tuples) into JSON-safe types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    item_fn = getattr(obj, "item", None)
    if callable(item_fn):
        try:
            return _json_safe(item_fn())
        except Exception:
            pass
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn):
        try:
            return _json_safe(tolist_fn())
        except Exception:
            pass
    return str(obj)


def _serialize_generation_item(item: Any) -> dict[str, Any]:
    from fast_shared.cache_usage import WRITE_FIELDS, cache_count

    raw_tids = getattr(item, "token_ids", None)
    token_ids = [int(t) for t in raw_tids] if raw_tids is not None else []
    payload: dict[str, Any] = {
        "text": str(getattr(item, "text", "") or ""),
        "parsed": _json_safe(getattr(item, "parsed", None)),
        "token_ids": token_ids,
        "prompt_tokens": int(getattr(item, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(item, "completion_tokens", len(token_ids)) or 0),
        "valid_json": bool(getattr(item, "valid_json", False)),
        "valid_schema": bool(getattr(item, "valid_schema", True)),
        "finish_reason": str(getattr(item, "finish_reason", "stop") or "stop"),
        "telemetry": _json_safe(getattr(item, "telemetry", None)),
        "reasoning": getattr(item, "reasoning", None),
        "tool_calls": _json_safe(getattr(item, "tool_calls", None)),
        "ttft_ms": getattr(item, "ttft_ms", None),
        "cache_read_input_tokens": cache_count(item),
        "cache_creation_input_tokens": cache_count(item, WRITE_FIELDS),
    }
    return payload


def _serialize_batch_result(res: Any) -> dict[str, Any]:
    items = getattr(res, "items", None)
    if items is None:
        raise TypeError(f"Engine generate_batch result missing `.items`: {type(res).__name__}")
    raw_stats = getattr(res, "stats", None)
    stats = _json_safe(dict(raw_stats)) if isinstance(raw_stats, Mapping) else {}
    return {
        "items": [_serialize_generation_item(it) for it in items],
        "stats": stats,
    }


def _deserialize_batch_result(payload: Mapping[str, Any]) -> SubprocessGenerationBatchResult:
    items: list[SubprocessGenerationItem] = []
    for raw in payload.get("items") or ():
        if not isinstance(raw, Mapping):
            continue
        items.append(
            SubprocessGenerationItem(
                text=str(raw.get("text", "")),
                parsed=raw.get("parsed"),
                cache_read_input_tokens=raw.get("cache_read_input_tokens"),
                cache_creation_input_tokens=raw.get("cache_creation_input_tokens"),
                token_ids=[int(t) for t in (raw.get("token_ids") or ())],
                prompt_tokens=int(raw.get("prompt_tokens", 0) or 0),
                completion_tokens=int(raw.get("completion_tokens", 0) or 0),
                valid_json=bool(raw.get("valid_json", False)),
                valid_schema=bool(raw.get("valid_schema", True)),
                finish_reason=str(raw.get("finish_reason", "stop") or "stop"),
                telemetry=raw.get("telemetry"),
                reasoning=raw.get("reasoning"),
                tool_calls=raw.get("tool_calls"),
                ttft_ms=(float(raw["ttft_ms"]) if raw.get("ttft_ms") is not None else None),
            )
        )
    stats = dict(payload.get("stats") or {})
    return SubprocessGenerationBatchResult(items=items, stats=stats)


def _snapshot_mem_mb(pid: int | None = None) -> dict[str, float]:
    """Read process RSS and OS physical footprint in MiB without private SPIs."""
    mib = 1024.0 * 1024.0
    target_pid = os.getpid() if pid is None else int(pid)
    ru6 = read_process_rusage_v6(target_pid)
    if ru6 is not None:
        return {
            "rss_mb": round(int(ru6["rss_bytes"]) / mib, 2),
            "phys_footprint_mb": round(int(ru6["phys_footprint_bytes"]) / mib, 2),
            "lifetime_max_phys_mb": round(int(ru6["lifetime_max_phys_footprint_bytes"]) / mib, 2),
        }
    if pid is None:
        fp = get_unified_memory_footprint()
        return {
            "rss_mb": round(int(fp["rss_bytes"]) / mib, 2),
            "phys_footprint_mb": round(int(fp["phys_footprint_bytes"]) / mib, 2),
            "lifetime_max_phys_mb": round(int(fp["lifetime_max_phys_footprint_bytes"]) / mib, 2),
        }
    return {"rss_mb": 0.0, "phys_footprint_mb": 0.0, "lifetime_max_phys_mb": 0.0}


def _reconstruct_worker_error(ev: Mapping[str, Any]) -> Exception:
    err_type = str(ev.get("error_type") or "RuntimeError")
    msg = str(ev.get("error") or "Worker execution failed")
    if err_type == "ValueError":
        return ValueError(msg)
    if err_type == "TypeError":
        return TypeError(msg)
    if err_type == "KeyError":
        return KeyError(msg)
    if err_type == "WorkerCrashError":
        return WorkerCrashError(msg)
    if err_type == "WorkerStartupError":
        return WorkerStartupError(msg)
    return RuntimeError(f"[{err_type}] {msg}" if err_type != "RuntimeError" else msg)


def _resolve_factory_spec(factory_spec: str) -> Callable[..., Any]:
    """Import ``module.path:qualname`` and return the callable engine factory."""
    spec = str(factory_spec or "").strip()
    if ":" not in spec:
        raise ValueError(f"Factory spec must be 'module.path:qualname', got {factory_spec!r}")
    mod_name, qualname = spec.split(":", 1)
    if not mod_name or not qualname:
        raise ValueError(f"Invalid factory spec {factory_spec!r}")
    obj: Any = importlib.import_module(mod_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Resolved factory {factory_spec!r} is not callable ({type(obj).__name__})")
    return obj


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if callable `fn` accepts keyword argument `name` (or `**kwargs`)."""
    if fn is None or not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        p = sig.parameters[name]
        return p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _discover_local_prefix_trees(engine: Any, rolling_dispatcher: Any = None) -> list[Any]:
    """Discover distinct local PrefixTree-like objects on `engine` without eagerly importing MLX."""
    found: list[Any] = []
    seen_ids: set[int] = set()

    def _add(cand: Any) -> None:
        if cand is None or getattr(cand, "_is_subprocess_proxy", False):
            return
        if not (
            callable(getattr(cand, "flush_to_disk", None))
            or callable(getattr(cand, "pin_tokens", None))
            or callable(getattr(cand, "release_session", None))
        ):
            return
        cid = id(cand)
        if cid not in seen_ids:
            seen_ids.add(cid)
            found.append(cand)

    _add(getattr(engine, "prefix_tree", None))
    rolling_cache = getattr(engine, "_rolling_cache", None)
    if isinstance(rolling_cache, Mapping):
        for rolling_obj in list(rolling_cache.values()):
            _add(getattr(rolling_obj, "prefix_tree", None))
    if rolling_dispatcher is not None:
        _add(getattr(rolling_dispatcher, "prefix_tree", None))
        backend = getattr(rolling_dispatcher, "backend", None)
        if backend is not None:
            _add(getattr(backend, "prefix_tree", None))
    return found


def _flush_engine_prefix_trees(engine: Any, rolling_dispatcher: Any = None) -> int:
    """Best-effort flush all disk-backed PrefixTrees on `engine` before teardown (`0 ms` no-op if none)."""
    total_flushed = 0
    for tree in _discover_local_prefix_trees(engine, rolling_dispatcher):
        if getattr(tree, "disk_store", None) is None:
            continue
        flush_fn = getattr(tree, "flush_to_disk", None)
        if callable(flush_fn):
            try:
                total_flushed += int(flush_fn() or 0)
            except Exception:
                pass
    return total_flushed


def _sanitize_disk_stats(raw: Mapping[str, Any] | None) -> dict[str, int]:
    """Extract PII-free numeric `PrefixDiskStore` counters (strictly excluding paths)."""
    if not isinstance(raw, Mapping):
        return {}
    allowed_keys = (
        "disk_entries",
        "disk_snapshot_entries",
        "disk_bytes_held",
        "disk_byte_budget",
        "disk_hits",
        "disk_misses",
        "disk_evictions",
        "disk_corruptions",
        "disk_writes",
        "disk_admission_rejects",
        "disk_reclaimable_entries",
        "disk_reclaimable_bytes",
        "disk_session_reclaimed",
        "written_bytes",
        "read_bytes",
    )
    out: dict[str, int] = {}
    for k in allowed_keys:
        val = raw.get(k)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[k] = int(val)
    return out


class _SubprocessDiskStoreProxy:
    """PII-free disk-store proxy exposed via `SubprocessIdleEngineManager.prefix_tree.disk_store`."""

    _is_subprocess_proxy: bool = True

    def __init__(self, manager: SubprocessIdleEngineManager) -> None:
        self._manager = manager

    def stats(self) -> dict[str, int]:
        return self._manager._get_prefix_disk_stats_no_spawn()

    def pin_session(self, first_chunk_key: str, *, pinned: bool = True) -> bool:
        return self._manager.pin_session(first_chunk_key, pinned=pinned)

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        return self._manager.release_session(session_id, evict=evict)


class _SubprocessPrefixTreeProxy:
    """Lightweight PrefixTree proxy on `SubprocessIdleEngineManager` relaying pin/session RPCs over IPC.

    Discovered transparently by `fast_shared.anthropic_api._collect_engine_prefix_trees` and
    `fast_shared.server._collect_all_engine_prefix_trees` so Anthropic `cache_control`,
    OpenAI `prompt_cache_key`, and `DELETE /v1/sessions/{id}` work seamlessly under
    `--idle-unload-sec` without eagerly importing MLX or respawning an unloaded GPU worker.
    """

    _is_subprocess_proxy: bool = True

    def __init__(self, manager: SubprocessIdleEngineManager) -> None:
        self._manager = manager
        self._disk_proxy = _SubprocessDiskStoreProxy(manager)

    @property
    def chunk_tokens(self) -> int:
        return self._manager._get_prefix_chunk_tokens()

    @property
    def has_disk_store_hint(self) -> bool | None:
        return self._manager._get_has_disk_store_hint()

    @property
    def disk_store(self) -> _SubprocessDiskStoreProxy | None:
        if self._manager._get_has_disk_store_hint() is True:
            return self._disk_proxy
        return None

    def pin_tokens(
        self,
        tokens: Sequence[int],
        *,
        breakpoint_tokens: int | None = None,
        cache_control: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> Any:
        return self._manager.pin_tokens(
            tokens,
            breakpoint_tokens=breakpoint_tokens,
            cache_control=cache_control,
            session_id=session_id,
            pin_slot=pin_slot,
        )

    def pin_session(self, tokens_or_key: Sequence[int] | str, *, pinned: bool = True) -> bool:
        return self._manager.pin_session(tokens_or_key, pinned=pinned)

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        return self._manager.release_session(session_id, evict=evict)

    def flush_to_disk(self) -> int:
        return self._manager.flush_to_disk()

    def stats(self) -> dict[str, Any]:
        return self._manager.prefix_tree_stats()

    def pin_stats(self) -> dict[str, Any]:
        st = self._manager.prefix_tree_stats()
        keys = (
            "pinned_keys_count",
            "pinned_nodes_count",
            "pinned_bytes_held",
            "pin_byte_budget",
            "max_pinned_ratio",
            "pin_admissions",
            "pin_rejections",
            "pin_demotions",
            "pin_expirations",
            "pin_supersessions",
            "session_pin_slots_count",
        )
        return {k: st[k] for k in keys if k in st}


@dataclass
class _SpawnAttempt:
    attempt_id: int
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass
class _WorkerHandle:
    generation: int
    proc: subprocess.Popen[str]
    pid: int
    model_name: str
    ane_available: bool
    default_mode: str
    load_sec: float
    worker_mem: dict[str, float]
    prefix_tree_count: int = 0
    prefix_chunk_tokens: int = 256
    has_disk_store: bool = False
    has_session_drafters: bool = False
    dim: int | None = None
    max_dim: int | None = None
    max_seq_len: int = 512
    ane_query_max_len: int = 512
    supports_dimensions: bool = False
    stdin_lock: threading.Lock = field(default_factory=threading.Lock)
    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    pending: dict[int, queue.SimpleQueue[dict[str, Any]]] = field(default_factory=dict)
    stderr_tail: collections.deque[str] = field(default_factory=lambda: collections.deque(maxlen=64))
    reader_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None
    intentional_stop: threading.Event = field(default_factory=threading.Event)
    dead: threading.Event = field(default_factory=threading.Event)


class SubprocessIdleEngineManager:
    """Subprocess-isolated engine lifecycle manager with idle auto-eviction & single-flight reload.

    Exposes ``generate_batch(...)`` and ``generate_chat_stream(...)`` / ``iter_generate_stream(...)``
    so it can serve directly behind ``fast_shared.server.OpenAIChatAdapter``,
    ``fast_shared.rolling_server.RollingOpenAIChatAdapter``, and ``fast_shared.anthropic_api``.

    Concurrency & safety guarantees:
    - **Single-flight spawn:** When ``N`` concurrent requests arrive while ``UNLOADED`` or
      ``EVICTING``, strictly ONE child worker process is spawned; all other callers wait on
      ``_cv`` and share the live worker once ready.
    - **Active-request lease pinning:** While ``active_requests > 0``, the idle watchdog will
      never evict the worker. The idle countdown resets when the final active request finishes.
    - **Zero-zombie teardown:** Eviction and ``close()`` always perform graceful ``shutdown`` ->
      ``wait`` -> ``terminate`` -> ``kill`` + ``wait``, plus pipe/thread cleanup and weakref-safe
      ``atexit`` registration.
    - **Crash recovery:** Unexpected child death (e.g. ``SIGKILL`` / OOM) immediately wakes all
      in-flight waiters with ``WorkerCrashError``, reaps the dead PID, and resets state to
      ``UNLOADED`` so the next request transparently respawns a healthy worker.
    """

    def __init__(
        self,
        factory: str,
        *,
        factory_kwargs: Mapping[str, Any] | None = None,
        idle_unload_sec: float | None = _DEFAULT_IDLE_UNLOAD_SEC,
        model_name: str | None = None,
        dim: int | None = None,
        max_dim: int | None = None,
        max_seq_len: int = 512,
        ane_query_max_len: int = 512,
        supports_dimensions: bool = False,
        preload: bool = False,
        python_executable: str | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        startup_timeout_sec: float = _DEFAULT_STARTUP_TIMEOUT_SEC,
        shutdown_timeout_sec: float = _DEFAULT_SHUTDOWN_TIMEOUT_SEC,
        request_timeout_sec: float | None = None,
        use_rolling_in_worker: bool = True,
        max_concurrent_streams: int | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        clock: Callable[[], float] | None = None,
        watchdog_min_sleep_sec: float = 0.02,
        register_atexit: bool = True,
        before_spawn_hook: Callable[[SubprocessIdleEngineManager], None] | None = None,
        after_spawn_hook: Callable[[SubprocessIdleEngineManager, bool], None] | None = None,
        supports_multimodal: bool = False,
    ) -> None:
        if not isinstance(factory, str) or ":" not in factory.strip():
            raise ValueError(f"factory must be a 'module.path:qualname' string, got {factory!r}")
        if idle_unload_sec is not None:
            idle_f = float(idle_unload_sec)
            if not math.isfinite(idle_f) or idle_f < 0.0:
                raise ValueError(f"idle_unload_sec must be finite and >= 0, got {idle_unload_sec!r}")
            eff_idle: float | None = idle_f if idle_f > 0.0 else None
        else:
            eff_idle = None
        if not math.isfinite(float(startup_timeout_sec)) or float(startup_timeout_sec) <= 0.0:
            raise ValueError(f"startup_timeout_sec must be > 0, got {startup_timeout_sec!r}")
        if not math.isfinite(float(shutdown_timeout_sec)) or float(shutdown_timeout_sec) <= 0.0:
            raise ValueError(f"shutdown_timeout_sec must be > 0, got {shutdown_timeout_sec!r}")
        if request_timeout_sec is not None and (
            not math.isfinite(float(request_timeout_sec)) or float(request_timeout_sec) <= 0.0
        ):
            raise ValueError(f"request_timeout_sec must be > 0 or None, got {request_timeout_sec!r}")

        self._factory: str = factory.strip()
        self._factory_kwargs: dict[str, Any] = _json_safe(dict(factory_kwargs or {}))
        self._idle_unload_sec: float | None = eff_idle
        self._explicit_model_name: str | None = model_name
        self._discovered_model_name: str | None = None
        self._python_executable: str = str(python_executable or sys.executable)
        self._env_override: dict[str, str] | None = (
            {str(k): str(v) for k, v in env.items()} if env is not None else None
        )
        self._cwd: str | None = str(cwd) if cwd is not None else None
        self._startup_timeout_sec: float = float(startup_timeout_sec)
        self._shutdown_timeout_sec: float = float(shutdown_timeout_sec)
        self._request_timeout_sec: float | None = (
            float(request_timeout_sec) if request_timeout_sec is not None else None
        )
        self._use_rolling_in_worker: bool = bool(use_rolling_in_worker)
        self._max_concurrent_streams: int | None = (
            int(max_concurrent_streams) if max_concurrent_streams is not None else None
        )
        self._prefix_disk_dir: str | None = str(prefix_disk_dir) if prefix_disk_dir is not None else None
        self._prefix_disk_budget_mb: int = max(0, int(prefix_disk_budget_mb))
        self._prefix_tree_count: int | None = None
        raw_ct = self._factory_kwargs.get("prefix_chunk_tokens") or self._factory_kwargs.get("chunk_tokens")
        self._prefix_chunk_tokens: int = (
            int(raw_ct) if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) and raw_ct > 0 else 256
        )
        raw_fk_disk = self._factory_kwargs.get("prefix_disk_dir")
        self._has_disk_store_hint: bool | None = (
            True if (self._prefix_disk_dir is not None or bool(raw_fk_disk)) else None
        )
        self._last_disk_stats: dict[str, int] | None = None
        self._last_evict_flushed_segments: int = 0
        self._prefix_tree_proxy = _SubprocessPrefixTreeProxy(self)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._watchdog_min_sleep_sec: float = max(0.005, float(watchdog_min_sleep_sec))
        self._before_spawn_hook: Callable[[SubprocessIdleEngineManager], None] | None = before_spawn_hook
        self._after_spawn_hook: Callable[[SubprocessIdleEngineManager, bool], None] | None = after_spawn_hook
        self.supports_multimodal: bool = bool(supports_multimodal)

        self.ane_available: bool = False
        self.default_mode: str = "gpu"
        self._explicit_dim: int | None = int(dim) if dim is not None else None
        self._discovered_dim: int | None = None
        self._explicit_max_dim: int | None = int(max_dim) if max_dim is not None else None
        self._discovered_max_dim: int | None = None
        self.max_seq_len: int = int(max_seq_len)
        self.ane_query_max_len: int = int(ane_query_max_len)
        self.supports_dimensions: bool = bool(supports_dimensions)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._state: LifecycleState = "UNLOADED"
        self._worker: _WorkerHandle | None = None
        self._generation: int = 0
        self._active_requests: int = 0
        self._clearing_prefix_cache = False
        self._req_seq: int = 0
        self._attempt_seq: int = 0
        self._inflight_spawn: _SpawnAttempt | None = None
        self._last_activity_mono: float = self._clock()
        self._last_activity_epoch: float = time.time()
        self._spawn_count: int = 0
        self._evict_count: int = 0
        self._crash_count: int = 0
        self._single_flight_waiters_total: int = 0
        self._last_spawn_sec: float | None = None
        self._last_evict_sec: float | None = None
        self._last_worker_mem: dict[str, float] | None = None
        self._last_evict_parent_mem: dict[str, float] | None = None
        self._closed: bool = False

        self._atexit_cb: Callable[[], None] | None = None
        if register_atexit:
            self_ref = weakref.ref(self)

            def _cleanup_on_exit() -> None:
                mgr = self_ref()
                if mgr is not None:
                    try:
                        mgr.close()
                    except Exception:
                        pass

            self._atexit_cb = _cleanup_on_exit
            atexit.register(_cleanup_on_exit)

        self._watchdog_thread: threading.Thread | None = None
        if self._idle_unload_sec is not None:
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="fast-subproc-idle-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

        if preload:
            handle = self._acquire_worker_lease()
            self._release_worker_lease(handle)

    @property
    def model_name(self) -> str:
        return self._explicit_model_name or self._discovered_model_name or "fast-subprocess-engine"

    @property
    def dim(self) -> int:
        if self._discovered_dim is not None:
            return self._discovered_dim
        if self._explicit_dim is not None:
            return self._explicit_dim
        return 0

    @property
    def max_dim(self) -> int:
        if self._discovered_max_dim is not None:
            return self._discovered_max_dim
        if self._explicit_max_dim is not None:
            return self._explicit_max_dim
        return self.dim

    @property
    def state(self) -> LifecycleState:
        with self._lock:
            return self._state

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._state == "READY" and self._worker is not None and self._worker.proc.poll() is None

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._worker is not None and self._worker.proc.poll() is None:
                return int(self._worker.pid)
            return None

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active_requests

    @property
    def spawn_count(self) -> int:
        with self._lock:
            return self._spawn_count

    @property
    def evict_count(self) -> int:
        with self._lock:
            return self._evict_count

    @property
    def crash_count(self) -> int:
        with self._lock:
            return self._crash_count

    @property
    def prefix_tree(self) -> _SubprocessPrefixTreeProxy:
        """Lightweight PrefixTree proxy relaying pin/session/stats calls to the worker subprocess."""
        return self._prefix_tree_proxy

    def _get_prefix_chunk_tokens(self) -> int:
        with self._lock:
            return self._prefix_chunk_tokens

    def _get_has_disk_store_hint(self) -> bool | None:
        with self._lock:
            return self._has_disk_store_hint

    @property
    def last_evict_flushed_segments(self) -> int:
        with self._lock:
            return self._last_evict_flushed_segments

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            now_epoch = time.time()
            idle_for = max(0.0, now - self._last_activity_mono) if self._active_requests == 0 else 0.0
            worker = self._worker
            live_pid = int(worker.pid) if (worker is not None and worker.proc.poll() is None) else None
            worker_mem = dict(worker.worker_mem) if worker is not None else None
            loaded = bool(self._state == "READY" and live_pid is not None)
            expires_at_epoch: float | None = None
            if loaded and self._idle_unload_sec is not None:
                rem = max(0.0, float(self._idle_unload_sec) - idle_for)
                expires_at_epoch = round(now_epoch + rem, 3)
            return {
                "architecture": "subprocess_isolated",
                "state": self._state,
                "loaded": loaded,
                "model_name": self.model_name,
                "worker_pid": live_pid,
                "generation": self._generation,
                "active_requests": self._active_requests,
                "idle_unload_sec": self._idle_unload_sec,
                "idle_for_sec": round(idle_for, 3),
                "last_activity_epoch": round(self._last_activity_epoch, 3),
                "expires_at_epoch": expires_at_epoch,
                "spawn_count": self._spawn_count,
                "evict_count": self._evict_count,
                "crash_count": self._crash_count,
                "single_flight_waiters_total": self._single_flight_waiters_total,
                "last_spawn_sec": self._last_spawn_sec,
                "last_evict_sec": self._last_evict_sec,
                "parent_mem": _snapshot_mem_mb(),
                "worker_mem": worker_mem,
                "last_evict_parent_mem": (
                    dict(self._last_evict_parent_mem) if self._last_evict_parent_mem is not None else None
                ),
                "closed": self._closed,
            }

    def set_idle_unload_sec(self, idle_unload_sec: float | None) -> None:
        """Dynamically adjust the idle eviction TTL (``None`` disables auto-eviction)."""
        if idle_unload_sec is not None:
            idle_f = float(idle_unload_sec)
            if not math.isfinite(idle_f) or idle_f < 0.0:
                raise ValueError(f"idle_unload_sec must be finite and >= 0, got {idle_unload_sec!r}")
            eff_idle: float | None = idle_f if idle_f > 0.0 else None
        else:
            eff_idle = None
        with self._cv:
            if self._closed:
                return
            self._idle_unload_sec = eff_idle
            if eff_idle is not None and self._watchdog_thread is None:
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop,
                    name="fast-subproc-idle-watchdog",
                    daemon=True,
                )
                self._watchdog_thread.start()
            self._cv.notify_all()

    def ensure_loaded(self) -> dict[str, Any]:
        """Ensure the worker subprocess is spawned and warm, then return its lifecycle status."""
        handle = self._acquire_worker_lease()
        self._release_worker_lease(handle, touch_activity=True)
        return self.status()

    # ------------------------------------------------------------------
    # Worker spawn, IPC routing, crash handling & zero-zombie teardown
    # ------------------------------------------------------------------

    def _build_worker_cmd(self) -> list[str]:
        cmd = [
            self._python_executable,
            "-m",
            "fast_shared.idle_evict",
            "--worker",
            "--factory",
            self._factory,
            "--factory-kwargs-json",
            json.dumps(self._factory_kwargs, ensure_ascii=False),
        ]
        if not self._use_rolling_in_worker:
            cmd.append("--no-rolling")
        if self._max_concurrent_streams is not None:
            cmd.extend(["--max-concurrent-streams", str(self._max_concurrent_streams)])
        with self._lock:
            disk_dir = self._prefix_disk_dir
            disk_budget_mb = self._prefix_disk_budget_mb
        if disk_dir is not None:
            cmd.extend(["--prefix-disk-dir", disk_dir, "--prefix-disk-budget-mb", str(disk_budget_mb)])
        return cmd

    def _spawn_worker_process(self, generation: int) -> _WorkerHandle:
        cmd = self._build_worker_cmd()
        eff_env = dict(os.environ)
        if self._env_override:
            eff_env.update(self._env_override)
        eff_env.setdefault("PYTHONUNBUFFERED", "1")

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=eff_env,
            cwd=self._cwd,
            start_new_session=True,
        )

        stderr_tail: collections.deque[str] = collections.deque(maxlen=64)

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for raw in proc.stderr:
                    line = raw.rstrip("\r\n")
                    if line:
                        stderr_tail.append(line)
            except Exception:
                pass

        stderr_thread = threading.Thread(
            target=_drain_stderr,
            name=f"fast-idle-worker-stderr-{proc.pid}",
            daemon=True,
        )
        stderr_thread.start()

        # Wait for the worker's `ready` IPC event with an explicit startup timeout.
        ready_q: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()

        def _read_until_ready() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        ready_q.put(("eof", None))
                        return
                    if not line.startswith(_IPC_MARKER):
                        continue
                    try:
                        payload = json.loads(line[len(_IPC_MARKER) :])
                    except json.JSONDecodeError:
                        continue
                    ev_name = payload.get("event")
                    if ev_name in ("ready", "startup_error"):
                        ready_q.put((str(ev_name), payload))
                        return
            except BaseException as exc:
                ready_q.put(("exc", exc))

        boot_reader = threading.Thread(
            target=_read_until_ready,
            name=f"fast-idle-worker-boot-{proc.pid}",
            daemon=True,
        )
        boot_reader.start()

        try:
            kind, payload = ready_q.get(timeout=self._startup_timeout_sec)
        except queue.Empty as exc:
            self._hard_reap_proc(proc)
            stderr_thread.join(timeout=1.0)
            tail_txt = "\n".join(list(stderr_tail)[-12:])
            raise WorkerStartupError(
                f"Worker timed out after {self._startup_timeout_sec:.1f}s waiting for ready "
                f"(factory={self._factory!r}); stderr tail:\n{tail_txt}"
            ) from exc

        if kind != "ready":
            self._hard_reap_proc(proc)
            stderr_thread.join(timeout=1.0)
            tail_txt = "\n".join(list(stderr_tail)[-12:])
            if kind == "startup_error" and isinstance(payload, dict):
                raise WorkerStartupError(
                    f"Worker failed to initialize factory {self._factory!r}: "
                    f"{payload.get('error_type', 'Error')}: {payload.get('error', 'unknown')}\n{tail_txt}"
                )
            raise WorkerStartupError(
                f"Worker exited prematurely during startup (kind={kind}, rc={proc.returncode}); "
                f"stderr tail:\n{tail_txt}"
            )

        spawn_sec = round(time.perf_counter() - t0, 4)
        pt_meta = payload.get("prefix_tree") if isinstance(payload.get("prefix_tree"), dict) else {}
        pt_count = int(pt_meta.get("count", 0) or 0)
        pt_ct = int(pt_meta.get("chunk_tokens", 256) or 256)
        pt_has_disk = bool(pt_meta.get("has_disk_store", False))
        raw_dim = payload.get("dim")
        raw_max_dim = payload.get("max_dim")
        raw_max_seq = payload.get("max_seq_len")
        raw_ane_q = payload.get("ane_query_max_len")
        handle = _WorkerHandle(
            generation=generation,
            proc=proc,
            pid=int(payload.get("pid") or proc.pid),
            model_name=str(payload.get("model_name") or self._explicit_model_name or "fast-subprocess-engine"),
            ane_available=bool(payload.get("ane_available", False)),
            default_mode=str(payload.get("default_mode", "gpu") or "gpu"),
            load_sec=spawn_sec,
            worker_mem=dict(payload.get("mem") or {}),
            prefix_tree_count=pt_count,
            prefix_chunk_tokens=pt_ct if pt_ct > 0 else 256,
            has_disk_store=pt_has_disk,
            has_session_drafters=bool(payload.get("has_session_drafters", False)),
            dim=(int(raw_dim) if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) and raw_dim > 0 else None),
            max_dim=(
                int(raw_max_dim)
                if isinstance(raw_max_dim, int) and not isinstance(raw_max_dim, bool) and raw_max_dim > 0
                else None
            ),
            max_seq_len=(
                int(raw_max_seq)
                if isinstance(raw_max_seq, int) and not isinstance(raw_max_seq, bool) and raw_max_seq > 0
                else self.max_seq_len
            ),
            ane_query_max_len=(
                int(raw_ane_q)
                if isinstance(raw_ane_q, int) and not isinstance(raw_ane_q, bool) and raw_ane_q > 0
                else self.ane_query_max_len
            ),
            supports_dimensions=bool(payload.get("supports_dimensions", self.supports_dimensions)),
            stderr_tail=stderr_tail,
            stderr_thread=stderr_thread,
        )
        reader = threading.Thread(
            target=self._ipc_reader_loop,
            args=(handle,),
            name=f"fast-idle-worker-ipc-{handle.pid}",
            daemon=True,
        )
        handle.reader_thread = reader
        reader.start()
        return handle

    def _ipc_reader_loop(self, handle: _WorkerHandle) -> None:
        proc = handle.proc
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                if not line.startswith(_IPC_MARKER):
                    continue
                try:
                    ev = json.loads(line[len(_IPC_MARKER) :])
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("mem"), dict):
                    handle.worker_mem = dict(ev["mem"])
                if ev.get("event") == "bye" and ev.get("flushed_segments") is not None:
                    with self._lock:
                        self._last_evict_flushed_segments = int(ev.get("flushed_segments") or 0)
                req_id = ev.get("id")
                if req_id is None:
                    continue
                with handle.pending_lock:
                    q = handle.pending.get(int(req_id))
                if q is not None:
                    q.put(ev)
        except Exception:
            pass
        finally:
            handle.dead.set()
            if not handle.intentional_stop.is_set():
                self._handle_unexpected_worker_exit(handle)

    def _handle_unexpected_worker_exit(self, handle: _WorkerHandle) -> None:
        """Wake all in-flight waiters with ``WorkerCrashError``, reap PID, and reset to ``UNLOADED``."""
        try:
            handle.proc.wait(timeout=1.0)
        except Exception:
            self._hard_reap_proc(handle.proc)
        rc = handle.proc.returncode
        tail_txt = "\n".join(list(handle.stderr_tail)[-10:])
        crash_msg = f"Worker subprocess pid={handle.pid} exited unexpectedly (rc={rc})"
        if tail_txt:
            crash_msg += f"; stderr tail:\n{tail_txt}"

        self._close_pipes_safe(handle.proc)

        with self._cv:
            if self._worker is handle:
                self._worker = None
                self._crash_count += 1
                if not self._closed and self._state == "READY":
                    self._state = "UNLOADED"
                self._cv.notify_all()

        with handle.pending_lock:
            pending_qs = list(handle.pending.values())
            handle.pending.clear()
        for q in pending_qs:
            q.put({"event": "error", "error_type": "WorkerCrashError", "error": crash_msg})

    @staticmethod
    def _close_pipes_safe(proc: subprocess.Popen[str]) -> None:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def _hard_reap_proc(self, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=min(2.0, self._shutdown_timeout_sec))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        else:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        self._close_pipes_safe(proc)

    def _terminate_worker(self, handle: _WorkerHandle, *, graceful: bool = True) -> None:
        """Zero-zombie teardown: graceful ``shutdown`` -> ``wait`` -> ``terminate`` -> ``kill`` + ``wait``."""
        handle.intentional_stop.set()
        proc = handle.proc

        # Fail any lingering waiters immediately (e.g. during forced `close()`).
        with handle.pending_lock:
            lingering = list(handle.pending.values())
            handle.pending.clear()
        for q in lingering:
            q.put({"event": "error", "error_type": "RuntimeError", "error": "Worker shutting down"})

        if graceful and proc.poll() is None and proc.stdin is not None:
            t_grace = time.monotonic()
            try:
                with handle.stdin_lock:
                    proc.stdin.write(json.dumps({"id": 0, "cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            # Wait on kernel stdout EOF (`handle.dead`) first so clean worker exit wakes
            # immediately without CPython `Popen.wait(timeout=...)` 50 ms polling jitter.
            if handle.reader_thread is not None and handle.reader_thread is not threading.current_thread():
                handle.dead.wait(timeout=self._shutdown_timeout_sec)
            rem = max(0.05, self._shutdown_timeout_sec - (time.monotonic() - t_grace))
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                pass

        if proc.poll() is None:
            self._hard_reap_proc(proc)
        else:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
            self._close_pipes_safe(proc)

        if handle.reader_thread is not None and handle.reader_thread is not threading.current_thread():
            handle.reader_thread.join(timeout=2.0)
        if handle.stderr_thread is not None and handle.stderr_thread is not threading.current_thread():
            handle.stderr_thread.join(timeout=2.0)

    def _acquire_worker_lease(self) -> _WorkerHandle:
        """Acquire an active-request lease on a live worker, performing single-flight spawn if needed."""
        while True:
            should_spawn = False
            attempt: _SpawnAttempt | None = None
            next_gen = 0

            with self._cv:
                if self._closed:
                    raise RuntimeError("SubprocessIdleEngineManager is closed")

                if self._clearing_prefix_cache:
                    self._cv.wait()
                    continue
                if self._state == "READY" and self._worker is not None:
                    if self._worker.proc.poll() is None and not self._worker.dead.is_set():
                        self._active_requests += 1
                        self._last_activity_mono = self._clock()
                        self._last_activity_epoch = time.time()
                        return self._worker
                    # Worker died between reader wakeup and this caller; reset to UNLOADED.
                    self._worker = None
                    self._state = "UNLOADED"

                if self._state == "EVICTING":
                    self._cv.wait()
                    continue

                if self._state == "STARTING":
                    attempt = self._inflight_spawn
                    self._single_flight_waiters_total += 1
                    while self._state == "STARTING" and not self._closed:
                        self._cv.wait()
                    if self._closed:
                        raise RuntimeError("SubprocessIdleEngineManager closed during worker spawn")
                    if attempt is not None and attempt.error is not None:
                        raise attempt.error
                    continue

                if self._state == "UNLOADED":
                    self._state = "STARTING"
                    self._attempt_seq += 1
                    next_gen = self._generation + 1
                    attempt = _SpawnAttempt(attempt_id=self._attempt_seq)
                    self._inflight_spawn = attempt
                    should_spawn = True

            if should_spawn:
                assert attempt is not None
                spawned: _WorkerHandle | None = None
                spawn_err: BaseException | None = None
                hook_admitted = False
                try:
                    if self._before_spawn_hook is not None:
                        self._before_spawn_hook(self)
                        hook_admitted = True
                    spawned = self._spawn_worker_process(next_gen)
                except BaseException as exc:
                    spawn_err = exc

                if spawn_err is not None:
                    with self._cv:
                        attempt.error = spawn_err
                        attempt.done.set()
                        self._inflight_spawn = None
                        if not self._closed:
                            self._state = "UNLOADED"
                        self._cv.notify_all()
                    if hook_admitted and self._after_spawn_hook is not None:
                        try:
                            self._after_spawn_hook(self, False)
                        except Exception:
                            pass
                    raise spawn_err

                assert spawned is not None
                closed_during_spawn = False
                with self._cv:
                    if self._closed:
                        closed_during_spawn = True
                        attempt.done.set()
                        self._inflight_spawn = None
                        self._cv.notify_all()
                    else:
                        self._worker = spawned
                        self._state = "READY"
                        self._generation = next_gen
                        self._spawn_count += 1
                        self._last_spawn_sec = spawned.load_sec
                        self._last_worker_mem = dict(spawned.worker_mem)
                        self._discovered_model_name = spawned.model_name
                        self.ane_available = spawned.ane_available
                        self.default_mode = spawned.default_mode
                        if spawned.dim is not None:
                            self._discovered_dim = spawned.dim
                        if spawned.max_dim is not None:
                            self._discovered_max_dim = spawned.max_dim
                        self.max_seq_len = spawned.max_seq_len
                        self.ane_query_max_len = spawned.ane_query_max_len
                        self.supports_dimensions = spawned.supports_dimensions
                        self._prefix_tree_count = spawned.prefix_tree_count
                        if spawned.prefix_tree_count > 0:
                            self._prefix_chunk_tokens = spawned.prefix_chunk_tokens
                        self._has_disk_store_hint = spawned.has_disk_store or (self._prefix_disk_dir is not None)
                        self._active_requests += 1
                        self._last_activity_mono = self._clock()
                        self._last_activity_epoch = time.time()
                        attempt.done.set()
                        self._inflight_spawn = None
                        self._cv.notify_all()

                if closed_during_spawn:
                    if hook_admitted and self._after_spawn_hook is not None:
                        try:
                            self._after_spawn_hook(self, False)
                        except Exception:
                            pass
                    self._terminate_worker(spawned, graceful=False)
                    raise RuntimeError("SubprocessIdleEngineManager closed during worker spawn")
                if hook_admitted and self._after_spawn_hook is not None:
                    try:
                        self._after_spawn_hook(self, True)
                    except Exception:
                        pass
                return spawned

    def _acquire_live_worker_lease_if_ready(self, *, touch_activity: bool = False) -> _WorkerHandle | None:
        """Acquire a lease on an already-running (or currently starting) worker without spawning a cold one."""
        while True:
            with self._cv:
                if self._closed:
                    return None
                if self._clearing_prefix_cache:
                    self._cv.wait()
                    continue
                if self._state == "READY" and self._worker is not None:
                    if self._worker.proc.poll() is None and not self._worker.dead.is_set():
                        self._active_requests += 1
                        if touch_activity:
                            self._last_activity_mono = self._clock()
                            self._last_activity_epoch = time.time()
                        return self._worker
                    self._worker = None
                    self._state = "UNLOADED"
                    return None
                if self._state == "STARTING":
                    attempt = self._inflight_spawn
                    while self._state == "STARTING" and not self._closed:
                        self._cv.wait()
                    if self._closed or (attempt is not None and attempt.error is not None):
                        return None
                    continue
                return None

    def _release_worker_lease(self, handle: _WorkerHandle, *, touch_activity: bool = True) -> None:
        evict_after_close: _WorkerHandle | None = None
        with self._cv:
            self._active_requests = max(0, self._active_requests - 1)
            if touch_activity:
                self._last_activity_mono = self._clock()
                self._last_activity_epoch = time.time()
            if (
                self._closed
                and self._active_requests == 0
                and self._worker is handle
                and self._state != "EVICTING"
            ):
                self._state = "EVICTING"
                evict_after_close = self._worker
                self._worker = None
            self._cv.notify_all()

        if evict_after_close is not None:
            self._terminate_worker(evict_after_close, graceful=True)
            with self._cv:
                self._evict_count += 1
                self._state = "CLOSED"
                self._cv.notify_all()

    def _register_request(self, handle: _WorkerHandle) -> tuple[int, queue.SimpleQueue[dict[str, Any]]]:
        with self._lock:
            self._req_seq += 1
            req_id = self._req_seq
        q: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        with handle.pending_lock:
            if handle.dead.is_set() or handle.proc.poll() is not None:
                raise WorkerCrashError(f"Worker pid={handle.pid} is no longer running")
            handle.pending[req_id] = q
        return req_id, q

    @staticmethod
    def _unregister_request(handle: _WorkerHandle, req_id: int) -> None:
        with handle.pending_lock:
            handle.pending.pop(req_id, None)

    @staticmethod
    def _send_command(handle: _WorkerHandle, payload: Mapping[str, Any]) -> None:
        if handle.proc.stdin is None or handle.dead.is_set():
            raise WorkerCrashError(f"Worker pid={handle.pid} stdin closed")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            with handle.stdin_lock:
                handle.proc.stdin.write(line)
                handle.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise WorkerCrashError(f"Failed writing to worker pid={handle.pid}: {exc}") from exc

    @staticmethod
    def _send_cancel_best_effort(handle: _WorkerHandle, req_id: int) -> None:
        if handle.proc.stdin is None or handle.dead.is_set() or handle.proc.poll() is not None:
            return
        try:
            with handle.stdin_lock:
                handle.proc.stdin.write(json.dumps({"id": int(req_id), "cmd": "cancel"}) + "\n")
                handle.proc.stdin.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Generic control RPC helper + PrefixTree / Session / Disk IPC relay
    # ------------------------------------------------------------------

    def _run_rpc_on_handle(
        self,
        handle: _WorkerHandle,
        cmd: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_id: int | None = None
        try:
            req_id, q = self._register_request(handle)
            msg: dict[str, Any] = {"id": req_id, "cmd": str(cmd)}
            if payload:
                msg.update(payload)
            self._send_command(handle, msg)
            try:
                ev = q.get(timeout=self._request_timeout_sec)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Subprocess worker pid={handle.pid} RPC {cmd!r} timed out after {self._request_timeout_sec}s"
                ) from exc
            ev_type = ev.get("event")
            if ev_type == "error":
                raise _reconstruct_worker_error(ev)
            if ev_type != "rpc_result":
                raise RuntimeError(f"Unexpected IPC event {ev_type!r} for RPC {cmd!r}")
            res = ev.get("result")
            return dict(res) if isinstance(res, Mapping) else {}
        finally:
            if req_id is not None:
                self._unregister_request(handle, req_id)

    def encode_prompts(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        tools: Any | None = None,
        **kwargs: Any,
    ) -> list[list[int]]:
        """Encode prompts inside the worker subprocess so parent-side pinning matches exact engine token IDs."""
        handle = self._acquire_worker_lease()
        try:
            enc_kw: dict[str, Any] = dict(kwargs)
            if system_prompt is not None:
                enc_kw["system_prompt"] = system_prompt
            enc_kw["use_chat_template"] = bool(use_chat_template)
            enc_kw["enable_thinking"] = bool(enable_thinking)
            if tools is not None:
                enc_kw["tools"] = tools
            res = self._run_rpc_on_handle(
                handle,
                "encode_prompts",
                {
                    "prompts": _json_safe(list(prompts)),
                    "kwargs": _json_safe(enc_kw),
                },
            )
            raw_ids = res.get("prompt_ids")
            if not isinstance(raw_ids, list):
                return []
            out: list[list[int]] = []
            for row in raw_ids:
                if isinstance(row, list):
                    out.append([int(t) for t in row])
                else:
                    return []
            return out
        finally:
            self._release_worker_lease(handle, touch_activity=True)

    def pin_tokens(
        self,
        tokens: Sequence[int],
        *,
        breakpoint_tokens: int | None = None,
        cache_control: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> Any:
        """Relay `PrefixTree.pin_tokens(...)` over IPC to the live worker without spawning a cold worker."""
        from fast_shared.prefix_tree import PinOutcome, parse_cache_control

        if cache_control is not None:
            directive = parse_cache_control(cache_control)
            if directive is None:
                raise ValueError("cache_control must be a valid ephemeral directive")

        handle = self._acquire_live_worker_lease_if_ready(touch_activity=True)
        if handle is None:
            return PinOutcome(
                admitted=False,
                key=None,
                pinned_bytes_held=0,
                pin_byte_budget=0,
                reason="worker_unloaded",
            )
        try:
            res = self._run_rpc_on_handle(
                handle,
                "pin_tokens",
                {
                    "tokens": [int(t) for t in tokens],
                    "breakpoint_tokens": (int(breakpoint_tokens) if breakpoint_tokens is not None else None),
                    "cache_control": (_json_safe(dict(cache_control)) if cache_control is not None else None),
                    "session_id": (str(session_id) if session_id is not None else None),
                    "pin_slot": (str(pin_slot) if pin_slot is not None else None),
                },
            )
            if "chunk_tokens" in res and int(res["chunk_tokens"] or 0) > 0:
                with self._lock:
                    self._prefix_chunk_tokens = int(res["chunk_tokens"])
                    self._prefix_tree_count = int(res.get("tree_count", 0) or 0)
                    if res.get("has_disk_store") is not None:
                        self._has_disk_store_hint = bool(res["has_disk_store"]) or (self._prefix_disk_dir is not None)
            outcomes = res.get("outcomes")
            if not isinstance(outcomes, list) or not outcomes:
                return PinOutcome(
                    admitted=False,
                    key=None,
                    pinned_bytes_held=0,
                    pin_byte_budget=0,
                    reason="no_prefix_tree",
                )
            chosen = next((o for o in outcomes if isinstance(o, Mapping) and o.get("admitted")), outcomes[0])
            return PinOutcome(
                admitted=bool(chosen.get("admitted", False)),
                key=(str(chosen["key"]) if chosen.get("key") is not None else None),
                pinned_bytes_held=int(chosen.get("pinned_bytes_held", 0) or 0),
                pin_byte_budget=int(chosen.get("pin_byte_budget", 0) or 0),
                demoted_keys=tuple(str(k) for k in (chosen.get("demoted_keys") or ())),
                reason=str(chosen.get("reason", "ok") or "ok"),
            )
        finally:
            self._release_worker_lease(handle, touch_activity=True)

    def pin_session(self, tokens_or_key: Sequence[int] | str, *, pinned: bool = True) -> bool:
        """Relay `PrefixTree.pin_session(...)` over IPC to the live worker without spawning a cold worker."""
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=True)
        if handle is None:
            return False
        try:
            arg: Any = tokens_or_key if isinstance(tokens_or_key, str) else [int(t) for t in tokens_or_key]
            res = self._run_rpc_on_handle(
                handle,
                "pin_session",
                {
                    "tokens_or_key": arg,
                    "pinned": bool(pinned),
                },
            )
            return bool(res.get("pinned", False))
        finally:
            self._release_worker_lease(handle, touch_activity=True)

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        """Relay `PrefixTree.release_session(...)` over IPC if worker is live; clean 0 no-spawn when UNLOADED."""
        if not session_id:
            return 0
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is None:
            return 0
        try:
            res = self._run_rpc_on_handle(
                handle,
                "release_session",
                {
                    "session_id": str(session_id),
                    "evict": bool(evict),
                },
            )
            return int(res.get("released_entries", 0) or 0)
        finally:
            self._release_worker_lease(handle, touch_activity=False)

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Relay `engine.clear_session_drafters(...)` over IPC if live; clean 0 no-spawn when UNLOADED."""
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is None:
            return 0
        try:
            res = self._run_rpc_on_handle(
                handle,
                "clear_session_drafters",
                {"session_id": (str(session_id) if session_id is not None else None)},
            )
            return int(res.get("drafters_cleared", 0) or 0)
        finally:
            self._release_worker_lease(handle, touch_activity=False)

    def flush_to_disk(self) -> int:
        """Explicitly flush all disk-backed worker PrefixTrees over IPC if live; 0 no-spawn when UNLOADED."""
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is None:
            return 0
        try:
            res = self._run_rpc_on_handle(handle, "flush_to_disk")
            return int(res.get("flushed_segments", 0) or 0)
        finally:
            self._release_worker_lease(handle, touch_activity=False)

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> dict[str, int] | None:
        """Reserve an idle worker exclusively. Never load weights just to evict prefixes."""
        with self._cv:
            handle = self._worker
            if self._closed or self._state != "READY" or handle is None or self._active_requests:
                return None
            self._clearing_prefix_cache = True
            self._active_requests += 1
        try:
            result = self._run_rpc_on_handle(handle, "clear_prefix_cache", {"clear_disk": clear_disk})
            if clear_disk:
                with self._lock:
                    self._last_disk_stats = {}
            return {"freed_bytes": int(result["freed_bytes"])}
        finally:
            with self._cv:
                self._clearing_prefix_cache = False
            self._release_worker_lease(handle, touch_activity=False)

    def prefix_tree_stats(self) -> dict[str, Any]:
        """Query aggregated PrefixTree stats from the live worker without spawning when UNLOADED."""
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is None:
            return {}
        try:
            res = self._run_rpc_on_handle(handle, "prefix_tree_stats")
            disk_st = res.get("disk_stats")
            with self._lock:
                if int(res.get("chunk_tokens", 0) or 0) > 0:
                    self._prefix_chunk_tokens = int(res["chunk_tokens"])
                self._prefix_tree_count = int(res.get("tree_count", 0) or 0)
                if res.get("has_disk_store") is not None:
                    self._has_disk_store_hint = bool(res["has_disk_store"]) or (self._prefix_disk_dir is not None)
                if isinstance(disk_st, Mapping):
                    self._last_disk_stats = _sanitize_disk_stats(disk_st)
            raw_stats = res.get("stats")
            return dict(raw_stats) if isinstance(raw_stats, Mapping) else {}
        finally:
            self._release_worker_lease(handle, touch_activity=False)

    def _get_prefix_disk_stats_no_spawn(self) -> dict[str, int]:
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is not None:
            try:
                res = self._run_rpc_on_handle(handle, "prefix_tree_stats")
                disk_st = res.get("disk_stats")
                clean = _sanitize_disk_stats(disk_st if isinstance(disk_st, Mapping) else None)
                with self._lock:
                    if clean:
                        self._last_disk_stats = dict(clean)
                    if res.get("has_disk_store") is not None:
                        self._has_disk_store_hint = bool(res["has_disk_store"]) or (self._prefix_disk_dir is not None)
                return clean
            finally:
                self._release_worker_lease(handle, touch_activity=False)
        with self._lock:
            return dict(self._last_disk_stats) if self._last_disk_stats is not None else {}

    def configure_prefix_disk(
        self,
        *,
        prefix_disk_dir: str | Path,
        prefix_disk_budget_mb: int = 2048,
    ) -> bool:
        """Configure persistent `PrefixDiskStore` directory for current and future worker subprocesses."""
        budget_mb = max(0, int(prefix_disk_budget_mb))
        disk_dir_str = str(prefix_disk_dir)
        with self._lock:
            self._prefix_disk_dir = disk_dir_str
            self._prefix_disk_budget_mb = budget_mb
            self._has_disk_store_hint = True
        handle = self._acquire_live_worker_lease_if_ready(touch_activity=False)
        if handle is None:
            return True
        try:
            res = self._run_rpc_on_handle(
                handle,
                "configure_prefix_disk",
                {
                    "prefix_disk_dir": disk_dir_str,
                    "prefix_disk_budget_mb": budget_mb,
                },
            )
            with self._lock:
                if int(res.get("chunk_tokens", 0) or 0) > 0:
                    self._prefix_chunk_tokens = int(res["chunk_tokens"])
                if res.get("has_disk_store") is not None:
                    self._has_disk_store_hint = bool(res["has_disk_store"]) or True
            return bool(res.get("configured", True))
        finally:
            self._release_worker_lease(handle, touch_activity=False)

    # ------------------------------------------------------------------
    # Public inference & streaming API
    # ------------------------------------------------------------------

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> SubprocessGenerationBatchResult:
        """Execute ``engine.generate_batch(prompts, **kwargs)`` inside the isolated worker."""
        handle = self._acquire_worker_lease()
        req_id: int | None = None
        try:
            eff_kwargs = dict(kwargs)
            if session_id is not None:
                eff_kwargs["session_id"] = session_id
            req_id, q = self._register_request(handle)
            self._send_command(
                handle,
                {
                    "id": req_id,
                    "cmd": "generate_batch",
                    "prompts": _json_safe(list(prompts)),
                    "kwargs": _json_safe(eff_kwargs),
                },
            )
            try:
                ev = q.get(timeout=self._request_timeout_sec)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Subprocess worker pid={handle.pid} timed out after {self._request_timeout_sec}s"
                ) from exc

            ev_type = ev.get("event")
            if ev_type == "error":
                raise _reconstruct_worker_error(ev)
            if ev_type != "batch_result":
                raise RuntimeError(f"Unexpected IPC event {ev_type!r} for generate_batch")
            return _deserialize_batch_result(ev["result"])
        finally:
            if req_id is not None:
                self._unregister_request(handle, req_id)
            self._release_worker_lease(handle)

    def iter_generate_stream(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental token/delta dicts from the isolated worker subprocess.

        Pins an active-request lease for the full stream lifetime and sends a ``cancel``
        frame on abrupt client disconnect / generator close so the worker stops promptly.
        """
        handle = self._acquire_worker_lease()
        req_id: int | None = None
        finished_normally = False
        try:
            eff_kwargs = dict(kwargs)
            if session_id is not None:
                eff_kwargs["session_id"] = session_id
            req_id, q = self._register_request(handle)
            self._send_command(
                handle,
                {
                    "id": req_id,
                    "cmd": "stream",
                    "messages": _json_safe(messages),
                    "kwargs": _json_safe(eff_kwargs),
                },
            )
            while True:
                try:
                    ev = q.get(timeout=self._request_timeout_sec)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"Subprocess worker pid={handle.pid} stream timed out after {self._request_timeout_sec}s"
                    ) from exc

                ev_type = ev.get("event")
                if ev_type == "chunk":
                    chunk = ev.get("chunk")
                    if isinstance(chunk, dict):
                        yield chunk
                    elif isinstance(chunk, str):
                        yield {"content": chunk}
                elif ev_type == "stream_end":
                    finished_normally = True
                    break
                elif ev_type == "error":
                    finished_normally = True
                    raise _reconstruct_worker_error(ev)
                else:
                    raise RuntimeError(f"Unexpected IPC stream event {ev_type!r}")
        finally:
            if req_id is not None:
                self._unregister_request(handle, req_id)
                if not finished_normally:
                    self._send_cancel_best_effort(handle, req_id)
            self._release_worker_lease(handle)

    def stream_generate(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Alias for ``iter_generate_stream``."""
        return self.iter_generate_stream(messages, session_id=session_id, **kwargs)

    def generate_chat_stream(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """OpenAI/Anthropic adapter-compatible streaming entrypoint."""
        return self.iter_generate_stream(messages, session_id=session_id, **kwargs)

    def generate_multimodal_batch(
        self,
        prompts: Sequence[Any],
        images_batch: Sequence[Sequence[Any]],
        **kwargs: Any,
    ) -> SubprocessGenerationBatchResult:
        """Execute a multimodal image+text batch inside the isolated worker subprocess."""
        import base64
        import io

        if not self.supports_multimodal:
            raise ValueError(
                "This model/engine does not support multimodal image inputs "
                "(supports_multimodal=False on SubprocessIdleEngineManager)"
            )

        encoded_batch: list[list[str]] = []
        for imgs in images_batch:
            row_b64: list[str] = []
            for img in imgs:
                if isinstance(img, (bytes, bytearray, memoryview)):
                    raw_b = bytes(img)
                elif isinstance(img, (str, Path)):
                    raw_b = Path(img).read_bytes()
                elif hasattr(img, "save"):
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    raw_b = buf.getvalue()
                else:
                    raise ValueError(f"Unsupported image object type for subprocess IPC: {type(img).__name__}")
                row_b64.append(base64.b64encode(raw_b).decode("ascii"))
            encoded_batch.append(row_b64)

        handle = self._acquire_worker_lease()
        req_id: int | None = None
        try:
            req_id, q = self._register_request(handle)
            self._send_command(
                handle,
                {
                    "id": req_id,
                    "cmd": "multimodal_batch",
                    "prompts": _json_safe(list(prompts)),
                    "images_b64_batch": encoded_batch,
                    "kwargs": _json_safe(kwargs),
                },
            )
            try:
                ev = q.get(timeout=self._request_timeout_sec)
            except queue.Empty as exc:
                self._send_cancel_best_effort(handle, req_id)
                raise TimeoutError(
                    f"Subprocess worker pid={handle.pid} multimodal_batch timed out after {self._request_timeout_sec}s"
                ) from exc
            ev_type = ev.get("event")
            if ev_type == "error":
                raise _reconstruct_worker_error(ev)
            if ev_type != "batch_result":
                raise RuntimeError(f"Unexpected IPC event {ev_type!r} for multimodal_batch")
            if isinstance(ev.get("mem"), Mapping):
                with self._lock:
                    if self._worker is handle:
                        handle.worker_mem = dict(ev["mem"])
                        self._last_worker_mem = dict(ev["mem"])
            return _deserialize_batch_result(ev["result"])
        finally:
            if req_id is not None:
                self._unregister_request(handle, req_id)
            self._release_worker_lease(handle, touch_activity=True)

    def embed_request(
        self,
        req: Mapping[str, Any],
        *,
        model_name: str | None = None,
        default_mode: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Execute an OpenAI ``/v1/embeddings`` request inside the isolated worker subprocess."""
        handle = self._acquire_worker_lease()
        try:
            res = self._run_rpc_on_handle(
                handle,
                "embed_request",
                {
                    "req": _json_safe(dict(req)),
                    "model_name": (str(model_name) if model_name is not None else None),
                    "default_mode": (str(default_mode) if default_mode is not None else None),
                },
            )
            status = int(res.get("status", 200))
            payload = res.get("payload")
            return status, (dict(payload) if isinstance(payload, Mapping) else {})
        finally:
            self._release_worker_lease(handle, touch_activity=True)

    def encode_texts(self, texts: Sequence[str], **kwargs: Any) -> Any:
        """Execute ``engine.encode_texts(texts, **kwargs)`` inside the worker with zero-drift float32 IPC."""
        import base64
        import numpy as np

        handle = self._acquire_worker_lease()
        try:
            res = self._run_rpc_on_handle(
                handle,
                "encode_texts",
                {
                    "texts": [str(t) for t in texts],
                    "kwargs": _json_safe(dict(kwargs)),
                },
            )
            shape = tuple(int(d) for d in (res.get("shape") or ()))
            raw_b64 = str(res.get("f32_b64") or "")
            raw_bytes = base64.b64decode(raw_b64.encode("ascii")) if raw_b64 else b""
            arr = np.frombuffer(raw_bytes, dtype="<f4")
            return arr.reshape(shape).copy() if shape else arr.copy()
        finally:
            self._release_worker_lease(handle, touch_activity=True)

    # ------------------------------------------------------------------
    # Idle eviction & shutdown
    # ------------------------------------------------------------------

    def evict_now(self, *, wait_if_busy: bool = False, timeout: float | None = None) -> bool:
        """Evict the live worker subprocess immediately when idle (or after active requests drain)."""
        deadline = (self._clock() + float(timeout)) if timeout is not None else None
        handle_to_evict: _WorkerHandle | None = None

        with self._cv:
            while True:
                if self._state != "READY" or self._worker is None:
                    return False
                if self._active_requests == 0:
                    self._state = "EVICTING"
                    handle_to_evict = self._worker
                    self._worker = None
                    break
                if not wait_if_busy:
                    return False
                if deadline is not None:
                    rem = deadline - self._clock()
                    if rem <= 0.0:
                        return False
                    self._cv.wait(timeout=rem)
                else:
                    self._cv.wait()

        t0 = time.perf_counter()
        self._terminate_worker(handle_to_evict, graceful=True)
        evict_sec = round(time.perf_counter() - t0, 4)
        parent_mem = _snapshot_mem_mb()

        with self._cv:
            self._evict_count += 1
            self._last_evict_sec = evict_sec
            self._last_evict_parent_mem = parent_mem
            if not self._closed:
                self._state = "UNLOADED"
            self._cv.notify_all()
        return True

    def _watchdog_loop(self) -> None:
        while True:
            handle_to_evict: _WorkerHandle | None = None
            with self._cv:
                if self._closed:
                    return
                idle_sec = self._idle_unload_sec
                if idle_sec is None or self._state != "READY" or self._worker is None or self._active_requests > 0:
                    self._cv.wait()
                    continue

                elapsed = self._clock() - self._last_activity_mono
                rem = idle_sec - elapsed
                if rem > 0.0:
                    self._cv.wait(timeout=max(self._watchdog_min_sleep_sec, rem))
                    continue

                self._state = "EVICTING"
                handle_to_evict = self._worker
                self._worker = None

            if handle_to_evict is not None:
                t0 = time.perf_counter()
                self._terminate_worker(handle_to_evict, graceful=True)
                evict_sec = round(time.perf_counter() - t0, 4)
                parent_mem = _snapshot_mem_mb()
                with self._cv:
                    self._evict_count += 1
                    self._last_evict_sec = evict_sec
                    self._last_evict_parent_mem = parent_mem
                    if not self._closed:
                        self._state = "UNLOADED"
                    self._cv.notify_all()

    def close(self, *, timeout: float = 5.0) -> None:
        """Stop the watchdog and cleanly terminate/reap any live worker subprocess (idempotent)."""
        cb = self._atexit_cb
        self._atexit_cb = None
        if cb is not None:
            try:
                atexit.unregister(cb)
            except Exception:
                pass

        handle_to_stop: _WorkerHandle | None = None
        with self._cv:
            if self._closed:
                return
            self._closed = True
            if self._worker is not None and self._state != "EVICTING":
                self._state = "EVICTING"
                handle_to_stop = self._worker
                self._worker = None
            self._cv.notify_all()

        if handle_to_stop is not None:
            self._terminate_worker(handle_to_stop, graceful=(self._active_requests == 0))
            with self._cv:
                self._evict_count += 1
                self._state = "CLOSED"
                self._cv.notify_all()
        else:
            with self._cv:
                if self._state != "EVICTING":
                    self._state = "CLOSED"
                self._cv.notify_all()

        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=timeout)
            self._watchdog_thread = None

    def __enter__(self) -> SubprocessIdleEngineManager:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Subprocess Worker Entrypoint (`python -m fast_shared.idle_evict --worker ...`)
# ---------------------------------------------------------------------------

def _run_worker_main(
    *,
    factory_spec: str,
    factory_kwargs_json: str,
    use_rolling: bool = True,
    max_concurrent_streams: int | None = None,
    prefix_disk_dir: str | None = None,
    prefix_disk_budget_mb: int = 2048,
) -> int:
    # Reserve original stdout solely for marker-prefixed IPC frames so stray prints never corrupt IPC.
    ipc_out = sys.stdout
    sys.stdout = sys.stderr
    ipc_lock = threading.Lock()

    def _emit(payload: Mapping[str, Any]) -> None:
        line = _IPC_MARKER + json.dumps(payload, ensure_ascii=False) + "\n"
        with ipc_lock:
            ipc_out.write(line)
            ipc_out.flush()

    t0 = time.perf_counter()
    try:
        kwargs = json.loads(factory_kwargs_json) if factory_kwargs_json else {}
        if not isinstance(kwargs, dict):
            raise ValueError("--factory-kwargs-json must decode to a JSON object")
        factory_fn = _resolve_factory_spec(factory_spec)
        engine = factory_fn(**kwargs)
        if prefix_disk_dir:
            from fast_shared.server import attach_prefix_disk_store

            attach_prefix_disk_store(
                engine,
                prefix_disk_dir,
                prefix_disk_budget_mb=max(0, int(prefix_disk_budget_mb)),
            )
    except BaseException as exc:
        _emit(
            {
                "event": "startup_error",
                "pid": os.getpid(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return 1

    load_sec = round(time.perf_counter() - t0, 4)

    # Optionally wrap supported rolling slot engines (Gemma-4, Qwen4, Qwen3, GPT-OSS)
    # with ContinuousStreamingDispatcher inside the worker subprocess.
    rolling_dispatcher: Any = None
    engine_lock = threading.Lock()
    tok_lock = threading.Lock()
    if use_rolling:
        from fast_shared.rolling_server import ContinuousStreamingDispatcher, supports_rolling_slot_backend

        if supports_rolling_slot_backend(engine):
            rolling_dispatcher = ContinuousStreamingDispatcher(
                engine,
                max_concurrent_streams=max_concurrent_streams,
                min_free_mem_gib=0.0,
                engine_lock=engine_lock,
            )

    def _prefix_meta() -> dict[str, Any]:
        trees = _discover_local_prefix_trees(engine, rolling_dispatcher)
        ct = int(getattr(trees[0], "chunk_tokens", 256) or 256) if trees else 256
        has_ds = any(getattr(t, "disk_store", None) is not None for t in trees)
        return {
            "count": len(trees),
            "chunk_tokens": ct,
            "has_disk_store": has_ds,
        }

    raw_dim = getattr(engine, "dim", None)
    raw_max_dim = getattr(engine, "max_dim", raw_dim)
    raw_max_seq = getattr(engine, "max_seq_len", None)
    raw_ane_q = getattr(engine, "ane_query_max_len", None)
    _emit(
        {
            "event": "ready",
            "pid": os.getpid(),
            "load_sec": load_sec,
            "model_name": str(getattr(engine, "model_name", "fast-subprocess-engine") or "fast-subprocess-engine"),
            "ane_available": bool(getattr(engine, "ane_available", False)),
            "default_mode": str(getattr(engine, "default_mode", "gpu") or "gpu"),
            "dim": (int(raw_dim) if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) and raw_dim > 0 else None),
            "max_dim": (
                int(raw_max_dim)
                if isinstance(raw_max_dim, int) and not isinstance(raw_max_dim, bool) and raw_max_dim > 0
                else None
            ),
            "max_seq_len": (
                int(raw_max_seq)
                if isinstance(raw_max_seq, int) and not isinstance(raw_max_seq, bool) and raw_max_seq > 0
                else None
            ),
            "ane_query_max_len": (
                int(raw_ane_q)
                if isinstance(raw_ane_q, int) and not isinstance(raw_ane_q, bool) and raw_ane_q > 0
                else None
            ),
            "supports_dimensions": bool(getattr(engine, "supports_dimensions", False)),
            "rolling_enabled": rolling_dispatcher is not None,
            "prefix_tree": _prefix_meta(),
            "has_session_drafters": callable(getattr(engine, "clear_session_drafters", None)),
            "mem": _snapshot_mem_mb(),
        }
    )

    cancel_lock = threading.Lock()
    cancel_events: dict[int, threading.Event] = {}
    worker_threads: list[threading.Thread] = []
    threads_lock = threading.Lock()
    flush_lock = threading.Lock()
    flushed_once = [False]

    def _flush_prefix_trees_once() -> int:
        with flush_lock:
            if flushed_once[0]:
                return 0
            flushed_once[0] = True
            return _flush_engine_prefix_trees(engine, rolling_dispatcher)

    def _register_cancel(req_id: int) -> threading.Event:
        ev = threading.Event()
        with cancel_lock:
            cancel_events[req_id] = ev
        return ev

    def _clear_cancel(req_id: int) -> None:
        with cancel_lock:
            cancel_events.pop(req_id, None)

    def _filter_session_kw(fn: Any, req_kwargs: dict[str, Any]) -> dict[str, Any]:
        if "session_id" in req_kwargs and not _callable_accepts_kwarg(fn, "session_id"):
            out = dict(req_kwargs)
            out.pop("session_id", None)
            return out
        return req_kwargs

    def _prepare_concrete_batch_call(
        fn: Any,
        prompts: list[Any],
        req_kwargs: dict[str, Any],
    ) -> tuple[list[Any], dict[str, Any]]:
        """Filter kwargs and inject `tools` into system prompts when the concrete engine lacks native `tools`."""
        from fast_shared.server import _filter_supported_kwargs, _fn_has_explicit_kwarg

        eff_prompts = list(prompts)
        call_kw = _filter_session_kw(fn, dict(req_kwargs))
        if "fim_suffix" in call_kw and not _fn_has_explicit_kwarg(fn, "fim_suffix"):
            raise ValueError("This model does not support fill-in-the-middle completion")
        raw_tools = call_kw.get("tools")
        if isinstance(raw_tools, list) and raw_tools and not _fn_has_explicit_kwarg(fn, "tools"):
            tool_block = "Available tools (JSON schema):\n" + json.dumps(raw_tools, ensure_ascii=False, sort_keys=True)
            injected: list[Any] = []
            for p in eff_prompts:
                if isinstance(p, list):
                    msgs = [dict(m) if isinstance(m, Mapping) else m for m in p]
                    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
                        msgs[0]["content"] = (msgs[0]["content"] + "\n\n" + tool_block).strip()
                    else:
                        msgs.insert(0, {"role": "system", "content": tool_block})
                    injected.append(msgs)
                else:
                    injected.append(p)
            eff_prompts = injected
            call_kw.pop("tools", None)
        if fn is not None:
            call_kw = _filter_supported_kwargs(fn, call_kw)
        return eff_prompts, call_kw

    def _handle_batch(req_id: int, prompts: list[Any], req_kwargs: dict[str, Any]) -> None:
        try:
            eff_prompts, call_kw = _prepare_concrete_batch_call(
                getattr(engine, "generate_batch", None),
                prompts,
                req_kwargs,
            )
            with engine_lock:
                res = engine.generate_batch(eff_prompts, **call_kw)
            _emit(
                {
                    "event": "batch_result",
                    "id": req_id,
                    "result": _serialize_batch_result(res),
                    "mem": _snapshot_mem_mb(),
                }
            )
        except BaseException as exc:
            _emit(
                {
                    "event": "error",
                    "id": req_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    def _handle_multimodal_batch(
        req_id: int,
        prompts: list[Any],
        images_b64_batch: list[list[str]],
        req_kwargs: dict[str, Any],
    ) -> None:
        import base64
        import io

        try:
            from PIL import Image
            from fast_shared.server import _dispatch_multimodal_engine_batch

            decoded_batch: list[list[Any]] = []
            for row in images_b64_batch:
                imgs: list[Any] = []
                for b64_s in row:
                    raw_b = base64.b64decode(b64_s.encode("ascii"))
                    with Image.open(io.BytesIO(raw_b)) as im:
                        imgs.append(im.convert("RGB"))
                decoded_batch.append(imgs)
            eff_prompts, call_kw = _prepare_concrete_batch_call(
                getattr(engine, "generate_multimodal_batch", None) or getattr(engine, "generate_batch", None),
                prompts,
                req_kwargs,
            )
            with engine_lock:
                res = _dispatch_multimodal_engine_batch(engine, eff_prompts, decoded_batch, call_kw)
            _emit(
                {
                    "event": "batch_result",
                    "id": req_id,
                    "result": _serialize_batch_result(res),
                    "mem": _snapshot_mem_mb(),
                }
            )
        except BaseException as exc:
            _emit(
                {
                    "event": "error",
                    "id": req_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    def _handle_stream(req_id: int, messages: Any, req_kwargs: dict[str, Any]) -> None:
        from fast_shared.cache_usage import READ_FIELDS, WRITE_FIELDS, cache_count

        cancel_ev = _register_cancel(req_id)
        try:
            if rolling_dispatcher is not None:
                gen = rolling_dispatcher.stream_chat(messages, **req_kwargs)
                try:
                    for chunk in gen:
                        if cancel_ev.is_set():
                            break
                        _emit({"event": "chunk", "id": req_id, "chunk": _json_safe(chunk)})
                finally:
                    close_fn = getattr(gen, "close", None)
                    if callable(close_fn):
                        close_fn()
            elif callable(getattr(engine, "generate_chat_stream", None)):
                eff_msgs_list, call_kw = _prepare_concrete_batch_call(
                    getattr(engine, "generate_chat_stream", None),
                    [messages],
                    req_kwargs,
                )
                eff_messages = eff_msgs_list[0]
                with engine_lock:
                    gen = engine.generate_chat_stream(eff_messages, **call_kw)
                    try:
                        for chunk in gen:
                            if cancel_ev.is_set():
                                break
                            if isinstance(chunk, str):
                                payload_chunk: Any = {"content": chunk}
                            elif isinstance(chunk, Mapping):
                                payload_chunk = _json_safe(dict(chunk))
                            else:
                                payload_chunk = _json_safe(
                                    {
                                        k: getattr(chunk, k)
                                        for k in (
                                            "content",
                                            "delta",
                                            "text",
                                            "reasoning",
                                            "tool_calls",
                                            "prompt_tokens",
                                            *READ_FIELDS,
                                            *WRITE_FIELDS,
                                            "completion_tokens",
                                            "finish_reason",
                                        )
                                        if getattr(chunk, k, None) is not None
                                    }
                                )
                            _emit({"event": "chunk", "id": req_id, "chunk": payload_chunk})
                    finally:
                        close_fn = getattr(gen, "close", None)
                        if callable(close_fn):
                            close_fn()
            else:
                eff_prompts, call_kw = _prepare_concrete_batch_call(
                    getattr(engine, "generate_batch", None),
                    [messages],
                    req_kwargs,
                )
                with engine_lock:
                    res = engine.generate_batch(eff_prompts, **call_kw)
                item = res.items[0]
                if not cancel_ev.is_set():
                    chunk_out: dict[str, Any] = {
                        "content": str(getattr(item, "text", "") or ""),
                        "prompt_tokens": int(getattr(item, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(item, "completion_tokens", 0) or 0),
                        "finish_reason": str(getattr(item, "finish_reason", "stop") or "stop"),
                    }
                    for fields in (READ_FIELDS, WRITE_FIELDS):
                        count = cache_count(item, fields)
                        if count is None:
                            count = cache_count(getattr(res, "stats", None), fields)
                        if count is not None:
                            chunk_out[fields[0]] = count
                    reasoning = getattr(item, "reasoning", None)
                    if reasoning:
                        chunk_out["reasoning"] = str(reasoning)
                    tool_calls = getattr(item, "tool_calls", None)
                    if isinstance(tool_calls, list) and tool_calls:
                        chunk_out["tool_calls"] = _json_safe(tool_calls)
                    _emit({"event": "chunk", "id": req_id, "chunk": chunk_out})

            if not cancel_ev.is_set():
                _emit({"event": "stream_end", "id": req_id, "mem": _snapshot_mem_mb()})
        except BaseException as exc:
            if not cancel_ev.is_set():
                _emit(
                    {
                        "event": "error",
                        "id": req_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
        finally:
            _clear_cancel(req_id)

    def _handle_rpc(req_id: int, cmd: str, req: Mapping[str, Any]) -> None:
        try:
            if cmd == "embed_request":
                from fast_shared.server import run_embedding_request

                req_body = dict(req.get("req") or {})
                status, payload = run_embedding_request(
                    engine,
                    req_body,
                    model_name=req.get("model_name"),
                    default_mode=req.get("default_mode"),
                    lock=engine_lock,
                )
                result = {"status": int(status), "payload": payload}
            elif cmd == "encode_texts":
                import base64
                import numpy as np

                texts_in = [str(t) for t in (req.get("texts") or [])]
                raw_kw = dict(req.get("kwargs") or {})
                enc_fn = getattr(engine, "encode_texts", None)
                if not callable(enc_fn):
                    raise TypeError(f"Worker engine {type(engine).__name__} does not implement encode_texts")
                call_kw = {k: v for k, v in raw_kw.items() if _callable_accepts_kwarg(enc_fn, k)}
                with engine_lock:
                    vecs = enc_fn(texts_in, **call_kw)
                arr = np.ascontiguousarray(vecs, dtype="<f4")
                result = {
                    "shape": [int(d) for d in arr.shape],
                    "f32_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
                }
            elif cmd == "encode_prompts":
                from fast_shared.anthropic_api import _encode_engine_prompt_ids

                prompts_in = list(req.get("prompts") or [])
                enc_kw = dict(req.get("kwargs") or {})
                encoded: list[list[int] | None] = []
                with tok_lock:
                    for p in prompts_in:
                        if isinstance(p, list):
                            ids = _encode_engine_prompt_ids(engine, p, enc_kw)
                            encoded.append([int(t) for t in ids] if ids is not None else None)
                        else:
                            encode_prompts_fn = getattr(engine, "encode_prompts", None)
                            ids_one: list[int] | None = None
                            if callable(encode_prompts_fn):
                                try:
                                    b_ids = encode_prompts_fn([p])
                                    if isinstance(b_ids, Sequence) and b_ids:
                                        ids_one = [int(t) for t in b_ids[0]]
                                except Exception:
                                    ids_one = None
                            if ids_one is None:
                                tok = getattr(engine, "tokenizer", None)
                                enc_fn = getattr(tok, "encode", None) if tok is not None else None
                                if callable(enc_fn):
                                    raw = enc_fn(str(p))
                                    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                                        ids_one = [int(t) for t in raw]
                            encoded.append(ids_one)
                result: dict[str, Any] = {"prompt_ids": encoded}
            elif cmd == "pin_tokens":
                trees = _discover_local_prefix_trees(engine, rolling_dispatcher)
                toks = [int(t) for t in (req.get("tokens") or ())]
                bp_raw = req.get("breakpoint_tokens")
                bp_toks = int(bp_raw) if bp_raw is not None else None
                cc = req.get("cache_control")
                sid = req.get("session_id")
                pslot = req.get("pin_slot")
                outcomes_out: list[dict[str, Any]] = []
                for tree in trees:
                    pin_fn = getattr(tree, "pin_tokens", None)
                    if not callable(pin_fn):
                        continue
                    call_kw: dict[str, Any] = {
                        "breakpoint_tokens": bp_toks,
                        "cache_control": cc,
                    }
                    if sid is not None and _callable_accepts_kwarg(pin_fn, "session_id"):
                        call_kw["session_id"] = str(sid)
                    if pslot is not None and _callable_accepts_kwarg(pin_fn, "pin_slot"):
                        call_kw["pin_slot"] = str(pslot)
                    out = pin_fn(toks, **call_kw)
                    outcomes_out.append(
                        {
                            "admitted": bool(getattr(out, "admitted", False)),
                            "key": getattr(out, "key", None),
                            "pinned_bytes_held": int(getattr(out, "pinned_bytes_held", 0) or 0),
                            "pin_byte_budget": int(getattr(out, "pin_byte_budget", 0) or 0),
                            "demoted_keys": [str(k) for k in (getattr(out, "demoted_keys", ()) or ())],
                            "reason": str(getattr(out, "reason", "ok") or "ok"),
                        }
                    )
                meta = _prefix_meta()
                result = {
                    "outcomes": outcomes_out,
                    "tree_count": meta["count"],
                    "chunk_tokens": meta["chunk_tokens"],
                    "has_disk_store": meta["has_disk_store"],
                }
            elif cmd == "pin_session":
                trees = _discover_local_prefix_trees(engine, rolling_dispatcher)
                toks_or_key = req.get("tokens_or_key")
                pinned_flag = bool(req.get("pinned", True))
                any_pinned = False
                for tree in trees:
                    ps_fn = getattr(tree, "pin_session", None)
                    if callable(ps_fn):
                        if bool(ps_fn(toks_or_key, pinned=pinned_flag)):
                            any_pinned = True
                result = {"pinned": any_pinned, "tree_count": len(trees)}
            elif cmd == "release_session":
                trees = _discover_local_prefix_trees(engine, rolling_dispatcher)
                sid = str(req.get("session_id") or "")
                evict_flag = bool(req.get("evict", False))
                total_rel = 0
                for tree in trees:
                    rel_fn = getattr(tree, "release_session", None)
                    if callable(rel_fn):
                        total_rel += int(rel_fn(sid, evict=evict_flag) or 0)
                if not trees:
                    eng_rel = getattr(engine, "release_session", None)
                    if callable(eng_rel):
                        if _callable_accepts_kwarg(eng_rel, "evict"):
                            total_rel += int(eng_rel(sid, evict=evict_flag) or 0)
                        else:
                            total_rel += int(eng_rel(sid) or 0)
                result = {"released_entries": total_rel, "tree_count": len(trees)}
            elif cmd == "clear_session_drafters":
                clear_fn = getattr(engine, "clear_session_drafters", None)
                cleared = 0
                if callable(clear_fn):
                    sid_raw = req.get("session_id")
                    cleared = int(clear_fn(sid_raw) if sid_raw is not None else clear_fn() or 0)
                result = {"drafters_cleared": cleared}
            elif cmd == "flush_to_disk":
                result = {"flushed_segments": _flush_engine_prefix_trees(engine, rolling_dispatcher)}
            elif cmd == "configure_prefix_disk":
                from fast_shared.server import attach_prefix_disk_store

                d_dir = req.get("prefix_disk_dir")
                d_budget = max(0, int(req.get("prefix_disk_budget_mb", 2048) or 0))
                if d_dir:
                    attach_prefix_disk_store(engine, str(d_dir), prefix_disk_budget_mb=d_budget)
                meta = _prefix_meta()
                result = {
                    "configured": bool(d_dir),
                    "tree_count": meta["count"],
                    "chunk_tokens": meta["chunk_tokens"],
                    "has_disk_store": meta["has_disk_store"],
                }
            elif cmd == "clear_prefix_cache":
                with engine_lock:
                    clear = getattr(engine, "clear_prefix_cache", None)
                    if not callable(clear):
                        raise ValueError("Engine does not implement cache eviction")
                    freed = clear(clear_disk=bool(req.get("clear_disk")))
                result = {"freed_bytes": int(freed)}
            elif cmd == "prefix_tree_stats":
                trees = _discover_local_prefix_trees(engine, rolling_dispatcher)
                meta = _prefix_meta()
                agg_stats: dict[str, Any] = {}
                if len(trees) == 1 and callable(getattr(trees[0], "stats", None)):
                    raw_s = trees[0].stats()
                    if isinstance(raw_s, Mapping):
                        agg_stats = _json_safe(dict(raw_s))
                elif len(trees) > 1:
                    sum_keys = (
                        "node_count",
                        "snapshot_count",
                        "bytes_held",
                        "byte_budget",
                        "hits",
                        "misses",
                        "reused_tokens",
                        "evicted_nodes",
                        "reclaimed_nodes",
                        "reclaimable_nodes",
                        "reclaimable_bytes",
                        "pinned_keys_count",
                        "pinned_nodes_count",
                        "pinned_bytes_held",
                        "pin_byte_budget",
                        "pin_admissions",
                        "pin_rejections",
                        "pin_demotions",
                        "pin_expirations",
                        "pin_supersessions",
                        "session_pin_slots_count",
                        "disk_entries",
                        "disk_snapshot_entries",
                        "disk_bytes_held",
                        "disk_byte_budget",
                        "disk_hits",
                        "disk_misses",
                        "disk_evictions",
                        "disk_corruptions",
                        "disk_writes",
                        "disk_admission_rejects",
                        "disk_reclaimable_entries",
                        "disk_reclaimable_bytes",
                        "disk_session_reclaimed",
                        "written_bytes",
                        "read_bytes",
                    )
                    for t in trees:
                        st_fn = getattr(t, "stats", None)
                        if not callable(st_fn):
                            continue
                        st = st_fn()
                        if not isinstance(st, Mapping):
                            continue
                        for k in sum_keys:
                            if k in st and isinstance(st[k], (int, float)) and not isinstance(st[k], bool):
                                agg_stats[k] = int(agg_stats.get(k, 0)) + int(st[k])
                    agg_stats["chunk_tokens"] = meta["chunk_tokens"]

                disk_totals: dict[str, int] = {}
                seen_ds: set[int] = set()
                for t in trees:
                    ds = getattr(t, "disk_store", None)
                    if ds is None or id(ds) in seen_ds or not callable(getattr(ds, "stats", None)):
                        continue
                    seen_ds.add(id(ds))
                    clean_ds = _sanitize_disk_stats(ds.stats())
                    for dk, dv in clean_ds.items():
                        disk_totals[dk] = disk_totals.get(dk, 0) + dv
                agg_stats.update(disk_totals)
                result = {
                    "tree_count": meta["count"],
                    "chunk_tokens": meta["chunk_tokens"],
                    "has_disk_store": meta["has_disk_store"],
                    "stats": agg_stats,
                    "disk_stats": (disk_totals if seen_ds else None),
                }
            else:
                raise ValueError(f"Unknown RPC command: {cmd!r}")

            _emit({"event": "rpc_result", "id": req_id, "result": result, "mem": _snapshot_mem_mb()})
        except BaseException as exc:
            _emit(
                {
                    "event": "error",
                    "id": req_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    def _spawn_req_thread(target: Callable[..., None], args: tuple[Any, ...]) -> None:
        t = threading.Thread(target=target, args=args, daemon=True)
        with threads_lock:
            worker_threads[:] = [wt for wt in worker_threads if wt.is_alive()]
            worker_threads.append(t)
        t.start()

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            cmd = req.get("cmd")
            req_id = int(req.get("id", 0))

            if cmd == "shutdown":
                with cancel_lock:
                    for ev in cancel_events.values():
                        ev.set()
                if rolling_dispatcher is not None:
                    try:
                        rolling_dispatcher.close()
                    except Exception:
                        pass
                    rolling_dispatcher = None
                flushed = _flush_prefix_trees_once()
                _emit({"event": "bye", "id": req_id, "pid": os.getpid(), "flushed_segments": flushed})
                return 0
            if cmd == "ping":
                _emit({"event": "pong", "id": req_id, "pid": os.getpid(), "mem": _snapshot_mem_mb()})
            elif cmd == "cancel":
                with cancel_lock:
                    ev = cancel_events.get(req_id)
                if ev is not None:
                    ev.set()
            elif cmd == "generate_batch":
                _spawn_req_thread(
                    _handle_batch,
                    (req_id, list(req.get("prompts") or []), dict(req.get("kwargs") or {})),
                )
            elif cmd == "multimodal_batch":
                _spawn_req_thread(
                    _handle_multimodal_batch,
                    (
                        req_id,
                        list(req.get("prompts") or []),
                        list(req.get("images_b64_batch") or []),
                        dict(req.get("kwargs") or {}),
                    ),
                )
            elif cmd == "stream":
                _spawn_req_thread(
                    _handle_stream,
                    (req_id, req.get("messages"), dict(req.get("kwargs") or {})),
                )
            elif cmd in (
                "embed_request",
                "encode_texts",
                "encode_prompts",
                "pin_tokens",
                "pin_session",
                "release_session",
                "clear_session_drafters",
                "flush_to_disk",
                "configure_prefix_disk",
                "prefix_tree_stats",
                "clear_prefix_cache",
            ):
                _spawn_req_thread(_handle_rpc, (req_id, str(cmd), req))
            else:
                _emit(
                    {
                        "event": "error",
                        "id": req_id,
                        "error_type": "ValueError",
                        "error": f"Unknown worker command: {cmd!r}",
                    }
                )
        return 0
    finally:
        with cancel_lock:
            for ev in cancel_events.values():
                ev.set()
        if rolling_dispatcher is not None:
            try:
                rolling_dispatcher.close()
            except Exception:
                pass
            rolling_dispatcher = None
        _flush_prefix_trees_once()
        close_fn = getattr(engine, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated subprocess engine worker for fast_shared.idle_evict."
    )
    parser.add_argument("--worker", action="store_true", help="Run as an isolated IPC worker subprocess.")
    parser.add_argument(
        "--factory",
        type=str,
        required=True,
        help="Dotted callable spec 'module.path:qualname' that builds the engine instance.",
    )
    parser.add_argument(
        "--factory-kwargs-json",
        type=str,
        default="{}",
        help="JSON object of keyword arguments passed to --factory.",
    )
    parser.add_argument(
        "--no-rolling",
        action="store_true",
        help="Disable ContinuousStreamingDispatcher wrapping inside the worker subprocess.",
    )
    parser.add_argument(
        "--max-concurrent-streams",
        type=int,
        default=None,
        help="Optional concurrent streaming slot cap for rolling workers.",
    )
    parser.add_argument(
        "--prefix-disk-dir",
        type=str,
        default=None,
        help="Optional PrefixDiskStore directory mounted inside the worker subprocess.",
    )
    parser.add_argument(
        "--prefix-disk-budget-mb",
        type=int,
        default=2048,
        help="Optional PrefixDiskStore disk byte budget in MiB (default: 2048).",
    )
    args = parser.parse_args(argv)
    if not args.worker:
        parser.error("Direct CLI invocation requires --worker")
    return _run_worker_main(
        factory_spec=args.factory,
        factory_kwargs_json=args.factory_kwargs_json,
        use_rolling=(not args.no_rolling),
        max_concurrent_streams=args.max_concurrent_streams,
        prefix_disk_dir=args.prefix_disk_dir,
        prefix_disk_budget_mb=args.prefix_disk_budget_mb,
    )


__all__ = [
    "CapacityExhaustedError",
    "LifecycleState",
    "SubprocessGenerationBatchResult",
    "SubprocessGenerationItem",
    "SubprocessIdleEngineManager",
    "WorkerCrashError",
    "WorkerStartupError",
    "main",
]


if __name__ == "__main__":
    _rc = main()
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.flush()
        except Exception:
            pass
    # All prefix trees have been flushed to disk and `engine.close()` has completed;
    # bypass slow `Py_FinalizeEx` module teardown so XNU reclaims the task & Metal heap in <5 ms.
    os._exit(int(_rc))
