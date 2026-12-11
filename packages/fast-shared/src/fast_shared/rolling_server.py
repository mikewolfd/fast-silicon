"""Clean-room Concurrent Multi-Stream Continuous-Rolling SSE Dispatcher with SALT UMA Admission.

Scratch-only pre-PROMOTE implementation for ticket ``fs-sgzx``.
Designed as a drop-in companion to ``fast_shared.server`` (``OpenAIChatAdapter``,
``ChatMicroBatcher``, ``ManagedHTTPServer``, ``iter_chat_sse_events``) without modifying
any production package files pre-PROMOTE.

Key design guarantees:
- Single GPU worker thread steps active streaming slots concurrently via slot-indexed
  rolling primitives (e.g. ``FastGemma4Model.prefill_slots_lazy_lg`` +
  ``forward_decode_step_slot``, or any pluggable step-callback / ``run_decode_rolling``
  hook) instead of holding a global mutex until one streaming client completes.
- Non-streaming ``ChatMicroBatcher`` remains completely intact and coordinates with the
  streaming worker via per-step lock acquisition rather than per-stream mutex holding.
- Immediate slot release on client disconnect, broken pipe, or generator close
  (zero zombie slots, zero wasted decode steps, zero cross-client token bleed).
- SALT (arXiv:2612.11196v1) fail-fast admission control bounded by safe hardware slot
  ceilings (``B <= 8`` dense, ``B <= 4`` 256E MoE on 24 GiB) and live UMA headroom
  checks, returning clean HTTP ``429`` + ``Retry-After`` before swap or OOM collapse.
- Low-overhead ``B=1`` fast path (persistent reusable slot cache, zero coalescing delay,
  single-row decode dispatch).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Protocol
import uuid

import numpy as np

from fast_shared.bench import (
    DeviceMemoryGuard,
    InsufficientUmaHeadroomError,
    check_uma_headroom,
    clear_mlx_arena,
    read_host_free_mem_gib,
)
from fast_shared.grammar import (
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    gather_topk_stats_mlx,
    try_sample_topk_row,
)
from fast_shared.hw_check import host_phys_memory_gib
from fast_shared.prefix_tree import ROOT_KEY, chain_key
from fast_shared.server import (
    DEFAULT_MAX_BODY_BYTES,
    JsonHTTPHandler,
    ManagedHTTPServer,
    OpenAIChatAdapter,
    _pop_openai_response_headers,
    _set_openai_response_headers,
    attach_prefix_disk_store,
    dispatch_delete_session_http,
    get_engine_lock,
    iter_chat_sse_events,
)

# Kill-list / hardware ceiling constants (apple-silicon-ml-optimizer Rows 45 & 74)
DEFAULT_MAX_STREAMS_DENSE_24GB: int = 8
DEFAULT_MAX_STREAMS_MOE256_24GB: int = 4
DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB: int = 2
DEFAULT_MAX_STREAMS_GDN_24GB: int = 4
DEFAULT_MAX_STREAMS_DENSE_48GB: int = 8
DEFAULT_MAX_STREAMS_MOE256_48GB: int = 8
DEFAULT_MAX_STREAMS_GDN_48GB: int = 4
DEFAULT_MIN_FREE_MEM_GIB: float = 1.0
DEFAULT_RETRY_AFTER_SEC: int = 2
DEFAULT_SLOT_DOC_CAP: int = 4096
DEFAULT_PREFILL_LEN_GROUP_DELTA: int = 48
DEFAULT_RADIXFLOW_MAX_SKIPS: int = 4

_REPEAT_4GRAM_MIN_HITS: int = 4
_REPEAT_4GRAM_MIN_HITS_CONSTRAINED: int = 5


def detect_engine_profile(engine: Any) -> dict[str, Any]:
    """Inspect an engine/model safely to classify dense vs MoE/256E and hybrid GDN state traits."""
    model = getattr(engine, "model", None)
    model_name = str(getattr(engine, "model_name", "") or "").lower()
    cfg = getattr(model, "cfg", getattr(model, "config", None)) if model is not None else None

    num_experts = int(
        getattr(model, "num_experts", 0)
        or getattr(cfg, "num_experts", 0)
        or getattr(cfg, "num_routed_experts", 0)
        or 0
    )
    factory_str = str(getattr(engine, "_factory", "") or "").lower()
    is_gpt_oss = bool(
        "gpt-oss" in model_name
        or "gpt_oss" in model_name
        or "fast_gpt_oss" in factory_str
        or (
            model is not None
            and callable(getattr(model, "make_b1_cache", None))
            and callable(getattr(model, "forward_b1", None))
        )
    )
    enable_moe = bool(
        getattr(model, "enable_moe", False)
        or num_experts > 1
        or is_gpt_oss
        or (model is None and "fast_qwen4" in factory_str)
    )
    is_moe_256e = bool(
        num_experts >= 128
        or ("qwen4" in model_name and ("35b" in model_name or "256" in model_name or enable_moe))
        or (model is None and "fast_qwen4" in factory_str)
        or ("26b-a4b" in model_name and num_experts >= 128)
    )
    model_layers = getattr(model, "layers", None) if model is not None else None
    has_linear_layers = bool(
        isinstance(model_layers, Sequence)
        and any(bool(getattr(ly, "is_linear", False)) for ly in model_layers[:8])
    )
    is_gdn = bool(
        getattr(engine, "gdn_state_mode", None) is not None
        or has_linear_layers
        or int(getattr(cfg, "linear_key_head_dim", 0) or 0) > 0
        or (
            model is not None
            and callable(getattr(model, "make_rolling_cache", None))
            and callable(getattr(model, "forward_streams", None))
        )
        or "qwen3" in model_name
        or "qwen4" in model_name
        or "fast_qwen3" in factory_str
        or "fast_qwen4" in factory_str
    )
    return {
        "model_name": getattr(engine, "model_name", "fast-chat"),
        "enable_moe": enable_moe,
        "num_experts": num_experts,
        "is_moe_256e": is_moe_256e,
        "is_gdn": is_gdn,
        "is_gpt_oss": is_gpt_oss,
    }


def resolve_safe_max_concurrent_streams(
    requested: int | None = None,
    *,
    host_ram_gib: float | None = None,
    is_moe_256e: bool = False,
    is_gdn: bool = False,
    is_moe: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Clamp concurrent streaming slots strictly to Apple Silicon safe UMA ceilings.

    Enforces dead-ends-registry Rows 7, 17, 45, 74 and SALT (arXiv:2612.11196v1):
    - ``256E`` MoE: default ``2`` on <= 24 GiB (ceiling ``4``), default ``4`` on 48+ GiB (ceiling ``8``).
    - Hybrid GDN / non-256E MoE (Qwen3.5, GPT-OSS): default ``4`` on 24/48 GiB (ceiling ``4`` on 24 GiB, ``8`` on 48+ GiB).
    - Dense pure-attention (Gemma-4): default ``8`` (ceiling ``8`` on <= 24 GiB, ``16`` on 48+ GiB).
    - Recommends ``int8_ef4`` GDN state mode whenever ``is_gdn`` and ``eff_b >= 8``.
    """
    ram_gib = float(host_ram_gib) if host_ram_gib is not None else float(host_phys_memory_gib(default=0.0))
    is_24gb_or_less = 0.0 < ram_gib <= 24.5

    if is_moe_256e:
        if is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_24GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB
        else:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_48GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_24GB
    elif is_gdn or is_moe:
        if is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_GDN_24GB
            default_b = DEFAULT_MAX_STREAMS_GDN_24GB
        else:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_48GB
            default_b = DEFAULT_MAX_STREAMS_GDN_48GB
    else:
        if is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_DENSE_24GB
            default_b = DEFAULT_MAX_STREAMS_DENSE_24GB
        else:
            ceiling = 16
            default_b = DEFAULT_MAX_STREAMS_DENSE_48GB

    if requested is None:
        eff_b = default_b
        clamped = False
    else:
        req_i = int(requested)
        if req_i < 1:
            raise ValueError(f"max_concurrent_streams must be >= 1, got {requested!r}")
        eff_b = min(req_i, ceiling)
        clamped = eff_b < req_i

    policy: dict[str, Any] = {
        "host_ram_gib": round(ram_gib, 2),
        "is_24gb_tier": is_24gb_or_less,
        "is_moe_256e": bool(is_moe_256e),
        "is_moe": bool(is_moe or is_moe_256e),
        "is_gdn": bool(is_gdn),
        "ceiling": ceiling,
        "default_max_concurrent_streams": default_b,
        "effective_max_concurrent_streams": eff_b,
        "clamped": clamped,
    }
    if is_gdn and eff_b >= 8:
        policy["recommended_gdn_state_mode"] = "int8_ef4"
    return eff_b, policy


resolve_rolling_slot_policy = resolve_safe_max_concurrent_streams


class StreamAdmissionRejectedError(RuntimeError):
    """SALT fail-fast overload rejection mapped to HTTP ``429`` + ``Retry-After``."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        active_streams: int = 0,
        max_concurrent_streams: int = 0,
        available_gib: float | None = None,
        required_gib: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code: int = 429
        self.reason: str = str(reason)
        self.retry_after_sec: int = max(1, int(retry_after_sec))
        self.active_streams: int = int(active_streams)
        self.max_concurrent_streams: int = int(max_concurrent_streams)
        self.available_gib: float | None = available_gib
        self.required_gib: float | None = required_gib

    def to_openai_error(self) -> dict[str, Any]:
        return {
            "error": {
                "message": str(self),
                "type": "rate_limit_error",
                "code": "server_overloaded",
                "reason": self.reason,
                "retry_after_sec": self.retry_after_sec,
                "active_streams": self.active_streams,
                "max_concurrent_streams": self.max_concurrent_streams,
            }
        }

    def to_anthropic_error(self) -> dict[str, Any]:
        return {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": str(self),
            },
        }


@dataclass
class SaltAdmissionTicket:
    """Single-use admission lease held for the lifetime of one streaming slot."""

    controller: SaltAdmissionController
    ticket_id: int
    available_gib_at_admit: float | None = None
    _released: bool = field(default=False, init=False)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.controller._release_ticket(self.ticket_id)


class SaltAdmissionController:
    """SALT (arXiv:2612.11196v1) fail-fast admission gate for UMA-bounded concurrent SSE serving.

    Rejects excess concurrent requests immediately with ``StreamAdmissionRejectedError``
    (HTTP 429 + ``Retry-After``) instead of queuing unbounded sessions into KV-cache
    thrash or macOS swap collapse.
    """

    def __init__(
        self,
        *,
        max_concurrent_streams: int = DEFAULT_MAX_STREAMS_DENSE_24GB,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float = 0.0,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
    ) -> None:
        if int(max_concurrent_streams) < 1:
            raise ValueError(f"max_concurrent_streams must be >= 1, got {max_concurrent_streams!r}")
        if not math.isfinite(float(min_free_mem_gib)) or float(min_free_mem_gib) < 0.0:
            raise ValueError(f"min_free_mem_gib must be finite and >= 0, got {min_free_mem_gib!r}")
        if not math.isfinite(float(per_stream_mem_gib)) or float(per_stream_mem_gib) < 0.0:
            raise ValueError(f"per_stream_mem_gib must be finite and >= 0, got {per_stream_mem_gib!r}")
        self.max_concurrent_streams: int = int(max_concurrent_streams)
        self.min_free_mem_gib: float = float(min_free_mem_gib)
        self.per_stream_mem_gib: float = float(per_stream_mem_gib)
        self.retry_after_sec: int = max(1, int(retry_after_sec))
        self._free_mem_reader = free_mem_reader or read_host_free_mem_gib
        self._memory_guard = memory_guard

        self._lock = threading.Lock()
        self._in_flight: int = 0
        self._next_ticket_id: int = 1
        self._peak_in_flight: int = 0
        self._admitted_total: int = 0
        self._rejected_slots_total: int = 0
        self._rejected_uma_total: int = 0
        self._rejected_guard_total: int = 0

    def try_admit(self, *, label: str = "rolling_sse_stream") -> SaltAdmissionTicket:
        with self._lock:
            if self._in_flight >= self.max_concurrent_streams:
                self._rejected_slots_total += 1
                raise StreamAdmissionRejectedError(
                    f"Server at concurrent stream capacity ({self._in_flight}/{self.max_concurrent_streams}); "
                    f"retry after {self.retry_after_sec}s.",
                    reason="max_concurrent_streams_reached",
                    retry_after_sec=self.retry_after_sec,
                    active_streams=self._in_flight,
                    max_concurrent_streams=self.max_concurrent_streams,
                )

            if self._memory_guard is not None:
                _snap, refusal = self._memory_guard.check()
                if refusal is not None:
                    self._rejected_guard_total += 1
                    raise StreamAdmissionRejectedError(
                        f"SALT Metal working-set guard refused stream: {refusal}",
                        reason="device_memory_guard",
                        retry_after_sec=self.retry_after_sec,
                        active_streams=self._in_flight,
                        max_concurrent_streams=self.max_concurrent_streams,
                    )

            required_gib = self.min_free_mem_gib + (self._in_flight + 1) * self.per_stream_mem_gib
            avail_gib: float | None = None
            if required_gib > 0.0:
                try:
                    avail_gib = check_uma_headroom(
                        required_gib,
                        label=label,
                        reader=self._free_mem_reader,
                    )
                except InsufficientUmaHeadroomError as exc:
                    self._rejected_uma_total += 1
                    raise StreamAdmissionRejectedError(
                        f"SALT UMA admission refused stream: available={exc.available_gib:.2f} GiB < "
                        f"required={exc.required_gib:.2f} GiB (active={self._in_flight}/{self.max_concurrent_streams}); "
                        f"retry after {self.retry_after_sec}s.",
                        reason="uma_headroom_exhausted",
                        retry_after_sec=self.retry_after_sec,
                        active_streams=self._in_flight,
                        max_concurrent_streams=self.max_concurrent_streams,
                        available_gib=exc.available_gib,
                        required_gib=exc.required_gib,
                    ) from exc

            self._in_flight += 1
            if self._in_flight > self._peak_in_flight:
                self._peak_in_flight = self._in_flight
            self._admitted_total += 1
            tid = self._next_ticket_id
            self._next_ticket_id += 1
            return SaltAdmissionTicket(controller=self, ticket_id=tid, available_gib_at_admit=avail_gib)

    def _release_ticket(self, _ticket_id: int) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self._in_flight,
                "max_concurrent_streams": self.max_concurrent_streams,
                "peak_in_flight": self._peak_in_flight,
                "admitted_total": self._admitted_total,
                "rejected_slots_total": self._rejected_slots_total,
                "rejected_uma_total": self._rejected_uma_total,
                "rejected_guard_total": self._rejected_guard_total,
                "rejected_total": (
                    self._rejected_slots_total + self._rejected_uma_total + self._rejected_guard_total
                ),
                "min_free_mem_gib": self.min_free_mem_gib,
                "per_stream_mem_gib": self.per_stream_mem_gib,
                "retry_after_sec": self.retry_after_sec,
            }


def flush_utf8_delta(
    decode_fn: Callable[[Sequence[int]], str],
    token_ids: Sequence[int],
    emitted_chars: int,
    *,
    final: bool = False,
) -> tuple[str, int]:
    """Decode token history incrementally while holding back incomplete trailing UTF-8 sequences."""
    if not token_ids:
        return "", emitted_chars
    decoded = str(decode_fn(token_ids))
    if not final and decoded.endswith("\ufffd"):
        trimmed = decoded.rstrip("\ufffd")
        if len(trimmed) > emitted_chars:
            return trimmed[emitted_chars:], len(trimmed)
        return "", emitted_chars
    if len(decoded) > emitted_chars:
        return decoded[emitted_chars:], len(decoded)
    return "", emitted_chars


@dataclass
class PreparedStreamRequest:
    """Backend-prepared per-request payload passed from intake to a physical rolling slot."""

    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    prompt_tokens: int
    grammar: Any = None
    matcher: Any = None
    upfront_tokens: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SlotStepOutput:
    """Incremental emission produced for one slot by a single prefill or decode step."""

    delta_text: str = ""
    token_ids: tuple[int, ...] = ()
    done: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_text: str = ""
    reused_tokens: int = 0


class RollingSlotBackend(Protocol):
    """Pluggable backend protocol driving continuous-rolling multi-slot prefill and decode steps."""

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        ...

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        ...

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        ...

    def release_slot(self, slot_id: int) -> None:
        ...

    def reset_cache(self) -> None:
        ...


@dataclass
class _Gemma4SlotState:
    req: PreparedStreamRequest
    offset: int = 0
    gen_toks: list[int] = field(default_factory=list)
    pending_input: collections.deque[int] = field(default_factory=collections.deque)
    emitted_chars: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    done: bool = False
    finish_reason: str | None = None
    reused_tokens: int = 0


class Gemma4RollingSlotBackend:
    """Zero-copy continuous-rolling slot backend driving ``FastGemma4Engine`` / ``FastGemma4Model``.

    Uses a persistent reusable ``make_slot_cache(batch_size=max_slots)`` with ``l_sys=0``
    so each concurrent client owns an isolated physical slot ``s in [0, max_slots)`` with
    exact per-slot ``off_b``, per-slot sampling parameters, and immediate slot reuse on
    completion or client disconnect.

    Composes ``engine.prefix_tree`` (RAM + optional ``PrefixDiskStore`` L2 SSD) directly
    into each slot's private KV rows before suffix prefill so concurrent multi-turn clients
    with identical OR distinct prefixes get both full ``PrefixTree`` reuse and continuous
    rolling SSE batching with zero cross-client KV corruption.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        kv_i8: bool | None = None,
        repeat_4gram_breaker: bool = True,
        use_prefix_tree: bool = True,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = engine.tokenizer
        self.max_slots = max(1, int(max_slots))
        self._doc_cap_full = max(256, int(doc_cap_full))
        self._kv_i8 = (
            bool(kv_i8)
            if kv_i8 is not None
            else (
                bool(engine.resolve_call_kv_i8(has_schema=False))
                if callable(getattr(engine, "resolve_call_kv_i8", None))
                else False
            )
        )
        self._repeat_4gram_breaker = bool(repeat_4gram_breaker)
        self._use_prefix_tree = bool(use_prefix_tree)
        self._tok_lock = threading.Lock()
        self._cache: dict[str, Any] | None = None
        self._empty_pkv: dict[str, Any] | None = None
        self._slots: dict[int, _Gemma4SlotState] = {}

        # PrefixTree composition telemetry
        self.prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.prefix_reused_tokens_total: int = 0
        self.prefix_inserted_chunks_total: int = 0

        self._in_toks_np = np.empty((self.max_slots, 1), dtype=np.int32)
        self._offs_np = np.empty(self.max_slots, dtype=np.int32)
        self._slots_np = np.empty(self.max_slots, dtype=np.int32)

        self._stop_token_ids: frozenset[int] = frozenset(getattr(self.tokenizer, "stop_token_ids", (1, 106, 50)))
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 2))
        self._new_to_old = self.model.new_to_old
        self._old_to_new = getattr(self.model, "old_to_new", None)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None) if self._use_prefix_tree else None

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "gemma4",
            "use_prefix_tree": self._use_prefix_tree,
            "prefix_hits_total": self.prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_reused_tokens_total": self.prefix_reused_tokens_total,
            "prefix_inserted_chunks_total": self.prefix_inserted_chunks_total,
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _ensure_slot_cache(self, required_cap: int) -> dict[str, Any]:
        need_cap = max(self._doc_cap_full, int(required_cap))
        if self._cache is not None and int(self._cache.get("doc_cap_full", 0)) >= need_cap:
            return self._cache

        if self._empty_pkv is None:
            self._empty_pkv = self.model.prefill_prefix([])

        win_sz = int(getattr(self.model, "window_size", 512) or 512)
        min_swa = 1 << (max(512, win_sz) - 1).bit_length()
        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        new_cache = self.model.make_slot_cache(
            self._empty_pkv,
            batch_size=self.max_slots,
            doc_cap_full=new_cap,
            swa_ring_cap=min_swa,
            kv_i8=self._kv_i8,
        )

        # Preserve any active slots if we dynamically grew the cache capacity mid-flight.
        if self._cache is not None and self._slots:
            old_layers = self._cache["layers"]
            new_layers = new_cache["layers"]
            live_ids = sorted(self._slots.keys())
            is_np = bool(new_layers) and isinstance(new_layers[0]["v"], np.ndarray)
            if is_np:
                s_idx_np = np.array(live_ids, dtype=np.int32)
                for old_c, new_c in zip(old_layers, new_layers):
                    copy_len = min(int(old_c["cap"]), int(new_c["cap"]))
                    if new_c.get("v_only", False):
                        new_c["v"][s_idx_np, :copy_len] = old_c["v"][s_idx_np, :copy_len]
                    else:
                        new_c["k"][s_idx_np, :copy_len] = old_c["k"][s_idx_np, :copy_len]
                        new_c["v"][s_idx_np, :copy_len] = old_c["v"][s_idx_np, :copy_len]
            else:
                import mlx.core as mx

                s_idx = mx.array(live_ids, dtype=mx.int32)
                eval_bufs: list[mx.array] = []
                for old_c, new_c in zip(old_layers, new_layers):
                    copy_len = min(int(old_c["cap"]), int(new_c["cap"]))
                    if new_c.get("v_only", False):
                        new_c["v"][s_idx, :copy_len] = old_c["v"][s_idx, :copy_len]
                        eval_bufs.append(new_c["v"])
                        if "v_s" in new_c and "v_s" in old_c:
                            new_c["v_s"][s_idx, :copy_len] = old_c["v_s"][s_idx, :copy_len]
                            eval_bufs.append(new_c["v_s"])
                    else:
                        new_c["k"][s_idx, :copy_len] = old_c["k"][s_idx, :copy_len]
                        new_c["v"][s_idx, :copy_len] = old_c["v"][s_idx, :copy_len]
                        eval_bufs.extend((new_c["k"], new_c["v"]))
                        if "k_s" in new_c and "k_s" in old_c:
                            new_c["k_s"][s_idx, :copy_len] = old_c["k_s"][s_idx, :copy_len]
                            new_c["v_s"][s_idx, :copy_len] = old_c["v_s"][s_idx, :copy_len]
                            eval_bufs.extend((new_c["k_s"], new_c["v_s"]))
                if eval_bufs:
                    mx.eval(*eval_bufs)

        self._cache = new_cache
        self._doc_cap_full = new_cap
        return new_cache

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"Invalid temperature={temperature!r}")
        if not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"Invalid top_p={top_p!r}")

        system_prompt = kwargs.get("system_prompt")
        use_chat_template = bool(kwargs.get("use_chat_template", True))
        enable_thinking = bool(kwargs.get("enable_thinking", False))
        json_schema = kwargs.get("json_schema")
        whitespace_flexible = kwargs.get("whitespace_flexible")
        max_whitespace_run = kwargs.get("max_whitespace_run")

        with self._tok_lock:
            encoded = self.engine.encode_prompts(
                [messages],
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
            )[0]
            grammar = None
            matcher = None
            upfront: list[int] = []
            if json_schema is not None and callable(getattr(self.engine, "get_grammar", None)):
                grammar = self.engine.get_grammar(
                    json_schema,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                )
                matcher = grammar.new_matcher()
                upfront = list(getattr(grammar, "upfront_ff", ()))

        raw_prompt = [int(t) for t in encoded]
        if not raw_prompt and not upfront:
            raw_prompt = [self._bos_id]
        prompt_tokens = len(raw_prompt)
        full_prompt = raw_prompt + upfront
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        if "radixflow_prefix_key" in kwargs and kwargs["radixflow_prefix_key"]:
            extra["radixflow_prefix_key"] = str(kwargs["radixflow_prefix_key"])
        return PreparedStreamRequest(
            prompt_ids=full_prompt,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=prompt_tokens,
            grammar=grammar,
            matcher=matcher,
            upfront_tokens=upfront,
            extra=extra,
        )

    def _repeat_penalties(self, st: _Gemma4SlotState) -> dict[int, float]:
        if not self._repeat_4gram_breaker or len(st.gen_toks) < 8:
            return {}
        min_hits = _REPEAT_4GRAM_MIN_HITS_CONSTRAINED if st.req.grammar is not None else _REPEAT_4GRAM_MIN_HITS
        return compute_loop_breaker_penalties(
            st.gen_toks,
            min_prior_hits=min_hits,
            stop_token_ids=self._stop_token_ids,
            decode_fn=self._decode_ids,
        )

    def _consume_token(self, st: _Gemma4SlotState, orig_id: int) -> SlotStepOutput:
        emitted_ids: list[int] = []
        g = st.req.grammar
        m = st.req.matcher

        if g is None:
            if orig_id in self._stop_token_ids:
                st.done = True
                st.finish_reason = "stop"
            else:
                st.gen_toks.append(orig_id)
                emitted_ids.append(orig_id)
                if len(st.gen_toks) >= st.req.max_tokens:
                    st.done = True
                    st.finish_reason = "length"
                else:
                    st.pending_input.append(orig_id)
        else:
            st.gen_toks.append(orig_id)
            emitted_ids.append(orig_id)
            if m.is_stopped() and m.is_accepting():
                st.done = True
                st.finish_reason = "stop"
            else:
                st.pending_input.append(orig_id)
                ff = m.compute_ff_tokens()
                if ff:
                    m.consume_tokens(ff)
                    st.gen_toks.extend(ff)
                    emitted_ids.extend(int(t) for t in ff)
                    if m.is_stopped() and m.is_accepting():
                        st.done = True
                        st.finish_reason = "stop"
                    else:
                        st.pending_input.extend(int(t) for t in ff)
                if not st.done and len(st.gen_toks) >= st.req.max_tokens:
                    st.done = True
                    st.finish_reason = "stop" if (m.is_stopped() and m.is_accepting()) else "length"

        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=tuple(emitted_ids),
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
        )

    def _sample_outputs(
        self,
        slot_ids: Sequence[int],
        x_in: Any,
        am_mx: Any,
    ) -> dict[int, SlotStepOutput]:
        is_np = isinstance(am_mx, np.ndarray)
        if not is_np:
            import mlx.core as mx

            mx.eval(am_mx)
        am_list = [int(v) for v in am_mx.tolist()]
        bad = [slot_ids[r] for r, v in enumerate(am_list) if v < 0]
        if bad:
            raise FloatingPointError(f"NaN logits detected in Gemma4RollingSlotBackend for slots {bad}")

        out: dict[int, SlotStepOutput] = {}
        need_logits_rows: list[tuple[int, int, _Gemma4SlotState, int, dict[int, float]]] = []

        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            am_j = am_list[r]
            oid = int(self._new_to_old[am_j])
            pen = self._repeat_penalties(st) if oid not in self._stop_token_ids else {}

            if st.req.temperature > 0.0:
                need_logits_rows.append((r, sid, st, am_j, pen))
                continue

            if st.req.grammar is None:
                if pen and oid in pen:
                    need_logits_rows.append((r, sid, st, am_j, pen))
                else:
                    out[sid] = self._consume_token(st, oid)
                continue

            m = st.req.matcher
            if (not pen or oid not in pen) and m.try_consume_tokens([oid]) == 1:
                out[sid] = self._consume_token(st, oid)
            else:
                need_logits_rows.append((r, sid, st, am_j, pen))

        if need_logits_rows:
            import mlx.core as mx
            from fast_gemma4.grammar import sample_unconstrained
            from fast_gemma4.speculative import _pick_valid_token_safe
            fb_rows = mx.array([x[0] for x in need_logits_rows], dtype=mx.int32)
            x_fb = x_in[fb_rows]
            lg_fb = self.model._apply_lm_head(x_fb, apply_softcap=True)

            # Fast top-k MLX sampling path for unconstrained temperature > 0 without repeat penalties.
            all_unconstrained_sampled = all(
                st.req.grammar is None and st.req.temperature > 0.0 and not pen
                for _, _, st, _, pen in need_logits_rows
            )
            if all_unconstrained_sampled and len({st.req.temperature for _, _, st, _, _ in need_logits_rows}) == 1:
                temp_shared = need_logits_rows[0][2].req.temperature
                lg_2d = lg_fb[:, 0, :]
                ti_arr, tv_arr, lse_arr = gather_topk_stats_mlx(lg_2d, temperature=temp_shared, top_k=128)
                fallback_sub: list[int] = []
                for k_i, (_, sid, st, _am_j, _pen) in enumerate(need_logits_rows):
                    picked = try_sample_topk_row(
                        ti_arr[k_i],
                        tv_arr[k_i],
                        float(lse_arr[k_i]),
                        self._new_to_old,
                        temperature=st.req.temperature,
                        top_p=st.req.top_p,
                        rng=st.rng,
                    )
                    if picked is not None and picked >= 0:
                        out[sid] = self._consume_token(st, int(picked))
                    else:
                        fallback_sub.append(k_i)
                if not fallback_sub:
                    return out
                need_logits_rows = [need_logits_rows[k_i] for k_i in fallback_sub]
                lg_fb = lg_fb[mx.array(fallback_sub, dtype=mx.int32)]
                x_fb = x_fb[mx.array(fallback_sub, dtype=mx.int32)]

            mx.eval(lg_fb)
            lg_np = np.asarray(lg_fb[:, 0, :].astype(mx.float32))
            for k_i, (_, sid, st, am_j, pen) in enumerate(need_logits_rows):
                row_lg = lg_np[k_i]
                if pen:
                    row_lg, am_j = apply_loop_breaker_penalties_1d(row_lg, pen, self._old_to_new)
                if st.req.grammar is None:
                    if st.req.temperature > 0.0:
                        oid = sample_unconstrained(
                            row_lg,
                            self._new_to_old,
                            am_j,
                            temperature=st.req.temperature,
                            top_p=st.req.top_p,
                            rng=st.rng,
                        )
                    else:
                        oid = int(self._new_to_old[am_j])
                    out[sid] = self._consume_token(st, oid)
                else:
                    m = st.req.matcher
                    oid, _ = _pick_valid_token_safe(
                        st.req.grammar,
                        self.model,
                        m,
                        row_lg,
                        am_j,
                        x_row_mx=x_fb[k_i, 0],
                        temperature=st.req.temperature,
                        top_p=st.req.top_p,
                        rng=st.rng,
                    )
                    m.consume_token(oid)
                    out[sid] = self._consume_token(st, oid)

        return out

    def _build_pkv_from_chunks(
        self,
        chunks: Sequence[Any],
        total_tokens: int,
        n_kv_layers: int,
    ) -> dict[str, Any]:
        """Materialize `(k_sys, v_sys)` lists from matched `PrefixTree` chunks (MLX or NumPy)."""
        if len(chunks) == 1:
            ch0 = chunks[0]
            k_list = [ch0[i][0] for i in range(n_kv_layers)]
            v_list = [ch0[i][1] for i in range(n_kv_layers)]
            return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}
        sample_v = chunks[0][0][1]
        if isinstance(sample_v, np.ndarray):
            k_list = [np.concatenate([ch[i][0] for ch in chunks], axis=0) for i in range(n_kv_layers)]
            v_list = [np.concatenate([ch[i][1] for ch in chunks], axis=0) for i in range(n_kv_layers)]
            return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}
        import mlx.core as mx

        k_list = [mx.concatenate([ch[i][0] for ch in chunks], axis=0) for i in range(n_kv_layers)]
        v_list = [mx.concatenate([ch[i][1] for ch in chunks], axis=0) for i in range(n_kv_layers)]
        mx.eval(*k_list, *v_list)  # guard: allow-eval (materialize PrefixTree match for slot scatter)
        return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}

    def _scatter_pkv_into_slot(
        self,
        cache: dict[str, Any],
        sid: int,
        pkv: Mapping[str, Any],
    ) -> int:
        """Copy prefix KV `(k_sys, v_sys)` of length `l_sys` directly into isolated slot row `sid`."""
        total_len = int(pkv.get("l_sys", 0) or 0)
        if total_len <= 0:
            return 0
        k_sys_l = pkv["k_sys"]
        v_sys_l = pkv["v_sys"]
        doc_layers = cache["layers"]
        n_layers = min(len(doc_layers), len(v_sys_l))
        if n_layers <= 0:
            return 0

        use_kv_i8 = bool(cache.get("kv_i8", self._kv_i8))
        is_numpy = isinstance(doc_layers[0]["v"], np.ndarray)

        def _align_shape(arr: Any, dst_ndim: int) -> Any:
            if dst_ndim == 4 and arr.ndim == 2:
                return arr.reshape(arr.shape[0], 1, arr.shape[1])
            if dst_ndim == 3 and arr.ndim == 3:
                return arr.reshape(arr.shape[0], arr.shape[2])
            return arr

        if is_numpy:
            for i in range(n_layers):
                c = doc_layers[i]
                dst_ndim = c["v"].ndim
                v_arr = _align_shape(np.asarray(v_sys_l[i][:total_len]), dst_ndim)
                k_arr = _align_shape(np.asarray(k_sys_l[i][:total_len]), dst_ndim)
                if c.get("ring", False):
                    cap = int(c["cap"])
                    lo = max(0, total_len - cap)
                    ring_pos = np.arange(lo, total_len, dtype=np.int32) & (cap - 1)
                    if not c.get("v_only", False) and c.get("k") is not None:
                        c["k"][sid, ring_pos] = k_arr[lo:total_len]
                    c["v"][sid, ring_pos] = v_arr[lo:total_len]
                else:
                    if not c.get("v_only", False) and c.get("k") is not None:
                        c["k"][sid, :total_len] = k_arr
                    c["v"][sid, :total_len] = v_arr
            return total_len

        import mlx.core as mx

        quantize_kv_pair_i8: Any = None
        quantize_v_only_i8: Any = None
        if use_kv_i8:
            from fast_gemma4.kernels import (
                quantize_kv_pair_i8 as _qkv_i8,
                quantize_v_only_i8 as _qv_i8,
            )

            quantize_kv_pair_i8 = _qkv_i8
            quantize_v_only_i8 = _qv_i8

        eval_bufs: list[Any] = []
        for i in range(n_layers):
            c = doc_layers[i]
            dst_ndim = c["v"].ndim
            is_ring = bool(c.get("ring", False))
            is_v_only = bool(c.get("v_only", False))
            k_raw = k_sys_l[i]
            v_raw = v_sys_l[i]
            if isinstance(k_raw, np.ndarray):
                k_raw = mx.array(k_raw)
            if isinstance(v_raw, np.ndarray):
                v_raw = mx.array(v_raw)
            if is_ring:
                cap = int(c["cap"])
                lo = max(0, total_len - cap)
                ring_pos = mx.arange(lo, total_len, dtype=mx.int32) & (cap - 1)
                k_sl = _align_shape(k_raw[lo:total_len], dst_ndim)
                v_sl = _align_shape(v_raw[lo:total_len], dst_ndim)
                if use_kv_i8 and "k_s" in c and quantize_kv_pair_i8 is not None:
                    kq, ks, vq, vs = quantize_kv_pair_i8(
                        mx.contiguous(k_sl.astype(mx.bfloat16))[None],
                        mx.contiguous(v_sl.astype(mx.bfloat16))[None],
                    )
                    c["k"][sid, ring_pos] = kq[0]
                    c["k_s"][sid, ring_pos] = ks[0]
                    c["v"][sid, ring_pos] = vq[0]
                    c["v_s"][sid, ring_pos] = vs[0]
                    eval_bufs.extend((c["k"], c["k_s"], c["v"], c["v_s"]))
                else:
                    c["k"][sid, ring_pos] = k_sl.astype(c["k"].dtype)
                    c["v"][sid, ring_pos] = v_sl.astype(c["v"].dtype)
                    eval_bufs.extend((c["k"], c["v"]))
            elif is_v_only:
                v_sl = _align_shape(v_raw[:total_len], dst_ndim)
                if use_kv_i8 and "v_s" in c and quantize_v_only_i8 is not None:
                    vq, vs = quantize_v_only_i8(mx.contiguous(v_sl.astype(mx.bfloat16))[None])
                    c["v"][sid, :total_len] = vq[0]
                    c["v_s"][sid, :total_len] = vs[0]
                    eval_bufs.extend((c["v"], c["v_s"]))
                else:
                    c["v"][sid, :total_len] = v_sl.astype(c["v"].dtype)
                    eval_bufs.append(c["v"])
            else:
                k_sl = _align_shape(k_raw[:total_len], dst_ndim)
                v_sl = _align_shape(v_raw[:total_len], dst_ndim)
                if use_kv_i8 and "k_s" in c and quantize_kv_pair_i8 is not None:
                    kq, ks, vq, vs = quantize_kv_pair_i8(
                        mx.contiguous(k_sl.astype(mx.bfloat16))[None],
                        mx.contiguous(v_sl.astype(mx.bfloat16))[None],
                    )
                    c["k"][sid, :total_len] = kq[0]
                    c["k_s"][sid, :total_len] = ks[0]
                    c["v"][sid, :total_len] = vq[0]
                    c["v_s"][sid, :total_len] = vs[0]
                    eval_bufs.extend((c["k"], c["k_s"], c["v"], c["v_s"]))
                else:
                    c["k"][sid, :total_len] = k_sl.astype(c["k"].dtype)
                    c["v"][sid, :total_len] = v_sl.astype(c["v"].dtype)
                    eval_bufs.extend((c["k"], c["v"]))

        if eval_bufs:
            mx.eval(*eval_bufs)  # guard: allow-eval (commit restored prefix KV to isolated slot)
        return total_len

    def _resolve_prefix_into_slots(
        self,
        active_prefill: Sequence[tuple[int, PreparedStreamRequest]],
        cache: dict[str, Any],
    ) -> tuple[dict[int, int], dict[int, int]]:
        """Match/populate `engine.prefix_tree` (RAM + L2 disk) and scatter prefix KV into each slot.

        Returns `(start_s0_by_slot, reused_tokens_by_slot)`. Never consumes the final prompt
        token so every slot retains `>= 1` token for suffix prefill + `LastTok` sampling.
        """
        start_s0_by_slot: dict[int, int] = {sid: 0 for sid, _ in active_prefill}
        reused_by_slot: dict[int, int] = {sid: 0 for sid, _ in active_prefill}

        ptree = self.prefix_tree
        if ptree is None:
            return start_s0_by_slot, reused_by_slot
        ct = int(getattr(ptree, "chunk_tokens", 0) or 0)
        budget = int(getattr(ptree, "byte_budget", 0) or 0)
        if ct <= 0 or budget <= 0:
            return start_s0_by_slot, reused_by_slot
        if not callable(getattr(self.model, "_prefill_early14_slot_groups", None)):
            return start_s0_by_slot, reused_by_slot

        n_kv_layers = int(getattr(self.model, "first_kv_shared", len(cache.get("layers", ()))))
        has_extend = callable(getattr(self.model, "extend_prefix_kv", None))

        # Count duplicate first-chunk sightings within this co-prefill wave so >=2 concurrent
        # clients sharing a cold prefix immediately pass 2-hit admission on the first wave.
        first_chunk_counts: dict[str, int] = {}
        for _, req in active_prefill:
            if len(req.prompt_ids) - 1 >= ct:
                fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                first_chunk_counts[fk] = first_chunk_counts.get(fk, 0) + 1

        for sid, req in active_prefill:
            ids_list = req.prompt_ids
            limit = ((len(ids_list) - 1) // ct) * ct
            if limit < ct:
                continue

            session_id = req.extra.get("session_id")
            match = ptree.match(ids_list, limit=limit, needs_snapshot=False)

            def _make_publish_cb(
                start_parent: str | None,
                *,
                _ids: list[int] = ids_list,
                _sid: str | None = session_id,
            ) -> Callable[[int, int, Sequence[Any], Sequence[Any]], None]:
                state: dict[str, Any] = {"parent": start_parent, "stopped": False}

                def _on_chunk(s0: int, s1: int, k_sys_l: Sequence[Any], v_sys_l: Sequence[Any]) -> None:
                    if state["stopped"] or (s1 - s0) != ct or (s0 % ct) != 0:
                        return
                    depth = s1 // ct
                    is_np = isinstance(v_sys_l[0], np.ndarray)
                    chunk_layers: list[tuple[Any, Any]] = []
                    if is_np:
                        for li in range(n_kv_layers):
                            kc = np.ascontiguousarray(k_sys_l[li][s0:s1])
                            vc = np.ascontiguousarray(v_sys_l[li][s0:s1])
                            chunk_layers.append((kc, vc))
                    else:
                        import mlx.core as mx

                        eval_bufs: list[Any] = []
                        for li in range(n_kv_layers):
                            kc = mx.contiguous(k_sys_l[li][s0:s1])
                            vc = mx.contiguous(v_sys_l[li][s0:s1])
                            chunk_layers.append((kc, vc))
                            eval_bufs.extend((kc, vc))
                        if eval_bufs:
                            mx.eval(*eval_bufs)  # guard: allow-eval (detach PrefixTree chunk)
                    new_key = ptree.insert(
                        parent=state["parent"],
                        tokens=_ids[s0:s1],
                        depth=depth,
                        chunk=tuple(chunk_layers),
                        session_id=_sid,
                    )
                    if new_key is None:
                        state["stopped"] = True
                    else:
                        state["parent"] = new_key
                        self.prefix_inserted_chunks_total += 1

                return _on_chunk

            if not match.is_empty:
                ptree.record(match, restored=True, count_for_circuit_breaker=True)
                reused = int(match.reused_tokens)
                self.prefix_hits_total += 1
                self.prefix_reused_tokens_total += reused
                parent_pkv = self._build_pkv_from_chunks(match.chunks, reused, n_kv_layers)
                if reused >= limit or not has_extend or not ptree.should_write_snapshots("auto"):
                    self._scatter_pkv_into_slot(cache, sid, parent_pkv)
                    start_s0_by_slot[sid] = reused
                    reused_by_slot[sid] = reused
                else:
                    publish_cb = _make_publish_cb(match.keys[-1])
                    pkv = self.model.extend_prefix_kv(
                        ids_list[:limit],
                        parent_pkv=parent_pkv,
                        chunk_sz=ct,
                        on_chunk=publish_cb,
                    )
                    self._scatter_pkv_into_slot(cache, sid, pkv)
                    start_s0_by_slot[sid] = int(pkv.get("l_sys", limit))
                    reused_by_slot[sid] = reused
                continue

            # Cold miss: check admission policy (respecting disk-pinned 1-hit bypass & wave sightings)
            fkey = chain_key(ROOT_KEY, ids_list[:ct])
            sightings = max(1, first_chunk_counts.get(fkey, 1))
            pds = getattr(ptree, "disk_store", None)
            if pds is not None and callable(getattr(pds, "is_pinned", None)) and pds.is_pinned(fkey):
                should_write = bool(
                    ptree.admit_prefix(ids_list, profile="auto", sightings=sightings, admission_min_hits=1)
                )
            else:
                should_write = bool(ptree.admit_prefix(ids_list, profile="auto", sightings=sightings))
            ptree.record(
                match,
                restored=False,
                count_for_circuit_breaker=(
                    should_write or ptree.circuit_breaker_open or ptree.admission_min_hits <= 1
                ),
            )
            self.prefix_misses_total += 1
            if should_write and has_extend:
                publish_cb = _make_publish_cb(None)
                pkv = self.model.extend_prefix_kv(
                    ids_list[:limit],
                    parent_pkv=None,
                    chunk_sz=ct,
                    on_chunk=publish_cb,
                )
                self._scatter_pkv_into_slot(cache, sid, pkv)
                start_s0_by_slot[sid] = int(pkv.get("l_sys", limit))
                reused_by_slot[sid] = 0

        return start_s0_by_slot, reused_by_slot

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}

        out: dict[int, SlotStepOutput] = {}
        active_prefill: list[tuple[int, PreparedStreamRequest]] = []

        for sid, req in slot_requests:
            st = _Gemma4SlotState(
                req=req,
                gen_toks=list(req.upfront_tokens[: req.max_tokens] if req.max_tokens > 0 else []),
                rng=np.random.default_rng(req.seed),
            )
            self._slots[sid] = st
            if req.max_tokens <= 0 or len(st.gen_toks) >= req.max_tokens:
                st.done = True
                st.finish_reason = "length" if req.max_tokens <= 0 else (
                    "stop" if (req.matcher is not None and req.matcher.is_stopped() and req.matcher.is_accepting()) else "length"
                )
                delta_txt, st.emitted_chars = flush_utf8_delta(
                    self._decode_ids, st.gen_toks, st.emitted_chars, final=True
                )
                out[sid] = SlotStepOutput(
                    delta_text=delta_txt,
                    token_ids=tuple(st.gen_toks),
                    done=True,
                    finish_reason=st.finish_reason,
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=len(st.gen_toks),
                )
            else:
                active_prefill.append((sid, req))

        if not active_prefill:
            return out

        max_need = max(len(req.prompt_ids) + req.max_tokens + 64 for _, req in active_prefill)
        cache = self._ensure_slot_cache(max_need)
        target_slots = [sid for sid, _ in active_prefill]
        sub_sufs = [req.prompt_ids for _, req in active_prefill]

        start_s0_by_slot, reused_by_slot = self._resolve_prefix_into_slots(active_prefill, cache)
        any_prefix_loaded = any(s0 > 0 for s0 in start_s0_by_slot.values())

        if not any_prefix_loaded:
            x_in, am_mx, next_offs = self.model.prefill_slots_lazy_lg(
                sub_sufs,
                target_slots,
                cache,
                group_size=min(8, len(target_slots)),
                return_logits=False,
                async_eval=False,
            )
            for r, sid in enumerate(target_slots):
                self._slots[sid].offset = int(next_offs[r])
                self._slots[sid].reused_tokens = int(reused_by_slot.get(sid, 0))
        else:
            # Prefill only uncached suffixes `[start_s0, L - 1)` grouped by `start_s0`,
            # then run one batched `LastTok` decode step across all admitted slots.
            by_start: dict[int, list[tuple[int, list[int]]]] = {}
            for sid, req in active_prefill:
                s0 = int(start_s0_by_slot.get(sid, 0))
                if len(req.prompt_ids) - 1 > s0:
                    by_start.setdefault(s0, []).append((sid, req.prompt_ids))
            for s0, pairs in by_start.items():
                grp_sids = [p[0] for p in pairs]
                grp_sufs = [p[1] for p in pairs]
                self.model._prefill_early14_slot_groups(
                    grp_sufs,
                    grp_sids,
                    cache,
                    group_size=min(8, len(grp_sids)),
                    start_s0=s0,
                )

            is_numpy_cache = bool(cache.get("layers")) and isinstance(cache["layers"][0]["v"], np.ndarray)
            if is_numpy_cache:
                last_toks: Any = np.array([[req.prompt_ids[-1]] for _, req in active_prefill], dtype=np.int32)
                last_off: Any = np.array([len(req.prompt_ids) - 1 for _, req in active_prefill], dtype=np.int32)
                slot_idx: Any = np.array(target_slots, dtype=np.int32)
                x_in, am_mx = self.model.forward_decode_step_slot(
                    last_toks, cache, last_off, slot_idx, n_keep=len(target_slots), return_logits=False
                )
            else:
                import mlx.core as mx

                last_toks = mx.array([req.prompt_ids[-1] for _, req in active_prefill], dtype=mx.int32)[:, None]
                last_off = mx.array([len(req.prompt_ids) - 1 for _, req in active_prefill], dtype=mx.int32)
                slot_idx = mx.array(target_slots, dtype=mx.int32)
                x_in, am_mx = self.model.forward_decode_step_slot(
                    last_toks, cache, last_off, slot_idx, n_keep=len(target_slots), return_logits=False
                )
                mx.eval(x_in, am_mx)  # guard: allow-eval (complete prefix-reused slot prefill)

            for sid, req in active_prefill:
                self._slots[sid].offset = len(req.prompt_ids)
                self._slots[sid].reused_tokens = int(reused_by_slot.get(sid, 0))

        step_out = self._sample_outputs(target_slots, x_in, am_mx)
        for sid, s_out in step_out.items():
            s_out.reused_tokens = int(reused_by_slot.get(sid, 0))
        out.update(step_out)
        return out

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        assert self._cache is not None
        is_np = bool(self._cache.get("layers")) and isinstance(self._cache["layers"][0]["v"], np.ndarray)
        mx_mod: Any = None
        if not is_np:
            import mlx.core as mx_mod  # noqa: PLC0415

        # Partition into slots needing a sampled next token vs slots draining multi-token FF queues.
        samp_slots: list[int] = []
        ff_slots: list[int] = []
        for sid in active_slot_ids:
            st = self._slots[sid]
            if len(st.pending_input) <= 1:
                samp_slots.append(sid)
            else:
                ff_slots.append(sid)

        ordered = samp_slots + ff_slots
        b_act = len(ordered)
        b_samp = len(samp_slots)

        # Single-client B=1 fast path: skip numpy packing when only 1 active slot.
        if b_act == 1:
            sid = ordered[0]
            st = self._slots[sid]
            tok_id = st.pending_input.popleft()
            off_val = st.offset
            st.offset = off_val + 1
            if is_np:
                toks_mx: Any = np.array([[tok_id]], dtype=np.int32)
                off_mx: Any = np.array([off_val], dtype=np.int32)
                slot_mx: Any = np.array([sid], dtype=np.int32)
            else:
                toks_mx = mx_mod.array([[tok_id]], dtype=mx_mod.int32)
                off_mx = mx_mod.array([off_val], dtype=mx_mod.int32)
                slot_mx = mx_mod.array([sid], dtype=mx_mod.int32)
            if b_samp == 0:
                self.model.forward_early14_slot(toks_mx, self._cache, off_mx, slot_mx)
                return {}
            x_in, am_mx = self.model.forward_decode_step_slot(
                toks_mx, self._cache, off_mx, slot_mx, n_keep=1, return_logits=False
            )
            return self._sample_outputs([sid], x_in, am_mx)

        if b_samp == 0:
            for r, sid in enumerate(ff_slots):
                st = self._slots[sid]
                self._in_toks_np[r, 0] = st.pending_input.popleft()
                self._offs_np[r] = st.offset
                self._slots_np[r] = sid
                st.offset += 1
            if is_np:
                self.model.forward_early14_slot(
                    self._in_toks_np[:b_act].copy(),
                    self._cache,
                    self._offs_np[:b_act].copy(),
                    self._slots_np[:b_act].copy(),
                )
            else:
                self.model.forward_early14_slot(
                    mx_mod.array(self._in_toks_np[:b_act]),
                    self._cache,
                    mx_mod.array(self._offs_np[:b_act]),
                    mx_mod.array(self._slots_np[:b_act]),
                )
            return {}

        for r, sid in enumerate(ordered):
            st = self._slots[sid]
            self._in_toks_np[r, 0] = st.pending_input.popleft()
            self._offs_np[r] = st.offset
            self._slots_np[r] = sid
            st.offset += 1

        if is_np:
            x_in, am_mx = self.model.forward_decode_step_slot(
                self._in_toks_np[:b_act].copy(),
                self._cache,
                self._offs_np[:b_act].copy(),
                self._slots_np[:b_act].copy(),
                n_keep=b_samp,
                return_logits=False,
            )
        else:
            x_in, am_mx = self.model.forward_decode_step_slot(
                mx_mod.array(self._in_toks_np[:b_act]),
                self._cache,
                mx_mod.array(self._offs_np[:b_act]),
                mx_mod.array(self._slots_np[:b_act]),
                n_keep=b_samp,
                return_logits=False,
            )
        return self._sample_outputs(samp_slots, x_in, am_mx)

    def release_slot(self, slot_id: int) -> None:
        self._slots.pop(int(slot_id), None)

    def reset_cache(self) -> None:
        self._slots.clear()
        self._cache = None
        self._empty_pkv = None
        clear_mlx_arena(0)


class CallbackRollingSlotBackend:
    """Adapter wrapping pluggable step callbacks or ``run_decode_rolling`` hooks into ``RollingSlotBackend``."""

    def __init__(
        self,
        *,
        prepare_fn: Callable[..., PreparedStreamRequest],
        prefill_fn: Callable[[Sequence[tuple[int, PreparedStreamRequest]]], dict[int, SlotStepOutput]],
        decode_step_fn: Callable[[Sequence[int]], dict[int, SlotStepOutput]],
        release_fn: Callable[[int], None] | None = None,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self._prepare_fn = prepare_fn
        self._prefill_fn = prefill_fn
        self._decode_step_fn = decode_step_fn
        self._release_fn = release_fn
        self._reset_fn = reset_fn

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        return self._prepare_fn(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            kwargs=kwargs,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        return self._prefill_fn(slot_requests)

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        return self._decode_step_fn(active_slot_ids)

    def release_slot(self, slot_id: int) -> None:
        if self._release_fn is not None:
            self._release_fn(slot_id)

    def reset_cache(self) -> None:
        if self._reset_fn is not None:
            self._reset_fn()


def _sample_next_token_np(
    row_logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Pure-NumPy greedy/top-p token sampler shared by Qwen3/Qwen4/GPT-OSS rolling backends."""
    lg = np.asarray(row_logits, dtype=np.float32).reshape(-1)
    if lg.size == 0:
        raise ValueError("Empty logits vector during rolling token sampling")
    if float(temperature) <= 0.0:
        return int(np.argmax(lg))
    scaled = lg / float(temperature)
    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    p_sum = float(np.sum(probs))
    if not math.isfinite(p_sum) or p_sum <= 0.0:
        return int(np.argmax(lg))
    probs = probs / p_sum
    tp = float(top_p)
    if 0.0 < tp < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, tp, side="left")) + 1
        cutoff = max(1, min(cutoff, int(order.size)))
        keep_idx = order[:cutoff]
        keep_p = probs[keep_idx]
        keep_p = keep_p / float(np.sum(keep_p))
        return int(rng.choice(keep_idx, p=keep_p))
    return int(rng.choice(lg.size, p=probs))


def _encode_messages_for_rolling(
    engine: Any,
    messages: Sequence[dict[str, Any]] | str,
    *,
    kwargs: Mapping[str, Any],
    tok_lock: threading.Lock,
) -> list[int]:
    """Encode chat messages or raw prompt strings across Qwen3/Qwen4/GPT-OSS/mock engines."""
    system_prompt = kwargs.get("system_prompt")
    use_chat_template = bool(kwargs.get("use_chat_template", True))
    enable_thinking = bool(kwargs.get("enable_thinking", False))
    tools = kwargs.get("tools")

    with tok_lock:
        if isinstance(messages, str):
            enc_prompts = getattr(engine, "encode_prompts", None)
            if callable(enc_prompts):
                try:
                    batch = enc_prompts([messages], use_chat_template=False)
                    if batch:
                        return [int(t) for t in batch[0]]
                except TypeError:
                    batch = enc_prompts([messages])
                    if batch:
                        return [int(t) for t in batch[0]]
            tok = getattr(engine, "tokenizer", None)
            if tok is not None and callable(getattr(tok, "encode", None)):
                return [int(t) for t in tok.encode(messages)]
            raise TypeError(f"Engine {type(engine).__name__} cannot encode string prompt")

        msg_list = [dict(m) for m in messages]
        enc_prompts = getattr(engine, "encode_prompts", None)
        if callable(enc_prompts):
            try:
                batch = enc_prompts(
                    [msg_list],
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                batch = enc_prompts([msg_list])
            if batch:
                return [int(t) for t in batch[0]]

        chat_enc = getattr(engine, "chat_encoder", None)
        render_fn = getattr(chat_enc, "render_tokens", None) if chat_enc is not None else None
        if callable(render_fn):
            try:
                ids = render_fn(
                    msg_list,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                ids = render_fn(msg_list)
            return [int(t) for t in ids]

        tok = getattr(engine, "tokenizer", None)
        if tok is not None:
            enc_chat = getattr(tok, "encode_chat", None)
            if callable(enc_chat):
                try:
                    ids = enc_chat(msg_list, system_prompt=system_prompt, enable_thinking=enable_thinking)
                except TypeError:
                    ids = enc_chat(msg_list)
                return [int(t) for t in ids]
            apply_tpl = getattr(tok, "apply_chat_template", None)
            if callable(apply_tpl):
                try:
                    ids = apply_tpl(
                        msg_list,
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    ids = apply_tpl(msg_list, tokenize=True)
                return [int(t) for t in ids]
            if callable(getattr(tok, "encode", None)):
                joined = "\n".join(str(m.get("content", "")) for m in msg_list)
                return [int(t) for t in tok.encode(joined)]

    raise TypeError(f"Engine {type(engine).__name__} exposes no supported tokenizer/encoder")


def _extract_radixflow_prefix_key(
    prompt_ids: Sequence[int],
    engine: Any | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> str | None:
    """Compute canonical chunk-aligned prefix key for RadixFlow producer-consumer tracking."""
    if extra is not None:
        explicit = extra.get("radixflow_prefix_key")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
    ptree = getattr(engine, "prefix_tree", None) if engine is not None else None
    ct = int(getattr(ptree, "chunk_tokens", 256) or 256)
    if ct <= 0 or len(prompt_ids) < ct:
        return None
    return chain_key(ROOT_KEY, prompt_ids[:ct])


def _is_prefix_key_cached_in_engine(
    engine: Any | None,
    prompt_ids: Sequence[int],
    prefix_key: str | None,
) -> bool:
    """Fast O(1) check whether `prefix_key` is already materialized in `engine.prefix_tree` RAM."""
    if engine is None or not prefix_key:
        return False
    ptree = getattr(engine, "prefix_tree", None)
    if ptree is None:
        return False
    nodes = getattr(ptree, "_nodes", None)
    if isinstance(nodes, Mapping):
        lock = getattr(ptree, "_lock", None)
        if lock is not None:
            with lock:
                return prefix_key in nodes
        return prefix_key in nodes
    ct = int(getattr(ptree, "chunk_tokens", 256) or 256)
    if len(prompt_ids) >= ct and callable(getattr(ptree, "match", None)):
        try:
            m = ptree.match(prompt_ids, limit=ct, needs_snapshot=False)
            return not bool(getattr(m, "is_empty", True))
        except Exception:
            return False
    return False


@dataclass
class _GenericSlotState:
    req: PreparedStreamRequest
    offset: int = 0
    gen_toks: list[int] = field(default_factory=list)
    last_tok: int = 0
    emitted_chars: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    done: bool = False
    finish_reason: str | None = None
    reused_tokens: int = 0
    private_cache: Any = None


class Qwen3RollingSlotBackend:
    """Continuous-rolling hybrid GDN+KV slot backend for ``FastQwen3Engine`` / ``FastQwen3Model``.

    Drives ``RollingHybridCache`` + ``forward_hidden_rolling`` (or duck-typed CPU mocks)
    under SALT 2-4 stream GDN caps, resetting physical slot states immediately on disconnect
    and emitting ``radixflow_prefix_key`` metadata for RadixFlow state-ready queue traversal.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        gdn_state_mode: str | None = None,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        self.max_slots = max(1, int(max_slots))
        self._cap = max(256, int(doc_cap_full))
        raw_mode = gdn_state_mode or getattr(engine, "gdn_state_mode", None)
        self._gdn_state_mode: str = str(raw_mode) if raw_mode else ("int8_ef4" if self.max_slots >= 4 else "auto")
        self._tok_lock = threading.Lock()
        self._cache: Any = None
        self._slots: dict[int, _GenericSlotState] = {}
        self._stop_token_ids: frozenset[int] = frozenset(
            int(t) for t in getattr(self.tokenizer, "stop_token_ids", (151643, 151645))
        )
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 151643) or 151643)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "qwen3",
            "max_slots": self.max_slots,
            "gdn_state_mode": self._gdn_state_mode,
            "active_slots": len(self._slots),
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _ensure_cache(self, required_cap: int) -> Any:
        need_cap = max(self._cap, int(required_cap))
        if self._cache is not None and int(getattr(self._cache, "cap", need_cap)) >= need_cap:
            return self._cache
        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        hook = getattr(self.model, "make_rolling_hybrid_cache", None)
        if callable(hook):
            self._cache = hook(b_slots=self.max_slots, cap=new_cap, state_mode=self._gdn_state_mode)
        else:
            from fast_qwen3.rolling import RollingHybridCache

            self._cache = RollingHybridCache(
                self.model,
                b_slots=self.max_slots,
                cap=new_cap,
                state_mode=self._gdn_state_mode,
            )
        self._cap = new_cap
        return self._cache

    def _forward_hidden(
        self,
        cache: Any,
        token_ids: Sequence[int],
        slot_ids: Sequence[int],
        positions: Sequence[int],
        valid_lens: Sequence[int],
    ) -> Any:
        hook = getattr(self.model, "forward_hidden_rolling", None)
        if callable(hook):
            return hook(cache, token_ids, slot_ids, positions, valid_lens)
        import mlx.core as mx
        from fast_qwen3.rolling import forward_hidden_rolling

        return forward_hidden_rolling(
            self.model,
            cache,
            mx.array(token_ids, dtype=mx.int32),
            list(slot_ids),
            list(positions),
            list(valid_lens),
        )

    def _sample_from_hidden(self, slot_ids: Sequence[int], hidden: Any) -> dict[int, SlotStepOutput]:
        logits = self.model.lm_head(hidden)
        is_np = isinstance(logits, np.ndarray)
        if not is_np:
            import mlx.core as mx

            mx.eval(logits)  # guard: allow-eval (materialize rolling step logits)
            if logits.ndim == 3:
                logits_2d = logits[:, -1, :]
            else:
                logits_2d = logits
            all_greedy = all(self._slots[sid].req.temperature <= 0.0 for sid in slot_ids)
            if all_greedy:
                am = mx.argmax(logits_2d, axis=-1)
                mx.eval(am)  # guard: allow-eval (greedy rolling step argmax)
                picked_ids = [int(v) for v in am.tolist()]
                return {sid: self._consume_token(self._slots[sid], tid) for sid, tid in zip(slot_ids, picked_ids)}
            lg_np = np.asarray(logits_2d.astype(mx.float32))
        else:
            lg_np = logits[:, -1, :] if logits.ndim == 3 else logits

        out: dict[int, SlotStepOutput] = {}
        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            tid = _sample_next_token_np(
                lg_np[r],
                temperature=st.req.temperature,
                top_p=st.req.top_p,
                rng=st.rng,
            )
            out[sid] = self._consume_token(st, tid)
        return out

    def _consume_token(self, st: _GenericSlotState, tid: int) -> SlotStepOutput:
        emitted: tuple[int, ...] = ()
        if tid in self._stop_token_ids:
            st.done = True
            st.finish_reason = "stop"
        else:
            st.gen_toks.append(int(tid))
            st.last_tok = int(tid)
            emitted = (int(tid),)
            if len(st.gen_toks) >= st.req.max_tokens:
                st.done = True
                st.finish_reason = "length"
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=emitted,
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=st.reused_tokens if len(st.gen_toks) <= 1 else 0,
        )

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
        prompt_ids = _encode_messages_for_rolling(self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock)
        if not prompt_ids:
            prompt_ids = [self._bos_id]
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        rf_key = _extract_radixflow_prefix_key(prompt_ids, self.engine, extra=kwargs)
        if rf_key is not None:
            extra["radixflow_prefix_key"] = rf_key
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=len(prompt_ids),
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}
        out: dict[int, SlotStepOutput] = {}
        active_pf: list[tuple[int, PreparedStreamRequest]] = []
        for sid, req in slot_requests:
            st = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
            self._slots[sid] = st
            if req.max_tokens <= 0:
                st.done = True
                st.finish_reason = "length"
                out[sid] = SlotStepOutput(done=True, finish_reason="length", prompt_tokens=req.prompt_tokens)
            else:
                active_pf.append((sid, req))
        if not active_pf:
            return out

        max_need = max(len(req.prompt_ids) + req.max_tokens + 16 for _, req in active_pf)
        cache = self._ensure_cache(max_need)
        sids = [sid for sid, _ in active_pf]
        prompts = [req.prompt_ids for _, req in active_pf]
        starts: list[int] = [0] * len(active_pf)
        restore_fn = getattr(self.engine, "_restore_prefix_into_rolling_slot", None)
        if callable(restore_fn):
            for idx, (sid, req) in enumerate(active_pf):
                try:
                    reused = int(restore_fn(cache, sid, req.prompt_ids) or 0)
                    reused = max(0, min(reused, len(req.prompt_ids) - 1))
                    starts[idx] = reused
                    self._slots[sid].reused_tokens = reused
                except Exception:
                    starts[idx] = 0

        hidden = cache.prefill_slots(sids, prompts, start_positions=starts)
        for sid, req in active_pf:
            self._slots[sid].offset = len(req.prompt_ids)
        out.update(self._sample_from_hidden(sids, hidden))
        return out

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        assert self._cache is not None
        sids = [int(s) for s in active_slot_ids]
        toks = [self._slots[s].last_tok for s in sids]
        positions = [self._slots[s].offset for s in sids]
        valid_lens = [pos + 1 for pos in positions]
        for s in sids:
            self._slots[s].offset += 1
        hidden = self._forward_hidden(self._cache, toks, sids, positions, valid_lens)
        return self._sample_from_hidden(sids, hidden)

    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self._slots.pop(sid, None)
        if self._cache is not None and callable(getattr(self._cache, "reset_slots", None)):
            try:
                self._cache.reset_slots([sid])
            except Exception:
                pass

    def reset_cache(self) -> None:
        self._slots.clear()
        self._cache = None
        clear_mlx_arena(0)


class Qwen4RollingSlotBackend:
    """Continuous-rolling MoE/GDN slot backend for ``FastQwen4Engine`` / ``FastQwen4Model``.

    Drives ``model.make_rolling_cache(capacity, b_slots, gdn_state_mode=...)`` +
    ``model.forward_streams(..., slot_ids=...)`` + ``model.lm_head_argmax`` /
    ``model.lm_head_slice`` under strict SALT 2-4 stream MoE/GDN ceilings.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        gdn_state_mode: str = "int8_ef4",
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        self.max_slots = max(1, int(max_slots))
        self._cap = max(256, int(doc_cap_full))
        self._gdn_state_mode = str(gdn_state_mode or "int8_ef4")
        self._tok_lock = threading.Lock()
        self._cache: Any = None
        self._slots: dict[int, _GenericSlotState] = {}
        cfg = getattr(self.model, "config", None)
        eos_id = int(getattr(cfg, "eos_id", 151645) or 151645)
        raw_stops = getattr(self.tokenizer, "stop_token_ids", None)
        self._stop_token_ids: frozenset[int] = (
            frozenset(int(t) for t in raw_stops) if raw_stops else frozenset((eos_id,))
        )
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", eos_id) or eos_id)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "qwen4",
            "max_slots": self.max_slots,
            "gdn_state_mode": self._gdn_state_mode,
            "active_slots": len(self._slots),
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _ensure_cache(self, required_cap: int) -> Any:
        need_cap = max(self._cap, int(required_cap))
        if self._cache is not None and int(getattr(self._cache, "capacity", need_cap)) >= need_cap:
            return self._cache
        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        try:
            self._cache = self.model.make_rolling_cache(
                new_cap, self.max_slots, gdn_state_mode=self._gdn_state_mode
            )
        except TypeError:
            self._cache = self.model.make_rolling_cache(new_cap, self.max_slots)
        self._cap = new_cap
        return self._cache

    def _reset_cache_slots(self, slot_ids: Sequence[int]) -> None:
        if self._cache is None or not slot_ids:
            return
        reset_fn = getattr(self._cache, "reset_slots", None)
        if callable(reset_fn):
            reset_fn(list(slot_ids))
            return
        for entry in getattr(self._cache, "layers", ()) or ():
            r_fn = getattr(entry, "reset_slots", None)
            if callable(r_fn):
                r_fn(list(slot_ids))
        for ple_st in (getattr(self._cache, "ple", None) or {}).values():
            r_fn = getattr(ple_st, "reset_slots", None)
            if callable(r_fn):
                r_fn(list(slot_ids))

    def _sample_from_streams(self, slot_ids: Sequence[int], last_streams: Any) -> dict[int, SlotStepOutput]:
        all_greedy = all(self._slots[sid].req.temperature <= 0.0 for sid in slot_ids)
        argmax_fn = getattr(self.model, "lm_head_argmax", None)
        if all_greedy and callable(argmax_fn):
            am = argmax_fn(last_streams)
            if isinstance(am, tuple):
                am = am[0]
            if not isinstance(am, np.ndarray):
                import mlx.core as mx

                mx.eval(am)  # guard: allow-eval (Qwen4 greedy rolling argmax)
            picked = [int(v) for v in am.tolist()]
            return {sid: self._consume_token(self._slots[sid], tid) for sid, tid in zip(slot_ids, picked)}

        slice_fn = getattr(self.model, "lm_head_slice", None)
        if callable(slice_fn):
            lg = slice_fn(last_streams)
        else:
            lg = self.model.lm_head(last_streams)
        if isinstance(lg, np.ndarray):
            lg_np = lg[:, -1, :] if lg.ndim == 3 else lg
        else:
            import mlx.core as mx

            mx.eval(lg)  # guard: allow-eval (Qwen4 rolling sampled logits)
            lg_2d = lg[:, -1, :] if lg.ndim == 3 else lg
            lg_np = np.asarray(lg_2d.astype(mx.float32))
        out: dict[int, SlotStepOutput] = {}
        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            tid = _sample_next_token_np(
                lg_np[r],
                temperature=st.req.temperature,
                top_p=st.req.top_p,
                rng=st.rng,
            )
            out[sid] = self._consume_token(st, tid)
        return out

    def _consume_token(self, st: _GenericSlotState, tid: int) -> SlotStepOutput:
        emitted: tuple[int, ...] = ()
        if tid in self._stop_token_ids:
            st.done = True
            st.finish_reason = "stop"
        else:
            st.gen_toks.append(int(tid))
            st.last_tok = int(tid)
            emitted = (int(tid),)
            if len(st.gen_toks) >= st.req.max_tokens:
                st.done = True
                st.finish_reason = "length"
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=emitted,
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=st.reused_tokens if len(st.gen_toks) <= 1 else 0,
        )

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
        prompt_ids = _encode_messages_for_rolling(self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock)
        if not prompt_ids:
            prompt_ids = [self._bos_id]
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        rf_key = _extract_radixflow_prefix_key(prompt_ids, self.engine, extra=kwargs)
        if rf_key is not None:
            extra["radixflow_prefix_key"] = rf_key
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=len(prompt_ids),
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}
        out: dict[int, SlotStepOutput] = {}
        active_pf: list[tuple[int, PreparedStreamRequest]] = []
        for sid, req in slot_requests:
            st = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
            self._slots[sid] = st
            if req.max_tokens <= 0:
                st.done = True
                st.finish_reason = "length"
                out[sid] = SlotStepOutput(done=True, finish_reason="length", prompt_tokens=req.prompt_tokens)
            else:
                active_pf.append((sid, req))
        if not active_pf:
            return out

        max_need = max(len(req.prompt_ids) + req.max_tokens + 16 for _, req in active_pf)
        cache = self._ensure_cache(max_need)
        sids = [sid for sid, _ in active_pf]
        self._reset_cache_slots(sids)

        lens = [len(req.prompt_ids) for _, req in active_pf]
        max_len = max(lens)
        pad_np = np.zeros((len(active_pf), max_len), dtype=np.int32)
        for r, (_, req) in enumerate(active_pf):
            pad_np[r, : len(req.prompt_ids)] = req.prompt_ids

        use_np = bool(getattr(cache, "_is_numpy_mock", False))
        if use_np:
            streams = self.model.forward_streams(
                pad_np, cache, slot_ids=tuple(sids), valid_lengths=tuple(lens)
            )
            last_rows = np.stack([streams[r, lens[r] - 1 : lens[r], :] for r in range(len(active_pf))], axis=0)
        else:
            import mlx.core as mx

            streams = self.model.forward_streams(
                mx.array(pad_np, dtype=mx.int32),
                cache,
                host_token_ids=pad_np,
                slot_ids=tuple(sids),
                valid_lengths=tuple(lens),
            )
            row_idx = mx.arange(len(active_pf), dtype=mx.int32)
            col_idx = mx.array([ln - 1 for ln in lens], dtype=mx.int32)
            last_rows = streams[row_idx, col_idx][:, None, :]

        for sid, req in active_pf:
            self._slots[sid].offset = len(req.prompt_ids)
        out.update(self._sample_from_streams(sids, last_rows))
        return out

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        assert self._cache is not None
        sids = [int(s) for s in active_slot_ids]
        toks_np = np.array([[self._slots[s].last_tok] for s in sids], dtype=np.int32)
        for s in sids:
            self._slots[s].offset += 1
        use_np = bool(getattr(self._cache, "_is_numpy_mock", False))
        if use_np:
            streams = self.model.forward_streams(toks_np, self._cache, slot_ids=tuple(sids))
        else:
            import mlx.core as mx

            streams = self.model.forward_streams(
                mx.array(toks_np, dtype=mx.int32),
                self._cache,
                host_token_ids=toks_np,
                slot_ids=tuple(sids),
            )
        return self._sample_from_streams(sids, streams)

    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self._slots.pop(sid, None)
        self._reset_cache_slots([sid])

    def reset_cache(self) -> None:
        self._slots.clear()
        self._cache = None
        clear_mlx_arena(0)


class GptOssRollingSlotBackend:
    """Continuous-rolling slot backend for ``FastGptOssEngine`` / ``FastGptOssModel``.

    Allocates one isolated ``make_b1_cache`` bank per active slot (zero cross-client KV
    corruption, instant disconnect cleanup, <=1% B=1 overhead via native ``forward_b1``)
    and interleaves active streaming slots token-by-token under SALT 2-4 stream MoE caps.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        self.max_slots = max(1, int(max_slots))
        self._cap = max(256, int(doc_cap_full))
        self._tok_lock = threading.Lock()
        self._slots: dict[int, _GenericSlotState] = {}
        raw_stops = getattr(self.tokenizer, "stop_token_ids", None)
        self._stop_token_ids: frozenset[int] = (
            frozenset(int(t) for t in raw_stops) if raw_stops else frozenset((200002, 199999))
        )
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 199998) or 199998)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "gpt_oss",
            "max_slots": self.max_slots,
            "active_slots": len(self._slots),
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _sample_single(self, st: _GenericSlotState, logits: Any) -> SlotStepOutput:
        if isinstance(logits, np.ndarray):
            row = logits.reshape(-1)
            tid = _sample_next_token_np(row, temperature=st.req.temperature, top_p=st.req.top_p, rng=st.rng)
        else:
            import mlx.core as mx

            row_mx = logits.reshape(-1)
            if st.req.temperature <= 0.0:
                am = mx.argmax(row_mx)
                mx.eval(am)  # guard: allow-eval (GPT-OSS greedy rolling step)
                tid = int(am.item())
            else:
                mx.eval(row_mx)  # guard: allow-eval (GPT-OSS sampled rolling step)
                tid = _sample_next_token_np(
                    np.asarray(row_mx.astype(mx.float32)),
                    temperature=st.req.temperature,
                    top_p=st.req.top_p,
                    rng=st.rng,
                )
        emitted: tuple[int, ...] = ()
        if tid in self._stop_token_ids:
            st.done = True
            st.finish_reason = "stop"
        else:
            st.gen_toks.append(int(tid))
            st.last_tok = int(tid)
            emitted = (int(tid),)
            if len(st.gen_toks) >= st.req.max_tokens:
                st.done = True
                st.finish_reason = "length"
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=emitted,
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=st.reused_tokens if len(st.gen_toks) <= 1 else 0,
        )

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
        prompt_ids = _encode_messages_for_rolling(self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock)
        if not prompt_ids:
            prompt_ids = [self._bos_id]
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=len(prompt_ids),
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        out: dict[int, SlotStepOutput] = {}
        for sid, req in slot_requests:
            st = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
            self._slots[sid] = st
            if req.max_tokens <= 0:
                st.done = True
                st.finish_reason = "length"
                out[sid] = SlotStepOutput(done=True, finish_reason="length", prompt_tokens=req.prompt_tokens)
                continue
            need_len = max(self._cap, len(req.prompt_ids) + req.max_tokens + 16)
            st.private_cache = self.model.make_b1_cache(need_len)
            logits = self.model.forward_b1(req.prompt_ids, st.private_cache, last_only=True)
            st.offset = len(req.prompt_ids)
            out[sid] = self._sample_single(st, logits)
        return out

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        out: dict[int, SlotStepOutput] = {}
        for sid in active_slot_ids:
            st = self._slots.get(int(sid))
            if st is None or st.done or st.private_cache is None:
                continue
            logits = self.model.forward_b1([st.last_tok], st.private_cache, last_only=True)
            st.offset += 1
            out[int(sid)] = self._sample_single(st, logits)
        return out

    def release_slot(self, slot_id: int) -> None:
        st = self._slots.pop(int(slot_id), None)
        if st is not None:
            st.private_cache = None

    def reset_cache(self) -> None:
        for st in self._slots.values():
            st.private_cache = None
        self._slots.clear()
        clear_mlx_arena(0)


class StreamingGeneratorSlotBackend:
    """Safe universal fallback stepping per-slot ``engine.generate_chat_stream(...)`` iterators."""

    def __init__(self, engine: Any, *, max_slots: int) -> None:
        self.engine = engine
        self.max_slots = max(1, int(max_slots))
        self._iters: dict[int, tuple[Iterator[Any], PreparedStreamRequest, int]] = {}

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "generator_fallback",
            "max_slots": self.max_slots,
            "active_slots": len(self._iters),
        }

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        call_kw = dict(kwargs)
        call_kw.update(
            {
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "seed": int(seed),
            }
        )
        raw_len = len(messages) if isinstance(messages, str) else sum(len(str(m.get("content", ""))) for m in messages)
        return PreparedStreamRequest(
            prompt_ids=[0] * max(1, min(raw_len, 16)),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=max(1, raw_len // 4),
            extra={"messages": messages, "call_kwargs": call_kw},
        )

    @staticmethod
    def _chunk_to_output(chunk: Any, req: PreparedStreamRequest, comp_tokens: int) -> tuple[SlotStepOutput, int]:
        if isinstance(chunk, str):
            return (
                SlotStepOutput(
                    delta_text=chunk,
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=comp_tokens + 1,
                ),
                comp_tokens + 1,
            )
        if isinstance(chunk, Mapping):
            txt = str(chunk.get("content", chunk.get("delta", chunk.get("text", ""))) or "")
            reas = str(chunk.get("reasoning", "") or "")
            fr = chunk.get("finish_reason")
            ct = int(chunk.get("completion_tokens", comp_tokens + (1 if (txt or reas) else 0)) or 0)
            pt = int(chunk.get("prompt_tokens", req.prompt_tokens) or req.prompt_tokens)
            rt = int(chunk.get("cache_read_input_tokens", 0) or 0)
            return (
                SlotStepOutput(
                    delta_text=txt,
                    reasoning_text=reas,
                    done=(fr is not None),
                    finish_reason=(str(fr) if fr is not None else None),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reused_tokens=rt,
                ),
                ct,
            )
        return (
            SlotStepOutput(
                delta_text=str(getattr(chunk, "content", getattr(chunk, "text", "")) or ""),
                done=(getattr(chunk, "finish_reason", None) is not None),
                finish_reason=getattr(chunk, "finish_reason", None),
                prompt_tokens=int(getattr(chunk, "prompt_tokens", req.prompt_tokens) or req.prompt_tokens),
                completion_tokens=comp_tokens + 1,
            ),
            comp_tokens + 1,
        )

    def _step_one(self, sid: int) -> SlotStepOutput:
        entry = self._iters.get(sid)
        if entry is None:
            return SlotStepOutput(done=True, finish_reason="stop")
        it, req, comp = entry
        try:
            chunk = next(it)
        except StopIteration:
            self._iters.pop(sid, None)
            return SlotStepOutput(done=True, finish_reason="stop", prompt_tokens=req.prompt_tokens, completion_tokens=comp)
        out, new_comp = self._chunk_to_output(chunk, req, comp)
        if out.done:
            self.release_slot(sid)
        else:
            self._iters[sid] = (it, req, new_comp)
        return out

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        out: dict[int, SlotStepOutput] = {}
        for sid, req in slot_requests:
            it = iter(self.engine.generate_chat_stream(req.extra["messages"], **req.extra["call_kwargs"]))
            self._iters[sid] = (it, req, 0)
            out[sid] = self._step_one(sid)
        return out

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        return {int(sid): self._step_one(int(sid)) for sid in active_slot_ids if int(sid) in self._iters}

    def release_slot(self, slot_id: int) -> None:
        entry = self._iters.pop(int(slot_id), None)
        if entry is not None:
            close_fn = getattr(entry[0], "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def reset_cache(self) -> None:
        for sid in list(self._iters.keys()):
            self.release_slot(sid)


def supports_rolling_slot_backend(engine: Any) -> bool:
    """Return True when `engine` exposes native Gemma-4, Qwen4, Qwen3, or GPT-OSS slot primitives."""
    model = getattr(engine, "model", None)
    if model is None:
        return False
    if (
        callable(getattr(model, "make_slot_cache", None))
        and callable(getattr(model, "prefill_slots_lazy_lg", None))
        and callable(getattr(model, "forward_decode_step_slot", None))
    ):
        return True
    if callable(getattr(model, "make_rolling_cache", None)) and callable(getattr(model, "forward_streams", None)):
        return True
    if callable(getattr(model, "make_rolling_hybrid_cache", None)):
        return True
    layers = getattr(model, "layers", None)
    if (
        isinstance(layers, Sequence)
        and any(bool(getattr(ly, "is_linear", False)) for ly in layers[:8])
        and callable(getattr(model, "embed_tokens", None))
        and callable(getattr(model, "lm_head", None))
        and callable(getattr(model, "precompute_rope_trig", None))
    ):
        return True
    if callable(getattr(model, "make_b1_cache", None)) and callable(getattr(model, "forward_b1", None)):
        return True
    return False


def build_rolling_slot_backend(
    engine: Any,
    *,
    max_slots: int,
    doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
    kv_i8: bool | None = None,
    use_prefix_tree: bool = True,
    allow_generator_fallback: bool = True,
) -> RollingSlotBackend:
    """Auto-select a ``RollingSlotBackend`` across Gemma-4, Qwen4, Qwen3, GPT-OSS, or fallback."""
    model = getattr(engine, "model", None)
    if (
        model is not None
        and callable(getattr(model, "make_slot_cache", None))
        and callable(getattr(model, "prefill_slots_lazy_lg", None))
        and callable(getattr(model, "forward_decode_step_slot", None))
    ):
        return Gemma4RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=doc_cap_full,
            kv_i8=kv_i8,
            use_prefix_tree=use_prefix_tree,
        )
    if (
        model is not None
        and callable(getattr(model, "make_rolling_cache", None))
        and callable(getattr(model, "forward_streams", None))
    ):
        return Qwen4RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=doc_cap_full,
        )
    layers = getattr(model, "layers", None) if model is not None else None
    if model is not None and (
        callable(getattr(model, "make_rolling_hybrid_cache", None))
        or (
            isinstance(layers, Sequence)
            and any(bool(getattr(ly, "is_linear", False)) for ly in layers[:8])
            and callable(getattr(model, "embed_tokens", None))
            and callable(getattr(model, "lm_head", None))
            and callable(getattr(model, "precompute_rope_trig", None))
        )
    ):
        return Qwen3RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=doc_cap_full,
        )
    if (
        model is not None
        and callable(getattr(model, "make_b1_cache", None))
        and callable(getattr(model, "forward_b1", None))
    ):
        return GptOssRollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=doc_cap_full,
        )
    if allow_generator_fallback and callable(getattr(engine, "generate_chat_stream", None)):
        return StreamingGeneratorSlotBackend(engine, max_slots=max_slots)
    raise TypeError(
        f"Engine {type(engine).__name__} does not expose Gemma-4/Qwen4/Qwen3/GPT-OSS slot-rolling primitives; "
        "pass an explicit `backend: RollingSlotBackend` or `CallbackRollingSlotBackend`."
    )


make_rolling_slot_backend = build_rolling_slot_backend


def _select_radixflow_prefill_group(
    pending: Sequence[_StreamRequest],
    *,
    max_group_size: int,
    max_len_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
    inflight_prefix_keys: set[str] | frozenset[str] = frozenset(),
    radixflow_enabled: bool = False,
    radixflow_max_skips: int = DEFAULT_RADIXFLOW_MAX_SKIPS,
    is_prefix_cached_fn: Callable[[Sequence[int], str], bool] | None = None,
) -> tuple[list[_StreamRequest], list[_StreamRequest], dict[str, int]]:
    """Select shortest-first prefill group with optional RadixFlow (`arXiv:2610.18143v1`) traversal.

    When `radixflow_enabled` is True, scans past queued consumers whose uncached shared prefix
    key is currently being produced by an in-flight producer (either already active or earlier
    in this admission wave) and admits the next state-ready request instead of stalling the
    queue. Bounds skips per request by `radixflow_max_skips` to prevent starvation.

    Returns `(chosen, rest, metrics)` where `metrics` reports `hol_skips`, `blocked_waits`,
    and `forced_admissions`.
    """
    metrics = {"hol_skips": 0, "blocked_waits": 0, "forced_admissions": 0}
    if not pending or max_group_size <= 0:
        return [], list(pending), metrics
    ordered = sorted(pending, key=lambda r: (len(r.prepared.prompt_ids), r.request_seq))

    if not radixflow_enabled:
        head = ordered[0]
        base_len = len(head.prepared.prompt_ids)
        chosen: list[_StreamRequest] = [head]
        rest: list[_StreamRequest] = []
        for req in ordered[1:]:
            if len(chosen) < max_group_size and (len(req.prepared.prompt_ids) - base_len) <= max_len_delta:
                chosen.append(req)
            else:
                rest.append(req)
        return chosen, rest, metrics

    chosen = []
    rest = []
    skipped_blocked: list[_StreamRequest] = []
    wave_producers: set[str] = set()
    base_len: int | None = None

    for req in ordered:
        if len(chosen) >= max_group_size:
            rest.append(req)
            continue

        pkey = req.prefix_key
        is_uncached = bool(pkey) and (
            True if is_prefix_cached_fn is None else (not is_prefix_cached_fn(req.prepared.prompt_ids, pkey))
        )
        blocked_by_producer = bool(
            pkey and is_uncached and (pkey in inflight_prefix_keys or pkey in wave_producers)
        )

        if blocked_by_producer:
            if req.radixflow_skip_count >= radixflow_max_skips:
                metrics["forced_admissions"] += 1
            else:
                metrics["blocked_waits"] += 1
                skipped_blocked.append(req)
                rest.append(req)
                continue

        if base_len is None:
            base_len = len(req.prepared.prompt_ids)
            chosen.append(req)
            if pkey and is_uncached:
                wave_producers.add(pkey)
            if skipped_blocked:
                metrics["hol_skips"] += 1
                for blk in skipped_blocked:
                    blk.radixflow_skip_count += 1
        elif (len(req.prepared.prompt_ids) - base_len) <= max_len_delta:
            chosen.append(req)
            if pkey and is_uncached:
                wave_producers.add(pkey)
            if skipped_blocked:
                metrics["hol_skips"] += 1
                for blk in skipped_blocked:
                    blk.radixflow_skip_count += 1
        else:
            rest.append(req)

    return chosen, rest, metrics


def _group_pending_by_prompt_length(
    pending: Sequence[_StreamRequest],
    *,
    max_group_size: int,
    max_len_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
) -> tuple[list[_StreamRequest], list[_StreamRequest]]:
    """Backwards-compatible shortest-first prefill grouping returning ``(chosen, rest)``."""
    chosen, rest, _ = _select_radixflow_prefill_group(
        pending,
        max_group_size=max_group_size,
        max_len_delta=max_len_delta,
        radixflow_enabled=False,
    )
    return chosen, rest


_STREAM_EOF = object()


@dataclass
class _StreamRequest:
    request_seq: int
    request_id: str
    prepared: PreparedStreamRequest
    ticket: SaltAdmissionTicket
    out_queue: queue.SimpleQueue[Any] = field(default_factory=queue.SimpleQueue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    slot_released: threading.Event = field(default_factory=threading.Event)
    slot_id: int | None = None
    finished: bool = False
    submitted_at: float = field(default_factory=time.perf_counter)
    prefix_key: str | None = None
    radixflow_skip_count: int = 0


class ContinuousStreamingDispatcher:
    """Single-worker continuous-rolling SSE dispatcher with SALT admission & instant disconnect release.

    Architecture:
      - Callers invoke ``stream_chat(messages, **kwargs)`` concurrently from HTTP worker threads.
      - Each call passes SALT fail-fast admission BEFORE returning a stream iterator (raises
        ``StreamAdmissionRejectedError`` -> HTTP ``429 Retry-After`` on saturation).
      - A single background GPU worker thread pulls newly arrived requests into free physical
        slots, prefills length-compatible groups shortest-first (emitting first tokens live),
        and steps all active slots concurrently in batched decode steps.
      - Abrupt client disconnect / ``BrokenPipeError`` / ``gen.close()`` triggers immediate
        cancellation; the physical slot and SALT ticket are reclaimed on the very next worker
        boundary (<= 1 step), leaving zero zombie slots.
    """

    def __init__(
        self,
        engine: Any | None = None,
        *,
        backend: RollingSlotBackend | None = None,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float = 0.0,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
        engine_lock: threading.Lock | None = None,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        kv_i8: bool | None = None,
        prefill_len_group_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
        host_ram_gib: float | None = None,
        is_moe_256e: bool | None = None,
        is_gdn: bool | None = None,
        is_moe: bool | None = None,
        clear_arena_on_idle_mib: int = 256,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        enable_radixflow: bool | None = None,
        radixflow_max_skips: int = DEFAULT_RADIXFLOW_MAX_SKIPS,
        use_prefix_tree: bool = True,
    ) -> None:
        profile = detect_engine_profile(engine) if engine is not None else {}
        eff_moe_256e = bool(profile.get("is_moe_256e", False)) if is_moe_256e is None else bool(is_moe_256e)
        eff_gdn = bool(profile.get("is_gdn", False)) if is_gdn is None else bool(is_gdn)
        eff_moe = bool(profile.get("enable_moe", False)) if is_moe is None else bool(is_moe)

        eff_max_slots, policy = resolve_safe_max_concurrent_streams(
            max_concurrent_streams,
            host_ram_gib=host_ram_gib,
            is_moe_256e=eff_moe_256e,
            is_gdn=eff_gdn,
            is_moe=eff_moe,
        )
        self.engine = engine
        self.slot_policy: dict[str, Any] = policy
        self.max_concurrent_streams: int = eff_max_slots
        self._prefill_len_group_delta: int = max(0, int(prefill_len_group_delta))
        self._clear_arena_on_idle_mib: int = int(clear_arena_on_idle_mib)
        self._on_step = on_step
        self._enable_radixflow_explicit: bool | None = enable_radixflow
        self._enable_radixflow: bool = bool(eff_gdn) if enable_radixflow is None else bool(enable_radixflow)
        self._radixflow_max_skips: int = max(1, int(radixflow_max_skips))

        if backend is not None:
            self.backend: RollingSlotBackend = backend
        elif engine is not None:
            self.backend = build_rolling_slot_backend(
                engine,
                max_slots=eff_max_slots,
                doc_cap_full=doc_cap_full,
                kv_i8=kv_i8,
                use_prefix_tree=use_prefix_tree,
            )
        else:
            raise ValueError("Provide either `engine` or `backend` to ContinuousStreamingDispatcher")

        self.admission = SaltAdmissionController(
            max_concurrent_streams=eff_max_slots,
            min_free_mem_gib=min_free_mem_gib,
            per_stream_mem_gib=per_stream_mem_gib,
            retry_after_sec=retry_after_sec,
            free_mem_reader=free_mem_reader,
            memory_guard=memory_guard,
        )
        self._engine_lock: threading.Lock = (
            engine_lock
            if engine_lock is not None
            else (get_engine_lock(engine) if engine is not None else threading.Lock())
        )

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: list[_StreamRequest] = []
        self._active: dict[int, _StreamRequest] = {}
        self._free_slots: list[int] = list(range(eff_max_slots))
        self._inflight_prefix_producers: dict[str, int] = {}
        self._seq: int = 0
        self._closed: bool = False
        self._worker_error: BaseException | None = None

        # Live telemetry counters
        self._completed_total: int = 0
        self._cancelled_total: int = 0
        self._prefill_groups_total: int = 0
        self._decode_steps_total: int = 0
        self._decode_b1_steps_total: int = 0
        self._decode_batched_steps_total: int = 0
        self._max_active_slots_seen: int = 0
        self._total_tokens_emitted: int = 0
        self._radixflow_hol_skips_total: int = 0
        self._radixflow_blocked_waits_total: int = 0
        self._radixflow_forced_admissions_total: int = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="fast-rolling-sse-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def active_slots(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def free_slot_count(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def notify_prefix_state_ready(self) -> None:
        """Wake the worker immediately when an external/async producer publishes a prefix state."""
        with self._cv:
            self._cv.notify_all()

    def stats(self) -> dict[str, Any]:
        backend_stats_fn = getattr(self.backend, "stats", None)
        backend_stats = backend_stats_fn() if callable(backend_stats_fn) else None
        with self._lock:
            active_n = len(self._active)
            pending_n = len(self._pending)
            free_n = len(self._free_slots)
            leaked = self.max_concurrent_streams - (active_n + free_n)
            out: dict[str, Any] = {
                "max_concurrent_streams": self.max_concurrent_streams,
                "active_slots": active_n,
                "pending_requests": pending_n,
                "free_slots": free_n,
                "leaked_slots": leaked,
                "completed_total": self._completed_total,
                "cancelled_total": self._cancelled_total,
                "prefill_groups_total": self._prefill_groups_total,
                "decode_steps_total": self._decode_steps_total,
                "decode_b1_steps_total": self._decode_b1_steps_total,
                "decode_batched_steps_total": self._decode_batched_steps_total,
                "max_active_slots_seen": self._max_active_slots_seen,
                "total_tokens_emitted": self._total_tokens_emitted,
                "radixflow_enabled": self._enable_radixflow,
                "radixflow_hol_skips_total": self._radixflow_hol_skips_total,
                "radixflow_blocked_waits_total": self._radixflow_blocked_waits_total,
                "radixflow_forced_admissions_total": self._radixflow_forced_admissions_total,
                "closed": self._closed,
                "slot_policy": dict(self.slot_policy),
                "admission": self.admission.stats(),
            }
            if isinstance(backend_stats, Mapping):
                out["backend"] = dict(backend_stats)
            return out

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Admit a streaming chat request via SALT and return an incremental chunk iterator.

        Raises ``StreamAdmissionRejectedError`` synchronously BEFORE returning the iterator
        so HTTP handlers can reply with ``429 Too Many Requests`` + ``Retry-After`` prior to
        committing HTTP 200 SSE headers.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("ContinuousStreamingDispatcher is closed")

        ticket = self.admission.try_admit(label="rolling_sse_stream")
        try:
            prepared = self.backend.prepare_request(
                messages,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
                kwargs=kwargs,
            )
        except BaseException:
            ticket.release()
            raise

        with self._cv:
            if self._closed:
                ticket.release()
                raise RuntimeError("ContinuousStreamingDispatcher is closed")
            self._seq += 1
            rf_key = _extract_radixflow_prefix_key(
                prepared.prompt_ids,
                self.engine,
                extra=(prepared.extra if prepared.extra else kwargs),
            )
            req = _StreamRequest(
                request_seq=self._seq,
                request_id=f"rstream-{self._seq}-{uuid.uuid4().hex[:8]}",
                prepared=prepared,
                ticket=ticket,
                prefix_key=rf_key,
            )
            self._pending.append(req)
            self._cv.notify_all()

        return self._iter_request_chunks(req)

    def _iter_request_chunks(self, req: _StreamRequest) -> Iterator[dict[str, Any]]:
        try:
            while True:
                item = req.out_queue.get()
                if item is _STREAM_EOF:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._cancel_or_finalize_request(req)

    def _cancel_or_finalize_request(self, req: _StreamRequest) -> None:
        removed_from_pending = False
        with self._cv:
            if not req.finished and not req.cancelled.is_set():
                req.cancelled.set()
            if req in self._pending:
                self._pending.remove(req)
                req.finished = True
                self._cancelled_total += 1
                removed_from_pending = True
            self._cv.notify_all()
        if removed_from_pending:
            req.slot_released.set()
            req.ticket.release()

    def _finish_slot_locked(
        self,
        sid: int,
        req: _StreamRequest,
        *,
        cancelled: bool = False,
        error: BaseException | None = None,
    ) -> None:
        self._active.pop(sid, None)
        if sid not in self._free_slots:
            self._free_slots.append(sid)
            self._free_slots.sort()
        req.slot_id = None
        req.finished = True
        if cancelled:
            self._cancelled_total += 1
        else:
            self._completed_total += 1
        if error is not None:
            req.out_queue.put(error)
        req.out_queue.put(_STREAM_EOF)
        req.slot_released.set()

    def _reap_cancelled_slots(self) -> list[tuple[int, _StreamRequest]]:
        reaped: list[tuple[int, _StreamRequest]] = []
        with self._cv:
            # Drop cancelled pending entries immediately before prefill.
            if self._pending:
                still_pending: list[_StreamRequest] = []
                for req in self._pending:
                    if req.cancelled.is_set():
                        req.finished = True
                        self._cancelled_total += 1
                        reaped.append((-1, req))
                    else:
                        still_pending.append(req)
                self._pending = still_pending

            # Reap cancelled active slots immediately before decode.
            for sid in [s for s, r in self._active.items() if r.cancelled.is_set()]:
                req = self._active[sid]
                self._finish_slot_locked(sid, req, cancelled=True)
                reaped.append((sid, req))

        for sid, req in reaped:
            if sid >= 0:
                try:
                    self.backend.release_slot(sid)
                except Exception:
                    pass
            else:
                req.slot_released.set()
            req.ticket.release()
        return reaped

    def _emit_step_outputs(
        self,
        outputs: Mapping[int, SlotStepOutput],
        slot_req_map: Mapping[int, _StreamRequest],
    ) -> None:
        completed: list[tuple[int, _StreamRequest, bool]] = []
        for sid, out in outputs.items():
            req = slot_req_map.get(sid)
            if req is None:
                continue
            if req.cancelled.is_set():
                completed.append((sid, req, True))
                continue

            if out.token_ids:
                with self._lock:
                    self._total_tokens_emitted += len(out.token_ids)

            if out.delta_text or out.reasoning_text:
                chunk: dict[str, Any] = {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                }
                if out.delta_text:
                    chunk["content"] = out.delta_text
                if out.reasoning_text:
                    chunk["reasoning"] = out.reasoning_text
                if out.token_ids:
                    chunk["token_ids"] = out.token_ids
                if out.reused_tokens > 0:
                    chunk["cache_read_input_tokens"] = int(out.reused_tokens)
                if out.done and out.finish_reason is not None:
                    chunk["finish_reason"] = out.finish_reason
                req.out_queue.put(chunk)
            elif out.done:
                end_chunk: dict[str, Any] = {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "finish_reason": out.finish_reason or "stop",
                }
                if out.reused_tokens > 0:
                    end_chunk["cache_read_input_tokens"] = int(out.reused_tokens)
                req.out_queue.put(end_chunk)

            if out.done:
                completed.append((sid, req, False))

        if completed:
            with self._cv:
                for sid, req, was_cancelled in completed:
                    if self._active.get(sid) is req:
                        self._finish_slot_locked(sid, req, cancelled=was_cancelled)
                self._cv.notify_all()
            for sid, req, _ in completed:
                try:
                    self.backend.release_slot(sid)
                except Exception:
                    pass
                req.ticket.release()

    def _worker_loop(self) -> None:
        was_busy = False
        while True:
            self._reap_cancelled_slots()

            admit_pairs: list[tuple[int, _StreamRequest]] = []
            active_pairs: list[tuple[int, _StreamRequest]] = []
            dead_pending: list[_StreamRequest] = []

            with self._cv:
                while not self._closed and not self._pending and not self._active:
                    if was_busy:
                        was_busy = False
                        if self._clear_arena_on_idle_mib >= 0:
                            clear_mlx_arena(self._clear_arena_on_idle_mib)
                    self._cv.wait()

                if self._closed and not self._active and not self._pending:
                    return

                # Admit one shortest-first length-compatible group whenever free slots exist
                # (with RadixFlow state-ready traversal when enabled or explicit prefix keys present).
                waiting_for_external_producer = False
                if self._pending and self._free_slots and not self._closed:
                    live_pending = [r for r in self._pending if not r.cancelled.is_set()]
                    dead_pending = [r for r in self._pending if r.cancelled.is_set()]
                    for dead in dead_pending:
                        dead.finished = True
                        self._cancelled_total += 1
                        dead.slot_released.set()

                    ext_inflight: set[str] = set()
                    ext_fn = getattr(self.backend, "inflight_prefix_keys", None)
                    if callable(ext_fn):
                        try:
                            ext_inflight = {str(k) for k in (ext_fn() or ())}
                        except Exception:
                            ext_inflight = set()
                    all_inflight = set(self._inflight_prefix_producers.keys()) | ext_inflight
                    if self._enable_radixflow_explicit is False:
                        use_rf = False
                    else:
                        use_rf = bool(
                            self._enable_radixflow
                            or ext_inflight
                            or any(
                                isinstance(r.prepared.extra.get("radixflow_prefix_key"), str)
                                for r in live_pending
                            )
                        )
                    backend_cached_fn = getattr(self.backend, "is_prefix_cached", None)

                    def _check_cached(toks: Sequence[int], pkey: str) -> bool:
                        if callable(backend_cached_fn):
                            try:
                                return bool(backend_cached_fn(toks, pkey))
                            except TypeError:
                                return bool(backend_cached_fn(pkey))
                        return _is_prefix_key_cached_in_engine(self.engine, toks, pkey)

                    chosen, rest, rf_metrics = _select_radixflow_prefill_group(
                        live_pending,
                        max_group_size=len(self._free_slots),
                        max_len_delta=self._prefill_len_group_delta,
                        inflight_prefix_keys=all_inflight,
                        radixflow_enabled=use_rf,
                        radixflow_max_skips=self._radixflow_max_skips,
                        is_prefix_cached_fn=_check_cached,
                    )
                    self._radixflow_hol_skips_total += int(rf_metrics["hol_skips"])
                    self._radixflow_blocked_waits_total += int(rf_metrics["blocked_waits"])
                    self._radixflow_forced_admissions_total += int(rf_metrics["forced_admissions"])

                    # Deadlock guard: if all pending requests were blocked and no producer is active,
                    # either wait briefly for an external async producer or force-admit immediately.
                    if not chosen and live_pending and not self._active:
                        if ext_inflight:
                            waiting_for_external_producer = True
                            self._pending = rest
                        else:
                            chosen = [live_pending[0]]
                            rest = live_pending[1:]
                            self._radixflow_forced_admissions_total += 1
                            self._pending = rest
                    else:
                        self._pending = rest

                    for req in chosen:
                        sid = self._free_slots.pop(0)
                        req.slot_id = sid
                        self._active[sid] = req
                        if use_rf and req.prefix_key:
                            self._inflight_prefix_producers.setdefault(req.prefix_key, req.request_seq)
                        admit_pairs.append((sid, req))
                    if len(self._active) > self._max_active_slots_seen:
                        self._max_active_slots_seen = len(self._active)

                if not admit_pairs and self._active:
                    active_pairs = sorted(self._active.items(), key=lambda kv: kv[0])
                elif waiting_for_external_producer and not admit_pairs and not self._active and not self._closed:
                    self._cv.wait(timeout=0.005)
                    continue

            # Release SALT tickets for dropped pending requests outside `self._cv` to preserve lock ordering.
            for dead in dead_pending:
                dead.ticket.release()

            # Step A: Prefill newly admitted length-compatible group (emits token 0 immediately).
            if admit_pairs:
                was_busy = True
                slot_req_map = {sid: req for sid, req in admit_pairs}
                try:
                    with self._engine_lock:
                        outputs = self.backend.prefill_slots(
                            [(sid, req.prepared) for sid, req in admit_pairs]
                        )
                    with self._lock:
                        self._prefill_groups_total += 1
                    self._emit_step_outputs(outputs, slot_req_map)
                    if self._on_step is not None:
                        self._on_step(
                            {"kind": "prefill", "slots": [sid for sid, _ in admit_pairs], "batch": len(admit_pairs)}
                        )
                except BaseException as exc:
                    self._fail_slots(admit_pairs, exc)
                finally:
                    with self._cv:
                        for _, req in admit_pairs:
                            if req.prefix_key and self._inflight_prefix_producers.get(req.prefix_key) == req.request_seq:
                                self._inflight_prefix_producers.pop(req.prefix_key, None)
                        self._cv.notify_all()

                # Fair interleaving: after prefilling a group, immediately advance existing
                # active slots by 1 decode step so in-flight streams stay smooth.
                self._reap_cancelled_slots()
                with self._cv:
                    active_pairs = sorted(self._active.items(), key=lambda kv: kv[0])
                if not active_pairs:
                    continue

            # Step B: Batched concurrent decode step across ALL active slots.
            if active_pairs:
                was_busy = True
                live_sids = [sid for sid, req in active_pairs if not req.cancelled.is_set()]
                if not live_sids:
                    self._reap_cancelled_slots()
                    continue
                slot_req_map = {sid: req for sid, req in active_pairs}
                try:
                    with self._engine_lock:
                        outputs = self.backend.decode_step_slots(live_sids)
                    with self._lock:
                        self._decode_steps_total += 1
                        if len(live_sids) == 1:
                            self._decode_b1_steps_total += 1
                        else:
                            self._decode_batched_steps_total += 1
                    self._emit_step_outputs(outputs, slot_req_map)
                    if self._on_step is not None:
                        self._on_step({"kind": "decode", "slots": list(live_sids), "batch": len(live_sids)})
                except BaseException as exc:
                    self._fail_slots([(sid, slot_req_map[sid]) for sid in live_sids], exc)

            # If closing with leftover requests, drain cancelled/failed cleanly.
            with self._cv:
                if self._closed and not self._active and not self._pending:
                    return

    def _fail_slots(self, pairs: Sequence[tuple[int, _StreamRequest]], exc: BaseException) -> None:
        with self._cv:
            for sid, req in pairs:
                if self._active.get(sid) is req:
                    self._finish_slot_locked(sid, req, cancelled=False, error=exc)
            self._cv.notify_all()
        for sid, req in pairs:
            try:
                self.backend.release_slot(sid)
            except Exception:
                pass
            req.ticket.release()

    def reset_backend_cache(self) -> None:
        """Release backend KV cache buffers when idle (used by ``IdleEvictionManager``)."""
        with self._engine_lock:
            self.backend.reset_cache()

    def close(self, *, timeout: float = 5.0) -> None:
        pending_drop: list[_StreamRequest] = []
        active_drop: list[tuple[int, _StreamRequest]] = []
        with self._cv:
            if self._closed:
                return
            self._closed = True
            pending_drop = list(self._pending)
            self._pending.clear()
            for req in pending_drop:
                req.cancelled.set()
                req.finished = True
                req.out_queue.put(RuntimeError("ContinuousStreamingDispatcher closed"))
                req.out_queue.put(_STREAM_EOF)
                req.slot_released.set()
            for sid, req in list(self._active.items()):
                req.cancelled.set()
                active_drop.append((sid, req))
            self._cv.notify_all()

        for req in pending_drop:
            req.ticket.release()

        self._worker.join(timeout=timeout)
        with self._engine_lock:
            try:
                self.backend.reset_cache()
            except Exception:
                pass


def _has_lifecycle_api(engine: Any) -> bool:
    """Return True when ``engine`` exposes idle-eviction lifecycle controls (e.g. ``SubprocessIdleEngineManager``)."""
    return (
        engine is not None
        and callable(getattr(engine, "status", None))
        and callable(getattr(engine, "evict_now", None))
    )


def _has_inprocess_slot_model(engine: Any) -> bool:
    return supports_rolling_slot_backend(engine)


class _SubprocessStreamDispatcher:
    """Lightweight SALT-guarded streaming proxy for lifecycle-managed subprocess engines.

    Instantiated only when ``RollingOpenAIChatAdapter`` wraps a subprocess lifecycle manager
    (such as ``SubprocessIdleEngineManager``) that runs its own engine/dispatcher in a child
    process; normal in-process engines never allocate or execute this path.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float = 0.0,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
    ) -> None:
        profile = detect_engine_profile(engine)
        eff_max_slots, policy = resolve_safe_max_concurrent_streams(
            max_concurrent_streams,
            is_moe_256e=bool(profile.get("is_moe_256e", False)),
            is_gdn=bool(profile.get("is_gdn", False)),
            is_moe=bool(profile.get("enable_moe", False)),
        )
        self.engine = engine
        self.slot_policy: dict[str, Any] = policy
        self.max_concurrent_streams: int = eff_max_slots
        self.admission = SaltAdmissionController(
            max_concurrent_streams=eff_max_slots,
            min_free_mem_gib=min_free_mem_gib,
            per_stream_mem_gib=per_stream_mem_gib,
            retry_after_sec=retry_after_sec,
            free_mem_reader=free_mem_reader,
            memory_guard=memory_guard,
        )
        self._lock = threading.Lock()
        self._closed: bool = False
        self._completed_total: int = 0
        self._cancelled_total: int = 0

    @property
    def active_slots(self) -> int:
        return self.admission.in_flight

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]] | str,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Subprocess stream dispatcher is closed")
        ticket = self.admission.try_admit(label="subprocess_rolling_sse_stream")

        def _iter_guarded() -> Iterator[dict[str, Any]]:
            completed = False
            inner = self.engine.generate_chat_stream(messages, **kwargs)
            try:
                yield from inner
                completed = True
            finally:
                close_fn = getattr(inner, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                with self._lock:
                    if completed:
                        self._completed_total += 1
                    else:
                        self._cancelled_total += 1
                ticket.release()

        return _iter_guarded()

    def stats(self) -> dict[str, Any]:
        in_flight = self.admission.in_flight
        with self._lock:
            return {
                "mode": "subprocess_proxy",
                "max_concurrent_streams": self.max_concurrent_streams,
                "active_slots": in_flight,
                "free_slots": max(0, self.max_concurrent_streams - in_flight),
                "leaked_slots": 0,
                "completed_total": self._completed_total,
                "cancelled_total": self._cancelled_total,
                "closed": self._closed,
                "slot_policy": dict(self.slot_policy),
                "admission": self.admission.stats(),
            }

    def close(self, *, timeout: float = 5.0) -> None:
        del timeout
        with self._lock:
            self._closed = True


class RollingOpenAIChatAdapter(OpenAIChatAdapter):
    """``OpenAIChatAdapter`` wired to ``ContinuousStreamingDispatcher`` + SALT 429 admission.

    Non-streaming ``ChatMicroBatcher`` path is inherited untouched from ``OpenAIChatAdapter``.
    Streaming ``stream=True`` requests dispatch concurrently through ``dispatcher`` without
    holding ``self.batcher._engine_lock`` across token generation. When ``engine`` is a
    lifecycle-managed subprocess proxy (such as ``SubprocessIdleEngineManager``), streaming
    automatically delegates through a SALT-guarded subprocess proxy with zero overhead for
    normal in-process engines.
    """

    def __init__(
        self,
        engine: Any,
        *,
        dispatcher: ContinuousStreamingDispatcher | None = None,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float = 0.0,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
        model_name: str | None = None,
        owned_by: str = "local",
        extra_key: str = "fast_chat",
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        default_whitespace_flexible: bool | None = True,
        extra_health: Callable[[Any], dict[str, Any]] | None = None,
        backend: RollingSlotBackend | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool = True,
    ) -> None:
        super().__init__(
            engine,
            model_name=model_name,
            owned_by=owned_by,
            extra_key=extra_key,
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
            default_whitespace_flexible=default_whitespace_flexible,
            extra_health=extra_health,
            prefix_disk_dir=prefix_disk_dir,
            prefix_disk_budget_mb=prefix_disk_budget_mb,
            prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
            include_agx_telemetry=include_agx_telemetry,
        )
        if dispatcher is not None:
            self.dispatcher: Any = dispatcher
        elif (
            backend is None
            and _has_lifecycle_api(engine)
            and not _has_inprocess_slot_model(engine)
            and callable(getattr(engine, "generate_chat_stream", None))
        ):
            self.dispatcher = _SubprocessStreamDispatcher(
                engine,
                max_concurrent_streams=max_concurrent_streams,
                min_free_mem_gib=min_free_mem_gib,
                per_stream_mem_gib=per_stream_mem_gib,
                retry_after_sec=retry_after_sec,
                free_mem_reader=free_mem_reader,
                memory_guard=memory_guard,
            )
        else:
            self.dispatcher = ContinuousStreamingDispatcher(
                engine,
                backend=backend,
                max_concurrent_streams=max_concurrent_streams,
                min_free_mem_gib=min_free_mem_gib,
                per_stream_mem_gib=per_stream_mem_gib,
                retry_after_sec=retry_after_sec,
                free_mem_reader=free_mem_reader,
                memory_guard=memory_guard,
                engine_lock=self.batcher._engine_lock,
            )
        if prefix_disk_dir is not None:
            self._attached_prefix_disk_stores.extend(
                attach_prefix_disk_store(
                    self,
                    prefix_disk_dir,
                    prefix_disk_budget_mb=prefix_disk_budget_mb,
                    prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
                )
            )
        # Override base `_engine_generate_chat_stream` which held `_engine_lock` for the full stream.
        self.generate_chat_stream = self._rolling_generate_chat_stream  # type: ignore[method-assign]

    def _rolling_generate_chat_stream(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        return self.dispatcher.stream_chat(messages, **kwargs)

    def handle_chat_completion(
        self,
        req: dict[str, Any],
        *,
        model_name: str | None = None,
    ) -> tuple[int, dict[str, Any] | Iterable[dict[str, Any]], bool]:
        try:
            return super().handle_chat_completion(req, model_name=model_name)
        except StreamAdmissionRejectedError as exc:
            return 429, exc.to_openai_error(), False

    def health_info(self, *, include_agx: bool | None = None) -> dict[str, Any]:
        payload = super().health_info(include_agx=include_agx)
        payload["rolling_sse"] = self.dispatcher.stats()
        if _has_lifecycle_api(self.engine):
            payload["lifecycle"] = self.engine.status()
        return payload

    def close(self) -> None:
        self.dispatcher.close()


def make_rolling_chat_handler(
    adapter: RollingOpenAIChatAdapter,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    enable_anthropic: bool = True,
    enable_responses: bool = True,
    enable_batches: bool = True,
    enable_ollama: bool = True,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
):
    """Build an OpenAI + Anthropic + Responses + Batches + Ollama HTTP handler with concurrent SSE + HTTP 429."""
    from urllib.parse import unquote

    class RollingChatHandler(JsonHTTPHandler):
        pass

    RollingChatHandler.max_body_bytes = int(max_body_bytes)

    def _send_json_with_headers(
        self: JsonHTTPHandler,
        status: int,
        payload: dict[str, Any],
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(str(hk), str(hv))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self: JsonHTTPHandler) -> None:
        if self.path in ("/health", "/v1/health"):
            self._send_json(200, adapter.health_info())
        elif self.path in ("/v1/lifecycle", "/lifecycle"):
            eng = getattr(adapter, "engine", None)
            if _has_lifecycle_api(eng):
                self._send_json(200, {"model": adapter.model_name, "lifecycle": eng.status()})
            else:
                self._send_error(404, f"Lifecycle endpoint not enabled for model `{adapter.model_name}`")
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by}],
                },
            )
        elif self.path.startswith("/v1/models/"):
            req_id = unquote(self.path[len("/v1/models/") :])
            if req_id == adapter.model_name:
                self._send_json(200, {"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by})
            else:
                self._send_error(404, f"Model `{req_id}` not found")
        else:
            self._send_error(404, f"Not found: {self.path}")

    def do_POST(self: JsonHTTPHandler) -> None:
        if self.path in ("/v1/lifecycle/evict", "/lifecycle/evict"):
            eng = getattr(adapter, "engine", None)
            if _has_lifecycle_api(eng):
                evicted = bool(eng.evict_now())
                self._send_json(
                    200,
                    {"model": adapter.model_name, "evicted": evicted, "lifecycle": eng.status()},
                )
            else:
                self._send_error(404, f"Lifecycle endpoint not enabled for model `{adapter.model_name}`")
            return
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/chat/completions", "/completions"):
            self._send_error(404, f"Not found: {self.path}")
            return
        req = self._read_json_body()
        if req is None:
            return
        _set_openai_response_headers(None)
        try:
            if self.path.endswith("/chat/completions"):
                status, payload, is_sse = adapter.handle_chat_completion(req)
            else:
                status, payload, is_sse = adapter.handle_completion(req)
            resp_headers = _pop_openai_response_headers()

            if is_sse and status == 200:
                self._send_sse(payload, extra_headers=resp_headers)  # type: ignore[arg-type]
            elif status == 429 and isinstance(payload, dict):
                retry_sec = int(payload.get("error", {}).get("retry_after_sec", DEFAULT_RETRY_AFTER_SEC))
                _send_json_with_headers(
                    self,
                    429,
                    payload,
                    extra_headers={"Retry-After": str(max(1, retry_sec))},
                )
            else:
                self._send_json(status, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
        except StreamAdmissionRejectedError as exc:
            _pop_openai_response_headers()
            _send_json_with_headers(
                self,
                429,
                exc.to_openai_error(),
                extra_headers={"Retry-After": str(exc.retry_after_sec)},
            )
        except ValueError as exc:
            _pop_openai_response_headers()
            self._send_error(400, str(exc))
        except Exception as exc:
            _pop_openai_response_headers()
            if getattr(exc, "status_code", None) == 429:
                retry_after = max(1, int(getattr(exc, "retry_after_sec", DEFAULT_RETRY_AFTER_SEC)))
                _send_json_with_headers(
                    self,
                    429,
                    {"error": {"message": str(exc), "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            self._send_error(500, str(exc), err_type="server_error")

    def do_DELETE(self: JsonHTTPHandler) -> None:
        dispatch_delete_session_http(self, adapter=adapter)

    RollingChatHandler.do_GET = do_GET  # type: ignore[method-assign]
    RollingChatHandler.do_POST = do_POST  # type: ignore[method-assign]
    RollingChatHandler.do_DELETE = do_DELETE  # type: ignore[method-assign]
    handler: type[JsonHTTPHandler] = RollingChatHandler
    if enable_anthropic:
        from .anthropic_api import attach_anthropic_routes

        handler = attach_anthropic_routes(handler, adapter=adapter)
    resp_store = None
    if enable_responses:
        from .responses_api import ResponseStore, attach_responses_routes

        resp_store = ResponseStore()
        handler = attach_responses_routes(handler, adapter=adapter, response_store=resp_store)
    if enable_batches:
        from .batch_api import attach_batch_routes

        handler = attach_batch_routes(handler, chat_adapter=adapter, response_store=resp_store)
    if enable_ollama:
        from .ollama_api import attach_ollama_routes

        handler = attach_ollama_routes(handler, chat_adapter=adapter, model_metadata=model_metadata)
    return handler


class RollingChatHTTPServer(ManagedHTTPServer):
    """Context-managed HTTP server running ``RollingOpenAIChatAdapter`` with clean shutdown."""

    def __init__(
        self,
        adapter: RollingOpenAIChatAdapter,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        mlx_cache_limit_mb: int | None = 512,
        use_wired_limit: bool | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool | None = None,
    ) -> None:
        self.adapter = adapter
        if include_agx_telemetry is not None:
            adapter.include_agx_telemetry = bool(include_agx_telemetry)
        if prefix_disk_dir is not None:
            attach_prefix_disk_store(
                adapter,
                prefix_disk_dir,
                prefix_disk_budget_mb=prefix_disk_budget_mb,
                prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
            )
        super().__init__(
            make_rolling_chat_handler(adapter, max_body_bytes=max_body_bytes),
            host=host,
            port=port,
            mlx_cache_limit_mb=mlx_cache_limit_mb,
            use_wired_limit=use_wired_limit,
        )

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.adapter.close()


__all__ = [
    "CallbackRollingSlotBackend",
    "ContinuousStreamingDispatcher",
    "DEFAULT_MAX_STREAMS_DENSE_24GB",
    "DEFAULT_MAX_STREAMS_GDN_24GB",
    "DEFAULT_MAX_STREAMS_GDN_48GB",
    "DEFAULT_MAX_STREAMS_MOE256_24GB",
    "DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB",
    "DEFAULT_MIN_FREE_MEM_GIB",
    "DEFAULT_RADIXFLOW_MAX_SKIPS",
    "DEFAULT_RETRY_AFTER_SEC",
    "DEFAULT_SLOT_DOC_CAP",
    "Gemma4RollingSlotBackend",
    "GptOssRollingSlotBackend",
    "PreparedStreamRequest",
    "Qwen3RollingSlotBackend",
    "Qwen4RollingSlotBackend",
    "RollingChatHTTPServer",
    "RollingOpenAIChatAdapter",
    "RollingSlotBackend",
    "SaltAdmissionController",
    "SaltAdmissionTicket",
    "SlotStepOutput",
    "StreamAdmissionRejectedError",
    "StreamingGeneratorSlotBackend",
    "build_rolling_slot_backend",
    "detect_engine_profile",
    "flush_utf8_delta",
    "make_rolling_chat_handler",
    "make_rolling_slot_backend",
    "resolve_rolling_slot_policy",
    "resolve_safe_max_concurrent_streams",
    "supports_rolling_slot_backend",
]
