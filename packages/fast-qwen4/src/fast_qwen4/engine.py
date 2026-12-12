"""Single-request text, chat, batched rolling, and streaming generation for Qwen4."""

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from threading import RLock
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared._codec_trace import CodecTrace, current_trace, engine_trace, request_digest
from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    gather_topk_stats_mlx,
    is_repeat_loop_abort,
    safe_argmax_1d,
    sample_unconstrained,
    take_ff_prefix,
    try_sample_topk_row,
    validate_json_against_schema,
)
from fast_shared.hw_check import host_phys_memory_bytes, host_phys_memory_gib
from fast_shared.runtime_lessons import LiveMemoryGovernor, resolve_safe_wired_limit_bytes
from fast_shared.suffix_drafter import MOE_SUFFIX_MIN_MATCH_LEN, SessionSuffixTree

from ._checkpoint import MTPWeightsMissingError, load_qwen4_mtp
from ._head import _logit_tile
from .chat import (
    THINK_C,
    THINK_O,
    TOOL_CALL_C,
    TOOL_CALL_O,
    normalize_openai_tool_calls,
    resolve_thinking_controls,
    validate_tools_spec,
)
from .grammar import Qwen4GrammarHelper
from .model import load_qwen4_model
from .paths import resolve_paths
from .ple import (
    PrefillPLEPrefetcher,
    ZipfianPackedPLECache,
    recommended_ple_cache_bytes,
)
from .tokenizer import Qwen4Tokenizer
from .vocab import Qwen4VocabRemapper

_CACHE_LIMIT = 256 << 20
_LIMIT_LOCK = RLock()
_LIMIT_USERS = 0
_LIMIT_RESTORE = []
_WIRED_LIMIT = None


def _metal_active():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _set_cap(name, limit, *, zero_is_unset=False):
    setter = getattr(mx, name, None)
    if not callable(setter) or limit <= 0:
        return
    try:
        old = setter(limit)
        if (old != 0 or not zero_is_unset) and old <= limit:
            setter(old)
            return old
        _LIMIT_RESTORE.append((setter, old))
        return limit
    except (RuntimeError, ValueError, NotImplementedError):
        pass


class Qwen4MemoryLimits:
    """Share process-wide MLX memory caps and restore them after the last user."""

    def __init__(self):
        self._active = False

    def __enter__(self):
        global _LIMIT_USERS, _WIRED_LIMIT
        with _LIMIT_LOCK:
            if self._active or not _metal_active():
                return self
            if _LIMIT_USERS == 0:
                _set_cap("set_cache_limit", _CACHE_LIMIT)
                try:
                    dev = mx.device_info()
                    rec = (
                        int(dev.get("max_recommended_working_set_size", 0) or 0)
                        if isinstance(dev, Mapping)
                        else 0
                    )
                    host = host_phys_memory_bytes(default=0)
                    if host <= 0 and isinstance(dev, Mapping):
                        host = int(dev.get("memory_size", 0) or 0)
                    wired_cap = resolve_safe_wired_limit_bytes(
                        host_bytes=host,
                        rec_max_bytes=rec,
                        respect_env=True,
                    )
                    if wired_cap is not None and wired_cap > 0:
                        _WIRED_LIMIT = _set_cap(
                            "set_wired_limit",
                            wired_cap,
                            zero_is_unset=True,
                        )
                except (
                    AttributeError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    NotImplementedError,
                ):
                    pass
            _LIMIT_USERS += 1
            self._active = True
        return self

    def __exit__(self, *_):
        global _LIMIT_USERS, _WIRED_LIMIT
        with _LIMIT_LOCK:
            if self._active:
                self._active = False
                _LIMIT_USERS -= 1
                if _LIMIT_USERS == 0:
                    _WIRED_LIMIT = None
                    while _LIMIT_RESTORE:
                        setter, limit = _LIMIT_RESTORE.pop()
                        try:
                            setter(limit)
                        except (RuntimeError, ValueError, NotImplementedError):
                            pass


@dataclass
class GenerationItem:
    text: str
    token_ids: list[int]
    finish_reason: str
    telemetry: list[dict[str, float]] | list[list[float]] | None = None
    message: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str | None = None
    parsed: Any = None
    valid_json: bool = False
    valid_schema: bool = False
    tool_calls: list[dict[str, Any]] | None = None
    thinking_tokens: int = 0
    answer_tokens: int = 0
    protocol_tokens: int = 0


def _stats_to_telemetry_dict(
    raw_stats: Sequence[float],
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Normalize Qwen4's 4-float `[lse_all, h_pre, top2_margin, lse_valid]` row to `ExtractConf` dict."""
    out: dict[str, float] = {
        "lse_all": float(raw_stats[0]),
        "h_pre": float(raw_stats[1]),
        "top2_margin": float(raw_stats[2]),
        "lse_valid": float(raw_stats[3]),
    }
    if was_masked:
        out["mask_fallback"] = 1.0
    return out


def _parse_schema_dict(schema: Any) -> dict[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, Mapping):
        return dict(schema)
    if isinstance(schema, str):
        try:
            loaded = json.loads(schema)
        except ValueError:
            return None
        return loaded if isinstance(loaded, dict) else None
    return None


def _populate_json_validity(
    item: GenerationItem,
    *,
    json_schema: str | Mapping[str, Any] | None,
    grammar_helper: Qwen4GrammarHelper | None = None,
) -> GenerationItem:
    """Populate `parsed`, `valid_json`, and `valid_schema` from answer text and grammar."""
    text = item.text or ""
    parsed: Any = None
    valid_json = False
    valid_schema = False
    if json_schema is not None:
        schema_dict = _parse_schema_dict(json_schema)
        try:
            parsed = json.loads(text)
            valid_json = True
        except Exception:
            parsed = None
            valid_json = False
        if valid_json:
            schema_ok = True
            if schema_dict is not None:
                try:
                    validate_json_against_schema(parsed, schema_dict)
                except Exception:
                    schema_ok = False
            if schema_ok and grammar_helper is not None and item.token_ids:
                try:
                    schema_ok = bool(
                        grammar_helper.validate_token_sequence(item.token_ids)
                    )
                except Exception:
                    schema_ok = False
            valid_schema = schema_ok
    else:
        stripped = text.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
                valid_json = True
            except Exception:
                parsed = None
                valid_json = False
        valid_schema = valid_json
    item.parsed = parsed
    item.valid_json = valid_json
    item.valid_schema = valid_schema
    return item


def _apply_assistant_parsing(
    item: GenerationItem,
    tokenizer: Qwen4Tokenizer,
    *,
    tools: Sequence[dict] | None = None,
    effort: str = "off",
    reasoning_override: str | None = None,
    is_two_pass: bool = False,
) -> GenerationItem:
    """Parse assistant body IDs before special-token stripping into content, reasoning, and OpenAI tool calls."""
    body = list(item.token_ids)
    if not is_two_pass and effort != "off":
        body = list(tokenizer.encode(THINK_O, allow_special=True)) + body
    try:
        parsed_msg = tokenizer.parse_assistant_response_ids(body, tools=tools)
    except ValueError:
        # Incomplete <think> or <tool_call> markup: never emit a tool call ID
        # and never promote finish_reason to "tool_calls".
        item.tool_calls = None
        if reasoning_override is not None:
            item.reasoning = reasoning_override
        item.text = tokenizer.decode(item.token_ids, skip_special_tokens=True)
        item.message = {
            "reasoning_content": item.reasoning,
            "content": item.text or None,
            "tool_calls": [],
        }
        return item

    reasoning_text = (
        reasoning_override
        if reasoning_override is not None
        else parsed_msg.get("reasoning_content")
    )
    if reasoning_text is not None:
        item.reasoning = reasoning_text
    raw_calls = parsed_msg.get("tool_calls") or []
    content_val = parsed_msg.get("content")
    item.text = content_val or ""
    item.message = {
        "reasoning_content": reasoning_text,
        "content": content_val,
        "tool_calls": raw_calls,
    }
    if raw_calls:
        item.tool_calls = normalize_openai_tool_calls(raw_calls)
        item.finish_reason = "tool_calls"
    else:
        item.tool_calls = None
    return item


def _infer_model_name(model_dir_arg: Any, resolved_dir: Path | None, model: Any) -> str:
    if resolved_dir is not None:
        path = Path(resolved_dir)
        if (
            path.parent.name == "snapshots"
            and path.parent.parent.name.startswith("models--")
        ):
            raw = path.parent.parent.name[len("models--") :]
            return raw.replace("--", "/", 1)
        if path.name:
            return path.name
    if isinstance(model_dir_arg, str) and model_dir_arg.strip():
        return model_dir_arg.strip()
    existing = getattr(model, "model_name", None)
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    return "fast-qwen4"


def _prepare_messages_with_system(
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    if system_prompt and (
        not out or out[0].get("role") not in ("system", "developer")
    ):
        out.insert(0, {"role": "system", "content": str(system_prompt)})
    return out


def _flush_utf8_delta(
    tokenizer: Qwen4Tokenizer,
    token_ids: Sequence[int],
    emitted_chars: int,
    *,
    final: bool = False,
) -> tuple[str, int]:
    """Decode incrementally while holding back incomplete trailing UTF-8 replacement chars."""
    decoded = tokenizer.decode(list(token_ids), skip_special_tokens=True)
    if not final and decoded.endswith("\ufffd"):
        trimmed = decoded.rstrip("\ufffd")
        if len(trimmed) > emitted_chars:
            return trimmed[emitted_chars:], len(trimmed)
        return "", emitted_chars
    if len(decoded) > emitted_chars:
        return decoded[emitted_chars:], len(decoded)
    return "", emitted_chars


_DEFAULT_AUTO_SUFFIX_CASCADE: bool = True
_MAX_SESSION_DRAFTER_BYTES: int = 4 * 1024 * 1024


def _normalize_speculative(speculative: bool | str | None) -> bool | None:
    if speculative is None or speculative == "auto":
        return None
    if isinstance(speculative, bool):
        return speculative
    raise ValueError(
        f"speculative must be None, 'auto', False, or True; got {speculative!r}"
    )


def _normalize_suffix_cascade(suffix_cascade: bool | str | None) -> bool | None:
    if suffix_cascade is None or suffix_cascade == "auto":
        return None
    if isinstance(suffix_cascade, bool):
        return suffix_cascade
    raise ValueError(
        f"suffix_cascade must be None, 'auto', False, or True; got {suffix_cascade!r}"
    )


def _json_brackets_open(data):
    depth = 0
    quoted = escaped = False
    for b in data:
        if quoted:
            if escaped:
                escaped = False
            elif b == ord("\\"):
                escaped = True
            elif b == ord('"'):
                quoted = False
        elif b == ord('"'):
            quoted = True
        elif b in b"[{":
            depth += 1
        elif b in b"]}":
            depth -= 1
    return quoted or depth > 0


# Promoted from 32768 -> 8192 (`fs-4v6l`): live M4 Pro transient-BF16 prefill + post-prefill release
# with per-layer Haar seeds and `jensen_beta=0.0` passed 32/32 (100.0%) exact score parity vs BF16
# across MQAR & NoLiMa 8K-16K (`0 B` residual pooled keys, 8.00x smaller active indexer RAM,
# 0.996x @ 16K / 1.038x @ 32K live decode); `< 8192` and `b_slots >= 2` stay exact `bf16`.
QSA_INDEXER_AUTO_MIN_CAPACITY: int = 8192
QSA_KV_AUTO_MIN_CAPACITY: int = 16384
QSA_KV_AUTO_TOTAL_TOKENS: int = 65536
_VALID_INDEXER_MODES = ("auto", "bf16", "rb2_112_32b", "composed_jensen_32b")
_VALID_KV_MODES = ("bf16", "q8", "q4_quarot", "auto")


def resolve_qsa_indexer_mode(
    indexer_mode: str,
    *,
    capacity: int,
    b_slots: int = 1,
    index_head_dim: int = 128,
    mrope: bool = False,
) -> str:
    """Resolve QSA Lightning Indexer cache mode (`fs-xmi1`, `fs-4v6l`).

    `'auto'` activates `'rb2_112_32b'` (8x smaller active indexer RAM, `0 B` residual
    pooled keys via default transient-BF16 prefill + post-prefill release and
    `jensen_beta=0.0`, verified 32/32 exact score parity vs BF16 across 8K-16K
    MQAR/NoLiMa, `0.996x` @ 16K / `1.038x` @ 32K live decode) when `b_slots == 1`,
    `capacity >= 8192` (`QSA_INDEXER_AUTO_MIN_CAPACITY`), and `index_head_dim == 128`.
    Capacities `< 8192`, `b_slots >= 2`, and non-128 `index_head_dim` stay exact `'bf16'`.
    """
    mode = str(indexer_mode)
    if mode not in _VALID_INDEXER_MODES:
        raise ValueError(
            f"indexer_mode must be 'auto', 'bf16', 'rb2_112_32b', or 'composed_jensen_32b'; got {indexer_mode!r}"
        )
    if mode == "auto":
        if (
            int(b_slots) == 1
            and int(capacity) >= QSA_INDEXER_AUTO_MIN_CAPACITY
            and int(index_head_dim) == 128
        ):
            return "rb2_112_32b"
        return "bf16"
    if mode == "composed_jensen_32b":
        if mrope or int(b_slots) != 1 or int(index_head_dim) != 128:
            return "bf16"
        return "composed_jensen_32b"
    if mode == "rb2_112_32b":
        return "rb2_112_32b" if int(index_head_dim) == 128 else "bf16"
    return "bf16"


def resolve_qsa_kv_mode(
    kv_mode: str,
    *,
    capacity: int,
    b_slots: int = 1,
    head_dim: int = 256,
) -> str:
    """Resolve QSA KV precision (`fs-xmi1`), keeping `'bf16'` at `<= 8K` (`Dead-Ends Row 20/48`) and `'q4_quarot'` on long-context/heavy-batch regimes."""
    mode = str(kv_mode)
    if mode not in _VALID_KV_MODES:
        raise ValueError(
            f"kv_mode must be 'bf16', 'q8', 'q4_quarot', or 'auto'; got {kv_mode!r}"
        )
    if mode != "auto":
        return mode
    if int(head_dim) < 64 or int(head_dim) % 64 != 0:
        return "bf16"
    cap = max(1, int(capacity))
    slots = max(1, int(b_slots))
    if cap >= QSA_KV_AUTO_MIN_CAPACITY or (slots * cap) >= QSA_KV_AUTO_TOTAL_TOKENS:
        return "q4_quarot"
    return "bf16"


class FastQwen4Engine:
    """Load a local checkpoint or preset and reuse it across generation requests."""

    def __init__(
        self,
        model_dir=None,
        *,
        local_files_only=True,
        model=None,
        tokenizer=None,
        vocab_out=None,
        home=None,
        prefill_chunk_size=512,
        gdn_state_mode="fp32",
        kv_mode="auto",
        indexer_mode="auto",
        indexer_jensen_beta: float | None = None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = True,
        load_mtp="auto",
        load_vision: bool = False,
        vision_model=None,
        e8_dir: str | Path | None = None,
        e8_backend: str = "auto",
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        l5_fused_swiglu_min_rows: int = 256,
        xort_dir: str | Path | None = None,
        proud_basis: str | Path | None = None,
        prefix_cache_mb: int | str | None = "auto",
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_codec: str = "auto",
        suffix_cascade: bool | str | None = "auto",
        session_drafter_max_bytes: int = _MAX_SESSION_DRAFTER_BYTES,
        max_drafter_sessions: int = 8,
        **load_options,
    ):
        if prefill_chunk_size < 1:
            raise ValueError("prefill_chunk_size must be positive")
        if kv_mode not in _VALID_KV_MODES:
            raise ValueError(
                f"kv_mode must be 'bf16', 'q8', 'q4_quarot', or 'auto'; got {kv_mode!r}"
            )
        if indexer_mode not in _VALID_INDEXER_MODES:
            raise ValueError(
                f"indexer_mode must be 'auto', 'bf16', 'rb2_112_32b', or 'composed_jensen_32b'; got {indexer_mode!r}"
            )
        if indexer_jensen_beta is not None and (
            not np.isfinite(float(indexer_jensen_beta))
            or float(indexer_jensen_beta) < 0.0
        ):
            raise ValueError(
                f"indexer_jensen_beta must be finite and >= 0; got {indexer_jensen_beta!r}"
            )
        if indexer_seed is not None and (
            isinstance(indexer_seed, bool)
            or not isinstance(indexer_seed, int)
            or indexer_seed < 0
        ):
            raise ValueError(
                f"indexer_seed must be None or a non-negative integer; got {indexer_seed!r}"
            )
        if load_mtp not in ("auto", False, True):
            raise ValueError(
                f"load_mtp must be 'auto', False, or True; got {load_mtp!r}"
            )
        if e8_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"e8_backend must be 'auto', 'nax', or 'simdgroup'; got {e8_backend!r}"
            )
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"l5_backend must be 'auto', 'nax', or 'simdgroup'; got {l5_backend!r}"
            )
        if l5_fused_swiglu_min_rows < 0:
            raise ValueError(
                f"l5_fused_swiglu_min_rows must be >= 0; got {l5_fused_swiglu_min_rows!r}"
            )
        if isinstance(prefix_disk_budget_mb, bool) or int(prefix_disk_budget_mb) < 0:
            raise ValueError(
                f"prefix_disk_budget_mb must be >= 0; got {prefix_disk_budget_mb!r}"
            )
        if isinstance(prefix_disk_snapshot_stride, bool) or int(prefix_disk_snapshot_stride) < 0:
            raise ValueError(
                f"prefix_disk_snapshot_stride must be >= 0; got {prefix_disk_snapshot_stride!r}"
            )
        norm_suffix_cascade = _normalize_suffix_cascade(suffix_cascade)
        if (
            isinstance(session_drafter_max_bytes, (bool, np.bool_))
            or int(session_drafter_max_bytes) < 65_536
            or int(session_drafter_max_bytes) > _MAX_SESSION_DRAFTER_BYTES
        ):
            raise ValueError(
                "session_drafter_max_bytes must be in [65536, 4194304]; "
                f"got {session_drafter_max_bytes!r}"
            )
        if isinstance(max_drafter_sessions, (bool, np.bool_)) or int(max_drafter_sessions) < 1:
            raise ValueError(
                f"max_drafter_sessions must be >= 1; got {max_drafter_sessions!r}"
            )
        if prefix_cache_mb is None or prefix_cache_mb == 0:
            resolved_prefix_budget_bytes: int | None = 0
        elif isinstance(prefix_cache_mb, str) and prefix_cache_mb.strip().lower() == "auto":
            resolved_prefix_budget_bytes = None
        else:
            if isinstance(prefix_cache_mb, bool) or int(prefix_cache_mb) < 0:
                raise ValueError(
                    f"prefix_cache_mb must be 'auto', None, or >= 0; got {prefix_cache_mb!r}"
                )
            resolved_prefix_budget_bytes = int(prefix_cache_mb) << 20
        self.prefix_cache_mb = prefix_cache_mb
        self._prefix_budget_bytes: int | None = resolved_prefix_budget_bytes
        self.prefix_disk_dir: Path | None = (
            Path(prefix_disk_dir) if prefix_disk_dir is not None else None
        )
        self.prefix_disk_budget_mb: int = int(prefix_disk_budget_mb)
        self.prefix_disk_min_tokens: int = int(prefix_disk_min_tokens)
        self.prefix_disk_admission_min_hits: int = int(prefix_disk_admission_min_hits)
        self.prefix_disk_pin_sessions: bool = bool(prefix_disk_pin_sessions)
        self.prefix_disk_snapshot_stride: int = int(prefix_disk_snapshot_stride)
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prefix_disk_store: Any | None = None
        if prefix_disk_dir is not None and resolved_prefix_budget_bytes != 0:
            from fast_shared.prefix_disk import PrefixDiskStore

            self.prefix_disk_store = PrefixDiskStore(
                prefix_disk_dir,
                disk_byte_budget=self.prefix_disk_budget_mb << 20,
                min_disk_tokens=self.prefix_disk_min_tokens,
                admission_min_hits=self.prefix_disk_admission_min_hits,
                pin_session=self.prefix_disk_pin_sessions,
                snapshot_codec=self.prefix_disk_snapshot_codec,
            )
        self._lock = RLock()
        self._limits = Qwen4MemoryLimits()
        self._memory_governor = LiveMemoryGovernor()
        self._closed = False
        self.model = None
        self.vision_model = vision_model
        self._load_vision_opt = bool(load_vision)
        self.prefill_chunk_size = prefill_chunk_size
        self.gdn_state_mode = gdn_state_mode
        self.kv_mode = str(kv_mode)
        self.indexer_mode = str(indexer_mode)
        self.indexer_jensen_beta = (
            None if indexer_jensen_beta is None else float(indexer_jensen_beta)
        )
        self.indexer_seed: int | None = (
            None if indexer_seed is None else int(indexer_seed)
        )
        self.indexer_transient_bf16_prefill: bool = bool(indexer_transient_bf16_prefill)
        self._load_mtp_policy = load_mtp
        self._suffix_cascade_policy: bool | None = norm_suffix_cascade
        self._session_drafter_max_bytes: int = int(session_drafter_max_bytes)
        self._max_drafter_sessions: int = int(max_drafter_sessions)
        self._session_drafters: OrderedDict[str, SessionSuffixTree] = OrderedDict()
        self._ephemeral_suffix_drafter: SessionSuffixTree | None = None
        self._active_stream: bool = False
        self._mtp_unavailable = False
        self._model_dir = None
        self.last_mtp_stats = None
        self._rolling_cache: dict[tuple[int, str], Any] = {}
        self._ple_packed_caches: dict[int, ZipfianPackedPLECache] | None = None
        self.model_name = "fast-qwen4"
        self._limits.__enter__()
        try:
            if model is None:
                paths = resolve_paths(home)
                directory = paths.resolve_model_dir(
                    model_dir, local_files_only=local_files_only
                )
                self._model_dir = directory
                tokenizer = tokenizer or Qwen4Tokenizer(directory)
                if vocab_out not in (None, "full", "off"):
                    load_options["vocab_remapper"] = Qwen4VocabRemapper(
                        tokenizer,
                        profile=vocab_out,
                        cache_dir=paths.vocab_dir,
                    )
                # Exclude checkpoint padding rows from text and grammar sampling.
                load_options.setdefault(
                    "active_vocab_size", tokenizer.mapped_vocab_size
                )
                # Defer MTP tensor loading until the first eligible B=1 request.
                load_options["load_mtp"] = False
                if e8_dir is not None:
                    load_options["e8_dir"] = e8_dir
                    load_options["e8_backend"] = e8_backend
                if l5_dir is not None:
                    load_options["l5_dir"] = l5_dir
                    load_options["l5_backend"] = l5_backend
                    load_options["l5_fused_swiglu_min_rows"] = l5_fused_swiglu_min_rows
                model = load_qwen4_model(directory, **load_options)
            else:
                self._model_dir = getattr(model, "_model_dir", None)
            self.model = model
            self.proud_runtime: Any | None = None
            if proud_basis is not None:
                from fast_shared.subspace_adapter import ProudAdapterRuntime, load_proud_adapter_npz

                self.proud_runtime = ProudAdapterRuntime(self.model, load_proud_adapter_npz(proud_basis))
            self._e8_dir = getattr(model, "_e8_dir", None)
            self._e8_backend = getattr(model, "_e8_backend", None)
            self._l5_dir = getattr(model, "_l5_dir", None)
            self._l5_backend = getattr(model, "_l5_backend", None)
            self._xort_installed_layers: tuple[int, ...] = ()
            self._xort_dir: Path | None = None
            if xort_dir is not None:
                from fast_shared.xort_io import install_xort_adapters_from_dir

                self._xort_installed_layers = tuple(install_xort_adapters_from_dir(self.model, xort_dir))
                self._xort_dir = Path(xort_dir).expanduser().resolve()
            self.model_name = _infer_model_name(model_dir, self._model_dir, self.model)
            if tokenizer is None:
                raise ValueError(
                    "A tokenizer is required when passing a prebuilt Qwen4 model"
                )
            self.tokenizer = tokenizer
            self.new_to_old = (
                np.arange(model.active_vocab_size, dtype=np.int32)
                if model.sample_indices is None
                else model.sample_indices
            )
            self.old_to_new = np.full(model.active_vocab_size, -1, dtype=np.int32)
            self.old_to_new[self.new_to_old] = np.arange(
                len(self.new_to_old), dtype=np.int32
            )
            self.stop_ids = frozenset(
                (
                    tokenizer.eos_token_id,
                    tokenizer.endoftext_id,
                    model.config.eos_id,
                )
            )
            if self._load_vision_opt and self.vision_model is None:
                self.ensure_vision_loaded()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Qwen4 engine is closed")
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _proud_batch_scope(
        self,
        *,
        enable_thinking: bool = False,
        use_proud_adapter: bool = True,
    ) -> Iterator[int]:
        """Activate reversible batch-scoped PROUD bypass strictly when non-thinking (`fs-bdfx`)."""
        pr_rt = getattr(self, "proud_runtime", None)
        if pr_rt is None or not bool(use_proud_adapter) or bool(enable_thinking):
            yield 0
            return
        with pr_rt.batch_scope(enabled=True) as n_wrapped:
            yield n_wrapped

    def pin_prefix_session(
        self, token_ids: Sequence[int] | str, *, pinned: bool = True
    ) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        with self._lock:
            pds = self.prefix_disk_store
            if pds is None:
                for rolling_obj in list(self._rolling_cache.values()):
                    ptree = getattr(rolling_obj, "prefix_tree", None)
                    if ptree is not None and getattr(ptree, "disk_store", None) is not None:
                        return bool(ptree.pin_session(token_ids, pinned=pinned))
                return False
            if isinstance(token_ids, str):
                fkey = token_ids
            else:
                from fast_shared.prefix_tree import DEFAULT_CHUNK_TOKENS, ROOT_KEY, chain_key

                chunk_tokens = DEFAULT_CHUNK_TOKENS
                for rolling_obj in list(self._rolling_cache.values()):
                    ptree = getattr(rolling_obj, "prefix_tree", None)
                    if ptree is not None:
                        chunk_tokens = int(ptree.chunk_tokens)
                        break
                if len(token_ids) < chunk_tokens:
                    return False
                fkey = chain_key(ROOT_KEY, token_ids[:chunk_tokens])
            pds.pin_session(fkey, pinned=pinned)
            return True

    def flush_prefix_disk(self) -> int:
        """Flush all eligible RAM prefix chains across cached rolling schedulers to L2 SSD."""
        with self._lock:
            flushed = 0
            for rolling_obj in list(self._rolling_cache.values()):
                ptree = getattr(rolling_obj, "prefix_tree", None)
                if ptree is not None and getattr(ptree, "disk_store", None) is not None:
                    flushed += int(ptree.flush_to_disk())
            return flushed

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Clear all cached `PrefixTree` states across rolling schedulers (and optionally L2 SSD)."""
        with self._lock:
            freed = 0
            for rolling_obj in list(self._rolling_cache.values()):
                ptree = getattr(rolling_obj, "prefix_tree", None)
                if ptree is not None:
                    freed += int(ptree.clear())
            if clear_disk and self.prefix_disk_store is not None:
                self.prefix_disk_store.clear()
            return freed

    def prefix_tree_stats(self) -> dict[str, Any]:
        """Return aggregated `PrefixTree` stats (plus `prefix_disk` telemetry when enabled)."""
        with self._lock:
            trees = [
                getattr(r, "prefix_tree", None)
                for r in list(self._rolling_cache.values())
                if getattr(r, "prefix_tree", None) is not None
            ]
            if not trees:
                out: dict[str, Any] = {
                    "chunk_tokens": 256,
                    "byte_budget": (
                        0 if self._prefix_budget_bytes == 0 else int(self._prefix_budget_bytes or 0)
                    ),
                    "bytes_held": 0,
                    "node_count": 0,
                    "snapshot_count": 0,
                    "hits": 0,
                    "misses": 0,
                    "reused_tokens": 0,
                    "matched_but_replayed_tokens": 0,
                    "evicted_nodes": 0,
                    "rolling_hit_rate": 0.0,
                    "circuit_breaker_open": False,
                    "admission_min_hits": 2,
                }
            elif len(trees) == 1:
                out = dict(trees[0].stats())
            else:
                first = dict(trees[0].stats())
                out = dict(first)
                for key in (
                    "bytes_held",
                    "node_count",
                    "snapshot_count",
                    "hits",
                    "misses",
                    "reused_tokens",
                    "matched_but_replayed_tokens",
                    "evicted_nodes",
                ):
                    out[key] = sum(int(t.stats().get(key, 0)) for t in trees)
            if self.prefix_disk_store is not None:
                out["prefix_disk"] = self.prefix_disk_store.stats()
            return out

    def _ensure_session_drafter_state(self) -> OrderedDict[str, SessionSuffixTree]:
        sessions = getattr(self, "_session_drafters", None)
        if sessions is None:
            sessions = OrderedDict()
            self._session_drafters = sessions
        if not hasattr(self, "_session_drafter_max_bytes"):
            self._session_drafter_max_bytes = _MAX_SESSION_DRAFTER_BYTES
        if not hasattr(self, "_max_drafter_sessions"):
            self._max_drafter_sessions = 8
        if not hasattr(self, "_ephemeral_suffix_drafter"):
            self._ephemeral_suffix_drafter = None
        return sessions

    def get_or_create_session_drafter(self, session_id: str) -> SessionSuffixTree:
        """Return (or lazily allocate) a bounded-LRU `SessionSuffixTree` (`<= 4 MiB`) for `session_id`."""
        with self._lock:
            sessions = self._ensure_session_drafter_state()
            sid = str(session_id)
            existing = sessions.get(sid)
            if existing is not None:
                sessions.move_to_end(sid)
                return existing
            max_sess = max(1, int(getattr(self, "_max_drafter_sessions", 8)))
            while len(sessions) >= max_sess:
                sessions.popitem(last=False)
            max_b = max(
                65_536,
                min(
                    _MAX_SESSION_DRAFTER_BYTES,
                    int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
                ),
            )
            drafter = SessionSuffixTree(
                max_bytes=max_b,
                min_ngram=MOE_SUFFIX_MIN_MATCH_LEN,
                adaptive_gate=True,
            )
            sessions[sid] = drafter
            return drafter

    def _check_no_active_stream(self, op_name: str) -> None:
        """Fail closed if a `generate_chat_stream` generator is currently active on this engine."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                f"Cannot call {op_name} while a generate_chat_stream is active on this engine"
            )

    @contextmanager
    def _no_active_stream_scope(self, op_name: str) -> Iterator[None]:
        self._check_no_active_stream(op_name)
        yield

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Clear one `session_id` or all cached `SessionSuffixTree` buffers (and ephemeral buffer)."""
        with self._lock:
            self._check_no_active_stream("clear_session_drafters")
            sessions = getattr(self, "_session_drafters", None)
            if session_id is not None:
                if sessions is None:
                    return 0
                return 1 if sessions.pop(str(session_id), None) is not None else 0
            freed = len(sessions) if sessions is not None else 0
            if sessions is not None:
                sessions.clear()
            self._ephemeral_suffix_drafter = None
            return freed

    @contextmanager
    def _stream_scope(self) -> Iterator[None]:
        """Fail closed on same-thread re-entrant `generate_chat_stream` interleaving."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                "Concurrent or re-entrant generate_chat_stream iteration on the same "
                "FastQwen4Engine is not supported"
            )
        self._active_stream = True
        try:
            yield
        finally:
            self._active_stream = False

    def _resolve_cascade_drafter(
        self,
        *,
        suffix_cascade: bool | str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree | None, bool]:
        req_policy = _normalize_suffix_cascade(suffix_cascade)
        if req_policy is False:
            return None, False
        with self._lock:
            if req_policy is True:
                eff_enabled = True
            else:
                eng_policy = getattr(self, "_suffix_cascade_policy", None)
                if eng_policy is False:
                    eff_enabled = False
                elif (
                    eng_policy is True
                    or session_drafter is not None
                    or session_id is not None
                ):
                    eff_enabled = True
                else:
                    eff_enabled = bool(_DEFAULT_AUTO_SUFFIX_CASCADE)
            if not eff_enabled:
                return None, False
            if session_drafter is not None:
                return session_drafter, True
            if session_id is not None:
                return self.get_or_create_session_drafter(session_id), True
            self._ensure_session_drafter_state()
            if self._ephemeral_suffix_drafter is None:
                max_b = max(
                    65_536,
                    min(
                        _MAX_SESSION_DRAFTER_BYTES,
                        int(
                            getattr(
                                self,
                                "_session_drafter_max_bytes",
                                _MAX_SESSION_DRAFTER_BYTES,
                            )
                        ),
                    ),
                )
                self._ephemeral_suffix_drafter = SessionSuffixTree(
                    max_bytes=max_b,
                    min_ngram=MOE_SUFFIX_MIN_MATCH_LEN,
                    adaptive_gate=True,
                )
            else:
                self._ephemeral_suffix_drafter.reset_session()
            return self._ephemeral_suffix_drafter, False

    def close(self):
        with self._lock:
            self._check_no_active_stream("close")
            if not self._closed:
                self._closed = True
                for rolling_obj in list(self._rolling_cache.values()):
                    ptree = getattr(rolling_obj, "prefix_tree", None)
                    if ptree is not None and getattr(ptree, "disk_store", None) is not None:
                        try:
                            ptree.flush_to_disk()
                        except Exception:
                            pass
                self._rolling_cache.clear()
                sessions = getattr(self, "_session_drafters", None)
                if sessions is not None:
                    sessions.clear()
                self._ephemeral_suffix_drafter = None
                self.vision_model = None
                try:
                    if self.model is not None:
                        try:
                            self.model.close()
                        finally:
                            self.model = None
                finally:
                    self._limits.__exit__(None, None, None)

    def ensure_mtp_loaded(self, *, required: bool | None = None) -> bool:
        """Lazily load `mtp.*` tensors on the first eligible `B == 1` request."""
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if self._load_mtp_policy is False:
                if required:
                    raise RuntimeError("MTP loading is prohibited (load_mtp=False)")
                return False
            if self.model.mtp is not None:
                return True
            need = (self._load_mtp_policy is True) if required is None else bool(required)
            if self._mtp_unavailable and not need:
                return False
            if self._model_dir is None:
                self._mtp_unavailable = True
                if need:
                    raise MTPWeightsMissingError(
                        "MTP required but prebuilt model has no mtp module or checkpoint directory"
                    )
                return False
            try:
                load_qwen4_mtp(
                    self.model,
                    self._model_dir,
                    fp32_router=bool(getattr(self.model, "_fp32_router", False)),
                )
            except MTPWeightsMissingError:
                self._mtp_unavailable = True
                if need:
                    raise
                return False
            return True

    @contextmanager
    def capture_execution(self):
        """Collect text generation evidence in the calling context, separate from token telemetry.

        Dispatch counts describe Python kernel submissions, not hardware completion.
        Consume the JSON-ready dictionary after leaving the context.
        """
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if current_trace.get() is not None:
                raise RuntimeError("Nested execution capture is unsupported")
            trace = CodecTrace(self, _WIRED_LIMIT if self._limits._active else None)
            token = current_trace.set(trace)
            try:
                yield trace.result
            except BaseException as exc:
                trace.error(type(exc).__name__)
                raise
            finally:
                current_trace.reset(token)
                trace.finish()

    def resolve_indexer_mode(
        self,
        capacity: int,
        *,
        b_slots: int = 1,
        mrope: bool = False,
    ) -> str:
        """Resolve effective QSA indexer mode for `(capacity, b_slots, mrope)`."""
        cfg = getattr(self.model, "config", None)
        idx_hd = int(getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128)))
        return resolve_qsa_indexer_mode(
            self.indexer_mode,
            capacity=capacity,
            b_slots=b_slots,
            index_head_dim=idx_hd,
            mrope=mrope,
        )

    def resolve_kv_mode(self, capacity: int, *, b_slots: int = 1) -> str:
        """Resolve effective QSA KV precision for `(capacity, b_slots)`."""
        cfg = getattr(self.model, "config", None)
        hd = int(getattr(cfg, "head_dim", 256))
        return resolve_qsa_kv_mode(
            self.kv_mode,
            capacity=capacity,
            b_slots=b_slots,
            head_dim=hd,
        )

    def _make_b1_cache(self, capacity: int, *, mrope: bool = False, kv_mode: str | None = None):
        """Allocate a `B=1` Qwen4 cache, forwarding resolved QSA KV & 32 B/block indexer settings."""
        assert self.model is not None
        eff_indexer = self.resolve_indexer_mode(capacity, b_slots=1, mrope=mrope)
        eff_kv = self.resolve_kv_mode(capacity, b_slots=1) if kv_mode is None else kv_mode
        indexer_opts = {}
        if eff_indexer != "bf16":
            indexer_opts = dict(
                indexer_mode=eff_indexer,
                indexer_jensen_beta=self.indexer_jensen_beta,
                indexer_seed=self.indexer_seed,
                indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
            )
        cache = self.model.make_cache(
            capacity, gdn_state_mode=self.gdn_state_mode, kv_mode=eff_kv, **indexer_opts
        )
        if (trace := engine_trace(self)) is not None:
            trace.admit(
                cache, requested=1, configured=1, admitted=1, capacity=capacity,
                gdn=self.gdn_state_mode, stage="single",
            )
        return cache

    def ensure_vision_loaded(self):
        """Lazily load the cached Qwen4 27L vision tower when requested (`fs-ygtw`)."""
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if self.vision_model is not None:
                return self.vision_model
            from .vision import VisionWeightsMissingError, load_qwen4_vision_tower

            if self._model_dir is None:
                raise VisionWeightsMissingError(
                    "Vision tower required but prebuilt model has no vision_model or checkpoint directory"
                )
            self.vision_model = load_qwen4_vision_tower(self._model_dir, dtype=mx.bfloat16)
            return self.vision_model

    def generate_vlm(
        self,
        image,
        prompt: str | None = None,
        *,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        speculative: bool | str | None = None,
        suffix_cascade: bool | str | None = None,
        session_id: str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        loop_abort: bool = True,
        strip_fences: bool = False,
        enable_thinking: bool = False,
        prompt_first: bool = False,
        use_proud_adapter: bool = True,
    ) -> GenerationItem:
        """Run multimodal M-RoPE VLM generation on one image with native Lightning MTP when eligible."""
        if (
            max_tokens < 0
            or not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        from PIL import Image as _PILImage
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions
        from .vision import (
            QWEN4_IMAGE_TOKEN_ID,
            QWEN4_OCR_PROMPT,
            QWEN4_VISION_END_ID,
            QWEN4_VISION_START_ID,
            build_qwen4_multimodal_prompt,
            qwen4_multimodal_prefill,
            strip_ocr_wrapper,
        )

        speculative = _normalize_speculative(speculative)
        _normalize_suffix_cascade(suffix_cascade)
        prompt_text = QWEN4_OCR_PROMPT if prompt is None else str(prompt)
        pil_img = image if isinstance(image, _PILImage.Image) else _PILImage.open(image).convert("RGB")
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        with self._lock, self._no_active_stream_scope("generate_vlm"), self._proud_batch_scope(
            enable_thinking=bool(enable_thinking),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None
            vis = self.ensure_vision_loaded()
            patch_sz = int(getattr(getattr(vis, "cfg", None), "patch_size", 16))
            merge_sz = int(getattr(vis, "spatial_merge_size", getattr(getattr(vis, "cfg", None), "spatial_merge_size", 2)))
            v_in = build_qwen_vision_inputs(
                pil_img,
                patch_size=patch_sz,
                temporal_patch_size=2,
                merge_size=merge_sz,
                min_pixels=int(min_pixels),
                max_pixels=int(max_pixels),
            )
            grid_list = (
                [v_in.grid_thw]
                if isinstance(v_in.grid_thw[0], (int, np.integer))
                else list(v_in.grid_thw)
            )
            v_emb = vis(mx.array(v_in.pixel_values), grid_list)
            mx.eval(v_emb)  # guard: allow-eval
            n_vis = int(v_emb.shape[0])

            prompt_ids = build_qwen4_multimodal_prompt(
                self.tokenizer,
                n_vis,
                prompt_text,
                enable_thinking=enable_thinking,
                prompt_first=prompt_first,
            )
            pos_3d, rope_delta = compute_mrope_positions(
                prompt_ids,
                image_grid_thw=grid_list,
                image_token_id=QWEN4_IMAGE_TOKEN_ID,
                spatial_merge_size=merge_sz,
            )
            next_rotary_pos = len(prompt_ids) + int(rope_delta)
            cap = len(prompt_ids) + max_tokens + 16
            if cap > self.model.config.max_position_embeddings:
                raise ValueError("Multimodal prompt and generation budget exceed configured context")

            if (
                speculative is not False
                and temperature == 0
                and max_tokens > 1
            ):
                draft_k = self._resolve_mtp_draft_k(
                    has_grammar=False,
                    speculative=speculative,
                )
                if draft_k > 0:
                    from .mtp import MAX_MTP_DRAFT_K, _MtpDraftTracker, run_decode_mtp
                    from .rolling import Qwen4B1State

                    cache = self._make_b1_cache(cap, mrope=True)
                    mtp_tracker = _MtpDraftTracker(
                        self.model, cap + MAX_MTP_DRAFT_K + 4
                    )
                    _, last_streams = qwen4_multimodal_prefill(
                        self.model,
                        prompt_ids,
                        v_emb,
                        pos_3d,
                        cache,
                        chunk_size=self.prefill_chunk_size,
                        mtp_tracker=mtp_tracker,
                        return_streams=True,
                    )
                    b1_state = Qwen4B1State(
                        doc_index=0,
                        phase="answer",
                        cache=cache,
                        next_position=next_rotary_pos,
                        last_streams=last_streams,
                        context_ids=tuple(prompt_ids),
                        output_ids=(),
                        remaining_tokens=max_tokens,
                        grammar=None,
                        matcher=None,
                        rng=np.random.default_rng(seed),
                        temperature=0.0,
                        top_p=float(top_p),
                        stop_ids=self.stop_ids,
                        loop_abort=bool(loop_abort),
                        telemetry=None,
                    )
                    eff_suffix_drafter, preserve_sess = self._resolve_cascade_drafter(
                        suffix_cascade=suffix_cascade,
                        session_drafter=session_drafter,
                        session_id=session_id,
                    )
                    res = run_decode_mtp(
                        self,
                        b1_state,
                        draft_k=draft_k,
                        mtp_tracker=mtp_tracker,
                        adaptive_circuit_breaker=(speculative is None),
                        suffix_drafter=eff_suffix_drafter,
                        preserve_session=preserve_sess,
                        suffix_excluded_ids=frozenset(
                            (
                                QWEN4_VISION_START_ID,
                                QWEN4_VISION_END_ID,
                                QWEN4_IMAGE_TOKEN_ID,
                            )
                        ),
                    )
                    res.prompt_tokens = len(prompt_ids)
                    res.completion_tokens = len(res.token_ids)
                    res.answer_tokens = len(res.token_ids)
                    if strip_fences:
                        res.text = strip_ocr_wrapper(res.text)
                    return res

            cache = self._make_b1_cache(cap, mrope=True)
            last_mixed = qwen4_multimodal_prefill(
                self.model,
                prompt_ids,
                v_emb,
                pos_3d,
                cache,
                chunk_size=self.prefill_chunk_size,
                return_streams=False,
                rope_offset_delta=int(rope_delta),
            )
            hidden = last_mixed[:, -1, :]
            rng = np.random.default_rng(seed)
            output: list[int] = []
            reason = "length"
            for step in range(max_tokens):
                picked, _ = self._choose(
                    hidden,
                    output,
                    None,
                    None,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    telemetry=False,
                    loop_abort=loop_abort,
                )
                if picked in self.stop_ids:
                    reason = "stop"
                    break
                output.append(picked)
                if loop_abort and _is_repeat_abort(output, None, self.tokenizer):
                    reason = "loop"
                    break
                if len(output) < max_tokens:
                    tok_np = np.asarray([[picked]], dtype=np.int32)
                    hidden = self.model.forward_hidden(
                        mx.array(tok_np, dtype=mx.int32),
                        cache,
                        host_token_ids=tok_np,
                    )[:, -1, :]
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            if strip_fences:
                text = strip_ocr_wrapper(text)
            return GenerationItem(
                text,
                output,
                reason,
                None,
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(output),
                answer_tokens=len(output),
            )

    def ocr_image(
        self,
        image,
        *,
        prompt: str | None = None,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        speculative: bool | str | None = False,
        loop_abort: bool = False,
        prompt_first: bool = False,
    ) -> GenerationItem:
        """Transcribe a document image using Qwen4's strict no-preamble OCR prompt.

        Defaults to `speculative=False` (serial B=1 avoids 256-expert T=5 verify fan-out on
        long multimodal prompts; `speculative=True` remains bit-exact) and `loop_abort=False`
        so chat's 4-gram repeat abort does not prematurely cut off ditto-mark/markdown OCR tables.
        """
        return self.generate_vlm(
            image,
            prompt=prompt,
            max_tokens=max_tokens,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            temperature=0.0,
            speculative=speculative,
            loop_abort=loop_abort,
            strip_fences=True,
            enable_thinking=False,
            prompt_first=prompt_first,
        )

    def ocr_images_batch(
        self,
        images: Sequence[Any],
        *,
        prompt: str | None = None,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        speculative: bool | str | None = False,
        loop_abort: bool = False,
        batch_size: int = 4,
        prompt_first: bool = True,
    ) -> list[GenerationItem]:
        """Batch OCR across multiple flagged pages sharing one `QWEN4_OCR_PROMPT` (`fs-xzgh`).

        Processes pages in RAM-bounded waves of `batch_size`, computing the shared prompt prefix
        once per wave when `prompt_first=True` (zero duplicate prompt tokenization/prefill on wave
        pages) while preserving exact M-RoPE per-page visual embeddings and 24 GB M5 RAM safety.
        """
        imgs = list(images)
        if not imgs:
            return []
        if len(imgs) == 1:
            return [
                self.ocr_image(
                    imgs[0],
                    prompt=prompt,
                    max_tokens=max_tokens,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    speculative=speculative,
                    loop_abort=loop_abort,
                    prompt_first=prompt_first,
                )
            ]

        from PIL import Image as _PILImage
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions
        from .vision import (
            QWEN4_IMAGE_TOKEN_ID,
            QWEN4_OCR_PROMPT,
            QWEN4_VISION_START_ID,
            build_qwen4_multimodal_prompt,
            qwen4_multimodal_prefill,
            strip_ocr_wrapper,
        )

        prompt_text = QWEN4_OCR_PROMPT if prompt is None else str(prompt)
        eff_batch = max(1, int(batch_size))
        results: list[GenerationItem] = []

        with self._lock:
            self._check_no_active_stream("ocr_images_batch")
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            vis = self.ensure_vision_loaded()
            patch_sz = int(getattr(getattr(vis, "cfg", None), "patch_size", 16))
            merge_sz = int(
                getattr(
                    vis,
                    "spatial_merge_size",
                    getattr(getattr(vis, "cfg", None), "spatial_merge_size", 2),
                )
            )
            # Pre-encode the shared instruction prefix tokens once across all flagged pages.
            shared_prefix_ids: list[int] = []
            if prompt_first:
                im_start = list(self.tokenizer.encode("<|im_start|>", allow_special=True))
                user_hdr = list(self.tokenizer.encode("user\n", allow_special=False))
                body = list(self.tokenizer.encode(prompt_text, allow_special=False))
                nl = list(self.tokenizer.encode("\n", allow_special=False))
                shared_prefix_ids = im_start + user_hdr + body + nl + [int(QWEN4_VISION_START_ID)]

            for w0 in range(0, len(imgs), eff_batch):
                wave = imgs[w0 : w0 + eff_batch]
                # Precompute vision embeddings across the wave before running LM decode.
                wave_vis: list[tuple[mx.array, list[Any]]] = []
                for raw_img in wave:
                    pil_img = (
                        raw_img
                        if isinstance(raw_img, _PILImage.Image)
                        else _PILImage.open(raw_img).convert("RGB")
                    )
                    if pil_img.mode != "RGB":
                        pil_img = pil_img.convert("RGB")
                    v_in = build_qwen_vision_inputs(
                        pil_img,
                        patch_size=patch_sz,
                        temporal_patch_size=2,
                        merge_size=merge_sz,
                        min_pixels=int(min_pixels),
                        max_pixels=int(max_pixels),
                    )
                    grid_list = (
                        [v_in.grid_thw]
                        if isinstance(v_in.grid_thw[0], (int, np.integer))
                        else list(v_in.grid_thw)
                    )
                    v_emb = vis(mx.array(v_in.pixel_values), grid_list)
                    mx.eval(v_emb)  # guard: allow-eval
                    wave_vis.append((v_emb, grid_list))

                # Prefill the shared prompt prefix ONCE per wave when prompt_first=True
                # and snapshot/restore across every page in the wave (`O(1)` shared prefix work).
                prefix_snap = None
                pfx_kv_mode: str | None = None
                pfx_len = len(shared_prefix_ids)
                if prompt_first and pfx_len >= 8:
                    max_n_vis = max(int(ve.shape[0]) for ve, _ in wave_vis)
                    pfx_cap = pfx_len + max_n_vis + max_tokens + 64
                    if pfx_cap <= self.model.config.max_position_embeddings:
                        try:
                            pfx_kv_mode = self.resolve_kv_mode(pfx_cap, b_slots=1)
                            # Keep the ephemeral prefix-only cache in exact BF16 indexer mode
                            # (sized to `pfx_len`) so `pooled_keys` stays materialized for
                            # `snapshot_slot(0)` across mixed `< 8192` / `>= 8192` wave pages.
                            pfx_cache = self.model.make_cache(
                                pfx_len,
                                gdn_state_mode=self.gdn_state_mode,
                                kv_mode=pfx_kv_mode,
                                indexer_mode="bf16",
                            )
                            self._prefill(shared_prefix_ids, pfx_cache)
                            if hasattr(pfx_cache, "snapshot_slot"):
                                prefix_snap = pfx_cache.snapshot_slot(0)
                            del pfx_cache
                        except Exception:
                            prefix_snap = None
                            pfx_kv_mode = None

                ratio = int(self.model.config.indexer_compress_ratio)
                want_pfx_comp = pfx_len // ratio
                pfx_qsa_snaps = prefix_snap.get("qsa", {}) if isinstance(prefix_snap, dict) else {}
                pfx_can_share = bool(
                    prefix_snap is not None
                    and pfx_kv_mode is not None
                    and (pfx_len % ratio == 0)
                    and pfx_qsa_snaps
                    and all(
                        qs.kv_mode == pfx_kv_mode
                        and int(qs.pooled_keys.shape[1]) == want_pfx_comp
                        for qs in pfx_qsa_snaps.values()
                    )
                )

                for v_emb, grid_list in wave_vis:
                    n_vis = int(v_emb.shape[0])
                    prompt_ids = build_qwen4_multimodal_prompt(
                        self.tokenizer,
                        n_vis,
                        prompt_text,
                        enable_thinking=False,
                        prompt_first=prompt_first,
                    )
                    pos_3d, rope_delta = compute_mrope_positions(
                        prompt_ids,
                        image_grid_thw=grid_list,
                        image_token_id=QWEN4_IMAGE_TOKEN_ID,
                        spatial_merge_size=merge_sz,
                    )
                    next_rotary_pos = len(prompt_ids) + int(rope_delta)
                    cap = len(prompt_ids) + max_tokens + 16
                    use_shared_pfx = (
                        pfx_can_share
                        and prompt_ids[:pfx_len] == shared_prefix_ids
                        and self.resolve_indexer_mode(cap, b_slots=1, mrope=True) == "bf16"
                        and self.resolve_indexer_mode(
                            max(1, cap - pfx_len), b_slots=1, mrope=True
                        )
                        == "bf16"
                    )
                    if use_shared_pfx:
                        cache = self._make_b1_cache(
                            max(1, cap - pfx_len), mrope=True, kv_mode=pfx_kv_mode
                        )
                        cache.attach_shared_prefix(prefix_snap)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids[pfx_len:],
                            v_emb,
                            pos_3d[:, :, pfx_len:],
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    elif prefix_snap is not None and prompt_ids[:pfx_len] == shared_prefix_ids:
                        cache = self._make_b1_cache(cap, mrope=True, kv_mode=pfx_kv_mode)
                        cache.restore_slot(0, prefix_snap, model=self.model)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids[pfx_len:],
                            v_emb,
                            pos_3d[:, :, pfx_len:],
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    else:
                        cache = self._make_b1_cache(cap, mrope=True)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids,
                            v_emb,
                            pos_3d,
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    output: list[int] = []
                    reason = "length"
                    rng = np.random.default_rng(None)
                    while len(output) < max_tokens:
                        picked, _ = self._choose(
                            hidden,
                            output,
                            None,
                            None,
                            temperature=0.0,
                            top_p=1.0,
                            rng=rng,
                            telemetry=False,
                            loop_abort=loop_abort,
                        )
                        if picked < 0:
                            reason = "invalid_logits"
                            break
                        if picked in self.stop_ids:
                            reason = "stop"
                            break
                        output.append(picked)
                        if len(output) < max_tokens:
                            pos_mx = mx.array([[[next_rotary_pos]], [[next_rotary_pos]], [[next_rotary_pos]]], dtype=mx.int32)
                            tok_np = np.asarray([[picked]], dtype=np.int32)
                            hidden = self.model.forward_hidden(
                                mx.array(tok_np, dtype=mx.int32),
                                cache,
                                host_token_ids=tok_np,
                                position_ids=pos_mx,
                            )[:, -1, :]
                            next_rotary_pos += 1
                    text = strip_ocr_wrapper(self.tokenizer.decode(output, skip_special_tokens=True))
                    results.append(
                        GenerationItem(
                            text,
                            output,
                            reason,
                            None,
                            prompt_tokens=len(prompt_ids),
                            completion_tokens=len(output),
                            answer_tokens=len(output),
                        )
                    )
                    del cache
                del wave_vis, prefix_snap
                mx.clear_cache()
        return results

    def _resolve_mtp_draft_k(
        self,
        *,
        has_grammar: bool,
        speculative: bool | str | None,
    ) -> int:
        """Resolve B=1 draft depth `K` and lazily load MTP only when eligible."""
        speculative = _normalize_speculative(speculative)
        if speculative is False:
            return 0
        if self._load_mtp_policy is False:
            if speculative is True:
                raise RuntimeError("speculative=True conflicts with load_mtp=False")
            return 0
        from .mtp import recommended_mtp_draft_k

        chip_k = recommended_mtp_draft_k(1, has_grammar=has_grammar)
        if chip_k < 1:
            if speculative is True:
                chip_k = 3 if has_grammar else 4
            else:
                return 0
        required = bool(self._load_mtp_policy is True or speculative is True)
        if not self.ensure_mtp_loaded(required=required):
            return 0
        return chip_k

    def _get_ple_packed_caches(self) -> dict[int, ZipfianPackedPLECache]:
        """Lazily create a shared bounded packed PLE cache for mapped Q4 tables."""
        if self._ple_packed_caches is not None:
            return self._ple_packed_caches
        caches: dict[int, ZipfianPackedPLECache] = {}
        tables = getattr(self.model, "ple_embeddings", None) or {}
        eligible = [
            (layer_idx, tbl)
            for layer_idx, tbl in tables.items()
            if getattr(tbl, "use_mmap", True)
            and getattr(tbl, "_all_q4", False)
            and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
        ]
        if eligible:
            budget = recommended_ple_cache_bytes()
            per_table = budget // len(eligible)
            if per_table > 0:
                for layer_idx, tbl in eligible:
                    built = ZipfianPackedPLECache.for_table(tbl, budget_bytes=per_table)
                    if built is not None:
                        caches[layer_idx] = built
        self._ple_packed_caches = caches
        return caches

    def _forward(self, tokens, cache, precomputed=None):
        inputs = mx.array(tokens, dtype=mx.int32)
        packed_caches = self._get_ple_packed_caches()
        fwd_kw: dict[str, Any] = {
            "host_token_ids": tokens,
            "ple_embeds_override": precomputed,
        }
        if packed_caches:
            fwd_kw["ple_packed_caches"] = packed_caches
        hidden = self.model.forward_hidden(inputs, cache, **fwd_kw)[:, -1, :]
        mx.async_eval(hidden)
        return hidden

    @staticmethod
    def _release_prefill_pooled_bf16(cache) -> int:
        rel = getattr(cache, "release_prefill_pooled_bf16", None)
        if callable(rel):
            return int(rel())
        freed = 0
        for entry in getattr(cache, "layers", ()):
            entry_rel = getattr(entry, "release_prefill_pooled_bf16", None)
            if callable(entry_rel):
                freed += int(entry_rel())
        return freed

    def _prefill(self, ids, cache):
        if (trace := engine_trace(self)) is not None:
            trace.phase = "prefill"
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        packed_caches = self._get_ple_packed_caches()
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                            packed_cache=packed_caches.get(i),
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
            }
            for start in range(0, len(ids), size):
                sl = slice(start, min(start + size, len(ids)))
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                hidden = self._forward(tokens[:, sl], cache, embeds)
            self._release_prefill_pooled_bf16(cache)
            if trace is not None:
                trace.phase = "decode"
            return hidden

    def _prefill_with_streams(self, ids, cache, mtp_tracker):
        """Prefill target cache chunkwise while warming MTP with shifted `(tok[i+1], stream[i])` pairs."""
        if (trace := engine_trace(self)) is not None:
            trace.phase = "prefill"
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        prev_stream = None
        mtp_pos = 0
        packed_caches = self._get_ple_packed_caches()
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                            packed_cache=packed_caches.get(i),
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
            }
            for start in range(0, len(ids), size):
                stop = min(start + size, len(ids))
                sl = slice(start, stop)
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                chunk_np = tokens[:, sl]
                _, streams_chunk = self.model.forward_hidden(
                    mx.array(chunk_np, dtype=mx.int32),
                    cache,
                    host_token_ids=chunk_np,
                    ple_embeds_override=embeds,
                    return_streams=True,
                )
                chunk_ids = ids[start:stop]
                w = len(chunk_ids)
                if prev_stream is not None:
                    warm_streams = (
                        prev_stream
                        if w == 1
                        else mx.concatenate(
                            [prev_stream, streams_chunk[:, :-1, :]], axis=1
                        )
                    )
                    mtp_tracker.warm_chunk(chunk_ids, warm_streams, mtp_pos)
                    mtp_pos += w
                elif w > 1:
                    mtp_tracker.warm_chunk(
                        chunk_ids[1:], streams_chunk[:, :-1, :], mtp_pos
                    )
                    mtp_pos += w - 1
                prev_stream = streams_chunk[:, -1:, :]
            self._release_prefill_pooled_bf16(cache)
            if trace is not None:
                trace.phase = "decode"
            return prev_stream

    def _decode(self, token_id, cache):
        # PLEState hashes original IDs and maintains the previous two tokens.
        # Delegate lookup to forward_hidden so Layer 0 GPU overlaps PLE lookup.
        tokens = np.asarray([[token_id]], dtype=np.int32)
        return self._forward(tokens, cache)

    def _choose(
        self,
        hidden,
        ids,
        helper,
        matcher,
        *,
        temperature,
        top_p,
        rng,
        telemetry,
        loop_abort=True,
        scored_logits=None,
        scored_argmax=None,
        scored_stats=None,
    ):
        row = hidden.reshape(-1)
        logits = None if scored_logits is None else scored_logits.reshape(-1)
        stats = None
        allowed = (
            helper.active_valid_mask(matcher)
            if helper is not None and telemetry and scored_stats is None
            else None
        )
        mask = mx.array(allowed) if allowed is not None else None
        idx = None
        precomputed_argmax = None
        if logits is not None:
            if telemetry:
                if scored_stats is not None:
                    if scored_argmax is not None:
                        precomputed_argmax = int(scored_argmax)
                    elif temperature == 0:
                        best_idx = mx.argmax(logits).astype(mx.int32)
                        idx = mx.where(mx.any(mx.isnan(logits)), -1, best_idx)
                        mx.async_eval(idx)
                else:
                    idx, summary = _logit_tile(logits, 0, True, mask)
                    stats = mx.stack(
                        (summary[2], summary[3], summary[0] - summary[1], summary[4])
                    )
                    stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                    mx.async_eval(idx, stats)
            elif temperature == 0:
                if scored_argmax is not None:
                    precomputed_argmax = int(scored_argmax)
                else:
                    best_idx = mx.argmax(logits).astype(mx.int32)
                    idx = mx.where(mx.any(mx.isnan(logits)), -1, best_idx)
                    mx.async_eval(idx)
            else:
                mx.async_eval(logits)
        elif scored_argmax is not None and temperature == 0 and not telemetry:
            precomputed_argmax = int(scored_argmax)
        elif temperature == 0:
            result = self.model.lm_head_argmax(
                row, telemetry=telemetry, valid_mask=mask
            )
            idx = result[1]
            stats = result[2] if telemetry else None
            mx.async_eval(idx) if stats is None else mx.async_eval(idx, stats)
        else:
            logits = self.model.lm_head(row)
            if telemetry:
                idx, summary = _logit_tile(logits, 0, True, mask)
                stats = mx.stack(
                    (summary[2], summary[3], summary[0] - summary[1], summary[4])
                )
                stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                mx.async_eval(idx, stats)
            else:
                mx.async_eval(logits)

        penalties = (
            compute_loop_breaker_penalties(
                ids,
                window=96,
                min_prior_hits=5 if helper is not None else 4,
                stop_token_ids=self.stop_ids,
                decode_fn=lambda seq: self.tokenizer.decode(list(seq)),
            )
            if loop_abort
            else {}
        )
        if precomputed_argmax is not None:
            argmax = precomputed_argmax
        else:
            argmax = -1 if idx is None else int(idx.item())

        def active_logits():
            nonlocal logits
            if logits is None:
                logits = self.model.lm_head(row)
            return np.asarray(logits.astype(mx.float32))

        if penalties and (
            temperature > 0 or argmax < 0 or int(self.new_to_old[argmax]) in penalties
        ):
            work, argmax = apply_loop_breaker_penalties_1d(
                active_logits(), penalties, self.old_to_new
            )
        else:
            work = None
        was_masked = False
        if helper is not None:
            # A masked greedy winner may expose a repeated *allowed* token.
            def adjusted_logits():
                if work is not None:
                    return work
                raw = active_logits()
                return (
                    apply_loop_breaker_penalties_1d(raw, penalties, self.old_to_new)[0]
                    if penalties
                    else raw
                )

            can_full_fallback = (
                self.model.sample_indices is not None
                and self.model._cold_lm_head is not None
            )

            def full_logits():
                raw = np.asarray(
                    self.model.compute_full_logits_1d(row).astype(mx.float32)
                )
                pad = max(0, helper.ltok.vocab_size - raw.size)
                return np.pad(raw, (0, pad), constant_values=-np.inf) if pad else raw

            def full_candidate_logits(valid_ids: np.ndarray) -> np.ndarray | None:
                cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
                if cids.size == 0:
                    return np.empty(0, dtype=np.float32)
                cold = self.model._cold_lm_head
                if cold is None:
                    return None
                head_size = int(cold.size)
                in_bounds = (cids >= 0) & (cids < head_size)
                if not bool(np.any(in_bounds)):
                    return np.full(cids.size, -np.inf, dtype=np.float32)
                ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
                raw = self.model.lm_head_slice(
                    row, sample_indices=np.ascontiguousarray(ids_in, dtype=np.int32)
                )
                mx.eval(raw)  # guard: allow-eval (rare cold-vocab grammar fallback)
                scored = np.asarray(raw.reshape(-1).astype(mx.float32))
                if bool(np.all(in_bounds)):
                    return scored
                out = np.full(cids.size, -np.inf, dtype=np.float32)
                out[in_bounds] = scored
                return out

            picked, was_masked = helper.pick_valid_token(
                matcher,
                adjusted_logits,
                argmax,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=can_full_fallback,
                full_logits_1d=full_logits if can_full_fallback else None,
                full_candidate_logits_fn=full_candidate_logits if can_full_fallback else None,
            )
        elif temperature == 0:
            picked = int(self.new_to_old[argmax]) if argmax >= 0 else -1
        else:
            picked = None
            if work is None and top_p < 1:
                gathered = gather_topk_stats_mlx(
                    logits[None], temperature=temperature, top_k=128
                )
                if gathered is not None:
                    top_idx, top_vals, lse = gathered
                    picked = try_sample_topk_row(
                        top_idx[0],
                        top_vals[0],
                        lse[0],
                        self.new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
            if picked is None:
                work = active_logits() if work is None else work
                picked = sample_unconstrained(
                    work,
                    self.new_to_old,
                    safe_argmax_1d(work),
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
        raw_stats = (
            scored_stats
            if scored_stats is not None
            else (None if stats is None else stats.tolist())
        )
        step_tel = (
            _stats_to_telemetry_dict(raw_stats, was_masked=bool(was_masked))
            if raw_stats is not None
            else None
        )
        return int(picked), step_tel

    def generate(
        self,
        prompt,
        *,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        json_schema=None,
        whitespace_flexible=None,
        collect_telemetry=False,
        loop_abort=True,
        speculative=None,
        suffix_cascade=None,
        session_id=None,
        session_drafter=None,
        enable_thinking=False,
        use_proud_adapter=True,
    ):
        """Generate from raw text or original token IDs. Chat applies the chat template."""
        if (
            max_tokens < 0
            or not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative)
        _normalize_suffix_cascade(suffix_cascade)
        with self._lock, self._no_active_stream_scope("generate"), self._proud_batch_scope(
            enable_thinking=bool(enable_thinking),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None
            tokens = (
                self.tokenizer.encode(prompt)
                if isinstance(prompt, str)
                else list(prompt)
            )
            if not tokens:
                tokens = [self.tokenizer.bos_token_id or self.model.config.eos_id]
            helper = matcher = None
            output = []
            if json_schema is not None:
                helper = Qwen4GrammarHelper(
                    self.tokenizer,
                    json_schema,
                    self.new_to_old,
                    whitespace_flexible=whitespace_flexible,
                )
                matcher = helper.new_matcher()
                output = list(helper.upfront_ff[:max_tokens])
            stats = [] if collect_telemetry else None
            reason = "length"
            if len(output) < max_tokens and (
                matcher is None or not matcher.is_stopped()
            ):
                cap = len(tokens) + max_tokens
                if cap > self.model.config.max_position_embeddings:
                    raise ValueError(
                        "Prompt and generation budget exceed the configured context"
                    )
                if (
                    speculative is not False
                    and temperature == 0
                    and not collect_telemetry
                    and (max_tokens - len(output)) > 1
                ):
                    draft_k = self._resolve_mtp_draft_k(
                        has_grammar=(helper is not None),
                        speculative=speculative,
                    )
                    if draft_k > 0:
                        from .mtp import (
                            MAX_MTP_DRAFT_K,
                            _MtpDraftTracker,
                            run_decode_mtp,
                        )
                        from .rolling import Qwen4B1State

                        cache = self._make_b1_cache(cap)
                        prompt_in = tokens + output
                        mtp_tracker = _MtpDraftTracker(
                            self.model, cap + MAX_MTP_DRAFT_K + 4
                        )
                        last_streams = self._prefill_with_streams(
                            prompt_in, cache, mtp_tracker
                        )
                        b1_state = Qwen4B1State(
                            doc_index=0,
                            phase="answer",
                            cache=cache,
                            next_position=len(prompt_in),
                            last_streams=last_streams,
                            context_ids=tuple(prompt_in),
                            output_ids=tuple(output),
                            remaining_tokens=max_tokens - len(output),
                            grammar=helper,
                            matcher=matcher,
                            rng=np.random.default_rng(seed),
                            temperature=0.0,
                            top_p=float(top_p),
                            stop_ids=(
                                self.stop_ids
                                if helper is None
                                else frozenset((helper.eos_token_id,))
                            ),
                            loop_abort=bool(loop_abort),
                            telemetry=None,
                        )
                        eff_suffix_drafter, preserve_sess = (
                            self._resolve_cascade_drafter(
                                suffix_cascade=suffix_cascade,
                                session_drafter=session_drafter,
                                session_id=session_id,
                            )
                        )
                        res = run_decode_mtp(
                            self,
                            b1_state,
                            draft_k=draft_k,
                            mtp_tracker=mtp_tracker,
                            adaptive_circuit_breaker=(speculative is None),
                            suffix_drafter=eff_suffix_drafter,
                            preserve_session=preserve_sess,
                        )
                        res.prompt_tokens = len(tokens)
                        res.completion_tokens = len(res.token_ids)
                        res.answer_tokens = len(res.token_ids)
                        return _populate_json_validity(
                            res, json_schema=json_schema, grammar_helper=helper
                        )
                cache = self._make_b1_cache(cap)
                hidden = self._prefill(tokens + output, cache)
                rng = np.random.default_rng(seed)
                ar_stop_ids = (
                    self.stop_ids
                    if matcher is None
                    else frozenset((helper.eos_token_id,))
                )
                eff_ff_splice = (
                    matcher is not None
                    and float(temperature) <= 0.0
                    and not collect_telemetry
                )
                has_cold_head = (
                    getattr(self.model, "sample_indices", None) is not None
                    and getattr(self.model, "_cold_lm_head", None) is not None
                )
                eng_old_to_new = getattr(self, "old_to_new", None)
                raw_vocab_sz = getattr(
                    getattr(self.model, "config", None), "vocab_size", None
                )
                model_vocab_sz = (
                    int(raw_vocab_sz)
                    if raw_vocab_sz is not None
                    else int(len(getattr(self, "new_to_old", ())))
                )
                pipelined = (
                    temperature == 0
                    and helper is None
                    and not collect_telemetry
                    and not loop_abort
                    and self.model.can_use_fast_b1_decode(cache)
                )
                tok_arr = None
                if pipelined:
                    remap = (
                        mx.array(self.new_to_old)
                        if self.model.sample_indices is not None
                        else None
                    )
                    _, tok_arr = self.model.lm_head_argmax(hidden)
                    mx.async_eval(tok_arr)
                while len(output) < max_tokens:
                    next_layer = None
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    if pipelined:
                        # The token stays on the GPU for layer 0. The host reads
                        # the same token to check stop IDs and fetch PLE rows.
                        if len(output) + 1 < max_tokens:
                            safe_id = mx.maximum(tok_arr, 0)
                            input_id = safe_id if remap is None else remap[safe_id]
                            next_layer = self.model.start_decode_b1(
                                input_id.reshape(1, 1), cache
                            )
                        idx = int(tok_arr.item())
                        picked, step = (
                            (int(self.new_to_old[idx]) if idx >= 0 else -1),
                            None,
                        )
                    else:
                        picked, step = self._choose(
                            hidden,
                            output,
                            helper,
                            matcher,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            telemetry=collect_telemetry,
                            loop_abort=loop_abort,
                        )
                    if picked < 0:
                        reason = "invalid_logits"
                        break
                    if matcher is not None and not matcher.validate_tokens([picked]):
                        reason = "no_valid_token"
                        break
                    if picked in ar_stop_ids:
                        reason = "stop"
                        break
                    if matcher is not None:
                        matcher.consume_token(picked)
                    output.append(picked)
                    if stats is not None and step is not None:
                        stats.append(step)
                    if loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                        reason = "loop"
                        break
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    step_feed = [picked]
                    if eff_ff_splice and len(output) < max_tokens:
                        for raw_ft in take_ff_prefix(matcher, ar_stop_ids):
                            ftok = int(raw_ft)
                            if ftok in ar_stop_ids or not (0 <= ftok < model_vocab_sz):
                                break
                            if (
                                eng_old_to_new is not None
                                and not (
                                    0 <= ftok < len(eng_old_to_new)
                                    and int(eng_old_to_new[ftok]) >= 0
                                )
                                and not has_cold_head
                            ):
                                break
                            if not matcher.validate_tokens([ftok]) or not matcher.consume_token(ftok):
                                break
                            output.append(ftok)
                            step_feed.append(ftok)
                            if loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                                reason = "loop"
                                break
                            if matcher.is_stopped():
                                reason = "stop"
                                break
                            if len(output) >= max_tokens:
                                break
                        if reason in ("loop", "stop") or len(output) >= max_tokens:
                            break
                    if next_layer is not None:
                        packed_caches = self._get_ple_packed_caches()
                        fin_kw = {"ple_packed_caches": packed_caches} if packed_caches else {}
                        hidden = self.model.finish_decode_b1(
                            next_layer, cache, np.asarray([[picked]], dtype=np.int32), **fin_kw
                        )
                        _, tok_arr = self.model.lm_head_argmax(hidden)
                        mx.async_eval(tok_arr)
                    elif len(output) < max_tokens:
                        for feed_tok in step_feed:
                            hidden = self._decode(feed_tok, cache)
            if (
                reason == "length"
                and matcher is not None
                and matcher.is_accepting()
                and len(output) >= len(helper.upfront_ff)
            ):
                reason = "stop"
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            item = GenerationItem(
                text,
                output,
                reason,
                stats,
                prompt_tokens=len(tokens),
                completion_tokens=len(output),
                answer_tokens=len(output),
            )
            return _populate_json_validity(
                item, json_schema=json_schema, grammar_helper=helper
            )

    def _run_two_pass_chat_single(
        self,
        prompt_ids: list[int],
        *,
        think_budget: int,
        answer_max: int,
        temperature: float,
        top_p: float,
        seed: int | None,
        json_schema: str | dict | None,
        whitespace_flexible: bool | None,
        max_whitespace_run: int = DEFAULT_MAX_WHITESPACE_RUN,
        collect_telemetry: bool,
        loop_abort: bool,
        tools: Sequence[dict] | None,
        effort: str,
    ) -> GenerationItem:
        """Run bounded two-pass thinking + answer on one live B=1 cache."""
        think_close_ids = list(self.tokenizer.encode(THINK_C, allow_special=True))
        if len(think_close_ids) != 1:
            raise ValueError("Tokenizer must encode </think> as a single control ID")
        think_close_id = int(think_close_ids[0])
        cap = len(prompt_ids) + think_budget + len(think_close_ids) + answer_max
        if cap > self.model.config.max_position_embeddings:
            raise ValueError(
                "Prompt and thinking/answer budget exceed the configured context"
            )
        self.last_mtp_stats = None
        cache = self._make_b1_cache(cap)
        hidden = self._prefill(prompt_ids, cache)
        rng_think = np.random.default_rng(None if seed is None else int(seed) ^ 0x51A7)
        think_stops = self.stop_ids | frozenset((think_close_id,))
        think_ids: list[int] = []
        think_reason = "length"
        while len(think_ids) < think_budget:
            picked, _ = self._choose(
                hidden,
                think_ids,
                None,
                None,
                temperature=temperature,
                top_p=top_p,
                rng=rng_think,
                telemetry=False,
                loop_abort=loop_abort,
            )
            if picked < 0:
                think_reason = "invalid_logits"
                break
            if picked in think_stops:
                think_reason = "think_close" if picked == think_close_id else "stop"
                break
            think_ids.append(picked)
            if loop_abort and _is_repeat_abort(think_ids, None, self.tokenizer):
                think_reason = "loop"
                break
            if len(think_ids) < think_budget:
                hidden = self._decode(picked, cache)

        think_text = self.tokenizer.decode(think_ids, skip_special_tokens=True)
        generated_close = len(think_close_ids) if think_reason == "think_close" else 0
        inserted_close = len(think_close_ids) if think_reason == "length" else 0
        if think_reason not in ("think_close", "length"):
            return GenerationItem(
                text="",
                token_ids=[],
                finish_reason=think_reason,
                telemetry=[] if collect_telemetry else None,
                message={
                    "reasoning_content": think_text,
                    "content": None,
                    "tool_calls": [],
                },
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(think_ids),
                reasoning=think_text,
                thinking_tokens=len(think_ids),
                answer_tokens=0,
                protocol_tokens=0,
            )
        if answer_max == 0:
            return GenerationItem(
                text="",
                token_ids=[],
                finish_reason="length",
                telemetry=[] if collect_telemetry else None,
                message={
                    "reasoning_content": think_text,
                    "content": None,
                    "tool_calls": [],
                },
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(think_ids) + generated_close,
                reasoning=think_text,
                thinking_tokens=len(think_ids),
                answer_tokens=0,
                protocol_tokens=inserted_close,
            )

        helper = matcher = None
        output: list[int] = []
        if json_schema is not None:
            helper = Qwen4GrammarHelper(
                self.tokenizer,
                json_schema,
                self.new_to_old,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run,
            )
            matcher = helper.new_matcher()
            output = list(helper.upfront_ff[:answer_max])

        stats = [] if collect_telemetry else None
        reason = "length"
        if len(output) < answer_max and (matcher is None or not matcher.is_stopped()):
            bridge: list[int] = []
            if think_reason == "length" and think_ids:
                bridge.append(think_ids[-1])
            bridge.extend(think_close_ids)
            bridge.extend(output)
            hidden = self._forward(np.asarray([bridge], dtype=np.int32), cache)
            rng_ans = np.random.default_rng(seed)
            ans_stops = (
                self.stop_ids if matcher is None else frozenset((helper.eos_token_id,))
            )
            while len(output) < answer_max:
                if matcher is not None and matcher.is_stopped():
                    reason = "stop"
                    break
                picked, step = self._choose(
                    hidden,
                    output,
                    helper,
                    matcher,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng_ans,
                    telemetry=collect_telemetry,
                    loop_abort=loop_abort,
                )
                if picked < 0:
                    reason = "invalid_logits"
                    break
                if matcher is not None and not matcher.validate_tokens([picked]):
                    reason = "no_valid_token"
                    break
                if picked in ans_stops:
                    reason = "stop"
                    break
                if matcher is not None:
                    matcher.consume_token(picked)
                output.append(picked)
                if stats is not None and step is not None:
                    stats.append(step)
                if loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                    reason = "loop"
                    break
                if matcher is not None and matcher.is_stopped():
                    reason = "stop"
                    break
                if len(output) < answer_max:
                    hidden = self._decode(picked, cache)
        if (
            reason == "length"
            and matcher is not None
            and matcher.is_accepting()
            and len(output) >= len(helper.upfront_ff)
        ):
            reason = "stop"

        text = self.tokenizer.decode(output, skip_special_tokens=True)
        item = GenerationItem(
            text=text,
            token_ids=output,
            finish_reason=reason,
            telemetry=stats,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(think_ids) + generated_close + len(output),
            reasoning=think_text,
            thinking_tokens=len(think_ids),
            answer_tokens=len(output),
            protocol_tokens=inserted_close,
        )
        if json_schema is None:
            _apply_assistant_parsing(
                item,
                self.tokenizer,
                tools=tools,
                effort=effort,
                reasoning_override=think_text,
                is_two_pass=True,
            )
            if not item.tool_calls:
                _populate_json_validity(item, json_schema=None)
        else:
            item.message = {
                "reasoning_content": think_text,
                "content": item.text or None,
                "tool_calls": [],
            }
            _populate_json_validity(item, json_schema=json_schema, grammar_helper=helper)
        return item

    def chat(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        reasoning_effort=None,
        thinking_budget_tokens=None,
        answer_max_tokens=None,
        preserve_thinking=True,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        json_schema=None,
        whitespace_flexible=None,
        collect_telemetry=False,
        loop_abort=True,
        speculative=None,
        suffix_cascade=None,
        session_id=None,
        session_drafter=None,
        use_proud_adapter=True,
    ):
        eff_enable, effort, eff_think_budget, eff_ans_max = resolve_thinking_controls(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            answer_max_tokens=answer_max_tokens,
            max_tokens=max_tokens,
        )
        if (
            not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative)
        _normalize_suffix_cascade(suffix_cascade)
        tools = validate_tools_spec(tools)
        if tools and json_schema is not None:
            raise ValueError("Cannot combine `tools` with `json_schema`")

        tmpl_enable = True if eff_enable else False
        tmpl_effort = effort if (reasoning_effort is not None or eff_enable) else None
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            enable_thinking=tmpl_enable,
            reasoning_effort=tmpl_effort,
            preserve_thinking=preserve_thinking,
        )
        if eff_enable:
            assert eff_think_budget is not None
            with self._lock, self._no_active_stream_scope("chat"), self._proud_batch_scope(
                enable_thinking=True,
                use_proud_adapter=bool(use_proud_adapter),
            ):
                if self._closed:
                    raise RuntimeError("Qwen4 engine is closed")
                return self._run_two_pass_chat_single(
                    prompt,
                    think_budget=eff_think_budget,
                    answer_max=eff_ans_max,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    seed=seed,
                    json_schema=json_schema,
                    whitespace_flexible=whitespace_flexible,
                    collect_telemetry=bool(collect_telemetry),
                    loop_abort=bool(loop_abort),
                    tools=tools,
                    effort=effort,
                )

        result = self.generate(
            prompt,
            max_tokens=eff_ans_max,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            json_schema=json_schema,
            whitespace_flexible=whitespace_flexible,
            collect_telemetry=collect_telemetry,
            loop_abort=loop_abort,
            speculative=speculative,
            suffix_cascade=suffix_cascade,
            session_id=session_id,
            session_drafter=session_drafter,
            enable_thinking=False,
            use_proud_adapter=bool(use_proud_adapter),
        )
        if json_schema is None:
            _apply_assistant_parsing(
                result,
                self.tokenizer,
                tools=tools,
                effort=effort,
                is_two_pass=False,
            )
            if not result.tool_calls:
                _populate_json_validity(result, json_schema=None)
        return result

    def _encode_batch_prompt(
        self,
        prompt: Any,
        *,
        system_prompt: str | None,
        tools: Sequence[dict] | None,
        use_chat_template: bool,
        enable_thinking: bool,
        reasoning_effort: str,
        preserve_thinking: bool | None,
        think_open_ids: list[int],
    ) -> list[int]:
        fallback_tok = self.tokenizer.bos_token_id or self.model.config.eos_id
        is_messages = isinstance(prompt, list) and (
            not prompt or isinstance(prompt[0], Mapping)
        )
        if is_messages:
            msgs = _prepare_messages_with_system(prompt, system_prompt)
            if use_chat_template:
                return list(
                    self.tokenizer.apply_chat_template(
                        msgs,
                        tools=tools,
                        tokenize=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=preserve_thinking,
                    )
                )
            joined = "\n".join(str(m.get("content") or "") for m in msgs)
            ids = list(self.tokenizer.encode(joined)) or [fallback_tok]
            if enable_thinking and (
                len(ids) < len(think_open_ids)
                or ids[-len(think_open_ids) :] != think_open_ids
            ):
                ids = ids + list(think_open_ids)
            return ids
        if isinstance(prompt, str):
            if use_chat_template:
                msgs = _prepare_messages_with_system(
                    [{"role": "user", "content": prompt}], system_prompt
                )
                return list(
                    self.tokenizer.apply_chat_template(
                        msgs,
                        tools=tools,
                        tokenize=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=preserve_thinking,
                    )
                )
            raw = f"{system_prompt}\n{prompt}" if system_prompt else prompt
            ids = list(self.tokenizer.encode(raw)) or [fallback_tok]
            if enable_thinking and (
                len(ids) < len(think_open_ids)
                or ids[-len(think_open_ids) :] != think_open_ids
            ):
                ids = ids + list(think_open_ids)
            return ids
        ids = [int(t) for t in prompt] or [fallback_tok]
        if enable_thinking and (
            len(ids) < len(think_open_ids)
            or ids[-len(think_open_ids) :] != think_open_ids
        ):
            ids = ids + list(think_open_ids)
        return ids

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        batch_size: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        preserve_thinking: bool | None = True,
        tools: Sequence[dict[str, Any]] | None = None,
        speculative: bool | None = None,
        collect_telemetry: bool = False,
        loop_abort: bool = True,
        mode: str | None = None,
        compact: bool | None = None,
        use_proud_adapter: bool = True,
        resident_weight_gib: float | None = None,
    ):
        """Generate a batch of text prompts or chat message lists via the rolling scheduler."""
        from .rolling import (
            FastQwen4RollingEngine,
            GenerationBatchResult,
            _default_b_slots,
            _estimate_resident_weight_gib,
            _resolve_max_b_slots,
        )

        if mode is not None and str(mode).strip().lower() not in ("auto", "gpu"):
            raise ValueError(f"Unsupported mode={mode!r}; expected None, 'auto', or 'gpu'")
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or int(batch_size) < 1
        ):
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative)
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = (
            resolve_thinking_controls(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_max_tokens=answer_max_tokens,
                max_tokens=max_tokens,
            )
        )
        eff_ws = False if (compact is True and whitespace_flexible is None) else whitespace_flexible
        tools = validate_tools_spec(tools)

        n_docs = len(prompts)
        if per_doc_grammars is not None:
            if len(per_doc_grammars) != n_docs:
                raise ValueError(
                    f"per_doc_grammars length ({len(per_doc_grammars)}) must match prompts ({n_docs})"
                )
            resolved_schemas = list(per_doc_grammars)
        else:
            resolved_schemas = [json_schema] * n_docs

        if tools and any(s is not None for s in resolved_schemas):
            raise ValueError("Cannot combine `tools` with `json_schema` / `per_doc_grammars`")

        if n_docs == 0:
            return GenerationBatchResult(
                items=[],
                stats={
                    "docs": 0,
                    "n_docs": 0,
                    "valid_json_count": 0,
                    "valid_schema_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "decode_sec": 0.0,
                },
            )

        with self._lock, self._no_active_stream_scope("generate_batch"), self._proud_batch_scope(
            enable_thinking=bool(eff_enable),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None

            think_open_ids = (
                list(self.tokenizer.encode(THINK_O, allow_special=True))
                if eff_enable
                else []
            )
            encoded_prompts = [
                self._encode_batch_prompt(
                    p,
                    system_prompt=system_prompt,
                    tools=tools,
                    use_chat_template=bool(use_chat_template),
                    enable_thinking=eff_enable,
                    reasoning_effort=eff_effort,
                    preserve_thinking=preserve_thinking,
                    think_open_ids=think_open_ids,
                )
                for p in prompts
            ]

            host_gib = host_phys_memory_gib()
            eff_weight_gib = (
                _estimate_resident_weight_gib(self.model)
                if resident_weight_gib is None
                else resident_weight_gib
            )
            max_slots = _resolve_max_b_slots(
                host_gib, resident_weight_gib=eff_weight_gib
            )
            req_slots = _default_b_slots(host_gib) if batch_size is None else int(batch_size)
            eff_b_slots = max(1, min(req_slots, max_slots, n_docs))
            if (trace := engine_trace(self)) is not None:
                trace.requested_slots = req_slots
                trace.result["request_digest"] = request_digest(
                    encoded_prompts, resolved_schemas, max_tokens=eff_ans_max, temperature=temperature,
                    thinking=eff_enable, whitespace_flexible=eff_ws,
                )
            cache_key = (eff_b_slots, self.gdn_state_mode)
            rolling = self._rolling_cache.get(cache_key)
            if rolling is None:
                rolling = FastQwen4RollingEngine(
                    self,
                    b_slots=eff_b_slots,
                    gdn_state_mode=self.gdn_state_mode,
                    prefix_budget_bytes=self._prefix_budget_bytes,
                    prefix_disk_dir=self.prefix_disk_dir,
                    prefix_disk_budget_bytes=self.prefix_disk_budget_mb << 20,
                    prefix_disk_min_tokens=self.prefix_disk_min_tokens,
                    prefix_disk_admission_min_hits=self.prefix_disk_admission_min_hits,
                    prefix_disk_pin_sessions=self.prefix_disk_pin_sessions,
                    prefix_disk_snapshot_stride=self.prefix_disk_snapshot_stride,
                    prefix_disk_snapshot_codec=self.prefix_disk_snapshot_codec,
                    prefix_disk_store=self.prefix_disk_store,
                    speculative=speculative,
                    resident_weight_gib=eff_weight_gib,
                )
                self._rolling_cache[cache_key] = rolling
            else:
                rolling.speculative = speculative

            res = rolling.generate_batch(
                encoded_prompts,
                max_tokens=eff_ans_max,
                json_schemas=resolved_schemas,
                whitespace_flexible=eff_ws,
                max_whitespace_run=max_whitespace_run,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=seed,
                use_chat_template=False,
                enable_thinking=eff_enable,
                thinking_budget_tokens=eff_think_budget,
                answer_max_tokens=eff_ans_max,
                reasoning_effort=eff_effort,
                preserve_thinking=preserve_thinking,
                collect_telemetry=bool(collect_telemetry),
                loop_abort=bool(loop_abort),
            )

            for idx, (item, spec) in enumerate(zip(res.items, resolved_schemas)):
                item.prompt_tokens = len(encoded_prompts[idx])
                if spec is None:
                    if use_chat_template:
                        _apply_assistant_parsing(
                            item,
                            self.tokenizer,
                            tools=tools,
                            effort=eff_effort,
                            reasoning_override=item.reasoning,
                            is_two_pass=eff_enable,
                        )
                    if not item.tool_calls:
                        _populate_json_validity(item, json_schema=None)

            res.stats["docs"] = n_docs
            res.stats["effective_b_slots"] = eff_b_slots
            res.stats["valid_json_count"] = sum(1 for it in res.items if it.valid_json)
            res.stats["valid_schema_count"] = sum(
                1 for it in res.items if it.valid_schema
            )
            res.stats["prompt_tokens"] = sum(it.prompt_tokens for it in res.items)
            res.stats["completion_tokens"] = sum(
                it.completion_tokens for it in res.items
            )
            return res

    def generate_chat_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        preserve_thinking: bool | None = True,
        tools: Sequence[dict[str, Any]] | None = None,
        speculative: bool | str | None = None,
        suffix_cascade: bool | str | None = None,
        session_id: str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        loop_abort: bool = True,
        mode: str | None = None,
        compact: bool | None = None,
        use_proud_adapter: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental reasoning, content, and buffered tool-call deltas."""
        if mode is not None and str(mode).strip().lower() not in ("auto", "gpu"):
            raise ValueError(f"Unsupported mode={mode!r}; expected None, 'auto', or 'gpu'")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative)
        _normalize_suffix_cascade(suffix_cascade)
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = (
            resolve_thinking_controls(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_max_tokens=answer_max_tokens,
                max_tokens=max_tokens,
            )
        )
        eff_ws = False if (compact is True and whitespace_flexible is None) else whitespace_flexible
        tools = validate_tools_spec(tools)
        if tools and json_schema is not None:
            raise ValueError("Cannot combine `tools` with `json_schema`")

        with self._lock, self._stream_scope(), self._proud_batch_scope(
            enable_thinking=bool(eff_enable),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None

            think_open_ids = (
                list(self.tokenizer.encode(THINK_O, allow_special=True))
                if eff_enable
                else []
            )
            prompt_ids = self._encode_batch_prompt(
                list(messages),
                system_prompt=system_prompt,
                tools=tools,
                use_chat_template=bool(use_chat_template),
                enable_thinking=eff_enable,
                reasoning_effort=eff_effort,
                preserve_thinking=preserve_thinking,
                think_open_ids=think_open_ids,
            )
            prompt_tokens = len(prompt_ids)
            think_close_ids: list[int] = []
            think_close_id: int | None = None
            if eff_enable:
                think_close_ids = list(
                    self.tokenizer.encode(THINK_C, allow_special=True)
                )
                if len(think_close_ids) != 1:
                    raise ValueError(
                        "Tokenizer must encode </think> as a single control ID"
                    )
                think_close_id = int(think_close_ids[0])

            tool_open_id: int | None = None
            tool_close_id: int | None = None
            if json_schema is None and use_chat_template:
                to_ids = list(self.tokenizer.encode(TOOL_CALL_O, allow_special=True))
                tc_ids = list(self.tokenizer.encode(TOOL_CALL_C, allow_special=True))
                if len(to_ids) == 1 and len(tc_ids) == 1:
                    tool_open_id = int(to_ids[0])
                    tool_close_id = int(tc_ids[0])

            cap = (
                prompt_tokens
                + (eff_think_budget or 0)
                + len(think_close_ids)
                + eff_ans_max
            )
            if cap > self.model.config.max_position_embeddings:
                raise ValueError(
                    "Prompt and generation budget exceed the configured context"
                )

            eff_max_ws = (
                DEFAULT_MAX_WHITESPACE_RUN
                if max_whitespace_run is None
                else int(max_whitespace_run)
            )
            helper = matcher = None
            upfront: list[int] = []
            if json_schema is not None:
                helper = Qwen4GrammarHelper(
                    self.tokenizer,
                    json_schema,
                    self.new_to_old,
                    whitespace_flexible=eff_ws,
                    max_whitespace_run=eff_max_ws,
                )
                matcher = helper.new_matcher()
                upfront = list(helper.upfront_ff[:eff_ans_max])

            cache = self._make_b1_cache(max(cap, 1))

            think_ids: list[int] = []
            generated_close = 0
            stream_mtp_draft_k = 0
            stream_mtp_tracker = None
            stream_last_streams = None
            hidden = None
            if eff_enable:
                assert eff_think_budget is not None and think_close_id is not None
                hidden = self._prefill(prompt_ids, cache)
                rng_think = np.random.default_rng(
                    None if seed is None else int(seed) ^ 0x51A7
                )
                think_stops = self.stop_ids | frozenset((think_close_id,))
                think_reason = "length"
                emitted_think = 0
                while len(think_ids) < eff_think_budget:
                    picked, _ = self._choose(
                        hidden,
                        think_ids,
                        None,
                        None,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        rng=rng_think,
                        telemetry=False,
                        loop_abort=bool(loop_abort),
                    )
                    if picked < 0:
                        think_reason = "invalid_logits"
                        break
                    if picked in think_stops:
                        think_reason = (
                            "think_close" if picked == think_close_id else "stop"
                        )
                        break
                    think_ids.append(picked)
                    delta_r, emitted_think = _flush_utf8_delta(
                        self.tokenizer, think_ids, emitted_think, final=False
                    )
                    if delta_r:
                        yield {"reasoning": delta_r}
                    if loop_abort and _is_repeat_abort(
                        think_ids, None, self.tokenizer
                    ):
                        think_reason = "loop"
                        break
                    if len(think_ids) < eff_think_budget:
                        hidden = self._decode(picked, cache)
                tail_r, emitted_think = _flush_utf8_delta(
                    self.tokenizer, think_ids, emitted_think, final=True
                )
                if tail_r:
                    yield {"reasoning": tail_r}
                if think_reason == "think_close":
                    generated_close = len(think_close_ids)
                if think_reason not in ("think_close", "length"):
                    yield {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(think_ids),
                        "finish_reason": think_reason,
                    }
                    return
                if eff_ans_max == 0:
                    yield {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(think_ids) + generated_close,
                        "finish_reason": "length",
                    }
                    return
                bridge: list[int] = []
                if think_reason == "length" and think_ids:
                    bridge.append(think_ids[-1])
                bridge.extend(think_close_ids)
                bridge.extend(upfront)
                hidden = (
                    self._forward(np.asarray([bridge], dtype=np.int32), cache)
                    if len(upfront) < eff_ans_max
                    and (matcher is None or not matcher.is_stopped())
                    else None
                )
            elif len(upfront) < eff_ans_max and (
                matcher is None or not matcher.is_stopped()
            ):
                if (
                    speculative is not False
                    and float(temperature) == 0.0
                    and (eff_ans_max - len(upfront)) > 1
                ):
                    stream_mtp_draft_k = self._resolve_mtp_draft_k(
                        has_grammar=(helper is not None),
                        speculative=speculative,
                    )
                if stream_mtp_draft_k > 0:
                    from .mtp import MAX_MTP_DRAFT_K, _MtpDraftTracker

                    prompt_in_stream = prompt_ids + upfront
                    stream_mtp_tracker = _MtpDraftTracker(
                        self.model, cap + MAX_MTP_DRAFT_K + 4
                    )
                    stream_last_streams = self._prefill_with_streams(
                        prompt_in_stream, cache, stream_mtp_tracker
                    )
                else:
                    hidden = self._prefill(prompt_ids + upfront, cache)

            output: list[int] = list(upfront)
            content_ids: list[int] = list(upfront)
            emitted_content = 0
            if content_ids:
                delta_u, emitted_content = _flush_utf8_delta(
                    self.tokenizer, content_ids, emitted_content, final=False
                )
                if delta_u:
                    yield {"content": delta_u}

            in_tool_call = False
            tool_buf: list[int] = []
            emitted_tool_calls = 0
            incomplete_tool_markup = False
            reason = "length"
            rng_ans = np.random.default_rng(seed)
            ans_stops = (
                self.stop_ids if matcher is None else frozenset((helper.eos_token_id,))
            )

            def _stream_token_events(tok_id: int) -> list[dict[str, Any]]:
                nonlocal emitted_content, in_tool_call, tool_buf, emitted_tool_calls, incomplete_tool_markup
                events: list[dict[str, Any]] = []
                if tool_open_id is not None and tool_close_id is not None:
                    if not in_tool_call and tok_id == tool_open_id:
                        tail_c, emitted_content = _flush_utf8_delta(
                            self.tokenizer,
                            content_ids,
                            emitted_content,
                            final=True,
                        )
                        if tail_c:
                            events.append({"content": tail_c})
                        in_tool_call = True
                        tool_buf = [tok_id]
                    elif in_tool_call:
                        tool_buf.append(tok_id)
                        if tok_id == tool_close_id:
                            try:
                                parsed_tc = self.tokenizer.parse_assistant_response_ids(
                                    tool_buf, tools=tools
                                )
                                raw_calls = parsed_tc.get("tool_calls") or []
                            except ValueError:
                                raw_calls = []
                            if raw_calls:
                                norm_calls = normalize_openai_tool_calls(raw_calls)
                                emitted_tool_calls += len(norm_calls)
                                events.append({"tool_calls": norm_calls})
                            else:
                                incomplete_tool_markup = True
                            in_tool_call = False
                            tool_buf = []
                    else:
                        content_ids.append(tok_id)
                        delta_c, emitted_content = _flush_utf8_delta(
                            self.tokenizer,
                            content_ids,
                            emitted_content,
                            final=False,
                        )
                        if delta_c:
                            events.append({"content": delta_c})
                else:
                    content_ids.append(tok_id)
                    delta_c, emitted_content = _flush_utf8_delta(
                        self.tokenizer,
                        content_ids,
                        emitted_content,
                        final=False,
                    )
                    if delta_c:
                        events.append({"content": delta_c})
                return events

            if stream_mtp_draft_k > 0 and stream_last_streams is not None:
                from .mtp import _iter_decode_mtp
                from .rolling import Qwen4B1State

                prompt_in_stream = prompt_ids + upfront
                eff_suffix_drafter, preserve_sess = self._resolve_cascade_drafter(
                    suffix_cascade=suffix_cascade,
                    session_drafter=session_drafter,
                    session_id=session_id,
                )
                b1_state = Qwen4B1State(
                    doc_index=0,
                    phase="answer",
                    cache=cache,
                    next_position=len(prompt_in_stream),
                    last_streams=stream_last_streams,
                    context_ids=tuple(prompt_in_stream),
                    output_ids=tuple(upfront),
                    remaining_tokens=eff_ans_max - len(upfront),
                    grammar=helper,
                    matcher=matcher,
                    rng=rng_ans,
                    temperature=0.0,
                    top_p=float(top_p),
                    stop_ids=ans_stops,
                    loop_abort=bool(loop_abort),
                    telemetry=None,
                )
                for new_toks, final_item in _iter_decode_mtp(
                    self,
                    b1_state,
                    draft_k=stream_mtp_draft_k,
                    mtp_tracker=stream_mtp_tracker,
                    adaptive_circuit_breaker=(speculative is None),
                    suffix_drafter=eff_suffix_drafter,
                    preserve_session=preserve_sess,
                ):
                    for tok_id in new_toks:
                        output.append(tok_id)
                        for ev in _stream_token_events(tok_id):
                            yield ev
                    if final_item is not None:
                        output = list(final_item.token_ids)
                        reason = str(final_item.finish_reason)
            elif hidden is not None:
                while len(output) < eff_ans_max:
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    picked, _ = self._choose(
                        hidden,
                        output,
                        helper,
                        matcher,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        rng=rng_ans,
                        telemetry=False,
                        loop_abort=bool(loop_abort),
                    )
                    if picked < 0:
                        reason = "invalid_logits"
                        break
                    if matcher is not None and not matcher.validate_tokens([picked]):
                        reason = "no_valid_token"
                        break
                    if picked in ans_stops:
                        reason = "stop"
                        break
                    if matcher is not None:
                        matcher.consume_token(picked)
                    output.append(picked)
                    for ev in _stream_token_events(picked):
                        yield ev

                    if loop_abort and _is_repeat_abort(
                        output, matcher, self.tokenizer
                    ):
                        reason = "loop"
                        break
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    if len(output) < eff_ans_max:
                        hidden = self._decode(picked, cache)

            if (
                reason == "length"
                and matcher is not None
                and matcher.is_accepting()
                and len(output) >= len(helper.upfront_ff)
            ):
                reason = "stop"

            tail_c, emitted_content = _flush_utf8_delta(
                self.tokenizer, content_ids, emitted_content, final=True
            )
            if tail_c:
                yield {"content": tail_c}
            if in_tool_call and tool_buf:
                incomplete_tool_markup = True

            if (
                emitted_tool_calls > 0
                and not incomplete_tool_markup
                and reason == "stop"
            ):
                reason = "tool_calls"

            yield {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(think_ids) + generated_close + len(output),
                "finish_reason": reason,
            }

    def extract_json(self, prompt, schema, **options):
        """Generate and parse one complete schema-constrained JSON value."""
        result = self.generate(prompt, json_schema=schema, **options)
        if result.finish_reason != "stop":
            raise ValueError(
                f"Qwen4 did not finish JSON generation ({result.finish_reason})"
            )
        return json.loads(result.text)

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        prompt_list = list(prompts)
        eff_bs = max(1, int(batch_size))

        def _run_locked() -> np.ndarray:
            self._check_no_active_stream("first_token_logits")
            if getattr(self, "_closed", False) or getattr(self, "model", None) is None:
                raise RuntimeError("FastQwen4Engine is closed")
            v_full = int(self.model.active_vocab_size)
            if not prompt_list:
                return np.empty((0, v_full), dtype=np.float32)

            fallback_tok = int(
                getattr(self.tokenizer, "bos_token_id", None) or self.model.config.eos_id
            )
            prompt_ids_list = [
                self._encode_batch_prompt(
                    p,
                    system_prompt=system_prompt,
                    tools=None,
                    use_chat_template=True,
                    enable_thinking=False,
                    reasoning_effort="off",
                    preserve_thinking=None,
                    think_open_ids=[],
                )
                or [fallback_tok]
                for p in prompt_list
            ]

            needs_pruned_scatter = (
                getattr(self.model, "sample_indices", None) is not None
                and getattr(self.model, "_cold_lm_head", None) is None
            )
            n2o = (
                np.asarray(self.new_to_old, dtype=np.int64)
                if needs_pruned_scatter
                else None
            )
            out_rows: list[np.ndarray] = []
            n_total = len(prompt_ids_list)
            for idx, ids in enumerate(prompt_ids_list):
                cache = self._make_b1_cache(len(ids) + 4)
                hidden = self._prefill(ids, cache)
                lg = self.model.compute_full_logits_1d(hidden).astype(mx.float32)
                mx.eval(lg)  # guard: allow-eval
                raw = np.asarray(lg, dtype=np.float32).reshape(-1)  # guard: allow-sync
                if needs_pruned_scatter and n2o is not None:
                    full = np.full(v_full, -1e9, dtype=np.float32)
                    full[n2o] = raw[: len(n2o)]
                else:
                    full = raw[:v_full]
                out_rows.append(full)
                del cache
                if ((idx + 1) % eff_bs == 0 or (idx + 1) == n_total) and callable(
                    getattr(mx, "clear_cache", None)
                ):
                    mx.clear_cache()

            return np.ascontiguousarray(np.stack(out_rows, axis=0), dtype=np.float32)

        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return _run_locked()
        return _run_locked()


def _is_repeat_abort(ids, matcher, tokenizer):
    min_consec = 6 if matcher is not None else 5
    if len(ids) < 4 * min_consec:
        return False
    if not is_repeat_loop_abort(
        ids,
        min_consecutive_4gram=min_consec,
        decode_fn=lambda seq: tokenizer.decode(list(seq)),
    ):
        return False
    if matcher is not None and not matcher.is_accepting():
        return False
    body = tokenizer.decode_bytes(ids)
    is_json = matcher is not None or body.lstrip().startswith((b"{", b"["))
    return not (is_json and _json_brackets_open(body))


__all__ = ["FastQwen4Engine", "GenerationItem", "Qwen4MemoryLimits"]
