"""Clean-room Anthropic `/v1/messages` protocol translator, canonical tool-schema serializer,
incremental SSE generator, `/v1/messages/count_tokens`, and human-outcome wait-saved telemetry.

Designed as a zero-dependency drop-in module for `fast_shared.server` (`make_chat_handler`,
`make_unified_handler`, `OpenAIChatAdapter`, `UnifiedOpenAIServer`, and all fast-* model servers).

Prior-art anchors (clean-room synthesis — zero external code copied):
- arXiv:2612.11419v2 ("Residency Is Not Enough"): deterministic canonical tool-schema
  serialization eliminates tool-order and JSON key-order KV prefix cache invalidations.
- oMLX human-outcome telemetry framing: surface concrete `ttft_ms` and
  `estimated_prefill_saved_ms` alongside Anthropic `usage` cache counters.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import re
import threading
import time
from typing import Any, Callable, Literal
import uuid

from fast_shared.embeddings import accepts_kwarg
from fast_shared.server import (
    DEFAULT_MAX_BODY_BYTES,
    JsonHTTPHandler,
    _gen_kwargs,
    _resolve_route_target,
    clear_mlx_arena,
    get_engine_lock,
)

ANTHROPIC_DEFAULT_VERSION = "2023-06-01"
ANTHROPIC_ALLOWED_CACHE_TTLS = frozenset({"5m", "1h"})
ANTHROPIC_DEFAULT_MAX_CACHE_BREAKPOINTS = 4
_TOOL_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ANTHROPIC_VERSION_RE = re.compile(r"^[0-9A-Za-z._-]{1,32}$")


def sanitize_anthropic_version(raw: Any) -> str:
    """Validate incoming `anthropic-version` header against CRLF/control injection."""
    if raw is None:
        return ANTHROPIC_DEFAULT_VERSION
    text = str(raw).strip()
    if _ANTHROPIC_VERSION_RE.match(text):
        return text
    return ANTHROPIC_DEFAULT_VERSION
_UNORDERED_SCHEMA_ARRAY_KEYS = frozenset({"anyOf", "oneOf", "allOf"})
_SET_STRING_ARRAY_KEYS = frozenset({"required", "type"})


class AnthropicAPIError(ValueError):
    """Structured error carrying HTTP status and Anthropic error type."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.error_type = error_type or anthropic_error_type_for_status(self.status)

    def to_payload(self) -> dict[str, Any]:
        return build_anthropic_error(self.message, error_type=self.error_type)


def anthropic_error_type_for_status(status: int) -> str:
    """Map HTTP status codes to official Anthropic error types."""
    mapping = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        500: "api_error",
        529: "overloaded_error",
    }
    return mapping.get(int(status), "api_error" if int(status) >= 500 else "invalid_request_error")


def build_anthropic_error(
    message: str,
    *,
    error_type: str = "invalid_request_error",
) -> dict[str, Any]:
    """Build an official Anthropic error JSON envelope."""
    return {
        "type": "error",
        "error": {
            "type": str(error_type),
            "message": str(message),
        },
    }


def _validate_cache_control(raw: Any, *, field_path: str = "cache_control") -> dict[str, Any] | None:
    """Strictly validate an Anthropic `cache_control` object; fail-closed on malformed values."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise AnthropicAPIError(400, f"`{field_path}` must be an object, got {type(raw).__name__}")
    allowed_keys = {"type", "ttl"}
    unknown = set(raw.keys()) - allowed_keys
    if unknown:
        raise AnthropicAPIError(
            400,
            f"`{field_path}` contains unsupported field(s): {', '.join(sorted(map(str, unknown)))}",
        )
    ctype = raw.get("type")
    if ctype != "ephemeral":
        raise AnthropicAPIError(
            400,
            f"`{field_path}.type` must be 'ephemeral', got {ctype!r}",
        )
    out: dict[str, Any] = {"type": "ephemeral"}
    if "ttl" in raw and raw["ttl"] is not None:
        ttl = raw["ttl"]
        if not isinstance(ttl, str) or ttl not in ANTHROPIC_ALLOWED_CACHE_TTLS:
            raise AnthropicAPIError(
                400,
                f"`{field_path}.ttl` must be one of {sorted(ANTHROPIC_ALLOWED_CACHE_TTLS)}, got {ttl!r}",
            )
        out["ttl"] = ttl
    return out


# ---------------------------------------------------------------------------
# Deterministic Canonical Tool-Schema Serializer (arXiv:2612.11419v2)
# ---------------------------------------------------------------------------


def canonicalize_json_value(
    node: Any,
    *,
    sort_schema_sets: bool = True,
    _parent_key: str | None = None,
) -> Any:
    """Recursively canonicalize arbitrary JSON structures with strictly sorted dict keys.

    Because Python 3.7+ preserves dict insertion order, returning dicts with keys
    inserted in sorted order guarantees bit-identical serialization even when
    downstream encoders call `json.dumps(obj)` without `sort_keys=True`.
    """
    t = type(node)
    if t is str or t is int or t is float or t is bool or node is None:
        return node
    if t is dict:
        keys = sorted(node.keys()) if all(type(k) is str for k in node) else sorted(node.keys(), key=str)
        return {
            (k if type(k) is str else str(k)): canonicalize_json_value(
                node[k],
                sort_schema_sets=sort_schema_sets,
                _parent_key=(k if type(k) is str else str(k)),
            )
            for k in keys
        }
    if t is list:
        items = [
            canonicalize_json_value(item, sort_schema_sets=sort_schema_sets, _parent_key=None)
            for item in node
        ]
        if sort_schema_sets:
            if _parent_key in _SET_STRING_ARRAY_KEYS and all(type(x) is str for x in items):
                return sorted(dict.fromkeys(items))
            if _parent_key in _UNORDERED_SCHEMA_ARRAY_KEYS:
                return sorted(
                    items,
                    key=lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")),
                )
        return items
    if isinstance(node, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(node.keys(), key=str):
            ks = str(k)
            out[ks] = canonicalize_json_value(
                node[k],
                sort_schema_sets=sort_schema_sets,
                _parent_key=ks,
            )
        return out
    return node


def canonicalize_tool_schema(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a canonical, recursively key-sorted JSON Schema dict for a tool definition."""
    if schema is None:
        return {"properties": {}, "type": "object"}
    if not isinstance(schema, Mapping):
        raise AnthropicAPIError(
            400,
            f"Tool schema must be a JSON object, got {type(schema).__name__}",
        )
    if "cache_control" in schema:
        schema = {str(k): v for k, v in schema.items() if str(k) != "cache_control"}
    result = canonicalize_json_value(schema, sort_schema_sets=True)
    assert isinstance(result, dict)
    return result


def canonicalize_tools(
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    sort_by_name: bool = True,
    output_format: Literal["openai", "anthropic"] = "openai",
) -> list[dict[str, Any]]:
    """Canonicalize Anthropic or OpenAI tool definitions into deterministic key-sorted dicts.

    Arbitrary permutations of:
    - tool list order (when `sort_by_name=True`),
    - top-level tool keys (`name`, `description`, `input_schema`),
    - nested `properties`, `$defs`, `required`, `anyOf`/`oneOf`/`allOf` keys
    produce bit-identical dicts, JSON strings, and downstream prompt tokens.
    """
    if tools is None:
        return []
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise AnthropicAPIError(400, "`tools` must be a list of tool definitions")

    canonical_entries: list[tuple[str, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for idx, raw_tool in enumerate(tools):
        if not isinstance(raw_tool, Mapping):
            raise AnthropicAPIError(400, f"`tools[{idx}]` must be an object")

        # Validate optional cache_control on tool entry (fail-closed) but exclude from canonical schema.
        if "cache_control" in raw_tool:
            _validate_cache_control(raw_tool["cache_control"], field_path=f"tools[{idx}].cache_control")

        ttype = raw_tool.get("type")
        if ttype == "function" and isinstance(raw_tool.get("function"), Mapping):
            fn_src = raw_tool["function"]
            name = fn_src.get("name")
            description = fn_src.get("description")
            raw_schema = fn_src.get("parameters", fn_src.get("input_schema"))
        else:
            if ttype is not None and ttype not in ("custom", "function"):
                raise AnthropicAPIError(400, f"Unsupported tool type at `tools[{idx}]`: {ttype!r}")
            name = raw_tool.get("name")
            description = raw_tool.get("description")
            raw_schema = raw_tool.get("input_schema", raw_tool.get("parameters"))

        if not isinstance(name, str) or not name.strip():
            raise AnthropicAPIError(400, f"`tools[{idx}].name` must be a non-empty string")
        name_clean = name.strip()
        if name_clean in seen_names:
            raise AnthropicAPIError(400, f"Duplicate tool name `{name_clean}` in `tools`")
        seen_names.add(name_clean)

        if description is not None and not isinstance(description, str):
            raise AnthropicAPIError(400, f"`tools[{idx}].description` must be a string")

        canon_schema = canonicalize_tool_schema(raw_schema)
        # Keys constructed directly in strictly sorted order (zero redundant second pass).
        if output_format == "openai":
            fn_obj: dict[str, Any] = {}
            if description is not None:
                fn_obj["description"] = description
            fn_obj["name"] = name_clean
            fn_obj["parameters"] = canon_schema
            canon_tool: dict[str, Any] = {"function": fn_obj, "type": "function"}
        else:
            canon_tool = {}
            if description is not None:
                canon_tool["description"] = description
            canon_tool["input_schema"] = canon_schema
            canon_tool["name"] = name_clean

        canonical_entries.append((name_clean, canon_tool))

    if sort_by_name:
        canonical_entries.sort(key=lambda entry: entry[0])

    return [entry[1] for entry in canonical_entries]


def serialize_canonical_tools(
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    sort_by_name: bool = True,
    output_format: Literal["openai", "anthropic"] = "openai",
) -> str:
    """Serialize canonicalized tool schemas to compact, deterministic JSON."""
    canon = canonicalize_tools(tools, sort_by_name=sort_by_name, output_format=output_format)
    return json.dumps(canon, ensure_ascii=False, separators=(",", ":"))


def _hash_already_canonical_prefix(
    *,
    system_text: str | None,
    canon_tools: Sequence[Mapping[str, Any]] | None,
    messages: Sequence[Mapping[str, Any]] | None,
) -> str:
    envelope = {
        "messages": list(messages or ()),
        "system": system_text or "",
        "tools": list(canon_tools or ()),
    }
    raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_prefix_hash(
    *,
    system_text: str | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    sort_tools: bool = True,
) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical `(tools, system, messages)`."""
    canon_tools = canonicalize_tools(tools, sort_by_name=sort_tools, output_format="openai") if tools else []
    canon_msgs = canonicalize_json_value(list(messages or ()), sort_schema_sets=False)
    return _hash_already_canonical_prefix(
        system_text=system_text,
        canon_tools=canon_tools,
        messages=canon_msgs,
    )


# ---------------------------------------------------------------------------
# Human-Outcome Wait-Saved Telemetry
# ---------------------------------------------------------------------------


class PrefillRateTracker:
    """Thread-safe rolling median tracker of measured prefill throughput (tok/s).

    Used to compute concrete `estimated_prefill_saved_ms = cached_tokens / prefill_tok_s * 1000`
    even on warm follow-up turns where nearly all prompt tokens hit the prefix cache.
    """

    def __init__(self, *, max_samples: int = 32) -> None:
        self._lock = threading.Lock()
        self._samples: deque[float] = deque(maxlen=max(1, int(max_samples)))

    def observe(self, prefill_tok_s: float | None) -> None:
        if prefill_tok_s is None:
            return
        val = float(prefill_tok_s)
        if not math.isfinite(val) or val <= 0.0:
            return
        with self._lock:
            self._samples.append(val)

    @property
    def median_prefill_tok_s(self) -> float | None:
        with self._lock:
            if not self._samples:
                return None
            ordered = sorted(self._samples)
            mid = len(ordered) // 2
            if len(ordered) % 2 == 1:
                return ordered[mid]
            return 0.5 * (ordered[mid - 1] + ordered[mid])


def compute_wait_saved_telemetry(
    *,
    prompt_tokens: int,
    output_tokens: int,
    cache_read_input_tokens: int,
    cache_creation_input_tokens: int,
    ttft_ms: float,
    total_ms: float | None = None,
    measured_prefill_tok_s: float | None = None,
    prefill_ms: float | None = None,
    tracker: PrefillRateTracker | None = None,
    prefix_hash: str | None = None,
    cache_breakpoints: int = 0,
) -> dict[str, Any]:
    """Compute normalized Anthropic usage counters + human-outcome wait-saved telemetry."""
    total_prompt = max(0, int(prompt_tokens))
    cache_read = min(max(0, int(cache_read_input_tokens)), total_prompt)
    cache_create = min(max(0, int(cache_creation_input_tokens)), max(0, total_prompt - cache_read))
    uncached_input = max(0, total_prompt - cache_read - cache_create)

    eff_prefill_tok_s: float | None = None
    if measured_prefill_tok_s is not None and math.isfinite(float(measured_prefill_tok_s)) and float(measured_prefill_tok_s) > 0.0:
        eff_prefill_tok_s = float(measured_prefill_tok_s)
        if tracker is not None:
            tracker.observe(eff_prefill_tok_s)
    else:
        eff_ms = prefill_ms if (prefill_ms is not None and prefill_ms > 0.0) else (ttft_ms if ttft_ms > 0.0 else None)
        if eff_ms is not None and uncached_input > 0:
            derived = uncached_input / (eff_ms / 1000.0)
            if math.isfinite(derived) and derived > 0.0:
                eff_prefill_tok_s = derived
                if tracker is not None:
                    tracker.observe(derived)
        if eff_prefill_tok_s is None and tracker is not None:
            eff_prefill_tok_s = tracker.median_prefill_tok_s

    if cache_read > 0 and eff_prefill_tok_s is not None and eff_prefill_tok_s > 0.0:
        saved_ms = round((cache_read / eff_prefill_tok_s) * 1000.0, 3)
    else:
        saved_ms = 0.0

    out: dict[str, Any] = {
        "ttft_ms": round(max(0.0, float(ttft_ms)), 3),
        "estimated_prefill_saved_ms": saved_ms,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_create,
        "uncached_input_tokens": uncached_input,
        "output_tokens": max(0, int(output_tokens)),
        "cache_breakpoints": int(cache_breakpoints),
    }
    if total_ms is not None:
        out["total_ms"] = round(max(0.0, float(total_ms)), 3)
    if eff_prefill_tok_s is not None:
        out["prefill_tok_s"] = round(eff_prefill_tok_s, 3)
    if prefix_hash:
        out["canonical_prefix_hash"] = prefix_hash
    return out


def build_telemetry_headers(
    telemetry: Mapping[str, Any],
    *,
    request_id: str | None = None,
    anthropic_version: str = ANTHROPIC_DEFAULT_VERSION,
) -> dict[str, str]:
    """Format human-outcome wait-saved telemetry + Anthropic metadata as HTTP headers."""
    headers: dict[str, str] = {
        "anthropic-version": anthropic_version or ANTHROPIC_DEFAULT_VERSION,
        "request-id": request_id or f"req_{uuid.uuid4().hex[:24]}",
    }
    if "ttft_ms" in telemetry:
        headers["X-FastSilicon-TTFT-Ms"] = f"{float(telemetry['ttft_ms']):.3f}"
    if "estimated_prefill_saved_ms" in telemetry:
        headers["X-FastSilicon-Estimated-Prefill-Saved-Ms"] = (
            f"{float(telemetry['estimated_prefill_saved_ms']):.3f}"
        )
    if "cache_read_input_tokens" in telemetry:
        headers["X-FastSilicon-Cache-Read-Tokens"] = str(int(telemetry["cache_read_input_tokens"]))
    if "cache_creation_input_tokens" in telemetry:
        headers["X-FastSilicon-Cache-Creation-Tokens"] = str(int(telemetry["cache_creation_input_tokens"]))
    if "prefill_tok_s" in telemetry and telemetry["prefill_tok_s"] is not None:
        headers["X-FastSilicon-Prefill-Tok-S"] = f"{float(telemetry['prefill_tok_s']):.3f}"
    if telemetry.get("canonical_prefix_hash"):
        headers["X-FastSilicon-Prefix-Hash"] = str(telemetry["canonical_prefix_hash"])
    return headers


# ---------------------------------------------------------------------------
# Anthropic Request Translation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheBreakpointRef:
    """A validated `cache_control` breakpoint extracted from an Anthropic request."""

    scope: Literal["tools", "system", "message"]
    index: int
    block_index: int | None
    ttl: str = "5m"


@dataclass
class TranslatedAnthropicRequest:
    """Normalized internal representation of an Anthropic `/v1/messages` request."""

    model: str
    messages: list[dict[str, Any]]
    system_text: str | None
    tools: list[dict[str, Any]] | None
    tool_choice: Any | None
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    stop_sequences: list[str]
    stream: bool
    enable_thinking: bool
    thinking_budget_tokens: int | None
    json_schema: dict[str, Any] | None
    response_format: dict[str, Any] | None
    cache_breakpoints: list[CacheBreakpointRef]
    canonical_prefix_hash: str
    metadata: dict[str, Any] | None = None
    message_end_offsets: tuple[int, ...] = ()

    def to_openai_request(self) -> dict[str, Any]:
        """Build an OpenAI-compatible chat request dict suitable for `OpenAIChatAdapter`."""
        req: dict[str, Any] = {
            "model": self.model,
            "messages": list(self.messages),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": self.stream,
            "enable_thinking": self.enable_thinking,
        }
        if self.thinking_budget_tokens is not None:
            req["thinking_budget_tokens"] = self.thinking_budget_tokens
        if self.tools:
            req["tools"] = self.tools
        if self.response_format is not None:
            req["response_format"] = self.response_format
        elif self.json_schema is not None:
            req["json_schema"] = self.json_schema
        return req


def _extract_tool_result_text(content: Any, *, field_path: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for idx, block in enumerate(content):
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                btype = block.get("type")
                if btype == "text":
                    txt = block.get("text")
                    if not isinstance(txt, str):
                        raise AnthropicAPIError(400, f"`{field_path}[{idx}].text` must be a string")
                    parts.append(txt)
                elif btype == "image":
                    parts.append("[image]")
                else:
                    raise AnthropicAPIError(
                        400,
                        f"Unsupported tool_result content block type `{btype!r}` at `{field_path}[{idx}]`",
                    )
            else:
                raise AnthropicAPIError(400, f"`{field_path}[{idx}]` must be a content block object")
        return "\n".join(parts)
    raise AnthropicAPIError(400, f"`{field_path}` must be a string or list of content blocks")


def _translate_image_block(block: Mapping[str, Any], *, field_path: str) -> dict[str, Any]:
    src = block.get("source")
    if not isinstance(src, Mapping):
        raise AnthropicAPIError(400, f"`{field_path}.source` must be an object")
    stype = src.get("type")
    if stype == "base64":
        mt = src.get("media_type")
        data = src.get("data")
        if not isinstance(mt, str) or not mt or not isinstance(data, str) or not data:
            raise AnthropicAPIError(400, f"`{field_path}.source` base64 requires media_type and data")
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{data}"}}
    if stype == "url":
        url = src.get("url")
        if not isinstance(url, str) or not url:
            raise AnthropicAPIError(400, f"`{field_path}.source` url requires non-empty url")
        return {"type": "image_url", "image_url": {"url": url}}
    raise AnthropicAPIError(400, f"Unsupported image source type at `{field_path}`: {stype!r}")


def _extract_anthropic_json_schema(req: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract structured JSON Schema from `output_config`, `response_format`, or `json_schema`."""
    output_cfg = req.get("output_config")
    if output_cfg is not None:
        if not isinstance(output_cfg, Mapping):
            raise AnthropicAPIError(400, "`output_config` must be an object")
        fmt = output_cfg.get("format")
        if fmt is not None:
            if not isinstance(fmt, Mapping):
                raise AnthropicAPIError(400, "`output_config.format` must be an object")
            ftype = fmt.get("type")
            if ftype == "json_schema":
                schema = fmt.get("schema")
                if not isinstance(schema, Mapping):
                    raise AnthropicAPIError(400, "`output_config.format.schema` must be a JSON Schema object")
                schema_dict = dict(schema)
                return schema_dict, {
                    "type": "json_schema",
                    "json_schema": {"name": str(fmt.get("name") or "output"), "schema": schema_dict},
                }
            if ftype == "text":
                return None, None
            raise AnthropicAPIError(400, f"Unsupported `output_config.format.type`: {ftype!r}")

    rf = req.get("response_format")
    if rf is not None:
        if not isinstance(rf, Mapping):
            raise AnthropicAPIError(400, "`response_format` must be an object")
        rtype = rf.get("type")
        if rtype == "text":
            return None, None
        if rtype == "json_object":
            return {"type": "object"}, {"type": "json_object"}
        if rtype == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, Mapping) or not isinstance(js.get("schema"), Mapping):
                raise AnthropicAPIError(400, "`response_format.json_schema.schema` must be a JSON Schema object")
            schema_dict = dict(js["schema"])
            return schema_dict, {
                "type": "json_schema",
                "json_schema": {"name": str(js.get("name") or "output"), "schema": schema_dict},
            }
        raise AnthropicAPIError(400, f"Unsupported `response_format.type`: {rtype!r}")

    js_raw = req.get("json_schema")
    if js_raw is not None:
        if isinstance(js_raw, str):
            try:
                parsed = json.loads(js_raw)
            except ValueError as exc:
                raise AnthropicAPIError(400, f"Invalid `json_schema` JSON string: {exc}") from exc
            if not isinstance(parsed, dict):
                raise AnthropicAPIError(400, "`json_schema` must decode to a JSON object")
            return parsed, {"type": "json_schema", "json_schema": {"name": "output", "schema": parsed}}
        if isinstance(js_raw, Mapping):
            schema_dict = dict(js_raw)
            return schema_dict, {"type": "json_schema", "json_schema": {"name": "output", "schema": schema_dict}}
        raise AnthropicAPIError(400, "`json_schema` must be a JSON Schema object")

    return None, None


def translate_anthropic_request(
    req: Mapping[str, Any],
    *,
    default_model: str = "fast-silicon",
    require_max_tokens: bool = True,
    canonicalize_tool_order: bool = True,
    max_cache_breakpoints: int = ANTHROPIC_DEFAULT_MAX_CACHE_BREAKPOINTS,
) -> TranslatedAnthropicRequest:
    """Validate and translate an Anthropic `/v1/messages` (or `count_tokens`) request."""
    if not isinstance(req, Mapping):
        raise AnthropicAPIError(400, "Request body must be a JSON object")

    raw_model = req.get("model")
    if raw_model is None:
        model = str(default_model)
    elif isinstance(raw_model, str) and raw_model.strip():
        model = raw_model.strip()
    else:
        raise AnthropicAPIError(400, "`model` must be a non-empty string")

    # max_tokens (required on /v1/messages, optional on /v1/messages/count_tokens)
    raw_max_tokens = req.get("max_tokens")
    if raw_max_tokens is None:
        if require_max_tokens:
            raise AnthropicAPIError(400, "`max_tokens` is required and must be a positive integer")
        max_tokens = 1
    else:
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens < 1:
            raise AnthropicAPIError(400, f"`max_tokens` must be a positive integer, got {raw_max_tokens!r}")
        max_tokens = int(raw_max_tokens)

    # temperature
    raw_temp = req.get("temperature", 0.0)
    if raw_temp is None:
        temperature = 0.0
    elif isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        raise AnthropicAPIError(400, f"`temperature` must be a number, got {raw_temp!r}")
    else:
        temperature = float(raw_temp)
        if not math.isfinite(temperature) or temperature < 0.0 or temperature > 2.0:
            raise AnthropicAPIError(400, f"`temperature` must be in [0.0, 2.0], got {raw_temp!r}")

    # top_p
    raw_top_p = req.get("top_p", 1.0)
    if raw_top_p is None:
        top_p = 1.0
    elif isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
        raise AnthropicAPIError(400, f"`top_p` must be a number, got {raw_top_p!r}")
    else:
        top_p = float(raw_top_p)
        if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise AnthropicAPIError(400, f"`top_p` must be in (0.0, 1.0], got {raw_top_p!r}")

    # top_k
    raw_top_k = req.get("top_k")
    if raw_top_k is None:
        top_k: int | None = None
    elif isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 1:
        raise AnthropicAPIError(400, f"`top_k` must be a positive integer, got {raw_top_k!r}")
    else:
        top_k = int(raw_top_k)

    # stream
    raw_stream = req.get("stream", False)
    if not isinstance(raw_stream, bool):
        raise AnthropicAPIError(400, f"`stream` must be a boolean, got {raw_stream!r}")
    stream = raw_stream

    # stop_sequences
    raw_stops = req.get("stop_sequences")
    stop_sequences: list[str] = []
    if raw_stops is not None:
        if not isinstance(raw_stops, list) or not all(isinstance(s, str) and len(s) > 0 for s in raw_stops):
            raise AnthropicAPIError(400, "`stop_sequences` must be a list of non-empty strings")
        stop_sequences = list(raw_stops)

    # metadata
    raw_meta = req.get("metadata")
    if raw_meta is not None and not isinstance(raw_meta, Mapping):
        raise AnthropicAPIError(400, "`metadata` must be an object")
    metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else None

    # thinking
    enable_thinking = False
    thinking_budget_tokens: int | None = None
    raw_thinking = req.get("thinking")
    if raw_thinking is not None:
        if not isinstance(raw_thinking, Mapping):
            raise AnthropicAPIError(400, "`thinking` must be an object")
        ttype = raw_thinking.get("type")
        if ttype == "disabled":
            enable_thinking = False
            thinking_budget_tokens = None
        elif ttype == "enabled":
            raw_budget = raw_thinking.get("budget_tokens")
            if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 1:
                raise AnthropicAPIError(
                    400,
                    f"`thinking.budget_tokens` must be a positive integer, got {raw_budget!r}",
                )
            enable_thinking = True
            thinking_budget_tokens = int(raw_budget)
        elif ttype == "adaptive":
            enable_thinking = True
            raw_budget = raw_thinking.get("budget_tokens")
            if raw_budget is not None:
                if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 1:
                    raise AnthropicAPIError(
                        400,
                        f"`thinking.budget_tokens` must be a positive integer, got {raw_budget!r}",
                    )
                thinking_budget_tokens = int(raw_budget)
        else:
            raise AnthropicAPIError(
                400,
                f"`thinking.type` must be 'enabled', 'disabled', or 'adaptive', got {ttype!r}",
            )

    breakpoints: list[CacheBreakpointRef] = []

    # tools (validated & deterministically canonicalized)
    raw_tools = req.get("tools")
    canon_tools: list[dict[str, Any]] | None = None
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise AnthropicAPIError(400, "`tools` must be a list")
        for idx, t in enumerate(raw_tools):
            if isinstance(t, Mapping) and "cache_control" in t:
                cc = _validate_cache_control(t["cache_control"], field_path=f"tools[{idx}].cache_control")
                if cc is not None:
                    breakpoints.append(
                        CacheBreakpointRef(scope="tools", index=idx, block_index=None, ttl=cc.get("ttl", "5m"))
                    )
        if raw_tools:
            canon_tools = canonicalize_tools(
                raw_tools,
                sort_by_name=canonicalize_tool_order,
                output_format="openai",
            )

    # tool_choice
    raw_tc = req.get("tool_choice")
    tool_choice: Any | None = None
    if raw_tc is not None:
        if not isinstance(raw_tc, Mapping):
            raise AnthropicAPIError(400, "`tool_choice` must be an object")
        tctype = raw_tc.get("type")
        if tctype == "auto":
            tool_choice = "auto"
        elif tctype == "any":
            tool_choice = "required"
        elif tctype == "none":
            tool_choice = "none"
        elif tctype == "tool":
            tname = raw_tc.get("name")
            if not isinstance(tname, str) or not tname.strip():
                raise AnthropicAPIError(400, "`tool_choice.name` must be a non-empty string for type='tool'")
            tname = tname.strip()
            if canon_tools is not None:
                valid_names = {t["function"]["name"] for t in canon_tools}
                if tname not in valid_names:
                    raise AnthropicAPIError(400, f"`tool_choice.name` `{tname}` is not defined in `tools`")
            tool_choice = {"type": "function", "function": {"name": tname}}
        else:
            raise AnthropicAPIError(400, f"Unsupported `tool_choice.type`: {tctype!r}")

    # json_schema / response_format / output_config
    json_schema, response_format = _extract_anthropic_json_schema(req)
    if canon_tools and json_schema is not None:
        raise AnthropicAPIError(400, "Cannot combine `tools` with `output_config`/`response_format`/`json_schema`")

    # system prompt (str or list of text blocks with optional cache_control)
    raw_system = req.get("system")
    system_text: str | None = None
    if raw_system is not None:
        if isinstance(raw_system, str):
            system_text = raw_system
        elif isinstance(raw_system, list):
            sys_parts: list[str] = []
            for idx, blk in enumerate(raw_system):
                if not isinstance(blk, Mapping):
                    raise AnthropicAPIError(400, f"`system[{idx}]` must be an object")
                if blk.get("type") != "text":
                    raise AnthropicAPIError(
                        400,
                        f"`system[{idx}].type` must be 'text', got {blk.get('type')!r}",
                    )
                txt = blk.get("text")
                if not isinstance(txt, str):
                    raise AnthropicAPIError(400, f"`system[{idx}].text` must be a string")
                if "cache_control" in blk:
                    cc = _validate_cache_control(blk["cache_control"], field_path=f"system[{idx}].cache_control")
                    if cc is not None:
                        breakpoints.append(
                            CacheBreakpointRef(scope="system", index=0, block_index=idx, ttl=cc.get("ttl", "5m"))
                        )
                sys_parts.append(txt)
            system_text = "\n\n".join(sys_parts)
        else:
            raise AnthropicAPIError(400, "`system` must be a string or list of text blocks")

    # messages
    raw_messages = req.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise AnthropicAPIError(400, "`messages` must be a non-empty list")

    translated_msgs: list[dict[str, Any]] = []
    if system_text is not None and system_text != "":
        translated_msgs.append({"role": "system", "content": system_text})

    message_end_offsets: list[int] = []
    for m_idx, raw_msg in enumerate(raw_messages):
        if not isinstance(raw_msg, Mapping):
            raise AnthropicAPIError(400, f"`messages[{m_idx}]` must be an object")
        role = raw_msg.get("role")
        if role not in ("user", "assistant"):
            raise AnthropicAPIError(400, f"`messages[{m_idx}].role` must be 'user' or 'assistant', got {role!r}")

        content = raw_msg.get("content")
        if isinstance(content, str):
            translated_msgs.append({"role": role, "content": content})
            message_end_offsets.append(len(translated_msgs))
            continue
        if not isinstance(content, list) or not content:
            raise AnthropicAPIError(
                400,
                f"`messages[{m_idx}].content` must be a string or non-empty list of content blocks",
            )

        if role == "user":
            pending_user_parts: list[Any] = []

            def _flush_user_parts() -> None:
                if not pending_user_parts:
                    return
                if all(isinstance(p, str) for p in pending_user_parts):
                    translated_msgs.append({"role": "user", "content": "\n".join(pending_user_parts)})
                else:
                    parts_out = [
                        {"type": "text", "text": p} if isinstance(p, str) else p
                        for p in pending_user_parts
                    ]
                    translated_msgs.append({"role": "user", "content": parts_out})
                pending_user_parts.clear()

            for b_idx, blk in enumerate(content):
                if not isinstance(blk, Mapping):
                    raise AnthropicAPIError(400, f"`messages[{m_idx}].content[{b_idx}]` must be an object")
                if "cache_control" in blk:
                    cc = _validate_cache_control(
                        blk["cache_control"],
                        field_path=f"messages[{m_idx}].content[{b_idx}].cache_control",
                    )
                    if cc is not None:
                        breakpoints.append(
                            CacheBreakpointRef(
                                scope="message",
                                index=m_idx,
                                block_index=b_idx,
                                ttl=cc.get("ttl", "5m"),
                            )
                        )
                btype = blk.get("type")
                if btype == "text":
                    txt = blk.get("text")
                    if not isinstance(txt, str):
                        raise AnthropicAPIError(400, f"`messages[{m_idx}].content[{b_idx}].text` must be a string")
                    pending_user_parts.append(txt)
                elif btype == "tool_result":
                    _flush_user_parts()
                    tu_id = blk.get("tool_use_id")
                    if not isinstance(tu_id, str) or not tu_id.strip():
                        raise AnthropicAPIError(
                            400,
                            f"`messages[{m_idx}].content[{b_idx}].tool_use_id` must be a non-empty string",
                        )
                    is_err = blk.get("is_error", False)
                    if not isinstance(is_err, bool):
                        raise AnthropicAPIError(
                            400,
                            f"`messages[{m_idx}].content[{b_idx}].is_error` must be a boolean",
                        )
                    res_text = _extract_tool_result_text(
                        blk.get("content"),
                        field_path=f"messages[{m_idx}].content[{b_idx}].content",
                    )
                    if is_err and res_text and not res_text.lower().startswith("error"):
                        res_text = f"Error: {res_text}"
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tu_id.strip(),
                        "content": res_text,
                    }
                    if is_err:
                        tool_msg["is_error"] = True
                    translated_msgs.append(tool_msg)
                elif btype == "image":
                    pending_user_parts.append(
                        _translate_image_block(blk, field_path=f"messages[{m_idx}].content[{b_idx}]")
                    )
                else:
                    raise AnthropicAPIError(
                        400,
                        f"Unsupported user content block type `{btype!r}` at `messages[{m_idx}].content[{b_idx}]`",
                    )
            _flush_user_parts()
        else:
            # Assistant message: may contain thinking, redacted_thinking, text, tool_use blocks
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for b_idx, blk in enumerate(content):
                if not isinstance(blk, Mapping):
                    raise AnthropicAPIError(400, f"`messages[{m_idx}].content[{b_idx}]` must be an object")
                if "cache_control" in blk:
                    cc = _validate_cache_control(
                        blk["cache_control"],
                        field_path=f"messages[{m_idx}].content[{b_idx}].cache_control",
                    )
                    if cc is not None:
                        breakpoints.append(
                            CacheBreakpointRef(
                                scope="message",
                                index=m_idx,
                                block_index=b_idx,
                                ttl=cc.get("ttl", "5m"),
                            )
                        )
                btype = blk.get("type")
                if btype == "text":
                    txt = blk.get("text")
                    if not isinstance(txt, str):
                        raise AnthropicAPIError(400, f"`messages[{m_idx}].content[{b_idx}].text` must be a string")
                    text_parts.append(txt)
                elif btype == "thinking":
                    th = blk.get("thinking")
                    if not isinstance(th, str):
                        raise AnthropicAPIError(400, f"`messages[{m_idx}].content[{b_idx}].thinking` must be a string")
                    thinking_parts.append(th)
                elif btype == "redacted_thinking":
                    continue
                elif btype == "tool_use":
                    tc_id = blk.get("id")
                    tc_name = blk.get("name")
                    tc_input = blk.get("input")
                    if not isinstance(tc_id, str) or not tc_id.strip():
                        raise AnthropicAPIError(
                            400,
                            f"`messages[{m_idx}].content[{b_idx}].id` must be a non-empty string",
                        )
                    if not isinstance(tc_name, str) or not tc_name.strip():
                        raise AnthropicAPIError(
                            400,
                            f"`messages[{m_idx}].content[{b_idx}].name` must be a non-empty string",
                        )
                    if not isinstance(tc_input, Mapping):
                        raise AnthropicAPIError(
                            400,
                            f"`messages[{m_idx}].content[{b_idx}].input` must be a JSON object",
                        )
                    canon_input = canonicalize_json_value(tc_input, sort_schema_sets=False)
                    tool_calls.append(
                        {
                            "id": tc_id.strip(),
                            "type": "function",
                            "function": {
                                "name": tc_name.strip(),
                                "arguments": json.dumps(
                                    canon_input,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    sort_keys=True,
                                ),
                            },
                        }
                    )
                else:
                    raise AnthropicAPIError(
                        400,
                        f"Unsupported assistant content block type `{btype!r}` at `messages[{m_idx}].content[{b_idx}]`",
                    )

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
            }
            if thinking_parts:
                asst_msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls:
                asst_msg["tool_calls"] = tool_calls
            translated_msgs.append(asst_msg)
        message_end_offsets.append(len(translated_msgs))

    if max_cache_breakpoints >= 0 and len(breakpoints) > max_cache_breakpoints:
        raise AnthropicAPIError(
            400,
            f"A maximum of {max_cache_breakpoints} blocks with `cache_control` may be provided (got {len(breakpoints)})",
        )

    prefix_hash = _hash_already_canonical_prefix(
        system_text=system_text,
        canon_tools=canon_tools,
        messages=translated_msgs,
    )

    return TranslatedAnthropicRequest(
        model=model,
        messages=translated_msgs,
        system_text=system_text,
        tools=canon_tools,
        tool_choice=tool_choice,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop_sequences=stop_sequences,
        stream=stream,
        enable_thinking=enable_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
        json_schema=json_schema,
        response_format=response_format,
        cache_breakpoints=breakpoints,
        canonical_prefix_hash=prefix_hash,
        metadata=metadata,
        message_end_offsets=tuple(message_end_offsets),
    )


# ---------------------------------------------------------------------------
# Response & SSE Builders (Non-Streaming + Incremental Anthropic SSE)
# ---------------------------------------------------------------------------


def _normalize_tool_use_id(raw_id: Any) -> str:
    if isinstance(raw_id, str) and raw_id.strip():
        cleaned = raw_id.strip()
        if cleaned.startswith("call_"):
            cleaned = "toolu_" + cleaned[len("call_") :]
        if _TOOL_ID_RE.match(cleaned):
            return cleaned
    return f"toolu_{uuid.uuid4().hex[:24]}"


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str]:
    """Return `(parsed_input_dict, canonical_json_str)` for an OpenAI tool call."""
    if raw_args is None or raw_args == "":
        return {}, "{}"
    if isinstance(raw_args, Mapping):
        d = dict(raw_args)
        return d, json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, "{}"
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                return loaded, json.dumps(loaded, ensure_ascii=False, separators=(",", ":"))
            wrapped = {"value": loaded}
            return wrapped, json.dumps(wrapped, ensure_ascii=False, separators=(",", ":"))
        except ValueError:
            wrapped = {"raw": raw_args}
            return wrapped, json.dumps(wrapped, ensure_ascii=False, separators=(",", ":"))
    wrapped = {"value": raw_args}
    return wrapped, json.dumps(wrapped, ensure_ascii=False, separators=(",", ":"))


def map_stop_reason(
    finish_reason: str | None,
    *,
    has_tool_use: bool = False,
    matched_stop_sequence: str | None = None,
) -> tuple[str, str | None]:
    """Map internal / OpenAI `finish_reason` to Anthropic `(stop_reason, stop_sequence)`."""
    if matched_stop_sequence is not None:
        return "stop_sequence", matched_stop_sequence
    if has_tool_use:
        return "tool_use", None
    norm = (finish_reason or "stop").strip().lower()
    if norm in ("tool_calls", "tool_use", "function_call"):
        return "tool_use", None
    if norm in ("length", "max_tokens"):
        return "max_tokens", None
    if norm in ("stop_sequence",):
        return "stop_sequence", matched_stop_sequence
    if norm in ("content_filter", "refusal"):
        return "refusal", None
    return "end_turn", None


def _apply_stop_sequences(text: str, stop_sequences: Sequence[str]) -> tuple[str, str | None]:
    """Truncate `text` at the earliest matched stop sequence, returning `(trimmed, matched)`."""
    if not text or not stop_sequences:
        return text, None
    best_pos: int | None = None
    best_seq: str | None = None
    for seq in stop_sequences:
        if not seq:
            continue
        pos = text.find(seq)
        if pos != -1 and (best_pos is None or pos < best_pos or (pos == best_pos and len(seq) > len(best_seq or ""))):
            best_pos = pos
            best_seq = seq
    if best_pos is None:
        return text, None
    return text[:best_pos], best_seq


def _extract_cache_and_perf_metrics(item: Any, stats: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract cache read/write token counts and prefill throughput from engine item/stats."""
    st = stats or {}

    def _first_int(*vals: Any) -> int:
        for v in vals:
            if v is not None and not isinstance(v, bool):
                try:
                    return max(0, int(v))
                except (TypeError, ValueError):
                    continue
        return 0

    def _first_float(*vals: Any) -> float | None:
        for v in vals:
            if v is not None and not isinstance(v, bool):
                try:
                    fv = float(v)
                    if math.isfinite(fv) and fv > 0.0:
                        return fv
                except (TypeError, ValueError):
                    continue
        return None

    cache_read = _first_int(
        getattr(item, "cache_read_input_tokens", None),
        getattr(item, "cached_tokens", None),
        getattr(item, "prefix_reused_tokens", None),
        st.get("cache_read_input_tokens"),
        st.get("cached_tokens"),
        st.get("prefix_reused_tokens"),
        st.get("reused_tokens"),
    )
    cache_create = _first_int(
        getattr(item, "cache_creation_input_tokens", None),
        getattr(item, "prefix_written_tokens", None),
        st.get("cache_creation_input_tokens"),
        st.get("prefix_written_tokens"),
        st.get("cache_creation_tokens"),
    )
    prefill_tok_s = _first_float(
        getattr(item, "prefill_tok_s", None),
        getattr(item, "prompt_tps", None),
        st.get("prefill_tok_s"),
        st.get("prompt_tps"),
    )
    prefill_ms = _first_float(
        getattr(item, "prefill_ms", None),
        st.get("prefill_ms"),
    )
    item_ttft_ms = _first_float(
        getattr(item, "ttft_ms", None),
        st.get("ttft_ms"),
    )
    return {
        "cache_read": cache_read,
        "cache_create": cache_create,
        "prefill_tok_s": prefill_tok_s,
        "prefill_ms": prefill_ms,
        "item_ttft_ms": item_ttft_ms,
    }


def build_anthropic_message(
    req_model: str,
    item: Any,
    *,
    stats: Mapping[str, Any] | None = None,
    stop_sequences: Sequence[str] = (),
    request_start_perf: float | None = None,
    tracker: PrefillRateTracker | None = None,
    prefix_hash: str | None = None,
    cache_breakpoints: int = 0,
    include_telemetry_field: bool = True,
    message_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a non-streaming Anthropic Message JSON payload + human-outcome telemetry dict."""
    elapsed_ms = (
        (time.perf_counter() - request_start_perf) * 1000.0
        if request_start_perf is not None
        else 0.0
    )
    msg_id = message_id or f"msg_{uuid.uuid4().hex[:24]}"
    content_blocks: list[dict[str, Any]] = []

    reasoning = getattr(item, "reasoning", None)
    if reasoning:
        sig = getattr(item, "thinking_signature", None)
        tblock: dict[str, Any] = {"type": "thinking", "thinking": str(reasoning)}
        if isinstance(sig, str) and sig:
            tblock["signature"] = sig
        content_blocks.append(tblock)

    raw_text = getattr(item, "text", None) or ""
    matched_stop: str | None = None
    if raw_text:
        trimmed_text, matched_stop = _apply_stop_sequences(str(raw_text), stop_sequences)
    else:
        trimmed_text = ""

    raw_tool_calls = getattr(item, "tool_calls", None)
    has_tool_calls = isinstance(raw_tool_calls, list) and len(raw_tool_calls) > 0

    if trimmed_text or (not has_tool_calls and not content_blocks):
        content_blocks.append({"type": "text", "text": trimmed_text})

    if has_tool_calls and matched_stop is None:
        for tc in raw_tool_calls:
            fn = tc.get("function") if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping) else tc
            if not isinstance(fn, Mapping):
                continue
            tc_name = str(fn.get("name") or "")
            parsed_input, _ = _parse_tool_arguments(fn.get("arguments"))
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": _normalize_tool_use_id(tc.get("id") if isinstance(tc, Mapping) else None),
                    "name": tc_name,
                    "input": parsed_input,
                }
            )

    has_emitted_tool_use = any(b["type"] == "tool_use" for b in content_blocks)
    stop_reason, stop_seq = map_stop_reason(
        getattr(item, "finish_reason", "stop"),
        has_tool_use=has_emitted_tool_use,
        matched_stop_sequence=matched_stop,
    )

    prompt_tokens = int(getattr(item, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(item, "completion_tokens", 0) or 0)
    perf = _extract_cache_and_perf_metrics(item, stats)
    eff_ttft_ms = perf["item_ttft_ms"] if perf["item_ttft_ms"] is not None else elapsed_ms

    telemetry = compute_wait_saved_telemetry(
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=perf["cache_read"],
        cache_creation_input_tokens=perf["cache_create"],
        ttft_ms=eff_ttft_ms,
        total_ms=elapsed_ms,
        measured_prefill_tok_s=perf["prefill_tok_s"],
        prefill_ms=perf["prefill_ms"],
        tracker=tracker,
        prefix_hash=prefix_hash,
        cache_breakpoints=cache_breakpoints,
    )

    payload: dict[str, Any] = {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_seq,
        "usage": {
            "input_tokens": int(telemetry["uncached_input_tokens"]),
            "cache_creation_input_tokens": int(telemetry["cache_creation_input_tokens"]),
            "cache_read_input_tokens": int(telemetry["cache_read_input_tokens"]),
            "output_tokens": int(telemetry["output_tokens"]),
        },
    }
    if include_telemetry_field:
        payload["fast_silicon"] = telemetry
    return payload, telemetry


def _extract_stream_chunk_fields(raw_chunk: Any) -> dict[str, Any]:
    """Normalize heterogeneous stream chunk objects/dicts emitted by fast-silicon engines."""
    delta_text: str | None = None
    reasoning_text: str | None = None
    tool_calls_chunk: list[Mapping[str, Any]] | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    cache_read: int | None = None
    cache_create: int | None = None
    prefill_tok_s: float | None = None
    prefill_ms: float | None = None

    if isinstance(raw_chunk, str):
        delta_text = raw_chunk
    elif isinstance(raw_chunk, Mapping):
        raw_delta = raw_chunk.get("delta")
        if isinstance(raw_delta, Mapping):
            if raw_delta.get("content") is not None:
                delta_text = str(raw_delta["content"])
            if raw_delta.get("reasoning") is not None:
                reasoning_text = str(raw_delta["reasoning"])
            if isinstance(raw_delta.get("tool_calls"), list):
                tool_calls_chunk = raw_delta["tool_calls"]
        elif isinstance(raw_delta, str):
            delta_text = raw_delta
        else:
            for k_txt in ("content", "text", "token"):
                if raw_chunk.get(k_txt) is not None:
                    delta_text = str(raw_chunk[k_txt])
                    break
        if reasoning_text is None and raw_chunk.get("reasoning") is not None:
            reasoning_text = str(raw_chunk["reasoning"])
        if tool_calls_chunk is None and isinstance(raw_chunk.get("tool_calls"), list):
            tool_calls_chunk = raw_chunk["tool_calls"]
        if raw_chunk.get("prompt_tokens") is not None:
            prompt_tokens = int(raw_chunk["prompt_tokens"])
        if raw_chunk.get("completion_tokens") is not None:
            completion_tokens = int(raw_chunk["completion_tokens"])
        if raw_chunk.get("finish_reason") is not None:
            finish_reason = str(raw_chunk["finish_reason"])
        for k_cr in ("cache_read_input_tokens", "cached_tokens", "prefix_reused_tokens", "reused_tokens"):
            if raw_chunk.get(k_cr) is not None:
                cache_read = int(raw_chunk[k_cr])
                break
        for k_cc in ("cache_creation_input_tokens", "prefix_written_tokens", "cache_creation_tokens"):
            if raw_chunk.get(k_cc) is not None:
                cache_create = int(raw_chunk[k_cc])
                break
        for k_pt in ("prefill_tok_s", "prompt_tps"):
            if raw_chunk.get(k_pt) is not None:
                prefill_tok_s = float(raw_chunk[k_pt])
                break
        if raw_chunk.get("prefill_ms") is not None:
            prefill_ms = float(raw_chunk["prefill_ms"])
    else:
        for attr_txt in ("delta", "content", "text", "token"):
            val_txt = getattr(raw_chunk, attr_txt, None)
            if val_txt is not None:
                delta_text = str(val_txt)
                break
        val_reas = getattr(raw_chunk, "reasoning", None)
        if val_reas is not None:
            reasoning_text = str(val_reas)
        val_tcs = getattr(raw_chunk, "tool_calls", None)
        if isinstance(val_tcs, list):
            tool_calls_chunk = val_tcs
        if getattr(raw_chunk, "prompt_tokens", None) is not None:
            prompt_tokens = int(raw_chunk.prompt_tokens)
        if getattr(raw_chunk, "completion_tokens", None) is not None:
            completion_tokens = int(raw_chunk.completion_tokens)
        if getattr(raw_chunk, "finish_reason", None) is not None:
            finish_reason = str(raw_chunk.finish_reason)
        for attr_cr in ("cache_read_input_tokens", "cached_tokens", "prefix_reused_tokens"):
            v = getattr(raw_chunk, attr_cr, None)
            if v is not None:
                cache_read = int(v)
                break
        for attr_cc in ("cache_creation_input_tokens", "prefix_written_tokens"):
            v = getattr(raw_chunk, attr_cc, None)
            if v is not None:
                cache_create = int(v)
                break
        for attr_pt in ("prefill_tok_s", "prompt_tps"):
            v = getattr(raw_chunk, attr_pt, None)
            if v is not None:
                prefill_tok_s = float(v)
                break
        if getattr(raw_chunk, "prefill_ms", None) is not None:
            prefill_ms = float(raw_chunk.prefill_ms)

    return {
        "text": delta_text,
        "reasoning": reasoning_text,
        "tool_calls": tool_calls_chunk,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "cache_read": cache_read,
        "cache_create": cache_create,
        "prefill_tok_s": prefill_tok_s,
        "prefill_ms": prefill_ms,
    }


def iter_anthropic_sse_events(
    req_model: str,
    item_or_stream: Any,
    *,
    stats: Mapping[str, Any] | None = None,
    stop_sequences: Sequence[str] = (),
    request_start_perf: float | None = None,
    tracker: PrefillRateTracker | None = None,
    prefix_hash: str | None = None,
    cache_breakpoints: int = 0,
    telemetry_out: dict[str, Any] | None = None,
    include_telemetry_field: bool = True,
    message_id: str | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield official Anthropic SSE `(event_name, data_dict)` pairs incrementally.

    Peeks the first token/chunk BEFORE yielding `message_start` so:
    1. Prefill errors raise before HTTP 200 SSE commit (returning clean 400/500 JSON).
    2. `ttft_ms`, `cache_read_input_tokens`, and `estimated_prefill_saved_ms` are populated
       in `telemetry_out` in time to be written into HTTP 200 response headers!
    """
    t0 = request_start_perf if request_start_perf is not None else time.perf_counter()
    msg_id = message_id or f"msg_{uuid.uuid4().hex[:24]}"
    is_completed_item = hasattr(item_or_stream, "text") and not isinstance(item_or_stream, Iterator)

    if is_completed_item:
        msg, telemetry = build_anthropic_message(
            req_model,
            item_or_stream,
            stats=stats,
            stop_sequences=stop_sequences,
            request_start_perf=t0,
            tracker=tracker,
            prefix_hash=prefix_hash,
            cache_breakpoints=cache_breakpoints,
            include_telemetry_field=False,
            message_id=msg_id,
        )
        if telemetry_out is not None:
            telemetry_out.update(telemetry)

        yield (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": msg["usage"]["input_tokens"],
                        "cache_creation_input_tokens": msg["usage"]["cache_creation_input_tokens"],
                        "cache_read_input_tokens": msg["usage"]["cache_read_input_tokens"],
                        "output_tokens": 0,
                    },
                },
            },
        )

        for idx, blk in enumerate(msg["content"]):
            btype = blk["type"]
            if btype == "thinking":
                yield (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
                if blk.get("thinking"):
                    yield (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": blk["thinking"]},
                        },
                    )
                if blk.get("signature"):
                    yield (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "signature_delta", "signature": blk["signature"]},
                        },
                    )
                yield ("content_block_stop", {"type": "content_block_stop", "index": idx})
            elif btype == "text":
                yield (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
                if blk.get("text"):
                    yield (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": blk["text"]},
                        },
                    )
                yield ("content_block_stop", {"type": "content_block_stop", "index": idx})
            elif btype == "tool_use":
                yield (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": blk["id"],
                            "name": blk["name"],
                            "input": {},
                        },
                    },
                )
                args_json = json.dumps(blk.get("input", {}), ensure_ascii=False, separators=(",", ":"))
                yield (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_json},
                    },
                )
                yield ("content_block_stop", {"type": "content_block_stop", "index": idx})

        delta_ev: dict[str, Any] = {
            "type": "message_delta",
            "delta": {
                "stop_reason": msg["stop_reason"],
                "stop_sequence": msg["stop_sequence"],
            },
            "usage": {"output_tokens": msg["usage"]["output_tokens"]},
        }
        if include_telemetry_field:
            delta_ev["fast_silicon"] = telemetry
        yield ("message_delta", delta_ev)
        yield ("message_stop", {"type": "message_stop"})
        return

    # Incremental streaming path
    it_stream = iter(item_or_stream)
    st = stats or {}
    prompt_tokens = int(st.get("prompt_tokens", 0) or 0)
    explicit_comp_tokens: int | None = None
    streamed_chunks = 0
    finish_reason = "stop"
    cache_read = int(
        st.get("cache_read_input_tokens")
        or st.get("cached_tokens")
        or st.get("prefix_reused_tokens")
        or 0
    )
    cache_create = int(
        st.get("cache_creation_input_tokens")
        or st.get("prefix_written_tokens")
        or 0
    )
    prefill_tok_s: float | None = (
        float(st["prefill_tok_s"]) if st.get("prefill_tok_s") is not None else None
    )
    prefill_ms: float | None = float(st["prefill_ms"]) if st.get("prefill_ms") is not None else None

    try:
        # Peek first chunk BEFORE yielding `message_start` so TTFT & prefill errors resolve early.
        first_chunks: tuple[Any, ...]
        try:
            first_raw = next(it_stream)
            first_chunks = (first_raw,)
            first_fields = _extract_stream_chunk_fields(first_raw)
        except StopIteration:
            first_chunks = ()
            first_fields = {}

        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if first_fields.get("prompt_tokens") is not None:
            prompt_tokens = int(first_fields["prompt_tokens"])
        if first_fields.get("cache_read") is not None:
            cache_read = int(first_fields["cache_read"])
        if first_fields.get("cache_create") is not None:
            cache_create = int(first_fields["cache_create"])
        if first_fields.get("prefill_tok_s") is not None:
            prefill_tok_s = float(first_fields["prefill_tok_s"])
        if first_fields.get("prefill_ms") is not None:
            prefill_ms = float(first_fields["prefill_ms"])

        initial_telemetry = compute_wait_saved_telemetry(
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_create,
            ttft_ms=ttft_ms,
            measured_prefill_tok_s=prefill_tok_s,
            prefill_ms=prefill_ms,
            tracker=tracker,
            prefix_hash=prefix_hash,
            cache_breakpoints=cache_breakpoints,
        )
        if telemetry_out is not None:
            telemetry_out.update(initial_telemetry)

        yield (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": int(initial_telemetry["uncached_input_tokens"]),
                        "cache_creation_input_tokens": int(initial_telemetry["cache_creation_input_tokens"]),
                        "cache_read_input_tokens": int(initial_telemetry["cache_read_input_tokens"]),
                        "output_tokens": 0,
                    },
                },
            },
        )

        # Incremental block state machine
        active_kind: Literal["thinking", "text", "tool_use"] | None = None
        active_block_index: int = -1
        next_block_index: int = 0
        active_tool_stream_idx: int | None = None
        emitted_tool_use = False
        matched_stop_seq: str | None = None

        # Holdback buffer for incremental stop_sequences detection on text blocks
        max_stop_len = max((len(s) for s in stop_sequences), default=0)
        text_pending_buf = ""

        def _close_active_block() -> Iterator[tuple[str, dict[str, Any]]]:
            nonlocal active_kind, active_tool_stream_idx, text_pending_buf
            if active_kind is None:
                return
            if active_kind == "text" and text_pending_buf:
                rem = text_pending_buf
                text_pending_buf = ""
                yield (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": active_block_index,
                        "delta": {"type": "text_delta", "text": rem},
                    },
                )
            yield (
                "content_block_stop",
                {"type": "content_block_stop", "index": active_block_index},
            )
            active_kind = None
            active_tool_stream_idx = None

        def _iter_all() -> Iterator[Any]:
            yield from first_chunks
            yield from it_stream

        for raw_chunk in _iter_all():
            fields = _extract_stream_chunk_fields(raw_chunk)
            if fields["prompt_tokens"] is not None:
                prompt_tokens = int(fields["prompt_tokens"])
            if fields["completion_tokens"] is not None:
                explicit_comp_tokens = int(fields["completion_tokens"])
            if fields["finish_reason"] is not None:
                finish_reason = str(fields["finish_reason"])
            if fields["cache_read"] is not None:
                cache_read = int(fields["cache_read"])
            if fields["cache_create"] is not None:
                cache_create = int(fields["cache_create"])
            if fields["prefill_tok_s"] is not None:
                prefill_tok_s = float(fields["prefill_tok_s"])
            if fields["prefill_ms"] is not None:
                prefill_ms = float(fields["prefill_ms"])

            # 1. Thinking delta
            reas = fields["reasoning"]
            if reas:
                streamed_chunks += 1
                if active_kind != "thinking":
                    yield from _close_active_block()
                    active_block_index = next_block_index
                    next_block_index += 1
                    active_kind = "thinking"
                    yield (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": active_block_index,
                            "content_block": {"type": "thinking", "thinking": ""},
                        },
                    )
                yield (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": active_block_index,
                        "delta": {"type": "thinking_delta", "thinking": reas},
                    },
                )

            # 2. Text delta (with incremental stop_sequences detection)
            txt = fields["text"]
            if txt:
                streamed_chunks += 1
                if active_kind != "text":
                    yield from _close_active_block()
                    active_block_index = next_block_index
                    next_block_index += 1
                    active_kind = "text"
                    yield (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": active_block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                if max_stop_len > 0:
                    text_pending_buf += txt
                    trimmed, found = _apply_stop_sequences(text_pending_buf, stop_sequences)
                    if found is not None:
                        matched_stop_seq = found
                        text_pending_buf = ""
                        if trimmed:
                            yield (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_index,
                                    "delta": {"type": "text_delta", "text": trimmed},
                                },
                            )
                        break
                    # Emit prefix guaranteed not to overlap a future stop sequence
                    holdback = max_stop_len - 1
                    if len(text_pending_buf) > holdback:
                        safe_out = text_pending_buf[: len(text_pending_buf) - holdback]
                        text_pending_buf = text_pending_buf[len(text_pending_buf) - holdback :]
                        yield (
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": active_block_index,
                                "delta": {"type": "text_delta", "text": safe_out},
                            },
                        )
                else:
                    yield (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": active_block_index,
                            "delta": {"type": "text_delta", "text": txt},
                        },
                    )

            # 3. Tool calls (supports both full tool-call objects and incremental argument fragments)
            tcs = fields["tool_calls"]
            if tcs:
                for offset, raw_tc in enumerate(tcs):
                    if not isinstance(raw_tc, Mapping):
                        continue
                    streamed_chunks += 1
                    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), Mapping) else raw_tc
                    tc_idx_raw = raw_tc.get("index")
                    tc_idx = int(tc_idx_raw) if isinstance(tc_idx_raw, int) else offset
                    raw_tc_id = raw_tc.get("id")
                    raw_tc_name = fn.get("name") if isinstance(fn, Mapping) else None
                    raw_tc_args = fn.get("arguments") if isinstance(fn, Mapping) else None

                    continuing_same = (
                        active_kind == "tool_use"
                        and active_tool_stream_idx is not None
                        and tc_idx_raw is not None
                        and tc_idx == active_tool_stream_idx
                        and not raw_tc_id
                        and not raw_tc_name
                    )

                    if not continuing_same:
                        yield from _close_active_block()
                        active_block_index = next_block_index
                        next_block_index += 1
                        active_kind = "tool_use"
                        active_tool_stream_idx = tc_idx
                        emitted_tool_use = True
                        yield (
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": active_block_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": _normalize_tool_use_id(raw_tc_id),
                                    "name": str(raw_tc_name or ""),
                                    "input": {},
                                },
                            },
                        )
                        if isinstance(raw_tc_args, str):
                            partial = raw_tc_args
                        elif isinstance(raw_tc_args, Mapping):
                            partial = json.dumps(raw_tc_args, ensure_ascii=False, separators=(",", ":"))
                        else:
                            partial = ""
                        if partial:
                            yield (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_index,
                                    "delta": {"type": "input_json_delta", "partial_json": partial},
                                },
                            )
                    else:
                        if isinstance(raw_tc_args, str) and raw_tc_args:
                            yield (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_index,
                                    "delta": {"type": "input_json_delta", "partial_json": raw_tc_args},
                                },
                            )

        # Close final active block (flushes remaining stop-sequence holdback buffer if not stopped)
        yield from _close_active_block()
    finally:
        close_fn = getattr(it_stream, "close", None)
        if callable(close_fn):
            close_fn()

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    eff_out_tokens = explicit_comp_tokens if explicit_comp_tokens is not None else streamed_chunks
    stop_reason, stop_seq = map_stop_reason(
        finish_reason,
        has_tool_use=emitted_tool_use,
        matched_stop_sequence=matched_stop_seq,
    )
    final_telemetry = compute_wait_saved_telemetry(
        prompt_tokens=prompt_tokens,
        output_tokens=eff_out_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_create,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        measured_prefill_tok_s=prefill_tok_s,
        prefill_ms=prefill_ms,
        tracker=tracker,
        prefix_hash=prefix_hash,
        cache_breakpoints=cache_breakpoints,
    )
    if telemetry_out is not None:
        telemetry_out.update(final_telemetry)

    msg_delta: dict[str, Any] = {
        "type": "message_delta",
        "delta": {
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
        },
        "usage": {"output_tokens": int(eff_out_tokens)},
    }
    if include_telemetry_field:
        msg_delta["fast_silicon"] = final_telemetry
    yield ("message_delta", msg_delta)
    yield ("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# Engine Dispatch & `/v1/messages/count_tokens`
# ---------------------------------------------------------------------------


@dataclass
class AnthropicDispatchResult:
    """Result returned by `dispatch_anthropic_messages` / `dispatch_anthropic_count_tokens`."""

    status: int
    payload: dict[str, Any] | None = None
    sse_events: Iterator[tuple[str, dict[str, Any]]] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    dynamic_headers_fn: Callable[[], dict[str, str]] | None = None
    is_sse: bool = False


def _fn_accepts_kwarg_safe(fn: Any, kwarg: str) -> bool:
    if fn is None or not callable(fn):
        return False
    try:
        return bool(accepts_kwarg(fn, kwarg))
    except Exception:
        try:
            sig = inspect.signature(fn)
            for p in sig.parameters.values():
                if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg:
                    return True
            return False
        except (TypeError, ValueError):
            return False


def _inject_tools_into_system(messages: list[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback for engines whose `generate_batch` does not accept a `tools` kwarg."""
    tool_json = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    block = f"# Tools\n<tools>\n{tool_json}\n</tools>"
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        cur = str(msgs[0].get("content") or "")
        msgs[0]["content"] = f"{cur}\n\n{block}" if cur else block
    else:
        msgs.insert(0, {"role": "system", "content": block})
    return msgs


def _estimate_canonical_token_count(
    engine_or_adapter: Any,
    translated: TranslatedAnthropicRequest,
) -> int:
    """Count prompt tokens using engine's native encoder/tokenizer or deterministic UTF-8 fallback."""
    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)

    # 1. Explicit `count_tokens` hook on engine/adapter
    for obj in (engine_or_adapter, engine):
        cnt_fn = getattr(obj, "count_tokens", None)
        if callable(cnt_fn):
            kw: dict[str, Any] = {}
            if translated.tools and _fn_accepts_kwarg_safe(cnt_fn, "tools"):
                kw["tools"] = translated.tools
            if _fn_accepts_kwarg_safe(cnt_fn, "enable_thinking"):
                kw["enable_thinking"] = translated.enable_thinking
            return max(0, int(cnt_fn(translated.messages, **kw)))

    # 2. Native chat_encoder (e.g., Qwen4ChatEncoder)
    chat_enc = getattr(engine, "chat_encoder", None)
    if chat_enc is not None and callable(getattr(chat_enc, "render_tokens", None)):
        ids = chat_enc.render_tokens(
            translated.messages,
            tools=translated.tools,
            add_generation_prompt=True,
            enable_thinking=translated.enable_thinking,
        )
        return len(ids)

    # 3. Engine tokenizer
    tok = getattr(engine, "tokenizer", None)
    if tok is not None:
        if callable(getattr(tok, "apply_chat_template", None)):
            try:
                templated = tok.apply_chat_template(
                    translated.messages,
                    tools=translated.tools,
                    add_generation_prompt=True,
                    tokenize=True,
                )
                if isinstance(templated, list):
                    return len(templated)
            except Exception:
                pass
        rendered = _canonical_prompt_text_for_counting(translated)
        if callable(getattr(tok, "encode", None)):
            try:
                ids = tok.encode(rendered)
                if isinstance(ids, list):
                    return len(ids)
            except Exception:
                pass
        if callable(getattr(tok, "tokenize_segment", None)):
            try:
                ids = tok.tokenize_segment(rendered, allow_special=False)
                if isinstance(ids, list):
                    return len(ids)
            except Exception:
                pass

    # 4. Deterministic UTF-8 byte heuristic fallback (zero variance under canonicalization)
    rendered = _canonical_prompt_text_for_counting(translated)
    return max(1, (len(rendered.encode("utf-8")) + 3) // 4)


def _canonical_prompt_text_for_counting(translated: TranslatedAnthropicRequest) -> str:
    payload = {
        "messages": canonicalize_json_value(translated.messages, sort_schema_sets=False),
        "tools": translated.tools or [],
        "enable_thinking": translated.enable_thinking,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def dispatch_anthropic_count_tokens(
    engine_or_adapter: Any,
    req: Mapping[str, Any],
    *,
    model_name: str | None = None,
    canonicalize_tool_order: bool = True,
    anthropic_version: str = ANTHROPIC_DEFAULT_VERSION,
) -> AnthropicDispatchResult:
    """Handle `POST /v1/messages/count_tokens`."""
    eff_default = model_name or getattr(engine_or_adapter, "model_name", "fast-silicon")
    try:
        translated = translate_anthropic_request(
            req,
            default_model=eff_default,
            require_max_tokens=False,
            canonicalize_tool_order=canonicalize_tool_order,
        )
    except AnthropicAPIError as exc:
        return AnthropicDispatchResult(
            status=exc.status,
            payload=exc.to_payload(),
            headers={"anthropic-version": anthropic_version},
        )
    except ValueError as exc:
        return AnthropicDispatchResult(
            status=400,
            payload=build_anthropic_error(str(exc), error_type="invalid_request_error"),
            headers={"anthropic-version": anthropic_version},
        )

    n_tokens = _estimate_canonical_token_count(engine_or_adapter, translated)
    return AnthropicDispatchResult(
        status=200,
        payload={"input_tokens": int(n_tokens)},
        headers={
            "anthropic-version": anthropic_version,
            "request-id": f"req_{uuid.uuid4().hex[:24]}",
            "X-FastSilicon-Prefix-Hash": translated.canonical_prefix_hash,
        },
    )


def _collect_engine_prefix_trees(engine_or_adapter: Any) -> list[Any]:
    """Return distinct `PrefixTree`-like objects on `engine_or_adapter` exposing `pin_tokens`."""
    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    found: list[Any] = []
    seen_ids: set[int] = set()

    def _add(cand: Any) -> None:
        if cand is None or not callable(getattr(cand, "pin_tokens", None)):
            return
        cid = id(cand)
        if cid not in seen_ids:
            seen_ids.add(cid)
            found.append(cand)

    _add(getattr(engine, "prefix_tree", None))
    if engine_or_adapter is not engine:
        _add(getattr(engine_or_adapter, "prefix_tree", None))
    rolling_cache = getattr(engine, "_rolling_cache", None)
    if isinstance(rolling_cache, Mapping):
        for rolling_obj in list(rolling_cache.values()):
            _add(getattr(rolling_obj, "prefix_tree", None))
    return found


def _common_token_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def _encode_engine_prompt_ids(
    engine: Any,
    messages: list[dict[str, Any]],
    kw: Mapping[str, Any],
) -> list[int] | None:
    """Resolve exact prompt token IDs matching `engine.generate_batch([messages], **kw)` (best-effort)."""
    # 1. Native `engine.encode_prompts([messages], ...)` (e.g., FastGemma4Engine, FastGptOssEngine)
    encode_prompts_fn = getattr(engine, "encode_prompts", None)
    if callable(encode_prompts_fn):
        try:
            enc_kw: dict[str, Any] = {}
            if _fn_accepts_kwarg_safe(encode_prompts_fn, "system_prompt"):
                enc_kw["system_prompt"] = kw.get("system_prompt")
            if _fn_accepts_kwarg_safe(encode_prompts_fn, "use_chat_template"):
                enc_kw["use_chat_template"] = bool(kw.get("use_chat_template", True))
            if _fn_accepts_kwarg_safe(encode_prompts_fn, "enable_thinking"):
                enc_kw["enable_thinking"] = bool(kw.get("enable_thinking", False))
            if kw.get("tools") is not None and _fn_accepts_kwarg_safe(encode_prompts_fn, "tools"):
                enc_kw["tools"] = kw.get("tools")
            batch_ids = encode_prompts_fn([messages], **enc_kw)
            if isinstance(batch_ids, Sequence) and batch_ids and isinstance(batch_ids[0], Sequence):
                return [int(t) for t in batch_ids[0]]
        except Exception:
            pass

    # 2. Native `engine.chat_encoder.render_tokens(...)` (e.g., FastQwen4Engine)
    chat_enc = getattr(engine, "chat_encoder", None)
    render_fn = getattr(chat_enc, "render_tokens", None) if chat_enc is not None else None
    if callable(render_fn):
        try:
            rc_kw: dict[str, Any] = {}
            if _fn_accepts_kwarg_safe(render_fn, "tools"):
                rc_kw["tools"] = kw.get("tools")
            if _fn_accepts_kwarg_safe(render_fn, "add_generation_prompt"):
                rc_kw["add_generation_prompt"] = True
            if _fn_accepts_kwarg_safe(render_fn, "enable_thinking"):
                rc_kw["enable_thinking"] = kw.get("enable_thinking")
            if kw.get("reasoning_effort") is not None and _fn_accepts_kwarg_safe(render_fn, "reasoning_effort"):
                rc_kw["reasoning_effort"] = kw.get("reasoning_effort")
            if kw.get("preserve_thinking") is not None and _fn_accepts_kwarg_safe(render_fn, "preserve_thinking"):
                rc_kw["preserve_thinking"] = kw.get("preserve_thinking")
            ids = render_fn(messages, **rc_kw)
            if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)):
                return [int(t) for t in ids]
        except Exception:
            pass

    # 3. `engine.tokenizer` fallbacks (FastQwen3Engine `encode_chat`, HF `apply_chat_template`, Gemma `format_chat`)
    tok = getattr(engine, "tokenizer", None)
    if tok is None:
        return None

    encode_chat_fn = getattr(tok, "encode_chat", None)
    if callable(encode_chat_fn):
        try:
            ec_kw: dict[str, Any] = {}
            if _fn_accepts_kwarg_safe(encode_chat_fn, "system_prompt"):
                ec_kw["system_prompt"] = kw.get("system_prompt")
            if _fn_accepts_kwarg_safe(encode_chat_fn, "enable_thinking"):
                ec_kw["enable_thinking"] = bool(kw.get("enable_thinking", False))
            ids = encode_chat_fn(messages, **ec_kw)
            if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)):
                return [int(t) for t in ids]
        except Exception:
            pass

    apply_fn = getattr(tok, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            ap_kw: dict[str, Any] = {"tokenize": True}
            if _fn_accepts_kwarg_safe(apply_fn, "add_generation_prompt"):
                ap_kw["add_generation_prompt"] = True
            if kw.get("tools") is not None and _fn_accepts_kwarg_safe(apply_fn, "tools"):
                ap_kw["tools"] = kw.get("tools")
            if _fn_accepts_kwarg_safe(apply_fn, "enable_thinking"):
                ap_kw["enable_thinking"] = bool(kw.get("enable_thinking", False))
            ids = apply_fn(messages, **ap_kw)
            if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)):
                return [int(t) for t in ids]
        except Exception:
            pass

    format_chat_fn = getattr(tok, "format_chat", None)
    encode_fn = getattr(tok, "encode", None)
    if callable(format_chat_fn) and callable(encode_fn):
        try:
            fc_kw: dict[str, Any] = {}
            if _fn_accepts_kwarg_safe(format_chat_fn, "add_generation_prompt"):
                fc_kw["add_generation_prompt"] = True
            if _fn_accepts_kwarg_safe(format_chat_fn, "enable_thinking"):
                fc_kw["enable_thinking"] = bool(kw.get("enable_thinking", False))
            rendered = format_chat_fn(messages, **fc_kw)
            if isinstance(rendered, str):
                e_kw = {"add_special_tokens": False} if _fn_accepts_kwarg_safe(encode_fn, "add_special_tokens") else {}
                ids = encode_fn(rendered, **e_kw)
                if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)):
                    return [int(t) for t in ids]
        except Exception:
            pass

    if callable(encode_fn):
        try:
            rendered = json.dumps(
                {"messages": messages, "tools": kw.get("tools") or []},
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            ids = encode_fn(rendered)
            if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)):
                return [int(t) for t in ids]
        except Exception:
            pass
    return None


def _extract_anthropic_session_id(
    translated: TranslatedAnthropicRequest,
    kw: Mapping[str, Any],
) -> str | None:
    """Resolve optional session identifier from kwargs or Anthropic `metadata.{session_id,user_id}`."""
    raw = kw.get("session_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    meta = translated.metadata
    if isinstance(meta, Mapping):
        for key in ("session_id", "user_id"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _pre_pin_disk_sessions(
    engine_or_adapter: Any,
    msgs_for_engine: list[dict[str, Any]],
    kw: Mapping[str, Any],
    translated: TranslatedAnthropicRequest,
) -> list[int] | None:
    """Best-effort pre-generation L2 `disk_store.pin_session` hint for 1st-turn disk persistence."""
    if not translated.cache_breakpoints:
        return None
    trees = _collect_engine_prefix_trees(engine_or_adapter)
    if not trees:
        return None
    disk_trees = [
        pt
        for pt in trees
        if callable(getattr(pt, "pin_session", None))
        and (
            getattr(pt, "disk_store", None) is not None
            or (
                getattr(pt, "_is_subprocess_proxy", False)
                and getattr(pt, "has_disk_store_hint", None) is not False
            )
        )
    ]
    if not disk_trees:
        return None
    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    prompt_ids = _encode_engine_prompt_ids(engine, msgs_for_engine, kw)
    if not prompt_ids:
        return None
    for pt in disk_trees:
        if getattr(pt, "disk_store", None) is None:
            continue
        try:
            pt.pin_session(prompt_ids, pinned=True)
        except Exception:
            pass
    return prompt_ids


def _auto_pin_cache_breakpoints(
    engine_or_adapter: Any,
    msgs_for_engine: list[dict[str, Any]],
    kw: Mapping[str, Any],
    translated: TranslatedAnthropicRequest,
    *,
    precomputed_prompt_ids: list[int] | None = None,
) -> int:
    """Best-effort pin cached `PrefixTree` breakpoint chunks for `translated.cache_breakpoints`."""
    if not translated.cache_breakpoints:
        return 0
    trees = _collect_engine_prefix_trees(engine_or_adapter)
    if not trees:
        return 0

    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    prompt_ids = (
        precomputed_prompt_ids
        if precomputed_prompt_ids is not None
        else _encode_engine_prompt_ids(engine, msgs_for_engine, kw)
    )
    if not prompt_ids:
        return 0

    prefix_shift = len(msgs_for_engine) - len(translated.messages)
    n_raw_msgs = len(translated.message_end_offsets)
    sub_lcp_cache: dict[int, int] = {}
    session_id = _extract_anthropic_session_id(translated, kw)

    def _prefix_slice_lcp(slice_end: int) -> int:
        if slice_end <= 0 or slice_end >= len(msgs_for_engine):
            return len(prompt_ids)
        cached = sub_lcp_cache.get(slice_end)
        if cached is not None:
            return cached
        sub_ids = _encode_engine_prompt_ids(engine, msgs_for_engine[:slice_end], kw)
        lcp = _common_token_prefix_len(sub_ids, prompt_ids) if sub_ids else 0
        sub_lcp_cache[slice_end] = lcp
        return lcp

    admitted_count = 0
    for pt in trees:
        ct = int(getattr(pt, "chunk_tokens", 256) or 256)
        pin_fn = pt.pin_tokens
        supports_session = bool(session_id) and _fn_accepts_kwarg_safe(pin_fn, "session_id")
        supports_slot = supports_session and _fn_accepts_kwarg_safe(pin_fn, "pin_slot")
        scope_ranks: dict[str, int] = {}
        for bp in translated.cache_breakpoints:
            rank = scope_ranks.get(bp.scope, 0)
            scope_ranks[bp.scope] = rank + 1
            bp_tokens: int | None = None
            if bp.scope in ("system", "tools"):
                if msgs_for_engine and msgs_for_engine[0].get("role") == "system" and len(msgs_for_engine) > 1:
                    lcp = _prefix_slice_lcp(1)
                    if lcp >= ct:
                        bp_tokens = lcp
            elif bp.scope == "message" and n_raw_msgs > 0 and 0 <= bp.index < n_raw_msgs - 1:
                slice_end = translated.message_end_offsets[bp.index] + prefix_shift
                if 0 < slice_end < len(msgs_for_engine):
                    lcp = _prefix_slice_lcp(slice_end)
                    if lcp >= ct:
                        bp_tokens = lcp

            pin_kw: dict[str, Any] = {
                "breakpoint_tokens": bp_tokens,
                "cache_control": {"type": "ephemeral", "ttl": bp.ttl},
            }
            if supports_session:
                pin_kw["session_id"] = session_id
                if supports_slot:
                    pin_kw["pin_slot"] = f"{bp.scope}:{rank}"

            try:
                outcome = pin_fn(prompt_ids, **pin_kw)
                if getattr(outcome, "admitted", False):
                    admitted_count += 1
            except Exception:
                pass
    return admitted_count


def _wrap_stream_with_auto_pin(
    stream: Iterator[Any],
    on_populated: Callable[[], None],
) -> Iterator[Any]:
    """Yield every chunk from `stream` untouched, invoking `on_populated()` once after first-token prefill."""
    yielded_any = False
    try:
        for chunk in stream:
            yielded_any = True
            yield chunk
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            close_fn()
        if yielded_any:
            try:
                on_populated()
            except Exception:
                pass


def dispatch_anthropic_messages(
    engine_or_adapter: Any,
    req: Mapping[str, Any],
    *,
    model_name: str | None = None,
    lock: threading.Lock | None = None,
    canonicalize_tool_order: bool = True,
    prefill_rate_tracker: PrefillRateTracker | None = None,
    anthropic_version: str = ANTHROPIC_DEFAULT_VERSION,
    include_telemetry_field: bool = True,
) -> AnthropicDispatchResult:
    """Execute an Anthropic `POST /v1/messages` request on any `OpenAIChatAdapter` or raw engine."""
    t0 = time.perf_counter()
    req_id = f"req_{uuid.uuid4().hex[:24]}"
    eff_default = model_name or getattr(engine_or_adapter, "model_name", "fast-silicon")

    try:
        translated = translate_anthropic_request(
            req,
            default_model=eff_default,
            require_max_tokens=True,
            canonicalize_tool_order=canonicalize_tool_order,
        )
    except AnthropicAPIError as exc:
        return AnthropicDispatchResult(
            status=exc.status,
            payload=exc.to_payload(),
            headers={"anthropic-version": anthropic_version, "request-id": req_id},
        )
    except ValueError as exc:
        return AnthropicDispatchResult(
            status=400,
            payload=build_anthropic_error(str(exc), error_type="invalid_request_error"),
            headers={"anthropic-version": anthropic_version, "request-id": req_id},
        )

    openai_req = translated.to_openai_request()
    is_adapter = hasattr(engine_or_adapter, "batcher") and hasattr(engine_or_adapter, "prepare_chat_kwargs")
    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)

    default_ws = getattr(engine_or_adapter, "default_whitespace_flexible", None)
    kw = _gen_kwargs(openai_req, default_whitespace_flexible=default_ws)
    kw["use_chat_template"] = True
    kw.pop("batch_size", None)

    if is_adapter:
        try:
            kw = engine_or_adapter.prepare_chat_kwargs(openai_req, kw)
        except ValueError as exc:
            return AnthropicDispatchResult(
                status=400,
                payload=build_anthropic_error(str(exc), error_type="invalid_request_error"),
                headers={"anthropic-version": anthropic_version, "request-id": req_id},
            )

    # Forward canonical tools cleanly when adapter didn't already attach them.
    msgs_for_engine = list(translated.messages)
    if translated.tools and "tools" not in kw:
        target_fn = (
            getattr(engine, "generate_chat_stream", None)
            if translated.stream and callable(getattr(engine, "generate_chat_stream", None))
            else getattr(engine, "generate_batch", None)
        )
        if _fn_accepts_kwarg_safe(target_fn, "tools"):
            kw["tools"] = translated.tools
        else:
            msgs_for_engine = _inject_tools_into_system(msgs_for_engine, translated.tools)

    # If the engine exposes a `prefix_tree` with a `pin_tokens` or `pin_session` hook and
    # request carries `cache_control` breakpoints, pass hint only if engine explicitly accepts it.
    # (Part B promotes into PrefixTree once fs-maqx merges; zero private coupling here.)
    target_fn = (
        getattr(engine, "generate_chat_stream", None)
        if translated.stream and callable(getattr(engine, "generate_chat_stream", None))
        else getattr(engine, "generate_batch", None)
    )
    if translated.cache_breakpoints:
        if _fn_accepts_kwarg_safe(target_fn, "cache_control_breakpoints"):
            # Only pass if parameter is explicitly declared (not merely **kwargs) to avoid breaking strict mocks
            try:
                sig = inspect.signature(target_fn)
                if "cache_control_breakpoints" in sig.parameters:
                    kw["cache_control_breakpoints"] = [
                        {"scope": b.scope, "index": b.index, "block_index": b.block_index, "ttl": b.ttl}
                        for b in translated.cache_breakpoints
                    ]
            except (TypeError, ValueError):
                pass

    anth_sid = _extract_anthropic_session_id(translated, kw)
    if anth_sid and "session_id" not in kw and target_fn is not None:
        try:
            sig = inspect.signature(target_fn)
            p = sig.parameters.get("session_id")
            if p is not None and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                kw["session_id"] = anth_sid
        except (TypeError, ValueError):
            pass

    eng_lock = lock if lock is not None else get_engine_lock(engine)
    precomputed_prompt_ids = _pre_pin_disk_sessions(engine_or_adapter, msgs_for_engine, kw, translated)

    # Streaming path
    if translated.stream:
        telemetry_box: dict[str, Any] = {}
        stream_fn = getattr(engine_or_adapter, "generate_chat_stream", None)
        if callable(stream_fn):
            raw_stream = stream_fn(msgs_for_engine, **kw)
            if translated.cache_breakpoints:
                raw_stream = _wrap_stream_with_auto_pin(
                    raw_stream,
                    lambda: _auto_pin_cache_breakpoints(
                        engine_or_adapter,
                        msgs_for_engine,
                        kw,
                        translated,
                        precomputed_prompt_ids=precomputed_prompt_ids,
                    ),
                )
            sse_iter = iter_anthropic_sse_events(
                translated.model,
                raw_stream,
                stop_sequences=translated.stop_sequences,
                request_start_perf=t0,
                tracker=prefill_rate_tracker,
                prefix_hash=translated.canonical_prefix_hash,
                cache_breakpoints=len(translated.cache_breakpoints),
                telemetry_out=telemetry_box,
                include_telemetry_field=include_telemetry_field,
            )
            return AnthropicDispatchResult(
                status=200,
                sse_events=sse_iter,
                dynamic_headers_fn=lambda: build_telemetry_headers(
                    telemetry_box,
                    request_id=req_id,
                    anthropic_version=anthropic_version,
                ),
                is_sse=True,
            )

        if not is_adapter and callable(getattr(engine, "generate_chat_stream", None)):
            def _locked_stream() -> Iterator[Any]:
                yielded_any = False
                with eng_lock:
                    try:
                        for chunk in engine.generate_chat_stream(msgs_for_engine, **kw):
                            yielded_any = True
                            yield chunk
                    finally:
                        clear_mlx_arena(256)
                if yielded_any and translated.cache_breakpoints:
                    _auto_pin_cache_breakpoints(
                        engine_or_adapter,
                        msgs_for_engine,
                        kw,
                        translated,
                        precomputed_prompt_ids=precomputed_prompt_ids,
                    )

            sse_iter = iter_anthropic_sse_events(
                translated.model,
                _locked_stream(),
                stop_sequences=translated.stop_sequences,
                request_start_perf=t0,
                tracker=prefill_rate_tracker,
                prefix_hash=translated.canonical_prefix_hash,
                cache_breakpoints=len(translated.cache_breakpoints),
                telemetry_out=telemetry_box,
                include_telemetry_field=include_telemetry_field,
            )
            return AnthropicDispatchResult(
                status=200,
                sse_events=sse_iter,
                dynamic_headers_fn=lambda: build_telemetry_headers(
                    telemetry_box,
                    request_id=req_id,
                    anthropic_version=anthropic_version,
                ),
                is_sse=True,
            )

        # Fallback: non-streaming engine wrapped into Anthropic SSE
        if is_adapter:
            item, stats = engine_or_adapter.batcher.submit(msgs_for_engine, **kw)
        else:
            with eng_lock:
                res = engine.generate_batch([msgs_for_engine], **kw)
                clear_mlx_arena(256)
            item = res.items[0]
            stats = dict(getattr(res, "stats", {}) or {})

        if translated.cache_breakpoints:
            _auto_pin_cache_breakpoints(
                engine_or_adapter,
                msgs_for_engine,
                kw,
                translated,
                precomputed_prompt_ids=precomputed_prompt_ids,
            )

        sse_iter = iter_anthropic_sse_events(
            translated.model,
            item,
            stats=stats,
            stop_sequences=translated.stop_sequences,
            request_start_perf=t0,
            tracker=prefill_rate_tracker,
            prefix_hash=translated.canonical_prefix_hash,
            cache_breakpoints=len(translated.cache_breakpoints),
            telemetry_out=telemetry_box,
            include_telemetry_field=include_telemetry_field,
        )
        return AnthropicDispatchResult(
            status=200,
            sse_events=sse_iter,
            dynamic_headers_fn=lambda: build_telemetry_headers(
                telemetry_box,
                request_id=req_id,
                anthropic_version=anthropic_version,
            ),
            is_sse=True,
        )

    # Non-streaming path
    if is_adapter:
        item, stats = engine_or_adapter.batcher.submit(msgs_for_engine, **kw)
    else:
        with eng_lock:
            res = engine.generate_batch([msgs_for_engine], **kw)
            clear_mlx_arena(256)
        item = res.items[0]
        stats = dict(getattr(res, "stats", {}) or {})

    if translated.cache_breakpoints:
        _auto_pin_cache_breakpoints(
            engine_or_adapter,
            msgs_for_engine,
            kw,
            translated,
            precomputed_prompt_ids=precomputed_prompt_ids,
        )

    payload, telemetry = build_anthropic_message(
        translated.model,
        item,
        stats=stats,
        stop_sequences=translated.stop_sequences,
        request_start_perf=t0,
        tracker=prefill_rate_tracker,
        prefix_hash=translated.canonical_prefix_hash,
        cache_breakpoints=len(translated.cache_breakpoints),
        include_telemetry_field=include_telemetry_field,
    )
    headers = build_telemetry_headers(
        telemetry,
        request_id=req_id,
        anthropic_version=anthropic_version,
    )
    return AnthropicDispatchResult(
        status=200,
        payload=payload,
        headers=headers,
        is_sse=False,
    )


# ---------------------------------------------------------------------------
# HTTP Wire Helpers & `attach_anthropic_routes(...)`
# ---------------------------------------------------------------------------


def send_anthropic_json(
    handler: JsonHTTPHandler,
    status: int,
    payload: Mapping[str, Any],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    """Write a JSON response with optional Anthropic & wait-saved telemetry headers."""
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(int(status))
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    if extra_headers:
        for k, v in extra_headers.items():
            handler.send_header(str(k), str(v))
    handler.end_headers()
    handler.wfile.write(raw)


def send_anthropic_sse(
    handler: JsonHTTPHandler,
    events: Iterable[tuple[str, dict[str, Any]]],
    *,
    extra_headers: Mapping[str, str] | None = None,
    dynamic_headers_fn: Callable[[], Mapping[str, str]] | None = None,
) -> None:
    """Stream Anthropic `event: <name>\\ndata: <json>\\n\\n` SSE frames with early error handling."""
    it = iter(events)
    headers_sent = False
    try:
        first_item: tuple[str, dict[str, Any]] | None
        try:
            first_item = next(it)
        except StopIteration:
            first_item = None

        merged_headers: dict[str, str] = {}
        if extra_headers:
            merged_headers.update({str(k): str(v) for k, v in extra_headers.items()})
        if dynamic_headers_fn is not None:
            merged_headers.update({str(k): str(v) for k, v in dynamic_headers_fn().items()})

        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        for k, v in merged_headers.items():
            handler.send_header(k, v)
        handler.end_headers()
        handler.close_connection = True
        headers_sent = True

        def _write_frame(ev_name: str, ev_data: dict[str, Any]) -> None:
            frame = f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n".encode("utf-8")
            handler.wfile.write(frame)
            handler.wfile.flush()

        if first_item is not None:
            _write_frame(first_item[0], first_item[1])
        for ev_name, ev_data in it:
            _write_frame(ev_name, ev_data)
    except (BrokenPipeError, ConnectionResetError):
        if not headers_sent:
            raise
    except Exception as exc:
        if not headers_sent:
            raise
        try:
            err_frame = (
                "event: error\n"
                f"data: {json.dumps(build_anthropic_error(str(exc), error_type='api_error'), ensure_ascii=False)}\n\n"
            ).encode("utf-8")
            handler.wfile.write(err_frame)
            handler.wfile.flush()
        except Exception:
            pass
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def _read_anthropic_json_body(handler: JsonHTTPHandler) -> dict[str, Any] | None:
    """Parse HTTP JSON body, returning official Anthropic error envelopes on 400/413."""
    anth_ver = str(handler.headers.get("anthropic-version") or ANTHROPIC_DEFAULT_VERSION)
    try:
        te = str(handler.headers.get("Transfer-Encoding", "")).lower()
        if "chunked" in te:
            raw_bytes = handler._read_chunked_body()
            if not raw_bytes:
                raise ValueError("Missing request body")
        else:
            raw_len = handler.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header")
            length = int(raw_len)
            if length <= 0:
                raise ValueError("Missing request body")
            limit = int(getattr(handler, "max_body_bytes", DEFAULT_MAX_BODY_BYTES))
            if length > limit:
                handler.close_connection = True
                send_anthropic_json(
                    handler,
                    413,
                    build_anthropic_error(
                        f"Request body ({length} bytes) exceeds limit ({limit} bytes)",
                        error_type="request_too_large",
                    ),
                    extra_headers={"anthropic-version": anth_ver},
                )
                return None
            raw_bytes = handler._read_exact(length)
        req = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(req, dict):
            raise ValueError("JSON body must be an object")
        return req
    except ValueError as exc:
        # Handle _PayloadTooLargeError subclass of ValueError cleanly
        if type(exc).__name__ == "_PayloadTooLargeError":
            handler.close_connection = True
            send_anthropic_json(
                handler,
                413,
                build_anthropic_error(str(exc), error_type="request_too_large"),
                extra_headers={"anthropic-version": anth_ver},
            )
            return None
        send_anthropic_json(
            handler,
            400,
            build_anthropic_error(f"Invalid JSON request: {exc}", error_type="invalid_request_error"),
            extra_headers={"anthropic-version": anth_ver},
        )
        return None
    except Exception as exc:
        send_anthropic_json(
            handler,
            400,
            build_anthropic_error(f"Invalid JSON request: {exc}", error_type="invalid_request_error"),
            extra_headers={"anthropic-version": anth_ver},
        )
        return None


def attach_anthropic_routes(
    handler_cls: type[JsonHTTPHandler],
    *,
    adapter: Any | None = None,
    chat_engines: Mapping[str, Any] | None = None,
    default_chat_model: str | None = None,
    model_aliases: Mapping[str, str] | None = None,
    canonicalize_tool_order: bool = True,
    prefill_rate_tracker: PrefillRateTracker | None = None,
    include_telemetry_field: bool = True,
) -> type[JsonHTTPHandler]:
    """Attach Anthropic `/v1/messages` and `/v1/messages/count_tokens` routes onto any
    `fast_shared.server` handler class (`make_chat_handler` or `make_unified_handler`)
    with zero mutation to existing OpenAI routes.
    """
    if adapter is None and chat_engines is None:
        raise ValueError("attach_anthropic_routes requires either `adapter` or `chat_engines`")

    chat_map = dict(chat_engines or {})
    chat_locks = {
        mid: get_engine_lock(getattr(obj, "engine", obj))
        for mid, obj in chat_map.items()
    }
    aliases = dict(model_aliases or {})
    tracker = prefill_rate_tracker if prefill_rate_tracker is not None else PrefillRateTracker()

    class AnthropicAugmentedHandler(handler_cls):  # type: ignore[valid-type, misc]
        def do_POST(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path not in (
                "/v1/messages",
                "/messages",
                "/v1/messages/count_tokens",
                "/messages/count_tokens",
            ):
                if clean_path.startswith("/v1/messages/") or clean_path.startswith("/messages/"):
                    anth_ver = sanitize_anthropic_version(self.headers.get("anthropic-version"))
                    send_anthropic_json(
                        self,
                        404,
                        build_anthropic_error(f"Not found: {clean_path}", error_type="not_found_error"),
                        extra_headers={"anthropic-version": anth_ver},
                    )
                    return
                super().do_POST()
                return

            anth_ver = sanitize_anthropic_version(self.headers.get("anthropic-version"))
            req = _read_anthropic_json_body(self)
            if req is None:
                return

            try:
                if adapter is not None:
                    target_obj = adapter
                    target_model = getattr(adapter, "model_name", None)
                    target_lock = None
                else:
                    req_model = req.get("model")
                    if req_model is not None and not isinstance(req_model, str):
                        send_anthropic_json(
                            self,
                            400,
                            build_anthropic_error("`model` must be a non-empty string", error_type="invalid_request_error"),
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return
                    mid, obj, err = _resolve_route_target(
                        chat_map,
                        default_chat_model,
                        req_model,
                        "chat",
                        aliases=aliases,
                    )
                    if err is not None:
                        err_msg = err[1].get("error", {}).get("message", "Model not found")
                        send_anthropic_json(
                            self,
                            err[0],
                            build_anthropic_error(
                                str(err_msg),
                                error_type=anthropic_error_type_for_status(err[0]),
                            ),
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return
                    assert mid is not None
                    target_obj = obj
                    target_model = mid
                    target_lock = chat_locks[mid]

                if clean_path.endswith("/count_tokens"):
                    res = dispatch_anthropic_count_tokens(
                        target_obj,
                        req,
                        model_name=target_model,
                        canonicalize_tool_order=canonicalize_tool_order,
                        anthropic_version=anth_ver,
                    )
                else:
                    res = dispatch_anthropic_messages(
                        target_obj,
                        req,
                        model_name=target_model,
                        lock=target_lock,
                        canonicalize_tool_order=canonicalize_tool_order,
                        prefill_rate_tracker=tracker,
                        anthropic_version=anth_ver,
                        include_telemetry_field=include_telemetry_field,
                    )

                if res.is_sse and res.status == 200 and res.sse_events is not None:
                    send_anthropic_sse(
                        self,
                        res.sse_events,
                        extra_headers=res.headers,
                        dynamic_headers_fn=res.dynamic_headers_fn,
                    )
                else:
                    send_anthropic_json(
                        self,
                        res.status,
                        res.payload or {},
                        extra_headers=res.headers,
                    )
            except AnthropicAPIError as exc:
                send_anthropic_json(
                    self,
                    exc.status,
                    exc.to_payload(),
                    extra_headers={"anthropic-version": anth_ver},
                )
            except ValueError as exc:
                send_anthropic_json(
                    self,
                    400,
                    build_anthropic_error(str(exc), error_type="invalid_request_error"),
                    extra_headers={"anthropic-version": anth_ver},
                )
            except Exception as exc:
                if getattr(exc, "status_code", None) == 429:
                    retry_after = max(1, int(math.ceil(float(getattr(exc, "retry_after_sec", 2.0)))))
                    send_anthropic_json(
                        self,
                        429,
                        build_anthropic_error(str(exc), error_type="overloaded_error"),
                        extra_headers={
                            "anthropic-version": anth_ver,
                            "Retry-After": str(retry_after),
                        },
                    )
                    return
                send_anthropic_json(
                    self,
                    500,
                    build_anthropic_error(str(exc), error_type="api_error"),
                    extra_headers={"anthropic-version": anth_ver},
                )

    AnthropicAugmentedHandler.__name__ = f"Anthropic{handler_cls.__name__}"
    return AnthropicAugmentedHandler


__all__ = [
    "ANTHROPIC_ALLOWED_CACHE_TTLS",
    "ANTHROPIC_DEFAULT_MAX_CACHE_BREAKPOINTS",
    "ANTHROPIC_DEFAULT_VERSION",
    "AnthropicAPIError",
    "AnthropicDispatchResult",
    "CacheBreakpointRef",
    "PrefillRateTracker",
    "TranslatedAnthropicRequest",
    "anthropic_error_type_for_status",
    "attach_anthropic_routes",
    "build_anthropic_error",
    "build_anthropic_message",
    "build_telemetry_headers",
    "canonical_prefix_hash",
    "canonicalize_json_value",
    "canonicalize_tool_schema",
    "canonicalize_tools",
    "compute_wait_saved_telemetry",
    "dispatch_anthropic_count_tokens",
    "dispatch_anthropic_messages",
    "iter_anthropic_sse_events",
    "map_stop_reason",
    "send_anthropic_json",
    "send_anthropic_sse",
    "serialize_canonical_tools",
    "translate_anthropic_request",
]
