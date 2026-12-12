"""Clean-room OpenAI Responses API adapter (`POST /v1/responses`, `GET /v1/responses/{id}`,
`DELETE /v1/responses/{id}`).

Designed as a zero-dependency drop-in overlay for `fast_shared.server` handlers
(`make_chat_handler`, `make_rolling_chat_handler`, `make_unified_handler`), routing through
existing `dispatch_chat_completion` so callers automatically get rolling concurrent SSE,
`PrefixTree` KV cache reuse (`prompt_cache_key`), `llguidance` structured outputs (`text.format`),
multimodal `input_image` validation, and `SubprocessIdleEngineManager` lifecycle safety.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Any, Callable
from urllib.parse import unquote
import uuid

from fast_shared.server import (
    JsonHTTPHandler,
    _PayloadTooLargeError,
    _pop_openai_response_headers,
    _resolve_route_target,
    _set_openai_response_headers,
    dispatch_chat_completion,
    get_engine_lock,
)

DEFAULT_RESPONSE_STORE_MAX_ENTRIES = 256
DEFAULT_RESPONSE_STORE_TTL_SEC = 3600.0


class ResponsesAPIError(ValueError):
    """Structured error carrying HTTP status, OpenAI error type, and optional Retry-After."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        retry_after_sec: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.error_type = str(error_type)
        self.param = param
        self.retry_after_sec = int(retry_after_sec) if retry_after_sec is not None else None

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
        }
        if self.param is not None:
            err["param"] = self.param
        return {"error": err}


@dataclass
class StoredResponseEntry:
    """Stored Responses API turn used to serve `GET /v1/responses/{id}` and `previous_response_id`."""

    response: dict[str, Any]
    conversation_messages: list[dict[str, Any]]
    model: str
    stored_at_mono: float
    conversation_root_id: str = ""


class ResponseStore:
    """Thread-safe bounded LRU + TTL store for stateful `/v1/responses` conversations."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_RESPONSE_STORE_MAX_ENTRIES,
        ttl_sec: float = DEFAULT_RESPONSE_STORE_TTL_SEC,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_sec = max(1.0, float(ttl_sec))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._forget: dict[str, Callable[[str], None]] = {}
        self._entries: OrderedDict[str, StoredResponseEntry] = OrderedDict()

    def _remove_locked(self, key: str) -> bool:
        if key in self._forget:
            self._forget[key](key)
            del self._forget[key]
        return self._entries.pop(key, None) is not None

    def _evict_expired_locked(self, now: float) -> None:
        stale = [k for k, v in self._entries.items() if (now - v.stored_at_mono) > self._ttl_sec]
        for k in stale:
            self._remove_locked(k)

    def put(
        self,
        response_id: str,
        *,
        response: dict[str, Any],
        conversation_messages: list[dict[str, Any]],
        model: str,
        conversation_root_id: str | None = None,
        stored_at: float | None = None,
        forget: Callable[[str], None] | None = None,
    ) -> None:
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            age = max(0.0, time.time() - stored_at) if stored_at is not None else 0.0
            if age > self._ttl_sec:
                if forget is not None:
                    forget(response_id)
                return
            if forget is not None:
                self._forget[response_id] = forget
            self._entries[response_id] = StoredResponseEntry(
                response=dict(response),
                conversation_messages=[dict(m) for m in conversation_messages],
                model=str(model),
                stored_at_mono=now - age,
                conversation_root_id=str(conversation_root_id or response_id),
            )
            self._entries.move_to_end(response_id)
            while len(self._entries) > self._max_entries:
                self._remove_locked(next(iter(self._entries)))

    def get(self, response_id: str) -> StoredResponseEntry | None:
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            entry = self._entries.get(response_id)
            if entry is None:
                return None
            self._entries.move_to_end(response_id)
            return entry

    def delete(self, response_id: str) -> bool:
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            return self._remove_locked(response_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _normalize_message_content(raw_content: Any, *, item_idx: int) -> str | list[dict[str, Any]]:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if not isinstance(raw_content, list):
        raise ResponsesAPIError(400, f"`input[{item_idx}].content` must be a string or list of content parts")

    parts: list[dict[str, Any]] = []
    has_image = False
    for p_idx, part in enumerate(raw_content):
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, Mapping):
            raise ResponsesAPIError(400, f"`input[{item_idx}].content[{p_idx}]` must be an object or string")
        ptype = str(part.get("type") or "").strip()
        if ptype in ("input_text", "output_text", "text"):
            txt = part.get("text", "")
            parts.append({"type": "text", "text": str(txt if txt is not None else "")})
        elif ptype in ("input_image", "image_url"):
            has_image = True
            raw_img = part.get("image_url")
            if isinstance(raw_img, str):
                url = raw_img
                detail = part.get("detail")
            elif isinstance(raw_img, Mapping):
                url = str(raw_img.get("url") or "")
                detail = raw_img.get("detail") or part.get("detail")
            else:
                raise ResponsesAPIError(
                    400,
                    f"`input[{item_idx}].content[{p_idx}].image_url` must be a string or object",
                )
            if not url:
                raise ResponsesAPIError(400, f"`input[{item_idx}].content[{p_idx}].image_url` must be non-empty")
            img_obj: dict[str, Any] = {"url": url}
            if detail is not None:
                img_obj["detail"] = str(detail)
            parts.append({"type": "image_url", "image_url": img_obj})
        else:
            raise ResponsesAPIError(
                400,
                f"Unsupported content part type {ptype!r} in `input[{item_idx}].content[{p_idx}]`",
            )

    if not has_image:
        return "".join(str(p.get("text", "")) for p in parts)
    return parts


def _convert_responses_input_to_messages(raw_input: Any) -> list[dict[str, Any]]:
    """Translate Responses API `input` (string or list of items) into OpenAI chat messages."""
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list) or not raw_input:
        raise ResponsesAPIError(400, "`input` must be a non-empty string or non-empty list of input items", param="input")

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_input):
        if isinstance(item, str):
            out.append({"role": "user", "content": item})
            continue
        if not isinstance(item, Mapping):
            raise ResponsesAPIError(400, f"`input[{idx}]` must be an object or string", param="input")
        itype = str(item.get("type") or "").strip()

        if itype == "function_call":
            call_id = str(item.get("call_id") or item.get("id") or f"call_{idx}")
            name = str(item.get("name") or "").strip()
            if not name:
                raise ResponsesAPIError(400, f"`input[{idx}].name` is required for function_call", param="input")
            raw_args = item.get("arguments", "{}")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            tc = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
            if out and out[-1].get("role") == "assistant" and isinstance(out[-1].get("tool_calls"), list):
                out[-1]["tool_calls"].append(tc)
            else:
                out.append({"role": "assistant", "content": None, "tool_calls": [tc]})
            continue

        if itype == "function_call_output":
            call_id = str(item.get("call_id") or "").strip()
            if not call_id:
                raise ResponsesAPIError(400, f"`input[{idx}].call_id` is required for function_call_output", param="input")
            raw_out = item.get("output", "")
            if isinstance(raw_out, str):
                out_str = raw_out
            else:
                out_str = json.dumps(raw_out, ensure_ascii=False)
            out.append({"role": "tool", "tool_call_id": call_id, "content": out_str})
            continue

        if itype == "reasoning":
            # Reasoning items echoed from prior `response.output` are safe to skip in prompt replay.
            continue

        if itype in ("", "message"):
            raw_role = str(item.get("role") or "user").strip().lower()
            if raw_role == "developer":
                role = "system"
            elif raw_role in ("system", "user", "assistant", "tool"):
                role = raw_role
            else:
                raise ResponsesAPIError(400, f"Unsupported role {raw_role!r} in `input[{idx}]`", param="input")
            content = _normalize_message_content(item.get("content", ""), item_idx=idx)
            msg: dict[str, Any] = {"role": role, "content": content}
            if role == "tool" and item.get("tool_call_id"):
                msg["tool_call_id"] = str(item["tool_call_id"])
            out.append(msg)
            continue

        raise ResponsesAPIError(400, f"Unsupported input item type {itype!r} at `input[{idx}]`", param="input")

    if not out:
        raise ResponsesAPIError(400, "`input` contained no actionable message or tool items", param="input")
    return out


def _translate_responses_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        raise ResponsesAPIError(400, "`tools` must be a list", param="tools")
    out: list[dict[str, Any]] = []
    for idx, tool in enumerate(raw_tools):
        if not isinstance(tool, Mapping):
            raise ResponsesAPIError(400, f"`tools[{idx}]` must be an object", param="tools")
        ttype = str(tool.get("type") or "").strip()
        if ttype != "function":
            raise ResponsesAPIError(
                400,
                f"Unsupported Responses tool type {ttype!r} at `tools[{idx}]`; only local `function` tools are supported",
                param="tools",
            )
        if isinstance(tool.get("function"), Mapping):
            fn = dict(tool["function"])
        else:
            name = str(tool.get("name") or "").strip()
            if not name:
                raise ResponsesAPIError(400, f"`tools[{idx}].name` is required for function tools", param="tools")
            fn = {"name": name}
            if tool.get("description") is not None:
                fn["description"] = str(tool["description"])
            if tool.get("parameters") is not None:
                fn["parameters"] = tool["parameters"]
            if tool.get("strict") is not None:
                fn["strict"] = bool(tool["strict"])
        out.append({"type": "function", "function": fn})
    return out


def _translate_responses_tool_choice(raw_tc: Any) -> Any:
    if isinstance(raw_tc, str):
        if raw_tc in ("auto", "none", "required"):
            return raw_tc
        raise ResponsesAPIError(400, f"Unsupported `tool_choice`: {raw_tc!r}", param="tool_choice")
    if isinstance(raw_tc, Mapping):
        ttype = str(raw_tc.get("type") or "").strip()
        if ttype == "function":
            if isinstance(raw_tc.get("function"), Mapping) and raw_tc["function"].get("name"):
                return {"type": "function", "function": {"name": str(raw_tc["function"]["name"])}}
            if raw_tc.get("name"):
                return {"type": "function", "function": {"name": str(raw_tc["name"])}}
            raise ResponsesAPIError(400, "`tool_choice` function object requires `name`", param="tool_choice")
        raise ResponsesAPIError(400, f"Unsupported `tool_choice.type`: {ttype!r}", param="tool_choice")
    raise ResponsesAPIError(400, "`tool_choice` must be a string or object", param="tool_choice")


def _translate_responses_text_format(raw_text: Any) -> dict[str, Any] | None:
    if raw_text is None:
        return None
    if not isinstance(raw_text, Mapping):
        raise ResponsesAPIError(400, "`text` must be an object", param="text")
    fmt = raw_text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, Mapping):
        raise ResponsesAPIError(400, "`text.format` must be an object", param="text.format")
    ftype = str(fmt.get("type") or "text").strip()
    if ftype == "text":
        return None
    if ftype == "json_object":
        return {"type": "json_object"}
    if ftype == "json_schema":
        schema = fmt.get("schema")
        if not isinstance(schema, Mapping):
            raise ResponsesAPIError(400, "`text.format.schema` must be a JSON Schema object", param="text.format.schema")
        js_spec: dict[str, Any] = {
            "name": str(fmt.get("name") or "response_schema"),
            "schema": dict(schema),
        }
        if fmt.get("strict") is not None:
            js_spec["strict"] = bool(fmt["strict"])
        return {"type": "json_schema", "json_schema": js_spec}
    raise ResponsesAPIError(400, f"Unsupported `text.format.type`: {ftype!r}", param="text.format")


@dataclass
class TranslatedResponsesRequest:
    openai_req: dict[str, Any]
    conversation_messages_without_instructions: list[dict[str, Any]]
    instructions: str | None
    previous_response_id: str | None
    conversation_root_id: str | None
    stream: bool
    store: bool
    metadata: dict[str, Any]
    temperature: float | None
    top_p: float | None
    max_output_tokens: int | None
    reasoning_cfg: dict[str, Any] | None
    text_cfg: dict[str, Any]


def translate_responses_request(
    req: Mapping[str, Any],
    *,
    resolved_model: str,
    store: ResponseStore | None = None,
) -> TranslatedResponsesRequest:
    """Validate and translate a `/v1/responses` JSON body into an OpenAI chat completion request."""
    prev_id_raw = req.get("previous_response_id")
    prev_id: str | None = None
    conv_root_id: str | None = None
    prior_msgs: list[dict[str, Any]] = []
    if prev_id_raw is not None:
        if not isinstance(prev_id_raw, str) or not prev_id_raw.strip():
            raise ResponsesAPIError(400, "`previous_response_id` must be a non-empty string", param="previous_response_id")
        prev_id = prev_id_raw.strip()
        if store is None:
            raise ResponsesAPIError(404, f"Previous response `{prev_id}` not found", param="previous_response_id")
        prior_entry = store.get(prev_id)
        if prior_entry is None:
            raise ResponsesAPIError(404, f"Previous response `{prev_id}` not found", param="previous_response_id")
        prior_msgs = [dict(m) for m in prior_entry.conversation_messages]
        conv_root_id = prior_entry.conversation_root_id or prev_id

    if "input" not in req or req["input"] is None:
        raise ResponsesAPIError(400, "`input` is required", param="input")
    new_msgs = _convert_responses_input_to_messages(req["input"])
    conv_msgs = prior_msgs + new_msgs

    instructions_raw = req.get("instructions")
    instructions: str | None = None
    if instructions_raw is not None:
        if not isinstance(instructions_raw, str):
            raise ResponsesAPIError(400, "`instructions` must be a string", param="instructions")
        instructions = instructions_raw

    full_msgs: list[dict[str, Any]] = []
    if instructions:
        full_msgs.append({"role": "system", "content": instructions})
    full_msgs.extend(conv_msgs)

    stream = bool(req.get("stream", False))
    should_store = bool(req.get("store", True))
    metadata = dict(req.get("metadata")) if isinstance(req.get("metadata"), Mapping) else {}

    oai_req: dict[str, Any] = {
        "model": resolved_model,
        "messages": full_msgs,
        "stream": stream,
    }
    if stream:
        oai_req["stream_options"] = {"include_usage": True}

    max_out: int | None = None
    if req.get("max_output_tokens") is not None:
        raw_mot = req["max_output_tokens"]
        if isinstance(raw_mot, bool) or not isinstance(raw_mot, int) or raw_mot <= 0:
            raise ResponsesAPIError(400, "`max_output_tokens` must be a positive integer", param="max_output_tokens")
        max_out = int(raw_mot)
        oai_req["max_tokens"] = max_out

    temp: float | None = None
    if req.get("temperature") is not None:
        temp = float(req["temperature"])
        oai_req["temperature"] = temp

    top_p: float | None = None
    if req.get("top_p") is not None:
        top_p = float(req["top_p"])
        oai_req["top_p"] = top_p

    if req.get("seed") is not None:
        oai_req["seed"] = int(req["seed"])
    if req.get("stop") is not None:
        oai_req["stop"] = req["stop"]
    if req.get("prompt_cache_key") is not None:
        oai_req["prompt_cache_key"] = str(req["prompt_cache_key"])
    elif conv_root_id is not None:
        # Pin one stable session root ID across the entire `previous_response_id` chain.
        oai_req["session_id"] = conv_root_id
    if req.get("prompt_cache_retention") is not None:
        oai_req["prompt_cache_retention"] = req["prompt_cache_retention"]
    if isinstance(req.get("extra_body"), Mapping):
        oai_req["extra_body"] = dict(req["extra_body"])

    if req.get("tools") is not None:
        oai_req["tools"] = _translate_responses_tools(req["tools"])
    if req.get("tool_choice") is not None:
        tc = _translate_responses_tool_choice(req["tool_choice"])
        oai_req["tool_choice"] = tc
        if tc == "none":
            oai_req.pop("tools", None)

    rf = _translate_responses_text_format(req.get("text"))
    if rf is not None:
        oai_req["response_format"] = rf
    text_cfg = dict(req["text"]) if isinstance(req.get("text"), Mapping) else {"format": {"type": "text"}}

    reasoning_cfg: dict[str, Any] | None = None
    raw_reas = req.get("reasoning")
    if raw_reas is not None:
        if not isinstance(raw_reas, Mapping):
            raise ResponsesAPIError(400, "`reasoning` must be an object", param="reasoning")
        reasoning_cfg = dict(raw_reas)
        eff = raw_reas.get("effort")
        if eff is not None:
            eff_s = str(eff).strip().lower()
            if eff_s in ("low", "medium", "high"):
                oai_req["enable_thinking"] = True
                oai_req["reasoning_effort"] = eff_s
            elif eff_s == "none":
                oai_req["enable_thinking"] = False
            else:
                raise ResponsesAPIError(400, f"Unsupported `reasoning.effort`: {eff!r}", param="reasoning.effort")

    return TranslatedResponsesRequest(
        openai_req=oai_req,
        conversation_messages_without_instructions=conv_msgs,
        instructions=instructions,
        previous_response_id=prev_id,
        conversation_root_id=conv_root_id,
        stream=stream,
        store=should_store,
        metadata=metadata,
        temperature=temp,
        top_p=top_p,
        max_output_tokens=max_out,
        reasoning_cfg=reasoning_cfg,
        text_cfg=text_cfg,
    )


def _extract_cached_tokens(usage: Mapping[str, Any]) -> int:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
        try:
            return max(0, int(details["cached_tokens"]))
        except (TypeError, ValueError):
            return 0
    return 0


def build_responses_object(
    *,
    response_id: str,
    created_at: int,
    model: str,
    status: str,
    output: list[dict[str, Any]],
    output_text: str,
    usage: dict[str, Any] | None,
    translated: TranslatedResponsesRequest,
    incomplete_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble an official OpenAI Responses API `response` object."""
    incomplete_details = {"reason": incomplete_reason} if (status == "incomplete" and incomplete_reason) else None
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(created_at),
        "status": status,
        "error": None,
        "incomplete_details": incomplete_details,
        "instructions": translated.instructions,
        "max_output_tokens": translated.max_output_tokens,
        "model": model,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": True,
        "previous_response_id": translated.previous_response_id,
        "reasoning": translated.reasoning_cfg or {"effort": None, "summary": None},
        "store": translated.store,
        "temperature": translated.temperature,
        "text": translated.text_cfg,
        "top_p": translated.top_p,
        "truncation": "disabled",
        "usage": usage,
        "metadata": translated.metadata,
    }


def _build_assistant_turn_for_store(
    *,
    text: str,
    tool_calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text if (text or not tool_calls) else None}
    if tool_calls:
        oai_tcs: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
            oai_tcs.append(
                {
                    "id": str(tc.get("id") or tc.get("call_id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or tc.get("name") or ""),
                        "arguments": str(fn.get("arguments") or tc.get("arguments") or "{}"),
                    },
                }
            )
        msg["tool_calls"] = oai_tcs
    return msg


def _format_nonstream_response(
    *,
    response_id: str,
    created_at: int,
    model_label: str,
    oai_payload: Mapping[str, Any],
    translated: TranslatedResponsesRequest,
    store: ResponseStore | None,
) -> dict[str, Any]:
    choices = oai_payload.get("choices") or []
    c0 = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
    finish_reason = str(c0.get("finish_reason") or "stop")
    text = str(msg.get("content") or "")
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    raw_tcs = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []

    output: list[dict[str, Any]] = []
    if reasoning:
        output.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:16]}",
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": str(reasoning)}],
            }
        )
    if text or not raw_tcs:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        )
    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        raw_args = fn.get("arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(fn.get("name") or f"fn_{idx}"),
                "arguments": args_str,
            }
        )

    oai_usage = oai_payload.get("usage") if isinstance(oai_payload.get("usage"), Mapping) else {}
    in_toks = int(oai_usage.get("prompt_tokens", 0) or 0)
    out_toks = int(oai_usage.get("completion_tokens", 0) or 0)
    cached_toks = _extract_cached_tokens(oai_usage)
    usage_obj = {
        "input_tokens": in_toks,
        "input_tokens_details": {"cached_tokens": cached_toks},
        "output_tokens": out_toks,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": in_toks + out_toks,
    }

    is_incomplete = finish_reason == "length"
    resp_obj = build_responses_object(
        response_id=response_id,
        created_at=created_at,
        model=model_label,
        status=("incomplete" if is_incomplete else "completed"),
        output=output,
        output_text=text,
        usage=usage_obj,
        translated=translated,
        incomplete_reason=("max_output_tokens" if is_incomplete else None),
    )

    if translated.store and store is not None:
        assistant_turn = _build_assistant_turn_for_store(text=text, tool_calls=raw_tcs)
        store.put(
            response_id,
            response=resp_obj,
            conversation_messages=translated.conversation_messages_without_instructions + [assistant_turn],
            model=model_label,
            conversation_root_id=(translated.conversation_root_id or response_id),
        )
    return resp_obj


def iter_responses_sse_events(
    *,
    response_id: str,
    created_at: int,
    model_label: str,
    chat_sse_events: Iterable[dict[str, Any]],
    translated: TranslatedResponsesRequest,
    store: ResponseStore | None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Translate OpenAI chat SSE chunk dicts into typed OpenAI Responses SSE `(event, data)` pairs."""
    seq = 0

    def _emit(ev_type: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        nonlocal seq
        body = dict(payload)
        body["type"] = ev_type
        body["sequence_number"] = seq
        seq += 1
        return ev_type, body

    it = iter(chat_sse_events)
    try:
        # Peek first chunk before yielding `response.created` so prefill/capacity errors propagate before HTTP 200.
        try:
            first_ev = next(it)
            peeked: tuple[dict[str, Any], ...] = (first_ev,)
        except StopIteration:
            peeked = ()

        initial_resp = build_responses_object(
            response_id=response_id,
            created_at=created_at,
            model=model_label,
            status="in_progress",
            output=[],
            output_text="",
            usage=None,
            translated=translated,
        )
        yield _emit("response.created", {"response": initial_resp})
        yield _emit("response.in_progress", {"response": initial_resp})

        final_output: list[dict[str, Any]] = []
        output_index = 0

        # Reasoning item state
        reas_open = False
        reas_item_id: str | None = None
        reas_output_idx: int | None = None
        reas_parts: list[str] = []

        # Message item state
        msg_open = False
        msg_item_id: str | None = None
        msg_output_idx: int | None = None
        text_parts: list[str] = []

        # Tool call state keyed by OpenAI tool index
        tc_accum: dict[int, dict[str, Any]] = {}

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        finish_reason = "stop"

        def _close_reasoning() -> Iterator[tuple[str, dict[str, Any]]]:
            nonlocal reas_open
            if not reas_open or reas_item_id is None or reas_output_idx is None:
                return
            full_reas = "".join(reas_parts)
            yield _emit(
                "response.reasoning_summary_text.done",
                {
                    "item_id": reas_item_id,
                    "output_index": reas_output_idx,
                    "summary_index": 0,
                    "text": full_reas,
                },
            )
            yield _emit(
                "response.reasoning_summary_part.done",
                {
                    "item_id": reas_item_id,
                    "output_index": reas_output_idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": full_reas},
                },
            )
            done_item = {
                "id": reas_item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": full_reas}],
            }
            final_output.append(done_item)
            yield _emit(
                "response.output_item.done",
                {"output_index": reas_output_idx, "item": done_item},
            )
            reas_open = False

        def _close_message() -> Iterator[tuple[str, dict[str, Any]]]:
            nonlocal msg_open
            if not msg_open or msg_item_id is None or msg_output_idx is None:
                return
            full_text = "".join(text_parts)
            yield _emit(
                "response.output_text.done",
                {
                    "item_id": msg_item_id,
                    "output_index": msg_output_idx,
                    "content_index": 0,
                    "text": full_text,
                },
            )
            yield _emit(
                "response.content_part.done",
                {
                    "item_id": msg_item_id,
                    "output_index": msg_output_idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": full_text, "annotations": []},
                },
            )
            done_item = {
                "id": msg_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": full_text, "annotations": []}],
            }
            final_output.append(done_item)
            yield _emit(
                "response.output_item.done",
                {"output_index": msg_output_idx, "item": done_item},
            )
            msg_open = False

        def _iter_all() -> Iterator[dict[str, Any]]:
            yield from peeked
            yield from it

        for ev in _iter_all():
            if not isinstance(ev, Mapping):
                continue
            usage = ev.get("usage")
            if isinstance(usage, Mapping):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                cached_tokens = max(cached_tokens, _extract_cached_tokens(usage))

            choices = ev.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            c0 = choices[0]
            if not isinstance(c0, Mapping):
                continue
            if c0.get("finish_reason") is not None:
                finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta")
            if not isinstance(delta, Mapping):
                continue

            reas_delta = delta.get("reasoning") or delta.get("reasoning_content")
            if reas_delta:
                if not reas_open:
                    reas_open = True
                    reas_item_id = f"rs_{uuid.uuid4().hex[:16]}"
                    reas_output_idx = output_index
                    output_index += 1
                    yield _emit(
                        "response.output_item.added",
                        {
                            "output_index": reas_output_idx,
                            "item": {
                                "id": reas_item_id,
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": [],
                            },
                        },
                    )
                    yield _emit(
                        "response.reasoning_summary_part.added",
                        {
                            "item_id": reas_item_id,
                            "output_index": reas_output_idx,
                            "summary_index": 0,
                            "part": {"type": "summary_text", "text": ""},
                        },
                    )
                r_str = str(reas_delta)
                reas_parts.append(r_str)
                yield _emit(
                    "response.reasoning_summary_text.delta",
                    {
                        "item_id": reas_item_id,
                        "output_index": reas_output_idx,
                        "summary_index": 0,
                        "delta": r_str,
                    },
                )

            text_delta = delta.get("content")
            if text_delta:
                if reas_open:
                    yield from _close_reasoning()
                if not msg_open:
                    msg_open = True
                    msg_item_id = f"msg_{uuid.uuid4().hex[:16]}"
                    msg_output_idx = output_index
                    output_index += 1
                    yield _emit(
                        "response.output_item.added",
                        {
                            "output_index": msg_output_idx,
                            "item": {
                                "id": msg_item_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            },
                        },
                    )
                    yield _emit(
                        "response.content_part.added",
                        {
                            "item_id": msg_item_id,
                            "output_index": msg_output_idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )
                t_str = str(text_delta)
                text_parts.append(t_str)
                yield _emit(
                    "response.output_text.delta",
                    {
                        "item_id": msg_item_id,
                        "output_index": msg_output_idx,
                        "content_index": 0,
                        "delta": t_str,
                    },
                )

            raw_tcs = delta.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                if reas_open:
                    yield from _close_reasoning()
                if msg_open:
                    yield from _close_message()
                for tc in raw_tcs:
                    if not isinstance(tc, Mapping):
                        continue
                    t_idx = int(tc.get("index", len(tc_accum)))
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    slot = tc_accum.get(t_idx)
                    if slot is None:
                        fc_id = f"fc_{uuid.uuid4().hex[:16]}"
                        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                        fn_name = str(fn.get("name") or "")
                        slot = {
                            "id": fc_id,
                            "call_id": call_id,
                            "name": fn_name,
                            "arguments": "",
                            "output_index": output_index,
                        }
                        output_index += 1
                        tc_accum[t_idx] = slot
                        yield _emit(
                            "response.output_item.added",
                            {
                                "output_index": slot["output_index"],
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": call_id,
                                    "name": fn_name,
                                    "arguments": "",
                                },
                            },
                        )
                    else:
                        if tc.get("id"):
                            slot["call_id"] = str(tc["id"])
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                    arg_delta = fn.get("arguments")
                    if arg_delta:
                        a_str = str(arg_delta)
                        slot["arguments"] += a_str
                        yield _emit(
                            "response.function_call_arguments.delta",
                            {
                                "item_id": slot["id"],
                                "output_index": slot["output_index"],
                                "delta": a_str,
                            },
                        )

        if reas_open:
            yield from _close_reasoning()
        if msg_open:
            yield from _close_message()
        for t_idx in sorted(tc_accum):
            slot = tc_accum[t_idx]
            yield _emit(
                "response.function_call_arguments.done",
                {
                    "item_id": slot["id"],
                    "output_index": slot["output_index"],
                    "arguments": slot["arguments"],
                },
            )
            done_fc = {
                "id": slot["id"],
                "type": "function_call",
                "status": "completed",
                "call_id": slot["call_id"],
                "name": slot["name"],
                "arguments": slot["arguments"],
            }
            final_output.append(done_fc)
            yield _emit(
                "response.output_item.done",
                {"output_index": slot["output_index"], "item": done_fc},
            )

        if not final_output:
            # Ensure at least one empty assistant message item if stream emitted nothing.
            empty_id = f"msg_{uuid.uuid4().hex[:16]}"
            empty_item = {
                "id": empty_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
            yield _emit("response.output_item.added", {"output_index": output_index, "item": empty_item})
            yield _emit("response.output_item.done", {"output_index": output_index, "item": empty_item})
            final_output.append(empty_item)

        full_text = "".join(text_parts)
        usage_obj = {
            "input_tokens": prompt_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": completion_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": prompt_tokens + completion_tokens,
        }
        is_incomplete = finish_reason == "length"
        final_resp = build_responses_object(
            response_id=response_id,
            created_at=created_at,
            model=model_label,
            status=("incomplete" if is_incomplete else "completed"),
            output=final_output,
            output_text=full_text,
            usage=usage_obj,
            translated=translated,
            incomplete_reason=("max_output_tokens" if is_incomplete else None),
        )
        if translated.store and store is not None:
            stored_tcs = [
                {
                    "id": slot["call_id"],
                    "function": {"name": slot["name"], "arguments": slot["arguments"]},
                }
                for _, slot in sorted(tc_accum.items())
            ]
            assistant_turn = _build_assistant_turn_for_store(text=full_text, tool_calls=stored_tcs)
            store.put(
                response_id,
                response=final_resp,
                conversation_messages=translated.conversation_messages_without_instructions + [assistant_turn],
                model=model_label,
                conversation_root_id=(translated.conversation_root_id or response_id),
            )

        yield _emit(
            "response.incomplete" if is_incomplete else "response.completed",
            {"response": final_resp},
        )
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def _send_responses_sse(
    handler: JsonHTTPHandler,
    events: Iterable[tuple[str, dict[str, Any]]],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    """Stream typed OpenAI Responses SSE (`event: <type>\\ndata: <json>\\n\\n`), peeking first frame."""
    it = iter(events)
    headers_sent = False
    try:
        try:
            first_pair = next(it)
        except StopIteration:
            first_pair = None

        first_bytes: bytes | None = None
        if first_pair is not None:
            ev_name, ev_data = first_pair
            first_bytes = f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n".encode("utf-8")

        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        if extra_headers:
            for hk, hv in extra_headers.items():
                handler.send_header(str(hk), str(hv))
        handler.end_headers()
        handler.close_connection = True
        headers_sent = True

        if first_bytes is not None:
            handler.wfile.write(first_bytes)
            handler.wfile.flush()
        for ev_name, ev_data in it:
            chunk = f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n".encode("utf-8")
            handler.wfile.write(chunk)
            handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        if not headers_sent:
            raise
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def dispatch_responses_request(
    target_obj: Any,
    req: Mapping[str, Any],
    *,
    model_name: str,
    lock: threading.Lock | None = None,
    store: ResponseStore | None = None,
) -> tuple[int, dict[str, Any] | Iterable[tuple[str, dict[str, Any]]], bool, dict[str, str]]:
    """Execute a `/v1/responses` request against an adapter or engine and return `(status, body_or_sse, is_sse, headers)`."""
    req_model_label = str(req.get("model") or model_name)
    translated = translate_responses_request(req, resolved_model=model_name, store=store)
    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())

    _set_openai_response_headers(None)
    try:
        status, payload, is_sse = dispatch_chat_completion(
            target_obj,
            translated.openai_req,
            model_name=model_name,
            lock=lock,
        )
        resp_headers = _pop_openai_response_headers() or {}
    except Exception:
        _pop_openai_response_headers()
        raise

    if status != 200:
        err_msg = (
            payload.get("error", {}).get("message", "Responses execution error")
            if isinstance(payload, Mapping)
            else "Responses execution error"
        )
        retry_after = (
            payload.get("error", {}).get("retry_after_sec")
            if isinstance(payload, Mapping)
            else None
        )
        raise ResponsesAPIError(
            status,
            str(err_msg),
            error_type=("rate_limit_error" if status == 429 else "invalid_request_error"),
            retry_after_sec=(int(retry_after) if retry_after is not None else None),
        )

    if is_sse:
        return (
            200,
            iter_responses_sse_events(
                response_id=response_id,
                created_at=created_at,
                model_label=req_model_label,
                chat_sse_events=payload,  # type: ignore[arg-type]
                translated=translated,
                store=store,
            ),
            True,
            resp_headers,
        )

    resp_obj = _format_nonstream_response(
        response_id=response_id,
        created_at=created_at,
        model_label=req_model_label,
        oai_payload=payload,  # type: ignore[arg-type]
        translated=translated,
        store=store,
    )
    return 200, resp_obj, False, resp_headers


def _extract_response_id_from_path(clean_path: str) -> str | None:
    for prefix in ("/v1/responses/", "/responses/"):
        if clean_path.startswith(prefix):
            seg = unquote(clean_path[len(prefix) :]).strip()
            if seg and "/" not in seg:
                return seg
    return None


def attach_responses_routes(
    handler_cls: type[JsonHTTPHandler],
    *,
    adapter: Any | None = None,
    chat_engines: Mapping[str, Any] | None = None,
    default_chat_model: str | None = None,
    model_aliases: Mapping[str, str] | None = None,
    response_store: ResponseStore | None = None,
) -> type[JsonHTTPHandler]:
    """Attach OpenAI `/v1/responses` routes onto any `fast_shared.server` handler class."""
    if adapter is None and chat_engines is None:
        raise ValueError("attach_responses_routes requires either `adapter` or `chat_engines`")

    chat_map = dict(chat_engines or {})
    chat_locks = {
        mid: get_engine_lock(getattr(obj, "engine", obj))
        for mid, obj in chat_map.items()
    }
    aliases = dict(model_aliases or {})
    store = response_store if response_store is not None else ResponseStore()

    def _resolve_model(req_model: str | None) -> tuple[str | None, Any | None, tuple[int, dict[str, Any]] | None]:
        if adapter is not None:
            return str(getattr(adapter, "model_name", "fast-chat")), adapter, None
        return _resolve_route_target(chat_map, default_chat_model, req_model, "chat", aliases=aliases)

    class ResponsesAugmentedHandler(handler_cls):  # type: ignore[valid-type, misc]
        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            resp_id = _extract_response_id_from_path(clean_path)
            if resp_id is not None:
                entry = store.get(resp_id)
                if entry is None:
                    self._send_error(404, f"Response `{resp_id}` not found")
                    return
                self._send_json(200, entry.response)
                return
            super().do_GET()

        def do_DELETE(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            resp_id = _extract_response_id_from_path(clean_path)
            if resp_id is not None:
                deleted = store.delete(resp_id)
                if not deleted:
                    self._send_error(404, f"Response `{resp_id}` not found")
                    return
                self._send_json(200, {"id": resp_id, "object": "response.deleted", "deleted": True})
                return
            parent_del = getattr(super(), "do_DELETE", None)
            if callable(parent_del):
                parent_del()
                return
            self._send_error(404, f"Not found: {self.path}")

        def do_POST(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path not in ("/v1/responses", "/responses"):
                super().do_POST()
                return

            req = self._read_json_body()
            if req is None:
                return

            try:
                req_model = req.get("model")
                if req_model is not None and not isinstance(req_model, str):
                    raise ResponsesAPIError(400, "`model` must be a non-empty string", param="model")
                mid, target_obj, err = _resolve_model(req_model)
                if err is not None:
                    self._send_json(err[0], err[1])
                    return
                assert mid is not None and target_obj is not None
                target_lock = None if adapter is not None else chat_locks.get(mid)

                status, payload, is_sse, resp_headers = dispatch_responses_request(
                    target_obj,
                    req,
                    model_name=mid,
                    lock=target_lock,
                    store=store,
                )
                if is_sse and status == 200:
                    _send_responses_sse(self, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
                else:
                    self._send_json(status, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
            except ResponsesAPIError as exc:
                hdrs = {"Retry-After": str(exc.retry_after_sec)} if exc.retry_after_sec is not None else None
                self._send_json(exc.status, exc.to_payload(), extra_headers=hdrs)
            except _PayloadTooLargeError as exc:
                self.close_connection = True
                self._send_error(413, str(exc))
            except ValueError as exc:
                self._send_error(400, str(exc))
            except Exception as exc:
                if getattr(exc, "status_code", None) == 429:
                    retry_after = max(1, int(math.ceil(float(getattr(exc, "retry_after_sec", 2.0)))))
                    self._send_json(
                        429,
                        {"error": {"message": str(exc), "type": "rate_limit_error"}},
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
                self._send_error(500, str(exc), err_type="server_error")

    ResponsesAugmentedHandler.__name__ = f"Responses{handler_cls.__name__}"
    return ResponsesAugmentedHandler


__all__ = [
    "DEFAULT_RESPONSE_STORE_MAX_ENTRIES",
    "DEFAULT_RESPONSE_STORE_TTL_SEC",
    "ResponseStore",
    "ResponsesAPIError",
    "StoredResponseEntry",
    "TranslatedResponsesRequest",
    "attach_responses_routes",
    "build_responses_object",
    "dispatch_responses_request",
    "iter_responses_sse_events",
    "translate_responses_request",
]
