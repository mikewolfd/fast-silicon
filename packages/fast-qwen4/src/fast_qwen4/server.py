"""OpenAI-compatible HTTP inference server for `FastQwen4Engine` built DRY on `fast_shared.server`."""

from __future__ import annotations

import json
import math
from typing import Any

from fast_shared.server import (
    ManagedHTTPServer,
    OpenAIChatAdapter,
    extract_request_param,
    make_chat_handler,
)

from .chat import resolve_thinking_controls, validate_tools_spec
from .engine import resolve_qsa_indexer_mode

_MISSING = object()


def _validate_response_format(req: dict[str, Any], kw: dict[str, Any]) -> None:
    rf = extract_request_param(req, "response_format", _MISSING, allow_none=True)
    if rf is not _MISSING and rf is not None:
        if not isinstance(rf, dict):
            raise ValueError("`response_format` must be a JSON object")
        rtype = rf.get("type")
        if rtype == "text":
            kw["json_schema"] = None
        elif rtype == "json_object":
            kw["json_schema"] = {"type": "object"}
        elif rtype == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
                raise ValueError(
                    "`response_format.json_schema.schema` must be a JSON Schema object"
                )
            kw["json_schema"] = js["schema"]
        else:
            raise ValueError(f"Unsupported response_format.type: {rtype!r}")

    schema = kw.get("json_schema")
    if schema is not None:
        if isinstance(schema, str):
            try:
                parsed = json.loads(schema)
            except ValueError as exc:
                raise ValueError(f"Invalid json_schema JSON string: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("`json_schema` must decode to a JSON object")
        elif not isinstance(schema, dict):
            raise ValueError("`json_schema` must be a JSON Schema object")


class FastQwen4OpenAIAdapter(OpenAIChatAdapter):
    """OpenAI `/v1/chat/completions` adapter for `FastQwen4Engine`."""

    def __init__(
        self,
        engine: Any,
        *,
        model_name: str | None = None,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 8,
    ) -> None:
        super().__init__(
            engine,
            model_name=model_name or getattr(engine, "model_name", "fast-qwen4"),
            owned_by="qwen",
            extra_key="fast_qwen4",
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
            default_whitespace_flexible=None,
            extra_health=lambda eng: {
                "gdn_state_mode": getattr(eng, "gdn_state_mode", "fp32"),
                "kv_mode": getattr(eng, "kv_mode", "auto"),
                "indexer_mode": getattr(eng, "indexer_mode", "auto"),
                "resolved_indexer_mode_b1_8k": (
                    eng.resolve_indexer_mode(8192, b_slots=1)
                    if callable(getattr(eng, "resolve_indexer_mode", None))
                    else resolve_qsa_indexer_mode(
                        getattr(eng, "indexer_mode", "auto"), capacity=8192, b_slots=1
                    )
                ),
                "resolved_indexer_mode_b1_16k": (
                    eng.resolve_indexer_mode(16384, b_slots=1)
                    if callable(getattr(eng, "resolve_indexer_mode", None))
                    else resolve_qsa_indexer_mode(
                        getattr(eng, "indexer_mode", "auto"), capacity=16384, b_slots=1
                    )
                ),
                "resolved_indexer_mode_b1_32k": (
                    eng.resolve_indexer_mode(32768, b_slots=1)
                    if callable(getattr(eng, "resolve_indexer_mode", None))
                    else resolve_qsa_indexer_mode(
                        getattr(eng, "indexer_mode", "auto"), capacity=32768, b_slots=1
                    )
                ),
                "has_mtp": getattr(getattr(eng, "model", None), "mtp", None) is not None,
                "vocab_out": len(getattr(eng, "new_to_old", ())),
            },
        )

    def prepare_chat_kwargs(
        self,
        req: dict[str, Any],
        kw: dict[str, Any],
    ) -> dict[str, Any]:
        _validate_response_format(req, kw)

        raw_tools = extract_request_param(req, "tools", _MISSING, allow_none=True)
        tools = validate_tools_spec(None if raw_tools is _MISSING else raw_tools)
        if tools and kw.get("json_schema") is not None:
            raise ValueError("Cannot combine `tools` with `response_format`/`json_schema`")
        if tools:
            kw["tools"] = tools

        for key in ("max_tokens", "thinking_budget_tokens", "answer_max_tokens"):
            raw_val = extract_request_param(req, key, _MISSING, allow_none=True)
            if isinstance(raw_val, bool):
                raise ValueError(f"`{key}` must be an integer, got boolean")

        temp = float(kw["temperature"])
        top_p = float(kw["top_p"])
        if not math.isfinite(temp) or temp < 0.0 or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise ValueError("Invalid temperature or top_p sampling parameters")

        raw_enable = extract_request_param(req, "enable_thinking", _MISSING, allow_none=True)
        if raw_enable is _MISSING or raw_enable is None:
            eff_raw_enable: bool | None = None
        elif isinstance(raw_enable, bool):
            eff_raw_enable = raw_enable
        else:
            raise ValueError(f"`enable_thinking` must be a boolean, got {raw_enable!r}")

        raw_effort = kw.get("reasoning_effort")
        raw_think_budget = kw.get("thinking_budget_tokens")
        raw_ans_max = kw.get("answer_max_tokens")
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = resolve_thinking_controls(
            enable_thinking=eff_raw_enable,
            reasoning_effort=raw_effort,
            thinking_budget_tokens=raw_think_budget,
            answer_max_tokens=raw_ans_max,
            max_tokens=int(kw["max_tokens"]),
            require_positive_answer=True,
        )
        kw["enable_thinking"] = eff_enable
        kw["reasoning_effort"] = eff_effort
        if eff_think_budget is not None:
            kw["thinking_budget_tokens"] = eff_think_budget
        else:
            kw.pop("thinking_budget_tokens", None)
        if raw_ans_max is not None:
            kw["answer_max_tokens"] = eff_ans_max

        raw_preserve = extract_request_param(req, "preserve_thinking", _MISSING, allow_none=True)
        if raw_preserve is not _MISSING:
            if raw_preserve is not None and not isinstance(raw_preserve, bool):
                raise ValueError(f"`preserve_thinking` must be a boolean, got {raw_preserve!r}")
            kw["preserve_thinking"] = raw_preserve
        return kw


def make_qwen4_handler(
    engine: Any,
    *,
    model_name: str | None = None,
    coalesce_ms: float = 0.0,
    max_batch_size: int = 8,
    adapter: FastQwen4OpenAIAdapter | None = None,
):
    eff_adapter = adapter or FastQwen4OpenAIAdapter(
        engine,
        model_name=model_name,
        coalesce_ms=coalesce_ms,
        max_batch_size=max_batch_size,
    )
    return make_chat_handler(eff_adapter)


class FastQwen4Server(ManagedHTTPServer):
    """Context-managed OpenAI-compatible HTTP inference server for Qwen4."""

    def __init__(
        self,
        engine: Any,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_name: str | None = None,
        *,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 8,
    ) -> None:
        self.engine = engine
        self.adapter = FastQwen4OpenAIAdapter(
            engine,
            model_name=model_name,
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
        )
        super().__init__(make_chat_handler(self.adapter), host=host, port=port)


__all__ = ["FastQwen4OpenAIAdapter", "FastQwen4Server", "make_qwen4_handler"]
