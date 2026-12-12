"""Comprehensive zero-GPU CPU test suite for the unified Full Silicon serving stack:

1. Ollama REST API (`ollama_api.py`): `/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
   `/api/chat` (NDJSON stream & non-stream, `:latest` normalization, JSON Schema `format`,
   `tools` dict-args translation, `think`, multimodal base64 `images` + SSRF guard, `keep_alive`
   preload/TTL/unload), `/api/generate` (`raw` + chat + stream), `/api/embed` + legacy
   `/api/embeddings`, and explicit `501` for `/api/pull|create|push|copy|delete`.
2. OpenAI Responses API (`responses_api.py`): `/v1/responses` (non-stream & typed SSE with
   monotonic `sequence_number`, `instructions`, `text.format` json_schema, `reasoning`, flat
   `tools` + `function_call` + `function_call_output`, `previous_response_id` multi-turn replay,
   `GET`/`DELETE /v1/responses/{id}`, `store=False`, fail-closed unsupported tools).
3. Native Batch APIs (`batch_api.py`): OpenAI `/v1/files` (`multipart/form-data` + content +
   delete) & `/v1/batches` (`/v1/chat/completions`, `/v1/embeddings`, `/v1/completions`,
   `/v1/responses`) + Anthropic `/v1/messages/batches` (`results` JSONL, cancel, delete),
   verifying **true hardware batching** (`generate_batch` / hetero embed call consolidation)
   and zero interference with existing `/v1/messages` + `/v1/messages/count_tokens`.
4. `fast-worker` Bridge (`worker_bridge.py`): `FastWorkerQuiescenceGuard` (strict-bench status
   + legacy GPU `flock` probe -> `429 Retry-After`) and `FastWorkerBatchExecutor` (local &
   remote bundle/artifact dispatch + `execute_batch_chunk_file` + cancellation propagation).
5. `UnifiedModelGateway` + `UmaBudgetCoordinator` + `full-silicon` CLI (`gateway.py`): real
   subprocess-isolated lazy load, UMA-budgeted LRU cross-model eviction, cross-protocol alias
   routing, `fast-worker` `IdleEvictHttpHook` multi-model eviction verification, and zero-MLX
   local discovery.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import fcntl
import http.client
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Iterator
import zlib

import numpy as np
import pytest

from fast_shared.batch_api import BatchManager, parse_multipart_form_data
from fast_shared.gateway import (
    BUILTIN_MODEL_CATALOG,
    ModelSpec,
    UmaBudgetCoordinator,
    UnifiedModelGateway,
    build_parser,
    discover_catalog,
    load_custom_model_specs,
    main as gateway_cli_main,
)
from fast_shared.idle_evict import CapacityExhaustedError, SubprocessIdleEngineManager
from fast_shared.ollama_api import OLLAMA_COMPAT_VERSION, OllamaAPIError, parse_ollama_keep_alive
from fast_shared.responses_api import ResponseStore, ResponsesAPIError
from fast_shared.server import OpenAIChatAdapter, UnifiedOpenAIServer
from fast_shared.worker_bridge import (
    BatchChunkTarget,
    FastWorkerBatchExecutor,
    FastWorkerQuiescenceGuard,
    execute_batch_chunk_file,
    probe_legacy_gpu_flock_busy,
)


# ---------------------------------------------------------------------------
# Helpers & Pure-CPU Mock Engines
# ---------------------------------------------------------------------------


def _make_tiny_png_bytes() -> bytes:
    """Create a valid 1x1 RGB PNG byte sequence without Pillow."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00\xff\x00\x00"
    idat = zlib.compress(raw_scanline)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _http_call(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=15)
    try:
        req_headers = dict(headers or {})
        payload: bytes | None = raw_body
        if json_body is not None:
            payload = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        if payload is not None:
            req_headers.setdefault("Content-Length", str(len(payload)))
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


def _parse_ndjson(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _parse_typed_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = ""
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event: "):
            cur_event = line[len("event: ") :].strip()
        elif line.startswith("data: "):
            payload = json.loads(line[len("data: ") :])
            events.append((cur_event, payload))
    return events


@dataclass
class _MockGenItem:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 24
    completion_tokens: int = 8
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    ttft_ms: float | None = 3.5


@dataclass
class _MockBatchResult:
    items: list[_MockGenItem]
    stats: dict[str, Any] = field(default_factory=dict)


class _RecordingChatEngine:
    """Pure-CPU deterministic chat + multimodal mock engine tracking batch sizes & kwargs."""

    model_name = "mock-chat-v1"
    default_mode = "gpu"
    ane_available = False

    def __init__(self, *, model_name: str = "mock-chat-v1") -> None:
        self.model_name = model_name
        self.batch_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.multimodal_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _build_item(self, prompt: Any, kw: dict[str, Any]) -> _MockGenItem:
        if isinstance(prompt, list):
            last_user = ""
            for m in reversed(prompt):
                if isinstance(m, dict) and m.get("role") in ("user", "tool"):
                    last_user = str(m.get("content") or "")
                    break
            prompt_summary = last_user
        else:
            prompt_summary = str(prompt)

        if kw.get("json_schema") is not None:
            return _MockGenItem(
                text=json.dumps({"ok": True, "echo": prompt_summary}),
                prompt_tokens=20,
                completion_tokens=6,
            )

        tools = kw.get("tools")
        has_tool_reply = isinstance(prompt, list) and any(
            isinstance(m, dict) and m.get("role") == "tool" for m in prompt
        )
        if tools and not has_tool_reply:
            fn_name = tools[0]["function"]["name"]
            return _MockGenItem(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps({"city": "Boston"}),
                        },
                    }
                ],
                prompt_tokens=30,
                completion_tokens=10,
            )

        reasoning = "thinking carefully" if kw.get("enable_thinking") else None
        return _MockGenItem(
            text=f"reply:{prompt_summary}",
            reasoning=reasoning,
            prompt_tokens=18,
            completion_tokens=5,
        )

    def generate_batch(
        self,
        prompts: list[Any],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        json_schema: Any = None,
        tools: Any = None,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        stop: Any = None,
        use_chat_template: bool = True,
        **extra: Any,
    ) -> _MockBatchResult:
        kw = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "json_schema": json_schema,
            "tools": tools,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "stop": stop,
            "use_chat_template": use_chat_template,
            **extra,
        }
        with self._lock:
            self.batch_calls.append({"batch_size": len(prompts), "prompts": prompts, "kw": kw})
        items = [self._build_item(p, kw) for p in prompts]
        return _MockBatchResult(items=items, stats={"batch_size": len(prompts)})

    def generate_multimodal_batch(
        self,
        prompts: list[Any],
        images_batch: list[list[Any]],
        **kw: Any,
    ) -> _MockBatchResult:
        with self._lock:
            self.multimodal_calls.append({"n_prompts": len(prompts), "n_images": [len(x) for x in images_batch]})
        items = [
            _MockGenItem(text=f"saw-{len(imgs)}-image(s)", prompt_tokens=40, completion_tokens=4)
            for imgs in images_batch
        ]
        return _MockBatchResult(items=items, stats={"multimodal": True})

    def generate_chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        json_schema: Any = None,
        tools: Any = None,
        enable_thinking: bool = False,
        **kw: Any,
    ) -> Iterator[dict[str, Any]]:
        full_kw = {"json_schema": json_schema, "tools": tools, "enable_thinking": enable_thinking, **kw}
        with self._lock:
            self.stream_calls.append({"messages": messages, "kw": full_kw})
        item = self._build_item(messages, full_kw)
        if item.reasoning:
            yield {"reasoning": item.reasoning, "prompt_tokens": item.prompt_tokens}
        if item.tool_calls:
            yield {
                "tool_calls": item.tool_calls,
                "prompt_tokens": item.prompt_tokens,
                "completion_tokens": item.completion_tokens,
                "finish_reason": "tool_calls",
            }
            return
        mid = max(1, len(item.text) // 2)
        yield {"delta": item.text[:mid], "prompt_tokens": item.prompt_tokens}
        yield {
            "delta": item.text[mid:],
            "prompt_tokens": item.prompt_tokens,
            "completion_tokens": item.completion_tokens,
            "finish_reason": item.finish_reason,
        }


class _MockEmbeddingTokenizer:
    def encode_batch(self, texts: list[str], *, add_query_prefix: bool = False, max_length: int = 512) -> list[list[int]]:
        _ = (add_query_prefix, max_length)
        return [[1, 2, max(1, len(t))] for t in texts]


class _RecordingEmbeddingEngine:
    model_name = "mock-embed-v1"
    dim = 4
    max_dim = 4
    max_seq_len = 512
    ane_query_max_len = 512
    ane_available = True
    default_mode = "hetero"
    supports_dimensions = True

    def __init__(self, *, model_name: str = "mock-embed-v1") -> None:
        self.model_name = model_name
        self.tokenizer = _MockEmbeddingTokenizer()
        self.corpus_calls: list[int] = []
        self.query_calls: int = 0

    def encode_query(self, toks: list[int], **kwargs: Any) -> np.ndarray:
        _ = kwargs
        self.query_calls += 1
        v = np.array([float(toks[-1]), 1.0, 0.5, 0.25], dtype=np.float32)
        return v / np.linalg.norm(v)

    def encode_corpus(self, tok_lists: list[list[int]], **kwargs: Any) -> np.ndarray:
        _ = kwargs
        self.corpus_calls.append(len(tok_lists))
        rows = []
        for toks in tok_lists:
            v = np.array([float(toks[-1]), 1.0, 0.5, 0.25], dtype=np.float32)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# 1. Ollama REST API Tests
# ---------------------------------------------------------------------------


def test_parse_ollama_keep_alive_variants() -> None:
    assert parse_ollama_keep_alive(None) == ("unchanged", None)
    assert parse_ollama_keep_alive(0) == ("unload", 0.0)
    assert parse_ollama_keep_alive("0") == ("unload", 0.0)
    assert parse_ollama_keep_alive("0s") == ("unload", 0.0)
    assert parse_ollama_keep_alive(-1) == ("forever", None)
    assert parse_ollama_keep_alive("-5m") == ("forever", None)
    assert parse_ollama_keep_alive(45) == ("ttl", 45.0)
    assert parse_ollama_keep_alive("5m") == ("ttl", 300.0)
    assert parse_ollama_keep_alive("1h30m") == ("ttl", 5400.0)
    assert parse_ollama_keep_alive("250ms") == ("ttl", pytest.approx(0.25))
    with pytest.raises(OllamaAPIError):
        parse_ollama_keep_alive(True)
    with pytest.raises(OllamaAPIError):
        parse_ollama_keep_alive("bogus-duration")


def test_ollama_api_end_to_end_chat_generate_embed_tools_vision_and_501() -> None:
    chat_eng = _RecordingChatEngine(model_name="gemma4")
    emb_eng = _RecordingEmbeddingEngine(model_name="bge-small")
    adapter = OpenAIChatAdapter(chat_eng, model_name="gemma4", default_whitespace_flexible=None)

    with UnifiedOpenAIServer(
        chat_engines={"gemma4": adapter},
        embedding_engines={"bge-small": emb_eng},
        default_chat_model="gemma4",
        default_embedding_model="bge-small",
        model_aliases={"gemma-4-e2b": "gemma4", "fast-bge-small": "bge-small"},
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    ) as srv:
        # Root health (GET & HEAD)
        st, hdrs, raw = _http_call(srv.host, srv.port, "GET", "/")
        assert st == 200 and raw == b"Ollama is running"
        assert "text/plain" in hdrs["content-type"]

        st, _, raw = _http_call(srv.host, srv.port, "HEAD", "/")
        assert st == 200 and raw == b""

        # /api/version, /api/tags, /api/ps, /api/show
        st, _, raw = _http_call(srv.host, srv.port, "GET", "/api/version")
        assert st == 200
        assert json.loads(raw)["version"] == OLLAMA_COMPAT_VERSION

        st, _, raw = _http_call(srv.host, srv.port, "GET", "/api/tags")
        assert st == 200
        tag_names = {m["name"] for m in json.loads(raw)["models"]}
        assert {"gemma4:latest", "bge-small:latest"} <= tag_names

        st, _, raw = _http_call(srv.host, srv.port, "GET", "/api/ps")
        assert st == 200
        assert len(json.loads(raw)["models"]) == 2

        st, _, raw = _http_call(srv.host, srv.port, "POST", "/api/show", json_body={"model": "gemma4:latest"})
        assert st == 200
        show_pl = json.loads(raw)
        assert "completion" in show_pl["capabilities"]
        assert "vision" in show_pl["capabilities"]

        # /api/chat streaming NDJSON (default stream=True) with :latest suffix and think=True
        st, hdrs, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "gemma4:latest",
                "messages": [{"role": "user", "content": "hello world"}],
                "think": True,
                "options": {"temperature": 0.2, "num_predict": 32},
            },
        )
        assert st == 200
        assert "application/x-ndjson" in hdrs["content-type"]
        frames = _parse_ndjson(raw)
        assert frames[-1]["done"] is True
        assert frames[-1]["done_reason"] == "stop"
        full_content = "".join(f["message"].get("content", "") for f in frames)
        full_thinking = "".join(f["message"].get("thinking", "") for f in frames)
        assert full_content == "reply:hello world"
        assert full_thinking == "thinking carefully"

        # /api/chat non-streaming with JSON Schema `format` -> reaches engine `json_schema`
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "gemma-4-e2b",
                "stream": False,
                "format": schema,
                "messages": [{"role": "user", "content": "extract"}],
            },
        )
        assert st == 200
        pl = json.loads(raw)
        assert pl["done"] is True
        assert json.loads(pl["message"]["content"]) == {"ok": True, "echo": "extract"}
        assert chat_eng.batch_calls[-1]["kw"]["json_schema"] == schema

        # /api/chat with `tools` -> Ollama returns `function.arguments` as JSON dict!
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "gemma4",
                "stream": False,
                "messages": [{"role": "user", "content": "weather in Boston?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Fetch weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
            },
        )
        assert st == 200
        pl = json.loads(raw)
        tcs = pl["message"]["tool_calls"]
        assert len(tcs) == 1
        assert tcs[0]["function"]["name"] == "get_weather"
        assert tcs[0]["function"]["arguments"] == {"city": "Boston"}

        # /api/chat multimodal base64 image + SSRF URL rejection
        png_b64 = base64.b64encode(_make_tiny_png_bytes()).decode("ascii")
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "gemma4",
                "stream": False,
                "messages": [{"role": "user", "content": "describe", "images": [png_b64]}],
            },
        )
        assert st == 200
        assert json.loads(raw)["message"]["content"] == "saw-1-image(s)"

        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "gemma4",
                "stream": False,
                "messages": [{"role": "user", "content": "ssrf", "images": ["http://169.254.169.254/latest"]}],
            },
        )
        assert st == 400

        # /api/generate (streaming + raw=True non-streaming)
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/generate",
            json_body={"model": "gemma4", "prompt": "ping", "system": "be brief"},
        )
        assert st == 200
        g_frames = _parse_ndjson(raw)
        assert g_frames[-1]["done"] is True
        assert "".join(f.get("response", "") for f in g_frames) == "reply:ping"

        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/generate",
            json_body={"model": "gemma4", "prompt": "raw_prompt", "raw": True, "stream": False},
        )
        assert st == 200
        assert json.loads(raw)["response"] == "reply:raw_prompt"

        # /api/embed (batched array + Matryoshka dimensions) & legacy /api/embeddings
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/embed",
            json_body={"model": "bge-small:latest", "input": ["alpha", "beta", "gamma"], "dimensions": 2},
        )
        assert st == 200
        emb_pl = json.loads(raw)
        assert len(emb_pl["embeddings"]) == 3
        assert len(emb_pl["embeddings"][0]) == 2
        assert emb_eng.corpus_calls[-1] == 3

        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/embeddings",
            json_body={"model": "fast-bge-small", "prompt": "single query"},
        )
        assert st == 200
        assert len(json.loads(raw)["embedding"]) == 4

        # Unsupported registry mutations -> 501
        for path in ("/api/pull", "/api/create", "/api/push", "/api/copy"):
            st, _, raw = _http_call(srv.host, srv.port, "POST", path, json_body={"model": "gemma4"})
            assert st == 501 and "setup-weights" in json.loads(raw)["error"]
        st, _, _ = _http_call(srv.host, srv.port, "DELETE", "/api/delete", json_body={"model": "gemma4"})
        assert st == 501


# ---------------------------------------------------------------------------
# 2. OpenAI Responses API Tests
# ---------------------------------------------------------------------------


def test_openai_responses_api_streaming_tools_schema_and_previous_response_id() -> None:
    chat_eng = _RecordingChatEngine(model_name="qwen4")
    adapter = OpenAIChatAdapter(chat_eng, model_name="qwen4", default_whitespace_flexible=None)

    with UnifiedOpenAIServer(
        chat_engines={"qwen4": adapter},
        default_chat_model="qwen4",
        model_aliases={"qwen4-35b": "qwen4"},
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    ) as srv:
        # Turn 1: non-streaming with instructions + reasoning + store=True
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4-35b",
                "instructions": "You are terse.",
                "input": "hello turn 1",
                "reasoning": {"effort": "medium"},
                "max_output_tokens": 64,
            },
        )
        assert st == 200
        r1 = json.loads(raw)
        assert r1["object"] == "response"
        assert r1["status"] == "completed"
        assert r1["output_text"] == "reply:hello turn 1"
        assert [item["type"] for item in r1["output"]] == ["reasoning", "message"]
        assert r1["usage"]["total_tokens"] == r1["usage"]["input_tokens"] + r1["usage"]["output_tokens"]
        r1_id = r1["id"]

        # GET /v1/responses/{id}
        st, _, raw = _http_call(srv.host, srv.port, "GET", f"/v1/responses/{r1_id}")
        assert st == 200 and json.loads(raw)["id"] == r1_id

        # Turn 2: chain via previous_response_id -> replays Turn 1 messages!
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "previous_response_id": r1_id,
                "input": "follow up turn 2",
            },
        )
        assert st == 200
        r2 = json.loads(raw)
        assert r2["previous_response_id"] == r1_id
        # Verify prior user + assistant turns were replayed into the engine
        sent_msgs = chat_eng.batch_calls[-1]["prompts"][0]
        assert len(sent_msgs) == 3
        assert sent_msgs[0] == {"role": "user", "content": "hello turn 1"}
        assert sent_msgs[1]["role"] == "assistant"
        assert sent_msgs[2] == {"role": "user", "content": "follow up turn 2"}

        # DELETE /v1/responses/{id} -> subsequent GET returns 404
        st, _, raw = _http_call(srv.host, srv.port, "DELETE", f"/v1/responses/{r1_id}")
        assert st == 200 and json.loads(raw)["deleted"] is True
        st, _, _ = _http_call(srv.host, srv.port, "GET", f"/v1/responses/{r1_id}")
        assert st == 404

        # Structured output (`text.format` json_schema -> engine `json_schema`)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "input": "json please",
                "text": {"format": {"type": "json_schema", "name": "res", "schema": schema, "strict": True}},
                "store": False,
            },
        )
        assert st == 200
        r_js = json.loads(raw)
        assert json.loads(r_js["output_text"]) == {"ok": True, "echo": "json please"}
        # store=False -> not persisted
        st, _, _ = _http_call(srv.host, srv.port, "GET", f"/v1/responses/{r_js['id']}")
        assert st == 404

        # Typed SSE streaming (`stream: true`) with reasoning + text deltas
        st, hdrs, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "input": "stream me",
                "reasoning": {"effort": "high"},
                "stream": True,
            },
        )
        assert st == 200
        assert "text/event-stream" in hdrs["content-type"]
        evs = _parse_typed_sse(raw)
        ev_names = [name for name, _ in evs]
        assert ev_names[0] == "response.created"
        assert ev_names[1] == "response.in_progress"
        assert "response.reasoning_summary_text.delta" in ev_names
        assert "response.output_text.delta" in ev_names
        assert ev_names[-1] == "response.completed"
        seqs = [d["sequence_number"] for _, d in evs]
        assert seqs == list(range(len(seqs)))
        final_resp = evs[-1][1]["response"]
        assert final_resp["output_text"] == "reply:stream me"

        # Flat Responses tool calling + function_call_output replay + streaming tool events
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "input": "weather?",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "Weather lookup",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ],
            },
        )
        assert st == 200
        tc_evs = _parse_typed_sse(raw)
        tc_names = [n for n, _ in tc_evs]
        assert "response.function_call_arguments.delta" in tc_names
        assert "response.function_call_arguments.done" in tc_names
        fc_resp = tc_evs[-1][1]["response"]
        fc_item = next(o for o in fc_resp["output"] if o["type"] == "function_call")
        assert fc_item["name"] == "get_weather"
        assert json.loads(fc_item["arguments"]) == {"city": "Boston"}

        # Turn with function_call_output chained via previous_response_id
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "previous_response_id": fc_resp["id"],
                "input": [
                    {"type": "function_call_output", "call_id": fc_item["call_id"], "output": '{"temp_f": 62}'}
                ],
            },
        )
        assert st == 200
        assert '{"temp_f": 62}' in json.loads(raw)["output_text"]

        # Unsupported cloud tool -> fail-closed 400
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/responses",
            json_body={
                "model": "qwen4",
                "input": "search web",
                "tools": [{"type": "web_search_preview"}],
            },
        )
        assert st == 400 and "web_search_preview" in json.loads(raw)["error"]["message"]


# ---------------------------------------------------------------------------
# 3. OpenAI Files + Batches & Anthropic Message Batches (True Hardware Batching)
# ---------------------------------------------------------------------------


def _build_multipart(boundary: str, fields: dict[str, str], filename: str, content: bytes) -> bytes:
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/jsonl\r\n\r\n".encode("utf-8")
        + content
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)


def _poll_until(fn: Any, *, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        val = fn()
        if val is not None:
            return val
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out polling batch completion")
        time.sleep(0.02)


def test_openai_and_anthropic_native_batches_use_true_hardware_batching() -> None:
    chat_eng = _RecordingChatEngine(model_name="gemma4")
    emb_eng = _RecordingEmbeddingEngine(model_name="bge-small")
    adapter = OpenAIChatAdapter(chat_eng, model_name="gemma4", default_whitespace_flexible=None)

    with UnifiedOpenAIServer(
        chat_engines={"gemma4": adapter},
        embedding_engines={"bge-small": emb_eng},
        default_chat_model="gemma4",
        default_embedding_model="bge-small",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    ) as srv:
        # 1) OpenAI /v1/files multipart upload + /v1/batches (/v1/chat/completions)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        jsonl_lines = [
            json.dumps(
                {
                    "custom_id": f"doc-{i}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gemma4",
                        "messages": [{"role": "user", "content": f"item {i}"}],
                        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
                        "max_tokens": 32,
                    },
                }
            )
            for i in range(6)
        ]
        # Add 1 bad-model item to verify partial error isolation into error_file_id
        jsonl_lines.append(
            json.dumps(
                {
                    "custom_id": "bad-model-doc",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {"model": "nonexistent", "messages": [{"role": "user", "content": "x"}]},
                }
            )
        )
        boundary = "----FullSiliconTestBoundary123"
        mp_body = _build_multipart(boundary, {"purpose": "batch"}, "jobs.jsonl", ("\n".join(jsonl_lines) + "\n").encode())
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/files",
            raw_body=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert st == 200
        file_obj = json.loads(raw)
        fid = file_obj["id"]
        assert file_obj["purpose"] == "batch"

        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/batches",
            json_body={"input_file_id": fid, "endpoint": "/v1/chat/completions", "completion_window": "24h"},
        )
        assert st == 200
        batch_id = json.loads(raw)["id"]

        done_batch = _poll_until(
            lambda: (
                b
                if (b := json.loads(_http_call(srv.host, srv.port, "GET", f"/v1/batches/{batch_id}")[2]))["status"]
                in ("completed", "failed", "cancelled")
                else None
            )
        )
        assert done_batch["status"] == "completed"
        st, _, raw = _http_call(srv.host, srv.port, "POST", f"/batches/{batch_id}/cancel")
        assert st == 200 and json.loads(raw)["status"] == "completed"
        assert done_batch["request_counts"] == {"total": 7, "completed": 6, "failed": 1}
        assert done_batch["output_file_id"] is not None
        assert done_batch["error_file_id"] is not None

        # TRUE HARDWARE BATCHING CHECK: all 6 compatible items ran in 1 single generate_batch(B=6) call!
        assert len(chat_eng.batch_calls) == 1
        assert chat_eng.batch_calls[0]["batch_size"] == 6

        st, _, out_raw = _http_call(srv.host, srv.port, "GET", f"/v1/files/{done_batch['output_file_id']}/content")
        assert st == 200
        out_rows = _parse_ndjson(out_raw)
        assert [r["custom_id"] for r in out_rows] == [f"doc-{i}" for i in range(6)]
        assert json.loads(out_rows[2]["response"]["body"]["choices"][0]["message"]["content"]) == {
            "ok": True,
            "echo": "item 2",
        }

        st, _, err_raw = _http_call(srv.host, srv.port, "GET", f"/v1/files/{done_batch['error_file_id']}/content")
        assert st == 200
        err_rows = _parse_ndjson(err_raw)
        assert len(err_rows) == 1 and err_rows[0]["custom_id"] == "bad-model-doc"
        assert err_rows[0]["response"]["status_code"] == 404

        # 2) OpenAI /v1/batches for /v1/embeddings -> flattened into 1 single hetero encode_corpus call!
        emb_jsonl = "\n".join(
            json.dumps(
                {
                    "custom_id": f"e-{i}",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {"model": "bge-small", "input": [f"text {i}a", f"text {i}b"]},
                }
            )
            for i in range(4)
        ) + "\n"
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/files",
            json_body={"purpose": "batch", "filename": "emb.jsonl", "content": emb_jsonl},
        )
        assert st == 200
        emb_fid = json.loads(raw)["id"]
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/batches",
            json_body={"input_file_id": emb_fid, "endpoint": "/v1/embeddings", "completion_window": "24h"},
        )
        assert st == 200
        ebid = json.loads(raw)["id"]
        done_eb = _poll_until(
            lambda: (
                b
                if (b := json.loads(_http_call(srv.host, srv.port, "GET", f"/v1/batches/{ebid}")[2]))["status"]
                == "completed"
                else None
            )
        )
        assert done_eb["request_counts"] == {"total": 4, "completed": 4, "failed": 0}
        # 4 items * 2 texts = 8 texts executed in ONE single encode_corpus(8) call!
        assert emb_eng.corpus_calls == [8]

        # 3) OpenAI /v1/batches for /v1/responses -> batched into 1 generate_batch call!
        chat_eng.batch_calls.clear()
        resp_jsonl = "\n".join(
            json.dumps(
                {
                    "custom_id": f"r-{i}",
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {"model": "gemma4", "input": f"resp {i}", "max_output_tokens": 32},
                }
            )
            for i in range(3)
        ) + "\n"
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/files",
            json_body={"purpose": "batch", "filename": "resp.jsonl", "content": resp_jsonl},
        )
        rfid = json.loads(raw)["id"]
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/batches",
            json_body={"input_file_id": rfid, "endpoint": "/v1/responses", "completion_window": "24h"},
        )
        assert st == 200
        rbid = json.loads(raw)["id"]
        done_rb = _poll_until(
            lambda: (
                b
                if (b := json.loads(_http_call(srv.host, srv.port, "GET", f"/v1/batches/{rbid}")[2]))["status"]
                == "completed"
                else None
            )
        )
        assert len(chat_eng.batch_calls) == 1 and chat_eng.batch_calls[0]["batch_size"] == 3
        _, _, r_out = _http_call(srv.host, srv.port, "GET", f"/v1/files/{done_rb['output_file_id']}/content")
        r_rows = _parse_ndjson(r_out)
        assert r_rows[1]["response"]["body"]["object"] == "response"
        assert r_rows[1]["response"]["body"]["output_text"] == "reply:resp 1"

        # 4) Anthropic /v1/messages/batches (true hardware batching + intact /v1/messages)
        chat_eng.batch_calls.clear()
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages/batches",
            json_body={
                "requests": [
                    {
                        "custom_id": f"anth_{i}",
                        "params": {
                            "model": "gemma4",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": f"anthropic item {i}"}],
                        },
                    }
                    for i in range(4)
                ]
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert st == 200
        anth_batch = json.loads(raw)
        assert anth_batch["type"] == "message_batch"
        abid = anth_batch["id"]

        done_ab = _poll_until(
            lambda: (
                b
                if (b := json.loads(_http_call(srv.host, srv.port, "GET", f"/v1/messages/batches/{abid}")[2]))[
                    "processing_status"
                ]
                == "ended"
                else None
            )
        )
        st, _, raw = _http_call(srv.host, srv.port, "POST", f"/messages/batches/{abid}/cancel")
        assert st == 200 and json.loads(raw)["processing_status"] == "ended"
        assert done_ab["request_counts"]["succeeded"] == 4
        assert done_ab["request_counts"]["errored"] == 0
        assert done_ab["results_url"].endswith(f"/v1/messages/batches/{abid}/results")
        # All 4 Anthropic items batched into ONE generate_batch(B=4) call!
        assert len(chat_eng.batch_calls) == 1 and chat_eng.batch_calls[0]["batch_size"] == 4

        st, hdrs, raw = _http_call(srv.host, srv.port, "GET", f"/v1/messages/batches/{abid}/results")
        assert st == 200
        assert "application/x-jsonl" in hdrs["content-type"]
        a_rows = _parse_ndjson(raw)
        assert [r["custom_id"] for r in a_rows] == [f"anth_{i}" for i in range(4)]
        assert a_rows[0]["result"]["type"] == "succeeded"
        assert a_rows[0]["result"]["message"]["type"] == "message"
        assert a_rows[0]["result"]["message"]["content"][0]["text"] == "reply:anthropic item 0"

        # Existing Anthropic /v1/messages still routes cleanly alongside /v1/messages/batches!
        st, _, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            json_body={
                "model": "gemma4",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "direct anthropic"}],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert st == 200
        assert json.loads(raw)["content"][0]["text"] == "reply:direct anthropic"

        # Delete completed Anthropic batch & OpenAI file
        st, _, raw = _http_call(srv.host, srv.port, "DELETE", f"/v1/messages/batches/{abid}")
        assert st == 200 and json.loads(raw)["type"] == "message_batch_deleted"
        st, _, raw = _http_call(srv.host, srv.port, "DELETE", f"/v1/files/{fid}")
        assert st == 200 and json.loads(raw)["deleted"] is True


# ---------------------------------------------------------------------------
# 4. fast-worker Quiescence Guard & Batch Executor Tests
# ---------------------------------------------------------------------------


def test_fast_worker_quiescence_guard_blocks_on_strict_bench_and_flock(tmp_path: Path) -> None:
    # A) Strict benchmark in cluster status blocks GPU spawns with 429, allows non-GPU spawns
    fake_status: dict[str, Any] = {
        "nodes": [{"node_id": "mac-1", "telemetry": {"burden_state": "reserving_strict"}}],
        "jobs": [],
    }
    guard = FastWorkerQuiescenceGuard(
        enabled=True,
        check_legacy_gpu_flock=False,
        cache_ttl_sec=0.0,
        status_reader=lambda: fake_status,
    )
    with pytest.raises(CapacityExhaustedError) as exc_info:
        guard.assert_spawn_allowed("qwen4", uses_gpu=True)
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_sec >= 1
    # Non-GPU model is not blocked
    guard.assert_spawn_allowed("bge-cpu", uses_gpu=False)

    # Clear strict burden -> spawn succeeds
    fake_status["nodes"][0]["telemetry"]["burden_state"] = "idle"
    guard.assert_spawn_allowed("qwen4", uses_gpu=True)

    # Active exclusive_bench job blocks GPU spawn
    fake_status["jobs"] = [
        {"job_id": "j-bench-1", "state": "RUNNING", "spec": {"quiesce": "strict", "workload_class": "exclusive_bench"}}
    ]
    with pytest.raises(CapacityExhaustedError):
        guard.assert_spawn_allowed("gemma4", uses_gpu=True)

    # B) Legacy GPU flock probe detects actively held lock file and clears on unlock
    lock_file = tmp_path / "m4_gpu_validation.lock"
    lock_file.write_text("", encoding="utf-8")
    assert probe_legacy_gpu_flock_busy((str(lock_file),)) is None

    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert probe_legacy_gpu_flock_busy((str(lock_file),)) == "m4_gpu_validation.lock"
        flock_guard = FastWorkerQuiescenceGuard(
            enabled=True,
            check_legacy_gpu_flock=True,
            gpu_lock_paths=(str(lock_file),),
            cache_ttl_sec=0.0,
            status_reader=lambda: None,
        )
        with pytest.raises(CapacityExhaustedError):
            flock_guard.assert_spawn_allowed("gemma4", uses_gpu=True)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert probe_legacy_gpu_flock_busy((str(lock_file),)) is None


def _write_mock_worker_module(tmp_path: Path) -> str:
    mod_name = f"_mock_gateway_worker_{os.getpid()}_{time.time_ns()}"
    mod_file = tmp_path / f"{mod_name}.py"
    mod_file.write_text(
        """
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class _Item:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 12
    completion_tokens: int = 4
    reasoning: str | None = None
    tool_calls: list | None = None
    ttft_ms: float = 1.0

@dataclass
class _BatchRes:
    items: list
    stats: dict = field(default_factory=dict)

class MockChatWorker:
    ane_available = False
    default_mode = "gpu"
    def __init__(self, model_name: str = "mock-chat") -> None:
        self.model_name = model_name
    def generate_batch(self, prompts, **kwargs):
        out = []
        for p in prompts:
            if isinstance(p, list):
                txt = str(p[-1].get("content", ""))
            else:
                txt = str(p)
            out.append(_Item(text=f"{self.model_name}:{txt}"))
        return _BatchRes(items=out, stats={"worker": self.model_name, "batch_size": len(prompts)})
    def generate_chat_stream(self, messages, **kwargs):
        txt = str(messages[-1].get("content", "")) if isinstance(messages, list) else str(messages)
        yield {"delta": f"{self.model_name}:", "prompt_tokens": 10}
        yield {"delta": txt, "prompt_tokens": 10, "completion_tokens": 4, "finish_reason": "stop"}
    def generate_multimodal_batch(self, prompts, images_batch, **kwargs):
        out = [_Item(text=f"{self.model_name}:mm:{len(imgs)}") for imgs in images_batch]
        return _BatchRes(items=out, stats={"multimodal": True})
    def close(self) -> None:
        pass

class StrictSignatureChatWorker:
    # Mimics real FastGemma4Engine/FastGptOssEngine without **kwargs or native tools.
    ane_available = False
    default_mode = "gpu"
    def __init__(self, model_name: str = "strict-chat") -> None:
        self.model_name = model_name
    def generate_batch(self, prompts, *, max_tokens: int = 128, temperature: float = 0.0):
        out = []
        for p in prompts:
            has_tool_sys = isinstance(p, list) and any("Available tools" in str(m.get("content", "")) for m in p)
            out.append(_Item(text=f"strict:tools={has_tool_sys}:max={max_tokens}"))
        return _BatchRes(items=out, stats={"strict": True})
    def close(self) -> None:
        pass

class _Tok:
    def encode_batch(self, texts, *, add_query_prefix=False, max_length=512):
        return [[1, max(1, len(t))] for t in texts]

class MockEmbedWorker:
    dim = 4
    max_dim = 4
    max_seq_len = 512
    ane_query_max_len = 512
    ane_available = True
    default_mode = "hetero"
    supports_dimensions = True
    def __init__(self, model_name: str = "mock-embed") -> None:
        self.model_name = model_name
        self.tokenizer = _Tok()
    def encode_query(self, toks, **kwargs):
        v = np.array([float(toks[-1]), 1.0, 0.0, 0.0], dtype=np.float32)
        return v / np.linalg.norm(v)
    def encode_corpus(self, tok_lists, **kwargs):
        return np.stack([self.encode_query(t) for t in tok_lists], axis=0)
    def close(self) -> None:
        pass
""",
        encoding="utf-8",
    )
    return mod_name


def test_fast_worker_batch_executor_local_and_remote_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod_name = _write_mock_worker_module(tmp_path)
    prev_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (os.pathsep + prev_pp if prev_pp else ""))
    monkeypatch.syspath_prepend(str(tmp_path))

    # A) Direct chunk runner (`execute_batch_chunk_file`) for chat & embeddings
    in_chat = tmp_path / "in_chat.json"
    out_chat = tmp_path / "out_chat.json"
    in_chat.write_text(
        json.dumps(
            {
                "kind": "chat",
                "factory": f"{mod_name}:MockChatWorker",
                "factory_kwargs": {"model_name": "fw-gemma"},
                "model_name": "fw-gemma",
                "prompts": [[{"role": "user", "content": "one"}], [{"role": "user", "content": "two"}]],
                "gen_kwargs": {"max_tokens": 16},
            }
        ),
        encoding="utf-8",
    )
    assert execute_batch_chunk_file(in_chat, out_chat) == 0
    chat_res = json.loads(out_chat.read_text(encoding="utf-8"))
    assert [it["text"] for it in chat_res["items"]] == ["fw-gemma:one", "fw-gemma:two"]

    # B) FastWorkerBatchExecutor wired into BatchManager with a mock coordinator client (remote bundle + artifact flow)
    class _FakeFastWorkerClient:
        base_url = "http://192.0.2.10:7842"

        def __init__(self) -> None:
            self.bundles: dict[str, bytes] = {}
            self.artifacts: dict[tuple[str, str], bytes] = {}
            self.jobs: dict[str, Any] = {}
            self.submitted_specs: list[Any] = []

        def upload_bundle(self, data: bytes, *, sha256: str) -> dict[str, Any]:
            bid = f"bnd_{len(self.bundles) + 1}"
            self.bundles[bid] = data
            return {"bundle_id": bid, "sha256": sha256}

        def submit_job(self, spec: Any) -> Any:
            import io
            import tarfile
            from types import SimpleNamespace

            jid = f"fwjob_{len(self.jobs) + 1}"
            self.submitted_specs.append(spec)
            # Extract uploaded bundle into temp dir and execute chunk locally to simulate remote agent
            run_dir = tmp_path / f"remote_{jid}"
            run_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(self.bundles[spec.bundle_id]), mode="r:gz") as tf:
                tf.extractall(run_dir, filter="data")
            execute_batch_chunk_file(run_dir / "chunk_in.json", run_dir / "chunk_out.json")
            self.artifacts[(jid, "chunk_out.json")] = (run_dir / "chunk_out.json").read_bytes()
            rec = SimpleNamespace(job_id=jid, state="SUCCEEDED", error=None, result_summary="ok")
            self.jobs[jid] = rec
            return rec

        def get_job(self, job_id: str) -> Any:
            return self.jobs[job_id]

        def download_artifact(self, job_id: str, name: str) -> bytes:
            return self.artifacts[(job_id, name)]

        def cancel_job(self, job_id: str, *, reason: str | None = None) -> Any:
            return self.jobs[job_id]

    fake_client = _FakeFastWorkerClient()
    fw_exec = FastWorkerBatchExecutor(mode="fast-worker", client_override=fake_client, is_remote_override=True)
    target = BatchChunkTarget(
        factory=f"{mod_name}:MockChatWorker",
        factory_kwargs={"model_name": "fw-remote-qwen"},
        approx_ram_gb=4.0,
        profile="gpu",
        require={"has_nax": True},
    )
    local_dummy = _RecordingChatEngine(model_name="qwen3")
    mgr = BatchManager(
        chat_engines={"qwen3": local_dummy},
        default_chat_model="qwen3",
        fast_worker_executor=fw_exec,
        model_batch_targets={"qwen3": target},
    )
    try:
        job = mgr.create_anthropic_batch(
            {
                "requests": [
                    {
                        "custom_id": f"r{i}",
                        "params": {"model": "qwen3", "max_tokens": 16, "messages": [{"role": "user", "content": f"hi {i}"}]},
                    }
                    for i in range(3)
                ]
            }
        )
        _poll_until(lambda: job if job.processing_status == "ended" else None)
        assert job.succeeded_count == 3
        assert len(job.fast_worker_job_ids) == 1
        assert len(local_dummy.batch_calls) == 0  # Proves chunk ran via fast-worker, not local thread!
        assert fake_client.submitted_specs[0].sync_mode == "bundle"
        assert fake_client.submitted_specs[0].require == {"has_nax": True}
        st_res, raw_res = mgr.read_anthropic_results_bytes(job.batch_id)
        assert st_res == "ready" and raw_res is not None
        rows = _parse_ndjson(raw_res)
        assert [r["result"]["message"]["content"][0]["text"] for r in rows] == [
            "fw-remote-qwen:hi 0",
            "fw-remote-qwen:hi 1",
            "fw-remote-qwen:hi 2",
        ]
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# 5. UnifiedModelGateway: Lazy Spawn, UMA LRU Swap, Multi-Protocol & fast-worker Evict Hook
# ---------------------------------------------------------------------------


def test_local_batch_pins_node_and_cleans_input_on_submit_failure(tmp_path: Path) -> None:
    info = {"node_id": "local-mac", "instance_id": "local-instance"}
    (tmp_path / "daemon.json").write_text(json.dumps(info))

    class RejectSubmission:
        base_url = "http://127.0.0.1:7842"

        def health(self):
            return info

        def submit_job(self, spec):
            assert spec.sync_mode == "none"
            assert spec.require == {"node_id": "local-mac", "has_nax": True}
            raise RuntimeError("queue unavailable")

    executor = FastWorkerBatchExecutor(client_override=RejectSubmission(), state_dir=tmp_path)
    with pytest.raises(RuntimeError, match="queue unavailable"):
        executor.run_chunk(
            batch_id="test", model_id="test",
            target=BatchChunkTarget(factory="test:factory", factory_kwargs={}, require={"has_nax": True}),
            chunk_payload={}, work_dir=tmp_path, cancel_event=threading.Event(),
        )
    assert not list(tmp_path.glob("fw_chunk_*"))


def test_unified_gateway_lazy_spawn_uma_lru_swap_and_fast_worker_evict_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_worker.eviction import IdleEvictHttpHook

    mod_name = _write_mock_worker_module(tmp_path)
    prev_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (os.pathsep + prev_pp if prev_pp else ""))
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(tmp_path / "fw_state"))

    specs = [
        ModelSpec(
            model_id="chat-a",
            kind="chat",
            package=mod_name,
            factory=f"{mod_name}:MockChatWorker",
            factory_kwargs={"model_name": "chat-a"},
            aliases=("alpha",),
            approx_ram_gb=6.0,
        ),
        ModelSpec(
            model_id="chat-b",
            kind="chat",
            package=mod_name,
            factory=f"{mod_name}:MockChatWorker",
            factory_kwargs={"model_name": "chat-b"},
            aliases=("beta",),
            approx_ram_gb=6.0,
        ),
        ModelSpec(
            model_id="embed-a",
            kind="embedding",
            package=mod_name,
            factory=f"{mod_name}:MockEmbedWorker",
            factory_kwargs={"model_name": "embed-a"},
            aliases=("emb-alias",),
            approx_ram_gb=0.5,
        ),
    ]

    strict_flag = {"busy": False}
    guard = FastWorkerQuiescenceGuard(
        enabled=True,
        check_legacy_gpu_flock=False,
        cache_ttl_sec=0.0,
        status_reader=lambda: (
            {"nodes": [{"node_id": "local", "telemetry": {"burden_state": "reserving_strict"}}], "jobs": []}
            if strict_flag["busy"]
            else {"nodes": [{"node_id": "local", "telemetry": {"burden_state": "idle"}}], "jobs": []}
        ),
    )

    # Set max_loaded_models=1 so loading chat-b MUST LRU-evict chat-a first!
    with UnifiedModelGateway(
        specs,
        host="127.0.0.1",
        port=0,
        idle_unload_sec=120.0,
        max_loaded_models=1,
        batch_executor="local",
        quiescence_guard=guard,
        include_agx_telemetry=False,
    ) as gw:
        # Initially 0 models loaded in /api/ps
        st, _, raw = _http_call(gw.host, gw.port, "GET", "/api/ps")
        assert st == 200 and json.loads(raw)["models"] == []

        # 1) Call chat-a via Ollama /api/chat with :latest suffix -> lazy spawns chat-a
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/api/chat",
            json_body={"model": "chat-a:latest", "stream": False, "messages": [{"role": "user", "content": "hi A"}]},
        )
        assert st == 200
        assert json.loads(raw)["message"]["content"] == "chat-a:hi A"
        assert gw.managers["chat-a"].is_loaded is True
        assert gw.managers["chat-b"].is_loaded is False

        # /api/ps now shows chat-a loaded
        st, _, raw = _http_call(gw.host, gw.port, "GET", "/api/ps")
        assert [m["name"] for m in json.loads(raw)["models"]] == ["chat-a:latest"]

        # 2) Call chat-b via OpenAI /v1/responses using alias "beta" -> LRU evicts chat-a BEFORE spawning chat-b!
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/v1/responses",
            json_body={"model": "beta", "input": "hi B"},
        )
        assert st == 200
        assert json.loads(raw)["output_text"] == "chat-b:hi B"
        assert gw.coordinator.lru_evictions_total >= 1
        assert gw.managers["chat-a"].is_loaded is False
        assert gw.managers["chat-b"].is_loaded is True

        # 3) Call chat-b via Anthropic /v1/messages -> reuses warm subprocess (spawn_count stays 1!)
        prev_spawns = gw.managers["chat-b"].spawn_count
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/v1/messages",
            json_body={"model": "chat-b", "max_tokens": 16, "messages": [{"role": "user", "content": "hi anth"}]},
            headers={"anthropic-version": "2023-06-01"},
        )
        assert st == 200
        assert json.loads(raw)["content"][0]["text"] == "chat-b:hi anth"
        assert gw.managers["chat-b"].spawn_count == prev_spawns

        # 4) Ollama keep_alive=0 immediately unloads chat-b!
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/api/chat",
            json_body={"model": "chat-b", "messages": [], "keep_alive": 0, "stream": False},
        )
        assert st == 200 and json.loads(raw)["done_reason"] == "unload"
        assert gw.managers["chat-b"].is_loaded is False

        # 5) Warm embed-a via /api/embed, then verify fast-worker's real IdleEvictHttpHook evicts it cleanly!
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/api/embed",
            json_body={"model": "emb-alias", "input": ["vec1", "vec2"]},
        )
        assert st == 200 and len(json.loads(raw)["embeddings"]) == 2
        assert gw.managers["embed-a"].is_loaded is True

        hook = IdleEvictHttpHook(http_timeout_sec=5.0)
        ev_res = hook.evict(gw.url, timeout_sec=10.0)
        assert ev_res.ok is True
        assert ev_res.state == "UNLOADED"
        assert gw.managers["embed-a"].is_loaded is False

        # 6) Simulate strict fast-worker benchmark -> incoming request gets 429 Retry-After (no mid-bench respawn!)
        strict_flag["busy"] = True
        st, hdrs, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/v1/chat/completions",
            json_body={"model": "chat-a", "messages": [{"role": "user", "content": "blocked"}]},
        )
        assert st == 429
        assert int(hdrs["retry-after"]) >= 1
        assert gw.managers["chat-a"].is_loaded is False


def test_gateway_catalog_cli_and_custom_config_zero_mlx(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "custom_models.json"
    cfg.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "custom-9b",
                        "kind": "chat",
                        "factory": "fast_qwen3.engine:FastQwen3Engine",
                        "factory_kwargs": {"repo_id": "custom/repo"},
                        "aliases": ["qwen-9b"],
                        "approx_ram_gb": 7.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_custom_model_specs(cfg)
    assert len(loaded) == 1 and loaded[0].model_id == "custom-9b"

    rc = gateway_cli_main(["models", "--json", "--config", str(cfg)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    ids = [m["model_id"] for m in out["models"]]
    assert "gemma4" in ids and "bge-small" in ids and "custom-9b" in ids

    parser = build_parser()
    parsed = parser.parse_args(["serve", "--ollama-port", "--batch-executor", "fast-worker", "--max-loaded-gb", "32"])
    assert parsed.ollama_port is True
    assert parsed.batch_executor == "fast-worker"
    assert parsed.max_loaded_gb == 32.0

    # launchd install-service writes valid XML plist to --output without invoking launchctl
    import plistlib

    plist_out = tmp_path / "com.full-silicon.test.plist"
    rc_inst = gateway_cli_main(
        [
            "install-service",
            "--ollama-port",
            "--batch-executor",
            "fast-worker",
            "--state-dir",
            str(tmp_path / "state"),
            "--output",
            str(plist_out),
            "--label",
            "com.full-silicon.test",
        ]
    )
    assert rc_inst == 0 and plist_out.is_file()
    plist_data = plistlib.loads(plist_out.read_bytes())
    assert plist_data["Label"] == "com.full-silicon.test"
    assert "--ollama-port" in plist_data["ProgramArguments"]
    assert "fast-worker" in plist_data["ProgramArguments"]
    assert plist_data["EnvironmentVariables"]["TMPDIR"] == "/private/tmp"


def test_loopback_safe_cors_and_options_preflight() -> None:
    chat_eng = _RecordingChatEngine(model_name="gemma4")
    adapter = OpenAIChatAdapter(chat_eng, model_name="gemma4", default_whitespace_flexible=None)

    with UnifiedOpenAIServer(
        chat_engines={"gemma4": adapter},
        default_chat_model="gemma4",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    ) as srv:
        # Allowed loopback browser origin -> 204 preflight + ACAO header on GET
        st, hdrs, _ = _http_call(
            srv.host,
            srv.port,
            "OPTIONS",
            "/api/tags",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Headers": "Content-Type, Authorization"},
        )
        assert st == 204
        assert hdrs["access-control-allow-origin"] == "http://localhost:3000"
        assert "POST" in hdrs["access-control-allow-methods"]

        st, hdrs, _ = _http_call(
            srv.host,
            srv.port,
            "GET",
            "/api/tags",
            headers={"Origin": "app://obsidian.md"},
        )
        assert st == 200
        assert hdrs["access-control-allow-origin"] == "app://obsidian.md"

        # Untrusted public website origin -> 403 on preflight and NO ACAO header on GET!
        st, hdrs, _ = _http_call(
            srv.host,
            srv.port,
            "OPTIONS",
            "/api/chat",
            headers={"Origin": "https://evil.example"},
        )
        assert st == 403
        assert "access-control-allow-origin" not in hdrs

        st, hdrs, _ = _http_call(
            srv.host,
            srv.port,
            "GET",
            "/api/tags",
            headers={"Origin": "https://evil.example"},
        )
        assert st == 200
        assert "access-control-allow-origin" not in hdrs

        # B8: Untrusted cross-origin POST (CSRF) MUST be blocked with 403!
        st, hdrs, raw = _http_call(
            srv.host,
            srv.port,
            "POST",
            "/api/chat",
            json_body={"model": "gemma4", "messages": [{"role": "user", "content": "csrf"}], "stream": False},
            headers={"Origin": "https://evil.example"},
        )
        assert st == 403 and "Cross-origin" in json.loads(raw)["error"]["message"]


def test_blind_review_regressions_security_multimodal_strict_engines_and_real_fast_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared.gateway import probe_model_spec
    from fast_shared.server import EmbeddingHTTPServer, match_cors_origin
    from fast_shared.worker_bridge import _try_connect_existing_fast_worker

    # B8: userinfo & out-of-range port CORS bypasses rejected
    assert match_cors_origin("http://evil.com@localhost", None) is None
    assert match_cors_origin("http://localhost:99999", None) is None
    assert match_cors_origin("http://127.0.0.1:3000", None) == "http://127.0.0.1:3000"

    # N4: keep_alive edge cases
    assert parse_ollama_keep_alive("-0s") == ("unload", 0.0)
    with pytest.raises(OllamaAPIError):
        parse_ollama_keep_alive("-+5m")

    # B10: DELETE on EmbeddingHTTPServer returns clean 404 JSON (no AttributeError connection drop)
    emb = _RecordingEmbeddingEngine(model_name="bge-small")
    with EmbeddingHTTPServer(emb, port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as esrv:
        st, _, raw = _http_call(esrv.host, esrv.port, "DELETE", "/unknown/path")
        assert st == 404 and "error" in json.loads(raw)

    # B1: probe_model_spec discovers locally staged artifacts/weights via resolve_home_dir + fixed FAST_EMBEDDINGGEMMA2_HOME
    fake_emb2_home = tmp_path / "emb2_home"
    (fake_emb2_home / "artifacts" / "weights").mkdir(parents=True)
    (fake_emb2_home / "artifacts" / "weights" / "embeddinggemma_2_f16.npz").write_bytes(b"stub")
    monkeypatch.setenv("FAST_EMBEDDINGGEMMA2_HOME", str(fake_emb2_home))
    emb2_spec = next(s for s in BUILTIN_MODEL_CATALOG if s.model_id == "embeddinggemma-2")
    probe = probe_model_spec(emb2_spec)
    assert probe.available is True and "local artifacts" in probe.reason

    # B5 & W1 & W11: install-service preserves venv symlink path, rejects traversal labels, forwards flags
    with pytest.raises(ValueError):
        gateway_cli_main(["install-service", "--label", "../../evil"])
    plist_path = tmp_path / "svc.plist"
    assert (
        gateway_cli_main(
            [
                "install-service",
                "--output",
                str(plist_path),
                "--state-dir",
                str(tmp_path / "st"),
                "--no-ollama",
                "--allow-downloads",
                "--block-on-any-gpu-job",
            ]
        )
        == 0
    )
    import plistlib

    pdata = plistlib.loads(plist_path.read_bytes())
    assert pdata["ProgramArguments"][0] == os.path.abspath(sys.executable)
    assert "--no-ollama" in pdata["ProgramArguments"]
    assert "--allow-downloads" in pdata["ProgramArguments"]
    assert "--block-on-any-gpu-job" in pdata["ProgramArguments"]

    # B3 & B4: strict-signature engine (no **kwargs) + multimodal subprocess IPC inside UnifiedModelGateway
    mod_name = _write_mock_worker_module(tmp_path)
    prev_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (os.pathsep + prev_pp if prev_pp else ""))
    monkeypatch.syspath_prepend(str(tmp_path))

    # Strict engine via worker_bridge.execute_batch_chunk_file with tools + unsupported top_k/stop
    in_strict = tmp_path / "in_strict.json"
    out_strict = tmp_path / "out_strict.json"
    in_strict.write_text(
        json.dumps(
            {
                "kind": "chat",
                "factory": f"{mod_name}:StrictSignatureChatWorker",
                "factory_kwargs": {"model_name": "strict"},
                "model_name": "strict",
                "prompts": [[{"role": "user", "content": "hi"}]],
                "gen_kwargs": {
                    "max_tokens": 42,
                    "top_k": 10,
                    "stop": ["END"],
                    "tools": [{"type": "function", "function": {"name": "fn_x", "parameters": {}}}],
                },
            }
        ),
        encoding="utf-8",
    )
    assert execute_batch_chunk_file(in_strict, out_strict) == 0
    strict_res = json.loads(out_strict.read_text(encoding="utf-8"))
    assert strict_res["items"][0]["text"] == "strict:tools=True:max=42"

    # Real multimodal IPC + strict engine through UnifiedModelGateway
    gw_specs = [
        ModelSpec(
            model_id="mm-model",
            kind="chat",
            package=mod_name,
            factory=f"{mod_name}:MockChatWorker",
            factory_kwargs={"model_name": "mm-model"},
            approx_ram_gb=2.0,
            capabilities=("completion", "vision"),
        ),
        ModelSpec(
            model_id="strict-model",
            kind="chat",
            package=mod_name,
            factory=f"{mod_name}:StrictSignatureChatWorker",
            factory_kwargs={"model_name": "strict-model"},
            approx_ram_gb=2.0,
            capabilities=("completion", "tools"),
        ),
    ]
    with UnifiedModelGateway(
        gw_specs,
        host="127.0.0.1",
        port=0,
        idle_unload_sec=60.0,
        batch_executor="local",
        respect_fast_worker_quiescence=False,
        include_agx_telemetry=False,
    ) as gw:
        png_b64 = base64.b64encode(_make_tiny_png_bytes()).decode("ascii")
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/api/chat",
            json_body={
                "model": "mm-model",
                "stream": False,
                "messages": [{"role": "user", "content": "look", "images": [png_b64]}],
            },
        )
        assert st == 200 and json.loads(raw)["message"]["content"] == "mm-model:mm:1"

        # Strict-signature engine via SubprocessIdleEngineManager with tools + top_k -> zero TypeError!
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/v1/chat/completions",
            json_body={
                "model": "strict-model",
                "max_tokens": 24,
                "top_k": 5,
                "stop": ["X"],
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {}}}],
            },
        )
        assert st == 200
        assert json.loads(raw)["choices"][0]["message"]["content"] == "strict:tools=True:max=24"

        # B7: Bad Host header does not get injected into Anthropic batch results_url
        st, _, raw = _http_call(
            gw.host,
            gw.port,
            "POST",
            "/v1/messages/batches",
            json_body={
                "requests": [
                    {"custom_id": "a1", "params": {"model": "strict-model", "max_tokens": 16, "messages": [{"role": "user", "content": "x"}]}}
                ]
            },
            headers={"Host": "evil.example/hijack", "anthropic-version": "2023-06-01"},
        )
        assert st == 200
        bid = json.loads(raw)["id"]
        done = _poll_until(
            lambda: (
                b
                if (
                    b := json.loads(
                        _http_call(
                            gw.host,
                            gw.port,
                            "GET",
                            f"/v1/messages/batches/{bid}",
                            headers={"Host": "evil.example/hijack"},
                        )[2]
                    )
                )["processing_status"]
                == "ended"
                else None
            )
        )
        assert done["results_url"] == f"/v1/messages/batches/{bid}/results"

    # B2: Real fast-worker CoordinatorServer connection via _try_connect_existing_fast_worker (zero mocks!)
    from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer

    fw_state = tmp_path / "real_fw_state"
    fw_state.mkdir(parents=True)
    tok_file = fw_state / "token"
    tok_file.write_text("test-secret-token-123456\n", encoding="utf-8")
    coord = CoordinatorServer(
        CoordinatorConfig(
            bind_host="127.0.0.1",
            port=0,
            state_dir=fw_state,
            token="test-secret-token-123456",
        )
    )
    coord.start()
    try:
        client, url = _try_connect_existing_fast_worker(
            coordinator_url=coord.url,
            token_file=tok_file,
            state_dir=fw_state,
        )
        assert client is not None and url == coord.url
        fw_guard = FastWorkerQuiescenceGuard(
            enabled=True,
            coordinator_url=coord.url,
            token_file=tok_file,
            state_dir=fw_state,
            check_legacy_gpu_flock=False,
        )
        assert fw_guard.check_busy(bypass_cache=True) == (False, None)
    finally:
        coord.shutdown()

    # B9: Remote FastWorkerBatchExecutor uses portable relative `.venv/bin/python`
    fw_rem = FastWorkerBatchExecutor(mode="fast-worker", is_remote_override=True)
    assert fw_rem.remote_python_executable == ".venv/bin/python"

    # B6: Zero-MLX parent process invariant verified in a fresh subprocess across UnifiedModelGateway serve + close
    import subprocess as _sp

    probe_code = (
        "import sys, json, http.client\n"
        "from fast_shared.gateway import ModelSpec, UnifiedModelGateway\n"
        f"spec = ModelSpec(model_id='z', kind='chat', package={mod_name!r}, "
        f"factory='{mod_name}:StrictSignatureChatWorker', approx_ram_gb=1.0)\n"
        "with UnifiedModelGateway([spec], port=0, batch_executor='local', "
        "respect_fast_worker_quiescence=False, include_agx_telemetry=False) as gw:\n"
        "    c = http.client.HTTPConnection(gw.host, gw.port, timeout=10)\n"
        "    b = json.dumps({'model': 'z', 'messages': [{'role': 'user', 'content': 'ok'}]}).encode()\n"
        "    c.request('POST', '/v1/chat/completions', body=b, headers={'Content-Type': 'application/json', 'Content-Length': str(len(b))})\n"
        "    r = c.getresponse(); assert r.status == 200; r.read(); c.close()\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, list(k for k in sys.modules if 'mlx' in k)\n"
    )
    res_sub = _sp.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=False)
    assert res_sub.returncode == 0, f"Zero-MLX parent invariant failed: {res_sub.stderr}"


@pytest.mark.parametrize("anthropic", [False, True], ids=["openai", "anthropic"])
def test_cancel_batch_during_generation(anthropic: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    second_chunk = threading.Event()
    finish_chunk = threading.Event()
    publishing_output = threading.Event()
    finish_output = threading.Event()

    class PausedEngine(_RecordingChatEngine):
        def generate_batch(self, prompts: list[Any], **kw: Any) -> _MockBatchResult:
            if kw["max_tokens"] == 2:
                second_chunk.set()
                assert finish_chunk.wait(timeout=10)
            return super().generate_batch(prompts, **kw)

    engine = PausedEngine(model_name="gemma4")
    with UnifiedOpenAIServer(chat_engines={"gemma4": OpenAIChatAdapter(engine, model_name="gemma4")},
                             embedding_engines={}, port=0, mlx_cache_limit_mb=None,
                             use_wired_limit=False, include_agx_telemetry=False) as srv:
        def call(method: str, path: str, body: dict | None = None, status: int = 200) -> Any:
            code, _, raw = _http_call(srv.host, srv.port, method, path, json_body=body)
            assert code == status, (method, path, raw)
            return json.loads(raw)

        prefix = "/messages/batches" if anthropic else "/batches"
        field = "processing_status" if anthropic else "status"
        terminal = "ended" if anthropic else "cancelled"
        items = [{"custom_id": f"row-{n}", "params": {"model": "gemma4", "messages": [
            {"role": "user", "content": "hello"}], "max_tokens": n}} for n in (1, 2, 3)]
        assert call("POST", prefix + "/missing/cancel", status=404)["error"]
        if anthropic:
            batch = call("POST", prefix, {"requests": items})
        else:
            store = srv.httpd.RequestHandlerClass._batch_manager.file_store
            create_file = store.create_file

            def hold_output(content: bytes, *, filename: str, purpose: str) -> Any:
                if purpose == "batch_output":
                    publishing_output.set()
                    assert finish_output.wait(timeout=10)
                return create_file(content, filename=filename, purpose=purpose)

            monkeypatch.setattr(store, "create_file", hold_output)
            endpoint = "/v1/chat/completions"
            content = "".join(json.dumps({"custom_id": item["custom_id"], "method": "POST",
                                          "url": endpoint, "body": item["params"]}) + "\n" for item in items)
            fid = call("POST", "/files", {"content": content})["id"]
            assert call("GET", f"/files/{fid}")["bytes"] == len(content)
            assert fid in {f["id"] for f in call("GET", "/files")["data"]}
            batch = call("POST", prefix, {"input_file_id": fid, "endpoint": endpoint, "completion_window": "24h"})
        path = prefix + "/" + batch["id"]
        try:
            assert second_chunk.wait(timeout=10)
            assert batch["id"] in {b["id"] for b in call("GET", prefix)["data"]}
            if anthropic:
                assert call("GET", path + "/results", status=409)["error"]
            cancel = call("POST", "/v1" + path + "/cancel")
            assert cancel[field] == ("canceling" if anthropic else "cancelling")
            finish_chunk.set()
            if not anthropic:
                assert publishing_output.wait(timeout=10)
                assert call("GET", path)[field] == "cancelling"
        finally:
            finish_chunk.set()
            finish_output.set()
        _poll_until(lambda: True if call("GET", path)[field] == terminal else None)
        done = call("POST", path + "/cancel")
        assert done[field] == terminal
        if anthropic:
            code, _, data = _http_call(srv.host, srv.port, "GET", path + "/results")
            assert code == 200
            rows = _parse_ndjson(data)
            assert [(r["custom_id"], r["result"]["type"]) for r in rows] == [
                ("row-1", "succeeded"), ("row-2", "succeeded"), ("row-3", "canceled")]
            assert done["request_counts"]["canceled"] == 1
            assert call("DELETE", path)["type"] == "message_batch_deleted"
        else:
            assert done["request_counts"] == {"total": 3, "completed": 2, "failed": 0}
            code, _, data = _http_call(srv.host, srv.port, "GET", f"/files/{done['output_file_id']}/content")
            assert code == 200 and [r["custom_id"] for r in _parse_ndjson(data)] == ["row-1", "row-2"]
            assert call("DELETE", f"/files/{fid}")["deleted"]


def test_unversioned_gateway_inference_routes() -> None:
    engine = _RecordingChatEngine(model_name="gemma4")
    with UnifiedOpenAIServer(chat_engines={"gemma4": OpenAIChatAdapter(engine, model_name="gemma4")},
                             embedding_engines={"bge": _RecordingEmbeddingEngine(model_name="bge")},
                             port=0, mlx_cache_limit_mb=None, use_wired_limit=False,
                             include_agx_telemetry=False) as srv:
        def call(method: str, path: str, body: dict | None = None) -> Any:
            code, _, raw = _http_call(srv.host, srv.port, method, path, json_body=body)
            assert code == 200, (path, raw)
            return json.loads(raw)

        chat = {"model": "gemma4", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
        assert call("GET", "/v1/health")["status"] == "ok"
        assert call("POST", "/chat/completions", chat)["choices"][0]["message"]["content"] == "reply:hello"
        assert call("POST", "/completions", {"model": "gemma4", "prompt": "hello"})["choices"][0]["text"]
        assert call("POST", "/embeddings", {"model": "bge", "input": "hello"})["data"][0]["embedding"]
        assert call("POST", "/messages/count_tokens", chat)["input_tokens"] > 0
        assert call("POST", "/messages", chat)["content"][0]["text"] == "reply:hello"
        rid = call("POST", "/responses", {"model": "gemma4", "input": "hello"})["id"]
        assert call("GET", f"/responses/{rid}")["id"] == rid
        assert call("DELETE", f"/responses/{rid}")["deleted"]
        assert call("DELETE", "/sessions/alias-session")["session_id"] == "alias-session"


def test_cache_usage_across_gateway_protocols() -> None:
    class CachedEngine(_RecordingChatEngine):
        def generate_chat_stream(self, messages, **kw):
            yield {"delta": "answer", "prompt_tokens": 32, "reused_tokens": 12}
            yield {"finish_reason": "stop", "completion_tokens": 1, "cache_read_input_tokens": 12}

        def generate_batch(self, prompts, **kw):
            result = super().generate_batch(prompts, **kw)
            result.stats["prefix_reused_tokens"] = 12
            return result

    engine = CachedEngine(model_name="cached")
    with UnifiedOpenAIServer(chat_engines={"cached": OpenAIChatAdapter(engine, model_name="cached")},
                             port=0, mlx_cache_limit_mb=None, use_wired_limit=False,
                             include_agx_telemetry=False) as srv:
        def post(path, body, status=200):
            code, _, raw = _http_call(srv.host, srv.port, "POST", path, json_body={"model": "cached", **body})
            assert code == status, (path, raw)
            return raw

        chat = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
        text = {"prompt": "hello", "max_tokens": 8}
        for path, body in [("/v1/chat/completions", chat), ("/v1/completions", text)]:
            result = json.loads(post(path, body))
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 12
            raw = post(path, {**body, "stream": True, "stream_options": {"include_usage": True}})
            frames = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: {")]
            assert frames[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 12
        for path, body in [("/api/chat", chat), ("/api/generate", text)]:
            for stream in (True, False):
                raw = post(path, {**body, "stream": stream})
                assert _parse_ndjson(raw)[-1]["prompt_eval_cached_count"] == 12
        response = {"input": "hello"}
        result = json.loads(post("/v1/responses", response))
        assert result["usage"]["input_tokens_details"]["cached_tokens"] == 12
        events = dict(_parse_typed_sse(post("/v1/responses", {**response, "stream": True})))
        assert events["response.completed"]["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 12
        result = json.loads(post("/v1/messages", chat))
        assert result["usage"]["cache_read_input_tokens"] == 12
        events = dict(_parse_typed_sse(post("/v1/messages", {**chat, "stream": True})))
        assert events["message_start"]["message"]["usage"]["cache_read_input_tokens"] == 12
        for path in ("/v1/completions", "/api/generate"):
            for suffix in (123, "end"):
                assert b"error" in post(path, {**text, "suffix": suffix}, 400)


def test_worker_cache_counts_are_per_request() -> None:
    from fast_shared.cache_usage import client_stats
    from fast_shared.idle_evict import _serialize_batch_result
    from fast_shared.server import build_text_completion
    from fast_shared.worker_bridge import deserialize_batch_result

    items = [_MockGenItem(text="x"), _MockGenItem(text="y")]
    items[0].cached_tokens = 7
    items[1].cached_tokens = 0
    result = deserialize_batch_result(_serialize_batch_result(_MockBatchResult(items, {"reused_tokens": 7})))
    stats = client_stats(result.stats, 2)
    assert "reused_tokens" not in stats
    for item, expected in zip(result.items, (7, 0)):
        response = build_text_completion("test", [item], stats=stats)
        assert response["usage"]["prompt_tokens_details"]["cached_tokens"] == expected
