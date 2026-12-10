"""Exhaustive zero-GPU pytest suite for Ticket `fs-swhw` (`[S1]` Anthropic `/v1/messages`,
Canonical Tool-Schema Serializer, `cache_control` Pinning, and Wait-Saved Telemetry).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
from pathlib import Path
import random
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

from fast_shared.anthropic_api import (
    AnthropicAPIError,
    PrefillRateTracker,
    attach_anthropic_routes,
    build_anthropic_message,
    canonical_prefix_hash,
    canonicalize_tools,
    compute_wait_saved_telemetry,
    iter_anthropic_sse_events,
    serialize_canonical_tools,
    translate_anthropic_request,
)

from fast_qwen4.chat import Qwen4ChatEncoder  # noqa: E402
from fast_qwen4.server import FastQwen4OpenAIAdapter  # noqa: E402
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key  # noqa: E402
from fast_shared.server import (  # noqa: E402
    ManagedHTTPServer,
    OpenAIChatAdapter,
    make_chat_handler,
    make_unified_handler,
)


# ---------------------------------------------------------------------------
# Lightweight CPU-Only Mock Primitives
# ---------------------------------------------------------------------------


@dataclass
class _MockGenItem:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 128
    completion_tokens: int = 16
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    cached_tokens: int = 0
    cache_creation_input_tokens: int = 0
    prefill_tok_s: float | None = None
    ttft_ms: float | None = None
    thinking_signature: str | None = None


@dataclass
class _MockBatchResult:
    items: list[_MockGenItem]
    stats: dict[str, Any] = field(default_factory=dict)


class _DeterministicCharTokenizer:
    """Pure-Python tokenizer implementing Qwen4ChatEncoder's `_Tokenizer` protocol."""

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        offset = 1000 if allow_special else 0
        return [offset + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes(i - 1000 if i >= 1000 else i for i in ids)
        return raw.decode("utf-8", errors="replace")

    def encode(self, text: str) -> list[int]:
        return self.tokenize_segment(text, allow_special=False)


class _MockEmbeddingTokenizer:
    def encode_batch(self, texts: list[str], *, add_query_prefix: bool = False, max_length: int = 512) -> list[list[int]]:
        return [[1, 2, 3, len(t) % 100] for t in texts]


class _MockEmbeddingEngine:
    model_name = "mock-embed-v1"
    dim = 4
    max_dim = 4
    max_seq_len = 512
    ane_query_max_len = 512
    ane_available = False
    cpu_sme_available = False
    supports_dimensions = False

    def __init__(self) -> None:
        self.tokenizer = _MockEmbeddingTokenizer()

    def encode_query(self, toks: list[int], **kwargs: Any) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def encode_corpus(self, tok_lists: list[list[int]], **kwargs: Any) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(tok_lists), 1))


def _http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        hdrs = dict(headers or {})
        if isinstance(body, dict):
            payload: bytes | None = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            payload = body
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _parse_anthropic_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    """Parse Anthropic SSE wire format (`event: <name>\\ndata: <json>\\n\\n`)."""
    text = raw.decode("utf-8")
    assert "data: [DONE]" not in text, "Anthropic SSE must NEVER emit OpenAI [DONE] sentinel"
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        assert ev_name is not None, f"Missing `event:` line in Anthropic SSE frame: {block!r}"
        assert data_lines, f"Missing `data:` line in Anthropic SSE frame: {block!r}"
        parsed = json.loads("\n".join(data_lines))
        assert parsed["type"] == ev_name, f"SSE event name {ev_name!r} != payload.type {parsed['type']!r}"
        events.append((ev_name, parsed))
    return events


def _parse_openai_sse(raw: bytes) -> tuple[list[dict[str, Any]], bool]:
    text = raw.decode("utf-8")
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                val = line[len("data: ") :]
                if val == "[DONE]":
                    saw_done = True
                else:
                    chunks.append(json.loads(val))
    return chunks, saw_done


# ---------------------------------------------------------------------------
# Realistic Agent Toolset Fixture & Recursive Permutation Helper
# ---------------------------------------------------------------------------


def _build_realistic_agent_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "bash",
            "description": "Execute a shell command in the workspace.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command"},
                    "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 600000},
                    "cwd": {"type": "string"},
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
        {
            "name": "read_file",
            "description": "Read lines from a file.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["path", "offset"],
            },
        },
        {
            "name": "edit_file",
            "description": "Apply targeted search-and-replace edits.",
            "input_schema": {
                "type": "object",
                "$defs": {
                    "Hunk": {
                        "type": "object",
                        "properties": {
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                            "replace_all": {"type": "boolean"},
                        },
                        "required": ["old_string", "new_string"],
                    }
                },
                "properties": {
                    "path": {"type": "string"},
                    "edits": {"type": "array", "items": {"$ref": "#/$defs/Hunk"}},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["edits", "path"],
            },
        },
        {
            "name": "grep_search",
            "description": "Search code using ripgrep.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "case_insensitive": {"type": "boolean"},
                    "max_results": {"type": "integer"},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "mcp_github_create_pr",
            "description": "Open a pull request on GitHub.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "base": {"type": "string"},
                    "head": {"type": "string"},
                    "draft": {"type": "boolean"},
                    "reviewers": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["repo", "title", "head", "base"],
            },
        },
        {
            "name": "mcp_ticket_update",
            "description": "Update issue tracker state and metadata.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["open", "in_progress", "closed"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                    "comment": {"type": "string"},
                },
                "required": ["ticket_id", "status"],
            },
            "cache_control": {"type": "ephemeral"},
        },
        {
            "name": "run_pytest",
            "description": "Execute pytest targets.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "k_expr": {"type": "string"},
                    "quiet": {"type": "boolean"},
                },
                "required": ["paths"],
            },
        },
        {
            "name": "web_search",
            "description": "Query documentation and references.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "domains": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    ]


def _permute_nested(obj: Any, rng: random.Random, *, parent_key: str | None = None) -> Any:
    """Recursively shuffle dict key order, `required` arrays, and `anyOf`/`oneOf` arrays."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        rng.shuffle(keys)
        return {k: _permute_nested(obj[k], rng, parent_key=k) for k in keys}
    if isinstance(obj, list):
        items = [_permute_nested(x, rng, parent_key=None) for x in obj]
        if parent_key in ("required", "anyOf", "oneOf", "allOf"):
            rng.shuffle(items)
        return items
    return obj


# ---------------------------------------------------------------------------
# 1. Canonical Tool-Schema Hash Invariance & Translation Latency Benchmark
# ---------------------------------------------------------------------------


def test_canonical_tool_schema_100_random_permutations_invariance_and_latency() -> None:
    rng = random.Random(20261209)
    base_tools = _build_realistic_agent_tools()
    tok = _DeterministicCharTokenizer()
    encoder = Qwen4ChatEncoder(tok)

    base_req = {
        "model": "fast-qwen4",
        "max_tokens": 256,
        "system": [
            {"type": "text", "text": "You are an expert systems engineer.", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": base_tools,
        "messages": [
            {"role": "user", "content": "Inspect server.py and check routes."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "I should read server.py first."},
                    {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"offset": 0, "path": "server.py", "limit": 50}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": "line 1\nline 2"},
                    {"type": "text", "text": "Now summarize."},
                ],
            },
        ],
    }

    ref_translated = translate_anthropic_request(base_req)
    ref_serialized = serialize_canonical_tools(base_tools)
    ref_hash = ref_translated.canonical_prefix_hash
    ref_prompt_text = encoder.render_string(ref_translated.messages, tools=ref_translated.tools, add_generation_prompt=True)
    ref_prompt_tokens = encoder.render_tokens(ref_translated.messages, tools=ref_translated.tools, add_generation_prompt=True)
    # Also verify non-sorted json.dumps preserves exact canonical key insertion order
    ref_raw_dumps = json.dumps(ref_translated.tools, ensure_ascii=False)

    latencies_ms: list[float] = []
    matched = 0
    n_trials = 100
    for _ in range(n_trials):
        perm_tools = [_permute_nested(t, rng) for t in base_tools]
        rng.shuffle(perm_tools)
        # Also permute tool_use input keys in conversation history
        perm_input = _permute_nested({"offset": 0, "path": "server.py", "limit": 50}, rng)
        perm_req = dict(base_req)
        perm_req["tools"] = perm_tools
        perm_msgs = list(base_req["messages"])
        perm_asst = dict(perm_msgs[1])
        perm_asst["content"] = [
            {"type": "thinking", "thinking": "I should read server.py first."},
            {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": perm_input},
        ]
        perm_msgs[1] = perm_asst
        perm_req["messages"] = perm_msgs

        t0 = time.thread_time()
        tr = translate_anthropic_request(perm_req)
        dt_ms = (time.thread_time() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        assert serialize_canonical_tools(perm_tools) == ref_serialized
        assert json.dumps(tr.tools, ensure_ascii=False) == ref_raw_dumps
        assert tr.canonical_prefix_hash == ref_hash
        assert encoder.render_string(tr.messages, tools=tr.tools, add_generation_prompt=True) == ref_prompt_text
        assert encoder.render_tokens(tr.messages, tools=tr.tools, add_generation_prompt=True) == ref_prompt_tokens
        matched += 1

    assert matched == 100
    med_ms = statistics.median(latencies_ms)
    p95_ms = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1]
    assert med_ms <= 0.5, f"Median translation latency {med_ms:.4f} ms exceeds 0.5 ms budget"
    assert p95_ms <= 0.5, f"p95 translation latency {p95_ms:.4f} ms exceeds 0.5 ms budget"


def test_canonical_tools_openai_and_anthropic_format_equivalence() -> None:
    anth = [
        {
            "name": "get_weather",
            "description": "Fetch forecast",
            "input_schema": {
                "required": ["units", "city"],
                "type": "object",
                "properties": {"units": {"type": "string"}, "city": {"type": "string"}},
            },
        }
    ]
    oai = [
        {
            "type": "function",
            "function": {
                "description": "Fetch forecast",
                "parameters": {
                    "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                    "type": "object",
                    "required": ["city", "units"],
                },
                "name": "get_weather",
            },
        }
    ]
    assert canonicalize_tools(anth) == canonicalize_tools(oai)
    assert serialize_canonical_tools(anth) == serialize_canonical_tools(oai)
    assert canonical_prefix_hash(tools=anth) == canonical_prefix_hash(tools=oai)


# ---------------------------------------------------------------------------
# 2. Request Validation & Edge-Case Unit Tests
# ---------------------------------------------------------------------------


def test_request_translation_edge_cases_and_fail_closed_validation() -> None:
    # Valid rich request: thinking, tool_choice, image, mixed tool_result + text, cache_control
    req = {
        "model": "claude-sonnet-local",
        "max_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "stop_sequences": ["</done>"],
        "thinking": {"type": "enabled", "budget_tokens": 128},
        "system": [
            {"type": "text", "text": "Part A"},
            {"type": "text", "text": "Part B", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        ],
        "tools": [
            {
                "name": "lookup",
                "description": "Lookup key",
                "input_schema": {"type": "object", "properties": {"k": {"type": "string"}}},
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "tool_choice": {"type": "tool", "name": "lookup"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look up foo"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0="},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need lookup."},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "tool_use", "id": "toolu_abc", "name": "lookup", "input": {"k": "foo"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_abc",
                        "content": [{"type": "text", "text": "permission denied"}],
                        "is_error": True,
                    },
                    {"type": "text", "text": "Try fallback."},
                ],
            },
        ],
    }
    tr = translate_anthropic_request(req)
    assert tr.enable_thinking is True
    assert tr.thinking_budget_tokens == 128
    assert tr.system_text == "Part A\n\nPart B"
    assert len(tr.cache_breakpoints) == 2
    assert tr.tool_choice == {"type": "function", "function": {"name": "lookup"}}
    assert tr.messages[0] == {"role": "system", "content": "Part A\n\nPart B"}
    assert isinstance(tr.messages[1]["content"], list)
    assert tr.messages[1]["content"][1]["type"] == "image_url"
    assert tr.messages[2]["reasoning_content"] == "Need lookup."
    assert tr.messages[2]["tool_calls"][0]["id"] == "toolu_abc"
    assert tr.messages[3]["role"] == "tool"
    assert tr.messages[3]["tool_call_id"] == "toolu_abc"
    assert tr.messages[3]["is_error"] is True
    assert tr.messages[3]["content"].startswith("Error: ")
    assert tr.messages[4] == {"role": "user", "content": "Try fallback."}

    # Fail-closed validation matrix
    bad_requests = [
        {"messages": [{"role": "user", "content": "hi"}]},  # missing max_tokens
        {"max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": True, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "messages": []},
        {"max_tokens": 16, "messages": [{"role": "system", "content": "nope"}]},
        {"max_tokens": 16, "messages": [{"role": "user", "content": []}]},
        {"max_tokens": 16, "temperature": -0.1, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "top_p": 0.0, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "stream": "yes", "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "thinking": {"type": "enabled", "budget_tokens": 0}, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "thinking": {"type": "bogus"}, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "system": [{"type": "text", "text": "x", "cache_control": {"type": "persistent"}}], "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "system": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral", "ttl": "99h"}}], "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "tools": [{"name": "a", "input_schema": {"type": "object"}}], "tool_choice": {"type": "tool", "name": "missing"}, "messages": [{"role": "user", "content": "hi"}]},
        {"max_tokens": 16, "tools": [{"name": "a", "input_schema": {"type": "object"}}], "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}, "messages": [{"role": "user", "content": "hi"}]},
    ]
    for bad in bad_requests:
        with pytest.raises(AnthropicAPIError) as exc_info:
            translate_anthropic_request(bad)
        assert exc_info.value.status == 400
        assert exc_info.value.error_type == "invalid_request_error"


# ---------------------------------------------------------------------------
# 3. Live Loopback HTTP & SSE Integration Suite (Standalone + Unified)
# ---------------------------------------------------------------------------


class _LiveMockQwen4Engine:
    """Mock engine mimicking `FastQwen4Engine` (batch + incremental stream + tokenizer + cache stats)."""

    model_name = "fast-qwen4-mock"
    gdn_state_mode = "fp32"
    new_to_old = [0, 1, 2, 3]
    model = SimpleNamespace(vocab_size=4, mtp=object())

    def __init__(self) -> None:
        self.tokenizer = _DeterministicCharTokenizer()
        self.chat_encoder = Qwen4ChatEncoder(self.tokenizer)
        self.batch_calls: list[tuple[list[Any], dict[str, Any]]] = []
        self.stream_calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self.next_item: _MockGenItem = _MockGenItem(text="Hello from Qwen4!", prompt_tokens=100, completion_tokens=5)
        self.next_stats: dict[str, Any] = {"prefill_tok_s": 4000.0}
        self.next_stream_chunks: list[dict[str, Any]] | None = None
        self.raise_on_next: Exception | None = None

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> _MockBatchResult:
        self.batch_calls.append((list(prompts), dict(kwargs)))
        if self.raise_on_next is not None:
            exc = self.raise_on_next
            self.raise_on_next = None
            raise exc
        return _MockBatchResult(items=[self.next_item for _ in prompts], stats=dict(self.next_stats))

    def generate_chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[dict[str, Any]]:
        self.stream_calls.append((list(messages), dict(kwargs)))
        if self.raise_on_next is not None:
            exc = self.raise_on_next
            self.raise_on_next = None
            raise exc
        chunks = self.next_stream_chunks or [
            {"delta": {"content": "Hello "}, "prompt_tokens": 100, "prefill_tok_s": 4000.0},
            {"delta": {"content": "world!"}, "completion_tokens": 2, "finish_reason": "stop"},
        ]
        yield from chunks


def test_live_http_anthropic_non_streaming_thinking_tools_json_schema_and_telemetry() -> None:
    eng = _LiveMockQwen4Engine()
    adapter = FastQwen4OpenAIAdapter(eng, model_name="fast-qwen4-mock")
    base_handler = make_chat_handler(adapter)
    handler = attach_anthropic_routes(base_handler, adapter=adapter)

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None) as srv:
        # 1. Thinking + Text + Cache Read + Wait-Saved Telemetry
        eng.next_item = _MockGenItem(
            text="The answer is 42.",
            reasoning="Let us compute 6 * 7 = 42.",
            finish_reason="stop",
            prompt_tokens=1000,
            completion_tokens=18,
            cached_tokens=800,
            cache_creation_input_tokens=0,
            prefill_tok_s=4000.0,
            ttft_ms=12.5,
        )
        eng.next_stats = {"prefill_tok_s": 4000.0}
        status, hdrs, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "thinking": {"type": "enabled", "budget_tokens": 128},
                "system": [{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "What is 6*7?"}],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        body = json.loads(raw)
        assert body["id"].startswith("msg_")
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["model"] == "claude-sonnet-4-5"
        assert body["stop_reason"] == "end_turn"
        assert body["stop_sequence"] is None
        assert body["content"] == [
            {"type": "thinking", "thinking": "Let us compute 6 * 7 = 42."},
            {"type": "text", "text": "The answer is 42."},
        ]
        # Anthropic usage contract: input_tokens (uncached) + cache_read + cache_creation == total prompt tokens
        assert body["usage"] == {
            "input_tokens": 200,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 800,
            "output_tokens": 18,
        }
        # Human-outcome wait-saved telemetry: 800 tok / 4000 tok/s = 200.0 ms saved!
        assert body["fast_silicon"]["ttft_ms"] == 12.5
        assert body["fast_silicon"]["estimated_prefill_saved_ms"] == 200.0
        assert hdrs["anthropic-version"] == "2023-06-01"
        assert hdrs["request-id"].startswith("req_")
        assert float(hdrs["x-fastsilicon-ttft-ms"]) == 12.5
        assert float(hdrs["x-fastsilicon-estimated-prefill-saved-ms"]) == 200.0
        assert hdrs["x-fastsilicon-cache-read-tokens"] == "800"
        assert len(hdrs["x-fastsilicon-prefix-hash"]) == 64

        # 2. Tool Use -> Tool Result multi-turn round-trip (with rolling prefill rate fallback!)
        eng.next_item = _MockGenItem(
            text="",
            finish_reason="tool_calls",
            prompt_tokens=600,
            completion_tokens=22,
            cached_tokens=500,
            prefill_tok_s=None,  # Force rolling PrefillRateTracker fallback (4000 tok/s from Turn 1)
            tool_calls=[
                {
                    "id": "call_weather_99",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Boston","days":3}'},
                }
            ],
        )
        eng.next_stats = {}
        tools_payload = [
            {
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {
                    "required": ["city"],
                    "type": "object",
                    "properties": {"days": {"type": "integer"}, "city": {"type": "string"}},
                },
            }
        ]
        status, hdrs2, raw2 = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages?beta=true",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 128,
                "tools": tools_payload,
                "messages": [{"role": "user", "content": "Weather in Boston?"}],
            },
        )
        assert status == 200
        body2 = json.loads(raw2)
        assert body2["stop_reason"] == "tool_use"
        assert len(body2["content"]) == 1
        tu = body2["content"][0]
        assert tu["type"] == "tool_use"
        assert tu["id"] == "toolu_weather_99"
        assert tu["name"] == "get_weather"
        assert tu["input"] == {"city": "Boston", "days": 3}
        # Rolling tracker recorded 4000.0 tok/s from turn 1 -> 500/4000 = 125.0 ms saved (or derived)
        assert body2["fast_silicon"]["estimated_prefill_saved_ms"] > 0.0

        # Follow-up turn sending assistant tool_use + user tool_result
        eng.next_item = _MockGenItem(
            text="It is 18C in Boston. STOP extra text",
            finish_reason="stop",
            prompt_tokens=650,
            completion_tokens=9,
            cached_tokens=600,
            prefill_tok_s=4000.0,
        )
        status, _, raw3 = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 128,
                "tools": tools_payload,
                "stop_sequences": [" STOP"],
                "messages": [
                    {"role": "user", "content": "Weather in Boston?"},
                    {"role": "assistant", "content": [tu]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tu["id"], "content": '{"temp_c":18}'}
                        ],
                    },
                ],
            },
        )
        assert status == 200
        body3 = json.loads(raw3)
        assert body3["stop_reason"] == "stop_sequence"
        assert body3["stop_sequence"] == " STOP"
        assert body3["content"] == [{"type": "text", "text": "It is 18C in Boston."}]
        # Verify engine received translated tool_calls + role="tool" with matching ID
        seen_msgs = eng.batch_calls[-1][0][0]
        assert seen_msgs[1]["role"] == "assistant"
        assert seen_msgs[1]["tool_calls"][0]["id"] == "toolu_weather_99"
        assert seen_msgs[2] == {"role": "tool", "tool_call_id": "toolu_weather_99", "content": '{"temp_c":18}'}

        # 3. Structured Output json_schema via Anthropic output_config.format
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        eng.next_item = _MockGenItem(text='{"city":"Boston"}', finish_reason="stop", prompt_tokens=40, completion_tokens=5)
        status, _, raw4 = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 64,
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
                "messages": [{"role": "user", "content": "Return Boston as JSON."}],
            },
        )
        assert status == 200
        assert json.loads(json.loads(raw4)["content"][0]["text"]) == {"city": "Boston"}
        assert eng.batch_calls[-1][1]["json_schema"] == schema

        # 4. /v1/messages/count_tokens (deterministic under tool/key permutation!)
        t_a = _build_realistic_agent_tools()
        rng = random.Random(7)
        t_b = [_permute_nested(t, rng) for t in t_a]
        rng.shuffle(t_b)
        st_a, hdr_a, raw_a = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages/count_tokens",
            {"model": "fast-qwen4-mock", "tools": t_a, "messages": [{"role": "user", "content": "Count me."}]},
        )
        st_b, hdr_b, raw_b = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages/count_tokens",
            {"model": "fast-qwen4-mock", "tools": t_b, "messages": [{"role": "user", "content": "Count me."}]},
        )
        assert st_a == 200 and st_b == 200
        cnt_a = json.loads(raw_a)
        cnt_b = json.loads(raw_b)
        assert cnt_a == cnt_b
        assert isinstance(cnt_a["input_tokens"], int) and cnt_a["input_tokens"] > 50
        assert hdr_a["x-fastsilicon-prefix-hash"] == hdr_b["x-fastsilicon-prefix-hash"]


def test_live_http_anthropic_streaming_sse_thinking_text_tools_and_stop_sequences() -> None:
    eng = _LiveMockQwen4Engine()
    adapter = FastQwen4OpenAIAdapter(eng, model_name="fast-qwen4-mock")
    handler = attach_anthropic_routes(make_chat_handler(adapter), adapter=adapter)

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None) as srv:
        # 1. Multi-block incremental stream: thinking -> text -> split tool_use input_json_delta
        eng.next_stream_chunks = [
            {
                "delta": {"reasoning": "First, "},
                "prompt_tokens": 500,
                "cache_read_input_tokens": 400,
                "prefill_tok_s": 2000.0,
            },
            {"delta": {"reasoning": "check weather."}},
            {"delta": {"content": "Checking "}},
            {"delta": {"content": "Boston..."}},
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": "call_s1", "function": {"name": "get_weather", "arguments": '{"city":'}}
                    ]
                }
            },
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '"Boston"}'}}
                    ]
                },
                "completion_tokens": 19,
                "finish_reason": "tool_calls",
            },
        ]
        status, hdrs, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 256,
                "stream": True,
                "thinking": {"type": "enabled", "budget_tokens": 64},
                "tools": [{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
                "messages": [{"role": "user", "content": "Weather in Boston?"}],
            },
        )
        assert status == 200
        assert hdrs["content-type"].startswith("text/event-stream")
        # Wait-saved telemetry headers populated BEFORE HTTP 200 headers sent!
        assert float(hdrs["x-fastsilicon-ttft-ms"]) >= 0.0
        assert float(hdrs["x-fastsilicon-estimated-prefill-saved-ms"]) == 200.0  # 400 / 2000 * 1000
        assert hdrs["x-fastsilicon-cache-read-tokens"] == "400"

        events = _parse_anthropic_sse(raw)
        ev_names = [e[0] for e in events]
        assert ev_names[0] == "message_start"
        assert ev_names[-2] == "message_delta"
        assert ev_names[-1] == "message_stop"

        # Verify message_start usage
        msg_start = events[0][1]["message"]
        assert msg_start["usage"] == {
            "input_tokens": 100,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 400,
            "output_tokens": 0,
        }

        # Reconstruct content blocks exactly like the official Anthropic SDK client does
        blocks: dict[int, dict[str, Any]] = {}
        closed: list[int] = []
        for ev_name, payload in events:
            if ev_name == "content_block_start":
                idx = payload["index"]
                blk = dict(payload["content_block"])
                if blk["type"] == "tool_use":
                    assert blk["input"] == {}
                    blk["_partial_json"] = ""
                blocks[idx] = blk
            elif ev_name == "content_block_delta":
                idx = payload["index"]
                d = payload["delta"]
                if d["type"] == "thinking_delta":
                    blocks[idx]["thinking"] += d["thinking"]
                elif d["type"] == "text_delta":
                    blocks[idx]["text"] += d["text"]
                elif d["type"] == "input_json_delta":
                    blocks[idx]["_partial_json"] += d["partial_json"]
            elif ev_name == "content_block_stop":
                closed.append(payload["index"])

        assert closed == [0, 1, 2]
        assert blocks[0] == {"type": "thinking", "thinking": "First, check weather."}
        assert blocks[1] == {"type": "text", "text": "Checking Boston..."}
        assert blocks[2]["type"] == "tool_use"
        assert blocks[2]["id"] == "toolu_s1"
        assert blocks[2]["name"] == "get_weather"
        assert json.loads(blocks[2]["_partial_json"]) == {"city": "Boston"}

        msg_delta = events[-2][1]
        assert msg_delta["delta"] == {"stop_reason": "tool_use", "stop_sequence": None}
        assert msg_delta["usage"] == {"output_tokens": 19}

        # 2. Streaming incremental stop_sequence spanning chunk boundary
        eng.next_stream_chunks = [
            {"delta": {"content": "Hel"}, "prompt_tokens": 20},
            {"delta": {"content": "lo ST"}},
            {"delta": {"content": "OP ignored tail"}, "completion_tokens": 3, "finish_reason": "stop"},
        ]
        status, _, raw_stop = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 64,
                "stream": True,
                "stop_sequences": ["STOP"],
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        assert status == 200
        stop_events = _parse_anthropic_sse(raw_stop)
        assembled_text = "".join(
            p["delta"]["text"]
            for name, p in stop_events
            if name == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert assembled_text == "Hello "
        assert stop_events[-2][1]["delta"] == {"stop_reason": "stop_sequence", "stop_sequence": "STOP"}

        # 3. Prefill error BEFORE first token surfaces as HTTP 500 JSON Anthropic error envelope
        eng.raise_on_next = RuntimeError("prefill OOM guard")
        status, _, raw_err = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 32,
                "stream": True,
                "messages": [{"role": "user", "content": "Trigger error"}],
            },
        )
        assert status == 500
        err_json = json.loads(raw_err)
        assert err_json["type"] == "error"
        assert err_json["error"]["type"] == "api_error"
        assert "prefill OOM guard" in err_json["error"]["message"]


def test_live_unified_server_coexistence_zero_openai_regressions_and_errors() -> None:
    """Verify Anthropic `/v1/messages` + `/v1/messages/count_tokens` coexist on one port
    with `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/health`, `/v1/models`.
    """
    chat_eng = _LiveMockQwen4Engine()
    chat_adapter = FastQwen4OpenAIAdapter(chat_eng, model_name="qwen4-local")
    emb_eng = _MockEmbeddingEngine()

    # Also register a non-streaming Gemma4-like engine that does NOT accept `tools` kwarg
    class _GemmaLikeNoToolsEngine:
        model_name = "gemma4-no-tools"

        def __init__(self) -> None:
            self.seen_prompts: list[Any] = []

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 128,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int = 42,
            json_schema: Any = None,
            mode: Any = None,
            speculative: Any = None,
            whitespace_flexible: Any = None,
            use_chat_template: bool = True,
            enable_thinking: bool = False,
        ) -> _MockBatchResult:
            self.seen_prompts.append(prompts[0])
            return _MockBatchResult(
                items=[_MockGenItem(text="Gemma4 answer", prompt_tokens=50, completion_tokens=3)]
            )

    gemma_eng = _GemmaLikeNoToolsEngine()
    gemma_adapter = OpenAIChatAdapter(gemma_eng, model_name="gemma4-no-tools", default_whitespace_flexible=None)

    base_unified = make_unified_handler(
        embedding_engines={"mock-embed-v1": emb_eng},
        chat_engines={"qwen4-local": chat_adapter, "gemma4-no-tools": gemma_adapter},
        default_embedding_model="mock-embed-v1",
        default_chat_model="qwen4-local",
        max_body_bytes=16384,
    )
    handler = attach_anthropic_routes(
        base_unified,
        chat_engines={"qwen4-local": chat_adapter, "gemma4-no-tools": gemma_adapter},
        default_chat_model="qwen4-local",
    )

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None) as srv:
        # Existing OpenAI GET routes
        st, _, raw = _http_raw(srv.host, srv.port, "GET", "/health")
        assert st == 200 and "chat_models" in json.loads(raw)
        st, _, raw = _http_raw(srv.host, srv.port, "GET", "/v1/models")
        assert st == 200 and len(json.loads(raw)["data"]) == 3

        # Existing OpenAI /v1/embeddings
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/embeddings",
            {"model": "mock-embed-v1", "input": "hello"},
        )
        assert st == 200
        assert json.loads(raw)["object"] == "list"

        # Existing OpenAI /v1/chat/completions (non-streaming + SSE with [DONE])
        chat_eng.next_item = _MockGenItem(text="OpenAI OK", prompt_tokens=10, completion_tokens=2)
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-local", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 200
        assert json.loads(raw)["choices"][0]["message"]["content"] == "OpenAI OK"

        chat_eng.next_stream_chunks = [
            {"delta": {"content": "OAI "}},
            {"delta": {"content": "SSE"}, "finish_reason": "stop", "completion_tokens": 2},
        ]
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-local", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 200
        oai_chunks, saw_done = _parse_openai_sse(raw)
        assert saw_done is True
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in oai_chunks) == "OAI SSE"

        # Existing OpenAI error envelope unchanged (no top-level "type": "error")
        st, _, raw = _http_raw(srv.host, srv.port, "POST", "/v1/chat/completions", {"messages": []})
        assert st == 400
        oai_err = json.loads(raw)
        assert "type" not in oai_err and oai_err["error"]["type"] == "invalid_request_error"

        # Anthropic /v1/messages routed to non-streaming Gemma4-like engine (injects canonical tools into system!)
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "gemma4-no-tools",
                "max_tokens": 64,
                "stream": True,  # Also tests non-streaming engine wrapped into Anthropic SSE!
                "tools": [{"name": "ping", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}}],
                "messages": [{"role": "user", "content": "Ping"}],
            },
        )
        assert st == 200
        g_events = _parse_anthropic_sse(raw)
        assert g_events[0][0] == "message_start"
        assert g_events[-1][0] == "message_stop"
        assert any(
            n == "content_block_delta" and p["delta"].get("text") == "Gemma4 answer"
            for n, p in g_events
        )
        assert "<tools>" in gemma_eng.seen_prompts[-1][0]["content"]

        # Anthropic 404 on unknown model
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {"model": "does-not-exist", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 404
        err404 = json.loads(raw)
        assert err404["type"] == "error" and err404["error"]["type"] == "not_found_error"

        # Anthropic 404 on unknown subpath
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages/unknown_endpoint",
            {"model": "qwen4-local"},
        )
        assert st == 404
        assert json.loads(raw)["error"]["type"] == "not_found_error"

        # Anthropic 400 on malformed JSON body
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            b"{not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert st == 400
        err400 = json.loads(raw)
        assert err400["type"] == "error" and err400["error"]["type"] == "invalid_request_error"

        # Anthropic 413 on oversized body (> 16384 bytes)
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {"model": "qwen4-local", "max_tokens": 16, "messages": [{"role": "user", "content": "A" * 20000}]},
        )
        assert st == 413
        err413 = json.loads(raw)
        assert err413["type"] == "error" and err413["error"]["type"] == "request_too_large"


# ---------------------------------------------------------------------------
# 4. Part B: `prefix_pin_spec` (`PinnedPrefixTree`) Tests
# ---------------------------------------------------------------------------


def test_chunked_encoding_concurrent_requests_multi_tool_and_midstream_error() -> None:
    """Verify HTTP/1.1 chunked body, concurrent Anthropic+OpenAI traffic, multi-tool SSE,
    stop_reason mappings (`max_tokens`, `refusal`), >4 cache_control guard, and mid-stream SSE error.
    """
    import concurrent.futures

    eng = _LiveMockQwen4Engine()
    adapter = FastQwen4OpenAIAdapter(eng, model_name="fast-qwen4-mock")
    handler = attach_anthropic_routes(make_chat_handler(adapter), adapter=adapter)

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None) as srv:
        # 1. Chunked Transfer-Encoding request body on /v1/messages
        eng.next_item = _MockGenItem(
            text="",
            finish_reason="tool_calls",
            prompt_tokens=80,
            completion_tokens=20,
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "t_a", "arguments": "{}"}},
                {"id": "call_2", "type": "function", "function": {"name": "t_b", "arguments": '{"n":2}'}},
            ],
        )
        req_bytes = json.dumps(
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 64,
                "tools": [
                    {"name": "t_b", "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
                    {"name": "t_a", "input_schema": {"type": "object", "properties": {}}},
                ],
                "messages": [{"role": "user", "content": "Call both tools"}],
            }
        ).encode("utf-8")
        chunked_body = (
            f"{len(req_bytes[:40]):x}\r\n".encode("ascii")
            + req_bytes[:40]
            + b"\r\n"
            + f"{len(req_bytes[40:]):x}\r\n".encode("ascii")
            + req_bytes[40:]
            + b"\r\n0\r\n\r\n"
        )
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            chunked_body,
            headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
        )
        assert st == 200
        resp_multi = json.loads(raw)
        assert resp_multi["stop_reason"] == "tool_use"
        assert len(resp_multi["content"]) == 2
        assert resp_multi["content"][0] == {"type": "tool_use", "id": "toolu_1", "name": "t_a", "input": {}}
        assert resp_multi["content"][1] == {"type": "tool_use", "id": "toolu_2", "name": "t_b", "input": {"n": 2}}

        # 2. stop_reason mappings: length -> max_tokens, content_filter -> refusal
        eng.next_item = _MockGenItem(text="Truncated", finish_reason="length", prompt_tokens=20, completion_tokens=64)
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {"model": "fast-qwen4-mock", "max_tokens": 64, "messages": [{"role": "user", "content": "long"}]},
        )
        assert st == 200 and json.loads(raw)["stop_reason"] == "max_tokens"

        eng.next_item = _MockGenItem(text="Cannot comply", finish_reason="content_filter", prompt_tokens=20, completion_tokens=2)
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {"model": "fast-qwen4-mock", "max_tokens": 64, "messages": [{"role": "user", "content": "bad"}]},
        )
        assert st == 200 and json.loads(raw)["stop_reason"] == "refusal"

        # 3. >4 cache_control breakpoints rejected fail-closed with 400
        st, _, raw = _http_raw(
            srv.host,
            srv.port,
            "POST",
            "/v1/messages",
            {
                "model": "fast-qwen4-mock",
                "max_tokens": 32,
                "system": [
                    {"type": "text", "text": f"s{i}", "cache_control": {"type": "ephemeral"}}
                    for i in range(5)
                ],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert st == 400 and json.loads(raw)["error"]["type"] == "invalid_request_error"

        # 4. Mid-stream error AFTER first token emits valid Anthropic SSE `event: error`
        def _boom_stream(messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[dict[str, Any]]:
            yield {"delta": {"content": "Partial "}, "prompt_tokens": 12}
            raise RuntimeError("GPU reset mid-decode")

        orig_stream = eng.generate_chat_stream
        eng.generate_chat_stream = _boom_stream  # type: ignore[method-assign]
        try:
            st, _, raw_mid = _http_raw(
                srv.host,
                srv.port,
                "POST",
                "/v1/messages",
                {"model": "fast-qwen4-mock", "max_tokens": 32, "stream": True, "messages": [{"role": "user", "content": "go"}]},
            )
            assert st == 200
            mid_events = _parse_anthropic_sse(raw_mid)
            assert mid_events[0][0] == "message_start"
            assert mid_events[-1][0] == "error"
            assert mid_events[-1][1]["error"]["type"] == "api_error"
            assert "GPU reset mid-decode" in mid_events[-1][1]["error"]["message"]
        finally:
            eng.generate_chat_stream = orig_stream  # type: ignore[method-assign]

        # 5. Concurrent mixed Anthropic + OpenAI requests on live ThreadingHTTPServer
        eng.next_item = _MockGenItem(text="Concurrent OK", finish_reason="stop", prompt_tokens=64, completion_tokens=4, cached_tokens=32, prefill_tok_s=3200.0)

        def _worker(i: int) -> int:
            if i % 2 == 0:
                status, _, data = _http_raw(
                    srv.host,
                    srv.port,
                    "POST",
                    "/v1/messages",
                    {"model": "fast-qwen4-mock", "max_tokens": 32, "messages": [{"role": "user", "content": f"msg {i}"}]},
                )
                assert json.loads(data)["content"][0]["text"] == "Concurrent OK"
                return status
            status, _, data = _http_raw(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {"model": "fast-qwen4-mock", "messages": [{"role": "user", "content": f"oai {i}"}]},
            )
            assert json.loads(data)["choices"][0]["message"]["content"] == "Concurrent OK"
            return status

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(_worker, range(16)))
        assert statuses == [200] * 16


# ---------------------------------------------------------------------------
# 5. End-to-End Automatic `cache_control` Breakpoint Pinning (`fs-swhw` Part B)
# ---------------------------------------------------------------------------


def test_anthropic_messages_auto_pins_real_prefix_tree_via_encode_prompts_and_survives_lru() -> None:
    """Verify `dispatch_anthropic_messages` auto-pins `cache_control` breakpoints on a real `PrefixTree`
    matching `FastGemma4Engine.encode_prompts` (list-of-messages, NOT flattened string) and keeps
    canonicalized system+tools prefix hot across heavy unpinned LRU thrashing and permuted tool keys.
    """
    from fast_shared.anthropic_api import dispatch_anthropic_messages

    class _GemmaStyleAutoPinEngine:
        model_name = "gemma4-autopin-mock"

        def __init__(self) -> None:
            # chunk_tokens=32, 100 bytes/chunk, byte_budget=3200 -> pin_byte_budget=1600 (<= 16 chunks)
            self.prefix_tree = PrefixTree(chunk_tokens=32, byte_budget=3200, max_pinned_ratio=0.50)
            self.encode_calls: list[tuple[list[Any], dict[str, Any]]] = []

        def _format_chat(self, msgs: list[dict[str, Any]], *, enable_thinking: bool = False) -> str:
            parts: list[str] = ["<bos>"]
            for m in msgs:
                parts.append(f"<start_of_turn>{m['role']}\n{m.get('content', '')}<end_of_turn>\n")
            parts.append("<start_of_turn>model\n")
            if enable_thinking:
                parts.append("<thought>\n")
            return "".join(parts)

        def encode_prompts(
            self,
            prompts: list[Any],
            *,
            system_prompt: str | None = None,
            use_chat_template: bool = True,
            enable_thinking: bool = False,
        ) -> list[list[int]]:
            self.encode_calls.append(
                (
                    list(prompts),
                    {
                        "system_prompt": system_prompt,
                        "use_chat_template": use_chat_template,
                        "enable_thinking": enable_thinking,
                    },
                )
            )
            out: list[list[int]] = []
            for item in prompts:
                if isinstance(item, str):
                    # Mirrors FastGemma4Engine string-prompt wrapping (must NOT be hit for Anthropic chat msgs!)
                    content = f"{system_prompt}\n\n{item}" if system_prompt else item
                    rendered = self._format_chat([{"role": "user", "content": content}], enable_thinking=enable_thinking)
                else:
                    msgs = list(item)
                    if system_prompt and msgs and msgs[0].get("role") not in ("system", "developer"):
                        msgs = [{"role": "system", "content": system_prompt}] + msgs
                    rendered = self._format_chat(msgs, enable_thinking=enable_thinking)
                out.append([b for b in rendered.encode("utf-8")])
            return out

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            system_prompt: str | None = None,
            max_tokens: int = 64,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int = 42,
            json_schema: Any = None,
            mode: Any = None,
            speculative: Any = None,
            whitespace_flexible: Any = None,
            use_chat_template: bool = True,
            enable_thinking: bool = False,
        ) -> _MockBatchResult:
            ids = self.encode_prompts(
                prompts,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
            )[0]
            ct = self.prefix_tree.chunk_tokens
            match = self.prefix_tree.match(ids, needs_snapshot=False)
            self.prefix_tree.record(match, restored=not match.is_empty)
            parent: str | None = None
            n_chunks = len(ids) // ct
            for d in range(1, n_chunks + 1):
                c_toks = ids[(d - 1) * ct : d * ct]
                k = self.prefix_tree.insert(parent=parent, tokens=c_toks, depth=d, chunk=b"k" * 100)
                if k is None:
                    break
                parent = k
            return _MockBatchResult(
                items=[
                    _MockGenItem(
                        text="Pinned OK",
                        prompt_tokens=len(ids),
                        completion_tokens=4,
                        cached_tokens=match.reused_tokens,
                        prefill_tok_s=2000.0,
                    )
                ],
                stats={"prefix_reused_tokens": match.reused_tokens, "prefill_tok_s": 2000.0},
            )

    eng = _GemmaStyleAutoPinEngine()
    adapter = OpenAIChatAdapter(eng, model_name="gemma4-autopin-mock", default_whitespace_flexible=None)

    # System prompt (~140 bytes -> 4+ chunks of 32 tokens) + 1 tool + long user message (~120 bytes)
    sys_text = "System instructions for local coding assistant. " * 3
    tool_spec = [
        {
            "name": "read_file",
            "description": "Read a workspace file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["limit", "path"],
            },
        }
    ]
    req_turn1 = {
        "model": "gemma4-autopin-mock",
        "max_tokens": 64,
        "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "tools": tool_spec,
        "messages": [{"role": "user", "content": "Volatile turn-1 user query padding text. " * 4}],
    }
    res1 = dispatch_anthropic_messages(adapter, req_turn1)
    assert res1.status == 200 and res1.payload is not None
    # Verify encode_prompts received list-of-message prompts (not flattened strings)
    assert all(isinstance(p, list) for call_prompts, _ in eng.encode_calls for p in call_prompts)
    # Verify system+tools prefix chunks were auto-pinned (and volatile turn-1 user chunks were NOT pinned!)
    assert len(eng.prefix_tree.pinned_keys) == 1
    assert 0 < eng.prefix_tree.pinned_bytes_held <= eng.prefix_tree.pin_byte_budget
    pinned_before = eng.prefix_tree.pinned_keys[0]
    pinned_depth = eng.prefix_tree._nodes[pinned_before].depth
    turn1_total_chunks = len(eng.encode_prompts([eng.encode_calls[0][0][0]])[0]) // 32
    assert 4 <= pinned_depth < turn1_total_chunks  # Only system+tools chunks pinned; volatile user tail left unpinned!

    # Flood PrefixTree with 45 distinct unpinned 1-chunk queries (4500 bytes >> 3200 RAM budget)
    for bg in range(45):
        base = 50000 + bg * 64
        eng.prefix_tree.insert(
            parent=None,
            tokens=[base + j for j in range(32)],
            depth=1,
            chunk=b"n" * 100,
        )
        assert eng.prefix_tree.bytes_held <= eng.prefix_tree.byte_budget
        assert eng.prefix_tree.pinned_bytes_held <= eng.prefix_tree.pin_byte_budget

    # Turn 2 with PERMUTED tool keys + brand new user query MUST hit the pinned canonical prefix!
    permuted_tool = [
        {
            "input_schema": {
                "required": ["path", "limit"],
                "properties": {"limit": {"type": "integer"}, "path": {"type": "string"}},
                "type": "object",
            },
            "description": "Read a workspace file",
            "name": "read_file",
        }
    ]
    req_turn2 = {
        "model": "gemma4-autopin-mock",
        "max_tokens": 64,
        "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "tools": permuted_tool,
        "messages": [{"role": "user", "content": "Completely different turn-2 user prompt!"}],
    }
    res2 = dispatch_anthropic_messages(adapter, req_turn2)
    assert res2.status == 200 and res2.payload is not None
    assert res2.payload["usage"]["cache_read_input_tokens"] >= pinned_depth * 32
    assert res2.payload["fast_silicon"]["estimated_prefill_saved_ms"] > 0.0


def test_anthropic_streaming_auto_pins_and_syncs_disk_store_plus_graceful_fallback(tmp_path: Path) -> None:
    """Verify streaming `/v1/messages` auto-pins on completion, syncs `PrefixDiskStore.pin_session`,
    skips pinning if prefill errors before chunk 0, supports Qwen4 `_rolling_cache` prefix trees,
    and never crashes when `encode_prompts` raises.
    """
    from fast_shared.anthropic_api import dispatch_anthropic_messages
    from fast_shared.prefix_disk import PrefixDiskStore

    ds = PrefixDiskStore(
        tmp_path / "stream_disk",
        disk_byte_budget=16 * 1024 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )

    class _StreamingPrefixTreeEngine:
        model_name = "qwen4-stream-pin"

        def __init__(self) -> None:
            self.tokenizer = _DeterministicCharTokenizer()
            self.chat_encoder = Qwen4ChatEncoder(self.tokenizer)
            self.prefix_tree = PrefixTree(
                chunk_tokens=32,
                byte_budget=2048,
                max_pinned_ratio=0.50,
                disk_store=ds,
            )
            self.fail_prefill = False

        def generate_chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[dict[str, Any]]:
            if self.fail_prefill:
                raise RuntimeError("prefill failed before first token")
            ids = self.chat_encoder.render_tokens(
                messages,
                tools=kwargs.get("tools"),
                add_generation_prompt=True,
                enable_thinking=kwargs.get("enable_thinking"),
            )
            ct = self.prefix_tree.chunk_tokens
            parent: str | None = None
            for d in range(1, min(4, len(ids) // ct) + 1):
                k = self.prefix_tree.insert(
                    parent=parent,
                    tokens=ids[(d - 1) * ct : d * ct],
                    depth=d,
                    chunk=np.ones((32,), dtype=np.float32),
                )
                if k is None:
                    break
                parent = k
            yield {"delta": {"content": "Streamed "}, "prompt_tokens": len(ids), "prefill_tok_s": 2000.0}
            yield {"delta": {"content": "OK"}, "completion_tokens": 2, "finish_reason": "stop"}

    eng = _StreamingPrefixTreeEngine()
    adapter = FastQwen4OpenAIAdapter(eng, model_name="qwen4-stream-pin")

    # 1. Failed prefill before chunk 0 -> does NOT pin RAM nodes
    eng.fail_prefill = True
    req_stream = {
        "model": "qwen4-stream-pin",
        "max_tokens": 32,
        "stream": True,
        "system": [{"type": "text", "text": "Streaming cached system prompt. " * 4, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hello stream"}],
    }
    res_fail = dispatch_anthropic_messages(adapter, req_stream)
    assert res_fail.is_sse and res_fail.sse_events is not None
    with pytest.raises(RuntimeError, match="prefill failed"):
        list(res_fail.sse_events)
    assert eng.prefix_tree.pinned_keys == ()

    # 2. Successful stream -> auto-pins cached breakpoint in RAM AND pins session in PrefixDiskStore
    eng.fail_prefill = False
    res_ok = dispatch_anthropic_messages(adapter, req_stream)
    assert res_ok.is_sse and res_ok.sse_events is not None
    events = list(res_ok.sse_events)
    assert events[0][0] == "message_start"
    assert events[-1][0] == "message_stop"
    assert len(eng.prefix_tree.pinned_keys) == 1
    assert 0 < eng.prefix_tree.pinned_bytes_held <= eng.prefix_tree.pin_byte_budget
    assert len(ds._pinned_sessions) == 1

    # 3. Rolling-cache engine (FastQwen4Engine shape) + graceful fallback on broken encoder
    rolling_pt = PrefixTree(chunk_tokens=32, byte_budget=2048, max_pinned_ratio=0.50)
    tok = _DeterministicCharTokenizer()
    enc = Qwen4ChatEncoder(tok)

    class _RollingCacheMockEngine:
        model_name = "qwen4-rolling-mock"

        def __init__(self) -> None:
            self.tokenizer = tok
            self.chat_encoder = enc
            self._rolling_cache: dict[tuple[int, str], Any] = {}

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> _MockBatchResult:
            # Lazily populate _rolling_cache on first generate_batch just like FastQwen4Engine
            self._rolling_cache[(1, "gpu")] = SimpleNamespace(prefix_tree=rolling_pt)
            ids = self.chat_encoder.render_tokens(prompts[0], tools=kwargs.get("tools"), add_generation_prompt=True)
            parent: str | None = None
            for d in range(1, min(3, len(ids) // 32) + 1):
                parent = rolling_pt.insert(parent=parent, tokens=ids[(d - 1) * 32 : d * 32], depth=d, chunk=b"r" * 100)
            return _MockBatchResult(items=[_MockGenItem(text="Rolling OK", prompt_tokens=len(ids), completion_tokens=2)])

    r_eng = _RollingCacheMockEngine()
    res_r = dispatch_anthropic_messages(
        r_eng,
        {
            "model": "qwen4-rolling-mock",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "Rolling system context " * 5, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "Go"}],
        },
    )
    assert res_r.status == 200
    assert len(rolling_pt.pinned_keys) == 1

    class _BrokenEncoderEngine:
        model_name = "broken-enc-mock"
        prefix_tree = PrefixTree(chunk_tokens=32, byte_budget=1024)

        def encode_prompts(self, *args: Any, **kwargs: Any) -> list[list[int]]:
            raise RuntimeError("tokenizer exploded")

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> _MockBatchResult:
            return _MockBatchResult(items=[_MockGenItem(text="Still 200 OK", prompt_tokens=20, completion_tokens=3)])

    res_broken = dispatch_anthropic_messages(
        _BrokenEncoderEngine(),
        {
            "model": "broken-enc-mock",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "Test"}],
        },
    )
    assert res_broken.status == 200
    assert res_broken.payload is not None and res_broken.payload["content"] == [{"type": "text", "text": "Still 200 OK"}]



