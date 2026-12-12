"""CPU unit tests for `fast_qwen4.server` (`FastQwen4Server`, `FastQwen4OpenAIAdapter`, SSE, coalescing, tools)."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Iterator

import mlx.core as mx
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4OpenAIAdapter,
    FastQwen4Server,
    GenerationBatchResult,
    GenerationItem,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    make_qwen4_handler,
)
from fast_qwen4._head import HeadRows
from fast_qwen4.chat import normalize_openai_tool_calls
from fast_qwen4.grammar import Qwen4GrammarHelper

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F811


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(23)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get forecast",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
            },
            "required": ["city"],
        },
    },
}

TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get time",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}},
    },
}


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def _read_sse_event(resp: http.client.HTTPResponse) -> str | None:
    """Read one SSE `data: ...` payload terminated by a blank line."""
    data_lines: list[str] = []
    while True:
        raw = resp.readline()
        if not raw:
            return "\n".join(data_lines) if data_lines else None
        line = raw.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data_lines:
                return "\n".join(data_lines)
            continue
        if line.startswith("data: "):
            data_lines.append(line[6:])


def test_server_health_models_and_json_schema_forwarding() -> None:
    class _SchemaCaptureEngine:
        model_name = "qwen4-test-model"
        gdn_state_mode = "fp32"
        new_to_old = [0, 1, 2, 3]
        model = SimpleNamespace(vocab_size=4, mtp=object())

        def __init__(self) -> None:
            self.calls: list[tuple[list[Any], dict[str, Any]]] = []

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            self.calls.append((list(prompts), dict(kwargs)))
            items = [
                GenerationItem(
                    text='{"city": "Boston"}',
                    token_ids=[1, 2],
                    finish_reason="stop",
                    prompt_tokens=9,
                    completion_tokens=4,
                    parsed={"city": "Boston"},
                    valid_json=True,
                    valid_schema=True,
                )
                for _ in prompts
            ]
            return GenerationBatchResult(items=items, stats={"docs": len(items)})

    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    eng = _SchemaCaptureEngine()
    with FastQwen4Server(eng, host="127.0.0.1", port=0) as srv:
        assert isinstance(srv.adapter, FastQwen4OpenAIAdapter)
        status, health = _http_json(srv.host, srv.port, "GET", "/health")
        assert status == 200
        assert health["model"] == "qwen4-test-model"
        assert health["gdn_state_mode"] == "fp32"
        assert health["has_mtp"] is True
        assert health["vocab_out"] == 4
        assert health["max_batch_size"] == 8

        status, models = _http_json(srv.host, srv.port, "GET", "/v1/models")
        assert status == 200
        assert models["data"] == [
            {"id": "qwen4-test-model", "object": "model", "owned_by": "qwen"}
        ]
        status, model_ok = _http_json(srv.host, srv.port, "GET", "/v1/models/qwen4-test-model")
        assert status == 200 and model_ok["id"] == "qwen4-test-model"
        status, _ = _http_json(srv.host, srv.port, "GET", "/v1/models/does-not-exist")
        assert status == 404

        status, payload = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Where?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "loc", "schema": schema},
                },
            },
        )
        assert status == 200
        assert payload["choices"][0]["message"]["content"] == '{"city": "Boston"}'
        assert payload["choices"][0]["finish_reason"] == "stop"
        assert payload["usage"] == {
            "prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        assert payload["fast_qwen4"]["coalesced_batch_size"] == 1
        assert len(eng.calls) == 1
        assert eng.calls[0][1]["json_schema"] == schema
        assert eng.calls[0][1]["whitespace_flexible"] is None


def test_server_tools_roundtrip_no_call_and_incomplete_markup(toy_dir: Path) -> None:  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)

    class _ToolParsingEngine:
        model_name = "qwen4-tools"

        def __init__(self) -> None:
            self.seen_messages: list[list[dict[str, Any]]] = []
            self.next_raw_text = ""
            self.next_finish = "stop"

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            self.seen_messages.append(list(prompts[0]))
            tools = kwargs.get("tools")
            ids = tok.encode(self.next_raw_text, allow_special=True)
            item = GenerationItem(
                text=tok.decode(ids, skip_special_tokens=True),
                token_ids=ids,
                finish_reason=self.next_finish,
                prompt_tokens=12,
                completion_tokens=len(ids),
            )
            # Reuse the real assistant parser + normalization path.
            from fast_qwen4.engine import _apply_assistant_parsing

            _apply_assistant_parsing(
                item,
                tok,
                tools=tools,
                effort=kwargs.get("reasoning_effort", "off"),
            )
            return GenerationBatchResult(items=[item], stats={"docs": 1})

    eng = _ToolParsingEngine()
    with FastQwen4Server(eng, host="127.0.0.1", port=0) as srv:
        # 1. Complete tool call -> content=None, finish_reason="tool_calls", typed args after json.loads.
        eng.next_raw_text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\nBoston\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=metric>\ntrue\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        status, resp1 = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Weather in Boston for 3 days?"}],
                "tools": [WEATHER_TOOL],
            },
        )
        assert status == 200
        choice1 = resp1["choices"][0]
        assert choice1["finish_reason"] == "tool_calls"
        assert choice1["message"]["content"] is None
        tcs = choice1["message"]["tool_calls"]
        assert len(tcs) == 1
        tc = tcs[0]
        assert tc["id"].startswith("call_")
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        assert isinstance(tc["function"]["arguments"], str)
        assert json.loads(tc["function"]["arguments"]) == {
            "city": "Boston",
            "days": 3,
            "metric": True,
        }

        # 2. Follow-up request carrying assistant tool_calls + role="tool" with returned tool_call_id.
        eng.next_raw_text = "It is 18C in Boston."
        followup_messages = [
            {"role": "user", "content": "Weather in Boston for 3 days?"},
            choice1["message"],
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps({"temp_c": 18}),
            },
        ]
        status, resp2 = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"messages": followup_messages, "tools": [WEATHER_TOOL]},
        )
        assert status == 200
        assert resp2["choices"][0]["finish_reason"] == "stop"
        assert resp2["choices"][0]["message"]["content"] == "It is 18C in Boston."
        assert "tool_calls" not in resp2["choices"][0]["message"]
        assert eng.seen_messages[-1][2]["tool_call_id"] == tc["id"]

        # 3. Incomplete tool markup -> MUST NOT emit a call ID or finish_reason="tool_calls".
        eng.next_raw_text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nBoston"
        eng.next_finish = "length"
        status, resp3 = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [WEATHER_TOOL],
            },
        )
        assert status == 200
        choice3 = resp3["choices"][0]
        assert choice3["finish_reason"] == "length"
        assert "tool_calls" not in choice3["message"]


def test_server_thinking_precedence_and_400_validation() -> None:
    class _ThinkingSpyEngine:
        model_name = "qwen4-think"

        def __init__(self) -> None:
            self.kwargs_log: list[dict[str, Any]] = []

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            self.kwargs_log.append(dict(kwargs))
            items = [
                GenerationItem(
                    text="42",
                    token_ids=[1],
                    finish_reason="stop",
                    prompt_tokens=6,
                    completion_tokens=5,
                    reasoning="step by step" if kwargs.get("enable_thinking") else None,
                )
                for _ in prompts
            ]
            return GenerationBatchResult(items=items, stats={"docs": len(items)})

    eng = _ThinkingSpyEngine()
    with FastQwen4Server(eng, host="127.0.0.1", port=0) as srv:
        # Omitted controls -> off.
        status, r0 = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "q"}]},
        )
        assert status == 200
        assert eng.kwargs_log[-1]["enable_thinking"] is False
        assert eng.kwargs_log[-1]["reasoning_effort"] == "off"
        assert "thinking_budget_tokens" not in eng.kwargs_log[-1]
        assert "reasoning" not in r0["choices"][0]["message"]

        # Positive thinking budget without effort -> high + separate reasoning & content.
        status, r1 = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "q"}],
                "extra_body": {"thinking_budget_tokens": 48, "answer_max_tokens": 64},
            },
        )
        assert status == 200
        assert eng.kwargs_log[-1]["enable_thinking"] is True
        assert eng.kwargs_log[-1]["reasoning_effort"] == "high"
        assert eng.kwargs_log[-1]["thinking_budget_tokens"] == 48
        assert eng.kwargs_log[-1]["answer_max_tokens"] == 64
        assert r1["choices"][0]["message"]["reasoning"] == "step by step"
        assert r1["choices"][0]["message"]["content"] == "42"

        # Non-off effort without budget -> default 512 thinking cap.
        status, _ = _http_json(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "q"}],
                "reasoning_effort": "low",
            },
        )
        assert status == 200
        assert eng.kwargs_log[-1]["enable_thinking"] is True
        assert eng.kwargs_log[-1]["reasoning_effort"] == "low"
        assert eng.kwargs_log[-1]["thinking_budget_tokens"] == 512

        # All malformed / conflicting requests must return HTTP 400 without calling the engine.
        calls_before = len(eng.kwargs_log)
        bad_bodies: list[dict[str, Any]] = [
            {"messages": [{"role": "user", "content": "q"}], "response_format": "json"},
            {"messages": [{"role": "user", "content": "q"}], "response_format": {"type": "bogus"}},
            {
                "messages": [{"role": "user", "content": "q"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x"}},
            },
            {
                "messages": [{"role": "user", "content": "q"}],
                "tools": [WEATHER_TOOL],
                "response_format": {"type": "json_object"},
            },
            {
                "messages": [{"role": "user", "content": "q"}],
                "enable_thinking": False,
                "reasoning_effort": "high",
            },
            {
                "messages": [{"role": "user", "content": "q"}],
                "enable_thinking": False,
                "thinking_budget_tokens": 32,
            },
            {
                "messages": [{"role": "user", "content": "q"}],
                "reasoning_effort": "off",
                "thinking_budget_tokens": 32,
            },
            {"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "ultra"},
            {"messages": [{"role": "user", "content": "q"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "q"}], "answer_max_tokens": 0},
            {"messages": [{"role": "user", "content": "q"}], "thinking_budget_tokens": -1},
            {"messages": [{"role": "user", "content": "q"}], "tools": [{"type": "bogus"}]},
            {"messages": [{"role": "user", "content": "q"}], "tools": [{"type": "function", "function": {}}]},
        ]
        for bad in bad_bodies:
            st, err = _http_json(srv.host, srv.port, "POST", "/v1/chat/completions", bad)
            assert st == 400, f"Expected 400 for {bad}, got {st}: {err}"
            assert "error" in err
        assert len(eng.kwargs_log) == calls_before


def test_server_concurrent_coalescing_and_batch_isolation() -> None:
    class _CoalesceEngine:
        model_name = "qwen4-coalesce"

        def __init__(self) -> None:
            self.calls: list[tuple[list[str], dict[str, Any]]] = []

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            tags = [p[0]["content"] for p in prompts]
            self.calls.append((tags, dict(kwargs)))
            items = [
                GenerationItem(
                    text=f"reply:{tag}",
                    token_ids=[1],
                    finish_reason="stop",
                    prompt_tokens=4,
                    completion_tokens=2,
                )
                for tag in tags
            ]
            return GenerationBatchResult(items=items, stats={"docs": len(items)})

    def _run_pair(body_a: dict[str, Any], body_b: dict[str, Any]) -> tuple[list[Any], list[dict[str, Any]]]:
        eng = _CoalesceEngine()
        # Wide coalescing window with cap=2: compatible pairs flush immediately once 2 arrive!
        with FastQwen4Server(eng, host="127.0.0.1", port=0, max_batch_size=2, coalesce_ms=150.0) as srv:
            barrier = threading.Barrier(2, timeout=5.0)

            def _send(body: dict[str, Any]) -> dict[str, Any]:
                barrier.wait()
                st, payload = _http_json(srv.host, srv.port, "POST", "/v1/chat/completions", body)
                assert st == 200
                return payload

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(_send, body_a)
                fb = pool.submit(_send, body_b)
                res_a, res_b = fa.result(timeout=10), fb.result(timeout=10)
            return eng.calls, [res_a, res_b]

    # 1. Compatible requests coalesce into 1 batch of 2 and keep distinct results.
    calls, res = _run_pair(
        {"messages": [{"role": "user", "content": "alpha"}], "max_tokens": 32},
        {"messages": [{"role": "user", "content": "beta"}], "max_tokens": 32},
    )
    assert len(calls) == 1
    assert set(calls[0][0]) == {"alpha", "beta"}
    assert res[0]["choices"][0]["message"]["content"] == "reply:alpha"
    assert res[1]["choices"][0]["message"]["content"] == "reply:beta"
    assert res[0]["fast_qwen4"]["coalesced_batch_size"] == 2
    assert res[1]["fast_qwen4"]["coalesced_batch_size"] == 2

    # 2. Different schemas split.
    s1 = {"type": "object", "properties": {"a": {"type": "integer"}}}
    s2 = {"type": "object", "properties": {"b": {"type": "string"}}}
    calls, _ = _run_pair(
        {"messages": [{"role": "user", "content": "a"}], "response_format": {"type": "json_schema", "json_schema": {"name": "s1", "schema": s1}}},
        {"messages": [{"role": "user", "content": "b"}], "response_format": {"type": "json_schema", "json_schema": {"name": "s2", "schema": s2}}},
    )
    assert len(calls) == 2

    # 3a. Different tool definitions MUST split.
    calls, _ = _run_pair(
        {"messages": [{"role": "user", "content": "a"}], "tools": [WEATHER_TOOL]},
        {"messages": [{"role": "user", "content": "b"}], "tools": [TIME_TOOL]},
    )
    assert len(calls) == 2

    # 3b. Same tools in permuted order canonicalize deterministically (fs-ck9l) and coalesce cleanly.
    calls, _ = _run_pair(
        {"messages": [{"role": "user", "content": "a"}], "tools": [WEATHER_TOOL, TIME_TOOL]},
        {"messages": [{"role": "user", "content": "b"}], "tools": [TIME_TOOL, WEATHER_TOOL]},
    )
    assert len(calls) == 1
    assert [t["function"]["name"] for t in calls[0][1]["tools"]] == ["get_time", "get_weather"]

    # 4. Different max_tokens split.
    calls, _ = _run_pair(
        {"messages": [{"role": "user", "content": "a"}], "max_tokens": 16},
        {"messages": [{"role": "user", "content": "b"}], "max_tokens": 64},
    )
    assert len(calls) == 2

    # 5. Different thinking budgets split.
    calls, _ = _run_pair(
        {"messages": [{"role": "user", "content": "a"}], "thinking_budget_tokens": 16},
        {"messages": [{"role": "user", "content": "b"}], "thinking_budget_tokens": 64},
    )
    assert len(calls) == 2


def test_server_sse_incremental_delivery_tools_errors_and_disconnect() -> None:
    # 1. Incremental SSE delivery proof: client receives reasoning + first content BEFORE gate is released!
    release_gate = threading.Event()
    disconnect_closed = threading.Event()
    disconnect_started = threading.Event()

    class _StreamingMockEngine:
        model_name = "qwen4-sse"

        def __init__(self) -> None:
            self.mode = "incremental"

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            return GenerationBatchResult(
                items=[
                    GenerationItem(
                        text="post-disconnect-ok",
                        token_ids=[1],
                        finish_reason="stop",
                        prompt_tokens=3,
                        completion_tokens=1,
                    )
                ],
                stats={"docs": 1},
            )

        def generate_chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[dict[str, Any]]:
            if self.mode == "incremental":
                yield {"reasoning": "plan"}
                yield {"content": "hello "}
                assert release_gate.wait(timeout=5.0), "Client did not release gate after receiving first delta"
                yield {"content": "world"}
                yield {"prompt_tokens": 7, "completion_tokens": 5, "finish_reason": "stop"}
            elif self.mode == "tools":
                yield {
                    "tool_calls": normalize_openai_tool_calls(
                        [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "NYC"}}}]
                    )
                }
                yield {"prompt_tokens": 8, "completion_tokens": 6, "finish_reason": "tool_calls"}
            elif self.mode == "pre_error_400":
                raise ValueError("invalid context length")
                yield  # pragma: no cover
            elif self.mode == "pre_error_500":
                raise RuntimeError("metal device lost")
                yield  # pragma: no cover
            elif self.mode == "disconnect":
                try:
                    disconnect_started.set()
                    for i in range(4000):
                        yield {"content": f"chunk-{i}-" + ("x" * 2048)}
                finally:
                    disconnect_closed.set()

    eng = _StreamingMockEngine()
    with FastQwen4Server(eng, host="127.0.0.1", port=0) as srv:
        # 1a. Incremental prose + reasoning + usage + [DONE]
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=10)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            assert "text/event-stream" in (resp.getheader("Content-Type") or "")

            ev0 = json.loads(_read_sse_event(resp) or "")
            ev1 = json.loads(_read_sse_event(resp) or "")
            ev2 = json.loads(_read_sse_event(resp) or "")

            # Received role, reasoning, AND first content delta BEFORE releasing completion!
            assert ev0["choices"][0]["delta"] == {"role": "assistant"}
            assert ev1["choices"][0]["delta"] == {"reasoning": "plan"}
            assert ev2["choices"][0]["delta"] == {"content": "hello "}
            cmpl_id = ev0["id"]
            assert ev1["id"] == cmpl_id and ev2["id"] == cmpl_id

            release_gate.set()

            ev3 = json.loads(_read_sse_event(resp) or "")
            ev4 = json.loads(_read_sse_event(resp) or "")
            done = _read_sse_event(resp)
            assert ev3["id"] == cmpl_id and ev3["choices"][0]["delta"] == {"content": "world"}
            assert ev4["id"] == cmpl_id and ev4["choices"][0]["finish_reason"] == "stop"
            assert ev4["usage"] == {
                "prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            assert done == "[DONE]"
        finally:
            conn.close()

        # 1b. Incremental tool_calls SSE
        eng.mode = "tools"
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=10)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"messages": [{"role": "user", "content": "w"}], "tools": [WEATHER_TOOL], "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            events = []
            while True:
                raw = _read_sse_event(resp)
                if raw is None or raw == "[DONE]":
                    break
                events.append(json.loads(raw))
            assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
            tc_delta = events[1]["choices"][0]["delta"]["tool_calls"][0]
            assert tc_delta["index"] == 0
            assert tc_delta["id"].startswith("call_")
            assert tc_delta["type"] == "function"
            assert tc_delta["function"]["name"] == "get_weather"
            assert json.loads(tc_delta["function"]["arguments"]) == {"city": "NYC"}
            assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
        finally:
            conn.close()

        # 1c. Pre-first-token errors return HTTP 400 / 500 JSON (NOT 200 SSE).
        eng.mode = "pre_error_400"
        st, err400 = _http_json(
            srv.host, srv.port, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "bad"}], "stream": True},
        )
        assert st == 400 and "invalid context length" in err400["error"]["message"]

        eng.mode = "pre_error_500"
        st, err500 = _http_json(
            srv.host, srv.port, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "bad"}], "stream": True},
        )
        assert st == 500 and "metal device lost" in err500["error"]["message"]

        # 1d. Mid-stream client disconnect closes generator and releases engine lock.
        eng.mode = "disconnect"
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "long"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert disconnect_started.wait(timeout=5.0)
        _ = _read_sse_event(resp)  # role
        _ = _read_sse_event(resp)  # first chunk
        resp.close()
        conn.close()  # Abrupt client disconnect (closing resp.fp + conn.sock drops the fd)!
        assert disconnect_closed.wait(timeout=5.0), "Generator was not closed on mid-stream disconnect"

        # Verify engine lock was released by immediately completing a follow-up request.
        st, after = _http_json(
            srv.host, srv.port, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "still alive"}]},
        )
        assert st == 200 and after["choices"][0]["message"]["content"] == "post-disconnect-ok"

    # 2. Completed-item tool SSE (engine without `generate_chat_stream`).
    class _BatchOnlyToolEngine:
        model_name = "qwen4-batch-sse"

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> GenerationBatchResult:
            tcs = normalize_openai_tool_calls(
                [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]
            )
            return GenerationBatchResult(
                items=[
                    GenerationItem(
                        text="",
                        token_ids=[1, 2],
                        finish_reason="tool_calls",
                        prompt_tokens=10,
                        completion_tokens=4,
                        tool_calls=tcs,
                    )
                ],
                stats={"docs": 1},
            )

    handler = make_qwen4_handler(_BatchOnlyToolEngine())
    assert handler is not None
    with FastQwen4Server(_BatchOnlyToolEngine(), host="127.0.0.1", port=0) as srv2:
        conn = http.client.HTTPConnection(srv2.host, srv2.port, timeout=10)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Paris?"}],
                        "tools": [WEATHER_TOOL],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            events = []
            while True:
                raw = _read_sse_event(resp)
                if raw is None or raw == "[DONE]":
                    break
                events.append(json.loads(raw))
            # Role -> tool_calls (no empty content chunk!) -> final stop+usage
            assert len(events) == 3
            assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
            tc0 = events[1]["choices"][0]["delta"]["tool_calls"][0]
            assert tc0["index"] == 0 and tc0["function"]["name"] == "get_weather"
            assert json.loads(tc0["function"]["arguments"]) == {"city": "Paris"}
            assert events[2]["choices"][0]["finish_reason"] == "tool_calls"
            assert events[2]["usage"] == {
                "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        finally:
            conn.close()


class _StreamScriptedModel(Qwen4LanguageModel):
    def __init__(self, vocab: int, script: list[int]) -> None:
        cfg = Qwen4Config(
            hidden_size=vocab,
            vocab_size=vocab,
            num_hidden_layers=0,
            layer_types=[],
            hc_lowrank=vocab,
            ple_layer_ids=[],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            indexer_head_dim=8,
            indexer_n_heads=2,
            indexer_budget=8,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            eos_token_id=0,
            bos_token_id=0,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
        )
        super().__init__(cfg)
        self.active_vocab_size = vocab
        self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
        self.script = iter(script)

    def forward_hidden(self, inputs: mx.array, cache: Any = None, **kwargs: Any) -> mx.array:
        idx = next(self.script)
        logits = mx.full((self.active_vocab_size,), -30.0, dtype=mx.bfloat16)
        logits[idx] = 30.0
        return logits[None, None]


def test_real_engine_generate_chat_stream_prose_json_thinking_and_tools(
    toy_dir: Path,  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _StreamScriptedModel(tok.mapped_vocab_size, [])
    with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=4096) as eng:
        # 1. Prose streaming
        prose_ids = tok.encode("ab") + [tok.eos_token_id]
        model.script = iter(prose_ids)
        chunks = list(eng.generate_chat_stream([{"role": "user", "content": "hi"}], max_tokens=16))
        content = "".join(c["content"] for c in chunks if "content" in c)
        assert content == "ab"
        assert chunks[-1]["finish_reason"] == "stop"
        assert chunks[-1]["completion_tokens"] == len(prose_ids) - 1

        # 2. Constrained JSON streaming
        schema = {
            "type": "object",
            "properties": {"x": {"enum": [1, 2]}},
            "required": ["x"],
            "additionalProperties": False,
        }
        helper = Qwen4GrammarHelper(tok, schema)
        target = tok.encode('{"x": 1}')
        model.script = iter(target[len(helper.upfront_ff) :] + [tok.eos_token_id])
        j_chunks = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "json"}],
                json_schema=schema,
                max_tokens=16,
            )
        )
        assert "".join(c["content"] for c in j_chunks if "content" in c) == '{"x": 1}'
        assert j_chunks[-1]["finish_reason"] == "stop"

        # 3. Two-pass thinking streaming (reasoning -> content)
        model.script = iter(tok.encode("ab", allow_special=True) + tok.encode("cd") + [tok.eos_token_id])
        t_chunks = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "think"}],
                reasoning_effort="high",
                thinking_budget_tokens=2,
                answer_max_tokens=16,
            )
        )
        assert "".join(c["reasoning"] for c in t_chunks if "reasoning" in c) == "ab"
        assert "".join(c["content"] for c in t_chunks if "content" in c) == "cd"
        assert t_chunks[-1]["finish_reason"] == "stop"

        # 4. Complete tool-call buffering -> single tool_calls chunk + finish_reason="tool_calls"
        tool_text = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nBoston\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        model.script = iter(tok.encode(tool_text, allow_special=True) + [tok.eos_token_id])
        tc_chunks = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "weather"}],
                tools=[WEATHER_TOOL],
                max_tokens=160,
            )
        )
        tool_events = [c["tool_calls"] for c in tc_chunks if "tool_calls" in c]
        assert len(tool_events) == 1
        assert tool_events[0][0]["id"].startswith("call_")
        assert tool_events[0][0]["function"]["name"] == "get_weather"
        assert json.loads(tool_events[0][0]["function"]["arguments"]) == {"city": "Boston"}
        assert tc_chunks[-1]["finish_reason"] == "tool_calls"

        # 5. Incomplete tool-call markup -> NO call ID emitted and finish_reason != "tool_calls"
        partial_tool = "<tool_call>\n<function=get_weather>\n<parameter=city>\nBos"
        partial_ids = tok.encode(partial_tool, allow_special=True)
        model.script = iter(partial_ids)
        inc_chunks = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "weather"}],
                tools=[WEATHER_TOOL],
                max_tokens=len(partial_ids),
            )
        )
        assert not any("tool_calls" in c for c in inc_chunks)
        assert inc_chunks[-1]["finish_reason"] == "length"
