"""CPU unit tests for upgraded OpenAI `/v1/chat/completions` and `UnifiedOpenAIServer` features:

1. Deterministic canonical OpenAI `tools` serialization (native-tools engines + system-injected engines).
2. `session_id` / `prompt_cache_key` forwarding for cross-turn `SessionSuffixTree` (and safe skip on legacy engines).
3. SALT-bounded `PrefixTree` auto-pinning via `prompt_cache_key` / `prompt_cache_retention` / message `cache_control`
   (including fail-closed `400` on malformed directives and LRU eviction immunity under distractors).
4. OpenAI `X-FastSilicon-*` wait-saved telemetry headers + standard `usage.prompt_tokens_details.cached_tokens`
   on both JSON and SSE streaming responses.
5. `UnifiedOpenAIServer` `/v1/lifecycle`, `/v1/lifecycle/evict` (per-model, evict-all, empty body, unknown model 404),
   and per-model lifecycle state in `/health` (with zero-overhead `404` when no lifecycle-managed engines exist).
"""

from __future__ import annotations

import http.client
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_shared.prefix_tree import PrefixTree
from fast_shared.server import (
    ManagedHTTPServer,
    OpenAIChatAdapter,
    UnifiedOpenAIServer,
    canonicalize_openai_tools,
    make_chat_handler,
)


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    empty_body: bool = False,
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if empty_body:
            payload = b""
            headers["Content-Length"] = "0"
        elif body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


class _FakePrefixEngine:
    """Mock engine backed by a real `PrefixTree` supporting `session_id`, `encode_prompts`, and cache stats."""

    model_name = "mock-gemma4"
    default_mode = "auto"
    ane_available = False

    def __init__(self, *, accept_tools: bool = False, accept_session_id: bool = True, byte_budget: int = 8192) -> None:
        self.prefix_tree = PrefixTree(chunk_tokens=4, byte_budget=byte_budget, admission_min_hits=1, max_pinned_ratio=0.50)
        self.calls: list[dict[str, Any]] = []
        self._accept_tools = accept_tools
        if accept_tools and accept_session_id:
            self.generate_batch = self._gen_tools_and_session  # type: ignore[method-assign]
        elif accept_tools:
            self.generate_batch = self._gen_tools_only  # type: ignore[method-assign]
        elif accept_session_id:
            self.generate_batch = self._gen_session_only  # type: ignore[method-assign]
        else:
            self.generate_batch = self._gen_legacy  # type: ignore[method-assign]

    def encode_prompts(
        self,
        prompts: list[Any],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
    ) -> list[list[int]]:
        _ = (use_chat_template, enable_thinking)
        out: list[list[int]] = []
        for p in prompts:
            parts: list[str] = []
            if system_prompt:
                parts.append(str(system_prompt))
            if isinstance(p, list):
                for m in p:
                    parts.append(f"{m.get('role')}:{m.get('content')}")
            else:
                parts.append(str(p))
            text = "\n".join(parts)
            # Deterministic word-level token IDs (>= 12 tokens so chunk_tokens=4 creates >= 3 chunks)
            toks = [100 + (abs(hash(w)) % 50000) for w in text.split()]
            out.append(toks or [1, 2, 3, 4])
        return out

    def _run_core(self, prompts: list[Any], *, system_prompt: str | None = None, tools: Any = None, session_id: str | None = None, **kw: Any) -> Any:
        self.calls.append({"prompts": prompts, "system_prompt": system_prompt, "tools": tools, "session_id": session_id, "kw": kw})
        ids = self.encode_prompts(prompts, system_prompt=system_prompt)[0]
        # Include tools text in tokens if native tools were passed
        if tools:
            t_toks = [200 + (abs(hash(w)) % 50000) for w in json.dumps(tools, sort_keys=True).split()]
            ids = t_toks + ids
        ct = self.prefix_tree.chunk_tokens
        limit = (len(ids) // ct) * ct
        match = self.prefix_tree.match(ids, limit=limit, needs_snapshot=False)
        reused = match.reused_tokens
        created = 0
        if reused < limit:
            parent = match.keys[-1] if match.keys else None
            start_chunk = len(match.keys)
            for c_idx in range(start_chunk, limit // ct):
                s0 = c_idx * ct
                chunk_arr = np.zeros((32,), dtype=np.float32)  # 128 bytes per chunk
                k = self.prefix_tree.insert(parent=parent, tokens=ids[s0 : s0 + ct], depth=c_idx + 1, chunk=chunk_arr)
                if k is None:
                    break
                parent = k
                created += ct
        item = SimpleNamespace(
            text="ok",
            prompt_tokens=len(ids),
            completion_tokens=4,
            finish_reason="stop",
            ttft_ms=12.5 if reused > 0 else 80.0,
        )
        stats = {
            "reused_tokens": reused,
            "cache_creation_input_tokens": created,
            "prefill_ms": 10.0 if reused > 0 else 75.0,
            "prefill_tok_s": 2000.0,
        }
        return SimpleNamespace(items=[item], stats=stats)

    def _gen_tools_and_session(self, prompts: list[Any], *, system_prompt: str | None = None, tools: Any = None, session_id: str | None = None, **kw: Any) -> Any:
        return self._run_core(prompts, system_prompt=system_prompt, tools=tools, session_id=session_id, **kw)

    def _gen_tools_only(self, prompts: list[Any], *, system_prompt: str | None = None, tools: Any = None, json_schema: Any = None, max_tokens: int = 512, temperature: float = 0.0, top_p: float = 1.0, seed: int = 42, mode: Any = None, speculative: Any = None, whitespace_flexible: Any = None, use_chat_template: bool = True, enable_thinking: bool = False) -> Any:
        _ = (json_schema, max_tokens, temperature, top_p, seed, mode, speculative, whitespace_flexible, use_chat_template, enable_thinking)
        return self._run_core(prompts, system_prompt=system_prompt, tools=tools)

    def _gen_session_only(self, prompts: list[Any], *, system_prompt: str | None = None, session_id: str | None = None, **kw: Any) -> Any:
        return self._run_core(prompts, system_prompt=system_prompt, session_id=session_id, **kw)

    def _gen_legacy(self, prompts: list[Any], *, system_prompt: str | None = None, json_schema: Any = None, max_tokens: int = 512, temperature: float = 0.0, top_p: float = 1.0, seed: int = 42, mode: Any = None, speculative: Any = None, whitespace_flexible: Any = None, use_chat_template: bool = True, enable_thinking: bool = False) -> Any:
        _ = (json_schema, max_tokens, temperature, top_p, seed, mode, speculative, whitespace_flexible, use_chat_template, enable_thinking)
        return self._run_core(prompts, system_prompt=system_prompt)


class _LifecycleMockEngine(_FakePrefixEngine):
    """Lifecycle-capable mock engine implementing `status()` and `evict_now()`."""

    def __init__(self, name: str) -> None:
        super().__init__(accept_session_id=True)
        self.model_name = name
        self.loaded = True
        self.evict_calls = 0

    def status(self) -> dict[str, Any]:
        return {"state": "READY" if self.loaded else "UNLOADED", "loaded": self.loaded, "evict_calls": self.evict_calls}

    def evict_now(self) -> bool:
        self.evict_calls += 1
        was = self.loaded
        self.loaded = False
        return was


def test_canonicalize_openai_tools_is_order_and_key_invariant() -> None:
    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "zeta_tool",
                "description": "Zeta tool",
                "parameters": {
                    "type": "object",
                    "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
                    "required": ["b", "a"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "alpha_tool",
                "description": "Alpha tool",
                "parameters": {"type": "object", "properties": {"x": {"type": "boolean"}}},
            },
        },
    ]
    tools_b = [
        {
            "function": {
                "parameters": {"properties": {"x": {"type": "boolean"}}, "type": "object"},
                "description": "Alpha tool",
                "name": "alpha_tool",
            },
            "type": "function",
        },
        {
            "function": {
                "parameters": {
                    "required": ["b", "a"],
                    "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                    "type": "object",
                },
                "name": "zeta_tool",
                "description": "Zeta tool",
            },
            "type": "function",
        },
    ]
    c_a = canonicalize_openai_tools(tools_a)
    c_b = canonicalize_openai_tools(tools_b)
    assert json.dumps(c_a, separators=(",", ":")) == json.dumps(c_b, separators=(",", ":"))
    assert [t["function"]["name"] for t in c_a] == ["alpha_tool", "zeta_tool"]
    # JSON Schema `required` is a set of property names -> canonically sorted too!
    assert c_a[1]["function"]["parameters"]["required"] == ["a", "b"]


def test_openai_chat_canonical_tools_session_id_pinning_and_telemetry() -> None:
    # Budget fits system+tools prefix comfortably within SALT 50% cap (~28%),
    # while 6 heavy distractors exceed total budget and evict any unpinned entries.
    eng = _FakePrefixEngine(accept_tools=False, accept_session_id=True, byte_budget=4096)
    adapter = OpenAIChatAdapter(eng, model_name="gemma4-e2b")
    handler_cls = make_chat_handler(adapter, enable_anthropic=True)

    tools_v1 = [
        {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "edit_file", "description": "Edit file", "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "path": {"type": "string"}}}}},
    ]
    tools_v2 = [
        {"function": {"parameters": {"properties": {"path": {"type": "string"}, "target": {"type": "string"}}, "type": "object"}, "name": "edit_file", "description": "Edit file"}, "type": "function"},
        {"function": {"parameters": {"properties": {"limit": {"type": "integer"}, "path": {"type": "string"}}, "type": "object"}, "name": "read_file", "description": "Read file"}, "type": "function"},
    ]

    with ManagedHTTPServer(handler_cls, host="127.0.0.1", port=0) as srv:
        # Turn 1: permuted tools v1 + prompt_cache_key -> pins system+tools prefix & forwards session_id
        st1, hdrs1, raw1 = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-e2b",
                "prompt_cache_key": "coding-agent-sess-1",
                "prompt_cache_retention": "24h",
                "tools": tools_v1,
                "messages": [
                    {"role": "system", "content": "You are a strict coding assistant helping with Apple Silicon kernels."},
                    {"role": "user", "content": "Turn one request asking about read_file usage."},
                ],
            },
        )
        assert st1 == 200
        assert eng.calls[-1]["session_id"] == "coding-agent-sess-1"
        assert "x-fastsilicon-ttft-ms" in hdrs1
        assert "x-fastsilicon-estimated-prefill-saved-ms" in hdrs1
        assert "x-fastsilicon-prefix-hash" in hdrs1
        assert "anthropic-version" not in hdrs1
        hash1 = hdrs1["x-fastsilicon-prefix-hash"]
        assert len(eng.prefix_tree.pinned_keys) >= 1
        assert eng.prefix_tree.pinned_bytes_held <= eng.prefix_tree.pin_byte_budget

        # Interleave 6 unrelated distractors to trigger LRU eviction on unpinned entries
        for i in range(6):
            st_d, _, _ = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gemma4-e2b",
                    "messages": [
                        {"role": "user", "content": " ".join(f"distractor_{i}_{k}" for k in range(28))},
                    ],
                },
            )
            assert st_d == 200

        # Turn 2: permuted tools v2 + explicit session_id -> STILL hits pinned prefix, same prefix hash, reports cached_tokens & wait saved!
        st2, hdrs2, raw2 = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-e2b",
                "prompt_cache_key": "coding-agent-sess-1",
                "session_id": "explicit-sess-2",
                "tools": tools_v2,
                "messages": [
                    {"role": "system", "content": "You are a strict coding assistant helping with Apple Silicon kernels."},
                    {"role": "user", "content": "Turn two request asking about edit_file usage."},
                ],
            },
        )
        assert st2 == 200
        assert eng.calls[-1]["session_id"] == "explicit-sess-2"
        assert hdrs2["x-fastsilicon-prefix-hash"] == hash1
        assert int(hdrs2["x-fastsilicon-cache-read-tokens"]) > 0
        assert float(hdrs2["x-fastsilicon-estimated-prefill-saved-ms"]) > 0.0
        body2 = json.loads(raw2)
        assert body2["usage"]["prompt_tokens_details"]["cached_tokens"] == int(hdrs2["x-fastsilicon-cache-read-tokens"])

        # Turn 3: Streaming SSE with include_usage=True also emits headers + cached_tokens
        st3, hdrs3, raw3 = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-e2b",
                "prompt_cache_key": "coding-agent-sess-1",
                "tools": tools_v2,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "system", "content": "You are a strict coding assistant helping with Apple Silicon kernels."},
                    {"role": "user", "content": "Turn three streaming check."},
                ],
            },
        )
        assert st3 == 200
        assert int(hdrs3["x-fastsilicon-cache-read-tokens"]) > 0
        assert '"cached_tokens"' in raw3
        assert "data: [DONE]" in raw3


def test_openai_native_tools_and_legacy_engine_compat_and_fail_closed() -> None:
    # Native-tools engine gets canonicalized tools kwarg; legacy engine without session_id does not crash.
    native_eng = _FakePrefixEngine(accept_tools=True, accept_session_id=False)
    legacy_eng = _FakePrefixEngine(accept_tools=False, accept_session_id=False)

    srv_native = ManagedHTTPServer(make_chat_handler(OpenAIChatAdapter(native_eng, model_name="qwen4")), host="127.0.0.1", port=0)
    srv_legacy = ManagedHTTPServer(make_chat_handler(OpenAIChatAdapter(legacy_eng, model_name="legacy")), host="127.0.0.1", port=0)
    with srv_native, srv_legacy:
        st_n, _, _ = _http_req(
            srv_native.host,
            srv_native.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "session_id": "ignored-safely-by-non-session-engine",
                "tools": [
                    {"type": "function", "function": {"name": "b_fn", "parameters": {"type": "object"}}},
                    {"type": "function", "function": {"name": "a_fn", "parameters": {"type": "object"}}},
                ],
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert st_n == 200
        assert [t["function"]["name"] for t in native_eng.calls[-1]["tools"]] == ["a_fn", "b_fn"]

        st_l, _, _ = _http_req(
            srv_legacy.host,
            srv_legacy.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "legacy",
                "session_id": "sess-legacy",
                "prompt_cache_key": "cache-legacy",
                "messages": [{"role": "user", "content": "hello legacy"}],
            },
        )
        assert st_l == 200

        # Fail-closed 400 on malformed cache_control or invalid prompt_cache_retention
        st_bad_ret, _, _ = _http_req(
            srv_legacy.host,
            srv_legacy.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "legacy",
                "prompt_cache_retention": "forever",
                "messages": [{"role": "user", "content": "bad retention"}],
            },
        )
        assert st_bad_ret == 400

        st_bad_cc, _, _ = _http_req(
            srv_legacy.host,
            srv_legacy.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "legacy",
                "messages": [{"role": "user", "content": "bad cc", "cache_control": {"type": "invalid"}}],
            },
        )
        assert st_bad_cc == 400


def test_unified_openai_server_lifecycle_routes_and_telemetry() -> None:
    lc_chat = _LifecycleMockEngine("gemma4-subproc")
    plain_chat = _FakePrefixEngine(accept_session_id=True)
    plain_chat.model_name = "qwen3-inproc"

    # 1. Unified server WITH lifecycle-managed model exposes /v1/lifecycle, /v1/lifecycle/evict, & /health lifecycle
    with UnifiedOpenAIServer(
        chat_engines={"gemma4-subproc": lc_chat, "qwen3-inproc": plain_chat},
        default_chat_model="gemma4-subproc",
        host="127.0.0.1",
        port=0,
    ) as srv:
        st_h, _, raw_h = _http_req(srv.host, srv.port, "GET", "/health")
        assert st_h == 200
        h_json = json.loads(raw_h)
        assert h_json["chat_models"]["gemma4-subproc"]["lifecycle"]["loaded"] is True
        assert "lifecycle" not in h_json["chat_models"]["qwen3-inproc"]

        st_lc, _, raw_lc = _http_req(srv.host, srv.port, "GET", "/v1/lifecycle")
        assert st_lc == 200
        lc_json = json.loads(raw_lc)
        assert set(lc_json["models"].keys()) == {"gemma4-subproc"}
        assert lc_json["models"]["gemma4-subproc"]["state"] == "READY"

        # Chat completion via UnifiedOpenAIServer emits X-FastSilicon-* headers and forwards session_id
        st_c, hdrs_c, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-subproc",
                "prompt_cache_key": "unified-key",
                "messages": [{"role": "user", "content": "unified test prompt with several words here"}],
            },
        )
        assert st_c == 200
        assert lc_chat.calls[-1]["session_id"] == "unified-key"
        assert "x-fastsilicon-ttft-ms" in hdrs_c
        assert "x-fastsilicon-prefix-hash" in hdrs_c

        # Unknown model eviction -> 404
        st_404, _, _ = _http_req(srv.host, srv.port, "POST", "/v1/lifecycle/evict", {"model": "no-such-model"})
        assert st_404 == 404

        # Targeted eviction with model ID
        st_ev1, _, raw_ev1 = _http_req(srv.host, srv.port, "POST", "/v1/lifecycle/evict", {"model": "gemma4-subproc"})
        assert st_ev1 == 200
        ev1 = json.loads(raw_ev1)
        assert ev1["evicted"] == {"gemma4-subproc": True}
        assert ev1["models"]["gemma4-subproc"]["state"] == "UNLOADED"

        # Empty-body evict-all succeeds cleanly (idempotent)
        lc_chat.loaded = True
        st_ev2, _, raw_ev2 = _http_req(srv.host, srv.port, "POST", "/v1/lifecycle/evict", empty_body=True)
        assert st_ev2 == 200
        ev2 = json.loads(raw_ev2)
        assert ev2["evicted"] == {"gemma4-subproc": True}
        assert ev2["models"]["gemma4-subproc"]["state"] == "UNLOADED"

    # 2. Unified server WITHOUT any lifecycle-managed model keeps /v1/lifecycle -> 404 (zero overhead)
    with UnifiedOpenAIServer(
        chat_engines={"qwen3-inproc": plain_chat},
        default_chat_model="qwen3-inproc",
        host="127.0.0.1",
        port=0,
    ) as srv_plain:
        st_no_lc, _, _ = _http_req(srv_plain.host, srv_plain.port, "GET", "/v1/lifecycle")
        assert st_no_lc == 404
        st_no_ev, _, _ = _http_req(srv_plain.host, srv_plain.port, "POST", "/v1/lifecycle/evict", empty_body=True)
        assert st_no_ev == 404
