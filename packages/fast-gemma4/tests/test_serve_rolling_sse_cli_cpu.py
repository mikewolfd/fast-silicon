"""Pure-CPU smoke tests for `fast-gemma4 serve --rolling-sse` CLI wiring (`fs-tzm2` Part A1).

Verifies:
- `fast-gemma4 serve --rolling-sse` (without `--idle-unload-sec`) wraps the engine in
  `RollingOpenAIChatAdapter` + `RollingChatHTTPServer` without `TypeError`, serves `/health`,
  and shuts down cleanly.
- `fast-gemma4 serve --rolling-sse --idle-unload-sec <N>` wraps `SubprocessIdleEngineManager`
  cleanly in `RollingOpenAIChatAdapter` + `RollingChatHTTPServer`, serves `/health` and
  `/v1/lifecycle` without spawning a cold worker, and shuts down cleanly.
- `_cmd_serve` invokes `_build_serve_server`, serves cleanly, and calls `stop`/`close` on exit.
"""

from __future__ import annotations

import http.client
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_gemma4 import cli as gemma4_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter


def _http_get_json(host: str, port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(raw) if raw else {})
    finally:
        conn.close()


class _FakeGemma4Model:
    vocab_size = 256
    window_size = 512
    lm_head_mode = "q4"
    new_to_old = np.arange(256, dtype=np.int32)
    old_to_new = np.arange(256, dtype=np.int32)

    def prefill_prefix(self, token_ids: list[int]) -> dict[str, Any]:
        return {"l_sys": len(token_ids), "layers": []}

    def make_slot_cache(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        _ = (args, kwargs)
        return {"doc_cap_full": 512, "layers": []}

    def prefill_slots_lazy_lg(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Not invoked in startup/health smoke test")

    def forward_decode_step_slot(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Not invoked in startup/health smoke test")


class _FakeGemma4Tokenizer:
    stop_token_ids = (1, 106, 50)
    bos_token_id = 2

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


class _FakeGemma4Engine:
    def __init__(self, *, model_name: str = "google/gemma-4-E2B-it") -> None:
        self.model_name = model_name
        self.ane_available = False
        self.default_mode = "gpu"
        self.model = _FakeGemma4Model()
        self.tokenizer = _FakeGemma4Tokenizer()
        self.closed = False

    def resolve_call_kv_i8(self, *, has_schema: bool = False) -> bool:
        _ = has_schema
        return False

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        _ = kwargs
        items = [
            SimpleNamespace(text="ok", prompt_tokens=4, completion_tokens=1, finish_reason="stop")
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={})

    def close(self) -> None:
        self.closed = True


def test_gemma4_serve_rolling_sse_inprocess_starts_and_serves_health_cpu() -> None:
    parser = gemma4_cli.build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--model-name",
            "gemma4-rolling-smoke",
            "--coalesce-ms",
            "2.5",
            "--max-batch",
            "16",
            "--no-warmup",
        ]
    )
    eng = _FakeGemma4Engine()
    srv = gemma4_cli._build_serve_server(args, eng, is_subprocess_idle=False)
    try:
        assert isinstance(srv, RollingChatHTTPServer)
        assert isinstance(srv.adapter, RollingOpenAIChatAdapter)
        assert srv.adapter.model_name == "gemma4-rolling-smoke"
        assert srv.adapter.owned_by == "google"
        assert srv.adapter.extra_key == "fast_gemma4"
        assert srv.adapter.batcher.max_batch_size == 16
        assert srv.adapter.batcher.coalesce_sec == pytest.approx(0.0025)

        srv.start()
        st, body = _http_get_json(srv.host, srv.port, "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["model"] == "gemma4-rolling-smoke"
        assert "rolling_sse" in body
        assert "lifecycle" not in body

        st_lc, _ = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
        assert st_lc == 404
    finally:
        srv.close()
        eng.close()
    assert eng.closed is True


def test_gemma4_serve_rolling_sse_with_idle_unload_starts_and_serves_health_cpu() -> None:
    parser = gemma4_cli.build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--idle-unload-sec",
            "45",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--model-name",
            "gemma4-idle-smoke",
            "--no-warmup",
        ]
    )
    mgr = SubprocessIdleEngineManager(
        "fast_gemma4.engine:FastGemma4Engine",
        factory_kwargs={},
        idle_unload_sec=45.0,
        model_name=args.model_name,
        preload=False,
        register_atexit=False,
    )
    srv = gemma4_cli._build_serve_server(args, mgr, is_subprocess_idle=True)
    try:
        assert isinstance(srv, RollingChatHTTPServer)
        assert isinstance(srv.adapter, RollingOpenAIChatAdapter)
        assert srv.adapter.model_name == "gemma4-idle-smoke"

        srv.start()
        st, body = _http_get_json(srv.host, srv.port, "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["model"] == "gemma4-idle-smoke"
        assert body["rolling_sse"]["mode"] == "subprocess_proxy"
        assert body["lifecycle"]["state"] == "UNLOADED"
        assert body["lifecycle"]["spawn_count"] == 0

        st_lc, lc_body = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
        assert st_lc == 200
        assert lc_body["model"] == "gemma4-idle-smoke"
        assert lc_body["lifecycle"]["state"] == "UNLOADED"
        assert mgr.spawn_count == 0
    finally:
        srv.close()
        mgr.close()


def test_gemma4_cmd_serve_rolling_sse_end_to_end_lifecycle_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invoke `_cmd_serve` directly for both `--rolling-sse` and `--rolling-sse --idle-unload-sec`."""
    created_engines: list[_FakeGemma4Engine] = []

    def _fake_make_engine(args: Any) -> _FakeGemma4Engine:
        _ = args
        eng = _FakeGemma4Engine()
        created_engines.append(eng)
        return eng

    monkeypatch.setattr(gemma4_cli, "_make_engine", _fake_make_engine)

    seen_health: list[dict[str, Any]] = []
    orig_build = gemma4_cli._build_serve_server

    def _wrapped_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> Any:
        srv = orig_build(args, eng, is_subprocess_idle=is_subprocess_idle)

        def _fake_serve_forever() -> None:
            srv.start()
            st, payload = _http_get_json(srv.host, srv.port, "/health")
            assert st == 200
            seen_health.append(payload)
            raise KeyboardInterrupt()

        monkeypatch.setattr(srv, "serve_forever", _fake_serve_forever)
        return srv

    monkeypatch.setattr(gemma4_cli, "_build_serve_server", _wrapped_build)

    parser = gemma4_cli.build_parser()

    # 1. In-process --rolling-sse
    args_inproc = parser.parse_args(
        ["serve", "--rolling-sse", "--host", "127.0.0.1", "--port", "0", "--no-warmup"]
    )
    assert gemma4_cli._cmd_serve(args_inproc) == 0
    assert len(created_engines) == 1 and created_engines[0].closed is True
    assert seen_health[-1]["status"] == "ok"
    assert "rolling_sse" in seen_health[-1]

    # 2. Subprocess idle --rolling-sse --idle-unload-sec
    args_idle = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--idle-unload-sec",
            "30",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--model-name",
            "gemma4-cmd-idle",
            "--no-warmup",
        ]
    )
    assert gemma4_cli._cmd_serve(args_idle) == 0
    assert seen_health[-1]["status"] == "ok"
    assert seen_health[-1]["model"] == "gemma4-cmd-idle"
    assert seen_health[-1]["lifecycle"]["state"] == "UNLOADED"
    assert seen_health[-1]["rolling_sse"]["mode"] == "subprocess_proxy"
