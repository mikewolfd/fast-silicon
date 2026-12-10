"""Pure-CPU smoke tests for `fast-qwen3 serve --rolling-sse` & `--idle-unload-sec` (`fs-vvwb` Part B)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_qwen3 import cli as q3_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.rolling_server import (
    Qwen3RollingSlotBackend,
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
)


def _http_get_json(host: str, port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(raw) if raw else {})
    finally:
        conn.close()


class _FakeQwen3Model:
    def __init__(self) -> None:
        self.config = SimpleNamespace(num_experts=0, linear_key_head_dim=128)
        self.layers = [SimpleNamespace(is_linear=True), SimpleNamespace(is_linear=False)]

    def make_rolling_hybrid_cache(self, *, b_slots: int, cap: int, state_mode: str) -> SimpleNamespace:
        return SimpleNamespace(b_slots=b_slots, cap=cap, state_mode=state_mode)

    def forward_hidden_rolling(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError("Not invoked in startup/health smoke test")

    def lm_head(self, x: Any) -> Any:
        return x


class _FakeQwen3Tokenizer:
    bos_token_id = 151643
    stop_token_ids = (151643, 151645)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(f"<{i}>" for i in ids)


class _FakeQwen3Engine:
    def __init__(self, *, model_name: str = "mlx-community/Qwen3.5-4B-OptiQ-4bit") -> None:
        self.model_name = model_name
        self.model = _FakeQwen3Model()
        self.tokenizer = _FakeQwen3Tokenizer()
        self.closed = False

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        _ = kwargs
        items = [
            SimpleNamespace(text="ok", prompt_tokens=4, completion_tokens=1, finish_reason="stop")
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={})

    def close(self) -> None:
        self.closed = True


def test_qwen3_serve_rolling_sse_inprocess_salt_clamp_and_health_cpu() -> None:
    """`fast-qwen3 serve --rolling-sse` wires Qwen3RollingSlotBackend, clamps SALT ceiling, and serves /health."""
    parser = q3_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--rolling-sse", "--max-concurrent-streams", "0"])

    args = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--model-name",
            "qwen3.5-4b-smoke",
            "--max-batch-size",
            "16",
            "--max-concurrent-streams",
            "64",
        ]
    )
    eng = _FakeQwen3Engine()
    srv = q3_cli._build_serve_server(args, eng, is_subprocess_idle=False)
    try:
        assert isinstance(srv, RollingChatHTTPServer)
        assert isinstance(srv.adapter, RollingOpenAIChatAdapter)
        assert isinstance(srv.adapter.dispatcher.backend, Qwen3RollingSlotBackend)
        assert srv.adapter.model_name == "qwen3.5-4b-smoke"
        assert srv.adapter.owned_by == "qwen"
        assert srv.adapter.extra_key == "fast_qwen3"
        assert srv.adapter.dispatcher.slot_policy["is_gdn"] is True
        assert srv.adapter.dispatcher.slot_policy["clamped"] is True
        assert srv.adapter.dispatcher.max_concurrent_streams <= 8

        srv.start()
        st, body = _http_get_json(srv.host, srv.port, "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["model"] == "qwen3.5-4b-smoke"
        assert "rolling_sse" in body
        assert "lifecycle" not in body

        st_lc, _ = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
        assert st_lc == 404
    finally:
        srv.close()
        eng.close()
    assert eng.closed is True


def test_qwen3_serve_rolling_sse_idle_evict_and_prefix_disk_end_to_end_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fast-qwen3 serve --rolling-sse --idle-unload-sec --prefix-disk-dir` avoids cold spawns & logs PII-free."""
    parser = q3_cli.build_parser()
    disk_dir = tmp_path / "qwen3_rolling_disk"
    seen_health: list[dict[str, Any]] = []
    seen_lifecycle: list[dict[str, Any]] = []
    seen_mgrs: list[SubprocessIdleEngineManager] = []
    orig_build = q3_cli._build_serve_server

    def _wrapped_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> Any:
        if isinstance(eng, SubprocessIdleEngineManager):
            seen_mgrs.append(eng)
        srv = orig_build(args, eng, is_subprocess_idle=is_subprocess_idle)

        def _fake_serve_forever() -> None:
            st, payload = _http_get_json(srv.host, srv.port, "/health")
            assert st == 200
            seen_health.append(payload)
            st_lc, lc_payload = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st_lc == 200
            seen_lifecycle.append(lc_payload)
            raise KeyboardInterrupt

        monkeypatch.setattr(srv, "serve_forever", _fake_serve_forever)
        return srv

    monkeypatch.setattr(q3_cli, "_build_serve_server", _wrapped_build)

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
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "2",
            "--prefix-disk-pin-sessions",
        ]
    )
    assert q3_cli._cmd_serve(args) == 0
    out = capsys.readouterr().out
    assert "rolling_sse=True" in out
    assert "prefix_disk=on(budget_mb=512,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out
    assert str(disk_dir) not in out

    assert len(seen_mgrs) == 1
    mgr = seen_mgrs[0]
    assert mgr.spawn_count == 0
    assert mgr._prefix_disk_dir == str(disk_dir)
    assert mgr._prefix_disk_budget_mb == 512
    assert mgr._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert seen_health[-1]["rolling_sse"]["mode"] == "subprocess_proxy"
    assert seen_health[-1]["rolling_sse"]["slot_policy"]["is_gdn"] is True
    assert seen_health[-1]["rolling_sse"]["max_concurrent_streams"] <= 4
    assert seen_lifecycle[-1]["lifecycle"]["state"] == "UNLOADED"
    assert seen_lifecycle[-1]["lifecycle"]["spawn_count"] == 0
