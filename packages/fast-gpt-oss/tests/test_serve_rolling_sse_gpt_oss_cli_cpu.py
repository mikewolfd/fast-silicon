"""Pure-CPU smoke tests for `fast-gpt-oss serve --rolling-sse` & `--idle-unload-sec` (`fs-vvwb` Part B)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_gpt_oss import cli as gpt_oss_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.rolling_server import (
    GptOssRollingSlotBackend,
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


class _FakeGptOssModel:
    vocab_n = 276

    def __init__(self) -> None:
        self.config = SimpleNamespace(num_experts=32, enable_moe=True)

    def make_b1_cache(self, max_len: int) -> dict[str, Any]:
        return {"max_len": max_len}

    def forward_b1(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError("Not invoked in startup/health smoke test")


class _FakeGptOssTokenizer:
    bos_token_id = 199998
    stop_token_ids = (200002, 199999)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(f"<{i}>" for i in ids)


class _FakeGptOssEngine:
    def __init__(self, *, model_name: str = "openai/gpt-oss-20b") -> None:
        self.model_name = model_name
        self.default_mode = "auto"
        self.model = _FakeGptOssModel()
        self.tokenizer = _FakeGptOssTokenizer()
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


def test_gpt_oss_serve_rolling_sse_inprocess_salt_moe_clamp_and_health_cpu() -> None:
    """`fast-gpt-oss serve --rolling-sse` wires GptOssRollingSlotBackend, clamps SALT MoE cap, serves /health."""
    parser = gpt_oss_cli.build_parser()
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
            "gpt-oss-20b-smoke",
            "--coalesce-ms",
            "2.0",
            "--max-batch",
            "16",
            "--max-concurrent-streams",
            "32",
            "--no-warmup",
        ]
    )
    eng = _FakeGptOssEngine()
    srv = gpt_oss_cli._build_serve_server(args, eng, is_subprocess_idle=False)
    try:
        assert isinstance(srv, RollingChatHTTPServer)
        assert isinstance(srv.adapter, RollingOpenAIChatAdapter)
        assert isinstance(srv.adapter.dispatcher.backend, GptOssRollingSlotBackend)
        assert srv.adapter.model_name == "gpt-oss-20b-smoke"
        assert srv.adapter.owned_by == "openai"
        assert srv.adapter.extra_key == "fast_gpt_oss"
        assert srv.adapter.dispatcher.slot_policy["is_moe"] is True
        assert srv.adapter.dispatcher.slot_policy["clamped"] is True
        assert srv.adapter.dispatcher.max_concurrent_streams <= 8

        srv.start()
        st, body = _http_get_json(srv.host, srv.port, "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["model"] == "gpt-oss-20b-smoke"
        assert "rolling_sse" in body
        assert "lifecycle" not in body

        st_lc, _ = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
        assert st_lc == 404
    finally:
        srv.close()
        eng.close()
    assert eng.closed is True


def test_gpt_oss_serve_idle_evict_and_rolling_sse_prefix_disk_end_to_end_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-gpt-oss serve --idle-unload-sec` (both stock and `--rolling-sse`) + `--prefix-disk-*`."""
    parser = gpt_oss_cli.build_parser()
    disk_dir = tmp_path / "gpt_oss_rolling_disk"
    seen_health: list[dict[str, Any]] = []
    seen_lifecycle: list[dict[str, Any]] = []
    seen_mgrs: list[SubprocessIdleEngineManager] = []
    orig_build = gpt_oss_cli._build_serve_server

    def _wrapped_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> Any:
        if isinstance(eng, SubprocessIdleEngineManager):
            seen_mgrs.append(eng)
        srv = orig_build(args, eng, is_subprocess_idle=is_subprocess_idle)

        def _fake_serve_forever() -> None:
            srv.start()
            st, payload = _http_get_json(srv.host, srv.port, "/health")
            assert st == 200
            seen_health.append(payload)
            if getattr(args, "rolling_sse", False):
                st_lc, lc_payload = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
                assert st_lc == 200
                seen_lifecycle.append(lc_payload)
            raise KeyboardInterrupt

        monkeypatch.setattr(srv, "serve_forever", _fake_serve_forever)
        return srv

    monkeypatch.setattr(gpt_oss_cli, "_build_serve_server", _wrapped_build)

    # 1. Stock serve + --idle-unload-sec + --prefix-disk-*
    args_stock_idle = parser.parse_args(
        [
            "serve",
            "--idle-unload-sec",
            "30",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--no-warmup",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "768",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "2",
            "--prefix-disk-pin-sessions",
        ]
    )
    assert gpt_oss_cli._cmd_serve(args_stock_idle) == 0
    out_stock = capsys.readouterr().out
    assert "idle_unload_sec=30.0" in out_stock
    assert "rolling_sse=False" in out_stock
    assert "prefix_disk=on(budget_mb=768,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out_stock
    assert str(disk_dir) not in out_stock
    mgr_stock = seen_mgrs[-1]
    assert mgr_stock.spawn_count == 0
    assert mgr_stock._prefix_disk_dir == str(disk_dir)
    assert mgr_stock._prefix_disk_budget_mb == 768
    assert mgr_stock._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert mgr_stock._factory_kwargs["prefix_disk_pin_sessions"] is True

    # 2. Combined --rolling-sse + --idle-unload-sec + --prefix-disk-*
    args_roll_idle = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--idle-unload-sec",
            "45",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--no-warmup",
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
    assert gpt_oss_cli._cmd_serve(args_roll_idle) == 0
    out_roll = capsys.readouterr().out
    assert "idle_unload_sec=45.0" in out_roll
    assert "rolling_sse=True" in out_roll
    assert "prefix_disk=on(budget_mb=512,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out_roll
    assert str(disk_dir) not in out_roll

    mgr_roll = seen_mgrs[-1]
    assert mgr_roll.spawn_count == 0
    assert mgr_roll._prefix_disk_dir == str(disk_dir)
    assert mgr_roll._prefix_disk_budget_mb == 512
    assert seen_health[-1]["rolling_sse"]["mode"] == "subprocess_proxy"
    assert seen_health[-1]["rolling_sse"]["slot_policy"]["is_moe"] is True
    assert seen_health[-1]["rolling_sse"]["max_concurrent_streams"] <= 4
    assert seen_lifecycle[-1]["lifecycle"]["state"] == "UNLOADED"
    assert seen_lifecycle[-1]["lifecycle"]["spawn_count"] == 0
