"""Pure-CPU smoke tests for `fast-qwen4 serve --rolling-sse` & `--idle-unload-sec` (`fs-vvwb` Part B)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_qwen4 import cli as q4_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.rolling_server import (
    Qwen4RollingSlotBackend,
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


class _FakeQwen4Model:
    def __init__(self) -> None:
        self.config = SimpleNamespace(num_experts=256, eos_id=151645, linear_key_head_dim=128)

    def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4") -> SimpleNamespace:
        return SimpleNamespace(capacity=capacity, b_slots=b_slots, gdn_state_mode=gdn_state_mode, _is_numpy_mock=True)

    def forward_streams(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError("Not invoked in startup/health smoke test")

    def lm_head_argmax(self, streams: Any) -> Any:
        return np.zeros((1,), dtype=np.int32)


class _FakeQwen4Tokenizer:
    bos_token_id = 151643
    stop_token_ids = (151645,)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(f"<{i}>" for i in ids)


class _FakeQwen4Engine:
    def __init__(self, *, model_name: str = "Qwen/Qwen4-35B-A3B") -> None:
        self.model_name = model_name
        self.model = _FakeQwen4Model()
        self.tokenizer = _FakeQwen4Tokenizer()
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


def test_qwen4_serve_rolling_sse_inprocess_salt_256e_clamp_and_health_cpu() -> None:
    """`fast-qwen4 serve --rolling-sse` wires Qwen4RollingSlotBackend, clamps 256E MoE/GDN cap, serves /health."""
    parser = q4_cli.build_parser()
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
            "qwen4-35b-a3b-smoke",
            "--batch-size",
            "8",
            "--coalesce-ms",
            "1.5",
            "--max-concurrent-streams",
            "32",
        ]
    )
    eng = _FakeQwen4Engine()
    srv = q4_cli._build_serve_server(args, eng, is_subprocess_idle=False)
    try:
        assert isinstance(srv, RollingChatHTTPServer)
        assert isinstance(srv.adapter, RollingOpenAIChatAdapter)
        assert isinstance(srv.adapter.dispatcher.backend, Qwen4RollingSlotBackend)
        assert srv.adapter.model_name == "qwen4-35b-a3b-smoke"
        assert srv.adapter.owned_by == "qwen"
        assert srv.adapter.extra_key == "fast_qwen4"
        assert srv.adapter.dispatcher.slot_policy["is_moe_256e"] is True
        assert srv.adapter.dispatcher.slot_policy["is_gdn"] is True
        assert srv.adapter.dispatcher.slot_policy["clamped"] is True
        assert srv.adapter.dispatcher.max_concurrent_streams <= 8

        srv.start()
        st, body = _http_get_json(srv.host, srv.port, "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["model"] == "qwen4-35b-a3b-smoke"
        assert "rolling_sse" in body
        assert "lifecycle" not in body

        st_lc, _ = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
        assert st_lc == 404
    finally:
        srv.close()
        eng.close()
    assert eng.closed is True


def test_qwen4_serve_rolling_sse_idle_evict_and_prefix_disk_end_to_end_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fast-qwen4 serve --rolling-sse --idle-unload-sec --prefix-disk-dir` avoids cold spawns & logs PII-free."""
    parser = q4_cli.build_parser()
    disk_dir = tmp_path / "qwen4_rolling_disk"
    seen_health: list[dict[str, Any]] = []
    seen_lifecycle: list[dict[str, Any]] = []
    seen_mgrs: list[SubprocessIdleEngineManager] = []
    orig_build = q4_cli._build_serve_server

    def _wrapped_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> Any:
        if isinstance(eng, SubprocessIdleEngineManager):
            seen_mgrs.append(eng)
        srv = orig_build(args, eng, is_subprocess_idle=is_subprocess_idle)

        def _fake_serve_forever() -> None:
            srv.start()
            st, payload = _http_get_json(srv.host, srv.port, "/health")
            assert st == 200
            seen_health.append(payload)
            st_lc, lc_payload = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st_lc == 200
            seen_lifecycle.append(lc_payload)
            raise KeyboardInterrupt

        monkeypatch.setattr(srv, "serve_forever", _fake_serve_forever)
        return srv

    monkeypatch.setattr(q4_cli, "_build_serve_server", _wrapped_build)

    args = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--idle-unload-sec",
            "30",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "1024",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "2",
            "--prefix-disk-pin-sessions",
        ]
    )
    assert q4_cli._cmd_serve(args, parser) == 0
    out = capsys.readouterr().out
    assert "rolling_sse=True" in out
    assert "prefix_disk=on(budget_mb=1024,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out
    assert str(disk_dir) not in out

    assert len(seen_mgrs) == 1
    mgr = seen_mgrs[0]
    assert mgr.spawn_count == 0
    assert mgr._prefix_disk_dir == str(disk_dir)
    assert mgr._prefix_disk_budget_mb == 1024
    assert mgr._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert seen_health[-1]["rolling_sse"]["mode"] == "subprocess_proxy"
    assert seen_health[-1]["rolling_sse"]["slot_policy"]["is_moe_256e"] is True
    assert seen_health[-1]["rolling_sse"]["slot_policy"]["is_gdn"] is True
    assert seen_health[-1]["rolling_sse"]["max_concurrent_streams"] <= 4
    assert seen_lifecycle[-1]["lifecycle"]["state"] == "UNLOADED"
    assert seen_lifecycle[-1]["lifecycle"]["spawn_count"] == 0
