"""Pure-CPU unit & HTTP integration tests for ticket `fs-ck9l`:

Part A:
  1. Top-level pure-CPU/lazy exports in `fast_shared` (`recommended_safe_wired_limit_bytes`,
     `get_active_mlx_cache_limit_mb`, `set_active_mlx_cache_limit_mb`, `AgxTelemetryWindow`,
     `read_agx_performance_stats`) with zero eager MLX import and `-B -I -S` stdlib cleanliness.
  2. Safe `wired_limit` wiring in `server.py` (`ManagedHTTPServer`, `EmbeddingHTTPServer`,
     `UnifiedOpenAIServer`) and `rolling_server.py` (`RollingChatHTTPServer`) routing through
     `recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes)` across 24/36/48 GiB profiles,
     explicit `use_wired_limit=False` bypass, and graceful non-macOS / no-MLX fallback.

Part B:
  1. `DELETE /v1/sessions/{session_id}` (with `?evict=true|false`, fail-closed `400` validation,
     and idempotent unknown-session `200`) across `make_chat_handler`, `make_unified_handler`
     (per-model `?model=` and all-models), and `make_rolling_chat_handler`, reclaiming single-session
     RAM/SSD + `SessionSuffixTree` state while preserving shared multi-session prefixes and SALT
     `_pinned_entries`.
  2. PII-free `prefix_disk` stats (strictly stripping `root_dir` / paths) and zero-sudo
     `agx_telemetry` snapshot (`device_utilization_pct`, `recovery_count`, `agx_trace_code_version`)
     in `/health`, plus optional `prefix_disk_dir` / `prefix_disk_budget_mb` config forwarding.
"""

from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

import fast_shared
from fast_shared import agx_telemetry
from fast_shared import server as srv_mod
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree
from fast_shared.rolling_server import (
    PreparedStreamRequest,
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    SlotStepOutput,
    CallbackRollingSlotBackend,
)
from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes
from fast_shared.server import (
    EmbeddingHTTPServer,
    ManagedHTTPServer,
    OpenAIChatAdapter,
    UnifiedOpenAIServer,
    attach_prefix_disk_store,
    collect_agx_health_telemetry,
    collect_prefix_disk_health,
    make_chat_handler,
    release_engine_session,
    resolve_server_wired_limit_bytes,
)


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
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


class _MockSessionEngine:
    """Pure-CPU mock chat engine backed by real `PrefixTree` (+ optional `PrefixDiskStore`) and drafters."""

    default_mode = "auto"
    ane_available = False

    def __init__(
        self,
        *,
        model_name: str = "mock-session-llm",
        prefix_tree: PrefixTree | None = None,
    ) -> None:
        self.model_name = model_name
        self.prefix_tree = prefix_tree
        self._session_drafters: dict[str, object] = {}

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        if session_id is None:
            n = len(self._session_drafters)
            self._session_drafters.clear()
            return n
        return 1 if self._session_drafters.pop(str(session_id), None) is not None else 0

    def generate_batch(self, prompts: list[Any], **kw: Any) -> Any:
        _ = kw
        items = [
            SimpleNamespace(
                text="ok",
                prompt_tokens=16,
                completion_tokens=2,
                finish_reason="stop",
                ttft_ms=1.0,
            )
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={"reused_tokens": 0})


class _MockEmbeddingEngine:
    model_name = "mock-emb"
    dim = 8
    max_seq_len = 64
    ane_available = False
    cpu_sme_available = False
    default_mode = "gpu"


def _make_mock_rolling_backend() -> CallbackRollingSlotBackend:
    def _prepare(messages: Any, *, max_tokens: int, temperature: float, top_p: float, seed: int, kwargs: Any) -> PreparedStreamRequest:
        _ = (messages, kwargs)
        return PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 4],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            prompt_tokens=4,
        )

    def _prefill(slot_requests: Any) -> dict[int, SlotStepOutput]:
        return {
            sid: SlotStepOutput(
                delta_text="ok",
                token_ids=(42,),
                done=True,
                finish_reason="stop",
                prompt_tokens=req.prompt_tokens,
                completion_tokens=1,
            )
            for sid, req in slot_requests
        }

    def _decode(active_slot_ids: Any) -> dict[int, SlotStepOutput]:
        _ = active_slot_ids
        return {}

    return CallbackRollingSlotBackend(
        prepare_fn=_prepare,
        prefill_fn=_prefill,
        decode_step_fn=_decode,
    )


def _seed_multi_session_tree(
    tmp_path: Path,
    *,
    subdir: str = "disk",
    with_disk: bool = True,
) -> tuple[PrefixTree, PrefixDiskStore | None, list[int], list[int]]:
    """Seed shared prefix + SALT-pinned prefix + single-session RAM/SSD chains."""
    ds: PrefixDiskStore | None = None
    if with_disk:
        ds = PrefixDiskStore(
            tmp_path / subdir,
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            admission_min_hits=2,
            pin_session=True,
        )
    pt = PrefixTree(
        chunk_tokens=512,
        byte_budget=64 << 20,
        admission_min_hits=1,
        disk_store=ds,
        max_pinned_ratio=0.50,
    )
    arr = np.zeros((256,), dtype=np.float32)  # 1024 B per chunk
    shared_toks = list(range(1, 513))
    pinned_tail_toks = [9999] + list(range(2, 513))

    k_shared = pt.insert(parent=None, tokens=shared_toks, depth=1, chunk=arr, session_id="sess-keep")
    assert k_shared is not None
    # Second active session shares root and pins a SALT breakpoint
    pt.insert(parent=None, tokens=shared_toks, depth=1, chunk=arr, session_id="sess-pinned")
    k_pin_tail = pt.insert(parent=k_shared, tokens=pinned_tail_toks, depth=2, chunk=arr, session_id="sess-pinned")
    assert k_pin_tail is not None
    pin_out = pt.pin_tokens(
        shared_toks + pinned_tail_toks,
        breakpoint_tokens=1024,
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )
    assert pin_out.admitted is True

    # Two dead single-session branches (each 3x512 = 1536 tokens >= 1024 for SSD spill)
    for idx, sid in enumerate(("sess-dead-a", "sess-dead-b")):
        k1 = pt.insert(parent=k_shared, tokens=[10000 + idx] + list(range(2, 513)), depth=2, chunk=arr, session_id=sid)
        assert k1 is not None
        k2 = pt.insert(parent=k1, tokens=[20000 + idx] + list(range(2, 513)), depth=3, chunk=arr, session_id=sid)
        assert k2 is not None

    if ds is not None:
        pt.flush_to_disk()
    return pt, ds, shared_toks, pinned_tail_toks


# ---------------------------------------------------------------------------
# Part A.1: Public Exports & Zero-Eager-MLX / -B -I -S Import Invariant
# ---------------------------------------------------------------------------


def test_top_level_exports_zero_mlx_and_bis_stdlib_cpu() -> None:
    expected = (
        "recommended_safe_wired_limit_bytes",
        "get_active_mlx_cache_limit_mb",
        "set_active_mlx_cache_limit_mb",
        "AgxTelemetryWindow",
        "read_agx_performance_stats",
    )
    for sym in expected:
        assert hasattr(fast_shared, sym), f"Missing fast_shared.{sym}"
        assert sym in fast_shared.__all__, f"Missing {sym} from fast_shared.__all__"

    # Subprocess import with mlx blocked must succeed and expose all 5 symbols cleanly
    code = (
        "import sys; "
        "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import fast_shared; "
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None; "
        "assert fast_shared.recommended_safe_wired_limit_bytes(48 << 30, 40_200_896_512) == (36 << 30); "
        "prev = fast_shared.set_active_mlx_cache_limit_mb(128); "
        "assert fast_shared.get_active_mlx_cache_limit_mb() == 128; "
        "fast_shared.set_active_mlx_cache_limit_mb(prev); "
        "assert callable(fast_shared.read_agx_performance_stats); "
        "assert fast_shared.AgxTelemetryWindow is not None; "
        "print('ZERO_MLX_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out == "ZERO_MLX_OK"

    # -B -I -S pure-stdlib isolation for agx_telemetry, prefix_disk, prefix_tree
    src_dir = str(Path(agx_telemetry.__file__).resolve().parent.parent)
    bis_code = (
        "import importlib.util, sys\n"
        "for n in ('prefix_disk', 'prefix_tree', 'agx_telemetry'):\n"
        f"    sp = importlib.util.spec_from_file_location('_iso_' + n, {src_dir!r} + '/fast_shared/' + n + '.py')\n"
        "    m = importlib.util.module_from_spec(sp)\n"
        "    sys.modules[sp.name] = m\n"
        "    sp.loader.exec_module(m)\n"
        "assert 'mlx' not in sys.modules and 'numpy' not in sys.modules\n"
        "print('BIS_OK')\n"
    )
    out_bis = subprocess.check_output([sys.executable, "-B", "-I", "-S", "-c", bis_code], text=True).strip()
    assert out_bis == "BIS_OK"


# ---------------------------------------------------------------------------
# Part A.2: Safe wired_limit Wiring in server.py & rolling_server.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host_gib", "rec_max_bytes", "expected_bytes"),
    [
        (24, int(0.78 * (24 << 30)), int(0.72 * (24 << 30))),
        (36, int(0.78 * (36 << 30)), int(0.735 * (36 << 30))),
        (48, 40_200_896_512, 36 << 30),
        (48, int(0.60 * (48 << 30)), int(0.60 * (48 << 30))),
    ],
)
def test_server_wired_limit_uses_recommended_safe_limit_across_profiles_cpu(
    monkeypatch: pytest.MonkeyPatch,
    host_gib: int,
    rec_max_bytes: int,
    expected_bytes: int,
) -> None:
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    host_b = host_gib << 30
    assert resolve_server_wired_limit_bytes(host_bytes=host_b, rec_max_bytes=rec_max_bytes) == expected_bytes
    assert expected_bytes == recommended_safe_wired_limit_bytes(host_b, rec_max_bytes)

    entered: list[int | None] = []
    exited: list[int | None] = []

    @contextmanager
    def _spy_wired_limit(limit_bytes: int | None = None) -> Iterator[int | None]:
        entered.append(limit_bytes)
        try:
            yield limit_bytes
        finally:
            exited.append(limit_bytes)

    monkeypatch.setattr(srv_mod, "wired_limit", _spy_wired_limit)
    monkeypatch.setattr(srv_mod, "host_phys_memory_bytes", lambda default=0: host_b)
    monkeypatch.setattr(srv_mod, "_should_auto_enable_wired_limit", lambda: True)
    monkeypatch.setattr(
        srv_mod,
        "resolve_server_wired_limit_bytes",
        lambda *, host_bytes=None, rec_max_bytes_arg=None: recommended_safe_wired_limit_bytes(
            host_b if host_bytes is None else host_bytes,
            rec_max_bytes if rec_max_bytes_arg is None else rec_max_bytes_arg,
        ),
    )

    eng = _MockSessionEngine()
    adapter = OpenAIChatAdapter(eng, model_name="wired-test", include_agx_telemetry=False)
    handler = make_chat_handler(adapter, enable_anthropic=False)

    # 1. Explicit use_wired_limit=True -> applies safe limit even when mlx_cache_limit_mb=None
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=True) as srv:
        assert srv.applied_wired_limit_bytes == expected_bytes
    assert srv.applied_wired_limit_bytes is None
    assert entered == [expected_bytes]
    assert exited == [expected_bytes]

    # 2. Explicit use_wired_limit=False -> strict bypass (0 wired_limit calls)
    entered.clear()
    exited.clear()
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=512, use_wired_limit=False) as srv_off:
        assert srv_off.applied_wired_limit_bytes is None
    assert entered == [] and exited == []

    # 3. Default use_wired_limit=None on RollingChatHTTPServer & UnifiedOpenAIServer -> auto-enables safely
    entered.clear()
    exited.clear()
    roll_adapter = RollingOpenAIChatAdapter(
        eng,
        backend=_make_mock_rolling_backend(),
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        include_agx_telemetry=False,
    )
    with RollingChatHTTPServer(roll_adapter, host="127.0.0.1", port=0, mlx_cache_limit_mb=512) as rsrv:
        assert rsrv.applied_wired_limit_bytes == expected_bytes
    assert entered == [expected_bytes] and exited == [expected_bytes]

    entered.clear()
    exited.clear()
    with UnifiedOpenAIServer(
        chat_engines={"wired-test": adapter},
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=512,
        include_agx_telemetry=False,
    ) as usrv:
        assert usrv.applied_wired_limit_bytes == expected_bytes
    assert entered == [expected_bytes] and exited == [expected_bytes]

    # 4. Default use_wired_limit=None with mlx_cache_limit_mb=None (CPU test opt-out) -> does not touch MLX wired limit
    entered.clear()
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None) as srv_cpu:
        assert srv_cpu.applied_wired_limit_bytes is None
    assert entered == []


def test_server_wired_limit_graceful_fallback_off_macos_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(srv_mod.platform, "system", lambda: "Linux")
    assert srv_mod._should_auto_enable_wired_limit() is False

    eng = _MockSessionEngine()
    adapter = OpenAIChatAdapter(eng, model_name="linux-mock", include_agx_telemetry=False)
    handler = make_chat_handler(adapter, enable_anthropic=False)
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=512) as srv:
        assert srv.applied_wired_limit_bytes is None
        st, _, raw = _http_req(srv.host, srv.port, "GET", "/health")
        assert st == 200
        assert json.loads(raw)["status"] == "ok"


def test_server_wired_limit_honors_stricter_worker_env_cap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify server.py never bypasses a stricter FAST_WORKER_SAFE_WIRED_LIMIT_BYTES cap."""
    host_48 = 48 << 30
    rec_48 = 40_200_896_512
    safe_48 = recommended_safe_wired_limit_bytes(host_48, rec_48)
    assert safe_48 == (36 << 30)

    # 1. Stricter env cap (12 GiB < 36 GiB safe) wins in resolve_server_wired_limit_bytes.
    strict_12g = 12 << 30
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(strict_12g))
    assert resolve_server_wired_limit_bytes(host_bytes=host_48, rec_max_bytes=rec_48) == strict_12g

    # 2. Looser env cap (40 GiB > 36 GiB safe) clamps cleanly to 36 GiB safe cap.
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(40 << 30))
    assert resolve_server_wired_limit_bytes(host_bytes=host_48, rec_max_bytes=rec_48) == safe_48

    # 3. ManagedHTTPServer applies the stricter env cap end-to-end and restores on exit.
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(strict_12g))
    entered: list[int | None] = []
    exited: list[int | None] = []

    @contextmanager
    def _spy_wired_limit(limit_bytes: int | None = None) -> Iterator[int | None]:
        entered.append(limit_bytes)
        try:
            yield limit_bytes
        finally:
            exited.append(limit_bytes)

    fake_mlx = SimpleNamespace(
        core=SimpleNamespace(
            device_info=lambda: {
                "memory_size": host_48,
                "max_recommended_working_set_size": rec_48,
            },
            set_wired_limit=lambda n: 0,
            metal=SimpleNamespace(is_available=lambda: True),
        )
    )
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx.core)
    monkeypatch.setattr(srv_mod, "host_phys_memory_bytes", lambda default=0: host_48)
    monkeypatch.setattr(srv_mod, "wired_limit", _spy_wired_limit)

    eng = _MockSessionEngine()
    adapter = OpenAIChatAdapter(eng, model_name="env-cap-test", include_agx_telemetry=False)
    handler = make_chat_handler(adapter, enable_anthropic=False)
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=True) as srv:
        assert srv.applied_wired_limit_bytes == strict_12g
    assert srv.applied_wired_limit_bytes is None
    assert entered == [strict_12g]
    assert exited == [strict_12g]


# ---------------------------------------------------------------------------
# Part B.1: DELETE /v1/sessions/{session_id} HiState Reclamation
# ---------------------------------------------------------------------------


def test_delete_session_endpoint_reclaims_single_session_and_preserves_shared_and_pins_cpu(
    tmp_path: Path,
) -> None:
    pt, ds, shared_toks, pinned_tail_toks = _seed_multi_session_tree(tmp_path, subdir="chat_disk", with_disk=True)
    assert ds is not None
    eng = _MockSessionEngine(model_name="gemma4-session", prefix_tree=pt)
    eng._session_drafters["sess-dead-a"] = object()
    eng._session_drafters["sess-keep"] = object()

    adapter = OpenAIChatAdapter(eng, model_name="gemma4-session", include_agx_telemetry=False)
    handler = make_chat_handler(adapter, enable_anthropic=True)

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as srv:
        # 1. Fail-closed 400 on empty, traversal, whitespace, invalid ?evict
        for bad_path in (
            "/v1/sessions",
            "/v1/sessions/",
            "/v1/sessions/%20",
            "/v1/sessions/..",
            "/v1/sessions/a..b",
            "/v1/sessions/foo/bar",
            "/v1/sessions/foo%2Fbar",
            "/v1/sessions/sess-dead-a?evict=maybe",
            "/v1/sessions/sess-dead-a?evict=",
            "/v1/sessions/sess-dead-a?evict=true&evict=false",
            "/v1/sessions/" + ("a" * 257),
        ):
            st_bad, _, raw_bad = _http_req(srv.host, srv.port, "DELETE", bad_path)
            assert st_bad == 400, f"Expected 400 for {bad_path}, got {st_bad}: {raw_bad}"

        # Unrelated DELETE route returns 404
        st_404, _, _ = _http_req(srv.host, srv.port, "DELETE", "/v1/unknown/foo")
        assert st_404 == 404

        # 2. DELETE ?evict=false marks sess-dead-b reclaimable without immediately dropping RAM/SSD bytes
        st_mark, _, raw_mark = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/sess-dead-b?evict=false")
        assert st_mark == 200
        j_mark = json.loads(raw_mark)
        assert j_mark["session_id"] == "sess-dead-b"
        assert j_mark["evict"] is False
        assert j_mark["released_entries"] >= 2
        assert j_mark["ram_bytes_reclaimed"] == 0
        assert j_mark["disk_bytes_reclaimed"] == 0
        assert j_mark["reclaimable_nodes"] >= 2
        assert j_mark["disk_reclaimable_entries"] >= 1

        # 3. DELETE /v1/sessions/sess-dead-a (default evict=true) reclaims RAM + SSD + drafter immediately!
        st_del, _, raw_del = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/sess-dead-a")
        assert st_del == 200
        j_del = json.loads(raw_del)
        assert j_del["model"] == "gemma4-session"
        assert j_del["session_id"] == "sess-dead-a"
        assert j_del["evict"] is True
        assert j_del["trees_scanned"] == 1
        assert j_del["released_entries"] >= 3
        assert j_del["ram_bytes_reclaimed"] > 0
        assert j_del["disk_bytes_reclaimed"] > 0
        assert j_del["drafters_cleared"] == 1
        assert j_del["reclaimed"] is True
        assert j_del["pinned_entries_preserved"] >= 1
        assert "sess-dead-a" not in eng._session_drafters
        assert "sess-keep" in eng._session_drafters

        # 4. Deleting sess-pinned with evict=true STILL preserves SALT pinned prefix & shared root in RAM!
        st_pin, _, raw_pin = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/sess-pinned?evict=true")
        assert st_pin == 200
        j_pin = json.loads(raw_pin)
        assert j_pin["pinned_entries_preserved"] >= 1
        assert pt.match(shared_toks, limit=512, needs_snapshot=False).reused_tokens == 512
        assert pt.match(shared_toks + pinned_tail_toks, limit=1024, needs_snapshot=False).reused_tokens == 1024

        # 5. Idempotent second delete / unknown session returns 200 with 0 reclaimed
        st_idem, _, raw_idem = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/sess-never-seen")
        assert st_idem == 200
        j_idem = json.loads(raw_idem)
        assert j_idem["released_entries"] == 0
        assert j_idem["ram_bytes_reclaimed"] == 0
        assert j_idem["disk_bytes_reclaimed"] == 0
        assert j_idem["reclaimed"] is False


def test_delete_session_rolling_and_unified_servers_cpu(tmp_path: Path) -> None:
    # 1. RollingChatHTTPServer DELETE /v1/sessions/{id}
    pt_r, _ds_r, shared_r, _ = _seed_multi_session_tree(tmp_path, subdir="rolling_disk", with_disk=True)
    eng_r = _MockSessionEngine(model_name="rolling-model", prefix_tree=pt_r)
    roll_adapter = RollingOpenAIChatAdapter(
        eng_r,
        backend=_make_mock_rolling_backend(),
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        include_agx_telemetry=False,
    )
    with RollingChatHTTPServer(
        roll_adapter,
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    ) as rsrv:
        st, _, raw = _http_req(rsrv.host, rsrv.port, "DELETE", "/v1/sessions/sess-dead-a?evict=true")
        assert st == 200
        j = json.loads(raw)
        assert j["model"] == "rolling-model"
        assert j["ram_bytes_reclaimed"] > 0
        assert j["disk_bytes_reclaimed"] > 0
        assert pt_r.match(shared_r, limit=512, needs_snapshot=False).reused_tokens == 512

    # 2. UnifiedOpenAIServer DELETE /v1/sessions/{id} (per-model ?model= and all-models)
    pt_1, _, shared_1, _ = _seed_multi_session_tree(tmp_path, subdir="uni_disk_1", with_disk=True)
    pt_2, _, shared_2, _ = _seed_multi_session_tree(tmp_path, subdir="uni_disk_2", with_disk=True)
    eng_1 = _MockSessionEngine(model_name="m1", prefix_tree=pt_1)
    eng_2 = _MockSessionEngine(model_name="m2", prefix_tree=pt_2)
    ad_1 = OpenAIChatAdapter(eng_1, model_name="m1", include_agx_telemetry=False)
    ad_2 = OpenAIChatAdapter(eng_2, model_name="m2", include_agx_telemetry=False)

    with UnifiedOpenAIServer(
        chat_engines={"m1": ad_1, "m2": ad_2},
        default_chat_model="m1",
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    ) as usrv:
        # Unknown ?model= fails closed with 404; empty ?model= fails closed with 400
        assert _http_req(usrv.host, usrv.port, "DELETE", "/v1/sessions/sess-dead-a?model=no-such")[0] == 404
        assert _http_req(usrv.host, usrv.port, "DELETE", "/v1/sessions/sess-dead-a?model=")[0] == 400

        # Targeted delete hits only m1, leaving m2's sess-dead-a intact
        st_m1, _, raw_m1 = _http_req(usrv.host, usrv.port, "DELETE", "/v1/sessions/sess-dead-a?model=m1")
        assert st_m1 == 200
        j_m1 = json.loads(raw_m1)
        assert j_m1["model"] == "m1"
        assert j_m1["ram_bytes_reclaimed"] > 0

        # Broadcast delete (no ?model) reclaims sess-dead-a on m2 and sess-dead-b across both!
        st_all, _, raw_all = _http_req(usrv.host, usrv.port, "DELETE", "/v1/sessions/sess-dead-b")
        assert st_all == 200
        j_all = json.loads(raw_all)
        assert set(j_all["models"].keys()) == {"m1", "m2"}
        assert j_all["models"]["m1"]["ram_bytes_reclaimed"] > 0
        assert j_all["models"]["m2"]["ram_bytes_reclaimed"] > 0
        assert j_all["ram_bytes_reclaimed"] == (
            j_all["models"]["m1"]["ram_bytes_reclaimed"] + j_all["models"]["m2"]["ram_bytes_reclaimed"]
        )
        assert pt_1.match(shared_1, limit=512, needs_snapshot=False).reused_tokens == 512
        assert pt_2.match(shared_2, limit=512, needs_snapshot=False).reused_tokens == 512


# ---------------------------------------------------------------------------
# Part B.2: PII-Free prefix_disk + agx_telemetry /health & prefix_disk_dir Forwarding
# ---------------------------------------------------------------------------


def test_health_exposes_pii_free_prefix_disk_and_agx_telemetry_and_config_forwarding_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv_mod._reset_agx_health_cache()
    monkeypatch.setattr(srv_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        agx_telemetry,
        "read_agx_performance_stats",
        lambda: {
            "device_utilization_pct": 14,
            "renderer_utilization_pct": 11,
            "tiler_utilization_pct": 3,
            "alloc_system_memory_bytes": 2_000_000_000,
            "in_use_system_memory_bytes": 1_000_000_000,
            "recovery_count": 0,
            "last_recovery_time": 0,
        },
    )
    monkeypatch.setattr(srv_mod, "_read_agx_trace_code_version", lambda: "3.44.6")

    # 1. Test prefix_disk_dir / prefix_disk_budget_mb forwarding onto OpenAIChatAdapter
    pt = PrefixTree(chunk_tokens=512, byte_budget=64 << 20, admission_min_hits=1, disk_store=None)
    eng = _MockSessionEngine(model_name="disk-fwd-llm", prefix_tree=pt)
    disk_dir = tmp_path / "forwarded_disk"
    adapter = OpenAIChatAdapter(
        eng,
        model_name="disk-fwd-llm",
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        include_agx_telemetry=True,
    )
    assert pt.disk_store is not None
    assert pt.disk_store.disk_byte_budget == (128 << 20)

    # Verify attaching again does NOT clobber an already-configured disk_store
    existing_store = pt.disk_store
    assert attach_prefix_disk_store(adapter, tmp_path / "other_dir", prefix_disk_budget_mb=64) == []
    assert pt.disk_store is existing_store

    handler = make_chat_handler(adapter, enable_anthropic=False)
    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as srv:
        st, _, raw = _http_req(srv.host, srv.port, "GET", "/health")
        assert st == 200
        h = json.loads(raw)

        # PrefixDiskStore stats present and strictly PII-free (no root_dir / filesystem paths)
        assert "prefix_disk" in h
        pd_stats = h["prefix_disk"]
        assert pd_stats["enabled"] is True
        assert pd_stats["disk_byte_budget"] == (128 << 20)
        assert "root_dir" not in pd_stats

        # AGX telemetry snapshot present with expected fields
        assert "agx_telemetry" in h
        agx_snap = h["agx_telemetry"]
        assert agx_snap["device_utilization_pct"] == 14
        assert agx_snap["recovery_count"] == 0
        assert agx_snap["agx_trace_code_version"] == "3.44.6"

        # Strict PII audit across entire serialized /health response
        forbidden_prefix = "/" + "Users/"
        assert forbidden_prefix.lower() not in raw.lower()
        assert str(disk_dir) not in raw
        host_name = socket.gethostname()
        if host_name and len(host_name) >= 4:
            assert host_name.lower() not in raw.lower()

    # 2. UnifiedOpenAIServer isolates per-model prefix_disk_dir subdirs & emits single top-level agx_telemetry
    pt_u1 = PrefixTree(chunk_tokens=512, byte_budget=64 << 20, admission_min_hits=1, disk_store=None)
    pt_u2 = PrefixTree(chunk_tokens=512, byte_budget=64 << 20, admission_min_hits=1, disk_store=None)
    eu1 = _MockSessionEngine(model_name="org/model-a", prefix_tree=pt_u1)
    eu2 = _MockSessionEngine(model_name="org/model-b", prefix_tree=pt_u2)
    with UnifiedOpenAIServer(
        embedding_engines={"emb-1": _MockEmbeddingEngine()},
        chat_engines={"org/model-a": OpenAIChatAdapter(eu1, model_name="org/model-a"), "org/model-b": eu2},
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        prefix_disk_dir=tmp_path / "unified_disk",
        prefix_disk_budget_mb=64,
        include_agx_telemetry=True,
    ) as usrv:
        assert pt_u1.disk_store is not None and pt_u2.disk_store is not None
        assert pt_u1.disk_store.root_dir != pt_u2.disk_store.root_dir
        st_u, _, raw_u = _http_req(usrv.host, usrv.port, "GET", "/health")
        assert st_u == 200
        hu = json.loads(raw_u)
        assert hu["agx_telemetry"]["agx_trace_code_version"] == "3.44.6"
        assert hu["chat_models"]["org/model-a"]["prefix_disk"]["disk_byte_budget"] == (64 << 20)
        assert hu["chat_models"]["org/model-b"]["prefix_disk"]["disk_byte_budget"] == (64 << 20)
        assert "agx_telemetry" not in hu["chat_models"]["org/model-a"]
        assert "agx_telemetry" not in hu["embedding_models"]["emb-1"]
        assert ("/" + "Users/").lower() not in raw_u.lower()
        assert "root_dir" not in raw_u

    # 3. RollingChatHTTPServer forwards prefix_disk_dir & exposes prefix_disk + agx_telemetry
    pt_roll = PrefixTree(chunk_tokens=512, byte_budget=64 << 20, admission_min_hits=1, disk_store=None)
    eng_roll = _MockSessionEngine(model_name="roll-disk", prefix_tree=pt_roll)
    roll_ad = RollingOpenAIChatAdapter(
        eng_roll,
        backend=_make_mock_rolling_backend(),
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
    )
    with RollingChatHTTPServer(
        roll_ad,
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        prefix_disk_dir=tmp_path / "roll_disk_fwd",
        prefix_disk_budget_mb=96,
        include_agx_telemetry=True,
    ) as rsrv:
        assert pt_roll.disk_store is not None
        assert pt_roll.disk_store.disk_byte_budget == (96 << 20)
        st_r, _, raw_r = _http_req(rsrv.host, rsrv.port, "GET", "/health")
        assert st_r == 200
        hr = json.loads(raw_r)
        assert hr["prefix_disk"]["disk_byte_budget"] == (96 << 20)
        assert hr["agx_telemetry"]["device_utilization_pct"] == 14
        assert "root_dir" not in raw_r

    # 4. EmbeddingHTTPServer exposes agx_telemetry on /health (and omits when disabled)
    with EmbeddingHTTPServer(
        _MockEmbeddingEngine(),
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=True,
    ) as esrv:
        st_e, _, raw_e = _http_req(esrv.host, esrv.port, "GET", "/health")
        assert st_e == 200
        assert json.loads(raw_e)["agx_telemetry"]["recovery_count"] == 0

    # 5. Off-macOS / Linux degrades cleanly to None without crashing
    monkeypatch.setattr(srv_mod.platform, "system", lambda: "Linux")
    assert collect_agx_health_telemetry() is None
    assert collect_prefix_disk_health(_MockSessionEngine(prefix_tree=None)) is None

    # 6. Sanitizer rejects path-like AGXTraceCodeVersion values
    assert srv_mod._sanitize_agx_trace_version("3.44.6") == "3.44.6"
    assert srv_mod._sanitize_agx_trace_version("/" + "Users/alice/secret") is None
    assert srv_mod._sanitize_agx_trace_version("host with spaces") is None


def test_release_engine_session_fallback_and_validation_cpu() -> None:
    """Verify `release_engine_session` handles engines without local PrefixTree cleanly."""
    seen: list[tuple[str, bool]] = []

    class _ProxyEngine:
        def release_session(self, session_id: str, *, evict: bool = True) -> int:
            seen.append((session_id, evict))
            return 3

    res = release_engine_session(_ProxyEngine(), "proxy-sess-1", evict=False)
    assert seen == [("proxy-sess-1", False)]
    assert res["released_entries"] == 3
    assert res["reclaimed"] is True
    assert res["trees_scanned"] == 0

    # Rejects invalid session IDs fail-closed
    with pytest.raises(ValueError):
        release_engine_session(_ProxyEngine(), "")
    with pytest.raises(ValueError):
        release_engine_session(_ProxyEngine(), "../escape")
