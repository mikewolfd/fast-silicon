"""CPU unit and integration tests for subprocess-isolated idle eviction (`fast_shared.idle_evict`).

All tests spawn a tiny pure-Python mock engine subprocess (zero GPU, zero MLX, zero weights)
and use `http.client.HTTPConnection` for HTTP verification.
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_shared.idle_evict import (
    SubprocessGenerationBatchResult,
    SubprocessIdleEngineManager,
    WorkerCrashError,
    WorkerStartupError,
)
from fast_shared.rolling_server import (
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    make_rolling_chat_handler,
)
from fast_shared.server import ManagedHTTPServer

_MOCK_ENGINE_SOURCE = '''
"""Tiny pure-Python mock engine for CPU subprocess idle-eviction tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence


class TinySubprocMockEngine:
    def __init__(
        self,
        *,
        model_name: str = "tiny-mock-llm",
        startup_delay_sec: float = 0.0,
        batch_delay_sec: float = 0.0,
        stream_delay_sec: float = 0.01,
        marker_dir: str | None = None,
        fail_startup: bool = False,
    ) -> None:
        # Deliberately emit noisy stdout & stderr to verify IPC framing immunity.
        print("NOISY_STDOUT_BANNER_SHOULD_NOT_BREAK_IPC", flush=True)
        print("NOISY_STDERR_WARNING_SHOULD_NOT_BREAK_IPC", file=sys.stderr, flush=True)
        if startup_delay_sec > 0.0:
            time.sleep(float(startup_delay_sec))
        if fail_startup:
            raise RuntimeError("injected startup failure")
        self.model_name = str(model_name)
        self.ane_available = False
        self.default_mode = "gpu"
        self.batch_delay_sec = float(batch_delay_sec)
        self.stream_delay_sec = float(stream_delay_sec)
        self.marker_dir = Path(marker_dir) if marker_dir else None
        self._closed = False

    def _touch(self, name: str) -> None:
        if self.marker_dir is not None:
            self.marker_dir.mkdir(parents=True, exist_ok=True)
            (self.marker_dir / name).write_text(str(os.getpid()), encoding="utf-8")

    def generate_batch(self, prompts: Sequence[Any], **kwargs: Any) -> Any:
        print("STRAY_BATCH_STDOUT_NOISE", flush=True)
        delay = float(kwargs.get("batch_delay_sec", self.batch_delay_sec))
        if delay > 0.0:
            time.sleep(delay)
        if kwargs.get("raise_value_error"):
            raise ValueError("bad prompt parameter")
        items = []
        for p in prompts:
            if isinstance(p, str):
                txt = p
            else:
                txt = " ".join(str(m.get("content", "")) for m in p)
            out_txt = f"ECHO:{txt}"
            tids = [100 + (ord(ch) % 97) for ch in out_txt[:12]]
            items.append(
                SimpleNamespace(
                    text=out_txt,
                    parsed={"echo": txt},
                    token_ids=tids,
                    prompt_tokens=max(1, len(txt.split())),
                    completion_tokens=len(tids),
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                    reasoning="brief-thought",
                    tool_calls=None,
                )
            )
        return SimpleNamespace(
            items=items,
            stats={"worker_pid": os.getpid(), "docs": len(items)},
        )

    def generate_chat_stream(self, messages: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        print("STRAY_STREAM_STDOUT_NOISE", flush=True)
        if isinstance(messages, str):
            txt = messages
        else:
            txt = " ".join(str(m.get("content", "")) for m in messages)
        max_tokens = int(kwargs.get("max_tokens", 6))
        delay = float(kwargs.get("stream_delay_sec", self.stream_delay_sec))
        prompt_tokens = max(1, len(txt.split()))
        completed = False
        try:
            for idx in range(max(1, max_tokens)):
                if delay > 0.0:
                    time.sleep(delay)
                is_last = idx == max(1, max_tokens) - 1
                ev: dict[str, Any] = {
                    "content": f"tok{idx} ",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": idx + 1,
                }
                if is_last:
                    ev["finish_reason"] = "stop"
                yield ev
            completed = True
        finally:
            if not completed:
                self._touch(f"cancelled_{os.getpid()}.txt")

    def close(self) -> None:
        self._closed = True
        self._touch(f"closed_{os.getpid()}.txt")


def create_mock_engine(**kwargs: Any) -> TinySubprocMockEngine:
    return TinySubprocMockEngine(**kwargs)
'''


@pytest.fixture()
def mock_factory_env(tmp_path: Path) -> tuple[str, dict[str, str], Path]:
    mod_file = tmp_path / "_mock_subproc_engine.py"
    mod_file.write_text(_MOCK_ENGINE_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
    marker_dir = tmp_path / "markers"
    return "_mock_subproc_engine:create_mock_engine", env, marker_dir


def _pid_is_alive_or_zombie(pid: int) -> tuple[bool, bool]:
    """Return ``(exists, is_zombie)`` for a POSIX PID."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, False
    except PermissionError:
        return True, False
    # Check process state via `ps` to distinguish live process vs defunct zombie (`Z`).
    try:
        out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        stat = out.strip()
        if not stat:
            return False, False
        return True, ("Z" in stat)
    except Exception:
        return False, False


def _wait_for_state(mgr: SubprocessIdleEngineManager, target: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while mgr.state != target and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mgr.state == target, f"Timed out waiting for state={target!r}; status={mgr.status()}"


def _http_post_json(host: str, port: int, path: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        body = resp.read().decode("utf-8")
        return resp.status, resp_hdrs, body
    finally:
        conn.close()


def _http_get_json(host: str, port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw else {})
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Idle auto-eviction reaps real child PID (0 zombies) + stray stdout safety
# ---------------------------------------------------------------------------

def test_idle_auto_eviction_reaps_child_pid_zero_zombies(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "mock-evict", "marker_dir": str(marker_dir)},
        idle_unload_sec=0.15,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        assert mgr.state == "UNLOADED"
        assert mgr.worker_pid is None

        res = mgr.generate_batch(["hello world"])
        assert isinstance(res, SubprocessGenerationBatchResult)
        assert len(res.items) == 1
        assert res.items[0].text == "ECHO:hello world"
        assert res.items[0].parsed == {"echo": "hello world"}
        assert res.items[0].reasoning == "brief-thought"
        assert res.items[0].valid_json is True
        assert res.items[0].valid_schema is True
        assert mgr.model_name == "mock-evict"

        child_pid = mgr.worker_pid
        assert child_pid is not None and child_pid > 0
        assert res.stats["worker_pid"] == child_pid
        alive, is_zombie = _pid_is_alive_or_zombie(child_pid)
        assert alive and not is_zombie

        # Wait for automatic watchdog eviction after idle_unload_sec
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        assert mgr.evict_count == 1
        assert mgr.worker_pid is None

        # Verify child PID is completely reaped (neither alive nor zombie) and close() ran
        time.sleep(0.05)
        alive_after, zombie_after = _pid_is_alive_or_zombie(child_pid)
        assert not alive_after and not zombie_after, f"Leaked/zombie child pid={child_pid}"
        assert (marker_dir / f"closed_{child_pid}.txt").is_file()

        # Worker-side ValueError propagates cleanly without killing a healthy worker
        with pytest.raises(ValueError, match="bad prompt parameter"):
            mgr.generate_batch(["oops"], raise_value_error=True)
        assert mgr.state == "READY"
        ok = mgr.generate_batch(["recovered"])
        assert ok.items[0].text == "ECHO:recovered"


# ---------------------------------------------------------------------------
# 2. Strict single-flight spawn under N=8 concurrent cold callers
# ---------------------------------------------------------------------------

def test_single_flight_eight_concurrent_cold_callers(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    n_callers = 8
    barrier = threading.Barrier(n_callers)
    results: list[dict[str, Any]] = []
    res_lock = threading.Lock()

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"startup_delay_sec": 0.15},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        def _caller(idx: int) -> None:
            barrier.wait()
            r = mgr.generate_batch([f"caller-{idx}"])
            with res_lock:
                results.append({"idx": idx, "text": r.items[0].text, "pid": r.stats["worker_pid"]})

        threads = [threading.Thread(target=_caller, args=(i,)) for i in range(n_callers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert len(results) == n_callers
        assert mgr.spawn_count == 1, f"Expected strictly 1 spawn, got {mgr.spawn_count}"
        assert mgr.generation == 1
        assert len({r["pid"] for r in results}) == 1
        assert mgr.status()["single_flight_waiters_total"] == n_callers - 1
        for r in results:
            assert r["text"] == f"ECHO:caller-{r['idx']}"


# ---------------------------------------------------------------------------
# 3. Active request pins worker past idle_unload_sec; evicts only after completion
# ---------------------------------------------------------------------------

def test_active_request_pins_worker_past_idle_timeout(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"batch_delay_sec": 0.35},
        idle_unload_sec=0.12,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        # Warm worker first
        _ = mgr.generate_batch(["warm"], batch_delay_sec=0.0)
        pid1 = mgr.worker_pid
        assert pid1 is not None

        done_box: dict[str, Any] = {}

        def _slow_call() -> None:
            done_box["res"] = mgr.generate_batch(["long-running"], batch_delay_sec=0.35)

        t = threading.Thread(target=_slow_call)
        t.start()

        # Sleep past idle_unload_sec while request is still active -> MUST stay pinned!
        time.sleep(0.20)
        assert mgr.active_requests == 1
        assert mgr.state == "READY"
        assert mgr.evict_count == 0
        assert mgr.evict_now(wait_if_busy=False) is False

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert done_box["res"].items[0].text == "ECHO:long-running"
        assert done_box["res"].stats["worker_pid"] == pid1

        # Once finished, watchdog automatically evicts after idle_unload_sec
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        assert mgr.evict_count == 1
        alive, zombie = _pid_is_alive_or_zombie(pid1)
        assert not alive and not zombie


# ---------------------------------------------------------------------------
# 4. 5-cycle spawn -> infer -> evict -> respawn parity + bounded parent memory
# ---------------------------------------------------------------------------

def test_five_cycle_spawn_infer_evict_respawn_parity_and_bounded_memory(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    seen_pids: list[int] = []
    texts: list[str] = []
    token_id_lists: list[list[int]] = []
    parent_phys_mb: list[float] = []

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={},
        idle_unload_sec=0.10,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        for cyc in range(1, 6):
            res = mgr.generate_batch(["deterministic five-cycle prompt"])
            pid = int(res.stats["worker_pid"])
            seen_pids.append(pid)
            texts.append(res.items[0].text)
            token_id_lists.append(list(res.items[0].token_ids))
            assert mgr.spawn_count == cyc
            assert mgr.generation == cyc

            _wait_for_state(mgr, "UNLOADED", timeout=5.0)
            assert mgr.evict_count == cyc
            alive, zombie = _pid_is_alive_or_zombie(pid)
            assert not alive and not zombie, f"Cycle {cyc} left live/zombie worker pid={pid}"
            parent_phys_mb.append(float(mgr.status()["parent_mem"]["phys_footprint_mb"]))

    assert len(set(seen_pids)) == 5
    assert len(set(texts)) == 1
    assert all(tids == token_id_lists[0] for tids in token_id_lists)
    # Check maximum upward growth after any prior cycle (OS purging residual earlier-test buffers
    # in the same pytest process causes footprint to drop, which is healthy, not a leak).
    max_upward_growth_mb = max(
        (parent_phys_mb[i] - min(parent_phys_mb[:i]) for i in range(1, len(parent_phys_mb))),
        default=0.0,
    )
    assert max_upward_growth_mb <= 32.0, (
        f"Parent 5-cycle upward footprint growth exceeded 32 MiB: {max_upward_growth_mb:.2f} MiB ({parent_phys_mb})"
    )


# ---------------------------------------------------------------------------
# 5. Streaming delta delivery & abrupt client disconnect cancellation safety
# ---------------------------------------------------------------------------

def test_streaming_delta_delivery_and_disconnect_safety(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"stream_delay_sec": 0.015, "marker_dir": str(marker_dir)},
        idle_unload_sec=0.20,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        chunks = list(mgr.stream_generate([{"role": "user", "content": "hi there"}], max_tokens=5))
        assert "".join(c.get("content", "") for c in chunks) == "tok0 tok1 tok2 tok3 tok4 "
        assert chunks[-1].get("finish_reason") == "stop"
        assert mgr.active_requests == 0

        pid = mgr.worker_pid
        assert pid is not None

        # Abrupt mid-stream disconnect: read 1 chunk then close generator immediately
        gen = mgr.iter_generate_stream([{"role": "user", "content": "long stream"}], max_tokens=40, stream_delay_sec=0.02)
        first = next(gen)
        assert first["content"] == "tok0 "
        assert mgr.active_requests == 1
        gen.close()
        assert mgr.active_requests == 0

        # Worker must observe cancel and close its generator cleanly
        deadline = time.monotonic() + 3.0
        cancel_marker = marker_dir / f"cancelled_{pid}.txt"
        while not cancel_marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert cancel_marker.is_file(), "Worker did not cancel/close stream after client disconnect"

        # Subsequent request works and idle eviction reaps worker cleanly
        after = list(mgr.generate_chat_stream("after disconnect", max_tokens=2, stream_delay_sec=0.005))
        assert "".join(c.get("content", "") for c in after) == "tok0 tok1 "
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        alive, zombie = _pid_is_alive_or_zombie(pid)
        assert not alive and not zombie


# ---------------------------------------------------------------------------
# 6. Unexpected child SIGKILL recovery without hanging waiters + startup failure
# ---------------------------------------------------------------------------

def test_unexpected_sigkill_crash_recovery_without_hanging_waiters(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        # Warm worker
        r0 = mgr.generate_batch(["initial"])
        doomed_pid = int(r0.stats["worker_pid"])
        assert doomed_pid == mgr.worker_pid

        err_box: dict[str, BaseException] = {}
        started_slow = threading.Event()

        def _waiter() -> None:
            started_slow.set()
            try:
                mgr.generate_batch(["will-crash"], batch_delay_sec=5.0)
            except BaseException as exc:
                err_box["exc"] = exc

        t = threading.Thread(target=_waiter)
        t.start()
        assert started_slow.wait(timeout=2.0)
        # Wait briefly until request is active inside worker, then SIGKILL child!
        deadline = time.monotonic() + 2.0
        while mgr.active_requests == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert mgr.active_requests == 1

        t_kill = time.perf_counter()
        os.kill(doomed_pid, signal.SIGKILL)
        t.join(timeout=4.0)
        elapsed_after_kill = time.perf_counter() - t_kill

        assert not t.is_alive(), "Waiter hung after child SIGKILL!"
        assert elapsed_after_kill < 2.5, f"Crash wakeup took too long: {elapsed_after_kill:.2f}s"
        assert isinstance(err_box.get("exc"), WorkerCrashError)
        assert mgr.active_requests == 0
        assert mgr.crash_count >= 1
        _wait_for_state(mgr, "UNLOADED", timeout=3.0)

        alive, zombie = _pid_is_alive_or_zombie(doomed_pid)
        assert not alive and not zombie

        # Next request transparently respawns a brand-new healthy worker!
        r1 = mgr.generate_batch(["after-crash"])
        assert r1.items[0].text == "ECHO:after-crash"
        new_pid = int(r1.stats["worker_pid"])
        assert new_pid != doomed_pid
        assert mgr.spawn_count == 2


def test_startup_failure_raises_cleanly_and_leaves_unloaded(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"fail_startup": True},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        with pytest.raises(WorkerStartupError, match="injected startup failure"):
            mgr.generate_batch(["hi"])
        assert mgr.state == "UNLOADED"
        assert mgr.worker_pid is None
        assert mgr.spawn_count == 0


# ---------------------------------------------------------------------------
# 7. End-to-end HTTP test with make_rolling_chat_handler (http.client only)
# ---------------------------------------------------------------------------

def test_e2e_http_with_make_rolling_chat_handler_and_lifecycle_routes(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "subproc-rolling-llm", "stream_delay_sec": 0.005},
        idle_unload_sec=60.0,
        model_name="subproc-rolling-llm",
        env=env,
        register_atexit=False,
    ) as mgr:
        adapter = RollingOpenAIChatAdapter(
            mgr,
            model_name="subproc-rolling-llm",
            max_concurrent_streams=4,
            min_free_mem_gib=0.0,
            retry_after_sec=2,
            free_mem_reader=lambda: 16.0,
        )
        handler_cls = make_rolling_chat_handler(adapter, enable_anthropic=True)
        with ManagedHTTPServer(handler_cls, host="127.0.0.1", port=0) as srv:
            try:
                # 1. GET /v1/lifecycle before first request -> UNLOADED
                st, lc0 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
                assert st == 200
                assert lc0["lifecycle"]["state"] == "UNLOADED"
                assert lc0["lifecycle"]["loaded"] is False

                # 2. OpenAI streaming SSE triggers lazy spawn
                st_sse, _h, raw_sse = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "stream test"}],
                        "max_tokens": 4,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                assert st_sse == 200
                assert "tok0 " in raw_sse
                assert "tok3 " in raw_sse
                assert "data: [DONE]" in raw_sse

                # 3. OpenAI non-streaming completion works via reconstructed SubprocessGenerationBatchResult
                st_ns, _h, raw_ns = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "batch test"}],
                        "stream": False,
                    },
                )
                assert st_ns == 200
                ns_json = json.loads(raw_ns)
                assert ns_json["choices"][0]["message"]["content"] == "ECHO:batch test"

                # 4. Anthropic /v1/messages streaming works through the same handler
                st_anth, _h, raw_anth = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/messages",
                    {
                        "model": "subproc-rolling-llm",
                        "max_tokens": 3,
                        "stream": True,
                        "messages": [{"role": "user", "content": "anthropic stream"}],
                    },
                    headers={"anthropic-version": "2023-06-01"},
                )
                assert st_anth == 200
                assert "event: message_start" in raw_anth
                assert "tok0 " in raw_anth
                assert "event: message_stop" in raw_anth

                # 5. GET /health includes rolling_sse + lifecycle
                st_h, health = _http_get_json(srv.host, srv.port, "/health")
                assert st_h == 200
                assert health["lifecycle"]["loaded"] is True
                pid1 = int(health["lifecycle"]["worker_pid"])
                assert pid1 > 0
                assert health["rolling_sse"]["mode"] == "subprocess_proxy"

                # 6. POST /v1/lifecycle/evict cleanly evicts & reaps child PID
                st_ev, _h, raw_ev = _http_post_json(srv.host, srv.port, "/v1/lifecycle/evict", {})
                assert st_ev == 200
                ev_json = json.loads(raw_ev)
                assert ev_json["evicted"] is True
                assert ev_json["lifecycle"]["state"] == "UNLOADED"
                alive, zombie = _pid_is_alive_or_zombie(pid1)
                assert not alive and not zombie

                # 7. Next SSE request transparently respawns a new worker PID!
                st_re, _h, raw_re = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "respawn test"}],
                        "max_tokens": 2,
                        "stream": True,
                    },
                )
                assert st_re == 200
                assert "tok0 " in raw_re
                st_lc2, lc2 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
                assert st_lc2 == 200
                assert lc2["lifecycle"]["spawn_count"] == 2
                assert lc2["lifecycle"]["worker_pid"] != pid1
            finally:
                adapter.close()


def test_make_chat_handler_lifecycle_and_anthropic_integration(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    """Verify server.py:make_chat_handler exposes /v1/lifecycle & /v1/lifecycle/evict cleanly."""
    from fast_shared.server import OpenAIChatAdapter, make_chat_handler

    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"stream_delay_sec": 0.005},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        adapter = OpenAIChatAdapter(mgr, model_name="subproc-chat-llm")
        handler_cls = make_chat_handler(adapter, enable_anthropic=True)
        with ManagedHTTPServer(handler_cls, host="127.0.0.1", port=0) as srv:
            st0, lc0 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st0 == 200
            assert lc0["lifecycle"]["state"] == "UNLOADED"

            st_msg, _h, raw_msg = _http_post_json(
                srv.host,
                srv.port,
                "/v1/messages",
                {
                    "model": "subproc-chat-llm",
                    "max_tokens": 4,
                    "messages": [{"role": "user", "content": "hello standard server"}],
                },
                headers={"anthropic-version": "2023-06-01"},
            )
            assert st_msg == 200
            msg_json = json.loads(raw_msg)
            text_blocks = [b["text"] for b in msg_json["content"] if b.get("type") == "text"]
            assert any("ECHO:" in t for t in text_blocks), f"Unexpected content blocks: {msg_json['content']}"

            st_h, health = _http_get_json(srv.host, srv.port, "/health")
            assert st_h == 200
            assert health["lifecycle"]["loaded"] is True
            pid1 = int(health["lifecycle"]["worker_pid"])
            assert pid1 > 0

            st_ev, _h, raw_ev = _http_post_json(srv.host, srv.port, "/v1/lifecycle/evict", {})
            assert st_ev == 200
            ev_json = json.loads(raw_ev)
            assert ev_json["evicted"] is True
            assert ev_json["lifecycle"]["state"] == "UNLOADED"
            alive, zombie = _pid_is_alive_or_zombie(pid1)
            assert not alive and not zombie

