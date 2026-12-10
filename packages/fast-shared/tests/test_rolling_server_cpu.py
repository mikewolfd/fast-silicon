"""Exhaustive CPU unit & chaos test suite for `fs-sgzx` (Rolling SSE + SALT + Idle Eviction)."""

from __future__ import annotations

import gc
import http.client
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import weakref

import pytest

from fast_shared.bench import DeviceMemoryGuard, DeviceMemorySnapshot
from fast_shared.server import ManagedHTTPServer

from fast_shared.rolling_server import (
    CallbackRollingSlotBackend,
    ContinuousStreamingDispatcher,
    PreparedStreamRequest,
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    SaltAdmissionController,
    SlotStepOutput,
    StreamAdmissionRejectedError,
    detect_engine_profile,
    flush_utf8_delta,
    make_rolling_chat_handler,
    resolve_safe_max_concurrent_streams,
)


class MockRollingSlotBackend:
    """Deterministic CPU mock slot backend simulating real GPU prefill & batched decode steps."""

    def __init__(
        self,
        *,
        prefill_delay_sec: float = 0.005,
        decode_delay_sec: float = 0.005,
        step_barrier_hook: Any | None = None,
        fail_on_tag: str | None = None,
    ) -> None:
        self.prefill_delay_sec = float(prefill_delay_sec)
        self.decode_delay_sec = float(decode_delay_sec)
        self.step_barrier_hook = step_barrier_hook
        self.fail_on_tag = fail_on_tag

        self._lock = threading.Lock()
        self.slots: dict[int, dict[str, Any]] = {}
        self.prefill_calls: list[list[int]] = []
        self.decode_calls: list[list[int]] = []
        self.released_slots: list[int] = []
        self.reset_count: int = 0

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(messages, str):
            text = messages
        else:
            text = " ".join(str(m.get("content", "")) for m in messages)
        # Allow test prompts to specify synthetic prompt length via `[LEN=N]` and tag `[TAG=X]`.
        prompt_len = max(4, len(text.split()))
        tag = "req"
        for part in text.split():
            if part.startswith("[LEN=") and part.endswith("]"):
                prompt_len = int(part[5:-1])
            elif part.startswith("[TAG=") and part.endswith("]"):
                tag = part[5:-1]
        prompt_ids = [100 + (i % 50) for i in range(prompt_len)]
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=prompt_len,
            extra={"tag": tag, "raw_text": text},
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        sids = [sid for sid, _ in slot_requests]
        with self._lock:
            self.prefill_calls.append(list(sids))
        if self.prefill_delay_sec > 0:
            time.sleep(self.prefill_delay_sec)
        outputs: dict[int, SlotStepOutput] = {}
        for sid, req in slot_requests:
            tag = str(req.extra.get("tag", f"s{sid}"))
            if self.fail_on_tag is not None and tag == self.fail_on_tag:
                raise RuntimeError(f"Injected prefill failure for {tag}")
            st = {
                "tag": tag,
                "max_tokens": req.max_tokens,
                "prompt_tokens": req.prompt_tokens,
                "step": 0,
            }
            with self._lock:
                self.slots[sid] = st
            if req.max_tokens <= 0:
                outputs[sid] = SlotStepOutput(
                    delta_text="",
                    token_ids=(),
                    done=True,
                    finish_reason="length",
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=0,
                )
            else:
                st["step"] = 1
                done = st["step"] >= req.max_tokens
                outputs[sid] = SlotStepOutput(
                    delta_text=f"{tag}:0 ",
                    token_ids=(1000 + sid * 100 + 0,),
                    done=done,
                    finish_reason="length" if done else None,
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=1,
                )
        return outputs

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        with self._lock:
            self.decode_calls.append(list(active_slot_ids))
        if self.step_barrier_hook is not None:
            self.step_barrier_hook(list(active_slot_ids))
        if self.decode_delay_sec > 0:
            time.sleep(self.decode_delay_sec)
        outputs: dict[int, SlotStepOutput] = {}
        for sid in active_slot_ids:
            with self._lock:
                st = self.slots[sid]
            step_idx = st["step"]
            st["step"] = step_idx + 1
            done = st["step"] >= st["max_tokens"]
            tag = st["tag"]
            outputs[sid] = SlotStepOutput(
                delta_text=f"{tag}:{step_idx} ",
                token_ids=(1000 + sid * 100 + step_idx,),
                done=done,
                finish_reason="length" if done else None,
                prompt_tokens=st["prompt_tokens"],
                completion_tokens=st["step"],
            )
        return outputs

    def release_slot(self, slot_id: int) -> None:
        with self._lock:
            self.slots.pop(slot_id, None)
            self.released_slots.append(slot_id)

    def reset_cache(self) -> None:
        with self._lock:
            self.slots.clear()
            self.reset_count += 1


class MockNonStreamingEngine:
    """Minimal mock engine supporting `generate_batch` for testing ChatMicroBatcher preservation."""

    def __init__(self, *, model_name: str = "mock-dense-4b", payload_mb: int = 0) -> None:
        self.model_name = model_name
        self.ane_available = False
        self.default_mode = "gpu"
        self.closed = False
        self.batch_calls: int = 0
        self._blob = bytearray(payload_mb * 1024 * 1024) if payload_mb > 0 else b""

    def generate_batch(self, prompts: Sequence[Any], **kwargs: Any) -> Any:
        self.batch_calls += 1
        items = []
        for p in prompts:
            txt = p if isinstance(p, str) else " ".join(str(m.get("content", "")) for m in p)
            items.append(
                SimpleNamespace(
                    text=f"BATCH_OK:{txt}",
                    prompt_tokens=len(txt.split()),
                    completion_tokens=3,
                    finish_reason="stop",
                )
            )
        return SimpleNamespace(items=items, stats={"docs": len(items), "microbatch": True})

    def close(self) -> None:
        self.closed = True
        self._blob = b""


def _read_sse_response(
    host: str,
    port: int,
    payload: dict[str, Any],
    *,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], list[dict[str, Any]], float | None, float]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw else {}
            return resp.status, headers, [body], None, time.perf_counter() - t0

        events: list[dict[str, Any]] = []
        ttft_sec: float | None = None
        while True:
            line = resp.fp.readline()
            if not line:
                break
            text = line.decode("utf-8").strip()
            if not text.startswith("data: "):
                continue
            data_str = text[len("data: ") :]
            if data_str == "[DONE]":
                break
            ev = json.loads(data_str)
            events.append(ev)
            delta = ev.get("choices", [{}])[0].get("delta", {})
            if ttft_sec is None and delta.get("content"):
                ttft_sec = time.perf_counter() - t0
        return resp.status, headers, events, ttft_sec, time.perf_counter() - t0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Kill-list ceiling & policy checks
# ---------------------------------------------------------------------------

def test_kill_list_slot_ceilings_and_gdn_policy() -> None:
    b_dense_24, pol_d24 = resolve_safe_max_concurrent_streams(16, host_ram_gib=24.0, is_moe_256e=False)
    assert b_dense_24 == 8
    assert pol_d24["clamped"] is True
    assert pol_d24["ceiling"] == 8

    b_moe_24, pol_m24 = resolve_safe_max_concurrent_streams(8, host_ram_gib=24.0, is_moe_256e=True)
    assert b_moe_24 == 4
    assert pol_m24["clamped"] is True
    assert pol_m24["ceiling"] == 4

    b_gdn_48, pol_g48 = resolve_safe_max_concurrent_streams(8, host_ram_gib=48.0, is_moe_256e=False, is_gdn=True)
    assert b_gdn_48 == 8
    assert pol_g48.get("recommended_gdn_state_mode") == "int8_ef4"

    moe_eng = SimpleNamespace(model_name="Qwen/Qwen4-35B-A3B", model=SimpleNamespace(num_experts=256, enable_moe=True))
    prof = detect_engine_profile(moe_eng)
    assert prof["is_moe_256e"] is True
    assert prof["is_gdn"] is True


# ---------------------------------------------------------------------------
# 2. Concurrent interleaved SSE + zero corruption + intact ChatMicroBatcher
# ---------------------------------------------------------------------------

def test_concurrent_interleaved_sse_streams_and_intact_microbatcher() -> None:
    eng = MockNonStreamingEngine()
    backend = MockRollingSlotBackend(prefill_delay_sec=0.01, decode_delay_sec=0.015)
    adapter = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
    )

    specs = [
        ("C0", 512, 12),
        ("C1", 1024, 12),
        ("C2", 1536, 12),
        ("C3", 2048, 12),
    ]
    results: dict[str, dict[str, Any]] = {}
    barrier = threading.Barrier(len(specs) + 1)

    with RollingChatHTTPServer(adapter, host="127.0.0.1", port=0) as srv:
        def _run_stream(tag: str, plen: int, ntok: int) -> None:
            barrier.wait()
            status, _hdrs, events, ttft_s, wall_s = _read_sse_response(
                srv.host,
                srv.port,
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": f"[TAG={tag}] [LEN={plen}] hello"}],
                    "max_tokens": ntok,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            content = "".join(
                ev["choices"][0].get("delta", {}).get("content", "")
                for ev in events
                if ev.get("choices")
            )
            results[tag] = {
                "status": status,
                "content": content,
                "ttft_s": ttft_s,
                "wall_s": wall_s,
                "usage": events[-1].get("usage") if events else None,
            }

        threads = [threading.Thread(target=_run_stream, args=sp) for sp in specs]
        for t in threads:
            t.start()
        barrier.wait()

        # Simultaneously fire a non-streaming request to verify ChatMicroBatcher stays intact!
        conn_ns = http.client.HTTPConnection(srv.host, srv.port, timeout=10)
        conn_ns.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": "non-streaming ping"}],
                    "stream": False,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp_ns = conn_ns.getresponse()
        ns_body = json.loads(resp_ns.read().decode("utf-8"))
        conn_ns.close()

        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        stats = adapter.dispatcher.stats()

    assert resp_ns.status == 200
    assert ns_body["choices"][0]["message"]["content"] == "BATCH_OK:non-streaming ping"
    assert eng.batch_calls == 1

    # Every client must receive 100% exact, uncorrupted tokens belonging strictly to its own prompt!
    for tag, plen, ntok in specs:
        r = results[tag]
        assert r["status"] == 200
        expected = "".join(f"{tag}:{i} " for i in range(ntok))
        assert r["content"] == expected, f"Token corruption for {tag}: {r['content']!r} != {expected!r}"
        assert r["usage"]["prompt_tokens"] == plen
        assert r["usage"]["completion_tokens"] == ntok

    # Prove true concurrent multi-slot batching (NOT mutex-serialized!)
    assert stats["max_active_slots_seen"] >= 3
    assert stats["decode_batched_steps_total"] > 0
    assert stats["active_slots"] == 0
    assert stats["free_slots"] == 4
    assert stats["leaked_slots"] == 0
    assert stats["admission"]["in_flight"] == 0

    # Last client's TTFT must arrive well before the earliest client finishes all tokens.
    max_ttft = max(results[tag]["ttft_s"] for tag, _, _ in specs)
    min_wall = min(results[tag]["wall_s"] for tag, _, _ in specs)
    assert max_ttft < min_wall, f"Streams were serialized! max_ttft={max_ttft:.3f}s >= min_wall={min_wall:.3f}s"


# ---------------------------------------------------------------------------
# 3. Abrupt mid-stream client disconnect / broken pipe chaos (0 zombie slots)
# ---------------------------------------------------------------------------

def test_abrupt_tcp_disconnect_releases_slot_immediately_with_zero_leaks() -> None:
    eng = MockNonStreamingEngine()
    backend = MockRollingSlotBackend(prefill_delay_sec=0.005, decode_delay_sec=0.02)
    adapter = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
    )

    results: dict[str, dict[str, Any]] = {}
    disconnected_event = threading.Event()

    with RollingChatHTTPServer(adapter, host="127.0.0.1", port=0) as srv:
        def _healthy_client(tag: str, ntok: int) -> None:
            status, _hdrs, events, _ttft, _wall = _read_sse_response(
                srv.host,
                srv.port,
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": f"[TAG={tag}] [LEN=64] work"}],
                    "max_tokens": ntok,
                    "stream": True,
                },
            )
            content = "".join(
                ev["choices"][0].get("delta", {}).get("content", "")
                for ev in events
                if ev.get("choices")
            )
            results[tag] = {"status": status, "content": content}

        def _abrupt_drop_client() -> None:
            body = json.dumps(
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": "[TAG=DROP] [LEN=64] drop me"}],
                    "max_tokens": 40,
                    "stream": True,
                }
            ).encode("utf-8")
            raw_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {srv.host}:{srv.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + body
            sock = socket.create_connection((srv.host, srv.port), timeout=5.0)
            sock.sendall(raw_req)
            buf = b""
            # Read just until 2 SSE data lines arrive, then hard-close socket mid-stream!
            while buf.count(b"data: ") < 2:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            sock.close()
            disconnected_event.set()

        t_drop = threading.Thread(target=_abrupt_drop_client)
        t_h0 = threading.Thread(target=_healthy_client, args=("H0", 25))
        t_h1 = threading.Thread(target=_healthy_client, args=("H1", 25))
        t_h2 = threading.Thread(target=_healthy_client, args=("H2", 25))
        for t in (t_drop, t_h0, t_h1, t_h2):
            t.start()

        assert disconnected_event.wait(timeout=5.0)
        # Wait briefly (<= 150ms) for server write BrokenPipe -> slot release, then admit a 5th client!
        deadline = time.monotonic() + 2.0
        while adapter.dispatcher.admission.in_flight >= 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert adapter.dispatcher.admission.in_flight < 4, "Disconnected client leaked its slot/ticket!"

        t_h3 = threading.Thread(target=_healthy_client, args=("H3", 10))
        t_h3.start()

        for t in (t_drop, t_h0, t_h1, t_h2, t_h3):
            t.join(timeout=10.0)
            assert not t.is_alive()

        stats = adapter.dispatcher.stats()

    for tag, ntok in (("H0", 25), ("H1", 25), ("H2", 25), ("H3", 10)):
        assert results[tag]["status"] == 200
        assert results[tag]["content"] == "".join(f"{tag}:{i} " for i in range(ntok))

    assert stats["active_slots"] == 0
    assert stats["free_slots"] == 4
    assert stats["leaked_slots"] == 0
    assert stats["admission"]["in_flight"] == 0
    assert stats["cancelled_total"] >= 1


def test_rapid_generator_close_disconnect_storm_zero_slot_leak() -> None:
    backend = MockRollingSlotBackend(prefill_delay_sec=0.002, decode_delay_sec=0.004)
    disp = ContinuousStreamingDispatcher(
        backend=backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
    )
    try:
        for i in range(20):
            gens = []
            for j in range(4):
                g = disp.stream_chat(f"[TAG=S{i}_{j}] [LEN=32] storm", max_tokens=30)
                gens.append(g)
            # Read 1 chunk from each, then close half abruptly and finish the rest
            for idx, g in enumerate(gens):
                first = next(g)
                assert "content" in first
                if idx % 2 == 0:
                    g.close()
            for idx, g in enumerate(gens):
                if idx % 2 == 1:
                    list(g)
            # Wait briefly for worker to reap closed slots
            deadline = time.monotonic() + 2.0
            while disp.admission.in_flight > 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert disp.active_slots == 0
            assert disp.admission.in_flight == 0

        stats = disp.stats()
        assert stats["leaked_slots"] == 0
        assert stats["free_slots"] == 4
        assert stats["cancelled_total"] >= 40
        assert stats["completed_total"] >= 40
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 4. SALT fail-fast admission control (HTTP 429 + Retry-After)
# ---------------------------------------------------------------------------

def test_salt_429_slot_saturation_and_uma_headroom_shedding() -> None:
    gate = threading.Event()
    entered_two = threading.Event()

    def _barrier_hook(active_sids: list[int]) -> None:
        if len(active_sids) >= 2:
            entered_two.set()
            gate.wait(timeout=5.0)

    avail_gib = {"val": 16.0}
    eng = MockNonStreamingEngine()
    backend = MockRollingSlotBackend(
        prefill_delay_sec=0.005,
        decode_delay_sec=0.01,
        step_barrier_hook=_barrier_hook,
    )
    adapter = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=2,
        min_free_mem_gib=2.0,
        retry_after_sec=3,
        free_mem_reader=lambda: avail_gib["val"],
    )

    admitted_res: dict[str, tuple[int, str]] = {}

    with RollingChatHTTPServer(adapter, host="127.0.0.1", port=0) as srv:
        def _admitted(tag: str) -> None:
            st, _hdrs, evs, _ttft, _wall = _read_sse_response(
                srv.host,
                srv.port,
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": f"[TAG={tag}] [LEN=32] ok"}],
                    "max_tokens": 5,
                    "stream": True,
                },
            )
            txt = "".join(e["choices"][0].get("delta", {}).get("content", "") for e in evs if e.get("choices"))
            admitted_res[tag] = (st, txt)

        t0 = threading.Thread(target=_admitted, args=("A0",))
        t1 = threading.Thread(target=_admitted, args=("A1",))
        t0.start()
        t1.start()
        assert entered_two.wait(timeout=5.0)

        # Both slots are active: 3 excess clients MUST be shed fail-fast with HTTP 429 + Retry-After!
        for k in range(3):
            st, hdrs, evs, _ttft, _wall = _read_sse_response(
                srv.host,
                srv.port,
                {
                    "model": "mock-dense-4b",
                    "messages": [{"role": "user", "content": f"[TAG=X{k}] [LEN=32] overload"}],
                    "max_tokens": 5,
                    "stream": True,
                },
            )
            assert st == 429
            assert hdrs.get("retry-after") == "3"
            assert evs[0]["error"]["type"] == "rate_limit_error"
            assert evs[0]["error"]["reason"] == "max_concurrent_streams_reached"

        # Release the 2 admitted streams; they must complete cleanly without corruption!
        gate.set()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert admitted_res["A0"] == (200, "A0:0 A0:1 A0:2 A0:3 A0:4 ")
        assert admitted_res["A1"] == (200, "A1:0 A1:1 A1:2 A1:3 A1:4 ")

        # Now drop available UMA headroom below min_free_mem_gib -> must fail-fast 429 even at 0 active slots!
        avail_gib["val"] = 0.75
        st_uma, hdrs_uma, evs_uma, _ttft, _wall = _read_sse_response(
            srv.host,
            srv.port,
            {
                "model": "mock-dense-4b",
                "messages": [{"role": "user", "content": "[TAG=LOW] [LEN=32] uma"}],
                "max_tokens": 5,
                "stream": True,
            },
        )
        assert st_uma == 429
        assert hdrs_uma.get("retry-after") == "3"
        assert evs_uma[0]["error"]["reason"] == "uma_headroom_exhausted"

        # Restore UMA headroom -> request succeeds with HTTP 200!
        avail_gib["val"] = 12.0
        st_ok, _h, evs_ok, _ttft, _wall = _read_sse_response(
            srv.host,
            srv.port,
            {
                "model": "mock-dense-4b",
                "messages": [{"role": "user", "content": "[TAG=RECOVER] [LEN=32] ok"}],
                "max_tokens": 3,
                "stream": True,
            },
        )
        assert st_ok == 200
        assert "".join(e["choices"][0].get("delta", {}).get("content", "") for e in evs_ok if e.get("choices")) == (
            "RECOVER:0 RECOVER:1 RECOVER:2 "
        )

        adm_stats = adapter.dispatcher.admission.stats()
        assert adm_stats["rejected_slots_total"] == 3
        assert adm_stats["rejected_uma_total"] == 1
        assert adm_stats["in_flight"] == 0


def test_salt_device_memory_guard_and_anthropic_error_format() -> None:
    snap_box = {
        "snap": DeviceMemorySnapshot(
            allocated_bytes=10 * (1024**3),
            recommended_bytes=36 * (1024**3),
            footprint_bytes=10 * (1024**3),
            mapped_bytes=0,
        )
    }
    guard = DeviceMemoryGuard(trip_fraction=0.98, measure=lambda: snap_box["snap"])
    guard.arm()
    ctrl = SaltAdmissionController(
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        retry_after_sec=5,
        memory_guard=guard,
    )
    t1 = ctrl.try_admit()
    t1.release()

    # Push allocated bytes above 98% of recommended working set
    snap_box["snap"] = DeviceMemorySnapshot(
        allocated_bytes=int(35.8 * (1024**3)),
        recommended_bytes=36 * (1024**3),
        footprint_bytes=int(35.8 * (1024**3)),
        mapped_bytes=0,
    )
    with pytest.raises(StreamAdmissionRejectedError) as exc_info:
        ctrl.try_admit()
    err = exc_info.value
    assert err.status_code == 429
    assert err.retry_after_sec == 5
    assert err.reason == "device_memory_guard"
    anth = err.to_anthropic_error()
    assert anth["type"] == "error"
    assert anth["error"]["type"] == "overloaded_error"


# ---------------------------------------------------------------------------
# 5. B=1 fast path, UTF-8 streaming, backend error isolation & callback hook
# ---------------------------------------------------------------------------

def test_b1_fast_path_utf8_flush_and_error_isolation() -> None:
    # Multi-byte UTF-8 replacement-char holdback test
    byte_seq = {1: b"\xf0\x9f", 2: b"\x9a\x80", 3: b"!"}

    def _dec(ids: Sequence[int]) -> str:
        raw = b"".join(byte_seq[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    d1, c1 = flush_utf8_delta(_dec, [1], 0, final=False)
    assert d1 == "" and c1 == 0  # Incomplete rocket emoji held back (no `\ufffd` leaked!)
    d2, c2 = flush_utf8_delta(_dec, [1, 2], c1, final=False)
    assert d2 == "🚀" and c2 == 1
    d3, c3 = flush_utf8_delta(_dec, [1, 2, 3], c2, final=True)
    assert d3 == "!" and c3 == 2

    # Error isolation: injected failure fails only that request and leaks 0 slots
    backend = MockRollingSlotBackend(prefill_delay_sec=0.001, decode_delay_sec=0.001, fail_on_tag="BOOM")
    disp = ContinuousStreamingDispatcher(backend=backend, max_concurrent_streams=2, min_free_mem_gib=0.0)
    try:
        with pytest.raises(RuntimeError, match="Injected prefill failure"):
            list(disp.stream_chat("[TAG=BOOM] [LEN=16] boom", max_tokens=4))

        # Dispatcher remains completely healthy and uses B=1 fast path on next single client!
        chunks = list(disp.stream_chat("[TAG=SOLO] [LEN=16] solo", max_tokens=6))
        assert "".join(c.get("content", "") for c in chunks) == "SOLO:0 SOLO:1 SOLO:2 SOLO:3 SOLO:4 SOLO:5 "
        st = disp.stats()
        assert st["decode_b1_steps_total"] == 5
        assert st["leaked_slots"] == 0
        assert st["admission"]["in_flight"] == 0
    finally:
        disp.close()


def test_pluggable_callback_rolling_backend_hook() -> None:
    """Verify `CallbackRollingSlotBackend` lets any step/run_decode_rolling hook plug into dispatcher."""
    slot_state: dict[int, int] = {}
    step_events: list[dict[str, Any]] = []

    cb_backend = CallbackRollingSlotBackend(
        prepare_fn=lambda msgs, max_tokens, temperature, top_p, seed, kwargs: PreparedStreamRequest(
            prompt_ids=[1, 2, 3],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            prompt_tokens=3,
        ),
        prefill_fn=lambda pairs: {
            sid: (
                slot_state.__setitem__(sid, 1)
                or SlotStepOutput(delta_text="A", token_ids=(10,), done=(req.max_tokens <= 1), finish_reason=("length" if req.max_tokens <= 1 else None), prompt_tokens=3, completion_tokens=1)
            )
            for sid, req in pairs
        },
        decode_step_fn=lambda sids: {
            sid: (
                slot_state.__setitem__(sid, slot_state[sid] + 1)
                or SlotStepOutput(delta_text="B", token_ids=(11,), done=(slot_state[sid] >= 3), finish_reason=("length" if slot_state[sid] >= 3 else None), prompt_tokens=3, completion_tokens=slot_state[sid])
            )
            for sid in sids
        },
        release_fn=lambda sid: slot_state.pop(sid, None),
    )

    disp = ContinuousStreamingDispatcher(
        backend=cb_backend,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        on_step=step_events.append,
    )
    try:
        out = "".join(c.get("content", "") for c in disp.stream_chat("hi", max_tokens=3))
        assert out == "ABB"
        assert len(slot_state) == 0
        assert any(ev["kind"] == "prefill" for ev in step_events)
        assert any(ev["kind"] == "decode" for ev in step_events)
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 6. Part B — IdleEvictionManager thundering-herd, eviction race & 5-cycle leak proof
# ---------------------------------------------------------------------------

def test_prompt_length_shortest_first_grouping_and_gemma4_backend_contract() -> None:
    """Zero-cost CPU dry check of `_group_pending_by_prompt_length` and `Gemma4RollingSlotBackend` API."""
    import mlx.core as mx
    import numpy as np
    from fast_shared.rolling_server import Gemma4RollingSlotBackend, _group_pending_by_prompt_length, _StreamRequest

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        ctrl = SaltAdmissionController(max_concurrent_streams=8, min_free_mem_gib=0.0)
        lens = [2048, 540, 1536, 512]
        reqs = []
        for i, plen in enumerate(lens):
            reqs.append(
                _StreamRequest(
                    request_seq=i + 1,
                    request_id=f"r-{i}",
                    prepared=PreparedStreamRequest(
                        prompt_ids=[1] * plen,
                        max_tokens=16,
                        temperature=0.0,
                        top_p=1.0,
                        seed=42,
                        prompt_tokens=plen,
                    ),
                    ticket=ctrl.try_admit(),
                )
            )
        chosen, rest = _group_pending_by_prompt_length(reqs, max_group_size=4, max_len_delta=48)
        assert [len(r.prepared.prompt_ids) for r in chosen] == [512, 540]
        assert sorted(len(r.prepared.prompt_ids) for r in rest) == [1536, 2048]
        for r in reqs:
            r.ticket.release()

        # Fake Gemma4Model matching exact FastGemma4Model slot API signatures (pure CPU, tiny arrays)
        class _FakeGemma4Tokenizer:
            bos_token_id = 2
            stop_token_ids = frozenset({1, 106})

            def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
                vocab = {10: "Hello", 11: " world", 12: "!", 20: "Foo", 21: " bar"}
                return "".join(vocab.get(int(t), f"<{t}>") for t in ids)

        class _FakeGemma4Model:
            window_size = 512
            new_to_old = np.arange(64, dtype=np.int32)
            old_to_new = np.arange(64, dtype=np.int32)

            def __init__(self) -> None:
                self.slot_caches_created: list[int] = []
                self.slot_step_counts: dict[int, int] = {}
                self.slot_tag: dict[int, int] = {}

            def prefill_prefix(self, sys_ids: Sequence[int]) -> dict[str, Any]:
                return {"l_sys": 0, "k_sys": [], "v_sys": []}

            def make_slot_cache(
                self,
                prefix_kv: dict[str, Any],
                batch_size: int,
                doc_cap_full: int = 1440,
                swa_ring_cap: int = 512,
                kv_i8: bool | None = None,
            ) -> dict[str, Any]:
                self.slot_caches_created.append(doc_cap_full)
                return {
                    "batch_size": batch_size,
                    "l_sys": 0,
                    "doc_cap_full": doc_cap_full,
                    "swa_cap": swa_ring_cap,
                    "layers": [
                        {
                            "k": mx.zeros((batch_size, doc_cap_full, 1, 4), dtype=mx.float16),
                            "v": mx.zeros((batch_size, doc_cap_full, 1, 4), dtype=mx.float16),
                            "cap": doc_cap_full,
                            "ring": False,
                            "v_only": False,
                        }
                    ],
                }

            def prefill_slots_lazy_lg(
                self,
                suf_ids_list: list[list[int]],
                slot_indices: list[int],
                cache: dict[str, Any],
                *,
                group_size: int = 16,
                return_logits: bool = False,
                async_eval: bool = False,
            ) -> tuple[mx.array, mx.array, list[int]]:
                k = len(slot_indices)
                picks = []
                next_offs = []
                for r, sid in enumerate(slot_indices):
                    first_tok = suf_ids_list[r][0]
                    base = 10 if first_tok == 5 else 20
                    self.slot_tag[sid] = base
                    self.slot_step_counts[sid] = 1
                    picks.append(base)
                    next_offs.append(len(suf_ids_list[r]))
                return mx.zeros((k, 1, 8), dtype=mx.float16), mx.array(picks, dtype=mx.int32), next_offs

            def forward_decode_step_slot(
                self,
                toks: mx.array,
                cache: dict[str, Any],
                off_b: mx.array,
                slot_idx: mx.array,
                *,
                n_keep: int,
                return_logits: bool = False,
            ) -> tuple[mx.array, mx.array]:
                sids = [int(s) for s in slot_idx.tolist()]
                picks = []
                for sid in sids[:n_keep]:
                    st = self.slot_step_counts[sid]
                    self.slot_step_counts[sid] = st + 1
                    base = self.slot_tag[sid]
                    if base == 10:
                        picks.append(11 if st == 1 else (12 if st == 2 else 1))
                    else:
                        picks.append(21 if st == 1 else 1)
                return mx.zeros((n_keep, 1, 8), dtype=mx.float16), mx.array(picks, dtype=mx.int32)

        class _FakeGemma4Engine:
            model_name = "google/gemma-4-E2B-it"
            ane_available = False
            default_mode = "gpu"

            def __init__(self) -> None:
                self.model = _FakeGemma4Model()
                self.tokenizer = _FakeGemma4Tokenizer()

            def resolve_call_kv_i8(self, *, has_schema: bool = False) -> bool:
                return False

            def encode_prompts(self, prompts: Sequence[Any], **kwargs: Any) -> list[list[int]]:
                out = []
                for p in prompts:
                    s = str(p)
                    out.append([5, 6, 7] if "alpha" in s else [9, 8, 7, 6])
                return out

        fake_eng = _FakeGemma4Engine()
        disp = ContinuousStreamingDispatcher(
            fake_eng,
            max_concurrent_streams=4,
            min_free_mem_gib=0.0,
            doc_cap_full=256,
        )
        try:
            assert isinstance(disp.backend, Gemma4RollingSlotBackend)
            res_a = "".join(c.get("content", "") for c in disp.stream_chat("alpha", max_tokens=8))
            res_b = "".join(c.get("content", "") for c in disp.stream_chat("beta", max_tokens=8))
            assert res_a == "Hello world!"
            assert res_b == "Foo bar"
            # Verify dynamic cache growth works when a prompt + max_tokens exceeds initial doc_cap_full=256
            res_grow = "".join(c.get("content", "") for c in disp.stream_chat("alpha", max_tokens=300))
            assert res_grow == "Hello world!"
            assert len(fake_eng.model.slot_caches_created) == 2
            assert fake_eng.model.slot_caches_created[1] >= 512
        finally:
            disp.close()
    finally:
        mx.set_default_device(prev_dev)




def test_rolling_handler_native_anthropic_messages_and_salt_429() -> None:
    """Verify make_rolling_chat_handler natively exposes Anthropic /v1/messages + SALT 429 Retry-After."""
    gate = threading.Event()
    started = threading.Event()

    def _barrier_hook(active_sids: list[int]) -> None:
        if active_sids:
            started.set()
            gate.wait(timeout=5.0)

    eng = MockNonStreamingEngine()
    backend = MockRollingSlotBackend(
        prefill_delay_sec=0.005,
        decode_delay_sec=0.005,
        step_barrier_hook=_barrier_hook,
    )
    adapter = RollingOpenAIChatAdapter(
        eng,
        model_name="test-rolling-anth",
        backend=backend,
        max_concurrent_streams=1,
        min_free_mem_gib=0.0,
        retry_after_sec=2,
        free_mem_reader=lambda: 16.0,
    )
    with RollingChatHTTPServer(adapter, host="127.0.0.1", port=0) as srv:
        body = json.dumps({
            "model": "test-rolling-anth",
            "max_tokens": 4,
            "stream": True,
            "messages": [{"role": "user", "content": "[TAG=ANTH] [LEN=16] hi"}],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}

        first_result: dict[str, Any] = {}

        def _client1() -> None:
            conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5.0)
            try:
                conn.request("POST", "/v1/messages", body=body, headers=headers)
                resp = conn.getresponse()
                first_result["status"] = resp.status
                first_result["body"] = resp.read().decode("utf-8")
            finally:
                conn.close()

        t1 = threading.Thread(target=_client1, daemon=True)
        t1.start()
        assert started.wait(timeout=5.0)

        # Second concurrent Anthropic request must be shed with HTTP 429 + Retry-After
        conn2 = http.client.HTTPConnection(srv.host, srv.port, timeout=3.0)
        try:
            conn2.request("POST", "/v1/messages", body=body, headers=headers)
            resp2 = conn2.getresponse()
            err_raw = resp2.read().decode("utf-8")
            assert resp2.status == 429
            assert int(resp2.getheader("Retry-After", "0")) >= 1
            err_body = json.loads(err_raw)
            assert err_body["type"] == "error"
            assert err_body["error"]["type"] == "overloaded_error"
        finally:
            conn2.close()

        gate.set()
        t1.join(timeout=5.0)
        assert first_result.get("status") == 200
        assert "event: message_start" in first_result["body"]
        assert "event: message_stop" in first_result["body"]


def test_rolling_handler_opt_in_lifecycle_routes_and_zero_overhead_normal_engine() -> None:
    """Normal engines get 404 on /v1/lifecycle; lifecycle-capable engines expose /v1/lifecycle + /evict."""
    # 1. Normal engine without lifecycle methods -> 404 on /v1/lifecycle, no `lifecycle` in /health
    normal_eng = MockNonStreamingEngine()
    normal_adapter = RollingOpenAIChatAdapter(
        normal_eng,
        backend=MockRollingSlotBackend(prefill_delay_sec=0.001, decode_delay_sec=0.001),
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
    )
    with RollingChatHTTPServer(normal_adapter, host="127.0.0.1", port=0) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5.0)
        try:
            conn.request("GET", "/v1/lifecycle")
            resp_lc = conn.getresponse()
            _ = resp_lc.read()
            assert resp_lc.status == 404

            conn.request("GET", "/health")
            resp_h = conn.getresponse()
            health_normal = json.loads(resp_h.read().decode("utf-8"))
            assert resp_h.status == 200
            assert "lifecycle" not in health_normal
        finally:
            conn.close()

    # 2. Lifecycle-capable proxy engine -> exposes GET /v1/lifecycle, POST /v1/lifecycle/evict, and SALT 429
    class _FakeLifecycleEngine(MockNonStreamingEngine):
        def __init__(self) -> None:
            super().__init__(model_name="lifecycle-proxy")
            self._loaded = True
            self.evict_calls = 0

        def status(self) -> dict[str, Any]:
            return {"state": "READY" if self._loaded else "UNLOADED", "loaded": self._loaded}

        def evict_now(self) -> bool:
            self.evict_calls += 1
            was = self._loaded
            self._loaded = False
            return was

        def generate_chat_stream(self, messages: Any, **kwargs: Any):
            self._loaded = True
            yield {"content": "hello ", "prompt_tokens": 2, "completion_tokens": 1}
            yield {"content": "lifecycle", "prompt_tokens": 2, "completion_tokens": 2, "finish_reason": "stop"}

    lc_eng = _FakeLifecycleEngine()
    lc_adapter = RollingOpenAIChatAdapter(
        lc_eng,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        retry_after_sec=2,
        free_mem_reader=lambda: 16.0,
    )
    with RollingChatHTTPServer(lc_adapter, host="127.0.0.1", port=0) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5.0)
        try:
            conn.request("GET", "/v1/lifecycle")
            r1 = conn.getresponse()
            body1 = json.loads(r1.read().decode("utf-8"))
            assert r1.status == 200
            assert body1["lifecycle"]["loaded"] is True

            conn.request("POST", "/v1/lifecycle/evict", body=b"{}", headers={"Content-Type": "application/json"})
            r2 = conn.getresponse()
            body2 = json.loads(r2.read().decode("utf-8"))
            assert r2.status == 200
            assert body2["evicted"] is True
            assert body2["lifecycle"]["loaded"] is False
            assert lc_eng.evict_calls == 1

            st_sse, _hdrs, evs, _ttft, _wall = _read_sse_response(
                srv.host,
                srv.port,
                {
                    "model": "lifecycle-proxy",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert st_sse == 200
            txt = "".join(e["choices"][0].get("delta", {}).get("content", "") for e in evs if e.get("choices"))
            assert txt == "hello lifecycle"
        finally:
            conn.close()

