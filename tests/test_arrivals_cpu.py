"""Synthetic monotonic times and rolling dispatcher chunks. No hardware required."""

from dataclasses import replace
from pathlib import Path
import sys
import threading

import pytest

_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from bench_lib import arrivals  # noqa: E402
from bench_lib.arrivals import Arrival, run_arrivals  # noqa: E402


class Stub:
    ns = 100
    closed = 0

    def monotonic_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)

    def stream_chat(self, prompt, *, max_tokens):
        assert max_tokens == 4
        try:
            self.ns += 1
            yield {"content": "", "token_ids": [100]}
            self.ns += 1
            yield {"reasoning": "!"}
            self.ns += int(prompt) - 2
            yield {"content": "hello", "finish_reason": "stop"}
        finally:
            self.closed += 1


@pytest.fixture
def stub(monkeypatch):
    engine = Stub()
    monkeypatch.setattr(arrivals, "time", engine)
    return engine


def probe(stream_chat, requests, **kwargs):
    limits = dict(clients=1, timeout_ns=100, max_first_token_ns=10, max_p95_ns=20)
    return run_arrivals(stream_chat, requests, **(limits | kwargs))


def test_arrivals_count_queue_from_fixed_offsets_and_ignore_empty_chunks(stub):
    schedule = [Arrival("a", 10, "10", 4), Arrival("b", 12, "4", 4)]
    report = probe(stub.stream_chat, schedule)
    assert report["service_passed"]
    assert report["p95_ns"] == 12
    a, b = report["requests"]
    assert (a["arrival_ns"], a["first_token_ns"], a["completion_ns"]) == (10, 12, 20)
    assert (b["client_queue_ns"], b["admitted_ns"], b["first_token_ns"]) == (8, 20, 22)
    assert b["backend_queue_ns"] is None
    assert stub.closed == 2
    slower = probe(
        stub.stream_chat,
        schedule,
        max_first_token_ns=9,
        expected_load_hash=report["load_hash"],
    )
    assert slower["slow_first_tokens"] == ["b"]
    assert not slower["service_passed"]


def test_simultaneous_arrivals_can_overlap():
    barrier = threading.Barrier(2, timeout=2)

    def stream(prompt, **kwargs):
        barrier.wait()
        yield {"content": prompt, "finish_reason": "length"}

    schedule = [Arrival(key, 0, "hi", 4) for key in ("a", "b")]
    report = probe(
        stream,
        schedule,
        clients=2,
        timeout_ns=5_000_000_000,
        max_first_token_ns=5_000_000_000,
        max_p95_ns=5_000_000_000,
    )
    assert report["service_passed"]


def test_nearest_rank_completion_and_slow_tail(stub):
    schedule = [Arrival(str(i), i * 100, str(i + 2), 4) for i in range(20)]
    report = probe(stub.stream_chat, schedule)
    assert report["p95_ns"] == 20 and report["service_passed"]
    schedule[-2] = replace(schedule[-2], prompt="90")
    report = probe(stub.stream_chat, schedule)
    assert report["p95_ns"] == 21 and not report["service_passed"]


@pytest.mark.parametrize(
    "fault", ["unfinished", "timeout", "empty", "error", "stream_error"]
)
def test_one_bad_request_invalidates_whole_percentile(stub, fault):
    def stream(prompt, **kwargs):
        if prompt != "bad":
            yield from stub.stream_chat(prompt, **kwargs)
            return
        stub.ns += 1
        if fault == "empty":
            yield {"finish_reason": "stop"}
            return
        yield {"content": "partial"}
        if fault == "timeout":
            stub.ns += 101
            yield {"finish_reason": "stop"}
        elif fault == "error":
            raise RuntimeError("engine failed")
        elif fault == "stream_error":
            yield {"finish_reason": "error"}

    schedule = [Arrival(str(i), i * 200, "5", 4) for i in range(19)]
    report = probe(stream, schedule + [Arrival("last", 3800, "bad", 4)])
    assert not report["service_passed"] and report["p95_ns"] is None
    assert report["failed_requests"] == ["last"]
    row = report["requests"][-1]
    assert row["status"] == fault and row["timed_out"] == (fault == "timeout")


def test_capacity_retry_includes_backoff_and_guard_refusal_is_final(stub):
    class Rejected(RuntimeError):
        status_code = 429
        retry_after_sec = 1
        reason = "max_concurrent_streams_reached"

    attempts = []

    def stream(prompt, **kwargs):
        attempts.append(prompt)
        if len(attempts) == 1:
            raise Rejected
        return stub.stream_chat(prompt, **kwargs)

    schedule = [Arrival("a", 0, "4", 4)]
    report = probe(stream, schedule, max_retries=1, timeout_ns=2_000_000_000)
    (row,) = report["requests"]
    assert row["refusals"] == [Rejected.reason] and row["retries"] == 1
    assert report["p95_ns"] == 1_000_000_004 and not report["service_passed"]
    attempts.clear()
    report = probe(stream, schedule, max_retries=1)
    (row,) = report["requests"]
    assert row["status"] == "retry_after_deadline" and not row["timed_out"]
    assert row["retries"] == 0 and attempts == ["4"]
    attempts.clear()
    Rejected.reason = "device_memory_guard"
    report = probe(stream, schedule, max_retries=1, timeout_ns=2_000_000_000)
    (row,) = report["requests"]
    assert row["status"] == "refused" and row["refusals"] == [Rejected.reason]
    assert not report["service_passed"] and attempts == ["4"]


def test_reject_load_drift_before_dispatch(stub):
    req = Arrival("r", 0, "4", 4)
    digest = probe(stub.stream_chat, [req])["load_hash"]
    for change in (
        dict(offset_ns=1),
        dict(prompt="5"),
        dict(max_tokens=8),
        dict(request_id="s"),
    ):
        with pytest.raises(ValueError, match="offered load"):
            probe(stub.stream_chat, [replace(req, **change)], expected_load_hash=digest)
    with pytest.raises(ValueError, match="offered load"):
        probe(stub.stream_chat, [req], clients=2, expected_load_hash=digest)
    for schedule in ([], [req, req], [replace(req, offset_ns=-1)]):
        with pytest.raises(ValueError):
            probe(stub.stream_chat, schedule)
    assert stub.closed == 1

@pytest.mark.parametrize("late", ["complete", "error", "timeout"])
def test_terminal_chunk_requires_clean_end(stub, late):
    drained = []

    def stream(*args, **kwargs):
        yield from stub.stream_chat(*args, **kwargs)
        drained.append(True)
        stub.ns += 101 if late == "timeout" else 1
        if late == "error":
            raise RuntimeError("backend failed after last token")

    result = probe(stream, [Arrival("a", 0, "5", 4)])
    assert drained == [True]
    assert result["requests"][0]["completion_ns"] == 5
    assert result["requests"][0]["status"] == late
    assert result["service_passed"] is (late == "complete")
