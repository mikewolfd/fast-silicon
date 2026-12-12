"""CPU-testable fixed-load probe for a rolling dispatcher's stream_chat method.

Times are monotonic nanosecond offsets from one origin. Each client starts the
next request at its scheduled offset or as soon as it is free. All waiting,
including admission retries, counts toward end-to-end latency. The dispatcher
does not expose its internal queue times. Deadlines are checked between blocking
calls, so a live probe still needs a killable worker with a wall-time limit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import time
from typing import Any


@dataclass(frozen=True)
class Arrival:
    request_id: str
    offset_ns: int
    prompt: str
    max_tokens: int


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def run_arrivals(
    stream_chat: Callable[..., Iterator[dict[str, Any]]],
    schedule: Sequence[Arrival],
    *,
    clients: int,
    timeout_ns: int,
    max_first_token_ns: int,
    max_p95_ns: int,
    max_retries: int = 0,
    expected_load_hash: str | None = None,
) -> dict[str, Any]:
    """Report service at one offered load. Compare only matching load hashes.

    The first-token bound applies to every request. Completion uses nearest-rank
    p95 over the entire schedule. An incomplete run has no valid percentile.
    """
    requests = tuple(schedule)
    if not requests or len({r.request_id for r in requests}) != len(requests):
        raise ValueError("expected a nonempty schedule with unique request IDs")
    previous = 0
    for r in requests:
        if (
            not isinstance(r.request_id, str)
            or not r.request_id.strip()
            or not isinstance(r.prompt, str)
            or not _integer(r.offset_ns)
            or r.offset_ns < previous
            or not _integer(r.max_tokens)
            or r.max_tokens < 1
        ):
            raise ValueError("invalid request or unordered arrival offset")
        previous = r.offset_ns
    for bound in (clients, timeout_ns, max_first_token_ns, max_p95_ns):
        if not _integer(bound) or bound < 1:
            raise ValueError("expected positive integer limits")
    if not _integer(max_retries) or max_retries < 0:
        raise ValueError("expected a nonnegative retry count")
    load = {
        "version": 1,
        "clients": clients,
        "timeout_ns": timeout_ns,
        "max_retries": max_retries,
        "schedule": [asdict(r) for r in requests],
    }
    encoded = json.dumps(load, sort_keys=True, separators=(",", ":")).encode()
    load_hash = hashlib.sha256(encoded).hexdigest()
    if expected_load_hash is not None and expected_load_hash != load_hash:
        raise ValueError("offered load differs from expected load hash")

    def now() -> int:
        return time.monotonic_ns() - origin

    def measure(r: Arrival) -> dict[str, Any]:
        deadline = r.offset_ns + timeout_ns
        row: dict[str, Any] = {
            "request_id": r.request_id,
            "arrival_ns": r.offset_ns,
            "client_queue_ns": None,
            "backend_queue_ns": None,
            "admitted_ns": None,
            "first_token_ns": None,
            "completion_ns": None,
            "timed_out": False,
            "retries": 0,
            "refusals": [],
            "status": "unfinished",
        }
        delay = r.offset_ns - now()
        if delay > 0:
            time.sleep(delay / 1e9)
        row["client_queue_ns"] = now() - r.offset_ns
        try:
            while True:
                if now() >= deadline:
                    raise TimeoutError
                try:
                    if row["refusals"]:
                        row["retries"] += 1
                    chunks = stream_chat(r.prompt, max_tokens=r.max_tokens)
                    row["admitted_ns"] = now()
                    break
                except Exception as exc:
                    if getattr(exc, "status_code", None) != 429:
                        raise
                    reason = getattr(exc, "reason", "unknown")
                    row["refusals"].append(reason)
                    if (
                        reason != "max_concurrent_streams_reached"
                        or row["retries"] >= max_retries
                    ):
                        row["status"] = "refused"
                        return row
                    retry_after = exc.retry_after_sec
                    if now() + retry_after * 1_000_000_000 >= deadline:
                        row["status"] = "retry_after_deadline"
                        return row
                    time.sleep(retry_after)

            try:
                for chunk in chunks:
                    stamp = now()
                    if stamp > deadline:
                        raise TimeoutError
                    if chunk.get("error") or row["completion_ns"] is not None:
                        row["status"] = "stream_error"
                        return row
                    if row["first_token_ns"] is None and any(
                        isinstance(chunk.get(k), str) and chunk[k]
                        for k in ("content", "reasoning")
                    ):
                        row["first_token_ns"] = stamp
                    if chunk.get("finish_reason") is not None:
                        row["finish_reason"] = chunk["finish_reason"]
                        row["completion_ns"] = stamp
                        if row["finish_reason"] not in ("stop", "length"):
                            row["status"] = "stream_error"
                        elif row["first_token_ns"] is None:
                            row["status"] = "empty"
                        elif row["first_token_ns"] <= r.offset_ns:
                            row["status"] = "invalid_time"
                        else:
                            row["status"] = "complete"
                        # Exhaust the dispatcher so it can acknowledge completion.
                        # A late error or timeout still invalidates this request.
                if now() > deadline:
                    raise TimeoutError
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
        except TimeoutError:
            row.update(status="timeout", timed_out=True)
        except Exception as exc:
            row.update(status="error", error_type=type(exc).__name__)
        return row

    with ThreadPoolExecutor(max_workers=clients) as pool:
        origin = time.monotonic_ns()
        rows = list(pool.map(measure, requests))
    p95 = None
    failures = [r["request_id"] for r in rows if r["status"] != "complete"]
    slow_first = [
        r["request_id"]
        for r in rows
        if r["first_token_ns"] is not None
        and r["first_token_ns"] - r["arrival_ns"] > max_first_token_ns
    ]
    if not failures:
        latencies = sorted(r["completion_ns"] - r["arrival_ns"] for r in rows)
        p95 = latencies[(95 * len(rows) - 1) // 100]
    return {
        "load_hash": load_hash,
        "requests": rows,
        "p95_ns": p95,
        "max_p95_ns": max_p95_ns,
        "max_first_token_ns": max_first_token_ns,
        "failed_requests": failures,
        "slow_first_tokens": slow_first,
        "service_passed": p95 is not None and p95 <= max_p95_ns and not slow_first,
    }
