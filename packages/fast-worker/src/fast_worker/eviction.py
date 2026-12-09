"""Optional HTTP eviction hook for ``idle_evict``-compatible inference servers.

Coordinates with local or LAN inference servers exposing
``GET /v1/lifecycle`` and ``POST /v1/lifecycle/evict`` using pure-stdlib
``urllib.request`` with strict connect/read timeouts and bounded busy retries.

Critical P1-5 contract:
``POST /v1/lifecycle/evict`` returns ``200 OK`` with ``{"evicted": false, ...}``
BOTH when the server is already ``UNLOADED`` AND when it is busy serving active
requests (``active_requests > 0``). Success MUST therefore be verified via
``payload["lifecycle"]["state"] == "UNLOADED"`` rather than ``payload["evicted"]``.

Pure Python 3.12+ standard library only (zero third-party or ``fast_shared``
dependencies).
"""

from __future__ import annotations

import dataclasses
import errno
import http.client
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# ---------------------------------------------------------------------------
# Self-Contained Result Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvictionResult:
    """Outcome of an inference server eviction attempt."""

    url: str
    ok: bool
    state: str
    evicted: bool
    active_requests: int
    attempts: int
    elapsed_ms: float
    reason: str
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvictionResult:
        detail_raw = data.get("detail")
        return cls(
            url=str(data.get("url", "")),
            ok=bool(data.get("ok", False)),
            state=str(data.get("state", "UNKNOWN")),
            evicted=bool(data.get("evicted", False)),
            active_requests=int(data.get("active_requests", 0)),
            attempts=int(data.get("attempts", 0)),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            reason=str(data.get("reason", "")),
            detail=None if detail_raw is None else str(detail_raw),
        )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ServerEvictionHook(Protocol):
    """Protocol for evicting resident inference servers prior to exclusive GPU jobs."""

    def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult: ...


# ---------------------------------------------------------------------------
# HTTP Implementation
# ---------------------------------------------------------------------------


def _normalize_base_url(url: str) -> str:
    raw_in = url or ""
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw_in):
        raise ValueError(f"Unsupported eviction server URL (control characters): {url!r}")
    raw = raw_in.strip().rstrip("/")
    if not raw or any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in raw):
        raise ValueError(f"Unsupported eviction server URL (invalid characters): {url!r}")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Unsupported eviction server URL (must be http/https): {url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"Unsupported eviction server URL (query/fragment disallowed): {url!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Unsupported eviction server URL (invalid port): {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Unsupported eviction server URL (port out of range): {url!r}")
    return raw


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _extract_lifecycle_fields(payload: dict[str, Any]) -> tuple[str | None, int, bool]:
    """Extract ``(state_upper_or_None, active_requests, evicted_flag)`` from JSON payload."""
    evicted = bool(payload.get("evicted", False))
    lc = payload.get("lifecycle")
    source = lc if isinstance(lc, dict) else payload
    raw_state = source.get("state")
    state = None if raw_state is None else (str(raw_state).strip().upper() or None)
    raw_active = source.get("active_requests", 0)
    try:
        active_requests = max(0, int(raw_active))
    except (TypeError, ValueError):
        active_requests = 0
    return state, active_requests, evicted


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if isinstance(reason, OSError) and reason.errno in (errno.ETIMEDOUT,):
            return True
    return False


def _is_connection_refused(exc: BaseException) -> bool:
    if isinstance(exc, ConnectionRefusedError):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError):
            return True
        if isinstance(reason, OSError) and reason.errno == errno.ECONNREFUSED:
            return True
    if isinstance(exc, OSError) and exc.errno == errno.ECONNREFUSED:
        return True
    return False


class IdleEvictHttpHook:
    """Stdlib HTTP hook for ``GET /v1/lifecycle`` & ``POST /v1/lifecycle/evict``.

    Verifies ``lifecycle.state == "UNLOADED"`` (never trusting ``evicted: true``
    alone) and retries with short bounded backoff while ``active_requests > 0``.
    """

    def __init__(
        self,
        *,
        http_timeout_sec: float = 2.0,
        poll_interval_sec: float = 0.2,
        max_backoff_sec: float = 1.0,
        ignore_unreachable: bool = True,
        auth_token: str | None = None,
    ) -> None:
        self._http_timeout_sec = max(0.1, float(http_timeout_sec))
        self._poll_interval_sec = max(0.01, float(poll_interval_sec))
        self._max_backoff_sec = max(self._poll_interval_sec, float(max_backoff_sec))
        self._ignore_unreachable = bool(ignore_unreachable)
        self._auth_token = auth_token
        self._no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._default_opener = urllib.request.build_opener()

    def _headers(self, *, has_body: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "fast-worker-eviction/1.0",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        return headers

    def _request_json(
        self,
        method: str,
        full_url: str,
        *,
        timeout_sec: float,
        body: bytes | None = None,
    ) -> dict[str, Any]:
        req = urllib.request.Request(
            full_url,
            data=body,
            headers=self._headers(has_body=body is not None),
            method=method,
        )
        opener = self._no_proxy_opener if _is_loopback_url(full_url) else self._default_opener
        with opener.open(req, timeout=max(0.05, float(timeout_sec))) as resp:
            raw = resp.read(1 << 20)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from {full_url}, got {type(parsed).__name__}")
        return parsed

    def get_lifecycle(
        self,
        url: str,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any] | None:
        """Query ``GET <url>/v1/lifecycle`` and return parsed JSON dict, or ``None`` if unreachable."""
        base = _normalize_base_url(url)
        eff_timeout = self._http_timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            return self._request_json("GET", f"{base}/v1/lifecycle", timeout_sec=eff_timeout)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            TimeoutError,
            ValueError,
            json.JSONDecodeError,
        ):
            return None

    def evict(
        self,
        url: str,
        *,
        timeout_sec: float = 10.0,
        ignore_unreachable: bool | None = None,
    ) -> EvictionResult:
        """Evict model weights at ``url`` until ``lifecycle.state == "UNLOADED"`` or timeout.

        Never raises on connection refused, HTTP errors, or invalid JSON; always
        returns a structured ``EvictionResult``.
        """
        t0 = time.monotonic()
        ignore_unreach = (
            self._ignore_unreachable if ignore_unreachable is None else bool(ignore_unreachable)
        )
        try:
            base = _normalize_base_url(url)
        except ValueError as exc:
            return EvictionResult(
                url=str(url),
                ok=False,
                state="UNKNOWN",
                evicted=False,
                active_requests=0,
                attempts=0,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                reason="invalid_url",
                detail=str(exc),
            )

        evict_url = f"{base}/v1/lifecycle/evict"
        lifecycle_url = f"{base}/v1/lifecycle"
        deadline = t0 + max(0.05, float(timeout_sec))
        backoff = self._poll_interval_sec
        attempts = 0
        saw_evicted = False
        last_state = "UNKNOWN"
        last_active = 0
        last_detail: str | None = None

        while True:
            attempts += 1
            remaining = deadline - time.monotonic()
            req_timeout = min(self._http_timeout_sec, max(0.05, remaining))
            try:
                payload = self._request_json(
                    "POST",
                    evict_url,
                    timeout_sec=req_timeout,
                    body=b"{}",
                )
            except urllib.error.HTTPError as exc:
                code = exc.code
                last_detail = f"HTTP {code}: {exc.reason}"
                try:
                    exc.close()
                except Exception:
                    pass
                if code == 503 and time.monotonic() < deadline:
                    sleep_for = min(backoff, max(0.0, deadline - time.monotonic()))
                    if sleep_for > 0.0:
                        time.sleep(sleep_for)
                    backoff = min(self._max_backoff_sec, backoff * 1.5)
                    continue
                return EvictionResult(
                    url=base,
                    ok=False,
                    state=last_state,
                    evicted=saw_evicted,
                    active_requests=last_active,
                    attempts=attempts,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    reason="http_error",
                    detail=last_detail,
                )
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_detail = str(exc)
                if _is_timeout_error(exc):
                    if time.monotonic() < deadline:
                        sleep_for = min(backoff, max(0.0, deadline - time.monotonic()))
                        if sleep_for > 0.0:
                            time.sleep(sleep_for)
                        backoff = min(self._max_backoff_sec, backoff * 1.5)
                        continue
                    return EvictionResult(
                        url=base,
                        ok=False,
                        state="UNREACHABLE",
                        evicted=saw_evicted,
                        active_requests=last_active,
                        attempts=attempts,
                        elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                        reason="timeout",
                        detail=last_detail,
                    )
                # Only explicit ECONNREFUSED means the server is not running; TLS, DNS,
                # proxy, or connection-reset errors must fail closed as server_unreachable.
                if _is_connection_refused(exc) and ignore_unreach:
                    return EvictionResult(
                        url=base,
                        ok=True,
                        state="UNREACHABLE",
                        evicted=False,
                        active_requests=0,
                        attempts=attempts,
                        elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                        reason="server_not_running",
                        detail=last_detail,
                    )
                return EvictionResult(
                    url=base,
                    ok=False,
                    state="UNREACHABLE",
                    evicted=False,
                    active_requests=0,
                    attempts=attempts,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    reason="server_unreachable",
                    detail=last_detail,
                )
            except (http.client.HTTPException, ValueError, json.JSONDecodeError) as exc:
                return EvictionResult(
                    url=base,
                    ok=False,
                    state="UNKNOWN",
                    evicted=saw_evicted,
                    active_requests=last_active,
                    attempts=attempts,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    reason="invalid_response",
                    detail=str(exc),
                )

            state, active_reqs, evicted_flag = _extract_lifecycle_fields(payload)
            if evicted_flag:
                saw_evicted = True

            # If POST /v1/lifecycle/evict omitted lifecycle.state, verify via GET /v1/lifecycle
            if state is None:
                try:
                    lc_rem = max(0.05, deadline - time.monotonic())
                    lc_payload = self._request_json(
                        "GET",
                        lifecycle_url,
                        timeout_sec=min(self._http_timeout_sec, lc_rem),
                    )
                    state, active_reqs, _ = _extract_lifecycle_fields(lc_payload)
                except urllib.error.HTTPError as exc:
                    last_detail = f"HTTP {exc.code}: {exc.reason}"
                    try:
                        exc.close()
                    except Exception:
                        pass
                except Exception as exc:
                    last_detail = str(exc)

            last_state = state or "UNKNOWN"
            last_active = active_reqs

            if last_state == "UNLOADED":
                return EvictionResult(
                    url=base,
                    ok=True,
                    state="UNLOADED",
                    evicted=saw_evicted,
                    active_requests=last_active,
                    attempts=attempts,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    reason="unloaded" if saw_evicted else "already_unloaded",
                    detail=None,
                )

            now = time.monotonic()
            if now >= deadline:
                reason = "server_busy" if last_active > 0 else "eviction_incomplete"
                return EvictionResult(
                    url=base,
                    ok=False,
                    state=last_state,
                    evicted=saw_evicted,
                    active_requests=last_active,
                    attempts=attempts,
                    elapsed_ms=round((now - t0) * 1000.0, 2),
                    reason=reason,
                    detail=f"state={last_state}, active_requests={last_active}",
                )

            sleep_for = min(backoff, max(0.0, deadline - now))
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            backoff = min(self._max_backoff_sec, backoff * 1.5)

    def evict_all(
        self,
        urls: Sequence[str],
        *,
        timeout_sec: float = 10.0,
        ignore_unreachable: bool | None = None,
    ) -> list[EvictionResult]:
        """Evict each configured server URL sequentially and return all results."""
        return [
            self.evict(url, timeout_sec=timeout_sec, ignore_unreachable=ignore_unreachable)
            for url in urls
        ]
