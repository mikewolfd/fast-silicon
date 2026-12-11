"""HTTP coordinator client and race-safe local auto-start for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import fcntl
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
from urllib.parse import urlencode, urlsplit
import urllib.request

from .models import (
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    OwnerConfig,
    QueueConfig,
)
from .protocol import (
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_OCTET_STREAM,
    DEFAULT_COORDINATOR_HOST,
    DEFAULT_COORDINATOR_PORT,
    DEFAULT_LEASE_TTL_SEC,
    HEADER_AUTHORIZATION,
    MAX_LOG_READ_LIMIT,
    ROUTE_BUNDLES,
    ROUTE_GC,
    ROUTE_HEALTH,
    ROUTE_JOBS,
    ROUTE_JOBS_CLAIM,
    ROUTE_NODES,
    ROUTE_NODES_REGISTER,
    ROUTE_OWNERS,
    ROUTE_QUEUES,
    ROUTE_RESTART,
    ROUTE_STATUS,
    AuthError,
    ClaimResult,
    ClusterStatus,
    FastWorkerError,
    GcRequest,
    GcResult,
    JobHeartbeatPayload,
    LeaseHeartbeatResult,
    LogChunk,
    SubmitJobResult,
    bundle_path,
    error_from_http,
    job_artifact_path,
    job_artifacts_path,
    job_cancel_path,
    job_complete_path,
    job_heartbeat_path,
    job_logs_path,
    job_path,
    job_preempt_path,
    job_release_path,
    node_heartbeat_path,
    node_path,
    owner_path,
    queue_path,
)

_USER_AGENT = "fast-worker-client/0.1"
_SEND_CHUNK_BYTES = 65_536
_SERVICE_NAME = "fast-worker"
_HEADER_NODE_ID = "X-Fast-Worker-Node"
_HEADER_FENCING_TOKEN = "X-Fast-Worker-Fencing-Token"
_HEADER_ARTIFACT_NAME = "X-Fast-Worker-Artifact-Name"
_HEADER_SHA256 = "X-Fast-Worker-Sha256"

_INPROC_LOCK_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, threading.Lock] = {}


def _is_loopback_host(host: str) -> bool:
    if not isinstance(host, str):
        return False
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return False
    if cleaned.lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return bool(ip.ipv4_mapped.is_loopback)
    return bool(ip.is_loopback)


class ClientConfigError(FastWorkerError):
    """Invalid client configuration or missing authentication credentials."""

    status_code: int = 400
    error_code: str = "client_config_error"


class PayloadTooLargeError(FastWorkerError):
    """Request payload exceeded coordinator streaming size cap (HTTP 413)."""

    status_code: int = 413
    error_code: str = "payload_too_large"


class CoordinatorUnreachableError(FastWorkerError):
    """Coordinator endpoint could not be reached or timed out."""

    status_code: int = 503
    error_code: str = "coordinator_unreachable"


class CoordinatorStartupError(FastWorkerError):
    """Local coordinator daemon failed to start or become healthy within timeout."""

    status_code: int = 500
    error_code: str = "coordinator_startup_error"


def _get_inproc_lock(canonical_lock_path: str) -> threading.Lock:
    with _INPROC_LOCK_GUARD:
        lock = _INPROC_LOCKS.get(canonical_lock_path)
        if lock is None:
            lock = threading.Lock()
            _INPROC_LOCKS[canonical_lock_path] = lock
        return lock


def resolve_state_dir(state_dir: str | Path | None = None) -> Path:
    """Resolve and canonicalize the fast-worker state directory without creating it."""
    if state_dir is not None:
        raw = str(state_dir).strip()
        if raw:
            return Path(os.path.realpath(str(Path(raw).expanduser())))

    env_state = (os.environ.get("FAST_WORKER_STATE_DIR") or "").strip()
    if env_state:
        return Path(os.path.realpath(str(Path(env_state).expanduser())))

    xdg_state = (os.environ.get("XDG_STATE_HOME") or "").strip()
    if xdg_state:
        base = Path(xdg_state).expanduser() / "fast-worker"
        return Path(os.path.realpath(str(base)))

    default_dir = Path.home() / ".local" / "state" / "fast-worker"
    return Path(os.path.realpath(str(default_dir)))


def _read_token_file(path: str | Path, *, source_label: str) -> tuple[str, Path]:
    canonical = Path(os.path.realpath(str(Path(path).expanduser())))
    try:
        token = canonical.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ClientConfigError(f"Failed to read {source_label} ({canonical}): {exc}") from exc
    if not token:
        raise ClientConfigError(f"Empty bearer token in {source_label} ({canonical})")
    return token, canonical


def load_token(
    *,
    token_file: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, Path | None]:
    """Load bearer token following precedence: token_file -> FAST_WORKER_TOKEN_FILE -> FAST_WORKER_TOKEN."""
    env_map = os.environ if env is None else env

    if token_file is not None and str(token_file).strip():
        return _read_token_file(token_file, source_label="--token-file")

    env_token_file = (env_map.get("FAST_WORKER_TOKEN_FILE") or "").strip()
    if env_token_file:
        return _read_token_file(env_token_file, source_label="FAST_WORKER_TOKEN_FILE")

    env_token = (env_map.get("FAST_WORKER_TOKEN") or "").strip()
    if env_token:
        return env_token, None

    return None, None


def read_daemon_info(state_dir: Path) -> dict[str, Any] | None:
    """Read and parse ``<state_dir>/daemon.json``; return None if absent or corrupt."""
    canonical_dir = Path(os.path.realpath(str(Path(state_dir).expanduser())))
    daemon_path = canonical_dir / "daemon.json"
    if not daemon_path.is_file():
        return None
    try:
        raw = daemon_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class _ResilientSendMixin:
    """Allow reading early server error responses (e.g. 413/401/409) when upload write breaks."""

    def _send_output(
        self,
        message_body: Any = None,
        encode_chunked: bool = False,
    ) -> None:
        super()._send_output(None, False)  # type: ignore[misc]
        if message_body is None:
            return
        try:
            if isinstance(message_body, (bytes, bytearray, memoryview)):
                view = memoryview(message_body)
                for off in range(0, len(view), _SEND_CHUNK_BYTES):
                    chunk = view[off : off + _SEND_CHUNK_BYTES]
                    if encode_chunked and getattr(self, "_http_vsn", 11) == 11:
                        self.send(f"{len(chunk):X}\r\n".encode("ascii") + bytes(chunk) + b"\r\n")  # type: ignore[attr-defined]
                    else:
                        self.send(chunk)  # type: ignore[attr-defined]
                if encode_chunked and getattr(self, "_http_vsn", 11) == 11:
                    self.send(b"0\r\n\r\n")  # type: ignore[attr-defined]
            else:
                self.send(message_body)  # type: ignore[attr-defined]
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Server may have already sent 413/401/409 and half-closed; let getresponse() read it.
            return


class _ResilientHTTPConnection(_ResilientSendMixin, http.client.HTTPConnection):
    pass


class _ResilientHTTPSConnection(_ResilientSendMixin, http.client.HTTPSConnection):
    pass


class _ResilientHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_ResilientHTTPConnection, req)


class _ResilientHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_ResilientHTTPSConnection, req, context=self._context)


def _validate_base_url(base_url: str) -> tuple[str, str]:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ClientConfigError("base_url must be a non-empty HTTP/HTTPS URL")
    cleaned = base_url.strip().rstrip("/")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ClientConfigError(
            f"Invalid coordinator URL {base_url!r}; expected http(s)://host[:port]"
        ) from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ClientConfigError(f"Invalid coordinator URL {base_url!r}; expected http(s)://host[:port]")
    return cleaned, parsed.hostname


class HttpCoordinatorClient:
    """Stdlib HTTP/JSON client implementing ``fast_worker.protocol.CoordinatorClient``."""

    def __init__(self, base_url: str, token: str, *, timeout_sec: float = 15.0) -> None:
        cleaned_url, hostname = _validate_base_url(base_url)
        if not isinstance(token, str) or not token.strip():
            raise ClientConfigError("Bearer token must be a non-empty string")
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ClientConfigError("timeout_sec must be a finite number > 0")

        self._base_url: str = cleaned_url
        self._token: str = token.strip()
        self._timeout_sec: float = float(timeout_sec)
        self._is_loopback: bool = _is_loopback_host(hostname)

        handlers: list[urllib.request.BaseHandler] = [
            _ResilientHTTPHandler(),
            _ResilientHTTPSHandler(),
        ]
        if self._is_loopback:
            # Bypass ambient HTTP_PROXY / ALL_PROXY env vars for loopback connections.
            handlers.insert(0, urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    @property
    def base_url(self) -> str:
        return self._base_url

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> tuple[int, bytes]:
        url = f"{self._base_url}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"

        req_headers: dict[str, str] = {
            HEADER_AUTHORIZATION: f"Bearer {self._token}",
            "User-Agent": _USER_AGENT,
        }
        if headers:
            req_headers.update(headers)
        if body is not None:
            req_headers["Content-Length"] = str(len(body))

        req = urllib.request.Request(url=url, data=body, headers=req_headers, method=method)
        effective_timeout = self._timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            with self._opener.open(req, timeout=effective_timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            raw_err = b""
            try:
                raw_err = exc.read()
            except (OSError, http.client.HTTPException):
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass

            payload: dict[str, Any] | None = None
            if raw_err:
                try:
                    parsed = json.loads(raw_err.decode("utf-8"))
                    if isinstance(parsed, dict):
                        payload = parsed
                except (UnicodeDecodeError, ValueError):
                    payload = None

            if status_code == 413:
                msg = (
                    str(payload.get("message") or payload.get("reason") or "Payload too large")
                    if payload
                    else str(exc.reason or "Payload too large")
                )
                details = payload.get("details") if (payload and isinstance(payload.get("details"), dict)) else None
                raise PayloadTooLargeError(msg, details=details) from None

            raise error_from_http(
                status_code,
                payload,
                fallback_message=str(exc.reason or f"HTTP {status_code}"),
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise CoordinatorUnreachableError(
                f"Cannot reach coordinator at {self._base_url}: {exc}"
            ) from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        raw_body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        req_headers = dict(headers) if headers else {}
        body: bytes | None = raw_body
        if json_body is not None:
            body = json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", CONTENT_TYPE_JSON)

        _, raw = self._request_raw(
            method,
            path,
            query=query,
            body=body,
            headers=req_headers,
            timeout_sec=timeout_sec,
        )
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise FastWorkerError(f"Coordinator returned invalid JSON from {method} {path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise FastWorkerError(f"Coordinator returned non-object JSON from {method} {path}")
        return parsed

    # ------------------------------------------------------------------
    # CoordinatorClient Protocol Implementation (All 26 Methods)
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """GET /v1/health."""
        return self._request_json("GET", ROUTE_HEALTH)

    def restart(
        self,
        *,
        when_idle: bool = True,
        timeout_sec: float = 600.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """POST /v1/restart (safe drain-and-reexec when idle unless force=True)."""
        body = {
            "when_idle": bool(when_idle),
            "timeout_sec": float(timeout_sec),
            "force": bool(force),
        }
        req_timeout = max(self._timeout_sec, float(timeout_sec) + 15.0) if when_idle and not force else max(self._timeout_sec, 30.0)
        return self._request_json("POST", ROUTE_RESTART, json_body=body, timeout_sec=req_timeout)

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        """GET /v1/status (strictly read-only)."""
        query: dict[str, str] = {
            "include_why": "1" if include_why else "0",
            "include_terminal": "1" if include_terminal else "0",
            "limit": str(int(limit)),
        }
        if queue is not None:
            query["queue"] = queue
        if tag is not None:
            query["tag"] = tag
        data = self._request_json("GET", ROUTE_STATUS, query=query)
        return ClusterStatus.from_dict(data)

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        """POST /v1/nodes/register."""
        body: dict[str, Any] = {
            "node_id": node_id,
            "caps": caps.to_dict(),
            "config": config.to_dict() if config is not None else None,
            "telemetry": telemetry.to_dict() if telemetry is not None else None,
        }
        data = self._request_json("POST", ROUTE_NODES_REGISTER, json_body=body)
        return NodeRecord.from_dict(data)

    def heartbeat_node(
        self,
        node_id: str,
        telemetry: NodeTelemetry,
    ) -> NodeRecord:
        """POST /v1/nodes/{node_id}/heartbeat."""
        data = self._request_json(
            "POST",
            node_heartbeat_path(node_id),
            json_body=telemetry.to_dict(),
        )
        return NodeRecord.from_dict(data)

    def list_nodes(self) -> list[NodeRecord]:
        """GET /v1/nodes."""
        data = self._request_json("GET", ROUTE_NODES)
        raw_nodes = data.get("nodes", [])
        return [NodeRecord.from_dict(item) for item in raw_nodes]

    def update_node(
        self,
        node_id: str,
        updates: dict[str, Any],
    ) -> NodeRecord:
        """PATCH /v1/nodes/{node_id}."""
        data = self._request_json("PATCH", node_path(node_id), json_body=dict(updates))
        return NodeRecord.from_dict(data)

    def list_queues(self) -> list[QueueConfig]:
        """GET /v1/queues."""
        data = self._request_json("GET", ROUTE_QUEUES)
        raw_queues = data.get("queues", [])
        return [QueueConfig.from_dict(item) for item in raw_queues]

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        """PUT /v1/queues/{name}."""
        data = self._request_json(
            "PUT",
            queue_path(config.name),
            json_body=config.to_dict(),
        )
        return QueueConfig.from_dict(data)

    def update_queue(
        self,
        name: str,
        updates: dict[str, Any],
    ) -> QueueConfig:
        """PATCH /v1/queues/{name}."""
        data = self._request_json("PATCH", queue_path(name), json_body=dict(updates))
        return QueueConfig.from_dict(data)

    def list_owners(self) -> list[OwnerConfig]:
        """GET /v1/owners."""
        data = self._request_json("GET", ROUTE_OWNERS)
        raw_owners = data.get("owners", [])
        return [OwnerConfig.from_dict(item) for item in raw_owners]

    def update_owner(
        self,
        owner: str,
        updates: dict[str, Any],
    ) -> OwnerConfig:
        """PATCH /v1/owners/{owner}."""
        data = self._request_json("PATCH", owner_path(owner), json_body=dict(updates))
        return OwnerConfig.from_dict(data)

    def preempt_job(
        self,
        job_id: str,
        *,
        requeue: bool = True,
        reason: str | None = None,
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/preempt."""
        body: dict[str, Any] = {"requeue": bool(requeue)}
        if reason is not None:
            body["reason"] = reason
        data = self._request_json("POST", job_preempt_path(job_id), json_body=body)
        return JobRecord.from_dict(data)

    def submit_job(self, spec: JobSpec) -> JobRecord:
        """POST /v1/jobs."""
        return self.submit_job_result(spec).job

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        """POST /v1/jobs returning job record and idempotent dedupe metadata."""
        data = self._request_json("POST", ROUTE_JOBS, json_body=spec.to_dict())
        return SubmitJobResult.from_dict(data)

    def list_jobs(
        self,
        *,
        state: str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        tag: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        """GET /v1/jobs (strictly read-only)."""
        query: dict[str, str] = {
            "include_terminal": "1" if include_terminal else "0",
            "limit": str(int(limit)),
        }
        if state is not None:
            query["state"] = str(state)
        if queue is not None:
            query["queue"] = queue
        if node_id is not None:
            query["node_id"] = node_id
        if group is not None:
            query["group"] = group
        if tag is not None:
            query["tag"] = tag
        data = self._request_json("GET", ROUTE_JOBS, query=query)
        raw_jobs = data.get("jobs", [])
        return [JobRecord.from_dict(item) for item in raw_jobs]

    def get_job(self, job_id: str) -> JobRecord:
        """GET /v1/jobs/{job_id}."""
        data = self._request_json("GET", job_path(job_id))
        return JobRecord.from_dict(data)

    def tune_job(
        self,
        job_id: str,
        updates: dict[str, Any],
    ) -> JobRecord:
        """PATCH /v1/jobs/{job_id}."""
        data = self._request_json("PATCH", job_path(job_id), json_body=dict(updates))
        return JobRecord.from_dict(data)

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str | None = None,
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/cancel."""
        data = self._request_json(
            "POST",
            job_cancel_path(job_id),
            json_body={"reason": reason},
        )
        return JobRecord.from_dict(data)

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        """POST /v1/jobs/claim."""
        body: dict[str, Any] = {
            "node_id": node_id,
            "lease_ttl_sec": float(lease_ttl_sec),
            "telemetry": telemetry.to_dict() if telemetry is not None else None,
        }
        data = self._request_json("POST", ROUTE_JOBS_CLAIM, json_body=body)
        return ClaimResult.from_dict(data)

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
        paused_since: float | None = None,
        paused_sec: float | None = None,
        paused_count: int | None = None,
    ) -> LeaseHeartbeatResult:
        """POST /v1/jobs/{job_id}/heartbeat."""
        payload = JobHeartbeatPayload(
            node_id=node_id,
            fencing_token=int(fencing_token),
            lease_ttl_sec=float(lease_ttl_sec),
            last_output_at=last_output_at,
            last_log_line=last_log_line,
            phase=phase,
            contended_midrun=contended_midrun,
            paused_since=paused_since,
            paused_sec=paused_sec,
            paused_count=paused_count,
        )
        data = self._request_json(
            "POST", job_heartbeat_path(job_id), json_body=payload.to_dict()
        )
        return LeaseHeartbeatResult.from_dict(data)

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/release."""
        body = {
            "node_id": node_id,
            "fencing_token": int(fencing_token),
            "reason": reason,
        }
        data = self._request_json("POST", job_release_path(job_id), json_body=body)
        return JobRecord.from_dict(data)

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | JobReceipt | None = None,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/complete."""
        receipt_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
        body: dict[str, Any] = {
            "node_id": node_id,
            "fencing_token": int(fencing_token),
            "state": str(state),
            "exit_code": exit_code,
            "failure_reason": failure_reason,
            "receipt": receipt_dict,
            "artifact_ids": list(artifact_ids) if artifact_ids is not None else None,
        }
        data = self._request_json("POST", job_complete_path(job_id), json_body=body)
        return JobRecord.from_dict(data)

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        """POST /v1/jobs/{job_id}/logs."""
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        headers = {
            "Content-Type": CONTENT_TYPE_OCTET_STREAM,
            _HEADER_NODE_ID: node_id,
            _HEADER_FENCING_TOKEN: str(int(fencing_token)),
        }
        return self._request_json(
            "POST",
            job_logs_path(job_id),
            raw_body=raw_bytes,
            headers=headers,
        )

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = MAX_LOG_READ_LIMIT,
        wait_ms: int = 0,
    ) -> LogChunk:
        """GET /v1/jobs/{job_id}/logs?offset=...&limit=...&wait_ms=..."""
        query = {
            "offset": str(int(offset)),
            "limit": str(int(limit)),
            "wait_ms": str(int(wait_ms)),
        }
        req_timeout = max(self._timeout_sec, (max(0, int(wait_ms)) / 1000.0) + 5.0)
        data = self._request_json(
            "GET",
            job_logs_path(job_id),
            query=query,
            timeout_sec=req_timeout,
        )
        return LogChunk.from_dict(data)

    def upload_bundle(
        self,
        data: bytes,
        *,
        sha256: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/bundles (bounded <= 20 MiB tar.gz)."""
        headers: dict[str, str] = {"Content-Type": CONTENT_TYPE_OCTET_STREAM}
        if sha256 is not None:
            headers[_HEADER_SHA256] = sha256
        return self._request_json(
            "POST",
            ROUTE_BUNDLES,
            raw_body=bytes(data),
            headers=headers,
        )

    def download_bundle(self, bundle_id: str) -> bytes:
        """GET /v1/bundles/{bundle_id}."""
        _, raw = self._request_raw("GET", bundle_path(bundle_id))
        return raw

    def upload_artifact(
        self,
        job_id: str,
        name: str,
        data: bytes,
        *,
        node_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        """POST /v1/jobs/{job_id}/artifacts."""
        headers = {
            "Content-Type": CONTENT_TYPE_OCTET_STREAM,
            _HEADER_NODE_ID: node_id,
            _HEADER_FENCING_TOKEN: str(int(fencing_token)),
            _HEADER_ARTIFACT_NAME: name,
        }
        return self._request_json(
            "POST",
            job_artifacts_path(job_id),
            raw_body=bytes(data),
            headers=headers,
        )

    def download_artifact(self, job_id: str, name: str) -> bytes:
        """GET /v1/jobs/{job_id}/artifacts/{name}."""
        _, raw = self._request_raw("GET", job_artifact_path(job_id, name))
        return raw

    def gc(
        self,
        *,
        older_than_sec: float = 7.0 * 86400.0,
        dry_run: bool = False,
    ) -> GcResult:
        """POST /v1/gc."""
        req = GcRequest(older_than_sec=float(older_than_sec), dry_run=bool(dry_run))
        data = self._request_json("POST", ROUTE_GC, json_body=req.to_dict())
        return GcResult.from_dict(data)


# ---------------------------------------------------------------------------
# Local Zero-Config Discovery & Race-Safe Double-Checked Auto-Start
# ---------------------------------------------------------------------------


def _is_valid_authenticated_health(
    resp: Mapping[str, Any],
    *,
    expected_instance_id: str | None = None,
) -> bool:
    if resp.get("ok") is not True:
        return False
    if resp.get("authenticated") is not True:
        return False
    if resp.get("service") != _SERVICE_NAME:
        return False
    if expected_instance_id is not None and resp.get("instance_id") != expected_instance_id:
        return False
    return True


def _try_read_token_quietly(path_value: Any) -> str | None:
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    p = Path(os.path.realpath(str(Path(path_value).expanduser())))
    if not p.is_file():
        return None
    try:
        tok = p.read_text(encoding="utf-8").strip()
        return tok or None
    except OSError:
        return None


def _normalize_loopback_daemon_url(url: str) -> str:
    """Rewrite wildcard bind hosts (``0.0.0.0`` / ``::``) from ``daemon.json`` to loopback."""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    if host == "0.0.0.0":
        new_host = "127.0.0.1"
    elif host in ("::", "0:0:0:0:0:0:0:0"):
        new_host = "[::1]"
    else:
        return url
    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{userinfo}{new_host}{port_part}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _try_connect_from_daemon_json(
    resolved_dir: Path,
    *,
    token_file: str | Path | None,
    health_timeout_sec: float,
) -> tuple[HttpCoordinatorClient | None, dict[str, Any] | None, str]:
    info = read_daemon_info(resolved_dir)
    if info is None:
        return None, None, "missing_or_corrupt"

    raw_daemon_url = info.get("url")
    if not isinstance(raw_daemon_url, str) or not raw_daemon_url.strip():
        return None, info, "invalid_url"
    daemon_url = _normalize_loopback_daemon_url(raw_daemon_url.strip())

    token, _ = load_token(token_file=token_file)
    if token is None:
        token = _try_read_token_quietly(info.get("token_path"))
    if token is None:
        token = _try_read_token_quietly(str(resolved_dir / "token"))
    if token is None:
        return None, info, "missing_token"

    try:
        probe = HttpCoordinatorClient(daemon_url, token, timeout_sec=health_timeout_sec)
        resp = probe.health()
    except AuthError:
        return None, info, "auth_mismatch"
    except (CoordinatorUnreachableError, ClientConfigError, FastWorkerError):
        return None, info, "unreachable"

    raw_inst = info.get("instance_id")
    expected_inst = raw_inst if isinstance(raw_inst, str) and raw_inst else None
    if not _is_valid_authenticated_health(resp, expected_instance_id=expected_inst):
        return None, info, "health_mismatch"

    return HttpCoordinatorClient(daemon_url, token), info, "ok"


def _read_log_tail(log_path: Path, start_offset: int, max_bytes: int = 4096) -> str:
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            pos = max(start_offset, end - max_bytes)
            fh.seek(pos)
            return fh.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=0.5)
        except OSError:
            pass
    except OSError:
        pass


def connect_or_autostart(
    *,
    url: str | None = None,
    token_file: str | Path | None = None,
    state_dir: str | Path | None = None,
    auto_start: bool = True,
    autostart_timeout_sec: float = 5.0,
    health_timeout_sec: float = 0.5,
    spawn_cmd: Sequence[str] | None = None,
) -> HttpCoordinatorClient | None:
    """Resolve a live coordinator client, auto-starting a local daemon if permitted.

    Returns ``None`` ONLY when ``auto_start=False`` and no local daemon is running.
    Never auto-starts when an explicit ``url`` or ``FAST_WORKER_URL`` is configured.
    """
    explicit_url = (url or os.environ.get("FAST_WORKER_URL") or "").strip()

    # 1. Explicit URL mode (remote or explicit local): NEVER auto-starts.
    if explicit_url:
        cleaned_url, hostname = _validate_base_url(explicit_url)
        token, _ = load_token(token_file=token_file)
        if token is None and _is_loopback_host(hostname):
            local_dir = resolve_state_dir(state_dir)
            info = read_daemon_info(local_dir)
            if info is not None:
                token = _try_read_token_quietly(info.get("token_path"))
        if token is None:
            raise ClientConfigError(
                f"No bearer token found for coordinator URL {cleaned_url}; "
                "set --token-file, FAST_WORKER_TOKEN_FILE, or FAST_WORKER_TOKEN"
            )
        probe = HttpCoordinatorClient(cleaned_url, token, timeout_sec=health_timeout_sec)
        resp = probe.health()
        if not _is_valid_authenticated_health(resp):
            raise CoordinatorUnreachableError(
                f"Coordinator at {cleaned_url} returned unexpected health payload"
            )
        return HttpCoordinatorClient(cleaned_url, token)

    # 2. Local zero-config mode: lock-free Fast Path first.
    resolved_dir = resolve_state_dir(state_dir)
    client, _, _ = _try_connect_from_daemon_json(
        resolved_dir,
        token_file=token_file,
        health_timeout_sec=health_timeout_sec,
    )
    if client is not None:
        return client

    if not auto_start:
        return None

    # 3. Slow Path: double-checked exclusive flock on bootstrap.lock.
    resolved_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(resolved_dir, 0o700)
    lock_path = resolved_dir / "bootstrap.lock"
    inproc_lock = _get_inproc_lock(str(lock_path))

    with inproc_lock:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(lock_fd, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                # Second check under exclusive lock: followers immediately attach here.
                client, info, reason = _try_connect_from_daemon_json(
                    resolved_dir,
                    token_file=token_file,
                    health_timeout_sec=health_timeout_sec,
                )
                if client is not None:
                    return client

                # Stale daemon.json recovery.
                prefer_ephemeral = False
                daemon_json_path = resolved_dir / "daemon.json"
                if daemon_json_path.exists():
                    if isinstance(info, dict):
                        old_pid = info.get("pid")
                        old_port = info.get("port")
                        if (
                            isinstance(old_pid, int)
                            and not isinstance(old_pid, bool)
                            and _pid_is_alive(old_pid)
                            and (old_port == DEFAULT_COORDINATOR_PORT or reason == "auth_mismatch")
                        ):
                            prefer_ephemeral = True
                    try:
                        daemon_json_path.unlink(missing_ok=True)
                    except OSError:
                        pass

                # Spawn detached local daemon (with single --port 0 fallback on EADDRINUSE).
                daemon_log_path = resolved_dir / "daemon.log"
                port_attempts: list[int | None]
                if spawn_cmd is not None:
                    port_attempts = [None]
                elif prefer_ephemeral:
                    port_attempts = [0]
                else:
                    port_attempts = [DEFAULT_COORDINATOR_PORT, 0]

                last_error = ""
                for attempt_idx, target_port in enumerate(port_attempts):
                    if spawn_cmd is not None:
                        cmd = [str(arg) for arg in spawn_cmd]
                    else:
                        assert target_port is not None
                        cmd = [
                            sys.executable,
                            "-m",
                            "fast_worker.cli",
                            "up",
                            "--state-dir",
                            str(resolved_dir),
                            "--bind",
                            DEFAULT_COORDINATOR_HOST,
                            "--port",
                            str(target_port),
                        ]
                        if token_file is not None and str(token_file).strip():
                            cmd.extend(["--token-file", str(token_file)])

                    log_fd = os.open(
                        str(daemon_log_path),
                        os.O_CREAT | os.O_WRONLY | os.O_APPEND,
                        0o600,
                    )
                    try:
                        os.fchmod(log_fd, 0o600)
                        log_start_offset = os.fstat(log_fd).st_size
                        spawn_start = time.time()
                        proc = subprocess.Popen(
                            cmd,
                            stdin=subprocess.DEVNULL,
                            stdout=log_fd,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            close_fds=True,
                        )
                    finally:
                        os.close(log_fd)

                    deadline = time.monotonic() + float(autostart_timeout_sec)
                    retry_ephemeral = False
                    while True:
                        live_info = read_daemon_info(resolved_dir)
                        if live_info is not None:
                            is_fresh = live_info.get("pid") == proc.pid or (
                                isinstance(live_info.get("started_at"), (int, float))
                                and float(live_info["started_at"]) >= (spawn_start - 1.0)
                            )
                            if is_fresh:
                                ready_client, _, _ = _try_connect_from_daemon_json(
                                    resolved_dir,
                                    token_file=token_file,
                                    health_timeout_sec=health_timeout_sec,
                                )
                                if ready_client is not None:
                                    return ready_client

                        rc = proc.poll()
                        if rc is not None:
                            tail = _read_log_tail(daemon_log_path, log_start_offset)
                            lower_tail = tail.lower()
                            can_retry = (
                                spawn_cmd is None
                                and target_port != 0
                                and (attempt_idx + 1) < len(port_attempts)
                                and (
                                    "address already in use" in lower_tail
                                    or "eaddrinuse" in lower_tail
                                )
                            )
                            if can_retry:
                                retry_ephemeral = True
                                break
                            last_error = f"Local coordinator exited with code {rc}: {tail.strip()}"
                            raise CoordinatorStartupError(last_error)

                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            _terminate_process_group(proc)
                            tail = _read_log_tail(daemon_log_path, log_start_offset)
                            raise CoordinatorStartupError(
                                f"Timed out after {autostart_timeout_sec:.1f}s waiting for "
                                f"local coordinator startup: {tail.strip()}"
                            )

                        time.sleep(min(0.05, remaining))

                    if not retry_ephemeral:
                        break

                raise CoordinatorStartupError(last_error or "Failed to start local coordinator")
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


__all__ = [
    "ClientConfigError",
    "CoordinatorStartupError",
    "CoordinatorUnreachableError",
    "HttpCoordinatorClient",
    "PayloadTooLargeError",
    "connect_or_autostart",
    "load_token",
    "read_daemon_info",
    "resolve_state_dir",
]
