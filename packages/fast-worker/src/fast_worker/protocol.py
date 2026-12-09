"""Frozen HTTP/JSON wire protocol, error hierarchy, and CoordinatorClient contract.

Wave 2 streams (coordinator, client, agent, cli, sync) bind directly against the
routes, payload dataclasses, error types, and CoordinatorClient Protocol frozen here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Protocol, runtime_checkable

from .models import (
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    QueueConfig,
)

# ---------------------------------------------------------------------------
# Frozen Transport Constants
# ---------------------------------------------------------------------------

API_VERSION = "v1"
API_PREFIX = "/v1"

HEADER_AUTHORIZATION = "Authorization"
HEADER_CONTENT_TYPE = "Content-Type"
CONTENT_TYPE_JSON = "application/json"
CONTENT_TYPE_OCTET_STREAM = "application/octet-stream"

DEFAULT_COORDINATOR_HOST = "127.0.0.1"
DEFAULT_COORDINATOR_PORT = 7842
DEFAULT_LEASE_TTL_SEC = 30.0
DEFAULT_HEARTBEAT_INTERVAL_SEC = 5.0
MAX_BUNDLE_BYTES = 20 * 1024 * 1024
MAX_LOG_READ_LIMIT = 65536
DEFAULT_LOG_WAIT_MS = 1000

# ---------------------------------------------------------------------------
# Frozen Route Templates (all under /v1/...)
# ---------------------------------------------------------------------------

ROUTE_HEALTH = "/v1/health"
ROUTE_STATUS = "/v1/status"

ROUTE_NODES = "/v1/nodes"
ROUTE_NODES_REGISTER = "/v1/nodes/register"
ROUTE_NODE = "/v1/nodes/{node_id}"
ROUTE_NODE_HEARTBEAT = "/v1/nodes/{node_id}/heartbeat"

ROUTE_QUEUES = "/v1/queues"
ROUTE_QUEUE = "/v1/queues/{name}"

ROUTE_JOBS = "/v1/jobs"
ROUTE_JOB = "/v1/jobs/{job_id}"
ROUTE_JOB_CANCEL = "/v1/jobs/{job_id}/cancel"
ROUTE_JOBS_CLAIM = "/v1/jobs/claim"
ROUTE_JOB_HEARTBEAT = "/v1/jobs/{job_id}/heartbeat"
ROUTE_JOB_RELEASE = "/v1/jobs/{job_id}/release"
ROUTE_JOB_COMPLETE = "/v1/jobs/{job_id}/complete"

ROUTE_JOB_LOGS = "/v1/jobs/{job_id}/logs"

ROUTE_BUNDLES = "/v1/bundles"
ROUTE_BUNDLE = "/v1/bundles/{bundle_id}"

ROUTE_JOB_ARTIFACTS = "/v1/jobs/{job_id}/artifacts"
ROUTE_JOB_ARTIFACT = "/v1/jobs/{job_id}/artifacts/{name}"


def _q(segment: str) -> str:
    from urllib.parse import quote

    return quote(str(segment), safe="")


def node_path(node_id: str) -> str:
    return f"/v1/nodes/{_q(node_id)}"


def node_heartbeat_path(node_id: str) -> str:
    return f"/v1/nodes/{_q(node_id)}/heartbeat"


def queue_path(name: str) -> str:
    return f"/v1/queues/{_q(name)}"


def job_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}"


def job_cancel_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/cancel"


def job_heartbeat_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/heartbeat"


def job_release_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/release"


def job_complete_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/complete"


def job_logs_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/logs"


def bundle_path(bundle_id: str) -> str:
    return f"/v1/bundles/{_q(bundle_id)}"


def job_artifacts_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/artifacts"


def job_artifact_path(job_id: str, name: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/artifacts/{_q(name)}"


# ---------------------------------------------------------------------------
# Typed Error Hierarchy
# ---------------------------------------------------------------------------


class FastWorkerError(Exception):
    """Base error for all fast-worker coordinator, client, and store failures."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details: dict[str, Any] = dict(details) if details else {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.error_code,
            "message": str(self),
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


class ValidationError(FastWorkerError, ValueError):
    """Invalid request payload, job specification, or tuning parameter (HTTP 400)."""

    status_code: int = 400
    error_code: str = "validation_error"


class AuthError(FastWorkerError):
    """Missing or invalid bearer authentication token (HTTP 401)."""

    status_code: int = 401
    error_code: str = "unauthorized"


class NotFoundError(FastWorkerError):
    """Requested job, node, queue, bundle, or artifact was not found (HTTP 404)."""

    status_code: int = 404
    error_code: str = "not_found"


class ConflictError(FastWorkerError):
    """State conflict preventing the requested mutation (HTTP 409)."""

    status_code: int = 409
    error_code: str = "conflict"


class FencingAbortError(ConflictError):
    """Stale fencing token, lease expiry, or node mismatch (HTTP 409 abort=True).

    Agents receiving this error MUST immediately terminate the local process group
    for the job via ``os.killpg`` before releasing any locks.
    """

    status_code: int = 409
    error_code: str = "fencing_abort"

    def __init__(
        self,
        reason: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.abort: bool = True
        self.reason: str = reason
        super().__init__(reason, details=details)

    def to_payload(self) -> dict[str, Any]:
        payload = super().to_payload()
        payload["abort"] = True
        payload["reason"] = self.reason
        return payload


def error_from_http(
    status_code: int,
    payload: Mapping[str, Any] | None = None,
    fallback_message: str = "",
) -> FastWorkerError:
    """Reconstruct a typed FastWorkerError from an HTTP status and JSON body."""
    body = dict(payload) if isinstance(payload, Mapping) else {}
    message = str(body.get("message") or body.get("reason") or fallback_message or f"HTTP {status_code}")
    details = body.get("details") if isinstance(body.get("details"), dict) else None

    if status_code == 400:
        return ValidationError(message, details=details)
    if status_code == 401:
        return AuthError(message, details=details)
    if status_code == 404:
        return NotFoundError(message, details=details)
    if status_code == 409:
        if body.get("abort") is True or body.get("error") == "fencing_abort":
            return FencingAbortError(str(body.get("reason") or message), details=details)
        return ConflictError(message, details=details)
    return FastWorkerError(
        message,
        status_code=status_code,
        error_code=str(body.get("error") or "http_error"),
        details=details,
    )


# ---------------------------------------------------------------------------
# Wire Payload Dataclasses
# ---------------------------------------------------------------------------


def _wire_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValidationError(f"{field_name} must be a boolean, got {value!r}")


def _wire_float(
    value: Any,
    field_name: str,
    *,
    allow_none: bool = False,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValidationError(f"{field_name} must be a finite number, got None")
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be a finite number, got boolean {value!r}")
    try:
        res = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid number, got {value!r}") from exc
    if not math.isfinite(res):
        raise ValidationError(f"{field_name} must be a finite number, got {value!r}")
    return res


def _wire_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValidationError(f"{field_name} must be an integer, got {value!r}")
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid integer, got {value!r}") from exc


@dataclass
class ClaimResult:
    """Response payload for ``POST /v1/jobs/claim`` and ``StateStore.claim_next_job``."""

    job: JobRecord | None = None
    needs_strict_drain: bool = False
    reserved_job_id: str | None = None
    retry_after_sec: float = 1.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "job": self.job.to_dict() if self.job is not None else None,
            "needs_strict_drain": bool(self.needs_strict_drain),
            "reserved_job_id": self.reserved_job_id,
            "retry_after_sec": float(self.retry_after_sec),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClaimResult:
        if not isinstance(data, Mapping):
            raise ValidationError("ClaimResult payload must be a mapping")
        raw_job = data.get("job")
        if raw_job is None:
            job = None
        elif isinstance(raw_job, JobRecord):
            job = raw_job
        elif isinstance(raw_job, Mapping):
            job = JobRecord.from_dict(raw_job)
        else:
            raise ValidationError("ClaimResult.job must be a mapping or None")
        retry_after = _wire_float(data.get("retry_after_sec", 1.0), "retry_after_sec")
        assert retry_after is not None
        return cls(
            job=job,
            needs_strict_drain=_wire_bool(
                data.get("needs_strict_drain", False), "needs_strict_drain"
            ),
            reserved_job_id=data.get("reserved_job_id"),
            retry_after_sec=retry_after,
            reason=str(data.get("reason", "")),
        )


@dataclass
class LeaseHeartbeatResult:
    """Response payload for ``POST /v1/jobs/{job_id}/heartbeat``."""

    abort: bool = False
    cancel_requested: bool = False
    lease_expires_at: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "abort": bool(self.abort),
            "cancel_requested": bool(self.cancel_requested),
            "lease_expires_at": (
                float(self.lease_expires_at)
                if self.lease_expires_at is not None
                else None
            ),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseHeartbeatResult:
        if not isinstance(data, Mapping):
            raise ValidationError("LeaseHeartbeatResult payload must be a mapping")
        return cls(
            abort=_wire_bool(data.get("abort", False), "abort"),
            cancel_requested=_wire_bool(
                data.get("cancel_requested", False), "cancel_requested"
            ),
            lease_expires_at=_wire_float(
                data.get("lease_expires_at"), "lease_expires_at", allow_none=True
            ),
            reason=str(data.get("reason", "")),
        )


@dataclass
class LogChunk:
    """Response payload for ``GET /v1/jobs/{job_id}/logs?offset=...``."""

    offset: int = 0
    next_offset: int = 0
    data: str = ""
    eof: bool = False
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset": int(self.offset),
            "next_offset": int(self.next_offset),
            "data": self.data,
            "eof": bool(self.eof),
            "truncated": bool(self.truncated),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogChunk:
        if not isinstance(data, Mapping):
            raise ValidationError("LogChunk payload must be a mapping")
        return cls(
            offset=_wire_int(data.get("offset", 0), "offset"),
            next_offset=_wire_int(data.get("next_offset", 0), "next_offset"),
            data=str(data.get("data", "")),
            eof=_wire_bool(data.get("eof", False), "eof"),
            truncated=_wire_bool(data.get("truncated", False), "truncated"),
        )


@dataclass
class ClusterStatus:
    """Read-only cluster summary returned by ``GET /v1/status``."""

    nodes: list[NodeRecord] = field(default_factory=list)
    queues: list[QueueConfig] = field(default_factory=list)
    jobs: list[JobRecord] = field(default_factory=list)
    rankings: list[dict[str, Any]] = field(default_factory=list)
    server_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "queues": [q.to_dict() for q in self.queues],
            "jobs": [j.to_dict() for j in self.jobs],
            "rankings": [dict(r) for r in self.rankings],
            "server_time": float(self.server_time),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClusterStatus:
        if not isinstance(data, Mapping):
            raise ValidationError("ClusterStatus payload must be a mapping")
        raw_nodes = data.get("nodes", [])
        raw_queues = data.get("queues", [])
        raw_jobs = data.get("jobs", [])
        raw_rankings = data.get("rankings", [])
        if not isinstance(raw_nodes, (list, tuple)):
            raise ValidationError("ClusterStatus.nodes must be a list")
        if not isinstance(raw_queues, (list, tuple)):
            raise ValidationError("ClusterStatus.queues must be a list")
        if not isinstance(raw_jobs, (list, tuple)):
            raise ValidationError("ClusterStatus.jobs must be a list")
        if not isinstance(raw_rankings, (list, tuple)):
            raise ValidationError("ClusterStatus.rankings must be a list")
        rankings: list[dict[str, Any]] = []
        for r in raw_rankings:
            if not isinstance(r, Mapping):
                raise ValidationError("ClusterStatus.rankings entries must be mappings")
            rankings.append(dict(r))
        server_time = _wire_float(data.get("server_time", 0.0), "server_time")
        assert server_time is not None
        return cls(
            nodes=[
                n if isinstance(n, NodeRecord) else NodeRecord.from_dict(n)
                for n in raw_nodes
            ],
            queues=[
                q if isinstance(q, QueueConfig) else QueueConfig.from_dict(q)
                for q in raw_queues
            ],
            jobs=[
                j if isinstance(j, JobRecord) else JobRecord.from_dict(j)
                for j in raw_jobs
            ],
            rankings=rankings,
            server_time=server_time,
        )


# ---------------------------------------------------------------------------
# Frozen Client Protocol (Implemented by HttpCoordinatorClient & Test Mocks)
# ---------------------------------------------------------------------------


@runtime_checkable
class CoordinatorClient(Protocol):
    """Frozen client interface shared by agent.py (2B), cli.py (2C), and client.py (2A)."""

    def health(self) -> dict[str, Any]:
        """GET /v1/health."""
        ...

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        """GET /v1/status (strictly read-only)."""
        ...

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        """POST /v1/nodes/register."""
        ...

    def heartbeat_node(
        self,
        node_id: str,
        telemetry: NodeTelemetry,
    ) -> NodeRecord:
        """POST /v1/nodes/{node_id}/heartbeat."""
        ...

    def list_nodes(self) -> list[NodeRecord]:
        """GET /v1/nodes."""
        ...

    def update_node(
        self,
        node_id: str,
        updates: dict[str, Any],
    ) -> NodeRecord:
        """PATCH /v1/nodes/{node_id}."""
        ...

    def list_queues(self) -> list[QueueConfig]:
        """GET /v1/queues."""
        ...

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        """PUT /v1/queues/{name}."""
        ...

    def update_queue(
        self,
        name: str,
        updates: dict[str, Any],
    ) -> QueueConfig:
        """PATCH /v1/queues/{name}."""
        ...

    def submit_job(self, spec: JobSpec) -> JobRecord:
        """POST /v1/jobs."""
        ...

    def list_jobs(
        self,
        *,
        state: str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        """GET /v1/jobs (strictly read-only)."""
        ...

    def get_job(self, job_id: str) -> JobRecord:
        """GET /v1/jobs/{job_id}."""
        ...

    def tune_job(
        self,
        job_id: str,
        updates: dict[str, Any],
    ) -> JobRecord:
        """PATCH /v1/jobs/{job_id}."""
        ...

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str | None = None,
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/cancel."""
        ...

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        """POST /v1/jobs/claim."""
        ...

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
    ) -> LeaseHeartbeatResult:
        """POST /v1/jobs/{job_id}/heartbeat."""
        ...

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/release."""
        ...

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
        ...

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        """POST /v1/jobs/{job_id}/logs."""
        ...

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = MAX_LOG_READ_LIMIT,
        wait_ms: int = 0,
    ) -> LogChunk:
        """GET /v1/jobs/{job_id}/logs?offset=...&limit=...&wait_ms=..."""
        ...

    def upload_bundle(
        self,
        data: bytes,
        *,
        sha256: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/bundles (bounded <= 20 MiB tar.gz)."""
        ...

    def download_bundle(self, bundle_id: str) -> bytes:
        """GET /v1/bundles/{bundle_id}."""
        ...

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
        ...

    def download_artifact(self, job_id: str, name: str) -> bytes:
        """GET /v1/jobs/{job_id}/artifacts/{name}."""
        ...
