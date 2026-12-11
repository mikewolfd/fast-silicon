"""HTTP/JSON coordinator daemon, bearer auth, byte-offset log hub, and background reaper.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from .models import (
    MAX_JOB_TAG_LENGTH,
    TERMINAL_JOB_STATES,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeTelemetry,
    OwnerConfig,
    QueueConfig,
    compute_code_fingerprint,
)
from .protocol import (
    API_VERSION,
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_OCTET_STREAM,
    DEFAULT_COORDINATOR_HOST,
    DEFAULT_COORDINATOR_PORT,
    DEFAULT_LEASE_TTL_SEC,
    HEADER_AUTHORIZATION,
    MAX_BUNDLE_BYTES,
    MAX_LOG_READ_LIMIT,
    ROUTE_GC,
    ROUTE_RESTART,
    AuthError,
    ClaimResult,
    ConflictError,
    FastWorkerError,
    GcRequest,
    GcResult,
    JobHeartbeatPayload,
    LeaseHeartbeatResult,
    LogChunk,
    NotFoundError,
    SubmitJobResult,
    ValidationError,
)
from .scheduler import BoPFAgedSJFPolicy, SchedulingPolicy
from .store import StateStore

_LOGGER = logging.getLogger("fast_worker.coordinator")

SERVICE_NAME = "fast-worker"

HEADER_NODE_ID = "X-Fast-Worker-Node"
HEADER_FENCING_TOKEN = "X-Fast-Worker-Fencing-Token"
HEADER_ARTIFACT_NAME = "X-Fast-Worker-Artifact-Name"
HEADER_SHA256 = "X-Fast-Worker-Sha256"

MAX_JSON_BODY_BYTES = 4 * 1024 * 1024
MAX_LOG_CHUNK_BYTES = 1 * 1024 * 1024
MAX_LOG_READ_CLAMP = 1 * 1024 * 1024
MAX_LOG_WAIT_MS = 30_000
_STREAM_CHUNK_BYTES = 65_536
_DRAIN_SMALL_BODY_LIMIT = 65_536
_SOCKET_TIMEOUT_SEC = 35.0

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_BUNDLE_ID_RE = re.compile(r"^[0-9a-f]{64}$")


class CoordinatorConfigError(ValidationError):
    """Invalid or unsafe coordinator configuration (e.g., non-loopback without token)."""

    error_code: str = "coordinator_config_error"


def is_loopback_host(host: str) -> bool:
    """Return True iff ``host`` is strictly loopback (localhost, 127.0.0.0/8, or ::1).

    Fails closed (returns False) for wildcard addresses (0.0.0.0, ::), LAN/overlay IPs,
    non-localhost hostnames, and malformed strings.
    """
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


def _strip_ipv6_brackets(host: str) -> str:
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned[1:-1].strip()
    return cleaned


def _format_http_url(host: str, port: int) -> str:
    bare = _strip_ipv6_brackets(host)
    if ":" in bare:
        return f"http://[{bare}]:{port}"
    return f"http://{bare}:{port}"


def _daemon_client_url(bind_host: str, port: int) -> str:
    """Return a client-routable URL for ``daemon.json`` (rewriting wildcard bind hosts)."""
    bare = _strip_ipv6_brackets(bind_host)
    if bare == "0.0.0.0":
        return _format_http_url("127.0.0.1", port)
    if bare in ("::", "0:0:0:0:0:0:0:0"):
        return _format_http_url("::1", port)
    return _format_http_url(bind_host, port)


def _canonical_path(path: str | Path) -> Path:
    return Path(os.path.realpath(str(Path(path).expanduser())))


def _validate_segment(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field_name} must be a non-empty safe identifier")
    if value in (".", "..") or not _SAFE_SEGMENT_RE.fullmatch(value):
        raise ValidationError(
            f"invalid {field_name} {value!r}; expected 1..128 chars from [A-Za-z0-9._-]"
        )
    return value


def _validate_bundle_id(value: Any) -> str:
    if not isinstance(value, str) or not _BUNDLE_ID_RE.fullmatch(value):
        raise ValidationError("bundle_id must be a 64-character lowercase hex sha256")
    return value


def _parse_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} must be an integer")
        try:
            return int(stripped, 10)
        except ValueError as exc:
            raise ValidationError(f"{field_name} must be an integer") from exc
    raise ValidationError(f"{field_name} must be an integer")


def _parse_query_bool(params: dict[str, list[str]], key: str, default: bool) -> bool:
    values = params.get(key)
    if not values:
        return default
    raw = values[-1].strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValidationError(f"query parameter {key!r} must be a boolean (0/1/true/false)")


def _parse_query_int(params: dict[str, list[str]], key: str, default: int) -> int:
    values = params.get(key)
    if not values:
        return default
    raw = values[-1].strip()
    try:
        return int(raw, 10)
    except ValueError as exc:
        raise ValidationError(f"query parameter {key!r} must be an integer") from exc


def _parse_query_tag(params: dict[str, list[str]]) -> str | None:
    raw_tag = params.get("tag", [None])[-1]
    if raw_tag is None:
        return None
    cleaned = raw_tag.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_JOB_TAG_LENGTH or any(
        ord(ch) < 32 or ord(ch) == 127 for ch in cleaned
    ):
        raise ValidationError("invalid tag filter")
    return cleaned


def _atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically create/replace ``path`` with strict permissions via O_CREAT|O_EXCL + os.replace."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = parent / tmp_name
    fd: int | None = None
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        os.fchmod(fd, mode)
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write during atomic file creation")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _trim_incomplete_utf8(raw: bytes, *, allow_empty: bool = False) -> bytes:
    """Trim up to 3 trailing bytes if they form an incomplete multi-byte UTF-8 sequence."""
    n = len(raw)
    if n == 0:
        return raw

    # Count trailing UTF-8 continuation bytes (10xxxxxx), at most 3.
    cont = 0
    while cont < 3 and cont < n and 0x80 <= raw[n - 1 - cont] <= 0xBF:
        cont += 1

    lead_idx = n - 1 - cont
    if lead_idx < 0:
        return b"" if allow_empty else raw

    lead = raw[lead_idx]
    if 0xC2 <= lead <= 0xDF:
        expected = 2
    elif 0xE0 <= lead <= 0xEF:
        expected = 3
    elif 0xF0 <= lead <= 0xF4:
        expected = 4
    else:
        return raw

    if (1 + cont) < expected:
        if lead_idx == 0 and not allow_empty:
            return raw
        return raw[:lead_idx]
    return raw


def _is_finite_positive(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _is_finite_nonneg(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


@dataclass(frozen=True)
class CoordinatorConfig:
    """Configuration for ``CoordinatorServer``."""

    state_dir: Path
    bind_host: str = DEFAULT_COORDINATOR_HOST
    port: int = DEFAULT_COORDINATOR_PORT
    db_path: Path | None = None
    token: str | None = None
    token_path: Path | None = None
    write_daemon_json: bool = True
    max_job_log_bytes: int = 50 * 1024 * 1024
    max_total_log_mib: float = 1024.0
    retention_days: float = 14.0
    max_bundle_bytes: int = MAX_BUNDLE_BYTES
    max_artifact_bytes: int = MAX_BUNDLE_BYTES
    reap_interval_sec: float = 2.0
    node_stale_sec: float = 15.0
    gc_interval_sec: float = 60.0

    def __post_init__(self) -> None:
        if isinstance(self.state_dir, str):
            object.__setattr__(self, "state_dir", Path(self.state_dir))
        if isinstance(self.db_path, str):
            object.__setattr__(self, "db_path", Path(self.db_path))
        if isinstance(self.token_path, str):
            object.__setattr__(self, "token_path", Path(self.token_path))


class _JobLogState:
    __slots__ = ("cond", "refs")

    def __init__(self) -> None:
        self.cond = threading.Condition(threading.Lock())
        self.refs: int = 0


class _LogHub:
    """UTF-8 boundary-safe, byte-offset job log store with Condition long-poll wakeups.

    Stores a single ``logs/<job_id>.log`` file per job to align 100% with
    ``StateStore.gc_completed_artifacts``.
    """

    def __init__(self, logs_dir: Path, max_job_log_bytes: int) -> None:
        self._logs_dir = logs_dir
        self._max_job_log_bytes = max(1, int(max_job_log_bytes))
        self._marker = (
            f"\n[fast-worker] log truncated at {self._max_job_log_bytes} bytes\n"
        ).encode("utf-8")
        self._hub_lock = threading.Lock()
        self._states: dict[str, _JobLogState] = {}

    def _acquire_state(self, job_id: str) -> _JobLogState:
        with self._hub_lock:
            state = self._states.get(job_id)
            if state is None:
                state = _JobLogState()
                self._states[job_id] = state
            state.refs += 1
            return state

    def _release_state(self, job_id: str, state: _JobLogState) -> None:
        with self._hub_lock:
            state.refs -= 1
            if state.refs == 0 and self._states.get(job_id) is state:
                del self._states[job_id]

    def _log_path(self, job_id: str) -> Path:
        return self._logs_dir / f"{job_id}.log"

    @staticmethod
    def _append_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write appending job log")
                written += n
        finally:
            os.close(fd)

    @staticmethod
    def _file_size(path: Path) -> int:
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    def append(self, job_id: str, chunk: bytes) -> dict[str, Any]:
        """Append bytes to ``logs/<job_id>.log`` with per-job cap and wake all readers."""
        state = self._acquire_state(job_id)
        path = self._log_path(job_id)
        try:
            with state.cond:
                cur_size = self._file_size(path)
                if cur_size > self._max_job_log_bytes:
                    state.cond.notify_all()
                    return {"ok": True, "next_offset": cur_size, "truncated": True}

                if cur_size == self._max_job_log_bytes:
                    if len(chunk) > 0:
                        self._append_bytes(path, self._marker)
                        new_size = cur_size + len(self._marker)
                        state.cond.notify_all()
                        return {"ok": True, "next_offset": new_size, "truncated": True}
                    return {"ok": True, "next_offset": cur_size, "truncated": False}

                remaining = self._max_job_log_bytes - cur_size
                if len(chunk) <= remaining:
                    if chunk:
                        self._append_bytes(path, chunk)
                        new_size = cur_size + len(chunk)
                    else:
                        new_size = cur_size
                    state.cond.notify_all()
                    return {"ok": True, "next_offset": new_size, "truncated": False}

                # Exceeds per-job cap for the first time: write UTF-8-clean prefix + single marker.
                prefix = _trim_incomplete_utf8(chunk[:remaining], allow_empty=True)
                payload = prefix + self._marker
                self._append_bytes(path, payload)
                new_size = cur_size + len(payload)
                state.cond.notify_all()
                return {"ok": True, "next_offset": new_size, "truncated": True}
        finally:
            self._release_state(job_id, state)

    def read_chunk(
        self,
        job_id: str,
        *,
        offset: int,
        limit: int,
        wait_ms: int,
        is_terminal_fn: Callable[[], bool],
        shutdown_event: threading.Event,
    ) -> LogChunk:
        """Read a UTF-8 boundary-safe log chunk, long-polling up to ``wait_ms``."""
        clamped_offset = max(0, int(offset))
        clamped_limit = max(1, min(int(limit), MAX_LOG_READ_CLAMP))
        clamped_wait_ms = max(0, min(int(wait_ms), MAX_LOG_WAIT_MS))

        if shutdown_event.is_set():
            return LogChunk(
                offset=clamped_offset,
                next_offset=clamped_offset,
                data="",
                eof=False,
                truncated=False,
            )

        state = self._acquire_state(job_id)
        path = self._log_path(job_id)
        deadline = time.monotonic() + (clamped_wait_ms / 1000.0)
        min_size = clamped_offset

        try:
            with state.cond:
                while True:
                    if shutdown_event.is_set():
                        return LogChunk(
                            offset=clamped_offset,
                            next_offset=clamped_offset,
                            data="",
                            eof=False,
                            truncated=False,
                        )

                    # Check terminal BEFORE stat/read so final bytes flushed before
                    # complete_job are never missed when computing eof.
                    terminal = is_terminal_fn()
                    if shutdown_event.is_set():
                        return LogChunk(
                            offset=clamped_offset,
                            next_offset=clamped_offset,
                            data="",
                            eof=False,
                            truncated=False,
                        )

                    file_size = self._file_size(path)
                    is_truncated = file_size > self._max_job_log_bytes

                    if file_size > min_size or (terminal and clamped_offset < file_size):
                        try:
                            with open(path, "rb") as fh:
                                fh.seek(clamped_offset)
                                raw = fh.read(clamped_limit)
                        except FileNotFoundError:
                            return LogChunk(
                                offset=clamped_offset,
                                next_offset=clamped_offset,
                                data="",
                                eof=terminal,
                                truncated=False,
                            )

                        if not raw:
                            if terminal:
                                return LogChunk(
                                    offset=clamped_offset,
                                    next_offset=clamped_offset,
                                    data="",
                                    eof=True,
                                    truncated=False,
                                )
                            remaining = deadline - time.monotonic()
                            if not shutdown_event.is_set() and remaining > 0.0:
                                min_size = file_size
                                state.cond.wait(timeout=min(remaining, 0.25))
                                continue
                            return LogChunk(
                                offset=clamped_offset,
                                next_offset=clamped_offset,
                                data="",
                                eof=False,
                                truncated=is_truncated,
                            )

                        more_may_follow = (clamped_offset + len(raw) < file_size) or (not terminal)
                        if more_may_follow:
                            allow_empty = (clamped_offset + len(raw) == file_size) and (not terminal)
                            trimmed = _trim_incomplete_utf8(raw, allow_empty=allow_empty)
                        else:
                            trimmed = raw

                        if trimmed or terminal:
                            next_offset = clamped_offset + len(trimmed)
                            text = trimmed.decode("utf-8", errors="replace")
                            eof = terminal and (next_offset >= file_size)
                            return LogChunk(
                                offset=clamped_offset,
                                next_offset=next_offset,
                                data=text,
                                eof=eof,
                                truncated=is_truncated,
                            )

                        remaining = deadline - time.monotonic()
                        if not shutdown_event.is_set() and remaining > 0.0:
                            min_size = file_size
                            state.cond.wait(timeout=min(remaining, 0.25))
                            continue

                        return LogChunk(
                            offset=clamped_offset,
                            next_offset=clamped_offset,
                            data="",
                            eof=False,
                            truncated=is_truncated,
                        )

                    if terminal:
                        return LogChunk(
                            offset=clamped_offset,
                            next_offset=clamped_offset,
                            data="",
                            eof=True,
                            truncated=is_truncated,
                        )

                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return LogChunk(
                            offset=clamped_offset,
                            next_offset=clamped_offset,
                            data="",
                            eof=False,
                            truncated=is_truncated,
                        )

                    state.cond.wait(timeout=min(remaining, 0.25))
        finally:
            self._release_state(job_id, state)

    def notify_job(self, job_id: str) -> None:
        with self._hub_lock:
            state = self._states.get(job_id)
        if state is not None:
            with state.cond:
                state.cond.notify_all()

    def notify_all(self) -> None:
        with self._hub_lock:
            states = list(self._states.values())
        for state in states:
            with state.cond:
                state.cond.notify_all()


class _FastWorkerHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server tuned for concurrent bursts and <1s clean shutdown."""

    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        coordinator: CoordinatorServer,
    ) -> None:
        self.coordinator = coordinator
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        else:
            self.address_family = socket.AF_INET
        super().__init__(server_address, handler_cls)

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc_value, _ = _sys_exc_info()
        if isinstance(exc_value, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            _LOGGER.debug("Ignoring client disconnect from %s: %s", client_address, exc_value)
            return
        _LOGGER.exception("Unhandled error servicing request from %s", client_address)


def _sys_exc_info() -> tuple[Any, Any, Any]:
    import sys

    return sys.exc_info()


class _CoordinatorRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 JSON & binary request dispatcher for fast-worker coordinator."""

    protocol_version = "HTTP/1.1"
    server: _FastWorkerHTTPServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(_SOCKET_TIMEOUT_SEC)

    def log_message(self, format: str, *args: Any) -> None:
        _LOGGER.debug("http %s - " + format, self.address_string(), *args)

    # ------------------------------------------------------------------
    # HTTP Verb Entrypoints
    # ------------------------------------------------------------------

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    # ------------------------------------------------------------------
    # Auth, Parsing, and Response Helpers
    # ------------------------------------------------------------------

    def _check_bearer_auth(self, *, allow_unauth: bool = False) -> bool:
        """Constant-time bearer auth check on ``Authorization`` header only.

        Returns True iff authenticated; False when ``allow_unauth=True`` and header
        is absent. Raises ``AuthError`` on missing (when required) or invalid token.
        """
        raw_header = self.headers.get(HEADER_AUTHORIZATION)
        if raw_header is None:
            if allow_unauth:
                return False
            raise AuthError("Missing Authorization bearer token")

        if not raw_header.startswith("Bearer "):
            raise AuthError("Invalid Authorization header; expected Bearer token")

        provided = raw_header[7:]
        expected = self.server.coordinator.token
        if not provided or not hmac.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        ):
            raise AuthError("Invalid bearer token")
        return True

    def _parse_content_length(self, *, required: bool) -> int | None:
        all_values = self.headers.get_all("Content-Length") or []
        if len(all_values) > 1:
            raise ValidationError("Duplicate Content-Length headers are not allowed")
        if not all_values:
            if required:
                raise FastWorkerError(
                    "Content-Length header is required",
                    status_code=411,
                    error_code="length_required",
                )
            return None
        stripped = all_values[0].strip()
        if not stripped or not stripped.isascii() or not stripped.isdigit():
            raise ValidationError("Invalid Content-Length header")
        return int(stripped, 10)

    def _read_exact_body(self, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            part = self.rfile.read(min(_STREAM_CHUNK_BYTES, remaining))
            if not part:
                raise ValidationError("Incomplete request body")
            chunks.append(part)
            remaining -= len(part)
        self._body_consumed = True
        return b"".join(chunks)

    def _read_json_body(
        self,
        *,
        allow_empty: bool = False,
        max_bytes: int = MAX_JSON_BODY_BYTES,
    ) -> dict[str, Any]:
        length = self._parse_content_length(required=False)
        if length is None or length == 0:
            self._body_consumed = True
            if allow_empty:
                return {}
            raise ValidationError("Request body must be a JSON object")
        if length > max_bytes:
            self._body_consumed = False
            raise FastWorkerError(
                f"JSON body exceeds limit of {max_bytes} bytes",
                status_code=413,
                error_code="payload_too_large",
            )
        raw = self._read_exact_body(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Request body must be valid UTF-8") from exc
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValidationError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValidationError("Request body must be a JSON object")
        return parsed

    def _stream_body_to_temp_file(
        self,
        dest_dir: Path,
        prefix: str,
        max_bytes: int,
    ) -> tuple[Path, str, int]:
        length = self._parse_content_length(required=True)
        assert length is not None
        if length > max_bytes:
            self._body_consumed = False
            raise FastWorkerError(
                f"Upload exceeds limit of {max_bytes} bytes",
                status_code=413,
                error_code="payload_too_large",
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_dir / f".{prefix}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        hasher = hashlib.sha256()
        total = 0
        fd: int | None = None
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.fchmod(fd, 0o600)
            remaining = length
            while remaining > 0:
                part = self.rfile.read(min(_STREAM_CHUNK_BYTES, remaining))
                if not part:
                    raise ValidationError("Incomplete request body")
                total += len(part)
                if total > max_bytes:
                    raise FastWorkerError(
                        f"Upload exceeds limit of {max_bytes} bytes",
                        status_code=413,
                        error_code="payload_too_large",
                    )
                hasher.update(part)
                view = memoryview(part)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write streaming upload")
                    written += n
                remaining -= len(part)
            self._body_consumed = True
            os.fsync(fd)
            os.close(fd)
            fd = None
            return tmp_path, hasher.hexdigest(), total
        except BaseException:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _drain_small_unread_body(self) -> None:
        if getattr(self, "_body_consumed", False):
            return
        all_values = self.headers.get_all("Content-Length") or []
        if len(all_values) != 1:
            return
        stripped = all_values[0].strip()
        if not stripped or not stripped.isascii() or not stripped.isdigit():
            return
        length = int(stripped, 10)
        if 0 < length <= _DRAIN_SMALL_BODY_LIMIT:
            try:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self._body_consumed = True
            except OSError:
                pass

    def _send_json(
        self,
        status_code: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
        half_close: bool = False,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.close_connection = True
        self.send_response(status_code)
        self.send_header("Content-Type", f"{CONTENT_TYPE_JSON}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        if half_close:
            try:
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _send_file(self, path: Path) -> None:
        try:
            st = path.stat()
            if not path.is_file():
                raise NotFoundError("Requested file not found")
            size = st.st_size
            fh = open(path, "rb")
        except FileNotFoundError as exc:
            raise NotFoundError("Requested file not found") from exc

        try:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_OCTET_STREAM)
            self.send_header("Content-Length", str(size))
            self.send_header("Connection", "close")
            self.end_headers()
            remaining = size
            while remaining > 0:
                chunk = fh.read(min(_STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
            self.wfile.flush()
        finally:
            fh.close()

    def _send_error_response(self, exc: FastWorkerError) -> None:
        self._drain_small_unread_body()
        extra: dict[str, str] = {}
        if exc.status_code == 401:
            extra["WWW-Authenticate"] = "Bearer"
        half_close = not getattr(self, "_body_consumed", False)
        self._send_json(
            exc.status_code,
            exc.to_payload(),
            extra_headers=extra or None,
            half_close=half_close,
        )

    # ------------------------------------------------------------------
    # Route Dispatcher
    # ------------------------------------------------------------------

    def _dispatch(self, method: str) -> None:
        self._body_consumed = False
        try:
            if "\x00" in self.path or "\\" in self.path:
                raise ValidationError("Invalid characters in request path")

            parsed = urlsplit(self.path)
            raw_path = parsed.path
            raw_parts = [p for p in raw_path.split("/") if p]
            if any(part in (".", "..") for part in raw_parts):
                raise ValidationError("Dot segments are not allowed in request path")

            # Route /v1/health and /healthz before mandatory bearer check (supports minimal unauth liveness).
            if raw_parts in (["v1", "health"], ["healthz"]):
                if method != "GET":
                    self._check_bearer_auth(allow_unauth=False)
                    raise FastWorkerError(
                        f"Method {method} not allowed",
                        status_code=405,
                        error_code="method_not_allowed",
                    )
                self._handle_health(is_healthz=(raw_parts == ["healthz"]))
                return

            # All other routes require valid constant-time bearer authentication.
            self._check_bearer_auth(allow_unauth=False)

            query = parse_qs(parsed.query, keep_blank_values=True)
            self._route_authenticated(method, raw_parts, query)
        except FastWorkerError as exc:
            self._send_error_response(exc)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            _LOGGER.debug("Client disconnected during %s %s", method, self.path)
        except Exception:
            _LOGGER.exception("Internal error handling %s %s", method, self.path)
            try:
                self._send_error_response(
                    FastWorkerError("Internal server error", status_code=500, error_code="internal_error")
                )
            except OSError:
                pass

    def _route_authenticated(
        self,
        method: str,
        parts: list[str],
        query: dict[str, list[str]],
    ) -> None:
        if not parts or parts[0] != "v1":
            raise NotFoundError("Route not found")

        n = len(parts)
        section = parts[1] if n >= 2 else ""

        # /v1/status
        if section == "status" and n == 2:
            if method != "GET":
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            self._handle_status(query)
            return

        # /v1/gc
        if f"/{parts[0]}/{section}" == ROUTE_GC and n == 2:
            if method != "POST":
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            self._handle_gc()
            return

        # /v1/restart
        if f"/{parts[0]}/{section}" == ROUTE_RESTART and n == 2:
            if method != "POST":
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            self._handle_restart()
            return

        # /v1/nodes...
        if section == "nodes":
            if n == 2:
                if method != "GET":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                self._handle_list_nodes()
                return
            if n == 3:
                seg = unquote(parts[2])
                if seg == "register" and method == "POST":
                    self._handle_register_node()
                    return
                if method == "PATCH":
                    self._handle_update_node(_validate_segment(seg, "node_id"))
                    return
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            if n == 4 and unquote(parts[3]) == "heartbeat":
                if method != "POST":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                self._handle_heartbeat_node(_validate_segment(unquote(parts[2]), "node_id"))
                return
            raise NotFoundError("Route not found")

        # /v1/queues...
        if section == "queues":
            if n == 2:
                if method != "GET":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                self._handle_list_queues()
                return
            if n == 3:
                q_name = _validate_segment(unquote(parts[2]), "queue")
                if method == "PUT":
                    self._handle_upsert_queue(q_name)
                    return
                if method == "PATCH":
                    self._handle_update_queue(q_name)
                    return
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            raise NotFoundError("Route not found")

        # /v1/owners...
        if section == "owners":
            if n == 2:
                if method != "GET":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                self._handle_list_owners()
                return
            if n == 3:
                owner_name = _validate_segment(unquote(parts[2]), "owner")
                if method in ("PATCH", "PUT"):
                    self._handle_update_owner(owner_name)
                    return
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            raise NotFoundError("Route not found")

        # /v1/jobs...
        if section == "jobs":
            if n == 2:
                if method == "POST":
                    self._handle_submit_job()
                    return
                if method == "GET":
                    self._handle_list_jobs(query)
                    return
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            if n == 3:
                seg = unquote(parts[2])
                if seg == "claim" and method == "POST":
                    self._handle_claim_job()
                    return
                job_id = _validate_segment(seg, "job_id")
                if method == "GET":
                    self._handle_get_job(job_id)
                    return
                if method == "PATCH":
                    self._handle_tune_job(job_id)
                    return
                raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
            if n == 4:
                job_id = _validate_segment(unquote(parts[2]), "job_id")
                action = unquote(parts[3])
                if action == "cancel":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_cancel_job(job_id)
                    return
                if action == "preempt":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_preempt_job(job_id)
                    return
                if action == "heartbeat":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_heartbeat_job(job_id)
                    return
                if action == "release":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_release_job(job_id)
                    return
                if action == "complete":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_complete_job(job_id)
                    return
                if action == "logs":
                    if method == "POST":
                        self._handle_append_job_logs(job_id)
                        return
                    if method == "GET":
                        self._handle_read_job_logs(job_id, query)
                        return
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                if action == "artifacts":
                    if method != "POST":
                        raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                    self._handle_upload_artifact(job_id)
                    return
                raise NotFoundError("Route not found")
            if n == 5 and unquote(parts[3]) == "artifacts":
                if method != "GET":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                job_id = _validate_segment(unquote(parts[2]), "job_id")
                name = _validate_segment(unquote(parts[4]), "artifact_name")
                self._handle_download_artifact(job_id, name)
                return
            raise NotFoundError("Route not found")

        # /v1/bundles...
        if section == "bundles":
            if n == 2:
                if method != "POST":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                self._handle_upload_bundle()
                return
            if n == 3:
                if method != "GET":
                    raise FastWorkerError("Method not allowed", status_code=405, error_code="method_not_allowed")
                bundle_id = _validate_bundle_id(unquote(parts[2]))
                self._handle_download_bundle(bundle_id)
                return
            raise NotFoundError("Route not found")

        raise NotFoundError("Route not found")

    # ------------------------------------------------------------------
    # Route Handlers
    # ------------------------------------------------------------------

    def _handle_health(self, *, is_healthz: bool = False) -> None:
        authenticated = self._check_bearer_auth(allow_unauth=True)
        coord = self.server.coordinator
        payload: dict[str, Any] = {
            "ok": True,
            "service": SERVICE_NAME,
            "api_version": API_VERSION,
        }
        if is_healthz:
            payload["code_fingerprint"] = coord.code_fingerprint
        if authenticated:
            payload["authenticated"] = True
            payload["pid"] = os.getpid()
            payload["instance_id"] = coord.instance_id
            payload["code_fingerprint"] = coord.code_fingerprint
            payload["uptime_sec"] = round(max(0.0, time.monotonic() - coord._started_mono), 3)
        self._send_json(200, payload)

    def _handle_status(self, query: dict[str, list[str]]) -> None:
        coord = self.server.coordinator
        include_why = _parse_query_bool(query, "include_why", False)
        include_terminal = _parse_query_bool(query, "include_terminal", False)
        limit = _parse_query_int(query, "limit", 100)
        if limit < 0:
            raise ValidationError("limit must be >= 0")
        raw_queue = query.get("queue", [None])[-1]
        queue_name = _validate_segment(raw_queue, "queue") if raw_queue else None
        tag = _parse_query_tag(query)

        restart_info = coord.restart_drain_info()
        status = coord.store.build_cluster_status(
            policy=coord._policy,
            include_why=include_why,
            include_terminal=include_terminal,
            queue=queue_name,
            tag=tag,
            limit=limit,
            pending_restart_when_idle=bool(restart_info["pending_restart_when_idle"]),
            restart_remaining_timeout_sec=restart_info["restart_remaining_timeout_sec"],
            restart_waiting_job_ids=restart_info["restart_waiting_job_ids"],
        )
        status.coordinator_code_fingerprint = coord.code_fingerprint
        status.pending_restart_when_idle = bool(restart_info["pending_restart_when_idle"])
        status.restart_remaining_timeout_sec = restart_info["restart_remaining_timeout_sec"]
        status.restart_waiting_job_ids = list(restart_info["restart_waiting_job_ids"])
        stale_sec = coord._config.node_stale_sec
        for node in status.nodes:
            if node.status == "online" and (status.server_time - node.last_heartbeat_at) > stale_sec:
                node.status = "stale"
        self._send_json(200, status.to_dict())

    def _handle_restart(self) -> None:
        body = self._read_json_body(allow_empty=True)
        raw_when_idle = body.get("when_idle", True)
        if not isinstance(raw_when_idle, bool):
            raise ValidationError("when_idle must be a boolean")
        raw_force = body.get("force", False)
        if not isinstance(raw_force, bool):
            raise ValidationError("force must be a boolean")
        raw_timeout = body.get("timeout_sec", 600.0)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(float(raw_timeout))
            or float(raw_timeout) < 0.0
        ):
            raise ValidationError("timeout_sec must be a finite number >= 0")
        result = self.server.coordinator.request_restart(
            when_idle=raw_when_idle,
            timeout_sec=float(raw_timeout),
            force=raw_force,
        )
        self._send_json(200, result)

    def _handle_gc(self) -> None:
        body = self._read_json_body(allow_empty=True)
        req = GcRequest.from_dict(body)
        coord = self.server.coordinator
        raw_res = coord.store.gc_terminal_jobs(
            req.older_than_sec,
            state_dir=coord._state_dir,
            dry_run=req.dry_run,
        )
        result = GcResult.from_dict(raw_res)
        self._send_json(200, result.to_dict())

    def _handle_register_node(self) -> None:
        body = self._read_json_body()
        node_id = _validate_segment(body.get("node_id"), "node_id")
        if "caps" not in body or not isinstance(body["caps"], Mapping):
            raise ValidationError("register_node requires a 'caps' mapping")
        caps = NodeCapabilities.from_dict(body["caps"])
        cfg = NodeConfig.from_dict(body["config"]) if body.get("config") is not None else None
        tel = (
            NodeTelemetry.from_dict(body["telemetry"])
            if body.get("telemetry") is not None
            else None
        )
        record = self.server.coordinator.store.register_node(
            node_id,
            caps,
            config=cfg,
            telemetry=tel,
        )
        self._send_json(200, record.to_dict())

    def _handle_heartbeat_node(self, node_id: str) -> None:
        body = self._read_json_body()
        telemetry = NodeTelemetry.from_dict(body)
        record = self.server.coordinator.store.heartbeat_node(node_id, telemetry)
        self._send_json(200, record.to_dict())

    def _handle_list_nodes(self) -> None:
        coord = self.server.coordinator
        nodes = coord.store.list_nodes(stale_after_sec=coord._config.node_stale_sec)
        self._send_json(200, {"nodes": [n.to_dict() for n in nodes]})

    def _handle_update_node(self, node_id: str) -> None:
        body = self._read_json_body()
        record = self.server.coordinator.store.update_node_config(node_id, body)
        self._send_json(200, record.to_dict())

    def _handle_list_queues(self) -> None:
        queues = self.server.coordinator.store.list_queues()
        self._send_json(200, {"queues": [q.to_dict() for q in queues]})

    def _handle_upsert_queue(self, name: str) -> None:
        body = self._read_json_body()
        merged = dict(body)
        merged["name"] = name
        cfg = QueueConfig.from_dict(merged)
        result = self.server.coordinator.store.upsert_queue(cfg)
        self._send_json(200, result.to_dict())

    def _handle_update_queue(self, name: str) -> None:
        body = self._read_json_body()
        result = self.server.coordinator.store.update_queue(name, body)
        self._send_json(200, result.to_dict())

    def _handle_submit_job(self) -> None:
        coord = self.server.coordinator
        body = self._read_json_body()
        spec = JobSpec.from_dict(body)
        spec.validate()
        _validate_segment(spec.queue, "queue")

        if spec.sync_mode == "bundle":
            if not spec.bundle_id:
                raise ValidationError("bundle_id is required when sync_mode='bundle'")
            bundle_id = _validate_bundle_id(spec.bundle_id)
            coord.store.get_bundle(bundle_id)
            bundle_file = coord._bundles_dir / f"{bundle_id}.tar.gz"
            if not bundle_file.is_file():
                raise NotFoundError(f"bundle {bundle_id!r} missing from storage")

        job, deduped = coord.store.submit_job_with_dedupe(spec)
        result = SubmitJobResult(job=job, deduped=deduped)
        self._send_json(200 if deduped else 201, result.to_dict())

    def _handle_list_jobs(self, query: dict[str, list[str]]) -> None:
        raw_state = query.get("state", [None])[-1]
        state: JobState | None = None
        if raw_state:
            try:
                state = JobState(raw_state)
            except ValueError as exc:
                raise ValidationError(f"invalid job state {raw_state!r}") from exc

        raw_queue = query.get("queue", [None])[-1]
        queue_name = _validate_segment(raw_queue, "queue") if raw_queue else None

        raw_node = query.get("node_id", [None])[-1]
        node_id = _validate_segment(raw_node, "node_id") if raw_node else None

        raw_group = query.get("group", [None])[-1]
        group = raw_group if raw_group else None
        tag = _parse_query_tag(query)

        include_terminal = _parse_query_bool(query, "include_terminal", True)
        limit = _parse_query_int(query, "limit", 100)
        if limit < 0:
            raise ValidationError("limit must be >= 0")

        jobs = self.server.coordinator.store.list_jobs(
            state=state,
            queue=queue_name,
            node_id=node_id,
            group=group,
            tag=tag,
            include_terminal=include_terminal,
            limit=limit,
        )
        self._send_json(200, {"jobs": [j.to_dict() for j in jobs]})

    def _handle_get_job(self, job_id: str) -> None:
        job = self.server.coordinator.store.get_job(job_id)
        self._send_json(200, job.to_dict())

    def _handle_tune_job(self, job_id: str) -> None:
        body = self._read_json_body()
        if "queue" in body and isinstance(body["queue"], str):
            _validate_segment(body["queue"], "queue")
        job = self.server.coordinator.store.tune_job(job_id, body)
        self._send_json(200, job.to_dict())

    def _handle_list_owners(self) -> None:
        owners = self.server.coordinator.store.list_owners()
        self._send_json(200, {"owners": [o.to_dict() for o in owners]})

    def _handle_update_owner(self, owner: str) -> None:
        body = self._read_json_body()
        cfg = self.server.coordinator.store.update_owner(owner, body)
        self._send_json(200, cfg.to_dict())

    def _handle_preempt_job(self, job_id: str) -> None:
        body = self._read_json_body(allow_empty=True)
        raw_requeue = body.get("requeue", True)
        if not isinstance(raw_requeue, bool):
            raise ValidationError("requeue must be a boolean")
        reason = body.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValidationError("reason must be a string or null")
        coord = self.server.coordinator
        job = coord.store.preempt_job(
            job_id,
            requeue=raw_requeue,
            reason=reason or "preempted_by:operator",
        )
        if job.state in TERMINAL_JOB_STATES:
            coord._log_hub.notify_all()
            coord._notify_job_state_change()
        self._send_json(200, job.to_dict())

    def _handle_cancel_job(self, job_id: str) -> None:
        body = self._read_json_body(allow_empty=True)
        reason = body.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValidationError("reason must be a string or null")
        coord = self.server.coordinator
        job = coord.store.cancel_job(job_id, reason=reason)
        if job.state in TERMINAL_JOB_STATES:
            coord._log_hub.notify_all()
            coord._notify_job_state_change()
        self._send_json(200, job.to_dict())

    def _handle_claim_job(self) -> None:
        coord = self.server.coordinator
        body = self._read_json_body()
        node_id = _validate_segment(body.get("node_id"), "node_id")
        lease_ttl_sec = body.get("lease_ttl_sec", DEFAULT_LEASE_TTL_SEC)
        raw_tel = body.get("telemetry")
        telemetry = NodeTelemetry.from_dict(raw_tel) if raw_tel is not None else None
        if coord.draining_for_restart:
            if telemetry is not None:
                try:
                    coord.store.heartbeat_node(node_id, telemetry)
                except Exception:
                    pass
            res = ClaimResult(
                job=None,
                needs_strict_drain=False,
                retry_after_sec=1.0,
                reason="coordinator_restarting",
            )
            self._send_json(200, res.to_dict())
            return
        result = coord.store.claim_next_job(
            node_id,
            lease_ttl_sec=lease_ttl_sec,
            policy=coord._policy,
            telemetry=telemetry,
        )
        self._send_json(200, result.to_dict())

    def _handle_heartbeat_job(self, job_id: str) -> None:
        body = self._read_json_body()
        hb = JobHeartbeatPayload.from_dict(body)
        node_id = _validate_segment(hb.node_id, "node_id")
        res = self.server.coordinator.store.renew_lease(
            job_id,
            node_id,
            hb.fencing_token,
            lease_ttl_sec=hb.lease_ttl_sec,
            last_output_at=hb.last_output_at,
            last_log_line=hb.last_log_line,
            phase=hb.phase,
            contended_midrun=hb.contended_midrun,
            paused_since=hb.paused_since,
            paused_sec=hb.paused_sec,
            paused_count=hb.paused_count,
        )
        payload = LeaseHeartbeatResult(
            abort=bool(res["abort"]),
            cancel_requested=bool(res["cancel_requested"]),
            preempt_requested=bool(res.get("preempt_requested", False)),
            preempted_by=res.get("preempted_by"),
            lease_expires_at=res["lease_expires_at"],
        )
        self._send_json(200, payload.to_dict())

    def _handle_release_job(self, job_id: str) -> None:
        body = self._read_json_body()
        node_id = _validate_segment(body.get("node_id"), "node_id")
        fencing_token = _parse_strict_int(body.get("fencing_token"), "fencing_token")
        reason = body.get("reason", "external_flock_busy")
        if not isinstance(reason, str):
            raise ValidationError("reason must be a string")
        coord = self.server.coordinator
        job = coord.store.release_claim(job_id, node_id, fencing_token, reason=reason)
        if job.state in TERMINAL_JOB_STATES:
            coord._log_hub.notify_all()
        coord._notify_job_state_change()
        self._send_json(200, job.to_dict())

    def _handle_complete_job(self, job_id: str) -> None:
        body = self._read_json_body()
        node_id = _validate_segment(body.get("node_id"), "node_id")
        fencing_token = _parse_strict_int(body.get("fencing_token"), "fencing_token")
        if "state" not in body or body["state"] is None:
            raise ValidationError("complete_job requires 'state'")
        state = body["state"]
        raw_exit = body.get("exit_code")
        exit_code = _parse_strict_int(raw_exit, "exit_code") if raw_exit is not None else None
        failure_reason = body.get("failure_reason")
        if failure_reason is not None and not isinstance(failure_reason, str):
            raise ValidationError("failure_reason must be a string or null")
        receipt = body.get("receipt")
        if receipt is not None and not isinstance(receipt, Mapping):
            raise ValidationError("receipt must be a mapping or null")
        raw_artifacts = body.get("artifact_ids")
        artifact_ids: list[str] | None = None
        if raw_artifacts is not None:
            if not isinstance(raw_artifacts, list) or not all(
                isinstance(a, str) and a.strip() for a in raw_artifacts
            ):
                raise ValidationError("artifact_ids must be a list of non-empty strings")
            artifact_ids = list(raw_artifacts)

        coord = self.server.coordinator
        job = coord.store.complete_job(
            job_id,
            node_id,
            fencing_token,
            state=state,
            exit_code=exit_code,
            failure_reason=failure_reason,
            receipt=dict(receipt) if receipt is not None else None,
            artifact_ids=artifact_ids,
        )
        if job.state in TERMINAL_JOB_STATES:
            coord._log_hub.notify_all()
        coord._notify_job_state_change()
        self._send_json(200, job.to_dict())

    def _handle_append_job_logs(self, job_id: str) -> None:
        coord = self.server.coordinator
        raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if raw_ct == CONTENT_TYPE_JSON:
            body = self._read_json_body(max_bytes=MAX_JSON_BODY_BYTES)
            node_id = _validate_segment(body.get("node_id"), "node_id")
            fencing_token = _parse_strict_int(body.get("fencing_token"), "fencing_token")
            raw_data = body.get("data")
            if not isinstance(raw_data, str):
                raise ValidationError("log 'data' field must be a string")
            chunk = raw_data.encode("utf-8")
            if len(chunk) > MAX_LOG_CHUNK_BYTES:
                raise FastWorkerError(
                    f"Log chunk exceeds limit of {MAX_LOG_CHUNK_BYTES} bytes",
                    status_code=413,
                    error_code="payload_too_large",
                )
            coord.store.verify_job_fencing(job_id, node_id, fencing_token)
        else:
            node_id = _validate_segment(self.headers.get(HEADER_NODE_ID), HEADER_NODE_ID)
            fencing_token = _parse_strict_int(
                self.headers.get(HEADER_FENCING_TOKEN), HEADER_FENCING_TOKEN
            )
            length = self._parse_content_length(required=True)
            assert length is not None
            if length > MAX_LOG_CHUNK_BYTES:
                self._body_consumed = False
                raise FastWorkerError(
                    f"Log chunk exceeds limit of {MAX_LOG_CHUNK_BYTES} bytes",
                    status_code=413,
                    error_code="payload_too_large",
                )
            coord.store.verify_job_fencing(job_id, node_id, fencing_token)
            chunk = self._read_exact_body(length) if length > 0 else b""

        res = coord._log_hub.append(job_id, chunk)
        self._send_json(200, res)

    def _handle_read_job_logs(self, job_id: str, query: dict[str, list[str]]) -> None:
        coord = self.server.coordinator
        coord.store.get_job(job_id)
        offset = _parse_query_int(query, "offset", 0)
        limit = _parse_query_int(query, "limit", MAX_LOG_READ_LIMIT)
        wait_ms = _parse_query_int(query, "wait_ms", 0)

        def _is_terminal() -> bool:
            if coord._shutdown_event.is_set():
                return False
            try:
                return coord.store.get_job(job_id).state in TERMINAL_JOB_STATES
            except NotFoundError:
                return True
            except (RuntimeError, sqlite3.ProgrammingError):
                if coord._shutdown_event.is_set():
                    return False
                raise

        chunk = coord._log_hub.read_chunk(
            job_id,
            offset=offset,
            limit=limit,
            wait_ms=wait_ms,
            is_terminal_fn=_is_terminal,
            shutdown_event=coord._shutdown_event,
        )
        self._send_json(200, chunk.to_dict())

    def _handle_upload_bundle(self) -> None:
        coord = self.server.coordinator
        expected_sha = self.headers.get(HEADER_SHA256)
        if expected_sha is not None:
            expected_sha = _validate_bundle_id(expected_sha.strip().lower())

        tmp_path, digest, size_bytes = self._stream_body_to_temp_file(
            coord._bundles_dir,
            "bundle",
            coord._config.max_bundle_bytes,
        )
        try:
            if expected_sha is not None and not hmac.compare_digest(digest, expected_sha):
                raise ValidationError("Uploaded bundle SHA-256 does not match X-Fast-Worker-Sha256")
            final_path = coord._bundles_dir / f"{digest}.tar.gz"
            os.replace(str(tmp_path), str(final_path))
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        coord.store.record_bundle(bundle_id=digest, sha256=digest, size_bytes=size_bytes)
        self._send_json(
            201,
            {
                "bundle_id": digest,
                "sha256": digest,
                "size_bytes": size_bytes,
            },
        )

    def _handle_download_bundle(self, bundle_id: str) -> None:
        coord = self.server.coordinator
        coord.store.get_bundle(bundle_id)
        target = coord._bundles_dir / f"{bundle_id}.tar.gz"
        real_root = os.path.realpath(str(coord._bundles_dir))
        real_target = os.path.realpath(str(target))
        if not real_target.startswith(real_root + os.sep) or not target.is_file():
            raise NotFoundError(f"bundle {bundle_id!r} not found")
        self._send_file(target)

    def _handle_upload_artifact(self, job_id: str) -> None:
        coord = self.server.coordinator
        node_id = _validate_segment(self.headers.get(HEADER_NODE_ID), HEADER_NODE_ID)
        fencing_token = _parse_strict_int(
            self.headers.get(HEADER_FENCING_TOKEN), HEADER_FENCING_TOKEN
        )
        name = _validate_segment(
            self.headers.get(HEADER_ARTIFACT_NAME), HEADER_ARTIFACT_NAME
        )

        # Pre-check Content-Length & fencing before streaming payload to disk.
        length = self._parse_content_length(required=True)
        assert length is not None
        if length > coord._config.max_artifact_bytes:
            self._body_consumed = False
            raise FastWorkerError(
                f"Artifact exceeds limit of {coord._config.max_artifact_bytes} bytes",
                status_code=413,
                error_code="payload_too_large",
            )
        coord.store.verify_job_fencing(job_id, node_id, fencing_token)

        job_art_dir = coord._artifacts_dir / job_id
        tmp_path, digest, size_bytes = self._stream_body_to_temp_file(
            job_art_dir,
            "artifact",
            coord._config.max_artifact_bytes,
        )
        try:
            os.chmod(job_art_dir, 0o700)
            coord.store.add_job_artifact(job_id, node_id, fencing_token, name)
            final_path = job_art_dir / name
            os.replace(str(tmp_path), str(final_path))
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        self._send_json(
            201,
            {
                "job_id": job_id,
                "name": name,
                "size_bytes": size_bytes,
                "sha256": digest,
            },
        )

    def _handle_download_artifact(self, job_id: str, name: str) -> None:
        coord = self.server.coordinator
        coord.store.get_job(job_id)
        job_art_dir = coord._artifacts_dir / job_id
        target = job_art_dir / name
        real_root = os.path.realpath(str(job_art_dir))
        real_target = os.path.realpath(str(target))
        if not real_target.startswith(real_root + os.sep) or not target.is_file():
            raise NotFoundError(f"artifact {name!r} for job {job_id!r} not found")
        self._send_file(target)


class CoordinatorServer:
    """HTTP/JSON coordinator server managing SQLite state, logs, bundles, and background reaping."""

    def __init__(
        self,
        config: CoordinatorConfig,
        *,
        policy: SchedulingPolicy | None = None,
    ) -> None:
        self._config = config
        self._policy: SchedulingPolicy = policy if policy is not None else BoPFAgedSJFPolicy()
        self._validate_config(config)

        self._state_dir: Path = _canonical_path(config.state_dir)
        self._db_path: Path = (
            _canonical_path(config.db_path)
            if config.db_path is not None
            else (self._state_dir / "queue.db")
        )
        self._logs_dir: Path = self._state_dir / "logs"
        self._artifacts_dir: Path = self._state_dir / "artifacts"
        self._bundles_dir: Path = self._state_dir / "bundles"

        self._bind_host: str = _strip_ipv6_brackets(config.bind_host)
        self._actual_port: int = int(config.port)
        self._instance_id: str = secrets.token_hex(16)
        self._code_fingerprint: str = compute_code_fingerprint()
        self._started_at: float = 0.0
        self._started_mono: float = 0.0

        self._token: str = config.token.strip() if isinstance(config.token, str) else ""
        if config.token is not None:
            self._token_path: Path | None = (
                _canonical_path(config.token_path) if config.token_path is not None else None
            )
        else:
            self._token_path = (
                _canonical_path(config.token_path)
                if config.token_path is not None
                else (self._state_dir / "token")
            )

        self._store: StateStore | None = None
        self._log_hub = _LogHub(self._logs_dir, config.max_job_log_bytes)
        self._httpd: _FastWorkerHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._maint_thread: threading.Thread | None = None
        self._shutdown_event = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._restart_cond = threading.Condition(self._lifecycle_lock)
        self._restart_event = threading.Event()
        self._draining_for_restart: bool = False
        self._restart_deadline_mono: float | None = None
        self._restart_requested: bool = False
        self._restart_force: bool = False
        self._started: bool = False
        self._closed: bool = False
        self._wrote_daemon_json: bool = False
        self._local_node_id: str | None = None

    @staticmethod
    def _validate_config(config: CoordinatorConfig) -> None:
        if not isinstance(config.bind_host, str) or not config.bind_host.strip():
            raise CoordinatorConfigError("bind_host must be a non-empty string")
        if (
            isinstance(config.port, bool)
            or not isinstance(config.port, int)
            or config.port < 0
            or config.port > 65535
        ):
            raise CoordinatorConfigError(f"port must be an integer in 0..65535, got {config.port!r}")

        if not is_loopback_host(config.bind_host):
            if not isinstance(config.token, str) or not config.token.strip():
                raise CoordinatorConfigError(
                    f"Refusing to bind non-loopback host {config.bind_host!r} without an "
                    "explicit non-empty bearer token"
                )
        elif config.token is not None:
            if not isinstance(config.token, str) or not config.token.strip():
                raise CoordinatorConfigError("token must be a non-empty string when explicitly provided")

        if isinstance(config.max_job_log_bytes, bool) or not isinstance(config.max_job_log_bytes, int) or config.max_job_log_bytes < 1:
            raise CoordinatorConfigError("max_job_log_bytes must be an integer >= 1")
        if not _is_finite_nonneg(config.max_total_log_mib):
            raise CoordinatorConfigError("max_total_log_mib must be a finite number >= 0")
        if not _is_finite_nonneg(config.retention_days):
            raise CoordinatorConfigError("retention_days must be a finite number >= 0")
        if isinstance(config.max_bundle_bytes, bool) or not isinstance(config.max_bundle_bytes, int) or config.max_bundle_bytes < 1:
            raise CoordinatorConfigError("max_bundle_bytes must be an integer >= 1")
        if isinstance(config.max_artifact_bytes, bool) or not isinstance(config.max_artifact_bytes, int) or config.max_artifact_bytes < 1:
            raise CoordinatorConfigError("max_artifact_bytes must be an integer >= 1")
        if not _is_finite_positive(config.reap_interval_sec):
            raise CoordinatorConfigError("reap_interval_sec must be a finite number > 0")
        if not _is_finite_positive(config.node_stale_sec):
            raise CoordinatorConfigError("node_stale_sec must be a finite number > 0")
        if not _is_finite_positive(config.gc_interval_sec):
            raise CoordinatorConfigError("gc_interval_sec must be a finite number > 0")

    def __enter__(self) -> CoordinatorServer:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()

    @property
    def url(self) -> str:
        return _format_http_url(self._bind_host, self._actual_port)

    @property
    def port(self) -> int:
        return self._actual_port

    @property
    def token(self) -> str:
        return self._token

    @property
    def token_path(self) -> Path | None:
        return self._token_path

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def code_fingerprint(self) -> str:
        return self._code_fingerprint

    @property
    def draining_for_restart(self) -> bool:
        with self._lifecycle_lock:
            return bool(self._draining_for_restart)

    def restart_drain_info(self) -> dict[str, Any]:
        """Return coordinator restart-drain metadata for ``GET /v1/status`` (fs-d0qz)."""
        with self._lifecycle_lock:
            draining = bool(self._draining_for_restart)
            deadline = self._restart_deadline_mono
        if not draining:
            return {
                "pending_restart_when_idle": False,
                "restart_remaining_timeout_sec": None,
                "restart_waiting_job_ids": [],
            }
        rem = (
            round(max(0.0, deadline - time.monotonic()), 1)
            if deadline is not None
            else None
        )
        waiting_ids: list[str] = []
        if self._store is not None:
            running = self._store.list_jobs(state=JobState.RUNNING, limit=1000)
            waiting_ids = sorted(j.job_id for j in running)
        return {
            "pending_restart_when_idle": True,
            "restart_remaining_timeout_sec": rem,
            "restart_waiting_job_ids": waiting_ids,
        }

    @property
    def restart_requested(self) -> bool:
        with self._lifecycle_lock:
            return bool(self._restart_requested)

    @property
    def restart_force(self) -> bool:
        with self._lifecycle_lock:
            return bool(self._restart_force)

    @property
    def restart_event(self) -> threading.Event:
        return self._restart_event

    def _notify_job_state_change(self) -> None:
        with self._restart_cond:
            self._restart_cond.notify_all()

    def request_restart(
        self,
        *,
        when_idle: bool = True,
        timeout_sec: float = 600.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Stop admitting new jobs, optionally wait for active jobs to finish, then signal restart (fs-bj2o)."""
        start_mono = time.monotonic()
        running = self.store.list_jobs(state=JobState.RUNNING, limit=1000)
        if not when_idle and not force and running:
            raise ConflictError(
                f"cannot restart while {len(running)} job(s) are running; "
                "pass --when-idle to wait for completion or --force to interrupt"
            )

        deadline = start_mono + max(0.0, float(timeout_sec)) if (when_idle and not force) else None
        with self._lifecycle_lock:
            self._draining_for_restart = True
            self._restart_deadline_mono = deadline

        if when_idle and not force:
            assert deadline is not None
            try:
                while True:
                    running = self.store.list_jobs(state=JobState.RUNNING, limit=1000)
                    if not running or self._shutdown_event.is_set():
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        with self._lifecycle_lock:
                            self._draining_for_restart = False
                            self._restart_deadline_mono = None
                        raise ConflictError(
                            f"timed out after {float(timeout_sec):.1f}s waiting for "
                            f"{len(running)} running job(s) to finish; running jobs were not interrupted"
                        )
                    with self._restart_cond:
                        self._restart_cond.wait(timeout=min(rem, 0.1))
            except BaseException:
                with self._lifecycle_lock:
                    if not self._restart_requested:
                        self._draining_for_restart = False
                        self._restart_deadline_mono = None
                raise

        waited_sec = round(max(0.0, time.monotonic() - start_mono), 3)
        with self._lifecycle_lock:
            self._restart_requested = True
            self._restart_force = bool(force)
            self._restart_deadline_mono = None
        timer = threading.Timer(0.05, self._restart_event.set)
        timer.daemon = True
        timer.start()
        return {
            "restarting": True,
            "when_idle": bool(when_idle),
            "force": bool(force),
            "waited_sec": waited_sec,
            "active_jobs": len(running),
            "pid": os.getpid(),
            "instance_id": self._instance_id,
            "code_fingerprint": self._code_fingerprint,
        }

    @property
    def store(self) -> StateStore:
        if self._store is None:
            raise RuntimeError("CoordinatorServer has not been started")
        return self._store

    def _resolve_or_create_token(self) -> None:
        if self._token:
            return
        if not is_loopback_host(self._config.bind_host):
            raise CoordinatorConfigError(
                f"Refusing to auto-generate bearer token for non-loopback host {self._config.bind_host!r}"
            )
        assert self._token_path is not None
        if self._token_path.exists():
            os.chmod(self._token_path, 0o600)
            existing = self._token_path.read_text(encoding="utf-8").strip()
            if existing:
                self._token = existing
                return
        generated = secrets.token_urlsafe(32)
        _atomic_write_bytes(self._token_path, (generated + "\n").encode("utf-8"), 0o600)
        self._token = generated

    def set_local_node_id(self, node_id: str | None) -> None:
        """Record the embedded local agent's ``node_id`` in ``daemon.json``."""
        cleaned = node_id.strip() if isinstance(node_id, str) and node_id.strip() else None
        with self._lifecycle_lock:
            self._local_node_id = cleaned
            if self._started and not self._closed and self._config.write_daemon_json:
                self._write_daemon_json()

    def _write_daemon_json(self) -> None:
        payload: dict[str, Any] = {
            "version": "1",
            "url": _daemon_client_url(self._bind_host, self._actual_port),
            "bind_host": self._bind_host,
            "port": self._actual_port,
            "pid": os.getpid(),
            "instance_id": self._instance_id,
            "code_fingerprint": self._code_fingerprint,
            "started_at": self._started_at,
            "token_path": str(self._token_path) if self._token_path is not None else None,
            "db_path": str(self._db_path),
        }
        if self._local_node_id is not None:
            payload["node_id"] = self._local_node_id
        data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(self._state_dir / "daemon.json", data, 0o600)
        self._wrote_daemon_json = True

    def _unlink_daemon_json_if_owned(self) -> None:
        if not self._wrote_daemon_json:
            return
        daemon_path = self._state_dir / "daemon.json"
        try:
            raw = daemon_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError):
            return
        if (
            isinstance(data, dict)
            and data.get("pid") == os.getpid()
            and data.get("instance_id") == self._instance_id
        ):
            try:
                daemon_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _maintenance_loop(self) -> None:
        next_gc_mono = time.monotonic() + self._config.gc_interval_sec
        while not self._shutdown_event.is_set():
            if self._shutdown_event.wait(timeout=self._config.reap_interval_sec):
                break
            try:
                reaped = self.store.reap_expired_leases(now=time.time())
                if reaped:
                    self._notify_job_state_change()
                if any(job.state in TERMINAL_JOB_STATES for job in reaped):
                    self._log_hub.notify_all()
            except Exception:
                if not self._shutdown_event.is_set():
                    _LOGGER.exception("Background lease reaper sweep failed")

            now_mono = time.monotonic()
            if now_mono >= next_gc_mono:
                next_gc_mono = now_mono + self._config.gc_interval_sec
                try:
                    self.run_disk_gc()
                except Exception:
                    if not self._shutdown_event.is_set():
                        _LOGGER.exception("Background disk GC sweep failed")

    def start(self) -> None:
        """Initialize storage, bind socket, start server/maintenance threads, write daemon.json."""
        with self._lifecycle_lock:
            if self._started:
                return
            if self._closed:
                raise RuntimeError("CoordinatorServer cannot be restarted after shutdown")

            # 1. Canonicalize state_dir & create storage layout with 0o700.
            self._state_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self._state_dir, 0o700)
            for subdir in (self._logs_dir, self._artifacts_dir, self._bundles_dir):
                subdir.mkdir(parents=True, exist_ok=True)
                os.chmod(subdir, 0o700)

            # 2. Fail-closed bind/token validation & loopback token resolution.
            self._validate_config(self._config)
            self._resolve_or_create_token()

            # 3. Open SQLite WAL StateStore.
            store = StateStore(self._db_path)
            httpd: _FastWorkerHTTPServer | None = None
            http_thread_started = False
            maint_thread_started = False
            try:
                # 4. Bind & listen strictly BEFORE writing daemon.json.
                httpd = _FastWorkerHTTPServer(
                    (self._bind_host, int(self._config.port)),
                    _CoordinatorRequestHandler,
                    self,
                )
                self._actual_port = int(httpd.server_address[1])
                self._store = store
                self._httpd = httpd
                self._started_at = time.time()
                self._started_mono = time.monotonic()
                self._shutdown_event.clear()

                # 5. Start HTTP serving thread and maintenance thread.
                http_thread = threading.Thread(
                    target=httpd.serve_forever,
                    kwargs={"poll_interval": 0.1},
                    name="fw-coord-http",
                    daemon=True,
                )
                self._http_thread = http_thread
                http_thread.start()
                http_thread_started = True

                maint_thread = threading.Thread(
                    target=self._maintenance_loop,
                    name="fw-coord-maint",
                    daemon=True,
                )
                self._maint_thread = maint_thread
                maint_thread.start()
                maint_thread_started = True

                # 6. Post-bind only: atomically write 0o600 daemon.json.
                if self._config.write_daemon_json:
                    self._write_daemon_json()

                self._started = True
            except BaseException:
                self._shutdown_event.set()
                self._log_hub.notify_all()
                if httpd is not None:
                    if http_thread_started:
                        try:
                            httpd.shutdown()
                        except Exception:
                            pass
                    try:
                        httpd.server_close()
                    except Exception:
                        pass
                if (
                    http_thread_started
                    and self._http_thread is not None
                    and self._http_thread.is_alive()
                ):
                    self._http_thread.join(timeout=1.0)
                if (
                    maint_thread_started
                    and self._maint_thread is not None
                    and self._maint_thread.is_alive()
                ):
                    self._maint_thread.join(timeout=1.0)
                self._unlink_daemon_json_if_owned()
                self._wrote_daemon_json = False
                self._http_thread = None
                self._maint_thread = None
                self._httpd = None
                store.close()
                self._store = None
                raise

    def serve_forever(self) -> None:
        """Start the coordinator and block until ``shutdown()`` or ``KeyboardInterrupt``."""
        self.start()
        try:
            while not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def run_disk_gc(self, *, now: float | None = None) -> dict[str, Any]:
        """Run soldered-flash disk GC via ``StateStore.gc_completed_artifacts``."""
        return self.store.gc_completed_artifacts(
            self._state_dir,
            max_total_mib=self._config.max_total_log_mib,
            retention_days=self._config.retention_days,
            now=now,
        )

    def shutdown(self) -> None:
        """Stop HTTP server, wake all log pollers, unlink owned daemon.json, close store (<1s)."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            was_started = self._started
            self._started = False
            httpd = self._httpd
            http_thread = self._http_thread
            maint_thread = self._maint_thread
            store = self._store

        # 1. Signal shutdown and immediately wake every active log long-poller.
        self._shutdown_event.set()
        self._log_hub.notify_all()

        # 2. Stop accepting new HTTP connections and close listening socket.
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass

        # 3. Join background threads with bounded timeout.
        if http_thread is not None and http_thread.is_alive():
            http_thread.join(timeout=1.0)
        if maint_thread is not None and maint_thread.is_alive():
            maint_thread.join(timeout=1.0)

        # 4. Guarded daemon.json unlink (only if pid & instance_id still match).
        if was_started:
            self._unlink_daemon_json_if_owned()

        # 5. Close StateStore SQLite connections.
        if store is not None:
            store.close()
            self._store = None
        self._httpd = None
        self._http_thread = None
        self._maint_thread = None


__all__ = [
    "CoordinatorConfig",
    "CoordinatorConfigError",
    "CoordinatorServer",
    "is_loopback_host",
]
