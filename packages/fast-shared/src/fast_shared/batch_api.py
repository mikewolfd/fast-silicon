"""Native OpenAI Batch + Files API (`/v1/files`, `/v1/batches`) and Anthropic Message Batches
API (`/v1/messages/batches`), backed by true Full Silicon batched GPU/ANE execution.

Unlike naive local proxies that emulate batch endpoints with sequential `B=1` loops,
`BatchManager` partitions compatible items by `(model, generation_kwargs)` or
`(model, embedding_options)` and dispatches them directly into `engine.generate_batch(...)`
and batched ANE+GPU `hetero` embedding calls—unlocking Full Silicon's full batch throughput
and shared-prefix KV reuse for unmodified OpenAI and Anthropic Batch SDK clients.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import sqlite3
import os
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Literal
from urllib.parse import parse_qs, unquote, urlsplit
import uuid
import weakref

from fast_shared.anthropic_api import (
    AnthropicAPIError,
    PrefillRateTracker,
    anthropic_error_type_for_status,
    build_anthropic_error,
    build_anthropic_message,
    dispatch_anthropic_messages,
    sanitize_anthropic_version,
    send_anthropic_json,
    translate_anthropic_request,
)
from fast_shared.responses_api import (
    ResponseStore,
    ResponsesAPIError,
    _format_nonstream_response,
    dispatch_responses_request,
    translate_responses_request,
)
from fast_shared.worker_bridge import (
    BatchChunkTarget,
    FastWorkerBatchExecutor,
    deserialize_batch_result,
    extract_batch_chunk_target,
)
from fast_shared.cache_usage import client_stats
from fast_shared.batch_journal import BatchJournal, FileRecord, JournalError, JournalFull
from fast_shared.batch_recovery import (
    PRIVATE_INPUT, PRIVATE_RESULTS, Progress, cleanup_committed, execution_identity, pending_rows,
    publish_turn, read_results, snapshot_previous,
)
from fast_shared.batch_worker import RecoveryPending
from fast_shared.server import (
    JsonHTTPHandler,
    _PayloadTooLargeError,
    _UNSET,
    _filter_supported_kwargs,
    _fn_has_explicit_kwarg,
    _completion_kwargs,
    _gen_kwargs,
    _resolve_route_target,
    build_chat_completion,
    build_text_completion,
    clear_mlx_arena,
    dispatch_chat_completion,
    dispatch_completion,
    get_engine_lock,
    parse_openai_multimodal_messages,
    run_embedding_request,
)

DEFAULT_MAX_BATCH_FILE_BYTES = 128 * 1024 * 1024  # 128 MiB
DEFAULT_MAX_STORED_FILES = 128
DEFAULT_MAX_STORED_BATCHES = 128
DEFAULT_CHAT_BATCH_CHUNK_SIZE = 32
DEFAULT_EMBED_BATCH_TEXTS = 1024
SUPPORTED_OPENAI_BATCH_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/completions",
        "/v1/responses",
    }
)
_ANTHROPIC_BATCH_CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_HOST_HEADER_RE = re.compile(r"^(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+)(?::\d{1,5})?$")
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^;\s]+))', flags=re.IGNORECASE)
_DISPOSITION_PARAM_RE = re.compile(r'([a-zA-Z0-9_-]+)=(?:"([^"]*)"|([^;\s]+))')


def _iso_utc(epoch: float | None = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_filename(raw: str | None, fallback: str = "upload.jsonl") -> str:
    name = Path(str(raw or fallback)).name
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip("._")
    return name or fallback


def _kwarg_signature(kw: Mapping[str, Any]) -> str:
    """Deterministic grouping key for batchable `generate_batch` kwargs."""
    return json.dumps(kw, sort_keys=True, ensure_ascii=False, default=str)


def _fn_accepts_kwarg(fn: Any, key: str) -> bool:
    return _fn_has_explicit_kwarg(fn, key)


def _filter_generate_batch_kwargs(fn: Any, kw: Mapping[str, Any]) -> dict[str, Any]:
    if fn is None:
        return dict(kw)
    return _filter_supported_kwargs(fn, kw)


def _has_image_parts(messages: Sequence[Mapping[str, Any]]) -> bool:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for p in content:
                if isinstance(p, Mapping) and str(p.get("type") or "") in ("image_url", "image", "input_image"):
                    return True
    return False


def _inject_tools_system(messages: list[dict[str, Any]], tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    tool_block = "Available tools (JSON schema):\n" + json.dumps(list(tools), ensure_ascii=False, sort_keys=True)
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        msgs[0]["content"] = (msgs[0]["content"] + "\n\n" + tool_block).strip()
        return msgs
    return [{"role": "system", "content": tool_block}, *msgs]


def parse_multipart_form_data(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Pure-stdlib RFC 2046 `multipart/form-data` parser returning `(fields, files)`."""
    m = _BOUNDARY_RE.search(content_type or "")
    if not m:
        raise ValueError("Missing multipart boundary in Content-Type header")
    boundary_str = m.group(1) or m.group(2)
    if not boundary_str:
        raise ValueError("Empty multipart boundary")
    delimiter = ("--" + boundary_str).encode("latin-1")

    parts = body.split(delimiter)
    if len(parts) < 2:
        raise ValueError("Malformed multipart/form-data payload")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for raw_part in parts[1:]:
        if raw_part.startswith(b"--"):
            break
        if raw_part.startswith(b"\r\n"):
            raw_part = raw_part[2:]
        elif raw_part.startswith(b"\n"):
            raw_part = raw_part[1:]
        if raw_part.endswith(b"\r\n"):
            raw_part = raw_part[:-2]
        elif raw_part.endswith(b"\n"):
            raw_part = raw_part[:-1]

        sep_idx = raw_part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx < 0:
            sep_idx = raw_part.find(b"\n\n")
            sep_len = 2
        if sep_idx < 0:
            continue
        header_blob = raw_part[:sep_idx].decode("latin-1", errors="replace")
        payload = raw_part[sep_idx + sep_len :]

        disp_val = ""
        for hline in header_blob.splitlines():
            if ":" in hline:
                hk, hv = hline.split(":", 1)
                if hk.strip().lower() == "content-disposition":
                    disp_val = hv.strip()
                    break
        if not disp_val:
            continue
        params: dict[str, str] = {}
        for pm in _DISPOSITION_PARAM_RE.finditer(disp_val):
            params[pm.group(1).lower()] = pm.group(2) if pm.group(2) is not None else (pm.group(3) or "")
        name = params.get("name")
        if not name:
            continue
        if "filename" in params:
            files[name] = (_safe_filename(params["filename"]), payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


@dataclass
class StoredFileRecord:
    file_id: str
    filename: str
    purpose: str
    num_bytes: int
    created_at: int
    disk_path: Path

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.file_id,
            "object": "file",
            "bytes": int(self.num_bytes),
            "created_at": int(self.created_at),
            "filename": self.filename,
            "purpose": self.purpose,
            "status": "processed",
            "status_details": None,
        }


class BatchFileStore:
    """Bounded local file store backing OpenAI `/v1/files` and batch output JSONL artifacts."""

    def __init__(
        self,
        *,
        storage_dir: str | Path | None = None,
        max_file_bytes: int = DEFAULT_MAX_BATCH_FILE_BYTES,
        max_files: int = DEFAULT_MAX_STORED_FILES,
    ) -> None:
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self.max_files = max(4, int(max_files))
        self._owns_dir = storage_dir is None
        self._explicit_dir: Path | None = Path(storage_dir).expanduser().resolve() if storage_dir is not None else None
        self._dir: Path | None = None
        self._closed: bool = False
        self._lock = threading.Lock()
        self.before_upload: Callable[[], None] | None = None
        self.journal: BatchJournal | None = None
        self._files: OrderedDict[str, StoredFileRecord] = OrderedDict()

    def _ensure_dir_locked(self) -> Path:
        if self._closed:
            raise RuntimeError("BatchFileStore is closed")
        if self._dir is not None:
            return self._dir
        if self._explicit_dir is not None:
            self._explicit_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            self._dir = self._explicit_dir
        else:
            d = Path(tempfile.mkdtemp(prefix="full_silicon_batches_"))
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
            self._dir = d
        return self._dir

    def _public(self, record: FileRecord | None) -> StoredFileRecord | None:
        if record is None or record.purpose in (PRIVATE_INPUT, PRIVATE_RESULTS):
            return None
        return StoredFileRecord(record.file_id, record.filename, record.purpose, record.num_bytes,
                                record.created_at, self._explicit_dir / ".batch-journal" / (record.file_id + ".bin"))

    def create_file(self, content: bytes, *, filename: str, purpose: str) -> StoredFileRecord:
        if len(content) > self.max_file_bytes:
            raise _PayloadTooLargeError(
                f"File payload ({len(content)} bytes) exceeds limit ({self.max_file_bytes} bytes)"
            )
        if self.journal:
            if purpose in (PRIVATE_INPUT, PRIVATE_RESULTS):
                raise ValueError("Reserved file purpose")
            if self.before_upload:
                self.before_upload()
            return self._public(self.journal.create_file(content, filename=_safe_filename(filename), purpose=purpose))
        file_id = f"file-{uuid.uuid4().hex[:24]}"
        safe_name = _safe_filename(filename)
        with self._lock:
            base_dir = self._ensure_dir_locked()
        disk_path = base_dir / f"{file_id}.bin"
        fd = os.open(str(disk_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        rec = StoredFileRecord(
            file_id=file_id,
            filename=safe_name,
            purpose=str(purpose),
            num_bytes=len(content),
            created_at=int(time.time()),
            disk_path=disk_path,
        )
        with self._lock:
            self._files[file_id] = rec
            self._files.move_to_end(file_id)
            while not self.journal and len(self._files) > self.max_files:
                _, evicted = self._files.popitem(last=False)
                try:
                    evicted.disk_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return rec

    def get_file(self, file_id: str) -> StoredFileRecord | None:
        with self._lock:
            if self.journal:
                return self._public(self.journal.get_file(file_id))
            rec = self._files.get(file_id)
            if rec is not None:
                self._files.move_to_end(file_id)
            return rec

    def read_bytes(self, file_id: str) -> bytes | None:
        rec = self.get_file(file_id)
        if rec is None:
            return None
        if self.journal:
            return self.journal.read_bytes(file_id)
        try:
            return rec.disk_path.read_bytes()
        except OSError:
            return None

    def list_files(self, *, purpose: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if self.journal:
                recs = [rec for f in self.journal.list_files() if (rec := self._public(f))]
            else:
                recs = list(reversed(self._files.values()))
        if purpose:
            recs = [r for r in recs if r.purpose == purpose]
        return [r.to_openai_dict() for r in recs]

    def delete_file(self, file_id: str) -> bool:
        if self.journal:
            return self.get_file(file_id) is not None and self.journal.delete_file(file_id)
        with self._lock:
            rec = self._files.pop(file_id, None)
        if rec is None:
            return False
        try:
            rec.disk_path.unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def close(self) -> None:
        if self.journal:
            self.journal.close()
        with self._lock:
            self._closed = True
            recs = list(self._files.values())
            self._files.clear()
            dir_to_clean = self._dir
            self._dir = None
        for r in recs:
            try:
                r.disk_path.unlink(missing_ok=True)
            except OSError:
                pass
        if self._owns_dir and dir_to_clean is not None:
            try:
                shutil.rmtree(dir_to_clean, ignore_errors=True)
            except OSError:
                pass


@dataclass
class OpenAIBatchJob:
    batch_id: str
    endpoint: str
    input_file_id: str
    completion_window: str
    created_at: int
    metadata: dict[str, Any]
    items: list[dict[str, Any]]
    status: Literal["validating", "in_progress", "finalizing", "completed", "failed", "cancelling", "cancelled", "expired"] = "in_progress"
    in_progress_at: int | None = None
    finalizing_at: int | None = None
    completed_at: int | None = None
    failed_at: int | None = None
    cancelling_at: int | None = None
    cancelled_at: int | None = None
    expired_at: int | None = None
    output_file_id: str | None = None
    error_file_id: str | None = None
    errors: dict[str, Any] | None = None
    total_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    hardware_batch_calls: int = 0
    fast_worker_job_ids: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    progress: Progress | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.batch_id,
            "object": "batch",
            "endpoint": self.endpoint,
            "errors": self.errors,
            "input_file_id": self.input_file_id,
            "completion_window": self.completion_window,
            "status": self.status,
            "output_file_id": self.output_file_id,
            "error_file_id": self.error_file_id,
            "created_at": self.created_at,
            "in_progress_at": self.in_progress_at,
            "expires_at": self.created_at + 86400,
            "finalizing_at": self.finalizing_at,
            "completed_at": self.completed_at,
            "failed_at": self.failed_at,
            "expired_at": self.expired_at,
            "cancelling_at": self.cancelling_at,
            "cancelled_at": self.cancelled_at,
            "request_counts": {
                "total": int(self.total_count),
                "completed": int(self.completed_count),
                "failed": int(self.failed_count),
            },
            "metadata": dict(self.metadata),
        }


@dataclass
class AnthropicBatchJob:
    batch_id: str
    created_at: str
    expires_at: str
    requests: list[dict[str, Any]]
    processing_status: Literal["in_progress", "canceling", "ended"] = "in_progress"
    ended_at: str | None = None
    cancel_initiated_at: str | None = None
    results_file_id: str | None = None
    processing_count: int = 0
    succeeded_count: int = 0
    errored_count: int = 0
    canceled_count: int = 0
    expired_count: int = 0
    hardware_batch_calls: int = 0
    fast_worker_job_ids: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    progress: Progress | None = None

    def to_anthropic_dict(self, *, base_url: str | None = None) -> dict[str, Any]:
        results_url: str | None = None
        if self.processing_status == "ended" and self.results_file_id is not None:
            rel = f"/v1/messages/batches/{self.batch_id}/results"
            results_url = f"{base_url.rstrip('/')}{rel}" if base_url else rel
        return {
            "id": self.batch_id,
            "type": "message_batch",
            "processing_status": self.processing_status,
            "request_counts": {
                "processing": int(self.processing_count),
                "succeeded": int(self.succeeded_count),
                "errored": int(self.errored_count),
                "canceled": int(self.canceled_count),
                "expired": int(self.expired_count),
            },
            "ended_at": self.ended_at,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "archived_at": None,
            "cancel_initiated_at": self.cancel_initiated_at,
            "results_url": results_url,
        }


class BatchManager:
    """Asynchronous local batch executor backing OpenAI `/v1/batches` and Anthropic `/v1/messages/batches`."""

    def __init__(
        self,
        *,
        chat_engines: Mapping[str, Any] | None = None,
        embedding_engines: Mapping[str, Any] | None = None,
        default_chat_model: str | None = None,
        default_embedding_model: str | None = None,
        model_aliases: Mapping[str, str] | None = None,
        response_store: ResponseStore | None = None,
        storage_dir: str | Path | None = None,
        max_file_bytes: int = DEFAULT_MAX_BATCH_FILE_BYTES,
        max_files: int = DEFAULT_MAX_STORED_FILES,
        max_batches: int = DEFAULT_MAX_STORED_BATCHES,
        chat_batch_chunk_size: int = DEFAULT_CHAT_BATCH_CHUNK_SIZE,
        embed_batch_texts: int = DEFAULT_EMBED_BATCH_TEXTS,
        fast_worker_executor: FastWorkerBatchExecutor | None = None,
        model_batch_targets: Mapping[str, BatchChunkTarget] | None = None,
    ) -> None:
        self.chat_map: dict[str, Any] = dict(chat_engines or {})
        self.emb_map: dict[str, Any] = dict(embedding_engines or {})
        self.default_chat_model = default_chat_model
        self.default_embedding_model = default_embedding_model
        self.aliases: dict[str, str] = dict(model_aliases or {})
        self.response_store = response_store
        self.fast_worker_executor = fast_worker_executor
        self.model_batch_targets: dict[str, BatchChunkTarget] = dict(model_batch_targets or {})
        self.chat_locks: dict[str, threading.Lock] = {
            mid: get_engine_lock(getattr(obj, "engine", obj))
            for mid, obj in self.chat_map.items()
        }
        self.emb_locks: dict[str, threading.Lock] = {
            mid: get_engine_lock(eng)
            for mid, eng in self.emb_map.items()
        }
        self.file_store = BatchFileStore(
            storage_dir=storage_dir,
            max_file_bytes=max_file_bytes,
            max_files=max_files,
        )
        self.max_batches = max(4, int(max_batches))
        self.chat_batch_chunk_size = max(1, int(chat_batch_chunk_size))
        self.embed_batch_texts = max(1, int(embed_batch_texts))
        self._prefill_tracker = PrefillRateTracker()

        self._lock = threading.RLock()
        self._openai_batches: OrderedDict[str, OpenAIBatchJob] = OrderedDict()
        self._anthropic_batches: OrderedDict[str, AnthropicBatchJob] = OrderedDict()
        self._queue: queue.SimpleQueue[tuple[str, str] | None] = queue.SimpleQueue()
        self._closed = False
        self._worker: threading.Thread | None = None

        self._shutdown = threading.Event()
        self.journal = None
        if storage_dir is not None:
            self.journal = BatchJournal(storage_dir, max_files=max_files, max_batches=max_batches,
                                        max_file_bytes=max_file_bytes)
            self.file_store.journal = self.journal
            self.file_store.before_upload = self._expire_terminal
            try:
                self._restore()
            except BaseException:
                self.journal.close()
                raise

        self_ref = weakref.ref(self)

        def _cleanup() -> None:
            mgr = self_ref()
            if mgr is not None:
                try:
                    mgr.close()
                except Exception:
                    pass

        self._atexit_cb: Callable[[], None] | None = _cleanup
        import atexit

        atexit.register(_cleanup)

    def _retire(self, batch_id):
        self.journal.delete_batch(batch_id, retire_files=True)

    def _expire_terminal(self):
        cutoff = time.time() - 86400
        with self._lock:
            for jobs in (self._openai_batches, self._anthropic_batches):
                for bid, existing in list(jobs.items()):
                    if isinstance(existing, OpenAIBatchJob):
                        end = (existing.completed_at or existing.failed_at or existing.cancelled_at
                               or existing.expired_at)
                    else:
                        end = datetime.fromisoformat(existing.ended_at).timestamp() if existing.ended_at else None
                    if end and end < cutoff:
                        self._retire(bid)
                        del jobs[bid]

    def _admit(self, job, now, items, input_id):
        self._expire_terminal()
        opts = {}
        endpoint = getattr(job, "endpoint", None)
        if endpoint:
            opts.update(endpoint=endpoint, metadata=job.metadata)
            if endpoint == "/v1/responses":
                opts["previous"] = snapshot_previous(items, self.response_store)
        self.journal.create_batch(
            job.batch_id, protocol="openai" if endpoint else "messages", input_file_id=input_id,
            custom_ids=[item["custom_id"] for item in items], options=opts,
            identity=execution_identity(self, items, embeddings=endpoint == "/v1/embeddings"),
            created_at=now, expires_at=now + 86400,
            # Serialized rows, response turns and up to two output files.
            reserve_bytes=4 * self.file_store.max_file_bytes,
        )

    def _restore(self):
        if self.response_store is not None:
            for turn in self.journal.stored_turns():
                publish_turn(self.response_store, self.journal, turn)
        records = self.journal.list_batches()
        pinned = {r.input_file_id for r in records} | {r.output_file_id for r in records}
        for file in self.journal.list_files():
            if file.purpose in (PRIVATE_INPUT, PRIVATE_RESULTS) and file.file_id not in pinned:
                self.journal.delete_file(file.file_id)
        pending = []
        for record in reversed(records):
            bid = record.batch_id
            active = record.ended_at is None
            raw = self.journal.read_bytes(record.input_file_id) if active else None
            count = 0
            while page := self.journal.row_metadata(bid, start=count):
                count += len(page)
            if record.protocol == "openai":
                endpoint = record.options["endpoint"]
                job = OpenAIBatchJob(
                    bid, endpoint, record.input_file_id, "24h", record.created_at, record.options["metadata"],
                    self._parse_input(raw, endpoint) if active else [], total_count=count,
                    in_progress_at=record.created_at, cancelling_at=record.cancelling_at,
                    status=record.status, output_file_id=record.output_file_id, error_file_id=record.error_file_id,
                )
                if not active:
                    setattr(job, record.status + "_at", record.ended_at)
                self._openai_batches[bid] = job
                kind = "openai"
            else:
                job = AnthropicBatchJob(bid, _iso_utc(record.created_at), _iso_utc(record.expires_at),
                                        json.loads(raw) if active else [], processing_count=count,
                                        results_file_id=record.output_file_id)
                if record.cancelling_at:
                    job.processing_status = "canceling"
                    job.cancel_initiated_at = _iso_utc(record.cancelling_at)
                if not active:
                    job.processing_status = "ended"
                    job.ended_at = _iso_utc(record.ended_at)
                self._anthropic_batches[bid] = job
                kind = "anthropic"
            if record.cancelling_at:
                job.cancel_event.set()
            for _, state in self.journal.dispatches(bid):
                if state.get("job_id"):
                    job.fast_worker_job_ids.append(state["job_id"])
            for _, result in read_results(self.journal, bid):
                self._count(job, result)
            if not active and kind == "anthropic":
                if record.status == "cancelled":
                    job.canceled_count = job.processing_count
                elif record.status == "expired":
                    job.expired_count = job.processing_count
                else:
                    job.errored_count += job.processing_count
                job.processing_count = 0
            if active:
                pending.append((kind, bid))
            else:
                self._cleanup_jobs(bid)
        if pending:
            with self._lock:
                self._ensure_worker_started_locked()
            for item in pending:
                self._queue.put(item)

    def _cleanup_jobs(self, batch_id):
        for _, state in self.journal.dispatches(batch_id):
            cleanup_committed(state)

    @staticmethod
    def _count(job, result):
        if isinstance(job, OpenAIBatchJob):
            if 200 <= result["response"]["status_code"] < 300:
                job.completed_count += 1
            else:
                job.failed_count += 1
        else:
            job.processing_count -= 1
            if result["result"]["type"] == "succeeded":
                job.succeeded_count += 1
            else:
                job.errored_count += 1

    def _record(self, job, results, idx, result):
        with self._lock:
            if idx in results or (job.progress and job.cancel_event.is_set()):
                return
            if job.progress:
                entries = [(r.ordinal, r.result) for r in job.progress.stage(idx, result)]
            else:
                entries = [(idx, result)]
            for index, row in entries:
                self._count(job, row)
                if isinstance(job, OpenAIBatchJob):
                    results[index] = (200 <= row["response"]["status_code"] < 300, row)
                else:
                    results[index] = row

    def _restart(self, job):
        record = self.journal.get_batch(job.batch_id)
        progress = job.progress = Progress(self.journal, record, self._shutdown, self.response_store)
        items = job.items if isinstance(job, OpenAIBatchJob) else job.requests
        results = dict(read_results(self.journal, job.batch_id))
        with self._lock:
            if isinstance(job, OpenAIBatchJob):
                job.completed_count = job.failed_count = 0
            else:
                job.processing_count = len(items)
                job.succeeded_count = job.errored_count = job.canceled_count = job.expired_count = 0
            for row in results.values():
                self._count(job, row)
        if len(results) == len(items) and not progress.saved:
            return results
        changed = execution_identity(
            self, items, embeddings=record.options.get("endpoint") == "/v1/embeddings",
        ) != record.identity
        if job.cancel_event.is_set() or changed or time.time() >= record.expires_at:
            progress.cancel(self.fast_worker_executor)
            if changed and not job.cancel_event.is_set():
                raise JournalError("Batch execution configuration changed")
        return results

    def _finish_durable(self, job, status, output=None, errors=None):
        # Caller holds the same lock as both cancellation handlers.
        if status in ("cancelled", "expired") and job.progress and job.progress.state:
            if job.progress.state.get("phase") != "terminal":
                # Cancellation may have landed between _restart and grouping.
                raise RecoveryPending("Reconciling outstanding worker before publication")
        rec = self.journal.finish(job.batch_id, status, output=output, errors=errors)
        if isinstance(job, OpenAIBatchJob):
            job.output_file_id, job.error_file_id = rec.output_file_id, rec.error_file_id
            job.status = status
            setattr(job, status + "_at", rec.ended_at)
            job.items.clear()
        else:
            job.results_file_id = rec.output_file_id
            job.processing_status = "ended"
            job.ended_at = _iso_utc(rec.ended_at)
            if status == "failed":
                job.errored_count += job.processing_count
            job.processing_count = 0
            job.requests.clear()
        job.progress = None
        self._cleanup_jobs(job.batch_id)

    def _ensure_worker_started_locked(self) -> None:
        if self._closed:
            raise RuntimeError("BatchManager is closed")
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="full-silicon-batch-worker",
                daemon=True,
            )
            self._worker.start()

    def close(self) -> None:
        cb = self._atexit_cb
        self._atexit_cb = None
        if cb is not None:
            import atexit

            try:
                atexit.unregister(cb)
            except Exception:
                pass
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            self._shutdown.set()
            if self.journal is None:
                for job in (*self._openai_batches.values(), *self._anthropic_batches.values()):
                    job.cancel_event.set()
        if worker is not None:
            self._queue.put(None)
            if worker.is_alive() and worker is not threading.current_thread():
                worker.join(timeout=5.0)
                if worker.is_alive() and self.journal:
                    # Never release the writer lock under a still-running local engine.
                    return
        self.file_store.close()

    def _resolve_chat_target(
        self,
        req_model: str | None,
    ) -> tuple[str | None, Any | None, tuple[int, dict[str, Any]] | None]:
        return _resolve_route_target(self.chat_map, self.default_chat_model, req_model, "chat", aliases=self.aliases)

    def _resolve_emb_target(
        self,
        req_model: str | None,
    ) -> tuple[str | None, Any | None, tuple[int, dict[str, Any]] | None]:
        return _resolve_route_target(self.emb_map, self.default_embedding_model, req_model, "embedding", aliases=self.aliases)

    def _resolve_chunk_target(self, model_id: str, obj: Any) -> BatchChunkTarget | None:
        explicit = self.model_batch_targets.get(model_id)
        if explicit is not None:
            return explicit
        return extract_batch_chunk_target(obj)

    def _chunk_work_dir(self) -> Path:
        with self.file_store._lock:
            return self.file_store._ensure_dir_locked()

    def _execute_generate_chunk(
        self,
        *,
        job: OpenAIBatchJob | AnthropicBatchJob,
        model_id: str,
        members: list[int],
        obj: Any,
        prompts: list[Any],
        kw: dict[str, Any],
        kind: Literal["chat", "completions"],
    ) -> Any:
        recovery = job.progress.begin(members) if job.progress else None
        if self.fast_worker_executor is not None:
            resumed = recovery and recovery.load()
            client = None if resumed else self.fast_worker_executor.resolve_client()[0]
            target = self._resolve_chunk_target(model_id, obj)
            if resumed and target is None:
                raise RecoveryPending("Cannot resume without the original target")
            if (resumed or client is not None) and target is not None:
                raw_out = self.fast_worker_executor.run_chunk(
                    batch_id=job.batch_id,
                    model_id=model_id,
                    target=target,
                    chunk_payload={
                        "kind": kind,
                        "factory": target.factory,
                        "factory_kwargs": target.factory_kwargs,
                        "model_name": model_id,
                        "prompts": prompts,
                        "gen_kwargs": kw,
                    },
                    work_dir=self._chunk_work_dir(),
                    cancel_event=job.cancel_event,
                    on_job_submitted=lambda jid: self._record_fw_job_id(job, jid),
                    **({"recovery": recovery} if recovery else {}),
                )
                return deserialize_batch_result(raw_out)
        engine = getattr(obj, "engine", obj)
        lock = self.chat_locks[model_id]
        with lock:
            res = engine.generate_batch(prompts, **kw)
            clear_mlx_arena(256)
            return res

    def _execute_embed_chunk(
        self,
        *,
        job: OpenAIBatchJob,
        model_id: str,
        members: list[int],
        eng: Any,
        embed_req: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        recovery = job.progress.begin(members) if job.progress else None
        if self.fast_worker_executor is not None:
            resumed = recovery and recovery.load()
            client = None if resumed else self.fast_worker_executor.resolve_client()[0]
            target = self._resolve_chunk_target(model_id, eng)
            if resumed and target is None:
                raise RecoveryPending("Cannot resume without the original target")
            if (resumed or client is not None) and target is not None:
                raw_out = self.fast_worker_executor.run_chunk(
                    batch_id=job.batch_id,
                    model_id=model_id,
                    target=target,
                    chunk_payload={
                        "kind": "embeddings",
                        "factory": target.factory,
                        "factory_kwargs": target.factory_kwargs,
                        "model_name": model_id,
                        "embed_req": embed_req,
                    },
                    work_dir=self._chunk_work_dir(),
                    cancel_event=job.cancel_event,
                    on_job_submitted=lambda jid: self._record_fw_job_id(job, jid),
                    **({"recovery": recovery} if recovery else {}),
                )
                status = int(raw_out.get("status", 200))
                payload = raw_out.get("payload")
                return status, (dict(payload) if isinstance(payload, Mapping) else {})
        return run_embedding_request(eng, embed_req, model_name=model_id, lock=self.emb_locks[model_id])

    def _record_fw_job_id(self, job: OpenAIBatchJob | AnthropicBatchJob, fw_job_id: str) -> None:
        with self._lock:
            if fw_job_id not in job.fast_worker_job_ids:
                job.fast_worker_job_ids.append(str(fw_job_id))

    # ------------------------------------------------------------------
    # OpenAI Batch API management
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_input(raw_bytes: bytes, endpoint: str) -> list[dict[str, Any]]:
        lines = [ln.strip() for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Batch input file contains no JSONL request lines")

        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for line_no, raw_ln in enumerate(lines, start=1):
            try:
                obj = json.loads(raw_ln)
            except Exception as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"Line {line_no} must be a JSON object")
            cid = obj.get("custom_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Line {line_no} missing non-empty string `custom_id`")
            if cid in seen_ids:
                raise ValueError(f"Duplicate `custom_id` {cid!r} on line {line_no}")
            seen_ids.add(cid)
            method = str(obj.get("method") or "POST").upper()
            if method != "POST":
                raise ValueError(f"Line {line_no} `method` must be POST, got {method!r}")
            url = str(obj.get("url") or endpoint).strip()
            if url != endpoint:
                raise ValueError(f"Line {line_no} `url` {url!r} does not match batch endpoint {endpoint!r}")
            body = obj.get("body")
            if not isinstance(body, Mapping):
                raise ValueError(f"Line {line_no} `body` must be a JSON object")
            items.append({"custom_id": cid, "url": url, "body": dict(body)})

        return items

    def create_openai_batch(self, req: Mapping[str, Any]) -> OpenAIBatchJob:
        input_file_id = str(req.get("input_file_id") or "").strip()
        if not input_file_id:
            raise ValueError("`input_file_id` is required")
        endpoint = str(req.get("endpoint") or "").strip()
        if endpoint not in SUPPORTED_OPENAI_BATCH_ENDPOINTS:
            raise ValueError(
                f"Unsupported batch `endpoint` {endpoint!r}; choose from {sorted(SUPPORTED_OPENAI_BATCH_ENDPOINTS)}"
            )
        completion_window = str(req.get("completion_window") or "24h").strip()
        if completion_window != "24h":
            raise ValueError(f"Unsupported `completion_window` {completion_window!r}; only '24h' is supported")

        raw_bytes = self.file_store.read_bytes(input_file_id)
        if raw_bytes is None:
            raise KeyError(f"Input file `{input_file_id}` not found")

        items = self._parse_input(raw_bytes, endpoint)

        metadata = dict(req["metadata"]) if isinstance(req.get("metadata"), Mapping) else {}
        now = int(time.time())
        batch_id = f"batch_{uuid.uuid4().hex[:24]}"
        job = OpenAIBatchJob(
            batch_id=batch_id,
            endpoint=endpoint,
            input_file_id=input_file_id,
            completion_window=completion_window,
            created_at=now,
            in_progress_at=now,
            metadata=metadata,
            items=items,
            total_count=len(items),
        )
        with self._lock:
            self._ensure_worker_started_locked()
            if self.journal:
                self._admit(job, now, items, input_file_id)
            self._openai_batches[batch_id] = job
            self._openai_batches.move_to_end(batch_id)
            while not self.journal and len(self._openai_batches) > self.max_batches:
                self._openai_batches.popitem(last=False)
        self._queue.put(("openai", batch_id))
        return job

    def get_openai_batch(self, batch_id: str) -> OpenAIBatchJob | None:
        with self._lock:
            return self._openai_batches.get(batch_id)

    def get_openai_batch_dict(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._openai_batches.get(batch_id)
            return job.to_openai_dict() if job is not None else None

    def list_openai_batches(self, *, limit: int = 20) -> list[dict[str, Any]]:
        eff_limit = max(1, min(100, int(limit)))
        with self._lock:
            jobs = list(reversed(self._openai_batches.values()))[:eff_limit]
            return [j.to_openai_dict() for j in jobs]

    def cancel_openai_batch(self, batch_id: str) -> OpenAIBatchJob | None:
        with self._lock:
            job = self._openai_batches.get(batch_id)
            if job is None:
                return None
            if job.status in ("validating", "in_progress", "finalizing"):
                if self.journal:
                    self.journal.request_cancel(batch_id)
                job.cancel_event.set()
                job.status = "cancelling"
                job.cancelling_at = int(time.time())
            return job

    def cancel_openai_batch_dict(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._openai_batches.get(batch_id)
            if job is None:
                return None
            if job.status in ("validating", "in_progress", "finalizing"):
                if self.journal:
                    self.journal.request_cancel(batch_id)
                job.cancel_event.set()
                job.status = "cancelling"
                job.cancelling_at = int(time.time())
            return job.to_openai_dict()

    # ------------------------------------------------------------------
    # Anthropic Message Batches API management
    # ------------------------------------------------------------------

    def create_anthropic_batch(self, req: Mapping[str, Any]) -> AnthropicBatchJob:
        raw_reqs = req.get("requests")
        if not isinstance(raw_reqs, list) or not raw_reqs:
            raise AnthropicAPIError(400, "`requests` must be a non-empty list")
        parsed: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_reqs):
            if not isinstance(item, Mapping):
                raise AnthropicAPIError(400, f"`requests[{idx}]` must be an object")
            cid = item.get("custom_id")
            if not isinstance(cid, str) or not _ANTHROPIC_BATCH_CUSTOM_ID_RE.match(cid):
                raise AnthropicAPIError(
                    400,
                    f"`requests[{idx}].custom_id` must match ^[a-zA-Z0-9_-]{{1,64}}$, got {cid!r}",
                )
            if cid in seen_ids:
                raise AnthropicAPIError(400, f"Duplicate `custom_id` {cid!r} in message batch")
            seen_ids.add(cid)
            params = item.get("params")
            if not isinstance(params, Mapping):
                raise AnthropicAPIError(400, f"`requests[{idx}].params` must be an object")
            parsed.append({"custom_id": cid, "params": dict(params)})

        now_epoch = time.time()
        created_iso = _iso_utc(now_epoch)
        expires_iso = (
            datetime.fromtimestamp(now_epoch, tz=timezone.utc) + timedelta(hours=24)
        ).isoformat(timespec="seconds").replace("+00:00", "Z")
        batch_id = f"msgbatch_{uuid.uuid4().hex[:24]}"
        job = AnthropicBatchJob(
            batch_id=batch_id,
            created_at=created_iso,
            expires_at=expires_iso,
            requests=parsed,
            processing_count=len(parsed),
        )
        with self._lock:
            self._ensure_worker_started_locked()
            if self.journal:
                self._expire_terminal()
                data = json.dumps(parsed, ensure_ascii=False).encode()
                source = self.journal.create_file(data, filename="messages.json", purpose=PRIVATE_INPUT)
                try:
                    self._admit(job, int(now_epoch), parsed, source.file_id)
                except Exception:
                    self.journal.delete_file(source.file_id)
                    raise
            self._anthropic_batches[batch_id] = job
            self._anthropic_batches.move_to_end(batch_id)
            while not self.journal and len(self._anthropic_batches) > self.max_batches:
                self._anthropic_batches.popitem(last=False)
        self._queue.put(("anthropic", batch_id))
        return job

    def get_anthropic_batch(self, batch_id: str) -> AnthropicBatchJob | None:
        with self._lock:
            return self._anthropic_batches.get(batch_id)

    def get_anthropic_batch_dict(self, batch_id: str, *, base_url: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            return job.to_anthropic_dict(base_url=base_url) if job is not None else None

    def list_anthropic_batches(self, *, limit: int = 20, base_url: str | None = None) -> list[dict[str, Any]]:
        eff_limit = max(1, min(100, int(limit)))
        with self._lock:
            jobs = list(reversed(self._anthropic_batches.values()))[:eff_limit]
            return [j.to_anthropic_dict(base_url=base_url) for j in jobs]

    def cancel_anthropic_batch(self, batch_id: str) -> AnthropicBatchJob | None:
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            if job is None:
                return None
            if job.processing_status == "in_progress":
                if self.journal:
                    self.journal.request_cancel(batch_id)
                job.cancel_event.set()
                job.processing_status = "canceling"
                job.cancel_initiated_at = _iso_utc()
            return job

    def cancel_anthropic_batch_dict(self, batch_id: str, *, base_url: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            if job is None:
                return None
            if job.processing_status == "in_progress":
                if self.journal:
                    self.journal.request_cancel(batch_id)
                job.cancel_event.set()
                job.processing_status = "canceling"
                job.cancel_initiated_at = _iso_utc()
            return job.to_anthropic_dict(base_url=base_url)

    def delete_anthropic_batch(self, batch_id: str) -> tuple[bool, bool]:
        """Return `(found, deleted)`. Returns `(True, False)` if still in progress."""
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            if job is None:
                return False, False
            if job.processing_status != "ended":
                return True, False
            if self.journal:
                self._retire(batch_id)
            self._anthropic_batches.pop(batch_id, None)
            fid = job.results_file_id
        if fid and not self.journal:
            self.file_store.delete_file(fid)
        return True, True

    def read_anthropic_results_bytes(self, batch_id: str) -> tuple[str, bytes | None]:
        """Return `(state, bytes)` where state is `'not_found' | 'in_progress' | 'ready'`."""
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            if job is None:
                return "not_found", None
            if job.processing_status != "ended":
                return "in_progress", None
            fid = job.results_file_id
        try:
            data = (self.journal or self.file_store).read_bytes(fid) if fid else None
        except JournalError:
            data = None
        return ("ready", data) if data is not None else ("failed", None)

    # ------------------------------------------------------------------
    # Worker loop & True Hardware-Batched Execution
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        try:
            while not self._shutdown.is_set():
                item = self._queue.get()
                if item is None:
                    return
                kind, batch_id = item
                job = (self._openai_batches if kind == "openai" else self._anthropic_batches).get(batch_id)
                if job is None:
                    continue
                try:
                    if kind == "openai":
                        self._execute_openai_batch(batch_id)
                    else:
                        self._execute_anthropic_batch(batch_id)
                    continue
                except Exception as exc:
                    if not self.journal:
                        with self._lock:
                            if kind == "openai":
                                job.status = "failed"
                                job.failed_at = int(time.time())
                            else:
                                job.processing_count = 0
                                job.processing_status = "ended"
                                job.ended_at = _iso_utc()
                        continue
                    if isinstance(exc, (RecoveryPending, OSError, sqlite3.OperationalError)):
                        # Only durable execution has an identity with which to reattach.
                        logging.getLogger(__name__).warning("Batch %s paused (%s)", batch_id, type(exc).__name__)
                        if not self._shutdown.wait(0.5):
                            self._queue.put(item)
                        continue
                    logging.getLogger(__name__).exception("Batch %s failed", batch_id)
                    try:
                        if job.progress:
                            job.progress.cancel(self.fast_worker_executor)
                        with self._lock:
                            if self.journal.get_batch(batch_id).ended_at is None:
                                self._finish_durable(job, "failed")
                        continue
                    except (RecoveryPending, JournalError, sqlite3.Error, OSError):
                        logging.getLogger(__name__).warning("Batch %s awaiting reconciliation", batch_id)
                if not self._shutdown.wait(0.5):
                    self._queue.put(item)
        finally:
            if self.journal and self._shutdown.is_set():
                self.file_store.close()

    def _execute_openai_batch(self, batch_id: str) -> None:
        with self._lock:
            job = self._openai_batches.get(batch_id)
            if job is None:
                return
            if not self.journal and job.cancel_event.is_set():
                job.status = "cancelled"
                job.cancelled_at = int(time.time())
                return
            items = list(job.items)
            endpoint = job.endpoint

        results_by_idx: dict[int, tuple[bool, dict[str, Any]]] = {}
        expired = False
        if self.journal:
            for index, row in self._restart(job).items():
                results_by_idx[index] = (200 <= row["response"]["status_code"] < 300, row)
            expired = len(results_by_idx) < job.total_count and time.time() >= job.progress.record.expires_at
        if expired or job.cancel_event.is_set():
            pass
        elif endpoint == "/v1/embeddings":
            self._run_openai_embeddings_batch(job, items, results_by_idx)
        elif endpoint == "/v1/chat/completions":
            self._run_openai_chat_batch(job, items, results_by_idx)
        elif endpoint == "/v1/completions":
            self._run_openai_completions_batch(job, items, results_by_idx)
        elif endpoint == "/v1/responses":
            self._run_openai_responses_batch(job, items, results_by_idx)

        with self._lock:
            # Keep a cancelled request in "cancelling" until its files are readable.
            if not self.journal and not job.cancel_event.is_set():
                job.status = "finalizing"
                job.finalizing_at = int(time.time())

        out_lines: list[str] = []
        err_lines: list[str] = []
        for idx in range(len(items)):
            entry = results_by_idx.get(idx)
            if entry is None:
                continue
            ok, record = entry
            serialized = json.dumps(record, ensure_ascii=False)
            if ok:
                out_lines.append(serialized)
            else:
                err_lines.append(serialized)

        if self.journal:
            output = ("\n".join(out_lines) + "\n").encode() if out_lines else None
            errors = ("\n".join(err_lines) + "\n").encode() if err_lines else None
            with self._lock:
                status = "cancelled" if job.cancel_event.is_set() else "expired" if expired else "completed"
                self._finish_durable(job, status, output, errors)
            return
        out_fid: str | None = None
        err_fid: str | None = None
        if out_lines:
            out_rec = self.file_store.create_file(
                ("\n".join(out_lines) + "\n").encode("utf-8"),
                filename=f"{batch_id}_output.jsonl",
                purpose="batch_output",
            )
            out_fid = out_rec.file_id
        if err_lines:
            err_rec = self.file_store.create_file(
                ("\n".join(err_lines) + "\n").encode("utf-8"),
                filename=f"{batch_id}_errors.jsonl",
                purpose="batch_output",
            )
            err_fid = err_rec.file_id

        with self._lock:
            job.output_file_id = out_fid
            job.error_file_id = err_fid
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.cancelled_at = int(time.time())
            else:
                job.status = "completed"
                job.completed_at = int(time.time())

    def _record_openai_item(
        self,
        job: OpenAIBatchJob,
        results_by_idx: dict[int, tuple[bool, dict[str, Any]]],
        idx: int,
        custom_id: str,
        *,
        status_code: int,
        body: dict[str, Any],
    ) -> None:
        rec = {
            "id": f"batch_req_{uuid.uuid4().hex[:20]}",
            "custom_id": custom_id,
            "response": {
                "status_code": int(status_code),
                "request_id": f"req_{uuid.uuid4().hex[:16]}",
                "body": body,
            },
            "error": None,
        }
        self._record(job, results_by_idx, idx, rec)

    def _run_openai_embeddings_batch(
        self,
        job: OpenAIBatchJob,
        items: list[dict[str, Any]],
        results_by_idx: dict[int, tuple[bool, dict[str, Any]]],
    ) -> None:
        """Flatten compatible embedding batch items into single hetero ANE+GPU calls."""
        groups: dict[tuple[Any, ...], list[tuple[int, str, str, list[str], dict[str, Any]]]] = {}
        for idx, item in pending_rows(job, items, results_by_idx):
            if job.cancel_event.is_set():
                return
            cid = item["custom_id"]
            body = item["body"]
            raw_model = body.get("model")
            mid, eng, err = self._resolve_emb_target(raw_model if isinstance(raw_model, str) else None)
            if err is not None or mid is None or eng is None:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=(err[0] if err else 404),
                    body=(err[1] if err else {"error": {"message": "Embedding model not found", "type": "invalid_request_error"}}),
                )
                continue
            inp = body.get("input")
            if isinstance(inp, str):
                texts = [inp]
            elif isinstance(inp, list) and all(isinstance(x, str) for x in inp):
                texts = list(inp)
            else:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=400,
                    body={"error": {"message": "`input` must be a string or list of strings", "type": "invalid_request_error"}},
                )
                continue
            if len(texts) > self.embed_batch_texts:
                self._record_openai_item(job, results_by_idx, idx, cid, status_code=400,
                    body={"error": {"message": "Embedding row exceeds text limit", "type": "invalid_request_error"}})
                continue
            options = {k: v for k, v in body.items() if k not in ("input", "model")}
            gkey = (mid, _kwarg_signature(options))
            groups.setdefault(gkey, []).append((idx, cid, str(raw_model or mid), texts, body))

        for gkey, group_items in groups.items():
            mid = gkey[0]
            eng = self.emb_map[mid]

            # Chunk by total flattened text count so very large batches stay memory-bounded
            chunk: list[tuple[int, str, str, list[str], dict[str, Any]]] = []
            chunk_texts: list[str] = []

            def _flush_chunk() -> None:
                if not chunk:
                    return
                sample_body = dict(chunk[0][4])
                sample_body["model"] = mid
                sample_body["input"] = list(chunk_texts)
                with self._lock:
                    job.hardware_batch_calls += 1
                try:
                    status, payload = self._execute_embed_chunk(
                        job=job,
                        members=[e[0] for e in chunk],
                        model_id=mid,
                        eng=eng,
                        embed_req=sample_body,
                    )
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    if job.cancel_event.is_set():
                        return
                    status = 500
                    payload = {"error": {"message": str(exc), "type": "server_error"}}

                if job.cancel_event.is_set():
                    return
                if status != 200 or not isinstance(payload.get("data"), list) or len(payload["data"]) != len(chunk_texts):
                    # A worker may already have executed. Never retry via the local engine.
                    if status == 200:
                        status = 500
                        payload = {"error": {"message": "Malformed embedding response", "type": "server_error"}}
                    for it_idx, it_cid, *_ in chunk:
                        self._record_openai_item(job, results_by_idx, it_idx, it_cid, status_code=status, body=payload)
                    return

                all_data = payload["data"]
                total_prompt_toks = int(payload.get("usage", {}).get("prompt_tokens", 0) or 0)
                total_chars = max(1, sum(len(t) for t in chunk_texts))
                offset = 0
                for it_idx, it_cid, req_lbl, it_texts, _ in chunk:
                    n_t = len(it_texts)
                    slice_rows = [
                        {"object": "embedding", "index": j, "embedding": all_data[offset + j]["embedding"]}
                        for j in range(n_t)
                    ]
                    offset += n_t
                    est_toks = (
                        int(round(total_prompt_toks * (sum(len(t) for t in it_texts) / total_chars)))
                        if n_t > 0
                        else 0
                    )
                    self._record_openai_item(
                        job,
                        results_by_idx,
                        it_idx,
                        it_cid,
                        status_code=200,
                        body={
                            "object": "list",
                            "data": slice_rows,
                            "model": req_lbl,
                            "usage": {"prompt_tokens": est_toks, "total_tokens": est_toks},
                        },
                    )

            for entry in group_items:
                if job.cancel_event.is_set():
                    return
                n_new = len(entry[3])
                if chunk and (len(chunk_texts) + n_new > self.embed_batch_texts):
                    _flush_chunk()
                    chunk = []
                    chunk_texts = []
                chunk.append(entry)
                chunk_texts.extend(entry[3])
            if not job.cancel_event.is_set():
                _flush_chunk()

    def _run_openai_chat_batch(
        self,
        job: OpenAIBatchJob,
        items: list[dict[str, Any]],
        results_by_idx: dict[int, tuple[bool, dict[str, Any]]],
    ) -> None:
        """Group compatible OpenAI chat items by `(model, gen_kwargs)` and call `engine.generate_batch`."""
        grouped: dict[tuple[str, str], list[tuple[int, str, str, list[dict[str, Any]], dict[str, Any]]]] = {}
        fallback_items: list[tuple[int, str, str, Any, dict[str, Any]]] = []

        for idx, item in pending_rows(job, items, results_by_idx):
            if job.cancel_event.is_set():
                return
            cid = item["custom_id"]
            body = dict(item["body"])
            body["stream"] = False
            raw_model = body.get("model")
            mid, obj, err = self._resolve_chat_target(raw_model if isinstance(raw_model, str) else None)
            if err is not None or mid is None or obj is None:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=(err[0] if err else 404),
                    body=(err[1] if err else {"error": {"message": "Chat model not found", "type": "invalid_request_error"}}),
                )
                continue

            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=400,
                    body={"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}},
                )
                continue

            engine = getattr(obj, "engine", obj)
            gen_batch_fn = getattr(engine, "generate_batch", None)
            if not callable(gen_batch_fn) or _has_image_parts(msgs):
                fallback_items.append((idx, cid, mid, obj, body))
                continue

            try:
                default_ws = getattr(obj, "default_whitespace_flexible", _UNSET)
                kw = _gen_kwargs(body, default_whitespace_flexible=default_ws)
                kw.pop("batch_size", None)
                kw.pop("max_soft_tokens", None)
                kw["use_chat_template"] = bool(body.get("use_chat_template", True))
                norm_msgs, images = parse_openai_multimodal_messages(
                    msgs,
                    allow_local_image_files=bool(getattr(obj, "allow_local_image_files", False)),
                    allowed_image_roots=getattr(obj, "allowed_image_roots", None),
                )
                if images:
                    fallback_items.append((idx, cid, mid, obj, body))
                    continue
                raw_tools = body.get("tools")
                eff_msgs = [dict(m) for m in norm_msgs]
                if isinstance(raw_tools, list) and raw_tools:
                    if _fn_accepts_kwarg(gen_batch_fn, "tools"):
                        kw["tools"] = raw_tools
                    else:
                        eff_msgs = _inject_tools_system(eff_msgs, raw_tools)
                eff_kw = _filter_generate_batch_kwargs(gen_batch_fn, kw)
                sig = _kwarg_signature(eff_kw)
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=400,
                    body={"error": {"message": str(exc), "type": "invalid_request_error"}},
                )
                continue

            grouped.setdefault((mid, sig), []).append((idx, cid, str(raw_model or mid), eff_msgs, eff_kw))

        for (mid, _), entries in grouped.items():
            obj = self.chat_map[mid]
            extra_key = getattr(obj, "extra_key", None)
            for start in range(0, len(entries), self.chat_batch_chunk_size):
                if job.cancel_event.is_set():
                    return
                chunk = entries[start : start + self.chat_batch_chunk_size]
                prompts = [e[3] for e in chunk]
                kw = chunk[0][4]
                with self._lock:
                    job.hardware_batch_calls += 1
                try:
                    res = self._execute_generate_chunk(
                        job=job,
                        members=[e[0] for e in chunk],
                        model_id=mid,
                        obj=obj,
                        prompts=prompts,
                        kw=kw,
                        kind="chat",
                    )
                    res_items = list(res.items)
                    res_stats = client_stats(getattr(res, "stats", None), len(chunk))
                    if len(res_items) != len(chunk):
                        raise RuntimeError(f"generate_batch returned {len(res_items)} items for {len(chunk)} prompts")
                    for (it_idx, it_cid, req_lbl, _, _), gen_item in zip(chunk, res_items):
                        payload = build_chat_completion(req_lbl, gen_item, stats=res_stats, extra_key=extra_key)
                        self._record_openai_item(job, results_by_idx, it_idx, it_cid, status_code=200, body=payload)
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    if job.cancel_event.is_set():
                        return
                    for it_idx, it_cid, _, _, _ in chunk:
                        self._record_openai_item(
                            job,
                            results_by_idx,
                            it_idx,
                            it_cid,
                            status_code=500,
                            body={"error": {"message": str(exc), "type": "server_error"}},
                        )

        for idx, cid, mid, obj, body in fallback_items:
            if job.cancel_event.is_set():
                return
            if job.progress:
                job.progress.before_fallback()
            with self._lock:
                job.hardware_batch_calls += 1
            try:
                st, payload, _ = dispatch_chat_completion(obj, body, model_name=mid, lock=self.chat_locks[mid])
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=st,
                    body=(dict(payload) if isinstance(payload, Mapping) else {}),
                )
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=500,
                    body={"error": {"message": str(exc), "type": "server_error"}},
                )

    def _run_openai_completions_batch(
        self,
        job: OpenAIBatchJob,
        items: list[dict[str, Any]],
        results_by_idx: dict[int, tuple[bool, dict[str, Any]]],
    ) -> None:
        grouped: dict[tuple[str, str], list[tuple[int, str, str, str, dict[str, Any]]]] = {}
        fallback_items: list[tuple[int, str, str, Any, dict[str, Any]]] = []

        for idx, item in pending_rows(job, items, results_by_idx):
            if job.cancel_event.is_set():
                return
            cid = item["custom_id"]
            body = dict(item["body"])
            body["stream"] = False
            raw_model = body.get("model")
            mid, obj, err = self._resolve_chat_target(raw_model if isinstance(raw_model, str) else None)
            if err is not None or mid is None or obj is None:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=(err[0] if err else 404),
                    body=(err[1] if err else {"error": {"message": "Model not found", "type": "invalid_request_error"}}),
                )
                continue

            prompt = body.get("prompt")
            engine = getattr(obj, "engine", obj)
            gen_batch_fn = getattr(engine, "generate_batch", None)
            if isinstance(prompt, str) and callable(gen_batch_fn):
                try:
                    default_ws = getattr(obj, "default_whitespace_flexible", _UNSET)
                    kw = _completion_kwargs(body, engine, default_ws)
                    eff_kw = _filter_generate_batch_kwargs(gen_batch_fn, kw)
                    sig = _kwarg_signature(eff_kw)
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    self._record_openai_item(
                        job,
                        results_by_idx,
                        idx,
                        cid,
                        status_code=400,
                        body={"error": {"message": str(exc), "type": "invalid_request_error"}},
                    )
                    continue
                grouped.setdefault((mid, sig), []).append((idx, cid, str(raw_model or mid), prompt, eff_kw))
            else:
                fallback_items.append((idx, cid, mid, obj, body))

        for (mid, _), entries in grouped.items():
            obj = self.chat_map[mid]
            extra_key = getattr(obj, "extra_key", None)
            for start in range(0, len(entries), self.chat_batch_chunk_size):
                if job.cancel_event.is_set():
                    return
                chunk = entries[start : start + self.chat_batch_chunk_size]
                prompts = [e[3] for e in chunk]
                kw = chunk[0][4]
                with self._lock:
                    job.hardware_batch_calls += 1
                try:
                    res = self._execute_generate_chunk(
                        job=job,
                        members=[e[0] for e in chunk],
                        model_id=mid,
                        obj=obj,
                        prompts=prompts,
                        kw=kw,
                        kind="completions",
                    )
                    res_items = list(res.items)
                    if len(res_items) != len(chunk):
                        raise RuntimeError(f"generate_batch returned {len(res_items)} items for {len(chunk)} prompts")
                    res_stats = client_stats(getattr(res, "stats", None), len(chunk))
                    for (it_idx, it_cid, req_lbl, _, _), gen_item in zip(chunk, res_items):
                        payload = build_text_completion(req_lbl, [gen_item], stats=res_stats, extra_key=extra_key)
                        self._record_openai_item(job, results_by_idx, it_idx, it_cid, status_code=200, body=payload)
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    if job.cancel_event.is_set():
                        return
                    for it_idx, it_cid, _, _, _ in chunk:
                        self._record_openai_item(
                            job,
                            results_by_idx,
                            it_idx,
                            it_cid,
                            status_code=500,
                            body={"error": {"message": str(exc), "type": "server_error"}},
                        )

        for idx, cid, mid, obj, body in fallback_items:
            if job.cancel_event.is_set():
                return
            if job.progress:
                job.progress.before_fallback()
            with self._lock:
                job.hardware_batch_calls += 1
            try:
                st, payload, _ = dispatch_completion(obj, body, model_name=mid, lock=self.chat_locks[mid])
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=st,
                    body=(dict(payload) if isinstance(payload, Mapping) else {}),
                )
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=500,
                    body={"error": {"message": str(exc), "type": "server_error"}},
                )

    def _run_openai_responses_batch(
        self,
        job: OpenAIBatchJob,
        items: list[dict[str, Any]],
        results_by_idx: dict[int, tuple[bool, dict[str, Any]]],
    ) -> None:
        """Group compatible `/v1/responses` items into true `generate_batch` chunks."""
        grouped: dict[tuple[str, str], list[tuple[int, str, str, Any, list[dict[str, Any]], dict[str, Any]]]] = {}
        fallback_items: list[tuple[int, str, str, Any, dict[str, Any]]] = []

        for idx, item in pending_rows(job, items, results_by_idx):
            if job.cancel_event.is_set():
                return
            cid = item["custom_id"]
            body = dict(item["body"])
            body["stream"] = False
            raw_model = body.get("model")
            mid, obj, err = self._resolve_chat_target(raw_model if isinstance(raw_model, str) else None)
            if err is not None or mid is None or obj is None:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=(err[0] if err else 404),
                    body=(err[1] if err else {"error": {"message": "Model not found", "type": "invalid_request_error"}}),
                )
                continue

            if not job.progress and body.get("previous_response_id"):
                fallback_items.append((idx, cid, mid, obj, body))
                continue

            try:
                translated = translate_responses_request(body, resolved_model=mid, store=job.progress.turns if job.progress else self.response_store)
            except ResponsesAPIError as exc:
                self._record_openai_item(job, results_by_idx, idx, cid, status_code=exc.status, body=exc.to_payload())
                continue

            engine = getattr(obj, "engine", obj)
            gen_batch_fn = getattr(engine, "generate_batch", None)
            msgs = translated.openai_req["messages"]
            if not callable(gen_batch_fn) or _has_image_parts(msgs):
                fallback_items.append((idx, cid, mid, obj, body))
                continue

            try:
                default_ws = getattr(obj, "default_whitespace_flexible", _UNSET)
                kw = _gen_kwargs(translated.openai_req, default_whitespace_flexible=default_ws)
                kw.pop("batch_size", None)
                kw.pop("max_soft_tokens", None)
                kw["use_chat_template"] = True
                eff_msgs = [dict(m) for m in msgs]
                raw_tools = translated.openai_req.get("tools")
                if isinstance(raw_tools, list) and raw_tools:
                    if _fn_accepts_kwarg(gen_batch_fn, "tools"):
                        kw["tools"] = raw_tools
                    else:
                        eff_msgs = _inject_tools_system(eff_msgs, raw_tools)
                eff_kw = _filter_generate_batch_kwargs(gen_batch_fn, kw)
                sig = _kwarg_signature(eff_kw)
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=400,
                    body={"error": {"message": str(exc), "type": "invalid_request_error"}},
                )
                continue
            grouped.setdefault((mid, sig), []).append((idx, cid, str(raw_model or mid), translated, eff_msgs, eff_kw))

        for (mid, _), entries in grouped.items():
            obj = self.chat_map[mid]
            for start in range(0, len(entries), self.chat_batch_chunk_size):
                if job.cancel_event.is_set():
                    return
                chunk = entries[start : start + self.chat_batch_chunk_size]
                prompts = [e[4] for e in chunk]
                kw = chunk[0][5]
                with self._lock:
                    job.hardware_batch_calls += 1
                try:
                    res = self._execute_generate_chunk(
                        job=job,
                        members=[e[0] for e in chunk],
                        model_id=mid,
                        obj=obj,
                        prompts=prompts,
                        kw=kw,
                        kind="chat",
                    )
                    res_items = list(res.items)
                    if len(res_items) != len(chunk):
                        raise RuntimeError(f"generate_batch returned {len(res_items)} items for {len(chunk)} prompts")
                    res_stats = client_stats(getattr(res, "stats", None), len(chunk))
                    now_ts = int(time.time())
                    for (it_idx, it_cid, req_lbl, translated, _, _), gen_item in zip(chunk, res_items):
                        oai_pl = build_chat_completion(req_lbl, gen_item, stats=res_stats)
                        resp_obj = _format_nonstream_response(
                            response_id=f"resp_{uuid.uuid4().hex[:24]}",
                            created_at=now_ts,
                            model_label=req_lbl,
                            oai_payload=oai_pl,
                            translated=translated,
                            store=job.progress.turns if job.progress else self.response_store,
                        )
                        self._record_openai_item(job, results_by_idx, it_idx, it_cid, status_code=200, body=resp_obj)
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    if job.cancel_event.is_set():
                        return
                    for it_idx, it_cid, _, _, _, _ in chunk:
                        self._record_openai_item(
                            job,
                            results_by_idx,
                            it_idx,
                            it_cid,
                            status_code=500,
                            body={"error": {"message": str(exc), "type": "server_error"}},
                        )

        for idx, cid, mid, obj, body in fallback_items:
            if job.cancel_event.is_set():
                return
            if job.progress:
                job.progress.before_fallback()
            with self._lock:
                job.hardware_batch_calls += 1
            try:
                st, payload, _, _ = dispatch_responses_request(
                    obj,
                    body,
                    model_name=mid,
                    lock=self.chat_locks[mid],
                    store=job.progress.turns if job.progress else self.response_store,
                )
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=st,
                    body=(dict(payload) if isinstance(payload, Mapping) else {}),
                )
            except ResponsesAPIError as exc:
                self._record_openai_item(job, results_by_idx, idx, cid, status_code=exc.status, body=exc.to_payload())
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                self._record_openai_item(
                    job,
                    results_by_idx,
                    idx,
                    cid,
                    status_code=500,
                    body={"error": {"message": str(exc), "type": "server_error"}},
                )

    def _execute_anthropic_batch(self, batch_id: str) -> None:
        """Group compatible Anthropic batch requests and dispatch them through `generate_batch`."""
        with self._lock:
            job = self._anthropic_batches.get(batch_id)
            if job is None:
                return
            reqs = list(job.requests)

        results_by_idx: dict[int, dict[str, Any]] = {}
        grouped: dict[tuple[str, str], list[tuple[int, str, Any, list[dict[str, Any]], dict[str, Any]]]] = {}
        fallback_items: list[tuple[int, str, str, Any, dict[str, Any]]] = []

        expired = False
        if self.journal:
            results_by_idx.update(self._restart(job))
            expired = len(results_by_idx) < len(reqs) and time.time() >= job.progress.record.expires_at

        def _mark_errored(idx: int, cid: str, err_type: str, msg: str) -> None:
            self._record(job, results_by_idx, idx, {
                "custom_id": cid, "result": {
                    "type": "errored", "error": build_anthropic_error(msg, error_type=err_type),
                },
            })

        def _mark_succeeded(idx: int, cid: str, msg_obj: dict[str, Any]) -> None:
            self._record(job, results_by_idx, idx, {
                "custom_id": cid, "result": {"type": "succeeded", "message": msg_obj},
            })

        for idx, item in pending_rows(job, reqs, results_by_idx):
            if job.cancel_event.is_set() or expired:
                break
            cid = item["custom_id"]
            params = dict(item["params"])
            params["stream"] = False
            raw_model = params.get("model")
            mid, obj, err = self._resolve_chat_target(raw_model if isinstance(raw_model, str) else None)
            if err is not None or mid is None or obj is None:
                err_code = err[0] if err else 404
                err_msg = err[1].get("error", {}).get("message", "Model not found") if err else "Model not found"
                _mark_errored(idx, cid, anthropic_error_type_for_status(err_code), str(err_msg))
                continue

            try:
                translated = translate_anthropic_request(
                    params,
                    default_model=mid,
                    require_max_tokens=True,
                    canonicalize_tool_order=True,
                )
            except AnthropicAPIError as exc:
                _mark_errored(idx, cid, exc.error_type, exc.message)
                continue

            engine = getattr(obj, "engine", obj)
            gen_batch_fn = getattr(engine, "generate_batch", None)
            if not callable(gen_batch_fn) or _has_image_parts(translated.messages):
                fallback_items.append((idx, cid, mid, obj, params))
                continue

            try:
                default_ws = getattr(obj, "default_whitespace_flexible", _UNSET)
                oai_req = translated.to_openai_request()
                kw = _gen_kwargs(oai_req, default_whitespace_flexible=default_ws)
                kw.pop("batch_size", None)
                kw.pop("max_soft_tokens", None)
                kw["use_chat_template"] = True
                if translated.top_k is not None:
                    kw["top_k"] = translated.top_k
                if translated.stop_sequences:
                    kw["stop"] = list(translated.stop_sequences)
                eff_msgs = [dict(m) for m in translated.messages]
                if translated.tools:
                    if _fn_accepts_kwarg(gen_batch_fn, "tools"):
                        kw["tools"] = translated.tools
                    else:
                        eff_msgs = _inject_tools_system(eff_msgs, translated.tools)
                eff_kw = _filter_generate_batch_kwargs(gen_batch_fn, kw)
                sig = _kwarg_signature(eff_kw)
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                _mark_errored(idx, cid, "invalid_request_error", str(exc))
                continue
            grouped.setdefault((mid, sig), []).append((idx, cid, translated, eff_msgs, eff_kw))

        for (mid, _), entries in grouped.items():
            obj = self.chat_map[mid]
            for start in range(0, len(entries), self.chat_batch_chunk_size):
                if job.cancel_event.is_set():
                    break
                chunk = entries[start : start + self.chat_batch_chunk_size]
                prompts = [e[3] for e in chunk]
                kw = chunk[0][4]
                t0 = time.perf_counter()
                with self._lock:
                    job.hardware_batch_calls += 1
                try:
                    res = self._execute_generate_chunk(
                        job=job,
                        members=[e[0] for e in chunk],
                        model_id=mid,
                        obj=obj,
                        prompts=prompts,
                        kw=kw,
                        kind="chat",
                    )
                    res_items = list(res.items)
                    if len(res_items) != len(chunk):
                        raise RuntimeError(f"generate_batch returned {len(res_items)} items for {len(chunk)} prompts")
                    res_stats = client_stats(getattr(res, "stats", None), len(chunk))
                    for (it_idx, it_cid, translated, _, _), gen_item in zip(chunk, res_items):
                        msg_obj, _ = build_anthropic_message(
                            translated.model,
                            gen_item,
                            stats=res_stats,
                            stop_sequences=translated.stop_sequences,
                            request_start_perf=t0,
                            tracker=self._prefill_tracker,
                            prefix_hash=translated.canonical_prefix_hash,
                            cache_breakpoints=len(translated.cache_breakpoints),
                        )
                        _mark_succeeded(it_idx, it_cid, msg_obj)
                except (RecoveryPending, JournalError, sqlite3.Error):
                    raise
                except Exception as exc:
                    if job.cancel_event.is_set():
                        break
                    for it_idx, it_cid, _, _, _ in chunk:
                        _mark_errored(it_idx, it_cid, "api_error", str(exc))

        for idx, cid, mid, obj, params in fallback_items:
            if job.cancel_event.is_set():
                break
            if job.progress:
                job.progress.before_fallback()
            with self._lock:
                job.hardware_batch_calls += 1
            try:
                res = dispatch_anthropic_messages(
                    obj,
                    params,
                    model_name=mid,
                    lock=self.chat_locks[mid],
                    prefill_rate_tracker=self._prefill_tracker,
                )
                if res.status == 200 and isinstance(res.payload, Mapping):
                    _mark_succeeded(idx, cid, dict(res.payload))
                else:
                    err_obj = res.payload.get("error", {}) if isinstance(res.payload, Mapping) else {}
                    _mark_errored(
                        idx,
                        cid,
                        str(err_obj.get("type") or anthropic_error_type_for_status(res.status)),
                        str(err_obj.get("message") or "Anthropic message batch error"),
                    )
            except (RecoveryPending, JournalError, sqlite3.Error):
                raise
            except Exception as exc:
                _mark_errored(idx, cid, "api_error", str(exc))

        expired = expired and not job.cancel_event.is_set()
        # Messages always returns a row for every original ordinal.
        for idx, item in enumerate(reqs):
            if idx not in results_by_idx:
                results_by_idx[idx] = {
                    "custom_id": item["custom_id"],
                    "result": {"type": "expired" if expired else "canceled"},
                }
                with self._lock:
                    job.processing_count = max(0, job.processing_count - 1)
                    if expired:
                        job.expired_count += 1
                    else:
                        job.canceled_count += 1

        jsonl_lines = [json.dumps(results_by_idx[i], ensure_ascii=False) for i in range(len(reqs))]
        if self.journal:
            with self._lock:
                status = "cancelled" if job.cancel_event.is_set() else "expired" if expired else "completed"
                self._finish_durable(job, status, ("\n".join(jsonl_lines) + "\n").encode())
            return
        res_rec = self.file_store.create_file(
            ("\n".join(jsonl_lines) + "\n").encode("utf-8"),
            filename=f"{batch_id}_results.jsonl",
            purpose="anthropic_batch_results",
        )
        with self._lock:
            job.results_file_id = res_rec.file_id
            job.processing_count = 0
            job.processing_status = "ended"
            job.ended_at = _iso_utc()


def _read_raw_body(handler: JsonHTTPHandler, *, max_bytes: int) -> bytes | None:
    try:
        te = str(handler.headers.get("Transfer-Encoding", "")).lower()
        if "chunked" in te:
            raw_bytes = handler._read_chunked_body(max_bytes=max_bytes)
            if len(raw_bytes) > max_bytes:
                handler.close_connection = True
                raise _PayloadTooLargeError(f"Request body exceeds limit ({max_bytes} bytes)")
            return raw_bytes
        raw_len = handler.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header")
        length = int(raw_len)
        if length < 0:
            raise ValueError("Negative Content-Length")
        if length > max_bytes:
            handler.close_connection = True
            raise _PayloadTooLargeError(f"Request body ({length} bytes) exceeds limit ({max_bytes} bytes)")
        return handler._read_exact(length) if length > 0 else b""
    except _PayloadTooLargeError as exc:
        handler.close_connection = True
        handler._send_error(413, str(exc))
        return None
    except Exception as exc:
        handler._send_error(400, f"Invalid request body: {exc}")
        return None


def _request_base_url(handler: JsonHTTPHandler) -> str | None:
    host = (handler.headers.get("Host") or "").strip()
    if host and _SAFE_HOST_HEADER_RE.match(host):
        return f"http://{host}"
    return None


def attach_batch_routes(
    handler_cls: type[JsonHTTPHandler],
    *,
    chat_adapter: Any | None = None,
    embedding_engine: Any | None = None,
    embedding_model_name: str | None = None,
    chat_engines: Mapping[str, Any] | None = None,
    embedding_engines: Mapping[str, Any] | None = None,
    default_chat_model: str | None = None,
    default_embedding_model: str | None = None,
    model_aliases: Mapping[str, str] | None = None,
    response_store: ResponseStore | None = None,
    batch_manager: BatchManager | None = None,
    storage_dir: str | Path | None = None,
    fast_worker_executor: FastWorkerBatchExecutor | None = None,
    model_batch_targets: Mapping[str, BatchChunkTarget] | None = None,
) -> type[JsonHTTPHandler]:
    """Attach OpenAI `/v1/files`, `/v1/batches`, and Anthropic `/v1/messages/batches` routes.

    MUST wrap outside `attach_anthropic_routes` so `/v1/messages/batches*` is intercepted
    before `attach_anthropic_routes`'s `/v1/messages/*` 404 catch-all.
    """
    chat_map: dict[str, Any] = dict(chat_engines or {})
    if chat_adapter is not None:
        cid = str(getattr(chat_adapter, "model_name", "fast-chat"))
        chat_map.setdefault(cid, chat_adapter)
        if default_chat_model is None:
            default_chat_model = cid

    emb_map: dict[str, Any] = dict(embedding_engines or {})
    if embedding_engine is not None:
        eid = str(embedding_model_name or getattr(embedding_engine, "model_name", "fast-embedding"))
        emb_map.setdefault(eid, embedding_engine)
        if default_embedding_model is None:
            default_embedding_model = eid

    mgr = batch_manager or BatchManager(
        chat_engines=chat_map,
        embedding_engines=emb_map,
        default_chat_model=default_chat_model,
        default_embedding_model=default_embedding_model,
        model_aliases=model_aliases,
        response_store=response_store,
        storage_dir=storage_dir,
        fast_worker_executor=fast_worker_executor,
        model_batch_targets=model_batch_targets,
    )

    class BatchAugmentedHandler(handler_cls):  # type: ignore[valid-type, misc]
        _batch_manager = mgr

        def _send_raw_bytes(self, status: int, content_type: str, data: bytes, *, extra_headers: Mapping[str, str] | None = None) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(str(hk), str(hv))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            clean_path = parts.path
            qs = parse_qs(parts.query)

            # OpenAI Files
            if clean_path in ("/v1/files", "/files"):
                purpose = (qs.get("purpose") or [None])[0]
                self._send_json(200, {"object": "list", "data": mgr.file_store.list_files(purpose=purpose), "has_more": False})
                return
            for fprefix in ("/v1/files/", "/files/"):
                if clean_path.startswith(fprefix):
                    rest = clean_path[len(fprefix) :]
                    if rest.endswith("/content"):
                        fid = unquote(rest[: -len("/content")]).strip("/")
                        data = mgr.file_store.read_bytes(fid)
                        if data is None:
                            self._send_error(404, f"File `{fid}` not found")
                            return
                        self._send_raw_bytes(200, "application/jsonl", data)
                        return
                    fid = unquote(rest).strip("/")
                    if "/" not in fid:
                        rec = mgr.file_store.get_file(fid)
                        if rec is None:
                            self._send_error(404, f"File `{fid}` not found")
                            return
                        self._send_json(200, rec.to_openai_dict())
                        return

            # OpenAI Batches
            if clean_path in ("/v1/batches", "/batches"):
                raw_lim = (qs.get("limit") or ["20"])[0]
                try:
                    lim = int(raw_lim)
                except ValueError:
                    self._send_error(400, "`limit` must be an integer")
                    return
                rows = mgr.list_openai_batches(limit=lim)
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": rows,
                        "first_id": rows[0]["id"] if rows else None,
                        "last_id": rows[-1]["id"] if rows else None,
                        "has_more": False,
                    },
                )
                return
            for bprefix in ("/v1/batches/", "/batches/"):
                if clean_path.startswith(bprefix):
                    bid = unquote(clean_path[len(bprefix) :]).strip("/")
                    if "/" not in bid:
                        job_dict = mgr.get_openai_batch_dict(bid)
                        if job_dict is None:
                            self._send_error(404, f"Batch `{bid}` not found")
                            return
                        self._send_json(200, job_dict)
                        return

            # Anthropic Message Batches
            anth_ver = sanitize_anthropic_version(self.headers.get("anthropic-version"))
            if clean_path in ("/v1/messages/batches", "/messages/batches"):
                raw_lim = (qs.get("limit") or ["20"])[0]
                try:
                    lim = int(raw_lim)
                except ValueError:
                    send_anthropic_json(
                        self,
                        400,
                        build_anthropic_error("`limit` must be an integer"),
                        extra_headers={"anthropic-version": anth_ver},
                    )
                    return
                rows = mgr.list_anthropic_batches(limit=lim, base_url=_request_base_url(self))
                send_anthropic_json(
                    self,
                    200,
                    {
                        "data": rows,
                        "has_more": False,
                        "first_id": rows[0]["id"] if rows else None,
                        "last_id": rows[-1]["id"] if rows else None,
                    },
                    extra_headers={"anthropic-version": anth_ver},
                )
                return
            for aprefix in ("/v1/messages/batches/", "/messages/batches/"):
                if clean_path.startswith(aprefix):
                    rest = clean_path[len(aprefix) :]
                    if rest.endswith("/results"):
                        bid = unquote(rest[: -len("/results")]).strip("/")
                        state, data = mgr.read_anthropic_results_bytes(bid)
                        if state == "not_found":
                            send_anthropic_json(
                                self,
                                404,
                                build_anthropic_error(f"Message batch `{bid}` not found", error_type="not_found_error"),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        if state == "failed":
                            send_anthropic_json(self, 500, build_anthropic_error(
                                "Batch results unavailable", error_type="api_error"))
                            return
                        if state == "in_progress":
                            send_anthropic_json(
                                self,
                                409,
                                build_anthropic_error(
                                    f"Message batch `{bid}` is still processing",
                                    error_type="invalid_request_error",
                                ),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        self._send_raw_bytes(
                            200,
                            "application/x-jsonl",
                            data or b"",
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return
                    bid = unquote(rest).strip("/")
                    if "/" not in bid:
                        job_dict = mgr.get_anthropic_batch_dict(bid, base_url=_request_base_url(self))
                        if job_dict is None:
                            send_anthropic_json(
                                self,
                                404,
                                build_anthropic_error(f"Message batch `{bid}` not found", error_type="not_found_error"),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        send_anthropic_json(
                            self,
                            200,
                            job_dict,
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return

            super().do_GET()

        def do_DELETE(self) -> None:
            clean_path = urlsplit(self.path).path
            for fprefix in ("/v1/files/", "/files/"):
                if clean_path.startswith(fprefix):
                    fid = unquote(clean_path[len(fprefix) :]).strip("/")
                    if "/" not in fid:
                        try:
                            deleted = mgr.file_store.delete_file(fid)
                        except JournalError as exc:
                            self._send_error(409, str(exc))
                            return
                        if not deleted:
                            self._send_error(404, f"File `{fid}` not found")
                            return
                        self._send_json(200, {"id": fid, "object": "file", "deleted": True})
                        return

            anth_ver = sanitize_anthropic_version(self.headers.get("anthropic-version"))
            for aprefix in ("/v1/messages/batches/", "/messages/batches/"):
                if clean_path.startswith(aprefix):
                    bid = unquote(clean_path[len(aprefix) :]).strip("/")
                    if "/" not in bid:
                        found, deleted = mgr.delete_anthropic_batch(bid)
                        if not found:
                            send_anthropic_json(
                                self,
                                404,
                                build_anthropic_error(f"Message batch `{bid}` not found", error_type="not_found_error"),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        if not deleted:
                            send_anthropic_json(
                                self,
                                409,
                                build_anthropic_error(f"Message batch `{bid}` cannot be deleted while in progress"),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        send_anthropic_json(
                            self,
                            200,
                            {"id": bid, "type": "message_batch_deleted"},
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return

            parent_del = getattr(super(), "do_DELETE", None)
            if callable(parent_del):
                parent_del()
                return
            self._send_error(404, f"Not found: {self.path}")

        def do_POST(self) -> None:
            clean_path = urlsplit(self.path).path

            # OpenAI Files upload (`multipart/form-data` or raw JSON fallback)
            if clean_path in ("/v1/files", "/files"):
                ctype = str(self.headers.get("Content-Type") or "")
                raw = _read_raw_body(self, max_bytes=mgr.file_store.max_file_bytes)
                if raw is None:
                    return
                try:
                    if "multipart/form-data" in ctype.lower():
                        fields, files = parse_multipart_form_data(ctype, raw)
                        purpose = str(fields.get("purpose") or "batch").strip()
                        if "file" not in files:
                            raise ValueError("Multipart upload missing `file` field")
                        filename, file_bytes = files["file"]
                    else:
                        obj = json.loads(raw.decode("utf-8"))
                        if not isinstance(obj, Mapping):
                            raise ValueError("Expected multipart/form-data or JSON object")
                        purpose = str(obj.get("purpose") or "batch").strip()
                        filename = str(obj.get("filename") or "batch.jsonl")
                        content_str = obj.get("content")
                        if not isinstance(content_str, str):
                            raise ValueError("JSON file upload requires string `content`")
                        file_bytes = content_str.encode("utf-8")
                    rec = mgr.file_store.create_file(file_bytes, filename=filename, purpose=purpose)
                    self._send_json(200, rec.to_openai_dict())
                except JournalFull as exc:
                    self._send_error(429, str(exc))
                except _PayloadTooLargeError as exc:
                    self.close_connection = True
                    self._send_error(413, str(exc))
                except Exception as exc:
                    self._send_error(400, str(exc))
                return

            # OpenAI Batches create & cancel
            if clean_path in ("/v1/batches", "/batches"):
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    job = mgr.create_openai_batch(req)
                    snap = mgr.get_openai_batch_dict(job.batch_id) or job.to_openai_dict()
                    self._send_json(200, snap)
                except JournalFull as exc:
                    self._send_error(429, str(exc))
                except KeyError as exc:
                    self._send_error(404, str(exc.args[0] if exc.args else exc))
                except ValueError as exc:
                    self._send_error(400, str(exc))
                except Exception as exc:
                    self._send_error(500, str(exc), err_type="server_error")
                return

            for bprefix in ("/v1/batches/", "/batches/"):
                if clean_path.startswith(bprefix) and clean_path.endswith("/cancel"):
                    bid = unquote(clean_path[len(bprefix) : -len("/cancel")]).strip("/")
                    if "/" not in bid:
                        job_dict = mgr.cancel_openai_batch_dict(bid)
                        if job_dict is None:
                            self._send_error(404, f"Batch `{bid}` not found")
                            return
                        self._send_json(200, job_dict)
                        return

            # Anthropic Message Batches create & cancel
            anth_ver = sanitize_anthropic_version(self.headers.get("anthropic-version"))
            if clean_path in ("/v1/messages/batches", "/messages/batches"):
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    job = mgr.create_anthropic_batch(req)
                    base = _request_base_url(self)
                    snap = mgr.get_anthropic_batch_dict(job.batch_id, base_url=base) or job.to_anthropic_dict(base_url=base)
                    send_anthropic_json(
                        self,
                        200,
                        snap,
                        extra_headers={"anthropic-version": anth_ver},
                    )
                except JournalFull as exc:
                    send_anthropic_json(self, 429, build_anthropic_error(str(exc), error_type="rate_limit_error"))
                except AnthropicAPIError as exc:
                    send_anthropic_json(
                        self,
                        exc.status,
                        exc.to_payload(),
                        extra_headers={"anthropic-version": anth_ver},
                    )
                except Exception as exc:
                    send_anthropic_json(
                        self,
                        500,
                        build_anthropic_error(str(exc), error_type="api_error"),
                        extra_headers={"anthropic-version": anth_ver},
                    )
                return

            for aprefix in ("/v1/messages/batches/", "/messages/batches/"):
                if clean_path.startswith(aprefix) and clean_path.endswith("/cancel"):
                    bid = unquote(clean_path[len(aprefix) : -len("/cancel")]).strip("/")
                    if "/" not in bid:
                        job_dict = mgr.cancel_anthropic_batch_dict(bid, base_url=_request_base_url(self))
                        if job_dict is None:
                            send_anthropic_json(
                                self,
                                404,
                                build_anthropic_error(f"Message batch `{bid}` not found", error_type="not_found_error"),
                                extra_headers={"anthropic-version": anth_ver},
                            )
                            return
                        send_anthropic_json(
                            self,
                            200,
                            job_dict,
                            extra_headers={"anthropic-version": anth_ver},
                        )
                        return

            super().do_POST()

    BatchAugmentedHandler.__name__ = f"Batch{handler_cls.__name__}"
    return BatchAugmentedHandler


__all__ = [
    "AnthropicBatchJob",
    "BatchFileStore",
    "BatchManager",
    "DEFAULT_CHAT_BATCH_CHUNK_SIZE",
    "DEFAULT_EMBED_BATCH_TEXTS",
    "DEFAULT_MAX_BATCH_FILE_BYTES",
    "OpenAIBatchJob",
    "SUPPORTED_OPENAI_BATCH_ENDPOINTS",
    "StoredFileRecord",
    "attach_batch_routes",
    "parse_multipart_form_data",
]
