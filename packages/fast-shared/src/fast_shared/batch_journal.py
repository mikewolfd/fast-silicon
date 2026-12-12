"""Single-writer local batch storage. Closing releases ownership without cancelling work.

The gateway supplies validated inputs and formats protocol-specific results. Output
reservations cover both serialized row records and final files. The byte limit is
a logical payload quota, excluding SQLite pages and transaction overhead. Nothing
expires merely because the gateway was down. Resolve running jobs before marking
a batch expired. Terminal records retain the input ID after explicit file deletion.
Outputs are pinned until their batch records are deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any


_MAX_FILE_BYTES = 128 << 20
_PAGE_SIZE = 256

_SCHEMA = """
BEGIN;
CREATE TABLE files(
    file_id TEXT PRIMARY KEY, filename TEXT, purpose TEXT,
    num_bytes INTEGER, created_at INTEGER, sha256 TEXT
);
-- Only names registered here, never a glob of the storage directory, may be collected.
CREATE TABLE garbage(file_id TEXT PRIMARY KEY);
CREATE TABLE batches(
    batch_id TEXT PRIMARY KEY, protocol TEXT, created_at INTEGER, expires_at INTEGER,
    input_file_id TEXT NOT NULL, options BLOB, identity BLOB,
    status TEXT, cancelling_at INTEGER, ended_at INTEGER,
    output_file_id TEXT REFERENCES files, error_file_id TEXT REFERENCES files,
    payload_bytes INTEGER, reserved_bytes INTEGER, reserved_files INTEGER
);
CREATE TRIGGER pin_active_inputs BEFORE DELETE ON files
WHEN EXISTS (SELECT 1 FROM batches WHERE input_file_id = OLD.file_id AND ended_at IS NULL)
BEGIN
    SELECT RAISE(ABORT, 'active batch input');
END;
CREATE TABLE items(
    batch_id TEXT REFERENCES batches ON DELETE CASCADE, ordinal INTEGER,
    custom_id TEXT, result BLOB, response BLOB,
    PRIMARY KEY(batch_id, ordinal), UNIQUE(batch_id, custom_id)
);
-- A serial batch has at most one submitted group. Keep the history for
-- reconciliation and delete local artifacts only after the row transaction.
CREATE TABLE dispatch(
    batch_id TEXT REFERENCES batches ON DELETE CASCADE,
    ordinals TEXT NOT NULL, state BLOB NOT NULL, committed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(batch_id, ordinals)
);
CREATE UNIQUE INDEX active_dispatch ON dispatch(batch_id) WHERE committed=0;
PRAGMA user_version = 1;
COMMIT;
"""


class JournalError(RuntimeError):
    """An unsafe state transition or an unreadable journal."""


class JournalFull(JournalError):
    """Admission or publication would exceed the configured limits."""


@dataclass(frozen=True)
class FileRecord:
    file_id: str
    filename: str
    purpose: str
    num_bytes: int
    created_at: int
    sha256: str


@dataclass(frozen=True)
class BatchRecord:
    batch_id: str
    protocol: str
    created_at: int
    expires_at: int
    input_file_id: str
    options: dict[str, Any]
    identity: dict[str, Any]
    status: str
    cancelling_at: int | None
    ended_at: int | None
    output_file_id: str | None
    error_file_id: str | None
    payload_bytes: int
    reserved_bytes: int
    reserved_files: int


@dataclass(frozen=True)
class RowResult:
    ordinal: int
    result: dict[str, Any]
    response: dict[str, Any] | None = None


@dataclass(frozen=True)
class RowMetadata:
    ordinal: int
    custom_id: str
    committed: bool


@dataclass(frozen=True)
class JournalRow:
    ordinal: int
    custom_id: str
    result: dict[str, Any] | None
    response: dict[str, Any] | None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _encode(obj: dict[str, Any]) -> bytes:
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _private_fd(path: Path, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o077 or info.st_nlink != 1):
        os.close(fd)
        raise JournalError("Expected a private journal file")
    return fd


class BatchJournal:
    def __init__(
        self, storage_dir: str | Path, *, max_files: int = 128, max_batches: int = 128,
        max_bytes: int = 16 << 30, max_file_bytes: int = _MAX_FILE_BYTES,
    ) -> None:
        if min(max_files, max_batches, max_bytes, max_file_bytes) <= 0:
            raise ValueError("Journal limits must be positive")
        self._max_files, self._max_batches = max_files, max_batches
        self._max_bytes, self._max_file_bytes = max_bytes, min(max_file_bytes, _MAX_FILE_BYTES)
        self._lock = threading.RLock()
        self._dir = Path(storage_dir).expanduser().absolute() / ".batch-journal"
        # The private directory is the durable marker, even after deleting the last file.
        try:
            self._dir.mkdir(mode=0o700, parents=True)
            initialize = True
        except FileExistsError:
            initialize = False
        info = self._dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise JournalError("Expected a private journal directory")
        self._owner = _private_fd(self._dir / "writer.lock", os.O_RDWR | os.O_CREAT)
        try:
            try:
                from fast_shared.gpu_queue import acquire_exclusive_fd
                acquire_exclusive_fd(self._owner)
            except BlockingIOError as exc:
                raise JournalError("Batch journal already has a writer") from exc
            path = self._dir / "journal.sqlite3"
            try:
                flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if initialize else 0)
                os.close(_private_fd(path, flags))
                self._db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, check_same_thread=False)
                self._open(path, initialize)
            except (FileNotFoundError, sqlite3.DatabaseError) as exc:
                raise JournalError("Missing or unreadable journal database") from exc
        except BaseException:
            self.close()
            raise

    def _open(self, path: Path, initialize: bool) -> None:
        db = self._db
        db.row_factory = sqlite3.Row
        version = db.execute("PRAGMA user_version").fetchone()[0]
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=EXTRA")
        db.execute("PRAGMA fullfsync=ON")
        if initialize:
            db.executescript(_SCHEMA)
        elif version != 1:
            raise JournalError(f"Unsupported batch journal version {version}")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='dispatch'").fetchone():
            # Upgrade the standalone journal produced before gateway integration.
            db.executescript("BEGIN;\n" + _SCHEMA[_SCHEMA.index("CREATE TABLE dispatch"):])
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        if path.stat().st_size < pages * page_size:
            raise JournalError("Truncated journal database")
        if db.execute("PRAGMA foreign_key_check").fetchone() or db.execute(
            """SELECT 1 FROM batches WHERE ended_at IS NULL
               AND input_file_id NOT IN (SELECT file_id FROM files) LIMIT 1"""
        ).fetchone():
            raise JournalError("Missing batch dependency")
        _sync_dir(self._dir)
        _sync_dir(self._dir.parent)
        for record in self.list_files():
            self._read(record)
        self._collect()

    def __enter__(self) -> BatchJournal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._owner != -1:
                try:
                    if hasattr(self, "_db"):
                        self._db.close()
                finally:
                    os.close(self._owner)
                    self._owner = -1

    def _checkpoint(self, point: str) -> None:
        """Fault injection point for abrupt process exit in recovery tests."""

    @contextmanager
    def _transaction(self, operation: str) -> Iterator[None]:
        with self._db:
            yield
            self._checkpoint(operation + ".before_commit")
        self._checkpoint(operation + ".committed")

    def _admit(self, files: int, size: int, *, batch: bool = False) -> None:
        self._collect()
        count, used = self._db.execute("SELECT count(*), total(num_bytes) FROM files").fetchone()
        batches, slots, allocated = self._db.execute(
            "SELECT count(*), total(reserved_files), total(payload_bytes + reserved_bytes) FROM batches"
        ).fetchone()
        if (count + slots + files > self._max_files or used + allocated + size > self._max_bytes
                or batches + batch > self._max_batches):
            raise JournalFull("Batch journal capacity exhausted")

    def _path(self, file_id: str) -> Path:
        if not re.fullmatch(r"file-[0-9a-f]{32}", file_id):
            raise JournalError("Invalid journal file ID")
        return self._dir / (file_id + ".bin")

    def _read(self, file: FileRecord) -> bytes:
        if not _is_int(file.num_bytes) or not 0 <= file.num_bytes <= _MAX_FILE_BYTES:
            raise JournalError("Invalid journal file size")
        try:
            with os.fdopen(_private_fd(self._path(file.file_id), os.O_RDONLY), "rb") as stream:
                if os.fstat(stream.fileno()).st_size != file.num_bytes:
                    raise JournalError("Journal file failed integrity check")
                data = stream.read(file.num_bytes + 1)
        except OSError as exc:
            raise JournalError("Unreadable journal file") from exc
        if len(data) != file.num_bytes or hashlib.sha256(data).hexdigest() != file.sha256:
            raise JournalError("Journal file failed integrity check")
        return data

    def _collect(self) -> None:
        # Markers survive a crash between the metadata commit and unlink, in either direction.
        with self._db:
            for (file_id,) in self._db.execute("SELECT file_id FROM garbage").fetchall():
                if self.get_file(file_id) is not None:
                    raise JournalError("Refusing to collect a referenced journal file")
                path = self._path(file_id)
                path.with_suffix(".tmp").unlink(missing_ok=True)
                path.unlink(missing_ok=True)
                _sync_dir(self._dir)
                self._db.execute("DELETE FROM garbage WHERE file_id=?", (file_id,))

    @contextmanager
    def _publish(self, operation: str, files: list[tuple[FileRecord, bytes]]) -> Iterator[None]:
        # Commit ownership of temporary names first. Publishing files and their
        # batch references together removes these markers in the same transaction.
        for file, _ in files:
            path = self._path(file.file_id)
            if os.path.lexists(path) or os.path.lexists(path.with_suffix(".tmp")):
                raise JournalError("Journal file name already in use")
        with self._db:
            self._db.executemany("INSERT INTO garbage VALUES (?)", [(f.file_id,) for f, _ in files])
        try:
            for file, content in files:
                path = self._path(file.file_id)
                temp = path.with_suffix(".tmp")
                with os.fdopen(_private_fd(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                self._checkpoint("file.synced")
                os.replace(temp, path)
                self._checkpoint("file.renamed")
            if files:
                _sync_dir(self._dir)
            with self._transaction(operation):
                for file, _ in files:
                    self._db.execute("INSERT INTO files VALUES (?,?,?,?,?,?)", astuple(file))
                    self._db.execute("DELETE FROM garbage WHERE file_id=?", (file.file_id,))
                yield
        except BaseException:
            self._collect()
            raise

    def _file(self, content: bytes, filename: str, purpose: str) -> FileRecord:
        if len(content) > self._max_file_bytes:
            raise JournalFull("Batch file exceeds size limit")
        return FileRecord("file-" + uuid.uuid4().hex, filename, purpose, len(content),
                          int(time.time()), hashlib.sha256(content).hexdigest())

    def create_file(self, content: bytes, *, filename: str, purpose: str) -> FileRecord:
        with self._lock:
            file = self._file(content, filename, purpose)
            self._admit(1, file.num_bytes)
            with self._publish("file", [(file, content)]):
                return file

    def get_file(self, file_id: str) -> FileRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM files WHERE file_id=?", (file_id,)).fetchone()
            return FileRecord(**row) if row else None

    def list_files(self) -> list[FileRecord]:
        with self._lock:
            return [FileRecord(**r) for r in self._db.execute("SELECT * FROM files ORDER BY rowid DESC")]

    def read_bytes(self, file_id: str) -> bytes | None:
        with self._lock:
            file = self.get_file(file_id)
            return self._read(file) if file else None

    def delete_file(self, file_id: str) -> bool:
        with self._lock:
            try:
                with self._transaction("delete_file"):
                    deleted = self._db.execute("DELETE FROM files WHERE file_id=?", (file_id,)).rowcount
                    if deleted:
                        self._db.execute("INSERT INTO garbage VALUES (?)", (file_id,))
            except sqlite3.IntegrityError as exc:
                raise JournalError("File is pinned by a batch") from exc
            self._collect()
            return bool(deleted)

    def create_batch(
        self, batch_id: str, *, protocol: str, input_file_id: str, custom_ids: Sequence[str],
        options: dict[str, Any], identity: dict[str, Any], created_at: int, expires_at: int,
        reserve_bytes: int,
    ) -> BatchRecord:
        if not batch_id or protocol not in ("openai", "messages") or expires_at <= created_at:
            raise ValueError("Invalid batch metadata")
        if not custom_ids or any(not isinstance(c, str) or not c.strip() for c in custom_ids):
            raise ValueError("Expected nonempty custom IDs")
        if len(set(custom_ids)) != len(custom_ids):
            raise ValueError("Duplicate custom ID")
        if not 0 < reserve_bytes <= self._max_bytes:
            raise JournalFull("Invalid output reservation")
        slots = 2 if protocol == "openai" else 1
        opts, runtime = _encode(options), _encode(identity)
        payload = len(opts) + len(runtime) + sum(len(c.encode()) for c in custom_ids)
        with self._lock:
            self._admit(slots, payload + reserve_bytes, batch=True)
            if self.read_bytes(input_file_id) is None:
                raise JournalError("Unknown input file")
            with self._transaction("batch"):
                self._db.execute(
                    """INSERT INTO batches VALUES (?,?,?,?,?,?,?,'in_progress',NULL,NULL,NULL,NULL,?,?,?)""",
                    (batch_id, protocol, created_at, expires_at, input_file_id, opts, runtime,
                     payload, reserve_bytes, slots),
                )
                self._db.executemany(
                    "INSERT INTO items(batch_id, ordinal, custom_id) VALUES (?,?,?)",
                    ((batch_id, i, cid) for i, cid in enumerate(custom_ids)),
                )
            return self._require(batch_id)

    def get_batch(self, batch_id: str) -> BatchRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if not row:
                return None
            fields = dict(row)
            for k in ("options", "identity"):
                fields[k] = json.loads(fields[k])
            return BatchRecord(**fields)

    def _require(self, batch_id: str) -> BatchRecord:
        batch = self.get_batch(batch_id)
        if batch is None:
            raise KeyError(batch_id)
        return batch

    def list_batches(self) -> list[BatchRecord]:
        with self._lock:
            ids = self._db.execute("SELECT batch_id FROM batches ORDER BY rowid DESC")
            return [self._require(key) for (key,) in ids]

    def _row_page(self, batch_id: str, start: int, limit: int, *, metadata: bool) -> sqlite3.Cursor:
        if not _is_int(start) or not 0 <= start < 1 << 63:
            raise ValueError("Invalid starting ordinal")
        if not _is_int(limit) or not 1 <= limit <= _PAGE_SIZE:
            raise ValueError(f"Page limit must be between 1 and {_PAGE_SIZE}")
        if not self._db.execute("SELECT 1 FROM batches WHERE batch_id=?", (batch_id,)).fetchone():
            raise KeyError(batch_id)
        fields = "result IS NOT NULL" if metadata else "result,response"
        return self._db.execute(
            f"""SELECT ordinal,custom_id,{fields} FROM items
                WHERE batch_id=? AND ordinal>=? ORDER BY ordinal LIMIT ?""",
            (batch_id, start, limit),
        )

    def row_metadata(self, batch_id: str, *, start: int = 0, limit: int = _PAGE_SIZE) -> list[RowMetadata]:
        """Recover IDs and completion state from start (inclusive) without fetching results."""
        with self._lock:
            records = self._row_page(batch_id, start, limit, metadata=True)
            return [RowMetadata(i, cid, bool(done)) for i, cid, done in records]

    def rows(self, batch_id: str, *, start: int = 0, limit: int = _PAGE_SIZE) -> list[JournalRow]:
        """Read up to 256 rows. Resume with start=last.ordinal + 1 until an empty page."""
        with self._lock:
            records = self._row_page(batch_id, start, limit, metadata=False)
            return [JournalRow(i, cid, json.loads(r) if r else None, json.loads(s) if s else None)
                    for i, cid, r, s in records]

    def dispatches(self, batch_id: str, *, active_only: bool = False) -> list[tuple[list[int], dict]]:
        with self._lock:
            return [(json.loads(indices), json.loads(state)) for indices, state in self._db.execute(
                "SELECT ordinals,state FROM dispatch WHERE batch_id=? AND (committed=0 OR ?) ORDER BY rowid",
                (batch_id, not active_only),
            )]

    def save_dispatch(self, batch_id: str, ordinals: list[int], state: dict) -> None:
        with self._lock, self._transaction("dispatch"):
            batch = self._require(batch_id)
            if batch.ended_at is not None:
                raise JournalError("Batch already ended")
            key = json.dumps(ordinals)
            if not self._db.execute(
                """INSERT INTO dispatch(batch_id,ordinals,state) VALUES(?,?,?)
                   ON CONFLICT(batch_id,ordinals) DO UPDATE SET state=excluded.state WHERE committed=0""",
                (batch_id, key, _encode(state)),
            ).rowcount:
                raise JournalError("Group already committed")

    def stored_turns(self):
        """Read batch Responses entries in publication order, independently of result files."""
        with self._lock:
            for (value,) in self._db.execute(
                "SELECT response FROM items WHERE response IS NOT NULL ORDER BY json_extract(CAST(response AS TEXT),'$.at')"
            ):
                yield json.loads(value)

    def forget_turn(self, response_id: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE items SET response=NULL WHERE response IS NOT NULL "
                "AND json_extract(CAST(response AS TEXT),'$.response.id')=?", (response_id,),
            )

    def commit_rows(self, batch_id: str, results: Sequence[RowResult], *, dispatch: dict | None = None) -> None:
        with self._lock, self._transaction("rows"):
            batch = self._require(batch_id)
            if batch.status != "in_progress" or not results:
                raise JournalError("Batch cannot accept these results")
            if dispatch is None and self.dispatches(batch_id, active_only=True):
                raise JournalError("Cannot commit outside the active dispatch")
            if dispatch is not None:
                if dispatch.get("phase") != "terminal" or not self._db.execute(
                    "UPDATE dispatch SET committed=1 WHERE batch_id=? AND ordinals=? AND state=? AND committed=0",
                    (batch_id, json.dumps([r.ordinal for r in results]), _encode(dispatch)),
                ).rowcount:
                    raise JournalError("Stale or incomplete worker result")
            size = 0
            for row in results:
                result = _encode(row.result)
                response = _encode(row.response) if row.response is not None else None
                size += len(result) + len(response or b"")
                if size > batch.reserved_bytes:
                    raise JournalFull("Rows exceed output reservation")
                if not _is_int(row.ordinal):
                    raise JournalError("Expected integer ordinal")
                if not self._db.execute(
                    """UPDATE items SET result=?,response=?
                       WHERE batch_id=? AND ordinal=? AND result IS NULL""",
                    (result, response, batch_id, row.ordinal),
                ).rowcount:
                    raise JournalError("Unknown or already committed ordinal")
            self._db.execute(
                "UPDATE batches SET payload_bytes=payload_bytes+?, reserved_bytes=reserved_bytes-? WHERE batch_id=?",
                (size, size, batch_id),
            )

    def request_cancel(self, batch_id: str) -> BatchRecord:
        with self._lock:
            with self._transaction("cancel"):
                self._db.execute(
                    """UPDATE batches SET status='cancelling', cancelling_at=?
                       WHERE batch_id=? AND status='in_progress'""",
                    (int(time.time()), batch_id),
                )
            return self._require(batch_id)

    def finish(
        self, batch_id: str, status: str, *, output: bytes | None = None, errors: bytes | None = None,
    ) -> BatchRecord:
        """Publish already formatted artifacts after the gateway confirms teardown."""
        with self._lock:
            batch = self._require(batch_id)
            if batch.ended_at is not None or status not in ("completed", "failed", "expired", "cancelled"):
                raise JournalError("Invalid terminal transition")
            # A cancelled job may fail to publish results (e.g. quota exhaustion).
            # Retain the cancellation time, and expose an explicit terminal failure.
            if status != "failed" and (status == "cancelled") != (batch.status == "cancelling"):
                raise JournalError("Cancellation state changed")
            if status == "completed":
                if self._db.execute(
                    "SELECT 1 FROM items WHERE batch_id=? AND result IS NULL LIMIT 1", (batch_id,)
                ).fetchone() or not (output or errors):
                    raise JournalError("Incomplete batch results")
            messages = batch.protocol == "messages"
            if messages and (errors is not None or (status != "failed" and not output)):
                raise JournalError("Messages batches require a single results file")
            if len(output or b"") + len(errors or b"") > batch.reserved_bytes:
                raise JournalFull("Files exceed output reservation")
            files = []
            ids = []
            purpose = "anthropic_batch_results" if messages else "batch_output"
            for suffix, data in (("results" if messages else "output", output), ("errors", errors)):
                if data is None:
                    ids.append(None)
                else:
                    file = self._file(data, f"{batch_id}_{suffix}.jsonl", purpose)
                    files.append((file, data))
                    ids.append(file.file_id)
            self._collect()
            with self._publish("finish", files):
                for _, state in self.dispatches(batch_id, active_only=True):
                    if state.get("phase") != "terminal":
                        raise JournalError("Worker teardown unconfirmed")
                self._db.execute("UPDATE dispatch SET committed=1 WHERE batch_id=?", (batch_id,))
                self._db.execute(
                    """UPDATE batches SET status=?, ended_at=?, output_file_id=?, error_file_id=?,
                       reserved_files=0, reserved_bytes=0 WHERE batch_id=?""",
                    (status, int(time.time()), *ids, batch_id),
                )
            return self._require(batch_id)

    def delete_batch(self, batch_id: str, *, retire_files: bool = False) -> bool:
        with self._lock, self._transaction("delete_batch"):
            batch = self.get_batch(batch_id)
            if batch is None:
                return False
            if batch.ended_at is None:
                raise JournalError("Cannot delete an active batch")
            self._db.execute("DELETE FROM batches WHERE batch_id=?", (batch_id,))
            if retire_files:
                owned = [batch.output_file_id, batch.error_file_id]
                if batch.protocol == "messages":
                    owned.append(batch.input_file_id)
                for fid in owned:
                    if fid and self._db.execute(
                        """DELETE FROM files WHERE file_id=? AND NOT EXISTS (
                            SELECT 1 FROM batches WHERE input_file_id=? AND ended_at IS NULL
                        )""", (fid, fid),
                    ).rowcount:
                        self._db.execute("INSERT INTO garbage VALUES (?)", (fid,))
        if retire_files:
            with self._lock:
                self._collect()
        return True
