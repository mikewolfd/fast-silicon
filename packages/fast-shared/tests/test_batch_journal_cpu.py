"""Exercise the local journal independently of handlers, model engines and workers."""

from __future__ import annotations

import errno
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from fast_shared import batch_journal
from fast_shared.batch_journal import BatchJournal, JournalError, JournalFull, RowResult


def _upload(journal, content=b"data"):
    return journal.create_file(content, filename="input.jsonl", purpose="batch")


def _batch(journal, file_id, **kwargs):
    fields = dict(
        batch_id="b", protocol="openai", input_file_id=file_id, custom_ids=["second", "first"],
        options={"temperature": 0}, identity={"model": "revision", "runtime": "build"},
        created_at=10, expires_at=100, reserve_bytes=256,
    )
    return journal.create_batch(**(fields | kwargs))


def _child(directory: Path, point: str) -> int:
    # Import just this module in the subprocess. Exit without a Python unwind,
    # including while SQLite has an open transaction and while holding the lock.
    code = """
import os, sys
sys.path.insert(0, sys.argv[1])
from batch_journal import BatchJournal, RowResult, JournalError
try:
    journal = BatchJournal(sys.argv[2])
except JournalError as exc:
    if "already has a writer" in str(exc):
        sys.exit(23)
    raise
point = sys.argv[3]
def crash(step):
    if step == point:
        os._exit(42)
journal._checkpoint = crash
if point.startswith("file."):
    journal.create_file(b"upload", filename="in", purpose="batch")
elif point.startswith("delete_file."):
    journal.delete_file(journal.list_files()[0].file_id)
else:
    journal.commit_rows("b", [RowResult(1, {"err": 1}), RowResult(0, {"ok": 1}, {"id": "resp"})])
    journal.finish("b", "completed", output=b"success", errors=b"error")
"""
    return subprocess.run(
        [sys.executable, "-c", code, str(Path(batch_journal.__file__).parent), str(directory), point],
        timeout=20, check=False,
    ).returncode


def test_single_writer_and_private_files(tmp_path):
    with BatchJournal(tmp_path) as journal:
        record = _upload(journal)
        with pytest.raises(JournalError, match="already has a writer"):
            BatchJournal(tmp_path)
        assert _child(tmp_path, "lock") == 23
        assert journal._dir.stat().st_mode & 0o777 == 0o700
        assert all(p.stat().st_mode & 0o077 == 0 for p in journal._dir.iterdir())
    journal.close()
    with BatchJournal(tmp_path) as after:
        assert after.get_file(record.file_id) == record
        assert after.read_bytes(record.file_id) == b"data"


@pytest.mark.parametrize("point", ["file.synced", "file.renamed", "file.before_commit", "file.committed",
                                   "delete_file.before_commit", "delete_file.committed"])
def test_file_crash_recovery_preserves_unindexed_files(tmp_path, point):
    with BatchJournal(tmp_path) as journal:
        old = tmp_path / "file-legacy.bin"
        unknown = journal._dir / ("file-" + "f" * 32 + ".bin")
        for p in old, unknown:
            p.write_bytes(b"unindexed")
        if point.startswith("delete_file."):
            _upload(journal, b"upload")
    assert _child(tmp_path, point) == 42
    with BatchJournal(tmp_path) as after:
        visible = point in ("file.committed", "delete_file.before_commit")
        assert len(after.list_files()) == int(visible)
        if visible:
            assert after.read_bytes(after.list_files()[0].file_id) == b"upload"
        assert old.read_bytes() == unknown.read_bytes() == b"unindexed"
        assert len(list(after._dir.glob("*.bin"))) == 1 + int(visible)
        assert not list(after._dir.glob("*.tmp"))


@pytest.mark.parametrize("point", ["rows.before_commit", "rows.committed", "finish.before_commit", "finish.committed"])
def test_rows_and_artifacts_survive_abrupt_exit(tmp_path, point):
    with BatchJournal(tmp_path) as journal:
        batch = _batch(journal, _upload(journal).file_id)
    assert _child(tmp_path, point) == 42
    with BatchJournal(tmp_path) as after:
        recovered, = after.list_batches()
        assert (recovered.identity, recovered.options) == (batch.identity, batch.options)
        first, second = after.rows("b")
        assert [first.custom_id, second.custom_id] == ["second", "first"]
        if point == "rows.before_commit":
            assert first.result is first.response is second.result is None
            assert recovered == batch
        else:
            assert (first.result, first.response, second.result) == ({"ok": 1}, {"id": "resp"}, {"err": 1})
            with pytest.raises(JournalError):
                after.commit_rows("b", [RowResult(1, {})])
        if point != "finish.committed":
            assert recovered.status == "in_progress" and recovered.ended_at is None
            assert recovered.output_file_id is recovered.error_file_id is None
            assert len(list(after._dir.glob("*.bin"))) == 1
            if point == "rows.before_commit":
                return
            recovered = after.finish("b", "completed", output=b"success", errors=b"error")
        assert recovered.status == "completed" and recovered.ended_at
        assert after.read_bytes(recovered.output_file_id) == b"success"
        assert after.read_bytes(recovered.error_file_id) == b"error"
        assert after.request_cancel("b") == recovered
        assert len(after.list_files()) == 3


def test_quota_and_pins_survive_restart(tmp_path):
    limits = dict(max_files=3, max_batches=1, max_bytes=400)
    with BatchJournal(tmp_path, **limits) as journal:
        file = _upload(journal)
        batch = _batch(journal, file.file_id)
    with BatchJournal(tmp_path, **limits) as journal:
        with pytest.raises(JournalFull):
            _upload(journal, b"x")
        with pytest.raises(JournalFull):
            _batch(journal, file.file_id, batch_id="other")
        with pytest.raises(JournalError, match="active"):
            journal.delete_batch("b")
        with pytest.raises(JournalError, match="pinned"):
            journal.delete_file(file.file_id)
        assert journal.get_batch("b") == batch
        journal.commit_rows("b", [RowResult(0, {}), RowResult(1, {})])
        with pytest.raises(JournalFull):
            journal.finish("b", "completed", output=b"x" * 253)
        done = journal.finish("b", "completed", output=b"x" * 252)
        with pytest.raises(JournalError, match="pinned"):
            journal.delete_file(done.output_file_id)
        assert journal.delete_batch("b") and not journal.delete_batch("b")
        assert journal.delete_file(file.file_id) and journal.delete_file(done.output_file_id)
        assert not journal.list_files() and journal.read_bytes(file.file_id) is None


def test_bytes_and_slots_are_reserved_before_admission(tmp_path):
    with BatchJournal(tmp_path, max_file_bytes=8, max_bytes=104, max_files=4) as journal:
        with pytest.raises(JournalFull):
            _upload(journal, b"x" * 9)
        file = _upload(journal)
        with pytest.raises(JournalFull):
            _batch(journal, file.file_id, reserve_bytes=100)
        _batch(journal, file.file_id, reserve_bytes=95, options={}, identity={}, custom_ids=["x"])
        with pytest.raises(JournalFull):
            _upload(journal, b"x")
        journal.finish("b", "expired")
        _upload(journal)
        _upload(journal)
        with pytest.raises(JournalFull):
            _batch(journal, file.file_id, batch_id="other", reserve_bytes=1)
        assert len(journal.list_batches()) == 1


@pytest.mark.parametrize("ids", [[], [" "], ["a", "a"]])
def test_bad_ids_do_not_consume_capacity(tmp_path, ids):
    with BatchJournal(tmp_path, max_batches=1) as journal:
        file = _upload(journal)
        with pytest.raises(ValueError):
            _batch(journal, file.file_id, custom_ids=ids)
        assert journal.list_batches() == []
        _batch(journal, file.file_id)


def test_rejected_group_rolls_back_all_rows_and_accounting(tmp_path):
    with BatchJournal(tmp_path) as journal:
        batch = _batch(journal, _upload(journal).file_id)
        for bad in [RowResult(0, {}), RowResult(2, {}), RowResult(True, {}), RowResult(1, {"x": "y" * 256})]:
            with pytest.raises(JournalError):
                journal.commit_rows("b", [RowResult(0, {}, {"id": "resp"}), bad])
        with pytest.raises(JournalError, match="Incomplete"):
            journal.finish("b", "completed", output=b"x")
    with BatchJournal(tmp_path) as after:
        assert batch == after.get_batch("b")
        assert all(row.response is row.result is None for row in after.rows("b"))


def test_shutdown_is_not_cancellation_and_late_results_are_fenced(tmp_path):
    with BatchJournal(tmp_path) as journal:
        _batch(journal, _upload(journal).file_id, protocol="messages")
        journal.commit_rows("b", [RowResult(1, {"worked": True})])
    with BatchJournal(tmp_path) as journal:
        assert journal.get_batch("b").status == "in_progress"
        cancelling = journal.request_cancel("b")
    with BatchJournal(tmp_path) as journal:
        assert journal.request_cancel("b") == cancelling
        with pytest.raises(JournalError):
            journal.commit_rows("b", [RowResult(0, {})])
        with pytest.raises(JournalError):
            journal.finish("b", "completed", output=b"late")
        with pytest.raises(JournalError):
            journal.finish("b", "cancelled")
        cancelled = journal.finish("b", "cancelled", output=b"cancelled\nsuccess\n")
        assert journal.rows("b")[1].result == {"worked": True}
        assert journal.read_bytes(cancelled.output_file_id) == b"cancelled\nsuccess\n"
        with pytest.raises(JournalError):
            journal.finish("b", "failed")


def test_failed_sync_does_not_publish_or_lose_prior_work(tmp_path, monkeypatch):
    def no_space(_):
        raise OSError(errno.ENOSPC, "out of space")

    with BatchJournal(tmp_path) as journal:
        prior = _upload(journal)
        with monkeypatch.context() as m:
            m.setattr(os, "fsync", no_space)
            with pytest.raises(OSError) as exc:
                _upload(journal)
            assert exc.value.errno == errno.ENOSPC
    with BatchJournal(tmp_path) as journal:
        assert journal.list_files() == [prior]
        assert journal.read_bytes(prior.file_id) == b"data"
        assert not list(journal._dir.glob("*.tmp"))


@pytest.mark.parametrize("damage", [b"xxxx", b"shorter", None])
def test_missing_or_corrupt_file_fails_closed_and_releases_lock(tmp_path, damage):
    with BatchJournal(tmp_path) as journal:
        record = _upload(journal)
        path = journal._path(record.file_id)
        if damage is None:
            path.unlink()
        else:
            path.write_bytes(damage)
        with pytest.raises(JournalError):
            journal.read_bytes(record.file_id)
    with pytest.raises(JournalError, match="integrity|Unreadable"):
        BatchJournal(tmp_path)
    path.write_bytes(b"data")
    path.chmod(0o600)
    with BatchJournal(tmp_path) as journal:
        assert journal.read_bytes(record.file_id) == b"data"


@pytest.mark.parametrize("remaining", [None, 0, 100, 4096, -1])
def test_database_loss_never_reinitializes_or_collects(tmp_path, remaining):
    with BatchJournal(tmp_path) as journal:
        file = _upload(journal)
        batch = _batch(journal, file.file_id)
        path = journal._dir / "journal.sqlite3"
        payload = journal._path(file.file_id)
    original = path.read_bytes()
    if remaining is None:
        path.unlink()
    else:
        path.write_bytes(original[:remaining])
    with pytest.raises(JournalError):
        BatchJournal(tmp_path)
    assert payload.read_bytes() == b"data"
    assert not path.exists() if remaining is None else path.read_bytes() == original[:remaining]
    path.write_bytes(original)
    path.chmod(0o600)
    with BatchJournal(tmp_path) as recovered:
        assert recovered.get_batch("b") == batch


@pytest.mark.parametrize("size", [-2, -1, (128 << 20) + 1, 1.5, "bad", None, b"4"])
def test_invalid_persisted_size_rejected_before_file_read(tmp_path, monkeypatch, size):
    with BatchJournal(tmp_path) as journal:
        file = _upload(journal)
        with journal._db:
            journal._db.execute("UPDATE files SET num_bytes=?", (size,))
        monkeypatch.setattr(os, "fdopen", lambda *_: pytest.fail("attempted file read"))
        with pytest.raises(JournalError, match="file size"):
            journal.read_bytes(file.file_id)
    with pytest.raises(JournalError, match="file size"):
        BatchJournal(tmp_path)


@pytest.mark.parametrize("retry", [True, False])
def test_unlink_failure_retried_on_delete_or_admission(tmp_path, monkeypatch, retry):
    with BatchJournal(tmp_path, max_files=3) as journal:
        keep = _upload(journal)
        remove = _upload(journal)
        path = journal._path(remove.file_id)
        unlink = Path.unlink

        def fail_once(target, **kwargs):
            if target == path:
                monkeypatch.setattr(Path, "unlink", unlink)
                raise OSError(errno.EIO, "unlink failed")
            return unlink(target, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_once)
        with pytest.raises(OSError, match="unlink failed"):
            journal.delete_file(remove.file_id)
        assert journal.get_file(remove.file_id) is None and path.exists()
        if retry:
            assert not journal.delete_file(remove.file_id)
            assert not path.exists()
        _batch(journal, keep.file_id)
        assert not path.exists()
        assert not journal._db.execute("SELECT 1 FROM garbage").fetchone()


def test_recovery_reads_only_requested_page_and_skips_payloads(tmp_path):
    with BatchJournal(tmp_path) as journal:
        _batch(journal, _upload(journal).file_id, custom_ids=[str(i) for i in range(257)])
        journal.commit_rows("b", [RowResult(256, {"last": 1}, {"id": "resp"}), RowResult(1, {})])
    with BatchJournal(tmp_path) as journal:
        assert len(journal.rows("b")) == len(journal.row_metadata("b")) == 256
        last, = journal.rows("b", start=256)
        assert (last.ordinal, last.result, last.response) == (256, {"last": 1}, {"id": "resp"})
        # An unreadable result outside the page must not affect page or metadata reads.
        with journal._db:
            journal._db.execute("UPDATE items SET result='bad' WHERE ordinal=1")
        assert journal.rows("b", limit=1)[0].ordinal == 0
        meta = journal.row_metadata("b", start=1, limit=2)
        assert [(m.ordinal, m.custom_id, m.committed) for m in meta] == [(1, "1", True), (2, "2", False)]
        for read in journal.rows, journal.row_metadata:
            assert read("b", start=257) == []
            with pytest.raises(KeyError):
                read("missing")
            for invalid in (dict(limit=-1), dict(limit=257), dict(start=-1), dict(start=True)):
                with pytest.raises(ValueError):
                    read("b", **invalid)


def test_unknown_version_refused_before_cleanup(tmp_path):
    with BatchJournal(tmp_path) as journal:
        _upload(journal)
        path = journal._dir / "journal.sqlite3"
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA user_version=2")
        with pytest.raises(JournalError, match="version 2"):
            BatchJournal(tmp_path)
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM files").fetchone() == (1,)
    finally:
        db.close()


def test_input_deletion_after_last_active_batch_preserves_metadata(tmp_path):
    with BatchJournal(tmp_path) as journal:
        file = _upload(journal)
        _batch(journal, file.file_id)
        _batch(journal, file.file_id, batch_id="other")
        journal.commit_rows("b", [RowResult(0, {}), RowResult(1, {})])
        done = journal.finish("b", "completed", output=b"results")
        with pytest.raises(JournalError, match="pinned"):
            journal.delete_file(file.file_id)
        journal.finish("other", "failed")
        assert journal.delete_file(file.file_id)
    with BatchJournal(tmp_path) as journal:
        assert journal.get_batch("b") == done
        assert journal.read_bytes(done.input_file_id) is None
        assert journal.read_bytes(done.output_file_id) == b"results"


def test_messages_cancellation_over_quota_can_seal_failure(tmp_path):
    with BatchJournal(tmp_path) as journal:
        _batch(journal, _upload(journal).file_id, protocol="messages", reserve_bytes=4)
        pending = journal.request_cancel("b")
        with pytest.raises(JournalFull):
            journal.finish("b", "cancelled", output=b"too large")
        assert journal.get_batch("b") == pending
        failed = journal.finish("b", "failed")
    with BatchJournal(tmp_path) as journal:
        assert journal.get_batch("b") == failed
        assert failed.status == "failed" and failed.ended_at and failed.cancelling_at
        assert failed.output_file_id is None
        assert len(journal.list_files()) == 1
