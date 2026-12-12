"""A gateway that cannot listen must leave durable jobs for a healthy instance."""

from contextlib import closing
import errno
import socket
from unittest.mock import patch

import pytest

from fast_shared.batch_api import BatchManager
from fast_shared.batch_journal import BatchJournal, JournalError
from fast_shared.server import OpenAIChatAdapter, UnifiedOpenAIServer
from test_batch_recovery_cpu import CHAT, _RecordingChatEngine, terminal, upload


def test_busy_port_does_not_start_recovery_or_leak_writer(tmp_path):
    engine = _RecordingChatEngine(model_name="gemma4")
    options = dict(
        chat_engines={"gemma4": OpenAIChatAdapter(engine, model_name="gemma4")},
        default_chat_model="gemma4",
        batch_storage_dir=tmp_path,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
        include_agx_telemetry=False,
    )
    with closing(UnifiedOpenAIServer(port=0, **options)) as original:
        manager = original.httpd.RequestHandlerClass._batch_manager
        with patch.object(manager, "_ensure_worker_started_locked"):
            bid = upload(manager, [CHAT]).batch_id

    with socket.create_server(("127.0.0.1", 0)) as busy:
        with patch.object(BatchManager, "_ensure_worker_started_locked") as start:
            with pytest.raises(OSError) as exc:
                UnifiedOpenAIServer(port=busy.getsockname()[1], **options)
            assert exc.value.errno == errno.EADDRINUSE
            start.assert_not_called()
        with UnifiedOpenAIServer(port=0, **options) as recovered:
            manager = recovered.httpd.RequestHandlerClass._batch_manager
            assert terminal(manager, bid)["status"] == "completed"
    assert len(engine.batch_calls) == 1


def test_journal_open_failure_releases_bound_port(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as probe:
        address = probe.getsockname()
    with BatchJournal(tmp_path), pytest.raises(JournalError, match="already has a writer") as error:
        UnifiedOpenAIServer(port=address[1], chat_engines={"gemma4": _RecordingChatEngine()},
                            batch_storage_dir=tmp_path)
    # Retain the exception traceback so cleanup cannot rely on garbage collection.
    assert error.value
    with socket.create_server(address):
        pass
