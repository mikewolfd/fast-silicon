"""Real gateway model load with a verified worker reservation and offline status."""
from pathlib import Path
import platform
import sys

import pytest

from fast_worker.executor import ExecutionSpec, execute_job


def _serve(lock):
    from fast_shared.gateway import BUILTIN_MODEL_CATALOG, UnifiedModelGateway
    from fast_shared.worker_bridge import FastWorkerQuiescenceGuard
    from fast_worker.legacy_lock import is_lock_busy, verified_gpu_reservation
    from test_gateway_live_hw import CHAT, Client

    assert is_lock_busy(lock)
    assert verified_gpu_reservation(lock) == ("gateway-check", "isolated")
    guard = FastWorkerQuiescenceGuard(status_reader=lambda: None, gpu_lock_paths=(lock,))
    specs = [s for s in BUILTIN_MODEL_CATALOG if s.model_id == "gemma4"]
    with UnifiedModelGateway(specs, port=0, batch_executor="local", quiescence_guard=guard) as gw:
        result = Client(gw.port).json("POST", "/v1/chat/completions", CHAT)
        assert result["choices"][0]["message"]["content"].strip()
        assert result["usage"]["completion_tokens"] > 0
    assert "mlx" not in sys.modules


@pytest.mark.gpu_ane
@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon")
def test_offline_guard_with_real_model(tmp_path):
    # The outer hardware suite owns the system GPU reservation. Use the current
    # source executor with a private second lock, without a nested submission.
    lock = tmp_path / "owned.lock"
    log = tmp_path / "gateway.log"
    receipt = execute_job(ExecutionSpec(
        job_id="gateway-check", cmd=[sys.executable, str(Path(__file__).resolve()), str(lock)],
        env={"FAST_WORKER_JOB_ID": "gateway-check", "FAST_WORKER_NODE_ID": "isolated"},
        legacy_lock_path=str(lock), log_path=str(log), timeout_sec=90,
    ))
    assert receipt.state == "succeeded", log.read_text()


if __name__ == "__main__":
    _serve(sys.argv[1])
