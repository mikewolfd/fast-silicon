"""Gateway admission under an actual worker executor, using only temporary CPU fixtures."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from fast_shared.worker_bridge import FastWorkerQuiescenceGuard
from fast_worker.executor import ExecutionSpec, execute_job
from fast_worker.legacy_lock import (
    GENERIC_GPU_LOCK_HELD_ENV,
    GPU_LOCK_HELD_PATH_ENV,
    GPU_PROOF_ENV,
    _reservation_offset,
    is_lock_busy,
)


def _probe(lock: Path) -> None:
    def check(status=None, *paths, **kwargs):
        return FastWorkerQuiescenceGuard(
            status_reader=lambda: status,
            gpu_lock_paths=(str(lock), *paths),
            **kwargs,
        ).check_busy()

    refused = (True, f"GPU lock held ({lock.name})")
    allowed = (False, None)
    assert is_lock_busy(lock)
    assert check() == allowed
    assert check(block_on_any_gpu_job=True) == refused
    own = {
        "job_id": "ours",
        "node_id": "here",
        "state": "running",
        "spec": {"queue": "gpu", "workload_class": "exclusive_bench"},
    }
    node = {
        "node_id": "here",
        "reserved_strict_job_id": "ours",
        "telemetry": {"burden_state": "reserving_strict"},
    }
    assert check({"jobs": [own], "nodes": [node]}) == allowed
    assert check({"jobs": [own, {**own, "job_id": "other"}]}) == (True, "active strict fast-worker job other")
    assert check({"nodes": [node, {**node, "node_id": "elsewhere"}]}) == (
        True,
        "node elsewhere in reserving_strict",
    )
    normal = {**own, "spec": {"queue": "gpu"}}
    assert check({"jobs": [normal]}) == allowed
    claimed = {**node, "reserved_strict_job_id": None}
    conflict = {**node, "reserved_strict_job_id": "other"}
    busy = (True, "node here in reserving_strict")
    assert check({"nodes": [claimed], "jobs": [own]}) == allowed
    assert check({"nodes": [conflict], "jobs": [own]}) == busy
    assert check({"nodes": [claimed]}) == busy
    assert check({"nodes": [claimed], "jobs": [normal]}) == busy
    assert check({"nodes": [claimed], "jobs": [{**own, "state": "claimed"}]}) == busy
    with tempfile.NamedTemporaryFile() as foreign:
        fcntl.flock(foreign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert check(None, foreign.name) == (True, f"GPU lock held ({Path(foreign.name).name})")

    # An inherited environment alone cannot authorize a detached process.
    script = (
        "from fast_shared.worker_bridge import FastWorkerQuiescenceGuard as Guard; "
        "import sys; print(Guard(status_reader=lambda: None, gpu_lock_paths=sys.argv[1:]).check_busy()[0])"
    )
    for detached in (False, True):
        output = subprocess.check_output(
            [sys.executable, "-c", script, str(lock)],
            text=True,
            start_new_session=detached,
        )
        assert output.strip() == str(detached)

    proof = os.environ[GPU_PROOF_ENV]
    (lock.parent / "proof-path").write_text(proof)
    for key in (
        "FAST_WORKER_JOB_ID",
        "FAST_WORKER_NODE_ID",
        GENERIC_GPU_LOCK_HELD_ENV,
        GPU_LOCK_HELD_PATH_ENV,
        GPU_PROOF_ENV,
    ):
        guard = FastWorkerQuiescenceGuard(status_reader=lambda: None, gpu_lock_paths=(str(lock),))
        assert guard.check_busy() == allowed
        before = os.environ[key]
        os.environ[key] = "different"
        assert guard.check_busy() == refused
        os.environ[key] = before

    # A new lock at the identical pathname is foreign, even under live
    # non-strict status. A matching lock held by a helper must also fail.
    lock.rename(lock.with_suffix(".old"))
    with lock.open("w") as other, tempfile.NamedTemporaryFile() as fake:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert check() == refused
        assert check({"jobs": [normal]}) == refused
        offset = _reservation_offset("ours", "here", os.getpgrp(), lock.stat())
        os.environ[GPU_PROOF_ENV] = fake.name
        helper = (
            "import fcntl, sys; f = open(sys.argv[1], 'r+'); "
            "fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, int(sys.argv[2])); "
            "print('ready', flush=True); sys.stdin.read()"
        )
        with subprocess.Popen(
            [sys.executable, "-c", helper, fake.name, str(offset)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as holder:
            assert holder.stdout.readline().strip() == "ready"
            assert check() == refused
        assert check() == refused


def test_executor_offline_gpu_reservation(tmp_path: Path) -> None:
    lock = tmp_path / "m5_gpu_validation.lock"
    alias = tmp_path / "alias"
    alias.symlink_to(lock)
    log = tmp_path / "runner.log"
    receipt = execute_job(
        ExecutionSpec(
            job_id="ours",
            legacy_lock_path=str(alias),
            log_path=str(log),
            cmd=[sys.executable, __file__, str(lock)],
            env={"FAST_WORKER_JOB_ID": "ours", "FAST_WORKER_NODE_ID": "here"},
            timeout_sec=15,
        )
    )
    assert receipt.state == "succeeded", log.read_text()
    assert not Path((tmp_path / "proof-path").read_text()).exists()
    assert not is_lock_busy(lock.with_suffix(".old"))


def test_proof_io_failure_keeps_job_and_flock(tmp_path: Path) -> None:
    lock = tmp_path / "test.lock"
    log = tmp_path / "runner.log"
    script = """
import os, sys
from fast_shared.worker_bridge import FastWorkerQuiescenceGuard
from fast_worker.legacy_lock import GPU_PROOF_ENV, is_lock_busy
assert is_lock_busy(sys.argv[1])
guard = FastWorkerQuiescenceGuard(status_reader=lambda: None, gpu_lock_paths=sys.argv[1:])
assert guard.check_busy() == (True, "GPU lock held (test.lock)")
assert not os.path.exists(os.environ.get(GPU_PROOF_ENV, ""))
"""
    for target in ("tempfile.NamedTemporaryFile", "fcntl.lockf"):
        with patch("fast_worker.legacy_lock." + target, side_effect=OSError("unavailable")):
            receipt = execute_job(
                ExecutionSpec(
                    job_id="ours",
                    legacy_lock_path=str(lock),
                    log_path=str(log),
                    cmd=[sys.executable, "-c", script, str(lock)],
                    env={"FAST_WORKER_JOB_ID": "ours", "FAST_WORKER_NODE_ID": "here"},
                    timeout_sec=15,
                )
            )
        assert receipt.state == "succeeded", log.read_text()
        assert not is_lock_busy(lock)


if __name__ == "__main__":
    _probe(Path(sys.argv[1]))
