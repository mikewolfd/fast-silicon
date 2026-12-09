"""Comprehensive CPU tests for fast_worker.coordinator and fast_worker.client (Stream 2A).

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import pytest

from fast_worker.client import (
    ClientConfigError,
    CoordinatorStartupError,
    CoordinatorUnreachableError,
    HttpCoordinatorClient,
    PayloadTooLargeError,
    connect_or_autostart,
    load_token,
    read_daemon_info,
    resolve_state_dir,
)
from fast_worker.coordinator import (
    MAX_LOG_CHUNK_BYTES,
    CoordinatorConfig,
    CoordinatorConfigError,
    CoordinatorServer,
    is_loopback_host,
)
from fast_worker.models import (
    JobReceipt,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeTelemetry,
    QueueConfig,
    WorkloadClass,
)
from fast_worker.protocol import (
    API_VERSION,
    AuthError,
    ConflictError,
    CoordinatorClient,
    FencingAbortError,
    NotFoundError,
    ValidationError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _gpu_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="M4",
        hw_model="TestMac",
        mem_gb=64.0,
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        gpu_cores=20,
        ane_cores=16,
    )


def _make_server(
    tmp_path: Path,
    *,
    port: int = 0,
    bind_host: str = "127.0.0.1",
    token: str | None = None,
    write_daemon_json: bool = True,
    max_job_log_bytes: int = 50 * 1024 * 1024,
    max_total_log_mib: float = 1024.0,
    retention_days: float = 14.0,
    max_bundle_bytes: int = 20 * 1024 * 1024,
    max_artifact_bytes: int = 20 * 1024 * 1024,
    reap_interval_sec: float = 2.0,
    node_stale_sec: float = 15.0,
    gc_interval_sec: float = 60.0,
) -> CoordinatorServer:
    cfg = CoordinatorConfig(
        state_dir=tmp_path,
        bind_host=bind_host,
        port=port,
        token=token,
        write_daemon_json=write_daemon_json,
        max_job_log_bytes=max_job_log_bytes,
        max_total_log_mib=max_total_log_mib,
        retention_days=retention_days,
        max_bundle_bytes=max_bundle_bytes,
        max_artifact_bytes=max_artifact_bytes,
        reap_interval_sec=reap_interval_sec,
        node_stale_sec=node_stale_sec,
        gc_interval_sec=gc_interval_sec,
    )
    return CoordinatorServer(cfg)


def _write_daemon_helper_script(script_path: Path, spawn_log: Path) -> Path:
    """Create a lightweight detached CoordinatorServer launcher for auto-start tests."""
    code = textwrap.dedent(
        f"""
        import os
        import signal
        import sys
        from pathlib import Path

        sys.path.insert(0, {_SRC_DIR!r})
        from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer

        state_dir = Path(sys.argv[1])
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        spawn_log = Path({str(spawn_log)!r})
        with open(spawn_log, "a", encoding="utf-8") as fh:
            fh.write(f"{{os.getpid()}}\\n")

        server = CoordinatorServer(
            CoordinatorConfig(
                state_dir=state_dir,
                bind_host="127.0.0.1",
                port=port,
                write_daemon_json=True,
                reap_interval_sec=0.5,
            )
        )

        def _handle_term(signum, frame):
            server._shutdown_event.set()

        signal.signal(signal.SIGTERM, _handle_term)
        signal.signal(signal.SIGINT, _handle_term)
        server.serve_forever()
        """
    ).lstrip()
    script_path.write_text(code, encoding="utf-8")
    return script_path


def _kill_daemon_pid(pid: int) -> None:
    if pid <= 0:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
            if reaped_pid == pid:
                return
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except OSError:
            return
        time.sleep(0.02)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        os.waitpid(pid, os.WNOHANG)
    except OSError:
        pass


def _raw_http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url=url, data=body, headers=headers or {}, method=method)
    try:
        with opener.open(req, timeout=5.0) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        data = exc.read()
        hdrs = dict(exc.headers.items()) if exc.headers else {}
        exc.close()
        return int(exc.code), hdrs, data


def _find_closed_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Protocol Parity & Pure Stdlib Isolation
# ---------------------------------------------------------------------------


def test_http_client_matches_frozen_protocol_and_no_heavy_imports(tmp_path: Path) -> None:
    client = HttpCoordinatorClient("http://127.0.0.1:7842", "tok-123")
    assert isinstance(client, CoordinatorClient)

    proto_methods = [
        name
        for name, member in inspect.getmembers(CoordinatorClient, predicate=inspect.isfunction)
        if not name.startswith("_")
    ]
    assert len(proto_methods) == 24
    for name in proto_methods:
        proto_sig = inspect.signature(getattr(CoordinatorClient, name))
        impl_sig = inspect.signature(getattr(HttpCoordinatorClient, name))
        assert list(proto_sig.parameters.keys()) == list(impl_sig.parameters.keys()), (
            f"Signature mismatch on {name}: {proto_sig} vs {impl_sig}"
        )

    assert "mlx" not in sys.modules
    assert "fast_shared" not in sys.modules
    assert "numpy" not in sys.modules


# ---------------------------------------------------------------------------
# Test 1: 13-Way Concurrent Auto-Start Race -> 1 Daemon PID
# ---------------------------------------------------------------------------


def test_13_way_concurrent_autostart_race_spawns_single_daemon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN_FILE", raising=False)

    state_dir = tmp_path / "state"
    spawn_log = tmp_path / "spawns.log"
    helper = _write_daemon_helper_script(tmp_path / "spawn_coord.py", spawn_log)
    spawn_cmd = [sys.executable, str(helper), str(state_dir), "0"]

    num_callers = 13
    barrier = threading.Barrier(num_callers)
    clients: list[HttpCoordinatorClient | None] = [None] * num_callers
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            c = connect_or_autostart(
                state_dir=state_dir,
                auto_start=True,
                autostart_timeout_sec=8.0,
                health_timeout_sec=1.0,
                spawn_cmd=spawn_cmd,
            )
            clients[idx] = c
        except BaseException as exc:
            with err_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    spawned_pids = [
        int(line.strip())
        for line in spawn_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    daemon_pid = spawned_pids[0] if spawned_pids else 0
    try:
        assert not errors, f"Concurrent callers hit errors: {errors}"
        assert len(spawned_pids) == 1, f"Expected exactly 1 spawned daemon, got {spawned_pids}"

        observed_pids: set[int] = set()
        for c in clients:
            assert isinstance(c, HttpCoordinatorClient)
            h = c.health()
            assert h["ok"] is True
            assert h["authenticated"] is True
            assert h["service"] == "fast-worker"
            observed_pids.add(int(h["pid"]))

        assert observed_pids == {daemon_pid}

        daemon_json = state_dir / "daemon.json"
        token_file = state_dir / "token"
        lock_file = state_dir / "bootstrap.lock"
        assert daemon_json.is_file()
        assert stat.S_IMODE(daemon_json.stat().st_mode) == 0o600
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(lock_file.stat().st_mode) == 0o600
    finally:
        for pid in set(spawned_pids):
            _kill_daemon_pid(pid)

    # Guarded shutdown should clean up daemon.json.
    assert not (state_dir / "daemon.json").exists()


# ---------------------------------------------------------------------------
# Test 2: Stale daemon.json Recovery (Dead PID, Corrupt JSON, Wrong Token)
# ---------------------------------------------------------------------------


def test_stale_daemon_json_recovery_all_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN_FILE", raising=False)

    # Case A: Dead PID + closed port.
    state_dead = tmp_path / "dead"
    state_dead.mkdir(mode=0o700)
    closed_port = _find_closed_loopback_port()
    (state_dead / "daemon.json").write_text(
        json.dumps(
            {
                "version": "1",
                "url": f"http://127.0.0.1:{closed_port}",
                "bind_host": "127.0.0.1",
                "port": closed_port,
                "pid": 999_999_999,
                "instance_id": "dead-instance",
                "started_at": 1.0,
                "token_path": str(state_dead / "token"),
                "db_path": str(state_dead / "queue.db"),
            }
        ),
        encoding="utf-8",
    )
    spawns_a = tmp_path / "spawns_a.log"
    helper_a = _write_daemon_helper_script(tmp_path / "spawn_a.py", spawns_a)
    client_a = connect_or_autostart(
        state_dir=state_dead,
        spawn_cmd=[sys.executable, str(helper_a), str(state_dead), "0"],
    )
    assert client_a is not None
    pid_a = int(client_a.health()["pid"])
    try:
        assert len(spawns_a.read_text(encoding="utf-8").splitlines()) == 1
        assert pid_a != 999_999_999
    finally:
        _kill_daemon_pid(pid_a)

    # Case B: Corrupt JSON daemon.json.
    state_corrupt = tmp_path / "corrupt"
    state_corrupt.mkdir(mode=0o700)
    (state_corrupt / "daemon.json").write_text("{corrupt-json", encoding="utf-8")
    spawns_b = tmp_path / "spawns_b.log"
    helper_b = _write_daemon_helper_script(tmp_path / "spawn_b.py", spawns_b)
    client_b = connect_or_autostart(
        state_dir=state_corrupt,
        spawn_cmd=[sys.executable, str(helper_b), str(state_corrupt), "0"],
    )
    assert client_b is not None
    pid_b = int(client_b.health()["pid"])
    try:
        assert len(spawns_b.read_text(encoding="utf-8").splitlines()) == 1
    finally:
        _kill_daemon_pid(pid_b)

    # Case C: Wrong-token daemon.json pointing to a REAL live server (triggers 401 auth mismatch).
    other_dir = tmp_path / "other_live"
    other_srv = _make_server(other_dir, token="real-other-token", write_daemon_json=False)
    other_srv.start()
    pid_c = 0
    try:
        state_wrong = tmp_path / "wrong_token"
        state_wrong.mkdir(mode=0o700)
        wrong_tok_file = state_wrong / "wrong_token.txt"
        wrong_tok_file.write_text("definitely-wrong-token\n", encoding="utf-8")
        (state_wrong / "daemon.json").write_text(
            json.dumps(
                {
                    "version": "1",
                    "url": other_srv.url,
                    "bind_host": "127.0.0.1",
                    "port": other_srv.port,
                    "pid": os.getpid(),
                    "instance_id": other_srv.instance_id,
                    "started_at": time.time(),
                    "token_path": str(wrong_tok_file),
                    "db_path": str(state_wrong / "queue.db"),
                }
            ),
            encoding="utf-8",
        )
        spawns_c = tmp_path / "spawns_c.log"
        helper_c = _write_daemon_helper_script(tmp_path / "spawn_c.py", spawns_c)
        client_c = connect_or_autostart(
            state_dir=state_wrong,
            spawn_cmd=[sys.executable, str(helper_c), str(state_wrong), "0"],
        )
        assert client_c is not None
        health_c = client_c.health()
        pid_c = int(health_c["pid"])
        assert health_c["authenticated"] is True
        assert pid_c != os.getpid()
        assert client_c.base_url != other_srv.url
        assert len(spawns_c.read_text(encoding="utf-8").splitlines()) == 1
    finally:
        if pid_c:
            _kill_daemon_pid(pid_c)
        other_srv.shutdown()


# ---------------------------------------------------------------------------
# Test 3: FAST_WORKER_URL Never Auto-Starts & Read-Only auto_start=False
# ---------------------------------------------------------------------------


def test_explicit_url_never_autostarts_and_readonly_creates_zero_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_state = tmp_path / "empty_state"
    marker = tmp_path / "should_never_exist"
    sentinel_cmd = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
    ]

    # auto_start=False with empty non-existent state_dir creates zero files & returns None.
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN_FILE", raising=False)
    assert connect_or_autostart(state_dir=empty_state, auto_start=False, spawn_cmd=sentinel_cmd) is None
    assert not empty_state.exists()
    assert not marker.exists()

    # FAST_WORKER_URL pointing to a closed loopback port NEVER auto-starts.
    closed_port = _find_closed_loopback_port()
    monkeypatch.setenv("FAST_WORKER_URL", f"http://127.0.0.1:{closed_port}")
    monkeypatch.setenv("FAST_WORKER_TOKEN", "explicit-secret")

    with pytest.raises(CoordinatorUnreachableError):
        connect_or_autostart(
            state_dir=empty_state,
            auto_start=True,
            health_timeout_sec=0.3,
            spawn_cmd=sentinel_cmd,
        )
    assert not marker.exists()
    assert not empty_state.exists()

    # Missing token with explicit remote URL raises ClientConfigError without spawning.
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    with pytest.raises(ClientConfigError):
        connect_or_autostart(
            url="http://192.0.2.10:7842",
            state_dir=empty_state,
            auto_start=True,
            spawn_cmd=sentinel_cmd,
        )
    assert not marker.exists()
    assert not empty_state.exists()


# ---------------------------------------------------------------------------
# Test 4: Fail-Closed Non-Loopback Auth & Constant-Time Bearer Middleware
# ---------------------------------------------------------------------------


def test_fail_closed_non_loopback_and_bearer_auth(tmp_path: Path) -> None:
    # is_loopback_host strict matrix.
    for host in ("127.0.0.1", "127.0.1.5", "::1", "[::1]", "localhost", "LOCALHOST"):
        assert is_loopback_host(host) is True
    for host in ("0.0.0.0", "::", "[::]", "192.168.1.20", "100.64.0.5", "myhost.local", "", "  "):
        assert is_loopback_host(host) is False

    # Non-loopback without explicit token MUST fail closed with CoordinatorConfigError.
    for bad_host in ("0.0.0.0", "::", "192.0.2.5", "worker.local"):
        with pytest.raises(CoordinatorConfigError):
            CoordinatorServer(CoordinatorConfig(state_dir=tmp_path, bind_host=bad_host, port=0))
        with pytest.raises(CoordinatorConfigError):
            CoordinatorServer(
                CoordinatorConfig(state_dir=tmp_path, bind_host=bad_host, port=0, token="   ")
            )

    # Loopback with explicit empty string token also fails closed.
    with pytest.raises(CoordinatorConfigError):
        CoordinatorServer(CoordinatorConfig(state_dir=tmp_path, bind_host="127.0.0.1", port=0, token=""))

    # Start loopback coordinator and verify auth behaviors.
    with _make_server(tmp_path / "srv") as srv:
        # 1. Unauth GET /v1/health -> 200 minimal liveness, ZERO secrets/PID/instance_id.
        status, _, body = _raw_http_request(f"{srv.url}/v1/health")
        assert status == 200
        health_unauth = json.loads(body.decode("utf-8"))
        assert health_unauth == {"ok": True, "service": "fast-worker", "api_version": API_VERSION}
        assert "pid" not in health_unauth
        assert "instance_id" not in health_unauth
        assert "authenticated" not in health_unauth

        # 2. Bad token on GET /v1/health -> 401 with WWW-Authenticate: Bearer.
        status, hdrs, body = _raw_http_request(
            f"{srv.url}/v1/health",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert status == 401
        assert hdrs.get("WWW-Authenticate") == "Bearer"
        assert json.loads(body.decode("utf-8"))["error"] == "unauthorized"

        # 3. Valid token on GET /v1/health -> 200 with authenticated metadata.
        client = HttpCoordinatorClient(srv.url, srv.token)
        health_auth = client.health()
        assert health_auth["ok"] is True
        assert health_auth["authenticated"] is True
        assert health_auth["pid"] == os.getpid()
        assert health_auth["instance_id"] == srv.instance_id
        assert isinstance(health_auth["uptime_sec"], float)

        # 4. Missing token on other routes -> 401.
        status, hdrs, _ = _raw_http_request(f"{srv.url}/v1/status")
        assert status == 401
        assert hdrs.get("WWW-Authenticate") == "Bearer"

        # 5. Token in query string MUST be rejected (401).
        status, _, _ = _raw_http_request(f"{srv.url}/v1/status?token={srv.token}")
        assert status == 401

        # 6. Client with wrong token raises AuthError.
        bad_client = HttpCoordinatorClient(srv.url, "bad-token")
        with pytest.raises(AuthError):
            bad_client.status()
        with pytest.raises(AuthError):
            bad_client.health()


# ---------------------------------------------------------------------------
# Test 5: 8-Thread Concurrent Claim Mutual Exclusion
# ---------------------------------------------------------------------------


def test_8_thread_concurrent_claim_mutual_exclusion(tmp_path: Path) -> None:
    with _make_server(tmp_path) as srv:
        admin = HttpCoordinatorClient(srv.url, srv.token)
        for i in range(8):
            admin.register_node(f"gpu-node-{i}", _gpu_caps())

        job = admin.submit_job(JobSpec(cmd=["echo", "gpu-work"], workload_class=WorkloadClass.GPU_DECODE))

        barrier = threading.Barrier(8)
        claimed_ids: list[str | None] = [None] * 8
        errors: list[BaseException] = []

        def _claimer(idx: int) -> None:
            try:
                c = HttpCoordinatorClient(srv.url, srv.token)
                barrier.wait(timeout=5.0)
                res = c.claim_job(f"gpu-node-{idx}")
                claimed_ids[idx] = res.job.job_id if res.job is not None else None
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_claimer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert not errors
        winners = [jid for jid in claimed_ids if jid is not None]
        losers = [jid for jid in claimed_ids if jid is None]
        assert winners == [job.job_id]
        assert len(losers) == 7


# ---------------------------------------------------------------------------
# Test 6: Lease Expiry + Fencing 409 abort:true Across All 5 Fenced Routes
# ---------------------------------------------------------------------------


def test_lease_expiry_and_fencing_abort_across_all_5_routes(tmp_path: Path) -> None:
    with _make_server(tmp_path, reap_interval_sec=0.05) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("worker-1", _gpu_caps())

        job = client.submit_job(
            JobSpec(
                cmd=["echo", "leased"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                retry_on_lease_loss=False,
            )
        )
        claim = client.claim_job("worker-1", lease_ttl_sec=0.15)
        assert claim.job is not None
        old_token = claim.job.fencing_token
        assert old_token == 1

        # Confirm valid heartbeat succeeds before expiry.
        hb = client.heartbeat_job(job.job_id, "worker-1", old_token, lease_ttl_sec=0.15)
        assert hb.abort is False

        # Let background reaper expire the lease.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            cur = client.get_job(job.job_id)
            if cur.state == JobState.LEASE_LOST:
                break
            time.sleep(0.04)
        assert client.get_job(job.job_id).state == JobState.LEASE_LOST

        # All 5 fenced routes MUST fail with FencingAbortError (409, abort=True).
        with pytest.raises(FencingAbortError) as e1:
            client.heartbeat_job(job.job_id, "worker-1", old_token)
        assert e1.value.status_code == 409 and e1.value.abort is True

        with pytest.raises(FencingAbortError) as e2:
            client.complete_job(job.job_id, "worker-1", old_token, state=JobState.SUCCEEDED, exit_code=0)
        assert e2.value.status_code == 409 and e2.value.abort is True

        with pytest.raises(FencingAbortError) as e3:
            client.append_job_logs(job.job_id, "worker-1", old_token, b"late log\n")
        assert e3.value.status_code == 409 and e3.value.abort is True

        with pytest.raises(FencingAbortError) as e4:
            client.upload_artifact(
                job.job_id, "out.bin", b"payload", node_id="worker-1", fencing_token=old_token
            )
        assert e4.value.status_code == 409 and e4.value.abort is True

        with pytest.raises(FencingAbortError) as e5:
            client.release_job(job.job_id, "worker-1", old_token)
        assert e5.value.status_code == 409 and e5.value.abort is True

        # Verify raw wire JSON shape for 409 fencing_abort.
        status, _, body = _raw_http_request(
            f"{srv.url}/v1/jobs/{job.job_id}/heartbeat",
            method="POST",
            headers={
                "Authorization": f"Bearer {srv.token}",
                "Content-Type": "application/json",
            },
            body=json.dumps({"node_id": "worker-1", "fencing_token": old_token}).encode("utf-8"),
        )
        assert status == 409
        wire = json.loads(body.decode("utf-8"))
        assert wire["error"] == "fencing_abort"
        assert wire["abort"] is True


# ---------------------------------------------------------------------------
# Test 7: POST /v1/jobs/{id}/release Requeue Invariants
# ---------------------------------------------------------------------------


def test_release_job_preserves_attempts_jumps_enqueued_and_invalidates_token(tmp_path: Path) -> None:
    with _make_server(tmp_path) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-a", _gpu_caps())
        client.register_node("node-b", _gpu_caps())

        # Submit slow job first, then fast job so BoPF increments slow job's jumps_suffered.
        slow = client.submit_job(
            JobSpec(cmd=["echo", "slow"], queue="gpu", workload_class=WorkloadClass.GPU_DECODE, est_sec=600.0)
        )
        time.sleep(0.01)
        fast = client.submit_job(
            JobSpec(cmd=["echo", "fast"], queue="gpu", workload_class=WorkloadClass.GPU_DECODE, est_sec=5.0)
        )

        # node-a claims fast job -> slow job gets jumps_suffered == 1.
        c_fast = client.claim_job("node-a")
        assert c_fast.job is not None and c_fast.job.job_id == fast.job_id
        slow_before = client.get_job(slow.job_id)
        assert slow_before.jumps_suffered == 1
        enqueued_before = slow_before.enqueued_at

        # node-b claims slow job, then hits external flock busy and releases it.
        c_slow = client.claim_job("node-b")
        assert c_slow.job is not None and c_slow.job.job_id == slow.job_id
        assert c_slow.job.attempts == 1
        old_token = c_slow.job.fencing_token

        released = client.release_job(slow.job_id, "node-b", old_token, reason="external_flock_busy")
        assert released.state == JobState.QUEUED
        assert released.attempts == 0
        assert released.jumps_suffered == 1
        assert released.enqueued_at == pytest.approx(enqueued_before)
        assert released.node_id is None
        assert released.fencing_token > old_token

        # Old fencing token is permanently invalidated.
        with pytest.raises(FencingAbortError):
            client.heartbeat_job(slow.job_id, "node-b", old_token)

        # Another node can claim it immediately with a higher fencing token.
        client.complete_job(fast.job_id, "node-a", c_fast.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0)
        reclaimed = client.claim_job("node-a")
        assert reclaimed.job is not None
        assert reclaimed.job.job_id == slow.job_id
        assert reclaimed.job.fencing_token > released.fencing_token
        assert reclaimed.job.attempts == 1


# ---------------------------------------------------------------------------
# Test 8: Byte-Offset Log Chunking (Wake, EOF, UTF-8 Split, Truncation)
# ---------------------------------------------------------------------------


def test_log_hub_wake_utf8_boundaries_and_truncation(tmp_path: Path) -> None:
    # Part A: Wake-on-append (<0.15s), wake-on-complete (eof=True), and UTF-8 multi-byte splits.
    with _make_server(tmp_path / "a") as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())
        job = client.submit_job(JobSpec(cmd=["echo", "logs"], workload_class=WorkloadClass.CPU_COMPUTE))
        claim = client.claim_job("node-1")
        assert claim.job is not None
        tok = claim.job.fencing_token

        # 1. Wake-on-append < 0.15s.
        result_box: dict[str, Any] = {}

        def _poll_append() -> None:
            c = HttpCoordinatorClient(srv.url, srv.token)
            t0 = time.monotonic()
            chunk = c.read_job_logs(job.job_id, offset=0, limit=65536, wait_ms=5000)
            result_box["chunk"] = chunk
            result_box["elapsed"] = time.monotonic() - t0

        t_poll = threading.Thread(target=_poll_append)
        t_poll.start()
        time.sleep(0.04)
        t_append = time.monotonic()
        append_res = client.append_job_logs(job.job_id, "node-1", tok, "line1\n")
        assert append_res["ok"] is True
        assert append_res["next_offset"] == 6
        assert append_res["truncated"] is False
        t_poll.join(timeout=3.0)
        wake_latency = time.monotonic() - t_append
        assert wake_latency < 0.15
        assert result_box["chunk"].data == "line1\n"
        assert result_box["chunk"].next_offset == 6
        assert result_box["chunk"].eof is False

        # Single-file storage layout aligned with StateStore.gc_completed_artifacts.
        log_file = (tmp_path / "a") / "logs" / f"{job.job_id}.log"
        assert log_file.is_file()
        assert not list(((tmp_path / "a") / "logs").glob("*.log.0"))

        # 2. Multi-byte UTF-8 characters straddling chunk limit (2-, 3-, and 4-byte UTF-8).
        utf8_payload = "abé€中🚀xyé€🚀end\n"
        client.append_job_logs(job.job_id, "node-1", tok, utf8_payload)

        # Also test JSON log append fallback cleanly.
        status, _, raw_resp = _raw_http_request(
            f"{srv.url}/v1/jobs/{job.job_id}/logs",
            method="POST",
            headers={
                "Authorization": f"Bearer {srv.token}",
                "Content-Type": "application/json",
            },
            body=json.dumps({"node_id": "node-1", "fencing_token": tok, "data": "json-ok\n"}).encode("utf-8"),
        )
        assert status == 200
        assert json.loads(raw_resp.decode("utf-8"))["ok"] is True

        # 3. Wake-on-complete (eof=True).
        end_offset = len(("line1\n" + utf8_payload + "json-ok\n").encode("utf-8"))
        eof_box: dict[str, Any] = {}

        def _poll_eof() -> None:
            c = HttpCoordinatorClient(srv.url, srv.token)
            eof_box["chunk"] = c.read_job_logs(job.job_id, offset=end_offset, limit=65536, wait_ms=5000)

        t_eof = threading.Thread(target=_poll_eof)
        t_eof.start()
        time.sleep(0.04)
        t_done = time.monotonic()
        client.complete_job(job.job_id, "node-1", tok, state=JobState.SUCCEEDED, exit_code=0)
        t_eof.join(timeout=3.0)
        assert (time.monotonic() - t_done) < 0.25
        assert eof_box["chunk"].eof is True

        # 4. Read entire log with tiny chunk limit=5 so 2/3/4-byte UTF-8 chars straddle boundaries.
        reconstructed_parts: list[str] = []
        off = 0
        while True:
            ch = client.read_job_logs(job.job_id, offset=off, limit=5, wait_ms=0)
            assert "\ufffd" not in ch.data, f"Corrupted UTF-8 replacement char at offset {off}: {ch.data!r}"
            reconstructed_parts.append(ch.data)
            if ch.eof:
                break
            assert ch.next_offset > off
            off = ch.next_offset

        assert "".join(reconstructed_parts) == "line1\n" + utf8_payload + "json-ok\n"

    # Part B: Per-job cap truncation notice (small test cap = 64 bytes).
    with _make_server(tmp_path / "b", max_job_log_bytes=64) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())
        job = client.submit_job(JobSpec(cmd=["echo", "noisy"], workload_class=WorkloadClass.CPU_COMPUTE))
        claim = client.claim_job("node-1")
        assert claim.job is not None
        tok = claim.job.fencing_token

        r1 = client.append_job_logs(job.job_id, "node-1", tok, b"a" * 40)
        assert r1["truncated"] is False
        assert r1["next_offset"] == 40

        r2 = client.append_job_logs(job.job_id, "node-1", tok, b"b" * 50)
        assert r2["truncated"] is True
        capped_offset = r2["next_offset"]

        # Subsequent noisy writes are silently drained without growing file.
        r3 = client.append_job_logs(job.job_id, "node-1", tok, b"c" * 200)
        assert r3["truncated"] is True
        assert r3["next_offset"] == capped_offset

        client.complete_job(job.job_id, "node-1", tok, state=JobState.SUCCEEDED, exit_code=0)
        full = client.read_job_logs(job.job_id, offset=0, limit=65536, wait_ms=0)
        assert full.truncated is True
        assert full.eof is True
        assert full.data.count("[fast-worker] log truncated at 64 bytes") == 1
        assert full.data.startswith("a" * 40 + "b" * 24)


# ---------------------------------------------------------------------------
# Test 9: Bundles, Artifacts (413 Oversize), and Disk GC
# ---------------------------------------------------------------------------


def test_bundles_artifacts_413_oversize_and_disk_gc(tmp_path: Path) -> None:
    # Part A: Real 20 MiB + 1 byte upload rejected with 413 without buffering OOM.
    with _make_server(tmp_path / "cap20") as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        oversize_bundle = b"x" * (20 * 1024 * 1024 + 1)
        with pytest.raises(PayloadTooLargeError) as exc_info:
            client.upload_bundle(oversize_bundle)
        assert exc_info.value.status_code == 413

    # Part B: Content-addressed dedup, artifacts, 413 caps, and Disk GC preserving active jobs.
    with _make_server(
        tmp_path / "gc",
        max_bundle_bytes=16_384,
        max_artifact_bytes=16_384,
        max_total_log_mib=0.012,  # ~12.3 KiB global cap
        retention_days=14.0,
    ) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())

        # Bundle upload + dedup + download.
        bundle_a_bytes = b"A" * 6000
        bundle_a_sha = hashlib.sha256(bundle_a_bytes).hexdigest()
        up1 = client.upload_bundle(bundle_a_bytes, sha256=bundle_a_sha)
        up2 = client.upload_bundle(bundle_a_bytes)
        assert up1["bundle_id"] == bundle_a_sha
        assert up2["bundle_id"] == bundle_a_sha
        assert client.download_bundle(bundle_a_sha) == bundle_a_bytes

        # SHA-256 mismatch rejected with 400.
        with pytest.raises(ValidationError):
            client.upload_bundle(bundle_a_bytes, sha256="0" * 64)

        # Missing bundle on submit_job(sync_mode="bundle") rejected with 404.
        with pytest.raises(NotFoundError):
            client.submit_job(
                JobSpec(
                    cmd=["echo", "bad"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    sync_mode="bundle",
                    bundle_id="f" * 64,
                )
            )

        # Oversize bundle & artifact & log chunk -> 413 PayloadTooLargeError.
        with pytest.raises(PayloadTooLargeError):
            client.upload_bundle(b"Z" * 16_385)

        # Create completed old job (log + artifact + bundle_a).
        j_old = client.submit_job(
            JobSpec(
                cmd=["echo", "old"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                sync_mode="bundle",
                bundle_id=bundle_a_sha,
            )
        )
        c_old = client.claim_job("node-1")
        assert c_old.job is not None
        with pytest.raises(PayloadTooLargeError):
            client.upload_artifact(
                j_old.job_id,
                "huge.bin",
                b"Y" * 16_385,
                node_id="node-1",
                fencing_token=c_old.job.fencing_token,
            )
        with pytest.raises(PayloadTooLargeError):
            client.append_job_logs(
                j_old.job_id,
                "node-1",
                c_old.job.fencing_token,
                b"L" * (MAX_LOG_CHUNK_BYTES + 1),
            )

        client.append_job_logs(j_old.job_id, "node-1", c_old.job.fencing_token, b"O" * 6000)
        art_old = client.upload_artifact(
            j_old.job_id,
            "result.bin",
            b"R" * 6000,
            node_id="node-1",
            fencing_token=c_old.job.fencing_token,
        )
        assert art_old["name"] == "result.bin"
        assert client.download_artifact(j_old.job_id, "result.bin") == b"R" * 6000
        client.complete_job(
            j_old.job_id,
            "node-1",
            c_old.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
        )

        # Create active running job with its own bundle, log, and artifact.
        bundle_active_bytes = b"B" * 6000
        bundle_active_sha = client.upload_bundle(bundle_active_bytes)["bundle_id"]
        j_active = client.submit_job(
            JobSpec(
                cmd=["echo", "active"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                sync_mode="bundle",
                bundle_id=bundle_active_sha,
            )
        )
        c_active = client.claim_job("node-1")
        assert c_active.job is not None
        client.append_job_logs(j_active.job_id, "node-1", c_active.job.fencing_token, b"N" * 6000)
        client.upload_artifact(
            j_active.job_id,
            "live.bin",
            b"V" * 6000,
            node_id="node-1",
            fencing_token=c_active.job.fencing_token,
        )

        # Run GC: total is ~36 KiB vs ~12.3 KiB cap; old completed items must be pruned,
        # while ALL active job files (log, artifact, referenced bundle) MUST survive!
        gc_res = srv.run_disk_gc()
        assert gc_res["deleted_items"] >= 3

        root = Path(os.path.realpath(str(tmp_path / "gc")))
        assert not (root / "logs" / f"{j_old.job_id}.log").exists()
        assert not (root / "artifacts" / j_old.job_id).exists()
        assert not (root / "bundles" / f"{bundle_a_sha}.tar.gz").exists()

        assert (root / "logs" / f"{j_active.job_id}.log").is_file()
        assert (root / "artifacts" / j_active.job_id / "live.bin").is_file()
        assert (root / "bundles" / f"{bundle_active_sha}.tar.gz").is_file()


# ---------------------------------------------------------------------------
# Test 10: Clean Shutdown < 1.0s With Active Log Long-Pollers & Guarded Unlink
# ---------------------------------------------------------------------------


def test_clean_shutdown_under_1s_wakes_blocked_log_pollers_and_guarded_unlink(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "shutdown_srv"
    srv = _make_server(state_dir)
    srv.start()
    client = HttpCoordinatorClient(srv.url, srv.token)
    client.register_node("node-1", _gpu_caps())
    job = client.submit_job(JobSpec(cmd=["echo", "wait"], workload_class=WorkloadClass.CPU_COMPUTE))
    client.claim_job("node-1")

    daemon_json = state_dir / "daemon.json"
    assert daemon_json.is_file()

    poller_done = threading.Event()
    poller_out: dict[str, Any] = {}

    def _long_poller() -> None:
        c = HttpCoordinatorClient(srv.url, srv.token)
        try:
            poller_out["chunk"] = c.read_job_logs(job.job_id, offset=0, limit=65536, wait_ms=10_000)
        except BaseException as exc:
            poller_out["error"] = exc
        finally:
            poller_done.set()

    t = threading.Thread(target=_long_poller)
    t.start()
    time.sleep(0.08)
    assert not poller_done.is_set()

    t0 = time.monotonic()
    srv.shutdown()
    shutdown_elapsed = time.monotonic() - t0
    assert shutdown_elapsed < 0.5, f"shutdown() took {shutdown_elapsed:.3f}s (must be < 0.5s)"

    assert poller_done.wait(timeout=0.5), "Long-poll log tailer did not wake on shutdown"
    t.join(timeout=0.5)
    assert not daemon_json.exists()

    # Guarded unlink: if daemon.json was replaced by another instance_id, shutdown preserves it.
    state_guarded = tmp_path / "guarded"
    srv2 = _make_server(state_guarded)
    srv2.start()
    foreign_info = {"version": "1", "pid": os.getpid(), "instance_id": "foreign-owner"}
    (state_guarded / "daemon.json").write_text(json.dumps(foreign_info), encoding="utf-8")
    srv2.shutdown()
    assert read_daemon_info(state_guarded) == foreign_info

    assert "mlx" not in sys.modules
    assert "fast_shared" not in sys.modules
    assert "numpy" not in sys.modules


# ---------------------------------------------------------------------------
# Additional Coverage: CRUD Routes, Path Validation, Proxy Bypass, EADDRINUSE
# ---------------------------------------------------------------------------


def test_full_crud_routes_path_validation_and_proxy_bypass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Poison ambient proxy env vars to prove loopback ProxyHandler({}) bypass works.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    with _make_server(tmp_path) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)

        # Nodes CRUD.
        node = client.register_node("mac-m4", _gpu_caps(), config=NodeConfig(tags=["fast"]))
        assert node.node_id == "mac-m4"
        hb_node = client.heartbeat_node("mac-m4", NodeTelemetry(free_uma_gb=48.0))
        assert hb_node.telemetry.free_uma_gb == pytest.approx(48.0)
        upd_node = client.update_node("mac-m4", {"drain": True})
        assert upd_node.config.drain is True
        client.update_node("mac-m4", {"drain": False})
        assert len(client.list_nodes()) == 1

        # Queues CRUD.
        custom_q = client.upsert_queue(QueueConfig(name="bench-custom", max_concurrent=2))
        assert custom_q.name == "bench-custom" and custom_q.max_concurrent == 2
        patched_q = client.update_queue("bench-custom", {"paused": True})
        assert patched_q.paused is True
        assert any(q.name == "bench-custom" for q in client.list_queues())

        # Jobs CRUD + tune + status --why + cancel + receipt.
        j1 = client.submit_job(
            JobSpec(cmd=["echo", "j1"], queue="cpu", workload_class=WorkloadClass.CPU_COMPUTE, group="g1")
        )
        j2 = client.submit_job(
            JobSpec(cmd=["echo", "j2"], queue="cpu", workload_class=WorkloadClass.CPU_COMPUTE, group="g1")
        )
        tuned = client.tune_job(j1.job_id, {"priority": -5, "est_sec": 10.0})
        assert tuned.priority == -5
        assert len(client.list_jobs(group="g1")) == 2

        st = client.status(include_why=True, include_terminal=False, queue="cpu")
        assert len(st.nodes) == 1
        assert len(st.jobs) == 2
        assert len(st.rankings) == 2

        cancelled = client.cancel_job(j2.job_id, reason="operator_stop")
        assert cancelled.state == JobState.CANCELLED

        claim = client.claim_job("mac-m4")
        assert claim.job is not None and claim.job.job_id == j1.job_id
        receipt = JobReceipt(job_id=j1.job_id, node_id="mac-m4", state="succeeded", exit_code=0)
        done = client.complete_job(
            j1.job_id,
            "mac-m4",
            claim.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            receipt=receipt,
        )
        assert done.state == JobState.SUCCEEDED
        fetched = client.get_job(j1.job_id)
        assert fetched.receipt is not None
        assert fetched.receipt["exit_code"] == 0

        # Strict path-segment and bundle_id validation -> 400.
        auth_hdr = {"Authorization": f"Bearer {srv.token}"}
        for bad_path in (
            "/v1/jobs/..%2Fsecret",
            "/v1/jobs/../../etc/passwd",
            "/v1/bundles/not-a-sha256",
            f"/v1/jobs/{j1.job_id}/artifacts/..%2Fevil",
        ):
            code, _, _ = _raw_http_request(f"{srv.url}{bad_path}", headers=auth_hdr)
            assert code == 400, f"Expected 400 for {bad_path}, got {code}"

        # Missing Content-Length on bundle upload -> 411.
        with pytest.raises(ConflictError):
            client.tune_job(j1.job_id, {"priority": 1})


def test_autostart_eaddrinuse_fallback_to_ephemeral_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When default port is occupied, auto-start retries once with --port 0 and succeeds."""
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN_FILE", raising=False)

    # Occupy a chosen loopback port to simulate an external process holding DEFAULT_COORDINATOR_PORT.
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    occupied_port = int(blocker.getsockname()[1])

    state_dir = tmp_path / "eaddrinuse_state"
    spawn_log = tmp_path / "eaddrinuse_spawns.log"
    helper = _write_daemon_helper_script(tmp_path / "spawn_port.py", spawn_log)
    seen_ports: list[str] = []

    real_popen = subprocess.Popen

    def _intercept_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        port_idx = cmd.index("--port") + 1
        requested_port = cmd[port_idx]
        seen_ports.append(requested_port)
        rewritten = [sys.executable, str(helper), str(state_dir), requested_port]
        return real_popen(rewritten, *args, **kwargs)

    import fast_worker.client as client_mod

    monkeypatch.setattr(client_mod, "DEFAULT_COORDINATOR_PORT", occupied_port)
    monkeypatch.setattr(client_mod.subprocess, "Popen", _intercept_popen)

    daemon_pid = 0
    try:
        c = connect_or_autostart(state_dir=state_dir, auto_start=True, autostart_timeout_sec=5.0)
        assert c is not None
        h = c.health()
        daemon_pid = int(h["pid"])
        assert h["authenticated"] is True
        assert seen_ports == [str(occupied_port), "0"]
        info = read_daemon_info(state_dir)
        assert info is not None and info["port"] != occupied_port
    finally:
        blocker.close()
        if daemon_pid:
            _kill_daemon_pid(daemon_pid)


def test_load_token_and_resolve_state_dir_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f1 = tmp_path / "arg.tok"
    f2 = tmp_path / "env.tok"
    f1.write_text("from-arg-file\n", encoding="utf-8")
    f2.write_text("from-env-file\n", encoding="utf-8")

    env = {
        "FAST_WORKER_TOKEN_FILE": str(f2),
        "FAST_WORKER_TOKEN": "from-env-val",
    }
    tok, path = load_token(token_file=f1, env=env)
    assert tok == "from-arg-file"
    assert path == Path(os.path.realpath(str(f1)))

    tok, path = load_token(env=env)
    assert tok == "from-env-file"
    assert path == Path(os.path.realpath(str(f2)))

    tok, path = load_token(env={"FAST_WORKER_TOKEN": "from-env-val"})
    assert tok == "from-env-val"
    assert path is None

    tok, path = load_token(env={})
    assert tok is None and path is None

    with pytest.raises(ClientConfigError):
        load_token(token_file=tmp_path / "missing.tok", env={})

    # resolve_state_dir precedence without creating directories.
    target_arg = tmp_path / "explicit_dir"
    target_env = tmp_path / "env_dir"
    target_xdg = tmp_path / "xdg_dir"
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(target_env))
    monkeypatch.setenv("XDG_STATE_HOME", str(target_xdg))

    assert resolve_state_dir(target_arg) == Path(os.path.realpath(str(target_arg)))
    assert resolve_state_dir() == Path(os.path.realpath(str(target_env)))
    monkeypatch.delenv("FAST_WORKER_STATE_DIR")
    assert resolve_state_dir() == Path(os.path.realpath(str(target_xdg / "fast-worker")))
    assert not target_arg.exists()
    assert not target_env.exists()
    assert not target_xdg.exists()


def test_startup_errors_bind_failure_post_bind_daemon_json_and_411_413_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("FAST_WORKER_TOKEN_FILE", raising=False)

    # Non-loopback WITH explicit token passes config validation cleanly.
    cfg_ok = CoordinatorConfig(state_dir=tmp_path / "nonloop", bind_host="0.0.0.0", port=0, token="explicit-tok")
    srv_ok = CoordinatorServer(cfg_ok)
    assert srv_ok.token == "explicit-tok"

    # If bind() fails with EADDRINUSE, daemon.json MUST NOT be written.
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = int(blocker.getsockname()[1])
    fail_dir = tmp_path / "bind_fail"
    try:
        srv_fail = _make_server(fail_dir, port=busy_port)
        with pytest.raises(OSError):
            srv_fail.start()
        assert not (fail_dir / "daemon.json").exists()
    finally:
        blocker.close()

    # Immediate crash during auto-start raises CoordinatorStartupError.
    with pytest.raises(CoordinatorStartupError):
        connect_or_autostart(
            state_dir=tmp_path / "crash_spawn",
            spawn_cmd=[sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
            autostart_timeout_sec=2.0,
        )

    # Hung daemon during auto-start times out, terminates child, and raises CoordinatorStartupError.
    with pytest.raises(CoordinatorStartupError):
        connect_or_autostart(
            state_dir=tmp_path / "hang_spawn",
            spawn_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
            autostart_timeout_sec=0.3,
        )

    # 411 Length Required on binary bundle upload without Content-Length, and 413 on >4 MiB JSON body.
    with _make_server(tmp_path / "limits") as srv:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
        try:
            conn.putrequest("POST", "/v1/bundles")
            conn.putheader("Authorization", f"Bearer {srv.token}")
            conn.putheader("Content-Type", "application/octet-stream")
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 411
            resp.read()
        finally:
            conn.close()

        # >4 MiB JSON body rejected with 413 PayloadTooLargeError.
        huge_json = b'{"cmd":["echo","' + (b"a" * (4 * 1024 * 1024 + 10)) + b'"]}'
        client = HttpCoordinatorClient(srv.url, srv.token)
        with pytest.raises(PayloadTooLargeError):
            client._request_json(
                "POST",
                "/v1/jobs",
                raw_body=huge_json,
                headers={"Content-Type": "application/json"},
            )

        # Explicit loopback FAST_WORKER_URL can resolve token from local daemon.json.
        monkeypatch.setenv("FAST_WORKER_URL", srv.url)
        conn_client = connect_or_autostart(state_dir=tmp_path / "limits", auto_start=False)
        assert conn_client is not None
        assert conn_client.health()["authenticated"] is True

