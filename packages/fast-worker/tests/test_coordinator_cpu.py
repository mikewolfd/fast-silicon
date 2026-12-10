"""Comprehensive CPU tests for fast_worker.coordinator and fast_worker.client (Stream 2A).

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

import hashlib
import http.client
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
    ROUTE_GC,
    AuthError,
    ConflictError,
    CoordinatorClient,
    FencingAbortError,
    GcResult,
    NotFoundError,
    SubmitJobResult,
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
    assert len(proto_methods) == 26
    assert "gc" in proto_methods
    assert "submit_job_result" in proto_methods
    for name in proto_methods:
        proto_sig = inspect.signature(getattr(CoordinatorClient, name))
        impl_sig = inspect.signature(getattr(HttpCoordinatorClient, name))
        assert list(proto_sig.parameters.keys()) == list(impl_sig.parameters.keys()), (
            f"Signature mismatch on {name}: {proto_sig} vs {impl_sig}"
        )

    assert "tag" in inspect.signature(CoordinatorClient.status).parameters
    assert "tag" in inspect.signature(CoordinatorClient.list_jobs).parameters
    hb_params = inspect.signature(CoordinatorClient.heartbeat_job).parameters
    assert "last_output_at" in hb_params
    assert "last_log_line" in hb_params

    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC_DIR
    script = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "bare_ms = (time.perf_counter() - t0) * 1000.0\n"
        "assert bare_ms < 25.0, f'bare import too slow: {bare_ms:.2f}ms'\n"
        "for sym in (\n"
        "    'effective_wall_timeout_sec', 'compute_valid_row61', 'sanitize_log_line',\n"
        "    'estimate_queue_etas', 'GcRequest', 'GcResult', 'SubmitJobResult',\n"
        "    'JobHeartbeatPayload', 'ROUTE_GC', 'MEM_WORKLOAD_CLASSES', 'parse_duration_spec',\n"
        "):\n"
        "    assert getattr(fast_worker, sym) is not None, f'missing export: {sym}'\n"
        "import fast_worker.coordinator\n"
        "import fast_worker.client\n"
        "assert 'mlx' not in sys.modules, 'mlx unexpectedly loaded'\n"
        "assert 'fast_shared' not in sys.modules, 'fast_shared unexpectedly loaded'\n"
        "assert 'numpy' not in sys.modules, 'numpy unexpectedly loaded'\n"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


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
    # is_loopback_host strict matrix (including IPv4-mapped IPv6).
    from fast_worker.client import _is_loopback_host as client_is_loopback_host

    for host in (
        "127.0.0.1",
        "127.0.1.5",
        "::1",
        "[::1]",
        "::ffff:127.0.0.1",
        "[::ffff:127.0.0.1]",
        "localhost",
        "LOCALHOST",
    ):
        assert is_loopback_host(host) is True
        assert client_is_loopback_host(host) is True
    for host in (
        "0.0.0.0",
        "::",
        "[::]",
        "::ffff:10.0.0.1",
        "[::ffff:10.0.0.1]",
        "192.168.1.20",
        "100.64.0.5",
        "myhost.local",
        "",
        "  ",
    ):
        assert is_loopback_host(host) is False
        assert client_is_loopback_host(host) is False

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


# ---------------------------------------------------------------------------
# Regression Tests for Review Findings (P1-1 through P2-5)
# ---------------------------------------------------------------------------


def test_p1_1_log_hub_waits_without_busy_spin_on_incomplete_trailing_utf8(
    tmp_path: Path,
) -> None:
    """Incomplete trailing UTF-8 at non-terminal EOF waits instead of hot-spinning."""
    with _make_server(tmp_path) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())
        job = client.submit_job(JobSpec(cmd=["echo", "utf8"], workload_class=WorkloadClass.CPU_COMPUTE))
        claim = client.claim_job("node-1")
        assert claim.job is not None
        tok = claim.job.fencing_token

        # Append ASCII prefix + first 2 bytes of 4-byte UTF-8 emoji U+1F600 (F0 9F 98 80).
        client.append_job_logs(job.job_id, "node-1", tok, b"hello\xf0\x9f")

        # First read advances cleanly to offset=5 without returning corrupt UTF-8.
        ch1 = client.read_job_logs(job.job_id, offset=0, limit=65536, wait_ms=0)
        assert ch1.data == "hello"
        assert ch1.offset == 0
        assert ch1.next_offset == 5
        assert ch1.eof is False

        # Reading at offset=5 with wait_ms=250 MUST actually wait (not zero-wait hot-spin!).
        t0 = time.monotonic()
        ch_wait = client.read_job_logs(job.job_id, offset=5, limit=65536, wait_ms=250)
        elapsed_wait = time.monotonic() - t0
        assert elapsed_wait >= 0.18, f"read_job_logs busy-spun in {elapsed_wait:.4f}s instead of waiting"
        assert ch_wait.data == ""
        assert ch_wait.offset == 5
        assert ch_wait.next_offset == 5
        assert ch_wait.eof is False

        # Long-poll at offset=5 wakes immediately when remaining UTF-8 bytes arrive.
        wake_box: dict[str, Any] = {}

        def _waiter() -> None:
            c = HttpCoordinatorClient(srv.url, srv.token)
            wake_box["chunk"] = c.read_job_logs(job.job_id, offset=5, limit=65536, wait_ms=5000)
            wake_box["done_at"] = time.monotonic()

        t = threading.Thread(target=_waiter)
        t.start()
        time.sleep(0.05)
        t_append = time.monotonic()
        client.append_job_logs(job.job_id, "node-1", tok, b"\x98\x80")
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert (wake_box["done_at"] - t_append) < 0.25
        assert wake_box["chunk"].data == "\U0001f600"
        assert wake_box["chunk"].offset == 5
        assert wake_box["chunk"].next_offset == 9
        assert wake_box["chunk"].eof is False

        # Trailing incomplete bytes flush cleanly with replacement char when job terminates.
        client.append_job_logs(job.job_id, "node-1", tok, b"\xf0\x9f")
        term_box: dict[str, Any] = {}

        def _term_waiter() -> None:
            c = HttpCoordinatorClient(srv.url, srv.token)
            term_box["chunk"] = c.read_job_logs(job.job_id, offset=9, limit=65536, wait_ms=5000)

        t_term = threading.Thread(target=_term_waiter)
        t_term.start()
        time.sleep(0.05)
        client.complete_job(job.job_id, "node-1", tok, state=JobState.SUCCEEDED, exit_code=0)
        t_term.join(timeout=3.0)
        assert not t_term.is_alive()
        assert term_box["chunk"].eof is True
        assert term_box["chunk"].next_offset == 11
        assert "\ufffd" in term_box["chunk"].data


def test_p1_2_partial_startup_thread_failure_does_not_deadlock_and_releases_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injecting RuntimeError in Thread.start must fail fast (<1s) without deadlocking."""
    real_start = threading.Thread.start

    # Case 1: Fail on first Thread.start (fw-coord-http never starts; httpd.shutdown MUST NOT run).
    chosen_port = _find_closed_loopback_port()
    fail_first_dir = tmp_path / "fail_first"

    def _fail_first_start(self: threading.Thread) -> None:
        if self.name == "fw-coord-http":
            raise RuntimeError("simulated thread start failure (http)")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _fail_first_start)
    srv1 = _make_server(fail_first_dir, port=chosen_port)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="simulated thread start failure"):
        srv1.start()
    elapsed1 = time.monotonic() - t0
    assert elapsed1 < 1.0, f"start() deadlocked/stalled for {elapsed1:.3f}s on http thread failure"
    assert srv1._httpd is None
    assert srv1._http_thread is None
    assert srv1._maint_thread is None
    assert srv1._store is None
    assert not (fail_first_dir / "daemon.json").exists()

    # Verify the bound port was released cleanly.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", chosen_port))

    # Case 2: Fail on second Thread.start (fw-coord-http started, fw-coord-maint fails).
    chosen_port2 = _find_closed_loopback_port()
    fail_second_dir = tmp_path / "fail_second"

    def _fail_second_start(self: threading.Thread) -> None:
        if self.name == "fw-coord-maint":
            raise RuntimeError("simulated thread start failure (maint)")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _fail_second_start)
    srv2 = _make_server(fail_second_dir, port=chosen_port2)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="simulated thread start failure"):
        srv2.start()
    elapsed2 = time.monotonic() - t0
    assert elapsed2 < 1.0, f"start() deadlocked/stalled for {elapsed2:.3f}s on maint thread failure"
    assert srv2._httpd is None
    assert srv2._http_thread is None
    assert srv2._maint_thread is None
    assert srv2._store is None
    assert not (fail_second_dir / "daemon.json").exists()

    # Verify port released and shutdown() is safe to call afterwards.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", chosen_port2))
    srv2.shutdown()


def test_p1_3_log_hub_refcount_cleanup_and_deleted_log_file_graceful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_LogHub._states returns to empty after operations and handles GC-deleted logs cleanly."""
    with _make_server(tmp_path) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())

        job_ids: list[str] = []
        for idx in range(5):
            job = client.submit_job(
                JobSpec(cmd=["echo", f"j{idx}"], workload_class=WorkloadClass.CPU_COMPUTE)
            )
            claim = client.claim_job("node-1")
            assert claim.job is not None
            tok = claim.job.fencing_token
            client.append_job_logs(job.job_id, "node-1", tok, f"log-line-{idx}\n")
            ch = client.read_job_logs(job.job_id, offset=0, limit=4096, wait_ms=0)
            assert ch.data == f"log-line-{idx}\n"
            client.complete_job(job.job_id, "node-1", tok, state=JobState.SUCCEEDED, exit_code=0)
            job_ids.append(job.job_id)

        # After all appends/reads complete, _states MUST be completely empty (O(active) memory).
        assert len(srv._log_hub._states) == 0

        # Active waiter occupies exactly 1 entry while waiting, then returns to 0 on exit.
        live_job = client.submit_job(
            JobSpec(cmd=["echo", "live"], workload_class=WorkloadClass.CPU_COMPUTE)
        )
        live_claim = client.claim_job("node-1")
        assert live_claim.job is not None
        live_tok = live_claim.job.fencing_token

        def _poller() -> None:
            c = HttpCoordinatorClient(srv.url, srv.token)
            c.read_job_logs(live_job.job_id, offset=0, limit=4096, wait_ms=5000)

        t = threading.Thread(target=_poller)
        t.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(srv._log_hub._states) == 0:
            time.sleep(0.01)
        assert len(srv._log_hub._states) == 1
        client.append_job_logs(live_job.job_id, "node-1", live_tok, "wake\n")
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(srv._log_hub._states) == 0

        # Delete completed job's log file on disk and verify HTTP 200 empty LogChunk (no HTTP 500).
        deleted_job_id = job_ids[0]
        log_path = srv._logs_dir / f"{deleted_job_id}.log"
        assert log_path.is_file()
        log_path.unlink()

        ch_deleted = client.read_job_logs(deleted_job_id, offset=0, limit=4096, wait_ms=0)
        assert ch_deleted.data == ""
        assert ch_deleted.offset == 0
        assert ch_deleted.next_offset == 0
        assert ch_deleted.eof is True
        assert ch_deleted.truncated is False
        assert len(srv._log_hub._states) == 0

        # Simulate exact GC race: file disappears between _file_size() and open().
        monkeypatch.setattr(srv._log_hub, "_file_size", staticmethod(lambda _p: 128))
        ch_race = client.read_job_logs(deleted_job_id, offset=10, limit=4096, wait_ms=0)
        assert ch_race.data == ""
        assert ch_race.offset == 10
        assert ch_race.next_offset == 10
        assert ch_race.eof is True
        assert ch_race.truncated is False
        assert len(srv._log_hub._states) == 0


def test_p2_4_shutdown_race_skips_is_terminal_after_shutdown_and_guards_closed_store(
    tmp_path: Path,
) -> None:
    """Shutdown skips re-calling is_terminal_fn() and guards closed StateStore RuntimeError."""
    from fast_worker.coordinator import _LogHub

    hub = _LogHub(tmp_path / "logs", max_job_log_bytes=1024)
    shutdown_event = threading.Event()
    calls = 0

    def _is_terminal_counting() -> bool:
        nonlocal calls
        calls += 1
        if shutdown_event.is_set():
            raise RuntimeError("StateStore is closed")
        return False

    # Case 1: shutdown_event already set -> is_terminal_fn is never called.
    shutdown_event.set()
    ch0 = hub.read_chunk(
        "job-a",
        offset=0,
        limit=1024,
        wait_ms=1000,
        is_terminal_fn=_is_terminal_counting,
        shutdown_event=shutdown_event,
    )
    assert calls == 0
    assert ch0.data == "" and ch0.eof is False and ch0.next_offset == 0
    assert len(hub._states) == 0

    # Case 2: shutdown_event set while waiting -> wakes immediately without calling is_terminal_fn again.
    shutdown_event.clear()
    out: dict[str, Any] = {}

    def _wait_reader() -> None:
        out["chunk"] = hub.read_chunk(
            "job-b",
            offset=0,
            limit=1024,
            wait_ms=5000,
            is_terminal_fn=_is_terminal_counting,
            shutdown_event=shutdown_event,
        )

    t = threading.Thread(target=_wait_reader)
    t.start()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and calls == 0:
        time.sleep(0.01)
    assert calls == 1
    calls_before_shutdown = calls
    shutdown_event.set()
    hub.notify_all()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert calls == calls_before_shutdown
    assert out["chunk"].data == ""
    assert out["chunk"].eof is False
    assert len(hub._states) == 0

    # Case 3: End-to-end _handle_read_job_logs _is_terminal() guards RuntimeError on closed store.
    srv = _make_server(tmp_path / "srv_shutdown_race")
    srv.start()
    try:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("node-1", _gpu_caps())
        job = client.submit_job(JobSpec(cmd=["echo", "race"], workload_class=WorkloadClass.CPU_COMPUTE))
        client.claim_job("node-1")

        real_get_job = srv.store.get_job
        get_calls = 0

        def _racy_get_job(jid: str) -> Any:
            nonlocal get_calls
            get_calls += 1
            if get_calls >= 2:
                srv._shutdown_event.set()
                raise RuntimeError("StateStore is closed")
            return real_get_job(jid)

        srv.store.get_job = _racy_get_job  # type: ignore[method-assign]
        ch_race = client.read_job_logs(job.job_id, offset=0, limit=1024, wait_ms=500)
        assert ch_race.data == ""
        assert ch_race.eof is False
        assert ch_race.next_offset == 0
    finally:
        srv.shutdown()


def test_p2_5_strict_content_length_client_port_validation_and_incomplete_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject duplicate/non-strict Content-Length, invalid URL ports, and handle IncompleteRead."""
    # 1. Client _validate_base_url rejects bad ports and malformed IPv6 URLs with ClientConfigError.
    for bad_url in (
        "http://127.0.0.1:99999",
        "http://127.0.0.1:abc",
        "http://127.0.0.1:-1",
        "http://[::1",
    ):
        with pytest.raises(ClientConfigError):
            HttpCoordinatorClient(bad_url, "tok-123")

    # 2. Client catches http.client.IncompleteRead during HTTPError.read() cleanly.
    client_ir = HttpCoordinatorClient("http://127.0.0.1:7842", "tok-123")

    class _TruncatedHTTPError(urllib.error.HTTPError):
        def read(self, amt: int | None = None) -> bytes:
            raise http.client.IncompleteRead(b'{"error":')

    def _raise_incomplete_read(req: Any, timeout: float | None = None) -> Any:
        raise _TruncatedHTTPError(
            req.full_url,
            413,
            "Payload Too Large",
            http.client.HTTPMessage(),
            None,
        )

    monkeypatch.setattr(client_ir._opener, "open", _raise_incomplete_read)
    with pytest.raises(PayloadTooLargeError):
        client_ir.health()

    # 3. Server rejects duplicate Content-Length and signed/underscore Content-Length with HTTP 400.
    with _make_server(tmp_path) as srv:
        def _send_raw_http(raw_request: bytes) -> int:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                sock.sendall(raw_request)
                resp_bytes = b""
                while b"\r\n" not in resp_bytes:
                    part = sock.recv(4096)
                    if not part:
                        break
                    resp_bytes += part
            status_line = resp_bytes.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            return int(status_line.split(" ")[1])

        auth = f"Authorization: Bearer {srv.token}\r\n"

        # Duplicate Content-Length headers -> 400.
        dup_req = (
            "POST /v1/jobs HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"{auth}"
            "Content-Type: application/json\r\n"
            "Content-Length: 2\r\n"
            "Content-Length: 2\r\n"
            "\r\n"
            "{}"
        ).encode("ascii")
        assert _send_raw_http(dup_req) == 400

        # Signed or underscore Content-Length values -> 400.
        for bad_cl in ("+2", "1_000", "-1", "abc"):
            bad_req = (
                "POST /v1/jobs HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                f"{auth}"
                "Content-Type: application/json\r\n"
                f"Content-Length: {bad_cl}\r\n"
                "\r\n"
                "{}"
            ).encode("ascii")
            assert _send_raw_http(bad_req) == 400, f"Expected 400 for Content-Length: {bad_cl!r}"


# ---------------------------------------------------------------------------
# Iteration Tests: /v1/gc, Dedupe Submit, Tag Filtering, ETAs, Heartbeat Liveness
# ---------------------------------------------------------------------------


def test_coordinator_gc_dedupe_tags_etas_and_liveness_heartbeat(tmp_path: Path) -> None:
    with _make_server(tmp_path) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        auth_hdr = {"Authorization": f"Bearer {srv.token}"}
        client.register_node("m4-node", _gpu_caps())

        # 1. Auth & method enforcement on POST /v1/gc.
        code_unauth, hdrs_unauth, _ = _raw_http_request(
            f"{srv.url}{ROUTE_GC}", method="POST", body=b"{}"
        )
        assert code_unauth == 401
        assert hdrs_unauth.get("WWW-Authenticate") == "Bearer"

        code_get, _, _ = _raw_http_request(
            f"{srv.url}{ROUTE_GC}", method="GET", headers=auth_hdr
        )
        assert code_get == 405

        with pytest.raises(ValidationError):
            client.gc(older_than_sec=-10.0)

        # 2. Idempotent POST /v1/jobs with dedupe_key (SubmitJobResult + backward-compatible submit_job).
        spec_dedupe = JobSpec(
            cmd=["echo", "gpu-1"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            est_sec=90.0,
            tags=("eval", "nightly"),
            dedupe_key="nightly-eval-01",
        )
        sub1 = client.submit_job_result(spec_dedupe)
        assert isinstance(sub1, SubmitJobResult)
        assert sub1.deduped is False
        j1 = sub1.job

        # Second submission with same dedupe_key returns existing job and deduped=True (HTTP 200).
        status_dup, _, body_dup = _raw_http_request(
            f"{srv.url}/v1/jobs",
            method="POST",
            headers={**auth_hdr, "Content-Type": "application/json"},
            body=json.dumps(spec_dedupe.to_dict()).encode("utf-8"),
        )
        assert status_dup == 200
        dup_wire = json.loads(body_dup.decode("utf-8"))
        assert dup_wire["deduped"] is True
        assert dup_wire["job"]["job_id"] == j1.job_id

        sub2 = client.submit_job_result(spec_dedupe)
        assert sub2.deduped is True
        assert sub2.job.job_id == j1.job_id

        # Backward-compatible submit_job() still returns JobRecord directly.
        j1_compat = client.submit_job(spec_dedupe)
        assert j1_compat.job_id == j1.job_id

        # Submit two more tagged jobs (one GPU queued behind j1, one CPU with distinct tag).
        j2 = client.submit_job(
            JobSpec(
                cmd=["echo", "gpu-2"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec=45.0,
                tags=("eval", "m4"),
            )
        )
        j3 = client.submit_job(
            JobSpec(
                cmd=["echo", "cpu-other"],
                queue="cpu",
                workload_class=WorkloadClass.CPU_COMPUTE,
                est_sec=120.0,
                tags=("other",),
            )
        )

        # 3. Tag filtering on GET /v1/jobs & GET /v1/status.
        eval_jobs = client.list_jobs(tag="eval")
        assert {j.job_id for j in eval_jobs} == {j1.job_id, j2.job_id}
        m4_jobs = client.list_jobs(tag="m4")
        assert [j.job_id for j in m4_jobs] == [j2.job_id]

        st_eval = client.status(tag="eval")
        assert {j.job_id for j in st_eval.jobs} == {j1.job_id, j2.job_id}
        assert j3.job_id not in {j.job_id for j in st_eval.jobs}

        # Reject tag query containing control character with 400.
        code_bad_tag, _, _ = _raw_http_request(
            f"{srv.url}/v1/jobs?tag=bad%00tag", headers=auth_hdr
        )
        assert code_bad_tag == 400

        # 4. Heartbeat forwards last_output_at + last_log_line & status returns ETAs.
        claim = client.claim_job("m4-node")
        assert claim.job is not None
        running_job = claim.job
        assert running_job.job_id == j2.job_id  # shortest est_sec=45.0 claimed first
        tok = running_job.fencing_token

        hb1 = client.heartbeat_job(
            running_job.job_id,
            "m4-node",
            tok,
            lease_ttl_sec=30.0,
            last_output_at=1700000000.5,
            last_log_line="\x1b[32mstep 10 loss=0.42\n",
        )
        assert hb1.abort is False
        live = client.get_job(running_job.job_id)
        assert live.last_output_at == pytest.approx(1700000000.5)
        assert live.last_log_line == "step 10 loss=0.42"

        # Subsequent heartbeat without liveness fields preserves previous values.
        hb2 = client.heartbeat_job(running_job.job_id, "m4-node", tok, lease_ttl_sec=30.0)
        assert hb2.abort is False
        live_after = client.get_job(running_job.job_id)
        assert live_after.last_output_at == pytest.approx(1700000000.5)
        assert live_after.last_log_line == "step 10 loss=0.42"

        st_etas = client.status()
        assert running_job.job_id in st_etas.etas
        assert st_etas.etas[running_job.job_id]["start_eta_sec"] == 0.0
        assert j1.job_id in st_etas.etas
        assert st_etas.etas[j1.job_id]["start_eta_sec"] > 0.0
        assert st_etas.etas[j1.job_id]["done_eta_sec"] > st_etas.etas[j1.job_id]["start_eta_sec"]

        # 5. Complete running job with logs/artifacts, backdate finished_at, and test POST /v1/gc.
        client.append_job_logs(running_job.job_id, "m4-node", tok, "done line\n")
        client.upload_artifact(
            running_job.job_id,
            "summary.txt",
            b"ok-result",
            node_id="m4-node",
            fencing_token=tok,
        )
        client.complete_job(
            running_job.job_id,
            "m4-node",
            tok,
            state=JobState.SUCCEEDED,
            exit_code=0,
        )

        # Backdate finished_at so older_than_sec=3600 selects only the completed job.
        old_ts = time.time() - 7200.0
        with srv.store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET finished_at = ? WHERE job_id = ?",
                (old_ts, running_job.job_id),
            )

        dry = client.gc(older_than_sec=3600.0, dry_run=True)
        assert isinstance(dry, GcResult)
        assert dry.dry_run is True
        assert dry.pruned_jobs == 1
        assert dry.pruned_job_ids == [running_job.job_id]
        assert dry.removed_files >= 2
        assert dry.freed_bytes > 0
        # Dry run must NOT delete DB row or files!
        assert client.get_job(running_job.job_id).job_id == running_job.job_id
        assert (srv._logs_dir / f"{running_job.job_id}.log").is_file()

        real_gc = client.gc(older_than_sec=3600.0, dry_run=False)
        assert real_gc.dry_run is False
        assert real_gc.pruned_jobs == 1
        assert real_gc.pruned_job_ids == [running_job.job_id]
        assert real_gc.removed_files >= 2
        assert real_gc.freed_bytes > 0
        with pytest.raises(NotFoundError):
            client.get_job(running_job.job_id)
        assert not (srv._logs_dir / f"{running_job.job_id}.log").exists()
        assert not (srv._artifacts_dir / running_job.job_id).exists()
        # Active queued jobs MUST survive GC!
        assert client.get_job(j1.job_id).state == JobState.QUEUED
        assert client.get_job(j3.job_id).state == JobState.QUEUED


def test_wildcard_bind_daemon_json_loopback_url_and_local_node_id(tmp_path: Path) -> None:
    """fs-u6zf: --bind 0.0.0.0 writes routable loopback url + local node_id in daemon.json."""
    from fast_worker.client import (
        _normalize_loopback_daemon_url,
        _try_connect_from_daemon_json,
        read_daemon_info,
    )

    assert _normalize_loopback_daemon_url("http://0.0.0.0:7842") == "http://127.0.0.1:7842"
    assert _normalize_loopback_daemon_url("http://[::]:7842") == "http://[::1]:7842"
    assert _normalize_loopback_daemon_url("http://192.168.1.20:7842") == "http://192.168.1.20:7842"

    token_file = tmp_path / "tok"
    token_file.write_text("fs-u6zf-secret-token\n", encoding="utf-8")
    os.chmod(token_file, 0o600)

    cfg = CoordinatorConfig(
        state_dir=tmp_path / "state",
        bind_host="0.0.0.0",
        port=0,
        token="fs-u6zf-secret-token",
        token_path=token_file,
        write_daemon_json=True,
    )
    with CoordinatorServer(cfg) as srv:
        info = read_daemon_info(cfg.state_dir)
        assert info is not None
        assert info["bind_host"] == "0.0.0.0"
        assert info["url"] == f"http://127.0.0.1:{srv.port}"
        assert "node_id" not in info

        srv.set_local_node_id("m4pro-48g-abc123")
        info2 = read_daemon_info(cfg.state_dir)
        assert info2 is not None
        assert info2["node_id"] == "m4pro-48g-abc123"
        assert info2["url"] == f"http://127.0.0.1:{srv.port}"

        # Defense-in-depth: even if daemon.json holds a legacy 0.0.0.0 URL, client normalizes it!
        legacy_info = dict(info2)
        legacy_info["url"] = f"http://0.0.0.0:{srv.port}"
        (cfg.state_dir / "daemon.json").write_text(json.dumps(legacy_info), encoding="utf-8")
        client, _, reason = _try_connect_from_daemon_json(
            cfg.state_dir,
            token_file=token_file,
            health_timeout_sec=2.0,
        )
        assert reason == "ok" and client is not None
        assert client.health()["ok"] is True


def test_code_fingerprint_healthz_status_and_safe_restart_when_idle_fs_bj2o(
    tmp_path: Path,
) -> None:
    """fs-bj2o: code fingerprint exposed in /healthz, /v1/health, /v1/status; restart --when-idle drains, waits for running job, never kills it, and preserves queued jobs."""
    from fast_worker.models import BurdenState, Profile, compute_code_fingerprint

    # 1. Deterministic fingerprint changes iff *.py contents change.
    fake_pkg = tmp_path / "pkg"
    fake_pkg.mkdir()
    (fake_pkg / "a.py").write_text("x = 1\n", encoding="utf-8")
    fp1 = compute_code_fingerprint(fake_pkg)
    assert fp1 == compute_code_fingerprint(fake_pkg)
    (fake_pkg / "a.py").write_text("x = 2\n", encoding="utf-8")
    fp2 = compute_code_fingerprint(fake_pkg)
    assert fp1 != fp2

    state_dir = tmp_path / "state"
    with _make_server(state_dir) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        expected_fp = srv.code_fingerprint
        assert "+" in expected_fp

        # 2. /healthz and authenticated /v1/health both expose code_fingerprint.
        hz_status, _, hz_body = _raw_http_request(f"{srv.url}/healthz")
        assert hz_status == 200
        assert json.loads(hz_body.decode("utf-8"))["code_fingerprint"] == expected_fp
        assert client.health()["code_fingerprint"] == expected_fp

        # 3. Register node with fingerprint, submit 2 jobs: claim job1 (running), leave job2 queued.
        caps = NodeCapabilities(
            os="darwin",
            arch="arm64",
            chip_family="M4 Pro",
            mem_gb=48.0,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            gpu_cores=20,
            ane_cores=16,
            code_fingerprint=expected_fp,
        )
        client.register_node(
            "m4-pro",
            caps,
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        )
        st = client.status()
        assert st.coordinator_code_fingerprint == expected_fp
        assert st.nodes[0].caps.code_fingerprint == expected_fp

        j1 = client.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "run1.py"], est_sec=60.0))
        j2 = client.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "run2.py"], est_sec=60.0))
        claim1 = client.claim_job("m4-pro", lease_ttl_sec=60.0)
        assert claim1.job is not None and claim1.job.job_id == j1.job_id

        # 4. Restart without --when-idle and without --force MUST refuse (409) and keep j1 running.
        with pytest.raises(ConflictError):
            client.restart(when_idle=False, timeout_sec=5.0, force=False)
        assert client.get_job(j1.job_id).state == JobState.RUNNING

        # 5. Restart with --when-idle and short timeout expires without killing j1 and restores admission.
        with pytest.raises(ConflictError):
            client.restart(when_idle=True, timeout_sec=0.15, force=False)
        assert srv.draining_for_restart is False
        assert srv.restart_requested is False
        assert client.get_job(j1.job_id).state == JobState.RUNNING

        # 6. Restart --when-idle blocks new claims, waits until j1 finishes, then signals restart_event.
        restart_out: dict[str, Any] = {}
        restart_err: list[BaseException] = []

        def _do_restart() -> None:
            try:
                restart_out.update(client.restart(when_idle=True, timeout_sec=5.0, force=False))
            except BaseException as exc:  # pragma: no cover
                restart_err.append(exc)

        t_restart = threading.Thread(target=_do_restart, daemon=True)
        t_restart.start()

        # Wait until coordinator enters draining_for_restart.
        deadline = time.monotonic() + 2.0
        while not srv.draining_for_restart and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv.draining_for_restart is True

        # While draining for restart, claiming job2 MUST be blocked (coordinator_restarting).
        blocked_claim = client.claim_job("m4-pro", lease_ttl_sec=60.0)
        assert blocked_claim.job is None
        assert blocked_claim.reason == "coordinator_restarting"
        assert srv.restart_event.is_set() is False

        # Complete running job1 -> restart unblocks promptly and sets restart_event.
        client.complete_job(
            j1.job_id,
            "m4-pro",
            claim1.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
        )
        t_restart.join(timeout=3.0)
        assert not restart_err
        assert restart_out.get("restarting") is True
        assert restart_out.get("active_jobs") == 0
        assert srv.restart_event.wait(timeout=1.0) is True
        assert srv.restart_requested is True

    # 7. After server restarts against the same state_dir, queued job2 survives intact!
    with _make_server(state_dir) as srv2:
        client2 = HttpCoordinatorClient(srv2.url, srv2.token)
        reloaded_j2 = client2.get_job(j2.job_id)
        assert reloaded_j2.state == JobState.QUEUED
        assert reloaded_j2.spec.cmd == ["python", "run2.py"]


def test_http_owners_and_preempt_routes_fs_yard(tmp_path: Path) -> None:
    """fs-yard: GET/PATCH /v1/owners and POST /v1/jobs/{id}/preempt round-trip over HTTP."""
    from fast_worker.models import BurdenState, Profile

    with _make_server(tmp_path / "yard_http") as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        o1 = client.update_owner("conv-1", {"priority_offset": -4, "weight": 3.0})
        assert o1.owner == "conv-1"
        assert o1.priority_offset == -4
        assert o1.weight == 3.0
        listed = client.list_owners()
        assert len(listed) == 1 and listed[0].owner == "conv-1"

        client.register_node(
            "m4-pro",
            NodeCapabilities(chip_family="M4 Pro", gpu_cores=20, mem_gb=48.0),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        )
        j = client.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "train.py"], owner="conv-1", preemptible=True)
        )
        c = client.claim_job("m4-pro", lease_ttl_sec=60.0)
        assert c.job is not None and c.job.job_id == j.job_id

        pre = client.preempt_job(j.job_id, requeue=True, reason="preempted_by:operator (urgent)")
        assert pre.preempt_requested is True
        assert pre.preempted_by == "preempted_by:operator (urgent)"

        hb = client.heartbeat_job(j.job_id, "m4-pro", c.job.fencing_token)
        assert hb.preempt_requested is True
        assert hb.preempted_by == "preempted_by:operator (urgent)"


def test_status_why_surfaces_pending_restart_when_idle_and_clears_after_timeout_fs_d0qz(
    tmp_path: Path,
) -> None:
    """fs-d0qz: pending restart --when-idle appears in status payload and WHY rankings, then clears on timeout."""
    from fast_worker.models import BurdenState, Profile

    with _make_server(tmp_path / "d0qz_http") as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node(
            "node-m5",
            NodeCapabilities(chip_family="M5", gpu_cores=10, mem_gb=24.0),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
        )
        client.register_node(
            "node-m4",
            NodeCapabilities(chip_family="M4 Pro", gpu_cores=20, mem_gb=48.0),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        )

        # Claim one running job on node-m5, leaving node-m4 idle with a queued job.
        j_run = client.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "long_m5.py"],
                require={"node_id": "node-m5"},
            )
        )
        claimed = client.claim_job("node-m5", lease_ttl_sec=60.0)
        assert claimed.job is not None and claimed.job.job_id == j_run.job_id

        j_queued = client.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "quick_m4.py"],
                require={"node_id": "node-m4"},
            )
        )

        # Baseline before restart: idle node-m4 is advertised as best_node, no restart drain.
        st_before = client.status(include_why=True)
        assert st_before.pending_restart_when_idle is False
        assert st_before.restart_remaining_timeout_sec is None
        assert st_before.restart_waiting_job_ids == []
        assert len(st_before.rankings) == 1
        assert "best_node=node-m4" in st_before.rankings[0]["summary"]
        assert "coordinator_draining_for_restart" not in st_before.rankings[0]["summary"]

        # Trigger restart --when-idle with a short timeout while j_run stays active.
        restart_err: list[BaseException] = []

        def _do_restart() -> None:
            try:
                client.restart(when_idle=True, timeout_sec=0.5, force=False)
            except BaseException as exc:
                restart_err.append(exc)

        t = threading.Thread(target=_do_restart)
        t.start()

        deadline = time.monotonic() + 2.0
        while not srv.draining_for_restart and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv.draining_for_restart is True

        # While pending restart: idle node-m4 refuses claims and status --why explains why.
        c_m4 = client.claim_job("node-m4", lease_ttl_sec=60.0)
        assert c_m4.job is None

        st_during = client.status(include_why=True)
        assert st_during.pending_restart_when_idle is True
        assert st_during.restart_remaining_timeout_sec is not None
        assert 0.0 <= st_during.restart_remaining_timeout_sec <= 0.6
        assert st_during.restart_waiting_job_ids == [j_run.job_id]
        assert len(st_during.rankings) == 1
        r_during = st_during.rankings[0]
        assert r_during.get("coordinator_draining_for_restart") is True
        assert "coordinator_draining_for_restart" in r_during["summary"]
        assert j_run.job_id in r_during["summary"]
        assert "would_admit=node-m4" in r_during["summary"]
        assert "best_node=node-m4" not in r_during["summary"]

        # Wait for restart timeout expiry; running job is preserved and status clears cleanly.
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(restart_err) == 1 and isinstance(restart_err[0], ConflictError)
        assert srv.draining_for_restart is False

        st_after = client.status(include_why=True)
        assert st_after.pending_restart_when_idle is False
        assert st_after.restart_remaining_timeout_sec is None
        assert st_after.restart_waiting_job_ids == []
        assert len(st_after.rankings) == 1
        assert "best_node=node-m4" in st_after.rankings[0]["summary"]
        assert "coordinator_draining_for_restart" not in st_after.rankings[0]["summary"]

        # And idle node-m4 can claim j_queued again immediately after timeout expiry.
        c_m4_after = client.claim_job("node-m4", lease_ttl_sec=60.0)
        assert c_m4_after.job is not None and c_m4_after.job.job_id == j_queued.job_id






