"""Opt-in installed CLI check. Run outside fast-worker so the gateway can submit GPU jobs."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import runpy
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

from test_gateway_live_hw import CHAT, Client, openai_batch


ROOT = Path(__file__).resolve().parents[3]
ACTIVE = {"pending", "queued", "running"}
pytestmark = [
    pytest.mark.gpu_ane,
    pytest.mark.skipif(os.getenv("FAST_GATEWAY_WORKER_LIVE") != "1", reason="explicit live opt-in required"),
]


def _check_request(url, data, method, coordinator, node_id):
    # Fail before sending bytes if the released bridge switches to bundle mode
    # (e.g. daemon.json changes between the preflight and run_chunk).
    if not url.startswith(coordinator + "/") or url.startswith(coordinator + "/v1/bundles"):
        raise RuntimeError("live test refused nonlocal staging")
    if method == "POST" and url == coordinator + "/v1/jobs":
        spec = json.loads(data)
        if spec["sync_mode"] != "none" or spec["require"]["node_id"] != node_id or spec["bundle_id"]:
            raise RuntimeError("live test refused unpinned submission")
        print("verified local submission", spec["label"], flush=True)


def _launch():
    # Match the existing CLI smoke test's runpy launch. An audit hook observes
    # real urllib calls without replacing the coordinator client or executor.
    _, coordinator, node_id, *args = sys.argv

    def audit(event, values):
        if event == "urllib.Request":
            url, data, _headers, method = values
            _check_request(url, data, method, coordinator, node_id)

    sys.addaudithook(audit)
    sys.argv = args
    try:
        runpy.run_path(args[0], run_name="__main__")
    finally:
        assert "mlx" not in sys.modules and "mlx.core" not in sys.modules


def _local_worker():
    from fast_worker.client import connect_or_autostart, read_daemon_info, resolve_state_dir
    from fast_worker.models import compute_code_fingerprint

    state = resolve_state_dir(os.getenv("FAST_GATEWAY_WORKER_STATE_DIR"))
    info = read_daemon_info(state)
    assert info and info.get("node_id") and info.get("instance_id") and info.get("token_path")
    assert isinstance(info["port"], int) and not isinstance(info["port"], bool) and 0 < info["port"] <= 65535
    url = f"http://127.0.0.1:{info['port']}"
    worker = connect_or_autostart(url=url, token_file=info["token_path"], state_dir=state, auto_start=False)
    health = worker.health()
    assert health["authenticated"] and health["instance_id"] == info["instance_id"]
    assert health["pid"] == info["pid"]
    node, = [n for n in worker.list_nodes() if n.node_id == info["node_id"]]
    assert node.status == "online"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print(json.dumps({
        "head": head, "client": compute_code_fingerprint(), "coordinator": health["code_fingerprint"],
        "agent": node.caps.code_fingerprint, "chip": node.caps.chip_family,
        "node_sha256": hashlib.sha256(node.node_id.encode()).hexdigest()[:12],
    }), flush=True)
    return worker, node.node_id, state, info["token_path"]


@contextmanager
def _gateway(directory, worker, node_id, state, token, *, crash=False):
    cli = Path(sys.executable).with_name("full-silicon")
    assert cli.parent == ROOT / ".venv" / "bin" and cli.is_file()
    for package in ("fast_worker", "fast_shared", "fast_gemma4"):
        origin = Path(importlib.util.find_spec(package).origin).resolve()
        assert origin.parent == ROOT / "packages" / package.replace("_", "-") / "src" / package
    log = directory / "gateway.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, __file__, worker.base_url, node_id, str(cli), "serve",
             "--models", "gemma4", "--port", "0", "--batch-storage-dir", str(directory / "batch"),
             "--batch-executor", "fast-worker", "--fast-worker-url", worker.base_url,
             "--fast-worker-state-dir", str(state), "--fast-worker-token-file", str(token)],
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                contents = log.read_text()
                ready = re.search(r"listening on http://127\.0\.0\.1:(\d+)", contents)
                if ready and "batch_executor=fast-worker, quiescence_guard=True" in contents:
                    break
                assert process.poll() is None and time.monotonic() < deadline, contents
                time.sleep(0.1)
            yield Client(int(ready[1]))
        finally:
            if crash:
                # Kill only the CLI. The authenticated coordinator owns the GPU child.
                process.kill()
                assert process.wait(timeout=10) == -signal.SIGKILL, log.read_text()
            elif process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if not crash:
                assert process.returncode == 0, log.read_text()


def _matching(worker, label):
    return [j for j in worker.list_jobs(tag="full-silicon-batch") if j.spec.label == label]


def _running_child(job):
    # RUNNING starts at lease grant. Observe the actual local worker process
    # before cancelling, after it has read its input and begun loading Gemma.
    result = subprocess.run(["pgrep", "-f", Path(job.cmd[5]).stem], text=True, capture_output=True, timeout=5)
    assert result.returncode in (0, 1)
    for pid in map(int, result.stdout.split()):
        ps = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "pgid=,rss=,command="],
                            text=True, capture_output=True, timeout=5)
        if ps.returncode == 0 and job.cmd[5] in ps.stdout:
            pgid, rss, command = ps.stdout.split(maxsplit=2)
            if "fast_shared.worker_bridge" in command and int(rss) > 128 * 1024:
                return int(pgid)
    return None


def _terminal(worker, job_id):
    deadline = time.monotonic() + 90
    while (job := worker.get_job(job_id)).state in ACTIVE:
        assert time.monotonic() < deadline, (job_id, job.state)
        time.sleep(0.2)
    return job


def _submit(c, messages, cancel, *, split=False):
    bodies = [CHAT, CHAT]
    if cancel:
        # A short answer can beat the agent's five-second cancellation poll.
        # Give each row a distinct long prefill, well inside the 32K context.
        bodies = []
        for colors in (" red blue green white pink black brown gray", " yellow black white green blue brown pink red"):
            prompt = colors * 1024 + "\nWrite a 1000-word story about the colors in this list."
            bodies.append({**CHAT, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]})
    elif split:
        # Distinct budgets force a second chunk after the first result commits.
        bodies[1] = {**CHAT, "max_tokens": 32,
                     "messages": [{"role": "user", "content": "Name three primary colors."}]}
    if messages:
        requests = [{"custom_id": f"row-{i}", "params": body} for i, body in enumerate(bodies)]
        bid = c.json("POST", "/v1/messages/batches", {"requests": requests})["id"]
        route, field, terminal = "/v1/messages/batches/{id}", "processing_status", {"ended"}
    else:
        bid, _ = openai_batch(c, "/v1/chat/completions", bodies)
        route, field, terminal = "/v1/batches/{id}", "status", {"completed", "failed", "cancelled"}

    return bid, route, field, terminal


def _observe(c, worker, node_id, directory, batch, *, previous=None):
    bid, route, field, terminal = batch
    label = f"batch:{bid}:gemma4"
    deadline = time.monotonic() + 120
    while not (matches := [j for j in _matching(worker, label) if j.job_id != previous]):
        batch = c.json("GET", route, id=bid)
        assert batch[field] not in terminal and time.monotonic() < deadline, batch
        time.sleep(0.2)
    job, = matches
    assert job.job_id and job.spec.queue == "gpu" and job.spec.require["node_id"] == node_id
    assert job.spec.sync_mode == "none" and job.spec.bundle_id is None and not job.spec.artifacts
    assert job.cmd[:5] == [sys.executable, "-m", "fast_shared.worker_bridge", "--run-batch-chunk", "--input"]
    assert job.cmd[6] == "--output" and len(job.cmd) == 8
    assert all(Path(path).parent == (directory / "batch").resolve() for path in job.cmd[5::2])
    assert f"verified local submission {label}" in (directory / "gateway.log").read_text()
    print(label, job.job_id, "local GPU", flush=True)
    while True:
        job = worker.get_job(job.job_id)
        assert job.state in ACTIVE and time.monotonic() < deadline, (job.job_id, job.state, job.failure_reason)
        if job.state == "running":
            assert job.node_id == node_id
            pgid = _running_child(job)
            if pgid:
                return job.job_id, pgid
        time.sleep(0.15)


def _check_receipt(worker, node_id, observed, cancel):
    job_id, pgid = observed
    # No wait here. A terminal HTTP response must already imply worker teardown.
    job = worker.get_job(job_id)
    receipt = job.receipt
    expected = "cancelled" if cancel else "succeeded"
    assert job.state == expected and job.cancel_requested == cancel, (job.job_id, job.state, job.failure_reason)
    assert job.finished_at and job.lease_expires_at is None and job.attempts == 1
    assert receipt and receipt["job_id"] == job.job_id and receipt["state"] == expected
    assert receipt["node_id"] == job.node_id == node_id and receipt["attempt"] == job.attempts
    assert receipt["fencing_token"] == job.fencing_token > 0 and receipt["legacy_lock_path"]
    assert receipt["exit_code"] == job.exit_code and job.exit_code is not None
    assert (job.exit_code != 0) == cancel
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    assert not any(Path(path).exists() for path in job.cmd[5::2])
    print(json.dumps({k: receipt[k] for k in ("job_id", "state", "attempt", "fencing_token", "exit_code",
                                              "git_head", "duration_sec", "peak_phys_footprint_mib",
                                              "swap_delta_mib")}), flush=True)


def _cancel(c, batch, messages):
    bid, route, field, _ = batch
    ack = c.json("POST", route + "/cancel", id=bid)
    assert ack[field] == ("canceling" if messages else "cancelling")


def _results(c, batch, messages, cancel):
    bid = batch["id"]
    if messages:
        assert batch["processing_status"] == "ended"
        assert batch["request_counts"] == dict(processing=0, succeeded=0 if cancel else 2,
                                              errored=0, canceled=2 if cancel else 0, expired=0)
        data = c.raw("GET", "/v1/messages/batches/{id}/results", id=bid)[1]
    elif cancel:
        assert batch["status"] == "cancelled" and not batch["output_file_id"] and not batch["error_file_id"]
        assert batch["request_counts"] == dict(total=2, completed=0, failed=0)
        return b""
    else:
        assert batch["status"] == "completed" and batch["request_counts"] == dict(total=2, completed=2, failed=0)
        data = c.raw("GET", "/v1/files/{id}/content", id=batch["output_file_id"])[1]
    rows = [json.loads(line) for line in data.splitlines()]
    assert [r["custom_id"] for r in rows] == ["row-0", "row-1"]
    for row in rows:
        if cancel:
            assert row["result"]["type"] == "canceled"
            continue
        if messages:
            assert row["result"]["type"] == "succeeded"
            body = row["result"]["message"]
            text = body["content"][0]["text"].strip()
            assert text and body["usage"]["output_tokens"] > 0
        else:
            assert row["response"]["status_code"] == 200
            body = row["response"]["body"]
            text = body["choices"][0]["message"]["content"].strip()
            assert text and body["usage"]["completion_tokens"] > 0
        print(row["custom_id"], "cold output sha256", hashlib.sha256(text.encode()).hexdigest())
    return data


def _cleanup(worker, label):
    for job in _matching(worker, label):
        if job.state in ACTIVE:
            worker.cancel_job(job.job_id, reason="live_test_cleanup")
            assert _terminal(worker, job.job_id).state == "cancelled"


def _run_batch(c, worker, node_id, directory, *, messages=False, cancel=False):
    batch = _submit(c, messages, cancel)
    bid, route, field, terminal = batch
    label = f"batch:{bid}:gemma4"
    try:
        observed = _observe(c, worker, node_id, directory, batch)
        if cancel:
            _cancel(c, batch, messages)
        result = c.poll(route, bid, field, terminal)
        _check_receipt(worker, node_id, observed, cancel)
        assert [j.job_id for j in _matching(worker, label)] == [observed[0]]
        _results(c, result, messages, cancel)
    finally:
        _cleanup(worker, label)


@pytest.fixture
def local_worker():
    assert platform.system() == "Darwin" and platform.machine() == "arm64", "requires Apple Silicon"
    assert not any(os.getenv(key) for key in (
        "FAST_WORKER_JOB_ID", "FAST_SILICON_GPU_LOCK_HELD", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD_PATH"
    )), "run outside any worker reservation"
    return _local_worker()


def test_installed_gateway_scheduled_chat_and_cancellation(tmp_path, local_worker):
    worker, node_id, state, token = local_worker
    with _gateway(tmp_path, worker, node_id, state, token) as client:
        _run_batch(client, worker, node_id, tmp_path)
        _run_batch(client, worker, node_id, tmp_path, cancel=True)
        _run_batch(client, worker, node_id, tmp_path, messages=True, cancel=True)


def _committed_row(directory, bid):
    # Read before killing the CLI so the first recovery opens the crashed database.
    journal = directory / "batch" / ".batch-journal" / "journal.sqlite3"
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as db:
        first, second = db.execute(
            "SELECT result FROM items WHERE batch_id=? ORDER BY ordinal", (bid,)
        ).fetchall()
    assert first[0] and second[0] is None
    return json.loads(first[0])


@pytest.mark.parametrize("messages", [False, True], ids=["openai", "messages"])
@pytest.mark.parametrize("cancel", [False, True], ids=["success", "cancel"])
def test_installed_gateway_restart(tmp_path, local_worker, messages, cancel):
    worker, node_id, _, _ = local_worker
    label = None
    try:
        with _gateway(tmp_path, *local_worker, crash=True) as c:
            batch = _submit(c, messages, cancel, split=True)
            bid, route, field, terminal = batch
            label = f"batch:{bid}:gemma4"
            first = _observe(c, worker, node_id, tmp_path, batch)
            job_ids = {first[0]}
            if cancel:
                active = first
                _cancel(c, batch, messages)
            else:
                active = _observe(c, worker, node_id, tmp_path, batch, previous=first[0])
                job_ids.add(active[0])
                committed = _committed_row(tmp_path, bid)

        # The CLI died with a real child still running. Exercise both immediate
        # reattachment and collecting a result produced while the CLI was down.
        assert worker.get_job(active[0]).state == "running"
        if messages and not cancel:
            job = _terminal(worker, active[0])
            assert job.state == "succeeded"
            item, = json.loads(Path(job.cmd[7]).read_bytes())["items"]
        with _gateway(tmp_path, *local_worker) as c:
            result = c.poll(route, bid, field, terminal)
            _check_receipt(worker, node_id, active, cancel)
            assert result["id"] == bid
            data = _results(c, result, messages, cancel)
            if not cancel:
                _check_receipt(worker, node_id, first, False)
                row0, row1 = map(json.loads, data.splitlines())
                assert row0 == committed
                if messages:
                    assert row1["result"]["message"]["content"][0]["text"].strip() == item["text"].strip()
            assert {j.job_id for j in _matching(worker, label)} == job_ids

        with _gateway(tmp_path, *local_worker) as c:
            restored = c.json("GET", route, id=bid)
            # Messages results_url can reference a different ephemeral HTTP port.
            if messages:
                for status in (restored, result):
                    assert status.pop("results_url").endswith(route.format(id=bid) + "/results")
            assert restored == result
            assert _results(c, restored, messages, cancel) == data
        assert {j.job_id for j in _matching(worker, label)} == job_ids
    finally:
        if label:
            _cleanup(worker, label)


if __name__ == "__main__":
    _launch()
