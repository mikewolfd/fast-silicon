"""Exercise the installed full-silicon CLI with staged Gemma 4 and BGE Small weights."""
from __future__ import annotations

import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time

import pytest

pytestmark = [
    pytest.mark.gpu_ane,
    pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64",
                       reason="requires Apple Silicon"),
]

# Canonical method/path pairs. Each entry is credited by an actual HTTP response.
ROUTES = {
    "HEAD": "/ /api/blobs/{id}",
    "OPTIONS": "/api/chat",
    "GET": ("/ /health /api/version /api/tags /api/ps /v1/models /v1/models/{id} "
            "/v1/lifecycle /v1/responses/{id} /v1/files /v1/files/{id} /v1/files/{id}/content "
            "/v1/batches /v1/batches/{id} /v1/messages/batches /v1/messages/batches/{id} "
            "/v1/messages/batches/{id}/results"),
    "POST": ("/api/show /api/chat /api/generate /api/embed /api/embeddings /api/blobs/{id} "
             "/api/pull /api/push /api/create /api/copy /v1/chat/completions /v1/completions "
             "/v1/embeddings /v1/responses /v1/messages /v1/messages/count_tokens /v1/files "
             "/v1/batches /v1/batches/{id}/cancel /v1/messages/batches "
             "/v1/messages/batches/{id}/cancel /v1/lifecycle/evict"),
    "DELETE": "/api/delete /v1/files/{id} /v1/messages/batches/{id} /v1/responses/{id} /v1/sessions/{id}",
}
MESSAGES = [{"role": "user", "content": "Say hello."}]
CHAT = {"model": "gemma4", "messages": MESSAGES, "max_tokens": 16, "temperature": 0}
TEXT = {"model": "gemma4", "prompt": "Two plus two is", "max_tokens": 12, "temperature": 0}
EMBED = {"model": "bge-small", "input": ["Metal GPU", "Neural Engine"]}
RESPONSE = {"model": "gemma4", "input": "Say hello.", "max_output_tokens": 16}


class Client:
    def __init__(self, port):
        self.port = port
        self.seen = set()

    def raw(self, method, route, body=None, *, id="", status=200, headers=None):
        path = route.format(id=id)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            conn.request(method, path, None if body is None else json.dumps(body),
                         headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                                  **(headers or {})})
            response = conn.getresponse()
            data = response.read()
            assert response.status == status, (method, path, response.status, data[:2048])
            self.seen.add((method, route))
            return response.headers, data
        finally:
            conn.close()

    def json(self, *args, **kwargs):
        return json.loads(self.raw(*args, **kwargs)[1])

    def rows(self, *args, **kwargs):
        return [json.loads(line) for line in self.raw(*args, **kwargs)[1].splitlines()]

    def poll(self, route, batch_id, field, terminal):
        deadline = time.monotonic() + 120
        while True:
            batch = self.json("GET", route, id=batch_id)
            if batch[field] in terminal:
                return batch
            assert time.monotonic() < deadline, batch
            time.sleep(0.1)


@pytest.fixture
def gateway(tmp_path):
    cli = Path(sys.executable).with_name("full-silicon")
    # Run the installed entry point in its own interpreter. Check sys.modules in
    # that same process after shutdown, including imports made while serving.
    launcher = (
        "import runpy, sys\n"
        "sys.argv = sys.argv[1:]\n"
        "try: runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "finally: assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    log = tmp_path / "gateway.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-c", launcher, str(cli), "serve", "--models", "gemma4,bge-small",
             "--port", "0", "--batch-executor", "local", "--batch-storage-dir", str(tmp_path / "batch"),
             "--idle-unload-sec", "0"],
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                contents = log.read_text()
                ready = re.search(r"listening on http://127\.0\.0\.1:(\d+)", contents)
                if ready:
                    break
                assert process.poll() is None and time.monotonic() < deadline, contents
                time.sleep(0.1)
            yield Client(int(ready[1]))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            assert process.returncode == 0, log.read_text()


def check_vectors(vectors):
    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 384 and all(map(math.isfinite, vector)) and any(vector)
    assert vectors[0] != vectors[1]


def check_discovery(c):
    assert c.raw("GET", "/")[1] == b"Ollama is running"
    assert c.raw("HEAD", "/")[1] == b""
    assert c.json("GET", "/health")["status"] == "ok"
    assert c.json("GET", "/api/version")["version"]
    assert {m["name"] for m in c.json("GET", "/api/tags")["models"]} == {"gemma4:latest", "bge-small:latest"}
    assert {m["id"] for m in c.json("GET", "/v1/models")["data"]} == {"gemma4", "bge-small"}
    assert c.json("GET", "/v1/models/{id}", id="gemma4")["id"] == "gemma4"
    assert "completion" in c.json("POST", "/api/show", {"model": "gemma4"})["capabilities"]
    assert c.json("GET", "/api/ps")["models"] == []
    headers, _ = c.raw("OPTIONS", "/api/chat", status=204, headers={"Origin": "http://localhost:3000"})
    assert headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    for route in ("/api/pull", "/api/push", "/api/create", "/api/copy", "/api/blobs/{id}"):
        assert c.json("POST", route, {"model": "gemma4"}, id="unused", status=501)["error"]
    assert c.raw("HEAD", "/api/blobs/{id}", id="unused", status=501)[1] == b""
    assert c.json("DELETE", "/api/delete", {"model": "gemma4"}, status=501)["error"]


def check_inference(c):
    check_vectors(c.json("POST", "/api/embed", EMBED)["embeddings"])
    assert len(c.json("POST", "/api/embeddings", {"model": "bge-small", "prompt": "Metal GPU"})["embedding"]) == 384
    check_vectors([row["embedding"] for row in c.json("POST", "/v1/embeddings", EMBED)["data"]])
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
    message = c.json("POST", "/api/chat", {"model": "gemma4", "stream": False, "format": schema,
                     "messages": [{"role": "user", "content": "What is 2 + 2? Return JSON with integer field answer."}],
                     "options": {"num_predict": 32, "temperature": 0}})
    assert json.loads(message["message"]["content"])["answer"] == 4
    frames = c.rows("POST", "/api/generate", {"model": "gemma4", "prompt": "Say hello.", "stream": True,
                                             "options": {"num_predict": 16}})
    assert frames[-1]["done"] and "".join(frame["response"] for frame in frames).strip()
    assert c.json("POST", "/v1/chat/completions", CHAT)["choices"][0]["message"]["content"].strip()
    assert c.json("POST", "/v1/completions", TEXT)["choices"][0]["text"].strip()
    headers, stream = c.raw("POST", "/v1/chat/completions", {**CHAT, "stream": True})
    assert "text/event-stream" in headers["Content-Type"]
    chunks = [line[6:] for line in stream.splitlines() if line.startswith(b"data: ")]
    assert chunks[-1] == b"[DONE]"
    assert any(json.loads(chunk)["choices"][0]["delta"].get("content") for chunk in chunks[:-1])
    stored = c.json("POST", "/v1/responses", RESPONSE)
    assert stored["output_text"].strip()
    assert c.json("GET", "/v1/responses/{id}", id=stored["id"])["output_text"] == stored["output_text"]
    follow = c.json("POST", "/v1/responses", {**RESPONSE, "previous_response_id": stored["id"]})
    assert follow["previous_response_id"] == stored["id"] and follow["output_text"].strip()
    for response in (stored, follow):
        assert c.json("DELETE", "/v1/responses/{id}", id=response["id"])["deleted"]
        c.json("GET", "/v1/responses/{id}", id=response["id"], status=404)
    _, stream = c.raw("POST", "/v1/responses", {**RESPONSE, "stream": True})
    events = [line for line in stream.splitlines() if line.startswith(b"event: ")]
    assert b"event: response.output_text.delta" in events
    assert events[-1] in (b"event: response.completed", b"event: response.incomplete")
    assert c.json("POST", "/v1/messages/count_tokens", CHAT)["input_tokens"] > 0
    result = c.json("POST", "/v1/messages", CHAT)
    assert result["content"][0]["text"].strip() and result["usage"]["output_tokens"] > 0
    _, stream = c.raw("POST", "/v1/messages", {**CHAT, "stream": True})
    events = [line for line in stream.splitlines() if line.startswith(b"event: ")]
    assert b"event: content_block_delta" in events and events[-1] == b"event: message_stop"
    result = c.json("DELETE", "/v1/sessions/{id}", id="gateway-smoke")
    assert result["status"] == "ok" and result["session_id"] == "gateway-smoke"


def openai_batch(c, endpoint, bodies):
    lines = [dict(custom_id=f"row-{i}", method="POST", url=endpoint, body=body) for i, body in enumerate(bodies)]
    content = "".join(json.dumps(line) + "\n" for line in lines)
    file = c.json("POST", "/v1/files", {"purpose": "batch", "filename": "input.jsonl", "content": content})
    fid = file["id"]
    assert fid in {row["id"] for row in c.json("GET", "/v1/files")["data"]}
    assert c.json("GET", "/v1/files/{id}", id=fid)["bytes"] == len(content.encode())
    assert c.raw("GET", "/v1/files/{id}/content", id=fid)[1] == content.encode()
    batch = c.json("POST", "/v1/batches", {"endpoint": endpoint, "input_file_id": fid, "completion_window": "24h"})
    return batch["id"], fid


def check_batches(c):
    for endpoint, body in (("/v1/chat/completions", CHAT), ("/v1/completions", TEXT),
                           ("/v1/embeddings", EMBED), ("/v1/responses", RESPONSE)):
        bid, fid = openai_batch(c, endpoint, [body, body])
        batch = c.poll("/v1/batches/{id}", bid, "status", {"completed", "failed", "cancelled"})
        assert batch["request_counts"] == {"total": 2, "completed": 2, "failed": 0}, batch
        assert bid in {row["id"] for row in c.json("GET", "/v1/batches")["data"]}
        rows = c.rows("GET", "/v1/files/{id}/content", id=batch["output_file_id"])
        assert [row["custom_id"] for row in rows] == ["row-0", "row-1"]
        for row in rows:
            assert row["response"]["status_code"] == 200
            result = row["response"]["body"]
            if endpoint == "/v1/embeddings":
                check_vectors([entry["embedding"] for entry in result["data"]])
            elif endpoint == "/v1/responses":
                assert result["output_text"].strip()
            elif endpoint == "/v1/completions":
                assert result["choices"][0]["text"].strip()
            else:
                assert result["choices"][0]["message"]["content"].strip()
        assert c.json("DELETE", "/v1/files/{id}", id=fid)["deleted"]

    # Distinct token budgets force separate chunks, leaving work queued when cancel arrives.
    requests = [{"custom_id": f"row-{i}", "params": {**CHAT, "max_tokens": 16+i}} for i in range(8)]
    for cancel in (False, True):
        items = requests if cancel else requests[:2]
        batch = c.json("POST", "/v1/messages/batches", {"requests": items})
        bid = batch["id"]
        if cancel:
            assert c.json("POST", "/v1/messages/batches/{id}/cancel", id=bid)["processing_status"] == "canceling"
        batch = c.poll("/v1/messages/batches/{id}", bid, "processing_status", {"ended"})
        assert bid in {row["id"] for row in c.json("GET", "/v1/messages/batches")["data"]}
        rows = c.rows("GET", "/v1/messages/batches/{id}/results", id=bid)
        assert [row["custom_id"] for row in rows] == [item["custom_id"] for item in items]
        outcomes = [row["result"]["type"] for row in rows]
        assert set(outcomes) <= {"succeeded", "canceled"}
        assert outcomes.count("canceled") == batch["request_counts"]["canceled"]
        assert ("canceled" in outcomes) == cancel
        for row in rows:
            if row["result"]["type"] == "succeeded":
                assert row["result"]["message"]["content"][0]["text"].strip()
        assert c.json("DELETE", "/v1/messages/batches/{id}", id=bid)["id"] == bid

    bid, _ = openai_batch(c, "/v1/chat/completions", [item["params"] for item in requests])
    assert c.json("POST", "/v1/batches/{id}/cancel", id=bid)["status"] == "cancelling"
    batch = c.poll("/v1/batches/{id}", bid, "status", {"cancelled", "failed", "completed"})
    assert batch["status"] == "cancelled" and batch["request_counts"]["completed"] < len(requests)


def test_every_gateway_route_with_staged_models(gateway):
    c = gateway
    check_discovery(c)
    check_inference(c)
    check_batches(c)
    assert len(c.json("GET", "/api/ps")["models"]) == 2
    from fast_worker.eviction import IdleEvictHttpHook

    # Use the worker's eviction client as well as checking each public route directly.
    status = c.json("GET", "/v1/lifecycle")["models"]
    assert {v["state"] for v in status.values()} == {"READY"}
    evicted = c.json("POST", "/v1/lifecycle/evict", {"model": "bge-small"})
    assert evicted["evicted"] == {"bge-small": True}
    hook = IdleEvictHttpHook(http_timeout_sec=10)
    result = hook.evict(f"http://127.0.0.1:{c.port}", timeout_sec=15)
    assert result.ok and result.state == "UNLOADED"
    assert not c.json("GET", "/api/ps")["models"]
    assert all(v["state"] == "UNLOADED" and v["worker_pid"] is None
               for v in c.json("GET", "/v1/lifecycle")["models"].values())
    expected = {(method, route) for method, routes in ROUTES.items() for route in routes.split()}
    assert c.seen == expected
