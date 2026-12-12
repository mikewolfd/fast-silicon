"""Exercise the installed full-silicon CLI with staged Gemma 4, Qwen3.5 and BGE Small weights."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
from statistics import median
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
            "/v1/cache /v1/lifecycle /v1/responses/{id} /v1/files /v1/files/{id} /v1/files/{id}/content "
            "/v1/batches /v1/batches/{id} /v1/messages/batches /v1/messages/batches/{id} "
            "/v1/messages/batches/{id}/results"),
    "POST": ("/api/show /api/chat /api/generate /api/embed /api/embeddings /api/blobs/{id} "
             "/api/pull /api/push /api/create /api/copy /v1/chat/completions /v1/completions "
             "/v1/embeddings /v1/responses /v1/messages /v1/messages/count_tokens /v1/files "
             "/v1/batches /v1/batches/{id}/cancel /v1/messages/batches "
             "/v1/messages/batches/{id}/cancel /v1/lifecycle/evict /v1/cache/evict"),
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


@contextmanager
def running_gateway(tmp_path, models, *options):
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
            [sys.executable, "-c", launcher, str(cli), "serve", "--models", models,
             "--port", "0", "--batch-executor", "local", "--batch-storage-dir", str(tmp_path / "batch"),
             "--idle-unload-sec", "0", *options,
             # The suite already holds the fast-worker GPU reservation.
             "--no-fast-worker-guard"],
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


@pytest.fixture
def gateway(tmp_path):
    with running_gateway(tmp_path, "gemma4,bge-small") as client:
        yield client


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
    cache = c.json("GET", "/v1/cache")["models"]
    assert set(cache) == {"gemma4"} and cache["gemma4"]["state"] == "UNLOADED"
    for body, status in [({}, 400), ({"model": "gemma4", "clear_disk": 1}, 400),
                         ({"model": "missing"}, 404), ({"model": "gemma4"}, 409)]:
        c.raw("POST", "/v1/cache/evict", body, status=status)
    assert not c.json("GET", "/api/ps")["models"]
    check_inference(c)
    check_batches(c)
    result = c.json("POST", "/v1/cache/evict", {"model": "gemma4:latest"})
    assert result["model"] == "gemma4" and result["clear_disk"] is False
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


def timed_chat(client, content):
    """Measure the first content arriving over HTTP, ignoring role and usage frames."""
    conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=120)
    body = json.dumps({**CHAT, "messages": [{"role": "user", "content": content}],
                       "stream": True, "stream_options": {"include_usage": True}})
    output, first, usage = [], None, None
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200, response.read()
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            frame = json.loads(line[6:])
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame["choices"]:
                text = choice["delta"].get("content")
                if text:
                    if first is None:
                        first = time.perf_counter() - start
                    output.append(text)
    finally:
        conn.close()
    assert first and usage, (first, usage, output)
    return "".join(output), usage["prompt_tokens_details"]["cached_tokens"], first


def test_coding_cache_reuse_and_recovery(tmp_path):
    options = ("--prefix-disk-dir", str(tmp_path / "prefix"), "--prefix-disk-budget-mb", "1024")
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    model = {"model": "gemma4"}
    with running_gateway(tmp_path, "gemma4", *options) as c:
        timed_chat(c, "Say hello.")
        cold, warm = [], []
        for _ in range(3):
            c.json("POST", "/v1/cache/evict", {**model, "clear_disk": True})
            answer, cached, elapsed = timed_chat(c, prompt)
            assert answer.strip() == "42" and cached == 0
            cold.append(elapsed)
            # The default policy admits a prefix after its second sighting.
            for _ in range(2):
                repeated, reused, elapsed = timed_chat(c, prompt)
                assert repeated == answer
            assert reused >= 2048
            warm.append(elapsed)
            stats = c.json("GET", "/v1/cache")["models"]["gemma4"]
            assert 0 < stats["bytes_held"] <= stats["byte_budget"] and 0 < stats["hit_rate"] <= 1
        assert median(warm) < median(cold), (cold, warm)
        assert c.json("POST", "/v1/lifecycle/evict", model)["evicted"]["gemma4"]
        def verify_restore(client):
            text, reused, _ = timed_chat(client, prompt)
            stats = client.json("GET", "/v1/cache")["models"]["gemma4"]
            assert text == answer and reused >= 2048 and stats["disk_hits"] > 0
            assert 0 < stats["disk_bytes_held"] <= stats["disk_byte_budget"]

        verify_restore(c)
    with running_gateway(tmp_path, "gemma4", *options) as c:
        verify_restore(c)
        c.json("POST", "/v1/cache/evict", {**model, "clear_disk": True})
        assert timed_chat(c, prompt)[1] == 0


def test_code_completions_across_keystrokes(tmp_path):
    prefix = "# This file contains math helpers.\n" * 80 + "def combine(a, b):\n    return ("

    def check_insertion(before, text, after, op):
        # Parse the actual edit without executing model-generated code.
        tree = ast.parse(before + text + after)
        expected = ast.parse(f"def combine(a, b):\n    return a {op} b\n" + after[1:])
        assert ast.dump(tree) == ast.dump(expected), text

    with running_gateway(tmp_path, "qwen3") as c:
        addition = ")\n\nassert combine(2, 3) == 5\n"
        product = ")\n\nassert combine(2, 3) == 6\n"
        req = {"model": "qwen3", "prompt": prefix, "suffix": addition, "temperature": 0, "max_tokens": 10}
        first = c.json("POST", "/v1/completions", req)
        check_insertion(prefix, first["choices"][0]["text"], addition, "+")
        assert first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        typed = prefix + " "
        _, stream = c.raw("POST", "/v1/completions",
                          {**req, "prompt": typed, "stream": True, "stream_options": {"include_usage": True}})
        frames = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith(b"data: {")]
        check_insertion(typed, "".join(ch["text"] for frame in frames for ch in frame["choices"]), addition, "+")
        assert frames[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] >= 512

        # Change only the code after the cursor. The result must now multiply.
        ollama = {"model": "qwen3", "prompt": typed, "suffix": product,
                  "options": {"temperature": 0, "num_predict": 10}}
        result = c.json("POST", "/api/generate", {**ollama, "stream": False})
        check_insertion(typed, result["response"], product, "*")
        assert result["prompt_eval_cached_count"] >= 512
        rows = c.rows("POST", "/api/generate", {**ollama, "stream": True, "prompt": prefix})
        check_insertion(prefix, "".join(row["response"] for row in rows), product, "*")
        assert rows[-1]["done"] and rows[-1]["prompt_eval_cached_count"] >= 512
