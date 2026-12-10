"""Pure-CPU tests for multimodal OpenAI HTTP serving (`fast_shared.server`) and JSONL/Parquet pipelines (`fast_shared.pipeline_llm`)."""

from __future__ import annotations

import base64
import concurrent.futures
import http.client
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_shared.pipeline_llm import (
    DEFAULT_MAX_SOFT_TOKENS,
    ExtractRetryRequest,
    extract_jsonl,
    extract_parquet,
    run_deferred_retries,
)
from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter
from fast_shared.server import (
    ManagedHTTPServer,
    OpenAIChatAdapter,
    UnifiedOpenAIServer,
    make_chat_handler,
    parse_openai_multimodal_messages,
)


def _make_png_bytes(
    width: int = 12,
    height: int = 10,
    color: tuple[int, int, int] = (200, 40, 20),
    *,
    mode: str = "RGB",
) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    if mode == "RGBA":
        img = Image.new("RGBA", (width, height), (*color, 128))
    else:
        img = Image.new(mode, (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 16, height: int = 12, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


def _to_data_uri(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | bytes | None = None,
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=15)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if isinstance(body, bytes):
            payload = body
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        elif body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


class _FakeMultimodalEngine:
    """Pure-CPU mock engine matching `FastGemma4Engine`'s exact text + multimodal batch contracts."""

    model_name = "mock-gemma4-mm"
    default_mode = "gpu"
    ane_available = False

    def __init__(self, *, sleep_sec: float = 0.0, use_bidirectional_vision: bool = False) -> None:
        self.sleep_sec = float(sleep_sec)
        self.model = SimpleNamespace(
            vocab_size=262144,
            window_size=512,
            new_to_old=None,
            old_to_new=None,
            use_bidirectional_vision=bool(use_bidirectional_vision),
            prefill_prefix=lambda ids: {"l_sys": len(ids), "layers": []},
            make_slot_cache=lambda *_a, **_kw: {"doc_cap_full": 512, "layers": []},
            prefill_slots_lazy_lg=lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("Multimodal SSE must not enter text-only rolling backend")
            ),
            forward_decode_step_slot=lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("Multimodal SSE must not enter text-only rolling backend")
            ),
        )
        self.tokenizer = SimpleNamespace(
            stop_token_ids=frozenset({1, 106}),
            bos_token_id=2,
            decode=lambda ids, skip_special_tokens=True: "ok",
        )
        self.text_calls: list[dict[str, Any]] = []
        self.mm_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._fail_once_ids: set[str] = set()

    def resolve_call_kv_i8(self, *, has_schema: bool = False) -> bool:
        _ = has_schema
        return False

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        if self.sleep_sec > 0.0:
            time.sleep(self.sleep_sec)
        with self._lock:
            self.text_calls.append({"prompts": list(prompts), "kwargs": dict(kwargs)})
        items = []
        for p in prompts:
            if isinstance(p, list):
                txt_in = str(p[-1].get("content", ""))
            else:
                txt_in = str(p)
            out_obj = {"kind": "text", "prompt": txt_in}
            out_str = json.dumps(out_obj)
            items.append(
                SimpleNamespace(
                    text=out_str,
                    parsed=out_obj,
                    prompt_tokens=12,
                    completion_tokens=6,
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                )
            )
        return SimpleNamespace(
            items=items,
            stats={
                "docs": len(items),
                "prompt_tokens": 12 * len(items),
                "completion_tokens": 6 * len(items),
                "valid_json_count": len(items),
                "valid_schema_count": len(items),
                "decode_sec": 0.01,
            },
        )

    def generate_multimodal_batch(
        self,
        prompts: list[Any],
        images_list: list[list[Any]],
        *,
        system_prompt: str | None = None,
        json_schema: Any = None,
        per_doc_grammars: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        batch_size: int | None = None,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        max_soft_tokens: int | None = None,
        kv_i8: bool | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
    ) -> Any:
        # Strict signature matching FastGemma4Engine.generate_multimodal_batch (no **kwargs catch-all!)
        _ = (
            system_prompt,
            json_schema,
            per_doc_grammars,
            max_tokens,
            temperature,
            top_p,
            seed,
            batch_size,
            speculative,
            use_chat_template,
            enable_thinking,
            reasoning_effort,
            reasoning_budget,
            whitespace_flexible,
            max_whitespace_run,
            canon_bpe_tier_a,
            kv_i8,
            collect_telemetry,
            collect_valid_lse,
        )
        if self.sleep_sec > 0.0:
            time.sleep(self.sleep_sec)
        with self._lock:
            self.mm_calls.append(
                {
                    "prompts": list(prompts),
                    "images_list": [list(ims) for ims in images_list],
                    "max_soft_tokens": max_soft_tokens,
                    "kv_i8": kv_i8,
                    "json_schema": json_schema,
                    "per_doc_grammars": per_doc_grammars,
                    "max_tokens": max_tokens,
                    "batch_size": batch_size,
                }
            )
        items = []
        for idx, (p, ims) in enumerate(zip(prompts, images_list)):
            assert len(ims) > 0, "Homogeneous multimodal batches must never include empty image entries"
            img_tags: list[str] = []
            for im in ims:
                if hasattr(im, "size") and hasattr(im, "mode"):
                    px = im.getpixel((0, 0))
                    img_tags.append(f"pil:{im.size[0]}x{im.size[1]}:{im.mode}:{px[0]}")
                else:
                    img_tags.append(f"ref:{Path(str(im)).name}")
            if isinstance(p, list):
                last_c = p[-1].get("content", "")
                if isinstance(last_c, list):
                    p_label = "|".join(
                        part.get("text", "") if part.get("type") == "text" else f"<{part.get('type')}>"
                        for part in last_c
                    )
                else:
                    p_label = str(last_c)
            else:
                p_label = str(p)

            should_fail = p_label in self._fail_once_ids
            if should_fail:
                self._fail_once_ids.discard(p_label)
                items.append(
                    SimpleNamespace(
                        text='{"incomplete":',
                        parsed=None,
                        prompt_tokens=20 + 10 * len(ims),
                        completion_tokens=max_tokens,
                        valid_json=False,
                        valid_schema=False,
                        finish_reason="length",
                    )
                )
            else:
                out_obj = {
                    "kind": "multimodal",
                    "prompt": p_label,
                    "images": img_tags,
                    "soft": max_soft_tokens,
                }
                items.append(
                    SimpleNamespace(
                        text=json.dumps(out_obj),
                        parsed=out_obj,
                        prompt_tokens=20 + 10 * len(ims),
                        completion_tokens=8,
                        valid_json=True,
                        valid_schema=True,
                        finish_reason="stop",
                    )
                )
        return SimpleNamespace(
            items=items,
            stats={
                "docs": len(items),
                "multimodal_rolling": len(items) >= 2,
                "prompt_tokens": sum(it.prompt_tokens for it in items),
                "completion_tokens": sum(it.completion_tokens for it in items),
                "valid_json_count": sum(1 for it in items if it.valid_json),
                "valid_schema_count": sum(1 for it in items if it.valid_schema),
                "decode_sec": 0.01,
            },
        )


class _FallbackGenerateOnlyEngine:
    """Engine implementing ONLY `generate(..., images=...)` (no `generate_multimodal_batch`)."""

    model_name = "mock-fallback-mm"
    default_mode = "gpu"
    ane_available = False

    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.batch_calls: list[dict[str, Any]] = []

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        self.batch_calls.append({"prompts": list(prompts), "kwargs": dict(kwargs)})
        items = [
            SimpleNamespace(
                text='{"via":"text_batch"}',
                parsed={"via": "text_batch"},
                prompt_tokens=8,
                completion_tokens=4,
                valid_json=True,
                valid_schema=True,
                finish_reason="stop",
            )
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={"docs": len(items), "decode_sec": 0.01})

    def generate(
        self,
        prompt: Any,
        *,
        images: list[Any] | None = None,
        max_soft_tokens: int | None = None,
        json_schema: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        whitespace_flexible: bool | None = None,
    ) -> Any:
        _ = (json_schema, max_tokens, temperature, top_p, seed, system_prompt, use_chat_template, enable_thinking, whitespace_flexible)
        self.generate_calls.append({"prompt": prompt, "images": list(images or []), "max_soft_tokens": max_soft_tokens})
        out = {"via": "generate_fallback", "n_images": len(images or []), "soft": max_soft_tokens}
        return SimpleNamespace(
            text=json.dumps(out),
            parsed=out,
            prompt_tokens=15,
            completion_tokens=5,
            valid_json=True,
            valid_schema=True,
            finish_reason="stop",
        )


class _TextOnlyEngine:
    """Engine with zero multimodal support (must return HTTP 400 cleanly, never 500)."""

    model_name = "mock-text-only"
    default_mode = "gpu"
    ane_available = False

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        self.calls.append({"prompts": list(prompts), "kwargs": dict(kwargs)})
        items = [
            SimpleNamespace(
                text='{"via":"text_only"}',
                parsed={"via": "text_only"},
                prompt_tokens=6,
                completion_tokens=3,
                valid_json=True,
                valid_schema=True,
                finish_reason="stop",
            )
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={"docs": len(items), "decode_sec": 0.01})


class _TextOnlyCatchAllGenerateEngine:
    """Text-only engine whose `generate(self, prompt, **kwargs)` has catch-all `**kwargs` (must fail closed)."""

    model_name = "mock-text-catchall"
    default_mode = "gpu"
    ane_available = False

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        _ = (prompts, kwargs)
        raise AssertionError("generate_batch must not be called for multimodal requests")

    def generate(self, prompt: Any, **kwargs: Any) -> Any:
        _ = (prompt, kwargs)
        raise AssertionError("generate(..., **kwargs) catch-all must fail closed for multimodal requests")


class _StreamingMultimodalEngine(_FakeMultimodalEngine):
    """Engine implementing strict `generate_chat_stream(messages, *, images=..., tools=...)` (no `**kwargs`)."""

    model_name = "mock-stream-mm"

    def __init__(self) -> None:
        super().__init__()
        self.stream_calls: list[dict[str, Any]] = []

    def generate_chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Any:
        self.stream_calls.append(
            {
                "messages": messages,
                "images": list(images or []),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        yield {"delta": '{"streamed":"mm"}', "finish_reason": None}
        yield {"delta": "", "finish_reason": "stop", "prompt_tokens": 18, "completion_tokens": 5}


# ---------------------------------------------------------------------------
# 1. Zero-Overhead Text-Only & Lazy Import Guards
# ---------------------------------------------------------------------------


def test_import_server_and_pipeline_llm_does_not_load_pil_or_vision_cpu() -> None:
    """Importing `fast_shared.server` and `fast_shared.pipeline_llm` must stay PIL-free for text-only users."""
    code = (
        "import sys; "
        "import fast_shared.server, fast_shared.pipeline_llm; "
        "assert 'PIL' not in sys.modules, 'PIL eagerly imported'; "
        "assert 'fast_shared.gemma4_vision' not in sys.modules, 'gemma4_vision eagerly imported'; "
        "msgs = [{'role': 'user', 'content': 'hello'}]; "
        "out_msgs, imgs = fast_shared.server.parse_openai_multimodal_messages(msgs); "
        "assert out_msgs is msgs and imgs is None; "
        "assert 'PIL' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Part A: OpenAI HTTP Server Multimodal, Coalescing, Mixed Batches & Security
# ---------------------------------------------------------------------------


def test_server_multimodal_data_uri_coalescing_and_mixed_batches_cpu() -> None:
    """Verify base64 data URI parsing, multimodal batch coalescing, and clean mixed text/image partitioning."""
    eng = _FakeMultimodalEngine(sleep_sec=0.04)
    adapter = OpenAIChatAdapter(eng, model_name="gemma4-mm", coalesce_ms=35.0, max_batch_size=16)
    handler = make_chat_handler(adapter)

    png_r = _to_data_uri(_make_png_bytes(10, 8, (210, 10, 10)), "image/png")
    jpg_b = _to_data_uri(_make_jpeg_bytes(14, 12, (10, 20, 230)), "image/jpeg")
    rgba_g = _to_data_uri(_make_png_bytes(8, 8, (20, 180, 40), mode="RGBA"), "image/png")

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as srv:
        # 1. Text-only fast path stays untouched (zero generate_multimodal_batch calls, zero max_soft_tokens kwarg)
        st_txt, _, raw_txt = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "gemma4-mm", "messages": [{"role": "user", "content": "plain text"}]},
        )
        assert st_txt == 200
        assert len(eng.text_calls) == 1 and len(eng.mm_calls) == 0
        assert "max_soft_tokens" not in eng.text_calls[0]["kwargs"]
        assert json.loads(json.loads(raw_txt)["choices"][0]["message"]["content"])["kind"] == "text"

        # 2. Multi-image interleaved data URI (PNG + JPEG + RGBA->RGB) preserves exact part order & default soft=280
        st_mm, _, raw_mm = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-mm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Compare"},
                            {"type": "image_url", "image_url": {"url": png_r}},
                            {"type": "text", "text": "with"},
                            {"type": "image_url", "image_url": jpg_b},
                            {"type": "image_url", "image_url": {"url": rgba_g, "detail": "high"}},
                        ],
                    }
                ],
            },
        )
        assert st_mm == 200
        body_mm = json.loads(raw_mm)
        parsed_mm = json.loads(body_mm["choices"][0]["message"]["content"])
        assert parsed_mm["kind"] == "multimodal"
        assert parsed_mm["prompt"] == "Compare|<image>|with|<image>|<image>"
        assert parsed_mm["soft"] == DEFAULT_MAX_SOFT_TOKENS
        assert len(parsed_mm["images"]) == 3
        assert parsed_mm["images"][0].startswith("pil:10x8:RGB:210")
        assert parsed_mm["images"][1].startswith("pil:14x12:RGB:")
        assert parsed_mm["images"][2].startswith("pil:8x8:RGB:")

        # 3. Concurrent mixed text + image arrivals coalesce multimodal together & keep text-only isolated!
        eng.text_calls.clear()
        eng.mm_calls.clear()
        barrier = threading.Barrier(5)

        def _send_req(idx: int) -> tuple[int, dict[str, Any]]:
            barrier.wait()
            if idx in (1, 3):
                payload = {
                    "model": "gemma4-mm",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": f"text-only-{idx}"}],
                }
            else:
                payload = {
                    "model": "gemma4-mm",
                    "max_tokens": 64,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": png_r}},
                                {"type": "text", "text": f"img-req-{idx}"},
                            ],
                        }
                    ],
                }
            st, _, raw = _http_req(srv.host, srv.port, "POST", "/v1/chat/completions", payload)
            return st, json.loads(raw)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(_send_req, range(5)))

        for idx, (st, resp) in enumerate(results):
            assert st == 200
            content = json.loads(resp["choices"][0]["message"]["content"])
            if idx in (1, 3):
                assert content["kind"] == "text"
                assert content["prompt"] == f"text-only-{idx}"
            else:
                assert content["kind"] == "multimodal"
                assert f"img-req-{idx}" in content["prompt"]
                assert resp["fast_chat"]["multimodal_batch"] is True

        # At least 2 of the 3 multimodal requests must have coalesced into one batched generate_multimodal_batch call!
        assert sum(len(c["prompts"]) for c in eng.mm_calls) == 3
        assert max(len(c["prompts"]) for c in eng.mm_calls) >= 2
        assert sum(len(c["prompts"]) for c in eng.text_calls) == 2

        # 4. Explicit max_soft_tokens override (via top-level and extra_body)
        st_ov, _, raw_ov = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-mm",
                "extra_body": {"max_soft_tokens": 140},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_r}},
                            {"type": "text", "text": "fast"},
                        ],
                    }
                ],
            },
        )
        assert st_ov == 200
        assert json.loads(json.loads(raw_ov)["choices"][0]["message"]["content"])["soft"] == 140


def test_server_multimodal_ssrf_size_bomb_and_local_path_guards_cpu(tmp_path: Path) -> None:
    """Verify fail-closed SSRF rejection, base64/body/pixel caps, and strict opt-in local file confinement."""
    eng = _FakeMultimodalEngine()
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    ok_png = allowed_dir / "ok.png"
    ok_png.write_bytes(_make_png_bytes(10, 10, (90, 90, 90)))
    outside_png = outside_dir / "secret.png"
    outside_png.write_bytes(_make_png_bytes(10, 10, (10, 10, 10)))
    escape_link = allowed_dir / "escape.png"
    escape_link.symlink_to(outside_png)
    bad_txt = allowed_dir / "not_an_image.txt"
    bad_txt.write_text("secret text", encoding="utf-8")

    valid_png_bytes = _make_png_bytes(12, 12, (50, 100, 150))
    valid_uri = _to_data_uri(valid_png_bytes, "image/png")

    # 1. Default server: strict SSRF, MIME, base64, local-file, size, count, pixel caps
    adapter = OpenAIChatAdapter(
        eng,
        model_name="gemma4-sec",
        max_image_bytes=2048,
        max_total_image_bytes=3000,
        max_images_per_request=2,
        max_image_pixels=500,
    )
    handler = make_chat_handler(adapter, max_body_bytes=4096)

    with ManagedHTTPServer(handler, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as srv:
        bad_400_urls = [
            "http://169.254.169.254/latest/meta-data/",
            "https://example.com/cat.png",
            "HTTP://internal.local/img.png",
            "ftp://example.com/a.png",
            "//evil.example/a.png",
            f"file://{ok_png}",
            str(ok_png),
            "../outside/secret.png",
            "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii"),
            "data:text/html;base64," + base64.b64encode(b"<html></html>").decode("ascii"),
            "data:image/png,not-base64",
            "data:image/png;base64,!!!not-valid-b64!!!",
            "data:image/png;base64," + base64.b64encode(b"plain text not png").decode("ascii"),
            "",
        ]
        for url in bad_400_urls:
            st, _, raw = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gemma4-sec",
                    "messages": [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
                    ],
                },
            )
            assert st == 400, f"Expected 400 for url={url!r}, got {st}: {raw}"

        # Missing image_url / bare {"type": "image"} -> 400
        st_bare, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "gemma4-sec", "messages": [{"role": "user", "content": [{"type": "image"}]}]},
        )
        assert st_bare == 400

        # Invalid max_soft_tokens -> 400
        for bad_soft in (0, -10, True, "280"):
            st_bs, _, _ = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gemma4-sec",
                    "max_soft_tokens": bad_soft,
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": valid_uri}}]}],
                },
            )
            assert st_bs == 400

        # Too many images (> max_images_per_request=2) -> 400
        st_cnt, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-sec",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": valid_uri}},
                            {"type": "image_url", "image_url": {"url": valid_uri}},
                            {"type": "image_url", "image_url": {"url": valid_uri}},
                        ],
                    }
                ],
            },
        )
        assert st_cnt == 400

        # Decompression bomb / pixel cap (30x30 = 900 > max_image_pixels=500) -> 413
        bomb_uri = _to_data_uri(_make_png_bytes(30, 30, (1, 2, 3)), "image/png")
        st_px, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-sec",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bomb_uri}}]}],
            },
        )
        assert st_px == 413

        # Base64 per-image byte cap (> 2048 decoded bytes) -> 413 BEFORE decode
        huge_b64 = "A" * 2800  # > ((2048+2)//3)*4 = 2732 chars, still < 4096 body cap
        st_img_cap, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-sec",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{huge_b64}"}}],
                    }
                ],
            },
        )
        assert st_img_cap == 413

        # HTTP max_body_bytes cap (> 4096 bytes) -> 413
        huge_body = json.dumps(
            {
                "model": "gemma4-sec",
                "messages": [{"role": "user", "content": "x" * 5000}],
            }
        ).encode("utf-8")
        st_body, _, _ = _http_req(srv.host, srv.port, "POST", "/v1/chat/completions", huge_body)
        assert st_body == 413

        assert len(eng.mm_calls) == 0 and len(eng.text_calls) == 0

    # 2. allow_local_image_files=False with allowed_image_roots still rejects local files fail-closed
    with pytest.raises(ValueError, match="disabled by default"):
        parse_openai_multimodal_messages(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(ok_png)}}]}],
            allow_local_image_files=False,
            allowed_image_roots=[allowed_dir],
        )

    # 2b. max_total_image_bytes cap: two valid images each < max_image_bytes whose sum > max_total_image_bytes -> 413
    p_mid = _make_png_bytes(16, 16, (10, 20, 30))
    # Ensure p_mid is non-trivial; set per-image cap > len(p_mid) and total cap < 2 * len(p_mid)
    assert len(p_mid) > 40
    mid_uri = _to_data_uri(p_mid, "image/png")
    adapter_tot = OpenAIChatAdapter(
        eng,
        model_name="gemma4-tot",
        max_image_bytes=len(p_mid) + 64,
        max_total_image_bytes=len(p_mid) + 10,
        max_images_per_request=4,
    )
    with ManagedHTTPServer(
        make_chat_handler(adapter_tot), host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        st_tot, _, raw_tot = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-tot",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": mid_uri}},
                            {"type": "image_url", "image_url": {"url": mid_uri}},
                        ],
                    }
                ],
            },
        )
        assert st_tot == 413, f"Expected 413 on max_total_image_bytes, got {st_tot}: {raw_tot}"

    # 2c. RFC 2045 CRLF-wrapped base64 near cap still decodes cleanly
    b64_raw_mid = base64.b64encode(p_mid).decode("ascii")
    b64_wrapped = "\r\n".join(b64_raw_mid[i : i + 64] for i in range(0, len(b64_raw_mid), 64))
    _, wrapped_imgs = parse_openai_multimodal_messages(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_wrapped}"}}]}],
        max_image_bytes=len(p_mid),
    )
    assert wrapped_imgs is not None and len(wrapped_imgs) == 1 and wrapped_imgs[0].size == (16, 16)

    # 2d. allowed_image_roots normalization guards (P1-1: single str must NEVER iterate chars to '/'!)
    for bad_roots in (b"/tmp", [b"/tmp"]):
        with pytest.raises(TypeError):
            OpenAIChatAdapter(eng, allow_local_image_files=True, allowed_image_roots=bad_roots)  # type: ignore[arg-type]
    for empty_roots in ("", "   ", [""]):
        with pytest.raises(ValueError):
            OpenAIChatAdapter(eng, allow_local_image_files=True, allowed_image_roots=empty_roots)
    with pytest.raises(ValueError):
        OpenAIChatAdapter(eng, default_max_soft_tokens="280")  # type: ignore[arg-type]

    # Single string allowed_image_roots=str(allowed_dir) admits ok_png and REJECTS outside_png!
    adapter_single_root = OpenAIChatAdapter(
        eng,
        model_name="gemma4-single-root",
        allow_local_image_files=True,
        allowed_image_roots=str(allowed_dir),
    )
    assert adapter_single_root.allowed_image_roots == (allowed_dir.resolve(),)
    with ManagedHTTPServer(
        make_chat_handler(adapter_single_root), host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        st_in, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-single-root",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(ok_png)}}]}],
            },
        )
        assert st_in == 200
        st_out, _, raw_out = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4-single-root",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(outside_png)}}]}],
            },
        )
        assert st_out == 400, f"Single-str root bypassed confinement! Got {st_out}: {raw_out}"

    # Direct parse_openai_multimodal_messages with single-str root also confines strictly
    _, single_imgs = parse_openai_multimodal_messages(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(ok_png)}}]}],
        allow_local_image_files=True,
        allowed_image_roots=str(allowed_dir),
    )
    assert single_imgs is not None and len(single_imgs) == 1
    with pytest.raises(ValueError, match="outside allowed image roots"):
        parse_openai_multimodal_messages(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(outside_png)}}]}],
            allow_local_image_files=True,
            allowed_image_roots=str(allowed_dir),
        )

    # 3. Opt-in local files with root confinement: valid file works; traversal, symlink, directory, symlink loop, outside & SSRF fail closed with 400 (never 500)!
    loop_a = allowed_dir / "loop_a.png"
    loop_b = allowed_dir / "loop_b.png"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    subdir = allowed_dir / "nested_dir"
    subdir.mkdir()

    adapter_local = OpenAIChatAdapter(
        eng,
        model_name="gemma4-local",
        allow_local_image_files=True,
        allowed_image_roots=[allowed_dir],
    )
    handler_local = make_chat_handler(adapter_local)
    with ManagedHTTPServer(handler_local, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False) as srv:
        for good_url in (str(ok_png), f"file://{ok_png}"):
            st_ok, _, _ = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gemma4-local",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": good_url}}]}],
                },
            )
            assert st_ok == 200

        for blocked in (
            str(outside_png),
            f"{allowed_dir}/../outside/secret.png",
            str(escape_link),
            f"file://evil.example{ok_png}",
            str(bad_txt),
            str(allowed_dir),
            str(subdir),
            str(loop_a),
            str(allowed_dir / "missing.png"),
            "https://example.com/still_blocked.png",
        ):
            st_blk, _, raw_blk = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gemma4-local",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": blocked}}]}],
                },
            )
            assert st_blk == 400, f"Expected 400 for blocked local/remote url={blocked!r}, got {st_blk}: {raw_blk}"


def test_server_multimodal_fallbacks_sse_rolling_and_unified_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify generate(..., images=...) fallback, fail-closed catch-all **kwargs, direct multimodal SSE + tools, Rolling/Unified servers, and ManagedHTTPServer lifecycle."""
    png_uri = _to_data_uri(_make_png_bytes(8, 8, (100, 150, 200)), "image/png")

    # 1. Fallback to engine.generate(..., images=...) when generate_multimodal_batch is absent
    fb_eng = _FallbackGenerateOnlyEngine()
    fb_adapter = OpenAIChatAdapter(fb_eng, model_name="fb-mm")
    with ManagedHTTPServer(
        make_chat_handler(fb_adapter), host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        st, _, raw = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "fb-mm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_uri}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
            },
        )
        assert st == 200
        parsed = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
        assert parsed == {"via": "generate_fallback", "n_images": 1, "soft": DEFAULT_MAX_SOFT_TOKENS}
        assert len(fb_eng.generate_calls) == 1 and len(fb_eng.batch_calls) == 0

    # 2. Text-only engines (including catch-all `generate(prompt, **kwargs)`) return clean 400 (never 500) on multimodal request
    for txt_eng in (_TextOnlyEngine(), _TextOnlyCatchAllGenerateEngine()):
        txt_adapter = OpenAIChatAdapter(txt_eng, model_name="text-only")
        with ManagedHTTPServer(
            make_chat_handler(txt_adapter), host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
        ) as srv:
            st_400, _, raw_400 = _http_req(
                srv.host,
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "text-only",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png_uri}}]}],
                },
            )
            assert st_400 == 400
            assert "does not support multimodal" in raw_400

    # 2b. Engine with explicit `generate_chat_stream(messages, *, images=..., tools=...)` streams directly via OpenAIChatAdapter (P2-1)
    stream_eng = _StreamingMultimodalEngine()
    stream_adapter = OpenAIChatAdapter(stream_eng, model_name="stream-mm")
    sample_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_sku",
                "description": "Look up product SKU",
                "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}},
            },
        }
    ]
    with ManagedHTTPServer(
        make_chat_handler(stream_adapter), host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        st_ds, hdrs_ds, raw_ds = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "stream-mm",
                "stream": True,
                "tools": sample_tools,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_uri}},
                            {"type": "text", "text": "find sku"},
                        ],
                    }
                ],
            },
        )
        assert st_ds == 200, f"Direct multimodal SSE failed: {st_ds}: {raw_ds}"
        assert "text/event-stream" in hdrs_ds.get("content-type", "")
        assert "data: [DONE]" in raw_ds
        assert len(stream_eng.stream_calls) == 1 and len(stream_eng.mm_calls) == 0
        assert len(stream_eng.stream_calls[0]["images"]) == 1
        assert stream_eng.stream_calls[0]["images"][0].size == (8, 8)
        assert stream_eng.stream_calls[0]["tools"] is not None
        assert stream_eng.stream_calls[0]["tools"][0]["function"]["name"] == "lookup_sku"

    # 3. Multimodal SSE streaming on RollingOpenAIChatAdapter safely bypasses text-only stream dispatcher (even when engine has generate_chat_stream)
    mm_eng = _StreamingMultimodalEngine()
    rolling_adapter = RollingOpenAIChatAdapter(mm_eng, model_name="rolling-mm")
    with RollingChatHTTPServer(
        rolling_adapter, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        st_sse, hdrs_sse, raw_sse = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "rolling-mm",
                "stream": True,
                "tools": sample_tools,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_uri}},
                            {"type": "text", "text": "stream me"},
                        ],
                    }
                ],
            },
        )
        assert st_sse == 200
        assert "text/event-stream" in hdrs_sse.get("content-type", "")
        assert "data: [DONE]" in raw_sse
        assert '"kind": "multimodal"' in raw_sse or '\\"kind\\": \\"multimodal\\"' in raw_sse
        assert len(mm_eng.mm_calls) == 1 and len(mm_eng.stream_calls) == 0

    # 4. UnifiedOpenAIServer with raw engine (`dispatch_chat_completion`) for non-stream, SSE, and SSRF guard
    raw_eng = _FakeMultimodalEngine()
    with UnifiedOpenAIServer(
        chat_engines={"raw-mm": raw_eng},
        default_chat_model="raw-mm",
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    ) as srv:
        st_u, _, raw_u = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "raw-mm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_uri}},
                            {"type": "text", "text": "unified"},
                        ],
                    }
                ],
            },
        )
        assert st_u == 200
        assert json.loads(json.loads(raw_u)["choices"][0]["message"]["content"])["kind"] == "multimodal"

        # UnifiedOpenAIServer SSE streaming with raw multimodal engine
        st_u_sse, hdrs_u_sse, raw_u_sse = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "raw-mm",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_uri}},
                            {"type": "text", "text": "unified sse"},
                        ],
                    }
                ],
            },
        )
        assert st_u_sse == 200
        assert "text/event-stream" in hdrs_u_sse.get("content-type", "")
        assert "data: [DONE]" in raw_u_sse

        # UnifiedOpenAIServer rejects remote SSRF image_url fail-closed with 400
        st_ussrf, _, _ = _http_req(
            srv.host,
            srv.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "raw-mm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.com/ssrf.png"}},
                            {"type": "text", "text": "nope"},
                        ],
                    }
                ],
            },
        )
        assert st_ussrf == 400

    # 5. Calling ManagedHTTPServer.close() before start() must never deadlock, and start() after close() raises RuntimeError (P2-2)
    unstarted = ManagedHTTPServer(
        make_chat_handler(OpenAIChatAdapter(raw_eng, model_name="raw-mm")),
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    unstarted.close()
    unstarted.close()  # idempotent
    with pytest.raises(RuntimeError, match="already closed"):
        unstarted.start()

    # If thread.start() raises, _started remains False so close() still exits cleanly without deadlocking
    failed_start = ManagedHTTPServer(
        make_chat_handler(OpenAIChatAdapter(raw_eng, model_name="raw-mm")),
        host="127.0.0.1",
        port=0,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    monkeypatch.setattr(threading.Thread, "start", lambda _self: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        failed_start.start()
    monkeypatch.undo()
    failed_start.close()


# ---------------------------------------------------------------------------
# 3. Part B: JSONL & Parquet Multimodal Pipelines (Paths, Bytes, HF Structs, Mixed, Resume, Retries)
# ---------------------------------------------------------------------------


def test_extract_jsonl_multimodal_mixed_retries_and_text_fastpath_cpu(tmp_path: Path) -> None:
    """Verify `extract_jsonl(--image-key)` routes image rows to `generate_multimodal_batch` while keeping text-only rows untouched."""
    img1 = tmp_path / "page1.png"
    img2 = tmp_path / "page2.jpg"
    img1.write_bytes(_make_png_bytes(10, 10, (11, 22, 33)))
    img2.write_bytes(_make_jpeg_bytes(12, 10, (44, 55, 66)))
    uri3 = _to_data_uri(_make_png_bytes(8, 8, (77, 88, 99)), "image/png")

    # 1. Text-only fast path (image_key=None) never invokes generate_multimodal_batch
    in_txt = tmp_path / "text_only.jsonl"
    out_txt = tmp_path / "text_only_out.jsonl"
    in_txt.write_text('{"id": 1, "text": "doc A"}\n{"id": 2, "text": "doc B"}\n', encoding="utf-8")
    eng_txt = _FakeMultimodalEngine()
    extract_jsonl(
        eng_txt,
        in_txt,
        out_txt,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert len(eng_txt.text_calls) == 1 and len(eng_txt.mm_calls) == 0

    # 2. Mixed JSONL (text-only + relative path + multi-image list + data URI + null text with image)
    in_mix = tmp_path / "mixed.jsonl"
    out_mix = tmp_path / "mixed_out.jsonl"
    rows = [
        {"id": "r0", "text": "only text", "img": None},
        {"id": "r1", "text": "one path", "img": "page1.png"},  # relative to input dir!
        {"id": "r2", "text": "two pages", "img": [str(img1), str(img2)]},
        {"id": "r3", "text": None, "img": uri3},  # null text + data URI!
        {"id": "r4", "text": "another text", "img": ""},
    ]
    in_mix.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    eng = _FakeMultimodalEngine(use_bidirectional_vision=True)
    eng._fail_once_ids.add("one path")  # triggers inline retry on multimodal row r1!
    stats = extract_jsonl(
        eng,
        in_mix,
        out_mix,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        image_key="img",
        max_soft_tokens=280,
        max_retries=1,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert stats["valid_schema_count"] == 5
    assert stats["retries_attempted"] == 1
    assert stats["retries_succeeded"] == 1
    assert stats["use_bidirectional_vision"] is True
    assert len(eng.text_calls) == 1 and len(eng.text_calls[0]["prompts"]) == 2
    assert len(eng.mm_calls) == 2  # initial batch of 3 image rows + 1 retry batch for r1
    assert len(eng.mm_calls[0]["prompts"]) == 3
    assert eng.mm_calls[0]["max_soft_tokens"] == 280
    assert len(eng.mm_calls[1]["prompts"]) == 1  # retry kept its image!

    out_rows = [json.loads(line) for line in out_mix.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["id"] for r in out_rows] == ["r0", "r1", "r2", "r3", "r4"]
    assert out_rows[0]["parsed"]["kind"] == "text"
    assert out_rows[1]["parsed"]["kind"] == "multimodal"
    assert out_rows[1]["parsed"]["images"] == ["ref:page1.png"]
    assert out_rows[2]["parsed"]["images"] == ["ref:page1.png", "ref:page2.jpg"]
    assert out_rows[3]["parsed"]["kind"] == "multimodal"
    assert out_rows[3]["parsed"]["prompt"] == ""
    assert out_rows[3]["parsed"]["images"][0].startswith("pil:8x8:RGB:77")
    assert out_rows[4]["parsed"]["kind"] == "text"

    # 3. Remote SSRF URL in JSONL image_key fails closed
    in_ssrf = tmp_path / "ssrf.jsonl"
    in_ssrf.write_text('{"text": "hi", "img": "https://example.com/a.png"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SSRF"):
        extract_jsonl(
            eng,
            in_ssrf,
            tmp_path / "ssrf_out.jsonl",
            system_prompt="Extract.",
            image_key="img",
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )


def test_extract_parquet_multimodal_bytes_paths_hf_struct_mixed_and_resume_cpu(tmp_path: Path) -> None:
    """Verify `extract_parquet(--image-col)` across paths, raw PNG/JPEG bytes, HF structs, mixed batches, dedup safety, and sharded resume."""
    png_a = _make_png_bytes(10, 8, (15, 25, 35))
    jpg_b = _make_jpeg_bytes(14, 10, (180, 90, 20))
    png_path = tmp_path / "disk_img.png"
    png_path.write_bytes(png_a)

    # 1. Binary PNG/JPEG bytes column with IDENTICAL prompts across distinct images (must NOT dedup away!) + mixed text-only row + empty-text image row
    in_bytes_pq = tmp_path / "bytes_mixed.parquet"
    tbl_bytes = pa.table(
        {
            "id": ["d0", "d1", "d2", "d3"],
            "text": ["Extract invoice", "Extract invoice", "", "plain text only"],
            "image": pa.array([png_a, jpg_b, png_a, None], type=pa.binary()),
        }
    )
    pq.write_table(tbl_bytes, in_bytes_pq)

    eng = _FakeMultimodalEngine()
    out_bytes_pq = tmp_path / "bytes_mixed_out.parquet"
    summary = extract_parquet(
        eng,
        in_bytes_pq,
        out_bytes_pq,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        text_col="text",
        image_col="image",
        skip_empty=True,
        dedup_within_window=True,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert summary.docs_processed == 4
    assert summary.valid_schema == 4
    assert len(eng.text_calls) == 1 and eng.text_calls[0]["prompts"] == ["plain text only"]
    assert len(eng.mm_calls) == 1 and len(eng.mm_calls[0]["prompts"]) == 3
    assert eng.mm_calls[0]["max_soft_tokens"] == DEFAULT_MAX_SOFT_TOKENS

    out_tbl = pq.read_table(out_bytes_pq)
    assert out_tbl["id"].to_pylist() == ["d0", "d1", "d2", "d3"]
    resps = [json.loads(x) for x in out_tbl["response_text"].to_pylist()]
    # d0 and d1 had identical prompt text ("Extract invoice") yet distinct PNG vs JPEG images -> distinct decoded outputs!
    assert resps[0]["images"][0].startswith("pil:10x8:RGB:15")
    assert resps[1]["images"][0].startswith("pil:14x10:RGB:")
    # d2 had empty text "" + non-empty PNG -> NOT skipped despite skip_empty=True!
    assert resps[2]["kind"] == "multimodal" and resps[2]["prompt"] == ""
    assert resps[3]["kind"] == "text" and resps[3]["prompt"] == "plain text only"

    # 2. Image-only Parquet (no text column at all!) with HuggingFace Image struct `{"bytes": ..., "path": ...}`
    in_hf_pq = tmp_path / "hf_struct.parquet"
    hf_struct_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    tbl_hf = pa.table(
        {
            "id": ["h0", "h1"],
            "img": pa.array(
                [{"bytes": png_a, "path": "ignored.png"}, {"bytes": None, "path": str(png_path)}],
                type=hf_struct_type,
            ),
        }
    )
    pq.write_table(tbl_hf, in_hf_pq)
    eng_hf = _FakeMultimodalEngine()
    out_hf_pq = tmp_path / "hf_struct_out.parquet"
    sum_hf = extract_parquet(
        eng_hf,
        in_hf_pq,
        out_hf_pq,
        system_prompt="OCR page.",
        image_col="img",
        max_soft_tokens=140,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert sum_hf.docs_processed == 2
    assert len(eng_hf.mm_calls) == 1 and eng_hf.mm_calls[0]["max_soft_tokens"] == 140
    hf_resps = [json.loads(x) for x in pq.read_table(out_hf_pq)["response_text"].to_pylist()]
    assert hf_resps[0]["images"][0].startswith("pil:10x8:RGB:15")
    assert hf_resps[1]["images"] == ["ref:disk_img.png"]

    # 3. Sharded resume=True on multimodal Parquet: re-runs failed row, skips completed rows, enforces manifest fingerprint!
    in_res_pq = tmp_path / "resume_mm.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["k0", "k1", "k2"],
                "text": ["row_zero", "row_one", "row_two"],
                "image_path": [str(png_path), str(png_path), str(png_path)],
            }
        ),
        in_res_pq,
    )
    out_dir = tmp_path / "resume_shards"
    eng_res = _FakeMultimodalEngine()
    eng_res._fail_once_ids.add("row_one")
    s1 = extract_parquet(
        eng_res,
        in_res_pq,
        out_dir,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        image_col="image_path",
        resume=True,
        shard_rows=10,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert s1.docs_processed == 3 and s1.valid_schema == 2
    assert len(eng_res.mm_calls) == 1 and len(eng_res.mm_calls[0]["prompts"]) == 3

    # Second run resumes: skips k0 & k2, re-extracts ONLY k1, and deduplicates prior shard so total unique rows == 3!
    s2 = extract_parquet(
        eng_res,
        in_res_pq,
        out_dir,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        image_col="image_path",
        resume=True,
        shard_rows=10,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert s2.docs_processed == 1 and s2.valid_schema == 1
    assert len(eng_res.mm_calls) == 2 and eng_res.mm_calls[1]["prompts"] == ["row_one"]

    all_shards = sorted(out_dir.glob("part-*.parquet"))
    merged = pa.concat_tables([pq.read_table(p) for p in all_shards])
    assert sorted(merged["id"].to_pylist()) == ["k0", "k1", "k2"]
    assert all(merged["valid_schema"].to_pylist())

    # Changing max_soft_tokens on resume fails closed via manifest fingerprint check
    with pytest.raises(ValueError, match="manifest mismatch"):
        extract_parquet(
            eng_res,
            in_res_pq,
            out_dir,
            system_prompt="Extract.",
            json_schema={"type": "object"},
            image_col="image_path",
            max_soft_tokens=560,
            resume=True,
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )

    # 4. Fallback engine (generate(..., images=...)) works in extract_parquet too
    fb_eng = _FallbackGenerateOnlyEngine()
    out_fb = tmp_path / "fb_out.parquet"
    s_fb = extract_parquet(
        fb_eng,
        in_res_pq,
        out_fb,
        system_prompt="Extract.",
        image_col="image_path",
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert s_fb.docs_processed == 3
    assert len(fb_eng.generate_calls) == 3 and len(fb_eng.batch_calls) == 0


def test_extract_parquet_multimodal_per_doc_grammars_and_ssrf_cpu(tmp_path: Path) -> None:
    """Verify multi-schema `schema_col` + SSRF rejection on Parquet `image_col`."""
    png_a = _make_png_bytes(8, 8, (1, 2, 3))
    in_pq = tmp_path / "multi_schema.parquet"
    s_a = json.dumps({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})
    s_b = json.dumps({"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]})
    pq.write_table(
        pa.table(
            {
                "id": ["m0", "m1"],
                "text": ["p0", "p1"],
                "schema": [s_a, s_b],
                "img": pa.array([png_a, png_a], type=pa.binary()),
            }
        ),
        in_pq,
    )
    eng = _FakeMultimodalEngine()
    out_pq = tmp_path / "multi_schema_out.parquet"
    summary = extract_parquet(
        eng,
        in_pq,
        out_pq,
        system_prompt="Extract.",
        schema_col="schema",
        image_col="img",
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert summary.docs_processed == 2
    assert len(eng.mm_calls) == 1
    assert eng.mm_calls[0]["per_doc_grammars"] == [s_a, s_b]

    # Remote SSRF URL inside Parquet image_col fails closed
    bad_pq = tmp_path / "ssrf.parquet"
    pq.write_table(pa.table({"text": ["hi"], "img": ["http://127.0.0.1:8080/internal.png"]}), bad_pq)
    with pytest.raises(ValueError, match="SSRF"):
        extract_parquet(
            eng,
            bad_pq,
            tmp_path / "ssrf_out.parquet",
            system_prompt="Extract.",
            image_col="img",
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )


def test_pipeline_multimodal_review_guards_retries_kv_i8_and_base_dir_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify catch-all generate fail-closed (P1-2), retry max_soft_tokens sub-grouping (P2-3), plain data-URI retry + kv_i8='auto' normalization (P2-4), Parquet inline retry (P2-5), and base_dir precedence."""
    png_red = _make_png_bytes(10, 8, (220, 10, 10))
    png_green = _make_png_bytes(10, 8, (10, 220, 10))
    uri_red = _to_data_uri(png_red, "image/png")

    # 1. Catch-all `generate(prompt, **kwargs)` fails closed in both extract_jsonl & extract_parquet (P1-2)
    catchall_eng = _TextOnlyCatchAllGenerateEngine()
    in_j = tmp_path / "catchall.jsonl"
    in_j.write_text(json.dumps({"text": "hi", "img": uri_red}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not support multimodal"):
        extract_jsonl(
            catchall_eng,
            in_j,
            tmp_path / "catchall_out.jsonl",
            system_prompt="Extract.",
            image_key="img",
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )
    in_p = tmp_path / "catchall.parquet"
    pq.write_table(pa.table({"text": ["hi"], "img": pa.array([png_red], type=pa.binary())}), in_p)
    with pytest.raises(ValueError, match="does not support multimodal"):
        extract_parquet(
            catchall_eng,
            in_p,
            tmp_path / "catchall_out.parquet",
            system_prompt="Extract.",
            image_col="img",
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )

    # 2. run_deferred_retries sub-groups distinct max_soft_tokens & accepts plain data: URIs directly (P2-3, P2-4)
    eng = _FakeMultimodalEngine()
    retry_reqs = [
        ExtractRetryRequest(
            row_index=0,
            prompt="doc_a",
            system_prompt="Extract.",
            json_schema={"type": "object"},
            json_schema_dict={"type": "object"},
            attempt=1,
            max_tokens=128,
            finish_reason="length",
            valid_json=False,
            valid_schema=False,
            extractconf_risk=1.0,
            images=(uri_red,),
            max_soft_tokens=140,
        ),
        ExtractRetryRequest(
            row_index=1,
            prompt="doc_b",
            system_prompt="Extract.",
            json_schema={"type": "object"},
            json_schema_dict={"type": "object"},
            attempt=1,
            max_tokens=128,
            finish_reason="length",
            valid_json=False,
            valid_schema=False,
            extractconf_risk=1.0,
            images=(uri_red,),
            max_soft_tokens=560,
        ),
    ]
    retry_res = run_deferred_retries(eng, retry_reqs, retry_max_tokens=256)
    assert len(retry_res) == 2
    assert len(eng.mm_calls) == 2
    assert [c["max_soft_tokens"] for c in eng.mm_calls] == [140, 560]
    p0 = json.loads(retry_res[0]["text"])
    p1 = json.loads(retry_res[1]["text"])
    assert p0["soft"] == 140 and p0["images"][0].startswith("pil:10x8:RGB:220")
    assert p1["soft"] == 560 and p1["images"][0].startswith("pil:10x8:RGB:220")

    # Invalid max_soft_tokens in ExtractRetryRequest fails closed
    bad_retry = [
        ExtractRetryRequest(
            row_index=0,
            prompt="doc_bad",
            system_prompt="Extract.",
            json_schema=None,
            json_schema_dict=None,
            attempt=1,
            max_tokens=128,
            finish_reason="length",
            valid_json=False,
            valid_schema=False,
            extractconf_risk=1.0,
            images=(uri_red,),
            max_soft_tokens=0,
        )
    ]
    with pytest.raises(ValueError, match="max_soft_tokens"):
        run_deferred_retries(eng, bad_retry, retry_max_tokens=256)

    # 3. Deferred retry emitted by extract_jsonl stores plain data-URI string (no internal sentinel tuple!) (P2-4)
    eng_def = _FakeMultimodalEngine()
    eng_def._fail_once_ids.add("hi")
    captured_deferred: list[ExtractRetryRequest] = []
    extract_jsonl(
        eng_def,
        in_j,
        tmp_path / "def_out.jsonl",
        system_prompt="Extract.",
        json_schema={"type": "object"},
        image_key="img",
        defer_retries=True,
        deferred_retries=captured_deferred,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert len(captured_deferred) == 1
    assert captured_deferred[0].images == (uri_red,)
    assert all(isinstance(x, str) and x.startswith("data:image/png;base64,") for x in captured_deferred[0].images)

    # 4. kv_i8="auto" normalizes to None (not "auto" / truthy True) & Parquet max_retries=1 inline retry keeps image (P2-4, P2-5)
    eng_pq = _FakeMultimodalEngine()
    eng_pq._fail_once_ids.add("row_retry")
    in_retry_pq = tmp_path / "retry_inline.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["a0", "a1"],
                "text": ["row_ok", "row_retry"],
                "img": pa.array([png_red, png_green], type=pa.binary()),
            }
        ),
        in_retry_pq,
    )
    out_retry_pq = tmp_path / "retry_inline_out.parquet"
    summary_retry = extract_parquet(
        eng_pq,
        in_retry_pq,
        out_retry_pq,
        system_prompt="Extract.",
        json_schema={"type": "object"},
        image_col="img",
        max_retries=1,
        kv_i8="auto",
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert summary_retry.docs_processed == 2
    assert summary_retry.valid_schema == 2
    assert summary_retry.retries_attempted == 1
    assert summary_retry.retries_succeeded == 1
    assert len(eng_pq.mm_calls) == 2
    assert eng_pq.mm_calls[0]["kv_i8"] is None
    assert eng_pq.mm_calls[1]["kv_i8"] is None
    retried_resps = [json.loads(x) for x in pq.read_table(out_retry_pq)["response_text"].to_pylist()]
    assert retried_resps[1]["kind"] == "multimodal"
    assert retried_resps[1]["images"][0].startswith("pil:10x8:RGB:10")

    # 5. Relative image path in JSONL resolves against input file's base_dir BEFORE CWD shadowing (Nit)
    cwd_dir = tmp_path / "cwd_dir"
    data_dir = tmp_path / "data_dir"
    cwd_dir.mkdir()
    data_dir.mkdir()
    (cwd_dir / "same.png").write_bytes(png_red)
    (data_dir / "same.png").write_bytes(png_green)
    in_rel = data_dir / "rel.jsonl"
    in_rel.write_text(json.dumps({"text": "check", "img": "same.png"}) + "\n", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)
    eng_rel = _FakeMultimodalEngine()
    extract_jsonl(
        eng_rel,
        in_rel,
        tmp_path / "rel_out.jsonl",
        system_prompt="Extract.",
        image_key="img",
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert len(eng_rel.mm_calls) == 1
    resolved_img = Path(eng_rel.mm_calls[0]["images_list"][0][0])
    assert resolved_img.resolve() == (data_dir / "same.png").resolve()
