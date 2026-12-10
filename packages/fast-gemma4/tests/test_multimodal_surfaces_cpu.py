"""Pure-CPU tests for `fast-gemma4` 4/4 multimodal surface wiring (`generate`, `extract`, `parquet`, `serve`)."""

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

import mlx.core as mx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_gemma4 import cli as gemma4_cli
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.pipeline import extract_jsonl, extract_parquet
from fast_gemma4.server import FastGemma4OpenAIAdapter, FastGemma4Server
from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter


def _make_png_bytes(width: int = 12, height: int = 10, color: tuple[int, int, int] = (200, 60, 30)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _to_data_uri(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _http_post_json(host: str, port: int, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=15)
    try:
        payload = json.dumps(body).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=payload,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(raw) if raw else {})
    finally:
        conn.close()


def test_gemma4_multimodal_imports_stay_lazy_pil_free_cpu() -> None:
    """Importing `fast_gemma4.{server,pipeline,cli}` must never eagerly import `PIL` or `fast_shared.gemma4_vision`."""
    code = (
        "import sys; "
        "import fast_gemma4.server, fast_gemma4.pipeline, fast_gemma4.cli; "
        "assert 'PIL' not in sys.modules; "
        "assert 'fast_shared.gemma4_vision' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def test_gemma4_cli_all_four_surfaces_multimodal_flags_and_dispatch_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI parser defaults (`--max-soft-tokens=280`), validation, and command forwarding across all 4 surfaces."""
    parser = gemma4_cli.build_parser()

    # 1. Defaults across generate / extract / parquet / serve
    a_gen = parser.parse_args(["generate", "hello"])
    assert a_gen.image is None and a_gen.max_soft_tokens == 280

    a_ext = parser.parse_args(["extract", "in.jsonl", "out.jsonl"])
    assert a_ext.image_key is None and a_ext.max_soft_tokens == 280

    a_pq = parser.parse_args(["parquet", "in.parquet", "out.parquet"])
    assert a_pq.image_col is None and a_pq.max_soft_tokens == 280

    a_srv = parser.parse_args(["serve"])
    assert a_srv.max_soft_tokens == 280
    assert a_srv.allow_local_image_files is False
    assert a_srv.allowed_image_root is None
    assert a_srv.max_body_bytes is None

    # Invalid <=0 --max-soft-tokens fails closed at CLI parse time
    for bad_cmd in (
        ["generate", "--max-soft-tokens", "0", "hi"],
        ["extract", "--max-soft-tokens", "-5", "in.jsonl", "out.jsonl"],
        ["parquet", "--max-soft-tokens", "0", "in.parquet", "out.parquet"],
        ["serve", "--max-soft-tokens", "0"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_cmd)

    # 2. _cmd_generate text-only vs multimodal
    gen_calls: list[dict[str, Any]] = []

    class _SpyEngine:
        model_name = "google/gemma-4-E2B-it"
        ane_available = False
        default_mode = "gpu"

        def __init__(self) -> None:
            self.model = SimpleNamespace(
                vocab_size=256,
                window_size=512,
                lm_head_mode="q4",
                new_to_old=np.arange(256, dtype=np.int32),
                old_to_new=np.arange(256, dtype=np.int32),
                prefill_prefix=lambda ids: {"l_sys": len(ids), "layers": []},
                make_slot_cache=lambda *_a, **_kw: {"doc_cap_full": 512, "layers": []},
                prefill_slots_lazy_lg=lambda *_a, **_kw: None,
                forward_decode_step_slot=lambda *_a, **_kw: None,
            )
            self.tokenizer = SimpleNamespace(
                stop_token_ids=(1, 106, 50),
                bos_token_id=2,
                decode=lambda ids, skip_special_tokens=True: "ok",
            )

        def resolve_call_kv_i8(self, *, has_schema: bool = False) -> bool:
            _ = has_schema
            return False

        def generate(self, prompt: Any, **kwargs: Any) -> Any:
            gen_calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
            return SimpleNamespace(
                text='{"ok":true}',
                parsed={"ok": True},
                prompt_tokens=10,
                completion_tokens=4,
                valid_json=True,
                valid_schema=True,
                finish_reason="stop",
            )

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
            _ = kwargs
            return SimpleNamespace(items=[], stats={})

        def close(self) -> None:
            return

    monkeypatch.setattr(gemma4_cli, "_make_engine", lambda _args: _SpyEngine())

    assert gemma4_cli._cmd_generate(parser.parse_args(["generate", "plain text"])) == 0
    assert gen_calls[-1]["kwargs"]["images"] is None
    assert gen_calls[-1]["kwargs"]["max_soft_tokens"] is None

    assert (
        gemma4_cli._cmd_generate(
            parser.parse_args(["generate", "--image", str(tmp_path / "a.png"), "describe"])
        )
        == 0
    )
    assert gen_calls[-1]["kwargs"]["images"] == [str(tmp_path / "a.png")]
    assert gen_calls[-1]["kwargs"]["max_soft_tokens"] == 280

    # 3. _cmd_extract forwards --image-key & --max-soft-tokens
    seen_ext: list[dict[str, Any]] = []

    def _spy_extract_jsonl(eng: Any, inp: Any, outp: Any, **kwargs: Any) -> dict[str, Any]:
        _ = (eng, inp, outp)
        seen_ext.append(dict(kwargs))
        return {"docs": 1}

    monkeypatch.setattr(gemma4_cli, "extract_jsonl", _spy_extract_jsonl)
    assert (
        gemma4_cli._cmd_extract(
            parser.parse_args(
                ["extract", "--image-key", "img_path", "--max-soft-tokens", "560", "in.jsonl", "out.jsonl"]
            )
        )
        == 0
    )
    assert seen_ext[-1]["image_key"] == "img_path"
    assert seen_ext[-1]["max_soft_tokens"] == 560

    # 4. _cmd_parquet forwards --image-col & --max-soft-tokens
    seen_pq: list[dict[str, Any]] = []

    def _spy_extract_parquet(eng: Any, inp: Any, outp: Any, **kwargs: Any) -> Any:
        _ = (eng, inp, outp)
        seen_pq.append(dict(kwargs))
        return SimpleNamespace(
            docs_processed=2,
            valid_json=2,
            valid_schema=2,
            prompt_tokens=20,
            completion_tokens=10,
            elapsed_sec=0.1,
            docs_per_sec=20.0,
            decode_tok_s=100.0,
            output_path=Path("out.parquet"),
        )

    monkeypatch.setattr(gemma4_cli, "extract_parquet", _spy_extract_parquet)
    assert (
        gemma4_cli._cmd_parquet(
            parser.parse_args(
                ["parquet", "--image-col", "png_bytes", "--max-soft-tokens", "140", "in.parquet", "out.parquet"]
            )
        )
        == 0
    )
    assert seen_pq[-1]["image_col"] == "png_bytes"
    assert seen_pq[-1]["max_soft_tokens"] == 140

    # 5. _build_serve_server forwards multimodal settings for both FastGemma4Server and --rolling-sse
    img_root = tmp_path / "serve_imgs"
    img_root.mkdir()
    spy_eng = _SpyEngine()

    args_std = parser.parse_args(
        [
            "serve",
            "--port",
            "0",
            "--max-soft-tokens",
            "140",
            "--allow-local-image-files",
            "--allowed-image-root",
            str(img_root),
            "--max-body-bytes",
            "2097152",
        ]
    )
    srv_std = gemma4_cli._build_serve_server(args_std, spy_eng)
    try:
        assert isinstance(srv_std, FastGemma4Server)
        assert isinstance(srv_std.adapter, FastGemma4OpenAIAdapter)
        assert srv_std.adapter.default_max_soft_tokens == 140
        assert srv_std.adapter.allow_local_image_files is True
        assert srv_std.adapter.allowed_image_roots == (img_root.resolve(),)
        assert srv_std.httpd.RequestHandlerClass.max_body_bytes == 2097152
    finally:
        srv_std.close()

    args_roll = parser.parse_args(
        [
            "serve",
            "--rolling-sse",
            "--port",
            "0",
            "--max-soft-tokens",
            "280",
            "--allowed-image-root",
            str(img_root),
            "--max-body-bytes",
            "1048576",
        ]
    )
    srv_roll = gemma4_cli._build_serve_server(args_roll, spy_eng)
    try:
        assert isinstance(srv_roll, RollingChatHTTPServer)
        assert isinstance(srv_roll.adapter, RollingOpenAIChatAdapter)
        assert srv_roll.adapter.default_max_soft_tokens == 280
        assert srv_roll.adapter.allow_local_image_files is False
        assert srv_roll.adapter.allowed_image_roots == (img_root.resolve(),)
        assert srv_roll.httpd.RequestHandlerClass.max_body_bytes == 1048576
    finally:
        srv_roll.close()

    # Single-str allowed_image_root on synthetic Namespace must still confine to img_root (never '/')
    args_roll.allowed_image_root = str(img_root)
    srv_roll_str = gemma4_cli._build_serve_server(args_roll, spy_eng)
    try:
        assert srv_roll_str.adapter.allowed_image_roots == (img_root.resolve(),)
    finally:
        srv_roll_str.close()


def test_real_gemma4_engine_multimodal_batch_across_serve_extract_parquet_bidir_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise REAL `FastGemma4Engine.generate_multimodal_batch` (with `use_bidirectional_vision=True`) via serve, extract_jsonl, and extract_parquet."""
    import fast_gemma4.engine as eng_mod

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        eng = object.__new__(FastGemma4Engine)
        eng.model_name = "google/gemma-4-26B-A4B-it-synth"
        eng.default_mode = "gpu"
        eng.ane_available = False
        eng.default_max_b_slots = 8
        eng._is_low_ram = True
        eng._gpu_lock = threading.Lock()
        eng._last_prefix_stats = {}

        seen_vis_group_ids: list[list[np.ndarray]] = []
        seen_soft_tokens: list[int] = []
        seen_batches: list[int] = []

        class _TinyBidirModel:
            vocab_size = 64
            hidden_size = 8
            window_size = 64
            use_bidirectional_vision = True
            embed_scale = mx.array(1.0, dtype=mx.bfloat16)

            @staticmethod
            def embed_tokens(arr: mx.array) -> mx.array:
                return mx.ones((int(arr.shape[0]), int(arr.shape[1]), 8), dtype=mx.bfloat16)

            @staticmethod
            def prefill_prefix(sys_ids: list[int]) -> dict[str, Any]:
                return {"l_sys": len(sys_ids)}

            @staticmethod
            def make_slot_cache(pkv: dict[str, Any], **kw: Any) -> dict[str, Any]:
                return {"l_sys": int(pkv["l_sys"]), **kw}

            @staticmethod
            def forward_embeds_into_slots(
                emb: mx.array,
                ple: mx.array,
                cache: dict[str, Any],
                off_b: mx.array,
                slot_mx: mx.array,
                *,
                vis_group_ids: list[np.ndarray] | None = None,
                off_start: int | None = None,
            ) -> None:
                _ = (emb, ple, cache, off_b, slot_mx, off_start)
                assert vis_group_ids is not None, "use_bidirectional_vision=True MUST pass vis_group_ids!"
                seen_vis_group_ids.append([np.array(v, copy=True) for v in vis_group_ids])

            @staticmethod
            def forward_decode_step_slot(
                tok_b: mx.array,
                cache: dict[str, Any],
                off_b: mx.array,
                slot_mx: mx.array,
                *,
                n_keep: int = 1,
                return_logits: bool = True,
            ) -> tuple[mx.array, mx.array]:
                _ = (cache, off_b, slot_mx, n_keep, return_logits)
                b = int(tok_b.shape[0])
                return mx.zeros((b, 1, 64), dtype=mx.bfloat16), mx.zeros((b,), dtype=mx.int32)

            @staticmethod
            def prefill_slots_lazy_lg(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("Multimodal batch must replace prefill_slots_lazy_lg cleanly")

        class _FakeVis:
            cfg = SimpleNamespace(
                boi_token_id=25,
                image_token_id=26,
                eoi_token_id=27,
                default_output_length=280,
                patch_size=16,
                pooling_kernel_size=3,
            )

            def encode_images(self, vinputs: list[Any], batch_size: int = 8) -> list[mx.array]:
                _ = batch_size
                return [mx.ones((int(vi.num_soft_tokens), 8), dtype=mx.bfloat16) for vi in vinputs]

        class _TinyTokenizer:
            bos_token_id = 2
            stop_token_ids = frozenset({1})

            @staticmethod
            def format_chat(
                messages: list[dict[str, Any]],
                *,
                add_generation_prompt: bool = True,
                enable_thinking: bool = False,
            ) -> str:
                _ = (add_generation_prompt, enable_thinking)
                parts = ["<bos>"]
                for m in messages:
                    role = m.get("role", "user")
                    parts.append(f"<|turn>{role}\n")
                    c = m.get("content", "")
                    if isinstance(c, list):
                        for item in c:
                            if isinstance(item, dict) and item.get("type") == "text":
                                parts.append(str(item.get("text", "")))
                            elif isinstance(item, dict) and item.get("type") == "image":
                                parts.append("<|image|>")
                    else:
                        parts.append(str(c))
                    parts.append("<turn|>\n")
                parts.append("<|turn>model\n")
                return "".join(parts)

            @staticmethod
            def encode(text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                if text == "<|turn>user\n":
                    return [3, 4]
                return [5 + (ord(ch) % 15) for ch in text[:16]] or [5]

            @staticmethod
            def decode(ids: list[int], skip_special_tokens: bool = True) -> str:
                _ = skip_special_tokens
                return json.dumps({"tokens": [int(x) for x in ids]})

        eng.model = _TinyBidirModel()  # type: ignore[assignment]
        eng.tokenizer = _TinyTokenizer()  # type: ignore[assignment]
        eng._ensure_vision_model = lambda: _FakeVis()  # type: ignore[method-assign]
        eng._resolve_prefix_kv = lambda sys_ids, sightings=1: eng.model.prefill_prefix(sys_ids)  # type: ignore[method-assign]

        def _fake_preprocess(im: Any, *, patch_size: int = 16, pooling_kernel_size: int = 3, max_soft_tokens: int = 280) -> Any:
            _ = (im, patch_size, pooling_kernel_size)
            seen_soft_tokens.append(int(max_soft_tokens))
            return SimpleNamespace(num_soft_tokens=4)

        import fast_shared.gemma4_vision as g4v_mod

        monkeypatch.setattr(g4v_mod, "preprocess_gemma4_image", _fake_preprocess)

        def _fake_roll(mod: Any, _stops: Any, _g: Any, pkv_in: Any, tagged_sufs: list[list[int]], **kw: Any) -> dict[str, Any]:
            seen_batches.append(len(tagged_sufs))
            sc = mod.make_slot_cache(pkv_in, batch_size=int(kw["b_slots"]))
            lg, am, _ = mod.prefill_slots_lazy_lg(
                tagged_sufs, list(range(len(tagged_sufs))), sc, return_logits=True
            )
            mx.eval(lg, am)
            return {
                "gen_toks": [[11, 12] for _ in tagged_sufs],
                "prefill_sec": 0.005,
                "decode_sec": 0.005,
                "tot_out_tok": 2 * len(tagged_sufs),
                "ff_tokens": 0,
            }

        monkeypatch.setattr(eng_mod, "run_decode_rolling", _fake_roll)

        png1 = _make_png_bytes(16, 16, (200, 10, 10))
        png2 = _make_png_bytes(16, 16, (10, 200, 10))
        uri1 = _to_data_uri(png1)
        uri2 = _to_data_uri(png2)
        p1 = tmp_path / "p1.png"
        p2 = tmp_path / "p2.png"
        p1.write_bytes(png1)
        p2.write_bytes(png2)

        # Surface A: FastGemma4Server coalesced multimodal B=2 -> real generate_multimodal_batch (multimodal_rolling=True + vis_group_ids!)
        with FastGemma4Server(eng, host="127.0.0.1", port=0, coalesce_ms=40.0, max_batch_size=8) as srv:
            barrier = threading.Barrier(2)

            def _call_srv(uri: str, label: str) -> tuple[int, dict[str, Any]]:
                barrier.wait()
                return _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": eng.model_name,
                        "max_tokens": 16,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": uri}},
                                    {"type": "text", "text": label},
                                ],
                            }
                        ],
                    },
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_call_srv, uri1, "alpha")
                f2 = pool.submit(_call_srv, uri2, "beta")
                (st1, b1), (st2, b2) = f1.result(), f2.result()

            assert st1 == 200 and st2 == 200
            assert b1["fast_gemma4"]["multimodal_batch"] is True
            assert b1["fast_gemma4"]["multimodal_rolling"] is True
            assert json.loads(b1["choices"][0]["message"]["content"]) == {"tokens": [11, 12]}
            assert json.loads(b2["choices"][0]["message"]["content"]) == {"tokens": [11, 12]}

        # Surface B: fast_gemma4.pipeline.extract_jsonl(--image-key) -> real generate_multimodal_batch
        in_jl = tmp_path / "mm.jsonl"
        out_jl = tmp_path / "mm_out.jsonl"
        in_jl.write_text(
            json.dumps({"id": 1, "text": "read 1", "img": str(p1)})
            + "\n"
            + json.dumps({"id": 2, "text": "read 2", "img": str(p2)})
            + "\n",
            encoding="utf-8",
        )
        jl_stats = extract_jsonl(
            eng,
            in_jl,
            out_jl,
            system_prompt="Extract.",
            image_key="img",
            batch_size=4,
            max_tokens=16,
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )
        assert jl_stats["multimodal_rolling"] is True
        jl_rows = [json.loads(line) for line in out_jl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(jl_rows) == 2
        assert jl_rows[0]["response_json"] == {"tokens": [11, 12]}
        assert jl_rows[1]["response_json"] == {"tokens": [11, 12]}

        # Surface C: fast_gemma4.pipeline.extract_parquet(--image-col with raw PNG bytes!) -> real generate_multimodal_batch
        in_pq = tmp_path / "mm.parquet"
        out_pq = tmp_path / "mm_out.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": ["q1", "q2"],
                    "text": ["doc 1", "doc 2"],
                    "image": pa.array([png1, png2], type=pa.binary()),
                }
            ),
            in_pq,
        )
        pq_summary = extract_parquet(
            eng,
            in_pq,
            out_pq,
            system_prompt="Extract.",
            image_col="image",
            batch_rows=4,
            max_tokens=16,
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        )
        assert pq_summary.docs_processed == 2
        pq_tbl = pq.read_table(out_pq)
        assert [json.loads(x) for x in pq_tbl["response_text"].to_pylist()] == [
            {"tokens": [11, 12]},
            {"tokens": [11, 12]},
        ]

        # All 3 surfaces executed B=2 EarlyExit14 batched rolling with default max_soft_tokens=280 & unsplit vis_group_ids!
        assert seen_batches == [2, 2, 2]
        assert all(s == 280 for s in seen_soft_tokens)
        assert len(seen_vis_group_ids) == 3
        for batch_vg in seen_vis_group_ids:
            assert len(batch_vg) == 2
            for vg_row in batch_vg:
                # Exactly 4 contiguous vision tokens in group 0 (unsplit!)
                assert int(np.sum(vg_row == 0)) == 4
    finally:
        mx.set_default_device(prev_dev)
