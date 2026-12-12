"""CPU unit tests for `fs-xmi1`: QSA `indexer_mode='auto'` resolution + `--kv-mode` CLI & server health."""

from __future__ import annotations

import http.client
import json
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

from fast_qwen4 import cli as q4_cli
from fast_qwen4.engine import (
    FastQwen4Engine,
    QSA_INDEXER_AUTO_MIN_CAPACITY,
    resolve_qsa_indexer_mode,
    resolve_qsa_kv_mode,
)
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4.rolling import FastQwen4RollingEngine
from fast_qwen4.server import FastQwen4Server


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _tiny_qwen4_model(*, indexer_head_dim: int = 128, head_dim: int = 64) -> tuple[Qwen4LanguageModel, SimpleNamespace]:
    cfg = Qwen4Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        indexer_n_heads=2,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=16,
        indexer_compress_ratio=4,
        hc_count=1,
        hc_lowrank=16,
        ple_layer_ids=[],
        ngram_size=2,
    )
    model = Qwen4LanguageModel(cfg)
    tok = SimpleNamespace(eos_token_id=2, endoftext_id=1, mapped_vocab_size=128)
    return model, tok


@pytest.mark.parametrize(
    ("cap", "b_slots", "expected"),
    [
        (2048, 1, "bf16"),
        (4096, 1, "bf16"),
        (8191, 1, "bf16"),
        (8192, 1, "rb2_112_32b"),
        (16384, 1, "rb2_112_32b"),
        (32768, 1, "rb2_112_32b"),
        (65536, 1, "rb2_112_32b"),
        (2048, 2, "bf16"),
        (4096, 2, "bf16"),
        (8192, 2, "bf16"),
        (16384, 2, "bf16"),
        (32768, 2, "bf16"),
        (2048, 4, "bf16"),
        (4096, 4, "bf16"),
        (8192, 4, "bf16"),
        (16384, 4, "bf16"),
        (32768, 4, "bf16"),
    ],
)
def test_resolve_qsa_indexer_mode_auto_matrix(cap: int, b_slots: int, expected: str) -> None:
    assert QSA_INDEXER_AUTO_MIN_CAPACITY == 8192
    assert resolve_qsa_indexer_mode("auto", capacity=cap, b_slots=b_slots, index_head_dim=128) == expected
    # Non-128 index_head_dim always stays bf16 under auto and 32B modes.
    assert resolve_qsa_indexer_mode("auto", capacity=cap, b_slots=b_slots, index_head_dim=64) == "bf16"


def test_resolve_qsa_indexer_mode_explicit_and_validation() -> None:
    assert resolve_qsa_indexer_mode("bf16", capacity=8192, b_slots=1) == "bf16"
    assert resolve_qsa_indexer_mode("bf16", capacity=16384, b_slots=1) == "bf16"
    assert resolve_qsa_indexer_mode("bf16", capacity=32768, b_slots=1) == "bf16"
    assert resolve_qsa_indexer_mode("rb2_112_32b", capacity=2048, b_slots=1) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("rb2_112_32b", capacity=2048, b_slots=4) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("rb2_112_32b", capacity=8192, b_slots=2) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=2048, b_slots=1, mrope=False) == "composed_jensen_32b"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=8192, b_slots=1, mrope=False) == "composed_jensen_32b"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=16384, b_slots=1, mrope=True) == "bf16"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=16384, b_slots=4, mrope=False) == "bf16"
    with pytest.raises(ValueError, match="indexer_mode must be"):
        resolve_qsa_indexer_mode("hist11_exact", capacity=16384, b_slots=1)


@pytest.mark.parametrize(
    ("kv_mode", "cap", "b_slots", "expected"),
    [
        ("bf16", 16384, 1, "bf16"),
        ("q8", 2048, 1, "q8"),
        ("q4_quarot", 2048, 1, "q4_quarot"),
        ("auto", 2048, 1, "bf16"),
        ("auto", 4096, 1, "bf16"),
        ("auto", 8192, 1, "bf16"),
        ("auto", 16384, 1, "q4_quarot"),
        ("auto", 8192, 4, "bf16"),
        ("auto", 8192, 8, "q4_quarot"),
        ("auto", 16384, 4, "q4_quarot"),
    ],
)
def test_resolve_qsa_kv_mode_policy(kv_mode: str, cap: int, b_slots: int, expected: str) -> None:
    assert resolve_qsa_kv_mode(kv_mode, capacity=cap, b_slots=b_slots, head_dim=256) == expected
    # Non-multiple-of-64 head_dim stays bf16 under auto.
    assert resolve_qsa_kv_mode("auto", capacity=16384, b_slots=4, head_dim=32) == "bf16"
    with pytest.raises(ValueError, match="kv_mode must be"):
        resolve_qsa_kv_mode("invalid_kv", capacity=cap, b_slots=b_slots, head_dim=256)


def test_engine_default_auto_indexer_and_kv_mode_cache_allocation() -> None:
    model, tok = _tiny_qwen4_model(indexer_head_dim=128, head_dim=64)
    model_hd64, _ = _tiny_qwen4_model(indexer_head_dim=64, head_dim=64)
    with pytest.raises(ValueError, match="kv_mode must be"):
        FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, kv_mode="bad_kv")

    with FastQwen4Engine(model=model_hd64, tokenizer=tok, load_mtp=False) as eng_hd64:
        assert eng_hd64.resolve_indexer_mode(16384, b_slots=1) == "bf16"
        assert eng_hd64._make_b1_cache(16384).layers[1].indexer_mode == "bf16"

    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False) as eng:
        assert eng.indexer_mode == "auto"
        assert eng.kv_mode == "auto"
        assert eng.resolve_indexer_mode(2048, b_slots=1) == "bf16"
        assert eng.resolve_indexer_mode(4096, b_slots=1) == "bf16"
        assert eng.resolve_indexer_mode(8191, b_slots=1) == "bf16"
        assert eng.resolve_indexer_mode(8192, b_slots=1) == "rb2_112_32b"
        assert eng.resolve_indexer_mode(16384, b_slots=1) == "rb2_112_32b"
        assert eng.resolve_indexer_mode(32768, b_slots=1) == "rb2_112_32b"
        assert eng.resolve_indexer_mode(8192, b_slots=2) == "bf16"
        assert eng.resolve_indexer_mode(16384, b_slots=2) == "bf16"
        assert eng.resolve_indexer_mode(32768, b_slots=4) == "bf16"

        c_short = eng._make_b1_cache(4096)
        assert c_short.layers[1].indexer_mode == "bf16"
        assert c_short.layers[1].kv_mode == "bf16"

        c_8k = eng._make_b1_cache(8192)
        assert c_8k.layers[1].indexer_mode == "rb2_112_32b"
        assert c_8k.layers[1]._indexer_32b is not None
        assert c_8k.layers[1].kv_mode == "bf16"

        c_16k = eng._make_b1_cache(16384)
        assert c_16k.layers[1].indexer_mode == "rb2_112_32b"
        assert c_16k.layers[1]._indexer_32b is not None
        assert c_16k.layers[1].kv_mode == "q4_quarot"

        c_32k = eng._make_b1_cache(32768)
        assert c_32k.layers[1].indexer_mode == "rb2_112_32b"
        assert c_32k.layers[1]._indexer_32b is not None
        assert c_32k.layers[1].kv_mode == "q4_quarot"

    # Explicit indexer_mode overrides still win over the 8K auto threshold.
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_mode="bf16") as eng_idx_bf16:
        assert eng_idx_bf16._make_b1_cache(8192).layers[1].indexer_mode == "bf16"
        assert eng_idx_bf16._make_b1_cache(16384).layers[1].indexer_mode == "bf16"
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_mode="rb2_112_32b") as eng_idx_rb2:
        assert eng_idx_rb2._make_b1_cache(2048).layers[1].indexer_mode == "rb2_112_32b"
        assert eng_idx_rb2.resolve_indexer_mode(8192, b_slots=4) == "rb2_112_32b"
    with FastQwen4Engine(
        model=model, tokenizer=tok, load_mtp=False, indexer_mode="composed_jensen_32b"
    ) as eng_idx_cj:
        assert eng_idx_cj._make_b1_cache(2048).layers[1].indexer_mode == "composed_jensen_32b"
        assert eng_idx_cj._make_b1_cache(8192).layers[1].indexer_mode == "composed_jensen_32b"
        assert eng_idx_cj._make_b1_cache(8192, mrope=True).layers[1].indexer_mode == "bf16"

    # Explicit kv_mode='bf16' and 'q8' stay untouched across long-context allocations.
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, kv_mode="bf16", indexer_mode="auto") as eng_bf16:
        assert eng_bf16._make_b1_cache(16384).layers[1].kv_mode == "bf16"
        assert eng_bf16._make_b1_cache(32768).layers[1].kv_mode == "bf16"
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, kv_mode="q8", indexer_mode="auto") as eng_q8:
        assert eng_q8._make_b1_cache(4096).layers[1].kv_mode == "q8"
        assert eng_q8._make_b1_cache(32768).layers[1].kv_mode == "q8"


def test_rolling_scheduler_respects_auto_indexer_for_b1_vs_b4(monkeypatch: pytest.MonkeyPatch) -> None:
    model, tok = _tiny_qwen4_model(indexer_head_dim=128, head_dim=64)
    seen_calls: list[dict[str, Any]] = []

    def _spy_make_rolling_cache(capacity, b_slots, **kwargs):
        seen_calls.append({"capacity": capacity, "b_slots": b_slots, **kwargs})
        raise RuntimeError("stop-after-alloc")

    monkeypatch.setattr(model, "make_rolling_cache", _spy_make_rolling_cache)
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_mode="auto", kv_mode="auto") as eng:
        sched_b1 = FastQwen4RollingEngine(eng, b_slots=1)
        for cap_b1, expected_idx, expected_kv in (
            (4096, None, "bf16"),
            (8192, "rb2_112_32b", "bf16"),
            (16384, "rb2_112_32b", "q4_quarot"),
            (32768, "rb2_112_32b", "q4_quarot"),
        ):
            with pytest.raises(RuntimeError, match="stop-after-alloc"):
                sched_b1._run_pass(
                    [[1, 2, 3]],
                    [4],
                    phase="answer",
                    per_doc_grammar=None,
                    stop_ids_per_doc=[frozenset({2})],
                    think_close_id=None,
                    temperature=0.0,
                    top_p=1.0,
                    seed=None,
                    collect_telemetry=False,
                    loop_abort=False,
                    pass_capacity=cap_b1,
                    stats={},
                )
            assert seen_calls[-1]["b_slots"] == 1
            if expected_idx is None:
                assert "indexer_mode" not in seen_calls[-1]
            else:
                assert seen_calls[-1]["indexer_mode"] == expected_idx
                assert seen_calls[-1]["indexer_transient_bf16_prefill"] is True
                assert seen_calls[-1]["indexer_jensen_beta"] is None
            assert seen_calls[-1]["kv_mode"] == expected_kv

        # Wrapper/stub engines lacking `indexer_transient_bf16_prefill` still default it to True for b_slots=1 (`fs-4v6l`).
        stub_eng = SimpleNamespace(
            model=model,
            tokenizer=tok,
            gdn_state_mode="fp32",
            kv_mode="auto",
            indexer_mode="auto",
            _prefix_budget_bytes=0,
            prefix_disk_store=None,
            resolve_indexer_mode=eng.resolve_indexer_mode,
            resolve_kv_mode=eng.resolve_kv_mode,
        )
        sched_stub = FastQwen4RollingEngine(stub_eng, b_slots=1)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="stop-after-alloc"):
            sched_stub._run_pass(
                [[1, 2, 3]],
                [4],
                phase="answer",
                per_doc_grammar=None,
                stop_ids_per_doc=[frozenset({2})],
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=False,
                pass_capacity=8192,
                stats={},
            )
        assert seen_calls[-1]["indexer_mode"] == "rb2_112_32b"
        assert seen_calls[-1]["indexer_transient_bf16_prefill"] is True
        assert seen_calls[-1]["indexer_jensen_beta"] is None

        sched_b4 = FastQwen4RollingEngine(eng, b_slots=4)
        for cap_b4, expected_kv in ((8192, "bf16"), (16384, "q4_quarot"), (32768, "q4_quarot")):
            with pytest.raises(RuntimeError, match="stop-after-alloc"):
                sched_b4._run_pass(
                    [[1, 2], [1, 3], [1, 4], [1, 5]],
                    [4, 4, 4, 4],
                    phase="answer",
                    per_doc_grammar=None,
                    stop_ids_per_doc=[frozenset({2})] * 4,
                    think_close_id=None,
                    temperature=0.0,
                    top_p=1.0,
                    seed=None,
                    collect_telemetry=False,
                    loop_abort=False,
                    pass_capacity=cap_b4,
                    stats={},
                )
            assert seen_calls[-1]["b_slots"] == 4
            assert "indexer_mode" not in seen_calls[-1]
            assert seen_calls[-1]["kv_mode"] == expected_kv


def test_cli_kv_mode_and_indexer_mode_flag_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_kwargs: list[dict[str, Any]] = []
    import fast_qwen4.engine as eng_mod

    monkeypatch.setattr(eng_mod, "FastQwen4Engine", lambda **kw: seen_kwargs.append(kw) or SimpleNamespace())
    parser = q4_cli.build_parser()
    idx_help = next(
        a.help or ""
        for sp in parser._subparsers._group_actions[0].choices.values()
        for a in sp._actions
        if "--indexer-mode" in a.option_strings
    )
    assert "L>=8192" in idx_help
    assert "<8192/B>=2" in idx_help
    assert "32768" not in idx_help

    args_def = parser.parse_args(["generate", "hello"])
    assert args_def.kv_mode == "auto"
    assert args_def.indexer_mode == "auto"
    assert args_def.fp32_router is None
    q4_cli._make_engine(args_def, profile="interactive")
    assert "kv_mode" not in seen_kwargs[-1]
    assert "indexer_mode" not in seen_kwargs[-1]
    assert "fp32_router" not in seen_kwargs[-1]

    for kv_m in ("bf16", "q8", "q4_quarot"):
        args_kv = parser.parse_args(["serve", "--kv-mode", kv_m, "--indexer-mode", "bf16"])
        q4_cli._make_engine(args_kv, profile="interactive")
        assert seen_kwargs[-1]["kv_mode"] == kv_m
        assert seen_kwargs[-1]["indexer_mode"] == "bf16"

    args_fp32_on = parser.parse_args(["generate", "--fp32-router", "hi"])
    assert args_fp32_on.fp32_router is True
    q4_cli._make_engine(args_fp32_on, profile="interactive")
    assert seen_kwargs[-1]["fp32_router"] is True

    args_fp32_off = parser.parse_args(["generate", "--no-fp32-router", "hi"])
    assert args_fp32_off.fp32_router is False
    q4_cli._make_engine(args_fp32_off, profile="interactive")
    assert seen_kwargs[-1]["fp32_router"] is False

    args_rb = parser.parse_args(["generate", "--indexer-mode", "rb2_112_32b", "--kv-mode", "q8", "hi"])
    q4_cli._make_engine(args_rb, profile="interactive")
    assert seen_kwargs[-1]["indexer_mode"] == "rb2_112_32b"
    assert seen_kwargs[-1]["kv_mode"] == "q8"

    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--kv-mode", "q2_bogus", "hi"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--indexer-mode", "hist11", "hi"])


def test_server_health_exposes_kv_mode_and_indexer_mode() -> None:
    model, tok = _tiny_qwen4_model(indexer_head_dim=128, head_dim=64)
    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, kv_mode="q8", indexer_mode="auto") as eng:
        with FastQwen4Server(eng, host="127.0.0.1", port=0) as srv:
            conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            assert resp.status == 200
            assert body["kv_mode"] == "q8"
            assert body["indexer_mode"] == "auto"
            assert body["resolved_indexer_mode_b1_8k"] == "rb2_112_32b"
            assert body["resolved_indexer_mode_b1_16k"] == "rb2_112_32b"
            assert body["resolved_indexer_mode_b1_32k"] == "rb2_112_32b"

    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, kv_mode="q8", indexer_mode="bf16") as eng_bf:
        with FastQwen4Server(eng_bf, host="127.0.0.1", port=0) as srv:
            conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            assert resp.status == 200
            assert body["indexer_mode"] == "bf16"
            assert body["resolved_indexer_mode_b1_8k"] == "bf16"
            assert body["resolved_indexer_mode_b1_16k"] == "bf16"
            assert body["resolved_indexer_mode_b1_32k"] == "bf16"


def test_cli_ocr_forwards_no_fp32_router_and_kv_mode_flags(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-qwen4 ocr` shares `_make_engine` so `--no-fp32-router` & `--kv-mode` are forwarded."""
    from PIL import Image
    import fast_qwen4.engine as eng_mod

    img_path = tmp_path / "page.png"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(img_path)

    seen_kwargs: list[dict[str, Any]] = []

    class _StubOcrEngine:
        def __init__(self, **kw: Any) -> None:
            seen_kwargs.append(dict(kw))

        def __enter__(self) -> "_StubOcrEngine":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def ocr_image(self, pil_img: Any, **kw: Any) -> SimpleNamespace:
            return SimpleNamespace(text="ok", prompt_tokens=4, completion_tokens=1, finish_reason="stop")

    monkeypatch.setattr(eng_mod, "FastQwen4Engine", _StubOcrEngine)
    rc = q4_cli.main(["ocr", "--no-fp32-router", "--kv-mode", "bf16", "--json", str(img_path)])
    assert rc == 0
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["load_vision"] is True
    assert seen_kwargs[0]["fp32_router"] is False
    assert seen_kwargs[0]["kv_mode"] == "bf16"
    out = json.loads(capsys.readouterr().out)
    assert out[0]["text"] == "ok"
