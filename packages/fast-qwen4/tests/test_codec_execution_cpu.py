"""Execution evidence on a tiny model. CPU dispatch must stay ineligible for Metal claims."""

import json
from types import SimpleNamespace

import mlx.core as mx
import pytest

from fast_qwen4 import FastQwen4Engine, Qwen4Tokenizer
from fast_qwen4.engine import resolve_qsa_indexer_mode, resolve_qsa_kv_mode
from fast_shared._codec_trace import CodecTrace, current_trace
from test_fast_qwen4_rolling_cpu import _build_toy_model, cpu, toy_dir  # noqa: F401


@pytest.fixture
def engine(tmp_path, toy_dir):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path, tok, with_ple=False, layer_types=["linear_attention", "full_attention"]
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, kv_mode="bf16", indexer_mode="bf16", prefix_cache_mb=0
    ) as engine:
        engine.stop_ids = frozenset()
        yield engine


def test_single_trace_and_cleanup(engine):
    opts = dict(max_tokens=3, speculative=False)
    expected = engine.generate("a", **opts)
    with engine.capture_execution() as report:
        actual = engine.generate("a", **opts)
    assert actual.token_ids == expected.token_ids
    assert current_trace.get() is None
    assert report["errors"] == ["wired_limit_unavailable"]
    assert report["fallbacks"] == ["cpu_dispatch"]
    assert {(d["phase"], d["layer"], d["path"]) for d in report["dispatch"]} == {
        (phase, i, "gather_mm") for phase in ("prefill", "decode") for i in (0, 1)
    }
    assert all(d["codec"] == "native" and d["backend"] == "cpu" for d in report["dispatch"])
    assert report["admissions"][0]["active_slots"] == 1
    json.dumps(report)
    with pytest.raises(ValueError), engine.capture_execution() as failed:
        engine.generate("a", max_tokens=-1)
    assert "ValueError" in failed["errors"]
    assert "missing_dispatch" in failed["errors"]
    assert current_trace.get() is None


def test_rolling_governor_precision_and_reuse(engine, monkeypatch):
    def generate():
        with engine.capture_execution() as report:
            engine.generate_batch(
                ["a", "b", "c"],
                max_tokens=3,
                batch_size=6,
                speculative=False,
                use_chat_template=False,
            )
        return report

    def reduce_slots(*args, **kwargs):
        assert kwargs["apply_mlx"] is False
        return SimpleNamespace(b_slots=2)

    def unavailable(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(engine._memory_governor, "adapt", reduce_slots)
    report = generate()
    (row,) = report["admissions"]
    assert (
        row["requested_slots"],
        row["configured_slots"],
        row["post_governor_slots"],
        row["active_slots"],
    ) == (6, 3, 2, 2)
    assert row["kv_mode"] == row["indexer_mode"] == "bf16"
    assert row["gdn_layers"] == {"0": "fp32"}
    assert {d["phase"] for d in report["dispatch"]} == {"prefill", "decode"}
    assert report["errors"] == ["wired_limit_unavailable"]
    monkeypatch.setattr(engine._memory_governor, "adapt", unavailable)
    engine.indexer_mode = "composed_jensen_32b"
    failed = generate()
    assert "governor_failed:RuntimeError" in failed["errors"]
    assert failed["admissions"][0]["active_slots"] == 3
    assert "indexer_mode_changed" in failed["fallbacks"]


@pytest.mark.parametrize("slots", [1, 2, 4, 6, 8, 9, 16, 32])
def test_precision_thresholds(slots):
    threshold = (65536 + slots - 1) // slots
    for cap in {threshold - 1, threshold, threshold + 1, 8191, 8192, 8193, 16383, 16384, 16385}:
        opts = dict(capacity=cap, b_slots=slots)
        expected_kv = "q4_quarot" if cap >= 16384 or cap * slots >= 65536 else "bf16"
        expected_idx = "rb2_112_32b" if slots == 1 and cap >= 8192 else "bf16"
        assert resolve_qsa_kv_mode("auto", **opts) == expected_kv
        assert resolve_qsa_indexer_mode("auto", **opts) == expected_idx
        assert resolve_qsa_kv_mode("bf16", **opts) == "bf16"
        assert resolve_qsa_indexer_mode("bf16", **opts) == "bf16"


@pytest.mark.parametrize("codec", ["e8", "l5", "xort"])
def test_real_cpu_codec_branch(codec):
    from fast_shared.e8_lattice import gather_qmm_e8
    from fast_shared.l5_metal import L5_FUSED_WORDS_PER_G64, gather_qmm_l5
    from fast_shared.xor_trellis_metal import gather_qmm_xor_trellis

    x = mx.zeros((1, 128))
    rhs = mx.array([1], dtype=mx.uint32)

    def words(n):
        return mx.zeros((2, 4, n), dtype=mx.uint32)

    def projection():
        if codec == "e8":
            return SimpleNamespace(codes=words(12))
        if codec == "l5":
            return SimpleNamespace(fused=words(2 * L5_FUSED_WORDS_PER_G64[4]))
        return SimpleNamespace(packed=words(8))

    switch = SimpleNamespace(gate_up_proj=projection(), down_proj=projection())
    layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=switch))
    owner = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    if codec == "xort":
        owner._xort_installed_layers = (0,)
    else:
        setattr(owner.model, f"_{codec}_load_stats", {f"loaded_{codec}_layers": [0]})
    trace = CodecTrace(owner, 100)
    token = current_trace.set(trace)
    try:
        trace.phase = "decode"
        for p in (switch.gate_up_proj, switch.down_proj):
            if codec == "e8":
                gather_qmm_e8(x, p.codes, mx.ones((2, 4, 2), dtype=mx.float16), rhs)
            elif codec == "l5":
                gather_qmm_l5(x, p.fused, rhs)
            else:
                gather_qmm_xor_trellis(x, p.packed, words(1), rhs, K=128)
    finally:
        current_trace.reset(token)
    trace.finish()
    assert trace.result["errors"] == []
    assert trace.result["fallbacks"] == ["cpu_dispatch"]
    assert {d["projection"] for d in trace.result["dispatch"]} == {"gate_up_proj", "down_proj"}
    assert all(d["codec"] == codec and d["backend"] == "cpu" for d in trace.result["dispatch"])


def test_unknown_backend_and_partial_coverage(engine):
    with engine.capture_execution() as report:
        trace = current_trace.get()
        trace.record(engine.model.layers[0].mlp.switch_mlp, "native", "auto", "qmv")
    assert {"unknown_backend", "unknown_phase", "incomplete_dispatch"} <= set(report["errors"])


@pytest.mark.parametrize("restore_ok", [True, False])
def test_prior_wired_limit_requires_successful_restore(restore_ok, monkeypatch):
    from fast_qwen4 import engine as runtime

    calls = []

    def setter(limit):
        calls.append(limit)
        if limit == 80 and not restore_ok:
            raise RuntimeError("cannot restore")
        return 80

    monkeypatch.setattr(runtime, "_metal_active", lambda: True)
    monkeypatch.setattr(runtime, "resolve_safe_wired_limit_bytes", lambda **kwargs: 100)
    monkeypatch.setattr(runtime, "mx", SimpleNamespace(set_wired_limit=setter, device_info=lambda: {}))
    with runtime.Qwen4MemoryLimits():
        assert calls == [100, 80]
        assert runtime._WIRED_LIMIT == (80 if restore_ok else None)
    assert runtime._WIRED_LIMIT is None
    assert calls == [100, 80]


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "1", 3])
def test_invalid_admission_keeps_previous_cap(engine, monkeypatch, invalid):
    def stop_after_admission(cap, b_slots, **kwargs):
        assert b_slots == 2
        raise RuntimeError("end of probe")

    monkeypatch.setattr(
        engine._memory_governor, "adapt", lambda *a, **k: SimpleNamespace(b_slots=invalid)
    )
    monkeypatch.setattr(
        type(engine.model), "make_rolling_cache", staticmethod(stop_after_admission)
    )
    with pytest.raises(RuntimeError, match="end of probe"), engine.capture_execution() as report:
        engine.generate_batch(["a", "b"], max_tokens=3, batch_size=2, use_chat_template=False)
    assert "invalid_governor_slots" in report["errors"]


def test_overlay_substitution_and_empty_forward(engine):
    engine._xort_installed_layers = (0,)
    with engine.capture_execution() as report:
        engine._make_b1_cache(16)
        trace = current_trace.get()
        trace.wave("prefill", 1)
        for layer in engine.model.layers:
            trace.record(layer.mlp.switch_mlp, "native", "metal", "qmv")
        trace.wave("decode", 1)
    assert {"expert_codec_mismatch", "missing_dispatch"} <= set(report["errors"])


def test_same_phase_forwards_cannot_cover_each_other(engine):
    with engine.capture_execution() as report:
        engine._make_b1_cache(16)
        trace = current_trace.get()
        for layer in engine.model.layers:
            trace.wave("decode", 1)
            trace.record(layer.mlp.switch_mlp, "native", "metal", "qmv")
    assert "incomplete_dispatch" in report["errors"]


def test_transient_indexer_differs_from_decode_fallback(engine):
    from fast_shared._codec_trace import trace_selection

    engine.indexer_mode = "rb2_112_32b"
    indexer = engine.model.layers[1].self_attn.indexer
    cache = SimpleNamespace(
        kv_mode="bf16",
        indexer_mode=engine.indexer_mode,
        _drop_pooled_bf16=True,
        _transient_bf16_prefill_init=True,
        _transient_bf16_prefill=True,
        pooled_keys=SimpleNamespace(shape=(1, 2)),
        _indexer_32b=SimpleNamespace(mode=engine.indexer_mode),
    )
    with engine.capture_execution() as report:
        trace = current_trace.get()
        trace.admit(
            SimpleNamespace(layers=[cache]),
            requested=1,
            configured=1,
            admitted=1,
            capacity=16,
            gdn="fp32",
            stage="single",
        )
        trace.wave("prefill", 1)
        trace_selection(indexer, cache, packed=False)
        assert not report["fallbacks"]
        cache._transient_bf16_prefill = False
        trace.wave("decode", 1)
        trace_selection(indexer, cache, packed=True)
        assert not report["fallbacks"]
        trace_selection(indexer, cache, packed=False)
    assert "indexer_selection_changed" in report["fallbacks"]
    assert [(x["phase"], x["mode"], x["transient"]) for x in report["indexer_selections"]] == [
        ("prefill", "bf16", True),
        ("decode", "rb2_112_32b", False),
        ("decode", "bf16", False),
    ]


def test_rendered_request_matches_frozen_chat_inputs(engine):
    from fast_shared._codec_trace import request_digest

    with engine.capture_execution() as report:
        engine.generate_batch(
            ["abc"], system_prompt="test", max_tokens=3, temperature=0, enable_thinking=False,
            whitespace_flexible=True, speculative=False,
        )
    tokens = engine.tokenizer.apply_chat_template(
        [{"role": "system", "content": "test"}, {"role": "user", "content": "abc"}],
        tools=None, tokenize=True, enable_thinking=False, reasoning_effort="off", preserve_thinking=True,
    )
    assert report["request_digest"] == request_digest(
        [list(tokens)], [None], max_tokens=3, temperature=0, thinking=False, whitespace_flexible=True,
    )
