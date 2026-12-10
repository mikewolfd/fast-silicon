"""Pure-CPU 0.0-ULP parity and performance tests for C++17 PLE cache and Q4_g32 dequant."""
from __future__ import annotations

import numpy as np
import pytest

from fast_shared.cpu_kernels import (
    get_cpu_ple_fast_lib,
    ple_cache_insert_cpu,
    ple_cache_probe_cpu,
    ple_q4_g32_to_bf16_cpu,
)
from fast_qwen4.ple import (
    ZipfianPackedPLECache,
    _bf16_bits,
    _dequant_rows,
    _from_bf16,
)


def _py_dequant_q4_g32(raw: np.ndarray, row_width: int, weight_scale: float | None = None) -> np.ndarray:
    w, s, b = np.split(raw, [row_width // 2, row_width // 2 + row_width // 16], axis=1)
    vals = _dequant_rows(w.view("<u4"), s.view("<u2"), b.view("<u2"))
    bits = _bf16_bits(vals)
    if weight_scale is not None:
        bits = _bf16_bits(_from_bf16(bits) * np.float32(weight_scale))
    return bits


def test_cpp_ple_q4_g32_to_bf16_bit_exact() -> None:
    _, lib = get_cpu_ple_fast_lib()
    if lib is None:
        pytest.skip("C++ compiler unavailable for ple_fast")

    rng = np.random.default_rng(123)
    for row_width in (32, 64, 128, 256):
        n_groups = row_width // 32
        row_stride = row_width // 2 + 4 * n_groups
        raw = rng.integers(0, 256, size=(257, row_stride), dtype=np.uint8)
        # Keep scales/biases mostly finite BF16, plus inject edge cases (Inf, NaN, -0.0, subnormal, ties)
        sb = raw[:, row_width // 2 :].view("<u2")
        sb &= np.uint16(0xBFFF)  # finite floats
        sb[0, 0] = np.uint16(0x7F80)  # +inf
        sb[1, 0] = np.uint16(0x7FC1)  # quiet NaN
        sb[2, 0] = np.uint16(0x7F81)  # signaling NaN
        sb[3, 0] = np.uint16(0x8000)  # -0.0
        sb[4, 0] = np.uint16(0x0001)  # subnormal
        sb[5, :] = np.uint16(0x3F80)  # exact 1.0

        for scale in (None, 0.375, -1.25):
            ref = _py_dequant_q4_g32(raw, row_width, weight_scale=scale)
            got = ple_q4_g32_to_bf16_cpu(raw, row_width=row_width, weight_scale=scale)
            assert got is not None
            np.testing.assert_array_equal(got, ref)


def test_cpp_ple_cache_probe_insert_state_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C++17 4-way LRU cache matches Python path bit-for-bit across collisions and evictions."""
    _, lib = get_cpu_ple_fast_lib()
    if lib is None:
        pytest.skip("C++ compiler unavailable for ple_fast")

    import fast_qwen4.ple as ple_mod

    rng = np.random.default_rng(2026)
    # Small set count (8 sets = 32 slots) forces heavy collisions, updates, and LRU evictions.
    budget = 4096 + 8 * 4 * (80 + 5)
    c_cpp = ZipfianPackedPLECache(
        budget_bytes=budget, row_stride=80, table_fingerprint=b"f" * 32, row_count=100_000
    )
    c_py = ZipfianPackedPLECache(
        budget_bytes=budget, row_stride=80, table_fingerprint=b"f" * 32, row_count=100_000
    )
    assert c_cpp.sets == 8 and c_py.sets == 8

    for step in range(25):
        rows = np.unique(rng.integers(0, 120, size=24, dtype=np.int64))
        raw_src = rng.integers(0, 256, size=(rows.size, 80), dtype=np.uint8)
        out_cpp = np.full((rows.size, 80), 0xAA, dtype=np.uint8)
        out_py = np.full((rows.size, 80), 0xAA, dtype=np.uint8)

        miss_cpp = c_cpp.probe_into(rows, out_cpp)
        with monkeypatch.context() as mp:
            mp.setattr(ple_mod, "ple_cache_probe_cpu", lambda *a, **kw: None)
            mp.setattr(ple_mod, "ple_cache_insert_cpu", lambda *a, **kw: None)
            miss_py = c_py.probe_into(rows, out_py)

        np.testing.assert_array_equal(miss_cpp, miss_py)
        np.testing.assert_array_equal(out_cpp, out_py)

        # Also test duplicate-tag re-insert on step % 5 == 0
        ins_ids = rows[miss_cpp] if step % 5 != 0 else rows
        ins_raw = raw_src[miss_cpp] if step % 5 != 0 else raw_src
        c_cpp.insert_many(ins_ids, ins_raw)
        with monkeypatch.context() as mp:
            mp.setattr(ple_mod, "ple_cache_insert_cpu", lambda *a, **kw: None)
            c_py.insert_many(ins_ids, ins_raw)

        np.testing.assert_array_equal(c_cpp.tags, c_py.tags)
        np.testing.assert_array_equal(c_cpp.age, c_py.age)
        occupied = c_cpp.tags != np.uint32(0xFFFFFFFF)
        np.testing.assert_array_equal(c_cpp.payload[occupied], c_py.payload[occupied])
        assert c_cpp.stats() == c_py.stats()
    assert c_cpp.evictions > 0 and c_cpp.hits > 0


def test_forward_streams_flushes_async_eval_before_ple_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify forward_streams overlaps Layer 0 GPU compute ahead of Layer 1 CPU PLE lookup."""
    import mlx.core as mx
    from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel

    cfg = Qwen4Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=2,
        hc_lowrank=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=16,
        vocab_size=64,
    )
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = Qwen4LanguageModel(cfg)
        events: list[str] = []

        class _StubTable:
            def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
                events.append(f"ple_lookup:cache={packed_cache is not None}")
                return mx.zeros((*token_ids.shape, cfg.ple_embed_dim), dtype=mx.float32), None

        model.ple_embeddings[1] = _StubTable()

        class _StubLayer:
            def __init__(self, idx, ple):
                self.idx = idx
                self.ple = ple

            def __call__(self, hidden, *_a, **_kw):
                events.append(f"layer_{self.idx}")
                return hidden

        model.layers[0] = _StubLayer(0, None)
        model.layers[1] = _StubLayer(1, object())
        monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
        monkeypatch.setattr(mx, "async_eval", lambda *_a: events.append("async_eval"))

        toks = mx.array([[1, 2, 3]], dtype=mx.int32)
        model.forward_streams(toks, host_token_ids=np.array([[1, 2, 3]], dtype=np.int64))
        assert events == ["layer_0", "async_eval", "ple_lookup:cache=False", "layer_1"]
    finally:
        mx.set_default_device(prev)


def test_interactive_and_rolling_share_ple_packed_cache(tmp_path) -> None:
    """FastQwen4Engine and FastQwen4RollingEngine share one ZipfianPackedPLECache without duplication."""
    from types import SimpleNamespace
    import mlx.core as mx
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.ple import DiskBackedShardedEmbedding, NGramHasher
    from fast_qwen4.rolling import FastQwen4RollingEngine

    hasher = NGramHasher(vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=31, vocab_divisor=16)
    count = hasher.row_count
    w = mx.random.normal((count, 128)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
    mx.save_safetensors(
        str(tmp_path / "part-0.safetensors"),
        {
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": wq,
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales": sc,
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases": bi,
        },
    )
    with DiskBackedShardedEmbedding(tmp_path, hasher=hasher, use_mmap=True) as tbl:
        dummy_model = SimpleNamespace(
            ple_embeddings={1: tbl},
            config=SimpleNamespace(hidden_size=32, vocab_size=64, eos_id=0),
            sample_indices=None,
            active_vocab_size=64,
            close=lambda: None,
        )
        dummy_tok = SimpleNamespace(eos_token_id=0, endoftext_id=0, vocab_size=64)
        eng = FastQwen4Engine(model=dummy_model, tokenizer=dummy_tok, prefix_cache_mb=0)
        try:
            shared = eng._get_ple_packed_caches()
            assert 1 in shared
            rolling = FastQwen4RollingEngine(eng, b_slots=2, prefix_budget_bytes=0)
            assert rolling.ple_packed_caches[1] is shared[1]
        finally:
            eng.close()

