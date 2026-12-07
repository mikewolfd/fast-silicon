"""Parity & fallback tests for `fs-yuek` 4D zero-copy QSA block gather in `fast_qwen4.qsa`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache, Qwen4SparseAttention


def _make_qsa_layer() -> Qwen4SparseAttention:
    layer = Qwen4SparseAttention(
        hidden_size=2048,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
    )
    return layer


def _seed_cache_b1(layer: Qwen4SparseAttention, seq_len: int, cap: int, seed: int = 42) -> QSAKVCache:
    rng = np.random.default_rng(seed)
    cache = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
    )
    k = mx.array(rng.standard_normal((1, seq_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, seq_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik = mx.array(rng.standard_normal((1, seq_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    cache.append(k, v, ik, indexer=layer.indexer)
    mx.eval(cache.k_buf, cache.v_buf, cache.pooled_keys)
    return cache


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("rem", [0, 1, 2, 3])
def test_qsa_fast_b1_zero_copy_matches_stock_sparse_all_remainders(
    monkeypatch: pytest.MonkeyPatch, rem: int
) -> None:
    """Verify `_call_fast_b1` zero-copy `4d_blocks` matches stock `_sparse` at `L > 8192` across `L%4 in 0..3`."""
    layer = _make_qsa_layer()
    pre_len = 8192 + rem
    cap = 8224
    cache_fast = _seed_cache_b1(layer, pre_len, cap, seed=10 + rem)
    cache_ref = _seed_cache_b1(layer, pre_len, cap, seed=10 + rem)

    rng = np.random.default_rng(99 + rem)
    x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.3, dtype=mx.bfloat16)

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_fast = layer(x, cache=cache_fast, fast_b1=True)

    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    out_ref = layer(x, cache=cache_ref, fast_b1=True)

    mx.eval(out_fast, out_ref)
    diff = float(np.max(np.abs(np.array(out_fast.astype(mx.float32)) - np.array(out_ref.astype(mx.float32)))))
    assert diff <= 1.5e-2, f"fast_b1 zero-copy vs stock sparse diff {diff:.4e} at rem={rem}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_mtp_multi_step_and_multislot_zero_copy_matches_stock_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-step `t=3` decode on multi-slot `slot_id=1` with left padding matches stock `_sparse`."""
    layer = _make_qsa_layer()
    pre_len = 8195
    cap = 8256
    rng = np.random.default_rng(77)

    def _build_batch() -> BatchQSAKVCache:
        c = BatchQSAKVCache(
            2,
            cap,
            n_kv_heads=2,
            head_dim=256,
            index_head_dim=128,
            compress_ratio=4,
            dtype=mx.bfloat16,
        )
        c.reset_slots((0, 1), left_padding=[7, 7])
        k = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        v = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        ik = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        c.append(k, v, ik, indexer=layer.indexer, slot_ids=(1,))
        mx.eval(c.k_buf, c.v_buf, c.pooled_keys)
        return c

    rng_state = rng.bit_generator.state
    c_fast = _build_batch()
    rng.bit_generator.state = rng_state
    c_ref = _build_batch()

    # Test both exact=True t=3 MTP loop and t=1 fast_b1=False single-slot _run_sparse path.
    x3 = mx.array(rng.standard_normal((1, 3, 2048)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    x1 = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.3, dtype=mx.bfloat16)

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_fast_3 = layer(x3, cache=c_fast, slot_ids=(1,), fast_b1=False, exact=True)
    out_fast_1 = layer(x1, cache=c_fast, slot_ids=(1,), fast_b1=False, exact=False)

    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    out_ref_3 = layer(x3, cache=c_ref, slot_ids=(1,), fast_b1=False, exact=True)
    out_ref_1 = layer(x1, cache=c_ref, slot_ids=(1,), fast_b1=False, exact=False)

    mx.eval(out_fast_3, out_ref_3, out_fast_1, out_ref_1)
    diff_3 = float(np.max(np.abs(np.array(out_fast_3.astype(mx.float32)) - np.array(out_ref_3.astype(mx.float32)))))
    diff_1 = float(np.max(np.abs(np.array(out_fast_1.astype(mx.float32)) - np.array(out_ref_1.astype(mx.float32)))))
    assert diff_3 <= 1.5e-2, f"multi-slot exact=True t=3 zero-copy vs stock sparse diff {diff_3:.4e}"
    assert diff_1 <= 1.5e-2, f"multi-slot t=1 _run_sparse zero-copy vs stock sparse diff {diff_1:.4e}"


def test_qwen4_model_engine_and_cli_indexer_mode_plumbing_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `fs-f7zm` `indexer_mode` plumbing through `Qwen4LanguageModel.make_cache`, `FastQwen4Engine`, and CLI."""
    from types import SimpleNamespace

    from fast_qwen4 import cli as q4_cli
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel

    cfg = Qwen4Config(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hc_count=2,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=64,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[],
        max_position_embeddings=1024,
        eos_token_id=2,
    )
    model = Qwen4LanguageModel(cfg)

    # Default make_cache keeps bf16 indexer (0 extra state)
    c_def = model.make_cache(128)
    assert c_def.layers[1].indexer_mode == "bf16"
    assert c_def.layers[1]._indexer_32b is None

    # Opt-in rb2_112_32b and composed_jensen_32b wire cleanly through make_cache
    c_rb = model.make_cache(128, indexer_mode="rb2_112_32b")
    assert c_rb.layers[1].indexer_mode == "rb2_112_32b"
    assert c_rb.layers[1]._indexer_32b is not None
    assert c_rb.layers[1]._indexer_32b.mode == "rb2_112_32b"

    c_cj = model.make_cache(128, indexer_mode="composed_jensen_32b", indexer_jensen_beta=0.3)
    assert c_cj.layers[1].indexer_mode == "composed_jensen_32b"
    assert c_cj.layers[1]._indexer_32b is not None
    assert abs(c_cj.layers[1]._indexer_32b.jensen_beta - 0.3) < 1e-9

    # FastQwen4Engine validation + M-RoPE safety guard
    fake_tok = SimpleNamespace(
        eos_token_id=2,
        endoftext_id=1,
        mapped_vocab_size=256,
    )
    with pytest.raises(ValueError, match="indexer_mode must be"):
        FastQwen4Engine(model=model, tokenizer=fake_tok, indexer_mode="bogus")
    with pytest.raises(ValueError, match="indexer_jensen_beta"):
        FastQwen4Engine(model=model, tokenizer=fake_tok, indexer_mode="composed_jensen_32b", indexer_jensen_beta=-0.1)

    with FastQwen4Engine(
        model=model,
        tokenizer=fake_tok,
        indexer_mode="composed_jensen_32b",
        indexer_jensen_beta=0.25,
    ) as eng:
        c_txt = eng._make_b1_cache(128, mrope=False)
        assert c_txt.layers[1].indexer_mode == "composed_jensen_32b"
        assert c_txt.layers[1]._indexer_32b is not None
        # M-RoPE safely falls back to bf16 for 1D-positional composed_jensen_32b
        c_vlm = eng._make_b1_cache(128, mrope=True)
        assert c_vlm.layers[1].indexer_mode == "bf16"

    with FastQwen4Engine(
        model=model,
        tokenizer=fake_tok,
        indexer_mode="rb2_112_32b",
    ) as eng_rb:
        # Post-RoPE rb2_112_32b remains active on both text and M-RoPE
        assert eng_rb._make_b1_cache(128, mrope=False).layers[1].indexer_mode == "rb2_112_32b"
        assert eng_rb._make_b1_cache(128, mrope=True).layers[1].indexer_mode == "rb2_112_32b"

    # CLI flag wiring (--indexer-mode)
    seen_kwargs: list[dict] = []
    import fast_qwen4.engine as eng_mod

    monkeypatch.setattr(eng_mod, "FastQwen4Engine", lambda **kw: seen_kwargs.append(kw) or SimpleNamespace())
    parser = q4_cli.build_parser()
    args_def = parser.parse_args(["generate", "hi"])
    q4_cli._make_engine(args_def, profile="default")
    assert "indexer_mode" not in seen_kwargs[-1]
    args_rb = parser.parse_args(["generate", "--indexer-mode", "rb2_112_32b", "hi"])
    q4_cli._make_engine(args_rb, profile="default")
    assert seen_kwargs[-1]["indexer_mode"] == "rb2_112_32b"
