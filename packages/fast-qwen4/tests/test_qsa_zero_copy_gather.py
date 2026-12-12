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


def test_qsa_rolling_index_keys_ring_0ulp_parity_trim_snapshot_and_ram_cut_cpu() -> None:
    """Verify `fs-oxof` rolling-tail `index_keys` ring matches full buffer bit-for-bit and saves 320 MiB/slot @ 128K."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from fast_qwen4.qsa import Qwen4QSAIndexer

        rng = np.random.default_rng(20261207)
        indexer = Qwen4QSAIndexer(hidden_size=256, n_heads=4, head_dim=128, compress_ratio=4, block_topk=16)

        # 1. Exact 0.0 ULP parity vs legacy full buffer across B=1 and B=4 left-padded chunked appends
        for b_slots, pads in ((1, [0]), (4, [0, 3, 7, 1])):
            cap = 256
            ref = BatchQSAKVCache(b_slots, cap, left_padding=pads, index_tail_ring=None)
            ring = BatchQSAKVCache(b_slots, cap, left_padding=pads, index_tail_ring=32)
            assert ring.index_keys.shape == (b_slots, 32, 128)
            assert ref.index_keys.shape == (b_slots, cap, 128)
            ref.reset_slots(tuple(range(b_slots)), left_padding=pads)
            ring.reset_slots(tuple(range(b_slots)), left_padding=pads)

            for step_len in (19, 1, 2, 3, 41, 1, 7):
                k = mx.array(rng.standard_normal((b_slots, step_len, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
                v = mx.array(rng.standard_normal((b_slots, step_len, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
                ik = mx.array(rng.standard_normal((b_slots, step_len, 128)).astype(np.float32), dtype=mx.bfloat16)
                ref.append(k, v, ik, indexer=indexer)
                ring.append(k, v, ik, indexer=indexer)

            mx.eval(ref.pooled_keys, ring.pooled_keys)  # guard: allow-eval
            for s in range(b_slots):
                comp = ref.complete_counts[s]
                assert comp == ring.complete_counts[s]
                diff = float(
                    mx.max(
                        mx.abs(
                            ref.pooled_keys[s, :comp].astype(mx.float32)  # guard: allow-fp32
                            - ring.pooled_keys[s, :comp].astype(mx.float32)  # guard: allow-fp32
                        )
                    ).item()
                )
                assert diff == 0.0
                t_ref = ref.live_index_tail(s)
                t_ring = ring.live_index_tail(s)
                assert t_ref.shape == t_ring.shape
                if t_ref.size > 0:
                    assert float(mx.max(mx.abs(t_ref.astype(mx.float32) - t_ring.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32

            # Snapshot/restore round-trip preserves exact pooled_keys and live tail
            snap = ring.snapshot_slot(0)
            assert snap.index_keys.shape[1] <= 32
            ring2 = BatchQSAKVCache(b_slots, cap, left_padding=pads, index_tail_ring=32)
            ring2.reset_slots(tuple(range(b_slots)), left_padding=pads)
            ring2.restore_slot(0, snap, indexer=indexer)
            assert ring2.offsets[0] == ring.offsets[0]
            comp0 = ring.complete_counts[0]
            assert (
                float(
                    mx.max(
                        mx.abs(
                            ring2.pooled_keys[0, :comp0].astype(mx.float32)  # guard: allow-fp32
                            - ring.pooled_keys[0, :comp0].astype(mx.float32)  # guard: allow-fp32
                        )
                    ).item()
                )
                == 0.0
            )

        # 2. Trim across mod-4 boundaries + append_b1 (MTP draft rejection exactness)
        for trim_k in (1, 2, 3, 4, 7, 13):
            ref = QSAKVCache(256, index_tail_ring=None)
            ring = QSAKVCache(256, index_tail_ring=32)
            k0 = mx.array(rng.standard_normal((1, 67, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
            v0 = mx.array(rng.standard_normal((1, 67, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
            ik0 = mx.array(rng.standard_normal((1, 67, 128)).astype(np.float32), dtype=mx.bfloat16)
            ref.append(k0, v0, ik0, indexer=indexer)
            ring.append(k0, v0, ik0, indexer=indexer)
            ref.trim(trim_k)
            ring.trim(trim_k)
            for _ in range(9):
                k1 = mx.array(rng.standard_normal((1, 1, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
                v1 = mx.array(rng.standard_normal((1, 1, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
                ik1 = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32), dtype=mx.bfloat16)
                ref.append_b1(k1, v1, ik1, indexer)
                ring.append_b1(k1, v1, ik1, indexer)
            comp = ref.complete_counts[0]
            mx.eval(ref.pooled_keys, ring.pooled_keys)  # guard: allow-eval
            assert (
                float(
                    mx.max(
                        mx.abs(
                            ref.pooled_keys[0, :comp].astype(mx.float32)  # guard: allow-fp32
                            - ring.pooled_keys[0, :comp].astype(mx.float32)  # guard: allow-fp32
                        )
                    ).item()
                )
                == 0.0
            )

        # 3. Fail-loudly guard when trim rolls below retained tail ring floor
        guarded = QSAKVCache(256, index_tail_ring=16)
        k0 = mx.array(rng.standard_normal((1, 67, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
        v0 = mx.array(rng.standard_normal((1, 67, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
        ik0 = mx.array(rng.standard_normal((1, 67, 128)).astype(np.float32), dtype=mx.bfloat16)
        guarded.append(k0, v0, ik0, indexer=indexer)
        with pytest.raises(ValueError, match="index_tail_ring floor"):
            guarded.trim(20)

        # 4. 10-layer 128K index_keys RAM savings check (320 MiB -> 80 KiB per slot)
        c128k = BatchQSAKVCache(1, 131072, index_tail_ring=32)
        assert c128k.index_keys.nbytes == 32 * 128 * 2
        assert (131072 * 128 * 2 - c128k.index_keys.nbytes) * 10 > 319 * (1 << 20)
    finally:
        mx.set_default_device(prev)


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_batched_and_quantized_zero_copy_gather_matches_stock_sparse_metal(
    monkeypatch: pytest.MonkeyPatch, kv_mode: str
) -> None:
    """Verify `fs-gsl7` `B=2` batched + quantized (`BF16`/`Q8`/`Q4-QuaRot`) zero-copy QSA gather vs stock `_sparse`."""
    layer = _make_qsa_layer()
    cap = 8256
    rng = np.random.default_rng(321)

    def _build_cache() -> BatchQSAKVCache:
        c = BatchQSAKVCache(
            2,
            cap,
            n_kv_heads=2,
            head_dim=256,
            index_head_dim=128,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode=kv_mode,
            group_size=64,
        )
        c.reset_slots((0, 1), left_padding=[0, 7])
        k0 = mx.array(rng.standard_normal((1, 8195, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        v0 = mx.array(rng.standard_normal((1, 8195, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        ik0 = mx.array(rng.standard_normal((1, 8195, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        c.append(k0, v0, ik0, indexer=layer.indexer, slot_ids=(0,))
        k1 = mx.array(rng.standard_normal((1, 8194, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        v1 = mx.array(rng.standard_normal((1, 8194, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        ik1 = mx.array(rng.standard_normal((1, 8194, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        c.append(k1, v1, ik1, indexer=layer.indexer, slot_ids=(1,))
        return c

    st = rng.bit_generator.state
    c_fast = _build_cache()
    rng.bit_generator.state = st
    c_ref = _build_cache()

    x2 = mx.array(rng.standard_normal((2, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_fast = layer(x2, cache=c_fast, slot_ids=(1, 0), fast_b1=False)

    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    out_ref = layer(x2, cache=c_ref, slot_ids=(1, 0), fast_b1=False)

    mx.eval(out_fast, out_ref)  # guard: allow-eval
    diff = float(np.max(np.abs(np.array(out_fast.astype(mx.float32)) - np.array(out_ref.astype(mx.float32)))))  # guard: allow-fp32
    assert diff <= 2.0e-2, f"B=2 kv_mode={kv_mode} batched zero-copy vs stock sparse diff {diff:.4e}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["q8", "q4_quarot"])
@pytest.mark.parametrize("prefill_len", [128, 2052, 8195])
def test_qsa_fast_b1_quantized_kv_parity_metal(kv_mode: str, prefill_len: int) -> None:
    """Verify `fs-xlcz`: `Qwen4SparseAttention._can_fast_b1` + `append_b1` + `_call_fast_b1` match `fast_b1=False` on `q8`/`q4_quarot`."""
    layer = _make_qsa_layer()
    layer.pack(release_sources=False)
    rng = np.random.default_rng(707 + prefill_len)
    cap = prefill_len + 16
    k_pre = mx.array(rng.standard_normal((1, prefill_len, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, prefill_len, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik_pre = mx.array(rng.standard_normal((1, prefill_len, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    xs = [mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16) for _ in range(5)]

    c_ref = QSAKVCache(cap, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode=kv_mode, group_size=64, dtype=mx.bfloat16)
    c_b1 = QSAKVCache(cap, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode=kv_mode, group_size=64, dtype=mx.bfloat16)
    c_ref.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)
    c_b1.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)

    assert layer._can_fast_b1(xs[0], None, c_b1, None, None, None, None)
    for x in xs:
        y_ref = layer(x, cache=c_ref, fast_b1=False)
        y_b1 = layer(x, cache=c_b1, fast_b1=True)
        mx.eval(y_ref, y_b1)  # guard: allow-eval
        diff = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_b1.astype(mx.float32))).item())  # guard: allow-fp32
        assert diff <= 1.5e-2, f"fast_b1 kv_mode={kv_mode} L={prefill_len} diff {diff:.4e} > 1.5e-2"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qwen4_can_use_fast_b1_decode_accepts_quant_kv_and_int8_ef4_metal() -> None:
    """Verify `fs-xlcz`: `Qwen4LanguageModel.can_use_fast_b1_decode` accepts `q8`/`q4_quarot` + `int8_ef4` GDN."""
    from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel  # noqa: PLC0415

    cfg = Qwen4Config(
        vocab_size=256,
        hidden_size=2048,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=64,
        num_experts=8,
        num_experts_per_tok=8,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[],
        max_position_embeddings=512,
        eos_token_id=2,
    )
    import mlx.nn as nn  # noqa: PLC0415

    model = Qwen4LanguageModel(cfg)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=8)
    model.pack(release_sources=False)
    for gdn_mode in ("fp32", "int8_ef4"):
        for kv_mode in ("bf16", "q8", "q4_quarot"):
            c = model.make_cache(64, batch_size=1, gdn_state_mode=gdn_mode, kv_mode=kv_mode)
            assert model.can_use_fast_b1_decode(c), f"Expected fast_b1 enabled for gdn={gdn_mode}, kv={kv_mode}"
        c_b2 = model.make_cache(64, batch_size=2, gdn_state_mode=gdn_mode, kv_mode="q8")
        assert not model.can_use_fast_b1_decode(c_b2)


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["q8", "q4_quarot"])
@pytest.mark.parametrize(
    ("b_sz", "l_tot", "t_q", "pads", "slots"),
    [
        (1, 2052, 17, [0], (0,)),
        (1, 4099, 64, [0], (0,)),
        (2, 2304, 33, [3, 11], (1, 0)),
    ],
)
def test_qsa_quantized_indexed_prefill_parity_and_gate_order_metal(
    kv_mode: str,
    b_sz: int,
    l_tot: int,
    t_q: int,
    pads: list[int],
    slots: tuple[int, ...],
) -> None:
    """Verify `fs-efa0`: quantized `Q8`/`Q4-QuaRot` `indexed_prefill` matches `_sparse` across padded/multi-slot shapes."""
    from fast_qwen4._qsa_prefill import indexed_prefill  # noqa: PLC0415
    from fast_qwen4.qsa import QSASelection  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(1207 + l_tot + t_q + (4 if kv_mode == "q4_quarot" else 8))
    cap = l_tot + max(pads) + 16
    cache = BatchQSAKVCache(
        b_sz,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        group_size=64,
    )
    k_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    for s in range(b_sz):
        p = pads[s]
        cache._write_kv(cache.k_buf, (s, slice(p, p + l_tot)), k_raw[s])
        cache._write_kv(cache.v_buf, (s, slice(p, p + l_tot)), v_raw[s])
        cache.offsets[s] = p + l_tot

    q = mx.array(rng.standard_normal((b_sz, 16, t_q, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ends_list = []
    comp_list = []
    blocks_np = np.full((b_sz, t_q, 512), -1, dtype=np.int32)
    for bi, s in enumerate(slots):
        p = pads[s]
        end0 = p + l_tot - t_q + 1
        e_row = [end0 + ti for ti in range(t_q)]
        c_row = [max(e - p, 0) // 4 for e in e_row]
        ends_list.append(e_row)
        comp_list.append(c_row)
        for ti, c in enumerate(c_row):
            if c >= 512:
                blocks_np[bi, ti] = rng.choice(c, size=512, replace=False).astype(np.int32)
            else:
                blocks_np[bi, ti, :c] = np.arange(c, dtype=np.int32)
    ends_mx = mx.array(ends_list, dtype=mx.int32)
    comp_mx = mx.array(comp_list, dtype=mx.int32)
    pad_mx = mx.array([pads[s] for s in slots], dtype=mx.int32)
    key_len = max(pads[s] + l_tot for s in slots)
    sel = QSASelection(mx.array(blocks_np, dtype=mx.int32), comp_mx, ends_mx, pad_mx, 4, key_len)

    ref = layer._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, slots)
    cand = indexed_prefill(
        q,
        cache.k_buf,
        cache.v_buf,
        slots,
        ends_mx,
        pad_mx,
        layer.scale,
        sel,
        bits=cache.kv_bits,
        use_quarot=cache.use_quarot,
    )
    gate = mx.array(rng.standard_normal((b_sz, t_q, 4096)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    ref_g = ref * mx.sigmoid(gate)
    cand_g = cand * mx.sigmoid(gate)
    mx.eval(ref, cand, ref_g, cand_g)  # guard: allow-eval

    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - cand.astype(mx.float32))).item())  # guard: allow-fp32
    g_diff = float(mx.max(mx.abs(ref_g.astype(mx.float32) - cand_g.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff <= 1e-3, f"quant indexed_prefill kv_mode={kv_mode} diff={diff}"
    assert g_diff <= 1e-3, f"post-gate diff={g_diff} (inverse FWHT must precede sigmoid gate)"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_quantized_prefill_routes_through_indexed_prefill_and_keeps_mask_fallback_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `Qwen4SparseAttention.__call__` dispatches quantized sparse prefill to `indexed_prefill` (and falls back when masked)."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(4242)
    # Build cache already past block_topk=512 (2048 tokens)
    cache = QSAKVCache(2304, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="q4_quarot", group_size=64)
    k_pre = mx.array(rng.standard_normal((1, 2060, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, 2060, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik_pre = mx.array(rng.standard_normal((1, 2060, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    cache.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)

    calls: list[tuple[int | None, bool]] = []
    orig_ip = qsa_mod.indexed_prefill

    def _wrapped_ip(*args, **kwargs):
        calls.append((kwargs.get("bits"), bool(kwargs.get("use_quarot", False))))
        return orig_ip(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _wrapped_ip)
    x_chunk = mx.array(rng.standard_normal((1, 8, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    out = layer(x_chunk, cache=cache)
    mx.eval(out)  # guard: allow-eval
    assert calls == [(4, True)]

    # Explicit external boolean mask must cleanly fall back to `_sparse` (not `indexed_prefill`)
    calls.clear()
    ext_mask = mx.ones((1, 1, 4, cache.offset + 4), dtype=mx.bool_)
    x_m = mx.array(rng.standard_normal((1, 4, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    out_m = layer(x_m, mask=ext_mask, cache=cache)
    mx.eval(out_m)  # guard: allow-eval
    assert calls == []


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize(
    ("b_sz", "l_tot", "t_q", "pads", "slots"),
    [
        (1, 2052, 2, [0], (0,)),
        (1, 2055, 4, [0], (0,)),
        (1, 2057, 5, [0], (0,)),
        (1, 2060, 16, [0], (0,)),
        (1, 4099, 64, [0], (0,)),
        (1, 4101, 256, [0], (0,)),
        (2, 2307, 17, [3, 11], (1, 0)),
    ],
)
def test_qsa_gqa8_staged_indexed_prefill_parity_all_modes_and_splitk_metal(
    kv_mode: str,
    b_sz: int,
    l_tot: int,
    t_q: int,
    pads: list[int],
    slots: tuple[int, ...],
) -> None:
    """Verify `fs-appn`: GQA-8 TG-staged + Split-K `indexed_prefill` matches `_sparse` across BF16/Q8/Q4 and T=2..256."""
    from fast_qwen4._qsa_prefill import indexed_prefill  # noqa: PLC0415
    from fast_qwen4.qsa import QSASelection  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(7100 + l_tot + t_q + len(kv_mode))
    cap = l_tot + max(pads) + 16
    cache = BatchQSAKVCache(
        b_sz,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        group_size=64,
    )
    k_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    for s in range(b_sz):
        p = pads[s]
        cache._write_kv(cache.k_buf, (s, slice(p, p + l_tot)), k_raw[s])
        cache._write_kv(cache.v_buf, (s, slice(p, p + l_tot)), v_raw[s])
        cache.offsets[s] = p + l_tot

    q = mx.array(rng.standard_normal((b_sz, 16, t_q, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ends_list, comp_list = [], []
    blocks_np = np.full((b_sz, t_q, 512), -1, dtype=np.int32)
    for bi, s in enumerate(slots):
        p = pads[s]
        e_row = [p + l_tot - t_q + 1 + ti for ti in range(t_q)]
        c_row = [max(e - p, 0) // 4 for e in e_row]
        ends_list.append(e_row)
        comp_list.append(c_row)
        for ti, c in enumerate(c_row):
            if c >= 512:
                blocks_np[bi, ti] = rng.choice(c, size=512, replace=False).astype(np.int32)
            else:
                blocks_np[bi, ti, :c] = np.arange(c, dtype=np.int32)
    ends_mx = mx.array(ends_list, dtype=mx.int32)
    comp_mx = mx.array(comp_list, dtype=mx.int32)
    pad_mx = mx.array([pads[s] for s in slots], dtype=mx.int32)
    sel = QSASelection(mx.array(blocks_np, dtype=mx.int32), comp_mx, ends_mx, pad_mx, 4, max(pads) + l_tot)

    ref = layer._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, slots)
    cand = indexed_prefill(
        q,
        cache.k_buf,
        cache.v_buf,
        slots,
        ends_mx,
        pad_mx,
        layer.scale,
        sel,
        bits=cache.kv_bits if kv_mode != "bf16" else None,
        use_quarot=cache.use_quarot,
    )
    gate = mx.array(rng.standard_normal((b_sz, t_q, 4096)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    ref_g = ref * mx.sigmoid(gate)
    cand_g = cand * mx.sigmoid(gate)
    mx.eval(ref, cand, ref_g, cand_g)  # guard: allow-eval

    assert not bool(mx.any(mx.isnan(cand)).item())
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - cand.astype(mx.float32))).item())  # guard: allow-fp32
    g_diff = float(mx.max(mx.abs(ref_g.astype(mx.float32) - cand_g.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff <= 1e-3, f"GQA-8 indexed_prefill kv_mode={kv_mode} T={t_q} diff={diff}"
    assert g_diff <= 1e-3, f"GQA-8 post-gate kv_mode={kv_mode} T={t_q} diff={g_diff}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_gqa8_indexed_prefill_adversarial_sentinels_dense_and_fallback_metal(kv_mode: str) -> None:
    """Verify `fs-appn` adversarial edges: -1/all-masked sentinels, end==start, selection=None, T=0, FP16, GQA!=8, RATIO!=4."""
    from fast_qwen4._qsa_prefill import _kernel, _quant_kernel, indexed_prefill  # noqa: PLC0415
    from fast_qwen4.qsa import QSASelection  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(8811 + len(kv_mode))

    # 1. Negative sentinels (all -1 with 0 tail, partial -1) + empty end==start + crossing L=2048
    l_tot, t_q = 2500, 6
    cache = BatchQSAKVCache(
        1, l_tot + 16, n_kv_heads=2, head_dim=256, index_head_dim=128,
        compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, group_size=64,
    )
    k_raw = mx.array(rng.standard_normal((1, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    cache._write_kv(cache.k_buf, (0, slice(0, l_tot)), k_raw[0])
    cache._write_kv(cache.v_buf, (0, slice(0, l_tot)), v_raw[0])

    q = mx.array(rng.standard_normal((1, 16, t_q, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    # Row 0: all -1 & tail=0; Row 1: partial -1 & tail=3; Row 2: empty end==start; Row 3: dense complete<=512; Rows 4-5: normal sparse
    e_row = [2200, 2203, 0, 120, 2499, 2500]
    c_row = [e // 4 for e in e_row]
    blocks_np = np.full((1, t_q, 512), -1, dtype=np.int32)
    blocks_np[0, 1] = rng.choice(c_row[1], size=512, replace=False).astype(np.int32)
    blocks_np[0, 1, ::3] = -1
    blocks_np[0, 3, : c_row[3]] = np.arange(c_row[3], dtype=np.int32)
    blocks_np[0, 4] = rng.choice(c_row[4], size=512, replace=False).astype(np.int32)
    blocks_np[0, 5] = rng.choice(c_row[5], size=512, replace=False).astype(np.int32)

    ends_mx = mx.array([e_row], dtype=mx.int32)
    comp_mx = mx.array([c_row], dtype=mx.int32)
    pad_mx = mx.array([0], dtype=mx.int32)
    sel = QSASelection(mx.array(blocks_np, dtype=mx.int32), comp_mx, ends_mx, pad_mx, 4, l_tot)

    ref = layer._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, (0,))
    cand = indexed_prefill(
        q, cache.k_buf, cache.v_buf, (0,), ends_mx, pad_mx, layer.scale, sel,
        bits=cache.kv_bits if kv_mode != "bf16" else None, use_quarot=cache.use_quarot,
    )
    mx.eval(ref, cand)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(cand)).item())
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - cand.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff <= 1e-3, f"adversarial sentinels kv_mode={kv_mode} diff={diff}"

    # 2. Dense selection=None vs legacy fallback kernel
    ends_d = mx.array([[50, 100, 150, 200, 250, 300]], dtype=mx.int32)
    cand_d = indexed_prefill(
        q, cache.k_buf, cache.v_buf, (0,), ends_d, pad_mx, layer.scale, None,
        bits=cache.kv_bits if kv_mode != "bf16" else None, use_quarot=cache.use_quarot,
    )
    if kv_mode == "bf16":
        ref_d = _kernel()(
            inputs=[mx.contiguous(q), cache.k_buf, cache.v_buf, mx.array([0], dtype=mx.int32), ends_d, pad_mx, mx.array([0], dtype=mx.int32), mx.array([layer.scale], dtype=mx.float32)],  # guard: allow-fp32
            template=[("T", q.dtype), ("SPARSE", False), ("RATIO", 1), ("TOPK", 1)],
            grid=(1024, t_q, 16), threadgroup=(1024, 1, 1), output_shapes=[(1, t_q, 4096)], output_dtypes=[q.dtype],
        )[0]
    else:
        from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415
        q_in = get_hadamard_bank(256).transform(q, inverse=False) if cache.use_quarot else q
        ref_d = _quant_kernel(cache.kv_bits)(
            inputs=[mx.contiguous(q_in), cache.k_buf[0], cache.k_buf[1], cache.k_buf[2], cache.v_buf[0], cache.v_buf[1], cache.v_buf[2], mx.array([0], dtype=mx.int32), ends_d, pad_mx, mx.array([0], dtype=mx.int32), mx.array([layer.scale], dtype=mx.float32)],  # guard: allow-fp32
            template=[("T", q.dtype), ("SPARSE", False), ("RATIO", 1), ("TOPK", 1)],
            grid=(1024, t_q, 16), threadgroup=(1024, 1, 1), output_shapes=[(1, t_q, 4096)], output_dtypes=[q.dtype],
        )[0]
        if cache.use_quarot:
            ref_d = get_hadamard_bank(256).transform(ref_d.reshape(1, t_q, 16, 256), inverse=True).reshape(1, t_q, 4096)
    mx.eval(ref_d, cand_d)  # guard: allow-eval
    diff_d = float(mx.max(mx.abs(ref_d.astype(mx.float32) - cand_d.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff_d <= 1e-3, f"selection=None kv_mode={kv_mode} diff={diff_d}"

    # 3. Degenerate T=0 returns empty cleanly without Metal crash
    q_empty = mx.zeros((1, 16, 0, 256), dtype=mx.bfloat16)
    out_empty = indexed_prefill(
        q_empty, cache.k_buf, cache.v_buf, (0,), mx.zeros((1, 0), dtype=mx.int32), pad_mx, layer.scale, None,
        bits=cache.kv_bits if kv_mode != "bf16" else None, use_quarot=cache.use_quarot,
    )
    assert out_empty.shape == (1, 0, 4096)

    # 4. General fallback for non-GQA-8 (H_q=8, H_kv=2 -> GQA=4) and non-RATIO-4 (ratio=2)
    q_gqa4 = q[:, :8, :4, :]
    ends_4 = mx.array([[2497, 2498, 2499, 2500]], dtype=mx.int32)
    out_gqa4 = indexed_prefill(
        q_gqa4, cache.k_buf, cache.v_buf, (0,), ends_4, pad_mx, layer.scale, None,
        bits=cache.kv_bits if kv_mode != "bf16" else None, use_quarot=cache.use_quarot,
    )
    mx.eval(out_gqa4)  # guard: allow-eval
    assert out_gqa4.shape == (1, 4, 8 * 256)
    assert not bool(mx.any(mx.isnan(out_gqa4)).item())


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize(("kv_mode", "bf16_window"), [
    ("bf16", None), ("q8", None), ("q4_quarot", False), ("q4_quarot", None),
])
@pytest.mark.parametrize(("seq_len", "t_q"), [(2052, 2), (2055, 5), (4096, 4)])
def test_qsa_exact_mtp_verify_routes_to_single_indexed_prefill_with_parity_metal(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    bf16_window: bool | None,
    seq_len: int,
    t_q: int,
) -> None:
    """Check fused and mixed-window verification against exact token-by-token output."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)

    rng = np.random.default_rng(20261209 + seq_len + t_q + len(kv_mode))
    cap = seq_len + t_q + 16
    k_pre = mx.array(rng.standard_normal((1, seq_len, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, seq_len, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik_pre = mx.array(rng.standard_normal((1, seq_len, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    c_batched = QSAKVCache(cap, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode=kv_mode, group_size=64, bf16_window=bf16_window)
    c_seq = QSAKVCache(cap, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode=kv_mode, group_size=64, bf16_window=bf16_window)
    c_batched.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)
    c_seq.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)
    mx.eval(c_batched.k_buf, c_batched.v_buf, c_seq.k_buf, c_seq.v_buf)  # guard: allow-eval

    x_verify = mx.array(rng.standard_normal((1, t_q, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    mx.eval(x_verify)  # guard: allow-eval

    # Sequential T=1 exact oracle (1 token at a time)
    seq_outs = [
        layer(x_verify[:, j : j + 1, :], cache=c_seq, exact=True)
        for j in range(t_q)
    ]
    out_ref = mx.concatenate(seq_outs, axis=1)

    ip_calls: list[tuple[int | None, bool, tuple[int, ...]]] = []
    orig_ip = qsa_mod.indexed_prefill

    def _spy_ip(q_arg, *args, **kwargs):
        ip_calls.append((kwargs.get("bits"), bool(kwargs.get("use_quarot", False)), tuple(q_arg.shape)))
        return orig_ip(q_arg, *args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    layer.indexer.sparse_select_calls = 0
    out_cand = layer(x_verify, cache=c_batched, exact=True)
    mx.eval(out_ref, out_cand)  # guard: allow-eval

    expected_bits = None if kv_mode == "bf16" else (4 if kv_mode == "q4_quarot" else 8)
    if kv_mode == "q4_quarot" and bf16_window is None:
        # The default cache retains BF16 sink and recent tokens. Its mixed banks
        # require one selection per token to include those higher precision rows.
        assert c_batched.has_bf16_window
        assert ip_calls == []
        assert int(layer.indexer.sparse_select_calls) == t_q
    else:
        assert ip_calls == [(expected_bits, kv_mode == "q4_quarot", (1, 16, t_q, 256))]
        assert int(layer.indexer.sparse_select_calls) == 1
    assert c_batched.offsets == c_seq.offsets
    assert not bool(mx.any(mx.isnan(out_cand)).item())
    diff = float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_cand.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff <= 3e-4, f"fs-zswe exact MTP verify kv_mode={kv_mode} L={seq_len} T={t_q} diff={diff:.4e}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_exact_mtp_verify_32b_mrope_multislot_and_fallbacks_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-zswe`: 32B indexer + 3D M-RoPE + multi-slot dispatch, and clean serial fallbacks."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)
    rng = np.random.default_rng(7788)

    ip_calls = 0
    orig_ip = qsa_mod.indexed_prefill

    def _count_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _count_ip)

    # 1. 32B indexer (`rb2_112_32b`) + multi-slot `slot_ids=(1,), left_pad=0` hits batched Part A
    c32 = BatchQSAKVCache(
        2, 2120, n_kv_heads=2, head_dim=256, index_head_dim=128,
        kv_mode="q4_quarot", group_size=64, bf16_window=False, indexer_mode="rb2_112_32b",
    )
    k_pre = mx.array(rng.standard_normal((1, 2060, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, 2060, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik_pre = mx.array(rng.standard_normal((1, 2060, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    c32.append(k_pre, v_pre, ik_pre, indexer=layer.indexer, slot_ids=(1,))
    x4 = mx.array(rng.standard_normal((1, 4, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ip_calls = 0
    layer.indexer.sparse_select_calls = 0
    y32 = layer(x4, cache=c32, slot_ids=(1,), exact=True)
    mx.eval(y32)  # guard: allow-eval
    assert ip_calls == 1 and int(layer.indexer.sparse_select_calls) == 1
    assert not bool(mx.any(mx.isnan(y32)).item())

    # 2. 3D M-RoPE position_ids in sparse regime hits batched Part A
    c_mr = QSAKVCache(2120, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_mr.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)
    p_base = np.arange(2060, 2064, dtype=np.int32)
    pos3d = mx.array(np.stack([p_base, p_base + 1, p_base + 2], axis=0)[:, None, :], dtype=mx.int32)
    ip_calls = 0
    y_mr = layer(x4, cache=c_mr, position_ids=pos3d, exact=True)
    mx.eval(y_mr)  # guard: allow-eval
    assert ip_calls == 1 and not bool(mx.any(mx.isnan(y_mr)).item())

    # 3. Crossing L=2048 boundary (`comp_0 == 512 <= block_topk`, `comp_end == 513`) falls back cleanly (0 ip_calls)
    c_cross = QSAKVCache(2120, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="q4_quarot", group_size=64, bf16_window=False)
    c_cross.append(k_pre[:, :2049], v_pre[:, :2049], ik_pre[:, :2049], indexer=layer.indexer)
    x5 = mx.array(rng.standard_normal((1, 5, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ip_calls = 0
    y_cross = layer(x5, cache=c_cross, exact=True)
    mx.eval(y_cross)  # guard: allow-eval
    assert ip_calls == 0

    # 4. Dense regime (`comp_end <= block_topk`, L=128) stays on exact serial loop (Part B killed)
    c_dense = QSAKVCache(256, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_dense.append(k_pre[:, :128], v_pre[:, :128], ik_pre[:, :128], indexer=layer.indexer)
    ip_calls = 0
    y_dense = layer(x4, cache=c_dense, exact=True)
    mx.eval(y_dense)  # guard: allow-eval
    assert ip_calls == 0

    # 5. External mask falls back cleanly (0 ip_calls)
    ext_m = mx.ones((1, 1, 4, c_mr.offset + 4), dtype=mx.bool_)
    ip_calls = 0
    y_m = layer(x4, mask=ext_m, cache=c_mr, exact=True)
    mx.eval(y_m)  # guard: allow-eval
    assert ip_calls == 0

    # 6. Left-padded slot (`slot_pad > 0`) falls back cleanly (0 ip_calls)
    c_pad = QSAKVCache(2120, n_kv_heads=2, head_dim=256, index_head_dim=128, left_padding=7, kv_mode="bf16")
    c_pad.append(k_pre, v_pre, ik_pre, indexer=layer.indexer)
    ip_calls = 0
    y_pad = layer(x4, cache=c_pad, exact=True)
    mx.eval(y_pad)  # guard: allow-eval
    assert ip_calls == 0

    # 7. Non-GQA-8 shape falls back cleanly (0 ip_calls)
    layer_gqa4 = Qwen4SparseAttention(
        hidden_size=512, n_heads=8, n_kv_heads=2, head_dim=256,
        index_heads=4, index_head_dim=128, compress_ratio=4, block_topk=512,
    )
    layer_gqa4.set_dtype(mx.bfloat16)
    c_g4 = QSAKVCache(2120, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_g4.append(k_pre, v_pre, ik_pre, indexer=layer_gqa4.indexer)
    x4_512 = mx.array(rng.standard_normal((1, 4, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ip_calls = 0
    y_g4 = layer_gqa4(x4_512, cache=c_g4, exact=True)
    mx.eval(y_g4)  # guard: allow-eval
    assert ip_calls == 0


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("pre_len", [2559, 2560, 2561, 2562, 4095, 6143, 8191])
def test_qsa_fast_b1_bf16_2k_to_8k_routes_zero_copy_with_parity_metal(
    monkeypatch: pytest.MonkeyPatch,
    pre_len: int,
) -> None:
    """Verify `fs-lwg0` Part B: `_call_fast_b1` routes 2K < L <= 8K bf16 decode to zero-copy 4D block gather."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)
    cap = pre_len + 16
    c_fast = _seed_cache_b1(layer, pre_len, cap, seed=5500 + pre_len)
    c_ref = _seed_cache_b1(layer, pre_len, cap, seed=5500 + pre_len)

    rng = np.random.default_rng(6600 + pre_len)
    x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    sg_calls = 0
    md_calls = 0
    orig_sg = qsa_mod.sparse_gather_sdpa_4d_th_qsa_blocks_metal
    orig_md = layer._masked_dense

    def _spy_sg(*args, **kwargs):
        nonlocal sg_calls
        sg_calls += 1
        return orig_sg(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_metal", _spy_sg)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_fast = layer(x, cache=c_fast, fast_b1=True)
    mx.eval(out_fast)  # guard: allow-eval
    assert sg_calls == 1 and md_calls == 0

    # Opt-out env cleanly falls back to `_masked_dense` for L <= 8192
    sg_calls = 0
    md_calls = 0
    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    out_ref = layer(x, cache=c_ref, fast_b1=True)
    mx.eval(out_ref)  # guard: allow-eval
    assert sg_calls == 0 and md_calls == 1

    assert not bool(mx.any(mx.isnan(out_fast)).item())
    diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff <= 3e-4, f"fs-lwg0 Part B fast_b1 L={pre_len + 1} diff {diff:.4e} > 3e-4"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_fast_b1_bf16_dense_2048_stays_untouched_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-lwg0` Part B leaves dense L <= 2048 (`complete <= block_topk`) strictly on dense SDPA."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)
    c_dense = _seed_cache_b1(layer, 2047, 2064, seed=5599)
    rng = np.random.default_rng(6699)
    x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    sg_calls = 0
    md_calls = 0
    orig_sg = qsa_mod.sparse_gather_sdpa_4d_th_qsa_blocks_metal
    orig_md = layer._masked_dense

    def _spy_sg(*args, **kwargs):
        nonlocal sg_calls
        sg_calls += 1
        return orig_sg(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_metal", _spy_sg)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)
    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)

    out = layer(x, cache=c_dense, fast_b1=True)
    mx.eval(out)  # guard: allow-eval
    assert sg_calls == 0 and md_calls == 0
    assert not bool(mx.any(mx.isnan(out)).item())


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("end_len", [2560, 4096, 8192])
@pytest.mark.parametrize("t_q", [2, 5, 16])
def test_qsa_small_t_bf16_2k_to_8k_routes_indexed_prefill_with_parity_metal(
    monkeypatch: pytest.MonkeyPatch,
    end_len: int,
    t_q: int,
) -> None:
    """Verify `fs-h7eq`: B=1 bf16 small-T (2<=T<=16) append on 2K<L<=8K routes to `indexed_prefill` with <=2e-4 parity."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    assert qsa_mod._BF16_SMALL_T_SPARSE_MAX_T == 16
    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)

    pre_len = end_len - t_q
    cap = end_len + 16
    c_sparse = _seed_cache_b1(layer, pre_len, cap, seed=7100 + end_len + t_q)
    c_oracle = _seed_cache_b1(layer, pre_len, cap, seed=7100 + end_len + t_q)

    rng = np.random.default_rng(7200 + end_len + t_q)
    x = mx.array(rng.standard_normal((1, t_q, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    ip_calls = 0
    md_calls = 0
    orig_ip = qsa_mod.indexed_prefill
    orig_md = layer._masked_dense

    def _spy_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)

    out_sparse = layer(x, cache=c_sparse, exact=False)
    mx.eval(out_sparse)  # guard: allow-eval
    assert ip_calls == 1 and md_calls == 0

    # Oracle: force `_masked_dense` by disabling both small-T and MMA sparse gates
    ip_calls = 0
    md_calls = 0
    monkeypatch.setattr(qsa_mod, "_BF16_SMALL_T_SPARSE_MAX_T", 0)
    monkeypatch.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
    out_oracle = layer(x, cache=c_oracle, exact=False)
    mx.eval(out_oracle)  # guard: allow-eval
    assert ip_calls == 0 and md_calls == 1

    assert not bool(mx.any(mx.isnan(out_sparse)).item())
    diff = float(
        mx.max(mx.abs(out_sparse.astype(mx.float32) - out_oracle.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert diff <= 2e-4, f"fs-h7eq L={end_len} T={t_q} diff={diff:.4e} > 2e-4"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_small_t_bf16_ragged_crossing_causal_32b_and_slot1_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-h7eq`: ragged L%4!=0, 2048-crossing, mask='causal', 32B indexer, and slot_id=1 parity."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)

    ip_calls = 0
    md_calls = 0
    orig_ip = qsa_mod.indexed_prefill
    orig_md = layer._masked_dense

    def _spy_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)

    # 1. Ragged L%4 in {1, 2, 3} + crossing L=2048 (`start=2044, T=16 -> end=2060`) + mask="causal"
    cases = [
        (2561, 5, None),
        (2562, 5, None),
        (2563, 5, None),
        (4097, 16, "causal"),
        (8191, 2, "causal"),
        (2060, 16, None),
    ]
    for idx, (end_len, t_q, mask_arg) in enumerate(cases):
        pre_len = end_len - t_q
        cap = end_len + 16
        c_sparse = _seed_cache_b1(layer, pre_len, cap, seed=7300 + idx)
        c_oracle = _seed_cache_b1(layer, pre_len, cap, seed=7300 + idx)
        rng = np.random.default_rng(7400 + idx)
        x = mx.array(rng.standard_normal((1, t_q, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

        ip_calls = 0
        md_calls = 0
        out_sparse = layer(x, mask=mask_arg, cache=c_sparse, exact=False)
        mx.eval(out_sparse)  # guard: allow-eval
        assert ip_calls == 1 and md_calls == 0, f"expected sparse for L={end_len} T={t_q} mask={mask_arg}"

        ip_calls = 0
        md_calls = 0
        with monkeypatch.context() as mp:
            mp.setattr(qsa_mod, "_BF16_SMALL_T_SPARSE_MAX_T", 0)
            mp.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
            out_oracle = layer(x, mask=mask_arg, cache=c_oracle, exact=False)
            mx.eval(out_oracle)  # guard: allow-eval
        assert ip_calls == 0 and md_calls == 1

        assert not bool(mx.any(mx.isnan(out_sparse)).item())
        diff = float(
            mx.max(mx.abs(out_sparse.astype(mx.float32) - out_oracle.astype(mx.float32))).item()  # guard: allow-fp32
        )
        assert diff <= 2e-4, f"fs-h7eq L={end_len} T={t_q} mask={mask_arg} diff={diff:.4e} > 2e-4"

    # 2. 32B indexer (`rb2_112_32b`) + multi-slot B=1 (`slot_ids=(1,)`, unpadded)
    rng = np.random.default_rng(7500)
    pre_len = 4091
    k_pre = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik_pre = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    x5 = mx.array(rng.standard_normal((1, 5, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    c32_s = BatchQSAKVCache(
        2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128,
        kv_mode="bf16", indexer_mode="rb2_112_32b",
    )
    c32_o = BatchQSAKVCache(
        2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128,
        kv_mode="bf16", indexer_mode="rb2_112_32b",
    )
    c32_s.append(k_pre, v_pre, ik_pre, indexer=layer.indexer, slot_ids=(1,))
    c32_o.append(k_pre, v_pre, ik_pre, indexer=layer.indexer, slot_ids=(1,))
    mx.eval(c32_s.k_buf, c32_s.v_buf, c32_o.k_buf, c32_o.v_buf)  # guard: allow-eval

    ip_calls = 0
    md_calls = 0
    out32_s = layer(x5, cache=c32_s, slot_ids=(1,), exact=False)
    mx.eval(out32_s)  # guard: allow-eval
    assert ip_calls == 1 and md_calls == 0

    ip_calls = 0
    md_calls = 0
    with monkeypatch.context() as mp:
        mp.setattr(qsa_mod, "_BF16_SMALL_T_SPARSE_MAX_T", 0)
        mp.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
        out32_o = layer(x5, cache=c32_o, slot_ids=(1,), exact=False)
        mx.eval(out32_o)  # guard: allow-eval
    assert ip_calls == 0 and md_calls == 1
    assert not bool(mx.any(mx.isnan(out32_s)).item())
    diff32 = float(
        mx.max(mx.abs(out32_s.astype(mx.float32) - out32_o.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert diff32 <= 2e-4, f"fs-h7eq 32b slot=1 diff={diff32:.4e} > 2e-4"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_small_t_bf16_guards_large_t_dense_exact_quant_and_b2_padded_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-h7eq` boundary guards: T>16, T=1, L<=2048, exact=True, masks, non-GQA-8, quant KV, and B=2/padded."""
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)
    rng = np.random.default_rng(7600)

    ip_calls = 0
    md_calls = 0
    orig_ip = qsa_mod.indexed_prefill
    orig_md = layer._masked_dense

    def _spy_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)

    # 1. T in {24, 64} below MMA cutoff (`L < 3072`: L=2560, L=3071) must stay on `_masked_dense`
    for end_short in (2560, 3071):
        for t_large in (24, 64):
            c_l = _seed_cache_b1(layer, end_short - t_large, end_short + 32, seed=7610 + end_short + t_large)
            x_l = mx.array(rng.standard_normal((1, t_large, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
            ip_calls = 0
            md_calls = 0
            out_l = layer(x_l, cache=c_l, exact=False)
            mx.eval(out_l)  # guard: allow-eval
            assert md_calls == 1 and ip_calls == 0
            assert not bool(mx.any(mx.isnan(out_l)).item())

    # 2. T=1 (fast_b1=False) at L=4096 stays on `_masked_dense`
    c_t1 = _seed_cache_b1(layer, 4095, 4128, seed=7620)
    x1 = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ip_calls = 0
    md_calls = 0
    out_t1 = layer(x1, cache=c_t1, fast_b1=False, exact=False)
    mx.eval(out_t1)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_t1)).item())

    # 3. L=2048 with T=5 (`pre_len=2043 -> end=2048`, `comp=512 <= block_topk`) stays strictly dense
    c_dense = _seed_cache_b1(layer, 2043, 2064, seed=7630)
    x5 = mx.array(rng.standard_normal((1, 5, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ip_calls = 0
    md_calls = 0
    layer.indexer.sparse_select_calls = 0
    out_dense = layer(x5, cache=c_dense, exact=False)
    mx.eval(out_dense)  # guard: allow-eval
    assert ip_calls == 0 and md_calls == 0 and int(layer.indexer.sparse_select_calls) == 0
    assert not bool(mx.any(mx.isnan(out_dense)).item())

    # 4. exact=True with T=5, L=4096:
    #    (a) `_run_sparse` reached via ragged valid_lengths=[4] -> `not exact` keeps `_masked_dense`
    c_ex_rag = _seed_cache_b1(layer, 4091, 4128, seed=7640)
    ip_calls = 0
    md_calls = 0
    out_ex_rag = layer(x5, cache=c_ex_rag, valid_lengths=[4], exact=True)
    mx.eval(out_ex_rag)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_ex_rag)).item())

    #    (b) L2065 exact serial path (`left_padding=7`) -> keeps `_masked_dense` per token
    c_ex_pad = QSAKVCache(4128, n_kv_heads=2, head_dim=256, index_head_dim=128, left_padding=7, kv_mode="bf16")
    k_p = mx.array(rng.standard_normal((1, 4091, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_p = mx.array(rng.standard_normal((1, 4091, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik_p = mx.array(rng.standard_normal((1, 4091, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    c_ex_pad.append(k_p, v_p, ik_p, indexer=layer.indexer)
    ip_calls = 0
    md_calls = 0
    out_ex_pad = layer(x5, cache=c_ex_pad, exact=True)
    mx.eval(out_ex_pad)  # guard: allow-eval
    assert md_calls == 5 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_ex_pad)).item())

    #    (c) `fs-zswe` unpadded B=1 exact=True verify path remains undisturbed (`ip_calls == 1`)
    c_ex_zswe = _seed_cache_b1(layer, 4091, 4128, seed=7641)
    ip_calls = 0
    md_calls = 0
    out_ex_zswe = layer(x5, cache=c_ex_zswe, exact=True)
    mx.eval(out_ex_zswe)  # guard: allow-eval
    assert ip_calls == 1 and md_calls == 0
    assert not bool(mx.any(mx.isnan(out_ex_zswe)).item())

    # 5. Explicit tensor mask + B=1 padded (`left_padding=7`) stay on `_masked_dense`
    c_mask = _seed_cache_b1(layer, 4091, 4128, seed=7650)
    ext_m = mx.ones((1, 1, 5, 4096), dtype=mx.bool_)
    ip_calls = 0
    md_calls = 0
    out_mask = layer(x5, mask=ext_m, cache=c_mask, exact=False)
    mx.eval(out_mask)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_mask)).item())

    ip_calls = 0
    md_calls = 0
    out_b1_pad = layer(x5, cache=c_ex_pad, exact=False)
    mx.eval(out_b1_pad)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_b1_pad)).item())

    # 6. Non-GQA-8 (GQA=4) stays on `_masked_dense`
    layer_g4 = Qwen4SparseAttention(
        hidden_size=512, n_heads=8, n_kv_heads=2, head_dim=256,
        index_heads=4, index_head_dim=128, compress_ratio=4, block_topk=512,
    )
    layer_g4.set_dtype(mx.bfloat16)
    md_g4 = 0
    orig_md_g4 = layer_g4._masked_dense

    def _spy_md_g4(*args, **kwargs):
        nonlocal md_g4
        md_g4 += 1
        return orig_md_g4(*args, **kwargs)

    monkeypatch.setattr(layer_g4, "_masked_dense", _spy_md_g4)
    c_g4 = QSAKVCache(4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_g4.append(k_p, v_p, ik_p, indexer=layer_g4.indexer)
    x5_512 = mx.array(rng.standard_normal((1, 5, 512)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ip_calls = 0
    out_g4 = layer_g4(x5_512, cache=c_g4, exact=False)
    mx.eval(out_g4)  # guard: allow-eval
    assert md_g4 == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_g4)).item())

    # 7. Quantized KV (`q8` and `q4_quarot`) at T=5, L=4096 continues cleanly via `indexed_prefill`
    for qmode in ("q8", "q4_quarot"):
        c_q = QSAKVCache(
            4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode=qmode, group_size=64,
        )
        c_q.append(k_p, v_p, ik_p, indexer=layer.indexer)
        mx.eval(c_q.k_buf, c_q.v_buf)  # guard: allow-eval
        ip_calls = 0
        md_calls = 0
        out_q = layer(x5, cache=c_q, exact=False)
        mx.eval(out_q)  # guard: allow-eval
        assert ip_calls == 1 and md_calls == 0
        assert not bool(mx.any(mx.isnan(out_q)).item())

    # 8. B=2 padded (`slots=(1, 0), left_padding=[3, 11]`) stays strictly on `_masked_dense` with zero breakage
    c_b2 = BatchQSAKVCache(
        2, 4160, n_kv_heads=2, head_dim=256, index_head_dim=128,
        left_padding=[3, 11], kv_mode="bf16",
    )
    k_b2 = mx.array(rng.standard_normal((2, 4091, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_b2 = mx.array(rng.standard_normal((2, 4091, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik_b2 = mx.array(rng.standard_normal((2, 4091, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    c_b2.append(k_b2, v_b2, ik_b2, indexer=layer.indexer, slot_ids=(0, 1))
    mx.eval(c_b2.k_buf, c_b2.v_buf)  # guard: allow-eval
    x_b2 = mx.array(rng.standard_normal((2, 5, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ip_calls = 0
    md_calls = 0
    out_b2 = layer(x_b2, cache=c_b2, slot_ids=(1, 0), exact=False)
    mx.eval(out_b2)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0
    assert not bool(mx.any(mx.isnan(out_b2)).item())


def test_qsa_gqa8_mma_source_and_dispatch_config_cpu() -> None:
    """Verify `fs-nje0` / `fs-gty4` MMA source codegen invariants and dispatch thresholds on pure CPU."""
    from fast_qwen4 import _qsa_prefill as qsa_pf  # noqa: PLC0415

    assert qsa_pf._GQA8_MMA_MIN_BT == 16
    assert qsa_pf._GQA8_MMA_NSG_BY_BITS == {16: 4, 8: 4, 4: 2}
    for n_sg in (2, 4):
        for bits in (16, 8, 4):
            src, in_names = qsa_pf._gqa8_mma_source(bits, n_sg)
            assert f"threadgroup float Sw[2][{n_sg}][4][32];" in src
            assert "simdgroup_multiply_accumulate" in src
            assert len(in_names) == (8 if bits == 16 else 12)
            if bits == 8:
                assert "kw_u8" in src and "vw_u8_2" in src
            for line in src.splitlines():
                if "#pragma" in line:
                    assert line.lstrip().startswith("#pragma"), f"inline pragma not at line start: {line}"
    with pytest.raises(ValueError, match="bits"):
        qsa_pf._gqa8_mma_source(2, 4)
    with pytest.raises(ValueError, match="n_sg"):
        qsa_pf._gqa8_mma_source(4, 8)


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize(
    ("b_sz", "l_tot", "t_q", "pads", "slots"),
    [
        (1, 2080, 16, [0], (0,)),
        (1, 3072, 24, [0], (0,)),
        (1, 2080, 32, [0], (0,)),
        (1, 4099, 64, [0], (0,)),
        (1, 4101, 128, [0], (0,)),
        (2, 2307, 8, [3, 11], (1, 0)),
        (2, 2307, 17, [3, 11], (1, 0)),
    ],
)
def test_qsa_gqa8_mma_prefill_dispatch_and_parity_metal(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    b_sz: int,
    l_tot: int,
    t_q: int,
    pads: list[int],
    slots: tuple[int, ...],
) -> None:
    """Verify `fs-nje0` / `fs-gty4`: `b*t >= 16` routes to `_gqa8_mma_kernel` and matches Part A + `_sparse` within <=2.5e-4."""
    from fast_qwen4 import _qsa_prefill as qsa_pf  # noqa: PLC0415
    from fast_qwen4.qsa import QSASelection  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(9400 + l_tot + t_q + len(kv_mode))
    cap = l_tot + max(pads) + 16
    cache = BatchQSAKVCache(
        b_sz,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        group_size=64,
    )
    k_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((b_sz, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    for s in range(b_sz):
        p = pads[s]
        cache._write_kv(cache.k_buf, (s, slice(p, p + l_tot)), k_raw[s])
        cache._write_kv(cache.v_buf, (s, slice(p, p + l_tot)), v_raw[s])
        cache.offsets[s] = p + l_tot

    q = mx.array(rng.standard_normal((b_sz, 16, t_q, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ends_list, comp_list = [], []
    blocks_np = np.full((b_sz, t_q, 512), -1, dtype=np.int32)
    for bi, s in enumerate(slots):
        p = pads[s]
        e_row = [p + l_tot - t_q + 1 + ti for ti in range(t_q)]
        c_row = [max(e - p, 0) // 4 for e in e_row]
        ends_list.append(e_row)
        comp_list.append(c_row)
        for ti, c in enumerate(c_row):
            if c >= 512:
                blocks_np[bi, ti] = rng.choice(c, size=512, replace=False).astype(np.int32)
            else:
                blocks_np[bi, ti, :c] = np.arange(c, dtype=np.int32)
    ends_mx = mx.array(ends_list, dtype=mx.int32)
    comp_mx = mx.array(comp_list, dtype=mx.int32)
    pad_mx = mx.array([pads[s] for s in slots], dtype=mx.int32)
    sel = QSASelection(mx.array(blocks_np, dtype=mx.int32), comp_mx, ends_mx, pad_mx, 4, max(pads) + l_tot)

    bits_arg = cache.kv_bits if kv_mode != "bf16" else None

    # Spy on MMA kernel dispatch
    mma_calls: list[tuple[int, int]] = []
    orig_mma = qsa_pf._gqa8_mma_kernel

    def _spy_mma(bits: int, n_sg: int):
        mma_calls.append((bits, n_sg))
        return orig_mma(bits, n_sg)

    monkeypatch.setattr(qsa_pf, "_gqa8_mma_kernel", _spy_mma)
    cand = qsa_pf.indexed_prefill(
        q, cache.k_buf, cache.v_buf, slots, ends_mx, pad_mx, layer.scale, sel,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    expected_bits = 16 if bits_arg is None else bits_arg
    assert mma_calls == [(expected_bits, qsa_pf._GQA8_MMA_NSG_BY_BITS[expected_bits])]

    # Oracle 1: force fs-appn Part A via _GQA8_MMA_MIN_BT
    monkeypatch.setattr(qsa_pf, "_GQA8_MMA_MIN_BT", 10**9)
    ref_part_a = qsa_pf.indexed_prefill(
        q, cache.k_buf, cache.v_buf, slots, ends_mx, pad_mx, layer.scale, sel,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    # Oracle 2: canonical _sparse + post-gate check (verifies inverse FWHT precedes sigmoid gate)
    ref_sparse = layer._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, slots)
    gate = mx.array(rng.standard_normal((b_sz, t_q, 4096)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    cand_g = cand * mx.sigmoid(gate)
    ref_g = ref_sparse * mx.sigmoid(gate)
    mx.eval(cand, ref_part_a, ref_sparse, cand_g, ref_g)  # guard: allow-eval

    assert not bool(mx.any(mx.isnan(cand)).item())
    diff_a = float(mx.max(mx.abs(cand.astype(mx.float32) - ref_part_a.astype(mx.float32))).item())  # guard: allow-fp32
    diff_s = float(mx.max(mx.abs(cand.astype(mx.float32) - ref_sparse.astype(mx.float32))).item())  # guard: allow-fp32
    diff_g = float(mx.max(mx.abs(cand_g.astype(mx.float32) - ref_g.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff_a <= 2.5e-4, f"fs-nje0 MMA vs Part A kv_mode={kv_mode} B={b_sz} T={t_q} diff={diff_a:.4e}"
    assert diff_s <= 2.5e-4, f"fs-nje0 MMA vs _sparse kv_mode={kv_mode} B={b_sz} T={t_q} diff={diff_s:.4e}"
    assert diff_g <= 2.5e-4, f"fs-nje0 MMA post-gate kv_mode={kv_mode} B={b_sz} T={t_q} diff={diff_g:.4e}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_gqa8_mma_adversarial_edges_and_fallbacks_metal(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
) -> None:
    """Verify `fs-nje0` MMA edges (sentinels, empty, dense boundary, ragged L%4, FP16, 4-SG) & clean fallbacks."""
    from fast_qwen4 import _qsa_prefill as qsa_pf  # noqa: PLC0415
    from fast_qwen4.qsa import QSASelection  # noqa: PLC0415

    layer = _make_qsa_layer()
    rng = np.random.default_rng(9550 + len(kv_mode))

    # 1. Adversarial T=36 batch covering: all -1 (0 tail), partial -1 (ragged tail), empty end==start,
    #    dense prefix (complete<=512), L=2048 crossing, and ragged L%4 in {0, 1, 2, 3}.
    l_tot, t_q = 2600, 36
    cache = BatchQSAKVCache(
        1, l_tot + 16, n_kv_heads=2, head_dim=256, index_head_dim=128,
        compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, group_size=64,
    )
    k_raw = mx.array(rng.standard_normal((1, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, l_tot, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    cache._write_kv(cache.k_buf, (0, slice(0, l_tot)), k_raw[0])
    cache._write_kv(cache.v_buf, (0, slice(0, l_tot)), v_raw[0])

    q = mx.array(rng.standard_normal((1, 16, t_q, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    e_row = [2200, 2203, 0, 121, 2047, 2048, 2049, 2050, 2051, 2052] + [2560 + i for i in range(t_q - 10)]
    c_row = [e // 4 for e in e_row]
    blocks_np = np.full((1, t_q, 512), -1, dtype=np.int32)
    for ti, c in enumerate(c_row):
        if ti == 0:
            blocks_np[0, ti, :] = -1
        elif ti == 1:
            blocks_np[0, ti] = rng.choice(c, size=512, replace=False).astype(np.int32)
            blocks_np[0, ti, ::3] = -1
        elif c > 512:
            blocks_np[0, ti] = rng.choice(c, size=512, replace=False).astype(np.int32)
        elif c > 0:
            blocks_np[0, ti, :c] = np.arange(c, dtype=np.int32)

    ends_mx = mx.array([e_row], dtype=mx.int32)
    comp_mx = mx.array([c_row], dtype=mx.int32)
    pad_mx = mx.array([0], dtype=mx.int32)
    sel = QSASelection(mx.array(blocks_np, dtype=mx.int32), comp_mx, ends_mx, pad_mx, 4, l_tot)
    bits_arg = cache.kv_bits if kv_mode != "bf16" else None

    cand = qsa_pf.indexed_prefill(
        q, cache.k_buf, cache.v_buf, (0,), ends_mx, pad_mx, layer.scale, sel,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    # Also test 4-SG zero-spill path explicitly on quantized modes
    if bits_arg in (4, 8):
        with monkeypatch.context() as mp:
            mp.setitem(qsa_pf._GQA8_MMA_NSG_BY_BITS, bits_arg, 4)
            cand_sg4 = qsa_pf.indexed_prefill(
                q, cache.k_buf, cache.v_buf, (0,), ends_mx, pad_mx, layer.scale, sel,
                bits=bits_arg, use_quarot=cache.use_quarot,
            )
    else:
        cand_sg4 = cand

    with monkeypatch.context() as mp:
        mp.setattr(qsa_pf, "_GQA8_MMA_MIN_BT", 10**9)
        ref = qsa_pf.indexed_prefill(
            q, cache.k_buf, cache.v_buf, (0,), ends_mx, pad_mx, layer.scale, sel,
            bits=bits_arg, use_quarot=cache.use_quarot,
        )
    mx.eval(cand, cand_sg4, ref)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(cand)).item())
    assert not bool(mx.any(mx.isnan(cand_sg4)).item())
    err_all = mx.abs(cand.astype(mx.float32) - ref.astype(mx.float32))  # guard: allow-fp32
    err_sg4 = mx.abs(cand_sg4.astype(mx.float32) - ref.astype(mx.float32))  # guard: allow-fp32
    diff = float(mx.max(err_all).item())
    diff_sg4 = float(mx.max(err_sg4).item())
    # Short dense row ti=3 (n_valid=121) reaches |out|~0.10 where 1 BF16 ULP = 4.88e-4;
    # enforce <=1e-3 overall (<=1-2 BF16 ULPs) and strict <=2.5e-4 on all L>=2048 rows (ti>=4).
    diff_long = float(mx.max(err_all[:, 4:, :]).item())
    diff_long_sg4 = float(mx.max(err_sg4[:, 4:, :]).item())
    assert diff <= 1e-3, f"adversarial MMA kv_mode={kv_mode} diff={diff:.4e}"
    assert diff_sg4 <= 1e-3, f"adversarial MMA sg4 kv_mode={kv_mode} diff={diff_sg4:.4e}"
    assert diff_long <= 2.5e-4, f"adversarial MMA long-row kv_mode={kv_mode} diff={diff_long:.4e}"
    assert diff_long_sg4 <= 2.5e-4, f"adversarial MMA sg4 long-row kv_mode={kv_mode} diff={diff_long_sg4:.4e}"

    # 2. Dense selection=None at T=36 (including ragged tails)
    ends_d = mx.array([[32 + i * 7 for i in range(t_q)]], dtype=mx.int32)
    cand_d = qsa_pf.indexed_prefill(
        q, cache.k_buf, cache.v_buf, (0,), ends_d, pad_mx, layer.scale, None,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    with monkeypatch.context() as mp:
        mp.setattr(qsa_pf, "_GQA8_MMA_MIN_BT", 10**9)
        ref_d = qsa_pf.indexed_prefill(
            q, cache.k_buf, cache.v_buf, (0,), ends_d, pad_mx, layer.scale, None,
            bits=bits_arg, use_quarot=cache.use_quarot,
        )
    mx.eval(cand_d, ref_d)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(cand_d)).item())
    diff_d = float(mx.max(mx.abs(cand_d.astype(mx.float32) - ref_d.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff_d <= 1e-3, f"dense selection=None MMA kv_mode={kv_mode} diff={diff_d:.4e}"

    # 3. Clean fallbacks must NOT call _gqa8_mma_kernel: b*t < 16 (T=15), GQA!=8 (GQA=4), RATIO!=4 (ratio=2)
    mma_hits = 0
    orig_mma = qsa_pf._gqa8_mma_kernel

    def _count_mma(bits: int, n_sg: int):
        nonlocal mma_hits
        mma_hits += 1
        return orig_mma(bits, n_sg)

    monkeypatch.setattr(qsa_pf, "_gqa8_mma_kernel", _count_mma)
    out_t15 = qsa_pf.indexed_prefill(
        q[:, :, :15, :], cache.k_buf, cache.v_buf, (0,), ends_d[:, :15], pad_mx, layer.scale, None,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    out_gqa4 = qsa_pf.indexed_prefill(
        q[:, :8, :, :], cache.k_buf, cache.v_buf, (0,), ends_d, pad_mx, layer.scale, None,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    sel_r2 = QSASelection(mx.zeros((1, t_q, 8), dtype=mx.int32), comp_mx, ends_mx, pad_mx, 2, l_tot)
    out_r2 = qsa_pf.indexed_prefill(
        q, cache.k_buf, cache.v_buf, (0,), ends_mx, pad_mx, layer.scale, sel_r2,
        bits=bits_arg, use_quarot=cache.use_quarot,
    )
    mx.eval(out_t15, out_gqa4, out_r2)  # guard: allow-eval
    assert mma_hits == 0
    assert not bool(mx.any(mx.isnan(out_t15)).item())
    assert not bool(mx.any(mx.isnan(out_gqa4)).item())
    assert not bool(mx.any(mx.isnan(out_r2)).item())


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize(
    ("end_len", "t_q"),
    [
        (3072, 16),
        (3072, 17),
        (3072, 32),
        (3072, 64),
        (4096, 24),
        (4096, 31),
        (4096, 64),
        (8192, 64),
    ],
)
def test_qsa_bf16_mma_cutoff_3072_to_8192_dispatch_and_parity_metal(
    monkeypatch: pytest.MonkeyPatch,
    end_len: int,
    t_q: int,
) -> None:
    """Verify `fs-gty4` Part A/B: bf16 `L >= 3072`, `b*t >= 16` routes to MMA `indexed_prefill` with <=2.5e-4 parity."""
    from fast_qwen4 import _qsa_prefill as qsa_pf  # noqa: PLC0415
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    assert qsa_mod._BF16_MMA_SPARSE_MIN_KEYS == 3072
    assert qsa_pf._GQA8_MMA_MIN_BT == 16

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)

    pre_len = end_len - t_q
    cap = end_len + 16
    c_mma = _seed_cache_b1(layer, pre_len, cap, seed=8100 + end_len + t_q)
    c_ref = _seed_cache_b1(layer, pre_len, cap, seed=8100 + end_len + t_q)

    rng = np.random.default_rng(8200 + end_len + t_q)
    x = mx.array(rng.standard_normal((1, t_q, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    ip_calls = 0
    md_calls = 0
    mma_calls = 0
    orig_ip = qsa_mod.indexed_prefill
    orig_md = layer._masked_dense
    orig_mma = qsa_pf._gqa8_mma_kernel

    def _spy_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    def _spy_mma(bits: int, n_sg: int):
        nonlocal mma_calls
        mma_calls += 1
        return orig_mma(bits, n_sg)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)
    monkeypatch.setattr(qsa_pf, "_gqa8_mma_kernel", _spy_mma)

    out_mma = layer(x, cache=c_mma, exact=False)
    mx.eval(out_mma)  # guard: allow-eval
    assert ip_calls == 1 and mma_calls == 1 and md_calls == 0

    # Oracle: force `_masked_dense`
    ip_calls = 0
    md_calls = 0
    mma_calls = 0
    monkeypatch.setattr(qsa_mod, "_BF16_SMALL_T_SPARSE_MAX_T", 0)
    monkeypatch.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
    out_ref = layer(x, cache=c_ref, exact=False)
    mx.eval(out_ref)  # guard: allow-eval
    assert ip_calls == 0 and mma_calls == 0 and md_calls == 1

    assert not bool(mx.any(mx.isnan(out_mma)).item())
    diff = float(
        mx.max(mx.abs(out_mma.astype(mx.float32) - out_ref.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert diff <= 2.5e-4, f"fs-gty4 L={end_len} T={t_q} diff={diff:.4e} > 2.5e-4"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_qsa_bf16_mma_cutoff_batched_mixed_and_guards_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-gty4` B=2 unpadded/non-contiguous/mixed-batch dispatch, parity, and strict fallback guards."""
    from fast_qwen4 import _qsa_prefill as qsa_pf  # noqa: PLC0415
    import fast_qwen4.qsa as qsa_mod  # noqa: PLC0415

    layer = _make_qsa_layer()
    layer.set_dtype(mx.bfloat16)
    layer.pack(release_sources=True)
    rng = np.random.default_rng(8300)

    ip_calls = 0
    md_calls = 0
    mma_calls = 0
    orig_ip = qsa_mod.indexed_prefill
    orig_md = layer._masked_dense
    orig_mma = qsa_pf._gqa8_mma_kernel

    def _spy_ip(*args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return orig_ip(*args, **kwargs)

    def _spy_md(*args, **kwargs):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*args, **kwargs)

    def _spy_mma(bits: int, n_sg: int):
        nonlocal mma_calls
        mma_calls += 1
        return orig_mma(bits, n_sg)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _spy_ip)
    monkeypatch.setattr(layer, "_masked_dense", _spy_md)
    monkeypatch.setattr(qsa_pf, "_gqa8_mma_kernel", _spy_mma)

    # 1. B=2 unpadded non-contiguous slots=(1, 0), L=4096, T=8 (bt=16 >= 16) routes to MMA with <=2.5e-4 parity
    pre_len, t_q = 4088, 8
    k_b2 = mx.array(rng.standard_normal((2, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_b2 = mx.array(rng.standard_normal((2, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik_b2 = mx.array(rng.standard_normal((2, pre_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    x_b2 = mx.array(rng.standard_normal((2, t_q, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    c_b2_mma = BatchQSAKVCache(2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_b2_ref = BatchQSAKVCache(2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_b2_mma.append(k_b2, v_b2, ik_b2, indexer=layer.indexer, slot_ids=(0, 1))
    c_b2_ref.append(k_b2, v_b2, ik_b2, indexer=layer.indexer, slot_ids=(0, 1))
    mx.eval(c_b2_mma.k_buf, c_b2_mma.v_buf, c_b2_ref.k_buf, c_b2_ref.v_buf)  # guard: allow-eval

    ip_calls = md_calls = mma_calls = 0
    out_b2_mma = layer(x_b2, cache=c_b2_mma, slot_ids=(1, 0), exact=False)
    mx.eval(out_b2_mma)  # guard: allow-eval
    assert ip_calls == 1 and mma_calls == 1 and md_calls == 0

    with monkeypatch.context() as mp:
        mp.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
        ip_calls = md_calls = mma_calls = 0
        out_b2_ref = layer(x_b2, cache=c_b2_ref, slot_ids=(1, 0), exact=False)
        mx.eval(out_b2_ref)  # guard: allow-eval
        assert ip_calls == 0 and mma_calls == 0 and md_calls == 1

    assert not bool(mx.any(mx.isnan(out_b2_mma)).item())
    diff_b2 = float(
        mx.max(mx.abs(out_b2_mma.astype(mx.float32) - out_b2_ref.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert diff_b2 <= 2.5e-4, f"fs-gty4 B=2 slots=(1,0) diff={diff_b2:.4e} > 2.5e-4"

    # 2. Mixed batch (row 0 dense L=512, row 1 sparse L=4096):
    #    - T=8 -> sub_b*t = 1*8 = 8 < 16 -> MUST stay on `_masked_dense` (not tricked by b*t=16)
    #    - T=16 -> sub_b*t = 1*16 = 16 >= 16 -> routes sparse row to MMA `indexed_prefill`
    for t_mix, expect_mma in ((8, False), (16, True)):
        c_mix = BatchQSAKVCache(2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
        c_mix.append(k_b2[:1, :500], v_b2[:1, :500], ik_b2[:1, :500], indexer=layer.indexer, slot_ids=(0,))
        c_mix.append(k_b2[1:2, :4080], v_b2[1:2, :4080], ik_b2[1:2, :4080], indexer=layer.indexer, slot_ids=(1,))
        mx.eval(c_mix.k_buf, c_mix.v_buf)  # guard: allow-eval
        x_mix = mx.array(rng.standard_normal((2, t_mix, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        ip_calls = md_calls = mma_calls = 0
        out_mix = layer(x_mix, cache=c_mix, slot_ids=(0, 1), exact=False)
        mx.eval(out_mix)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(out_mix)).item())
        if expect_mma:
            assert ip_calls == 1 and mma_calls == 1 and md_calls == 0
        else:
            assert ip_calls == 0 and mma_calls == 0 and md_calls == 1

    # 3. Strict fallback guards at L=4096, T=32 (must stay on `_masked_dense`):
    #    (a) explicit 4D mask, (b) ragged valid_lengths, (c) left_padding > 0, (d) B=2 T=7 (bt=14 < 16)
    x32 = mx.array(rng.standard_normal((1, 32, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    c_m = _seed_cache_b1(layer, 4064, 4128, seed=8310)
    ip_calls = md_calls = 0
    out_m = layer(x32, mask=mx.ones((1, 1, 32, 4096), dtype=mx.bool_), cache=c_m, exact=False)
    mx.eval(out_m)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0 and not bool(mx.any(mx.isnan(out_m)).item())

    c_r = _seed_cache_b1(layer, 4064, 4128, seed=8311)
    ip_calls = md_calls = 0
    out_r = layer(x32, cache=c_r, valid_lengths=[30], exact=False)
    mx.eval(out_r)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0 and not bool(mx.any(mx.isnan(out_r)).item())

    c_p = QSAKVCache(4128, n_kv_heads=2, head_dim=256, index_head_dim=128, left_padding=7, kv_mode="bf16")
    c_p.append(k_b2[:1, :4064], v_b2[:1, :4064], ik_b2[:1, :4064], indexer=layer.indexer)
    ip_calls = md_calls = 0
    out_p = layer(x32, cache=c_p, exact=False)
    mx.eval(out_p)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0 and not bool(mx.any(mx.isnan(out_p)).item())

    x_b2_7 = mx.array(rng.standard_normal((2, 7, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    c_b2_7 = BatchQSAKVCache(2, 4128, n_kv_heads=2, head_dim=256, index_head_dim=128, kv_mode="bf16")
    c_b2_7.append(k_b2[:, :4080], v_b2[:, :4080], ik_b2[:, :4080], indexer=layer.indexer, slot_ids=(0, 1))
    ip_calls = md_calls = 0
    out_b2_7 = layer(x_b2_7, cache=c_b2_7, slot_ids=(0, 1), exact=False)
    mx.eval(out_b2_7)  # guard: allow-eval
    assert md_calls == 1 and ip_calls == 0 and not bool(mx.any(mx.isnan(out_b2_7)).item())
