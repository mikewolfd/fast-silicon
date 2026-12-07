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

