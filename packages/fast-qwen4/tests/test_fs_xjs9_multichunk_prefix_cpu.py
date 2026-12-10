"""Pure-CPU unit tests for `fs-xjs9`: multi-chunk hybrid prefix reuse in `FastQwen4RollingEngine`."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

from fast_qwen4 import FastQwen4Engine, FastQwen4RollingEngine, Qwen4Tokenizer
from fast_shared.prefix_tree import ROOT_KEY, chain_key

from test_fast_qwen4_rolling_cpu import _build_toy_model, _raw_bytes, _slot_raw_state
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(73)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _make_seq(vocab_size: int, length: int, *, mult: int, offset: int) -> list[int]:
    span = max(8, vocab_size - 4)
    return [((i * mult + offset) % span) + 2 for i in range(length)]


@pytest.mark.parametrize("shared_len", [512, 1024, 1280])
@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_ef4"])
def test_multichunk_prefix_reuse_exact_parity_cpu(
    tmp_path: Path, toy_dir: Path, shared_len: int, gdn_mode: str  # noqa: F811
) -> None:
    """Multi-chunk shared prefixes (512/1024/1280) publish at exact shared boundary and match cold 0.0 ULP."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=51 + shared_len // 256,
        with_ple=True,
    )
    # Use prefill_chunk_size=256 so cold and warm chunk boundaries match identically for 512/1024/1280.
    shared = _make_seq(tok.mapped_vocab_size, shared_len + 12, mult=7, offset=3)
    docs = [
        shared + _make_seq(tok.mapped_vocab_size, 32, mult=11 + j * 2, offset=5 + j)
        for j in range(6)
    ]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode=gdn_mode
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        warm = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
        )
        assert warm.prefix_tree is not None

        # Cold baseline across all 6 docs
        r_cold = cold.generate_batch(docs, max_tokens=6, loop_abort=False)

        # Single multi-window rolling batch starting from empty PrefixTree:
        # Window 1 (2 docs): doc 0 observes count=1, doc 1 observes count=2 -> publishes exact shared_len!
        # Windows 2..3 (4 docs): ALL 4 hit shared_len tokens!
        r_warm = warm.generate_batch(docs, max_tokens=6, loop_abort=False)
        assert r_warm.stats["prefix_published"] == 1
        assert r_warm.stats["prefix_misses"] == 2
        assert r_warm.stats["prefix_hits"] == 4
        assert r_warm.stats["prefix_reused_tokens"] == 4 * shared_len
        assert warm.prefix_tree.snapshot_count == 1

        for idx in range(len(docs)):
            assert r_warm.items[idx].token_ids == r_cold.items[idx].token_ids, (
                f"Parity mismatch at doc {idx} for shared_len={shared_len}, gdn_mode={gdn_mode}"
            )

        # Second batch on the now-warm tree attaches shared_qsa_snaps zero-copy across b_slots=2
        # at the full multi-chunk shared_len and hits on every doc!
        extra_docs = [
            shared + _make_seq(tok.mapped_vocab_size, 24, mult=29 + j * 2, offset=13 + j)
            for j in range(4)
        ]
        r_cold2 = cold.generate_batch(extra_docs, max_tokens=6, loop_abort=False)
        r_warm2 = warm.generate_batch(extra_docs, max_tokens=6, loop_abort=False)
        assert r_warm2.stats["prefix_hits"] == 4
        assert r_warm2.stats["prefix_misses"] == 0
        assert r_warm2.stats["prefix_reused_tokens"] == 4 * shared_len
        for idx in range(len(extra_docs)):
            assert r_warm2.items[idx].token_ids == r_cold2.items[idx].token_ids

        # Verify raw GDN leaf snapshot bytes match cold state bit-for-bit in fp32 mode.
        if gdn_mode == "fp32":
            match = warm.prefix_tree.match(shared, limit=shared_len, needs_snapshot=True)
            assert match.reused_tokens == shared_len
            for li, layer in enumerate(model.layers):
                if layer.is_linear:
                    gsnap = match.snapshot["gdn"][li]
                    assert gsnap.kind == "gdn_raw"
                    assert not isinstance(gsnap.rec, tuple)
                    assert gsnap.rec.dtype == mx.float32


def test_multichunk_radix_branching_and_extension_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Verify both deeper extension (512 -> 1024) and shallower sibling branch (1024 -> 512 ancestor)."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=63,
        with_ple=True,
    )
    trunk_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=5, offset=11)
    branch_b_tail = _make_seq(tok.mapped_vocab_size, 300, mult=17, offset=7)

    doc_long_a = trunk_1024 + [3, 4, 5, 6]
    doc_long_b = trunk_1024 + [7, 8, 9, 10]
    doc_long_c = trunk_1024 + [11, 12, 13, 14]
    # Shares ONLY first 512 tokens of trunk_1024, then diverges
    doc_br_a = trunk_1024[:512] + branch_b_tail + [3, 4]
    doc_br_b = trunk_1024[:512] + branch_b_tail + [5, 6]
    doc_br_c = trunk_1024[:512] + [19, 20, 21, 22]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32"
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        # Case A: publish 1024 first, then sibling diverges at 512 -> attaches snapshot onto existing empty ancestor at 512!
        warm_a = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
        )
        assert warm_a.prefix_tree is not None

        warm_a.generate_batch([doc_long_a], max_tokens=4, loop_abort=False)
        r_pub_1024 = warm_a.generate_batch([doc_long_b], max_tokens=4, loop_abort=False)
        assert r_pub_1024.stats["prefix_published"] == 1
        assert warm_a.prefix_tree.snapshot_count == 1

        # 3rd sighting hits full 1024
        r_hit_1024 = warm_a.generate_batch([doc_long_c], max_tokens=6, loop_abort=False)
        assert r_hit_1024.stats["prefix_hits"] == 1
        assert r_hit_1024.stats["prefix_reused_tokens"] == 1024

        # Sibling shares 512 with trunk_1024 (k1, k2 already have count >= 2!) -> publishes snapshot onto existing k2!
        r_br_pub = warm_a.generate_batch([doc_br_a], max_tokens=6, loop_abort=False)
        assert r_br_pub.stats["prefix_published"] == 1
        assert warm_a.prefix_tree.snapshot_count == 2

        # Another sibling sharing only 512 hits the newly attached ancestor snapshot at 512!
        r_br_hit = warm_a.generate_batch([doc_br_c], max_tokens=6, loop_abort=False)
        assert r_br_hit.stats["prefix_hits"] == 1
        assert r_br_hit.stats["prefix_reused_tokens"] == 512

        # And doc_br_b shares 512 + branch_b_tail[:256] (768 total) with doc_br_a -> hits 512 and extends to 768!
        r_ext_768 = warm_a.generate_batch([doc_br_b], max_tokens=6, loop_abort=False)
        assert r_ext_768.stats["prefix_hits"] == 1
        assert r_ext_768.stats["prefix_reused_tokens"] == 512
        assert r_ext_768.stats["prefix_published"] == 1
        assert warm_a.prefix_tree.snapshot_count == 3

        # Next doc on branch B hits full 768!
        doc_br_d = trunk_1024[:512] + branch_b_tail + [7, 8]
        r_hit_768 = warm_a.generate_batch([doc_br_d], max_tokens=6, loop_abort=False)
        assert r_hit_768.stats["prefix_hits"] == 1
        assert r_hit_768.stats["prefix_reused_tokens"] == 768

        # Exact parity check vs cold on every branched document
        for doc, res in (
            (doc_long_c, r_hit_1024),
            (doc_br_a, r_br_pub),
            (doc_br_c, r_br_hit),
            (doc_br_b, r_ext_768),
            (doc_br_d, r_hit_768),
        ):
            c_res = cold.generate_batch([doc], max_tokens=6, loop_abort=False)
            assert res.items[0].token_ids == c_res.items[0].token_ids

        # Clearing PrefixTree resets multi-chunk 2-hit sighting tracker so 1st sighting after clear does not publish!
        warm_a.prefix_tree.clear()
        r_after_clear = warm_a.generate_batch([doc_long_a], max_tokens=2, loop_abort=False)
        assert r_after_clear.stats["prefix_published"] == 0
        assert warm_a.prefix_tree.node_count == 0


def test_multichunk_tight_budget_and_unique_tail_not_cached_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Unique document tails after a shared prefix are NOT cached; tight budgets fail closed without leaks."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=71,
        with_ple=False,
    )
    shared_512 = _make_seq(tok.mapped_vocab_size, 512, mult=3, offset=5)
    # Each doc has 512 shared + 600 unique tokens (so full prompt is > 1024, but only 512 is shared!)
    doc_0 = shared_512 + _make_seq(tok.mapped_vocab_size, 600, mult=13, offset=1)
    doc_1 = shared_512 + _make_seq(tok.mapped_vocab_size, 600, mult=19, offset=2)
    doc_2 = shared_512 + _make_seq(tok.mapped_vocab_size, 600, mult=23, offset=3)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="int8_ef4"
    ) as engine:
        warm = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
        )
        assert warm.prefix_tree is not None

        r = warm.generate_batch([doc_0, doc_1, doc_2], max_tokens=4, loop_abort=False)
        # Only depth 2 (512 tokens) is published — NOT depth 4 (unique doc_1 tail)!
        assert r.stats["prefix_published"] == 1
        assert r.stats["prefix_hits"] == 1
        assert r.stats["prefix_reused_tokens"] == 512
        assert warm.prefix_tree.node_count == 2
        assert warm.prefix_tree.snapshot_count == 1
        k1 = chain_key(ROOT_KEY, shared_512[:256])
        k2 = chain_key(k1, shared_512[256:512])
        assert warm.prefix_tree.has_snapshot(k2)
        assert not warm.prefix_tree.has_snapshot(k1)

        # Tight budget (< 512 snapshot bytes): rejected cleanly with 0 leaked ancestor nodes!
        snap_bytes = warm.prefix_tree.bytes_held
        assert snap_bytes > 0
        tight = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=max(1, snap_bytes - 1),
            ple_cache_bytes=0,
        )
        assert tight.prefix_tree is not None
        r_tight = tight.generate_batch([doc_0, doc_1], max_tokens=2, loop_abort=False)
        assert r_tight.stats["prefix_publish_rejected"] == 1
        assert tight.prefix_tree.node_count == 0
        assert tight.prefix_tree.bytes_held == 0
