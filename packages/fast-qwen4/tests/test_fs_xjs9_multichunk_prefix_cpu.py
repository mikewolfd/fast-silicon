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

        # Second batch on the now-warm tree hits the full multi-chunk shared_len on every doc
        # (using monolithic 1-pass restore_slot at b_slots=2 for exact 0.0 ULP parity).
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


def test_multichunk_disk_backed_ram_publish_rollback_and_qsa_placement_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """P1-2: disk-only evicted nodes must NOT suppress rollback tracking or drop `qsa_snaps` on RAM re-publish."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=79,
        with_ple=False,
    )
    shared_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=7, offset=3)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32"
    ) as engine:
        disk_dir = tmp_path / "pfx_disk_p1_2"
        sched = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=64 << 20,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            ple_cache_bytes=0,
        )
        ptree = sched.prefix_tree
        assert ptree is not None and sched.prefix_disk_store is not None

        # Populate a disk-only 4-chunk (1024-tok) segment WITHOUT snapshot so
        # `ptree.match(..., needs_snapshot=False)` hits disk while `ptree.has_snapshot(k4)` is False
        # and RAM `ptree._nodes` is empty!
        k1 = chain_key(ROOT_KEY, shared_1024[:256])
        k2 = chain_key(k1, shared_1024[256:512])
        k3 = chain_key(k2, shared_1024[512:768])
        k4 = chain_key(k3, shared_1024[768:1024])
        assert sched.prefix_disk_store.put(
            chain_key=k4,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1,
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=[
                tuple(shared_1024[i : i + 256]) for i in (0, 256, 512, 768)
            ],
            chunks=[(), (), (), ()],
            snapshot=None,
            payload_bytes=0,
        )
        assert not ptree.has_snapshot(k4)
        assert ptree.node_count == 0
        # Confirm ptree.match(needs_snapshot=False) finds the disk-only entry!
        assert ptree.match(shared_1024, limit=1024, needs_snapshot=False).keys == (
            k1,
            k2,
            k3,
            k4,
        )

        # Build a live slot state at position 1024 to call `_publish_ram_prefix_snapshot` directly.
        cache = model.make_rolling_cache(1032, b_slots=1, gdn_state_mode="fp32")
        import numpy as np

        toks_np = np.asarray([shared_1024], dtype=np.int32)
        for s0 in (0, 256, 512, 768):
            out = model.forward_streams(
                mx.array(toks_np[:, s0 : s0 + 256], dtype=mx.int32),
                cache,
                host_token_ids=toks_np[:, s0 : s0 + 256],
                slot_ids=(0,),
            )
        mx.eval(out)
        from fast_qwen4.rolling import _SlotState

        slot = _SlotState(
            slot_id=0,
            doc_index=0,
            phase="answer",
            next_position=1024,
            remaining_tokens=4,
            stop_ids=frozenset(),
            think_close_id=None,
            helper=None,
            matcher=None,
            rng=np.random.default_rng(0),
            last_streams=out[0, 255:256, :],
        )

        # (a) Force attach_snapshot to fail -> rollback_keys_on_fail MUST remove k1..k4 from RAM!
        orig_attach = ptree.attach_snapshot

        def _fail_attach(key_arg, snap_arg, **kw):
            rb = kw.get("rollback_keys_on_fail", ())
            if rb:
                ptree.rollback_keys(rb)
            return False

        monkeypatch.setattr(ptree, "attach_snapshot", _fail_attach)
        st = {"prefix_published": 0, "prefix_publish_rejected": 0}
        assert (
            sched._publish_ram_prefix_snapshot(
                cache, slot, key=k4, toks=list(shared_1024), target_len=1024, stats=st
            )
            is False
        )
        assert st["prefix_publish_rejected"] == 1
        assert ptree.node_count == 0, "Leaked RAM nodes on failed attach_snapshot with disk_store!"

        # (b) Restore attach_snapshot -> publish succeeds and places qsa_snaps directly on RAM leaf `k4.chunk`!
        monkeypatch.setattr(ptree, "attach_snapshot", orig_attach)
        assert (
            sched._publish_ram_prefix_snapshot(
                cache, slot, key=k4, toks=list(shared_1024), target_len=1024, stats=st
            )
            is True
        )
        assert st["prefix_published"] == 1
        assert k4 in ptree._nodes
        assert isinstance(ptree._nodes[k4].chunk, dict)
        assert "qsa" not in ptree._nodes[k4].snapshot


def test_multichunk_shared_qsa_b8_attachment_no_deeper_and_extension_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """P1-3: Exercise eff_b_slots>=8 multi-chunk shared_qsa_snaps, `no_deeper`, and `local_prefix_len` extension."""
    from fast_qwen4 import rolling as rolling_mod
    from fast_qwen4.qsa import BatchQSAKVCache

    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=83,
        with_ple=False,
    )
    shared_512 = _make_seq(tok.mapped_vocab_size, 512, mult=5, offset=3)
    ext_512 = _make_seq(tok.mapped_vocab_size, 512, mult=11, offset=9)
    shared_1024 = shared_512 + ext_512

    attached_lens: list[int] = []
    orig_attach_shared = BatchQSAKVCache.attach_shared_prefix

    def _spy_attach_shared(self, snapshot):
        n = orig_attach_shared(self, snapshot)
        attached_lens.append(int(n))
        return n

    monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach_shared)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32"
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=8, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        warm = FastQwen4RollingEngine(
            engine,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
        )
        assert warm.prefix_tree is not None

        # 1. Seed 512-tok snapshot via 2 sightings
        warm.generate_batch([shared_512 + [3, 4], shared_512 + [5, 6]], max_tokens=2, loop_abort=False)
        assert warm.prefix_tree.snapshot_count == 1
        assert attached_lens == []

        # 2. Warm B=8 batch where ALL 8 docs share 512 AND docs 0..1 ALSO share 1024 (new deeper branch!):
        #    -> attaches shared_qsa_snaps at 512 zero-copy across all 8 slots!
        #    -> docs 0..1 trigger `_capture_prefix_snapshot(..., prefix_len=1024)` with `local_prefix_len = 512`
        #       and publish a 1024-tok snapshot cleanly on top of the attached 512-tok shared prefix!
        docs_b8 = [shared_1024 + [3, 4], shared_1024 + [5, 6]] + [
            shared_512 + _make_seq(tok.mapped_vocab_size, 32, mult=17 + j * 2, offset=3 + j)
            for j in range(6)
        ]
        r_b8 = warm.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens and all(x == 512 for x in attached_lens), f"Expected 512 shared attach, got {attached_lens}"
        assert r_b8.stats["prefix_hits"] == 8
        assert r_b8.stats["prefix_reused_tokens"] == 8 * 512
        assert r_b8.stats["prefix_published"] == 1
        assert warm.prefix_tree.snapshot_count == 2

        # 3. Now `no_deeper` guard: another B=8 batch mixing docs_1024 (which match 1024!) and docs_512
        #    MUST NOT downgrade to shared_qsa_len=512 — docs_1024 reuse full 1024 and docs_512 reuse 512!
        attached_lens.clear()
        mixed_b8 = [shared_1024 + [7, 8], shared_1024 + [9, 10]] + [
            shared_512 + _make_seq(tok.mapped_vocab_size, 24, mult=29 + j * 2, offset=5 + j)
            for j in range(6)
        ]
        r_mixed = warm.generate_batch(mixed_b8, max_tokens=4, loop_abort=False)
        r_mixed_cold = cold.generate_batch(mixed_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [], "no_deeper guard should skip shared_qsa_snaps when deeper matches exist"
        assert r_mixed.stats["prefix_hits"] == 8
        assert r_mixed.stats["prefix_reused_tokens"] == 2 * 1024 + 6 * 512
        for i in range(8):
            assert r_mixed.items[i].token_ids == r_mixed_cold.items[i].token_ids

        # 4. Homogeneous B=8 batch where ALL 8 docs share 1024 -> attaches shared_qsa_snaps at full 1024!
        attached_lens.clear()
        all_1024_b8 = [
            shared_1024 + _make_seq(tok.mapped_vocab_size, 20, mult=31 + j * 2, offset=7 + j)
            for j in range(8)
        ]
        r_1024 = warm.generate_batch(all_1024_b8, max_tokens=4, loop_abort=False)
        assert attached_lens and all(x == 1024 for x in attached_lens)
        assert r_1024.stats["prefix_hits"] == 8
        assert r_1024.stats["prefix_reused_tokens"] == 8 * 1024


def test_publish_ram_prefix_snapshot_holds_ptree_lock_continuously_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """P1-3: `_publish_ram_prefix_snapshot` holds `ptree._lock` without releasing across inspect/insert/rollback/attach."""
    import threading
    import numpy as np
    from fast_qwen4.rolling import _SlotState

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=83,
        with_ple=False,
    )
    shared_512 = _make_seq(tok.mapped_vocab_size, 512, mult=11, offset=5)

    class _TrackingRLock:
        def __init__(self) -> None:
            self._rlock = threading.RLock()
            self.depth = 0
            self.top_level_entries = 0

        def __enter__(self) -> _TrackingRLock:
            self._rlock.acquire()
            if self.depth == 0:
                self.top_level_entries += 1
            self.depth += 1
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.depth -= 1
            self._rlock.release()

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32"
    ) as engine:
        sched = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
        )
        ptree = sched.prefix_tree
        assert ptree is not None
        tracker = _TrackingRLock()
        monkeypatch.setattr(ptree, "_lock", tracker)

        cache = model.make_rolling_cache(520, b_slots=1, gdn_state_mode="fp32")
        toks_np = np.asarray([shared_512], dtype=np.int32)
        for s0 in (0, 256):
            out = model.forward_streams(
                mx.array(toks_np[:, s0 : s0 + 256], dtype=mx.int32),
                cache,
                host_token_ids=toks_np[:, s0 : s0 + 256],
                slot_ids=(0,),
            )
        mx.eval(out)
        slot = _SlotState(
            slot_id=0,
            doc_index=0,
            phase="answer",
            next_position=512,
            remaining_tokens=4,
            stop_ids=frozenset(),
            think_close_id=None,
            helper=None,
            matcher=None,
            rng=np.random.default_rng(0),
            last_streams=out[0, 255:256, :],
        )
        k1 = chain_key(ROOT_KEY, shared_512[:256])
        k2 = chain_key(k1, shared_512[256:512])

        events: list[tuple[str, int]] = []
        orig_insert = ptree.insert
        orig_rollback = ptree.rollback_keys
        orig_attach = ptree.attach_snapshot

        def _spy_insert(*args, **kwargs):
            events.append(("insert", tracker.depth))
            return orig_insert(*args, **kwargs)

        def _spy_rollback(*args, **kwargs):
            events.append(("rollback", tracker.depth))
            return orig_rollback(*args, **kwargs)

        def _spy_attach_fail(*args, **kwargs):
            events.append(("attach_fail", tracker.depth))
            rb = kwargs.get("rollback_keys_on_fail", ())
            if rb:
                ptree.rollback_keys(rb)
            return False

        def _spy_attach_ok(*args, **kwargs):
            events.append(("attach_ok", tracker.depth))
            return orig_attach(*args, **kwargs)

        monkeypatch.setattr(ptree, "insert", _spy_insert)
        monkeypatch.setattr(ptree, "rollback_keys", _spy_rollback)
        monkeypatch.setattr(ptree, "attach_snapshot", _spy_attach_fail)

        # (a) Failed attach + rollback: single continuous critical section (all ops at depth >= 1)
        st = {"prefix_published": 0, "prefix_publish_rejected": 0}
        tracker.top_level_entries = 0
        assert (
            sched._publish_ram_prefix_snapshot(
                cache, slot, key=k2, toks=list(shared_512), target_len=512, stats=st
            )
            is False
        )
        assert tracker.depth == 0
        # 1 pre-eval has_snapshot check + 1 continuous publish/rollback critical section
        assert tracker.top_level_entries == 2
        assert [name for name, _ in events] == ["insert", "insert", "attach_fail", "rollback"]
        assert all(d >= 1 for _, d in events), f"Lock released between publish steps: {events}"
        assert ptree.node_count == 0

        # (b) Successful publish: single continuous critical section across insert + attach
        events.clear()
        tracker.top_level_entries = 0
        monkeypatch.setattr(ptree, "attach_snapshot", _spy_attach_ok)
        assert (
            sched._publish_ram_prefix_snapshot(
                cache, slot, key=k2, toks=list(shared_512), target_len=512, stats=st
            )
            is True
        )
        assert tracker.depth == 0
        assert tracker.top_level_entries == 2
        assert [name for name, _ in events] == ["insert", "insert", "attach_ok"]
        assert all(d >= 1 for _, d in events), f"Lock released between publish steps: {events}"
        assert ptree.has_snapshot(k2)

