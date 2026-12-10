"""CPU unit tests for opt-in `prefix_disk_dir` wiring in `FastQwen4RollingEngine` (`fs-maqx`)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

from fast_qwen4 import FastQwen4Engine, FastQwen4RollingEngine, Qwen4Tokenizer

from test_fast_qwen4_rolling_cpu import _build_toy_model
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(29)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def test_fast_qwen4_rolling_prefix_disk_spill_reload_and_zero_drift_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Verify `FastQwen4RollingEngine(..., prefix_disk_dir=...)` spills/reloads 1024-tok QSA+GDN+PLE with 0 token drift."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=83,
        with_ple=True,
    )
    prefix_1024 = [((i * 13 + 7) % (tok.mapped_vocab_size - 4)) + 2 for i in range(1024)]
    turn1 = prefix_1024 + [3, 4, 5, 6]
    turn2 = prefix_1024 + [7, 8, 9, 10]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="int8_ef4"
    ) as engine:
        # 1. Default `prefix_disk_dir=None` keeps disk store disabled.
        ram_only = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        assert ram_only.prefix_disk_store is None
        cold_t2 = ram_only.generate_batch([turn2], max_tokens=8, loop_abort=False)
        assert "prefix_disk" not in cold_t2.stats

        # 2. Opt-in `prefix_disk_dir` with `min_disk_tokens=1024` & `pin_sessions=True`
        disk_dir = tmp_path / "q4_pfx_disk"
        disk_eng = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            ple_cache_bytes=0,
        )
        assert disk_eng.prefix_disk_store is not None
        assert disk_eng.prefix_tree is not None
        assert disk_eng.prefix_tree.disk_store is disk_eng.prefix_disk_store

        # Turn 1 publishes 1024-tok QSA+GDN+PLE snapshot; flush & clear RAM to force cold SSD reload!
        r1 = disk_eng.generate_batch([turn1], max_tokens=4, loop_abort=False)
        assert r1.stats["prefix_published"] >= 1
        assert disk_eng.prefix_tree.flush_to_disk() >= 1
        assert disk_eng.prefix_disk_store.written_bytes > 0

        disk_eng.prefix_tree.clear()
        assert disk_eng.prefix_tree.node_count == 0
        assert disk_eng.prefix_tree.bytes_held == 0

        # Turn 2 reloads full 1024-tok snapshot transparently from SSD with 0 token flips!
        r2 = disk_eng.generate_batch([turn2], max_tokens=8, loop_abort=False)
        assert r2.stats["prefix_hits"] == 1
        assert r2.stats["prefix_reused_tokens"] == 1024
        assert r2.stats["prefix_disk"]["disk_hits"] >= 1
        assert r2.stats["prefix_disk"]["read_bytes"] > 0
        assert r2.items[0].token_ids == cold_t2.items[0].token_ids

        # 3. Over-RAM-budget direct spill (tiny 1 KiB RAM cap, huge SSD cap) still persists & reloads!
        tiny_dir = tmp_path / "q4_pfx_tiny_ram"
        tiny_eng = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=1024,
            prefix_disk_dir=tiny_dir,
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            ple_cache_bytes=0,
        )
        rt1 = tiny_eng.generate_batch([turn1], max_tokens=4, loop_abort=False)
        assert rt1.stats["prefix_published"] >= 1
        assert tiny_eng.prefix_tree is not None and tiny_eng.prefix_tree.bytes_held <= 1024
        assert tiny_eng.prefix_disk_store is not None and tiny_eng.prefix_disk_store.written_bytes > 0
        rt2 = tiny_eng.generate_batch([turn2], max_tokens=8, loop_abort=False)
        assert rt2.stats["prefix_hits"] == 1
        assert rt2.stats["prefix_reused_tokens"] == 1024
        assert rt2.items[0].token_ids == cold_t2.items[0].token_ids


def test_fast_qwen4_rolling_histate_disk_snapshot_stride2_branch_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Verify `FastQwen4RollingEngine` Part B (`disk_snapshot_stride=2` demoted to SSD) mid-context branch zero drift."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=89,
        with_ple=True,
    )
    trunk_2048 = [((i * 13 + 7) % (tok.mapped_vocab_size - 4)) + 2 for i in range(2048)]
    turn_trunk = trunk_2048 + [3, 4, 5, 6]
    branch_512 = trunk_2048[:512] + [7, 8, 9, 10]
    branch_1536 = trunk_2048[:1536] + [11, 12, 13, 14]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="int8_ef4"
    ) as engine:
        cold_eng = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        cold_512 = cold_eng.generate_batch([branch_512], max_tokens=8, loop_abort=False)
        cold_1536 = cold_eng.generate_batch([branch_1536], max_tokens=8, loop_abort=False)

        disk_dir = tmp_path / "q4_histate_stride2"
        disk_eng = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=2,
            ple_cache_bytes=0,
        )
        assert disk_eng.prefix_tree is not None and disk_eng.prefix_disk_store is not None

        # Turn 1 builds 2048-tok trunk -> demotes intermediate stride=2 (512, 1024, 1536) recurrent snapshots to .pfxs
        # while keeping ONLY deepest 2048 snapshot in RAM!
        r_trunk = disk_eng.generate_batch([turn_trunk], max_tokens=4, loop_abort=False)
        assert r_trunk.stats["prefix_published"] >= 4
        assert disk_eng.prefix_tree.snapshot_count == 1
        assert disk_eng.prefix_disk_store.snapshot_entry_count == 3

        # Branch at 1536: O(1) single SSD snapshot reload + 0 token drift!
        dh0 = disk_eng.prefix_disk_store.disk_hits
        r_1536 = disk_eng.generate_batch([branch_1536], max_tokens=8, loop_abort=False)
        assert r_1536.stats["prefix_hits"] == 1
        assert r_1536.stats["prefix_reused_tokens"] == 1536
        assert disk_eng.prefix_disk_store.disk_hits == dh0 + 1
        assert r_1536.items[0].token_ids == cold_1536.items[0].token_ids

        # Branch at 512: O(1) single SSD snapshot reload + 0 token drift!
        dh1 = disk_eng.prefix_disk_store.disk_hits
        r_512 = disk_eng.generate_batch([branch_512], max_tokens=8, loop_abort=False)
        assert r_512.stats["prefix_hits"] == 1
        assert r_512.stats["prefix_reused_tokens"] == 512
        assert disk_eng.prefix_disk_store.disk_hits == dh1 + 1
        assert r_512.items[0].token_ids == cold_512.items[0].token_ids

        # release_prefix_session helper works cleanly
        assert disk_eng.release_prefix_session("nonexistent") == 0
