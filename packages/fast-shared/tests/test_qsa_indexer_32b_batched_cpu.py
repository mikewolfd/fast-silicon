"""Zero-proxy CPU tests for multi-slot batched 32 B/block QSA Lightning Indexer (`fs-8uny`)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import qsa_indexer_32b as qi


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def test_batched_indexer_32b_validation_cpu() -> None:
    """Reject invalid b_slots, composed_jensen_32b with b_slots>=2, and bad slot IDs."""
    with pytest.raises(ValueError, match="b_slots must be a positive integer"):
        qi.QSAIndexer32BCache(mode="rb2_112_32b", b_slots=0)
    with pytest.raises(ValueError, match="b_slots must be a positive integer"):
        qi.QSAIndexer32BCache(mode="rb2_112_32b", b_slots=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only supports mode='rb2_112_32b'"):
        qi.QSAIndexer32BCache(mode="composed_jensen_32b", b_slots=4)

    cache = qi.QSAIndexer32BCache(mode="rb2_112_32b", b_slots=4, cal_blocks=16)
    with pytest.raises(ValueError, match="out of range"):
        cache.append_blocks(mx.zeros((4, 128), dtype=mx.bfloat16), slot_id=4)
    with pytest.raises(ValueError, match="Duplicate slot_id"):
        cache.append_slots_blocks(
            [
                (1, mx.zeros((4, 128), dtype=mx.bfloat16)),
                (1, mx.zeros((4, 128), dtype=mx.bfloat16)),
            ]
        )
    with pytest.raises(RuntimeError, match="must receive blocks before scoring"):
        cache.score_slots(
            mx.zeros((2, 1, 4, 128), dtype=mx.bfloat16),
            mx.array([[4], [4]], dtype=mx.int32),
            slot_ids=(0, 1),
        )


@pytest.mark.parametrize("b_slots", [2, 8, 16, 32])
def test_batched_indexer_32b_parity_vs_single_slot_and_ram_budget_cpu(b_slots: int) -> None:
    """Verify exact bit-identical packing & scoring vs b_slots=1 reference across B=2..32."""
    rng = np.random.default_rng(700 + b_slots)
    cal_blocks = 16
    slot_lens = [cal_blocks + 4 + (s * 5) % 29 for s in range(b_slots)]

    batched = qi.QSAIndexer32BCache(
        mode="rb2_112_32b",
        b_slots=b_slots,
        cal_blocks=cal_blocks,
        chunk_blocks=32,
        seed=20261206,
    )
    singles = [
        qi.QSAIndexer32BCache(
            mode="rb2_112_32b",
            b_slots=1,
            cal_blocks=cal_blocks,
            chunk_blocks=32,
            seed=20261206,
        )
        for _ in range(b_slots)
    ]

    # Ragged prefill across all slots in one batched call, plus needle injection per slot
    k_by_slot: list[np.ndarray] = []
    q_np = (rng.standard_normal((b_slots, 2, 4, 128)) * 0.4).astype(np.float32)
    needles: list[int] = []
    for s, n_blk in enumerate(slot_lens):
        k_s = (rng.standard_normal((n_blk, 128)) * 0.5 + (0.2 * (s % 5) - 0.4)).astype(np.float32)
        needle_idx = (s * 7 + 3) % (n_blk - 2)
        k_s[needle_idx] = q_np[s, 1].mean(axis=0) * 6.0
        needles.append(needle_idx)
        k_by_slot.append(k_s)

    # First append 2/3 of each slot (crosses cal_blocks on some, stages on others), then append tail
    part1 = [(s, mx.array(k_by_slot[s][: slot_lens[s] - 6], dtype=mx.bfloat16)) for s in range(b_slots)]
    part2 = [(s, mx.array(k_by_slot[s][slot_lens[s] - 6 :], dtype=mx.bfloat16)) for s in range(b_slots)]
    batched.append_slots_blocks(part1)
    batched.append_slots_blocks(part2)

    for s in range(b_slots):
        singles[s].append_blocks(mx.array(k_by_slot[s], dtype=mx.bfloat16))

    assert batched.slot_n_blocks == slot_lens
    assert all(batched.slot_calibrated)
    # Exact 8x RAM cut (32 B/block vs 256 B/block BF16)
    assert batched.active_nbytes() == sum(slot_lens) * 32
    assert batched.r_mat_f16_mx is not None and batched.r_mat_f16_mx.shape == (128, 128)
    assert batched.mu_slots_mx is not None and batched.mu_slots_mx.shape == (b_slots, 128)

    # Score an arbitrary non-contiguous subset of slots (reversed order!)
    sub_slots = tuple(reversed(range(b_slots)))
    q_sub = mx.array(q_np[list(sub_slots)], dtype=mx.bfloat16)
    comp_sub = mx.array(
        [[slot_lens[s] - 3, slot_lens[s]] for s in sub_slots],
        dtype=mx.int32,
    )
    scores_b = batched.score_slots(q_sub, comp_sub, slot_ids=sub_slots)
    mx.eval(scores_b)
    scores_b_np = np.asarray(scores_b)

    for row_i, s in enumerate(sub_slots):
        n_blk = slot_lens[s]
        assert batched._keys_u64 is not None and singles[s]._keys_u64 is not None
        assert np.array_equal(
            np.asarray(batched._keys_u64[s, :n_blk, :]),
            np.asarray(singles[s]._keys_u64[0, :n_blk, :]),
        )
        s_ref = singles[s].score_blocks(
            mx.array(q_np[s : s + 1], dtype=mx.bfloat16),
            mx.array([n_blk - 3, n_blk], dtype=mx.int32),
        )
        mx.eval(s_ref)
        ref_np = np.asarray(s_ref[0])
        got_np = scores_b_np[row_i, :, :n_blk]
        # Causal tail masking matches exactly
        assert np.all(np.isneginf(scores_b_np[row_i, 0, n_blk - 3 :]))
        assert np.all(np.isneginf(scores_b_np[row_i, 1, n_blk:]))
        max_diff = float(np.max(np.abs(got_np[1] - ref_np[1])))
        assert max_diff <= 1e-6, f"slot {s} max_diff={max_diff:.3e}"
        assert int(np.argmax(got_np[1])) == needles[s]


def test_batched_indexer_32b_independent_reset_rewind_snapshot_restore_cpu() -> None:
    """Verify 0.0 dynamic-state drift across independent slot reset, rewind, snapshot, and cross-slot restore."""
    rng = np.random.default_rng(808)
    b_slots = 4
    cache = qi.QSAIndexer32BCache(
        mode="rb2_112_32b", b_slots=b_slots, cal_blocks=16, chunk_blocks=32
    )
    ks = [
        mx.array((rng.standard_normal((28 + s * 4, 128)) * 0.5 + s * 0.25).astype(np.float32), dtype=mx.bfloat16)
        for s in range(b_slots)
    ]
    cache.append_slots_blocks([(s, ks[s]) for s in range(b_slots)])
    assert cache._keys_u64 is not None and cache.mu_slots_mx is not None

    # Capture peer slot 1 and slot 3 baselines before mutating slots 0 and 2
    u1_before = np.asarray(cache._keys_u64[1, : cache.slot_n_blocks[1], :]).copy()
    mu1_before = np.asarray(cache.mu_slots_mx[1]).copy()
    u3_before = np.asarray(cache._keys_u64[3, : cache.slot_n_blocks[3], :]).copy()
    u2_full = np.asarray(cache._keys_u64[2, : cache.slot_n_blocks[2], :]).copy()

    # Rewind slot 2 and re-append its tail -> 0.0 bit drift
    cache.rewind_slot(2, 20)
    assert cache.slot_n_blocks[2] == 20
    cache.append_blocks(ks[2][20:], slot_id=2)
    assert np.array_equal(np.asarray(cache._keys_u64[2, : cache.slot_n_blocks[2], :]), u2_full)

    # Snapshot slot 2, reset slot 0, restore slot 2's snapshot into slot 0 -> 0.0 cross-slot drift
    snap2 = cache.snapshot_slot(2)
    cache.reset_slots((0,))
    assert cache.slot_n_blocks[0] == 0 and not cache.slot_calibrated[0]
    assert cache.slot_calibrated[1] and cache.slot_calibrated[2] and cache.slot_calibrated[3]

    cache.restore_slot(0, snap2)
    assert cache.slot_calibrated[0] and cache.slot_n_blocks[0] == cache.slot_n_blocks[2]
    assert np.array_equal(np.asarray(cache._keys_u64[0, : cache.slot_n_blocks[0], :]), u2_full)
    assert np.array_equal(np.asarray(cache.mu_slots_mx[0]), np.asarray(cache.mu_slots_mx[2]))

    # Untouched peers (slots 1 and 3) have literally 0.0 drift
    assert np.array_equal(np.asarray(cache._keys_u64[1, : cache.slot_n_blocks[1], :]), u1_before)
    assert np.array_equal(np.asarray(cache.mu_slots_mx[1]), mu1_before)
    assert np.array_equal(np.asarray(cache._keys_u64[3, : cache.slot_n_blocks[3], :]), u3_before)

    # Reject mismatched seed restore into multi-slot cache
    bad_snap = qi.QSAIndexer32BSnapshot(
        mode="rb2_112_32b",
        compress_ratio=4,
        jensen_beta=0.0,
        axis_mode="pc1",
        cal_blocks=16,
        seed=999999,
        n_blocks=snap2.n_blocks,
        calibrated=True,
        keys_u64=snap2.keys_u64,
        mu_mx=snap2.mu_mx,
        r_mat_f16_mx=snap2.r_mat_f16_mx,
    )
    with pytest.raises(ValueError, match="seed="):
        cache.restore_slot(0, bad_snap)
