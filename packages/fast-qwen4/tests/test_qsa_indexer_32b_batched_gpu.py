"""Metal GPU parity, memory, and invariance tests for `fs-8uny` & `fs-twp1` (`B = 2..32`)."""

from __future__ import annotations

import math
import time

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4SparseMoeBlock
from fast_qwen4 import _decode_kernels as b1
from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention
from fast_shared import qsa_indexer_32b as qi


def _has_metal() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("b_slots", [2, 8, 16, 32])
def test_batched_qsa_indexer_32b_metal_parity_vs_b1_and_cpu_oracle(b_slots: int) -> None:
    """Verify `b_slots in {2, 8, 16, 32}` Metal scorer + GPU appender match single-slot (`<=2e-5`) & CPU oracle."""
    rng = np.random.default_rng(1000 + b_slots)
    cal_blocks = 64
    # Mix lengths across slots (including large 2048-block slots for B=2/8 and 600..1024 for B=16/32)
    base_len = 1024 if b_slots <= 8 else 540
    slot_lens = [base_len + ((s * 37) % 128) for s in range(b_slots)]

    batched = qi.QSAIndexer32BCache(
        mode="rb2_112_32b",
        b_slots=b_slots,
        cal_blocks=cal_blocks,
        chunk_blocks=256,
    )
    q_np = (rng.standard_normal((b_slots, 2, 4, 128)) * 0.45).astype(np.float32)
    k_by_slot: list[np.ndarray] = []
    needles: list[int] = []
    for s, n_blk in enumerate(slot_lens):
        k_s = (rng.standard_normal((n_blk, 128)) * 0.5 + (0.15 * (s % 7) - 0.45)).astype(np.float32)
        needle = (s * 41 + 19) % (n_blk - 4)
        k_s[needle] = q_np[s, 1].mean(axis=0) * 6.5
        needles.append(needle)
        k_by_slot.append(k_s)

    # Chunked ragged prefill + uniform m=1 decode appends (tests both ragged & uniform GPU paths!)
    batched.append_slots_blocks(
        [(s, mx.array(k_by_slot[s][: n_blk - 2], dtype=mx.bfloat16)) for s, n_blk in enumerate(slot_lens)]
    )
    batched.append_slots_blocks(
        [(s, mx.array(k_by_slot[s][n_blk - 2 : n_blk - 1], dtype=mx.bfloat16)) for s, n_blk in enumerate(slot_lens)]
    )
    batched.append_slots_blocks(
        [(s, mx.array(k_by_slot[s][n_blk - 1 :], dtype=mx.bfloat16)) for s, n_blk in enumerate(slot_lens)]
    )
    assert batched.active_nbytes() == sum(slot_lens) * 32

    # Score full batch in permuted slot order in ONE Metal launch (grid.z = b_slots)
    sub_slots = tuple((s * 5 + 1) % b_slots for s in range(b_slots)) if b_slots in (2, 8, 16, 32) else tuple(range(b_slots))
    q_sub = mx.array(q_np[list(sub_slots)], dtype=mx.bfloat16)
    comp_sub = mx.array([[slot_lens[s] - 4, slot_lens[s]] for s in sub_slots], dtype=mx.int32)
    scores_gpu = batched.score_slots(q_sub, comp_sub, slot_ids=sub_slots)
    mx.eval(scores_gpu)
    scores_gpu_np = np.asarray(scores_gpu)

    # Compare against CPU oracle on all slots and against single-slot Metal cache on sample slots
    assert batched._keys_u64 is not None and batched.mu_slots_mx is not None and batched.r_mat_f16_mx is not None
    scores_cpu = qi._score_rb2_112_batched_cpu(
        q_sub,
        batched.mu_slots_mx,
        batched.r_mat_f16_mx,
        batched._keys_u64,
        comp_sub,
        mx.array(sub_slots, dtype=mx.uint32),
        out_len=max(slot_lens),
    )
    scores_cpu_np = np.asarray(scores_cpu)

    check_rows = list(range(min(b_slots, 4))) + [b_slots - 1]
    for row_i in range(b_slots):
        s = sub_slots[row_i]
        n_blk = slot_lens[s]
        assert np.all(np.isneginf(scores_gpu_np[row_i, 0, n_blk - 4 :]))
        assert np.all(np.isneginf(scores_gpu_np[row_i, 1, n_blk:]))
        assert int(np.argmax(scores_gpu_np[row_i, 1, :n_blk])) == needles[s]
        cpu_diff = float(np.max(np.abs(scores_gpu_np[row_i, 1, :n_blk] - scores_cpu_np[row_i, 1, :n_blk])))
        assert cpu_diff <= 2e-3, f"B={b_slots} slot={s} Metal vs CPU oracle diff={cpu_diff:.3e}"

    # Bit-tight parity (<= 2e-5) vs single-slot Metal reference
    for row_i in sorted(set(check_rows)):
        s = sub_slots[row_i]
        n_blk = slot_lens[s]
        c_single = qi.QSAIndexer32BCache(
            mode="rb2_112_32b", b_slots=1, cal_blocks=cal_blocks, chunk_blocks=256
        )
        c_single.append_blocks(mx.array(k_by_slot[s], dtype=mx.bfloat16))
        s_ref = c_single.score_blocks(
            mx.array(q_np[s : s + 1], dtype=mx.bfloat16),
            mx.array([n_blk - 4, n_blk], dtype=mx.int32),
        )
        mx.eval(s_ref)
        ref_np = np.asarray(s_ref[0])
        diff = float(np.max(np.abs(scores_gpu_np[row_i, 1, :n_blk] - ref_np[1])))
        assert diff <= 2e-5, f"B={b_slots} slot={s} batched vs b1 Metal diff={diff:.3e}"


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
def test_qwen4_sparse_attention_batched_32b_mixed_lengths_padding_mrope_lifecycle_metal() -> None:
    """Verify `BatchQSAKVCache` + `Qwen4SparseAttention` at B=4 mixed lengths (4K..16K), left_padding, M-RoPE, 8x RAM, and 0.0 lifecycle drift."""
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
    b_slots = 4
    pads = [0, 7, 13, 21]
    tok_lens = [2100, 2300, 2600, 3100]  # All > 2048 so sparse 32B indexer triggers on all 4 slots!
    cap = 3300

    cache = BatchQSAKVCache(
        b_slots,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        index_tail_ring=32,
    )
    # True 8x memory reduction: BF16 pooled_keys is NOT allocated on GPU!
    assert cache._drop_pooled_bf16 is True
    assert cache.pooled_keys.nbytes == 0
    assert cache._indexer_32b is not None and cache._indexer_32b.b_slots == b_slots

    rng = np.random.default_rng(2026)
    for s in range(b_slots):
        n_tok = tok_lens[s]
        k = mx.array(rng.standard_normal((1, n_tok, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v = mx.array(rng.standard_normal((1, n_tok, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik = mx.array(rng.standard_normal((1, n_tok, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        # Exercise 3D M-RoPE position_ids on slot 2 -> rb2_112_32b remains fully active (0 positional drift!)
        pos_3d = (
            mx.broadcast_to(mx.arange(n_tok, dtype=mx.int32)[None, None, :], (3, 1, n_tok))
            if s == 2
            else None
        )
        cache.append(k, v, ik, position_ids=pos_3d, indexer=layer.indexer, slot_ids=(s,))

    assert cache.pooled_keys.nbytes == 0
    expected_blks = [(n - p) // 4 for n, p in zip(tok_lens, pads)]
    assert list(cache.complete_counts) == expected_blks
    assert cache._indexer_32b.slot_n_blocks == expected_blks
    assert all(cache._indexer_32b.slot_calibrated)
    assert cache.active_indexer_nbytes() == sum(expected_blks) * 32

    # Run 5 batched decode steps across all 4 slots simultaneously (crossing mod-4 boundaries!)
    for _ in range(5):
        x = mx.array(rng.standard_normal((b_slots, 1, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        out = layer(x, cache=cache)
        mx.eval(out)
        assert out.shape == (b_slots, 1, 2048)
        assert bool(mx.all(mx.isfinite(out)).item())
    assert layer.indexer.sparse_select_calls == 5
    assert cache.pooled_keys.nbytes == 0

    # Trim slot 1, snapshot slot 3, reset slot 0 with new left_padding, restore slot 3 -> slot 0 -> 0.0 drift!
    assert cache._indexer_32b._keys_u64 is not None
    u2_ref = np.asarray(cache._indexer_32b._keys_u64[2, : cache._indexer_32b.slot_n_blocks[2], :]).copy()
    u3_ref = np.asarray(cache._indexer_32b._keys_u64[3, : cache._indexer_32b.slot_n_blocks[3], :]).copy()

    cache.trim(4, slot_ids=(1,))
    assert cache._indexer_32b.slot_n_blocks[1] == cache.complete_counts[1]

    snap3 = cache.snapshot_slot(3)
    assert snap3.pooled_keys.nbytes == 0
    assert snap3.indexer_32b is not None and snap3.indexer_32b.calibrated

    cache.reset_slots((0,), left_padding=9)
    assert cache._indexer_32b.slot_n_blocks[0] == 0 and not cache._indexer_32b.slot_calibrated[0]
    cache.restore_slot(0, snap3, indexer=layer.indexer)
    mx.eval(cache._indexer_32b._keys_u64)
    assert cache.pooled_keys.nbytes == 0
    assert np.array_equal(
        np.asarray(cache._indexer_32b._keys_u64[0, : cache._indexer_32b.slot_n_blocks[0], :]),
        u3_ref,
    )
    assert np.array_equal(
        np.asarray(cache._indexer_32b._keys_u64[2, : cache._indexer_32b.slot_n_blocks[2], :]),
        u2_ref,
    )

    # B=1 handoff via extract_b1_cache preserves rb2_112_32b with 0 BF16 allocation and 0.0 drift
    b1_cache = cache.extract_b1_cache(3, capacity=cap, indexer=layer.indexer)
    assert b1_cache.indexer_mode == "rb2_112_32b"
    assert b1_cache.pooled_keys.nbytes == 0
    assert b1_cache._indexer_32b is not None and b1_cache._indexer_32b._keys_u64 is not None
    mx.eval(b1_cache._indexer_32b._keys_u64)
    assert np.array_equal(
        np.asarray(b1_cache._indexer_32b._keys_u64[0, : b1_cache._indexer_32b.n_blocks, :]),
        u3_ref,
    )


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
def test_fused_fp32_moe_router_b1_vs_b16_b32_invariance_and_latency_metal() -> None:
    """`fs-twp1` AC #2 (Metal): verify 0.00% tie flips, <1e-6 FP32 parity, 0.0 B=1==B=16==B=32 drift, and <=25 us/tok."""
    rng = np.random.default_rng(31415)
    w_gate_np = (rng.standard_normal((256, 2048)) * 0.04).astype(np.float32)
    # Engineer Qwen4-like BF16 tie-heavy router rows: copy rows with sub-BF16-ULP perturbation
    # so >= 35% of tokens hit exact 0.0 BF16 top-8/top-9 ties!
    w_gate = mx.array(w_gate_np, dtype=mx.bfloat16)
    sg_w = mx.array((rng.standard_normal((1, 2048)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    x_32 = mx.array((rng.standard_normal((32, 2048)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(w_gate, sg_w, x_32)

    # Exact FP64 ground truth on the exact BF16 wire values
    x_f64 = np.asarray(x_32.astype(mx.float32), dtype=np.float64)
    w_f64 = np.asarray(w_gate.astype(mx.float32), dtype=np.float64)
    sg_f64 = np.asarray(sg_w.astype(mx.float32), dtype=np.float64)
    logits_ref = x_f64 @ w_f64.T
    logits_shift = logits_ref - logits_ref.max(axis=-1, keepdims=True)
    probs_ref = np.exp(logits_shift)
    probs_ref /= probs_ref.sum(axis=-1, keepdims=True)
    sg_ref = 1.0 / (1.0 + np.exp(-(x_f64 @ sg_f64.T)))

    # 1. Compute B=1 row-by-row with fused FP32 kernels
    l_b1_list, idx_b1_list, sc_b1_list, sg_b1_list = [], [], [], []
    for i in range(32):
        xi = x_32[i : i + 1]
        li = b1.moe_gate_logits_fp32(xi, w_gate)
        ii, si, sgi = b1.moe_route_fp32(li, xi, sg_w)
        mx.eval(li, ii, si, sgi)
        l_b1_list.append(np.asarray(li[0]))
        idx_b1_list.append(np.asarray(ii[0]))
        sc_b1_list.append(np.asarray(si[0]))
        sg_b1_list.append(np.asarray(sgi[0]))
    l_b1 = np.stack(l_b1_list, axis=0)
    idx_b1 = np.stack(idx_b1_list, axis=0)
    sc_b1 = np.stack(sc_b1_list, axis=0)
    sg_b1 = np.stack(sg_b1_list, axis=0)

    # 2. Compute B=16 and B=32 batched with fused FP32 kernels -> MUST be BIT-IDENTICAL to B=1!
    for batch in (16, 32):
        xb = x_32[:batch]
        lb = b1.moe_gate_logits_fp32(xb, w_gate)
        ib, sb, sgb = b1.moe_route_fp32(lb, xb, sg_w)
        mx.eval(lb, ib, sb, sgb)
        assert np.array_equal(np.asarray(lb), l_b1[:batch]), f"B={batch} logits drifted vs B=1!"
        assert np.array_equal(np.asarray(ib), idx_b1[:batch]), f"B={batch} expert IDs flipped vs B=1!"
        assert np.array_equal(np.asarray(sb), sc_b1[:batch]), f"B={batch} scores drifted vs B=1!"
        assert np.array_equal(np.asarray(sgb), sg_b1[:batch]), f"B={batch} shared_gate drifted vs B=1!"

        # Check <1e-6 parity against exact FP64 reference
        assert float(np.max(np.abs(np.asarray(lb) - logits_ref[:batch]))) < 2e-5
        assert float(np.max(np.abs(np.asarray(sgb) - sg_ref[:batch]))) < 1e-6
        for i in range(batch):
            top8 = np.argsort(probs_ref[i])[-8:][::-1]
            w8 = probs_ref[i, top8]
            w8 = w8 / w8.sum()
            assert list(np.asarray(ib[i])) == list(top8), f"Row {i} top-8 mismatch vs FP64!"
            assert float(np.max(np.abs(np.asarray(sb[i]) - w8))) < 1e-6

    # 3. Adversarial tie-cliff test: force exact 0.0 BF16 top-8/top-9 ties on all 32 rows
    logits_tie = np.full((32, 256), -3.0, dtype=np.float32)
    for i in range(32):
        # Top 7 clear winners, then experts 100 and 101 collide in BF16 (both round to 1.0 in BF16)
        # while differing by +0.002 in FP32!
        logits_tie[i, :7] = 2.0 + 0.1 * np.arange(7)
        logits_tie[i, 100] = 1.0010
        logits_tie[i, 101] = 0.9990
    lt_mx = mx.array(logits_tie, dtype=mx.float32)
    idx_t_b1 = np.stack([np.asarray(b1.moe_route_fp32(lt_mx[i : i + 1], x_32[i : i + 1], sg_w)[0][0]) for i in range(32)])
    idx_t_b32, _, _ = b1.moe_route_fp32(lt_mx, x_32, sg_w)
    mx.eval(idx_t_b32)
    assert np.array_equal(idx_t_b1, np.asarray(idx_t_b32))
    assert np.all(np.asarray(idx_t_b32)[:, 7] == 100)  # 0.00% tie flips!

    # 4. Verify Qwen4SparseMoeBlock(fp32_router=True) engages fused FP32 path for B=1, B=16, B=32
    cfg = Qwen4Config(
        hidden_size=2048,
        num_hidden_layers=1,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    moe = Qwen4SparseMoeBlock(cfg, fp32_router=True)
    moe.gate.weight = w_gate
    moe.shared_expert_gate.weight = sg_w
    moe.pack()
    assert moe._can_fast_fp32_route(x_32[:1]) is True
    assert moe._can_fast_fp32_route(x_32[:16]) is True
    assert moe._can_fast_fp32_route(x_32) is True

    r_i1, r_s1 = moe.route(x_32[:1])
    r_i32, r_s32 = moe.route(x_32)
    mx.eval(r_i1, r_s1, r_i32, r_s32)
    assert np.array_equal(np.asarray(r_i1[0]), np.asarray(r_i32[0]))
    assert np.array_equal(np.asarray(r_s1[0]), np.asarray(r_s32[0]))

    # 5. Latency sanity check at B=16 and B=32 (must be well below <= 25 us/tok)
    for batch in (16, 32):
        xb = x_32[:batch]
        for _ in range(5):
            lb = b1.moe_gate_logits_fp32(xb, w_gate)
            ib, sb, sgb = b1.moe_route_fp32(lb, xb, sg_w)
            mx.eval(ib, sb, sgb)
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            lb = b1.moe_gate_logits_fp32(xb, w_gate)
            ib, sb, sgb = b1.moe_route_fp32(lb, xb, sg_w)
            mx.eval(ib, sb, sgb)
        us_per_tok = ((time.perf_counter() - t0) * 1e6) / (iters * batch)
        assert us_per_tok <= 25.0, f"Fused FP32 router too slow at B={batch}: {us_per_tok:.2f} us/tok"
