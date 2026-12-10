"""Pure-CPU contract & fallback tests for `fast_shared.topk_metal` and `QSAIndexer32BCache.select_blocks_prefill` (`fs-pxdg`)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import topk_metal as tm
from fast_shared.qsa_indexer_32b import QSAIndexer32BCache
from fast_shared.topk_metal import (
    BATCHED_DECODE_TOPK_MIN_COLS,
    BATCHED_DECODE_TOPK_MIN_ROWS,
    PREFILL_TOPK_MIN_COLS,
    PREFILL_TOPK_MIN_ROWS,
    hist11_fp16bin_topk_f32_metal,
    should_use_hist11_topk_metal,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def test_should_use_hist11_topk_metal_gate_boundaries_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Row-58 decode guard (B=1 T=1 never routed) and prefill/batched-decode thresholds."""
    # On CPU device, gate is always False
    assert should_use_hist11_topk_metal(512, 8192, 512) is False

    # Simulate GPU Metal available to test exact size boundaries
    monkeypatch.setattr(tm, "_is_gpu_metal", lambda: True)
    assert PREFILL_TOPK_MIN_ROWS == 64
    assert PREFILL_TOPK_MIN_COLS == 2048
    assert BATCHED_DECODE_TOPK_MIN_ROWS == 16
    assert BATCHED_DECODE_TOPK_MIN_COLS == 8192

    # Decode B=1..8 MUST stay on mx.argpartition (Row 58 dead-end guard)
    assert should_use_hist11_topk_metal(1, 32768, 512) is False
    assert should_use_hist11_topk_metal(8, 32768, 512) is False
    assert should_use_hist11_topk_metal(15, 32768, 512) is False

    # Batched decode B>=16 at N>=8192 enabled; below N=8192 stays on argpartition
    assert should_use_hist11_topk_metal(16, 8191, 512) is False
    assert should_use_hist11_topk_metal(16, 8192, 512) is True
    assert should_use_hist11_topk_metal(32, 16384, 512) is True

    # Prefill T>=64 at N>=2048 enabled; below T=64 or N=2048 disabled
    assert should_use_hist11_topk_metal(63, 2048, 512) is False
    assert should_use_hist11_topk_metal(64, 2047, 512) is False
    assert should_use_hist11_topk_metal(64, 2048, 512) is True
    assert should_use_hist11_topk_metal(512, 32768, 512) is True

    # N <= k or invalid k disabled
    assert should_use_hist11_topk_metal(64, 2048, 2048) is False
    assert should_use_hist11_topk_metal(64, 2048, 0) is False


def test_hist11_topk_cpu_fallback_parity_and_edge_cases_cpu() -> None:
    """Verify CPU fallback handles 2D/3D inputs, N < k, complete < k, ties, NaN/Inf, and validation."""
    rng = np.random.default_rng(77)

    # 3D [B=2, T=5, N=32] with k=8 including short causal rows and ties
    sc_np = rng.standard_normal((2, 5, 32)).astype(np.float32)
    sc_np[0, 0, :] = 2.0  # all-equal tie row
    sc_np[1, 1, 3] = np.inf
    sc_np[1, 2, 7] = -np.inf
    comp_np = np.asarray([[32, 4, 0, 8, 17], [32, 32, 10, 1, 32]], dtype=np.int32)
    for b in range(2):
        for t in range(5):
            if comp_np[b, t] < 32:
                sc_np[b, t, comp_np[b, t] :] = -np.inf

    got = hist11_fp16bin_topk_f32_metal(
        mx.array(sc_np), mx.array(comp_np), k=8
    )
    mx.eval(got)
    assert got.shape == (2, 5, 8)
    assert got.dtype == mx.int32
    got_np = np.array(got)

    for b in range(2):
        for t in range(5):
            c = int(comp_np[b, t])
            row = got_np[b, t]
            if c <= 8:
                assert set(row[row >= 0].tolist()) == set(range(c))
                assert int(np.sum(row < 0)) == 8 - c
            else:
                valid = row[row >= 0]
                assert len(valid) == 8 and len(set(valid.tolist())) == 8
                kth = float(np.partition(sc_np[b, t, :c], -8)[-8])
                assert float(np.min(sc_np[b, t, valid])) >= kth

    # N < k with complete > N must clamp to N and never return OOB indices >= N
    short_oob = hist11_fp16bin_topk_f32_metal(
        mx.ones((3, 5), dtype=mx.float32),
        mx.array([10, 5, 3], dtype=mx.int32),
        k=8,
    )
    mx.eval(short_oob)
    assert short_oob.shape == (3, 8)
    s_np = np.array(short_oob)
    assert set(s_np[0][s_np[0] >= 0].tolist()) == {0, 1, 2, 3, 4} and int(np.sum(s_np[0] < 0)) == 3
    assert set(s_np[1][s_np[1] >= 0].tolist()) == {0, 1, 2, 3, 4} and int(np.sum(s_np[1] < 0)) == 3
    assert set(s_np[2][s_np[2] >= 0].tolist()) == {0, 1, 2} and int(np.sum(s_np[2] < 0)) == 5

    # Unmasked huge scores beyond complete, all -inf valid rows with complete <= k, and negative complete
    adv_sc = np.full((3, 12), 1000.0, dtype=np.float32)
    adv_sc[0, :6] = np.asarray([1.0, 5.0, 2.0, 6.0, 3.0, 4.0], dtype=np.float32)
    adv_sc[1, :3] = -np.inf  # valid entries all -inf with complete=3 <= k=4
    adv_comp = np.asarray([6, 3, -5], dtype=np.int32)
    adv_got = hist11_fp16bin_topk_f32_metal(
        mx.array(adv_sc, dtype=mx.float32),
        mx.array(adv_comp, dtype=mx.int32),
        k=4,
    )
    mx.eval(adv_got)
    ag = np.array(adv_got)
    # Row 0: columns 6..11 (value 1000.0) must be masked out -> exact top-4 from [0..5] is {1, 3, 4, 5}
    assert set(ag[0].tolist()) == {1, 3, 4, 5}
    # Row 1: complete=3 <= k=4 with all -inf valid scores -> exact [0, 1, 2, -1]
    assert ag[1].tolist() == [0, 1, 2, -1]
    # Row 2: negative complete -> all -1
    assert ag[2].tolist() == [-1, -1, -1, -1]

    # Empty leading dim
    empty = hist11_fp16bin_topk_f32_metal(mx.zeros((0, 16), dtype=mx.float32), k=4)
    mx.eval(empty)
    assert empty.shape == (0, 4)

    # Validation errors
    with pytest.raises(ValueError, match="positive"):
        hist11_fp16bin_topk_f32_metal(mx.zeros((2, 8), dtype=mx.float32), k=0)
    with pytest.raises(ValueError, match="leading shape"):
        hist11_fp16bin_topk_f32_metal(
            mx.zeros((2, 8), dtype=mx.float32),
            mx.zeros((3,), dtype=mx.int32),
            k=4,
        )


def test_qsa_indexer_32b_select_blocks_prefill_cpu() -> None:
    """Verify `QSAIndexer32BCache.select_blocks_prefill` matches `score_blocks + argpartition` on CPU."""
    cache = QSAIndexer32BCache(mode="rb2_112_32b", compress_ratio=4, cal_blocks=16)
    k_blk = (mx.random.normal((64, 128)) * 0.35).astype(mx.bfloat16)
    cache.append_blocks(k_blk)

    iq = (mx.random.normal((1, 8, 4, 128)) * 0.35).astype(mx.bfloat16)
    comp = mx.array([4, 12, 16, 24, 32, 48, 60, 64], dtype=mx.int32)
    got = cache.select_blocks_prefill(iq, comp, block_topk=16)
    ref_sc = cache.score_blocks(iq, comp)
    ref_blk = mx.argpartition(ref_sc, kth=-16, axis=-1)[..., -16:]
    ref_blk = mx.where(ref_blk < comp[None, :, None], ref_blk.astype(mx.int32), -1)
    mx.eval(got, ref_blk, ref_sc)

    assert got.shape == (1, 8, 16)
    sc_np = np.array(ref_sc[0], dtype=np.float32)
    g_np = np.array(got[0], dtype=np.int32)
    r_np = np.array(ref_blk[0], dtype=np.int32)
    for t in range(8):
        c = int(comp[t].item())
        gv = g_np[t][g_np[t] >= 0]
        rv = r_np[t][r_np[t] >= 0]
        if c <= 16:
            assert set(gv.tolist()) == set(range(c))
        else:
            assert np.isclose(
                float(np.sum(sc_np[t, gv], dtype=np.float64)),
                float(np.sum(sc_np[t, rv], dtype=np.float64)),
                atol=1e-6,
            )

    # P2-3: verify out_len is honored on b_slots == 1 when slot_ids is None
    got_trim = cache.select_blocks_prefill(iq, comp, block_topk=16, out_len=24)
    mx.eval(got_trim)
    gt_np = np.array(got_trim[0], dtype=np.int32)
    assert gt_np.shape == (8, 16)
    assert int(np.max(gt_np)) < 24


def test_argpartition_fallback_valid_neginf_k_lt_complete_lt_n_cpu() -> None:
    """P1-1: valid -inf scores must strictly outrank masked (>= complete) slots when k < complete < N."""
    k = 4
    n = 12
    # Row 0: all valid [0..7] are -inf, masked [8..11] have +1e6/NaN -> must return 4 unique indices in [0..7], NO -1
    # Row 1: 2 finite valid scores + 6 valid -inf scores (complete=8, k=4) -> must pick both finites + 2 valid -inf in [0..7]
    # Row 2: valid [0..5] mix of NaN, +inf, -0.0, -inf (complete=6, k=4) -> NaN, +inf, -0.0 + 1 valid -inf in [0..5]
    sc = np.full((3, n), 1e6, dtype=np.float32)
    sc[0, :8] = -np.inf
    sc[0, 8] = np.nan
    sc[1, :8] = -np.inf
    sc[1, 2] = -5.0
    sc[1, 6] = 1.5
    sc[1, 8:] = np.inf
    sc[2, :6] = -np.inf
    sc[2, 1] = np.nan
    sc[2, 3] = np.inf
    sc[2, 5] = -0.0
    comp = np.asarray([8, 8, 6], dtype=np.int32)

    got = hist11_fp16bin_topk_f32_metal(
        mx.array(sc, dtype=mx.float32),
        mx.array(comp, dtype=mx.int32),
        k=k,
    )
    mx.eval(got)
    g = np.array(got, dtype=np.int32)
    assert g.shape == (3, k)

    # Row 0: all 4 returned indices must be distinct and strictly in [0, 8) (zero -1s)
    assert np.all((g[0] >= 0) & (g[0] < 8)) and len(set(g[0].tolist())) == k
    # Row 1: must contain both finite indices {2, 6} plus 2 valid -inf indices in [0, 8)
    s1 = set(g[1].tolist())
    assert {2, 6}.issubset(s1) and len(s1) == k and all(0 <= idx < 8 for idx in s1)
    # Row 2: must contain {1 (NaN), 3 (+inf), 5 (-0.0)} plus 1 valid -inf in [0, 6)
    s2 = set(g[2].tolist())
    assert {1, 3, 5}.issubset(s2) and len(s2) == k and all(0 <= idx < 6 for idx in s2)


def test_qt4_empty_inputs_and_nonpositive_out_len_cpu() -> None:
    """P2-2: empty inputs to qt4 scorer early-return cleanly; select_blocks_prefill rejects out_len <= 0."""
    from fast_shared.qsa_indexer_32b import indexer_rb2_112_prefill_qt4_metal

    mu = mx.zeros((1, 128), dtype=mx.float32)
    r_mat = mx.zeros((128, 128), dtype=mx.float16)
    keys = mx.zeros((1, 64, 4), dtype=mx.uint64)

    for b_act, t_len, out_len, exp_n in (
        (0, 4, 32, 32),
        (1, 0, 32, 32),
        (1, 4, 0, 0),
        (1, 4, -5, 0),
    ):
        q = mx.zeros((b_act, t_len, 4, 128), dtype=mx.bfloat16)
        comp = mx.zeros((b_act, t_len), dtype=mx.int32)
        slots = mx.zeros((b_act,), dtype=mx.uint32)
        out = indexer_rb2_112_prefill_qt4_metal(q, mu, r_mat, keys, comp, slots, out_len=out_len)
        mx.eval(out)
        assert out.shape == (b_act, t_len, exp_n)
        assert out.dtype == mx.float32

    for mode in ("rb2_112_32b", "composed_jensen_32b"):
        cache = QSAIndexer32BCache(mode=mode, compress_ratio=4, cal_blocks=16)
        cache.append_blocks((mx.random.normal((32, 128)) * 0.35).astype(mx.bfloat16))
        iq = (mx.random.normal((1, 4, 4, 128)) * 0.35).astype(mx.bfloat16)
        comp = mx.array([4, 8, 16, 24], dtype=mx.int32)
        for bad_len in (0, -1):
            with pytest.raises(RuntimeError, match="out_len must be positive"):
                cache.select_blocks_prefill(iq, comp, block_topk=8, out_len=bad_len)
