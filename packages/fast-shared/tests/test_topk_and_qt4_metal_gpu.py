"""Metal GPU parity tests for `fast_shared.topk_metal` (`Hist11Exact`) and `Q_TILE=4` `QSAIndexer32BCache` (`fs-pxdg`)."""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.qsa_indexer_32b import (
    QSAIndexer32BCache,
    indexer_rb2_112_batched_single_launch_metal,
    indexer_rb2_112_prefill_qt4_metal,
)
from fast_shared.topk_metal import (
    _argpartition_topk_fallback,
    hist11_fp16bin_topk_f32_metal,
)

_SKIP_GPU = os.environ.get("FAST_SILICON_CPU_ONLY") == "1" or not mx.metal.is_available()
pytestmark = pytest.mark.skipif(_SKIP_GPU, reason="Requires Apple Silicon Metal GPU")


@pytest.fixture(autouse=True)
def _gpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_default_device(prev)


def _float_to_ord32_np(x: np.ndarray) -> np.ndarray:
    raw = x.astype(np.float32, copy=False).view(np.uint32).copy()
    is_nan = np.isnan(x)
    raw[raw == 0x80000000] = 0
    ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
    ord32[is_nan] = 0xFFFFFFFF
    return ord32


def _assert_bit_exact_topk(
    scores_np: np.ndarray,
    cand_np: np.ndarray,
    comp_np: np.ndarray,
    k: int,
) -> None:
    r_cnt, n_cols = scores_np.shape
    for i in range(r_cnt):
        c = max(0, min(int(comp_np[i]), n_cols))
        cb = cand_np[i]
        if c <= k:
            assert cb.tolist() == [j if j < c else -1 for j in range(k)], (
                f"Short row {i} mismatch (c={c}, k={k}): {cb[:10]}"
            )
            continue
        sc = scores_np[i, :c]
        ord32 = _float_to_ord32_np(sc)
        valid = cb[cb >= 0]
        assert len(valid) == k and len(set(valid.tolist())) == k, f"Row {i} invalid count/dups"
        assert int(np.max(valid)) < c, f"Row {i} returned masked/OOB index"
        kth_ord = int(np.partition(ord32, -k)[-k])
        strict_must = set(np.flatnonzero(ord32 > kth_ord).tolist())
        c_set = set(valid.tolist())
        assert strict_must.issubset(c_set), f"Row {i} missed strict winners"
        assert int(np.min(ord32[valid])) >= kth_ord, f"Row {i} picked below k-th threshold"


@pytest.mark.parametrize("n_cols", [2049, 2050, 2051, 4096])
def test_hist11_metal_unaligned_n_and_adversarial_bit_exact_gpu(n_cols: int) -> None:
    """Verify packed_float4 alignment (`N % 4 != 0`), bit-level NaN, overflow fast-path, and 3-pass radix fallback."""
    rng = np.random.default_rng(100 + n_cols)
    t_rows = 64
    k = 512

    sc = (rng.standard_normal((t_rows, n_cols)).astype(np.float32) * 3.0)
    comp = np.full((t_rows,), n_cols, dtype=np.int32)

    # Row 0: All-equal constant tie row (constant overflow fast path)
    sc[0, :] = 1.5
    # Row 1: All-equal -0.0 / +0.0 signed zero mix
    sc[1, :] = 0.0
    sc[1, ::2] = -0.0
    # Row 2: >1024 distinct FP32 scores crammed inside ONE FP16 bin [1.0, 1.0004] -> triggers 3-pass MSB radix fallback!
    sc[2, :] = np.linspace(1.0, 1.0004, n_cols, dtype=np.float32)
    rng.shuffle(sc[2, :])
    # Row 3: Values > 65504.0f (all map to bin 2047 -> triggers 3-pass MSB radix fallback!) + +inf / -inf
    sc[3, :] = rng.uniform(70000.0, 1e9, size=n_cols).astype(np.float32)
    sc[3, 7] = np.inf
    sc[3, 19] = -np.inf
    # Row 4: Extreme negatives < -65504.0f + subnormals
    sc[4, :] = rng.uniform(-1e9, -70000.0, size=n_cols).astype(np.float32)
    sc[4, :600] = np.linspace(-1e-38, 1e-38, 600, dtype=np.float32)
    # Row 5: NaNs mixed with finite + +inf (matches MLX argpartition NaN > +inf via bit-level NaN check)
    sc[5, 11] = np.nan
    sc[5, 777] = np.nan
    sc[5, 1023] = np.inf
    # Row 6: Causal masked row with huge unmasked values beyond complete
    comp[6] = 1025
    sc[6, 1025:] = 1e20
    # Row 7: Short causal row (complete < k) with all -inf valid entries
    comp[7] = 123
    sc[7, :123] = -np.inf
    # Row 8: complete == 0
    comp[8] = 0
    # Row 9: negative complete
    comp[9] = -17

    sc_mx = mx.array(sc, dtype=mx.float32)
    comp_mx = mx.array(comp, dtype=mx.int32)
    got = hist11_fp16bin_topk_f32_metal(sc_mx, comp_mx, k=k, force_metal=True)
    ref = _argpartition_topk_fallback(sc_mx, comp_mx, k)
    mx.eval(got, ref)

    got_np = np.array(got, dtype=np.int32)
    ref_np = np.array(ref, dtype=np.int32)
    _assert_bit_exact_topk(sc, got_np, comp, k)

    # Also verify exact agreement with _argpartition_topk_fallback on finite & NaN rows
    for row_i in (5, 7, 8, 9):
        if row_i in (7, 8, 9):
            assert got_np[row_i].tolist() == ref_np[row_i].tolist()
        else:
            # Both Metal and MLX argpartition must include the NaN indices (11, 777) and +inf (1023)
            for idx_req in (11, 777, 1023):
                assert idx_req in set(got_np[row_i].tolist())
                assert idx_req in set(ref_np[row_i].tolist())


def test_qt4_prefill_scorer_and_select_blocks_prefill_gpu() -> None:
    """Verify Q_TILE=4 scorer & select_blocks_prefill with T%4!=0, jensen_beta>0, b_slots>=2, and out_len."""
    b_slots = 4
    n_blk = 1088
    cache = QSAIndexer32BCache(
        mode="rb2_112_32b",
        b_slots=b_slots,
        compress_ratio=4,
        cal_blocks=128,
        jensen_beta=0.25,
    )
    for s in range(b_slots):
        k_s = (mx.random.normal((n_blk, 128)) * 0.35 + (s * 0.05)).astype(mx.bfloat16)
        cache.append_blocks(k_s, slot_id=s)
    mx.eval(*cache.arrays())

    # T=19 (T % 4 == 3, exercises tail tmax=3 and t0 >= T guard), active slots subset (3, 1)
    t_len = 19
    slots = (3, 1)
    iq = (mx.random.normal((2, t_len, 4, 128)) * 0.35).astype(mx.bfloat16)
    comp = mx.array(
        np.stack(
            [
                np.clip(np.arange(n_blk - t_len + 1, n_blk + 1, dtype=np.int32), 1, n_blk),
                np.clip(np.arange(600, 600 + t_len, dtype=np.int32), 1, n_blk),
            ],
            axis=0,
        ),
        dtype=mx.int32,
    )
    mx.eval(iq, comp)

    sc_qt4 = cache.score_slots(iq, comp, slot_ids=slots, out_len=n_blk)
    sc_ref = indexer_rb2_112_batched_single_launch_metal(
        iq,
        cache.mu_slots_mx,
        cache.r_mat_f16_mx,
        cache._keys_u64,
        comp,
        mx.array(slots, dtype=mx.uint32),
        jensen_beta=cache.jensen_beta,
        out_len=n_blk,
        k_tile=2,
        jensen_mode=cache.jensen_mode,
    )
    mx.eval(sc_qt4, sc_ref)

    q_np = np.array(sc_qt4, dtype=np.float32)
    r_np = np.array(sc_ref, dtype=np.float32)
    assert np.array_equal(np.isneginf(q_np), np.isneginf(r_np))
    fin = np.isfinite(r_np)
    assert float(np.max(np.abs(q_np[fin] - r_np[fin]))) == 0.0

    # Also check b_slots=1 select_blocks_prefill honoring out_len on GPU
    cache1 = QSAIndexer32BCache(mode="rb2_112_32b", b_slots=1, compress_ratio=4, cal_blocks=128, jensen_beta=0.25)
    k1 = (mx.random.normal((2051, 128)) * 0.35).astype(mx.bfloat16)
    cache1.append_blocks(k1)
    mx.eval(*cache1.arrays())
    iq1 = (mx.random.normal((1, 65, 4, 128)) * 0.35).astype(mx.bfloat16)  # T % 4 == 1
    comp1 = mx.array(np.arange(1900, 1965, dtype=np.int32)[None, :], dtype=mx.int32)
    blk_trim = cache1.select_blocks_prefill(iq1, comp1, block_topk=512, out_len=1950)
    mx.eval(blk_trim)
    bt_np = np.array(blk_trim[0], dtype=np.int32)
    assert bt_np.shape == (65, 512)
    assert int(np.max(bt_np)) < 1950


def test_hist11_valid_neginf_k_lt_complete_lt_n_gpu() -> None:
    """P1-1 GPU parity: Metal Hist11Exact and _argpartition_topk_fallback agree on valid -inf when k < complete < N."""
    k = 512
    n = 2051
    rng = np.random.default_rng(777)

    sc = np.full((3, n), 1e9, dtype=np.float32)  # huge masked tail beyond complete
    # Row 0: all valid [0..1023] are -inf, masked tail has +1e9 & NaN
    sc[0, :1024] = -np.inf
    sc[0, 1500] = np.nan
    # Row 1: 200 finite valid scores + 824 valid -inf scores (complete=1024, k=512)
    sc[1, :1024] = -np.inf
    fin_idx = rng.choice(1024, size=200, replace=False)
    sc[1, fin_idx] = rng.standard_normal(200).astype(np.float32)
    sc[1, 1024:] = np.inf
    # Row 2: complete=513 (barely > k=512) with 1 NaN, 1 +inf, 1 -0.0, rest -inf
    sc[2, :513] = -np.inf
    sc[2, 7] = np.nan
    sc[2, 250] = np.inf
    sc[2, 512] = -0.0

    comp = np.asarray([1024, 1024, 513], dtype=np.int32)
    sc_mx = mx.array(sc, dtype=mx.float32)
    comp_mx = mx.array(comp, dtype=mx.int32)

    got = hist11_fp16bin_topk_f32_metal(sc_mx, comp_mx, k=k, force_metal=True)
    ref = _argpartition_topk_fallback(sc_mx, comp_mx, k)
    mx.eval(got, ref)

    got_np = np.array(got, dtype=np.int32)
    ref_np = np.array(ref, dtype=np.int32)
    _assert_bit_exact_topk(sc, got_np, comp, k)
    _assert_bit_exact_topk(sc, ref_np, comp, k)

    # Explicitly confirm ZERO -1 entries in both Metal and fallback across all 3 rows
    assert int(np.sum(got_np < 0)) == 0
    assert int(np.sum(ref_np < 0)) == 0
    # Row 1: both must select all 200 finite indices + 312 valid -inf indices < 1024
    fin_set = set(fin_idx.tolist())
    assert fin_set.issubset(set(got_np[1].tolist()))
    assert fin_set.issubset(set(ref_np[1].tolist()))
    # Row 2: both must include {7 (NaN), 250 (+inf), 512 (-0.0)} + 509 valid -inf indices < 513
    for req in (7, 250, 512):
        assert req in set(got_np[2].tolist())
        assert req in set(ref_np[2].tolist())
