"""Metal GPU parity tests for `fast_qwen4._qsa_indexer_metal` (`fs-ojyr`) and `Qwen4QSAIndexer` wiring."""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4._qsa_indexer_metal import (
    _reference_score_and_mask,
    fused_qsa_indexer_score_and_mask_metal,
)
from fast_qwen4.qsa import Qwen4QSAIndexer
from fast_shared.qsa_indexer_32b import QSAIndexer32BCache
from fast_shared.topk_metal import _argpartition_topk_fallback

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


@pytest.mark.parametrize(
    ("b_sz", "t_sz", "n_sz"),
    [
        (0, 32, 1024),   # P2-2: empty batch guard
        (1, 1, 513),     # tail T=1, unaligned N
        (1, 17, 1025),   # tail T < BM=32, unaligned N
        (1, 33, 2051),   # BM + 1 tail row, unaligned N % 64 != 0
        (4, 64, 2050),   # batched grid.z > 1, unaligned N
    ],
)
def test_fused_qsa_indexer_score_metal_parity_gpu(b_sz: int, t_sz: int, n_sz: int) -> None:
    """Verify fused BF16 simdgroup_matrix 4-head scorer matches FP32 reference across tail/batched/masked tiles."""
    q = (mx.random.normal((b_sz, 4, t_sz, 128)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((b_sz, n_sz, 128)) * 0.4).astype(mx.bfloat16)
    if b_sz == 0:
        comp = mx.zeros((0, t_sz), dtype=mx.int32)
        out = fused_qsa_indexer_score_and_mask_metal(q, k, comp, force_metal=True)
        mx.eval(out)
        assert out.shape == (0, t_sz, n_sz) and out.dtype == mx.float32
        return

    comp_rows = []
    for bi in range(b_sz):
        if bi == 1:
            # Include an all-masked batch row (exercises causal early-exit tile skip)
            comp_rows.append(np.zeros((t_sz,), dtype=np.int32))
        else:
            start_c = max(0, n_sz - t_sz - bi * 19)
            comp_rows.append(np.clip(np.arange(start_c, start_c + t_sz, dtype=np.int32), 0, n_sz))
    comp = mx.array(np.stack(comp_rows, axis=0), dtype=mx.int32)
    mx.eval(q, k, comp)

    got = fused_qsa_indexer_score_and_mask_metal(q, k, comp, force_metal=True)
    ref = _reference_score_and_mask(q, k, comp)
    mx.eval(got, ref)

    g_np = np.array(got, dtype=np.float32)
    r_np = np.array(ref, dtype=np.float32)
    assert np.array_equal(np.isneginf(g_np), np.isneginf(r_np))
    fin = np.isfinite(r_np)
    if np.any(fin):
        assert float(np.max(np.abs(g_np[fin] - r_np[fin]))) <= 2e-3


def test_qwen4_qsa_indexer_select_and_select_32b_metal_e2e_gpu() -> None:
    """Verify end-to-end `Qwen4QSAIndexer.select` (fs-ojyr + fs-pxdg) and `select_32b` on GPU."""
    indexer = Qwen4QSAIndexer(
        hidden_size=128,
        n_heads=4,
        head_dim=128,
        compress_ratio=4,
        block_topk=512,
    )
    mx.eval(indexer.parameters())

    b, t, n = 1, 65, 2051  # T >= 64, N >= 2048, both unaligned!
    queries = (mx.random.normal((b, t, 4, 128)) * 0.35).astype(mx.bfloat16)
    pooled = (mx.random.normal((b, n, 128)) * 0.35).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(n * 4 - t, n * 4, dtype=mx.int32)[None, None, :], (3, b, t))
    ends = mx.arange(n * 4 - t + 1, n * 4 + 1, dtype=mx.int32)[None, :]
    padding = mx.zeros((b,), dtype=mx.int32)
    mx.eval(queries, pooled, pos, ends, padding)

    query_rot = indexer.rotary_emb(indexer.q_layernorm(queries).transpose(0, 2, 1, 3), pos)
    complete = mx.maximum(ends - padding[:, None], 0) // 4
    ref_sc = _reference_score_and_mask(query_rot, pooled, complete)
    ref_blk = _argpartition_topk_fallback(ref_sc, complete, 512)

    sel = indexer.select(queries, pooled, pos, ends, padding, n * 4)
    mx.eval(ref_sc, ref_blk, sel.blocks)
    sc_np = np.array(ref_sc[0], dtype=np.float32)
    rb_np = np.array(ref_blk[0], dtype=np.int32)
    sb_np = np.array(sel.blocks[0], dtype=np.int32)
    for ti in range(t):
        r_sum = float(np.sum(sc_np[ti, rb_np[ti]], dtype=np.float64))
        s_sum = float(np.sum(sc_np[ti, sb_np[ti]], dtype=np.float64))
        assert abs(r_sum - s_sum) <= 1e-4

    # Also verify select_32b with Hist11Exact + Q_TILE=4
    cache32 = QSAIndexer32BCache(mode="rb2_112_32b", compress_ratio=4, cal_blocks=256, jensen_beta=0.25)
    cache32.append_blocks(pooled[0])
    mx.eval(*cache32.arrays())

    sel32 = indexer.select_32b(queries, cache32, pos, ends, padding, n * 4)
    sc32 = cache32.score_blocks(mx.contiguous(query_rot.transpose(0, 2, 1, 3)), complete[0])
    ref32 = _argpartition_topk_fallback(sc32, complete, 512)
    mx.eval(sel32.blocks, sc32, ref32)
    sc32_np = np.array(sc32[0], dtype=np.float32)
    r32_np = np.array(ref32[0], dtype=np.int32)
    s32_np = np.array(sel32.blocks[0], dtype=np.int32)
    for ti in range(t):
        assert abs(
            float(np.sum(sc32_np[ti, r32_np[ti]], dtype=np.float64))
            - float(np.sum(sc32_np[ti, s32_np[ti]], dtype=np.float64))
        ) == 0.0
