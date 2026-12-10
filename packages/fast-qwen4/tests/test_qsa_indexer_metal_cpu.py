"""Pure-CPU contract & fallback tests for `fast_qwen4._qsa_indexer_metal` (`fs-ojyr`) and `qsa.py` wiring."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import _qsa_indexer_metal as qim
from fast_qwen4._qsa_indexer_metal import (
    QSA_INDEXER_METAL_MIN_BT,
    QSA_INDEXER_METAL_MIN_N,
    QSA_INDEXER_METAL_MIN_T,
    fused_qsa_indexer_score_and_mask_metal,
    should_use_qsa_indexer_score_metal,
)
from fast_qwen4.qsa import Qwen4QSAIndexer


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


def test_should_use_qsa_indexer_score_metal_gate_boundaries_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact `(B, H=4, T, D=128)` and `N>=1024` dispatch boundaries for `fs-ojyr`."""
    q_ok = mx.zeros((1, 4, 32, 128), dtype=mx.bfloat16)
    k_ok = mx.zeros((1, 1024, 128), dtype=mx.bfloat16)

    # CPU device -> False
    assert should_use_qsa_indexer_score_metal(q_ok, k_ok) is False

    monkeypatch.setattr(qim, "_is_gpu_metal", lambda: True)
    assert QSA_INDEXER_METAL_MIN_T == 32
    assert QSA_INDEXER_METAL_MIN_N == 1024
    assert QSA_INDEXER_METAL_MIN_BT == 64

    # Eligible B=1 prefill boundary
    assert should_use_qsa_indexer_score_metal(q_ok, k_ok) is True
    # T=31, B=1 -> False; B=16, T=4 (B*T=64) -> True!
    assert should_use_qsa_indexer_score_metal(mx.zeros((1, 4, 31, 128), dtype=mx.bfloat16), k_ok) is False
    assert (
        should_use_qsa_indexer_score_metal(
            mx.zeros((16, 4, 4, 128), dtype=mx.bfloat16),
            mx.zeros((16, 1024, 128), dtype=mx.bfloat16),
        )
        is True
    )
    # N < 1024 -> False
    assert should_use_qsa_indexer_score_metal(q_ok, mx.zeros((1, 1023, 128), dtype=mx.bfloat16)) is False
    # Wrong dtype / heads / head_dim / batch mismatch -> False
    assert should_use_qsa_indexer_score_metal(mx.zeros((1, 4, 32, 128), dtype=mx.float32), k_ok) is False
    assert should_use_qsa_indexer_score_metal(mx.zeros((1, 2, 32, 128), dtype=mx.bfloat16), k_ok) is False
    assert should_use_qsa_indexer_score_metal(mx.zeros((1, 4, 32, 64), dtype=mx.bfloat16), mx.zeros((1, 1024, 64), dtype=mx.bfloat16)) is False
    assert should_use_qsa_indexer_score_metal(mx.zeros((2, 4, 32, 128), dtype=mx.bfloat16), k_ok) is False


def test_fused_qsa_indexer_score_cpu_fallback_and_select_wiring_cpu() -> None:
    """Verify CPU fallback and `Qwen4QSAIndexer.select` produce exact masked FP32 scores and blocks."""
    q = (mx.random.normal((2, 4, 9, 128)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((2, 32, 128)) * 0.4).astype(mx.bfloat16)
    comp = mx.array(
        [[4, 8, 12, 16, 20, 24, 28, 30, 32], [0, 1, 5, 10, 15, 20, 25, 31, 32]],
        dtype=mx.int32,
    )
    sc = fused_qsa_indexer_score_and_mask_metal(q, k, comp)
    ref = qim._reference_score_and_mask(q, k, comp)
    mx.eval(sc, ref)
    assert sc.shape == (2, 9, 32)
    assert sc.dtype == mx.float32
    sc_np = np.array(sc)
    ref_np = np.array(ref)
    assert np.array_equal(np.isneginf(sc_np), np.isneginf(ref_np))
    fin = np.isfinite(ref_np)
    assert float(np.max(np.abs(sc_np[fin] - ref_np[fin]))) == 0.0

    # End-to-end Qwen4QSAIndexer.select on CPU
    indexer = Qwen4QSAIndexer(
        hidden_size=64,
        n_heads=4,
        head_dim=128,
        compress_ratio=4,
        block_topk=8,
    )
    queries = (mx.random.normal((2, 6, 4, 128)) * 0.3).astype(mx.bfloat16)
    pooled = (mx.random.normal((2, 16, 128)) * 0.3).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(6, dtype=mx.int32)[None, None, :], (3, 2, 6))
    ends = mx.array([[16, 20, 24, 32, 48, 64], [8, 12, 16, 28, 44, 60]], dtype=mx.int32)
    padding = mx.array([0, 4], dtype=mx.int32)
    sel = indexer.select(queries, pooled, pos, ends, padding, 64)
    mx.eval(sel.blocks, sel.complete)
    assert sel.blocks.shape == (2, 6, 8)
    assert indexer.sparse_select_calls == 1
