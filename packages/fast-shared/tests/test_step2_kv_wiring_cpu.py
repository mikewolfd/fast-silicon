"""Pure-CPU / Metal-free-safe tests for Step 2 KV wiring (`fs-gadf`)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

from fast_gemma4.cli import build_parser as build_gemma4_parser
from fast_qwen3.cli import build_parser as build_qwen3_parser
from fast_qwen3.model import GrowingKVCache
from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache
from fast_shared.kv_quant import QuantizedKVCache


def test_gemma4_and_qwen3_cli_kv_flags() -> None:
    """Verify Gemma-4 exposes --kv-sketch-k/--kv-sketch-min-len and Qwen3 exposes --kv-i8."""
    g_args = build_gemma4_parser().parse_args(
        ["generate", "--kv-sketch-k", "1024", "--kv-sketch-min-len", "8192", "hello"]
    )
    assert g_args.kv_sketch_k == 1024
    assert g_args.kv_sketch_min_len == 8192

    g_srv = build_gemma4_parser().parse_args(["serve", "--kv-sketch-k", "512"])
    assert g_srv.kv_sketch_k == 512

    q_args = build_qwen3_parser().parse_args(["generate", "--kv-i8", "q4_quarot", "hello"])
    assert q_args.kv_i8 == "q4_quarot"
    q_def = build_qwen3_parser().parse_args(["generate", "hello"])
    assert q_def.kv_i8 == "auto"


def test_q4_quarot_default_bf16_window_in_kv_quant_and_qwen3() -> None:
    """Verify QuantizedKVCache(bf16_window='auto') and Qwen3 GrowingKVCache default Sink8+Hot32 ON for q4_quarot."""
    c_auto_q4 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window="auto")
    assert c_auto_q4.has_bf16_window is True
    assert c_auto_q4.n_sinks == 8 and c_auto_q4.n_hot == 32

    c_auto_q8 = QuantizedKVCache(step=32, bits=8, group_size=64, use_quarot=False, bf16_window="auto")
    assert c_auto_q8.has_bf16_window is False

    g_q4 = GrowingKVCache(kv_i8="q4_quarot")
    assert g_q4._qcache is not None and g_q4._qcache.has_bf16_window is True

    g_q4_sketch = GrowingKVCache(kv_i8="q4_quarot", kv_sketch_k=512)
    assert g_q4_sketch._qcache is not None and g_q4_sketch._qcache.has_bf16_window is False


def test_qwen4_qsa_q4_quarot_sink_hot_bf16_window_and_shared_prefix_broadcast() -> None:
    """Verify BatchQSAKVCache q4_quarot Sink4/8+Hot32 exact BF16 preservation & zero-copy [1, L_sys, ...] broadcast."""
    rng = np.random.default_rng(2026)
    b, t_len, h_kv, head_dim, idx_dim = 2, 72, 2, 128, 128
    k_np = rng.standard_normal((b, t_len, h_kv, head_dim)).astype(np.float32)
    v_np = rng.standard_normal((b, t_len, h_kv, head_dim)).astype(np.float32)
    # Inject massive outlier into sink token 0 and hot token -1 (where naive 4-bit would distort heavily)
    k_np[:, 0, :, 0] = 42.0
    v_np[:, -1, :, 3] = -37.0
    k_bf = mx.array(k_np, dtype=mx.bfloat16)
    v_bf = mx.array(v_np, dtype=mx.bfloat16)
    ik_bf = mx.array(rng.standard_normal((b, t_len, idx_dim)).astype(np.float32), dtype=mx.bfloat16)

    # Default bf16_window=True for q4_quarot with Sink4+Hot32
    cache = BatchQSAKVCache(
        b_slots=b,
        cap=128,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        index_head_dim=idx_dim,
        kv_mode="q4_quarot",
        n_sinks=4,
        n_hot=32,
    )
    assert cache.has_bf16_window is True and cache.n_sinks == 4 and cache.n_hot == 32
    cache.append(k_bf, v_bf, ik_bf)
    k_out, v_out = cache.dequantize_slot_kv((0, 1), t_len, include_shared_prefix=False)
    mx.eval(k_out, v_out)

    # Exact 0.0 BF16 drift on sinks [0:4] and hot tail [40:72]!
    assert float(mx.max(mx.abs(k_out[:, :4] - k_bf[:, :4])).item()) == 0.0
    assert float(mx.max(mx.abs(v_out[:, :4] - v_bf[:, :4])).item()) == 0.0
    assert float(mx.max(mx.abs(k_out[:, -32:] - k_bf[:, -32:])).item()) == 0.0
    assert float(mx.max(mx.abs(v_out[:, -32:] - v_bf[:, -32:])).item()) == 0.0

    # Zero-copy [1, L_sys, ...] shared-prefix broadcast across B=16 slots
    l_sys = 16
    pre_cache = QSAKVCache(cap=64, n_kv_heads=h_kv, head_dim=head_dim, index_head_dim=idx_dim, kv_mode="q4_quarot")
    k_sys = mx.array(rng.standard_normal((1, l_sys, h_kv, head_dim)).astype(np.float32), dtype=mx.bfloat16)
    v_sys = mx.array(rng.standard_normal((1, l_sys, h_kv, head_dim)).astype(np.float32), dtype=mx.bfloat16)
    ik_sys = mx.array(rng.standard_normal((1, l_sys, idx_dim)).astype(np.float32), dtype=mx.bfloat16)
    pre_cache.append(k_sys, v_sys, ik_sys)
    snap = pre_cache.snapshot_slot(0, materialize=True)

    b_big = 16
    batch_cache = BatchQSAKVCache(
        b_slots=b_big, cap=64, n_kv_heads=h_kv, head_dim=head_dim, index_head_dim=idx_dim, kv_mode="q4_quarot"
    )
    batch_cache.attach_shared_prefix(snap)
    assert batch_cache.shared_prefix_len == l_sys
    k_bc = batch_cache.shared_prefix_kv_broadcast(tuple(range(b_big)), is_value=False)
    assert isinstance(k_bc, tuple) and int(k_bc[0].shape[0]) == b_big and int(k_bc[0].shape[1]) == l_sys

    # Append 8 suffix tokens to slot 0 & verify combined dequantize has length l_sys + 8
    batch_cache.append(
        k_bf[0:1, :8], v_bf[0:1, :8], ik_bf[0:1, :8], slot_ids=(0,)
    )
    k_full, v_full = batch_cache.dequantize_slot_kv((0,), 8, include_shared_prefix=True)
    assert k_full.shape == (1, l_sys + 8, h_kv, head_dim)
    assert v_full.shape == (1, l_sys + 8, h_kv, head_dim)
    batch_cache.detach_shared_prefix()
    assert batch_cache.shared_prefix_len == 0
