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

    # Exact 0.0 match in the FWHT-64 rotated basis for BOTH K and V sinks & hot tail (`fs-8pru`)!
    from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415

    hb = get_hadamard_bank(head_dim)
    k_rot_ref = hb.transform(k_bf, inverse=False)
    v_rot_ref = hb.transform(v_bf, inverse=False)
    assert cache.k_sink_bf16 is not None and cache.v_sink_bf16 is not None
    assert cache.k_hot_bf16 is not None and cache.v_hot_bf16 is not None
    assert float(mx.max(mx.abs(cache.k_sink_bf16[:, :4] - k_rot_ref[:, :4])).item()) == 0.0
    assert float(mx.max(mx.abs(cache.v_sink_bf16[:, :4] - v_rot_ref[:, :4])).item()) == 0.0
    hot_idx = mx.array([pos % 32 for pos in range(t_len - 32, t_len)], dtype=mx.int32)
    assert float(mx.max(mx.abs(cache.k_hot_bf16[:, hot_idx] - k_rot_ref[:, -32:])).item()) == 0.0
    assert float(mx.max(mx.abs(cache.v_hot_bf16[:, hot_idx] - v_rot_ref[:, -32:])).item()) == 0.0

    # Inverse-FWHT dequantize preserves 42.0 / -37.0 outliers cleanly (vs heavy Q4 distortion without window).
    cache_nowin = BatchQSAKVCache(
        b_slots=b,
        cap=128,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        index_head_dim=idx_dim,
        kv_mode="q4_quarot",
        bf16_window=False,
    )
    cache_nowin.append(k_bf, v_bf, ik_bf)
    k_q4, v_q4 = cache_nowin.dequantize_slot_kv((0, 1), t_len, include_shared_prefix=False)
    mx.eval(k_q4, v_q4)
    sink_err_win = float(mx.max(mx.abs(k_out[:, :4] - k_bf[:, :4])).item())
    sink_err_q4 = float(mx.max(mx.abs(k_q4[:, :4] - k_bf[:, :4])).item())
    hot_err_win = float(mx.max(mx.abs(v_out[:, -32:] - v_bf[:, -32:])).item())
    hot_err_q4 = float(mx.max(mx.abs(v_q4[:, -32:] - v_bf[:, -32:])).item())
    assert sink_err_win < 0.05 and sink_err_win < sink_err_q4 * 0.25
    assert hot_err_win < 0.05 and hot_err_win < hot_err_q4 * 0.25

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


def test_qwen4_qsa_q4_quarot_live_paths_lifecycle_and_shared_prefix_cpu() -> None:
    """Verify Qwen4SparseAttention q4_quarot Sink8+Hot32 across dense/sparse/exact, full slot lifecycle, and 1x shared prefix."""
    from fast_qwen4.qsa import Qwen4SparseAttention  # noqa: PLC0415

    rng = np.random.default_rng(8001)
    mx.random.seed(8001)
    hidden, n_heads, n_kv, head_dim, idx_h, idx_d = 128, 4, 2, 64, 2, 64
    layer = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        index_heads=idx_h,
        index_head_dim=idx_d,
        compress_ratio=4,
        block_topk=4,
        eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
    )
    # 1. Dense + Sparse active Sink8+Hot32 outlier sensitivity (both B=1 and B=2 padded)
    x_seq = mx.array(rng.standard_normal((1, 48, hidden)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    x_dec = mx.array(rng.standard_normal((1, 1, hidden)).astype(np.float32) * 0.3, dtype=mx.bfloat16)

    for length, label in ((12, "dense"), (48, "sparse")):
        c_win = QSAKVCache(
            cap=128,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            index_head_dim=idx_d,
            compress_ratio=4,
            kv_mode="q4_quarot",
            n_sinks=8,
            n_hot=32,
        )
        c_bf = QSAKVCache(
            cap=128,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            index_head_dim=idx_d,
            compress_ratio=4,
            kv_mode="bf16",
        )
        _ = layer(x_seq[:, :length], cache=c_win)
        _ = layer(x_seq[:, :length], cache=c_bf)
        # Inject massive outlier into sink token 0 directly in cache to confirm live read path reads BF16 window
        y_clean = layer(x_dec, cache=c_win)
        mx.eval(y_clean)
        # Snapshot before corruption so we also test full lifecycle!
        snap = c_win.snapshot_slot(0, materialize=True)
        assert snap.k_sink_bf16 is not None and snap.v_sink_bf16 is not None
        assert snap.k_hot_bf16 is not None and snap.v_hot_bf16 is not None
        # Perturb Sink+Hot V BF16 buffers in-place (keeping K & packed Q4 untouched so softmax weights remain intact)
        assert c_win.k_sink_bf16 is not None and c_win.v_sink_bf16 is not None
        assert c_win.k_hot_bf16 is not None and c_win.v_hot_bf16 is not None
        c_win.v_sink_bf16 = c_win.v_sink_bf16 - mx.array(200.0, dtype=mx.bfloat16)
        c_win.v_hot_bf16 = c_win.v_hot_bf16 - mx.array(200.0, dtype=mx.bfloat16)
        c_win.trim(1)
        y_corrupt = layer(x_dec, cache=c_win)
        mx.eval(y_corrupt)
        delta = float(mx.max(mx.abs(y_clean.astype(mx.float32) - y_corrupt.astype(mx.float32))).item())
        assert delta > 1.0, f"{label} live quantized read path ignored Sink8+Hot32 window (delta={delta})"

        # Restore from snapshot after reset_slots -> must match y_clean identically!
        c_win.reset_slots((0,))
        assert c_win._sink_valid_len[0] == 0 and c_win._hot_valid_end[0] == 0
        c_win.restore_slot(0, snap)
        c_win.trim(1)
        y_restored = layer(x_dec, cache=c_win)
        mx.eval(y_restored)
        restore_diff = float(mx.max(mx.abs(y_clean.astype(mx.float32) - y_restored.astype(mx.float32))).item())
        assert restore_diff == 0.0, f"{label} snapshot->reset->restore drift={restore_diff}"

        # Also check exact=True path
        c_win.trim(1)
        y_exact = layer(x_dec, cache=c_win, exact=True)
        mx.eval(y_exact)
        assert y_exact.shape == y_clean.shape

    # 2. extract_b1_cache & trim across ring wraparound
    b_cache = BatchQSAKVCache(
        b_slots=2,
        cap=128,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        index_head_dim=idx_d,
        compress_ratio=4,
        kv_mode="q4_quarot",
        left_padding=[0, 4],
        n_sinks=8,
        n_hot=32,
    )
    x_b2 = mx.array(rng.standard_normal((2, 44, hidden)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    _ = layer(x_b2, cache=b_cache)
    b1_ext = b_cache.extract_b1_cache(0, capacity=128)
    assert b1_ext.has_bf16_window is True
    assert b1_ext._sink_valid_len[0] == 8
    y_slot0 = layer(x_dec, cache=b_cache, slot_ids=(0,))
    y_ext = layer(x_dec, cache=b1_ext)
    mx.eval(y_slot0, y_ext)
    assert float(mx.max(mx.abs(y_slot0.astype(mx.float32) - y_ext.astype(mx.float32))).item()) <= 1e-4

    # Trim across hot ring wraparound (45 -> 37 -> 4) cleanly shrinks hot/sink bounds
    b1_ext.trim(8)
    assert b1_ext.offsets[0] == 37
    assert b1_ext._hot_valid_end[0] == 37 and b1_ext._hot_valid_start[0] <= 37
    b1_ext.trim(33)
    assert b1_ext.offsets[0] == 4
    assert b1_ext._sink_valid_len[0] == 4

    # 3. Zero-copy shared prefix across B=8 slots (1x bytes, dense + sparse parity vs cloned baseline)
    l_sys, l_suf = 24, 16
    x_sys = mx.array(rng.standard_normal((1, l_sys, hidden)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    x_suf = mx.array(rng.standard_normal((8, l_suf, hidden)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    x_step = mx.array(rng.standard_normal((8, 1, hidden)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    pre = QSAKVCache(cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot")
    _ = layer(x_sys, cache=pre)
    sp = pre.snapshot_slot(0, materialize=True)

    c_shared = BatchQSAKVCache(
        b_slots=8, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
    )
    c_shared.attach_shared_prefix(sp)
    assert c_shared._effective_local_n_sinks() == 0
    assert 0 < c_shared.shared_prefix_kv_nbytes() <= sp.nbytes
    assert c_shared.active_kv_nbytes() == 0
    assert c_shared.active_kv_nbytes(include_shared_prefix=True) == c_shared.shared_prefix_kv_nbytes()

    c_cloned = BatchQSAKVCache(
        b_slots=8, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
    )
    for s in range(8):
        c_cloned.restore_slot(s, sp, indexer=layer.indexer)

    # Suffix prefill (total 40 > block_topk*ratio=16 -> sparse!) + decode step
    y_sh_suf = layer(x_suf, cache=c_shared)
    y_cl_suf = layer(x_suf, cache=c_cloned)
    y_sh_dec = layer(x_step, cache=c_shared)
    y_cl_dec = layer(x_step, cache=c_cloned)
    mx.eval(y_sh_suf, y_cl_suf, y_sh_dec, y_cl_dec)
    assert float(mx.max(mx.abs(y_sh_suf.astype(mx.float32) - y_cl_suf.astype(mx.float32))).item()) < 5e-2
    assert float(mx.max(mx.abs(y_sh_dec.astype(mx.float32) - y_cl_dec.astype(mx.float32))).item()) < 5e-2


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qwen3_restore_hybrid_cache_zero_copy_shared_prefix_b16_cpu(kv_mode: str) -> None:
    """Verify Qwen3 restore_hybrid_cache(B=16) attaches 1x shared prefix across bf16/q8/q4_quarot with parity vs B=1."""
    from fast_qwen3.model import restore_hybrid_cache, snapshot_hybrid_cache  # noqa: PLC0415

    rng = np.random.default_rng(707 if kv_mode == "bf16" else (808 if kv_mode == "q8" else 909))
    b, h_q, h_kv, d, l_pre, l_suf = 16, 4, 2, 64, 96, 12
    scale = d**-0.5

    k_pre = mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    q_pre = mx.array(rng.standard_normal((1, h_q, l_pre, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    c_pre = GrowingKVCache(step=128, kv_i8=kv_mode)
    _ = c_pre.attend(q_pre, k_pre, v_pre, scale=scale, mask="causal")
    pre_bytes = c_pre.active_nbytes()
    assert pre_bytes > 0
    snap = snapshot_hybrid_cache(list(range(l_pre)), [c_pre])

    restored_b16 = restore_hybrid_cache(snap, batch_size=b, kv_step=64, kv_i8=kv_mode)
    kv_b16 = restored_b16[0]
    assert isinstance(kv_b16, GrowingKVCache)
    assert kv_b16.shared_prefix_len == l_pre
    assert kv_b16.offset == l_pre
    assert kv_b16.active_nbytes() == 0
    assert kv_b16.shared_prefix_nbytes() == pre_bytes
    assert kv_b16.active_nbytes(include_shared_prefix=True) == pre_bytes
    if kv_b16._qcache is not None:
        assert kv_b16._qcache._effective_local_n_sinks() == 0

    # Compare B=16 suffix prefill + 1-token decode against B=1 restored reference
    q_suf = mx.array(rng.standard_normal((b, h_q, l_suf, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    k_suf = mx.array(rng.standard_normal((b, h_kv, l_suf, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_suf = mx.array(rng.standard_normal((b, h_kv, l_suf, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    q_dec = mx.array(rng.standard_normal((b, h_q, 1, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    k_dec = mx.array(rng.standard_normal((b, h_kv, 1, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_dec = mx.array(rng.standard_normal((b, h_kv, 1, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    out_suf_b16 = kv_b16.attend(q_suf, k_suf, v_suf, scale=scale, mask="causal")
    out_dec_b16 = kv_b16.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
    mx.eval(out_suf_b16, out_dec_b16)

    for row_i in (0, 7, 15):
        kv_b1 = restore_hybrid_cache(snap, batch_size=1, kv_step=256, kv_i8=kv_mode)[0]
        assert isinstance(kv_b1, GrowingKVCache)
        out_suf_1 = kv_b1.attend(
            q_suf[row_i : row_i + 1], k_suf[row_i : row_i + 1], v_suf[row_i : row_i + 1], scale=scale, mask="causal"
        )
        out_dec_1 = kv_b1.attend(
            q_dec[row_i : row_i + 1], k_dec[row_i : row_i + 1], v_dec[row_i : row_i + 1], scale=scale, mask="causal"
        )
        mx.eval(out_suf_1, out_dec_1)
        suf_diff = float(mx.max(mx.abs(out_suf_b16[row_i : row_i + 1].astype(mx.float32) - out_suf_1.astype(mx.float32))).item())
        dec_diff = float(mx.max(mx.abs(out_dec_b16[row_i : row_i + 1].astype(mx.float32) - out_dec_1.astype(mx.float32))).item())
        assert suf_diff < 2e-2, f"kv_mode={kv_mode} row={row_i} suf_diff={suf_diff}"
        assert dec_diff < 2e-2, f"kv_mode={kv_mode} row={row_i} dec_diff={dec_diff}"


def test_qsa_append_b1_lazy_hot_ring_seal_and_trim_cpu() -> None:
    """Verify QSAKVCache.append_b1 lazy 32-token hot-ring sealing matches BF16 across page wraps, trim, and snapshot."""
    from fast_qwen4.qsa import QSAKVCache, Qwen4SparseAttention  # noqa: PLC0415

    rng = np.random.default_rng(2026)
    mx.random.seed(2026)
    hidden, n_heads, n_kv, head_dim, idx_d = 128, 4, 2, 64, 16
    layer = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        index_heads=2,
        index_head_dim=idx_d,
        compress_ratio=4,
        block_topk=4,
    )
    mx.eval(layer.parameters())

    # Unaligned prefill (21 tokens) followed by 70 single-token append_b1 steps (crossing 2 full 32-token seals!)
    c_win = QSAKVCache(
        cap=128, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot", bf16_window=True
    )
    c_bf = QSAKVCache(
        cap=128, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="bf16"
    )
    x_pre = mx.array(rng.standard_normal((1, 21, hidden)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    _ = layer(x_pre, cache=c_win)
    _ = layer(x_pre, cache=c_bf)
    assert c_win._hot_sealed_end[0] == 21

    # Step 15 tokens via append_b1 directly (deferred quant — _hot_sealed_end stays 21 while offsets reaches 36)
    for _ in range(15):
        k_t = mx.array(rng.standard_normal((1, 1, n_kv, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v_t = mx.array(rng.standard_normal((1, 1, n_kv, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik_t = mx.array(rng.standard_normal((1, 1, idx_d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c_win.append_b1(k_t, v_t, ik_t, layer.indexer)
        c_bf.append_b1(k_t, v_t, ik_t, layer.indexer)
    assert c_win.offsets[0] == 36
    assert c_win._hot_sealed_end[0] == 21

    # Trim 5 tokens mid-deferred window, then push 45 more tokens to trigger a lazy 32-token seal
    c_win.trim(5)
    c_bf.trim(5)
    assert c_win.offsets[0] == 31 and c_win._hot_sealed_end[0] == 21
    for _ in range(45):
        k_t = mx.array(rng.standard_normal((1, 1, n_kv, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v_t = mx.array(rng.standard_normal((1, 1, n_kv, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik_t = mx.array(rng.standard_normal((1, 1, idx_d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c_win.append_b1(k_t, v_t, ik_t, layer.indexer)
        c_bf.append_b1(k_t, v_t, ik_t, layer.indexer)
    assert c_win.offsets[0] == 76
    assert c_win._hot_sealed_end[0] == 53  # 21 + 32

    # snapshot_slot and dequantize_slot_kv flush deferred hot tokens cleanly and match BF16 hot tail exactly
    k_dq_before, v_dq_before = c_win.dequantize_slot_kv((0,), c_win.offsets[0])
    k_bf_ref, v_bf_ref = c_bf.dequantize_slot_kv((0,), c_bf.offsets[0])
    assert c_win._hot_sealed_end[0] == 76
    snap = c_win.snapshot_slot(0, materialize=True)
    c_rest = QSAKVCache(
        cap=128, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot", bf16_window=True
    )
    c_rest.restore_slot(0, snap, indexer=layer.indexer)
    k_dq_after, v_dq_after = c_rest.dequantize_slot_kv((0,), c_rest.offsets[0])
    mx.eval(k_dq_before, v_dq_before, k_dq_after, v_dq_after, k_bf_ref, v_bf_ref)
    assert float(mx.max(mx.abs(k_dq_before.astype(mx.float32) - k_dq_after.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(v_dq_before.astype(mx.float32) - v_dq_after.astype(mx.float32))).item()) == 0.0
    # Last 32 tokens (hot ring) and first 8 tokens (sinks) match BF16 within Hadamard BF16 rounding (1-2 ULPs)
    assert float(mx.max(mx.abs(k_dq_before[:, -32:].astype(mx.float32) - k_bf_ref[:, -32:].astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(v_dq_before[:, -32:].astype(mx.float32) - v_bf_ref[:, -32:].astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(k_dq_before[:, :8].astype(mx.float32) - k_bf_ref[:, :8].astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(v_dq_before[:, :8].astype(mx.float32) - v_bf_ref[:, :8].astype(mx.float32))).item()) < 2e-2


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_quantized_and_growing_kv_cache_detach_and_bf16_chunked_array_mask_cpu(kv_mode: str) -> None:
    """Regression test for P1 #4 (detach_shared_prefix) and P2 #9 (BF16 shared-prefix chunked array mask)."""
    rng = np.random.default_rng(202614)
    b, h_q, h_kv, d, l_pre, l_suf = 2, 4, 2, 64, 16, 12
    scale = d**-0.5

    c_pre = GrowingKVCache(step=32, kv_i8=kv_mode)
    _ = c_pre.attend(
        mx.array(rng.standard_normal((1, h_q, l_pre, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        scale=scale,
        mask="causal",
    )
    c_loc = GrowingKVCache(step=32, kv_i8=kv_mode)
    c_loc.attach_shared_prefix(c_pre)
    assert c_loc.shared_prefix_len == l_pre and c_loc.offset == l_pre

    q_suf = mx.array(rng.standard_normal((b, h_q, l_suf, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k_suf = mx.array(rng.standard_normal((b, h_kv, l_suf, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_suf = mx.array(rng.standard_normal((b, h_kv, l_suf, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    # Build explicit 4D causal mask for prefill (s_len=12 > 8) to exercise P2 #9 too
    q_idx = mx.arange(l_pre, l_pre + l_suf, dtype=mx.int32)[None, None, :, None]
    k_idx = mx.arange(l_pre + l_suf, dtype=mx.int32)[None, None, None, :]
    m_arr = mx.broadcast_to(
        mx.where(k_idx <= q_idx, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16)),
        (b, 1, l_suf, l_pre + l_suf),
    )
    out_sp = c_loc.attend(q_suf, k_suf, v_suf, scale=scale, mask=m_arr)
    mx.eval(out_sp)
    assert c_loc.offset == l_pre + l_suf

    # Detach shared prefix -> offset resets to local suffix length (l_suf) and subsequent decode works cleanly!
    c_loc.detach_shared_prefix()
    assert c_loc.shared_prefix_len == 0
    assert c_loc.offset == l_suf
    if c_loc._qcache is not None:
        assert c_loc._qcache.shared_prefix_len == 0
        assert c_loc._qcache.offset == l_suf
    out_dec = c_loc.attend(
        mx.array(rng.standard_normal((b, h_q, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        mx.array(rng.standard_normal((b, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        mx.array(rng.standard_normal((b, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        scale=scale,
        mask="causal",
    )
    mx.eval(out_dec)
    assert c_loc.offset == l_suf + 1
    assert bool(mx.all(mx.isfinite(out_dec)).item())


def test_qwen4_qsa_shared_prefix_return_int_empty_pooled_guard_and_sink_only_sparse_cpu() -> None:
    """Regression test for P0 #3 (empty pooled_keys), P1 #5 (attach -> int), and P1 #7 (_sparse n_hot=0 OOB)."""
    from fast_qwen4.model import Qwen4Cache  # noqa: PLC0415
    from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache, QSASnapshot, Qwen4SparseAttention  # noqa: PLC0415

    rng = np.random.default_rng(202615)
    mx.random.seed(202615)
    hidden, n_heads, n_kv, head_dim, idx_d = 128, 4, 2, 64, 16
    layer = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        index_heads=2,
        index_head_dim=idx_d,
        compress_ratio=4,
        block_topk=4,
    )
    mx.eval(layer.parameters())

    # 1. P1 #5: BatchQSAKVCache.attach_shared_prefix & Qwen4Cache.attach_shared_prefix return int prefix length!
    pre = QSAKVCache(
        cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
    )
    x_pre = mx.array(rng.standard_normal((1, 24, hidden)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    _ = layer(x_pre, cache=pre)
    snap = pre.snapshot_slot(0, materialize=True)

    dst = BatchQSAKVCache(
        b_slots=2, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
    )
    ret_b = dst.attach_shared_prefix(snap)
    assert isinstance(ret_b, int) and ret_b == 24

    q4_cache = Qwen4Cache(
        layers=[
            BatchQSAKVCache(
                b_slots=2, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
            )
        ],
        ple_states={},
    )
    ret_c = q4_cache.attach_shared_prefix({"qsa": {0: snap}, "gdn": {}, "ple": {}})
    assert isinstance(ret_c, int) and ret_c == 24

    # 2. P0 #3: attach_shared_prefix rejects compact 32B snapshot with empty pooled_keys `(1, 0, idx_d)`!
    empty_pool_snap = QSASnapshot(
        k=snap.k,
        v=snap.v,
        index_keys=snap.index_keys,
        positions=snap.positions,
        pooled_keys=mx.zeros((1, 0, idx_d), dtype=mx.bfloat16),
        kv_mode=snap.kv_mode,
        group_size=snap.group_size,
        compress_ratio=snap.compress_ratio,
        k_sink_bf16=snap.k_sink_bf16,
        v_sink_bf16=snap.v_sink_bf16,
        k_hot_bf16=snap.k_hot_bf16,
        v_hot_bf16=snap.v_hot_bf16,
        hot_start_rel=snap.hot_start_rel,
    )
    dst_bad = BatchQSAKVCache(
        b_slots=2, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot"
    )
    with pytest.raises(ValueError, match="pooled_keys"):
        dst_bad.attach_shared_prefix(empty_pool_snap)

    # 3. P1 #7: _sparse with n_hot=0, n_sinks=8 (and l_sys <= n_sinks shared prefix) must not read OOB win_col == n_win!
    c_sink_only = QSAKVCache(
        cap=128,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        index_head_dim=idx_d,
        compress_ratio=4,
        kv_mode="q4_quarot",
        bf16_window=True,
        n_sinks=8,
        n_hot=0,
    )
    x_long = mx.array(rng.standard_normal((1, 48, hidden)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    x_dec = mx.array(rng.standard_normal((1, 1, hidden)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    y_pf = layer(x_long, cache=c_sink_only)
    y_dec = layer(x_dec, cache=c_sink_only)
    mx.eval(y_pf, y_dec)
    assert bool(mx.all(mx.isfinite(y_pf)).item()) and bool(mx.all(mx.isfinite(y_dec)).item())

    # Also test l_sys == 8 (<= n_sinks) shared prefix where sp_override has k_sink_bf16 != None and k_hot_bf16 == None
    pre_sk = QSAKVCache(
        cap=32, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot", n_sinks=8, n_hot=0
    )
    _ = layer(x_long[:, :8], cache=pre_sk)
    sp_sk = pre_sk.snapshot_slot(0, materialize=True)
    assert sp_sk.k_sink_bf16 is not None and sp_sk.k_hot_bf16 is None
    c_sh_sk = BatchQSAKVCache(
        b_slots=2, cap=64, n_kv_heads=n_kv, head_dim=head_dim, index_head_dim=idx_d, compress_ratio=4, kv_mode="q4_quarot", n_sinks=8, n_hot=0
    )
    assert c_sh_sk.attach_shared_prefix(sp_sk) == 8
    y_sh = layer(mx.repeat(x_long[:, 8:40], 2, axis=0), cache=c_sh_sk)
    mx.eval(y_sh)
    assert bool(mx.all(mx.isfinite(y_sh)).item())

