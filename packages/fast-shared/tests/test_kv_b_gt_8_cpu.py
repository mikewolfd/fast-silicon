"""Zero-proxy CPU & Metal tests for `fs-iw0g` (B>8 dequant-scratch cap) and `fs-k7w2` (B>=4 D=128, ragged, Hydragen, Sink8+Hot32)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared._kv_decode_metal import (
    _choose_num_splits,
    can_use_flash_decode_quant_gqa_metal,
    flash_decode_quant_gqa_metal,
    merge_attention_lse_log2,
)
from fast_shared.kv_quant import (
    DEFAULT_DEQUANT_BATCH_CHUNK_BYTES,
    DEFAULT_DEQUANT_EVAL_BYTES_THRESHOLD,
    DEFAULT_DEQUANT_EVAL_TOKEN_THRESHOLD,
    DEFAULT_QUAROT_N_HOT,
    DEFAULT_QUAROT_N_SINKS,
    DEFAULT_QUAROT_N_SINKS_LEGACY,
    QuantizedKVCache,
    fused_quantized_sdpa,
    fused_quantized_sdpa_shared_prefix,
)


def _fp32_sdpa_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
    causal: bool = False,
    row_starts: list[int] | None = None,
    row_ends: list[int] | None = None,
) -> np.ndarray:
    """Exact FP32 GQA reference `[B, H_q, S, D]` x `[B_kv, H_kv, L, D]` with optional ragged ranges."""
    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    l_len = k.shape[2]
    gqa = h_q // h_kv
    if k.shape[0] == 1 and b > 1:
        k = np.broadcast_to(k, (b, h_kv, l_len, d))
        v = np.broadcast_to(v, (b, h_kv, l_len, d))
    k_rep = np.repeat(k, gqa, axis=1).astype(np.float32)
    v_rep = np.repeat(v, gqa, axis=1).astype(np.float32)
    scores = np.einsum("bhsd,bhld->bhsl", q.astype(np.float32), k_rep) * float(scale)

    out = np.zeros((b, h_q, s_len, d), dtype=np.float32)
    for bi in range(b):
        rs = 0 if row_starts is None else min(row_starts[bi], l_len)
        re = l_len if row_ends is None else min(row_ends[bi], l_len)
        rs = min(rs, re)
        for sq in range(s_len):
            if causal and s_len > 1:
                ve = (re - s_len + sq + 1) if re > s_len else min(re, sq + 1)
                ve = max(rs, ve)
            else:
                ve = re
            if ve <= rs:
                continue
            sc = scores[bi, :, sq, rs:ve]
            sc = sc - sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            out[bi, :, sq, :] = np.einsum("hl,hld->hd", p, v_rep[bi, :, rs:ve, :])
    return out


def test_fs_iw0g_batch_and_byte_budget_eval_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `fs-iw0g` gates on `B * needed >= 8192` / byte budget & batch-chunks with 0.0 drift."""
    assert DEFAULT_DEQUANT_EVAL_TOKEN_THRESHOLD == 8192
    assert DEFAULT_DEQUANT_EVAL_BYTES_THRESHOLD == 32 * 1024 * 1024
    assert DEFAULT_DEQUANT_BATCH_CHUNK_BYTES >= 64 * 1024 * 1024

    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202601)
        eval_calls: list[int] = []
        orig_eval = mx.eval

        def _counting_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
            eval_calls.append(len(args))
            return orig_eval(*args, **kwargs)

        # 1. B=16, needed=64 (B * needed = 1024 >= token_threshold=1024 even though needed=64 << 1024!)
        b, h_q, h_kv, s_len, d = 16, 4, 2, 16, 64
        scale = 1.0 / math.sqrt(d)
        k_pre = mx.array((rng.standard_normal((b, h_kv, 48, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_pre = mx.array((rng.standard_normal((b, h_kv, 48, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        kn = mx.array((rng.standard_normal((b, h_kv, s_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        vn = mx.array((rng.standard_normal((b, h_kv, s_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)

        # Baseline lazy (disabled via env)
        c_lazy = QuantizedKVCache(
            step=32, bits=4, group_size=64, use_quarot=True, dequant_eval_token_threshold=1024
        )
        c_lazy.write(k_pre, v_pre)
        monkeypatch.setenv("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", "1")
        monkeypatch.setattr(mx, "eval", _counting_eval)
        out_lazy = c_lazy.attend(q, kn, vn, scale=scale, mask="causal")
        assert len(eval_calls) == 0
        monkeypatch.setattr(mx, "eval", orig_eval)
        monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", raising=False)

        # Triggered via B * needed >= 1024 (per-layer eval, no batch split)
        c_flush = QuantizedKVCache(
            step=32,
            bits=4,
            group_size=64,
            use_quarot=True,
            dequant_eval_token_threshold=1024,
            dequant_batch_chunk_bytes=64 * 1024 * 1024,
        )
        c_flush.write(k_pre, v_pre)
        eval_calls.clear()
        monkeypatch.setattr(mx, "eval", _counting_eval)
        out_flush = c_flush.attend(q, kn, vn, scale=scale, mask="causal")
        assert len(eval_calls) == 1
        monkeypatch.setattr(mx, "eval", orig_eval)

        # Triggered via batch-chunk cap (row_bytes = 2 * 2 * 64 * 64 * 2 = 32768 B; cap=131072 B -> b_chunk=4 -> 4 chunks)
        c_chunk = QuantizedKVCache(
            step=32,
            bits=4,
            group_size=64,
            use_quarot=True,
            dequant_eval_token_threshold=1024,
            dequant_batch_chunk_bytes=131072,
        )
        c_chunk.write(k_pre, v_pre)
        eval_calls.clear()
        monkeypatch.setattr(mx, "eval", _counting_eval)
        out_chunk = c_chunk.attend(q, kn, vn, scale=scale, mask="causal")
        assert len(eval_calls) == 4
        monkeypatch.setattr(mx, "eval", orig_eval)

        # Short context B=1, needed=64 < 1024 and bytes < threshold -> 0 evals
        c_short = QuantizedKVCache(
            step=32,
            bits=4,
            group_size=64,
            use_quarot=True,
            dequant_eval_token_threshold=1024,
            dequant_eval_bytes_threshold=32 * 1024 * 1024,
        )
        c_short.write(k_pre[:1], v_pre[:1])
        eval_calls.clear()
        monkeypatch.setattr(mx, "eval", _counting_eval)
        out_short = c_short.attend(q[:1], kn[:1], vn[:1], scale=scale, mask="causal")
        assert len(eval_calls) == 0
        monkeypatch.setattr(mx, "eval", orig_eval)

        orig_eval(out_lazy, out_flush, out_chunk, out_short)
        assert float(mx.max(mx.abs(out_lazy - out_flush)).item()) == 0.0
        assert float(mx.max(mx.abs(out_lazy - out_chunk)).item()) == 0.0
        assert float(mx.max(mx.abs(out_lazy[:1] - out_short)).item()) == 0.0

        # 2. Shared-prefix batch-chunked prefill + ragged windowed prefill exact parity
        c_pre = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_pre.write(k_pre[:1], v_pre[:1])
        c_sp_pf = QuantizedKVCache(
            step=32,
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=True,
            dequant_eval_token_threshold=64,
            dequant_batch_chunk_bytes=65536,
        )
        c_sp_pf.attach_shared_prefix(c_pre)
        out_sp_pf = c_sp_pf.attend(q[:4], kn[:4], vn[:4], scale=scale, mask="causal")
        k_sp_dq, v_sp_dq = c_sp_pf.fetch_dequantized(out_dtype=mx.bfloat16)
        ref_sp_pf = mx.fast.scaled_dot_product_attention(q[:4], k_sp_dq, v_sp_dq, scale=scale, mask="causal")
        orig_eval(out_sp_pf, ref_sp_pf)
        assert float(mx.max(mx.abs(out_sp_pf - ref_sp_pf)).item()) == 0.0

        # 3. Windowed ragged multi-chunk prefill (`s_len > max_fused_q_len`) matches per-row FP32 SDPA
        c_rw_pf = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        k_pad = mx.array((rng.standard_normal((4, h_kv, 96, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_pad = mx.array((rng.standard_normal((4, h_kv, 96, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        c_rw_pf.write_ragged(k_pad, v_pad, [20, 48, 72, 96])
        out_rw_pf = c_rw_pf.attend(q[:4], kn[:4], vn[:4], scale=scale, mask="causal")
        orig_eval(out_rw_pf)
        got_rw = np.array(out_rw_pf.astype(mx.float32))
        for bi in range(4):
            kr, vr = c_rw_pf.fetch_dequantized_row(bi, out_dtype=mx.float32)
            orig_eval(kr, vr)
            ref_bi = _fp32_sdpa_ref(
                np.array(q[bi : bi + 1].astype(mx.float32)),
                np.array(kr),
                np.array(vr),
                scale=scale,
                causal=True,
            )
            assert float(np.max(np.abs(got_rw[bi : bi + 1] - ref_bi))) < 2e-2


def test_fs_k7w2_d128_batch_dispatch_and_direct_splits_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `fs-k7w2` (a/b/c): D=128 B>=4 flip with sp==1 direct epilogue, B=1 guard, ragged & broadcast gates."""
    with mx.stream(mx.cpu):
        # Calibrated Split-K selector: B=4 uses sp==2 (64 TGs, 1.08x on M5), B>=8..32 uses direct sp==1 epilogue (1.25-1.29x)
        assert _choose_num_splits(4, 4, 1, 4096, n_gqa_tiles=2, head_dim=128) == 2
        assert _choose_num_splits(8, 4, 1, 4096, n_gqa_tiles=2, head_dim=128) == 1
        assert _choose_num_splits(16, 4, 1, 4096, n_gqa_tiles=2, head_dim=128) == 1
        assert _choose_num_splits(32, 4, 1, 4096, n_gqa_tiles=2, head_dim=128) == 1

        # Simulate GPU device to test dispatch gate deterministically on CPU without touching GPU lock
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.DeviceType.gpu, 0))

        # B=1 D=128 L=4096 Q4 (no window, no ragged) remains guarded False (avoids 0.91x regression)
        q1_128 = mx.zeros((1, 32, 1, 128), dtype=mx.bfloat16)
        kw1 = mx.zeros((1, 4, 4096, 16), dtype=mx.uint32)
        ks1 = mx.zeros((1, 4, 4096, 2), dtype=mx.bfloat16)
        assert not can_use_flash_decode_quant_gqa_metal(
            q1_128, (kw1, ks1, ks1), (kw1, ks1, ks1), k_bits=4, v_bits=4
        )

        # B>=4 D=128 L=4096 Q4 enabled!
        for b_sz in (4, 16, 32):
            qb = mx.zeros((b_sz, 32, 1, 128), dtype=mx.bfloat16)
            kwb = mx.zeros((b_sz, 4, 4096, 16), dtype=mx.uint32)
            ksb = mx.zeros((b_sz, 4, 4096, 2), dtype=mx.bfloat16)
            assert can_use_flash_decode_quant_gqa_metal(
                qb, (kwb, ksb, ksb), (kwb, ksb, ksb), k_bits=4, v_bits=4
            )
            # Zero-copy [1, H_kv, L_shared, ...] shared-prefix KV broadcast also enabled!
            assert can_use_flash_decode_quant_gqa_metal(
                qb, (kw1, ks1, ks1), (kw1, ks1, ks1), k_bits=4, v_bits=4, return_lse=True
            )

        # 1D ragged seq_lens accepted on both D=128 and D=256 (avoids 4D mask fallback!)
        q16_128 = mx.zeros((16, 32, 1, 128), dtype=mx.bfloat16)
        kw16_s = mx.zeros((16, 4, 512, 16), dtype=mx.uint32)
        ks16_s = mx.zeros((16, 4, 512, 2), dtype=mx.bfloat16)
        assert can_use_flash_decode_quant_gqa_metal(
            q16_128, (kw16_s, ks16_s, ks16_s), (kw16_s, ks16_s, ks16_s),
            k_bits=4, v_bits=4, seq_lens=[64 + i * 16 for i in range(16)],
        )
        # Mismatched KV batch dim (neither 1 nor B) or simultaneous seq_lens + row_ends rejected
        kw2 = mx.zeros((2, 4, 512, 16), dtype=mx.uint32)
        ks2 = mx.zeros((2, 4, 512, 2), dtype=mx.bfloat16)
        assert not can_use_flash_decode_quant_gqa_metal(
            q16_128, (kw2, ks2, ks2), (kw2, ks2, ks2), k_bits=4, v_bits=4
        )
        assert not can_use_flash_decode_quant_gqa_metal(
            q16_128, (kw16_s, ks16_s, ks16_s), (kw16_s, ks16_s, ks16_s),
            k_bits=4, v_bits=4, seq_lens=[100] * 16, row_ends=[100] * 16,
        )


def test_fs_k7w2_ragged_right_padding_zero_pad_sink_and_hot32_cpu() -> None:
    """Verify right-padded `write_ragged` + `append_ragged` + `attend`: 0 PAD sink corruption, per-slot Hot32, exact parity."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202602)
        b, h_q, h_kv, d = 8, 8, 2, 128
        l_pad = 140
        scale = 1.0 / math.sqrt(d)
        seq_lens = [0, 5, 8, 17, 40, 72, 108, 140]

        k_np = (rng.standard_normal((b, h_kv, l_pad, d)) * 0.5).astype(np.float32)
        v_np = (rng.standard_normal((b, h_kv, l_pad, d)) * 0.5).astype(np.float32)
        # Poison right-padded positions with huge values so any PAD leakage breaks parity immediately
        for bi, ln in enumerate(seq_lens):
            if ln < l_pad:
                k_np[bi, :, ln:, :] = 50.0
                v_np[bi, :, ln:, :] = -50.0
        k_mx = mx.array(k_np, dtype=mx.bfloat16)
        v_mx = mx.array(v_np, dtype=mx.bfloat16)

        cache = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert cache.n_sinks == 8 and cache.n_hot == 32
        cache.write_ragged(k_mx, v_mx, seq_lens)
        assert cache.row_ends == seq_lens
        assert cache.k_sink is not None and cache.k_hot is not None
        mx.eval(cache.k_sink, cache.v_sink, cache.k_hot, cache.v_hot)

        # 1. Verify 0 PAD sink corruption AND 0 Hot32 starvation on every shorter row!
        for bi, ln in enumerate(seq_lens):
            if ln >= 8:
                assert float(mx.max(mx.abs(cache.k_sink[bi, :, :8, :] - k_mx[bi, :, :8, :])).item()) == 0.0
            if ln > 8:
                h_i = min(32, ln - 8)
                assert cache.row_hot_lens is not None and cache.row_hot_lens[bi] == h_i
                assert float(mx.max(mx.abs(cache.k_hot[bi, :, :h_i, :] - k_mx[bi, :, ln - h_i : ln, :])).item()) == 0.0

        # 2. Verify decode step (append_ragged via attend) including active_mask (freeze row 0 at 0)
        q_dec = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        kn_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        vn_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        active = [False, True, True, True, True, True, True, True]
        out_dec = cache.attend(q_dec, kn_dec, vn_dec, scale=scale, mask="causal", active_mask=active)
        mx.eval(out_dec)
        got = np.array(out_dec.astype(mx.float32))
        assert float(np.max(np.abs(got[0]))) == 0.0  # empty frozen row 0 -> exact zero, no NaN
        for bi in range(1, b):
            kr, vr = cache.fetch_dequantized_row(bi, out_dtype=mx.float32)
            mx.eval(kr, vr)
            assert int(kr.shape[2]) == seq_lens[bi] + 1
            ref_i = _fp32_sdpa_ref(
                np.array(q_dec[bi : bi + 1].astype(mx.float32)),
                np.array(kr),
                np.array(vr),
                scale=scale,
            )
            assert float(np.max(np.abs(got[bi : bi + 1] - ref_i))) < 2e-2

        # 3. Advance 35 more decode steps across a per-slot Hot32 page-seal boundary!
        for step_i in range(35):
            ks_i = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
            vs_i = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
            cache.append_ragged(ks_i, vs_i, active_mask=active)
        q2 = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        ks2 = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        vs2 = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        out2 = cache.attend(q2, ks2, vs2, scale=scale, mask="causal", active_mask=active)
        mx.eval(out2)
        got2 = np.array(out2.astype(mx.float32))
        for bi in range(1, b):
            kr, vr = cache.fetch_dequantized_row(bi, out_dtype=mx.float32)
            mx.eval(kr, vr)
            assert int(kr.shape[2]) == seq_lens[bi] + 37
            ref_i = _fp32_sdpa_ref(
                np.array(q2[bi : bi + 1].astype(mx.float32)),
                np.array(kr),
                np.array(vr),
                scale=scale,
            )
            assert float(np.max(np.abs(got2[bi : bi + 1] - ref_i))) < 2e-2

        # 4. compact_rows preserves ragged row lengths & contents
        arrs = cache.compact_rows(mx.array([2, 6], dtype=mx.int32))
        mx.eval(*arrs)
        assert cache.row_ends == [seq_lens[2] + 37, seq_lens[6] + 37]

        # 5. Left-padded row_starts > 0 parity on flat fused_quantized_sdpa
        k_lp = mx.array((rng.standard_normal((4, h_kv, 80, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_lp = mx.array((rng.standard_normal((4, h_kv, 80, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        qk_lp = mx.quantize(k_lp, group_size=64, bits=4)
        qv_lp = mx.quantize(v_lp, group_size=64, bits=4)
        q_lp = mx.array((rng.standard_normal((4, h_q, 4, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        r_starts = [0, 12, 37, 65]
        out_lp = fused_quantized_sdpa(
            q_lp, qk_lp, qv_lp, scale=scale, mask="causal", k_bits=4, v_bits=4, row_starts=r_starts
        )
        k_dq = mx.dequantize(*qk_lp, group_size=64, bits=4, dtype=mx.float32)
        v_dq = mx.dequantize(*qv_lp, group_size=64, bits=4, dtype=mx.float32)
        mx.eval(out_lp, k_dq, v_dq)
        ref_lp = _fp32_sdpa_ref(
            np.array(q_lp.astype(mx.float32)),
            np.array(k_dq),
            np.array(v_dq),
            scale=scale,
            causal=True,
            row_starts=r_starts,
        )
        assert float(np.max(np.abs(np.array(out_lp.astype(mx.float32)) - ref_lp))) < 2e-2


def test_fs_k7w2_shared_prefix_zero_copy_hydragen_cpu() -> None:
    """Verify zero-copy `[1, H_kv, L_shared, ...]` broadcast, 2-pass Hydragen LSE merge, and `B*x` RAM cut."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202603)
        b, h_q, h_kv, d = 16, 8, 2, 128
        l_pre = 104
        l_suf = 80
        scale = 1.0 / math.sqrt(d)

        k_pre = mx.array((rng.standard_normal((1, h_kv, l_pre, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_pre = mx.array((rng.standard_normal((1, h_kv, l_pre, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        k_suf = mx.array((rng.standard_normal((b, h_kv, l_suf, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_suf = mx.array((rng.standard_normal((b, h_kv, l_suf, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        q_dec = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)

        # 1. QuantizedKVCache.attach_shared_prefix: zero mx.repeat (1x prefix RAM vs Bx repeated!)
        c_pre = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_pre.write(k_pre, v_pre)
        assert c_pre.sink_len == 8 and c_pre.n_sealed == 64 and c_pre.hot_len == 32

        c_batch = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_batch.attach_shared_prefix(c_pre)
        assert c_batch.shared_prefix_len == l_pre and c_batch.offset == l_pre
        assert c_batch.allocated_nbytes(include_shared_prefix=False) == 0
        assert c_batch.shared_prefix_nbytes() == c_pre.allocated_nbytes()

        # Write ragged suffixes (including 0-length suffix on slot 0!)
        suf_lens = [0, 3, 19, 32, 45, 64, 72, 79, 10, 25, 39, 55, 68, 75, 78, 79]
        c_batch.write_ragged(k_suf[:, :, :-1, :], v_suf[:, :, :-1, :], suf_lens)
        # Confirm prefix RAM was NEVER duplicated B times
        assert c_batch.shared_prefix_nbytes() == c_pre.allocated_nbytes()
        assert c_batch.sink_len == 0  # prefix already holds the 8 BF16 sinks!

        active = [ln > 0 for ln in suf_lens]
        out_h = c_batch.attend(q_dec, k_suf[:, :, -1:, :], v_suf[:, :, -1:, :], scale=scale, mask="causal", active_mask=active)
        mx.eval(out_h)
        got_h = np.array(out_h.astype(mx.float32))
        for bi in range(b):
            kr, vr = c_batch.fetch_dequantized_row(bi, out_dtype=mx.float32)
            mx.eval(kr, vr)
            expected_len = l_pre + suf_lens[bi] + (1 if active[bi] else 0)
            assert int(kr.shape[2]) == expected_len
            ref_i = _fp32_sdpa_ref(
                np.array(q_dec[bi : bi + 1].astype(mx.float32)),
                np.array(kr),
                np.array(vr),
                scale=scale,
            )
            assert float(np.max(np.abs(got_h[bi : bi + 1] - ref_i))) < 2e-2

        # 2. Direct standalone fused_quantized_sdpa_shared_prefix (including causal s_len=4 & empty suffix!)
        qk_pre = mx.quantize(k_pre, group_size=64, bits=4)
        qv_pre = mx.quantize(v_pre, group_size=64, bits=4)
        qk_suf = mx.quantize(k_suf, group_size=64, bits=4)
        qv_suf = mx.quantize(v_suf, group_size=64, bits=4)
        q4 = mx.array((rng.standard_normal((b, h_q, 4, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        out_sp = fused_quantized_sdpa_shared_prefix(
            q4, qk_pre, qv_pre, qk_suf, qv_suf, scale=scale, mask="causal", k_bits=4, v_bits=4
        )
        # Explicit B*-repeated reference
        qk_rep = tuple(mx.concatenate([mx.repeat(p, b, axis=0), s], axis=2) for p, s in zip(qk_pre, qk_suf))
        qv_rep = tuple(mx.concatenate([mx.repeat(p, b, axis=0), s], axis=2) for p, s in zip(qv_pre, qv_suf))
        out_rep = fused_quantized_sdpa(q4, qk_rep, qv_rep, scale=scale, mask="causal", k_bits=4, v_bits=4)
        mx.eval(out_sp, out_rep)
        assert float(mx.max(mx.abs(out_sp.astype(mx.float32) - out_rep.astype(mx.float32))).item()) < 2e-2

        # 3. merge_attention_lse_log2 handles empty pass (-1e38) cleanly with 0 NaN
        o1 = mx.ones((2, 4, 1, 16), dtype=mx.bfloat16) * 3.0
        o2 = mx.zeros((2, 4, 1, 16), dtype=mx.bfloat16)
        l1 = mx.full((2, 4, 1, 1), 2.5, dtype=mx.float32)  # guard: allow-fp32
        l2 = mx.full((2, 4, 1, 1), -1e38, dtype=mx.float32)  # guard: allow-fp32
        merged = merge_attention_lse_log2(o1, l1, o2, l2)
        mx.eval(merged)
        assert float(mx.max(mx.abs(merged - o1)).item()) == 0.0

        # 4. rewind_to refuses rewinding into shared prefix, succeeds inside suffix
        c_dense = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_dense.attach_shared_prefix(c_pre)
        c_dense.write(k_suf[:2], v_suf[:2])
        with pytest.raises(ValueError):
            c_dense.rewind_to(l_pre - 1)
        c_dense.rewind_to(l_pre + 20)
        assert c_dense.offset == l_pre + 20 and c_dense.suffix_offset == 20


def test_fs_k7w2_sink8_vs_sink4_outlier_protection_cpu() -> None:
    """Verify `Sink8+Hot32` protects positions [4..7] in exact BF16 (0.0 error) while preserving `Sink4+Hot32`."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202604)
        k_np = (rng.standard_normal((1, 2, 128, 64)) * 0.5).astype(np.float32)
        v_np = (rng.standard_normal((1, 2, 128, 64)) * 0.5).astype(np.float32)
        # Inject strong shared-prompt outlier keys in positions [4..7]
        k_np[:, :, 4:8, 0] = 12.0
        v_np[:, :, 4:8, 1] = -9.0
        k_mx = mx.array(k_np, dtype=mx.bfloat16)
        v_mx = mx.array(v_np, dtype=mx.bfloat16)

        c8 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c4 = QuantizedKVCache(
            step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=DEFAULT_QUAROT_N_SINKS_LEGACY
        )
        assert c8.n_sinks == DEFAULT_QUAROT_N_SINKS == 8
        assert c4.n_sinks == 4 and c4.n_hot == DEFAULT_QUAROT_N_HOT == 32
        c8.write(k_mx, v_mx)
        c4.write(k_mx, v_mx)
        k8, v8 = c8.fetch_dequantized()
        k4, v4 = c4.fetch_dequantized()
        mx.eval(k8, v8, k4, v4)

        # Positions [4..7] have exact 0.0 error under Sink8+Hot32 vs non-zero Q4 quant error under Sink4+Hot32
        err_s8 = float(mx.max(mx.abs(k8[:, :, 4:8, :] - k_mx[:, :, 4:8, :])).item())
        err_s4 = float(mx.max(mx.abs(k4[:, :, 4:8, :] - k_mx[:, :, 4:8, :])).item())
        assert err_s8 == 0.0
        assert err_s4 > 0.05


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Metal GPU required for B>8 FlashDecoding parity check",
)
@pytest.mark.parametrize("d,h_q,h_kv,b", [(128, 32, 4, 16), (256, 16, 4, 16)])
def test_fs_k7w2_b_gt_8_direct_ragged_and_shared_prefix_gpu(d: int, h_q: int, h_kv: int, b: int) -> None:
    """Metal GPU parity for `sp==1` direct epilogue, ragged right-padding + `Sink8+Hot32`, and zero-copy shared prefix."""
    rng = np.random.default_rng(9000 + d + b)
    scale = 1.0 / math.sqrt(d)
    l_pre, l_suf = 256, 160
    q_mx = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    k_pre = mx.array((rng.standard_normal((1, h_kv, l_pre, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_pre = mx.array((rng.standard_normal((1, h_kv, l_pre, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    k_suf = mx.array((rng.standard_normal((b, h_kv, l_suf, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_suf = mx.array((rng.standard_normal((b, h_kv, l_suf, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)

    c_pre = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
    c_pre.write(k_pre, v_pre)
    c_b = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
    c_b.attach_shared_prefix(c_pre)
    suf_lens = [0 if i == 0 else min(l_suf - 1, 12 + i * 9) for i in range(b)]
    c_b.write_ragged(k_suf[:, :, :-1, :], v_suf[:, :, :-1, :], suf_lens)
    out = c_b.attend(q_mx, k_suf[:, :, -1:, :], v_suf[:, :, -1:, :], scale=scale, mask="causal", active_mask=[ln > 0 for ln in suf_lens])
    mx.eval(out)
    got = np.array(out.astype(mx.float32))
    for bi in range(b):
        kr, vr = c_b.fetch_dequantized_row(bi, out_dtype=mx.float32)
        mx.eval(kr, vr)
        ref_i = _fp32_sdpa_ref(np.array(q_mx[bi : bi + 1].astype(mx.float32)), np.array(kr), np.array(vr), scale=scale)
        assert float(np.max(np.abs(got[bi : bi + 1] - ref_i))) <= 1.2e-2

    # Direct sp==1 epilogue vs Split-K sp==4 parity
    qk = mx.quantize(k_suf, group_size=64, bits=4)
    qv = mx.quantize(v_suf, group_size=64, bits=4)
    o_sp1 = flash_decode_quant_gqa_metal(q_mx, qk, qv, scale=scale, k_bits=4, v_bits=4, num_splits=1)
    o_sp4 = flash_decode_quant_gqa_metal(q_mx, qk, qv, scale=scale, k_bits=4, v_bits=4, num_splits=4)
    mx.eval(o_sp1, o_sp4)
    assert float(mx.max(mx.abs(o_sp1.astype(mx.float32) - o_sp4.astype(mx.float32))).item()) <= 1e-2
