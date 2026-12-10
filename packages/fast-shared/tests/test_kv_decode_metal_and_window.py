"""Tests for Split-K GQA Metal FlashDecoding (`fs-1dob`) and Sink4+Hot32 BF16 KV window (`fs-hnqq`)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.kv_quant import (
    DEFAULT_QUAROT_N_HOT,
    DEFAULT_QUAROT_N_SINKS,
    DEFAULT_QUAROT_N_SINKS_LEGACY,
    DEFAULT_QUAROT_PAGE_SIZE,
    QuantizedKVCache,
    fused_quantized_sdpa,
)
from fast_shared.prefix_tree import payload_nbytes
from fast_shared._kv_decode_metal import (
    can_use_flash_decode_quant_gqa_metal,
    flash_decode_quant_gqa_metal,
)


def _fp32_sdpa_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
    causal: bool = False,
) -> np.ndarray:
    """Exact FP32 GQA attention reference for `[B, H_q, S, D]` x `[B, H_kv, L, D]`."""
    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    l_len = k.shape[2]
    gqa = h_q // h_kv
    k_rep = np.repeat(k, gqa, axis=1).astype(np.float32)
    v_rep = np.repeat(v, gqa, axis=1).astype(np.float32)
    scores = np.einsum("bhsd,bhld->bhsl", q.astype(np.float32), k_rep) * float(scale)
    if causal and s_len > 1:
        q_idx = np.arange(l_len - s_len, l_len)[:, None]
        k_idx = np.arange(l_len)[None, :]
        scores = np.where(k_idx <= q_idx, scores, -1e9)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("bhsl,bhld->bhsd", probs, v_rep).astype(np.float32)


def test_quantized_kv_cache_sink_hot_window_defaults_and_invariants_cpu() -> None:
    """Verify `fs-hnqq` + `fs-k7w2`: Sink8+Hot32 default, Sink4+Hot32 compat, 0.0-drift chunking, rewind, PrefixTree."""
    with mx.stream(mx.cpu):
        # Default bf16_window=True uses Sink8+Hot32 (`fs-k7w2`)
        c_q4_win = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_q4_win.has_bf16_window
        assert DEFAULT_QUAROT_N_SINKS == 8 and DEFAULT_QUAROT_N_SINKS_LEGACY == 4
        assert (c_q4_win.n_sinks, c_q4_win.n_hot, c_q4_win.page_size) == (
            DEFAULT_QUAROT_N_SINKS,
            DEFAULT_QUAROT_N_HOT,
            DEFAULT_QUAROT_PAGE_SIZE,
        )

        # Explicit n_sinks=4 preserves full Sink4+Hot32 compatibility (`d77b08c`)
        c_s4 = QuantizedKVCache(
            step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=DEFAULT_QUAROT_N_SINKS_LEGACY
        )
        assert (c_s4.n_sinks, c_s4.n_hot, c_s4.page_size) == (4, 32, 32)

        c_q8 = QuantizedKVCache(step=32, bits=8, group_size=64, use_quarot=False)
        assert not c_q8.has_bf16_window
        assert (c_q8.n_sinks, c_q8.n_hot, c_q8.page_size) == (0, 0, 1)

        c_flat = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True)
        assert not c_flat.has_bf16_window

        rng = np.random.default_rng(1208)
        b, h_kv, total_len, d = 2, 2, 105, 64
        k_all = mx.array(rng.standard_normal((b, h_kv, total_len, d)).astype(np.float32), dtype=mx.bfloat16)
        v_all = mx.array(rng.standard_normal((b, h_kv, total_len, d)).astype(np.float32), dtype=mx.bfloat16)

        # 1. Exact 0.0-drift equivalence across both Sink4+Hot32 and Sink8+Hot32: 1-shot vs uneven vs 1-tok
        for n_sk in (4, 8):
            c_one = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=n_sk)
            c_one.write(k_all, v_all)

            c_uneven = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=n_sk)
            pos = 0
            for step_len in (2, 5, 19, 14, 33, 1, 31):
                c_uneven.write(k_all[:, :, pos : pos + step_len, :], v_all[:, :, pos : pos + step_len, :])
                pos += step_len
            assert pos == total_len

            c_tok = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=n_sk)
            for t in range(total_len):
                c_tok.write(k_all[:, :, t : t + 1, :], v_all[:, :, t : t + 1, :])

            k1, v1 = c_one.fetch_dequantized()
            k2, v2 = c_uneven.fetch_dequantized()
            k3, v3 = c_tok.fetch_dequantized()
            mx.eval(k1, v1, k2, v2, k3, v3)
            assert float(mx.max(mx.abs(k1 - k2)).item()) == 0.0
            assert float(mx.max(mx.abs(v1 - v2)).item()) == 0.0
            assert float(mx.max(mx.abs(k1 - k3)).item()) == 0.0
            assert float(mx.max(mx.abs(v1 - v3)).item()) == 0.0
            # Sink [0:n_sk] and hot tail [n_sk+64:105] stay exact BF16
            assert c_one.sink_len == n_sk and c_one.n_sealed == 64 and c_one.hot_len == (total_len - n_sk - 64)
            assert float(mx.max(mx.abs(k1[:, :, :n_sk, :] - k_all[:, :, :n_sk, :])).item()) == 0.0
            assert float(mx.max(mx.abs(k1[:, :, n_sk + 64 :, :] - k_all[:, :, n_sk + 64 :, :])).item()) == 0.0

        # 2. Exact 0.0-drift rewind_to across a seal boundary (Sink4+Hot32 and Sink8+Hot32)
        for n_sk in (4, 8):
            # Second seal boundary is at n_sk + 64 + 32 = 100 (n_sk=4) or 104 (n_sk=8)
            pre_cut = n_sk + 64 + 30
            post_cut = n_sk + 64 + 34
            k_ext = mx.concatenate([k_all, k_all[:, :, :8, :]], axis=2)
            v_ext = mx.concatenate([v_all, v_all[:, :, :8, :]], axis=2)
            c_rw = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=n_sk)
            c_rw.write(k_ext[:, :, :pre_cut, :], v_ext[:, :, :pre_cut, :])
            assert c_rw.n_sealed == 32 and c_rw.hot_len == 62
            k_pre, v_pre = c_rw.fetch_dequantized()
            mx.eval(k_pre, v_pre)
            c_rw.write(k_ext[:, :, pre_cut:post_cut, :], v_ext[:, :, pre_cut:post_cut, :])
            assert c_rw.n_sealed == 64 and c_rw.hot_len == 34
            c_rw.rewind_to(pre_cut)
            assert c_rw.offset == pre_cut and c_rw.n_sealed == 32 and c_rw.hot_len == 62
            k_post, v_post = c_rw.fetch_dequantized()
            mx.eval(k_post, v_post)
            assert float(mx.max(mx.abs(k_pre - k_post)).item()) == 0.0
            assert float(mx.max(mx.abs(v_pre - v_post)).item()) == 0.0

            # Deep rewind into sealed region and into sink
            c_rw.rewind_to(20)
            assert c_rw.offset == 20 and c_rw.sink_len == n_sk and c_rw.n_sealed == (20 - n_sk) and c_rw.hot_len == 0
            c_rw.rewind_to(2)
            assert c_rw.offset == 2 and c_rw.sink_len == 2 and c_rw.n_sealed == 0 and c_rw.hot_len == 0

        # 3. Exact 0.0-drift PrefixTree extract_window_payload / append_window_payloads across odd lengths
        for cut in (3, 4, 8, 13, 36, 37, 68, 72, 105):
            c_ref = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
            c_ref.write(k_all[:, :, :cut, :], v_all[:, :, :cut, :])
            pl = c_ref.extract_window_payload(0, cut)
            assert payload_nbytes(pl) > 0
            c_res = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
            c_res.append_window_payloads([pl])
            kr, vr = c_ref.fetch_dequantized()
            ks, vs = c_res.fetch_dequantized()
            mx.eval(kr, vr, ks, vs)
            assert float(mx.max(mx.abs(kr - ks)).item()) == 0.0
            assert float(mx.max(mx.abs(vr - vs)).item()) == 0.0

        # Cross-restore compatibility: Sink4 payload -> Sink8 cache AND Sink8 payload -> Sink4 cache
        c_s4_src = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=4)
        c_s4_src.write(k_all, v_all)
        pl_s4 = c_s4_src.extract_window_payload(0, total_len)
        c_s8_dst = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=8)
        c_s8_dst.append_window_payloads([pl_s4])
        assert c_s8_dst.offset == total_len and c_s8_dst.sink_len == 8
        k_s4_ref, v_s4_ref = c_s4_src.fetch_dequantized()
        k_s8_got, v_s8_got = c_s8_dst.fetch_dequantized()
        mx.eval(k_s4_ref, v_s4_ref, k_s8_got, v_s8_got)
        assert float(mx.max(mx.abs(k_s4_ref - k_s8_got)).item()) == 0.0
        assert float(mx.max(mx.abs(v_s4_ref - v_s8_got)).item()) == 0.0

        # Incremental multi-chunk PrefixTree restore ([0:32], [32:64], [64:105])
        c_one_s8 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_one_s8.write(k_all, v_all)
        k1_s8, v1_s8 = c_one_s8.fetch_dequantized()
        chunks = [
            c_one_s8.extract_window_payload(0, 32),
            c_one_s8.extract_window_payload(32, 64),
            c_one_s8.extract_window_payload(64, 105),
        ]
        c_multi = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_multi.append_window_payloads(chunks)
        km, vm = c_multi.fetch_dequantized()
        mx.eval(k1_s8, v1_s8, km, vm)
        assert float(mx.max(mx.abs(k1_s8 - km)).item()) == 0.0
        assert float(mx.max(mx.abs(v1_s8 - vm)).item()) == 0.0

        # 4. compact_rows preserves sink + sealed + hot rows identically
        c_cmp = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_cmp.write(k_all, v_all)
        arrs = c_cmp.compact_rows(mx.array([1], dtype=mx.int32))
        mx.eval(*arrs)
        kc, vc = c_cmp.fetch_dequantized()
        mx.eval(kc, vc)
        assert kc.shape[0] == 1
        assert float(mx.max(mx.abs(kc[0] - k1_s8[1])).item()) == 0.0
        assert float(mx.max(mx.abs(vc[0] - v1_s8[1])).item()) == 0.0

        # 5. Legacy slice_quantized + append_cached_quantized remains compatible
        sl = c_one_s8.slice_quantized(0, 40)
        c_leg = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_leg.append_cached_quantized(*sl)
        assert c_leg.offset == 40
        assert c_leg.active_nbytes() > 0 and c_leg.allocated_nbytes() >= c_leg.active_nbytes()


def test_windowed_attend_parity_cpu() -> None:
    """Verify `QuantizedKVCache.attend` CPU fallback (`concat_softmax`) matches exact FP32 SDPA."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(20261208)
        b, h_q, h_kv, d = 1, 8, 2, 128
        scale = 1.0 / math.sqrt(d)
        k_pre = mx.array(rng.standard_normal((b, h_kv, 80, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
        v_pre = mx.array(rng.standard_normal((b, h_kv, 80, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)

        cache = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        cache.write(k_pre, v_pre)

        for s_len in (1, 4):
            q = mx.array(rng.standard_normal((b, h_q, s_len, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
            kn = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
            vn = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
            out = cache.attend(q, kn, vn, scale=scale, mask="causal")
            k_dq, v_dq = cache.fetch_dequantized(out_dtype=mx.bfloat16)
            mx.eval(out, k_dq, v_dq)
            ref = _fp32_sdpa_ref(
                np.array(q.astype(mx.float32)),
                np.array(k_dq.astype(mx.float32)),
                np.array(v_dq.astype(mx.float32)),
                scale=scale,
                causal=(s_len > 1),
            )
            got = np.array(out.astype(mx.float32))
            max_abs = float(np.max(np.abs(got - ref)))
            assert max_abs < 2e-2, f"s_len={s_len} CPU windowed attend drift {max_abs}"


def test_kv_decode_metal_dispatch_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `can_use_flash_decode_quant_gqa_metal` enforces D=64, s_len, mask, D=128, and env guards."""
    kw = mx.zeros((1, 4, 256, 32), dtype=mx.uint32)
    ks = mx.zeros((1, 4, 256, 4), dtype=mx.bfloat16)
    kb = mx.zeros((1, 4, 256, 4), dtype=mx.bfloat16)
    q256 = mx.zeros((1, 16, 1, 256), dtype=mx.bfloat16)

    # Env disable guard always returns False
    monkeypatch.setenv("FAST_SILICON_DISABLE_KV_DECODE_METAL", "1")
    assert not can_use_flash_decode_quant_gqa_metal(
        q256, (kw, ks, kb), (kw, ks, kb), k_bits=4, v_bits=4
    )
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DECODE_METAL", raising=False)

    # Narrow D=64 head (Row 10) always rejected
    q64 = mx.zeros((1, 16, 1, 64), dtype=mx.bfloat16)
    kw64 = mx.zeros((1, 4, 256, 8), dtype=mx.uint32)
    ks64 = mx.zeros((1, 4, 256, 1), dtype=mx.bfloat16)
    assert not can_use_flash_decode_quant_gqa_metal(
        q64, (kw64, ks64, ks64), (kw64, ks64, ks64), k_bits=4, v_bits=4
    )

    # Prefill s_len > 8 always rejected (Row 57)
    q_pf = mx.zeros((1, 16, 16, 256), dtype=mx.bfloat16)
    assert not can_use_flash_decode_quant_gqa_metal(
        q_pf, (kw, ks, kb), (kw, ks, kb), k_bits=4, v_bits=4
    )

    # Explicit array mask rejected (falls back to MLX)
    arr_mask = mx.zeros((1, 1, 1, 256), dtype=mx.bfloat16)
    assert not can_use_flash_decode_quant_gqa_metal(
        q256, (kw, ks, kb), (kw, ks, kb), mask=arr_mask, k_bits=4, v_bits=4
    )

    # D=128 short Q4 without sink/hot rejected (gated to L>=8192 or Q8 or fused Sink+Hot)
    q128 = mx.zeros((1, 32, 1, 128), dtype=mx.bfloat16)
    kw128 = mx.zeros((1, 4, 256, 16), dtype=mx.uint32)
    ks128 = mx.zeros((1, 4, 256, 2), dtype=mx.bfloat16)
    assert not can_use_flash_decode_quant_gqa_metal(
        q128, (kw128, ks128, ks128), (kw128, ks128, ks128), k_bits=4, v_bits=4
    )


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Metal GPU required for flash_decode_quant_gqa_metal parity check",
)
@pytest.mark.parametrize(
    "d,h_q,h_kv,b,s_len,l_len,k_bits,v_bits,causal,with_window,strided,skew_needle",
    [
        (256, 16, 4, 1, 1, 257, 4, 4, False, False, False, False),
        (256, 16, 4, 1, 1, 37, 8, 8, False, False, True, False),
        (256, 16, 4, 1, 1, 1, 4, 4, False, False, False, False),
        (256, 16, 4, 1, 1, 300, 4, 3, False, False, False, True),
        (256, 16, 4, 2, 4, 257, 4, 4, True, False, True, False),
        (256, 16, 4, 1, 1, 257, 4, 4, False, True, True, True),
        (256, 16, 4, 1, 4, 257, 4, 4, True, True, False, False),
        (256, 4, 4, 1, 1, 129, 4, 4, False, False, False, False),  # GQA=1
        (128, 32, 4, 1, 1, 257, 4, 4, False, False, False, True),
        (128, 32, 4, 1, 1, 257, 8, 8, False, False, True, False),
        (128, 32, 4, 2, 4, 257, 4, 3, True, True, False, False),
    ],
)
def test_flash_decode_quant_gqa_metal_parity_gpu(
    d: int,
    h_q: int,
    h_kv: int,
    b: int,
    s_len: int,
    l_len: int,
    k_bits: int,
    v_bits: int,
    causal: bool,
    with_window: bool,
    strided: bool,
    skew_needle: bool,
) -> None:
    """Verify `flash_decode_quant_gqa_metal` matches FP32 reference across shapes, bits, strided views & Sink+Hot."""
    rng = np.random.default_rng(1000 + d + l_len + k_bits * 10 + v_bits)
    scale = 1.0 / math.sqrt(d)
    q_np = (rng.standard_normal((b, h_q, s_len, d)) * 0.5).astype(np.float32)
    alloc_l = l_len + 64 if strided else l_len
    k_np = (rng.standard_normal((b, h_kv, alloc_l, d)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((b, h_kv, alloc_l, d)) * 0.5).astype(np.float32)
    if skew_needle and l_len > 10:
        # Inject extreme needle at token 7 so softmax concentrates >0.999 mass on one token
        k_np[:, :, 7, :] = q_np[:, :: (h_q // h_kv), 0, :] * 8.0

    q_mx = mx.array(q_np, dtype=mx.bfloat16)
    k_mx = mx.array(k_np, dtype=mx.bfloat16)
    v_mx = mx.array(v_np, dtype=mx.bfloat16)
    kw, ks, kb = mx.quantize(k_mx, group_size=64, bits=k_bits)
    vw, vs, vb = mx.quantize(v_mx, group_size=64, bits=v_bits)
    kw_v, ks_v, kb_v = kw[:, :, :l_len, :], ks[:, :, :l_len, :], kb[:, :, :l_len, :]
    vw_v, vs_v, vb_v = vw[:, :, :l_len, :], vs[:, :, :l_len, :], vb[:, :, :l_len, :]

    k_sink = v_sink = k_hot = v_hot = None
    if with_window:
        k_sink = mx.array((rng.standard_normal((b, h_kv, 4, d)) * 0.7).astype(np.float32), dtype=mx.bfloat16)
        v_sink = mx.array((rng.standard_normal((b, h_kv, 4, d)) * 0.7).astype(np.float32), dtype=mx.bfloat16)
        k_hot = mx.array((rng.standard_normal((b, h_kv, 32, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        v_hot = mx.array((rng.standard_normal((b, h_kv, 32, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)

    out = flash_decode_quant_gqa_metal(
        q_mx,
        (kw_v, ks_v, kb_v),
        (vw_v, vs_v, vb_v),
        scale=scale,
        mask="causal" if causal else None,
        k_bits=k_bits,
        v_bits=v_bits,
        group_size=64,
        k_sink_bf16=k_sink,
        v_sink_bf16=v_sink,
        k_hot_bf16=k_hot,
        v_hot_bf16=v_hot,
    )
    # Build exact FP32 reference over the exact dequantized K/V + BF16 sink/hot
    k_dq = mx.dequantize(kw_v, ks_v, kb_v, group_size=64, bits=k_bits, dtype=mx.float32)
    v_dq = mx.dequantize(vw_v, vs_v, vb_v, group_size=64, bits=v_bits, dtype=mx.float32)
    if with_window:
        assert k_sink is not None and v_sink is not None and k_hot is not None and v_hot is not None
        k_ref = mx.concatenate([k_sink.astype(mx.float32), k_dq, k_hot.astype(mx.float32)], axis=2)
        v_ref = mx.concatenate([v_sink.astype(mx.float32), v_dq, v_hot.astype(mx.float32)], axis=2)
    else:
        k_ref, v_ref = k_dq, v_dq
    mx.eval(out, k_ref, v_ref)

    ref = _fp32_sdpa_ref(
        np.array(q_mx.astype(mx.float32)),
        np.array(k_ref),
        np.array(v_ref),
        scale=scale,
        causal=causal,
    )
    got = np.array(out.astype(mx.float32))
    max_abs = float(np.max(np.abs(got - ref)))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
    assert max_abs <= 1.2e-2, f"max_abs={max_abs} too high (BF16 out)"
    assert cos >= 0.9999, f"cos={cos} too low"

    # Also confirm fused_quantized_sdpa routes to Metal seamlessly on D=256
    if d == 256:
        out_via_api = fused_quantized_sdpa(
            q_mx,
            (kw_v, ks_v, kb_v),
            (vw_v, vs_v, vb_v),
            scale=scale,
            mask="causal" if causal else None,
            k_bits=k_bits,
            k_group_size=64,
            v_bits=v_bits,
            v_group_size=64,
            k_sink_bf16=k_sink,
            v_sink_bf16=v_sink,
            k_hot_bf16=k_hot,
            v_hot_bf16=v_hot,
        )
        mx.eval(out_via_api)
        assert float(mx.max(mx.abs(out_via_api - out)).item()) == 0.0


def test_kv_decode_metal_no_divergent_simd_shuffle_cpu() -> None:
    """Guard (`fs-ecqs`): D=128/256 kernels use constant-lane broadcast+rotate_down, never lane-divergent simd_shuffle."""
    import inspect
    from fast_shared import _kv_decode_metal as kv_m

    for fn in (kv_m._build_flash_decode_d128_2tok_kernel, kv_m._build_flash_decode_d256_kernel):
        src = inspect.getsource(fn)
        assert "simd_shuffle(p_loc_" not in src, f"Regressed lane-divergent simd_shuffle in {fn.__name__}"
        assert "simd_broadcast(p_loc_" in src
        assert "simd_shuffle_rotate_down(p_loc_" in src
        assert "ks_off +=" in src and "vs_off +=" in src


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Metal GPU required for ragged partial-tail FlashDecoding parity check",
)
@pytest.mark.parametrize(
    "d,h_q,h_kv,l_len,k_bits,v_bits,with_window,direct_sp1",
    [
        (128, 32, 4, 31, 4, 4, False, True),
        (128, 32, 4, 33, 4, 3, True, False),
        (128, 32, 4, 193, 8, 8, True, True),
        (256, 16, 4, 17, 4, 3, False, True),
        (256, 16, 4, 193, 4, 4, True, False),
    ],
)
def test_flash_decode_quant_gqa_metal_ragged_partial_tail_gpu(
    d: int,
    h_q: int,
    h_kv: int,
    l_len: int,
    k_bits: int,
    v_bits: int,
    with_window: bool,
    direct_sp1: bool,
) -> None:
    """Verify `fs-ecqs` rotate_down + offset-inc kernels on ragged partial tails, Sink+Hot & sp=1 direct epilogue."""
    rng = np.random.default_rng(7700 + d + l_len + k_bits * 10 + v_bits)
    b, s_len = 2, 2
    scale = 1.0 / math.sqrt(d)
    q_mx = mx.array(rng.standard_normal((b, h_q, s_len, d)).astype(np.float32) * 0.5, dtype=mx.float16)
    k_mx = mx.array(rng.standard_normal((b, h_kv, l_len + 32, d)).astype(np.float32) * 0.5, dtype=mx.float16)
    v_mx = mx.array(rng.standard_normal((b, h_kv, l_len + 32, d)).astype(np.float32) * 0.5, dtype=mx.float16)
    kw, ks, kb = mx.quantize(k_mx, group_size=64, bits=k_bits)
    vw, vs, vb = mx.quantize(v_mx, group_size=64, bits=v_bits)
    qk = (kw[:, :, :l_len, :], ks[:, :, :l_len, :], kb[:, :, :l_len, :])
    qv = (vw[:, :, :l_len, :], vs[:, :, :l_len, :], vb[:, :, :l_len, :])
    ksink = vsink = khot = vhot = None
    if with_window:
        ksink = mx.array(rng.standard_normal((b, h_kv, 8, d)).astype(np.float32) * 0.6, dtype=mx.float16)
        vsink = mx.array(rng.standard_normal((b, h_kv, 8, d)).astype(np.float32) * 0.6, dtype=mx.float16)
        khot = mx.array(rng.standard_normal((b, h_kv, 32, d)).astype(np.float32) * 0.5, dtype=mx.float16)
        vhot = mx.array(rng.standard_normal((b, h_kv, 32, d)).astype(np.float32) * 0.5, dtype=mx.float16)
    l_tot = l_len + (40 if with_window else 0)
    r_ends = [max(5, l_tot - 19), l_tot - 1]
    out = flash_decode_quant_gqa_metal(
        q_mx,
        qk,
        qv,
        scale=scale,
        mask="causal",
        k_bits=k_bits,
        v_bits=v_bits,
        k_sink_bf16=ksink,
        v_sink_bf16=vsink,
        k_hot_bf16=khot,
        v_hot_bf16=vhot,
        row_ends=r_ends,
        num_splits=1 if direct_sp1 else None,
    )
    k_dq = mx.dequantize(*qk, group_size=64, bits=k_bits, dtype=mx.float32)
    v_dq = mx.dequantize(*qv, group_size=64, bits=v_bits, dtype=mx.float32)
    if with_window:
        assert ksink is not None and vsink is not None and khot is not None and vhot is not None
        k_ref = mx.concatenate([ksink.astype(mx.float32), k_dq, khot.astype(mx.float32)], axis=2)
        v_ref = mx.concatenate([vsink.astype(mx.float32), v_dq, vhot.astype(mx.float32)], axis=2)
    else:
        k_ref, v_ref = k_dq, v_dq
    mx.eval(out, k_ref, v_ref)
    got = np.asarray(out.astype(mx.float32))
    assert np.all(np.isfinite(got))
    k_np = np.asarray(k_ref)
    v_np = np.asarray(v_ref)
    q_np = np.asarray(q_mx.astype(mx.float32))
    for bi in range(b):
        re_b = r_ends[bi]
        ref_b = _fp32_sdpa_ref(q_np[bi : bi + 1], k_np[bi : bi + 1, :, :re_b, :], v_np[bi : bi + 1, :, :re_b, :], scale=scale, causal=True)
        max_abs = float(np.max(np.abs(got[bi : bi + 1] - ref_b)))
        assert max_abs <= 2.5e-3, f"bi={bi} max_abs={max_abs:.4e}"

