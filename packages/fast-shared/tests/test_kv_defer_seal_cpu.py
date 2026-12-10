"""Pure-CPU tests for `fs-3u0l` UMA-headroom-gated deferred-seal BF16 prefill in `QuantizedKVCache`."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.kv_quant as kvq
from fast_shared.kv_quant import (
    DEFAULT_DEFER_SEAL_HEADROOM_MULT,
    QuantizedKVCache,
    estimate_uma_headroom_bytes,
    should_defer_seal_bf16_kv,
)


def test_uma_headroom_and_defer_seal_gate_24gb_vs_48gb_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 2.5x headroom gate allows 32K/68K on 48 GB and safely blocks >=64K / tight-RAM on 24 GB."""
    assert DEFAULT_DEFER_SEAL_HEADROOM_MULT == 2.5
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)

    # Exact 2.5x boundary checks
    bf16_32k_8l = 8 * 32768 * 2 * 4 * 256 * 2  # 1,073,741,824 B (1.0 GiB)
    bf16_64k_8l = 8 * 65536 * 2 * 4 * 256 * 2  # 2,147,483,648 B (2.0 GiB)
    bf16_68k_8l = 8 * 68247 * 2 * 4 * 256 * 2  # ~2.236 GB (W4 ctx=32768 actual tokenizer count)

    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=int(2.5 * bf16_32k_8l)) is True
    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=int(2.5 * bf16_32k_8l) - 1) is False
    assert should_defer_seal_bf16_kv(0, uma_headroom_bytes=16 << 30) is False

    # Simulated 24 GiB Base M5 (`safe_wired = 0.72 * 24 GiB = 17.28 GiB`)
    # Case A: Dense 4B + OS footprint -> 5.0 GiB healthy headroom:
    #   32K (2.5 * 1.0 GiB = 2.5 GiB) -> True; 64K (2.5 * 2.0 GiB = 5.0 GiB) -> borderline / <5.0 GiB -> False
    m5_tight_hr = estimate_uma_headroom_bytes(
        host_bytes=24 << 30,
        used_bytes=12 << 30,
        available_bytes=4 << 30,
    )
    assert m5_tight_hr == 4 << 30
    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=m5_tight_hr) is True
    assert should_defer_seal_bf16_kv(bf16_64k_8l, uma_headroom_bytes=m5_tight_hr) is False

    # Case B: 24 GiB Base M5 running heavy 15.5 GiB MoE (`wired headroom = 17.28 - 15.5 = 1.78 GiB`) -> False even at 32K
    m5_moe_hr = estimate_uma_headroom_bytes(
        host_bytes=24 << 30,
        used_bytes=int(15.5 * (1 << 30)),
        available_bytes=6 << 30,
    )
    assert m5_moe_hr < (2 << 30)
    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=m5_moe_hr) is False

    # Simulated 48 GiB M4 Pro (`safe_wired = 0.75 * 48 GiB = 36 GiB`, 4 GiB used, 20 GiB available) -> True at 32K & 68K
    m4p_hr = estimate_uma_headroom_bytes(
        host_bytes=48 << 30,
        used_bytes=4 << 30,
        available_bytes=20 << 30,
    )
    assert m4p_hr == 20 << 30
    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=m4p_hr) is True
    assert should_defer_seal_bf16_kv(bf16_68k_8l, uma_headroom_bytes=m4p_hr) is True

    # Explicit host_bytes <= 0 returns 0 immediately without probing real host RAM
    assert estimate_uma_headroom_bytes(host_bytes=0) == 0
    assert estimate_uma_headroom_bytes(host_bytes=-1) == 0

    # Mach VM headroom clamping applies for "mach", "mach_host_statistics64", and usable "mach_partial"
    for src in ("mach", "mach_host_statistics64", "mach_partial"):
        ok_snap = SimpleNamespace(
            pressure_level="normal",
            host_mem_bytes=48 << 30,
            phys_footprint_bytes=4 << 30,
            healthy_bytes=6 << 30,
            available_bytes=8 << 30,
            source=src,
        )
        monkeypatch.setattr(kvq, "sample_host_memory", lambda _s=ok_snap: _s)
        monkeypatch.setattr(kvq, "resolve_safe_wired_limit_bytes", lambda **_kw: 36 << 30)
        assert estimate_uma_headroom_bytes() == 6 << 30

    # Linux "fallback" and "mach_partial" with vm_kr != 0 (0 healthy/available) fall back cleanly to wired headroom
    for fb_snap in (
        SimpleNamespace(
            pressure_level="unknown",
            host_mem_bytes=0,
            phys_footprint_bytes=4 << 30,
            healthy_bytes=0,
            available_bytes=0,
            source="fallback",
        ),
        SimpleNamespace(
            pressure_level="normal",
            host_mem_bytes=48 << 30,
            phys_footprint_bytes=4 << 30,
            healthy_bytes=0,
            available_bytes=0,
            source="mach_partial",
        ),
    ):
        monkeypatch.setattr(kvq, "sample_host_memory", lambda _s=fb_snap: _s)
        monkeypatch.setattr(kvq, "resolve_safe_wired_limit_bytes", lambda **_kw: 36 << 30)
        monkeypatch.setattr(kvq.mx, "get_active_memory", lambda: 0)
        assert estimate_uma_headroom_bytes() == 32 << 30

    # OS warning/critical pressure immediately forces 0 headroom
    for bad_level in ("warning", "critical"):
        fake_snap = SimpleNamespace(
            pressure_level=bad_level,
            host_mem_bytes=48 << 30,
            phys_footprint_bytes=4 << 30,
            healthy_bytes=20 << 30,
            available_bytes=20 << 30,
            source="mach_host_statistics64",
        )
        monkeypatch.setattr(kvq, "sample_host_memory", lambda _s=fake_snap: _s)
        assert estimate_uma_headroom_bytes() == 0
        assert should_defer_seal_bf16_kv(bf16_32k_8l) is False

    # Env kill-switch disables defer-seal even with ample headroom
    monkeypatch.setenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", "1")
    assert should_defer_seal_bf16_kv(bf16_32k_8l, uma_headroom_bytes=32 << 30) is False


@pytest.mark.parametrize("bf16_window", [True, False])
@pytest.mark.parametrize("seq_len,chunk_sz", [(300, 64), (260, 64)])
def test_defer_seal_cold_prefill_zero_dequant_and_bit_exact_seal_cpu(
    bf16_window: bool,
    seq_len: int,
    chunk_sz: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cold defer-seal executes 0 fetch_dequantized / 0 forced evals, matches BF16 SDPA, and seals bit-exact."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202630 + int(bf16_window) * 1000 + seq_len)
        b, h_q, h_kv, d = 1, 4, 2, 128
        scale = 1.0 / math.sqrt(d)
        bits = 4 if bf16_window else 8
        use_quarot = bf16_window

        q_full = mx.array((rng.standard_normal((b, h_q, seq_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_full = mx.array((rng.standard_normal((b, h_kv, seq_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_full = mx.array((rng.standard_normal((b, h_kv, seq_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        q_dec = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(q_full, k_full, v_full, q_dec, k_dec, v_dec)

        # Reference unquantized BF16 prefill SDPA (chunk-by-chunk causal vs full)
        o_bf16_ref = mx.fast.scaled_dot_product_attention(q_full, k_full, v_full, scale=scale, mask="causal")
        mx.eval(o_bf16_ref)

        # Reference single-shot sealed cache
        c_ref = QuantizedKVCache(
            step=seq_len + 32,
            bits=bits,
            group_size=64,
            use_quarot=use_quarot,
            bf16_window=bf16_window,
            dequant_eval_token_threshold=64,
        )
        c_ref.write(k_full, v_full)

        # Deferred-seal chunked prefill (note: seq_len=260, chunk_sz=64 has final remainder chunk s_len=4 <= max_fused_q_len=8!)
        c_def = QuantizedKVCache(
            step=seq_len + 32,
            bits=bits,
            group_size=64,
            use_quarot=use_quarot,
            bf16_window=bf16_window,
            dequant_eval_token_threshold=64,
        )
        assert c_def.begin_deferred_prefill(expected_total_tokens=seq_len) is True
        assert c_def.defer_seal_active is True

        deq_calls = [0]
        orig_fd = c_def.fetch_dequantized

        def _spy_fd(*args, **kwargs):  # type: ignore[no-untyped-def]
            deq_calls[0] += 1
            return orig_fd(*args, **kwargs)

        c_def.fetch_dequantized = _spy_fd  # type: ignore[method-assign]

        eval_calls: list[int] = []
        orig_eval = mx.eval

        def _spy_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
            eval_calls.append(len(args))
            return orig_eval(*args, **kwargs)

        monkeypatch.setattr(mx, "eval", _spy_eval)
        chunk_outs: list[mx.array] = []
        for c0 in range(0, seq_len, chunk_sz):
            c1 = min(seq_len, c0 + chunk_sz)
            chunk_outs.append(
                c_def.attend(
                    q_full[:, :, c0:c1, :],
                    k_full[:, :, c0:c1, :],
                    v_full[:, :, c0:c1, :],
                    scale=scale,
                    mask="causal",
                )
            )
        assert deq_calls[0] == 0
        assert len(eval_calls) == 0
        assert c_def.offset == seq_len
        assert c_def.active_nbytes() >= 2 * b * h_kv * seq_len * d * 2
        assert c_def.allocated_nbytes() >= 2 * b * h_kv * seq_len * d * 2
        monkeypatch.setattr(mx, "eval", orig_eval)

        o_def = mx.concatenate(chunk_outs, axis=2)
        mx.eval(o_def)
        # Deferred prefill runs exact BF16 SDPA (matches unquantized BF16 reference within BF16 rounding)
        assert float(mx.max(mx.abs(o_def.astype(mx.float32) - o_bf16_ref.astype(mx.float32))).item()) < 5e-3

        # Seal with striped quantization (stripe=96) -> must be 100% bit-exact identical to single-shot write()
        sealed_n = c_def.seal_deferred_prefill(eval_on_seal=True, seal_stripe=96)
        assert sealed_n == seq_len
        assert c_def.defer_seal_active is False
        assert c_def._defer_k is None and c_def._defer_v is None
        assert c_def.offset == c_ref.offset == seq_len
        assert c_def.sink_len == c_ref.sink_len
        assert c_def.n_sealed == c_ref.n_sealed
        assert c_def.hot_len == c_ref.hot_len

        for attr in ("k_sink", "v_sink", "k_w", "k_s", "k_b", "v_w", "v_s", "v_b", "k_hot", "v_hot"):
            a_def = getattr(c_def, attr)
            a_ref = getattr(c_ref, attr)
            if a_ref is None:
                assert a_def is None
            else:
                assert a_def is not None
                lim = (
                    c_def.sink_len
                    if attr.endswith("_sink")
                    else (c_def.hot_len if attr.endswith("_hot") else c_def.n_sealed)
                )
                assert float(mx.max(mx.abs(a_def[:, :, :lim, :].astype(mx.float32) - a_ref[:, :, :lim, :].astype(mx.float32))).item()) == 0.0

        # Subsequent fused decode step matches bit-exact!
        o_dec_def = c_def.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
        o_dec_ref = c_ref.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
        mx.eval(o_dec_def, o_dec_ref)
        assert float(mx.max(mx.abs(o_dec_def.astype(mx.float32) - o_dec_ref.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("bf16_window", [True, False])
def test_defer_seal_warm_prefix_zero_double_quant_and_single_dequant_cpu(bf16_window: bool) -> None:
    """Verify warm-prefix deferred tail materializes prefix once and leaves prefix quantized words bit-exact."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202640 + int(bf16_window))
        b, h_q, h_kv, d = 1, 4, 2, 128
        pre_len = 160
        tail_len = 220
        chunk_sz = 64
        scale = 1.0 / math.sqrt(d)
        bits = 4 if bf16_window else 8
        use_quarot = bf16_window

        k_pre = mx.array((rng.standard_normal((b, h_kv, pre_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_pre = mx.array((rng.standard_normal((b, h_kv, pre_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        q_tail = mx.array((rng.standard_normal((b, h_q, tail_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_tail = mx.array((rng.standard_normal((b, h_kv, tail_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_tail = mx.array((rng.standard_normal((b, h_kv, tail_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        q_dec = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(k_pre, v_pre, q_tail, k_tail, v_tail, q_dec, k_dec, v_dec)

        c_ref = QuantizedKVCache(step=512, bits=bits, group_size=64, use_quarot=use_quarot, bf16_window=bf16_window)
        c_ref.write(k_pre, v_pre)
        c_ref.write(k_tail, v_tail)

        c_def = QuantizedKVCache(step=512, bits=bits, group_size=64, use_quarot=use_quarot, bf16_window=bf16_window)
        c_def.write(k_pre, v_pre)
        prev_sealed = c_def.n_sealed
        assert c_def.k_w is not None and c_def.v_w is not None
        pre_kw_snap = mx.contiguous(c_def.k_w[:, :, :prev_sealed, :])
        pre_vw_snap = mx.contiguous(c_def.v_w[:, :, :prev_sealed, :])
        mx.eval(pre_kw_snap, pre_vw_snap)

        local_deq_calls = [0]
        orig_local = c_def._fetch_local_dequantized_rows

        def _spy_local(*args, **kwargs):  # type: ignore[no-untyped-def]
            local_deq_calls[0] += 1
            return orig_local(*args, **kwargs)

        c_def._fetch_local_dequantized_rows = _spy_local  # type: ignore[method-assign]

        assert c_def.begin_deferred_prefill(expected_total_tokens=pre_len + tail_len) is True
        for c0 in range(0, tail_len, chunk_sz):
            c1 = min(tail_len, c0 + chunk_sz)
            out_c = c_def.attend(
                q_tail[:, :, c0:c1, :],
                k_tail[:, :, c0:c1, :],
                v_tail[:, :, c0:c1, :],
                scale=scale,
                mask="causal",
            )
            mx.eval(out_c)

        # Prefix was materialized EXACTLY ONCE across all 4 tail chunks!
        assert local_deq_calls[0] == 1
        assert c_def.seal_deferred_prefill(eval_on_seal=True) == tail_len
        assert c_def.offset == pre_len + tail_len == c_ref.offset

        # Original sealed prefix words were NEVER touched or re-quantized
        assert float(mx.max(mx.abs(c_def.k_w[:, :, :prev_sealed, :].astype(mx.float32) - pre_kw_snap.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(c_def.v_w[:, :, :prev_sealed, :].astype(mx.float32) - pre_vw_snap.astype(mx.float32))).item()) == 0.0

        # Post-seal decode matches single-shot reference bit-exact
        o_def = c_def.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
        o_ref = c_ref.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
        mx.eval(o_def, o_ref)
        assert float(mx.max(mx.abs(o_def.astype(mx.float32) - o_ref.astype(mx.float32))).item()) == 0.0


def test_defer_seal_discard_rewind_and_autoseal_guards_cpu() -> None:
    """Verify discard, rewind, ragged refusal, and auto-seal invariants on deferred QuantizedKVCache."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202650)
        b, h_q, h_kv, d = 1, 4, 2, 128
        k = mx.array((rng.standard_normal((b, h_kv, 96, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v = mx.array((rng.standard_normal((b, h_kv, 96, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(k, v)

        # 1. Discard restores exact base offset and drops staging buffers
        c1 = QuantizedKVCache(step=128, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c1.write(k[:, :, :32, :], v[:, :, :32, :])
        assert c1.begin_deferred_prefill(expected_total_tokens=96) is True
        c1.write(k[:, :, 32:80, :], v[:, :, 32:80, :])
        assert c1.offset == 80
        c1.discard_deferred_prefill()
        assert c1.defer_seal_active is False
        assert c1._defer_k is None and c1._defer_v is None
        assert c1.offset == 32

        # 2. Rewind inside deferred tail vs below base_offset
        assert c1.begin_deferred_prefill(expected_total_tokens=96) is True
        c1.write(k[:, :, 32:80, :], v[:, :, 32:80, :])
        c1.rewind_to(64)
        assert c1.defer_seal_active is True and c1.offset == 64
        c1.rewind_to(16)
        assert c1.defer_seal_active is False and c1.offset == 16 and c1._defer_k is None

        # 3. Auto-seal on extract_window_payload()
        c2 = QuantizedKVCache(step=128, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c2.begin_deferred_prefill(expected_total_tokens=96) is True
        c2.write(k, v)
        pl = c2.extract_window_payload(0, 64)
        assert pl[0] == b"kv_win_v1"
        assert c2.defer_seal_active is False and c2._defer_k is None and c2.offset == 96

        # 4. Shared prefix & ragged caches refuse deferred mode cleanly
        c_pre = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_pre.write(k[:, :, :32, :], v[:, :, :32, :])
        c_sp = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_sp.attach_shared_prefix(c_pre)
        assert c_sp.begin_deferred_prefill(expected_total_tokens=96) is False

        c_rag = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_rag.write_ragged(mx.repeat(k[:, :, :32, :], 2, axis=0), mx.repeat(v[:, :, :32, :], 2, axis=0), [16, 32])
        assert c_rag.begin_deferred_prefill(expected_total_tokens=96) is False


def test_sdpa_prefill_maybe_qtiled_exact_causal_parity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Q-sub-tiled causal SDPA matches monolithic causal SDPA to 0.0 ULP on both cold & warm prefix."""
    from fast_shared.kv_quant import _sdpa_prefill_maybe_qtiled

    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", raising=False)
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202660)
        b, h_q, h_kv, d = 1, 4, 2, 256
        scale = 1.0 / math.sqrt(d)
        # Test both cold (kv_len == s_len = 600) and warm-prefix (kv_len = 800, s_len = 600)
        for kv_len, s_len in ((600, 600), (800, 600)):
            q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            k = mx.array((rng.standard_normal((b, h_kv, kv_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            v = mx.array((rng.standard_normal((b, h_kv, kv_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(q, k, v)

            ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            # Force q_tile splitting via low score_bytes_threshold
            eval_cnt = [0]
            orig_eval = mx.eval

            def _spy_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
                eval_cnt[0] += 1
                return orig_eval(*args, **kwargs)

            monkeypatch.setattr(mx, "eval", _spy_eval)
            out_qt = _sdpa_prefill_maybe_qtiled(
                q,
                k,
                v,
                scale=scale,
                mask="causal",
                force_fused_d256=False,
                score_bytes_threshold=1024,
                target_bytes=4 * b * h_q * kv_len * 256,
            )
            monkeypatch.setattr(mx, "eval", orig_eval)
            assert eval_cnt[0] == math.ceil(s_len / 256)
            mx.eval(ref, out_qt)
            assert float(mx.max(mx.abs(out_qt.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


def test_defer_seal_edge_cases_growth_mismatch_empty_rollback_and_ragged_autoseal_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover expected_total_tokens under/overestimate, B-mismatch ValueError, s_len==0, mid-seal rollback, and ragged auto-seal."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202670)
        b, h_q, h_kv, d = 1, 4, 2, 128
        scale = 1.0 / math.sqrt(d)

        # 1. Underestimated expected_total_tokens triggers dynamic growth and seals exact written count
        c_under = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        k_all = mx.array((rng.standard_normal((b, h_kv, 300, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_all = mx.array((rng.standard_normal((b, h_kv, 300, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(k_all, v_all)
        assert c_under.begin_deferred_prefill(expected_total_tokens=64) is True
        c_under.write(k_all[:, :, :64, :], v_all[:, :, :64, :])
        assert c_under._defer_k is not None and int(c_under._defer_k.shape[2]) == 64
        c_under.write(k_all[:, :, 64:, :], v_all[:, :, 64:, :])
        assert c_under._defer_k is not None and int(c_under._defer_k.shape[2]) >= 300
        assert c_under.seal_deferred_prefill(eval_on_seal=True) == 300
        assert c_under.offset == 300 and c_under.defer_seal_active is False

        # 2. Overestimated expected_total_tokens seals only actual written tokens
        c_over = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_over.begin_deferred_prefill(expected_total_tokens=1024) is True
        c_over.write(k_all[:, :, :100, :], v_all[:, :, :100, :])
        assert c_over._defer_k is not None and int(c_over._defer_k.shape[2]) == 1024
        assert c_over.seal_deferred_prefill(eval_on_seal=True) == 100
        assert c_over.offset == 100 and c_over._defer_k is None

        # 3. Batch-size mismatch against warm committed prefix OR active staging raises ValueError cleanly
        k_b2 = mx.repeat(k_all[:, :, :32, :], 2, axis=0)
        v_b2 = mx.repeat(v_all[:, :, :32, :], 2, axis=0)
        mx.eval(k_b2, v_b2)
        c_warm = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_warm.write(k_all[:, :, :96, :], v_all[:, :, :96, :])
        assert c_warm.begin_deferred_prefill(expected_total_tokens=128) is True
        with pytest.raises(ValueError, match="batch size mismatch"):
            c_warm.write(k_b2, v_b2)
        c_warm.discard_deferred_prefill()
        assert c_warm.offset == 96

        c_cold = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_cold.begin_deferred_prefill(expected_total_tokens=128) is True
        c_cold.write(k_all[:, :, :32, :], v_all[:, :, :32, :])
        with pytest.raises(ValueError, match="batch size mismatch"):
            c_cold.write(k_b2, v_b2)
        c_cold.discard_deferred_prefill()
        assert c_cold.offset == 0

        # 4. s_len == 0 in deferred attend() returns empty output without crashing when _defer_k is None
        c_empty = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_empty.begin_deferred_prefill(expected_total_tokens=64) is True
        q0 = mx.zeros((1, h_q, 0, d), dtype=mx.bfloat16)
        k0 = mx.zeros((1, h_kv, 0, d), dtype=mx.bfloat16)
        v0 = mx.zeros((1, h_kv, 0, d), dtype=mx.bfloat16)
        out0 = c_empty.attend(q0, k0, v0, scale=scale, mask="causal")
        assert tuple(out0.shape) == (1, h_q, 0, d)
        assert c_empty.defer_seal_active is True
        c_empty.discard_deferred_prefill()

        # 5a. Warm Sink8+Hot32 lossless mid-stripe rollback (`seal_stripe=128 > 2*page_size`)
        c_fail = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_fail.write(k_all[:, :, :96, :], v_all[:, :, :96, :])
        orig_state = (c_fail.sink_len, c_fail.n_sealed, c_fail.hot_len, c_fail.offset)
        assert orig_state == (8, 32, 56, 96)
        k_pre_ref, v_pre_ref = c_fail.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_pre_ref, v_pre_ref)
        assert c_fail.begin_deferred_prefill(expected_total_tokens=300) is True
        c_fail.write(k_all[:, :, 96:300, :], v_all[:, :, 96:300, :])
        assert c_fail.offset == 300
        write_calls = [0]
        orig_write = c_fail.write

        def _boom_stripe2(k_in: mx.array, v_in: mx.array) -> int:
            write_calls[0] += 1
            if write_calls[0] == 2:
                raise RuntimeError("simulated mid-seal stripe failure")
            return orig_write(k_in, v_in)

        monkeypatch.setattr(c_fail, "write", _boom_stripe2)
        with pytest.raises(RuntimeError, match="simulated mid-seal stripe failure"):
            c_fail.seal_deferred_prefill(eval_on_seal=True, seal_stripe=128)
        assert c_fail.defer_seal_active is False
        assert c_fail._defer_k is None and c_fail._defer_v is None
        assert (c_fail.sink_len, c_fail.n_sealed, c_fail.hot_len, c_fail.offset) == orig_state
        k_post_rb, v_post_rb = c_fail.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_post_rb, v_post_rb)
        assert float(mx.max(mx.abs(k_post_rb.astype(mx.float32) - k_pre_ref.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(v_post_rb.astype(mx.float32) - v_pre_ref.astype(mx.float32))).item()) == 0.0

        # 5b. Exception inside `_quantize_and_append_sealed` on Stripe 0 (and standalone `write`) preserves `hot_len`
        c_qfail = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        c_qfail.write(k_all[:, :, :96, :], v_all[:, :, :96, :])
        qfail_state = (c_qfail.sink_len, c_qfail.n_sealed, c_qfail.hot_len, c_qfail.offset)
        k_qref, v_qref = c_qfail.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_qref, v_qref)
        orig_qappend = c_qfail._quantize_and_append_sealed

        def _boom_qappend(*_a, **_kw):  # type: ignore[no-untyped-def]
            raise RuntimeError("simulated quantize_and_append OOM")

        monkeypatch.setattr(c_qfail, "_quantize_and_append_sealed", _boom_qappend)
        with pytest.raises(RuntimeError, match="simulated quantize_and_append OOM"):
            c_qfail.write(k_all[:, :, 96:224, :], v_all[:, :, 96:224, :])
        assert (c_qfail.sink_len, c_qfail.n_sealed, c_qfail.hot_len, c_qfail.offset) == qfail_state

        assert c_qfail.begin_deferred_prefill(expected_total_tokens=224) is True
        c_qfail.write(k_all[:, :, 96:224, :], v_all[:, :, 96:224, :])
        with pytest.raises(RuntimeError, match="simulated quantize_and_append OOM"):
            c_qfail.seal_deferred_prefill(eval_on_seal=True, seal_stripe=128)
        monkeypatch.setattr(c_qfail, "_quantize_and_append_sealed", orig_qappend)
        assert c_qfail.defer_seal_active is False and c_qfail._defer_k is None
        assert (c_qfail.sink_len, c_qfail.n_sealed, c_qfail.hot_len, c_qfail.offset) == qfail_state
        k_qpost, v_qpost = c_qfail.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_qpost, v_qpost)
        assert float(mx.max(mx.abs(k_qpost.astype(mx.float32) - k_qref.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(v_qpost.astype(mx.float32) - v_qref.astype(mx.float32))).item()) == 0.0

        # 5c. Cold (`base_off == 0`) mid-stripe rollback resets all counters cleanly to 0
        c_cold_fail = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_cold_fail.begin_deferred_prefill(expected_total_tokens=256) is True
        c_cold_fail.write(k_all[:, :, :256, :], v_all[:, :, :256, :])
        cf_calls = [0]
        cf_orig_write = c_cold_fail.write

        def _boom_cold_stripe2(k_in: mx.array, v_in: mx.array) -> int:
            cf_calls[0] += 1
            if cf_calls[0] == 2:
                raise RuntimeError("simulated cold stripe2 failure")
            return cf_orig_write(k_in, v_in)

        monkeypatch.setattr(c_cold_fail, "write", _boom_cold_stripe2)
        with pytest.raises(RuntimeError, match="simulated cold stripe2 failure"):
            c_cold_fail.seal_deferred_prefill(eval_on_seal=True, seal_stripe=128)
        assert c_cold_fail.defer_seal_active is False and c_cold_fail._defer_k is None
        assert (c_cold_fail.sink_len, c_cold_fail.n_sealed, c_cold_fail.hot_len, c_cold_fail.offset) == (0, 0, 0, 0)

        # 6. Auto-seal on ragged attend() commits deferred staging and runs valid ragged attention
        c_rag = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=True)
        assert c_rag.begin_deferred_prefill(expected_total_tokens=96) is True
        c_rag.write(k_all[:, :, :64, :], v_all[:, :, :64, :])
        q_step = mx.array((rng.standard_normal((1, h_q, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_step = mx.array((rng.standard_normal((1, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_step = mx.array((rng.standard_normal((1, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(q_step, k_step, v_step)
        o_rag = c_rag.attend(q_step, k_step, v_step, scale=scale, mask="causal", seq_lens=[65])
        mx.eval(o_rag)
        assert c_rag.defer_seal_active is False
        assert c_rag._defer_k is None
        assert c_rag.offset == 65
        assert tuple(o_rag.shape) == (1, h_q, 1, d)


def test_sdpa_prefill_maybe_qtiled_variants_and_apple10_bypass_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover q_tile=128/512, remainder=1, custom array mask, and Apple10 GPU bypass."""
    from fast_shared.kv_quant import _sdpa_prefill_maybe_qtiled

    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", raising=False)
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202680)
        b, h_q, h_kv, d = 1, 4, 2, 256
        scale = 1.0 / math.sqrt(d)

        def _run_and_count(
            s_len: int,
            kv_len: int,
            *,
            mask: str | mx.array | None,
            target_rows: int,
            score_thresh: int = 1024,
        ) -> tuple[mx.array, mx.array, int]:
            q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            k = mx.array((rng.standard_normal((b, h_kv, kv_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            v = mx.array((rng.standard_normal((b, h_kv, kv_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(q, k, v)
            ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
            eval_cnt = [0]
            orig_eval = mx.eval

            def _spy_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
                eval_cnt[0] += 1
                return orig_eval(*args, **kwargs)

            monkeypatch.setattr(mx, "eval", _spy_eval)
            out = _sdpa_prefill_maybe_qtiled(
                q,
                k,
                v,
                scale=scale,
                mask=mask,
                force_fused_d256=False,
                score_bytes_threshold=score_thresh,
                target_bytes=4 * b * h_q * kv_len * target_rows,
            )
            monkeypatch.setattr(mx, "eval", orig_eval)
            mx.eval(ref, out)
            return ref, out, eval_cnt[0]

        # 1. q_tile=128 on 128 < s_len <= 256 (s_len=200 -> 2 tiles of 128 + 72)
        ref128, out128, cnt128 = _run_and_count(200, 200, mask="causal", target_rows=128)
        assert cnt128 == 2
        assert float(mx.max(mx.abs(out128.astype(mx.float32) - ref128.astype(mx.float32))).item()) == 0.0

        # 2. q_tile=512 on s_len=600 -> 2 tiles of 512 + 88
        ref512, out512, cnt512 = _run_and_count(600, 600, mask="causal", target_rows=512)
        assert cnt512 == 2
        assert float(mx.max(mx.abs(out512.astype(mx.float32) - ref512.astype(mx.float32))).item()) == 0.0

        # 3. Remainder-1 final tile (s_len=257, q_tile=256 -> tiles 256 + 1)
        ref_r1, out_r1, cnt_r1 = _run_and_count(257, 300, mask="causal", target_rows=256)
        assert cnt_r1 == 2
        assert float(mx.max(mx.abs(out_r1.astype(mx.float32) - ref_r1.astype(mx.float32))).item()) == 0.0

        # 4. Custom additive mx.array mask skips Q-tiling cleanly (no crash on mask == "causal")
        add_mask = mx.zeros((1, 1, 200, 200), dtype=mx.bfloat16)
        mx.eval(add_mask)
        ref_m, out_m, cnt_m = _run_and_count(200, 200, mask=add_mask, target_rows=128)
        assert cnt_m == 0
        assert float(mx.max(mx.abs(out_m.astype(mx.float32) - ref_m.astype(mx.float32))).item()) == 0.0

        # 5. Apple10 GPU active bypass skips Q-tiling completely (0 mid-tile evals)
        monkeypatch.setattr(kvq, "supports_apple10_nax", lambda: True)
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))
        ref_a10, out_a10, cnt_a10 = _run_and_count(300, 300, mask="causal", target_rows=128)
        assert cnt_a10 == 0
        assert float(mx.max(mx.abs(out_a10.astype(mx.float32) - ref_a10.astype(mx.float32))).item()) == 0.0


def test_non_deferred_batch_chunked_prefill_uses_qtiled_sdpa_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-deferred `B > 1` batch-chunked prefill routes through `_sdpa_prefill_maybe_qtiled` with 0.0 ULP parity."""
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", raising=False)
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(202690)
        b, h_q, h_kv, s_len, d = 2, 4, 2, 160, 256
        scale = 1.0 / math.sqrt(d)
        q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k = mx.array((rng.standard_normal((b, h_kv, s_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v = mx.array((rng.standard_normal((b, h_kv, s_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(q, k, v)

        c_b2 = QuantizedKVCache(
            step=256,
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=True,
            dequant_eval_token_threshold=1,
            dequant_eval_bytes_threshold=1,
            dequant_batch_chunk_bytes=2 * 1 * h_kv * s_len * d * 2,  # forces b_chunk=1 on B=2
        )
        qtile_calls: list[tuple[int, int]] = []
        orig_qt = kvq._sdpa_prefill_maybe_qtiled

        def _spy_qt(q_in: mx.array, k_in: mx.array, v_in: mx.array, **kw) -> mx.array:  # type: ignore[no-untyped-def]
            qtile_calls.append((int(q_in.shape[0]), int(q_in.shape[2])))
            return orig_qt(
                q_in,
                k_in,
                v_in,
                score_bytes_threshold=1024,
                target_bytes=4 * int(q_in.shape[0]) * int(q_in.shape[1]) * int(k_in.shape[2]) * 128,
                **kw,
            )

        monkeypatch.setattr(kvq, "_sdpa_prefill_maybe_qtiled", _spy_qt)
        out_b2 = c_b2.attend(q, k, v, scale=scale, mask="causal")
        mx.eval(out_b2)
        assert qtile_calls == [(1, s_len), (1, s_len)]

        # Compare against direct monolithic SDPA over the exact dequantized cache contents
        k_dq, v_dq = c_b2.fetch_dequantized(out_dtype=mx.bfloat16)
        ref_b2 = mx.fast.scaled_dot_product_attention(q, k_dq, v_dq, scale=scale, mask="causal")
        mx.eval(ref_b2)
        assert float(mx.max(mx.abs(out_b2.astype(mx.float32) - ref_b2.astype(mx.float32))).item()) == 0.0



