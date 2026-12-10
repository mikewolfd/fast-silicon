"""CPU unit tests for `fs-b3hb`: LiveMemoryGovernor escalation/cooldown guard, safe wired_limit, and kv_quant cache-coupled chunking."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.kv_quant import DEFAULT_DEQUANT_BATCH_CHUNK_BYTES, QuantizedKVCache
from fast_shared import runtime_lessons as rl
from fast_shared.runtime_lessons import (
    DEFAULT_SHED_COOLDOWN_SEC,
    HostMemorySnapshot,
    LiveMemoryGovernor,
    MemoryPressureLevel,
    get_active_mlx_cache_limit_mb,
    recommended_safe_wired_limit_bytes,
    set_active_mlx_cache_limit_mb,
)


def _fake_snap(
    *,
    host_mem_gb: float = 24.0,
    available_gb: float = 10.0,
    healthy_gb: float = 8.0,
    phys_gb: float = 6.0,
    pressure: MemoryPressureLevel = "normal",
) -> HostMemorySnapshot:
    host_b = int(host_mem_gb * (1 << 30))
    avail_b = int(available_gb * (1 << 30))
    healthy_b = int(healthy_gb * (1 << 30))
    phys_b = int(phys_gb * (1 << 30))
    return HostMemorySnapshot(
        platform="Darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_b,
        available_bytes=avail_b,
        healthy_bytes=healthy_b,
        phys_footprint_bytes=phys_b,
        compressed_bytes=0,
        file_backed_bytes=2 << 30,
        inactive_bytes=2 << 30,
        file_cache_minimum_bytes=512 << 20,
        free_pages=1000,
        speculative_pages=1000,
        external_pages=1000,
        purgeable_pages=0,
        internal_pages=1000,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,
        pressure_code=1,
        uma_fraction=phys_b / float(host_b),
        host_headroom_fraction=avail_b / float(host_b),
        source="synthetic",
    )


def test_live_memory_governor_steady_warn_cooldown_and_immediate_escalation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steady `warn` polls trigger <= 1 shed per cooldown window; `normal->warn` & `warn->critical` shed immediately."""
    assert DEFAULT_SHED_COOLDOWN_SEC == 5.0
    prev_global_cache = set_active_mlx_cache_limit_mb(None)

    cache_calls: list[int] = []
    clear_calls: list[tuple[float, int]] = []
    shed_calls: list[float] = []
    clock = [100.0]

    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", lambda mb: cache_calls.append(int(mb)))
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", lambda mb=256: clear_calls.append((clock[0], int(mb))))
    monkeypatch.setattr(rl.time, "monotonic", lambda: clock[0])

    try:
        gov = LiveMemoryGovernor(poll_interval_sec=0.0, clean_polls_to_relax=2, shed_cooldown_sec=5.0)
        assert gov.active_cache_limit_mb is None
        assert get_active_mlx_cache_limit_mb() is None
        gov.register_shed_callback(lambda: shed_calls.append(clock[0]))

        mild_snap = _fake_snap(host_mem_gb=48.0, available_gb=9.0, healthy_gb=6.5, phys_gb=0.2, pressure="warning")
        warn_snap = _fake_snap(host_mem_gb=24.0, available_gb=4.0, healthy_gb=2.0, phys_gb=17.5, pressure="warning")
        crit_snap = _fake_snap(host_mem_gb=24.0, available_gb=1.0, healthy_gb=0.5, phys_gb=19.8, pressure="critical")
        healthy_snap = _fake_snap(host_mem_gb=24.0, available_gb=14.0, healthy_gb=12.0, phys_gb=4.0, pressure="normal")

        # 1. `none -> mild` (OS background warning) clears arena once immediately (0 shed callbacks),
        #    and steady `mild` polls within 5.0s do NOT re-clear arena.
        clock[0] = 100.0
        ad_m0 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=mild_snap)
        assert ad_m0.throttle_tier == "mild" and ad_m0.cache_limit_mb == 128
        assert cache_calls == [128]
        assert clear_calls == [(100.0, 0)]
        assert shed_calls == []
        assert gov.active_cache_limit_mb == 128
        assert get_active_mlx_cache_limit_mb() == 128

        for i in range(1, 10):
            clock[0] = 100.0 + 0.25 * i
            gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=mild_snap)
        assert len(clear_calls) == 1
        assert shed_calls == []

        # 2. `mild -> warn` escalation at t=102.50 (well inside 5.0s cooldown) sheds & clears IMMEDIATELY!
        clock[0] = 102.50
        ad_w0 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=warn_snap)
        assert ad_w0.throttle_tier == "warn"
        assert len(clear_calls) == 2 and clear_calls[-1] == (102.50, 0)
        assert shed_calls == [102.50]

        # 3. 40 steady `warn` polls every 0.25s (t=102.75 .. 112.50, 10.0s span) -> ONLY 2 cooldown sheds (107.50, 112.50)!
        for i in range(1, 41):
            clock[0] = 102.50 + 0.25 * i
            gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=warn_snap)
        assert shed_calls == [102.50, 107.50, 112.50]
        assert [t for t, _ in clear_calls[1:]] == [102.50, 107.50, 112.50]
        # Verify <= 1 shed in any half-open [t0, t0 + 5.0) window during steady warn
        for idx in range(len(shed_calls) - 1):
            assert (shed_calls[idx + 1] - shed_calls[idx]) >= 5.0 - 1e-9
        assert cache_calls == [128]  # cache limit stayed 128 -> zero redundant set_mlx_cache_limit calls

        # 4. `warn -> critical` escalation at t=112.75 (0.25s after last shed!) sheds & clears IMMEDIATELY!
        clock[0] = 112.75
        ad_c0 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=crit_snap)
        assert ad_c0.throttle_tier == "critical" and ad_c0.cache_limit_mb == 64
        assert shed_calls[-1] == 112.75
        assert clear_calls[-1] == (112.75, 0)
        assert cache_calls[-1] == 64
        assert gov.active_cache_limit_mb == 64
        assert get_active_mlx_cache_limit_mb() == 64

        # 5. Steady `critical` for 4.75s triggers 0 additional sheds/clears
        for i in range(1, 20):
            clock[0] = 112.75 + 0.25 * i
            gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=crit_snap)
        assert shed_calls[-1] == 112.75
        assert len(clear_calls) == 5

        # 6. Hysteresis hold (healthy poll #1) even past cooldown does NOT shed/clear; poll #2 relaxes to `none`
        clock[0] = 120.0
        ad_h1 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy_snap)
        assert ad_h1.throttle_tier == "critical" and ad_h1.reason.startswith("hysteresis_hold:")
        assert len(shed_calls) == 4 and len(clear_calls) == 5

        clock[0] = 120.25
        ad_h2 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy_snap)
        assert ad_h2.throttle_tier == "none" and ad_h2.cache_limit_mb == 256
        assert gov.active_cache_limit_mb == 256
        assert get_active_mlx_cache_limit_mb() == 256

        # 7. Fresh `none -> warn` escalation 0.25s after relaxation sheds IMMEDIATELY
        clock[0] = 120.50
        ad_w1 = gov.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=warn_snap)
        assert ad_w1.throttle_tier == "warn"
        assert shed_calls[-1] == 120.50
        assert clear_calls[-1] == (120.50, 0)

        st = gov.stats()
        assert st["active_cache_limit_mb"] == 128
        assert st["shed_cooldown_sec"] == 5.0
        assert st["shed_suppressed_by_cooldown"] >= 50
        assert st["cache_clears"] == 6
        assert st["shed_callbacks_invoked"] == 5

        # 8. Custom `shed_cooldown_sec` (e.g. 2.0s and 0.0s) honored accurately
        shed_custom: list[float] = []
        gov_2s = LiveMemoryGovernor(poll_interval_sec=0.0, shed_cooldown_sec=2.0)
        gov_2s.register_shed_callback(lambda: shed_custom.append(clock[0]))
        for i in range(17):  # 4.0s at 0.25s steps -> sheds at 0.0, 2.0, 4.0
            clock[0] = 300.0 + 0.25 * i
            gov_2s.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=warn_snap)
        assert shed_custom == [300.0, 302.0, 304.0]

        shed_zero: list[float] = []
        gov_0s = LiveMemoryGovernor(poll_interval_sec=0.0, shed_cooldown_sec=0.0)
        gov_0s.register_shed_callback(lambda: shed_zero.append(clock[0]))
        for i in range(5):
            clock[0] = 400.0 + 0.25 * i
            gov_0s.adapt(base_b_slots=16, base_cache_limit_mb=256, apply_mlx=True, snapshot=warn_snap)
        assert len(shed_zero) == 5
    finally:
        set_active_mlx_cache_limit_mb(prev_global_cache)


def test_recommended_safe_wired_limit_bytes_profiles_cpu() -> None:
    """Verify `recommended_safe_wired_limit_bytes` across 16/24/36/48/64/128 GiB profiles & edge cases."""
    # Exact <= 24 GiB (`0.72 * host`) and >= 48 GiB (`0.75 * host`), smooth interpolation at 36 GiB (`0.735 * host`)
    prev_val = 0
    for gib in (16, 24, 36, 48, 64, 128):
        host = gib << 30
        rec_80pct = int(0.80 * host)
        rec_60pct = int(0.60 * host)

        capped = recommended_safe_wired_limit_bytes(host, rec_80pct)
        lower_rec = recommended_safe_wired_limit_bytes(host, rec_60pct)
        fallback_zero_rec = recommended_safe_wired_limit_bytes(host, 0)

        assert lower_rec == rec_60pct
        assert capped == fallback_zero_rec
        assert capped > prev_val
        prev_val = capped

        if gib <= 24:
            assert capped == int(0.72 * host)
        elif gib >= 48:
            assert capped == int(0.75 * host)
        else:
            # 36 GiB sits exactly midway between 24 GiB (0.72) and 48 GiB (0.75) -> 0.735
            assert capped == int(0.735 * host)
            assert int(0.72 * host) < capped < int(0.75 * host)

    # Real Apple M4 Pro 48 GiB (`rec_max = 40,200,896,512` ~ 78%) caps safely to 36.0 GiB
    m4p_host = 48 << 30
    m4p_rec = 40_200_896_512
    assert recommended_safe_wired_limit_bytes(m4p_host, m4p_rec) == (36 << 30)

    # Defensive edge cases
    assert recommended_safe_wired_limit_bytes(0, 123456) == 123456
    assert recommended_safe_wired_limit_bytes(0, 0) == 0
    assert recommended_safe_wired_limit_bytes(-1, -5) == 0


def test_kv_quant_cache_coupled_dequant_chunk_cap_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `QuantizedKVCache.attend` clamps chunk size to `max(16 MiB, cache_limit // 2)` when cache < 256 MiB with 0.0 parity."""
    assert DEFAULT_DEQUANT_BATCH_CHUNK_BYTES == 128 * 1024 * 1024
    prev_global_cache = set_active_mlx_cache_limit_mb(None)

    try:
        with mx.stream(mx.cpu):
            rng = np.random.default_rng(20261209)
            # FP32 `B=8, H_kv=4, L=4096, D=128`:
            #   row_bytes = 2 * 4 * 4096 * 128 * 4 = 16 MiB
            #   dequant_nbytes = 8 * 16 MiB = 128 MiB
            # Chunk counts:
            #   cache=None or 256 -> eff_chunk=128 MiB -> 128 > 128 False -> 1 eval (unsplit)
            #   cache=128 (warn)  -> eff_chunk=64 MiB  -> b_chunk=4 -> 2 evals
            #   cache=64 (crit)   -> eff_chunk=32 MiB  -> b_chunk=2 -> 4 evals
            #   cache=0 (floor)   -> eff_chunk=16 MiB  -> b_chunk=1 -> 8 evals
            b, h_q, h_kv, d, l_pre, s_q = 8, 4, 4, 128, 4080, 16
            scale = 1.0 / math.sqrt(float(d))

            k_pre = mx.array((rng.standard_normal((b, h_kv, l_pre, d)) * 0.25).astype(np.float32), dtype=mx.float32)
            v_pre = mx.array((rng.standard_normal((b, h_kv, l_pre, d)) * 0.25).astype(np.float32), dtype=mx.float32)
            q = mx.array((rng.standard_normal((b, h_q, s_q, d)) * 0.25).astype(np.float32), dtype=mx.float32)
            kn = mx.array((rng.standard_normal((b, h_kv, s_q, d)) * 0.25).astype(np.float32), dtype=mx.float32)
            vn = mx.array((rng.standard_normal((b, h_kv, s_q, d)) * 0.25).astype(np.float32), dtype=mx.float32)
            mx.eval(k_pre, v_pre, q, kn, vn)

            orig_eval = mx.eval
            eval_calls: list[int] = []

            def _counting_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
                eval_calls.append(len(args))
                return orig_eval(*args, **kwargs)

            for mode_kw in (
                dict(bits=4, group_size=64, use_quarot=True, bf16_window=True),
                dict(bits=8, group_size=64, use_quarot=False, bf16_window=False),
            ):
                base_cache = QuantizedKVCache(step=4096, **mode_kw)
                base_cache.write(k_pre, v_pre)
                orig_eval(*[x for x in (base_cache.k_sink, base_cache.v_sink, base_cache.k_w, base_cache.k_s, base_cache.k_b, base_cache.v_w, base_cache.v_s, base_cache.v_b, base_cache.k_hot, base_cache.v_hot) if x is not None])

                snap_hot = (
                    mx.array(base_cache.k_hot) if base_cache.k_hot is not None else None,
                    mx.array(base_cache.v_hot) if base_cache.v_hot is not None else None,
                )
                snap_meta = (base_cache.offset, base_cache.n_sealed, base_cache.sink_len, base_cache.hot_len)
                if snap_hot[0] is not None:
                    orig_eval(snap_hot[0], snap_hot[1])

                def _reset_cache() -> None:
                    base_cache.offset, base_cache.n_sealed, base_cache.sink_len, base_cache.hot_len = snap_meta
                    base_cache._last_seal_backup = None
                    if snap_hot[0] is not None:
                        base_cache.k_hot = mx.array(snap_hot[0])
                        base_cache.v_hot = mx.array(snap_hot[1])
                        orig_eval(base_cache.k_hot, base_cache.v_hot)

                outputs: dict[str, mx.array] = {}
                for label, cache_mb, expected_evals in (
                    ("unset", None, 1),
                    ("normal_256", 256, 1),
                    ("warn_128", 128, 2),
                    ("crit_64", 64, 4),
                    ("floor_0", 0, 8),
                ):
                    _reset_cache()
                    set_active_mlx_cache_limit_mb(cache_mb)
                    eval_calls.clear()
                    monkeypatch.setattr(mx, "eval", _counting_eval)
                    out = base_cache.attend(q, kn, vn, scale=scale, mask="causal")
                    monkeypatch.setattr(mx, "eval", orig_eval)
                    orig_eval(out)
                    assert len(eval_calls) == expected_evals, (
                        f"mode={mode_kw} label={label}: expected {expected_evals} evals, got {len(eval_calls)}"
                    )
                    outputs[label] = out

                ref = outputs["unset"]
                for label, out in outputs.items():
                    diff = float(mx.max(mx.abs(ref - out)).item())
                    assert diff == 0.0, f"mode={mode_kw} label={label}: drift {diff} != 0.0"

            # Explicit caller chunk cap (< 16 MiB) is NEVER widened when governor sets cache_limit_mb=128
            set_active_mlx_cache_limit_mb(128)
            c_small = QuantizedKVCache(
                step=64,
                bits=4,
                group_size=64,
                use_quarot=True,
                dequant_eval_token_threshold=128,
                dequant_batch_chunk_bytes=131072,  # 128 KiB -> b_chunk=4 for row_bytes=32 KiB
            )
            k_sm = mx.array((rng.standard_normal((8, 2, 48, 64)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            v_sm = mx.array((rng.standard_normal((8, 2, 48, 64)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            q_sm = mx.array((rng.standard_normal((8, 4, 16, 64)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            kn_sm = mx.array((rng.standard_normal((8, 2, 16, 64)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            vn_sm = mx.array((rng.standard_normal((8, 2, 16, 64)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
            c_small.write(k_sm, v_sm)
            eval_calls.clear()
            monkeypatch.setattr(mx, "eval", _counting_eval)
            out_sm = c_small.attend(q_sm, kn_sm, vn_sm, scale=1.0 / 8.0, mask="causal")
            monkeypatch.setattr(mx, "eval", orig_eval)
            orig_eval(out_sm)
            assert len(eval_calls) == 2  # 8 rows / 4 rows per chunk = 2 chunks
    finally:
        set_active_mlx_cache_limit_mb(prev_global_cache)
