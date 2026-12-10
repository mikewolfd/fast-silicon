"""Pure-CPU tests for hoisted cascade primitives and MoE Dinkelbach length selector (`fs-e6uu`)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared.mtp_breaker import MtpCircuitBreaker, MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import (
    MOE_CPU_SUFFIX_COST,
    MOE_C_TGT,
    MOE_SUFFIX_MAX_DRAFT_K,
    MOE_SUFFIX_MIN_MATCH_LEN,
    CascadeRouterState,
    LazyMtpCatchupTracker,
    PendingMtpPair,
    SessionSuffixTree,
    select_dinkelbach_draft_len,
)


def test_zero_eager_mlx_import_and_numpy_catchup_flush() -> None:
    """`fast_shared.suffix_drafter` must import and run catch-up/Dinkelbach with MLX blocked."""
    shared_src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {shared_src!r}); "
        "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import numpy as np; "
        "from fast_shared.suffix_drafter import ("
        "    CascadeRouterState, LazyMtpCatchupTracker, MOE_C_TGT, MOE_SUFFIX_MAX_DRAFT_K,"
        "    PendingMtpPair, SessionSuffixTree, select_dinkelbach_draft_len"
        "); "
        "assert MOE_SUFFIX_MAX_DRAFT_K == 3; "
        "assert select_dinkelbach_draft_len(0.85, 4) == 3; "
        "tr = LazyMtpCatchupTracker(max_pending=4); "
        "tr.enqueue(10, np.ones((1, 8), dtype=np.float32), 5); "
        "tr.enqueue(11, np.full((1, 8), 2.0, dtype=np.float32), 6); "
        "seen = []; "
        "n = tr.flush(lambda toks, h, pos, rst: seen.append((toks, h.shape, pos, rst))); "
        "assert n == 2 and seen == [([10, 11], (1, 2, 8), [5, 6], False)]; "
        "r = CascadeRouterState(hysteresis_k0=2); "
        "assert r.choose_route([1, 2], has_mtp=True, seed_valid=True, safe_k_mtp=3) == 'suffix'; "
        "assert 'mlx' in sys.modules and sys.modules['mlx'] is None"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = shared_src
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"Zero-MLX import check failed:\n{proc.stderr}"


def test_gemma4_reexport_identity() -> None:
    """`fast_gemma4.speculative` must re-export the exact hoisted classes from `fast_shared`."""
    gemma4_src = Path(__file__).resolve().parents[2] / "fast-gemma4" / "src"
    if gemma4_src.is_dir() and str(gemma4_src) not in sys.path:
        sys.path.insert(0, str(gemma4_src))
    import fast_gemma4
    from fast_gemma4 import speculative as g4_spec

    assert g4_spec.PendingMtpPair is PendingMtpPair
    assert g4_spec.LazyMtpCatchupTracker is LazyMtpCatchupTracker
    assert g4_spec.CascadeRouterState is CascadeRouterState
    assert fast_gemma4.PendingMtpPair is PendingMtpPair
    assert fast_gemma4.LazyMtpCatchupTracker is LazyMtpCatchupTracker
    assert fast_gemma4.CascadeRouterState is CascadeRouterState


def test_lazy_mtp_catchup_tracker_auto_flush_on_full_and_legacy_overflow() -> None:
    """Bounded `<= 64`-tok ring auto-flushes losslessly when callback is attached and truncates otherwise."""
    # A. Auto-flush-on-full across a 160-token verbatim streak (>= 128 tokens) with 0 truncation & 0 resets.
    flushed_chunks: list[tuple[list[int], np.ndarray, list[int], bool]] = []

    def _on_flush(toks: list[int], h_cat: np.ndarray, pos: list[int], need_reset: bool) -> None:
        assert not need_reset
        assert len(toks) <= 64
        flushed_chunks.append((list(toks), h_cat.copy(), list(pos), bool(need_reset)))

    tr = LazyMtpCatchupTracker(max_pending=64, auto_flush_fn=_on_flush)
    all_toks = list(range(100, 260))
    all_h = [np.full((1, 1, 8), float(i), dtype=np.float32) for i in range(160)]
    pos = 10
    for off in range(0, 160, 4):
        span_t = all_toks[off : off + 4]
        span_h = all_h[off : off + 4]
        tr.enqueue_many(span_t, span_h, start_pos=pos)
        assert len(tr.pending_pairs) <= 64
        assert tr.overflowed is False
        pos += len(span_t)

    rem = tr.flush(_on_flush)
    assert rem == 32  # 160 = 64 + 64 + 32
    assert tr.auto_flushes == 2
    assert tr.catchup_calls == 3
    assert tr.catchup_tokens == 160
    assert tr.cache_resets == 0
    assert tr.overflowed is False
    assert [len(c[0]) for c in flushed_chunks] == [64, 64, 32]

    flat_toks = [t for c in flushed_chunks for t in c[0]]
    flat_pos = [p for c in flushed_chunks for p in c[2]]
    flat_h = np.concatenate([c[1] for c in flushed_chunks], axis=1)
    assert flat_toks == all_toks
    assert flat_pos == list(range(10, 170))
    assert float(np.max(np.abs(flat_h - np.concatenate(all_h, axis=1)))) == 0.0

    # B. Legacy mode (auto_flush_fn=None) preserves Gemma-4 tail-truncation + reset_cache=True semantics.
    tr_trunc = LazyMtpCatchupTracker(max_pending=8)
    for i in range(20):
        tr_trunc.enqueue(i, np.full((1, 4), float(i), dtype=np.float32), 50 + i)
    assert tr_trunc.overflowed is True
    assert len(tr_trunc.pending_pairs) == 8
    seen_trunc: list[tuple[list[int], list[int], bool]] = []
    n = tr_trunc.flush(lambda t, _h, p, r: seen_trunc.append((t, p, r)))
    assert n == 8
    assert seen_trunc == [(list(range(12, 20)), list(range(62, 70)), True)]
    assert tr_trunc.cache_resets == 1
    assert tr_trunc.overflowed is False


def test_dinkelbach_moe_selector_exact_monotonic_and_caps() -> None:
    """Verify `MOE_C_TGT` and `select_dinkelbach_draft_len` exact decisions, monotonicity, and L_q<=4 cap."""
    assert MOE_SUFFIX_MAX_DRAFT_K == 3
    assert MOE_SUFFIX_MIN_MATCH_LEN == 3
    assert MOE_C_TGT[0] == 1.0
    assert all(MOE_C_TGT[i] < MOE_C_TGT[i + 1] for i in range(7))

    # Exact calibrated regime checks
    assert select_dinkelbach_draft_len(0.0, 4) == 0
    assert select_dinkelbach_draft_len(0.15, 4) == 0
    assert select_dinkelbach_draft_len(0.50, 4) == 1
    assert select_dinkelbach_draft_len(0.70, 4) == 2
    assert select_dinkelbach_draft_len(0.85, 4) == 3
    # Default max_w=3 caps at 3 (L_q <= 4) even at p=0.98
    assert select_dinkelbach_draft_len(0.98, 7) == 3
    # Explicit max_w=4 allows w=4 at very high p_hat
    assert select_dinkelbach_draft_len(0.95, 7, max_w=4) == 4
    # Respects max_avail
    assert select_dinkelbach_draft_len(0.95, 2) == 2
    assert select_dinkelbach_draft_len(0.95, 0) == 0

    # Monotonicity across p in [0, 1]
    prev_w = 0
    for p in np.linspace(0.0, 1.0, 101):
        w = select_dinkelbach_draft_len(float(p), 7, max_w=4)
        assert w >= prev_w, f"Non-monotone Dinkelbach at p={p}: {w} < {prev_w}"
        prev_w = w

    # Edge cases: NaN, negative, high min_rate, FF-spliced base_rows > 1, draft overhead
    assert select_dinkelbach_draft_len(math.nan, 3) == 0
    assert select_dinkelbach_draft_len(-0.5, 3) == 0
    assert select_dinkelbach_draft_len(0.50, 3, min_rate=1.30) == 0  # rate=1.248 < 1.30
    assert select_dinkelbach_draft_len(0.85, 3, min_rate=1.30) == 3  # rate=1.840 > 1.30
    assert select_dinkelbach_draft_len(0.85, 2, base_rows=2, max_w=2) >= 1
    assert (
        select_dinkelbach_draft_len(0.50, 3, draft_overhead_per_tok=0.50) == 0
    )

    # P1-4 hardening: immutable MOE_C_TGT, NaN/+inf min_rate, NaN/negative overheads, base_rows < 1, bool rejection
    with pytest.raises(TypeError):
        MOE_C_TGT[0] = 9.0  # type: ignore[index]
    assert select_dinkelbach_draft_len(0.95, 3, min_rate=math.nan) == 0
    assert select_dinkelbach_draft_len(0.95, 3, min_rate=math.inf) == 0
    assert select_dinkelbach_draft_len(0.95, 3, min_rate=-math.inf) == 3
    assert select_dinkelbach_draft_len(0.95, 3, fixed_overhead=math.nan) == 0
    assert select_dinkelbach_draft_len(0.95, 3, fixed_overhead=-0.01) == 0
    assert select_dinkelbach_draft_len(0.95, 3, draft_overhead_per_tok=math.nan) == 0
    assert select_dinkelbach_draft_len(0.95, 3, draft_overhead_per_tok=-0.01) == 0
    assert select_dinkelbach_draft_len(0.95, 3, base_rows=0) == 0
    assert select_dinkelbach_draft_len(0.95, 3, base_rows=-2) == 0

    for bad_kw in (
        {"p_hat": True, "max_avail": 3},
        {"p_hat": np.bool_(True), "max_avail": 3},
        {"p_hat": 0.9, "max_avail": True},
        {"p_hat": 0.9, "max_avail": np.bool_(True)},
        {"p_hat": 0.9, "max_avail": 3, "max_w": True},
        {"p_hat": 0.9, "max_avail": 3, "max_w": np.bool_(True)},
        {"p_hat": 0.9, "max_avail": 3, "base_rows": True},
        {"p_hat": 0.9, "max_avail": 3, "base_rows": np.bool_(False)},
        {"p_hat": 0.9, "max_avail": 3, "draft_overhead_per_tok": False},
        {"p_hat": 0.9, "max_avail": 3, "draft_overhead_per_tok": np.bool_(False)},
        {"p_hat": 0.9, "max_avail": 3, "fixed_overhead": True},
        {"p_hat": 0.9, "max_avail": 3, "fixed_overhead": np.bool_(True)},
        {"p_hat": 0.9, "max_avail": 3, "min_rate": True},
        {"p_hat": 0.9, "max_avail": 3, "min_rate": np.bool_(True)},
        {"p_hat": 0.9, "max_avail": 3, "cost_curve": {0: True, 1: 1.2}},
        {"p_hat": 0.9, "max_avail": 3, "cost_curve": {0: np.bool_(True), 1: 1.2}},
        {"p_hat": 0.9, "max_avail": 3, "cost_curve": {0: 1.0, 1: True}},
        {"p_hat": 0.9, "max_avail": 3, "cost_curve": {0: 1.0, 1: np.bool_(True)}},
    ):
        with pytest.raises(ValueError, match="bool"):
            select_dinkelbach_draft_len(**bad_kw)  # type: ignore[arg-type]

    # Non-numeric cost_curve entries fail closed cleanly without uncaught TypeError/ValueError.
    assert select_dinkelbach_draft_len(0.95, 3, cost_curve={0: "bad", 1: 1.2}) == 0  # type: ignore[dict-item]
    assert select_dinkelbach_draft_len(0.95, 3, cost_curve={0: object(), 1: 1.2}) == 0  # type: ignore[dict-item]
    assert select_dinkelbach_draft_len(0.95, 3, cost_curve={0: 1.0, 1: "bad"}) == 0  # type: ignore[dict-item]
    assert select_dinkelbach_draft_len(0.95, 3, cost_curve={0: 1.0, 1: 1.2, 2: object()}) == 1  # type: ignore[dict-item]


def test_cascade_router_state_isolation_and_hysteresis() -> None:
    """Verify `CascadeRouterState` hysteresis, transitions, and `observe_breaker=False` isolation."""
    breaker = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=2, window_size=2, min_tokens_per_round=2.5, max_zero_accept_streak=2
        )
    )
    drafter = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
    router = CascadeRouterState(hysteresis_k0=2, mtp_breaker=breaker)

    # Suffix hits never observe or trip `mtp_breaker`.
    for _ in range(5):
        assert router.choose_route([10, 11], has_mtp=True, seed_valid=True, safe_k_mtp=3) == "suffix"
        router.record_suffix(2, 0, drafter)
    assert breaker.tripped is False
    assert router.suffix_verify_calls == 5

    # Hysteresis suppresses 1-step suffix gap -> k0, then 2nd miss transitions to MTP.
    assert router.choose_route([], has_mtp=True, seed_valid=True, safe_k_mtp=3) == "k0"
    assert router.hysteresis_suppressed_steps == 1
    assert router.transitions_suffix_to_mtp == 0
    assert router.choose_route([], has_mtp=True, seed_valid=True, safe_k_mtp=3) == "mtp"
    assert router.transitions_suffix_to_mtp == 1

    # observe_breaker=False records telemetry without advancing breaker rounds.
    router.record_mtp(3, 0, observe_breaker=False)
    assert router.mtp_verify_calls == 1
    assert breaker.tripped is False

    # Tripping breaker blocks future MTP routes while still allowing suffix hits.
    breaker.observe(3, 0)
    breaker.observe(3, 0)
    assert breaker.tripped is True
    assert router.choose_route([], has_mtp=True, seed_valid=True, safe_k_mtp=3) == "k0"
    assert router.choose_route([42], has_mtp=True, seed_valid=True, safe_k_mtp=3) == "suffix"
    assert router.transitions_mtp_to_suffix == 1


def test_lazy_mtp_catchup_and_router_validation() -> None:
    with pytest.raises(ValueError, match="max_pending"):
        LazyMtpCatchupTracker(max_pending=0)
    with pytest.raises(ValueError, match="bool"):
        LazyMtpCatchupTracker(max_pending=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        LazyMtpCatchupTracker(max_pending=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hysteresis_k0"):
        CascadeRouterState(hysteresis_k0=0)
    with pytest.raises(ValueError, match="bool"):
        CascadeRouterState(hysteresis_k0=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        CascadeRouterState(hysteresis_k0=np.bool_(True))  # type: ignore[arg-type]
    tr = LazyMtpCatchupTracker(max_pending=4)
    with pytest.raises(ValueError, match="Mismatched"):
        tr.enqueue_many([1, 2], [np.zeros((1, 4))], start_pos=0)
