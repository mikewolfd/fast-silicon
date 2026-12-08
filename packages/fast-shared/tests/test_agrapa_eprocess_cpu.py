"""Offline pure-CPU unit & Monte Carlo tests for aGRAPA paired betting e-processes (fs-xnqy)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_shared.outcome_eval.metrics import (
    DEFAULT_AGRAPA_ALPHA,
    DEFAULT_AGRAPA_BET_CAP,
    DEFAULT_AGRAPA_PRIOR_VARIANCE,
    DEFAULT_LOSSLESS_TOLERANCE,
    MIN_SEQUENTIAL_POOL_SIZE,
    PairedBettingEProcess,
    PairedBettingGateResult,
    agrapa_paired_gate,
    compute_paired_se,
)
from fast_shared.reapo_harness import (
    EvalItem,
    ItemEvaluation,
    PromptField,
    PromptSignature,
    PromptSnapshot,
    ReAPOHarness,
    RolloutBudget,
    RolloutBudgetExceededError,
    SequentialEvalConfig,
    SequentialPairedEvalResult,
    SplitDataset,
    SplitIsolationError,
    build_deterministic_split,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Vectorized reference mirror (parity-checked against PairedBettingEProcess)
# ---------------------------------------------------------------------------


def _vectorized_agrapa(
    diffs: np.ndarray,
    *,
    tol: float = DEFAULT_LOSSLESS_TOLERANCE,
    alpha: float = DEFAULT_AGRAPA_ALPHA,
    allow_early_pass: bool = True,
    allow_early_kill: bool = True,
    bet_cap: float = DEFAULT_AGRAPA_BET_CAP,
    prior_variance: float = DEFAULT_AGRAPA_PRIOR_VARIANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized mirror of PairedBettingEProcess for 10,000-trial Monte Carlo sweeps."""
    n_trials, n_items = diffs.shape
    x_arr = 0.5 * (np.clip(diffs, -1.0, 1.0) + 1.0)
    m0 = 0.5 * (-tol + 1.0)
    if allow_early_pass and allow_early_kill:
        a_pass = 0.5 * alpha
        a_kill = 0.5 * alpha
    elif allow_early_pass:
        a_pass = alpha
        a_kill = 0.0
    else:
        a_pass = 0.0
        a_kill = alpha

    log_thr_p = -math.log(a_pass) if allow_early_pass else math.inf
    log_thr_k = -math.log(a_kill) if allow_early_kill else math.inf
    cap_p = bet_cap / m0
    cap_k = bet_cap / (1.0 - m0)

    log_e_p = np.zeros(n_trials, dtype=np.float64)
    log_e_k = np.zeros(n_trials, dtype=np.float64)
    sum_x = np.zeros(n_trials, dtype=np.float64)
    sum_sq = np.zeros(n_trials, dtype=np.float64)
    decision = np.zeros(n_trials, dtype=np.int8)
    stop_t = np.full(n_trials, n_items, dtype=np.int64)

    for idx in range(n_items):
        denom_t = float(idx + 1)
        mu_hat = (m0 + sum_x) / denom_t
        v_hat = (prior_variance + sum_sq) / denom_t
        active = decision == 0

        x_t = x_arr[:, idx]
        if allow_early_pass:
            lam_p = np.where(active, np.clip((mu_hat - m0) / v_hat, 0.0, cap_p), 0.0)
            log_e_p += np.log1p(lam_p * (x_t - m0))
        if allow_early_kill:
            lam_k = np.where(active, np.clip((m0 - mu_hat) / v_hat, 0.0, cap_k), 0.0)
            log_e_k += np.log1p(lam_k * (m0 - x_t))

        hit_p = active & (log_e_p >= log_thr_p)
        hit_k = active & (~hit_p) & (log_e_k >= log_thr_k)
        decision[hit_p] = 1
        decision[hit_k] = -1
        stop_t[hit_p | hit_k] = idx + 1

        sum_x += x_t
        dx = x_t - m0
        sum_sq += dx * dx

    return decision, stop_t, log_e_p, log_e_k


def _naive_ttest_continuous_peeking(
    diffs: np.ndarray,
    *,
    tol: float = DEFAULT_LOSSLESS_TOLERANCE,
    min_n: int = 10,
) -> float:
    """Continuous every-item peeking rate for compute_paired_se's 95% normal CI."""
    _, n_items = diffs.shape
    floor = -tol
    csum = np.cumsum(diffs, axis=1)
    csum2 = np.cumsum(diffs * diffs, axis=1)
    ns = np.arange(1, n_items + 1, dtype=np.float64)[None, :]
    means = csum / ns
    var = np.where(ns >= 2, np.maximum(0.0, (csum2 - ns * means * means) / np.maximum(1.0, ns - 1.0)), 0.0)
    se = np.sqrt(var / ns)
    valid = (ns >= min_n) & (se > 1e-12)
    false_pass = np.any(valid & ((means - 1.96 * se) > floor), axis=1)
    false_kill = np.any(valid & ((means + 1.96 * se) < floor), axis=1)
    return float(np.mean(false_pass | false_kill))


# ---------------------------------------------------------------------------
# 1. Core Mathematical Invariants & Scope Validation
# ---------------------------------------------------------------------------


def test_strict_predictability_supermartingale_and_optional_stopping_invariants() -> None:
    proc_a = PairedBettingEProcess(tol=0.003, alpha=0.05, pool_size=128)
    proc_b = PairedBettingEProcess(tol=0.003, alpha=0.05, pool_size=128)

    # At t=1 (zero prior observations), bets must be strictly 0.0 (prior centered at null m0).
    assert proc_a.next_bets() == (0.0, 0.0)
    assert proc_a.n_evaluated == 0
    assert proc_a.verdict == "UNRESOLVED"

    prefix = [0.2, -0.1, 0.4, 0.0, -0.3, 0.5, 0.1]
    for d in prefix:
        lam_a = proc_a.next_bets()
        lam_b = proc_b.next_bets()
        assert lam_a == lam_b
        # Mutual exclusion: when kill_floor <= pass_floor, at most one bet is positive.
        assert not (lam_a[0] > 0.0 and lam_a[1] > 0.0)
        proc_a.update(d)
        proc_b.update(d)

    # Next bets before item t depend strictly on F_{t-1} and are identical before diverging items.
    bets_before_diverge_a = proc_a.next_bets()
    bets_before_diverge_b = proc_b.next_bets()
    assert bets_before_diverge_a == bets_before_diverge_b
    assert bets_before_diverge_a[0] > 0.0 and bets_before_diverge_a[1] == 0.0

    # Verify exact single-step supermartingale expectation under null E[D] = -0.003:
    # For any distribution P on [-1, 1] with E[D] = -0.003 (e.g., two-point {-1, +1}),
    # E[1 + lam_p * (X - m0)] == 1.0 and E[1 + lam_k * (m0 - X)] == 1.0.
    m0 = 0.5 * (-0.003 + 1.0)
    lam_p, lam_k = bets_before_diverge_a
    expected_factor_p = m0 * (1.0 + lam_p * (1.0 - m0)) + (1.0 - m0) * (1.0 + lam_p * (0.0 - m0))
    expected_factor_k = m0 * (1.0 + lam_k * (m0 - 1.0)) + (1.0 - m0) * (1.0 + lam_k * (m0 - 0.0))
    assert expected_factor_p == pytest.approx(1.0, abs=1e-15)
    assert expected_factor_k == pytest.approx(1.0, abs=1e-15)

    # Diverging observations at step t yield different wealths.
    proc_a.update(+0.9)
    proc_b.update(-0.9)
    assert proc_a.log_e_pass > proc_b.log_e_pass

    # Optional-stopping freeze: once stopped, subsequent update() calls are no-ops.
    stopper = PairedBettingEProcess(tol=0.003, alpha=0.05, pool_size=128)
    for _ in range(128):
        if stopper.update(0.8) != "UNRESOLVED":
            break
    assert stopper.verdict == "PASS"
    assert stopper.is_stopped is True
    stopped_n = stopper.n_evaluated
    stopped_log_p = stopper.log_e_pass
    assert stopped_n < 30
    assert stopper.next_bets() == (0.0, 0.0)
    assert stopper.update(-1.0) == "PASS"
    assert stopper.n_evaluated == stopped_n
    assert stopper.log_e_pass == stopped_log_p


def test_validation_guards_small_pool_ban_and_extreme_json_safety() -> None:
    # Dead-End #43 / fs-23pf guard: reject small pools N < 64 (e.g., k=8, 16, 63).
    for small_n in (0, 1, 8, 16, 63):
        with pytest.raises(ValueError, match="at least 64"):
            agrapa_paired_gate(np.zeros(small_n), np.zeros(small_n))
    with pytest.raises(ValueError, match="pool_size >= 64"):
        PairedBettingEProcess(pool_size=16)
    with pytest.raises(ValueError, match="min_pool_size must be >= 64"):
        agrapa_paired_gate(np.zeros(64), np.zeros(64), min_pool_size=32)

    # Parameter validation errors.
    for bad_alpha in (0.0, 1.0, -0.05, 1.05, math.nan):
        with pytest.raises(ValueError):
            PairedBettingEProcess(alpha=bad_alpha)
    for bad_tol in (-0.01, 1.0, 1.5, math.nan):
        with pytest.raises(ValueError):
            PairedBettingEProcess(tol=bad_tol)
    with pytest.raises(ValueError, match="kill_floor"):
        PairedBettingEProcess(pass_floor=-0.05, kill_floor=0.05)
    with pytest.raises(ValueError, match="At least one"):
        PairedBettingEProcess(allow_early_pass=False, allow_early_kill=False)
    with pytest.raises(ValueError, match="exceeds total alpha"):
        PairedBettingEProcess(alpha=0.05, alpha_pass=0.04, alpha_kill=0.04)
    with pytest.raises(ValueError, match="bet_cap"):
        PairedBettingEProcess(bet_cap=1.0)
    with pytest.raises(ValueError, match="prior_variance"):
        PairedBettingEProcess(prior_variance=0.0)

    # Out-of-range delta / scores / non-finite values rejected.
    proc = PairedBettingEProcess()
    for bad_d in (-1.01, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError):
            proc.update(bad_d)
    with pytest.raises(ValueError):
        proc.update_pair(-0.1, 0.5)
    with pytest.raises(ValueError):
        proc.update_pair(0.5, 1.1)
    with pytest.raises(ValueError):
        agrapa_paired_gate(np.full(64, 0.5), np.full(64, 1.2))
    with pytest.raises(ValueError):
        agrapa_paired_gate(np.full(64, 0.5), np.full(65, 0.5))

    # Degenerate zero-variance identical scores: finite, zero SE, no NaN.
    same = np.full(100, 0.72, dtype=np.float64)
    res_zero = agrapa_paired_gate(same, same, tol=0.0)
    assert res_zero.verdict == "UNRESOLVED"
    assert res_zero.stopped_early is False
    assert res_zero.n_evaluated == 100
    assert res_zero.delta_mean == 0.0
    assert res_zero.se_paired == 0.0

    # Extreme overflow-free log-wealth + strict JSON serialization (allow_nan=False).
    res_huge = agrapa_paired_gate(
        np.zeros(1500, dtype=np.float64),
        np.ones(1500, dtype=np.float64),
        tol=0.003,
        min_items=1500,
    )
    assert res_huge.verdict == "PASS"
    assert res_huge.log_e_pass > 709.0
    assert math.isinf(res_huge.e_pass)
    payload = res_huge.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["verdict"] == "PASS"
    assert math.isfinite(decoded["e_pass"]) and decoded["e_pass"] > 0.0

    # One-sided kill-only mode serializes disabled pass threshold as None.
    res_kill_only = agrapa_paired_gate(
        np.full(80, 0.9),
        np.full(80, 0.2),
        allow_early_pass=False,
        allow_early_kill=True,
    )
    assert res_kill_only.verdict == "KILL"
    assert res_kill_only.stopped_early is True
    assert res_kill_only.to_dict()["log_threshold_pass"] is None
    json.dumps(res_kill_only.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# 2. 10,000-Trial Monte Carlo Null Type-I Error Under Continuous Peeking
# ---------------------------------------------------------------------------


def test_10k_monte_carlo_null_type1_error_under_continuous_peeking() -> None:
    rng = np.random.default_rng(20261208)
    n_trials = 10_000
    n_items = 500
    alpha = 0.05
    tol = DEFAULT_LOSSLESS_TOLERANCE
    mu0 = -tol

    # 1. Paired Bernoulli in {-1, 0, +1} (discordant rate 0.30, exact mean = -tol).
    p_pos = 0.15 + mu0 / 2.0
    p_neg = 0.15 - mu0 / 2.0
    p_zero = 1.0 - p_pos - p_neg
    d_bern = rng.choice([-1.0, 0.0, 1.0], size=(n_trials, n_items), p=[p_neg, p_zero, p_pos])

    # 2. Continuous uniform in [-0.5 + mu0, 0.5 + mu0] subset [-1, 1].
    d_cont = np.clip(rng.uniform(-0.5, 0.5, size=(n_trials, n_items)) + mu0, -1.0, 1.0)

    # 3. Heavy-skew adversarial rare-crash null (mostly +0.04, rare -1.0 crash, exact E[D] = -tol).
    hi = 0.04
    p_crash = (hi - mu0) / (hi - (-1.0))
    d_skew = np.where(rng.random((n_trials, n_items)) < p_crash, -1.0, hi)

    for label, diffs in (
        ("bernoulli_paired", d_bern),
        ("continuous_uniform", d_cont),
        ("heavy_skew_rare_crash", d_skew),
    ):
        decision, stop_t, log_p, log_k = _vectorized_agrapa(diffs, tol=tol, alpha=alpha)
        type1_any = float(np.mean(decision != 0))
        type1_pass = float(np.mean(decision == 1))
        type1_kill = float(np.mean(decision == -1))
        naive_type1 = _naive_ttest_continuous_peeking(diffs, tol=tol, min_n=10)

        # Exact parity check on 25 sample trajectories against production PairedBettingEProcess.
        v_map = {"PASS": 1, "KILL": -1, "UNRESOLVED": 0}
        for r in range(25):
            proc = PairedBettingEProcess(tol=tol, alpha=alpha, pool_size=n_items)
            for t_idx in range(n_items):
                if proc.update(float(diffs[r, t_idx])) != "UNRESOLVED":
                    break
            assert v_map[proc.verdict] == int(decision[r]), f"verdict mismatch on {label}[{r}]"
            assert proc.n_evaluated == int(stop_t[r]), f"stop_t mismatch on {label}[{r}]"
            assert proc.log_e_pass == pytest.approx(float(log_p[r]), abs=1e-12)
            assert proc.log_e_kill == pytest.approx(float(log_k[r]), abs=1e-12)

        # Ville's inequality guarantee: Type-I error <= alpha (vs >=25% naive t-test peeking).
        assert type1_any <= alpha, f"{label}: aGRAPA Type-I={type1_any:.4f} > alpha={alpha}"
        assert type1_pass <= alpha, f"{label}: aGRAPA PASS Type-I={type1_pass:.4f} > alpha"
        assert type1_kill <= alpha, f"{label}: aGRAPA KILL Type-I={type1_kill:.4f} > alpha"
        assert naive_type1 >= 0.25, f"{label}: expected naive peeking >=25%, got {naive_type1:.4f}"

        # Stopped supermartingale mean wealth satisfies E[K_tau] <= 1 (within 4*MC_SE).
        for log_e in (log_p, log_k):
            wealth = np.exp(np.minimum(log_e, 700.0))
            se_w = float(np.std(wealth, ddof=1) / math.sqrt(n_trials))
            assert float(np.mean(wealth)) <= 1.0 + 4.0 * se_w

    # Also verify one-sided kill-only mode with full alpha budget holds Type-I <= alpha.
    dec_ko, _, _, _ = _vectorized_agrapa(
        d_skew, tol=tol, alpha=alpha, allow_early_pass=False, allow_early_kill=True
    )
    assert float(np.mean(dec_ko == -1)) <= alpha


def test_finite_population_without_replacement_validity_and_block_shuffle_safety() -> None:
    # Exact finite-population null (mean = -0.003) with heavy skew; verify WoR random permutations hold <= alpha.
    n = 400
    tol = 0.003
    n_crashes = 16
    # Construct exact mean = -0.003: 16 items at -1.0, 384 items at hi => (384*hi - 16) / 400 = -0.003
    hi = (n * (-tol) + n_crashes) / float(n - n_crashes)
    pop = np.concatenate([np.full(n_crashes, -1.0), np.full(n - n_crashes, hi)])
    assert float(pop.mean()) == pytest.approx(-tol, abs=1e-15)

    rng = np.random.default_rng(77)
    n_perms = 2000
    perm_matrix = np.empty((n_perms, n), dtype=np.float64)
    for r in range(n_perms):
        perm_matrix[r] = pop[rng.permutation(n)]
    dec, _, _, _ = _vectorized_agrapa(perm_matrix, tol=tol, alpha=0.05)
    assert float(np.mean(dec != 0)) <= 0.05

    # Adversarial concatenated sub-benchmarks (mimicking NanoBEIR + broken LegalBench-RAG):
    # First 150 items gain +0.05; last 175 items collapse -0.70.
    base = np.concatenate([np.full(150, 0.75), np.full(175, 0.70)])
    cand = np.concatenate([np.full(150, 0.80), np.full(175, 0.00)])
    ids = [f"q-{i:04d}" for i in range(len(base))]

    res_shuf = agrapa_paired_gate(base, cand, tol=0.003, alpha=0.05, item_ids=ids)
    assert res_shuf.verdict == "KILL"
    assert res_shuf.stopped_early is True
    assert res_shuf.sample_savings_ratio >= 8.0

    # Input-order invariance when item_ids are supplied.
    rev = slice(None, None, -1)
    res_rev = agrapa_paired_gate(base[rev], cand[rev], tol=0.003, alpha=0.05, item_ids=list(reversed(ids)))
    assert res_rev == res_shuf


# ---------------------------------------------------------------------------
# 3. Clear Win/Kill Speedups & Historical fast-silicon Shard Replay
# ---------------------------------------------------------------------------


def test_benchmark_regimes_achieve_at_least_2x_savings_with_zero_false_promotions() -> None:
    rng = np.random.default_rng(4242)
    speedups: list[float] = []

    # 1. Continuous paired metric (Field-F1 / nDCG@10, N=500): clear +5pp win & -5pp kill.
    base_c = rng.uniform(0.45, 0.85, size=500)
    cand_c_win = np.clip(base_c + 0.05 + rng.normal(0.0, 0.05, size=500), 0.0, 1.0)
    cand_c_kill = np.clip(base_c - 0.06 + rng.normal(0.0, 0.05, size=500), 0.0, 1.0)
    r_cw = agrapa_paired_gate(base_c, cand_c_win, tol=0.003, alpha=0.05, shuffle_seed=1)
    r_ck = agrapa_paired_gate(base_c, cand_c_kill, tol=0.003, alpha=0.05, shuffle_seed=1)
    assert r_cw.verdict == "PASS" and r_cw.stopped_early
    assert r_ck.verdict == "KILL" and r_ck.stopped_early
    speedups.extend([r_cw.sample_savings_ratio, r_ck.sample_savings_ratio])

    # 2. Binary GSM8K / CLINC (N=1319): clear -8pp regression & +8pp win.
    base_b = (rng.random(1319) < 0.75).astype(np.float64)
    cand_b_kill = base_b.copy()
    flip_down = rng.random(1319) < 0.14
    cand_b_kill[(base_b == 1.0) & flip_down] = 0.0
    r_bk = agrapa_paired_gate(base_b, cand_b_kill, tol=0.003, alpha=0.05, shuffle_seed=2)
    assert r_bk.verdict == "KILL" and r_bk.stopped_early
    speedups.append(r_bk.sample_savings_ratio)

    # 3. MATH-500 bad-arm Stage-0 kill (N=500, -15pp collapse).
    base_m = (rng.random(500) < 0.60).astype(np.float64)
    cand_m_kill = base_m.copy()
    cand_m_kill[(base_m == 1.0) & (rng.random(500) < 0.30)] = 0.0
    r_mk = agrapa_paired_gate(base_m, cand_m_kill, tol=0.003, alpha=0.05, shuffle_seed=3)
    assert r_mk.verdict == "KILL" and r_mk.stopped_early
    speedups.append(r_mk.sample_savings_ratio)

    assert float(np.mean(speedups)) >= 3.0


def test_real_historical_fast_silicon_eval_shards_if_present() -> None:
    """Replay on real on-disk Tier-1 shards (LegalBench-RAG, CLINC, Cat-4) when artifacts exist."""
    nat_p = _REPO_ROOT / "artifacts/benchmarks/coreml-20261120/reference/m5_native_tier1.json"
    stk_p = _REPO_ROOT / "artifacts/benchmarks/coreml-20261120/reference/m5_stock_tier1.json"
    dec_p = _REPO_ROOT / "artifacts/benchmarks/coreml-20261120/reference/m5_stock_decision_retry.json"
    if not (nat_p.is_file() and stk_p.is_file() and dec_p.is_file()):
        pytest.skip("Optional monorepo historical benchmark artifacts not present in this checkout")

    nat = json.loads(nat_p.read_text(encoding="utf-8"))["results"]
    stk = json.loads(stk_p.read_text(encoding="utf-8"))["results"]
    dec = json.loads(dec_p.read_text(encoding="utf-8"))["results"]

    clear_cases = [
        # Cat-1 LegalBench-RAG + NanoBEIR: pplx broken native regression (N=325)
        ("LegalBench_pplx_kill", stk[3]["per_item_effective_scores"], nat[2]["per_item_effective_scores"], "KILL"),
        # Cat-2 CLINC150 slice: native vs broken public (N=550)
        ("CLINC150_win", dec[0]["per_item_effective_scores"][600:1150], nat[3]["per_item_effective_scores"][600:1150], "PASS"),
        ("CLINC150_kill", nat[3]["per_item_effective_scores"][600:1150], dec[0]["per_item_effective_scores"][600:1150], "KILL"),
        # Cat-4 LiquidAI+BFCL: stock vs native-v1 regression & native-v1 vs v2 win (N=300)
        ("Cat4_v1_kill", stk[8]["per_item_effective_scores"], nat[6]["per_item_effective_scores"], "KILL"),
        ("Cat4_v2_vs_v1_win", nat[6]["per_item_effective_scores"], nat[7]["per_item_effective_scores"], "PASS"),
    ]
    savings: list[float] = []
    for name, b_scores, c_scores, expected in clear_cases:
        res = agrapa_paired_gate(b_scores, c_scores, tol=0.003, alpha=0.05, shuffle_seed=100)
        assert isinstance(res, PairedBettingGateResult)
        assert res.verdict == expected, f"{name}: got {res.verdict}, expected {expected}"
        assert res.stopped_early is True
        savings.append(res.sample_savings_ratio)

    assert float(np.mean(savings)) >= 2.0

    # Real borderline / regression shards must NEVER falsely promote.
    # Cat-1 bge-small (d=-0.0037) and Cat-3 IFBench+MMLU+MATH500 (d=-0.0138)
    for b_scores, c_scores in (
        (stk[0]["per_item_effective_scores"], nat[0]["per_item_effective_scores"]),
        (stk[7]["per_item_effective_scores"], nat[5]["per_item_effective_scores"]),
    ):
        for s in range(10):
            res = agrapa_paired_gate(b_scores, c_scores, tol=0.003, alpha=0.05, shuffle_seed=s)
            assert res.verdict != "PASS"


# ---------------------------------------------------------------------------
# 4. ReAPOHarness Opt-In Sequential Early-KILL / Early-PASS Integration
# ---------------------------------------------------------------------------


def _reapo_signature() -> PromptSignature:
    return PromptSignature(
        signature_id="seq_bench_v1",
        description="Sequential paired evaluation signature",
        fields=(
            PromptField(name="header", description="Locked header", editable=False),
            PromptField(name="policy", description="Editable policy", editable=True),
        ),
    )


def _make_large_dataset(n_dev: int = 200, n_test: int = 160) -> SplitDataset:
    dev = [
        EvalItem(
            item_id=f"dev-{i:04d}",
            split="dev",
            payload={"idx": i},
            reference=i,
            stratum="stratum_a" if i < (n_dev // 2) else "stratum_b",
        )
        for i in range(n_dev)
    ]
    test = [
        EvalItem(
            item_id=f"test-{i:04d}",
            split="test",
            payload={"idx": i},
            reference=i,
            stratum="stratum_a" if i < (n_test // 2) else "stratum_b",
        )
        for i in range(n_test)
    ]
    return SplitDataset(dev, test)


def test_reapo_harness_sequential_early_kill_early_pass_and_baseline_reuse() -> None:
    ds = _make_large_dataset(n_dev=240, n_test=160)
    harness = ReAPOHarness(
        _reapo_signature(),
        {"header": "LOCKED", "policy": "baseline"},
        ds,
        budget=RolloutBudget(max_rollouts=5000, max_eval_rounds=40),
    )
    v_win = harness.apply_prompt({"policy": "improved"}, rationale="clear gain")
    v_bad = harness.apply_prompt({"policy": "broken"}, rationale="catastrophic regression")
    v_tie = harness.apply_prompt({"policy": "neutral"}, rationale="near-zero change")

    calls = {"n": 0}

    def _eval_fn(snap: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        calls["n"] += 1
        idx = int(item.payload["idx"])
        pol = snap.values["policy"]
        base = 0.65 if (idx % 3 != 0) else 0.40
        jitter = ((idx * 17 + seed * 13) % 7 - 3) * 0.01
        if pol == "baseline":
            sc = base + jitter
        elif pol == "improved":
            sc = base + 0.22 + jitter
        elif pol == "broken":
            sc = base - 0.30 + jitter
        else:
            sc = base + jitter
        return ItemEvaluation(
            item_id=item.item_id,
            split=item.split,
            score=max(0.0, min(1.0, sc)),
            valid=True,
            seed=seed,
        )

    # 1. Early-KILL on broken candidate (paired interleaved, saves > 5x rollouts).
    calls["n"] = 0
    res_kill = harness.evaluate_paired_sequential(
        0, v_bad.version, _eval_fn, split="dev", seed=0, config=SequentialEvalConfig(alpha=0.05, tol=0.003)
    )
    assert isinstance(res_kill, SequentialPairedEvalResult)
    assert res_kill.verdict == "KILL"
    assert res_kill.stopped_early is True
    assert res_kill.sample_savings_ratio >= 5.0
    assert calls["n"] == res_kill.rollouts_consumed == 2 * res_kill.n_evaluated
    assert res_kill.rollouts_saved == 2 * (240 - res_kill.n_evaluated)
    assert res_kill.baseline_run_ids == ()
    assert res_kill.candidate_run_ids == ()
    assert len(res_kill.evaluated_item_ids) == res_kill.n_evaluated
    json.dumps(res_kill.to_dict(), allow_nan=False)

    # 2. Reuse a recorded baseline run -> evaluates ONLY candidate arm!
    base_dev_run = harness.evaluate_split("dev", _eval_fn, seed=0, snapshot_version=0)
    calls["n"] = 0
    res_pass = harness.evaluate_paired_sequential(
        0,
        v_win.version,
        _eval_fn,
        split="dev",
        seed=0,
        baseline_run_id=base_dev_run.run_id,
        config=SequentialEvalConfig(alpha=0.05, tol=0.003),
    )
    assert res_pass.verdict == "PASS"
    assert res_pass.stopped_early is True
    assert res_pass.reused_baseline is True
    assert res_pass.baseline_run_ids == (base_dev_run.run_id,)
    assert calls["n"] == res_pass.rollouts_consumed == res_pass.n_evaluated
    assert res_pass.sample_savings_ratio >= 4.0

    # 3. UNRESOLVED neutral candidate runs all N items & records full canonical runs for downstream CI!
    res_tie = harness.evaluate_paired_sequential(
        0,
        v_tie.version,
        _eval_fn,
        split="dev",
        seeds=(1, 2, 3),
        config=SequentialEvalConfig(alpha=0.05, tol=0.0),
    )
    assert res_tie.verdict == "UNRESOLVED"
    assert res_tie.stopped_early is False
    assert res_tie.n_evaluated == 240
    assert res_tie.sample_savings_ratio == pytest.approx(1.0)
    assert len(res_tie.baseline_run_ids) == 3
    assert len(res_tie.candidate_run_ids) == 3

    # Downstream compute_paired_ci_from_runs works directly on the recorded UNRESOLVED runs.
    ci = harness.compute_paired_ci_from_runs(
        res_tie.baseline_run_ids, res_tie.candidate_run_ids, n_bootstrap=200
    )
    assert ci.delta_mean == pytest.approx(0.0, abs=1e-12)
    assert ci.strictly_positive is False


def test_reapo_harness_sequential_split_isolation_stratum_safety_and_budget_guards() -> None:
    # Build stratum-grouped split via build_deterministic_split (stratum A precedes stratum B in raw order).
    rows = [
        {"item_id": f"it-{i:04d}", "stratum": "a_easy" if i < 200 else "b_hard", "reference": i}
        for i in range(400)
    ]
    ds = build_deterministic_split(rows, dataset_key="strat-seq-test", dev_fraction=0.5)
    harness = ReAPOHarness(_reapo_signature(), {"header": "LOCKED", "policy": "base"}, ds)
    v_trap = harness.apply_prompt({"policy": "stratum_trap"}, rationale="gains on A, collapses on B")

    def _stratum_trap_eval(snap: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        if snap.values["policy"] == "base":
            sc = 0.75
        else:
            sc = 0.80 if item.stratum == "a_easy" else 0.05
        return ItemEvaluation(item_id=item.item_id, split=item.split, score=sc, valid=True, seed=seed)

    # Because evaluate_paired_sequential streams in deterministic SHA-256 permuted order,
    # it detects the net -0.325 regression cleanly as KILL instead of being fooled by stratum a_easy.
    res = harness.evaluate_paired_sequential(0, v_trap.version, _stratum_trap_eval, split="dev", seed=0)
    assert res.verdict == "KILL"
    assert res.stopped_early is True
    assert res.sample_savings_ratio >= 5.0

    # Held-out test isolation (Appendix H): blocked without allow_test_eval=True, sealed when enabled.
    with pytest.raises(SplitIsolationError, match="allow_test_eval"):
        harness.evaluate_paired_sequential(0, v_trap.version, _stratum_trap_eval, split="test", seed=0)

    test_res = harness.evaluate_paired_sequential(
        0, v_trap.version, _stratum_trap_eval, split="test", seed=0, allow_test_eval=True
    )
    assert test_res.verdict == "KILL"
    assert test_res.traces_sealed is True
    assert test_res.evaluated_item_ids == ()

    # Small split (< 64 items) rejected by sequential runner, while default full-N evaluate_split still works.
    small_ds = _make_large_dataset(n_dev=32, n_test=32)
    h_small = ReAPOHarness(_reapo_signature(), {"header": "LOCKED", "policy": "base"}, small_ds)
    h_small.apply_prompt({"policy": "stratum_trap"})
    with pytest.raises(ValueError, match="at least 64"):
        h_small.evaluate_paired_sequential(0, 1, _stratum_trap_eval, split="dev", seed=0)
    full_sum = h_small.evaluate_split("dev", _stratum_trap_eval, seed=0)
    assert full_sum.n_items == 32

    # Tight budget: early-kill succeeds within tight budget; exhausted budget raises cleanly without overshoot.
    h_tight = ReAPOHarness(
        _reapo_signature(),
        {"header": "LOCKED", "policy": "base"},
        ds,
        budget=RolloutBudget(max_rollouts=80, max_eval_rounds=10),
    )
    h_tight.apply_prompt({"policy": "stratum_trap"})
    tight_res = h_tight.evaluate_paired_sequential(0, 1, _stratum_trap_eval, split="dev", seed=0)
    assert tight_res.verdict == "KILL"
    assert h_tight.budget.rollouts_used <= 80

    # Exhausted budget on a neutral stream raises RolloutBudgetExceededError and never exceeds max_rollouts.
    h_exhaust = ReAPOHarness(
        _reapo_signature(),
        {"header": "LOCKED", "policy": "base"},
        ds,
        budget=RolloutBudget(max_rollouts=40, max_eval_rounds=10),
    )
    h_exhaust.apply_prompt({"policy": "neutral"})

    def _tie_eval(snap: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        return ItemEvaluation(item_id=item.item_id, split=item.split, score=0.5, valid=True, seed=seed)

    with pytest.raises(RolloutBudgetExceededError):
        h_exhaust.evaluate_paired_sequential(
            0, 1, _tie_eval, split="dev", seed=0, config=SequentialEvalConfig(tol=0.0)
        )
    assert h_exhaust.budget.rollouts_used == 40

    # Config serialization roundtrip.
    cfg = SequentialEvalConfig(alpha=0.01, tol=0.005, allow_early_pass=False, min_items=8, bet_cap=0.7)
    assert SequentialEvalConfig.from_dict(cfg.to_dict()) == cfg


def test_default_full_n_mode_unchanged_and_zero_mlx_eager_import() -> None:
    src_dir = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    probe = (
        "import json, sys; "
        "import fast_shared.outcome_eval.metrics as m; "
        "import fast_shared.reapo_harness as h; "
        "forbidden = [mod for mod in sys.modules if mod in ('mlx', 'torch', 'dspy', 'gepa') "
        "or mod.startswith(('mlx.', 'torch.', 'dspy.', 'gepa.'))]; "
        "print(json.dumps({"
        "'has_proc': hasattr(m, 'PairedBettingEProcess'), "
        "'has_gate': hasattr(m, 'agrapa_paired_gate'), "
        "'has_seq': hasattr(h.ReAPOHarness, 'evaluate_paired_sequential'), "
        "'forbidden': forbidden}))"
    )
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=True)
    info: dict[str, Any] = json.loads(res.stdout)
    assert info["has_proc"] is True
    assert info["has_gate"] is True
    assert info["has_seq"] is True
    assert info["forbidden"] == [], f"Unexpected eager imports: {info['forbidden']}"
