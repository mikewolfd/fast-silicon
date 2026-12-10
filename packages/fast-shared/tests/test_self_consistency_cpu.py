"""Pure-CPU unit tests for `fast_shared.self_consistency` (`fs-23pf`).

Verifies exact unbeatable-majority stopping (0% winner-flip parity across tiebreaks,
`incomplete_weight`, and `None` answers), progressive windowed ESC, Row-21 anti-hopeless
diffuse-tail early give-up, anytime-valid CITE half-Beta betting E-processes + Dead-End #43
small-k vacuity guard, and full backward compatibility — with zero MLX import.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import subprocess
import sys
from typing import Any

import pytest

from fast_shared.self_consistency import (
    _half_beta_e_value,
    canonical_json_key,
    cite_betting_e_value,
    cite_min_unanimous_samples,
    evaluate_stopping_decision,
    extract_choice_letter,
    generate_self_consistent,
    is_cite_vacuous_for_k,
    is_diffuse_tail_hopeless,
    is_esc_converged,
    is_unbeatable_majority,
    select_majority_answer,
    select_majority_json,
)


@dataclass(slots=True)
class _Item:
    text: str
    finish_reason: str = "stop"
    completion_tokens: int = 32


@dataclass(slots=True)
class _Batch:
    items: list[_Item]
    stats: dict[str, Any]


class _ReplayEngine:
    """Deterministic stub engine yielding pre-defined per-prompt trajectories."""

    def __init__(self, trajectories: dict[int, list[_Item]], *, accept_rolling: bool = True) -> None:
        self._traj = trajectories
        self._cursor: dict[int, int] = {pid: 0 for pid in trajectories}
        self.calls: list[dict[str, Any]] = []
        self._accept_rolling = accept_rolling

    def generate_batch(
        self,
        prompts: list[int],
        *,
        rolling: bool | str = "auto",
        **kwargs: Any,
    ) -> _Batch:
        self.calls.append({"prompts": list(prompts), "n": len(prompts), "rolling": rolling, **kwargs})
        out: list[_Item] = []
        for pid in prompts:
            idx = self._cursor[pid]
            out.append(self._traj[pid][idx])
            self._cursor[pid] = idx + 1
        return _Batch(items=out, stats={"completion_tokens": sum(x.completion_tokens for x in out)})


def _ext_raw(text: str) -> str | None:
    return text if text != "" else None


def _eq_raw(a: Any, b: Any) -> bool:
    return a == b


def test_self_consistency_zero_eager_mlx_import_cpu() -> None:
    """Importing `fast_shared.self_consistency` must never import MLX."""
    code = (
        "import sys; import fast_shared.self_consistency as sc; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert sc.cite_min_unanimous_samples(0.05) == 8"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_unbeatable_majority_tiebreak_and_edge_counterexamples_cpu() -> None:
    # 1. Exact tiebreak win at k=4, m=2: pos_L=0 ('A', w=2, v=2, c=2) beats unseen challenger (w=2, v=2, c=2, pos=1).
    assert is_unbeatable_majority(
        [_Item("A"), _Item("A")],
        total_k=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # 2. Exact tiebreak win at k=8, m=4 (4/4 unanimous valid -> 50% savings, 0% error).
    assert is_unbeatable_majority(
        [_Item("A")] * 4,
        total_k=8,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # 3. Runner-up appeared EARLIER (`pos_C=0 < pos_L=1`): tie would go to 'B'! MUST NOT stop at m=4, k=6!
    #    B has (1.0, 1, 1, pos=0), A has (3.0, 3, 3, pos=1), rem_k=2 -> B can reach (3.0, 3, 3, pos=0) and WIN!
    assert not is_unbeatable_majority(
        [_Item("B"), _Item("A"), _Item("A"), _Item("A")],
        total_k=6,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    #    Contrast: if A appeared first (pos=0) and B second (pos=1), A (3,3,3,pos=0) beats B (3,3,3,pos=1)!
    assert is_unbeatable_majority(
        [_Item("A"), _Item("B"), _Item("A"), _Item("A")],
        total_k=6,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )

    # 4. valid_count tiebreak counterexample: L has 1 valid + 4 incomplete (w=2.0, v=1, c=5) at m=5, k=7, rem_k=2.
    #    Unseen 'B' getting 2 valid reaches (w=2.0, v=2, c=2) and BEATS L on valid_count! MUST NOT stop!
    s_inc = [_Item("A", "stop")] + [_Item("A", "length")] * 4
    assert not is_unbeatable_majority(
        s_inc,
        total_k=7,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
        incomplete_weight=0.25,
    )

    # 5. incomplete_weight=0.0 count tiebreak counterexample: A has (2,2,2), B has (1,1,1), rem_k=2.
    #    B can get 1 valid + 1 incomplete -> (2.0, 2, 3) > (2.0, 2, 2)! MUST NOT stop!
    assert not is_unbeatable_majority(
        [_Item("A"), _Item("A"), _Item("B")],
        total_k=5,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
        incomplete_weight=0.0,
    )

    # 6. Non-dyadic incomplete_weight=0.3 knife-edge tie safety: 10 incomplete = 2.9999999999999996 < 3.0!
    assert not is_unbeatable_majority(
        [_Item("A", "length")] * 10,
        total_k=13,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
        incomplete_weight=0.3,
    )

    # 7. Pathological incomplete_weight=1.5 (> 1.0): 2 valid A (w=2.0) at k=4, rem_k=2 can be beaten by 2 inc B (w=3.0)!
    assert not is_unbeatable_majority(
        [_Item("A"), _Item("A")],
        total_k=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
        incomplete_weight=1.5,
    )

    # 8. All None answers: can NEVER be unbeatable while rem_k > 0.
    assert not is_unbeatable_majority(
        [_Item("", "length")] * 4,
        total_k=8,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )


def test_unbeatable_majority_1000_trial_exact_parity_fuzz_cpu() -> None:
    """1,000 randomized adversarial trials must produce 0/1,000 winner flips vs full-k voting."""
    rng = random.Random(1337)
    for t in range(1000):
        k = rng.choice((3, 4, 5, 6, 8, 12, 16))
        inc_w = rng.choice((0.0, 0.25, 0.3, 0.5, 1.0, 1.5))
        step_k = rng.choice((2, 3, 4))
        init_k = rng.choice((None, 1, 2))
        samples = [
            _Item(
                text=rng.choice(("A", "B", "C", "")),
                finish_reason="length" if rng.random() < 0.35 else "stop",
            )
            for _ in range(k)
        ]
        full_sel = select_majority_answer(
            samples,
            extract_fn=_ext_raw,
            equiv_fn=_eq_raw,
            incomplete_weight=inc_w,
        )
        eng = _ReplayEngine({0: samples})
        res = generate_self_consistent(
            eng,
            [0],
            k=k,
            stopping="unbeatable",
            initial_k=init_k,
            step_k=step_k,
            extract_fn=_ext_raw,
            equiv_fn=_eq_raw,
            incomplete_weight=inc_w,
        )
        early = res.selections[0]
        assert early.answer == full_sel.answer, f"trial={t} k={k} inc_w={inc_w} early={early} full={full_sel}"
        if early.clusters and early.clusters[0]["valid_count"] > 0:
            assert early.selected_index == full_sel.selected_index


def test_progressive_windowed_esc_semantics_cpu() -> None:
    # Trailing 3 valid unanimous matching leader -> converges.
    assert is_esc_converged(
        [_Item("B"), _Item("A"), _Item("A"), _Item("A")],
        window=3,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # Truncated sample inside trailing window breaks convergence.
    assert not is_esc_converged(
        [_Item("A"), _Item("A"), _Item("A", "length")],
        window=3,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # Trailing streak for NON-leader ('B' x 3 while 'A' leads 4-3) must NOT converge!
    assert not is_esc_converged(
        [_Item("A")] * 4 + [_Item("B")] * 3,
        window=3,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )

    # End-to-end progressive wave test at k=16 with ESC window=3:
    # Prompt 0: unanimous A -> stops after wave 1 (3 samples, 81.25% saved!).
    # Prompt 1: A, B, A, A, A -> stops after wave 2 (5 samples, trailing 3 are A!).
    trajs = {
        0: [_Item("A")] * 16,
        1: [_Item("A"), _Item("B"), _Item("A"), _Item("A"), _Item("A")] + [_Item("B")] * 11,
    }
    eng = _ReplayEngine(trajs)
    res = generate_self_consistent(
        eng,
        [0, 1],
        k=16,
        stopping="esc",
        esc_window=3,
        step_k=2,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert res.answers == ["A", "A"]
    assert res.selections[0].n_samples == 3
    assert res.selections[0].stop_reason == "esc_window"
    assert res.selections[0].escalated is False
    assert res.selections[1].n_samples == 5
    assert res.selections[1].stop_reason == "esc_window"
    assert res.selections[1].escalated is True
    assert res.stats["total_samples"] == 8
    assert res.stats["sample_savings_ratio"] == pytest.approx(24.0 / 32.0)
    assert len(eng.calls) == 2
    assert eng.calls[0]["seed"] != eng.calls[1]["seed"]


def test_diffuse_tail_anti_hopeless_capping_cpu() -> None:
    # 4 distinct answers -> hopeless.
    assert is_diffuse_tail_hopeless(
        [_Item("A"), _Item("B"), _Item("C"), _Item("D")],
        max_unique_ratio=0.90,
        min_samples=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # 4 truncated None rollouts -> hopeless when count_none_as_unique=True.
    assert is_diffuse_tail_hopeless(
        [_Item("", "length")] * 4,
        max_unique_ratio=0.90,
        min_samples=4,
        count_none_as_unique=True,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # Emerging consensus (2 A, 1 B, 1 C) -> ratio=0.75 < 0.90, max_cnt=2 -> NEVER aborted!
    assert not is_diffuse_tail_hopeless(
        [_Item("A"), _Item("A"), _Item("B"), _Item("C")],
        max_unique_ratio=0.90,
        min_samples=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    # Below min_samples -> NEVER aborted.
    assert not is_diffuse_tail_hopeless(
        [_Item("A"), _Item("B"), _Item("C")],
        max_unique_ratio=0.90,
        min_samples=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )

    # End-to-end k=16 batch: hopeless prompt stops at 4 (75% saved), consensus prompt continues & finishes at 8.
    trajs = {
        0: [_Item(f"U{j}") for j in range(16)],
        1: [_Item("A"), _Item("A"), _Item("B"), _Item("A")] + [_Item("A")] * 12,
    }
    eng = _ReplayEngine(trajs)
    res = generate_self_consistent(
        eng,
        [0, 1],
        k=16,
        stopping="unbeatable",
        step_k=2,
        max_unique_ratio=0.90,
        min_diffuse_k=4,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert res.selections[0].stop_reason == "diffuse_tail"
    assert res.selections[0].n_samples == 4
    assert res.selections[1].stop_reason == "unbeatable_majority"
    assert res.selections[1].answer == "A"
    assert res.selections[1].n_samples == 10


def test_cite_half_beta_martingale_and_dead_end_43_floor_cpu() -> None:
    # 1. Exact martingale identity: E_{p=1/2}[E_half(S, n-S)] == 1.0 for every n=1..8!
    for n in range(1, 9):
        expected = sum(math.comb(n, s) * (0.5**n) * _half_beta_e_value(s, n - s) for s in range(n + 1))
        assert expected == pytest.approx(1.0, abs=1e-12), f"Martingale violated at n={n}: {expected}"

    # 2. Exact Dead-End #43 floor numbers:
    #    At alpha=0.05 (thr=20), 7 unanimous samples reach E=18.14 < 20; 8 unanimous reach E=31.875 >= 20.
    assert _half_beta_e_value(6, 0) == pytest.approx(127.0 / 7.0, rel=1e-12)
    assert _half_beta_e_value(6, 0) < 20.0
    assert _half_beta_e_value(7, 0) == pytest.approx(255.0 / 8.0, rel=1e-12)
    assert _half_beta_e_value(7, 0) >= 20.0
    assert cite_min_unanimous_samples(0.05) == 8
    assert cite_min_unanimous_samples(0.10) == 6
    assert cite_min_unanimous_samples(0.01) == 10
    assert is_cite_vacuous_for_k(8, 0.05) is True
    assert is_cite_vacuous_for_k(16, 0.05) is True
    assert is_cite_vacuous_for_k(32, 0.05) is False

    # 3. None/truncated samples conservatively count as failures (Z_t=0) and NEVER inflate wealth.
    e_clean, leader_c = cite_betting_e_value([_Item("A")] * 4, extract_fn=_ext_raw, equiv_fn=_eq_raw)
    e_with_none, _ = cite_betting_e_value(
        [_Item("A"), _Item("A"), _Item("", "length"), _Item("A"), _Item("A")],
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert leader_c == "A"
    assert e_with_none < e_clean

    # 4. At k=8 with stop_alpha=0.05 (vacuous!), falls back cleanly to exact unbeatable majority (no silent no-op!).
    eng8 = _ReplayEngine({0: [_Item("A")] * 8})
    res8 = generate_self_consistent(
        eng8,
        [0],
        k=8,
        stopping="cite",
        stop_alpha=0.05,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert res8.stats["cite_vacuous_for_k"] is True
    assert res8.selections[0].stop_reason == "unbeatable_majority"
    assert res8.selections[0].n_samples == 4

    # 5. At k=32 with stop_alpha=0.05 (non-vacuous!), CITE fires at m=8 (75% savings vs 50% for exact unbeatable!).
    eng32 = _ReplayEngine({0: [_Item("A")] * 32})
    res32 = generate_self_consistent(
        eng32,
        [0],
        k=32,
        stopping="cite",
        stop_alpha=0.05,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert res32.stats["cite_vacuous_for_k"] is False
    assert res32.selections[0].stop_reason == "cite_e_process"
    assert res32.selections[0].n_samples == 8


def test_backward_compatibility_and_validation_cpu() -> None:
    # Default adaptive=False stays fixed single-wave.
    eng = _ReplayEngine({0: [_Item("A")] * 4, 1: [_Item("B")] * 4})
    res_fix = generate_self_consistent(eng, [0, 1], k=4, extract_fn=_ext_raw, equiv_fn=_eq_raw)
    assert len(eng.calls) == 1
    assert eng.calls[0]["n"] == 8
    assert eng.calls[0]["rolling"] is True
    assert res_fix.stats["stopping"] == "fixed"
    assert res_fix.selections[0].stop_reason == "fixed"

    # Explicit rolling=False override respected across progressive waves.
    eng2 = _ReplayEngine({0: [_Item("A"), _Item("B"), _Item("A"), _Item("A")]})
    _ = generate_self_consistent(
        eng2,
        [0],
        k=4,
        adaptive=True,
        initial_k=2,
        rolling=False,
        extract_fn=_ext_raw,
        equiv_fn=_eq_raw,
    )
    assert all(c["rolling"] is False for c in eng2.calls)

    # Empty prompts return complete stats schema with zero calls.
    eng_empty = _ReplayEngine({})
    res_e = generate_self_consistent(eng_empty, [], k=8, stopping="esc")
    assert len(eng_empty.calls) == 0
    assert res_e.stats["prompts"] == 0
    assert res_e.stats["waves"] == 0
    assert res_e.stats["stopping"] == "esc"

    # Auto-scaled esc_window (3 for k<=8, 4 for k>8) and min_diffuse_k (4 for k<=8, 6 for k>8).
    eng_auto_esc = _ReplayEngine({0: [_Item("A")] * 16})
    res_auto_esc = generate_self_consistent(
        eng_auto_esc, [0], k=16, stopping="esc", extract_fn=_ext_raw, equiv_fn=_eq_raw
    )
    assert res_auto_esc.selections[0].n_samples == 4
    assert res_auto_esc.selections[0].stop_reason == "esc_window"

    eng_auto_diff = _ReplayEngine({0: [_Item(f"U{j}") for j in range(16)]})
    res_auto_diff = generate_self_consistent(
        eng_auto_diff, [0], k=16, stopping="unbeatable", max_unique_ratio=0.90, extract_fn=_ext_raw, equiv_fn=_eq_raw
    )
    assert res_auto_diff.selections[0].n_samples == 6
    assert res_auto_diff.selections[0].stop_reason == "diffuse_tail"

    # Helper functions still work cleanly.
    assert extract_choice_letter("Final answer: C") == "C"
    assert canonical_json_key('{"b": 2, "a": 1}') == '{"a": 1, "b": 2}'
    sel_j = select_majority_json([_Item('{"a": 1}'), _Item('{"a": 1}'), _Item('{"a": 2}')])
    assert sel_j.answer == '{"a": 1}'

    # Input validation errors.
    with pytest.raises(ValueError):
        evaluate_stopping_decision([_Item("A")], 8, stopping="bogus")
    with pytest.raises(ValueError):
        cite_min_unanimous_samples(1.0)
    with pytest.raises(ValueError):
        is_diffuse_tail_hopeless([_Item("A")] * 4, max_unique_ratio=0.0, extract_fn=_ext_raw, equiv_fn=_eq_raw)
