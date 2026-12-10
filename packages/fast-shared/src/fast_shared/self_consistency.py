"""Engine-agnostic batched test-time self-consistency (majority voting and progressive stopping).

Supports four stopping regimes with zero eager MLX import:
  - ``"fixed"``: monolithic single-wave sampling of ``k`` rollouts per prompt (default when ``adaptive=False``).
  - ``"unbeatable"`` (alias ``"exact"``): progressive batched waves (``step_k >= 2``) that stop each
    prompt the instant its leader is algebraically unbeatable under ``select_majority_answer``
    (including ``incomplete_weight``, ``None`` answers, and exact deterministic tie-breaking —
    ``0.000%`` winner-flip error vs full-``k`` voting).
  - ``"esc"``: progressive windowed Early-Stopping Self-Consistency (arXiv:2401.10480), stopping
    when exact unbeatable majority holds OR the trailing ``esc_window`` samples unanimously agree
    with the current valid majority leader.
  - ``"cite"``: opt-in anytime-valid half-Beta[1/2, 1] predictable-switching betting E-process
    (arXiv:2605.05873) with zero answer-set cardinality assumption. Respects the Dead-End #43
    finite-sample floor (for ``alpha=0.05``, minimum unanimous firing is ``t=8``, which is
    vacuous/dominated by exact unbeatable majority for ``k <= 16``) and always evaluates exact
    unbeatable majority first so small-``k`` runs never silently no-op.

All progressive modes also support opt-in anti-hopeless diffuse-tail early give-up
(``max_unique_ratio``, ``min_diffuse_k``; arXiv:2611.06372) to cap hopeless zero-repeat or
all-truncated prompts from burning max rollouts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
import json
import math
import time
from typing import Any

VALID_STOPPING_MODES: frozenset[str] = frozenset({"fixed", "unbeatable", "exact", "esc", "cite"})


@dataclass(slots=True)
class SelfConsistencySelection:
    """Winning candidate and cluster telemetry for a single prompt."""

    answer: Any | None
    selected_index: int
    selected_item: Any
    clusters: list[dict[str, Any]]
    n_samples: int
    n_valid: int
    consensus_ratio: float
    escalated: bool
    stop_reason: str = "fixed"


@dataclass(slots=True)
class SelfConsistencyBatchResult:
    """Batch output from `generate_self_consistent` with per-prompt winners and stats."""

    selections: list[SelfConsistencySelection]
    answers: list[Any | None]
    items: list[Any]
    stats: dict[str, Any]


def _default_is_valid(item: Any) -> bool:
    fr = getattr(item, "finish_reason", "stop")
    return str(fr or "stop") != "length"


def _default_equiv(a: Any, b: Any) -> bool:
    if a == b:
        return True
    try:
        from fast_shared.outcome_eval.chat_reasoning import math_answers_equivalent

        return bool(math_answers_equivalent(str(a), str(b)))
    except Exception:
        return str(a).strip() == str(b).strip()


def _resolve_helpers(
    extract_fn: Callable[[str], Any | None] | None,
    equiv_fn: Callable[[Any, Any], bool] | None,
    valid_fn: Callable[[Any], bool] | None,
) -> tuple[Callable[[str], Any | None], Callable[[Any, Any], bool], Callable[[Any], bool]]:
    if extract_fn is None:
        from fast_shared.outcome_eval.chat_reasoning import extract_boxed_answer

        ext_fn: Callable[[str], Any | None] = extract_boxed_answer
    else:
        ext_fn = extract_fn
    eq_fn = equiv_fn or _default_equiv
    val_fn = valid_fn or _default_is_valid
    return ext_fn, eq_fn, val_fn


def extract_choice_letter(text: str) -> str | None:
    """Extract normalized A-D multiple-choice option letter from model output."""
    try:
        from fast_shared.outcome_eval.chat_reasoning import extract_mmlu_choice

        return extract_mmlu_choice(text)
    except Exception:
        return None


def canonical_json_key(text: str) -> str | None:
    """Parse JSON text and return canonical sorted-key string representation, or None if invalid."""
    try:
        obj = json.loads(text)
        return json.dumps(obj, sort_keys=True, ensure_ascii=False)
    except Exception:
        return None


def _cluster_samples(
    samples: Sequence[Any],
    *,
    ext_fn: Callable[[str], Any | None],
    eq_fn: Callable[[Any, Any], bool],
    val_fn: Callable[[Any], bool],
    incomplete_weight: float,
) -> tuple[list[dict[str, Any]], int, float, int, list[tuple[bool, Any | None, int | None]]]:
    """Cluster samples identically to `select_majority_answer` and retain per-sample annotations.

    Returns ``(clusters, n_valid_ans, total_weight, n_none, sample_records)`` where each entry
    in ``sample_records`` is ``(is_valid, extracted_answer, cluster_pos_or_None)``.
    """
    inc_w = max(0.0, float(incomplete_weight))
    clusters: list[dict[str, Any]] = []
    n_valid_ans = 0
    total_weight = 0.0
    n_none = 0
    records: list[tuple[bool, Any | None, int | None]] = []

    for idx, samp in enumerate(samples):
        text = str(getattr(samp, "text", samp) or "")
        is_valid = bool(val_fn(samp))
        ans = ext_fn(text)
        if ans is None:
            n_none += 1
            records.append((is_valid, None, None))
            continue
        w = 1.0 if is_valid else inc_w
        if is_valid:
            n_valid_ans += 1
        total_weight += w
        matched_pos: int | None = None
        for cpos, cl in enumerate(clusters):
            if eq_fn(ans, cl["rep"]):
                matched_pos = cpos
                break
        if matched_pos is None:
            matched_pos = len(clusters)
            clusters.append(
                {
                    "rep": ans,
                    "count": 1,
                    "weight": w,
                    "valid_count": 1 if is_valid else 0,
                    "first_valid_idx": idx if is_valid else None,
                    "first_idx": idx,
                }
            )
        else:
            cl = clusters[matched_pos]
            cl["count"] += 1
            cl["weight"] += w
            if is_valid:
                cl["valid_count"] += 1
                if cl["first_valid_idx"] is None:
                    cl["first_valid_idx"] = idx
        records.append((is_valid, ans, matched_pos))

    return clusters, n_valid_ans, total_weight, n_none, records


def _leader_pos_and_cluster(clusters: Sequence[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """Return ``(pos, cluster)`` matching Python's `max(clusters, key=...)` first-tie semantics."""
    best_pos = 0
    best = clusters[0]
    best_key = (float(best["weight"]), int(best["valid_count"]), int(best["count"]))
    for pos in range(1, len(clusters)):
        cl = clusters[pos]
        k = (float(cl["weight"]), int(cl["valid_count"]), int(cl["count"]))
        if k > best_key:
            best_pos = pos
            best = cl
            best_key = k
    return best_pos, best


def _is_exact_binary_weight(inc_w: float) -> bool:
    """Return True when `inc_w` is an exact dyadic fraction (zero FP drift in repeated sums)."""
    if not math.isfinite(inc_w) or inc_w < 0.0:
        return False
    scaled = inc_w * 1024.0
    return scaled.is_integer()


def _is_unbeatable_from_clusters(
    clusters: Sequence[dict[str, Any]],
    rem_k: int,
    *,
    incomplete_weight: float,
) -> bool:
    """Prove whether the current majority leader can NEVER be overtaken by ``rem_k`` future samples.

    Exact algebraic guarantee against `select_majority_answer`:
      - Handles arbitrary `incomplete_weight >= 0.0` (including `0.25`, `0.0`, `> 1.0`).
      - Handles `None` extracted answers and truncated samples.
      - Accounts for `select_majority_answer`'s full 3-tuple key `(weight, valid_count, count)`
        AND Python `max()`'s first-occurrence tie-breaking (`pos_L < pos_C`).
      - Guards non-dyadic float weights (`0.1`, `0.3`, ...) against 1-ULP rounding inversions on
        knife-edge ties.
    """
    r = int(rem_k)
    if r <= 0:
        return True
    if not clusters:
        return False

    inc_w = max(0.0, float(incomplete_weight))
    max_w = max(1.0, inc_w)
    dyadic_w = _is_exact_binary_weight(inc_w)

    best_pos, best = _leader_pos_and_cluster(clusters)
    w_l = float(best["weight"])
    v_l = int(best["valid_count"])
    c_l = int(best["count"])
    fp_tol = 1e-12 * max(1.0, float(len(clusters) + r) * max_w)

    def _challenger_can_overtake(w_c: float, v_c: int, c_c: int, pos_c: int) -> bool:
        w_ub = float(w_c) + float(r) * max_w
        if w_l > w_ub + fp_tol:
            return False
        if w_ub > w_l + fp_tol:
            return True

        # Knife-edge weight tie band (`|w_l - w_ub| <= fp_tol`).
        # Only certify tie-break victory when float weights are mathematically exact
        # (either dyadic `incomplete_weight` like 0.0/0.25/0.5/1.0, or both sides have
        # zero incomplete samples with `inc_w <= 1.0` so weights are exact integers).
        both_pure_valid = (v_l == c_l) and (v_c == c_c) and (inc_w <= 1.0)
        if not (dyadic_w or both_pure_valid):
            return True
        if w_l < w_ub:
            return True

        v_ub = int(v_c) + r
        c_ub = int(c_c) + r
        # Because every future sample adds <= (max_w, 1, 1), `(w_ub, v_ub, c_ub)`
        # componentwise dominates every possible mix of valid/incomplete/None samples.
        return not ((v_l, c_l, -best_pos) > (v_ub, c_ub, -pos_c))

    # 1. Check every existing runner-up cluster.
    for pos_c, cl in enumerate(clusters):
        if pos_c == best_pos:
            continue
        if _challenger_can_overtake(float(cl["weight"]), int(cl["valid_count"]), int(cl["count"]), pos_c):
            return False

    # 2. Check a hypothetical brand-new unseen cluster (inserted after all current clusters).
    if _challenger_can_overtake(0.0, 0, 0, len(clusters)):
        return False

    return True


def is_unbeatable_majority(
    samples: Sequence[Any],
    total_k: int,
    *,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
) -> bool:
    """Return True iff the current majority winner is guaranteed identical to full `total_k` voting."""
    k_eff = max(1, int(total_k))
    rem_k = k_eff - len(samples)
    if rem_k <= 0:
        return True
    if not samples:
        return False
    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, _, _, _, _ = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )
    return _is_unbeatable_from_clusters(clusters, rem_k, incomplete_weight=incomplete_weight)


def _is_esc_converged_from_records(
    clusters: Sequence[dict[str, Any]],
    records: Sequence[tuple[bool, Any | None, int | None]],
    *,
    window: int,
) -> bool:
    """Check whether the trailing `window` samples unanimously match the valid majority leader."""
    w = max(2, int(window))
    if len(records) < w or not clusters:
        return False
    best_pos, best = _leader_pos_and_cluster(clusters)
    if int(best["valid_count"]) <= 0:
        return False
    tail = records[-w:]
    return all(is_valid and (cpos == best_pos) for is_valid, _ans, cpos in tail)


def is_esc_converged(
    samples: Sequence[Any],
    *,
    window: int = 3,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
) -> bool:
    """Progressive windowed ESC criterion (arXiv:2401.10480): trailing `window` valid samples match leader."""
    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, _, _, _, records = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )
    return _is_esc_converged_from_records(clusters, records, window=window)


def _diffuse_tail_metrics(
    clusters: Sequence[dict[str, Any]],
    n_samples: int,
    n_none: int,
    *,
    count_none_as_unique: bool = True,
) -> tuple[float, int]:
    """Return ``(diffuse_ratio, max_cluster_count)`` for Row-21 anti-hopeless detection."""
    if n_samples <= 0:
        return 0.0, 0
    max_cnt = max((int(c["count"]) for c in clusters), default=0)
    n_extracted = n_samples - n_none
    if count_none_as_unique:
        return float(len(clusters) + n_none) / float(n_samples), max_cnt
    if n_extracted <= 0:
        return 1.0, 0
    return float(len(clusters)) / float(n_extracted), max_cnt


def is_diffuse_tail_hopeless(
    samples: Sequence[Any],
    *,
    max_unique_ratio: float = 0.90,
    min_samples: int = 4,
    count_none_as_unique: bool = True,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
) -> bool:
    """Anti-hopeless diffuse-tail early give-up (Row 21, arXiv:2611.06372).

    Returns True once `len(samples) >= min_samples` and almost no samples repeat (e.g., all
    distinct extracted answers or all length-truncated `None` rollouts), preventing hopeless
    diffuse prompts from burning `k=8..16` rollouts. Never aborts a prompt that already has
    an emerging consensus cluster (`max_cluster_count >= 2` with `diffuse_ratio < max_unique_ratio`).
    """
    n_s = len(samples)
    if n_s < max(2, int(min_samples)):
        return False
    thr = float(max_unique_ratio)
    if not math.isfinite(thr) or thr <= 0.0:
        raise ValueError(f"max_unique_ratio must be finite and > 0, got {max_unique_ratio!r}")

    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, _, _, n_none, _ = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )
    ratio, max_cnt = _diffuse_tail_metrics(
        clusters,
        n_s,
        n_none,
        count_none_as_unique=count_none_as_unique,
    )
    # Never abort if a repeating valid majority cluster already emerged (`max_cnt >= 2` and ratio < thr).
    if max_cnt >= 2 and ratio < thr:
        return False
    return ratio >= thr and max_cnt <= 1


def _half_beta_e_value(successes: int, failures: int) -> float:
    """Exact one-sided half-Beta[1/2, 1] mixture E-value `2^{n+1} * int_{1/2}^1 p^s (1-p)^f dp`.

    Exact non-negative supermartingale under `H_0: p <= 1/2` (Ville's inequality: `P(exists t: E_t >= 1/alpha) <= alpha`).
    Computed via exact arbitrary-precision integer binomial sums (zero SciPy/NumPy dependency).
    """
    s = int(successes)
    f = int(failures)
    n = s + f
    if n <= 0:
        return 1.0
    num = sum(math.comb(n + 1, j) for j in range(f + 1, n + 2))
    den = (n + 1) * math.comb(n, s)
    if num.bit_length() > 900 or den.bit_length() > 900:
        return math.exp(math.log(num) - math.log(den))
    return float(num) / float(den)


def cite_min_unanimous_samples(alpha: float) -> int:
    """Minimum total unanimous samples `t = n_bets + 1` required for CITE half-Beta E-value >= `1/alpha`.

    First sample establishes the predictable F_1-measurable candidate leader (0 bets);
    subsequent `n = t - 1` unanimous agreements yield `E_n = (2^{n+1} - 1) / (n + 1)`.
    Example (Dead-End #43): at `alpha = 0.05` (`thr = 20`), `t = 7` reaches only `E = 18.14 < 20`;
    first crossing is `t = 8` (`E = 31.875 >= 20`).
    """
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    thr = 1.0 / a
    n = 1
    while True:
        val = ((1 << (n + 1)) - 1) / float(n + 1)
        if val >= thr:
            return n + 1
        n += 1
        if n > 1024:
            return n + 1


def is_cite_vacuous_for_k(total_k: int, alpha: float) -> bool:
    """Return True when CITE cannot beat exact unbeatable majority even on 100% unanimous draws (Dead-End #43).

    Exact unbeatable majority already stops unanimous valid runs at `ceil(k / 2)` with 0.000% error
    (`m=4` for `k=8`, `m=8` for `k=16`). Whenever `cite_min_unanimous_samples(alpha) >= ceil(k / 2)`,
    the E-process is algebraically vacuous/dominated at `total_k`.
    """
    k_eff = max(1, int(total_k))
    exact_unanimous_stop = (k_eff + 1) // 2
    return cite_min_unanimous_samples(alpha) >= exact_unanimous_stop


def _cite_e_value_from_records(
    records: Sequence[tuple[bool, Any | None, int | None]],
    *,
    incomplete_weight: float,
) -> tuple[float, int | None]:
    """Compute strictly predictable-switching CITE half-Beta E-value across sequential samples.

    Strict filtration discipline (zero lookahead / zero cardinality dependence):
      - Before step `t`, `L_{t-1}` is the F_{t-1}-measurable majority leader among `samples[:t]`.
      - Wait until the first valid non-None sample establishes a predictable leader (0 bets so far).
      - On each subsequent sample `t`: `Z_t = 1` iff sample `t` is valid AND joins `L_{t-1}`;
        otherwise (different cluster, truncated, or `None`) `Z_t = 0`.
      - Because `P(Z_t = 1 | F_{t-1}) <= max_y P(valid & ans=y) <= 1/2` under `H_0: max_y p_y <= 1/2`,
        the telescoping predictable-bet wealth equals `_half_beta_e_value(S, F)` and is an exact
        non-negative supermartingale for ANY unknown answer-set cardinality `|Y|`.
    """
    inc_w = max(0.0, float(incomplete_weight))
    # Running cluster stats strictly on prefix `samples[:t]` (F_{t-1}-measurable!)
    run_weights: dict[int, float] = {}
    run_valid: dict[int, int] = {}
    run_counts: dict[int, int] = {}
    leader_cpos: int | None = None
    successes = 0
    failures = 0

    for is_valid, _ans, cpos in records:
        if leader_cpos is not None:
            if is_valid and cpos == leader_cpos:
                successes += 1
            else:
                failures += 1

        if cpos is not None:
            w = 1.0 if is_valid else inc_w
            run_weights[cpos] = run_weights.get(cpos, 0.0) + w
            run_counts[cpos] = run_counts.get(cpos, 0) + 1
            if is_valid:
                run_valid[cpos] = run_valid.get(cpos, 0) + 1

            # Update F_t-measurable leader (prefer valid clusters; exact match to select_majority_answer)
            best_c = None
            best_k = (-1.0, -1, -1, 0)
            for cid, cw in run_weights.items():
                cv = run_valid.get(cid, 0)
                if cv <= 0:
                    continue
                cc = run_counts[cid]
                cand_k = (cw, cv, cc, -cid)
                if cand_k > best_k:
                    best_k = cand_k
                    best_c = cid
            if best_c is not None:
                leader_cpos = best_c

    return _half_beta_e_value(successes, failures), leader_cpos


def cite_betting_e_value(
    samples: Sequence[Any],
    *,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
) -> tuple[float, Any | None]:
    """Compute anytime-valid CITE half-Beta betting E-value and current valid leader for `samples`."""
    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, _, _, _, records = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )
    e_val, leader_cpos = _cite_e_value_from_records(records, incomplete_weight=incomplete_weight)
    leader_ans = clusters[leader_cpos]["rep"] if (leader_cpos is not None and leader_cpos < len(clusters)) else None
    return e_val, leader_ans


def _resolve_esc_window(k_eff: int, esc_window: int | None) -> int:
    if esc_window is not None:
        return max(2, int(esc_window))
    return 3 if k_eff <= 8 else 4


def _resolve_min_diffuse_k(k_eff: int, min_diffuse_k: int | None) -> int:
    if min_diffuse_k is not None:
        return max(2, int(min_diffuse_k))
    return 4 if k_eff <= 8 else 6


def evaluate_stopping_decision(
    samples: Sequence[Any],
    total_k: int,
    *,
    stopping: str = "unbeatable",
    esc_window: int | None = None,
    stop_alpha: float | None = None,
    max_unique_ratio: float | None = None,
    min_diffuse_k: int | None = None,
    count_none_as_unique: bool = True,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
) -> dict[str, Any]:
    """Evaluate all configured stopping gates on a prompt's current prefix of samples."""
    mode = str(stopping).strip().lower()
    if mode not in VALID_STOPPING_MODES:
        raise ValueError(f"Unknown stopping mode {stopping!r}; expected one of {sorted(VALID_STOPPING_MODES)}")
    if mode == "exact":
        mode = "unbeatable"

    k_eff = max(1, int(total_k))
    eff_esc_win = _resolve_esc_window(k_eff, esc_window)
    eff_min_diff = _resolve_min_diffuse_k(k_eff, min_diffuse_k)
    n_s = len(samples)
    rem_k = k_eff - n_s

    eff_alpha: float | None = float(stop_alpha) if stop_alpha is not None else (0.05 if mode == "cite" else None)
    if eff_alpha is not None and (not math.isfinite(eff_alpha) or not (0.0 < eff_alpha < 1.0)):
        raise ValueError(f"stop_alpha must be strictly in (0, 1), got {stop_alpha!r}")

    cite_min_t = cite_min_unanimous_samples(eff_alpha) if eff_alpha is not None else None
    cite_vacuous = is_cite_vacuous_for_k(k_eff, eff_alpha) if eff_alpha is not None else False

    if mode == "fixed":
        return {
            "should_stop": rem_k <= 0,
            "reason": "fixed" if rem_k <= 0 else "continue",
            "e_value": 1.0,
            "cite_min_unanimous_samples": cite_min_t,
            "cite_vacuous_for_k": cite_vacuous,
            "diffuse_ratio": 0.0,
            "n_samples": n_s,
            "rem_k": max(0, rem_k),
        }

    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, _, _, n_none, records = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )
    diffuse_ratio, max_cnt = _diffuse_tail_metrics(
        clusters,
        n_s,
        n_none,
        count_none_as_unique=count_none_as_unique,
    )

    if rem_k <= 0:
        return {
            "should_stop": True,
            "reason": "max_k",
            "e_value": 1.0,
            "cite_min_unanimous_samples": cite_min_t,
            "cite_vacuous_for_k": cite_vacuous,
            "diffuse_ratio": round(diffuse_ratio, 6),
            "n_samples": n_s,
            "rem_k": 0,
        }

    # 1. Exact unbeatable majority ALWAYS runs first (0.000% error; strictly dominates CITE at small k).
    if _is_unbeatable_from_clusters(clusters, rem_k, incomplete_weight=incomplete_weight):
        return {
            "should_stop": True,
            "reason": "unbeatable_majority",
            "e_value": 1.0,
            "cite_min_unanimous_samples": cite_min_t,
            "cite_vacuous_for_k": cite_vacuous,
            "diffuse_ratio": round(diffuse_ratio, 6),
            "n_samples": n_s,
            "rem_k": rem_k,
        }

    # 2. Progressive windowed ESC (arXiv:2401.10480).
    if mode == "esc" and _is_esc_converged_from_records(clusters, records, window=eff_esc_win):
        return {
            "should_stop": True,
            "reason": "esc_window",
            "e_value": 1.0,
            "cite_min_unanimous_samples": cite_min_t,
            "cite_vacuous_for_k": cite_vacuous,
            "diffuse_ratio": round(diffuse_ratio, 6),
            "n_samples": n_s,
            "rem_k": rem_k,
        }

    # 3. Opt-in anytime-valid CITE betting E-process (guarded by Dead-End #43 non-vacuity floor).
    e_val = 1.0
    if eff_alpha is not None and (mode == "cite" or stop_alpha is not None):
        e_val, leader_cpos = _cite_e_value_from_records(records, incomplete_weight=incomplete_weight)
        if (not cite_vacuous) and (leader_cpos is not None) and (e_val >= (1.0 / eff_alpha)):
            best_pos, best = _leader_pos_and_cluster(clusters)
            if best_pos == leader_cpos and int(best["valid_count"]) >= 2:
                return {
                    "should_stop": True,
                    "reason": "cite_e_process",
                    "e_value": round(e_val, 6),
                    "cite_min_unanimous_samples": cite_min_t,
                    "cite_vacuous_for_k": cite_vacuous,
                    "diffuse_ratio": round(diffuse_ratio, 6),
                    "n_samples": n_s,
                    "rem_k": rem_k,
                }

    # 4. Opt-in Row-21 anti-hopeless diffuse-tail cap (arXiv:2611.06372).
    if max_unique_ratio is not None:
        thr = float(max_unique_ratio)
        if not math.isfinite(thr) or thr <= 0.0:
            raise ValueError(f"max_unique_ratio must be finite and > 0, got {max_unique_ratio!r}")
        if n_s >= eff_min_diff and diffuse_ratio >= thr and max_cnt <= 1:
            return {
                "should_stop": True,
                "reason": "diffuse_tail",
                "e_value": round(e_val, 6),
                "cite_min_unanimous_samples": cite_min_t,
                "cite_vacuous_for_k": cite_vacuous,
                "diffuse_ratio": round(diffuse_ratio, 6),
                "n_samples": n_s,
                "rem_k": rem_k,
            }

    return {
        "should_stop": False,
        "reason": "continue",
        "e_value": round(e_val, 6),
        "cite_min_unanimous_samples": cite_min_t,
        "cite_vacuous_for_k": cite_vacuous,
        "diffuse_ratio": round(diffuse_ratio, 6),
        "n_samples": n_s,
        "rem_k": rem_k,
    }


def select_majority_answer(
    samples: Sequence[Any],
    *,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
    escalated: bool = False,
    stop_reason: str = "fixed",
) -> SelfConsistencySelection:
    """Cluster extracted answers by equivalence and select the highest-weight majority cluster."""
    if not samples:
        raise ValueError("select_majority_answer requires at least one sample")
    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)
    clusters, n_valid_ans, total_weight, _, _ = _cluster_samples(
        samples,
        ext_fn=ext_fn,
        eq_fn=eq_fn,
        val_fn=val_fn,
        incomplete_weight=incomplete_weight,
    )

    if not clusters:
        first_valid = next((i for i, s in enumerate(samples) if val_fn(s)), 0)
        return SelfConsistencySelection(
            answer=None,
            selected_index=first_valid,
            selected_item=samples[first_valid],
            clusters=[],
            n_samples=len(samples),
            n_valid=0,
            consensus_ratio=0.0,
            escalated=bool(escalated),
            stop_reason=str(stop_reason),
        )

    _, best = _leader_pos_and_cluster(clusters)
    sel_idx = int(best["first_valid_idx"] if best["first_valid_idx"] is not None else best["first_idx"])
    ratio = float(best["weight"]) / total_weight if total_weight > 0.0 else 0.0
    summary_clusters = [
        {"answer": c["rep"], "count": c["count"], "weight": round(float(c["weight"]), 4), "valid_count": c["valid_count"]}
        for c in sorted(clusters, key=lambda c: (-float(c["weight"]), -int(c["count"])))
    ]
    return SelfConsistencySelection(
        answer=best["rep"],
        selected_index=sel_idx,
        selected_item=samples[sel_idx],
        clusters=summary_clusters,
        n_samples=len(samples),
        n_valid=n_valid_ans,
        consensus_ratio=round(ratio, 6),
        escalated=bool(escalated),
        stop_reason=str(stop_reason),
    )


def select_majority_json(
    samples: Sequence[Any],
    *,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
    escalated: bool = False,
    stop_reason: str = "fixed",
) -> SelfConsistencySelection:
    """Select consensus JSON response using exact canonical vote with field-level agreement tiebreak."""
    val_fn = valid_fn or _default_is_valid
    sel = select_majority_answer(
        samples,
        extract_fn=canonical_json_key,
        equiv_fn=lambda a, b: str(a) == str(b),
        valid_fn=val_fn,
        incomplete_weight=incomplete_weight,
        escalated=escalated,
        stop_reason=stop_reason,
    )
    if sel.clusters and sel.consensus_ratio >= 0.5:
        return sel

    # Field-level agreement vote when valid JSON dicts have no strict whole-object majority.
    valid_pairs: list[tuple[int, dict[str, Any]]] = []
    for idx, s in enumerate(samples):
        if not val_fn(s):
            continue
        try:
            obj = json.loads(str(getattr(s, "text", s) or ""))
            if isinstance(obj, dict):
                valid_pairs.append((idx, obj))
        except Exception:
            continue
    if len(valid_pairs) < 2:
        return sel

    all_keys: list[str] = []
    for _, obj in valid_pairs:
        for k in obj.keys():
            if k not in all_keys:
                all_keys.append(k)
    field_winners: dict[str, str] = {}
    for k in all_keys:
        vals = [json.dumps(obj.get(k), sort_keys=True, ensure_ascii=False) for _, obj in valid_pairs if k in obj]
        if vals:
            field_winners[k] = Counter(vals).most_common(1)[0][0]
    best_idx = valid_pairs[0][0]
    best_agree = -1
    for idx, obj in valid_pairs:
        agree = sum(
            1
            for k, win_val in field_winners.items()
            if k in obj and json.dumps(obj[k], sort_keys=True, ensure_ascii=False) == win_val
        )
        if agree > best_agree:
            best_agree = agree
            best_idx = idx
    return SelfConsistencySelection(
        answer=canonical_json_key(str(getattr(samples[best_idx], "text", samples[best_idx]) or "")),
        selected_index=best_idx,
        selected_item=samples[best_idx],
        clusters=sel.clusters,
        n_samples=sel.n_samples,
        n_valid=sel.n_valid,
        consensus_ratio=sel.consensus_ratio,
        escalated=bool(escalated),
        stop_reason=str(stop_reason),
    )


def _supports_kwarg(fn: Any, kw: str) -> bool:
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _resolve_stopping_plan(
    *,
    k_eff: int,
    adaptive: bool,
    initial_k: int | None,
    stopping: str | None,
    step_k: int | None,
    esc_window: int | None,
    stop_alpha: float | None,
    max_unique_ratio: float | None,
    min_diffuse_k: int | None,
) -> tuple[str, int, int, int, int, float | None, int | None, bool]:
    """Resolve `(mode, init_k, step_k_eff, esc_win_eff, min_diff_eff, eff_alpha, cite_min_t, cite_vacuous)`."""
    if stopping is None:
        if stop_alpha is not None:
            mode = "cite"
        elif adaptive or max_unique_ratio is not None:
            mode = "unbeatable"
        else:
            mode = "fixed"
    else:
        mode = str(stopping).strip().lower()
        if mode not in VALID_STOPPING_MODES:
            raise ValueError(f"Unknown stopping mode {stopping!r}; expected one of {sorted(VALID_STOPPING_MODES)}")
        if mode == "exact":
            mode = "unbeatable"

    eff_esc_win = _resolve_esc_window(k_eff, esc_window)
    eff_min_diff = _resolve_min_diffuse_k(k_eff, min_diffuse_k)
    eff_alpha: float | None = float(stop_alpha) if stop_alpha is not None else (0.05 if mode == "cite" else None)
    if eff_alpha is not None and (not math.isfinite(eff_alpha) or not (0.0 < eff_alpha < 1.0)):
        raise ValueError(f"stop_alpha must be strictly in (0, 1), got {stop_alpha!r}")
    cite_min_t = cite_min_unanimous_samples(eff_alpha) if eff_alpha is not None else None
    cite_vacuous = is_cite_vacuous_for_k(k_eff, eff_alpha) if eff_alpha is not None else False

    if mode == "fixed" or k_eff <= 1:
        return "fixed", k_eff, 0, eff_esc_win, eff_min_diff, eff_alpha, cite_min_t, cite_vacuous

    # Optimal wave-1 size avoids wasting a wave dispatch that algebraically cannot trigger early stop.
    if initial_k is not None:
        init_k = max(1, min(k_eff, int(initial_k)))
    else:
        exact_floor = max(2, (k_eff + 1) // 2)
        if mode == "esc":
            init_k = min(k_eff, eff_esc_win)
        elif mode == "cite" and (not cite_vacuous) and cite_min_t is not None:
            init_k = min(k_eff, max(2, min(cite_min_t, exact_floor)))
        else:
            init_k = min(k_eff, exact_floor)
        if max_unique_ratio is not None:
            init_k = min(init_k, eff_min_diff)
            init_k = max(1, min(k_eff, init_k))

    step_eff = max(2, int(step_k)) if step_k is not None else 2
    return mode, init_k, step_eff, eff_esc_win, eff_min_diff, eff_alpha, cite_min_t, cite_vacuous


def generate_self_consistent(
    engine: Any,
    prompts: Sequence[Any],
    *,
    k: int = 4,
    adaptive: bool = False,
    initial_k: int | None = None,
    stopping: str | None = None,
    step_k: int | None = None,
    esc_window: int | None = None,
    stop_alpha: float | None = None,
    max_unique_ratio: float | None = None,
    min_diffuse_k: int | None = None,
    count_none_as_unique: bool = True,
    extract_fn: Callable[[str], Any | None] | None = None,
    equiv_fn: Callable[[Any, Any], bool] | None = None,
    valid_fn: Callable[[Any], bool] | None = None,
    incomplete_weight: float = 0.25,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    seed: int = 42,
    **generate_kwargs: Any,
) -> SelfConsistencyBatchResult:
    """Run batched test-time self-consistency across any generative engine (`generate_batch`).

    Backward compatibility:
      - `adaptive=False` (default, no `stopping`/`stop_alpha`/`max_unique_ratio`) runs fixed-`k`
        single-wave voting identically to prior releases.
      - `adaptive=True` defaults to progressive exact unbeatable-majority stopping (`0.000%` error
        vs full-`k` voting; preserves legacy `initial_k=2` behavior at `k=4` while fixing premature
        2-sample stops at `k=8..16`).
      - Opt-in `stopping="esc"` enables progressive windowed ESC (`esc_window` defaults to `3` for
        `k <= 8` and `4` for `k > 8`); opt-in `stopping="cite"` / `stop_alpha` enables anytime-valid
        half-Beta E-process stopping with automatic Dead-End #43 small-`k` fallback to exact
        unbeatable majority; opt-in `max_unique_ratio` enables Row-21 anti-hopeless diffuse-tail
        early give-up (`min_diffuse_k` defaults to `4` for `k <= 8` and `6` for `k > 8`).
    """
    n_prompts = len(prompts)
    k_eff = max(1, int(k))
    mode, init_k, step_eff, eff_esc_win, eff_min_diff, eff_alpha, cite_min_t, cite_vacuous = _resolve_stopping_plan(
        k_eff=k_eff,
        adaptive=bool(adaptive),
        initial_k=initial_k,
        stopping=stopping,
        step_k=step_k,
        esc_window=esc_window,
        stop_alpha=stop_alpha,
        max_unique_ratio=max_unique_ratio,
        min_diffuse_k=min_diffuse_k,
    )
    is_progressive = mode != "fixed"
    ext_fn, eq_fn, val_fn = _resolve_helpers(extract_fn, equiv_fn, valid_fn)

    if n_prompts == 0:
        return SelfConsistencyBatchResult(
            selections=[],
            answers=[],
            items=[],
            stats={
                "prompts": 0,
                "k": k_eff,
                "initial_k": init_k,
                "adaptive": bool(adaptive or is_progressive),
                "stopping": mode,
                "step_k": step_eff,
                "waves": 0,
                "escalated_prompts": 0,
                "escalation_rate": 0.0,
                "total_samples": 0,
                "max_possible_samples": 0,
                "samples_saved": 0,
                "sample_savings_ratio": 0.0,
                "stop_reasons": {},
                "cite_alpha": eff_alpha,
                "cite_min_unanimous_samples": cite_min_t,
                "cite_vacuous_for_k": cite_vacuous,
                "max_unique_ratio": max_unique_ratio,
                "completion_tokens": 0,
                "elapsed_sec": 0.0,
            },
        )

    base_gen_kw = dict(generate_kwargs)
    gen_fn = getattr(engine, "generate_batch", None)
    if "enable_thinking" in base_gen_kw and callable(gen_fn) and not _supports_kwarg(gen_fn, "enable_thinking"):
        base_gen_kw.pop("enable_thinking", None)
    supports_rolling = callable(gen_fn) and _supports_kwarg(gen_fn, "rolling")
    explicit_rolling = "rolling" in base_gen_kw
    if not supports_rolling and explicit_rolling:
        base_gen_kw.pop("rolling", None)

    def _wave_gen_kwargs(wave_batch_size: int) -> dict[str, Any]:
        kw = dict(base_gen_kw)
        if supports_rolling and not explicit_rolling and wave_batch_size >= 4:
            kw["rolling"] = True
        return kw

    t0 = time.perf_counter()
    stage1_prompts = [p for p in prompts for _ in range(init_k)]
    b1 = engine.generate_batch(
        stage1_prompts,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        seed=int(seed),
        **_wave_gen_kwargs(len(stage1_prompts)),
    )
    samples_by_prompt: list[list[Any]] = [
        list(b1.items[init_k * i : init_k * (i + 1)]) for i in range(n_prompts)
    ]
    total_completion_tokens = int(
        b1.stats.get("completion_tokens", 0) or sum(getattr(it, "completion_tokens", 0) for it in b1.items)
    )
    waves_run = 1

    stop_reasons_by_prompt: list[str] = ["fixed" if not is_progressive else "max_k"] * n_prompts
    esc_set: set[int] = set()

    if is_progressive and init_k < k_eff:
        active_indices: list[int] = []
        for idx in range(n_prompts):
            dec = evaluate_stopping_decision(
                samples_by_prompt[idx],
                k_eff,
                stopping=mode,
                esc_window=eff_esc_win,
                stop_alpha=eff_alpha,
                max_unique_ratio=max_unique_ratio,
                min_diffuse_k=eff_min_diff,
                count_none_as_unique=count_none_as_unique,
                extract_fn=ext_fn,
                equiv_fn=eq_fn,
                valid_fn=val_fn,
                incomplete_weight=incomplete_weight,
            )
            if dec["should_stop"]:
                stop_reasons_by_prompt[idx] = str(dec["reason"])
            else:
                active_indices.append(idx)
                esc_set.add(idx)

        seed_stride = max(1000, n_prompts * init_k)
        wave_idx = 1
        while active_indices:
            wave_prompts: list[Any] = []
            wave_counts: list[tuple[int, int]] = []
            for idx in active_indices:
                rem = k_eff - len(samples_by_prompt[idx])
                if rem <= 0:
                    continue
                add_n = min(step_eff, rem)
                wave_counts.append((idx, add_n))
                wave_prompts.extend([prompts[idx]] * add_n)
            if not wave_prompts:
                break

            bw = engine.generate_batch(
                wave_prompts,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed) + wave_idx * seed_stride,
                **_wave_gen_kwargs(len(wave_prompts)),
            )
            waves_run += 1
            wave_idx += 1
            cursor = 0
            for orig_idx, add_n in wave_counts:
                samples_by_prompt[orig_idx].extend(bw.items[cursor : cursor + add_n])
                cursor += add_n
            total_completion_tokens += int(
                bw.stats.get("completion_tokens", 0) or sum(getattr(it, "completion_tokens", 0) for it in bw.items)
            )

            next_active: list[int] = []
            for orig_idx, _ in wave_counts:
                dec = evaluate_stopping_decision(
                    samples_by_prompt[orig_idx],
                    k_eff,
                    stopping=mode,
                    esc_window=esc_window,
                    stop_alpha=eff_alpha,
                    max_unique_ratio=max_unique_ratio,
                    min_diffuse_k=min_diffuse_k,
                    count_none_as_unique=count_none_as_unique,
                    extract_fn=ext_fn,
                    equiv_fn=eq_fn,
                    valid_fn=val_fn,
                    incomplete_weight=incomplete_weight,
                )
                if dec["should_stop"]:
                    stop_reasons_by_prompt[orig_idx] = str(dec["reason"])
                else:
                    next_active.append(orig_idx)
            active_indices = next_active

    selections = [
        select_majority_answer(
            samples_by_prompt[i],
            extract_fn=ext_fn,
            equiv_fn=eq_fn,
            valid_fn=val_fn,
            incomplete_weight=incomplete_weight,
            escalated=(i in esc_set),
            stop_reason=stop_reasons_by_prompt[i],
        )
        for i in range(n_prompts)
    ]
    elapsed = time.perf_counter() - t0
    total_samples = sum(len(x) for x in samples_by_prompt)
    max_possible_samples = n_prompts * k_eff
    samples_saved = max(0, max_possible_samples - total_samples)
    savings_ratio = float(samples_saved) / float(max_possible_samples) if max_possible_samples > 0 else 0.0
    reason_counts = dict(sorted(Counter(stop_reasons_by_prompt).items()))

    return SelfConsistencyBatchResult(
        selections=selections,
        answers=[s.answer for s in selections],
        items=[s.selected_item for s in selections],
        stats={
            "prompts": n_prompts,
            "k": k_eff,
            "initial_k": init_k,
            "adaptive": bool(adaptive or is_progressive),
            "stopping": mode,
            "step_k": step_eff,
            "waves": waves_run,
            "escalated_prompts": len(esc_set),
            "escalation_rate": round(float(len(esc_set)) / float(n_prompts), 6),
            "total_samples": total_samples,
            "max_possible_samples": max_possible_samples,
            "samples_saved": samples_saved,
            "sample_savings_ratio": round(savings_ratio, 6),
            "stop_reasons": reason_counts,
            "cite_alpha": eff_alpha,
            "cite_min_unanimous_samples": cite_min_t,
            "cite_vacuous_for_k": cite_vacuous,
            "max_unique_ratio": max_unique_ratio,
            "completion_tokens": int(total_completion_tokens),
            "elapsed_sec": round(elapsed, 4),
        },
    )


__all__ = [
    "SelfConsistencyBatchResult",
    "SelfConsistencySelection",
    "VALID_STOPPING_MODES",
    "canonical_json_key",
    "cite_betting_e_value",
    "cite_min_unanimous_samples",
    "evaluate_stopping_decision",
    "extract_choice_letter",
    "generate_self_consistent",
    "is_cite_vacuous_for_k",
    "is_diffuse_tail_hopeless",
    "is_esc_converged",
    "is_unbeatable_majority",
    "select_majority_answer",
    "select_majority_json",
]
