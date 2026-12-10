"""Generative Reward Model (GenRM) 1-pass calibrated logprob verifier for decisions & pairwise judging."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any, Literal
import warnings

import numpy as np

from ._common import runtime_fingerprint
from ._determinism_cases import JUDGE_DIGEST
from .calibration import CalibrationProfile
from fast_shared.prefix_tree import (
    PrefixTree,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)

RAGTRUTH_GENRM_SYSTEM = (
    "You are a strict factual consistency auditor. Compare the Candidate Response against the Reference Context and User Query. "
    "Verify every number, entity, date, attribute, and causal statement. "
    "If ANY claim in the Candidate Response is unsupported by, extrapolated beyond, or contradicts the Reference Context, "
    "the response is NOT faithful (No). Only if EVERY claim is grounded in the Reference Context is it faithful (Yes)."
)

BEST_OF_K_GENRM_SYSTEM = (
    "You are an expert alignment and quality judge evaluating AI assistant responses. "
    "Compare candidate responses strictly on factual accuracy, mathematical/logical correctness, "
    "precise instruction-following (every formatting/length/constraint), appropriate safety without unnecessary over-refusal, "
    "and direct helpful focus."
)

RERANK_CHOICE_GENRM_SYSTEM = (
    "You are a precision multi-document reranker. "
    "Given a user query and labeled candidate passages (preserving each candidate's document header and surrounding context), "
    "select the single uppercase option letter that best answers or provides direct evidence for the query."
)
_RERANK_CHOICE_NONE_TEXT = "None of the candidates adequately answers the query."
DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS = 1200
_DEFAULT_CHOICE_LABEL_CAP = 120
_DEFAULT_CHOICE_HEADER_CAP = 220
_DEFAULT_CHOICE_NEIGHBOR_CAP = 200
_MIN_TRUNCATED_NEIGHBOR_CHARS = 24
_PROB_BOUNDARY_EPS = 1e-9
_MAX_ABS_LOG_ODDS = 700.0

DEFAULT_YES_VARIANTS: tuple[str, ...] = (" Yes", " yes", "Yes", "yes")
DEFAULT_NO_VARIANTS: tuple[str, ...] = (" No", " no", "No", "no")
_VERDICT_SUFFIX = "Faithful (Yes or No):"
_RAGTRUTH_CONTEXT_CHARS = 8000
_PREFILL_CHUNK_TOKENS = 512
AUDIT_MODE_RK3_DEEP_FAITHFULNESS: Literal["rk3_deep_faithfulness"] = "rk3_deep_faithfulness"
_VALID_AUDIT_MODES: tuple[str, ...] = (AUDIT_MODE_RK3_DEEP_FAITHFULNESS,)
# Audited fs-6p4x / fs-qybv stateless FlashSDPA RK3 ODE-damped mid-stack loop config (L12..L15, K=3, beta=0.0).
RK3_DEEP_FAITHFULNESS_CONFIG: dict[str, int | float] = {
    "start_layer": 12,
    "end_layer": 15,
    "k_steps": 3,
    "beta": 0.0,
}
# Refitted 2-param Platt calibration on the audited RAGTruth(600) ABBA receipt (fs-6p4x / fs-qybv)
# correcting the -0.94 mean / -1.00 median raw log-odds shift (OOF ECE-15 0.0592 -> 0.0334, -43.6%).
RAGTRUTH_GENRM_RK3_PLATT_A: float = 1.242047
RAGTRUTH_GENRM_RK3_PLATT_B: float = 2.251693
_SETUP_RECOVERY = (
    "Restore the profile's recorded setup, pass an HF snapshot cache directory, "
    "or run `decision-models refit` for this setup."
)


# Fitted on the passage-disjoint RAGTruth dev pool.
# See decision-judge-b-20261130 for the paired evaluation.
RAGTRUTH_GENRM_PROFILE: dict[str, Any] = {
    "model_id": "mlx-community/Qwen3.5-4B-OptiQ-4bit",
    "task_key": "ragtruth",
    "method": "platt",
    "platt_a": 1.0,
    "platt_b": 0.0,
    "temperature": 1.0,
    "threshold": -0.49960332164800586,
    "noise_band": 0.37495057143780397,
    "confidence_margin": 0.5000555107824589,
    "fingerprint": {
        "state_precision": "fp32",
        "cache_precision": "bf16",
        "prefill_mode": "w4a8",
        "prefill_chunk_tokens": 512,
        "fast_qwen3_use_gdn_metal": False,
        "model_id": "mlx-community/Qwen3.5-4B-OptiQ-4bit",
        "model_revision": "4d4b423e71999777417dd587f429c9ad06e15dc0",
        "backend": "fast-qwen3-mlx",
        "batch_size": 1,
        "template_digest": "3b68250a5987a926dcf1141ede3d406c1807a9546d30c8bca7eb60ffe42fa87c",
        "macos_build": "26B131",
        "mlx_version": "0.32.5",
        "mlx_enable_tf32": True,
        "mlx_metal_no_nax": False,
        "chip_family": "M5"
    },
    "verified_on": [
        {
            "mlx_version": "0.32.5",
            "chip_family": "M5",
            "macos_build": "26B131"
        },
        {
            "mlx_version": "0.32.4",
            "chip_family": "M5",
            "macos_build": "26B131"
        }
    ],
    "fit_record": {
        "dataset": "RAGTruth",
        "split": "RAGTruth dev pool",
        "date": "2026-11-30",
        "n": 612,
        "ids_sha256": "6499afe11bb271e493d5cc37f5e38b8a4177634fc112acebef2a1569b89f47a2",
        "coverage": 0.75,
        "accuracy_on_answered": 0.8932461873638344,
        "flips": 0
    },
    "on_mismatch": "uncertain",
    "behaviour_digest": JUDGE_DIGEST,
    "refit_command": "decision-models refit --backend genrm --fit-file FIT.jsonl --output PROFILE.json",
}

# Opt-in RK3 deep faithfulness profile fitted on the audited RAGTruth(600) ABBA receipt (fs-6p4x / fs-qybv).
# GenRMScorer(audit_mode="rk3_deep_faithfulness") already applies (RAGTRUTH_GENRM_RK3_PLATT_A, RAGTRUTH_GENRM_RK3_PLATT_B)
# to raw RK3 log-odds before returning calibrated probabilities, so profile platt_a=1.0 / platt_b=0.0 avoids
# double-Platt scaling while fingerprint strictly pins the applied (rk3_platt_a, rk3_platt_b) transform.
RAGTRUTH_GENRM_RK3_PROFILE: dict[str, Any] = {
    "model_id": "mlx-community/Qwen3.5-4B-OptiQ-4bit",
    "task_key": "ragtruth",
    "method": "platt",
    "platt_a": 1.0,
    "platt_b": 0.0,
    "temperature": 1.0,
    "threshold": 0.0,
    "noise_band": 0.0,
    "confidence_margin": 0.0,
    "fingerprint": {
        "audit_mode": AUDIT_MODE_RK3_DEEP_FAITHFULNESS,
        "rk3_platt_a": RAGTRUTH_GENRM_RK3_PLATT_A,
        "rk3_platt_b": RAGTRUTH_GENRM_RK3_PLATT_B,
        "state_precision": "fp32",
        "cache_precision": "stateless",
        "prefill_mode": "w4a8",
        "prefill_chunk_tokens": 512,
        "fast_qwen3_use_gdn_metal": False,
        "model_id": "mlx-community/Qwen3.5-4B-OptiQ-4bit",
        "model_revision": "4d4b423e71999777417dd587f429c9ad06e15dc0",
        "backend": "fast-qwen3-mlx",
        "batch_size": 1,
        "template_digest": "3b68250a5987a926dcf1141ede3d406c1807a9546d30c8bca7eb60ffe42fa87c",
        "macos_build": "26B131",
        "mlx_version": "0.32.5",
        "mlx_enable_tf32": True,
        "mlx_metal_no_nax": False,
        "chip_family": "M5",
    },
    "verified_on": [
        {
            "mlx_version": "0.32.5",
            "chip_family": "M5",
            "macos_build": "26B131",
        },
    ],
    "fit_record": {
        "dataset": "RAGTruth",
        "split": "RAGTruth audited ABBA receipt (fs-6p4x)",
        "date": "2026-12-08",
        "n": 600,
        "rk3_platt_a": RAGTRUTH_GENRM_RK3_PLATT_A,
        "rk3_platt_b": RAGTRUTH_GENRM_RK3_PLATT_B,
        "auroc": 0.91478,
        "auroc_delta_pp": 1.2601,
        "oof_platt_ece_15": 0.033352,
        "oof_platt_ece_reduction_pct": 43.6,
        "coverage": 1.0,
        "accuracy_on_answered": 0.865,
        "flips": 0,
    },
    "on_mismatch": "uncertain",
    "refit_command": "decision-models refit --backend genrm --fit-file FIT.jsonl --output PROFILE.json",
}


def _warn_user(message: str) -> None:
    """Emit a ``UserWarning`` attributed to the first caller frame outside ``genrm.py``."""
    lvl = 2
    try:
        frame: Any = sys._getframe(1)
        while frame is not None and frame.f_code.co_filename == __file__:
            lvl += 1
            frame = frame.f_back
    except ValueError:
        lvl = 2
    warnings.warn(message, UserWarning, stacklevel=lvl)


def _validate_audit_mode(audit_mode: str | None) -> Literal["rk3_deep_faithfulness"] | None:
    if audit_mode is None:
        return None
    if not isinstance(audit_mode, str) or audit_mode not in _VALID_AUDIT_MODES:
        raise ValueError(
            f"Unsupported audit_mode={audit_mode!r}; expected None or one of {_VALID_AUDIT_MODES!r}"
        )
    return AUDIT_MODE_RK3_DEEP_FAITHFULNESS


def load_ragtruth_profile(
    profile_path: str | Path | None = None,
    *,
    audit_mode: Literal["rk3_deep_faithfulness"] | None = None,
) -> CalibrationProfile:
    """Load the fitted groundedness rule or a complete profile from JSON."""
    eff_mode = _validate_audit_mode(audit_mode)
    if profile_path is None:
        data = deepcopy(
            RAGTRUTH_GENRM_RK3_PROFILE
            if eff_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS
            else RAGTRUTH_GENRM_PROFILE
        )
    else:
        data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    return CalibrationProfile.from_dict(data)


def load_ragtruth_rk3_profile(profile_path: str | Path | None = None) -> CalibrationProfile:
    """Load the refitted 2-parameter Platt profile for ``audit_mode='rk3_deep_faithfulness'``."""
    return load_ragtruth_profile(profile_path, audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS)


@dataclass(frozen=True)
class GenRMBinaryResult:
    """A profile verdict together with the probability and log-odds it used."""

    probability_yes: float
    score: float
    verdict: str | int
    reason: str | None
    refit_command: str | None
    fingerprint: Mapping[str, object] | None
    token_count: int | None
    setup_action: str | None = None


@dataclass(frozen=True)
class _PrefillObservation:
    token_count: int
    batch_size: int = 0
    modes: tuple[str, str, str] | None = None
    gdn_metal: bool = False


@lru_cache(maxsize=16)
def _binary_fingerprint(
    model_dir: Path,
    batch_size: int,
    template: str,
    modes: tuple[str, str, str],
    use_gdn_metal: bool,
    head_precision: str | None = None,
    audit_mode: str | None = None,
    rk3_platt_a: float | None = None,
    rk3_platt_b: float | None = None,
) -> dict[str, object]:
    state_precision, cache_precision, prefill_mode = modes
    resolved_dir = model_dir
    slug = resolved_dir.parent.parent.name
    is_snapshot = resolved_dir.parent.name == "snapshots" and slug.startswith("models--")
    if not is_snapshot and resolved_dir.exists():
        cand_dir = resolved_dir.resolve()
        cand_slug = cand_dir.parent.parent.name
        if cand_dir.parent.name == "snapshots" and cand_slug.startswith("models--"):
            resolved_dir, slug, is_snapshot = cand_dir, cand_slug, True
    extra_fields: dict[str, object] = {}
    if head_precision is not None:
        extra_fields["head_precision"] = head_precision
    if audit_mode is not None:
        extra_fields["audit_mode"] = audit_mode
        if audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
            if rk3_platt_a is not None:
                extra_fields["rk3_platt_a"] = float(rk3_platt_a)
            if rk3_platt_b is not None:
                extra_fields["rk3_platt_b"] = float(rk3_platt_b)
    return runtime_fingerprint(
        model_id=slug.removeprefix("models--").replace("--", "/") if is_snapshot else "local-qwen3",
        model_revision=resolved_dir.name if is_snapshot else "unverified",
        backend="fast-qwen3-mlx", batch_size=batch_size, template=template,
        state_precision=state_precision, cache_precision=cache_precision, prefill_mode=prefill_mode,
        prefill_chunk_tokens=_PREFILL_CHUNK_TOKENS, fast_qwen3_use_gdn_metal=use_gdn_metal,
        **extra_fields,
    )


def _prefill_mode_from_mpp(before: Mapping[str, Any], after: Mapping[str, Any]) -> str | None:
    if after.get("enabled") and any(
        key not in after or key not in before for key in ("w4_calls", "w8_calls", "budget_skips")
    ):
        return None
    if after.get("budget_skips", 0) > before.get("budget_skips", 0):
        return "budget_fallback"
    modes = [
        mode
        for key, mode in (("w4_calls", "w4a8"), ("w8_calls", "w8a8"))
        if after.get(key, 0) > before.get(key, 0)
    ]
    return "_".join(modes) or "default"


def _prefill_modes(
    cache: Sequence[Any], before: Mapping[str, Any], after: Mapping[str, Any],
) -> tuple[str, str, str] | None:
    state, kv = ("+".join(sorted({getattr(layer, attr) for layer in cache if hasattr(layer, attr)}))
                 for attr in ("state_mode", "kv_mode"))
    if not state or not kv:
        return None
    pf_mode = _prefill_mode_from_mpp(before, after)
    if pf_mode is None:
        return None
    return state, kv, pf_mode


@dataclass(frozen=True)
class GenRMPairwiseResult:
    """Result from :meth:`GenRMScorer.score_pairwise_swap_invariant`."""

    p_a: float
    p_b: float
    p_fwd_a: float
    p_rev_a: float
    order_disagreement: float


@dataclass(frozen=True)
class GenRMBestOfKResult:
    """Result from :meth:`GenRMScorer.score_best_of_k`."""

    best_idx: int
    probs: tuple[float, ...]
    margin_top1_top2: float
    pairwise_refined: bool = False
    pairwise_probs: tuple[float, float] | None = None
    decision_margin: float = 0.0
    pairwise_order_disagreement: float | None = None
    abstain: bool = False
    abstain_reason: str | None = None


@dataclass(frozen=True)
class GenRMNoGoldAbstention:
    """Calibrated 1-pass ``P(None)`` No-Gold abstention signal from a choice distribution."""

    none_prob: float
    none_vs_top1_prob: float
    none_log_odds: float
    top1_vs_none_margin: float
    abstain: bool
    abstain_reason: str | None = None


@dataclass(frozen=True)
class GenRMChoiceRerankResult:
    """Result from :meth:`GenRMScorer.rerank_passages_choice`."""

    scores: list[float]
    ranked_indices: list[int]
    none_prob: float | None = None
    fwd_rev_top1_agree: bool | None = None
    abstain: bool = False
    abstain_reason: str | None = None
    calibrated_none_prob: float | None = None
    none_log_odds: float | None = None


def truncate_balanced(text: str, max_chars: int) -> str:
    """Truncate text preserving 65% head and 35% tail when exceeding ``max_chars``."""
    s = str(text or "")
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    head_n = int(max_chars * 0.65)
    tail_n = max_chars - head_n - 15
    if tail_n <= 0:
        return s[:max_chars]
    return f"{s[:head_n]}\n[...truncated...]\n{s[-tail_n:]}"


def logsumexp_group_probs(
    logits_1d: Sequence[float] | np.ndarray,
    token_id_groups: Sequence[Sequence[int]],
) -> list[float]:
    """Compute NaN-safe calibrated softmax probabilities over token-ID option groups via logsumexp."""
    n_groups = len(token_id_groups)
    if n_groups == 0:
        return []
    arr = np.asarray(logits_1d, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return [1.0 / float(n_groups)] * n_groups

    group_lse: list[float] = []
    for tids in token_id_groups:
        valid = [int(t) for t in tids if 0 <= int(t) < arr.size and math.isfinite(float(arr[int(t)]))]
        if not valid:
            group_lse.append(float("-inf"))
            continue
        vals = arr[valid]
        m = float(np.max(vals))
        sum_exp = float(np.sum(np.exp(vals - m)))
        if not math.isfinite(sum_exp) or sum_exp <= 0.0:
            group_lse.append(float("-inf"))
        else:
            group_lse.append(m + math.log(sum_exp))

    finite_vals = [v for v in group_lse if math.isfinite(v)]
    if not finite_vals:
        return [1.0 / float(n_groups)] * n_groups
    max_g = max(finite_vals)
    exps = [math.exp(v - max_g) if math.isfinite(v) else 0.0 for v in group_lse]
    z = sum(exps)
    if not math.isfinite(z) or z <= 0.0:
        return [1.0 / float(n_groups)] * n_groups
    return [float(v / z) for v in exps]


def resolve_option_token_groups(
    tokenizer: Any,
    option_variants: Sequence[Sequence[str]],
) -> list[list[int]]:
    """Resolve single-token IDs for each option label across spacing/case variants."""
    enc_fn = getattr(tokenizer, "encode", None)
    if not callable(enc_fn):
        raise TypeError(f"Tokenizer {type(tokenizer).__name__!r} must implement encode()")

    groups: list[list[int]] = []
    for variants in option_variants:
        seen: list[int] = []
        for raw_s in variants:
            try:
                ids = enc_fn(str(raw_s), add_special_tokens=False)
            except TypeError:
                ids = enc_fn(str(raw_s))
            if len(ids) == 1:
                tid = int(ids[0])
                if tid not in seen:
                    seen.append(tid)
        groups.append(seen)
    return groups


def default_option_variants(option_labels: Sequence[str]) -> list[list[str]]:
    """Build default single-token spacing variants (`' A'`, `'A'`) for choice labels."""
    out: list[list[str]] = []
    for lbl in option_labels:
        s = str(lbl).strip()
        variants = [f" {s}", s] if s else [str(lbl)]
        out.append(variants)
    return out


def format_ragtruth_prompt(
    item: Mapping[str, Any] | None = None,
    *,
    context: str | None = None,
    query: str | None = None,
    response: str | None = None,
    max_context_chars: int = _RAGTRUTH_CONTEXT_CHARS,
    prompt_order: Literal["context_first", "prompt_first"] = "context_first",
    instruction: str | None = None,
) -> str:
    """Format a RAGTruth faithfulness audit prompt preserving full context up to ``max_context_chars``.

    ``prompt_order="context_first"`` (default) preserves legacy layout; ``prompt_order="prompt_first"``
    (opt-in, ``fs-xzgh``) places the shared audit instruction and query ahead of the varying context
    to unlock ``>=80%`` shared-prefix reuse across same-prompt / different-file batches.
    """
    if prompt_order not in ("context_first", "prompt_first"):
        raise ValueError(f"prompt_order must be 'context_first' or 'prompt_first', got {prompt_order!r}")
    src = item or {}
    ctx_raw = src.get("context", "") if context is None else context
    qry_raw = src.get("query", "") if query is None else query
    out_raw = src.get("output", src.get("response", "")) if response is None else response
    ctx = truncate_balanced(str(ctx_raw or ""), max_context_chars)
    qry = str(qry_raw or "").strip()
    out = str(out_raw or "").strip()
    inst = (
        str(instruction).strip()
        if instruction is not None
        else "Audit every factual claim in [Candidate Response] against [Reference Context]."
    )
    if prompt_order == "prompt_first":
        return (
            f"[Audit Instruction]\n{inst}\n\n"
            f"[User Query]\n{qry}\n\n"
            f"[Reference Context]\n{ctx}\n\n"
            f"[Candidate Response]\n{out}"
        )
    return (
        f"[Reference Context]\n{ctx}\n\n"
        f"[User Query]\n{qry}\n\n"
        f"[Candidate Response]\n{out}\n\n"
        f"{inst}"
    )


def format_ragtruth_prompt_first(
    item: Mapping[str, Any] | None = None,
    *,
    context: str | None = None,
    query: str | None = None,
    response: str | None = None,
    max_context_chars: int = _RAGTRUTH_CONTEXT_CHARS,
    instruction: str | None = None,
) -> str:
    """Shared-prefix prompt-first variant of ``format_ragtruth_prompt`` (``fs-xzgh``)."""
    return format_ragtruth_prompt(
        item,
        context=context,
        query=query,
        response=response,
        max_context_chars=max_context_chars,
        prompt_order="prompt_first",
        instruction=instruction,
    )


def format_best_of_k_prompt(
    user_prompt: str,
    candidates: Sequence[str],
    *,
    max_prompt_chars: int = 2400,
    max_cand_chars: int = 2200,
) -> str:
    """Format a listwise Best-of-K preference verification prompt with labeled options A, B, ..."""
    if len(candidates) < 2 or len(candidates) > 8:
        raise ValueError(f"candidates length must be in [2, 8], got {len(candidates)}")
    labels = tuple(chr(ord("A") + i) for i in range(len(candidates)))
    p_txt = truncate_balanced(str(user_prompt or "").strip(), max_prompt_chars)
    blocks = [
        f"[Option {labels[i]}]\n{truncate_balanced(str(cand or '').strip(), max_cand_chars)}\n[/Option {labels[i]}]"
        for i, cand in enumerate(candidates)
    ]
    joined_labels = ", ".join(labels[:-1]) + f", or {labels[-1]}" if len(labels) > 2 else f"{labels[0]} or {labels[1]}"
    return (
        f"[User Prompt]\n{p_txt}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nSelect the single best response among Options {joined_labels}."
    )


def format_pairwise_prompt(
    user_prompt: str,
    cand_a: str,
    cand_b: str,
    *,
    max_prompt_chars: int = 2400,
    max_cand_chars: int = 2600,
) -> str:
    """Format a pairwise Option A vs Option B comparison prompt."""
    return format_best_of_k_prompt(
        user_prompt,
        (cand_a, cand_b),
        max_prompt_chars=max_prompt_chars,
        max_cand_chars=max_cand_chars,
    )


def _rerank_choice_labels(
    num_candidates: int,
    *,
    include_none: bool,
) -> tuple[tuple[str, ...], str | None]:
    """Return strictly uppercase ``A..H`` candidate labels plus optional next uppercase ``None`` label."""
    if isinstance(num_candidates, bool) or int(num_candidates) < 2 or int(num_candidates) > 8:
        raise ValueError(f"candidates length must be in [2, 8], got {num_candidates}")
    k = int(num_candidates)
    cand_labels = tuple(chr(ord("A") + i) for i in range(k))
    none_label = chr(ord("A") + k) if include_none else None
    return cand_labels, none_label


def _validate_non_bool_int(name: str, value: int, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return out


def _resolve_choice_char_budgets(
    max_cand_chars: int,
    passage_budget: int | None,
) -> tuple[int, int]:
    """Resolve ``(effective_passage_budget, total_candidate_budget)`` with passage-first priority.

    ``max_cand_chars == 0`` disables truncation; when ``passage_budget`` is provided it must be
    ``>= 1`` so callers cannot accidentally bypass ``max_cand_chars`` via ``passage_budget=0``.
    """
    eff_max = _validate_non_bool_int("max_cand_chars", max_cand_chars, min_value=0)
    if passage_budget is None:
        return eff_max, eff_max
    eff_passage = _validate_non_bool_int("passage_budget", passage_budget, min_value=1)
    total_budget = max(eff_max, eff_passage) if eff_max > 0 else 0
    return eff_passage, total_budget


def _normalize_header_key(header: str) -> str:
    return " ".join(header.split())


def _cap_choice_label(doc_label: str, total_budget: int) -> str:
    norm = _normalize_header_key(doc_label)
    if not norm or total_budget <= 0:
        return norm
    lbl_cap = min(_DEFAULT_CHOICE_LABEL_CAP, max(24, total_budget // 4))
    if len(norm) > lbl_cap:
        return norm[:lbl_cap].strip()
    return norm


def _cap_choice_header(header: str, total_budget: int) -> str:
    norm = _normalize_header_key(header)
    if not norm or total_budget <= 0:
        return norm
    hdr_cap = min(_DEFAULT_CHOICE_HEADER_CAP, max(24, total_budget // 4))
    if len(norm) > hdr_cap:
        return norm[:hdr_cap].strip()
    return norm


def _extract_rerank_candidate_fields(
    candidate: Mapping[str, Any],
) -> tuple[str, str, str, str, str]:
    doc_label = _normalize_header_key(
        str(candidate.get("label") or candidate.get("doc_id") or candidate.get("id") or "")
    )
    header = str(candidate.get("header") or "").strip()
    prev_ctx = str(candidate.get("prev_text") or "").strip()
    next_ctx = str(candidate.get("next_text") or "").strip()
    passage = str(candidate.get("definition") or candidate.get("text") or "").strip()
    return doc_label, header, prev_ctx, next_ctx, passage


def _fit_choice_neighbor_context(
    prev_ctx: str,
    next_ctx: str,
    *,
    slack: int,
    total_budget: int,
) -> tuple[str, str]:
    """Allocate optional surrounding context strictly from post-passage ``slack``."""
    if not prev_ctx and not next_ctx:
        return "", ""
    if total_budget <= 0:
        return prev_ctx, next_ctx
    if slack <= 0:
        return "", ""

    nbr_cap = min(_DEFAULT_CHOICE_NEIGHBOR_CAP, max(24, total_budget // 6))
    prev_clipped = len(prev_ctx) > nbr_cap
    next_clipped = len(next_ctx) > nbr_cap
    prev_c = prev_ctx[-nbr_cap:].strip() if prev_clipped else prev_ctx
    next_c = next_ctx[:nbr_cap].strip() if next_clipped else next_ctx

    def _trim_one(text: str, was_clipped: bool, avail: int, *, from_tail: bool) -> str:
        if not text or avail <= 0:
            return ""
        if len(text) <= avail:
            if was_clipped and len(text) < _MIN_TRUNCATED_NEIGHBOR_CHARS:
                return ""
            return text
        if avail < _MIN_TRUNCATED_NEIGHBOR_CHARS:
            return ""
        trimmed = (text[-avail:] if from_tail else text[:avail]).strip()
        if len(trimmed) < _MIN_TRUNCATED_NEIGHBOR_CHARS:
            return ""
        return trimmed

    # Overhead of "\nBefore: " (9 chars) and "\nAfter: " (8 chars).
    if prev_c and next_c:
        need_p = len(prev_c) + 9
        need_n = len(next_c) + 8
        if need_p + need_n <= slack:
            return (
                _trim_one(prev_c, prev_clipped, len(prev_c), from_tail=True),
                _trim_one(next_c, next_clipped, len(next_c), from_tail=False),
            )
        half = slack // 2
        if need_p <= half:
            alloc_p = need_p
            alloc_n = slack - alloc_p
        elif need_n <= slack - half:
            alloc_n = need_n
            alloc_p = slack - alloc_n
        else:
            alloc_p = half
            alloc_n = slack - half
        prev_out = _trim_one(prev_c, prev_clipped, alloc_p - 9, from_tail=True)
        next_out = _trim_one(next_c, next_clipped, alloc_n - 8, from_tail=False)
        if prev_out and next_out:
            return prev_out, next_out
        if prev_out:
            return _trim_one(prev_c, prev_clipped, slack - 9, from_tail=True), ""
        if next_out:
            return "", _trim_one(next_c, next_clipped, slack - 8, from_tail=False)
        # Neither fit in a 2-way split: try fitting one neighbor cleanly with the full slack.
        solo_prev = _trim_one(prev_c, prev_clipped, slack - 9, from_tail=True)
        if solo_prev:
            return solo_prev, ""
        solo_next = _trim_one(next_c, next_clipped, slack - 8, from_tail=False)
        return "", solo_next
    if prev_c:
        return _trim_one(prev_c, prev_clipped, slack - 9, from_tail=True), ""
    return "", _trim_one(next_c, next_clipped, slack - 8, from_tail=False)


def _format_rerank_candidate_text(
    candidate: str | Mapping[str, Any],
    *,
    max_cand_chars: int,
    passage_budget: int | None = None,
    shared_doc_id: str | None = None,
    shared_doc_has_label: bool = False,
) -> str:
    """Format a choice candidate with passage-first budgeting so metadata never truncates the passage."""
    eff_passage_budget, total_budget = _resolve_choice_char_budgets(max_cand_chars, passage_budget)

    if isinstance(candidate, Mapping):
        raw_doc_label, raw_header, prev_ctx, next_ctx, passage = _extract_rerank_candidate_fields(candidate)
        doc_label = _cap_choice_label(raw_doc_label, total_budget)
        if eff_passage_budget > 0:
            passage = truncate_balanced(passage, eff_passage_budget)

        if shared_doc_id is not None:
            doc_line = (
                f"Document Ref: [{shared_doc_id}]"
                if (shared_doc_has_label or not doc_label)
                else f"Document: {doc_label} (Header Ref: [{shared_doc_id}])"
            )
            header_line = ""
        else:
            doc_line = f"Document: {doc_label}" if doc_label else ""
            disp_header = _cap_choice_header(raw_header, total_budget) if raw_header else ""
            header_line = (
                f"Header: {disp_header}"
                if (disp_header and not _normalize_header_key(passage).startswith(disp_header))
                else ""
            )

        body_text = passage if passage else "(empty candidate)"
        used = (
            len(body_text)
            + (len(doc_line) + 1 if doc_line else 0)
            + (len(header_line) + 1 if header_line else 0)
        )
        slack = (total_budget - used) if total_budget > 0 else 0
        prev_out, next_out = _fit_choice_neighbor_context(
            prev_ctx,
            next_ctx,
            slack=slack,
            total_budget=total_budget,
        )

        parts: list[str] = []
        if doc_line:
            parts.append(doc_line)
        if header_line:
            parts.append(header_line)
        if prev_out:
            parts.append(f"Before: {prev_out}")
        parts.append(body_text)
        if next_out:
            parts.append(f"After: {next_out}")
        return "\n".join(parts)

    body = truncate_balanced(str(candidate or "").strip(), eff_passage_budget)
    return body if body else "(empty candidate)"


def format_rerank_choice_prompt(
    query: str,
    candidates: Sequence[str | Mapping[str, Any]],
    *,
    include_none: bool = True,
    max_query_chars: int = 800,
    max_cand_chars: int = DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS,
    passage_budget: int | None = None,
    dedup_headers: bool = True,
    rubric: str | None = None,
) -> str:
    """Format a 1-pass listwise choice reranking prompt with uppercase ``A..H`` (+ optional ``None``).

    Uses a prompt-first shared-prefix layout: any shared ``rubric`` is placed strictly
    before the varying ``[User Query]`` and candidate blocks so ``PrefixTree`` achieves
    real prefix reuse across batched queries. Uppercase single-letter labels ``A..H`` (and
    the next uppercase letter e.g. ``I`` when ``include_none=True``) are enforced per
    ``fs-mh9c`` Part C / Dead End #47 to avoid symbol drops and digit tokenization splits.

    Per ``fs-e6tn`` Part B1, document headers shared across ``>= 2`` mapping candidates are
    hoisted once into a compact ``[Document Headers]`` table referenced by collision-free
    compact IDs (``Document Ref: [D1]``, ``[D2]``, ...), and primary passages receive first
    priority up to ``passage_budget`` (``>= 1`` if specified, else ``max_cand_chars = 1200``;
    ``max_cand_chars=0`` disables truncation) with optional ``prev_text`` / ``next_text``
    shed strictly before any passage truncation.
    """
    if isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be a sequence of 2..8 passages, not str/bytes")
    eff_query_chars = _validate_non_bool_int("max_query_chars", max_query_chars, min_value=0)
    eff_passage_budget, total_budget = _resolve_choice_char_budgets(max_cand_chars, passage_budget)
    cand_labels, none_label = _rerank_choice_labels(len(candidates), include_none=include_none)
    q_txt = truncate_balanced(str(query or "").strip(), eff_query_chars)

    header_entries: list[str] = []
    shared_meta_by_key: dict[str, tuple[str, bool]] = {}
    cand_header_keys: list[str | None] = [None] * len(candidates)

    if dedup_headers:
        hdr_need_counts: dict[str, int] = {}
        hdr_labels: dict[str, set[str]] = {}
        ordered_keys: list[str] = []
        used_labels_cf: set[str] = set()

        for idx, cand in enumerate(candidates):
            if not isinstance(cand, Mapping):
                continue
            raw_doc_label, raw_header, _prev_ctx, _next_ctx, passage = _extract_rerank_candidate_fields(cand)
            doc_label = _cap_choice_label(raw_doc_label, total_budget)
            if doc_label:
                used_labels_cf.add(doc_label.casefold())
                stripped_lbl = doc_label.strip("[]").strip()
                if stripped_lbl:
                    used_labels_cf.add(stripped_lbl.casefold())
            if not raw_header:
                continue
            eff_p = truncate_balanced(passage, eff_passage_budget) if eff_passage_budget > 0 else passage
            key = _cap_choice_header(raw_header, total_budget)
            if not key:
                continue
            cand_header_keys[idx] = key
            if key not in hdr_labels:
                ordered_keys.append(key)
            hdr_labels.setdefault(key, set()).add(doc_label)
            if not _normalize_header_key(eff_p).startswith(key):
                hdr_need_counts[key] = hdr_need_counts.get(key, 0) + 1

        next_tag_num = 1
        for key in ordered_keys:
            if hdr_need_counts.get(key, 0) < 2:
                continue
            while f"d{next_tag_num}" in used_labels_cf:
                next_tag_num += 1
            tag = f"D{next_tag_num}"
            used_labels_cf.add(tag.casefold())
            next_tag_num += 1

            raw_lbls = hdr_labels.get(key, set())
            nonempty_lbls = {lbl for lbl in raw_lbls if lbl}
            single_lbl = next(iter(nonempty_lbls)) if len(nonempty_lbls) == 1 else ""
            all_same_lbl = len(raw_lbls) == 1 and bool(single_lbl)
            shared_meta_by_key[key] = (tag, all_same_lbl)
            if all_same_lbl and not key.startswith(single_lbl):
                header_entries.append(f"[{tag}] {single_lbl}: {key}")
            else:
                header_entries.append(f"[{tag}] {key}")

    parts: list[str] = []
    rubric_txt = str(rubric).strip() if rubric is not None else ""
    if rubric_txt:
        parts.append(f"[Reranking Rubric]\n{rubric_txt}\n[/Reranking Rubric]")

    parts.append(f"[User Query]\n{q_txt}")

    if header_entries:
        parts.append("[Document Headers]\n" + "\n".join(header_entries) + "\n[/Document Headers]")

    for idx, (lbl, cand) in enumerate(zip(cand_labels, candidates, strict=True)):
        key = cand_header_keys[idx]
        shared = shared_meta_by_key.get(key) if key is not None else None
        body = _format_rerank_candidate_text(
            cand,
            max_cand_chars=max_cand_chars,
            passage_budget=passage_budget,
            shared_doc_id=shared[0] if shared is not None else None,
            shared_doc_has_label=shared[1] if shared is not None else False,
        )
        parts.append(f"[Option {lbl}]\n{body}\n[/Option {lbl}]")

    if none_label is not None:
        parts.append(f"[Option {none_label}]\n{_RERANK_CHOICE_NONE_TEXT}\n[/Option {none_label}]")
        joined = ", ".join(cand_labels) + f", or {none_label} for None"
    else:
        joined = (
            ", ".join(cand_labels[:-1]) + f", or {cand_labels[-1]}"
            if len(cand_labels) > 2
            else f"{cand_labels[0]} or {cand_labels[1]}"
        )

    parts.append(
        f"Which single option ({joined}) best answers the query? Reply with one uppercase letter."
    )
    return "\n\n".join(parts)


def _resolve_genrm_prefix_tree(
    *,
    prefix_tree: PrefixTree | None,
    prefix_cache_mb: int | Literal["auto"] | None,
    prefix_chunk_tokens: int,
    prefix_admission_min_hits: int,
) -> tuple[PrefixTree | None, bool]:
    """Resolve an explicit or auto-budgeted ``PrefixTree`` without creating one when disabled."""
    if isinstance(prefix_chunk_tokens, bool) or int(prefix_chunk_tokens) <= 0:
        raise ValueError(f"prefix_chunk_tokens must be positive, got {prefix_chunk_tokens!r}")
    if isinstance(prefix_admission_min_hits, bool) or int(prefix_admission_min_hits) < 1:
        raise ValueError(f"prefix_admission_min_hits must be >= 1, got {prefix_admission_min_hits!r}")
    if isinstance(prefix_cache_mb, bool):
        raise ValueError(f"prefix_cache_mb must be None, 'auto', or non-negative int, got {prefix_cache_mb!r}")

    chunk_tokens = int(prefix_chunk_tokens)
    min_hits = int(prefix_admission_min_hits)
    if prefix_tree is not None:
        return prefix_tree, False
    if prefix_cache_mb is None:
        return None, False

    if isinstance(prefix_cache_mb, str):
        norm = prefix_cache_mb.strip().lower()
        if norm == "auto":
            from fast_shared.hw_check import host_phys_memory_bytes

            budget = recommended_prefix_budget_bytes(host_phys_memory_bytes(default=24 * (1 << 30)))
            return (
                PrefixTree(
                    chunk_tokens=chunk_tokens,
                    byte_budget=budget,
                    admission_min_hits=min_hits,
                ),
                True,
            )
        try:
            mb = int(norm)
        except ValueError as exc:
            raise ValueError(
                f"prefix_cache_mb must be None, 'auto', or non-negative int, got {prefix_cache_mb!r}"
            ) from exc
    else:
        mb = int(prefix_cache_mb)

    if mb < 0:
        raise ValueError(f"prefix_cache_mb must be >= 0 or 'auto', got {prefix_cache_mb!r}")
    if mb == 0:
        return None, False
    return (
        PrefixTree(
            chunk_tokens=chunk_tokens,
            byte_budget=mb << 20,
            admission_min_hits=min_hits,
        ),
        True,
    )


def _is_kv_cache_layer(entry: Any) -> bool:
    return callable(getattr(entry, "extract_chunk_payload", None)) or hasattr(entry, "keys")


def _is_gdn_cache_layer(entry: Any) -> bool:
    return hasattr(entry, "conv_state") and hasattr(entry, "rec_state")


def _is_dtype_metadata_obj(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__.lower().endswith("dtype") and str(getattr(cls, "__module__", "")).startswith(
        ("mlx", "numpy")
    )


def _extract_kv_chunk(mx: Any, entry: Any, c_start: int, c_end: int) -> tuple[Any, ...]:
    extract_fn = getattr(entry, "extract_chunk_payload", None)
    if callable(extract_fn):
        return tuple(extract_fn(c_start, c_end))
    k_sl = mx.contiguous(entry.keys[:, :, c_start:c_end, :])
    v_sl = mx.contiguous(entry.values[:, :, c_start:c_end, :])
    mx.eval(k_sl, v_sl)  # guard: allow-eval
    return (k_sl, v_sl)


def _restore_kv_chunks(mx: Any, entry: Any, layer_chunks: Sequence[tuple[Any, ...]], pos: int) -> None:
    if not layer_chunks:
        return
    append_fn = getattr(entry, "append_chunk_payloads", None)
    if callable(append_fn):
        group: list[tuple[Any, ...]] = []
        group_sig: Any = None
        for ch in layer_chunks:
            if len(ch) == 7 and isinstance(ch[0], (bytes, str)):
                mode_tag = ch[0].decode("ascii") if isinstance(ch[0], bytes) else str(ch[0])
                sig: Any = (7, mode_tag)
            else:
                sig = (len(ch), None)
            if group and sig != group_sig:
                append_fn(group)
                group = [ch]
                group_sig = sig
            else:
                group.append(ch)
                group_sig = sig
        if group:
            append_fn(group)
        return
    entry.keys = mx.concatenate([ch[0] for ch in layer_chunks], axis=2)
    entry.values = mx.concatenate([ch[1] for ch in layer_chunks], axis=2)
    entry.offset = int(pos)


def _snapshot_gdn_layers(
    mx: Any,
    gdn_layers: Sequence[Any],
    *,
    compress_int8: bool,
) -> tuple[tuple[Any, ...], tuple[Any, ...], list[Any], list[tuple[Any, Any]]]:
    conv_list: list[Any] = []
    rec_list: list[Any] = []
    eval_tensors: list[Any] = []
    pending_updates: list[tuple[Any, Any]] = []
    q_fn: Any = None
    dq_fn: Any = None

    for entry in gdn_layers:
        cv = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
        if cv is not None:
            eval_tensors.append(cv)
        conv_list.append(cv)

        state_mode = getattr(entry, "state_mode", None)
        rec_codes = getattr(entry, "rec_codes", None)
        rec_scales = getattr(entry, "rec_scales", None)
        if compress_int8 and state_mode == "int8_blk32" and rec_codes is not None and rec_scales is not None:
            q_c = mx.contiguous(rec_codes)
            s_c = mx.contiguous(rec_scales)
            eval_tensors.extend((q_c, s_c))
            rec_list.append((q_c, s_c, mx.float32))
            continue

        rs = entry.rec_state
        if rs is None:
            rec_list.append(None)
            continue

        if (
            compress_int8
            and isinstance(getattr(mx, "array", None), type)
            and isinstance(rs, mx.array)
            and rs.ndim >= 1
            and int(rs.shape[-1]) >= 32
            and int(rs.shape[-1]) % 32 == 0
        ):
            if q_fn is None or dq_fn is None:
                from fast_shared.prefix_tree import (
                    dequantize_gdn_state_block32,
                    quantize_gdn_state_block32,
                )

                q_fn = quantize_gdn_state_block32
                dq_fn = dequantize_gdn_state_block32
            q_c, s_c = q_fn(rs)
            dq_rs = dq_fn(q_c, s_c, out_dtype=rs.dtype)
            dt_meta = rs.dtype if _is_dtype_metadata_obj(rs.dtype) else None
            eval_tensors.extend((q_c, s_c, dq_rs))
            pending_updates.append((entry, dq_rs))
            rec_list.append((q_c, s_c, dt_meta))
        else:
            rc = mx.contiguous(rs)
            eval_tensors.append(rc)
            rec_list.append(rc)

    return tuple(conv_list), tuple(rec_list), eval_tensors, pending_updates


def _restore_cache_from_prefix_match(mx: Any, cache: Sequence[Any], match: Any) -> None:
    pos = int(match.reused_tokens)
    kv_layers = [entry for entry in cache if _is_kv_cache_layer(entry)]
    gdn_layers = [entry for entry in cache if _is_gdn_cache_layer(entry)]
    if kv_layers and match.chunks:
        for kv_idx, entry in enumerate(kv_layers):
            _restore_kv_chunks(mx, entry, [ch[kv_idx] for ch in match.chunks], pos)
    if gdn_layers and match.snapshot is not None:
        conv_snaps, rec_snaps = match.snapshot
        dq_fn: Any = None
        for gdn_i, entry in enumerate(gdn_layers):
            entry.conv_state = conv_snaps[gdn_i]
            rs_entry = rec_snaps[gdn_i]
            if rs_entry is None:
                entry.rec_state = None
            elif isinstance(rs_entry, tuple) and len(rs_entry) == 3:
                codes, scales, orig_dt = rs_entry
                if getattr(entry, "state_mode", None) == "int8_blk32":
                    entry.rec_state = (codes, scales)
                else:
                    if dq_fn is None:
                        from fast_shared.prefix_tree import dequantize_gdn_state_block32

                        dq_fn = dequantize_gdn_state_block32
                    target_dt = (
                        orig_dt
                        if orig_dt is not None
                        else (mx.bfloat16 if getattr(entry, "state_mode", None) == "bf16" else mx.float32)
                    )
                    entry.rec_state = dq_fn(codes, scales, out_dtype=target_dt)
            else:
                entry.rec_state = rs_entry


def _forward_seq_chunked(engine: Any, mx: Any, cache: Any, tokens: Sequence[int]) -> Any:
    n_tok = len(tokens)
    if n_tok <= _PREFILL_CHUNK_TOKENS:
        return engine.model.forward_hidden(
            mx.array([tokens], dtype=mx.int32),
            cache,
            valid_token_scale=None,
            valid_lengths=None,
            attn_mask="causal",
            rope_trig=None,
        )
    last_h: Any = None
    for c0 in range(0, n_tok, _PREFILL_CHUNK_TOKENS):
        c1 = min(n_tok, c0 + _PREFILL_CHUNK_TOKENS)
        last_h = engine.model.forward_hidden(
            mx.array([tokens[c0:c1]], dtype=mx.int32),
            cache,
            valid_token_scale=None,
            valid_lengths=None,
            attn_mask="causal",
            rope_trig=None,
        )
        mx.eval(last_h)  # guard: allow-eval
    return last_h


def _prefill_single_with_prefix_tree(
    engine: Any,
    mx: Any,
    cache: Sequence[Any],
    seq: Sequence[int],
    *,
    prefix_tree: Any,
    compress_gdn_prefix_int8: bool,
    prefix_profile: str,
) -> Any:
    """Run B=1 prefix-tree prefill leaving >= 1 trailing token so `last_hidden` stays valid."""
    s_len = len(seq)
    chunk_sz = int(prefix_tree.chunk_tokens)
    if s_len < chunk_sz + 1:
        h_short = _forward_seq_chunked(engine, mx, cache, seq)
        return h_short[:, -1, :]

    full_end = ((s_len - 1) // chunk_sz) * chunk_sz
    match = prefix_tree.match(seq, limit=s_len - 1, needs_snapshot=True)
    pos = int(match.reused_tokens)
    parent_key = match.keys[-1] if match.keys else None
    depth = len(match.keys)
    prof_norm = str(prefix_profile).strip().lower()
    prof_writes_allowed = prof_norm not in ("off", "never", "disabled", "none")

    if pos > 0:
        _restore_cache_from_prefix_match(mx, cache, match)
        prefix_tree.record(match, restored=True)
        should_write = (
            prof_writes_allowed
            and bool(prefix_tree.should_write_snapshots(prefix_profile))
            and (pos < full_end)
        )
    else:
        if not prof_writes_allowed:
            admitted = False
        else:
            admit_fn = getattr(prefix_tree, "admit_prefix", None)
            admitted = (
                bool(admit_fn(seq, profile=prefix_profile, sightings=1))
                if callable(admit_fn)
                else bool(prefix_tree.should_write_snapshots(prefix_profile))
            )
        prefix_tree.record(
            match,
            restored=False,
            count_for_circuit_breaker=(
                admitted
                or prefix_tree.circuit_breaker_open
                or getattr(prefix_tree, "admission_min_hits", 1) <= 1
            ),
        )
        should_write = admitted

    if should_write and pos < full_end:
        kv_layers = [entry for entry in cache if _is_kv_cache_layer(entry)]
        gdn_layers = [entry for entry in cache if _is_gdn_cache_layer(entry)]
        snap_positions = set(
            snapshot_boundaries(
                pos,
                full_end,
                chunk_tokens=chunk_sz,
                snapshot_stride=1,
                include_deepest=True,
            )
        )
        pending_unsnapshotted: list[str] = []
        for c_start in range(pos, full_end, chunk_sz):
            c_end = c_start + chunk_sz
            chunk_toks = seq[c_start:c_end]
            h_c = _forward_seq_chunked(engine, mx, cache, chunk_toks)
            kv_payload = tuple(_extract_kv_chunk(mx, entry, c_start, c_end) for entry in kv_layers)
            want_snap = c_end in snap_positions
            eval_tensors: list[Any] = [h_c]
            if want_snap and gdn_layers:
                conv_snap, rec_snap, gdn_eval, pending_updates = _snapshot_gdn_layers(
                    mx, gdn_layers, compress_int8=compress_gdn_prefix_int8
                )
                eval_tensors.extend(gdn_eval)
                snap_obj: Any = (conv_snap, rec_snap)
            elif want_snap:
                snap_obj = ((), ())
                pending_updates = []
            else:
                snap_obj = None
                pending_updates = []

            mx.eval(*eval_tensors)  # guard: allow-eval
            new_key = prefix_tree.insert(
                parent=parent_key,
                tokens=chunk_toks,
                depth=depth + 1,
                chunk=kv_payload,
            )
            if new_key is None:
                if pending_unsnapshotted:
                    rollback_fn = getattr(prefix_tree, "rollback_keys", None)
                    if callable(rollback_fn):
                        rollback_fn(pending_unsnapshotted)
                    pending_unsnapshotted.clear()
                pos = c_end
                break
            already_snapped = bool(prefix_tree.has_snapshot(new_key))
            if not already_snapped:
                pending_unsnapshotted.append(new_key)
            if want_snap:
                if not already_snapped:
                    attached = prefix_tree.attach_snapshot(
                        new_key, snap_obj, keeping_chain_to=new_key
                    )
                    if not attached:
                        rollback_fn = getattr(prefix_tree, "rollback_keys", None)
                        if callable(rollback_fn):
                            rollback_fn(pending_unsnapshotted)
                        pending_unsnapshotted.clear()
                        pos = c_end
                        break
                    pending_unsnapshotted.clear()
                for entry, dq_val in pending_updates:
                    entry.rec_state = dq_val
            parent_key = new_key
            depth += 1
            pos = c_end

    tail = seq[pos:]
    h_tail = _forward_seq_chunked(engine, mx, cache, tail)
    return h_tail[:, -1, :]


def _try_slice_model_candidate_logits(
    model: Any,
    mx: Any,
    h_3d: Any,
    cand_mx: Any,
    *,
    precision: Literal["native", "fp32"],
    use_full_vocab: bool,
) -> Any | None:
    """Slice only the `K` candidate rows of a recognized standard `lm_head` / tied `embed_tokens`.

    Returns `None` for mock MLX arrays, unrecognized custom/wrapped heads, or ambiguous full-vocab
    remapped layouts so `_project_candidate_logits` falls back safely to `model.project_logits`.
    """
    if not hasattr(mx, "quantized_matmul") or not hasattr(mx, "addmm"):
        return None
    arr_cls = getattr(mx, "array", None)
    if not isinstance(arr_cls, type) or not isinstance(h_3d, arr_cls):
        return None

    proj: Any = None
    if use_full_vocab:
        cold = getattr(model, "_cold_lm_head", None)
        full_head = getattr(model, "_full_lm_head", None)
        cfg = getattr(model, "cfg", None)
        if cold is not None:
            proj = cold
        elif full_head is not None:
            proj = full_head
        elif getattr(model, "vocab_remap", None) is not None and bool(
            getattr(cfg, "tie_word_embeddings", getattr(model, "tie_word_embeddings", False))
        ):
            proj = getattr(model, "embed_tokens", None)
        else:
            return None
    else:
        lm_head = getattr(model, "lm_head", None)
        proj = lm_head if lm_head is not None else getattr(model, "embed_tokens", None)

    if proj is None:
        return None

    softcap = getattr(model, "final_logit_softcapping", None)
    if softcap is None:
        softcap = getattr(model, "softcap", None)
    if softcap is None:
        cfg = getattr(model, "cfg", None)
        if cfg is not None:
            softcap = getattr(cfg, "final_logit_softcapping", None)

    from fast_shared.chunked_head import project_candidate_head_rows

    return project_candidate_head_rows(
        proj,
        h_3d,
        cand_mx,
        precision=precision,
        softcap=softcap,
    )


def _project_candidate_logits(
    engine: Any,
    mx: Any,
    cur_h: Any,
    cand_mx: Any,
    *,
    fp32_candidate_head: bool,
    use_full_vocab: bool,
) -> tuple[Any, Any]:
    model = engine.model
    precision: Literal["native", "fp32"] = "fp32" if fp32_candidate_head else "native"
    logits_2d = None

    if fp32_candidate_head:
        cand_fp32 = getattr(model, "project_candidate_logits_fp32", None)
        if callable(cand_fp32):
            sub_logits = cand_fp32(cur_h[:, None, :], cand_mx, full_vocab=use_full_vocab)[:, 0, :]
            return logits_2d, sub_logits

    cand_proj = getattr(model, "project_candidate_logits", None)
    if callable(cand_proj):
        sub_logits = cand_proj(
            cur_h[:, None, :],
            cand_mx,
            precision=precision,
            full_vocab=use_full_vocab,
        )[:, 0, :].astype(mx.float32)  # guard: allow-fp32
        return logits_2d, sub_logits

    sliced = _try_slice_model_candidate_logits(
        model,
        mx,
        cur_h[:, None, :],
        cand_mx,
        precision=precision,
        use_full_vocab=use_full_vocab,
    )
    if sliced is not None:
        return logits_2d, sliced[:, 0, :].astype(mx.float32)  # guard: allow-fp32

    if use_full_vocab:
        logits_2d = model.project_logits(cur_h[:, None, :], full_vocab=True)[:, 0, :]
    else:
        logits_2d = model.project_logits(cur_h[:, None, :])[:, 0, :]
    sub_logits = mx.take(logits_2d, cand_mx, axis=-1).astype(mx.float32)  # guard: allow-fp32
    return logits_2d, sub_logits


def score_next_token_logprobs_mlx(
    engine: Any,
    prompt_id_seqs: Sequence[Sequence[int]],
    candidate_groups: Sequence[Sequence[int]],
    *,
    batch_size: int = 8,
    gdn_state_mode: str | None = None,
    pin_singleton_bf16: bool = False,
    fp32_candidate_head: bool = False,
    prefix_tree: PrefixTree | None = None,
    compress_gdn_prefix_int8: bool = False,
    prefix_profile: str = "auto",
    audit_mode: Literal["rk3_deep_faithfulness"] | None = None,
    _observations: list[_PrefillObservation] | None = None,
) -> list[list[float]]:
    """Run batched prefill-only forward passes on ``FastQwen3Engine`` and return option probabilities."""
    eff_audit_mode = _validate_audit_mode(audit_mode)
    if eff_audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS and len(candidate_groups) != 2:
        raise ValueError(
            f"audit_mode='rk3_deep_faithfulness' supports only binary (2-option) faithfulness "
            f"audits, got {len(candidate_groups)} candidate_groups (fs-6p4x / fs-qybv). "
            "Use default audit_mode=None."
        )
    if not prompt_id_seqs:
        return []
    n_groups = len(candidate_groups)
    if n_groups == 0:
        return [[] for _ in prompt_id_seqs]

    import mlx.core as mx

    n = len(prompt_id_seqs)
    pad_id = int(engine.tokenizer.eos_token_id)
    vocab_remap = getattr(engine.model, "vocab_remap", None)
    old_to_new = vocab_remap.old_to_new if vocab_remap is not None else None
    use_full_vocab = False
    if old_to_new is not None:
        has_unmapped = any(
            int(old_to_new[int(tid)]) < 0
            for grp in candidate_groups
            for tid in grp
        )
        if has_unmapped and bool(getattr(engine.model, "has_full_vocab_fallback", False)):
            use_full_vocab = True

    mapped_groups: list[list[int]] = []
    flat_cand_ids: list[int] = []
    for grp in candidate_groups:
        m_grp: list[int] = []
        for tid in grp:
            idx = int(tid) if (old_to_new is None or use_full_vocab) else int(old_to_new[int(tid)])
            if idx >= 0:
                m_grp.append(idx)
                flat_cand_ids.append(idx)
        mapped_groups.append(m_grp)

    uniq_cands = sorted(set(flat_cand_ids))
    if not uniq_cands:
        return [[1.0 / float(n_groups)] * n_groups for _ in range(n)]

    cand_pos_map = {cid: i for i, cid in enumerate(uniq_cands)}
    local_groups = [[cand_pos_map[cid] for cid in grp] for grp in mapped_groups]
    cand_mx = mx.array(uniq_cands, dtype=mx.int32)

    results: list[list[float]] = [[1.0 / float(n_groups)] * n_groups for _ in range(n)]
    read_mpp = getattr(engine.model, "mpp_linear_stats", None) if _observations is not None else None
    state_arg = {"gdn_state_mode": gdn_state_mode} if gdn_state_mode is not None else {}

    if eff_audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
        rk3_fn = getattr(engine.model, "forward_hidden_stateless_rk3", None)
        if not callable(rk3_fn):
            raise TypeError(
                "audit_mode='rk3_deep_faithfulness' requires a model implementing "
                "forward_hidden_stateless_rk3() (FastQwen3Model)."
            )
        if prefix_tree is not None:
            _warn_user(
                "audit_mode='rk3_deep_faithfulness' executes stateless FlashSDPA RK3 passes "
                "and bypasses prefix_tree KV caching."
            )
        start_l = int(RK3_DEEP_FAITHFULNESS_CONFIG["start_layer"])
        end_l = int(RK3_DEEP_FAITHFULNESS_CONFIG["end_layer"])
        k_steps = int(RK3_DEEP_FAITHFULNESS_CONFIG["k_steps"])
        beta_v = float(RK3_DEEP_FAITHFULNESS_CONFIG["beta"])
        with engine._lock:
            for orig_i in range(n):
                raw_seq = list(prompt_id_seqs[orig_i])
                seq = raw_seq if raw_seq else [pad_id]
                s_len = len(seq)
                mpp_before = read_mpp() if callable(read_mpp) else None
                inp = mx.array([seq], dtype=mx.int32)
                h_last = rk3_fn(
                    inp,
                    start_layer=start_l,
                    end_layer=end_l,
                    k_steps=k_steps,
                    beta=beta_v,
                    keep_from_col=s_len - 1,
                    exact_order=False,
                )
                cur_h = h_last[:, 0, :]
                logits_2d, sub_logits = _project_candidate_logits(
                    engine,
                    mx,
                    cur_h,
                    cand_mx,
                    fp32_candidate_head=fp32_candidate_head,
                    use_full_vocab=use_full_vocab,
                )
                mx.eval(sub_logits)  # guard: allow-eval
                if _observations is not None and mpp_before is not None:
                    pf_mode = _prefill_mode_from_mpp(mpp_before, read_mpp())
                    modes_rk3 = ("fp32", "stateless", pf_mode) if pf_mode is not None else None
                    _observations[orig_i] = _PrefillObservation(
                        len(prompt_id_seqs[orig_i]), 1, modes_rk3, False
                    )
                sub_np = np.asarray(sub_logits, dtype=np.float64)
                results[orig_i] = logsumexp_group_probs(sub_np[0], local_groups)

                del inp, h_last, cur_h, logits_2d, sub_logits
                if orig_i + 1 < n and (orig_i + 1) % 8 == 0 and hasattr(mx, "clear_cache"):
                    mx.clear_cache()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return results

    if prefix_tree is not None and int(getattr(prefix_tree, "byte_budget", 0)) > 0 and int(getattr(prefix_tree, "chunk_tokens", 0)) > 0:
        chunk_sz = int(prefix_tree.chunk_tokens)
        get_cache_mem = getattr(mx, "get_cache_memory", None)
        with engine._lock:
            for orig_i in range(n):
                raw_seq = list(prompt_id_seqs[orig_i])
                seq = raw_seq if raw_seq else [pad_id]
                s_len = len(seq)
                kv_alloc = max(256, chunk_sz, s_len + 8)
                use_kvi8 = False if pin_singleton_bf16 else engine._resolve_kv_i8(1, s_len + 8)
                cache = engine.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, batch_size=1, **state_arg)
                mpp_before = read_mpp() if callable(read_mpp) else None
                use_gdn_metal = mpp_before is not None and os.environ.get(
                    "FAST_QWEN3_USE_GDN_METAL", "",
                ).strip().lower() in {"1", "true", "yes", "on"}

                cur_h = _prefill_single_with_prefix_tree(
                    engine,
                    mx,
                    cache,
                    seq,
                    prefix_tree=prefix_tree,
                    compress_gdn_prefix_int8=bool(compress_gdn_prefix_int8),
                    prefix_profile=prefix_profile,
                )
                logits_2d, sub_logits = _project_candidate_logits(
                    engine,
                    mx,
                    cur_h,
                    cand_mx,
                    fp32_candidate_head=fp32_candidate_head,
                    use_full_vocab=use_full_vocab,
                )
                mx.eval(sub_logits)  # guard: allow-eval
                if _observations is not None and mpp_before is not None:
                    modes = _prefill_modes(cache, mpp_before, read_mpp())
                    _observations[orig_i] = _PrefillObservation(len(prompt_id_seqs[orig_i]), 1, modes, use_gdn_metal)
                sub_np = np.asarray(sub_logits, dtype=np.float64)
                results[orig_i] = logsumexp_group_probs(sub_np[0], local_groups)

                del cache, cur_h, logits_2d, sub_logits
                if orig_i + 1 < n and hasattr(mx, "clear_cache"):
                    if callable(get_cache_mem):
                        try:
                            if int(get_cache_mem()) > (256 << 20):
                                mx.clear_cache()
                        except Exception:
                            pass
                    elif (orig_i + 1) % 8 == 0:
                        mx.clear_cache()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return results

    order = sorted(range(n), key=lambda i: len(prompt_id_seqs[i]))
    eff_bs = max(1, int(batch_size))

    with engine._lock:
        for start in range(0, n, eff_bs):
            idxs = order[start : start + eff_bs]
            seqs = [list(prompt_id_seqs[i]) for i in idxs]
            b_sz = len(seqs)
            lens = [max(1, len(s)) for s in seqs]
            seqs = [s if s else [pad_id] for s in seqs]
            min_len = min(lens)
            max_len = max(lens)
            any_ragged = any(l < max_len for l in lens)
            padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]

            kv_alloc = max(256, min(512, max_len + 8))
            use_kvi8 = False if pin_singleton_bf16 else engine._resolve_kv_i8(b_sz, max_len + 8)
            cache = engine.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, batch_size=b_sz, **state_arg)
            mpp_before = read_mpp() if callable(read_mpp) else None
            use_gdn_metal = mpp_before is not None and os.environ.get(
                "FAST_QWEN3_USE_GDN_METAL", "",
            ).strip().lower() in {"1", "true", "yes", "on"}

            if any_ragged:
                valid_2d = np.zeros((b_sz, max_len, 1), dtype=np.float32)
                for r, l in enumerate(lens):
                    valid_2d[r, :l, 0] = 1.0
                valid_scale: mx.array | None = mx.array(valid_2d, dtype=mx.bfloat16)
                valid_lens_mx: mx.array | None = mx.array(lens, dtype=mx.int32)
            else:
                valid_scale = None
                valid_lens_mx = None

            if max_len <= _PREFILL_CHUNK_TOKENS:
                inp = mx.array(padded, dtype=mx.int32)
                h = engine.model.forward_hidden(
                    inp,
                    cache,
                    valid_token_scale=valid_scale,
                    valid_lengths=valid_lens_mx,
                    attn_mask="causal",
                    rope_trig=None,
                )
                if any_ragged:
                    last_idx = mx.array([l - 1 for l in lens], dtype=mx.int32)
                    cur_h = mx.take_along_axis(h, last_idx[:, None, None], axis=1)[:, 0, :]
                else:
                    cur_h = h[:, -1, :]
            else:
                slot_h: list[mx.array | None] = [None] * b_sz
                for c0 in range(0, max_len, _PREFILL_CHUNK_TOKENS):
                    c1 = min(max_len, c0 + _PREFILL_CHUNK_TOKENS)
                    inp_c = mx.array([row[c0:c1] for row in padded], dtype=mx.int32)
                    chunk_has_pad = any_ragged and (c1 > min_len)
                    v_sc_c = valid_scale[:, c0:c1, :] if (chunk_has_pad and valid_scale is not None) else None
                    v_ln_c = (
                        mx.array([max(0, min(l - c0, c1 - c0)) for l in lens], dtype=mx.int32)
                        if chunk_has_pad
                        else None
                    )
                    ch_h = engine.model.forward_hidden(
                        inp_c,
                        cache,
                        valid_token_scale=v_sc_c,
                        valid_lengths=v_ln_c,
                        attn_mask="causal",
                        rope_trig=None,
                    )
                    mx.eval(ch_h)  # guard: allow-eval
                    for r, l in enumerate(lens):
                        pos_r = max(0, l - 1)
                        if c0 <= pos_r < c1:
                            slot_h[r] = ch_h[r, pos_r - c0, :]
                cur_h = mx.stack([slot_h[r] for r in range(b_sz)], axis=0)  # type: ignore[misc]

            logits_2d, sub_logits = _project_candidate_logits(
                engine,
                mx,
                cur_h,
                cand_mx,
                fp32_candidate_head=fp32_candidate_head,
                use_full_vocab=use_full_vocab,
            )
            mx.eval(sub_logits)  # guard: allow-eval
            if _observations is not None and mpp_before is not None:
                modes = _prefill_modes(cache, mpp_before, read_mpp())
                for i in idxs:
                    _observations[i] = _PrefillObservation(len(prompt_id_seqs[i]), b_sz, modes, use_gdn_metal)
            sub_np = np.asarray(sub_logits, dtype=np.float64)

            for r, orig_i in enumerate(idxs):
                results[orig_i] = logsumexp_group_probs(sub_np[r], local_groups)

            del cache, cur_h, logits_2d, sub_logits
            if start + eff_bs < n and hasattr(mx, "clear_cache"):
                mx.clear_cache()

    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return results


def _is_log_space_array(arr: np.ndarray) -> bool:
    """Detect log-space scores while tolerating IEEE-754 probability boundary drift."""
    has_inf = bool(np.any(np.isinf(arr)))
    finite_vals = arr[np.isfinite(arr)]
    return has_inf or bool(
        np.any(finite_vals < -_PROB_BOUNDARY_EPS)
        or np.any(finite_vals > 1.0 + _PROB_BOUNDARY_EPS)
    )


def _normalize_choice_probs(
    raw_probs: Sequence[float] | np.ndarray,
    k: int,
    *,
    raw_logits: bool = False,
    _force_mode: Literal["log", "prob"] | None = None,
) -> list[float]:
    if k <= 0:
        return []
    arr = np.asarray(raw_probs, dtype=np.float64)
    if arr.shape != (k,):
        raise ValueError(f"Expected {k} choice probabilities, got shape {arr.shape}")

    pos_inf_mask = np.isinf(arr) & (arr > 0.0)
    if np.any(pos_inf_mask):
        w = pos_inf_mask.astype(np.float64)
        return [float(x) for x in (w / float(np.sum(w))).tolist()]

    finite_mask = np.isfinite(arr)
    finite_vals = arr[finite_mask]
    # Treat negative values (logprobs/logits), -inf masks, or >1.0 scores beyond IEEE-754
    # boundary tolerance as log-space logits so negative log-probs are never clamped to 0.0.
    if _force_mode is not None:
        is_log_space = _force_mode == "log"
    else:
        is_log_space = bool(raw_logits) or _is_log_space_array(arr)
    if is_log_space:
        if not np.any(finite_mask):
            return [1.0 / float(k)] * k
        m = float(np.max(finite_vals))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            exps = np.where(finite_mask, np.exp(np.clip(arr - m, -700.0, 0.0)), 0.0)
        total = float(np.sum(exps))
        if not math.isfinite(total) or total <= 0.0:
            return [1.0 / float(k)] * k
        return [float(x / total) for x in exps.tolist()]

    clean = np.where(finite_mask, np.clip(arr, 0.0, 1.0), 0.0)
    total = float(np.sum(clean))
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / float(k)] * k
    return [float(x / total) for x in clean.tolist()]


def _validate_non_negative_threshold(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


def _validate_probability_threshold(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite probability in [0.0, 1.0], got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite probability in [0.0, 1.0], got {value!r}") from exc
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value!r}")
    return val


def _validate_positive_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return val


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 700.0)))
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def _normalize_choice_probs_with_temperature(
    raw_probs: Sequence[float] | np.ndarray,
    k: int,
    *,
    raw_logits: bool = False,
    temperature: float = 1.0,
    _force_mode: Literal["log", "prob"] | None = None,
) -> list[float]:
    temp = _validate_positive_finite_float("temperature", temperature)
    if temp == 1.0:
        return _normalize_choice_probs(raw_probs, k, raw_logits=raw_logits, _force_mode=_force_mode)
    if k <= 0:
        return []
    arr = np.asarray(raw_probs, dtype=np.float64)
    if arr.shape != (k,):
        raise ValueError(f"Expected {k} choice probabilities, got shape {arr.shape}")

    pos_inf_mask = np.isinf(arr) & (arr > 0.0)
    if np.any(pos_inf_mask):
        w = pos_inf_mask.astype(np.float64)
        return [float(x) for x in (w / float(np.sum(w))).tolist()]

    finite_mask = np.isfinite(arr)
    finite_vals = arr[finite_mask]
    if _force_mode is not None:
        is_log_space = _force_mode == "log"
    else:
        is_log_space = bool(raw_logits) or _is_log_space_array(arr)
    if is_log_space:
        if not np.any(finite_mask):
            return [1.0 / float(k)] * k
        m = float(np.max(finite_vals))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled = np.where(finite_mask, (arr - m) / temp, -np.inf)
            exps = np.where(finite_mask, np.exp(np.clip(scaled, -700.0, 0.0)), 0.0)
        total = float(np.sum(exps))
        if not math.isfinite(total) or total <= 0.0:
            return [1.0 / float(k)] * k
        return [float(x / total) for x in exps.tolist()]

    base_p = np.asarray(
        _normalize_choice_probs(arr, k, raw_logits=False, _force_mode="prob"), dtype=np.float64
    )
    pos_mask = base_p > 0.0
    if not np.any(pos_mask):
        return [1.0 / float(k)] * k
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        log_p = np.where(pos_mask, np.log(np.where(pos_mask, base_p, 1.0)), -np.inf)
        m = float(np.max(log_p[pos_mask]))
        scaled = np.where(pos_mask, (log_p - m) / temp, -np.inf)
        exps = np.where(pos_mask, np.exp(np.clip(scaled, -700.0, 0.0)), 0.0)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / float(k)] * k
    return [float(x / total) for x in exps.tolist()]


def _empty_candidates_none_abstention(
    abstain_none_tau: float | None,
) -> GenRMNoGoldAbstention:
    """Return canonical empty-candidate abstention (certain None regardless of Platt offset)."""
    empty_log_odds = math.log((1.0 - 1e-12) / 1e-12)
    abstain = abstain_none_tau is not None
    return GenRMNoGoldAbstention(
        none_prob=1.0,
        none_vs_top1_prob=1.0,
        none_log_odds=empty_log_odds,
        top1_vs_none_margin=-1.0,
        abstain=abstain,
        abstain_reason="high_none_prob" if abstain else None,
    )


def _finalize_none_abstention(
    p_none_base: float,
    p_top1: float,
    *,
    platt_a: float,
    platt_b: float,
    abstain_none_tau: float | None,
) -> GenRMNoGoldAbstention:
    p_none_clean = float(min(1.0, max(0.0, p_none_base)))
    p_top1_clean = float(min(1.0, max(0.0, p_top1)))
    p_clamped = min(1.0 - 1e-12, max(1e-12, p_none_clean))
    raw_log_odds = math.log(p_clamped / (1.0 - p_clamped))

    if platt_a == 1.0 and platt_b == 0.0:
        cal_log_odds = raw_log_odds
        cal_none_prob = p_none_clean
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            raw_cal = np.float64(platt_a) * np.float64(raw_log_odds) + np.float64(platt_b)
        raw_cal_f = float(raw_cal)
        if math.isnan(raw_cal_f):
            cal_log_odds = 0.0
        else:
            cal_log_odds = float(max(-_MAX_ABS_LOG_ODDS, min(_MAX_ABS_LOG_ODDS, raw_cal_f)))
        cal_none_prob = _stable_sigmoid(cal_log_odds)

    pair_sum = p_none_clean + p_top1_clean
    none_vs_top1 = (p_none_clean / pair_sum) if pair_sum > 1e-15 else 0.5
    top1_vs_none_margin = float(p_top1_clean - p_none_clean)

    if abstain_none_tau is not None and cal_none_prob >= abstain_none_tau:
        return GenRMNoGoldAbstention(
            none_prob=cal_none_prob,
            none_vs_top1_prob=float(none_vs_top1),
            none_log_odds=float(cal_log_odds),
            top1_vs_none_margin=top1_vs_none_margin,
            abstain=True,
            abstain_reason="high_none_prob",
        )
    return GenRMNoGoldAbstention(
        none_prob=cal_none_prob,
        none_vs_top1_prob=float(none_vs_top1),
        none_log_odds=float(cal_log_odds),
        top1_vs_none_margin=top1_vs_none_margin,
        abstain=False,
        abstain_reason=None,
    )


def compute_choice_none_abstention(
    choice_values: GenRMChoiceRerankResult | Sequence[float] | np.ndarray,
    *,
    none_index: int | None = -1,
    raw_logits: bool = False,
    temperature: float = 1.0,
    platt_a: float = 1.0,
    platt_b: float = 0.0,
    abstain_none_tau: float | None = None,
    reverse_choice_values: Sequence[float] | np.ndarray | None = None,
) -> GenRMNoGoldAbstention:
    """Compute calibrated 1-pass ``P(None)`` No-Gold abstention from a choice distribution.

    Implements ``fs-e6tn`` / Dead End #22 logit-probe abstention using the built-in null-anchor
    option (``include_none=True``) from either a :class:`GenRMChoiceRerankResult` (strict
    probability mode), normalized ``(K+1)`` probabilities, or raw group logits/logsumexps.
    Supports optional multiclass temperature scaling, Platt log-odds calibration
    ``sigmoid(platt_a * logit(P_none) + platt_b)`` (applied to ``none_prob`` / ``none_log_odds``,
    while ``none_vs_top1_prob`` and ``top1_vs_none_margin`` reflect the temperature-scaled choice
    simplex), and exact two-order averaging with joint log/prob mode resolution when
    ``reverse_choice_values`` is supplied.

    Raises ``ValueError`` (fail-closed) when no null-anchor option is present (``none_index is None``
    or ``GenRMChoiceRerankResult.none_prob is None``) or calibration/input values are invalid.
    """
    eff_temp = _validate_positive_finite_float("temperature", temperature)
    eff_platt_a = _validate_finite_float("platt_a", platt_a)
    eff_platt_b = _validate_finite_float("platt_b", platt_b)
    eff_tau = _validate_probability_threshold("abstain_none_tau", abstain_none_tau)

    strict_prob_mode = False
    if isinstance(choice_values, GenRMChoiceRerankResult):
        if none_index != -1:
            raise ValueError(
                "none_index must be -1 (default) when passing a GenRMChoiceRerankResult"
            )
        if reverse_choice_values is not None:
            raise ValueError(
                "reverse_choice_values cannot be combined with a GenRMChoiceRerankResult"
            )
        if raw_logits:
            raise ValueError(
                "raw_logits=True is invalid when passing a GenRMChoiceRerankResult"
            )
        if choice_values.none_prob is None:
            raise ValueError(
                "GenRMChoiceRerankResult has no null-anchor option (none_prob is None; "
                "call rerank_passages_choice with include_none=True)"
            )
        none_val = float(choice_values.none_prob)
        if (
            not math.isfinite(none_val)
            or none_val < -_PROB_BOUNDARY_EPS
            or none_val > 1.0 + _PROB_BOUNDARY_EPS
        ):
            raise ValueError(
                f"GenRMChoiceRerankResult.none_prob must be a finite probability in [0.0, 1.0], got {none_val!r}"
            )
        if not choice_values.scores:
            return _empty_candidates_none_abstention(eff_tau)
        clamped_vals: list[float] = []
        for idx_s, raw_s in enumerate(choice_values.scores):
            s_val = float(raw_s)
            if (
                not math.isfinite(s_val)
                or s_val < -_PROB_BOUNDARY_EPS
                or s_val > 1.0 + _PROB_BOUNDARY_EPS
            ):
                raise ValueError(
                    f"GenRMChoiceRerankResult.scores[{idx_s}] must be a finite probability in [0.0, 1.0], got {raw_s!r}"
                )
            clamped_vals.append(min(1.0, max(0.0, s_val)))
        clamped_vals.append(min(1.0, max(0.0, none_val)))
        choice_values = clamped_vals
        none_index = -1
        strict_prob_mode = True

    if none_index is None:
        raise ValueError(
            "none_index cannot be None; a null-anchor option is required for P(None) abstention"
        )
    if isinstance(none_index, bool) or not isinstance(none_index, (int, np.integer)):
        raise ValueError(f"none_index must be an integer, got {none_index!r}")
    if isinstance(choice_values, (str, bytes)):
        raise ValueError("choice_values must be a 1D sequence of >= 2 option scores/logits")

    arr = np.asarray(choice_values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(
            f"choice_values must be a 1D sequence of >= 2 options (candidates + None), got shape {arr.shape}"
        )
    m = int(arr.size)
    idx_none = int(none_index) if int(none_index) >= 0 else m + int(none_index)
    if idx_none < 0 or idx_none >= m:
        raise ValueError(f"none_index={none_index} out of bounds for {m} choice options")

    rev_arr: np.ndarray | None = None
    if reverse_choice_values is not None:
        if isinstance(reverse_choice_values, (str, bytes)):
            raise ValueError("reverse_choice_values must be a 1D sequence matching choice_values")
        rev_arr = np.asarray(reverse_choice_values, dtype=np.float64)
        if rev_arr.shape != (m,):
            raise ValueError(
                f"reverse_choice_values must have shape ({m},), got {rev_arr.shape}"
            )

    if strict_prob_mode:
        joint_mode: Literal["log", "prob"] = "prob"
    elif raw_logits:
        joint_mode = "log"
    elif rev_arr is not None:
        joint_mode = (
            "log" if (_is_log_space_array(arr) or _is_log_space_array(rev_arr)) else "prob"
        )
    else:
        joint_mode = "log" if _is_log_space_array(arr) else "prob"

    fwd_probs = _normalize_choice_probs_with_temperature(
        arr, m, raw_logits=raw_logits, temperature=eff_temp, _force_mode=joint_mode
    )
    p_none_fwd = float(fwd_probs[idx_none])
    cand_fwd = [float(p) for i, p in enumerate(fwd_probs) if i != idx_none]

    if rev_arr is not None:
        rev_probs = _normalize_choice_probs_with_temperature(
            rev_arr, m, raw_logits=raw_logits, temperature=eff_temp, _force_mode=joint_mode
        )
        p_none_rev = float(rev_probs[idx_none])
        cand_rev_unflipped = [float(p) for i, p in enumerate(rev_probs) if i != idx_none]
        cand_avg = [
            0.5 * (a + b) for a, b in zip(cand_fwd, reversed(cand_rev_unflipped), strict=True)
        ]
        p_none_base = 0.5 * (p_none_fwd + p_none_rev)
        p_top1 = max(cand_avg) if cand_avg else 0.0
    else:
        p_none_base = p_none_fwd
        p_top1 = max(cand_fwd) if cand_fwd else 0.0

    return _finalize_none_abstention(
        p_none_base,
        p_top1,
        platt_a=eff_platt_a,
        platt_b=eff_platt_b,
        abstain_none_tau=eff_tau,
    )


def _parse_pairwise_item(
    idx: int,
    item: Mapping[str, Any] | tuple[str, str, str],
) -> tuple[str, str, str]:
    if isinstance(item, Mapping):
        p_txt = "" if item.get("prompt") is None else str(item.get("prompt"))
        has_pair_keys = "cand_a" in item or "cand_b" in item
        has_cands_key = "candidates" in item and item.get("candidates") is not None
        if has_pair_keys and (
            item.get("cand_a") is not None or item.get("cand_b") is not None or not has_cands_key
        ):
            if "cand_a" not in item or "cand_b" not in item:
                raise ValueError(f"Item {idx} mapping must provide both 'cand_a' and 'cand_b'")
            cand_a = "" if item["cand_a"] is None else str(item["cand_a"])
            cand_b = "" if item["cand_b"] is None else str(item["cand_b"])
            return p_txt, cand_a, cand_b
        if has_cands_key:
            raw_cands = item["candidates"]
            if isinstance(raw_cands, (str, bytes)) or not isinstance(raw_cands, Sequence):
                raise ValueError(f"Item {idx} 'candidates' must be a 2-element sequence")
            cands = ["" if c is None else str(c) for c in raw_cands]
            if len(cands) != 2:
                raise ValueError(f"Item {idx} pairwise 'candidates' must have length 2, got {len(cands)}")
            return p_txt, cands[0], cands[1]
        raise ValueError(
            f"Item {idx} mapping must provide ('cand_a', 'cand_b') or 2-element 'candidates'"
        )

    if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
        raise ValueError(
            f"Item {idx} must be a (prompt, cand_a, cand_b) tuple or mapping, got {type(item).__name__}"
        )
    return (
        "" if item[0] is None else str(item[0]),
        "" if item[1] is None else str(item[1]),
        "" if item[2] is None else str(item[2]),
    )


def _compute_abstention(
    decision_margin: float,
    pairwise_order_disagreement: float | None,
    abstain_margin_tau: float | None,
    max_order_disagreement: float | None,
) -> tuple[bool, str | None]:
    low_margin = abstain_margin_tau is not None and decision_margin < abstain_margin_tau
    high_flip = (
        max_order_disagreement is not None
        and pairwise_order_disagreement is not None
        and pairwise_order_disagreement > max_order_disagreement
    )
    if low_margin and high_flip:
        return True, "low_margin+order_disagreement"
    if low_margin:
        return True, "low_margin"
    if high_flip:
        return True, "order_disagreement"
    return False, None


def _apply_rk3_platt_binary_probs(
    probs: Sequence[float],
    platt_a: float,
    platt_b: float,
    *,
    yes_index: int = 0,
) -> list[float]:
    """Apply refitted 2-param Platt scaling to raw binary RK3 probabilities for the ``Yes`` class."""
    if len(probs) != 2:
        raise ValueError(f"Expected 2 binary probabilities for RK3 Platt calibration, got {len(probs)}")
    if yes_index not in (0, 1):
        raise ValueError(f"yes_index must be 0 or 1, got {yes_index!r}")
    raw_p = float(probs[yes_index])
    if not math.isfinite(raw_p):
        raise ValueError(f"Non-finite probability in RK3 Platt calibration: {raw_p!r}")
    p_yes = min(1.0 - 1e-12, max(1e-12, raw_p))
    raw_lo = math.log(p_yes / (1.0 - p_yes))
    cal_lo = max(-_MAX_ABS_LOG_ODDS, min(_MAX_ABS_LOG_ODDS, float(platt_a) * raw_lo + float(platt_b)))
    p_cal = _stable_sigmoid(cal_lo)
    if yes_index == 1:
        return [float(1.0 - p_cal), float(p_cal)]
    return [float(p_cal), float(1.0 - p_cal)]


def _is_rewardbench_like_text(text: str | None) -> bool:
    if not text:
        return False
    norm = str(text).lower().replace("_", "").replace("-", "").replace(" ", "")
    return "rewardbench" in norm


class GenRMScorer:
    """Reusable 1-pass prefill logprob GenRM verifier for binary faithfulness and listwise Best-of-K judging.

    Supports:
      - Injected ``FastQwen3Engine`` (or compatible ``model`` + ``tokenizer`` engine)
      - Lazy ``engine_factory`` (or default ``FastQwen3Engine`` instantiation on first call)
      - Pluggable ``logit_scorer(prompts, system_prompt, verdict_suffix, option_variants)``
        returning calibrated ``[N, K]`` probabilities or raw group logits for zero-MLX CPU testing.
      - Opt-in ``audit_mode="rk3_deep_faithfulness"`` (``fs-qybv``, default ``None``) for high-stakes
        binary RAGTruth faithfulness audits using stateless FlashSDPA ``L12..L15 K=3 beta=0.0`` RK3
        looping paired with refitted 2-parameter Platt calibration.

    With no batch size specified, raw scoring uses eight and fitted verdicts use one.
    """

    audit_mode: Literal["rk3_deep_faithfulness"] | None = None
    rk3_platt_a: float = 1.0
    rk3_platt_b: float = 0.0

    def __init__(
        self,
        engine: Any | None = None,
        *,
        engine_factory: Callable[[], Any] | None = None,
        logit_scorer: Callable[
            [Sequence[str], str | None, str, Sequence[Sequence[str]]],
            Sequence[Sequence[float]],
        ]
        | None = None,
        model_dir: str | Path | None = None,
        batch_size: int | None = None,
        local_files_only: bool = True,
        yes_variants: Sequence[str] = DEFAULT_YES_VARIANTS,
        no_variants: Sequence[str] = DEFAULT_NO_VARIANTS,
        logit_scorer_returns_logits: bool = False,
        fp32_candidate_head: bool = False,
        prefix_tree: PrefixTree | None = None,
        prefix_cache_mb: int | Literal["auto"] | None = None,
        prefix_chunk_tokens: int = _PREFILL_CHUNK_TOKENS,
        prefix_admission_min_hits: int = 2,
        compress_gdn_prefix_int8: bool = False,
        prefix_profile: str = "auto",
        audit_mode: Literal["rk3_deep_faithfulness"] | None = None,
        rk3_platt_a: float | None = None,
        rk3_platt_b: float | None = None,
    ) -> None:
        if engine is not None and engine_factory is not None:
            raise ValueError("Provide at most one of `engine` or `engine_factory`")
        if engine_factory is not None and not callable(engine_factory):
            raise TypeError("`engine_factory` must be callable")
        if logit_scorer is not None and not callable(logit_scorer):
            raise TypeError("`logit_scorer` must be callable")
        raw_batch_size = 8 if batch_size is None else int(batch_size)
        if raw_batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")

        eff_audit_mode = _validate_audit_mode(audit_mode)
        if eff_audit_mode is None and (rk3_platt_a is not None or rk3_platt_b is not None):
            raise ValueError(
                "rk3_platt_a and rk3_platt_b require audit_mode='rk3_deep_faithfulness'"
            )
        eff_rk3_a = (
            _validate_positive_finite_float(
                "rk3_platt_a",
                RAGTRUTH_GENRM_RK3_PLATT_A if rk3_platt_a is None else rk3_platt_a,
            )
            if eff_audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS
            else 1.0
        )
        eff_rk3_b = (
            _validate_finite_float(
                "rk3_platt_b",
                RAGTRUTH_GENRM_RK3_PLATT_B if rk3_platt_b is None else rk3_platt_b,
            )
            if eff_audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS
            else 0.0
        )

        resolved_tree, owns_tree = _resolve_genrm_prefix_tree(
            prefix_tree=prefix_tree,
            prefix_cache_mb=prefix_cache_mb,
            prefix_chunk_tokens=prefix_chunk_tokens,
            prefix_admission_min_hits=prefix_admission_min_hits,
        )

        self._engine: Any | None = engine
        self._engine_factory: Callable[[], Any] | None = engine_factory
        self._owns_engine: bool = False
        self._logit_scorer = logit_scorer
        self._logit_scorer_returns_logits: bool = bool(logit_scorer_returns_logits)
        self.fp32_candidate_head: bool = bool(fp32_candidate_head)
        self._model_dir = model_dir
        self.batch_size: int = raw_batch_size
        self._fitted_batch_size = 1 if batch_size is None else raw_batch_size
        self.local_files_only: bool = bool(local_files_only)
        self.yes_variants: tuple[str, ...] = tuple(str(v) for v in yes_variants)
        self.no_variants: tuple[str, ...] = tuple(str(v) for v in no_variants)
        self.prefix_tree: PrefixTree | None = resolved_tree
        self._owns_prefix_tree: bool = owns_tree
        self.prefix_chunk_tokens: int = (
            int(resolved_tree.chunk_tokens) if resolved_tree is not None else int(prefix_chunk_tokens)
        )
        self.prefix_admission_min_hits: int = int(prefix_admission_min_hits)
        self.compress_gdn_prefix_int8: bool = bool(compress_gdn_prefix_int8)
        self.prefix_profile: str = str(prefix_profile).strip() or "auto"
        self.audit_mode: Literal["rk3_deep_faithfulness"] | None = eff_audit_mode
        self.rk3_platt_a: float = eff_rk3_a
        self.rk3_platt_b: float = eff_rk3_b
        self._lock = threading.Lock()

    def _guard_rk3_non_faithfulness(self, surface: str) -> None:
        if getattr(self, "audit_mode", None) == AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
            raise ValueError(
                f"audit_mode='rk3_deep_faithfulness' is blocked on {surface}: zero-training "
                "RK3 L12..L15 K=3 is empirically validated only for binary RAGTruth faithfulness "
                "audits (+1.26 pp AUROC, -43.6% ECE) and regressed RewardBench-2 Math by -11.54 pp "
                "(overall p=0.646, fs-6p4x / fs-qybv). Use default audit_mode=None."
            )

    def _guard_rk3_choice_call(
        self,
        option_labels: Sequence[str],
        system_prompt: str | None,
        verdict_suffix: str,
    ) -> int:
        if getattr(self, "audit_mode", None) != AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
            return 0
        k = len(option_labels)
        if k != 2:
            raise ValueError(
                f"audit_mode='rk3_deep_faithfulness' supports only binary (2-option) faithfulness "
                f"audits and is blocked on {k}-option / RewardBench-2 scoring (fs-6p4x / fs-qybv). "
                "Use default audit_mode=None."
            )
        if system_prompt == RERANK_CHOICE_GENRM_SYSTEM:
            raise ValueError(
                "audit_mode='rk3_deep_faithfulness' is blocked on choice reranking "
                "(validated only for binary RAGTruth faithfulness audits; fs-6p4x / fs-qybv). "
                "Use default audit_mode=None."
            )
        suf_l = str(verdict_suffix or "").lower()
        if (
            system_prompt == BEST_OF_K_GENRM_SYSTEM
            or _is_rewardbench_like_text(system_prompt)
            or _is_rewardbench_like_text(verdict_suffix)
            or "best option" in suf_l
            or "better response" in suf_l
        ):
            raise ValueError(
                "audit_mode='rk3_deep_faithfulness' is blocked on RewardBench-2 / preference "
                "judging (regressed RewardBench-2 Math by -11.54 pp, overall p=0.646; "
                "fs-6p4x / fs-qybv). Use default audit_mode=None."
            )
        lbl_norm = tuple(str(lbl).strip().lower() for lbl in option_labels)
        if lbl_norm not in (("yes", "no"), ("no", "yes")) or (
            system_prompt is not None and system_prompt != RAGTRUTH_GENRM_SYSTEM
        ):
            _warn_user(
                "audit_mode='rk3_deep_faithfulness' is validated only for RAGTruth binary Yes/No "
                "faithfulness audits (+1.26 pp AUROC, -43.6% OOF ECE); unvalidated prompts or "
                "domains may regress (e.g., RewardBench-2 Math -11.54 pp)."
            )
        return 1 if lbl_norm == ("no", "yes") else 0

    @property
    def is_initialized(self) -> bool:
        return self._engine is not None

    def _get_engine(self) -> Any:
        eng = self._engine
        if eng is not None:
            return eng
        with self._lock:
            eng = self._engine
            if eng is not None:
                return eng
            if self._engine_factory is not None:
                eng = self._engine_factory()
            else:
                from fast_qwen3.engine import FastQwen3Engine

                eng = FastQwen3Engine(
                    model_dir=self._model_dir,
                    default_mode="auto",
                    default_enable_thinking=False,
                    kv_i8="auto",
                    local_files_only=self.local_files_only,
                    warmup=True,
                )
            self._engine = eng
            self._owns_engine = True
            return eng

    def score_choice_logprob(
        self,
        prompts: Sequence[str],
        option_labels: Sequence[str],
        *,
        system_prompt: str | None = None,
        verdict_suffix: str = "Answer:",
        option_variants: Sequence[Sequence[str]] | None = None,
        _observations: list[_PrefillObservation] | None = None,
        _gdn_state_mode: str | None = None,
        _pin_singleton_bf16: bool = False,
        _batch_size: int | None = None,
        fp32_candidate_head: bool | None = None,
    ) -> list[list[float]]:
        """Score each prompt over ``option_labels`` via 1-pass prefill next-token logprobs."""
        k = len(option_labels)
        if k < 2:
            raise ValueError(f"option_labels must contain at least 2 options, got {k}")
        rk3_yes_index = self._guard_rk3_choice_call(option_labels, system_prompt, verdict_suffix)
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            return []

        eff_variants = (
            [list(v) for v in option_variants]
            if option_variants is not None
            else default_option_variants(option_labels)
        )
        if len(eff_variants) != k:
            raise ValueError(f"option_variants length ({len(eff_variants)}) != option_labels ({k})")

        if self._logit_scorer is not None:
            raw_rows = self._logit_scorer(prompt_list, system_prompt, verdict_suffix, eff_variants)
            if len(raw_rows) != len(prompt_list):
                raise ValueError(
                    f"logit_scorer returned {len(raw_rows)} rows for {len(prompt_list)} prompts"
                )
            normed = [
                _normalize_choice_probs(row, k, raw_logits=self._logit_scorer_returns_logits)
                for row in raw_rows
            ]
            if self.audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
                return [
                    _apply_rk3_platt_binary_probs(
                        row, self.rk3_platt_a, self.rk3_platt_b, yes_index=rk3_yes_index
                    )
                    for row in normed
                ]
            return normed

        eng = self._get_engine()
        tok = eng.tokenizer
        cand_groups = resolve_option_token_groups(tok, eff_variants)
        suffix_ids = tok.encode(verdict_suffix, add_special_tokens=False)
        full_seqs = [
            tok.encode_chat(p, system_prompt=system_prompt, enable_thinking=False) + suffix_ids
            for p in prompt_list
        ]
        if _observations is not None:
            _observations.extend(_PrefillObservation(len(seq)) for seq in full_seqs)

        eff_fp32_head = self.fp32_candidate_head if fp32_candidate_head is None else bool(fp32_candidate_head)
        resolved_batch = self.batch_size if _batch_size is None else _batch_size
        custom_fn = getattr(eng, "score_next_token_logprobs", None)
        if callable(custom_fn) and self.audit_mode is None:
            raw_rows = custom_fn(full_seqs, cand_groups, batch_size=resolved_batch)
        else:
            raw_rows = score_next_token_logprobs_mlx(
                eng,
                full_seqs,
                cand_groups,
                batch_size=resolved_batch,
                _observations=_observations,
                gdn_state_mode=_gdn_state_mode,
                pin_singleton_bf16=_pin_singleton_bf16,
                fp32_candidate_head=eff_fp32_head,
                prefix_tree=self.prefix_tree,
                compress_gdn_prefix_int8=self.compress_gdn_prefix_int8,
                prefix_profile=self.prefix_profile,
                audit_mode=self.audit_mode,
            )
        normed = [_normalize_choice_probs(row, k) for row in raw_rows]
        if self.audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS:
            return [
                _apply_rk3_platt_binary_probs(
                    row, self.rk3_platt_a, self.rk3_platt_b, yes_index=rk3_yes_index
                )
                for row in normed
            ]
        return normed

    def score_yes_no_logprob(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        verdict_suffix: str = _VERDICT_SUFFIX,
        yes_variants: Sequence[str] | None = None,
        no_variants: Sequence[str] | None = None,
        profile: CalibrationProfile | None = None,
        batch_size: int | None = None,
    ) -> list[float] | list[GenRMBinaryResult]:
        """Return P(Yes). The optional profile forwards to the verdict method."""
        if profile is not None:
            return self.decide_yes_no_logprob(
                prompts, profile=profile, system_prompt=system_prompt, verdict_suffix=verdict_suffix,
                yes_variants=yes_variants, no_variants=no_variants, batch_size=batch_size,
            )
        extra = {"_batch_size": batch_size} if batch_size is not None else {}
        return self._binary_probabilities(
            prompts, system_prompt=system_prompt, verdict_suffix=verdict_suffix,
            yes_variants=yes_variants, no_variants=no_variants, **extra,
        )

    def decide_yes_no_logprob(
        self, prompts: Sequence[str], *, profile: CalibrationProfile,
        system_prompt: str | None = None, verdict_suffix: str = _VERDICT_SUFFIX,
        yes_variants: Sequence[str] | None = None, no_variants: Sequence[str] | None = None,
        behaviour_digest: str | None = None, batch_size: int | None = None,
    ) -> list[GenRMBinaryResult]:
        """Score and decide with the profile's binary log-odds threshold."""
        return self._binary_decisions(
            prompts, profile=profile, system_prompt=system_prompt, verdict_suffix=verdict_suffix,
            yes_variants=yes_variants, no_variants=no_variants, behaviour_digest=behaviour_digest,
            batch_size=batch_size,
        )

    def _binary_probabilities(
        self, prompts: Sequence[str], *, system_prompt: str | None, verdict_suffix: str,
        yes_variants: Sequence[str] | None, no_variants: Sequence[str] | None,
        **scoring_options: Any,
    ) -> list[float]:
        rows = self.score_choice_logprob(
            prompts, ("Yes", "No"), system_prompt=system_prompt, verdict_suffix=verdict_suffix,
            option_variants=(self.yes_variants if yes_variants is None else yes_variants,
                             self.no_variants if no_variants is None else no_variants),
            **scoring_options,
        )
        return [float(min(1.0, max(0.0, row[0]))) for row in rows]

    def _binary_decisions(
        self, prompts: Sequence[str], *, profile: CalibrationProfile, system_prompt: str | None, verdict_suffix: str,
        yes_variants: Sequence[str] | None = None, no_variants: Sequence[str] | None = None,
        template_text: str = "input", context_chars: int = 0, behaviour_digest: str | None = None,
        batch_size: int | None = None,
    ) -> list[GenRMBinaryResult]:
        if batch_size is not None and (isinstance(batch_size, bool) or int(batch_size) <= 0):
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        if self.audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS and _is_rewardbench_like_text(
            getattr(profile, "task_key", None)
        ):
            self._guard_rk3_non_faithfulness(f"profile task_key={profile.task_key!r} (RewardBench-2)")
        if not prompts:
            return []
        eff_batch = self._fitted_batch_size if batch_size is None else int(batch_size)
        y_var = list(self.yes_variants if yes_variants is None else yes_variants)
        n_var = list(self.no_variants if no_variants is None else no_variants)
        observations: list[_PrefillObservation] = []
        probabilities = self._binary_probabilities(
            prompts, system_prompt=system_prompt, verdict_suffix=verdict_suffix, yes_variants=y_var, no_variants=n_var,
            _observations=observations, _gdn_state_mode="fp32", _pin_singleton_bf16=True, _batch_size=eff_batch,
        )
        eng = self._engine
        model_dir = getattr(eng, "model_dir", None)
        if model_dir is not None:
            template_ids = eng.tokenizer.encode_chat(template_text, system_prompt=system_prompt, enable_thinking=False)
            suffix_ids = eng.tokenizer.encode(verdict_suffix, add_special_tokens=False)
            template = json.dumps([template_ids + suffix_ids, y_var, n_var, context_chars], separators=(",", ":"))
        pinned_bs = (
            profile.fingerprint.get("batch_size")
            if profile.fingerprint is not None
            else None
        )
        valid_pinned_bs = (
            int(pinned_bs)
            if isinstance(pinned_bs, int) and not isinstance(pinned_bs, bool) and int(pinned_bs) >= 1
            else None
        )
        results = []
        for i, probability in enumerate(probabilities):
            observed = observations[i] if observations else None
            fingerprint = None
            if model_dir is not None and observed is not None and observed.modes is not None:
                head_prec = "fp32_candidates" if self.fp32_candidate_head else None
                is_rk3 = self.audit_mode == AUDIT_MODE_RK3_DEEP_FAITHFULNESS
                fingerprint = dict(_binary_fingerprint(
                    Path(model_dir), observed.batch_size, template, observed.modes, observed.gdn_metal,
                    head_precision=head_prec,
                    audit_mode=self.audit_mode,
                    rk3_platt_a=(self.rk3_platt_a if is_rk3 else None),
                    rk3_platt_b=(self.rk3_platt_b if is_rk3 else None),
                ))
            decision_fp = fingerprint
            if (
                fingerprint is not None
                and observed is not None
                and observed.modes is not None
                and observed.batch_size >= 1
                and observed.modes[0] == "fp32"
                and observed.modes[1] == "bf16"
                and observed.modes[2] != "budget_fallback"
                and valid_pinned_bs is not None
                and observed.batch_size != valid_pinned_bs
            ):
                # Exact fp32-GDN + bf16-KV causal prefill is row-independent across B >= 1
                # (including ragged tail waves); avoid spurious batch_size 'uncertain' aborts
                # while keeping honest observed batch_size on GenRMBinaryResult.fingerprint.
                decision_fp = {**fingerprint, "batch_size": valid_pinned_bs}
            p = min(1.0 - 1e-9, max(1e-9, probability))
            score = math.log(p / (1.0 - p))
            decision = profile.decide(score, fingerprint=decision_fp, behaviour_digest=behaviour_digest)
            setup_action = None
            if (decision.reason not in (None, "noise_band", "confidence_margin") and decision.refit_command is None
                    and profile._setup_evidence(decision_fp, behaviour_digest)[0] is not None):
                setup_action = _SETUP_RECOVERY
            results.append(GenRMBinaryResult(
                probability, score, *decision, fingerprint, observed.token_count if observed else None, setup_action,
            ))
        return results

    def score_ragtruth_faithfulness(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        max_context_chars: int = _RAGTRUTH_CONTEXT_CHARS,
        system_prompt: str = RAGTRUTH_GENRM_SYSTEM,
        verdict_suffix: str = _VERDICT_SUFFIX,
        profile: CalibrationProfile | None = None,
        batch_size: int | None = None,
        prompt_order: Literal["context_first", "prompt_first"] = "context_first",
    ) -> list[float] | list[GenRMBinaryResult]:
        """Return P(Yes) for RAGTruth items, or forward to the verdict method."""
        if profile is not None:
            return self.decide_ragtruth_faithfulness(
                items, profile=profile, max_context_chars=max_context_chars,
                system_prompt=system_prompt, verdict_suffix=verdict_suffix, batch_size=batch_size,
                prompt_order=prompt_order,
            )
        prompts = [
            format_ragtruth_prompt(it, max_context_chars=max_context_chars, prompt_order=prompt_order)
            for it in items
        ]
        return self.score_yes_no_logprob(
            prompts, system_prompt=system_prompt, verdict_suffix=verdict_suffix, batch_size=batch_size,
        )

    def decide_ragtruth_faithfulness(
        self, items: Sequence[Mapping[str, Any]], *, profile: CalibrationProfile,
        max_context_chars: int = _RAGTRUTH_CONTEXT_CHARS, system_prompt: str = RAGTRUTH_GENRM_SYSTEM,
        verdict_suffix: str = _VERDICT_SUFFIX, behaviour_digest: str | None = None,
        batch_size: int | None = None,
        prompt_order: Literal["context_first", "prompt_first"] = "context_first",
    ) -> list[GenRMBinaryResult]:
        """Score and decide RAGTruth items through the exact fp32-GDN / bf16-KV binary path."""
        prompts = [
            format_ragtruth_prompt(it, max_context_chars=max_context_chars, prompt_order=prompt_order)
            for it in items
        ]
        return self._binary_decisions(
            prompts,
            system_prompt=system_prompt,
            verdict_suffix=verdict_suffix,
            profile=profile,
            template_text=format_ragtruth_prompt(
                context="context", query="query", response="response", prompt_order=prompt_order
            ),
            context_chars=max_context_chars,
            behaviour_digest=behaviour_digest,
            batch_size=batch_size,
        )

    def score_pairwise_swap_invariant(
        self,
        items: Sequence[Mapping[str, Any] | tuple[str, str, str]],
        *,
        system_prompt: str = BEST_OF_K_GENRM_SYSTEM,
        max_prompt_chars: int = 2400,
        max_cand_chars: int = 2600,
    ) -> list[GenRMPairwiseResult]:
        """Score pairwise items in both ``(a, b)`` and ``(b, a)`` order in one batched call."""
        self._guard_rk3_non_faithfulness("score_pairwise_swap_invariant (RewardBench-2 / preference judging)")
        if not items:
            return []

        norm_items = [_parse_pairwise_item(idx, it) for idx, it in enumerate(items)]
        pair_prompts: list[str] = []
        for p_txt, cand_a, cand_b in norm_items:
            pair_prompts.append(
                format_pairwise_prompt(
                    p_txt,
                    cand_a,
                    cand_b,
                    max_prompt_chars=max_prompt_chars,
                    max_cand_chars=max_cand_chars,
                )
            )
            pair_prompts.append(
                format_pairwise_prompt(
                    p_txt,
                    cand_b,
                    cand_a,
                    max_prompt_chars=max_prompt_chars,
                    max_cand_chars=max_cand_chars,
                )
            )

        pair_probs = self.score_choice_logprob(
            pair_prompts,
            ("A", "B"),
            system_prompt=system_prompt,
            verdict_suffix="Better response (A or B):",
        )

        results: list[GenRMPairwiseResult] = []
        for idx in range(len(norm_items)):
            pr_fwd = pair_probs[2 * idx]
            pr_rev = pair_probs[2 * idx + 1]
            p_fwd_a = float(pr_fwd[0])
            # Reversed prompt puts (cand_b, cand_a) as (A, B), so original A corresponds to B (index 1).
            p_rev_a = float(pr_rev[1])
            p_a = 0.5 * (p_fwd_a + p_rev_a)
            p_b = 1.0 - p_a
            results.append(
                GenRMPairwiseResult(
                    p_a=p_a,
                    p_b=p_b,
                    p_fwd_a=p_fwd_a,
                    p_rev_a=p_rev_a,
                    order_disagreement=abs(p_fwd_a - p_rev_a),
                )
            )
        return results

    def score_best_of_k(
        self,
        items: Sequence[Mapping[str, Any] | tuple[str, Sequence[str]]],
        *,
        pairwise_margin_tau: float | None = None,
        abstain_margin_tau: float | None = None,
        max_order_disagreement: float | None = None,
        system_prompt: str = BEST_OF_K_GENRM_SYSTEM,
        max_prompt_chars: int = 2400,
        max_cand_chars: int = 2200,
        verify_constraints: bool = True,
    ) -> list[GenRMBestOfKResult]:
        """Score Best-of-K preference items via listwise logprob with optional swap-invariant pairwise tiebreak."""
        self._guard_rk3_non_faithfulness("score_best_of_k (RewardBench-2 / listwise preference judging)")
        eff_abstain_tau = _validate_non_negative_threshold("abstain_margin_tau", abstain_margin_tau)
        eff_max_disagree = _validate_non_negative_threshold("max_order_disagreement", max_order_disagreement)
        if not items:
            return []

        norm_items: list[tuple[str, list[str]]] = []
        for idx, it in enumerate(items):
            if isinstance(it, Mapping):
                p_txt = str(it.get("prompt") or "")
                cands = [str(c) for c in (it.get("candidates") or ())]
            else:
                p_txt = str(it[0])
                cands = [str(c) for c in it[1]]
            if len(cands) < 2 or len(cands) > 8:
                raise ValueError(f"Item {idx} must have 2..8 candidates, got {len(cands)}")
            norm_items.append((p_txt, cands))

        k_set = {len(cands) for _, cands in norm_items}
        if len(k_set) != 1:
            raise ValueError(f"All items in score_best_of_k batch must share candidate count K, got {sorted(k_set)}")
        k = next(iter(k_set))
        labels = tuple(chr(ord("A") + i) for i in range(k))
        joined = ", ".join(labels[:-1]) + f", or {labels[-1]}" if k > 2 else f"{labels[0]} or {labels[1]}"
        list_suffix = f"Best option ({joined}):"

        list_prompts = [
            format_best_of_k_prompt(
                p_txt, cands, max_prompt_chars=max_prompt_chars, max_cand_chars=max_cand_chars
            )
            for p_txt, cands in norm_items
        ]
        probs_batch = self.score_choice_logprob(
            list_prompts,
            labels,
            system_prompt=system_prompt,
            verdict_suffix=list_suffix,
        )

        filtered_probs_batch: list[list[float]] = []
        active_indices_batch: list[list[int]] = []
        top_pairs: list[tuple[int, int, float]] = []
        ambig_indices: list[int] = []
        ambig_pairs: list[tuple[str, str, str]] = []
        filter_fn = None
        if verify_constraints:
            from .constraints import filter_or_rank_candidates

            filter_fn = filter_or_rank_candidates

        for idx, row in enumerate(probs_batch):
            cur_probs = [float(p) for p in row]
            active_indices = list(range(k))
            p_txt, cands = norm_items[idx]
            if filter_fn is not None:
                c_rank = filter_fn(p_txt, cands, base_scores=cur_probs, penalty=10.0)
                if not c_rank["passthrough"] and c_rank["passing_indices"]:
                    passing_list = [int(j) for j in c_rank["passing_indices"]]
                    passing_set = set(passing_list)
                    masked = [
                        (p if (j in passing_set and math.isfinite(p) and p > 0.0) else 0.0)
                        for j, p in enumerate(cur_probs)
                    ]
                    total_pass = sum(masked)
                    if total_pass > 0.0:
                        cur_probs = [p / total_pass for p in masked]
                    else:
                        uniform_p = 1.0 / float(len(passing_set))
                        cur_probs = [uniform_p if j in passing_set else 0.0 for j in range(k)]
                    active_indices = passing_list

            filtered_probs_batch.append(cur_probs)
            active_indices_batch.append(active_indices)

            if len(active_indices) == 1:
                only_idx = active_indices[0]
                other_idx = 0 if only_idx != 0 else 1
                top_pairs.append((only_idx, other_idx, 1.0))
                continue

            active_sorted = sorted(active_indices, key=lambda j: (-cur_probs[j], j))
            i1, i2 = int(active_sorted[0]), int(active_sorted[1])
            margin = float(cur_probs[i1] - cur_probs[i2])
            top_pairs.append((i1, i2, margin))
            if pairwise_margin_tau is not None and margin < float(pairwise_margin_tau):
                ambig_indices.append(idx)
                ambig_pairs.append((p_txt, cands[i1], cands[i2]))

        refined_map: dict[int, GenRMPairwiseResult] = {}
        if ambig_pairs:
            pw_results = self.score_pairwise_swap_invariant(
                ambig_pairs,
                system_prompt=system_prompt,
                max_prompt_chars=max_prompt_chars,
                max_cand_chars=max_cand_chars,
            )
            refined_map = dict(zip(ambig_indices, pw_results))

        results: list[GenRMBestOfKResult] = []
        for idx, cur_probs_init in enumerate(filtered_probs_batch):
            i1, i2, margin = top_pairs[idx]
            active_indices = active_indices_batch[idx]
            cur_probs = list(cur_probs_init)
            pw_res = refined_map.get(idx)
            pw_pair: tuple[float, float] | None = None
            pw_disagree: float | None = None
            if pw_res is not None:
                pw_pair = (pw_res.p_a, pw_res.p_b)
                pw_disagree = pw_res.order_disagreement
                mass = max(1e-6, cur_probs[i1] + cur_probs[i2])
                cur_probs[i1] = mass * pw_res.p_a
                cur_probs[i2] = mass * pw_res.p_b
                if len(active_indices) < k:
                    active_set = set(active_indices)
                    masked_pw = [
                        (float(p) if (j in active_set and math.isfinite(float(p)) and float(p) > 0.0) else 0.0)
                        for j, p in enumerate(cur_probs)
                    ]
                    total_pw = sum(masked_pw)
                    if total_pw > 0.0:
                        cur_probs = [p / total_pw for p in masked_pw]
                    else:
                        uniform_p = 1.0 / float(len(active_set))
                        cur_probs = [uniform_p if j in active_set else 0.0 for j in range(k)]
                else:
                    cur_probs = _normalize_choice_probs(cur_probs, k)
            if len(active_indices) == 1:
                best_idx = active_indices[0]
                decision_margin = 1.0
            else:
                arr = np.asarray(cur_probs, dtype=np.float64)
                final_order = np.argsort(-arr, kind="mergesort")
                best_idx = int(final_order[0])
                decision_margin = float(arr[final_order[0]] - arr[final_order[1]])
            abstain, abstain_reason = _compute_abstention(
                decision_margin,
                pw_disagree,
                eff_abstain_tau,
                eff_max_disagree,
            )
            results.append(
                GenRMBestOfKResult(
                    best_idx=best_idx,
                    probs=tuple(cur_probs),
                    margin_top1_top2=margin,
                    pairwise_refined=pw_res is not None,
                    pairwise_probs=pw_pair,
                    decision_margin=decision_margin,
                    pairwise_order_disagreement=pw_disagree,
                    abstain=abstain,
                    abstain_reason=abstain_reason,
                )
            )
        return results

    def rerank_passages_choice(
        self,
        queries: Sequence[str],
        candidate_lists: Sequence[Sequence[str | Mapping[str, Any]]],
        *,
        include_none: bool = True,
        two_order: bool = False,
        batch_size: int | None = None,
        max_query_chars: int = 800,
        max_cand_chars: int = DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS,
        passage_budget: int | None = None,
        dedup_headers: bool = True,
        abstain_none_tau: float | None = None,
        none_temperature: float = 1.0,
        none_platt_a: float = 1.0,
        none_platt_b: float = 0.0,
        system_prompt: str = RERANK_CHOICE_GENRM_SYSTEM,
        verdict_suffix: str = "Answer:",
        rubric: str | None = None,
    ) -> list[GenRMChoiceRerankResult]:
        """Rerank 2..8 candidates per query in 1 listwise choice pass (``A..H`` + optional ``None``).

        Groups queries by candidate count ``K in 2..8`` so variable-``K`` batches use exact
        uppercase option sets while uniform-``K`` batches execute in a single ``B > 8``
        (``B = 16..32``) batched call through :meth:`score_choice_logprob`. When
        ``two_order=True``, forward ``[0..K-1]`` and reversed ``[K-1..0]`` orders are scored
        together in one combined batched call, candidate probabilities (and ``none_prob``)
        are averaged across both orders, and ``fwd_rev_top1_agree`` records top-1 stability.

        When ``abstain_none_tau`` is set (requires ``include_none=True``), sets ``abstain=True``
        (``abstain_reason="high_none_prob"``) whenever the calibrated ``P(None)`` meets or
        exceeds ``abstain_none_tau`` while preserving raw simplex ``none_prob`` and ``scores``.

        Note: Pointwise :meth:`score_yes_no_logprob` (``-max P(Yes)``) remains the default
        routing mode for long legal clauses until GPU verification passes the ``fs-e6tn``
        LegalBench Hit@1 gate.
        """
        if batch_size is not None and (isinstance(batch_size, bool) or int(batch_size) <= 0):
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        self._guard_rk3_non_faithfulness("rerank_passages_choice (multi-option choice reranking)")
        _validate_non_bool_int("max_query_chars", max_query_chars, min_value=0)
        _resolve_choice_char_budgets(max_cand_chars, passage_budget)
        eff_abstain_tau = _validate_probability_threshold("abstain_none_tau", abstain_none_tau)
        if eff_abstain_tau is not None and not include_none:
            raise ValueError("abstain_none_tau requires include_none=True")
        eff_none_temp = _validate_positive_finite_float("none_temperature", none_temperature)
        eff_platt_a = _validate_finite_float("none_platt_a", none_platt_a)
        eff_platt_b = _validate_finite_float("none_platt_b", none_platt_b)
        if len(queries) != len(candidate_lists):
            raise ValueError(
                f"queries length ({len(queries)}) != candidate_lists length ({len(candidate_lists)})"
            )
        if not queries:
            return []

        n = len(queries)
        eff_batch = self.batch_size if batch_size is None else int(batch_size)
        results: list[GenRMChoiceRerankResult | None] = [None] * n
        groups_by_k: dict[int, list[tuple[int, str, list[str | Mapping[str, Any]]]]] = {}

        for qi, (raw_q, raw_cands) in enumerate(zip(queries, candidate_lists, strict=True)):
            if isinstance(raw_cands, (str, bytes)) or not isinstance(raw_cands, Sequence):
                raise ValueError(
                    f"candidate_lists[{qi}] must be a sequence of candidates, got {type(raw_cands).__name__}"
                )
            cands = list(raw_cands)
            k = len(cands)
            if k > 8:
                raise ValueError(
                    f"candidate_lists[{qi}] has {k} candidates; choice reranking supports at most 8 (A..H)"
                )
            if k == 0:
                if include_none:
                    abst_empty = _empty_candidates_none_abstention(eff_abstain_tau)
                    results[qi] = GenRMChoiceRerankResult(
                        scores=[],
                        ranked_indices=[],
                        none_prob=1.0,
                        fwd_rev_top1_agree=True if two_order else None,
                        abstain=abst_empty.abstain,
                        abstain_reason=abst_empty.abstain_reason,
                        calibrated_none_prob=abst_empty.none_prob,
                        none_log_odds=abst_empty.none_log_odds,
                    )
                else:
                    results[qi] = GenRMChoiceRerankResult(
                        scores=[],
                        ranked_indices=[],
                        none_prob=None,
                        fwd_rev_top1_agree=True if two_order else None,
                    )
                continue
            if k == 1:
                if include_none:
                    abst_solo = compute_choice_none_abstention(
                        (1.0, 0.0),
                        none_index=-1,
                        raw_logits=False,
                        temperature=eff_none_temp,
                        platt_a=eff_platt_a,
                        platt_b=eff_platt_b,
                        abstain_none_tau=eff_abstain_tau,
                    )
                    results[qi] = GenRMChoiceRerankResult(
                        scores=[1.0],
                        ranked_indices=[0],
                        none_prob=0.0,
                        fwd_rev_top1_agree=True if two_order else None,
                        abstain=abst_solo.abstain,
                        abstain_reason=abst_solo.abstain_reason,
                        calibrated_none_prob=abst_solo.none_prob,
                        none_log_odds=abst_solo.none_log_odds,
                    )
                else:
                    results[qi] = GenRMChoiceRerankResult(
                        scores=[1.0],
                        ranked_indices=[0],
                        none_prob=None,
                        fwd_rev_top1_agree=True if two_order else None,
                    )
                continue
            groups_by_k.setdefault(k, []).append((qi, str(raw_q or ""), cands))

        for k, group_items in groups_by_k.items():
            cand_labels, none_label = _rerank_choice_labels(k, include_none=include_none)
            option_labels = (*cand_labels, none_label) if none_label is not None else cand_labels

            prompts: list[str] = []
            for _qi, q_txt, cands in group_items:
                prompts.append(
                    format_rerank_choice_prompt(
                        q_txt,
                        cands,
                        include_none=include_none,
                        max_query_chars=max_query_chars,
                        max_cand_chars=max_cand_chars,
                        passage_budget=passage_budget,
                        dedup_headers=dedup_headers,
                        rubric=rubric,
                    )
                )
                if two_order:
                    prompts.append(
                        format_rerank_choice_prompt(
                            q_txt,
                            list(reversed(cands)),
                            include_none=include_none,
                            max_query_chars=max_query_chars,
                            max_cand_chars=max_cand_chars,
                            passage_budget=passage_budget,
                            dedup_headers=dedup_headers,
                            rubric=rubric,
                        )
                    )

            probs_batch = self.score_choice_logprob(
                prompts,
                option_labels,
                system_prompt=system_prompt,
                verdict_suffix=verdict_suffix,
                _batch_size=eff_batch,
            )

            for pos, (qi, _q_txt, _cands) in enumerate(group_items):
                abst: GenRMNoGoldAbstention | None = None
                if two_order:
                    row_fwd = probs_batch[2 * pos]
                    row_rev = probs_batch[2 * pos + 1]
                    fwd_scores = [float(x) for x in row_fwd[:k]]
                    rev_scores = [float(x) for x in reversed(row_rev[:k])]
                    scores = [0.5 * (a + b) for a, b in zip(fwd_scores, rev_scores, strict=True)]
                    if include_none:
                        none_prob: float | None = 0.5 * (float(row_fwd[k]) + float(row_rev[k]))
                        abst = compute_choice_none_abstention(
                            row_fwd,
                            none_index=k,
                            raw_logits=False,
                            temperature=eff_none_temp,
                            platt_a=eff_platt_a,
                            platt_b=eff_platt_b,
                            abstain_none_tau=eff_abstain_tau,
                            reverse_choice_values=row_rev,
                        )
                    else:
                        none_prob = None
                    fwd_top1 = int(
                        np.argsort(-np.asarray(fwd_scores, dtype=np.float64), kind="mergesort")[0]
                    )
                    rev_top1 = int(
                        np.argsort(-np.asarray(rev_scores, dtype=np.float64), kind="mergesort")[0]
                    )
                    agree: bool | None = fwd_top1 == rev_top1
                else:
                    row = probs_batch[pos]
                    scores = [float(x) for x in row[:k]]
                    if include_none:
                        none_prob = float(row[k])
                        abst = compute_choice_none_abstention(
                            row,
                            none_index=k,
                            raw_logits=False,
                            temperature=eff_none_temp,
                            platt_a=eff_platt_a,
                            platt_b=eff_platt_b,
                            abstain_none_tau=eff_abstain_tau,
                        )
                    else:
                        none_prob = None
                    agree = None

                ranked_indices = [
                    int(idx)
                    for idx in np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort").tolist()
                ]
                results[qi] = GenRMChoiceRerankResult(
                    scores=scores,
                    ranked_indices=ranked_indices,
                    none_prob=none_prob,
                    fwd_rev_top1_agree=agree,
                    abstain=abst.abstain if abst is not None else False,
                    abstain_reason=abst.abstain_reason if abst is not None else None,
                    calibrated_none_prob=abst.none_prob if abst is not None else None,
                    none_log_odds=abst.none_log_odds if abst is not None else None,
                )

        return [res for res in results if res is not None]

    def shed_prefix_cache(self) -> int:
        """Drop all cached prefix chunks and snapshots from ``prefix_tree``."""
        if self.prefix_tree is None:
            return 0
        return int(self.prefix_tree.clear())

    def close(self) -> None:
        eng = self._engine
        owns = self._owns_engine
        self._engine = None
        self._owns_engine = False
        if self._owns_prefix_tree and self.prefix_tree is not None:
            self.prefix_tree.clear()
        if owns and eng is not None:
            close_fn = getattr(eng, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> GenRMScorer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "AUDIT_MODE_RK3_DEEP_FAITHFULNESS",
    "BEST_OF_K_GENRM_SYSTEM",
    "DEFAULT_NO_VARIANTS",
    "DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS",
    "DEFAULT_YES_VARIANTS",
    "GenRMBestOfKResult",
    "GenRMBinaryResult",
    "GenRMChoiceRerankResult",
    "GenRMNoGoldAbstention",
    "GenRMPairwiseResult",
    "GenRMScorer",
    "RAGTRUTH_GENRM_PROFILE",
    "RAGTRUTH_GENRM_RK3_PLATT_A",
    "RAGTRUTH_GENRM_RK3_PLATT_B",
    "RAGTRUTH_GENRM_RK3_PROFILE",
    "RAGTRUTH_GENRM_SYSTEM",
    "RERANK_CHOICE_GENRM_SYSTEM",
    "RK3_DEEP_FAITHFULNESS_CONFIG",
    "compute_choice_none_abstention",
    "default_option_variants",
    "format_best_of_k_prompt",
    "format_pairwise_prompt",
    "format_ragtruth_prompt",
    "format_ragtruth_prompt_first",
    "format_rerank_choice_prompt",
    "load_ragtruth_profile",
    "load_ragtruth_rk3_profile",
    "logsumexp_group_probs",
    "resolve_option_token_groups",
    "score_next_token_logprobs_mlx",
    "truncate_balanced",
]
