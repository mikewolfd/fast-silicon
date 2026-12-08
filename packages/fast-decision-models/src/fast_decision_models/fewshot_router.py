"""Few-shot 512d MRL INT8 prototype routing, multi-signal OOS gating, and CROQ union-schema selection.

Scope separation:
  - ``LayaAneBackend`` and ``LabelRetrievalChoice`` (``fast_decision_models.label_router``) remain
    dedicated strictly to 0-example zero-shot label routing.
  - ``FewShotPrototypeRouter`` in this module owns few-shot classification when labelled examples exist:
    1. Tier-0 OCR/encoding hygiene pre-filter (``check_text_hygiene``) rejecting empty/tiny stubs,
       replacement-character spikes, non-printable/PUA/control bytes, mojibake, extreme symbol soup,
       and fragmented vertical OCR as ``unusable_ocr`` BEFORE embedding or prototype construction.
    2. 512d Matryoshka-truncated symmetric INT8 class centroids (via ``fast_shared.retrieval_index``)
       with pooled shrunk diagonal/full covariance Mahalanobis precision.
    3. Multi-signal out-of-scope detector combining ``max_cosine``, ``top1 - top2`` ``margin``,
       ``T * logsumexp(logits / T)`` ``energy``, and ``mahalanobis_dist`` in a balanced, prior-shift
       resilient OOS scorer.
    4. Split-conformal ``CROQ`` union-schema routing (via ``fast_shared.croq``) emitting
       ``locked_singleton`` (``|C(x)| == 1``), ``union_schema`` (``2 <= |C(x)| <= 4`` with compact
       JSON enum schema for constrained decoding), or ``oos_review`` (``|C(x)| == 0``, ``> 4``,
       OOS gate trigger, duplicate/missing candidate control, or ``unusable_ocr``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
from typing import Any, Literal
import unicodedata

import numpy as np

from fast_shared.croq import (
    BatchGroupConformalRouter,
    ConformalGrammarRouter,
    GroupConformalMode,
    OnlineConformalConfig,
    OnlineConformalController,
    ScoreMode,
    VALID_GROUP_CONFORMAL_MODES,
    build_enum_locked_schema,
    compute_smooth_score_matrix,
    raw_lac_to_smooth_q,
    smooth_lac_to_raw_q,
)
from fast_shared.retrieval_index import (
    _int8_dot_scores,
    dequantize_int8_symmetric,
    quantize_int8_symmetric,
    truncate_and_normalize,
)

from .calibration import (
    apply_multiclass_temperature,
    fit_multiclass_temperature,
    fit_oos_threshold,
    stratified_kfold_indices,
)

HygieneStatus = Literal["usable", "unusable_ocr"]
RoutingMode = Literal["locked_singleton", "union_schema", "oos_review"]
DecisionStatus = Literal["ok", "oos", "unusable_ocr"]
CovarianceMode = Literal["auto", "oas_woodbury", "diag", "full", "none"]
ScoringMetric = Literal["auto", "cosine", "mahalanobis"]
OosPolicy = Literal["target_far", "youden", "macro_f1", "f1", "in_scope_quantile"]

_MOJIBAKE_RE = re.compile(
    r"(?:Ã[\x80-\xbf\u00a0-\u00ff]"
    r"|Â[\x80-\xbf\u00a0-\u00ff]"
    r"|â€[\x80-\xbf\u0152-\u017e\u2018-\u203a\u2122]?"
    r"|Ð[\x80-\xbf]"
    r"|ï¿½)"
)
_COLLAPSE_FILL_RE = re.compile(r"([_\-.=*~+])\1{3,}")


@dataclass(frozen=True)
class HygieneResult:
    """Outcome of Tier-0 text/OCR encoding hygiene inspection prior to embedding."""

    is_usable: bool
    status: HygieneStatus
    reason: str | None
    reasons: tuple[str, ...]
    total_chars: int
    nonspace_chars: int
    alpha_chars: int
    replacement_ratio: float
    control_ratio: float
    mojibake_ratio: float
    punctuation_ratio: float
    alpha_ratio: float
    mean_token_len: float
    single_alpha_tok_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_usable": self.is_usable,
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "total_chars": self.total_chars,
            "nonspace_chars": self.nonspace_chars,
            "alpha_chars": self.alpha_chars,
            "replacement_ratio": round(self.replacement_ratio, 6),
            "control_ratio": round(self.control_ratio, 6),
            "mojibake_ratio": round(self.mojibake_ratio, 6),
            "punctuation_ratio": round(self.punctuation_ratio, 6),
            "alpha_ratio": round(self.alpha_ratio, 6),
            "mean_token_len": round(self.mean_token_len, 4),
            "single_alpha_tok_ratio": round(self.single_alpha_tok_ratio, 6),
        }


def _unusable_empty(reason: str, total_chars: int = 0) -> HygieneResult:
    return HygieneResult(
        is_usable=False,
        status="unusable_ocr",
        reason=reason,
        reasons=(reason,),
        total_chars=total_chars,
        nonspace_chars=0,
        alpha_chars=0,
        replacement_ratio=0.0,
        control_ratio=0.0,
        mojibake_ratio=0.0,
        punctuation_ratio=0.0,
        alpha_ratio=0.0,
        mean_token_len=0.0,
        single_alpha_tok_ratio=0.0,
    )


def check_text_hygiene(
    text: str | None,
    *,
    min_alpha_chars: int = 24,
    max_replacement_ratio: float = 0.01,
    max_control_ratio: float = 0.02,
    max_mojibake_ratio: float = 0.03,
    max_punctuation_ratio: float = 0.60,
    min_alpha_ratio: float = 0.25,
    max_single_alpha_tok_ratio: float = 0.55,
    min_mean_token_len: float = 1.65,
    min_tokens_for_garble_check: int = 24,
) -> HygieneResult:
    """Inspect raw text BEFORE embedding to catch OCR corruption, mojibake, and tiny stubs.

    Returns ``HygieneResult(status="unusable_ocr", ...)`` so parser errors never enter prototype
    centroids or inflate out-of-scope false alarms. Set ``min_alpha_chars=1`` for short-query
    intent benchmarks (e.g. short chat utterances) while keeping encoding and garble guards active.
    """
    if text is None or not isinstance(text, str):
        return _unusable_empty("empty_or_none")
    total_chars = len(text)
    if not text.strip():
        return _unusable_empty("empty_text", total_chars=total_chars)

    nonspace = [c for c in text if not c.isspace()]
    n_ns = len(nonspace)
    if n_ns == 0:
        return _unusable_empty("empty_text", total_chars=total_chars)

    n_repl = text.count("\ufffd")
    repl_ratio = float(n_repl) / float(n_ns)

    n_ctrl = 0
    n_c1 = 0
    alpha_chars = 0
    for ch in text:
        code = ord(ch)
        if (code < 32 and ch not in ("\n", "\r", "\t")) or (0x7F <= code <= 0x9F) or (0xE000 <= code <= 0xF8FF):
            n_ctrl += 1
            if 0x80 <= code <= 0x9F:
                n_c1 += 1
        elif ch.isalpha():
            alpha_chars += 1
    ctrl_ratio = float(n_ctrl) / float(max(1, total_chars))

    moj_hits = len(_MOJIBAKE_RE.findall(text))
    moj_chars = moj_hits * 2 + n_c1
    moj_ratio = float(moj_chars) / float(n_ns)

    # Collapse repeated form-fill rules (_____, -----, .....) so structured tables keep high alpha ratio.
    collapsed = _COLLAPSE_FILL_RE.sub(r"\1\1", text)
    col_ns = [c for c in collapsed if not c.isspace()]
    n_col_ns = len(col_ns)
    col_alpha = sum(1 for c in col_ns if c.isalpha())
    col_digit = sum(1 for c in col_ns if c.isdigit())
    col_punct = sum(1 for c in col_ns if unicodedata.category(c)[0] in ("P", "S"))
    punct_ratio = float(col_punct) / float(max(1, n_col_ns))
    alpha_ratio = float(col_alpha) / float(max(1, n_col_ns))
    digit_ratio = float(col_digit) / float(max(1, n_col_ns))

    toks = text.split()
    n_toks = len(toks)
    mean_tok_len = float(sum(len(w) for w in toks)) / float(max(1, n_toks))
    single_alpha_ratio = float(sum(1 for w in toks if len(w) == 1 and w.isalpha())) / float(max(1, n_toks))

    reasons: list[str] = []
    if (n_repl >= 2 and repl_ratio > max_replacement_ratio) or n_repl >= 16 or (n_repl == 1 and n_ns < 40 and repl_ratio > 0.025):
        reasons.append("replacement_char_spike")
    if (n_ctrl >= 2 and ctrl_ratio > max_control_ratio) or (n_ctrl >= 1 and n_ns < 40 and ctrl_ratio > 0.05) or n_ctrl >= 24:
        reasons.append("control_or_nonprintable")
    if (moj_hits >= 2 and moj_ratio > max_mojibake_ratio) or (moj_hits >= 1 and n_ns < 60) or moj_hits >= 12 or (n_c1 >= 2 and float(n_c1) / float(n_ns) > max_mojibake_ratio):
        reasons.append("mojibake_spike")
    if alpha_chars < int(min_alpha_chars):
        reasons.append("too_few_alpha_chars")
    if n_col_ns >= max(20, int(min_alpha_chars)):
        if punct_ratio > max_punctuation_ratio:
            reasons.append("excessive_punctuation")
        elif alpha_ratio < min_alpha_ratio and digit_ratio < 0.50:
            reasons.append("low_alpha_ratio")
    if n_toks >= int(min_tokens_for_garble_check):
        if mean_tok_len < min_mean_token_len or single_alpha_ratio > max_single_alpha_tok_ratio:
            reasons.append("garbled_ocr")

    reason_tuple = tuple(reasons)
    usable = len(reason_tuple) == 0
    return HygieneResult(
        is_usable=usable,
        status="usable" if usable else "unusable_ocr",
        reason=reason_tuple[0] if reason_tuple else None,
        reasons=reason_tuple,
        total_chars=total_chars,
        nonspace_chars=n_ns,
        alpha_chars=alpha_chars,
        replacement_ratio=repl_ratio,
        control_ratio=ctrl_ratio,
        mojibake_ratio=moj_ratio,
        punctuation_ratio=punct_ratio,
        alpha_ratio=alpha_ratio,
        mean_token_len=mean_tok_len,
        single_alpha_tok_ratio=single_alpha_ratio,
    )


@dataclass(frozen=True)
class RoutingDecision:
    """Per-input routing decision combining hygiene, multi-signal OOS, and CROQ schema locking."""

    mode: RoutingMode
    status: DecisionStatus
    predicted_label: str | None
    top1_label: str | None
    conformal_set: tuple[str, ...]
    set_size: int
    top1_prob: float
    set_prob_mass: float
    q_hat: float | None
    locked_schema: dict[str, Any] | None
    max_cosine: float
    margin: float
    energy: float
    mahalanobis_dist: float
    oos_score: float
    oos_reason: str | None
    hygiene: HygieneResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "status": self.status,
            "predicted_label": self.predicted_label,
            "top1_label": self.top1_label,
            "conformal_set": list(self.conformal_set),
            "set_size": self.set_size,
            "top1_prob": round(self.top1_prob, 6),
            "set_prob_mass": round(self.set_prob_mass, 6),
            "q_hat": self.q_hat,
            "locked_schema": self.locked_schema,
            "max_cosine": round(self.max_cosine, 6),
            "margin": round(self.margin, 6),
            "energy": round(self.energy, 6),
            "mahalanobis_dist": round(self.mahalanobis_dist, 6),
            "oos_score": round(self.oos_score, 6),
            "oos_reason": self.oos_reason,
            "hygiene": self.hygiene.to_dict() if self.hygiene is not None else None,
        }


def _unusable_ocr_decision(hyg: HygieneResult, q_hat: float | None) -> RoutingDecision:
    return RoutingDecision(
        mode="oos_review",
        status="unusable_ocr",
        predicted_label=None,
        top1_label=None,
        conformal_set=(),
        set_size=0,
        top1_prob=0.0,
        set_prob_mass=0.0,
        q_hat=q_hat,
        locked_schema=None,
        max_cosine=0.0,
        margin=0.0,
        energy=0.0,
        mahalanobis_dist=0.0,
        oos_score=1.0,
        oos_reason=f"unusable_ocr:{hyg.reason}",
        hygiene=hyg,
    )


def route_with_croq(
    probs: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    croq_router: ConformalGrammarRouter,
    *,
    is_oos: Sequence[bool] | np.ndarray | bool | None = None,
    oos_reasons: Sequence[str | None] | None = None,
    base_schema: Mapping[str, Any] | str | None = None,
    field_name: str | None = None,
    max_union_k: int = 4,
    oos_label: str = "oos",
    max_cosine: Sequence[float] | np.ndarray | None = None,
    margin: Sequence[float] | np.ndarray | None = None,
    energy: Sequence[float] | np.ndarray | None = None,
    mahalanobis_dist: Sequence[float] | np.ndarray | None = None,
    oos_score: Sequence[float] | np.ndarray | None = None,
    hygiene_results: Sequence[HygieneResult | None] | None = None,
    q_hat_overrides: Sequence[float | None] | None = None,
) -> list[RoutingDecision]:
    """Convert calibrated class probabilities and optional OOS flags into CROQ union-schema decisions.

    Rules:
      - ``|C(x)| == 1`` and not OOS -> ``mode="locked_singleton"`` (optional 1-enum schema).
      - ``2 <= |C(x)| <= max_union_k`` (default 4) and not OOS -> ``mode="union_schema"``
        (optional compact enum schema via ``build_enum_locked_schema`` for constrained decoding).
      - ``|C(x)| == 0`` or ``|C(x)| > max_union_k`` or OOS gate triggered -> ``mode="oos_review"``.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != len(croq_router.labels):
        raise ValueError(
            f"Expected probs shape [N, {len(croq_router.labels)}], got {arr.shape}"
        )
    if int(max_union_k) < 1:
        raise ValueError(f"max_union_k must be >= 1, got {max_union_k}")

    n = int(arr.shape[0])
    if is_oos is None:
        oos_flags = [False] * n
    elif isinstance(is_oos, (bool, np.bool_)):
        oos_flags = [bool(is_oos)] * n
    else:
        oos_flags = [bool(x) for x in is_oos]
        if len(oos_flags) != n:
            raise ValueError(f"is_oos length ({len(oos_flags)}) != probs rows ({n})")

    if q_hat_overrides is not None and len(q_hat_overrides) != n:
        raise ValueError(f"q_hat_overrides length ({len(q_hat_overrides)}) != probs rows ({n})")

    eff_field = croq_router.field_name if field_name is None else str(field_name)
    decisions: list[RoutingDecision] = []

    for i in range(n):
        q_ov = None if q_hat_overrides is None else q_hat_overrides[i]
        c_dec = croq_router.route_one(arr[i], q_hat_override=q_ov)
        hyg = hygiene_results[i] if hygiene_results is not None else None
        mc = float(max_cosine[i]) if max_cosine is not None else 0.0
        mg = float(margin[i]) if margin is not None else 0.0
        en = float(energy[i]) if energy is not None else 0.0
        mh = float(mahalanobis_dist[i]) if mahalanobis_dist is not None else 0.0
        os_val = float(oos_score[i]) if oos_score is not None else (1.0 if oos_flags[i] else 0.0)
        reason_i = oos_reasons[i] if oos_reasons is not None else None

        if hyg is not None and not hyg.is_usable:
            decisions.append(_unusable_ocr_decision(hyg, c_dec.q_hat))
            continue

        if oos_flags[i]:
            decisions.append(
                RoutingDecision(
                    mode="oos_review",
                    status="oos",
                    predicted_label=oos_label,
                    top1_label=c_dec.top1_label,
                    conformal_set=c_dec.allowed_set,
                    set_size=c_dec.set_size,
                    top1_prob=c_dec.top1_prob,
                    set_prob_mass=c_dec.set_prob_mass,
                    q_hat=c_dec.q_hat,
                    locked_schema=None,
                    max_cosine=mc,
                    margin=mg,
                    energy=en,
                    mahalanobis_dist=mh,
                    oos_score=os_val,
                    oos_reason=reason_i or "oos_gate",
                    hygiene=hyg,
                )
            )
            continue

        n_set = c_dec.set_size
        if n_set == 1:
            mode: RoutingMode = "locked_singleton"
            status: DecisionStatus = "ok"
            pred_lbl: str | None = c_dec.allowed_set[0]
            locked = (
                build_enum_locked_schema(base_schema, eff_field, [c_dec.allowed_set[0]])
                if base_schema is not None
                else None
            )
            out_reason = None
        elif 2 <= n_set <= int(max_union_k):
            mode = "union_schema"
            status = "ok"
            pred_lbl = c_dec.top1_label
            locked = (
                build_enum_locked_schema(base_schema, eff_field, sorted(c_dec.allowed_set))
                if base_schema is not None
                else None
            )
            out_reason = None
        else:
            mode = "oos_review"
            status = "oos"
            pred_lbl = oos_label
            locked = None
            out_reason = "empty_conformal_set" if n_set == 0 else "conformal_set_too_wide"

        decisions.append(
            RoutingDecision(
                mode=mode,
                status=status,
                predicted_label=pred_lbl,
                top1_label=c_dec.top1_label,
                conformal_set=c_dec.allowed_set,
                set_size=n_set,
                top1_prob=c_dec.top1_prob,
                set_prob_mass=c_dec.set_prob_mass,
                q_hat=c_dec.q_hat,
                locked_schema=locked,
                max_cosine=mc,
                margin=mg,
                energy=en,
                mahalanobis_dist=mh,
                oos_score=os_val,
                oos_reason=out_reason,
                hygiene=hyg,
            )
        )
    return decisions


def _fit_balanced_logistic(
    x_mat: np.ndarray,
    y_bin: np.ndarray,
    *,
    prior_w: np.ndarray,
    reg: float = 1.0,
    max_iter: int = 60,
) -> tuple[np.ndarray, float]:
    """Fit damped-Newton L2-regularized balanced logistic regression anchored toward `prior_w`."""
    n, d = x_mat.shape
    y = y_bin.astype(np.float64)
    n_pos = int(np.sum(y == 1.0))
    n_neg = n - n_pos
    sample_w = np.where(y == 1.0, float(n) / float(2 * max(1, n_pos)), float(n) / float(2 * max(1, n_neg)))

    w = np.asarray(prior_w, dtype=np.float64).copy()
    b = 0.0
    reg_f = max(1e-4, float(reg))
    eye_d = np.eye(d + 1, dtype=np.float64)
    eye_d[-1, -1] = 1e-4  # Minimal penalty on intercept so class balance governs bias.

    X_aug = np.concatenate([x_mat, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.concatenate([w, np.array([b], dtype=np.float64)])
    prior_theta = np.concatenate([prior_w, np.array([0.0], dtype=np.float64)])

    for _ in range(max_iter):
        z = np.clip(X_aug @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = sample_w * (p - y)
        grad = X_aug.T @ diff + reg_f * (theta - prior_theta)
        grad[-1] = float(np.sum(diff)) + 1e-4 * theta[-1]
        weights = np.maximum(sample_w * p * (1.0 - p), 1e-5)
        hess = (X_aug * weights[:, None]).T @ X_aug + reg_f * eye_d
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        max_step = float(np.max(np.abs(step)))
        if max_step > 2.0:
            step = step * (2.0 / max_step)
        theta -= 0.75 * step
        if max_step < 1e-6:
            break

    return theta[:-1].astype(np.float64), float(theta[-1])


def _select_oos_threshold(
    oos_scores: np.ndarray,
    y_oos: np.ndarray,
    *,
    policy: OosPolicy,
    target_oos_far: float,
    max_inscope_false_reject: float,
    in_scope_oos_quantile: float,
) -> float:
    """Select OOS score cutoff (`is_oos = score >= threshold`) without leakage."""
    y = y_oos.astype(np.int64).reshape(-1)
    s = oos_scores.astype(np.float64).reshape(-1)
    is_oos_mask = y == 1
    is_in_mask = y == 0
    n_oos = int(np.sum(is_oos_mask))
    n_in = int(np.sum(is_in_mask))

    if n_oos == 0 or policy == "in_scope_quantile":
        if n_in == 0:
            return 0.5
        q = float(np.clip(1.0 - float(in_scope_oos_quantile), 0.0, 1.0))
        return float(np.clip(np.quantile(s[is_in_mask], q) + 1e-6, 1e-6, 1.0 - 1e-6))

    if policy in ("youden", "macro_f1", "f1"):
        return fit_oos_threshold(s, y, metric=policy, fallback_threshold=0.5)

    # Prior-shift invariant Neyman-Pearson ("target_far") selection:
    # `is_oos = (s >= tau)`, so lower `tau` reduces OOS false accepts at cost of in-scope rejection.
    if n_in == 0:
        oos_sorted = np.sort(s[is_oos_mask])
        idx = min(n_oos - 1, max(0, int(math.floor(n_oos * float(target_oos_far)))))
        return float(np.clip(oos_sorted[idx] - 1e-6, 1e-6, 1.0 - 1e-6))

    s_sorted = np.unique(np.sort(s))
    cands: list[float] = [float(np.clip(s_sorted[0] - 1e-4, 1e-6, 1.0 - 1e-6))]
    for j in range(len(s_sorted) - 1):
        cands.append(float(np.clip(0.5 * (s_sorted[j] + s_sorted[j + 1]), 1e-6, 1.0 - 1e-6)))
    cands.append(float(np.clip(s_sorted[-1] + 1e-4, 1e-6, 1.0 - 1e-6)))

    s_oos_vals = s[is_oos_mask]
    s_in_vals = s[is_in_mask]
    evals: list[tuple[float, float, float, float]] = []
    for tau in cands:
        far = float(np.mean(s_oos_vals < tau))
        in_fr = float(np.mean(s_in_vals >= tau))
        youden = (1.0 - far) + (1.0 - in_fr) - 1.0
        evals.append((tau, far, in_fr, youden))

    # Prefer highest tau (max in-scope coverage) meeting both target FAR and max in-scope false-reject.
    feasible = [row for row in evals if row[1] <= float(target_oos_far) + 1e-12 and row[2] <= float(max_inscope_false_reject) + 1e-12]
    if feasible:
        best_tau = max(feasible, key=lambda r: (r[0], r[3]))[0]
        return float(best_tau)

    # Fallback 1: minimize OOS false-accept within max_inscope_false_reject cap.
    within_fr = [row for row in evals if row[2] <= float(max_inscope_false_reject) + 1e-12]
    if within_fr:
        min_far = min(r[1] for r in within_fr)
        near_min = [r for r in within_fr if r[1] <= min_far + 1e-12]
        return float(max(near_min, key=lambda r: (r[3], r[0]))[0])

    # Fallback 2: Youden optimum (prior-shift invariant balanced operating point).
    return fit_oos_threshold(s, y, metric="youden", fallback_threshold=0.5)


def compute_oas_shrinkage_from_traces(
    tr_s: float,
    tr_s2: float,
    dim: int,
    dof: int,
) -> float:
    """Compute parameter-free Chen et al. (2010) Eq. (23) OAS shrinkage coefficient in FP64.

    For sample covariance ``S = (1 / dof) R^T R`` with ``dim`` dimensions and ``dof`` effective
    degrees of freedom, ``tr(S) = tr(R R^T) / dof`` and ``tr(S^2) = ||R R^T||_F^2 / dof^2`` are
    algebraically identical whether formed from the ``n x n`` Gram matrix ``R R^T`` or the
    ``D x D`` covariance matrix ``S``.
    """
    d = int(dim)
    nu = int(dof)
    if d < 1:
        raise ValueError(f"dim must be >= 1, got {dim!r}")
    if nu < 1:
        raise ValueError(f"dof must be >= 1, got {dof!r}")
    ts = float(tr_s)
    ts2 = float(tr_s2)
    if not (math.isfinite(ts) and math.isfinite(ts2)):
        raise ValueError(f"tr_s and tr_s2 must be finite, got tr_s={tr_s!r}, tr_s2={tr_s2!r}")
    if d <= 1 or ts <= 0.0:
        return 1.0
    p = float(d)
    denom_inner = ts2 - (ts * ts) / p
    if denom_inner <= 1e-30 * max(ts2, 1.0):
        return 1.0
    num = (1.0 - 2.0 / p) * ts2 + ts * ts
    den = (float(nu) + 1.0 - 2.0 / p) * denom_inner
    if den <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, num / den)))


@dataclass(frozen=True)
class OasPrecisionModel:
    """Exact FP64 Oracle Approximating Shrinkage (OAS) precision operator.

    When ``mode == "oas_woodbury"`` (``n < D``), stores ``woodbury_factor`` ``M`` of shape
    ``[n, D]`` satisfying the exact Sherman-Morrison-Woodbury identity:
    ``Sigma_OAS^{-1} = inv_alpha * I_D - M^T M``, where ``Sigma_OAS = alpha * I_D + beta * R^T R``,
    ``alpha = rho * mu``, ``beta = (1 - rho) / dof``, and ``M = sqrt(beta / alpha) * L_A^{-1} R``
    with ``L_A L_A^T = alpha * I_n + beta * R R^T``.
    """

    mode: Literal["oas_woodbury", "oas_dense", "isotropic"]
    dim: int
    n_samples: int
    dof: int
    rho: float
    mu: float
    alpha: float
    inv_alpha: float
    woodbury_factor: np.ndarray | None = None
    precision_matrix: np.ndarray | None = None

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply exact FP64 ``Sigma_OAS^{-1}`` to rows of ``x`` (`[D]` or `[B, D]`)."""
        arr = np.asarray(x, dtype=np.float64)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        if arr.ndim != 2 or int(arr.shape[1]) != self.dim:
            raise ValueError(f"Expected shape [B, {self.dim}] or [{self.dim}], got {arr.shape}")
        if self.mode == "oas_dense" and self.precision_matrix is not None:
            out = arr @ self.precision_matrix
        elif self.mode == "oas_woodbury" and self.woodbury_factor is not None and self.woodbury_factor.shape[0] > 0:
            xm = arr @ self.woodbury_factor.T
            out = self.inv_alpha * arr - xm @ self.woodbury_factor
        else:
            out = self.inv_alpha * arr
        return out[0] if squeeze else out

    def mahalanobis_d2(self, queries: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Compute exact FP64 squared Mahalanobis distances ``[B, K]`` to ``centers``."""
        q64 = np.asarray(queries, dtype=np.float64)
        c64 = np.asarray(centers, dtype=np.float64)
        if q64.ndim == 1:
            q64 = q64[None, :]
        if c64.ndim == 1:
            c64 = c64[None, :]
        if q64.ndim != 2 or c64.ndim != 2 or q64.shape[1] != self.dim or c64.shape[1] != self.dim:
            raise ValueError(f"Expected 2D arrays with width {self.dim}, got {q64.shape} and {c64.shape}")

        if self.mode == "oas_dense" and self.precision_matrix is not None:
            qp = q64 @ self.precision_matrix
            cp = c64 @ self.precision_matrix
            qq = np.sum(qp * q64, axis=1, keepdims=True)
            cc = np.sum(cp * c64, axis=1, keepdims=True).T
            return np.maximum(0.0, qq + cc - 2.0 * (qp @ c64.T))

        q_norm2 = np.sum(q64 * q64, axis=1, keepdims=True)
        c_norm2 = np.sum(c64 * c64, axis=1, keepdims=True).T
        qc = q64 @ c64.T
        if self.mode == "oas_woodbury" and self.woodbury_factor is not None and self.woodbury_factor.shape[0] > 0:
            qm = q64 @ self.woodbury_factor.T
            cm = c64 @ self.woodbury_factor.T
            q_w = self.inv_alpha * q_norm2 - np.sum(qm * qm, axis=1, keepdims=True)
            c_w = self.inv_alpha * c_norm2 - np.sum(cm * cm, axis=1, keepdims=True).T
            cross = self.inv_alpha * qc - qm @ cm.T
            return np.maximum(0.0, q_w + c_w - 2.0 * cross)

        return np.maximum(0.0, self.inv_alpha * (q_norm2 + c_norm2 - 2.0 * qc))

    def to_dense_precision(self) -> np.ndarray:
        """Materialize exact FP64 dense ``[D, D]`` precision matrix ``Sigma_OAS^{-1}``."""
        if self.mode == "oas_dense" and self.precision_matrix is not None:
            return self.precision_matrix.copy()
        prec = self.inv_alpha * np.eye(self.dim, dtype=np.float64)
        if self.mode == "oas_woodbury" and self.woodbury_factor is not None and self.woodbury_factor.shape[0] > 0:
            prec = prec - (self.woodbury_factor.T @ self.woodbury_factor)
            prec = 0.5 * (prec + prec.T)
        return prec

    def precision_nbytes(self, dtype: Any = np.float32) -> int:
        """Return byte footprint of stored precision parameters under ``dtype``."""
        itemsize = int(np.dtype(dtype).itemsize)
        if self.mode == "oas_dense" and self.precision_matrix is not None:
            return int(self.dim * self.dim * itemsize)
        if self.mode == "oas_woodbury" and self.woodbury_factor is not None:
            return int(self.woodbury_factor.size * itemsize)
        return 0


def fit_oas_precision_fp64(
    residuals: np.ndarray,
    dof: int,
    *,
    force_mode: Literal["auto", "woodbury", "dense"] = "auto",
    eps_floor: float = 1e-12,
) -> OasPrecisionModel:
    """Fit exact parameter-free FP64 OAS precision via ``O(n^2 D)`` Gram+Woodbury or dense Cholesky.

    - ``force_mode="auto"`` chooses Gram+Woodbury whenever ``n < D`` and dense Cholesky when ``n >= D``.
    - Both paths compute identical ``tr(S)``, ``tr(S^2)``, ``rho_OAS``, and ``Sigma_OAS^{-1}``.
    """
    if force_mode not in ("auto", "woodbury", "dense"):
        raise ValueError(f"Unsupported force_mode={force_mode!r}")
    r64 = np.asarray(residuals, dtype=np.float64)
    if r64.ndim != 2 or int(r64.shape[1]) < 1:
        raise ValueError(f"Expected 2D residuals [n, D] with D >= 1, got shape {r64.shape}")
    if not bool(np.all(np.isfinite(r64))):
        raise ValueError("residuals contain NaN or Inf")
    n, d = int(r64.shape[0]), int(r64.shape[1])
    nu = max(1, int(dof))
    floor = max(1e-30, float(eps_floor))

    if n == 0:
        return OasPrecisionModel(
            mode="isotropic",
            dim=d,
            n_samples=0,
            dof=nu,
            rho=1.0,
            mu=0.0,
            alpha=1.0,
            inv_alpha=1.0,
            woodbury_factor=np.zeros((0, d), dtype=np.float64),
            precision_matrix=(np.eye(d, dtype=np.float64) if force_mode == "dense" else None),
        )

    use_woodbury = (n < d) if force_mode == "auto" else (force_mode == "woodbury")

    if use_woodbury:
        gram = r64 @ r64.T
        gram = 0.5 * (gram + gram.T)
        tr_s = float(np.trace(gram)) / float(nu)
        tr_s2 = float(np.sum(gram * gram)) / float(nu * nu)
        mu = tr_s / float(d)
        rho = compute_oas_shrinkage_from_traces(tr_s, tr_s2, d, nu)
        alpha = rho * mu
        if alpha <= floor:
            eff_alpha = 1.0 if mu <= floor else max(alpha, floor)
            return OasPrecisionModel(
                mode="isotropic",
                dim=d,
                n_samples=n,
                dof=nu,
                rho=1.0,
                mu=mu,
                alpha=eff_alpha,
                inv_alpha=1.0 / eff_alpha,
                woodbury_factor=np.zeros((0, d), dtype=np.float64),
            )
        beta = (1.0 - rho) / float(nu)
        if beta <= 1e-30:
            return OasPrecisionModel(
                mode="isotropic",
                dim=d,
                n_samples=n,
                dof=nu,
                rho=rho,
                mu=mu,
                alpha=alpha,
                inv_alpha=1.0 / alpha,
                woodbury_factor=np.zeros((0, d), dtype=np.float64),
            )
        a_mat = beta * gram
        a_mat[np.diag_indices(n)] += alpha
        a_mat = 0.5 * (a_mat + a_mat.T)
        l_a = np.linalg.cholesky(a_mat)
        inv_l = np.linalg.inv(l_a)
        inv_l *= math.sqrt(beta / alpha)
        m_mat = inv_l @ r64
        return OasPrecisionModel(
            mode="oas_woodbury",
            dim=d,
            n_samples=n,
            dof=nu,
            rho=rho,
            mu=mu,
            alpha=alpha,
            inv_alpha=1.0 / alpha,
            woodbury_factor=np.ascontiguousarray(m_mat, dtype=np.float64),
        )

    s_mat = (r64.T @ r64) / float(nu)
    s_mat = 0.5 * (s_mat + s_mat.T)
    tr_s = float(np.trace(s_mat))
    tr_s2 = float(np.sum(s_mat * s_mat))
    mu = tr_s / float(d)
    rho = compute_oas_shrinkage_from_traces(tr_s, tr_s2, d, nu)
    alpha = rho * mu
    if alpha <= floor:
        eff_alpha = 1.0 if mu <= floor else max(alpha, floor)
        inv_a = 1.0 / eff_alpha
        return OasPrecisionModel(
            mode="oas_dense" if force_mode == "dense" else "isotropic",
            dim=d,
            n_samples=n,
            dof=nu,
            rho=1.0,
            mu=mu,
            alpha=eff_alpha,
            inv_alpha=inv_a,
            woodbury_factor=(None if force_mode == "dense" else np.zeros((0, d), dtype=np.float64)),
            precision_matrix=(inv_a * np.eye(d, dtype=np.float64) if force_mode == "dense" else None),
        )
    if (1.0 - rho) <= 1e-30:
        inv_a = 1.0 / alpha
        return OasPrecisionModel(
            mode="oas_dense" if force_mode == "dense" else "isotropic",
            dim=d,
            n_samples=n,
            dof=nu,
            rho=rho,
            mu=mu,
            alpha=alpha,
            inv_alpha=inv_a,
            woodbury_factor=(None if force_mode == "dense" else np.zeros((0, d), dtype=np.float64)),
            precision_matrix=(inv_a * np.eye(d, dtype=np.float64) if force_mode == "dense" else None),
        )
    sigma = (1.0 - rho) * s_mat
    sigma[np.diag_indices(d)] += alpha
    sigma = 0.5 * (sigma + sigma.T)
    prec = np.linalg.inv(sigma)
    prec = 0.5 * (prec + prec.T)
    return OasPrecisionModel(
        mode="oas_dense",
        dim=d,
        n_samples=n,
        dof=nu,
        rho=rho,
        mu=mu,
        alpha=alpha,
        inv_alpha=1.0 / alpha,
        precision_matrix=np.ascontiguousarray(prec, dtype=np.float64),
    )


class FewShotPrototypeRouter:
    """Few-shot 512d MRL INT8 prototype router with multi-signal OOS gate and CROQ union schemas.

    ``LayaAneBackend`` and ``LabelRetrievalChoice`` (`fast_decision_models.label_router`) stay
    dedicated exclusively to 0-example zero-shot labels. ``FewShotPrototypeRouter`` is used whenever
    labelled few-shot examples exist for each class.
    """

    def __init__(
        self,
        *,
        mrl_dim: int | None = 512,
        use_int8: bool = True,
        covariance_mode: CovarianceMode = "auto",
        scoring_metric: ScoringMetric = "auto",
        cov_shrinkage: float = 0.15,
        energy_temperature: float | None = None,
        croq_alpha: float = 0.05,
        croq_score_mode: ScoreMode = "lac",
        max_union_k: int = 4,
        k_reg: int = 4,
        lam: float = 0.05,
        oos_label: str = "oos",
        oos_policy: OosPolicy = "target_far",
        target_oos_far: float = 0.08,
        max_inscope_false_reject: float = 0.12,
        in_scope_oos_quantile: float = 0.02,
        enable_hygiene: bool = True,
        min_alpha_chars: int = 24,
        hygiene_kwargs: Mapping[str, Any] | None = None,
        field_name: str = "category",
        encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        online_conformal: OnlineConformalConfig | None = None,
        group_conformal_mode: GroupConformalMode = "none",
        min_group_cal_size: int = 10,
    ) -> None:
        if mrl_dim is not None and int(mrl_dim) <= 0:
            raise ValueError(f"mrl_dim must be positive or None, got {mrl_dim!r}")
        if covariance_mode not in ("auto", "oas_woodbury", "diag", "full", "none"):
            raise ValueError(f"Unsupported covariance_mode={covariance_mode!r}")
        if scoring_metric not in ("auto", "cosine", "mahalanobis"):
            raise ValueError(f"Unsupported scoring_metric={scoring_metric!r}")
        if not (0.0 <= float(cov_shrinkage) <= 1.0):
            raise ValueError(f"cov_shrinkage must lie in [0, 1], got {cov_shrinkage!r}")
        if int(max_union_k) < 1:
            raise ValueError(f"max_union_k must be >= 1, got {max_union_k!r}")
        if (
            isinstance(croq_alpha, bool)
            or not math.isfinite(float(croq_alpha))
            or not (0.0 < float(croq_alpha) < 1.0)
        ):
            raise ValueError(f"croq_alpha must lie strictly in (0, 1), got {croq_alpha!r}")
        if group_conformal_mode not in VALID_GROUP_CONFORMAL_MODES:
            raise ValueError(
                f"Unsupported group_conformal_mode={group_conformal_mode!r}; "
                f"choose from {VALID_GROUP_CONFORMAL_MODES}"
            )
        if online_conformal is not None and not isinstance(online_conformal, OnlineConformalConfig):
            raise TypeError(
                f"online_conformal must be OnlineConformalConfig or None, got {type(online_conformal).__name__}"
            )
        if online_conformal is not None and abs(float(online_conformal.alpha) - float(croq_alpha)) > 1e-12:
            raise ValueError(
                f"online_conformal.alpha ({online_conformal.alpha}) must match croq_alpha ({croq_alpha})."
            )
        if isinstance(min_group_cal_size, bool) or int(min_group_cal_size) < 2:
            raise ValueError(f"min_group_cal_size must be >= 2, got {min_group_cal_size!r}")

        self.mrl_dim = int(mrl_dim) if mrl_dim is not None else None
        self.use_int8 = bool(use_int8)
        self.covariance_mode: CovarianceMode = covariance_mode
        self.scoring_metric: ScoringMetric = scoring_metric
        self.cov_shrinkage = float(cov_shrinkage)
        self.energy_temperature = float(energy_temperature) if energy_temperature is not None else None
        self.croq_alpha = float(croq_alpha)
        self.croq_score_mode: ScoreMode = croq_score_mode
        self.max_union_k = int(max_union_k)
        self.k_reg = int(k_reg)
        self.lam = float(lam)
        self.oos_label = str(oos_label)
        self.oos_policy: OosPolicy = oos_policy
        self.target_oos_far = float(target_oos_far)
        self.max_inscope_false_reject = float(max_inscope_false_reject)
        self.in_scope_oos_quantile = float(in_scope_oos_quantile)
        self.enable_hygiene = bool(enable_hygiene)
        self.min_alpha_chars = int(min_alpha_chars)
        self.hygiene_kwargs = dict(hygiene_kwargs) if hygiene_kwargs is not None else {}
        self.field_name = str(field_name)
        self.encode_fn = encode_fn
        self.online_conformal: OnlineConformalConfig | None = online_conformal
        self.group_conformal_mode: GroupConformalMode = group_conformal_mode
        self.min_group_cal_size: int = int(min_group_cal_size)

        # Fitted state
        self.labels_: tuple[str, ...] = ()
        self._label_to_idx: dict[str, int] = {}
        self.dim_: int = 0
        self.raw_dim_: int = 0
        self.centroids_f32_: np.ndarray | None = None
        self.centroids_i8_: np.ndarray | None = None
        self.centroid_scales_f16_: np.ndarray | None = None
        self._eff_centroids_: np.ndarray | None = None
        self._mahal_centroids_: np.ndarray | None = None
        self.resolved_cov_mode_: str = "none"
        self.resolved_scoring_metric_: Literal["cosine", "mahalanobis"] = "cosine"
        self.oas_rho_: float | None = None
        self.oas_alpha_: float | None = None
        self.woodbury_inv_alpha_: float | None = None
        self.woodbury_factor_: np.ndarray | None = None
        self._woodbury_cm_: np.ndarray | None = None
        self.precision_diag_: np.ndarray | None = None
        self.precision_matrix_: np.ndarray | None = None
        self._prec_centroids_: np.ndarray | None = None
        self._centroid_weighted_norms_: np.ndarray | None = None

        # Calibrated OOS & CROQ state
        self.temperature_: float = 0.08
        self._eff_energy_temp_: float = 0.08
        self.oos_feat_mean_: np.ndarray | None = None
        self.oos_feat_std_: np.ndarray | None = None
        self.oos_weights_: np.ndarray = np.array([1.0, 0.75, 0.25, 1.0], dtype=np.float64)
        self.oos_bias_: float = 0.0
        self.oos_threshold_: float = 0.5
        self.croq_router_: ConformalGrammarRouter | None = None
        self.group_croq_router_: BatchGroupConformalRouter | None = None
        self.online_controller_: OnlineConformalController | None = None
        self.fit_stats_: dict[str, Any] = {}

    def check_hygiene(self, text: str | None) -> HygieneResult:
        """Run Tier-0 OCR/encoding hygiene check with the router's configured thresholds."""
        return check_text_hygiene(
            text,
            min_alpha_chars=self.min_alpha_chars,
            **self.hygiene_kwargs,
        )

    def _prepare_vectors(self, vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D embeddings, got shape {arr.shape}")
        if arr.shape[1] < self.dim_:
            raise ValueError(f"Embedding width {arr.shape[1]} < router dim {self.dim_}")
        return truncate_and_normalize(arr, self.dim_)

    def _filter_by_hygiene(
        self,
        texts: Sequence[str] | None,
        embeddings: np.ndarray | None,
        *,
        encode_if_missing: bool,
    ) -> tuple[list[int], list[HygieneResult | None], np.ndarray]:
        if texts is None:
            if embeddings is None:
                raise ValueError("Provide at least one of `embeddings` or `texts`.")
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            n = int(arr.shape[0])
            return list(range(n)), [None] * n, arr

        n = len(texts)
        if embeddings is not None:
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.shape[0] != n:
                raise ValueError(f"texts length ({n}) != embeddings rows ({arr.shape[0]})")
        else:
            arr = None

        hyg_list: list[HygieneResult | None] = []
        usable_indices: list[int] = []
        if self.enable_hygiene:
            for idx, txt in enumerate(texts):
                res = self.check_hygiene(txt)
                hyg_list.append(res)
                if res.is_usable:
                    usable_indices.append(idx)
        else:
            hyg_list = [None] * n
            usable_indices = list(range(n))

        if arr is not None:
            usable_emb = arr[usable_indices] if usable_indices else np.empty((0, arr.shape[1]), dtype=np.float32)
            return usable_indices, hyg_list, usable_emb

        if not encode_if_missing or self.encode_fn is None:
            raise ValueError("`encode_fn` is required when `embeddings` is None.")
        if not usable_indices:
            dim_out = self.dim_ if self.dim_ > 0 else (self.mrl_dim or 512)
            return usable_indices, hyg_list, np.empty((0, dim_out), dtype=np.float32)

        usable_texts = [texts[i] for i in usable_indices]
        encoded = np.asarray(self.encode_fn(usable_texts), dtype=np.float32)
        if encoded.ndim == 1:
            encoded = encoded[None, :]
        if encoded.shape[0] != len(usable_indices):
            raise ValueError(
                f"encode_fn returned {encoded.shape[0]} rows for {len(usable_indices)} usable texts"
            )
        return usable_indices, hyg_list, encoded

    def fit(
        self,
        support_embeddings: np.ndarray | None = None,
        support_labels: Sequence[str] = (),
        *,
        support_texts: Sequence[str] | None = None,
        label_name_embeddings: Mapping[str, np.ndarray] | None = None,
        label_name_weight: float = 1.0,
        dev_embeddings: np.ndarray | None = None,
        dev_labels: Sequence[str] | None = None,
        dev_texts: Sequence[str] | None = None,
        dev_groups: Sequence[str | Sequence[str] | None] | None = None,
    ) -> "FewShotPrototypeRouter":
        """Fit L2-normalized MRL INT8 class prototypes and pooled Mahalanobis precision."""
        usable_idx, hyg_res, usable_raw = self._filter_by_hygiene(
            support_texts, support_embeddings, encode_if_missing=True
        )
        n_total_sup = len(support_texts) if support_texts is not None else int(np.asarray(support_embeddings).shape[0])
        if len(support_labels) != n_total_sup:
            raise ValueError(f"support_labels length ({len(support_labels)}) != support rows ({n_total_sup})")
        if len(usable_idx) == 0:
            raise ValueError("No usable support examples remained after hygiene filtering.")

        self.raw_dim_ = int(usable_raw.shape[1])
        self.dim_ = min(self.mrl_dim, self.raw_dim_) if self.mrl_dim is not None else self.raw_dim_
        sup_trunc = self._prepare_vectors(usable_raw)
        sup_lbls = [str(support_labels[i]) for i in usable_idx]

        # Exclude reserved oos_label from prototype construction.
        in_mask = [i for i, lbl in enumerate(sup_lbls) if lbl != self.oos_label]
        if not in_mask:
            raise ValueError("No non-OOS support examples available to fit class prototypes.")

        sup_in = sup_trunc[in_mask]
        lbl_in = [sup_lbls[i] for i in in_mask]
        unique_labels = tuple(sorted(set(lbl_in)))
        self.labels_ = unique_labels
        self._label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        n_cls = len(unique_labels)

        y_idx = np.array([self._label_to_idx[lbl] for lbl in lbl_in], dtype=np.int64)
        raw_centroids = np.zeros((n_cls, self.dim_), dtype=np.float32)
        sup_means = np.zeros((n_cls, self.dim_), dtype=np.float64)
        mean_centroids = np.zeros((n_cls, self.dim_), dtype=np.float32)
        counts = np.zeros(n_cls, dtype=np.int64)
        for ci, lbl in enumerate(unique_labels):
            cls_vecs = sup_in[y_idx == ci]
            counts[ci] = int(cls_vecs.shape[0])
            sum_v = np.sum(cls_vecs, axis=0, dtype=np.float64)
            denom = float(cls_vecs.shape[0])
            sup_means[ci] = sum_v / max(1e-12, denom)
            if label_name_embeddings is not None and lbl in label_name_embeddings:
                nm_v = truncate_and_normalize(
                    np.asarray(label_name_embeddings[lbl], dtype=np.float32).reshape(1, -1),
                    self.dim_,
                )[0]
                w_nm = float(label_name_weight)
                sum_v = sum_v + w_nm * nm_v.astype(np.float64)
                denom += w_nm
            mean_v = (sum_v / max(1e-12, denom)).astype(np.float32)
            mean_centroids[ci] = mean_v
            raw_centroids[ci] = truncate_and_normalize(mean_v, self.dim_)

        self.centroids_f32_ = raw_centroids
        q_i8, q_sc = quantize_int8_symmetric(raw_centroids)
        self.centroids_i8_ = q_i8
        self.centroid_scales_f16_ = q_sc
        self._eff_centroids_ = dequantize_int8_symmetric(q_i8, q_sc) if self.use_int8 else raw_centroids

        # Pooled shrunk Mahalanobis precision over centered support residuals.
        self._fit_covariance(
            sup_in,
            y_idx,
            counts,
            sup_means=sup_means,
            mean_centroids=mean_centroids,
        )
        if self.scoring_metric == "cosine":
            self.resolved_scoring_metric_ = "cosine"
        elif self.scoring_metric == "mahalanobis":
            self.resolved_scoring_metric_ = "mahalanobis" if self.resolved_cov_mode_ != "none" else "cosine"
        else:
            self.resolved_scoring_metric_ = (
                "mahalanobis" if self.resolved_cov_mode_ in ("oas_woodbury", "oas_dense") else "cosine"
            )

        # Initialize default CROQ router with a sensible neutral quantile prior to dev calibration.
        self.croq_router_ = ConformalGrammarRouter(
            self.labels_,
            field_name=self.field_name,
            alpha=self.croq_alpha,
            score_mode=self.croq_score_mode,
            max_lock_k=self.max_union_k,
            k_reg=self.k_reg,
            lam=self.lam,
            allow_empty=True,
            q_hat=1.0 - (1.0 / max(2, n_cls)),
        )

        self.group_croq_router_ = None
        self.online_controller_ = None

        self.fit_stats_ = {
            "n_support_total": n_total_sup,
            "n_support_usable": len(usable_idx),
            "n_support_hygiene_dropped": sum(1 for h in hyg_res if h is not None and not h.is_usable),
            "n_classes": n_cls,
            "dim": self.dim_,
            "raw_dim": self.raw_dim_,
            "resolved_cov_mode": self.resolved_cov_mode_,
            "resolved_scoring_metric": self.resolved_scoring_metric_,
            "oas_rho": self.oas_rho_,
            "oas_alpha": self.oas_alpha_,
            "precision_nbytes": self.precision_nbytes(),
        }

        if dev_embeddings is not None or dev_texts is not None:
            if dev_labels is None:
                raise ValueError("dev_labels must be provided alongside dev_embeddings/dev_texts.")
            self.calibrate(
                dev_embeddings=dev_embeddings,
                dev_labels=dev_labels,
                dev_texts=dev_texts,
                dev_groups=dev_groups,
            )
        else:
            # Initialize feature scaler cleanly from support in-scope rows.
            self._init_default_oos_stats(sup_in)
            if self.online_conformal is not None and self.croq_router_.q_hat is not None:
                init_q = (
                    raw_lac_to_smooth_q(self.croq_router_.q_hat)
                    if self.croq_router_.score_mode == "lac"
                    else float(self.croq_router_.q_hat)
                )
                self.online_controller_ = OnlineConformalController(self.online_conformal, init_q_hat=init_q)

        return self

    def precision_nbytes(self) -> int:
        """Return memory footprint in bytes of the active precision representation."""
        if self.resolved_cov_mode_ == "oas_woodbury" and self.woodbury_factor_ is not None:
            return int(self.woodbury_factor_.nbytes)
        if self.resolved_cov_mode_ in ("full", "oas_dense") and self.precision_matrix_ is not None:
            return int(self.precision_matrix_.nbytes)
        if self.resolved_cov_mode_ == "diag" and self.precision_diag_ is not None:
            return int(self.precision_diag_.nbytes)
        return 0

    def _fit_covariance(
        self,
        sup_in: np.ndarray,
        y_idx: np.ndarray,
        counts: np.ndarray,
        *,
        sup_means: np.ndarray | None = None,
        mean_centroids: np.ndarray | None = None,
    ) -> None:
        assert self._eff_centroids_ is not None
        self.precision_diag_ = None
        self.precision_matrix_ = None
        self._prec_centroids_ = None
        self._centroid_weighted_norms_ = None
        self.oas_rho_ = None
        self.oas_alpha_ = None
        self.woodbury_inv_alpha_ = None
        self.woodbury_factor_ = None
        self._woodbury_cm_ = None
        self._mahal_centroids_ = None

        if self.covariance_mode == "none":
            self.resolved_cov_mode_ = "none"
            return

        multi_classes = [ci for ci, c in enumerate(counts.tolist()) if c >= 2]
        if not multi_classes:
            self.resolved_cov_mode_ = "none"
            return

        keep_mask = np.isin(y_idx, multi_classes)
        n_res = int(np.sum(keep_mask))
        dof = max(1, n_res - len(multi_classes))

        eff_mode = self.covariance_mode
        if eff_mode == "auto":
            eff_mode = "oas_woodbury"

        if eff_mode == "oas_woodbury":
            # Center residuals around exact within-class arithmetic means (zero radial sphere bias)
            # and compute exact parameter-free OAS via O(n^2 D) Gram+Woodbury for n < D or dense
            # FP64 Cholesky when n >= D.
            if sup_means is not None:
                res_oas = sup_in[keep_mask].astype(np.float64) - sup_means[y_idx[keep_mask]]
            else:
                res_oas = (sup_in[keep_mask] - self._eff_centroids_[y_idx[keep_mask]]).astype(np.float64)
            mahal_c = (
                np.ascontiguousarray(mean_centroids, dtype=np.float32)
                if mean_centroids is not None
                else self._eff_centroids_
            )
            mahal_c64 = mahal_c.astype(np.float64)
            try:
                oas = fit_oas_precision_fp64(res_oas, dof, force_mode="auto")
            except np.linalg.LinAlgError:
                oas = None

            if oas is not None:
                self.oas_rho_ = float(oas.rho)
                self.oas_alpha_ = float(oas.alpha)
                self.woodbury_inv_alpha_ = float(oas.inv_alpha)
                self._mahal_centroids_ = mahal_c

                if oas.mode in ("oas_woodbury", "isotropic"):
                    m32 = (
                        np.ascontiguousarray(oas.woodbury_factor, dtype=np.float32)
                        if oas.woodbury_factor is not None
                        else np.zeros((0, self.dim_), dtype=np.float32)
                    )
                    self.woodbury_factor_ = m32
                    if m32.shape[0] > 0:
                        cm64 = mahal_c64 @ m32.astype(np.float64).T
                        self._woodbury_cm_ = np.ascontiguousarray(cm64, dtype=np.float64)
                        c_norms64 = oas.inv_alpha * np.sum(mahal_c64 * mahal_c64, axis=1) - np.sum(cm64 * cm64, axis=1)
                    else:
                        self._woodbury_cm_ = np.zeros((mahal_c.shape[0], 0), dtype=np.float64)
                        c_norms64 = oas.inv_alpha * np.sum(mahal_c64 * mahal_c64, axis=1)
                    self._centroid_weighted_norms_ = np.maximum(0.0, c_norms64).astype(np.float64)
                    self.resolved_cov_mode_ = "oas_woodbury"
                    return

                assert oas.precision_matrix is not None
                prec_f32 = np.ascontiguousarray(oas.precision_matrix, dtype=np.float32)
                self.precision_matrix_ = prec_f32
                prec_c64 = mahal_c64 @ oas.precision_matrix
                self._prec_centroids_ = np.ascontiguousarray(prec_c64, dtype=np.float32)
                self._centroid_weighted_norms_ = np.maximum(
                    0.0, np.sum(prec_c64 * mahal_c64, axis=1)
                ).astype(np.float64)
                self.resolved_cov_mode_ = "oas_dense"
                return
            eff_mode = "diag"

        res = (sup_in[keep_mask] - self._eff_centroids_[y_idx[keep_mask]]).astype(np.float64)

        if eff_mode == "full":
            cov = (res.T @ res) / float(dof)
            tr_mean = max(1e-6, float(np.trace(cov)) / float(self.dim_))
            sh = self.cov_shrinkage
            shrunk = (1.0 - sh) * cov + (sh * tr_mean + 1e-5) * np.eye(self.dim_, dtype=np.float64)
            try:
                prec = np.linalg.inv(shrunk)
                prec = 0.5 * (prec + prec.T)
                prec_f32 = np.ascontiguousarray(prec, dtype=np.float32)
                self.precision_matrix_ = prec_f32
                self._prec_centroids_ = np.ascontiguousarray(self._eff_centroids_ @ prec_f32, dtype=np.float32)
                self._centroid_weighted_norms_ = np.sum(
                    self._prec_centroids_ * self._eff_centroids_, axis=1
                ).astype(np.float32)
                self.resolved_cov_mode_ = "full"
                return
            except np.linalg.LinAlgError:
                eff_mode = "diag"

        var = np.sum(res * res, axis=0) / float(dof)
        mean_var = max(1e-6, float(np.mean(var)))
        sh = self.cov_shrinkage
        shrunk_var = (1.0 - sh) * var + sh * mean_var + 1e-6
        p_diag = (1.0 / shrunk_var).astype(np.float32)
        self.precision_diag_ = p_diag
        self._centroid_weighted_norms_ = np.sum(
            (self._eff_centroids_ * p_diag[None, :]) * self._eff_centroids_, axis=1
        ).astype(np.float32)
        self.resolved_cov_mode_ = "diag"

    def _compute_cos_mahal_and_d2(
        self,
        q_trunc: np.ndarray,
        cand_idx: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._eff_centroids_ is not None
        assert self.centroids_i8_ is not None and self.centroid_scales_f16_ is not None

        if cand_idx is None:
            c_i8 = self.centroids_i8_
            c_sc = self.centroid_scales_f16_
            c_eff = self._eff_centroids_
            c_mahal = self._mahal_centroids_ if self._mahal_centroids_ is not None else c_eff
            c_norms = self._centroid_weighted_norms_
            p_cent = self._prec_centroids_
            w_cm = self._woodbury_cm_
        else:
            c_i8 = self.centroids_i8_[cand_idx]
            c_sc = self.centroid_scales_f16_[cand_idx]
            c_eff = self._eff_centroids_[cand_idx]
            c_mahal = self._mahal_centroids_[cand_idx] if self._mahal_centroids_ is not None else c_eff
            c_norms = self._centroid_weighted_norms_[cand_idx] if self._centroid_weighted_norms_ is not None else None
            p_cent = self._prec_centroids_[cand_idx] if self._prec_centroids_ is not None else None
            w_cm = self._woodbury_cm_[cand_idx] if self._woodbury_cm_ is not None else None

        if self.use_int8:
            q_i8, q_sc = quantize_int8_symmetric(q_trunc)
            cos_sims = _int8_dot_scores(q_i8, q_sc, c_i8, c_sc)
        else:
            cos_sims = np.ascontiguousarray(q_trunc @ c_eff.T, dtype=np.float32)

        if (
            self.resolved_cov_mode_ == "oas_woodbury"
            and self.woodbury_factor_ is not None
            and self.woodbury_inv_alpha_ is not None
            and w_cm is not None
            and c_norms is not None
        ):
            inv_a = float(self.woodbury_inv_alpha_)
            q64 = q_trunc.astype(np.float64)
            c64 = c_mahal.astype(np.float64)
            q_norm2 = np.sum(q64 * q64, axis=1, keepdims=True)
            qc = q64 @ c64.T
            if self.woodbury_factor_.shape[0] > 0:
                qm = (q_trunc @ self.woodbury_factor_.T).astype(np.float64)
                q_w = inv_a * q_norm2 - np.sum(qm * qm, axis=1, keepdims=True)
                cross = inv_a * qc - qm @ w_cm.T
            else:
                q_w = inv_a * q_norm2
                cross = inv_a * qc
            d2 = np.maximum(0.0, q_w + c_norms[None, :] - 2.0 * cross)
            mahal = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
        elif (
            self.resolved_cov_mode_ == "oas_dense"
            and self.precision_matrix_ is not None
            and p_cent is not None
            and c_norms is not None
        ):
            q64 = q_trunc.astype(np.float64)
            qp = (q_trunc @ self.precision_matrix_).astype(np.float64)
            qq = np.sum(qp * q64, axis=1, keepdims=True)
            d2 = np.maximum(0.0, qq + c_norms[None, :] - 2.0 * (q64 @ p_cent.astype(np.float64).T))
            mahal = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
        elif self.resolved_cov_mode_ == "full" and self.precision_matrix_ is not None and p_cent is not None and c_norms is not None:
            qp = q_trunc @ self.precision_matrix_
            qq = np.sum(qp * q_trunc, axis=1, keepdims=True)
            d2 = np.maximum(0.0, (qq + c_norms[None, :] - 2.0 * (q_trunc @ p_cent.T)).astype(np.float64))
            mahal = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
        elif self.resolved_cov_mode_ == "diag" and self.precision_diag_ is not None and c_norms is not None:
            qp = q_trunc * self.precision_diag_[None, :]
            qq = np.sum(qp * q_trunc, axis=1, keepdims=True)
            d2 = np.maximum(0.0, (qq + c_norms[None, :] - 2.0 * (qp @ c_eff.T)).astype(np.float64))
            mahal = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
        else:
            d2 = np.maximum(0.0, 2.0 - 2.0 * cos_sims.astype(np.float64))
            mahal = np.sqrt(np.min(d2, axis=1)).astype(np.float64)

        return cos_sims, mahal, d2

    def _compute_cos_and_mahal(
        self,
        q_trunc: np.ndarray,
        cand_idx: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cos_sims, mahal, _ = self._compute_cos_mahal_and_d2(q_trunc, cand_idx=cand_idx)
        return cos_sims, mahal

    def _class_logits_from_scores(self, cos_sims: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Return classification logits on the cosine scale (`[-1, 1]` at the isotropic limit)."""
        if self.resolved_scoring_metric_ != "mahalanobis":
            return cos_sims.astype(np.float64, copy=False)
        if self.resolved_cov_mode_ in ("oas_woodbury", "oas_dense") and self.oas_alpha_ is not None:
            scale = 0.5 * float(self.oas_alpha_)
        elif self.resolved_cov_mode_ == "diag" and self.precision_diag_ is not None:
            mean_prec = max(1e-6, float(np.mean(self.precision_diag_)))
            scale = 0.5 / mean_prec
        elif self.resolved_cov_mode_ == "full" and self.precision_matrix_ is not None:
            mean_prec = max(1e-6, float(np.trace(self.precision_matrix_)) / float(max(1, self.dim_)))
            scale = 0.5 / mean_prec
        else:
            scale = 0.5
        return 1.0 - scale * d2

    @staticmethod
    def _extract_raw_signals(
        cos_sims: np.ndarray,
        mahal: np.ndarray,
        energy_temp: float,
        *,
        class_logits: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n, c_dim = cos_sims.shape
        cos64 = cos_sims.astype(np.float64, copy=False)
        logits64 = cos64 if class_logits is None else class_logits.astype(np.float64, copy=False)
        top1_idx = np.argmax(logits64, axis=1)
        row_ar = np.arange(n, dtype=np.int64)
        max_cos = np.max(cos64, axis=1)
        max_logit = logits64[row_ar, top1_idx]
        if c_dim >= 2:
            part = np.partition(logits64, c_dim - 2, axis=1)
            second_logit = part[:, -2]
            margin = max_logit - second_logit
        else:
            margin = np.zeros(n, dtype=np.float64)
        inv_t = 1.0 / max(1e-4, float(energy_temp))
        scaled = logits64 * inv_t
        m_s = max_logit[:, None] * inv_t
        energy = max_logit + float(energy_temp) * np.log(np.sum(np.exp(scaled - m_s), axis=1))
        return max_cos, margin, energy, mahal, top1_idx

    def _init_default_oos_stats(self, vecs_trunc: np.ndarray) -> None:
        cos_s, mahal, d2 = self._compute_cos_mahal_and_d2(vecs_trunc)
        class_logits = self._class_logits_from_scores(cos_s, d2)
        self._eff_energy_temp_ = float(self.energy_temperature) if self.energy_temperature is not None else 0.08
        max_c, margin, energy, mahal, _ = self._extract_raw_signals(
            cos_s, mahal, self._eff_energy_temp_, class_logits=class_logits
        )
        feats = np.stack([max_c, margin, energy, -mahal], axis=1)
        self.oos_feat_mean_ = np.mean(feats, axis=0)
        self.oos_feat_std_ = np.maximum(np.std(feats, axis=0), 1e-3)
        self.oos_weights_ = np.array([1.0, 0.75, 0.25, 1.0], dtype=np.float64)
        self.oos_bias_ = 0.0
        self.oos_threshold_ = 0.85

    def _compute_oos_prob(self, feats: np.ndarray) -> np.ndarray:
        assert self.oos_feat_mean_ is not None and self.oos_feat_std_ is not None
        x_oos = -(feats - self.oos_feat_mean_[None, :]) / self.oos_feat_std_[None, :]
        z = np.clip(x_oos @ self.oos_weights_ + self.oos_bias_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def calibrate(
        self,
        dev_embeddings: np.ndarray | None = None,
        dev_labels: Sequence[str] = (),
        *,
        dev_texts: Sequence[str] | None = None,
        dev_groups: Sequence[str | Sequence[str] | None] | None = None,
        oos_policy: OosPolicy | None = None,
        target_oos_far: float | None = None,
        max_inscope_false_reject: float | None = None,
        croq_alpha: float | None = None,
        croq_score_mode: ScoreMode | None = None,
        max_union_k: int | None = None,
    ) -> "FewShotPrototypeRouter":
        """Calibrate temperature, multi-signal OOS scorer, and CROQ split-conformal quantile on dev."""
        if not self.labels_ or self._eff_centroids_ is None:
            raise RuntimeError("FewShotPrototypeRouter must be fitted before calibration.")

        usable_idx, hyg_res, usable_raw = self._filter_by_hygiene(
            dev_texts, dev_embeddings, encode_if_missing=True
        )
        n_total_dev = len(dev_texts) if dev_texts is not None else int(np.asarray(dev_embeddings).shape[0])
        if len(dev_labels) != n_total_dev:
            raise ValueError(f"dev_labels length ({len(dev_labels)}) != dev rows ({n_total_dev})")
        if dev_groups is not None:
            if isinstance(dev_groups, (str, bytes)):
                raise TypeError(
                    f"dev_groups must be a sequence of per-item group IDs, not a single {type(dev_groups).__name__}."
                )
            if len(dev_groups) != n_total_dev:
                raise ValueError(f"dev_groups length ({len(dev_groups)}) != dev rows ({n_total_dev})")
        if not usable_idx:
            raise ValueError("No usable dev examples remained after hygiene filtering.")

        dev_trunc = self._prepare_vectors(usable_raw)
        dev_lbls = [str(dev_labels[i]) for i in usable_idx]
        cos_sims, mahal, d2 = self._compute_cos_mahal_and_d2(dev_trunc)
        class_logits = self._class_logits_from_scores(cos_sims, d2)

        in_positions = [i for i, lbl in enumerate(dev_lbls) if lbl != self.oos_label and lbl in self._label_to_idx]
        oos_positions = [i for i, lbl in enumerate(dev_lbls) if lbl == self.oos_label]
        unknown_labels = sorted({lbl for lbl in dev_lbls if lbl != self.oos_label and lbl not in self._label_to_idx})
        if unknown_labels:
            raise KeyError(f"Unknown dev label(s) not in fitted classes: {unknown_labels[:5]}")

        if in_positions:
            in_sims = class_logits[in_positions].astype(np.float64)
            in_y = np.array([self._label_to_idx[dev_lbls[i]] for i in in_positions], dtype=np.int64)
            if len(self.labels_) >= 2 and in_sims.shape[0] >= 2:
                self.temperature_ = fit_multiclass_temperature(
                    in_sims, in_y, from_probs=False, t_min=0.005, t_max=2.0
                )
            else:
                self.temperature_ = 0.08
        else:
            self.temperature_ = 0.08

        self._eff_energy_temp_ = (
            float(self.energy_temperature)
            if self.energy_temperature is not None
            else float(np.clip(self.temperature_, 0.02, 0.25))
        )

        max_c, margin, energy, mahal, _ = self._extract_raw_signals(
            cos_sims, mahal, self._eff_energy_temp_, class_logits=class_logits
        )
        feats = np.stack([max_c, margin, energy, -mahal], axis=1)

        scale_rows = feats[in_positions] if in_positions else feats
        self.oos_feat_mean_ = np.mean(scale_rows, axis=0)
        self.oos_feat_std_ = np.maximum(np.std(scale_rows, axis=0), 1e-4)
        x_oos = -(feats - self.oos_feat_mean_[None, :]) / self.oos_feat_std_[None, :]

        y_bin = np.array([1 if lbl == self.oos_label else 0 for lbl in dev_lbls], dtype=np.int64)
        n_oos = len(oos_positions)
        n_in = len(in_positions)
        prior_w = np.array([1.0, 0.75, 0.25, 1.0], dtype=np.float64)

        if n_oos >= 5 and n_in >= 5:
            reg = max(0.5, 10.0 / float(min(n_oos, n_in)))
            w_fit, b_fit = _fit_balanced_logistic(x_oos, y_bin, prior_w=prior_w, reg=reg)
            # Keep monotone alignment on core OOS detectors (low cos, low margin, high Mahal).
            w_fit[0] = max(0.05, float(w_fit[0]))
            w_fit[1] = max(0.0, float(w_fit[1]))
            w_fit[3] = max(0.05, float(w_fit[3]))
            self.oos_weights_ = w_fit
            self.oos_bias_ = b_fit
        elif n_oos >= 1 and n_in >= 1:
            w_fit, b_fit = _fit_balanced_logistic(x_oos, y_bin, prior_w=prior_w, reg=8.0)
            w_fit[0] = max(0.25, float(w_fit[0]))
            w_fit[1] = max(0.10, float(w_fit[1]))
            w_fit[3] = max(0.25, float(w_fit[3]))
            self.oos_weights_ = w_fit
            self.oos_bias_ = b_fit
        else:
            self.oos_weights_ = prior_w
            self.oos_bias_ = 0.0

        dev_oos_probs = self._compute_oos_prob(feats)
        eff_policy = self.oos_policy if oos_policy is None else oos_policy
        eff_far = self.target_oos_far if target_oos_far is None else float(target_oos_far)
        eff_in_fr = self.max_inscope_false_reject if max_inscope_false_reject is None else float(max_inscope_false_reject)
        self.oos_threshold_ = _select_oos_threshold(
            dev_oos_probs,
            y_bin,
            policy=eff_policy,
            target_oos_far=eff_far,
            max_inscope_false_reject=eff_in_fr,
            in_scope_oos_quantile=self.in_scope_oos_quantile,
        )

        # Out-of-fold temperature calibration for split-conformal CROQ when class counts support CV.
        eff_alpha = self.croq_alpha if croq_alpha is None else float(croq_alpha)
        eff_mode = self.croq_score_mode if croq_score_mode is None else croq_score_mode
        eff_max_k = self.max_union_k if max_union_k is None else int(max_union_k)
        if in_positions:
            in_sims = class_logits[in_positions].astype(np.float64)
            in_y = np.array([self._label_to_idx[dev_lbls[i]] for i in in_positions], dtype=np.int64)
            cls_counts = np.bincount(in_y, minlength=len(self.labels_))
            if len(self.labels_) >= 2 and in_sims.shape[0] >= 20 and int(np.min(cls_counts)) >= 2:
                n_folds = min(5, int(np.min(cls_counts)))
                oof_probs = np.empty_like(in_sims, dtype=np.float64)
                for tr_idx, val_idx in stratified_kfold_indices(in_y, n_splits=n_folds, seed=42):
                    t_fold = fit_multiclass_temperature(
                        in_sims[tr_idx], in_y[tr_idx], from_probs=False, t_min=0.005, t_max=2.0
                    )
                    oof_probs[val_idx] = apply_multiclass_temperature(
                        in_sims[val_idx], t_fold, from_probs=False
                    )
                cal_probs = oof_probs
            elif len(self.labels_) >= 2:
                cal_probs = apply_multiclass_temperature(in_sims, self.temperature_, from_probs=False)
            else:
                cal_probs = np.ones((in_sims.shape[0], 1), dtype=np.float64)

            croq = ConformalGrammarRouter(
                self.labels_,
                field_name=self.field_name,
                alpha=eff_alpha,
                score_mode=eff_mode,
                max_lock_k=eff_max_k,
                k_reg=self.k_reg,
                lam=self.lam,
                allow_empty=True,
            ).fit(cal_probs, in_y.tolist())
            self.croq_router_ = croq

            # Opt-in group-conditional BatchGCP/BatchMVP & Online Conformal PID/DtACI calibration.
            self.group_croq_router_ = None
            self.online_controller_ = None
            eff_online_cfg: OnlineConformalConfig | None = None
            if self.online_conformal is not None:
                eff_online_cfg = (
                    replace(self.online_conformal, alpha=eff_alpha)
                    if abs(float(self.online_conformal.alpha) - eff_alpha) > 1e-12
                    else self.online_conformal
                )

            in_groups: list[str | Sequence[str] | None] | None = None
            if dev_groups is not None:
                usable_groups = [dev_groups[i] for i in usable_idx]
                in_groups = [usable_groups[i] for i in in_positions]

            if self.group_conformal_mode != "none":
                self.group_croq_router_ = BatchGroupConformalRouter(
                    self.croq_router_,
                    mode=self.group_conformal_mode,
                    online_config=eff_online_cfg,
                    min_group_size=self.min_group_cal_size,
                ).fit_groups(cal_probs, in_y.tolist(), cal_groups=in_groups)
                self.online_controller_ = self.group_croq_router_.online_controller
            elif eff_online_cfg is not None:
                cal_smat = compute_smooth_score_matrix(
                    cal_probs,
                    score_mode=self.croq_router_.score_mode,
                    k_reg=self.croq_router_.k_reg,
                    lam=self.croq_router_.lam,
                )
                cal_true_s = cal_smat[np.arange(in_y.shape[0]), in_y]
                self.online_controller_ = OnlineConformalController(eff_online_cfg).fit_initial(cal_true_s)
        else:
            self.group_croq_router_ = None
            self.online_controller_ = None

        self.fit_stats_.update(
            {
                "n_dev_total": n_total_dev,
                "n_dev_usable": len(usable_idx),
                "n_dev_hygiene_dropped": sum(1 for h in hyg_res if h is not None and not h.is_usable),
                "n_dev_in_scope": n_in,
                "n_dev_oos": n_oos,
                "temperature": round(self.temperature_, 6),
                "energy_temperature": round(self._eff_energy_temp_, 6),
                "oos_weights": [round(float(x), 6) for x in self.oos_weights_.tolist()],
                "oos_bias": round(self.oos_bias_, 6),
                "oos_threshold": round(self.oos_threshold_, 6),
                "croq_q_hat": self.croq_router_.q_hat if self.croq_router_ is not None else None,
            }
        )
        return self

    def score_embeddings(
        self,
        embeddings: np.ndarray,
        *,
        candidate_labels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Score pre-validated L2-normalized vectors via INT8 prototypes, Mahalanobis, and OOS."""
        if not self.labels_ or self._eff_centroids_ is None:
            raise RuntimeError("FewShotPrototypeRouter must be fitted before scoring.")
        q_trunc = self._prepare_vectors(embeddings)

        cand_idx: np.ndarray | None = None
        dup_top_flags: list[bool] = [False] * int(q_trunc.shape[0])
        eff_labels = self.labels_
        if candidate_labels is not None:
            raw_cands = [str(lbl) for lbl in candidate_labels]
            if not raw_cands:
                raise ValueError("candidate_labels cannot be empty when provided.")
            cnt_cands = Counter(raw_cands)
            dedup_cands = list(dict.fromkeys(raw_cands))
            missing = [lbl for lbl in dedup_cands if lbl not in self._label_to_idx]
            if missing:
                raise KeyError(f"Unknown candidate label(s): {missing}")
            cand_idx = np.array([self._label_to_idx[lbl] for lbl in dedup_cands], dtype=np.int64)
            eff_labels = tuple(dedup_cands)
        else:
            cnt_cands = Counter()

        cos_sims, mahal, d2 = self._compute_cos_mahal_and_d2(q_trunc, cand_idx=cand_idx)
        class_logits = self._class_logits_from_scores(cos_sims, d2)
        max_c, margin, energy, mahal, top1_local_idx = self._extract_raw_signals(
            cos_sims, mahal, self._eff_energy_temp_, class_logits=class_logits
        )
        feats = np.stack([max_c, margin, energy, -mahal], axis=1)
        oos_prob = self._compute_oos_prob(feats)
        is_oos = oos_prob >= float(self.oos_threshold_)

        if candidate_labels is not None:
            for i in range(int(q_trunc.shape[0])):
                top_lbl = eff_labels[int(top1_local_idx[i])]
                if cnt_cands[top_lbl] > 1:
                    dup_top_flags[i] = True
                    is_oos[i] = True

        if len(eff_labels) >= 2:
            probs = apply_multiclass_temperature(class_logits, self.temperature_, from_probs=False)
        else:
            probs = np.ones((int(q_trunc.shape[0]), 1), dtype=np.float64)

        return {
            "cos_sims": cos_sims,
            "class_logits": class_logits,
            "mahalanobis_d2": d2,
            "probs": probs,
            "labels": eff_labels,
            "max_cosine": max_c,
            "margin": margin,
            "energy": energy,
            "mahalanobis_dist": mahal,
            "oos_score": oos_prob,
            "is_oos": is_oos,
            "dup_top_flags": dup_top_flags,
            "top1_indices": top1_local_idx,
        }

    def predict_croq(
        self,
        embeddings: np.ndarray | None = None,
        *,
        texts: Sequence[str] | None = None,
        base_schema: Mapping[str, Any] | str | None = None,
        field_name: str | None = None,
        candidate_labels: Sequence[str] | None = None,
        groups: Sequence[str | Sequence[str] | None] | None = None,
    ) -> list[RoutingDecision]:
        """Run Tier-0 hygiene, 512d INT8 prototype scoring, multi-signal OOS gate, and CROQ routing.

        Texts failing Tier-0 hygiene are never passed to ``encode_fn`` and return ``status="unusable_ocr"``
        and ``mode="oos_review"`` immediately.
        """
        if not self.labels_ or self.croq_router_ is None:
            raise RuntimeError("FewShotPrototypeRouter must be fitted before prediction.")
        if groups is not None and isinstance(groups, (str, bytes)):
            raise TypeError(
                f"groups must be a sequence of per-item group IDs, not a single {type(groups).__name__}."
            )
        if texts is not None and len(texts) == 0:
            if groups is not None and len(groups) != 0:
                raise ValueError(f"groups length ({len(groups)}) != texts length (0)")
            return []
        if texts is None:
            if embeddings is None:
                raise ValueError("Provide at least one of `embeddings` or `texts`.")
            arr_in = np.asarray(embeddings)
            if arr_in.ndim == 2 and arr_in.shape[0] == 0:
                if groups is not None and len(groups) != 0:
                    raise ValueError(f"groups length ({len(groups)}) != embeddings rows (0)")
                return []
            n_total = 1 if arr_in.ndim == 1 else int(arr_in.shape[0])
        else:
            n_total = len(texts)
        if groups is not None and len(groups) != n_total:
            raise ValueError(f"groups length ({len(groups)}) != input rows ({n_total})")

        usable_idx, hyg_res, usable_raw = self._filter_by_hygiene(
            texts, embeddings, encode_if_missing=True
        )

        usable_decisions: list[RoutingDecision] = []
        if usable_idx:
            scored = self.score_embeddings(usable_raw, candidate_labels=candidate_labels)
            eff_croq = self.croq_router_
            if candidate_labels is not None:
                eff_croq = ConformalGrammarRouter(
                    scored["labels"],
                    field_name=self.field_name,
                    alpha=self.croq_router_.alpha,
                    score_mode=self.croq_router_.score_mode,
                    max_lock_k=self.max_union_k,
                    k_reg=self.croq_router_.k_reg,
                    lam=self.croq_router_.lam,
                    allow_empty=self.croq_router_.allow_empty,
                    q_hat=self.croq_router_.q_hat,
                    n_cal=self.croq_router_.n_cal,
                )

            q_hat_overrides: list[float] | None = None
            if self.group_croq_router_ is not None:
                usable_groups = [groups[idx] for idx in usable_idx] if groups is not None else None
                q_hat_overrides = self.group_croq_router_.effective_q_hats(
                    scored["probs"],
                    groups=usable_groups,
                    space="raw",
                )
            elif self.online_controller_ is not None:
                q_sm = self.online_controller_.predict_threshold()
                q_raw = smooth_lac_to_raw_q(q_sm) if eff_croq.score_mode == "lac" else float(q_sm)
                q_hat_overrides = [q_raw] * len(usable_idx)

            reasons_usable: list[str | None] = []
            for i in range(len(usable_idx)):
                if scored["dup_top_flags"][i]:
                    reasons_usable.append("duplicate_top_candidate")
                elif bool(scored["is_oos"][i]):
                    reasons_usable.append("oos_gate")
                else:
                    reasons_usable.append(None)

            usable_decisions = route_with_croq(
                scored["probs"],
                eff_croq,
                is_oos=scored["is_oos"],
                oos_reasons=reasons_usable,
                base_schema=base_schema,
                field_name=field_name,
                max_union_k=self.max_union_k,
                oos_label=self.oos_label,
                max_cosine=scored["max_cosine"],
                margin=scored["margin"],
                energy=scored["energy"],
                mahalanobis_dist=scored["mahalanobis_dist"],
                oos_score=scored["oos_score"],
                hygiene_results=[hyg_res[idx] for idx in usable_idx],
                q_hat_overrides=q_hat_overrides,
            )

        out: list[RoutingDecision | None] = [None] * n_total
        for pos, orig_idx in enumerate(usable_idx):
            out[orig_idx] = usable_decisions[pos]

        q_val = self.croq_router_.q_hat
        for idx in range(n_total):
            if out[idx] is None:
                hyg = hyg_res[idx]
                assert hyg is not None
                out[idx] = _unusable_ocr_decision(hyg, q_val)
        return [d for d in out if d is not None]

    def _current_feedback_q_hat(self) -> float:
        assert self.croq_router_ is not None and self.online_controller_ is not None
        if self.group_croq_router_ is not None:
            return self.group_croq_router_.effective_q_hat(space="raw")
        q_sm = self.online_controller_.predict_threshold()
        return smooth_lac_to_raw_q(q_sm) if self.croq_router_.score_mode == "lac" else float(q_sm)

    def observe_feedback(
        self,
        embeddings: np.ndarray | None = None,
        true_labels: Sequence[str] = (),
        *,
        texts: Sequence[str] | None = None,
        groups: Sequence[str | Sequence[str] | None] | None = None,
    ) -> dict[str, Any]:
        """Advance the opt-in online conformal controller causally on verified feedback labels.

        Inputs failing Tier-0 hygiene or labelled with ``oos_label`` are safely skipped without
        perturbing the online calibration window. Label validation runs atomically before any
        online state mutation.
        """
        if not self.labels_ or self.croq_router_ is None:
            raise RuntimeError("FewShotPrototypeRouter must be fitted before observing feedback.")
        if self.online_controller_ is None:
            raise RuntimeError(
                "Online conformal control is not enabled on this FewShotPrototypeRouter; "
                "pass online_conformal=OnlineConformalConfig(...)."
            )
        if isinstance(true_labels, (str, bytes)):
            raise TypeError("true_labels must be a sequence of label strings, not a single str/bytes.")
        if groups is not None and isinstance(groups, (str, bytes)):
            raise TypeError(
                f"groups must be a sequence of per-item group IDs, not a single {type(groups).__name__}."
            )

        if texts is not None and len(texts) == 0:
            if len(true_labels) != 0:
                raise ValueError(f"true_labels length ({len(true_labels)}) != texts length (0)")
            if groups is not None and len(groups) != 0:
                raise ValueError(f"groups length ({len(groups)}) != texts length (0)")
            return {
                "n_total": 0,
                "n_updated": 0,
                "n_skipped_hygiene": 0,
                "n_skipped_oos": 0,
                "step": self.online_controller_.step,
                "alpha_eff": self.online_controller_.alpha_eff,
                "q_hat": self._current_feedback_q_hat(),
            }

        if texts is None:
            if embeddings is None:
                raise ValueError("Provide at least one of `embeddings` or `texts`.")
            arr_in = np.asarray(embeddings)
            if arr_in.ndim == 2 and arr_in.shape[0] == 0:
                if len(true_labels) != 0:
                    raise ValueError(f"true_labels length ({len(true_labels)}) != embeddings rows (0)")
                if groups is not None and len(groups) != 0:
                    raise ValueError(f"groups length ({len(groups)}) != embeddings rows (0)")
                return {
                    "n_total": 0,
                    "n_updated": 0,
                    "n_skipped_hygiene": 0,
                    "n_skipped_oos": 0,
                    "step": self.online_controller_.step,
                    "alpha_eff": self.online_controller_.alpha_eff,
                    "q_hat": self._current_feedback_q_hat(),
                }
            n_total = 1 if arr_in.ndim == 1 else int(arr_in.shape[0])
        else:
            n_total = len(texts)

        if len(true_labels) != n_total:
            raise ValueError(f"true_labels length ({len(true_labels)}) != input rows ({n_total})")
        if groups is not None and len(groups) != n_total:
            raise ValueError(f"groups length ({len(groups)}) != input rows ({n_total})")

        usable_idx, _, usable_raw = self._filter_by_hygiene(
            texts, embeddings, encode_if_missing=True
        )
        n_skipped_hygiene = n_total - len(usable_idx)
        n_skipped_oos = 0
        n_updated = 0

        if usable_idx:
            # Pre-validate all usable non-OOS labels atomically before mutating online state.
            unknown_labels = sorted(
                {
                    str(true_labels[orig_idx])
                    for orig_idx in usable_idx
                    if str(true_labels[orig_idx]) != self.oos_label
                    and str(true_labels[orig_idx]) not in self._label_to_idx
                }
            )
            if unknown_labels:
                raise KeyError(f"Unknown feedback label(s) not in fitted classes: {unknown_labels[:5]}")

            scored = self.score_embeddings(usable_raw)
            probs = scored["probs"]
            score_mode = self.croq_router_.score_mode
            k_reg = self.croq_router_.k_reg
            lam = self.croq_router_.lam

            valid_positions: list[int] = []
            valid_labels: list[str] = []
            valid_groups: list[str | Sequence[str] | None] = []
            for pos, orig_idx in enumerate(usable_idx):
                lbl = str(true_labels[orig_idx])
                if lbl == self.oos_label:
                    n_skipped_oos += 1
                    continue
                valid_positions.append(pos)
                valid_labels.append(lbl)
                if groups is not None:
                    valid_groups.append(groups[orig_idx])

            if valid_positions:
                valid_probs = probs[valid_positions]
                if self.group_croq_router_ is not None:
                    self.group_croq_router_.update_online_batch(
                        valid_probs,
                        valid_labels,
                        groups=valid_groups if groups is not None else None,
                    )
                else:
                    s_mat = compute_smooth_score_matrix(
                        valid_probs,
                        score_mode=score_mode,
                        k_reg=k_reg,
                        lam=lam,
                    )
                    s_trues = [
                        float(s_mat[row_i, self._label_to_idx[lbl]])
                        for row_i, lbl in enumerate(valid_labels)
                    ]
                    self.online_controller_.observe_feedback(s_trues)
                n_updated = len(valid_positions)

        return {
            "n_total": n_total,
            "n_updated": n_updated,
            "n_skipped_hygiene": n_skipped_hygiene,
            "n_skipped_oos": n_skipped_oos,
            "step": self.online_controller_.step,
            "alpha_eff": self.online_controller_.alpha_eff,
            "q_hat": self._current_feedback_q_hat(),
        }

    def quantization_fidelity(self) -> dict[str, float]:
        """Measure cosine fidelity between float32 prototypes and INT8-quantized prototypes."""
        if self.centroids_f32_ is None or self.centroids_i8_ is None or self.centroid_scales_f16_ is None:
            raise RuntimeError("Router must be fitted before inspecting quantization fidelity.")
        deq = dequantize_int8_symmetric(self.centroids_i8_, self.centroid_scales_f16_)
        cos_vals = np.sum(self.centroids_f32_ * deq, axis=1) / np.maximum(
            np.linalg.norm(self.centroids_f32_, axis=1) * np.linalg.norm(deq, axis=1),
            1e-12,
        )
        max_l2 = float(np.max(np.linalg.norm(self.centroids_f32_ - deq, axis=1)))
        return {
            "min_cosine": float(np.min(cos_vals)),
            "mean_cosine": float(np.mean(cos_vals)),
            "max_l2_diff": max_l2,
        }


__all__ = [
    "CovarianceMode",
    "DecisionStatus",
    "FewShotPrototypeRouter",
    "HygieneResult",
    "HygieneStatus",
    "OasPrecisionModel",
    "OosPolicy",
    "RoutingDecision",
    "RoutingMode",
    "ScoringMetric",
    "check_text_hygiene",
    "compute_oas_shrinkage_from_traces",
    "fit_oas_precision_fp64",
    "route_with_croq",
]
