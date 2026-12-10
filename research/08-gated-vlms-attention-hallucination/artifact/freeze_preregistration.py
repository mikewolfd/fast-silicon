#!/usr/bin/env python3
"""Zero-Peeking Pre-Registration Freezer for Paper #8 Wave 2B.

Strictly reads ONLY scored `Fit` (N=120) and `Cal` (N=120) JSONLs and NEVER reads any
`Blind` prediction, score, or label (commits only `blind_ids_sha256` from the manifest).

Pipeline:
  1. Fits L2-regularized logistic detectors strictly on `Fit` (N=120), saving lossless IEEE-754
     float64 `(w, b, mu, sd)` parameters alongside all 23 zero-parameter raw scalar detectors
     (including exact Chuang et al. arXiv:2407.07071 mean-normalized Lookback Ratios and
     Huang et al. arXiv:2311.17911 off-diagonal row-renormalized OPERA scores).
  2. Calibrates lossless float64 thresholds strictly on independent `Cal` (N=120):
       - Theorem 2 Split-CRC (`+B/(n+1)` left-continuous strict `<`, B=1.0) for binary
         `err_lt_0.85` (valid-aware) and continuous loss in [0, 1] across alpha in {0.05..0.20}.
       - Tightened Split-CRC + Massart DKW (`SCRC-I-DKW`): tightens budget to
         alpha_eff = max(0, alpha - B*delta) * xi_lcb with exact unrounded rational coverage
         gating `n_acc / n >= xi`, bounding unconditional abstain-equals-0 expected selective
         risk E[1_A * SelRisk(hat_lam)] <= alpha.
       - True (1 - delta)-PAC Selective Risk Control (`SCRC-PAC-RCPS` on Fit-frozen threshold
         grid via exact Clopper-Pearson / Hoeffding-Chernoff KL UCB + Bonferroni union, and
         `SCRC-PAC-DKW` standalone simultaneous Massart-DKW ratio): guarantees
         P(1_A * E[L | S < hat_lam, D_n] <= alpha) >= 1 - delta without monotonicity assumptions.
  3. Emits timestamped `pre_registration_<model>.json` sealed with `preregistration_sha256`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ALPHAS_DEFAULT: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
XIS_DEFAULT: tuple[float, ...] = (0.60, 0.70, 0.80, 0.90)
DKW_DELTA_DEFAULT: float = 0.10
FIT_GRID_QUANTILES: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


# Ordered pre-registered model specifications: (model_name, cols, kind)
# Every underlying feature is oriented so HIGHER = HIGHER suspected error risk.
PREREG_MODEL_SPECS: list[tuple[str, list[str], str]] = [
    # Zero-parameter raw scalar detectors (23)
    ("base_neg_mwm", ["base_neg_mwm"], "raw_scalar"),
    ("raw_neg_min_token_prob", ["base_neg_min_token_prob"], "raw_scalar"),
    ("raw_neg_min_window_logprob", ["base_neg_min_window_logprob"], "raw_scalar"),
    ("raw_token_pos", ["token_pos"], "raw_scalar"),
    ("raw_neg_alpha_vis_raw", ["neg_alpha_vis_raw"], "raw_scalar"),
    ("raw_neg_alpha_vis_nosink", ["neg_alpha_vis_nosink"], "raw_scalar"),
    ("raw_neg_lookback_mean", ["neg_lookback_mean"], "raw_scalar"),
    ("raw_neg_lookback_minw16", ["neg_lookback_minw16"], "raw_scalar"),
    ("raw_neg_lookback_chuang_vis", ["neg_lookback_chuang_vis"], "raw_scalar"),
    ("raw_neg_lookback_chuang_vis_p10", ["neg_lookback_chuang_vis_p10"], "raw_scalar"),
    ("raw_neg_lookback_chuang_ctx", ["neg_lookback_chuang_ctx"], "raw_scalar"),
    ("raw_neg_lookback_chuang_ctx_p10", ["neg_lookback_chuang_ctx_p10"], "raw_scalar"),
    ("raw_neg_var_vis_to_sink", ["neg_var_vis_to_sink"], "raw_scalar"),
    ("raw_opera_col_sum_max", ["opera_col_sum_max"], "raw_scalar"),
    ("raw_opera_col_sum_mean", ["opera_col_sum_mean"], "raw_scalar"),
    ("raw_opera_col_sum_last_max", ["opera_col_sum_last_max"], "raw_scalar"),
    ("raw_opera_log_prod_last_max", ["opera_log_prod_last_max"], "raw_scalar"),
    ("raw_opera_renorm_col_sum_last_max", ["opera_renorm_col_sum_last_max"], "raw_scalar"),
    ("raw_opera_renorm_log_prod_last_max", ["opera_renorm_log_prod_last_max"], "raw_scalar"),
    ("raw_h_vis_nosink", ["h_vis_nosink"], "raw_scalar"),
    ("raw_neg_vis_max_nosink", ["neg_vis_max_nosink"], "raw_scalar"),
    ("raw_top4_vis_sink", ["top4_vis_sink"], "raw_scalar"),
    ("raw_a_pre_mean", ["a_pre_mean"], "raw_scalar"),
    # Fitted L2-logistic combinations (10) — fitted strictly on Fit (N=120)
    ("base_logprob_3feat", ["base_neg_mwm", "base_neg_min_window_logprob", "base_neg_mean_margin"], "logistic_l2"),
    ("joint_mwm_plus_avis_mid", ["base_neg_mwm", "neg_alpha_vis_mid"], "logistic_l2"),
    ("joint_mwm_plus_vis_max", ["base_neg_mwm", "neg_vis_max_nosink"], "logistic_l2"),
    ("joint_mwm_plus_hvis", ["base_neg_mwm", "h_vis_nosink"], "logistic_l2"),
    ("joint_mwm_plus_opera", ["base_neg_mwm", "opera_col_sum_max"], "logistic_l2"),
    ("joint_mwm_plus_opera_renorm", ["base_neg_mwm", "opera_renorm_log_prod_last_max"], "logistic_l2"),
    ("joint_mwm_plus_lookback", ["base_neg_mwm", "neg_lookback_minw16"], "logistic_l2"),
    ("joint_mwm_plus_lookback_chuang", ["base_neg_mwm", "neg_lookback_chuang_vis"], "logistic_l2"),
    (
        "joint_mwm_plus_prereg_all",
        [
            "base_neg_mwm",
            "neg_alpha_vis_mid",
            "neg_vis_max_nosink",
            "h_vis_nosink",
            "opera_col_sum_max",
            "opera_renorm_log_prod_last_max",
            "neg_lookback_minw16",
            "neg_lookback_chuang_vis",
            "neg_var_vis_to_sink",
        ],
        "logistic_l2",
    ),
    ("ctrl_mwm_plus_log_nvis", ["base_neg_mwm", "log_n_vis"], "logistic_l2"),
]


def _canonical_sha256(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    f = float(val)
    return f if math.isfinite(f) else default


def _mid_layer_alpha_vis_nosink(row: Mapping[str, Any]) -> float:
    pl = row.get("per_layer") or {}
    if isinstance(pl, Mapping) and pl:
        keys = sorted(pl.keys(), key=lambda k: int(k))
        n_l = len(keys)
        lo = n_l // 3
        hi = max(lo + 1, (2 * n_l + 2) // 3)
        mid_keys = keys[lo:hi]
        vals = [
            _safe_float(pl[k].get("alpha_vis_nosink", pl[k].get("alpha_vis_raw")), math.nan)
            for k in mid_keys
            if isinstance(pl[k], Mapping)
        ]
        vals = [v for v in vals if math.isfinite(v)]
        if vals:
            return float(np.mean(vals))
    am = row.get("attn_metrics") or {}
    return _safe_float(am.get("alpha_vis_nosink_mean", am.get("alpha_vis_raw_mean")), 0.0)


def extract_feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    """Extract all oriented risk features (higher = higher suspected error risk) from one scored page row."""
    conf = row.get("confidence") or {}
    am = row.get("attn_metrics") or {}
    n_vis = max(1.0, _safe_float(row.get("n_vis"), 1.0))
    tok_pos = _safe_float(row.get("token_pos", row.get("gen_tokens")), 0.0)
    return {
        "base_neg_mwm": -_safe_float(conf.get("mwm"), 0.0),
        "base_neg_min_token_prob": -_safe_float(conf.get("min_token_prob"), 0.0),
        "base_neg_min_window_logprob": -_safe_float(conf.get("min_window_logprob"), 0.0),
        "base_neg_mean_margin": -_safe_float(conf.get("mean_margin"), 0.0),
        "token_pos": tok_pos,
        "log_n_vis": math.log(n_vis),
        "neg_alpha_vis_raw": -_safe_float(am.get("alpha_vis_raw_mean"), 0.0),
        "neg_alpha_vis_nosink": -_safe_float(am.get("alpha_vis_nosink_mean"), 0.0),
        "neg_alpha_vis_mid": -_mid_layer_alpha_vis_nosink(row),
        "neg_lookback_mean": -_safe_float(am.get("lookback_mean"), 0.0),
        "neg_lookback_minw16": -_safe_float(am.get("lookback_minw16"), 0.0),
        "neg_lookback_chuang_vis": -_safe_float(am.get("lookback_chuang_vis_mean"), 0.0),
        "neg_lookback_chuang_vis_p10": -_safe_float(am.get("lookback_chuang_vis_p10"), 0.0),
        "neg_lookback_chuang_ctx": -_safe_float(am.get("lookback_chuang_ctx_mean"), 0.0),
        "neg_lookback_chuang_ctx_p10": -_safe_float(am.get("lookback_chuang_ctx_p10"), 0.0),
        "neg_var_vis_to_sink": -_safe_float(am.get("var_vis_to_sink_mean"), 0.0),
        "opera_col_sum_max": _safe_float(am.get("opera_col_sum_max"), 0.0),
        "opera_col_sum_mean": _safe_float(am.get("opera_col_sum_mean"), 0.0),
        "opera_col_sum_last_max": _safe_float(am.get("opera_col_sum_last_max"), 0.0),
        "opera_log_prod_last_max": _safe_float(am.get("opera_log_prod_last_max"), 0.0),
        "opera_renorm_col_sum_last_max": _safe_float(am.get("opera_renorm_col_sum_last_max"), 0.0),
        "opera_renorm_log_prod_last_max": _safe_float(am.get("opera_renorm_log_prod_last_max"), 0.0),
        "h_vis_nosink": _safe_float(am.get("h_vis_nosink_mean"), 0.0),
        "neg_vis_max_nosink": -_safe_float(am.get("vis_max_nosink_mean"), 0.0),
        "top4_vis_sink": _safe_float(am.get("top4_vis_sink"), 0.0),
        "a_pre_mean": _safe_float(am.get("a_pre_mean"), 0.0),
    }


def extract_feature_matrix(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    dicts = [extract_feature_dict(r) for r in rows]
    if not dicts:
        return {}
    keys = list(dicts[0].keys())
    return {k: np.array([d[k] for d in dicts], dtype=np.float64) for k in keys}


def extract_labels(rows: Sequence[Mapping[str, Any]], *, err_threshold: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical (binary err_lt_0.85 in {0, 1}, continuous loss in [0, 1]).

    Harmonized Paper #8 rule across Wave 1B & Wave 2B:
      - `y_bin = (primary_score < err_threshold) or (not valid)`
      - `y_cont = 1.0 if (not valid) else clip(1.0 - primary_score, 0.0, 1.0)`
    """
    scores = np.array([_safe_float((r.get("gt_eval") or {}).get("primary_score"), 0.0) for r in rows], dtype=np.float64)
    valid = np.array([bool((r.get("gt_eval") or {}).get("valid", True)) for r in rows], dtype=np.bool_)
    y_bin = ((scores < float(err_threshold)) | (~valid)).astype(np.float64)
    y_cont = np.where(valid, np.clip(1.0 - scores, 0.0, 1.0), 1.0)
    return y_bin, y_cont


def extract_label_diagnostics(rows: Sequence[Mapping[str, Any]], *, err_threshold: float = 0.85) -> dict[str, int]:
    """Return score-only error count and invalid count alongside canonical errors for audit parity."""
    scores = np.array([_safe_float((r.get("gt_eval") or {}).get("primary_score"), 0.0) for r in rows], dtype=np.float64)
    valid = np.array([bool((r.get("gt_eval") or {}).get("valid", True)) for r in rows], dtype=np.bool_)
    return {
        "n_err_lt_85_score_only": int(np.sum(scores < float(err_threshold))),
        "n_invalid": int(np.sum(~valid)),
    }


def fit_standard_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 2.0,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Deterministic L2-regularized logistic regression via damped Newton-Raphson on standardized features."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X - mu) / sd

    # Handle degenerate single-class Fit gracefully
    p_bar = float(np.mean(y))
    if p_bar <= 0.0:
        return np.zeros(d, dtype=np.float64), -10.0, mu, sd
    if p_bar >= 1.0:
        return np.zeros(d, dtype=np.float64), 10.0, mu, sd

    w = np.zeros(d, dtype=np.float64)
    b = math.log(p_bar / (1.0 - p_bar))
    reg = float(l2)

    def _loss(w_v: np.ndarray, b_v: float) -> float:
        logits = Z @ w_v + b_v
        sp = np.where(logits >= 0.0, logits + np.log1p(np.exp(-logits)), np.log1p(np.exp(logits)))
        return float(np.sum(sp - y * logits) + 0.5 * reg * np.dot(w_v, w_v))

    for _ in range(max_iter):
        logits = np.clip(Z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        r = p - y
        grad_w = Z.T @ r + reg * w
        grad_b = float(np.sum(r))
        grad = np.concatenate([grad_w, [grad_b]])
        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            break

        wt = np.maximum(p * (1.0 - p), 1e-9)
        H = np.zeros((d + 1, d + 1), dtype=np.float64)
        Zw = Z * wt[:, None]
        H[:d, :d] = Z.T @ Zw + reg * np.eye(d, dtype=np.float64)
        H[:d, d] = np.sum(Zw, axis=0)
        H[d, :d] = H[:d, d]
        H[d, d] = float(np.sum(wt)) + 1e-8

        step = np.linalg.solve(H, grad)
        cur_loss = _loss(w, b)
        alpha_ls = 1.0
        for _ls in range(25):
            wn = w - alpha_ls * step[:d]
            bn = b - alpha_ls * float(step[d])
            if _loss(wn, bn) <= cur_loss + 1e-12:
                w, b = wn, bn
                break
            alpha_ls *= 0.5
        else:
            break

    return w, float(b), mu, sd


def score_frozen_model(model_cfg: Mapping[str, Any], X_map: Mapping[str, np.ndarray]) -> np.ndarray:
    cols = list(model_cfg["cols"])
    if model_cfg["type"] == "raw_scalar":
        return np.asarray(X_map[cols[0]], dtype=np.float64).copy()
    X = np.column_stack([X_map[c] for c in cols])
    w = np.asarray(model_cfg["w"], dtype=np.float64)
    b = float(model_cfg["b"])
    mu = np.asarray(model_cfg["mu"], dtype=np.float64)
    sd = np.asarray(model_cfg["sd"], dtype=np.float64)
    return ((X - mu) / sd) @ w + b


# ---------------------------------------------------------------------------
# Theorem 2 Split-CRC, Tightened SCRC-I-DKW, and (1 - delta)-PAC SCRC-PAC
# ---------------------------------------------------------------------------


def encode_threshold(kind: str, val: float | None) -> dict[str, Any]:
    """Lossless strict-JSON IEEE-754 float64 representation of threshold in R union {-inf, +inf}."""
    if kind == "finite":
        assert val is not None and math.isfinite(val)
        return {"lam_kind": "finite", "lam": float(val)}
    if kind in ("pos_inf", "neg_inf"):
        return {"lam_kind": kind, "lam": None}
    raise ValueError(f"Unknown threshold kind {kind!r}")


def apply_threshold_escalate(scores: np.ndarray, thr: Mapping[str, Any]) -> np.ndarray:
    """Return boolean mask `escalate = (S >= lam)` matching left-continuous unescalated `S < lam`."""
    kind = str(thr["lam_kind"])
    if kind == "pos_inf":
        return np.zeros(scores.shape, dtype=np.bool_)
    if kind == "neg_inf":
        return np.ones(scores.shape, dtype=np.bool_)
    lam = float(thr["lam"])
    return scores >= lam


def _exact_coverage_ge_xi(n_accepted: int, n_total: int, xi: float) -> bool:
    """Exact rational comparison `n_accepted / n_total >= xi` with zero float rounding drift."""
    if n_total <= 0:
        return False
    return Fraction(int(n_accepted), int(n_total)) >= Fraction(str(float(xi)))


def calibrate_split_crc(
    cal_scores: np.ndarray,
    cal_losses: np.ndarray,
    *,
    alpha: float,
    bound_b: float = 1.0,
) -> dict[str, Any]:
    """Exact Theorem 2 Split-CRC threshold with `+B/(n+1)` and left-continuous strict `<`.

    hat_lam = sup { lam in R : (sum_{i: S_i < lam} L_i + B) / (n + 1) <= alpha }.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    l = np.asarray(cal_losses, dtype=np.float64)
    n = int(s.size)
    denom = float(n + 1)
    rhs = float(alpha) * denom + 1e-12

    total_l = float(np.sum(l))
    if total_l + bound_b <= rhs:
        thr = encode_threshold("pos_inf", None)
        return {
            **thr,
            "cal_n_accepted": n,
            "cal_coverage": 1.0,
            "cal_upper_risk": round((total_l + bound_b) / denom, 6),
        }

    if bound_b > rhs:
        thr = encode_threshold("neg_inf", None)
        return {
            **thr,
            "cal_n_accepted": 0,
            "cal_coverage": 0.0,
            "cal_upper_risk": round(bound_b / denom, 6),
        }

    uniq_desc = np.unique(s)[::-1]
    for u in uniq_desc:
        mask_lt = s < u
        sum_lt = float(np.sum(l[mask_lt]))
        if sum_lt + bound_b <= rhs:
            n_acc = int(np.sum(mask_lt))
            thr = encode_threshold("finite", float(u))
            return {
                **thr,
                "cal_n_accepted": n_acc,
                "cal_coverage": float(n_acc) / float(n) if n > 0 else 0.0,
                "cal_upper_risk": round((sum_lt + bound_b) / denom, 6),
            }

    thr = encode_threshold("neg_inf", None)
    return {
        **thr,
        "cal_n_accepted": 0,
        "cal_coverage": 0.0,
        "cal_upper_risk": round(bound_b / denom, 6),
    }


def dkw_epsilon(n: int, delta: float = DKW_DELTA_DEFAULT) -> float:
    """Two-sided Massart-DKW uniform CDF deviation bound sqrt(ln(2/delta) / (2n))."""
    if n <= 0 or not (0.0 < delta < 1.0):
        raise ValueError(f"Invalid DKW parameters n={n}, delta={delta}")
    return math.sqrt(math.log(2.0 / float(delta)) / (2.0 * float(n)))


def dkw_epsilon_onesided(n: int, delta: float) -> float:
    """One-sided Massart (1990) tight DKW bound sqrt(ln(1/delta) / (2n)) (valid for 0 < delta <= 0.5)."""
    if n <= 0 or not (0.0 < delta <= 0.5):
        raise ValueError(f"Invalid one-sided Massart DKW parameters n={n}, delta={delta} (require 0 < delta <= 0.5)")
    return math.sqrt(math.log(1.0 / float(delta)) / (2.0 * float(n)))


def calibrate_scrc_i_dkw(
    cal_scores: np.ndarray,
    cal_losses: np.ndarray,
    *,
    alpha: float,
    xi: float,
    delta: float = DKW_DELTA_DEFAULT,
    bound_b: float = 1.0,
) -> dict[str, Any]:
    """Tightened Split-CRC + Massart-DKW Coverage Gate (`SCRC-I-DKW`).

    Guarantee (finite-sample exact under i.i.d. Cal + Test):
      E[1_A * SelRisk(hat_lam)] <= alpha
    where A = {F_n(hat_lam_crc^-) >= xi} (exact unrounded empirical coverage gate) and
    hat_lam = hat_lam_crc on A, else -inf (abstain, selective risk = 0).

    Proof: Let G = {sup_u (F_n(u^-) - F(u^-)) <= eps_{n,delta}}, P(G^c) <= delta.
    Setting alpha_eff = max(0, alpha - B*delta) * xi_lcb where xi_lcb = max(0, xi - eps_{n,delta}):
      E[1_A * SelRisk(hat_lam)] <= E[L_{n+1} * 1[S_{n+1} < hat_lam_crc]] / xi_lcb + B * P(G^c)
                                <= alpha_eff / xi_lcb + B * delta = alpha.
    """
    n = int(cal_scores.size)
    eps = dkw_epsilon(n, delta)
    xi_lcb = max(0.0, float(xi) - eps)
    alpha_slack = max(0.0, float(alpha) - float(bound_b) * float(delta))
    alpha_eff = alpha_slack * xi_lcb
    feas_lhs = float(n + 1) * alpha_eff
    feasible = (xi_lcb > 0.0) and (alpha_slack > 0.0) and (feas_lhs >= float(bound_b) - 1e-12)

    base_meta: dict[str, Any] = {
        "method": "SCRC-I-DKW",
        "guarantee": "unconditional_abstain0_expected_selective_risk_le_alpha",
        "alpha": float(alpha),
        "xi": float(xi),
        "delta": float(delta),
        "bound_b": float(bound_b),
        "dkw_eps": round(eps, 6),
        "xi_lcb": round(xi_lcb, 6),
        "alpha_slack": round(alpha_slack, 6),
        "alpha_eff": round(alpha_eff, 6),
        "feasibility_lhs": round(feas_lhs, 6),
        "feasible": bool(feasible),
    }

    if not feasible:
        return {
            **encode_threshold("neg_inf", None),
            **base_meta,
            "coverage_gate_passed": False,
            "cal_n_accepted": 0,
            "cal_coverage_unfiltered": 0.0,
            "cal_coverage": 0.0,
        }

    res = calibrate_split_crc(cal_scores, cal_losses, alpha=alpha_eff, bound_b=bound_b)
    n_acc = int(res["cal_n_accepted"])
    raw_cov = float(n_acc) / float(n) if n > 0 else 0.0
    if not _exact_coverage_ge_xi(n_acc, n, xi):
        return {
            **encode_threshold("neg_inf", None),
            **base_meta,
            "coverage_gate_passed": False,
            "cal_n_accepted": 0,
            "cal_n_accepted_unfiltered": n_acc,
            "cal_coverage_unfiltered": raw_cov,
            "cal_coverage": 0.0,
        }

    return {
        **res,
        **base_meta,
        "coverage_gate_passed": True,
        "cal_n_accepted_unfiltered": n_acc,
        "cal_coverage_unfiltered": raw_cov,
        "cal_coverage": raw_cov,
    }


def _binom_cdf_le(r: int, k: int, p: float) -> float:
    """Exact log-space Binomial CDF P(Binom(k, p) <= r) with zero external dependencies."""
    if r < 0:
        return 0.0
    if r >= k or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_k1 = math.lgamma(k + 1)
    # Sum terms in log-space via log-sum-exp for full numerical stability
    log_terms = [
        lg_k1 - math.lgamma(j + 1) - math.lgamma(k - j + 1) + j * log_p + (k - j) * log_q
        for j in range(r + 1)
    ]
    m = max(log_terms)
    s = sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, math.exp(m) * s)


def clopper_pearson_ucb(r: int, k: int, delta_level: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for Binomial(k, p) at level delta_level.

    Returns p_ucb in [0, 1] such that P(Binom(k, p) <= r) <= delta_level for all p >= p_ucb.
    """
    if k <= 0 or r >= k:
        return 1.0
    if not (0.0 < delta_level < 1.0):
        raise ValueError(f"Invalid delta_level={delta_level}")
    if r <= 0:
        return 1.0 - (float(delta_level) ** (1.0 / float(k)))
    lo = float(r) / float(k)
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_le(r, k, mid) > float(delta_level):
            lo = mid
        else:
            hi = mid
    return hi  # Conservative upper bracket


def _bernoulli_kl(a: float, b: float) -> float:
    if a <= 0.0:
        return -math.log1p(-b) if b < 1.0 else math.inf
    if a >= 1.0:
        return -math.log(b) if b > 0.0 else math.inf
    if b <= 0.0 or b >= 1.0:
        return math.inf
    return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))


def hoeffding_kl_ucb(mu_hat_unit: float, k: int, delta_level: float) -> float:
    """Exact Hoeffding-Chernoff KL upper confidence bound (Hoeffding 1963 Thm 1; Bates et al. 2021 Prop 2).

    Valid non-asymptotically for ANY i.i.d. bounded random variables L_1, ..., L_k in [0, 1]:
      P(mu > hoeffding_kl_ucb(mu_hat, k, delta_level)) <= delta_level.
    """
    if k <= 0 or mu_hat_unit >= 1.0:
        return 1.0
    if not (0.0 < delta_level < 1.0):
        raise ValueError(f"Invalid delta_level={delta_level}")
    mu0 = max(0.0, min(1.0, float(mu_hat_unit)))
    rhs = math.log(1.0 / float(delta_level)) / float(k)
    if mu0 <= 0.0:
        return 1.0 - math.exp(-rhs)
    lo = mu0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _bernoulli_kl(mu0, mid) <= rhs:
            lo = mid
        else:
            hi = mid
    return hi  # Conservative upper bracket


def build_fit_candidate_thresholds(
    fit_scores: np.ndarray,
    *,
    quantiles: Sequence[float] = FIT_GRID_QUANTILES,
) -> list[tuple[str, float | None]]:
    """Build deterministic descending candidate thresholds strictly from independent Fit scores."""
    s_fit = np.asarray(fit_scores, dtype=np.float64)
    cands: list[tuple[str, float | None]] = [("pos_inf", None)]
    if s_fit.size > 0:
        qs = [float(np.quantile(s_fit, q)) for q in quantiles]
        seen: set[float] = set()
        for v in sorted(qs, reverse=True):
            if math.isfinite(v) and v not in seen:
                seen.add(v)
                cands.append(("finite", float(v)))
    return cands


def calibrate_scrc_pac(
    cal_scores: np.ndarray,
    cal_losses: np.ndarray,
    *,
    alpha: float,
    xi: float,
    delta: float = DKW_DELTA_DEFAULT,
    bound_b: float = 1.0,
    candidate_thresholds: Sequence[tuple[str, float | None]] | None = None,
    is_binary: bool | None = None,
    cont_slices: int = 20,
) -> dict[str, Any]:
    """True (1 - delta)-PAC Selective Risk Control (`SCRC-PAC`).

    Guarantee (finite-sample exact under i.i.d. Cal + Test, NO monotonicity assumption on
    conditional risk E[L | S < u]):
      P_{D_n}( 1_A * E[L | S < hat_lam, D_n] <= alpha ) >= 1 - delta.

    Two rigorously valid modes:
      1. `candidate_thresholds` provided (strictly independent of Cal, e.g., frozen from Fit):
         `SCRC-PAC-RCPS` (Bates et al. 2021) — Bonferroni union over the K fixed thresholds at
         per-threshold level delta/K; conditioned on N_u = k >= 1 accepted Cal items, accepted
         losses are i.i.d. from (L | S < u), bounded via exact Clopper-Pearson (binary) or
         exact Hoeffding-Chernoff KL UCB (continuous L in [0, B]).
      2. `candidate_thresholds is None` (standalone pure-Cal mode):
         `SCRC-PAC-DKW` — Simultaneous Massart (1990) one-sided DKW ratio UCB over ALL
         u in R union {+inf} simultaneously (2-component exact DKW for binary L in {0, B};
         M-slice layer-cake DKW union for continuous L in [0, B]).
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    l = np.asarray(cal_losses, dtype=np.float64)
    n = int(s.size)
    b_val = float(bound_b)
    if is_binary is None:
        is_binary_eff = bool(np.all((l <= 1e-12) | (np.abs(l - b_val) <= 1e-12)))
    else:
        is_binary_eff = bool(is_binary)

    eps_two = dkw_epsilon(n, delta)
    xi_lcb = max(0.0, float(xi) - eps_two)

    # ------------------------------------------------------------------
    # Mode 1: Fit-frozen fixed candidate grid (SCRC-PAC-RCPS, Bates et al.)
    # ------------------------------------------------------------------
    if candidate_thresholds is not None:
        grid = list(candidate_thresholds)
        k_grid = len(grid)
        if k_grid == 0:
            grid = [("pos_inf", None)]
            k_grid = 1
        delta_per = float(delta) / float(k_grid)
        ucb_kind = "clopper_pearson" if is_binary_eff else "hoeffding_kl"

        # Feasibility check: could 0 errors on ceil(xi * n) accepted points ever pass alpha?
        min_k_req = max(1, int(math.ceil(float(Fraction(str(float(xi))) * n))))
        min_possible_ucb = (
            clopper_pearson_ucb(0, min_k_req, delta_per) * b_val
            if is_binary_eff
            else hoeffding_kl_ucb(0.0, min_k_req, delta_per) * b_val
        )
        feasible = min_possible_ucb <= float(alpha) + 1e-12

        base_meta: dict[str, Any] = {
            "method": "SCRC-PAC-RCPS",
            "guarantee": "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
            "ucb_bound": ucb_kind,
            "alpha": float(alpha),
            "xi": float(xi),
            "delta": float(delta),
            "delta_per_grid": delta_per,
            "n_grid": k_grid,
            "bound_b": b_val,
            "dkw_eps": round(eps_two, 6),
            "xi_lcb": round(xi_lcb, 6),
            "min_possible_ucb_at_xi": round(min_possible_ucb, 6),
            "feasible": bool(feasible),
        }

        # Sort descending: pos_inf first, then finite values descending
        ordered = [g for g in grid if g[0] == "pos_inf"] + sorted(
            [g for g in grid if g[0] == "finite" and g[1] is not None],
            key=lambda x: float(x[1]),  # type: ignore[arg-type]
            reverse=True,
        )
        for kind, u_val in ordered:
            if kind == "pos_inf":
                acc = np.ones(n, dtype=np.bool_)
            else:
                acc = s < float(u_val)  # type: ignore[arg-type]
            k_acc = int(np.sum(acc))
            if k_acc <= 0 or not _exact_coverage_ge_xi(k_acc, n, xi):
                continue
            if is_binary_eff:
                r_err = int(round(float(np.sum(l[acc])) / b_val))
                ucb = clopper_pearson_ucb(r_err, k_acc, delta_per) * b_val
            else:
                mu_unit = float(np.mean(l[acc])) / b_val
                ucb = hoeffding_kl_ucb(mu_unit, k_acc, delta_per) * b_val
            if ucb <= float(alpha) + 1e-12:
                return {
                    **encode_threshold(kind, u_val),
                    **base_meta,
                    "coverage_gate_passed": True,
                    "cal_n_accepted": k_acc,
                    "cal_coverage": float(k_acc) / float(n),
                    "cal_emp_sel_risk": round(float(np.mean(l[acc])), 6),
                    "cal_pac_ucb": round(ucb, 6),
                }

        return {
            **encode_threshold("neg_inf", None),
            **base_meta,
            "coverage_gate_passed": False,
            "cal_n_accepted": 0,
            "cal_coverage": 0.0,
            "cal_emp_sel_risk": None,
            "cal_pac_ucb": None,
        }

    # ------------------------------------------------------------------
    # Mode 2: Standalone pure-Cal simultaneous Massart-DKW ratio (`SCRC-PAC-DKW`)
    # ------------------------------------------------------------------
    eps_f = dkw_epsilon_onesided(n, float(delta) / 2.0)  # == sqrt(ln(2/delta)/(2n))
    if is_binary_eff:
        m_slices = 1
        eps_l = eps_f
        l_upper = l
    else:
        m_slices = max(1, int(cont_slices))
        eps_l = dkw_epsilon_onesided(n, float(delta) / (2.0 * float(m_slices)))
        # Layer-cake upper step quantization: L <= (B/M) * ceil(M * L / B)
        l_upper = (b_val / float(m_slices)) * np.ceil(np.clip(l / b_val, 0.0, 1.0) * float(m_slices))

    c_lcb_min = max(0.0, float(xi) - eps_f)
    min_ucb_at_1 = (b_val * eps_l) / max(1.0 - eps_f, 1e-12) if (1.0 - eps_f) > 0.0 else math.inf
    feasible = (c_lcb_min > 0.0) and (min_ucb_at_1 <= float(alpha) + 1e-12)

    base_meta_dkw: dict[str, Any] = {
        "method": "SCRC-PAC-DKW",
        "guarantee": "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
        "ucb_bound": "simultaneous_massart_dkw_binary" if is_binary_eff else f"simultaneous_massart_dkw_{m_slices}slice",
        "alpha": float(alpha),
        "xi": float(xi),
        "delta": float(delta),
        "bound_b": b_val,
        "dkw_eps": round(eps_f, 6),
        "dkw_eps_loss": round(eps_l, 6),
        "xi_lcb": round(c_lcb_min, 6),
        "feasible": bool(feasible),
    }

    if c_lcb_min <= 0.0:
        return {
            **encode_threshold("neg_inf", None),
            **base_meta_dkw,
            "coverage_gate_passed": False,
            "cal_n_accepted": 0,
            "cal_coverage": 0.0,
            "cal_c_lcb": 0.0,
            "cal_pac_ucb": None,
        }

    # Check +inf first, then descending unique calibration scores
    candidates_dkw: list[tuple[str, float | None]] = [("pos_inf", None)] + [
        ("finite", float(u)) for u in np.unique(s)[::-1]
    ]
    for kind, u_val in candidates_dkw:
        acc = np.ones(n, dtype=np.bool_) if kind == "pos_inf" else (s < float(u_val))  # type: ignore[arg-type]
        k_acc = int(np.sum(acc))
        if not _exact_coverage_ge_xi(k_acc, n, xi):
            break  # Monotonic in u: smaller u has strictly smaller coverage
        f_n = float(k_acc) / float(n)
        c_lcb = f_n - eps_f
        if c_lcb <= 0.0:
            break
        m_n_upper = float(np.sum(l_upper[acc])) / float(n)
        ucb = (m_n_upper + b_val * eps_l) / c_lcb
        if ucb <= float(alpha) + 1e-12:
            return {
                **encode_threshold(kind, u_val),
                **base_meta_dkw,
                "coverage_gate_passed": True,
                "cal_n_accepted": k_acc,
                "cal_coverage": f_n,
                "cal_c_lcb": round(c_lcb, 6),
                "cal_emp_sel_risk": round(float(np.mean(l[acc])), 6) if k_acc > 0 else 0.0,
                "cal_pac_ucb": round(ucb, 6),
            }

    return {
        **encode_threshold("neg_inf", None),
        **base_meta_dkw,
        "coverage_gate_passed": False,
        "cal_n_accepted": 0,
        "cal_coverage": 0.0,
        "cal_c_lcb": 0.0,
        "cal_pac_ucb": None,
    }


# ---------------------------------------------------------------------------
# Full Pre-Registration Freezing Pipeline
# ---------------------------------------------------------------------------


def freeze_preregistration(
    *,
    model_key: str,
    manifest: Mapping[str, Any],
    fit_rows: Sequence[Mapping[str, Any]],
    cal_rows: Sequence[Mapping[str, Any]],
    l2: float = 2.0,
    err_threshold: float = 0.85,
    alphas: Sequence[float] = ALPHAS_DEFAULT,
    xis: Sequence[float] = XIS_DEFAULT,
    dkw_delta: float = DKW_DELTA_DEFAULT,
    strict_n: bool = True,
) -> dict[str, Any]:
    manifest_fit_ids = {str(r["item_id"]) for r in manifest["fit"]}
    manifest_cal_ids = {str(r["item_id"]) for r in manifest["cal"]}
    manifest_blind_ids = {str(r["item_id"]) for r in manifest["blind"]}
    manifest_blind_clean_ids = {str(r["item_id"]) for r in (manifest.get("blind_clean") or [])}
    manifest_cord_ids = {str(r["item_id"]) for r in (manifest.get("cord_v2") or [])}

    fit_ids = [str(r["item_id"]) for r in fit_rows]
    cal_ids = [str(r["item_id"]) for r in cal_rows]
    fit_id_set = set(fit_ids)
    cal_id_set = set(cal_ids)

    # Strict Unconditional Blind, Clean-Sibling & CORD-v2 Firewall Assertions
    if len(fit_id_set) != len(fit_ids):
        raise AssertionError("Duplicate item_ids in Fit JSONL")
    if len(cal_id_set) != len(cal_ids):
        raise AssertionError("Duplicate item_ids in Cal JSONL")
    if fit_id_set & manifest_blind_ids:
        raise AssertionError(f"BLIND LEAKAGE in Fit: {len(fit_id_set & manifest_blind_ids)} blind IDs!")
    if cal_id_set & manifest_blind_ids:
        raise AssertionError(f"BLIND LEAKAGE in Cal: {len(cal_id_set & manifest_blind_ids)} blind IDs!")
    if fit_id_set & manifest_blind_clean_ids:
        raise AssertionError(f"BLIND_CLEAN LEAKAGE in Fit: {len(fit_id_set & manifest_blind_clean_ids)} IDs!")
    if cal_id_set & manifest_blind_clean_ids:
        raise AssertionError(f"BLIND_CLEAN LEAKAGE in Cal: {len(cal_id_set & manifest_blind_clean_ids)} IDs!")
    if fit_id_set & manifest_cord_ids:
        raise AssertionError(f"CORD_V2 LEAKAGE in Fit: {len(fit_id_set & manifest_cord_ids)} IDs!")
    if cal_id_set & manifest_cord_ids:
        raise AssertionError(f"CORD_V2 LEAKAGE in Cal: {len(cal_id_set & manifest_cord_ids)} IDs!")
    if fit_id_set & cal_id_set:
        raise AssertionError(f"Fit/Cal overlap detected: {len(fit_id_set & cal_id_set)} IDs!")
    if any(r.get("track") == "clean_counterfactual" for r in fit_rows):
        raise AssertionError("clean_counterfactual leaked into Fit main pool!")
    if any(r.get("track") == "clean_counterfactual" for r in cal_rows):
        raise AssertionError("clean_counterfactual leaked into Cal CRC pool!")
    if strict_n:
        if fit_id_set != manifest_fit_ids:
            raise AssertionError(
                f"Fit IDs mismatch manifest: missing={len(manifest_fit_ids - fit_id_set)}, extra={len(fit_id_set - manifest_fit_ids)}"
            )
        if cal_id_set != manifest_cal_ids:
            raise AssertionError(
                f"Cal IDs mismatch manifest: missing={len(manifest_cal_ids - cal_id_set)}, extra={len(cal_id_set - manifest_cal_ids)}"
            )

    X_fit = extract_feature_matrix(fit_rows)
    y_fit_bin, y_fit_cont = extract_labels(fit_rows, err_threshold=err_threshold)
    fit_diag = extract_label_diagnostics(fit_rows, err_threshold=err_threshold)
    X_cal = extract_feature_matrix(cal_rows)
    y_cal_bin, y_cal_cont = extract_labels(cal_rows, err_threshold=err_threshold)
    cal_diag = extract_label_diagnostics(cal_rows, err_threshold=err_threshold)

    models_out: dict[str, Any] = {}
    for mname, cols, kind in PREREG_MODEL_SPECS:
        if kind == "raw_scalar":
            assert len(cols) == 1
            mcfg: dict[str, Any] = {"type": "raw_scalar", "cols": list(cols)}
        else:
            X_mat = np.column_stack([X_fit[c] for c in cols])
            w, b, mu, sd = fit_standard_logistic_l2(X_mat, y_fit_bin, l2=l2)
            mcfg = {
                "type": "logistic_l2",
                "l2": float(l2),
                "cols": list(cols),
                "w": [float(v) for v in w.tolist()],
                "b": float(b),
                "mu": [float(v) for v in mu.tolist()],
                "sd": [float(v) for v in sd.tolist()],
            }

        # Build Fit-frozen candidate threshold grid strictly from independent Fit scores
        s_fit = score_frozen_model(mcfg, X_fit)
        fit_grid = build_fit_candidate_thresholds(s_fit)

        # Score strictly on independent Cal (N=120) — NEVER on Fit!
        s_cal = score_frozen_model(mcfg, X_cal)

        split_crc_bin: dict[str, Any] = {}
        split_crc_cont: dict[str, Any] = {}
        scrc_i_dkw_bin: dict[str, Any] = {}
        scrc_pac_bin: dict[str, Any] = {}
        scrc_pac_dkw_bin: dict[str, Any] = {}
        scrc_i_dkw_cont: dict[str, Any] = {}
        scrc_pac_cont: dict[str, Any] = {}
        scrc_pac_dkw_cont: dict[str, Any] = {}

        for a in alphas:
            ak = f"alpha_{a:.2f}"
            split_crc_bin[ak] = calibrate_split_crc(s_cal, y_cal_bin, alpha=a, bound_b=1.0)
            split_crc_cont[ak] = calibrate_split_crc(s_cal, y_cal_cont, alpha=a, bound_b=1.0)
            for xi in xis:
                xk = f"alpha_{a:.2f}_xi_{xi:.2f}"
                scrc_i_dkw_bin[xk] = calibrate_scrc_i_dkw(s_cal, y_cal_bin, alpha=a, xi=xi, delta=dkw_delta, bound_b=1.0)
                scrc_pac_bin[xk] = calibrate_scrc_pac(
                    s_cal,
                    y_cal_bin,
                    alpha=a,
                    xi=xi,
                    delta=dkw_delta,
                    bound_b=1.0,
                    candidate_thresholds=fit_grid,
                    is_binary=True,
                )
                scrc_pac_dkw_bin[xk] = calibrate_scrc_pac(
                    s_cal,
                    y_cal_bin,
                    alpha=a,
                    xi=xi,
                    delta=dkw_delta,
                    bound_b=1.0,
                    candidate_thresholds=None,
                    is_binary=True,
                )
                scrc_i_dkw_cont[xk] = calibrate_scrc_i_dkw(s_cal, y_cal_cont, alpha=a, xi=xi, delta=dkw_delta, bound_b=1.0)
                scrc_pac_cont[xk] = calibrate_scrc_pac(
                    s_cal,
                    y_cal_cont,
                    alpha=a,
                    xi=xi,
                    delta=dkw_delta,
                    bound_b=1.0,
                    candidate_thresholds=fit_grid,
                    is_binary=False,
                )
                scrc_pac_dkw_cont[xk] = calibrate_scrc_pac(
                    s_cal,
                    y_cal_cont,
                    alpha=a,
                    xi=xi,
                    delta=dkw_delta,
                    bound_b=1.0,
                    candidate_thresholds=None,
                    is_binary=False,
                )

        mcfg["split_crc_binary"] = split_crc_bin
        mcfg["split_crc_continuous"] = split_crc_cont
        mcfg["scrc_i_dkw_binary"] = scrc_i_dkw_bin
        mcfg["scrc_pac_binary"] = scrc_pac_bin
        mcfg["scrc_pac_dkw_binary"] = scrc_pac_dkw_bin
        mcfg["scrc_i_dkw_continuous"] = scrc_i_dkw_cont
        mcfg["scrc_pac_continuous"] = scrc_pac_cont
        mcfg["scrc_pac_dkw_continuous"] = scrc_pac_dkw_cont
        models_out[mname] = mcfg

    payload: dict[str, Any] = {
        "schema_version": "paper08_wave2b_preregistration_v2",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_key": str(model_key),
        "manifest_sha256": str(manifest.get("manifest_sha256", "")),
        "blind_ids_sha256": _canonical_sha256(sorted(manifest_blind_ids)),
        "blind_clean_ids_sha256": _canonical_sha256(sorted(manifest_blind_clean_ids)),
        "cord_v2_ids_sha256": _canonical_sha256(sorted(manifest_cord_ids)),
        "blind_peeking_assertions": {
            "blind_jsonl_opened": False,
            "fit_vs_blind_overlap": 0,
            "cal_vs_blind_overlap": 0,
            "fit_or_cal_vs_blind_clean_overlap": 0,
            "fit_or_cal_vs_cord_v2_overlap": 0,
            "fit_vs_cal_overlap": 0,
            "clean_counterfactual_in_fit_or_cal": 0,
        },
        "calibration_config": {
            "err_threshold": float(err_threshold),
            "bound_b": 1.0,
            "l2_reg": float(l2),
            "alphas": [float(a) for a in alphas],
            "xis": [float(x) for x in xis],
            "dkw_delta": float(dkw_delta),
            "dkw_eps_cal": round(dkw_epsilon(len(cal_rows), dkw_delta), 6),
            "fit_grid_quantiles": list(FIT_GRID_QUANTILES),
        },
        "fit_summary": {
            "n_fit": len(fit_rows),
            "n_err_lt_85": int(np.sum(y_fit_bin)),
            "n_err_lt_85_score_only": fit_diag["n_err_lt_85_score_only"],
            "n_invalid": fit_diag["n_invalid"],
            "err_rate_lt_85": round(float(np.mean(y_fit_bin)), 4),
            "mean_continuous_loss": round(float(np.mean(y_fit_cont)), 4),
            "fit_ids": sorted(fit_ids),
        },
        "cal_summary": {
            "n_cal": len(cal_rows),
            "n_err_lt_85": int(np.sum(y_cal_bin)),
            "n_err_lt_85_score_only": cal_diag["n_err_lt_85_score_only"],
            "n_invalid": cal_diag["n_invalid"],
            "err_rate_lt_85": round(float(np.mean(y_cal_bin)), 4),
            "mean_continuous_loss": round(float(np.mean(y_cal_cont)), 4),
            "cal_ids": sorted(cal_ids),
        },
        "models": models_out,
    }
    payload["preregistration_sha256"] = _canonical_sha256(payload)
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Freeze Wave 2B pre-registered weights (Fit) & CRC/SCRC thresholds (Cal).")
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--manifest", required=True, help="Path to wave2b_manifest.json")
    ap.add_argument("--fit-jsonl", required=True, help="Scored Fit split JSONL (N=120)")
    ap.add_argument("--cal-jsonl", required=True, help="Scored Cal split JSONL (N=120)")
    ap.add_argument("--out-json", required=True, help="Output pre_registration_<model>.json")
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--dkw-delta", type=float, default=DKW_DELTA_DEFAULT)
    ap.add_argument("--use-ctrl240", action="store_true", help="Use manifest['ctrl240'] stratified sub-view (e.g. U4)")
    ap.add_argument("--allow-custom-n", action="store_true", help="Relax strict N=120 match (for unit tests only)")
    args = ap.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.use_ctrl240:
        manifest = {**manifest["ctrl240"], "manifest_sha256": manifest.get("manifest_sha256", "")}
    fit_rows = _read_jsonl(Path(args.fit_jsonl))
    cal_rows = _read_jsonl(Path(args.cal_jsonl))

    frozen = freeze_preregistration(
        model_key=args.model_key,
        manifest=manifest,
        fit_rows=fit_rows,
        cal_rows=cal_rows,
        l2=float(args.l2),
        dkw_delta=float(args.dkw_delta),
        strict_n=not bool(args.allow_custom_n),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "model_key": frozen["model_key"],
                "created_utc": frozen["created_utc"],
                "preregistration_sha256": frozen["preregistration_sha256"],
                "blind_ids_sha256": frozen["blind_ids_sha256"],
                "n_models": len(frozen["models"]),
                "fit_err_lt_85": frozen["fit_summary"]["n_err_lt_85"],
                "cal_err_lt_85": frozen["cal_summary"]["n_err_lt_85"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
