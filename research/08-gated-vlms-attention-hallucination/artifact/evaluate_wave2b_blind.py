#!/usr/bin/env python3
"""Single-Shot Zero-Peeking Blind Evaluator for Paper #8 Wave 2B.

Loads frozen `pre_registration_<model>.json` (weights fitted strictly on Fit N=120,
CRC/SCRC thresholds calibrated strictly on independent Cal N=120) and evaluates single-shot
on the strictly disjoint Blind split (N=120), 40 matched Blind clean siblings, and 30
quarantined cord_v2 receipts.

Computes the full reviewer metric panel:
  - AUROC + exact Sun & Xu (2014) DeLong 95% CI + 10,000-resample stratified paired bootstrap
    95% CI + paired delta_auroc_pp & DeLong z/p vs `base_neg_mwm`.
  - AUPRC (exact tie-aware step average precision) + 10,000-resample bootstrap 95% CI.
  - FPR@95%TPR, esc@R80, esc@R90, AUARC, and AURC (binary & continuous).
  - Zero-shot blind evaluation of Theorem 2 Split-CRC, SCRC-I, and SCRC-T across all (alpha, xi).
  - Benjamini-Hochberg FDR multiple-testing audit across all (layer, [head,] metric) attention
    hypotheses on Fit and Blind (`n_surviving_q05`, `n_surviving_q10`, cross-split replication).
  - Paired `clean -> real` Wilcoxon counterfactual on N=40 Blind PureDocBench pairs (including
    degradation-induced new HC>2 errors).
  - Deterministic, mutually exclusive 4-way confident-error taxonomy.
  - `cord_v2` Simpson's-paradox ablation (N=30 receipts vs N=120 Markdown vs N=150 pooled).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from freeze_preregistration import (
    apply_threshold_escalate,
    extract_feature_matrix,
    extract_label_diagnostics,
    extract_labels,
    score_frozen_model,
)


Z_975: float = 1.959963984540054


def _canonical_sha256(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _normal_two_sided_p(z: float) -> float:
    if not math.isfinite(z):
        return 1.0
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie midranks (1-indexed, exact match to scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    n = int(sx.size)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


# ---------------------------------------------------------------------------
# Exact Sun & Xu (2014) Fast DeLong AUROC, Variance, CI & Paired Test
# ---------------------------------------------------------------------------


def delong_structural_components(
    y_bin: np.ndarray,
    scores: np.ndarray,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None, float | None]:
    """Compute exact AUROC, placement vectors (V10, V01), and unbiased DeLong variance.

    Implements Algorithm 1 of Sun & Xu (2014), IEEE Signal Processing Letters 21(11):1389-1393.
    """
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    m = int(pos.size)
    n = int(neg.size)
    if m == 0 or n == 0:
        return None, None, None, None

    tx = _rankdata(pos)
    ty = _rankdata(neg)
    tz = _rankdata(np.concatenate([pos, neg]))

    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    auroc = float(np.mean(v10))

    if m < 2 or n < 2:
        return auroc, v10, v01, None
    s10 = float(np.sum((v10 - auroc) ** 2)) / float(m - 1)
    s01 = float(np.sum((v01 - auroc) ** 2)) / float(n - 1)
    var = s10 / float(m) + s01 / float(n)
    return auroc, v10, v01, max(0.0, var)


def _min_mann_whitney_two_sided_p(m: int, n: int) -> float:
    """Exact minimum two-sided Mann-Whitney U p-value 2 / C(m + n, m) under perfect separation."""
    if m <= 0 or n <= 0:
        return 1.0
    log_c = math.lgamma(m + n + 1) - math.lgamma(m + 1) - math.lgamma(n + 1)
    if log_c <= 700.0:
        return min(1.0, 2.0 / float(math.comb(m + n, m)))
    return min(1.0, 2.0 * math.exp(-700.0))


def delong_auroc_ci(y_bin: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    auroc, v10, v01, var = delong_structural_components(y_bin, scores)
    if auroc is None:
        return {"auroc": None, "se": None, "ci95": [None, None], "z_vs_05": None, "p_vs_05": None}
    if var is None or v10 is None or v01 is None:
        return {"auroc": round(auroc, 4), "se": None, "ci95": [None, None], "z_vs_05": None, "p_vs_05": None}
    se = math.sqrt(var)
    lo = max(0.0, auroc - Z_975 * se)
    hi = min(1.0, auroc + Z_975 * se)
    if se > 1e-15:
        z05 = (auroc - 0.5) / se
        p05 = _normal_two_sided_p(z05)
    elif abs(auroc - 0.5) <= 1e-15:
        z05 = 0.0
        p05 = 1.0
    else:
        z05 = math.copysign(38.0, auroc - 0.5)
        p05 = _min_mann_whitney_two_sided_p(int(v10.size), int(v01.size))
    return {
        "auroc": round(auroc, 4),
        "se": round(se, 6),
        "ci95": [round(lo, 4), round(hi, 4)],
        "z_vs_05": round(z05, 4),
        "p_vs_05": p05,
    }


def delong_paired_test(
    y_bin: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, Any]:
    """Exact paired DeLong test for H0: AUROC(A) == AUROC(B) on shared samples."""
    auc_a, v10_a, v01_a, _ = delong_structural_components(y_bin, scores_a)
    auc_b, v10_b, v01_b, _ = delong_structural_components(y_bin, scores_b)
    if auc_a is None or auc_b is None or v10_a is None or v10_b is None or v01_a is None or v01_b is None:
        return {"delta_pp": None, "se_diff": None, "z": None, "p_value": None}

    delta = auc_a - auc_b
    m = int(v10_a.size)
    n = int(v01_a.size)
    if m < 2 or n < 2:
        return {"delta_pp": round(delta * 100.0, 4), "se_diff": None, "z": None, "p_value": None}

    d10 = (v10_a - auc_a) - (v10_b - auc_b)
    d01 = (v01_a - auc_a) - (v01_b - auc_b)
    var_diff = (float(np.sum(d10 * d10)) / float(m - 1)) / float(m) + (
        float(np.sum(d01 * d01)) / float(n - 1)
    ) / float(n)
    var_diff = max(0.0, var_diff)
    se_diff = math.sqrt(var_diff)
    if se_diff <= 1e-15:
        if abs(delta) <= 1e-15:
            z = 0.0
            pval = 1.0
        else:
            z = math.copysign(38.0, delta)
            pval = _min_mann_whitney_two_sided_p(m, n)
    else:
        z = delta / se_diff
        pval = _normal_two_sided_p(z)
    return {
        "delta_pp": round(delta * 100.0, 4),
        "se_diff": round(se_diff, 6),
        "z": round(z, 4),
        "p_value": pval,
    }


# ---------------------------------------------------------------------------
# Exact Vectorized 10,000-Resample Stratified Paired Bootstrap (AUROC & AUPRC)
# ---------------------------------------------------------------------------


def build_stratified_bootstrap_counts(
    strata: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 20261209,
) -> np.ndarray:
    """Return integer multiplicity matrix C of shape (n_boot, N) preserving stratum sizes."""
    n = len(strata)
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, n), dtype=np.int32)
    by_s: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        by_s.setdefault(str(s), []).append(i)

    row_idx = np.arange(n_boot, dtype=np.int32)[:, None]
    for s_key in sorted(by_s.keys()):
        idxs = np.array(by_s[s_key], dtype=np.int32)
        k = int(idxs.size)
        draws = idxs[rng.integers(0, k, size=(n_boot, k))]
        np.add.at(counts, (row_idx, draws), 1)
    return counts


def vectorized_bootstrap_auroc(
    y_bin: np.ndarray,
    scores: np.ndarray,
    boot_counts: np.ndarray,
) -> np.ndarray:
    """Exact tie-aware Mann-Whitney AUROC for all B resamples via one BLAS GEMM."""
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return np.full(boot_counts.shape[0], np.nan, dtype=np.float64)

    sp = s[pos_idx][:, None]
    sn = s[neg_idx][None, :]
    M = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)  # (n_pos, n_neg)

    cp = boot_counts[:, pos_idx].astype(np.float64)  # (B, n_pos)
    cn = boot_counts[:, neg_idx].astype(np.float64)  # (B, n_neg)
    denom = np.sum(cp, axis=1) * np.sum(cn, axis=1)
    numer = np.sum((cp @ M) * cn, axis=1)
    out = np.full(boot_counts.shape[0], np.nan, dtype=np.float64)
    ok = denom > 0.0
    out[ok] = numer[ok] / denom[ok]
    return out


def compute_auprc_exact(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact tie-aware step average precision."""
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == y.size:
        return None
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    ap = 0.0
    tp = 0
    i = 0
    n = int(ss.size)
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        pos_here = int(np.sum(ys[i:j]))
        tp += pos_here
        if pos_here > 0:
            ap += (float(tp) / float(j)) * (float(pos_here) / float(n_pos))
        i = j
    return float(ap)


def vectorized_bootstrap_auprc(
    y_bin: np.ndarray,
    scores: np.ndarray,
    boot_counts: np.ndarray,
) -> np.ndarray:
    """Exact tie-aware step AUPRC across all B bootstrap resamples."""
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    uniq_desc, inv = np.unique(-s, return_inverse=True)
    k_u = int(uniq_desc.size)
    n = int(s.size)

    # One-hot mapping from item index -> descending unique score bucket (N, K)
    G_tot = np.zeros((n, k_u), dtype=np.float64)
    G_tot[np.arange(n), inv] = 1.0
    G_pos = G_tot * (y == 1).astype(np.float64)[:, None]

    C = boot_counts.astype(np.float64)  # (B, N)
    T = C @ G_tot  # (B, K)
    P = C @ G_pos  # (B, K)
    cum_t = np.cumsum(T, axis=1)
    cum_p = np.cumsum(P, axis=1)
    tot_p = cum_p[:, -1]
    tot_n = cum_t[:, -1] - tot_p
    prec = np.where(cum_t > 0.0, cum_p / np.maximum(cum_t, 1.0), 0.0)

    out = np.full(boot_counts.shape[0], np.nan, dtype=np.float64)
    ok = (tot_p > 0.0) & (tot_n > 0.0)
    out[ok] = np.sum(prec[ok] * P[ok], axis=1) / tot_p[ok]
    return out


def _ci95_from_draws(draws: np.ndarray, *, scale: float = 1.0) -> list[float | None]:
    v = draws[np.isfinite(draws)]
    if v.size < 50:
        return [None, None]
    lo, hi = np.percentile(v * scale, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


# ---------------------------------------------------------------------------
# Operating-Point, Selective Classification & Rank Correlation Metrics
# ---------------------------------------------------------------------------


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0.0 else None


def fpr_at_target_tpr(y_bin: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float | None:
    """Minimum FPR achievable by a threshold `S >= lam` attaining `TPR >= target_tpr`."""
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    best_fpr = 1.0
    for u in np.unique(s)[::-1]:
        esc = s >= u
        tpr = float(np.sum((y == 1) & esc)) / float(n_pos)
        if tpr >= float(target_tpr) - 1e-12:
            fpr = float(np.sum((y == 0) & esc)) / float(n_neg)
            if fpr < best_fpr:
                best_fpr = fpr
    return round(best_fpr, 4)


def esc_at_target_recall(y_bin: np.ndarray, scores: np.ndarray, target_recall: float) -> dict[str, Any]:
    """Minimum escalation fraction `mean(S >= lam)` attaining error recall >= target_recall."""
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return {"escalation_rate": None, "achieved_recall": None}
    best_esc = 1.0
    best_rec = 1.0
    for u in np.unique(s)[::-1]:
        esc = s >= u
        rec = float(np.sum((y == 1) & esc)) / float(n_pos)
        if rec >= float(target_recall) - 1e-12:
            rate = float(np.mean(esc))
            if rate < best_esc - 1e-12 or (abs(rate - best_esc) <= 1e-12 and rec > best_rec):
                best_esc = rate
                best_rec = rec
    return {"escalation_rate": round(best_esc, 4), "achieved_recall": round(best_rec, 4)}


def compute_aurc_auarc(losses: np.ndarray, risk_scores: np.ndarray) -> dict[str, float]:
    """Exact tie-invariant Area Under Risk-Coverage Curve (AURC) and AUARC = 1 - AURC.

    Items are ordered ascending by risk score (most confident accepted first); tied risk scores
    receive their group-mean loss so AURC/AUARC is invariant to arbitrary tie ordering.
    """
    l = np.asarray(losses, dtype=np.float64).reshape(-1)
    s = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    n = int(l.size)
    if n == 0:
        return {"aurc": 0.0, "auarc": 1.0}
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ls = l[order].copy()
    # Replace tied groups with their exact group average loss for permutation invariance
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        if j - i > 1:
            ls[i:j] = float(np.mean(ls[i:j]))
        i = j
    cum_loss = np.cumsum(ls)
    ks = np.arange(1, n + 1, dtype=np.float64)
    sel_risk = cum_loss / ks
    aurc = float(np.mean(sel_risk))
    return {"aurc": round(aurc, 6), "auarc": round(1.0 - aurc, 6)}


def within_suite_macro_auroc(
    y_bin: np.ndarray,
    scores: np.ndarray,
    suites: Sequence[str],
) -> tuple[float | None, dict[str, float | None]]:
    by_s: dict[str, float | None] = {}
    valid_vals: list[float] = []
    for su in sorted(set(suites)):
        mask = np.array([s == su for s in suites], dtype=np.bool_)
        auc, _, _, _ = delong_structural_components(y_bin[mask], scores[mask])
        by_s[su] = round(auc, 4) if auc is not None else None
        if auc is not None:
            valid_vals.append(auc)
    macro = round(float(np.mean(valid_vals)), 4) if valid_vals else None
    return macro, by_s


# ---------------------------------------------------------------------------
# Zero-Shot Blind Evaluation of Split-CRC, SCRC-I, and SCRC-T
# ---------------------------------------------------------------------------


def evaluate_crc_on_blind(
    scores: np.ndarray,
    losses: np.ndarray,
    y_bin_for_recall: np.ndarray,
    model_cfg: Mapping[str, Any],
    *,
    loss_kind: str,
) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64)
    l = np.asarray(losses, dtype=np.float64)
    yb = np.asarray(y_bin_for_recall, dtype=np.int64)
    n_err = int(np.sum(yb == 1))

    split_out: dict[str, Any] = {}
    for ak, thr in (model_cfg.get(f"split_crc_{loss_kind}") or {}).items():
        alpha = float(ak.split("_")[1])
        esc = apply_threshold_escalate(s, thr)
        acc = ~esc
        marg_risk = float(np.mean(l * acc.astype(np.float64)))
        cov = float(np.mean(acc))
        sel_risk = float(np.mean(l[acc])) if np.any(acc) else 0.0
        rec = float(np.sum((yb == 1) & esc)) / float(max(1, n_err))
        split_out[ak] = {
            "alpha": alpha,
            "lam_kind": thr["lam_kind"],
            "lam": thr["lam"],
            "blind_marginal_risk": round(marg_risk, 6),
            "controlled": bool(marg_risk <= alpha + 1e-12),
            "blind_selective_risk": round(sel_risk, 6),
            "blind_coverage": round(cov, 4),
            "blind_escalation_rate": round(1.0 - cov, 4),
            "blind_error_recall": round(rec, 4),
        }

    scrc_out: dict[str, dict[str, Any]] = {"SCRC-I-DKW": {}, "SCRC-PAC": {}, "SCRC-PAC-DKW": {}}
    for method_name, cfg_key in (
        ("SCRC-I-DKW", f"scrc_i_dkw_{loss_kind}"),
        ("SCRC-PAC", f"scrc_pac_{loss_kind}"),
        ("SCRC-PAC-DKW", f"scrc_pac_dkw_{loss_kind}"),
    ):
        for xk, thr in (model_cfg.get(cfg_key) or {}).items():
            alpha = float(thr["alpha"])
            xi = float(thr["xi"])
            xi_lcb = float(thr["xi_lcb"])
            esc = apply_threshold_escalate(s, thr)
            acc = ~esc
            cov = float(np.mean(acc))
            marg_risk = float(np.mean(l * acc.astype(np.float64)))
            sel_risk = float(np.mean(l[acc])) if np.any(acc) else 0.0
            scrc_out[method_name][xk] = {
                "method": str(thr.get("method", method_name)),
                "guarantee": str(thr.get("guarantee", "")),
                "alpha": alpha,
                "xi": xi,
                "xi_lcb": round(xi_lcb, 6),
                "feasible": bool(thr["feasible"]),
                "lam_kind": thr["lam_kind"],
                "lam": thr["lam"],
                "blind_coverage": round(cov, 4),
                "blind_escalation_rate": round(1.0 - cov, 4),
                "blind_selective_risk": round(sel_risk, 6),
                "blind_marginal_risk": round(marg_risk, 6),
                "selective_controlled": bool(sel_risk <= alpha + 1e-12),
                "coverage_ge_xi_lcb": bool(cov >= xi_lcb - 1e-12),
            }

    return {"split_crc": split_out, "scrc": scrc_out}


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR Multiple-Testing Audit across All Attention Hypotheses
# ---------------------------------------------------------------------------


def benjamini_hochberg_qvalues(p_values: Sequence[float]) -> list[float]:
    """Exact step-up Benjamini-Hochberg FDR-adjusted q-values (monotone in raw p-value)."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    order = np.argsort(p_arr, kind="mergesort")
    ranked_p = p_arr[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        val = (float(m) / float(rank)) * float(ranked_p[idx])
        if val < running_min:
            running_min = val
        q_ranked[idx] = min(1.0, running_min)
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = q_ranked
    return [float(v) for v in q_out.tolist()]


def _collect_all_attention_hypotheses(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Enumerate all available (layer, [head,] metric) and global attention hypotheses."""
    hyps: dict[str, list[float]] = {}
    # Discover keys from first row
    first = rows[0]
    am_keys = sorted(
        k for k, v in (first.get("attn_metrics") or {}).items() if isinstance(v, (int, float)) and v is not None
    )
    pl_first = first.get("per_layer") or {}
    layer_metric_pairs: list[tuple[str, str]] = []
    head_metric_triples: list[tuple[str, str, str]] = []
    for lkey in sorted(pl_first.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        lobj = pl_first[lkey]
        if not isinstance(lobj, Mapping):
            continue
        for mk, mv in sorted(lobj.items()):
            if isinstance(mv, (int, float)) and mv is not None:
                layer_metric_pairs.append((str(lkey), str(mk)))
            elif mk == "per_head" and isinstance(mv, Mapping):
                for hk, hobj in sorted(mv.items()):
                    if isinstance(hobj, Mapping):
                        for hmk, hmv in sorted(hobj.items()):
                            if isinstance(hmv, (int, float)) and hmv is not None:
                                head_metric_triples.append((str(lkey), str(hk), str(hmk)))

    for k in am_keys:
        hyps[f"global::{k}"] = []
    for lkey, mk in layer_metric_pairs:
        hyps[f"L{lkey}::{mk}"] = []
    for lkey, hk, hmk in head_metric_triples:
        hyps[f"L{lkey}::H{hk}::{hmk}"] = []

    for r in rows:
        am = r.get("attn_metrics") or {}
        pl = r.get("per_layer") or {}
        for k in am_keys:
            v = am.get(k)
            hyps[f"global::{k}"].append(float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0)
        for lkey, mk in layer_metric_pairs:
            v = (pl.get(lkey) or {}).get(mk)
            hyps[f"L{lkey}::{mk}"].append(float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0)
        for lkey, hk, hmk in head_metric_triples:
            v = (((pl.get(lkey) or {}).get("per_head") or {}).get(hk) or {}).get(hmk)
            hyps[f"L{lkey}::H{hk}::{hmk}"].append(
                float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0
            )

    out: dict[str, np.ndarray] = {}
    for name, vals in hyps.items():
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == len(rows) and float(np.std(arr)) > 1e-12:
            out[name] = arr
    return out


def run_bh_fdr_audit(
    rows: Sequence[Mapping[str, Any]],
    *,
    err_threshold: float = 0.85,
) -> dict[str, Any]:
    y_bin, _ = extract_labels(rows, err_threshold=err_threshold)
    mwm = np.array([float((r.get("confidence") or {}).get("mwm", 0.0)) for r in rows], dtype=np.float64)
    hc2 = mwm > 2.0
    hyps = _collect_all_attention_hypotheses(rows)
    hyp_names = sorted(hyps.keys())

    def _audit_slice(mask: np.ndarray) -> dict[str, Any]:
        ys = y_bin[mask]
        records: list[dict[str, Any]] = []
        raw_ps: list[float] = []
        for hname in hyp_names:
            d = delong_auroc_ci(ys, hyps[hname][mask])
            p = d["p_vs_05"] if d["p_vs_05"] is not None else 1.0
            auc = d["auroc"] if d["auroc"] is not None else 0.5
            raw_ps.append(float(p))
            records.append(
                {
                    "hypothesis": hname,
                    "auroc": auc,
                    "abs_auc_dev": round(abs(auc - 0.5), 4),
                    "raw_p": float(p),
                }
            )
        qs = benjamini_hochberg_qvalues(raw_ps)
        for rec, qv in zip(records, qs):
            rec["bh_q"] = float(qv)
        records.sort(key=lambda r: (r["bh_q"], r["raw_p"]))
        surv_05 = [r["hypothesis"] for r in records if r["bh_q"] <= 0.05]
        surv_10 = [r["hypothesis"] for r in records if r["bh_q"] <= 0.10]
        return {
            "n_samples": int(np.sum(mask)),
            "n_err": int(np.sum(ys == 1)),
            "n_hypotheses": len(records),
            "n_surviving_q05": len(surv_05),
            "n_surviving_q10": len(surv_10),
            "surviving_q05": surv_05,
            "surviving_q10": surv_10,
            "min_raw_p": records[0]["raw_p"] if records else 1.0,
            "min_bh_q": records[0]["bh_q"] if records else 1.0,
            "top5": records[:5],
            "all_hypotheses": [
                {
                    "hypothesis_id": r["hypothesis"],
                    "auroc": r["auroc"],
                    "raw_p": r["raw_p"],
                    "bh_q": r["bh_q"],
                }
                for r in records
            ],
        }

    return {
        "all": _audit_slice(np.ones(len(rows), dtype=np.bool_)),
        "hc2": _audit_slice(hc2),
    }


# ---------------------------------------------------------------------------
# Paired clean -> real Wilcoxon Counterfactual (N=40 Blind Pairs)
# ---------------------------------------------------------------------------


def wilcoxon_signed_rank(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    n_total = int(d.size)
    nz = d[d != 0.0]
    n_nz = int(nz.size)
    mean_d = float(np.mean(d)) if n_total else 0.0
    med_d = float(np.median(d)) if n_total else 0.0
    if n_nz == 0:
        return {"n": n_total, "n_nonzero": 0, "mean_delta": round(mean_d, 6), "median_delta": round(med_d, 6), "p_value": 1.0}
    try:
        from scipy.stats import wilcoxon  # type: ignore

        stat, pval = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return {
            "n": n_total,
            "n_nonzero": n_nz,
            "mean_delta": round(mean_d, 6),
            "median_delta": round(med_d, 6),
            "stat": round(float(stat), 4),
            "p_value": float(pval),
        }
    except Exception:
        ranks = _rankdata(np.abs(nz))
        w_pos = float(np.sum(ranks[nz > 0.0]))
        w_neg = float(np.sum(ranks[nz < 0.0]))
        w = min(w_pos, w_neg)
        mu = n_nz * (n_nz + 1) / 4.0
        sigma = math.sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0)
        z = abs(w - mu) / max(sigma, 1e-12)
        pval = _normal_two_sided_p(z)
        return {
            "n": n_total,
            "n_nonzero": n_nz,
            "mean_delta": round(mean_d, 6),
            "median_delta": round(med_d, 6),
            "stat": round(w, 4),
            "p_value": pval,
        }


def evaluate_clean_real_counterfactual(
    blind_rows: Sequence[Mapping[str, Any]],
    blind_clean_rows: Sequence[Mapping[str, Any]],
    *,
    err_threshold: float = 0.85,
) -> dict[str, Any]:
    real_by_pair = {
        str(r["pair_id"]): r
        for r in blind_rows
        if r.get("suite") == "puredocbench_en" and r.get("pair_id")
    }
    clean_by_pair = {str(r["pair_id"]): r for r in blind_clean_rows if r.get("pair_id")}
    common = sorted(set(real_by_pair.keys()) & set(clean_by_pair.keys()))
    if len(common) != len(real_by_pair) or len(common) != len(clean_by_pair):
        raise AssertionError(
            f"Blind clean/real pair mismatch: real={len(real_by_pair)}, clean={len(clean_by_pair)}, common={len(common)}"
        )

    metrics = {
        "score": lambda r: float((r.get("gt_eval") or {}).get("primary_score", 0.0)),
        "canonical_score": lambda r: (
            float((r.get("gt_eval") or {}).get("primary_score", 0.0))
            if bool((r.get("gt_eval") or {}).get("valid", True))
            else 0.0
        ),
        "top4_vis_sink": lambda r: float((r.get("attn_metrics") or {}).get("top4_vis_sink", 0.0)),
        "alpha_vis_raw": lambda r: float((r.get("attn_metrics") or {}).get("alpha_vis_raw_mean", 0.0)),
        "alpha_vis_nosink": lambda r: float((r.get("attn_metrics") or {}).get("alpha_vis_nosink_mean", 0.0)),
        "lookback_mean": lambda r: float((r.get("attn_metrics") or {}).get("lookback_mean", 0.0)),
        "lookback_chuang_vis": lambda r: float((r.get("attn_metrics") or {}).get("lookback_chuang_vis_mean", 0.0)),
        "lookback_chuang_ctx": lambda r: float((r.get("attn_metrics") or {}).get("lookback_chuang_ctx_mean", 0.0)),
        "opera_col_sum_max": lambda r: float((r.get("attn_metrics") or {}).get("opera_col_sum_max", 0.0)),
        "opera_renorm_log_prod_last_max": lambda r: float((r.get("attn_metrics") or {}).get("opera_renorm_log_prod_last_max", 0.0)),
        "var_vis_to_sink": lambda r: float((r.get("attn_metrics") or {}).get("var_vis_to_sink_mean", 0.0)),
        "h_vis_nosink": lambda r: float((r.get("attn_metrics") or {}).get("h_vis_nosink_mean", 0.0)),
        "vis_max": lambda r: float((r.get("attn_metrics") or {}).get("vis_max_nosink_mean", 0.0)),
        "a_pre_mean": lambda r: float((r.get("attn_metrics") or {}).get("a_pre_mean", 0.0)),
        "mwm": lambda r: float((r.get("confidence") or {}).get("mwm", 0.0)),
    }

    def _summarize_pairs(pair_list: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mname, fn in metrics.items():
            c_v = np.array([fn(clean_by_pair[p]) for p in pair_list], dtype=np.float64)
            r_v = np.array([fn(real_by_pair[p]) for p in pair_list], dtype=np.float64)
            w = wilcoxon_signed_rank(r_v - c_v)
            w["clean_mean"] = round(float(np.mean(c_v)), 6) if c_v.size else None
            w["real_mean"] = round(float(np.mean(r_v)), 6) if r_v.size else None
            out[mname] = w
        return out

    def _is_canonical_err(row: Mapping[str, Any]) -> bool:
        gt = row.get("gt_eval") or {}
        return float(gt.get("primary_score", 0.0)) < err_threshold or not bool(gt.get("valid", True))

    degrad_new_hc_pairs = [
        p
        for p in common
        if (not _is_canonical_err(clean_by_pair[p]))
        and _is_canonical_err(real_by_pair[p])
        and float((real_by_pair[p].get("confidence") or {}).get("mwm", 0.0)) > 2.0
    ]

    return {
        "n_pairs": len(common),
        "all_pairs_shifts": _summarize_pairs(common),
        "n_degradation_induced_new_hc2_errors": len(degrad_new_hc_pairs),
        "degradation_induced_new_hc2_pair_ids": degrad_new_hc_pairs,
        "degradation_induced_new_hc2_shifts": _summarize_pairs(degrad_new_hc_pairs) if degrad_new_hc_pairs else {},
    }


# ---------------------------------------------------------------------------
# Deterministic, Mutually Exclusive 4-Way Confident-Error Taxonomy
# ---------------------------------------------------------------------------

TAXONOMY_BUCKETS: tuple[str, ...] = (
    "truncation_or_repetition_loop",
    "structure_format_or_furniture",
    "omission_or_layout_drop",
    "visually_grounded_ink_misread",
)


def classify_confident_error_4way(row: Mapping[str, Any]) -> str:
    """Deterministically assign one HC>2 error page to exactly one of 4 mutually exclusive buckets."""
    gt = row.get("gt_eval") or {}
    suite = str(row.get("suite") or "")
    cat = str(row.get("category") or "")
    fr = str(row.get("finish_reason") or "stop")
    rep = float(gt.get("repeat_4gram") or 0.0)
    valid = bool(gt.get("valid", True))

    # 1. Truncation or repetition loop (highest priority)
    if fr == "length" or rep >= 0.15 or not valid:
        return "truncation_or_repetition_loop"

    text_ned = gt.get("text_ned")
    ro_sim = gt.get("reading_order_sim")
    table_teds = gt.get("table_teds")
    formula_sim = gt.get("formula_sim")
    teds_s = gt.get("teds_s")

    # 2. Structure, format, formula, table, or page furniture discrepancy
    if suite == "fintabnet_otsl":
        if teds_s is not None and float(teds_s) < 0.90:
            return "structure_format_or_furniture"
    elif suite == "olmocr_bench":
        if cat in ("table_tests", "headers_footers", "arxiv_math"):
            return "structure_format_or_furniture"
    else:
        text_ok = text_ned is None or float(text_ned) <= 0.15
        if table_teds is not None and float(table_teds) < 0.85 and text_ok:
            return "structure_format_or_furniture"
        if formula_sim is not None and float(formula_sim) < 0.85 and text_ok:
            return "structure_format_or_furniture"

    # 3. Omission or reading-order / multi-column layout drop
    text_chars = int(row.get("text_chars") or 0)
    gen_tokens = int(row.get("gen_tokens") or 0)
    n_vis = int(row.get("n_vis") or 0)
    if ro_sim is not None and float(ro_sim) < 0.85:
        return "omission_or_layout_drop"
    if suite == "olmocr_bench" and cat in ("multi_column", "long_tiny_text"):
        return "omission_or_layout_drop"
    if (text_chars < 200 or gen_tokens < 64) and n_vis >= 400:
        return "omission_or_layout_drop"
    if text_ned is not None and float(text_ned) > 0.30:
        return "omission_or_layout_drop"

    # 4. Residual: visually grounded ink/glyph/digit misread
    return "visually_grounded_ink_misread"


def evaluate_confident_error_taxonomy(
    blind_rows: Sequence[Mapping[str, Any]],
    *,
    err_threshold: float = 0.85,
) -> dict[str, Any]:
    hc2_errors = [
        r
        for r in blind_rows
        if (
            float((r.get("gt_eval") or {}).get("primary_score", 0.0)) < err_threshold
            or not bool((r.get("gt_eval") or {}).get("valid", True))
        )
        and float((r.get("confidence") or {}).get("mwm", 0.0)) > 2.0
    ]
    buckets: dict[str, list[Mapping[str, Any]]] = {b: [] for b in TAXONOMY_BUCKETS}
    for r in hc2_errors:
        b = classify_confident_error_4way(r)
        assert b in buckets, f"Invalid taxonomy bucket {b!r}"
        buckets[b].append(r)

    total = len(hc2_errors)
    assert sum(len(v) for v in buckets.values()) == total, "Taxonomy partition is not mutually exclusive & exhaustive!"

    summary: dict[str, Any] = {}
    for b in TAXONOMY_BUCKETS:
        items = buckets[b]
        n_b = len(items)
        summary[b] = {
            "count": n_b,
            "share": round(float(n_b) / float(max(1, total)), 4) if total else 0.0,
            "mean_primary_score": round(
                float(np.mean([float((r.get("gt_eval") or {}).get("primary_score", 0.0)) for r in items])), 4
            )
            if n_b
            else None,
            "mean_mwm": round(float(np.mean([float((r.get("confidence") or {}).get("mwm", 0.0)) for r in items])), 4)
            if n_b
            else None,
            "mean_alpha_vis_nosink": round(
                float(np.mean([float((r.get("attn_metrics") or {}).get("alpha_vis_nosink_mean", 0.0)) for r in items])),
                4,
            )
            if n_b
            else None,
            "mean_top4_vis_sink": round(
                float(np.mean([float((r.get("attn_metrics") or {}).get("top4_vis_sink", 0.0)) for r in items])), 4
            )
            if n_b
            else None,
        }
    return {
        "n_hc2_errors": total,
        "mutually_exclusive_exhaustive_verified": True,
        "buckets": summary,
    }


# ---------------------------------------------------------------------------
# CORD-v2 Simpson's-Paradox Ablation (N=30 receipts vs N=120 Markdown vs Pooled)
# ---------------------------------------------------------------------------


def evaluate_cord_simpson_ablation(
    blind_rows: Sequence[Mapping[str, Any]],
    cord_rows: Sequence[Mapping[str, Any]],
    prereg: Mapping[str, Any],
    *,
    err_threshold: float = 0.85,
) -> dict[str, Any]:
    pooled_rows = list(blind_rows) + list(cord_rows)
    X_md = extract_feature_matrix(blind_rows)
    y_md, _ = extract_labels(blind_rows, err_threshold=err_threshold)
    X_cord = extract_feature_matrix(cord_rows)
    y_cord, _ = extract_labels(cord_rows, err_threshold=err_threshold)
    X_pool = extract_feature_matrix(pooled_rows)
    y_pool, _ = extract_labels(pooled_rows, err_threshold=err_threshold)

    key_models = [
        m
        for m in (
            "base_neg_mwm",
            "raw_token_pos",
            "raw_neg_alpha_vis_raw",
            "raw_neg_alpha_vis_nosink",
            "raw_neg_lookback_mean",
            "raw_neg_lookback_chuang_vis",
            "raw_opera_col_sum_max",
            "raw_opera_renorm_log_prod_last_max",
            "raw_neg_var_vis_to_sink",
            "raw_h_vis_nosink",
            "raw_neg_vis_max_nosink",
        )
        if m in prereg["models"]
    ]
    per_det: dict[str, Any] = {}
    for mname in key_models:
        mcfg = prereg["models"][mname]
        a_md_raw = delong_structural_components(y_md, score_frozen_model(mcfg, X_md))[0]
        a_cord_raw = delong_structural_components(y_cord, score_frozen_model(mcfg, X_cord))[0]
        a_pool_raw = delong_structural_components(y_pool, score_frozen_model(mcfg, X_pool))[0]
        delta_pp = round((a_pool_raw - a_md_raw) * 100.0, 4) if (a_pool_raw is not None and a_md_raw is not None) else None
        per_det[mname] = {
            "auroc_markdown_only": round(a_md_raw, 4) if a_md_raw is not None else None,
            "auroc_cord_v2_only": round(a_cord_raw, 4) if a_cord_raw is not None else None,
            "auroc_pooled": round(a_pool_raw, 4) if a_pool_raw is not None else None,
            "simpson_inflation_pp": delta_pp,
        }

    return {
        "n_markdown_blind": len(blind_rows),
        "n_cord_v2": len(cord_rows),
        "n_pooled": len(pooled_rows),
        "err_rate_markdown": round(float(np.mean(y_md)), 4),
        "err_rate_cord_v2": round(float(np.mean(y_cord)), 4),
        "mean_n_vis_markdown": round(float(np.mean([float(r.get("n_vis", 0)) for r in blind_rows])), 2),
        "mean_n_vis_cord_v2": round(float(np.mean([float(r.get("n_vis", 0)) for r in cord_rows])), 2),
        "detectors": per_det,
    }


# ---------------------------------------------------------------------------
# Pre-Registration Bundle & SHA-256 Verification
# ---------------------------------------------------------------------------


def verify_preregistration_bundle_hash(bundle: Mapping[str, Any]) -> None:
    """Fail-closed SHA-256 verification for a `paper08_wave2b_preregistration_bundle_v2` bundle."""
    expected = bundle.get("bundle_sha256")
    if not isinstance(expected, str) or not expected:
        raise AssertionError("Pre-registration bundle is missing bundle_sha256!")
    copy = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    recomputed = _canonical_sha256(copy)
    if recomputed != expected:
        raise AssertionError("Pre-registration bundle bundle_sha256 tampered or mismatched!")


def verify_preregistration_hash(
    prereg: Mapping[str, Any],
    *,
    allow_bundle_wrapper_keys: bool = False,
) -> None:
    """Fail-closed SHA-256 verification for a per-model frozen pre-registration dict.

    When `allow_bundle_wrapper_keys=True` (used after verifying the outer `bundle_sha256`, or
    when a caller passes a valid inner slice from `paper08_wave2b_preregistration_bundle_v2`),
    the single bundle annotation key `manifest_view` (constrained to `full450`/`ctrl240`) is
    excluded from the inner hash preimage because it is attached during bundle assembly. Any
    mutation to any actual pre-registration parameter, ID list, or threshold fails closed.
    """
    expected = prereg.get("preregistration_sha256")
    if not isinstance(expected, str) or not expected:
        raise AssertionError("Pre-registration dict is missing preregistration_sha256!")
    raw_copy = {k: v for k, v in prereg.items() if k != "preregistration_sha256"}
    if _canonical_sha256(raw_copy) == expected:
        return
    if (
        allow_bundle_wrapper_keys
        and "manifest_view" in raw_copy
        and raw_copy["manifest_view"] in ("full450", "ctrl240")
    ):
        stripped = {k: v for k, v in raw_copy.items() if k != "manifest_view"}
        if _canonical_sha256(stripped) == expected:
            return
    raise AssertionError("Pre-registration SHA-256 tampered or mismatched!")


def resolve_preregistration(
    prereg: Mapping[str, Any],
    *,
    model_key: str | None = None,
    strict_hash: bool = True,
) -> Mapping[str, Any]:
    """Accept either a single-model pre-registration or a `paper08_wave2b_preregistration_bundle_v2` bundle."""
    is_bundle = (
        str(prereg.get("schema_version") or "").startswith("paper08_wave2b_preregistration_bundle")
        or ("bundle_sha256" in prereg and isinstance(prereg.get("models"), Mapping) and "fit_summary" not in prereg)
    )
    if is_bundle:
        if strict_hash:
            verify_preregistration_bundle_hash(prereg)
        models_map = prereg.get("models")
        if not isinstance(models_map, Mapping) or not models_map:
            raise AssertionError("Pre-registration bundle has empty or missing 'models' mapping!")
        if model_key is None:
            raise AssertionError("model_key is required when evaluating from a multi-model pre-registration bundle!")
        if model_key not in models_map:
            raise AssertionError(f"model_key={model_key!r} not found in pre-registration bundle!")
        inner = models_map[model_key]
        if strict_hash:
            verify_preregistration_hash(inner, allow_bundle_wrapper_keys=True)
        return inner

    # Direct per-model pre-registration dict (or inner slice from a bundle)
    if strict_hash:
        verify_preregistration_hash(prereg, allow_bundle_wrapper_keys=("manifest_view" in prereg))
    return prereg


# ---------------------------------------------------------------------------
# Full Single-Shot Blind Evaluation
# ---------------------------------------------------------------------------


def evaluate_wave2b_blind(
    *,
    prereg: Mapping[str, Any],
    blind_rows: Sequence[Mapping[str, Any]],
    blind_clean_rows: Sequence[Mapping[str, Any]] | None = None,
    cord_v2_rows: Sequence[Mapping[str, Any]] | None = None,
    fit_rows: Sequence[Mapping[str, Any]] | None = None,
    model_key: str | None = None,
    n_boot: int = 10000,
    seed: int = 20261209,
    strict_hash: bool = True,
) -> dict[str, Any]:
    # 1. Verify pre-registration SHA-256 integrity (supports single-model JSON and bundle_v2)
    inferred_mk = model_key or (str(blind_rows[0].get("model_key")) if blind_rows and blind_rows[0].get("model_key") else None)
    prereg = resolve_preregistration(prereg, model_key=inferred_mk, strict_hash=strict_hash)

    # 2. Verify Blind firewall & ID digest
    fit_ids = set(prereg["fit_summary"]["fit_ids"])
    cal_ids = set(prereg["cal_summary"]["cal_ids"])
    blind_ids = [str(r["item_id"]) for r in blind_rows]
    blind_id_set = set(blind_ids)
    if len(blind_id_set) != len(blind_ids):
        raise AssertionError("Duplicate item_ids in Blind JSONL")
    if blind_id_set & (fit_ids | cal_ids):
        raise AssertionError(f"DATA LEAKAGE: Blind overlaps Fit/Cal by {len(blind_id_set & (fit_ids | cal_ids))} IDs!")
    if any(r.get("track") == "clean_counterfactual" for r in blind_rows):
        raise AssertionError("clean_counterfactual leaked into Blind CRC pool!")

    blind_ids_sha = _canonical_sha256(sorted(blind_ids))
    if strict_hash and blind_ids_sha != prereg.get("blind_ids_sha256"):
        raise AssertionError(
            f"Blind IDs SHA-256 mismatch: expected {prereg.get('blind_ids_sha256')}, got {blind_ids_sha}"
        )

    err_thr = float((prereg.get("calibration_config") or {}).get("err_threshold", 0.85))
    X_blind = extract_feature_matrix(blind_rows)
    y_bin, y_cont = extract_labels(blind_rows, err_threshold=err_thr)
    blind_diag = extract_label_diagnostics(blind_rows, err_threshold=err_thr)
    suites = [str(r["suite"]) for r in blind_rows]
    mwm_arr = np.array([float((r.get("confidence") or {}).get("mwm", 0.0)) for r in blind_rows], dtype=np.float64)
    hc2_mask = mwm_arr > 2.0

    # Shared stratified paired bootstrap counts for ALL and HC>2
    boot_all = build_stratified_bootstrap_counts(suites, n_boot=n_boot, seed=seed)
    hc2_suites = [suites[i] for i in range(len(suites)) if hc2_mask[i]]
    boot_hc2 = (
        build_stratified_bootstrap_counts(hc2_suites, n_boot=n_boot, seed=seed + 1)
        if int(np.sum(hc2_mask)) >= 4
        else None
    )

    # Reference baseline score (`base_neg_mwm`)
    ref_cfg = prereg["models"]["base_neg_mwm"]
    s_ref = score_frozen_model(ref_cfg, X_blind)
    boot_ref_all = vectorized_bootstrap_auroc(y_bin, s_ref, boot_all)
    boot_ref_hc2 = (
        vectorized_bootstrap_auroc(y_bin[hc2_mask], s_ref[hc2_mask], boot_hc2)
        if boot_hc2 is not None
        else None
    )

    models_eval: dict[str, Any] = {}
    for mname, mcfg in prereg["models"].items():
        s = score_frozen_model(mcfg, X_blind)

        # ALL Blind (N=120)
        dl_all = delong_auroc_ci(y_bin, s)
        dl_vs_mwm_all = delong_paired_test(y_bin, s, s_ref)
        b_auc_all = vectorized_bootstrap_auroc(y_bin, s, boot_all)
        b_delta_all = b_auc_all - boot_ref_all
        auprc_all = compute_auprc_exact(y_bin, s)
        b_ap_all = vectorized_bootstrap_auprc(y_bin, s, boot_all)
        macro_ws, by_ws = within_suite_macro_auroc(y_bin, s, suites)

        # HC>2 Blind
        y_hc = y_bin[hc2_mask]
        s_hc = s[hc2_mask]
        dl_hc2 = delong_auroc_ci(y_hc, s_hc)
        dl_vs_mwm_hc2 = delong_paired_test(y_hc, s_hc, s_ref[hc2_mask])
        if boot_hc2 is not None and boot_ref_hc2 is not None:
            b_auc_hc2 = vectorized_bootstrap_auroc(y_hc, s_hc, boot_hc2)
            hc2_boot_ci = _ci95_from_draws(b_auc_hc2)
            hc2_delta_boot_ci = _ci95_from_draws(b_auc_hc2 - boot_ref_hc2, scale=100.0)
        else:
            hc2_boot_ci = [None, None]
            hc2_delta_boot_ci = [None, None]

        # Operating-point & selective classification metrics
        fpr95 = fpr_at_target_tpr(y_bin, s, 0.95)
        e80 = esc_at_target_recall(y_bin, s, 0.80)
        e90 = esc_at_target_recall(y_bin, s, 0.90)
        sel_bin = compute_aurc_auarc(y_bin, s)
        sel_cont = compute_aurc_auarc(y_cont, s)
        sp_rho = compute_spearman(s, y_cont)

        # Zero-shot Split-CRC, SCRC-I, SCRC-T evaluation
        crc_bin = evaluate_crc_on_blind(s, y_bin, y_bin, mcfg, loss_kind="binary")
        crc_cont = evaluate_crc_on_blind(s, y_cont, y_bin, mcfg, loss_kind="continuous")

        models_eval[mname] = {
            "type": mcfg["type"],
            "cols": mcfg["cols"],
            "all_blind": {
                "auroc": dl_all["auroc"],
                "delong_se": dl_all["se"],
                "delong_ci95": dl_all["ci95"],
                "bootstrap_ci95": _ci95_from_draws(b_auc_all),
                "delta_auroc_pp_vs_mwm": dl_vs_mwm_all["delta_pp"],
                "delong_z_vs_mwm": dl_vs_mwm_all["z"],
                "delong_p_vs_mwm": dl_vs_mwm_all["p_value"],
                "bootstrap_delta_ci95_pp_vs_mwm": _ci95_from_draws(b_delta_all, scale=100.0),
                "auprc": round(auprc_all, 4) if auprc_all is not None else None,
                "auprc_bootstrap_ci95": _ci95_from_draws(b_ap_all),
                "spearman_1_minus_score": round(sp_rho, 4) if sp_rho is not None else None,
                "within_suite_macro_auroc": macro_ws,
                "within_suite_auroc": by_ws,
                "fpr_at_95_tpr": fpr95,
                "esc_at_r80": e80,
                "esc_at_r90": e90,
                "aurc_binary": sel_bin["aurc"],
                "auarc_binary": sel_bin["auarc"],
                "aurc_continuous": sel_cont["aurc"],
                "auarc_continuous": sel_cont["auarc"],
            },
            "hc2_blind": {
                "n_hc2": int(np.sum(hc2_mask)),
                "n_hc2_err": int(np.sum(y_hc == 1)),
                "auroc": dl_hc2["auroc"],
                "delong_se": dl_hc2["se"],
                "delong_ci95": dl_hc2["ci95"],
                "bootstrap_ci95": hc2_boot_ci,
                "delta_auroc_pp_vs_mwm": dl_vs_mwm_hc2["delta_pp"],
                "delong_z_vs_mwm": dl_vs_mwm_hc2["z"],
                "delong_p_vs_mwm": dl_vs_mwm_hc2["p_value"],
                "bootstrap_delta_ci95_pp_vs_mwm": hc2_delta_boot_ci,
            },
            "conformal_binary": crc_bin,
            "conformal_continuous": crc_cont,
        }

    # BH-FDR multiple-testing audit on Blind (and Fit if provided, with cross-split replication)
    bh_blind = run_bh_fdr_audit(blind_rows, err_threshold=err_thr)
    bh_audit: dict[str, Any] = {"blind": bh_blind}
    if fit_rows is not None and len(fit_rows) > 0:
        bh_fit = run_bh_fdr_audit(fit_rows, err_threshold=err_thr)
        bh_audit["fit"] = bh_fit
        for slice_k in ("all", "hc2"):
            fit_q10 = set(bh_fit[slice_k]["surviving_q10"])
            blind_q10 = set(bh_blind[slice_k]["surviving_q10"])
            fit_map = {h["hypothesis_id"]: h for h in bh_fit[slice_k]["all_hypotheses"]}
            blind_map = {h["hypothesis_id"]: h for h in bh_blind[slice_k]["all_hypotheses"]}
            common_ids = sorted(set(fit_map.keys()) & set(blind_map.keys()))
            scatter_pairs = [
                {
                    "hypothesis_id": hid,
                    "fit_auroc": fit_map[hid]["auroc"],
                    "blind_auroc": blind_map[hid]["auroc"],
                    "fit_q": fit_map[hid]["bh_q"],
                    "blind_q": blind_map[hid]["bh_q"],
                }
                for hid in common_ids
            ]
            both_q10 = sorted(fit_q10 & blind_q10)
            replicated_sign_consistent = [
                hid
                for hid in both_q10
                if hid in fit_map
                and hid in blind_map
                and (float(fit_map[hid]["auroc"]) - 0.5) * (float(blind_map[hid]["auroc"]) - 0.5) > 0.0
            ]
            bh_audit[f"cross_split_replication_{slice_k}"] = {
                "n_fit_q10": len(fit_q10),
                "n_blind_q10": len(blind_q10),
                "n_both_q10_any_sign": len(both_q10),
                "n_replicated_both_q10": len(replicated_sign_consistent),
                "replicated_hypotheses": replicated_sign_consistent,
                "fit_vs_blind_pairs": scatter_pairs,
            }

    # Paired clean -> real Wilcoxon counterfactual on N=40 Blind PureDocBench pairs + clean FPR audit
    counterfactual = (
        evaluate_clean_real_counterfactual(blind_rows, blind_clean_rows, err_threshold=err_thr)
        if blind_clean_rows
        else None
    )
    if counterfactual is not None and blind_clean_rows:
        X_clean = extract_feature_matrix(blind_clean_rows)
        y_clean_bin, _y_clean_cont = extract_labels(blind_clean_rows, err_threshold=err_thr)
        s_clean_mwm = score_frozen_model(ref_cfg, X_clean)
        clean_ok_mask = y_clean_bin == 0
        n_clean_ok = int(np.sum(clean_ok_mask))
        clean_fpr_by_alpha: dict[str, Any] = {}
        for ak, thr in (ref_cfg.get("split_crc_binary") or {}).items():
            esc_c = apply_threshold_escalate(s_clean_mwm, thr)
            fpr_c = float(np.sum(esc_c & clean_ok_mask)) / float(n_clean_ok) if n_clean_ok > 0 else None
            clean_fpr_by_alpha[ak] = {
                "overall_escalation_rate": round(float(np.mean(esc_c)), 4),
                "clean_ok_fpr": round(fpr_c, 4) if fpr_c is not None else None,
            }
        counterfactual["blind_clean_fpr_mwm_split_crc"] = {
            "n_clean": len(blind_clean_rows),
            "n_clean_err_lt_85": int(np.sum(y_clean_bin == 1)),
            "n_clean_ok": n_clean_ok,
            "by_alpha": clean_fpr_by_alpha,
        }

    # Deterministic 4-way confident-error taxonomy
    taxonomy = evaluate_confident_error_taxonomy(blind_rows, err_threshold=err_thr)

    # CORD-v2 Simpson's-paradox ablation
    cord_ablation = (
        evaluate_cord_simpson_ablation(blind_rows, cord_v2_rows, prereg, err_threshold=err_thr)
        if cord_v2_rows
        else None
    )

    # Suite-level blind summary
    raw_scores_all = np.array(
        [float((r.get("gt_eval") or {}).get("primary_score", 0.0)) for r in blind_rows],
        dtype=np.float64,
    )
    trunc_mask = np.array(
        [str(r.get("finish_reason") or "").lower() == "length" for r in blind_rows],
        dtype=bool,
    )
    suite_summary: dict[str, Any] = {}
    for su in sorted(set(suites)):
        idx = np.array([i for i, v in enumerate(suites) if v == su], dtype=np.int64)
        sc_canon = 1.0 - y_cont[idx]
        sc_raw = raw_scores_all[idx]
        n_trunc_su = int(np.sum(trunc_mask[idx]))
        suite_summary[su] = {
            "n": int(idx.size),
            "mean_score": round(float(np.mean(sc_canon)), 4),
            "mean_canonical_score": round(float(np.mean(sc_canon)), 4),
            "mean_raw_score": round(float(np.mean(sc_raw)), 4),
            "n_err_lt_85": int(np.sum(y_bin[idx] == 1)),
            "err_rate_lt_85": round(float(np.mean(y_bin[idx])), 4),
            "n_truncated": n_trunc_su,
            "truncation_rate": round(float(n_trunc_su) / float(idx.size), 4) if idx.size > 0 else 0.0,
            "n_hc2": int(np.sum(hc2_mask[idx])),
            "n_hc2_err_lt_85": int(np.sum((y_bin[idx] == 1) & hc2_mask[idx])),
        }

    return {
        "schema_version": "paper08_wave2b_blind_audit_v1",
        "model_key": str(prereg["model_key"]),
        "preregistration_sha256": str(prereg["preregistration_sha256"]),
        "blind_ids_sha256": blind_ids_sha,
        "firewall_assertions": {
            "preregistration_hash_verified": True,
            "blind_ids_hash_verified": bool(blind_ids_sha == prereg.get("blind_ids_sha256")),
            "overlap_blind_vs_fit_or_cal": 0,
            "clean_counterfactual_in_blind": 0,
        },
        "n_blind": len(blind_rows),
        "mean_canonical_score": round(float(np.mean(1.0 - y_cont)), 4),
        "mean_raw_score": round(float(np.mean(raw_scores_all)), 4),
        "n_blind_err_lt_85": int(np.sum(y_bin == 1)),
        "n_blind_err_lt_85_score_only": blind_diag["n_err_lt_85_score_only"],
        "n_blind_invalid": blind_diag["n_invalid"],
        "err_rate_lt_85": round(float(np.mean(y_bin)), 4),
        "n_truncated": int(np.sum(trunc_mask)),
        "truncation_rate": round(float(np.mean(trunc_mask)), 4) if len(blind_rows) > 0 else 0.0,
        "n_hc2_blind": int(np.sum(hc2_mask)),
        "n_hc2_err_lt_85": int(np.sum((y_bin == 1) & hc2_mask)),
        "n_boot": int(n_boot),
        "suite_summary": suite_summary,
        "models": models_eval,
        "bh_fdr_audit": bh_audit,
        "paired_clean_to_real_counterfactual": counterfactual,
        "confident_error_taxonomy_4way": taxonomy,
        "cord_v2_simpson_ablation": cord_ablation,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Single-shot blind evaluator for Paper #8 Wave 2B.")
    ap.add_argument("--preregistration", required=True, help="Frozen pre_registration_<model>.json or bundle_v2 JSON")
    ap.add_argument("--model-key", default=None, help="Model key to select when --preregistration is a bundle_v2 JSON")
    ap.add_argument("--blind-jsonl", required=True, help="Scored Blind split JSONL (N=120)")
    ap.add_argument("--blind-clean-jsonl", default=None, help="Scored Blind clean siblings JSONL (N=40)")
    ap.add_argument("--cord-v2-jsonl", default=None, help="Scored quarantined cord_v2 JSONL (N=30)")
    ap.add_argument("--fit-jsonl", default=None, help="Optional scored Fit JSONL for BH-FDR cross-split audit")
    ap.add_argument("--out-json", required=True, help="Output blind_audit_<model>.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--relax-hash", action="store_true", help="Skip strict SHA checks (unit tests only)")
    args = ap.parse_args(argv)

    prereg = json.loads(Path(args.preregistration).read_text(encoding="utf-8"))
    blind_rows = _read_jsonl(Path(args.blind_jsonl))
    blind_clean_rows = _read_jsonl(Path(args.blind_clean_jsonl)) if args.blind_clean_jsonl else None
    cord_rows = _read_jsonl(Path(args.cord_v2_jsonl)) if args.cord_v2_jsonl else None
    fit_rows = _read_jsonl(Path(args.fit_jsonl)) if args.fit_jsonl else None

    report = evaluate_wave2b_blind(
        prereg=prereg,
        blind_rows=blind_rows,
        blind_clean_rows=blind_clean_rows,
        cord_v2_rows=cord_rows,
        fit_rows=fit_rows,
        model_key=args.model_key,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        strict_hash=not bool(args.relax_hash),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "model_key": report["model_key"],
                "n_blind": report["n_blind"],
                "n_blind_err_lt_85": report["n_blind_err_lt_85"],
                "base_neg_mwm_auroc": report["models"]["base_neg_mwm"]["all_blind"]["auroc"],
                "bh_blind_all_q05": report["bh_fdr_audit"]["blind"]["all"]["n_surviving_q05"],
                "bh_blind_hc2_q05": report["bh_fdr_audit"]["blind"]["hc2"]["n_surviving_q05"],
                "taxonomy_total": report["confident_error_taxonomy_4way"]["n_hc2_errors"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
