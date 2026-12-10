#!/usr/bin/env python3
"""Statistical Analyzer & Outcome A/B Causal Fork Evaluator for Paper #8 Wave 1B Canary.

Computes from scored per-page JSONLs (`artifact/receipts/wave1b_pages_<model>.jsonl`):
  (a) Paired `clean -> real` Wilcoxon signed-rank continuous shifts (N=30 matched PureDocBench pairs):
      Delta score, Delta top4_vis_sink, Delta alpha_vis (raw & nosink), Delta Lookback,
      Delta OPERA, Delta VAR, Delta mwm.
  (b) Hard-slice (30 real + 30 olmocr = 60 pages) error discrimination:
      AUROC, AUPRC, continuous (1 - score) Spearman rho, and HC>2 (mwm > 2.0) AUROC
      for every detector (OPERA, Lookback, VAR, alpha_vis, h_vis, vis_max, token_pos, mwm, min_token_prob),
      using pre-registered directional polarities and paired bootstrap 95% CIs (2,000 resamples).
  (c) Explicit Outcome A vs. Outcome B causal fork verdict + per-model error counts for Wave 2B.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np


# Pre-registered directional polarities: higher returned value = higher predicted error risk
# Tuple: (polarity_label, optional_required_attn_key, extractor_fn)
DETECTORS: dict[str, tuple[str, str | None, Callable[[dict[str, Any]], float]]] = {
    "mwm": ("-min_window_margin", None, lambda r: -float(r["confidence"]["mwm"])),
    "min_token_prob": ("-min_token_prob", None, lambda r: -float(r["confidence"]["min_token_prob"])),
    "min_window_logprob": ("-min_window_logprob", None, lambda r: -float(r["confidence"]["min_window_logprob"])),
    "token_pos": ("+gen_tokens", None, lambda r: float(r["token_pos"])),
    "OPERA_col_sum": ("+opera_col_sum_max", "opera_col_sum_max", lambda r: float(r["attn_metrics"].get("opera_col_sum_max", 0.0))),
    "OPERA_last_layer": ("+opera_col_sum_last_max", "opera_col_sum_last_max", lambda r: float(r["attn_metrics"].get("opera_col_sum_last_max", 0.0))),
    "OPERA_log_prod": ("+opera_log_prod_last_max", "opera_log_prod_last_max", lambda r: float(r["attn_metrics"].get("opera_log_prod_last_max", 0.0))),
    "OPERA_renorm_col_sum": ("+opera_renorm_col_sum_last_max", "opera_renorm_col_sum_last_max", lambda r: float(r["attn_metrics"].get("opera_renorm_col_sum_last_max", 0.0))),
    "OPERA_renorm_log_prod": ("+opera_renorm_log_prod_last_max", "opera_renorm_log_prod_last_max", lambda r: float(r["attn_metrics"].get("opera_renorm_log_prod_last_max", 0.0))),
    "OPERA_global": ("+opera_global_col_sum_max", "opera_global_col_sum_max", lambda r: float(r["attn_metrics"].get("opera_global_col_sum_max", 0.0))),
    "Lookback_mean": ("-lookback_mean", "lookback_mean", lambda r: -float(r["attn_metrics"].get("lookback_mean", 0.0))),
    "Lookback_minw16": ("-lookback_minw16", "lookback_minw16", lambda r: -float(r["attn_metrics"].get("lookback_minw16", 0.0))),
    "Lookback_chuang_vis": ("-lookback_chuang_vis_mean", "lookback_chuang_vis_mean", lambda r: -float(r["attn_metrics"].get("lookback_chuang_vis_mean", 0.0))),
    "Lookback_chuang_vis_p10": ("-lookback_chuang_vis_p10", "lookback_chuang_vis_p10", lambda r: -float(r["attn_metrics"].get("lookback_chuang_vis_p10", 0.0))),
    "Lookback_chuang_ctx": ("-lookback_chuang_ctx_mean", "lookback_chuang_ctx_mean", lambda r: -float(r["attn_metrics"].get("lookback_chuang_ctx_mean", 0.0))),
    "Lookback_chuang_ctx_p10": ("-lookback_chuang_ctx_p10", "lookback_chuang_ctx_p10", lambda r: -float(r["attn_metrics"].get("lookback_chuang_ctx_p10", 0.0))),
    "VAR_mean": ("-var_vis_to_sink_mean", "var_vis_to_sink_mean", lambda r: -float(r["attn_metrics"].get("var_vis_to_sink_mean", 0.0))),
    "VAR_minw16": ("-var_vis_to_sink_minw16", "var_vis_to_sink_minw16", lambda r: -float(r["attn_metrics"].get("var_vis_to_sink_minw16", 0.0))),
    "alpha_vis_raw": ("-alpha_vis_raw_mean", "alpha_vis_raw_mean", lambda r: -float(r["attn_metrics"].get("alpha_vis_raw_mean", 0.0))),
    "alpha_vis_nosink": ("-alpha_vis_nosink_mean", "alpha_vis_nosink_mean", lambda r: -float(r["attn_metrics"].get("alpha_vis_nosink_mean", 0.0))),
    "alpha_vis_minw16": ("-alpha_vis_no_run4_minw16", "alpha_vis_no_run4_minw16", lambda r: -float(r["attn_metrics"].get("alpha_vis_no_run4_minw16", 0.0))),
    "h_vis": ("+h_vis_nosink_mean", "h_vis_nosink_mean", lambda r: float(r["attn_metrics"].get("h_vis_nosink_mean", 0.0))),
    "vis_max": ("-vis_max_nosink_mean", "vis_max_nosink_mean", lambda r: -float(r["attn_metrics"].get("vis_max_nosink_mean", 0.0))),
    "top4_vis_sink": ("+top4_vis_sink", "top4_vis_sink", lambda r: float(r["attn_metrics"].get("top4_vis_sink", 0.0))),
    "a_pre": ("+a_pre_mean", "a_pre_mean", lambda r: float(r["attn_metrics"].get("a_pre_mean", 0.0))),
}


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie ranking (pure NumPy, matches scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    n = sx.size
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


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == y.size:
        return None
    # Tie-aware average precision using unique descending thresholds
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    ap = 0.0
    tp = 0
    i = 0
    n = ss.size
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        pos_here = int(np.sum(ys[i:j]))
        tp += pos_here
        if pos_here > 0:
            prec = float(tp) / float(j)
            ap += prec * (float(pos_here) / float(n_pos))
        i = j
    return float(ap)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return None
    return float(np.sum(rx * ry) / denom)


def wilcoxon_signed_rank(diffs: np.ndarray) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with normal-approx p-value (or scipy if available)."""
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
        pval = math.erfc(z / math.sqrt(2.0))
        return {
            "n": n_total,
            "n_nonzero": n_nz,
            "mean_delta": round(mean_d, 6),
            "median_delta": round(med_d, 6),
            "stat": round(w, 4),
            "p_value": float(pval),
        }


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float | None],
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261209,
) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    n = a.size
    if n < 4:
        return None, None
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = fn(a[idx], b[idx])
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < 50:
        return None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def paired_delta_ci(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261209,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = y.size
    a0 = compute_auroc(y, s_a)
    b0 = compute_auroc(y, s_b)
    if a0 is None or b0 is None:
        return {"delta": None, "ci95": [None, None]}
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        va = compute_auroc(y[idx], s_a[idx])
        vb = compute_auroc(y[idx], s_b[idx])
        if va is not None and vb is not None:
            diffs.append(va - vb)
    if len(diffs) < 50:
        return {"delta": round(a0 - b0, 4), "ci95": [None, None]}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": round(a0 - b0, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def analyze_model(rows: list[dict[str, Any]], *, err_threshold: float = 0.85, n_boot: int = 2000) -> dict[str, Any]:
    clean_by_pair = {r["pair_id"]: r for r in rows if r["suite"] == "puredocbench_en" and r["track"] == "clean"}
    real_by_pair = {r["pair_id"]: r for r in rows if r["suite"] == "puredocbench_en" and r["track"] == "real"}
    common_pairs = sorted(set(clean_by_pair.keys()) & set(real_by_pair.keys()))

    # (a) Paired clean -> real Wilcoxon shifts (real - clean)
    pair_specs: dict[str, Callable[[dict[str, Any]], float]] = {
        "score": lambda r: float(r["gt_eval"]["primary_score"]),
        "top4_vis_sink": lambda r: float(r["attn_metrics"]["top4_vis_sink"]),
        "alpha_vis_raw": lambda r: float(r["attn_metrics"]["alpha_vis_raw_mean"]),
        "alpha_vis_nosink": lambda r: float(r["attn_metrics"]["alpha_vis_nosink_mean"]),
        "Lookback": lambda r: float(r["attn_metrics"]["lookback_mean"]),
        "OPERA": lambda r: float(r["attn_metrics"]["opera_col_sum_max"]),
        "VAR": lambda r: float(r["attn_metrics"]["var_vis_to_sink_mean"]),
        "h_vis": lambda r: float(r["attn_metrics"]["h_vis_nosink_mean"]),
        "vis_max": lambda r: float(r["attn_metrics"]["vis_max_nosink_mean"]),
        "a_pre": lambda r: float(r["attn_metrics"]["a_pre_mean"]),
        "mwm": lambda r: float(r["confidence"]["mwm"]),
    }
    paired_shifts: dict[str, Any] = {}
    for pname, fn in pair_specs.items():
        c_vals = np.array([fn(clean_by_pair[pid]) for pid in common_pairs], dtype=np.float64)
        r_vals = np.array([fn(real_by_pair[pid]) for pid in common_pairs], dtype=np.float64)
        wres = wilcoxon_signed_rank(r_vals - c_vals)
        wres["clean_mean"] = round(float(np.mean(c_vals)), 6)
        wres["real_mean"] = round(float(np.mean(r_vals)), 6)
        paired_shifts[pname] = wres

    # (b) Hard-slice (30 real + 30 olmocr = 60 pages) discrimination
    # Canonical error definition (harmonized with Wave 2B): invalid outputs count as errors & loss=1.0
    hard = [r for r in rows if r["track"] in ("real", "hard_pdf")]
    hard_scores = np.array([float(r["gt_eval"]["primary_score"]) for r in hard], dtype=np.float64)
    hard_valid = np.array([bool(r["gt_eval"].get("valid", True)) for r in hard], dtype=np.bool_)
    y_err85_score_only = (hard_scores < err_threshold).astype(np.int64)
    y_err85 = ((hard_scores < err_threshold) | (~hard_valid)).astype(np.int64)
    y_err80 = ((hard_scores < 0.80) | (~hard_valid)).astype(np.int64)
    y_loss = np.where(hard_valid, np.clip(1.0 - hard_scores, 0.0, 1.0), 1.0)
    mwm_vals = np.array([float(r["confidence"]["mwm"]) for r in hard], dtype=np.float64)
    hc_mask = mwm_vals > 2.0
    y_hc = y_err85[hc_mask]

    tpos_scores = np.array([DETECTORS["token_pos"][2](r) for r in hard], dtype=np.float64)

    det_results: dict[str, Any] = {}
    for dname, (polarity, req_attn_key, fn) in DETECTORS.items():
        if req_attn_key is not None and not all(req_attn_key in (r.get("attn_metrics") or {}) for r in hard):
            det_results[dname] = {
                "polarity": polarity,
                "available": False,
                "auroc": None,
                "auroc_ci95": [None, None],
                "auprc": None,
                "auprc_ci95": [None, None],
                "spearman_1_minus_score": None,
                "spearman_ci95": [None, None],
                "hc2_auroc": None,
                "hc2_auroc_ci95": [None, None],
                "delta_auroc_vs_token_pos": {"delta": None, "ci95": [None, None]},
            }
            continue
        s = np.array([fn(r) for r in hard], dtype=np.float64)
        auroc = compute_auroc(y_err85, s)
        auroc_ci = bootstrap_ci(compute_auroc, y_err85, s, n_boot=n_boot)
        auprc = compute_auprc(y_err85, s)
        auprc_ci = bootstrap_ci(compute_auprc, y_err85, s, n_boot=n_boot)
        rho = compute_spearman(s, y_loss)
        rho_ci = bootstrap_ci(compute_spearman, s, y_loss, n_boot=n_boot)

        s_hc = s[hc_mask]
        hc_auroc = compute_auroc(y_hc, s_hc)
        hc_ci = bootstrap_ci(compute_auroc, y_hc, s_hc, n_boot=n_boot)

        vs_tpos = paired_delta_ci(y_err85, s, tpos_scores, n_boot=n_boot)

        det_results[dname] = {
            "polarity": polarity,
            "available": True,
            "auroc": round(auroc, 4) if auroc is not None else None,
            "auroc_ci95": list(auroc_ci),
            "auprc": round(auprc, 4) if auprc is not None else None,
            "auprc_ci95": list(auprc_ci),
            "spearman_1_minus_score": round(rho, 4) if rho is not None else None,
            "spearman_ci95": list(rho_ci),
            "hc2_auroc": round(hc_auroc, 4) if hc_auroc is not None else None,
            "hc2_auroc_ci95": list(hc_ci),
            "delta_auroc_vs_token_pos": vs_tpos,
        }

    # Global architectural summary across all 90 pages
    all_top4 = [float(r["attn_metrics"]["top4_vis_sink"]) for r in rows]
    all_top4_max = [float(r["attn_metrics"]["top4_vis_sink_max_head"]) for r in rows]
    all_avis = [float(r["attn_metrics"]["alpha_vis_raw_mean"]) for r in rows]
    all_avis_ns = [float(r["attn_metrics"]["alpha_vis_nosink_mean"]) for r in rows]
    all_apre = [float(r["attn_metrics"]["a_pre_mean"]) for r in rows]
    all_gate = [r["attn_metrics"]["gate_mean"] for r in rows if r["attn_metrics"].get("gate_mean") is not None]
    all_scores = [float(r["gt_eval"]["primary_score"]) for r in rows]
    real_scores = [float(r["gt_eval"]["primary_score"]) for r in rows if r["track"] == "real"]
    clean_scores = [float(r["gt_eval"]["primary_score"]) for r in rows if r["track"] == "clean"]
    olm_scores = [float(r["gt_eval"]["primary_score"]) for r in rows if r["suite"] == "olmocr_bench"]

    return {
        "model_key": rows[0]["model_key"],
        "group": rows[0]["group"],
        "family": rows[0]["family"],
        "n_pages_total": len(rows),
        "n_pairs_clean_real": len(common_pairs),
        "n_hard_slice": len(hard),
        "n_err_lt_85_hard60": int(np.sum(y_err85)),
        "n_err_lt_85_score_only_hard60": int(np.sum(y_err85_score_only)),
        "n_invalid_hard60": int(np.sum(~hard_valid)),
        "err_rate_lt_85_hard60": round(float(np.mean(y_err85)), 4),
        "n_err_lt_80_hard60": int(np.sum(y_err80)),
        "n_hc2_hard60": int(np.sum(hc_mask)),
        "n_hc2_err_lt_85_hard60": int(np.sum(y_hc)),
        "n_err_lt_85_all90": sum(
            1
            for r in rows
            if (r["gt_eval"]["primary_score"] < err_threshold or not bool(r["gt_eval"].get("valid", True)))
        ),
        "n_err_lt_85_score_only_all90": sum(1 for r in rows if r["gt_eval"]["primary_score"] < err_threshold),
        "mean_score_all90": round(float(np.mean(all_scores)), 4) if all_scores else None,
        "mean_score_clean30": round(float(np.mean(clean_scores)), 4) if clean_scores else None,
        "mean_score_real30": round(float(np.mean(real_scores)), 4) if real_scores else None,
        "mean_score_olmocr30": round(float(np.mean(olm_scores)), 4) if olm_scores else None,
        "mean_top4_vis_sink_all90": round(float(np.mean(all_top4)), 6),
        "mean_top4_vis_sink_max_head_all90": round(float(np.mean(all_top4_max)), 6),
        "mean_alpha_vis_raw_all90": round(float(np.mean(all_avis)), 6),
        "mean_alpha_vis_nosink_all90": round(float(np.mean(all_avis_ns)), 6),
        "mean_a_pre_all90": round(float(np.mean(all_apre)), 6),
        "mean_gate_all90": round(float(np.mean(all_gate)), 6) if all_gate else None,
        "mean_wall_s_per_page": round(float(np.mean([float(r["wall_s"]) for r in rows])), 3),
        "any_p_vis_overflow": any(bool(r["p_vis_overflow"]) for r in rows),
        "paired_clean_to_real": paired_shifts,
        "hard60_detectors": det_results,
    }


def diagnose_causal_fork(per_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    attn_keys = (
        "OPERA_col_sum",
        "OPERA_last_layer",
        "OPERA_log_prod",
        "OPERA_renorm_col_sum",
        "OPERA_renorm_log_prod",
        "Lookback_mean",
        "Lookback_minw16",
        "Lookback_chuang_vis",
        "Lookback_chuang_ctx",
        "VAR_mean",
        "VAR_minw16",
        "alpha_vis_raw",
        "alpha_vis_nosink",
        "alpha_vis_minw16",
        "h_vis",
        "vis_max",
    )
    ungated = [m for m in per_model.values() if m["group"] == "ungated"]
    gated = [m for m in per_model.values() if m["group"] == "gated"]

    def _best_attn_auroc(m: dict[str, Any]) -> tuple[str, float]:
        best_k, best_v = "none", 0.0
        for k in attn_keys:
            v = m["hard60_detectors"][k]["auroc"]
            if v is not None and v > best_v:
                best_k, best_v = k, float(v)
        return best_k, best_v

    def _best_hc2_attn_auroc(m: dict[str, Any]) -> tuple[str, float]:
        best_k, best_v = "none", 0.0
        for k in attn_keys:
            v = m["hard60_detectors"][k]["hc2_auroc"]
            if v is not None and v > best_v:
                best_k, best_v = k, float(v)
        return best_k, best_v

    u_sinks = [m["mean_top4_vis_sink_all90"] for m in ungated]
    g_sinks = [m["mean_top4_vis_sink_all90"] for m in gated]
    u_best = {m["model_key"]: _best_attn_auroc(m) for m in ungated}
    g_best = {m["model_key"]: _best_attn_auroc(m) for m in gated}
    u_hc2_best = {m["model_key"]: _best_hc2_attn_auroc(m) for m in ungated}
    g_hc2_best = {m["model_key"]: _best_hc2_attn_auroc(m) for m in gated}
    u_mwm = {m["model_key"]: m["hard60_detectors"]["mwm"]["auroc"] for m in ungated}
    g_mwm = {m["model_key"]: m["hard60_detectors"]["mwm"]["auroc"] for m in gated}
    u_tpos = {m["model_key"]: m["hard60_detectors"]["token_pos"]["auroc"] for m in ungated}
    g_tpos = {m["model_key"]: m["hard60_detectors"]["token_pos"]["auroc"] for m in gated}

    # Check whether ungated attention beats both 0.70 AND token_pos by >= +0.05 on >= half of ungated models,
    # while gated attention collapses below 0.65 (Outcome A) vs both ungated & gated failing (Outcome B)
    u_strong_attn = [
        mk for mk, (dk, av) in u_best.items()
        if av >= 0.70 and (u_tpos[mk] is None or av - float(u_tpos[mk]) >= 0.05)
    ]
    g_strong_attn = [
        mk for mk, (dk, av) in g_best.items()
        if av >= 0.70 and (g_tpos[mk] is None or av - float(g_tpos[mk]) >= 0.05)
    ]
    u_strong_hc2 = [mk for mk, (dk, av) in u_hc2_best.items() if av >= 0.70]
    g_strong_hc2 = [mk for mk, (dk, av) in g_hc2_best.items() if av >= 0.70]

    sink_ratio = round(float(np.mean(u_sinks)) / max(float(np.mean(g_sinks)), 1e-9), 2) if (u_sinks and g_sinks) else None

    if len(u_strong_attn) >= 2 and len(g_strong_attn) == 0:
        verdict = "OUTCOME_A_GATING_BLINDNESS"
        rationale = (
            "Attention-based detectors discriminate errors on ungated VLMs (>=0.70 AUROC and >=+5pp over token_pos) "
            "while collapsing on gated VLMs."
        )
    elif len(u_strong_attn) <= 1 and len(g_strong_attn) == 0:
        verdict = "OUTCOME_B_UNIVERSAL_FALSIFICATION"
        rationale = (
            "Attention-based hallucination detectors fail to provide reliable discrimination beyond trivial "
            "generation length (token_pos) across BOTH ungated and gated Document OCR VLMs, especially on HC>2 errors, "
            "even where ungated models exhibit stronger visual attention sinks."
        )
    else:
        verdict = "MIXED_PARTIAL_SIGNAL"
        rationale = (
            "Mixed signal across models; inspect per-model AUROC vs token_pos and HC>2 breakdown before Wave 2B."
        )

    return {
        "verdict": verdict,
        "rationale": rationale,
        "mean_top4_vis_sink_ungated": round(float(np.mean(u_sinks)), 6) if u_sinks else None,
        "mean_top4_vis_sink_gated": round(float(np.mean(g_sinks)), 6) if g_sinks else None,
        "ungated_to_gated_sink_ratio": sink_ratio,
        "ungated_best_attn_hard60": u_best,
        "gated_best_attn_hard60": g_best,
        "ungated_best_attn_hc2": u_hc2_best,
        "gated_best_attn_hc2": g_hc2_best,
        "ungated_mwm_auroc": u_mwm,
        "gated_mwm_auroc": g_mwm,
        "ungated_token_pos_auroc": u_tpos,
        "gated_token_pos_auroc": g_tpos,
        "ungated_models_beating_070_and_tpos": u_strong_attn,
        "gated_models_beating_070_and_tpos": g_strong_attn,
        "ungated_models_hc2_ge_070": u_strong_hc2,
        "gated_models_hc2_ge_070": g_strong_hc2,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze scored Wave 1B Canary JSONLs.")
    ap.add_argument("--receipts-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    rdir = Path(args.receipts_dir)
    per_model: dict[str, dict[str, Any]] = {}
    for mk in args.models:
        p = rdir / f"wave1b_pages_{mk}.jsonl"
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        per_model[mk] = analyze_model(rows, n_boot=int(args.n_boot))

    fork = diagnose_causal_fork(per_model)
    summary = {
        "experiment": "paper08_wave1b_canary",
        "n_models": len(per_model),
        "n_images_per_model": 90,
        "n_boot": int(args.n_boot),
        "causal_fork": fork,
        "models": per_model,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"causal_fork": fork}, indent=2))


if __name__ == "__main__":
    main()
