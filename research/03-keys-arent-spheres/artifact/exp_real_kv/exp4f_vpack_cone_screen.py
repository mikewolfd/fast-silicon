#!/usr/bin/env python3
"""`fs-24qn` Track B Stage-0 Zero-Metal Embedding Cone Screen (`.vpack v3`).

Tests whether real dense retrieval embeddings (`FastPplx` 1024d and `EmbeddingGemma-2` 512d MRL)
across 4 real corpora (`NanoSciFact`, `NanoNFCorpus`, `LegalBench-RAG` [no maud], `LongEmbed 2wikimqa`)
exhibit post-centering cone/PC1 concentration (`cone_e0_frac + pc1_frac >= 10%`) AND whether
cone/PC1 deflation cuts the Stage-1 rerank `top_r` needed for `1.0000 qR@10` by >= 2x vs
production `.vpack v3` `gw1b_fwht` (`fwht128x2` mean-centered 1-bit).

Upfront KILL gate (per `fs-24qn`):
  - KILL at Stage-0 (zero Metal written!) if `cone_e0_frac + pc1_frac < 10%` OR if deflation fails
    to reduce `top_r` needed for `1.0000 qR@10` by >= 2x across real corpora.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "packages/fast-shared/src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "packages/fast-pplx/src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "packages/fast-embeddinggemma-2/src"))

from fast_shared import vpack_compressed as vpc


def l2_norm(x: np.ndarray) -> np.ndarray:
    f = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.maximum(n, 1e-12)


def measure_embedding_geometry(docs: np.ndarray, queries: np.ndarray) -> dict[str, Any]:
    """Measure exact geometric concentration invariants on L2-normalized dense embeddings."""
    x = l2_norm(docs).astype(np.float64)
    q = l2_norm(queries).astype(np.float64)
    n, d = x.shape

    mu = x.mean(axis=0)
    mu_norm2 = float(np.dot(mu, mu))
    ex2 = float(np.mean(np.sum(x * x, axis=1)))  # ~1.0 for L2-normalized embeddings
    post_centroid_frac = mu_norm2 / max(ex2, 1e-12)

    xc = x - mu[None, :]
    xc_norms2 = np.sum(xc * xc, axis=1)
    exc2 = float(np.mean(xc_norms2))
    xc_norms = np.sqrt(np.maximum(xc_norms2, 1e-12))
    centered_radial_cv = float(np.std(xc_norms) / max(float(np.mean(xc_norms)), 1e-12))

    # Cone axis e0 = mu / ||mu||
    if mu_norm2 > 1e-12:
        e0 = mu / math.sqrt(mu_norm2)
        cone_e0_frac = float(np.mean((xc @ e0) ** 2)) / max(exc2, 1e-12)
    else:
        e0 = np.zeros(d, dtype=np.float64)
        e0[0] = 1.0
        cone_e0_frac = 0.0

    # Top singular values of centered residuals (exact via covariance [D, D])
    cov = (xc.T @ xc) / max(n, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    tr = float(np.sum(evals))
    pc1_frac = float(evals[0]) / max(tr, 1e-12)
    top4_frac = float(np.sum(evals[:4])) / max(tr, 1e-12)
    top8_frac = float(np.sum(evals[:8])) / max(tr, 1e-12)
    v1 = evecs[:, 0]
    cos_e0_pc1 = float(abs(np.dot(e0, v1)))

    # Query alignment with centroid & PC1
    qc = q - mu[None, :]
    q_mu_cos_mean = float(np.mean(q @ e0))
    q_pc1_frac = float(np.mean((qc @ v1) ** 2)) / max(float(np.mean(np.sum(qc * qc, axis=1))), 1e-12)

    return {
        "n_docs": int(n),
        "n_queries": int(q.shape[0]),
        "dim": int(d),
        "isotropic_1_over_d": round(1.0 / d, 6),
        "post_centroid_frac": round(post_centroid_frac, 6),
        "cone_e0_frac": round(cone_e0_frac, 6),
        "pc1_frac": round(pc1_frac, 6),
        "cone_plus_pc1_max_bound": round(cone_e0_frac + pc1_frac, 6),
        "top4_pc_frac": round(top4_frac, 6),
        "top8_pc_frac": round(top8_frac, 6),
        "cos_e0_pc1": round(cos_e0_pc1, 4),
        "centered_radial_cv": round(centered_radial_cv, 4),
        "q_mu_cos_mean": round(q_mu_cos_mean, 4),
        "q_pc1_frac": round(q_pc1_frac, 6),
        "_mu": mu.astype(np.float32),
        "_e0": e0.astype(np.float32),
        "_v1": v1.astype(np.float32),
    }


def _score_gw1b_1bQ(docs: np.ndarray, queries: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Exact production `.vpack v3` `gw1b_fwht` scorer (mean-centered + fwht128x2 + 1-bit doc + 1-bit query)."""
    d = docs.shape[1]
    xc = (docs - mu[None, :]).astype(np.float32)
    qc = (queries - mu[None, :]).astype(np.float32)
    d_rn = np.linalg.norm(xc, axis=1).astype(np.float16)
    q_rn = np.linalg.norm(qc, axis=1).astype(np.float32)
    # Exact dot: <q, d> = <q, mu> + <q_c, d_c> + ... wait: for unit vectors
    # <q, d> = <q, mu> + <q, d_c> = <q, mu> + <q_c + mu, d_c>.
    # Match exact vpack_compressed.py formula:
    # Let's use <q, mu> + <q, d_c> directly for fair exact decomposition!
    # Production vpack uses: ||q - d||^2 = ||q_c - d_c||^2 => <q, d> = 1 - 0.5*||q_c||^2 - 0.5*||d_c||^2 + <q_c, d_c>
    q_const = (1.0 - 0.5 * (q_rn ** 2)).astype(np.float32)
    d_rot = vpc.fwht128x2(xc)
    q_rot = vpc.fwht128x2(qc)
    d_bits = vpc.pack_sign_bits_u32(d_rot)
    q_bits = vpc.pack_sign_bits_u32(q_rot)
    return vpc.gw1b_score_dense_cpu(q_bits, q_rn, q_const, d_bits, d_rn, d)


def _score_gw1b_4bQ(docs: np.ndarray, queries: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Same production `gw1b_fwht` 1-bit doc bits, upgraded to 4-bit asymmetric query planes (like KV codecs)."""
    d = docs.shape[1]
    xc = (docs - mu[None, :]).astype(np.float32)
    qc = (queries - mu[None, :]).astype(np.float32)
    d_rn = np.linalg.norm(xc, axis=1).astype(np.float32)
    d_rot = vpc.fwht128x2(xc)
    q_rot = vpc.fwht128x2(qc)
    d_sign = np.where(d_rot >= 0.0, 1.0, -1.0).astype(np.float32)
    # Unbiased 1-bit sign estimator: sqrt(pi / 2) / D * ||d_c|| * <q_rot, sign(d_rot)>
    # With 4-bit quantized query in rotated space:
    q_max = np.maximum(np.max(np.abs(q_rot), axis=1, keepdims=True), 1e-12)
    q_int = np.clip(np.rint(q_rot / q_max * 7.0), -7.0, 7.0)
    q_hat = q_int * (q_max / 7.0)
    est_ip = (math.sqrt(math.pi / 2.0) / float(d)) * (q_hat @ d_sign.T) * d_rn[None, :]
    q_const = (1.0 - 0.5 * np.sum(qc * qc, axis=1))[:, None]
    d_half = (0.5 * d_rn * d_rn)[None, :]
    return (q_const + est_ip - d_half).astype(np.float32)


def _score_axis_deflated_1b(
    docs: np.ndarray,
    queries: np.ndarray,
    mu: np.ndarray,
    axis: np.ndarray,
    *,
    asym_4b_query: bool,
) -> np.ndarray:
    """Mean-centered + causal rank-1 axis-deflated 1-bit doc sketch (`axis` = `e0` or `v1`)."""
    d = docs.shape[1]
    xc = (docs - mu[None, :]).astype(np.float32)
    qc = (queries - mu[None, :]).astype(np.float32)

    a_d = xc @ axis  # [N] scalar retained in FP8/FP16
    a_q = qc @ axis  # [Q]
    x_perp = xc - a_d[:, None] * axis[None, :]
    q_perp = qc - a_q[:, None] * axis[None, :]

    d_rn = np.linalg.norm(xc, axis=1).astype(np.float32)
    xp_rn = np.linalg.norm(x_perp, axis=1).astype(np.float32)
    qp_rn = np.linalg.norm(q_perp, axis=1).astype(np.float32)

    d_rot = vpc.fwht128x2(x_perp)
    q_rot = vpc.fwht128x2(q_perp)

    if asym_4b_query:
        d_sign = np.where(d_rot >= 0.0, 1.0, -1.0).astype(np.float32)
        q_max = np.maximum(np.max(np.abs(q_rot), axis=1, keepdims=True), 1e-12)
        q_hat = np.clip(np.rint(q_rot / q_max * 7.0), -7.0, 7.0) * (q_max / 7.0)
        est_perp = (math.sqrt(math.pi / 2.0) / float(d)) * (q_hat @ d_sign.T) * xp_rn[None, :]
    else:
        d_bits = vpc.pack_sign_bits_u32(d_rot)
        q_bits = vpc.pack_sign_bits_u32(q_rot)
        # <q_perp, x_perp> = ||q_perp|| * ||x_perp|| * cos(pi * ham / D)
        zeros_c = np.zeros((queries.shape[0],), dtype=np.float32)
        # Note gw1b_fwht_score_dense_cpu subtracts 0.5*d_rn^2, so add it back cleanly:
        raw_s = vpc.gw1b_score_dense_cpu(
            q_bits, qp_rn, zeros_c, d_bits, xp_rn.astype(np.float16), d
        )
        est_perp = raw_s + 0.5 * (xp_rn.astype(np.float16).astype(np.float32) ** 2)[None, :]

    q_const = (1.0 - 0.5 * np.sum(qc * qc, axis=1))[:, None]
    d_half = (0.5 * d_rn * d_rn)[None, :]
    return (q_const + np.outer(a_q, a_d) + est_perp - d_half).astype(np.float32)


def eval_stage1_recall(exact_scores: np.ndarray, approx_scores: np.ndarray, ks: list[int]) -> dict[str, Any]:
    """Compute qR@10 (fraction of exact FP32 top-10 captured in approx top-r) across top-r budgets."""
    n_q, n_d = exact_scores.shape
    exact_top10 = np.argsort(-exact_scores, axis=1)[:, :10]
    order_approx = np.argsort(-approx_scores, axis=1)

    rec_by_r: dict[str, float] = {}
    first_100 = None
    first_99 = None
    for r in ks:
        eff_r = min(r, n_d)
        hits = 0
        for qi in range(n_q):
            cand = set(order_approx[qi, :eff_r].tolist())
            hits += sum(1 for d_idx in exact_top10[qi].tolist() if d_idx in cand)
        val = hits / float(n_q * 10)
        rec_by_r[f"r{r}"] = round(val, 4)
        if first_99 is None and val >= 0.99:
            first_99 = r
        if first_100 is None and val >= 0.999999:
            first_100 = r

    # Pearson correlation of scores across queries
    corrs = []
    for qi in range(n_q):
        c = float(np.corrcoef(exact_scores[qi], approx_scores[qi])[0, 1])
        if math.isfinite(c):
            corrs.append(c)
    return {
        "qR10_by_r": rec_by_r,
        "min_r_for_99pct": first_99,
        "min_r_for_100pct": first_100,
        "score_corr_mean": round(float(np.mean(corrs)), 5),
    }


def evaluate_model_on_datasets(
    model_name: str,
    encode_docs_fn,
    encode_queries_fn,
    datasets: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    r_grid = [10, 20, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    for ds_name, ds in datasets.items():
        t0 = time.perf_counter()
        c_ids = list(ds["corpus"].keys())
        c_texts = [ds["corpus"][cid] for cid in c_ids]
        q_ids = list(ds["queries"].keys())
        q_texts = [ds["queries"][qid] for qid in q_ids]

        docs = l2_norm(encode_docs_fn(c_texts))
        queries = l2_norm(encode_queries_fn(q_texts))
        enc_s = time.perf_counter() - t0

        geom = measure_embedding_geometry(docs, queries)
        mu = geom.pop("_mu")
        e0 = geom.pop("_e0")
        v1 = geom.pop("_v1")

        exact = (queries @ docs.T).astype(np.float32)

        s_gw1b = _score_gw1b_1bQ(docs, queries, mu)
        s_gw1b_4bQ = _score_gw1b_4bQ(docs, queries, mu)
        s_e0_1bQ = _score_axis_deflated_1b(docs, queries, mu, e0, asym_4b_query=False)
        s_pc1_1bQ = _score_axis_deflated_1b(docs, queries, mu, v1, asym_4b_query=False)
        s_e0_4bQ = _score_axis_deflated_1b(docs, queries, mu, e0, asym_4b_query=True)
        s_pc1_4bQ = _score_axis_deflated_1b(docs, queries, mu, v1, asym_4b_query=True)

        codecs = {
            "vpack_gw1b_1bQ": eval_stage1_recall(exact, s_gw1b, r_grid),
            "defl_e0_1bQ": eval_stage1_recall(exact, s_e0_1bQ, r_grid),
            "defl_pc1_1bQ": eval_stage1_recall(exact, s_pc1_1bQ, r_grid),
            "gw1b_4bQ": eval_stage1_recall(exact, s_gw1b_4bQ, r_grid),
            "defl_e0_4bQ": eval_stage1_recall(exact, s_e0_4bQ, r_grid),
            "defl_pc1_4bQ": eval_stage1_recall(exact, s_pc1_4bQ, r_grid),
        }

        out[ds_name] = {
            "encode_sec": round(enc_s, 2),
            "geometry": geom,
            "codecs": codecs,
        }
        print(
            f"[{model_name} | {ds_name}] N={geom['n_docs']} D={geom['dim']} | "
            f"mu={geom['post_centroid_frac']*100:.1f}% e0_cone={geom['cone_e0_frac']*100:.2f}% "
            f"pc1={geom['pc1_frac']*100:.2f}% top4={geom['top4_pc_frac']*100:.1f}% | "
            f"r@100%: gw1b={codecs['vpack_gw1b_1bQ']['min_r_for_100pct']} "
            f"e0_1b={codecs['defl_e0_1bQ']['min_r_for_100pct']} "
            f"pc1_1b={codecs['defl_pc1_1bQ']['min_r_for_100pct']} "
            f"gw1b_4bQ={codecs['gw1b_4bQ']['min_r_for_100pct']} "
            f"pc1_4bQ={codecs['defl_pc1_4bQ']['min_r_for_100pct']}",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    datasets = json.loads(Path(args.datasets).read_text())
    results: dict[str, Any] = {
        "ticket": "fs-24qn (Track B Stage-0 zero-Metal embedding cone screen)",
        "machine": platform.node(),
        "models": {},
    }

    # 1. FastPplx (pplx-embed-v2-context-0.6b, 1024d)
    from fast_pplx import FastPplx
    pplx = FastPplx(mode="gpu", enable_ane=False, local_files_only=True, cache_limit_mb=512)
    results["models"]["pplx_embed_v2_1024d"] = evaluate_model_on_datasets(
        "FastPplx-1024d",
        lambda texts: pplx.encode_documents(texts, batch_size=32, max_length=1024, normalize=True, output_dtype="float32"),
        lambda texts: pplx.encode_queries(texts, batch_size=32, max_length=512, normalize=True, output_dtype="float32"),
        datasets,
    )
    del pplx
    gc.collect()

    # 2. FastEmbeddingGemma2 (512d MRL, divisible by 128 for vpack v3)
    from fast_embeddinggemma_2 import FastEmbeddingGemma2
    eg2 = FastEmbeddingGemma2(default_mode="gpu", enable_ane=False, local_files_only=True, dimensions=512, warmup=False)
    results["models"]["embeddinggemma2_512d"] = evaluate_model_on_datasets(
        "EmbeddingGemma2-512d",
        lambda texts: eg2.encode_texts(texts, is_query=False, add_document_prefix=True, mode="gpu", max_length=512, dimensions=512),
        lambda texts: eg2.encode_texts(texts, is_query=True, add_query_prefix=True, mode="gpu", max_length=512, dimensions=512),
        datasets,
    )
    del eg2
    gc.collect()

    # Verdict evaluation against upfront fs-24qn Track B KILL gate
    geom_pass_any = False
    r_cut_2x_any = False
    summary_rows = []
    for m_name, m_res in results["models"].items():
        for ds_name, d_res in m_res.items():
            g = d_res["geometry"]
            c = d_res["codecs"]
            comb = g["cone_e0_frac"] + g["pc1_frac"]
            r_base = c["vpack_gw1b_1bQ"]["min_r_for_100pct"]
            r_pc1_1b = c["defl_pc1_1bQ"]["min_r_for_100pct"]
            r_pc1_4b = c["defl_pc1_4bQ"]["min_r_for_100pct"]
            r_gw_4b = c["gw1b_4bQ"]["min_r_for_100pct"]
            if comb >= 0.10:
                geom_pass_any = True
            if r_base and r_pc1_1b and (r_base / r_pc1_1b) >= 2.0:
                r_cut_2x_any = True
            summary_rows.append({
                "model": m_name,
                "dataset": ds_name,
                "post_centroid_pct": round(g["post_centroid_frac"] * 100.0, 2),
                "cone_e0_pct": round(g["cone_e0_frac"] * 100.0, 2),
                "pc1_pct": round(g["pc1_frac"] * 100.0, 2),
                "cone_plus_pc1_pct": round(comb * 100.0, 2),
                "r100_vpack_gw1b": r_base,
                "r100_defl_pc1_1bQ": r_pc1_1b,
                "r100_gw1b_4bQ": r_gw_4b,
                "r100_defl_pc1_4bQ": r_pc1_4b,
                "qR10_at_r64_gw1b": c["vpack_gw1b_1bQ"]["qR10_by_r"]["r64"],
                "qR10_at_r64_pc1_1b": c["defl_pc1_1bQ"]["qR10_by_r"]["r64"],
                "qR10_at_r64_gw1b_4bQ": c["gw1b_4bQ"]["qR10_by_r"]["r64"],
                "qR10_at_r64_pc1_4bQ": c["defl_pc1_4bQ"]["qR10_by_r"]["r64"],
            })

    verdict = "PROMOTE_TO_METAL" if (geom_pass_any and r_cut_2x_any) else "KILL_AT_STAGE0"
    results["summary_rows"] = summary_rows
    results["verdict"] = verdict
    results["gates"] = {
        "geom_cone_plus_pc1_ge_10pct_any": geom_pass_any,
        "deflation_2x_top_r_cut_at_100pct_qR10_any": r_cut_2x_any,
    }
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\n=== fs-24qn TRACK B VERDICT: {verdict} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
