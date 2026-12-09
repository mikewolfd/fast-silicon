#!/usr/bin/env python3
"""
Real Production `.vpack v3` Iso-Byte Evaluation + IR Baselines for Paper #7:
  Bit-Depth Beats Cardinality: Spectral and Spherical Limits of
  Multi-Vector MaxSim Compression and Exact Pruning.

Evaluates across 8 real multi-vector suites (6 FastPplx D=1024 + 2 EmbGemma-2 D=768):
  - All 4 real production `.vpack v3` codecs via `CompressedVPackIndex`:
      1. `vpack_gw1b_1bQ`  (`gw1b_fwht`, symmetric 1-bit query via `score_maxsim`)
      2. `vpack_gw1b_4bQ`  (`gw1b_fwht`, IDENTICAL 1-bit index, asymmetric 4-bit RaBitQ query
                            via `score_dense(query_bits=4)` + `maxsim_aggregate_cpu`)
      3. `vpack_pq4d_c16`  (`pq4d_c16`, 4D-PQ C=16 1.0 bit/dim via `score_maxsim`)
      4. `vpack_e8_2b`     (`e8_2b`, Conway-Sloane E8 2.0 bits/dim via `score_dense` + `maxsim_aggregate_cpu`)
      5. `vpack_l5_r4`     (`l5_r4`, 32D L_5 Barnes-Wall 2.75 bits/dim via `score_dense` + `maxsim_aggregate_cpu`)
  - Exact total byte accounting directly from live `CompressedVPackIndex.nbytes` (Stage-1 hot
    buffers: codes + norms/scale_bias + corpus mean mu + codebook + doc_offsets) AND serialized
    `.vpack v3` container file size (`write_vpack_v3(..., include_rerank_fp16=False)`).
  - Core E2 baselines: Full MaxSim, Mean (k=1), Spherical k-means++, CH-FPS, D3_chfps_rad_blend,
    F2_facloc_p2.
  - Mandatory IR literature baselines at matched budgets:
      * Hierarchical Token Pooling (Clavie et al., arXiv:2409.14683) — Ward & Average linkage
        via exact Lance-Williams agglomerative clustering + L2-normalized cluster means.
      * MUVERA Fixed-Dimensional Encoding (Dhulipala et al., NeurIPS 2024 / arXiv:2405.19504) —
        centered SimHash k_sim-bit partitioning with empty-partition nearest-Hamming fill +
        multi-repetition Rademacher JL projections at iso-byte FP16 budgets (1D, 2D, 4D, 4D-ksim4).

Run with the workspace virtualenv containing `fast_shared` and `mlx`:
  .venv/bin/python artifact/eval_vpack_vs_coresets.py --e2-dir <e2_dir> --e1-dir <e1_dir>

Emits artifact/receipts/wave1a_vpack_vs_coresets.json with zero absolute paths.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

from fast_shared.outcome_eval import (
    chunk_document_char_spans,
    load_legalbench_rag,
)
from fast_shared.outcome_eval.retrieval import (
    CharSpanChunk,
    dcg_at_k,
    evaluate_legalbench_rankings,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    maxsim_aggregate_cpu,
    metal_available,
    write_vpack_v3,
)

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"


# ---------------------------------------------------------------------------
# 1. Exact Spectral Profile & Coreset / Pooling Constructors
# ---------------------------------------------------------------------------


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe, 0.0)


def document_spectral_profile(D: np.ndarray) -> dict[str, Any]:
    D64 = np.asarray(D, dtype=np.float64)
    n_d = D64.shape[0]
    mu = np.mean(D64, axis=0)
    mu_norm = float(np.linalg.norm(mu))
    R = D64 - mu[None, :]
    if n_d <= D64.shape[1]:
        evals = np.linalg.eigvalsh(R @ R.T)[::-1]
        svals = np.sqrt(np.maximum(0.0, evals))
    else:
        svals = np.linalg.svd(R, compute_uv=False)
    energy = svals * svals
    tot_energy = float(np.sum(energy))
    if tot_energy > 1e-15:
        p = energy[energy > 1e-15] / tot_energy
        eff_rank_entropy = float(np.exp(-np.sum(p * np.log(p))))
        eff_rank_pr = float((tot_energy * tot_energy) / float(np.sum(energy * energy)))
    else:
        eff_rank_entropy = 1.0
        eff_rank_pr = 1.0
    popoviciu_lb = {
        str(k): (float(svals[k - 1] / np.sqrt(float(n_d))) if k <= len(svals) else 0.0)
        for k in (1, 2, 3, 4, 6, 8, 12)
    }
    return {
        "n_d": int(n_d),
        "mu_norm": mu_norm,
        "chord_var": float(max(0.0, 1.0 - mu_norm * mu_norm)),
        "eff_rank_entropy": eff_rank_entropy,
        "eff_rank_pr": eff_rank_pr,
        "popoviciu_lb": popoviciu_lb,
    }


def _project_rows_to_simplex(v: np.ndarray) -> np.ndarray:
    n, k = v.shape
    if k == 1:
        return np.ones((n, 1), dtype=np.float64)
    u = np.sort(v, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, k + 1, dtype=np.float64)[None, :]
    rho = np.clip(np.sum(u - cssv / ind > 0.0, axis=1) - 1, 0, k - 1)
    theta = cssv[np.arange(n), rho] / (rho.astype(np.float64) + 1.0)
    return np.maximum(v - theta[:, None], 0.0)


def _distances_to_convex_hull(points: np.ndarray, hull_pts: np.ndarray, *, n_iters: int = 60) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    H = np.asarray(hull_pts, dtype=np.float64)
    n, k = P.shape[0], H.shape[0]
    if k == 1:
        return np.linalg.norm(P - H[0:1, :], axis=1)
    h_mean = np.mean(H, axis=0, keepdims=True)
    Hc = H - h_mean
    Pc = P - h_mean
    G = Hc @ Hc.T
    C = Pc @ Hc.T
    p_norm2 = np.sum(Pc * Pc, axis=1)
    eigmax = float(np.linalg.eigvalsh(G)[-1])
    if eigmax <= 1e-15:
        return np.sqrt(np.maximum(0.0, p_norm2))
    step = 1.0 / eigmax
    h_norm2 = np.diag(G)
    d2_vert = np.maximum(0.0, p_norm2[:, None] + h_norm2[None, :] - 2.0 * C)
    best_v = np.argmin(d2_vert, axis=1)
    W = np.zeros((n, k), dtype=np.float64)
    W[np.arange(n), best_v] = 1.0
    Y = W.copy()
    t = np.ones(n, dtype=np.float64)
    for _ in range(n_iters):
        grad = Y @ G - C
        W_new = _project_rows_to_simplex(Y - step * grad)
        restart = np.sum((Y - W_new) * (W_new - W), axis=1) > 0.0
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        beta = np.where(restart, 0.0, (t - 1.0) / t_new)
        Y = W_new + beta[:, None] * (W_new - W)
        t = np.where(restart, 1.0, t_new)
        W = W_new
    WG = W @ G
    d2 = p_norm2 - 2.0 * np.sum(W * C, axis=1) + np.sum(W * WG, axis=1)
    return np.sqrt(np.maximum(0.0, d2))


def coreset_mean_pool(D: np.ndarray, k: int = 1) -> np.ndarray:
    return _l2_normalize(np.mean(np.asarray(D, dtype=np.float64), axis=0, keepdims=True))


def coreset_kmeans_sph(D: np.ndarray, k: int, *, n_init: int = 5, max_iters: int = 30, seed: int = 2026) -> np.ndarray:
    D64 = np.asarray(D, dtype=np.float64)
    n_d, m = D64.shape
    if n_d <= k:
        return D64.copy()
    rng = np.random.default_rng(seed)
    best_obj = -1e30
    best_unit = None
    for _ in range(n_init):
        cent_idx = np.empty(k, dtype=np.int32)
        cent_idx[0] = int(rng.integers(0, n_d))
        C = np.empty((k, m), dtype=np.float64)
        C[0] = D64[cent_idx[0]]
        min_d2 = np.maximum(0.0, 2.0 - 2.0 * (D64 @ C[0]))
        for t in range(1, k):
            tot = float(np.sum(min_d2))
            if tot <= 1e-14:
                used = set(int(x) for x in cent_idx[:t])
                nxt = next((i for i in range(n_d) if i not in used), 0)
            else:
                nxt = int(rng.choice(n_d, p=min_d2 / tot))
            cent_idx[t] = nxt
            C[t] = D64[nxt]
            min_d2 = np.minimum(min_d2, np.maximum(0.0, 2.0 - 2.0 * (D64 @ C[t])))
        labels = np.zeros(n_d, dtype=np.int32)
        for it in range(max_iters):
            sims = D64 @ C.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and it > 0:
                break
            labels = new_labels
            new_C = np.empty((k, m), dtype=np.float64)
            for r in range(k):
                mask = labels == r
                if np.any(mask):
                    mu_r = np.mean(D64[mask], axis=0)
                    nrm = float(np.linalg.norm(mu_r))
                    new_C[r] = mu_r / nrm if nrm > 1e-12 else D64[np.flatnonzero(mask)[0]]
                else:
                    worst = int(np.argmin(np.max(sims, axis=1)))
                    new_C[r] = D64[worst]
            shift = float(np.max(np.linalg.norm(new_C - C, axis=1)))
            C = new_C
            if shift < 1e-7:
                break
        sims = D64 @ C.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        obj = float(np.sum(sims[np.arange(n_d), labels]))
        if obj > best_obj:
            best_obj = obj
            best_unit = C.copy()
    assert best_unit is not None
    return best_unit


def coreset_ch_fps(D: np.ndarray, k: int) -> np.ndarray:
    D64 = np.asarray(D, dtype=np.float64)
    n_d = D64.shape[0]
    if n_d <= k:
        return D64.copy()
    mu = np.mean(D64, axis=0)
    chosen = [int(np.argmax(np.sum((D64 - mu) ** 2, axis=1)))]
    for _ in range(1, k):
        dists = _distances_to_convex_hull(D64, D64[chosen], n_iters=60)
        dists[chosen] = -1.0
        chosen.append(int(np.argmax(dists)))
    return D64[chosen].copy()


def coreset_d3_chfps_rad_blend(D: np.ndarray, k: int) -> np.ndarray:
    D64 = np.asarray(D, dtype=np.float64)
    n_d = D64.shape[0]
    if n_d <= k:
        return D64.copy()
    anchors = coreset_ch_fps(D64, k)
    mu_D = np.mean(D64, axis=0)
    labels = np.argmax(D64 @ anchors.T, axis=1)
    out = anchors.copy()
    for r in range(k):
        mask = labels == r
        if int(np.sum(mask)) <= 1:
            continue
        C_r = D64[mask]
        mu_r = np.mean(C_r, axis=0)
        r_bar = mu_r - mu_D
        r_norm = float(np.linalg.norm(r_bar))
        if r_norm > 1e-10:
            u_r = r_bar / r_norm
            max_proj = float(np.max((C_r - mu_D[None, :]) @ u_r))
            gamma = min(2.0, max(1.0, max_proj / r_norm))
            out[r] = _l2_normalize(mu_D + gamma * r_bar)
    return out


def coreset_f2_facloc_p2(D: np.ndarray, k: int) -> np.ndarray:
    D64 = np.asarray(D, dtype=np.float64)
    n_d = D64.shape[0]
    if n_d <= k:
        return D64.copy()
    G = np.clip(D64 @ D64.T, -1.0, 1.0)
    loss_mat = np.power(np.maximum(0.0, 1.0 - G), 2.0)
    chosen: list[int] = []
    cur_best = np.full(n_d, 5.0, dtype=np.float64)
    for _ in range(k):
        totals = np.sum(np.minimum(cur_best[:, None], loss_mat), axis=0)
        if chosen:
            totals[chosen] = np.inf
        nxt = int(np.argmin(totals))
        chosen.append(nxt)
        cur_best = np.minimum(cur_best, loss_mat[:, nxt])
    return D64[chosen].copy()


def coreset_hierarchical_token_pooling(D: np.ndarray, k: int, *, linkage: str = "ward") -> np.ndarray:
    """Hierarchical Token Pooling (Clavie et al., arXiv:2409.14683) via exact Lance-Williams clustering.

    Matches `scipy.cluster.hierarchy.linkage(..., method='ward' | 'average')` to machine precision (~1e-16),
    followed by mean-pooling + L2 normalization per cluster.
    """
    D64 = np.asarray(D, dtype=np.float64)
    n = D64.shape[0]
    if n <= k:
        return D64.copy()
    sizes = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    members: list[list[int]] = [[i] for i in range(n)]
    G = np.clip(D64 @ D64.T, -1.0, 1.0)
    # For unit vectors: cosine dist = 1 - cos, Ward singleton merge increase = 0.5*||d_i-d_j||^2 = 1 - cos
    dist = np.maximum(0.0, 1.0 - G)
    np.fill_diagonal(dist, np.inf)
    n_active = n
    while n_active > k:
        flat_idx = int(np.argmin(dist))
        a, b = divmod(flat_idx, n)
        if a > b:
            a, b = b, a
        na, nb = sizes[a], sizes[b]
        dab = dist[a, b]
        members[a].extend(members[b])
        members[b] = []
        active[b] = False
        sizes[a] = na + nb
        if linkage == "ward":
            nc = sizes
            new_d = ((na + nc) * dist[a] + (nb + nc) * dist[b] - nc * dab) / (na + nb + nc)
        elif linkage == "average":
            new_d = (na * dist[a] + nb * dist[b]) / (na + nb)
        else:
            raise ValueError(f"Unsupported linkage: {linkage}")
        new_d = np.where(active, np.maximum(0.0, new_d), np.inf)
        new_d[a] = np.inf
        dist[a, :] = new_d
        dist[:, a] = new_d
        dist[b, :] = np.inf
        dist[:, b] = np.inf
        n_active -= 1
    out = []
    for i in range(n):
        if active[i]:
            mu = np.mean(D64[members[i]], axis=0)
            nrm = float(np.linalg.norm(mu))
            out.append(mu / nrm if nrm > 1e-12 else D64[members[i][0]])
    return np.vstack(out)


CORESET_REGISTRY = {
    "B_kmeans_sph": ("coreset_centroid", coreset_kmeans_sph),
    "C2_ch_fps": ("coreset_vertex", coreset_ch_fps),
    "D3_chfps_rad_blend": ("coreset_radial", coreset_d3_chfps_rad_blend),
    "F2_facloc_p2": ("coreset_vertex", coreset_f2_facloc_p2),
    "H1_hier_pool_ward": ("hier_pooling", lambda D, k: coreset_hierarchical_token_pooling(D, k, linkage="ward")),
    "H2_hier_pool_avg": ("hier_pooling", lambda D, k: coreset_hierarchical_token_pooling(D, k, linkage="average")),
}


# ---------------------------------------------------------------------------
# 2. MUVERA Fixed-Dimensional Encoding (Dhulipala et al., arXiv:2405.19504)
# ---------------------------------------------------------------------------


def evaluate_muvera_fde(
    Q: np.ndarray,
    V: np.ndarray,
    offsets: np.ndarray,
    *,
    num_reps: int,
    k_sim: int,
    d_proj: int,
    center_simhash: bool = True,
    seed: int = 2026,
) -> tuple[np.ndarray, int, float]:
    """MUVERA FDE (arXiv:2405.19504): SimHash k_sim-bit buckets + nearest-Hamming fill + Rademacher JL.

    Document FDEs are stored in FP16 (`d_FDE * 2` bytes/doc) for iso-byte comparison against `.vpack v3`
    and FP16 coresets. Returns (scores [n_q, n_docs], total_index_bytes, build_ms).
    """
    t0 = time.perf_counter()
    Q32 = np.asarray(Q, dtype=np.float32)
    V32 = np.asarray(V, dtype=np.float32)
    n_q, dim = Q32.shape
    n_docs = len(offsets) - 1
    n_buckets = 1 << k_sim
    d_fde = num_reps * n_buckets * d_proj
    rng = np.random.default_rng(seed)

    mu = np.mean(V32, axis=0, keepdims=True) if center_simhash else np.zeros((1, dim), dtype=np.float32)
    V_hash = V32 - mu
    Q_hash = Q32 - mu

    b_idx = np.arange(n_buckets, dtype=np.int32)
    xor_mat = b_idx[:, None] ^ b_idx[None, :]
    hamming = sum((xor_mat >> bit) & 1 for bit in range(k_sim))
    pow2 = 1 << np.arange(k_sim, dtype=np.int32)
    scale = np.float32(1.0 / np.sqrt(float(d_proj)))

    total_scores = np.zeros((n_q, n_docs), dtype=np.float64)
    for _rep in range(num_reps):
        H = rng.standard_normal((dim, k_sim)).astype(np.float32)
        v_codes = ((V_hash @ H) >= 0.0).astype(np.int32) @ pow2
        q_codes = ((Q_hash @ H) >= 0.0).astype(np.int32) @ pow2

        if d_proj == dim:
            V_p, Q_p = V32, Q32
        else:
            P = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim, d_proj)) * scale
            V_p = V32 @ P
            Q_p = Q32 @ P

        doc_fde = np.empty((n_docs, n_buckets, d_proj), dtype=np.float16)
        for d in range(n_docs):
            s0, s1 = int(offsets[d]), int(offsets[d + 1])
            dc = v_codes[s0:s1]
            dv = V_p[s0:s1]
            counts = np.bincount(dc, minlength=n_buckets)
            fde_d = np.zeros((n_buckets, d_proj), dtype=np.float32)
            for b in np.flatnonzero(counts > 0):
                fde_d[b] = np.mean(dv[dc == b], axis=0)
            empty = np.flatnonzero(counts == 0)
            if empty.size > 0:
                nearest_j = np.argmin(hamming[empty][:, dc], axis=1)
                fde_d[empty] = dv[nearest_j]
            doc_fde[d] = fde_d.astype(np.float16)

        df32 = doc_fde.astype(np.float32)
        for b in range(n_buckets):
            qm = np.flatnonzero(q_codes == b)
            if qm.size > 0:
                total_scores[qm] += Q_p[qm] @ df32[:, b, :].T

    dt_ms = (time.perf_counter() - t0) * 1000.0
    # Stored FP16 FDE matrix [n_docs, d_fde] + optional corpus mean mu_f32 (when centered)
    total_bytes = n_docs * d_fde * 2 + (dim * 4 if center_simhash else 0)
    return total_scores / float(num_reps), int(total_bytes), dt_ms


# ---------------------------------------------------------------------------
# 3. Exact MaxSim Scoring, Retrieval Metrics & Paired Bootstrap CIs
# ---------------------------------------------------------------------------


def maxsim_scores_matrix(Q: np.ndarray, vecs: np.ndarray, offsets: np.ndarray, *, chunk_q: int = 128) -> np.ndarray:
    Q64 = np.asarray(Q, dtype=np.float64)
    V64 = np.asarray(vecs, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.int64)
    n_docs = len(off) - 1
    starts = off[:-1]
    n_q = Q64.shape[0]
    out = np.empty((n_q, n_docs), dtype=np.float64)
    for s in range(0, n_q, chunk_q):
        e = min(n_q, s + chunk_q)
        sims = Q64[s:e] @ V64.T
        out[s:e] = np.maximum.reduceat(sims, starts, axis=1)
    return out


def eval_beir_from_scores(
    scores: np.ndarray, qids: list[str], dids: list[str], qrels: dict[str, dict[str, float]], *, k: int = 10
) -> dict[str, Any]:
    n_q, n_docs = scores.shape
    eff_k = min(int(k), n_docs)
    eff_k100 = min(100, n_docs)
    per_ndcg: list[float] = []
    per_rec: list[float] = []
    per_rec100: list[float] = []
    for qi, qid in enumerate(qids):
        rel_map = {d: float(v) for d, v in qrels.get(qid, {}).items() if float(v) > 0.0}
        if not rel_map:
            continue
        order_full = np.argsort(-scores[qi], kind="mergesort")
        order = order_full[:eff_k]
        rels = [rel_map.get(dids[int(di)], 0.0) for di in order]
        ideal_rels = sorted(rel_map.values(), reverse=True)
        idcg = dcg_at_k(ideal_rels, k)
        per_ndcg.append((dcg_at_k(rels, k) / idcg) if idcg > 0.0 else 0.0)
        per_rec.append(float(sum(1 for r in rels if r > 0.0)) / float(len(rel_map)))
        rels100 = [rel_map.get(dids[int(di)], 0.0) for di in order_full[:eff_k100]]
        per_rec100.append(float(sum(1 for r in rels100 if r > 0.0)) / float(len(rel_map)))
    return {
        "n_queries": len(per_ndcg),
        "ndcg@10": float(np.mean(per_ndcg)) if per_ndcg else 0.0,
        "recall@10": float(np.mean(per_rec)) if per_rec else 0.0,
        "recall@100": float(np.mean(per_rec100)) if per_rec100 else 0.0,
        "per_query_ndcg": per_ndcg,
        "per_query_recall": per_rec,
        "per_query_recall100": per_rec100,
    }


def eval_legalbench_from_scores(
    scores: np.ndarray, queries: list[dict[str, Any]], chunks: list[CharSpanChunk], *, k: int = 10
) -> dict[str, Any]:
    n_q, n_c = scores.shape
    eff_k = min(int(k), n_c)
    eff_k100 = min(100, n_c)
    top_idx = [np.argsort(-scores[qi], kind="mergesort")[:eff_k].tolist() for qi in range(n_q)]
    r = evaluate_legalbench_rankings(queries, chunks, top_idx, k=k)
    top_idx100 = [np.argsort(-scores[qi], kind="mergesort")[:eff_k100].tolist() for qi in range(n_q)]
    r100 = evaluate_legalbench_rankings(queries, chunks, top_idx100, k=eff_k100)
    return {
        "n_queries": int(r["n_queries"]),
        "ndcg@10": float(r["span_ndcg@10"]),
        "recall@10": float(r["char_recall@10"]),
        "recall@100": float(r100["char_recall@100"]) if "char_recall@100" in r100 else float(r100[f"char_recall@{eff_k100}"]),
        "per_query_ndcg": [float(x) for x in r["per_query_span_ndcg"]],
        "per_query_recall": [float(x) for x in r["per_query_char_recall"]],
        "per_query_recall100": [float(x) for x in r100["per_query_char_recall"]],
    }


def paired_bootstrap_stats(
    cand: list[float] | np.ndarray,
    ref: list[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261209,
) -> dict[str, float]:
    a = np.asarray(cand, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    n = a.size
    diff = a - b
    obs = float(np.mean(diff))
    if n == 0 or float(np.max(np.abs(diff))) == 0.0:
        return {"delta_pp": 0.0, "se_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0, "p_two_sided": 1.0}
    se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = np.mean(signs * diff[None, :], axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-15) + 1) / (n_boot + 1))
    return {
        "delta_pp": round(obs * 100.0, 4),
        "se_pp": round(se * 100.0, 4),
        "ci95_low_pp": round(float(ci_lo) * 100.0, 4),
        "ci95_high_pp": round(float(ci_hi) * 100.0, 4),
        "p_two_sided": round(p_val, 6),
    }


# ---------------------------------------------------------------------------
# 4. Real Production `.vpack v3` Builder, Byte Auditor & MaxSim Scorer
# ---------------------------------------------------------------------------


def _vpack_section_breakdown(idx: CompressedVPackIndex) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, buf in [
        ("codes_u32", idx.codes_u32),
        ("norms_f16", idx.norms_f16),
        ("scale_bias_f16", idx.scale_bias_f16),
        ("mu_f32", idx.mu_f32),
        ("codebook_f32", idx.codebook_f32),
        ("doc_offsets_i32", idx.doc_offsets_i32),
    ]:
        if buf is not None:
            out[name] = int(buf.nbytes)
    out["total_hot_nbytes"] = int(idx.nbytes)
    return out


def _measure_serialized_vpack_bytes(idx: CompressedVPackIndex) -> int:
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "probe.vpack"
        write_vpack_v3(out_p, idx, include_rerank_fp16=False)
        return int(out_p.stat().st_size)


def _score_vpack_dense_to_maxsim(
    idx: CompressedVPackIndex,
    q_vecs: np.ndarray,
    offsets_i32: np.ndarray,
    *,
    query_bits: int = 4,
    use_metal: bool,
    chunk_q: int = 64,
) -> np.ndarray:
    n_q = q_vecs.shape[0]
    n_docs = len(offsets_i32) - 1
    out = np.empty((n_q, n_docs), dtype=np.float64)
    for st in range(0, n_q, chunk_q):
        ed = min(n_q, st + chunk_q)
        tok_scores = idx.score_dense(q_vecs[st:ed], use_metal=use_metal, query_bits=query_bits)
        for i in range(ed - st):
            out[st + i] = maxsim_aggregate_cpu(tok_scores[i : i + 1], offsets_i32)
    return out


def evaluate_all_vpack_v3_codecs(
    q_vecs: np.ndarray,
    sub_vecs: np.ndarray,
    offsets: np.ndarray,
    *,
    use_metal: bool,
) -> dict[str, dict[str, Any]]:
    """Build and score all 4 real `.vpack v3` codecs (5 modes including gw1b_1bQ & gw1b_4bQ)."""
    q32 = np.ascontiguousarray(q_vecs, dtype=np.float32)
    v32 = np.ascontiguousarray(sub_vecs, dtype=np.float32)
    offs_i32 = np.ascontiguousarray(offsets, dtype=np.int32)
    results: dict[str, dict[str, Any]] = {}

    # 1 & 2. gw1b_fwht: BOTH symmetric 1-bit query (score_maxsim) AND asymmetric 4-bit RaBitQ query
    #        (score_dense(query_bits=4) + maxsim_aggregate_cpu) over the IDENTICAL 1-bit index!
    t0 = time.perf_counter()
    idx_gw = CompressedVPackIndex.build(
        v32, codec="gw1b_fwht", doc_offsets=offs_i32, include_rerank_fp16=False, use_metal=use_metal
    )
    b_gw_ms = (time.perf_counter() - t0) * 1000.0
    file_gw = _measure_serialized_vpack_bytes(idx_gw)
    sec_gw = _vpack_section_breakdown(idx_gw)

    ts = time.perf_counter()
    sc_gw1 = idx_gw.score_maxsim(q32[:, None, :], use_metal=use_metal).astype(np.float64)
    s_gw1_ms = (time.perf_counter() - ts) * 1000.0

    ts = time.perf_counter()
    sc_gw4 = _score_vpack_dense_to_maxsim(idx_gw, q32, offs_i32, query_bits=4, use_metal=use_metal)
    s_gw4_ms = (time.perf_counter() - ts) * 1000.0

    results["vpack_gw1b_1bQ"] = {
        "codec": "gw1b_fwht",
        "query_mode": "1b_symmetric_score_maxsim",
        "native_bits_per_dim": 1.0,
        "hot_nbytes": int(idx_gw.nbytes),
        "vpack_file_nbytes": file_gw,
        "sections": sec_gw,
        "build_ms": round(b_gw_ms, 2),
        "score_ms": round(s_gw1_ms, 2),
        "scores": sc_gw1,
    }
    results["vpack_gw1b_4bQ"] = {
        "codec": "gw1b_fwht",
        "query_mode": "4b_rabitq_asymmetric_score_dense_maxsim",
        "native_bits_per_dim": 1.0,
        "hot_nbytes": int(idx_gw.nbytes),
        "vpack_file_nbytes": file_gw,
        "sections": sec_gw,
        "build_ms": round(b_gw_ms, 2),
        "score_ms": round(s_gw4_ms, 2),
        "scores": sc_gw4,
    }
    idx_gw.release_views()
    del idx_gw

    # 3. pq4d_c16 (4D-PQ C=16, 1.0 bit/dim codes + 256B codebook + RaBitQ scale_bias_f16)
    t0 = time.perf_counter()
    idx_pq = CompressedVPackIndex.build(
        v32, codec="pq4d_c16", doc_offsets=offs_i32, include_rerank_fp16=False, use_metal=use_metal
    )
    b_pq_ms = (time.perf_counter() - t0) * 1000.0
    file_pq = _measure_serialized_vpack_bytes(idx_pq)
    sec_pq = _vpack_section_breakdown(idx_pq)
    ts = time.perf_counter()
    sc_pq = idx_pq.score_maxsim(q32[:, None, :], use_metal=use_metal).astype(np.float64)
    s_pq_ms = (time.perf_counter() - ts) * 1000.0
    results["vpack_pq4d_c16"] = {
        "codec": "pq4d_c16",
        "query_mode": "lut_adc_score_maxsim",
        "native_bits_per_dim": 1.0,
        "hot_nbytes": int(idx_pq.nbytes),
        "vpack_file_nbytes": file_pq,
        "sections": sec_pq,
        "build_ms": round(b_pq_ms, 2),
        "score_ms": round(s_pq_ms, 2),
        "scores": sc_pq,
    }
    idx_pq.release_views()
    del idx_pq

    # 4. e8_2b (Conway-Sloane algebraic E8 2.0 bits/dim)
    t0 = time.perf_counter()
    idx_e8 = CompressedVPackIndex.build(
        v32, codec="e8_2b", doc_offsets=offs_i32, include_rerank_fp16=False, use_metal=use_metal
    )
    b_e8_ms = (time.perf_counter() - t0) * 1000.0
    file_e8 = _measure_serialized_vpack_bytes(idx_e8)
    sec_e8 = _vpack_section_breakdown(idx_e8)
    ts = time.perf_counter()
    sc_e8 = _score_vpack_dense_to_maxsim(idx_e8, q32, offs_i32, use_metal=use_metal)
    s_e8_ms = (time.perf_counter() - ts) * 1000.0
    results["vpack_e8_2b"] = {
        "codec": "e8_2b",
        "query_mode": "score_dense_maxsim_aggregate",
        "native_bits_per_dim": 2.0,
        "hot_nbytes": int(idx_e8.nbytes),
        "vpack_file_nbytes": file_e8,
        "sections": sec_e8,
        "build_ms": round(b_e8_ms, 2),
        "score_ms": round(s_e8_ms, 2),
        "scores": sc_e8,
    }
    idx_e8.release_views()
    del idx_e8

    # 5. l5_r4 (32D L_5 Barnes-Wall lattice, 2.75 bits/dim)
    t0 = time.perf_counter()
    idx_l5 = CompressedVPackIndex.build(
        v32,
        codec="l5_r4",
        doc_offsets=offs_i32,
        include_rerank_fp16=False,
        l5_encoder="B2_4x2",
        use_metal=use_metal,
    )
    b_l5_ms = (time.perf_counter() - t0) * 1000.0
    file_l5 = _measure_serialized_vpack_bytes(idx_l5)
    sec_l5 = _vpack_section_breakdown(idx_l5)
    ts = time.perf_counter()
    sc_l5 = _score_vpack_dense_to_maxsim(idx_l5, q32, offs_i32, use_metal=use_metal)
    s_l5_ms = (time.perf_counter() - ts) * 1000.0
    results["vpack_l5_r4"] = {
        "codec": "l5_r4",
        "query_mode": "score_dense_maxsim_aggregate",
        "native_bits_per_dim": 2.75,
        "hot_nbytes": int(idx_l5.nbytes),
        "vpack_file_nbytes": file_l5,
        "sections": sec_l5,
        "build_ms": round(b_l5_ms, 2),
        "score_ms": round(s_l5_ms, 2),
        "scores": sc_l5,
    }
    idx_l5.release_views()
    del idx_l5
    gc.collect()
    return results


# ---------------------------------------------------------------------------
# 5. Suite Loading (6 FastPplx D=1024 + 2 EmbGemma-2 D=768)
# ---------------------------------------------------------------------------


def load_all_suites(e2_dir: Path, e1_dir: Path) -> list[dict[str, Any]]:
    suites: list[dict[str, Any]] = []
    data_dir = e2_dir / "data"

    # --- A. 6 FastPplx (D=1024) E2 suites ---
    lb_npz = data_dir / "legalbench_rag_t1.npz"
    if lb_npz.exists():
        z = np.load(lb_npz)
        meta = json.loads((data_dir / "legalbench_rag_t1_meta.json").read_text(encoding="utf-8"))
        q_vecs = z["query_vecs"].astype(np.float64)
        sub_vecs = z["sub_vecs"].astype(np.float64)
        off4 = z["doc_offsets"].astype(np.int64)
        queries = meta["queries"]
        chunks_4k = [
            CharSpanChunk(
                doc_id=c["doc_id"],
                chunk_index=int(c["chunk_index"]),
                start_char=int(c["start_char"]),
                end_char=int(c["end_char"]),
                text="",
            )
            for c in meta["chunks"]
        ]
        suites.append({
            "name": "legalbench_rag_4k",
            "encoder": "fast-pplx",
            "eval_type": "legalbench",
            "q_vecs": q_vecs,
            "sub_vecs": sub_vecs,
            "offsets": off4,
            "queries": queries,
            "chunks": chunks_4k,
            "k_list": [2, 3, 4, 6],
        })

        chunks_8k: list[CharSpanChunk] = []
        off8 = [0]
        i = 0
        while i < len(chunks_4k):
            c0 = chunks_4k[i]
            if i + 1 < len(chunks_4k) and chunks_4k[i + 1].doc_id == c0.doc_id:
                c1 = chunks_4k[i + 1]
                chunks_8k.append(CharSpanChunk(c0.doc_id, len(chunks_8k), c0.start_char, c1.end_char, ""))
                off8.append(int(off4[i + 2]))
                i += 2
            else:
                chunks_8k.append(CharSpanChunk(c0.doc_id, len(chunks_8k), c0.start_char, c0.end_char, ""))
                off8.append(int(off4[i + 1]))
                i += 1
        suites.append({
            "name": "legalbench_rag_8k",
            "encoder": "fast-pplx",
            "eval_type": "legalbench",
            "q_vecs": q_vecs,
            "sub_vecs": sub_vecs,
            "offsets": np.asarray(off8, dtype=np.int64),
            "queries": queries,
            "chunks": chunks_8k,
            "k_list": [2, 4, 6, 8],
        })

        doc_ids: list[str] = []
        off_doc = [0]
        cur = None
        for idx, ch in enumerate(chunks_4k):
            if ch.doc_id != cur:
                if cur is not None:
                    off_doc.append(int(off4[idx]))
                cur = ch.doc_id
                doc_ids.append(cur)
        off_doc.append(int(off4[-1]))
        lb_doc_qids = [str(q["id"]) for q in queries]
        lb_doc_qrels = {str(q["id"]): {str(sp[0]): 1.0 for sp in q["gold_spans"]} for q in queries}
        suites.append({
            "name": "legalbench_rag_doc",
            "encoder": "fast-pplx",
            "eval_type": "beir",
            "q_vecs": q_vecs,
            "sub_vecs": sub_vecs,
            "offsets": np.asarray(off_doc, dtype=np.int64),
            "qids": lb_doc_qids,
            "dids": doc_ids,
            "qrels": lb_doc_qrels,
            "k_list": [4, 8, 12, 20, 28],
        })

    sf_meta_cached: dict[str, Any] | None = None
    for sname, k_list in [
        ("longembed_2wikimqa", [2, 4, 6, 8]),
        ("longembed_passkey_4k", [2, 4, 6, 8]),
        ("nanoscifact", [2, 3, 4, 6]),
    ]:
        p_npz = data_dir / f"{sname}.npz"
        if not p_npz.exists():
            continue
        z = np.load(p_npz)
        meta = json.loads((data_dir / f"{sname}_meta.json").read_text(encoding="utf-8"))
        if sname == "nanoscifact":
            sf_meta_cached = meta
        suites.append({
            "name": sname,
            "encoder": "fast-pplx",
            "eval_type": "beir",
            "q_vecs": z["query_vecs"].astype(np.float64),
            "sub_vecs": z["sub_vecs"].astype(np.float64),
            "offsets": z["doc_offsets"].astype(np.int64),
            "qids": list(meta["qids"]),
            "dids": list(meta["dids"]),
            "qrels": meta["qrels"],
            "k_list": k_list,
        })

    # --- B. 2 EmbGemma-2 (D=768) E1 suites (Encoder Generality) ---
    emb2_npz = e1_dir / "emb_cache_emb2.npz"
    if emb2_npz.exists():
        ze = np.load(emb2_npz)
        # B1: EmbGemma-2 LegalBench-RAG 1K chunks (818 chunks, 175 queries, D=768)
        lb_t1 = load_legalbench_rag(tier="tier1", local_files_only=True)
        lb1_doc_ids = sorted(lb_t1["corpus_texts"].keys())
        lb1_chunks = [
            ch
            for did in lb1_doc_ids
            for ch in chunk_document_char_spans(did, lb_t1["corpus_texts"][did], chunk_chars=1024, overlap_chars=0)
        ]
        assert len(lb1_chunks) == len(ze["emb2_lb1_doc_offsets"]) - 1
        assert len(lb_t1["queries"]) == ze["emb2_lb1_q_vecs"].shape[0]
        suites.append({
            "name": "emb2_legalbench_rag_1k",
            "encoder": "fast-embeddinggemma-2",
            "eval_type": "legalbench",
            "q_vecs": ze["emb2_lb1_q_vecs"].astype(np.float64),
            "sub_vecs": ze["emb2_lb1_sub_vecs"].astype(np.float64),
            "offsets": ze["emb2_lb1_doc_offsets"].astype(np.int64),
            "queries": lb_t1["queries"],
            "chunks": lb1_chunks,
            "k_list": [2, 3],
        })

        # B2: EmbGemma-2 NanoSciFact (2,919 abstracts, 50 queries, D=768)
        assert sf_meta_cached is not None
        assert len(sf_meta_cached["dids"]) == len(ze["emb2_sf_doc_offsets"]) - 1
        assert len(sf_meta_cached["qids"]) == ze["emb2_sf_q_vecs"].shape[0]
        suites.append({
            "name": "emb2_nanoscifact",
            "encoder": "fast-embeddinggemma-2",
            "eval_type": "beir",
            "q_vecs": ze["emb2_sf_q_vecs"].astype(np.float64),
            "sub_vecs": ze["emb2_sf_sub_vecs"].astype(np.float64),
            "offsets": ze["emb2_sf_doc_offsets"].astype(np.int64),
            "qids": list(sf_meta_cached["qids"]),
            "dids": list(sf_meta_cached["dids"]),
            "qrels": sf_meta_cached["qrels"],
            "k_list": [2, 3, 4],
        })

    return suites


# ---------------------------------------------------------------------------
# 6. Main Suite Evaluation Loop & Phase-Diagram Export
# ---------------------------------------------------------------------------


def build_corpus_coreset(sub_vecs: np.ndarray, offsets: np.ndarray, fn: Any, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    n_docs = len(offsets) - 1
    out_list: list[np.ndarray] = []
    new_off = [0]
    t0 = time.perf_counter()
    for d in range(n_docs):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        S_d = fn(sub_vecs[s0:s1], k)
        out_list.append(S_d.astype(np.float32, copy=False))
        new_off.append(new_off[-1] + int(S_d.shape[0]))
    return np.vstack(out_list), np.asarray(new_off, dtype=np.int64), (time.perf_counter() - t0) * 1000.0


def evaluate_suite(
    suite: dict[str, Any],
    *,
    use_metal: bool,
    n_boot: int,
    phase_points: list[dict[str, Any]],
) -> dict[str, Any]:
    sname = suite["name"]
    encoder = suite["encoder"]
    Q = suite["q_vecs"]
    V = suite["sub_vecs"]
    offs = suite["offsets"]
    n_docs = len(offs) - 1
    total_vecs, dim = int(V.shape[0]), int(V.shape[1])
    counts = np.diff(offs)
    n_d_mean = float(np.mean(counts))

    # Exact baseline byte footprints (raw vectors + full with doc_offsets & INT8 scales)
    fp16_raw_bytes = total_vecs * dim * 2
    fp16_full_bytes = fp16_raw_bytes + (n_docs + 1) * 4
    int8_raw_bytes = total_vecs * dim * 1
    int8_full_bytes = int8_raw_bytes + total_vecs * 2 + (n_docs + 1) * 4

    print(
        f"\n=== Suite: {sname} [{encoder}, D={dim}] (n_q={Q.shape[0]}, n_docs={n_docs}, "
        f"N={total_vecs}, n_d_mean={n_d_mean:.2f}) ===",
        flush=True,
    )

    # Spectral profile (sample up to 150 docs deterministically)
    rng_s = np.random.default_rng(42)
    sample_docs = list(range(n_docs)) if n_docs <= 150 else sorted(rng_s.choice(n_docs, size=150, replace=False).tolist())
    specs = [document_spectral_profile(V[int(offs[d]) : int(offs[d + 1])]) for d in sample_docs]
    r_eff = float(np.mean([s["eff_rank_entropy"] for s in specs]))
    r_eff_pr = float(np.mean([s["eff_rank_pr"] for s in specs]))
    spectral_summary = {
        "n_sampled_docs": len(specs),
        "mean_mu_norm": round(float(np.mean([s["mu_norm"] for s in specs])), 5),
        "mean_chord_var": round(float(np.mean([s["chord_var"] for s in specs])), 5),
        "mean_eff_rank_entropy": round(r_eff, 3),
        "mean_eff_rank_pr": round(r_eff_pr, 3),
        "mean_popoviciu_lb": {
            str(kk): round(float(np.mean([s["popoviciu_lb"][str(kk)] for s in specs])), 5)
            for kk in (1, 2, 3, 4, 6, 8, 12)
        },
    }
    print(f"  Spectral: r_eff={r_eff:.3f}, r_eff_pr={r_eff_pr:.3f}, chord_var={spectral_summary['mean_chord_var']:.4f}", flush=True)

    def _eval(sc_mat: np.ndarray) -> dict[str, Any]:
        if suite["eval_type"] == "legalbench":
            return eval_legalbench_from_scores(sc_mat, suite["queries"], suite["chunks"], k=10)
        return eval_beir_from_scores(sc_mat, suite["qids"], suite["dids"], suite["qrels"], k=10)

    # 1. Exact Full MaxSim Oracle
    sc_full = maxsim_scores_matrix(Q, V, offs)
    r_full = _eval(sc_full)
    print(f"  [full_maxsim]         N={total_vecs:6d} | FP16={fp16_full_bytes/n_docs:8.1f} B/doc | nDCG@10={r_full['ndcg@10']:.4f} | R@10={r_full['recall@10']:.4f}", flush=True)

    def _record_phase(
        method_label: str,
        family: str,
        k_eff: float,
        native_bpd: float,
        hot_bytes: int,
        r_eval: dict[str, Any],
        vs_full: dict[str, float],
        extra: dict[str, Any] | None = None,
    ) -> None:
        pt = {
            "suite": sname,
            "encoder": encoder,
            "dim": dim,
            "method": method_label,
            "family": family,
            "n_d_mean": round(n_d_mean, 4),
            "r_eff": round(r_eff, 4),
            "k_eff": round(k_eff, 4),
            "r_eff_over_k": round(r_eff / max(k_eff, 1e-9), 4),
            "bits_per_dim": round(native_bpd, 4),
            "effective_bits_per_orig_dim": round((hot_bytes * 8.0) / float(total_vecs * dim), 4),
            "exact_bytes_per_doc": round(float(hot_bytes) / float(n_docs), 2),
            "comp_vs_fp16": round(float(fp16_full_bytes) / float(hot_bytes), 4),
            "comp_vs_int8": round(float(int8_full_bytes) / float(hot_bytes), 4),
            "ndcg10": round(float(r_eval["ndcg@10"]), 6),
            "recall10": round(float(r_eval["recall@10"]), 6),
            "delta_ndcg10_pp": vs_full["delta_pp"],
            "ci95_low_pp": vs_full["ci95_low_pp"],
            "ci95_high_pp": vs_full["ci95_high_pp"],
            "p_two_sided_vs_full": vs_full["p_two_sided"],
        }
        if extra:
            pt.update(extra)
        phase_points.append(pt)

    # 2. All 4 Real Production `.vpack v3` Codecs (5 Modes)
    vpack_raw = evaluate_all_vpack_v3_codecs(Q, V, offs, use_metal=use_metal)
    vpack_entries: dict[str, Any] = {}
    vpack_per_q: dict[str, list[float]] = {}
    for mname, vinfo in vpack_raw.items():
        r_vp = _eval(vinfo["scores"])
        vpack_per_q[mname] = r_vp["per_query_ndcg"]
        vs_full = paired_bootstrap_stats(r_vp["per_query_ndcg"], r_full["per_query_ndcg"], n_boot=n_boot)
        hot_b = vinfo["hot_nbytes"]
        file_b = vinfo["vpack_file_nbytes"]
        entry = {
            "codec": vinfo["codec"],
            "query_mode": vinfo["query_mode"],
            "native_bits_per_dim": vinfo["native_bits_per_dim"],
            "effective_bits_per_dim_hot": round((hot_b * 8.0) / float(total_vecs * dim), 4),
            "hot_nbytes": hot_b,
            "vpack_file_nbytes": file_b,
            "bytes_per_doc_hot": round(hot_b / float(n_docs), 2),
            "bytes_per_doc_file": round(file_b / float(n_docs), 2),
            "comp_vs_fp16_hot": round(fp16_full_bytes / float(hot_b), 4),
            "comp_vs_fp16_raw": round(fp16_raw_bytes / float(hot_b), 4),
            "comp_vs_fp16_file": round(fp16_full_bytes / float(file_b), 4),
            "comp_vs_int8_hot": round(int8_full_bytes / float(hot_b), 4),
            "comp_vs_int8_raw": round(int8_raw_bytes / float(hot_b), 4),
            "sections": vinfo["sections"],
            "build_ms": vinfo["build_ms"],
            "score_ms": vinfo["score_ms"],
            "ndcg@10": round(r_vp["ndcg@10"], 6),
            "recall@10": round(r_vp["recall@10"], 6),
            "vs_full_ndcg": vs_full,
        }
        vpack_entries[mname] = entry
        _record_phase(
            mname,
            "vpack_v3",
            k_eff=n_d_mean,
            native_bpd=float(vinfo["native_bits_per_dim"]),
            hot_bytes=hot_b,
            r_eval=r_vp,
            vs_full=vs_full,
            extra={"vpack_file_bytes_per_doc": round(file_b / float(n_docs), 2)},
        )
        print(
            f"  [{mname:18s}] {entry['comp_vs_fp16_hot']:5.2f}x FP16 ({entry['comp_vs_int8_hot']:4.2f}x INT8) | "
            f"{entry['bytes_per_doc_hot']:7.1f} B/doc | nDCG={r_vp['ndcg@10']:.4f} "
            f"({vs_full['delta_pp']:+6.2f} pp, p={vs_full['p_two_sided']:.3f}) | R@10={r_vp['recall@10']:.4f}",
            flush=True,
        )

    # 3. Single-Vector Mean Pooling (k=1)
    c_mean, off_mean, ms_mean = build_corpus_coreset(V, offs, coreset_mean_pool, 1)
    r_mean = _eval(maxsim_scores_matrix(Q, c_mean, off_mean))
    bs_mean = paired_bootstrap_stats(r_mean["per_query_ndcg"], r_full["per_query_ndcg"], n_boot=n_boot)
    mean_fp16_bytes = int(c_mean.shape[0]) * dim * 2 + (n_docs + 1) * 4
    mean_int8_bytes = int(c_mean.shape[0]) * (dim + 2) + (n_docs + 1) * 4
    mean_entry = {
        "k": 1,
        "stored_vecs": int(c_mean.shape[0]),
        "bytes_fp16": mean_fp16_bytes,
        "bytes_int8": mean_int8_bytes,
        "bytes_per_doc_fp16": round(mean_fp16_bytes / float(n_docs), 2),
        "comp_vs_fp16": round(fp16_full_bytes / float(mean_fp16_bytes), 4),
        "comp_vs_int8_if_int8": round(int8_full_bytes / float(mean_int8_bytes), 4),
        "build_ms": round(ms_mean, 2),
        "ndcg@10": round(r_mean["ndcg@10"], 6),
        "recall@10": round(r_mean["recall@10"], 6),
        "vs_full_ndcg": bs_mean,
    }
    _record_phase("A_mean_pool@k1", "mean_pool", k_eff=1.0, native_bpd=16.0, hot_bytes=mean_fp16_bytes, r_eval=r_mean, vs_full=bs_mean)
    print(
        f"  [A_mean_pool k=1   ] {mean_entry['comp_vs_fp16']:5.2f}x FP16 | {mean_entry['bytes_per_doc_fp16']:7.1f} B/doc | "
        f"nDCG={r_mean['ndcg@10']:.4f} ({bs_mean['delta_pp']:+6.2f} pp, p={bs_mean['p_two_sided']:.3f}) | R@10={r_mean['recall@10']:.4f}",
        flush=True,
    )

    # 4. Coresets & Hierarchical Token Pooling at Suite k_list
    coresets_by_k: dict[str, dict[str, Any]] = {}
    kmeans_per_q_by_k: dict[int, list[float]] = {}
    for k in suite["k_list"]:
        coresets_by_k[str(k)] = {}
        print(f"  --- Coresets & Hierarchical Pooling (k={k}) ---", flush=True)
        for mname, (family, fn) in CORESET_REGISTRY.items():
            c_vecs, c_off, build_ms = build_corpus_coreset(V, offs, fn, k)
            sc = maxsim_scores_matrix(Q, c_vecs, c_off)
            r_m = _eval(sc)
            if mname == "B_kmeans_sph":
                kmeans_per_q_by_k[k] = r_m["per_query_ndcg"]
            vs_full = paired_bootstrap_stats(r_m["per_query_ndcg"], r_full["per_query_ndcg"], n_boot=n_boot)
            vs_km = paired_bootstrap_stats(r_m["per_query_ndcg"], kmeans_per_q_by_k[k], n_boot=n_boot)
            vs_e8 = paired_bootstrap_stats(r_m["per_query_ndcg"], vpack_per_q["vpack_e8_2b"], n_boot=n_boot)
            vs_l5 = paired_bootstrap_stats(r_m["per_query_ndcg"], vpack_per_q["vpack_l5_r4"], n_boot=n_boot)

            stored_n = int(c_vecs.shape[0])
            bytes_fp16 = stored_n * dim * 2 + (n_docs + 1) * 4
            bytes_int8 = stored_n * (dim + 2) + (n_docs + 1) * 4
            k_eff = float(stored_n) / float(n_docs)
            entry = {
                "k": int(k),
                "family": family,
                "stored_vecs": stored_n,
                "k_eff": round(k_eff, 4),
                "bytes_fp16": bytes_fp16,
                "bytes_int8": bytes_int8,
                "bytes_per_doc_fp16": round(bytes_fp16 / float(n_docs), 2),
                "comp_vs_fp16": round(fp16_full_bytes / float(bytes_fp16), 4),
                "comp_vs_fp16_if_int8": round(fp16_full_bytes / float(bytes_int8), 4),
                "comp_vs_int8_if_int8": round(int8_full_bytes / float(bytes_int8), 4),
                "build_ms": round(build_ms, 2),
                "ndcg@10": round(r_m["ndcg@10"], 6),
                "recall@10": round(r_m["recall@10"], 6),
                "vs_full_ndcg": vs_full,
                "vs_kmeans_ndcg": vs_km,
                "vs_vpack_e8_2b_ndcg": vs_e8,
                "vs_vpack_l5_r4_ndcg": vs_l5,
            }
            coresets_by_k[str(k)][mname] = entry
            _record_phase(
                f"{mname}@k{k}",
                family,
                k_eff=k_eff,
                native_bpd=16.0,
                hot_bytes=bytes_fp16,
                r_eval=r_m,
                vs_full=vs_full,
            )
            print(
                f"    {mname:20s} | {entry['comp_vs_fp16']:5.2f}x FP16 | {entry['bytes_per_doc_fp16']:7.1f} B/doc | "
                f"nDCG={r_m['ndcg@10']:.4f} (full {vs_full['delta_pp']:+6.2f}pp, vs l5 {vs_l5['delta_pp']:+6.2f}pp p={vs_l5['p_two_sided']:.3f})",
                flush=True,
            )

    # 5. MUVERA Fixed-Dimensional Encoding Baselines (arXiv:2405.19504)
    # Multi-seed averaging (5 seeds: 2026..2030) on longembed_passkey_4k (fixes single-seed hyperplane variance);
    # reports both standalone Stage-1 nDCG@10 and intended MIPS candidate-generation Recall@100, with k_eff = d_fde / dim.
    muvera_configs = [
        ("M1_muvera_1D", 2, 2, dim // 8),          # 2 * 4 * (D/8) = 1D FP16 (2D B/doc)
        ("M2_muvera_2D", 4, 2, dim // 8),          # 4 * 4 * (D/8) = 2D FP16 (4D B/doc)
        ("M3_muvera_4D", 4, 2, dim // 4),          # 4 * 4 * (D/4) = 4D FP16 (8D B/doc)
        ("M4_muvera_4D_ksim4", 16, 4, dim // 64),  # 16 * 16 * (D/64) = 4D FP16 (textbook 16-bucket SimHash)
    ]
    muvera_seeds = [2026, 2027, 2028, 2029, 2030] if sname == "longembed_passkey_4k" else [2026]
    muvera_entries: dict[str, Any] = {}
    print("  --- MUVERA FDE Baselines (FP16 FDE, Centered SimHash + Nearest-Hamming Fill) ---", flush=True)
    for mname, n_reps, k_sim, d_proj in muvera_configs:
        seed_ndcgs: list[float] = []
        seed_rec10: list[float] = []
        seed_rec100: list[float] = []
        per_q_ndcg_mat: list[list[float]] = []
        m_bytes = 0
        m_ms_list: list[float] = []
        for sd in muvera_seeds:
            sc_m, m_bytes, m_ms = evaluate_muvera_fde(
                Q, V, offs, num_reps=n_reps, k_sim=k_sim, d_proj=d_proj, center_simhash=True, seed=sd
            )
            r_sd = _eval(sc_m)
            seed_ndcgs.append(float(r_sd["ndcg@10"]))
            seed_rec10.append(float(r_sd["recall@10"]))
            seed_rec100.append(float(r_sd["recall@100"]))
            per_q_ndcg_mat.append(r_sd["per_query_ndcg"])
            m_ms_list.append(m_ms)

        mean_per_q_ndcg = np.mean(np.asarray(per_q_ndcg_mat, dtype=np.float64), axis=0).tolist()
        r_m = {
            "ndcg@10": float(np.mean(seed_ndcgs)),
            "recall@10": float(np.mean(seed_rec10)),
            "recall@100": float(np.mean(seed_rec100)),
            "per_query_ndcg": mean_per_q_ndcg,
        }
        vs_full = paired_bootstrap_stats(mean_per_q_ndcg, r_full["per_query_ndcg"], n_boot=n_boot)
        vs_e8 = paired_bootstrap_stats(mean_per_q_ndcg, vpack_per_q["vpack_e8_2b"], n_boot=n_boot)
        d_fde = n_reps * (1 << k_sim) * d_proj
        k_eff_muvera = float(d_fde) / float(dim)
        entry: dict[str, Any] = {
            "num_reps": n_reps,
            "k_sim": k_sim,
            "d_proj": d_proj,
            "d_fde": d_fde,
            "k_eff": round(k_eff_muvera, 4),
            "n_seeds": len(muvera_seeds),
            "bytes_fp16": m_bytes,
            "bytes_per_doc_fp16": round(m_bytes / float(n_docs), 2),
            "comp_vs_fp16": round(fp16_full_bytes / float(m_bytes), 4),
            "comp_vs_int8": round(int8_full_bytes / float(m_bytes), 4),
            "build_score_ms": round(float(np.mean(m_ms_list)), 2),
            "ndcg@10": round(r_m["ndcg@10"], 6),
            "recall@10": round(r_m["recall@10"], 6),
            "recall@100": round(r_m["recall@100"], 6),
            "vs_full_ndcg": vs_full,
            "vs_vpack_e8_2b_ndcg": vs_e8,
        }
        if len(muvera_seeds) > 1:
            entry["ndcg@10_std"] = round(float(np.std(seed_ndcgs, ddof=1)), 6)
            entry["recall@100_std"] = round(float(np.std(seed_rec100, ddof=1)), 6)
            entry["per_seed_ndcg@10"] = [round(x, 6) for x in seed_ndcgs]
        muvera_entries[mname] = entry
        _record_phase(
            mname,
            "muvera",
            k_eff=k_eff_muvera,
            native_bpd=16.0,
            hot_bytes=m_bytes,
            r_eval=r_m,
            vs_full=vs_full,
            extra={"d_fde": d_fde, "recall@100": round(r_m["recall@100"], 6)},
        )
        std_s = f" +/-{entry['ndcg@10_std']*100:.2f}pp" if "ndcg@10_std" in entry else ""
        print(
            f"    {mname:20s} | {entry['comp_vs_fp16']:5.2f}x FP16 | {entry['bytes_per_doc_fp16']:7.1f} B/doc | "
            f"nDCG={r_m['ndcg@10']:.4f}{std_s} (full {vs_full['delta_pp']:+6.2f}pp) | R@100={r_m['recall@100']:.4f}",
            flush=True,
        )

    return {
        "suite": sname,
        "encoder": encoder,
        "dim": dim,
        "n_queries": int(r_full["n_queries"]),
        "n_docs": int(n_docs),
        "total_subvecs": int(total_vecs),
        "nd_stats": {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "mean": round(n_d_mean, 3),
            "max": int(counts.max()),
        },
        "baseline_bytes": {
            "fp16_raw_bytes": fp16_raw_bytes,
            "fp16_full_bytes": fp16_full_bytes,
            "fp16_bytes_per_doc": round(fp16_full_bytes / float(n_docs), 2),
            "int8_raw_bytes": int8_raw_bytes,
            "int8_full_bytes": int8_full_bytes,
            "int8_bytes_per_doc": round(int8_full_bytes / float(n_docs), 2),
        },
        "spectral_profile": spectral_summary,
        "full_maxsim": {
            "ndcg@10": round(r_full["ndcg@10"], 6),
            "recall@10": round(r_full["recall@10"], 6),
        },
        "vpack_v3": vpack_entries,
        "mean_pool": mean_entry,
        "coresets_by_k": coresets_by_k,
        "muvera": muvera_entries,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real .vpack v3 vs Coreset / Hierarchical Pooling / MUVERA Evaluation.")
    ap.add_argument("--e2-dir", type=Path, required=True, help="Path to E2 directory containing data/*.npz.")
    ap.add_argument("--e1-dir", type=Path, required=True, help="Path to E1 directory containing emb_cache_emb2.npz.")
    ap.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples for 95%% CIs and sign-flip p-values.")
    ap.add_argument("--use-metal", choices=("auto", "true", "false"), default="auto")
    ap.add_argument("--out", type=Path, default=RECEIPTS / "wave1a_vpack_vs_coresets.json")
    args = ap.parse_args()

    if args.use_metal == "true":
        use_metal = True
    elif args.use_metal == "false":
        use_metal = False
    else:
        use_metal = metal_available()

    t0 = time.perf_counter()
    print(f"=== PAPER #7 WAVE 1A REAL .VPACK V3 VS CORESETS & IR BASELINES (use_metal={use_metal}) ===", flush=True)
    suites = load_all_suites(args.e2_dir.resolve(), args.e1_dir.resolve())
    assert len(suites) == 8, f"Expected 8 suites (6 FastPplx + 2 EmbGemma-2), got {len(suites)}"

    phase_points: list[dict[str, Any]] = []
    suite_results: dict[str, Any] = {}
    for suite in suites:
        suite_results[suite["name"]] = evaluate_suite(
            suite, use_metal=use_metal, n_boot=args.n_boot, phase_points=phase_points
        )

    # Explicit NanoSciFact short-abstract regime summary (closing E2 P1 #2!)
    sf = suite_results["nanoscifact"]
    sf_emb2 = suite_results["emb2_nanoscifact"]
    nanoscifact_analysis = {
        "fast_pplx_nanoscifact": {
            "n_docs": sf["n_docs"],
            "n_queries": sf["n_queries"],
            "n_d_mean": sf["nd_stats"]["mean"],
            "r_eff": sf["spectral_profile"]["mean_eff_rank_entropy"],
            "full_ndcg10": sf["full_maxsim"]["ndcg@10"],
            "vpack_gw1b_1bQ": {
                "comp_vs_fp16_hot": sf["vpack_v3"]["vpack_gw1b_1bQ"]["comp_vs_fp16_hot"],
                "bytes_per_doc_hot": sf["vpack_v3"]["vpack_gw1b_1bQ"]["bytes_per_doc_hot"],
                "ndcg10": sf["vpack_v3"]["vpack_gw1b_1bQ"]["ndcg@10"],
                "delta_vs_full_pp": sf["vpack_v3"]["vpack_gw1b_1bQ"]["vs_full_ndcg"]["delta_pp"],
            },
            "vpack_gw1b_4bQ": {
                "comp_vs_fp16_hot": sf["vpack_v3"]["vpack_gw1b_4bQ"]["comp_vs_fp16_hot"],
                "bytes_per_doc_hot": sf["vpack_v3"]["vpack_gw1b_4bQ"]["bytes_per_doc_hot"],
                "ndcg10": sf["vpack_v3"]["vpack_gw1b_4bQ"]["ndcg@10"],
                "delta_vs_full_pp": sf["vpack_v3"]["vpack_gw1b_4bQ"]["vs_full_ndcg"]["delta_pp"],
            },
            "vpack_e8_2b": {
                "comp_vs_fp16_hot": sf["vpack_v3"]["vpack_e8_2b"]["comp_vs_fp16_hot"],
                "bytes_per_doc_hot": sf["vpack_v3"]["vpack_e8_2b"]["bytes_per_doc_hot"],
                "ndcg10": sf["vpack_v3"]["vpack_e8_2b"]["ndcg@10"],
                "delta_vs_full_pp": sf["vpack_v3"]["vpack_e8_2b"]["vs_full_ndcg"]["delta_pp"],
            },
            "vpack_l5_r4": {
                "comp_vs_fp16_hot": sf["vpack_v3"]["vpack_l5_r4"]["comp_vs_fp16_hot"],
                "bytes_per_doc_hot": sf["vpack_v3"]["vpack_l5_r4"]["bytes_per_doc_hot"],
                "ndcg10": sf["vpack_v3"]["vpack_l5_r4"]["ndcg@10"],
                "delta_vs_full_pp": sf["vpack_v3"]["vpack_l5_r4"]["vs_full_ndcg"]["delta_pp"],
            },
            "kmeans_k2_isobyte_l5": sf["coresets_by_k"]["2"]["B_kmeans_sph"],
            "kmeans_k3_4x": sf["coresets_by_k"]["3"]["B_kmeans_sph"],
            "facloc_p2_k3_4x": sf["coresets_by_k"]["3"]["F2_facloc_p2"],
            "hier_ward_k3_4x": sf["coresets_by_k"]["3"]["H1_hier_pool_ward"],
        },
        "emb2_nanoscifact": {
            "n_docs": sf_emb2["n_docs"],
            "n_queries": sf_emb2["n_queries"],
            "n_d_mean": sf_emb2["nd_stats"]["mean"],
            "r_eff": sf_emb2["spectral_profile"]["mean_eff_rank_entropy"],
            "full_ndcg10": sf_emb2["full_maxsim"]["ndcg@10"],
            "vpack_e8_2b": sf_emb2["vpack_v3"]["vpack_e8_2b"],
            "vpack_l5_r4": sf_emb2["vpack_v3"]["vpack_l5_r4"],
            "kmeans_k2": sf_emb2["coresets_by_k"]["2"]["B_kmeans_sph"],
        },
    }

    out_payload = {
        "paper": "07-bit-depth-beats-cardinality",
        "wave": "1A",
        "python": sys.version.split()[0],
        "use_metal": use_metal,
        "n_boot": int(args.n_boot),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "suites_evaluated": list(suite_results.keys()),
        "suites": suite_results,
        "nanoscifact_regime_analysis": nanoscifact_analysis,
        "phase_diagram_2d_points": phase_points,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {out_payload['total_wall_s']}s! Wrote artifact/receipts/{args.out.name} ({len(phase_points)} phase-diagram points).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
