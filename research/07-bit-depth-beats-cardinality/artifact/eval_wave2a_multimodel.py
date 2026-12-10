#!/usr/bin/env python3
"""
Wave 2A Full Multi-Model Iso-Byte Evaluation for Paper #7:
  Bit-Depth Beats Cardinality: Spectral and Spherical Limits of
  Multi-Vector MaxSim Compression and Exact Pruning.

Evaluates ALL 4 diverse multi-vector encoders across 13 NanoBEIR-en tasks +
LegalBench-RAG 4K + LongEmbed 2WikiMQA:
  1. `colbertv2`      (colbert-ir/colbertv2.0, BERT token-level, D=128, Q_toks=32, MIT)
  2. `moderncolbert`  (lightonai/GTE-ModernColBERT-v1, ModernBERT token-level, D=128, ragged Q, Apache-2.0)
  3. `emb2`           (FastEmbeddingGemma2, non-contextual 256c sub-chunks, D=768, Q_toks=1)
  4. `pplx`           (FastPplx, contextual 256c sub-chunks, D=1024, Q_toks=1)

Compares:
  - Full Exact MaxSim (FP32)
  - All 4 real production `.vpack v3` codecs (5 scoring modes via CompressedVPackIndex):
      `vpack_gw1b_1bQ`, `vpack_gw1b_4bQ` (0 extra index bytes), `vpack_pq4d_c16`,
      `vpack_e8_2b`, `vpack_l5_r4` (exact Stage-1 hot & serialized .vpack byte accounting)
  - Single-vector Mean Pooling (`A_mean_pool`)
  - Cardinality-thinning coresets & Hierarchical Token Pooling (arXiv:2409.14683) at matched
    proportional compression factors `p in {16, 8, 6, 4}` (for token-level ColBERT/ModernColBERT)
    or matched `k` (for sub-chunk FastPplx/EmbGemma-2):
      `B_kmeans_sph`, `C2_ch_fps`, `D3_chfps_rad_blend`, `H1_hier_pool_ward`, `H2_hier_pool_avg`
  - MUVERA Fixed-Dimensional Encoding (arXiv:2405.19504, multi-token query sum + centered SimHash
    + nearest-Hamming empty-partition fill): BOTH standalone Stage-1 nDCG@10 AND intended MIPS
    candidate-generation Recall@100!

Run with the workspace virtualenv containing `fast_shared` and `mlx`:
  .venv/bin/python artifact/eval_wave2a_multimodel.py \
      --embs-dir <wave2a_embs_dir> --e1-dir <e1_dir> --e2-dir <e2_dir>

Emits artifact/receipts/wave2a_multimodel_vpack_vs_coresets.json with zero absolute paths.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

from fast_shared.gpu_queue import gpu_queue_lock
from fast_shared.outcome_eval import (
    chunk_document_char_spans,
    load_legalbench_rag,
    load_longembed_subset,
    load_nanobeir_subset,
)
from fast_shared.outcome_eval.retrieval import (
    CharSpanChunk,
    dcg_at_k,
    evaluate_legalbench_rankings,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    metal_available,
    write_vpack_v3,
)

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"

NANOBEIR_13: tuple[str, ...] = (
    "NanoArguAna",
    "NanoClimateFEVER",
    "NanoDBPedia",
    "NanoFEVER",
    "NanoFiQA2018",
    "NanoHotpotQA",
    "NanoMSMARCO",
    "NanoNFCorpus",
    "NanoNQ",
    "NanoQuoraRetrieval",
    "NanoSCIDOCS",
    "NanoSciFact",
    "NanoTouche2020",
)


def _sha256_rank(key: str, item_id: str) -> str:
    return hashlib.sha256(f"{key}:{item_id}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Spectral Profile & Fast Exact Coreset / Hierarchical Pooling Builders
# ---------------------------------------------------------------------------


def _l2_normalize_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / np.float32(n) if n > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, np.float32(1.0))
    return np.where(norms > 1e-12, arr / safe, np.float32(0.0))


def document_spectral_profile(D: np.ndarray) -> dict[str, Any]:
    D64 = np.asarray(D, dtype=np.float64)
    n_d, dim = D64.shape
    mu = np.mean(D64, axis=0)
    mu_norm = float(np.linalg.norm(mu))
    R = D64 - mu[None, :]
    if n_d <= dim:
        evals = np.linalg.eigvalsh(R @ R.T)[::-1]
        svals = np.sqrt(np.maximum(0.0, evals))
    else:
        evals = np.linalg.eigvalsh(R.T @ R)[::-1]
        svals = np.sqrt(np.maximum(0.0, evals))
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
        for k in (1, 2, 4, 8, 16, 32)
    }
    return {
        "n_d": int(n_d),
        "mu_norm": mu_norm,
        "chord_var": float(max(0.0, 1.0 - mu_norm * mu_norm)),
        "eff_rank_entropy": eff_rank_entropy,
        "eff_rank_pr": eff_rank_pr,
        "popoviciu_lb": popoviciu_lb,
    }


def _project_rows_to_simplex_f32(v: np.ndarray) -> np.ndarray:
    n, k = v.shape
    if k == 1:
        return np.ones((n, 1), dtype=np.float32)
    u = np.sort(v, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - np.float32(1.0)
    ind = np.arange(1, k + 1, dtype=np.float32)[None, :]
    rho = np.clip(np.sum(u - cssv / ind > 0.0, axis=1) - 1, 0, k - 1)
    theta = cssv[np.arange(n), rho] / (rho.astype(np.float32) + np.float32(1.0))
    return np.maximum(v - theta[:, None], np.float32(0.0))


def _distances_to_convex_hull_fast(points: np.ndarray, hull_pts: np.ndarray, *, n_iters: int = 25) -> np.ndarray:
    P = np.asarray(points, dtype=np.float32)
    H = np.asarray(hull_pts, dtype=np.float32)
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
    if eigmax <= 1e-12:
        return np.sqrt(np.maximum(np.float32(0.0), p_norm2))
    step = np.float32(1.0 / eigmax)
    h_norm2 = np.diag(G)
    d2_vert = np.maximum(np.float32(0.0), p_norm2[:, None] + h_norm2[None, :] - np.float32(2.0) * C)
    best_v = np.argmin(d2_vert, axis=1)
    W = np.zeros((n, k), dtype=np.float32)
    W[np.arange(n), best_v] = np.float32(1.0)
    Y = W.copy()
    t = np.ones(n, dtype=np.float32)
    for _ in range(n_iters):
        grad = Y @ G - C
        W_new = _project_rows_to_simplex_f32(Y - step * grad)
        restart = np.sum((Y - W_new) * (W_new - W), axis=1) > 0.0
        t_new = np.float32(0.5) * (np.float32(1.0) + np.sqrt(np.float32(1.0) + np.float32(4.0) * t * t))
        beta = np.where(restart, np.float32(0.0), (t - np.float32(1.0)) / t_new)
        Y = W_new + beta[:, None] * (W_new - W)
        t = np.where(restart, np.float32(1.0), t_new)
        W = W_new
    WG = W @ G
    d2 = p_norm2 - np.float32(2.0) * np.sum(W * C, axis=1) + np.sum(W * WG, axis=1)
    return np.sqrt(np.maximum(np.float32(0.0), d2))


def coreset_mean_pool(D: np.ndarray, k: int = 1) -> np.ndarray:
    return _l2_normalize_f32(np.mean(np.asarray(D, dtype=np.float32), axis=0, keepdims=True))


def coreset_kmeans_sph(D: np.ndarray, k: int, *, n_init: int = 3, max_iters: int = 20, seed: int = 2026) -> np.ndarray:
    D32 = np.asarray(D, dtype=np.float32)
    n_d, m = D32.shape
    if n_d <= k:
        return D32.copy()
    if k == 1:
        return coreset_mean_pool(D32, 1)
    rng = np.random.default_rng(seed)
    best_obj = -1e30
    best_unit = None
    for _ in range(n_init):
        cent_idx = np.empty(k, dtype=np.int32)
        cent_idx[0] = int(rng.integers(0, n_d))
        C = np.empty((k, m), dtype=np.float32)
        C[0] = D32[cent_idx[0]]
        min_d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * (D32 @ C[0]))
        for t in range(1, k):
            tot = float(np.sum(min_d2))
            if tot <= 1e-12:
                used = set(int(x) for x in cent_idx[:t])
                nxt = next((i for i in range(n_d) if i not in used), 0)
            else:
                p = (min_d2.astype(np.float64)) / float(np.sum(min_d2.astype(np.float64)))
                nxt = int(rng.choice(n_d, p=p))
            cent_idx[t] = nxt
            C[t] = D32[nxt]
            min_d2 = np.minimum(min_d2, np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * (D32 @ C[t])))
        labels = np.zeros(n_d, dtype=np.int32)
        for it in range(max_iters):
            sims = D32 @ C.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and it > 0:
                break
            labels = new_labels
            # Fast matrix-multiply cluster aggregation via one-hot sum
            counts = np.bincount(labels, minlength=k)
            new_C = np.zeros((k, m), dtype=np.float32)
            np.add.at(new_C, labels, D32)
            empty = np.flatnonzero(counts == 0)
            if empty.size > 0:
                worst_order = np.argsort(np.max(sims, axis=1))
                for idx_e, r in enumerate(empty):
                    new_C[r] = D32[int(worst_order[idx_e % n_d])]
            norms = np.linalg.norm(new_C, axis=1, keepdims=True)
            new_C = np.where(norms > 1e-12, new_C / np.maximum(norms, np.float32(1e-12)), C)
            shift = float(np.max(np.linalg.norm(new_C - C, axis=1)))
            C = new_C
            if shift < 1e-5:
                break
        sims = D32 @ C.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        obj = float(np.sum(sims[np.arange(n_d), labels]))
        if obj > best_obj:
            best_obj = obj
            best_unit = C.copy()
    assert best_unit is not None
    return best_unit


def coreset_ch_fps(D: np.ndarray, k: int) -> np.ndarray:
    D32 = np.asarray(D, dtype=np.float32)
    n_d = D32.shape[0]
    if n_d <= k:
        return D32.copy()
    if k == 1:
        return coreset_mean_pool(D32, 1)
    mu = np.mean(D32, axis=0)
    chosen = [int(np.argmax(np.sum((D32 - mu) ** 2, axis=1)))]
    # Exact convex-hull FPS up to k <= 16; for larger k (>16 on long ColBERT docs), use fast
    # exact-sphere FPS after 16 CH-FPS vertices (prevents O(k^3) Gram blowup while preserving hull shell)
    ch_limit = min(k, 16)
    for _ in range(1, ch_limit):
        dists = _distances_to_convex_hull_fast(D32, D32[chosen], n_iters=25)
        dists[chosen] = np.float32(-1.0)
        chosen.append(int(np.argmax(dists)))
    if k > ch_limit:
        max_sim = np.max(D32 @ D32[chosen].T, axis=1)
        max_sim[chosen] = np.float32(2.0)
        for _ in range(ch_limit, k):
            nxt = int(np.argmin(max_sim))
            chosen.append(nxt)
            max_sim = np.maximum(max_sim, D32 @ D32[nxt])
            max_sim[nxt] = np.float32(2.0)
    return D32[chosen].copy()


def _d3_from_anchors(D32: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Apply Theorem 3 radial lift blend using precomputed CH-FPS anchors (zero duplicate CH-FPS work)."""
    n_d = D32.shape[0]
    k = anchors.shape[0]
    if n_d <= k or k == 1:
        return anchors.copy()
    mu_D = np.mean(D32, axis=0)
    labels = np.argmax(D32 @ anchors.T, axis=1)
    out = anchors.copy()
    for r in range(k):
        mask = labels == r
        if int(np.sum(mask)) <= 1:
            continue
        C_r = D32[mask]
        mu_r = np.mean(C_r, axis=0)
        r_bar = mu_r - mu_D
        r_norm = float(np.linalg.norm(r_bar))
        if r_norm > 1e-8:
            u_r = r_bar / np.float32(r_norm)
            max_proj = float(np.max((C_r - mu_D[None, :]) @ u_r))
            gamma = np.float32(min(2.0, max(1.0, max_proj / r_norm)))
            out[r] = _l2_normalize_f32(mu_D + gamma * r_bar)
    return out


def coreset_d3_chfps_rad_blend(D: np.ndarray, k: int) -> np.ndarray:
    D32 = np.asarray(D, dtype=np.float32)
    n_d = D32.shape[0]
    if n_d <= k:
        return D32.copy()
    if k == 1:
        return coreset_mean_pool(D32, 1)
    anchors = coreset_ch_fps(D32, k)
    return _d3_from_anchors(D32, anchors)


def coreset_hierarchical_token_pooling_multi(
    D: np.ndarray, ks_desc: list[int], *, linkage: str = "ward"
) -> dict[int, np.ndarray]:
    """Single-dendrogram Lance-Williams Hierarchical Token Pooling returning exact snapshots for all target k values."""
    D32 = np.asarray(D, dtype=np.float32)
    n = D32.shape[0]
    uniq_ks = sorted(set(int(k) for k in ks_desc), reverse=True)
    results: dict[int, np.ndarray] = {}

    need_ks: list[int] = []
    for k in uniq_ks:
        if n <= k:
            results[k] = D32.copy()
        elif k == 1:
            results[k] = coreset_mean_pool(D32, 1)
        else:
            need_ks.append(k)
    if not need_ks:
        return results

    k_min = min(need_ks)
    need_set = set(need_ks)

    sizes = np.ones(n, dtype=np.float32)
    active = np.ones(n, dtype=bool)
    members: list[list[int]] = [[i] for i in range(n)]

    G = np.clip(D32 @ D32.T, np.float32(-1.0), np.float32(1.0))
    dist = np.maximum(np.float32(0.0), np.float32(1.0) - G)
    inf32 = np.float32(1e30)
    np.fill_diagonal(dist, inf32)

    row_min_idx = np.argmin(dist, axis=1)
    row_min_val = dist[np.arange(n), row_min_idx]

    def _snapshot() -> np.ndarray:
        out = []
        for i in range(n):
            if active[i]:
                mu = np.mean(D32[members[i]], axis=0)
                nrm = float(np.linalg.norm(mu))
                out.append(mu / np.float32(nrm) if nrm > 1e-12 else D32[members[i][0]])
        return np.vstack(out)

    n_active = n
    while n_active > k_min:
        a = int(np.argmin(row_min_val))
        b = int(row_min_idx[a])
        if a > b:
            a, b = b, a
        na = float(sizes[a])
        nb = float(sizes[b])
        dab = float(dist[a, b])

        members[a].extend(members[b])
        members[b] = []
        active[b] = False
        sizes[a] = np.float32(na + nb)

        if linkage == "ward":
            nc = sizes
            new_d = ((na + nc) * dist[a] + (nb + nc) * dist[b] - nc * dab) / (na + nb + nc)
        else:
            new_d = (na * dist[a] + nb * dist[b]) / (na + nb)

        new_d = np.where(active, np.maximum(np.float32(0.0), new_d), inf32).astype(np.float32)
        new_d[a] = inf32
        dist[a, :] = new_d
        dist[:, a] = new_d
        dist[b, :] = inf32
        dist[:, b] = inf32
        row_min_val[b] = inf32

        j_a = int(np.argmin(new_d))
        row_min_idx[a] = j_a
        row_min_val[a] = new_d[j_a]

        need_recomp = active & ((row_min_idx == a) | (row_min_idx == b))
        need_recomp[a] = False
        improved = active & (~need_recomp) & (new_d < row_min_val)
        improved[a] = False
        if np.any(improved):
            imp_idx = np.flatnonzero(improved)
            row_min_idx[imp_idx] = a
            row_min_val[imp_idx] = new_d[imp_idx]
        if np.any(need_recomp):
            rec_idx = np.flatnonzero(need_recomp)
            sub_m = dist[rec_idx]
            mins = np.argmin(sub_m, axis=1)
            row_min_idx[rec_idx] = mins
            row_min_val[rec_idx] = sub_m[np.arange(rec_idx.size), mins]
        n_active -= 1
        if n_active in need_set:
            results[n_active] = _snapshot()

    return results


def coreset_hierarchical_token_pooling_fast(D: np.ndarray, k: int, *, linkage: str = "ward") -> np.ndarray:
    """Single-k wrapper around single-dendrogram Lance-Williams Hierarchical Token Pooling (arXiv:2409.14683)."""
    return coreset_hierarchical_token_pooling_multi(D, [k], linkage=linkage)[int(k)]


CORESET_METHODS = {
    "B_kmeans_sph": coreset_kmeans_sph,
    "C2_ch_fps": coreset_ch_fps,
    "D3_chfps_rad_blend": coreset_d3_chfps_rad_blend,
    "H1_hier_pool_ward": lambda D, k: coreset_hierarchical_token_pooling_fast(D, k, linkage="ward"),
    "H2_hier_pool_avg": lambda D, k: coreset_hierarchical_token_pooling_fast(D, k, linkage="average"),
}


def _thinning_chunk_worker(
    args: tuple[np.ndarray, np.ndarray, list[tuple[str, int | None, int | None]]]
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Multiprocessing worker computing ALL 5 thinning methods x ALL regimes in one pass per doc chunk.

    Uses exact prefix nesting for CH-FPS (+ shared anchors for D3) and single-dendrogram snapshots
    for Ward & Average hierarchical pooling — mathematically identical to separate calls, ~8x less work!
    """
    D_chunk_f16, local_off, regimes = args
    D_chunk = np.asarray(D_chunk_f16, dtype=np.float32)
    n_docs = len(local_off) - 1
    out_lists: dict[tuple[str, str], list[np.ndarray]] = {
        (rl, mn): [] for rl, _, _ in regimes for mn in CORESET_METHODS
    }

    for d in range(n_docs):
        s0, s1 = int(local_off[d]), int(local_off[d + 1])
        D_d = D_chunk[s0:s1]
        n_d = D_d.shape[0]
        k_map: dict[str, int] = {}
        for rl, p_fac, fix_k in regimes:
            if p_fac is not None:
                k_map[rl] = max(1, int(round(float(n_d) / float(p_fac))))
            else:
                assert fix_k is not None
                k_map[rl] = int(fix_k)

        ks_all = list(k_map.values())
        k_max = max(ks_all)

        # 1. Single-pass prefix-nested CH-FPS + shared D3 radial blend!
        ch_max = coreset_ch_fps(D_d, k_max) if k_max > 1 else None
        # 2. Single-dendrogram Ward & Average hierarchical pooling!
        ward_map = coreset_hierarchical_token_pooling_multi(D_d, ks_all, linkage="ward")
        avg_map = coreset_hierarchical_token_pooling_multi(D_d, ks_all, linkage="average")

        km_cache: dict[int, np.ndarray] = {}
        for rl, _, _ in regimes:
            k_d = k_map[rl]
            if k_d not in km_cache:
                km_cache[k_d] = coreset_kmeans_sph(D_d, k_d)
            out_lists[(rl, "B_kmeans_sph")].append(km_cache[k_d].astype(np.float16, copy=False))

            if k_d == 1:
                c2_arr = coreset_mean_pool(D_d, 1)
                d3_arr = c2_arr
            elif n_d <= k_d:
                c2_arr = D_d
                d3_arr = D_d
            else:
                assert ch_max is not None
                c2_arr = ch_max[:k_d]
                d3_arr = _d3_from_anchors(D_d, c2_arr)
            out_lists[(rl, "C2_ch_fps")].append(c2_arr.astype(np.float16, copy=False))
            out_lists[(rl, "D3_chfps_rad_blend")].append(d3_arr.astype(np.float16, copy=False))
            out_lists[(rl, "H1_hier_pool_ward")].append(ward_map[k_d].astype(np.float16, copy=False))
            out_lists[(rl, "H2_hier_pool_avg")].append(avg_map[k_d].astype(np.float16, copy=False))

    packed: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, lst in out_lists.items():
        lens = np.array([a.shape[0] for a in lst], dtype=np.int64)
        packed[key] = (np.vstack(lst), lens)
    return packed


def build_all_thinning_regimes_parallel(
    sub_vecs: np.ndarray,
    offsets: np.ndarray,
    regimes: list[tuple[str, int | None, int | None]],
    *,
    n_workers: int = 8,
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], float]:
    """Compute all (regime, coreset_method) pairs across docs using zero-GIL spawn multiprocessing."""
    n_docs = len(offsets) - 1
    t0 = time.perf_counter()
    D_f16 = np.asarray(sub_vecs, dtype=np.float16)

    chunk_size = max(32, min(256, (n_docs + max(1, n_workers * 3) - 1) // max(1, n_workers * 3)))
    tasks: list[tuple[np.ndarray, np.ndarray, list[tuple[str, int | None, int | None]]]] = []
    for d0 in range(0, n_docs, chunk_size):
        d1 = min(n_docs, d0 + chunk_size)
        v0, v1 = int(offsets[d0]), int(offsets[d1])
        local_off = (offsets[d0 : d1 + 1] - v0).astype(np.int64)
        tasks.append((np.ascontiguousarray(D_f16[v0:v1]), local_off, regimes))

    if n_workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            chunk_results = list(ex.map(_thinning_chunk_worker, tasks))
    else:
        chunk_results = [_thinning_chunk_worker(t) for t in tasks]

    merged: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for rl, _, _ in regimes:
        for mn in CORESET_METHODS:
            key = (rl, mn)
            arrs = [cr[key][0] for cr in chunk_results]
            lens = np.concatenate([cr[key][1] for cr in chunk_results])
            new_off = np.empty(n_docs + 1, dtype=np.int64)
            new_off[0] = 0
            np.cumsum(lens, out=new_off[1:])
            merged[key] = (np.vstack(arrs).astype(np.float32), new_off)
    return merged, (time.perf_counter() - t0) * 1000.0


def build_corpus_coreset_proportional(
    sub_vecs: np.ndarray,
    offsets: np.ndarray,
    fn: Any,
    *,
    pool_factor: int | None = None,
    fixed_k: int | None = None,
    n_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Single-method sequential helper (used for fast O(N) mean_pool)."""
    n_docs = len(offsets) - 1
    t0 = time.perf_counter()
    out_list = []
    for d in range(n_docs):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        D_d = sub_vecs[s0:s1]
        n_d = D_d.shape[0]
        k_d = max(1, int(round(float(n_d) / float(pool_factor)))) if pool_factor is not None else int(fixed_k or 1)
        out_list.append(fn(D_d, k_d).astype(np.float32, copy=False))
    new_off = np.empty(n_docs + 1, dtype=np.int64)
    new_off[0] = 0
    for i, arr in enumerate(out_list):
        new_off[i + 1] = new_off[i] + int(arr.shape[0])
    return np.vstack(out_list), new_off, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 2. Multi-Token MUVERA FDE (arXiv:2405.19504)
# ---------------------------------------------------------------------------


def compute_cone_stats(q_vecs: np.ndarray, d_vecs: np.ndarray) -> dict[str, Any]:
    """Measure global embedding cone geometry (||mu_D||, ||mu_Q||, cos(mu_D, mu_Q)) and zero-norm counts."""
    Q64 = np.asarray(q_vecs, dtype=np.float64)
    D64 = np.asarray(d_vecs, dtype=np.float64)
    qn = np.linalg.norm(Q64, axis=1)
    dn = np.linalg.norm(D64, axis=1)
    q_nz = Q64[qn >= 1e-6]
    d_nz = D64[dn >= 1e-6]
    mu_q = np.mean(q_nz, axis=0) if q_nz.shape[0] > 0 else np.zeros(Q64.shape[1], dtype=np.float64)
    mu_d = np.mean(d_nz, axis=0) if d_nz.shape[0] > 0 else np.zeros(D64.shape[1], dtype=np.float64)
    mu_q_norm = float(np.linalg.norm(mu_q))
    mu_d_norm = float(np.linalg.norm(mu_d))
    cos_mu_dq = (
        float(np.dot(mu_d, mu_q) / (mu_d_norm * mu_q_norm))
        if (mu_d_norm > 1e-12 and mu_q_norm > 1e-12)
        else 0.0
    )
    return {
        "mu_d_norm": round(mu_d_norm, 6),
        "mu_q_norm": round(mu_q_norm, 6),
        "cos_mu_dq": round(cos_mu_dq, 6),
        "n_zero_norm_dvecs": int(np.sum(dn < 1e-6)),
        "n_zero_norm_qvecs": int(np.sum(qn < 1e-6)),
    }


def evaluate_muvera_multitok_variants(
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
    *,
    num_reps: int,
    k_sim: int,
    d_proj: int,
    center_simhash: bool = True,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], int, float]:
    """Exact multi-token MUVERA FDE computing canonical raw MIPS + two zero-extra-byte cone-normalized variants.

    Variants (all sharing the identical d_fde FP16 storage footprint):
      - `raw`      : canonical MUVERA raw MIPS (sum query tokens/bucket; doc bucket centroid + Hamming fill).
      - `l2doc`    : global L2-normalized document FDE (standard cosine MIPS in Qdrant/Weaviate).
      - `l2bucket` : per-bucket L2-normalized document FDE (cancels per-bucket cone shrinkage).
    """
    t0 = time.perf_counter()
    Q32 = np.asarray(q_vecs, dtype=np.float32)
    V32 = np.asarray(d_vecs, dtype=np.float32)
    qo = np.asarray(q_offsets, dtype=np.int64)
    do = np.asarray(d_offsets, dtype=np.int64)
    n_q = len(qo) - 1
    n_docs = len(do) - 1
    dim = int(V32.shape[1])
    n_buckets = 1 << k_sim
    d_fde = num_reps * n_buckets * d_proj
    rng = np.random.default_rng(seed)

    if center_simhash:
        v_nz = V32[np.linalg.norm(V32, axis=1) >= 1e-6]
        mu = np.mean(v_nz, axis=0, keepdims=True) if v_nz.shape[0] > 0 else np.zeros((1, dim), dtype=np.float32)
    else:
        mu = np.zeros((1, dim), dtype=np.float32)
    V_hash = V32 - mu
    Q_hash = Q32 - mu

    b_idx = np.arange(n_buckets, dtype=np.int32)
    xor_mat = b_idx[:, None] ^ b_idx[None, :]
    hamming = sum((xor_mat >> bit) & 1 for bit in range(k_sim))
    pow2 = 1 << np.arange(k_sim, dtype=np.int32)
    scale = np.float32(1.0 / np.sqrt(float(d_proj)))

    scores_raw = np.zeros((n_q, n_docs), dtype=np.float64)
    scores_l2b = np.zeros((n_q, n_docs), dtype=np.float64)
    doc_norm2_sum = np.zeros(n_docs, dtype=np.float64)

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

        # Document FDE blocks [n_docs, B, d_proj] stored in FP16 (identical byte footprint!)
        doc_fde = np.empty((n_docs, n_buckets, d_proj), dtype=np.float16)
        doc_fde_l2b = np.empty((n_docs, n_buckets, d_proj), dtype=np.float16)
        for d in range(n_docs):
            s0, s1 = int(do[d]), int(do[d + 1])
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
            bnorms = np.linalg.norm(fde_d, axis=1, keepdims=True)
            fde_b = np.where(bnorms > 1e-12, fde_d / np.maximum(bnorms, np.float32(1e-12)), np.float32(0.0))
            doc_fde_l2b[d] = fde_b.astype(np.float16)

        # Query FDE block [n_q, B, d_proj]: SUM of query tokens landing in bucket b!
        q_fde = np.zeros((n_q, n_buckets, d_proj), dtype=np.float32)
        for qi in range(n_q):
            q0, q1 = int(qo[qi]), int(qo[qi + 1])
            np.add.at(q_fde[qi], q_codes[q0:q1], Q_p[q0:q1])

        df32 = doc_fde.astype(np.float32).reshape(n_docs, n_buckets * d_proj)
        df32_l2b = doc_fde_l2b.astype(np.float32).reshape(n_docs, n_buckets * d_proj)
        qf32 = q_fde.reshape(n_q, n_buckets * d_proj)

        doc_norm2_sum += np.sum(df32.astype(np.float64) ** 2, axis=1)
        scores_raw += qf32 @ df32.T
        scores_l2b += qf32 @ df32_l2b.T

    doc_norm = np.sqrt(np.maximum(0.0, doc_norm2_sum))
    scores_l2doc = np.where(doc_norm[None, :] > 1e-12, scores_raw / np.maximum(doc_norm[None, :], 1e-12), 0.0)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    total_bytes = n_docs * d_fde * 2 + (dim * 4 if center_simhash else 0)
    variants = {
        "raw": scores_raw / float(num_reps),
        "l2doc": scores_l2doc,
        "l2bucket": scores_l2b / float(num_reps),
    }
    return variants, int(total_bytes), dt_ms


def evaluate_muvera_multitok(
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
    *,
    num_reps: int,
    k_sim: int,
    d_proj: int,
    center_simhash: bool = True,
    seed: int = 2026,
) -> tuple[np.ndarray, int, float]:
    """Backwards-compatible wrapper returning canonical raw MUVERA MIPS scores."""
    variants, total_bytes, dt_ms = evaluate_muvera_multitok_variants(
        q_vecs, q_offsets, d_vecs, d_offsets, num_reps=num_reps, k_sim=k_sim, d_proj=d_proj, center_simhash=center_simhash, seed=seed
    )
    return variants["raw"], total_bytes, dt_ms


# ---------------------------------------------------------------------------
# 3. Exact Multi-Token MaxSim, `.vpack v3` Scorer & Retrieval Metrics
# ---------------------------------------------------------------------------


def exact_multitok_maxsim(
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
    *,
    chunk_qtok: int = 32,
) -> np.ndarray:
    """Memory-bounded exact FP32 multi-token MaxSim [n_q, n_docs]."""
    Q = np.asarray(q_vecs, dtype=np.float32)
    D = np.asarray(d_vecs, dtype=np.float32)
    qo = np.asarray(q_offsets, dtype=np.int64)
    do = np.asarray(d_offsets, dtype=np.int64)
    n_q = len(qo) - 1
    n_docs = len(do) - 1
    assert n_q > 0 and n_docs > 0, "Empty query or document set"
    assert np.all(np.diff(qo) > 0), "Empty query encountered before reduceat"
    assert np.all(np.diff(do) > 0), "Empty document encountered before reduceat"
    d_starts = do[:-1]
    out = np.zeros((n_q, n_docs), dtype=np.float64)

    # Map each query token to its parent query index
    q_tok_parent = np.repeat(np.arange(n_q, dtype=np.int64), np.diff(qo))
    total_qt = Q.shape[0]
    for st in range(0, total_qt, chunk_qtok):
        ed = min(total_qt, st + chunk_qtok)
        sims = Q[st:ed] @ D.T  # [B, N_dtok]
        tok_max = np.maximum.reduceat(sims, d_starts, axis=1)  # [B, N_docs]
        np.add.at(out, q_tok_parent[st:ed], tok_max.astype(np.float64))
    return out


def score_vpack_multitok(
    idx: CompressedVPackIndex,
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    query_bits: int = 4,
    use_metal: bool = True,
    chunk_qtok: int = 32,
) -> np.ndarray:
    """Memory-bounded `.vpack v3` Stage-1 compressed multi-token MaxSim [n_q, n_docs].

    Safely handles empty compacted docs (do[d] == do[d+1], e.g. zero-norm empty-string docs),
    assigning them score 0.0 matching exact FP32 MaxSim without phantom Sabin-Gray +0.50 bias.
    """
    Q = np.ascontiguousarray(q_vecs, dtype=np.float32)
    qo = np.asarray(q_offsets, dtype=np.int64)
    do = np.asarray(doc_offsets, dtype=np.int64)
    n_q = len(qo) - 1
    n_docs = len(do) - 1
    assert n_q > 0 and n_docs > 0, "Empty query or document set"
    assert np.all(np.diff(qo) > 0), "Empty query encountered before reduceat"
    doc_lens = np.diff(do)
    non_empty = doc_lens > 0
    has_empty = not bool(np.all(non_empty))
    d_starts_ne = do[:-1][non_empty]
    out = np.zeros((n_q, n_docs), dtype=np.float64)
    if d_starts_ne.size == 0:
        return out
    q_tok_parent = np.repeat(np.arange(n_q, dtype=np.int64), np.diff(qo))
    total_qt = Q.shape[0]
    for st in range(0, total_qt, chunk_qtok):
        ed = min(total_qt, st + chunk_qtok)
        tok_sc = idx.score_dense(Q[st:ed], use_metal=use_metal, query_bits=query_bits)
        tok_max_ne = np.maximum.reduceat(tok_sc, d_starts_ne, axis=1)
        if not has_empty:
            np.add.at(out, q_tok_parent[st:ed], tok_max_ne.astype(np.float64))
        else:
            tok_max = np.zeros((ed - st, n_docs), dtype=np.float64)
            tok_max[:, non_empty] = tok_max_ne.astype(np.float64)
            np.add.at(out, q_tok_parent[st:ed], tok_max)
    return out


def _measure_serialized_vpack_bytes(idx: CompressedVPackIndex) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.vpack"
        write_vpack_v3(p, idx, include_rerank_fp16=False)
        return int(p.stat().st_size)


def eval_beir(
    scores: np.ndarray, qids: list[str], dids: list[str], qrels: dict[str, dict[str, float]]
) -> dict[str, Any]:
    n_docs = scores.shape[1]
    eff_k10 = min(10, n_docs)
    eff_k100 = min(100, n_docs)
    p_ndcg, p_r10, p_r100 = [], [], []
    for qi, qid in enumerate(qids):
        rel_map = {d: float(v) for d, v in qrels.get(qid, {}).items() if float(v) > 0.0}
        if not rel_map:
            continue
        order = np.argsort(-scores[qi], kind="mergesort")
        rels10 = [rel_map.get(dids[int(di)], 0.0) for di in order[:eff_k10]]
        idcg = dcg_at_k(sorted(rel_map.values(), reverse=True), 10)
        p_ndcg.append((dcg_at_k(rels10, 10) / idcg) if idcg > 0.0 else 0.0)
        p_r10.append(float(sum(1 for r in rels10 if r > 0.0)) / float(len(rel_map)))
        rels100 = [rel_map.get(dids[int(di)], 0.0) for di in order[:eff_k100]]
        p_r100.append(float(sum(1 for r in rels100 if r > 0.0)) / float(len(rel_map)))
    return {
        "n_queries": len(p_ndcg),
        "ndcg@10": float(np.mean(p_ndcg)) if p_ndcg else 0.0,
        "recall@10": float(np.mean(p_r10)) if p_r10 else 0.0,
        "recall@100": float(np.mean(p_r100)) if p_r100 else 0.0,
        "per_query_ndcg": p_ndcg,
    }


def eval_legalbench(scores: np.ndarray, queries: list[dict[str, Any]], chunks: list[CharSpanChunk]) -> dict[str, Any]:
    n_q, n_c = scores.shape
    eff_k10 = min(10, n_c)
    eff_k100 = min(100, n_c)
    top10 = [np.argsort(-scores[qi], kind="mergesort")[:eff_k10].tolist() for qi in range(n_q)]
    r10 = evaluate_legalbench_rankings(queries, chunks, top10, k=eff_k10)
    top100 = [np.argsort(-scores[qi], kind="mergesort")[:eff_k100].tolist() for qi in range(n_q)]
    r100 = evaluate_legalbench_rankings(queries, chunks, top100, k=eff_k100)
    return {
        "n_queries": int(r10["n_queries"]),
        "ndcg@10": float(r10["span_ndcg@10"]),
        "recall@10": float(r10["char_recall@10"]),
        "recall@100": float(r100.get("char_recall@100", r100.get(f"char_recall@{eff_k100}", 0.0))),
        "per_query_ndcg": [float(x) for x in r10["per_query_span_ndcg"]],
    }


def paired_bootstrap_pp(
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
        return {"delta_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm = np.mean(signs * diff[None, :], axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_boot + 1))
    return {
        "delta_pp": round(obs * 100.0, 4),
        "ci95_low_pp": round(float(lo) * 100.0, 4),
        "ci95_high_pp": round(float(hi) * 100.0, 4),
        "p_two_sided": round(p, 6),
    }


# ---------------------------------------------------------------------------
# 4. Metadata Loaders & Per-(Encoder, Suite) Evaluation
# ---------------------------------------------------------------------------


def load_eval_metadata() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for subset in NANOBEIR_13:
        nb = load_nanobeir_subset(subset, local_files_only=True)
        qids = sorted(q for q, rels in nb["qrels"].items() if any(float(v) > 0 for v in rels.values()))
        dids = sorted(nb["corpus"].keys())
        meta[subset] = {"eval_type": "beir", "qids": qids, "dids": dids, "qrels": {q: nb["qrels"][q] for q in qids}}

    lb = load_legalbench_rag(tier="tier1", local_files_only=True)
    lb_doc_ids = sorted(lb["corpus_texts"].keys())
    lb_chunks = [
        ch
        for did in lb_doc_ids
        for ch in chunk_document_char_spans(did, lb["corpus_texts"][did], chunk_chars=4096, overlap_chars=0)
    ]
    meta["legalbench_rag_4k"] = {"eval_type": "legalbench", "queries": lb["queries"], "chunks": lb_chunks}

    le2w = load_longembed_subset("2wikimqa", local_files_only=True)
    qids_all = sorted(
        [q for q, rels in le2w["qrels"].items() if any(float(v) > 0 for v in rels.values())],
        key=lambda q: _sha256_rank("fs_abhs_2wikimqa_150", q),
    )
    sel_qids = sorted(qids_all[:150])
    sel_dids_set: set[str] = set()
    for q in sel_qids:
        for d, sc in le2w["qrels"][q].items():
            if float(sc) > 0 and d in le2w["corpus"]:
                sel_dids_set.add(d)
    if len(sel_dids_set) < 150:
        rem = sorted(
            [d for d in le2w["corpus"] if d not in sel_dids_set],
            key=lambda d: _sha256_rank("fs_abhs_2wikimqa_extra", d),
        )
        for d in rem[: 150 - len(sel_dids_set)]:
            sel_dids_set.add(d)
    sel_dids = sorted(sel_dids_set)
    meta["longembed_2wikimqa"] = {
        "eval_type": "beir",
        "qids": sel_qids,
        "dids": sel_dids,
        "qrels": {q: le2w["qrels"][q] for q in sel_qids},
    }
    return meta


def evaluate_vpack_only(
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
    suite_meta: dict[str, Any],
    r_full_per_query: list[float],
    *,
    use_metal: bool,
    n_boot: int,
) -> dict[str, Any]:
    """Run all 4 real production `.vpack v3` codecs (5 modes) in one clean pass.

    Zero-norm vectors (e.g. empty-string documents under FastPplx on NanoFiQA2018/NanoSCIDOCS)
    are compacted out before building the unit-sphere Sabin-Gray `.vpack v3` index so they
    cannot bias `mu` or receive phantom `+0.5*(1 - ||d||^2) = +0.50` scores; empty docs score
    exact `0.0` matching FP32 MaxSim.
    """
    Q32 = np.ascontiguousarray(q_vecs, dtype=np.float32)
    D32 = np.ascontiguousarray(d_vecs, dtype=np.float32)
    qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
    do = np.ascontiguousarray(d_offsets, dtype=np.int64)
    n_docs = len(do) - 1
    total_dvecs, dim = int(D32.shape[0]), int(D32.shape[1])
    fp16_full_bytes = total_dvecs * dim * 2 + (n_docs + 1) * 4
    int8_full_bytes = total_dvecs * (dim + 2) + (n_docs + 1) * 4

    d_norms = np.linalg.norm(D32, axis=1)
    zero_mask = d_norms < 1e-6
    n_zero_vecs = int(np.sum(zero_mask))
    if n_zero_vecs > 0:
        keep_mask = ~zero_mask
        D_build = np.ascontiguousarray(D32[keep_mask], dtype=np.float32)
        prefix = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(keep_mask, dtype=np.int64)])
        do_build = prefix[do]
    else:
        D_build = D32
        do_build = do
    do_build_i32 = do_build.astype(np.int32)
    n_empty_docs = int(np.sum(np.diff(do_build) == 0))

    def _eval(sc: np.ndarray) -> dict[str, Any]:
        if suite_meta["eval_type"] == "legalbench":
            return eval_legalbench(sc, suite_meta["queries"], suite_meta["chunks"])
        return eval_beir(sc, suite_meta["qids"], suite_meta["dids"], suite_meta["qrels"])

    vpack_res: dict[str, Any] = {}
    for codec_name in ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"):
        t0 = time.perf_counter()
        idx = CompressedVPackIndex.build(
            D_build,
            codec=codec_name,
            doc_offsets=do_build_i32,
            include_rerank_fp16=False,
            l5_encoder="B2_4x2",
            use_metal=use_metal,
        )
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hot_b = int(idx.nbytes)
        file_b = _measure_serialized_vpack_bytes(idx)

        modes = [("vpack_gw1b_1bQ", 1), ("vpack_gw1b_4bQ", 4)] if codec_name == "gw1b_fwht" else [(f"vpack_{codec_name}", 4)]
        for label, qbits in modes:
            ts = time.perf_counter()
            sc_v = score_vpack_multitok(idx, Q32, qo, do_build, query_bits=qbits, use_metal=use_metal)
            score_ms = round((time.perf_counter() - ts) * 1000.0, 2)
            rv = _eval(sc_v)
            vs_full = paired_bootstrap_pp(rv["per_query_ndcg"], r_full_per_query, n_boot=n_boot)
            vpack_res[label] = {
                "codec": codec_name,
                "n_zero_norm_vecs_compacted": n_zero_vecs,
                "n_empty_docs": n_empty_docs,
                "hot_nbytes": hot_b,
                "vpack_file_nbytes": file_b,
                "bytes_per_doc_hot": round(hot_b / float(n_docs), 2),
                "comp_vs_fp16_hot": round(fp16_full_bytes / float(hot_b), 4),
                "comp_vs_int8_hot": round(int8_full_bytes / float(hot_b), 4),
                "build_ms": build_ms,
                "score_ms": score_ms,
                "ndcg@10": round(rv["ndcg@10"], 6),
                "recall@10": round(rv["recall@10"], 6),
                "recall@100": round(rv["recall@100"], 6),
                "vs_full_ndcg": vs_full,
                "per_query_ndcg": [round(x, 6) for x in rv["per_query_ndcg"]],
            }
        idx.release_views()
        del idx
    gc.collect()
    return vpack_res


def evaluate_muvera_suite_bundle(
    Q32: np.ndarray,
    qo: np.ndarray,
    D32: np.ndarray,
    do: np.ndarray,
    suite_meta: dict[str, Any],
    r_full_per_query: list[float],
    *,
    n_boot: int,
) -> dict[str, Any]:
    """Evaluate all MUVERA budgets across canonical raw MIPS + zero-extra-byte l2doc & l2bucket cone ablations."""
    n_docs = len(do) - 1
    total_dvecs, dim = int(D32.shape[0]), int(D32.shape[1])
    fp16_full_bytes = total_dvecs * dim * 2 + (n_docs + 1) * 4

    def _eval(sc: np.ndarray) -> dict[str, Any]:
        if suite_meta["eval_type"] == "legalbench":
            return eval_legalbench(sc, suite_meta["queries"], suite_meta["chunks"])
        return eval_beir(sc, suite_meta["qids"], suite_meta["dids"], suite_meta["qrels"])

    if dim == 128:
        muvera_cfgs = [
            ("M1_muvera_1024", 8, 3, 16),   # 8*8*16 = 1024D FP16 (2048 B/doc ~ 16x for n_d=128)
            ("M2_muvera_2048", 16, 3, 16),  # 16*8*16 = 2048D FP16 (4096 B/doc ~ 8x)
            ("M3_muvera_4096", 16, 4, 16),  # 16*16*16 = 4096D FP16 (8192 B/doc ~ 4x, canonical MUVERA!)
        ]
    else:
        muvera_cfgs = [
            ("M1_muvera_1D", 2, 2, dim // 8),
            ("M2_muvera_2D", 4, 2, dim // 8),
            ("M3_muvera_4D", 4, 2, dim // 4),
        ]

    muvera_res: dict[str, Any] = {}
    for mname, n_reps, k_sim, d_proj in muvera_cfgs:
        variants, m_b, _m_ms = evaluate_muvera_multitok_variants(
            Q32, qo, D32, do, num_reps=n_reps, k_sim=k_sim, d_proj=d_proj, center_simhash=True
        )
        d_fde = n_reps * (1 << k_sim) * d_proj
        for v_key, suffix in (("raw", ""), ("l2doc", "_l2doc"), ("l2bucket", "_l2bucket")):
            r_m = _eval(variants[v_key])
            muvera_res[f"{mname}{suffix}"] = {
                "variant": v_key,
                "d_fde": d_fde,
                "k_eff": round(float(d_fde) / float(dim), 4),
                "bytes_per_doc_fp16": round(m_b / float(n_docs), 2),
                "comp_vs_fp16": round(fp16_full_bytes / float(m_b), 4),
                "ndcg@10": round(r_m["ndcg@10"], 6),
                "recall@10": round(r_m["recall@10"], 6),
                "recall@100": round(r_m["recall@100"], 6),
                "vs_full_ndcg": paired_bootstrap_pp(r_m["per_query_ndcg"], r_full_per_query, n_boot=n_boot),
                "per_query_ndcg": [round(x, 6) for x in r_m["per_query_ndcg"]],
            }
    return muvera_res


def evaluate_encoder_suite(
    encoder_name: str,
    suite_name: str,
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
    suite_meta: dict[str, Any],
    *,
    is_token_level: bool,
    use_metal: bool,
    n_boot: int,
    n_workers: int,
    precomputed_vpack: dict[str, Any] | None = None,
    precomputed_full: dict[str, Any] | None = None,
) -> dict[str, Any]:
    Q32 = np.ascontiguousarray(q_vecs, dtype=np.float32)
    D32 = np.ascontiguousarray(d_vecs, dtype=np.float32)
    qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
    do = np.ascontiguousarray(d_offsets, dtype=np.int64)
    n_q = len(qo) - 1
    n_docs = len(do) - 1
    total_dvecs, dim = int(D32.shape[0]), int(D32.shape[1])
    counts = np.diff(do)
    n_d_mean = float(np.mean(counts))
    q_tok_mean = float(Q32.shape[0]) / max(1, n_q)

    fp16_full_bytes = total_dvecs * dim * 2 + (n_docs + 1) * 4

    def _eval(sc: np.ndarray) -> dict[str, Any]:
        if suite_meta["eval_type"] == "legalbench":
            return eval_legalbench(sc, suite_meta["queries"], suite_meta["chunks"])
        return eval_beir(sc, suite_meta["qids"], suite_meta["dids"], suite_meta["qrels"])

    # Spectral profile over up to 150 sampled docs
    rng_s = np.random.default_rng(42)
    samp = list(range(n_docs)) if n_docs <= 150 else sorted(rng_s.choice(n_docs, size=150, replace=False).tolist())
    specs = [document_spectral_profile(D32[int(do[d]) : int(do[d + 1])]) for d in samp]
    r_eff = float(np.mean([s["eff_rank_entropy"] for s in specs]))
    r_eff_pr = float(np.mean([s["eff_rank_pr"] for s in specs]))
    spectral = {
        "n_sampled_docs": len(specs),
        "mean_chord_var": round(float(np.mean([s["chord_var"] for s in specs])), 5),
        "mean_eff_rank_entropy": round(r_eff, 3),
        "mean_eff_rank_pr": round(r_eff_pr, 3),
        "mean_popoviciu_lb": {
            str(kk): round(float(np.mean([s["popoviciu_lb"][str(kk)] for s in specs])), 5)
            for kk in (1, 2, 4, 8, 16, 32)
        },
    }

    # 1. Full Exact MaxSim
    if precomputed_full is not None:
        r_full = precomputed_full
    else:
        sc_full = exact_multitok_maxsim(Q32, qo, D32, do)
        r_full = _eval(sc_full)

    # 2. All 4 Real Production `.vpack v3` Codecs (5 Modes)
    if precomputed_vpack is not None:
        vpack_res = precomputed_vpack
    else:
        vpack_res = evaluate_vpack_only(
            Q32, qo, D32, do, suite_meta, r_full["per_query_ndcg"], use_metal=use_metal, n_boot=n_boot
        )

    # 3. Single-vector Mean Pooling (k=1)
    c_mean, off_mean, ms_mean = build_corpus_coreset_proportional(D32, do, coreset_mean_pool, fixed_k=1, n_workers=n_workers)
    r_mean = _eval(exact_multitok_maxsim(Q32, qo, c_mean, off_mean))
    mean_b = int(c_mean.shape[0]) * dim * 2 + (n_docs + 1) * 4
    mean_entry = {
        "stored_vecs": int(c_mean.shape[0]),
        "bytes_per_doc_fp16": round(mean_b / float(n_docs), 2),
        "comp_vs_fp16": round(fp16_full_bytes / float(mean_b), 4),
        "ndcg@10": round(r_mean["ndcg@10"], 6),
        "recall@10": round(r_mean["recall@10"], 6),
        "recall@100": round(r_mean["recall@100"], 6),
        "vs_full_ndcg": paired_bootstrap_pp(r_mean["per_query_ndcg"], r_full["per_query_ndcg"], n_boot=n_boot),
        "per_query_ndcg": [round(x, 6) for x in r_mean["per_query_ndcg"]],
    }

    # 4. Cardinality Thinning (Coresets + Hierarchical Token Pooling)
    # Token-level ColBERT/ModernColBERT: proportional pool factors p in {16, 8, 6, 4} (matching gw1b, e8_2b, l5_r4, 4x!)
    # Sub-chunk FastPplx/EmbGemma-2: fixed k in {2, 3, 4} (or pool factors on long suites)
    thinning_res: dict[str, dict[str, Any]] = {}
    if is_token_level:
        regimes = [(f"p{p}", p, None) for p in (16, 8, 6, 4)]
    else:
        if n_d_mean >= 14.0:
            regimes = [("k2", None, 2), ("k4", None, 4), ("k6", None, 6)]
        else:
            regimes = [("k2", None, 2), ("k3", None, 3)]

    all_thin_built, total_thin_ms = build_all_thinning_regimes_parallel(
        D32, do, regimes, n_workers=n_workers
    )
    for rlabel, _p_fac, _fix_k in regimes:
        thinning_res[rlabel] = {}
        for mname in CORESET_METHODS:
            c_v, c_o = all_thin_built[(rlabel, mname)]
            r_m = _eval(exact_multitok_maxsim(Q32, qo, c_v, c_o))
            b_fp16 = int(c_v.shape[0]) * dim * 2 + (n_docs + 1) * 4
            thinning_res[rlabel][mname] = {
                "stored_vecs": int(c_v.shape[0]),
                "k_eff": round(float(c_v.shape[0]) / float(n_docs), 4),
                "bytes_per_doc_fp16": round(b_fp16 / float(n_docs), 2),
                "comp_vs_fp16": round(fp16_full_bytes / float(b_fp16), 4),
                "build_ms_all_regimes_total": round(total_thin_ms, 2),
                "ndcg@10": round(r_m["ndcg@10"], 6),
                "recall@10": round(r_m["recall@10"], 6),
                "recall@100": round(r_m["recall@100"], 6),
                "vs_full_ndcg": paired_bootstrap_pp(r_m["per_query_ndcg"], r_full["per_query_ndcg"], n_boot=n_boot),
                "per_query_ndcg": [round(x, 6) for x in r_m["per_query_ndcg"]],
            }
    del all_thin_built

    # 5. MUVERA FDE Baselines (canonical raw MIPS + zero-extra-byte l2doc & l2bucket cone ablations!)
    muvera_res = evaluate_muvera_suite_bundle(
        Q32, qo, D32, do, suite_meta, r_full["per_query_ndcg"], n_boot=n_boot
    )
    cone_stats = compute_cone_stats(Q32, D32)

    # Compact console line
    e8 = vpack_res["vpack_e8_2b"]
    l5 = vpack_res["vpack_l5_r4"]
    gw4 = vpack_res["vpack_gw1b_4bQ"]
    pq = vpack_res["vpack_pq4d_c16"]
    k_key = "p8" if is_token_level else ("k4" if "k4" in thinning_res else "k2")
    km_cmp = thinning_res[k_key]["B_kmeans_sph"]
    hw_cmp = thinning_res[k_key]["H1_hier_pool_ward"]
    m3_base = "M3_muvera_4096" if dim == 128 else "M3_muvera_4D"
    m3 = muvera_res[m3_base]
    m3_b = muvera_res[f"{m3_base}_l2bucket"]
    print(
        f"  [{encoder_name:13s}] {suite_name:18s} (n_d={n_d_mean:5.1f}, r_eff={r_eff:5.2f}, ||mu||={cone_stats['mu_d_norm']:.2f}) | "
        f"Full={r_full['ndcg@10']:.4f} | gw4={gw4['ndcg@10']:.4f} pq={pq['ndcg@10']:.4f} "
        f"e8={e8['ndcg@10']:.4f} ({e8['vs_full_ndcg']['delta_pp']:+.2f}) l5={l5['ndcg@10']:.4f} ({l5['vs_full_ndcg']['delta_pp']:+.2f}) | "
        f"{k_key} km={km_cmp['ndcg@10']:.4f} ward={hw_cmp['ndcg@10']:.4f} | "
        f"M3={m3['ndcg@10']:.4f}/l2b={m3_b['ndcg@10']:.4f} (R@100={m3_b['recall@100']:.3f})",
        flush=True,
    )

    return {
        "encoder": encoder_name,
        "suite": suite_name,
        "dim": dim,
        "n_queries": int(r_full["n_queries"]),
        "n_docs": int(n_docs),
        "total_dvecs": int(total_dvecs),
        "n_d_mean": round(n_d_mean, 3),
        "q_tok_mean": round(q_tok_mean, 2),
        "fp16_bytes_per_doc": round(fp16_full_bytes / float(n_docs), 2),
        "cone_stats": cone_stats,
        "spectral_profile": spectral,
        "full_maxsim": {
            "ndcg@10": round(r_full["ndcg@10"], 6),
            "recall@10": round(r_full["recall@10"], 6),
            "recall@100": round(r_full["recall@100"], 6),
            "per_query_ndcg": [round(x, 6) for x in r_full["per_query_ndcg"]],
        },
        "vpack_v3": vpack_res,
        "mean_pool": mean_entry,
        "thinning": thinning_res,
        "muvera": muvera_res,
    }


def _strip_per_query(entry: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky per_query_ndcg lists before writing clean summary JSON receipt."""
    out = json.loads(json.dumps(entry))
    out["full_maxsim"].pop("per_query_ndcg", None)
    out["mean_pool"].pop("per_query_ndcg", None)
    for v in out["vpack_v3"].values():
        v.pop("per_query_ndcg", None)
    for grp in out["thinning"].values():
        for v in grp.values():
            v.pop("per_query_ndcg", None)
    for v in out["muvera"].values():
        v.pop("per_query_ndcg", None)
    return out


def compute_nanobeir13_macro(enc_suites: dict[str, dict[str, Any]], *, is_token_level: bool, n_boot: int) -> dict[str, Any]:
    """Compute exact 13-task NanoBEIR-en macro means + pooled 649-query paired bootstrap CIs."""
    nb_list = [enc_suites[s] for s in NANOBEIR_13 if s in enc_suites]
    assert len(nb_list) == 13, f"Expected 13 NanoBEIR suites, got {len(nb_list)}"

    full_macro = float(np.mean([x["full_maxsim"]["ndcg@10"] for x in nb_list]))
    full_pooled = [v for x in nb_list for v in x["full_maxsim"]["per_query_ndcg"]]
    mean_nd = float(np.mean([x["n_d_mean"] for x in nb_list]))
    mean_reff = float(np.mean([x["spectral_profile"]["mean_eff_rank_entropy"] for x in nb_list]))

    def _agg(getter: Any) -> dict[str, Any]:
        items = [getter(x) for x in nb_list]
        m_ndcg = float(np.mean([it["ndcg@10"] for it in items]))
        m_r10 = float(np.mean([it["recall@10"] for it in items]))
        m_r100 = float(np.mean([it["recall@100"] for it in items]))
        comp = float(np.mean([it.get("comp_vs_fp16_hot", it.get("comp_vs_fp16", 1.0)) for it in items]))
        bpd = float(np.mean([it.get("bytes_per_doc_hot", it.get("bytes_per_doc_fp16", 0.0)) for it in items]))
        pooled = [v for it in items for v in it["per_query_ndcg"]]
        bs = paired_bootstrap_pp(pooled, full_pooled, n_boot=n_boot)
        return {
            "macro_ndcg@10": round(m_ndcg, 6),
            "macro_delta_vs_full_pp": round((m_ndcg - full_macro) * 100.0, 4),
            "macro_recall@10": round(m_r10, 6),
            "macro_recall@100": round(m_r100, 6),
            "mean_comp_vs_fp16": round(comp, 4),
            "mean_bytes_per_doc": round(bpd, 2),
            "pooled_649q_bootstrap": bs,
        }

    vpack_macro = {k: _agg(lambda x, kk=k: x["vpack_v3"][kk]) for k in nb_list[0]["vpack_v3"]}
    mean_macro = _agg(lambda x: x["mean_pool"])
    muvera_macro = {k: _agg(lambda x, kk=k: x["muvera"][kk]) for k in nb_list[0]["muvera"]}

    thin_keys = sorted(set.intersection(*(set(x["thinning"].keys()) for x in nb_list)))
    thin_macro: dict[str, dict[str, Any]] = {}
    for rk in thin_keys:
        thin_macro[rk] = {m: _agg(lambda x, r=rk, mm=m: x["thinning"][r][mm]) for m in CORESET_METHODS}

    return {
        "n_tasks": 13,
        "total_queries": len(full_pooled),
        "mean_n_d": round(mean_nd, 3),
        "mean_r_eff": round(mean_reff, 3),
        "full_macro_ndcg@10": round(full_macro, 6),
        "vpack_v3": vpack_macro,
        "mean_pool": mean_macro,
        "thinning": thin_macro,
        "muvera": muvera_macro,
    }


def _run_encoder_all_suites(
    enc_name: str,
    suite_loaders: list[tuple[str, Any]],
    meta: dict[str, dict[str, Any]],
    *,
    is_token_level: bool,
    use_metal: bool,
    gpu_lock_path: str | None,
    cache_dir: Path | None,
    n_boot: int,
    n_workers: int,
) -> dict[str, dict[str, Any]]:
    """Run all suites for one encoder: Full MaxSim (CPU) -> single locked GPU burst for .vpack v3 -> CPU coresets/MUVERA."""
    # Phase A (CPU): Exact Full MaxSim reference for each suite
    full_cache = (cache_dir / f"full_{enc_name}.json") if cache_dir is not None else None
    if full_cache is not None and full_cache.exists():
        full_map = json.loads(full_cache.read_text(encoding="utf-8"))
    else:
        full_map = {}
        for sname, loader in suite_loaders:
            qv, qo, dv, do = loader()
            sc_full = exact_multitok_maxsim(qv, qo, dv, do)
            smeta = meta[sname]
            full_map[sname] = (
                eval_legalbench(sc_full, smeta["queries"], smeta["chunks"])
                if smeta["eval_type"] == "legalbench"
                else eval_beir(sc_full, smeta["qids"], smeta["dids"], smeta["qrels"])
            )
            del qv, qo, dv, do, sc_full
        gc.collect()
        if full_cache is not None:
            full_cache.write_text(json.dumps(full_map), encoding="utf-8")

    # Phase B (GPU, single short SJF-locked burst): All 4 real .vpack v3 codecs across all suites (cached immediately!)
    vpack_cache = (cache_dir / f"vpack_{enc_name}.json") if cache_dir is not None else None
    if vpack_cache is not None and vpack_cache.exists():
        vpack_map = json.loads(vpack_cache.read_text(encoding="utf-8"))
        print(f"  [{enc_name}] .vpack v3 loaded from cache", flush=True)
    else:
        vpack_map = {}
        lock_ctx = (
            gpu_queue_lock(est_sec=240.0 if is_token_level else 45.0, label=f"p7_w2a_vpack_{enc_name}", lock_path=gpu_lock_path)
            if (use_metal and gpu_lock_path)
            else nullcontext()
        )
        t_gpu = time.perf_counter()
        with lock_ctx:
            for sname, loader in suite_loaders:
                qv, qo, dv, do = loader()
                vpack_map[sname] = evaluate_vpack_only(
                    qv, qo, dv, do, meta[sname], full_map[sname]["per_query_ndcg"], use_metal=use_metal, n_boot=n_boot
                )
                del qv, qo, dv, do
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
        print(f"  [{enc_name}] .vpack v3 GPU pass finished in {time.perf_counter() - t_gpu:.1f}s (GPU lock released)", flush=True)
        gc.collect()
        if vpack_cache is not None:
            vpack_cache.write_text(json.dumps(vpack_map), encoding="utf-8")

    # Phase C (100% CPU, zero GPU held, per-suite cached): Spectral profile + Mean + Coresets + Hierarchical Pooling + MUVERA
    enc_map: dict[str, dict[str, Any]] = {}
    for sname, loader in suite_loaders:
        sc_path = (cache_dir / f"suite_{enc_name}__{sname}.json") if cache_dir is not None else None
        if sc_path is not None and sc_path.exists():
            enc_map[sname] = json.loads(sc_path.read_text(encoding="utf-8"))
            print(f"  [{enc_name:13s}] {sname:18s} [cached]", flush=True)
            continue
        qv, qo, dv, do = loader()
        enc_map[sname] = evaluate_encoder_suite(
            enc_name,
            sname,
            qv,
            qo,
            dv,
            do,
            meta[sname],
            is_token_level=is_token_level,
            use_metal=use_metal,
            n_boot=n_boot,
            n_workers=n_workers,
            precomputed_vpack=vpack_map[sname],
            precomputed_full=full_map[sname],
        )
        if sc_path is not None:
            sc_path.write_text(json.dumps(enc_map[sname]), encoding="utf-8")
        del qv, qo, dv, do
        gc.collect()
    return enc_map


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 2A 4-encoder x NanoBEIR-13 + Long suites evaluation.")
    ap.add_argument("--embs-dir", type=Path, required=True, help="Directory with Base M5 Wave 2A .npz files.")
    ap.add_argument("--e1-dir", type=Path, required=True, help="Directory with E1 emb_cache_pplx.npz & emb_cache_emb2.npz.")
    ap.add_argument("--e2-dir", type=Path, required=True, help="Directory with E2 data/*.npz.")
    ap.add_argument("--encoders", type=str, default="all", help="Comma-separated subset of colbertv2,moderncolbert,emb2,pplx or 'all'.")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional per-encoder cache dir for resumable runs.")
    ap.add_argument("--gpu-lock-path", type=str, default="", help="Optional SJF GPU lock path for the short .vpack v3 Metal pass.")
    ap.add_argument("--refresh-muvera-and-cone", action="store_true", help="Refresh MUVERA variants (+l2doc/+l2bucket) and cone_stats on cached suites without recomputing thinning.")
    ap.add_argument("--refresh-vpack-suites", type=str, default="", help="Comma-separated enc:suite pairs (e.g. pplx:NanoFiQA2018,pplx:NanoSCIDOCS) to refresh .vpack v3 in cache.")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--use-metal", choices=("auto", "true", "false"), default="auto")
    ap.add_argument("--out", type=Path, default=RECEIPTS / "wave2a_multimodel_vpack_vs_coresets.json")
    args = ap.parse_args()

    use_metal = metal_available() if args.use_metal == "auto" else (args.use_metal == "true")
    gpu_lock_path = args.gpu_lock_path.strip() or None
    refresh_vpack_set = {
        tuple(item.strip().split(":", 1))
        for item in args.refresh_vpack_suites.split(",")
        if ":" in item
    }
    embs_dir = args.embs_dir.resolve()
    e1_dir = args.e1_dir.resolve()
    e2_dir = args.e2_dir.resolve()
    all_order = ("colbertv2", "moderncolbert", "emb2", "pplx")
    selected = list(all_order) if args.encoders == "all" else [x.strip() for x in args.encoders.split(",") if x.strip()]
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== WAVE 2A 4-ENCODER ISO-BYTE EVALUATION (encoders={selected}, use_metal={use_metal}, workers={args.workers}) ===", flush=True)
    meta = load_eval_metadata()

    all_encoders_raw: dict[str, dict[str, dict[str, Any]]] = {}
    all_encoders_clean: dict[str, dict[str, Any]] = {}
    macro_summary: dict[str, Any] = {}

    def _cache_file(enc_name: str) -> Path | None:
        return (args.cache_dir / f"enc_{enc_name}.json") if args.cache_dir is not None else None

    def _run_or_load(enc_name: str, is_token_level: bool, build_loaders_fn: Any) -> None:
        cf = _cache_file(enc_name)
        need_vpack_refresh = [sn for (en, sn) in refresh_vpack_set if en == enc_name]
        if cf is not None and cf.exists() and not args.refresh_muvera_and_cone and not need_vpack_refresh:
            print(f"\n>>> Encoder: {enc_name} [loaded from cache]", flush=True)
            enc_map = json.loads(cf.read_text(encoding="utf-8"))
        elif cf is not None and cf.exists() and (args.refresh_muvera_and_cone or need_vpack_refresh):
            print(
                f"\n>>> Encoder: {enc_name} [targeted cache refresh: muvera_cone={args.refresh_muvera_and_cone}, vpack={need_vpack_refresh}]",
                flush=True,
            )
            enc_map = json.loads(cf.read_text(encoding="utf-8"))
            suite_loaders, cleanup_fn = build_loaders_fn()
            loader_by_name = dict(suite_loaders)
            try:
                # Optional targeted vpack refresh (runs cleanly without touching other cached suites!)
                if need_vpack_refresh:
                    vp_cache = args.cache_dir / f"vpack_{enc_name}.json"
                    vp_map = json.loads(vp_cache.read_text(encoding="utf-8")) if vp_cache.exists() else {}
                    for sn in sorted(need_vpack_refresh):
                        qv, qo, dv, do = loader_by_name[sn]()
                        vp_new = evaluate_vpack_only(
                            qv, qo, dv, do, meta[sn], enc_map[sn]["full_maxsim"]["per_query_ndcg"], use_metal=use_metal, n_boot=args.n_boot
                        )
                        enc_map[sn]["vpack_v3"] = vp_new
                        vp_map[sn] = vp_new
                        e8_n = vp_new["vpack_e8_2b"]
                        l5_n = vp_new["vpack_l5_r4"]
                        print(
                            f"    [vpack refreshed] {enc_name}:{sn} (zero_compacted={e8_n['n_zero_norm_vecs_compacted']}) "
                            f"e8={e8_n['ndcg@10']:.4f} ({e8_n['vs_full_ndcg']['delta_pp']:+.2f}pp) "
                            f"l5={l5_n['ndcg@10']:.4f} ({l5_n['vs_full_ndcg']['delta_pp']:+.2f}pp)",
                            flush=True,
                        )
                    vp_cache.write_text(json.dumps(vp_map), encoding="utf-8")

                # Fast CPU MUVERA (+l2doc/+l2bucket) + cone_stats refresh across all suites
                if args.refresh_muvera_and_cone:
                    for sn, loader in suite_loaders:
                        qv, qo, dv, do = loader()
                        Q32 = np.ascontiguousarray(qv, dtype=np.float32)
                        D32 = np.ascontiguousarray(dv, dtype=np.float32)
                        qo64 = np.ascontiguousarray(qo, dtype=np.int64)
                        do64 = np.ascontiguousarray(do, dtype=np.int64)
                        enc_map[sn]["cone_stats"] = compute_cone_stats(Q32, D32)
                        enc_map[sn]["muvera"] = evaluate_muvera_suite_bundle(
                            Q32, qo64, D32, do64, meta[sn], enc_map[sn]["full_maxsim"]["per_query_ndcg"], n_boot=args.n_boot
                        )
                        sc_path = args.cache_dir / f"suite_{enc_name}__{sn}.json"
                        sc_path.write_text(json.dumps(enc_map[sn]), encoding="utf-8")
                        del qv, qo, dv, do, Q32, D32
                    gc.collect()
                    print(f"    [muvera+cone refreshed] {enc_name} ({len(suite_loaders)} suites)", flush=True)
            finally:
                cleanup_fn()
            cf.write_text(json.dumps(enc_map), encoding="utf-8")
        else:
            print(f"\n>>> Encoder: {enc_name}", flush=True)
            suite_loaders, cleanup_fn = build_loaders_fn()
            try:
                enc_map = _run_encoder_all_suites(
                    enc_name,
                    suite_loaders,
                    meta,
                    is_token_level=is_token_level,
                    use_metal=use_metal,
                    gpu_lock_path=gpu_lock_path,
                    cache_dir=args.cache_dir,
                    n_boot=args.n_boot,
                    n_workers=args.workers,
                )
            finally:
                cleanup_fn()
            if cf is not None:
                cf.write_text(json.dumps(enc_map), encoding="utf-8")
        all_encoders_raw[enc_name] = enc_map
        macro_summary[enc_name] = compute_nanobeir13_macro(enc_map, is_token_level=is_token_level, n_boot=args.n_boot)
        all_encoders_clean[enc_name] = {k: _strip_per_query(v) for k, v in enc_map.items()}

    # --- 1 & 2. ColBERTv2 (D=128) & GTE-ModernColBERT-v1 (D=128) ---
    for enc_name, npz_name in [("colbertv2", "w2a_colbertv2.npz"), ("moderncolbert", "w2a_moderncolbert.npz")]:
        if enc_name not in selected:
            continue
        def _mk_colbert(p_path: Path = embs_dir / npz_name) -> tuple[list[tuple[str, Any]], Any]:
            z = np.load(p_path)
            suites = list(NANOBEIR_13) + ["legalbench_rag_4k", "longembed_2wikimqa"]
            loaders = [
                (sn, (lambda s=sn, zz=z: (zz[f"{s}__q_vecs"], zz[f"{s}__q_offsets"], zz[f"{s}__d_vecs"], zz[f"{s}__d_offsets"])))
                for sn in suites
            ]
            return loaders, z.close
        _run_or_load(enc_name, True, _mk_colbert)

    # --- 3. FastEmbeddingGemma2 (D=768, 13 NanoBEIR-en) ---
    if "emb2" in selected:
        def _mk_emb2() -> tuple[list[tuple[str, Any]], Any]:
            z_e2 = np.load(embs_dir / "w2a_emb2_nb12.npz")
            z_e1 = np.load(e1_dir / "emb_cache_emb2.npz")
            def _load(sn: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                if sn == "NanoSciFact":
                    qv, dv, do = z_e1["emb2_sf_q_vecs"], z_e1["emb2_sf_sub_vecs"], z_e1["emb2_sf_doc_offsets"]
                else:
                    qv, dv, do = z_e2[f"{sn}__q_vecs"], z_e2[f"{sn}__d_vecs"], z_e2[f"{sn}__d_offsets"]
                return qv, np.arange(qv.shape[0] + 1, dtype=np.int32), dv, do
            loaders = [(sn, (lambda s=sn: _load(s))) for sn in NANOBEIR_13]
            return loaders, (lambda: (z_e2.close(), z_e1.close()))
        _run_or_load("emb2", False, _mk_emb2)

    # --- 4. FastPplx (D=1024, 13 NanoBEIR-en + LegalBench-RAG 4K + LongEmbed 2WikiMQA) ---
    if "pplx" in selected:
        def _mk_pplx() -> tuple[list[tuple[str, Any]], Any]:
            z_p1 = np.load(embs_dir / "w2a_pplx_nb_part1.npz")
            z_p2 = np.load(embs_dir / "w2a_pplx_nb_part2.npz")
            z_e1 = np.load(e1_dir / "emb_cache_pplx.npz")
            z_lb = np.load(e2_dir / "data" / "legalbench_rag_t1.npz")
            z_2w = np.load(e2_dir / "data" / "longembed_2wikimqa.npz")
            def _load(sn: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                if sn == "NanoSciFact":
                    qv, dv, do = z_e1["sf_q_vecs"], z_e1["sf_sub_vecs"], z_e1["sf_doc_offsets"]
                elif sn == "legalbench_rag_4k":
                    qv, dv, do = z_lb["query_vecs"], z_lb["sub_vecs"], z_lb["doc_offsets"]
                elif sn == "longembed_2wikimqa":
                    qv, dv, do = z_2w["query_vecs"], z_2w["sub_vecs"], z_2w["doc_offsets"]
                elif f"{sn}__q_vecs" in z_p1.files:
                    qv, dv, do = z_p1[f"{sn}__q_vecs"], z_p1[f"{sn}__d_vecs"], z_p1[f"{sn}__d_offsets"]
                else:
                    qv, dv, do = z_p2[f"{sn}__q_vecs"], z_p2[f"{sn}__d_vecs"], z_p2[f"{sn}__d_offsets"]
                return qv, np.arange(qv.shape[0] + 1, dtype=np.int32), dv, do
            suites = list(NANOBEIR_13) + ["legalbench_rag_4k", "longembed_2wikimqa"]
            loaders = [(sn, (lambda s=sn: _load(s))) for sn in suites]
            return loaders, (lambda: (z_p1.close(), z_p2.close(), z_e1.close(), z_lb.close(), z_2w.close()))
        _run_or_load("pplx", False, _mk_pplx)

    if set(selected) != set(all_order):
        print(f"\nPartial run completed for {selected} in {time.perf_counter() - t0:.1f}s (cached; skipping final merged receipt).", flush=True)
        return 0

    # Include Base M5 extraction telemetry receipts (recursively sanitized, zero absolute paths!)
    def _sanitize_obj(val: Any) -> Any:
        if isinstance(val, dict):
            return {
                k: _sanitize_obj(v)
                for k, v in val.items()
                if "path" not in k.lower() and k not in ("out_npz", "receipt_json")
            }
        if isinstance(val, list):
            return [_sanitize_obj(x) for x in val]
        _home_prefixes = ("/" + "Users/", "~" + "/")
        if isinstance(val, str) and val.startswith(_home_prefixes):
            return Path(val).name
        return val

    extraction_receipts: dict[str, Any] = {}
    for rk in [
        "sanity_colbertv2.json",
        "sanity_moderncolbert.json",
        "w2a_colbertv2_receipt.json",
        "w2a_moderncolbert_receipt.json",
        "w2a_emb2_nb12_receipt.json",
        "w2a_pplx_nb_part1_receipt.json",
        "w2a_pplx_nb_part2_receipt.json",
    ]:
        rp = embs_dir / rk
        if rp.exists():
            obj = json.loads(rp.read_text(encoding="utf-8"))
            extraction_receipts[rk.replace(".json", "")] = _sanitize_obj(obj)

    out_payload = {
        "paper": "07-bit-depth-beats-cardinality",
        "wave": "2A",
        "python": sys.version.split()[0],
        "use_metal": use_metal,
        "n_boot": int(args.n_boot),
        "scope_note": (
            "58-cell evaluation matrix: 4 encoders x 13 NanoBEIR-en tasks (52 cells) + "
            "3 encoders (colbertv2, moderncolbert, pplx) x {legalbench_rag_4k, longembed_2wikimqa} (6 cells). "
            "FastEmbeddingGemma2 (emb2, 2,048-token max context) is evaluated across all 13 NanoBEIR-en tasks here "
            "and on LegalBench-RAG 1K (818 passages) in Wave 1A (wave1a_vpack_vs_coresets.json)."
        ),
        "nanoscifact_provenance_note": (
            "FastPplx NanoSciFact in Wave 2A uses the 256-char sub-chunk cache (e1_dir/emb_cache_pplx.npz, "
            "18,012 sub-vectors, matching all 12 other NanoBEIR-en tasks and emb2's 18,012 sub-vectors, full nDCG@10=0.821245), "
            "whereas Wave 1A used the denser 128-char E2 cache (e2_dir/data/nanoscifact.npz, 35,017 sub-vectors, full nDCG@10=0.824785; "
            "delta=0.35 pp from sub-chunk granularity)."
        ),
        "vpack_zero_norm_note": (
            "Zero-norm empty-string documents (FastPplx NanoFiQA2018: 27/4,598 docs; NanoSCIDOCS: 344/2,210 docs) "
            "are compacted out prior to unit-sphere Sabin-Gray .vpack v3 indexing and scored 0.0 matching exact FP32 MaxSim, "
            "preventing phantom +0.5*(1 - ||d||^2) = +0.50 bias."
        ),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "nanobeir13_macro_summary": macro_summary,
        "encoders": all_encoders_clean,
        "extraction_receipts": extraction_receipts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {out_payload['total_wall_s']}s! Wrote artifact/receipts/{args.out.name}", flush=True)
    print("\n=== NANOBEIR-13 MACRO SUMMARY (4 ENCODERS) ===")
    for enc, ms in macro_summary.items():
        vp = ms["vpack_v3"]
        print(
            f"  {enc:13s} (n_d={ms['mean_n_d']:5.1f}, r_eff={ms['mean_r_eff']:5.2f}): Full={ms['full_macro_ndcg@10']:.4f} | "
            f"gw1b_1bQ={vp['vpack_gw1b_1bQ']['macro_ndcg@10']:.4f} gw1b_4bQ={vp['vpack_gw1b_4bQ']['macro_ndcg@10']:.4f} "
            f"pq4d={vp['vpack_pq4d_c16']['macro_ndcg@10']:.4f} e8_2b={vp['vpack_e8_2b']['macro_ndcg@10']:.4f} "
            f"l5_r4={vp['vpack_l5_r4']['macro_ndcg@10']:.4f} | Mean={ms['mean_pool']['macro_ndcg@10']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
