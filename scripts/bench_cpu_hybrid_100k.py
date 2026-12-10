#!/usr/bin/env python3
"""Standing cross-ISA 100K pure-CPU Hybrid Search benchmark & Pareto SVG renderer.

Benchmarks deterministic dense + lexical + multi-vector + hybrid retrieval across
``BM25Index``, ``CompactRetrievalIndex`` (``int8``, ``binary_int8``, & ``binary_int8`` + Stage-3 FP16
rerank), ``IVFPQ4DIndex``, ``MaxSim`` (``pq4d_c16``), and ``HybridRetrievalPipeline`` (``Q=1``, ``Q=16``)
against pure NumPy float32 exact baselines with ``0.0 GB`` GPU RAM and ZERO MLX or macOS-only
top-level imports (safe on Linux x64 CI and Apple Silicon).

Usage:
    python scripts/bench_cpu_hybrid_100k.py --cpu-backend portable_cpp --smoke
    python scripts/bench_cpu_hybrid_100k.py --n-docs 100000 --dim 1024 --json-out out.json --svg-out out.svg
"""

from __future__ import annotations

import argparse
from html import escape as _xml_escape
import inspect
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
if _FAST_SHARED_SRC.is_dir() and str(_FAST_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_FAST_SHARED_SRC))

from fast_shared import (  # noqa: E402
    BM25Index,
    CompactRetrievalIndex,
    CompressedVPackIndex,
    HybridRetrievalPipeline,
    IVFPQ4DIndex,
    cpu_kernels as ck,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_score_maxsim_fastscan,
)
from fast_shared.vpack_compressed import maxsim_aggregate_cpu, prepare_queries_cpu  # noqa: E402

SCHEMA_VERSION = 1
VALID_CPU_BACKENDS: tuple[str, ...] = ("portable_cpp", "auto", "neon", "avx2", "avx512", "all")
VALID_INDEX_MODES: tuple[str, ...] = ("int8", "binary_int8", "nf4_vqtbl", "all")
VALID_FUSION_MODES: tuple[str, ...] = ("rrf", "tmm_cc")


def _assert_zero_mlx() -> None:
    if "mlx" in sys.modules and sys.modules["mlx"] is not None:
        raise RuntimeError("bench_cpu_hybrid_100k.py must remain 100% MLX-free")


def _cpu_model_name() -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        p = Path("/proc/cpuinfo")
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return f"{platform.system()} {platform.machine()}"


def _process_rss_mb() -> float:
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            return round(rss / (1024.0 * 1024.0), 2)
        return round(rss / 1024.0, 2)
    except Exception:
        return 0.0


def supported_isa_tiers(isa: Mapping[str, Any]) -> list[str]:
    """Return host-supported CPU ISA backend names in ascending order."""
    mach = str(isa.get("machine", "")).lower()
    tiers: list[str] = ["portable_cpp"]
    if mach in ("x86_64", "amd64"):
        if isa.get("x86_avx2") and isa.get("x86_popcnt") and isa.get("x86_xcr0_avx", True):
            tiers.append("avx2")
        if (
            isa.get("x86_avx512_vnni")
            and isa.get("x86_avx512_vpopcntdq")
            and isa.get("x86_xcr0_avx512", True)
        ):
            tiers.append("avx512")
    elif mach in ("arm64", "aarch64"):
        if isa.get("arm_dotprod"):
            tiers.append("neon")
    return tiers


def resolve_target_backends(cpu_backend: str, isa: Mapping[str, Any]) -> list[str]:
    """Resolve ``--cpu-backend`` CLI choice into concrete host-valid backend names."""
    req = str(cpu_backend).strip().lower()
    if req not in VALID_CPU_BACKENDS:
        raise ValueError(f"Unsupported cpu_backend={cpu_backend!r}; expected one of {VALID_CPU_BACKENDS}")
    avail = supported_isa_tiers(isa)
    if req == "all":
        return list(avail)
    if req == "auto":
        return [avail[-1]]
    if req not in avail:
        raise ValueError(
            f"Requested cpu_backend={req!r} is not supported on host "
            f"{isa.get('system')} {isa.get('machine')} (available: {avail})"
        )
    return [req]


def _make_deterministic_corpus(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 16,
    n_topics: int = 128,
    seed: int = 202604,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Build deterministic clustered unit embeddings and topic-aligned lexical documents."""
    rng = np.random.default_rng(seed)
    eff_topics = max(8, min(int(n_topics), max(8, int(n_docs) // 8)))
    inv_sq = np.float32(1.0 / math.sqrt(float(dim)))

    # Anisotropic topic + hierarchical subtopic clusters with clear nearest-neighbor structure
    # so 100K x 1024D embeddings mirror real retrieval corpora rather than ~781 equidistant docs/topic.
    cone = rng.standard_normal((1, dim)).astype(np.float32) * inv_sq
    centers = rng.standard_normal((eff_topics, dim)).astype(np.float32) * inv_sq + np.float32(0.25) * cone
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    n_subtopics = 16
    sub_centers = rng.standard_normal((eff_topics, n_subtopics, dim)).astype(np.float32) * inv_sq
    proj = np.sum(sub_centers * centers[:, None, :], axis=2, keepdims=True)
    sub_centers = sub_centers - proj * centers[:, None, :]
    sub_centers /= np.maximum(np.linalg.norm(sub_centers, axis=2, keepdims=True), 1e-8)

    doc_topics = rng.integers(0, eff_topics, size=n_docs)
    doc_subtopics = rng.integers(0, n_subtopics, size=n_docs)
    docs_vec = (
        centers[doc_topics]
        + np.float32(0.45) * sub_centers[doc_topics, doc_subtopics]
        + np.float32(0.18) * inv_sq * rng.standard_normal((n_docs, dim)).astype(np.float32)
    )
    docs_vec /= np.maximum(np.linalg.norm(docs_vec, axis=1, keepdims=True), 1e-8)

    q_topics = rng.integers(0, eff_topics, size=n_queries)
    q_subtopics = rng.integers(0, n_subtopics, size=n_queries)
    q_vec = (
        centers[q_topics]
        + np.float32(0.45) * sub_centers[q_topics, q_subtopics]
        + np.float32(0.18) * inv_sq * rng.standard_normal((n_queries, dim)).astype(np.float32)
    )
    q_vec /= np.maximum(np.linalg.norm(q_vec, axis=1, keepdims=True), 1e-8)

    # Topic-aligned lexical passages with varied length and term-frequency structure
    # so BM25 rankings are realistic without artificial multi-way exact score ties.
    domains = (
        "silicon",
        "kernel",
        "quantization",
        "retrieval",
        "latency",
        "memory",
        "compiler",
        "vector",
        "index",
        "matrix",
        "cache",
        "pipeline",
        "storage",
        "tensor",
        "fusion",
        "throughput",
    )
    fillers = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "kappa")
    doc_texts: list[str] = []
    for i in range(n_docs):
        t_id = int(doc_topics[i])
        s_id = int(doc_subtopics[i])
        d0 = domains[t_id % len(domains)]
        d1 = domains[(t_id + s_id) % len(domains)]
        # Vary document length deterministically (5..14 tokens) and repeat primary topic token
        # selectively so BM25 term-frequency + length normalization produces sharp top-k rankings.
        tf_boost = 1 + (i % 3)
        pad_n = (i * 7 + s_id) % len(fillers)
        pad_toks = " ".join(fillers[(pad_n + p) % len(fillers)] for p in range(1 + (i % 5)))
        topic_rep = " ".join([f"topic{t_id}"] * tf_boost)
        doc_texts.append(f"{topic_rep} sub{s_id} {d0} {d1} {pad_toks} shard{int(i % 64)} rec{i}")
    q_texts = [
        (
            f"topic{int(q_topics[j])} sub{int(q_subtopics[j])} "
            f"{domains[int(q_topics[j]) % len(domains)]} "
            f"{domains[(int(q_topics[j]) + int(q_subtopics[j])) % len(domains)]} "
            f"{fillers[int(q_subtopics[j]) % len(fillers)]}"
        )
        for j in range(n_queries)
    ]
    return (
        np.ascontiguousarray(docs_vec, dtype=np.float32),
        np.ascontiguousarray(q_vec, dtype=np.float32),
        doc_texts,
        q_texts,
    )


def _measure_latencies_ms_per_q(
    fn: Callable[[], Any],
    n_queries: int,
    *,
    warmup: int = 1,
    repeats: int = 5,
) -> tuple[float, float, float]:
    """Return ``(p50_ms_per_q, p99_ms_per_q, qps)`` across timed repeats."""
    for _ in range(max(0, int(warmup))):
        fn()
    samples: list[float] = []
    denom = float(max(1, int(n_queries)))
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        fn()
        samples.append(((time.perf_counter() - t0) * 1000.0) / denom)
    arr = np.asarray(samples, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p99 = float(np.percentile(arr, 99))
    qps = (1000.0 / p50) if p50 > 0.0 else 0.0
    return round(p50, 4), round(p99, 4), round(qps, 2)


def _recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int = 10) -> float:
    pred = np.asarray(pred_ids)
    gt = np.asarray(gt_ids)
    if pred.ndim == 1:
        pred = pred[None, :]
    if gt.ndim == 1:
        gt = gt[None, :]
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(f"pred_ids query count {pred.shape[0]} != gt_ids query count {gt.shape[0]}")
    eff_k = min(int(k), pred.shape[1], gt.shape[1])
    if eff_k <= 0 or gt.shape[0] == 0:
        return 0.0
    hits: list[float] = []
    for i in range(gt.shape[0]):
        pred_valid = {int(x) for x in pred[i, :eff_k].tolist() if int(x) >= 0}
        gt_valid = {int(x) for x in gt[i, :eff_k].tolist() if int(x) >= 0}
        if not gt_valid:
            hits.append(1.0 if not pred_valid else 0.0)
        else:
            hits.append(len(pred_valid & gt_valid) / float(len(gt_valid)))
    return round(float(np.mean(hits)), 4)


def _numpy_exact_topk(docs: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy float32 dense inner-product top-k."""
    sims = queries @ docs.T
    eff_k = min(int(k), int(docs.shape[0]))
    q_n = int(queries.shape[0])
    ids = np.empty((q_n, eff_k), dtype=np.int32)
    scores = np.empty((q_n, eff_k), dtype=np.float32)
    for i in range(q_n):
        row = sims[i]
        if eff_k < row.size:
            part = np.argpartition(-row, eff_k - 1)[:eff_k]
            order = part[np.argsort(-row[part], kind="stable")]
        else:
            order = np.argsort(-row, kind="stable")[:eff_k]
        ids[i] = order.astype(np.int32)
        scores[i] = row[order].astype(np.float32)
    return ids, scores


def _numpy_exact_filtered_topk(
    docs: np.ndarray,
    queries: np.ndarray,
    allow_mask: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy float32 filtered dense inner-product top-k (disallowed docs masked to -inf)."""
    mask = np.asarray(allow_mask, dtype=bool)
    n_allowed = int(np.count_nonzero(mask))
    eff_k = min(int(k), n_allowed)
    q_n = int(queries.shape[0])
    ids = np.full((q_n, int(k)), -1, dtype=np.int32)
    scores = np.full((q_n, int(k)), -1e30, dtype=np.float32)
    if eff_k <= 0 or q_n == 0:
        return ids, scores
    sims = queries @ docs.T
    sims[:, ~mask] = -np.inf
    for i in range(q_n):
        row = sims[i]
        if eff_k < row.size:
            part = np.argpartition(-row, eff_k - 1)[:eff_k]
            order = part[np.argsort(-row[part], kind="stable")]
        else:
            order = np.argsort(-row, kind="stable")[:eff_k]
        ids[i, :eff_k] = order.astype(np.int32)
        scores[i, :eff_k] = row[order].astype(np.float32)
    return ids, scores


def _numpy_exact_hybrid_topk(
    docs: np.ndarray,
    queries_vec: np.ndarray,
    bm25_numpy: BM25Index,
    queries_txt: Sequence[str],
    *,
    k: int = 10,
    dense_top_k: int = 100,
    bm25_top_k: int = 100,
    rrf_k: float = 60.0,
    dense_weight: float = 1.0,
    bm25_weight: float = 0.25,
    fusion_mode: str = "tmm_cc",
) -> np.ndarray:
    """Exact NumPy float32 dense + NumPy BM25 hybrid reference top-k."""
    d_ids, d_sc = _numpy_exact_topk(docs, queries_vec, min(dense_top_k, docs.shape[0]))
    b_ids, b_sc = bm25_numpy.search(list(queries_txt), k=min(bm25_top_k, docs.shape[0]))
    q_n = len(queries_txt)
    eff_k = min(int(k), int(docs.shape[0]))
    out = np.empty((q_n, eff_k), dtype=np.int32)
    for qi in range(q_n):
        fused: dict[int, float] = {}
        if fusion_mode == "tmm_cc":
            d_vals = d_sc[qi]
            d_min, d_max = float(np.min(d_vals)), float(np.max(d_vals))
            d_span = max(d_max - d_min, 1e-8)
            for idx_d, sc_d in zip(d_ids[qi].tolist(), d_vals.tolist()):
                if idx_d >= 0:
                    fused[idx_d] = fused.get(idx_d, 0.0) + dense_weight * ((sc_d - d_min) / d_span)
            b_vals = b_sc[qi]
            b_max = float(np.max(b_vals)) if b_vals.size else 0.0
            b_span = max(b_max, 1e-8)
            for idx_b, sc_b in zip(b_ids[qi].tolist(), b_vals.tolist()):
                if idx_b >= 0 and sc_b > 0.0:
                    fused[idx_b] = fused.get(idx_b, 0.0) + bm25_weight * (sc_b / b_span)
        else:
            for rank, idx_d in enumerate(d_ids[qi].tolist()):
                if idx_d >= 0:
                    fused[idx_d] = fused.get(idx_d, 0.0) + dense_weight / (rrf_k + float(rank + 1))
            for rank, (idx_b, sc_b) in enumerate(zip(b_ids[qi].tolist(), b_sc[qi].tolist())):
                if idx_b >= 0 and sc_b > 0.0:
                    fused[idx_b] = fused.get(idx_b, 0.0) + bm25_weight / (rrf_k + float(rank + 1))
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:eff_k]
        row = [doc_i for doc_i, _ in ranked]
        while len(row) < eff_k:
            row.append(-1)
        out[qi] = np.asarray(row, dtype=np.int32)
    return out


def _numpy_exact_maxsim_scores(
    q_toks: np.ndarray,
    tok_vecs: np.ndarray,
    n_docs: int,
    tokens_per_doc: int,
) -> np.ndarray:
    """Exact NumPy float32 ColBERT MaxSim scores per document."""
    # [n_docs, tokens_per_doc, D] @ [D, Q_tok] -> [n_docs, tokens_per_doc, Q_tok]
    reshaped = tok_vecs.reshape(n_docs, tokens_per_doc, -1)
    sims = np.einsum("ntd,qd->ntq", reshaped, q_toks, optimize=True)
    return np.max(sims, axis=1).sum(axis=1).astype(np.float32)


def run_cpu_hybrid_benchmark(
    *,
    n_docs: int = 100_000,
    dim: int = 1024,
    n_queries: int = 16,
    k: int = 10,
    index_mode: str = "all",
    fusion_mode: str = "tmm_cc",
    cpu_backend: str = "auto",
    max_threads: int = 0,
    maxsim_docs: int = 2000,
    maxsim_tokens_per_doc: int = 64,
    repeats: int = 5,
    smoke: bool = False,
    include_filtered: bool = True,
    include_vpack_v3: bool = True,
    vpack_l5_max_docs: int = 4096,
    vpack_l5_maxsim_docs: int = 512,
) -> dict[str, Any]:
    """Run the pure-CPU cross-ISA hybrid search benchmark and return a structured JSON receipt."""
    _assert_zero_mlx()
    if smoke:
        if n_docs == 100_000:
            n_docs = 2000
        if dim == 1024:
            dim = 256
        if n_queries == 16:
            n_queries = 8
        if maxsim_docs == 2000:
            maxsim_docs = 256
        if maxsim_tokens_per_doc == 64:
            maxsim_tokens_per_doc = 32
        if repeats == 5:
            repeats = 3

    if index_mode not in VALID_INDEX_MODES:
        raise ValueError(f"Unsupported index_mode={index_mode!r}; expected one of {VALID_INDEX_MODES}")
    if fusion_mode not in VALID_FUSION_MODES:
        raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected one of {VALID_FUSION_MODES}")

    isa = ck.detect_cpu_isa(refresh=True)
    backends = resolve_target_backends(cpu_backend, isa)
    eff_k = min(int(k), int(n_docs))
    q_batch = max(2, int(n_queries))
    docs_vec, q_vec, doc_texts, q_texts = _make_deterministic_corpus(
        n_docs, dim, n_queries=q_batch, seed=202604 + dim
    )
    q1_vec = q_vec[:1]
    q1_txt = q_texts[:1]
    fp32_mb = round(docs_vec.nbytes / (1024.0 * 1024.0), 2)

    # Exact NumPy ground truth for dense, BM25, and hybrid
    gt_dense_ids, _ = _numpy_exact_topk(docs_vec, q_vec, eff_k)
    np_q1_p50, np_q1_p99, np_q1_qps = _measure_latencies_ms_per_q(
        lambda: _numpy_exact_topk(docs_vec, q1_vec, eff_k), 1, warmup=1, repeats=repeats
    )
    np_qb_p50, np_qb_p99, np_qb_qps = _measure_latencies_ms_per_q(
        lambda: _numpy_exact_topk(docs_vec, q_vec, eff_k), q_batch, warmup=1, repeats=repeats
    )

    bm25_np = BM25Index(doc_texts, k1=1.5, b=0.75, cpu_backend="numpy", max_threads=max_threads)
    gt_bm25_ids, _ = bm25_np.search(q_texts, k=eff_k)
    bm25_np_q1_p50, bm25_np_q1_p99, bm25_np_q1_qps = _measure_latencies_ms_per_q(
        lambda: bm25_np.search(q1_txt, k=eff_k), 1, warmup=1, repeats=repeats
    )
    bm25_np_qb_p50, bm25_np_qb_p99, bm25_np_qb_qps = _measure_latencies_ms_per_q(
        lambda: bm25_np.search(q_texts, k=eff_k), q_batch, warmup=1, repeats=repeats
    )

    dense_top_k = min(100, n_docs)
    bm25_top_k = min(100, n_docs)
    gt_hybrid_ids = _numpy_exact_hybrid_topk(
        docs_vec,
        q_vec,
        bm25_np,
        q_texts,
        k=eff_k,
        dense_top_k=dense_top_k,
        bm25_top_k=bm25_top_k,
        fusion_mode=fusion_mode,
    )
    hyb_np_q1_p50, hyb_np_q1_p99, hyb_np_q1_qps = _measure_latencies_ms_per_q(
        lambda: _numpy_exact_hybrid_topk(
            docs_vec,
            q1_vec,
            bm25_np,
            q1_txt,
            k=eff_k,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            fusion_mode=fusion_mode,
        ),
        1,
        warmup=1,
        repeats=repeats,
    )
    hyb_np_qb_p50, hyb_np_qb_p99, hyb_np_qb_qps = _measure_latencies_ms_per_q(
        lambda: _numpy_exact_hybrid_topk(
            docs_vec,
            q_vec,
            bm25_np,
            q_texts,
            k=eff_k,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            fusion_mode=fusion_mode,
        ),
        q_batch,
        warmup=1,
        repeats=repeats,
    )

    # MaxSim deterministic multi-vector corpus (128D ColBERT tokens)
    ms_dim = 128
    ms_rng = np.random.default_rng(4242)
    ms_topics = max(16, min(64, maxsim_docs // 4))
    ms_centers = ms_rng.standard_normal((ms_topics, ms_dim)).astype(np.float32)
    ms_centers /= np.maximum(np.linalg.norm(ms_centers, axis=1, keepdims=True), 1e-8)
    doc_ms_t = ms_rng.integers(1, ms_topics, size=maxsim_docs)
    # Plant a graded set of top-relevant docs for topic 0 so MaxSim top-10 separation is realistic.
    n_planted = min(max(eff_k + 4, 14), maxsim_docs)
    doc_ms_t[:n_planted] = 0
    tok_vecs = np.empty((maxsim_docs * maxsim_tokens_per_doc, ms_dim), dtype=np.float32)
    for di in range(maxsim_docs):
        base = ms_centers[doc_ms_t[di]]
        noise_scale = np.float32(0.15 + 0.03 * di) if di < n_planted else np.float32(0.45)
        blk = base[None, :] + noise_scale * ms_rng.standard_normal((maxsim_tokens_per_doc, ms_dim)).astype(np.float32)
        blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-8)
        tok_vecs[di * maxsim_tokens_per_doc : (di + 1) * maxsim_tokens_per_doc] = blk
    doc_offsets = np.arange(maxsim_docs + 1, dtype=np.int64) * maxsim_tokens_per_doc
    q_ms_toks = ms_centers[0][None, :] + np.float32(0.18) * ms_rng.standard_normal((32, ms_dim)).astype(np.float32)
    q_ms_toks /= np.maximum(np.linalg.norm(q_ms_toks, axis=1, keepdims=True), 1e-8)

    gt_ms_scores = _numpy_exact_maxsim_scores(q_ms_toks, tok_vecs, maxsim_docs, maxsim_tokens_per_doc)
    gt_ms_topk = np.argsort(-gt_ms_scores, kind="stable")[:eff_k].astype(np.int32)[None, :]
    ms_np_p50, ms_np_p99, ms_np_qps = _measure_latencies_ms_per_q(
        lambda: _numpy_exact_maxsim_scores(q_ms_toks, tok_vecs, maxsim_docs, maxsim_tokens_per_doc),
        1,
        warmup=1,
        repeats=repeats,
    )
    vp_ms = CompressedVPackIndex.build(
        tok_vecs,
        codec="pq4d_c16",
        doc_offsets=doc_offsets,
        include_rerank_fp16=False,
        pq_iters=8,
        use_metal=False,
    )
    packed_ms = pack_pq4d_c16_fastscan_blocks(vp_ms.codes_u32)
    q_ms_rot, _, _, q_ms_const = prepare_queries_cpu(q_ms_toks, vp_ms.mu_f32, vp_ms._r1_f32, vp_ms._r2_f32)
    ms_pq_mb = round(packed_ms.nbytes / (1024.0 * 1024.0), 2)
    ms_fp32_mb = round(tok_vecs.nbytes / (1024.0 * 1024.0), 2)

    results: list[dict[str, Any]] = []

    def _add_row(
        *,
        operation: str,
        family: str,
        backend: str,
        batch_q: int,
        recall_at_10: float,
        p50_ms: float,
        p99_ms: float,
        qps: float,
        baseline_p50_ms: float,
        index_mb: float,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        speedup = round(baseline_p50_ms / p50_ms, 3) if (baseline_p50_ms > 0.0 and p50_ms > 0.0) else 1.0
        row: dict[str, Any] = {
            "operation": operation,
            "family": family,
            "backend": backend,
            "batch_q": int(batch_q),
            "recall_at_10": round(float(recall_at_10), 4),
            "p50_ms_per_q": round(float(p50_ms), 4),
            "p99_ms_per_q": round(float(p99_ms), 4),
            "qps": round(float(qps), 2),
            "speedup_vs_numpy_x": speedup,
            "index_mb": round(float(index_mb), 2),
            "gpu_ram_gb": 0.0,
            "cpu_rss_mb": _process_rss_mb(),
        }
        if extra:
            row.update(dict(extra))
        results.append(row)

    # Filtered 50% selectivity exact NumPy baseline (contiguous 64-doc shards -> ~50% selectivity)
    allow_mask_50: np.ndarray | None = None
    actual_selectivity_50: float = 0.0
    gt_filt_ids: np.ndarray | None = None
    np_filt_q1_p50 = np_filt_q1_p99 = np_filt_q1_qps = 0.0
    np_filt_qb_p50 = np_filt_qb_p99 = np_filt_qb_qps = 0.0
    if include_filtered and n_docs >= 2:
        if n_docs >= 128:
            allow_mask_50 = ((np.arange(n_docs) // 64) % 2) == 0
        else:
            allow_mask_50 = (np.arange(n_docs) % 2) == 0
        actual_selectivity_50 = round(float(np.mean(allow_mask_50)), 4)
        gt_filt_ids, _ = _numpy_exact_filtered_topk(docs_vec, q_vec, allow_mask_50, eff_k)
        np_filt_q1_p50, np_filt_q1_p99, np_filt_q1_qps = _measure_latencies_ms_per_q(
            lambda: _numpy_exact_filtered_topk(docs_vec, q1_vec, allow_mask_50, eff_k),
            1,
            warmup=1,
            repeats=repeats,
        )
        np_filt_qb_p50, np_filt_qb_p99, np_filt_qb_qps = _measure_latencies_ms_per_q(
            lambda: _numpy_exact_filtered_topk(docs_vec, q_vec, allow_mask_50, eff_k),
            q_batch,
            warmup=1,
            repeats=repeats,
        )

    # Record exact NumPy float32 baselines
    _add_row(
        operation="numpy_fp32_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=1,
        recall_at_10=1.0,
        p50_ms=np_q1_p50,
        p99_ms=np_q1_p99,
        qps=np_q1_qps,
        baseline_p50_ms=np_q1_p50,
        index_mb=fp32_mb,
    )
    _add_row(
        operation="numpy_fp32_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=q_batch,
        recall_at_10=1.0,
        p50_ms=np_qb_p50,
        p99_ms=np_qb_p99,
        qps=np_qb_qps,
        baseline_p50_ms=np_qb_p50,
        index_mb=fp32_mb,
    )
    if allow_mask_50 is not None:
        _add_row(
            operation="numpy_fp32_filtered50",
            family="numpy_baseline",
            backend="numpy",
            batch_q=1,
            recall_at_10=1.0,
            p50_ms=np_filt_q1_p50,
            p99_ms=np_filt_q1_p99,
            qps=np_filt_q1_qps,
            baseline_p50_ms=np_filt_q1_p50,
            index_mb=fp32_mb,
            extra={"selectivity": actual_selectivity_50, "filter_mode": "mask"},
        )
        _add_row(
            operation="numpy_fp32_filtered50",
            family="numpy_baseline",
            backend="numpy",
            batch_q=q_batch,
            recall_at_10=1.0,
            p50_ms=np_filt_qb_p50,
            p99_ms=np_filt_qb_p99,
            qps=np_filt_qb_qps,
            baseline_p50_ms=np_filt_qb_p50,
            index_mb=fp32_mb,
            extra={"selectivity": actual_selectivity_50, "filter_mode": "mask"},
        )
    _add_row(
        operation="numpy_bm25_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=1,
        recall_at_10=1.0,
        p50_ms=bm25_np_q1_p50,
        p99_ms=bm25_np_q1_p99,
        qps=bm25_np_q1_qps,
        baseline_p50_ms=bm25_np_q1_p50,
        index_mb=0.0,
    )
    _add_row(
        operation="numpy_hybrid_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=1,
        recall_at_10=1.0,
        p50_ms=hyb_np_q1_p50,
        p99_ms=hyb_np_q1_p99,
        qps=hyb_np_q1_qps,
        baseline_p50_ms=hyb_np_q1_p50,
        index_mb=fp32_mb,
        extra={"fusion_mode": fusion_mode},
    )
    _add_row(
        operation="numpy_hybrid_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=q_batch,
        recall_at_10=1.0,
        p50_ms=hyb_np_qb_p50,
        p99_ms=hyb_np_qb_p99,
        qps=hyb_np_qb_qps,
        baseline_p50_ms=hyb_np_qb_p50,
        index_mb=fp32_mb,
        extra={"fusion_mode": fusion_mode},
    )
    _add_row(
        operation="numpy_maxsim_exact",
        family="numpy_baseline",
        backend="numpy",
        batch_q=1,
        recall_at_10=1.0,
        p50_ms=ms_np_p50,
        p99_ms=ms_np_p99,
        qps=ms_np_qps,
        baseline_p50_ms=ms_np_p50,
        index_mb=ms_fp32_mb,
        extra={"maxsim_docs": maxsim_docs, "tokens_per_doc": maxsim_tokens_per_doc},
    )

    dense_modes: list[str] = ["int8", "binary_int8"] if index_mode == "all" else [index_mode]
    eff_nlist = min(256, max(16, n_docs // 32))
    eff_nprobe = min(eff_nlist, 16)

    for backend in backends:
        # 1. BM25Index
        bm25 = BM25Index(doc_texts, k1=1.5, b=0.75, cpu_backend=backend, max_threads=max_threads)
        b_ids, _ = bm25.search(q_texts, k=eff_k)
        bm25_r10 = _recall_at_k(b_ids, gt_bm25_ids, eff_k)
        bm_q1_p50, bm_q1_p99, bm_q1_qps = _measure_latencies_ms_per_q(
            lambda: bm25.search(q1_txt, k=eff_k), 1, warmup=1, repeats=repeats
        )
        bm_qb_p50, bm_qb_p99, bm_qb_qps = _measure_latencies_ms_per_q(
            lambda: bm25.search(q_texts, k=eff_k), q_batch, warmup=1, repeats=repeats
        )
        _add_row(
            operation="bm25_index",
            family="bm25",
            backend=backend,
            batch_q=1,
            recall_at_10=bm25_r10,
            p50_ms=bm_q1_p50,
            p99_ms=bm_q1_p99,
            qps=bm_q1_qps,
            baseline_p50_ms=bm25_np_q1_p50,
            index_mb=0.0,
            extra={"resolved_cpu_backend": bm25.resolved_cpu_backend},
        )
        _add_row(
            operation="bm25_index",
            family="bm25",
            backend=backend,
            batch_q=q_batch,
            recall_at_10=bm25_r10,
            p50_ms=bm_qb_p50,
            p99_ms=bm_qb_p99,
            qps=bm_qb_qps,
            baseline_p50_ms=bm25_np_qb_p50,
            index_mb=0.0,
            extra={"resolved_cpu_backend": bm25.resolved_cpu_backend},
        )

        # 2. CompactRetrievalIndex (int8 & binary_int8) + HybridRetrievalPipeline
        for d_mode in dense_modes:
            dense_idx = CompactRetrievalIndex(
                docs_vec,
                mode=d_mode,  # type: ignore[arg-type]
                cpu_backend=backend,
                max_threads=max_threads,
            )
            idx_mb = round(dense_idx.nbytes / (1024.0 * 1024.0), 2)

            d_ids_all, _ = dense_idx.search(q_vec, k=eff_k)
            d_r10 = _recall_at_k(d_ids_all, gt_dense_ids, eff_k)
            d_q1_p50, d_q1_p99, d_q1_qps = _measure_latencies_ms_per_q(
                lambda: dense_idx.search(q1_vec, k=eff_k), 1, warmup=1, repeats=repeats
            )
            d_qb_p50, d_qb_p99, d_qb_qps = _measure_latencies_ms_per_q(
                lambda: dense_idx.search(q_vec, k=eff_k), q_batch, warmup=1, repeats=repeats
            )
            _add_row(
                operation=f"compact_{d_mode}",
                family=f"compact_{d_mode}",
                backend=backend,
                batch_q=1,
                recall_at_10=d_r10,
                p50_ms=d_q1_p50,
                p99_ms=d_q1_p99,
                qps=d_q1_qps,
                baseline_p50_ms=np_q1_p50,
                index_mb=idx_mb,
                extra={"resolved_mode": dense_idx.mode},
            )
            _add_row(
                operation=f"compact_{d_mode}",
                family=f"compact_{d_mode}",
                backend=backend,
                batch_q=q_batch,
                recall_at_10=d_r10,
                p50_ms=d_qb_p50,
                p99_ms=d_qb_p99,
                qps=d_qb_qps,
                baseline_p50_ms=np_qb_p50,
                index_mb=idx_mb,
                extra={"resolved_mode": dense_idx.mode},
            )

            # Filtered 50% selectivity allow_bitset arm (`fs-shg1` Part A)
            if allow_mask_50 is not None and gt_filt_ids is not None and d_mode in ("int8", "binary_int8"):
                df_ids_all, _ = dense_idx.search(q_vec, k=eff_k, allow_mask=allow_mask_50)
                leaked_disallowed = int(
                    sum(
                        1
                        for row_ids in np.asarray(df_ids_all).tolist()
                        for doc_id in row_ids
                        if int(doc_id) >= 0 and not bool(allow_mask_50[int(doc_id)])
                    )
                )
                df_r10 = _recall_at_k(df_ids_all, gt_filt_ids, eff_k)
                df_q1_p50, df_q1_p99, df_q1_qps = _measure_latencies_ms_per_q(
                    lambda idx_obj=dense_idx, m=allow_mask_50: idx_obj.search(q1_vec, k=eff_k, allow_mask=m),
                    1,
                    warmup=1,
                    repeats=repeats,
                )
                df_qb_p50, df_qb_p99, df_qb_qps = _measure_latencies_ms_per_q(
                    lambda idx_obj=dense_idx, m=allow_mask_50: idx_obj.search(q_vec, k=eff_k, allow_mask=m),
                    q_batch,
                    warmup=1,
                    repeats=repeats,
                )
                _add_row(
                    operation=f"compact_{d_mode}_filtered50",
                    family="compact_filtered50",
                    backend=backend,
                    batch_q=1,
                    recall_at_10=df_r10,
                    p50_ms=df_q1_p50,
                    p99_ms=df_q1_p99,
                    qps=df_q1_qps,
                    baseline_p50_ms=np_filt_q1_p50,
                    index_mb=idx_mb,
                    extra={
                        "resolved_mode": dense_idx.mode,
                        "selectivity": actual_selectivity_50,
                        "filter_mode": "allow_bitset",
                        "leaked_disallowed": leaked_disallowed,
                    },
                )
                _add_row(
                    operation=f"compact_{d_mode}_filtered50",
                    family="compact_filtered50",
                    backend=backend,
                    batch_q=q_batch,
                    recall_at_10=df_r10,
                    p50_ms=df_qb_p50,
                    p99_ms=df_qb_p99,
                    qps=df_qb_qps,
                    baseline_p50_ms=np_filt_qb_p50,
                    index_mb=idx_mb,
                    extra={
                        "resolved_mode": dense_idx.mode,
                        "selectivity": actual_selectivity_50,
                        "filter_mode": "allow_bitset",
                        "leaked_disallowed": leaked_disallowed,
                    },
                )

            # HybridRetrievalPipeline over this CompactRetrievalIndex + BM25Index
            pipe = HybridRetrievalPipeline(
                dense_index=dense_idx,
                bm25_index=bm25,
                rrf_k=60.0,
                dense_weight=1.0,
                bm25_weight=0.25,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                fusion_mode=fusion_mode,  # type: ignore[arg-type]
            )
            h_ids_all, _ = pipe.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid")
            h_r10 = _recall_at_k(h_ids_all, gt_hybrid_ids, eff_k)
            h_q1_p50, h_q1_p99, h_q1_qps = _measure_latencies_ms_per_q(
                lambda: pipe.search(q1_txt, query_vecs=q1_vec, k=eff_k, mode="hybrid"),
                1,
                warmup=1,
                repeats=repeats,
            )
            h_qb_p50, h_qb_p99, h_qb_qps = _measure_latencies_ms_per_q(
                lambda: pipe.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid"),
                q_batch,
                warmup=1,
                repeats=repeats,
            )
            _add_row(
                operation=f"hybrid_pipeline_{d_mode}",
                family="hybrid_pipeline",
                backend=backend,
                batch_q=1,
                recall_at_10=h_r10,
                p50_ms=h_q1_p50,
                p99_ms=h_q1_p99,
                qps=h_q1_qps,
                baseline_p50_ms=hyb_np_q1_p50,
                index_mb=idx_mb,
                extra={"fusion_mode": fusion_mode},
            )
            _add_row(
                operation=f"hybrid_pipeline_{d_mode}",
                family="hybrid_pipeline",
                backend=backend,
                batch_q=q_batch,
                recall_at_10=h_r10,
                p50_ms=h_qb_p50,
                p99_ms=h_qb_p99,
                qps=h_qb_qps,
                baseline_p50_ms=hyb_np_qb_p50,
                index_mb=idx_mb,
                extra={"fusion_mode": fusion_mode},
            )

            # Opt-in Stage-3 FP16 exact rerank over CompactRetrievalIndex(binary_int8)
            if d_mode == "binary_int8":
                dense_idx_f16 = CompactRetrievalIndex(
                    docs_vec,
                    mode="binary_int8",
                    cpu_backend=backend,
                    max_threads=max_threads,
                    include_rerank_fp16=True,
                )
                f16_mb = round(dense_idx_f16.nbytes / (1024.0 * 1024.0), 2)

                f16_ids_all, _ = dense_idx_f16.search(q_vec, k=eff_k)
                f16_r10 = _recall_at_k(f16_ids_all, gt_dense_ids, eff_k)
                f16_q1_p50, f16_q1_p99, f16_q1_qps = _measure_latencies_ms_per_q(
                    lambda: dense_idx_f16.search(q1_vec, k=eff_k), 1, warmup=1, repeats=repeats
                )
                f16_qb_p50, f16_qb_p99, f16_qb_qps = _measure_latencies_ms_per_q(
                    lambda: dense_idx_f16.search(q_vec, k=eff_k), q_batch, warmup=1, repeats=repeats
                )
                _add_row(
                    operation="compact_binary_int8_fp16",
                    family="compact_binary_int8_fp16",
                    backend=backend,
                    batch_q=1,
                    recall_at_10=f16_r10,
                    p50_ms=f16_q1_p50,
                    p99_ms=f16_q1_p99,
                    qps=f16_q1_qps,
                    baseline_p50_ms=np_q1_p50,
                    index_mb=f16_mb,
                    extra={"resolved_mode": dense_idx_f16.mode, "include_rerank_fp16": True, "rerank_top_f16": 64},
                )
                _add_row(
                    operation="compact_binary_int8_fp16",
                    family="compact_binary_int8_fp16",
                    backend=backend,
                    batch_q=q_batch,
                    recall_at_10=f16_r10,
                    p50_ms=f16_qb_p50,
                    p99_ms=f16_qb_p99,
                    qps=f16_qb_qps,
                    baseline_p50_ms=np_qb_p50,
                    index_mb=f16_mb,
                    extra={"resolved_mode": dense_idx_f16.mode, "include_rerank_fp16": True, "rerank_top_f16": 64},
                )

                pipe_f16 = HybridRetrievalPipeline(
                    dense_index=dense_idx_f16,
                    bm25_index=bm25,
                    rrf_k=60.0,
                    dense_weight=1.0,
                    bm25_weight=0.25,
                    dense_top_k=dense_top_k,
                    bm25_top_k=bm25_top_k,
                    fusion_mode=fusion_mode,  # type: ignore[arg-type]
                )
                hf16_ids_all, _ = pipe_f16.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid")
                hf16_r10 = _recall_at_k(hf16_ids_all, gt_hybrid_ids, eff_k)
                hf16_q1_p50, hf16_q1_p99, hf16_q1_qps = _measure_latencies_ms_per_q(
                    lambda: pipe_f16.search(q1_txt, query_vecs=q1_vec, k=eff_k, mode="hybrid"),
                    1,
                    warmup=1,
                    repeats=repeats,
                )
                hf16_qb_p50, hf16_qb_p99, hf16_qb_qps = _measure_latencies_ms_per_q(
                    lambda: pipe_f16.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid"),
                    q_batch,
                    warmup=1,
                    repeats=repeats,
                )
                _add_row(
                    operation="hybrid_pipeline_binary_int8_fp16",
                    family="hybrid_pipeline",
                    backend=backend,
                    batch_q=1,
                    recall_at_10=hf16_r10,
                    p50_ms=hf16_q1_p50,
                    p99_ms=hf16_q1_p99,
                    qps=hf16_q1_qps,
                    baseline_p50_ms=hyb_np_q1_p50,
                    index_mb=f16_mb,
                    extra={"fusion_mode": fusion_mode, "include_rerank_fp16": True},
                )
                _add_row(
                    operation="hybrid_pipeline_binary_int8_fp16",
                    family="hybrid_pipeline",
                    backend=backend,
                    batch_q=q_batch,
                    recall_at_10=hf16_r10,
                    p50_ms=hf16_qb_p50,
                    p99_ms=hf16_qb_p99,
                    qps=hf16_qb_qps,
                    baseline_p50_ms=hyb_np_qb_p50,
                    index_mb=f16_mb,
                    extra={"fusion_mode": fusion_mode, "include_rerank_fp16": True},
                )
                del pipe_f16, dense_idx_f16

        # 3. IVFPQ4DIndex (ALWAYS close in try/finally!)
        eff_rerank_k = max(64, eff_k * 12)
        ivf = IVFPQ4DIndex.build(
            docs_vec,
            nlist=eff_nlist,
            kmeans_iters=8 if smoke else 10,
            pq_iters=8 if smoke else 10,
            include_rerank_fp16=True,
            cpu_backend=backend,
        )
        try:
            _, ivf_ids_all = ivf.search(
                q_vec,
                top_k=eff_k,
                nprobe=eff_nprobe,
                rerank_k=eff_rerank_k,
                cpu_backend=backend,
            )
            ivf_r10 = _recall_at_k(ivf_ids_all, gt_dense_ids, eff_k)
            ivf_q1_p50, ivf_q1_p99, ivf_q1_qps = _measure_latencies_ms_per_q(
                lambda: ivf.search(
                    q1_vec,
                    top_k=eff_k,
                    nprobe=eff_nprobe,
                    rerank_k=eff_rerank_k,
                    cpu_backend=backend,
                ),
                1,
                warmup=1,
                repeats=repeats,
            )
            ivf_qb_p50, ivf_qb_p99, ivf_qb_qps = _measure_latencies_ms_per_q(
                lambda: ivf.search(
                    q_vec,
                    top_k=eff_k,
                    nprobe=eff_nprobe,
                    rerank_k=eff_rerank_k,
                    cpu_backend=backend,
                ),
                q_batch,
                warmup=1,
                repeats=repeats,
            )
            ivf_bytes = 0
            for attr in ("packed_blocks", "packed_codes", "codes_u32", "centroids_f32", "rerank_fp16"):
                arr = getattr(ivf, attr, None)
                if isinstance(arr, np.ndarray):
                    ivf_bytes += int(arr.nbytes)
            ivf_mb = round(ivf_bytes / (1024.0 * 1024.0), 2)
            _add_row(
                operation="ivfpq4d",
                family="ivfpq4d",
                backend=backend,
                batch_q=1,
                recall_at_10=ivf_r10,
                p50_ms=ivf_q1_p50,
                p99_ms=ivf_q1_p99,
                qps=ivf_q1_qps,
                baseline_p50_ms=np_q1_p50,
                index_mb=ivf_mb,
                extra={"nlist": eff_nlist, "nprobe": eff_nprobe, "rerank_k": eff_rerank_k},
            )
            _add_row(
                operation="ivfpq4d",
                family="ivfpq4d",
                backend=backend,
                batch_q=q_batch,
                recall_at_10=ivf_r10,
                p50_ms=ivf_qb_p50,
                p99_ms=ivf_qb_p99,
                qps=ivf_qb_qps,
                baseline_p50_ms=np_qb_p50,
                index_mb=ivf_mb,
                extra={"nlist": eff_nlist, "nprobe": eff_nprobe, "rerank_k": eff_rerank_k},
            )

            # HybridRetrievalPipeline wrapping IVFPQ4DIndex (bounded rerank_k=max(120, dense_top_k))
            pipe_ivf = HybridRetrievalPipeline(
                dense_index=ivf,
                bm25_index=bm25,
                rrf_k=60.0,
                dense_weight=1.0,
                bm25_weight=0.25,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                dense_nprobe=eff_nprobe,
                fusion_mode=fusion_mode,  # type: ignore[arg-type]
            )
            hivf_ids_all, _ = pipe_ivf.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid")
            hivf_r10 = _recall_at_k(hivf_ids_all, gt_hybrid_ids, eff_k)
            hivf_q1_p50, hivf_q1_p99, hivf_q1_qps = _measure_latencies_ms_per_q(
                lambda: pipe_ivf.search(q1_txt, query_vecs=q1_vec, k=eff_k, mode="hybrid"),
                1,
                warmup=1,
                repeats=repeats,
            )
            hivf_qb_p50, hivf_qb_p99, hivf_qb_qps = _measure_latencies_ms_per_q(
                lambda: pipe_ivf.search(q_texts, query_vecs=q_vec, k=eff_k, mode="hybrid"),
                q_batch,
                warmup=1,
                repeats=repeats,
            )
            _add_row(
                operation="hybrid_pipeline_ivfpq4d",
                family="hybrid_pipeline",
                backend=backend,
                batch_q=1,
                recall_at_10=hivf_r10,
                p50_ms=hivf_q1_p50,
                p99_ms=hivf_q1_p99,
                qps=hivf_q1_qps,
                baseline_p50_ms=hyb_np_q1_p50,
                index_mb=ivf_mb,
                extra={
                    "fusion_mode": fusion_mode,
                    "nlist": eff_nlist,
                    "nprobe": eff_nprobe,
                    "rerank_k": max(120, dense_top_k, eff_k),
                },
            )
            _add_row(
                operation="hybrid_pipeline_ivfpq4d",
                family="hybrid_pipeline",
                backend=backend,
                batch_q=q_batch,
                recall_at_10=hivf_r10,
                p50_ms=hivf_qb_p50,
                p99_ms=hivf_qb_p99,
                qps=hivf_qb_qps,
                baseline_p50_ms=hyb_np_qb_p50,
                index_mb=ivf_mb,
                extra={
                    "fusion_mode": fusion_mode,
                    "nlist": eff_nlist,
                    "nprobe": eff_nprobe,
                    "rerank_k": max(120, dense_top_k, eff_k),
                },
            )
        finally:
            ivf.close()

        # 4. MaxSim (ColBERT pq4d_c16 fastscan)
        ms_scores_pred = pq4d_c16_score_maxsim_fastscan(
            q_ms_rot,
            q_ms_const,
            vp_ms.codebook_f32,
            packed_ms,
            doc_offsets,
            vp_ms.scale_bias_f16,
            raw_codes=vp_ms.codes_u32,
            lut_bits=6,
            polish_top_r=min(64, maxsim_docs),
            cpu_backend=backend,
        )
        ms_pred_topk = np.argsort(-np.asarray(ms_scores_pred, dtype=np.float32), kind="stable")[:eff_k].astype(np.int32)[None, :]
        ms_r10 = _recall_at_k(ms_pred_topk, gt_ms_topk, eff_k)
        ms_p50, ms_p99, ms_qps = _measure_latencies_ms_per_q(
            lambda b=backend: pq4d_c16_score_maxsim_fastscan(
                q_ms_rot,
                q_ms_const,
                vp_ms.codebook_f32,
                packed_ms,
                doc_offsets,
                vp_ms.scale_bias_f16,
                raw_codes=vp_ms.codes_u32,
                lut_bits=6,
                polish_top_r=min(64, maxsim_docs),
                cpu_backend=b,
            ),
            1,
            warmup=1,
            repeats=repeats,
        )
        _add_row(
            operation="maxsim_pq4d",
            family="maxsim",
            backend=backend,
            batch_q=1,
            recall_at_10=ms_r10,
            p50_ms=ms_p50,
            p99_ms=ms_p99,
            qps=ms_qps,
            baseline_p50_ms=ms_np_p50,
            index_mb=ms_pq_mb,
            extra={"maxsim_docs": maxsim_docs, "tokens_per_doc": maxsim_tokens_per_doc},
        )

    # 5. .vpack v3 Lattice Codecs (e8_2b & l5_r4 dg_55_75 default) — Dense & MaxSim
    vpack_v3_warnings: list[str] = []
    if include_vpack_v3:
        e8_fs_fn = getattr(ck, "e8_2b_topk_dense_fastscan", None)
        l5_fs_fn = getattr(ck, "l5_r4_topk_dense_fastscan", None)
        e8_score_fn = getattr(ck, "e8_2b_score_dense_fastscan", None)
        l5_score_fn = getattr(ck, "l5_r4_score_dense_fastscan", None)
        e8_ms_fs_fn = getattr(ck, "e8_2b_score_maxsim_fastscan", None)
        l5_ms_fs_fn = getattr(ck, "l5_r4_score_maxsim_fastscan", None)

        def _fn_accepts_kw(fn: Any, kw_name: str) -> bool:
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                return False
            return kw_name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )

        # 5A. Dense .vpack v3 (requires dim >= 128 and dim % 128 == 0)
        # Note: `prepare_queries_cpu(...)` is timed INSIDE every lambda so QPS/speedups are 100%
        # apples-to-apples with `CompactRetrievalIndex`, `IVFPQ4DIndex`, and `numpy_fp32_exact`.
        if dim >= 128 and (dim % 128 == 0):
            # e8_2b dense across full n_docs
            try:
                vp_e8 = CompressedVPackIndex.build(
                    docs_vec,
                    codec="e8_2b",
                    include_rerank_fp16=False,
                    use_metal=False,
                )
            except Exception as exc:
                vpack_v3_warnings.append(f"vpack_e8_2b_dense build failed: {type(exc).__name__}: {exc}")
                vp_e8 = None
            if vp_e8 is not None:
                e8_mb = round(
                    (vp_e8.codes_u32.nbytes + (vp_e8.scale_bias_f16.nbytes if vp_e8.scale_bias_f16 is not None else 0))
                    / (1024.0 * 1024.0),
                    2,
                )
                e8_sym = bool(getattr(vp_e8, "e8_symmetric", True))

                def _e8_dense_fastscan_query(qv: np.ndarray, b: str) -> tuple[np.ndarray, np.ndarray]:
                    q_rot, _, _, q_const = prepare_queries_cpu(qv, vp_e8.mu_f32, vp_e8._r1_f32, vp_e8._r2_f32)
                    assert callable(e8_fs_fn) and vp_e8.scale_bias_f16 is not None
                    return e8_fs_fn(
                        q_rot,
                        q_const,
                        vp_e8.codes_u32,
                        vp_e8.scale_bias_f16,
                        k=eff_k,
                        symmetric=e8_sym,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                if callable(e8_fs_fn) and vp_e8.scale_bias_f16 is not None:
                    for backend in backends:
                        e8_ids_all, _ = _e8_dense_fastscan_query(q_vec, backend)
                        e8_q1_p50, e8_q1_p99, e8_q1_qps = _measure_latencies_ms_per_q(
                            lambda b=backend: _e8_dense_fastscan_query(q1_vec, b),
                            1,
                            warmup=1,
                            repeats=repeats,
                        )
                        e8_qb_p50, e8_qb_p99, e8_qb_qps = _measure_latencies_ms_per_q(
                            lambda b=backend: _e8_dense_fastscan_query(q_vec, b),
                            q_batch,
                            warmup=1,
                            repeats=repeats,
                        )
                        e8_r10 = _recall_at_k(e8_ids_all, gt_dense_ids, eff_k)
                        _add_row(
                            operation="vpack_e8_2b_dense",
                            family="vpack_v3",
                            backend=backend,
                            batch_q=1,
                            recall_at_10=e8_r10,
                            p50_ms=e8_q1_p50,
                            p99_ms=e8_q1_p99,
                            qps=e8_q1_qps,
                            baseline_p50_ms=np_q1_p50,
                            index_mb=e8_mb,
                            extra={"codec": "e8_2b", "n_docs_scored": n_docs, "fastscan": True},
                        )
                        _add_row(
                            operation="vpack_e8_2b_dense",
                            family="vpack_v3",
                            backend=backend,
                            batch_q=q_batch,
                            recall_at_10=e8_r10,
                            p50_ms=e8_qb_p50,
                            p99_ms=e8_qb_p99,
                            qps=e8_qb_qps,
                            baseline_p50_ms=np_qb_p50,
                            index_mb=e8_mb,
                            extra={"codec": "e8_2b", "n_docs_scored": n_docs, "fastscan": True},
                        )
                else:
                    e8_ids_all, _ = vp_e8.search_dense(q_vec, k=eff_k, use_metal=False)
                    e8_q1_p50, e8_q1_p99, e8_q1_qps = _measure_latencies_ms_per_q(
                        lambda: vp_e8.search_dense(q1_vec, k=eff_k, use_metal=False),
                        1,
                        warmup=1,
                        repeats=repeats,
                    )
                    e8_qb_p50, e8_qb_p99, e8_qb_qps = _measure_latencies_ms_per_q(
                        lambda: vp_e8.search_dense(q_vec, k=eff_k, use_metal=False),
                        q_batch,
                        warmup=1,
                        repeats=repeats,
                    )
                    e8_r10 = _recall_at_k(e8_ids_all, gt_dense_ids, eff_k)
                    _add_row(
                        operation="vpack_e8_2b_dense",
                        family="vpack_v3",
                        backend="auto",
                        batch_q=1,
                        recall_at_10=e8_r10,
                        p50_ms=e8_q1_p50,
                        p99_ms=e8_q1_p99,
                        qps=e8_q1_qps,
                        baseline_p50_ms=np_q1_p50,
                        index_mb=e8_mb,
                        extra={"codec": "e8_2b", "n_docs_scored": n_docs, "fastscan": False},
                    )
                    _add_row(
                        operation="vpack_e8_2b_dense",
                        family="vpack_v3",
                        backend="auto",
                        batch_q=q_batch,
                        recall_at_10=e8_r10,
                        p50_ms=e8_qb_p50,
                        p99_ms=e8_qb_p99,
                        qps=e8_qb_qps,
                        baseline_p50_ms=np_qb_p50,
                        index_mb=e8_mb,
                        extra={"codec": "e8_2b", "n_docs_scored": n_docs, "fastscan": False},
                    )
                del vp_e8

            # l5_r4 (dg_55_75 default) dense on matched-baseline corpus slice (100% of n_docs when <= vpack_l5_max_docs)
            l5_n = n_docs if (int(vpack_l5_max_docs) <= 0 or n_docs <= int(vpack_l5_max_docs)) else int(vpack_l5_max_docs)
            docs_l5 = docs_vec if l5_n == n_docs else docs_vec[:l5_n]
            eff_l5_k = min(eff_k, l5_n)
            if l5_n == n_docs:
                gt_l5_ids = gt_dense_ids
                l5_base_q1_p50 = np_q1_p50
                l5_base_qb_p50 = np_qb_p50
            else:
                gt_l5_ids, _ = _numpy_exact_topk(docs_l5, q_vec, eff_l5_k)
                l5_base_q1_p50, _, _ = _measure_latencies_ms_per_q(
                    lambda: _numpy_exact_topk(docs_l5, q1_vec, eff_l5_k), 1, warmup=1, repeats=repeats
                )
                l5_base_qb_p50, _, _ = _measure_latencies_ms_per_q(
                    lambda: _numpy_exact_topk(docs_l5, q_vec, eff_l5_k), q_batch, warmup=1, repeats=repeats
                )
            try:
                vp_l5 = CompressedVPackIndex.build(
                    docs_l5,
                    codec="l5_r4",
                    l5_encoder="B2_1x1",
                    include_rerank_fp16=False,
                    use_metal=False,
                )
            except Exception as exc:
                vpack_v3_warnings.append(f"vpack_l5_r4_dense build failed: {type(exc).__name__}: {exc}")
                vp_l5 = None
            if vp_l5 is not None:
                l5_cm = str(getattr(vp_l5, "l5_compand_mode", "dg_55_75"))
                l5_sym = bool(getattr(vp_l5, "l5_symmetric", True))
                l5_mb = round(
                    (vp_l5.codes_u32.nbytes + (vp_l5.scale_bias_f16.nbytes if vp_l5.scale_bias_f16 is not None else 0))
                    / (1024.0 * 1024.0),
                    2,
                )

                def _l5_dense_fastscan_query(qv: np.ndarray, b: str) -> tuple[np.ndarray, np.ndarray]:
                    q_rot, _, _, q_const = prepare_queries_cpu(qv, vp_l5.mu_f32, vp_l5._r1_f32, vp_l5._r2_f32)
                    assert callable(l5_fs_fn) and vp_l5.scale_bias_f16 is not None
                    return l5_fs_fn(
                        q_rot,
                        q_const,
                        vp_l5.codes_u32,
                        vp_l5.scale_bias_f16,
                        k=eff_l5_k,
                        symmetric=l5_sym,
                        compand_mode=l5_cm,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                if callable(l5_fs_fn) and vp_l5.scale_bias_f16 is not None:
                    for backend in backends:
                        l5_ids_all, _ = _l5_dense_fastscan_query(q_vec, backend)
                        l5_q1_p50, l5_q1_p99, l5_q1_qps = _measure_latencies_ms_per_q(
                            lambda b=backend: _l5_dense_fastscan_query(q1_vec, b),
                            1,
                            warmup=1,
                            repeats=repeats,
                        )
                        l5_qb_p50, l5_qb_p99, l5_qb_qps = _measure_latencies_ms_per_q(
                            lambda b=backend: _l5_dense_fastscan_query(q_vec, b),
                            q_batch,
                            warmup=1,
                            repeats=repeats,
                        )
                        l5_r10 = _recall_at_k(l5_ids_all, gt_l5_ids, eff_l5_k)
                        _add_row(
                            operation="vpack_l5_r4_dense",
                            family="vpack_v3",
                            backend=backend,
                            batch_q=1,
                            recall_at_10=l5_r10,
                            p50_ms=l5_q1_p50,
                            p99_ms=l5_q1_p99,
                            qps=l5_q1_qps,
                            baseline_p50_ms=l5_base_q1_p50,
                            index_mb=l5_mb,
                            extra={
                                "codec": "l5_r4",
                                "l5_compand_mode": l5_cm,
                                "n_docs_scored": l5_n,
                                "fastscan": True,
                            },
                        )
                        _add_row(
                            operation="vpack_l5_r4_dense",
                            family="vpack_v3",
                            backend=backend,
                            batch_q=q_batch,
                            recall_at_10=l5_r10,
                            p50_ms=l5_qb_p50,
                            p99_ms=l5_qb_p99,
                            qps=l5_qb_qps,
                            baseline_p50_ms=l5_base_qb_p50,
                            index_mb=l5_mb,
                            extra={
                                "codec": "l5_r4",
                                "l5_compand_mode": l5_cm,
                                "n_docs_scored": l5_n,
                                "fastscan": True,
                            },
                        )
                else:
                    l5_ids_all, _ = vp_l5.search_dense(q_vec, k=eff_l5_k, use_metal=False)
                    l5_q1_p50, l5_q1_p99, l5_q1_qps = _measure_latencies_ms_per_q(
                        lambda: vp_l5.search_dense(q1_vec, k=eff_l5_k, use_metal=False),
                        1,
                        warmup=1,
                        repeats=repeats,
                    )
                    l5_qb_p50, l5_qb_p99, l5_qb_qps = _measure_latencies_ms_per_q(
                        lambda: vp_l5.search_dense(q_vec, k=eff_l5_k, use_metal=False),
                        q_batch,
                        warmup=1,
                        repeats=repeats,
                    )
                    l5_r10 = _recall_at_k(l5_ids_all, gt_l5_ids, eff_l5_k)
                    _add_row(
                        operation="vpack_l5_r4_dense",
                        family="vpack_v3",
                        backend="auto",
                        batch_q=1,
                        recall_at_10=l5_r10,
                        p50_ms=l5_q1_p50,
                        p99_ms=l5_q1_p99,
                        qps=l5_q1_qps,
                        baseline_p50_ms=l5_base_q1_p50,
                        index_mb=l5_mb,
                        extra={
                            "codec": "l5_r4",
                            "l5_compand_mode": l5_cm,
                            "n_docs_scored": l5_n,
                            "fastscan": False,
                        },
                    )
                    _add_row(
                        operation="vpack_l5_r4_dense",
                        family="vpack_v3",
                        backend="auto",
                        batch_q=q_batch,
                        recall_at_10=l5_r10,
                        p50_ms=l5_qb_p50,
                        p99_ms=l5_qb_p99,
                        qps=l5_qb_qps,
                        baseline_p50_ms=l5_base_qb_p50,
                        index_mb=l5_mb,
                        extra={
                            "codec": "l5_r4",
                            "l5_compand_mode": l5_cm,
                            "n_docs_scored": l5_n,
                            "fastscan": False,
                        },
                    )
                del vp_l5

        # 5B. MaxSim .vpack v3 (`e8_2b` & `l5_r4` dg_55_75) alongside `pq4d_c16`
        # Dispatches per-backend C++17 SIMD FastScan kernels inside `for backend in backends:`
        # (with `prepare_queries_cpu` timed inside the lambda), or falls back to a single
        # honest `backend="auto"` row without duplicating timings across backend names.
        doc_offsets_i32 = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        try:
            vp_ms_e8 = CompressedVPackIndex.build(
                tok_vecs,
                codec="e8_2b",
                doc_offsets=doc_offsets,
                include_rerank_fp16=False,
                use_metal=False,
            )
        except Exception as exc:
            vpack_v3_warnings.append(f"maxsim_e8_2b build failed: {type(exc).__name__}: {exc}")
            vp_ms_e8 = None
        if vp_ms_e8 is not None:
            ms_e8_mb = round(
                (vp_ms_e8.codes_u32.nbytes + (vp_ms_e8.scale_bias_f16.nbytes if vp_ms_e8.scale_bias_f16 is not None else 0))
                / (1024.0 * 1024.0),
                2,
            )
            ms_e8_sym = bool(getattr(vp_ms_e8, "e8_symmetric", True))
            if callable(e8_ms_fs_fn) and vp_ms_e8.scale_bias_f16 is not None:
                def _ms_e8_run(b: str) -> np.ndarray:
                    q_rot, _, _, q_const = prepare_queries_cpu(
                        q_ms_toks, vp_ms_e8.mu_f32, vp_ms_e8._r1_f32, vp_ms_e8._r2_f32
                    )
                    return e8_ms_fs_fn(
                        q_rot,
                        q_const,
                        vp_ms_e8.codes_u32,
                        scale_bias_f16=vp_ms_e8.scale_bias_f16,
                        doc_offsets=doc_offsets_i32,
                        symmetric=ms_e8_sym,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                ms_e8_backends: Sequence[str] = backends
                ms_e8_dispatch = "maxsim_fastscan"
            elif _fn_accepts_kw(vp_ms_e8.score_maxsim, "cpu_backend"):
                def _ms_e8_run(b: str) -> np.ndarray:
                    return vp_ms_e8.score_maxsim(
                        q_ms_toks,
                        doc_offsets=doc_offsets,
                        use_metal=False,
                        fastscan=True,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                ms_e8_backends = backends
                ms_e8_dispatch = "vpack_score_maxsim"
            elif callable(e8_score_fn) and vp_ms_e8.scale_bias_f16 is not None:
                def _ms_e8_run(b: str) -> np.ndarray:
                    q_rot, _, _, q_const = prepare_queries_cpu(
                        q_ms_toks, vp_ms_e8.mu_f32, vp_ms_e8._r1_f32, vp_ms_e8._r2_f32
                    )
                    tok_sc = e8_score_fn(
                        q_rot,
                        q_const,
                        vp_ms_e8.codes_u32,
                        vp_ms_e8.scale_bias_f16,
                        symmetric=ms_e8_sym,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )
                    return maxsim_aggregate_cpu(tok_sc, doc_offsets_i32)

                ms_e8_backends = backends
                ms_e8_dispatch = "dense_fastscan_maxsim"
            else:
                def _ms_e8_run(_b: str) -> np.ndarray:
                    return vp_ms_e8.score_maxsim(
                        q_ms_toks, doc_offsets=doc_offsets, use_metal=False, fastscan=True
                    )

                ms_e8_backends = ("auto",)
                ms_e8_dispatch = "vpack_score_maxsim_auto"

            for backend in ms_e8_backends:
                ms_e8_scores = _ms_e8_run(backend)
                ms_e8_topk = np.argsort(-np.asarray(ms_e8_scores, dtype=np.float32), kind="stable")[:eff_k].astype(np.int32)[None, :]
                ms_e8_r10 = _recall_at_k(ms_e8_topk, gt_ms_topk, eff_k)
                ms_e8_p50, ms_e8_p99, ms_e8_qps = _measure_latencies_ms_per_q(
                    lambda b=backend: _ms_e8_run(b),
                    1,
                    warmup=1,
                    repeats=repeats,
                )
                _add_row(
                    operation="maxsim_e8_2b",
                    family="maxsim",
                    backend=backend,
                    batch_q=1,
                    recall_at_10=ms_e8_r10,
                    p50_ms=ms_e8_p50,
                    p99_ms=ms_e8_p99,
                    qps=ms_e8_qps,
                    baseline_p50_ms=ms_np_p50,
                    index_mb=ms_e8_mb,
                    extra={
                        "codec": "e8_2b",
                        "maxsim_dispatch": ms_e8_dispatch,
                        "maxsim_docs": maxsim_docs,
                        "tokens_per_doc": maxsim_tokens_per_doc,
                    },
                )
            del vp_ms_e8

        l5_ms_n = (
            maxsim_docs
            if (int(vpack_l5_maxsim_docs) <= 0 or maxsim_docs <= int(vpack_l5_maxsim_docs))
            else int(vpack_l5_maxsim_docs)
        )
        l5_tok_vecs = tok_vecs if l5_ms_n == maxsim_docs else tok_vecs[: l5_ms_n * maxsim_tokens_per_doc]
        l5_doc_offs = doc_offsets if l5_ms_n == maxsim_docs else (np.arange(l5_ms_n + 1, dtype=np.int64) * maxsim_tokens_per_doc)
        l5_doc_offs_i32 = np.ascontiguousarray(l5_doc_offs, dtype=np.int32)
        if l5_ms_n == maxsim_docs:
            gt_ms_l5_topk = gt_ms_topk
            ms_l5_base_p50 = ms_np_p50
        else:
            gt_ms_l5_scores = _numpy_exact_maxsim_scores(q_ms_toks, l5_tok_vecs, l5_ms_n, maxsim_tokens_per_doc)
            gt_ms_l5_topk = np.argsort(-gt_ms_l5_scores, kind="stable")[: min(eff_k, l5_ms_n)].astype(np.int32)[None, :]
            ms_l5_base_p50, _, _ = _measure_latencies_ms_per_q(
                lambda: _numpy_exact_maxsim_scores(q_ms_toks, l5_tok_vecs, l5_ms_n, maxsim_tokens_per_doc),
                1,
                warmup=1,
                repeats=repeats,
            )
        try:
            vp_ms_l5 = CompressedVPackIndex.build(
                l5_tok_vecs,
                codec="l5_r4",
                l5_encoder="B2_1x1",
                doc_offsets=l5_doc_offs,
                include_rerank_fp16=False,
                use_metal=False,
            )
        except Exception as exc:
            vpack_v3_warnings.append(f"maxsim_l5_r4 build failed: {type(exc).__name__}: {exc}")
            vp_ms_l5 = None
        if vp_ms_l5 is not None:
            ms_l5_cm = str(getattr(vp_ms_l5, "l5_compand_mode", "dg_55_75"))
            ms_l5_sym = bool(getattr(vp_ms_l5, "l5_symmetric", True))
            ms_l5_mb = round(
                (vp_ms_l5.codes_u32.nbytes + (vp_ms_l5.scale_bias_f16.nbytes if vp_ms_l5.scale_bias_f16 is not None else 0))
                / (1024.0 * 1024.0),
                2,
            )
            if callable(l5_ms_fs_fn) and vp_ms_l5.scale_bias_f16 is not None:
                def _ms_l5_run(b: str) -> np.ndarray:
                    q_rot, _, _, q_const = prepare_queries_cpu(
                        q_ms_toks, vp_ms_l5.mu_f32, vp_ms_l5._r1_f32, vp_ms_l5._r2_f32
                    )
                    return l5_ms_fs_fn(
                        q_rot,
                        q_const,
                        vp_ms_l5.codes_u32,
                        scale_bias_f16=vp_ms_l5.scale_bias_f16,
                        doc_offsets=l5_doc_offs_i32,
                        symmetric=ms_l5_sym,
                        compand_mode=ms_l5_cm,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                ms_l5_backends: Sequence[str] = backends
                ms_l5_dispatch = "maxsim_fastscan"
            elif _fn_accepts_kw(vp_ms_l5.score_maxsim, "cpu_backend"):
                def _ms_l5_run(b: str) -> np.ndarray:
                    return vp_ms_l5.score_maxsim(
                        q_ms_toks,
                        doc_offsets=l5_doc_offs,
                        use_metal=False,
                        fastscan=True,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )

                ms_l5_backends = backends
                ms_l5_dispatch = "vpack_score_maxsim"
            elif callable(l5_score_fn) and vp_ms_l5.scale_bias_f16 is not None:
                def _ms_l5_run(b: str) -> np.ndarray:
                    q_rot, _, _, q_const = prepare_queries_cpu(
                        q_ms_toks, vp_ms_l5.mu_f32, vp_ms_l5._r1_f32, vp_ms_l5._r2_f32
                    )
                    tok_sc = l5_score_fn(
                        q_rot,
                        q_const,
                        vp_ms_l5.codes_u32,
                        vp_ms_l5.scale_bias_f16,
                        symmetric=ms_l5_sym,
                        compand_mode=ms_l5_cm,
                        cpu_backend=b,
                        max_threads=max_threads,
                    )
                    return maxsim_aggregate_cpu(tok_sc, l5_doc_offs_i32)

                ms_l5_backends = backends
                ms_l5_dispatch = "dense_fastscan_maxsim"
            else:
                def _ms_l5_run(_b: str) -> np.ndarray:
                    return vp_ms_l5.score_maxsim(
                        q_ms_toks, doc_offsets=l5_doc_offs, use_metal=False, fastscan=True
                    )

                ms_l5_backends = ("auto",)
                ms_l5_dispatch = "vpack_score_maxsim_auto"

            for backend in ms_l5_backends:
                ms_l5_scores = _ms_l5_run(backend)
                ms_l5_topk = np.argsort(-np.asarray(ms_l5_scores, dtype=np.float32), kind="stable")[: min(eff_k, l5_ms_n)].astype(np.int32)[None, :]
                ms_l5_r10 = _recall_at_k(ms_l5_topk, gt_ms_l5_topk, min(eff_k, l5_ms_n))
                ms_l5_p50, ms_l5_p99, ms_l5_qps = _measure_latencies_ms_per_q(
                    lambda b=backend: _ms_l5_run(b),
                    1,
                    warmup=1,
                    repeats=repeats,
                )
                _add_row(
                    operation="maxsim_l5_r4",
                    family="maxsim",
                    backend=backend,
                    batch_q=1,
                    recall_at_10=ms_l5_r10,
                    p50_ms=ms_l5_p50,
                    p99_ms=ms_l5_p99,
                    qps=ms_l5_qps,
                    baseline_p50_ms=ms_l5_base_p50,
                    index_mb=ms_l5_mb,
                    extra={
                        "codec": "l5_r4",
                        "l5_compand_mode": ms_l5_cm,
                        "maxsim_dispatch": ms_l5_dispatch,
                        "maxsim_docs": l5_ms_n,
                        "tokens_per_doc": maxsim_tokens_per_doc,
                    },
                )
            del vp_ms_l5

    _assert_zero_mlx()

    non_base = [r for r in results if r["backend"] != "numpy"]
    best_hybrid = max(
        (r for r in non_base if r["family"] == "hybrid_pipeline"),
        key=lambda r: r["qps"],
        default=None,
    )
    best_dense = max(
        (
            r
            for r in non_base
            if r["family"] in ("compact_int8", "compact_binary_int8", "compact_binary_int8_fp16", "ivfpq4d", "vpack_v3")
            and int(r.get("n_docs_scored", n_docs)) == int(n_docs)
        ),
        key=lambda r: r["qps"],
        default=None,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "workload": "cpu_hybrid_100k",
        "host": {
            "cpu_model": _cpu_model_name(),
            "system": str(isa.get("system", platform.system())),
            "machine": str(isa.get("machine", platform.machine())),
            "effective_cpu_count": int(isa.get("effective_cpu_count", os.cpu_count() or 1)),
            "recommended_backend": str(isa.get("recommended_backend", "portable_cpp")),
            "supported_tiers": supported_isa_tiers(isa),
        },
        "config": {
            "n_docs": int(n_docs),
            "dim": int(dim),
            "n_queries": int(q_batch),
            "k": int(eff_k),
            "index_mode": index_mode,
            "fusion_mode": fusion_mode,
            "cpu_backend_requested": cpu_backend,
            "backends_tested": backends,
            "max_threads": int(max_threads),
            "maxsim_docs": int(maxsim_docs),
            "maxsim_tokens_per_doc": int(maxsim_tokens_per_doc),
            "repeats": int(repeats),
            "smoke": bool(smoke),
            "include_filtered": bool(include_filtered),
            "include_vpack_v3": bool(include_vpack_v3),
            "vpack_l5_max_docs": int(vpack_l5_max_docs),
            "vpack_l5_maxsim_docs": int(vpack_l5_maxsim_docs),
        },
        "gpu_ram_gb": 0.0,
        "mlx_imported": False,
        "vpack_v3_warnings": vpack_v3_warnings,
        "results": results,
        "summary": {
            "n_measurements": len(results),
            "best_dense_qps": best_dense["qps"] if best_dense else 0.0,
            "best_dense_speedup_x": best_dense["speedup_vs_numpy_x"] if best_dense else 0.0,
            "best_dense_recall_at_10": best_dense["recall_at_10"] if best_dense else 0.0,
            "best_hybrid_qps": best_hybrid["qps"] if best_hybrid else 0.0,
            "best_hybrid_speedup_x": best_hybrid["speedup_vs_numpy_x"] if best_hybrid else 0.0,
            "best_hybrid_recall_at_10": best_hybrid["recall_at_10"] if best_hybrid else 0.0,
            "gpu_ram_gb": 0.0,
        },
    }


def render_cpu_hybrid_markdown(report: Mapping[str, Any]) -> str:
    """Format a compact Markdown table summarizing CPU hybrid search results."""
    host = report.get("host") or {}
    cfg = report.get("config") or {}
    lines = [
        f"## CPU Hybrid Search Benchmark (`{cfg.get('n_docs', 0):,} x {cfg.get('dim', 0)}D`, `0.0 GB` GPU RAM)",
        "",
        (
            f"- **Host:** `{host.get('cpu_model', 'unknown')}` "
            f"(`{host.get('system', '')} {host.get('machine', '')}`, "
            f"`{host.get('effective_cpu_count', 1)}` CPUs, "
            f"backends=`{', '.join(cfg.get('backends_tested') or [])}`)"
        ),
        "",
        "| Operation | Backend | Q | Recall@10 | p50 (ms/q) | p99 (ms/q) | QPS | Speedup vs NumPy | Index MB | GPU GB |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.get("results") or ():
        lines.append(
            f"| `{r['operation']}` | `{r['backend']}` | {r['batch_q']} | "
            f"{r['recall_at_10']:.4f} | {r['p50_ms_per_q']:.4f} | {r['p99_ms_per_q']:.4f} | "
            f"{r['qps']:.1f} | {r['speedup_vs_numpy_x']:.2f}x | {r['index_mb']:.2f} | {r['gpu_ram_gb']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _pareto_frontier_points(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated points maximizing both ``(x=qps, y=recall)`` sorted by ``x``."""
    ordered = sorted(points, key=lambda pt: (-pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -1.0
    for x_val, y_val in ordered:
        if y_val >= best_y - 1e-9:
            frontier.append((x_val, y_val))
            best_y = max(best_y, y_val)
    frontier.sort(key=lambda pt: pt[0])
    return frontier


def render_cpu_hybrid_pareto_svg(report: Mapping[str, Any]) -> str:
    """Render a deterministic pure-Python Pareto SVG (QPS log-x vs Recall@10 y, 0.0 GB GPU RAM)."""
    width, height = 880, 480
    pad_l, pad_r, pad_t, pad_b = 76, 210, 62, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    rows: list[Mapping[str, Any]] = []
    for r in report.get("results") or ():
        if not isinstance(r, Mapping):
            continue
        try:
            qps_f = float(r.get("qps", 0.0))
            rec_f = float(r.get("recall_at_10", 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(qps_f) and qps_f > 0.0 and math.isfinite(rec_f):
            rows.append(r)
    palette: dict[str, str] = {
        "numpy_baseline": "#64748b",
        "bm25": "#0ea5e9",
        "compact_int8": "#2563eb",
        "compact_binary_int8": "#7c3aed",
        "compact_binary_int8_fp16": "#06b6d4",
        "compact_filtered50": "#14b8a6",
        "compact_nf4_vqtbl": "#9333ea",
        "ivfpq4d": "#10b981",
        "vpack_v3": "#f97316",
        "hybrid_pipeline": "#f59e0b",
        "maxsim": "#ec4899",
    }

    qps_vals = [max(1e-3, float(r["qps"])) for r in rows] or [1.0, 100.0]
    min_log_x = math.floor(math.log10(min(qps_vals)))
    max_log_x = math.ceil(math.log10(max(qps_vals)))
    if max_log_x <= min_log_x:
        max_log_x = min_log_x + 1.0

    y_min, y_max = 0.0, 1.02

    def _sx(qps: float) -> float:
        lx = math.log10(max(1e-3, qps))
        return pad_l + ((lx - min_log_x) / (max_log_x - min_log_x)) * plot_w

    def _sy(rec: float) -> float:
        clamped = max(y_min, min(y_max, float(rec)))
        return pad_t + plot_h - ((clamped - y_min) / (y_max - y_min)) * plot_h

    cfg = report.get("config") or {}
    host = report.get("host") or {}
    title = (
        f"100K CPU Hybrid Search Pareto ({int(cfg.get('n_docs', 0)):,} x {int(cfg.get('dim', 0))}D, "
        f"0.0 GB GPU RAM)"
    )
    subtitle = (
        f"{host.get('cpu_model', 'CPU')} | {host.get('system', '')} {host.get('machine', '')} | "
        f"backends: {', '.join(cfg.get('backends_tested') or ['auto'])}"
    )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="16" font-weight="700">{_xml_escape(title)}</text>',
        f'<text x="{pad_l}" y="47" fill="#94a3b8" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="11">{_xml_escape(subtitle)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
    ]

    # Grid lines
    for tick_y in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        py = _sy(tick_y)
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" '
            f'stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" fill="#cbd5e1" '
            f'font-family="ui-monospace,monospace" font-size="10">{tick_y:.1f}</text>'
        )

    dec = int(min_log_x)
    while dec <= int(max_log_x):
        px = _sx(10.0**dec)
        parts.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        lbl = f"{int(10**dec):,}" if dec >= 0 else f"{10.0**dec:g}"
        parts.append(
            f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" fill="#cbd5e1" '
            f'font-family="ui-monospace,monospace" font-size="10">{_xml_escape(lbl)}</text>'
        )
        dec += 1

    # Axis titles
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#e2e8f0" '
        f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600">'
        f"Throughput (Queries / sec, log10 scale)</text>"
    )
    parts.append(
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#e2e8f0" '
        f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" '
        f'transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">Recall@10 Parity vs NumPy FP32</text>'
    )

    # Pareto frontier polyline
    frontier = _pareto_frontier_points([(float(r["qps"]), float(r["recall_at_10"])) for r in rows])
    if len(frontier) >= 2:
        pts_str = " ".join(f"{_sx(x):.1f},{_sy(y):.1f}" for x, y in frontier)
        parts.append(
            f'<polyline points="{pts_str}" fill="none" stroke="#38bdf8" stroke-width="2" '
            f'stroke-dasharray="6,4" opacity="0.85"/>'
        )

    # Scatter points
    seen_families: list[str] = []
    for r in rows:
        fam = str(r.get("family", "other"))
        if fam not in seen_families:
            seen_families.append(fam)
        color = palette.get(fam, "#e2e8f0")
        cx = _sx(float(r["qps"]))
        cy = _sy(float(r["recall_at_10"]))
        rad = 6.5 if int(r.get("batch_q", 1)) > 1 else 4.8
        op_lbl = f"{r['operation']} (Q={r['batch_q']}, {r['backend']})"
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{color}" '
            f'fill-opacity="0.88" stroke="#f8fafc" stroke-width="1">'
            f"<title>{_xml_escape(op_lbl)}: {r['qps']:.1f} QPS, R@10={r['recall_at_10']:.4f}</title></circle>"
        )

    # Legend
    lx = pad_l + plot_w + 18
    ly = pad_t + 10
    parts.append(
        f'<text x="{lx}" y="{ly}" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="12" font-weight="700">Operation Families</text>'
    )
    for idx_f, fam in enumerate(seen_families):
        ry = ly + 22 + idx_f * 22
        color = palette.get(fam, "#e2e8f0")
        parts.append(f'<circle cx="{lx + 6}" cy="{ry - 4}" r="5" fill="{color}" stroke="#f8fafc" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx + 18}" y="{ry}" fill="#cbd5e1" font-family="ui-monospace,monospace" '
            f'font-size="10">{_xml_escape(fam)}</text>'
        )
    ry_note = ly + 30 + len(seen_families) * 22
    q_max_lbl = max((int(r.get("batch_q", 1)) for r in rows), default=16)
    parts.append(
        f'<text x="{lx}" y="{ry_note}" fill="#94a3b8" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="10">Small dot: Q=1 | Large dot: Q={q_max_lbl}</text>'
    )
    parts.append(
        f'<text x="{lx}" y="{ry_note + 16}" fill="#38bdf8" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="10">Dashed line: Pareto frontier</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-docs", type=int, default=100_000, help="Corpus document count (default: 100000; 2000 under --smoke)")
    p.add_argument("--dim", type=int, default=1024, help="Embedding dimensionality (default: 1024; 256 under --smoke)")
    p.add_argument("--n-queries", type=int, default=16, help="Batched query count Q (default: 16; 8 under --smoke)")
    p.add_argument("--k", type=int, default=10, help="Top-k retrieval cutoff (default: 10)")
    p.add_argument("--index-mode", choices=VALID_INDEX_MODES, default="all", help="CompactRetrievalIndex mode(s)")
    p.add_argument("--fusion-mode", choices=VALID_FUSION_MODES, default="tmm_cc", help="Hybrid fusion mode (tmm_cc|rrf; default: tmm_cc)")
    p.add_argument("--cpu-backend", choices=VALID_CPU_BACKENDS, default="auto", help="Target CPU ISA backend")
    p.add_argument("--max-threads", type=int, default=0, help="Thread count cap (0 = auto)")
    p.add_argument("--maxsim-docs", type=int, default=2000, help="ColBERT MaxSim document count")
    p.add_argument("--maxsim-tokens-per-doc", type=int, default=64, help="ColBERT tokens per document")
    p.add_argument("--no-filtered", action="store_true", help="Skip 50% selectivity allow_bitset filtered CompactRetrievalIndex arms")
    p.add_argument("--no-vpack-v3", action="store_true", help="Skip .vpack v3 l5_r4 (dg_55_75) & e8_2b dense/MaxSim arms")
    p.add_argument("--vpack-l5-max-docs", type=int, default=4096, help="Max dense docs for pure-CPU l5_r4 build (0 = full n_docs)")
    p.add_argument("--vpack-l5-maxsim-docs", type=int, default=512, help="Max MaxSim docs for pure-CPU l5_r4 build (0 = full maxsim_docs)")
    p.add_argument("--repeats", type=int, default=5, help="Timed repeats per measurement")
    p.add_argument("--smoke", action="store_true", help="Fast CI/test configuration (n_docs=2000, dim=256)")
    p.add_argument("--json-out", type=str, default="", help="Optional path to write structured JSON receipt")
    p.add_argument("--markdown-out", type=str, default="", help="Optional path to write Markdown summary table")
    p.add_argument("--svg-out", type=str, default="", help="Optional path to write Pareto SVG chart")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report = run_cpu_hybrid_benchmark(
        n_docs=int(args.n_docs),
        dim=int(args.dim),
        n_queries=int(args.n_queries),
        k=int(args.k),
        index_mode=str(args.index_mode),
        fusion_mode=str(args.fusion_mode),
        cpu_backend=str(args.cpu_backend),
        max_threads=int(args.max_threads),
        maxsim_docs=int(args.maxsim_docs),
        maxsim_tokens_per_doc=int(args.maxsim_tokens_per_doc),
        repeats=int(args.repeats),
        smoke=bool(args.smoke),
        include_filtered=not bool(args.no_filtered),
        include_vpack_v3=not bool(args.no_vpack_v3),
        vpack_l5_max_docs=int(args.vpack_l5_max_docs),
        vpack_l5_maxsim_docs=int(args.vpack_l5_maxsim_docs),
    )
    md = render_cpu_hybrid_markdown(report)
    print(md)
    if args.json_out:
        jp = Path(args.json_out).expanduser()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        mp = Path(args.markdown_out).expanduser()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md + "\n", encoding="utf-8")
    if args.svg_out:
        sp = Path(args.svg_out).expanduser()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(render_cpu_hybrid_pareto_svg(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
