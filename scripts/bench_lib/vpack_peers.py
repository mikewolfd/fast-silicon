"""Modular VPack head-to-head peer benchmark & quick settings validator core (`fs-vc72`).

Pure-CPU by default with ZERO top-level MLX or ``fast_shared`` imports so the exact same module
runs cleanly inside BOTH the project ``.venv`` (for ``validate``, ``prepare``, ``run-vpack``,
``abba``, ``report``) AND the isolated peer venv ``$HOME/.cache/fast-silicon/peer-bench-venv``
(for ``run-peers`` and cross-venv persistent ABBA workers).
"""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import functools
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_RECALL_TARGETS: tuple[float, ...] = (0.90, 0.95, 0.99)
DEFAULT_PEER_VENV_DIR = Path.home() / ".cache" / "fast-silicon" / "peer-bench-venv"

# Pinned macOS arm64 / Linux wheels documented in fs-vc72, with unpinned fallback on Python 3.13+
PEER_PACKAGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("faiss", "faiss-cpu==1.16.1", "faiss-cpu"),
    ("usearch", "usearch==2.26.6", "usearch"),
    ("sqlite_vec", "sqlite-vec==0.1.9", "sqlite-vec"),
    ("turbovec", "turbovec==1.1.2", "turbovec"),
    ("rabitqlib", "rabitqlib==0.9.0", "rabitqlib"),
)

VPACK_CODECS: tuple[str, ...] = ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4")
L5_ENCODERS: tuple[str, ...] = ("B2_4x2", "B2_1x1")
L5_COMPAND_MODES: tuple[str, ...] = ("none", "dg_55_75", "dg_65_75")
L5_ALPHA_MODES: tuple[str, ...] = ("1a", "4a")
COMPACT_MODES: tuple[str, ...] = (
    "fp32",
    "fp16",
    "int8",
    "mrl_int8",
    "binary_int8",
    "nf4_vqtbl",
    "binary_nf4",
)
WINDOW_AGGS: tuple[str, ...] = ("maxsim", "hybrid", "top2_mean", "mean")
VALID_PRESETS: tuple[str, ...] = ("smoke", "standard", "full")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"


def _ensure_fast_shared_importable() -> None:
    if _FAST_SHARED_SRC.is_dir() and str(_FAST_SHARED_SRC) not in sys.path:
        sys.path.insert(0, str(_FAST_SHARED_SRC))


def assert_zero_mlx(*, allow_metal: bool = False) -> None:
    """Enforce zero MLX imports during pure-CPU execution."""
    if not allow_metal and "mlx" in sys.modules and sys.modules["mlx"] is not None:
        raise RuntimeError("Pure-CPU vpack peer benchmark path must remain 100% MLX-free")


# ---------------------------------------------------------------------------
# PII / Leak-Free Receipt Sanitization & Host Telemetry
# ---------------------------------------------------------------------------

_ABS_HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"'`,;:\)\]]+", re.IGNORECASE)
_TILDE_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])" + "~" + "/")


def sanitize_receipt_text(text: str) -> str:
    """Strip local home paths, repo paths, hostnames, and tilde home shortcuts from receipts."""
    out = str(text)
    home_variants = {str(Path.home())}
    try:
        home_variants.add(str(Path.home().resolve()))
    except OSError:
        pass
    repo_variants = {str(_REPO_ROOT)}
    try:
        repo_variants.add(str(_REPO_ROOT.resolve()))
    except OSError:
        pass

    for repo_str in sorted(repo_variants, key=len, reverse=True):
        if repo_str:
            out = out.replace(repo_str, "<REPO>")
    for home_str in sorted(home_variants, key=len, reverse=True):
        if home_str:
            out = out.replace(home_str, "$HOME")

    try:
        host = socket.gethostname()
        if host and len(host) >= 3:
            out = out.replace(host, "<HOST>")
            short_host = host.split(".")[0]
            if short_host and len(short_host) >= 3:
                out = out.replace(short_host, "<HOST>")
    except Exception:
        pass

    out = _ABS_HOME_RE.sub("$HOME", out)
    out = _TILDE_HOME_RE.sub("$HOME/", out)
    return out


def sanitize_receipt_obj(obj: Any) -> Any:
    """Recursively sanitize any JSON-serializable object for leak-free emission."""
    if isinstance(obj, str):
        return sanitize_receipt_text(obj)
    if isinstance(obj, Path):
        return sanitize_receipt_text(str(obj))
    if isinstance(obj, dict):
        return {sanitize_receipt_text(str(k)): sanitize_receipt_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_receipt_obj(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def process_rss_mb() -> float:
    """Return process max RSS in MiB across macOS (bytes) and Linux (KiB)."""
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            return round(rss / (1024.0 * 1024.0), 2)
        return round(rss / 1024.0, 2)
    except Exception:
        return 0.0


def _sysctl_str(key: str) -> str:
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=3
        ).strip()
    except Exception:
        return ""


def _sysctl_int(key: str) -> int:
    raw = _sysctl_str(key)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _git_output(args: Sequence[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=str(_REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except Exception:
        return "unknown"


def detect_host_metadata() -> dict[str, Any]:
    """Return sanitized hardware & git metadata for JSONL rows and reports."""
    sys_name = platform.system()
    chip = ""
    p_cores = 0
    e_cores = 0
    total_mem_gb = 0.0

    if sys_name == "Darwin":
        chip = _sysctl_str("machdep.cpu.brand_string")
        p_cores = _sysctl_int("hw.perflevel0.physicalcpu")
        e_cores = _sysctl_int("hw.perflevel1.physicalcpu")
        mem_bytes = _sysctl_int("hw.memsize")
        if mem_bytes > 0:
            total_mem_gb = round(mem_bytes / float(1024**3), 1)
    elif sys_name == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        chip = parts[1].strip()
                        break
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        total_mem_gb = round(int(parts[1]) / float(1024 * 1024), 1)
                        break

    if not chip:
        chip = f"{sys_name} {platform.machine()}"

    logical_cpus = os.cpu_count() or 1
    if p_cores <= 0:
        p_cores = logical_cpus

    return sanitize_receipt_obj(
        {
            "chip": chip,
            "os_arch": f"{sys_name}/{platform.machine()}",
            "p_cores": int(p_cores),
            "e_cores": int(e_cores),
            "logical_cpus": int(logical_cpus),
            "total_mem_gb": total_mem_gb,
            "python_version": platform.python_version(),
            "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit": _git_output(["rev-parse", "--short", "HEAD"]),
        }
    )


def default_matched_threads(host: Mapping[str, Any] | None = None) -> int:
    """Choose default matched thread count (P-cores on Apple Silicon, logical CPUs elsewhere)."""
    info = host if host is not None else detect_host_metadata()
    p_cores = int(info.get("p_cores") or 0)
    if p_cores > 0:
        return p_cores
    return max(1, int(os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# Metrics & Timing Helpers
# ---------------------------------------------------------------------------


def recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int = 10) -> float:
    """Compute mean Recall@k over `[Q, K]` (or 1D `[K]`) predicted and ground-truth ID arrays.

    Ground truth is sliced to ``min(k, gt.shape[1])`` independently of ``pred.shape[1]`` so
    truncated prediction rows (``pred.shape[1] < k``) never artificially inflate recall.
    """
    pred = np.asarray(pred_ids)
    gt = np.asarray(gt_ids)
    if pred.ndim == 1:
        pred = pred[None, :]
    if gt.ndim == 1:
        gt = gt[None, :]
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(f"pred_ids query count {pred.shape[0]} != gt_ids query count {gt.shape[0]}")
    gt_k = min(int(k), int(gt.shape[1]))
    pred_k = min(int(k), int(pred.shape[1]))
    if gt_k <= 0 or int(gt.shape[0]) == 0:
        return 0.0
    hits: list[float] = []
    for i in range(int(gt.shape[0])):
        pred_valid = {int(x) for x in pred[i, :pred_k].tolist() if int(x) >= 0}
        gt_valid = {int(x) for x in gt[i, :gt_k].tolist() if int(x) >= 0}
        if not gt_valid:
            hits.append(1.0 if not pred_valid else 0.0)
        else:
            hits.append(len(pred_valid & gt_valid) / float(len(gt_valid)))
    return round(float(np.mean(hits)), 4)


def ndcg_at_k(
    pred_ids: np.ndarray,
    qrels: Mapping[str, Mapping[str, float]] | Mapping[int, Mapping[int, float]] | None,
    k: int = 10,
) -> float | None:
    """Compute mean nDCG@k when graded qrels are supplied (`None` if qrels absent/empty).

    Discounts and IDCG are computed over full ``k`` independently of ``pred.shape[1]`` so
    truncated prediction arrays cannot artificially inflate nDCG.
    """
    if not qrels:
        return None
    pred = np.asarray(pred_ids)
    if pred.ndim == 1:
        pred = pred[None, :]
    full_k = int(k)
    pred_k = min(full_k, int(pred.shape[1]))
    if full_k <= 0 or int(pred.shape[0]) == 0:
        return None

    discounts = np.asarray([1.0 / math.log2(rank + 2.0) for rank in range(full_k)], dtype=np.float64)
    scores: list[float] = []
    for qi in range(int(pred.shape[0])):
        rel_map = qrels.get(qi)  # type: ignore[arg-type]
        if rel_map is None:
            rel_map = qrels.get(str(qi))  # type: ignore[arg-type]
        if not rel_map:
            continue
        norm_rel: dict[int, float] = {}
        for doc_k, rel_v in rel_map.items():
            val = float(rel_v)
            if val > 0.0:
                norm_rel[int(doc_k)] = val
        if not norm_rel:
            continue
        ideal_rels = sorted(norm_rel.values(), reverse=True)[:full_k]
        idcg = sum(((2.0**r) - 1.0) * discounts[i] for i, r in enumerate(ideal_rels))
        if idcg <= 0.0:
            continue
        seen: set[int] = set()
        dcg = 0.0
        for rank, doc_id in enumerate(pred[qi, :pred_k].tolist()):
            did = int(doc_id)
            if did < 0 or did in seen:
                continue
            seen.add(did)
            rel = norm_rel.get(did, 0.0)
            if rel > 0.0:
                dcg += ((2.0**rel) - 1.0) * discounts[rank]
        scores.append(dcg / idcg)
    if not scores:
        return None
    return round(float(np.mean(scores)), 4)


def measure_latency_and_qps(
    fn: Callable[[], Any],
    n_queries: int,
    *,
    warmup: int = 1,
    repeats: int = 5,
    min_total_sec: float = 0.0,
    sync_fn: Callable[[], None] | None = None,
) -> dict[str, float]:
    """Measure per-query p50/p99 latency (ms), batch wall p50 (ms), and QPS."""
    for _ in range(max(0, int(warmup))):
        fn()
        if sync_fn is not None:
            sync_fn()

    batch_samples_ms: list[float] = []
    denom = float(max(1, int(n_queries)))
    t_start = time.perf_counter()
    target_reps = max(1, int(repeats))
    while len(batch_samples_ms) < target_reps or (
        min_total_sec > 0.0 and (time.perf_counter() - t_start) < min_total_sec and len(batch_samples_ms) < 200
    ):
        t0 = time.perf_counter()
        fn()
        if sync_fn is not None:
            sync_fn()
        batch_samples_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_batch = np.asarray(batch_samples_ms, dtype=np.float64)
    arr_per_q = arr_batch / denom
    p50_ms = float(np.percentile(arr_per_q, 50))
    p99_ms = float(np.percentile(arr_per_q, 99))
    batch_p50_ms = float(np.percentile(arr_batch, 50))
    qps = (1000.0 / p50_ms) if p50_ms > 0.0 else 0.0
    return {
        "p50_ms": round(p50_ms, 5),
        "p99_ms": round(p99_ms, 5),
        "batch_p50_ms": round(batch_p50_ms, 4),
        "qps": round(qps, 2),
        "samples": float(len(batch_samples_ms)),
    }


def measure_q1_latency_series(
    fn_single: Callable[[int], Any],
    n_queries: int,
    *,
    warmup: int = 2,
    max_timed_queries: int = 64,
    sync_fn: Callable[[], None] | None = None,
) -> dict[str, float]:
    """Measure true Q=1 latency distribution across distinct queries (`p50`/`p99` ms, QPS)."""
    q_count = max(1, int(n_queries))
    for i in range(max(0, int(warmup))):
        fn_single(i % q_count)
        if sync_fn is not None:
            sync_fn()

    n_eval = max(1, min(q_count, int(max_timed_queries)))
    samples_ms: list[float] = []
    for i in range(n_eval):
        t0 = time.perf_counter()
        fn_single(i)
        if sync_fn is not None:
            sync_fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr, 50))
    p99_ms = float(np.percentile(arr, 99))
    qps = (1000.0 / p50_ms) if p50_ms > 0.0 else 0.0
    return {
        "p50_ms": round(p50_ms, 5),
        "p99_ms": round(p99_ms, 5),
        "batch_p50_ms": round(p50_ms, 5),
        "qps": round(qps, 2),
        "samples": float(len(samples_ms)),
    }


# ---------------------------------------------------------------------------
# Dataset Generation, Exact FP32 Ground Truth, and Shared .npy Bundle IO
# ---------------------------------------------------------------------------


def make_clustered_vectors(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 64,
    n_topics: int = 128,
    seed: int = 202612,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build realistic anisotropic hierarchical clustered unit embeddings `[N, D]` & `[Q, D]`.

    Returns ``(corpus_f32, queries_f32, doc_topics, query_topics)``.
    """
    rng = np.random.default_rng(int(seed))
    eff_topics = max(8, min(int(n_topics), max(8, int(n_docs) // 8)))
    n_subtopics = 16
    inv_sq = np.float32(1.0 / math.sqrt(float(dim)))

    cone = rng.standard_normal((1, dim)).astype(np.float32) * inv_sq
    centers = rng.standard_normal((eff_topics, dim)).astype(np.float32) * inv_sq + np.float32(0.25) * cone
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    sub_centers = rng.standard_normal((eff_topics, n_subtopics, dim)).astype(np.float32) * inv_sq
    proj = np.sum(sub_centers * centers[:, None, :], axis=2, keepdims=True)
    sub_centers = sub_centers - proj * centers[:, None, :]
    sub_centers /= np.maximum(np.linalg.norm(sub_centers, axis=2, keepdims=True), 1e-8)

    doc_topics = rng.integers(0, eff_topics, size=int(n_docs), dtype=np.int32)
    doc_subtopics = rng.integers(0, n_subtopics, size=int(n_docs), dtype=np.int32)
    docs = (
        centers[doc_topics]
        + np.float32(0.45) * sub_centers[doc_topics, doc_subtopics]
        + np.float32(0.18) * inv_sq * rng.standard_normal((int(n_docs), int(dim))).astype(np.float32)
    )
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-8)

    q_topics = rng.integers(0, eff_topics, size=int(n_queries), dtype=np.int32)
    q_subtopics = rng.integers(0, n_subtopics, size=int(n_queries), dtype=np.int32)
    queries = (
        centers[q_topics]
        + np.float32(0.45) * sub_centers[q_topics, q_subtopics]
        + np.float32(0.18) * inv_sq * rng.standard_normal((int(n_queries), int(dim))).astype(np.float32)
    )
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)

    return (
        np.ascontiguousarray(docs, dtype=np.float32),
        np.ascontiguousarray(queries, dtype=np.float32),
        doc_topics,
        q_topics,
    )


def make_clustered_maxsim_corpus(
    n_docs: int,
    tokens_per_doc: int,
    dim: int = 128,
    *,
    n_queries: int = 8,
    q_tokens: int = 16,
    seed: int = 4242,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic multi-vector ColBERT-style tokens, `doc_offsets`, and `[Q, Q_toks, D]` queries."""
    rng = np.random.default_rng(int(seed))
    n_topics = max(12, min(64, max(12, int(n_docs) // 4)))
    centers = rng.standard_normal((n_topics, int(dim))).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    doc_topics = rng.integers(0, n_topics, size=int(n_docs), dtype=np.int32)
    # Guarantee graded planted relevant docs for the first min(n_queries, n_topics) query topics
    q_topics = np.arange(int(n_queries), dtype=np.int32) % n_topics
    tok_vecs = np.empty((int(n_docs) * int(tokens_per_doc), int(dim)), dtype=np.float32)
    for di in range(int(n_docs)):
        t_id = int(doc_topics[di])
        noise = np.float32(0.16 + 0.02 * (di % 12))
        blk = centers[t_id][None, :] + noise * rng.standard_normal((int(tokens_per_doc), int(dim))).astype(
            np.float32
        )
        blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-8)
        tok_vecs[di * int(tokens_per_doc) : (di + 1) * int(tokens_per_doc)] = blk

    doc_offsets = (np.arange(int(n_docs) + 1, dtype=np.int32) * int(tokens_per_doc)).astype(np.int32)
    q_toks = np.empty((int(n_queries), int(q_tokens), int(dim)), dtype=np.float32)
    for qi in range(int(n_queries)):
        base = centers[int(q_topics[qi])]
        q_blk = base[None, :] + np.float32(0.18) * rng.standard_normal((int(q_tokens), int(dim))).astype(
            np.float32
        )
        q_blk /= np.maximum(np.linalg.norm(q_blk, axis=1, keepdims=True), 1e-8)
        q_toks[qi] = q_blk

    return (
        np.ascontiguousarray(tok_vecs, dtype=np.float32),
        np.ascontiguousarray(doc_offsets, dtype=np.int32),
        np.ascontiguousarray(q_toks, dtype=np.float32),
    )


def compute_exact_fp32_topk(
    corpus: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    *,
    allow_mask: np.ndarray | None = None,
    chunk_q: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact fp32 inner-product top-k `(ids [Q, k], scores [Q, k])` in bounded RAM."""
    c_arr = np.asarray(corpus, dtype=np.float32)
    q_arr = np.asarray(queries, dtype=np.float32)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    n_docs = int(c_arr.shape[0])
    q_n = int(q_arr.shape[0])
    ids = np.full((q_n, int(k)), -1, dtype=np.int32)
    scores = np.full((q_n, int(k)), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0 or k <= 0:
        return ids, scores

    mask_bool = None if allow_mask is None else np.asarray(allow_mask, dtype=bool)
    n_allowed = n_docs if mask_bool is None else int(np.count_nonzero(mask_bool))
    eff_k = min(int(k), n_allowed)
    if eff_k <= 0:
        return ids, scores

    c_t = c_arr.T
    doc_arange = np.arange(n_docs, dtype=np.int32)
    for st in range(0, q_n, max(1, int(chunk_q))):
        ed = min(st + max(1, int(chunk_q)), q_n)
        sims = q_arr[st:ed] @ c_t
        if mask_bool is not None:
            sims[:, ~mask_bool] = -np.inf
        for local_i in range(ed - st):
            row = sims[local_i]
            if eff_k < n_docs:
                part = np.argpartition(-row, eff_k - 1)[:eff_k].astype(np.int32)
            else:
                part = doc_arange
            sub_vals = row[part]
            order = np.lexsort((part, -sub_vals))[:eff_k]
            ids[st + local_i, :eff_k] = part[order]
            scores[st + local_i, :eff_k] = sub_vals[order].astype(np.float32)
    return ids, scores


def compute_exact_fp32_maxsim_topk(
    tok_vecs: np.ndarray,
    doc_offsets: np.ndarray,
    queries_3d: np.ndarray,
    k: int = 10,
    *,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact fp32 ColBERT MaxSim top-k `(ids [Q, k], scores [Q, k])`."""
    t_arr = np.asarray(tok_vecs, dtype=np.float32)
    offs = np.asarray(doc_offsets, dtype=np.int32)
    q_arr = np.asarray(queries_3d, dtype=np.float32)
    if q_arr.ndim == 2:
        q_arr = q_arr[None, :, :]
    n_docs = max(0, int(offs.size) - 1)
    n_q = int(q_arr.shape[0])
    ids = np.full((n_q, int(k)), -1, dtype=np.int32)
    scores = np.full((n_q, int(k)), -1e30, dtype=np.float32)
    if n_q == 0 or n_docs == 0 or k <= 0:
        return ids, scores

    mask_bool = None if allow_mask is None else np.asarray(allow_mask, dtype=bool)
    n_allowed = n_docs if mask_bool is None else int(np.count_nonzero(mask_bool))
    eff_k = min(int(k), n_allowed)
    if eff_k <= 0:
        return ids, scores

    t_t = t_arr.T
    doc_arange = np.arange(n_docs, dtype=np.int32)
    for qi in range(n_q):
        tok_sims = q_arr[qi] @ t_t  # [Q_toks, N_toks]
        doc_sc = np.full((n_docs,), -np.inf, dtype=np.float32)
        for di in range(n_docs):
            if mask_bool is not None and not bool(mask_bool[di]):
                continue
            j0, j1 = int(offs[di]), int(offs[di + 1])
            if j1 > j0:
                doc_sc[di] = np.float32(np.sum(np.max(tok_sims[:, j0:j1], axis=1)))
            else:
                doc_sc[di] = np.float32(-1e30)
        if eff_k < n_docs:
            part = np.argpartition(-doc_sc, eff_k - 1)[:eff_k].astype(np.int32)
        else:
            part = doc_arange
        sub_vals = doc_sc[part]
        order = np.lexsort((part, -sub_vals))[:eff_k]
        ids[qi, :eff_k] = part[order]
        scores[qi, :eff_k] = sub_vals[order].astype(np.float32)
    return ids, scores


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.linalg.norm(f, axis=-1, keepdims=True)
    return np.ascontiguousarray(f / np.maximum(norms, np.float32(1e-8)), dtype=np.float32)


def prepare_dataset(
    out_dir: Path | str,
    *,
    source: str = "synthetic",
    dataset_name: str | None = None,
    n_docs: int = 20_000,
    dim: int = 1024,
    n_queries: int = 1000,
    k: int = 10,
    seed: int = 202612,
    include_maxsim: bool = True,
    maxsim_docs: int = 1000,
    maxsim_tokens_per_doc: int = 32,
    maxsim_dim: int = 128,
    maxsim_queries: int = 16,
    maxsim_q_toks: int = 16,
    include_synthetic_qrels: bool = True,
    corpus_npy: Path | str | None = None,
    queries_npy: Path | str | None = None,
    doc_offsets_npy: Path | str | None = None,
    maxsim_tokens_npy: Path | str | None = None,
    maxsim_queries_npy: Path | str | None = None,
    qrels_json: Path | str | None = None,
) -> dict[str, Any]:
    """Prepare a shared `.npy` dataset bundle with exact fp32 ground truth for two-process runs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    src = str(source).strip().lower()
    t0 = time.perf_counter()

    qrels_data: dict[str, dict[str, float]] | None = None
    ms_toks: np.ndarray | None = None
    ms_offs: np.ndarray | None = None
    ms_queries: np.ndarray | None = None

    if src == "synthetic":
        corpus, queries, _, _ = make_clustered_vectors(
            n_docs=int(n_docs), dim=int(dim), n_queries=int(n_queries), seed=int(seed)
        )
        eff_name = dataset_name or f"synthetic_{int(n_docs)}x{int(dim)}d"
        if include_maxsim and int(maxsim_docs) > 0:
            ms_toks, ms_offs, ms_queries = make_clustered_maxsim_corpus(
                n_docs=int(maxsim_docs),
                tokens_per_doc=int(maxsim_tokens_per_doc),
                dim=int(maxsim_dim),
                n_queries=int(maxsim_queries),
                q_tokens=int(maxsim_q_toks),
                seed=int(seed) + 17,
            )
    elif src == "npy":
        if corpus_npy is None or queries_npy is None:
            raise ValueError("source='npy' requires --corpus-npy and --queries-npy")
        corpus = _l2_normalize_rows(np.load(Path(corpus_npy)))
        queries = _l2_normalize_rows(np.load(Path(queries_npy)))
        if int(n_docs) > 0 and int(n_docs) < int(corpus.shape[0]):
            corpus = np.ascontiguousarray(corpus[: int(n_docs)], dtype=np.float32)
        if int(n_queries) > 0 and int(n_queries) < int(queries.shape[0]):
            queries = np.ascontiguousarray(queries[: int(n_queries)], dtype=np.float32)
        eff_name = dataset_name or f"npy_{corpus.shape[0]}x{corpus.shape[1]}d"
        if maxsim_tokens_npy is not None and doc_offsets_npy is not None and maxsim_queries_npy is not None:
            ms_toks = _l2_normalize_rows(np.load(Path(maxsim_tokens_npy)))
            ms_offs = np.ascontiguousarray(np.load(Path(doc_offsets_npy)), dtype=np.int32)
            ms_queries = _l2_normalize_rows(np.load(Path(maxsim_queries_npy)))
        if qrels_json is not None:
            qrels_data = json.loads(Path(qrels_json).read_text(encoding="utf-8"))
    elif src in ("nanobeir", "scifact"):
        cache_dir = Path.home() / ".cache" / "fast-silicon" / "vpack-peer-datasets" / src
        c_file = cache_dir / "corpus.npy"
        q_file = cache_dir / "queries.npy"
        if c_file.is_file() and q_file.is_file():
            corpus = _l2_normalize_rows(np.load(c_file))
            queries = _l2_normalize_rows(np.load(q_file))
            eff_name = dataset_name or f"{src}_{corpus.shape[0]}x{corpus.shape[1]}d"
            qrels_file = cache_dir / "qrels.json"
            if qrels_file.is_file():
                qrels_data = json.loads(qrels_file.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(
                f"No pre-embedded {src!r} corpus.npy/queries.npy found under "
                f"$HOME/.cache/fast-silicon/vpack-peer-datasets/{src}. "
                "Embed texts first (e.g. PPLX on GPU) or pass --source synthetic / --source npy."
            )
    else:
        raise ValueError(f"Unsupported dataset source {source!r}; expected 'synthetic', 'npy', 'nanobeir', or 'scifact'")

    gt_ids, gt_scores = compute_exact_fp32_topk(corpus, queries, k=int(k))
    np.save(out_path / "corpus.npy", corpus)
    np.save(out_path / "queries.npy", queries)
    np.save(out_path / "gt_ids.npy", gt_ids)
    np.save(out_path / "gt_scores.npy", gt_scores)

    if src == "synthetic" and include_synthetic_qrels and qrels_data is None:
        # Graded synthetic qrels derived from exact top-k (rank 0..2 -> 3, 3..5 -> 2, 6..9 -> 1)
        qrels_data = {}
        for qi in range(int(gt_ids.shape[0])):
            row_map: dict[str, float] = {}
            for rank, doc_id in enumerate(gt_ids[qi].tolist()):
                if int(doc_id) >= 0:
                    grade = 3.0 if rank < 3 else (2.0 if rank < 6 else 1.0)
                    row_map[str(int(doc_id))] = grade
            qrels_data[str(qi)] = row_map

    if qrels_data is not None:
        (out_path / "qrels.json").write_text(json.dumps(qrels_data, indent=2), encoding="utf-8")

    has_maxsim = ms_toks is not None and ms_offs is not None and ms_queries is not None
    if has_maxsim:
        assert ms_toks is not None and ms_offs is not None and ms_queries is not None
        ms_gt_ids, ms_gt_scores = compute_exact_fp32_maxsim_topk(ms_toks, ms_offs, ms_queries, k=int(k))
        np.save(out_path / "maxsim_tokens.npy", ms_toks)
        np.save(out_path / "doc_offsets.npy", ms_offs)
        np.save(out_path / "maxsim_queries.npy", ms_queries)
        np.save(out_path / "maxsim_gt_ids.npy", ms_gt_ids)
        np.save(out_path / "maxsim_gt_scores.npy", ms_gt_scores)

    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": src,
        "dataset": eff_name,
        "n_docs": int(corpus.shape[0]),
        "dim": int(corpus.shape[1]),
        "n_queries": int(queries.shape[0]),
        "k": int(k),
        "seed": int(seed),
        "has_qrels": qrels_data is not None,
        "has_maxsim": has_maxsim,
        "maxsim_n_docs": int(ms_offs.size - 1) if ms_offs is not None else 0,
        "maxsim_n_tokens": int(ms_toks.shape[0]) if ms_toks is not None else 0,
        "maxsim_dim": int(ms_toks.shape[1]) if ms_toks is not None else 0,
        "maxsim_n_queries": int(ms_queries.shape[0]) if ms_queries is not None else 0,
        "maxsim_q_toks": int(ms_queries.shape[1]) if ms_queries is not None else 0,
        "prepare_sec": round(time.perf_counter() - t0, 3),
    }
    meta = sanitize_receipt_obj(meta)
    (out_path / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_dataset_bundle(data_dir: Path | str) -> dict[str, Any]:
    """Load shared `.npy` bundle written by `prepare_dataset`."""
    d = Path(data_dir)
    meta_path = d / "dataset_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    corpus = np.ascontiguousarray(np.load(d / "corpus.npy"), dtype=np.float32)
    queries = np.ascontiguousarray(np.load(d / "queries.npy"), dtype=np.float32)
    gt_ids = np.ascontiguousarray(np.load(d / "gt_ids.npy"), dtype=np.int32)
    gt_scores = np.ascontiguousarray(np.load(d / "gt_scores.npy"), dtype=np.float32)
    qrels_path = d / "qrels.json"
    qrels = json.loads(qrels_path.read_text(encoding="utf-8")) if qrels_path.is_file() else None

    bundle: dict[str, Any] = {
        "meta": meta,
        "dataset": str(meta.get("dataset") or f"dataset_{corpus.shape[0]}x{corpus.shape[1]}d"),
        "corpus": corpus,
        "queries": queries,
        "gt_ids": gt_ids,
        "gt_scores": gt_scores,
        "qrels": qrels,
    }
    ms_toks_p = d / "maxsim_tokens.npy"
    ms_offs_p = d / "doc_offsets.npy"
    ms_q_p = d / "maxsim_queries.npy"
    if ms_toks_p.is_file() and ms_offs_p.is_file() and ms_q_p.is_file():
        bundle["maxsim_tokens"] = np.ascontiguousarray(np.load(ms_toks_p), dtype=np.float32)
        bundle["doc_offsets"] = np.ascontiguousarray(np.load(ms_offs_p), dtype=np.int32)
        bundle["maxsim_queries"] = np.ascontiguousarray(np.load(ms_q_p), dtype=np.float32)
        if (d / "maxsim_gt_ids.npy").is_file():
            bundle["maxsim_gt_ids"] = np.ascontiguousarray(np.load(d / "maxsim_gt_ids.npy"), dtype=np.int32)
        if (d / "maxsim_gt_scores.npy").is_file():
            bundle["maxsim_gt_scores"] = np.ascontiguousarray(np.load(d / "maxsim_gt_scores.npy"), dtype=np.float32)
    return bundle


# ---------------------------------------------------------------------------
# JSONL Schema Helpers
# ---------------------------------------------------------------------------


def make_benchmark_row(
    *,
    engine: str,
    config: str,
    family: str,
    device: str,
    backend: str,
    host: Mapping[str, Any],
    dataset: str,
    n_docs: int,
    dim: int,
    batch_q: int,
    threads: int,
    k: int,
    recall_at_10: float | None,
    ndcg_at_10: float | None,
    qps: float,
    p50_ms: float,
    p99_ms: float,
    batch_p50_ms: float,
    bytes_scanned_per_vec: float,
    total_bytes_per_vec: float,
    build_s: float,
    status: str = "ok",
    skip_reason: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct one canonical, leak-free JSONL benchmark row matching `fs-vc72`."""
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine": str(engine),
        "config": str(config),
        "family": str(family),
        "device": str(device),
        "backend": str(backend),
        "chip": str(host.get("chip", "unknown")),
        "os_arch": str(host.get("os_arch", "unknown")),
        "branch": str(host.get("branch", "unknown")),
        "commit": str(host.get("commit", "unknown")),
        "dataset": str(dataset),
        "n_docs": int(n_docs),
        "dim": int(dim),
        "batch_q": int(batch_q),
        "threads": int(threads),
        "k": int(k),
        "recall_at_10": None if recall_at_10 is None else round(float(recall_at_10), 4),
        "ndcg_at_10": None if ndcg_at_10 is None else round(float(ndcg_at_10), 4),
        "qps": round(float(qps), 2),
        "p50_ms": round(float(p50_ms), 5),
        "p99_ms": round(float(p99_ms), 5),
        "batch_p50_ms": round(float(batch_p50_ms), 4),
        "bytes_scanned_per_vec": round(float(bytes_scanned_per_vec), 2),
        "total_bytes_per_vec": round(float(total_bytes_per_vec), 2),
        "build_s": round(float(build_s), 4),
        "peak_rss_mb": process_rss_mb(),
        "status": str(status),
        "skip_reason": skip_reason,
        "params": dict(params) if params else {},
    }
    return sanitize_receipt_obj(row)


def append_jsonl_row(path: Path | str | None, row: Mapping[str, Any]) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_receipt_obj(dict(row))
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=True, allow_nan=False) + "\n")
        f.flush()


def load_jsonl_rows(paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


# ---------------------------------------------------------------------------
# Bytes-Per-Vector Accounting Helpers
# ---------------------------------------------------------------------------


def vpack_bytes_per_vec(idx: Any) -> tuple[float, float]:
    """Return `(bytes_scanned_per_vec, total_bytes_per_vec)` for a `CompressedVPackIndex`."""
    n = max(1, int(idx.num_vectors))
    scanned = int(idx.codes_u32.nbytes)
    if getattr(idx, "norms_f16", None) is not None:
        scanned += int(idx.norms_f16.nbytes)
    if getattr(idx, "scale_bias_f16", None) is not None:
        scanned += int(idx.scale_bias_f16.nbytes)
    total = int(idx.total_nbytes)
    return round(scanned / float(n), 2), round(total / float(n), 2)


def compact_bytes_per_vec(idx: Any) -> tuple[float, float]:
    """Return `(bytes_scanned_per_vec, total_bytes_per_vec)` for a `CompactRetrievalIndex`."""
    n = max(1, int(idx.num_windows))
    mode = str(idx.mode)
    if mode in ("binary_int8", "binary_nf4") and idx.binary_u8 is not None:
        scanned = int(idx.binary_u8.nbytes)
    elif mode == "nf4_vqtbl" and idx.codes_nf4 is not None:
        scanned = int(idx.codes_nf4.nbytes) + (int(idx.scales_f16.nbytes) if idx.scales_f16 is not None else 0)
    elif mode in ("int8", "mrl_int8") and idx.codes_i8 is not None:
        scanned = int(idx.codes_i8.nbytes) + (int(idx.scales_f16.nbytes) if idx.scales_f16 is not None else 0)
    elif idx.dense_vecs is not None:
        scanned = int(idx.dense_vecs.nbytes)
    else:
        scanned = int(idx.nbytes)
    total = int(idx.nbytes)
    return round(scanned / float(n), 2), round(total / float(n), 2)


def ivf_bytes_per_vec(idx: Any, *, nprobe: int | None = None) -> tuple[float, float]:
    """Return `(bytes_scanned_per_vec, total_bytes_per_vec)` for `IVFPQ4DIndex` or `IVFMaxSimIndex`."""
    n = max(1, int(getattr(idx, "num_vectors", getattr(idx, "num_tokens", 1))))
    nlist = max(1, int(getattr(idx, "nlist", 1)))
    probe_frac = min(1.0, float(nprobe) / float(nlist)) if (nprobe is not None and nprobe > 0) else 1.0
    hot = 0
    for attr in ("packed_blocks", "codes_u32", "slot_scale_bias_f16", "scale_bias_f16"):
        buf = getattr(idx, attr, None)
        if isinstance(buf, np.ndarray):
            hot += int(buf.nbytes)
    scanned = (hot * probe_frac) / float(n)
    total = float(getattr(idx, "total_nbytes", getattr(idx, "nbytes", hot))) / float(n)
    return round(scanned, 2), round(total, 2)


# ---------------------------------------------------------------------------
# Quick Settings Validator (`bench_vpack_peers.py validate`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ValidationCell:
    group: str
    name: str
    status: str  # PASS | WARN | FAIL | SKIP
    recall_at_10: float | None = None
    bytes_scanned_per_vec: float | None = None
    total_bytes_per_vec: float | None = None
    elapsed_ms: float = 0.0
    filter_path: str | None = None
    leaked_disallowed: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _check_finite_ordered_results(
    ids: np.ndarray,
    scores: np.ndarray,
    n_items: int,
    k: int,
    *,
    min_valid: int = 1,
) -> tuple[bool, str]:
    id_arr = np.asarray(ids)
    sc_arr = np.asarray(scores, dtype=np.float32)
    if id_arr.ndim == 1:
        id_arr = id_arr[None, :]
        sc_arr = sc_arr[None, :]
    if id_arr.shape != sc_arr.shape or id_arr.shape[1] != int(k):
        return False, f"shape mismatch ids={id_arr.shape} scores={sc_arr.shape} expected k={k}"
    valid = id_arr >= 0
    if np.any(id_arr[valid] >= n_items):
        return False, f"out-of-range id >= {n_items}"
    if np.any(~np.isfinite(sc_arr[valid])):
        return False, "non-finite score on valid result"
    eff_min_valid = min(int(k), max(0, int(n_items)), max(0, int(min_valid)))
    for qi in range(int(id_arr.shape[0])):
        v_ids = id_arr[qi][valid[qi]]
        if int(v_ids.size) < eff_min_valid:
            return False, f"query {qi} returned only {v_ids.size} valid IDs (expected >= {eff_min_valid})"
        if len(set(int(x) for x in v_ids.tolist())) != int(v_ids.size):
            return False, f"duplicate valid doc IDs on query {qi}"
        v_sc = sc_arr[qi][valid[qi]]
        if v_sc.size >= 2 and bool(np.any(np.diff(v_sc) > 1e-4)):
            return False, f"non-monotonic scores on query {qi}"
    return True, "ok"


@contextmanager
def _trace_compact_filtered_kernels(ck_mod: Any, ri_mod: Any) -> Iterator[list[tuple[str, bool]]]:
    """Instrument `cpu_kernels` filtered top-k functions with `functools.wraps` to observe fast path vs fallback."""
    called: list[tuple[str, bool]] = []
    fn_names = (
        "search_int8_topk",
        "search_binary_int8_topk",
        "search_nf4_vqtbl_topk",
        "search_binary_nf4_topk",
        "search_fp16_topk",
        "search_fp32_topk",
    )
    originals: dict[str, Any] = {}
    for name in fn_names:
        orig = getattr(ck_mod, name, None)
        if orig is None:
            continue
        originals[name] = orig

        @functools.wraps(orig)
        def _wrapped(*args: Any, _orig: Any = orig, _name: str = name, **kwargs: Any) -> Any:
            called.append((_name, kwargs.get("allow_bitset") is not None))
            return _orig(*args, **kwargs)

        setattr(ck_mod, name, _wrapped)
    cache_fn = getattr(ri_mod, "_fn_accepts_kwarg_cached", None)
    if cache_fn is not None and hasattr(cache_fn, "cache_clear"):
        cache_fn.cache_clear()
    try:
        yield called
    finally:
        for name, orig in originals.items():
            setattr(ck_mod, name, orig)
        if cache_fn is not None and hasattr(cache_fn, "cache_clear"):
            cache_fn.cache_clear()


@contextmanager
def _trace_vpack_filtered_kernels(vp_mod: Any, ck_mod: Any = None, ri_mod: Any = None) -> Iterator[list[str]]:
    """Instrument `vpack_compressed` and `cpu_kernels` filtered fast-path functions to observe C++ bitset vs subset fallback."""
    called: list[str] = []
    fn_names = (
        "pq4d_c16_search_topk_fastscan",
        "pq4d_c16_topk_dense_fastscan",
        "gw1b_4bq_topk_dense_fast",
        "gw1b_1bq_topk_dense",
        "e8_2b_topk_dense_fastscan",
        "l5_r4_topk_dense_fastscan",
    )
    originals: list[tuple[Any, str, Any]] = []
    targets = [m for m in (vp_mod, ck_mod) if m is not None]
    for mod in targets:
        for name in fn_names:
            orig = getattr(mod, name, None)
            if orig is None:
                continue
            originals.append((mod, name, orig))

            @functools.wraps(orig)
            def _wrapped(*args: Any, _orig: Any = orig, _name: str = name, **kwargs: Any) -> Any:
                if kwargs.get("allow_bitset") is not None:
                    called.append(f"cpp_bitset:{_name}")
                else:
                    called.append(f"unfiltered:{_name}")
                return _orig(*args, **kwargs)

            setattr(mod, name, _wrapped)

    orig_subset = getattr(vp_mod.CompressedVPackIndex, "_score_dense_subset_cpu", None)
    if orig_subset is not None:

        @functools.wraps(orig_subset)
        def _wrapped_sub(self_obj: Any, *args: Any, **kwargs: Any) -> Any:
            called.append("sparse_subset_cpu")
            return orig_subset(self_obj, *args, **kwargs)

        setattr(vp_mod.CompressedVPackIndex, "_score_dense_subset_cpu", _wrapped_sub)

    for mod in (vp_mod, ri_mod):
        cache_fn = getattr(mod, "_fn_accepts_kwarg_cached", None) if mod is not None else None
        if cache_fn is not None and hasattr(cache_fn, "cache_clear"):
            cache_fn.cache_clear()
    try:
        yield called
    finally:
        for mod, name, orig in reversed(originals):
            setattr(mod, name, orig)
        if orig_subset is not None:
            setattr(vp_mod.CompressedVPackIndex, "_score_dense_subset_cpu", orig_subset)
        for mod in (vp_mod, ri_mod):
            cache_fn = getattr(mod, "_fn_accepts_kwarg_cached", None) if mod is not None else None
            if cache_fn is not None and hasattr(cache_fn, "cache_clear"):
                cache_fn.cache_clear()


def run_quick_settings_validator(
    *,
    n_docs: int = 512,
    dim: int = 256,
    n_queries: int = 8,
    k: int = 10,
    maxsim_docs: int = 64,
    maxsim_tokens_per_doc: int = 16,
    maxsim_dim: int = 128,
    maxsim_q_toks: int = 16,
    l5_matrix_n: int = 48,
    dense_filter_n: int = 2560,
    use_metal: bool = False,
) -> dict[str, Any]:
    """Run the comprehensive `< 10 s` quick settings matrix validator across all vpack/retrieval APIs."""
    t_total_start = time.perf_counter()
    assert_zero_mlx(allow_metal=use_metal)
    _ensure_fast_shared_importable()

    from fast_shared import cpu_kernels as ck  # noqa: PLC0415
    from fast_shared import retrieval_index as ri  # noqa: PLC0415
    from fast_shared import vpack_compressed as vp_mod  # noqa: PLC0415
    from fast_shared.vpack_compressed import (  # noqa: PLC0415
        CompressedVPackIndex,
        prepare_queries_cpu,
        quantize_query_4bit_planes_cpu,
    )
    from fast_shared.vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex  # noqa: PLC0415

    host = detect_host_metadata()
    isa = ck.detect_cpu_isa(refresh=False)
    cells: list[ValidationCell] = []
    findings: list[str] = []

    def add_cell(cell: ValidationCell) -> None:
        cells.append(cell)

    # Compact deterministic clustered corpus
    docs, queries, _, _ = make_clustered_vectors(n_docs=n_docs, dim=dim, n_queries=n_queries, seed=202612)
    gt_ids, _ = compute_exact_fp32_topk(docs, queries, k=k)
    eff_l5_n = min(max(k * 2, int(l5_matrix_n)), n_docs)
    docs_l5_small = np.ascontiguousarray(docs[:eff_l5_n], dtype=np.float32)
    gt_l5_small, _ = compute_exact_fp32_topk(docs_l5_small, queries, k=k)

    # 50% mask on compact corpus + high-N dense mask (n_allowed > 2048 & >25% to exercise C++ bitset path!)
    allow_mask_50 = (np.arange(n_docs) % 2) == 0
    allow_ids_50 = np.flatnonzero(allow_mask_50).astype(np.int32)
    gt_filt_50, _ = compute_exact_fp32_topk(docs, queries, k=k, allow_mask=allow_mask_50)

    # ------------------------------------------------------------------
    # Group 1: .vpack v3 Codecs (gw1b_fwht q1/q4, pq4d_c16, e8_2b, l5_r4)
    # ------------------------------------------------------------------
    base_codecs: list[tuple[str, dict[str, Any], list[int], float]] = [
        ("gw1b_fwht", {}, [1, 4], 0.35),
        ("pq4d_c16", {"pq_iters": 8}, [4], 0.45),
        ("e8_2b", {}, [4], 0.55),
        (
            "l5_r4",
            {"l5_encoder": "B2_1x1", "l5_compand_mode": "dg_55_75", "l5_alpha_mode": "1a"},
            [4],
            0.65,
        ),
    ]
    built_vpack_cpu: dict[str, CompressedVPackIndex] = {}

    for codec, build_kw, qbits_list, stage1_floor in base_codecs:
        t_b = time.perf_counter()
        try:
            idx_rr = CompressedVPackIndex.build(
                docs, codec=codec, include_rerank_fp16=True, use_metal=False, **build_kw  # type: ignore[arg-type]
            )
            idx_no_rr = CompressedVPackIndex.build(
                docs, codec=codec, include_rerank_fp16=False, use_metal=False, **build_kw  # type: ignore[arg-type]
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="vpack_dense",
                    name=f"{codec}/build",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t_b) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        built_vpack_cpu[codec] = idx_rr
        scan_b_rr, tot_b_rr = vpack_bytes_per_vec(idx_rr)
        scan_b_no, tot_b_no = vpack_bytes_per_vec(idx_no_rr)

        for qb in qbits_list:
            # 1a. score_dense fastscan=True vs fastscan=False parity + sanity
            scores_by_fs: dict[bool, np.ndarray] = {}
            for fs_flag in (True, False):
                t0 = time.perf_counter()
                try:
                    sc = idx_no_rr.score_dense(queries, use_metal=False, query_bits=qb, fastscan=fs_flag)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    scores_by_fs[fs_flag] = np.asarray(sc, dtype=np.float32)
                    finite_ok = bool(np.all(np.isfinite(scores_by_fs[fs_flag])))
                    top_ids = np.argsort(-scores_by_fs[fs_flag], axis=1, kind="stable")[:, :k].astype(np.int32)
                    r10 = recall_at_k(top_ids, gt_ids, k)
                    status = "PASS" if (finite_ok and r10 >= stage1_floor and scan_b_no > 0) else "FAIL"
                    detail = f"shape={scores_by_fs[fs_flag].shape}"
                    if codec == "gw1b_fwht" and qb == 4 and not fs_flag:
                        detail += "; note: score_dense(q4) calls gw1b_4bq_score_dense_fast unconditionally"
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/score_dense/fastscan={fs_flag}",
                            status=status,
                            recall_at_10=r10,
                            bytes_scanned_per_vec=scan_b_no,
                            total_bytes_per_vec=tot_b_no,
                            elapsed_ms=round(dt_ms, 2),
                            detail=detail,
                        )
                    )
                except Exception as exc:
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/score_dense/fastscan={fs_flag}",
                            status="FAIL",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )

            if True in scores_by_fs and False in scores_by_fs:
                t_par = time.perf_counter()
                try:
                    # For gw1b_fwht q4, score_dense(fastscan=False) still calls gw1b_4bq_score_dense_fast;
                    # compare against the pure-NumPy reference vp_mod.gw1b_4bq_score_dense_cpu for real parity!
                    if codec == "gw1b_fwht" and qb == 4:
                        q_rot_ref, _, _, q_const_ref = prepare_queries_cpu(
                            vp_mod.l2_normalize_f32(queries), idx_no_rr.mu_f32, idx_no_rr._r1_f32, idx_no_rr._r2_f32
                        )
                        q_pl_ref, q_dl_ref = quantize_query_4bit_planes_cpu(q_rot_ref)
                        ref_sc = vp_mod.gw1b_4bq_score_dense_cpu(
                            q_pl_ref, q_dl_ref, q_const_ref, idx_no_rr.codes_u32, idx_no_rr.norms_f16, idx_no_rr.dim
                        )
                        parity_note = "vs gw1b_4bq_score_dense_cpu"
                    else:
                        ref_sc = scores_by_fs[False]
                        parity_note = "vs score_dense(fastscan=False)"
                    fin_ok = bool(np.all(np.isfinite(scores_by_fs[True])) and np.all(np.isfinite(ref_sc)))
                    max_diff = float(np.max(np.abs(scores_by_fs[True] - ref_sc))) if fin_ok else float("nan")
                    # pq4d fastscan uses quantized 6-bit LUT vs float32 LUT so allow small LUT quantization delta
                    tol = 0.15 if codec == "pq4d_c16" else 1e-2
                    if not fin_ok or not math.isfinite(max_diff):
                        p_status = "FAIL"
                    elif max_diff <= tol:
                        p_status = "PASS"
                    else:
                        p_status = "WARN"
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/fastscan_parity",
                            status=p_status,
                            bytes_scanned_per_vec=scan_b_no,
                            total_bytes_per_vec=tot_b_no,
                            elapsed_ms=round((time.perf_counter() - t_par) * 1000.0, 2),
                            detail=(
                                f"max_abs_diff={max_diff:.5g} (tol={tol}, {parity_note})"
                                if fin_ok and math.isfinite(max_diff)
                                else f"non-finite scores ({parity_note})"
                            ),
                        )
                    )
                except Exception as exc:
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/fastscan_parity",
                            status="FAIL",
                            elapsed_ms=round((time.perf_counter() - t_par) * 1000.0, 2),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )

            # 1b. search_dense rerank_top_r in {0, 20, 50}
            for r_val in (0, 20, 50):
                t0 = time.perf_counter()
                target_idx = idx_no_rr if r_val == 0 else idx_rr
                sb, tb = (scan_b_no, tot_b_no) if r_val == 0 else (scan_b_rr, tot_b_rr)
                try:
                    p_ids, p_sc = target_idx.search_dense(
                        queries, k=k, rerank_top_r=r_val, use_metal=False, query_bits=qb
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok_res, msg = _check_finite_ordered_results(p_ids, p_sc, n_docs, k, min_valid=min(k, n_docs))
                    r10 = recall_at_k(p_ids, gt_ids, k)
                    floor = stage1_floor if r_val == 0 else max(stage1_floor, 0.70)
                    status = "PASS" if (ok_res and r10 >= floor and tb >= sb > 0) else "FAIL"
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/search_dense/R={r_val}",
                            status=status,
                            recall_at_10=r10,
                            bytes_scanned_per_vec=sb,
                            total_bytes_per_vec=tb,
                            elapsed_ms=round(dt_ms, 2),
                            detail=msg if ok_res else f"INVALID: {msg}",
                        )
                    )
                except Exception as exc:
                    add_cell(
                        ValidationCell(
                            group="vpack_dense",
                            name=f"{codec}/q{qb}/search_dense/R={r_val}",
                            status="FAIL",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )

        # Observe rerank_top_r=0 with include_rerank_fp16=True (reranks top-k because eff_r=max(k,0))
        if codec == "gw1b_fwht":
            t_r0 = time.perf_counter()
            try:
                _, sc_r0_with_fp16 = idx_rr.search_dense(queries[:1], k=k, rerank_top_r=0, use_metal=False, query_bits=4)
                _, sc_r0_no_fp16 = idx_no_rr.search_dense(queries[:1], k=k, rerank_top_r=0, use_metal=False, query_bits=4)
                if not np.allclose(sc_r0_with_fp16, sc_r0_no_fp16, atol=1e-4):
                    findings.append(
                        "INFO: CompressedVPackIndex.search_dense(..., rerank_top_r=0) still applies FP16 rerank "
                        "to top-k when index has rerank_fp16 (eff_r=max(eff_k, rerank_top_r)); build with "
                        "include_rerank_fp16=False for pure Stage-1 scoring."
                    )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="vpack_dense",
                        name="gw1b_fwht/rerank_r0_probe",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t_r0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )

    # ------------------------------------------------------------------
    # Group 2: Full 12-way L5 Matrix (encoder x compand x alpha)
    # ------------------------------------------------------------------
    for enc in L5_ENCODERS:
        for cm in L5_COMPAND_MODES:
            for am in L5_ALPHA_MODES:
                t0 = time.perf_counter()
                try:
                    l5_idx = CompressedVPackIndex.build(
                        docs_l5_small,
                        codec="l5_r4",
                        l5_encoder=enc,  # type: ignore[arg-type]
                        l5_compand_mode=cm,  # type: ignore[arg-type]
                        l5_alpha_mode=am,  # type: ignore[arg-type]
                        include_rerank_fp16=True,
                        use_metal=False,
                    )
                    sc_t = l5_idx.score_dense(queries, use_metal=False, fastscan=True)
                    sc_f = l5_idx.score_dense(queries, use_metal=False, fastscan=False)
                    fin_l5 = bool(np.all(np.isfinite(sc_t)) and np.all(np.isfinite(sc_f)))
                    diff_fs = float(np.max(np.abs(sc_t - sc_f))) if fin_l5 else float("nan")
                    p_ids, p_sc = l5_idx.search_dense(queries, k=k, rerank_top_r=20, use_metal=False)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok_res, msg = _check_finite_ordered_results(p_ids, p_sc, eff_l5_n, k, min_valid=min(k, eff_l5_n))
                    r10 = recall_at_k(p_ids, gt_l5_small, k)
                    sb, tb = vpack_bytes_per_vec(l5_idx)
                    status = (
                        "PASS"
                        if (
                            ok_res
                            and fin_l5
                            and math.isfinite(diff_fs)
                            and l5_idx.l5_compand_mode == cm
                            and diff_fs <= 1e-2
                            and r10 >= 0.70
                        )
                        else "FAIL"
                    )
                    add_cell(
                        ValidationCell(
                            group="l5_matrix",
                            name=f"l5_r4/{enc}/{cm}/{am}",
                            status=status,
                            recall_at_10=r10,
                            bytes_scanned_per_vec=sb,
                            total_bytes_per_vec=tb,
                            elapsed_ms=round(dt_ms, 2),
                            detail=f"N={eff_l5_n} fs_diff={diff_fs:.2e} {msg}",
                        )
                    )
                except Exception as exc:
                    add_cell(
                        ValidationCell(
                            group="l5_matrix",
                            name=f"l5_r4/{enc}/{cm}/{am}",
                            status="FAIL",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )

    # ------------------------------------------------------------------
    # Group 3: CPU Backends (ARM64 + x86_64 + portable_cpp) & max_threads
    # ------------------------------------------------------------------
    mach_l = str(isa.get("machine") or "").lower()
    if mach_l in ("x86_64", "amd64"):
        candidate_backends: list[str] = ["avx512", "avx2", "portable_cpp"]
    else:
        candidate_backends = ["neon", "neon_i8mm", "portable_cpp"]
    search_dense_params = set(inspect.signature(CompressedVPackIndex.search_dense).parameters)
    if "cpu_backend" not in search_dense_params or "max_threads" not in search_dense_params:
        findings.append(
            "API_GAP: CompressedVPackIndex.search_dense/score_dense do not accept explicit cpu_backend or "
            "max_threads kwargs (use FAST_SILICON_CPU_BACKEND env var or cpu_kernels direct fastscan APIs "
            "for matched-thread benchmarks)."
        )

    vp_pq = built_vpack_cpu.get("pq4d_c16")
    pq_blocks: Any = None
    q_rot_pq: Any = None
    q_const_pq: Any = None
    if vp_pq is not None:
        t_pq_setup = time.perf_counter()
        try:
            pq_blocks = vp_pq._get_pq4d_fastscan_blocks()
            q_rot_pq, _, _, q_const_pq = prepare_queries_cpu(queries, vp_pq.mu_f32, vp_pq._r1_f32, vp_pq._r2_f32)
        except Exception as exc:
            vp_pq = None
            pq_blocks = None
            q_rot_pq = None
            q_const_pq = None
            add_cell(
                ValidationCell(
                    group="cpu_backends",
                    name="backend_setup/pq4d_c16",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t_pq_setup) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    for be in candidate_backends:
        if be == "neon_i8mm" and not isa.get("arm_i8mm", False):
            add_cell(
                ValidationCell(
                    group="cpu_backends",
                    name=f"backend={be}",
                    status="SKIP",
                    detail="host does not report arm_i8mm support",
                )
            )
            continue
        if be == "neon" and not isa.get("arm_dotprod", False):
            add_cell(
                ValidationCell(
                    group="cpu_backends",
                    name=f"backend={be}",
                    status="SKIP",
                    detail="host does not report arm_dotprod support",
                )
            )
            continue
        if be == "avx2" and not (isa.get("x86_avx2") and isa.get("x86_popcnt") and isa.get("x86_xcr0_avx", True)):
            add_cell(
                ValidationCell(
                    group="cpu_backends",
                    name=f"backend={be}",
                    status="SKIP",
                    detail="host does not report x86 avx2+popcnt support",
                )
            )
            continue
        if be == "avx512" and not (
            isa.get("x86_avx512_vnni") and isa.get("x86_avx512_vpopcntdq") and isa.get("x86_xcr0_avx512", True)
        ):
            add_cell(
                ValidationCell(
                    group="cpu_backends",
                    name=f"backend={be}",
                    status="SKIP",
                    detail="host does not report x86 avx512_vnni+vpopcntdq support",
                )
            )
            continue

        for thr in (1, 2):
            t0 = time.perf_counter()
            try:
                resolved = ck.resolve_cpu_backend(be)
                c_idx = ri.CompactRetrievalIndex(docs, mode="int8", cpu_backend=be, max_threads=thr)  # type: ignore[arg-type]
                c_ids, c_sc = c_idx.search(queries, k=k)
                ok_c, msg_c = _check_finite_ordered_results(c_ids, c_sc, n_docs, k, min_valid=min(k, n_docs))
                r10_c = recall_at_k(c_ids, gt_ids, k)

                if vp_pq is not None and pq_blocks is not None and q_rot_pq is not None and q_const_pq is not None:
                    pq_ids, pq_sc = ck.pq4d_c16_topk_dense_fastscan(
                        q_rot_pq,
                        q_const_pq,
                        vp_pq.codebook_f32,
                        pq_blocks,
                        vp_pq.scale_bias_f16,
                        num_vectors=n_docs,
                        k=k,
                        raw_codes=vp_pq.codes_u32,
                        cpu_backend=be,  # type: ignore[arg-type]
                        max_threads=thr,
                    )
                    ok_pq, msg_pq = _check_finite_ordered_results(pq_ids, pq_sc, n_docs, k, min_valid=min(k, n_docs))
                    r10_pq = recall_at_k(pq_ids, gt_ids, k)
                else:
                    ok_pq, msg_pq, r10_pq = False, "pq4d_c16_missing", 0.0
                dt_ms = (time.perf_counter() - t0) * 1000.0
                sb, tb = compact_bytes_per_vec(c_idx)
                status = (
                    "PASS"
                    if (resolved == be and ok_c and ok_pq and r10_c >= 0.85 and r10_pq >= 0.45)
                    else "FAIL"
                )
                add_cell(
                    ValidationCell(
                        group="cpu_backends",
                        name=f"{be}/threads={thr}",
                        status=status,
                        recall_at_10=r10_c,
                        bytes_scanned_per_vec=sb,
                        total_bytes_per_vec=tb,
                        elapsed_ms=round(dt_ms, 2),
                        detail=f"resolved={resolved} compact_r10={r10_c:.4f} pq4d_r10={r10_pq:.4f} ({msg_c}/{msg_pq})",
                    )
                )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="cpu_backends",
                        name=f"{be}/threads={thr}",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )

    # ------------------------------------------------------------------
    # Group 4: CompactRetrievalIndex Modes (all 7 modes + Stage-3 fp16)
    # ------------------------------------------------------------------
    built_compact: dict[str, Any] = {}
    for mode in COMPACT_MODES:
        t0 = time.perf_counter()
        try:
            extra_kw: dict[str, Any] = {"is_mrl_trained": True, "mrl_dim": dim // 2} if mode == "mrl_int8" else {}
            c_idx = ri.CompactRetrievalIndex(docs, mode=mode, cpu_backend="auto", max_threads=2, **extra_kw)  # type: ignore[arg-type]
            built_compact[mode] = c_idx
            c_ids, c_sc = c_idx.search(queries, k=k, rerank_top_r=64)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok_res, msg = _check_finite_ordered_results(c_ids, c_sc, n_docs, k, min_valid=min(k, n_docs))
            r10 = recall_at_k(c_ids, gt_ids, k)
            sb, tb = compact_bytes_per_vec(c_idx)
            if mode in ("fp32", "fp16"):
                # Exact fp32 must be 1.0000; fp16 must be 1.0000 (or >= 0.99 on near-ties)
                req_floor = 1.0 if mode == "fp32" else 0.98
            elif mode == "mrl_int8":
                # Synthetic vectors are not MRL-trained, so prefix truncation loses half dimensions
                req_floor = 0.20
            elif mode in ("int8", "nf4_vqtbl"):
                req_floor = 0.80
            else:
                req_floor = 0.60
            status = "PASS" if (ok_res and r10 >= req_floor and tb >= sb > 0) else "FAIL"
            add_cell(
                ValidationCell(
                    group="compact_modes",
                    name=f"compact/{mode}",
                    status=status,
                    recall_at_10=r10,
                    bytes_scanned_per_vec=sb,
                    total_bytes_per_vec=tb,
                    elapsed_ms=round(dt_ms, 2),
                    detail=f"resolved_mode={c_idx.mode} dim={c_idx.dim} {msg}",
                )
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="compact_modes",
                    name=f"compact/{mode}",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # binary_int8 + Stage-3 FP16 rerank
    t0 = time.perf_counter()
    try:
        c_f16 = ri.CompactRetrievalIndex(
            docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="auto", max_threads=2
        )
        ids_f16, sc_f16 = c_f16.search(queries, k=k, rerank_top_r=64, rerank_top_f16=32)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ok_res, msg = _check_finite_ordered_results(ids_f16, sc_f16, n_docs, k, min_valid=min(k, n_docs))
        r10 = recall_at_k(ids_f16, gt_ids, k)
        sb, tb = compact_bytes_per_vec(c_f16)
        add_cell(
            ValidationCell(
                group="compact_modes",
                name="compact/binary_int8+rerank_fp16",
                status="PASS" if (ok_res and r10 >= 0.70 and tb > sb > 0) else "FAIL",
                recall_at_10=r10,
                bytes_scanned_per_vec=sb,
                total_bytes_per_vec=tb,
                elapsed_ms=round(dt_ms, 2),
                detail=f"rerank_top_f16=32 {msg}",
            )
        )
    except Exception as exc:
        add_cell(
            ValidationCell(
                group="compact_modes",
                name="compact/binary_int8+rerank_fp16",
                status="FAIL",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"{type(exc).__name__}: {exc}",
            )
        )

    # ------------------------------------------------------------------
    # Group 5: Filtered Search (allow_mask / allow_ids / allow_bitset)
    # ------------------------------------------------------------------
    n_allowed_50 = int(np.count_nonzero(allow_mask_50))
    compact_fast_path_live = 0
    compact_fallback_count = 0
    for mode, c_idx in built_compact.items():
        filt_floor = 1.0 if mode == "fp32" else (0.95 if mode == "fp16" else (0.20 if mode == "mrl_int8" else 0.55))
        for filt_kind in ("allow_mask", "allow_ids"):
            t0 = time.perf_counter()
            try:
                f_kw: dict[str, Any] = (
                    {"allow_mask": allow_mask_50} if filt_kind == "allow_mask" else {"allow_ids": allow_ids_50}
                )
                with _trace_compact_filtered_kernels(ck, ri) as called:
                    f_ids, f_sc = c_idx.search(queries, k=k, rerank_top_r=64, **f_kw)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                leaked = int(
                    sum(
                        1
                        for row in np.asarray(f_ids).tolist()
                        for did in row
                        if int(did) >= 0 and not bool(allow_mask_50[int(did)])
                    )
                )
                ok_res, msg = _check_finite_ordered_results(
                    f_ids, f_sc, n_docs, k, min_valid=min(k, n_allowed_50)
                )
                r10 = recall_at_k(f_ids, gt_filt_50, k)
                if any(used_bs for _, used_bs in called):
                    fpath = f"cpp_allow_bitset({called[0][0]})"
                    compact_fast_path_live += 1
                else:
                    fpath = "python_fallback"
                    compact_fallback_count += 1
                status = "PASS" if (ok_res and leaked == 0 and r10 >= filt_floor) else "FAIL"
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name=f"compact/{mode}/{filt_kind}",
                        status=status,
                        recall_at_10=r10,
                        elapsed_ms=round(dt_ms, 2),
                        filter_path=fpath,
                        leaked_disallowed=leaked,
                        detail=f"leaked={leaked} path={fpath} {msg}",
                    )
                )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name=f"compact/{mode}/{filt_kind}",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )

    findings.append(
        f"FILTER_AUDIT: CompactRetrievalIndex single-vector filtered C++ allow_bitset fast path is "
        f"{'LIVE' if compact_fast_path_live > 0 and compact_fallback_count == 0 else 'PARTIAL/DEAD'} "
        f"on this commit ({compact_fast_path_live} fast-path hits, {compact_fallback_count} fallbacks across 7 modes x 2 filter APIs)."
    )

    # Filtered vpack search: BOTH sparse subset (N=512, 50% -> n_allowed=256<=2048) AND dense C++ allow_bitset (N=2560, 85%)
    for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"):
        v_idx = built_vpack_cpu.get(codec)
        if v_idx is None:
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name=f"vpack/{codec}/sparse_filter50",
                    status="FAIL",
                    detail="base vpack index failed to build",
                )
            )
            continue
        t0 = time.perf_counter()
        try:
            with _trace_vpack_filtered_kernels(vp_mod, ck, ri) as v_called:
                f_ids, f_sc = v_idx.search_dense(
                    queries, k=k, rerank_top_r=40, use_metal=False, allow_mask=allow_mask_50
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            leaked = int(
                sum(
                    1
                    for row in np.asarray(f_ids).tolist()
                    for did in row
                    if int(did) >= 0 and not bool(allow_mask_50[int(did)])
                )
            )
            ok_res, msg = _check_finite_ordered_results(
                f_ids, f_sc, n_docs, k, min_valid=min(k, n_allowed_50)
            )
            r10 = recall_at_k(f_ids, gt_filt_50, k)
            fpath = v_called[0] if v_called else "general_stage1_mask"
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name=f"vpack/{codec}/sparse_filter50",
                    status="PASS" if (ok_res and leaked == 0 and r10 >= 0.45) else "FAIL",
                    recall_at_10=r10,
                    elapsed_ms=round(dt_ms, 2),
                    filter_path=fpath,
                    leaked_disallowed=leaked,
                    detail=f"N={n_docs} leaked={leaked} path={fpath} {msg}",
                )
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name=f"vpack/{codec}/sparse_filter50",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # Dense C++ allow_bitset verification on vpack (N=dense_filter_n > 2048 at 85% selectivity)
    df_n = max(2560, int(dense_filter_n))
    df_docs, df_q, _, _ = make_clustered_vectors(n_docs=df_n, dim=128, n_queries=4, seed=9091)
    df_mask = (np.arange(df_n) % 7) != 0  # ~85.7% allowed (>2048 and >25%)
    n_allowed_df = int(np.count_nonzero(df_mask))
    df_gt, _ = compute_exact_fp32_topk(df_docs, df_q, k=k, allow_mask=df_mask)
    df_floors = {"gw1b_fwht": 0.30, "pq4d_c16": 0.40, "e8_2b": 0.50, "l5_r4": 0.55}
    for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"):
        t0 = time.perf_counter()
        try:
            bkw: dict[str, Any] = {}
            if codec == "pq4d_c16":
                bkw["pq_iters"] = 6
            elif codec == "l5_r4":
                bkw.update({"l5_encoder": "B2_1x1", "l5_compand_mode": "dg_55_75", "l5_alpha_mode": "1a"})
            v_big = CompressedVPackIndex.build(
                df_docs, codec=codec, include_rerank_fp16=False, use_metal=False, **bkw  # type: ignore[arg-type]
            )
            with _trace_vpack_filtered_kernels(vp_mod, ck, ri) as v_called:
                f_ids, f_sc = v_big.search_dense(df_q, k=k, use_metal=False, allow_mask=df_mask)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            leaked = int(
                sum(
                    1
                    for row in np.asarray(f_ids).tolist()
                    for did in row
                    if int(did) >= 0 and not bool(df_mask[int(did)])
                )
            )
            ok_res, msg = _check_finite_ordered_results(
                f_ids, f_sc, df_n, k, min_valid=min(k, n_allowed_df)
            )
            r10 = recall_at_k(f_ids, df_gt, k)
            fpath = v_called[0] if v_called else "general_stage1_mask"
            req_r = df_floors[codec]
            if not ok_res or leaked > 0 or r10 < req_r:
                cell_status = "FAIL"
            elif fpath.startswith("cpp_bitset:"):
                cell_status = "PASS"
            else:
                cell_status = "WARN"
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name=f"vpack/{codec}/dense_bitset85",
                    status=cell_status,
                    recall_at_10=r10,
                    elapsed_ms=round(dt_ms, 2),
                    filter_path=fpath,
                    leaked_disallowed=leaked,
                    detail=f"N={df_n} leaked={leaked} path={fpath} {msg}",
                )
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name=f"vpack/{codec}/dense_bitset85",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # ------------------------------------------------------------------
    # Group 6: IVFPQ4DIndex (nlist x nprobe x rerank_k + filtered)
    # ------------------------------------------------------------------
    for nlist in (8, 16):
        t_ivf_b = time.perf_counter()
        try:
            ivf = IVFPQ4DIndex.build(
                docs,
                nlist=nlist,
                kmeans_iters=6,
                pq_iters=6,
                include_rerank_fp16=True,
                cpu_backend="auto",
                max_threads=2,
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="ivfpq4d",
                    name=f"ivfpq4d/nl={nlist}/build",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t_ivf_b) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        try:
            for nprobe in sorted({2, min(8, nlist), nlist}):
                for rerank_k in (0, 20, 64):
                    t0 = time.perf_counter()
                    try:
                        sc, ids = ivf.search(
                            queries, top_k=k, nprobe=nprobe, rerank_k=rerank_k, cpu_backend="auto", max_threads=2
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        ok_res, msg = _check_finite_ordered_results(ids, sc, n_docs, k, min_valid=min(k, n_docs))
                        r10 = recall_at_k(ids, gt_ids, k)
                        sb, tb = ivf_bytes_per_vec(ivf, nprobe=nprobe)
                        floor = 0.25 if nprobe <= 2 else (0.50 if rerank_k == 0 else 0.70)
                        status = "PASS" if (ok_res and r10 >= floor and tb >= sb > 0) else "FAIL"
                        add_cell(
                            ValidationCell(
                                group="ivfpq4d",
                                name=f"ivfpq4d/nl={nlist}/np={nprobe}/rk={rerank_k}",
                                status=status,
                                recall_at_10=r10,
                                bytes_scanned_per_vec=sb,
                                total_bytes_per_vec=tb,
                                elapsed_ms=round(dt_ms, 2),
                                detail=msg,
                            )
                        )
                    except Exception as exc:
                        add_cell(
                            ValidationCell(
                                group="ivfpq4d",
                                name=f"ivfpq4d/nl={nlist}/np={nprobe}/rk={rerank_k}",
                                status="FAIL",
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                detail=f"{type(exc).__name__}: {exc}",
                            )
                        )
            # Filtered IVFPQ4D check
            t0 = time.perf_counter()
            try:
                f_sc, f_ids = ivf.search(
                    queries, top_k=k, nprobe=min(8, nlist), rerank_k=64, allow_mask=allow_mask_50, max_threads=2
                )
                leaked = int(
                    sum(
                        1
                        for row in np.asarray(f_ids).tolist()
                        for did in row
                        if int(did) >= 0 and not bool(allow_mask_50[int(did)])
                    )
                )
                ok_res, msg = _check_finite_ordered_results(
                    f_ids, f_sc, n_docs, k, min_valid=min(k, n_allowed_50)
                )
                r10 = recall_at_k(f_ids, gt_filt_50, k)
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name=f"ivfpq4d/nl={nlist}/allow_mask",
                        status="PASS" if (ok_res and leaked == 0 and r10 >= 0.70) else "FAIL",
                        recall_at_10=r10,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        filter_path="ivf_allow_filter",
                        leaked_disallowed=leaked,
                        detail=f"leaked={leaked} {msg}",
                    )
                )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name=f"ivfpq4d/nl={nlist}/allow_mask",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
        finally:
            ivf.close()

    # ------------------------------------------------------------------
    # Group 7: Multi-Vector MaxSim (vpack all codecs, Compact doc_offsets, IVFMaxSimIndex)
    # ------------------------------------------------------------------
    ms_toks, ms_offs, ms_q = make_clustered_maxsim_corpus(
        n_docs=maxsim_docs,
        tokens_per_doc=maxsim_tokens_per_doc,
        dim=maxsim_dim,
        n_queries=4,
        q_tokens=maxsim_q_toks,
        seed=4242,
    )
    ms_gt_ids, _ = compute_exact_fp32_maxsim_topk(ms_toks, ms_offs, ms_q, k=k)
    ms_mask = (np.arange(maxsim_docs) % 2) == 0
    ms_bitset = ri.pack_allow_bitset(ms_mask, maxsim_docs)
    ms_gt_filt, _ = compute_exact_fp32_maxsim_topk(ms_toks, ms_offs, ms_q, k=k, allow_mask=ms_mask)

    for codec in VPACK_CODECS:
        build_kw_ms: dict[str, Any] = {}
        if codec == "pq4d_c16":
            build_kw_ms["pq_iters"] = 6
        elif codec == "l5_r4":
            build_kw_ms.update({"l5_encoder": "B2_1x1", "l5_compand_mode": "dg_55_75", "l5_alpha_mode": "1a"})
        t0 = time.perf_counter()
        try:
            ms_idx = CompressedVPackIndex.build(
                ms_toks,
                codec=codec,  # type: ignore[arg-type]
                doc_offsets=ms_offs,
                include_rerank_fp16=True,
                use_metal=False,
                **build_kw_ms,
            )
            sb, tb = vpack_bytes_per_vec(ms_idx)
            # Verify score_compressed_maxsim fastscan=True vs fastscan=False parity
            ms_sc_t = ri.score_compressed_maxsim(ms_idx, ms_q, use_metal=False, fastscan=True)
            ms_sc_f = ri.score_compressed_maxsim(ms_idx, ms_q, use_metal=False, fastscan=False)
            ms_fin = bool(np.all(np.isfinite(ms_sc_t)) and np.all(np.isfinite(ms_sc_f)))
            ms_fs_diff = float(np.max(np.abs(ms_sc_t - ms_sc_f))) if ms_fin else float("nan")
            ms_tol = 0.25 if codec == "pq4d_c16" else 1e-2
            if not ms_fin or not math.isfinite(ms_fs_diff):
                ms_p_status = "FAIL"
            elif ms_fs_diff <= ms_tol:
                ms_p_status = "PASS"
            else:
                ms_p_status = "WARN"
            add_cell(
                ValidationCell(
                    group="maxsim",
                    name=f"vpack_maxsim/{codec}/fastscan_parity",
                    status=ms_p_status,
                    bytes_scanned_per_vec=sb,
                    total_bytes_per_vec=tb,
                    detail=(
                        f"max_abs_diff={ms_fs_diff:.4g} (tol={ms_tol})"
                        if ms_fin and math.isfinite(ms_fs_diff)
                        else "non-finite scores"
                    ),
                )
            )
            qbits_ms = (1, 4) if codec == "gw1b_fwht" else (None,)
            for qb in qbits_ms:
                t1 = time.perf_counter()
                ids_m, sc_m = ri.search_compressed_maxsim(
                    ms_idx, ms_q, k=k, rerank_top_r=24, use_metal=False, query_bits=qb
                )
                dt_ms = (time.perf_counter() - t1) * 1000.0
                ok_res, msg = _check_finite_ordered_results(
                    ids_m, sc_m, maxsim_docs, k, min_valid=min(k, maxsim_docs)
                )
                r10 = recall_at_k(ids_m, ms_gt_ids, k)
                qb_tag = f"/q{qb}" if qb is not None else ""
                add_cell(
                    ValidationCell(
                        group="maxsim",
                        name=f"vpack_maxsim/{codec}{qb_tag}",
                        status="PASS" if (ok_res and r10 >= 0.50) else "FAIL",
                        recall_at_10=r10,
                        bytes_scanned_per_vec=sb,
                        total_bytes_per_vec=tb,
                        elapsed_ms=round(dt_ms, 2),
                        detail=msg,
                    )
                )
            # Filtered MaxSim with allow_bitset + allow_mask + allow_ids
            n_ms_allowed = int(np.count_nonzero(ms_mask))
            if codec in ("gw1b_fwht", "pq4d_c16"):
                for flabel, fkw in (
                    ("allow_mask", {"allow_mask": ms_mask}),
                    ("allow_ids", {"allow_ids": np.flatnonzero(ms_mask).astype(np.int32)}),
                    ("allow_bitset", {"allow_bitset": ms_bitset}),
                ):
                    t1 = time.perf_counter()
                    f_ids, f_sc = ri.search_compressed_maxsim(
                        ms_idx, ms_q, k=k, rerank_top_r=24, use_metal=False, **fkw
                    )
                    leaked = int(
                        sum(
                            1
                            for row in np.asarray(f_ids).tolist()
                            for did in row
                            if int(did) >= 0 and not bool(ms_mask[int(did)])
                        )
                    )
                    ok_res, msg = _check_finite_ordered_results(
                        f_ids, f_sc, maxsim_docs, k, min_valid=min(k, n_ms_allowed)
                    )
                    r10 = recall_at_k(f_ids, ms_gt_filt, k)
                    add_cell(
                        ValidationCell(
                            group="filtered_search",
                            name=f"vpack_maxsim/{codec}/{flabel}",
                            status="PASS" if (ok_res and leaked == 0 and r10 >= 0.50) else "FAIL",
                            recall_at_10=r10,
                            elapsed_ms=round((time.perf_counter() - t1) * 1000.0, 2),
                            filter_path=f"maxsim_{flabel}",
                            leaked_disallowed=leaked,
                            detail=f"leaked={leaked} {msg}",
                        )
                    )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="maxsim",
                    name=f"vpack_maxsim/{codec}",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # CompactRetrievalIndex with doc_offsets across all 4 window aggs (maxsim, hybrid, top2_mean, mean)
    win_q = ms_q[:, 0, :]  # single-vector queries against multi-window docs
    win_built: dict[str, Any] = {}
    for w_mode in ("fp32", "int8", "binary_int8"):
        t_wb = time.perf_counter()
        try:
            win_built[w_mode] = ri.CompactRetrievalIndex(ms_toks, doc_offsets=ms_offs, mode=w_mode, max_threads=2)  # type: ignore[arg-type]
        except Exception as exc:
            win_built[w_mode] = None
            add_cell(
                ValidationCell(
                    group="maxsim",
                    name=f"compact_windows/{w_mode}/build",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t_wb) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
    win_ref_fp32 = win_built.get("fp32")
    win_int8 = win_built.get("int8")
    win_bin = win_built.get("binary_int8")
    for agg in WINDOW_AGGS:
        if win_ref_fp32 is None:
            add_cell(
                ValidationCell(
                    group="maxsim",
                    name=f"compact_windows/fp32/agg={agg}",
                    status="FAIL",
                    detail="fp32 multi-window reference build failed",
                )
            )
            continue
        t_ref = time.perf_counter()
        try:
            gt_w_ids, _ = win_ref_fp32.search(win_q, k=k, agg=agg)  # type: ignore[arg-type]
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="maxsim",
                    name=f"compact_windows/fp32/agg={agg}",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t_ref) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        for label, c_obj in (("int8", win_int8), ("binary_int8", win_bin)):
            t0 = time.perf_counter()
            if c_obj is None:
                add_cell(
                    ValidationCell(
                        group="maxsim",
                        name=f"compact_windows/{label}/agg={agg}",
                        status="FAIL",
                        detail=f"{label} multi-window index build failed",
                    )
                )
                continue
            try:
                w_ids, w_sc = c_obj.search(win_q, k=k, agg=agg, rerank_top_r=32)  # type: ignore[arg-type]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ok_res, msg = _check_finite_ordered_results(
                    w_ids, w_sc, maxsim_docs, k, min_valid=min(k, maxsim_docs)
                )
                r10 = recall_at_k(w_ids, gt_w_ids, k)
                sb, tb = compact_bytes_per_vec(c_obj)
                floor = 0.85 if label == "int8" else 0.60
                add_cell(
                    ValidationCell(
                        group="maxsim",
                        name=f"compact_windows/{label}/agg={agg}",
                        status="PASS" if (ok_res and r10 >= floor) else "FAIL",
                        recall_at_10=r10,
                        bytes_scanned_per_vec=sb,
                        total_bytes_per_vec=tb,
                        elapsed_ms=round(dt_ms, 2),
                        detail=msg,
                    )
                )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="maxsim",
                        name=f"compact_windows/{label}/agg={agg}",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )

    # Multi-window filtered search (honestly report subset-copy fallback + check finite/recall)
    t0 = time.perf_counter()
    if win_ref_fp32 is None or win_int8 is None:
        add_cell(
            ValidationCell(
                group="filtered_search",
                name="compact_windows/int8/allow_mask",
                status="FAIL",
                detail="multi-window reference or int8 index build failed",
            )
        )
    else:
        try:
            gt_wf_ids, _ = win_ref_fp32.search(win_q, k=k, agg="maxsim", allow_mask=ms_mask)
            with _trace_compact_filtered_kernels(ck, ri) as w_called:
                wf_ids, wf_sc = win_int8.search(win_q, k=k, agg="maxsim", allow_mask=ms_mask)
            w_leaked = int(
                sum(1 for row in np.asarray(wf_ids).tolist() for did in row if int(did) >= 0 and not bool(ms_mask[int(did)]))
            )
            ok_wf, msg_wf = _check_finite_ordered_results(
                wf_ids, wf_sc, maxsim_docs, k, min_valid=min(k, int(np.count_nonzero(ms_mask)))
            )
            wf_r10 = recall_at_k(wf_ids, gt_wf_ids, k)
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name="compact_windows/int8/allow_mask",
                    status="PASS" if (ok_wf and w_leaked == 0 and wf_r10 >= 0.85) else "FAIL",
                    recall_at_10=wf_r10,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    filter_path="multi_window_subset_copy_fallback",
                    leaked_disallowed=w_leaked,
                    detail=f"leaked={w_leaked} kernel_calls={len(w_called)} {msg_wf} (multi-window copies allowed windows)",
                )
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="filtered_search",
                    name="compact_windows/int8/allow_mask",
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # IVFMaxSimIndex
    t_ims_b = time.perf_counter()
    ivf_ms: Any = None
    try:
        ivf_ms = IVFMaxSimIndex.build(
            ms_toks,
            ms_offs,
            nlist=16,
            kmeans_iters=6,
            pq_iters=6,
            include_rerank_fp16=True,
            cpu_backend="auto",
            max_threads=2,
        )
    except Exception as exc:
        add_cell(
            ValidationCell(
                group="maxsim",
                name="ivf_maxsim/build",
                status="FAIL",
                elapsed_ms=round((time.perf_counter() - t_ims_b) * 1000.0, 2),
                detail=f"{type(exc).__name__}: {exc}",
            )
        )
    if ivf_ms is not None:
        try:
            for nprobe in (4, 16):
                t0 = time.perf_counter()
                try:
                    sc_im, id_im = ivf_ms.search(ms_q, top_k=k, nprobe=nprobe, rerank_k=24, max_threads=2)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok_res, msg = _check_finite_ordered_results(
                        id_im, sc_im, maxsim_docs, k, min_valid=min(k, maxsim_docs)
                    )
                    r10 = recall_at_k(id_im, ms_gt_ids, k)
                    sb, tb = ivf_bytes_per_vec(ivf_ms, nprobe=nprobe)
                    add_cell(
                        ValidationCell(
                            group="maxsim",
                            name=f"ivf_maxsim/nl=16/np={nprobe}",
                            status="PASS" if (ok_res and r10 >= 0.45) else "FAIL",
                            recall_at_10=r10,
                            bytes_scanned_per_vec=sb,
                            total_bytes_per_vec=tb,
                            elapsed_ms=round(dt_ms, 2),
                            detail=msg,
                        )
                    )
                except Exception as exc:
                    add_cell(
                        ValidationCell(
                            group="maxsim",
                            name=f"ivf_maxsim/nl=16/np={nprobe}",
                            status="FAIL",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
            t0 = time.perf_counter()
            try:
                fsc_im, fid_im = ivf_ms.search(
                    ms_q, top_k=k, nprobe=8, rerank_k=24, allow_mask=ms_mask, max_threads=2
                )
                im_leaked = int(
                    sum(
                        1
                        for row in np.asarray(fid_im).tolist()
                        for did in row
                        if int(did) >= 0 and not bool(ms_mask[int(did)])
                    )
                )
                ok_res, msg = _check_finite_ordered_results(
                    fid_im, fsc_im, maxsim_docs, k, min_valid=min(k, int(np.count_nonzero(ms_mask)))
                )
                r10 = recall_at_k(fid_im, ms_gt_filt, k)
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name="ivf_maxsim/allow_mask",
                        status="PASS" if (ok_res and im_leaked == 0 and r10 >= 0.50) else "FAIL",
                        recall_at_10=r10,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        filter_path="ivf_maxsim_allow_filter",
                        leaked_disallowed=im_leaked,
                        detail=f"leaked={im_leaked} {msg}",
                    )
                )
            except Exception as exc:
                add_cell(
                    ValidationCell(
                        group="filtered_search",
                        name="ivf_maxsim/allow_mask",
                        status="FAIL",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
        finally:
            ivf_ms.close()

    # ------------------------------------------------------------------
    # Group 8: Explicit Bytes-Per-Vector Accounting Invariants
    # ------------------------------------------------------------------
    expected_vpack_scan = {
        "gw1b_fwht": float(dim // 8 + 2),
        "pq4d_c16": float(dim // 8 + 4),
        "e8_2b": float(dim // 4 + 4),
        "l5_r4": float(vp_mod.l5_r4_words_per_vec(dim) * 4 + 4),
    }
    for codec, exp_scan in expected_vpack_scan.items():
        v_obj = built_vpack_cpu.get(codec)
        if v_obj is None:
            add_cell(ValidationCell(group="bytes_accounting", name=f"vpack/{codec}", status="FAIL", detail="missing index"))
            continue
        sb, tb = vpack_bytes_per_vec(v_obj)
        exp_tot_min = exp_scan + float(dim * 2)  # includes rerank_fp16
        ok_b = abs(sb - exp_scan) <= 0.5 and tb >= exp_tot_min - 0.5
        add_cell(
            ValidationCell(
                group="bytes_accounting",
                name=f"vpack/{codec}",
                status="PASS" if ok_b else "FAIL",
                bytes_scanned_per_vec=sb,
                total_bytes_per_vec=tb,
                detail=f"expected_scan={exp_scan:.1f} expected_tot>={exp_tot_min:.1f}",
            )
        )
    expected_compact_bytes = {
        "fp32": (float(dim * 4), float(dim * 4)),
        "fp16": (float(dim * 2), float(dim * 2)),
        "int8": (float(dim + 2), float(dim + 2)),
        "mrl_int8": (float(dim // 2 + 2), float(dim // 2 + 2)),
        "binary_int8": (float(dim // 8), float(dim // 8 + dim + 2)),
        "nf4_vqtbl": (float(dim // 2 + 2), float(dim // 2 + 2)),
        "binary_nf4": (float(dim // 8), float(dim // 8 + dim // 2 + 2)),
    }
    for mode, (exp_s, exp_t) in expected_compact_bytes.items():
        c_obj = built_compact.get(mode)
        if c_obj is None:
            add_cell(ValidationCell(group="bytes_accounting", name=f"compact/{mode}", status="FAIL", detail="missing index"))
            continue
        sb, tb = compact_bytes_per_vec(c_obj)
        ok_b = abs(sb - exp_s) <= 0.5 and abs(tb - exp_t) <= 0.5
        add_cell(
            ValidationCell(
                group="bytes_accounting",
                name=f"compact/{mode}",
                status="PASS" if ok_b else "FAIL",
                bytes_scanned_per_vec=sb,
                total_bytes_per_vec=tb,
                detail=f"expected_scan={exp_s:.1f} expected_tot={exp_t:.1f}",
            )
        )

    # ------------------------------------------------------------------
    # Group 9: Optional Metal Validation (--metal only!)
    # ------------------------------------------------------------------
    if use_metal:
        if not vp_mod.metal_available():
            add_cell(
                ValidationCell(
                    group="metal",
                    name="metal_available",
                    status="SKIP",
                    detail="MLX/Metal unavailable on this host",
                )
            )
        else:
            for codec in VPACK_CODECS:
                v_idx = built_vpack_cpu.get(codec)
                if v_idx is None:
                    add_cell(ValidationCell(group="metal", name=f"metal/{codec}", status="FAIL", detail="missing base index"))
                    continue
                qb_list = (1, 4) if codec == "gw1b_fwht" else (4,)
                for qb in qb_list:
                    t0 = time.perf_counter()
                    try:
                        sc_m = v_idx.score_dense(queries, use_metal=True, query_bits=qb)
                        sc_c = v_idx.score_dense(queries, use_metal=False, query_bits=qb)
                        ids_m, s_m = v_idx.search_dense(queries, k=k, rerank_top_r=32, use_metal=True, query_bits=qb)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        ok_res, msg = _check_finite_ordered_results(ids_m, s_m, n_docs, k, min_valid=min(k, n_docs))
                        m_fin = bool(np.all(np.isfinite(sc_m)) and np.all(np.isfinite(sc_c)))
                        diff = float(np.max(np.abs(sc_m - sc_c))) if m_fin else float("nan")
                        r10 = recall_at_k(ids_m, gt_ids, k)
                        sb, tb = vpack_bytes_per_vec(v_idx)
                        tol = 0.15 if codec == "pq4d_c16" else 0.05
                        if not ok_res or r10 < 0.70 or not m_fin or not math.isfinite(diff):
                            m_status = "FAIL"
                        elif diff <= tol:
                            m_status = "PASS"
                        else:
                            m_status = "WARN"
                        add_cell(
                            ValidationCell(
                                group="metal",
                                name=f"metal/{codec}/q{qb}",
                                status=m_status,
                                recall_at_10=r10,
                                bytes_scanned_per_vec=sb,
                                total_bytes_per_vec=tb,
                                elapsed_ms=round(dt_ms, 2),
                                detail=(
                                    f"cpu_metal_max_diff={diff:.4g} {msg}"
                                    if m_fin and math.isfinite(diff)
                                    else f"non-finite scores {msg}"
                                ),
                            )
                        )
                    except Exception as exc:
                        add_cell(
                            ValidationCell(
                                group="metal",
                                name=f"metal/{codec}/q{qb}",
                                status="FAIL",
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                detail=f"{type(exc).__name__}: {exc}",
                            )
                        )

    # ------------------------------------------------------------------
    # Group 10: Negative / Fail-Closed Setting Combos
    # ------------------------------------------------------------------
    gw_ref = built_vpack_cpu.get("gw1b_fwht")
    c_int8 = built_compact.get("int8")
    bad_cases: list[tuple[str, Callable[[], Any], bool]] = [
        ("vpack/invalid_codec", lambda: CompressedVPackIndex.build(docs[:32], codec="bogus", use_metal=False), False),  # type: ignore[arg-type]
        ("vpack/invalid_dim_100", lambda: CompressedVPackIndex.build(np.ones((16, 100), dtype=np.float32), codec="gw1b_fwht", use_metal=False), False),
        ("vpack/non_l5_with_compand", lambda: CompressedVPackIndex.build(docs[:32], codec="e8_2b", l5_compand_mode="dg_55_75", use_metal=False), False),
        ("vpack/invalid_l5_compand", lambda: CompressedVPackIndex.build(docs[:32], codec="l5_r4", l5_compand_mode="bogus", use_metal=False), False),  # type: ignore[arg-type]
        ("vpack/invalid_l5_alpha", lambda: CompressedVPackIndex.build(docs[:32], codec="l5_r4", l5_alpha_mode="9a", use_metal=False), False),  # type: ignore[arg-type]
        ("vpack/invalid_l5_encoder", lambda: CompressedVPackIndex.build(docs[:32], codec="l5_r4", l5_encoder="bogus", use_metal=False), False),  # type: ignore[arg-type]
        ("vpack/bad_doc_offsets", lambda: CompressedVPackIndex.build(docs[:16], codec="gw1b_fwht", doc_offsets=[0, 5, 10], use_metal=False), False),
        ("compact/invalid_mode", lambda: ri.CompactRetrievalIndex(docs[:32], mode="bogus"), False),  # type: ignore[arg-type]
        ("compact/invalid_agg", lambda: ri.CompactRetrievalIndex(docs[:32], mode="int8", agg="bogus"), False),  # type: ignore[arg-type]
        ("compact/invalid_backend", lambda: ri.CompactRetrievalIndex(docs[:32], mode="int8", cpu_backend="bogus"), False),  # type: ignore[arg-type]
        ("ivfpq4d/invalid_nlist0", lambda: IVFPQ4DIndex.build(docs[:32], nlist=0), False),
    ]
    if gw_ref is not None:
        bad_cases.extend(
            [
                ("vpack/score_dense_bad_qbits", lambda: gw_ref.score_dense(queries[:1], query_bits=2, use_metal=False), False),
                ("vpack/search_dense_k0", lambda: gw_ref.search_dense(queries[:1], k=0, use_metal=False), False),
                ("vpack/both_allow_ids_and_mask", lambda: gw_ref.search_dense(queries[:1], k=5, allow_ids=[0, 1], allow_mask=allow_mask_50, use_metal=False), False),
                ("vpack/maxsim_missing_offsets", lambda: gw_ref.search_maxsim(ms_q[:1], k=5, use_metal=False), False),
                # Known API gaps on 3fce8f2 surfaced honestly as WARN if still unfixed:
                ("vpack/search_dense_bad_qbits", lambda: gw_ref.search_dense(queries[:1], k=5, query_bits=2, use_metal=False), True),
                ("vpack/search_dense_neg_rerank_r", lambda: gw_ref.search_dense(queries[:1], k=5, rerank_top_r=-1, use_metal=False), True),
            ]
        )
    if c_int8 is not None:
        bad_cases.extend(
            [
                ("compact/invalid_k0", lambda: c_int8.search(queries[:1], k=0), False),
                ("compact/bad_allow_mask_len", lambda: c_int8.search(queries[:1], k=5, allow_mask=np.ones(7, dtype=bool)), False),
                ("compact/both_allow_ids_and_mask", lambda: c_int8.search(queries[:1], k=5, allow_ids=[0, 1], allow_mask=allow_mask_50), False),
            ]
        )
    for case_name, fn, warn_only in bad_cases:
        t0 = time.perf_counter()
        try:
            fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            status = "WARN" if warn_only else "FAIL"
            detail = "DID NOT RAISE ValueError (silently accepted invalid setting)"
            if warn_only:
                findings.append(f"REAL_BUG: {case_name} did not raise ValueError on invalid input!")
            add_cell(
                ValidationCell(
                    group="negative_fail_closed",
                    name=case_name,
                    status=status,
                    elapsed_ms=round(dt_ms, 2),
                    detail=detail,
                )
            )
        except ValueError as exc:
            add_cell(
                ValidationCell(
                    group="negative_fail_closed",
                    name=case_name,
                    status="PASS",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"ValueError: {str(exc)[:80]}",
                )
            )
        except Exception as exc:
            add_cell(
                ValidationCell(
                    group="negative_fail_closed",
                    name=case_name,
                    status="FAIL",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"Unexpected {type(exc).__name__}: {exc}",
                )
            )

    assert_zero_mlx(allow_metal=use_metal)
    elapsed_s = round(time.perf_counter() - t_total_start, 3)

    counts = {
        "total": len(cells),
        "pass": sum(1 for c in cells if c.status == "PASS"),
        "warn": sum(1 for c in cells if c.status == "WARN"),
        "fail": sum(1 for c in cells if c.status == "FAIL"),
        "skip": sum(1 for c in cells if c.status == "SKIP"),
    }
    verdict = "FAIL" if counts["fail"] > 0 else ("WARN" if counts["warn"] > 0 else "PASS")
    return sanitize_receipt_obj(
        {
            "schema_version": SCHEMA_VERSION,
            "host": host,
            "config": {
                "n_docs": int(n_docs),
                "dim": int(dim),
                "n_queries": int(n_queries),
                "k": int(k),
                "l5_matrix_n": int(eff_l5_n),
                "dense_filter_n": int(df_n),
                "maxsim_docs": int(maxsim_docs),
                "maxsim_tokens_per_doc": int(maxsim_tokens_per_doc),
                "use_metal": bool(use_metal),
            },
            "elapsed_s": elapsed_s,
            "summary": {**counts, "verdict": verdict},
            "findings": findings,
            "cells": [c.to_dict() for c in cells],
        }
    )


def format_validator_table(report: Mapping[str, Any]) -> str:
    """Format a scannable console summary table for `bench_vpack_peers.py validate`."""
    lines: list[str] = []
    host = report.get("host", {})
    summary = report.get("summary", {})
    lines.append(
        f"VPack Quick Settings Validator | chip={host.get('chip')} | "
        f"branch={host.get('branch')}@{host.get('commit')} | elapsed={report.get('elapsed_s')}s"
    )
    lines.append(
        f"Summary: {summary.get('verdict')} "
        f"(PASS={summary.get('pass')} WARN={summary.get('warn')} "
        f"FAIL={summary.get('fail')} SKIP={summary.get('skip')} TOTAL={summary.get('total')})"
    )
    lines.append("")
    hdr = f"{'GROUP':20s} {'CELL':40s} {'STAT':4s} {'R@10':6s} {'SCAN B':7s} {'TOT B':7s} {'MS':7s} DETAIL"
    lines.append(hdr)
    lines.append("-" * min(132, max(len(hdr) + 12, 108)))
    for cell in report.get("cells", []):
        r10_s = "-" if cell.get("recall_at_10") is None else f"{float(cell['recall_at_10']):.4f}"
        sb_s = "-" if cell.get("bytes_scanned_per_vec") is None else f"{float(cell['bytes_scanned_per_vec']):.1f}"
        tb_s = "-" if cell.get("total_bytes_per_vec") is None else f"{float(cell['total_bytes_per_vec']):.1f}"
        ms_s = f"{float(cell.get('elapsed_ms', 0.0)):.2f}"
        detail = str(cell.get("detail", ""))
        lines.append(
            f"{str(cell.get('group', ''))[:20]:20s} "
            f"{str(cell.get('name', ''))[:40]:40s} "
            f"{str(cell.get('status', ''))[:4]:4s} "
            f"{r10_s:6s} {sb_s:7s} {tb_s:7s} {ms_s:7s} {detail}"
        )
    findings = report.get("findings") or []
    if findings:
        lines.append("")
        lines.append("Surfaced Findings & Audit Notes:")
        for item in findings:
            lines.append(f"  - {item}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# VPack / Compact / IVFPQ4D / MaxSim Benchmark Runner (`run-vpack`)
# ---------------------------------------------------------------------------


def _vpack_cpu_search_with_threads(
    idx: Any,
    queries: np.ndarray,
    *,
    k: int,
    rerank_top_r: int,
    query_bits: int,
    fastscan: bool,
    cpu_backend: str,
    max_threads: int,
    ck_mod: Any,
    vp_mod: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CPU `.vpack v3` search with explicit `cpu_backend` & `max_threads` (timing `prepare_queries_cpu`!)."""
    q2 = np.asarray(queries, dtype=np.float32)
    was_1d = q2.ndim == 1
    if was_1d:
        q2 = q2[None, :]
    q_norm = vp_mod.l2_normalize_f32(q2)
    q_n = int(q_norm.shape[0])
    n_vecs = int(idx.num_vectors)
    eff_k = min(int(k), n_vecs)
    rr_store = idx.rerank_fp16 if int(rerank_top_r) > 0 else None
    eff_r = min(max(eff_k, int(rerank_top_r)), n_vecs) if rr_store is not None else eff_k

    q_rot, q_bits, q_nrm, q_const = vp_mod.prepare_queries_cpu(q_norm, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    codec = str(idx.codec)
    if fastscan:
        if codec == "pq4d_c16":
            cand_ids, cand_sc = ck_mod.pq4d_c16_topk_dense_fastscan(
                q_rot,
                q_const,
                idx.codebook_f32,
                idx._get_pq4d_fastscan_blocks(),
                idx.scale_bias_f16,
                num_vectors=n_vecs,
                k=eff_r,
                raw_codes=idx.codes_u32,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif codec == "gw1b_fwht" and int(query_bits) == 4:
            q_planes, q_delta = vp_mod.quantize_query_4bit_planes_cpu(q_rot)
            cand_ids, cand_sc = ck_mod.gw1b_4bq_topk_dense_fast(
                q_planes,
                q_delta,
                q_const,
                idx.codes_u32,
                idx.norms_f16,
                idx.dim,
                k=eff_r,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif codec == "gw1b_fwht":
            cand_ids, cand_sc = ck_mod.gw1b_1bq_topk_dense(
                q_bits,
                q_nrm,
                q_const,
                idx.codes_u32,
                idx.norms_f16,
                idx.dim,
                k=eff_r,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif codec == "e8_2b":
            cand_ids, cand_sc = ck_mod.e8_2b_topk_dense_fastscan(
                q_rot,
                q_const,
                idx.codes_u32,
                idx.scale_bias_f16,
                k=eff_r,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        else:
            cand_ids, cand_sc = ck_mod.l5_r4_topk_dense_fastscan(
                q_rot,
                q_const,
                idx.codes_u32,
                idx.scale_bias_f16,
                k=eff_r,
                compand_mode=idx.l5_compand_mode,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
    else:
        if codec == "pq4d_c16":
            s1 = vp_mod.pq4d_c16_score_dense_cpu(q_rot, q_const, idx.codebook_f32, idx.codes_u32, idx.scale_bias_f16)
        elif codec == "gw1b_fwht" and int(query_bits) == 4:
            q_planes, q_delta = vp_mod.quantize_query_4bit_planes_cpu(q_rot)
            s1 = vp_mod.gw1b_4bq_score_dense_cpu(q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, idx.dim)
        elif codec == "gw1b_fwht":
            s1 = vp_mod.gw1b_score_dense_cpu(
                q_bits,
                q_nrm,
                q_const,
                idx.codes_u32,
                idx.norms_f16,
                idx.dim,
                use_fastscan=False,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif codec == "e8_2b":
            s1 = vp_mod.e8_2b_score_dense_cpu(
                q_rot, q_const, idx.codes_u32, idx.scale_bias_f16, use_fastscan=False, cpu_backend=cpu_backend, max_threads=max_threads
            )
        else:
            s1 = vp_mod.l5_r4_score_dense_cpu(
                q_rot,
                q_const,
                idx.codes_u32,
                idx.scale_bias_f16,
                compand_mode=idx.l5_compand_mode,
                use_fastscan=False,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        cand_ids = np.empty((q_n, eff_r), dtype=np.int32)
        cand_sc = np.empty((q_n, eff_r), dtype=np.float32)
        for qi in range(q_n):
            row = s1[qi]
            part = np.argpartition(-row, eff_r - 1)[:eff_r].astype(np.int32) if eff_r < n_vecs else np.arange(n_vecs, dtype=np.int32)
            order = np.lexsort((part, -row[part]))[:eff_r]
            cand_ids[qi] = part[order]
            cand_sc[qi] = row[part[order]]

    if rr_store is None:
        out_i = np.full((q_n, int(k)), -1, dtype=np.int32)
        out_s = np.full((q_n, int(k)), -1e30, dtype=np.float32)
        take = min(eff_k, int(cand_ids.shape[1]))
        if take > 0:
            out_i[:, :take] = cand_ids[:, :take]
            out_s[:, :take] = cand_sc[:, :take]
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    out_i = np.full((q_n, int(k)), -1, dtype=np.int32)
    out_s = np.full((q_n, int(k)), -1e30, dtype=np.float32)
    for qi in range(q_n):
        cids = cand_ids[qi, :eff_r]
        cids = cids[cids >= 0]
        if cids.size == 0:
            continue
        q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
        rsc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
        take = min(eff_k, int(cids.size))
        order = np.lexsort((cids, -rsc))[:take]
        out_i[qi, :take] = cids[order]
        out_s[qi, :take] = rsc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def run_vpack_benchmarks(
    data_dir: Path | str,
    *,
    jsonl_out: Path | str | None = None,
    preset: str = "smoke",
    threads: int = 0,
    cpu_backend: str = "auto",
    use_metal: bool = False,
    repeats: int = 3,
    q1_samples: int = 32,
    include_maxsim: bool = True,
    include_filtered: bool = True,
    l5_max_docs: int = 4096,
) -> list[dict[str, Any]]:
    """Run vpack / CompactRetrievalIndex / IVFPQ4DIndex / MaxSim benchmarks and emit JSONL rows."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"preset must be one of {VALID_PRESETS}, got {preset!r}")
    assert_zero_mlx(allow_metal=use_metal)
    _ensure_fast_shared_importable()

    from fast_shared import cpu_kernels as ck  # noqa: PLC0415
    from fast_shared import retrieval_index as ri  # noqa: PLC0415
    from fast_shared import vpack_compressed as vp_mod  # noqa: PLC0415
    from fast_shared.vpack_compressed import CompressedVPackIndex  # noqa: PLC0415
    from fast_shared.vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex  # noqa: PLC0415

    host = detect_host_metadata()
    eff_threads = int(threads) if int(threads) > 0 else default_matched_threads(host)
    resolved_be = ck.resolve_cpu_backend(cpu_backend)  # type: ignore[arg-type]
    bundle = load_dataset_bundle(data_dir)
    corpus: np.ndarray = bundle["corpus"]
    queries: np.ndarray = bundle["queries"]
    gt_ids: np.ndarray = bundle["gt_ids"]
    qrels = bundle.get("qrels")
    dataset_tag = str(bundle["dataset"])
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    n_queries = int(queries.shape[0])
    k = int(gt_ids.shape[1])
    rows: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        rows.append(row)
        append_jsonl_row(jsonl_out, row)

    def eval_dense_arm(
        *,
        engine: str,
        config: str,
        device: str,
        backend: str,
        search_batch_fn: Callable[[np.ndarray], np.ndarray],
        bytes_scanned: float,
        total_bytes: float,
        build_s: float,
        params: Mapping[str, Any],
        family: str = "dense",
        eval_gt: np.ndarray | None = None,
        eval_queries: np.ndarray | None = None,
        eval_n_docs: int | None = None,
        eval_qrels: Any = None,
    ) -> None:
        q_use = queries if eval_queries is None else eval_queries
        gt_use = gt_ids if eval_gt is None else eval_gt
        nd_use = n_docs if eval_n_docs is None else int(eval_n_docs)
        q_cnt = int(q_use.shape[0])

        pred_all = search_batch_fn(q_use)
        r10 = recall_at_k(pred_all, gt_use, k)
        ndcg = ndcg_at_k(pred_all, eval_qrels if eval_qrels is not None else (qrels if eval_gt is None else None), k)

        # Q=1 latency series
        t_q1 = measure_q1_latency_series(
            lambda qi: search_batch_fn(q_use[qi : qi + 1]),
            q_cnt,
            warmup=2,
            max_timed_queries=min(q_cnt, int(q1_samples)),
        )
        emit(
            make_benchmark_row(
                engine=engine,
                config=config,
                family=family,
                device=device,
                backend=backend,
                host=host,
                dataset=dataset_tag,
                n_docs=nd_use,
                dim=dim,
                batch_q=1,
                threads=eff_threads,
                k=k,
                recall_at_10=r10,
                ndcg_at_10=ndcg,
                qps=t_q1["qps"],
                p50_ms=t_q1["p50_ms"],
                p99_ms=t_q1["p99_ms"],
                batch_p50_ms=t_q1["batch_p50_ms"],
                bytes_scanned_per_vec=bytes_scanned,
                total_bytes_per_vec=total_bytes,
                build_s=build_s,
                params=params,
            )
        )

        # Batched throughput (Q=n_queries, up to 1000)
        if q_cnt > 1:
            t_qb = measure_latency_and_qps(
                lambda: search_batch_fn(q_use),
                q_cnt,
                warmup=1,
                repeats=max(2, int(repeats)),
            )
            emit(
                make_benchmark_row(
                    engine=engine,
                    config=config,
                    family=family,
                    device=device,
                    backend=backend,
                    host=host,
                    dataset=dataset_tag,
                    n_docs=nd_use,
                    dim=dim,
                    batch_q=q_cnt,
                    threads=eff_threads,
                    k=k,
                    recall_at_10=r10,
                    ndcg_at_10=ndcg,
                    qps=t_qb["qps"],
                    p50_ms=t_qb["p50_ms"],
                    p99_ms=t_qb["p99_ms"],
                    batch_p50_ms=t_qb["batch_p50_ms"],
                    bytes_scanned_per_vec=bytes_scanned,
                    total_bytes_per_vec=total_bytes,
                    build_s=build_s,
                    params=params,
                )
            )

    # 1. Exact NumPy float32 reference
    fp32_b = float(dim * 4)
    eval_dense_arm(
        engine="numpy_exact",
        config="fp32_exact",
        device="cpu",
        backend="numpy",
        search_batch_fn=lambda qv: compute_exact_fp32_topk(corpus, qv, k=k)[0],
        bytes_scanned=fp32_b,
        total_bytes=fp32_b,
        build_s=0.0,
        params={
            "exact": True,
            "actual_threads": "blas_default",
            "thread_cap_note": "NumPy BLAS matmul uses system BLAS thread pool",
        },
    )

    # Rerank depths by preset
    if preset == "smoke":
        rerank_depths = (0, 20, 50, 100)
        compact_modes_run: Sequence[str] = ("fp32", "fp16", "int8", "binary_int8", "nf4_vqtbl", "binary_nf4")
        ivf_nlists = (min(128, max(16, n_docs // 128)),)
        ivf_nprobes = (4, 16)
        ivf_rks = (0, 64, 128)
    elif preset == "standard":
        rerank_depths = (0, 10, 20, 50, 100, 200)
        compact_modes_run = ("fp32", "fp16", "int8", "mrl_int8", "binary_int8", "nf4_vqtbl", "binary_nf4")
        ivf_nlists = (min(256, max(16, n_docs // 128)),)
        ivf_nprobes = (4, 8, 16, 32)
        ivf_rks = (0, 50, 100, 200)
    else:
        rerank_depths = (0, 10, 20, 50, 100, 200)
        compact_modes_run = COMPACT_MODES
        ivf_nlists = sorted({min(128, max(16, n_docs // 160)), min(256, max(32, n_docs // 80))})
        ivf_nprobes = (2, 4, 8, 16, 32, 64)
        ivf_rks = (0, 20, 50, 100, 200)

    # 2. CompactRetrievalIndex arms
    for mode in compact_modes_run:
        t0 = time.perf_counter()
        kw: dict[str, Any] = {"is_mrl_trained": True, "mrl_dim": dim // 2} if mode == "mrl_int8" else {}
        c_idx = ri.CompactRetrievalIndex(
            corpus, mode=mode, cpu_backend=resolved_be, max_threads=eff_threads, **kw  # type: ignore[arg-type]
        )
        build_s = time.perf_counter() - t0
        sb, tb = compact_bytes_per_vec(c_idx)
        if mode in ("binary_int8", "binary_nf4"):
            r_sweep = [r for r in rerank_depths if r > 0] or [50, 100]
            for r_val in r_sweep:
                eval_dense_arm(
                    engine="compact",
                    config=f"{mode}/R={r_val}",
                    device="cpu",
                    backend=resolved_be,
                    search_batch_fn=lambda qv, obj=c_idx, rr=r_val: obj.search(qv, k=k, rerank_top_r=rr)[0],
                    bytes_scanned=sb,
                    total_bytes=tb,
                    build_s=build_s,
                    params={"mode": mode, "rerank_top_r": r_val},
                )
        else:
            eval_dense_arm(
                engine="compact",
                config=mode,
                device="cpu",
                backend=resolved_be,
                search_batch_fn=lambda qv, obj=c_idx: obj.search(qv, k=k)[0],
                bytes_scanned=sb,
                total_bytes=tb,
                build_s=build_s,
                params={"mode": mode},
            )
        del c_idx

    # Compact binary_int8 + Stage-3 FP16 rerank
    t0 = time.perf_counter()
    c_f16 = ri.CompactRetrievalIndex(
        corpus, mode="binary_int8", include_rerank_fp16=True, cpu_backend=resolved_be, max_threads=eff_threads  # type: ignore[arg-type]
    )
    build_s_f16 = time.perf_counter() - t0
    sb_f16, tb_f16 = compact_bytes_per_vec(c_f16)
    eval_dense_arm(
        engine="compact",
        config="binary_int8+fp16/R=128/F16=64",
        device="cpu",
        backend=resolved_be,
        search_batch_fn=lambda qv, obj=c_f16: obj.search(qv, k=k, rerank_top_r=128, rerank_top_f16=64)[0],
        bytes_scanned=sb_f16,
        total_bytes=tb_f16,
        build_s=build_s_f16,
        params={"mode": "binary_int8", "include_rerank_fp16": True, "rerank_top_r": 128, "rerank_top_f16": 64},
    )
    del c_f16

    # 3. .vpack v3 Codecs (CPU matched-thread FastScan + optional Metal)
    if dim >= 128 and (dim % 128 == 0):
        vpack_specs: list[tuple[str, dict[str, Any], tuple[int, ...], int]] = [
            ("gw1b_fwht", {}, (1, 4), n_docs),
            ("pq4d_c16", {"pq_iters": 8 if preset == "smoke" else 12}, (4,), n_docs),
            ("e8_2b", {}, (4,), n_docs),
        ]
        eff_l5_docs = n_docs if (int(l5_max_docs) <= 0 or n_docs <= int(l5_max_docs)) else int(l5_max_docs)
        if preset == "full":
            for enc in L5_ENCODERS:
                for cm in L5_COMPAND_MODES:
                    for am in L5_ALPHA_MODES:
                        vpack_specs.append(
                            ("l5_r4", {"l5_encoder": enc, "l5_compand_mode": cm, "l5_alpha_mode": am}, (4,), eff_l5_docs)
                        )
        else:
            vpack_specs.append(
                (
                    "l5_r4",
                    {"l5_encoder": "B2_1x1", "l5_compand_mode": "dg_55_75", "l5_alpha_mode": "1a"},
                    (4,),
                    eff_l5_docs,
                )
            )

        l5_gt_cache: np.ndarray | None = None
        for codec, build_kw, qb_list, slice_n in vpack_specs:
            vecs_use = corpus if slice_n == n_docs else corpus[:slice_n]
            if slice_n == n_docs:
                gt_use = gt_ids
            else:
                if l5_gt_cache is None:
                    l5_gt_cache, _ = compute_exact_fp32_topk(vecs_use, queries, k=k)
                gt_use = l5_gt_cache

            t0 = time.perf_counter()
            v_idx = CompressedVPackIndex.build(
                vecs_use,
                codec=codec,  # type: ignore[arg-type]
                include_rerank_fp16=True,
                use_metal=False,
                **build_kw,
            )
            build_s = time.perf_counter() - t0
            sb, tb = vpack_bytes_per_vec(v_idx)
            l5_tag = (
                f"/{build_kw.get('l5_encoder')}/{build_kw.get('l5_compand_mode')}/{build_kw.get('l5_alpha_mode')}"
                if codec == "l5_r4"
                else ""
            )

            for qb in qb_list:
                qb_tag = f"/q{qb}" if codec == "gw1b_fwht" else ""
                for r_val in rerank_depths:
                    tot_b_eff = sb if r_val == 0 else tb
                    cfg = f"{codec}{l5_tag}{qb_tag}/fastscan/R={r_val}"
                    eval_dense_arm(
                        engine="vpack",
                        config=cfg,
                        device="cpu",
                        backend=resolved_be,
                        search_batch_fn=lambda qv, obj=v_idx, qbits=qb, rr=r_val: _vpack_cpu_search_with_threads(
                            obj,
                            qv,
                            k=k,
                            rerank_top_r=rr,
                            query_bits=qbits,
                            fastscan=True,
                            cpu_backend=resolved_be,
                            max_threads=eff_threads,
                            ck_mod=ck,
                            vp_mod=vp_mod,
                        )[0],
                        bytes_scanned=sb,
                        total_bytes=tot_b_eff,
                        build_s=build_s,
                        params={
                            "codec": codec,
                            "query_bits": qb,
                            "fastscan": True,
                            "rerank_top_r": r_val,
                            "n_docs_scored": slice_n,
                            **build_kw,
                        },
                        eval_gt=None if slice_n == n_docs else gt_use,
                        eval_n_docs=slice_n,
                    )

                if use_metal and vp_mod.metal_available():
                    # Zero-copy Stage-1-only view so Metal R=0 skips FP16 rerank, matching CPU R=0 semantics
                    v_idx_metal_s1 = dataclasses.replace(v_idx, rerank_fp16=None)
                    for r_val in [r for r in rerank_depths if r in (0, 50, 100)]:
                        cfg_m = f"{codec}{l5_tag}{qb_tag}/metal/R={r_val}"
                        obj_m = v_idx_metal_s1 if r_val == 0 else v_idx
                        tot_b_m = sb if r_val == 0 else tb
                        eval_dense_arm(
                            engine="vpack",
                            config=cfg_m,
                            device="metal",
                            backend="metal",
                            search_batch_fn=lambda qv, obj=obj_m, qbits=qb, rr=r_val: obj.search_dense(
                                qv, k=k, rerank_top_r=rr, use_metal=True, query_bits=qbits
                            )[0],
                            bytes_scanned=sb,
                            total_bytes=tot_b_m,
                            build_s=build_s,
                            params={
                                "codec": codec,
                                "query_bits": qb,
                                "rerank_top_r": r_val,
                                "use_metal": True,
                                "actual_threads": 0,
                                "device_execution": "metal_gpu",
                                "n_docs_scored": slice_n,
                                **build_kw,
                            },
                            eval_gt=None if slice_n == n_docs else gt_use,
                            eval_n_docs=slice_n,
                        )
                    del v_idx_metal_s1
            del v_idx

    # 4. IVFPQ4DIndex sweeps
    if dim >= 128 and (dim % 128 == 0):
        for nlist in ivf_nlists:
            t0 = time.perf_counter()
            ivf = IVFPQ4DIndex.build(
                corpus,
                nlist=int(nlist),
                kmeans_iters=8 if preset == "smoke" else 12,
                pq_iters=8 if preset == "smoke" else 12,
                include_rerank_fp16=True,
                cpu_backend=resolved_be,  # type: ignore[arg-type]
                max_threads=eff_threads,
            )
            build_s = time.perf_counter() - t0
            try:
                for nprobe in ivf_nprobes:
                    eff_np = min(int(nprobe), int(ivf.nlist))
                    sb, tb = ivf_bytes_per_vec(ivf, nprobe=eff_np)
                    for rk in ivf_rks:
                        eval_dense_arm(
                            engine="ivfpq4d",
                            config=f"nl={ivf.nlist}/np={eff_np}/rk={rk}",
                            device="cpu",
                            backend=resolved_be,
                            search_batch_fn=lambda qv, obj=ivf, np_=eff_np, r_=rk: obj.search(
                                qv, top_k=k, nprobe=np_, rerank_k=r_, cpu_backend=resolved_be, max_threads=eff_threads  # type: ignore[arg-type]
                            )[1],
                            bytes_scanned=sb,
                            total_bytes=tb if rk > 0 else round(float(ivf.nbytes) / float(n_docs), 2),
                            build_s=build_s,
                            params={"nlist": int(ivf.nlist), "nprobe": eff_np, "rerank_k": int(rk)},
                        )
            finally:
                ivf.close()

    # 5. Filtered 50% selectivity arm (Compact binary_int8 + int8)
    if include_filtered and n_docs >= 128:
        mask50 = ((np.arange(n_docs) // 64) % 2) == 0
        q_filt = queries[: min(64, n_queries)]
        gt_filt, _ = compute_exact_fp32_topk(corpus, q_filt, k=k, allow_mask=mask50)
        for mode in ("int8", "binary_int8"):
            t0 = time.perf_counter()
            c_idx = ri.CompactRetrievalIndex(corpus, mode=mode, cpu_backend=resolved_be, max_threads=eff_threads)  # type: ignore[arg-type]
            b_s = time.perf_counter() - t0
            sb, tb = compact_bytes_per_vec(c_idx)
            pred_f = c_idx.search(q_filt, k=k, rerank_top_r=100, allow_mask=mask50)[0]
            leaked = int(
                sum(1 for row in np.asarray(pred_f).tolist() for did in row if int(did) >= 0 and not bool(mask50[int(did)]))
            )
            eval_dense_arm(
                engine="compact",
                config=f"{mode}/filtered50",
                family="filtered",
                device="cpu",
                backend=resolved_be,
                search_batch_fn=lambda qv, obj=c_idx, m=mask50: obj.search(qv, k=k, rerank_top_r=100, allow_mask=m)[0],
                bytes_scanned=sb,
                total_bytes=tb,
                build_s=b_s,
                params={"mode": mode, "selectivity": 0.5, "leaked_disallowed": leaked},
                eval_gt=gt_filt,
                eval_queries=q_filt,
                eval_qrels=None,
            )
            del c_idx

    # 6. Multi-Vector MaxSim suite (when MaxSim arrays exist in bundle)
    if include_maxsim and "maxsim_tokens" in bundle:
        ms_toks: np.ndarray = bundle["maxsim_tokens"]
        ms_offs: np.ndarray = bundle["doc_offsets"]
        ms_q: np.ndarray = bundle["maxsim_queries"]
        ms_gt: np.ndarray = bundle.get("maxsim_gt_ids")
        if ms_gt is None:
            ms_gt, _ = compute_exact_fp32_maxsim_topk(ms_toks, ms_offs, ms_q, k=k)
        ms_n_docs = int(ms_offs.size) - 1
        ms_dim = int(ms_toks.shape[1])
        ms_nq = int(ms_q.shape[0])

        def emit_maxsim_arm(
            engine: str,
            config: str,
            search_fn: Callable[[np.ndarray], np.ndarray],
            sb: float,
            tb: float,
            build_s: float,
            params: Mapping[str, Any],
            device: str = "cpu",
            backend: str = resolved_be,
        ) -> None:
            pred = search_fn(ms_q)
            r10 = recall_at_k(pred, ms_gt, k)
            t1 = measure_q1_latency_series(
                lambda qi: search_fn(ms_q[qi : qi + 1]),
                ms_nq,
                warmup=1,
                max_timed_queries=min(ms_nq, 16),
            )
            emit(
                make_benchmark_row(
                    engine=engine,
                    config=config,
                    family="maxsim",
                    device=device,
                    backend=backend,
                    host=host,
                    dataset=dataset_tag,
                    n_docs=ms_n_docs,
                    dim=ms_dim,
                    batch_q=1,
                    threads=eff_threads,
                    k=k,
                    recall_at_10=r10,
                    ndcg_at_10=None,
                    qps=t1["qps"],
                    p50_ms=t1["p50_ms"],
                    p99_ms=t1["p99_ms"],
                    batch_p50_ms=t1["batch_p50_ms"],
                    bytes_scanned_per_vec=sb,
                    total_bytes_per_vec=tb,
                    build_s=build_s,
                    params={**dict(params), "maxsim_tokens": int(ms_toks.shape[0])},
                )
            )

        emit_maxsim_arm(
            "numpy_exact",
            "maxsim_fp32_exact",
            lambda qm: compute_exact_fp32_maxsim_topk(ms_toks, ms_offs, qm, k=k)[0],
            float(ms_dim * 4),
            float(ms_dim * 4),
            0.0,
            {
                "exact": True,
                "actual_threads": "blas_default",
                "thread_cap_note": "NumPy BLAS matmul uses system BLAS thread pool",
            },
            backend="numpy",
        )

        for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b"):
            t0 = time.perf_counter()
            ms_idx = CompressedVPackIndex.build(
                ms_toks,
                codec=codec,  # type: ignore[arg-type]
                doc_offsets=ms_offs,
                include_rerank_fp16=True,
                use_metal=False,
                **({"pq_iters": 8} if codec == "pq4d_c16" else {}),
            )
            b_s = time.perf_counter() - t0
            sb, tb = vpack_bytes_per_vec(ms_idx)
            emit_maxsim_arm(
                "vpack",
                f"maxsim/{codec}/R=32",
                lambda qm, obj=ms_idx: ri.search_compressed_maxsim(obj, qm, k=k, rerank_top_r=32, use_metal=False)[0],
                sb,
                tb,
                b_s,
                {
                    "codec": codec,
                    "rerank_top_r": 32,
                    "actual_threads": int(host.get("p_cores") or eff_threads),
                    "thread_cap_note": "CompressedVPackIndex.search_maxsim uses default P-core thread pool",
                },
            )
            del ms_idx

        t0 = time.perf_counter()
        ivf_ms = IVFMaxSimIndex.build(
            ms_toks,
            ms_offs,
            nlist=min(64, max(16, ms_n_docs // 16)),
            kmeans_iters=8,
            pq_iters=8,
            include_rerank_fp16=True,
            cpu_backend=resolved_be,  # type: ignore[arg-type]
            max_threads=eff_threads,
        )
        b_s = time.perf_counter() - t0
        try:
            for np_ms in (4, min(16, ivf_ms.nlist)):
                sb, tb = ivf_bytes_per_vec(ivf_ms, nprobe=np_ms)
                emit_maxsim_arm(
                    "ivfmaxsim",
                    f"nl={ivf_ms.nlist}/np={np_ms}/rk=32",
                    lambda qm, obj=ivf_ms, np_=np_ms: obj.search(
                        qm, top_k=k, nprobe=np_, rerank_k=32, cpu_backend=resolved_be, max_threads=eff_threads  # type: ignore[arg-type]
                    )[1],
                    sb,
                    tb,
                    b_s,
                    {"nlist": int(ivf_ms.nlist), "nprobe": int(np_ms), "rerank_k": 32},
                )
        finally:
            ivf_ms.close()

    assert_zero_mlx(allow_metal=use_metal)
    return rows


# ---------------------------------------------------------------------------
# Isolated Peer Venv Setup & Peer Engine Adapters (`setup-peer-venv`, `run-peers`)
# ---------------------------------------------------------------------------


def peer_venv_python(venv_dir: Path | str = DEFAULT_PEER_VENV_DIR) -> Path:
    return Path(venv_dir) / "bin" / "python"


def setup_peer_venv(
    venv_dir: Path | str = DEFAULT_PEER_VENV_DIR,
    *,
    python_exe: str | None = None,
    timeout_sec: int = 180,
    only_packages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create isolated peer benchmark venv under `$HOME/.cache/fast-silicon/peer-bench-venv` and install wheels.

    Never touches the project `.venv`. Installs each peer individually so one incompatible wheel
    never aborts the others.
    """
    vdir = Path(venv_dir)
    vdir.parent.mkdir(parents=True, exist_ok=True)
    uv_bin = shutil.which("uv")
    py_exe = python_exe or sys.executable
    vpy = peer_venv_python(vdir)

    if not vpy.is_file():
        if uv_bin:
            cmd = [uv_bin, "venv", "--python", py_exe, str(vdir)]
        else:
            cmd = [py_exe, "-m", "venv", str(vdir)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=min(60, int(timeout_sec)))
        if res.returncode != 0:
            raise RuntimeError(f"Failed to create peer venv: {res.stderr.strip() or res.stdout.strip()}")

    def _pip_install(spec: str, per_pkg_timeout: int) -> tuple[bool, str]:
        if uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", str(vpy), "--only-binary=:all:", spec]
        else:
            cmd = [str(vpy), "-m", "pip", "install", "--only-binary=:all:", spec]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=per_pkg_timeout)
            if proc.returncode == 0:
                return True, "installed"
            return False, (proc.stderr.strip() or proc.stdout.strip())[-300:]
        except subprocess.TimeoutExpired:
            return False, f"timed out after {per_pkg_timeout}s"

    # Always ensure numpy is present first
    ok_np, msg_np = _pip_install("numpy", min(60, int(timeout_sec)))
    status_map: dict[str, dict[str, Any]] = {"numpy": {"installed": ok_np, "detail": msg_np}}

    selected = None if not only_packages else {p.strip().lower() for p in only_packages}
    per_pkg_t = max(20, min(90, int(timeout_sec) // max(1, len(PEER_PACKAGE_SPECS))))
    for key, pinned, unpinned in PEER_PACKAGE_SPECS:
        if selected is not None and key not in selected and unpinned not in selected:
            continue
        ok, detail = _pip_install(pinned, per_pkg_t)
        chosen_spec = pinned
        if not ok and pinned != unpinned:
            ok2, detail2 = _pip_install(unpinned, per_pkg_t)
            if ok2:
                ok, detail, chosen_spec = True, detail2, unpinned
            else:
                detail = f"pinned({pinned}): {detail} | fallback({unpinned}): {detail2}"
        status_map[key] = {"installed": ok, "spec": chosen_spec, "detail": detail}

    # Probe exact installed versions inside the peer venv with clean PYTHONPATH
    probe_env = dict(os.environ)
    probe_env.pop("PYTHONPATH", None)
    probe_code = (
        "import importlib.metadata as im, json\n"
        "out = {}\n"
        "for name in ['numpy', 'faiss-cpu', 'usearch', 'sqlite-vec', 'turbovec', 'rabitqlib']:\n"
        "  try: out[name] = im.version(name)\n"
        "  except Exception: out[name] = None\n"
        "print(json.dumps(out))\n"
    )
    v_res = subprocess.run([str(vpy), "-c", probe_code], capture_output=True, text=True, timeout=15, env=probe_env)
    versions = json.loads(v_res.stdout) if v_res.returncode == 0 and v_res.stdout.strip() else {}

    manifest = sanitize_receipt_obj(
        {
            "schema_version": SCHEMA_VERSION,
            "venv_dir": str(vdir),
            "python_version": subprocess.check_output(
                [str(vpy), "-c", "import platform; print(platform.python_version())"],
                text=True,
                timeout=10,
                env=probe_env,
            ).strip(),
            "versions": versions,
            "packages": status_map,
        }
    )
    (vdir / "peer_env_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _try_import_peer(module_name: str) -> tuple[Any | None, str | None]:
    try:
        mod = __import__(module_name)
        return mod, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _build_and_eval_faiss_arms(
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    qrels: Any,
    *,
    preset: str,
    threads: int,
    k: int,
    repeats: int,
    q1_samples: int,
    host: Mapping[str, Any],
    dataset_tag: str,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    faiss, err = _try_import_peer("faiss")
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    if faiss is None:
        emit(
            make_benchmark_row(
                engine="faiss",
                config="all",
                family="dense",
                device="cpu",
                backend="faiss_cpu",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"faiss not installed: {err}",
            )
        )
        return

    faiss.omp_set_num_threads(int(threads))
    q_cnt = int(queries.shape[0])

    def _run_index(
        config: str,
        idx_obj: Any,
        sb: float,
        tb: float,
        build_s: float,
        params: Mapping[str, Any],
        search_params: Any = None,
    ) -> None:
        def _search(qv: np.ndarray) -> np.ndarray:
            if search_params is not None:
                _, ids = idx_obj.search(qv, k, params=search_params)
            else:
                _, ids = idx_obj.search(qv, k)
            return np.asarray(ids, dtype=np.int32)

        pred = _search(queries)
        r10 = recall_at_k(pred, gt_ids, k)
        ndcg = ndcg_at_k(pred, qrels, k)
        t1 = measure_q1_latency_series(
            lambda qi: _search(queries[qi : qi + 1]), q_cnt, warmup=2, max_timed_queries=min(q_cnt, q1_samples)
        )
        emit(
            make_benchmark_row(
                engine="faiss",
                config=config,
                family="dense",
                device="cpu",
                backend="faiss_cpu",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=r10,
                ndcg_at_10=ndcg,
                qps=t1["qps"],
                p50_ms=t1["p50_ms"],
                p99_ms=t1["p99_ms"],
                batch_p50_ms=t1["batch_p50_ms"],
                bytes_scanned_per_vec=sb,
                total_bytes_per_vec=tb,
                build_s=build_s,
                params=params,
            )
        )
        if q_cnt > 1:
            tb_m = measure_latency_and_qps(lambda: _search(queries), q_cnt, warmup=1, repeats=max(2, repeats))
            emit(
                make_benchmark_row(
                    engine="faiss",
                    config=config,
                    family="dense",
                    device="cpu",
                    backend="faiss_cpu",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=q_cnt,
                    threads=threads,
                    k=k,
                    recall_at_10=r10,
                    ndcg_at_10=ndcg,
                    qps=tb_m["qps"],
                    p50_ms=tb_m["p50_ms"],
                    p99_ms=tb_m["p99_ms"],
                    batch_p50_ms=tb_m["batch_p50_ms"],
                    bytes_scanned_per_vec=sb,
                    total_bytes_per_vec=tb,
                    build_s=build_s,
                    params=params,
                )
            )

    # 1. Flat IP exact
    t0 = time.perf_counter()
    flat = faiss.IndexFlatIP(dim)
    flat.add(corpus)
    _run_index("FlatIP", flat, float(dim * 4), float(dim * 4), time.perf_counter() - t0, {"index": "IndexFlatIP"})
    del flat

    # 2. PQ FastScan (4-bit, M=dim//4 -> dim/8 bytes/vec, matching pq4d_c16!) + IndexRefineFlat
    if dim % 4 == 0 and hasattr(faiss, "IndexPQFastScan"):
        m_pq = dim // 4
        t0 = time.perf_counter()
        pqfs = faiss.IndexPQFastScan(dim, m_pq, 4, faiss.METRIC_INNER_PRODUCT)
        pqfs.train(corpus[: min(n_docs, 16384)])
        # Build IndexRefineFlat BEFORE add() so base_index->ntotal == refine_index->ntotal == 0!
        ref_pq = faiss.IndexRefineFlat(pqfs)
        ref_pq.add(corpus)
        b_s = time.perf_counter() - t0
        pq_b = float(m_pq // 2)
        _run_index(f"PQ{m_pq}x4fs/R=0", pqfs, pq_b, pq_b, b_s, {"M": m_pq, "nbits": 4, "rerank_top_r": 0})
        for kf in (2.0, 5.0, 10.0) if preset == "smoke" else (1.0, 2.0, 5.0, 10.0, 20.0):
            ref_pq.k_factor = float(kf)
            _run_index(
                f"PQ{m_pq}x4fs/RefineR={int(kf * k)}",
                ref_pq,
                pq_b,
                pq_b + float(dim * 4),
                b_s,
                {"M": m_pq, "nbits": 4, "k_factor": kf, "rerank_top_r": int(kf * k)},
            )
        del ref_pq, pqfs

    # 3. IVF-PQ FastScan
    if dim % 4 == 0 and hasattr(faiss, "IndexIVFPQFastScan"):
        m_pq = dim // 4
        nlist = min(128, max(16, n_docs // 128))
        t0 = time.perf_counter()
        quantizer = faiss.IndexFlatIP(dim)
        ivfpq = faiss.IndexIVFPQFastScan(quantizer, dim, nlist, m_pq, 4, faiss.METRIC_INNER_PRODUCT)
        ivfpq.train(corpus[: min(n_docs, 16384)])
        ivfpq.add(corpus)
        b_s = time.perf_counter() - t0
        pq_b = float(m_pq // 2)
        for np_v in (4, 16) if preset == "smoke" else (4, 8, 16, 32):
            ivfpq.nprobe = min(np_v, nlist)
            scan_b = round(pq_b * float(ivfpq.nprobe) / float(nlist), 2)
            _run_index(
                f"IVF{nlist}_PQ{m_pq}x4fs/np={ivfpq.nprobe}",
                ivfpq,
                scan_b,
                pq_b,
                b_s,
                {"nlist": nlist, "nprobe": int(ivfpq.nprobe), "M": m_pq},
            )
        del ivfpq, quantizer

    # 4. RaBitQ / RaBitQFastScan + IVF-RaBitQ (if available in installed FAISS)
    rabitq_cls = getattr(faiss, "IndexRaBitQFastScan", None) or getattr(faiss, "IndexRaBitQ", None)
    if rabitq_cls is not None:
        try:
            t0 = time.perf_counter()
            rbq = rabitq_cls(dim, faiss.METRIC_INNER_PRODUCT)
            rbq.train(corpus[: min(n_docs, 16384)])
            ref_rbq = faiss.IndexRefineFlat(rbq)
            ref_rbq.add(corpus)
            b_s = time.perf_counter() - t0
            rbq_b = float((dim // 8) + 8)
            sp_cls = getattr(faiss, "RaBitQSearchParameters", None)
            ref_sp_cls = getattr(faiss, "IndexRefineSearchParameters", None)
            qb_list = (4,) if preset == "smoke" else (1, 4)
            for qb in qb_list:
                # faiss-cpu IndexRaBitQFastScan ignores RaBitQSearchParameters.qb and reads rbq.qb directly!
                if hasattr(rbq, "qb"):
                    rbq.qb = int(qb)
                sp = None
                if sp_cls is not None:
                    sp = sp_cls()
                    if hasattr(sp, "qb"):
                        sp.qb = int(qb)
                _run_index(
                    f"{rabitq_cls.__name__}/qb={qb}/R=0",
                    rbq,
                    rbq_b,
                    rbq_b,
                    b_s,
                    {"qb": int(qb), "rerank_top_r": 0},
                    search_params=sp,
                )
            if hasattr(rbq, "qb"):
                rbq.qb = 4
            refine_qb = int(getattr(rbq, "qb", 4))
            for kf in (5.0, 10.0) if preset == "smoke" else (2.0, 5.0, 10.0, 20.0):
                ref_rbq.k_factor = float(kf)
                ref_sp = None
                if not hasattr(rbq, "qb") and sp_cls is not None and ref_sp_cls is not None:
                    base_sp = sp_cls()
                    if hasattr(base_sp, "qb"):
                        base_sp.qb = refine_qb
                    ref_sp = ref_sp_cls(k_factor=float(kf), base_index_params=base_sp)
                _run_index(
                    f"{rabitq_cls.__name__}/RefineR={int(kf * k)}",
                    ref_rbq,
                    rbq_b,
                    rbq_b + float(dim * 4),
                    b_s,
                    {"qb": refine_qb, "k_factor": kf, "rerank_top_r": int(kf * k)},
                    search_params=ref_sp,
                )
            del ref_rbq, rbq
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="faiss",
                    config="RaBitQ",
                    family="dense",
                    device="cpu",
                    backend="faiss_cpu",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"FAISS RaBitQ failed: {type(exc).__name__}: {exc}",
                )
            )

    ivf_rbq_cls = getattr(faiss, "IndexIVFRaBitQFastScan", None) or getattr(faiss, "IndexIVFRaBitQ", None)
    if ivf_rbq_cls is not None:
        try:
            nlist = min(128, max(16, n_docs // 128))
            t0 = time.perf_counter()
            quantizer = faiss.IndexFlatIP(dim)
            ivf_rbq = ivf_rbq_cls(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            ivf_rbq.train(corpus[: min(n_docs, 16384)])
            ivf_rbq.add(corpus)
            b_s = time.perf_counter() - t0
            rbq_b = float((dim // 8) + 8)
            for np_v in (8, 16) if preset == "smoke" else (4, 8, 16, 32):
                ivf_rbq.nprobe = min(np_v, nlist)
                scan_b = round(rbq_b * float(ivf_rbq.nprobe) / float(nlist), 2)
                _run_index(
                    f"{ivf_rbq_cls.__name__}_nl={nlist}/np={ivf_rbq.nprobe}",
                    ivf_rbq,
                    scan_b,
                    rbq_b,
                    b_s,
                    {"nlist": nlist, "nprobe": int(ivf_rbq.nprobe)},
                )
            del ivf_rbq, quantizer
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="faiss",
                    config="IVFRaBitQ",
                    family="dense",
                    device="cpu",
                    backend="faiss_cpu",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"FAISS IVFRaBitQ failed: {type(exc).__name__}: {exc}",
                )
            )

    # 5. HNSW Flat
    if hasattr(faiss, "IndexHNSWFlat"):
        t0 = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 128 if preset == "smoke" else 200
        hnsw.add(corpus)
        b_s = time.perf_counter() - t0
        hnsw_tot = float(dim * 4 + 32 * 2 * 4)
        for ef in (32, 64, 128) if preset == "smoke" else (16, 32, 64, 128, 256):
            hnsw.hnsw.efSearch = ef
            _run_index(
                f"HNSW32/ef={ef}",
                hnsw,
                hnsw_tot,
                hnsw_tot,
                b_s,
                {"M": 32, "efSearch": ef},
            )
        del hnsw


def _build_and_eval_usearch_arms(
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    qrels: Any,
    *,
    preset: str,
    threads: int,
    k: int,
    repeats: int,
    q1_samples: int,
    host: Mapping[str, Any],
    dataset_tag: str,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    usearch_mod, err = _try_import_peer("usearch.index")
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    if usearch_mod is None:
        emit(
            make_benchmark_row(
                engine="usearch",
                config="all",
                family="dense",
                device="cpu",
                backend="usearch",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"usearch not installed: {err}",
            )
        )
        return

    from usearch.index import Index as USearchIndex  # noqa: PLC0415

    q_cnt = int(queries.shape[0])
    keys = np.arange(n_docs, dtype=np.uint64)
    dtypes_spec = (("f32", 4.0), ("f16", 2.0), ("i8", 1.0), ("b1", 0.125))
    ef_list = (32, 128) if preset == "smoke" else (16, 32, 64, 128, 256)

    for dt_name, bp_elem in dtypes_spec:
        try:
            t0 = time.perf_counter()
            if dt_name == "b1":
                idx = USearchIndex(ndim=dim, metric="hamming", dtype="b1", connectivity=16, expansion_add=64)
                packed_c = np.packbits((corpus > 0).astype(np.uint8), axis=1)
                idx.add(keys, packed_c, threads=threads)
            else:
                idx = USearchIndex(ndim=dim, metric="ip", dtype=dt_name, connectivity=16, expansion_add=64)
                idx.add(keys, corpus, threads=threads)
            b_s = time.perf_counter() - t0
            mem_b = round(float(idx.memory_usage) / float(max(1, n_docs)), 2) if hasattr(idx, "memory_usage") else float(dim * bp_elem)
            vec_b = float(dim * bp_elem)

            for ef in ef_list:
                idx.expansion_search = int(ef)

                def _search(qv: np.ndarray, _idx: Any = idx, _is_b1: bool = (dt_name == "b1")) -> np.ndarray:
                    # Time query bit-packing inside the search call for apples-to-apples latency
                    qv_in = np.packbits((qv > 0).astype(np.uint8), axis=1) if _is_b1 else qv
                    matches = _idx.search(qv_in, k, threads=threads)
                    arr = np.asarray(matches.keys, dtype=np.int64)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    return arr.astype(np.int32)

                pred = _search(queries)
                r10 = recall_at_k(pred, gt_ids, k)
                ndcg = ndcg_at_k(pred, qrels, k)
                t1 = measure_q1_latency_series(
                    lambda qi: _search(queries[qi : qi + 1]), q_cnt, warmup=2, max_timed_queries=min(q_cnt, q1_samples)
                )
                cfg = f"{dt_name}/ef={ef}"
                emit(
                    make_benchmark_row(
                        engine="usearch",
                        config=cfg,
                        family="dense",
                        device="cpu",
                        backend="usearch_simd",
                        host=host,
                        dataset=dataset_tag,
                        n_docs=n_docs,
                        dim=dim,
                        batch_q=1,
                        threads=threads,
                        k=k,
                        recall_at_10=r10,
                        ndcg_at_10=ndcg,
                        qps=t1["qps"],
                        p50_ms=t1["p50_ms"],
                        p99_ms=t1["p99_ms"],
                        batch_p50_ms=t1["batch_p50_ms"],
                        bytes_scanned_per_vec=vec_b,
                        total_bytes_per_vec=max(vec_b, mem_b),
                        build_s=b_s,
                        params={"dtype": dt_name, "ef": ef},
                    )
                )
                if q_cnt > 1:
                    tb_m = measure_latency_and_qps(lambda: _search(queries), q_cnt, warmup=1, repeats=max(2, repeats))
                    emit(
                        make_benchmark_row(
                            engine="usearch",
                            config=cfg,
                            family="dense",
                            device="cpu",
                            backend="usearch_simd",
                            host=host,
                            dataset=dataset_tag,
                            n_docs=n_docs,
                            dim=dim,
                            batch_q=q_cnt,
                            threads=threads,
                            k=k,
                            recall_at_10=r10,
                            ndcg_at_10=ndcg,
                            qps=tb_m["qps"],
                            p50_ms=tb_m["p50_ms"],
                            p99_ms=tb_m["p99_ms"],
                            batch_p50_ms=tb_m["batch_p50_ms"],
                            bytes_scanned_per_vec=vec_b,
                            total_bytes_per_vec=max(vec_b, mem_b),
                            build_s=b_s,
                            params={"dtype": dt_name, "ef": ef},
                        )
                    )
            del idx
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="usearch",
                    config=dt_name,
                    family="dense",
                    device="cpu",
                    backend="usearch_simd",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"usearch {dt_name} failed: {type(exc).__name__}: {exc}",
                )
            )


def _build_and_eval_turbovec_arms(
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    qrels: Any,
    *,
    preset: str,
    threads: int,
    k: int,
    repeats: int,
    q1_samples: int,
    host: Mapping[str, Any],
    dataset_tag: str,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    tv, err = _try_import_peer("turbovec")
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    if tv is None:
        emit(
            make_benchmark_row(
                engine="turbovec",
                config="all",
                family="dense",
                device="cpu",
                backend="turbovec",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"turbovec not installed: {err}",
            )
        )
        return

    idx_cls = getattr(tv, "TurboQuantIndex", None) or getattr(tv, "TurboVec", None) or getattr(tv, "Index", None)
    if idx_cls is None:
        emit(
            make_benchmark_row(
                engine="turbovec",
                config="all",
                family="dense",
                device="cpu",
                backend="turbovec",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"unsupported turbovec API exports: {sorted(x for x in dir(tv) if not x.startswith('_'))[:12]}",
            )
        )
        return

    q_cnt = int(queries.shape[0])
    cal_rng = np.random.default_rng(202612)
    cal_n = min(n_docs, 1024)
    cal_idx = cal_rng.choice(n_docs, size=cal_n, replace=False)
    cal_sample = np.ascontiguousarray(corpus[cal_idx], dtype=np.float32)

    for bits in (2, 4):
        try:
            t0 = time.perf_counter()
            idx = idx_cls(dim=dim, bit_width=bits)
            if hasattr(idx, "calibrate"):
                idx.calibrate(cal_sample)
            idx.add(corpus)
            if hasattr(idx, "prepare"):
                idx.prepare()
            b_s = time.perf_counter() - t0
            if hasattr(idx, "to_bytes"):
                exact_b = round(len(idx.to_bytes()) / float(max(1, n_docs)), 2)
            else:
                exact_b = float((dim * bits) // 8 + 60)

            def _search(qv: np.ndarray, _idx: Any = idx) -> np.ndarray:
                q2 = qv[None, :] if qv.ndim == 1 else qv
                res = _idx.search(q2, k)
                # TurboQuantIndex.search returns (scores_f32 [Q, k], ids_i64 [Q, k])
                if isinstance(res, tuple) and len(res) >= 2:
                    a0 = np.asarray(res[0])
                    a1 = np.asarray(res[1])
                    cand = a1 if np.issubdtype(a1.dtype, np.integer) else a0
                else:
                    cand = np.asarray(res)
                arr = np.asarray(cand, dtype=np.int32)
                return arr[None, :] if arr.ndim == 1 else arr

            pred = _search(queries)
            r10 = recall_at_k(pred, gt_ids, k)
            ndcg = ndcg_at_k(pred, qrels, k)
            t1 = measure_q1_latency_series(
                lambda qi: _search(queries[qi : qi + 1]), q_cnt, warmup=2, max_timed_queries=min(q_cnt, q1_samples)
            )
            emit(
                make_benchmark_row(
                    engine="turbovec",
                    config=f"{bits}bit_calibrated",
                    family="dense",
                    device="cpu",
                    backend="turbovec",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=r10,
                    ndcg_at_10=ndcg,
                    qps=t1["qps"],
                    p50_ms=t1["p50_ms"],
                    p99_ms=t1["p99_ms"],
                    batch_p50_ms=t1["batch_p50_ms"],
                    bytes_scanned_per_vec=exact_b,
                    total_bytes_per_vec=exact_b,
                    build_s=b_s,
                    params={"bit_width": bits, "calibrated": True},
                )
            )
            if q_cnt > 1:
                tb_m = measure_latency_and_qps(lambda: _search(queries), q_cnt, warmup=1, repeats=max(2, repeats))
                emit(
                    make_benchmark_row(
                        engine="turbovec",
                        config=f"{bits}bit_calibrated",
                        family="dense",
                        device="cpu",
                        backend="turbovec",
                        host=host,
                        dataset=dataset_tag,
                        n_docs=n_docs,
                        dim=dim,
                        batch_q=q_cnt,
                        threads=threads,
                        k=k,
                        recall_at_10=r10,
                        ndcg_at_10=ndcg,
                        qps=tb_m["qps"],
                        p50_ms=tb_m["p50_ms"],
                        p99_ms=tb_m["p99_ms"],
                        batch_p50_ms=tb_m["batch_p50_ms"],
                        bytes_scanned_per_vec=exact_b,
                        total_bytes_per_vec=exact_b,
                        build_s=b_s,
                        params={"bit_width": bits, "calibrated": True},
                    )
                )
            del idx
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="turbovec",
                    config=f"{bits}bit",
                    family="dense",
                    device="cpu",
                    backend="turbovec",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"turbovec {bits}bit failed: {type(exc).__name__}: {exc}",
                )
            )


def _build_and_eval_rabitqlib_arms(
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    qrels: Any,
    *,
    preset: str,
    threads: int,
    k: int,
    repeats: int,
    q1_samples: int,
    host: Mapping[str, Any],
    dataset_tag: str,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    rbq, err = _try_import_peer("rabitqlib")
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    if rbq is None:
        emit(
            make_benchmark_row(
                engine="rabitqlib",
                config="all",
                family="dense",
                device="cpu",
                backend="rabitqlib",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"rabitqlib not installed: {err}",
            )
        )
        return

    ivf_cls = getattr(rbq, "IvfIndex", None)
    sym_cls = getattr(rbq, "SymqgIndex", None)
    if ivf_cls is None and sym_cls is None:
        emit(
            make_benchmark_row(
                engine="rabitqlib",
                config="all",
                family="dense",
                device="cpu",
                backend="rabitqlib",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=threads,
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"unsupported rabitqlib API exports: {sorted(x for x in dir(rbq) if not x.startswith('_'))[:12]}",
            )
        )
        return

    q_cnt = int(queries.shape[0])

    # 1. rabitqlib.IvfIndex (nbits in {1, 4, 7} x nprobe sweep)
    if ivf_cls is not None:
        nlist = min(128, max(16, n_docs // 128))
        nbits_list = (1, 4) if preset == "smoke" else (1, 4, 7)
        np_list = (8, 16, 32) if preset == "smoke" else (4, 8, 16, 32, 64)
        for nb in nbits_list:
            try:
                t0 = time.perf_counter()
                ivf = ivf_cls(dim, nlist, nbits=nb, metric="ip", seed=42)
                ivf.train(corpus[: min(n_docs, 16384)], num_threads=threads)
                ivf.add(corpus, num_threads=threads)
                b_s = time.perf_counter() - t0
                tot_b = float((dim * nb) // 8 + 16)
                for np_v in np_list:
                    eff_np = min(int(np_v), nlist)
                    scan_b = round(tot_b * float(eff_np) / float(nlist), 2)

                    def _search_ivf(qv: np.ndarray, _obj: Any = ivf, _np: int = eff_np) -> np.ndarray:
                        ids_out, _ = _obj.search(qv, k, nprobe=_np, num_threads=threads)
                        arr = np.asarray(ids_out, dtype=np.int32)
                        return arr[None, :] if arr.ndim == 1 else arr

                    pred = _search_ivf(queries)
                    r10 = recall_at_k(pred, gt_ids, k)
                    ndcg = ndcg_at_k(pred, qrels, k)
                    cfg = f"IvfIndex_b{nb}_nl={nlist}/np={eff_np}"
                    t1 = measure_q1_latency_series(
                        lambda qi: _search_ivf(queries[qi : qi + 1]), q_cnt, warmup=2, max_timed_queries=min(q_cnt, q1_samples)
                    )
                    emit(
                        make_benchmark_row(
                            engine="rabitqlib",
                            config=cfg,
                            family="dense",
                            device="cpu",
                            backend="rabitqlib",
                            host=host,
                            dataset=dataset_tag,
                            n_docs=n_docs,
                            dim=dim,
                            batch_q=1,
                            threads=threads,
                            k=k,
                            recall_at_10=r10,
                            ndcg_at_10=ndcg,
                            qps=t1["qps"],
                            p50_ms=t1["p50_ms"],
                            p99_ms=t1["p99_ms"],
                            batch_p50_ms=t1["batch_p50_ms"],
                            bytes_scanned_per_vec=scan_b,
                            total_bytes_per_vec=tot_b,
                            build_s=b_s,
                            params={"index": "IvfIndex", "nbits": nb, "nlist": nlist, "nprobe": eff_np},
                        )
                    )
                    if q_cnt > 1:
                        tb_m = measure_latency_and_qps(lambda: _search_ivf(queries), q_cnt, warmup=1, repeats=max(2, repeats))
                        emit(
                            make_benchmark_row(
                                engine="rabitqlib",
                                config=cfg,
                                family="dense",
                                device="cpu",
                                backend="rabitqlib",
                                host=host,
                                dataset=dataset_tag,
                                n_docs=n_docs,
                                dim=dim,
                                batch_q=q_cnt,
                                threads=threads,
                                k=k,
                                recall_at_10=r10,
                                ndcg_at_10=ndcg,
                                qps=tb_m["qps"],
                                p50_ms=tb_m["p50_ms"],
                                p99_ms=tb_m["p99_ms"],
                                batch_p50_ms=tb_m["batch_p50_ms"],
                                bytes_scanned_per_vec=scan_b,
                                total_bytes_per_vec=tot_b,
                                build_s=b_s,
                                params={"index": "IvfIndex", "nbits": nb, "nlist": nlist, "nprobe": eff_np},
                            )
                        )
                del ivf
            except Exception as exc:
                emit(
                    make_benchmark_row(
                        engine="rabitqlib",
                        config=f"IvfIndex_b{nb}",
                        family="dense",
                        device="cpu",
                        backend="rabitqlib",
                        host=host,
                        dataset=dataset_tag,
                        n_docs=n_docs,
                        dim=dim,
                        batch_q=1,
                        threads=threads,
                        k=k,
                        recall_at_10=None,
                        ndcg_at_10=None,
                        qps=0.0,
                        p50_ms=0.0,
                        p99_ms=0.0,
                        batch_p50_ms=0.0,
                        bytes_scanned_per_vec=0.0,
                        total_bytes_per_vec=0.0,
                        build_s=0.0,
                        status="skipped",
                        skip_reason=f"rabitqlib IvfIndex b{nb} failed: {type(exc).__name__}: {exc}",
                    )
                )

    # 2. rabitqlib.SymqgIndex (SymphonyQG quantized graph)
    if sym_cls is not None and n_docs > 64:
        try:
            t0 = time.perf_counter()
            sym = sym_cls(dim, max_degree=32, ef_construction=64 if preset == "smoke" else 128, metric="ip", seed=42)
            sym.add(corpus, num_threads=threads)
            b_s = time.perf_counter() - t0
            sym_b = float((dim // 2) + 32 * 4 + 16)
            for ef in (32, 64, 128) if preset == "smoke" else (16, 32, 64, 128, 256):

                def _search_sym(qv: np.ndarray, _obj: Any = sym, _ef: int = ef) -> np.ndarray:
                    ids_out, _ = _obj.search(qv, k, ef_search=_ef, num_threads=threads)
                    arr = np.asarray(ids_out, dtype=np.int32)
                    return arr[None, :] if arr.ndim == 1 else arr

                pred = _search_sym(queries)
                r10 = recall_at_k(pred, gt_ids, k)
                ndcg = ndcg_at_k(pred, qrels, k)
                cfg = f"SymqgIndex/ef={ef}"
                t1 = measure_q1_latency_series(
                    lambda qi: _search_sym(queries[qi : qi + 1]), q_cnt, warmup=2, max_timed_queries=min(q_cnt, q1_samples)
                )
                emit(
                    make_benchmark_row(
                        engine="rabitqlib",
                        config=cfg,
                        family="dense",
                        device="cpu",
                        backend="rabitqlib",
                        host=host,
                        dataset=dataset_tag,
                        n_docs=n_docs,
                        dim=dim,
                        batch_q=1,
                        threads=threads,
                        k=k,
                        recall_at_10=r10,
                        ndcg_at_10=ndcg,
                        qps=t1["qps"],
                        p50_ms=t1["p50_ms"],
                        p99_ms=t1["p99_ms"],
                        batch_p50_ms=t1["batch_p50_ms"],
                        bytes_scanned_per_vec=sym_b,
                        total_bytes_per_vec=sym_b,
                        build_s=b_s,
                        params={"index": "SymqgIndex", "ef_search": ef},
                    )
                )
                if q_cnt > 1:
                    tb_m = measure_latency_and_qps(lambda: _search_sym(queries), q_cnt, warmup=1, repeats=max(2, repeats))
                    emit(
                        make_benchmark_row(
                            engine="rabitqlib",
                            config=cfg,
                            family="dense",
                            device="cpu",
                            backend="rabitqlib",
                            host=host,
                            dataset=dataset_tag,
                            n_docs=n_docs,
                            dim=dim,
                            batch_q=q_cnt,
                            threads=threads,
                            k=k,
                            recall_at_10=r10,
                            ndcg_at_10=ndcg,
                            qps=tb_m["qps"],
                            p50_ms=tb_m["p50_ms"],
                            p99_ms=tb_m["p99_ms"],
                            batch_p50_ms=tb_m["batch_p50_ms"],
                            bytes_scanned_per_vec=sym_b,
                            total_bytes_per_vec=sym_b,
                            build_s=b_s,
                            params={"index": "SymqgIndex", "ef_search": ef},
                        )
                    )
            del sym
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="rabitqlib",
                    config="SymqgIndex",
                    family="dense",
                    device="cpu",
                    backend="rabitqlib",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=threads,
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"rabitqlib SymqgIndex failed: {type(exc).__name__}: {exc}",
                )
            )


def _build_and_eval_sqlite_vec_arms(
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    qrels: Any,
    *,
    preset: str,
    threads: int,
    k: int,
    q1_samples: int,
    host: Mapping[str, Any],
    dataset_tag: str,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    svec, err = _try_import_peer("sqlite_vec")
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])
    if svec is None:
        emit(
            make_benchmark_row(
                engine="sqlite_vec",
                config="all",
                family="dense",
                device="cpu",
                backend="sqlite_vec",
                host=host,
                dataset=dataset_tag,
                n_docs=n_docs,
                dim=dim,
                batch_q=1,
                threads=int(threads),
                k=k,
                recall_at_10=None,
                ndcg_at_10=None,
                qps=0.0,
                p50_ms=0.0,
                p99_ms=0.0,
                batch_p50_ms=0.0,
                bytes_scanned_per_vec=0.0,
                total_bytes_per_vec=0.0,
                build_s=0.0,
                status="skipped",
                skip_reason=f"sqlite_vec not installed: {err}",
                params={"actual_threads": 1, "thread_cap_note": "sqlite-vec is single-threaded (actual_threads=1)"},
            )
        )
        return

    import sqlite3  # noqa: PLC0415

    # sqlite-vec is single-threaded scan (~100-500 QPS); cap evaluated queries cleanly so smoke finishes fast
    eval_q_n = min(int(queries.shape[0]), 20 if preset == "smoke" else 64)
    q_sub = np.ascontiguousarray(queries[:eval_q_n], dtype=np.float32)
    gt_sub = gt_ids[:eval_q_n]

    arm_specs = (
        ("float", f"float[{dim}] distance_metric=cosine", "cosine", float(dim * 4)),
        ("int8", f"int8[{dim}] distance_metric=cosine", "cosine", float(dim)),
        ("bit", f"bit[{dim}]", "hamming", float(dim // 8)),
    )
    for arm_name, col_type, dist_metric, b_per_v in arm_specs:
        conn = sqlite3.connect(":memory:")
        try:
            conn.enable_load_extension(True)
            svec.load(conn)
            conn.enable_load_extension(False)
            t0 = time.perf_counter()
            conn.execute(f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding {col_type})")
            if arm_name == "float":
                rows_ins = [(i, corpus[i].astype(np.float32).tobytes()) for i in range(n_docs)]
                ins_sql = "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)"
                sql = "SELECT rowid FROM vec_items WHERE embedding MATCH ? AND k = ?"
            elif arm_name == "int8":
                # Unit vectors scaled symmetrically into [-127, 127] with cosine distance; requires vec_int8(?)
                c_max = np.maximum(np.max(np.abs(corpus), axis=1, keepdims=True), 1e-8)
                c_i8 = np.clip(np.rint(corpus / c_max * 127.0), -127, 127).astype(np.int8)
                rows_ins = [(i, c_i8[i].tobytes()) for i in range(n_docs)]
                ins_sql = "INSERT INTO vec_items(rowid, embedding) VALUES (?, vec_int8(?))"
                sql = "SELECT rowid FROM vec_items WHERE embedding MATCH vec_int8(?) AND k = ?"
            else:
                c_bits = np.packbits((corpus > 0).astype(np.uint8), axis=1, bitorder="little")
                rows_ins = [(i, c_bits[i].tobytes()) for i in range(n_docs)]
                ins_sql = "INSERT INTO vec_items(rowid, embedding) VALUES (?, vec_bit(?))"
                sql = "SELECT rowid FROM vec_items WHERE embedding MATCH vec_bit(?) AND k = ?"

            conn.executemany(ins_sql, rows_ins)
            b_s = time.perf_counter() - t0

            def _query_one(qi: int, _arm: str = arm_name, _sql: str = sql) -> list[int]:
                # Time query quantization / bit-packing / serialization inside the search call
                q_row = q_sub[qi]
                if _arm == "float":
                    blob = np.ascontiguousarray(q_row, dtype=np.float32).tobytes()
                elif _arm == "int8":
                    q_max = max(float(np.max(np.abs(q_row))), 1e-8)
                    blob = np.clip(np.rint(q_row / q_max * 127.0), -127, 127).astype(np.int8).tobytes()
                else:
                    blob = np.packbits((q_row > 0).astype(np.uint8), bitorder="little").tobytes()
                cur = conn.execute(_sql, (blob, int(k)))
                out = [int(r[0]) for r in cur.fetchall()]
                while len(out) < k:
                    out.append(-1)
                return out[:k]

            pred = np.asarray([_query_one(i) for i in range(eval_q_n)], dtype=np.int32)
            r10 = recall_at_k(pred, gt_sub, k)
            ndcg = ndcg_at_k(pred, qrels, k) if eval_q_n == int(queries.shape[0]) else None
            t1 = measure_q1_latency_series(
                _query_one, eval_q_n, warmup=1, max_timed_queries=min(eval_q_n, max(8, q1_samples // 2))
            )
            emit(
                make_benchmark_row(
                    engine="sqlite_vec",
                    config=arm_name,
                    family="dense",
                    device="cpu",
                    backend="sqlite_vec",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=int(threads),
                    k=k,
                    recall_at_10=r10,
                    ndcg_at_10=ndcg,
                    qps=t1["qps"],
                    p50_ms=t1["p50_ms"],
                    p99_ms=t1["p99_ms"],
                    batch_p50_ms=t1["batch_p50_ms"],
                    bytes_scanned_per_vec=b_per_v,
                    total_bytes_per_vec=b_per_v,
                    build_s=b_s,
                    params={
                        "mode": arm_name,
                        "distance_metric": dist_metric,
                        "eval_queries": eval_q_n,
                        "actual_threads": 1,
                        "thread_cap_note": "sqlite-vec is single-threaded (actual_threads=1)",
                    },
                )
            )
        except Exception as exc:
            emit(
                make_benchmark_row(
                    engine="sqlite_vec",
                    config=arm_name,
                    family="dense",
                    device="cpu",
                    backend="sqlite_vec",
                    host=host,
                    dataset=dataset_tag,
                    n_docs=n_docs,
                    dim=dim,
                    batch_q=1,
                    threads=int(threads),
                    k=k,
                    recall_at_10=None,
                    ndcg_at_10=None,
                    qps=0.0,
                    p50_ms=0.0,
                    p99_ms=0.0,
                    batch_p50_ms=0.0,
                    bytes_scanned_per_vec=0.0,
                    total_bytes_per_vec=0.0,
                    build_s=0.0,
                    status="skipped",
                    skip_reason=f"sqlite_vec {arm_name} failed: {type(exc).__name__}: {exc}",
                    params={"actual_threads": 1, "thread_cap_note": "sqlite-vec is single-threaded (actual_threads=1)"},
                )
            )
        finally:
            conn.close()


def run_peer_benchmarks(
    data_dir: Path | str,
    *,
    jsonl_out: Path | str | None = None,
    preset: str = "smoke",
    threads: int = 0,
    repeats: int = 3,
    q1_samples: int = 32,
    engines: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Run all peer adapters in-process (intended to execute inside the isolated peer venv)."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"preset must be one of {VALID_PRESETS}, got {preset!r}")
    host = detect_host_metadata()
    eff_threads = int(threads) if int(threads) > 0 else default_matched_threads(host)
    bundle = load_dataset_bundle(data_dir)
    corpus: np.ndarray = bundle["corpus"]
    queries: np.ndarray = bundle["queries"]
    gt_ids: np.ndarray = bundle["gt_ids"]
    qrels = bundle.get("qrels")
    dataset_tag = str(bundle["dataset"])
    k = int(gt_ids.shape[1])

    rows: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        rows.append(row)
        append_jsonl_row(jsonl_out, row)

    wanted = (
        {"faiss", "usearch", "turbovec", "rabitqlib", "sqlite_vec"}
        if not engines
        else {e.strip().lower().replace("-", "_") for e in engines}
    )

    if "faiss" in wanted:
        _build_and_eval_faiss_arms(
            corpus, queries, gt_ids, qrels,
            preset=preset, threads=eff_threads, k=k, repeats=repeats, q1_samples=q1_samples,
            host=host, dataset_tag=dataset_tag, emit=emit,
        )
    if "usearch" in wanted:
        _build_and_eval_usearch_arms(
            corpus, queries, gt_ids, qrels,
            preset=preset, threads=eff_threads, k=k, repeats=repeats, q1_samples=q1_samples,
            host=host, dataset_tag=dataset_tag, emit=emit,
        )
    if "turbovec" in wanted:
        _build_and_eval_turbovec_arms(
            corpus, queries, gt_ids, qrels,
            preset=preset, threads=eff_threads, k=k, repeats=repeats, q1_samples=q1_samples,
            host=host, dataset_tag=dataset_tag, emit=emit,
        )
    if "rabitqlib" in wanted:
        _build_and_eval_rabitqlib_arms(
            corpus, queries, gt_ids, qrels,
            preset=preset, threads=eff_threads, k=k, repeats=repeats, q1_samples=q1_samples,
            host=host, dataset_tag=dataset_tag, emit=emit,
        )
    if "sqlite_vec" in wanted:
        _build_and_eval_sqlite_vec_arms(
            corpus, queries, gt_ids, qrels,
            preset=preset, threads=eff_threads, k=k, q1_samples=q1_samples,
            host=host, dataset_tag=dataset_tag, emit=emit,
        )
    return rows


# ---------------------------------------------------------------------------
# Paired Alternating ABBA Harness (`abba` subcommand + persistent peer worker)
# ---------------------------------------------------------------------------


def run_paired_abba(
    arm_a_name: str,
    fn_a: Callable[[], dict[str, float]],
    arm_b_name: str,
    fn_b: Callable[[], dict[str, float]],
    *,
    reps: int = 3,
    warmup: bool = True,
    arm_a_recall: float | None = None,
    arm_b_recall: float | None = None,
    recall_tol: float = 0.01,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run paired alternating `A-B-B-A` reps (`reps >= 3`) to back any speed claim cleanly.

    Each rep executes ``A, B, B, A`` and pairs ``(mean_A_rep, mean_B_rep)`` to cancel linear
    thermal/cache drift while reporting min/median/max speedup and spread across reps.
    """
    if int(reps) < 3:
        raise ValueError(f"Paired ABBA requires reps >= 3 for defensible spread reporting, got {reps}")
    if warmup:
        fn_a()
        fn_b()

    rep_records: list[dict[str, Any]] = []
    speedups: list[float] = []
    a_qps_all: list[float] = []
    b_qps_all: list[float] = []
    a_p50_all: list[float] = []
    b_p50_all: list[float] = []

    for rep_i in range(int(reps)):
        a1 = fn_a()
        b1 = fn_b()
        b2 = fn_b()
        a2 = fn_a()

        a_qps = 0.5 * (float(a1["qps"]) + float(a2["qps"]))
        b_qps = 0.5 * (float(b1["qps"]) + float(b2["qps"]))
        a_p50 = 0.5 * (float(a1["p50_ms"]) + float(a2["p50_ms"]))
        b_p50 = 0.5 * (float(b1["p50_ms"]) + float(b2["p50_ms"]))
        sp = (a_qps / b_qps) if b_qps > 0.0 else 0.0

        speedups.append(sp)
        a_qps_all.append(a_qps)
        b_qps_all.append(b_qps)
        a_p50_all.append(a_p50)
        b_p50_all.append(b_p50)
        rep_records.append(
            {
                "rep": rep_i + 1,
                "order": "A-B-B-A",
                "a_qps": round(a_qps, 2),
                "b_qps": round(b_qps, 2),
                "a_p50_ms": round(a_p50, 5),
                "b_p50_ms": round(b_p50, 5),
                "speedup_a_vs_b_x": round(sp, 4),
            }
        )

    sp_arr = np.asarray(speedups, dtype=np.float64)
    min_sp = float(np.min(sp_arr))
    med_sp = float(np.median(sp_arr))
    max_sp = float(np.max(sp_arr))
    q75, q25 = np.percentile(sp_arr, [75, 25])
    iqr_sp = float(q75 - q25)
    spread_pct = ((max_sp - min_sp) / med_sp * 100.0) if med_sp > 0.0 else 0.0

    recall_ok = True
    if arm_a_recall is not None and arm_b_recall is not None:
        recall_ok = (float(arm_a_recall) + float(recall_tol)) >= float(arm_b_recall)

    defensible_win = bool(min_sp > 1.0 and recall_ok)
    return sanitize_receipt_obj(
        {
            "schema_version": SCHEMA_VERSION,
            "arm_a": str(arm_a_name),
            "arm_b": str(arm_b_name),
            "reps": int(reps),
            "schedule": "A-B-B-A",
            "arm_a_recall_at_10": arm_a_recall,
            "arm_b_recall_at_10": arm_b_recall,
            "a_median_qps": round(float(np.median(a_qps_all)), 2),
            "b_median_qps": round(float(np.median(b_qps_all)), 2),
            "a_median_p50_ms": round(float(np.median(a_p50_all)), 5),
            "b_median_p50_ms": round(float(np.median(b_p50_all)), 5),
            "min_speedup_x": round(min_sp, 4),
            "median_speedup_x": round(med_sp, 4),
            "max_speedup_x": round(max_sp, 4),
            "iqr_speedup_x": round(iqr_sp, 4),
            "spread_pct": round(spread_pct, 2),
            "defensible_win": defensible_win,
            "pair_reps": rep_records,
            "meta": dict(meta) if meta else {},
        }
    )


def _parse_bool_flag(raw: str, *, key: str, spec: str) -> bool:
    low = raw.strip().lower()
    if low in ("1", "true", "yes"):
        return True
    if low in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid boolean value {raw!r} for {key!r} in arm spec {spec!r}")


def _split_arm_spec(spec: str, *, strip_peer_prefix: bool = False) -> tuple[str, list[str], dict[str, str]]:
    parts = [p.strip() for p in str(spec).split(":") if p.strip()]
    if strip_peer_prefix and parts and parts[0].lower() == "peer":
        parts = parts[1:]
    if not parts:
        raise ValueError(f"Empty arm spec: {spec!r}")
    kind = parts[0].lower()
    kv: dict[str, str] = {}
    pos: list[str] = []
    for p in parts[1:]:
        if "=" in p:
            k_p, v_p = p.split("=", 1)
            k_clean = k_p.strip().lower()
            v_clean = v_p.strip()
            if not k_clean or not v_clean:
                raise ValueError(f"Malformed key=value token {p!r} in arm spec {spec!r}")
            if k_clean in kv:
                raise ValueError(f"Duplicate key {k_clean!r} in arm spec {spec!r}")
            kv[k_clean] = v_clean
        else:
            pos.append(p)
    return kind, pos, kv


def _get_aliased_kv(
    kv: Mapping[str, str],
    short_k: str,
    long_k: str,
    default: Any,
    *,
    spec: str,
    cast: Callable[[str], Any] = str,
) -> Any:
    """Resolve short/long aliased keys, failing closed when both are supplied with conflicting values."""
    has_s = short_k in kv
    has_l = long_k in kv
    if has_s and has_l:
        vs = cast(kv[short_k])
        vl = cast(kv[long_k])
        if vs != vl:
            raise ValueError(f"Conflicting options {short_k}={kv[short_k]!r} vs {long_k}={kv[long_k]!r} in spec {spec!r}")
        return vs
    if has_s:
        return cast(kv[short_k])
    if has_l:
        return cast(kv[long_k])
    return default


def _parse_local_vpack_spec(spec: str, *, default_cpu_backend: str = "auto") -> tuple[str, dict[str, Any]]:
    """Strictly parse a local ABBA arm spec, rejecting unknown positional or key=value tokens."""
    kind, pos, kv = _split_arm_spec(spec, strip_peer_prefix=False)
    if kind == "vpack":
        allowed_kv = {
            "codec",
            "r",
            "rerank_top_r",
            "q",
            "query_bits",
            "fastscan",
            "backend",
            "metal",
            "enc",
            "l5_encoder",
            "cm",
            "l5_compand_mode",
            "am",
            "l5_alpha_mode",
        }
        unknown_kv = sorted(set(kv) - allowed_kv)
        if unknown_kv:
            raise ValueError(f"Unrecognized vpack arm option(s) {unknown_kv} in spec {spec!r}")

        codec_pos: str | None = None
        qb_pos: int | None = None
        fs_pos: bool | None = None
        metal_pos: bool | None = None
        for tok in pos:
            low = tok.lower()
            if low in VPACK_CODECS:
                if codec_pos is not None:
                    raise ValueError(f"Duplicate codec token {tok!r} in spec {spec!r}")
                codec_pos = low
            elif re.fullmatch(r"q(\d+)", low):
                qv = int(low[1:])
                if qv not in (1, 4):
                    raise ValueError(f"Unsupported query_bits token {tok!r} in spec {spec!r}; expected q1 or q4")
                if qb_pos is not None:
                    raise ValueError(f"Duplicate query_bits token {tok!r} in spec {spec!r}")
                qb_pos = qv
            elif low in ("fastscan", "nofastscan"):
                val_fs = low == "fastscan"
                if fs_pos is not None and fs_pos != val_fs:
                    raise ValueError(f"Conflicting fastscan token {tok!r} in spec {spec!r}")
                fs_pos = val_fs
            elif low in ("metal", "cpu"):
                val_m = low == "metal"
                if metal_pos is not None and metal_pos != val_m:
                    raise ValueError(f"Conflicting device token {tok!r} in spec {spec!r}")
                metal_pos = val_m
            else:
                raise ValueError(f"Unrecognized vpack positional token {tok!r} in spec {spec!r}")

        if codec_pos is not None and "codec" in kv and kv["codec"].lower() != codec_pos:
            raise ValueError(f"Conflicting codec values ({codec_pos!r} vs {kv['codec']!r}) in spec {spec!r}")
        codec = (codec_pos or kv.get("codec", "pq4d_c16")).lower()
        if codec not in VPACK_CODECS:
            raise ValueError(f"Unsupported vpack codec {codec!r} in spec {spec!r}; expected one of {VPACK_CODECS}")

        if "r" in kv and "rerank_top_r" in kv and int(kv["r"]) != int(kv["rerank_top_r"]):
            raise ValueError(f"Conflicting rerank_top_r values in spec {spec!r}")
        rr = int(kv.get("r", kv.get("rerank_top_r", "50")))
        if rr < 0:
            raise ValueError(f"rerank_top_r must be >= 0, got {rr} in spec {spec!r}")

        if "q" in kv and "query_bits" in kv and int(kv["q"]) != int(kv["query_bits"]):
            raise ValueError(f"Conflicting query_bits values in spec {spec!r}")
        kv_qb_raw = kv.get("q", kv.get("query_bits"))
        if qb_pos is not None and kv_qb_raw is not None and int(kv_qb_raw) != qb_pos:
            raise ValueError(f"Conflicting query_bits values ({qb_pos} vs {kv_qb_raw}) in spec {spec!r}")
        qb = qb_pos if qb_pos is not None else int(kv_qb_raw if kv_qb_raw is not None else "4")
        if qb not in (1, 4):
            raise ValueError(f"query_bits must be 1 or 4, got {qb} in spec {spec!r}")

        kv_fs = _parse_bool_flag(kv["fastscan"], key="fastscan", spec=spec) if "fastscan" in kv else None
        if fs_pos is not None and kv_fs is not None and fs_pos != kv_fs:
            raise ValueError(f"Conflicting fastscan settings in spec {spec!r}")
        fastscan = fs_pos if fs_pos is not None else (True if kv_fs is None else kv_fs)

        kv_metal = _parse_bool_flag(kv["metal"], key="metal", spec=spec) if "metal" in kv else None
        if metal_pos is not None and kv_metal is not None and metal_pos != kv_metal:
            raise ValueError(f"Conflicting metal settings in spec {spec!r}")
        use_metal = metal_pos if metal_pos is not None else (False if kv_metal is None else kv_metal)

        l5_keys_used = set(kv) & {"enc", "l5_encoder", "cm", "l5_compand_mode", "am", "l5_alpha_mode"}
        if codec != "l5_r4" and l5_keys_used:
            raise ValueError(f"L5 options {sorted(l5_keys_used)} are only valid for codec='l5_r4', got {spec!r}")
        b_kw: dict[str, Any] = {}
        if codec == "l5_r4":
            b_kw["l5_encoder"] = _get_aliased_kv(kv, "enc", "l5_encoder", "B2_1x1", spec=spec)
            b_kw["l5_compand_mode"] = _get_aliased_kv(kv, "cm", "l5_compand_mode", "dg_55_75", spec=spec)
            b_kw["l5_alpha_mode"] = _get_aliased_kv(kv, "am", "l5_alpha_mode", "1a", spec=spec)

        return kind, {
            "codec": codec,
            "rerank_top_r": rr,
            "query_bits": qb,
            "fastscan": fastscan,
            "use_metal": use_metal,
            "backend": kv.get("backend", default_cpu_backend),
            "build_kw": b_kw,
        }

    if kind == "compact":
        allowed_kv = {"mode", "r", "rerank_top_r", "backend"}
        unknown_kv = sorted(set(kv) - allowed_kv)
        if unknown_kv:
            raise ValueError(f"Unrecognized compact arm option(s) {unknown_kv} in spec {spec!r}")
        if len(pos) > 1:
            raise ValueError(f"Unrecognized compact positional token(s) {pos[1:]!r} in spec {spec!r}")
        if pos and "mode" in kv and kv["mode"] != pos[0]:
            raise ValueError(f"Conflicting compact mode values ({pos[0]!r} vs {kv['mode']!r}) in spec {spec!r}")
        mode = pos[0] if pos else kv.get("mode", "binary_int8")
        if mode not in COMPACT_MODES:
            raise ValueError(f"Unsupported compact mode {mode!r} in spec {spec!r}; expected one of {COMPACT_MODES}")
        rr = _get_aliased_kv(kv, "r", "rerank_top_r", 100, spec=spec, cast=int)
        if rr < 0:
            raise ValueError(f"rerank_top_r must be >= 0, got {rr} in spec {spec!r}")
        return kind, {
            "mode": mode,
            "rerank_top_r": rr,
            "use_metal": False,
            "backend": kv.get("backend", default_cpu_backend),
        }

    if kind == "ivfpq4d":
        if pos:
            raise ValueError(f"Unrecognized ivfpq4d positional token(s) {pos!r} in spec {spec!r}")
        allowed_kv = {"nl", "nlist", "np", "nprobe", "rk", "rerank_k", "backend"}
        unknown_kv = sorted(set(kv) - allowed_kv)
        if unknown_kv:
            raise ValueError(f"Unrecognized ivfpq4d arm option(s) {unknown_kv} in spec {spec!r}")
        nl_val = _get_aliased_kv(kv, "nl", "nlist", None, spec=spec, cast=int)
        np_v = _get_aliased_kv(kv, "np", "nprobe", 16, spec=spec, cast=int)
        rk = _get_aliased_kv(kv, "rk", "rerank_k", 64, spec=spec, cast=int)
        if nl_val is not None and nl_val <= 0:
            raise ValueError(f"nlist must be > 0, got {nl_val!r} in spec {spec!r}")
        if np_v <= 0 or rk < 0:
            raise ValueError(f"Invalid ivfpq4d parameters np={np_v}, rk={rk} in spec {spec!r}")
        return kind, {
            "nlist": nl_val,
            "nprobe": np_v,
            "rerank_k": rk,
            "use_metal": False,
            "backend": kv.get("backend", default_cpu_backend),
        }

    if kind == "numpy":
        if pos or kv:
            raise ValueError(f"numpy arm does not accept extra tokens (pos={pos!r}, kv={kv!r}) in spec {spec!r}")
        return kind, {"use_metal": False, "backend": default_cpu_backend}

    raise ValueError(f"Unsupported local arm spec {spec!r}; expected vpack:..., compact:..., ivfpq4d:..., or numpy")


def _parse_peer_abba_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Strictly parse a peer ABBA arm spec, failing closed on unknown engines, modes, or options."""
    eng, pos, kv = _split_arm_spec(spec, strip_peer_prefix=True)
    eng = eng.replace("-", "_")

    if eng == "faiss":
        if len(pos) > 1:
            raise ValueError(f"Unrecognized faiss positional token(s) {pos[1:]!r} in spec {spec!r}")
        if pos and "mode" in kv and kv["mode"].lower() != pos[0].lower():
            raise ValueError(f"Conflicting faiss mode values ({pos[0]!r} vs {kv['mode']!r}) in spec {spec!r}")
        mode = (pos[0] if pos else kv.get("mode", "pqfs")).lower()
        allowed_modes = {"flat", "hnsw", "pqfs", "ivfpqfs", "rabitq"}
        if mode not in allowed_modes:
            raise ValueError(
                f"Unsupported faiss ABBA mode {mode!r} in spec {spec!r}; expected one of {sorted(allowed_modes)}"
            )
        allowed_by_mode = {
            "flat": {"mode"},
            "hnsw": {"mode", "ef", "m"},
            "pqfs": {"mode", "r"},
            "ivfpqfs": {"mode", "nl", "nlist", "np", "nprobe"},
            "rabitq": {"mode", "qb", "r"},
        }
        unknown_kv = sorted(set(kv) - allowed_by_mode[mode])
        if unknown_kv:
            raise ValueError(f"Unrecognized faiss:{mode} option(s) {unknown_kv} in spec {spec!r}")
        cfg: dict[str, Any] = {"mode": mode}
        if mode == "hnsw":
            ef_v = int(kv.get("ef", "64"))
            m_v = int(kv.get("m", "32"))
            if ef_v <= 0 or m_v <= 0:
                raise ValueError(f"faiss:hnsw requires ef > 0 and m > 0, got ef={ef_v}, m={m_v} in spec {spec!r}")
            cfg["ef"] = ef_v
            cfg["m"] = m_v
        elif mode == "pqfs":
            r_v = int(kv.get("r", "50"))
            if r_v < 0:
                raise ValueError(f"faiss:pqfs requires r >= 0, got r={r_v} in spec {spec!r}")
            cfg["r"] = r_v
        elif mode == "ivfpqfs":
            nl_val = _get_aliased_kv(kv, "nl", "nlist", None, spec=spec, cast=int)
            np_val = _get_aliased_kv(kv, "np", "nprobe", 16, spec=spec, cast=int)
            if nl_val is not None and nl_val <= 0:
                raise ValueError(f"faiss:ivfpqfs requires nlist > 0, got {nl_val} in spec {spec!r}")
            if np_val <= 0:
                raise ValueError(f"faiss:ivfpqfs requires nprobe > 0, got {np_val} in spec {spec!r}")
            cfg["nlist"] = nl_val
            cfg["nprobe"] = np_val
        elif mode == "rabitq":
            qb_v = int(kv.get("qb", "4"))
            r_v = int(kv.get("r", "50"))
            if qb_v <= 0 or r_v < 0:
                raise ValueError(f"faiss:rabitq requires qb > 0 and r >= 0, got qb={qb_v}, r={r_v} in spec {spec!r}")
            cfg["qb"] = qb_v
            cfg["r"] = r_v
        return eng, cfg

    if eng == "usearch":
        if len(pos) > 1:
            raise ValueError(f"Unrecognized usearch positional token(s) {pos[1:]!r} in spec {spec!r}")
        unknown_kv = sorted(set(kv) - {"dtype", "ef"})
        if unknown_kv:
            raise ValueError(f"Unrecognized usearch option(s) {unknown_kv} in spec {spec!r}")
        if pos and "dtype" in kv and kv["dtype"].lower() != pos[0].lower():
            raise ValueError(f"Conflicting usearch dtype values ({pos[0]!r} vs {kv['dtype']!r}) in spec {spec!r}")
        dt_name = (pos[0] if pos else kv.get("dtype", "f16")).lower()
        if dt_name not in ("f32", "f16", "i8", "b1"):
            raise ValueError(f"Unsupported usearch dtype {dt_name!r} in spec {spec!r}; expected f32, f16, i8, or b1")
        ef_v = int(kv.get("ef", "64"))
        if ef_v <= 0:
            raise ValueError(f"usearch requires ef > 0, got ef={ef_v} in spec {spec!r}")
        return eng, {"dtype": dt_name, "ef": ef_v}

    if eng == "turbovec":
        if len(pos) > 1:
            raise ValueError(f"Unrecognized turbovec positional token(s) {pos[1:]!r} in spec {spec!r}")
        unknown_kv = sorted(set(kv) - {"bits"})
        if unknown_kv:
            raise ValueError(f"Unrecognized turbovec option(s) {unknown_kv} in spec {spec!r}")
        if pos and not pos[0].isdigit():
            raise ValueError(f"Unrecognized turbovec positional token {pos[0]!r} in spec {spec!r}; expected 2 or 4")
        if pos and "bits" in kv and int(kv["bits"]) != int(pos[0]):
            raise ValueError(f"Conflicting turbovec bits ({pos[0]} vs {kv['bits']}) in spec {spec!r}")
        bits = int(kv.get("bits", pos[0] if pos else "4"))
        if bits not in (2, 4):
            raise ValueError(f"Unsupported turbovec bits {bits!r} in spec {spec!r}; expected 2 or 4")
        return eng, {"bits": bits}

    if eng == "rabitqlib":
        if pos:
            raise ValueError(f"Unrecognized rabitqlib positional token(s) {pos!r} in spec {spec!r}")
        unknown_kv = sorted(set(kv) - {"nbits", "nl", "nlist", "np", "nprobe"})
        if unknown_kv:
            raise ValueError(f"Unrecognized rabitqlib option(s) {unknown_kv} in spec {spec!r}")
        nb_v = int(kv.get("nbits", "4"))
        nl_val = _get_aliased_kv(kv, "nl", "nlist", None, spec=spec, cast=int)
        np_val = _get_aliased_kv(kv, "np", "nprobe", 16, spec=spec, cast=int)
        if nb_v <= 0:
            raise ValueError(f"rabitqlib requires nbits > 0, got {nb_v} in spec {spec!r}")
        if nl_val is not None and nl_val <= 0:
            raise ValueError(f"rabitqlib requires nlist > 0, got {nl_val} in spec {spec!r}")
        if np_val <= 0:
            raise ValueError(f"rabitqlib requires nprobe > 0, got {np_val} in spec {spec!r}")
        return eng, {
            "nbits": nb_v,
            "nlist": nl_val,
            "nprobe": np_val,
        }

    raise ValueError(f"Unsupported peer ABBA engine {eng!r}; expected 'faiss', 'usearch', 'turbovec', or 'rabitqlib'")


def build_local_vpack_arm(
    spec: str,
    corpus: np.ndarray,
    queries: np.ndarray,
    gt_ids: np.ndarray,
    *,
    k: int = 10,
    threads: int = 0,
    cpu_backend: str = "auto",
    batch_q: int = 0,
) -> tuple[Callable[[], dict[str, float]], float, Callable[[], None]]:
    """Build a callable timed arm from spec strings like `vpack:pq4d_c16:R=50`, `vpack:gw1b_fwht:q1:R=50`, `compact:binary_int8:R=100`, `ivfpq4d:nl=64:np=16:rk=64`."""
    kind, parsed = _parse_local_vpack_spec(spec, default_cpu_backend=cpu_backend)
    use_metal = bool(parsed["use_metal"])
    assert_zero_mlx(allow_metal=use_metal)

    _ensure_fast_shared_importable()
    from fast_shared import cpu_kernels as ck  # noqa: PLC0415
    from fast_shared import retrieval_index as ri  # noqa: PLC0415
    from fast_shared import vpack_compressed as vp_mod  # noqa: PLC0415
    from fast_shared.vpack_compressed import CompressedVPackIndex  # noqa: PLC0415
    from fast_shared.vpack_ivf import IVFPQ4DIndex  # noqa: PLC0415

    eff_threads = int(threads) if int(threads) > 0 else default_matched_threads()
    eff_be = ck.resolve_cpu_backend(parsed["backend"])  # type: ignore[arg-type]

    q_eval = queries[:1] if int(batch_q) == 1 else (queries[: int(batch_q)] if int(batch_q) > 0 else queries)
    q_cnt = int(q_eval.shape[0])
    cleanup: Callable[[], None] = lambda: None

    if kind == "vpack":
        codec = str(parsed["codec"])
        rr = int(parsed["rerank_top_r"])
        qb = int(parsed["query_bits"])
        fs = bool(parsed["fastscan"])
        b_kw = dict(parsed["build_kw"])
        idx = CompressedVPackIndex.build(
            corpus, codec=codec, include_rerank_fp16=(rr > 0), use_metal=use_metal, **b_kw  # type: ignore[arg-type]
        )

        def _run_q(qv: np.ndarray) -> np.ndarray:
            if use_metal:
                return idx.search_dense(qv, k=k, rerank_top_r=rr, use_metal=True, query_bits=qb)[0]
            return _vpack_cpu_search_with_threads(
                idx,
                qv,
                k=k,
                rerank_top_r=rr,
                query_bits=qb,
                fastscan=fs,
                cpu_backend=eff_be,
                max_threads=eff_threads,
                ck_mod=ck,
                vp_mod=vp_mod,
            )[0]

        pred_all = _run_q(queries)
        r10 = recall_at_k(pred_all, gt_ids, k)
    elif kind == "compact":
        mode = str(parsed["mode"])
        rr = int(parsed["rerank_top_r"])
        idx = ri.CompactRetrievalIndex(corpus, mode=mode, cpu_backend=eff_be, max_threads=eff_threads)  # type: ignore[arg-type]

        def _run_q(qv: np.ndarray) -> np.ndarray:
            return idx.search(qv, k=k, rerank_top_r=rr)[0]

        pred_all = _run_q(queries)
        r10 = recall_at_k(pred_all, gt_ids, k)
    elif kind == "ivfpq4d":
        nl = int(parsed["nlist"]) if parsed["nlist"] is not None else min(128, max(16, corpus.shape[0] // 128))
        np_v = int(parsed["nprobe"])
        rk = int(parsed["rerank_k"])
        ivf = IVFPQ4DIndex.build(
            corpus, nlist=nl, kmeans_iters=8, pq_iters=8, include_rerank_fp16=(rk > 0), cpu_backend=eff_be, max_threads=eff_threads  # type: ignore[arg-type]
        )
        cleanup = ivf.close

        def _run_q(qv: np.ndarray) -> np.ndarray:
            return ivf.search(qv, top_k=k, nprobe=np_v, rerank_k=rk, cpu_backend=eff_be, max_threads=eff_threads)[1]  # type: ignore[arg-type]

        pred_all = _run_q(queries)
        r10 = recall_at_k(pred_all, gt_ids, k)
    else:  # kind == "numpy"
        def _run_q(qv: np.ndarray) -> np.ndarray:
            return compute_exact_fp32_topk(corpus, qv, k=k)[0]

        r10 = 1.0

    def _bench_once() -> dict[str, float]:
        if q_cnt == 1:
            return measure_q1_latency_series(
                lambda qi: _run_q(queries[qi : qi + 1]), int(queries.shape[0]), warmup=0, max_timed_queries=min(32, int(queries.shape[0]))
            )
        return measure_latency_and_qps(lambda: _run_q(q_eval), q_cnt, warmup=0, repeats=3)

    return _bench_once, r10, cleanup


def run_persistent_peer_abba_worker(
    spec: str,
    data_dir: Path | str,
    *,
    threads: int = 0,
    batch_q: int = 0,
) -> None:
    """Persistent stdin/stdout JSON-line worker run inside the peer venv for zero-startup-noise ABBA."""
    eng, parsed = _parse_peer_abba_spec(spec)
    bundle = load_dataset_bundle(data_dir)
    corpus: np.ndarray = bundle["corpus"]
    queries: np.ndarray = bundle["queries"]
    gt_ids: np.ndarray = bundle["gt_ids"]
    k = int(gt_ids.shape[1])
    eff_threads = int(threads) if int(threads) > 0 else default_matched_threads()
    q_eval = queries[:1] if int(batch_q) == 1 else (queries[: int(batch_q)] if int(batch_q) > 0 else queries)
    q_cnt = int(q_eval.shape[0])
    n_docs, dim = int(corpus.shape[0]), int(corpus.shape[1])

    if eng == "faiss":
        import faiss  # noqa: PLC0415

        faiss.omp_set_num_threads(eff_threads)
        mode = str(parsed["mode"])
        search_params: Any = None
        if mode == "flat":
            idx = faiss.IndexFlatIP(dim)
            idx.add(corpus)
        elif mode == "hnsw":
            idx = faiss.IndexHNSWFlat(dim, int(parsed["m"]), faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 128
            idx.add(corpus)
            idx.hnsw.efSearch = int(parsed["ef"])
        elif mode == "pqfs":
            m_pq = dim // 4
            base = faiss.IndexPQFastScan(dim, m_pq, 4, faiss.METRIC_INNER_PRODUCT)
            base.train(corpus[: min(n_docs, 16384)])
            rr = int(parsed["r"])
            if rr > 0:
                idx = faiss.IndexRefineFlat(base)
                idx.add(corpus)
                idx.k_factor = float(max(k, rr)) / float(k)
            else:
                base.add(corpus)
                idx = base
        elif mode == "ivfpqfs":
            m_pq = dim // 4
            nl = int(parsed["nlist"]) if parsed["nlist"] is not None else min(128, max(16, n_docs // 128))
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFPQFastScan(quantizer, dim, nl, m_pq, 4, faiss.METRIC_INNER_PRODUCT)
            idx.train(corpus[: min(n_docs, 16384)])
            idx.add(corpus)
            idx.nprobe = min(int(parsed["nprobe"]), nl)
        elif mode == "rabitq":
            rabitq_cls = getattr(faiss, "IndexRaBitQFastScan", None) or getattr(faiss, "IndexRaBitQ", None)
            if rabitq_cls is None:
                raise ValueError("Installed faiss does not expose IndexRaBitQFastScan or IndexRaBitQ")
            base = rabitq_cls(dim, faiss.METRIC_INNER_PRODUCT)
            base.train(corpus[: min(n_docs, 16384)])
            qb_val = int(parsed["qb"])
            if hasattr(base, "qb"):
                base.qb = qb_val
            sp_cls = getattr(faiss, "RaBitQSearchParameters", None)
            base_sp = None
            if sp_cls is not None:
                base_sp = sp_cls()
                if hasattr(base_sp, "qb"):
                    base_sp.qb = qb_val
            rr = int(parsed["r"])
            if rr > 0:
                idx = faiss.IndexRefineFlat(base)
                idx.add(corpus)
                kf = float(max(k, rr)) / float(k)
                idx.k_factor = kf
                ref_sp_cls = getattr(faiss, "IndexRefineSearchParameters", None)
                if not hasattr(base, "qb") and base_sp is not None and ref_sp_cls is not None:
                    search_params = ref_sp_cls(k_factor=kf, base_index_params=base_sp)
            else:
                base.add(corpus)
                idx = base
                search_params = base_sp
        else:
            raise ValueError(f"Unsupported faiss ABBA mode {mode!r}")

        def _run_q(qv: np.ndarray) -> np.ndarray:
            if search_params is not None:
                _, ids = idx.search(qv, k, params=search_params)
            else:
                _, ids = idx.search(qv, k)
            return np.asarray(ids, dtype=np.int32)

    elif eng == "usearch":
        from usearch.index import Index as USearchIndex  # noqa: PLC0415

        dt_name = str(parsed["dtype"])
        ef = int(parsed["ef"])
        keys = np.arange(n_docs, dtype=np.uint64)
        if dt_name == "b1":
            idx = USearchIndex(ndim=dim, metric="hamming", dtype="b1", connectivity=16, expansion_add=64)
            packed_c = np.packbits((corpus > 0).astype(np.uint8), axis=1)
            idx.add(keys, packed_c, threads=eff_threads)
        else:
            idx = USearchIndex(ndim=dim, metric="ip", dtype=dt_name, connectivity=16, expansion_add=64)
            idx.add(keys, corpus, threads=eff_threads)
        idx.expansion_search = ef

        def _run_q(qv: np.ndarray) -> np.ndarray:
            qv_in = np.packbits((qv > 0).astype(np.uint8), axis=1) if dt_name == "b1" else qv
            arr = np.asarray(idx.search(qv_in, k, threads=eff_threads).keys, dtype=np.int32)
            return arr[None, :] if arr.ndim == 1 else arr

    elif eng == "turbovec":
        import turbovec  # noqa: PLC0415

        bits = int(parsed["bits"])
        idx = turbovec.TurboQuantIndex(dim=dim, bit_width=bits)
        cal_rng = np.random.default_rng(202612)
        idx.calibrate(np.ascontiguousarray(corpus[cal_rng.choice(n_docs, size=min(n_docs, 1024), replace=False)], dtype=np.float32))
        idx.add(corpus)
        idx.prepare()

        def _run_q(qv: np.ndarray) -> np.ndarray:
            q2 = qv[None, :] if qv.ndim == 1 else qv
            res = idx.search(q2, k)
            if isinstance(res, tuple) and len(res) >= 2:
                a0, a1 = np.asarray(res[0]), np.asarray(res[1])
                ids_arr = a1 if np.issubdtype(a1.dtype, np.integer) else a0
            else:
                ids_arr = np.asarray(res)
            arr = np.asarray(ids_arr, dtype=np.int32)
            return arr[None, :] if arr.ndim == 1 else arr

    else:  # eng == "rabitqlib"
        import rabitqlib  # noqa: PLC0415

        nb = int(parsed["nbits"])
        nl = int(parsed["nlist"]) if parsed["nlist"] is not None else min(128, max(16, n_docs // 128))
        np_v = int(parsed["nprobe"])
        idx = rabitqlib.IvfIndex(dim, nl, nbits=nb, metric="ip", seed=42)
        idx.train(corpus[: min(n_docs, 16384)], num_threads=eff_threads)
        idx.add(corpus, num_threads=eff_threads)

        def _run_q(qv: np.ndarray) -> np.ndarray:
            ids, _ = idx.search(qv, k, nprobe=min(np_v, nl), num_threads=eff_threads)
            arr = np.asarray(ids, dtype=np.int32)
            return arr[None, :] if arr.ndim == 1 else arr

    r10 = recall_at_k(_run_q(queries), gt_ids, k)
    sys.stdout.write(json.dumps({"event": "ready", "recall_at_10": r10}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        cmd_obj = json.loads(line)
        cmd = cmd_obj.get("cmd")
        if cmd == "quit":
            break
        if cmd == "bench":
            if q_cnt == 1:
                m = measure_q1_latency_series(
                    lambda qi: _run_q(queries[qi : qi + 1]), int(queries.shape[0]), warmup=0, max_timed_queries=min(32, int(queries.shape[0]))
                )
            else:
                m = measure_latency_and_qps(lambda: _run_q(q_eval), q_cnt, warmup=0, repeats=3)
            sys.stdout.write(json.dumps(m) + "\n")
            sys.stdout.flush()


# ---------------------------------------------------------------------------
# Recall-Target Pareto Extraction & Markdown/JSON Report Generator (`report`)
# ---------------------------------------------------------------------------


def _fmt_opt_float(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "-"
    return f"{float(val):{fmt}}"


def _parse_abba_arm_engine_and_device(arm_name: str) -> tuple[str, str]:
    tokens = [t.strip().lower() for t in str(arm_name).split(":") if t.strip()]
    if tokens and tokens[0] == "peer":
        tokens = tokens[1:]
    if not tokens:
        return ("", "cpu")
    eng = tokens[0].replace("-", "_")

    def _is_metal_tok(tok: str) -> bool:
        if tok == "metal":
            return True
        if "=" in tok:
            k_p, v_p = tok.split("=", 1)
            return k_p.strip() == "metal" and v_p.strip() in ("1", "true", "yes")
        return False

    is_metal = any(_is_metal_tok(tok) for tok in tokens[1:])
    return (eng, "metal" if is_metal else "cpu")


def _matching_abba_win(
    abba_receipts: Sequence[Mapping[str, Any]],
    *,
    native_row: Mapping[str, Any],
    peer_row: Mapping[str, Any],
    target: float | None = None,
) -> Mapping[str, Any] | None:
    """Return a paired ABBA receipt only if it strictly validates `native_row` beating `peer_row` on the same slice."""
    nat_eng = str(native_row.get("engine", "")).lower()
    nat_dev = str(native_row.get("device", "cpu")).lower()
    peer_eng = str(peer_row.get("engine", "")).lower()
    peer_dev = str(peer_row.get("device", "cpu")).lower()

    for rec in abba_receipts:
        if not rec.get("defensible_win"):
            continue
        if int(rec.get("reps", 0)) < 3:
            continue
        if float(rec.get("min_speedup_x", 0.0)) <= 1.0:
            continue
        if float(rec.get("a_median_qps", 0.0)) <= float(rec.get("b_median_qps", 0.0)):
            continue
        if target is not None:
            ra = rec.get("arm_a_recall_at_10")
            rb = rec.get("arm_b_recall_at_10")
            if ra is None or rb is None or float(ra) < float(target) or float(rb) < float(target):
                continue
        a_eng, a_dev = _parse_abba_arm_engine_and_device(str(rec.get("arm_a", "")))
        b_eng, b_dev = _parse_abba_arm_engine_and_device(str(rec.get("arm_b", "")))
        if a_eng != nat_eng or a_dev != nat_dev:
            continue
        if b_eng != peer_eng or b_dev != peer_dev:
            continue
        meta = rec.get("meta")
        if not isinstance(meta, Mapping):
            continue
        # Fail closed on required slice metadata (must match both native_row and peer_row)
        m_chip = meta.get("chip")
        m_ds = meta.get("dataset")
        m_nd = meta.get("n_docs")
        m_bq = meta.get("batch_q")
        if m_chip is None or m_ds is None or m_nd is None or m_bq is None:
            continue
        if str(m_chip) != str(native_row.get("chip")) or str(m_chip) != str(peer_row.get("chip")):
            continue
        if str(m_ds) != str(native_row.get("dataset")) or str(m_ds) != str(peer_row.get("dataset")):
            continue
        if int(m_nd) != int(native_row.get("n_docs", 0)) or int(m_nd) != int(peer_row.get("n_docs", 0)):
            continue
        if int(m_bq) != int(native_row.get("batch_q", 0)) or int(m_bq) != int(peer_row.get("batch_q", 0)):
            continue
        m_thr = meta.get("threads")
        if nat_dev == "cpu" and (m_thr is None or int(m_thr) != int(native_row.get("threads", 0))):
            continue
        if peer_dev == "cpu" and (m_thr is None or int(m_thr) != int(peer_row.get("threads", 0))):
            continue
        return rec
    return None


def extract_recall_pareto(
    rows: Sequence[Mapping[str, Any]],
    *,
    targets: Sequence[float] = DEFAULT_RECALL_TARGETS,
    family: str = "dense",
    batch_q: int | None = None,
    device: str | None = None,
    split_by_device: bool = False,
) -> dict[str, dict[str, dict[str, Any] | None]]:
    """For each engine (or `(engine, device)` when `split_by_device=True`) and recall target, pick the fastest config.

    Returns ``{key: {f"{target:.2f}": best_row_or_None}}`` where ``key`` is ``engine`` (default) or
    ``f"{engine}|{device}"`` when ``split_by_device=True``.
    """
    filtered = [
        dict(r)
        for r in rows
        if r.get("status") == "ok"
        and r.get("family") == family
        and r.get("recall_at_10") is not None
        and (batch_q is None or int(r.get("batch_q", 0)) == int(batch_q))
        and (device is None or str(r.get("device", "cpu")).lower() == str(device).lower())
    ]

    def _row_key(r: Mapping[str, Any]) -> str:
        eng = str(r["engine"])
        if split_by_device:
            return f"{eng}|{str(r.get('device', 'cpu')).lower()}"
        return eng

    keys = sorted({_row_key(r) for r in filtered})
    out: dict[str, dict[str, dict[str, Any] | None]] = {}
    for k_id in keys:
        eng_rows = [r for r in filtered if _row_key(r) == k_id]
        out[k_id] = {}
        for tgt in targets:
            t_key = f"{float(tgt):.2f}"
            eligible = [r for r in eng_rows if float(r["recall_at_10"]) >= float(tgt)]
            if not eligible:
                out[k_id][t_key] = None
                continue
            # Highest QPS, tie-broken by smallest bytes_scanned_per_vec then total_bytes_per_vec
            best = max(
                eligible,
                key=lambda r: (
                    float(r.get("qps", 0.0)),
                    -float(r.get("bytes_scanned_per_vec", 1e12)),
                    -float(r.get("total_bytes_per_vec", 1e12)),
                ),
            )
            out[k_id][t_key] = best
    return out


def build_website_verdict(
    rows: Sequence[Mapping[str, Any]],
    abba_receipts: Sequence[Mapping[str, Any]] = (),
    *,
    target: float = 0.95,
    maxsim_recall_floor: float = 0.85,
) -> str:
    """Synthesize a strict, honest, one-paragraph website verdict from matched-slice rows & ABBA receipts.

    CPU-vs-CPU claims are strictly scoped to a single matched ``(chip, dataset, n_docs, batch_q, threads)``
    slice. Metal GPU rows are evaluated separately and never described as "at matched thread count".
    """
    dense_ok = [
        r for r in rows if r.get("status") == "ok" and r.get("family") == "dense" and r.get("recall_at_10") is not None
    ]
    if not dense_ok:
        return (
            "No completed single-vector dense benchmark rows are present yet; do not publish speed or size "
            "claims until matched-thread vpack and peer runs finish on target hardware."
        )

    native_engines = {"vpack", "compact", "ivfpq4d"}
    peer_engine_set = {"faiss", "usearch", "turbovec", "rabitqlib", "sqlite_vec"}

    # Select primary comparison slice: prefer largest n_docs, then presence of both native+peer CPU rows, then largest batch_q & threads
    slice_map: dict[tuple[str, str, int, int, int], list[Mapping[str, Any]]] = {}
    for r in dense_ok:
        skey = (
            str(r.get("chip", "unknown")),
            str(r.get("dataset", "unknown")),
            int(r.get("n_docs", 0)),
            int(r.get("batch_q", 1)),
            int(r.get("threads", 0)),
        )
        slice_map.setdefault(skey, []).append(r)

    def _slice_rank(item: tuple[tuple[str, str, int, int, int], list[Mapping[str, Any]]]) -> tuple[int, int, int, int, int]:
        (chip_s, ds_s, nd_s, bq_s, thr_s), srows = item
        cpu_engs = {str(r.get("engine")) for r in srows if str(r.get("device", "cpu")).lower() == "cpu"}
        has_both_cpu = int(bool(cpu_engs & native_engines) and bool(cpu_engs & peer_engine_set))
        has_nat_cpu = int(bool(cpu_engs & native_engines))
        return (nd_s, has_both_cpu, has_nat_cpu, bq_s, thr_s)

    (eval_chip, eval_ds, eval_nd, eval_bq, eval_thr), slice_rows = max(slice_map.items(), key=_slice_rank)
    t_key = f"{target:.2f}"

    pareto_cpu = extract_recall_pareto(slice_rows, targets=(target,), family="dense", batch_q=eval_bq, device="cpu")
    native_cpu_cands = [
        pareto_cpu[e][t_key] for e in ("vpack", "compact", "ivfpq4d") if e in pareto_cpu and pareto_cpu[e].get(t_key) is not None
    ]
    best_native_cpu = max(native_cpu_cands, key=lambda r: float(r["qps"])) if native_cpu_cands else None

    peer_cpu_engines = [e for e in ("faiss", "usearch", "turbovec", "rabitqlib", "sqlite_vec") if e in pareto_cpu]
    peer_cpu_bests = [(e, pareto_cpu[e][t_key]) for e in peer_cpu_engines if pareto_cpu[e].get(t_key) is not None]
    best_peer_cpu = max(peer_cpu_bests, key=lambda pair: float(pair[1]["qps"])) if peer_cpu_bests else None

    # Metal GPU rows on the same (chip, dataset, n_docs, batch_q) evaluated strictly separately from CPU threads
    metal_slice_rows = [
        r
        for r in dense_ok
        if str(r.get("device", "cpu")).lower() == "metal"
        and str(r.get("chip", "unknown")) == eval_chip
        and str(r.get("dataset", "unknown")) == eval_ds
        and int(r.get("n_docs", 0)) == eval_nd
        and int(r.get("batch_q", 1)) == eval_bq
    ]
    pareto_metal = extract_recall_pareto(metal_slice_rows, targets=(target,), family="dense", batch_q=eval_bq, device="metal")
    native_metal_cands = [
        pareto_metal[e][t_key] for e in ("vpack", "compact", "ivfpq4d") if e in pareto_metal and pareto_metal[e].get(t_key) is not None
    ]
    best_native_metal = max(native_metal_cands, key=lambda r: float(r["qps"])) if native_metal_cands else None

    parts: list[str] = []
    slice_desc = f"{eval_chip} ({eval_ds}, N={eval_nd:,}, batch Q={eval_bq}, threads={eval_thr}, recall@10 >= {target:.2f})"
    if best_native_cpu is not None:
        parts.append(
            f"On {slice_desc}, the fastest fast-silicon CPU configuration is "
            f"`{best_native_cpu['engine']}:{best_native_cpu['config']}` at "
            f"{best_native_cpu['qps']:,.0f} QPS ({best_native_cpu['bytes_scanned_per_vec']:.0f} B/vec scanned, "
            f"{best_native_cpu['total_bytes_per_vec']:.0f} B/vec total)."
        )
    elif best_native_metal is not None:
        parts.append(
            f"On {eval_chip} ({eval_ds}, N={eval_nd:,}, batch Q={eval_bq}, recall@10 >= {target:.2f}), "
            f"no CPU fast-silicon configuration cleared the target; on Metal GPU (non-CPU accelerator), "
            f"`{best_native_metal['engine']}:{best_native_metal['config']}` reaches "
            f"{best_native_metal['qps']:,.0f} QPS ({best_native_metal['bytes_scanned_per_vec']:.0f} B/vec scanned, "
            f"{best_native_metal['total_bytes_per_vec']:.0f} B/vec total)."
        )
    else:
        parts.append(
            f"On {slice_desc}, no fast-silicon native configuration cleared recall@10 >= {target:.2f} in this dataset."
        )

    if best_peer_cpu is not None and best_native_cpu is not None:
        p_eng, p_row = best_peer_cpu
        if float(best_native_cpu["qps"]) > float(p_row["qps"]):
            matched_abba = _matching_abba_win(abba_receipts, native_row=best_native_cpu, peer_row=p_row, target=target)
            if matched_abba is not None:
                parts.append(
                    f"Backed by paired ABBA validation ({matched_abba['median_speedup_x']:.2f}x median, "
                    f"min {matched_abba['min_speedup_x']:.2f}x), CPU fast-silicon exceeds `{p_eng}:{p_row['config']}` "
                    f"({p_row['qps']:,.0f} QPS, {p_row['bytes_scanned_per_vec']:.0f} B/vec scanned) at matched thread count (threads={eval_thr})."
                )
            else:
                parts.append(
                    f"Although single-run CPU QPS exceeds `{p_eng}:{p_row['config']}` ({p_row['qps']:,.0f} QPS), "
                    "run a >=3-rep matched paired ABBA before publishing any speed superiority claim."
                )
        else:
            parts.append(
                f"Against tuned CPU peers at matched thread count (threads={eval_thr}), `{p_eng}:{p_row['config']}` leads "
                f"on raw single-vector QPS at {p_row['qps']:,.0f} QPS ({p_row['bytes_scanned_per_vec']:.0f} B/vec scanned), "
                "so do not claim CPU vpack is faster than FAISS/USearch on single-vector QPS; instead, defensible claims "
                "focus on zero-dependency single-file `.vpack` compactness, multi-vector MaxSim acceleration, "
                "and recall-per-candidate efficiency."
            )
    elif not peer_cpu_engines:
        parts.append(
            "No CPU peer engine rows were included in this matched slice; keep website claims scoped to internal exact "
            "baselines and memory compression ratios until matched peer JSONL rows and paired ABBA receipts are merged."
        )

    # Separate Metal GPU vs CPU peer reporting (never conflate with matched-thread CPU claims!)
    if best_native_metal is not None and best_peer_cpu is not None:
        p_eng, p_row = best_peer_cpu
        if float(best_native_metal["qps"]) > float(p_row["qps"]):
            matched_metal_abba = _matching_abba_win(abba_receipts, native_row=best_native_metal, peer_row=p_row, target=target)
            if matched_metal_abba is not None:
                parts.append(
                    f"Separately on Metal GPU (non-CPU accelerator), backed by paired ABBA validation "
                    f"({matched_metal_abba['median_speedup_x']:.2f}x median), `{best_native_metal['engine']}:{best_native_metal['config']}` "
                    f"({best_native_metal['qps']:,.0f} QPS) exceeds CPU `{p_eng}:{p_row['config']}` ({p_row['qps']:,.0f} QPS)."
                )
            else:
                parts.append(
                    f"Separately on Metal GPU (non-CPU accelerator), single-run `{best_native_metal['engine']}:{best_native_metal['config']}` "
                    f"({best_native_metal['qps']:,.0f} QPS) exceeds CPU `{p_eng}:{p_row['config']}` ({p_row['qps']:,.0f} QPS), "
                    "but run a >=3-rep matched paired ABBA before publishing any speed superiority claim."
                )
        else:
            parts.append(
                f"Separately on Metal GPU (non-CPU accelerator), `{best_native_metal['engine']}:{best_native_metal['config']}` "
                f"reaches {best_native_metal['qps']:,.0f} QPS vs CPU `{p_eng}:{p_row['config']}` ({p_row['qps']:,.0f} QPS)."
            )

    # Multi-vector MaxSim verdict strictly gated on recall floor and matched (chip, dataset, n_docs)
    maxsim_ok = [
        r for r in rows if r.get("status") == "ok" and r.get("family") == "maxsim" and r.get("recall_at_10") is not None
    ]
    if maxsim_ok:
        ms_exact_all = [r for r in maxsim_ok if r.get("engine") == "numpy_exact"]
        ms_fast_all = [
            r
            for r in maxsim_ok
            if r.get("engine") != "numpy_exact" and float(r["recall_at_10"]) >= float(maxsim_recall_floor)
        ]
        # Prefer same (chip, dataset) as primary slice; match exact baseline on (chip, dataset, n_docs)
        exact_by_slice = {
            (str(r.get("chip", "unknown")), str(r.get("dataset", "unknown")), int(r.get("n_docs", 0))): r
            for r in ms_exact_all
        }
        ms_pairs: list[tuple[int, float, Mapping[str, Any], Mapping[str, Any]]] = []
        for fr in ms_fast_all:
            mk = (str(fr.get("chip", "unknown")), str(fr.get("dataset", "unknown")), int(fr.get("n_docs", 0)))
            ex = exact_by_slice.get(mk)
            if ex is not None:
                same_primary = int(mk[0] == eval_chip and mk[1] == eval_ds)
                ms_pairs.append((same_primary, float(fr.get("qps", 0.0)), fr, ex))
        if ms_pairs:
            _, _, best_ms, ex_ms = max(ms_pairs, key=lambda x: (x[0], x[1]))
            base_qps = max(float(ex_ms.get("qps", 0.0)), 1e-9)
            ms_sp = float(best_ms.get("qps", 0.0)) / base_qps
            parts.append(
                f"For multi-vector MaxSim (recall@10 >= {maxsim_recall_floor:.2f}), "
                f"`{best_ms['engine']}:{best_ms['config']}` reaches "
                f"{best_ms['qps']:,.1f} QPS ({ms_sp:.1f}x exact NumPy MaxSim, "
                f"recall@10={_fmt_opt_float(best_ms.get('recall_at_10'))})."
            )

    return sanitize_receipt_text(" ".join(parts))


def generate_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    abba_receipts: Sequence[Mapping[str, Any]] = (),
    targets: Sequence[float] = DEFAULT_RECALL_TARGETS,
) -> tuple[dict[str, Any], str]:
    """Merge JSONL benchmark rows (+ optional ABBA receipts) into sanitized JSON summary + Markdown report."""
    clean_rows = [sanitize_receipt_obj(dict(r)) for r in rows]
    clean_abba = [sanitize_receipt_obj(dict(a)) for a in abba_receipts]
    ok_rows = [r for r in clean_rows if r.get("status") == "ok"]
    skipped_rows = [r for r in clean_rows if r.get("status") != "ok"]

    chips = sorted({str(r.get("chip", "unknown")) for r in ok_rows})
    datasets = sorted({str(r.get("dataset", "unknown")) for r in ok_rows})
    branches = sorted({str(r.get("branch", "unknown")) for r in ok_rows})
    verdict = build_website_verdict(clean_rows, clean_abba)

    md: list[str] = []
    md.append("# VPack Head-to-Head Peer Benchmark Report (`fs-vc72`)")
    md.append("")
    md.append(f"- **Chips:** {', '.join(chips) if chips else 'none'}")
    md.append(f"- **Datasets:** {', '.join(datasets) if datasets else 'none'}")
    md.append(f"- **Branches:** {', '.join(branches) if branches else 'none'}")
    md.append(f"- **Rows merged:** {len(ok_rows)} ok, {len(skipped_rows)} skipped/error")
    md.append("")
    md.append("## Website Verdict")
    md.append("")
    md.append(verdict)
    md.append("")

    # Per-chip, per-dataset, per-n_docs, per-batch_q, per-threads recall-target Pareto tables (strict apples-to-apples N & separate CPU vs Metal!)
    pareto_summary: dict[str, Any] = {}
    group_keys = sorted(
        {
            (
                str(r.get("chip", "unknown")),
                str(r.get("dataset", "unknown")),
                int(r.get("n_docs", 0)),
                int(r.get("batch_q", 1)),
                int(r.get("threads", 0)),
            )
            for r in ok_rows
            if r.get("family") == "dense"
        }
    )
    for chip, ds, nd, bq, thr in group_keys:
        grp_rows = [
            r
            for r in ok_rows
            if r.get("family") == "dense"
            and str(r.get("chip", "unknown")) == chip
            and str(r.get("dataset", "unknown")) == ds
            and int(r.get("n_docs", 0)) == nd
            and int(r.get("batch_q", 1)) == bq
            and int(r.get("threads", 0)) == thr
        ]
        pareto = extract_recall_pareto(grp_rows, targets=targets, family="dense", batch_q=bq, split_by_device=True)
        g_label = f"{chip} | {ds} | N={nd:,} | Q={bq} | threads={thr}"
        pareto_summary[g_label] = pareto
        md.append(f"## Recall-Target Pareto — {g_label}")
        md.append("")
        md.append(
            "| Engine | Device | Target R@10 | Fastest Config | QPS | p50 (ms) | p99 (ms) | R@10 | nDCG@10 | Scan B/vec | Total B/vec | Build (s) |"
        )
        md.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tgt in targets:
            t_key = f"{float(tgt):.2f}"
            eng_entries: list[tuple[str, dict[str, Any] | None]] = [
                (eng_dev, pareto[eng_dev].get(t_key)) for eng_dev in pareto
            ]
            eng_entries.sort(key=lambda pair: -(float(pair[1]["qps"]) if pair[1] is not None else -1.0))
            for eng_dev, best in eng_entries:
                eng_name, dev_name = eng_dev.split("|", 1) if "|" in eng_dev else (eng_dev, "cpu")
                if best is None:
                    md.append(f"| `{eng_name}` | `{dev_name}` | {t_key} | _not reached_ | - | - | - | - | - | - | - | - |")
                else:
                    md.append(
                        f"| `{eng_name}` | `{dev_name}` | {t_key} | `{best['config']}` | {best['qps']:,.1f} | "
                        f"{best['p50_ms']:.4f} | {best['p99_ms']:.4f} | {_fmt_opt_float(best.get('recall_at_10'))} | "
                        f"{_fmt_opt_float(best.get('ndcg_at_10'))} | {best['bytes_scanned_per_vec']:.1f} | "
                        f"{best['total_bytes_per_vec']:.1f} | {best['build_s']:.2f} |"
                    )
        md.append("")

    # Metal vs NEON table (dense-only, matched on chip/dataset/n_docs/branch/batch_q/codec/query_bits/rerank_top_r/L5; defer heading until >=1 pair)
    metal_rows = [r for r in ok_rows if r.get("family") == "dense" and r.get("device") == "metal"]
    cpu_vpack_rows = [
        r for r in ok_rows if r.get("family") == "dense" and r.get("device") == "cpu" and r.get("engine") == "vpack"
    ]
    if metal_rows and cpu_vpack_rows:
        metal_md_rows: list[str] = []
        for mr in metal_rows:
            mp = mr.get("params") or {}
            codec = mp.get("codec", "")
            rr = mp.get("rerank_top_r")
            qb = mp.get("query_bits")
            l5_enc = mp.get("l5_encoder")
            l5_cm = mp.get("l5_compand_mode")
            l5_am = mp.get("l5_alpha_mode")
            matches = [
                cr
                for cr in cpu_vpack_rows
                if cr.get("chip") == mr.get("chip")
                and cr.get("dataset") == mr.get("dataset")
                and int(cr.get("n_docs", 0)) == int(mr.get("n_docs", 0))
                and cr.get("branch") == mr.get("branch")
                and int(cr.get("batch_q", 0)) == int(mr.get("batch_q", 0))
                and (cr.get("params") or {}).get("codec") == codec
                and (cr.get("params") or {}).get("rerank_top_r") == rr
                and (cr.get("params") or {}).get("query_bits") == qb
                and (cr.get("params") or {}).get("l5_encoder") == l5_enc
                and (cr.get("params") or {}).get("l5_compand_mode") == l5_cm
                and (cr.get("params") or {}).get("l5_alpha_mode") == l5_am
            ]
            if matches:
                cr = max(matches, key=lambda x: float(x.get("qps", 0.0)))
                ratio = (float(mr["qps"]) / float(cr["qps"])) if float(cr["qps"]) > 0 else 0.0
                l5_suffix = f"/{l5_enc}/{l5_cm}/{l5_am}" if codec == "l5_r4" and l5_enc else ""
                metal_md_rows.append(
                    f"| {mr['chip']} | {mr.get('dataset', '-')} | {int(mr.get('n_docs', 0)):,} | "
                    f"`{mr.get('branch', '-')}` | `{codec}{l5_suffix}` (q{qb}/R={rr}) | {mr['batch_q']} | "
                    f"{mr['qps']:,.1f} | {cr['qps']:,.1f} | {ratio:.2f}x | "
                    f"{_fmt_opt_float(mr.get('recall_at_10'))} | {_fmt_opt_float(cr.get('recall_at_10'))} |"
                )
        if metal_md_rows:
            md.append("## Metal vs CPU (NEON) Comparison")
            md.append("")
            md.append("| Chip | Dataset | N | Branch | Codec | Batch Q | Metal QPS | CPU QPS | Metal/CPU | Metal R@10 | CPU R@10 |")
            md.append("| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            md.extend(metal_md_rows)
            md.append("")

    # MaxSim table
    maxsim_rows = [r for r in ok_rows if r.get("family") == "maxsim"]
    if maxsim_rows:
        md.append("## Multi-Vector MaxSim Table")
        md.append("")
        md.append("| Chip | Engine | Config | Threads | QPS | p50 (ms) | R@10 | Scan B/tok | Total B/tok | Build (s) |")
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in sorted(maxsim_rows, key=lambda x: -float(x.get("qps", 0.0))):
            md.append(
                f"| {r['chip']} | `{r['engine']}` | `{r['config']}` | {r['threads']} | "
                f"{r['qps']:,.1f} | {r['p50_ms']:.4f} | {_fmt_opt_float(r.get('recall_at_10'))} | "
                f"{r['bytes_scanned_per_vec']:.1f} | {r['total_bytes_per_vec']:.1f} | {r['build_s']:.2f} |"
            )
        md.append("")

    # Filtered table
    filt_rows = [r for r in ok_rows if r.get("family") == "filtered"]
    if filt_rows:
        md.append("## Filtered Search Table")
        md.append("")
        md.append("| Chip | Engine | Config | Batch Q | QPS | p50 (ms) | R@10 | Leaked |")
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for r in filt_rows:
            leaked = (r.get("params") or {}).get("leaked_disallowed", "-")
            md.append(
                f"| {r['chip']} | `{r['engine']}` | `{r['config']}` | {r['batch_q']} | "
                f"{r['qps']:,.1f} | {r['p50_ms']:.4f} | {_fmt_opt_float(r.get('recall_at_10'))} | {leaked} |"
            )
        md.append("")

    # Branch delta (when multiple branches are merged, keyed on full slice tuple to prevent cross-chip/dataset/device collisions)
    if len(branches) >= 2:
        b0, b1 = branches[0], branches[1]
        md.append(f"## Branch Delta (`{b0}` vs `{b1}`)")
        md.append("")
        md.append(
            f"| Chip | Dataset | N | Family | Device | Thr | Engine | Config | Batch Q | `{b0}` QPS | `{b1}` QPS | Delta |"
        )
        md.append("| --- | --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |")

        def _delta_key(r: Mapping[str, Any]) -> tuple[str, str, int, str, str, int, str, str, int]:
            return (
                str(r.get("chip", "unknown")),
                str(r.get("dataset", "unknown")),
                int(r.get("n_docs", 0)),
                str(r.get("family", "dense")),
                str(r.get("device", "cpu")),
                int(r.get("threads", 0)),
                str(r["engine"]),
                str(r["config"]),
                int(r["batch_q"]),
            )

        idx0 = {_delta_key(r): r for r in ok_rows if r.get("branch") == b0}
        idx1 = {_delta_key(r): r for r in ok_rows if r.get("branch") == b1}
        for key in sorted(set(idx0) & set(idx1)):
            r0, r1 = idx0[key], idx1[key]
            delta = (float(r1["qps"]) / float(r0["qps"])) if float(r0["qps"]) > 0 else 0.0
            md.append(
                f"| {key[0]} | {key[1]} | {key[2]:,} | `{key[3]}` | `{key[4]}` | {key[5]} | "
                f"`{key[6]}` | `{key[7]}` | {key[8]} | {r0['qps']:,.1f} | {r1['qps']:,.1f} | {delta:.2f}x |"
            )
        md.append("")

    # Paired ABBA table
    if clean_abba:
        md.append("## Paired Alternating ABBA Verification")
        md.append("")
        md.append("| Arm A | Arm B | Reps | A QPS | B QPS | Min / Med / Max Speedup | Spread % | Defensible Win |")
        md.append("| --- | --- | ---: | ---: | ---: | --- | ---: | --- |")
        for a in clean_abba:
            md.append(
                f"| `{a['arm_a']}` | `{a['arm_b']}` | {a['reps']} | {a['a_median_qps']:,.1f} | "
                f"{a['b_median_qps']:,.1f} | {a['min_speedup_x']:.2f}x / {a['median_speedup_x']:.2f}x / {a['max_speedup_x']:.2f}x | "
                f"{a['spread_pct']:.1f}% | {'YES' if a['defensible_win'] else 'NO'} |"
            )
        md.append("")

    # Skipped peers transparency section
    if skipped_rows:
        md.append("## Skipped / Unavailable Peer Arms")
        md.append("")
        for sr in skipped_rows:
            md.append(f"- `{sr.get('engine')}` (`{sr.get('config')}`): {sr.get('skip_reason')}")
        md.append("")

    report_json = sanitize_receipt_obj(
        {
            "schema_version": SCHEMA_VERSION,
            "chips": chips,
            "datasets": datasets,
            "branches": branches,
            "counts": {"ok": len(ok_rows), "skipped_or_error": len(skipped_rows)},
            "website_verdict": verdict,
            "pareto": pareto_summary,
            "abba": clean_abba,
            "skipped": skipped_rows,
        }
    )
    report_md = sanitize_receipt_text("\n".join(md) + "\n")
    return report_json, report_md
