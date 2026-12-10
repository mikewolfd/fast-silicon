#!/usr/bin/env python3
"""Singular "Hardest Part of Every Benchmark" Gauntlet Runner for ``fast-silicon``.

Runs the empirically hardest, highest-variance (regression-sensitive) and structurally
most demanding slice of every benchmark in one serialized command under a single outer
``/tmp/m4_gpu_validation.lock`` with isolated child subprocesses per package.

Profiles:
  - ``standard`` (default, ~8-15 min): CPU/vpack FastScan kernel micro-gate + all 9
    packages' pinned hardest Cat 1-5 slices (encoders, decision models, 25p OCR hard slice,
    LLMs incl. ``fast-qwen4`` Cat 3+4 + Rung-2 ``mtp``/``gdn``/``cot``).
  - ``text-2m`` (``--text-2m``): High accuracy/min text-only gauntlet — CPU/vpack
    kernel gate + all 7 text packages (``fast-bge-small``, ``fast-embeddinggemma-2``,
    ``fast-pplx``, ``fast-gemma4``, ``fast-qwen3``, ``fast-gpt-oss``, ``fast-qwen4``).
    NO decision models, NO OCR. Add ``--skip-heavy`` to skip 20B/35B.
  - ``medium-2m`` (``--medium-2m``, ~2 min): Compact full-stack mixed-difficulty gauntlet
    interleaving Easy, Medium, and Hard items across all 9 packages + CPU/vpack.
  - ``ocr-hard-fast`` / ``ocr-hard-full``: Stratified 25p or full 100p decontaminated
    ``configs/ocr_hard_slice_v2.json`` OCR benchmark.
  - ``qwen4-hard``: ``fast-qwen4`` Cat 3+4 + Rung-2 (``mtp``, ``gdn``, ``cot``) + HW gate.
  - ``full`` (~20-30 min): ``standard`` + 100p ``ocr-hard-full`` + vision/visual-retrieval
    + ``fast-qwen4`` HW gate + ``benchmark_capabilities.py`` suites.

Stock MLX HuggingFace Baseline Mode:
  - Pass ``--stock-mlx-baseline`` (or ``--vs-stock-mlx``) on ANY profile to run every
    selected package head-to-head against the fastest commonly available stock MLX-optimized
    non-harness HuggingFace model (``mlx-lm``, ``mlx-vlm``, ``mlx-embeddings``,
    ``pplx-context-mlx`` — no CoreAI/CoreML/CPU tools) and render a paired comparison table.
  - Pass ``--stock-mlx-only`` to run ONLY those stock MLX HF baselines across the profile.

Zero duplicated inference or scoring logic: delegates model execution directly to
``scripts/benchmark_outcomes.py`` with ``--slice hardest|text-2m|medium-2m|ocr-hard-fast|ocr-hard-full``
and the pinned manifest ``configs/hardest_gauntlet.lock.json``, producing ``compare``-compatible JSON.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import numbers
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
for _pkg_src in (
    _REPO_ROOT / "packages" / "fast-shared" / "src",
):
    if _pkg_src.is_dir() and str(_pkg_src) not in sys.path:
        sys.path.insert(0, str(_pkg_src))

from fast_shared.bench import (
    GPU_LOCK_HELD_PATH_ENV,
    InsufficientUmaHeadroomError,
    SUSPECT_DCE_OR_CACHE_HIT_CODE,
    SwapWindowInfo,
    check_roofline_bw_sanity,
    check_system_quiescence,
    check_uma_headroom,
    collect_env_telemetry,
    locked_swap_window,
)
from fast_shared.outcome_eval import (
    DEFAULT_LOSSLESS_TOLERANCE,
    GAUNTLET_PROFILE_PACKAGES,
    HEAVY_PACKAGES,
    STOCK_MLX_FOR_FAST_PACKAGE,
    evaluate_promotion_gates,
    get_profile_datasets,
    load_hardest_manifest,
    load_lockfile,
    resolve_cache_dir,
    write_hardest_manifest,
)

_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
_OUTCOMES_SCRIPT = _SCRIPTS_DIR / "benchmark_outcomes.py"
_CAPABILITIES_SCRIPT = _SCRIPTS_DIR / "benchmark_capabilities.py"
_QWEN4_GATE_SCRIPT = _SCRIPTS_DIR / "bench_qwen4_hw_gate.py"
_SKYWORK_SCRIPT = _SCRIPTS_DIR / "bench_skywork_ms6.py"
_QWEN4_RUNG2_MANIFEST = _REPO_ROOT / "configs" / "qwen4-rung2-inputs.json"
_QWEN4_RUNG2_SUITES: tuple[str, ...] = ("mtp", "gdn", "cot")
_LLM_PACKAGES: frozenset[str] = frozenset({
    "fast-gemma4",
    "fast-qwen3",
    "fast-gpt-oss",
    "fast-qwen4",
    "public-gemma4",
    "public-qwen3.5",
    "public-gpt-oss",
    "public-qwen4",
})

_VISION_PACKAGES: tuple[str, ...] = (
    "fast-gemma4-vision",
    "fast-embeddinggemma-2-vision",
    "fast-pplx-vision",
)
_DEFAULT_CAPABILITY_SUITES: tuple[str, ...] = (
    "prefix-tree",
    "mtp-speculative",
    "encoder-finetune",
)

# Per-package default worker flags tuned for each profile so the hardest shipped path is exercised.
_PACKAGE_DEFAULT_EXTRA_FLAGS: dict[str, dict[str, str]] = {
    "standard": {
        "fast-pplx": "--pplx-doc-pooling maxsim_1024",
        "public-pplx": "--pplx-doc-pooling maxsim_1024",
    },
    "text-2m": {
        "fast-pplx": "--pplx-doc-pooling maxsim_1024",
        "public-pplx": "--pplx-doc-pooling maxsim_1024",
    },
    "medium-2m": {
        "fast-pplx": "--pplx-doc-pooling maxsim_1024",
        "public-pplx": "--pplx-doc-pooling maxsim_1024",
        # Keep 20B/35B inside the ~2-minute mixed budget (Cat 4 structured/tool-use wave;
        # pass --extra-args "--categories 3,4" to include Cat 3 as well).
        "fast-gpt-oss": "--categories 4",
        "fast-qwen4": "--categories 4",
        "public-gpt-oss": "--categories 4",
        "public-qwen4": "--categories 4",
    },
    "long-context": {
        "fast-pplx": "--pplx-doc-pooling maxsim_1024",
        "public-pplx": "--pplx-doc-pooling maxsim_1024",
        "fast-gemma4": "--categories 6",
        "fast-qwen3": "--categories 6",
        "fast-gpt-oss": "--categories 6",
        "fast-qwen4": "--categories 6",
        "public-gemma4": "--categories 6",
        "public-qwen3.5": "--categories 6",
        "public-gpt-oss": "--categories 6",
        "public-qwen4": "--categories 6",
    },
    "long-context-fast": {
        "fast-pplx": "--pplx-doc-pooling maxsim_1024",
        "public-pplx": "--pplx-doc-pooling maxsim_1024",
        "fast-gemma4": "--categories 6",
        "fast-qwen3": "--categories 6",
        "fast-gpt-oss": "--categories 6",
        "fast-qwen4": "--categories 6",
        "public-gemma4": "--categories 6",
        "public-qwen3.5": "--categories 6",
        "public-gpt-oss": "--categories 6",
        "public-qwen4": "--categories 6",
    },
    "ocr-hard-fast": {},
    "ocr-hard-full": {},
    "gov-ocr": {},
    "gov-ocr-fast": {},
}

_STOCK_MLX_PAIR_FILTERS: tuple[tuple[str, str | None, str], ...] = (
    ("fast-bge-small", None, "public-bge-small"),
    ("fast-embeddinggemma-2", None, "public-embeddinggemma-2"),
    ("fast-pplx", None, "public-pplx"),
    ("fast-decision-models", "laya-ane", "public-laya"),
    ("fast-decision-models", "kev-0.8b", "public-kev-0.8b"),
    ("fast-gemma4", None, "public-gemma4"),
    ("fast-qwen3", None, "public-qwen3.5"),
    ("fast-gpt-oss", None, "public-gpt-oss"),
    ("fast-qwen4", None, "public-qwen4"),
    ("fast-ocr", None, "public-ovis-mlx-vlm"),
    ("fast-gemma4-vision", None, "public-ovis-mlx-vlm"),
)

_ROOFLINE_BW_METRIC_KEYS: tuple[str, ...] = (
    "gb_s",
    "gbps",
    "effective_gb_s",
    "effective_gbps",
    "dram_gb_s",
    "dram_gbps",
    "bw_gb_s",
    "bw_gbps",
    "read_gb_s",
    "read_gbps",
    "base_gb_s",
    "base_gbps",
    "cand_gb_s",
    "cand_gbps",
)


def _is_finite_nonneg_real(val: Any) -> bool:
    if not isinstance(val, numbers.Real) or isinstance(val, (bool, np.bool_)):
        return False
    f = float(val)
    return math.isfinite(f) and f >= 0.0


def _extract_working_set_bytes(mapping: Mapping[str, Any]) -> int | None:
    for key in ("working_set_bytes", "weight_bytes"):
        if key in mapping and _is_finite_nonneg_real(mapping[key]):
            return int(float(mapping[key]))
    return None


def _normalize_env_hw(env_meta: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(env_meta, Mapping):
        return {}
    hw_ctx = dict(env_meta)
    if not hw_ctx.get("brand") and hw_ctx.get("chip"):
        hw_ctx["brand"] = hw_ctx["chip"]
    return hw_ctx


def _normalize_warning_items(raw: Any) -> list[Any]:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, (Mapping, str)):
        return [raw]
    return []


def _attach_top_level_bw_warnings(recs: list[Any], top_bw_warns: Any) -> None:
    """Route top-level child `roofline_bw_warnings` to matching package records without misattribution."""
    warns = _normalize_warning_items(top_bw_warns)
    if not warns:
        return
    dict_recs = [r for r in recs if isinstance(r, dict)]
    if not dict_recs:
        return
    for w in warns:
        target = dict_recs[0]
        if len(dict_recs) > 1 and isinstance(w, Mapping):
            w_pkg = str(w.get("package") or "").strip()
            if w_pkg:
                matched = [r for r in dict_recs if str(r.get("package") or "").strip() == w_pkg]
                if matched:
                    w_cat = w.get("category")
                    target = next(
                        (r for r in matched if w_cat is not None and r.get("category") == w_cat),
                        matched[0],
                    )
        existing = _normalize_warning_items(target.get("roofline_bw_warnings"))
        existing.append(w)
        target["roofline_bw_warnings"] = existing


def collect_roofline_bw_warnings(
    results: Any,
    *,
    extra_suites: Any = (),
    env_meta: Mapping[str, Any] | None = None,
    existing_warnings: Any = (),
) -> list[dict[str, Any]]:
    """Collect and deduplicate `roofline_bw_warnings` from receipts, ABBA outputs, and out-of-cache BW metrics."""
    hw_ctx = _normalize_env_hw(env_meta)
    collected: list[dict[str, Any]] = []
    seen_full_keys: set[tuple[Any, ...]] = set()
    seen_core_keys: set[tuple[Any, ...]] = set()

    def _add_warning(
        item: Any,
        *,
        pkg: str = "",
        default_label: str = "",
        dedupe_unscoped: bool = False,
    ) -> tuple[bool, dict[str, Any] | None]:
        entry: dict[str, Any] | None = None
        if isinstance(item, Mapping):
            if item.get("suspect") is False:
                return False, None
            if item.get("ok") is True and item.get("suspect") is not True:
                return False, None
            has_signal = (
                item.get("suspect") is True
                or (isinstance(item.get("warning"), str) and bool(item["warning"].strip()))
                or (isinstance(item.get("code"), str) and bool(item["code"].strip()))
                or _is_finite_nonneg_real(item.get("measured_gb_s"))
            )
            if not has_signal:
                return False, None
            entry = dict(item)
            if pkg and not entry.get("package"):
                entry["package"] = pkg
            if default_label and not entry.get("label"):
                entry["label"] = default_label
            if not entry.get("code"):
                entry["code"] = SUSPECT_DCE_OR_CACHE_HIT_CODE
            entry.setdefault("ok", False)
            entry.setdefault("suspect", True)
        elif isinstance(item, str) and item.strip():
            entry = {
                "ok": False,
                "suspect": True,
                "code": SUSPECT_DCE_OR_CACHE_HIT_CODE,
                "warning": item.strip(),
                "label": default_label,
            }
            if pkg:
                entry["package"] = pkg
        if entry is None:
            return False, None

        def _hashable_metric(val: Any) -> Any:
            if _is_finite_nonneg_real(val):
                return float(val)
            return None if val is None else str(val)

        core_key = (
            str(entry.get("code") or ""),
            str(entry.get("label") or ""),
            _hashable_metric(entry.get("measured_gb_s")),
            _hashable_metric(entry.get("working_set_bytes")),
            str(entry.get("warning") or ""),
        )
        entry_pkg = str(entry.get("package") or "")
        full_key = (entry_pkg, *core_key)
        if full_key in seen_full_keys:
            return True, entry
        if dedupe_unscoped and not entry_pkg and core_key in seen_core_keys:
            return True, entry
        seen_full_keys.add(full_key)
        seen_core_keys.add(core_key)
        collected.append(entry)
        return True, entry

    active_ids: set[int] = set()

    def _walk(
        node: Any,
        *,
        pkg: str,
        path: str,
        inherited_ws: int | None,
        allow_ws_inherit: bool,
    ) -> None:
        if isinstance(node, Mapping):
            nid = id(node)
            if nid in active_ids:
                return
            active_ids.add(nid)
            try:
                has_explicit = False
                explicit_bw_pairs: set[tuple[float, int]] = set()
                for w_item in _normalize_warning_items(node.get("roofline_bw_warnings")):
                    added, added_entry = _add_warning(w_item, pkg=pkg, default_label=path)
                    if added:
                        has_explicit = True
                        if added_entry is not None:
                            meas = added_entry.get("measured_gb_s")
                            w_ws = added_entry.get("working_set_bytes")
                            if _is_finite_nonneg_real(meas) and _is_finite_nonneg_real(w_ws):
                                explicit_bw_pairs.add((round(float(meas), 3), int(float(w_ws))))

                local_ws = _extract_working_set_bytes(node)
                eff_ws = local_ws if local_ws is not None else (inherited_ws if allow_ws_inherit else None)
                if eff_ws is not None:
                    for bw_key in _ROOFLINE_BW_METRIC_KEYS:
                        if bw_key not in node:
                            continue
                        raw_bw = node[bw_key]
                        if not _is_finite_nonneg_real(raw_bw):
                            continue
                        bw_val = float(raw_bw)
                        if (round(bw_val, 3), eff_ws) in explicit_bw_pairs:
                            continue
                        lbl = f"{path}.{bw_key}" if path else bw_key
                        chk = check_roofline_bw_sanity(
                            bw_val,
                            eff_ws,
                            label=lbl,
                            hw=hw_ctx,
                            warn=False,
                        )
                        if chk["suspect"]:
                            _add_warning(chk, pkg=pkg, default_label=lbl)

                for k, v in node.items():
                    ks = str(k)
                    if ks == "roofline_bw_warnings" or ks in ("A_runs", "B_runs", "a_runs", "b_runs"):
                        continue
                    if has_explicit and ks in ("A_median", "B_median"):
                        continue
                    if isinstance(v, (Mapping, list, tuple)):
                        child_path = f"{path}.{ks}" if path else ks
                        child_inherit = ks in ("diagnostics", "A_median", "B_median")
                        _walk(
                            v,
                            pkg=pkg,
                            path=child_path,
                            inherited_ws=eff_ws if child_inherit else None,
                            allow_ws_inherit=child_inherit,
                        )
            finally:
                active_ids.discard(nid)
        elif isinstance(node, (list, tuple)):
            nid = id(node)
            if nid in active_ids:
                return
            active_ids.add(nid)
            try:
                for idx, elem in enumerate(node):
                    if isinstance(elem, (Mapping, list, tuple)):
                        child_path = f"{path}[{idx}]" if path else f"[{idx}]"
                        _walk(
                            elem,
                            pkg=pkg,
                            path=child_path,
                            inherited_ws=None,
                            allow_ws_inherit=False,
                        )
            finally:
                active_ids.discard(nid)

    if isinstance(results, (list, tuple)):
        for rec in results:
            if isinstance(rec, Mapping):
                pkg = str(rec.get("package") or "").strip()
                _walk(rec, pkg=pkg, path="", inherited_ws=None, allow_ws_inherit=False)
    if isinstance(extra_suites, (list, tuple)):
        for ex in extra_suites:
            if isinstance(ex, Mapping):
                ex_name = str(ex.get("name") or ex.get("package") or "").strip()
                _walk(ex, pkg=ex_name, path="", inherited_ws=None, allow_ws_inherit=False)
    for w_item in _normalize_warning_items(existing_warnings):
        _add_warning(w_item, dedupe_unscoped=True)
    return collected


@contextmanager
def _null_ctx() -> Iterator[None]:
    yield None


@contextmanager
def _outer_gpu_lock(
    lock_path: str | Path | None = None,
    *,
    min_free_mem_gib: float | None = None,
) -> Iterator[SwapWindowInfo | None]:
    eff_lock = str(lock_path) if lock_path is not None else _LOCK_PATH
    resolved_eff = os.path.realpath(eff_lock)
    with locked_swap_window(eff_lock, label="benchmark_hardest", min_free_mem_gib=min_free_mem_gib) as info:
        prev_m4 = os.environ.get("M4_GPU_LOCK_HELD")
        prev_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV)
        os.environ[GPU_LOCK_HELD_PATH_ENV] = resolved_eff
        os.environ["M4_GPU_LOCK_HELD"] = "1"
        try:
            yield info
        finally:
            if prev_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_path
            if prev_m4 is None:
                os.environ.pop("M4_GPU_LOCK_HELD", None)
            else:
                os.environ["M4_GPU_LOCK_HELD"] = prev_m4


def run_cpu_vpack_kernel_leg(*, compact: bool = False) -> dict[str, Any]:
    """Pure-CPU, zero-MLX micro-gauntlet for ``fast_shared.cpu_kernels`` + ``IVFPQ4DIndex``.

    Tests:
      1. ``IVFPQ4DIndex`` build + unfiltered Top-10 recall vs exact FP32 dot product.
      2. ``IVFPQ4DIndex`` in-scan 10% selective bitset-filtered Top-10 recall vs exact FP32.
      3. ``search_int8_topk`` active-ISA (NEON/AVX-512/AVX2/portable) Top-10 recall & latency.
    """
    from fast_shared.cpu_kernels import detect_cpu_isa, resolve_cpu_backend, search_int8_topk
    from fast_shared.vpack_ivf import IVFPQ4DIndex

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261208)
    backend = resolve_cpu_backend("auto")
    isa = detect_cpu_isa()

    # 1. Clustered 256d corpus for IVF-PQ4D FastScan + bitset filter
    n_docs = 4096 if compact else 8192
    dim_ivf = 256
    n_clusters = 32 if compact else 64
    n_q = 16 if compact else 32
    k = 10

    centers = rng.standard_normal((n_clusters, dim_ivf), dtype=np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8
    assign = rng.integers(0, n_clusters, size=n_docs)
    # Scale isotropic spread by 1/sqrt(dim) so residual norm (~0.5) stays realistic vs unit centroid.
    vecs = centers[assign] + (0.50 / np.sqrt(dim_ivf)) * rng.standard_normal((n_docs, dim_ivf), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8

    q_assign = rng.integers(0, n_clusters, size=n_q)
    queries = centers[q_assign] + (0.45 / np.sqrt(dim_ivf)) * rng.standard_normal((n_q, dim_ivf), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8

    t_build0 = time.perf_counter()
    idx = IVFPQ4DIndex.build(
        vecs,
        nlist=n_clusters,
        kmeans_iters=8,
        pq_iters=8,
        include_rerank_fp16=True,
        cpu_backend="auto",
    )
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    # Exact FP32 reference
    exact_sims = queries @ vecs.T
    exact_top = np.argsort(-exact_sims, axis=1)[:, :k]

    # Warmup + timed unfiltered search (IVFPQ4DIndex.search returns `(scores, doc_ids)`)
    _ = idx.search(queries[:2], top_k=k, nprobe=16, rerank_k=128)
    t_s0 = time.perf_counter()
    _, got_ids = idx.search(queries, top_k=k, nprobe=16, rerank_k=128)
    ivf_ms = (time.perf_counter() - t_s0) * 1000.0
    ivf_recalls = [
        len(set(int(x) for x in got_ids[i].tolist()) & set(int(x) for x in exact_top[i].tolist())) / float(k)
        for i in range(n_q)
    ]

    # 10% selective bitset-filtered search
    allow_mask = (np.arange(n_docs) % 10) == 0
    allowed_indices = np.flatnonzero(allow_mask)
    exact_filt_sims = queries @ vecs[allowed_indices].T
    exact_filt_top = allowed_indices[np.argsort(-exact_filt_sims, axis=1)[:, :k]]

    t_f0 = time.perf_counter()
    _, filt_ids = idx.search(queries, top_k=k, nprobe=16, allow_mask=allow_mask)
    ivf_filt_ms = (time.perf_counter() - t_f0) * 1000.0
    filt_recalls: list[float] = []
    filt_mask_violations = 0
    for i in range(n_q):
        row = [int(x) for x in filt_ids[i].tolist() if int(x) >= 0]
        filt_mask_violations += sum(1 for x in row if not allow_mask[x])
        filt_recalls.append(len(set(row) & set(exact_filt_top[i].tolist())) / float(k))
    idx.close()

    # 2. INT8 Top-K FastScan (768d) exactness + throughput
    n_i8 = 8192 if compact else 16384
    dim_i8 = 768
    q_i8_n = 8 if compact else 16
    d_f32 = rng.standard_normal((n_i8, dim_i8), dtype=np.float32)
    d_f32 /= np.linalg.norm(d_f32, axis=1, keepdims=True) + 1e-8
    q_f32 = rng.standard_normal((q_i8_n, dim_i8), dtype=np.float32)
    q_f32 /= np.linalg.norm(q_f32, axis=1, keepdims=True) + 1e-8

    d_sc = np.maximum(np.max(np.abs(d_f32), axis=1) / 127.0, 1e-8).astype(np.float16)
    q_sc = np.maximum(np.max(np.abs(q_f32), axis=1) / 127.0, 1e-8).astype(np.float16)
    d_i8 = np.clip(np.rint(d_f32 / d_sc[:, None].astype(np.float32)), -127, 127).astype(np.int8)
    q_i8 = np.clip(np.rint(q_f32 / q_sc[:, None].astype(np.float32)), -127, 127).astype(np.int8)

    exact_i8_top = np.argsort(-(q_f32 @ d_f32.T), axis=1)[:, :k]
    _ = search_int8_topk(q_i8[:1], q_sc[:1], d_i8, d_sc, k=k, cpu_backend="auto")
    t_i0 = time.perf_counter()
    got_i8_ids, _ = search_int8_topk(q_i8, q_sc, d_i8, d_sc, k=k, cpu_backend="auto")
    i8_ms = (time.perf_counter() - t_i0) * 1000.0
    i8_recalls = [
        len(set(got_i8_ids[i].tolist()) & set(exact_i8_top[i].tolist())) / float(k) for i in range(q_i8_n)
    ]

    wall_sec = max(time.perf_counter() - t0, 1e-6)
    per_item = [round(float(x), 6) for x in (*ivf_recalls, *filt_recalls, *i8_recalls)]
    mean_ivf = float(np.mean(ivf_recalls))
    mean_filt = float(np.mean(filt_recalls))
    mean_i8 = float(np.mean(i8_recalls))
    overall = float(np.mean(per_item))
    passed = (
        filt_mask_violations == 0
        and mean_ivf >= 0.90
        and mean_filt >= 0.85
        and mean_i8 >= 0.95
    )
    reasons: list[str] = []
    if filt_mask_violations > 0:
        reasons.append(f"bitset_filter_violations={filt_mask_violations}")
    if mean_ivf < 0.90:
        reasons.append(f"ivf_pq4d_recall10={mean_ivf:.4f}<0.90")
    if mean_filt < 0.85:
        reasons.append(f"ivf_pq4d_filtered_recall10={mean_filt:.4f}<0.85")
    if mean_i8 < 0.95:
        reasons.append(f"int8_topk_recall10={mean_i8:.4f}<0.95")

    return {
        "package": "fast-shared-cpu",
        "category": 0,
        "config_label": f"cpu_{backend}",
        "benchmark": "IVF-PQ4D-FastScan+Bitset+INT8-TopK",
        "status": "ok" if passed else "failed",
        "n_items": len(per_item),
        "valid_rate": 1.0 if filt_mask_violations == 0 else 0.0,
        "objective_score_e2e": round(overall, 6),
        "wall_sec": round(wall_sec, 4),
        "effective_outcome_per_sec": round((overall * len(per_item)) / wall_sec, 4),
        "per_item_effective_scores": per_item,
        "gate_verdict": "PASS" if passed else "FAIL",
        "gate_reasons": reasons,
        "memory_4bucket_gb": {},
        "diagnostics": {
            "cpu_backend": backend,
            "cpu_isa": isa,
            "ivf_build_ms": round(build_ms, 2),
            "ivf_search_ms_per_q": round(ivf_ms / n_q, 3),
            "ivf_filtered_ms_per_q": round(ivf_filt_ms / n_q, 3),
            "int8_topk_ms_per_q": round(i8_ms / q_i8_n, 3),
            "bitset_mask_violations": filt_mask_violations,
        },
        "sub_benchmarks": {
            "ivf_pq4d_unfiltered": {"n_docs": n_docs, "n_queries": n_q, "recall@10": round(mean_ivf, 4), "ms_per_q": round(ivf_ms / n_q, 3)},
            "ivf_pq4d_bitset_10pct": {"n_docs": n_docs, "n_queries": n_q, "recall@10": round(mean_filt, 4), "ms_per_q": round(ivf_filt_ms / n_q, 3), "violations": filt_mask_violations},
            "int8_topk_768d": {"n_docs": n_i8, "n_queries": q_i8_n, "recall@10": round(mean_i8, 4), "ms_per_q": round(i8_ms / q_i8_n, 3)},
        },
    }


def _resolve_plan(
    args: argparse.Namespace,
    manifest: Mapping[str, Any],
    host_mem_gb: float,
) -> dict[str, Any]:
    """Build deterministic execution plan for the selected profile and flags."""
    if getattr(args, "text_2m", False):
        raw_profile = "text-2m"
    elif getattr(args, "medium_2m", False):
        raw_profile = "medium-2m"
    elif getattr(args, "long_context", False):
        raw_profile = "long-context"
    elif getattr(args, "long_context_fast", False):
        raw_profile = "long-context-fast"
    elif getattr(args, "ocr_hard_fast", False):
        raw_profile = "ocr-hard-fast"
    elif getattr(args, "ocr_hard_full", False):
        raw_profile = "ocr-hard-full"
    elif getattr(args, "gov_ocr", False):
        raw_profile = "gov-ocr"
    elif getattr(args, "gov_ocr_fast", False):
        raw_profile = "gov-ocr-fast"
    elif getattr(args, "qwen4_hard", False):
        raw_profile = "qwen4-hard"
    elif getattr(args, "qwen4_fast", False):
        raw_profile = "qwen4-fast"
    else:
        raw_profile = str(args.profile)

    if raw_profile in ("text-2m", "medium-2m", "long-context", "long-context-fast", "ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast"):
        manifest_profile = raw_profile
    elif raw_profile == "qwen4-fast":
        manifest_profile = "medium-2m"
    else:
        manifest_profile = "standard"
    prof_obj = manifest["profiles"][manifest_profile]

    stock_mlx_only = bool(getattr(args, "stock_mlx_only", False))
    stock_mlx_baseline = bool(getattr(args, "stock_mlx_baseline", False)) or stock_mlx_only
    ext_eval_path = getattr(args, "external_structured_eval", None)
    ext_only = bool(getattr(args, "external_only", False)) and bool(ext_eval_path)

    is_ocr_only = raw_profile in ("ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast")
    is_qwen4_only = raw_profile in ("qwen4-hard", "qwen4-fast")
    is_lc_only = raw_profile in ("long-context", "long-context-fast")
    include_cpu_vpack = (
        (not bool(args.skip_cpu_vpack))
        and (not is_ocr_only)
        and (not is_qwen4_only)
        and (not is_lc_only)
        and (not stock_mlx_only)
        and (not ext_only)
    )
    include_vision = bool(args.include_vision or raw_profile == "full") and (not ext_only)
    include_caps = bool(args.include_capabilities or raw_profile == "full") and (not stock_mlx_only) and (not ext_only)
    include_qwen4_gate = bool(args.include_qwen4_gate or raw_profile in ("full", "qwen4-hard")) and (not stock_mlx_only) and (not ext_only)
    include_qwen4_rung2 = bool(
        getattr(args, "include_qwen4_rung2", False) or raw_profile in ("standard", "full", "qwen4-hard", "qwen4-fast")
    ) and (not stock_mlx_only) and (not ext_only)
    include_long_context = (
        bool(getattr(args, "include_long_context", False))
        or raw_profile in ("standard", "text-2m", "long-context", "long-context-fast", "qwen4-hard", "qwen4-fast", "full")
    ) and (not bool(getattr(args, "skip_long_context", False))) and (not ext_only)
    include_kie = bool(getattr(args, "include_kie", False) or raw_profile in ("gov-ocr", "gov-ocr-fast", "full")) and (not ext_only)
    include_tier2 = (
        bool(getattr(args, "include_tier2", False))
        or raw_profile in ("standard", "full")
    ) and (not bool(getattr(args, "skip_tier2", False))) and (not ext_only)
    include_genrm = (
        bool(getattr(args, "include_genrm", False))
        or raw_profile in ("standard", "full")
    ) and (not bool(getattr(args, "skip_genrm", False))) and (not stock_mlx_only) and (not ext_only)
    include_skywork = bool(getattr(args, "include_skywork", False)) and (not stock_mlx_only) and (not ext_only)

    if getattr(args, "only_cpu", False):
        pkgs: list[str] = []
        include_cpu_vpack = True
        include_vision = False
        include_caps = False
        include_qwen4_gate = False
        include_qwen4_rung2 = False
        include_long_context = False
        include_kie = False
        include_tier2 = False
        include_genrm = False
        include_skywork = False
        stock_mlx_baseline = False
        stock_mlx_only = False
    elif args.packages:
        raw_toks = [t.strip() for t in str(args.packages).split(",") if t.strip()]
        pkgs = []
        include_cpu_vpack = False
        for tok in raw_toks:
            if tok in ("cpu-vpack", "fast-shared-cpu"):
                include_cpu_vpack = (not stock_mlx_only) and (not ext_only)
            elif tok == "all":
                for p in prof_obj["packages"]:
                    if p not in pkgs:
                        pkgs.append(p)
                include_cpu_vpack = (not bool(args.skip_cpu_vpack)) and (not stock_mlx_only) and (not ext_only)
            elif tok == "vision":
                for vp in _VISION_PACKAGES:
                    if vp not in pkgs:
                        pkgs.append(vp)
            else:
                if tok not in pkgs:
                    pkgs.append(tok)
        if "fast-qwen4" not in pkgs and not getattr(args, "include_qwen4_rung2", False):
            include_qwen4_rung2 = False
        if "fast-decision-models" not in pkgs and not getattr(args, "include_genrm", False):
            include_genrm = False
    elif ext_only:
        pkgs = [p for p in ("fast-gemma4", "fast-qwen3", "fast-gpt-oss", "fast-qwen4") if p in prof_obj["packages"] or True]
    elif is_qwen4_only:
        pkgs = ["fast-qwen4"]
    else:
        pkgs = list(prof_obj["packages"])
        if include_vision:
            for vp in _VISION_PACKAGES:
                if vp not in pkgs:
                    pkgs.append(vp)
        if "fast-decision-models" not in pkgs and not getattr(args, "include_genrm", False):
            include_genrm = False

    if args.skip_heavy or (0 < host_mem_gb < 23.0 and not args.packages and not is_qwen4_only):
        pkgs = [p for p in pkgs if p not in HEAVY_PACKAGES]
        if args.skip_heavy or (0 < host_mem_gb < 23.0 and not is_qwen4_only):
            include_qwen4_gate = False
            include_qwen4_rung2 = False

    # Expand stock MLX-optimized non-harness HF baselines cleanly (no CoreAI/CoreML/CPU tools)
    stock_mlx_pkgs: list[str] = []
    if stock_mlx_baseline:
        for p in pkgs:
            if p.startswith("public-"):
                if p not in stock_mlx_pkgs:
                    stock_mlx_pkgs.append(p)
            else:
                for sp in STOCK_MLX_FOR_FAST_PACKAGE.get(p, ()):
                    if sp not in stock_mlx_pkgs:
                        stock_mlx_pkgs.append(sp)
        if args.skip_heavy or (0 < host_mem_gb < 23.0 and not args.packages and not is_qwen4_only):
            stock_mlx_pkgs = [p for p in stock_mlx_pkgs if p not in HEAVY_PACKAGES]

    if stock_mlx_only:
        fast_pkgs_final: list[str] = []
        outcome_pkgs_final = list(stock_mlx_pkgs)
    elif stock_mlx_baseline:
        fast_pkgs_final = list(pkgs)
        # Interleave each fast-* package immediately with its paired stock MLX HF baseline(s)
        outcome_pkgs_final = []
        for p in pkgs:
            if p not in outcome_pkgs_final:
                outcome_pkgs_final.append(p)
            for sp in STOCK_MLX_FOR_FAST_PACKAGE.get(p, ()):
                if sp in stock_mlx_pkgs and sp not in outcome_pkgs_final:
                    outcome_pkgs_final.append(sp)
    else:
        fast_pkgs_final = list(pkgs)
        outcome_pkgs_final = list(pkgs)

    qwen4_rung2_suites: list[str] = []
    if include_qwen4_rung2:
        raw_q4s = str(getattr(args, "qwen4_rung2_suites", "") or "").strip()
        if raw_q4s:
            qwen4_rung2_suites = [s.strip() for s in raw_q4s.split(",") if s.strip()]
        elif raw_profile == "qwen4-fast":
            qwen4_rung2_suites = ["mtp"]
        else:
            qwen4_rung2_suites = list(_QWEN4_RUNG2_SUITES)

    cap_suites: list[str] = []
    if include_caps:
        raw_cs = str(args.capability_suites or "").strip()
        if raw_cs.lower() == "all":
            cap_suites = ["all"]
        elif raw_cs:
            cap_suites = [s.strip() for s in raw_cs.split(",") if s.strip()]
        else:
            cap_suites = list(_DEFAULT_CAPABILITY_SUITES)

    ocr_slice_override = "ocr-hard-full" if (raw_profile in ("full", "ocr-hard-full")) else (
        "ocr-hard-fast" if raw_profile == "ocr-hard-fast" else None
    )
    slice_flag = (
        manifest_profile
        if manifest_profile in ("text-2m", "medium-2m", "long-context", "long-context-fast", "ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast")
        else "hardest"
    )

    ds_counts = {
        ds: (
            len(spec["item_ids"])
            if "item_ids" in spec
            else len(spec.get("query_ids", ()))
        )
        for ds, spec in prof_obj["datasets"].items()
    }

    return {
        "profile": raw_profile,
        "manifest_profile": manifest_profile,
        "manifest_sha256": prof_obj["manifest_sha256"],
        "slice_flag": slice_flag,
        "ocr_slice_override": ocr_slice_override,
        "include_cpu_vpack": include_cpu_vpack,
        "fast_packages": fast_pkgs_final,
        "stock_mlx_packages": stock_mlx_pkgs,
        "outcome_packages": outcome_pkgs_final,
        "stock_mlx_baseline": stock_mlx_baseline,
        "stock_mlx_only": stock_mlx_only,
        "include_public_baselines": bool(args.include_public_baselines) and (not stock_mlx_only),
        "include_long_context": include_long_context,
        "include_kie": include_kie,
        "include_tier2": include_tier2,
        "include_genrm": include_genrm,
        "include_skywork": include_skywork,
        "external_structured_eval": str(ext_eval_path) if ext_eval_path else None,
        "external_only": ext_only,
        "qwen4_rung2_suites": qwen4_rung2_suites,
        "capability_suites": cap_suites,
        "include_qwen4_gate": include_qwen4_gate,
        "dataset_item_counts": ds_counts,
        "needs_gpu": bool(outcome_pkgs_final or include_genrm or include_skywork or qwen4_rung2_suites or cap_suites or include_qwen4_gate),
    }


def _merge_extra_flags(default_flags: str, user_flags: str) -> str:
    parts = [p for p in (default_flags.strip(), user_flags.strip()) if p]
    return " ".join(parts)


def _record_key(rec: Mapping[str, Any]) -> tuple[str, int, str]:
    return (
        str(rec.get("package", "")),
        int(rec.get("category", -1)),
        str(rec.get("benchmark", "")),
    )


def compare_gauntlet_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    gate_profile: str = "lossless",
    lossless_tolerance: float = DEFAULT_LOSSLESS_TOLERANCE,
    min_eot_ratio: float = 1.0,
    host_mem_gb: float | None = None,
) -> list[dict[str, Any]]:
    """Compare two saved gauntlet JSON reports across matching (package, category, benchmark)."""
    base_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    for rec in baseline.get("results", ()):
        if isinstance(rec, dict) and rec.get("status") == "ok":
            base_map[_record_key(rec)] = rec

    rows: list[dict[str, Any]] = []
    for rec in candidate.get("results", ()):
        if not isinstance(rec, dict):
            continue
        key = _record_key(rec)
        base_rec = base_map.get(key)
        if base_rec is None:
            continue
        b_score = float(base_rec.get("objective_score_e2e") or 0.0)
        c_score = float(rec.get("objective_score_e2e") or 0.0)
        b_wall = float(base_rec.get("wall_sec") or 0.0)
        c_wall = float(rec.get("wall_sec") or 0.0)
        b_eot = float(base_rec.get("effective_outcome_per_sec") or 0.0)
        c_eot = float(rec.get("effective_outcome_per_sec") or 0.0)
        speedup = (b_wall / c_wall) if (b_wall > 0 and c_wall > 0) else None
        eot_ratio = (c_eot / b_eot) if (b_eot > 0 and c_eot > 0) else None

        verdict = "INFO"
        reasons: list[str] = []
        se_paired: float | None = None
        if rec.get("status") == "ok" and base_rec.get("per_item_effective_scores") and rec.get("per_item_effective_scores"):
            if len(base_rec["per_item_effective_scores"]) == len(rec["per_item_effective_scores"]):
                ev = evaluate_promotion_gates(
                    base_rec,
                    rec,
                    profile=gate_profile,
                    lossless_tolerance=lossless_tolerance,
                    min_eot_ratio=min_eot_ratio,
                    host_mem_gb=host_mem_gb,
                )
                verdict = ev.verdict
                reasons = list(ev.reasons)
                se_paired = ev.to_dict().get("se_paired")
        rows.append(
            {
                "package": rec.get("package"),
                "category": rec.get("category"),
                "benchmark": rec.get("benchmark"),
                "baseline_score": round(b_score, 4),
                "candidate_score": round(c_score, 4),
                "delta_score": round(c_score - b_score, 4),
                "se_paired": round(float(se_paired), 4) if se_paired is not None else None,
                "baseline_wall_s": round(b_wall, 2),
                "candidate_wall_s": round(c_wall, 2),
                "wall_speedup_x": round(speedup, 3) if speedup is not None else None,
                "eot_ratio_x": round(eot_ratio, 3) if eot_ratio is not None else None,
                "verdict": verdict,
                "reasons": reasons,
            }
        )
    return rows


def _peak_mem_gb(rec: Mapping[str, Any]) -> float | None:
    mem4 = rec.get("memory_4bucket_gb") or {}
    val = (
        mem4.get("peak_combined_with_model_mapped_gb")
        or mem4.get("combined_with_model_mapped_gb")
        or mem4.get("mlx_peak_gb")
    )
    return float(val) if isinstance(val, (int, float)) else None


def _record_doc_pooling(rec: Mapping[str, Any]) -> str | None:
    """Return effective LongEmbed doc-pooling mode recorded on ``rec``, or ``None`` if absent."""
    diag = rec.get("diagnostics") or {}
    if isinstance(diag, Mapping):
        dp = diag.get("pplx_doc_pooling") or diag.get("doc_pooling")
        if dp is not None and str(dp).strip():
            return str(dp).strip()
    subs = rec.get("sub_benchmarks") or {}
    if isinstance(subs, Mapping):
        found: set[str] = set()
        for k, v in subs.items():
            if str(k).startswith("longembed_") and isinstance(v, Mapping) and v.get("doc_pooling"):
                found.add(str(v["doc_pooling"]).strip())
        if len(found) == 1:
            return next(iter(found))
        if len(found) > 1:
            return ",".join(sorted(found))
    return None


def compute_stock_mlx_comparisons(
    results: Sequence[Mapping[str, Any]],
    *,
    lossless_tolerance: float = DEFAULT_LOSSLESS_TOLERANCE,
    host_mem_gb: float | None = None,
) -> list[dict[str, Any]]:
    """Pair completed ``fast-*`` records against their stock MLX HF non-harness baselines."""
    ok_rows = [r for r in results if isinstance(r, Mapping) and r.get("status") == "ok"]
    out: list[dict[str, Any]] = []
    for fast_pkg, backend_filter, stock_pkg in _STOCK_MLX_PAIR_FILTERS:
        fast_cands = [
            r
            for r in ok_rows
            if r.get("package") == fast_pkg
            and (backend_filter is None or (r.get("diagnostics") or {}).get("backend") == backend_filter)
        ]
        stock_cands = [r for r in ok_rows if r.get("package") == stock_pkg]
        for fr in fast_cands:
            f_pool = _record_doc_pooling(fr)
            for sr in stock_cands:
                if any(fr.get(k) != sr.get(k) for k in ("category", "benchmark", "n_items")):
                    continue
                s_pool = _record_doc_pooling(sr)
                if f_pool != s_pool:
                    continue
                f_sc = float(fr.get("objective_score_e2e") or 0.0)
                s_sc = float(sr.get("objective_score_e2e") or 0.0)
                f_eot = float(fr.get("effective_outcome_per_sec") or 0.0)
                s_eot = float(sr.get("effective_outcome_per_sec") or 0.0)
                f_wall = float(fr.get("wall_sec") or 0.0)
                s_wall = float(sr.get("wall_sec") or 0.0)
                f_pk = _peak_mem_gb(fr)
                s_pk = _peak_mem_gb(sr)
                ev = evaluate_promotion_gates(
                    sr,
                    fr,
                    lossless_tolerance=lossless_tolerance,
                    host_mem_gb=host_mem_gb,
                )
                ev_d = ev.to_dict()
                row: dict[str, Any] = {
                    "fast_package": fast_pkg,
                    "fast_config": fr.get("config_label"),
                    "stock_package": stock_pkg,
                    "stock_config": sr.get("config_label"),
                    "category": fr.get("category"),
                    "benchmark": fr.get("benchmark"),
                    "n_items": fr.get("n_items"),
                    "fast_score": round(f_sc, 4),
                    "stock_score": round(s_sc, 4),
                    "delta_score": round(f_sc - s_sc, 4),
                    "se_paired": ev_d.get("se_paired"),
                    "fast_eot": round(f_eot, 3),
                    "stock_eot": round(s_eot, 3),
                    "eot_speedup_x": round(f_eot / max(s_eot, 1e-6), 3) if s_eot > 0 else None,
                    "fast_wall_s": round(f_wall, 2),
                    "stock_wall_s": round(s_wall, 2),
                    "wall_speedup_x": round(s_wall / max(f_wall, 1e-6), 3) if (f_wall > 0 and s_wall > 0) else None,
                    "fast_peak_gb": round(f_pk, 2) if f_pk is not None else None,
                    "stock_peak_gb": round(s_pk, 2) if s_pk is not None else None,
                    "quality_status": ev_d.get("quality_status"),
                    "verdict": ev.verdict,
                    "reasons": list(ev.reasons),
                }
                if f_pool is not None:
                    row["doc_pooling"] = f_pool
                out.append(row)
    return out


def render_scorecard_markdown(payload: Mapping[str, Any]) -> str:
    """Render a compact, scannable Markdown scorecard for stdout or ``--markdown-out``."""
    lines: list[str] = []
    prof = payload.get("profile", "standard")
    sha = str(payload.get("gauntlet_manifest_sha256") or "")[:12]
    tot_wall = float(payload.get("total_wall_sec") or 0.0)
    lines.append(f"# Fast-Silicon Hardest Gauntlet (`{prof}` · manifest `{sha}` · {tot_wall:.1f}s total)")
    lines.append("")
    lines.append("| Package | Cat | Benchmark | N | Score | Items/min | EOT/s | Wall | Peak GB | Verdict |")
    lines.append("| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in payload.get("results", ()):
        pkg = r.get("package", "?")
        cat = r.get("category", "-")
        bench = str(r.get("benchmark", "?"))
        if len(bench) > 42:
            bench = bench[:39] + "..."
        n_it = r.get("n_items", "-")
        sc = r.get("objective_score_e2e")
        sc_s = f"{float(sc):.4f}" if isinstance(sc, (int, float)) else "-"
        eot = r.get("effective_outcome_per_sec")
        eot_s = f"{float(eot):.2f}" if isinstance(eot, (int, float)) else "-"
        wl = r.get("wall_sec")
        wl_s = f"{float(wl):.1f}s" if isinstance(wl, (int, float)) else "-"
        if isinstance(n_it, int) and isinstance(wl, (int, float)) and float(wl) > 0:
            ipm_s = f"{(n_it * 60.0 / float(wl)):.1f}"
        else:
            ipm_s = "-"
        mem4 = r.get("memory_4bucket_gb") or {}
        pk = mem4.get("peak_combined_with_model_mapped_gb") or mem4.get("combined_with_model_mapped_gb") or mem4.get("mlx_peak_gb")
        pk_s = f"{float(pk):.2f}" if isinstance(pk, (int, float)) else "-"
        vd = r.get("gate_verdict") or str(r.get("status", "?")).upper()
        lines.append(f"| `{pkg}` | {cat} | {bench} | {n_it} | {sc_s} | {ipm_s} | {eot_s} | {wl_s} | {pk_s} | `{vd}` |")

    extras = payload.get("extra_suites") or []
    if extras:
        lines.append("")
        lines.append("## Extra Suites")
        lines.append("| Suite | Status | Wall | Summary |")
        lines.append("| :--- | :---: | ---: | :--- |")
        for ex in extras:
            lines.append(
                f"| `{ex.get('name')}` | `{ex.get('status')}` | {float(ex.get('wall_sec', 0.0)):.1f}s | {ex.get('summary', '')} |"
            )

    stock_comps = payload.get("stock_mlx_comparisons") or []
    if stock_comps:
        lines.append("")
        lines.append("## Fast-Silicon vs Stock MLX (HF) Baseline")
        lines.append(
            "| Fast Package | Stock MLX Baseline | Cat | Score (Stock -> Fast) | Delta | Wall Speedup | EOT Speedup | Peak GB (Stock -> Fast) | Quality Gate |"
        )
        lines.append("| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |")
        for sc in stock_comps:
            sp = f"{sc['wall_speedup_x']:.2f}x" if sc.get("wall_speedup_x") is not None else "-"
            er = f"{sc['eot_speedup_x']:.2f}x" if sc.get("eot_speedup_x") is not None else "-"
            s_pk = f"{sc['stock_peak_gb']:.2f}" if sc.get("stock_peak_gb") is not None else "-"
            f_pk = f"{sc['fast_peak_gb']:.2f}" if sc.get("fast_peak_gb") is not None else "-"
            qst = sc.get("quality_status") or sc.get("verdict") or "-"
            lines.append(
                f"| `{sc['fast_package']}` | `{sc['stock_package']}` | {sc['category']} | "
                f"{sc['stock_score']:.4f} -> {sc['fast_score']:.4f} | {sc['delta_score']:+.4f} | "
                f"{sp} | {er} | {s_pk} -> {f_pk} | `{qst}` |"
            )

    comps = payload.get("comparisons") or []
    if comps:
        lines.append("")
        lines.append("## Diff vs Baseline")
        lines.append("| Package | Cat | Score (Base -> Cand) | Delta | Wall Speedup | EOT Ratio | Verdict |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | :---: |")
        for c in comps:
            sp = f"{c['wall_speedup_x']:.2f}x" if c.get("wall_speedup_x") is not None else "-"
            er = f"{c['eot_ratio_x']:.2f}x" if c.get("eot_ratio_x") is not None else "-"
            lines.append(
                f"| `{c['package']}` | {c['category']} | {c['baseline_score']:.4f} -> {c['candidate_score']:.4f} | "
                f"{c['delta_score']:+.4f} | {sp} | {er} | `{c['verdict']}` |"
            )

    bw_warnings = collect_roofline_bw_warnings(
        payload.get("results"),
        extra_suites=payload.get("extra_suites"),
        env_meta=payload.get("environment"),
        existing_warnings=payload.get("roofline_bw_warnings"),
    )
    if bw_warnings:
        lines.append("")
        lines.append("## Roofline BW Sanity Warnings")
        lines.append(
            f"> **Warning (`{SUSPECT_DCE_OR_CACHE_HIT_CODE}`):** {len(bw_warnings)} out-of-cache bandwidth "
            f"reading(s) exceeded the host DRAM roofline ceiling; inspect for MLX lazy-eval DCE or warm-cache confounds."
        )
        for item in bw_warnings:
            pkg = str(item.get("package") or "").strip()
            lbl = str(item.get("label") or "").strip()
            msg = str(item.get("warning") or "").strip()
            if not msg:
                code = str(item.get("code") or SUSPECT_DCE_OR_CACHE_HIT_CODE)
                meas = item.get("measured_gb_s")
                peak = item.get("host_peak_dram_gb_s")
                if meas is not None and peak is not None:
                    msg = f"{code}: measured effective BW {meas} GB/s exceeds host peak DRAM {peak} GB/s"
                else:
                    msg = f"{code}: out-of-cache bandwidth exceeded host DRAM roofline"
            if pkg and lbl and not lbl.startswith(f"{pkg}."):
                prefix = f"`{pkg}` (`{lbl}`): "
            elif lbl:
                prefix = f"`{lbl}`: "
            elif pkg:
                prefix = f"`{pkg}`: "
            else:
                prefix = ""
            lines.append(f"- {prefix}{msg}")

    return "\n".join(lines) + "\n"


def _run_outcome_package_subprocess(
    *,
    pkg_name: str,
    slice_flag: str,
    manifest_path: Path,
    extra_flags: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Invoke ``benchmark_outcomes.py run`` for one package (inheriting the held outer GPU lock)."""
    with tempfile.NamedTemporaryFile(suffix=".json", prefix=f"hardest_{pkg_name}_", delete=False) as tf:
        tmp_json = Path(tf.name)
    try:
        cmd = [
            str(args.python),
            str(_OUTCOMES_SCRIPT),
            "run",
            "--tier",
            "tier1",
            "--packages",
            pkg_name,
            "--slice",
            slice_flag,
            "--gauntlet-manifest",
            str(manifest_path),
            "--local-files-only",
            "--allow-contended",
            "--advisory-gates",
            "--cooldown-sec",
            "0",
            "--timeout-sec",
            str(int(args.timeout_sec)),
            "--json-out",
            str(tmp_json),
        ]
        if extra_flags:
            cmd.extend(["--extra-args", extra_flags])
        if args.cache_dir:
            cmd.extend(["--cache-dir", str(args.cache_dir)])
        if args.lockfile:
            cmd.extend(["--lockfile", str(args.lockfile)])
        if args.no_wired_limit:
            cmd.append("--no-wired-limit")
        if args.include_public_baselines and not pkg_name.startswith(("public-", "coreai-", "coreml-")):
            cmd.append("--include-public-baselines")
        if args.public_python:
            cmd.extend(["--public-python", str(args.public_python)])
        if args.coreai_python:
            cmd.extend(["--coreai-python", str(args.coreai_python)])
        if args.pplx_mlx_path:
            cmd.extend(["--pplx-mlx-path", str(args.pplx_mlx_path)])
        if args.abba_compare:
            cmd.append("--abba-compare")
            cmd.extend(list(args.abba_compare))
            cmd.extend(["--abba-rounds", str(int(args.abba_rounds))])
        if getattr(args, "lock_path", None):
            cmd.extend(["--lock-path", str(args.lock_path)])

        env = dict(os.environ)
        eff_lock = str(args.lock_path) if getattr(args, "lock_path", None) else _LOCK_PATH
        env[GPU_LOCK_HELD_PATH_ENV] = os.path.realpath(eff_lock)
        env["M4_GPU_LOCK_HELD"] = "1"
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(60, int(args.timeout_sec) + 30),
        )
        wall = time.perf_counter() - t0
        if tmp_json.exists() and tmp_json.stat().st_size > 0:
            data = json.loads(tmp_json.read_text(encoding="utf-8"))
            raw_recs = data.get("results") if isinstance(data, Mapping) else None
            recs = list(raw_recs) if isinstance(raw_recs, list) else []
            if recs and isinstance(data, Mapping):
                _attach_top_level_bw_warnings(recs, data.get("roofline_bw_warnings"))
            if recs:
                return recs
        err_tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-8:]
        return [
            {
                "package": pkg_name,
                "category": -1,
                "config_label": "error",
                "benchmark": "hardest-gauntlet",
                "status": "failed",
                "wall_sec": round(wall, 3),
                "error": " | ".join(err_tail),
                "gate_verdict": "FAIL",
            }
        ]
    except subprocess.TimeoutExpired:
        return [
            {
                "package": pkg_name,
                "category": -1,
                "config_label": "timeout",
                "benchmark": "hardest-gauntlet",
                "status": "failed",
                "wall_sec": float(args.timeout_sec),
                "error": f"timeout after {args.timeout_sec}s",
                "gate_verdict": "FAIL",
            }
        ]
    finally:
        try:
            tmp_json.unlink(missing_ok=True)
        except OSError:
            pass


def _run_extra_script_leg(
    name: str,
    cmd: list[str],
    *,
    timeout_sec: int,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["M4_GPU_LOCK_HELD"] = "1"
    env.setdefault(GPU_LOCK_HELD_PATH_ENV, os.path.realpath(_LOCK_PATH))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        wall = time.perf_counter() - t0
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        summary = tail[-1][:140] if tail else f"exit={proc.returncode}"
        return {
            "name": name,
            "status": "ok" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "wall_sec": round(wall, 2),
            "summary": summary,
        }
    except subprocess.TimeoutExpired:
        return {
            "name": name,
            "status": "failed",
            "returncode": -1,
            "wall_sec": float(timeout_sec),
            "summary": f"timeout after {timeout_sec}s",
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark-hardest",
        description="Run the pinned 'hardest part of every benchmark' gauntlet in one command.",
    )
    p.add_argument(
        "--profile",
        choices=("standard", "text-2m", "medium-2m", "long-context", "long-context-fast", "ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast", "qwen4-hard", "qwen4-fast", "full"),
        default="standard",
        help="standard, text-2m, medium-2m, long-context, long-context-fast, ocr-hard-fast, ocr-hard-full, gov-ocr, gov-ocr-fast, qwen4-hard, qwen4-fast, or full",
    )
    p.add_argument(
        "--text-2m",
        action="store_true",
        help="Shorthand for --profile text-2m (high accuracy/min text-only models incl. fast-qwen4 & long-context, no decisions/OCR)",
    )
    p.add_argument(
        "--medium-2m",
        action="store_true",
        help="Shorthand for --profile medium-2m (~2 min mixed Easy/Medium/Hard across all 9 packages + CPU/vpack)",
    )
    p.add_argument(
        "--long-context",
        action="store_true",
        help="Shorthand for --profile long-context (LongEmbed passkey+2wikimqa + cross-LLM 8K/16K NoLiMa+MQAR)",
    )
    p.add_argument(
        "--long-context-fast",
        action="store_true",
        help="Shorthand for --profile long-context-fast (2+2 LongEmbed + 4 mixed 512/8K/16K NoLiMa+MQAR cases per LLM)",
    )
    p.add_argument(
        "--ocr-hard-fast",
        action="store_true",
        help="Shorthand for --profile ocr-hard-fast (25-page stratified decontaminated ocr_hard_slice_v2)",
    )
    p.add_argument(
        "--ocr-hard-full",
        action="store_true",
        help="Shorthand for --profile ocr-hard-full (full 100-page decontaminated ocr_hard_slice_v2)",
    )
    p.add_argument(
        "--gov-ocr",
        action="store_true",
        help="Shorthand for --profile gov-ocr (68p public U.S. Gov OCR, Layout & KIE: us_gov_ocr, PureDocBench, DocLayNet-Gov, VRDU, CORD-v2)",
    )
    p.add_argument(
        "--gov-ocr-fast",
        action="store_true",
        help="Shorthand for --profile gov-ocr-fast (18p fast public U.S. Gov OCR, Layout & KIE across all 7 suites)",
    )
    p.add_argument(
        "--qwen4-hard",
        action="store_true",
        help="Shorthand for --profile qwen4-hard (fast-qwen4 Cat3+4+6 + Rung-2 mtp/gdn/cot + HW gate)",
    )
    p.add_argument(
        "--qwen4-fast",
        action="store_true",
        help="Shorthand for --profile qwen4-fast (fast-qwen4 mixed Cat4 + 4-case 512/8K/16K long-context + Rung-2 mtp)",
    )
    p.add_argument("--include-long-context", action="store_true", help="Include cross-LLM 8K/16K NoLiMa+MQAR (Cat 6)")
    p.add_argument("--skip-long-context", action="store_true", help="Skip cross-LLM 8K/16K NoLiMa+MQAR (Cat 6)")
    p.add_argument("--include-kie", action="store_true", help="Include OCR-9 KIE + Gov layout suites (cord_v2, vrdu_*, doclaynet_gov) on OCR runs")
    p.add_argument("--include-tier2", action="store_true", help="Include pinned Tier-2 datasets (banking77, cached ifeval/livebench)")
    p.add_argument("--skip-tier2", action="store_true", help="Skip Tier-2 datasets in standard/full")
    p.add_argument("--include-genrm", action="store_true", help="Also run fast-decision-models GenRMScorer on pinned Cat 2 slice")
    p.add_argument("--skip-genrm", action="store_true", help="Skip GenRMScorer leg in standard/full")
    p.add_argument("--include-skywork", action="store_true", help="Also run bench_skywork_ms6.py preference benchmark when staged")
    p.add_argument(
        "--external-structured-eval",
        default=None,
        help="Optional local structured-extraction JSONL path (or 'env' to read FAST_SILICON_EXTERNAL_EVAL_JSONL) run on every selected LLM + stock MLX baseline",
    )
    p.add_argument(
        "--external-only",
        action="store_true",
        help="Run ONLY --external-structured-eval across the selected LLMs (0 Cat 0-6 legs)",
    )
    p.add_argument(
        "--include-qwen4-rung2",
        action="store_true",
        help="Also run fast-qwen4 Rung-2 special suites (mtp, gdn, cot) from configs/qwen4-rung2-inputs.json",
    )
    p.add_argument(
        "--qwen4-rung2-suites",
        default=None,
        help="Comma-separated subset of Qwen4 Rung-2 suites (default: mtp,gdn,cot)",
    )
    p.add_argument(
        "--packages",
        default=None,
        help="Optional comma-separated override (e.g. 'cpu-vpack,fast-pplx,fast-qwen3' or 'all')",
    )
    p.add_argument("--only-cpu", action="store_true", help="Run ONLY the ~1-2s pure-CPU/vpack kernel micro-gate (0 GPU)")
    p.add_argument("--skip-heavy", action="store_true", help="Skip 20B fast-gpt-oss and 35B fast-qwen4 for faster inner-loop feedback")
    p.add_argument("--skip-cpu-vpack", action="store_true", help="Skip the pure-CPU/vpack FastScan kernel micro-gate")
    p.add_argument("--include-vision", action="store_true", help="Also run hardest vision/visual-retrieval packages")
    p.add_argument("--include-capabilities", action="store_true", help="Also run benchmark_capabilities.py suites")
    p.add_argument(
        "--capability-suites",
        default=None,
        help="Comma-separated capability suites or 'all' (default when enabled: prefix-tree,mtp-speculative,encoder-finetune)",
    )
    p.add_argument("--include-qwen4-gate", action="store_true", help="Also run bench_qwen4_hw_gate.py")
    p.add_argument(
        "--stock-mlx-baseline",
        "--vs-stock-mlx",
        dest="stock_mlx_baseline",
        action="store_true",
        help="Run the entire selected gauntlet head-to-head against the fastest stock MLX-optimized non-harness HF models (mlx-lm/mlx-vlm/mlx-embeddings/pplx-context-mlx)",
    )
    p.add_argument(
        "--stock-mlx-only",
        action="store_true",
        help="Run ONLY the stock MLX-optimized non-harness HF baseline models across the entire selected profile (0 fast-* packages)",
    )
    p.add_argument("--include-public-baselines", action="store_true", help="Also run all matching public baselines (stock MLX + Apple CoreAI + CoreML + Apple Vision)")
    p.add_argument("--abba-compare", nargs="+", default=None, help="Two 'label:flags' arms for interleaved ABBA on the hardest slice")
    p.add_argument("--abba-rounds", type=int, default=2)
    p.add_argument("--extra-args", default="", help="Additional worker flags forwarded to every outcome package")
    p.add_argument("--compare", default=None, help="Baseline gauntlet JSON to diff against right after running")
    p.add_argument("--compare-only", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None, help="Offline diff of two saved gauntlet JSONs (0 GPU)")
    p.add_argument("--gate-profile", choices=("lossless", "quantized"), default="lossless")
    p.add_argument("--lossless-tolerance", type=float, default=DEFAULT_LOSSLESS_TOLERANCE)
    p.add_argument("--min-eot-ratio", type=float, default=1.0)
    p.add_argument("--gauntlet-manifest", default=None, help="Path to hardest_gauntlet.lock.json")
    p.add_argument("--rebuild-manifest", action="store_true", help="Re-mine receipts & regenerate configs/hardest_gauntlet.lock.json (0 GPU)")
    p.add_argument("--lockfile", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--public-python", default=None)
    p.add_argument("--coreai-python", default=None)
    p.add_argument("--pplx-mlx-path", default=None)
    p.add_argument("--cooldown-sec", type=float, default=1.0)
    p.add_argument("--timeout-sec", type=int, default=600)
    p.add_argument("--no-wired-limit", action="store_true")
    p.add_argument("--allow-contended", action="store_true")
    p.add_argument("--advisory-gates", action="store_true", help="Exit 0 even if a leg fails a gate")
    p.add_argument("--lock-path", default=None)
    p.add_argument("--min-free-mem-gib", type=float, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print selected plan, pinned item counts, and quiescence status (0 GPU)")
    p.add_argument("--json-out", default=None)
    p.add_argument("--markdown-out", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.rebuild_manifest:
        manifest, out_path = write_hardest_manifest(
            _REPO_ROOT,
            out_path=args.gauntlet_manifest,
            lockfile_path=args.lockfile,
            cache_dir=args.cache_dir,
            local_files_only=True,
        )
        print(
            json.dumps(
                {
                    "rebuilt": True,
                    "path": str(out_path),
                    "receipts_mined": manifest["empirical_receipt_files_mined"],
                    "profiles": {
                        k: {
                            "manifest_sha256": v["manifest_sha256"],
                            "packages": v["packages"],
                            "datasets": {
                                ds: (len(s["item_ids"]) if "item_ids" in s else len(s.get("query_ids", ())))
                                for ds, s in v["datasets"].items()
                            },
                        }
                        for k, v in manifest["profiles"].items()
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.compare_only:
        base_doc = json.loads(Path(args.compare_only[0]).read_text(encoding="utf-8"))
        cand_doc = json.loads(Path(args.compare_only[1]).read_text(encoding="utf-8"))
        comps = compare_gauntlet_reports(
            base_doc,
            cand_doc,
            gate_profile=args.gate_profile,
            lossless_tolerance=args.lossless_tolerance,
            min_eot_ratio=float(args.min_eot_ratio),
        )
        stock_comps = compute_stock_mlx_comparisons(
            [*base_doc.get("results", ()), *cand_doc.get("results", ())],
            lossless_tolerance=args.lossless_tolerance,
        )
        out = {
            "baseline": str(args.compare_only[0]),
            "candidate": str(args.compare_only[1]),
            "comparisons": comps,
            "stock_mlx_comparisons": stock_comps,
        }
        cand_bw_warns = collect_roofline_bw_warnings(
            cand_doc.get("results"),
            extra_suites=cand_doc.get("extra_suites"),
            env_meta=cand_doc.get("environment"),
            existing_warnings=cand_doc.get("roofline_bw_warnings"),
        )
        if cand_bw_warns:
            out["roofline_bw_warnings"] = cand_bw_warns
        print(json.dumps(out, indent=2))
        if args.markdown_out:
            md_payload = {
                **cand_doc,
                "comparisons": comps,
                "stock_mlx_comparisons": stock_comps,
                **({"roofline_bw_warnings": cand_bw_warns} if cand_bw_warns else {}),
            }
            Path(args.markdown_out).write_text(render_scorecard_markdown(md_payload), encoding="utf-8")
        has_fail = any(c.get("verdict") == "FAIL" for c in comps)
        return 0 if (args.advisory_gates or not has_fail) else 1

    manifest, manifest_path = load_hardest_manifest(args.gauntlet_manifest)
    _, lock_sha = load_lockfile(args.lockfile)
    env_meta = collect_env_telemetry()
    host_mem = float(env_meta.get("mem_gb") or 0.0)
    quiescence = check_system_quiescence()
    plan = _resolve_plan(args, manifest, host_mem)

    if args.dry_run:
        out = {
            "dry_run": True,
            **plan,
            "manifest_path": str(manifest_path),
            "dataset_lock_sha256": lock_sha,
            "cache_dir": str(resolve_cache_dir(args.cache_dir)),
            "lock_path": str(args.lock_path or _LOCK_PATH),
            "environment": env_meta,
            "quiescence_warnings": quiescence,
        }
        print(json.dumps(out, indent=2))
        return 0

    if plan["needs_gpu"] and quiescence and not args.allow_contended:
        print(f"QUIESCENCE WARNING ({len(quiescence)} active contenders):", file=sys.stderr)
        for line in quiescence:
            print(f"  {line}", file=sys.stderr)
        print("Aborting: re-run when quiet, pass --only-cpu, or pass --allow-contended.", file=sys.stderr)
        return 2

    baseline_doc: dict[str, Any] | None = None
    baseline_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    if args.compare:
        baseline_doc = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        for rec in baseline_doc.get("results", ()):
            if isinstance(rec, dict) and rec.get("status") == "ok":
                baseline_by_key[_record_key(rec)] = rec

    t_all0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    extra_suites: list[dict[str, Any]] = []

    def _log_live(recs: Sequence[dict[str, Any]]) -> None:
        for r in recs:
            sc = r.get("objective_score_e2e")
            sc_s = f"{float(sc):.4f}" if isinstance(sc, (int, float)) else "-"
            wl = float(r.get("wall_sec") or 0.0)
            n_it = r.get("n_items")
            ipm_s = f" ({n_it * 60.0 / wl:.1f} items/m)" if isinstance(n_it, int) and wl > 0 else ""
            vd = r.get("gate_verdict") or str(r.get("status", "?")).upper()
            delta_s = ""
            b_rec = baseline_by_key.get(_record_key(r))
            if b_rec is not None and isinstance(sc, (int, float)):
                dsc = float(sc) - float(b_rec.get("objective_score_e2e") or 0.0)
                delta_s = f" (delta={dsc:+.4f})"
            print(
                f"  -> {r.get('package')} [Cat{r.get('category')}] N={n_it} score={sc_s}{delta_s} wall={wl:.1f}s{ipm_s} verdict={vd}",
                file=sys.stderr,
                flush=True,
            )

    # 1. Pure-CPU / vpack micro-gate runs BEFORE acquiring the GPU lock (0 GPU contention).
    if plan["include_cpu_vpack"]:
        print("[cpu-vpack] Running pure-CPU IVF-PQ4D FastScan + Bitset + INT8 Top-K micro-gate...", file=sys.stderr, flush=True)
        cpu_rec = run_cpu_vpack_kernel_leg(compact=(plan["manifest_profile"] in ("text-2m", "medium-2m")))
        results.append(cpu_rec)
        _log_live([cpu_rec])

    # 2. GPU / ANE legs serialized under ONE outer lock acquisition.
    if plan.get("stock_mlx_baseline") and not (args.public_python or os.environ.get("FAST_SILICON_PUBLIC_PYTHON")):
        print(
            "[stock-mlx] Note: running stock MLX HF baselines with current Python; "
            "pass --public-python <venv/bin/python> or set FAST_SILICON_PUBLIC_PYTHON if mlx-lm/mlx-vlm/mlx-embeddings live in a separate venv.",
            file=sys.stderr,
            flush=True,
        )
    lock_info: SwapWindowInfo | None = None
    if plan["needs_gpu"]:
        lock_ctx = _outer_gpu_lock(args.lock_path, min_free_mem_gib=args.min_free_mem_gib)
        try:
            with lock_ctx as lock_info:
                default_extras = _PACKAGE_DEFAULT_EXTRA_FLAGS.get(plan["manifest_profile"], {})
                cooldown = max(0.0, float(args.cooldown_sec))
                pkgs = plan["outcome_packages"]
                for idx, pkg in enumerate(pkgs, 1):
                    if idx > 1 and cooldown > 0.0:
                        time.sleep(cooldown)
                    print(
                        f"[{idx}/{len(pkgs)}] Running hardest gauntlet ({plan['profile']}) for {pkg}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    pkg_flags: list[str] = []
                    base_ef = default_extras.get(pkg, "")
                    if base_ef:
                        pkg_flags.append(base_ef)
                    if pkg in _LLM_PACKAGES:
                        if plan.get("external_only"):
                            pkg_flags.append("--categories 7")
                        elif plan.get("include_long_context") and "--categories 6" not in base_ef:
                            pkg_flags.append("--include-long-context")
                        if plan.get("external_structured_eval"):
                            pkg_flags.append(
                                f"--external-structured-eval {shlex.quote(str(plan['external_structured_eval']))}"
                            )
                    if plan.get("include_tier2") and (pkg in _LLM_PACKAGES or pkg in ("fast-decision-models", "public-laya", "public-kev-0.8b")):
                        pkg_flags.append("--include-tier2-gauntlet")
                    if plan.get("include_kie") and pkg in ("fast-ocr", "public-ovis-mlx-vlm") and plan["profile"] not in ("gov-ocr", "gov-ocr-fast"):
                        pkg_flags.append("--ocr-suites all")
                    ef = _merge_extra_flags(" ".join(pkg_flags), args.extra_args or "")
                    eff_slice = (
                        plan["ocr_slice_override"]
                        if (pkg in ("fast-ocr", "public-ovis-mlx-vlm") and plan.get("ocr_slice_override"))
                        else plan["slice_flag"]
                    )
                    recs = _run_outcome_package_subprocess(
                        pkg_name=pkg,
                        slice_flag=eff_slice,
                        manifest_path=manifest_path,
                        extra_flags=ef,
                        args=args,
                    )
                    results.extend(recs)
                    _log_live(recs)

                # GenRM decision-judge leg on the pinned Cat 2 slice
                if plan.get("include_genrm"):
                    if cooldown > 0.0:
                        time.sleep(cooldown)
                    print(
                        f"[genrm] Running fast-decision-models GenRMScorer ({plan['profile']})...",
                        file=sys.stderr,
                        flush=True,
                    )
                    genrm_parts = ["--backend genrm"]
                    if plan.get("include_tier2"):
                        genrm_parts.append("--include-tier2-gauntlet")
                    genrm_flags = _merge_extra_flags(" ".join(genrm_parts), args.extra_args or "")
                    genrm_recs = _run_outcome_package_subprocess(
                        pkg_name="fast-decision-models",
                        slice_flag=plan["slice_flag"],
                        manifest_path=manifest_path,
                        extra_flags=genrm_flags,
                        args=args,
                    )
                    results.extend(genrm_recs)
                    _log_live(genrm_recs)

                if plan.get("include_skywork") and _SKYWORK_SCRIPT.exists():
                    print("[extra] Running Skywork-1.7B MS-6 preference benchmark...", file=sys.stderr, flush=True)
                    extra_suites.append(
                        _run_extra_script_leg(
                            "skywork-ms6",
                            [str(args.python), str(_SKYWORK_SCRIPT)],
                            timeout_sec=int(args.timeout_sec),
                        )
                    )

                # Qwen4 Rung-2 special suites (mtp, gdn 8K/16K NoLiMa+MQAR, cot) from configs/qwen4-rung2-inputs.json
                if plan.get("qwen4_rung2_suites") and _QWEN4_RUNG2_MANIFEST.is_file():
                    for q4_suite in plan["qwen4_rung2_suites"]:
                        if cooldown > 0.0:
                            time.sleep(cooldown)
                        print(
                            f"[qwen4-rung2] Running fast-qwen4 special suite '{q4_suite}' ({_QWEN4_RUNG2_MANIFEST.name})...",
                            file=sys.stderr,
                            flush=True,
                        )
                        q4_flags = _merge_extra_flags(
                            f"--qwen4-suite {q4_suite} --qwen4-manifest {shlex.quote(str(_QWEN4_RUNG2_MANIFEST))}",
                            args.extra_args or "",
                        )
                        q4_recs = _run_outcome_package_subprocess(
                            pkg_name="fast-qwen4",
                            slice_flag="default",
                            manifest_path=manifest_path,
                            extra_flags=q4_flags,
                            args=args,
                        )
                        results.extend(q4_recs)
                        _log_live(q4_recs)

                if plan["include_qwen4_gate"] and _QWEN4_GATE_SCRIPT.exists():
                    print("[extra] Running fast-qwen4 hardware gate...", file=sys.stderr, flush=True)
                    extra_suites.append(
                        _run_extra_script_leg(
                            "qwen4-hw-gate",
                            [str(args.python), str(_QWEN4_GATE_SCRIPT)],
                            timeout_sec=int(args.timeout_sec),
                        )
                    )

                if plan["capability_suites"] and _CAPABILITIES_SCRIPT.exists():
                    suites_arg = ",".join(plan["capability_suites"])
                    print(f"[extra] Running benchmark_capabilities.py ({suites_arg})...", file=sys.stderr, flush=True)
                    cap_cmd = [
                        str(args.python),
                        str(_CAPABILITIES_SCRIPT),
                        "--suites",
                        suites_arg,
                        "--abba-rounds",
                        "1",
                        "--allow-contended",
                    ]
                    if args.no_wired_limit:
                        cap_cmd.append("--no-wired-limit")
                    extra_suites.append(
                        _run_extra_script_leg(
                            f"capabilities:{suites_arg}",
                            cap_cmd,
                            timeout_sec=int(args.timeout_sec) * 2,
                        )
                    )
        except InsufficientUmaHeadroomError as exc:
            print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
            return 2

    total_wall = time.perf_counter() - t_all0
    quiescence_end = check_system_quiescence()

    combined_for_stock = list(results)
    if baseline_doc is not None:
        combined_for_stock.extend(
            r for r in baseline_doc.get("results", ())
            if isinstance(r, Mapping) and str(r.get("package", "")).startswith("public-")
        )
    stock_mlx_comparisons = compute_stock_mlx_comparisons(
        combined_for_stock,
        lossless_tolerance=args.lossless_tolerance,
        host_mem_gb=host_mem if host_mem > 0 else None,
    )

    roofline_bw_warnings = collect_roofline_bw_warnings(
        results,
        extra_suites=extra_suites,
        env_meta=env_meta,
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_epoch": int(time.time()),
        "profile": plan["profile"],
        "manifest_profile": plan["manifest_profile"],
        "gauntlet_manifest_sha256": plan["manifest_sha256"],
        "dataset_lock_sha256": lock_sha,
        "stock_mlx_baseline": bool(plan.get("stock_mlx_baseline")),
        "stock_mlx_only": bool(plan.get("stock_mlx_only")),
        "total_wall_sec": round(total_wall, 3),
        "environment": {
            "hw_model": env_meta.get("hw_model"),
            "chip": env_meta.get("brand"),
            "mem_gb": env_meta.get("mem_gb"),
            "host_peak_dram_gb_s": env_meta.get("host_peak_dram_gb_s"),
            "l2_slc_bytes": env_meta.get("l2_slc_bytes"),
            "macos_version": env_meta.get("macos_version"),
            "mlx_version": env_meta.get("mlx_version"),
            "python_version": platform.python_version(),
        },
        "quiescence_warnings_start": quiescence,
        "quiescence_warnings_end": quiescence_end,
        "lock_swap_window": dict(lock_info) if isinstance(lock_info, Mapping) else None,
        "roofline_bw_warnings": roofline_bw_warnings,
        "results": results,
        "stock_mlx_comparisons": stock_mlx_comparisons,
        "extra_suites": extra_suites,
    }

    if baseline_doc is not None:
        payload["comparisons"] = compare_gauntlet_reports(
            baseline_doc,
            payload,
            gate_profile=args.gate_profile,
            lossless_tolerance=args.lossless_tolerance,
            min_eot_ratio=float(args.min_eot_ratio),
            host_mem_gb=host_mem if host_mem > 0 else None,
        )

    md = render_scorecard_markdown(payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        md_p = Path(args.markdown_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    print(md)

    gated_results = (
        results
        if plan.get("stock_mlx_only")
        else [r for r in results if not str(r.get("package", "")).startswith(("public-", "coreai-", "coreml-"))]
    )
    any_fail = any(
        r.get("status") == "failed" or r.get("gate_verdict") == "FAIL"
        for r in gated_results
    ) or any(ex.get("status") == "failed" for ex in extra_suites) or any(
        c.get("verdict") == "FAIL" for c in payload.get("comparisons", ())
    )
    return 0 if (args.advisory_gates or not any_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())
