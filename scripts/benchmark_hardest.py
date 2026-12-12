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

Zero duplicated inference or scoring logic: spawns isolated ``scripts/benchmark_outcomes.py _worker``
subprocesses directly (single-hop, zero double-spawn) with
``--slice hardest|text-2m|medium-2m|ocr-hard-fast|ocr-hard-full`` and the pinned manifest
``configs/hardest_gauntlet.lock.json``, producing ``compare``-compatible JSON.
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

from bench_lib import strict  # noqa: E402 - depends on the local script path above
from bench_lib.supervised import run_extra_process  # noqa: E402 - imports fast_shared
from bench_lib.compare import (  # type: ignore[import-not-found]
    _compare_record_key as _record_key,
    compare_gauntlet_reports,
    compute_stock_mlx_comparisons,
)
from bench_lib.registry import (  # type: ignore[import-not-found]
    HEAVY_PACKAGES,
    LLM_PACKAGES as _LLM_PACKAGES,
    PUBLIC_FOR_FAST_PACKAGE,
    STOCK_MLX_FOR_FAST_PACKAGE,
    STOCK_MLX_PAIR_FILTERS as _STOCK_MLX_PAIR_FILTERS,
    VISION_BENCHMARK_PACKAGES as _VISION_PACKAGES,
)
from fast_shared.bench import (
    DEFAULT_GPU_LOCK_PATH,
    InsufficientUmaHeadroomError,
    SUSPECT_DCE_OR_CACHE_HIT_CODE,
    SwapWindowInfo,
    check_roofline_bw_sanity,
    check_system_quiescence,
    collect_env_telemetry,
    gpu_validation_lock,
    resolve_default_gpu_lock_path,
    resolve_host_dram_roofline,
)
from fast_shared.hw_check import host_phys_memory_gib
from fast_shared.outcome_eval import (
    DEFAULT_LOSSLESS_TOLERANCE,
    evaluate_promotion_gates,
    load_hardest_manifest,
    load_lockfile,
    resolve_cache_dir,
    write_hardest_manifest,
)

_LOCK_PATH = DEFAULT_GPU_LOCK_PATH
_CAPABILITIES_SCRIPT = _SCRIPTS_DIR / "benchmark_capabilities.py"
_QWEN4_GATE_SCRIPT = _SCRIPTS_DIR / "bench_qwen4_hw_gate.py"
_QWEN4_RUNG2_MANIFEST = _REPO_ROOT / "configs" / "qwen4-rung2-inputs.json"
_QWEN4_RUNG2_SUITES: tuple[str, ...] = ("mtp", "gdn", "cot")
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
    use_queue: bool = False,
    est_sec: float = 60.0,
) -> Iterator[SwapWindowInfo | None]:
    eff_lock = (
        lock_path
        if lock_path is not None
        else (_LOCK_PATH if _LOCK_PATH != DEFAULT_GPU_LOCK_PATH else None)
    )
    with gpu_validation_lock(
        eff_lock,
        label="benchmark_hardest",
        min_free_mem_gib=min_free_mem_gib,
        use_queue=bool(use_queue),
        est_sec=float(est_sec),
    ) as info:
        yield info


def _collect_env_telemetry_no_mlx(
    public_python: str | Path | None = None,
) -> dict[str, Any]:
    """Build lightweight host environment metadata without importing MLX."""
    from bench_lib.showcase import probe_host_metadata_no_mlx

    meta = probe_host_metadata_no_mlx(public_python=public_python)
    mem_gb = float(meta.get("mem_gb") or host_phys_memory_gib(default=0.0))
    hw_model: str | None = None
    if platform.system() == "Darwin":
        try:
            hw_model = (
                subprocess.check_output(
                    ["sysctl", "-n", "hw.model"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                or None
            )
        except Exception:
            hw_model = None
    peak_bw, l2_slc = resolve_host_dram_roofline(
        hw={"brand": meta.get("chip"), "mem_gb": round(mem_gb, 2)}
    )
    return {
        "hw_model": hw_model,
        "brand": meta.get("chip"),
        "chip": meta.get("chip"),
        "mem_gb": round(mem_gb, 2),
        "host_peak_dram_gb_s": peak_bw,
        "l2_slc_bytes": l2_slc,
        "macos_version": meta.get("macos_ver"),
        "mlx_version": meta.get("mlx_ver"),
        "backend_pkg_ver": meta.get("backend_pkg_ver"),
        "omlx_patched": bool(meta.get("omlx_patched", False)),
        "system": meta.get("system"),
        "machine": meta.get("machine"),
        "python_version": meta.get("python_ver", platform.python_version()),
    }


def _normalize_optional_path(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _raw_profile_from_args(args: argparse.Namespace) -> str:
    if getattr(args, "dev_loop", False):
        return "dev-loop"
    if getattr(args, "showcase", False):
        return "showcase"
    if getattr(args, "text_2m", False):
        return "text-2m"
    if getattr(args, "medium_2m", False):
        return "medium-2m"
    if getattr(args, "long_context", False):
        return "long-context"
    if getattr(args, "long_context_fast", False):
        return "long-context-fast"
    if getattr(args, "ocr_hard_fast", False):
        return "ocr-hard-fast"
    if getattr(args, "ocr_hard_full", False):
        return "ocr-hard-full"
    if getattr(args, "gov_ocr", False):
        return "gov-ocr"
    if getattr(args, "gov_ocr_fast", False):
        return "gov-ocr-fast"
    if getattr(args, "qwen4_hard", False):
        return "qwen4-hard"
    if getattr(args, "qwen4_fast", False):
        return "qwen4-fast"
    return str(args.profile)


_SHOWCASE_WORKLOAD_ALIASES: dict[str, str] = {
    "1": "bulk_indexing",
    "2": "shared_prefix_etl",
    "3": "mixed_pdf_ocr",
    "4": "capacity_cliff",
    "5": "cpu_hybrid_100k",
}


def _normalize_showcase_workloads(raw: str | Sequence[str] | None) -> list[str]:
    """Normalize Showcase workload names or 1..5 aliases into canonical workload names."""
    from bench_lib.showcase import WORKLOAD_NAMES, parse_workloads_arg

    if raw is None:
        return list(WORKLOAD_NAMES)
    if isinstance(raw, str):
        toks = [t.strip().lower() for t in raw.split(",") if t.strip()]
    else:
        toks = [str(t).strip().lower() for t in raw if str(t).strip()]
    if not toks or "all" in toks:
        return list(WORKLOAD_NAMES)
    mapped = [_SHOWCASE_WORKLOAD_ALIASES.get(t, t) for t in toks]
    return parse_workloads_arg(mapped)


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
    raw_profile = _raw_profile_from_args(args)

    if raw_profile in ("text-2m", "medium-2m", "long-context", "long-context-fast", "ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast"):
        manifest_profile = raw_profile
    elif raw_profile == "qwen4-fast":
        manifest_profile = "medium-2m"
    else:
        manifest_profile = "standard"
    prof_obj = manifest["profiles"][manifest_profile]

    refresh_stock_baseline = bool(getattr(args, "refresh_stock_baseline", False))
    use_gpu_queue = bool(getattr(args, "use_gpu_queue", False))
    ds_counts = {
        ds: (
            len(spec["item_ids"])
            if "item_ids" in spec
            else len(spec.get("query_ids", ()))
        )
        for ds, spec in prof_obj["datasets"].items()
    }

    if raw_profile == "dev-loop":
        from bench_lib.dev_loop import _parse_csv_layers, _parse_packages

        dev_pkgs = _parse_packages(args.packages) if args.packages else ["fast-gemma4"]
        if args.skip_heavy:
            dev_pkgs = [p for p in dev_pkgs if p not in HEAVY_PACKAGES]
            if not dev_pkgs:
                raise ValueError("No dev-loop packages remain after applying --skip-heavy")
        raw_layers = getattr(args, "dev_layers", None)
        dev_layers = list(_parse_csv_layers(raw_layers)) if raw_layers else ["A", "B", "C"]
        kl_track = str(getattr(args, "kl_track", "auto") or "auto")
        triage_order = str(getattr(args, "triage_order", "exchangeable") or "exchangeable")
        dev_depth = str(getattr(args, "dev_depth", "fast") or "fast").strip().lower()
        return {
            "mode": "dev-loop",
            "profile": raw_profile,
            "manifest_profile": manifest_profile,
            "manifest_sha256": prof_obj["manifest_sha256"],
            "slice_flag": "hardest",
            "ocr_slice_override": None,
            "include_cpu_vpack": False,
            "fast_packages": dev_pkgs,
            "stock_mlx_packages": [],
            "outcome_packages": dev_pkgs,
            "stock_mlx_baseline": False,
            "stock_mlx_only": False,
            "refresh_stock_baseline": refresh_stock_baseline,
            "use_gpu_queue": use_gpu_queue,
            "include_public_baselines": False,
            "include_long_context": False,
            "include_kie": False,
            "include_tier2": False,
            "include_genrm": False,
            "external_structured_eval": None,
            "external_only": False,
            "qwen4_rung2_suites": [],
            "capability_suites": [],
            "include_qwen4_gate": False,
            "dataset_item_counts": ds_counts,
            "dev_layers": dev_layers,
            "kl_track": kl_track,
            "triage_order": triage_order,
            "dev_depth": dev_depth,
            "needs_gpu": True,
        }

    if raw_profile == "showcase":
        raw_workloads = getattr(args, "workloads", None)
        if raw_workloads is None and getattr(args, "only_cpu", False):
            showcase_workloads = ["cpu_hybrid_100k"]
        else:
            showcase_workloads = _normalize_showcase_workloads(raw_workloads)
        if args.packages:
            raw_toks = [t.strip() for t in str(args.packages).split(",") if t.strip()]
            showcase_pkgs: list[str] | None = (
                None
                if (not raw_toks or any(t.lower() == "all" for t in raw_toks))
                else list(dict.fromkeys(raw_toks))
            )
        else:
            showcase_pkgs = None
        if args.skip_heavy:
            if showcase_pkgs is not None:
                showcase_pkgs = [p for p in showcase_pkgs if p not in HEAVY_PACKAGES]
                if not showcase_pkgs:
                    raise ValueError("No showcase packages remain after applying --skip-heavy")
            else:
                from bench_lib.showcase import (
                    BULK_INDEXING_PAIRS,
                    CAPACITY_CLIFF_PAIRS,
                    ETL_LLM_PAIRS,
                )

                showcase_pkgs = list(
                    dict.fromkeys(
                        fp
                        for fp, _sp in (*BULK_INDEXING_PAIRS, *ETL_LLM_PAIRS, *CAPACITY_CLIFF_PAIRS)
                        if fp not in HEAVY_PACKAGES
                    )
                )
        stock_mlx_only_sc = bool(getattr(args, "stock_mlx_only", False))
        needs_gpu_sc = any(w != "cpu_hybrid_100k" for w in showcase_workloads)
        return {
            "mode": "showcase",
            "profile": raw_profile,
            "manifest_profile": manifest_profile,
            "manifest_sha256": prof_obj["manifest_sha256"],
            "slice_flag": "hardest",
            "ocr_slice_override": None,
            "include_cpu_vpack": False,
            "fast_packages": [] if stock_mlx_only_sc else list(showcase_pkgs or ()),
            "stock_mlx_packages": [],
            "outcome_packages": list(showcase_pkgs or ()),
            "stock_mlx_baseline": stock_mlx_only_sc,
            "stock_mlx_only": stock_mlx_only_sc,
            "refresh_stock_baseline": refresh_stock_baseline,
            "use_gpu_queue": use_gpu_queue,
            "include_public_baselines": False,
            "include_long_context": False,
            "include_kie": False,
            "include_tier2": False,
            "include_genrm": False,
            "external_structured_eval": None,
            "external_only": False,
            "qwen4_rung2_suites": [],
            "capability_suites": [],
            "include_qwen4_gate": False,
            "dataset_item_counts": ds_counts,
            "workloads": showcase_workloads,
            "showcase_packages": showcase_pkgs,
            "etl_batch_sizes": (
                [int(x.strip()) for x in str(getattr(args, "etl_batch_sizes", "") or "").split(",") if x.strip()]
                or None
            ),
            "svg_out": _normalize_optional_path(getattr(args, "svg_out", None)),
            "needs_gpu": needs_gpu_sc,
        }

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

    return {
        "mode": "gauntlet",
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
        "refresh_stock_baseline": refresh_stock_baseline,
        "use_gpu_queue": use_gpu_queue,
        "include_public_baselines": bool(args.include_public_baselines) and (not stock_mlx_only),
        "include_long_context": include_long_context,
        "include_kie": include_kie,
        "include_tier2": include_tier2,
        "include_genrm": include_genrm,
        "external_structured_eval": str(ext_eval_path) if ext_eval_path else None,
        "external_only": ext_only,
        "qwen4_rung2_suites": qwen4_rung2_suites,
        "capability_suites": cap_suites,
        "include_qwen4_gate": include_qwen4_gate,
        "dataset_item_counts": ds_counts,
        "needs_gpu": bool(outcome_pkgs_final or include_genrm or qwen4_rung2_suites or cap_suites or include_qwen4_gate),
    }


def _merge_extra_flags(default_flags: str, user_flags: str) -> str:
    parts = [p for p in (default_flags.strip(), user_flags.strip()) if p]
    return " ".join(parts)


def _requested_decision_backend(extra_args: str) -> str | None:
    """Return the last ``--backend`` value specified in ``extra_args``, or ``None`` if unset."""
    tokens = shlex.split(extra_args or "")
    backend: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--backend" and idx + 1 < len(tokens):
            backend = tokens[idx + 1]
            idx += 2
            continue
        if tok.startswith("--backend="):
            backend = tok.split("=", 1)[1]
        idx += 1
    return backend


def _requests_category_6(extra_flags: str) -> bool:
    """Return True if ``extra_flags`` explicitly enables Cat 6 long-context execution."""
    tokens = shlex.split(extra_flags or "")
    has_inc_lc = False
    last_cats: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--include-long-context":
            has_inc_lc = True
        elif tok == "--categories" and idx + 1 < len(tokens):
            last_cats = tokens[idx + 1]
            idx += 2
            continue
        elif tok.startswith("--categories="):
            last_cats = tok.split("=", 1)[1]
        idx += 1
    if has_inc_lc:
        return True
    if last_cats is not None:
        return "6" in {c.strip() for c in last_cats.split(",")}
    return False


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
            b_sc = f"{c['baseline_score']:.4f}" if isinstance(c.get("baseline_score"), (int, float)) else "-"
            c_sc = f"{c['candidate_score']:.4f}" if isinstance(c.get("candidate_score"), (int, float)) else "-"
            d_sc = f"{c['delta_score']:+.4f}" if isinstance(c.get("delta_score"), (int, float)) else "-"
            sp = f"{c['wall_speedup_x']:.2f}x" if c.get("wall_speedup_x") is not None else "-"
            er = f"{c['eot_ratio_x']:.2f}x" if c.get("eot_ratio_x") is not None else "-"
            lines.append(
                f"| `{c['package']}` | {c['category']} | {b_sc} -> {c_sc} | "
                f"{d_sc} | {sp} | {er} | `{c['verdict']}` |"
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
    host_mem_gb: float | None = None,
    expand_public_baselines: bool = True,
) -> list[dict[str, Any]]:
    """Directly spawn isolated ``benchmark_outcomes.py _worker`` child(ren) for one package (zero double-spawn)."""
    # Lazy import keeps top-level startup fast and preserves zero eager MLX import discipline.
    import benchmark_outcomes as _bo  # type: ignore[import-not-found]

    target_pkgs: list[str] = [pkg_name]
    if (
        expand_public_baselines
        and bool(getattr(args, "include_public_baselines", False))
        and not bool(getattr(args, "stock_mlx_only", False))
        and not pkg_name.startswith(("public-", "coreai-", "coreml-"))
    ):
        pub_map = getattr(_bo, "PUBLIC_FOR_FAST_PACKAGE", PUBLIC_FOR_FAST_PACKAGE)
        for pub_p in pub_map.get(pkg_name, ()):
            if pub_p not in target_pkgs:
                target_pkgs.append(pub_p)

    worker_args = argparse.Namespace(
        qualify=getattr(args, "qualify", False),
        lock_path=getattr(args, "lock_path", None),
        tier="tier1",
        lockfile=getattr(args, "lockfile", None),
        cache_dir=getattr(args, "cache_dir", None),
        local_files_only=True,
        max_items=None,
        smoke=False,
        include_unconstrained_baseline=False,
        no_wired_limit=bool(getattr(args, "no_wired_limit", False)),
        openai_url=None,
        openai_model=None,
        coreai_python=getattr(args, "coreai_python", None),
        pplx_mlx_path=getattr(args, "pplx_mlx_path", None),
        max_coarse_tokens=None,
        slice=slice_flag,
        gauntlet_manifest=str(manifest_path),
        timeout_sec=int(getattr(args, "timeout_sec", 600)),
    )

    pub_py = (
        getattr(args, "public_python", None)
        or os.environ.get("FAST_SILICON_PUBLIC_PYTHON")
        or str(args.python)
    )

    def _worker_python_for(pn: str) -> str:
        if pn.startswith(("public-", "coreai-")) and pn not in (
            "public-apple-vision",
            "public-pypdfium2",
            "public-tesseract",
        ):
            return str(pub_py)
        return str(args.python)

    abba_arms = [_bo.parse_abba_arm(x) for x in (getattr(args, "abba_compare", None) or [])]
    eval_gates = getattr(_bo, "evaluate_promotion_gates", evaluate_promotion_gates)
    out: list[dict[str, Any]] = []

    for pn in target_pkgs:
        worker_py = _worker_python_for(pn)
        if worker_args.qualify:
            out.extend(_bo._strict_pair(worker_args, pn, worker_py, extra_flags, abba_arms,
                                        args.strict_run, args.arm_override, args.abba_rounds))
            continue
        if len(abba_arms) >= 2:
            (lbl_a, fl_a), (lbl_b, fl_b) = abba_arms[0], abba_arms[1]
            eff_fl_a = _merge_extra_flags(extra_flags, fl_a)
            eff_fl_b = _merge_extra_flags(extra_flags, fl_b)
            rounds = max(2, int(getattr(args, "abba_rounds", 2) or 2))
            schedule = ["A", "B", "B", "A"] * max(1, rounds // 2)
            if rounds % 2 == 1:
                schedule.extend(["A", "B"])
            runs_a: list[list[dict[str, Any]]] = []
            runs_b: list[list[dict[str, Any]]] = []
            for step_i, tag in enumerate(schedule):
                lbl, fl = (lbl_a, eff_fl_a) if tag == "A" else (lbl_b, eff_fl_b)
                print(
                    f"  ABBA step {step_i + 1}/{len(schedule)} [{tag}:{lbl}] ({pn})...",
                    file=sys.stderr,
                    flush=True,
                )
                recs = _bo._spawn_isolated_worker(
                    python_exe=worker_py,
                    pkg_name=pn,
                    label=lbl,
                    extra_flags=fl,
                    args=worker_args,
                )
                (runs_a if tag == "A" else runs_b).append(recs)
            agg_a = _bo._aggregate_abba_records(runs_a)
            agg_b = _bo._aggregate_abba_records(runs_b)
            for ra, rb in zip(agg_a, agg_b):
                if ra.get("status") == "ok" and rb.get("status") == "ok":
                    ev = eval_gates(
                        ra,
                        rb,
                        profile=str(getattr(args, "gate_profile", "lossless")),
                        lossless_tolerance=float(
                            getattr(args, "lossless_tolerance", DEFAULT_LOSSLESS_TOLERANCE)
                        ),
                        min_eot_ratio=float(getattr(args, "min_eot_ratio", 1.0)),
                        host_mem_gb=host_mem_gb,
                    )
                    rb["se_paired_vs_baseline"] = ev.to_dict()["se_paired"]
                    if rb.get("gate_verdict") == "FAIL":
                        rb["gate_reasons"] = [*rb.get("gate_reasons", []), *ev.reasons]
                    else:
                        rb["gate_verdict"] = ev.verdict
                        rb["gate_reasons"] = list(ev.reasons)
            out.extend(agg_a)
            out.extend(agg_b)
        else:
            lbl, arm_fl = abba_arms[0] if abba_arms else ("", "")
            eff_fl = _merge_extra_flags(extra_flags, arm_fl)
            recs = _bo._spawn_isolated_worker(
                python_exe=worker_py,
                pkg_name=pn,
                label=lbl,
                extra_flags=eff_fl,
                args=worker_args,
            )
            out.extend(recs)
    return out


def _run_extra_script_leg(
    name: str,
    cmd: list[str],
    *,
    timeout_sec: int,
) -> dict[str, Any]:
    env = dict(os.environ)
    if not env.get("FAST_SILICON_GPU_LOCK_PATH"):
        env["M4_GPU_LOCK_HELD"] = "1"
        env["FAST_SILICON_GPU_LOCK_HELD"] = "1"
    t0 = time.perf_counter()
    try:
        proc = run_extra_process(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        wall = time.perf_counter() - t0
        raw_out = (proc.stdout or "").strip()
        raw_err = (proc.stderr or "").strip()
        summary = ""
        acceptance = None
        receipt = None
        if raw_out.startswith("{") and raw_out.endswith("}"):
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, Mapping):
                    receipt = dict(parsed)
                    acc = parsed.get("acceptance")
                    if isinstance(acc, Mapping):
                        acceptance = dict(acc)
                        failed_keys = [str(k) for k, v in acc.items() if not v]
                        if failed_keys:
                            summary = f"failed_acceptance={','.join(failed_keys)}"[:200]
                        else:
                            summary = f"acceptance_ok({len(acc)} checks)"
                    elif parsed.get("verdict") is not None:
                        summary = f"verdict={parsed.get('verdict')}"[:200]
            except Exception:
                summary = ""
        if not summary:
            tail = (raw_out or raw_err).splitlines()
            summary = tail[-1][:140] if tail else f"exit={proc.returncode}"
        return {
            "name": name,
            "status": "ok" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "wall_sec": round(wall, 2),
            "summary": summary,
            "acceptance": acceptance,
            "receipt": receipt,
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
        choices=("standard", "text-2m", "medium-2m", "long-context", "long-context-fast", "ocr-hard-fast", "ocr-hard-full", "gov-ocr", "gov-ocr-fast", "qwen4-hard", "qwen4-fast", "full", "dev-loop", "showcase"),
        default="standard",
        help="standard, text-2m, medium-2m, long-context, long-context-fast, ocr-hard-fast, ocr-hard-full, gov-ocr, gov-ocr-fast, qwen4-hard, qwen4-fast, full, dev-loop, or showcase",
    )
    p.add_argument(
        "--dev-loop",
        action="store_true",
        help="Shorthand for --profile dev-loop (Tri-Modal <60s inner-loop benchmark & parity gate)",
    )
    p.add_argument(
        "--showcase",
        action="store_true",
        help="Shorthand for --profile showcase (Honest 5-workload Showcase suite + Pareto SVG)",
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
    strict.options(p)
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
    p.add_argument("--smoke", action="store_true", help="Use reduced smoke sizes for --showcase fast verification")
    p.add_argument("--json-out", default=None)
    p.add_argument("--markdown-out", default=None)
    p.add_argument("--refresh-stock-baseline", action="store_true", help="Bypass cached stock MLX baselines and force fresh evaluation")
    p.add_argument("--svg-out", default=None, help="Optional Showcase Pareto SVG output path")
    p.add_argument(
        "--workloads",
        default=None,
        help="Comma-separated Showcase workloads (or 'all' / 1..5): bulk_indexing,shared_prefix_etl,mixed_pdf_ocr,capacity_cliff,cpu_hybrid_100k",
    )
    p.add_argument(
        "--etl-batch-sizes",
        default=None,
        help="Optional comma-separated batch sizes for --showcase Workload 2 (shared_prefix_etl), e.g. '32'",
    )
    p.add_argument("--dev-layers", default=None, help="Comma-separated dev-loop layers subset of A,B,C (default: A,B,C)")
    p.add_argument(
        "--kl-track",
        default="auto",
        choices=("auto", "kernel", "quant", "kernel_parity", "quantization"),
        help="Stage-1 Layer-A KL parity track for --dev-loop (default: auto)",
    )
    p.add_argument(
        "--triage-order",
        default="exchangeable",
        choices=("exchangeable", "disagreement"),
        help="Layer-C canary ordering for --dev-loop: exchangeable (gating) or disagreement (triage-only)",
    )
    p.add_argument(
        "--dev-depth",
        default="fast",
        choices=("fast", "full"),
        help="Dev-loop depth for --dev-loop: fast (<60s default inner-loop) or full (24 TASA + full decode + all suites)",
    )
    p.add_argument("--use-gpu-queue", action="store_true", help="Opt into SJF GPU queue arbitration inside gpu_validation_lock")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    strict.validate_mode(parser, args)
    args.extra_args = strict.shared_flags(args)
    if args.qualify:
        if args.compare_only:
            return strict.replay(args, args.compare_only)
        if args.rebuild_manifest or _raw_profile_from_args(args) in ("dev-loop", "showcase"):
            return strict.blocked("qualification requires paired outcome workers")
        try:
            return _main(args)
        except (ValueError, OSError) as exc:
            return strict.blocked(str(exc))
    return _main(args)


def _main(args: argparse.Namespace) -> int:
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
        if any("qualification_manifest" in doc for doc in (base_doc, cand_doc)):
            return strict.blocked("codec reports require --qualify and --qualification-manifest")
        if any("expected_manifest" in doc for doc in (base_doc, cand_doc)):
            return strict.blocked("use benchmark_outcomes compare to verify workload reports")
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
        md_cmp_out = _normalize_optional_path(args.markdown_out)
        if md_cmp_out is not None:
            md_payload = {
                **cand_doc,
                "comparisons": comps,
                "stock_mlx_comparisons": stock_comps,
                **({"roofline_bw_warnings": cand_bw_warns} if cand_bw_warns else {}),
            }
            md_p = Path(md_cmp_out).expanduser()
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(render_scorecard_markdown(md_payload), encoding="utf-8")
        has_fail = any(c.get("verdict") == "FAIL" for c in comps)
        return 0 if (args.advisory_gates or not has_fail) else 1

    eff_public_python = args.public_python or os.environ.get("FAST_SILICON_PUBLIC_PYTHON") or None
    json_out = _normalize_optional_path(args.json_out)
    markdown_out = _normalize_optional_path(args.markdown_out)
    svg_out = _normalize_optional_path(getattr(args, "svg_out", None))
    use_queue = bool(getattr(args, "use_gpu_queue", False))

    manifest, manifest_path = load_hardest_manifest(args.gauntlet_manifest)
    _, lock_sha = load_lockfile(args.lockfile)
    raw_profile = _raw_profile_from_args(args)
    mlx_free_mode = raw_profile in ("dev-loop", "showcase") or bool(getattr(args, "only_cpu", False))
    env_meta: dict[str, Any] = {}
    if args.qualify:
        env_meta = strict.host_metadata()
        host_mem = float(env_meta["mem_gb"])
    elif mlx_free_mode:
        host_mem = float(host_phys_memory_gib(default=0.0))
        if args.dry_run or bool(getattr(args, "only_cpu", False)):
            env_meta = _collect_env_telemetry_no_mlx(public_python=eff_public_python)
            if host_mem <= 0.0:
                host_mem = float(env_meta.get("mem_gb") or 0.0)
    else:
        env_meta = collect_env_telemetry()
        host_mem = float(env_meta.get("mem_gb") or 0.0)
    quiescence = check_system_quiescence()
    plan = _resolve_plan(args, manifest, host_mem)

    run = None
    if args.qualify:
        if plan["include_cpu_vpack"] or not plan["outcome_packages"]:
            return strict.blocked("qualification requires paired outcome workers")
        extras = [strict.GATE] if plan["include_qwen4_gate"] else []
        if plan["capability_suites"]:
            extras.append("capabilities:" + ",".join(plan["capability_suites"]))
        run = args.strict_run = strict.Run(args, extras, env_meta)

    if args.dry_run:
        out = {
            "dry_run": True,
            **plan,
            "manifest_path": str(manifest_path),
            "dataset_lock_sha256": lock_sha,
            "cache_dir": str(resolve_cache_dir(args.cache_dir)),
            "lock_path": str(
                args.lock_path
                or (_LOCK_PATH if _LOCK_PATH != DEFAULT_GPU_LOCK_PATH else resolve_default_gpu_lock_path())
            ),
            "environment": env_meta,
            "quiescence_warnings": quiescence,
        }
        print(json.dumps(out, indent=2))
        return 0

    if plan["needs_gpu"] and quiescence and not args.allow_contended and not use_queue:
        print(f"QUIESCENCE WARNING ({len(quiescence)} active contenders):", file=sys.stderr)
        for line in quiescence:
            print(f"  {line}", file=sys.stderr)
        print("Aborting: re-run when quiet, pass --only-cpu, or pass --allow-contended.", file=sys.stderr)
        return 2

    eff_host_mem = host_mem if host_mem > 0 else None

    if plan["profile"] == "dev-loop":
        import bench_lib.dev_loop as _dev_loop

        has_heavy_dev = any(
            p in HEAVY_PACKAGES or p in _dev_loop.DEV_LOOP_LARGE_MODEL_PACKAGES
            for p in plan["fast_packages"]
        )
        dev_est_sec = 120.0 if has_heavy_dev else 60.0
        dev_lock_info: SwapWindowInfo | None = None
        try:
            with _outer_gpu_lock(
                args.lock_path,
                min_free_mem_gib=args.min_free_mem_gib,
                use_queue=use_queue,
                est_sec=dev_est_sec,
            ) as dev_lock_info:
                if use_queue and not args.allow_contended:
                    post_q = check_system_quiescence()
                    if post_q:
                        print(f"QUIESCENCE WARNING ({len(post_q)} active contenders after queue grant):", file=sys.stderr)
                        for line in post_q:
                            print(f"  {line}", file=sys.stderr)
                        print("Aborting: re-run when quiet, pass --only-cpu, or pass --allow-contended.", file=sys.stderr)
                        return 2
                receipt = _dev_loop.run_dev_loop(
                    packages=plan["fast_packages"],
                    layers=plan["dev_layers"],
                    track=plan["kl_track"],
                    triage_order=plan["triage_order"],
                    dev_depth=plan.get("dev_depth", "fast"),
                    refresh_stock_baseline=bool(plan.get("refresh_stock_baseline", False)),
                    public_python=eff_public_python,
                    pplx_mlx_path=args.pplx_mlx_path,
                    host_mem_gb=eff_host_mem,
                    use_queue=use_queue,
                    gpu_lock_path=args.lock_path,
                    dry_run=False,
                    advisory_gates=bool(args.advisory_gates),
                    output=None,
                    markdown_out=None,
                )
        except InsufficientUmaHeadroomError as exc:
            print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
            return 2

        if dev_lock_info is not None:
            if isinstance(dev_lock_info, Mapping):
                lock_swap_dict = dict(dev_lock_info)
                outer_swap = round(float(lock_swap_dict.get("swap_delta_mib") or 0.0), 2)
            else:
                outer_swap = round(float(getattr(dev_lock_info, "swap_delta_mib", 0.0) or 0.0), 2)
                lock_swap_dict = {"swap_delta_mib": outer_swap}
            receipt["lock_swap_window"] = lock_swap_dict
            if outer_swap > 0.0:
                for pkg_rec in receipt.get("packages") or ():
                    if not isinstance(pkg_rec, dict):
                        continue
                    pkg_swap = round(float(pkg_rec.get("swap_delta_mib") or 0.0), 2)
                    merged_swap = round(max(pkg_swap, outer_swap), 2)
                    pkg_rec["swap_delta_mib"] = merged_swap
                    pkg_rec["swap_ok"] = merged_swap <= 0.0

        md = _dev_loop.render_dev_loop_markdown(receipt)
        if json_out is not None:
            out_p = Path(json_out).expanduser()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if markdown_out is not None:
            md_p = Path(markdown_out).expanduser()
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(md, encoding="utf-8")
        print(md)
        verdict = str(receipt.get("verdict") or "PASS").upper()
        is_fail = verdict in ("KILL", "FAIL")
        return 0 if (args.advisory_gates or not is_fail) else 1

    if plan["profile"] == "showcase":
        import bench_lib.showcase as _showcase

        sc_lock_info: SwapWindowInfo | None = None
        lock_ctx = (
            _outer_gpu_lock(
                args.lock_path,
                min_free_mem_gib=args.min_free_mem_gib,
                use_queue=use_queue,
                est_sec=600.0,
            )
            if plan.get("needs_gpu", True)
            else _null_ctx()
        )
        try:
            with lock_ctx as sc_lock_info:
                if use_queue and plan.get("needs_gpu", True) and not args.allow_contended:
                    post_q = check_system_quiescence()
                    if post_q:
                        print(f"QUIESCENCE WARNING ({len(post_q)} active contenders after queue grant):", file=sys.stderr)
                        for line in post_q:
                            print(f"  {line}", file=sys.stderr)
                        print("Aborting: re-run when quiet, pass --only-cpu, or pass --allow-contended.", file=sys.stderr)
                        return 2
                report = _showcase.run_showcase(
                    workloads=plan["workloads"],
                    packages=plan["showcase_packages"],
                    dry_run=False,
                    smoke=bool(getattr(args, "smoke", False)),
                    stock_mlx_only=bool(plan.get("stock_mlx_only", False)),
                    refresh_stock_baseline=bool(plan.get("refresh_stock_baseline", False)),
                    cache_dir=args.cache_dir,
                    fast_python=str(args.python),
                    public_python=eff_public_python,
                    pplx_mlx_path=args.pplx_mlx_path,
                    compare_path=args.compare or None,
                    advisory_gates=bool(args.advisory_gates),
                    use_queue=use_queue,
                    gpu_lock_path=args.lock_path,
                    timeout_sec=float(args.timeout_sec),
                    etl_batch_sizes=plan.get("etl_batch_sizes"),
                )
        except InsufficientUmaHeadroomError as exc:
            print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
            return 2

        if report.get("swap_window") is None and sc_lock_info is not None:
            if isinstance(sc_lock_info, Mapping):
                report["swap_window"] = dict(sc_lock_info)
            else:
                report["swap_window"] = {
                    "swap_delta_mib": round(
                        float(getattr(sc_lock_info, "swap_delta_mib", 0.0) or 0.0), 2
                    )
                }

        md = _showcase.render_showcase_markdown(report)
        if json_out is not None:
            out_p = Path(json_out).expanduser()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if markdown_out is not None:
            md_p = Path(markdown_out).expanduser()
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(md if md.endswith("\n") else (md + "\n"), encoding="utf-8")
        if svg_out is not None:
            svg_p = Path(svg_out).expanduser()
            svg_p.parent.mkdir(parents=True, exist_ok=True)
            svg_p.write_text(_showcase.render_showcase_pareto_svg(report), encoding="utf-8")
        print(md)
        gate_summary = report.get("gate_summary")
        if not isinstance(gate_summary, Mapping):
            gate_summary = _showcase.evaluate_showcase_gates(
                report, advisory=bool(args.advisory_gates)
            )
        passed = bool(gate_summary.get("passed", True))
        return 0 if (args.advisory_gates or passed) else 1

    baseline_doc: dict[str, Any] | None = None
    baseline_by_key: dict[tuple[str, int, str, Any, Any], dict[str, Any]] = {}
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
    if plan.get("stock_mlx_baseline") and not eff_public_python:
        print(
            "[stock-mlx] Note: running stock MLX HF baselines with current Python; "
            "pass --public-python <venv/bin/python> or set FAST_SILICON_PUBLIC_PYTHON if mlx-lm/mlx-vlm/mlx-embeddings live in a separate venv.",
            file=sys.stderr,
            flush=True,
        )
    lock_info: SwapWindowInfo | None = None
    if plan["needs_gpu"]:
        lock_ctx = _outer_gpu_lock(
            args.lock_path,
            min_free_mem_gib=args.min_free_mem_gib,
            use_queue=use_queue,
        )
        try:
            with lock_ctx as lock_info, strict.pressure.window(run is not None) as pressure_window:
                if use_queue and not args.allow_contended:
                    post_q = check_system_quiescence()
                    if post_q:
                        print(f"QUIESCENCE WARNING ({len(post_q)} active contenders after queue grant):", file=sys.stderr)
                        for line in post_q:
                            print(f"  {line}", file=sys.stderr)
                        print("Aborting: re-run when quiet, pass --only-cpu, or pass --allow-contended.", file=sys.stderr)
                        return 2
                default_extras = _PACKAGE_DEFAULT_EXTRA_FLAGS.get(plan["manifest_profile"], {})
                cooldown = max(0.0, float(args.cooldown_sec))
                pkgs = plan["outcome_packages"]
                q4_ran_cat6 = False
                q4_gdn_planned = (
                    "gdn" in (plan.get("qwen4_rung2_suites") or ())
                    and _QWEN4_RUNG2_MANIFEST.is_file()
                )
                baseline_has_pub_q4_cat6 = bool(
                    baseline_doc is not None
                    and any(
                        isinstance(r, Mapping)
                        and r.get("package") == "public-qwen4"
                        and r.get("category") == 6
                        and r.get("status") == "ok"
                        for r in baseline_doc.get("results", ())
                    )
                )
                q4_paired_with_public = (
                    "public-qwen4" in pkgs
                    or bool(plan.get("include_public_baselines"))
                    or baseline_has_pub_q4_cat6
                )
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
                            # Avoid running 8K/16K NoLiMa+MQAR twice on fast-qwen4 (Cat 6 AND Rung-2 gdn).
                            # Keep Cat 6 when paired with public-qwen4 (--vs-stock-mlx, --include-public-baselines,
                            # or offline --compare stock.json) so stock_mlx_comparisons matches Cat 6;
                            # otherwise let Rung-2 `gdn` own it (captures QSA telemetry + 512 controls).
                            if not (pkg == "fast-qwen4" and q4_gdn_planned and not q4_paired_with_public):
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
                        host_mem_gb=eff_host_mem,
                    )
                    if pkg == "fast-qwen4" and _requests_category_6(ef):
                        cat6_recs = [r for r in recs if isinstance(r, Mapping) and r.get("category") == 6]
                        if cat6_recs:
                            if any(r.get("status") == "ok" for r in cat6_recs):
                                q4_ran_cat6 = True
                        elif recs and not any(
                            isinstance(r, Mapping) and r.get("status") != "ok" for r in recs
                        ):
                            q4_ran_cat6 = True
                    results.extend(recs)
                    if run and run.stopped:
                        break
                    _log_live(recs)

                # Standalone GenRM leg: skip when fast-decision-models already ran genrm (default --backend all or genrm).
                requested_backend = _requested_decision_backend(args.extra_args or "")
                already_ran_genrm = (
                    "fast-decision-models" in pkgs
                    and requested_backend in (None, "all", "genrm")
                )
                if plan.get("include_genrm") and not already_ran_genrm and not (run and run.stopped):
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
                    genrm_flags = _merge_extra_flags(args.extra_args or "", " ".join(genrm_parts))
                    genrm_recs = _run_outcome_package_subprocess(
                        pkg_name="fast-decision-models",
                        slice_flag=plan["slice_flag"],
                        manifest_path=manifest_path,
                        extra_flags=genrm_flags,
                        args=args,
                        host_mem_gb=eff_host_mem,
                        expand_public_baselines=False,
                    )
                    results.extend(genrm_recs)
                    _log_live(genrm_recs)

                # Qwen4 Rung-2 special suites (mtp, gdn 8K/16K NoLiMa+MQAR, cot) from configs/qwen4-rung2-inputs.json.
                # Each suite runs in its own isolated subprocess so 35B `mtp` stays swap-free on <36 GB hosts.
                if plan.get("qwen4_rung2_suites") and _QWEN4_RUNG2_MANIFEST.is_file():
                    for q4_suite in plan["qwen4_rung2_suites"]:
                        if run and run.stopped:
                            break
                        if run and q4_suite in run.non_comparable:
                            continue
                        if q4_suite == "gdn" and q4_ran_cat6:
                            continue  # Cat 6 8K/16K NoLiMa+MQAR already ran on fast-qwen4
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
                            slice_flag=plan["slice_flag"] if run else "default",
                            manifest_path=manifest_path,
                            extra_flags=q4_flags,
                            args=args,
                            host_mem_gb=eff_host_mem,
                            expand_public_baselines=False,
                        )
                        results.extend(q4_recs)
                        _log_live(q4_recs)

                if plan["include_qwen4_gate"] and _QWEN4_GATE_SCRIPT.exists() and not (run and run.stopped):
                    if run:
                        run.begin_extra(strict.GATE)
                    print("[extra] Running fast-qwen4 hardware gate...", file=sys.stderr, flush=True)
                    extra_suites.append(
                        _run_extra_script_leg(
                            "qwen4-hw-gate",
                            strict.gate_command(args.python, _QWEN4_GATE_SCRIPT, run),
                            timeout_sec=int(args.timeout_sec),
                        )
                    )

                    if run:
                        run.end_extra(extra_suites[-1])

                if plan["capability_suites"] and _CAPABILITIES_SCRIPT.exists() and not (run and run.stopped):
                    suites_arg = ",".join(plan["capability_suites"])
                    if run:
                        run.begin_extra(f"capabilities:{suites_arg}")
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
                    if run:
                        run.end_extra(extra_suites[-1])
        except InsufficientUmaHeadroomError as exc:
            print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
            return 2

    total_wall = time.perf_counter() - t_all0
    quiescence_end = check_system_quiescence()

    if run:
        return run.finish({
            "pressure_window": pressure_window,
            "profile": plan["profile"], "dataset_lock_sha256": lock_sha,
            "gauntlet_manifest_sha256": plan["manifest_sha256"],
            "quiescence_warnings_start": quiescence, "quiescence_warnings_end": quiescence_end,
            "lock_swap_window": dict(lock_info) if isinstance(lock_info, Mapping) else None,
            "results": results, "extra_suites": extra_suites,
        })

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
    if json_out is not None:
        out_p = Path(json_out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if markdown_out is not None:
        md_p = Path(markdown_out).expanduser()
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
