"""Tri-Modal `<60 s` Inner-Loop Benchmark & Parity Gate (`scripts/bench_lib/dev_loop.py`).

Zero top-level MLX imports: safe to import on CPU-only hosts, in `--dry-run`, and from
`scripts/benchmark_hardest.py --dev-loop` / `make bench-dev PKG=<pkg>`.

Empirical policies wired from Wave 1.0 Stage-0 (`1D`) probe receipt:
  1. Isolation (`resolve_isolation_mode`): `fast-gemma4` & `fast-qwen3` (<=4B LLMs),
     encoders, OCR, and decision models run single-load (`Layer A -> mx.clear_cache() ->
     Layer B -> mx.clear_cache() -> Layer C`, target `<60 s`). Large models
     (`fast-qwen4`, `fast-gpt-oss`) run in isolated subprocesses per layer when
     `host_mem_gb < 36.0` (target `<120 s`), avoiding the 24 GB M5 `+1,055.8 MiB` swap KILL.
  2. Exchangeability (`aGRAPA` + `BB-EDGE` Holm): Gating runs MUST use stratified-random
     exchangeable item ordering (`gating=True, fwer_guarantee=True`). Disagreement-first
     ordering (`--triage-order disagreement`) is strictly diagnostic triage only
     (`gating=False, triage_only=True, fwer_guarantee=False`).
  3. Calibrated Stage-1 Layer-A KL tracks (`kernel_parity`, `quantization`, `auto`).
  4. Offline stock diffing via `bench_lib.stock_cache.lookup_stock_baseline` (zero redundant
     stock MLX GPU execution).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (str(_SCRIPTS_DIR), str(_FAST_SHARED_SRC)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from fast_shared.bench import (
    FourBucketMemoryProbe,
    gpu_validation_lock,
    read_host_swap_used_mib,
)
from fast_shared.hw_check import (
    default_roofline_ceilings,
    host_phys_memory_gib,
)
from fast_shared.outcome_eval.metrics import (
    DEFAULT_AGRAPA_ALPHA,
    DEFAULT_LOSSLESS_TOLERANCE,
    MIN_SEQUENTIAL_POOL_SIZE,
    PairedBettingEProcess,
    bb_edge_holm_gate,
    compute_clustered_paired_se,
    compute_paired_se,
)
from fast_shared.outcome_eval.parity import (
    compute_embedding_parity,
    compute_per_file_kl,
    compute_shared_prefix_hit_rate,
)

if __package__:
    from .registry import PACKAGE_SPECS, SPEC_BY_NAME, STOCK_MLX_FOR_FAST_PACKAGE
    from .stock_cache import StockCacheKey, lookup_stock_baseline
else:
    from bench_lib.registry import PACKAGE_SPECS, SPEC_BY_NAME, STOCK_MLX_FOR_FAST_PACKAGE
    from bench_lib.stock_cache import StockCacheKey, lookup_stock_baseline

DEFAULT_LOCK_PATH: Path = _REPO_ROOT / "configs" / "dev_loop_canaries.lock.json"
DEFAULT_REF_DIR: Path = _REPO_ROOT / "artifacts" / "dev_loop_refs"

SUPPORTED_DEV_LOOP_PACKAGES: tuple[str, ...] = tuple(spec.name for spec in PACKAGE_SPECS)
DEV_LOOP_LLM_PACKAGES: frozenset[str] = frozenset(
    {"fast-gemma4", "fast-qwen3", "fast-qwen4", "fast-gpt-oss"}
)
DEV_LOOP_ENCODER_PACKAGES: frozenset[str] = frozenset(
    {"fast-bge-small", "fast-embeddinggemma-2", "fast-pplx"}
)
DEV_LOOP_OCR_PACKAGES: frozenset[str] = frozenset({"fast-ocr"})
DEV_LOOP_DECISION_PACKAGES: frozenset[str] = frozenset({"fast-decision-models"})
DEV_LOOP_LARGE_MODEL_PACKAGES: frozenset[str] = frozenset({"fast-qwen4", "fast-gpt-oss"})

LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB: float = 36.0
TARGET_BUDGET_SEC: dict[str, float] = {
    "single": 60.0,
    "isolated": 120.0,
}

VALID_LAYERS: tuple[str, ...] = ("A", "B", "C")
VALID_TRACKS: tuple[str, ...] = ("kernel_parity", "quantization", "auto")
VALID_ISOLATION_MODES: tuple[str, ...] = ("auto", "single", "isolated")
VALID_TRIAGE_ORDERS: tuple[str, ...] = ("exchangeable", "disagreement")


@dataclass(frozen=True)
class KLGateThresholds:
    """Calibrated Stage-1 Layer-A logit-KL and embedding cosine parity thresholds."""

    track: str
    tau_warn: float
    tau_kill: float
    p95_kl_kill: float
    min_top1: float
    emb_min_cos_warn: float
    emb_min_cos_kill: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LAYER_A_TRACK_THRESHOLDS: dict[str, KLGateThresholds] = {
    "kernel_parity": KLGateThresholds(
        track="kernel_parity",
        tau_warn=0.002,
        tau_kill=0.010,
        p95_kl_kill=0.025,
        min_top1=0.98,
        emb_min_cos_warn=0.9995,
        emb_min_cos_kill=0.995,
    ),
    "quantization": KLGateThresholds(
        track="quantization",
        tau_warn=0.020,
        tau_kill=0.050,
        p95_kl_kill=0.150,
        min_top1=0.93,
        emb_min_cos_warn=0.995,
        emb_min_cos_kill=0.980,
    ),
    "auto": KLGateThresholds(
        track="auto",
        tau_warn=0.005,
        tau_kill=0.035,
        p95_kl_kill=0.100,
        min_top1=0.95,
        emb_min_cos_warn=0.998,
        emb_min_cos_kill=0.990,
    ),
}


@dataclass(frozen=True)
class BlockLockGeometry:
    """Immutable fixed BlockLock geometry for one shape in the Layer-B 5-shape matrix."""

    shape_id: str
    batch_size: int
    requested_batch_size: int
    prompt_tokens: int
    gen_tokens: int
    shared_prefix_tokens: int = 0
    long_fraction: float = 0.0
    long_tokens: int = 0
    short_tokens: int = 0
    kv_block_size: int = 16
    structured_nested_json: bool = False
    regime: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Lock Loading, Isolation Resolution & Lightweight Host Helpers (Zero MLX)
# ---------------------------------------------------------------------------


def load_dev_loop_lock(lock_path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load `configs/dev_loop_canaries.lock.json` and return `(parsed_dict, sha256_hex)`."""
    path = Path(lock_path).expanduser().resolve() if lock_path is not None else DEFAULT_LOCK_PATH
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in dev-loop lockfile {path}")
    return doc, hashlib.sha256(raw).hexdigest()


def resolve_isolation_mode(
    pkg: str,
    host_mem_gb: float,
    requested: str = "auto",
) -> str:
    """Resolve `'single'` vs `'isolated'` execution mode from Stage-0 1D empirical policy.

    - Explicit `'single'` or `'isolated'` requests are validated and returned verbatim.
    - `'auto'`: returns `'isolated'` for large models (`fast-qwen4`, `fast-gpt-oss`) when
      `host_mem_gb < 36.0` (avoiding Base M5 24 GB `+1,055.8 MiB` swap KILL), and `'single'`
      for `<=4B` LLMs (`fast-gemma4`, `fast-qwen3`), encoders, OCR, decision models, or
      any model on `>=36.0 GB` hosts.
    """
    req = str(requested).strip().lower()
    if req not in VALID_ISOLATION_MODES:
        raise ValueError(
            f"Unsupported isolation mode {requested!r}; expected one of {VALID_ISOLATION_MODES}"
        )
    if req != "auto":
        return req
    mem = float(host_mem_gb)
    if not math.isfinite(mem) or mem <= 0.0:
        raise ValueError(f"host_mem_gb must be finite and > 0, got {host_mem_gb!r}")
    if str(pkg).strip() in DEV_LOOP_LARGE_MODEL_PACKAGES and mem < LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB:
        return "isolated"
    return "single"


def resolve_budget_sec(isolation_mode: str) -> float:
    """Return target wall-clock budget in seconds (`60s` single-load, `120s` isolated)."""
    mode = str(isolation_mode).strip().lower()
    if mode not in TARGET_BUDGET_SEC:
        raise ValueError(f"Unknown resolved isolation_mode {isolation_mode!r}")
    return TARGET_BUDGET_SEC[mode]


def _lightweight_host_info(host_mem_gb: float | None = None) -> dict[str, Any]:
    """Build lightweight CPU-only host summary without importing MLX."""
    mem_gb = float(host_mem_gb) if host_mem_gb is not None else float(host_phys_memory_gib(default=24.0))
    brand = platform.processor() or "Apple Silicon"
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                brand = proc.stdout.strip()
        except Exception:
            pass
    hw_stub = {
        "brand": brand,
        "mem_gb": int(round(mem_gb)),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    gpu_tf, dram_gbs = default_roofline_ceilings(hw_stub)
    return {
        "brand": brand,
        "mem_gb": round(mem_gb, 2),
        "system": platform.system(),
        "machine": platform.machine(),
        "empirical_gpu_tf": round(float(gpu_tf), 2),
        "empirical_dram_gbs": round(float(dram_gbs), 1),
    }


def _clear_mlx_cache() -> None:
    """Lazily clear MLX Metal allocator cache when MLX is loaded."""
    if "mlx.core" not in sys.modules:
        return
    import mlx.core as mx  # noqa: PLC0415

    if callable(getattr(mx, "clear_cache", None)):
        mx.clear_cache()


def measure_peak_memory(
    probe: FourBucketMemoryProbe | None = None,
    *,
    model_directories: Sequence[str | Path] | None = None,
    include_mlx: bool = False,
) -> dict[str, Any]:
    """Capture 4-bucket macOS unified-memory peak GB and host swap telemetry.

    Zero MLX imports when `include_mlx=False` (CPU tests and `--dry-run`).
    """
    eff_probe = probe if probe is not None else FourBucketMemoryProbe(
        model_directories=model_directories,
        evict_baseline=False,
    )
    snap = eff_probe.snapshot(evict_mapped=False)
    fp = snap.get("phys_footprint") or {}
    vm = snap.get("task_vm_info") or {}
    mapped = snap.get("mapped_files") or {}
    daemons = snap.get("ane_daemons") or {}

    out: dict[str, Any] = {
        "phys_footprint_gb": round(float(fp.get("phys_footprint_bytes", 0)) / 1e9, 4),
        "peak_footprint_gb": float(snap.get("peak_footprint_gb", 0.0)),
        "neural_nofootprint_gb": round(
            max(0.0, float(vm.get("ledger_tag_neural_nofootprint_bytes", 0))) / 1e9, 4
        ),
        "model_mapped_gb": round(float(mapped.get("model_bytes", 0)) / 1e9, 4),
        "ane_daemon_delta_gb": round(float(daemons.get("total_footprint_delta_bytes", 0)) / 1e9, 4),
        "combined_with_model_mapped_gb": float(snap.get("combined_with_model_mapped_gb", 0.0)),
        "peak_combined_with_model_mapped_gb": float(snap.get("peak_combined_with_model_mapped_gb", 0.0)),
        "swap_used_mib": round(float(read_host_swap_used_mib()), 2),
    }
    if include_mlx:
        try:
            import mlx.core as mx  # noqa: PLC0415

            out["mlx_active_gb"] = round(float(mx.get_active_memory()) / 1e9, 4)
            out["mlx_cache_gb"] = round(float(mx.get_cache_memory()) / 1e9, 4)
            out["mlx_peak_gb"] = round(float(mx.get_peak_memory()) / 1e9, 4)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Layer A: Logit-KL & Embedding Parity Gate (Pure NumPy + Live Adapters)
# ---------------------------------------------------------------------------


def resolve_kl_thresholds(
    track: str = "kernel_parity",
    *,
    lock_doc: Mapping[str, Any] | None = None,
) -> KLGateThresholds:
    """Resolve calibrated Stage-1 Layer-A thresholds for `track`."""
    key = str(track).strip().lower()
    if key not in LAYER_A_TRACK_THRESHOLDS:
        raise ValueError(f"Unsupported KL track {track!r}; expected one of {VALID_TRACKS}")
    base = LAYER_A_TRACK_THRESHOLDS[key]
    if lock_doc and isinstance(lock_doc.get("layer_a_kl_thresholds"), Mapping):
        raw = lock_doc["layer_a_kl_thresholds"].get(key)
        if isinstance(raw, Mapping):
            return KLGateThresholds(
                track=key,
                tau_warn=float(raw.get("tau_warn", base.tau_warn)),
                tau_kill=float(raw.get("tau_kill", base.tau_kill)),
                p95_kl_kill=float(raw.get("p95_kl_kill", base.p95_kl_kill)),
                min_top1=float(raw.get("min_top1", base.min_top1)),
                emb_min_cos_warn=float(raw.get("emb_min_cos_warn", base.emb_min_cos_warn)),
                emb_min_cos_kill=float(raw.get("emb_min_cos_kill", base.emb_min_cos_kill)),
            )
    return base


def expand_tasa_prefix(entry: Mapping[str, Any]) -> tuple[str | None, str]:
    """Expand a pinned TASA prefix entry into `(shared_prefix, prompt_text)`.

    Deterministically expands `long_needle_8k` templates to `target_tokens` (~4 chars/token)
    with the needle embedded at `needle_position_fraction` and zero external I/O.
    """
    shared = entry.get("shared_prefix")
    shared_str = str(shared) if shared else None
    domain = str(entry.get("domain", ""))
    if domain == "long_needle_8k" and entry.get("filler_block") and entry.get("needle"):
        target_toks = max(512, int(entry.get("target_tokens", 8192)))
        filler = str(entry["filler_block"]).strip()
        needle = str(entry["needle"]).strip()
        question = str(entry.get("question") or entry.get("prompt") or "").strip()
        pos_frac = min(0.95, max(0.05, float(entry.get("needle_position_fraction", 0.5))))

        # Approximate 4 characters per token, reserving budget for needle + question.
        target_chars = max(1024, target_toks * 4 - len(needle) - len(question) - 64)
        unit = filler + "\n"
        n_blocks = max(2, target_chars // max(1, len(unit)))
        n_before = max(1, min(n_blocks - 1, int(round(n_blocks * pos_frac))))
        n_after = max(1, n_blocks - n_before)
        lines: list[str] = [f"[{i:04d}] {filler}" for i in range(n_before)]
        lines.append(f"[NEEDLE] {needle}")
        lines.extend(f"[{i:04d}] {filler}" for i in range(n_before, n_before + n_after))
        lines.append(question)
        return shared_str, "\n".join(lines)
    return shared_str, str(entry.get("prompt", ""))


def exclude_shared_prefix_logits(
    logits_ref: Sequence[np.ndarray] | np.ndarray,
    logits_cand: Sequence[np.ndarray] | np.ndarray,
    *,
    token_seqs: Sequence[Sequence[int]] | None = None,
    lcp_tokens: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Exclude shared-prefix token positions (or pure shared-prefix rows) before computing KL.

    Supports two input shapes:
      1. Multi-position teacher-forced logits: `3D ndarray (N, S, V)` or sequence of
         `2D (S_i, V)` arrays. Slices `[lcp:]` from every sequence (preserving `[-1:]` when
         `S_i <= lcp`) so shared-prefix token positions are never double-counted in KL.
      2. First-token next-step logits: `2D ndarray (N, V)` or sequence of `1D (V,)` vectors
         from `first_token_logits(...)`. Computes LCP across `token_seqs` when provided,
         reports excluded shared-prefix token counts, and drops any pure shared-prefix-only
         rows (`len(seq) <= lcp`) whenever suffix-bearing rows exist.
    """
    prefix_stats: dict[str, float] = {"lcp_tokens": 0.0, "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    eff_lcp = 0
    if token_seqs is not None and len(token_seqs) >= 2:
        prefix_stats = compute_shared_prefix_hit_rate(token_seqs, [len(s) for s in token_seqs])
        eff_lcp = int(prefix_stats["lcp_tokens"])
    if lcp_tokens is not None:
        eff_lcp = max(0, int(lcp_tokens))
        prefix_stats["lcp_tokens"] = float(eff_lcp)

    is_multi_pos = False
    if isinstance(logits_ref, np.ndarray):
        is_multi_pos = logits_ref.ndim == 3
    elif isinstance(logits_ref, Sequence) and len(logits_ref) > 0:
        first = np.asarray(logits_ref[0])
        is_multi_pos = first.ndim == 2

    if is_multi_pos:
        ref_seqs = [np.asarray(logits_ref[i], dtype=np.float64) for i in range(len(logits_ref))]
        cand_seqs = [np.asarray(logits_cand[i], dtype=np.float64) for i in range(len(logits_cand))]
        if len(ref_seqs) != len(cand_seqs) or not ref_seqs:
            raise ValueError("logits_ref and logits_cand must be non-empty and equal length")

        kept_ref: list[np.ndarray] = []
        kept_cand: list[np.ndarray] = []
        excluded_positions = 0
        kept_positions = 0
        for r_seq, c_seq in zip(ref_seqs, cand_seqs):
            if r_seq.shape != c_seq.shape or r_seq.ndim != 2:
                raise ValueError(f"Expected matching 2D (S, V) logit sequences, got {r_seq.shape} vs {c_seq.shape}")
            s_len = int(r_seq.shape[0])
            cut = min(eff_lcp, max(0, s_len - 1))
            excluded_positions += cut
            r_tail = r_seq[cut:]
            c_tail = c_seq[cut:]
            kept_positions += int(r_tail.shape[0])
            for pos in range(r_tail.shape[0]):
                kept_ref.append(r_tail[pos])
                kept_cand.append(c_tail[pos])
        meta = {
            "mode": "per_position_slice",
            "lcp_tokens": eff_lcp,
            "excluded_shared_prefix_tokens": excluded_positions,
            "kept_positions": kept_positions,
            "excluded_row_indices": [],
            "prefix_hit_rate": float(prefix_stats.get("prefix_hit_rate", 0.0)),
        }
        return kept_ref, kept_cand, meta

    ref_arr = np.asarray(logits_ref, dtype=np.float64)
    cand_arr = np.asarray(logits_cand, dtype=np.float64)
    if ref_arr.ndim == 1:
        ref_arr = ref_arr[None, :]
        cand_arr = cand_arr[None, :]
    if ref_arr.ndim != 2 or cand_arr.ndim != 2 or ref_arr.shape != cand_arr.shape or ref_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty matching 2D logit arrays, got {ref_arr.shape} vs {cand_arr.shape}")

    n_rows = int(ref_arr.shape[0])
    excluded_rows: list[int] = []
    kept_indices = list(range(n_rows))
    if token_seqs is not None and len(token_seqs) == n_rows and eff_lcp > 0:
        suffix_rows = [i for i, seq in enumerate(token_seqs) if len(seq) > eff_lcp]
        if suffix_rows and len(suffix_rows) < n_rows:
            excluded_rows = [i for i in range(n_rows) if i not in set(suffix_rows)]
            kept_indices = suffix_rows

    kept_ref = [ref_arr[i] for i in kept_indices]
    kept_cand = [cand_arr[i] for i in kept_indices]
    meta = {
        "mode": "first_token_post_prefix",
        "lcp_tokens": eff_lcp,
        "excluded_shared_prefix_tokens": eff_lcp * len(kept_indices),
        "kept_rows": len(kept_indices),
        "excluded_row_indices": excluded_rows,
        "prefix_hit_rate": float(prefix_stats.get("prefix_hit_rate", 0.0)),
    }
    return kept_ref, kept_cand, meta


def evaluate_layer_a_kl_gate(
    logits_ref: Sequence[np.ndarray] | np.ndarray,
    logits_cand: Sequence[np.ndarray] | np.ndarray,
    *,
    track: str = "kernel_parity",
    token_seqs: Sequence[Sequence[int]] | None = None,
    lcp_tokens: int | None = None,
    lock_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Layer-A logit-KL parity against calibrated `1D` track thresholds.

    Returns structured verdict (`PASS` | `WARN` | `KILL`), KL metrics, and shared-prefix
    exclusion telemetry.
    """
    thr = resolve_kl_thresholds(track, lock_doc=lock_doc)
    ref_kept, cand_kept, excl_meta = exclude_shared_prefix_logits(
        logits_ref,
        logits_cand,
        token_seqs=token_seqs,
        lcp_tokens=lcp_tokens,
    )
    metrics = compute_per_file_kl(ref_kept, cand_kept)
    mean_kl = float(metrics["mean_kl"])
    p95_kl = float(metrics["p95_kl"])
    top1 = float(metrics["top1_agreement"])

    kill_reasons: list[str] = []
    warn_reasons: list[str] = []
    if mean_kl > thr.tau_kill:
        kill_reasons.append(f"mean_kl={mean_kl:.6f} > tau_kill={thr.tau_kill:.6f} ({thr.track})")
    if p95_kl > thr.p95_kl_kill:
        kill_reasons.append(f"p95_kl={p95_kl:.6f} > p95_kl_kill={thr.p95_kl_kill:.6f} ({thr.track})")
    if top1 < thr.min_top1:
        kill_reasons.append(f"top1_agreement={top1:.4f} < min_top1={thr.min_top1:.4f} ({thr.track})")

    if not kill_reasons and mean_kl > thr.tau_warn:
        warn_reasons.append(f"mean_kl={mean_kl:.6f} > tau_warn={thr.tau_warn:.6f} ({thr.track})")

    if kill_reasons:
        verdict = "KILL"
        reasons = kill_reasons
    elif warn_reasons:
        verdict = "WARN"
        reasons = warn_reasons
    else:
        verdict = "PASS"
        reasons = [
            f"mean_kl={mean_kl:.6f} <= tau_warn={thr.tau_warn:.6f}, "
            f"p95_kl={p95_kl:.6f} <= {thr.p95_kl_kill:.6f}, "
            f"top1={top1:.4f} >= {thr.min_top1:.4f}"
        ]

    return {
        "layer": "A",
        "mode": "first_token_logits_kl",
        "verdict": verdict,
        "track": thr.track,
        "thresholds": thr.to_dict(),
        "metrics": metrics,
        "shared_prefix_exclusion": excl_meta,
        "reasons": reasons,
    }


def evaluate_layer_a_embedding_gate(
    ref_vecs: Sequence[Sequence[float]] | np.ndarray,
    cand_vecs: Sequence[Sequence[float]] | np.ndarray,
    *,
    track: str = "kernel_parity",
    lock_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Layer-A cosine similarity parity for encoder/decision packages."""
    thr = resolve_kl_thresholds(track, lock_doc=lock_doc)
    metrics = compute_embedding_parity(ref_vecs, cand_vecs)
    min_cos = float(metrics["min_cos"])
    mean_cos = float(metrics["mean_cos"])

    if min_cos < thr.emb_min_cos_kill or mean_cos < thr.emb_min_cos_kill:
        verdict = "KILL"
        reasons = [
            f"embedding cos parity below kill floor {thr.emb_min_cos_kill:.4f}: "
            f"mean_cos={mean_cos:.6f}, min_cos={min_cos:.6f}"
        ]
    elif min_cos < thr.emb_min_cos_warn or mean_cos < thr.emb_min_cos_warn:
        verdict = "WARN"
        reasons = [
            f"embedding cos parity below warn floor {thr.emb_min_cos_warn:.4f}: "
            f"mean_cos={mean_cos:.6f}, min_cos={min_cos:.6f}"
        ]
    else:
        verdict = "PASS"
        reasons = [
            f"mean_cos={mean_cos:.6f}, min_cos={min_cos:.6f} >= {thr.emb_min_cos_warn:.4f}"
        ]

    return {
        "layer": "A",
        "mode": "embedding_parity",
        "verdict": verdict,
        "track": thr.track,
        "thresholds": thr.to_dict(),
        "metrics": metrics,
        "reasons": reasons,
    }


def _reference_artifact_path(ref_dir: Path, pkg: str, lock_sha: str) -> Path:
    safe_pkg = "".join(c if c.isalnum() or c in "._-" else "_" for c in pkg)
    return ref_dir / f"{safe_pkg}__{lock_sha[:12]}_layer_a_ref.npz"


def save_layer_a_reference(
    ref_dir: str | Path,
    pkg: str,
    lock_sha: str,
    array: np.ndarray,
    *,
    prompt_ids: Sequence[str],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Layer-A reference logits or embeddings to `.npz`."""
    dest_dir = Path(ref_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = _reference_artifact_path(dest_dir, pkg, lock_sha)
    meta_str = json.dumps(dict(metadata or {}), sort_keys=True, ensure_ascii=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".npz", dir=str(dest_dir))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            values=np.ascontiguousarray(array, dtype=np.float32),
            prompt_ids=np.asarray(list(prompt_ids), dtype=str),
            metadata_json=np.asarray(meta_str),
        )
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


def load_layer_a_reference(
    ref_dir: str | Path,
    pkg: str,
    lock_sha: str,
) -> tuple[np.ndarray, list[str], dict[str, Any], Path] | None:
    """Load saved Layer-A reference logits or embeddings when available."""
    dest = _reference_artifact_path(Path(ref_dir).expanduser().resolve(), pkg, lock_sha)
    if not dest.is_file():
        return None
    with np.load(dest, allow_pickle=False) as data:
        values = np.asarray(data["values"], dtype=np.float32)
        pids = [str(x) for x in data["prompt_ids"].tolist()]
        meta_raw = str(data["metadata_json"].item()) if "metadata_json" in data else "{}"
    meta = json.loads(meta_raw) if meta_raw else {}
    return values, pids, meta, dest


# ---------------------------------------------------------------------------
# Layer B: 5-Shape Batch Matrix with Fixed BlockLock Geometry & Roofline BW
# ---------------------------------------------------------------------------


def build_layer_b_matrix(
    pkg: str,
    *,
    host_mem_gb: float,
    long_ctx: int | None = None,
    lock_doc: Mapping[str, Any] | None = None,
) -> list[BlockLockGeometry]:
    """Construct the exact 5-shape fixed `BlockLock` matrix for `pkg` and `host_mem_gb`."""
    is_heavy = pkg in DEV_LOOP_LARGE_MODEL_PACKAGES
    is_encoder_or_small = pkg in DEV_LOOP_ENCODER_PACKAGES or pkg in DEV_LOOP_DECISION_PACKAGES
    low_ram = float(host_mem_gb) < LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB

    if is_heavy and low_ram:
        knee_bs = 8
        shared_eff_bs = 8
    elif is_encoder_or_small or (not is_heavy and not low_ram):
        knee_bs = 64
        shared_eff_bs = 32
    else:
        knee_bs = 32
        shared_eff_bs = 32

    eff_long_ctx = int(long_ctx) if long_ctx is not None else (8192 if low_ram else 16384)
    if pkg in ("fast-bge-small",):
        eff_long_ctx = min(eff_long_ctx, 512)
    elif pkg in ("fast-embeddinggemma-2",):
        eff_long_ctx = min(eff_long_ctx, 2048)

    shapes_by_id: dict[str, Mapping[str, Any]] = {}
    if lock_doc and isinstance(lock_doc.get("layer_b_shapes"), Sequence):
        for item in lock_doc["layer_b_shapes"]:
            if isinstance(item, Mapping) and item.get("shape_id"):
                shapes_by_id[str(item["shape_id"])] = item

    def _kv_blk(sid: str) -> int:
        return int(shapes_by_id.get(sid, {}).get("kv_block_size", 16))

    return [
        BlockLockGeometry(
            shape_id="b1_short_512_64",
            batch_size=1,
            requested_batch_size=1,
            prompt_tokens=512,
            gen_tokens=64,
            shared_prefix_tokens=0,
            long_fraction=0.0,
            long_tokens=512,
            short_tokens=512,
            kv_block_size=_kv_blk("b1_short_512_64"),
            structured_nested_json=False,
            regime="latency_bw_bound",
        ),
        BlockLockGeometry(
            shape_id="batch_knee",
            batch_size=knee_bs,
            requested_batch_size=knee_bs,
            prompt_tokens=512,
            gen_tokens=64,
            shared_prefix_tokens=0,
            long_fraction=0.0,
            long_tokens=512,
            short_tokens=512,
            kv_block_size=_kv_blk("batch_knee"),
            structured_nested_json=False,
            regime="throughput_batch_knee",
        ),
        BlockLockGeometry(
            shape_id="b32_shared_prefix_nested_json",
            batch_size=shared_eff_bs,
            requested_batch_size=32,
            prompt_tokens=768,
            gen_tokens=128,
            shared_prefix_tokens=512,
            long_fraction=0.0,
            long_tokens=768,
            short_tokens=768,
            kv_block_size=_kv_blk("b32_shared_prefix_nested_json"),
            structured_nested_json=True,
            regime="shared_prefix_grammar",
        ),
        BlockLockGeometry(
            shape_id="ragged_skew_10pct_2k_90pct_256",
            batch_size=min(20, 10 if (is_heavy and low_ram) else 20),
            requested_batch_size=20,
            prompt_tokens=435,
            gen_tokens=64,
            shared_prefix_tokens=0,
            long_fraction=0.10,
            long_tokens=2048,
            short_tokens=256,
            kv_block_size=_kv_blk("ragged_skew_10pct_2k_90pct_256"),
            structured_nested_json=False,
            regime="ragged_padding_skew",
        ),
        BlockLockGeometry(
            shape_id="b1_long_context_8k_16k",
            batch_size=1,
            requested_batch_size=1,
            prompt_tokens=eff_long_ctx,
            gen_tokens=64,
            shared_prefix_tokens=0,
            long_fraction=0.0,
            long_tokens=eff_long_ctx,
            short_tokens=eff_long_ctx,
            kv_block_size=_kv_blk("b1_long_context_8k_16k"),
            structured_nested_json=False,
            regime="long_context_kv_bound",
        ),
    ]


def compute_roofline_bw_pct(
    *,
    bytes_moved_per_step: float,
    steps_per_sec: float,
    dram_gbs: float,
) -> dict[str, float]:
    """Compute achieved DRAM bandwidth (GB/s) and Apple9/10 roofline utilization %."""
    achieved_gbs = (max(0.0, float(bytes_moved_per_step)) * max(0.0, float(steps_per_sec))) / 1e9
    ceiling = float(dram_gbs)
    pct = (100.0 * achieved_gbs / ceiling) if ceiling > 0.0 else 0.0
    return {
        "achieved_bw_gbs": round(achieved_gbs, 3),
        "ceiling_dram_gbs": round(ceiling, 2),
        "roofline_bw_pct": round(pct, 2),
    }


def evaluate_layer_b_shape_gate(
    *,
    peak_combined_gb: float,
    swap_delta_mib: float,
    host_mem_gb: float,
    max_swap_delta_mib: float = 0.0,
    max_mem_fraction: float = 0.80,
) -> dict[str, Any]:
    """Enforce per-shape `swap_delta_mib == 0` and 4-bucket peak GB headroom gates."""
    reasons: list[str] = []
    mem_cap_gb = round(float(host_mem_gb) * float(max_mem_fraction), 4)
    swap_ok = float(swap_delta_mib) <= float(max_swap_delta_mib) + 1e-9
    mem_ok = float(peak_combined_gb) <= mem_cap_gb + 1e-9
    if not swap_ok:
        reasons.append(
            f"swap_delta_mib={swap_delta_mib:.2f} > {max_swap_delta_mib:.2f} MiB (strict zero-swap gate violated)"
        )
    if not mem_ok:
        reasons.append(
            f"peak_combined_gb={peak_combined_gb:.3f} GB > {mem_cap_gb:.3f} GB ({int(max_mem_fraction * 100)}% cap)"
        )
    verdict = "PASS" if (swap_ok and mem_ok) else "KILL"
    return {
        "verdict": verdict,
        "swap_delta_mib": round(float(swap_delta_mib), 2),
        "swap_gate_pass": swap_ok,
        "peak_combined_gb": round(float(peak_combined_gb), 4),
        "mem_cap_gb": mem_cap_gb,
        "mem_gate_pass": mem_ok,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Layer C: Exchangeable Stratified MINCE Ordering, aGRAPA, BB-EDGE Holm, Stock Diff
# ---------------------------------------------------------------------------


def _stable_hash_rank(tag: str, key: str) -> str:
    return hashlib.sha256(f"{tag}:{key}".encode("utf-8")).hexdigest()


def build_stratified_exchangeable_order(
    item_ids: Sequence[str],
    strata: Sequence[str],
    *,
    seed: int = 20261209,
    target_n: int | None = None,
) -> list[int]:
    """Return an exchangeable stratified-random item ordering independent of scores.

    Guarantees:
      - Zero dependence on candidate/baseline scores or historical disagreement (preserves
        finite-population exchangeability required by `PairedBettingEProcess` / `aGRAPA`).
      - Proportional stratum coverage at every prefix via deterministic largest-remainder
        apportionment + seeded weighted interleaving across strata (cutting MAE 14%-65%!).
    """
    n_total = len(item_ids)
    if len(strata) != n_total:
        raise ValueError(f"strata length ({len(strata)}) must match item_ids length ({n_total})")
    if n_total == 0:
        return []

    eff_n = n_total if target_n is None else max(0, min(n_total, int(target_n)))
    if eff_n == 0:
        return []

    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, st in enumerate(strata):
        buckets[str(st)].append(idx)

    # Deterministically permute each stratum using SHA-256 independent of any score.
    stratum_names = sorted(buckets.keys())
    permuted: dict[str, list[int]] = {}
    for st in stratum_names:
        tag = f"devloop-exch-v1:{int(seed)}:{st}"
        idxs = buckets[st]
        idxs_sorted = sorted(idxs, key=lambda i: (_stable_hash_rank(tag, str(item_ids[i])), str(item_ids[i]), i))
        permuted[st] = idxs_sorted

    # Proportional quota apportionment (Hamilton / largest-remainder) for eff_n.
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for st in stratum_names:
        exact = float(len(permuted[st])) * float(eff_n) / float(n_total)
        q = min(len(permuted[st]), int(math.floor(exact)))
        quotas[st] = q
        allocated += q
        remainders.append((exact - q, st))
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    rem_need = eff_n - allocated
    for _, st in remainders:
        if rem_need <= 0:
            break
        if quotas[st] < len(permuted[st]):
            quotas[st] += 1
            rem_need -= 1

    # Seeded weighted draw without replacement across strata so prefixes stay balanced & exchangeable.
    rng = np.random.default_rng(int(seed))
    cursors = {st: 0 for st in stratum_names}
    active = [st for st in stratum_names if quotas[st] > 0]
    order: list[int] = []
    while active:
        rem_counts = np.asarray([quotas[st] - cursors[st] for st in active], dtype=np.float64)
        probs = rem_counts / float(np.sum(rem_counts))
        pick = int(rng.choice(len(active), p=probs))
        st = active[pick]
        order.append(permuted[st][cursors[st]])
        cursors[st] += 1
        if cursors[st] >= quotas[st]:
            active.pop(pick)
    return order


def build_disagreement_triage_order(
    item_ids: Sequence[str],
    disagreement_scores: Sequence[float],
    *,
    strata: Sequence[str] | None = None,
    seed: int = 20261209,
) -> list[int]:
    """Return non-exchangeable disagreement-first ordering for DIAGNOSTIC TRIAGE ONLY.

    WARNING: Never use for gating `aGRAPA` or FWER claims (Stage-0 1D showed 11.5%
    near-null false-kill on RewardBench-2 under disagreement-first ordering).
    """
    n_total = len(item_ids)
    if len(disagreement_scores) != n_total:
        raise ValueError(
            f"disagreement_scores length ({len(disagreement_scores)}) must match item_ids length ({n_total})"
        )
    if strata is not None and len(strata) != n_total:
        raise ValueError(f"strata length ({len(strata)}) must match item_ids length ({n_total})")
    tag = f"devloop-triage-disagree-v1:{int(seed)}"
    return sorted(
        range(n_total),
        key=lambda i: (-float(disagreement_scores[i]), _stable_hash_rank(tag, str(item_ids[i])), i),
    )


def evaluate_layer_c_suites(
    suite_results: Mapping[str, Mapping[str, Any]],
    *,
    tol: float = DEFAULT_LOSSLESS_TOLERANCE,
    alpha: float = DEFAULT_AGRAPA_ALPHA,
    triage_order: str = "exchangeable",
    seed: int = 20261209,
    suite_weights: Mapping[str, float] | None = None,
    early_stop: bool = True,
) -> dict[str, Any]:
    """Evaluate Layer-C graded canary suites with `aGRAPA`, `BB-EDGE` Holm, and Miller CR1 SE.

    - `triage_order="exchangeable"` (default): strictly gating (`gating=True, triage_only=False,
      fwer_guarantee=True`), consumes stratified-random exchangeable order into
      `PairedBettingEProcess` (`MIN_SEQUENTIAL_POOL_SIZE=64`) and aggregates kill e-values via
      `bb_edge_holm_gate`.
    - `triage_order="disagreement"`: strictly diagnostic non-gating triage (`gating=False,
      triage_only=True, fwer_guarantee=False, bb_edge_holm=None, verdict="TRIAGE_ONLY"`).
    """
    order_mode = str(triage_order).strip().lower()
    if order_mode not in VALID_TRIAGE_ORDERS:
        raise ValueError(
            f"Unsupported triage_order {triage_order!r}; expected one of {VALID_TRIAGE_ORDERS}"
        )
    is_gating = order_mode == "exchangeable"

    per_suite: dict[str, dict[str, Any]] = {}
    holm_e_kills: dict[str, float] = {}
    small_pool_kills: list[str] = []
    any_unresolved = False

    for suite_name, spec in suite_results.items():
        base = np.asarray(spec["baseline_scores"], dtype=np.float64).reshape(-1)
        cand = np.asarray(spec["candidate_scores"], dtype=np.float64).reshape(-1)
        if base.shape != cand.shape or base.size == 0:
            raise ValueError(f"Suite {suite_name!r}: expected non-empty matching 1D score arrays")
        n_total = int(base.size)
        item_ids = [str(x) for x in (spec.get("item_ids") or [f"{suite_name}_{i}" for i in range(n_total)])]
        strata = [str(x) for x in (spec.get("strata") or ["default"] * n_total)]
        cluster_ids = list(spec.get("cluster_ids")) if spec.get("cluster_ids") is not None else strata
        small_pool_flag = bool(spec.get("small_pool_full_eval", False))

        se_cluster = float(compute_clustered_paired_se(base, cand, cluster_ids=cluster_ids))
        paired_info = compute_paired_se(base, cand)
        delta_full = float(paired_info["delta_mean"])

        if n_total >= MIN_SEQUENTIAL_POOL_SIZE:
            if is_gating:
                order = build_stratified_exchangeable_order(item_ids, strata, seed=seed)
            else:
                disagree = spec.get("disagreement_scores")
                if disagree is None:
                    disagree = np.abs(cand - base).tolist()
                order = build_disagreement_triage_order(item_ids, disagree, strata=strata, seed=seed)

            proc = PairedBettingEProcess(
                tol=tol,
                alpha=alpha,
                pool_size=n_total,
                min_items=min(16, n_total),
            )
            for idx in order:
                proc.update_pair(float(base[idx]), float(cand[idx]))
                if early_stop and proc.is_stopped:
                    break
            ag_res = proc.result(n_total=n_total)
            ag_dict = ag_res.to_dict()
            # Keep finite JSON-safe e_kill for BB-EDGE Holm.
            e_kill_val = ag_res.e_kill if math.isfinite(ag_res.e_kill) else 1e12
            if is_gating:
                holm_e_kills[suite_name] = float(e_kill_val)
            # When aGRAPA finishes the full pool without stopping, resolve via full-pool
            # Miller CR1 95% non-inferiority CI (matching evaluate_promotion_gates lossless rule).
            resolved_verdict = ag_res.verdict
            if resolved_verdict == "UNRESOLVED":
                if (delta_full - 1.96 * se_cluster) >= -float(tol) - 1e-12:
                    resolved_verdict = "PASS"
                else:
                    any_unresolved = True
            suite_verdict = resolved_verdict if is_gating else f"TRIAGE_{ag_res.verdict}"
            per_suite[suite_name] = {
                "n_total": n_total,
                "sequential_eligible": True,
                "small_pool_full_eval": small_pool_flag,
                "order_mode": order_mode,
                "ordered_prefix_ids": [item_ids[i] for i in order[: min(8, len(order))]],
                "baseline_mean": round(float(np.mean(base)), 6),
                "candidate_mean": round(float(np.mean(cand)), 6),
                "delta_mean_full": round(delta_full, 6),
                "se_paired": round(float(paired_info["se_paired"]), 6),
                "se_clustered_cr1": round(se_cluster, 6),
                "n_clusters": len(set(cluster_ids)),
                "agrapa": ag_dict,
                "verdict": suite_verdict,
            }
        else:
            # Small pool (<64, e.g. MATH-500 N=50): full-pool paired evaluation + Miller CR1 SE.
            ci_hi = delta_full + 1.96 * se_cluster
            if ci_hi < -float(tol):
                sp_verdict = "KILL"
                small_pool_kills.append(suite_name)
            elif delta_full >= -float(tol):
                sp_verdict = "PASS"
            else:
                sp_verdict = "UNRESOLVED"
                any_unresolved = True
            per_suite[suite_name] = {
                "n_total": n_total,
                "sequential_eligible": False,
                "small_pool_full_eval": True,
                "order_mode": "full_pool_no_sequential",
                "baseline_mean": round(float(np.mean(base)), 6),
                "candidate_mean": round(float(np.mean(cand)), 6),
                "delta_mean_full": round(delta_full, 6),
                "se_paired": round(float(paired_info["se_paired"]), 6),
                "se_clustered_cr1": round(se_cluster, 6),
                "n_clusters": len(set(cluster_ids)),
                "agrapa": None,
                "verdict": sp_verdict if is_gating else f"TRIAGE_{sp_verdict}",
            }

    holm_result: dict[str, Any] | None = None
    if is_gating and holm_e_kills:
        eff_weights = (
            {k: float(suite_weights[k]) for k in holm_e_kills}
            if suite_weights is not None and all(k in suite_weights for k in holm_e_kills)
            else None
        )
        holm_result = bb_edge_holm_gate(holm_e_kills, alpha=alpha, weights=eff_weights)

    if not is_gating:
        verdict = "TRIAGE_ONLY"
        reasons = [
            "Non-exchangeable disagreement-first triage run: FWER/Type-I guarantees disabled "
            "(see Stage-0 1D RewardBench-2 11.5% near-null false-kill finding)."
        ]
    elif (holm_result is not None and holm_result["any_rejected"]) or small_pool_kills:
        verdict = "KILL"
        reasons = []
        if holm_result is not None and holm_result["rejected_suites"]:
            reasons.append(f"BB-EDGE e-Holm rejected regression suites: {holm_result['rejected_suites']}")
        if small_pool_kills:
            reasons.append(f"Small-pool full-eval regression suites: {small_pool_kills}")
    elif any_unresolved:
        verdict = "WARN"
        reasons = ["No regression rejected by BB-EDGE e-Holm, but one or more suites remained UNRESOLVED."]
    else:
        verdict = "PASS"
        reasons = ["All Layer-C suites passed exchangeable aGRAPA + BB-EDGE e-Holm FWER gate."]

    return {
        "layer": "C",
        "verdict": verdict,
        "triage_order": order_mode,
        "gating": is_gating,
        "triage_only": not is_gating,
        "fwer_guarantee": is_gating,
        "alpha": float(alpha),
        "tol": float(tol),
        "min_sequential_pool_size": MIN_SEQUENTIAL_POOL_SIZE,
        "bb_edge_holm": holm_result,
        "suites": per_suite,
        "reasons": reasons,
    }


def lookup_offline_stock_baseline(
    pkg: str,
    *,
    stock_cache_key: str | StockCacheKey | None = None,
    chip: str | None = None,
    repo_root: str | Path | None = None,
    local_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Look up cached stock MLX baseline offline via `bench_lib.stock_cache` (zero GPU work)."""
    stock_pkgs = STOCK_MLX_FOR_FAST_PACKAGE.get(pkg, ())
    primary_stock = stock_pkgs[0] if stock_pkgs else None
    if stock_cache_key is None or primary_stock is None:
        return None
    return lookup_stock_baseline(
        stock_cache_key,
        stock_pkg=primary_stock,
        chip=chip,
        refresh=False,
        repo_root=repo_root,
        local_cache_dir=local_cache_dir,
        committed_baselines_dir=committed_baselines_dir,
    )


def extract_stock_suite_scores(
    baseline_doc: Mapping[str, Any] | None,
    suite_name: str,
) -> list[float] | None:
    """Extract per-item effective scores for `suite_name` from a cached stock baseline entry."""
    if not isinstance(baseline_doc, Mapping):
        return None
    payload = baseline_doc.get("payload")
    if not isinstance(payload, Mapping):
        return None
    suites_map = payload.get("suites")
    if isinstance(suites_map, Mapping):
        entry = suites_map.get(suite_name)
        if isinstance(entry, Mapping) and isinstance(entry.get("per_item_effective_scores"), Sequence):
            return [float(x) for x in entry["per_item_effective_scores"]]
    records = payload.get("results")
    if isinstance(records, Sequence):
        for rec in records:
            if isinstance(rec, Mapping) and str(rec.get("benchmark", "")) == suite_name:
                scores = rec.get("per_item_effective_scores")
                if isinstance(scores, Sequence) and scores:
                    return [float(x) for x in scores]
    if isinstance(payload.get("per_item_effective_scores"), Sequence):
        return [float(x) for x in payload["per_item_effective_scores"]]
    return None


def evaluate_ipt_canary_slot(
    lock_doc: Mapping[str, Any],
    *,
    candidate_scores: Sequence[float] | None = None,
    baseline_scores: Sequence[float] | None = None,
    triage_order: str = "exchangeable",
    seed: int = 20261209,
) -> dict[str, Any]:
    """Evaluate or report status of the `fs-jb9n` IPT canary hook slot."""
    pins = lock_doc.get("regression_pins") if isinstance(lock_doc, Mapping) else None
    slot = pins.get("fs_jb9n_ipt_canary_slot") if isinstance(pins, Mapping) else None
    if not isinstance(slot, Mapping):
        return {"slot_id": "fs-jb9n-ipt-canary", "status": "missing", "enabled": False}
    items = slot.get("items") or []
    enabled = bool(slot.get("enabled", False)) and len(items) > 0
    if not enabled or candidate_scores is None or baseline_scores is None:
        return {
            "slot_id": str(slot.get("slot_id", "fs-jb9n-ipt-canary")),
            "ticket": str(slot.get("ticket", "fs-jb9n")),
            "enabled": enabled,
            "n_items": len(items),
            "status": "hook_slot_ready_unpopulated" if not enabled else "hook_slot_awaiting_scores",
        }
    item_ids = [str(it.get("item_id", f"ipt_{i}")) for i, it in enumerate(items)]
    strata = [str(it.get("stratum", "default")) for it in items]
    return evaluate_layer_c_suites(
        {
            "fs_jb9n_ipt_canary": {
                "item_ids": item_ids,
                "strata": strata,
                "baseline_scores": list(baseline_scores),
                "candidate_scores": list(candidate_scores),
                "small_pool_full_eval": len(items) < MIN_SEQUENTIAL_POOL_SIZE,
            }
        },
        triage_order=triage_order,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Dry-Run & Live Execution Engines
# ---------------------------------------------------------------------------


def _synthetic_dry_run_package(
    pkg: str,
    *,
    layers: Sequence[str],
    track: str,
    isolation_mode: str,
    triage_order: str,
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    lock_sha: str,
    seed: int,
    long_ctx: int | None,
    stock_cache_key: str | StockCacheKey | None,
    local_cache_dir: str | Path | None,
    committed_baselines_dir: str | Path | None,
) -> dict[str, Any]:
    """Execute full CPU-only `--dry-run` validation for one package (zero MLX, zero downloads)."""
    t0 = time.perf_counter()
    host_mem_gb = float(host_info["mem_gb"])
    budget_sec = resolve_budget_sec(isolation_mode)
    pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
    modality = str(pkg_cfg.get("modality", "llm" if pkg in DEV_LOOP_LLM_PACKAGES else "encoder"))
    layer_reports: dict[str, Any] = {}

    if "A" in layers:
        tasa_entries = list(lock_doc.get("tasa_prefixes") or [])
        expanded_preview = [
            {
                "id": str(e.get("id", f"tasa_{i}")),
                "domain": str(e.get("domain", "unknown")),
                "shared_prefix_chars": len(str(e.get("shared_prefix") or "")),
                "prompt_chars": len(expand_tasa_prefix(e)[1]),
            }
            for i, e in enumerate(tasa_entries)
        ]
        rng = np.random.default_rng(seed + sum(ord(c) for c in pkg))
        if modality == "llm":
            ref_lg = rng.normal(0.0, 2.5, size=(max(4, min(8, len(tasa_entries))), 64)).astype(np.float32)
            cand_lg = (ref_lg + rng.normal(0.0, 1e-4, size=ref_lg.shape)).astype(np.float32)
            tok_seqs = [[10, 20, 30, 40, 100 + i, 200 + i] for i in range(ref_lg.shape[0])]
            res_a = evaluate_layer_a_kl_gate(
                ref_lg,
                cand_lg,
                track=track,
                token_seqs=tok_seqs,
                lock_doc=lock_doc,
            )
            res_a["dry_run"] = True
            res_a["tasa_prefix_count"] = len(tasa_entries)
            res_a["tasa_domains"] = sorted({str(e.get("domain", "")) for e in tasa_entries})
            res_a["tasa_preview"] = expanded_preview[:4]
            layer_reports["A"] = res_a
        else:
            ref_v = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
            cand_v = (ref_v + rng.normal(0.0, 1e-4, size=ref_v.shape)).astype(np.float32)
            res_a = evaluate_layer_a_embedding_gate(ref_v, cand_v, track=track, lock_doc=lock_doc)
            res_a["dry_run"] = True
            res_a["tasa_prefix_count"] = len(tasa_entries)
            layer_reports["A"] = res_a

    if "B" in layers:
        shapes = build_layer_b_matrix(pkg, host_mem_gb=host_mem_gb, long_ctx=long_ctx, lock_doc=lock_doc)
        dram_gbs = float(host_info.get("empirical_dram_gbs", 200.0))
        approx_weight_gb = float(pkg_cfg.get("approx_active_weight_gb", 2.0))
        shape_rows: list[dict[str, Any]] = []
        anti_dce_sink = 0
        for idx, geom in enumerate(shapes):
            anti_dce_sink = (anti_dce_sink * 31 + geom.batch_size * geom.prompt_tokens + idx + 1) & 0xFFFFFFFF
            bw = compute_roofline_bw_pct(
                bytes_moved_per_step=approx_weight_gb * 1e9,
                steps_per_sec=max(1.0, 80.0 / max(1.0, approx_weight_gb)),
                dram_gbs=dram_gbs,
            )
            gate = evaluate_layer_b_shape_gate(
                peak_combined_gb=min(approx_weight_gb + 0.5, host_mem_gb * 0.5),
                swap_delta_mib=0.0,
                host_mem_gb=host_mem_gb,
            )
            shape_rows.append(
                {
                    "geometry": geom.to_dict(),
                    "roofline": bw,
                    "memory_gate": gate,
                    "anti_dce_checksum": anti_dce_sink,
                    "dry_run": True,
                }
            )
        layer_reports["B"] = {
            "layer": "B",
            "verdict": "PASS" if all(r["memory_gate"]["verdict"] == "PASS" for r in shape_rows) else "KILL",
            "n_shapes": len(shape_rows),
            "shapes": shape_rows,
            "anti_dce_checksum": anti_dce_sink,
            "dry_run": True,
        }

    if "C" in layers:
        stock_hit = lookup_offline_stock_baseline(
            pkg,
            stock_cache_key=stock_cache_key,
            chip=str(host_info.get("brand", "")),
            local_cache_dir=local_cache_dir,
            committed_baselines_dir=committed_baselines_dir,
        )
        benchmarks_cfg = lock_doc.get("benchmarks") or {}
        suite_names = list(pkg_cfg.get("suites") or ["cat4_liquidai_bfcl"])
        rng = np.random.default_rng(seed + 17)
        synth_suites: dict[str, dict[str, Any]] = {}
        for sname in suite_names:
            bcfg = benchmarks_cfg.get(sname) or {}
            n_items = int(bcfg.get("stage1_n") or bcfg.get("full_n") or 64)
            strata_pool = list(bcfg.get("strata") or ["default"])
            item_ids = [f"{sname}_{i:04d}" for i in range(n_items)]
            strata = [strata_pool[i % len(strata_pool)] for i in range(n_items)]
            cached_base = extract_stock_suite_scores(stock_hit, sname)
            if cached_base is not None and len(cached_base) >= n_items:
                base_scores = cached_base[:n_items]
            else:
                base_scores = np.clip(rng.normal(0.82, 0.08, size=n_items), 0.0, 1.0).tolist()
            cand_scores = list(base_scores)
            synth_suites[sname] = {
                "item_ids": item_ids,
                "strata": strata,
                "cluster_ids": strata,
                "baseline_scores": base_scores,
                "candidate_scores": cand_scores,
                "small_pool_full_eval": bool(bcfg.get("small_pool_full_eval", False)),
            }
        res_c = evaluate_layer_c_suites(
            synth_suites,
            triage_order=triage_order,
            seed=seed,
        )
        res_c["dry_run"] = True
        res_c["stock_baseline_status"] = "cache_hit" if stock_hit is not None else "cache_miss"
        if stock_hit is not None:
            res_c["stock_cache_source"] = stock_hit.get("cache_source")
        res_c["ipt_canary_slot"] = evaluate_ipt_canary_slot(lock_doc)
        layer_reports["C"] = res_c

    verdicts = [str(r.get("verdict", "PASS")) for r in layer_reports.values()]
    if "KILL" in verdicts:
        overall = "KILL"
    elif "TRIAGE_ONLY" in verdicts:
        overall = "TRIAGE_ONLY"
    elif "WARN" in verdicts:
        overall = "WARN"
    else:
        overall = "PASS"

    wall_sec = round(time.perf_counter() - t0, 4)
    return {
        "package": pkg,
        "modality": modality,
        "dry_run": True,
        "isolation_mode": isolation_mode,
        "budget_sec": budget_sec,
        "wall_sec": wall_sec,
        "within_budget": wall_sec <= budget_sec,
        "lock_sha256": lock_sha,
        "track": track,
        "triage_order": triage_order,
        "gating": triage_order == "exchangeable",
        "triage_only": triage_order != "exchangeable",
        "verdict": overall,
        "layers": layer_reports,
    }


def _load_live_engine(pkg: str) -> Any:
    """Lazily instantiate the native `fast-*` engine for live GPU runs."""
    pkg_src_map = {
        "fast-gemma4": ("packages/fast-gemma4/src", "fast_gemma4.engine", "FastGemma4Engine"),
        "fast-qwen3": ("packages/fast-qwen3/src", "fast_qwen3.engine", "FastQwen3Engine"),
        "fast-gpt-oss": ("packages/fast-gpt-oss/src", "fast_gpt_oss.engine", "FastGptOssEngine"),
        "fast-qwen4": ("packages/fast-qwen4/src", "fast_qwen4.engine", "FastQwen4Engine"),
        "fast-bge-small": ("packages/fast-bge-small/src", "fast_bge_small", "FastBgeSmallEngine"),
        "fast-embeddinggemma-2": (
            "packages/fast-embeddinggemma-2/src",
            "fast_embeddinggemma_2",
            "FastEmbeddingGemma2Engine",
        ),
        "fast-pplx": ("packages/fast-pplx/src", "fast_pplx", "FastPplxEngine"),
    }
    if pkg not in pkg_src_map:
        raise ValueError(f"No direct live engine loader registered for {pkg!r}")
    rel_src, mod_name, cls_name = pkg_src_map[pkg]
    src_path = str(_REPO_ROOT / rel_src)
    if src_path not in sys.path and Path(src_path).is_dir():
        sys.path.insert(0, src_path)
    mod = __import__(mod_name, fromlist=[cls_name])
    cls = getattr(mod, cls_name)
    return cls(local_files_only=True)


def _run_layer_a_live(
    pkg: str,
    engine: Any,
    *,
    track: str,
    lock_doc: Mapping[str, Any],
    lock_sha: str,
    ref_dir: Path,
    capture_ref: bool,
) -> dict[str, Any]:
    """Run live Layer-A `first_token_logits` (LLM) or embedding parity probe."""
    t0 = time.perf_counter()
    tasa_entries = list(lock_doc.get("tasa_prefixes") or [])
    shared_sys = str(lock_doc.get("tasa_shared_system_prompt") or "") or None
    prompt_ids = [str(e.get("id", f"tasa_{i}")) for i, e in enumerate(tasa_entries)]
    prompts = [expand_tasa_prefix(e)[1] for e in tasa_entries]

    if pkg in DEV_LOOP_LLM_PACKAGES:
        cand_logits = engine.first_token_logits(prompts, system_prompt=shared_sys, batch_size=1)
        if capture_ref:
            ref_path = save_layer_a_reference(
                ref_dir,
                pkg,
                lock_sha,
                cand_logits,
                prompt_ids=prompt_ids,
                metadata={"pkg": pkg, "mode": "first_token_logits", "track": track},
            )
            return {
                "layer": "A",
                "mode": "first_token_logits_kl",
                "verdict": "CAPTURED_REF",
                "captured_reference": True,
                "ref_path": str(ref_path),
                "shape": list(cand_logits.shape),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        loaded = load_layer_a_reference(ref_dir, pkg, lock_sha)
        if loaded is None:
            ref_path = save_layer_a_reference(
                ref_dir,
                pkg,
                lock_sha,
                cand_logits,
                prompt_ids=prompt_ids,
                metadata={"pkg": pkg, "mode": "first_token_logits", "track": track},
            )
            return {
                "layer": "A",
                "mode": "first_token_logits_kl",
                "verdict": "CAPTURED_REF",
                "captured_reference": True,
                "ref_path": str(ref_path),
                "shape": list(cand_logits.shape),
                "wall_sec": round(time.perf_counter() - t0, 4),
                "reasons": ["First run: saved baseline Layer-A reference logits."],
            }
        ref_logits, _ref_pids, _meta, ref_path = loaded
        res = evaluate_layer_a_kl_gate(ref_logits, cand_logits, track=track, lock_doc=lock_doc)
        res["ref_path"] = str(ref_path)
        res["wall_sec"] = round(time.perf_counter() - t0, 4)
        return res

    # Encoder parity path (`compute_embedding_parity`).
    encode_fn = getattr(engine, "encode", None) or getattr(engine, "embed", None)
    if not callable(encode_fn):
        raise RuntimeError(f"Engine for {pkg} does not expose .encode() or .embed()")
    cand_vecs = np.asarray(encode_fn(prompts), dtype=np.float32)
    if capture_ref:
        ref_path = save_layer_a_reference(
            ref_dir,
            pkg,
            lock_sha,
            cand_vecs,
            prompt_ids=prompt_ids,
            metadata={"pkg": pkg, "mode": "embedding_parity", "track": track},
        )
        return {
            "layer": "A",
            "mode": "embedding_parity",
            "verdict": "CAPTURED_REF",
            "captured_reference": True,
            "ref_path": str(ref_path),
            "shape": list(cand_vecs.shape),
            "wall_sec": round(time.perf_counter() - t0, 4),
        }
    loaded = load_layer_a_reference(ref_dir, pkg, lock_sha)
    if loaded is None:
        ref_path = save_layer_a_reference(
            ref_dir,
            pkg,
            lock_sha,
            cand_vecs,
            prompt_ids=prompt_ids,
            metadata={"pkg": pkg, "mode": "embedding_parity", "track": track},
        )
        return {
            "layer": "A",
            "mode": "embedding_parity",
            "verdict": "CAPTURED_REF",
            "captured_reference": True,
            "ref_path": str(ref_path),
            "shape": list(cand_vecs.shape),
            "wall_sec": round(time.perf_counter() - t0, 4),
            "reasons": ["First run: saved baseline Layer-A reference embeddings."],
        }
    ref_vecs, _ref_pids, _meta, ref_path = loaded
    res = evaluate_layer_a_embedding_gate(ref_vecs, cand_vecs, track=track, lock_doc=lock_doc)
    res["ref_path"] = str(ref_path)
    res["wall_sec"] = round(time.perf_counter() - t0, 4)
    return res


def _make_synthetic_prompt(target_tokens: int, salt: int) -> str:
    unit = f"bench_block_{salt % 97:02d} metric alpha beta gamma delta "
    n_rep = max(1, (target_tokens * 4) // max(1, len(unit)))
    return (unit * n_rep)[: max(32, target_tokens * 4)]


def _run_layer_b_live(
    pkg: str,
    engine: Any,
    *,
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    long_ctx: int | None,
) -> dict[str, Any]:
    """Run live Layer-B 5-shape fixed BlockLock timing matrix with anti-DCE & swap=0 gate."""
    t_all = time.perf_counter()
    host_mem_gb = float(host_info["mem_gb"])
    dram_gbs = float(host_info.get("empirical_dram_gbs", 200.0))
    pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
    approx_weight_gb = float(pkg_cfg.get("approx_active_weight_gb", 2.5))
    shapes = build_layer_b_matrix(pkg, host_mem_gb=host_mem_gb, long_ctx=long_ctx, lock_doc=lock_doc)
    probe = FourBucketMemoryProbe(evict_baseline=False)

    shape_rows: list[dict[str, Any]] = []
    anti_dce_sink = 0
    for idx, geom in enumerate(shapes):
        _clear_mlx_cache()
        swap_start = read_host_swap_used_mib()
        t0 = time.perf_counter()

        if geom.long_fraction > 0.0:
            n_long = max(1, int(round(geom.batch_size * geom.long_fraction)))
            prompts = [_make_synthetic_prompt(geom.long_tokens, idx * 100 + i) for i in range(n_long)] + [
                _make_synthetic_prompt(geom.short_tokens, idx * 100 + n_long + i)
                for i in range(geom.batch_size - n_long)
            ]
        else:
            prompts = [
                _make_synthetic_prompt(max(32, geom.prompt_tokens - geom.shared_prefix_tokens), idx * 100 + i)
                for i in range(geom.batch_size)
            ]
        shared_prefix = (
            _make_synthetic_prompt(geom.shared_prefix_tokens, 999) if geom.shared_prefix_tokens > 0 else None
        )

        total_gen_tokens = 0
        if pkg in DEV_LOOP_LLM_PACKAGES and hasattr(engine, "generate_batch"):
            res = engine.generate_batch(
                prompts,
                system_prompt=shared_prefix,
                max_tokens=geom.gen_tokens,
                temperature=0.0,
                batch_size=geom.batch_size,
            )
            items = getattr(res, "items", res)
            for item in items:
                toks = getattr(item, "token_ids", ())
                total_gen_tokens += len(toks)
                anti_dce_sink = (anti_dce_sink * 31 + len(toks) + (int(toks[-1]) if toks else 0)) & 0xFFFFFFFF
        elif pkg in DEV_LOOP_LLM_PACKAGES and hasattr(engine, "generate"):
            for p_txt in prompts:
                item = engine.generate(p_txt, system_prompt=shared_prefix, max_tokens=geom.gen_tokens, temperature=0.0)
                toks = getattr(item, "token_ids", ())
                total_gen_tokens += len(toks)
                anti_dce_sink = (anti_dce_sink * 31 + len(toks) + (int(toks[-1]) if toks else 0)) & 0xFFFFFFFF
        else:
            encode_fn = getattr(engine, "encode", None) or getattr(engine, "embed", None)
            if callable(encode_fn):
                vecs = np.asarray(encode_fn(prompts), dtype=np.float32)
                total_gen_tokens = int(vecs.shape[0])
                anti_dce_sink = (anti_dce_sink * 31 + int(round(float(np.sum(np.abs(vecs)))))) & 0xFFFFFFFF

        wall_s = max(1e-6, time.perf_counter() - t0)
        mem = measure_peak_memory(probe, include_mlx=True)
        swap_delta = max(0.0, float(mem["swap_used_mib"]) - float(swap_start))
        steps_per_sec = float(total_gen_tokens) / wall_s if total_gen_tokens > 0 else float(geom.batch_size) / wall_s
        bw = compute_roofline_bw_pct(
            bytes_moved_per_step=approx_weight_gb * 1e9,
            steps_per_sec=steps_per_sec / max(1.0, float(geom.batch_size)),
            dram_gbs=dram_gbs,
        )
        gate = evaluate_layer_b_shape_gate(
            peak_combined_gb=float(mem["peak_combined_with_model_mapped_gb"]),
            swap_delta_mib=swap_delta,
            host_mem_gb=host_mem_gb,
        )
        shape_rows.append(
            {
                "geometry": geom.to_dict(),
                "wall_sec": round(wall_s, 4),
                "completion_tokens": total_gen_tokens,
                "tok_s": round(float(total_gen_tokens) / wall_s, 2),
                "roofline": bw,
                "memory_4bucket": mem,
                "memory_gate": gate,
                "anti_dce_checksum": anti_dce_sink,
            }
        )
        _clear_mlx_cache()

    verdict = "PASS" if all(r["memory_gate"]["verdict"] == "PASS" for r in shape_rows) else "KILL"
    return {
        "layer": "B",
        "verdict": verdict,
        "n_shapes": len(shape_rows),
        "shapes": shape_rows,
        "anti_dce_checksum": anti_dce_sink,
        "wall_sec": round(time.perf_counter() - t_all, 4),
    }


def _run_layer_c_live(
    pkg: str,
    engine: Any,
    *,
    triage_order: str,
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    seed: int,
    stock_cache_key: str | StockCacheKey | None,
    local_cache_dir: str | Path | None,
    committed_baselines_dir: str | Path | None,
) -> dict[str, Any]:
    """Run live Layer-C pinned canary verification against offline stock_cache baselines."""
    t0 = time.perf_counter()
    stock_hit = lookup_offline_stock_baseline(
        pkg,
        stock_cache_key=stock_cache_key,
        chip=str(host_info.get("brand", "")),
        local_cache_dir=local_cache_dir,
        committed_baselines_dir=committed_baselines_dir,
    )
    pins = lock_doc.get("regression_pins") or {}
    qwen3_pin_results: list[dict[str, Any]] = []
    if pkg == "fast-qwen3" and hasattr(engine, "generate"):
        na_cases = (pins.get("qwen3_nested_array_json_pins") or {}).get("cases") or []
        for case in na_cases:
            gen = engine.generate(
                f"Extract into strict JSON matching the schema:\n{case['source_text']}",
                json_schema=case["json_schema"],
                max_tokens=256,
                temperature=0.0,
            )
            parsed = getattr(gen, "parsed", None)
            valid_schema = bool(getattr(gen, "valid_schema", False))
            exact = parsed == case.get("expected")
            qwen3_pin_results.append(
                {
                    "id": case["id"],
                    "valid_schema": valid_schema,
                    "exact_match": exact,
                }
            )

    ipt_status = evaluate_ipt_canary_slot(lock_doc)
    out: dict[str, Any] = {
        "layer": "C",
        "verdict": "TRIAGE_ONLY" if triage_order != "exchangeable" else "PASS",
        "triage_order": triage_order,
        "gating": triage_order == "exchangeable",
        "triage_only": triage_order != "exchangeable",
        "fwer_guarantee": triage_order == "exchangeable",
        "stock_baseline_status": "cache_hit" if stock_hit is not None else "cache_miss",
        "ipt_canary_slot": ipt_status,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
    if qwen3_pin_results:
        out["qwen3_nested_array_json_pins"] = qwen3_pin_results
        if not all(r["valid_schema"] for r in qwen3_pin_results) and out["gating"]:
            out["verdict"] = "KILL"
    return out


def _run_isolated_layer_subprocess(
    pkg: str,
    layer: str,
    *,
    track: str,
    triage_order: str,
    lock_path: Path,
    ref_dir: Path,
    capture_ref: bool,
    host_mem_gb: float,
    long_ctx: int | None,
    seed: int,
    stock_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Spawn a fresh isolated child Python worker for one layer (`fast-qwen4`/`fast-gpt-oss` <36 GB)."""
    with tempfile.NamedTemporaryFile(prefix=f"devloop_{pkg}_{layer}_", suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    cmd = [
        sys.executable,
        "-m",
        "bench_lib.dev_loop",
        "--packages",
        pkg,
        "--layers",
        layer,
        "--track",
        track,
        "--isolation",
        "single",
        "--triage-order",
        triage_order,
        "--lockfile",
        str(lock_path),
        "--ref-dir",
        str(ref_dir),
        "--host-mem-gb",
        str(host_mem_gb),
        "--seed",
        str(seed),
        "--output",
        str(out_path),
    ]
    if capture_ref:
        cmd.append("--capture-ref")
    if long_ctx is not None:
        cmd.extend(["--long-ctx", str(long_ctx)])
    if stock_cache_dir is not None:
        cmd.extend(["--stock-cache-dir", str(stock_cache_dir)])
    if committed_baselines_dir is not None:
        cmd.extend(["--committed-baselines-dir", str(committed_baselines_dir)])
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    extra_pp = [str(_SCRIPTS_DIR), str(_FAST_SHARED_SRC)]
    if existing_pp:
        extra_pp.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(extra_pp)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if out_path.is_file() and out_path.stat().st_size > 0:
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            pkg_rows = receipt.get("packages") or []
            if pkg_rows and layer in (pkg_rows[0].get("layers") or {}):
                return pkg_rows[0]["layers"][layer]
        return {
            "layer": layer,
            "verdict": "KILL",
            "reasons": [
                f"Isolated worker exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-400:]}"
            ],
        }
    finally:
        out_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Public Callable Orchestrator (`run_dev_loop`) & CLI (`main`)
# ---------------------------------------------------------------------------


def _parse_csv_layers(raw: str | Sequence[str]) -> tuple[str, ...]:
    tokens = [raw] if isinstance(raw, str) else list(raw)
    parts: list[str] = []
    for tok in tokens:
        for item in str(tok).split(","):
            up = item.strip().upper()
            if not up:
                continue
            if up not in VALID_LAYERS:
                raise ValueError(f"Unsupported layer {item!r}; expected subset of {VALID_LAYERS}")
            if up not in parts:
                parts.append(up)
    if not parts:
        raise ValueError("At least one layer (A, B, or C) must be requested")
    return tuple(parts)


def _parse_packages(raw: str | Sequence[str]) -> list[str]:
    tokens = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for tok in tokens:
        for item in str(tok).split(","):
            name = item.strip()
            if not name:
                continue
            if name.lower() == "all":
                for p in SUPPORTED_DEV_LOOP_PACKAGES:
                    if p not in out:
                        out.append(p)
                continue
            if name not in SPEC_BY_NAME:
                raise ValueError(
                    f"Unknown package {name!r}; expected one of {SUPPORTED_DEV_LOOP_PACKAGES} or 'all'"
                )
            if name not in out:
                out.append(name)
    if not out:
        raise ValueError("At least one package must be requested")
    return out


def run_dev_loop(
    packages: str | Sequence[str] = ("fast-gemma4",),
    *,
    layers: str | Sequence[str] = ("A", "B", "C"),
    track: str = "kernel_parity",
    isolation: str = "auto",
    triage_order: str = "exchangeable",
    lockfile: str | Path | None = None,
    ref_dir: str | Path | None = None,
    capture_ref: bool = False,
    stock_cache_key: str | StockCacheKey | None = None,
    stock_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
    host_mem_gb: float | None = None,
    long_ctx: int | None = None,
    use_queue: bool = False,
    dry_run: bool = False,
    seed: int = 20261209,
    output: str | Path | None = None,
    engine_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run the Tri-Modal `<60 s` inner-loop across requested packages and layers.

    Callable API designed for direct 5-line integration into `scripts/benchmark_hardest.py`
    and `make bench-dev PKG=<pkg>`.
    """
    t_start = time.perf_counter()
    pkg_list = _parse_packages(packages)
    layer_tuple = _parse_csv_layers(layers)
    if str(track).strip().lower() not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
    if str(isolation).strip().lower() not in VALID_ISOLATION_MODES:
        raise ValueError(f"Unsupported isolation {isolation!r}; expected one of {VALID_ISOLATION_MODES}")
    if str(triage_order).strip().lower() not in VALID_TRIAGE_ORDERS:
        raise ValueError(f"Unsupported triage_order {triage_order!r}; expected one of {VALID_TRIAGE_ORDERS}")

    eff_lock_path = Path(lockfile).expanduser().resolve() if lockfile is not None else DEFAULT_LOCK_PATH
    eff_ref_dir = Path(ref_dir).expanduser().resolve() if ref_dir is not None else DEFAULT_REF_DIR
    lock_doc, lock_sha = load_dev_loop_lock(eff_lock_path)
    host_info = _lightweight_host_info(host_mem_gb=host_mem_gb)
    eff_mem_gb = float(host_info["mem_gb"])

    pkg_reports: list[dict[str, Any]] = []
    for pkg in pkg_list:
        iso_mode = resolve_isolation_mode(pkg, eff_mem_gb, requested=isolation)
        if dry_run:
            pkg_reports.append(
                _synthetic_dry_run_package(
                    pkg,
                    layers=layer_tuple,
                    track=track,
                    isolation_mode=iso_mode,
                    triage_order=triage_order,
                    host_info=host_info,
                    lock_doc=lock_doc,
                    lock_sha=lock_sha,
                    seed=seed,
                    long_ctx=long_ctx,
                    stock_cache_key=stock_cache_key,
                    local_cache_dir=stock_cache_dir,
                    committed_baselines_dir=committed_baselines_dir,
                )
            )
            continue

        # Live hardware run serialized under shared gpu_validation_lock.
        t_pkg = time.perf_counter()
        budget_sec = resolve_budget_sec(iso_mode)
        layer_reports: dict[str, Any] = {}
        with gpu_validation_lock(label=f"dev_loop:{pkg}", use_queue=bool(use_queue), est_sec=budget_sec) as swap_info:
            if iso_mode == "isolated" and engine_factory is None:
                for lyr in layer_tuple:
                    layer_reports[lyr] = _run_isolated_layer_subprocess(
                        pkg,
                        lyr,
                        track=track,
                        triage_order=triage_order,
                        lock_path=eff_lock_path,
                        ref_dir=eff_ref_dir,
                        capture_ref=capture_ref,
                        host_mem_gb=eff_mem_gb,
                        long_ctx=long_ctx,
                        seed=seed,
                        stock_cache_dir=stock_cache_dir,
                        committed_baselines_dir=committed_baselines_dir,
                    )
            else:
                factory = engine_factory if engine_factory is not None else _load_live_engine
                engine = factory(pkg)
                try:
                    if "A" in layer_tuple:
                        layer_reports["A"] = _run_layer_a_live(
                            pkg,
                            engine,
                            track=track,
                            lock_doc=lock_doc,
                            lock_sha=lock_sha,
                            ref_dir=eff_ref_dir,
                            capture_ref=capture_ref,
                        )
                        _clear_mlx_cache()
                    if "B" in layer_tuple:
                        layer_reports["B"] = _run_layer_b_live(
                            pkg,
                            engine,
                            host_info=host_info,
                            lock_doc=lock_doc,
                            long_ctx=long_ctx,
                        )
                        _clear_mlx_cache()
                    if "C" in layer_tuple:
                        layer_reports["C"] = _run_layer_c_live(
                            pkg,
                            engine,
                            triage_order=triage_order,
                            host_info=host_info,
                            lock_doc=lock_doc,
                            seed=seed,
                            stock_cache_key=stock_cache_key,
                            local_cache_dir=stock_cache_dir,
                            committed_baselines_dir=committed_baselines_dir,
                        )
                        _clear_mlx_cache()
                finally:
                    if hasattr(engine, "close") and callable(engine.close):
                        engine.close()
                    _clear_mlx_cache()

        verdicts = [str(r.get("verdict", "PASS")) for r in layer_reports.values()]
        if "KILL" in verdicts:
            overall = "KILL"
        elif "TRIAGE_ONLY" in verdicts:
            overall = "TRIAGE_ONLY"
        elif "WARN" in verdicts:
            overall = "WARN"
        elif "CAPTURED_REF" in verdicts and all(v in ("CAPTURED_REF", "PASS") for v in verdicts):
            overall = "CAPTURED_REF"
        else:
            overall = "PASS"

        wall_sec = round(time.perf_counter() - t_pkg, 4)
        pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
        pkg_reports.append(
            {
                "package": pkg,
                "modality": str(pkg_cfg.get("modality", "llm" if pkg in DEV_LOOP_LLM_PACKAGES else "encoder")),
                "dry_run": False,
                "isolation_mode": iso_mode,
                "budget_sec": budget_sec,
                "wall_sec": wall_sec,
                "within_budget": wall_sec <= budget_sec,
                "swap_delta_mib": round(float(swap_info.swap_delta_mib), 2) if swap_info is not None else 0.0,
                "lock_sha256": lock_sha,
                "track": track,
                "triage_order": triage_order,
                "gating": triage_order == "exchangeable",
                "triage_only": triage_order != "exchangeable",
                "verdict": overall,
                "layers": layer_reports,
            }
        )

    pkg_verdicts = [str(r["verdict"]) for r in pkg_reports]
    if "KILL" in pkg_verdicts:
        final_verdict = "KILL"
    elif "TRIAGE_ONLY" in pkg_verdicts:
        final_verdict = "TRIAGE_ONLY"
    elif "WARN" in pkg_verdicts:
        final_verdict = "WARN"
    elif "CAPTURED_REF" in pkg_verdicts:
        final_verdict = "CAPTURED_REF"
    else:
        final_verdict = "PASS"

    receipt: dict[str, Any] = {
        "schema_version": "dev_loop_receipt.v1",
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "layers": list(layer_tuple),
        "track": track,
        "isolation_requested": isolation,
        "triage_order": triage_order,
        "gating": triage_order == "exchangeable",
        "triage_only": triage_order != "exchangeable",
        "use_queue": bool(use_queue),
        "lockfile": str(eff_lock_path.name),
        "lock_sha256": lock_sha,
        "host": host_info,
        "total_wall_sec": round(time.perf_counter() - t_start, 4),
        "verdict": final_verdict,
        "packages": pkg_reports,
    }

    if output is not None:
        out_path = Path(output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return receipt


def format_terminal_summary(receipt: Mapping[str, Any]) -> str:
    """Format a compact terminal summary table for a dev-loop receipt."""
    mode_tag = "DRY-RUN" if receipt.get("dry_run") else "LIVE"
    gating_tag = "GATING" if receipt.get("gating") else "TRIAGE-ONLY (non-gating)"
    lines = [
        f"fast-silicon dev-loop [{mode_tag}] verdict={receipt.get('verdict')} "
        f"track={receipt.get('track')} order={receipt.get('triage_order')} ({gating_tag}) "
        f"wall={receipt.get('total_wall_sec')}s",
    ]
    for rec in receipt.get("packages") or ():
        layers_str = " ".join(
            f"{k}:{v.get('verdict')}" for k, v in (rec.get("layers") or {}).items()
        )
        lines.append(
            f"  - {rec['package']:<22} iso={rec['isolation_mode']:<8} "
            f"budget={rec['budget_sec']:>5.0f}s wall={rec['wall_sec']:>6.3f}s "
            f"verdict={rec['verdict']:<12} [{layers_str}]"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `scripts/bench_lib/dev_loop.py`."""
    p = argparse.ArgumentParser(
        description="Tri-Modal <60s Inner-Loop Benchmark & Parity Gate (Layers A/B/C)."
    )
    p.add_argument(
        "--packages",
        default="fast-gemma4",
        help="Comma-separated package names or 'all' (default: fast-gemma4).",
    )
    p.add_argument(
        "--layers",
        default="A,B,C",
        help="Comma-separated subset of A,B,C (default: A,B,C).",
    )
    p.add_argument(
        "--track",
        choices=VALID_TRACKS,
        default="kernel_parity",
        help="Calibrated Stage-1 Layer-A KL threshold track (default: kernel_parity).",
    )
    p.add_argument(
        "--isolation",
        choices=VALID_ISOLATION_MODES,
        default="auto",
        help="Execution isolation policy: auto|single|isolated (default: auto).",
    )
    p.add_argument(
        "--triage-order",
        choices=VALID_TRIAGE_ORDERS,
        default="exchangeable",
        help="Layer-C ordering: exchangeable (gating default) or disagreement (non-gating triage only).",
    )
    p.add_argument("--lockfile", default=None, help="Path to dev_loop_canaries.lock.json.")
    p.add_argument("--ref-dir", default=None, help="Directory for Layer-A reference logits/embeddings.")
    p.add_argument("--capture-ref", action="store_true", help="Capture and persist Layer-A reference artifacts.")
    p.add_argument("--stock-cache-dir", default=None, help="Override local stock_cache directory.")
    p.add_argument("--committed-baselines-dir", default=None, help="Override committed baselines directory.")
    p.add_argument("--host-mem-gb", type=float, default=None, help="Override detected host RAM (GB).")
    p.add_argument("--long-ctx", type=int, default=None, help="Override Layer-B long-context prompt length (8192/16384).")
    p.add_argument(
        "--use-queue",
        action="store_true",
        default=False,
        help="Opt into SJF GPU queue inside gpu_validation_lock (default: False).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run end-to-end CPU dry-run with zero MLX imports and zero model downloads.",
    )
    p.add_argument("--seed", type=int, default=20261209, help="Deterministic stratification seed.")
    p.add_argument("--output", default=None, help="Optional JSON receipt output path.")
    p.add_argument("--json", dest="emit_json", action="store_true", help="Emit full JSON receipt to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning `0` on PASS/WARN/DRY-RUN/TRIAGE_ONLY, `2` on KILL."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    receipt = run_dev_loop(
        packages=args.packages,
        layers=args.layers,
        track=args.track,
        isolation=args.isolation,
        triage_order=args.triage_order,
        lockfile=args.lockfile,
        ref_dir=args.ref_dir,
        capture_ref=bool(args.capture_ref),
        stock_cache_dir=args.stock_cache_dir,
        committed_baselines_dir=args.committed_baselines_dir,
        host_mem_gb=args.host_mem_gb,
        long_ctx=args.long_ctx,
        use_queue=bool(args.use_queue),
        dry_run=bool(args.dry_run),
        seed=int(args.seed),
        output=args.output,
    )
    if args.emit_json:
        print(json.dumps(receipt, indent=2))
    else:
        print(format_terminal_summary(receipt))
    return 2 if receipt.get("verdict") == "KILL" else 0


__all__ = [
    "BlockLockGeometry",
    "DEFAULT_LOCK_PATH",
    "DEFAULT_REF_DIR",
    "DEV_LOOP_DECISION_PACKAGES",
    "DEV_LOOP_ENCODER_PACKAGES",
    "DEV_LOOP_LARGE_MODEL_PACKAGES",
    "DEV_LOOP_LLM_PACKAGES",
    "DEV_LOOP_OCR_PACKAGES",
    "KLGateThresholds",
    "LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB",
    "LAYER_A_TRACK_THRESHOLDS",
    "SUPPORTED_DEV_LOOP_PACKAGES",
    "TARGET_BUDGET_SEC",
    "VALID_ISOLATION_MODES",
    "VALID_LAYERS",
    "VALID_TRACKS",
    "VALID_TRIAGE_ORDERS",
    "build_arg_parser",
    "build_disagreement_triage_order",
    "build_layer_b_matrix",
    "build_stratified_exchangeable_order",
    "compute_roofline_bw_pct",
    "evaluate_ipt_canary_slot",
    "evaluate_layer_a_embedding_gate",
    "evaluate_layer_a_kl_gate",
    "evaluate_layer_b_shape_gate",
    "evaluate_layer_c_suites",
    "exclude_shared_prefix_logits",
    "expand_tasa_prefix",
    "extract_stock_suite_scores",
    "format_terminal_summary",
    "load_dev_loop_lock",
    "load_layer_a_reference",
    "lookup_offline_stock_baseline",
    "main",
    "measure_peak_memory",
    "resolve_budget_sec",
    "resolve_isolation_mode",
    "resolve_kl_thresholds",
    "run_dev_loop",
    "save_layer_a_reference",
]

if __name__ == "__main__":
    raise SystemExit(main())
