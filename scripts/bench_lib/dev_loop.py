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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import datetime as _dt
import hashlib
import inspect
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
from fast_shared.outcome_eval.parity_gate_v2 import (
    DEFAULT_TAU_LOGIT,
    DEFAULT_TAU_MARGIN,
    DEFAULT_TOP_K,
    evaluate_parity_gate_v2,
    evaluate_teacher_forced_closeness,
)

if __package__:
    from .registry import PACKAGE_SPECS, STOCK_MLX_FOR_FAST_PACKAGE
    from .stock_cache import (
        DEFAULT_COMMITTED_BASELINES_REL,
        DEFAULT_LOCAL_CACHE_REL,
        StockCacheKey,
        chip_slug,
        lookup_stock_baseline,
    )
else:
    from bench_lib.registry import PACKAGE_SPECS, STOCK_MLX_FOR_FAST_PACKAGE
    from bench_lib.stock_cache import (
        DEFAULT_COMMITTED_BASELINES_REL,
        DEFAULT_LOCAL_CACHE_REL,
        StockCacheKey,
        chip_slug,
        lookup_stock_baseline,
    )

DEFAULT_LOCK_PATH: Path = _REPO_ROOT / "configs" / "dev_loop_canaries.lock.json"
DEFAULT_REF_DIR: Path = _REPO_ROOT / "artifacts" / "dev_loop_refs"

SUPPORTED_DEV_LOOP_PACKAGES: tuple[str, ...] = tuple(spec.name for spec in PACKAGE_SPECS)
SUPPORTED_DEV_LOOP_PACKAGE_SET: frozenset[str] = frozenset(SUPPORTED_DEV_LOOP_PACKAGES)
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
QWEN4_TIGHT_RAM_THRESHOLD_GB: float = 28.0
QWEN4_TIGHT_RAM_MAX_SLOTS: int = 4
GIB_TO_DECIMAL_GB: float = (1024.0**3) / 1e9
TARGET_BUDGET_SEC: dict[str, float] = {
    "single": 60.0,
    "isolated": 120.0,
}

VALID_LAYERS: tuple[str, ...] = ("A", "B", "C")
VALID_TRACKS: tuple[str, ...] = ("kernel_parity", "quantization", "auto", "batch_invariance_v2")
TRACK_ALIASES: dict[str, str] = {
    "kernel": "kernel_parity",
    "kernel_parity": "kernel_parity",
    "quant": "quantization",
    "quantization": "quantization",
    "auto": "auto",
    "batch_invariance_v2": "batch_invariance_v2",
    "gate_v2": "batch_invariance_v2",
    "v2": "batch_invariance_v2",
}
VALID_ISOLATION_MODES: tuple[str, ...] = ("auto", "single", "isolated")
VALID_TRIAGE_ORDERS: tuple[str, ...] = ("exchangeable", "disagreement")
VALID_DEV_DEPTHS: tuple[str, ...] = ("fast", "full")

LAYER_A_FAST_DOMAIN_QUOTAS: dict[str, int] = {
    "prose": 4,
    "code": 4,
    "math": 3,
    "json_mid_array": 4,
    "long_needle_8k": 1,
}
LAYER_A_FAST_NEEDLE_TOKENS: int = 2048

# Canonical (rel_src_dir, module_name, class_name, default_init_kwargs) for all 9 native packages.
LIVE_ENGINE_REGISTRY: dict[str, tuple[str, str, str, dict[str, Any]]] = {
    "fast-gemma4": ("packages/fast-gemma4/src", "fast_gemma4.engine", "FastGemma4Engine", {"local_files_only": True}),
    "fast-qwen3": ("packages/fast-qwen3/src", "fast_qwen3.engine", "FastQwen3Engine", {"local_files_only": True}),
    "fast-gpt-oss": ("packages/fast-gpt-oss/src", "fast_gpt_oss.engine", "FastGptOssEngine", {"local_files_only": True}),
    "fast-qwen4": ("packages/fast-qwen4/src", "fast_qwen4.engine", "FastQwen4Engine", {"local_files_only": True}),
    "fast-bge-small": ("packages/fast-bge-small/src", "fast_bge_small", "FastBgeSmall", {"local_files_only": True}),
    "fast-embeddinggemma-2": (
        "packages/fast-embeddinggemma-2/src",
        "fast_embeddinggemma_2",
        "FastEmbeddingGemma2",
        {"local_files_only": True},
    ),
    "fast-pplx": ("packages/fast-pplx/src", "fast_pplx", "FastPplx", {"local_files_only": True}),
    "fast-ocr": ("packages/fast-ocr/src", "fast_ocr", "FastOCR", {}),
    "fast-decision-models": (
        "packages/fast-decision-models/src",
        "fast_decision_models",
        "LayaAneBackend",
        {"local_files_only": True},
    ),
}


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
    "batch_invariance_v2": KLGateThresholds(
        track="batch_invariance_v2",
        tau_warn=0.005,
        tau_kill=0.035,
        p95_kl_kill=0.100,
        min_top1=0.0,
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


def normalize_kl_track(track: str) -> str:
    """Normalize KL track aliases (`kernel` -> `kernel_parity`, `quant` -> `quantization`, `auto`)."""
    raw = str(track).strip().lower()
    if raw not in TRACK_ALIASES:
        raise ValueError(
            f"Unsupported KL track {track!r}; expected one of {tuple(sorted(TRACK_ALIASES.keys()))}"
        )
    return TRACK_ALIASES[raw]


def normalize_dev_depth(dev_depth: str) -> str:
    """Normalize `--dev-depth` (`'fast'` default `<60s` inner-loop vs `'full'` extended)."""
    raw = str(dev_depth).strip().lower()
    if raw not in VALID_DEV_DEPTHS:
        raise ValueError(
            f"Unsupported dev_depth {dev_depth!r}; expected one of {VALID_DEV_DEPTHS}"
        )
    return raw


def select_layer_a_tasa_prefixes(
    lock_doc: Mapping[str, Any],
    *,
    dev_depth: str = "fast",
) -> list[dict[str, Any]]:
    """Select Layer-A TASA prefix entries for `dev_depth` (`fast`: 16 compact w/ 1x 2K needle; `full`: all 24)."""
    depth = normalize_dev_depth(dev_depth)
    raw_entries = [dict(e) for e in (lock_doc.get("tasa_prefixes") or ()) if isinstance(e, Mapping)]
    if depth == "full":
        return raw_entries

    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    for domain, quota in LAYER_A_FAST_DOMAIN_QUOTAS.items():
        domain_entries = [
            (idx, entry) for idx, entry in enumerate(raw_entries) if str(entry.get("domain", "")) == domain
        ]
        if domain == "json_mid_array":
            domain_entries.sort(
                key=lambda pair: (
                    0 if "qwen3_nested_array_pin" in (pair[1].get("tags") or ()) else 1,
                    pair[0],
                )
            )
        for idx, entry in domain_entries[:quota]:
            item = dict(entry)
            if domain == "long_needle_8k":
                eff_toks = min(LAYER_A_FAST_NEEDLE_TOKENS, int(item.get("target_tokens", LAYER_A_FAST_NEEDLE_TOKENS)))
                item["target_tokens"] = eff_toks
                item["id"] = f"{item.get('id', f'tasa_needle_{idx}')}__2k"
            selected.append(item)
            used_indices.add(idx)

    target_fast_n = sum(LAYER_A_FAST_DOMAIN_QUOTAS.values())
    if len(selected) < min(target_fast_n, len(raw_entries)):
        for idx, entry in enumerate(raw_entries):
            if len(selected) >= target_fast_n:
                break
            if idx not in used_indices:
                selected.append(dict(entry))
                used_indices.add(idx)
    return selected


def resolve_layer_c_suites(
    pkg: str,
    lock_doc: Mapping[str, Any],
    *,
    dev_depth: str = "fast",
) -> list[str]:
    """Return ordered Layer-C suite names for `pkg` under `dev_depth` (`fast` vs `full`)."""
    depth = normalize_dev_depth(dev_depth)
    pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
    primary = [str(s) for s in (pkg_cfg.get("stage1_primary_suites") or ())]
    extended = [str(s) for s in (pkg_cfg.get("stage2_extended_suites") or ())]
    fallback = [str(s) for s in (pkg_cfg.get("suites") or ("cat4_liquidai_bfcl",))]

    if depth == "fast":
        return list(dict.fromkeys(primary)) if primary else list(dict.fromkeys(fallback))
    combined = [*primary, *extended]
    return list(dict.fromkeys(combined)) if combined else list(dict.fromkeys(fallback))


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


def _extract_swap_delta_mib(swap_info: Any) -> float:
    """Safely read `swap_delta_mib` from `SwapWindowInfo` (dict subclass) or attribute stub."""
    if swap_info is None:
        return 0.0
    if isinstance(swap_info, Mapping):
        val = swap_info.get("swap_delta_mib", 0.0)
    else:
        val = getattr(swap_info, "swap_delta_mib", 0.0)
    return round(float(val or 0.0), 2)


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
        "mem_decimal_gb": round(mem_gb * GIB_TO_DECIMAL_GB, 2),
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


@contextmanager
def _gpu_worker_session(*, use_wired_limit: bool = True) -> Iterator[dict[str, Any]]:
    """Apply safe wired limit & fail-soft DVFS prewarm inside live GPU worker paths (zero top-level MLX).

    When `use_wired_limit=False` (mocked pure-CPU `engine_factory` runs), both `wired_limit()` and
    `maybe_dvfs_prewarm_from_env()` are skipped so pure-CPU tests remain 100% MLX-free even if
    `FAST_WORKER_DVFS_PREWARM=1` is inherited from the environment.
    """
    if not use_wired_limit:
        yield {
            "wired_limit_bytes": None,
            "dvfs_prewarm": {"ran": False, "reason": "skipped_cpu_mock"},
        }
        return

    from fast_shared.bench import wired_limit  # noqa: PLC0415
    from fast_shared.worker_hooks import maybe_dvfs_prewarm_from_env  # noqa: PLC0415

    with wired_limit() as applied_wired:
        try:
            dvfs_info = dict(maybe_dvfs_prewarm_from_env())
        except Exception as exc:
            dvfs_info = {"ran": False, "error": f"{type(exc).__name__}: {exc}"}
        yield {
            "wired_limit_bytes": applied_wired,
            "dvfs_prewarm": dvfs_info,
        }


def measure_peak_memory(
    probe: FourBucketMemoryProbe | None = None,
    *,
    model_directories: Sequence[str | Path] | None = None,
    include_mlx: bool = False,
) -> dict[str, Any]:
    """Capture 4-bucket macOS unified-memory peak GB (decimal GB, matching `FourBucketMemoryProbe`) & swap telemetry.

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
    """Resolve calibrated Stage-1 Layer-A thresholds for `track` (accepts aliases)."""
    key = normalize_kl_track(track)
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
    """Exclude shared-prefix token positions (or pure shared-prefix rows) before computing KL."""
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
    """Evaluate Layer-A logit-KL parity against calibrated `1D` track thresholds."""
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

    # Compute batch-invariance-aware Parity Gate v2 (teacher-forced closeness + near-tie top-2
    # flip check) directly over the already-materialized FP32 logit arrays (zero extra GPU cost).
    tf_check = evaluate_teacher_forced_closeness(
        ref_logits={f"row_{i}": np.asarray(r, dtype=np.float32) for i, r in enumerate(ref_kept)},
        cand_logits={f"row_{i}": np.asarray(c, dtype=np.float32) for i, c in enumerate(cand_kept)},
        tau_logit=DEFAULT_TAU_LOGIT,
        tau_margin=DEFAULT_TAU_MARGIN,
        top_k=DEFAULT_TOP_K,
    )
    parity_gate_v2 = evaluate_parity_gate_v2(
        teacher_forced=tf_check,
        require_reuse_exactness=False,
        require_teacher_forced=True,
        require_first_divergence=False,
        require_nonce_canary=False,
    )

    kill_reasons: list[str] = []
    warn_reasons: list[str] = []
    if mean_kl > thr.tau_kill:
        kill_reasons.append(f"mean_kl={mean_kl:.6f} > tau_kill={thr.tau_kill:.6f} ({thr.track})")
    if p95_kl > thr.p95_kl_kill:
        kill_reasons.append(f"p95_kl={p95_kl:.6f} > p95_kl_kill={thr.p95_kl_kill:.6f} ({thr.track})")
    if thr.track == "batch_invariance_v2":
        if not bool(parity_gate_v2.get("passed")):
            tf_fail = list(tf_check.get("failures") or ())[:3]
            detail = "; ".join(str(x) for x in tf_fail) if tf_fail else (
                f"worst_max_abs_dlogit={tf_check.get('worst_max_abs_dlogit')}, "
                f"n_failing_flips={tf_check.get('n_failing_flips')}"
            )
            kill_reasons.append(f"parity_gate_v2 failed ({thr.track}): {detail}")
    elif top1 < thr.min_top1:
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
        if thr.track == "batch_invariance_v2":
            reasons = [
                f"mean_kl={mean_kl:.6f} <= tau_warn={thr.tau_warn:.6f}, "
                f"p95_kl={p95_kl:.6f} <= {thr.p95_kl_kill:.6f}, "
                f"parity_gate_v2=PASS (worst_dlogit={float(tf_check.get('worst_max_abs_dlogit') or 0.0):.4f}, "
                f"flips={int(tf_check.get('n_flips') or 0)}/{int(tf_check.get('n_steps_checked') or 0)}, "
                f"failing_flips={int(tf_check.get('n_failing_flips') or 0)})"
            ]
        else:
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
        "parity_gate_v2": parity_gate_v2,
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
    """Evaluate Layer-A cosine similarity parity for encoder, decision, and OCR packages."""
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


def _reference_artifact_path(
    ref_dir: Path,
    pkg: str,
    lock_sha: str,
    *,
    dev_depth: str | None = None,
) -> Path:
    safe_pkg = "".join(c if c.isalnum() or c in "._-" else "_" for c in pkg)
    if dev_depth is not None and normalize_dev_depth(dev_depth) == "full":
        return ref_dir / f"{safe_pkg}__{lock_sha[:12]}_full_layer_a_ref.npz"
    return ref_dir / f"{safe_pkg}__{lock_sha[:12]}_layer_a_ref.npz"


def save_layer_a_reference(
    ref_dir: str | Path,
    pkg: str,
    lock_sha: str,
    array: np.ndarray,
    *,
    prompt_ids: Sequence[str],
    metadata: Mapping[str, Any] | None = None,
    dev_depth: str | None = None,
) -> Path:
    """Atomically save Layer-A reference logits or embeddings to `.npz`."""
    dest_dir = Path(ref_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = _reference_artifact_path(dest_dir, pkg, lock_sha, dev_depth=dev_depth)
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
    *,
    dev_depth: str | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any], Path] | None:
    """Load saved Layer-A reference logits or embeddings when available."""
    dest = _reference_artifact_path(
        Path(ref_dir).expanduser().resolve(),
        pkg,
        lock_sha,
        dev_depth=dev_depth,
    )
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
    dev_depth: str = "full",
) -> list[BlockLockGeometry]:
    """Construct the exact 5-shape fixed `BlockLock` matrix for `pkg`, `host_mem_gb`, and `dev_depth`."""
    norm_depth = normalize_dev_depth(dev_depth)
    is_heavy = pkg in DEV_LOOP_LARGE_MODEL_PACKAGES
    is_encoder_or_small = pkg in DEV_LOOP_ENCODER_PACKAGES or pkg in DEV_LOOP_DECISION_PACKAGES
    low_ram = float(host_mem_gb) < LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB
    qwen4_tight_ram = pkg == "fast-qwen4" and float(host_mem_gb) <= QWEN4_TIGHT_RAM_THRESHOLD_GB

    if is_heavy and low_ram:
        knee_bs = 8
        shared_eff_bs = QWEN4_TIGHT_RAM_MAX_SLOTS if qwen4_tight_ram else 8
        ragged_eff_bs = QWEN4_TIGHT_RAM_MAX_SLOTS if qwen4_tight_ram else 10
    elif is_encoder_or_small or (not is_heavy and not low_ram):
        knee_bs = 64
        shared_eff_bs = 32
        ragged_eff_bs = 20
    else:
        knee_bs = 32
        shared_eff_bs = 32
        ragged_eff_bs = 20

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

    def _gen_toks(sid: str, full_default: int, fast_default: int) -> int:
        entry = shapes_by_id.get(sid, {})
        if norm_depth == "fast":
            return int(entry.get("fast_gen_tokens", fast_default))
        return int(entry.get("gen_tokens", full_default))

    return [
        BlockLockGeometry(
            shape_id="b1_short_512_64",
            batch_size=1,
            requested_batch_size=1,
            prompt_tokens=512,
            gen_tokens=_gen_toks("b1_short_512_64", 64, 32),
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
            gen_tokens=_gen_toks("batch_knee", 64, 32),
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
            gen_tokens=_gen_toks("b32_shared_prefix_nested_json", 128, 32),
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
            batch_size=min(20, ragged_eff_bs),
            requested_batch_size=20,
            prompt_tokens=435,
            gen_tokens=_gen_toks("ragged_skew_10pct_2k_90pct_256", 64, 32),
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
            gen_tokens=_gen_toks("b1_long_context_8k_16k", 64, 16),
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
    effective_batch_slots: int | None = None,
    requested_batch_size: int | None = None,
) -> dict[str, Any]:
    """Compute achieved DRAM bandwidth (GB/s) and Apple9/10 roofline utilization %."""
    achieved_gbs = (max(0.0, float(bytes_moved_per_step)) * max(0.0, float(steps_per_sec))) / 1e9
    ceiling = float(dram_gbs)
    pct = (100.0 * achieved_gbs / ceiling) if ceiling > 0.0 else 0.0
    out: dict[str, Any] = {
        "achieved_bw_gbs": round(achieved_gbs, 3),
        "ceiling_dram_gbs": round(ceiling, 2),
        "roofline_bw_pct": round(pct, 2),
    }
    if effective_batch_slots is not None:
        out["effective_batch_slots"] = int(effective_batch_slots)
    if requested_batch_size is not None:
        out["requested_batch_size"] = int(requested_batch_size)
    return out


def resolve_layer_b_mem_fraction(pkg: str | None, host_mem_gb: float) -> float:
    """Return allowed peak-memory fraction (0.92 for large models on <36 GiB with strict swap=0; 0.80 otherwise)."""
    if (
        pkg is not None
        and str(pkg).strip() in DEV_LOOP_LARGE_MODEL_PACKAGES
        and float(host_mem_gb) < LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB
    ):
        return 0.92
    return 0.80


def evaluate_layer_b_shape_gate(
    *,
    peak_combined_gb: float,
    swap_delta_mib: float,
    host_mem_gb: float,
    pkg: str | None = None,
    max_swap_delta_mib: float = 0.0,
    max_mem_fraction: float | None = None,
) -> dict[str, Any]:
    """Enforce per-shape `swap_delta_mib == 0` and decimal-GB consistent 4-bucket peak headroom gates.

    `FourBucketMemoryProbe` reports `peak_combined_with_model_mapped_gb` in decimal GB (`bytes / 1e9`),
    while `host_mem_gb` is nominal GiB (`1024**3`). Convert `host_mem_gb` to decimal GB (`* 1.073741824`)
    before multiplying by `max_mem_fraction` (`0.92` for large models on `<36 GiB` with strict `swap=0`,
    `0.80` otherwise) so units are strictly consistent.
    """
    reasons: list[str] = []
    eff_frac = (
        float(max_mem_fraction)
        if max_mem_fraction is not None
        else resolve_layer_b_mem_fraction(pkg, host_mem_gb)
    )
    host_decimal_gb = float(host_mem_gb) * GIB_TO_DECIMAL_GB
    mem_cap_gb = round(host_decimal_gb * eff_frac, 4)
    swap_ok = float(swap_delta_mib) <= float(max_swap_delta_mib) + 1e-9
    mem_ok = float(peak_combined_gb) <= mem_cap_gb + 1e-9
    if not swap_ok:
        reasons.append(
            f"swap_delta_mib={swap_delta_mib:.2f} > {max_swap_delta_mib:.2f} MiB (strict zero-swap gate violated)"
        )
    if not mem_ok:
        reasons.append(
            f"peak_combined_gb={peak_combined_gb:.3f} GB > {mem_cap_gb:.3f} GB "
            f"({int(round(eff_frac * 100))}% of {host_decimal_gb:.2f} decimal GB)"
        )
    verdict = "PASS" if (swap_ok and mem_ok) else "KILL"
    return {
        "verdict": verdict,
        "swap_delta_mib": round(float(swap_delta_mib), 2),
        "swap_gate_pass": swap_ok,
        "peak_combined_gb": round(float(peak_combined_gb), 4),
        "host_decimal_gb": round(host_decimal_gb, 4),
        "max_mem_fraction": eff_frac,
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
    """Return an exchangeable stratified-random item ordering independent of scores."""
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

    stratum_names = sorted(buckets.keys())
    permuted: dict[str, list[int]] = {}
    for st in stratum_names:
        tag = f"devloop-exch-v1:{int(seed)}:{st}"
        idxs = buckets[st]
        idxs_sorted = sorted(idxs, key=lambda i: (_stable_hash_rank(tag, str(item_ids[i])), str(item_ids[i]), i))
        permuted[st] = idxs_sorted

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
    """Return non-exchangeable disagreement-first ordering for DIAGNOSTIC TRIAGE ONLY."""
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

    - Pre-counts sequential-eligible suites `n_seq` (`N >= 64`) and scales each suite's
      `alpha_kill = min(alpha / 2.0, alpha / max(1, n_seq))` so early-KILL stops only once
      `e_kill >= n_seq / alpha` clears the step-1 Holm bar (never short-circuiting below Holm
      for `K >= 3`).
    - Defensively guards against any suite `KILL` falling through to `PASS` if custom weights
      prevent Holm rejection.
    - Applies consistent 95% Miller CR1 CI non-inferiority checks on both full-pool (`N >= 64`
      unresolved) and small-pool (`N < 64`) suites.
    """
    order_mode = str(triage_order).strip().lower()
    if order_mode not in VALID_TRIAGE_ORDERS:
        raise ValueError(
            f"Unsupported triage_order {triage_order!r}; expected one of {VALID_TRIAGE_ORDERS}"
        )
    is_gating = order_mode == "exchangeable"

    seq_suite_names = [
        name
        for name, spec in suite_results.items()
        if int(np.asarray(spec["baseline_scores"]).size) >= MIN_SEQUENTIAL_POOL_SIZE
    ]
    n_seq = len(seq_suite_names)
    seq_w_norm: dict[str, float] = {}
    if n_seq > 0:
        if suite_weights is not None and all(k in suite_weights for k in seq_suite_names):
            tot_w = sum(float(suite_weights[k]) for k in seq_suite_names)
            seq_w_norm = {k: float(suite_weights[k]) / tot_w for k in seq_suite_names}
        else:
            seq_w_norm = {k: 1.0 / float(n_seq) for k in seq_suite_names}
    eff_alpha_kill_default = min(float(alpha) / 2.0, float(alpha) / float(max(1, n_seq)))

    per_suite: dict[str, dict[str, Any]] = {}
    holm_e_kills: dict[str, float] = {}
    small_pool_kills: list[str] = []
    suite_resolved_kills: list[str] = []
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

            w_i = seq_w_norm.get(suite_name, 1.0 / float(max(1, n_seq)))
            suite_alpha_kill = min(float(alpha) / 2.0, float(alpha) * w_i)
            suite_alpha_pass = min(float(alpha) / 2.0, float(alpha) - suite_alpha_kill)
            proc = PairedBettingEProcess(
                tol=tol,
                alpha=alpha,
                alpha_pass=suite_alpha_pass if is_gating else None,
                alpha_kill=suite_alpha_kill if is_gating else None,
                pool_size=n_total,
                min_items=min(16, n_total),
            )
            for idx in order:
                proc.update_pair(float(base[idx]), float(cand[idx]))
                if early_stop and proc.is_stopped:
                    break
            ag_res = proc.result(n_total=n_total)
            ag_dict = ag_res.to_dict()
            e_kill_val = ag_res.e_kill if math.isfinite(ag_res.e_kill) else 1e12
            if is_gating:
                holm_e_kills[suite_name] = float(e_kill_val)
            resolved_verdict = ag_res.verdict
            if resolved_verdict == "KILL":
                suite_resolved_kills.append(suite_name)
            elif resolved_verdict == "UNRESOLVED":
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
            # Small pool (<64, e.g. MATH-500 N=50): consistent 95% CR1 CI evaluation.
            ci_hi = delta_full + 1.96 * se_cluster
            ci_lo = delta_full - 1.96 * se_cluster
            if ci_hi < -float(tol):
                sp_verdict = "KILL"
                small_pool_kills.append(suite_name)
            elif ci_lo >= -float(tol) - 1e-12:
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

    if is_gating and suite_resolved_kills and not (holm_result is not None and holm_result["any_rejected"]):
        any_unresolved = True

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
        if suite_resolved_kills:
            reasons = [
                f"Per-suite aGRAPA flagged {suite_resolved_kills} without BB-EDGE Holm rejection; marking unresolved WARN."
            ]
        else:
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
        "alpha_kill_per_suite": round(eff_alpha_kill_default, 6) if is_gating else None,
        "tol": float(tol),
        "min_sequential_pool_size": MIN_SEQUENTIAL_POOL_SIZE,
        "bb_edge_holm": holm_result,
        "suites": per_suite,
        "reasons": reasons,
    }


def _scan_stock_baseline_dir(search_dir: Path, stock_pkg: str) -> dict[str, Any] | None:
    if not search_dir.is_dir():
        return None
    prefix = f"{stock_pkg.strip().lower().replace('/', '-')}__"
    candidates = sorted(
        (p for p in search_dir.glob(f"{prefix}*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for cand in candidates:
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and doc.get("stock_pkg") == stock_pkg:
            return {**doc, "cache_path": str(cand)}
    return None


def lookup_offline_stock_baseline(
    pkg: str,
    *,
    stock_cache_key: str | StockCacheKey | None = None,
    chip: str | None = None,
    refresh: bool = False,
    repo_root: str | Path | None = None,
    local_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Look up cached stock MLX baseline offline via `bench_lib.stock_cache` (zero GPU work).

    When `stock_cache_key` is omitted and `refresh=False`, also checks the local cache and
    committed baselines directory (`docs/benchmarks/baselines/<chip>/`) for the latest matching
    baseline entry for `STOCK_MLX_FOR_FAST_PACKAGE[pkg][0]`.
    """
    if refresh:
        return None
    stock_pkgs = STOCK_MLX_FOR_FAST_PACKAGE.get(pkg, ())
    primary_stock = stock_pkgs[0] if stock_pkgs else None
    if primary_stock is None:
        return None

    if stock_cache_key is not None:
        return lookup_stock_baseline(
            stock_cache_key,
            stock_pkg=primary_stock,
            chip=chip,
            refresh=False,
            repo_root=repo_root,
            local_cache_dir=local_cache_dir,
            committed_baselines_dir=committed_baselines_dir,
        )

    root = Path(repo_root).expanduser().resolve() if repo_root is not None else _REPO_ROOT
    loc_dir = (
        Path(local_cache_dir).expanduser().resolve()
        if local_cache_dir is not None
        else (root / DEFAULT_LOCAL_CACHE_REL)
    )
    hit = _scan_stock_baseline_dir(loc_dir, primary_stock)
    if hit is not None:
        return {**hit, "cache_source": "local_cache"}

    comm_base = (
        Path(committed_baselines_dir).expanduser().resolve()
        if committed_baselines_dir is not None
        else (root / DEFAULT_COMMITTED_BASELINES_REL)
    )
    if comm_base.is_dir():
        search_dirs: list[Path] = []
        if chip:
            search_dirs.append(comm_base / chip_slug(chip))
        search_dirs.append(comm_base)
        search_dirs.extend(sorted(p for p in comm_base.iterdir() if p.is_dir()))
        seen: set[Path] = set()
        for sdir in search_dirs:
            if sdir in seen:
                continue
            seen.add(sdir)
            hit = _scan_stock_baseline_dir(sdir, primary_stock)
            if hit is not None:
                return {**hit, "cache_source": "committed_baseline"}
    return None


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
        if isinstance(entry, Mapping):
            raw = entry.get("per_item_effective_scores") or entry.get("per_item_scores")
            if isinstance(raw, Sequence) and raw:
                return [float(x) for x in raw]
    records = payload.get("results")
    if isinstance(records, Sequence):
        for rec in records:
            if isinstance(rec, Mapping) and str(rec.get("benchmark", "")) == suite_name:
                scores = rec.get("per_item_effective_scores") or rec.get("per_item_scores")
                if isinstance(scores, Sequence) and scores:
                    return [float(x) for x in scores]
    raw_top = payload.get("per_item_effective_scores") or payload.get("per_item_scores")
    if isinstance(raw_top, Sequence) and raw_top:
        return [float(x) for x in raw_top]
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
# Engine Resolution & Non-LLM Compatibility Adapters
# ---------------------------------------------------------------------------


def resolve_live_engine_class(pkg: str) -> tuple[type[Any], dict[str, Any]]:
    """Resolve `(EngineClass, init_kwargs)` for any of the 9 native `fast-*` packages."""
    if pkg not in LIVE_ENGINE_REGISTRY:
        raise ValueError(
            f"No live engine registered for {pkg!r}; expected one of {tuple(LIVE_ENGINE_REGISTRY.keys())}"
        )
    rel_src, mod_name, cls_name, init_kwargs = LIVE_ENGINE_REGISTRY[pkg]
    src_path = str(_REPO_ROOT / rel_src)
    if src_path not in sys.path and Path(src_path).is_dir():
        sys.path.insert(0, src_path)
    mod = __import__(mod_name, fromlist=[cls_name])
    cls = getattr(mod, cls_name)
    return cls, dict(init_kwargs)


def _load_live_engine(pkg: str) -> Any:
    """Lazily instantiate the native `fast-*` engine for live GPU/ANE runs."""
    cls, init_kwargs = resolve_live_engine_class(pkg)
    return cls(**init_kwargs)


def _encode_texts_compat(engine: Any, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
    """Encode texts through `encode_texts`, `encode`, `embed`, or `encode_documents`."""
    text_list = list(texts)
    for attr in ("encode_texts", "encode", "embed", "encode_documents"):
        fn = getattr(engine, attr, None)
        if not callable(fn):
            continue
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(fn)
            if "is_query" in sig.parameters:
                kwargs["is_query"] = is_query
        except (TypeError, ValueError):
            pass
        arr = np.asarray(fn(text_list, **kwargs), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise RuntimeError(
        f"Engine {type(engine).__name__} exposes none of encode_texts / encode / embed / encode_documents"
    )


def _score_decision_probes(engine: Any, texts: Sequence[str]) -> np.ndarray:
    """Score deterministic decision probes via `LayaAneBackend` (`encode_item` + `score_noul_batch`)."""
    enc_fn = getattr(engine, "encode_item", None)
    score_fn = getattr(engine, "score_noul_batch", None)
    if callable(enc_fn) and callable(score_fn):
        qdef = {
            "id": "dev_loop_probe",
            "type": "noul",
            "instructions": "Is the statement factually supported and self-consistent?",
            "criteria": {
                "false": "Contains unsupported or contradicted claims.",
                "true": "Fully grounded and self-consistent.",
            },
        }
        encoded = [enc_fn({"text": str(t)}, qdef) for t in texts]
        probs = np.asarray(score_fn(encoded), dtype=np.float32).reshape(-1)
        return np.ascontiguousarray(np.stack([1.0 - probs, probs], axis=1), dtype=np.float32)
    return _encode_texts_compat(engine, texts)


def _make_synthetic_ocr_images(n_pages: int, *, width: int = 384, height: int = 128) -> list[Any]:
    """Generate deterministic high-contrast synthetic page images for Layer A/B OCR probes."""
    pages: list[Any] = []
    try:
        from PIL import Image, ImageDraw  # noqa: PLC0415

        for idx in range(max(1, int(n_pages))):
            img = Image.new("RGB", (width, height), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((16, 20), f"INVOICE #{1000 + idx}  TOTAL: ${(idx + 1) * 42}.50", fill=(0, 0, 0))
            draw.text((16, 60), f"STATUS: PAID  REF: FS-DEV-{idx:03d}", fill=(0, 0, 0))
            pages.append(img)
        return pages
    except Exception:
        for idx in range(max(1, int(n_pages))):
            arr = np.full((height, width, 3), 255, dtype=np.uint8)
            arr[20:40, 16 + (idx % 10) * 8 : 16 + (idx % 10) * 8 + 40, :] = 0
            pages.append(arr)
        return pages


def _text_fingerprint_vec(text: str, dim: int = 64) -> np.ndarray:
    """Convert OCR text output into a deterministic L2-normalized float32 parity vector."""
    vec = np.zeros(dim, dtype=np.float32)
    raw = str(text or "").encode("utf-8", errors="ignore")
    if not raw:
        vec[0] = 1.0
        return vec
    for i, b in enumerate(raw):
        vec[(b + 7 * i) % dim] += 1.0
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 0.0 else vec


def _run_ocr_probes(engine: Any, n_pages: int) -> tuple[np.ndarray, list[str]]:
    """Run `FastOCR` (`ocr_images` or `ocr_image`) on deterministic synthetic pages."""
    images = _make_synthetic_ocr_images(n_pages)
    ocr_batch = getattr(engine, "ocr_images", None)
    ocr_one = getattr(engine, "ocr_image", None)
    texts: list[str] = []
    if callable(ocr_batch):
        results = ocr_batch(images)
        for res in results:
            texts.append(str(getattr(res, "text", res)))
    elif callable(ocr_one):
        for img in images:
            res = ocr_one(img)
            texts.append(str(getattr(res, "text", res)))
    else:
        raise RuntimeError(f"OCR engine {type(engine).__name__} exposes neither ocr_images nor ocr_image")
    vecs = np.stack([_text_fingerprint_vec(t) for t in texts], axis=0).astype(np.float32)
    return np.ascontiguousarray(vecs, dtype=np.float32), texts


def _extract_llm_token_seqs(engine: Any, prompts: Sequence[str], shared_sys: str | None) -> list[list[int]]:
    """Extract prompt token sequences for truthful Layer-A `lcp_tokens` & shared-prefix exclusion telemetry."""
    enc_prompts = getattr(engine, "encode_prompts", None)
    if callable(enc_prompts):
        try:
            sig = inspect.signature(enc_prompts)
            kw: dict[str, Any] = {}
            if "system_prompt" in sig.parameters:
                kw["system_prompt"] = shared_sys
            if "use_chat_template" in sig.parameters:
                kw["use_chat_template"] = True
            if "enable_thinking" in sig.parameters:
                kw["enable_thinking"] = False
            if "reasoning_effort" in sig.parameters:
                kw["reasoning_effort"] = "skip"
            seqs = enc_prompts(list(prompts), **kw)
            if isinstance(seqs, Sequence) and len(seqs) == len(prompts):
                return [[int(t) for t in s] for s in seqs]
        except Exception:
            pass

    tok = getattr(engine, "tokenizer", None)
    enc_chat = getattr(tok, "encode_chat", None)
    if callable(enc_chat):
        try:
            seqs = [enc_chat(p, system_prompt=shared_sys, enable_thinking=False) for p in prompts]
            if len(seqs) == len(prompts):
                return [[int(t) for t in s] for s in seqs]
        except Exception:
            pass

    enc_batch = getattr(engine, "_encode_batch_prompt", None)
    if callable(enc_batch):
        try:
            seqs = [
                enc_batch(
                    p,
                    system_prompt=shared_sys,
                    tools=None,
                    use_chat_template=True,
                    enable_thinking=False,
                    reasoning_effort="off",
                    preserve_thinking=None,
                    think_open_ids=[],
                )
                for p in prompts
            ]
            if len(seqs) == len(prompts):
                return [[int(t) for t in s] for s in seqs]
        except Exception:
            pass

    # Deterministic token-hash fallback when engine stub has no tokenizer helper.
    prefix_toks = [abs(hash(("sys", w))) % 65536 for w in (shared_sys or "").split()]
    return [
        prefix_toks + [abs(hash(("usr", w))) % 65536 for w in str(p).split()]
        for p in prompts
    ]


# ---------------------------------------------------------------------------
# Dry-Run & Live Layer Runners
# ---------------------------------------------------------------------------


def _synthetic_dry_run_package(
    pkg: str,
    *,
    layers: Sequence[str],
    track: str,
    isolation_mode: str,
    triage_order: str,
    dev_depth: str = "fast",
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    lock_sha: str,
    seed: int,
    long_ctx: int | None,
    stock_cache_key: str | StockCacheKey | None,
    refresh_stock_baseline: bool,
    local_cache_dir: str | Path | None,
    committed_baselines_dir: str | Path | None,
) -> dict[str, Any]:
    """Execute full CPU-only `--dry-run` validation for one package (zero MLX, zero downloads)."""
    t0 = time.perf_counter()
    norm_depth = normalize_dev_depth(dev_depth)
    host_mem_gb = float(host_info["mem_gb"])
    budget_sec = resolve_budget_sec(isolation_mode)
    pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
    modality = str(pkg_cfg.get("modality", "llm" if pkg in DEV_LOOP_LLM_PACKAGES else "encoder"))
    layer_reports: dict[str, Any] = {}

    if "A" in layers:
        tasa_entries = select_layer_a_tasa_prefixes(lock_doc, dev_depth=norm_depth)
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
            res_a["dev_depth"] = norm_depth
            res_a["tasa_prefix_count"] = len(tasa_entries)
            res_a["tasa_domains"] = sorted({str(e.get("domain", "")) for e in tasa_entries})
            res_a["tasa_preview"] = expanded_preview[:4]
            layer_reports["A"] = res_a
        else:
            ref_v = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
            cand_v = (ref_v + rng.normal(0.0, 1e-4, size=ref_v.shape)).astype(np.float32)
            res_a = evaluate_layer_a_embedding_gate(ref_v, cand_v, track=track, lock_doc=lock_doc)
            res_a["dry_run"] = True
            res_a["dev_depth"] = norm_depth
            res_a["tasa_prefix_count"] = len(tasa_entries)
            res_a["tasa_domains"] = sorted({str(e.get("domain", "")) for e in tasa_entries})
            layer_reports["A"] = res_a

    if "B" in layers:
        shapes = build_layer_b_matrix(
            pkg,
            host_mem_gb=host_mem_gb,
            long_ctx=long_ctx,
            lock_doc=lock_doc,
            dev_depth=norm_depth,
        )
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
                effective_batch_slots=geom.batch_size,
                requested_batch_size=geom.requested_batch_size,
            )
            gate = evaluate_layer_b_shape_gate(
                peak_combined_gb=min(approx_weight_gb + 0.5, host_mem_gb * 0.5),
                swap_delta_mib=0.0,
                host_mem_gb=host_mem_gb,
                pkg=pkg,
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
            "dev_depth": norm_depth,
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
            refresh=refresh_stock_baseline,
            local_cache_dir=local_cache_dir,
            committed_baselines_dir=committed_baselines_dir,
        )
        benchmarks_cfg = lock_doc.get("benchmarks") or {}
        suite_names = resolve_layer_c_suites(pkg, lock_doc, dev_depth=norm_depth)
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
        res_c["dev_depth"] = norm_depth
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
    elif "WARN" in verdicts or "NO_BASELINE" in verdicts:
        overall = "WARN"
    else:
        overall = "PASS"

    wall_sec = round(time.perf_counter() - t0, 4)
    return {
        "package": pkg,
        "modality": modality,
        "dry_run": True,
        "dev_depth": norm_depth,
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


def _run_layer_a_live(
    pkg: str,
    engine: Any,
    *,
    track: str,
    lock_doc: Mapping[str, Any],
    lock_sha: str,
    ref_dir: Path,
    capture_ref: bool,
    dev_depth: str = "fast",
) -> dict[str, Any]:
    """Run live Layer-A `first_token_logits` (LLM) or embedding/decision/OCR parity probe."""
    t0 = time.perf_counter()
    norm_depth = normalize_dev_depth(dev_depth)
    tasa_entries = select_layer_a_tasa_prefixes(lock_doc, dev_depth=norm_depth)
    tasa_domains = sorted({str(e.get("domain", "")) for e in tasa_entries})
    shared_sys = str(lock_doc.get("tasa_shared_system_prompt") or "") or None
    prompt_ids = [str(e.get("id", f"tasa_{i}")) for i, e in enumerate(tasa_entries)]
    prompts = [expand_tasa_prefix(e)[1] for e in tasa_entries]

    if pkg in DEV_LOOP_LLM_PACKAGES:
        token_seqs = _extract_llm_token_seqs(engine, prompts, shared_sys)
        cand_logits = engine.first_token_logits(prompts, system_prompt=shared_sys, batch_size=1)
        if capture_ref:
            ref_path = save_layer_a_reference(
                ref_dir,
                pkg,
                lock_sha,
                cand_logits,
                prompt_ids=prompt_ids,
                metadata={"pkg": pkg, "mode": "first_token_logits", "track": track, "dev_depth": norm_depth},
                dev_depth=norm_depth,
            )
            return {
                "layer": "A",
                "mode": "first_token_logits_kl",
                "dev_depth": norm_depth,
                "tasa_prefix_count": len(tasa_entries),
                "tasa_domains": tasa_domains,
                "verdict": "CAPTURED_REF",
                "captured_reference": True,
                "ref_path": str(ref_path),
                "shape": list(cand_logits.shape),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        loaded = load_layer_a_reference(ref_dir, pkg, lock_sha, dev_depth=norm_depth)
        if loaded is None:
            ref_path = save_layer_a_reference(
                ref_dir,
                pkg,
                lock_sha,
                cand_logits,
                prompt_ids=prompt_ids,
                metadata={"pkg": pkg, "mode": "first_token_logits", "track": track, "dev_depth": norm_depth},
                dev_depth=norm_depth,
            )
            return {
                "layer": "A",
                "mode": "first_token_logits_kl",
                "dev_depth": norm_depth,
                "tasa_prefix_count": len(tasa_entries),
                "tasa_domains": tasa_domains,
                "verdict": "CAPTURED_REF",
                "captured_reference": True,
                "ref_path": str(ref_path),
                "shape": list(cand_logits.shape),
                "wall_sec": round(time.perf_counter() - t0, 4),
                "reasons": ["First run: saved baseline Layer-A reference logits."],
            }
        ref_logits, ref_pids, _meta, ref_path = loaded
        if ref_pids != prompt_ids:
            raise ValueError(
                f"Layer-A reference prompt_ids mismatch for {pkg}: expected {len(prompt_ids)} pinned IDs "
                f"matching lockfile, got {len(ref_pids)} ({ref_path}); re-capture with --capture-ref."
            )
        res = evaluate_layer_a_kl_gate(
            ref_logits,
            cand_logits,
            track=track,
            token_seqs=token_seqs,
            lock_doc=lock_doc,
        )
        res["dev_depth"] = norm_depth
        res["tasa_prefix_count"] = len(tasa_entries)
        res["tasa_domains"] = tasa_domains
        res["ref_path"] = str(ref_path)
        res["wall_sec"] = round(time.perf_counter() - t0, 4)
        return res

    # Non-LLM parity path: encoders, decision models, or OCR.
    if pkg in DEV_LOOP_OCR_PACKAGES:
        ocr_ids = [f"ocr_probe_{i:02d}" for i in range(4)]
        cand_vecs, _texts = _run_ocr_probes(engine, len(ocr_ids))
        eff_ids = ocr_ids
        mode_name = "ocr_parity"
    elif pkg in DEV_LOOP_DECISION_PACKAGES:
        probe_texts = [p[:512] for p in prompts[:16]]
        cand_vecs = _score_decision_probes(engine, probe_texts)
        eff_ids = prompt_ids[: len(probe_texts)]
        mode_name = "decision_parity"
    else:
        probe_texts = [p[:1024] for p in prompts]
        cand_vecs = _encode_texts_compat(engine, probe_texts)
        eff_ids = prompt_ids
        mode_name = "embedding_parity"

    if capture_ref:
        ref_path = save_layer_a_reference(
            ref_dir,
            pkg,
            lock_sha,
            cand_vecs,
            prompt_ids=eff_ids,
            metadata={"pkg": pkg, "mode": mode_name, "track": track, "dev_depth": norm_depth},
            dev_depth=norm_depth,
        )
        return {
            "layer": "A",
            "mode": mode_name,
            "dev_depth": norm_depth,
            "tasa_prefix_count": len(tasa_entries),
            "tasa_domains": tasa_domains,
            "verdict": "CAPTURED_REF",
            "captured_reference": True,
            "ref_path": str(ref_path),
            "shape": list(cand_vecs.shape),
            "wall_sec": round(time.perf_counter() - t0, 4),
        }
    loaded = load_layer_a_reference(ref_dir, pkg, lock_sha, dev_depth=norm_depth)
    if loaded is None:
        ref_path = save_layer_a_reference(
            ref_dir,
            pkg,
            lock_sha,
            cand_vecs,
            prompt_ids=eff_ids,
            metadata={"pkg": pkg, "mode": mode_name, "track": track, "dev_depth": norm_depth},
            dev_depth=norm_depth,
        )
        return {
            "layer": "A",
            "mode": mode_name,
            "dev_depth": norm_depth,
            "tasa_prefix_count": len(tasa_entries),
            "tasa_domains": tasa_domains,
            "verdict": "CAPTURED_REF",
            "captured_reference": True,
            "ref_path": str(ref_path),
            "shape": list(cand_vecs.shape),
            "wall_sec": round(time.perf_counter() - t0, 4),
            "reasons": [f"First run: saved baseline Layer-A reference ({mode_name})."],
        }
    ref_vecs, ref_pids, _meta, ref_path = loaded
    if ref_pids != eff_ids:
        raise ValueError(
            f"Layer-A reference prompt_ids mismatch for {pkg}: expected {len(eff_ids)} IDs, "
            f"got {len(ref_pids)} ({ref_path}); re-capture with --capture-ref."
        )
    res = evaluate_layer_a_embedding_gate(ref_vecs, cand_vecs, track=track, lock_doc=lock_doc)
    res["mode"] = mode_name
    res["dev_depth"] = norm_depth
    res["tasa_prefix_count"] = len(tasa_entries)
    res["tasa_domains"] = tasa_domains
    res["ref_path"] = str(ref_path)
    res["wall_sec"] = round(time.perf_counter() - t0, 4)
    return res


def _make_synthetic_prompt(target_tokens: int, salt: int) -> str:
    unit = f"bench_block_{salt % 97:02d} metric alpha beta gamma delta "
    n_rep = max(1, (target_tokens * 4) // max(1, len(unit)))
    return (unit * n_rep)[: max(32, target_tokens * 4)]


def _pinned_nested_json_schema(lock_doc: Mapping[str, Any]) -> dict[str, Any] | None:
    pins = lock_doc.get("regression_pins")
    if not isinstance(pins, Mapping):
        return None
    q3_pins = pins.get("qwen3_nested_array_json_pins")
    if not isinstance(q3_pins, Mapping):
        return None
    cases = q3_pins.get("cases")
    if isinstance(cases, Sequence) and cases and isinstance(cases[0], Mapping):
        sch = cases[0].get("json_schema")
        if isinstance(sch, Mapping):
            return dict(sch)
    return None


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn(*args, **filtered_kwargs)` passing only keyword arguments accepted by `fn`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        call_kwargs = kwargs
    else:
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_var_kw:
            call_kwargs = kwargs
        else:
            call_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k in sig.parameters and sig.parameters[k].kind != inspect.Parameter.POSITIONAL_ONLY
            }
    return fn(*args, **call_kwargs)


def _run_layer_b_live(
    pkg: str,
    engine: Any,
    *,
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    long_ctx: int | None,
    dev_depth: str = "fast",
) -> dict[str, Any]:
    """Run live Layer-B 5-shape fixed BlockLock timing matrix with anti-DCE & swap=0 gate."""
    t_all = time.perf_counter()
    norm_depth = normalize_dev_depth(dev_depth)
    host_mem_gb = float(host_info["mem_gb"])
    dram_gbs = float(host_info.get("empirical_dram_gbs", 200.0))
    pkg_cfg = (lock_doc.get("package_canary_map") or {}).get(pkg) or {}
    approx_weight_gb = float(pkg_cfg.get("approx_active_weight_gb", 2.5))
    shapes = build_layer_b_matrix(
        pkg,
        host_mem_gb=host_mem_gb,
        long_ctx=long_ctx,
        lock_doc=lock_doc,
        dev_depth=norm_depth,
    )
    nested_schema = _pinned_nested_json_schema(lock_doc)
    probe = FourBucketMemoryProbe(evict_baseline=False)

    shape_rows: list[dict[str, Any]] = []
    anti_dce_sink = 0
    for idx, geom in enumerate(shapes):
        _clear_mlx_cache()
        rcache = getattr(engine, "_rolling_cache", None)
        if isinstance(rcache, dict):
            rcache.clear()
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
        eff_schema = nested_schema if geom.structured_nested_json else None

        total_gen_tokens = 0
        if pkg in DEV_LOOP_LLM_PACKAGES and hasattr(engine, "generate_batch"):
            extra_kw: dict[str, Any] = {
                "system_prompt": shared_prefix,
                "max_tokens": geom.gen_tokens,
                "temperature": 0.0,
                "batch_size": geom.batch_size,
            }
            if eff_schema is not None:
                extra_kw["json_schema"] = eff_schema
            if pkg == "fast-gpt-oss":
                extra_kw["reasoning_effort"] = "skip"
            elif pkg == "fast-qwen4":
                extra_kw["reasoning_effort"] = "off"
            res = _call_with_supported_kwargs(engine.generate_batch, prompts, **extra_kw)
            items = getattr(res, "items", res)
            for item in items:
                toks = getattr(item, "token_ids", ())
                total_gen_tokens += len(toks)
                anti_dce_sink = (anti_dce_sink * 31 + len(toks) + (int(toks[-1]) if toks else 0)) & 0xFFFFFFFF
        elif pkg in DEV_LOOP_LLM_PACKAGES and hasattr(engine, "generate"):
            for p_txt in prompts:
                extra_kw = {
                    "system_prompt": shared_prefix,
                    "max_tokens": geom.gen_tokens,
                    "temperature": 0.0,
                }
                if eff_schema is not None:
                    extra_kw["json_schema"] = eff_schema
                if pkg == "fast-gpt-oss":
                    extra_kw["reasoning_effort"] = "skip"
                elif pkg == "fast-qwen4":
                    extra_kw["reasoning_effort"] = "off"
                item = _call_with_supported_kwargs(engine.generate, p_txt, **extra_kw)
                toks = getattr(item, "token_ids", ())
                total_gen_tokens += len(toks)
                anti_dce_sink = (anti_dce_sink * 31 + len(toks) + (int(toks[-1]) if toks else 0)) & 0xFFFFFFFF
        elif pkg in DEV_LOOP_OCR_PACKAGES:
            n_pages = min(geom.batch_size, 8)
            vecs, texts = _run_ocr_probes(engine, n_pages)
            total_gen_tokens = sum(max(1, len(t.split())) for t in texts)
            anti_dce_sink = (anti_dce_sink * 31 + int(round(float(np.sum(np.abs(vecs)))))) & 0xFFFFFFFF
        elif pkg in DEV_LOOP_DECISION_PACKAGES:
            scores = _score_decision_probes(engine, [p[:512] for p in prompts])
            total_gen_tokens = int(scores.shape[0])
            anti_dce_sink = (anti_dce_sink * 31 + int(round(float(np.sum(np.abs(scores))) * 100.0))) & 0xFFFFFFFF
        else:
            vecs = _encode_texts_compat(engine, prompts)
            total_gen_tokens = int(vecs.shape[0])
            anti_dce_sink = (anti_dce_sink * 31 + int(round(float(np.sum(np.abs(vecs)))))) & 0xFFFFFFFF

        wall_s = max(1e-6, time.perf_counter() - t0)
        mem = measure_peak_memory(probe, include_mlx=(pkg in DEV_LOOP_LLM_PACKAGES or pkg in DEV_LOOP_ENCODER_PACKAGES))
        swap_delta = max(0.0, float(mem["swap_used_mib"]) - float(swap_start))
        steps_per_sec = float(total_gen_tokens) / wall_s if total_gen_tokens > 0 else float(geom.batch_size) / wall_s
        bw = compute_roofline_bw_pct(
            bytes_moved_per_step=approx_weight_gb * 1e9,
            steps_per_sec=steps_per_sec / max(1.0, float(geom.batch_size)),
            dram_gbs=dram_gbs,
            effective_batch_slots=geom.batch_size,
            requested_batch_size=geom.requested_batch_size,
        )
        gate = evaluate_layer_b_shape_gate(
            peak_combined_gb=float(mem["peak_combined_with_model_mapped_gb"]),
            swap_delta_mib=swap_delta,
            host_mem_gb=host_mem_gb,
            pkg=pkg,
        )
        shape_rows.append(
            {
                "geometry": geom.to_dict(),
                "schema_constrained": eff_schema is not None,
                "wall_sec": round(wall_s, 4),
                "completion_tokens": total_gen_tokens,
                "tok_s": round(float(total_gen_tokens) / wall_s, 2),
                "roofline": bw,
                "memory_4bucket": mem,
                "memory_gate": gate,
                "anti_dce_checksum": anti_dce_sink,
            }
        )
        rcache = getattr(engine, "_rolling_cache", None)
        if isinstance(rcache, dict):
            rcache.clear()
        _clear_mlx_cache()

    verdict = "PASS" if all(r["memory_gate"]["verdict"] == "PASS" for r in shape_rows) else "KILL"
    return {
        "layer": "B",
        "dev_depth": norm_depth,
        "verdict": verdict,
        "n_shapes": len(shape_rows),
        "shapes": shape_rows,
        "anti_dce_checksum": anti_dce_sink,
        "wall_sec": round(time.perf_counter() - t_all, 4),
    }


# ---------------------------------------------------------------------------
# Layer C Live Dataset Evaluation Helpers (All 9 Packages)
# ---------------------------------------------------------------------------


def _format_math_prompt(item: Mapping[str, Any]) -> str:
    body = item.get("problem") if item.get("problem") is not None else item.get("prompt", "")
    body = "" if body is None else body
    return (
        "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
        f"{body}"
    )


def _format_liquidai_prompt_text(item: Mapping[str, Any]) -> str:
    sch_str = json.dumps(item["schema"], ensure_ascii=False)
    return (
        f"Extract the requested fields from the document as a single valid JSON object matching this schema:\n"
        f"{sch_str}\n\nDocument:\n{item['document']}"
    )


def _format_bfcl_prompt_text(item: Mapping[str, Any]) -> str:
    q_turns = item.get("question") or []
    user_txt = ""
    if q_turns and isinstance(q_turns[0], list):
        user_txt = "\n".join(str(m.get("content") or "") for m in q_turns[0] if isinstance(m, Mapping))
    elif isinstance(q_turns, list):
        user_txt = "\n".join(str(m) for m in q_turns)
    tools_str = json.dumps(item.get("functions") or [], ensure_ascii=False)
    return (
        f"Available tools (JSON definitions):\n{tools_str}\n\n"
        f"User request:\n{user_txt}\n\n"
        f'Return a JSON object {{"tool_calls": [{{"name": "<tool>", "arguments": {{...}}}}]}}. '
        f'If none of the tools match the user request, return {{"tool_calls": []}}.'
    )


def _llm_generate_texts(
    pkg: str,
    engine: Any,
    prompts: Sequence[str],
    *,
    system_prompt: str | None = None,
    schemas: Sequence[dict[str, Any] | None] | None = None,
    max_tokens: int = 384,
    batch_size: int = 32,
    reasoning_effort: str | None = None,
    reasoning_budget: int | None = None,
) -> tuple[list[str], list[str], list[list[int]]]:
    """Run batch-saturated LLM generation across any of the 4 LLM engines."""
    texts: list[str] = []
    finish_reasons: list[str] = []
    token_ids_list: list[list[int]] = []
    eff_bs = max(1, int(batch_size))
    extra_effort: dict[str, Any] = {}
    if reasoning_effort is not None:
        extra_effort["reasoning_effort"] = reasoning_effort
    elif pkg == "fast-gpt-oss":
        extra_effort["reasoning_effort"] = "skip"
    elif pkg == "fast-qwen4":
        extra_effort["reasoning_effort"] = "off"
    if reasoning_budget is not None:
        extra_effort["reasoning_budget"] = int(reasoning_budget)

    if schemas is not None and len(schemas) == len(prompts):
        # Per-item JSON schemas: use generate_batch if it accepts per-doc schemas, else generate per item.
        gb = getattr(engine, "generate_batch", None)
        gb_params = set()
        if callable(gb):
            try:
                gb_params = set(inspect.signature(gb).parameters.keys())
            except (TypeError, ValueError):
                gb_params = set()
        if callable(gb) and ("json_schemas" in gb_params or "per_doc_grammars" in gb_params):
            schema_kw: dict[str, Any] = (
                {"json_schemas": list(schemas)}
                if "json_schemas" in gb_params
                else {"per_doc_grammars": list(schemas)}
            )
            res = _call_with_supported_kwargs(
                gb,
                list(prompts),
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                batch_size=eff_bs,
                **schema_kw,
                **extra_effort,
            )
            for item in getattr(res, "items", res):
                texts.append(str(getattr(item, "text", "")))
                finish_reasons.append(str(getattr(item, "finish_reason", "stop")))
                token_ids_list.append(list(getattr(item, "token_ids", ())))
            return texts, finish_reasons, token_ids_list
        for p_txt, sch in zip(prompts, schemas):
            item = _call_with_supported_kwargs(
                engine.generate,
                p_txt,
                system_prompt=system_prompt,
                json_schema=sch,
                max_tokens=max_tokens,
                temperature=0.0,
                **extra_effort,
            )
            texts.append(str(getattr(item, "text", "")))
            finish_reasons.append(str(getattr(item, "finish_reason", "stop")))
            token_ids_list.append(list(getattr(item, "token_ids", ())))
        return texts, finish_reasons, token_ids_list

    if callable(getattr(engine, "generate_batch", None)):
        res = _call_with_supported_kwargs(
            engine.generate_batch,
            list(prompts),
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            batch_size=eff_bs,
            **extra_effort,
        )
        for item in getattr(res, "items", res):
            texts.append(str(getattr(item, "text", "")))
            finish_reasons.append(str(getattr(item, "finish_reason", "stop")))
            token_ids_list.append(list(getattr(item, "token_ids", ())))
        return texts, finish_reasons, token_ids_list

    for p_txt in prompts:
        item = _call_with_supported_kwargs(
            engine.generate,
            p_txt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            **extra_effort,
        )
        texts.append(str(getattr(item, "text", "")))
        finish_reasons.append(str(getattr(item, "finish_reason", "stop")))
        token_ids_list.append(list(getattr(item, "token_ids", ())))
    return texts, finish_reasons, token_ids_list


def _default_layer_c_suite_loader(
    suite_name: str,
    *,
    stage1_n: int,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Load real pinned canary items via `fast_shared.outcome_eval.hub_loader`."""
    from fast_shared.outcome_eval import hub_loader as hl  # noqa: PLC0415

    def _stratified_bfcl_slice(raw_items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if len(raw_items) <= limit:
            return raw_items
        ids = [str(it.get("id", f"bfcl_{i}")) for i, it in enumerate(raw_items)]
        splits = [str(it.get("split", "bfcl")) for it in raw_items]
        picked = build_stratified_exchangeable_order(ids, splits, target_n=limit)
        picked.sort()
        return [raw_items[i] for i in picked]

    if suite_name == "liquidai_extraction":
        items = hl.load_liquidai_extraction(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "liquidai", "items": items}
    if suite_name == "bfcl_v3":
        bf_per_split = max(1, math.ceil(stage1_n / 5))
        items = _stratified_bfcl_slice(
            hl.load_bfcl_v3(tier="tier1", per_split=bf_per_split, local_files_only=local_files_only),
            stage1_n,
        )
        return {"kind": "bfcl", "items": items}
    if suite_name == "cat4_liquidai_bfcl":
        half = max(32, stage1_n // 2)
        lq = hl.load_liquidai_extraction(tier="tier1", max_items=half, local_files_only=local_files_only)
        bf_limit = max(1, stage1_n - len(lq))
        bf_per_split = max(1, math.ceil(bf_limit / 5))
        bf = _stratified_bfcl_slice(
            hl.load_bfcl_v3(tier="tier1", per_split=bf_per_split, local_files_only=local_files_only),
            bf_limit,
        )
        return {"kind": "cat4", "liquidai_items": lq, "bfcl_items": bf}
    if suite_name == "ifbench_test":
        items = hl.load_ifbench_test(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "ifbench", "items": items}
    if suite_name == "math_500":
        items = hl.load_math_500(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "math500", "items": items}
    if suite_name == "nanobeir_en3":
        packs = {
            sub: hl.load_nanobeir_subset(sub, local_files_only=local_files_only)
            for sub in ("NanoSciFact", "NanoArguAna", "NanoHotpotQA")
        }
        return {"kind": "nanobeir", "packs": packs, "target_n": stage1_n}
    if suite_name in ("legalbench_rag_isolated", "legalbench_rag_coarse2k"):
        pack = hl.load_legalbench_rag(tier="tier1", max_queries=stage1_n, local_files_only=local_files_only)
        return {"kind": "legalbench", "pack": pack, "coarse_2k": suite_name.endswith("coarse2k")}
    if suite_name in ("longembed", "longembed_passkey"):
        per_len_packs: dict[int, dict[str, Any]] = {}
        ctx_lengths = (2048, 4096, 8192, 16384)
        per_len_q = max(4, stage1_n // len(ctx_lengths))
        for ctx_len in ctx_lengths:
            try:
                pack = hl.load_longembed_subset(
                    "passkey",
                    context_lengths=(ctx_len,),
                    max_queries=per_len_q,
                    local_files_only=local_files_only,
                )
            except Exception:
                continue
            if pack.get("queries"):
                per_len_packs[ctx_len] = pack
        if not per_len_packs:
            raise RuntimeError(
                f"No non-empty LongEmbed passkey packs could be loaded for context lengths {ctx_lengths}"
            )
        return {"kind": "longembed", "packs_by_length": per_len_packs}
    if suite_name == "ragtruth":
        items = hl.load_ragtruth(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "ragtruth", "items": items}
    if suite_name == "clinc_oos":
        pack = hl.load_clinc_oos(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "clinc", "pack": pack}
    if suite_name == "reward_bench_2":
        items = hl.load_reward_bench_2(tier="tier1", max_items=stage1_n, local_files_only=local_files_only)
        return {"kind": "reward_bench_2", "items": items}
    if suite_name == "ocr_hard_slice_96":
        pages = hl.load_olmocr_bench(
            tier="tier1", max_pages=stage1_n, download_pdfs=True, local_files_only=local_files_only
        )
        return {"kind": "ocr", "pages": pages}
    raise ValueError(f"Unsupported Layer-C suite {suite_name!r}")


def _score_live_suite_on_engine(
    pkg: str,
    suite_name: str,
    loaded_data: Mapping[str, Any],
    engine: Any,
    *,
    host_mem_gb: float,
    triage_order: str,
    seed: int,
) -> dict[str, Any]:
    """Execute batch-saturated inference & objective grading for one live Layer-C suite."""
    from fast_shared.outcome_eval import (  # noqa: PLC0415
        chat_reasoning as oe_chat,
        decisions as oe_dec,
        ocr as oe_ocr,
        retrieval as oe_ret,
        structured as oe_struct,
    )

    kind = str(loaded_data["kind"])
    low_ram = float(host_mem_gb) < LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB
    llm_bs = 8 if (pkg in DEV_LOOP_LARGE_MODEL_PACKAGES and low_ram) else 32

    if kind == "liquidai":
        items = list(loaded_data["items"])
        item_ids = [str(it.get("id", f"lq_{i}")) for i, it in enumerate(items)]
        strata = [
            f"{it['doc_type']}:{it.get('language', 'en')}"
            if "doc_type" in it
            else str(it.get("stratum", it.get("domain", "liquidai")))
            for it in items
        ]
        order = (
            build_stratified_exchangeable_order(item_ids, strata, seed=seed)
            if triage_order == "exchangeable"
            else list(range(len(items)))
        )
        ordered_items = [items[i] for i in order]
        prompts = [_format_liquidai_prompt_text(it) for it in ordered_items]
        schemas = [it.get("schema") for it in ordered_items]
        txts, frs, tids = _llm_generate_texts(
            pkg,
            engine,
            prompts,
            system_prompt="Extract fields strictly from the document as compact JSON matching the schema.",
            schemas=schemas,
            max_tokens=384,
            batch_size=llm_bs,
        )
        ev = oe_struct.evaluate_structured_extraction(ordered_items, txts, finish_reasons=frs, token_ids_list=tids)
        ordered_scores = [float(v) * float(s) for v, s in zip(ev["per_item_valid"], ev["per_item_scores"])]
        canonical_scores = [0.0] * len(items)
        for pos, orig_idx in enumerate(order):
            canonical_scores[orig_idx] = ordered_scores[pos]
        return {
            "item_ids": item_ids,
            "strata": strata,
            "per_item_scores": canonical_scores,
            "mean_score": round(float(np.mean(canonical_scores)) if canonical_scores else 0.0, 6),
        }

    if kind == "bfcl":
        items = list(loaded_data["items"])
        item_ids = [str(it.get("id", f"bfcl_{i}")) for i, it in enumerate(items)]
        strata = [str(it.get("split", "bfcl")) for it in items]
        order = (
            build_stratified_exchangeable_order(item_ids, strata, seed=seed)
            if triage_order == "exchangeable"
            else list(range(len(items)))
        )
        ordered_items = [items[i] for i in order]
        prompts = [_format_bfcl_prompt_text(it) for it in ordered_items]
        schemas = [oe_struct.build_bfcl_response_schema(it.get("functions") or []) for it in ordered_items]
        txts, frs, tids = _llm_generate_texts(
            pkg,
            engine,
            prompts,
            system_prompt="Select matching tool calls or return empty tool_calls if none apply. Output raw JSON only.",
            schemas=schemas,
            max_tokens=320,
            batch_size=llm_bs,
        )
        ev = oe_struct.evaluate_bfcl_v3(ordered_items, txts, finish_reasons=frs, token_ids_list=tids)
        ordered_scores = [float(v) * float(s) for v, s in zip(ev["per_item_valid"], ev["per_item_scores"])]
        canonical_scores = [0.0] * len(items)
        for pos, orig_idx in enumerate(order):
            canonical_scores[orig_idx] = ordered_scores[pos]
        return {
            "item_ids": item_ids,
            "strata": strata,
            "per_item_scores": canonical_scores,
            "mean_score": round(float(np.mean(canonical_scores)) if canonical_scores else 0.0, 6),
        }

    if kind == "cat4":
        lq_res = _score_live_suite_on_engine(
            pkg,
            "liquidai_extraction",
            {"kind": "liquidai", "items": loaded_data["liquidai_items"]},
            engine,
            host_mem_gb=host_mem_gb,
            triage_order=triage_order,
            seed=seed,
        )
        bf_res = _score_live_suite_on_engine(
            pkg,
            "bfcl_v3",
            {"kind": "bfcl", "items": loaded_data["bfcl_items"]},
            engine,
            host_mem_gb=host_mem_gb,
            triage_order=triage_order,
            seed=seed + 1,
        )
        comb_ids = lq_res["item_ids"] + bf_res["item_ids"]
        comb_strata = ["liquidai_extraction"] * len(lq_res["item_ids"]) + ["bfcl_v3"] * len(bf_res["item_ids"])
        comb_scores = lq_res["per_item_scores"] + bf_res["per_item_scores"]
        return {
            "item_ids": comb_ids,
            "strata": comb_strata,
            "per_item_scores": comb_scores,
            "mean_score": round(float(np.mean(comb_scores)) if comb_scores else 0.0, 6),
        }

    if kind == "ifbench":
        items = list(loaded_data["items"])
        item_ids = [str(it.get("id", f"if_{i}")) for i, it in enumerate(items)]
        strata = [
            str(it.get("primary_family") or it.get("constraint_type") or "ifbench")
            for it in items
        ]
        prompts = [str(it.get("prompt", "")) for it in items]
        txts, frs, tids = _llm_generate_texts(
            pkg,
            engine,
            prompts,
            max_tokens=512,
            batch_size=llm_bs,
            reasoning_effort="low" if pkg == "fast-gpt-oss" else None,
            reasoning_budget=192 if pkg == "fast-gpt-oss" else None,
        )
        ev = oe_chat.evaluate_instruction_following(items, txts, finish_reasons=frs, token_ids_list=tids)
        scores = [float(v) * float(s) for v, s in zip(ev["per_item_valid"], ev["per_item_scores"])]
        return {
            "item_ids": item_ids,
            "strata": strata,
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "math500":
        items = list(loaded_data["items"])
        item_ids = [str(it.get("id", f"math_{i}")) for i, it in enumerate(items)]
        strata = [str(it.get("level", "math")) for it in items]
        prompts = [_format_math_prompt(it) for it in items]
        txts, frs, tids = _llm_generate_texts(
            pkg,
            engine,
            prompts,
            max_tokens=768,
            batch_size=llm_bs,
            reasoning_effort="low" if pkg == "fast-gpt-oss" else None,
            reasoning_budget=384 if pkg == "fast-gpt-oss" else None,
        )
        ev = oe_chat.evaluate_math_500(items, txts, finish_reasons=frs, token_ids_list=tids)
        scores = [float(v) * float(s) for v, s in zip(ev["per_item_valid"], ev["per_item_scores"])]
        return {
            "item_ids": item_ids,
            "strata": strata,
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "nanobeir":
        all_ids: list[str] = []
        all_strata: list[str] = []
        all_scores: list[float] = []
        packs = loaded_data["packs"]
        target_n = int(loaded_data.get("target_n", 64))
        per_sub = max(1, math.ceil(target_n / max(1, len(packs))))
        for sub_name, pack in packs.items():
            q_ids = list(pack.get("query_ids") or pack["queries"].keys())[:per_sub]
            q_texts = [pack["queries"][qid] for qid in q_ids]
            d_ids = list(pack.get("doc_ids") or pack["corpus"].keys())
            d_texts = [pack["corpus"][did] for did in d_ids]
            q_vecs = _encode_texts_compat(engine, q_texts, is_query=True)
            d_vecs = _encode_texts_compat(engine, d_texts, is_query=False)
            ev = oe_ret.evaluate_retrieval_rankings(q_ids, q_vecs, d_ids, d_vecs, pack["qrels"], k=10)
            ev_qids = list(ev.get("per_query_ids") or q_ids)
            per_q = (
                ev.get("per_query_ndcg")
                or ev.get("per_query_ndcg_at_k")
                or [ev.get("ndcg@10", 0.0)] * len(ev_qids)
            )
            for qid, sc in zip(ev_qids, per_q):
                all_ids.append(f"{sub_name}:{qid}")
                all_strata.append(sub_name)
                all_scores.append(float(sc))
        return {
            "item_ids": all_ids[:target_n],
            "strata": all_strata[:target_n],
            "per_item_scores": all_scores[:target_n],
            "mean_score": round(float(np.mean(all_scores[:target_n])) if all_scores else 0.0, 6),
        }

    if kind == "legalbench":
        pack = loaded_data["pack"]
        queries = list(pack["queries"])
        chunks = []
        chunk_chars = 2000 if loaded_data.get("coarse_2k") else 500
        corpus_map = pack.get("corpus_texts") if pack.get("corpus_texts") is not None else pack["corpus"]
        for doc_id, text in corpus_map.items():
            chunks.extend(oe_ret.chunk_document_char_spans(doc_id, text, chunk_chars=chunk_chars))
        q_vecs = _encode_texts_compat(engine, [str(q["query"]) for q in queries], is_query=True)
        c_vecs = _encode_texts_compat(engine, [c.text for c in chunks], is_query=False)
        q_norm = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
        c_norm = c_vecs / np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-12)
        sims = q_norm @ c_norm.T
        k = min(10, sims.shape[1])
        top_idx = np.argsort(-sims, axis=1)[:, :k]
        ev = oe_ret.evaluate_legalbench_rankings(queries, chunks, top_idx, k=k)
        ev_qids = list(ev.get("per_query_ids") or [str(q.get("id", f"lb_{i}")) for i, q in enumerate(queries)])
        subset_by_id = {str(q.get("id", f"lb_{i}")): str(q.get("subset", "legalbench")) for i, q in enumerate(queries)}
        scores = [
            float(x)
            for x in (ev.get("per_query_span_ndcg") or [ev.get(f"span_ndcg@{k}", 0.0)] * len(ev_qids))
        ]
        return {
            "item_ids": ev_qids,
            "strata": [subset_by_id.get(qid, "legalbench") for qid in ev_qids],
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "longembed":
        packs_by_len = loaded_data.get("packs_by_length")
        if not isinstance(packs_by_len, Mapping):
            packs_by_len = {int(loaded_data["pack"].get("context_length", 8192)): loaded_data["pack"]}
        le_ids: list[str] = []
        le_strata: list[str] = []
        le_scores: list[float] = []
        for ctx_len, pack in sorted(packs_by_len.items()):
            q_ids = list(pack.get("query_ids") or pack["queries"].keys())
            d_ids = list(pack.get("doc_ids") or pack["corpus"].keys())
            q_vecs = _encode_texts_compat(engine, [pack["queries"][qid] for qid in q_ids], is_query=True)
            d_vecs = _encode_texts_compat(engine, [pack["corpus"][did] for did in d_ids], is_query=False)
            ev = oe_ret.evaluate_retrieval_rankings(q_ids, q_vecs, d_ids, d_vecs, pack["qrels"], k=10)
            ev_qids = list(ev.get("per_query_ids") or q_ids)
            sc_list = [
                float(x)
                for x in (
                    ev.get("per_query_ndcg")
                    or ev.get("per_query_ndcg_at_k")
                    or [ev.get("ndcg@10", 0.0)] * len(ev_qids)
                )
            ]
            for qid, sc in zip(ev_qids, sc_list):
                le_ids.append(f"ctx{ctx_len}:{qid}")
                le_strata.append(f"ctx_{ctx_len}")
                le_scores.append(sc)
        return {
            "item_ids": le_ids,
            "strata": le_strata,
            "per_item_scores": le_scores,
            "mean_score": round(float(np.mean(le_scores)) if le_scores else 0.0, 6),
        }

    if kind == "ragtruth":
        items = list(loaded_data["items"])
        qdef = oe_dec.build_ragtruth_noul_qdef()
        enc_items = [engine.encode_item(oe_dec.build_ragtruth_state(it), qdef) for it in items]
        probs = [float(p) for p in engine.score_noul_batch(enc_items)]
        ev = oe_dec.evaluate_ragtruth_noul(items, probs)
        scores = [float(x) for x in (ev.get("per_item_scores") or [1.0 - abs(float(it.get("label", 0)) - p) for it, p in zip(items, probs)])]
        return {
            "item_ids": [str(it.get("id", f"rt_{i}")) for i, it in enumerate(items)],
            "strata": [str(it.get("task_type", "ragtruth")) for it in items],
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "clinc":
        pack = loaded_data["pack"]
        items = list(pack.get("items") or [])
        s1_qdef = oe_dec.build_clinc_stage1_qdef()
        s1_enc = [engine.encode_item({"text": str(it.get("text", ""))}, s1_qdef) for it in items]
        s1_probs = engine.score_choice_batch(s1_enc)
        domains = list(getattr(oe_dec, "CLINC_STAGE1_DOMAINS", None) or (s1_qdef.get("criteria") or {}).keys())
        s2_preds: list[tuple[str, Sequence[float]] | None] = []
        for it, pr in zip(items, s1_probs):
            best_idx = int(np.argmax(np.asarray(pr)))
            dom = str(domains[best_idx]) if best_idx < len(domains) else "out_of_scope"
            if dom == "out_of_scope":
                s2_preds.append(None)
            else:
                s2_qdef = oe_dec.build_clinc_stage2_qdef(dom)
                s2_pr = engine.score_choice_batch([engine.encode_item({"text": str(it.get("text", ""))}, s2_qdef)])[0]
                s2_preds.append((dom, s2_pr))
        ev = oe_dec.evaluate_clinc_two_stage(items, s1_probs, s2_preds)
        scores = [
            float(x)
            for x in (ev.get("per_item_scores") or [ev.get("end_to_end_151_acc", 0.0)] * len(items))
        ]
        return {
            "item_ids": [str(it.get("id", f"cl_{i}")) for i, it in enumerate(items)],
            "strata": ["out_of_scope" if it.get("is_oos") else "in_scope" for it in items],
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "reward_bench_2":
        items = list(loaded_data["items"])
        qdef = oe_dec.build_rewardbench2_score_qdef()
        cand_probs: list[list[list[float]]] = []
        for it in items:
            cands = list(it.get("candidates") or [])
            enc = [engine.encode_item({"prompt": str(it.get("prompt", "")), "response": str(c)}, qdef) for c in cands]
            cand_probs.append([list(p) for p in engine.score_choice_batch(enc)])
        ev = oe_dec.evaluate_reward_bench_2(items, cand_probs)
        scores = [
            float(x)
            for x in (ev.get("per_item_scores") or [ev.get("macro_best_of_4_acc", 0.0)] * len(items))
        ]
        return {
            "item_ids": [str(it.get("id", f"rb2_{i}")) for i, it in enumerate(items)],
            "strata": [str(it.get("subset", "reward_bench_2")) for it in items],
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    if kind == "ocr":
        pages = list(loaded_data["pages"])
        preds: list[str] = []
        for pg in pages:
            src = pg.get("pdf_path") or pg.get("image_path")
            if src is None or not Path(str(src)).is_file():
                raise FileNotFoundError(
                    f"Missing OCR source file for page {pg.get('id')!r}: {src!r}"
                )
            src_str = str(src)
            if src_str.lower().endswith(".pdf") and callable(getattr(engine, "ocr_pdf", None)):
                res = engine.ocr_pdf(src_str, page_indices=[0])
                if isinstance(res, Sequence):
                    preds.append("\n".join(str(getattr(r, "text", r)) for r in res))
                else:
                    preds.append(str(getattr(res, "text", res)))
            elif not src_str.lower().endswith(".pdf") and callable(getattr(engine, "ocr_image", None)):
                res = engine.ocr_image(src_str)
                preds.append(str(getattr(res, "text", res)))
            else:
                raise RuntimeError(
                    f"OCR engine {type(engine).__name__} cannot process source {src_str!r}"
                )
        ev = oe_ocr.evaluate_olmocr_bench(pages, preds)
        scores = [float(v) * float(s) for v, s in zip(ev["per_item_valid"], ev["per_item_scores"])]
        return {
            "item_ids": [str(pg.get("id", f"ocr_{i}")) for i, pg in enumerate(pages)],
            "strata": [str(pg.get("category", "ocr")) for pg in pages],
            "per_item_scores": scores,
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
        }

    raise ValueError(f"Unsupported live Layer-C suite kind {kind!r} for {suite_name!r}")


def _run_layer_c_live(
    pkg: str,
    engine: Any,
    *,
    triage_order: str,
    host_info: Mapping[str, Any],
    lock_doc: Mapping[str, Any],
    seed: int,
    stock_cache_key: str | StockCacheKey | None,
    refresh_stock_baseline: bool,
    local_cache_dir: str | Path | None,
    committed_baselines_dir: str | Path | None,
    dataset_loader: Callable[[str, int], Mapping[str, Any]] | None = None,
    dev_depth: str = "fast",
) -> dict[str, Any]:
    """Run real live Layer-C pinned MINCE canary evaluation & offline stock_cache diffing."""
    t0 = time.perf_counter()
    norm_depth = normalize_dev_depth(dev_depth)
    host_mem_gb = float(host_info["mem_gb"])
    benchmarks_cfg = lock_doc.get("benchmarks") or {}
    suite_names = resolve_layer_c_suites(pkg, lock_doc, dev_depth=norm_depth)

    stock_hit = lookup_offline_stock_baseline(
        pkg,
        stock_cache_key=stock_cache_key,
        chip=str(host_info.get("brand", "")),
        refresh=refresh_stock_baseline,
        local_cache_dir=local_cache_dir,
        committed_baselines_dir=committed_baselines_dir,
    )

    candidate_suites: dict[str, dict[str, Any]] = {}
    paired_suites: dict[str, dict[str, Any]] = {}
    suite_load_errors: dict[str, str] = {}

    for sname in suite_names:
        bcfg = benchmarks_cfg.get(sname) or {}
        stage1_n = int(bcfg.get("stage1_n") or bcfg.get("full_n") or 64)
        try:
            loaded = (
                dataset_loader(sname, stage1_n)
                if dataset_loader is not None
                else _default_layer_c_suite_loader(sname, stage1_n=stage1_n, local_files_only=True)
            )
            scored = _score_live_suite_on_engine(
                pkg,
                sname,
                loaded,
                engine,
                host_mem_gb=host_mem_gb,
                triage_order=triage_order,
                seed=seed,
            )
        except Exception as exc:
            suite_load_errors[sname] = f"{type(exc).__name__}: {exc}"
            continue

        cand_scores = list(scored["per_item_scores"])
        candidate_suites[sname] = {
            "n_items": len(cand_scores),
            "mean_score": scored["mean_score"],
            "per_item_scores": cand_scores,
            "item_ids": scored["item_ids"],
            "strata": scored["strata"],
        }
        base_scores = extract_stock_suite_scores(stock_hit, sname)
        if base_scores is not None and len(base_scores) >= len(cand_scores) and cand_scores:
            paired_suites[sname] = {
                "item_ids": scored["item_ids"],
                "strata": scored["strata"],
                "cluster_ids": scored["strata"],
                "baseline_scores": base_scores[: len(cand_scores)],
                "candidate_scores": cand_scores,
                "small_pool_full_eval": bool(bcfg.get("small_pool_full_eval", False)),
            }

    # Always run Qwen3 nested-array strict JSON pins when evaluating fast-qwen3.
    pins = lock_doc.get("regression_pins") or {}
    qwen3_pin_results: list[dict[str, Any]] = []
    if pkg == "fast-qwen3" and hasattr(engine, "generate"):
        na_cases = (pins.get("qwen3_nested_array_json_pins") or {}).get("cases") or []
        for case in na_cases:
            gen = _call_with_supported_kwargs(
                engine.generate,
                f"Extract into strict JSON matching the schema:\n{case['source_text']}",
                json_schema=case["json_schema"],
                max_tokens=256,
                temperature=0.0,
            )
            parsed = getattr(gen, "parsed", None)
            valid_schema = bool(getattr(gen, "valid_schema", False))
            qwen3_pin_results.append(
                {
                    "id": case["id"],
                    "valid_schema": valid_schema,
                    "exact_match": parsed == case.get("expected"),
                }
            )

    ipt_status = evaluate_ipt_canary_slot(lock_doc)
    is_gating = triage_order == "exchangeable"

    if paired_suites:
        out = evaluate_layer_c_suites(
            paired_suites,
            triage_order=triage_order,
            seed=seed,
        )
        out["stock_baseline_status"] = "cache_hit"
        if stock_hit is not None:
            out["stock_cache_source"] = stock_hit.get("cache_source")
            out["stock_cache_path"] = stock_hit.get("cache_path")
        out["candidate_suites"] = candidate_suites
    else:
        # Never claim PASS without a cached baseline or evaluated suites!
        verdict = "TRIAGE_ONLY" if not is_gating else ("NO_BASELINE" if candidate_suites else "WARN")
        reasons: list[str] = []
        if not candidate_suites and suite_load_errors:
            reasons.append(f"No Layer-C suites could be loaded offline: {suite_load_errors}")
        else:
            reasons.append(
                "Candidate canary suites executed and scored, but no matching offline stock_cache "
                "baseline was found (NO_BASELINE; run stock baseline capture or pass --stock-cache-key)."
            )
        out = {
            "layer": "C",
            "verdict": verdict,
            "triage_order": triage_order,
            "gating": is_gating,
            "triage_only": not is_gating,
            "fwer_guarantee": False,
            "stock_baseline_status": "cache_hit_no_suite_match" if stock_hit is not None else "cache_miss",
            "bb_edge_holm": None,
            "suites": candidate_suites,
            "candidate_suites": candidate_suites,
            "reasons": reasons,
        }

    if suite_load_errors:
        out["suite_load_errors"] = suite_load_errors
    out["dev_depth"] = norm_depth
    out["ipt_canary_slot"] = ipt_status
    out["wall_sec"] = round(time.perf_counter() - t0, 4)

    if qwen3_pin_results:
        out["qwen3_nested_array_json_pins"] = qwen3_pin_results
        if not all(r["valid_schema"] for r in qwen3_pin_results) and is_gating:
            out["verdict"] = "KILL"
            out.setdefault("reasons", []).append("Qwen3 nested-array JSON regression pin failed schema validation.")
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
    dev_depth: str = "fast",
    stock_cache_key: str | StockCacheKey | None = None,
    refresh_stock_baseline: bool = False,
    public_python: str | Path | None = None,
    pplx_mlx_path: str | Path | None = None,
    stock_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
    gpu_lock_path: str | Path | None = None,
    advisory_gates: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Spawn a fresh isolated child Python worker for one layer (`fast-qwen4`/`fast-gpt-oss` <36 GB)."""
    norm_depth = normalize_dev_depth(dev_depth)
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
        "--dev-depth",
        norm_depth,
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
    if stock_cache_key is not None:
        key_str = stock_cache_key.digest() if isinstance(stock_cache_key, StockCacheKey) else str(stock_cache_key)
        cmd.extend(["--stock-cache-key", key_str])
    if refresh_stock_baseline:
        cmd.append("--refresh-stock-baseline")
    if public_python is not None:
        cmd.extend(["--public-python", str(public_python)])
    if pplx_mlx_path is not None:
        cmd.extend(["--pplx-mlx-path", str(pplx_mlx_path)])
    if stock_cache_dir is not None:
        cmd.extend(["--stock-cache-dir", str(stock_cache_dir)])
    if committed_baselines_dir is not None:
        cmd.extend(["--committed-baselines-dir", str(committed_baselines_dir)])
    if gpu_lock_path is not None:
        cmd.extend(["--gpu-lock-path", str(gpu_lock_path)])
    if advisory_gates:
        cmd.append("--advisory-gates")
    if dry_run:
        cmd.append("--dry-run")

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
# Public Callable Orchestrator (`run_dev_loop`), Markdown Renderer & CLI (`main`)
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
            if name not in SUPPORTED_DEV_LOOP_PACKAGE_SET:
                raise ValueError(
                    f"Unsupported dev-loop package {name!r}; expected one of {SUPPORTED_DEV_LOOP_PACKAGES} or 'all'"
                )
            if name not in out:
                out.append(name)
    if not out:
        raise ValueError("At least one package must be requested")
    return out


def render_dev_loop_markdown(receipt: Mapping[str, Any]) -> str:
    """Render a crisp Markdown summary table for a Tri-Modal dev-loop receipt."""
    mode_tag = "DRY-RUN" if receipt.get("dry_run") else "LIVE"
    gating_tag = "GATING" if receipt.get("gating") else "TRIAGE-ONLY (non-gating)"
    lines = [
        f"# fast-silicon Tri-Modal Dev-Loop Report ({mode_tag})",
        "",
        f"- **Verdict:** `{receipt.get('verdict')}` ({gating_tag})",
        f"- **Track:** `{receipt.get('track')}` | **Depth:** `{receipt.get('dev_depth', 'fast')}` | **Order:** `{receipt.get('triage_order')}` | **Layers:** `{','.join(receipt.get('layers') or ())}`",
        f"- **Host:** `{(receipt.get('host') or {}).get('brand', 'unknown')}` (`{(receipt.get('host') or {}).get('mem_gb', '?')} GiB`) | **Total Wall:** `{receipt.get('total_wall_sec')} s`",
        f"- **Lock SHA-256:** `{str(receipt.get('lock_sha256', ''))[:16]}`",
        "",
        "| Package | Isolation | Budget (s) | Wall (s) | Layer A | Layer B | Layer C | Verdict |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]
    for rec in receipt.get("packages") or ():
        lyrs = rec.get("layers") or {}
        la = (lyrs.get("A") or {}).get("verdict", "-")
        lb = (lyrs.get("B") or {}).get("verdict", "-")
        lc = (lyrs.get("C") or {}).get("verdict", "-")
        lines.append(
            f"| `{rec['package']}` | `{rec['isolation_mode']}` | {float(rec['budget_sec']):.0f} | "
            f"{float(rec['wall_sec']):.3f} | `{la}` | `{lb}` | `{lc}` | **`{rec['verdict']}`** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_dev_loop(
    packages: str | Sequence[str] = ("fast-gemma4",),
    *,
    layers: str | Sequence[str] = ("A", "B", "C"),
    track: str = "kernel_parity",
    isolation: str = "auto",
    triage_order: str = "exchangeable",
    dev_depth: str = "fast",
    lockfile: str | Path | None = None,
    ref_dir: str | Path | None = None,
    capture_ref: bool = False,
    stock_cache_key: str | StockCacheKey | None = None,
    refresh_stock_baseline: bool = False,
    public_python: str | Path | None = None,
    pplx_mlx_path: str | Path | None = None,
    stock_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
    host_mem_gb: float | None = None,
    long_ctx: int | None = None,
    use_queue: bool = False,
    gpu_lock_path: str | Path | None = None,
    dry_run: bool = False,
    advisory_gates: bool = False,
    seed: int = 20261209,
    output: str | Path | None = None,
    markdown_out: str | Path | None = None,
    engine_factory: Callable[[str], Any] | None = None,
    dataset_loader: Callable[[str, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the Tri-Modal `<60 s` inner-loop across requested packages and layers."""
    t_start = time.perf_counter()
    pkg_list = _parse_packages(packages)
    layer_tuple = _parse_csv_layers(layers)
    norm_track = normalize_kl_track(track)
    norm_depth = normalize_dev_depth(dev_depth)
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
                    track=norm_track,
                    isolation_mode=iso_mode,
                    triage_order=triage_order,
                    dev_depth=norm_depth,
                    host_info=host_info,
                    lock_doc=lock_doc,
                    lock_sha=lock_sha,
                    seed=seed,
                    long_ctx=long_ctx,
                    stock_cache_key=stock_cache_key,
                    refresh_stock_baseline=refresh_stock_baseline,
                    local_cache_dir=stock_cache_dir,
                    committed_baselines_dir=committed_baselines_dir,
                )
            )
            continue

        t_pkg = time.perf_counter()
        budget_sec = resolve_budget_sec(iso_mode)
        layer_reports: dict[str, Any] = {}
        swap_info_captured: Any = None
        with gpu_validation_lock(
            lock_path=gpu_lock_path,
            label=f"dev_loop:{pkg}",
            use_queue=bool(use_queue),
            est_sec=budget_sec,
        ) as swap_info:
            swap_info_captured = swap_info
            if iso_mode == "isolated" and engine_factory is None:
                for lyr in layer_tuple:
                    layer_reports[lyr] = _run_isolated_layer_subprocess(
                        pkg,
                        lyr,
                        track=norm_track,
                        triage_order=triage_order,
                        dev_depth=norm_depth,
                        lock_path=eff_lock_path,
                        ref_dir=eff_ref_dir,
                        capture_ref=capture_ref,
                        host_mem_gb=eff_mem_gb,
                        long_ctx=long_ctx,
                        seed=seed,
                        stock_cache_key=stock_cache_key,
                        refresh_stock_baseline=refresh_stock_baseline,
                        public_python=public_python,
                        pplx_mlx_path=pplx_mlx_path,
                        stock_cache_dir=stock_cache_dir,
                        committed_baselines_dir=committed_baselines_dir,
                        gpu_lock_path=gpu_lock_path,
                        advisory_gates=advisory_gates,
                    )
            else:
                with _gpu_worker_session(use_wired_limit=(engine_factory is None)):
                    factory = engine_factory if engine_factory is not None else _load_live_engine
                    engine = factory(pkg)
                    try:
                        if "A" in layer_tuple:
                            layer_reports["A"] = _run_layer_a_live(
                                pkg,
                                engine,
                                track=norm_track,
                                lock_doc=lock_doc,
                                lock_sha=lock_sha,
                                ref_dir=eff_ref_dir,
                                capture_ref=capture_ref,
                                dev_depth=norm_depth,
                            )
                            _clear_mlx_cache()
                        if "B" in layer_tuple:
                            layer_reports["B"] = _run_layer_b_live(
                                pkg,
                                engine,
                                host_info=host_info,
                                lock_doc=lock_doc,
                                long_ctx=long_ctx,
                                dev_depth=norm_depth,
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
                                refresh_stock_baseline=refresh_stock_baseline,
                                local_cache_dir=stock_cache_dir,
                                committed_baselines_dir=committed_baselines_dir,
                                dataset_loader=dataset_loader,
                                dev_depth=norm_depth,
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
        elif "NO_BASELINE" in verdicts:
            overall = "NO_BASELINE"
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
                "dev_depth": norm_depth,
                "isolation_mode": iso_mode,
                "budget_sec": budget_sec,
                "wall_sec": wall_sec,
                "within_budget": wall_sec <= budget_sec,
                "swap_delta_mib": _extract_swap_delta_mib(swap_info_captured),
                "lock_sha256": lock_sha,
                "track": norm_track,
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
    elif "NO_BASELINE" in pkg_verdicts:
        final_verdict = "NO_BASELINE"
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
        "advisory_gates": bool(advisory_gates),
        "dev_depth": norm_depth,
        "layers": list(layer_tuple),
        "track": norm_track,
        "isolation_requested": isolation,
        "triage_order": triage_order,
        "gating": triage_order == "exchangeable",
        "triage_only": triage_order != "exchangeable",
        "use_queue": bool(use_queue),
        "refresh_stock_baseline": bool(refresh_stock_baseline),
        "lockfile": str(eff_lock_path.name),
        "lock_sha256": lock_sha,
        "host": host_info,
        "total_wall_sec": round(time.perf_counter() - t_start, 4),
        "verdict": final_verdict,
        "packages": pkg_reports,
    }
    if public_python is not None:
        receipt["public_python"] = str(public_python)
    if pplx_mlx_path is not None:
        receipt["pplx_mlx_path"] = str(pplx_mlx_path)

    if output is not None:
        out_path = Path(output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if markdown_out is not None:
        md_path = Path(markdown_out).expanduser().resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_dev_loop_markdown(receipt), encoding="utf-8")

    return receipt


def format_terminal_summary(receipt: Mapping[str, Any]) -> str:
    """Format a compact terminal summary table for a dev-loop receipt."""
    mode_tag = "DRY-RUN" if receipt.get("dry_run") else "LIVE"
    gating_tag = "GATING" if receipt.get("gating") else "TRIAGE-ONLY (non-gating)"
    lines = [
        f"fast-silicon dev-loop [{mode_tag}] verdict={receipt.get('verdict')} "
        f"depth={receipt.get('dev_depth', 'fast')} track={receipt.get('track')} "
        f"order={receipt.get('triage_order')} ({gating_tag}) "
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
        "--dev-layers",
        dest="layers",
        default="A,B,C",
        help="Comma-separated subset of A,B,C (default: A,B,C).",
    )
    p.add_argument(
        "--track",
        "--kl-track",
        dest="track",
        choices=tuple(sorted(TRACK_ALIASES.keys())),
        default="kernel_parity",
        help="Calibrated Stage-1 Layer-A KL track: kernel|kernel_parity|quant|quantization|auto|batch_invariance_v2|gate_v2.",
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
    p.add_argument(
        "--dev-depth",
        choices=VALID_DEV_DEPTHS,
        default="fast",
        help="Dev-loop depth: fast (<60s default inner-loop) or full (24 TASA + full decode + all suites).",
    )
    p.add_argument("--lockfile", default=None, help="Path to dev_loop_canaries.lock.json.")
    p.add_argument("--ref-dir", default=None, help="Directory for Layer-A reference logits/embeddings.")
    p.add_argument("--capture-ref", action="store_true", help="Capture and persist Layer-A reference artifacts.")
    p.add_argument("--stock-cache-key", default=None, help="Explicit 64-char SHA-256 stock_cache key.")
    p.add_argument(
        "--refresh-stock-baseline",
        action="store_true",
        default=False,
        help="Bypass offline stock_cache lookup and report cache refresh state.",
    )
    p.add_argument("--public-python", default=None, help="Optional public baseline Python path (Wave 2D parity).")
    p.add_argument("--pplx-mlx-path", default=None, help="Optional pplx-context-mlx checkout path (Wave 2D parity).")
    p.add_argument("--stock-cache-dir", default=None, help="Override local stock_cache directory.")
    p.add_argument("--committed-baselines-dir", default=None, help="Override committed baselines directory.")
    p.add_argument("--host-mem-gb", type=float, default=None, help="Override detected host RAM (GiB).")
    p.add_argument("--long-ctx", type=int, default=None, help="Override Layer-B long-context prompt length (8192/16384).")
    p.add_argument(
        "--use-queue",
        action="store_true",
        default=False,
        help="Opt into SJF GPU queue inside gpu_validation_lock (default: False).",
    )
    p.add_argument(
        "--gpu-lock-path",
        default=None,
        help="Optional explicit GPU validation lock path (e.g. /tmp/m5_gpu_validation.lock).",
    )
    p.add_argument(
        "--advisory-gates",
        action="store_true",
        default=False,
        help="Record gate verdicts without failing process exit code on KILL.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run end-to-end CPU dry-run with zero MLX imports and zero model downloads.",
    )
    p.add_argument("--seed", type=int, default=20261209, help="Deterministic stratification seed.")
    p.add_argument("--output", "--json-out", dest="output", default=None, help="Optional JSON receipt output path.")
    p.add_argument("--markdown-out", default=None, help="Optional Markdown summary report output path.")
    p.add_argument("--json", dest="emit_json", action="store_true", help="Emit full JSON receipt to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning `0` on PASS/WARN/DRY-RUN/TRIAGE_ONLY/advisory, `2` on KILL."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    receipt = run_dev_loop(
        packages=args.packages,
        layers=args.layers,
        track=args.track,
        isolation=args.isolation,
        triage_order=args.triage_order,
        dev_depth=args.dev_depth,
        lockfile=args.lockfile,
        ref_dir=args.ref_dir,
        capture_ref=bool(args.capture_ref),
        stock_cache_key=args.stock_cache_key,
        refresh_stock_baseline=bool(args.refresh_stock_baseline),
        public_python=args.public_python,
        pplx_mlx_path=args.pplx_mlx_path,
        stock_cache_dir=args.stock_cache_dir,
        committed_baselines_dir=args.committed_baselines_dir,
        host_mem_gb=args.host_mem_gb,
        long_ctx=args.long_ctx,
        use_queue=bool(args.use_queue),
        gpu_lock_path=args.gpu_lock_path,
        dry_run=bool(args.dry_run),
        advisory_gates=bool(args.advisory_gates),
        seed=int(args.seed),
        output=args.output,
        markdown_out=args.markdown_out,
    )
    if args.emit_json:
        print(json.dumps(receipt, indent=2))
    else:
        print(format_terminal_summary(receipt))
    if receipt.get("verdict") == "KILL" and not args.advisory_gates:
        return 2
    return 0


__all__ = [
    "BlockLockGeometry",
    "DEFAULT_LOCK_PATH",
    "DEFAULT_REF_DIR",
    "DEV_LOOP_DECISION_PACKAGES",
    "DEV_LOOP_ENCODER_PACKAGES",
    "DEV_LOOP_LARGE_MODEL_PACKAGES",
    "DEV_LOOP_LLM_PACKAGES",
    "DEV_LOOP_OCR_PACKAGES",
    "GIB_TO_DECIMAL_GB",
    "KLGateThresholds",
    "LARGE_MODEL_ISOLATION_MEM_THRESHOLD_GB",
    "LAYER_A_FAST_DOMAIN_QUOTAS",
    "LAYER_A_FAST_NEEDLE_TOKENS",
    "LAYER_A_TRACK_THRESHOLDS",
    "LIVE_ENGINE_REGISTRY",
    "SUPPORTED_DEV_LOOP_PACKAGES",
    "SUPPORTED_DEV_LOOP_PACKAGE_SET",
    "TARGET_BUDGET_SEC",
    "TRACK_ALIASES",
    "VALID_DEV_DEPTHS",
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
    "normalize_dev_depth",
    "normalize_kl_track",
    "render_dev_loop_markdown",
    "resolve_budget_sec",
    "resolve_isolation_mode",
    "resolve_kl_thresholds",
    "resolve_layer_b_mem_fraction",
    "resolve_layer_c_suites",
    "resolve_live_engine_class",
    "run_dev_loop",
    "save_layer_a_reference",
    "select_layer_a_tasa_prefixes",
]

if __name__ == "__main__":
    raise SystemExit(main())
