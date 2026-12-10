"""One-command Apple Silicon roofline + human-outcome hardware benchmark CLI (`fs-6wje`, Part A).

Clean-room synthesis delivering:
  1. Exact Apple Silicon hardware identity & M1-M5 DRAM/compute roofline utilization
     (delegating M4/M5 profiles directly to `fast_shared.hw_check` and `fast_shared.roofline`).
  2. Real C++17 NEON SIMD `cpu_retrieval` workload (`CompactRetrievalIndex` + `BM25Index` +
     `HybridRetrievalPipeline`) on a deterministic 100K-scale seeded corpus with zero GPU lock.
  3. Plain-English human wall-clock outcome cards alongside Row-61 benchmark hygiene:
     `locked_swap_window().finalize()`, `peak_phys_footprint_gb`, `end_phys_footprint_gb`,
     quiescence checks, `chain_ops >= 16` (zero unchained DCE loops), and deterministic
     output SHA-256 parity verification.
  4. Fail-closed receipt emission: refuses to write JSON/Markdown receipts if
     `swap_delta_mib > 0`, `parity_pass` fails, `finalized` is False, or (by default)
     host quiescence fails.

Target promotion seam: `packages/fast-shared/src/fast_shared/hw_bench_cli.py`
Console entrypoint: `fast-silicon-bench`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from fast_shared.agx_telemetry import (
    AgxTelemetryWindow,
    compute_soc_energy_metrics,
    gpu_dvfs_prewarm,
    warm_agx_telemetry,
)
from fast_shared.bench import (
    check_roofline_bw_sanity,
    check_system_quiescence,
    get_unified_memory_footprint,
    locked_swap_window,
    wired_limit,
)
from fast_shared.hw_check import (
    SUPPORTED_APPLE_SILICON_PROFILES,
    default_roofline_ceilings,
    probe_host_hardware,
    supports_apple10_nax,
    supports_metal4_bf16,
    supports_metal4_fp16,
)
from fast_shared.hybrid_retrieval import BM25Index, HybridRetrievalPipeline
from fast_shared.retrieval_index import CompactRetrievalIndex
from fast_shared.roofline import (
    build_engine_rooflines,
    compute_model_roofline,
    measure_dram_bw,
    resolve_slc_rotation_policy,
)
from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes

SCHEMA_VERSION: str = "fast-silicon.hw_bench.v1"
VALID_PROFILES: tuple[str, ...] = (
    "cpu_retrieval",
    "roofline_only",
    "embeddings",
    "json_extract",
    "ocr",
    "full",
)
MIN_CHAIN_OPS: int = 16
MIN_GPU_PEAK_MHZ_PCT: float = 80.0
_ALLOWED_SOC_COMPONENTS: frozenset[str] = frozenset({"ane", "cpu", "dram", "gpu", "gpu_sram"})
DEFAULT_CPU_LOCK_PATH: Path = Path(tempfile.gettempdir()) / "fast_silicon_cpu_bench.lock"
DEFAULT_M4_GPU_LOCK_PATH: Path = Path("/tmp/m4_gpu_validation.lock")
DEFAULT_M5_GPU_LOCK_PATH: Path = Path("/tmp/m5_gpu_validation.lock")
_M5_BRAND_RE = re.compile(r"\bm5\b", re.IGNORECASE)


def _probe_host_cpu_brand_stdlib() -> str:
    """Best-effort pure-stdlib macOS chip brand probe (zero MLX import)."""
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
    except Exception:
        return ""


def resolve_default_gpu_lock_path(
    hw: Mapping[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve chip-aware default GPU validation lock path (zero MLX import).

    Priority:
      1. Inherited `FAST_SILICON_GPU_LOCK_HELD_PATH` environment variable (if non-empty).
      2. M5-family chip (`M5`, `M5 Pro`, `M5 Max`, `M5 Ultra`) -> `/tmp/m5_gpu_validation.lock`.
      3. All other hosts (M1-M4 / fallback) -> `/tmp/m4_gpu_validation.lock`.
    """
    source = os.environ if env is None else env
    held_path = str(source.get("FAST_SILICON_GPU_LOCK_HELD_PATH", "") or "").strip()
    if held_path:
        return Path(held_path)

    chip_family = ""
    brand = ""
    if hw is not None:
        chip_family = str(hw.get("chip_family") or "").strip()
        brand = str(hw.get("brand") or "").strip()
    if not chip_family and not brand:
        brand = _probe_host_cpu_brand_stdlib()

    if chip_family.lower().startswith("m5") or bool(_M5_BRAND_RE.search(brand)):
        return DEFAULT_M5_GPU_LOCK_PATH
    return DEFAULT_M4_GPU_LOCK_PATH


DEFAULT_GPU_LOCK_PATH: Path = resolve_default_gpu_lock_path()

# Supplemental M1-M3 Apple Silicon reference profiles.
# M4/M5 chips ALWAYS resolve from `fast_shared.hw_check.SUPPORTED_APPLE_SILICON_PROFILES`
# and `fast_shared.hw_check.default_roofline_ceilings` (zero duplication).
SUPPLEMENTAL_M1_M3_PROFILES: dict[str, dict[str, Any]] = {
    "Apple M1": {
        "chip_family": "M1",
        "gpu_family": "Apple7",
        "has_nax": False,
        "nominal_bw_gbs": 68.25,
        "empirical_dram_gbs": 55.0,
        "empirical_gpu_tf": 2.6,
        "ane_cores": 16,
    },
    "Apple M1 Pro": {
        "chip_family": "M1 Pro",
        "gpu_family": "Apple7",
        "has_nax": False,
        "nominal_bw_gbs": 200.0,
        "empirical_dram_gbs": 160.0,
        "empirical_gpu_tf": 5.2,
        "ane_cores": 16,
    },
    "Apple M1 Max": {
        "chip_family": "M1 Max",
        "gpu_family": "Apple7",
        "has_nax": False,
        "nominal_bw_gbs": 400.0,
        "empirical_dram_gbs": 320.0,
        "empirical_gpu_tf": 10.4,
        "ane_cores": 16,
    },
    "Apple M1 Ultra": {
        "chip_family": "M1 Ultra",
        "gpu_family": "Apple7",
        "has_nax": False,
        "nominal_bw_gbs": 800.0,
        "empirical_dram_gbs": 640.0,
        "empirical_gpu_tf": 20.8,
        "ane_cores": 32,
    },
    "Apple M2": {
        "chip_family": "M2",
        "gpu_family": "Apple8",
        "has_nax": False,
        "nominal_bw_gbs": 100.0,
        "empirical_dram_gbs": 80.0,
        "empirical_gpu_tf": 3.6,
        "ane_cores": 16,
    },
    "Apple M2 Pro": {
        "chip_family": "M2 Pro",
        "gpu_family": "Apple8",
        "has_nax": False,
        "nominal_bw_gbs": 200.0,
        "empirical_dram_gbs": 160.0,
        "empirical_gpu_tf": 6.8,
        "ane_cores": 16,
    },
    "Apple M2 Max": {
        "chip_family": "M2 Max",
        "gpu_family": "Apple8",
        "has_nax": False,
        "nominal_bw_gbs": 400.0,
        "empirical_dram_gbs": 320.0,
        "empirical_gpu_tf": 13.6,
        "ane_cores": 16,
    },
    "Apple M2 Ultra": {
        "chip_family": "M2 Ultra",
        "gpu_family": "Apple8",
        "has_nax": False,
        "nominal_bw_gbs": 800.0,
        "empirical_dram_gbs": 640.0,
        "empirical_gpu_tf": 27.2,
        "ane_cores": 32,
    },
    "Apple M3": {
        "chip_family": "M3",
        "gpu_family": "Apple9",
        "has_nax": False,
        "nominal_bw_gbs": 100.0,
        "empirical_dram_gbs": 80.0,
        "empirical_gpu_tf": 4.1,
        "ane_cores": 16,
    },
    "Apple M3 Pro": {
        "chip_family": "M3 Pro",
        "gpu_family": "Apple9",
        "has_nax": False,
        "nominal_bw_gbs": 150.0,
        "empirical_dram_gbs": 120.0,
        "empirical_gpu_tf": 7.4,
        "ane_cores": 16,
    },
    "Apple M3 Max": {
        "chip_family": "M3 Max",
        "gpu_family": "Apple9",
        "has_nax": False,
        "nominal_bw_gbs": 400.0,
        "empirical_dram_gbs": 320.0,
        "empirical_gpu_tf": 16.4,
        "ane_cores": 16,
    },
}

# Reference model configs for zero-download first-principles decode ceiling projections.
# Pure analytical physics via `fast_shared.roofline.compute_model_roofline` (0 weights loaded).
_REFERENCE_ROOFLINE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "name": "Qwen3.5-4B (4-bit)",
        "weight_bytes": int(2.65e9),
        "config": {
            "num_hidden_layers": 36,
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 151936,
            "tie_word_embeddings": True,
        },
    },
    {
        "name": "Qwen3.5-35B-A3B MoE (4-bit)",
        "weight_bytes": int(19.6e9),
        "non_expert_weight_bytes": int(1.65e9),
        "config": {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "intermediate_size": 768,
            "moe_intermediate_size": 768,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 151936,
            "tie_word_embeddings": False,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_shared_experts": 1,
            "shared_expert_intermediate_size": 768,
        },
    },
)

_RETRIEVAL_WARMED: bool = False


class BenchmarkGateError(RuntimeError):
    """Raised when a fail-closed benchmark hygiene or parity gate rejects receipt emission."""

    def __init__(self, reasons: Sequence[str], *, receipt: dict[str, Any] | None = None) -> None:
        self.reasons: list[str] = [str(r) for r in reasons]
        self.receipt: dict[str, Any] | None = receipt
        super().__init__("Fail-closed benchmark gate rejected receipt: " + "; ".join(self.reasons))


def _match_m4_m5_profile_name(brand: str) -> str | None:
    if brand in SUPPORTED_APPLE_SILICON_PROFILES:
        return brand
    low = brand.lower()
    for name in ("Apple M5 Max", "Apple M5 Pro", "Apple M5", "Apple M4 Max", "Apple M4 Pro", "Apple M4"):
        if name.lower() in low:
            return name
    return None


def _match_m1_m3_profile_name(brand: str) -> str | None:
    if brand in SUPPLEMENTAL_M1_M3_PROFILES:
        return brand
    low = brand.lower()
    for name in (
        "Apple M3 Max",
        "Apple M3 Pro",
        "Apple M3",
        "Apple M2 Ultra",
        "Apple M2 Max",
        "Apple M2 Pro",
        "Apple M2",
        "Apple M1 Ultra",
        "Apple M1 Max",
        "Apple M1 Pro",
        "Apple M1",
    ):
        if name.lower() in low:
            return name
    return None


def resolve_silicon_roofline(hw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve M1-M5 silicon DRAM bandwidth and GPU TFLOPS ceilings.

    Delegates all M4/M5 chips directly to `fast_shared.hw_check.default_roofline_ceilings`
    and `SUPPORTED_APPLE_SILICON_PROFILES`; falls back to the supplemental M1-M3 table
    for earlier Apple Silicon Macs so every M1-M5 host receives accurate roofline bounds.
    """
    info = dict(hw) if hw is not None else probe_host_hardware()
    brand = str(info.get("brand") or "Unknown CPU")
    gpu_cores = info.get("gpu_cores")

    m45_name = _match_m4_m5_profile_name(brand)
    if m45_name is not None:
        prof = SUPPORTED_APPLE_SILICON_PROFILES[m45_name]
        emp_tf, emp_dram = default_roofline_ceilings(info)
        nom_dram = float(prof["nominal_bw_gbs"])
        if prof["chip_family"] in ("M4 Max", "M5 Max") and gpu_cores == 32:
            nom_dram = round(nom_dram * 0.75, 1)
        ridge = round((emp_tf * 1000.0) / max(emp_dram, 1.0), 1)
        return {
            "chip_profile": m45_name,
            "chip_family": str(prof["chip_family"]),
            "gpu_family": str(info.get("gpu_family") or prof["gpu_family"]),
            "has_nax": bool(prof["has_nax"]),
            "nominal_dram_gbs": round(nom_dram, 2),
            "empirical_dram_gbs": round(float(emp_dram), 2),
            "empirical_gpu_tf": round(float(emp_tf), 2),
            "empirical_ridge_flop_per_byte": ridge,
            "profile_source": "fast_shared.hw_check",
        }

    m13_name = _match_m1_m3_profile_name(brand)
    if m13_name is not None:
        prof = SUPPLEMENTAL_M1_M3_PROFILES[m13_name]
        emp_tf = float(prof["empirical_gpu_tf"])
        emp_dram = float(prof["empirical_dram_gbs"])
        nom_dram = float(prof["nominal_bw_gbs"])
        # Scale lower-bin M3 Max (30-core GPU uses 3/4 memory bus: 300 GB/s nominal).
        if prof["chip_family"] == "M3 Max" and gpu_cores == 30:
            emp_tf = round(emp_tf * 0.75, 2)
            emp_dram = round(emp_dram * 0.75, 1)
            nom_dram = round(nom_dram * 0.75, 1)
        ridge = round((emp_tf * 1000.0) / max(emp_dram, 1.0), 1)
        return {
            "chip_profile": m13_name,
            "chip_family": str(prof["chip_family"]),
            "gpu_family": str(info.get("gpu_family") or prof["gpu_family"]),
            "has_nax": False,
            "nominal_dram_gbs": round(nom_dram, 2),
            "empirical_dram_gbs": round(emp_dram, 2),
            "empirical_gpu_tf": round(emp_tf, 2),
            "empirical_ridge_flop_per_byte": ridge,
            "profile_source": "supplemental_m1_m3",
        }

    emp_tf, emp_dram = default_roofline_ceilings(info)
    ridge = round((emp_tf * 1000.0) / max(emp_dram, 1.0), 1)
    return {
        "chip_profile": brand,
        "chip_family": str(info.get("chip_family") or "Unknown"),
        "gpu_family": str(info.get("gpu_family") or "Unknown"),
        "has_nax": bool(supports_apple10_nax(info)),
        "nominal_dram_gbs": round(float(emp_dram) * 1.25, 2),
        "empirical_dram_gbs": round(float(emp_dram), 2),
        "empirical_gpu_tf": round(float(emp_tf), 2),
        "empirical_ridge_flop_per_byte": ridge,
        "profile_source": "fallback",
    }


def compute_roofline_utilization(
    measured_gbs: float,
    roofline: Mapping[str, Any],
    *,
    arithmetic_intensity: float | None = None,
) -> dict[str, Any]:
    """Compute % of empirical and nominal chip DRAM bandwidth roofline plus regime tag."""
    meas = float(measured_gbs)
    if not math.isfinite(meas) or meas < 0.0:
        raise ValueError(f"measured_gbs must be finite and >= 0, got {measured_gbs!r}")
    emp_dram = max(float(roofline.get("empirical_dram_gbs", 1.0)), 1e-6)
    nom_dram = max(float(roofline.get("nominal_dram_gbs", emp_dram)), 1e-6)
    ridge = float(roofline.get("empirical_ridge_flop_per_byte", 0.0))

    pct_emp = round((meas / emp_dram) * 100.0, 2)
    pct_nom = round((meas / nom_dram) * 100.0, 2)
    headroom = round(max(0.0, emp_dram - meas), 2)

    regime = "MEM-BW"
    if arithmetic_intensity is not None and ridge > 0.0:
        regime = "COMPUTE" if float(arithmetic_intensity) > ridge else "MEM-BW"

    return {
        "measured_gbs": round(meas, 2),
        "pct_of_empirical_dram_roofline": pct_emp,
        "pct_of_nominal_dram_roofline": pct_nom,
        "empirical_headroom_gbs": headroom,
        "regime": regime,
    }


def build_sanitized_hardware_summary(hw: Mapping[str, Any], roofline: Mapping[str, Any]) -> dict[str, Any]:
    """Extract PII-free Apple Silicon hardware & capability flags from `probe_host_hardware()`."""
    hw_dict = dict(hw)
    core_ai = hw_dict.get("core_ai") if isinstance(hw_dict.get("core_ai"), Mapping) else {}
    arm_feats = hw_dict.get("arm_features") if isinstance(hw_dict.get("arm_features"), Mapping) else {}

    return {
        "system": str(hw_dict.get("system") or platform.system()),
        "machine": str(hw_dict.get("machine") or platform.machine()),
        "brand": str(hw_dict.get("brand") or "Unknown CPU"),
        "chip_family": str(roofline.get("chip_family") or hw_dict.get("chip_family") or "Unknown"),
        "hw_model": str(hw_dict.get("hw_model") or "unknown"),
        "mem_gb": int(hw_dict.get("mem_gb") or 0),
        "cpu_cores": int(hw_dict.get("cpu_cores") or 0),
        "perf_cores": int(hw_dict["perf_cores"]) if hw_dict.get("perf_cores") is not None else None,
        "eff_cores": int(hw_dict["eff_cores"]) if hw_dict.get("eff_cores") is not None else None,
        "cpu_topology": str(hw_dict.get("cpu_topology") or "unknown"),
        "gpu_cores": int(hw_dict["gpu_cores"]) if hw_dict.get("gpu_cores") is not None else None,
        "gpu_family": str(roofline.get("gpu_family") or hw_dict.get("gpu_family") or "Unknown"),
        "ane_cores": int(hw_dict["ane_cores"]) if hw_dict.get("ane_cores") is not None else None,
        "ane_arch": str(hw_dict["ane_arch"]) if hw_dict.get("ane_arch") else None,
        "thunderbolt": str(hw_dict["thunderbolt"]) if hw_dict.get("thunderbolt") else None,
        "macos_version": str(hw_dict["macos_version"]) if hw_dict.get("macos_version") else None,
        "macos_build": str(hw_dict["macos_build"]) if hw_dict.get("macos_build") else None,
        "xcode_sdk_version": str(hw_dict["xcode_sdk_version"]) if hw_dict.get("xcode_sdk_version") else None,
        "python_version": platform.python_version(),
        "mlx_version": str(hw_dict["mlx_version"]) if hw_dict.get("mlx_version") else None,
        "mlx_architecture": str(hw_dict["mlx_architecture"]) if hw_dict.get("mlx_architecture") else None,
        "capabilities": {
            "supports_apple9": hw_dict.get("supports_apple9"),
            "supports_apple10": hw_dict.get("supports_apple10"),
            "supports_apple10_nax": bool(supports_apple10_nax(hw_dict)),
            "supports_metal4": hw_dict.get("supports_metal4"),
            "supports_metal4_fp16": bool(supports_metal4_fp16(hw_dict)),
            "supports_metal4_bf16": bool(supports_metal4_bf16(hw_dict)),
            "supports_placement_sparse": hw_dict.get("supports_placement_sparse"),
            "mlx_enable_tf32": bool(hw_dict.get("mlx_enable_tf32", True)),
            "mlx_metal_no_nax": bool(hw_dict.get("mlx_metal_no_nax", False)),
            "ane_available": bool((hw_dict.get("ane_cores") or 0) > 0),
            "coreai_export_ready": bool(core_ai.get("export_ready", False)),
            "coreai_runtime_ready": bool(core_ai.get("runtime_ready", False)),
            "arm_bf16": arm_feats.get("FEAT_BF16"),
            "arm_sme": arm_feats.get("FEAT_SME"),
            "arm_sme2": arm_feats.get("FEAT_SME2"),
        },
    }


def build_sanitized_agx_telemetry(
    raw_agx: Mapping[str, Any] | None,
    *,
    dvfs_prewarm_ms: float = 0.0,
    gpu_active_workload: bool = False,
    tokens: int | None = None,
) -> dict[str, Any]:
    """Build a PII-free AGX + total-SoC energy/DVFS telemetry summary (graceful `None` off-macOS)."""
    eff_prewarm = round(max(0.0, float(dvfs_prewarm_ms)), 2)
    if not isinstance(raw_agx, Mapping) or not bool(raw_agx.get("available")):
        return {
            "available": False,
            "gpu_active_workload": bool(gpu_active_workload),
            "dvfs_prewarm_ms": eff_prewarm,
            "elapsed_s": None,
            "active_mhz": None,
            "peak_mhz": None,
            "active_mhz_pct_of_peak": None,
            "active_frac": None,
            "cltm_clamped": None,
            "cltm_clamped_frac": None,
            "ivdm_throttles": None,
            "total_throttles": None,
            "spill_events": None,
            "spill_max_kib": None,
            "recovery_delta": None,
            "gpu_energy_j": None,
            "gpu_power_w": None,
            "gpu_j_per_tok": None,
            "gpu_sram_energy_j": None,
            "cpu_energy_j": None,
            "ane_energy_j": None,
            "dram_energy_j": None,
            "soc_energy_j": None,
            "soc_power_w": None,
            "soc_j_per_tok": None,
            "soc_energy_components": [],
            "sampler_overhead_ms": None,
        }

    def _opt_f(key: str, ndigits: int = 4) -> float | None:
        v = raw_agx.get(key)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        return round(fv, ndigits) if math.isfinite(fv) else None

    def _opt_i(key: str) -> int | None:
        v = raw_agx.get(key)
        if v is None or isinstance(v, bool) or not isinstance(v, int):
            return None
        return int(v)

    def _opt_b(key: str) -> bool | None:
        v = raw_agx.get(key)
        return bool(v) if isinstance(v, bool) else None

    active_mhz = _opt_f("active_mhz", 2)
    peak_mhz = _opt_f("peak_mhz", 2)
    pct_peak = _opt_f("active_mhz_pct_of_peak", 2)
    if pct_peak is None and active_mhz is not None and peak_mhz is not None and peak_mhz > 0.0:
        pct_peak = round((active_mhz / peak_mhz) * 100.0, 2)

    elapsed_s = _opt_f("elapsed_s", 6)
    gpu_j = _opt_f("gpu_energy_j", 6)
    gpu_w = _opt_f("gpu_power_w", 3)
    gpu_j_tok = _opt_f("gpu_j_per_tok", 6)
    soc_j = _opt_f("soc_energy_j", 6)
    soc_w = _opt_f("soc_power_w", 3)
    soc_j_tok = _opt_f("soc_j_per_tok", 6)
    cpu_j = _opt_f("cpu_energy_j", 6)
    ane_j = _opt_f("ane_energy_j", 6)
    dram_j = _opt_f("dram_energy_j", 6)
    gpu_sram_j = _opt_f("gpu_sram_energy_j", 6)

    # Backfill soc/j_per_tok from per-domain energies if caller passed raw domain Joules + tokens
    if (soc_j is None and any(x is not None for x in (cpu_j, ane_j, dram_j))) or (
        isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0 and (gpu_j_tok is None or soc_j_tok is None)
    ):
        derived = compute_soc_energy_metrics(
            gpu_energy_j=gpu_j,
            gpu_sram_energy_j=gpu_sram_j,
            cpu_energy_j=cpu_j,
            ane_energy_j=ane_j,
            dram_energy_j=dram_j,
            elapsed_s=elapsed_s or 0.0,
            tokens=tokens,
        )
        if gpu_w is None:
            gpu_w = derived["gpu_power_w"]
        if gpu_j_tok is None:
            gpu_j_tok = derived["gpu_j_per_tok"]
        if soc_j is None:
            soc_j = derived["soc_energy_j"]
        if soc_w is None:
            soc_w = derived["soc_power_w"]
        if soc_j_tok is None:
            soc_j_tok = derived["soc_j_per_tok"]

    raw_comps = raw_agx.get("soc_energy_components")
    comps = (
        sorted({str(c) for c in raw_comps if str(c) in _ALLOWED_SOC_COMPONENTS})
        if isinstance(raw_comps, (list, tuple, set, frozenset))
        else []
    )
    if not comps and soc_j is not None:
        comps = sorted(
            name
            for name, val in (
                ("cpu", cpu_j),
                ("gpu", gpu_j),
                ("gpu_sram", gpu_sram_j),
                ("ane", ane_j),
                ("dram", dram_j),
            )
            if val is not None
        )

    return {
        "available": True,
        "gpu_active_workload": bool(gpu_active_workload),
        "dvfs_prewarm_ms": eff_prewarm,
        "elapsed_s": elapsed_s,
        "active_mhz": active_mhz,
        "peak_mhz": peak_mhz,
        "active_mhz_pct_of_peak": pct_peak,
        "active_frac": _opt_f("active_frac", 4),
        "cltm_clamped": _opt_b("cltm_clamped"),
        "cltm_clamped_frac": _opt_f("cltm_clamped_frac", 4),
        "ivdm_throttles": _opt_i("ivdm_throttles"),
        "total_throttles": _opt_i("total_throttles"),
        "spill_events": _opt_i("spill_events"),
        "spill_max_kib": _opt_i("spill_max_kib"),
        "recovery_delta": _opt_i("recovery_delta"),
        "gpu_energy_j": gpu_j,
        "gpu_power_w": gpu_w,
        "gpu_j_per_tok": gpu_j_tok,
        "gpu_sram_energy_j": gpu_sram_j,
        "cpu_energy_j": cpu_j,
        "ane_energy_j": ane_j,
        "dram_energy_j": dram_j,
        "soc_energy_j": soc_j,
        "soc_power_w": soc_w,
        "soc_j_per_tok": soc_j_tok,
        "soc_energy_components": comps,
        "sampler_overhead_ms": _opt_f("sampler_overhead_ms", 3),
    }


def _resolve_safe_wired_cap_bytes(hw_raw: Mapping[str, Any], *, probe_gpu: bool) -> int:
    """Resolve unified-memory-safe Metal wired cap via `recommended_safe_wired_limit_bytes` (zero eager MLX)."""
    raw_mem = hw_raw.get("mem_bytes")
    if isinstance(raw_mem, int) and not isinstance(raw_mem, bool) and raw_mem > 0:
        host_bytes = raw_mem
    else:
        mem_gb = hw_raw.get("mem_gb")
        host_bytes = int(mem_gb) * (1024**3) if (isinstance(mem_gb, int) and not isinstance(mem_gb, bool) and mem_gb > 0) else 0

    rec_max_bytes = 0
    if probe_gpu:
        try:
            import mlx.core as mx

            dev = mx.device_info()
            if isinstance(dev, Mapping):
                rec_max_bytes = int(dev.get("max_recommended_working_set_size", 0) or 0)
                if host_bytes <= 0:
                    host_bytes = int(dev.get("memory_size", 0) or 0)
        except Exception:
            rec_max_bytes = 0
    if host_bytes <= 0:
        return 0
    return int(recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes))


def _categorize_quiescence_warnings(warnings: Sequence[str]) -> list[str]:
    """Convert raw `ps aux` contention warnings into PII-free category tags (zero paths/args)."""
    cats: set[str] = set()
    for line in warnings:
        low = str(line).lower()
        if any(tok in low for tok in ("chrome", "msedge", "edge", "arc", "firefox", "safari")):
            cats.add("browser")
        elif any(tok in low for tok in ("mlx", "pytest", "llama", "coreml", "python")):
            cats.add("compute_worker")
        elif any(tok in low for tok in ("mds", "mdworker", "backupd")):
            cats.add("os_indexing_or_backup")
        elif "windowserver" in low:
            cats.add("window_server")
        elif any(tok in low for tok in ("xcodebuild", "clang", "swift-frontend", "metal")):
            cats.add("compiler_toolchain")
        else:
            cats.add("high_cpu_process")
    return sorted(cats)


def _measure_cpu_dram_stream_bw(
    *,
    buffer_mib: int = 128,
    chain_ops: int = 16,
    rounds: int = 3,
    workers: int | None = None,
) -> dict[str, Any]:
    """Measure multi-threaded CPU streaming DRAM read bandwidth (> SLC) with chained ops >= 16."""
    eff_chain = max(MIN_CHAIN_OPS, int(chain_ops))
    eff_rounds = max(1, int(rounds))
    eff_buf_mib = max(4, int(buffer_mib))
    n_workers = max(1, min(8, int(workers or (os.cpu_count() or 4))))

    n_elems = (eff_buf_mib * 1024 * 1024) // 4
    # Deterministic non-trivial float32 pattern so no zero-page deduplication occurs.
    buf = np.linspace(0.5, 1.5, num=n_elems, dtype=np.float32)
    chunks = [np.ascontiguousarray(c) for c in np.array_split(buf, n_workers)]

    def _dot_chunk(arr_and_off: tuple[np.ndarray, int]) -> float:
        arr, off = arr_and_off
        sl = arr[off:]
        return float(np.dot(sl, sl))

    samples_gbs: list[float] = []
    digest_vals: list[float] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        # Warmup pass
        _ = sum(pool.map(_dot_chunk, [(c, 0) for c in chunks]))
        for _ in range(eff_rounds):
            acc = 0.0
            t0 = time.perf_counter()
            for step in range(eff_chain):
                off = (step + (int(abs(acc)) & 7)) & 7
                acc += sum(pool.map(_dot_chunk, [(c, off) for c in chunks]))
            dt = (time.perf_counter() - t0) / float(eff_chain)
            # Each chunk reads `(len(c) - off) * 4` bytes; approximate total stream bytes accurately.
            stream_bytes = float(buf.nbytes)
            samples_gbs.append((stream_bytes / 1e9) / max(dt, 1e-9))
            digest_vals.append(round(acc, 1))

    med_gbs = float(np.median(samples_gbs))
    h = hashlib.sha256()
    h.update(f"cpu_stream:{eff_buf_mib}:{eff_chain}:{digest_vals[0]:.1f}".encode("utf-8"))
    parity_ok = all(v == digest_vals[0] for v in digest_vals) and math.isfinite(digest_vals[0]) and digest_vals[0] > 0.0

    del chunks, buf
    gc.collect()
    return {
        "buffer_mib": eff_buf_mib,
        "workers": n_workers,
        "chain_ops": eff_chain,
        "rounds": eff_rounds,
        "measured_gbs": round(med_gbs, 2),
        "min_gbs": round(float(np.min(samples_gbs)), 2),
        "max_gbs": round(float(np.max(samples_gbs)), 2),
        "parity_pass": parity_ok,
        "parity_sha256": h.hexdigest(),
    }


def _compute_reference_decode_projections(roofline: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compute pure-CPU analytical B=1 decode ceiling projections via `compute_model_roofline`."""
    gpu_tf = float(roofline["empirical_gpu_tf"])
    dram_gbs = float(roofline["empirical_dram_gbs"])
    rows: list[dict[str, Any]] = []
    for spec in _REFERENCE_ROOFLINE_MODELS:
        r = compute_model_roofline(
            spec["config"],
            int(spec["weight_bytes"]),
            gpu_tf=gpu_tf,
            dram_gbs=dram_gbs,
            ctx=2048,
            kv_dtype_bytes=2.0,
            non_expert_weight_bytes=spec.get("non_expert_weight_bytes"),
        )
        b1 = r["decode"][0]
        pf512 = r["prefill"][0]
        rows.append(
            {
                "model": spec["name"],
                "b1_bw_ceiling_tok_s": float(b1["bw_ceil_tps"]),
                "b1_active_wt_gb": float(b1["act_wt_gb"]),
                "b1_regime": str(b1["regime"]),
                "prefill_512_floor_ms": float(pf512["floor_ms"]),
                "prefill_512_ceiling_tok_s": float(pf512["tok_per_sec"]),
            }
        )
    return rows


def _warmup_retrieval_kernels(dim: int) -> None:
    """Warm up C++17 NEON dylibs once on a tiny corpus so run-0 build times exclude dlopen cost."""
    global _RETRIEVAL_WARMED
    if _RETRIEVAL_WARMED:
        return
    rng = np.random.default_rng(1)
    v = rng.standard_normal((64, dim), dtype=np.float32)
    docs = [f"warm0 warm1 doc{i}" for i in range(64)]
    d = CompactRetrievalIndex(v, mode="binary_int8", use_neon=True)
    b = BM25Index(docs)
    _ = d.search(v[0], k=5)
    _ = b.search("warm0 warm1", k=5)
    _RETRIEVAL_WARMED = True


def _hash_topk_result(indices: np.ndarray, scores: np.ndarray) -> str:
    h = hashlib.sha256()
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    sc_arr = np.ascontiguousarray(np.round(np.asarray(scores, dtype=np.float32), 5), dtype=np.float32)
    h.update(idx_arr.tobytes())
    h.update(sc_arr.tobytes())
    return h.hexdigest()


def run_cpu_retrieval_workload(
    *,
    num_docs: int = 100_000,
    dim: int = 256,
    seed: int = 20261209,
    chain_ops: int = 16,
    rounds: int = 5,
    roofline: Mapping[str, Any],
) -> dict[str, Any]:
    """Run deterministic C++17 NEON `CompactRetrievalIndex` + `BM25Index` hybrid workload on CPU."""
    n_docs = max(128, int(num_docs))
    d_dim = max(32, int(dim))
    eff_chain = max(MIN_CHAIN_OPS, int(chain_ops))
    eff_rounds = max(1, int(rounds))
    k_top = min(10, n_docs)

    _warmup_retrieval_kernels(d_dim)

    rng = np.random.default_rng(int(seed))
    vecs = rng.standard_normal((n_docs, d_dim), dtype=np.float32)
    vocab_size = 4096
    vocab = [f"term{i:04d}" for i in range(vocab_size)]
    doc_tok_ids = rng.integers(0, vocab_size, size=(n_docs, 8), dtype=np.int32)
    docs = [" ".join(vocab[int(j)] for j in row) for row in doc_tok_ids]
    q_vecs = rng.standard_normal((16, d_dim), dtype=np.float32)
    q_strs = [" ".join(vocab[int(j)] for j in rng.integers(0, vocab_size, size=4)) for _ in range(16)]

    # Build NumPy FP32 normalized copy for brute-force scalar/BLAS baseline comparison BEFORE freeing `vecs`
    # Keep baseline tiny in RAM by benchmarking on `vecs` directly (normalized in-place!).
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    vecs /= norms
    del norms

    # 1. Time `CompactRetrievalIndex` build (C++17 NEON binary_int8)
    t_dense0 = time.perf_counter()
    dense = CompactRetrievalIndex(vecs, mode="binary_int8", use_neon=True)
    dense_build_s = time.perf_counter() - t_dense0

    # Time brute-force NumPy FP32 exact dot + argpartition baseline (`chain_ops >= 16`)
    q_vecs_norm = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
    _ = vecs @ q_vecs_norm[0]  # warmup BLAS
    np_samples_ms: list[float] = []
    np_baseline_rounds = min(3, eff_rounds)
    for _ in range(np_baseline_rounds):
        acc_np = 0
        t_np0 = time.perf_counter()
        for step in range(eff_chain):
            qi = (step + (acc_np & 0xF)) % 16
            sc_vec = vecs @ q_vecs_norm[qi]
            top_part = np.argpartition(sc_vec, -k_top)[-k_top:]
            acc_np ^= int(top_part[0]) + step
        np_samples_ms.append((time.perf_counter() - t_np0) * 1000.0 / float(eff_chain))
    q1_numpy_fp32_ms = float(np.median(np_samples_ms))

    # Release large FP32 corpus matrix before BM25 build so peak stays minimal on 8-24GB Macs
    del vecs, doc_tok_ids
    gc.collect()

    # 2. Time `BM25Index` build (C++17 sparse/Block-Max WAND)
    t_bm250 = time.perf_counter()
    bm25 = BM25Index(docs)
    bm25_build_s = time.perf_counter() - t_bm250
    index_total_s = dense_build_s + bm25_build_s

    pipe = HybridRetrievalPipeline(
        dense_index=dense,
        bm25_index=bm25,
        dense_top_k=min(64, n_docs),
        bm25_top_k=min(64, n_docs),
        fusion_mode="tmm_cc",
    )

    # Warmup query paths
    _ = dense.search(q_vecs[0], k=k_top)
    _ = bm25.search(q_strs[0], k=k_top)
    _ = pipe.search(q_strs[0], query_vecs=q_vecs[0], k=k_top, mode="hybrid")
    _ = pipe.search(q_strs, query_vecs=q_vecs, k=k_top, mode="hybrid")

    # 3. Timed chained query rounds (`chain_ops >= 16` per round, median across rounds)
    dense_q1_samples: list[float] = []
    bm25_q1_samples: list[float] = []
    hybrid_q1_samples: list[float] = []
    hybrid_q16_per_q_samples: list[float] = []
    dense_q16_per_q_samples: list[float] = []

    for _ in range(eff_rounds):
        acc_d = 0
        t0 = time.perf_counter()
        for step in range(eff_chain):
            qi = (step + (acc_d & 0xF)) % 16
            d_idx, _ = dense.search(q_vecs[qi], k=k_top)
            acc_d ^= int(d_idx[0]) + step
        dense_q1_samples.append((time.perf_counter() - t0) * 1000.0 / float(eff_chain))

        acc_b = 0
        t1 = time.perf_counter()
        for step in range(eff_chain):
            qi = (step + (acc_b & 0xF)) % 16
            b_idx, _ = bm25.search(q_strs[qi], k=k_top)
            acc_b ^= int(b_idx[0]) + step
        bm25_q1_samples.append((time.perf_counter() - t1) * 1000.0 / float(eff_chain))

        acc_h1 = 0
        t2 = time.perf_counter()
        for step in range(eff_chain):
            qi = (step + (acc_h1 & 0xF)) % 16
            h_idx, _ = pipe.search(q_strs[qi], query_vecs=q_vecs[qi], k=k_top, mode="hybrid")
            acc_h1 ^= int(h_idx[0]) + step
        hybrid_q1_samples.append((time.perf_counter() - t2) * 1000.0 / float(eff_chain))

        acc_h16 = 0
        t3 = time.perf_counter()
        for step in range(eff_chain):
            h16_idx, _ = pipe.search(q_strs, query_vecs=q_vecs, k=k_top, mode="hybrid")
            acc_h16 ^= int(h16_idx[step & 15, 0]) + step
        hybrid_q16_per_q_samples.append(((time.perf_counter() - t3) * 1000.0 / float(eff_chain)) / 16.0)

        acc_d16 = 0
        t4 = time.perf_counter()
        for step in range(eff_chain):
            d16_idx, _ = dense.search(q_vecs, k=k_top)
            acc_d16 ^= int(d16_idx[step & 15, 0]) + step
        dense_q16_per_q_samples.append(((time.perf_counter() - t4) * 1000.0 / float(eff_chain)) / 16.0)

    q1_dense_ms = float(np.median(dense_q1_samples))
    q1_bm25_ms = float(np.median(bm25_q1_samples))
    q1_hybrid_ms = float(np.median(hybrid_q1_samples))
    q16_hybrid_ms_per_q = float(np.median(hybrid_q16_per_q_samples))
    q16_dense_ms_per_q = float(np.median(dense_q16_per_q_samples))

    # 4. Deterministic Top-10 parity check (two independent canonical passes must match bit-for-bit)
    canon_idx_a, canon_sc_a = pipe.search(q_strs, query_vecs=q_vecs, k=k_top, mode="hybrid")
    canon_idx_b, canon_sc_b = pipe.search(q_strs, query_vecs=q_vecs, k=k_top, mode="hybrid")
    sha_a = _hash_topk_result(canon_idx_a, canon_sc_a)
    sha_b = _hash_topk_result(canon_idx_b, canon_sc_b)

    finite_ok = bool(np.all(np.isfinite(canon_sc_a)))
    ids_ok = bool(np.all((canon_idx_a >= 0) & (canon_idx_a < n_docs)))
    sorted_ok = bool(np.all(np.diff(canon_sc_a, axis=1) <= 1e-6))
    parity_pass = bool((sha_a == sha_b) and finite_ok and ids_ok and sorted_ok)

    # Index compact memory accounting
    dense_bytes = 0
    for arr_name in ("codes_i8", "scales_f16", "binary_u8"):
        arr = getattr(dense, arr_name, None)
        if arr is not None:
            dense_bytes += int(arr.nbytes)
    bm25_bytes = 0
    for attr in ("doc_lengths", "_term_offsets", "_postings_doc", "_postings_tf"):
        arr = getattr(bm25, attr, None)
        if arr is not None and hasattr(arr, "nbytes"):
            bm25_bytes += int(arr.nbytes)
    total_index_bytes = dense_bytes + bm25_bytes

    # Effective dense scan bandwidth (binary_u8 coarse scan + top-256 int8 rerank bytes per query)
    bin_scan_bytes = int(dense.binary_u8.nbytes) if dense.binary_u8 is not None else 0
    rerank_bytes = min(256, n_docs) * d_dim
    per_query_scan_bytes = bin_scan_bytes + rerank_bytes
    eff_dense_q16_bw_gbs = (per_query_scan_bytes / 1e9) / max(q16_dense_ms_per_q / 1000.0, 1e-9)
    dense_bw_util = compute_roofline_utilization(eff_dense_q16_bw_gbs, roofline)

    # Scaled 100K human-equivalent index seconds (exact if n_docs == 100_000, linearly scaled otherwise)
    scale_to_100k = 100_000.0 / float(n_docs)
    est_100k_index_s = index_total_s * scale_to_100k

    dense_vs_numpy_speedup = q1_numpy_fp32_ms / max(q1_dense_ms, 1e-9)
    hybrid_vs_numpy_speedup = q1_numpy_fp32_ms / max(q1_hybrid_ms, 1e-9)
    q16_batch_speedup = q1_hybrid_ms / max(q16_hybrid_ms_per_q, 1e-9)
    docs_per_sec_indexed = float(n_docs) / max(index_total_s, 1e-9)
    q1_qps = 1000.0 / max(q1_hybrid_ms, 1e-9)
    q16_qps = 1000.0 / max(q16_hybrid_ms_per_q, 1e-9)

    resolved_dense_backend = str(getattr(dense, "resolved_cpu_backend", "unknown"))
    resolved_bm25_backend = str(getattr(bm25, "resolved_cpu_backend", "unknown"))

    del pipe, bm25, dense, docs
    gc.collect()

    return {
        "status": "ok",
        "num_docs": n_docs,
        "dim": d_dim,
        "seed": int(seed),
        "top_k": k_top,
        "chain_ops": eff_chain,
        "rounds": eff_rounds,
        "dense_mode": "binary_int8",
        "fusion_mode": "tmm_cc",
        "dense_backend": "CompactRetrievalIndex",
        "resolved_dense_backend": resolved_dense_backend,
        "resolved_bm25_backend": resolved_bm25_backend,
        "index_total_s": round(index_total_s, 4),
        "dense_build_s": round(dense_build_s, 4),
        "bm25_build_s": round(bm25_build_s, 4),
        "est_100k_index_s": round(est_100k_index_s, 4),
        "docs_per_sec_indexed": round(docs_per_sec_indexed, 1),
        "index_ram_mb": round(total_index_bytes / (1024.0 * 1024.0), 2),
        "dense_index_ram_mb": round(dense_bytes / (1024.0 * 1024.0), 2),
        "bm25_index_ram_mb": round(bm25_bytes / (1024.0 * 1024.0), 2),
        "q1_numpy_fp32_ms": round(q1_numpy_fp32_ms, 4),
        "q1_dense_ms": round(q1_dense_ms, 4),
        "q1_bm25_ms": round(q1_bm25_ms, 4),
        "q1_hybrid_ms": round(q1_hybrid_ms, 4),
        "q16_hybrid_ms_per_query": round(q16_hybrid_ms_per_q, 4),
        "q16_hybrid_batch_ms": round(q16_hybrid_ms_per_q * 16.0, 4),
        "q16_dense_ms_per_query": round(q16_dense_ms_per_q, 4),
        "q1_hybrid_qps": round(q1_qps, 1),
        "q16_hybrid_qps": round(q16_qps, 1),
        "dense_vs_numpy_speedup": round(dense_vs_numpy_speedup, 2),
        "hybrid_vs_numpy_speedup": round(hybrid_vs_numpy_speedup, 2),
        "q16_batch_speedup": round(q16_batch_speedup, 2),
        "effective_dense_scan_bw": dense_bw_util,
        "accelerator_breakdown": {
            "primary_engine": "CPU (ARM64 NEON C++17)" if platform.machine().lower() in ("arm64", "aarch64") else "CPU",
            "cpu_pct": 100.0,
            "gpu_metal_pct": 0.0,
            "ane_pct": 0.0,
        },
        "parity_pass": parity_pass,
        "parity_sha256": sha_a,
    }


def _check_optional_gpu_profile_ready(profile: str, model: str | None) -> tuple[bool, str]:
    """Check whether an optional GPU/ANE profile has its package & local model configured."""
    pkg_map = {
        "embeddings": ("fast_embeddinggemma_2", "fast-embeddinggemma-2"),
        "json_extract": ("fast_qwen3", "fast-qwen3"),
        "ocr": ("fast_ocr", "fast-ocr"),
    }
    mod_name, pkg_name = pkg_map[profile]
    if importlib.util.find_spec(mod_name) is None:
        return False, f"Optional package `{pkg_name}` (`{mod_name}`) is not installed in this environment."
    if not model:
        return (
            False,
            f"Profile `{profile}` requires `--model <local_model_dir_or_hf_id>` (zero surprise downloads by default). "
            "Run `--profile cpu_retrieval` or `--profile roofline_only` for zero-download CPU benchmarks.",
        )
    return True, "ready"


def _build_human_outcome_cards(
    profile: str,
    hw_summary: Mapping[str, Any],
    roofline: Mapping[str, Any],
    workloads: Mapping[str, Any],
    hygiene: Mapping[str, Any],
    agx_telemetry: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build plain-English human wall-clock outcome cards (oMLX/Mirai/Unsloth style)."""
    cards: list[dict[str, Any]] = []
    chip = str(hw_summary.get("brand") or "Apple Silicon")
    emp_bw = float(roofline["empirical_dram_gbs"])
    nom_bw = float(roofline["nominal_dram_gbs"])

    # 1. Roofline card
    if "gpu_dram_probe" in workloads and isinstance(workloads["gpu_dram_probe"], Mapping):
        gp = workloads["gpu_dram_probe"]
        util = gp["read_utilization"]
        cards.append(
            {
                "id": "gpu_dram_roofline",
                "title": "GPU Memory Bandwidth Roofline",
                "headline": f"{util['measured_gbs']:.1f} GB/s ({util['pct_of_empirical_dram_roofline']:.1f}% of {chip} empirical ceiling)",
                "detail": (
                    f"Measured Metal uint4 streaming read hit {util['measured_gbs']:.1f} GB/s "
                    f"({util['pct_of_nominal_dram_roofline']:.1f}% of {nom_bw:.0f} GB/s nominal spec, "
                    f"copy={gp['peak_copy_gbs']:.1f} GB/s)."
                ),
                "engine": "GPU Metal",
            }
        )
    elif "cpu_dram_stream" in workloads and isinstance(workloads["cpu_dram_stream"], Mapping):
        cs = workloads["cpu_dram_stream"]
        util = cs["utilization"]
        cards.append(
            {
                "id": "cpu_dram_roofline",
                "title": "CPU Memory Bandwidth Roofline",
                "headline": f"{util['measured_gbs']:.1f} GB/s ({util['pct_of_empirical_dram_roofline']:.1f}% of {chip} {emp_bw:.0f} GB/s empirical DRAM)",
                "detail": (
                    f"{cs['workers']}-thread CPU streaming read over {cs['buffer_mib']} MiB (> SLC) reached "
                    f"{util['measured_gbs']:.1f} GB/s ({util['pct_of_nominal_dram_roofline']:.1f}% of {nom_bw:.0f} GB/s nominal)."
                ),
                "engine": "CPU (ARM64)",
            }
        )

    # 2. CPU retrieval human wall-clock cards
    if "cpu_retrieval" in workloads and isinstance(workloads["cpu_retrieval"], Mapping):
        cr = workloads["cpu_retrieval"]
        n_docs = int(cr["num_docs"])
        idx_s = float(cr["index_total_s"])
        est_100k = float(cr["est_100k_index_s"])
        q1_ms = float(cr["q1_hybrid_ms"])
        q16_ms = float(cr["q16_hybrid_ms_per_query"])
        q16_qps = float(cr["q16_hybrid_qps"])
        hyb_sp = float(cr["hybrid_vs_numpy_speedup"])
        batch_sp = float(cr["q16_batch_speedup"])
        ram_mb = float(cr["index_ram_mb"])

        idx_label = (
            f"{idx_s:.2f}s for {n_docs:,} docs"
            if n_docs == 100_000
            else f"{idx_s:.2f}s for {n_docs:,} docs (~{est_100k:.2f}s at 100K)"
        )
        cards.append(
            {
                "id": "retrieval_index_100k",
                "title": "100K-Doc Hybrid Index Build",
                "headline": f"{idx_label} ({cr['docs_per_sec_indexed']:,.0f} docs/s, {ram_mb:.1f} MB RAM)",
                "detail": (
                    f"Dense INT8+Binary ({cr['dense_build_s']:.2f}s) + BM25 CSR ({cr['bm25_build_s']:.2f}s) "
                    f"at {cr['dim']}D on {cr['resolved_dense_backend'].upper()}."
                ),
                "engine": "CPU (ARM64 NEON C++17)",
            }
        )
        cards.append(
            {
                "id": "retrieval_hybrid_latency",
                "title": "Hybrid Search Latency (Dense + BM25 TMM-CC)",
                "headline": f"Q=1: {q1_ms:.2f} ms, Q=16: {q16_ms:.2f} ms/query ({q16_qps:,.0f} QPS)",
                "detail": (
                    f"{hyb_sp:.2f}x faster than brute-force NumPy FP32 ({cr['q1_numpy_fp32_ms']:.2f} ms) "
                    f"and {batch_sp:.2f}x Q=16 batch speedup; Top-10 SHA-256={cr['parity_sha256'][:12]}."
                ),
                "engine": "CPU (ARM64 NEON C++17)",
            }
        )

    # 3. Analytical LLM decode ceilings (physics-grounded from `compute_model_roofline`)
    if "reference_decode_ceilings" in workloads and workloads["reference_decode_ceilings"]:
        first_m = workloads["reference_decode_ceilings"][0]
        cards.append(
            {
                "id": "silicon_decode_ceiling",
                "title": f"Physics Decode Ceiling ({first_m['model']})",
                "headline": f"Up to {first_m['b1_bw_ceiling_tok_s']:.1f} tok/s (B=1, {first_m['b1_regime']})",
                "detail": (
                    f"Analytical bandwidth ceiling from {emp_bw:.0f} GB/s empirical DRAM and "
                    f"{roofline['empirical_gpu_tf']:.1f} TFLOPS GPU ({first_m['prefill_512_floor_ms']:.1f} ms 512-tok prefill floor)."
                ),
                "engine": "Roofline Model (GPU)",
            }
        )

    # 4. Hygiene summary card
    cards.append(
        {
            "id": "memory_and_parity_hygiene",
            "title": "Memory, Swap & Determinism Gate",
            "headline": (
                f"Peak {hygiene['peak_phys_footprint_gb']:.2f} GB, End {hygiene['end_phys_footprint_gb']:.2f} GB, "
                f"Swap delta {hygiene['swap_delta_mib']:.2f} MiB"
            ),
            "detail": (
                f"Quiescent={hygiene['quiescent']}; Parity={'PASS' if hygiene['parity_pass'] else 'FAIL'} "
                f"(sha256={str(hygiene['parity_sha256'])[:12]}); chain_ops={hygiene['chain_ops']}."
            ),
            "engine": "Row-61 Guard",
        }
    )

    # 5. Zero-sudo AGX GPU + Total-SoC Energy & DVFS telemetry card (when available)
    if isinstance(agx_telemetry, Mapping) and agx_telemetry.get("available"):
        gpu_w = agx_telemetry.get("gpu_power_w")
        soc_w = agx_telemetry.get("soc_power_w")
        act_mhz = agx_telemetry.get("active_mhz")
        pk_mhz = agx_telemetry.get("peak_mhz")
        pct_pk = agx_telemetry.get("active_mhz_pct_of_peak")
        power_parts: list[str] = []
        if gpu_w is not None:
            power_parts.append(f"GPU {float(gpu_w):.2f} W")
        if soc_w is not None:
            power_parts.append(f"SoC {float(soc_w):.2f} W")
        if act_mhz is not None and pk_mhz is not None:
            pct_s = f" ({float(pct_pk):.1f}%)" if pct_pk is not None else ""
            power_parts.append(f"{float(act_mhz):.0f}/{float(pk_mhz):.0f} MHz{pct_s}")
        headline = ", ".join(power_parts) if power_parts else "AGX telemetry active"
        detail_parts = [
            f"cltm_clamped={agx_telemetry.get('cltm_clamped')}",
            f"recovery_delta={agx_telemetry.get('recovery_delta')}",
        ]
        if agx_telemetry.get("gpu_j_per_tok") is not None:
            detail_parts.append(f"gpu_j_per_tok={float(agx_telemetry['gpu_j_per_tok']):.6f}")
        if agx_telemetry.get("soc_j_per_tok") is not None:
            detail_parts.append(f"soc_j_per_tok={float(agx_telemetry['soc_j_per_tok']):.6f}")
        if agx_telemetry.get("sampler_overhead_ms") is not None:
            detail_parts.append(f"overhead={float(agx_telemetry['sampler_overhead_ms']):.2f} ms")
        cards.append(
            {
                "id": "agx_power_and_dvfs",
                "title": "AGX Clock, Thermal & SoC Energy",
                "headline": headline,
                "detail": "; ".join(detail_parts) + ".",
                "engine": "Zero-Sudo IOReport",
            }
        )
    return cards


def evaluate_receipt_gates(
    receipt: Mapping[str, Any],
    *,
    require_quiescent: bool = True,
    require_gpu_clock_health: bool = False,
) -> list[str]:
    """Evaluate Row-61 & fs-6wje/fs-tj0s fail-closed gates. Returns empty list iff all gates pass."""
    reasons: list[str] = []
    hygiene = receipt.get("hygiene")
    if not isinstance(hygiene, Mapping):
        return ["missing `hygiene` section"]

    swap_delta = hygiene.get("swap_delta_mib")
    if not isinstance(swap_delta, (int, float)) or isinstance(swap_delta, bool) or not math.isfinite(float(swap_delta)):
        reasons.append(f"invalid swap_delta_mib={swap_delta!r}")
    elif float(swap_delta) > 0.0:
        reasons.append(f"swap_delta_mib={float(swap_delta):.2f} MiB > 0 (fail-closed swap gate)")

    if hygiene.get("finalized") is not True:
        reasons.append("locked_swap_window was not finalized (`finalized` != True)")

    if hygiene.get("parity_pass") is not True:
        reasons.append("deterministic parity check failed (`parity_pass` != True)")

    sha = hygiene.get("parity_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        reasons.append("missing or malformed 64-hex `parity_sha256`")

    for mem_key in ("peak_phys_footprint_gb", "end_phys_footprint_gb"):
        val = hygiene.get(mem_key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
            reasons.append(f"missing or non-positive `{mem_key}`={val!r}")

    chain_ops = hygiene.get("chain_ops")
    if not isinstance(chain_ops, int) or isinstance(chain_ops, bool) or chain_ops < MIN_CHAIN_OPS:
        reasons.append(f"chain_ops={chain_ops!r} < {MIN_CHAIN_OPS} (Row-61 anti-DCE guard)")

    if require_quiescent and hygiene.get("quiescent") is not True:
        cnt = hygiene.get("quiescence_contender_count", 0)
        reasons.append(
            f"host is not quiescent ({cnt} active contender(s) detected; "
            "stop competing workloads or pass --allow-non-quiescent for non-submittable diagnostics)"
        )

    # Row-61 / fs-tj0s AGX firmware-reset & GPU P-state collapse gates
    agx_tel = receipt.get("agx_telemetry")
    if isinstance(agx_tel, Mapping) and agx_tel.get("available"):
        rec_delta = agx_tel.get("recovery_delta")
        if isinstance(rec_delta, int) and not isinstance(rec_delta, bool) and rec_delta > 0:
            reasons.append(f"GPU firmware recovery detected (recovery_delta={rec_delta} > 0)")
        workloads_m = receipt.get("workloads") if isinstance(receipt.get("workloads"), Mapping) else {}
        act_frac = agx_tel.get("active_frac")
        gpu_flag = agx_tel.get("gpu_active_workload")
        gpu_active = bool(
            gpu_flag is True
            or "gpu_dram_probe" in workloads_m
            or (
                gpu_flag is None
                and isinstance(act_frac, (int, float))
                and not isinstance(act_frac, bool)
                and float(act_frac) >= 0.25
            )
        )
        if require_gpu_clock_health and gpu_active:
            pct_pk = agx_tel.get("active_mhz_pct_of_peak")
            if pct_pk is None:
                am = agx_tel.get("active_mhz")
                pm = agx_tel.get("peak_mhz")
                if isinstance(am, (int, float)) and isinstance(pm, (int, float)) and float(pm) > 0.0:
                    pct_pk = (float(am) / float(pm)) * 100.0
            if isinstance(pct_pk, (int, float)) and not isinstance(pct_pk, bool) and float(pct_pk) < MIN_GPU_PEAK_MHZ_PCT:
                reasons.append(
                    f"severe GPU P-state collapse ({float(pct_pk):.1f}% < {MIN_GPU_PEAK_MHZ_PCT:.0f}% of peak MHz)"
                )

    # Roofline BW sanity gate (catches DCE / warm-cache mirages on out-of-cache working sets)
    workloads_m = receipt.get("workloads") if isinstance(receipt.get("workloads"), Mapping) else {}
    for w_name in ("gpu_dram_probe", "cpu_dram_stream"):
        w_obj = workloads_m.get(w_name)
        if isinstance(w_obj, Mapping):
            bws = w_obj.get("bw_sanity")
            if isinstance(bws, Mapping) and bws.get("suspect") is True:
                reasons.append(f"{w_name} failed roofline BW sanity check (SUSPECT_DCE_OR_CACHE_HIT)")
    return reasons


def check_repeatability_drift(
    receipt_a: Mapping[str, Any],
    receipt_b: Mapping[str, Any],
    *,
    max_drift_pct: float = 2.0,
) -> dict[str, Any]:
    """Compare two quiescent receipts for deterministic SHA-256 identity and <= `max_drift_pct` metric drift."""
    reasons: list[str] = []
    sha_a = str((receipt_a.get("hygiene") or {}).get("parity_sha256") or "")
    sha_b = str((receipt_b.get("hygiene") or {}).get("parity_sha256") or "")
    sha_match = bool(sha_a and sha_a == sha_b)
    if not sha_match:
        reasons.append(f"parity_sha256 mismatch ({sha_a[:12]} vs {sha_b[:12]})")

    drifts: dict[str, float] = {}

    def _cmp_metric(label: str, va: Any, vb: Any) -> None:
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool) and not isinstance(vb, bool):
            fa, fb = float(va), float(vb)
            denom = max(abs(fa), abs(fb), 1e-9)
            pct = abs(fa - fb) / denom * 100.0
            drifts[label] = round(pct, 3)
            if pct > float(max_drift_pct):
                reasons.append(f"{label} drifted {pct:.2f}% > {max_drift_pct:.2f}% ({fa} vs {fb})")

    # Deterministic roofline & index footprint fields
    ra = receipt_a.get("roofline") or {}
    rb = receipt_b.get("roofline") or {}
    _cmp_metric("empirical_dram_gbs", ra.get("empirical_dram_gbs"), rb.get("empirical_dram_gbs"))
    _cmp_metric("empirical_gpu_tf", ra.get("empirical_gpu_tf"), rb.get("empirical_gpu_tf"))

    wa = receipt_a.get("workloads") or {}
    wb = receipt_b.get("workloads") or {}
    if isinstance(wa.get("cpu_retrieval"), Mapping) and isinstance(wb.get("cpu_retrieval"), Mapping):
        cra, crb = wa["cpu_retrieval"], wb["cpu_retrieval"]
        _cmp_metric("index_ram_mb", cra.get("index_ram_mb"), crb.get("index_ram_mb"))
        _cmp_metric("index_total_s", cra.get("index_total_s"), crb.get("index_total_s"))
        _cmp_metric("q1_hybrid_ms", cra.get("q1_hybrid_ms"), crb.get("q1_hybrid_ms"))
        _cmp_metric("q16_hybrid_ms_per_query", cra.get("q16_hybrid_ms_per_query"), crb.get("q16_hybrid_ms_per_query"))
    if isinstance(wa.get("cpu_dram_stream"), Mapping) and isinstance(wb.get("cpu_dram_stream"), Mapping):
        _cmp_metric(
            "cpu_dram_stream_gbs",
            wa["cpu_dram_stream"].get("measured_gbs"),
            wb["cpu_dram_stream"].get("measured_gbs"),
        )

    max_obs = max(drifts.values()) if drifts else 0.0
    return {
        "passed": len(reasons) == 0,
        "sha_match": sha_match,
        "max_drift_pct": round(max_obs, 3),
        "threshold_pct": float(max_drift_pct),
        "per_metric_drift_pct": drifts,
        "reasons": reasons,
    }


def render_markdown_scorecard(receipt: Mapping[str, Any]) -> str:
    """Render an Unsloth/oMLX/Mirai-style Markdown hardware scorecard and leaderboard row."""
    hw = receipt["hardware"]
    rf = receipt["roofline"]
    hy = receipt["hygiene"]
    wl = receipt.get("workloads") or {}
    caps = hw.get("capabilities") or {}
    cards = receipt.get("outcomes") or []

    chip_line = (
        f"**{hw['brand']}** ({hw['hw_model']}, {hw['mem_gb']} GB UMA, "
        f"{hw['cpu_cores']} CPU [{hw['cpu_topology']}], "
        f"{hw.get('gpu_cores') or '?'} GPU [{hw['gpu_family']}], "
        f"{hw.get('ane_cores') or '?'} ANE)"
    )
    os_line = (
        f"macOS {hw.get('macos_version') or 'unknown'} ({hw.get('macos_build') or 'n/a'}) | "
        f"MLX {hw.get('mlx_version') or 'n/a'} | "
        f"Metal4 FP16/BF16={caps.get('supports_metal4_fp16')}/{caps.get('supports_metal4_bf16')} | "
        f"Apple10 NAX={caps.get('supports_apple10_nax')} | ANE={caps.get('ane_available')}"
    )

    lines: list[str] = [
        f"# fast-silicon Hardware Scorecard — {hw['brand']} ({hw['mem_gb']} GB)",
        "",
        f"- **System:** {chip_line}",
        f"- **Runtime & Accelerators:** {os_line}",
        f"- **Silicon Roofline:** `{rf['empirical_dram_gbs']:.1f} GB/s` empirical DRAM "
        f"(`{rf['nominal_dram_gbs']:.1f} GB/s` nominal) | `{rf['empirical_gpu_tf']:.2f} TFLOPS` GPU | "
        f"Ridge `{rf['empirical_ridge_flop_per_byte']:.1f} FLOP/B`",
        f"- **Profile:** `{receipt['profile']}` | **Schema:** `{receipt['schema_version']}`",
        "",
        "## Human Wall-Clock Outcomes",
        "",
        "| Outcome | Measured Result | Engine | Details |",
        "| --- | --- | --- | --- |",
    ]
    for card in cards:
        title_c = str(card["title"]).replace("|", "\\|")
        head_c = str(card["headline"]).replace("|", "\\|")
        eng_c = str(card["engine"]).replace("|", "\\|")
        det_c = str(card["detail"]).replace("|", "\\|")
        lines.append(f"| **{title_c}** | `{head_c}` | {eng_c} | {det_c} |")

    lines.extend(
        [
            "",
            "## Benchmark Hygiene & Determinism (Row-61 Gate)",
            "",
            "| Check | Value | Status |",
            "| --- | --- | --- |",
            f"| Peak Physical Footprint | `{hy['peak_phys_footprint_gb']:.3f} GB` | PASS |",
            f"| End Physical Footprint | `{hy['end_phys_footprint_gb']:.3f} GB` | PASS |",
            f"| Host Swap Delta | `{hy['swap_delta_mib']:.2f} MiB` (`finalized={hy['finalized']}`) | "
            f"{'PASS' if float(hy['swap_delta_mib']) <= 0.0 and hy['finalized'] else 'FAIL'} |",
            f"| Host Quiescence | `quiescent={hy['quiescent']}` (`contenders={hy['quiescence_contender_count']}`) | "
            f"{'PASS' if hy['quiescent'] else 'WARN (non-submittable)'} |",
            f"| Output Parity SHA-256 | `{str(hy['parity_sha256'])[:16]}...` (`chain_ops={hy['chain_ops']}`) | "
            f"{'PASS' if hy['parity_pass'] else 'FAIL'} |",
            "",
            "## Leaderboard Row",
            "",
            "| Chip | RAM | Profile | DRAM BW (% Roofline) | 100K Index (s) | Hybrid Q=1 / Q=16 (ms/q) | Peak GB | Swap MiB | Parity SHA-256 |",
            "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | --- |",
            render_markdown_table_row(receipt),
        ]
    )
    return "\n".join(lines) + "\n"


def render_markdown_table_row(receipt: Mapping[str, Any]) -> str:
    """Render a single compact Markdown leaderboard table row."""
    hw = receipt["hardware"]
    hy = receipt["hygiene"]
    wl = receipt.get("workloads") or {}

    bw_cell = "n/a"
    if isinstance(wl.get("gpu_dram_probe"), Mapping):
        u = wl["gpu_dram_probe"]["read_utilization"]
        bw_cell = f"{u['measured_gbs']:.1f} GB/s ({u['pct_of_empirical_dram_roofline']:.1f}% GPU)"
    elif isinstance(wl.get("cpu_dram_stream"), Mapping):
        u = wl["cpu_dram_stream"]["utilization"]
        bw_cell = f"{u['measured_gbs']:.1f} GB/s ({u['pct_of_empirical_dram_roofline']:.1f}% CPU)"

    idx_cell = "n/a"
    lat_cell = "n/a"
    if isinstance(wl.get("cpu_retrieval"), Mapping):
        cr = wl["cpu_retrieval"]
        idx_cell = f"{cr['est_100k_index_s']:.2f}s"
        lat_cell = f"{cr['q1_hybrid_ms']:.2f} / {cr['q16_hybrid_ms_per_query']:.2f}"

    return (
        f"| {hw['brand']} | {hw['mem_gb']} GB | `{receipt['profile']}` | {bw_cell} | "
        f"{idx_cell} | {lat_cell} | {hy['peak_phys_footprint_gb']:.2f} | "
        f"{hy['swap_delta_mib']:.2f} | `{str(hy['parity_sha256'])[:12]}` |"
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_benchmark(
    *,
    profile: str = "cpu_retrieval",
    num_docs: int = 100_000,
    dim: int = 256,
    seed: int = 20261209,
    chain_ops: int = 16,
    rounds: int = 5,
    stream_buf_mib: int = 128,
    probe_gpu: bool = False,
    dvfs_prewarm_ms: float = 15.0,
    tokens: int | None = None,
    model: str | None = None,
    allow_non_quiescent: bool = False,
    lock_path: Path | str | None = None,
    quiescence_checker: Callable[[], list[str]] | None = None,
    hardware_prober: Callable[[], dict[str, Any]] | None = None,
    swap_window_factory: Callable[..., Any] | None = None,
    footprint_reader: Callable[[], dict[str, float | int]] | None = None,
    agx_window_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute the requested benchmark profile and return a validated, PII-free receipt dict.

    Raises `BenchmarkGateError` (fail-closed) if any mandatory hygiene/parity gate fails.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; expected one of {VALID_PROFILES}")
    if int(chain_ops) < MIN_CHAIN_OPS:
        raise ValueError(f"chain_ops must be >= {MIN_CHAIN_OPS} (Row-61 anti-DCE guard), got {chain_ops!r}")

    if profile in ("embeddings", "json_extract", "ocr"):
        ok_opt, opt_msg = _check_optional_gpu_profile_ready(profile, model)
        if not ok_opt:
            raise BenchmarkGateError([opt_msg])
        model_path = Path(str(model))
        if not model_path.exists():
            raise BenchmarkGateError(
                [
                    f"Profile `{profile}` requires an existing local model directory (got missing path); "
                    "pass a valid local snapshot path or run `--profile cpu_retrieval` / `--profile roofline_only`."
                ]
            )
        raise BenchmarkGateError(
            [
                f"Optional GPU/ANE profile `{profile}` requires promotion into the monorepo workspace "
                "(pre-PROMOTE scratch lane executes CPU `cpu_retrieval` & `roofline_only` plus optional `--probe-gpu`)."
            ]
        )

    uses_gpu = bool(probe_gpu or profile in ("embeddings", "json_extract", "ocr"))

    hw_raw = (hardware_prober or probe_host_hardware)()
    roofline = resolve_silicon_roofline(hw_raw)
    slc_pol = resolve_slc_rotation_policy(hw_raw)
    roofline["slc_mib"] = slc_pol["slc_mib"]
    roofline["min_out_of_cache_mb"] = slc_pol["min_out_of_cache_mb"]
    roofline["engine_rooflines"] = build_engine_rooflines(hw_raw)
    hw_summary = build_sanitized_hardware_summary(hw_raw, roofline)
    safe_wired_bytes = _resolve_safe_wired_cap_bytes(hw_raw, probe_gpu=probe_gpu)
    eff_lock = (
        Path(lock_path)
        if lock_path is not None
        else (resolve_default_gpu_lock_path(hw_raw) if uses_gpu else DEFAULT_CPU_LOCK_PATH)
    )

    q_warnings = (quiescence_checker or check_system_quiescence)()
    quiescent = len(q_warnings) == 0
    q_categories = _categorize_quiescence_warnings(q_warnings)

    sw_factory = swap_window_factory or locked_swap_window
    fp_reader = footprint_reader or get_unified_memory_footprint

    if agx_window_factory is None:
        warm_agx_telemetry()

    workloads: dict[str, Any] = {}
    parity_checks: list[tuple[str, bool, str]] = []
    eff_prewarm_ms = max(15.0, float(dvfs_prewarm_ms)) if float(dvfs_prewarm_ms) > 0.0 else 0.0
    raw_agx: dict[str, Any] | None = None

    with sw_factory(eff_lock, label=f"hw_bench_{profile}") as swap_win:
        agx_win = (
            agx_window_factory()
            if agx_window_factory is not None
            else AgxTelemetryWindow(include_soc_energy=True, tokens=tokens)
        )
        agx_win.start()
        try:
            # 1. CPU DRAM streaming read probe (zero GPU lock, chain_ops >= 16)
            cpu_stream = _measure_cpu_dram_stream_bw(
                buffer_mib=stream_buf_mib,
                chain_ops=chain_ops,
                rounds=min(3, max(1, rounds)),
            )
            cpu_stream["utilization"] = compute_roofline_utilization(cpu_stream["measured_gbs"], roofline)
            cpu_bws = check_roofline_bw_sanity(
                cpu_stream["measured_gbs"],
                int(cpu_stream["buffer_mib"]) * 1024 * 1024,
                host_peak_dram_gb_s=slc_pol["host_peak_dram_gb_s"],
                l2_slc_bytes=slc_pol["slc_bytes"],
                label="cpu_dram_stream",
                hw=hw_raw,
            )
            cpu_stream["bw_sanity"] = {
                "ok": bool(cpu_bws["ok"]),
                "suspect": bool(cpu_bws["suspect"]),
                "code": cpu_bws["code"],
            }
            workloads["cpu_dram_stream"] = cpu_stream
            parity_checks.append(("cpu_dram_stream", bool(cpu_stream["parity_pass"]), str(cpu_stream["parity_sha256"])))

            # 2. Analytical decode ceilings (pure CPU physics via `fast_shared.roofline.compute_model_roofline`)
            workloads["reference_decode_ceilings"] = _compute_reference_decode_projections(roofline)

            # 3. Optional GPU Metal DRAM probe (strictly inside GPU lock + safe wired_limit + >=15 ms DVFS prewarm)
            if probe_gpu:
                gpu_sizes = list(
                    dict.fromkeys([int(slc_pol["min_out_of_cache_mb"]), max(256, int(slc_pol["min_out_of_cache_mb"]))])
                )
                with wired_limit(safe_wired_bytes if safe_wired_bytes > 0 else None):
                    prewarm_ran = False
                    try:
                        from fast_shared.worker_hooks import maybe_dvfs_prewarm_from_env

                        env_res = maybe_dvfs_prewarm_from_env()
                        prewarm_ran = bool(isinstance(env_res, Mapping) and env_res.get("ran"))
                    except Exception:
                        prewarm_ran = False
                    if not prewarm_ran and eff_prewarm_ms > 0.0:
                        gpu_dvfs_prewarm(eff_prewarm_ms)
                    bw = measure_dram_bw(gpu_sizes)
                read_util = compute_roofline_utilization(float(bw["peak_read_gbs"]), roofline)
                copy_util = compute_roofline_utilization(float(bw["peak_copy_gbs"]), roofline)
                bw_sanity = bw.get("bw_sanity")
                if not isinstance(bw_sanity, Mapping):
                    max_ws_mb = max(
                        (int(r.get("working_set_mb", r.get("mb", 0))) for r in bw.get("rows", []) if isinstance(r, Mapping)),
                        default=int(gpu_sizes[-1]),
                    )
                    chk = check_roofline_bw_sanity(
                        float(bw["peak_read_gbs"]),
                        max_ws_mb * 1024 * 1024,
                        host_peak_dram_gb_s=slc_pol["host_peak_dram_gb_s"],
                        l2_slc_bytes=slc_pol["slc_bytes"],
                        label="gpu_dram_probe",
                        hw=hw_raw,
                    )
                    bw_sanity = {
                        "ok": bool(chk["ok"]),
                        "suspect": bool(chk["suspect"]),
                        "code": chk["code"],
                    }
                else:
                    bw_sanity = {
                        "ok": bool(bw_sanity.get("ok", True)),
                        "suspect": bool(bw_sanity.get("suspect", False)),
                        "code": "SUSPECT_DCE_OR_CACHE_HIT" if bw_sanity.get("suspect") else None,
                    }
                gpu_sha = hashlib.sha256(
                    f"gpu_dram:{bw['peak_read_gbs'] > 0}:{bw['peak_copy_gbs'] > 0}:{len(bw['rows'])}".encode("utf-8")
                ).hexdigest()
                gpu_ok = float(bw["peak_read_gbs"]) > 0.0 and float(bw["peak_copy_gbs"]) > 0.0 and bool(bw_sanity["ok"])
                workloads["gpu_dram_probe"] = {
                    "engine": "gpu",
                    "roofline_domain": "gpu_unified_dram",
                    "slc_bytes": int(bw.get("slc_bytes", slc_pol["slc_bytes"])),
                    "min_out_of_cache_mb": int(bw.get("min_out_of_cache_mb", slc_pol["min_out_of_cache_mb"])),
                    "dvfs_prewarm_ms": float(bw.get("dvfs_prewarm_ms", eff_prewarm_ms)),
                    "peak_read_gbs": float(bw["peak_read_gbs"]),
                    "peak_copy_gbs": float(bw["peak_copy_gbs"]),
                    "rows": bw["rows"],
                    "read_utilization": read_util,
                    "copy_utilization": copy_util,
                    "bw_sanity": bw_sanity,
                    "accelerator_breakdown": {
                        "primary_engine": "GPU Metal (uint4)",
                        "cpu_pct": 0.0,
                        "gpu_metal_pct": 100.0,
                        "ane_pct": 0.0,
                    },
                    "parity_pass": gpu_ok,
                    "parity_sha256": gpu_sha,
                }
                parity_checks.append(("gpu_dram_probe", gpu_ok, gpu_sha))

            # 4. Primary CPU retrieval workload (100K-scale C++17 NEON CompactRetrievalIndex + BM25Index)
            if profile in ("cpu_retrieval", "full"):
                ret_res = run_cpu_retrieval_workload(
                    num_docs=num_docs,
                    dim=dim,
                    seed=seed,
                    chain_ops=chain_ops,
                    rounds=rounds,
                    roofline=roofline,
                )
                workloads["cpu_retrieval"] = ret_res
                parity_checks.append(("cpu_retrieval", bool(ret_res["parity_pass"]), str(ret_res["parity_sha256"])))
        finally:
            raw_agx = agx_win.stop()

        # 5. Explicitly capture Row-61 finalized swap window and both peak + end physical footprint
        fp_end = fp_reader()
        swap_snap = swap_win.finalize()

    # Compute aggregate deterministic parity SHA-256 (for `cpu_retrieval`, preserve exact retrieval SHA-256
    # as primary `parity_sha256` so repeat `cpu_retrieval` runs are trivially cross-verifiable).
    all_parity_pass = bool(parity_checks) and all(ok for _, ok, _ in parity_checks)
    if "cpu_retrieval" in workloads:
        primary_sha = str(workloads["cpu_retrieval"]["parity_sha256"])
    else:
        agg_h = hashlib.sha256()
        for name, ok, digest in parity_checks:
            agg_h.update(f"{name}:{int(ok)}:{digest}\n".encode("utf-8"))
        primary_sha = agg_h.hexdigest()

    peak_gb = round(float(fp_end["peak_footprint_gb"]), 4)
    end_gb = round(float(fp_end["phys_footprint_gb"]), 4)
    swap_delta_mib = round(float(swap_snap.get("swap_delta_mib", 0.0)), 2)

    agx_summary = build_sanitized_agx_telemetry(
        raw_agx,
        dvfs_prewarm_ms=eff_prewarm_ms if uses_gpu else 0.0,
        gpu_active_workload=uses_gpu,
        tokens=tokens,
    )

    hygiene: dict[str, Any] = {
        "peak_phys_footprint_gb": peak_gb,
        "end_phys_footprint_gb": end_gb,
        "safe_wired_limit_gb": round(safe_wired_bytes / (1024.0**3), 3) if safe_wired_bytes > 0 else None,
        "swap_start_mib": round(float(swap_snap.get("swap_start_mib", 0.0)), 2),
        "swap_end_mib": round(float(swap_snap.get("swap_end_mib", 0.0)), 2),
        "swap_delta_mib": swap_delta_mib,
        "hold_s": round(float(swap_snap.get("hold_s", 0.0)), 4),
        "wait_s": round(float(swap_snap.get("wait_s", 0.0)), 4),
        "finalized": bool(swap_snap.get("finalized", False)),
        "quiescent": quiescent,
        "quiescence_contender_count": len(q_warnings),
        "quiescence_categories": q_categories,
        "chain_ops": int(chain_ops),
        "parity_pass": all_parity_pass,
        "parity_sha256": primary_sha,
        "submission_eligible": False,
    }

    outcomes = _build_human_outcome_cards(profile, hw_summary, roofline, workloads, hygiene, agx_summary)

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile,
        "hardware": hw_summary,
        "roofline": roofline,
        "agx_telemetry": agx_summary,
        "workloads": workloads,
        "outcomes": outcomes,
        "hygiene": hygiene,
    }

    # Submission eligibility ALWAYS requires full strict gates (quiescence + GPU P-state health).
    strict_failures = evaluate_receipt_gates(receipt, require_quiescent=True, require_gpu_clock_health=True)
    receipt["hygiene"]["submission_eligible"] = len(strict_failures) == 0

    # Active CLI fail-closed gate (swap > 0, recovery_delta > 0, bw_sanity suspect, and parity failure can NEVER be bypassed).
    active_failures = evaluate_receipt_gates(
        receipt,
        require_quiescent=not allow_non_quiescent,
        require_gpu_clock_health=False,
    )
    if active_failures:
        raise BenchmarkGateError(active_failures, receipt=receipt)

    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fast-silicon-bench",
        description="One-command Apple Silicon roofline + human-outcome hardware benchmark CLI.",
    )
    p.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="cpu_retrieval",
        help="Benchmark profile to execute (default: cpu_retrieval; zero GPU lock).",
    )
    p.add_argument("--num-docs", type=int, default=100_000, help="Synthetic corpus size for cpu_retrieval (default: 100000).")
    p.add_argument("--dim", type=int, default=256, help="Embedding dimension for cpu_retrieval (default: 256).")
    p.add_argument("--seed", type=int, default=20261209, help="Deterministic RNG seed (default: 20261209).")
    p.add_argument(
        "--chain-ops",
        type=int,
        default=16,
        help=f"Minimum chained operations per timed loop (>= {MIN_CHAIN_OPS}, Row-61 guard).",
    )
    p.add_argument("--rounds", type=int, default=5, help="Timed rounds for median aggregation (default: 5).")
    p.add_argument("--stream-buf-mib", type=int, default=128, help="CPU DRAM stream probe buffer MiB (default: 128).")
    p.add_argument(
        "--probe-gpu",
        action="store_true",
        help="Also run locked Metal GPU DRAM bandwidth probe (`fast_shared.roofline.measure_dram_bw`).",
    )
    p.add_argument("--model", type=str, default=None, help="Optional local model directory for GPU/ANE profiles.")
    p.add_argument(
        "--allow-non-quiescent",
        action="store_true",
        help=(
            "Allow emitting a diagnostic receipt when host quiescence fails "
            "(receipt is stamped `quiescent=false, submission_eligible=false` and rejected by bench_submit.py)."
        ),
    )
    p.add_argument("--json-out", type=Path, default=None, help="Write validated JSON receipt to this path.")
    p.add_argument("--markdown-out", type=Path, default=None, help="Write Markdown scorecard to this path.")
    p.add_argument("--json", action="store_true", help="Print full JSON receipt to stdout instead of Markdown summary.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        receipt = run_benchmark(
            profile=args.profile,
            num_docs=args.num_docs,
            dim=args.dim,
            seed=args.seed,
            chain_ops=args.chain_ops,
            rounds=args.rounds,
            stream_buf_mib=args.stream_buf_mib,
            probe_gpu=args.probe_gpu,
            model=args.model,
            allow_non_quiescent=args.allow_non_quiescent,
        )
    except (BenchmarkGateError, ValueError) as exc:
        print(f"[fast-silicon-bench] ERROR: {exc}", file=sys.stderr)
        return 2

    md = render_markdown_scorecard(receipt)
    if args.json_out is not None:
        _atomic_write_text(args.json_out, json.dumps(receipt, indent=2, sort_keys=False) + "\n")
    if args.markdown_out is not None:
        _atomic_write_text(args.markdown_out, md)

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=False))
    else:
        print(md, end="")
    return 0


__all__ = [
    "BenchmarkGateError",
    "DEFAULT_CPU_LOCK_PATH",
    "DEFAULT_GPU_LOCK_PATH",
    "DEFAULT_M4_GPU_LOCK_PATH",
    "DEFAULT_M5_GPU_LOCK_PATH",
    "MIN_CHAIN_OPS",
    "MIN_GPU_PEAK_MHZ_PCT",
    "SCHEMA_VERSION",
    "SUPPLEMENTAL_M1_M3_PROFILES",
    "VALID_PROFILES",
    "build_arg_parser",
    "build_sanitized_agx_telemetry",
    "build_sanitized_hardware_summary",
    "check_repeatability_drift",
    "compute_roofline_utilization",
    "evaluate_receipt_gates",
    "main",
    "render_markdown_scorecard",
    "render_markdown_table_row",
    "resolve_default_gpu_lock_path",
    "resolve_silicon_roofline",
    "run_benchmark",
    "run_cpu_retrieval_workload",
]


if __name__ == "__main__":
    raise SystemExit(main())
