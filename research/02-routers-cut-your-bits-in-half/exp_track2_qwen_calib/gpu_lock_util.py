#!/usr/bin/env python3
"""Shared GPU lock, RUSAGE_INFO_V6 memory telemetry, MATH-500 CoT loader, and math utilities."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

# Ensure workspace fast-silicon packages are importable
_FAST_SILICON = Path(os.environ.get("FAST_SILICON_ROOT", Path(__file__).resolve().parents[3]))
for _p in (
    _FAST_SILICON / "packages" / "fast-shared" / "src",
    _FAST_SILICON / "packages" / "fast-qwen4" / "src",
    _FAST_SILICON / "packages" / "fast-qwen3" / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SANDBOX = Path(__file__).resolve().parent
QWEN4_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp"
    "/snapshots/1818a053e7a73515b84be7661dd628c4db7e375f"
)
QWEN35_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit"
    "/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
)
MATH500_PATH = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500"
    "/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
)
LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")

GIB = float(1 << 30)
GB = 1e9
MIB = float(1 << 20)


@contextmanager
def gpu_lock(label: str = "track2", lock_path: Path = LOCK_PATH):
    """Acquire exclusive flock on /tmp/m4_gpu_validation.lock around GPU execution windows."""
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    t0 = time.perf_counter()
    fcntl.flock(fd, fcntl.LOCK_EX)
    wait_s = time.perf_counter() - t0
    print(f"[GPU_LOCK] Acquired {lock_path} for {label} (waited {wait_s:.2f}s)", flush=True)
    t_acq = time.perf_counter()
    try:
        yield wait_s
    finally:
        held_s = time.perf_counter() - t_acq
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        print(f"[GPU_LOCK] Released {lock_path} for {label} (held {held_s:.2f}s)", flush=True)


def read_swap_mib() -> float:
    if platform.system() != "Darwin":
        return 0.0
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5.0)
        import re

        m = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)\b", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2).upper()
        mult = {"": 1.0 / MIB, "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}[unit]
        return round(val * mult, 3)
    except Exception:
        return 0.0


def mem_snapshot(swap_start_mib: float | None = None) -> dict[str, Any]:
    import mlx.core as mx
    from fast_shared.bench import read_process_rusage_v6

    ru = read_process_rusage_v6(os.getpid())
    phys_gib = float(ru["phys_footprint_bytes"]) / GIB if ru else 0.0
    peak_phys_gib = float(ru["lifetime_max_phys_footprint_bytes"]) / GIB if ru else 0.0
    phys_gb = float(ru["phys_footprint_bytes"]) / GB if ru else 0.0
    peak_phys_gb = float(ru["lifetime_max_phys_footprint_bytes"]) / GB if ru else 0.0
    active_gib = float(mx.get_active_memory()) / GIB
    peak_mlx_gib = float(mx.get_peak_memory()) / GIB
    cache_gib = float(mx.get_cache_memory()) / GIB
    sw_now = read_swap_mib()
    sw_delta = round(max(0.0, sw_now - (swap_start_mib if swap_start_mib is not None else sw_now)), 3)
    return {
        "phys_footprint_gib": round(phys_gib, 4),
        "peak_phys_footprint_gib": round(peak_phys_gib, 4),
        "phys_footprint_gb": round(phys_gb, 4),
        "peak_phys_footprint_gb": round(peak_phys_gb, 4),
        "mlx_active_gib": round(active_gib, 4),
        "mlx_peak_gib": round(peak_mlx_gib, 4),
        "mlx_cache_gib": round(cache_gib, 4),
        "swap_used_mib": sw_now,
        "swap_delta_mib": sw_delta,
    }


def load_math500_stratified(n_total: int = 32) -> list[dict[str, Any]]:
    """Load stratified MATH-500 items across levels 1..5 in deterministic order."""
    rows = [json.loads(line) for line in MATH500_PATH.read_text().splitlines() if line.strip()]
    by_level: dict[int, list[dict[str, Any]]] = {lv: [] for lv in range(1, 6)}
    for r in rows:
        lv = int(r.get("level", 3))
        if lv in by_level:
            by_level[lv].append(r)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < n_total:
        added = False
        for lv in (1, 2, 3, 4, 5):
            if idx < len(by_level[lv]) and len(selected) < n_total:
                selected.append(by_level[lv][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def format_math500_cot_sequence(item: dict[str, Any]) -> str:
    """Format a MATH-500 item with its real reasoning solution as ChatML CoT text."""
    prob = item["problem"].strip()
    sol = item["solution"].strip()
    return (
        "<|im_start|>user\n"
        f"Solve the following math problem step by step:\n{prob}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"
        f"{sol}\n"
        "</think>\n"
        f"Final Answer: \\boxed{{{item['answer']}}}<|im_end|>"
    )


def format_math500_gen_prompt(item: dict[str, Any], *, enable_thinking: bool = True) -> str:
    """Format a MATH-500 problem prompt for autoregressive CoT generation."""
    prob = item["problem"].strip()
    base = (
        "<|im_start|>user\n"
        f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{prob}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    if enable_thinking:
        return base + "<think>\n"
    return base + "<think>\n\n</think>\n\n"


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation (handles ties via average rank, zero scipy dependency)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size or x.size < 2:
        return float("nan")

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        r = np.empty_like(a, dtype=np.float64)
        sa = a[order]
        i = 0
        n = sa.size
        while i < n:
            j = i + 1
            while j < n and sa[j] == sa[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1)
            r[order[i:j]] = avg_rank
            i = j
        return r

    rx = _ranks(x)
    ry = _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else float("nan")


def sharp_c_H(w: float) -> float:
    """Proposition 9.1 sharp Hellinger-KL constant c_H(w) = (e^w(w-1)+1) / (2*(e^(w/2)-1)^2)."""
    if w <= 1e-7:
        return 1.0
    if w > 50.0:
        return 0.5 * (w - 1.0)
    ew = math.exp(w)
    eh = math.exp(0.5 * w)
    return (ew * (w - 1.0) + 1.0) / (2.0 * (eh - 1.0) ** 2)


_COMPILED_KL_FN = None


def _get_compiled_kl_fn():
    global _COMPILED_KL_FN
    if _COMPILED_KL_FN is None:
        import mlx.core as mx

        @mx.compile
        def _kl_kernel(zr_bf, zp_bf):
            zr = zr_bf.astype(mx.float32)
            zp = zp_bf.astype(mx.float32)
            lse_r = mx.logsumexp(zr, axis=-1, keepdims=True)
            lse_p = mx.logsumexp(zp, axis=-1, keepdims=True)
            pr = mx.exp(zr - lse_r)
            pp = mx.exp(zp - lse_p)
            dz = zp - zr
            kl = mx.maximum((lse_p - lse_r).squeeze(-1) - mx.sum(pr * dz, axis=-1), 0.0)
            h2 = mx.maximum(mx.sum(mx.square(mx.sqrt(pr) - mx.sqrt(pp)), axis=-1), 0.0)
            osc = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
            top1_flip = (mx.argmax(zr, axis=-1) != mx.argmax(zp, axis=-1)).astype(mx.float32)
            return kl, h2, osc, top1_flip

        _COMPILED_KL_FN = _kl_kernel
    return _COMPILED_KL_FN


def compute_kl_hellinger_osc_mlx(z_ref, z_pert):
    """Compute exact per-token KL(p_ref||p_pert), H^2(p_ref,p_pert), and logit osc(dz) in fused float32 on GPU.

    Inputs: z_ref, z_pert of shape [T, V] (or [B, T, V]).
    Returns tuple of 1D float32 mx.arrays of length N_tokens: (kl, h2, osc, top1_flip).
    """
    fn = _get_compiled_kl_fn()
    zr = z_ref.reshape(-1, z_ref.shape[-1])
    zp = z_pert.reshape(-1, z_pert.shape[-1])
    return fn(zr, zp)


def compute_token_entropy_stats_mlx(z):
    """Compute exact Shannon entropy H(p_t), Renyi-2 Fisher trace 1 - sum p^2, and top-2 margin m_t."""
    import mlx.core as mx

    zf = z.reshape(-1, z.shape[-1]).astype(mx.float32)
    lse = mx.logsumexp(zf, axis=-1, keepdims=True)
    log_p = zf - lse
    p = mx.exp(log_p)
    ent = -mx.sum(p * log_p, axis=-1)
    curv = 1.0 - mx.sum(p * p, axis=-1)  # exact Tr(H_z(p)) = 1 - e^{-H_2(p)}
    top2 = mx.sort(mx.partition(zf, kth=-2, axis=-1)[:, -2:], axis=-1)
    margin = top2[:, 1] - top2[:, 0]
    top1_p = mx.exp(top2[:, 1] - lse.squeeze(-1))
    return ent, curv, margin, top1_p


def compute_kurtosis_np(arr: np.ndarray) -> float:
    """Standard fourth standardized moment E[(x - mu)^4] / sigma^4 (Gaussian = 3.0)."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    mu = x.mean()
    d = x - mu
    v = np.mean(d * d)
    if v <= 1e-24:
        return 3.0
    return float(np.mean(d ** 4) / (v * v))


def gini_coeff(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64).ravel())
    if x.size == 0 or np.sum(x) <= 0:
        return 0.0
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)
