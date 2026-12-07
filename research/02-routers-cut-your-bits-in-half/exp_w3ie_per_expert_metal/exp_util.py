#!/usr/bin/env python3
"""Shared lock, OS/MLX memory telemetry, and ABBA benchmarking utilities for Paper #2 exp_w3ie."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Iterator

import numpy as np

# Ensure workspace fast-silicon packages are importable (strictly read-only!)
FAST_SILICON = Path("/Users/mikewolfd/Work/fast-silicon")
for _p in (
    FAST_SILICON / "packages" / "fast-shared" / "src",
    FAST_SILICON / "packages" / "fast-qwen4" / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_DIR = Path(__file__).resolve().parent
TRACK2_DIR = OUT_DIR.parent / "exp_track2_qwen_calib"
QWEN4_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp"
    "/snapshots/1818a053e7a73515b84be7661dd628c4db7e375f"
)
MATH500_PATH = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500"
    "/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
)
LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")

GIB = float(1 << 30)
GB = 1e9
MIB = float(1 << 20)

_RUSAGE_INFO_V4 = 4
_RUSAGE_INFO_V6 = 6
_PHYS_FOOTPRINT_OFFSET = 72
_LIFETIME_MAX_FOOTPRINT_OFFSET = 240
_LIBPROC_CACHE: Any = None


def _load_libproc() -> Any:
    global _LIBPROC_CACHE
    if _LIBPROC_CACHE is None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        _LIBPROC_CACHE = lib
    return _LIBPROC_CACHE


def read_swap_mib() -> float:
    if platform.system() != "Darwin":
        return 0.0
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5.0)
        m = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)\b", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2).upper()
        mult = {"": 1.0 / MIB, "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}[unit]
        return round(val * mult, 3)
    except Exception:
        return 0.0


def get_os_memory_footprint() -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    is_darwin = platform.system() == "Darwin"
    rss_b = int(ru.ru_maxrss) if is_darwin else int(ru.ru_maxrss) * 1024
    if not is_darwin:
        return {
            "phys_footprint_gib": round(rss_b / GIB, 4),
            "peak_phys_footprint_gib": round(rss_b / GIB, 4),
            "phys_footprint_gb": round(rss_b / GB, 4),
            "peak_phys_footprint_gb": round(rss_b / GB, 4),
        }
    buf = ctypes.create_string_buffer(512)
    lib = _load_libproc()
    rc = lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V6, ctypes.byref(buf))
    if rc != 0:
        rc = lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf))
    if rc != 0:
        return {
            "phys_footprint_gib": round(rss_b / GIB, 4),
            "peak_phys_footprint_gib": round(rss_b / GIB, 4),
            "phys_footprint_gb": round(rss_b / GB, 4),
            "peak_phys_footprint_gb": round(rss_b / GB, 4),
        }
    phys_now = int.from_bytes(buf.raw[_PHYS_FOOTPRINT_OFFSET : _PHYS_FOOTPRINT_OFFSET + 8], "little")
    phys_peak = int.from_bytes(
        buf.raw[_LIFETIME_MAX_FOOTPRINT_OFFSET : _LIFETIME_MAX_FOOTPRINT_OFFSET + 8], "little"
    )
    return {
        "phys_footprint_gib": round(phys_now / GIB, 4),
        "peak_phys_footprint_gib": round(phys_peak / GIB, 4),
        "phys_footprint_gb": round(phys_now / GB, 4),
        "peak_phys_footprint_gb": round(phys_peak / GB, 4),
    }


def mem_snapshot(swap_start_mib: float | None = None) -> dict[str, Any]:
    import mlx.core as mx

    os_mem = get_os_memory_footprint()
    sw_now = read_swap_mib()
    sw_delta = round(max(0.0, sw_now - (swap_start_mib if swap_start_mib is not None else sw_now)), 3)
    return {
        **os_mem,
        "mlx_active_gib": round(float(mx.get_active_memory()) / GIB, 4),
        "mlx_peak_gib": round(float(mx.get_peak_memory()) / GIB, 4),
        "mlx_cache_gib": round(float(mx.get_cache_memory()) / GIB, 4),
        "swap_used_mib": sw_now,
        "swap_delta_mib": sw_delta,
    }


@contextmanager
def gpu_lock(label: str = "exp_w3ie", lock_path: Path = LOCK_PATH) -> Iterator[dict[str, float]]:
    """Acquire exclusive flock on /tmp/m4_gpu_validation.lock around GPU execution windows."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    t_req = time.perf_counter()
    fcntl.flock(fd, fcntl.LOCK_EX)
    t_acq = time.perf_counter()
    wait_s = t_acq - t_req
    info = {"wait_s": round(wait_s, 4), "hold_s": 0.0}
    print(f"[GPU_LOCK] Acquired {lock_path} for {label} (waited {wait_s:.2f}s)", flush=True)
    try:
        yield info
    finally:
        try:
            import mlx.core as mx
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
        held_s = time.perf_counter() - t_acq
        info["hold_s"] = round(held_s, 4)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        print(f"[GPU_LOCK] Released {lock_path} for {label} (held {held_s:.2f}s)", flush=True)


def time_chain_us(
    fn_step: Callable[[int], Any],
    *,
    chain_ops: int = 32,
    warmup: int = 4,
    iters: int = 12,
) -> float:
    """Time pipelined chain_ops calls inside a single mx.eval + mx.synchronize."""
    import mlx.core as mx

    c_ops = max(1, int(chain_ops))
    for _ in range(warmup):
        outs = [fn_step(s) for s in range(c_ops)]
        mx.eval(*outs)
    mx.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn_step(s) for s in range(c_ops)]
        mx.eval(*outs)
        mx.synchronize()
        samples.append(((time.perf_counter() - t0) * 1e6) / float(c_ops))
    return float(np.median(samples))


def abba_bench(
    fn_a: Callable[[int], Any],
    fn_b: Callable[[int], Any],
    *,
    chain_ops: int = 32,
    warmup: int = 3,
    iters: int = 11,
    pairs: int = 3,
) -> dict[str, Any]:
    """Strict interleaved A -> B -> B -> A paired benchmark with peak memory tracking."""
    import mlx.core as mx

    for _ in range(max(1, warmup)):
        mx.eval(*[fn_a(s) for s in range(chain_ops)])
        mx.eval(*[fn_b(s) for s in range(chain_ops)])
    mx.synchronize()

    mx.reset_peak_memory()
    mx.eval(*[fn_a(s) for s in range(chain_ops)])
    mx.synchronize()
    a_peak_gb = float(mx.get_peak_memory()) / GB

    mx.reset_peak_memory()
    mx.eval(*[fn_b(s) for s in range(chain_ops)])
    mx.synchronize()
    b_peak_gb = float(mx.get_peak_memory()) / GB

    ta_all: list[float] = []
    tb_all: list[float] = []
    pair_ratios: list[float] = []
    pair_speedups: list[float] = []

    for _ in range(max(1, pairs)):
        a1 = time_chain_us(fn_a, chain_ops=chain_ops, warmup=2, iters=iters)
        b1 = time_chain_us(fn_b, chain_ops=chain_ops, warmup=2, iters=iters)
        b2 = time_chain_us(fn_b, chain_ops=chain_ops, warmup=2, iters=iters)
        a2 = time_chain_us(fn_a, chain_ops=chain_ops, warmup=2, iters=iters)
        ta_all.extend([a1, a2])
        tb_all.extend([b1, b2])
        ma = 0.5 * (a1 + a2)
        mb = 0.5 * (b1 + b2)
        pair_ratios.append(mb / max(ma, 1e-9))
        pair_speedups.append(ma / max(mb, 1e-9))

    a_med = float(np.median(ta_all))
    b_med = float(np.median(tb_all))
    mem = mem_snapshot()
    return {
        "a_med_us": round(a_med, 3),
        "b_med_us": round(b_med, 3),
        "ratio_b_over_a": round(float(np.median(pair_ratios)), 4),
        "speedup_a_over_b": round(float(np.median(pair_speedups)), 4),
        "a_samples_us": [round(x, 3) for x in ta_all],
        "b_samples_us": [round(x, 3) for x in tb_all],
        "a_peak_mlx_gb": round(a_peak_gb, 4),
        "b_peak_mlx_gb": round(b_peak_gb, 4),
        "mem_snapshot": mem,
    }


def load_math500_stratified(n_total: int = 32) -> list[dict[str, Any]]:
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


_COMPILED_KL_FN = None


def compute_kl_hellinger_osc_mlx(z_ref, z_pert):
    global _COMPILED_KL_FN
    import mlx.core as mx

    if _COMPILED_KL_FN is None:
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

    zr = z_ref.reshape(-1, z_ref.shape[-1])
    zp = z_pert.reshape(-1, z_pert.shape[-1])
    return _COMPILED_KL_FN(zr, zp)
