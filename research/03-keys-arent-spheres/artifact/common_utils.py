#!/usr/bin/env python3
"""Shared utilities for Track 1 Silicon Kernel Sprint (fs-4ihr & fs-nruz).

Includes:
  - Exclusive /tmp/m4_gpu_validation.lock guard (fcntl.flock LOCK_EX)
  - OS physical footprint (RUSAGE_INFO_V6) + MLX peak/active memory telemetry
  - Paired ABBA benchmark runner with pipelined chain_ops
  - Exact FP8 E4M3FN & UFP8 E4M4 LUTs and bit-exact encoders + Metal shader constant headers
  - Exact Regime I (isotropic) & Regime II-B (multiplicative cone) data generators
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import resource
import time
from typing import Any, Callable, Iterator

import mlx.core as mx
import numpy as np

SANDBOX_DIR = Path(__file__).resolve().parent
LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")

# Exact 2-bit Gaussian Lloyd-Max constants (1e-16 stationary)
A_LM = 0.4527800346
B_LM = 1.5104176085
T_LM = 0.9815988216
LAM0 = 0.5 * (B_LM + A_LM)       # 0.9815988216
LAM1 = 0.5 * (B_LM - A_LM)       # 0.5288187869
LAM_RATIO = LAM1 / LAM0          # 0.5387320922
MU1 = math.sqrt(2.0 / math.pi)   # 0.7978845608
RHO_S0_S1 = 2.0 * math.erfc(T_LM / math.sqrt(2.0)) - 1.0  # -0.347409...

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


def get_os_memory_footprint() -> dict[str, float]:
    """Read current & lifetime-max OS physical footprint via RUSAGE_INFO_V6 (fallback V4)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    is_darwin = platform.system() == "Darwin"
    rss_b = int(ru.ru_maxrss) if is_darwin else int(ru.ru_maxrss) * 1024
    if not is_darwin:
        return {
            "phys_footprint_gb": round(rss_b / 1e9, 6),
            "peak_phys_footprint_gb": round(rss_b / 1e9, 6),
            "maxrss_gb": round(rss_b / 1e9, 6),
        }
    buf = ctypes.create_string_buffer(512)
    lib = _load_libproc()
    rc = lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V6, ctypes.byref(buf))
    if rc != 0:
        rc = lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf))
    if rc != 0:
        return {
            "phys_footprint_gb": round(rss_b / 1e9, 6),
            "peak_phys_footprint_gb": round(rss_b / 1e9, 6),
            "maxrss_gb": round(rss_b / 1e9, 6),
        }
    phys_now = int.from_bytes(buf.raw[_PHYS_FOOTPRINT_OFFSET : _PHYS_FOOTPRINT_OFFSET + 8], "little")
    phys_peak = int.from_bytes(
        buf.raw[_LIFETIME_MAX_FOOTPRINT_OFFSET : _LIFETIME_MAX_FOOTPRINT_OFFSET + 8], "little"
    )
    return {
        "phys_footprint_gb": round(phys_now / 1e9, 6),
        "peak_phys_footprint_gb": round(phys_peak / 1e9, 6),
        "maxrss_gb": round(rss_b / 1e9, 6),
    }


def get_memory_snapshot() -> dict[str, float]:
    """Combined OS physical footprint + MLX active/peak/cache memory (all decimal GB)."""
    out = get_os_memory_footprint()
    out["mlx_active_gb"] = round(float(mx.get_active_memory()) / 1e9, 6)
    out["mlx_peak_gb"] = round(float(mx.get_peak_memory()) / 1e9, 6)
    out["mlx_cache_gb"] = round(float(mx.get_cache_memory()) / 1e9, 6)
    return out


def mx_sync() -> None:
    if hasattr(mx, "synchronize"):
        mx.synchronize()


@contextmanager
def gpu_lock(tag: str = "", lock_path: Path = LOCK_PATH) -> Iterator[dict[str, float]]:
    """Acquire exclusive fcntl.flock on /tmp/m4_gpu_validation.lock for a GPU window."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    t_req = time.perf_counter()
    fcntl.flock(fd, fcntl.LOCK_EX)
    t_acq = time.perf_counter()
    info = {"wait_s": round(t_acq - t_req, 4), "hold_s": 0.0}
    try:
        yield info
    finally:
        try:
            mx_sync()
        except Exception:
            pass
        info["hold_s"] = round(time.perf_counter() - t_acq, 4)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def time_chain_us(
    fn_step: Callable[[int], Any],
    *,
    chain_ops: int = 1,
    warmup: int = 5,
    iters: int = 15,
) -> float:
    """Time pipelined chain_ops calls inside a single mx.eval + mx.synchronize."""
    c_ops = max(1, int(chain_ops))
    for _ in range(warmup):
        outs = [fn_step(s) for s in range(c_ops)]
        mx.eval(*outs)
    mx_sync()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn_step(s) for s in range(c_ops)]
        mx.eval(*outs)
        mx_sync()
        samples.append(((time.perf_counter() - t0) * 1e6) / float(c_ops))
    return float(np.median(samples))


def abba_bench(
    fn_a: Callable[[int], Any],
    fn_b: Callable[[int], Any],
    *,
    chain_ops: int = 1,
    warmup: int = 4,
    iters: int = 12,
    pairs: int = 3,
) -> dict[str, Any]:
    """Strict interleaved A -> B -> B -> A paired benchmark with peak/end memory tracking."""
    mx.reset_peak_memory()
    # Warmup both arms once before paired sampling
    for _ in range(max(1, warmup)):
        mx.eval(*[fn_a(s) for s in range(chain_ops)])
        mx.eval(*[fn_b(s) for s in range(chain_ops)])
    mx_sync()

    # Measure arm-specific MLX peak deltas cleanly
    mx.reset_peak_memory()
    mx.eval(*[fn_a(s) for s in range(chain_ops)])
    mx_sync()
    a_peak_gb = float(mx.get_peak_memory()) / 1e9

    mx.reset_peak_memory()
    mx.eval(*[fn_b(s) for s in range(chain_ops)])
    mx_sync()
    b_peak_gb = float(mx.get_peak_memory()) / 1e9

    ta_all: list[float] = []
    tb_all: list[float] = []
    pair_speedups: list[float] = []

    for _ in range(max(1, pairs)):
        a1 = time_chain_us(fn_a, chain_ops=chain_ops, warmup=2, iters=iters)
        b1 = time_chain_us(fn_b, chain_ops=chain_ops, warmup=2, iters=iters)
        b2 = time_chain_us(fn_b, chain_ops=chain_ops, warmup=2, iters=iters)
        a2 = time_chain_us(fn_a, chain_ops=chain_ops, warmup=2, iters=iters)
        ta_all.extend([a1, a2])
        tb_all.extend([b1, b2])
        pair_speedups.append((0.5 * (a1 + a2)) / max(0.5 * (b1 + b2), 1e-9))

    a_med = float(np.median(ta_all))
    b_med = float(np.median(tb_all))
    sp_med = float(np.median(pair_speedups))
    mem = get_memory_snapshot()
    return {
        "a_med_us": round(a_med, 3),
        "b_med_us": round(b_med, 3),
        "speedup": round(sp_med, 4),
        "pair_speedups": [round(x, 4) for x in pair_speedups],
        "a_samples_us": [round(x, 3) for x in ta_all],
        "b_samples_us": [round(x, 3) for x in tb_all],
        "a_mlx_peak_gb": round(a_peak_gb, 6),
        "b_mlx_peak_gb": round(b_peak_gb, 6),
        "peak_mem_delta_gb": round(b_peak_gb - a_peak_gb, 6),
        "os_peak_phys_gb": mem["peak_phys_footprint_gb"],
        "os_end_phys_gb": mem["phys_footprint_gb"],
        "mlx_end_active_gb": mem["mlx_active_gb"],
    }


# ---------------------------------------------------------------------------
# Exact FP8 E4M3FN (signed) & UFP8 E4M4 (unsigned) LUTs + Encoders
# Every representable value in both formats is 100% EXACT in IEEE FP16 (half)!
# ---------------------------------------------------------------------------

def build_fp8_e4m3_lut() -> np.ndarray:
    """256-entry exact FP8 E4M3FN signed decode table (bias=7, max finite 448.0)."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            val = mant * (2.0 ** -9)
        elif exp == 15 and mant == 7:
            val = 448.0  # clamp NaN slot safely to max finite
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[code] = sign * val
    # Verify exact half round-trip
    assert np.array_equal(lut.astype(np.float16).astype(np.float32), lut)
    return lut


def build_ufp8_e4m4_lut() -> np.ndarray:
    """256-entry exact unsigned FP8 E4M4 decode table (bias=7, max finite 496.0)."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        exp = (code >> 4) & 0xF
        mant = code & 0xF
        if exp == 0:
            val = mant * (2.0 ** -10)
        else:
            val = (1.0 + mant / 16.0) * (2.0 ** (exp - 7))
        lut[code] = val
    assert np.array_equal(lut.astype(np.float16).astype(np.float32), lut)
    return lut


FP8_E4M3_LUT = build_fp8_e4m3_lut()
UFP8_E4M4_LUT = build_ufp8_e4m4_lut()


def encode_fp8_e4m3_u8(x: np.ndarray) -> np.ndarray:
    """Encode float32 array to uint8 FP8 E4M3FN codes matching FP8_E4M3_LUT."""
    xf = np.asarray(x, dtype=np.float32)
    neg = (xf < 0.0).astype(np.uint8) << 7
    ax = np.minimum(np.abs(xf), 448.0)
    codes = np.zeros(ax.shape, dtype=np.uint8)

    sub = ax < (2.0 ** -6)
    if np.any(sub):
        q_sub = np.round(ax[sub] * (2.0 ** 9)).astype(np.int32)
        q_sub = np.clip(q_sub, 0, 8)
        # q_sub == 8 carries to exp=1, mant=0 -> code 0x08
        codes[sub] = q_sub.astype(np.uint8)

    norm = ~sub
    if np.any(norm):
        v = ax[norm]
        exp_unbiased = np.clip(np.floor(np.log2(v)).astype(np.int32), -6, 8)
        mant = np.round((v / (2.0 ** exp_unbiased) - 1.0) * 8.0).astype(np.int32)
        carry = mant >= 8
        mant[carry] = 0
        exp_unbiased[carry] += 1
        # Clamp max to exp=8 (biased 15), mant=6 (448.0)
        over = (exp_unbiased > 8) | ((exp_unbiased == 8) & (mant >= 7))
        exp_unbiased[over] = 8
        mant[over] = 6
        exp_biased = (exp_unbiased + 7).astype(np.uint8)
        codes[norm] = (exp_biased << 3) | mant.astype(np.uint8)

    # Zero has sign bit 0 cleanly
    is_zero = codes == 0
    out = neg | codes
    out[is_zero] = 0
    return out


def encode_ufp8_e4m4_u8(x: np.ndarray) -> np.ndarray:
    """Encode non-negative float32 array to uint8 UFP8 E4M4 codes matching UFP8_E4M4_LUT."""
    xf = np.asarray(x, dtype=np.float32)
    ax = np.clip(xf, 0.0, 496.0)
    codes = np.zeros(ax.shape, dtype=np.uint8)

    sub = (ax < (2.0 ** -6)) & (xf >= 1e-6)
    if np.any(sub):
        q_sub = np.round(ax[sub] * (2.0 ** 10)).astype(np.int32)
        q_sub = np.clip(q_sub, 0, 16)
        codes[sub] = q_sub.astype(np.uint8)

    norm = (ax >= (2.0 ** -6)) & (xf >= 1e-6)
    if np.any(norm):
        v = ax[norm]
        exp_unbiased = np.clip(np.floor(np.log2(v)).astype(np.int32), -6, 8)
        mant = np.round((v / (2.0 ** exp_unbiased) - 1.0) * 16.0).astype(np.int32)
        carry = mant >= 16
        mant[carry] = 0
        exp_unbiased[carry] += 1
        over = exp_unbiased > 8
        exp_unbiased[over] = 8
        mant[over] = 15
        exp_biased = (exp_unbiased + 7).astype(np.uint8)
        codes[norm] = (exp_biased << 4) | mant.astype(np.uint8)

    return codes


def metal_fp8_lut_header() -> str:
    """Emit Metal constant half LUTs (512 B each in constant cache) for FP8 E4M3 & UFP8 E4M4."""
    def _fmt(arr: np.ndarray) -> str:
        vals = [f"half({float(v)!r}f)" for v in arr]
        lines = []
        for i in range(0, 256, 8):
            lines.append("    " + ", ".join(vals[i : i + 8]) + ",")
        return "\n".join(lines)

    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "constant half FP8_E4M3_LUT[256] = {\n"
        + _fmt(FP8_E4M3_LUT)
        + "\n};\n"
        "constant half UFP8_E4M4_LUT[256] = {\n"
        + _fmt(UFP8_E4M4_LUT)
        + "\n};\n"
    )


# ---------------------------------------------------------------------------
# Orthogonal Transforms & Synthetic KV Regimes (Isotropic & Multiplicative Cone II-B)
# ---------------------------------------------------------------------------

def sample_haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random orthogonal matrix in O(d) via Mezzadri QR correction."""
    z = rng.standard_normal((d, d))
    q, r = np.linalg.qr(z)
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1.0
    return (q * diag[None, :]).astype(np.float32)


def make_householder_basis(e0: np.ndarray) -> np.ndarray:
    """Orthonormal basis P of shape (d-1, d) for e0^perp via Householder reflection."""
    d = len(e0)
    e = e0.astype(np.float64)
    e /= np.linalg.norm(e)
    target = np.zeros(d, dtype=np.float64)
    target[0] = -1.0 if e[0] >= 0.0 else 1.0
    v = e - target
    v /= np.linalg.norm(v)
    h = np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v)
    return h[1:, :].astype(np.float32)


def fwht_last(x: np.ndarray) -> np.ndarray:
    h = np.array(x, dtype=np.float32, copy=True)
    d = h.shape[-1]
    assert (d & (d - 1)) == 0
    step = 1
    while step < d:
        h = h.reshape(*h.shape[:-1], d // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = np.stack([a + b, a - b], axis=-2).reshape(*x.shape)
        step *= 2
    return h * (1.0 / math.sqrt(float(d)))


def make_kv_regime_isotropic(
    seq_len: int,
    d: int,
    n_queries: int,
    seed: int = 101,
    needle_cos: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regime I: Unit-sphere isotropic keys + weak NoLiMa needle (cos=0.45)."""
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((seq_len, d)).astype(np.float32)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    # Adjust needle_cos slightly for d=256 so FP32 Needle@64 is 100% while still challenging
    nc = needle_cos if d == 128 else 0.35
    queries = np.empty((n_queries, d), dtype=np.float32)
    needles = np.empty(n_queries, dtype=np.int32)
    for i in range(n_queries):
        star = int(rng.integers(0, seq_len))
        ks = k[star]
        w = rng.standard_normal(d).astype(np.float32)
        w -= np.dot(w, ks) * ks
        w /= np.linalg.norm(w)
        queries[i] = nc * ks + math.sqrt(1.0 - nc * nc) * w
        needles[i] = star
    return k, queries, needles


def make_kv_regime_iib_cone(
    seq_len: int,
    d: int,
    n_queries: int,
    seed: int = 221,
    kappa: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regime II-B Unpinned: True Theorem 1 multiplicative cone (kappa=3.0) + 35%-energy
    Rank-4 drift + 3x RoPE channel skew + log-normal radii (sigma=0.55) + 16 initial 8x sinks
    + orthogonal semantic needle with ~100% FP32 Needle@64.
    """
    rng = np.random.default_rng(seed)
    mu_dir = rng.standard_normal(d).astype(np.float32)
    mu_dir /= np.linalg.norm(mu_dir)
    u4 = rng.standard_normal((4, d)).astype(np.float32)
    for r in range(4):
        u4[r] -= np.dot(u4[r], mu_dir) * mu_dir
        for prev in range(r):
            u4[r] -= np.dot(u4[r], u4[prev]) * u4[prev]
        u4[r] /= np.linalg.norm(u4[r])

    ch_scale = np.ones(d, dtype=np.float32)
    ch_scale[: d // 4] = 3.0
    ch_scale /= math.sqrt(float(np.mean(ch_scale ** 2)))

    bg = rng.standard_normal((seq_len, d)).astype(np.float32) * ch_scale[None, :]
    bg -= (bg @ mu_dir)[:, None] * mu_dir[None, :]
    bg -= (bg @ u4.T) @ u4
    bg /= np.linalg.norm(bg, axis=1, keepdims=True)
    lr = rng.standard_normal((seq_len, 4)).astype(np.float32)
    lr /= np.linalg.norm(lr, axis=1, keepdims=True)
    u = math.sqrt(0.65) * bg + math.sqrt(0.35) * (lr @ u4)
    u /= np.linalg.norm(u, axis=1, keepdims=True)

    radii = np.exp(rng.normal(0.0, 0.55, size=seq_len)).astype(np.float32)
    radii[:16] = np.exp(rng.normal(0.0, 0.20, size=16)).astype(np.float32) * 8.0

    k = radii[:, None] * ((kappa * mu_dir[None, :] + u) / math.sqrt(kappa * kappa + 1.0))

    p75, p95 = float(np.percentile(radii[16:], 75)), float(np.percentile(radii[16:], 95))
    cand_needles = np.where((np.arange(seq_len) >= 16) & (radii >= p75) & (radii <= p95))[0]
    q_rng = np.random.default_rng(seed + 20000)
    queries = np.empty((n_queries, d), dtype=np.float32)
    needles = np.empty(n_queries, dtype=np.int32)
    # 0.85 for d=128 matches dossier; 0.75 for d=256 maintains exact 100% FP32 Needle@64
    alpha_n = 0.85 if d == 128 else 0.75
    for i in range(n_queries):
        star = int(q_rng.choice(cand_needles))
        b_star = bg[star]
        w = q_rng.standard_normal(d).astype(np.float32)
        w -= np.dot(w, mu_dir) * mu_dir
        w -= (w @ u4.T) @ u4
        w -= np.dot(w, b_star) * b_star
        w /= np.linalg.norm(w)
        queries[i] = alpha_n * b_star + math.sqrt(1.0 - alpha_n * alpha_n) * w
        needles[i] = star
    return k, queries, needles


def eval_retrieval_metrics(
    exact_scores: np.ndarray,
    approx_scores: np.ndarray,
    needles: np.ndarray,
    *,
    k_ret: int = 64,
    temp: float = 0.10,
) -> dict[str, float]:
    """Compute Rec@k, Mass@k, Needle@k, FP32 Needle@k, and Score MSE over (Q, L) arrays."""
    nq = exact_scores.shape[0]
    recs, masses, nhits, fp32_hits, mses = [], [], [], [], []
    for i in range(nq):
        ex = exact_scores[i]
        ap = approx_scores[i]
        t_top = np.argpartition(-ex, k_ret - 1)[:k_ret]
        p_top = np.argpartition(-ap, k_ret - 1)[:k_ret]
        s_t = set(t_top.tolist())
        s_p = set(p_top.tolist())
        recs.append(len(s_t & s_p) / float(k_ret))
        star = int(needles[i])
        fp32_hits.append(1.0 if star in s_t else 0.0)
        nhits.append(1.0 if star in s_p else 0.0)
        scaled = (ex - float(np.max(ex))) / temp
        w = np.exp(np.clip(scaled, -60.0, 0.0))
        masses.append(float(np.sum(w[p_top])) / max(float(np.sum(w[t_top])), 1e-12))
        mses.append(float(np.mean((ap - ex) ** 2)))
    return {
        f"rec_at_{k_ret}_pct": round(float(np.mean(recs)) * 100.0, 2),
        f"mass_at_{k_ret}_pct": round(float(np.mean(masses)) * 100.0, 2),
        f"needle_at_{k_ret}_pct": round(float(np.mean(nhits)) * 100.0, 2),
        f"fp32_needle_at_{k_ret}_pct": round(float(np.mean(fp32_hits)) * 100.0, 2),
        "score_mse": round(float(np.mean(mses)), 6),
    }


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
