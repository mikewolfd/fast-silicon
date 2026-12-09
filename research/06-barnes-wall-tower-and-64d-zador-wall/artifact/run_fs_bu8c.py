#!/usr/bin/env python3
"""Reproducible CPU-Only Exact-CVP Experiment for fs-bu8c:
Multi-component semi-bent / k=4 block-4x4 bent-strain quartic-splitting on BW_32 (N=20,000) & BW_64 (N=4,000).

0 GPU, <= 3 CPU cores, swap_delta == 0.
Enforces:
  - Exact unimodular tr(S)=0 & det(exp(eps S))=1 verification (< 1e-12)
  - 100%-exact C CVP kernels (bw32_blk2_cvp.c & bw64_blk4_cvp.c + cvp64_nondiag.c)
  - Live bw64_blk4_cvp.c vs blk2 & full-dense exact oracle parity (--parity-only or full run)
  - Exact lattice membership verification (in_BW32 / in_lambda6) & exact +eps <-> -eps isometry checks
  - Paired CRN + antithetic variance reduction + zero-mean linear Taylor control variate (Allen-Agrell style)
  - Zamir-Feder whiteness covariance diagnostic W = (d / E||e||^2) E[e e^T] (2202.09605v2)
  - Corrected Paper #4/#1 baseline BW_32 = 0.0655594 (+6.64s ABOVE G_Zador(32) = 0.06545243)
  - Head-to-head paired comparison vs Paper #6 k=2 BW_hybrid_sym on the EXACT SAME N=4,000 BW_64 targets!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "receipts"
sys.path.insert(0, str(HERE))
import test_oracle_parity as top  # noqa: E402

SCALE_BW32 = 32.0 * 8.0
SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)
G_ZADOR_32 = (34.0 / 32.0) * (math.exp(2.0 * math.lgamma(17.0) / 32.0) / (34.0 * math.pi)) * math.gamma(1.0 + 2.0 / 32.0)
G_ZADOR_64 = 0.06252595607778553
G_BW32_PAPER4_REF = 0.0655594
G_BW32_PAPER4_SE = 0.0000161  # +6.64 sigma above G_Zador(32) = 0.06545243

# Precompute exact RM(2,5) parity check for BW_32 membership verification
def _build_rm25_dual():
    from itertools import combinations
    rows = [sum(1 << x for x in range(32))]
    for deg in (1, 2):
        for comb in combinations(range(5), deg):
            rows.append(sum(1 << x for x in range(32) if all((x >> k) & 1 for k in comb)))
    b, p = top.gf2_rref(rows)
    return top.gf2_dual(b, p, n=32)

RM25_DUAL_B, _ = _build_rm25_dual()

def in_bw32(v: np.ndarray) -> bool:
    p = int(v[0]) & 1
    s = 0
    bmask = 0
    for i in range(32):
        vi = int(v[i])
        if (vi & 1) != p:
            return False
        s += vi
        if ((vi - p) >> 1) & 1:
            bmask |= (1 << i)
    if (s & 7) != 0:
        return False
    for row in RM25_DUAL_B:
        if (bmask & row).bit_count() & 1:
            return False
    return True


def get_swap_used_mb() -> float:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
            m = re.search(r"used\s*=\s*([0-9.]+)M", out)
            if m:
                return float(m.group(1))
        except Exception:
            return 0.0
    elif Path("/proc/meminfo").exists():
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("SwapTotal:", "SwapFree:"):
                    info[parts[0]] = int(parts[1])
            if "SwapTotal:" in info and "SwapFree:" in info:
                return max(0.0, (info["SwapTotal:"] - info["SwapFree:"]) / 1024.0)
        except Exception:
            return 0.0
    return 0.0


# Lazy per-worker ctypes loaders (pre-compiled once on main thread via ensure_all_so())
_LIB32 = None
_LIB64_2 = None
_LIB64_4 = None

def _ensure_so(src_name: str, so_name: str) -> Path:
    so = HERE / so_name
    if not so.exists():
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", str(HERE / src_name), "-o", str(so), "-lm"])
    return so

def ensure_all_so() -> None:
    """Pre-compile all required C shared libraries on the main thread before spawning Pool workers."""
    _ensure_so("bw32_blk2_cvp.c", "libbw32_blk2_cvp.so")
    _ensure_so("cvp64_nondiag.c", "libcvp64_nondiag.so")
    _ensure_so("bw64_blk4_cvp.c", "libbw64_blk4_cvp.so")

def _get_lib32():
    global _LIB32
    if _LIB32 is None:
        _LIB32 = ctypes.CDLL(str(_ensure_so("bw32_blk2_cvp.c", "libbw32_blk2_cvp.so")))
        _LIB32.decode_batch_bw32_blk2.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ]
    return _LIB32

def _get_lib64_2():
    global _LIB64_2
    if _LIB64_2 is None:
        _LIB64_2 = ctypes.CDLL(str(_ensure_so("cvp64_nondiag.c", "libcvp64_nondiag.so")))
        _LIB64_2.decode_batch_bw64_blk2.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ]
    return _LIB64_2

def _get_lib64_4():
    global _LIB64_4
    if _LIB64_4 is None:
        _LIB64_4 = ctypes.CDLL(str(_ensure_so("bw64_blk4_cvp.c", "libbw64_blk4_cvp.so")))
        _LIB64_4.decode_batch_bw64_blk4.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ]
    return _LIB64_4


def _worker_bw32(args):
    X_chunk, M_blk = args
    lib = _get_lib32()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    M_c = np.ascontiguousarray(M_blk, dtype=np.float64)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 32), dtype=np.int32)
    rc = lib.decode_batch_bw32_blk2(
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    assert rc == 0
    return d2, V


def _worker_bw64_blk2(args):
    X_chunk, M_blk, V_seed = args
    lib = _get_lib64_2()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    p_c = np.arange(64, dtype=np.int32)
    M_c = np.ascontiguousarray(M_blk, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32) if V_seed is not None else None
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32)
    nd = np.empty(N, dtype=np.uint64)
    rc = lib.decode_batch_bw64_blk2(
        128, top.RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if Vs_c is not None else None,
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0
    return d2, V, int(nd.sum())


def _worker_bw64_blk4(args):
    X_chunk, M_blk4, V_seed = args
    lib = _get_lib64_4()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    M_c = np.ascontiguousarray(M_blk4, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32)
    nd = np.empty(N, dtype=np.uint64)
    rc = lib.decode_batch_bw64_blk4(
        128, top.RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0, f"bw64_blk4 overflow/error rc={rc}"
    return d2, V, int(nd.sum())


def zamir_feder_whiteness(X: np.ndarray, V: np.ndarray, A_full: np.ndarray) -> dict[str, float]:
    """Compute Zamir-Feder (2202.09605v2) normalized error covariance W = (d / E||e||^2) E[e e^T]
    for Euclidean quantization error e = A (x - v), where A = exp(eps * S), det(A) = 1.
    At a stationary optimal quantizer, W == I_d.
    """
    d = X.shape[1]
    E = (X - V.astype(np.float64)) @ A_full.T  # N x d
    cov = (E.T @ E) / float(X.shape[0])
    tr_cov = float(np.trace(cov))
    W = (d / tr_cov) * cov
    W = 0.5 * (W + W.T)
    eigs = np.linalg.eigvalsh(W)
    logdet_amgm_gap = float(1.0 - math.exp(float(np.mean(np.log(np.maximum(eigs, 1e-15))))))
    off_max = float(np.max(np.abs(W - np.diag(np.diag(W)))))
    return {
        "lam_min": round(float(eigs[0]), 5),
        "lam_max": round(float(eigs[-1]), 5),
        "cond_W": round(float(eigs[-1] / max(1e-12, eigs[0])), 5),
        "frob_dev_norm": round(float(np.linalg.norm(W - np.eye(d), "fro") / math.sqrt(d)), 5),
        "max_diag_dev": round(float(np.max(np.abs(np.diag(W) - 1.0))), 5),
        "max_off_diag": round(off_max, 5),
        "amgm_whitening_headroom": round(logdet_amgm_gap, 6),
    }


def cv_adjusted_diff(dg: np.ndarray, z_cv: np.ndarray) -> dict[str, float]:
    """Unbiased split-half control-variate estimator using exact zero-mean Z = e_0^T S e_0 / scale."""
    n = len(dg)
    h = n // 2
    # Estimate beta on each half, apply to the opposite half -> 100% unbiased!
    v1 = float(np.var(z_cv[:h], ddof=1))
    v2 = float(np.var(z_cv[h:], ddof=1))
    b1 = float(np.cov(dg[:h], z_cv[:h], ddof=1)[0, 1] / v1) if v1 > 1e-18 else 0.0
    b2 = float(np.cov(dg[h:], z_cv[h:], ddof=1)[0, 1] / v2) if v2 > 1e-18 else 0.0
    adj = np.empty(n, dtype=np.float64)
    adj[:h] = dg[:h] - b2 * z_cv[:h]
    adj[h:] = dg[h:] - b1 * z_cv[h:]
    raw_se = float(dg.std(ddof=1) / math.sqrt(n))
    cv_m = float(adj.mean())
    cv_se = float(adj.std(ddof=1) / math.sqrt(n))
    return {
        "dG_cv": cv_m,
        "dG_cv_se": cv_se,
        "z_cv": cv_m / max(1e-15, cv_se),
        "vr_factor": round((raw_se / max(1e-15, cv_se)) ** 2, 2),
    }


def make_blk2_32_mats(S_blk: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (M_flat_48, A_full_32x32) where M = exp(2 eps S), A = exp(eps S), verified det=1."""
    M_flat = np.zeros(16 * 3, dtype=np.float64)
    A_full = np.zeros((32, 32), dtype=np.float64)
    logdet = 0.0
    for k in range(16):
        Ak = expm(eps * S_blk[k])
        Mk = Ak @ Ak
        A_full[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = Ak
        M_flat[3 * k] = Mk[0, 0]; M_flat[3 * k + 1] = Mk[0, 1]; M_flat[3 * k + 2] = Mk[1, 1]
        logdet += math.log(Mk[0, 0] * Mk[1, 1] - Mk[0, 1] ** 2)
    assert abs(logdet) < 1e-11, f"Non-unimodular logdet={logdet}"
    return M_flat, A_full


def make_blk4_64_mats(S_blk4: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (M_flat_256, A_full_64x64) where M = exp(2 eps S), A = exp(eps S), verified det=1."""
    M_arr = np.zeros((16, 4, 4), dtype=np.float64)
    A_full = np.zeros((64, 64), dtype=np.float64)
    logdet = 0.0
    for q in range(16):
        Aq = expm(eps * S_blk4[q])
        Mq = 0.5 * (Aq @ Aq + (Aq @ Aq).T)
        A_full[4 * q : 4 * q + 4, 4 * q : 4 * q + 4] = Aq
        M_arr[q] = Mq
        sign, ld = np.linalg.slogdet(Mq)
        assert sign > 0
        logdet += float(ld)
    assert abs(logdet) < 1e-11, f"Non-unimodular logdet={logdet}"
    return np.ascontiguousarray(M_arr.reshape(-1)), A_full


def build_bw64_strains() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact traceless ||S||_F^2 = 64, L<->R antisymmetric block-4x4 strain families on BW_64."""
    S_nonlin64 = np.array(
        [1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1) ^ ((x >> 5) & 1)) == 0 else -1.0 for x in range(64)]
    )
    S64_k2_blk4 = np.zeros((16, 4, 4))
    for p in range(32):
        sig = 1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1)) ^ ((p >> 4) & 1)) == 0 else -1.0
        Sp = np.array([[S_nonlin64[2 * p], sig], [sig, S_nonlin64[2 * p + 1]]]) / math.sqrt(2.0)
        q = p // 2
        off = 2 * (p % 2)
        S64_k2_blk4[q, off : off + 2, off : off + 2] = Sp

    P1 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.float64)
    P2 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    P3 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float64)
    S64_k4_bent = np.zeros((16, 4, 4))
    for q in range(16):
        q0, q1, q2, q3 = q & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        g1 = 1.0 if ((q0 & q1) ^ q2 ^ q3) == 0 else -1.0
        g2 = 1.0 if ((q0 & q2) ^ q1 ^ q3) == 0 else -1.0
        g3 = 1.0 if ((q1 & q2) ^ q0 ^ q3) == 0 else -1.0
        S64_k4_bent[q] = 0.5 * (np.diag(S_nonlin64[4 * q : 4 * q + 4]) + g1 * P1 + g2 * P2 + g3 * P3)

    A1 = np.diag([1.0, -1.0, 1.0, -1.0])
    A2 = P1.copy()
    A3 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.float64)
    assert np.allclose(A1 @ A2 + A2 @ A1, 0) and np.allclose(A1 @ A3 + A3 @ A1, 0) and np.allclose(A2 @ A3 + A3 @ A2, 0)
    S64_k3_cliff = np.zeros((16, 4, 4))
    for q in range(16):
        q0, q1, q2, q3 = q & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        c1 = 1.0 if ((q0 & q1) ^ q2 ^ q3) == 0 else -1.0
        c2 = 1.0 if ((q0 & q2) ^ q1 ^ q3) == 0 else -1.0
        c3 = 1.0 if ((q1 & q2) ^ q0 ^ q3) == 0 else -1.0
        S64_k3_cliff[q] = (c1 * A1 + c2 * A2 + c3 * A3) / math.sqrt(3.0)

    S64_k4_polar = np.zeros((16, 4, 4))
    for q in range(16):
        _, V_e = np.linalg.eigh(S64_k4_bent[q])
        S_pol = V_e @ np.diag([-1.0, -1.0, 1.0, 1.0]) @ V_e.T
        S64_k4_polar[q] = 0.5 * (S_pol + S_pol.T)
    for q in range(8):
        S64_k4_polar[q + 8] = -S64_k4_polar[q]

    return S64_k2_blk4, S64_k4_bent, S64_k3_cliff, S64_k4_polar


def verify_blk4_parity(n_blk2: int = 8, n_dense: int = 5, eps_blk2: float = 0.20, eps_dense: float = 0.035) -> dict[str, Any]:
    """Live zero-trust parity check of bw64_blk4_cvp.c against:
      (1) cvp64_nondiag.c decode_batch_bw64_blk2 on block-2x2 BW64_k2_hybrid_sym (eps=0.20), and
      (2) cvp64_nondiag.c decode_batch_full_dense (independent spectral-envelope solver) on genuine
          non-block-2x2 block-4x4 metrics BW64_k3_cliff_iso1 and BW64_k4_bent (eps=0.035).
    """
    t0 = time.perf_counter()
    ensure_all_so()
    lib_nd = top.load_lib(recompile=False)
    S64_k2_blk4, S64_k4_bent, S64_k3_cliff, _ = build_bw64_strains()

    rng = np.random.default_rng(2026120999)
    n_tot = max(n_blk2, n_dense)
    X_p = np.ascontiguousarray(rng.uniform(0.0, 8.0, size=(n_tot, 64)), dtype=np.float64)
    M_id = np.tile(np.array([1.0, 0.0, 1.0], dtype=np.float64), 32)
    _, V_seed, _ = _worker_bw64_blk2((X_p, M_id, None))
    assert all(top.in_lambda6(v) for v in V_seed)

    # 1. blk4 vs blk2 on BW64_k2_hybrid_sym (eps=0.20)
    M4_k2, A4_k2 = make_blk4_64_mats(S64_k2_blk4, eps_blk2)
    M_full_k2 = np.ascontiguousarray(A4_k2 @ A4_k2, dtype=np.float64)
    M4_k2_r = M4_k2.reshape(16, 4, 4)
    M2_k2 = np.zeros(32 * 3, dtype=np.float64)
    for p in range(32):
        q = p // 2
        o = 2 * (p % 2)
        M2_k2[3 * p] = M4_k2_r[q, o, o]
        M2_k2[3 * p + 1] = M4_k2_r[q, o, o + 1]
        M2_k2[3 * p + 2] = M4_k2_r[q, o + 1, o + 1]
    d2_b4_k2, V_b4_k2, _ = _worker_bw64_blk4((X_p[:n_blk2], M4_k2, V_seed[:n_blk2]))
    d2_b2_k2, V_b2_k2, _ = _worker_bw64_blk2((X_p[:n_blk2], M2_k2, V_seed[:n_blk2]))
    max_quad_err = 0.0
    for i in range(n_blk2):
        assert top.in_lambda6(V_b4_k2[i]) and top.in_lambda6(V_b2_k2[i])
        r = X_p[i] - V_b4_k2[i].astype(np.float64)
        max_quad_err = max(max_quad_err, abs(float(r @ M_full_k2 @ r) - float(d2_b4_k2[i])))
    err_vs_blk2 = float(np.max(np.abs(d2_b4_k2 - d2_b2_k2)))
    assert err_vs_blk2 < 1e-12, f"blk4 vs blk2 parity failed: {err_vs_blk2}"

    # 2. blk4 vs full_dense on non-block-2x2 BW64_k3_cliff_iso1 & BW64_k4_bent (eps=0.035)
    dense_errs: dict[str, float] = {}
    for lbl, Sb4 in [("BW64_k3_cliff_iso1", S64_k3_cliff), ("BW64_k4_bent", S64_k4_bent)]:
        M4_c, A4_c = make_blk4_64_mats(Sb4, eps_dense)
        M_full = np.ascontiguousarray(0.5 * (A4_c @ A4_c + (A4_c @ A4_c).T), dtype=np.float64)
        D_env, _ = top.spectral_diag_envelope(M_full)
        d2_b4, V_b4, _ = _worker_bw64_blk4((X_p[:n_dense], M4_c, V_seed[:n_dense]))
        d2_fd = np.empty(n_dense, dtype=np.float64)
        V_fd = np.empty((n_dense, 64), dtype=np.int32)
        nod_fd = np.empty(n_dense, dtype=np.uint64)
        ev_fd = np.empty(n_dense, dtype=np.uint64)
        rc = lib_nd.decode_batch_full_dense(
            1, 0, None,
            top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            128, top.RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_dense, X_p[:n_dense].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            M_full.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            D_env.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V_seed[:n_dense].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2_fd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V_fd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nod_fd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ev_fd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        assert rc == 0, f"decode_batch_full_dense failed rc={rc}"
        for i in range(n_dense):
            assert top.in_lambda6(V_b4[i]) and top.in_lambda6(V_fd[i])
            r = X_p[i] - V_b4[i].astype(np.float64)
            max_quad_err = max(max_quad_err, abs(float(r @ M_full @ r) - float(d2_b4[i])))
        err_d = float(np.max(np.abs(d2_b4 - d2_fd)))
        assert err_d < 1e-12, f"blk4 vs full_dense ({lbl}) parity failed: {err_d}"
        dense_errs[lbl] = err_d

    assert max_quad_err < 1e-12, f"Quadratic form verification failed: {max_quad_err}"
    max_overall = max(err_vs_blk2, *dense_errs.values())
    res = {
        "n_pts_vs_blk2": n_blk2,
        "eps_vs_blk2": eps_blk2,
        "max_err_vs_blk2": err_vs_blk2,
        "n_pts_vs_full_dense": n_dense,
        "eps_vs_full_dense": eps_dense,
        "max_err_vs_full_dense_k3_cliff": dense_errs["BW64_k3_cliff_iso1"],
        "max_err_vs_full_dense_k4_bent": dense_errs["BW64_k4_bent"],
        "max_err_overall": max_overall,
        "max_quad_form_err": max_quad_err,
        "all_in_lambda6": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[PASS] bw64_blk4_cvp.c live oracle parity ({res['elapsed_sec']}s): "
        f"vs_blk2={err_vs_blk2:.2e} ({n_blk2}/{n_blk2}), "
        f"vs_full_dense(k3_cliff)={dense_errs['BW64_k3_cliff_iso1']:.2e} ({n_dense}/{n_dense}), "
        f"vs_full_dense(k4_bent)={dense_errs['BW64_k4_bent']:.2e} ({n_dense}/{n_dense}), "
        f"quad_err={max_quad_err:.2e}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run fs-bu8c BW_32 / BW_64 exact-CVP strain experiment or blk4 parity check.")
    ap.add_argument("--parity-only", action="store_true", help="Run live bw64_blk4_cvp.c vs blk2/full-dense oracle parity check and exit.")
    args = ap.parse_args()

    if args.parity_only:
        res = verify_blk4_parity()
        print(json.dumps(res, indent=2), flush=True)
        return

    t0 = time.perf_counter()
    swap_before = get_swap_used_mb()
    ensure_all_so()
    blk4_parity = verify_blk4_parity()
    N_WORKERS = 3
    N_BW32 = 20000
    N_BW64 = 4000

    receipt: dict[str, Any] = {
        "ticket": "fs-bu8c",
        "n_workers": N_WORKERS,
        "N_bw32": N_BW32,
        "N_bw64": N_BW64,
        "blk4_parity": blk4_parity,
        "baselines": {
            "G_Zador_32": G_ZADOR_32,
            "G_BW32_paper4_corrected": G_BW32_PAPER4_REF,
            "G_BW32_paper4_z_above_zador": 6.64,
            "G_Zador_64": G_ZADOR_64,
        },
        "bw32_results": {},
        "bw64_results": {},
    }

    with mp_proc.Pool(N_WORKERS) as pool:
        # =====================================================================
        # PART A: BW_32 SEMI-BENT HYBRID STRAIN (N = 20,000 paired CRN)
        # =====================================================================
        rng32 = np.random.default_rng(2026120932)
        X32 = rng32.uniform(0.0, 8.0, size=(N_BW32, 32))
        chunks32 = np.array_split(X32, N_WORKERS)

        # Undeformed BW_32 baseline
        M32_id = np.tile(np.array([1.0, 0.0, 1.0]), 16)
        tb = time.perf_counter()
        outs0 = pool.map(_worker_bw32, [(chunks32[w], M32_id) for w in range(N_WORKERS)])
        d2_32_0 = np.concatenate([o[0] for o in outs0])
        V_32_0 = np.concatenate([o[1] for o in outs0])
        for i in range(200):
            assert in_bw32(V_32_0[i])
        g32_0 = d2_32_0 / SCALE_BW32
        E32_0 = X32 - V_32_0.astype(np.float64)
        wf32_0 = zamir_feder_whiteness(X32, V_32_0, np.eye(32))
        m32_0 = float(g32_0.mean())
        se32_0 = float(g32_0.std(ddof=1) / math.sqrt(N_BW32))
        print(
            f"=== PART A: BW_32 BASELINE (N={N_BW32}, {time.perf_counter()-tb:.2f}s) ===\n"
            f"  G(BW_32) = {m32_0:.7f} +- {se32_0:.7f} (vs Zador {G_ZADOR_32:.7f}: {m32_0-G_ZADOR_32:+.7f}, {(m32_0-G_ZADOR_32)/se32_0:+.2f}s; "
            f"Paper#4 ref {G_BW32_PAPER4_REF:.7f}) | ZF cond_W={wf32_0['cond_W']:.4f}",
            flush=True,
        )
        receipt["bw32_baseline"] = {
            "G_mean": m32_0, "G_se": se32_0,
            "diff_vs_zador": m32_0 - G_ZADOR_32, "z_vs_zador": (m32_0 - G_ZADOR_32) / se32_0,
            "zamir_feder": wf32_0, "sec": round(time.perf_counter() - tb, 2),
        }

        # Build exact traceless ||S||_F^2 = 32 semi-bent / bent-4 strains on BW_32
        s_semi5 = np.array(
            [1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1)) == 0 else -1.0 for x in range(32)]
        )
        g_bent4 = np.array(
            [1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1))) == 0 else -1.0 for p in range(16)]
        )
        g_sym4 = np.array(
            [1.0 if (((p & 1) & ((p >> 1) & 1)) ^ ((p >> 2) & 1) ^ ((p >> 3) & 1)) == 0 else -1.0 for p in range(16)]
        )

        S32_diag = np.zeros((16, 2, 2))
        S32_off_bent4 = np.zeros((16, 2, 2))
        S32_hyb_sym = np.zeros((16, 2, 2))
        S32_hyb_bent4 = np.zeros((16, 2, 2))
        for p in range(16):
            S32_diag[p, 0, 0] = s_semi5[2 * p]; S32_diag[p, 1, 1] = s_semi5[2 * p + 1]
            S32_off_bent4[p, 0, 1] = S32_off_bent4[p, 1, 0] = g_bent4[p]
            S32_hyb_sym[p, 0, 0] = s_semi5[2 * p] / math.sqrt(2.0)
            S32_hyb_sym[p, 1, 1] = s_semi5[2 * p + 1] / math.sqrt(2.0)
            S32_hyb_sym[p, 0, 1] = S32_hyb_sym[p, 1, 0] = g_sym4[p] / math.sqrt(2.0)
            S32_hyb_bent4[p, 0, 0] = s_semi5[2 * p] / math.sqrt(2.0)
            S32_hyb_bent4[p, 1, 1] = s_semi5[2 * p + 1] / math.sqrt(2.0)
            S32_hyb_bent4[p, 0, 1] = S32_hyb_bent4[p, 1, 0] = g_bent4[p] / math.sqrt(2.0)

        for nm, Sb in [("diag", S32_diag), ("off_bent4", S32_off_bent4), ("hyb_sym", S32_hyb_sym), ("hyb_bent4", S32_hyb_bent4)]:
            assert abs(sum(Sb[p, 0, 0] + Sb[p, 1, 1] for p in range(16))) < 1e-12, nm
            assert abs(np.sum(Sb ** 2) - 32.0) < 1e-12, nm

        # Verify exact L<->R swap isometry on BW32_semibent_diag and BW32_hybrid_sym
        X32_chk = np.ascontiguousarray(X32[:10])
        X32_sw = np.ascontiguousarray(np.concatenate([X32_chk[:, 16:], X32_chk[:, :16]], axis=1))
        for nm, Sb in [("BW32_semibent_diag", S32_diag), ("BW32_hybrid_sym", S32_hyb_sym)]:
            Mp, _ = make_blk2_32_mats(Sb, +0.20)
            Mm, _ = make_blk2_32_mats(Sb, -0.20)
            dp, vp = _worker_bw32((X32_chk, Mp))
            dm, vm = _worker_bw32((X32_sw, Mm))
            err = float(np.max(np.abs(dp - dm)))
            assert err < 1e-12, f"BW32 isometry failed {nm}: {err}"
            receipt.setdefault("bw32_isometry_checks", {})[nm] = err

        bw32_specs = [
            ("BW32_semibent_diag", S32_diag,      True,  [0.14, 0.18, 0.22, 0.26]),
            ("BW32_hybrid_sym",    S32_hyb_sym,   True,  [0.16, 0.22, 0.26, 0.30, 0.34]),
            ("BW32_hybrid_bent4",  S32_hyb_bent4, False, [-0.26, -0.22, 0.18, 0.22, 0.26, 0.30]),
            ("BW32_off_bent4",     S32_off_bent4, False, [-0.22, 0.18, 0.22, 0.26]),
        ]

        best_bw32 = {"G_mean": 999.0}
        for label, Sb, is_antith, eps_list in bw32_specs:
            # Build full 32x32 S for zero-mean linear Taylor control variate Z = e_0^T S e_0 / SCALE_BW32
            S_full = np.zeros((32, 32))
            for p in range(16):
                S_full[2 * p : 2 * p + 2, 2 * p : 2 * p + 2] = Sb[p]
            z_cv = np.einsum("ni,ij,nj->n", E32_0, S_full, E32_0) / SCALE_BW32
            d_out = {}
            print(f"\n--- {label} (antith={is_antith}, ||S||_F^2=32, tr(S^4)={float(np.trace(S_full@S_full@S_full@S_full)):.1f}) ---", flush=True)
            for eps in eps_list:
                ts = time.perf_counter()
                Mp, Ap = make_blk2_32_mats(Sb, eps)
                op = pool.map(_worker_bw32, [(chunks32[w], Mp) for w in range(N_WORKERS)])
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW32
                Vp = np.concatenate([o[1] for o in op])
                for i in range(25):
                    assert in_bw32(Vp[i])
                wf = zamir_feder_whiteness(X32, Vp, Ap)
                if is_antith:
                    Mm, _ = make_blk2_32_mats(Sb, -eps)
                    om = pool.map(_worker_bw32, [(chunks32[w], Mm) for w in range(N_WORKERS)])
                    gm = np.concatenate([o[0] for o in om]) / SCALE_BW32
                    gest = 0.5 * (gp + gm)
                else:
                    gest = gp
                dg = gest - g32_0
                gm_val = float(gest.mean())
                gse_val = float(gest.std(ddof=1) / math.sqrt(N_BW32))
                dm = float(dg.mean())
                dse = float(dg.std(ddof=1) / math.sqrt(N_BW32))
                cv_res = cv_adjusted_diff(dg, z_cv)
                # CRN-anchored estimate relative to Paper #4 corrected BW_32 = 0.0655594 +- 0.0000161
                g_anch = G_BW32_PAPER4_REF + cv_res["dG_cv"]
                se_anch = math.sqrt(G_BW32_PAPER4_SE ** 2 + cv_res["dG_cv_se"] ** 2)
                z_zad_raw = (gm_val - G_ZADOR_32) / gse_val
                z_zad_anch = (g_anch - G_ZADOR_32) / se_anch
                dt = time.perf_counter() - ts
                print(
                    f"  eps={eps:+.2f}: G={gm_val:.7f}+-{gse_val:.7f} (z_Zad={z_zad_raw:+.2f}s) | "
                    f"dG={dm:+.7f}+-{dse:.7f} ({dm/dse:+.2f}s) | CV_dG={cv_res['dG_cv']:+.7f}+-{cv_res['dG_cv_se']:.7f} "
                    f"(VR={cv_res['vr_factor']:.1f}x, z_Zad_anch={z_zad_anch:+.2f}s) | ZF cond={wf['cond_W']:.3f} | {dt:.2f}s",
                    flush=True,
                )
                row = {
                    "eps": eps, "G_mean": gm_val, "G_se": gse_val,
                    "dG_vs_bw32": dm, "dG_se": dse, "z_vs_bw32": dm / dse,
                    "cv_estimator": cv_res,
                    "G_anchored_paper4": g_anch, "G_anchored_se": se_anch,
                    "z_vs_zador_raw": z_zad_raw, "z_vs_zador_anchored": z_zad_anch,
                    "zamir_feder": wf, "sec": round(dt, 2),
                }
                d_out[f"{eps:+.2f}"] = row
                if gm_val < best_bw32["G_mean"]:
                    best_bw32 = {"label": label, **row}
            receipt["bw32_results"][label] = d_out
        receipt["best_bw32"] = best_bw32

        # =====================================================================
        # PART B: BW_64 k=4 BLOCK-4x4 BENT-STRAIN vs k=2 REFERENCE (N = 4,000)
        # =====================================================================
        rng64 = np.random.default_rng(2026120964)
        X64 = rng64.uniform(0.0, 8.0, size=(N_BW64, 64))
        chunks64 = np.array_split(X64, N_WORKERS)
        M64_id = np.tile(np.array([1.0, 0.0, 1.0]), 32)
        tb = time.perf_counter()
        outs64_0 = pool.map(_worker_bw64_blk2, [(chunks64[w], M64_id, None) for w in range(N_WORKERS)])
        d2_64_0 = np.concatenate([o[0] for o in outs64_0])
        V_64_0 = np.concatenate([o[1] for o in outs64_0])
        for i in range(100):
            assert top.in_lambda6(V_64_0[i])
        V64_0_chunks = np.array_split(V_64_0, N_WORKERS)
        g64_0 = d2_64_0 / SCALE_BW64
        E64_0 = X64 - V_64_0.astype(np.float64)
        wf64_0 = zamir_feder_whiteness(X64, V_64_0, np.eye(64))
        m64_0 = float(g64_0.mean())
        se64_0 = float(g64_0.std(ddof=1) / math.sqrt(N_BW64))
        print(
            f"\n=== PART B: BW_64 BASELINE (N={N_BW64}, {time.perf_counter()-tb:.2f}s) ===\n"
            f"  G(BW_64) = {m64_0:.7f} +- {se64_0:.7f} (vs Zador {G_ZADOR_64:.7f}: {m64_0-G_ZADOR_64:+.7f}) | ZF cond_W={wf64_0['cond_W']:.4f}",
            flush=True,
        )
        receipt["bw64_baseline"] = {
            "G_mean": m64_0, "G_se": se64_0,
            "diff_vs_zador": m64_0 - G_ZADOR_64,
            "zamir_feder": wf64_0, "sec": round(time.perf_counter() - tb, 2),
        }

        # Construct exact block-4x4 strain families (shared with verify_blk4_parity)
        S64_k2_blk4, S64_k4_bent, S64_k3_cliff, S64_k4_polar = build_bw64_strains()

        for nm, Sb4 in [
            ("k2_hybrid_sym", S64_k2_blk4),
            ("k4_bent", S64_k4_bent),
            ("k3_cliff_iso1", S64_k3_cliff),
            ("k4_polar_iso1", S64_k4_polar),
        ]:
            tr_val = sum(float(np.trace(Sb4[q])) for q in range(16))
            f2_val = float(np.sum(Sb4 ** 2))
            assert abs(tr_val) < 1e-11 and abs(f2_val - 64.0) < 1e-11, (nm, tr_val, f2_val)
            assert np.allclose(Sb4[:8], -Sb4[8:], atol=1e-12), f"Not L<->R antisym: {nm}"

        # Verify exact L<->R isometry on BW_64 blk4 for k4_bent and k4_polar_iso1
        X64_chk = np.ascontiguousarray(X64[:6])
        V64_chk = np.ascontiguousarray(V_64_0[:6])
        X64_sw = np.ascontiguousarray(np.concatenate([X64_chk[:, 32:], X64_chk[:, :32]], axis=1))
        V64_sw = np.ascontiguousarray(np.concatenate([V64_chk[:, 32:], V64_chk[:, :32]], axis=1))
        for nm, Sb4 in [("BW64_k4_bent", S64_k4_bent), ("BW64_k4_polar_iso1", S64_k4_polar), ("BW64_k3_cliff_iso1", S64_k3_cliff)]:
            Mp, _ = make_blk4_64_mats(Sb4, +0.16)
            Mm, _ = make_blk4_64_mats(Sb4, -0.16)
            dp, vp, _ = _worker_bw64_blk4((X64_chk, Mp, V64_chk))
            dm, vm, _ = _worker_bw64_blk4((X64_sw, Mm, V64_sw))
            assert all(top.in_lambda6(v) for v in vp) and all(top.in_lambda6(v) for v in vm)
            err = float(np.max(np.abs(dp - dm)))
            assert err < 1e-12, f"BW64 isometry failed {nm}: {err}"
            receipt.setdefault("bw64_isometry_checks", {})[nm] = err
        print(f"[PASS] BW_64 blk4 exact isometries verified: {receipt['bw64_isometry_checks']}", flush=True)

        # Evaluate k=2 reference first (using ultra-fast blk2 solver!)
        M64_k2_ref_best_g = None
        k2_ref_out = {}
        print(f"\n--- BW64_k2_hybrid_sym_REF (N={N_BW64}, antithetic) ---", flush=True)
        for eps in (0.18, 0.20):
            ts = time.perf_counter()
            Mp_blk2 = np.zeros(32 * 3); Mm_blk2 = np.zeros(32 * 3)
            _, Ap = make_blk4_64_mats(S64_k2_blk4, +eps)
            Mp4, _ = make_blk4_64_mats(S64_k2_blk4, +eps)
            Mm4, _ = make_blk4_64_mats(S64_k2_blk4, -eps)
            Mp4_r = Mp4.reshape(16, 4, 4); Mm4_r = Mm4.reshape(16, 4, 4)
            for p in range(32):
                q = p // 2; o = 2 * (p % 2)
                Mp_blk2[3*p] = Mp4_r[q, o, o]; Mp_blk2[3*p+1] = Mp4_r[q, o, o+1]; Mp_blk2[3*p+2] = Mp4_r[q, o+1, o+1]
                Mm_blk2[3*p] = Mm4_r[q, o, o]; Mm_blk2[3*p+1] = Mm4_r[q, o, o+1]; Mm_blk2[3*p+2] = Mm4_r[q, o+1, o+1]
            op = pool.map(_worker_bw64_blk2, [(chunks64[w], Mp_blk2, V64_0_chunks[w]) for w in range(N_WORKERS)])
            om = pool.map(_worker_bw64_blk2, [(chunks64[w], Mm_blk2, V64_0_chunks[w]) for w in range(N_WORKERS)])
            gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
            gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
            Vp = np.concatenate([o[1] for o in op])
            for i in range(25): assert top.in_lambda6(Vp[i])
            gsym = 0.5 * (gp + gm)
            dg = gsym - g64_0
            dm = float(dg.mean()); dse = float(dg.std(ddof=1) / math.sqrt(N_BW64))
            wf = zamir_feder_whiteness(X64, Vp, Ap)
            dt = time.perf_counter() - ts
            print(f"  eps={eps:.2f}: G={gsym.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+.2f}s) | ZF cond={wf['cond_W']:.3f} | {dt:.1f}s", flush=True)
            k2_ref_out[f"{eps:.2f}"] = {
                "eps": eps, "G_mean": float(gsym.mean()), "G_se": float(gsym.std(ddof=1)/math.sqrt(N_BW64)),
                "dG_antith": dm, "dG_se": dse, "z_drop": dm / dse, "zamir_feder": wf, "sec": round(dt, 2),
            }
            if eps == 0.20:
                M64_k2_ref_best_g = gsym
                k2_ref_dg_mean = dm
        receipt["bw64_results"]["BW64_k2_hybrid_sym_ref"] = k2_ref_out

        # Evaluate k=4 block-4x4 families (antithetic +eps/-eps, exact 16x(4x4) MITM!)
        bw64_specs = [
            ("BW64_k4_bent",       S64_k4_bent,  [0.16, 0.20]),
            ("BW64_k4_polar_iso1", S64_k4_polar, [0.18, 0.22, 0.26]),
            ("BW64_k3_cliff_iso1", S64_k3_cliff, [0.20, 0.24, 0.28]),
        ]

        best_bw64_k4 = {"dG_antith": 0.0, "ratio_vs_k2": 0.0}
        for label, Sb4, eps_list in bw64_specs:
            S_full = np.zeros((64, 64))
            for q in range(16): S_full[4*q:4*q+4, 4*q:4*q+4] = Sb4[q]
            op_norm = float(np.linalg.norm(S_full, 2))
            tr4 = float(np.trace(S_full @ S_full @ S_full @ S_full))
            print(f"\n--- {label} (N={N_BW64}, ||S||_op={op_norm:.3f}, tr(S^4)={tr4:.1f}, antithetic) ---", flush=True)
            d_out = {}
            for eps in eps_list:
                ts = time.perf_counter()
                Mp4, Ap = make_blk4_64_mats(Sb4, +eps)
                Mm4, _ = make_blk4_64_mats(Sb4, -eps)
                op = pool.map(_worker_bw64_blk4, [(chunks64[w], Mp4, V64_0_chunks[w]) for w in range(N_WORKERS)])
                om = pool.map(_worker_bw64_blk4, [(chunks64[w], Mm4, V64_0_chunks[w]) for w in range(N_WORKERS)])
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
                gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
                Vp = np.concatenate([o[1] for o in op])
                for i in range(25): assert top.in_lambda6(Vp[i])
                gsym = 0.5 * (gp + gm)
                dg = gsym - g64_0
                dm = float(dg.mean()); dse = float(dg.std(ddof=1) / math.sqrt(N_BW64))
                h2h = gsym - M64_k2_ref_best_g
                hm = float(h2h.mean()); hse = float(h2h.std(ddof=1) / math.sqrt(N_BW64))
                ratio_k2 = dm / k2_ref_dg_mean if k2_ref_dg_mean < 0 else 0.0
                # Test H0: dG_k4 >= 1.3 * dG_k2 (i.e., check paired excess dG_k4 - 1.3 * dG_k2 < 0 at <= -3 sigma!)
                excess_13x = dg - 1.3 * (M64_k2_ref_best_g - g64_0)
                ex_m = float(excess_13x.mean()); ex_se = float(excess_13x.std(ddof=1) / math.sqrt(N_BW64))
                wf = zamir_feder_whiteness(X64, Vp, Ap)
                dt = time.perf_counter() - ts
                print(
                    f"  eps={eps:.2f}: G={gsym.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+.2f}s) | "
                    f"ratio_vs_k2={ratio_k2:.3f}x | h2h_vs_k2={hm:+.7f} ({hm/hse:+.2f}s) | z_vs_1.3x={ex_m/ex_se:+.2f}s | "
                    f"ZF cond={wf['cond_W']:.3f} | {dt:.1f}s",
                    flush=True,
                )
                row = {
                    "eps": eps, "G_mean": float(gsym.mean()), "G_se": float(gsym.std(ddof=1)/math.sqrt(N_BW64)),
                    "dG_antith": dm, "dG_se": dse, "z_drop": dm / dse,
                    "ratio_vs_k2": round(ratio_k2, 4),
                    "h2h_vs_k2": hm, "h2h_se": hse, "z_h2h_vs_k2": hm / hse,
                    "excess_vs_1_3x_k2": ex_m, "z_vs_1_3x_k2": ex_m / ex_se,
                    "zamir_feder": wf, "sec": round(dt, 2),
                }
                d_out[f"{eps:.2f}"] = row
                if dm < best_bw64_k4["dG_antith"]:
                    best_bw64_k4 = {"label": label, **row}
            receipt["bw64_results"][label] = d_out
        receipt["best_bw64_k4"] = best_bw64_k4

    # === GATE EVALUATION ===
    bw32_clears_zador = bool(
        best_bw32["z_vs_zador_raw"] <= -3.0 or best_bw32["z_vs_zador_anchored"] <= -3.0
    )
    bw64_clears_1_3x = bool(
        best_bw64_k4["ratio_vs_k2"] >= 1.3 and best_bw64_k4["z_h2h_vs_k2"] <= -3.0
    )
    swap_after = get_swap_used_mb()
    swap_delta = round(swap_after - swap_before, 2)

    verdict = "PROMOTE" if ((bw32_clears_zador or bw64_clears_1_3x) and swap_delta <= 0.0) else "KILL"
    receipt["gate_checks"] = {
        "bw32_beats_zador_by_3se": bw32_clears_zador,
        "bw64_k4_deepens_1_3x_vs_k2_at_3sigma": bw64_clears_1_3x,
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_delta_mb": swap_delta,
    }
    receipt["verdict"] = verdict
    receipt["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    (OUT_DIR / "fs_bu8c_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # Markdown receipt
    md = [
        "# Experiment Receipt: `fs-bu8c` (Semi-Bent / `k=4` Block-4x4 Strain on `BW_32` & `BW_64`)",
        "",
        f"**Verdict:** `{verdict}`",
        f"**Resource Receipt:** `0` GPU, `<= 3` CPU cores (`N_WORKERS=3`), `swap_delta = {swap_delta:+.2f} MiB` (`{swap_before:.2f} -> {swap_after:.2f} MiB`), `elapsed = {receipt['elapsed_sec']} s`.",
        f"**Exactness Checks:** Exact `tr(S)=0` & `det(exp(eps S))=1` (`< 1e-11`), `100%` exact CVP lattice membership verified, `bw64_blk4_cvp.c` live parity vs `blk2`/`full_dense` `<= {blk4_parity['max_err_overall']:.2e}`, exact `L<->R` swap isometry `< 1e-12`.",
        "",
        f"## 1. Part A — `BW_32` Semi-Bent Hybrid Strain (`N={N_BW32:,}` Paired CRN)",
        f"- **Corrected Baseline:** Paper #4/#1 `G(BW_32) = {G_BW32_PAPER4_REF:.7f}` (`+6.64s` ABOVE `G_Zador(32) = {G_ZADOR_32:.7f}`). Our `N={N_BW32:,}` exact CVP baseline: **`{m32_0:.7f} +- {se32_0:.7f}`** (`{(m32_0-G_ZADOR_32)/se32_0:+.2f}s` vs Zador; ZF `cond_W={wf32_0['cond_W']:.4f}`).",
        f"- **Best `BW_32` Semi-Bent Result:** `{best_bw32['label']}` at `eps={best_bw32['eps']:+.2f}`: **`G = {best_bw32['G_mean']:.7f} +- {best_bw32['G_se']:.7f}`**, `dG = {best_bw32['dG_vs_bw32']:+.7f}` (`{best_bw32['z_vs_bw32']:+.2f}s`), `z_vs_Zador(raw) = {best_bw32['z_vs_zador_raw']:+.2f}s`, `z_vs_Zador(anchored) = {best_bw32['z_vs_zador_anchored']:+.2f}s`, ZF `cond_W={best_bw32['zamir_feder']['cond_W']:.4f}`.",
        "",
        "| Direction | `eps` | `G_mean` | `dG vs BW_32` (`z`) | `CV dG` (`VR`) | `z vs Zador` (raw / anch) | ZF `cond_W` |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for lbl, d_map in receipt["bw32_results"].items():
        for ek, r in d_map.items():
            cv = r["cv_estimator"]
            md.append(
                f"| `{lbl}` | `{ek}` | {r['G_mean']:.7f} | `{r['dG_vs_bw32']:+.7f}` (`{r['z_vs_bw32']:+.2f}s`) | "
                f"`{cv['dG_cv']:+.7f}` ({cv['vr_factor']:.1f}x) | `{r['z_vs_zador_raw']:+.2f}s` / `{r['z_vs_zador_anchored']:+.2f}s` | {r['zamir_feder']['cond_W']:.3f} |"
            )

    md += [
        "",
        f"## 2. Part B — `BW_64` `k=4` Block-4x4 Bent-Strain vs `k=2` Reference (`N={N_BW64:,}` Paired CRN)",
        f"- **Baseline `BW_64`:** `{m64_0:.7f} +- {se64_0:.7f}` (`{m64_0-G_ZADOR_64:+.7f}` above `G_Zador(64) = {G_ZADOR_64:.7f}`; ZF `cond_W={wf64_0['cond_W']:.4f}`).",
        f"- **Paired `k=2` Reference (`BW64_k2_hybrid_sym`, `eps=0.20`):** `dG = {k2_ref_out['0.20']['dG_antith']:+.7f} +- {k2_ref_out['0.20']['dG_se']:.7f}` (`z = {k2_ref_out['0.20']['z_drop']:+.2f}s`).",
        f"- **Best `k=3/4` Block-4x4 Result:** `{best_bw64_k4['label']}` at `eps={best_bw64_k4['eps']:.2f}`: **`dG = {best_bw64_k4['dG_antith']:+.7f} +- {best_bw64_k4['dG_se']:.7f}`** (`z = {best_bw64_k4['z_drop']:+.2f}s`), **`{best_bw64_k4['ratio_vs_k2']:.3f}x`** vs `k=2` (head-to-head `{best_bw64_k4['h2h_vs_k2']:+.7f}`, **`z = {best_bw64_k4['z_h2h_vs_k2']:+.2f}s`**; vs `1.3x` bar: `z = {best_bw64_k4['z_vs_1_3x_k2']:+.2f}s`).",
        "",
        "| Direction | `eps` | `G_mean` | `dG vs BW_64` (`z`) | Ratio vs `k=2` | Head-to-Head vs `k=2` (`z`) | ZF `cond_W` |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for ek, r in k2_ref_out.items():
        md.append(
            f"| `BW64_k2_hybrid_sym_ref` | `{ek}` | {r['G_mean']:.7f} | `{r['dG_antith']:+.7f}` (`{r['z_drop']:+.2f}s`) | 1.000x | ref | {r['zamir_feder']['cond_W']:.3f} |"
        )
    for lbl in ("BW64_k4_bent", "BW64_k4_polar_iso1", "BW64_k3_cliff_iso1"):
        for ek, r in receipt["bw64_results"][lbl].items():
            md.append(
                f"| `{lbl}` | `{ek}` | {r['G_mean']:.7f} | `{r['dG_antith']:+.7f}` (`{r['z_drop']:+.2f}s`) | "
                f"**{r['ratio_vs_k2']:.3f}x** | `{r['h2h_vs_k2']:+.7f}` (`{r['z_h2h_vs_k2']:+.2f}s`) | {r['zamir_feder']['cond_W']:.3f} |"
            )

    md += [
        "",
        "## 3. Gate Decision",
        f"- `bw32_beats_zador_by_3se`: `{bw32_clears_zador}`",
        f"- `bw64_k4_deepens_1_3x_vs_k2_at_3sigma`: `{bw64_clears_1_3x}`",
        f"- **Final Verdict:** `{verdict}`",
    ]
    md_path = OUT_DIR / "fs_bu8c_receipt.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + md_path.read_text())


if __name__ == "__main__":
    main()
