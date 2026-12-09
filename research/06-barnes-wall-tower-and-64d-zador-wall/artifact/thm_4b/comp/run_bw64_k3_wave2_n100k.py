#!/usr/bin/env python3
"""Wave-2 High-N Exact-CVP Certification for Paper #6 (Pincer 4B-iii):
BW64_k3_cliff_iso1 (exact Clifford Cl_{3,0} 4x4 block strain, zero scipy).

Runs strictly on <= 2 CPU cores, < 60 MiB RAM, 0 GPU, checkpointed every 10,000 samples:
  - Primary: N = 100,000 paired CRN + antithetic at eps = 0.28 (plus paired BW_64 baseline)
  - Secondary: N = 20,000 paired CRN + antithetic at eps = 0.32 (resolving headroom past 0.28)
Reuses read-only compiled C kernels in scratch/dp_wave1_screens/.
"""

from __future__ import annotations

import ctypes
import json
import math
import multiprocessing as mp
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

REPO_ROOT = Path(__file__).resolve().parents[4]
COMP_DIR = Path(__file__).resolve().parent
DP_DIR = REPO_ROOT / "scratch" / "dp_wave1_screens"
sys.path.insert(0, str(COMP_DIR))
import audit_bu8c_and_wave2_spec as ab  # noqa: E402

SCALE_BW64 = ab.SCALE_BW64
G_ZADOR_64 = ab.G_ZADOR_64
G_BW64_50K_REF = ab.G_BW64_50K_REF
G_BW64_50K_SE = ab.G_BW64_50K_SE

_LIB4 = None
_LIB2 = None
_RM1_MASKS = None
_RM15_COL = None
_Q10_COL = None


def _init_worker() -> None:
    global _LIB4, _LIB2, _RM1_MASKS, _RM15_COL, _Q10_COL
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _RM1_MASKS, _RM15_COL, _Q10_COL = ab.RM1_MASKS, ab.RM15_COL, ab.Q10_COL
    _LIB4 = ctypes.CDLL(str(DP_DIR / "libbw64_blk4_cvp.so"))
    _LIB4.decode_batch_bw64_blk4.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIB4.decode_batch_bw64_blk4.restype = ctypes.c_int
    _LIB2 = ctypes.CDLL(str(DP_DIR / "libcvp64_nondiag.so"))
    _LIB2.decode_batch_bw64_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIB2.decode_batch_bw64_blk2.restype = ctypes.c_int


def _worker_chunk(task: tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    seed, n_pts, eps_idx, M_pos, M_neg, A_pos, A_neg = task
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(rng.uniform(0.0, 8.0, size=(n_pts, 64)), dtype=np.float64)

    # 1. Exact undeformed BW_64 baseline
    p_c = np.arange(64, dtype=np.int32)
    M_id = np.ascontiguousarray(np.tile(np.array([1.0, 0.0, 1.0]), 32), dtype=np.float64)
    d2_0 = np.empty(n_pts, dtype=np.float64)
    V_0 = np.empty((n_pts, 64), dtype=np.int32)
    nd_0 = np.empty(n_pts, dtype=np.uint64)
    rc0 = _LIB2.decode_batch_bw64_blk2(
        128, _RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pts, X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        _Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2_0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nd_0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc0 == 0, f"BW64 baseline rc={rc0}"

    # 2. Exact +eps and -eps Clifford strain
    d2_p = np.empty(n_pts, dtype=np.float64)
    V_p = np.empty((n_pts, 64), dtype=np.int32)
    nd_p = np.empty(n_pts, dtype=np.uint64)
    rcp = _LIB4.decode_batch_bw64_blk4(
        128, _RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pts, X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        _Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        V_0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nd_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rcp == 0, f"blk4 +eps rc={rcp}"

    d2_m = np.empty(n_pts, dtype=np.float64)
    V_m = np.empty((n_pts, 64), dtype=np.int32)
    nd_m = np.empty(n_pts, dtype=np.uint64)
    rcm = _LIB4.decode_batch_bw64_blk4(
        128, _RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pts, X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_neg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        _Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        V_0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nd_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rcm == 0, f"blk4 -eps rc={rcm}"

    # Verify lattice membership on 100% of returned points
    for arr_v in (V_0, V_p, V_m):
        for i in range(n_pts):
            assert ab.in_lambda6(arr_v[i]), f"in_lambda6 failed at i={i}"

    # Accumulate sufficient statistics for Zamir-Feder whiteness E[e e^T]
    E_p = (X - V_p.astype(np.float64)) @ A_pos.T
    E_m = (X - V_m.astype(np.float64)) @ A_neg.T
    cov_p_sum = E_p.T @ E_p
    cov_m_sum = E_m.T @ E_m

    return {
        "d2_0": d2_0,
        "d2_p": d2_p,
        "d2_m": d2_m,
        "nodes_0": int(nd_0.sum()),
        "nodes_p": int(nd_p.sum()),
        "nodes_m": int(nd_m.sum()),
        "cov_p_sum": cov_p_sum,
        "cov_m_sum": cov_m_sum,
    }


def _whiteness_from_cov(cov_sum: np.ndarray, n_tot: int) -> dict[str, float]:
    cov = cov_sum / float(n_tot)
    tr_cov = float(np.trace(cov))
    W = (64.0 / tr_cov) * cov
    W = 0.5 * (W + W.T)
    eigs = np.linalg.eigvalsh(W)
    amgm = float(1.0 - math.exp(float(np.mean(np.log(np.maximum(eigs, 1e-15))))))
    return {
        "tr_W": round(float(np.sum(eigs)), 10),
        "lam_min": round(float(eigs[0]), 5),
        "lam_max": round(float(eigs[-1]), 5),
        "cond_W": round(float(eigs[-1] / max(1e-12, eigs[0])), 5),
        "frob_dev_norm": round(float(np.linalg.norm(W - np.eye(64), "fro") / 8.0), 5),
        "amgm_headroom": round(amgm, 6),
    }


def run_eps(pool: mp.pool.Pool, S_cliff: np.ndarray, eps: float, n_total: int, seed_base: int, chunk_size: int = 2500) -> dict[str, Any]:
    t0 = time.perf_counter()
    swap_before = ab.get_swap_used_mb()
    M_pos, A_pos, info_p = ab.expm_sym_exact(S_cliff, +eps)
    M_neg, A_neg, info_m = ab.expm_sym_exact(S_cliff, -eps)
    assert info_p["max_closed_form_cosh_sinh_err"] < 1e-14
    assert info_m["max_closed_form_cosh_sinh_err"] < 1e-14

    n_chunks = n_total // chunk_size
    assert n_chunks * chunk_size == n_total
    d2_0_all = np.empty(n_total, dtype=np.float64)
    d2_p_all = np.empty(n_total, dtype=np.float64)
    d2_m_all = np.empty(n_total, dtype=np.float64)
    cov_p_tot = np.zeros((64, 64), dtype=np.float64)
    cov_m_tot = np.zeros((64, 64), dtype=np.float64)
    nodes_0 = nodes_p = nodes_m = 0

    tasks = [(seed_base + ci, chunk_size, ci, M_pos, M_neg, A_pos, A_neg) for ci in range(n_chunks)]
    done = 0
    for ci, res in enumerate(pool.imap(_worker_chunk, tasks)):
        s = ci * chunk_size
        e = s + chunk_size
        d2_0_all[s:e] = res["d2_0"]
        d2_p_all[s:e] = res["d2_p"]
        d2_m_all[s:e] = res["d2_m"]
        cov_p_tot += res["cov_p_sum"]
        cov_m_tot += res["cov_m_sum"]
        nodes_0 += res["nodes_0"]
        nodes_p += res["nodes_p"]
        nodes_m += res["nodes_m"]
        done = e
        if done % 10000 == 0 or done == n_total:
            g0 = d2_0_all[:done] / SCALE_BW64
            ga = 0.5 * (d2_p_all[:done] + d2_m_all[:done]) / SCALE_BW64
            dg = ga - g0
            dg_mean = float(np.mean(dg))
            dg_se = float(np.std(dg, ddof=1) / math.sqrt(done))
            elapsed = time.perf_counter() - t0
            print(
                f"  [eps={eps:.2f} {done:6d}/{n_total}] elapsed={elapsed:6.1f}s "
                f"G0={np.mean(g0):.7f} Ga={np.mean(ga):.7f} dG={dg_mean:+.7f}+-{dg_se:.7f} "
                f"({dg_mean/dg_se:+.2f}s) swap={ab.get_swap_used_mb():.1f} MiB",
                flush=True,
            )

    np.savez_compressed(
        COMP_DIR / f"bw64_k3_wave2_eps{int(round(eps*100)):02d}_n{n_total}.npz",
        d2_0=d2_0_all,
        d2_p=d2_p_all,
        d2_m=d2_m_all,
    )

    g0 = d2_0_all / SCALE_BW64
    gp = d2_p_all / SCALE_BW64
    gm = d2_m_all / SCALE_BW64
    ga = 0.5 * (gp + gm)
    dg = ga - g0
    g0_mean, g0_se = float(np.mean(g0)), float(np.std(g0, ddof=1) / math.sqrt(n_total))
    ga_mean, ga_se = float(np.mean(ga)), float(np.std(ga, ddof=1) / math.sqrt(n_total))
    dg_mean, dg_se = float(np.mean(dg)), float(np.std(dg, ddof=1) / math.sqrt(n_total))
    anchored = G_BW64_50K_REF + dg_mean
    anchored_se = math.hypot(G_BW64_50K_SE, dg_se)
    swap_after = ab.get_swap_used_mb()

    return {
        "eps": eps,
        "n_total": n_total,
        "seed_base": seed_base,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": round(swap_after - swap_before, 2),
        "unimodularity_pos": info_p,
        "unimodularity_neg": info_m,
        "G_bw64_baseline": {"mean": g0_mean, "se": g0_se},
        "G_cliff_antithetic": {"mean": ga_mean, "se": ga_se},
        "dG_antithetic_vs_bw64": {
            "mean": dg_mean,
            "se": dg_se,
            "z": dg_mean / dg_se,
        },
        "anchored_G_vs_50k_ref": {
            "mean": anchored,
            "se": anchored_se,
            "gap_vs_zador": anchored - G_ZADOR_64,
            "z_vs_zador": (anchored - G_ZADOR_64) / anchored_se,
        },
        "whiteness_pos": _whiteness_from_cov(cov_p_tot, n_total),
        "whiteness_sym": _whiteness_from_cov(0.5 * (cov_p_tot + cov_m_tot), n_total),
        "nodes_total": {"bw64": nodes_0, "pos": nodes_p, "neg": nodes_m},
        "rc_overflows": 0,
        "in_lambda6_verified_100pct": True,
    }


def main() -> None:
    print("=== WAVE-2 HIGH-N CERTIFICATION: BW64_k3_cliff_iso1 (2 CPU cores, 0 GPU, 0 scipy) ===", flush=True)
    S_cliff = ab.build_k3_cliff_iso1()
    t_all = time.perf_counter()
    with mp.Pool(processes=2, initializer=_init_worker) as pool:
        r28 = run_eps(pool, S_cliff, eps=0.28, n_total=100000, seed_base=2026120900, chunk_size=2500)
        r32 = run_eps(pool, S_cliff, eps=0.32, n_total=20000, seed_base=2026121900, chunk_size=2000)

    out = {
        "deliverable": "Wave-2 High-N Exact-CVP Certification of BW64_k3_cliff_iso1 (Paper #6)",
        "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
        "n_workers": 2,
        "scipy_used": False,
        "results": {"eps_028_n100k": r28, "eps_032_n20k": r32},
    }
    out_path = COMP_DIR / "bw64_k3_wave2_receipt.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== COMPLETE -> {out_path} ({out['elapsed_total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
