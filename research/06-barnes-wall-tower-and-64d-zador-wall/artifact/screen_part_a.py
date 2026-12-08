#!/usr/bin/env python3
"""
Part A Phase 2 Warm-Started Paired Odd/Even Non-Diagonal SL_64(R) Screen (N = 2,000, 6 cores, 100%-exact C CVP).
Uses V_seed warm-start (exact undeformed CVP vector) on EVERY solver for 5x-15x faster exact CVP!
"""
import ctypes
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy.linalg import expm

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import test_oracle_parity as top

SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)
SCALE_LD = 64.0 * (2.0 ** (62.0 / 32.0))
G_ZADOR_64 = 0.06252595607778553
C_THEORY_BW64 = -0.00017713801740052237

_WLIB = None
_REFLIB = None

def _get_wlib():
    global _WLIB
    if _WLIB is None:
        _WLIB = top.load_lib(recompile=False)
    return _WLIB

def _get_reflib():
    global _REFLIB
    if _REFLIB is None:
        ref_so = SCRATCH / "libcvp64_ref.so"
        if not ref_so.exists():
            ref_c = SCRATCH / "cvp64_zador_escape2.c"
            assert ref_c.exists(), f"Missing {ref_c}"
            subprocess.run(
                ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(ref_c), "-o", str(ref_so), "-lm"],
                check=True,
            )
        _REFLIB = ctypes.CDLL(str(ref_so))
        _REFLIB.decode_batch_linear_constd.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint64),
        ]
    return _REFLIB

def _worker_ld_ref(X_chunk):
    lib = _get_reflib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32)
    nodes = np.empty(N, dtype=np.uint64)
    lib.decode_batch_linear_constd(
        13, top.H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, top.LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return d2, V

def _worker_ld_diag(args):
    X_chunk, wt, V_seed, check_n = args
    lib = _get_wlib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    wt_c = np.ascontiguousarray(wt, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32) if check_n > 0 else None
    nodes = np.empty(N, dtype=np.uint64)
    rc = lib.decode_batch_ld_diag(
        13, top.H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, top.LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        wt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if check_n > 0 else None,
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0
    return d2, (V[:check_n] if check_n > 0 else None), int(nodes.sum())

def _worker_bw64_blk2(args):
    X_chunk, pair_idx, M_blk, V_seed, check_n = args
    lib = _get_wlib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    p_c = np.ascontiguousarray(pair_idx, dtype=np.int32)
    M_c = np.ascontiguousarray(M_blk, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32) if V_seed is not None else None
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32) if check_n > 0 else None
    nodes = np.empty(N, dtype=np.uint64)
    rc = lib.decode_batch_bw64_blk2(
        128, top.RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if Vs_c is not None else None,
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if check_n > 0 else None,
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0
    return d2, (V[:check_n] if check_n > 0 else None), int(nodes.sum())

def _worker_ld_blk2(args):
    X_chunk, pair_idx, M_blk, V_seed, check_n = args
    lib = _get_wlib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    p_c = np.ascontiguousarray(pair_idx, dtype=np.int32)
    M_c = np.ascontiguousarray(M_blk, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32) if check_n > 0 else None
    nodes = np.empty(N, dtype=np.uint64)
    rc = lib.decode_batch_ld_blk2(
        13, top.H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, top.LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if check_n > 0 else None,
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0
    return d2, (V[:check_n] if check_n > 0 else None), int(nodes.sum())

def _worker_full_dense(args):
    mode_bw64, X_chunk, M_full, D_diag, V_seed_chunk, check_n = args
    lib = _get_wlib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    M_c = np.ascontiguousarray(M_full, dtype=np.float64)
    D_c = np.ascontiguousarray(D_diag, dtype=np.float64)
    Vs_c = np.ascontiguousarray(V_seed_chunk, dtype=np.int32)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32) if check_n > 0 else None
    nodes = np.empty(N, dtype=np.uint64)
    evals = np.empty(N, dtype=np.uint64)
    if mode_bw64:
        rc = lib.decode_batch_full_dense(
            1, 0, None,
            top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            128, top.RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            D_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if check_n > 0 else None,
            nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            evals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
    else:
        rc = lib.decode_batch_full_dense(
            0, 13, top.H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            None, None,
            65536, top.LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            D_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if check_n > 0 else None,
            nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            evals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
    assert rc == 0
    return d2, (V[:check_n] if check_n > 0 else None), int(nodes.sum()), int(evals.sum())


def make_blk2_M(S_blocks, eps):
    M_blk = np.zeros(32 * 3, dtype=np.float64)
    logdet = 0.0
    for p in range(32):
        Mp = expm(2.0 * eps * S_blocks[p])
        M_blk[3 * p] = Mp[0, 0]; M_blk[3 * p + 1] = Mp[0, 1]; M_blk[3 * p + 2] = Mp[1, 1]
        logdet += math.log(Mp[0, 0] * Mp[1, 1] - Mp[0, 1] ** 2)
    assert abs(logdet) < 1e-11
    return M_blk


def summarize_pair(g0, gp, gm, eps, N):
    dp = gp - g0
    dm = gm - g0
    d_odd = 0.5 * (gp - gm)
    d_even = 0.5 * (gp + gm) - g0
    m_p, s_p = float(dp.mean()), float(dp.std(ddof=1) / math.sqrt(N))
    m_m, s_m = float(dm.mean()), float(dm.std(ddof=1) / math.sqrt(N))
    m_o, s_o = float(d_odd.mean()), float(d_odd.std(ddof=1) / math.sqrt(N))
    m_e, s_e = float(d_even.mean()), float(d_even.std(ddof=1) / math.sqrt(N))
    c_e, cs_e = m_e / (64.0 * eps * eps), s_e / (64.0 * eps * eps)
    return {
        "eps": eps,
        "G_pos": float(gp.mean()), "dG_pos": m_p, "dG_pos_se": s_p, "z_pos": m_p / s_p,
        "G_neg": float(gm.mean()), "dG_neg": m_m, "dG_neg_se": s_m, "z_neg": m_m / s_m,
        "dG_odd": m_o, "dG_odd_se": s_o, "z_odd": m_o / s_o,
        "dG_even": m_e, "dG_even_se": s_e, "z_even": m_e / s_e,
        "c_even": c_e, "c_even_se": cs_e,
    }


if __name__ == "__main__":
    N_WORKERS = 6
    N_SCR = 2000
    out_rec = {"n_workers": N_WORKERS, "N_scr": N_SCR, "ld_screen": {}, "bw64_screen": {}}

    _fmp4_rec_p = SCRATCH / "receipts" / "fmp4_verify_stdlib_receipt.json"
    if _fmp4_rec_p.exists():
        _fmp4_rec = json.loads(_fmp4_rec_p.read_text())
        T_diag_R24 = np.array(_fmp4_rec["checks"]["ld_schur_and_r24_inertia"]["R24_T_diag"], dtype=np.int64)
    else:
        T_diag_R24 = np.load(SCRATCH / "T_diag_R24.npy")
    S_alg_diag = T_diag_R24.astype(np.float64) - T_diag_R24.mean()
    S_alg_diag *= math.sqrt(64.0 / np.sum(S_alg_diag ** 2))
    Sigma_tr = np.load(SCRATCH / "sigma_ld_8k.npy")
    Sigma0_tr = Sigma_tr - (np.trace(Sigma_tr) / 64.0) * np.eye(64)

    _get_wlib()
    _get_reflib()

    with mp_proc.Pool(N_WORKERS) as pool:
        # =====================================================================
        # PART 1: L_D(eBCH_16, eBCH_51) PAIRED (+eps, -eps) SCREEN (N = 2,000)
        # =====================================================================
        rng_ld = np.random.default_rng(2026120902)
        X_ld = rng_ld.uniform(0.0, 8.0, size=(N_SCR, 64))
        chunks_ld = np.array_split(X_ld, N_WORKERS)
        t0 = time.time()
        outs0_ld = pool.map(_worker_ld_ref, chunks_ld)
        d2_ld0 = np.concatenate([o[0] for o in outs0_ld])
        V_ld0 = np.concatenate([o[1] for o in outs0_ld])
        V_ld0_chunks = np.array_split(V_ld0, N_WORKERS)
        g_ld0 = d2_ld0 / SCALE_LD
        print(f"=== PART 1: L_D HELD-OUT PAIRED SCREEN (N={N_SCR}, {time.time()-t0:.1f}s, G0={g_ld0.mean():.7f} +- {g_ld0.std(ddof=1)/math.sqrt(N_SCR):.7f}) ===", flush=True)

        pair_std = np.arange(64, dtype=np.int32)
        pivs = list(top.EB16_P)
        nonpivs = [i for i in range(64) if i not in pivs]
        pair_piv = []
        for k in range(16): pair_piv.extend([pivs[k], nonpivs[k]])
        for k in range(16): pair_piv.extend([nonpivs[16 + 2 * k], nonpivs[16 + 2 * k + 1]])
        pair_piv = np.array(pair_piv, dtype=np.int32)

        b6 = np.array([1.0 if (((x&1)&((x>>1)&1)) ^ (((x>>2)&1)&((x>>3)&1)) ^ (((x>>4)&1)&((x>>5)&1))) == 0 else -1.0 for x in range(64)])
        S_bent_diag = (b6 - 0.125) * math.sqrt(64.0 / 63.0)
        S_nonlin_diag = np.array([1.0 if (((x&1)&((x>>1)&1)) ^ (((x>>2)&1)&((x>>3)&1)) ^ ((x>>4)&1) ^ ((x>>5)&1)) == 0 else -1.0 for x in range(64)])

        S_blk_off_plot = np.zeros((32, 2, 2))
        for p in range(32): S_blk_off_plot[p, 0, 1] = S_blk_off_plot[p, 1, 0] = 1.0
        S_blk_off_bent = np.zeros((32, 2, 2))
        for p in range(32):
            sig = 1.0 if (((p&1)&((p>>1)&1)) ^ (((p>>2)&1)&((p>>3)&1)) ^ ((p>>4)&1)) == 0 else -1.0
            S_blk_off_bent[p, 0, 1] = S_blk_off_bent[p, 1, 0] = sig
        S_blk_off_piv = np.zeros((32, 2, 2))
        for p in range(16): S_blk_off_piv[p, 0, 1] = S_blk_off_piv[p, 1, 0] = math.sqrt(2.0)

        S_grad_dense = -Sigma0_tr.copy()
        S_grad_dense *= math.sqrt(64.0 / np.sum(S_grad_dense ** 2))
        S_all1_dense = (np.ones((64, 64)) - np.eye(64)) / math.sqrt(63.0)

        ld_tests = [
            ("LD_S_alg_R24 (diag)",     "diag",  None,     S_alg_diag,     [0.05, 0.10, 0.15]),
            ("LD_S_diag_bent (diag)",   "diag",  None,     S_bent_diag,    [0.05, 0.10, 0.15]),
            ("LD_S_diag_nonlin (diag)", "diag",  None,     S_nonlin_diag,  [0.05, 0.10, 0.15]),
            ("LD_S_off_plotkin (2x2)",  "blk2",  pair_std, S_blk_off_plot, [0.05, 0.10]),
            ("LD_S_off_bent (2x2)",     "blk2",  pair_std, S_blk_off_bent, [0.05, 0.10]),
            ("LD_S_off_piv (cross2x2)", "blk2",  pair_piv, S_blk_off_piv,  [0.05, 0.10]),
            ("LD_S_grad_emp (DENSE)",   "dense", None,     S_grad_dense,   [0.015]),
            ("LD_S_all1 (DENSE rk1)",   "dense", None,     S_all1_dense,   [0.008]),
        ]
        for label, kind, pidx, S_obj, eps_list in ld_tests:
            print(f"\n--- {label} (||S||_F^2 = 64) ---", flush=True)
            d_out = {}
            for eps in eps_list:
                t0 = time.time()
                if kind == "diag":
                    wtp = np.exp(+2.0 * eps * S_obj)
                    wtm = np.exp(-2.0 * eps * S_obj)
                    op = pool.map(_worker_ld_diag, [(chunks_ld[w], wtp, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(_worker_ld_diag, [(chunks_ld[w], wtm, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                elif kind == "blk2":
                    Mp = make_blk2_M(S_obj, +eps)
                    Mm = make_blk2_M(S_obj, -eps)
                    op = pool.map(_worker_ld_blk2, [(chunks_ld[w], pidx, Mp, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(_worker_ld_blk2, [(chunks_ld[w], pidx, Mm, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                else:
                    Mp = np.ascontiguousarray(expm(+2.0 * eps * S_obj), dtype=np.float64)
                    Mm = np.ascontiguousarray(expm(-2.0 * eps * S_obj), dtype=np.float64)
                    Dp, _ = top.spectral_diag_envelope(Mp)
                    Dm, _ = top.spectral_diag_envelope(Mm)
                    op = pool.map(_worker_full_dense, [(0, chunks_ld[w], Mp, Dp, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(_worker_full_dense, [(0, chunks_ld[w], Mm, Dm, V_ld0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                for v in op[0][1]: assert top.in_ld(v)
                for v in om[0][1]: assert top.in_ld(v)
                gp = np.concatenate([o[0] for o in op]) / SCALE_LD
                gm = np.concatenate([o[0] for o in om]) / SCALE_LD
                st = summarize_pair(g_ld0, gp, gm, eps, N_SCR)
                dt = time.time() - t0
                st["sec"] = round(dt, 2)
                print(f"  eps={eps:.3f}: dG+={st['dG_pos']:+.7f}({st['z_pos']:+5.2f}s) | dG-={st['dG_neg']:+.7f}({st['z_neg']:+5.2f}s) | EVEN={st['dG_even']:+.7f}+-{st['dG_even_se']:.7f}({st['z_even']:+5.2f}s) c={st['c_even']:+.6f} | ODD={st['dG_odd']:+.7f}({st['z_odd']:+5.2f}s) | {dt:.1f}s", flush=True)
                d_out[f"{eps:.3f}"] = st
            out_rec["ld_screen"][label] = d_out

        # =====================================================================
        # PART 2: BW_64 NON-DIAGONAL PAIRED (+eps, -eps) SCREEN (N = 2,000)
        # =====================================================================
        rng_bw = np.random.default_rng(2026120903)
        X_bw = rng_bw.uniform(0.0, 8.0, size=(N_SCR, 64))
        chunks_bw = np.array_split(X_bw, N_WORKERS)
        M_id = np.tile(np.array([1.0, 0.0, 1.0]), 32)
        t0 = time.time()
        outs0_bw = pool.map(_worker_bw64_blk2, [(chunks_bw[w], pair_std, M_id, None, len(chunks_bw[w])) for w in range(N_WORKERS)])
        d2_bw0 = np.concatenate([o[0] for o in outs0_bw])
        V_bw0 = np.concatenate([o[1] for o in outs0_bw])
        V_bw0_chunks = np.array_split(V_bw0, N_WORKERS)
        g_bw0 = d2_bw0 / SCALE_BW64
        print(f"\n=== PART 2: BW_64 NON-DIAGONAL PAIRED SCREEN (N={N_SCR}, {time.time()-t0:.1f}s, G0={g_bw0.mean():.7f} +- {g_bw0.std(ddof=1)/math.sqrt(N_SCR):.7f}) ===", flush=True)

        S_blk_dbent = np.zeros((32, 2, 2))
        for p in range(32): S_blk_dbent[p, 0, 0] = S_bent_diag[2 * p]; S_blk_dbent[p, 1, 1] = S_bent_diag[2 * p + 1]

        S_bw_hybrid = np.zeros((32, 2, 2))
        for p in range(32):
            sig = 1.0 if (((p&1)&((p>>1)&1)) ^ (((p>>2)&1)&((p>>3)&1)) ^ ((p>>4)&1)) == 0 else -1.0
            S_bw_hybrid[p, 0, 0] = S_bent_diag[2 * p] / math.sqrt(2.0)
            S_bw_hybrid[p, 1, 1] = S_bent_diag[2 * p + 1] / math.sqrt(2.0)
            S_bw_hybrid[p, 0, 1] = S_bw_hybrid[p, 1, 0] = sig / math.sqrt(2.0)

        # Pure off-diagonal 5-var bent-like (no balanced hyperplane alignment in pairs!)
        # Note: on 5 vars, max nonlinearity is 12 (semi-bent); try p0*p1 + p2*p3 + p4 (balanced) AND p0*p1 + p2*p3 + p0*p4 (unbalanced 20/12 shifted traceless?)
        # Wait: off-diagonal [[0, g], [g, 0]] is AUTOMATICALLY traceless for ANY vector g_p!! Even an UNBALANCED g_p!
        # Let's test BOTH balanced S_off_nonlin AND all-positive-biased bent_6-like g_p!
        rng_m = np.random.default_rng(12345)
        g32 = rng_m.standard_normal(32); g32 *= math.sqrt(32.0 / np.sum(g32 ** 2))
        S_bw_off_rand = np.zeros((32, 2, 2))
        for p in range(32): S_bw_off_rand[p, 0, 1] = S_bw_off_rand[p, 1, 0] = g32[p]

        pair_xor2 = []
        for h in (0, 32):
            used = set()
            for x in range(h, h + 32):
                if x not in used:
                    y = x ^ 2
                    pair_xor2.extend([x, y]); used.add(x); used.add(y)
        pair_xor2 = np.array(pair_xor2, dtype=np.int32)

        U4 = rng_m.standard_normal((64, 4))
        S_bw_dense = U4 @ U4.T
        S_bw_dense -= (np.trace(S_bw_dense) / 64.0) * np.eye(64)
        S_bw_dense *= math.sqrt(64.0 / np.sum(S_bw_dense ** 2))
        op_bw_d = float(np.linalg.norm(S_bw_dense, ord=2))

        bw_tests = [
            ("BW_S_bent (Paper06 diag ref)",  "blk2",  pair_std,  S_blk_dbent,    [0.12, 0.15, 0.18]),
            ("BW_off_plotkin (pure off 2x2)", "blk2",  pair_std,  S_blk_off_plot, [0.04, 0.06, 0.08]),
            ("BW_off_nonlin (pure off bent)", "blk2",  pair_std,  S_blk_off_bent, [0.06, 0.10, 0.14, 0.18]),
            ("BW_off_xor2_bent (pair x^2)",   "blk2",  pair_xor2, S_blk_off_bent, [0.10, 0.14, 0.18]),
            ("BW_off_rand (pure off gauss)",  "blk2",  pair_std,  S_bw_off_rand,  [0.10, 0.14]),
            ("BW_hybrid_bent (diag+off 2x2)", "blk2",  pair_std,  S_bw_hybrid,    [0.10, 0.14, 0.18, 0.22]),
            ("BW_dense_rk4 (FULL 64x64)",     "dense", None,      S_bw_dense,     [0.03 / op_bw_d]),
        ]
        for label, kind, pidx, S_obj, eps_list in bw_tests:
            print(f"\n--- {label} (||S||_F^2 = 64) ---", flush=True)
            d_out = {}
            for eps in eps_list:
                t0 = time.time()
                if kind == "blk2":
                    Mp = make_blk2_M(S_obj, +eps)
                    Mm = make_blk2_M(S_obj, -eps)
                    op = pool.map(_worker_bw64_blk2, [(chunks_bw[w], pidx, Mp, V_bw0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(_worker_bw64_blk2, [(chunks_bw[w], pidx, Mm, V_bw0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                else:
                    Mp = np.ascontiguousarray(expm(+2.0 * eps * S_obj), dtype=np.float64)
                    Mm = np.ascontiguousarray(expm(-2.0 * eps * S_obj), dtype=np.float64)
                    Dp, _ = top.spectral_diag_envelope(Mp)
                    Dm, _ = top.spectral_diag_envelope(Mm)
                    op = pool.map(_worker_full_dense, [(1, chunks_bw[w], Mp, Dp, V_bw0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(_worker_full_dense, [(1, chunks_bw[w], Mm, Dm, V_bw0_chunks[w], 5 if w == 0 else 0) for w in range(N_WORKERS)])
                for v in op[0][1]: assert top.in_lambda6(v)
                for v in om[0][1]: assert top.in_lambda6(v)
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
                gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
                st = summarize_pair(g_bw0, gp, gm, eps, N_SCR)
                dt = time.time() - t0
                st["sec"] = round(dt, 2)
                print(f"  eps={eps:.4f}: dG+={st['dG_pos']:+.7f}({st['z_pos']:+5.2f}s) | dG-={st['dG_neg']:+.7f}({st['z_neg']:+5.2f}s) | EVEN={st['dG_even']:+.7f}+-{st['dG_even_se']:.7f}({st['z_even']:+5.2f}s) c={st['c_even']:+.6f} | {dt:.1f}s", flush=True)
                d_out[f"{eps:.4f}"] = st
            out_rec["bw64_screen"][label] = d_out

    (SCRATCH / "part_a_screen_receipt.json").write_text(json.dumps(out_rec, indent=2))
    print(f"\nSaved {SCRATCH / 'part_a_screen_receipt.json'}", flush=True)
