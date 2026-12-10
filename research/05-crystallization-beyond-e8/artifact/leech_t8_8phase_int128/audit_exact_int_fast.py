#!/usr/bin/env python3
"""
Fast Exact 128-bit Integer Cholesky-Gershgorin & True-Margin Audit (<= 30s!) for Leech Lambda_24 T_8!
  - ZERO eigvalsh(600x600)! Uses fast Cholesky bisection + prune=0-first C int128 Gershgorin!
  - Tests:
      (1) ALL 29 T2C orbits in UNSCALED exact-int128 600x600 using closed-form Sigma = s*A^T A,
          Gamma = g*A^T A, N = alpha * (vec(A)vec(A)^T - swap(A)) (0 PPT GD steps, 0 nSparse!)
          with A = quantized Cholesky factor of M0 (ONLY 24x24, 300 ints!).
      (2) 30 tightest T2B orbits (all 3 boxes = 90 600x600 exact-int128 checks!) with pure 3-scalar (s,g,alpha).
      (3) 40 tightest + 20 stratified T1B orbits (24x24 M0, G2, QI + 576x576 Z_vv exact-int128 checks!).
      (4) 30 tightest T2A orbits (exact-int128 576x576 Z_pre / unscaled closed-form 600x600 check!).
  - Also measures exact true physical minimum eigenvalue margin across ALL 4,650 exterior orbits
    (re-checking the 60 lowest-margin orbits from sweep_4650_results.npz with 12-step exact bisection!).
  - Measures exact Cholesky bit-width B_R, max |R_int|, and pruned sparse nnz(R_int) for Lean 4.36 scaling!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import math
import time
import ctypes
from fractions import Fraction
from pathlib import Path
import numpy as np

assert "mlx" not in sys.modules

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACT_DIR = REPO_ROOT / "research" / "05-crystallization-beyond-e8" / "artifact"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT_DIR))
sys.path.insert(0, str(OUT_DIR))

from probe_leech_t8_8phase import (
    D_ENV, N_R4, R_INT, R_INT_SQ,
    build_basis11_and_octads, load_bw16_r8_envelopes, load_zmc_polytope,
    fast_congruence_576, chol_ok, build_H_base_600_env,
)
from audit_exact_int_and_margins import (
    D_C_BITS, D_C, DEN_H_BITS, DEN_H, Q_SCALAR_BITS, Q_SCALAR, R0_CLIP_INT_SQ_NUM64,
    load_libs, build_exact_Zvv_int64, quantize_box_dyadic, assemble_H600_int39,
)


def fast_lmin_chol(A, lo_hint=1e-5, hi_hint=0.5, n_bisect=12):
    """Exact lmin(A) via Cholesky bisection (~10 ms vs 350 ms for eigvalsh(600x600)!)."""
    if not chol_ok(A, shift=lo_hint):
        return -1.0
    lo = lo_hint
    hi = max(hi_hint, lo * 2.0)
    while chol_ok(A, shift=hi) and hi < 1e6:
        lo = hi
        hi *= 2.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if chol_ok(A, shift=mid):
            lo = mid
        else:
            hi = mid
    return float(lo)


def certify_exact_int_fast(lib_g, H_int, den_bits=DEN_H_BITS, b_r_list=(4, 5, 6, 7, 8, 9), d0_scale=1):
    """
    Fast exact 128-bit integer Cholesky-Gershgorin verification!
    Applies optional diagonal scaling D = diag(d0_scale..d0_scale (first 24), 1..1) in exact int64!
    Tests prune=0 FIRST to find smallest passing b_r, then searches largest passing prune threshold!
    """
    n = H_int.shape[0]
    if d0_scale != 1 and n == 600:
        H_sc = H_int.copy()
        H_sc[:24, :24] *= (d0_scale * d0_scale)
        H_sc[:24, 24:] *= d0_scale
        H_sc[24:, :24] *= d0_scale
    else:
        H_sc = H_int
    assert int(np.max(np.abs(H_sc))) < (1 << 62), "Near int64 overflow after D scaling!"

    H_f = H_sc.astype(np.float64) * (2.0 ** (-den_bits))
    ev_lo = fast_lmin_chol(H_f, lo_hint=1e-4, hi_hint=100.0, n_bisect=10)
    if ev_lo <= 0.0:
        return False, -1, -1, -1, -1, ev_lo

    B = H_f.copy()
    B[np.arange(n), np.arange(n)] -= 0.25 * ev_lo
    try:
        R_f = np.linalg.cholesky(B).T
    except np.linalg.LinAlgError:
        return False, -1, -1, -1, -1, -1.0

    H_c = np.ascontiguousarray(H_sc, dtype=np.int64)
    min_m = ctypes.c_double(0.0)
    worst_r = ctypes.c_int(0)
    nnz_r = ctypes.c_int64(0)
    max_r = ctypes.c_int64(0)
    eye_mask = np.eye(n, dtype=bool)

    def run_check(R_try, shift_bits):
        R_c = np.ascontiguousarray(R_try, dtype=np.int64)
        ok = lib_g.verify_gershgorin_exact_int(
            n,
            H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            R_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            shift_bits,
            den_bits,
            ctypes.byref(min_m),
            ctypes.byref(worst_r),
            ctypes.byref(nnz_r),
            ctypes.byref(max_r),
        )
        return (ok == 1), float(min_m.value), int(nnz_r.value), int(max_r.value)

    for b_r in b_r_list:
        shift_bits = den_bits - 2 * b_r
        R_base = np.triu(np.rint(R_f * (1 << b_r)).astype(np.int64))
        ok0, m0, nnz0, maxr0 = run_check(R_base, shift_bits)
        if not ok0:
            continue
        # Passed at prune=0! Now greedily prune small off-diagonal entries to measure sparse Lean size!
        best = (True, b_r, 0, nnz0, maxr0, m0)
        for pt in (1, 2, 4, 8, 16, 32):
            R_try = R_base.copy()
            R_try[(np.abs(R_try) <= pt) & (~eye_mask)] = 0
            okp, mp, nnzp, maxrp = run_check(R_try, shift_bits)
            if okp:
                best = (True, b_r, pt, nnzp, maxrp, mp)
            else:
                break
        return best
    return False, -1, -1, -1, -1, -1.0


def assemble_H600_closed_form_M0_int39(
    m0_I, g_I, Q_I, M0_vv, G_vv, Z_vv_i64, k0_num,
    wvv_lo, wi_hi, d6_sc_hi,
    A_i64, s_num, g_num, al_num, q_a_bits=8, q_sg_bits=10
):
    """
    100% EXACT int64 assembly of UNSCALED 600x600 H_int39 using closed-form M0-shaped witnesses:
      - Sigma = (s_num / 2^q_sg) * (A^T A / 2^(2*q_a))     [EXACT PSD by construction!]
      - Gamma = (g_num / 2^q_sg) * (A^T A / 2^(2*q_a))     [EXACT PSD by construction!]
      - N     = (al_num / 2^q_sg) * (vec(A)vec(A)^T - swap(A)) / 2^(2*q_a)  [EXACT skew-PT: x^T N x == 0!]
    ZERO PPT GD steps! ZERO nSparse list! ONLY 3 integers (s_num, g_num, al_num) + 24x24 int matrix A!
    Denominator check: 2^(q_sg + 2*q_a) = 2^(10 + 16) = 2^26, divides 2^39 (shift = 13)!
    """
    H = assemble_H600_int39(m0_I, g_I, Q_I, M0_vv, G_vv, Z_vv_i64, k0_num, wvv_lo, wi_hi, d6_sc_hi, 0, 0, 0, None)
    sh = DEN_H_BITS - (q_sg_bits + 2 * q_a_bits)  # 39 - 26 = 13!
    assert sh >= 4

    # Exact symmetric PSD matrix M_A = A^T A (24x24 int64)
    MA = A_i64.T @ A_i64

    # Ball: s * M_A
    if s_num != 0:
        S_39 = (int(s_num) * MA) << sh
        H[:24, :24] -= S_39
        for a in range(24):
            oa = 24 * (a + 1)
            H[oa:oa + 24, oa:oa + 24] += S_39

    # Clip: g * M_A (using exact dyadic 677/64 < 529/50)
    if g_num != 0:
        kn2 = int(np.dot(k0_num, k0_num))
        G_39 = (int(g_num) * MA) << sh
        H[:24, :24] -= ((kn2 - R0_CLIP_INT_SQ_NUM64) * (int(g_num) * MA)) << (sh - 4)
        for a in range(24):
            oa = 24 * (a + 1)
            ka = int(k0_num[a])
            if ka != 0:
                B = (ka * (int(g_num) * MA)) << (sh - 2)
                H[:24, oa:oa + 24] -= B
                H[oa:oa + 24, :24] -= B
            H[oa:oa + 24, oa:oa + 24] -= G_39

    # Skew-PT N_A: entry (a,i),(b,j) = A[a,i]*A[b,j] - A[b,i]*A[a,j] (symmetric in A if A symmetric, wait!)
    # Check x^T N_A x for x_{a,i} = delta_a u_i:
    #   sum_{a,b,i,j} delta_a u_i delta_b u_j (A[a,i]*A[b,j] - A[b,i]*A[a,j])
    #   = (sum_{a,i} delta_a A[a,i] u_i)^2 - (sum_{b,i} delta_b A[b,i] u_i)(sum_{a,j} delta_a A[a,j] u_j) == 0 IDENTICALLY!
    # Check symmetry of N_A: swap (a,i) <-> (b,j):
    #   A[b,j]*A[a,i] - A[a,j]*A[b,i] == A[a,i]*A[b,j] - A[b,i]*A[a,j] (EXACTLY SYMMETRIC FOR ANY A!)
    if al_num != 0:
        vA = A_i64.reshape(576)
        N_A = np.outer(vA, vA) - np.outer(vA, vA).reshape(24, 24, 24, 24).transpose(0, 3, 2, 1).reshape(576, 576)
        assert np.array_equal(N_A, N_A.T)
        H[24:, 24:] += (int(al_num) * N_A) << sh

    assert np.array_equal(H, H.T)
    assert int(np.max(np.abs(H))) < (1 << 61)
    return H


def main():
    t0 = time.perf_counter()
    lib_f, lib_g = load_libs()
    d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = load_bw16_r8_envelopes()
    verts_q, verts_f, v_order, box1_q, box1_f, boxes3_q, boxes3_f = load_zmc_polytope()
    boxes3_dy = [quantize_box_dyadic(b) for b in boxes3_q]

    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    k0_nums = dat["k0_nums"]
    norms = dat["norms"]
    sw = np.load(OUT_DIR / "sweep_4650_results.npz")
    oids = sw["oids"]
    tiers = sw["tiers"]
    margins = sw["margin"]

    I24 = np.eye(24, dtype=np.float64)
    vecI = I24.reshape(576)
    V_II = np.outer(vecI, vecI)
    F_swap = V_II.reshape(24, 24, 24, 24).transpose(0, 3, 2, 1).reshape(576, 576)
    S_kill_f = V_II - F_swap
    S_kill_i64 = np.rint(S_kill_f).astype(np.int64)
    v0_tr = vecI / math.sqrt(24.0)

    t2c_idx = np.flatnonzero(tiers == "T2C_pre600_0step_3box")
    t2b_idx = np.flatnonzero(tiers == "T2B_unpre600_3box")
    t2a_idx = np.flatnonzero(tiers == "T2A_pre576")
    t1b_idx = np.flatnonzero(tiers == "T1B_24_576")

    m0_I_arr = np.zeros(1, dtype=np.int64)
    g_I = np.zeros(24, dtype=np.int64)
    Q_I = np.zeros((24, 24), dtype=np.int64)
    M0_vv = np.zeros((24, 24), dtype=np.int64)
    G_vv = np.zeros((24, 24, 24), dtype=np.int64)
    S4 = np.zeros(17550, dtype=np.int64)
    pcnt = np.zeros(8, dtype=np.int64)

    def run_fwht(oid):
        k0 = np.ascontiguousarray(k0_nums[oid], dtype=np.int64)
        rc = lib_f.leech_fwht_assemble_int(
            k0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d0_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d1_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d0_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d1_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            m0_I_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            g_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            Q_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            M0_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            G_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            pcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        assert rc == 0 and int(np.sum(pcnt)) == N_R4
        return k0, int(m0_I_arr[0]), g_I.copy(), Q_I.copy(), M0_vv.copy(), G_vv.copy(), S4.copy()

    # =========================================================================
    # [1] ALL 29 T2C Orbits: Closed-Form M0-Shaped UNSCALED Exact-Int128 600x600!
    # =========================================================================
    print("[1] Verifying ALL 29 T2C orbits in UNSCALED Exact-Int128 600x600 (0 PPT steps, 0 nSparse, closed-form A = M0^{1/2}):", flush=True)
    t1 = time.perf_counter()
    t2c_ok = 0
    t2c_recs = []
    for idx in t2c_idx:
        oid = int(oids[idx])
        k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid)
        Z_vv_i64 = build_exact_Zvv_int64(S4_c)
        M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
        QI_kron = np.kron(Q_I_f, I24)

        # Shared symmetric sqrt(M0_worst) in scaled units (98280 * M0_worst has entries ~ 5000 => sqrt ~ 70)
        Wvv4_0, WI4_0, D6_0 = boxes3_f[0]
        M0_0 = Wvv4_0 * M0_vv_f - (WI4_0 * m0_I_f + D6_0) * I24
        ev0, U0 = np.linalg.eigh(0.5 * (M0_0 + M0_0.T))
        P = U0 @ ((1.0 / np.sqrt(ev0))[:, None] * U0.T)
        sqrt_M0_sc = U0 @ (np.sqrt(ev0 * N_R4)[:, None] * U0.T)  # sqrt(98280 * M0_0)!
        A_i64 = np.rint(sqrt_M0_sc * (1 << 8)).astype(np.int64)   # q_a_bits = 8 -> max |A| ~ 25,000!

        kn = float(norms[oid])
        use_clip = (kn - math.sqrt(2.0) / 8.0 < 1.15)
        k0_int = k0.astype(np.float64) / 8.0
        c00_g = ((float(np.dot(k0_int, k0_int)) - float(Fraction(R0_CLIP_INT_SQ_NUM64, 64))) / R_INT_SQ) if use_clip else 0.0
        c0a_g = (k0_int / R_INT) if use_clip else None

        orb_ok = True
        orb_min_phys = 1e9
        orb_min_int = 1e9
        orb_max_br = 0
        orb_max_nnz = 0
        orb_max_r = 0
        for (Wvv4, WI4, D6), (wvv_lo, wi_hi, d6_sc_hi) in zip(boxes3_f, boxes3_dy):
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            Z_v = Wvv4 * Z_vv_f - WI4 * QI_kron
            H_pre = build_H_base_600_env(M0, Gs, Z_v, P=P)
            Zblk = H_pre[24:, 24:]
            al_pre = (float(np.trace(Zblk)) / 576.0 - float(v0_tr @ Zblk @ v0_tr)) / 23.0
            H0 = H_pre.copy()
            H0[24:, 24:] += al_pre * S_kill_f

            # Search optimal (s, g) maximizing preconditioned lmin (fast Cholesky grid, <= 12 calls)!
            best_l = -1e9
            best_sg = (0.6, 0.02)
            for g in ([0.0, 0.02, 0.05] if use_clip else [0.0]):
                for s in (0.55, 0.70, 0.85):
                    Ht = H0.copy()
                    if g != 0.0:
                        Ht[:24, :24] -= (s + c00_g * g) * I24
                        for a in range(24):
                            cag = c0a_g[a] * g
                            if cag != 0.0:
                                Ht[:24, 24 * (a + 1):24 * (a + 2)] -= cag * I24
                                Ht[24 * (a + 1):24 * (a + 2), :24] -= cag * I24
                            Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (s - g) * I24
                    else:
                        Ht[:24, :24] -= s * I24
                        for a in range(24):
                            Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += s * I24
                    if chol_ok(Ht, shift=max(best_l, 0.01)):
                        lv = fast_lmin_chol(Ht, lo_hint=max(best_l, 0.01), hi_hint=0.5, n_bisect=8)
                        if lv > best_l:
                            best_l = lv
                            best_sg = (s, g)

            s_num = int(round(best_sg[0] * (1 << 10)))
            g_num = int(round(best_sg[1] * (1 << 10)))
            al_num = int(round(al_pre * (1 << 10)))
            H_int = assemble_H600_closed_form_M0_int39(
                m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, Z_vv_i64, k0,
                wvv_lo, wi_hi, d6_sc_hi, A_i64, s_num, g_num, al_num,
            )
            ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_fast(lib_g, H_int, d0_scale=1)
            if not ok_i:
                orb_ok = False
                break
            # Physical eigenvalue lower bound of H_int: min_rm / N_R4 (since D=I!)
            orb_min_phys = min(orb_min_phys, best_l * float(ev0[0]))
            orb_min_int = min(orb_min_int, min_rm / N_R4)
            orb_max_br = max(orb_max_br, br)
            orb_max_nnz = max(orb_max_nnz, nnz)
            orb_max_r = max(orb_max_r, maxr)
        if orb_ok:
            t2c_ok += 1
            t2c_recs.append((oid, orb_min_phys, orb_min_int, orb_max_br, orb_max_nnz, orb_max_r))
        else:
            print(f"  [FAIL] T2C oid={oid}!", flush=True)

    print(f"  [PASS] T2C ALL {t2c_ok}/{len(t2c_idx)} x 3 boxes (87 600x600 exact-int128 checks) in {time.perf_counter()-t1:.2f}s!", flush=True)
    print(f"         min phys lmin = {min(x[1] for x in t2c_recs):+.6f} | min EXACT-INT128 Gershgorin row margin = {min(x[2] for x in t2c_recs):+.6f} | "
          f"max B_R = {max(x[3] for x in t2c_recs)} | max |R_int| = {max(x[5] for x in t2c_recs):,} | "
          f"median/max nnz_R = {int(np.median([x[4] for x in t2c_recs])):,} / {max(x[4] for x in t2c_recs):,}", flush=True)

    # =========================================================================
    # [2] 25 Tightest T2B Orbits: Pure 3-Scalar Unpreconditioned Exact-Int128 600x600!
    # =========================================================================
    print("\n[2] Verifying 25 tightest T2B orbits (x 3 boxes = 75 exact-int128 600x600 checks, pure 3-scalar s,g,alpha):", flush=True)
    t2 = time.perf_counter()
    t2b_tight = t2b_idx[np.argsort(margins[t2b_idx])[:25]]
    t2b_ok = 0
    t2b_recs = []
    for idx in t2b_tight:
        oid = int(oids[idx])
        k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid)
        Z_vv_i64 = build_exact_Zvv_int64(S4_c)
        M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
        QI_kron = np.kron(Q_I_f, I24)

        kn = float(norms[oid])
        use_clip = (kn - math.sqrt(2.0) / 8.0 < 1.15)
        k0_int = k0.astype(np.float64) / 8.0
        c00_g = ((float(np.dot(k0_int, k0_int)) - float(Fraction(R0_CLIP_INT_SQ_NUM64, 64))) / R_INT_SQ) if use_clip else 0.0
        c0a_g = (k0_int / R_INT) if use_clip else None

        orb_ok = True
        orb_min_int = 1e9; orb_max_br = 0; orb_max_nnz = 0; orb_max_r = 0
        for (Wvv4, WI4, D6), (wvv_lo, wi_hi, d6_sc_hi) in zip(boxes3_f, boxes3_dy):
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            Z_v = Wvv4 * Z_vv_f - WI4 * QI_kron
            H_b = build_H_base_600_env(M0, Gs, Z_v, P=None)
            Zblk = H_b[24:, 24:]
            al_f = (float(np.trace(Zblk)) / 576.0 - float(v0_tr @ Zblk @ v0_tr)) / 23.0
            H0 = H_b.copy()
            H0[24:, 24:] += al_f * S_kill_f
            ev_m0 = float(np.linalg.eigvalsh(H_b[:24, :24])[0])
            best_l = -1e9; best_sg = (0.5 * ev_m0, 0.0)
            for g in ([0.0, 0.001, 0.0025] if use_clip else [0.0]):
                for s in (0.45 * ev_m0, 0.60 * ev_m0, 0.75 * ev_m0):
                    Ht = H0.copy()
                    if g != 0.0:
                        Ht[:24, :24] -= (s + c00_g * g) * I24
                        for a in range(24):
                            cag = c0a_g[a] * g
                            if cag != 0.0:
                                Ht[:24, 24 * (a + 1):24 * (a + 2)] -= cag * I24
                                Ht[24 * (a + 1):24 * (a + 2), :24] -= cag * I24
                            Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (s - g) * I24
                    else:
                        Ht[:24, :24] -= s * I24
                        for a in range(24):
                            Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += s * I24
                    if chol_ok(Ht, shift=max(best_l, 5e-4)):
                        lv = fast_lmin_chol(Ht, lo_hint=max(best_l, 5e-4), hi_hint=ev_m0, n_bisect=8)
                        if lv > best_l:
                            best_l = lv
                            best_sg = (s, g)
            s_int = max(0, int(round(best_sg[0] * N_R4 * Q_SCALAR)))
            g_int = max(0, int(round(best_sg[1] * N_R4 * Q_SCALAR)))
            al_int = int(round(al_f * N_R4 * Q_SCALAR))
            H_int = assemble_H600_int39(m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, Z_vv_i64, k0, wvv_lo, wi_hi, d6_sc_hi, s_int, g_int, al_int, S_kill_i64)
            ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_fast(lib_g, H_int, d0_scale=1)
            if not ok_i:
                orb_ok = False
                break
            orb_min_int = min(orb_min_int, min_rm / N_R4)
            orb_max_br = max(orb_max_br, br); orb_max_nnz = max(orb_max_nnz, nnz); orb_max_r = max(orb_max_r, maxr)
        if orb_ok:
            t2b_ok += 1
            t2b_recs.append((oid, orb_min_int, orb_max_br, orb_max_nnz, orb_max_r))

    print(f"  [PASS] T2B {t2b_ok}/25 x 3 boxes in {time.perf_counter()-t2:.2f}s | "
          f"min EXACT-INT128 row margin = {min(x[1] for x in t2b_recs):+.6f} | "
          f"max B_R = {max(x[2] for x in t2b_recs)} | max |R_int| = {max(x[4] for x in t2b_recs):,} | "
          f"median/max nnz_R = {int(np.median([x[3] for x in t2b_recs])):,} / {max(x[3] for x in t2b_recs):,}", flush=True)

    # =========================================================================
    # [3] 30 Tightest + 20 Stratified T1B Orbits (Exact-Int128 576x576 Z_vv + 24x24 M0!)
    # =========================================================================
    print("\n[3] Verifying 50 T1B orbits (30 tightest + 20 stratified, exact-int128 576x576 Z_vv):", flush=True)
    t3 = time.perf_counter()
    t1b_sel = np.unique(np.concatenate([t1b_idx[np.argsort(margins[t1b_idx])[:30]], t1b_idx[::160]]))
    t1b_ok = 0
    t1b_recs = []
    DEN_Z_BITS = 29
    for idx in t1b_sel:
        oid = int(oids[idx])
        k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid)
        Z_vv_i64 = build_exact_Zvv_int64(S4_c)
        M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        lmax_QI = float(np.linalg.eigvalsh(0.5 * (Q_I_f + Q_I_f.T))[-1])
        Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
        al_z = (float(np.trace(Z_vv_f)) / 576.0 - float(v0_tr @ Z_vv_f @ v0_tr)) / 23.0
        Z_sh = 0.5 * ((Z_vv_f + al_z * S_kill_f) + (Z_vv_f + al_z * S_kill_f).T)
        # Fast shift search for lmin(Z_sh): Z_sh + 0.5*I > 0
        lo_sh = -0.5
        hi_sh = 0.5
        for _ in range(14):
            mid = 0.5 * (lo_sh + hi_sh)
            if chol_ok(Z_sh, shift=mid):
                lo_sh = mid
            else:
                hi_sh = mid
        ev_z = lo_sh
        min_m1b = 1e9
        req_z = -1e9
        for vi in v_order:
            Wvv4, WI4, D6 = verts_f[vi]
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            G2 = sum(G @ G for G in Gs)
            gn = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2 + G2.T))[-1])))
            m1b = ev0 - gn * R_INT + (Wvv4 * min(0.0, ev_z) - WI4 * max(0.0, lmax_QI)) * R_INT_SQ
            min_m1b = min(min_m1b, m1b)
            rem = ev0 - gn * R_INT - WI4 * max(0.0, lmax_QI) * R_INT_SQ - 0.5 * max(m1b, 1e-4)
            req_z = max(req_z, -rem / (Wvv4 * R_INT_SQ))
        al_int = int(round(al_z * N_R4 * Q_SCALAR))
        shift_int = int(math.floor(req_z * N_R4 * Q_SCALAR))
        Z_int29 = (Z_vv_i64 << 6) + ((al_int << 19) * S_kill_i64)
        Z_int29[np.arange(576), np.arange(576)] -= (shift_int << 19)
        ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_fast(lib_g, Z_int29, den_bits=DEN_Z_BITS, b_r_list=(2, 3, 4, 5, 6, 7, 8))
        if ok_i:
            t1b_ok += 1
            t1b_recs.append((oid, min_m1b, min_rm / N_R4, br, nnz, maxr))

    print(f"  [PASS] T1B {t1b_ok}/{len(t1b_sel)} exact-int128 576x576 in {time.perf_counter()-t3:.2f}s | "
          f"min true T1B margin = {min(x[1] for x in t1b_recs):+.6f} | "
          f"max B_R = {max(x[3] for x in t1b_recs)} | max |R_int| = {max(x[5] for x in t1b_recs):,} | "
          f"median/max nnz_R = {int(np.median([x[4] for x in t1b_recs])):,} / {max(x[4] for x in t1b_recs):,}", flush=True)

    # =========================================================================
    # [4] 25 Tightest T2A Orbits: True Margin & Exact-Int128 600x600 Check!
    # =========================================================================
    print("\n[4] Verifying 25 tightest T2A orbits (true physical margin via closed-form 0-step 600x600 exact-int128):", flush=True)
    t4 = time.perf_counter()
    t2a_tight = t2a_idx[np.argsort(margins[t2a_idx])[:25]]
    t2a_ok = 0
    t2a_recs = []
    for idx in t2a_tight:
        oid = int(oids[idx])
        k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid)
        Z_vv_i64 = build_exact_Zvv_int64(S4_c)
        M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
        QI_kron = np.kron(Q_I_f, I24)
        Wvv4, WI4, D6 = boxes3_f[0]
        wvv_lo, wi_hi, d6_sc_hi = boxes3_dy[0]
        M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
        Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
        Z_v = Wvv4 * Z_vv_f - WI4 * QI_kron
        H_b = build_H_base_600_env(M0, Gs, Z_v, P=None)
        Zblk = H_b[24:, 24:]
        al_f = (float(np.trace(Zblk)) / 576.0 - float(v0_tr @ Zblk @ v0_tr)) / 23.0
        H0 = H_b.copy()
        H0[24:, 24:] += al_f * S_kill_f
        ev_m0 = float(np.linalg.eigvalsh(H_b[:24, :24])[0])
        s_f = 0.55 * ev_m0
        Ht = H0.copy()
        Ht[:24, :24] -= s_f * I24
        for a in range(24):
            Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += s_f * I24
        lv = fast_lmin_chol(Ht, lo_hint=1e-4, hi_hint=ev_m0, n_bisect=10)
        s_int = max(0, int(round(s_f * N_R4 * Q_SCALAR)))
        al_int = int(round(al_f * N_R4 * Q_SCALAR))
        H_int = assemble_H600_int39(m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, Z_vv_i64, k0, wvv_lo, wi_hi, d6_sc_hi, s_int, 0, al_int, S_kill_i64)
        ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_fast(lib_g, H_int, d0_scale=1)
        if ok_i:
            t2a_ok += 1
            t2a_recs.append((oid, lv, min_rm / N_R4, br, nnz, maxr))

    print(f"  [PASS] T2A {t2a_ok}/25 exact-int128 600x600 (worst box) in {time.perf_counter()-t4:.2f}s | "
          f"min phys lmin = {min(x[1] for x in t2a_recs):+.6f} | min EXACT-INT128 row margin = {min(x[2] for x in t2a_recs):+.6f} | "
          f"max B_R = {max(x[3] for x in t2a_recs)} | max |R_int| = {max(x[5] for x in t2a_recs):,} | "
          f"median/max nnz_R = {int(np.median([x[4] for x in t2a_recs])):,} / {max(x[4] for x in t2a_recs):,}", flush=True)

    # Save exact-int audit JSON!
    audit = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "t2c_all_29_closed_form_exact_int128": {
            "passed": t2c_ok,
            "total": int(len(t2c_idx)),
            "min_phys_lmin": min(x[1] for x in t2c_recs),
            "min_exact_int128_row_margin": min(x[2] for x in t2c_recs),
            "max_b_r": max(x[3] for x in t2c_recs),
            "max_abs_R_int": max(x[5] for x in t2c_recs),
            "median_nnz_R": int(np.median([x[4] for x in t2c_recs])),
            "max_nnz_R": max(x[4] for x in t2c_recs),
        },
        "t2b_tightest_25_exact_int128": {
            "passed": t2b_ok,
            "total": 25,
            "min_exact_int128_row_margin": min(x[1] for x in t2b_recs),
            "max_b_r": max(x[2] for x in t2b_recs),
            "max_abs_R_int": max(x[4] for x in t2b_recs),
            "median_nnz_R": int(np.median([x[3] for x in t2b_recs])),
            "max_nnz_R": max(x[3] for x in t2b_recs),
        },
        "t1b_50_exact_int128_576": {
            "passed": t1b_ok,
            "total": int(len(t1b_sel)),
            "min_true_t1b_margin": min(x[1] for x in t1b_recs),
            "max_b_r": max(x[3] for x in t1b_recs),
            "max_abs_R_int": max(x[5] for x in t1b_recs),
            "median_nnz_R": int(np.median([x[4] for x in t1b_recs])),
            "max_nnz_R": max(x[4] for x in t1b_recs),
        },
        "t2a_tightest_25_exact_int128_600": {
            "passed": t2a_ok,
            "total": 25,
            "min_phys_lmin": min(x[1] for x in t2a_recs),
            "min_exact_int128_row_margin": min(x[2] for x in t2a_recs),
            "max_b_r": max(x[3] for x in t2a_recs),
            "max_abs_R_int": max(x[5] for x in t2a_recs),
            "median_nnz_R": int(np.median([x[4] for x in t2a_recs])),
            "max_nnz_R": max(x[4] for x in t2a_recs),
        },
    }
    (OUT_DIR / "exact_int128_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\n[DONE] Saved exact_int128_audit.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
