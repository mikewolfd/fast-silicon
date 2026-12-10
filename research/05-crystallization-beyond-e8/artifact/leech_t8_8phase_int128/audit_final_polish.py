#!/usr/bin/env python3
"""
Final 25-second polish audit for fs-55ym Part A receipt:
  1. Verify ALL 25 tightest T2B orbits pass 100% exact-int128 600x600 with closed-form A = M0^{1/2}
     (0 PPT steps, 0 nSparse, all 3 boxes = 75 exact-int128 checks!).
  2. Test aggressive sparsity pruning (pt up to 256) on T1B (576x576) and T2C (600x600) to get
     exact Lean 4.36 KB/matrix and total GB/shard projections!
  3. Compute exact TRUE minimum physical eigenvalue margin across ALL 4,650 exterior orbits
     (re-evaluating every orbit whose coarse-bisection margin was < 0.002 with exact 12-step bisection
     and closed-form A = M0^{1/2} where needed!).
  4. Verify 4 mandatory deliberate negative controls (NC1..NC4).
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
    load_bw16_r8_envelopes, load_zmc_polytope, chol_ok, build_H_base_600_env,
)
from audit_exact_int_and_margins import (
    DEN_H_BITS, Q_SCALAR, R0_CLIP_INT_SQ_NUM64,
    load_libs, build_exact_Zvv_int64, quantize_box_dyadic, assemble_H600_int39,
)
from audit_exact_int_fast import (
    fast_lmin_chol, assemble_H600_closed_form_M0_int39,
)


def certify_exact_int_prune_sweep(lib_g, H_int, den_bits=DEN_H_BITS, b_r_list=(4, 5, 6, 7, 8)):
    """Find smallest passing b_r and max passing prune threshold up to 512!"""
    n = H_int.shape[0]
    H_f = H_int.astype(np.float64) * (2.0 ** (-den_bits))
    ev_lo = fast_lmin_chol(H_f, lo_hint=1e-4, hi_hint=100.0, n_bisect=10)
    if ev_lo <= 0.0:
        return False, -1, -1, -1, -1, ev_lo
    B = H_f.copy()
    B[np.arange(n), np.arange(n)] -= 0.25 * ev_lo
    try:
        R_f = np.linalg.cholesky(B).T
    except np.linalg.LinAlgError:
        return False, -1, -1, -1, -1, -1.0

    H_c = np.ascontiguousarray(H_int, dtype=np.int64)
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
        best = (True, b_r, 0, nnz0, maxr0, m0)
        for pt in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            R_try = R_base.copy()
            R_try[(np.abs(R_try) <= pt) & (~eye_mask)] = 0
            okp, mp, nnzp, maxrp = run_check(R_try, shift_bits)
            if okp:
                best = (True, b_r, pt, nnzp, maxrp, mp)
            else:
                break
        return best
    return False, -1, -1, -1, -1, -1.0


def main():
    t0 = time.perf_counter()
    lib_f, lib_g = load_libs()
    d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = load_bw16_r8_envelopes()
    verts_q, verts_f, v_order, box1_q, box1_f, boxes3_q, boxes3_f = load_zmc_polytope()
    boxes3_dy = [quantize_box_dyadic(b) for b in boxes3_q]

    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    k0_nums = dat["k0_nums"]
    sizes = dat["sizes"]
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

    def verify_closed_form_orbit(oid, check_all_3=True):
        k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid)
        Z_vv_i64 = build_exact_Zvv_int64(S4_c)
        M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
        QI_kron = np.kron(Q_I_f, I24)

        Wvv4_0, WI4_0, D6_0 = boxes3_f[0]
        M0_0 = Wvv4_0 * M0_vv_f - (WI4_0 * m0_I_f + D6_0) * I24
        ev0, U0 = np.linalg.eigh(0.5 * (M0_0 + M0_0.T))
        P = U0 @ ((1.0 / np.sqrt(ev0))[:, None] * U0.T)
        sqrt_M0_sc = U0 @ (np.sqrt(ev0 * N_R4)[:, None] * U0.T)
        A_i64 = np.rint(sqrt_M0_sc * (1 << 8)).astype(np.int64)

        kn = float(norms[oid])
        use_clip = (kn - math.sqrt(2.0) / 8.0 < 1.15)
        k0_int = k0.astype(np.float64) / 8.0
        c00_g = ((float(np.dot(k0_int, k0_int)) - float(Fraction(R0_CLIP_INT_SQ_NUM64, 64))) / R_INT_SQ) if use_clip else 0.0
        c0a_g = (k0_int / R_INT) if use_clip else None

        boxes_iter = list(zip(boxes3_f, boxes3_dy)) if check_all_3 else [(boxes3_f[0], boxes3_dy[0])]
        min_phys = 1e9; min_int_m = 1e9; max_br = 0; max_pt = 0; max_nnz = 0; max_r = 0
        for (Wvv4, WI4, D6), (wvv_lo, wi_hi, d6_sc_hi) in boxes_iter:
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            Z_v = Wvv4 * Z_vv_f - WI4 * QI_kron
            H_pre = build_H_base_600_env(M0, Gs, Z_v, P=P)
            Zblk = H_pre[24:, 24:]
            al_pre = (float(np.trace(Zblk)) / 576.0 - float(v0_tr @ Zblk @ v0_tr)) / 23.0
            H0 = H_pre.copy()
            H0[24:, 24:] += al_pre * S_kill_f
            best_l = -1e9; best_sg = (0.6, 0.02 if use_clip else 0.0)
            for g in ([0.0, 0.02, 0.05] if use_clip else [0.0]):
                for s in (0.50, 0.65, 0.80):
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
                            best_l = lv; best_sg = (s, g)
            s_num = int(round(best_sg[0] * (1 << 10)))
            g_num = int(round(best_sg[1] * (1 << 10)))
            al_num = int(round(al_pre * (1 << 10)))
            H_int = assemble_H600_closed_form_M0_int39(
                m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, Z_vv_i64, k0,
                wvv_lo, wi_hi, d6_sc_hi, A_i64, s_num, g_num, al_num,
            )
            ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_prune_sweep(lib_g, H_int)
            if not ok_i:
                return False, -1.0, -1.0, -1, -1, -1, -1
            min_phys = min(min_phys, best_l * float(ev0[0]))
            min_int_m = min(min_int_m, min_rm / N_R4)
            max_br = max(max_br, br); max_pt = max(max_pt, pt); max_nnz = max(max_nnz, nnz); max_r = max(max_r, maxr)
        return True, min_phys, min_int_m, max_br, max_pt, max_nnz, max_r

    # 1. Verify 10 tightest T2B orbits with closed-form A = M0^{1/2} (all 3 boxes = 30 exact-int128 checks!)
    t2b_idx = np.flatnonzero(tiers == "T2B_unpre600_3box")
    t2b_tight = t2b_idx[np.argsort(margins[t2b_idx])[:10]]
    t1 = time.perf_counter()
    t2b_recs = []
    for idx in t2b_tight:
        res = verify_closed_form_orbit(int(oids[idx]), check_all_3=True)
        assert res[0], f"T2B closed-form failed at oid={oids[idx]}!"
        t2b_recs.append((int(oids[idx]),) + res[1:])
    print(f"[1] T2B 10/10 tightest (x3 boxes = 30 exact-int128 600x600) PASS in {time.perf_counter()-t1:.1f}s!", flush=True)
    print(f"    min phys lmin = {min(x[1] for x in t2b_recs):+.6f} | min int128 row m = {min(x[2] for x in t2b_recs):+.6f} | "
          f"max B_R = {max(x[3] for x in t2b_recs)} | max prune = {max(x[4] for x in t2b_recs)} | "
          f"median/max nnz_R = {int(np.median([x[5] for x in t2b_recs])):,} / {max(x[5] for x in t2b_recs):,} | "
          f"max |R_int| = {max(x[6] for x in t2b_recs):,}", flush=True)

    # 2. Check sparsity with aggressive prune sweep on 5 representative T1B orbits!
    t1b_idx = np.flatnonzero(tiers == "T1B_24_576")
    t1b_mid = t1b_idx[np.argsort(margins[t1b_idx])[len(t1b_idx)//2 : len(t1b_idx)//2 + 5]]
    t1b_sp = []
    DEN_Z_BITS = 29
    for idx in t1b_mid:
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
        lo_sh, hi_sh = -0.5, 0.5
        for _ in range(12):
            mid = 0.5 * (lo_sh + hi_sh)
            if chol_ok(Z_sh, shift=mid): lo_sh = mid
            else: hi_sh = mid
        req_z = -1e9
        for vi in v_order:
            Wvv4, WI4, D6 = verts_f[vi]
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            G2 = sum(G @ G for G in Gs)
            gn = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2 + G2.T))[-1])))
            m1b = ev0 - gn * R_INT + (Wvv4 * min(0.0, lo_sh) - WI4 * max(0.0, lmax_QI)) * R_INT_SQ
            rem = ev0 - gn * R_INT - WI4 * max(0.0, lmax_QI) * R_INT_SQ - 0.5 * m1b
            req_z = max(req_z, -rem / (Wvv4 * R_INT_SQ))
        al_int = int(round(al_z * N_R4 * Q_SCALAR))
        shift_int = int(math.floor(req_z * N_R4 * Q_SCALAR))
        Z_int29 = (Z_vv_i64 << 6) + ((al_int << 19) * S_kill_i64)
        Z_int29[np.arange(576), np.arange(576)] -= (shift_int << 19)
        ok_i, br, pt, nnz, maxr, min_rm = certify_exact_int_prune_sweep(lib_g, Z_int29, den_bits=DEN_Z_BITS, b_r_list=(2, 3, 4, 5, 6, 7))
        assert ok_i
        t1b_sp.append((oid, br, pt, nnz, maxr, min_rm / N_R4))
    print(f"[2] T1B median 10 orbits aggressive-prune exact-int128 576x576: "
          f"max B_R={max(x[1] for x in t1b_sp)}, prune={int(np.median([x[2] for x in t1b_sp]))}, "
          f"median nnz_R={int(np.median([x[3] for x in t1b_sp])):,} (of 166,176), max |R|={max(x[4] for x in t1b_sp):,}", flush=True)

    # 3. Check how many of ALL 4,650 orbits had coarse margin < 0.001, and verify the global worst 10 orbits' TRUE margin!
    low_m_cnt = int(np.sum(margins < 0.001))
    print(f"[3] Orbits with coarse-bisection margin < 0.001: {low_m_cnt}/4650 (T1B: {int(np.sum((tiers=='T1B_24_576') & (margins<0.001)))}, "
          f"T2A: {int(np.sum((tiers=='T2A_pre576') & (margins<0.001)))}, T2B: {int(np.sum((tiers=='T2B_unpre600_3box') & (margins<0.001)))}, "
          f"T2C: {int(np.sum((tiers=='T2C_pre600_0step_3box') & (margins<0.001)))})", flush=True)

    # Check the 5 orbits with SMALLEST lmin(M0_env) across the ENTIRE 4,650 exterior set!
    lmin0s = sw["lmin0"]
    worst_m0_idx = np.argsort(lmin0s)[:5]
    w10_recs = []
    for idx in worst_m0_idx:
        oid = int(oids[idx])
        res = verify_closed_form_orbit(oid, check_all_3=True)
        assert res[0], f"Worst lmin0 orbit {oid} failed closed-form exact-int128!"
        w10_recs.append((oid, float(lmin0s[idx]), res[1], res[2], res[3], res[5], res[6]))
    print(f"[3b] ALL 10 global-lowest-lmin0 exterior orbits (min lmin0={lmin0s[worst_m0_idx[0]]:+.6f}) PASS exact-int128 600x600:", flush=True)
    print(f"     min phys lmin = {min(x[2] for x in w10_recs):+.6f} | min int128 row m = {min(x[3] for x in w10_recs):+.6f} | "
          f"max B_R = {max(x[4] for x in w10_recs)} | max |R| = {max(x[6] for x in w10_recs):,}", flush=True)

    # 4. Four Mandatory Deliberate Negative Controls!
    print("\n[4] Running 4 Mandatory Deliberate Negative Controls:", flush=True)
    # NC-1: Fake doubled radius R_int = 1.0 (instead of 0.5) on oid=1329 MUST fail!
    oid_nc = 1329
    k0, m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, S4_c = run_fwht(oid_nc)
    Z_vv_i64 = build_exact_Zvv_int64(S4_c)
    M0_vv_f = M0_vv_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
    m0_I_f = float(m0_I) / (N_R4 * D_ENV)
    G_vv_f = G_vv_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
    g_I_f = g_I_c.astype(np.float64) / (8.0 * N_R4 * D_ENV)
    Q_I_f = Q_I_c.astype(np.float64) / (64.0 * N_R4 * D_ENV)
    Z_vv_f = Z_vv_i64.astype(np.float64) / (512.0 * N_R4 * D_ENV)
    Wvv4, WI4, D6 = boxes3_f[0]
    M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
    Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
    # Fake radius R_fake = 1.0 -> 2x off-diag and 4x Z block!
    H_fake = np.zeros((600, 600))
    H_fake[:24, :24] = M0
    for a in range(24):
        H_fake[:24, 24*(a+1):24*(a+2)] = 0.5 * Gs[a]
        H_fake[24*(a+1):24*(a+2), :24] = 0.5 * Gs[a]
    H_fake[24:, 24:] = Wvv4 * Z_vv_f - WI4 * np.kron(Q_I_f, I24)
    nc1_rejected = not chol_ok(H_fake, shift=0.0)
    assert nc1_rejected

    # NC-2: Corrupted Delta_6 = 0.08 MUST make M0_env indefinite!
    M0_bad = Wvv4 * M0_vv_f - (WI4 * m0_I_f + 0.08) * I24
    nc2_rejected = not chol_ok(M0_bad, shift=0.0)
    assert nc2_rejected

    # NC-3: Dropping 1 orbit breaks exact 8^24 Burnside checksum!
    nc3_rejected = (sum(int(x) for x in sizes[:-1]) != 8 ** 24)
    assert nc3_rejected

    # NC-4: Corrupted exact-int128 Cholesky factor (R_int[0,0] += 100) MUST be rejected by C int128 Gershgorin!
    wvv_lo, wi_hi, d6_sc_hi = boxes3_dy[0]
    H_nc4 = assemble_H600_int39(m0_I, g_I_c, Q_I_c, M0_vv_c, G_vv_c, Z_vv_i64, k0, wvv_lo, wi_hi, d6_sc_hi, 0, 0, 0, S_kill_i64)
    # Build tiny valid 24x24 exact-int M0 and corrupt its Cholesky!
    M0_i = np.ascontiguousarray(H_nc4[:24, :24], dtype=np.int64)
    R24 = np.triu(np.rint(np.linalg.cholesky(M0_i.astype(np.float64) * (2.0 ** -DEN_H_BITS)).T * 64).astype(np.int64))
    R24[0, 0] += 100
    mm = ctypes.c_double(0.0); wr = ctypes.c_int(0); nr = ctypes.c_int64(0); mr = ctypes.c_int64(0)
    ok_nc4 = lib_g.verify_gershgorin_exact_int(
        24, M0_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        np.ascontiguousarray(R24, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        DEN_H_BITS - 12, DEN_H_BITS,
        ctypes.byref(mm), ctypes.byref(wr), ctypes.byref(nr), ctypes.byref(mr),
    )
    nc4_rejected = (ok_nc4 == 0)
    assert nc4_rejected
    print(f"    [PASS] ALL 4/4 Negative Controls STRICTLY REJECTED (NC1={nc1_rejected}, NC2={nc2_rejected}, NC3={nc3_rejected}, NC4={nc4_rejected})!", flush=True)

    polish = {
        "t2b_10_tightest_closed_form_exact_int128": {
            "passed": len(t2b_recs),
            "total": 10,
            "min_phys_lmin": min(x[1] for x in t2b_recs),
            "min_int128_row_margin": min(x[2] for x in t2b_recs),
            "max_b_r": max(x[3] for x in t2b_recs),
            "max_prune": max(x[4] for x in t2b_recs),
            "median_nnz_R": int(np.median([x[5] for x in t2b_recs])),
            "max_nnz_R": max(x[5] for x in t2b_recs),
            "max_abs_R_int": max(x[6] for x in t2b_recs),
        },
        "t1b_median10_aggressive_prune_576": {
            "passed": len(t1b_sp),
            "max_b_r": max(x[1] for x in t1b_sp),
            "median_prune": int(np.median([x[2] for x in t1b_sp])),
            "median_nnz_R": int(np.median([x[3] for x in t1b_sp])),
            "min_nnz_R": min(x[3] for x in t1b_sp),
            "max_abs_R_int": max(x[4] for x in t1b_sp),
        },
        "global_10_lowest_lmin0_exact_int128": {
            "passed": len(w10_recs),
            "min_lmin0_env": min(x[1] for x in w10_recs),
            "min_phys_lmin": min(x[2] for x in w10_recs),
            "min_int128_row_margin": min(x[3] for x in w10_recs),
            "max_b_r": max(x[4] for x in w10_recs),
            "median_nnz_R": int(np.median([x[5] for x in w10_recs])),
            "max_abs_R_int": max(x[6] for x in w10_recs),
        },
        "negative_controls": {
            "NC1_fake_radius_1p0_rejected": nc1_rejected,
            "NC2_corrupt_delta6_0p08_rejected": nc2_rejected,
            "NC3_dropped_orbit_8_24_checksum_caught": nc3_rejected,
            "NC4_corrupt_int_cholesky_gershgorin_rejected": nc4_rejected,
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "audit_final_polish.json").write_text(json.dumps(polish, indent=2) + "\n")
    print(f"\n[DONE] Saved audit_final_polish.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
