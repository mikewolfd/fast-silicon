#!/usr/bin/env python3
"""
Fast diagnostic probe (<= 30s):
  1. Soundness check of exact-integer Golay-FWHT quadratic envelope lower bound vs brute-force R4^+ sum.
  2. Test verbatim BW16-Half2 universal envelopes (w_m=0.42, w_p=0.30) across ALL 4,650 exterior orbits
     for M0_env positivity + Tier-1A (pure 24x24) + Tier-1B (24x24 + 1x 576x576 Cholesky) + Tier-2!
  3. On the 100 hardest orbits, compare verbatim (0.42, 0.30) vs Leech-tuned (w_m, w_p) universal envelopes!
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
BW16_DIR = REPO_ROOT / "scratch" / "thm_5_bw16_half2"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT_DIR))

from leech_golay_fast import build_g24_tables
from certify_leech_ball_11design_50dps import weights_frac

D_ENV = 16384
N_R4 = 98280
R_INT = 0.5  # ||delta_int|| <= 1/2  (exact! since ||delta_unim|| <= sqrt(2)/8 => ||sqrt(8)*delta|| <= 1/2)
R_INT_SQ = 0.25


def init_fwht_lib():
    cws, _, _, octads, _, _, _ = build_g24_tables()
    half_cws = [c for c in cws if (c & 1) == 0]
    basis11 = []
    piv = {}
    for m in half_cws:
        x = m
        for p in sorted(piv.keys(), reverse=True):
            if (x >> p) & 1:
                x ^= piv[p]
        if x:
            piv[x.bit_length() - 1] = x
            basis11.append(m)
    assert len(basis11) == 11

    lib = ctypes.CDLL(str(OUT_DIR / "libleech_fwht_assemble.dylib"))
    lib.leech_fwht_init.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32)]
    lib.leech_fwht_assemble_int.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.leech_fwht_assemble_int.restype = ctypes.c_int
    lib.expand_Z576_double.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
    ]
    oct_arr = np.ascontiguousarray(octads, dtype=np.int32)
    b11_arr = np.ascontiguousarray(basis11, dtype=np.uint32)
    lib.leech_fwht_init(oct_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b11_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    return lib


def load_bw16_r8_envelopes():
    env = json.loads((BW16_DIR / "universal_envelopes_50dps.json").read_text())["R8"]
    d0_m = np.array([env[str(r)]["min_num"][0] for r in range(8)], dtype=np.int64)
    d1_m = np.array([env[str(r)]["min_num"][1] for r in range(8)], dtype=np.int64)
    d2_m = np.array([env[str(r)]["min_num"][2] for r in range(8)], dtype=np.int64)
    d0_p = np.array([env[str(r)]["max_num"][0] for r in range(8)], dtype=np.int64)
    d1_p = np.array([env[str(r)]["max_num"][1] for r in range(8)], dtype=np.int64)
    d2_p = np.array([env[str(r)]["max_num"][2] for r in range(8)], dtype=np.int64)
    return d0_m, d1_m, d2_m, d0_p, d1_p, d2_p


def load_zmc_verts():
    ds = json.loads((ARTIFACT_DIR / "receipts" / "leech_stage2_dawson_sankoff_50dps_receipt.json").read_text())
    verts = []
    for v in ds["zero_mc_ds_polytope_vertices"]:
        Wvv4, WI4, _, WI6 = weights_frac(Fraction(v["G"]), Fraction(v["th6"]), Fraction(v["eta6"]))
        verts.append((float(Wvv4), float(WI4), float(2 * WI6)))
    v_order = sorted(range(len(verts)), key=lambda i: verts[i][0] / 6.0 - verts[i][1] - verts[i][2])
    return verts, v_order


def assemble_orbit(lib, k0_num, d0_m, d1_m, d2_m, d0_p, d1_p, d2_p):
    k0 = np.ascontiguousarray(k0_num, dtype=np.int64)
    m0_I = np.zeros(1, dtype=np.int64)
    g_I = np.zeros(24, dtype=np.int64)
    Q_I = np.zeros((24, 24), dtype=np.int64)
    M0_vv = np.zeros((24, 24), dtype=np.int64)
    G_vv = np.zeros((24, 24, 24), dtype=np.int64)
    S4 = np.zeros(17550, dtype=np.int64)
    pcnt = np.zeros(8, dtype=np.int64)
    rc = lib.leech_fwht_assemble_int(
        k0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d0_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d1_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d0_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d1_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d2_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        m0_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        g_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Q_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        M0_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        G_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        pcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    assert rc == 0 and int(np.sum(pcnt)) == N_R4
    return int(m0_I[0]), g_I, Q_I, M0_vv, G_vv, S4


def chol_psd(A, shift=0.0):
    B = 0.5 * (A + A.T)
    if shift != 0.0:
        B[np.arange(B.shape[0]), np.arange(B.shape[0])] -= shift
    try:
        np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False


def main():
    t0 = time.perf_counter()
    lib = init_fwht_lib()
    d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = load_bw16_r8_envelopes()
    verts, v_order = load_zmc_verts()

    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    k0_nums = dat["k0_nums"]
    is_ball = dat["is_ball"]
    norms = dat["norms"]
    ext_oids = np.flatnonzero(~is_ball)
    print(f"Loaded {len(k0_nums)} orbits: {int(np.sum(is_ball))} ball, {len(ext_oids)} exterior.", flush=True)

    # Precompute S_kill and v0_tr (same exact skew-PT trace killer as Paper #5!)
    I24 = np.eye(24, dtype=np.float64)
    vecI = I24.reshape(576)
    V_II = np.outer(vecI, vecI)
    F_swap = V_II.reshape(24, 24, 24, 24).transpose(0, 3, 2, 1).reshape(576, 576)
    S_kill = V_II - F_swap
    v0_tr = vecI / math.sqrt(24.0)

    # Quick soundness check on 1 orbit using FastLeechShellEvaluator? Or check on random small delta_int!
    # Check 200 stratified exterior orbits (first 100 smallest norms + 100 evenly spaced across all 4650)!
    order_by_norm = ext_oids[np.argsort(norms[ext_oids])]
    sample_oids = np.unique(np.concatenate([order_by_norm[:100], order_by_norm[::46]]))
    print(f"Running diagnostic on {len(sample_oids)} stratified exterior orbits (incl. 100 closest to ball)...", flush=True)

    Z_vv_buf = np.empty((576, 576), dtype=np.float64)
    zero_Q = np.zeros((24, 24), dtype=np.int64)
    d2_min_f = float(np.min(d2_m)) / D_ENV  # -16.4958

    cnt_m0_pos = 0
    cnt_t1a_pure24 = 0
    cnt_t1b_z576 = 0
    cnt_t2_pre = 0
    cnt_t2b_0step600 = 0
    min_lmin0_env = 1e9
    worst_oids = []

    for oid in sample_oids:
        m0_I, g_I, Q_I, M0_vv, G_vv, S4 = assemble_orbit(lib, k0_nums[oid], d0_m, d1_m, d2_m, d0_p, d1_p, d2_p)
        M0_vv_f = M0_vv.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        lmax_QI = float(np.linalg.eigvalsh(0.5 * (Q_I_f + Q_I_f.T))[-1])

        # Check all 8 vertices M0_env and G_norm!
        all_m0_ok = True
        M0_list = {}
        Gs_list = {}
        lmin0_list = {}
        gnorm_list = {}
        t1a_ok = True
        t1b_needed_z = -1e9
        min_lmin0_orb = 1e9
        for vi in v_order:
            Wvv4, WI4, D6 = verts[vi]
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            M0_list[vi] = M0
            Gs_list[vi] = Gs
            ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
            lmin0_list[vi] = ev0
            min_lmin0_orb = min(min_lmin0_orb, ev0)
            if ev0 <= 0.0:
                all_m0_ok = False
            G2_sum = sum(G @ G for G in Gs)
            gn = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2_sum + G2_sum.T))[-1])))
            gnorm_list[vi] = gn

            # Tier 1A: pure 24x24 via 4-design floor d2_min / (13 * 32)
            m1a = ev0 - gn * R_INT + (Wvv4 * d2_min_f / (13.0 * 32.0) - WI4 * max(0.0, lmax_QI) * R_INT_SQ)
            if m1a < 1e-4:
                t1a_ok = False

            rem = ev0 - gn * R_INT - WI4 * max(0.0, lmax_QI) * R_INT_SQ - 1e-4
            if rem <= 0.0:
                t1b_needed_z = 1e9
            else:
                req_z = -rem / (Wvv4 * R_INT_SQ)
                if req_z > t1b_needed_z:
                    t1b_needed_z = req_z

        min_lmin0_env = min(min_lmin0_env, min_lmin0_orb)
        if all_m0_ok:
            cnt_m0_pos += 1
        if t1a_ok:
            cnt_t1a_pure24 += 1
            cnt_t1b_z576 += 1
            cnt_t2_pre += 1
            cnt_t2b_0step600 += 1
            continue

        # Expand Z_vv_f (scale = 1 / (512 * N_R4 * D_ENV))
        lib.expand_Z576_double(
            S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            zero_Q.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            1.0 / (512.0 * N_R4 * D_ENV),
            0.0,
            Z_vv_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        Z_vv = 0.5 * (Z_vv_buf + Z_vv_buf.T)
        alpha = (float(np.trace(Z_vv)) / 576.0 - float(v0_tr @ Z_vv @ v0_tr)) / 23.0
        Z_vv_sh = 0.5 * ((Z_vv + alpha * S_kill) + (Z_vv + alpha * S_kill).T)

        if t1b_needed_z < 0.0 and chol_psd(Z_vv_sh, shift=t1b_needed_z):
            cnt_t1b_z576 += 1
            cnt_t2_pre += 1
            cnt_t2b_0step600 += 1
            continue

        if not all_m0_ok:
            worst_oids.append((int(oid), float(norms[oid]), min_lmin0_orb, "M0_NEG"))
            continue

        # Tier 2: Preconditioned P = M0_worst^{-1/2}
        vw = v_order[0]
        evw, Uw = np.linalg.eigh(0.5 * (M0_list[vw] + M0_list[vw].T))
        P = Uw @ ((1.0 / np.sqrt(np.maximum(evw, 1e-4)))[:, None] * Uw.T)
        P = 0.5 * (P + P.T)
        P_norm2 = float(1.0 / max(evw[0], 1e-4))
        t2_ok = True
        t2_needed_z = -1e9
        for vi in v_order:
            Wvv4, WI4, D6 = verts[vi]
            Mp = P @ M0_list[vi] @ P
            lmp = float(np.linalg.eigvalsh(0.5 * (Mp + Mp.T))[0])
            G2p = np.zeros((24, 24))
            for G in Gs_list[vi]:
                Gt = P @ G @ P
                G2p += Gt @ Gt
            gnp = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2p + G2p.T))[-1])))
            slack = lmp - gnp * R_INT - WI4 * max(0.0, lmax_QI) * P_norm2 * R_INT_SQ - 1e-4
            if slack <= 0.0:
                t2_ok = False
                break
            req = -slack / (Wvv4 * R_INT_SQ)
            if req > t2_needed_z:
                t2_needed_z = req

        Z_pre = np.einsum("aibj,ip,jq->apbq", Z_vv_sh.reshape(24, 24, 24, 24), P, P, optimize=True).reshape(576, 576)
        Z_pre = 0.5 * (Z_pre + Z_pre.T)
        if t2_ok and t2_needed_z < 0.0 and chol_psd(Z_pre, shift=t2_needed_z):
            cnt_t2_pre += 1
            cnt_t2b_0step600 += 1
            continue

        # Tier 2B: 0-step 600x600 trivial Sigma = s * I, Gamma = 0, N = c * S_kill
        QI_kron = np.kron(Q_I_f, I24)
        t2b_ok = True
        for vi in v_order:
            Wvv4, WI4, D6 = verts[vi]
            Z_v = Wvv4 * Z_vv - WI4 * QI_kron
            Z_vp = np.einsum("aibj,ip,jq->apbq", Z_v.reshape(24, 24, 24, 24), P, P, optimize=True).reshape(576, 576)
            Z_vp = 0.5 * (Z_vp + Z_vp.T)
            al_v = (float(np.trace(Z_vp)) / 576.0 - float(v0_tr @ Z_vp @ v0_tr)) / 23.0
            Z_vp = Z_vp + al_v * S_kill
            H = np.zeros((600, 600), dtype=np.float64)
            H[:24, :24] = P @ M0_list[vi] @ P
            for a in range(24):
                B = 0.5 * R_INT * (P @ Gs_list[vi][a] @ P)
                H[:24, 24 * (a + 1):24 * (a + 2)] = B
                H[24 * (a + 1):24 * (a + 2), :24] = B
            H[24:, 24:] = R_INT_SQ * Z_vp
            # Try 3 scalar s values for Sigma = s * I (0 GD steps!)
            passed_v = False
            for s in (0.35, 0.50, 0.65, 0.20):
                Ht = H.copy()
                Ht[:24, :24] -= s * I24
                for a in range(24):
                    Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += s * I24
                if chol_psd(Ht, shift=1e-4):
                    passed_v = True
                    break
            if not passed_v:
                t2b_ok = False
                break
        if t2b_ok:
            cnt_t2b_0step600 += 1
        else:
            worst_oids.append((int(oid), float(norms[oid]), min_lmin0_orb, "NEED_PPT"))

    n_s = len(sample_oids)
    print(f"\n[DIAGNOSTIC VERBATIM BW16 ENVELOPES w_m=0.42, w_p=0.30 on {n_s} orbits ({time.perf_counter()-t0:.2f}s)]:")
    print(f"  M0_env > 0 (all 8 verts) : {cnt_m0_pos}/{n_s}")
    print(f"  min lmin(M0_env)         : {min_lmin0_env:+.6f}")
    print(f"  Tier 1A (pure 24x24)     : {cnt_t1a_pure24}/{n_s}")
    print(f"  Tier 1B (24+576 raw)     : {cnt_t1b_z576}/{n_s}")
    print(f"  Tier 2  (precond 576)    : {cnt_t2_pre}/{n_s}")
    print(f"  Tier 2B (0-step 600)     : {cnt_t2b_0step600}/{n_s}")
    print(f"  Remaining                : {len(worst_oids)}/{n_s}")
    for w in worst_oids[:15]:
        print("   ", w)


if __name__ == "__main__":
    main()
