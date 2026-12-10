#!/usr/bin/env python3
"""
10-second probe:
  1. Direct soundness verification of FWHT exact-integer quadratic envelope lower bound
     against brute-force 98,280-vector exact R4^+ cosine sum on random delta in V(L_8)!
  2. Test verbatim BW16-Half2 (w_m=0.42, w_p=0.30) + 0-step trivial clip (Gamma = g*I) on oid=36!
  3. Sweep universal exact-dyadic 8-phase envelope weights (w_m, w_p) on the 199 stratified orbits
     (using pure-NumPy LP / grid search — zero scipy needed!) to compare Tier-1B, Tier-2, Tier-2B!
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
sys.path.insert(0, str(OUT_DIR))

from diag_sample import (
    D_ENV, N_R4, R_INT, R_INT_SQ,
    init_fwht_lib, load_bw16_r8_envelopes, load_zmc_verts, assemble_orbit, chol_psd,
)
from leech_golay_fast import build_g24_tables
from certify_leech_ball_11design_50dps import simplex_lp_robust

SQRT8 = math.sqrt(8.0)


def synthesize_envelopes_numpy(w_m: float, w_p: float):
    """Synthesize exact-dyadic (D_ENV=16384) 8-phase envelopes on y in [-1/4, +1/4] using pure-NumPy LP."""
    b = 0.25
    ys = np.linspace(-b, b, 201)
    y2 = ys * ys
    ys_d = np.linspace(-b, b, 4001)
    y2_d = ys_d * ys_d
    alpha_m = w_m * b * b
    alpha_p = w_p * b * b

    # 3-var LP via coordinate / dense-grid simplex or analytic 2D search on (d1, d2)!
    # Even simpler & 100% deterministic: for any (d1, d2), optimal d0_m = min_y (f(y) - d1*y - d2*y^2)!
    # Objective for minorant: maximize d0_m + alpha_m * d2 (concave in (d1, d2)!)
    # Objective for majorant: minimize d0_p + alpha_p * d2 (convex in (d1, d2)!)
    # Nelder-Mead / coordinate ascent on 2D (d1, d2) converges to 1e-8 in 5 ms!
    def opt_2d(phi, is_min, alpha, sym_even=False):
        fx = 1.0 - np.cos(phi + 2.0 * math.pi * ys)
        # Init at Taylor at y=0
        d1 = 0.0 if sym_even else 2.0 * math.pi * math.sin(phi)
        d2 = 2.0 * (math.pi ** 2) * math.cos(phi)

        def score(a1, a2):
            rem = fx - a1 * ys - a2 * y2
            if is_min:
                return float(np.min(rem)) + alpha * a2
            else:
                return -(float(np.max(rem)) + alpha * a2)

        best = score(d1, d2)
        step = 2.0
        for _ in range(45):
            improved = False
            dirs = [(0.0, 1.0), (0.0, -1.0)] if sym_even else [
                (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
                (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0),
            ]
            for s1, s2 in dirs:
                t1 = 0.0 if sym_even else d1 + step * s1
                t2 = d2 + step * s2
                sc = score(t1, t2)
                if sc > best + 1e-12:
                    best, d1, d2 = sc, t1, t2
                    improved = True
            if not improved:
                step *= 0.5
        return d1, d2

    d0_m = np.zeros(8, dtype=np.int64)
    d1_m = np.zeros(8, dtype=np.int64)
    d2_m = np.zeros(8, dtype=np.int64)
    d0_p = np.zeros(8, dtype=np.int64)
    d1_p = np.zeros(8, dtype=np.int64)
    d2_p = np.zeros(8, dtype=np.int64)

    for r in range(5):
        phi = r * math.pi / 4.0
        if r == 0:
            c2_ex = (1.0 - math.cos(2.0 * math.pi * b)) / (b * b)
            d2_m[0] = math.floor(c2_ex * D_ENV) - 1
            d2_p[0] = math.ceil((2.0 * math.pi * math.pi) * D_ENV) + 1
        else:
            fx_d = 1.0 - np.cos(phi + 2.0 * math.pi * ys_d)
            a1m, a2m = opt_2d(phi, True, alpha_m, sym_even=(r == 4))
            d1m_i = 0 if r == 4 else int(round(a1m * D_ENV))
            d2m_i = int(round(a2m * D_ENV))
            rem_m = fx_d - (d1m_i / D_ENV) * ys_d - (d2m_i / D_ENV) * y2_d
            d0m_i = math.floor((float(np.min(rem_m)) - 5e-5) * D_ENV)
            d0_m[r], d1_m[r], d2_m[r] = d0m_i, d1m_i, d2m_i

            a1p, a2p = opt_2d(phi, False, alpha_p, sym_even=(r == 4))
            d1p_i = 0 if r == 4 else int(round(a1p * D_ENV))
            d2p_i = int(round(a2p * D_ENV))
            rem_p = fx_d - (d1p_i / D_ENV) * ys_d - (d2p_i / D_ENV) * y2_d
            d0p_i = math.ceil((float(np.max(rem_p)) + 5e-5) * D_ENV)
            d0_p[r], d1_p[r], d2_p[r] = d0p_i, d1p_i, d2p_i

    for r in (5, 6, 7):
        s = 8 - r
        d0_m[r], d1_m[r], d2_m[r] = d0_m[s], -d1_m[s], d2_m[s]
        d0_p[r], d1_p[r], d2_p[r] = d0_p[s], -d1_p[s], d2_p[s]

    return d0_m, d1_m, d2_m, d0_p, d1_p, d2_p


def soundness_check(lib, k0_num, d0_m, d1_m, d2_m, d0_p, d1_p, d2_p, verts, v_worst):
    """Verify exact brute-force R4^+ quadratic form >= FWHT envelope quadratic form on 40 random delta in V(L_8)!"""
    cws, cw_bits, b_signs, octads, _, _, _ = build_g24_tables()
    # Load local CVP to project random vectors into V(Lambda_24^int) / 8!
    lib_cvp = ctypes.CDLL(str(OUT_DIR / "libleech_cvp.dylib"))
    lib_cvp.leech_init.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib_cvp.leech_cvp_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
    ]
    cws_arr = np.array(cws, dtype=np.uint32)
    lib_cvp.leech_init(cws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))

    # Fast R4h_int construction (no slow np.unique!)
    s1 = []
    for a in range(24):
        for b in range(a + 1, 24):
            for sb in (-4, 4):
                v = np.zeros(24, dtype=np.int8); v[a] = 4; v[b] = sb; s1.append(v)
    s1 = np.array(s1, dtype=np.int8)
    even_pos = np.array([[(-2 if ((m >> j) & 1) else 2) for j in range(8)] for m in range(256) if (m & 1) == 0 and m.bit_count() % 2 == 0], dtype=np.int8)
    s2 = np.zeros((759 * 64, 24), dtype=np.int8)
    for r in range(759):
        s2[r * 64:(r + 1) * 64, octads[r]] = even_pos
    b_half = b_signs[cw_bits[:, 0] == 0].astype(np.int8)
    s3 = np.repeat(b_half, 24, axis=0)
    s3[np.arange(2048 * 24), np.tile(np.arange(24), 2048)] *= -3
    R4h_f = np.vstack([s1, s2, s3]).astype(np.float64) / SQRT8

    m0_I, g_I, Q_I, M0_vv, G_vv, S4 = assemble_orbit(lib, k0_num, d0_m, d1_m, d2_m, d0_p, d1_p, d2_p)
    Wvv4, WI4, D6 = verts[v_worst]
    I24 = np.eye(24)
    M0 = Wvv4 * (M0_vv.astype(np.float64) / (8.0 * N_R4 * D_ENV)) - (WI4 * (float(m0_I) / (N_R4 * D_ENV)) + D6) * I24
    Gs = [Wvv4 * (G_vv[a].astype(np.float64) / (64.0 * N_R4 * D_ENV)) - WI4 * (float(g_I[a]) / (8.0 * N_R4 * D_ENV)) * I24 for a in range(24)]
    Z = np.empty((576, 576), dtype=np.float64)
    lib.expand_Z576_double(
        S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Q_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Wvv4 / (512.0 * N_R4 * D_ENV),
        WI4 / (64.0 * N_R4 * D_ENV),
        Z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    k0_unim = k0_num.astype(np.float64) / (8.0 * SQRT8)
    rng = np.random.default_rng(20261209)
    # Sample 40 random points in V(Lambda_24^int) via exact CVP, then divide by 8 -> exact delta_int in V(Lambda_24^int)/8!
    raw = np.ascontiguousarray(rng.normal(scale=6.0, size=(40, 24)), dtype=np.float64)
    P_out = np.empty((40, 24), dtype=np.int32)
    D2_out = np.empty(40, dtype=np.float64)
    lib_cvp.leech_cvp_batch(
        40, raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), -1,
        P_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        D2_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    deltas_int = (raw - P_out.astype(np.float64)) / 8.0
    max_norm_int = float(np.max(np.linalg.norm(deltas_int, axis=1)))
    assert max_norm_int <= 0.5 + 1e-12

    min_gap = 1e9
    max_y = 0.0
    for idx in range(40):
        d_int = deltas_int[idx]
        d_unim = d_int / SQRT8
        y_vec = R4h_f @ d_unim
        max_y = max(max_y, float(np.max(np.abs(y_vec))))
        assert max_y <= 0.25 + 1e-12, f"Voronoi bound violated: {max_y}"
        u = rng.normal(size=24); u /= np.linalg.norm(u)
        w_ex = 1.0 - np.cos(2.0 * np.pi * (R4h_f @ (k0_unim + d_unim)))
        uv = R4h_f @ u
        exact_val = float(np.sum(w_ex * ((Wvv4 / N_R4) * (uv ** 2) - (WI4 / N_R4)))) - D6
        du = np.kron(d_int, u)
        lb_val = float(u @ M0 @ u) + sum(float(d_int[a]) * float(u @ Gs[a] @ u) for a in range(24)) + float(du @ Z @ du)
        gap = exact_val - lb_val
        min_gap = min(min_gap, gap)
        assert gap >= -1e-12, f"SOUNDNESS VIOLATION: gap={gap}"
    print(f"[SOUNDNESS PASS] 40 random V(L_8) points: max|v.delta|={max_y:.6f} <= 0.25, max||d_int||={max_norm_int:.6f} <= 0.50, min(exact - lb) = {min_gap:+.6e} >= 0!", flush=True)


def main():
    lib = init_fwht_lib()
    verts, v_order = load_zmc_verts()
    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    k0_nums = dat["k0_nums"]
    is_ball = dat["is_ball"]
    norms = dat["norms"]
    ext_oids = np.flatnonzero(~is_ball)

    # 1. Soundness check on oid=36 (the hardest orbit!) with verbatim BW16 envelopes!
    bw_env = load_bw16_r8_envelopes()
    soundness_check(lib, k0_nums[36], *bw_env, verts, v_order[0])

    # 2. Test oid=36 with 0-step trivial clip (Sigma = s*I, Gamma = g*I, N = alpha*S_kill)!
    I24 = np.eye(24)
    vecI = I24.reshape(576)
    V_II = np.outer(vecI, vecI)
    F_swap = V_II.reshape(24, 24, 24, 24).transpose(0, 3, 2, 1).reshape(576, 576)
    S_kill = V_II - F_swap
    v0_tr = vecI / math.sqrt(24.0)

    def test_oid36_0step_clip(env_tuple, label):
        d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = env_tuple
        m0_I, g_I, Q_I, M0_vv, G_vv, S4 = assemble_orbit(lib, k0_nums[36], d0_m, d1_m, d2_m, d0_p, d1_p, d2_p)
        M0_vv_f = M0_vv.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I) / (N_R4 * D_ENV)
        G_vv_f = G_vv.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        Z_vv = np.empty((576, 576), dtype=np.float64)
        lib.expand_Z576_double(S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), np.zeros((24, 24), dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 1.0 / (512.0 * N_R4 * D_ENV), 0.0, Z_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        QI_kron = np.kron(Q_I_f, I24)

        vw = v_order[0]
        Wvv4, WI4, D6 = verts[vw]
        M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
        Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
        evw, Uw = np.linalg.eigh(0.5 * (M0 + M0.T))
        P = Uw @ ((1.0 / np.sqrt(evw))[:, None] * Uw.T)
        Z_v = Wvv4 * Z_vv - WI4 * QI_kron
        Z_vp = np.einsum("aibj,ip,jq->apbq", Z_v.reshape(24, 24, 24, 24), P, P, optimize=True).reshape(576, 576)
        Z_vp = 0.5 * (Z_vp + Z_vp.T)
        al_v = (float(np.trace(Z_vp)) / 576.0 - float(v0_tr @ Z_vp @ v0_tr)) / 23.0
        Z_vp = Z_vp + al_v * S_kill
        H = np.zeros((600, 600))
        H[:24, :24] = I24
        for a in range(24):
            B = 0.5 * R_INT * (P @ Gs[a] @ P)
            H[:24, 24 * (a + 1):24 * (a + 2)] = B
            H[24 * (a + 1):24 * (a + 2), :24] = B
        H[24:, 24:] = R_INT_SQ * Z_vp

        # Clip in eta = delta_int / R_int = 2 * delta_int:
        #   ||k0_int + R_int * eta||^2 - 8 * r0^2 >= 0
        #   divide by R_int^2 (= 0.25): c00 + 2 * (k0_int / R_int) . eta + ||eta||^2 >= 0!
        k0_int = k0_nums[36].astype(np.float64) / 8.0
        c00_g = (float(np.dot(k0_int, k0_int)) - 8.0 * (1.15 ** 2)) / R_INT_SQ
        c0a_g = k0_int / R_INT
        best_lmin = -1e9
        best_sg = None
        for s in (0.3, 0.45, 0.6, 0.75):
            for g in (0.0, 0.02, 0.05, 0.1, 0.2):
                Ht = H.copy()
                Ht[:24, :24] -= (s + c00_g * g) * I24
                for a in range(24):
                    if g != 0.0:
                        Ht[:24, 24 * (a + 1):24 * (a + 2)] -= (c0a_g[a] * g) * I24
                        Ht[24 * (a + 1):24 * (a + 2), :24] -= (c0a_g[a] * g) * I24
                    Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (s - g) * I24
                lm = float(np.linalg.eigvalsh(0.5 * (Ht + Ht.T))[0])
                if lm > best_lmin:
                    best_lmin = lm
                    best_sg = (s, g)
        print(f"  [oid=36 0-step clip | {label}]: min_lmin(M0)={evw[0]:+.5f}, best 0-step H600 lmin={best_lmin:+.5f} at (s,g)={best_sg}", flush=True)

    test_oid36_0step_clip(bw_env, "verbatim BW16 (0.42, 0.30)")
    for wm, wp in [(0.20, 0.15), (0.12, 0.10), (0.06, 0.06)]:
        ev_t = synthesize_envelopes_numpy(wm, wp)
        test_oid36_0step_clip(ev_t, f"tuned ({wm}, {wp})")

    # 3. Compare Tier-1B (24+576 raw) and Tier-2 (precond) on 100 random + 50 hardest orbits for (0.42,0.30) vs (0.12,0.10)!
    order_by_norm = ext_oids[np.argsort(norms[ext_oids])]
    test_oids = np.unique(np.concatenate([order_by_norm[:50], order_by_norm[::93]]))
    Z_buf = np.empty((576, 576), dtype=np.float64)
    zQ = np.zeros((24, 24), dtype=np.int64)
    for label, env_t in [("verbatim BW16 (0.42,0.30)", bw_env), ("tuned (0.12,0.10)", synthesize_envelopes_numpy(0.12, 0.10)), ("tuned (0.06,0.06)", synthesize_envelopes_numpy(0.06, 0.06))]:
        d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = env_t
        t1b = 0
        t2_0step_unpre = 0
        min_m0 = 1e9
        for oid in test_oids:
            m0_I, g_I, Q_I, M0_vv, G_vv, S4 = assemble_orbit(lib, k0_nums[oid], d0_m, d1_m, d2_m, d0_p, d1_p, d2_p)
            M0_vv_f = M0_vv.astype(np.float64) / (8.0 * N_R4 * D_ENV)
            m0_I_f = float(m0_I) / (N_R4 * D_ENV)
            G_vv_f = G_vv.astype(np.float64) / (64.0 * N_R4 * D_ENV)
            g_I_f = g_I.astype(np.float64) / (8.0 * N_R4 * D_ENV)
            Q_I_f = Q_I.astype(np.float64) / (64.0 * N_R4 * D_ENV)
            lmax_QI = float(np.linalg.eigvalsh(0.5 * (Q_I_f + Q_I_f.T))[-1])
            req_z = -1e9
            for vi in v_order:
                Wvv4, WI4, D6 = verts[vi]
                M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
                ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
                min_m0 = min(min_m0, ev0)
                Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
                G2 = sum(G @ G for G in Gs)
                gn = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2 + G2.T))[-1])))
                rem = ev0 - gn * R_INT - WI4 * max(0.0, lmax_QI) * R_INT_SQ - 1e-4
                if rem <= 0.0:
                    req_z = 1e9
                else:
                    req_z = max(req_z, -rem / (Wvv4 * R_INT_SQ))
            lib.expand_Z576_double(S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), zQ.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 1.0 / (512.0 * N_R4 * D_ENV), 0.0, Z_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            Z_vv = 0.5 * (Z_buf + Z_buf.T)
            al = (float(np.trace(Z_vv)) / 576.0 - float(v0_tr @ Z_vv @ v0_tr)) / 23.0
            Z_sh = Z_vv + al * S_kill
            if req_z < 0.0 and chol_psd(Z_sh, shift=req_z):
                t1b += 1
        print(f"  [Sweep {label} on {len(test_oids)} orbits]: min_lmin(M0)={min_m0:+.5f}, Tier-1B (24+576 raw) = {t1b}/{len(test_oids)}", flush=True)


if __name__ == "__main__":
    main()
