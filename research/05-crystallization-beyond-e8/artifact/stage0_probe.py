#!/usr/bin/env python3
"""
Stage 0 Probe for 24D Leech Lattice Exterior Certification:
Unconditional 24D Leech Lattice Lambda_24 R_4-Only Exterior Certification.

Measures:
  1. Exact R_6 negative floor Delta_6 = 2 * W_{I,6} = (8/23) * eta_6 across:
       - Exact-CVP +/- 5 sigma box (8 vertices)
       - Zero-MC polytope (8 vertices, unconstrained theta_6 in [0,1])
       - Zero-MC geometric upper bound check on theta_6 via F_{v_6} geometry
  2. Benchmark r_cert(k_0) on 10 representative exterior points across 4 methods:
       - M1: Crude global H_max(R_4) + ||grad M(k_0)||
       - M2a: Exact local 2nd-order Taylor (M0, Gs, exact local Hessian H_loc(k_0)) +
              Spherical-Design 3rd-order remainder (both raw & 600x600 S-proc + Skew-PT)
       - M2b: Exact per-vector R_4^+ quadratic bounds Z_pre (un-lifted)
       - M3: Joint 600x600 S-Procedure + Exterior-Ball Clipping + Skew-PT Lift!
  3. Wall-clock timing of Z_pre assembly (98,280 R_4^+ vectors) and 600x600 eigh on 1 CPU core.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import math
import json
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

WWII_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WWII_DIR))

from leech_golay_fast import build_g24_tables, FastLeechShellEvaluator
from certify_leech_ball_11design_50dps import (
    weights_frac,
    exact_zero_mc_polytope_vertices,
    exact_cvp_box_vertices,
    M_pure_frac,
    M_mix_frac,
)
from measure_facets_and_oracle import load_leech_cvp, build_leech_hnf_basis

SQRT8 = math.sqrt(8.0)


def enumerate_r4_half_unim():
    """Enumerate exact 98,280 half-shell vectors R_4^+ in unimodular coords (||v||^2 = 4)."""
    cws, cw_bits, b_signs, octads, dodecads, _, _ = build_g24_tables()
    vecs = []

    # Shape 1: (4^2, 0^22): 1,104 total -> 552 half (first nonzero coord > 0)
    for a in range(24):
        for b in range(a + 1, 24):
            for sb in (-4, 4):
                v = np.zeros(24, dtype=np.int8)
                v[a] = 4
                v[b] = sb
                vecs.append(v)
    s1 = np.array(vecs, dtype=np.int8)
    assert s1.shape == (552, 24)

    # Shape 2: (2^8, 0^16): 97,152 total -> 48,576 half (first nonzero coord == +2)
    even_pos = []
    for mask in range(128):  # bit 0 fixed to 0 (+2), bits 1..6 free, bit 7 set for even parity
        m = mask << 1  # bits 1..7, bit 0 is 0
        # Wait: enumerate 7 bits for positions 1..7 with even parity
        pass
    even_pos = []
    for mask in range(256):
        if (mask & 1) == 0 and mask.bit_count() % 2 == 0:
            even_pos.append([(-2 if ((mask >> j) & 1) else 2) for j in range(8)])
    even_pos = np.array(even_pos, dtype=np.int8)
    assert even_pos.shape == (64, 8)
    s2 = np.zeros((759 * 64, 24), dtype=np.int8)
    for r in range(759):
        s2[r * 64:(r + 1) * 64, octads[r]] = even_pos
    assert s2.shape == (48576, 24)

    # Shape 3: (3^1, 1^23): 98,304 total -> 49,152 half!
    # Wait: codeword c and ~c (since 1^24 in G_24) give opposite b_signs!
    # Keeping codewords with bit 0 == 0 gives exactly 2,048 codewords (1/2 of 4,096) with NO antipodal pairs!
    half_mask = (cw_bits[:, 0] == 0)
    assert int(np.sum(half_mask)) == 2048
    b_half = b_signs[half_mask].astype(np.int8)  # (2048, 24)
    s3 = np.repeat(b_half, 24, axis=0)
    idx_p = np.tile(np.arange(24), 2048)
    s3[np.arange(2048 * 24), idx_p] *= -3
    assert s3.shape == (49152, 24)

    R4h_int = np.vstack([s1, s2, s3])
    assert R4h_int.shape == (98280, 24)
    assert np.all(np.sum(R4h_int.astype(np.int32) ** 2, axis=1) == 32)

    # Sanity verify zero antipodal collisions: check sum_{v in R4h} v v^T == 16380 * 8 * I_24
    # and check first-nonzero-positive or set uniqueness
    G_chk = R4h_int.astype(np.float64).T @ R4h_int.astype(np.float64)
    assert np.allclose(G_chk, (98280 * 32 / 24) * np.eye(24), atol=1e-6)
    # Check distinctness of pairs {v, -v} by checking normalized canonical sign
    canon = R4h_int.copy()
    for i in range(len(canon)):
        nz = np.nonzero(canon[i])[0][0]
        if canon[i, nz] < 0:
            canon[i] = -canon[i]
    # Fast hash check
    uniq_rows = np.unique(canon, axis=0)
    assert len(uniq_rows) == 98280, f"Duplicate/antipodal vectors in R4h: {len(uniq_rows)}"
    return R4h_int.astype(np.float64) / SQRT8, R4h_int


def tighter_quad_bounds_rigorous(t0, rad, n_grid=41):
    c0 = np.cos(2.0 * np.pi * t0)
    s0 = np.sin(2.0 * np.pi * t0)
    X = 2.0 * np.pi * rad
    us = np.linspace(-1.0, 1.0, n_grid)
    du = 1.0 / (n_grid - 1)  # half-step = 2 / (2*(n_grid-1)) = 1/(n_grid-1)
    xu = X * us[None, :]  # (N, n_grid)
    small = np.abs(xu) < 1e-6
    x_safe = np.where(small, 1.0, xu)
    ev = np.where(small, 1.0 - (xu ** 2) / 12.0, 2.0 * (1.0 - np.cos(x_safe)) / (x_safe ** 2))
    od = np.where(small, xu / 3.0 - (xu ** 3) / 60.0, 2.0 * (x_safe - np.sin(x_safe)) / (x_safe ** 2))
    vals = c0[:, None] * ev + s0[:, None] * od
    cushion = du * 0.35 * X
    aL = 4.0 * (math.pi ** 2) * (np.min(vals, axis=1) - cushion)
    aU = 4.0 * (math.pi ** 2) * (np.max(vals, axis=1) + cushion)
    return aL, aU


def partial_transpose_600(M):
    return M.reshape(25, 24, 25, 24).transpose(0, 3, 2, 1).reshape(600, 600)


def proj_skew_pt_600(M):
    Ms = 0.5 * (M + M.T)
    return 0.5 * (Ms - partial_transpose_600(Ms))


def certify_joint_600_clipped(M0, Gs, Z_pre, r, k0=None, r0_clip=None, n_steps=50, early_stop=0.005):
    ev0, U0 = np.linalg.eigh(M0)
    if ev0[0] <= 0.0:
        return float(ev0[0]), 0
    inv_sqrt = U0 @ np.diag(1.0 / np.sqrt(ev0)) @ U0.T
    Gts = [inv_sqrt @ G @ inv_sqrt for G in Gs]

    H_base = np.zeros((600, 600), dtype=np.float64)
    H_base[:24, :24] = np.eye(24)
    for a in range(24):
        H_base[:24, 24 * (a + 1):24 * (a + 2)] = 0.5 * r * Gts[a]
        H_base[24 * (a + 1):24 * (a + 2), :24] = 0.5 * r * Gts[a]
    H_base[24:, 24:] = 0.5 * (r ** 2) * Z_pre

    use_clip = (k0 is not None) and (r0_clip is not None) and (float(np.linalg.norm(k0)) - r < r0_clip)
    if use_clip:
        c00_g = (float(np.dot(k0, k0)) - r0_clip ** 2) / (r ** 2)
        c0a_g = k0 / r

    Sigma = 0.5 * np.eye(24)
    Gamma = np.zeros((24, 24)) if not use_clip else 0.1 * np.eye(24)
    N = np.zeros((600, 600), dtype=np.float64)

    def assemble(Sig, Gam, Nmat):
        H = H_base + Nmat
        if use_clip:
            H[:24, :24] -= (Sig + c00_g * Gam)
            for a in range(24):
                H[:24, 24 * (a + 1):24 * (a + 2)] -= c0a_g[a] * Gam
                H[24 * (a + 1):24 * (a + 2), :24] -= c0a_g[a] * Gam
                H[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (Sig - Gam)
        else:
            H[:24, :24] -= Sig
            for a in range(24):
                H[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += Sig
        return H

    best_lam = -1e9
    best_Sig = Sigma.copy()
    best_Gam = Gamma.copy()
    best_N = N.copy()
    m_S = np.zeros((24, 24))
    m_G = np.zeros((24, 24))
    m_N = np.zeros((600, 600))
    beta1 = 0.7

    steps_used = 0
    for it in range(1, n_steps + 1):
        steps_used = it
        H = assemble(Sigma, Gamma, N)
        ev, U = np.linalg.eigh(H)
        lmin = float(ev[0])
        if lmin > best_lam:
            best_lam = lmin
            best_Sig = Sigma.copy()
            best_Gam = Gamma.copy()
            best_N = N.copy()
            if lmin >= early_stop:
                break

        temp = max(0.002, 0.12 * (0.93 ** it))
        sh = -(ev - lmin) / temp
        w = np.exp(np.maximum(sh, -40.0))
        w /= w.sum()
        act = w > 1e-6
        G = (U[:, act] * w[act][None, :]) @ U[:, act].T

        g_N = proj_skew_pt_600(G)
        g_S = -G[:24, :24].copy()
        for a in range(24):
            g_S += G[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)]
        g_S = 0.5 * (g_S + g_S.T)

        gn_N = float(np.linalg.norm(g_N))
        gn_S = float(np.linalg.norm(g_S))
        lr_N = 0.65 * (0.95 ** it)
        lr_S = 0.25 * (0.95 ** it)
        m_N = beta1 * m_N + (1 - beta1) * (g_N / gn_N if gn_N > 1e-12 else g_N)
        m_S = beta1 * m_S + (1 - beta1) * (g_S / gn_S if gn_S > 1e-12 else g_S)
        N = proj_skew_pt_600(N + lr_N * m_N)
        Sigma = Sigma + lr_S * m_S
        es, Us = np.linalg.eigh(Sigma)
        Sigma = Us @ np.diag(np.maximum(es, 0.0)) @ Us.T

        if use_clip:
            g_Gam = -c00_g * G[:24, :24].copy()
            for a in range(24):
                g_Gam -= c0a_g[a] * (G[:24, 24 * (a + 1):24 * (a + 2)] + G[24 * (a + 1):24 * (a + 2), :24])
                g_Gam -= G[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)]
            g_Gam = 0.5 * (g_Gam + g_Gam.T)
            gn_G = float(np.linalg.norm(g_Gam))
            lr_G = 0.15 * (0.95 ** it)
            m_G = beta1 * m_G + (1 - beta1) * (g_Gam / gn_G if gn_G > 1e-12 else g_Gam)
            Gamma = Gamma + lr_G * m_G
            eg, Ug = np.linalg.eigh(Gamma)
            Gamma = Ug @ np.diag(np.maximum(eg, 0.0)) @ Ug.T

    es, Us = np.linalg.eigh(best_Sig)
    best_Sig = Us @ np.diag(np.maximum(es, 0.0)) @ Us.T
    if use_clip:
        eg, Ug = np.linalg.eigh(best_Gam)
        best_Gam = Ug @ np.diag(np.maximum(eg, 0.0)) @ Ug.T
    best_N = proj_skew_pt_600(best_N)
    lam_fin = float(np.linalg.eigvalsh(assemble(best_Sig, best_Gam, best_N))[0])
    return lam_fin, steps_used


def main():
    t0 = time.time()
    print("=" * 88)
    print("STAGE 0 GO/NO-GO PROBE: 24D LEECH EXTERIOR R_4-ONLY CERTIFICATION")
    print("=" * 88)

    # ------------------------------------------------------------------
    # 1. Exact R_6 Negative Floor & Polytope Analysis
    # ------------------------------------------------------------------
    print("\n[1] EXACT R_6 NEGATIVE FLOOR Delta_6 = 2 * W_{I,6} = (8/23)*eta_6:")
    verts_zmc = exact_zero_mc_polytope_vertices()
    verts_cvp = exact_cvp_box_vertices()

    print("  (a) Zero-MC polytope (all 8 extreme vertices, unconstrained th6 in [0, 1]):")
    for idx, (G, th6, eta6) in enumerate(verts_zmc):
        Wvv4, WI4, Wvv6, WI6 = [float(w) for w in weights_frac(G, th6, eta6)]
        Mbar4 = Wvv4 / 6.0 - WI4
        Delta6 = 2.0 * WI6
        print(f"      V{idx}: G={float(G):.6f}, th6={float(th6):.4f}, eta6={float(eta6):.4f} | Wvv4={Wvv4:.4f}, WI4={WI4:.4f} | Mbar_R4={Mbar4:+.5f}, Delta6={Delta6:.5f}, Mbar_R4-Delta6={Mbar4-Delta6:+.5f}")

    print("  (b) Exact-CVP +/- 5 sigma box (all 8 vertices):")
    worst_cvp = None
    for idx, (G, th6, eta6) in enumerate(verts_cvp):
        Wvv4, WI4, Wvv6, WI6 = [float(w) for w in weights_frac(G, th6, eta6)]
        Mbar4 = Wvv4 / 6.0 - WI4
        Delta6 = 2.0 * WI6
        margin = Mbar4 - Delta6
        if worst_cvp is None or margin < worst_cvp[0]:
            worst_cvp = (margin, Wvv4, WI4, Delta6, G, th6, eta6)
    print(f"      Worst CVP vertex: G={float(worst_cvp[4]):.5f}, th6={float(worst_cvp[5]):.4f}, eta6={float(worst_cvp[6]):.6f}")
    print(f"        Wvv4={worst_cvp[1]:.6f}, WI4={worst_cvp[2]:.6f}, Delta6={worst_cvp[3]:.6f}, Mbar_R4 - Delta6 = {worst_cvp[0]:+.6f}")

    # Also check: what max theta_6 STILL leaves Mbar_R4 - Delta6 > 0 on Paper #4's zero-MC G interval?
    # At fixed G and th6, worst case is largest eta6 = min(th6/2, A) and largest eta4 = A - th6/2 - eta6:
    # Mbar_R4 - Delta6 = (1/4)(1 - th6 - eta4) - (8/23)*eta6
    #                  = (1/4)(1 - th6 - (A - th6/2 - eta6)) - (8/23)*eta6
    #                  = (1/4)(1 - A) - (1/8)*th6 + (1/4 - 8/23)*eta6
    # Since 1/4 - 8/23 = (23 - 32)/92 = -9/92 < 0, worst case is MAX eta6 = th6/2!
    # Plugging eta6 = th6/2:
    # Mbar_R4 - Delta6 = (1/4)(1 - A) - (1/8 + 9/184)*th6 = (1/4)(2 - 26*G) - (32/184)*th6 = (1/2 - 6.5*G) - (4/23)*th6!
    G_hi_f = float(Fraction(66483458, 10 ** 9))
    base_zmc = 0.5 - 6.5 * G_hi_f  # at th6 = 0!
    th6_break = base_zmc / (4.0 / 23.0)
    print(f"  (c) Zero-MC exact formula: min(Mbar_R4 - Delta6) = (1/2 - 6.5*G_hi) - (4/23)*th6 = {base_zmc:.6f} - 0.173913*th6")
    print(f"      R_4-only stays strictly positive for ALL th6 < {th6_break:.4f} (and retains > 85% margin for th6 <= 0.05)!")

    # Check exact CVP worst-case R4-only weights (conservative envelope across CVP box):
    # Wait: M_{R_4}(k) - Delta_6 I is AFFINE in (Wvv4, WI4, Delta6)!
    # We can certify simultaneously at ALL 8 vertices (or worst corner: min Wvv4, max WI4, max Delta6 — check tightness!)
    Wvv4_min_cvp = min(float(weights_frac(*v)[0]) for v in verts_cvp)
    WI4_max_cvp = max(float(weights_frac(*v)[1]) for v in verts_cvp)
    D6_max_cvp = max(2.0 * float(weights_frac(*v)[3]) for v in verts_cvp)
    print(f"      CVP box envelope: Wvv4_min={Wvv4_min_cvp:.6f}, WI4_max={WI4_max_cvp:.6f}, Delta6_max={D6_max_cvp:.6f}")
    print(f"      Envelope Mbar_R4 - Delta6_max = {Wvv4_min_cvp/6.0 - WI4_max_cvp - D6_max_cvp:+.6f} (vs worst vertex {worst_cvp[0]:+.6f})")

    # ------------------------------------------------------------------
    # 2. Build R_4^+ (98,280 vectors) and 10 Representative Exterior Points
    # ------------------------------------------------------------------
    t_r4 = time.time()
    R4h, R4h_int = enumerate_r4_half_unim()
    print(f"\n[2] Enumerated exact R_4^+ ({len(R4h):,} vectors, ||v||^2=4) in {time.time()-t_r4:.2f}s")

    iu = np.triu_indices(24)
    idx_576_to_300 = np.empty((24, 24), dtype=np.int64)
    for k_idx, (a, b) in enumerate(zip(iu[0], iu[1])):
        idx_576_to_300[a, b] = k_idx
        idx_576_to_300[b, a] = k_idx
    flat_map = idx_576_to_300.reshape(576)
    R4_vv = np.ascontiguousarray(R4h[:, iu[0]] * R4h[:, iu[1]])  # (98280, 300)

    # Benchmark 600x600 eigh & Z_pre assembly timing on 1 core!
    t_b = time.time()
    rng = np.random.default_rng(20261207)
    A600 = rng.normal(size=(600, 600)); A600 = 0.5 * (A600 + A600.T)
    _ = np.linalg.eigh(A600)
    t_eigh = (time.time() - t_b) * 1000.0
    print(f"    Benchmark (1 CPU core): 600x600 eigh = {t_eigh:.2f} ms")

    # Build 10 representative exterior points (including worst boundary ||k||=1.15, 2tor_v6, A1^24, deep holes, random BZ)
    adv = json.loads((WWII_DIR / "adversarial_sweep_receipt.json").read_text())
    k_ext_worst = np.array(adv["global_min_exterior_r_ge_1_15"]["k_unim"], dtype=np.float64)
    k_deep_h10 = np.array(adv["global_min_ratio_lmin_over_k2"]["k_unim"], dtype=np.float64)
    k_2t_v6 = np.array([0.5] * 23 + [2.5]) / SQRT8
    k_2t_v8 = np.zeros(24); k_2t_v8[0] = 4.0 / SQRT8

    # Construct D_24 (h=46) and E_8^3 (h=30) or other exact deep holes + 5 random exterior BZ points
    cws, _, _, octads, dodecads, _, _ = build_g24_tables()
    lib_cvp, _, _ = load_leech_cvp()
    B24 = build_leech_hnf_basis([cws[1 << k] for k in range(12)]).astype(np.float64)

    import ctypes
    def reduce_to_BZ_unim(k_unim):
        x_int = np.ascontiguousarray(SQRT8 * k_unim, dtype=np.float64)
        p = np.empty(24, dtype=np.int32)
        d2 = np.empty(1, dtype=np.float64)
        lib_cvp.leech_cvp_batch(
            1, x_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), -1,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return (x_int - p.astype(np.float64)) / SQRT8

    # Exact A_24 deep hole or standard Conway-Sloane D_24 / A_2^{12} / random BZ points
    # 3-torsion representative (1/3) v_8 = (8/3, 0^23)/sqrt(8) -> norm 8/(3*sqrt(8)) = 0.9428 (inside ball),
    # (1/3)(v_4 + v_6) etc.
    rand_ext = []
    for _ in range(200):
        x_int = rng.random(24) @ B24
        kbz = reduce_to_BZ_unim(x_int / SQRT8)
        kn = float(np.linalg.norm(kbz))
        if kn >= 1.15:
            rand_ext.append(kbz)
            if len(rand_ext) == 5:
                break

    # Also a boundary point near 1.15 along v4 direction (ray_v4 at r=1.15)
    k_v4_115 = np.zeros(24); k_v4_115[0] = 1.15 / math.sqrt(2.0); k_v4_115[1] = 1.15 / math.sqrt(2.0)

    test_points = [
        ("worst_ext_1.15", k_ext_worst),
        ("ray_v4_1.15", k_v4_115),
        ("2tor_v6 (1.225)", k_2t_v6),
        ("2tor_v8_A1^24 (1.414)", k_2t_v8),
        ("deep_hole_h10 (1.414)", k_deep_h10),
    ] + [(f"rand_BZ_{i}", rand_ext[i]) for i in range(5)]

    # Use conservative CVP envelope weights: Wvv4_min_cvp, WI4_max_cvp, Delta6_max_cvp
    cvv4 = Wvv4_min_cvp / 98280.0
    cI4 = WI4_max_cvp / 98280.0
    Delta6 = D6_max_cvp

    # Exact Spherical 6-design constants for R_4^+ (L^2 = 4, d = 24):
    #   max_{c in [0,1]} M_mix(1, 4, c) = 1/13, M_mix(2, 4, c) = 5/91
    #   M_pure(1, 4) = 1/6, M_pure(2, 4) = 1/13
    #   M_mix(0, 4, c) = 1/6
    # Global unsigned H_max(R_4) = (2*pi)^2 * (Wvv4 * (1/13) + WI4 * (1/6))
    H_max_global = (4.0 * math.pi ** 2) * (Wvv4_min_cvp * float(M_mix_frac(1, 4, 1)) + WI4_max_cvp * float(M_pure_frac(1, 4)))
    # 3rd-order spherical-design remainder coefficient C_3:
    #   |R_3(Delta, u)| <= (1/6) * (2*pi*r)^3 * (Wvv4 * sqrt(M_mix(1)*M_mix(2)) + WI4 * sqrt(M_pure(1)*M_pure(2)))
    C3_sd = ((2.0 * math.pi) ** 3 / 6.0) * (
        Wvv4_min_cvp * math.sqrt(float(M_mix_frac(1, 4, 1)) * float(M_mix_frac(2, 4, 1)))
        + WI4_max_cvp * math.sqrt(float(M_pure_frac(1, 4)) * float(M_pure_frac(2, 4)))
    )
    # 4th-order spherical-design remainder coefficient C_4 (if using exact 3rd deriv too):
    C4_sd = ((2.0 * math.pi) ** 4 / 24.0) * (
        Wvv4_min_cvp * float(M_mix_frac(2, 4, 1))
        + WI4_max_cvp * float(M_pure_frac(2, 4))
    )
    print(f"    Exact spherical-design constants (CVP envelope):")
    print(f"      H_max_global = {H_max_global:.6f}  (2nd-order coeff = {0.5*H_max_global:.4f} * r^2)")
    print(f"      C3_sd        = {C3_sd:.6f}  (3rd-order rem   = {C3_sd:.4f} * r^3)")
    print(f"      C4_sd        = {C4_sd:.6f}  (4th-order rem   = {C4_sd:.4f} * r^4)")

    # Helper to compute M0, Gs, exact local Z_loc (Hessian at k_0), and per-vector Z_pre(r)
    R4_sym = np.ascontiguousarray(R4_vv * cvv4)

    def sym_to_mat(vec300, shift):
        M = np.empty((24, 24), dtype=np.float64)
        M[iu] = vec300
        M[(iu[1], iu[0])] = vec300
        M[np.arange(24), np.arange(24)] -= shift
        return M

    def eval_M0_Gs_Hloc(k0):
        t0_v = R4h @ k0
        ph = 2.0 * np.pi * t0_v
        w = 1.0 - np.cos(ph)
        s = (2.0 * np.pi) * np.sin(ph)
        c = (4.0 * np.pi ** 2) * np.cos(ph)
        M0 = sym_to_mat(w @ R4_sym, float(np.sum(w)) * cI4 + Delta6)
        G_syms = (s[:, None] * R4h).T @ R4_sym
        G_shifts = (s * cI4) @ R4h
        Gs = [sym_to_mat(G_syms[a], float(G_shifts[a])) for a in range(24)]

        # Exact local Hessian tensor at k0: Z_loc[(a,i),(b,j)] = sum_v c_v (cvv4 v_a v_b v_i v_j - cI4 v_a v_b delta_ij)
        t_z = time.time()
        S300 = (R4_vv * (c * cvv4)[:, None]).T @ R4_vv
        Z_pos = S300[np.ix_(flat_map, flat_map)]
        Q_c = (R4h * (c * cI4)[:, None]).T @ R4h
        t_z_ms = (time.time() - t_z) * 1000.0
        return M0, Gs, Z_pos, Q_c, t0_v, t_z_ms

    def build_Z_pre_exact_quad(t0_v, inv_sqrt, M0_inv, r):
        aL, aU = tighter_quad_bounds_rigorous(t0_v, 2.0 * r, n_grid=41)
        S300 = (R4_vv * (aL * cvv4)[:, None]).T @ R4_vv
        Z_pos = S300[np.ix_(flat_map, flat_map)]
        Q_U = (R4h * (aU * cI4)[:, None]).T @ R4h
        Z4_pre = np.einsum("aibj,ip,jq->apbq", Z_pos.reshape(24, 24, 24, 24), inv_sqrt, inv_sqrt, optimize=True).reshape(576, 576)
        return Z4_pre - np.kron(Q_U, M0_inv)

    def build_Z_pre_local_tay3(Z_pos, Q_c, inv_sqrt, M0_inv, r):
        """
        Exact local 2nd-order Hessian Z_loc(k_0) MINUS spherical-design 3rd-order remainder C3_sd * r^3 * I!
        Wait: since M(k_0+Delta) >= M_0 + sum Delta_a G_a + 1/2 (Delta x u)^T Z_loc (Delta x u) - C3_sd * ||Delta||^3 * ||u||^2,
        on ||Delta|| <= r: ||Delta||^3 <= r * ||Delta||^2, so subtracting (2 * C3_sd * r) * I_24 x M0^{-1} from Z_loc_pre
        is 100% VALID AND RIGOROUS!
        """
        Z4_pre = np.einsum("aibj,ip,jq->apbq", Z_pos.reshape(24, 24, 24, 24), inv_sqrt, inv_sqrt, optimize=True).reshape(576, 576)
        Z_loc_pre = Z4_pre - np.kron(Q_c, M0_inv)
        # Subtract 2 * C3_sd * r * (I_24 kron M0^{-1}) because H_base multiplies Z_pre by 0.5 * r^2!
        # Wait: 0.5 * r^2 * (2 * C3_sd * r) = C3_sd * r^3!
        return Z_loc_pre - (2.0 * C3_sd * r) * np.kron(np.eye(24), M0_inv)

    def lin_cs_norm(M0_inv_sqrt, Gs):
        """Preconditioned linear Cauchy-Schwarz bound: ||sum_a (G_tilde_a)^2||_2^{1/2}."""
        acc = np.zeros((24, 24), dtype=np.float64)
        for G in Gs:
            Gt = M0_inv_sqrt @ G @ M0_inv_sqrt
            acc += Gt @ Gt
        return math.sqrt(float(np.linalg.eigvalsh(acc)[-1]))

    print("\n[3] MEASURING r_cert(k_0) ON 10 REPRESENTATIVE EXTERIOR POINTS:")
    print(f"    Reference covering radii: T_3={math.sqrt(2)/3:.4f}, T_4={math.sqrt(2)/4:.4f}, T_5={math.sqrt(2)/5:.4f}, T_6={math.sqrt(2)/6:.4f}, T_8={math.sqrt(2)/8:.4f}")
    print(f"    {'Point':22s} | {'||k||':6s} | {'lmin0':7s} | {'M1(glH)':7s} | {'M2a(T3raw)':10s} | {'M2a+(T3PPT)':11s} | {'M2b(Zraw)':9s} | {'M3(600PPT)':10s} | {'t_Z(ms)':7s}")
    print("    " + "-" * 112)

    results = []
    for name, k0 in test_points:
        kn = float(np.linalg.norm(k0))
        M0, Gs, Z_pos, Q_c, t0_v, t_z_ms = eval_M0_Gs_Hloc(k0)
        ev0, U0 = np.linalg.eigh(M0)
        lmin0 = float(ev0[0])
        inv_sqrt = U0 @ np.diag(1.0 / np.sqrt(ev0)) @ U0.T
        M0_inv = U0 @ np.diag(1.0 / ev0) @ U0.T

        # M1: crude global H_max + preconditioned linear CS (1 - cs*r - 0.5*H_max/lmin0 * r^2 > 0)
        cs = lin_cs_norm(inv_sqrt, Gs)
        a_q = 0.5 * H_max_global / lmin0
        # Solve a_q * r^2 + cs * r - 1 = 0
        r_M1 = (-cs + math.sqrt(cs * cs + 4.0 * a_q)) / (2.0 * a_q)

        # Precompute Z_loc_pre ONCE for M2a!
        Z4_loc = np.einsum("aibj,ip,jq->apbq", Z_pos.reshape(24, 24, 24, 24), inv_sqrt, inv_sqrt, optimize=True).reshape(576, 576)
        Z_loc_pre = Z4_loc - np.kron(Q_c, M0_inv)
        lmin_Zloc = float(np.linalg.eigvalsh(Z_loc_pre)[0])

        # M2a (raw unlifted local Taylor-2 + SD 3rd-order remainder):
        #   1 - cs*r + 0.5 * lmin_Zloc * r^2 - (C3_sd / lmin0) * r^3 > 0
        lo, hi = 0.0, 0.55
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            val = 1.0 - cs * mid + 0.5 * min(0.0, lmin_Zloc) * (mid ** 2) - (C3_sd / lmin0) * (mid ** 3)
            if val > 0:
                lo = mid
            else:
                hi = mid
        r_M2a_raw = lo

        # M2a+ (local Taylor-2 + SD 3rd-order remainder + 600x600 Joint PPT + exterior clip r0=1.15!):
        lo, hi = r_M2a_raw, 0.45
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            Z_t3 = Z_loc_pre - (2.0 * C3_sd * mid) * np.kron(np.eye(24), M0_inv)
            lam, _ = certify_joint_600_clipped(M0, Gs, Z_t3, mid, k0=k0, r0_clip=1.15, n_steps=35, early_stop=0.003)
            if lam > 0.001:
                lo = mid
            else:
                hi = mid
        r_M2a_ppt = lo

        # M2b (exact per-vector Z_pre, unlifted) — binary search 8 steps
        lo, hi = 0.05, 0.40
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            Z_p = build_Z_pre_exact_quad(t0_v, inv_sqrt, M0_inv, mid)
            lmin_Zp = float(np.linalg.eigvalsh(Z_p)[0])
            val = 1.0 - cs * mid + 0.5 * min(0.0, lmin_Zp) * (mid ** 2)
            if val > 0:
                lo = mid
            else:
                hi = mid
        r_M2b_raw = lo

        # M3 (exact per-vector Z_pre + 600x600 Joint PPT + exterior clip r0=1.15!) — binary search 7 steps
        lo, hi = max(r_M2a_ppt, r_M2b_raw), 0.50
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            Z_p = build_Z_pre_exact_quad(t0_v, inv_sqrt, M0_inv, mid)
            lam, _ = certify_joint_600_clipped(M0, Gs, Z_p, mid, k0=k0, r0_clip=1.15, n_steps=45, early_stop=0.003)
            if lam > 0.001:
                lo = mid
            else:
                hi = mid
        r_M3 = lo

        print(f"    {name:22s} | {kn:6.4f} | {lmin0:7.5f} | {r_M1:7.4f} | {r_M2a_raw:10.4f} | {r_M2a_ppt:11.4f} | {r_M2b_raw:9.4f} | {r_M3:10.4f} | {t_z_ms:7.1f}", flush=True)
        results.append({
            "name": name, "knorm": kn, "lmin0": lmin0, "cs_lin": cs,
            "lmin_Zloc": lmin_Zloc,
            "r_M1_globalH": r_M1,
            "r_M2a_tay3_raw": r_M2a_raw,
            "r_M2a_tay3_ppt": r_M2a_ppt,
            "r_M2b_quad_raw": r_M2b_raw,
            "r_M3_quad_ppt": r_M3,
            "t_Z_ms": t_z_ms,
        })

    min_M1 = min(r["r_M1_globalH"] for r in results)
    min_M2a = min(r["r_M2a_tay3_raw"] for r in results)
    min_M2ap = min(r["r_M2a_tay3_ppt"] for r in results)
    min_M2b = min(r["r_M2b_quad_raw"] for r in results)
    min_M3 = min(r["r_M3_quad_ppt"] for r in results)
    print("\n  WORST-CASE r_cert ACROSS ALL 10 REPRESENTATIVE EXTERIOR POINTS:")
    print(f"    M1   (global H_max + CS):       {min_M1:.4f}")
    print(f"    M2a  (local H + SD3 raw):       {min_M2a:.4f}")
    print(f"    M2a+ (local H + SD3 + 600 PPT): {min_M2ap:.4f}  (vs T_6 R_cov={math.sqrt(2)/6:.4f}, T_5 R_cov={math.sqrt(2)/5:.4f})")
    print(f"    M2b  (per-vec quad raw):        {min_M2b:.4f}")
    print(f"    M3   (per-vec quad + 600 PPT):  {min_M3:.4f}  (vs T_4 R_cov={math.sqrt(2)/4:.4f}, T_5 R_cov={math.sqrt(2)/5:.4f}, T_6 R_cov={math.sqrt(2)/6:.4f})")

    out = {
        "cvp_envelope": {"Wvv4_min": Wvv4_min_cvp, "WI4_max": WI4_max_cvp, "Delta6_max": D6_max_cvp},
        "zmc_th6_threshold": th6_break,
        "H_max_global": H_max_global,
        "C3_sd": C3_sd,
        "C4_sd": C4_sd,
        "t_eigh_600_ms": t_eigh,
        "points": results,
        "min_rcert": {
            "M1": min_M1, "M2a": min_M2a, "M2a_ppt": min_M2ap, "M2b": min_M2b, "M3": min_M3,
        },
        "covering_radii": {
            "T3": math.sqrt(2) / 3, "T4": math.sqrt(2) / 4,
            "T5": math.sqrt(2) / 5, "T6": math.sqrt(2) / 6, "T8": math.sqrt(2) / 8,
        },
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "stage0_probe_receipt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nStage 0 probe complete in {time.time()-t0:.2f}s! Receipt -> stage0_probe_receipt.json")


if __name__ == "__main__":
    main()
