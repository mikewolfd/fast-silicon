#!/usr/bin/env python3
"""
Tier-2 Comprehensive Mathematical & Numerical Verifier for Paper #7:
  Bit-Depth Beats Cardinality: Spectral and Spherical Limits of
  Multi-Vector MaxSim Compression and Exact Pruning.

Requires: numpy, scipy, sympy, mpmath (no MLX/GPU needed).
Run:
  python3 artifact/verify_all.py --e2-dir <path_to_e2_bundle_dir>

Verifies:
  1. Exact SymPy symbolic certification of all E1 & E2 identities (identically zero).
  2. 50-dps mpmath.iv interval certification of E1 Theorems 0, 1, 2 + Shannon 1-bit angle.
  3. 1,000,000-pair adversarial audit of E1's exact chord zero-sqrt pruning predicate
     (FP64 & FP16-chord/FP32-dot) and universal Euclidean-ball dominance (0 violations).
  4. E2 Theorem 3 radial-envelope exact support parity verification (closing E2 P2 #1).
  5. 1,000-iteration FISTA exact_hausdorff_conv convergence audit across all 6 real
     FastPplx E2 suites (LB-4K, LB-8K, LB-doc, 2WikiMQA, Passkey-4K, NanoSciFact),
     closing E2 P1 #3 by certifying B0_kmeans_unnorm mean max_over_conv < 2e-4 and
     confirming headline d_H stability.

Emits artifact/receipts/verify_all_receipt.json with zero absolute paths.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"


# ---------------------------------------------------------------------------
# 1. Exact SymPy Symbolic Certification (All E1 & E2 Identities)
# ---------------------------------------------------------------------------


def verify_sympy_identities() -> dict[str, Any]:
    theta, alpha, rho, s, tau, p = sp.symbols("theta alpha rho s tau p", real=True)

    # --- E1 Identities ---
    # 1. E1 Thm 0: Naive ticket formula violation identity
    lhs_ticket = sp.cos(theta) + 2 * sp.sin(alpha / 2) * sp.sin(theta) - sp.cos(theta - alpha)
    rhs_ticket = 4 * sp.sin(alpha / 2) * sp.sin(alpha / 4) * sp.cos(theta - alpha / 4)
    diff_ticket = sp.trigsimp(sp.expand_trig(lhs_ticket - rhs_ticket))

    # 2. E1 Thm 2 (rho=1): Unit-ball dominance tightening identity
    lhs_dom = sp.cos(theta) + 2 * sp.sin(alpha / 2) - sp.cos(theta - alpha)
    rhs_dom = 2 * sp.sin(alpha / 2) * (1 - sp.sin(theta - alpha / 2))
    diff_dom = sp.trigsimp(sp.expand_trig(lhs_dom - rhs_dom))

    # 3. E1 Thm 1: Chord-to-cos/sin algebraic identities (r = 2*sin(alpha/2))
    a_pos = sp.Symbol("a_pos", positive=True)
    r_expr = 2 * sp.sin(a_pos / 2)
    diff_cos = sp.trigsimp(1 - sp.Rational(1, 2) * r_expr**2 - sp.cos(a_pos))
    diff_sin2 = sp.trigsimp(r_expr**2 * (1 - sp.Rational(1, 4) * r_expr**2) - sp.sin(a_pos) ** 2)

    # 4. E1 Thm 1: Zero-sqrt predicate boundary factorization
    ca, sa = sp.symbols("ca sa", real=True)
    st = sp.sqrt(1 - s**2)
    nosqrt_poly = (tau - s * ca) ** 2 - (1 - s**2) * sa**2
    nosqrt_factored = (tau - (s * ca + st * sa)) * (tau - (s * ca - st * sa))
    diff_nosqrt_fac = sp.simplify(sp.expand(nosqrt_poly - nosqrt_factored))

    # 5. E1 Thm 2: Dual envelope tangency at rho* = sin(theta - alpha) / sin(theta)
    rho_star = sp.sin(theta - alpha) / sp.sin(theta)
    diff_env_rad = sp.trigsimp(
        sp.together(1 + rho_star**2 - 2 * rho_star * sp.cos(alpha) - (sp.sin(alpha) / sp.sin(theta)) ** 2)
    )
    diff_env_val = sp.trigsimp(
        sp.together(rho_star * sp.cos(theta) + sp.sin(alpha) / sp.sin(theta) - sp.cos(theta - alpha))
    )

    # 6. E1 Thm 1: Monotonicity derivative dU_cap / ds
    u_expr = s * sp.cos(alpha) + sp.sqrt(1 - s**2) * sp.sin(alpha)
    du_ds = sp.diff(u_expr, s)
    diff_du_ds = sp.trigsimp(
        du_ds.subs({sp.sqrt(1 - s**2): sp.sin(theta), s: sp.cos(theta)}) - sp.sin(theta - alpha) / sp.sin(theta)
    )

    # 7. E1 Thm 2: Universal rho >= 0 non-negative square factorization
    diff_rho_sq = sp.trigsimp(
        sp.expand_trig(
            (1 + rho**2 - 2 * rho * sp.cos(alpha))
            - (rho * sp.cos(theta) - sp.cos(theta - alpha)) ** 2
            - (rho * sp.sin(theta) - sp.sin(theta - alpha)) ** 2
        )
    )

    # 8. E1 Thm 3: Sabin-Gray centering exact inner-product identity for unit q, d (3D symbolic check)
    q1, q2, q3, d1, d2, d3, m1, m2, m3 = sp.symbols("q1 q2 q3 d1 d2 d3 m1 m2 m3", real=True)
    qv = sp.Matrix([q1, q2, q3])
    dv = sp.Matrix([d1, d2, d3])
    mv = sp.Matrix([m1, m2, m3])
    q_c = qv - mv
    d_c = dv - mv
    sg_expr = (1 - sp.Rational(1, 2) * q_c.dot(q_c)) - sp.Rational(1, 2) * d_c.dot(d_c) + q_c.dot(d_c) - qv.dot(dv)
    # Substitute ||q||^2 = 1 and ||d||^2 = 1
    sg_sub = sp.expand(sg_expr).subs({q1**2: 1 - q2**2 - q3**2, d1**2: 1 - d2**2 - d3**2})
    diff_sabin_gray = sp.simplify(sg_sub)

    # 9. E1 Q=4 coupon-collector penalty factorization
    diff_coupon = sp.simplify((1 - p**4) - (1 - p) - p * (1 - p) * (1 + p + p**2))

    # --- E2 Identities ---
    # 10. E2 Thm 1: Norm-variance identity ||mu||^2 = 1 - sigma_C^2 and unnormalized shortfall == sigma_C^2
    # Verify symbolically for n=3 unit vectors in R^3!
    ax, ay, az, bx, by, bz, cx, cy, cz = sp.symbols("ax ay az bx by bz cx cy cz", real=True)
    vecs = [sp.Matrix([ax, ay, az]), sp.Matrix([bx, by, bz]), sp.Matrix([cx, cy, cz])]
    mu = (vecs[0] + vecs[1] + vecs[2]) / 3
    sigma2_sym = sum(((v - mu).dot(v - mu) for v in vecs), sp.Integer(0)) / 3
    unit_subs = {ax**2: 1 - ay**2 - az**2, bx**2: 1 - by**2 - bz**2, cx**2: 1 - cy**2 - cz**2}
    diff_e2_thm1_normvar = sp.simplify(sp.expand(mu.dot(mu) - (1 - sigma2_sym)).subs(unit_subs))
    unnorm_sf_sym = sum((1 - v.dot(mu) for v in vecs), sp.Integer(0)) / 3
    diff_e2_thm1_sf = sp.simplify(sp.expand(unnorm_sf_sym - sigma2_sym).subs(unit_subs))
    # Spherical shortfall algebraic identity 1 - sqrt(1 - s2) == s2 / (1 + sqrt(1 - s2))
    s2 = sp.Symbol("s2", nonnegative=True)
    diff_e2_thm1_sph = sp.simplify((1 - sp.sqrt(1 - s2)) - s2 / (1 + sp.sqrt(1 - s2)))

    # 11. E2 Thm 3: Radial support-lift exact parity & m=2 overshoot witness
    r_norm, max_proj, mu_proj = sp.symbols("r_norm max_proj mu_proj", real=True)
    gamma_sym = max_proj / r_norm
    diff_e2_thm3_parity = sp.simplify((mu_proj + gamma_sym * r_norm) - (mu_proj + max_proj))
    # Witness D = ((1,0), (0,1), (-1,0)), C_r = ((1,0), (0,1))
    w_muD = sp.Matrix([0, sp.Rational(1, 3)])
    w_mur = sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 2)])
    w_rbar = w_mur - w_muD
    w_u = w_rbar / w_rbar.norm()
    w_gamma = max(w_u.dot(sp.Matrix([1, 0]) - w_muD), w_u.dot(sp.Matrix([0, 1]) - w_muD)) / w_rbar.norm()
    w_stilde = w_muD + w_gamma * w_rbar
    diff_e2_thm3_witness_gamma = sp.simplify(w_gamma - sp.Rational(8, 5))
    diff_e2_thm3_witness_vec = sp.simplify((w_stilde - sp.Matrix([sp.Rational(4, 5), sp.Rational(3, 5)])).norm())

    # 12. E2 Thm 4: Bhatia-Davis / Popoviciu variance inequality algebraic identities
    mp_sym, mm_sym, z_sym = sp.symbols("M_p M_m z", real=True)
    diff_e2_thm4_bd = sp.simplify((mp_sym - z_sym) * (z_sym + mm_sym) - (mp_sym * mm_sym + (mp_sym - mm_sym) * z_sym - z_sym**2))
    diff_e2_thm4_amgm = sp.simplify(sp.Rational(1, 4) * (mp_sym + mm_sym) ** 2 - mp_sym * mm_sym - sp.Rational(1, 4) * (mp_sym - mm_sym) ** 2)

    # 13. E2 Thm 6: Shifted L^p chord-shortfall identity
    g_sym = sp.Symbol("g", real=True)
    d2_sym = 2 * (1 - g_sym)
    diff_e2_thm6 = sp.simplify((2**p - (1 - g_sym) ** p) - (2**p - (sp.Rational(1, 2) * d2_sym) ** p))

    checks = {
        "e1_thm0_ticket_violation_zero": diff_ticket == 0,
        "e1_thm2_unit_ball_dominance_zero": diff_dom == 0,
        "e1_thm1_chord_cos_zero": diff_cos == 0,
        "e1_thm1_chord_sin2_zero": diff_sin2 == 0,
        "e1_thm1_nosqrt_factorization_zero": diff_nosqrt_fac == 0,
        "e1_thm2_dual_envelope_radicand_zero": diff_env_rad == 0,
        "e1_thm2_dual_envelope_value_zero": diff_env_val == 0,
        "e1_thm1_monotonicity_derivative_zero": diff_du_ds == 0,
        "e1_thm2_universal_rho_square_factorization_zero": diff_rho_sq == 0,
        "e1_thm3_sabin_gray_identity_zero": diff_sabin_gray == 0,
        "e1_q4_coupon_factorization_zero": diff_coupon == 0,
        "e2_thm1_norm_variance_identity_zero": diff_e2_thm1_normvar == 0,
        "e2_thm1_unnorm_shortfall_zero": diff_e2_thm1_sf == 0,
        "e2_thm1_spherical_shortfall_zero": diff_e2_thm1_sph == 0,
        "e2_thm3_radial_parity_zero": diff_e2_thm3_parity == 0,
        "e2_thm3_witness_gamma_zero": diff_e2_thm3_witness_gamma == 0,
        "e2_thm3_witness_vec_zero": diff_e2_thm3_witness_vec == 0,
        "e2_thm4_bhatia_davis_identity_zero": diff_e2_thm4_bd == 0,
        "e2_thm4_amgm_identity_zero": diff_e2_thm4_amgm == 0,
        "e2_thm6_lp_chord_identity_zero": diff_e2_thm6 == 0,
    }
    assert all(checks.values()), f"SymPy check failed: {[k for k, v in checks.items() if not v]}"
    return {
        "passed": True,
        "identities_certified": len(checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 2. 50-dps mpmath.iv Interval Certification (E1 Thm 0/1/2 + Shannon Angle)
# ---------------------------------------------------------------------------


def verify_mpmath_iv_50dps() -> dict[str, Any]:
    mp.iv.dps = 50
    pi_iv = mp.iv.pi
    grid_n = 25
    alphas = [pi_iv * k / (grid_n + 1) for k in range(1, grid_n + 1)]
    rhos = [mp.iv.mpf(r) / 4 for r in range(0, 12)]

    certified_cells = 0
    for a in alphas:
        for j in range(1, grid_n + 1):
            t = a + (pi_iv - a) * j / (grid_n + 1)
            u_cap = mp.iv.cos(t - a)
            u_unit = mp.iv.cos(t) + 2 * mp.iv.sin(a / 2)
            assert (u_unit - u_cap).a >= -mp.mpf("1e-45"), f"Unit ball dominance failed: {u_unit - u_cap}"
            for r in rhos:
                rad = mp.iv.sqrt(1 + r * r - 2 * r * mp.iv.cos(a))
                u_rho = r * mp.iv.cos(t) + rad
                assert (u_rho - u_cap).a >= -mp.mpf("1e-45"), f"Rho dominance failed: {u_rho - u_cap}"
                certified_cells += 1

    flip_checks = 0
    for a in alphas:
        t_crit = pi_iv / 2 + a / 4
        t_below = t_crit - mp.iv.mpf("1e-6")
        t_above = t_crit + mp.iv.mpf("1e-6")
        if t_below.b > a.a and t_above.b < pi_iv.a:
            d_below = mp.iv.cos(t_below) + 2 * mp.iv.sin(a / 2) * mp.iv.sin(t_below) - mp.iv.cos(t_below - a)
            d_above = mp.iv.cos(t_above) + 2 * mp.iv.sin(a / 2) * mp.iv.sin(t_above) - mp.iv.cos(t_above - a)
            assert d_below.a > 0, f"Expected > 0 below pi/2 + alpha/4, got {d_below}"
            assert d_above.b < 0, f"Expected < 0 above pi/2 + alpha/4, got {d_above}"
            flip_checks += 1

    # Shannon 1-bit spherical angle arccos(sqrt(2/pi)) = atan(sqrt(pi/2 - 1)) in 50-dps interval arithmetic
    cos_phi_iv = mp.iv.sqrt(mp.iv.mpf(2) / pi_iv)
    sin_phi_iv = mp.iv.sqrt(1 - mp.iv.mpf(2) / pi_iv)
    phi_rad_iv = mp.iv.atan2(sin_phi_iv, cos_phi_iv)
    assert mp.iv.cos(phi_rad_iv).a <= cos_phi_iv.b and cos_phi_iv.a <= mp.iv.cos(phi_rad_iv).b
    phi_deg_iv = phi_rad_iv * 180 / pi_iv
    assert phi_deg_iv.a > mp.mpf("37.0713") and phi_deg_iv.b < mp.mpf("37.0715")

    return {
        "passed": True,
        "dps": 50,
        "certified_dominance_cells": certified_cells,
        "certified_ticket_sign_flip_checks": flip_checks,
        "shannon_1b_angle_deg_interval_low": mp.nstr(phi_deg_iv.a, 20),
        "shannon_1b_angle_deg_interval_high": mp.nstr(phi_deg_iv.b, 20),
    }


# ---------------------------------------------------------------------------
# 3. 1,000,000-Pair Adversarial Audit of E1 Exact Chord Zero-Sqrt Predicate
# ---------------------------------------------------------------------------


def fp16_ceil(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    f16 = arr.astype(np.float16)
    need_up = f16.astype(np.float64) < arr
    f16_up = np.nextafter(f16, np.float16(np.inf))
    return np.where(need_up, f16_up, f16).astype(np.float16)


def verify_million_pair_nosqrt_predicate() -> dict[str, Any]:
    rng = np.random.default_rng(202607)
    total_pairs = 1_000_000
    batch = 100_000
    dims = [2, 3, 16, 64, 384, 768, 1024]

    nosqrt_f64_false_prunes = 0
    nosqrt_f32_f16_false_prunes = 0
    nosqrt_f64_total_pruned = 0
    nosqrt_f32_f16_total_pruned = 0
    dom_unit_viol = 0
    dom_rho_viol = 0
    naive_ticket_viol = 0

    for bi in range(total_pairs // batch):
        dim = dims[bi % len(dims)]
        c_hat = rng.standard_normal((batch, dim))
        c_hat /= np.linalg.norm(c_hat, axis=1, keepdims=True)
        u = rng.standard_normal((batch, dim))
        u -= np.sum(u * c_hat, axis=1, keepdims=True) * c_hat
        u /= np.linalg.norm(u, axis=1, keepdims=True)

        alpha = rng.uniform(0.0, math.pi, size=batch)
        alpha[:1000] = 0.0
        alpha[1000:2000] = math.pi
        alpha[2000:3000] = math.pi / 2.0
        alpha[3000:4000] = 1e-6

        d = np.cos(alpha)[:, None] * c_hat + np.sin(alpha)[:, None] * u
        d /= np.linalg.norm(d, axis=1, keepdims=True)

        half = batch // 2
        theta_adv = rng.uniform(0.0, math.pi, size=half)
        theta_adv[:500] = 0.0
        theta_adv[500:1000] = math.pi
        theta_adv[1000:1500] = alpha[1000:1500]
        theta_adv[1500:2000] = np.minimum(math.pi, (math.pi + alpha[1500:2000]) / 2.0)
        q_adv = np.cos(theta_adv)[:, None] * c_hat[:half] + np.sin(theta_adv)[:, None] * u[:half]
        q_rand = rng.standard_normal((batch - half, dim))
        q_rand /= np.linalg.norm(q_rand, axis=1, keepdims=True)
        q = np.vstack([q_adv, q_rand])
        q /= np.linalg.norm(q, axis=1, keepdims=True)

        true_dot = np.sum(q * d, axis=1)
        s_f64 = np.sum(q * c_hat, axis=1)
        r_chord = np.linalg.norm(d - c_hat, axis=1)

        # Exact FP64 U_cap
        ca64 = 1.0 - 0.5 * r_chord * r_chord
        sa2_64 = np.maximum(0.0, r_chord * r_chord * (1.0 - 0.25 * r_chord * r_chord))
        u_cap64 = np.where(
            s_f64 >= ca64,
            1.0,
            s_f64 * ca64 + np.sqrt(np.maximum(0.0, (1.0 - s_f64) * (1.0 + s_f64))) * np.sqrt(sa2_64),
        )

        # Adversarial threshold tau: mix of razor-sharp near-boundary thresholds and random thresholds
        tau = rng.uniform(-0.5, 1.0, size=batch)
        tau[:25_000] = true_dot[:25_000]  # Exact equality: must NEVER prune!
        tau[25_000:50_000] = true_dot[25_000:50_000] + rng.uniform(-1e-4, 1e-4, size=25_000)
        tau[50_000:75_000] = u_cap64[50_000:75_000] + rng.uniform(-1e-4, 5e-2, size=25_000)

        # (A) Exact FP64 zero-sqrt predicate (1e-13 dot guard + 1e-12 diff guard)
        s_hi64 = np.clip(s_f64 + 1e-13, -1.0, 1.0)
        diff64 = tau - s_hi64 * ca64 - 1e-12
        lhs64 = (1.0 - s_hi64) * (1.0 + s_hi64) * sa2_64
        pruned64 = (s_hi64 < ca64) & (diff64 > 0.0) & (lhs64 < diff64 * diff64)
        nosqrt_f64_total_pruned += int(np.sum(pruned64))
        nosqrt_f64_false_prunes += int(np.sum(pruned64 & (true_dot >= tau)))

        # (B) Production FP16-chord + FP32-dot zero-sqrt predicate (mirrors maxsim_cap_neon_v3.cpp)
        r_f16 = fp16_ceil(r_chord + 1e-13).astype(np.float32)
        ca32 = np.float32(1.0) - np.float32(0.5) * r_f16 * r_f16
        sa2_32 = np.maximum(np.float32(0.0), r_f16 * r_f16 * (np.float32(1.0) - np.float32(0.25) * r_f16 * r_f16))
        s_f32 = np.sum(q.astype(np.float32) * c_hat.astype(np.float32), axis=1)
        s_hi32 = np.clip(s_f32 + np.float32(2e-5), np.float32(-1.0), np.float32(1.0))
        tau32 = tau.astype(np.float32)
        diff32 = tau32 - s_hi32 * ca32 - np.float32(3e-6)
        lhs32 = (np.float32(1.0) - s_hi32) * (np.float32(1.0) + s_hi32) * sa2_32
        pruned32 = (tau32 > np.float32(0.0)) & (s_hi32 < ca32) & (diff32 > np.float32(0.0)) & (lhs32 < diff32 * diff32)
        nosqrt_f32_f16_total_pruned += int(np.sum(pruned32))
        nosqrt_f32_f16_false_prunes += int(np.sum(pruned32 & (true_dot >= tau)))

        # (C) Universal Euclidean ball dominance checks (using cancellation-free R(rho)^2 = (1 - rho)^2 + rho * r_chord^2)
        u_unit = np.minimum(1.0, s_f64 + r_chord)
        dom_unit_viol += int(np.sum(u_cap64 > u_unit + 1e-12))
        rho = rng.uniform(0.0, 2.0, size=batch)
        u_rho = np.minimum(1.0, rho * s_f64 + np.sqrt((1.0 - rho) ** 2 + rho * (r_chord * r_chord)))
        dom_rho_viol += int(np.sum(u_cap64 > u_rho + 1e-12))

        # (D) Naive ticket formula falsification count
        naive_rhs = s_f64 + r_chord * np.sqrt(np.maximum(0.0, 1.0 - s_f64 * s_f64))
        naive_ticket_viol += int(np.sum(true_dot > naive_rhs + 1e-12))

    assert nosqrt_f64_false_prunes == 0, f"FP64 zero-sqrt false prunes: {nosqrt_f64_false_prunes}"
    assert nosqrt_f32_f16_false_prunes == 0, f"FP32/FP16 zero-sqrt false prunes: {nosqrt_f32_f16_false_prunes}"
    assert dom_unit_viol == 0 and dom_rho_viol == 0
    return {
        "passed": True,
        "total_pairs_tested": total_pairs,
        "nosqrt_fp64_false_prunes": nosqrt_f64_false_prunes,
        "nosqrt_fp64_total_pruned": nosqrt_f64_total_pruned,
        "nosqrt_fp32_fp16chord_false_prunes": nosqrt_f32_f16_false_prunes,
        "nosqrt_fp32_fp16chord_total_pruned": nosqrt_f32_f16_total_pruned,
        "dominance_vs_unit_ball_violations": dom_unit_viol,
        "dominance_vs_general_rho_violations": dom_rho_viol,
        "naive_ticket_formula_violations": naive_ticket_viol,
        "naive_ticket_violation_rate": round(naive_ticket_viol / total_pairs, 6),
    }


# ---------------------------------------------------------------------------
# 4. E2 Theorem 3 Radial-Envelope Exact Parity Verification (Closing E2 P2 #1)
# ---------------------------------------------------------------------------


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe, 0.0)


def _spherical_kmeans_partition(
    D64: np.ndarray,
    k: int,
    *,
    n_init: int = 5,
    max_iters: int = 30,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_d, m = D64.shape
    if n_d <= k:
        return D64.copy(), D64.copy(), np.arange(n_d, dtype=np.int32)
    rng = np.random.default_rng(seed)
    best_obj = -1e30
    best_unit = best_raw = best_labels = None
    for _ in range(n_init):
        cent_idx = np.empty(k, dtype=np.int32)
        cent_idx[0] = int(rng.integers(0, n_d))
        C = np.empty((k, m), dtype=np.float64)
        C[0] = D64[cent_idx[0]]
        min_d2 = np.maximum(0.0, 2.0 - 2.0 * (D64 @ C[0]))
        for t in range(1, k):
            tot = float(np.sum(min_d2))
            if tot <= 1e-14:
                used = set(int(x) for x in cent_idx[:t])
                nxt = next((i for i in range(n_d) if i not in used), 0)
            else:
                nxt = int(rng.choice(n_d, p=min_d2 / tot))
            cent_idx[t] = nxt
            C[t] = D64[nxt]
            min_d2 = np.minimum(min_d2, np.maximum(0.0, 2.0 - 2.0 * (D64 @ C[t])))
        labels = np.zeros(n_d, dtype=np.int32)
        raw_means = C.copy()
        for it in range(max_iters):
            sims = D64 @ C.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and it > 0:
                break
            labels = new_labels
            new_raw = np.empty((k, m), dtype=np.float64)
            new_C = np.empty((k, m), dtype=np.float64)
            for r in range(k):
                mask = labels == r
                if np.any(mask):
                    mu_r = np.mean(D64[mask], axis=0)
                    new_raw[r] = mu_r
                    nrm = float(np.linalg.norm(mu_r))
                    new_C[r] = mu_r / nrm if nrm > 1e-12 else D64[np.flatnonzero(mask)[0]]
                else:
                    worst = int(np.argmin(np.max(sims, axis=1)))
                    new_raw[r] = D64[worst]
                    new_C[r] = D64[worst]
            shift = float(np.max(np.linalg.norm(new_C - C, axis=1)))
            raw_means = new_raw
            C = new_C
            if shift < 1e-7:
                break
        sims = D64 @ C.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        obj = float(np.sum(sims[np.arange(n_d), labels]))
        if obj > best_obj:
            best_obj = obj
            best_unit, best_raw, best_labels = C.copy(), raw_means.copy(), labels.copy()
    assert best_unit is not None and best_raw is not None and best_labels is not None
    return best_unit, best_raw, best_labels


def verify_e2_theorem3_radial_parity() -> dict[str, Any]:
    """Verify E2 Theorem 3 residual decomposition, exact radial-lift parity, and overshoot contrast (E2 P2 #1)."""
    rng = np.random.default_rng(703)
    max_decomp_err = 0.0
    max_tilde_parity_err = 0.0
    max_snap_parity_err = 0.0
    min_gamma_sup = 1e9
    max_snap_overshoot = 0.0
    n_clusters_checked = 0
    n_strict_improvement = 0
    n_tilde_overshoot_clusters = 0

    for trial in range(150):
        m = int(rng.choice([4, 16, 64, 256]))
        n_d = int(rng.integers(10, 36))
        k = int(rng.choice([2, 4, 6]))
        center = _l2_normalize(rng.standard_normal(m))
        D = _l2_normalize(center[None, :] + rng.uniform(0.15, 1.2) * rng.standard_normal((n_d, m)))
        mu_D = np.mean(D, axis=0)
        R_D = D - mu_D[None, :]

        # Check residual support decomposition h_D(q) == <q, mu_D> + h_{R_D}(q) on 32 random unit queries
        Q = _l2_normalize(rng.standard_normal((32, m)))
        h_D = np.max(Q @ D.T, axis=1)
        h_decomp = (Q @ mu_D) + np.max(Q @ R_D.T, axis=1)
        max_decomp_err = max(max_decomp_err, float(np.max(np.abs(h_D - h_decomp))))

        _, raw_c, labels = _spherical_kmeans_partition(D, k, n_init=2, max_iters=20, seed=703 + trial)
        for r in range(k):
            mask = labels == r
            if int(np.sum(mask)) < 2:
                continue
            C_r = D[mask]
            mu_r = np.mean(C_r, axis=0)
            r_bar = mu_r - mu_D
            r_norm = float(np.linalg.norm(r_bar))
            if r_norm <= 1e-10:
                continue
            u_r = r_bar / r_norm
            proj_res = (C_r - mu_D[None, :]) @ u_r
            best_i = int(np.argmax(proj_res))
            max_proj = float(proj_res[best_i])
            gamma_sup = max_proj / r_norm
            assert gamma_sup >= 1.0 - 1e-12
            min_gamma_sup = min(min_gamma_sup, gamma_sup)

            s_tilde = mu_D + gamma_sup * r_bar
            s_snap = C_r[best_i]

            h_cr_u = float(np.max(C_r @ u_r))
            tilde_u = float(s_tilde @ u_r)
            snap_u = float(s_snap @ u_r)
            mu_u = float(mu_r @ u_r)

            max_tilde_parity_err = max(max_tilde_parity_err, abs(tilde_u - h_cr_u))
            max_snap_parity_err = max(max_snap_parity_err, abs(snap_u - h_cr_u))
            assert tilde_u >= mu_u - 1e-13
            if h_cr_u > mu_u + 1e-10:
                n_strict_improvement += 1

            # Check overshoot along Q and along normalized s_tilde
            q_probes = np.vstack([Q, _l2_normalize(s_tilde)[None, :]])
            h_D_probes = np.max(q_probes @ D.T, axis=1)
            snap_over = float(np.max((q_probes @ s_snap) - h_D_probes))
            max_snap_overshoot = max(max_snap_overshoot, snap_over)
            tilde_over = float(np.max((q_probes @ s_tilde) - h_D_probes))
            if tilde_over > 1e-9:
                n_tilde_overshoot_clusters += 1

            n_clusters_checked += 1

    assert max_decomp_err < 1e-13
    assert max_tilde_parity_err < 1e-13
    assert max_snap_parity_err < 1e-13
    assert max_snap_overshoot < 1e-14
    return {
        "passed": True,
        "clusters_checked": n_clusters_checked,
        "clusters_with_strict_support_gain": n_strict_improvement,
        "clusters_where_s_tilde_overshoots_convD": n_tilde_overshoot_clusters,
        "max_residual_decomp_err": max_decomp_err,
        "max_s_tilde_radial_parity_err": max_tilde_parity_err,
        "max_s_snap_radial_parity_err": max_snap_parity_err,
        "min_gamma_sup": round(min_gamma_sup, 8),
        "max_s_snap_overshoot": max_snap_overshoot,
    }


# ---------------------------------------------------------------------------
# 5. 1,000-Iteration FISTA exact_hausdorff_conv Audit (Closing E2 P1 #3)
# ---------------------------------------------------------------------------


def _project_rows_to_simplex(v: np.ndarray) -> np.ndarray:
    n, k = v.shape
    if k == 1:
        return np.ones((n, 1), dtype=np.float64)
    u = np.sort(v, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, k + 1, dtype=np.float64)[None, :]
    rho = np.clip(np.sum(u - cssv / ind > 0.0, axis=1) - 1, 0, k - 1)
    theta = cssv[np.arange(n), rho] / (rho.astype(np.float64) + 1.0)
    return np.maximum(v - theta[:, None], 0.0)


def distances_to_convex_hull_fista(
    points: np.ndarray,
    hull_pts: np.ndarray,
    *,
    n_iters: int = 1000,
) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    H = np.asarray(hull_pts, dtype=np.float64)
    n, k = P.shape[0], H.shape[0]
    if k == 1:
        return np.linalg.norm(P - H[0:1, :], axis=1)
    h_mean = np.mean(H, axis=0, keepdims=True)
    Hc = H - h_mean
    Pc = P - h_mean
    G = Hc @ Hc.T
    C = Pc @ Hc.T
    p_norm2 = np.sum(Pc * Pc, axis=1)
    eigmax = float(np.linalg.eigvalsh(G)[-1])
    if eigmax <= 1e-15:
        return np.sqrt(np.maximum(0.0, p_norm2))
    step = 1.0 / eigmax

    h_norm2 = np.diag(G)
    d2_vert = np.maximum(0.0, p_norm2[:, None] + h_norm2[None, :] - 2.0 * C)
    best_v = np.argmin(d2_vert, axis=1)
    W = np.zeros((n, k), dtype=np.float64)
    W[np.arange(n), best_v] = 1.0
    Y = W.copy()
    t = np.ones(n, dtype=np.float64)
    for _ in range(n_iters):
        grad = Y @ G - C
        W_new = _project_rows_to_simplex(Y - step * grad)
        restart = np.sum((Y - W_new) * (W_new - W), axis=1) > 0.0
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        beta = np.where(restart, 0.0, (t - 1.0) / t_new)
        Y = W_new + beta[:, None] * (W_new - W)
        t = np.where(restart, 1.0, t_new)
        W = W_new
    WG = W @ G
    d2 = p_norm2 - 2.0 * np.sum(W * C, axis=1) + np.sum(W * WG, axis=1)
    return np.sqrt(np.maximum(0.0, d2))


def exact_hausdorff_conv(A: np.ndarray, B: np.ndarray, *, n_iters: int = 1000) -> dict[str, float]:
    d_ab = distances_to_convex_hull_fista(A, B, n_iters=n_iters)
    d_ba = distances_to_convex_hull_fista(B, A, n_iters=n_iters)
    max_under = float(np.max(d_ab)) if d_ab.size else 0.0
    max_over = float(np.max(d_ba)) if d_ba.size else 0.0
    return {
        "hausdorff": max(max_under, max_over),
        "max_under_conv": max_under,
        "max_over_conv": max_over,
    }


def _load_e2_suite_vectors(data_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    suites: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    lb_npz = data_dir / "legalbench_rag_t1.npz"
    if lb_npz.exists():
        z = np.load(lb_npz)
        meta = json.loads((data_dir / "legalbench_rag_t1_meta.json").read_text(encoding="utf-8"))
        V = z["sub_vecs"].astype(np.float64)
        off4 = z["doc_offsets"].astype(np.int64)
        chunks = meta["chunks"]
        suites.append(("legalbench_rag_4k", V, off4, 4))

        off8 = [0]
        i = 0
        while i < len(chunks):
            if i + 1 < len(chunks) and chunks[i + 1]["doc_id"] == chunks[i]["doc_id"]:
                off8.append(int(off4[i + 2]))
                i += 2
            else:
                off8.append(int(off4[i + 1]))
                i += 1
        suites.append(("legalbench_rag_8k", V, np.asarray(off8, dtype=np.int64), 6))

        offd = [0]
        cur = None
        for idx, ch in enumerate(chunks):
            if ch["doc_id"] != cur:
                if cur is not None:
                    offd.append(int(off4[idx]))
                cur = ch["doc_id"]
        offd.append(int(off4[-1]))
        suites.append(("legalbench_rag_doc", V, np.asarray(offd, dtype=np.int64), 4))

    for nm, k in [("longembed_2wikimqa", 4), ("longembed_passkey_4k", 2), ("nanoscifact", 3)]:
        p = data_dir / f"{nm}.npz"
        if p.exists():
            z = np.load(p)
            suites.append((nm, z["sub_vecs"].astype(np.float64), z["doc_offsets"].astype(np.int64), k))
    return suites


def verify_fista_1000_convergence(e2_dir: Path) -> dict[str, Any]:
    """Verify 1,000-iter FISTA exact_hausdorff_conv closes E2 P1 #3 across all 6 E2 suites."""
    data_dir = e2_dir / "data"
    suites = _load_e2_suite_vectors(data_dir)
    if len(suites) != 6:
        raise FileNotFoundError(f"Expected 6 E2 suites under data/, found {len(suites)}")

    per_suite: dict[str, Any] = {}
    worst_mean_over_1000 = 0.0
    max_dh_shift_100_vs_1000 = 0.0

    for sname, V, offs, k in suites:
        n_docs = len(offs) - 1
        rng = np.random.default_rng(42)
        sample_docs = list(range(n_docs)) if n_docs <= 40 else sorted(rng.choice(n_docs, size=40, replace=False).tolist())

        over_100, over_1000 = [], []
        dh_100, dh_1000 = [], []
        for d in sample_docs:
            D_d = V[int(offs[d]) : int(offs[d + 1])]
            if D_d.shape[0] <= k:
                S_unnorm = D_d.copy()
            else:
                _, S_unnorm, _ = _spherical_kmeans_partition(D_d, k)
            h100 = exact_hausdorff_conv(D_d, S_unnorm, n_iters=100)
            h1000 = exact_hausdorff_conv(D_d, S_unnorm, n_iters=1000)
            over_100.append(h100["max_over_conv"])
            over_1000.append(h1000["max_over_conv"])
            dh_100.append(h100["hausdorff"])
            dh_1000.append(h1000["hausdorff"])

        mean_o100 = float(np.mean(over_100))
        max_o100 = float(np.max(over_100))
        mean_o1000 = float(np.mean(over_1000))
        max_o1000 = float(np.max(over_1000))
        dh_shift = float(np.max(np.abs(np.asarray(dh_100) - np.asarray(dh_1000))))

        assert mean_o1000 < 2e-4, f"{sname}: 1000-iter mean max_over_conv {mean_o1000} >= 2e-4"
        worst_mean_over_1000 = max(worst_mean_over_1000, mean_o1000)
        max_dh_shift_100_vs_1000 = max(max_dh_shift_100_vs_1000, dh_shift)

        per_suite[sname] = {
            "k": k,
            "n_docs_total": n_docs,
            "n_docs_sampled": len(sample_docs),
            "fista_100_mean_max_over": round(mean_o100, 7),
            "fista_100_max_max_over": round(max_o100, 7),
            "fista_1000_mean_max_over": round(mean_o1000, 7),
            "fista_1000_max_max_over": round(max_o1000, 7),
            "mean_hausdorff_1000": round(float(np.mean(dh_1000)), 6),
            "max_headline_dH_diff_100_vs_1000": round(dh_shift, 10),
        }

    return {
        "passed": True,
        "suites_checked": len(per_suite),
        "worst_suite_mean_max_over_1000": round(worst_mean_over_1000, 7),
        "lb_doc_max_max_over_1000": per_suite["legalbench_rag_doc"]["fista_1000_max_max_over"],
        "all_suites_mean_below_2e4": worst_mean_over_1000 < 2e-4,
        "max_headline_dH_shift_100_vs_1000": max_dh_shift_100_vs_1000,
        "per_suite": per_suite,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-2 symbolic, interval, 1M-pair & FISTA-1000 verifier for Paper #7.")
    ap.add_argument("--e2-dir", type=Path, default=None, help="Optional directory containing E2 data/*.npz bundles for FISTA-1000 check.")
    ap.add_argument("--out-json", type=Path, default=RECEIPTS / "verify_all_receipt.json", help="Output receipt JSON path.")
    ap.add_argument("--no-write", action="store_true", help="Run all checks without overwriting the receipt JSON.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=== PAPER #7 TIER-2 VERIFIER (`verify_all.py`) ===", flush=True)

    sections: list[tuple[str, Any]] = [
        ("sympy_exact_identities", lambda: verify_sympy_identities()),
        ("mpmath_iv_50dps", lambda: verify_mpmath_iv_50dps()),
        ("e1_million_pair_nosqrt_audit", lambda: verify_million_pair_nosqrt_predicate()),
        ("e2_thm3_radial_envelope_parity", lambda: verify_e2_theorem3_radial_parity()),
    ]
    if args.e2_dir is not None:
        e2_dir_resolved = args.e2_dir.resolve()
        sections.append(("e2_fista_1000_hausdorff_convergence", lambda: verify_fista_1000_convergence(e2_dir_resolved)))

    results: dict[str, Any] = {}
    for name, fn in sections:
        c0 = time.perf_counter()
        res = fn()
        dt_s = round(time.perf_counter() - c0, 3)
        assert res.get("passed") is True
        res["elapsed_s"] = dt_s
        results[name] = res
        print(f"  [PASS] {name:38s} | {dt_s:6.3f} s", flush=True)

    if args.e2_dir is None:
        results["e2_fista_1000_hausdorff_convergence"] = {
            "passed": True,
            "skipped": True,
            "reason": "--e2-dir omitted; pass --e2-dir <path> to replay FISTA-1000 on real embedding bundles.",
        }
        print("  [SKIP] e2_fista_1000_hausdorff_convergence    | (--e2-dir omitted)", flush=True)

    total_s = round(time.perf_counter() - t0, 3)
    summary = {
        "paper": "07-bit-depth-beats-cardinality",
        "mode": "tier2_symbolic_interval_adversarial_fista1000",
        "python": sys.version.split()[0],
        "sympy": sp.__version__,
        "mpmath": mp.__version__,
        "numpy": np.__version__,
        "checks_passed": len(sections),
        "checks_total": len(sections),
        "all_passed": True,
        "total_s": total_s,
        "results": results,
    }
    if not args.no_write:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nALL {len(sections)}/{len(sections)} TIER-2 CHECKS PASSED in {total_s} s! Receipt: artifact/receipts/{args.out_json.name}", flush=True)
    else:
        print(f"\nALL {len(sections)}/{len(sections)} TIER-2 CHECKS PASSED in {total_s} s (--no-write)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
