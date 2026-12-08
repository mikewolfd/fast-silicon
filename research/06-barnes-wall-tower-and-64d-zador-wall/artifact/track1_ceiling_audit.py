#!/usr/bin/env python3
"""
Track 1 Comprehensive Ceiling & Method Audit:
Tests EVERY possible zero-MC tightening on G(BW_64):
  1. Continuum (zero-discretization) integration of single-shell R_32 DS
  2. 2-shell (R_32 + R_48) with:
     (a) 7-design WORST LP for (R_48, R_48)
     (b) 7-design BEST LP for (R_48, R_48)
     (c) Independent ceiling E2_22 = 0.5 * E1_48^2
     (d) ZERO intra-shell overlap E2_22 = 0 (impossible upper ceiling!)
     (e) Exact 2-variable Boros-Prekopa moment LP for P(N1 + N2 >= 1)
  3. 3-shell (R_32 + R_48 + R_56) optimistic ceiling (independent E2_ij = E1_i * E1_j)
  4. Brunn-Minkowski secant upper bound on g(r) = F(r)^{1/64} using exact g(h) and F_lb(r_0) (Bonf1) + F_ub(r_1)!
  5. Exact Poisson / Bonferroni ceiling P_in = exp(-E1_32 - E1_48 - E1_56) to see where the true Voronoi CDF sits!
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(OUT_DIR))
import track1_2shell_triage as tr

h1_sq, h2_sq, h3_sq = tr.h1_sq, tr.h2_sq, tr.h3_sq
h1, h2, h3 = tr.h1, tr.h2, tr.h3
kappa_64 = tr.kappa_64
tau, N48, N56 = tr.tau, tr.N48, tr.N56
G_ZADOR = 0.0625259560778309
G_CS = 0.06216059347575978

# 1. Exact analytic integration of F(t) <= min(1, F0 + P * kappa_64 * (t^32 - t0^32)) on [t0, t1]!
def integrate_exact_step(F0, P_ub, t0, t1):
    """
    On [t0, t1], F(t) <= min(1, F0 + P_ub * kappa_64 * (t^32 - t0^32)).
    Returns (F1_ub, int_{t0}^{t1} (1 - F_ub(t)) dt).
    """
    if F0 >= 1.0:
        return 1.0, 0.0
    V0 = kappa_64 * (t0 ** 32)
    V1 = kappa_64 * (t1 ** 32)
    F1_raw = F0 + P_ub * (V1 - V0)
    if F1_raw <= 1.0 or P_ub <= 0.0:
        # F_ub(t) = (F0 - P_ub * V0) + P_ub * kappa_64 * t^32 on [t0, t1]
        # int_{t0}^{t1} (1 - F_ub(t)) dt = (1 - F0 + P_ub*V0)*(t1 - t0) - P_ub * kappa_64 * (t1^33 - t0^33)/33
        integral = (1.0 - F0 + P_ub * V0) * (t1 - t0) - P_ub * kappa_64 * (t1 ** 33 - t0 ** 33) / 33.0
        return F1_raw, integral
    else:
        # Hits 1.0 at t_hit where F0 + P_ub * kappa_64 * (t_hit^32 - t0^32) = 1.0
        t_hit32 = (t0 ** 32) + (1.0 - F0) / (P_ub * kappa_64)
        t_hit = t_hit32 ** (1.0 / 32.0)
        integral = (1.0 - F0 + P_ub * V0) * (t_hit - t0) - P_ub * kappa_64 * (t_hit ** 33 - t0 ** 33) / 33.0
        return 1.0, integral

# 2. Exact 2-variable moment LP for min P(N1 + N2 >= 1) given E1_1, E1_2, E2_11, E2_12, E2_22!
# Dual formulation: max a1*E1_1 + a2*E1_2 - 2*b11*E2_11 - b12*E2_12 - 2*b22*E2_22
# s.t. a1*n1 + a2*n2 - b11*n1*(n1-1) - b12*n1*n2 - b22*n2*(n2-1) <= 1 for all (n1, n2) != (0,0),
# with a1, a2, b11, b12, b22 >= 0 (ensuring monotonicity: LB in E1, UB in E2!).
# Check lattice points 0 <= n1, n2 <= 30 (and check convexity / quadratic negativity outside box)!
GRID_PTS = [(n1, n2) for n1 in range(25) for n2 in range(25) if (n1, n2) != (0, 0)]
A_BP = np.array([[n1, n2, -n1*(n1-1), -n1*n2, -n2*(n2-1)] for (n1, n2) in GRID_PTS], dtype=np.float64)
b_BP = np.ones(len(GRID_PTS), dtype=np.float64)

def boros_prekopa_2var(E1_1, E1_2, E2_11, E2_12, E2_22):
    c = -np.array([E1_1, E1_2, -2.0*E2_11, -E2_12, -2.0*E2_22], dtype=np.float64)
    res = linprog(c, A_ub=A_BP, b_ub=b_BP, bounds=(0, None), method="highs")
    if not res.success:
        return tr.best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22)
    return min(1.0, max(0.0, -float(res.fun)))

# Fine grid: 600 intervals in [3.2, 4.7]
t_grid = list(np.linspace(h1_sq, 3.2, 41)) + list(np.linspace(3.2, 4.7, 601))[1:] + list(np.linspace(4.7, 5.2, 21))[1:]
F_pack = kappa_64 * (h1_sq ** 32)
int_ball = h1_sq - kappa_64 * (h1_sq ** 33) / 33.0

modes = ["1shell_R32", "2sh_MAX_LP", "2sh_MAX_BP", "2sh_MIN_LP", "2sh_indep", "2sh_zero22", "3sh_indep", "Poisson_3sh"]
F_cur = {m: F_pack for m in modes}
I_tot = {m: int_ball for m in modes}
F_hist = {m: [F_pack] for m in modes}
Pin_hist = {m: [1.0] for m in modes}

# Also compute Bonferroni-1 lower bound on F(t): F(t) >= V(t) - sum_{v in R_32} Cap(r, h1) - ...
# Wait: on a sphere of radius rho, P_in(rho) >= 1 - E1_32(rho) - E1_48(rho) - E1_56(rho) - ...!
# Actually for F_lb(t) we need ALL shells with h_j < sqrt(t) (up to norm 64: h_4^2 = 2*sqrt(2) = 2.828, norm 72: 3.182, norm 80: 3.536)!
# Let's include ALL shells up to q^12 (norm 96 -> h^2 = 4.243) from our exact theta series!
THETA_BW64 = [
    (32, 9694080),
    (48, 89754255360),
    (56, 10164979630080),
    (64, 639876527832960),
    (72, 24647440237854720),
    (80, 646038471835975680),
    (88, 12399979575839293440),
    (96, 184026095698230213120),
    (104, 2131630133478921277440), # approx/omitted if h^2 > 4.6: 104/(16*sqrt(2))=4.596
]
F_bonf1_lb = [F_pack]

for idx in range(len(t_grid) - 1):
    tk, tk1 = t_grid[idx], t_grid[idx + 1]
    if idx == 0:
        pins = {m: 1.0 for m in modes}
        p_lb = 1.0
    else:
        r = math.sqrt(tk)
        c1, c2, c3 = h1 / r, h2 / r, h3 / r
        E1_1 = tau * tr.p1_f64(c1)
        E1_2 = N48 * tr.p1_f64(c2)
        E1_3 = N56 * tr.p1_f64(c3)
        E2_11 = 0.5 * tau * sum(mult * tr.p2_general_f64(c1, c1, ct) for ct, mult in tr.R32_pairs)
        E2_12 = tau * sum(mult * tr.p2_general_f64(c1, c2, ct) for ct, mult in tr.R32_R48_per_u)
        E2_22_min, E2_22_max, _ = tr.solve_E2_48_48_lp(c2)

        pins = {}
        pins["1shell_R32"] = 1.0 - tr.best_1shell_union_lb(E1_1, E2_11)
        pins["2sh_MAX_LP"] = 1.0 - tr.best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_max)
        pins["2sh_MAX_BP"] = 1.0 - boros_prekopa_2var(E1_1, E1_2, E2_11, E2_12, E2_22_max)
        pins["2sh_MIN_LP"] = 1.0 - tr.best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_min)
        pins["2sh_indep"]  = 1.0 - tr.best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, 0.5 * E1_2 * E1_2)
        pins["2sh_zero22"] = 1.0 - tr.best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, 0.0)
        # 3-shell independent DS: E1 = E1_1 + E1_2 + E1_3, E2 = E2_11 + E2_12 + 0.5*E1_2^2 + (E1_1+E1_2)*E1_3 + 0.5*E1_3^2
        E1_tot3 = E1_1 + E1_2 + E1_3
        E2_tot3 = E2_11 + E2_12 + 0.5 * E1_2 * E1_2 + (E1_1 + E1_2) * E1_3 + 0.5 * E1_3 * E1_3
        pins["3sh_indep"] = min(pins["2sh_indep"], 1.0 - tr.best_1shell_union_lb(E1_tot3, E2_tot3))
        pins["Poisson_3sh"] = math.exp(-(E1_1 + E1_2 + E1_3))

        # Exact Bonferroni-1 lower bound on P_in(r_k1) (at right endpoint since P_in decreases!):
        r1 = math.sqrt(tk1)
        sum_E1_all = 0.0
        for norm2, cnt in THETA_BW64:
            hj_sq = norm2 / (16.0 * math.sqrt(2.0))
            if hj_sq < tk1:
                sum_E1_all += cnt * tr.p1_f64(math.sqrt(hj_sq) / r1)
        p_lb = max(0.0, 1.0 - sum_E1_all)

    dVol = kappa_64 * (tk1 ** 32 - tk ** 32)
    F_bonf1_lb.append(min(1.0, F_bonf1_lb[-1] + p_lb * dVol))

    for m in modes:
        F1, dI = integrate_exact_step(F_cur[m], pins[m], tk, tk1)
        F_cur[m] = F1
        I_tot[m] += dI
        F_hist[m].append(F1)
        Pin_hist[m].append(pins[m])

print("=== TRACK 1 CONTINUUM CEILING AUDIT (zero discretization slack, M=662) ===")
for m in modes:
    G = I_tot[m] / 64.0
    # Find t where F hits 1.0
    t_hit = next((t_grid[i] for i, f in enumerate(F_hist[m]) if f >= 0.9999999), t_grid[-1])
    print(f"  {m:14s}: G >= {G:.8f}  (vs 1-shell: {G - I_tot['1shell_R32']/64:+.8f}, vs Zador: {G - G_ZADOR:+.8f})  [F_ub=1 at t={t_hit:.4f}]")

# Check Brunn-Minkowski secant upper bound on g(r) = F(r)^{1/64}!
# For any r0 < r1 < r: g(r) <= g(r1) + ((g(r1) - g(r0)) / (r1 - r0)) * (r - r1)
# Using g(r0) >= g_lb(r0) = F_bonf1_lb[r0]^{1/64} and g(r1) <= g_ub(r1) = F_ub[r1]^{1/64}!
print("\n=== BRUNN-MINKOWSKI SECANT UPPER BOUND TEST ON g(r) = F(r)^{1/64} ===")
r_grid = [math.sqrt(t) for t in t_grid]
g_lb = [f ** (1.0 / 64.0) for f in F_bonf1_lb]
for base_m in ("1shell_R32", "2sh_MAX_LP", "2sh_MAX_BP"):
    g_ub = [f ** (1.0 / 64.0) for f in F_hist[base_m]]
    # For each k, minimize over all i < j <= k of g_ub[j] + (g_ub[j] - g_lb[i])/(r[j] - r[i]) * (r[k] - r[j])!
    # Wait: that requires g_ub[j] >= g_lb[i] and is strictly valid because g is concave!
    # Even simpler: check slopes s_j = min_{i < j} (g_ub[j] - g_lb[i]) / (r[j] - r[i])!
    g_bm_ub = list(g_ub)
    n_pts = len(r_grid)
    best_line_params = []  # (r_j, g_ub_j, min_slope_j)
    for j in range(1, n_pts):
        if g_ub[j] >= 1.0: continue
        min_sl = float("inf")
        for i in range(j):
            if g_lb[i] <= 0: continue
            sl = (g_ub[j] - g_lb[i]) / (r_grid[j] - r_grid[i])
            if sl < min_sl:
                min_sl = sl
        if min_sl < float("inf"):
            best_line_params.append((r_grid[j], g_ub[j], min_sl))
    for k in range(n_pts):
        rk = r_grid[k]
        best_g = g_ub[k]
        for rj, gj, sl in best_line_params:
            if rj < rk:
                val = gj + sl * (rk - rj)
                if val < best_g:
                    best_g = val
        g_bm_ub[k] = min(1.0, max(0.0, best_g))
    F_bm_ub = [g ** 64 for g in g_bm_ub]
    # Integrate conservatively using right-endpoint on fine grid:
    G_bm = (int_ball + sum((1.0 - F_bm_ub[k + 1]) * (t_grid[k + 1] - t_grid[k]) for k in range(n_pts - 1))) / 64.0
    t_hit_bm = next((t_grid[i] for i, f in enumerate(F_bm_ub) if f >= 0.9999999), t_grid[-1])
    print(f"  {base_m:12s} + BM-secant: G >= {G_bm:.8f}  (gain over {base_m}: {G_bm - I_tot[base_m]/64:+.8f}, vs Zador: {G_bm - G_ZADOR:+.8f})  [F=1 at t={t_hit_bm:.4f}]")
