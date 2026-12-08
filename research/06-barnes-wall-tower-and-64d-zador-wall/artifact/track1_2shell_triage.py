#!/usr/bin/env python3
"""
Fast Track 1 Triage:
Tests the 2-shell (R_32 + R_48) sphere-by-sphere weighted Dawson-Sankoff / Cauchy-Schwarz lower bound on G(BW_64)!
Evaluates THREE regimes for (R_48, R_48) pair counts inside the exact 7-design polytope (with n_{2/3}=13338 exact, n_{7/12}=0 exact):
  (A) Rigorous WORST-CASE (MAX E2_22 over 7-design polytope) -> 100% rigorous zero-MC bound WITHOUT needing exact R_48-R_48 pairs!
  (B) Best-case (MIN E2_22 over 7-design polytope) -> tells us the MAXIMUM POSSIBLE gain from computing exact R_48-R_48 pairs!
  (C) Also check R_32 single-shell baseline (should reproduce ~0.06224054) AND check what adding R_56 could possibly give!
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path(__file__).resolve().parent
data = json.loads((OUT_DIR / "receipts" / "bw64_exact_shell_and_cross_pairs.json").read_text())

n = 64
m_dim = (n - 4) // 2  # 30
h1_sq = math.sqrt(2.0)
h2_sq = 1.5 * math.sqrt(2.0)
h3_sq = 1.75 * math.sqrt(2.0)
h1 = math.sqrt(h1_sq)
h2 = math.sqrt(h2_sq)
h3 = math.sqrt(h3_sq)
kappa_64 = (math.pi ** 32) / math.factorial(32)

tau = data["tau_R32"]          # 9,694,080
N48 = data["N_R48"]            # 89,754,255,360
N56 = data["N_R56"]            # 10,164,979,630,080

# Exact R_32 pair counts per u
R32_pairs = [
    (0.5, 5208), (0.25, 666624), (0.125, 2097152), (0.0, 4156110),
    (-0.125, 2097152), (-0.25, 666624), (-0.5, 5208),
]

# Exact (R_32, R_48) cross-shell counts per u in R_32:
R32_R48_per_u = []
for k_str, cnt in data["R32_R48_per_u"].items():
    k = int(k_str)
    cos_v = k / (4.0 * math.sqrt(6.0))
    if k == 0:
        R32_R48_per_u.append((0.0, cnt))
    else:
        R32_R48_per_u.append((cos_v, cnt))
        R32_R48_per_u.append((-cos_v, cnt))

# Exact p1(64, c) in float64 using recurrence (accurate for c <= 0.95)
NORM_P1 = 1.0
for k in range(1, n // 2):
    NORM_P1 *= (2 * k) / (2 * k - 1)
NORM_P1 /= math.pi

def p1_f64(c):
    if c >= 1.0:
        return 0.0
    if c <= -1.0:
        return 1.0
    s2 = 1.0 - c * c
    s = math.sqrt(s2)
    J = math.atan2(s, c)
    # Better: avoid cancellation in upward recurrence for large c by direct quadrature!
    # Wait: exact p1(n, c) = (NORM_P1) * int_c^1 (1 - x^2)^{30.5} dx!
    # Use 64-point Gauss-Legendre on [c, 1] -> machine precision even at c = 0.99!
    return _p1_gl(c)

GL_X, GL_W = np.polynomial.legendre.leggauss(64)
# Precompute exact constant: int_{-1}^1 (1-x^2)^{30.5} dx = 1 / NORM_P1?
# Check: p1(0) = 0.5 => C_p1 = 0.5 / int_0^1 (1-x^2)^{30.5} dx = Gamma(32) / (sqrt(pi) * Gamma(31.5)) = NORM_P1 * ... wait:
# Recall J_{62}(pi/2) = int_0^{pi/2} sin^{62}(th) dth = int_0^1 (1-x^2)^{30.5} dx!
# Wait: x = cos(th) => dx = -sin(th) dth, sin^{62}(th) dth = sin^{61}(th) sin(th) dth = (1-x^2)^{30.5} dx! YES!
# So p1(c) = NORM_P1 * int_c^1 (1 - x^2)^{30.5} dx!
def _p1_gl(c):
    if c >= 1.0: return 0.0
    if c <= -1.0: return 1.0
    # Transform u in [-1, 1] -> x = 0.5*(1-c)*u + 0.5*(1+c)
    half = 0.5 * (1.0 - c)
    x = half * GL_X + 0.5 * (1.0 + c)
    return float(NORM_P1 * half * np.sum(GL_W * ((1.0 - x * x) ** 30.5)))

# Verify p1_gl(0) == 0.5!
assert abs(_p1_gl(0.0) - 0.5) < 1e-14

# Fast accurate p2(64, c1, c2, cos_th) via 2D Gauss-Legendre on the exact slice!
# Wait: p2(64, c1, c2, cos_th) = ((n-2)/(2*pi)) * int_{x_L}^{x_R} dx int_{y_min(x)}^{sqrt(1-x^2)} (1 - x^2 - y^2)^30 dy
# Let s = y / sqrt(1 - x^2), so inner integral = (1 - x^2)^{30.5} * int_{t(x)}^1 (1 - s^2)^30 ds!
# Note: we can evaluate I_30(t) = int_t^1 (1 - s^2)^30 ds accurately via 32-pt GL on [t, 1]!
GL32_X, GL32_W = np.polynomial.legendre.leggauss(32)
I30_ZERO = float(0.5 * np.sum(GL32_W * ((1.0 - (0.5*(GL32_X + 1.0))**2) ** 30)))

def I30_vec(t):
    """Exact int_t^1 (1 - s^2)^30 ds for array t in [-1, 1]."""
    # Map [-1, 1] -> [t, 1]: s = 0.5*(1-t)*u + 0.5*(1+t)
    half = 0.5 * (1.0 - t)[:, None]
    mid = 0.5 * (1.0 + t)[:, None]
    s = half * GL32_X[None, :] + mid
    return (half[:, 0]) * np.sum(GL32_W[None, :] * ((1.0 - s * s) ** 30), axis=1)

def p2_general_f64(c1, c2, cos_th):
    """
    Exact P_{S^{63}}(x >= c1, x*cos_th + y*sin_th >= c2) for c1, c2 in (0, 1), cos_th in (-1, 1).
    """
    if cos_th <= -1.0 + 1e-15:
        return 0.0
    if cos_th >= 1.0 - 1e-15:
        return _p1_gl(max(c1, c2))
    sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    # Ensure c1 <= c2 by symmetry (swap if needed so x >= c1 is the wider cap? Actually x >= c2 is narrower -> tighter integration interval!)
    if c1 < c2:
        c1, c2 = c2, c1
    # Now c1 >= c2 > 0!
    # Check if wedge {x >= c1, y >= (c2 - x*cos_th)/sin_th} intersects unit disk x^2 + y^2 < 1:
    # The line x*cos_th + y*sin_th = c2 intersects the unit circle at x_minus, x_plus:
    disc = sin_th * math.sqrt(max(0.0, 1.0 - c2 * c2))
    x_circ_lo = c2 * cos_th - disc
    x_circ_hi = c2 * cos_th + disc
    # For x in [c1, 1], we need y_min(x) = (c2 - x*cos_th)/sin_th < sqrt(1 - x^2).
    # Note: y_min(x) <= sqrt(1 - x^2) <=> (c2 - x*cos_th) <= sin_th * sqrt(1 - x^2).
    # For cos_th >= 0: y_min(x) is decreasing!
    #   It crosses +sqrt(1-x^2) at x_circ_lo (if c2 > 0, check which root has y >= 0!),
    #   wait: at x = x_circ_lo, y = (c2 - x_circ_lo*cos_th)/sin_th = c2*sin_th + cos_th*sqrt(1-c2^2) (which is +sqrt(1-x^2) if >= 0!).
    #   Let's check directly by computing the exact [x_L, x_R] where y_min(x) < sqrt(1 - x^2)!
    #   Since f(x) = sqrt(1-x^2) - y_min(x) is strictly concave on [-1, 1] (since sqrt(1-x^2) is concave and y_min is linear!),
    #   the set {x in [-1, 1] : y_min(x) <= sqrt(1-x^2)} is a SINGLE interval [a, b] whose endpoints are in {-1, 1, x_circ_lo, x_circ_hi}!
    #   Specifically, the line x*cos_th + y*sin_th = c2 cuts the disk in a chord with endpoints:
    #     P_1 = (c2*cos_th - sin_th*sqrt(1-c2^2), c2*sin_th + cos_th*sqrt(1-c2^2))
    #     P_2 = (c2*cos_th + sin_th*sqrt(1-c2^2), c2*sin_th - cos_th*sqrt(1-c2^2))
    #   The half-plane y >= y_min(x) contains the upper arc above the chord!
    #   Wait: the x-projection of the cap B_2 = {x^2+y^2 <= 1, x*cos_th + y*sin_th >= c2} is:
    #     - If cos_th >= 0 and c2 <= cos_th (i.e. (1, 0) is inside B_2): x_max = 1.0, x_min = x_circ_lo!
    #     - If cos_th > 0 and c2 > cos_th: x_max = x_circ_hi, x_min = x_circ_lo! (Wait: check P_2.y = c2*sin_th - cos_th*sqrt(1-c2^2) > 0 <=> c2 > cos_th! YES!)
    #     - If cos_th == 0: B_2 = {y >= c2}, x in [-sqrt(1-c2^2), +sqrt(1-c2^2)] = [x_circ_lo, x_circ_hi]!
    #     - If cos_th < 0: x_max = x_circ_hi, x_min = max(-1, x_circ_lo if c2 > -cos_th else -1)!
    if cos_th >= 0:
        x_cap_lo = x_circ_lo
        x_cap_hi = 1.0 if c2 <= cos_th else x_circ_hi
    else:
        x_cap_hi = x_circ_hi
        x_cap_lo = -1.0 if c2 <= -cos_th else x_circ_lo

    xL = max(c1, x_cap_lo)
    xR = min(1.0, x_cap_hi)
    if xL >= xR - 1e-15:
        return 0.0

    # Check if y_min(x) hits -sqrt(1-x^2) at x_kink = x_circ_hi (which happens iff cos_th > 0 and c2 < cos_th and x_circ_hi > xL)!
    total = 0.0
    if cos_th > 0 and c2 < cos_th and x_circ_hi < xR:
        # On [max(xL, x_circ_hi), 1.0]: full vertical slice y in [-sqrt(1-x^2), sqrt(1-x^2)] -> just p1(max(xL, x_circ_hi))!
        x_split = max(xL, x_circ_hi)
        total += _p1_gl(x_split)
        xR = x_split
        if xL >= xR - 1e-15:
            return total

    # Integrate on [xL, xR] using 64-point Gauss-Legendre!
    half = 0.5 * (xR - xL)
    mid = 0.5 * (xR + xL)
    xs = half * GL_X + mid
    sq = np.sqrt(np.maximum(0.0, 1.0 - xs * xs))
    ymin = (c2 - xs * cos_th) / sin_th
    ts = np.clip(ymin / sq, -1.0, 1.0)
    vals = ((1.0 - xs * xs) ** 30.5) * I30_vec(ts)
    total += float(((n - 2) / (2.0 * math.pi)) * half * np.sum(GL_W * vals))
    return total

# Sanity cross-check of p2_general_f64:
# 1. At cos_th = 0, p2(c1, c2, 0) vs symmetric check, and at c1 = c2 = 0, p2(0, 0, cos_th) = (pi - th)/(2*pi)!
for th_deg in (30, 60, 90, 120, 150):
    th = math.radians(th_deg)
    got = p2_general_f64(1e-12, 1e-12, math.cos(th))
    exp = (math.pi - th) / (2.0 * math.pi)
    assert abs(got - exp) < 1e-10, f"Mismatch at {th_deg}deg: got={got}, exp={exp}"
# 2. Symmetry check p2(c1, c2, cos) == p2(c2, c1, cos)
for ct in (-0.3, 0.0, 0.2, 0.5, 0.8):
    v1 = p2_general_f64(0.55, 0.70, ct)
    v2 = p2_general_f64(0.70, 0.55, ct)
    assert abs(v1 - v2) < 1e-15
print("[PASS] p1_f64 and p2_general_f64 passed exact analytic & symmetry cross-checks!")

# =========================================================================
# Setup exact 7-design moment constraints for (R_48, R_48) pair counts!
# Per w in R_48, unknowns are x_k = n_{k/12} (each sign, so 2*x_k total for k=1..6) and x_0 = n_0.
# Known: n_1 (cos=+-1) = 1 (total 2), n_8 (cos=+-2/3) = 13338 (total 26676), n_7 (cos=+-7/12) = 0!
# =========================================================================
n8_exact = 13338
cos_48 = [k / 12.0 for k in range(7)]  # k = 0, 1, 2, 3, 4, 5, 6
# Moments sum_{v in R_48} cos^{2d} = M_{2d}:
# M_0 = N48, M_2 = N48/64, M_4 = 3*N48/(64*66), M_6 = 15*N48/(64*66*68)
# Subtract +-w (2 * 1^{2d}) and +-cos(2/3) (2 * 13338 * (2/3)^{2d}):
A_eq = np.zeros((4, 7), dtype=np.float64)
b_eq = np.zeros(4, dtype=np.float64)
# Scale variables by 1/N48 so LP is numerically well-conditioned!
rhs_ratios = [1.0, 1.0/64.0, 3.0/(64.0*66.0), 15.0/(64.0*66.0*68.0)]
for row, deg in enumerate((0, 2, 4, 6)):
    for k in range(7):
        mult = 1.0 if k == 0 else 2.0
        A_eq[row, k] = mult * (cos_48[k] ** deg)
    known = (2.0 * (1.0 ** deg) + 2.0 * n8_exact * ((2.0 / 3.0) ** deg)) / N48
    b_eq[row] = rhs_ratios[row] - known

def solve_E2_48_48_lp(c2):
    """Return (E2_22_min, E2_22_max, E2_22_known_cos23) for R_48 at cap height c2."""
    p2_known = p2_general_f64(c2, c2, 2.0 / 3.0) + p2_general_f64(c2, c2, -2.0 / 3.0)
    # Note: E2_22 = (N48 / 2) * sum_{w' != +-w} p2(c2, c2, cos)
    # Using scaled vars y_k = x_k / N48:
    # sum_{k=0..6} (p2(k/12) + p2(-k/12) if k>0 else p2(0)) * (N48 * y_k)
    obj = np.zeros(7, dtype=np.float64)
    obj[0] = p2_general_f64(c2, c2, 0.0)
    for k in range(1, 7):
        obj[k] = p2_general_f64(c2, c2, cos_48[k]) + p2_general_f64(c2, c2, -cos_48[k])
    if np.max(obj) == 0.0:
        e_known = 0.5 * N48 * n8_exact * p2_known
        return e_known, e_known, e_known
    # Rescale obj by 1/max(obj) for LP numerical stability!
    sc = float(np.max(obj))
    res_max = linprog(-(obj / sc), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    res_min = linprog(+(obj / sc), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    assert res_max.success and res_min.success, f"LP failed at c2={c2}: {res_max.message}, {res_min.message}"
    val_max = (-res_max.fun) * sc * (0.5 * N48 * N48) + 0.5 * N48 * n8_exact * p2_known
    val_min = (+res_min.fun) * sc * (0.5 * N48 * N48) + 0.5 * N48 * n8_exact * p2_known
    return val_min, val_max, 0.5 * N48 * n8_exact * p2_known

# Quick profile print across key t values!
print("\n=== DIAGNOSTIC PROFILE ACROSS t = r^2 in [3.2, 4.6] ===")
print(f"{'t':>5s} | {'E1_32':>9s} {'E1_48':>9s} {'E1_56':>9s} | {'P_in(R32)':>9s} | {'P_in(2sh MAX)':>13s} {'P_in(2sh MIN)':>13s} | {'E2_22 max/min':>13s}")

def best_1shell_union_lb(E1, E2):
    if E1 <= 0: return 0.0
    k_opt = max(1, int(math.floor(2.0 * E2 / E1)) + 1)
    best = (E1 * E1) / (E1 + 2.0 * E2)
    for kk in (1, max(1, k_opt - 1), k_opt, k_opt + 1):
        v = (2.0 / (kk + 1)) * E1 - (2.0 / (kk * (kk + 1))) * E2
        if v > best: best = v
    return min(1.0, max(0.0, best))

def best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22):
    """
    Max over:
      1. Single-shell R_32 DS
      2. Single-shell R_48 DS
      3. Optimal 2x2 weighted Cauchy-Schwarz over lambda >= 0:
         (E1_1 + lam*E1_2)^2 / ( (E1_1 + 2*E2_11) + 2*lam*E2_12 + lam^2*(E1_2 + 2*E2_22) )
      4. Integer-weighted Dawson-Sankoff Z = a*N1 + b*N2 for (a,b) in small integer ratios + unweighted (1,1)!
    """
    best = max(best_1shell_union_lb(E1_1, E2_11), best_1shell_union_lb(E1_2, E2_22))
    if E1_1 > 0 and E1_2 > 0:
        # Optimal continuous lambda for Cauchy-Schwarz:
        # b = [E1_1, E1_2], M = [[M11, M12], [M12, M22]]
        M11 = E1_1 + 2.0 * E2_11
        M12 = E2_12
        M22 = E1_2 + 2.0 * E2_22
        det = M11 * M22 - M12 * M12
        if det > 0:
            w1 = M22 * E1_1 - M12 * E1_2
            w2 = -M12 * E1_1 + M11 * E1_2
            if w1 > 0 and w2 > 0:
                val = (w1 * E1_1 + w2 * E1_2)
                # Wait: (w^T b)^2 / (w^T M w) = (b^T M^{-1} b) when w = M^{-1} b!
                cs2 = (M22 * E1_1 * E1_1 - 2.0 * M12 * E1_1 * E1_2 + M11 * E1_2 * E1_2) / det
                if cs2 > best: best = cs2
        # Integer-weighted Dawson-Sankoff: Z = a*N1 + b*N2, E[Z] = a*E1_1 + b*E1_2,
        # E[Z^2] = a^2*(E1_1 + 2*E2_11) + 2*a*b*E2_12 + b^2*(E1_2 + 2*E2_22)
        for a, b in [(1,1), (1,2), (2,1), (1,3), (3,1), (2,3), (3,2), (1,4), (4,1), (1,5), (5,1), (1,8), (8,1)]:
            EZ = a * E1_1 + b * E1_2
            EZ2 = a * a * M11 + 2.0 * a * b * M12 + b * b * M22
            if EZ <= 0: continue
            # Optimal k for ((2k+1)*EZ - EZ2) / (k*(k+1)):
            # Differentiate / evaluate around k = floor(EZ2 / EZ)!
            # Note: valid for ALL k >= 1 because (Z-k)(Z-k-1) >= 0 for ALL integer Z >= 1!
            # Wait: check monotonicity in E1_1, E1_2! Coeff of E1_1 is ((2k+1)*a - a^2)/(k*(k+1)) >= 0 iff 2k+1 >= a!
            k_c = max(1, int(math.floor(EZ2 / EZ)))
            for kk in (1, max(1, k_c - 1), k_c, k_c + 1):
                if 2 * kk + 1 >= max(a, b):
                    v = ((2 * kk + 1) * EZ - EZ2) / (kk * (kk + 1))
                    if v > best: best = v
    return min(1.0, max(0.0, best))

for t in [3.2, 3.4, 3.6, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6]:
    r = math.sqrt(t)
    c1, c2, c3 = h1 / r, h2 / r, h3 / r
    E1_1 = tau * p1_f64(c1)
    E1_2 = N48 * p1_f64(c2)
    E1_3 = N56 * p1_f64(c3)
    E2_11 = 0.5 * tau * sum(mult * p2_general_f64(c1, c1, ct) for ct, mult in R32_pairs)
    E2_12 = tau * sum(mult * p2_general_f64(c1, c2, ct) for ct, mult in R32_R48_per_u)
    E2_22_min, E2_22_max, _ = solve_E2_48_48_lp(c2)
    pin_1 = 1.0 - best_1shell_union_lb(E1_1, E2_11)
    pin_2max = 1.0 - best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_max)
    pin_2min = 1.0 - best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_min)
    ratio = E2_22_max / E2_22_min if E2_22_min > 0 else 1.0
    print(f"{t:5.2f} | {E1_1:9.3e} {E1_2:9.3e} {E1_3:9.3e} | {pin_1:9.6f} | {pin_2max:13.6f} {pin_2min:13.6f} | {ratio:13.3f}")

# Now integrate G_lb across a 240-step grid on [h1^2, 4.8]!
t_grid = list(np.linspace(h1_sq, 3.4, 41)) + list(np.linspace(3.4, 4.6, 241))[1:] + list(np.linspace(4.6, 5.2, 31))[1:]
F_pack = kappa_64 * (h1_sq ** 32)
F1 = [F_pack]; F2_max = [F_pack]; F2_min = [F_pack]; F2_zero22 = [F_pack]

for idx in range(len(t_grid) - 1):
    tk, tk1 = t_grid[idx], t_grid[idx + 1]
    dVol = kappa_64 * (tk1 ** 32 - tk ** 32)
    if idx == 0:
        p1_in = p2max_in = p2min_in = p2z_in = 1.0
    else:
        r = math.sqrt(tk)
        c1, c2 = h1 / r, h2 / r
        E1_1 = tau * p1_f64(c1)
        E1_2 = N48 * p1_f64(c2)
        E2_11 = 0.5 * tau * sum(mult * p2_general_f64(c1, c1, ct) for ct, mult in R32_pairs)
        E2_12 = tau * sum(mult * p2_general_f64(c1, c2, ct) for ct, mult in R32_R48_per_u)
        E2_22_min, E2_22_max, _ = solve_E2_48_48_lp(c2)
        p1_in = 1.0 - best_1shell_union_lb(E1_1, E2_11)
        p2max_in = 1.0 - best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_max)
        p2min_in = 1.0 - best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, E2_22_min)
        # Also test naive independent Poisson upper ceiling for R_48: E2_22 = 0.5 * E1_2^2!
        p2z_in = 1.0 - best_2shell_union_lb(E1_1, E1_2, E2_11, E2_12, 0.5 * E1_2 * E1_2)
    F1.append(min(1.0, F1[-1] + p1_in * dVol))
    F2_max.append(min(1.0, F2_max[-1] + p2max_in * dVol))
    F2_min.append(min(1.0, F2_min[-1] + p2min_in * dVol))
    F2_zero22.append(min(1.0, F2_zero22[-1] + p2z_in * dVol))

def integrate_G(F_arr):
    int_ball = h1_sq - kappa_64 * (h1_sq ** 33) / 33.0
    int_tail = sum((1.0 - F_arr[k + 1]) * (t_grid[k + 1] - t_grid[k]) for k in range(len(t_grid) - 1))
    return (int_ball + int_tail) / 64.0

G_1 = integrate_G(F1)
G_2max = integrate_G(F2_max)
G_2min = integrate_G(F2_min)
G_2indep = integrate_G(F2_zero22)
G_ZADOR = 0.0625259560778309
G_CS = 0.06216059347575978
print("\n=== TRACK 1 FLOAT64 TRIAGE SUMMARY ===")
print(f"  Single-shell R_32 baseline  : G >= {G_1:.8f}  (vs 0.06224054 certified 85-dps)")
print(f"  2-shell (7-design WORST LP) : G >= {G_2max:.8f}  (delta vs 1-shell: {G_2max - G_1:+.8f}, vs Zador: {G_2max - G_ZADOR:+.8f})")
print(f"  2-shell (7-design BEST  LP) : G >= {G_2min:.8f}  (delta vs 1-shell: {G_2min - G_1:+.8f}, vs Zador: {G_2min - G_ZADOR:+.8f})")
print(f"  2-shell (indep E2_22=E1^2/2): G >= {G_2indep:.8f}  (delta vs 1-shell: {G_2indep - G_1:+.8f}, vs Zador: {G_2indep - G_ZADOR:+.8f})")
print(f"  Benchmarks: G_CS(64) = {G_CS:.8f}, G_Zador(64) = {G_ZADOR:.8f}, G_MC(BW_64) = 0.0632820")
