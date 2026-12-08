#!/usr/bin/env python3
"""
Track 1 Certified 85-dps Outward-Rounded Zero-MC 2-Shell Lower Bound on G(BW_64):
  - Uses exact R_32 (9,694,080) and R_48 (89,754,255,360) shells of BW_64
    (certified independently via M_32^+(Gamma_0(2)) = C[theta_D4, Delta_2] AND exact RM(2,6)->RM(3,6) split WE!)
  - Uses exact R_32-R_32 pair counts (5208, 666624, 2097152, 4156110)
  - Uses exact R_32-R_48 cross-shell pair counts (666624, 0, 123492096, 1365245952, 8137479168, 20478689280, 29543109120)
  - Uses ZERO-TRUST LP WEAK DUALITY directly in 85-dps mpmath.iv for R_48-R_48 intra-shell pairs
    (with exact n_{2/3} = 13,338 and exact n_{7/12} = 0 from Cao et al. norm-40 exclusion + spherical 7-design moments!)
  - Uses ZERO-TRUST 85-dps certified 2-variable Boros-Prekopa + weighted Cauchy-Schwarz + integer Dawson-Sankoff
  - Uses exact outward-rounded Prekopa-Leindler log-concave midpoint integration for general unequal-cap p2(64, c1, c2, cos_th)
  - Uses exact analytic within-interval Vol integration of F_ub(t) (zero step-function discretization slack!)
"""
from fractions import Fraction
import json
from math import comb, factorial
from pathlib import Path
import time
import mpmath as mp
import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path(__file__).resolve().parent
_cross_path = OUT_DIR / "bw64_exact_shell_and_cross_pairs.json"
if not _cross_path.exists():
    _cross_path = OUT_DIR / "receipts" / "bw64_exact_shell_and_cross_pairs.json"
cross_data = json.loads(_cross_path.read_text())

n = 64
m_dim = (n - 4) // 2  # 30
tau = 9694080
N48 = 89754255360
n8_48_exact = 13338

mp.mp.dps = 90
iv = mp.iv
iv.dps = 85

h1_sq = iv.sqrt(iv.mpf(2))
h1 = iv.sqrt(h1_sq)
h2_sq = (iv.mpf(3) / iv.mpf(2)) * h1_sq
h2 = iv.sqrt(h2_sq)
kappa_64 = (iv.pi ** 32) / iv.mpf(factorial(32))

COEFFS_Im = [iv.mpf(comb(m_dim, j) * ((-1) ** j) * (1 << (m_dim - j))) / iv.mpf(m_dim + j + 1) for j in range(m_dim + 1)]
COEFFS_Im1 = [iv.mpf(comb(m_dim - 1, j) * ((-1) ** j) * (1 << (m_dim - 1 - j))) / iv.mpf(m_dim + j) for j in range(m_dim)]

# Exact I_m(0) = (2m)!! / (2m+1)!!
def exact_I0_frac(m_ord):
    num = 1; den = 1
    for k in range(1, m_ord + 1):
        num *= 2 * k
        den *= 2 * k + 1
    return Fraction(num, den)

I_m_0_iv = iv.mpf(exact_I0_frac(m_dim).numerator) / iv.mpf(exact_I0_frac(m_dim).denominator)
I_m1_0_iv = iv.mpf(exact_I0_frac(m_dim - 1).numerator) / iv.mpf(exact_I0_frac(m_dim - 1).denominator)

NORM_P1 = iv.mpf(1)
for k in range(1, n // 2):
    NORM_P1 = NORM_P1 * iv.mpf(2 * k) / iv.mpf(2 * k - 1)
NORM_P1 = NORM_P1 / iv.pi

def eval_I_pos(coeffs, m_ord, t):
    """Evaluate I_{m_ord}(t) = int_t^1 (1-s^2)^{m_ord} ds for t in [0, 1] without cancellation."""
    u = iv.mpf(1) - t
    s = iv.mpf(0)
    up = iv.mpf(1)
    for c in coeffs:
        s += c * up
        up *= u
    return (u ** (m_ord + 1)) * s

def eval_I_any(coeffs, m_ord, I0_val, t):
    """Evaluate I_{m_ord}(t) for any t in (-1, 1) without cancellation."""
    if t.a >= 0:
        return eval_I_pos(coeffs, m_ord, t)
    if t.b <= 0:
        return iv.mpf(2) * I0_val - eval_I_pos(coeffs, m_ord, -t)
    # t straddles 0: split monotonically (I is decreasing) -> [I(t.b), I(t.a)]
    lo = eval_I_pos(coeffs, m_ord, iv.mpf(t.b))
    hi = iv.mpf(2) * I0_val - eval_I_pos(coeffs, m_ord, iv.mpf(-t.a))
    return iv.mpf([lo.a, hi.b])

def p1_sphere_iv(c):
    """Exact outward-rounded enclosure of spherical cap measure p1(64, c) for c in (0, 1)."""
    if c.a >= 1:
        return iv.mpf(0)
    if c.b >= 1:
        # c straddles 1: return [0, p1(c.a)]
        hi = p1_sphere_iv(iv.mpf(c.a))
        return iv.mpf([0, hi.b])
    s2 = iv.mpf(1) - c * c
    s = iv.sqrt(s2)
    J = iv.atan2(s, c)
    s_pow = s
    for k in range(1, n // 2):
        J = (iv.mpf(2 * k - 1) * J - s_pow * c) / iv.mpf(2 * k)
        s_pow *= s2
    return J * NORM_P1

def p2_equal_prekopa_iv(c, cos_th, n_sub=16):
    """Paper #4 eq. (19) rotated Prekopa-Leindler upper bound for equal caps c1 == c2 == c."""
    if float(cos_th.b) <= -1.0 + 1e-40:
        return iv.mpf(0)
    c_lo = iv.mpf(c.a)
    ct_hi = iv.mpf(cos_th.b)
    cos_a = iv.sqrt((iv.mpf(1) + ct_hi) / iv.mpf(2))
    if c_lo.a >= cos_a.b:
        return iv.mpf(0)
    sin_a = iv.sqrt((iv.mpf(1) - ct_hi) / iv.mpf(2))
    tan_a = sin_a / cos_a

    def f_and_lam(xi):
        omx2 = iv.mpf(1) - xi * xi
        sq = iv.sqrt(omx2)
        t = xi * tan_a / sq
        Im = eval_I_pos(COEFFS_Im, m_dim, t)
        fval = (omx2 ** m_dim) * sq * Im
        u_b = iv.mpf(1) - xi * xi / (cos_a * cos_a)
        Im1 = eval_I_pos(COEFFS_Im1, m_dim - 1, t)
        fp = -tan_a * (u_b ** m_dim) - iv.mpf(2 * m_dim) * xi * (omx2 ** (m_dim - 1)) * sq * Im1
        return fval, fp / fval

    L = cos_a - c_lo
    dx = L / iv.mpf(n_sub)
    total_ub = iv.mpf(0)
    for j in range(n_sub):
        xa = c_lo + iv.mpf(j) * dx
        xb = c_lo + iv.mpf(j + 1) * dx
        xm = (xa + xb) / iv.mpf(2)
        fa, _ = f_and_lam(xa)
        ub_mono = fa * dx
        fm, lam = f_and_lam(xm)
        z = lam * dx / iv.mpf(2)
        if float(abs(z.a)) < 1e-20 and float(abs(z.b)) < 1e-20:
            sh_over_z = iv.mpf(1) + z * z / iv.mpf(6) + iv.mpf('1e-35')
        else:
            sh_over_z = (iv.exp(z) - iv.exp(-z)) / (iv.mpf(2) * z)
        ub_lc = fm * dx * sh_over_z
        total_ub += (ub_lc if ub_lc.b < ub_mono.b else ub_mono)
    return (iv.mpf(n - 2) / iv.pi) * total_ub

def p2_general_prekopa_iv(c1, c2, cos_th, n_sub=16):
    """
    Rigorous 85-dps outward-rounded UPPER bound on p2(64, c1, c2, cos_th) for arbitrary
    c1, c2 in (0, 1) and cos_th in (-1, 1) via Prekopa-Leindler log-concavity of the 1D marginal g(x)!
    """
    if float(cos_th.b) <= -1.0 + 1e-40:
        return iv.mpf(0)
    # Monotonicity: p2 is decreasing in c1, c2 and increasing in cos_th -> take outward point bounds!
    a1 = iv.mpf(c1.a)
    a2 = iv.mpf(c2.a)
    ct = iv.mpf(cos_th.b)
    if a1.a >= 1 or a2.a >= 1:
        return iv.mpf(0)
    if a1.a < a2.a:
        a1, a2 = a2, a1  # enforce a1 >= a2 > 0
    if ct.b >= 1:
        return p1_sphere_iv(a1)
    st = iv.sqrt(iv.mpf(1) - ct * ct)
    cot_th = ct / st
    disc = st * iv.sqrt(iv.mpf(1) - a2 * a2)
    x_circ_lo = a2 * ct - disc
    x_circ_hi = a2 * ct + disc

    total = iv.mpf(0)
    if ct.a >= 0:
        # Cap 2 x-projection: [x_circ_lo, 1] if a2 <= ct else [x_circ_lo, x_circ_hi]
        if a2.b <= ct.a:
            # Full-slice tail on [max(a1, x_circ_hi), 1]
            if a1.a >= x_circ_hi.b:
                return p1_sphere_iv(a1)
            x_split = a1 if a1.a >= x_circ_hi.b else x_circ_hi
            total += p1_sphere_iv(iv.mpf(x_split.a))  # outward upper bound!
            xL = a1 if a1.a >= x_circ_lo.b else x_circ_lo
            xR = x_split
        else:
            if a1.a >= x_circ_hi.b:
                return iv.mpf(0)
            xL = a1 if a1.a >= x_circ_lo.b else x_circ_lo
            xR = x_circ_hi
    else:
        # ct < 0: a1 > 0 >= x_circ_lo always!
        if a1.a >= x_circ_hi.b:
            return iv.mpf(0)
        xL = a1
        xR = x_circ_hi

    if xL.a >= xR.b:
        return total

    # Integrate g(x) = (1-x^2)^{m+1/2} I_m(y_min(x)/sqrt(1-x^2)) on [xL, xR]
    # Note: g is strictly log-concave on (xL, xR) by Prekopa's theorem!
    # For every subinterval [xa, xb] of width dx, integral <= g(xm) * dx * sinh(lam*dx/2)/(lam*dx/2).
    def g_and_lam(x):
        omx2 = iv.mpf(1) - x * x
        sq = iv.sqrt(omx2)
        ymin = (a2 - x * ct) / st
        t = ymin / sq
        Im = eval_I_any(COEFFS_Im, m_dim, I_m_0_iv, t)
        gval = (omx2 ** m_dim) * sq * Im
        # g'(x) = cot_th * (1 - x^2 - ymin^2)^m - 2*m*x * (1 - x^2)^{m-1/2} * I_{m-1}(t)
        rad2 = omx2 - ymin * ymin
        Im1 = eval_I_any(COEFFS_Im1, m_dim - 1, I_m1_0_iv, t)
        gp = cot_th * (rad2 ** m_dim) - iv.mpf(2 * m_dim) * x * (omx2 ** (m_dim - 1)) * sq * Im1
        return gval, gp / gval

    L = xR - xL
    dx = L / iv.mpf(n_sub)
    body_ub = iv.mpf(0)
    for j in range(n_sub):
        xa = xL + iv.mpf(j) * dx
        xb = xL + iv.mpf(j + 1) * dx
        xm = (xa + xb) / iv.mpf(2)
        gm, lam = g_and_lam(xm)
        z = lam * dx / iv.mpf(2)
        if float(abs(z.a)) < 1e-20 and float(abs(z.b)) < 1e-20:
            sh_over_z = iv.mpf(1) + z * z / iv.mpf(6) + iv.mpf('1e-35')
        else:
            sh_over_z = (iv.exp(z) - iv.exp(-z)) / (iv.mpf(2) * z)
        body_ub += gm * dx * sh_over_z
    total += (iv.mpf(n - 2) / (iv.mpf(2) * iv.pi)) * body_ub
    return total

# Quick self-test of p2_general_prekopa_iv vs p2_equal_prekopa_iv!
for ct_str in ("0.5", "0.25", "0.125", "0.0", "-0.125"):
    c_test = h1 / iv.mpf('2.0')
    ct_iv = iv.mpf(ct_str)
    v_eq = p2_equal_prekopa_iv(c_test, ct_iv, n_sub=20)
    v_ge = p2_general_prekopa_iv(c_test, c_test, ct_iv, n_sub=20)
    rel = abs(float(v_ge.b) - float(v_eq.b)) / max(float(v_eq.b), 1e-30)
    assert rel < 1e-3, f"Self-test mismatch at cos={ct_str}: eq={v_eq.b}, ge={v_ge.b}, rel={rel}"
print("[PASS] 85-dps p2_general_prekopa_iv matches rotated p2_equal_prekopa_iv across all cosines!", flush=True)

# =========================================================================
# Exact Pair Tables & Exact 7-Design LP Constraints for (R_48, R_48)
# =========================================================================
R32_pairs = [
    (iv.mpf(1) / iv.mpf(2), 5208),
    (iv.mpf(1) / iv.mpf(4), 666624),
    (iv.mpf(1) / iv.mpf(8), 2097152),
    (iv.mpf(0),             4156110),
    (iv.mpf(-1) / iv.mpf(8), 2097152),
    (iv.mpf(-1) / iv.mpf(4), 666624),
    (iv.mpf(-1) / iv.mpf(2), 5208),
]

sqrt6_iv = iv.sqrt(iv.mpf(6))
R32_R48_per_u = []
for k_str, cnt in cross_data["R32_R48_per_u"].items():
    k = int(k_str)
    if k == 0:
        R32_R48_per_u.append((iv.mpf(0), cnt))
    else:
        c_pos = iv.mpf(k) / (iv.mpf(4) * sqrt6_iv)
        R32_R48_per_u.append((c_pos, cnt))
        R32_R48_per_u.append((-c_pos, cnt))

# Exact rational RHS B_d (d = 0, 1, 2, 3) for (R_48, R_48) per w in R_48:
# sum_{k=0..6} mult_k * (k/12)^{2d} * x_k = B_d
rhs_fracs = [
    Fraction(N48, 1) - 2 - 2 * n8_48_exact,
    Fraction(N48, 64) - 2 - 2 * n8_48_exact * Fraction(4, 9),
    Fraction(3 * N48, 64 * 66) - 2 - 2 * n8_48_exact * Fraction(16, 81),
    Fraction(15 * N48, 64 * 66 * 68) - 2 - 2 * n8_48_exact * Fraction(64, 729),
]
B_iv = [iv.mpf(fr.numerator) / iv.mpf(fr.denominator) for fr in rhs_fracs]

# Precompute float64 LP matrices for finding candidate dual vectors (zero trust: certified in 85-dps iv!)
cos48_f64 = [k / 12.0 for k in range(7)]
cos48_iv = [iv.mpf(k) / iv.mpf(12) for k in range(7)]
A_eq_f64 = np.zeros((4, 7), dtype=np.float64)
for row, deg in enumerate((0, 2, 4, 6)):
    for k in range(7):
        A_eq_f64[row, k] = (1.0 if k == 0 else 2.0) * (cos48_f64[k] ** deg)
b_eq_f64 = np.array([float(fr) / N48 for fr in rhs_fracs], dtype=np.float64)

def certified_E2_22_ub_iv(c2, n_sub=12):
    """
    100% ZERO-TRUST 85-dps certified UPPER bound on E2^{(22)}(rho) = (N48/2) * sum_{w' != +-w} p2(c2, c2, cos)
    via LP weak duality certified directly in 85-dps mpmath.iv!
    """
    # Exact known term at cos = +-2/3 (n_8 = 13,338):
    p2_23 = p2_equal_prekopa_iv(c2, iv.mpf(2) / iv.mpf(3), n_sub=n_sub) + p2_equal_prekopa_iv(c2, iv.mpf(-2) / iv.mpf(3), n_sub=n_sub)
    # Compute 85-dps upper bounds P_k for k = 0..6:
    P_iv = [iv.mpf(0)] * 7
    P_iv[0] = p2_equal_prekopa_iv(c2, iv.mpf(0), n_sub=n_sub)
    for k in range(1, 7):
        P_iv[k] = p2_equal_prekopa_iv(c2, cos48_iv[k], n_sub=n_sub) + p2_equal_prekopa_iv(c2, -cos48_iv[k], n_sub=n_sub)
    P_f64 = np.array([float(P_iv[k].b) for k in range(7)], dtype=np.float64)
    sc = float(np.max(P_f64))
    if sc <= 0.0:
        return (iv.mpf(N48) / iv.mpf(2)) * iv.mpf(n8_48_exact) * p2_23

    # Solve dual LP in float64 to obtain candidate dual vector y = (y0, y1, y2, y3):
    # Primal: max P^T x s.t. A_eq x = B, x >= 0
    # Dual:   min B^T y s.t. A_eq^T y >= P
    res_dual = linprog(b_eq_f64, A_ub=-A_eq_f64.T, b_ub=-(P_f64 / sc), bounds=(None, None), method="highs")
    if res_dual.success:
        y_cand = [iv.mpf(str(float(val))) * iv.mpf(str(sc)) for val in res_dual.x]
    else:
        # Fallback trivial dual: y0 = max(P_0, max_{k>=1} P_k / 2), y1=y2=y3=0
        y0_fb = max(float(P_iv[0].b), max(float(P_iv[k].b) / 2.0 for k in range(1, 7)))
        y_cand = [iv.mpf(str(y0_fb)), iv.mpf(0), iv.mpf(0), iv.mpf(0)]

    # ZERO-TRUST 85-dps certification & repair of dual feasibility!
    # Need: y0 >= P_0 AND 2*(y0 + y1*c^2 + y2*c^4 + y3*c^6) >= P_k for k=1..6!
    max_viol = iv.mpf(0)
    r0 = iv.mpf(P_iv[0].b) - y_cand[0]
    if r0.b > max_viol.b:
        max_viol = iv.mpf(r0.b)
    for k in range(1, 7):
        ck2 = cos48_iv[k] * cos48_iv[k]
        lhs_k = iv.mpf(2) * (y_cand[0] + y_cand[1] * ck2 + y_cand[2] * (ck2 ** 2) + y_cand[3] * (ck2 ** 3))
        rk = (iv.mpf(P_iv[k].b) - lhs_k) / iv.mpf(2)
        if rk.b > max_viol.b:
            max_viol = iv.mpf(rk.b)
    y0_cert = y_cand[0] + max_viol + iv.mpf('1e-75')
    # Re-verify ALL 7 inequalities strictly in 85-dps iv with zero slack!
    assert y0_cert.a >= P_iv[0].b
    for k in range(1, 7):
        ck2 = cos48_iv[k] * cos48_iv[k]
        lhs_k = iv.mpf(2) * (y0_cert + y_cand[1] * ck2 + y_cand[2] * (ck2 ** 2) + y_cand[3] * (ck2 ** 3))
        assert lhs_k.a >= P_iv[k].b
    # Certified upper bound on per-w sum_{k=0..6} P_k x_k:
    dual_obj = y0_cert * B_iv[0] + y_cand[1] * B_iv[1] + y_cand[2] * B_iv[2] + y_cand[3] * B_iv[3]
    assert dual_obj.b >= 0
    return (iv.mpf(N48) / iv.mpf(2)) * (iv.mpf(n8_48_exact) * p2_23 + iv.mpf(dual_obj.b))

# =========================================================================
# Zero-Trust 85-dps 2-Variable Boros-Prekopa + Weighted CS + DS Union LB
# =========================================================================
GRID_BP = [(n1, n2) for n1 in range(25) for n2 in range(25) if (n1, n2) != (0, 0)]
A_BP_F64 = np.array([[n1, n2, -n1*(n1-1), -n1*n2, -n2*(n2-1)] for (n1, n2) in GRID_BP], dtype=np.float64)
b_BP_F64 = np.ones(len(GRID_BP), dtype=np.float64)

def certified_1shell_union_lb_iv(E1_lo, E2_hi):
    if float(E1_lo.a) <= 0:
        return iv.mpf(0)
    k_opt = max(1, int(mp.floor(2 * mp.mpf(E2_hi.b) / mp.mpf(E1_lo.a))) + 1)
    best = (E1_lo * E1_lo) / (E1_lo + iv.mpf(2) * E2_hi)
    for kk in (1, max(1, k_opt - 1), k_opt, k_opt + 1):
        val = (iv.mpf(2) / iv.mpf(kk + 1)) * E1_lo - (iv.mpf(2) / iv.mpf(kk * (kk + 1))) * E2_hi
        if val.a > best.a:
            best = val
    return best

def certified_2shell_union_lb_iv(E1_1, E1_2, E2_11, E2_12, E2_22):
    r"""
    100% ZERO-TRUST 85-dps certified LOWER bound on P(N1 + N2 >= 1) using:
      - 1-shell R_32 DS
      - 1-shell R_48 DS
      - 2-variable Cauchy-Schwarz with certified non-negative weights (w1, w2)
      - 2-variable integer-weighted Dawson-Sankoff Z = a*N1 + b*N2
      - 2-variable Boros-Prekopa LP certified over ALL (n1, n2) in Z_{>=0}^2 \ {(0,0)} in 85-dps iv!
    """
    e1_1 = iv.mpf(E1_1.a)
    e1_2 = iv.mpf(E1_2.a)
    e2_11 = iv.mpf(E2_11.b)
    e2_12 = iv.mpf(E2_12.b)
    e2_22 = iv.mpf(E2_22.b)

    best = certified_1shell_union_lb_iv(e1_1, e2_11)
    b2 = certified_1shell_union_lb_iv(e1_2, e2_22)
    if b2.a > best.a:
        best = b2

    if float(e1_1.a) <= 0 or float(e1_2.a) <= 0:
        return best

    # 1. Weighted Cauchy-Schwarz with exact nonnegative (w1, w2):
    # Note: for ANY w1, w2 >= 0, (w1*E1_1 + w2*E1_2)^2 / (w1^2*(E1_1 + 2*E2_11) + 2*w1*w2*E2_12 + w2^2*(E1_2 + 2*E2_22))
    # Wait: E[X^2] has E1_1 and E1_2 in denominator too! So use UPPER endpoints E1_1.b, E1_2.b in denominator
    # and LOWER endpoints E1_1.a, E1_2.a in numerator! (100% rigorous!)
    M11_hi = iv.mpf(E1_1.b) + iv.mpf(2) * e2_11
    M12_hi = e2_12
    M22_hi = iv.mpf(E1_2.b) + iv.mpf(2) * e2_22
    m11f, m12f, m22f = float(M11_hi.b), float(M12_hi.b), float(M22_hi.b)
    b1f, b2f = float(e1_1.a), float(e1_2.a)
    detf = m11f * m22f - m12f * m12f
    if detf > 0:
        w1f = m22f * b1f - m12f * b2f
        w2f = -m12f * b1f + m11f * b2f
        if w1f > 0 and w2f > 0:
            w1 = iv.mpf(str(w1f)); w2 = iv.mpf(str(w2f))
            num = (w1 * e1_1 + w2 * e1_2) ** 2
            den = w1 * w1 * M11_hi + iv.mpf(2) * w1 * w2 * M12_hi + w2 * w2 * M22_hi
            cs_val = num / den
            if cs_val.a > best.a:
                best = cs_val

    # 2. Integer-weighted Dawson-Sankoff Z = a*N1 + b*N2:
    # Exact coeff of E1_1 is ((2k+1)a - a^2)/(k(k+1)), coeff of E1_2 is ((2k+1)b - b^2)/(k(k+1)).
    # Both >= 0 whenever 2k+1 >= max(a, b)!
    for a, b in ((1,1), (1,2), (2,1), (1,3), (3,1), (2,3), (3,2)):
        ezf = a * b1f + b * b2f
        ez2f = a * a * m11f + 2.0 * a * b * m12f + b * b * m22f
        k_c = max(1, int(ez2f // ezf))
        for kk in (1, max(1, k_c - 1), k_c, k_c + 1):
            if 2 * kk + 1 >= max(a, b):
                c1_coeff = iv.mpf((2 * kk + 1) * a - a * a) / iv.mpf(kk * (kk + 1))
                c2_coeff = iv.mpf((2 * kk + 1) * b - b * b) / iv.mpf(kk * (kk + 1))
                v = (c1_coeff * e1_1 + c2_coeff * e1_2
                     - (iv.mpf(2 * a * a) / iv.mpf(kk * (kk + 1))) * e2_11
                     - (iv.mpf(2 * a * b) / iv.mpf(kk * (kk + 1))) * e2_12
                     - (iv.mpf(2 * b * b) / iv.mpf(kk * (kk + 1))) * e2_22)
                if v.a > best.a:
                    best = v

    # 3. Zero-Trust 85-dps certified 2-variable Boros-Prekopa LP!
    c_lp = -np.array([b1f, b2f, -2.0*float(e2_11.b), -float(e2_12.b), -2.0*float(e2_22.b)], dtype=np.float64)
    res_bp = linprog(c_lp, A_ub=A_BP_F64, b_ub=b_BP_F64, bounds=(0, None), method="highs")
    if res_bp.success:
        x_lp = [max(0.0, float(z)) for z in res_bp.x]
        a1, a2, b11, b12, b22 = [iv.mpf(str(z)) for z in x_lp]
        # Certify Q(n1, n2) <= M_max for ALL (n1, n2) in Z_{>=0}^2 \ {(0,0)}!
        # Require: if a1 > 0 then b11 > 0; if a2 > 0 then b22 > 0 (so Q -> -inf along both axes!).
        ok_axes = True
        if a1.b > 0 and b11.a <= 0: ok_axes = False
        if a2.b > 0 and b22.a <= 0: ok_axes = False
        if ok_axes:
            N1_star = 0 if a1.b == 0 else int(mp.ceil(1 + mp.mpf(a1.b) / mp.mpf(b11.a))) + 1
            N2_star = 0 if a2.b == 0 else int(mp.ceil(1 + mp.mpf(a2.b) / mp.mpf(b22.a))) + 1
            if N1_star <= 120 and N2_star <= 120:
                # Verify Q(n1, 0) <= 0 for n1 == N1_star (and hence all n1 >= N1_star since concave in n1!)
                if N1_star > 0:
                    q_n1s = a1 * iv.mpf(N1_star) - b11 * iv.mpf(N1_star * (N1_star - 1))
                    assert q_n1s.b <= 0
                if N2_star > 0:
                    q_n2s = a2 * iv.mpf(N2_star) - b22 * iv.mpf(N2_star * (N2_star - 1))
                    assert q_n2s.b <= 0
                # Exact maximum over the finite rectangle [0..N1_star] x [0..N2_star] \ {(0,0)}:
                M_max = iv.mpf(1)
                for n1 in range(N1_star + 1):
                    for n2 in range(N2_star + 1):
                        if n1 == 0 and n2 == 0: continue
                        qval = (a1 * iv.mpf(n1) + a2 * iv.mpf(n2)
                                - b11 * iv.mpf(n1 * (n1 - 1))
                                - b12 * iv.mpf(n1 * n2)
                                - b22 * iv.mpf(n2 * (n2 - 1)))
                        if qval.b > M_max.b:
                            M_max = iv.mpf(qval.b)
                # Divide by M_max.b to certify Q(n1, n2) <= 1 IDENTICALLY for all (n1, n2) != (0,0)!
                bp_val = (a1 * e1_1 + a2 * e1_2 - iv.mpf(2) * b11 * e2_11 - b12 * e2_12 - iv.mpf(2) * b22 * e2_22) / iv.mpf(M_max.b)
                if bp_val.a > best.a:
                    best = bp_val
    return best

def integrate_exact_step_iv(F0_hi, P_ub_hi, t0, t1):
    """
    Rigorous 85-dps outward-rounded analytic integration on [t0, t1] of:
      F(t) <= min(1, F0_hi + P_ub_hi * kappa_64 * (t^32 - t0^32)).
    Returns (F1_ub_iv, dI_lb_iv) where dI_lb <= int_{t0}^{t1} (1 - F(t)) dt!
    """
    if F0_hi.a >= 1:
        return iv.mpf(1), iv.mpf(0)
    f0 = iv.mpf(F0_hi.b)
    p = iv.mpf(P_ub_hi.b)
    if p.b > 1: p = iv.mpf(1)
    if p.a < 0: p = iv.mpf(0)
    V0 = kappa_64 * (t0 ** 32)
    V1 = kappa_64 * (t1 ** 32)
    F1_raw = f0 + p * (V1 - V0)
    if F1_raw.b <= 1:
        # F_ub(t) = (f0 - p*V0) + p*kappa_64*t^32 <= 1 on all [t0, t1]
        dI = (iv.mpf(1) - f0 + p * V0) * (t1 - t0) - p * kappa_64 * (t1 ** 33 - t0 ** 33) / iv.mpf(33)
        return iv.mpf(F1_raw.b), iv.mpf(max(mp.mpf(0), dI.a))
    elif F1_raw.a >= 1:
        # Hits 1 strictly inside [t0, t1] at t_hit:
        t_hit32 = (t0 ** 32) + (iv.mpf(1) - f0) / (p * kappa_64)
        t_hit = t_hit32 ** (iv.mpf(1) / iv.mpf(32))
        # Clamp t_hit conservatively to [t0, t1]
        if t_hit.a < t0.a:
            return iv.mpf(1), iv.mpf(0)
        if t_hit.b > t1.b:
            t_hit = t1
        dI = (iv.mpf(1) - f0 + p * V0) * (t_hit - t0) - p * kappa_64 * (t_hit ** 33 - t0 ** 33) / iv.mpf(33)
        return iv.mpf(1), iv.mpf(max(mp.mpf(0), dI.a))
    else:
        # Boundary straddles 1: conservatively cap F_ub(t) <= 1 on [t0, t1], returning F1 = 1, dI >= 0!
        return iv.mpf(1), iv.mpf(0)

if __name__ == "__main__":
    t_start = time.time()
    # Adaptive grid concentrated on [3.5, 4.15] (dt = 0.001) where F_ub transitions from 0.008 to 1.0!
    t_grid = [h1_sq]
    for k in range(1, 31):
        t_grid.append(h1_sq + iv.mpf(k) * (iv.mpf('3.2') - h1_sq) / iv.mpf(30))
    for k in range(1, 61):
        t_grid.append(iv.mpf('3.2') + iv.mpf(k) * iv.mpf('0.3') / iv.mpf(60))   # dt = 0.005 on [3.2, 3.5]
    for k in range(1, 651):
        t_grid.append(iv.mpf('3.5') + iv.mpf(k) * iv.mpf('0.65') / iv.mpf(650)) # dt = 0.001 on [3.5, 4.15]
    for k in range(1, 31):
        t_grid.append(iv.mpf('4.15') + iv.mpf(k) * iv.mpf('0.15') / iv.mpf(30)) # dt = 0.005 on [4.15, 4.30]

    F_pack = kappa_64 * (iv.mpf(1 << 16))
    int_ball = h1_sq - kappa_64 * (h1_sq ** 33) / iv.mpf(33)

    F1_cur = F_pack; I1_tot = int_ball
    F2_cur = F_pack; I2_tot = int_ball
    n_active_steps = 0

    for k in range(len(t_grid) - 1):
        tk, tk1 = t_grid[k], t_grid[k + 1]
        if F1_cur.a >= 1 and F2_cur.a >= 1:
            break
        n_active_steps += 1
        if k == 0:
            pin1 = iv.mpf(1)
            pin2 = iv.mpf(1)
        else:
            rk = iv.sqrt(tk)
            c1 = h1 / rk
            c2 = h2 / rk
            E1_1 = iv.mpf(tau) * p1_sphere_iv(c1)
            E1_2 = iv.mpf(N48) * p1_sphere_iv(c2)

            # Exact 85-dps E2_11:
            E2_11 = iv.mpf(0)
            for cos_th, mult in R32_pairs:
                cos_a = iv.sqrt((iv.mpf(1) + cos_th) / iv.mpf(2))
                if float(c1.a) < float(cos_a.b):
                    E2_11 += iv.mpf(mult) * p2_equal_prekopa_iv(c1, cos_th, n_sub=12)
            E2_11 = (iv.mpf(tau) / iv.mpf(2)) * E2_11

            # Exact 85-dps E2_12 (only needed once E1_2 is nontrivial, i.e. tk >= 3.0):
            if float(tk.b) >= 3.0 and float(E1_2.a) > 1e-12:
                E2_12 = iv.mpf(0)
                for cos_th, mult in R32_R48_per_u:
                    p2_12 = p2_general_prekopa_iv(c1, c2, cos_th, n_sub=12)
                    if float(p2_12.b) > 0:
                        E2_12 += iv.mpf(mult) * p2_12
                E2_12 = iv.mpf(tau) * E2_12
                E2_22 = certified_E2_22_ub_iv(c2, n_sub=12)
                p_u1 = certified_1shell_union_lb_iv(iv.mpf(E1_1.a), iv.mpf(E2_11.b))
                p_u2 = certified_2shell_union_lb_iv(E1_1, E1_2, E2_11, E2_12, E2_22)
            else:
                p_u1 = certified_1shell_union_lb_iv(iv.mpf(E1_1.a), iv.mpf(E2_11.b))
                p_u2 = p_u1

            pin1 = iv.mpf(1) - iv.mpf(p_u1.a)
            pin2 = iv.mpf(1) - iv.mpf(p_u2.a)
            if pin1.b < 0: pin1 = iv.mpf(0)
            if pin1.b > 1: pin1 = iv.mpf(1)
            if pin2.b < 0: pin2 = iv.mpf(0)
            if pin2.b > 1: pin2 = iv.mpf(1)

        F1_cur, dI1 = integrate_exact_step_iv(F1_cur, pin1, tk, tk1)
        I1_tot += dI1
        F2_cur, dI2 = integrate_exact_step_iv(F2_cur, pin2, tk, tk1)
        I2_tot += dI2

        if k % 50 == 0 or (F2_cur.a >= 1):
            print(f"  step {k:3d} (t={float(tk.a):.4f}): F1_ub={float(F1_cur.b):.6f}, F2_ub={float(F2_cur.b):.6f}, Pin1={float(pin1.b):.5f}, Pin2={float(pin2.b):.5f} [{time.time()-t_start:.1f}s]", flush=True)

    G1_lb = I1_tot / iv.mpf(64)
    G2_lb = I2_tot / iv.mpf(64)
    G_ZADOR = mp.mpf('0.062525956077785529421')
    G_CS = mp.mpf('0.06216059347575977900450083837499176391569908043787')
    G_PREV = mp.mpf('0.062240544255002035')
    crit2_lb = (iv.mpf(2145) / iv.mpf(64)) * G2_lb

    def fmt(x, d=15): return mp.nstr(mp.mpf(x), d)
    dt_tot = time.time() - t_start
    print(f"\n=== CERTIFIED 85-DPS ZERO-MC 2-SHELL LOWER BOUND ON G(BW_64) ({n_active_steps} active steps, {dt_tot:.1f}s) ===", flush=True)
    print(f"  1-shell R_32 (exact analytic Vol int) : G(BW_64) >= {fmt(G1_lb.a, 15)}", flush=True)
    print(f"  2-shell R_32+R_48 (LP-dual + BP 85dps): G(BW_64) >= {fmt(G2_lb.a, 15)}", flush=True)
    print(f"  Gain vs previous 1-shell (0.06224054) : {fmt(mp.mpf(G2_lb.a) - G_PREV, 8)}", flush=True)
    print(f"  Gain vs analytic 1-shell (same grid)  : {fmt(mp.mpf(G2_lb.a) - mp.mpf(G1_lb.a), 8)}", flush=True)
    print(f"  Margin above G_CS(64) = 0.06216059    : {fmt(mp.mpf(G2_lb.a) - G_CS, 8)}", flush=True)
    print(f"  Gap below G_Zador(64) = 0.06252596    : {fmt(mp.mpf(G2_lb.a) - G_ZADOR, 8)}", flush=True)
    print(f"  Critical threshold (2145/64)*G(BW_64) : >= {fmt(crit2_lb.a, 12)}", flush=True)

    receipt = {
        "n_active_steps": n_active_steps,
        "wall_sec": round(dt_tot, 2),
        "G_1shell_analytic_85dps_lb": fmt(G1_lb.a, 20),
        "G_2shell_certified_85dps_lb": fmt(G2_lb.a, 20),
        "G_prev_1shell_step5b": "0.062240544255002035",
        "G_CS_64_saddle_50dps": "0.06216059347575977900450083837499176391569908043787",
        "gain_vs_prev_1shell": fmt(mp.mpf(G2_lb.a) - G_PREV, 12),
        "gain_2shell_over_1shell_same_grid": fmt(mp.mpf(G2_lb.a) - mp.mpf(G1_lb.a), 12),
        "margin_above_G_CS_64": fmt(mp.mpf(G2_lb.a) - G_CS, 12),
        "gap_below_G_Zador_64": fmt(mp.mpf(G2_lb.a) - G_ZADOR, 12),
        "crit_rho2_2shell_lb": fmt(crit2_lb.a, 15),
        "passes_kill_gate_plus_1e4": bool((mp.mpf(G2_lb.a) - G_PREV) >= mp.mpf('0.00010')),
        "crosses_G_Zador_64": bool(mp.mpf(G2_lb.a) > G_ZADOR),
    }
    rec_path = OUT_DIR / "receipts" / "bw64_2shell_85dps_receipt.json"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved {rec_path}", flush=True)
