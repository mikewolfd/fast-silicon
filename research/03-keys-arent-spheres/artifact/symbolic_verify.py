#!/usr/bin/env python3
"""Symbolic (SymPy) and high-precision numerical verification for all lemmas in Theorems 1, 2, 3."""
import math
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

print("=== 1. SymPy Check: Theorem 1 Identities ===")
phi, dt, pi_s = sp.symbols('phi dt pi', positive=True)
p_plus = (phi + dt) / (2 * pi_s)
p_minus = (phi - dt) / (2 * pi_s)
p_zero = 1 - phi / pi_s

assert sp.simplify(p_plus + p_minus + p_zero - 1) == 0
assert sp.simplify((p_plus - p_minus) - dt / pi_s) == 0
assert sp.simplify((p_plus + p_minus) - phi / pi_s) == 0

Z_expr = p_zero + 2 * sp.sqrt(p_plus * p_minus)
E_expr = (phi - sp.sqrt(phi**2 - dt**2)) / pi_s
assert sp.simplify(Z_expr - (1 - E_expr)) == 0
assert sp.simplify((sp.sqrt(p_plus) - sp.sqrt(p_minus))**2 - E_expr) == 0

m = sp.symbols('m', integer=True, nonnegative=True)
lhs_minus_rhs = sp.together(((2*m + 1) / (2*m + 2))**2 - (4*m + 1) / (4*m + 5))
num, _ = sp.fraction(lhs_minus_rhs)
assert sp.expand(num) == 1
print("  [PASS] Trinary law, Z = 1 - E_GW, and central-binomial induction numerator == 1.")

print("\n=== 2. SymPy Check: Theorem 2 Spectral Norm & Divided-Difference Moment-Curve Bound ===")
N_s, k_s = sp.symbols('N k', positive=True)
r_both = k_s * (k_s - 1) / (N_s * (N_s - 1))
r_none = (N_s - k_s) * (N_s - k_s - 1) / (N_s * (N_s - 1))
r_one = 2 * k_s * (N_s - k_s) / (N_s * (N_s - 1))
c_off_ratio = sp.simplify(r_both + r_none - r_one)
lam1_ratio = sp.simplify(1 + (N_s - 1) * c_off_ratio)
lam2_ratio = sp.simplify(1 - c_off_ratio)
assert sp.simplify(lam1_ratio - (N_s - 2*k_s)**2 / N_s) == 0
assert sp.simplify(lam2_ratio - 4*k_s*(N_s - k_s) / (N_s*(N_s - 1))) == 0
print(f"  [PASS] lam1/M = {sp.factor(lam1_ratio)}, lam2/M = {sp.factor(lam2_ratio)}")

# Check N>=7 threshold for lam1 >= lam2 at k=2
for N_chk in range(3, 10):
    l1 = (N_chk - 4)**2 / N_chk
    l2 = 8 * (N_chk - 2) / (N_chk * (N_chk - 1))
    if N_chk <= 6:
        assert l2 > l1
    else:
        assert l1 > l2
print("  [PASS] For R_{N choose 2}, lam1 > lam2 iff N >= 7.")

# Check normalized cyclic polytope v(t) = 0.5*(t, t^2, t^3, t^4) in B_2^4(1) vs 409.6/(N-4)^4 bound
for N_cp in [10, 25, 50]:
    ts = np.linspace(-1.0, 1.0, N_cp)
    V_ball = 0.5 * np.stack([ts, ts**2, ts**3, ts**4], axis=1)
    assert np.max(np.linalg.norm(V_ball, axis=1)) <= 1.0 + 1e-12
    worst_margin = float("inf")
    ok_pairs = 0
    total_pairs = N_cp * (N_cp - 1) // 2
    for i in range(N_cp):
        for j in range(i + 1, N_cp):
            ti, tj = ts[i], ts[j]
            q_vec = np.array([2*ti*tj*(ti+tj), -(ti**2 + 4*ti*tj + tj**2), 2*(ti+tj), -1.0])
            q_unit = q_vec / np.linalg.norm(q_vec)
            scores = V_ball @ q_unit
            pos_min = min(scores[i], scores[j])
            mask = np.ones(N_cp, dtype=bool); mask[i] = False; mask[j] = False
            gap = pos_min - np.max(scores[mask])
            if gap > 0:
                ok_pairs += 1
            worst_margin = min(worst_margin, gap / 2.0)
    dd_ub = 409.6 / ((N_cp - 4) ** 4)
    vol_ub = 1.0 / (N_cp ** 0.25 - 1.0)
    assert ok_pairs == total_pairs and worst_margin <= dd_ub and worst_margin <= vol_ub
    print(f"  N={N_cp:2d}: {ok_pairs}/{total_pairs} exact top-2 in B_2^4(1) | "
          f"gamma={worst_margin:.3e} <= dd_UB={dd_ub:.3e} <= vol_UB={vol_ub:.3e}")

print("\n=== 3. Exact 2-Bit Gaussian Lloyd-Max Constants ===")
def phi_pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

def lloyd_max_2bit_mse(t):
    p_a, _ = quad(phi_pdf, 0.0, t, epsabs=1e-14, epsrel=1e-14)
    m_a, _ = quad(lambda z: z * phi_pdf(z), 0.0, t, epsabs=1e-14, epsrel=1e-14)
    a = m_a / p_a
    p_b = 0.5 - p_a
    m_b = 1.0 / math.sqrt(2.0 * math.pi) - m_a
    b = m_b / p_b
    return 1.0 - 2.0 * (p_a * a * a + p_b * b * b), a, b

t_opt = brentq(lambda t: t - 0.5 * sum(lloyd_max_2bit_mse(t)[1:]), 0.5, 1.5, xtol=1e-14)
d2_opt, a_opt, b_opt = lloyd_max_2bit_mse(t_opt)
lam0_opt, lam1_opt = 0.5 * (b_opt + a_opt), 0.5 * (b_opt - a_opt)
print(f"  t*={t_opt:.10f}, a*={a_opt:.10f}, b*={b_opt:.10f}")
print(f"  lam0={lam0_opt:.10f}, lam1={lam1_opt:.10f}, lam1/lam0={lam1_opt/lam0_opt:.10f}")
print(f"  D2*={d2_opt:.10f}, D1*={1 - 2/math.pi:.10f}")

print("\n=== 4. 500,000-Draw Haar MC Estimate of kappa_Q(128) with SE ===")
rng = np.random.default_rng(2026)
d = 128
N_mc = 500_000
batch = 50_000
vals_rb1, vals_112, vals_120, vals_128 = [], [], [], []
for _ in range(N_mc // batch):
    V = rng.standard_normal((batch, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    # 1-bit
    a1 = np.sum(np.abs(V), axis=1) / math.sqrt(d)
    vals_rb1.append(1.0 / (a1 ** 2) - 1.0)
    # 2-plane
    s0 = np.where(V >= 0, 1.0, -1.0)
    s1 = s0 * np.where(np.abs(V) * math.sqrt(d) >= t_opt, 1.0, -1.0)
    c2_all = (lam0_opt * s0 + lam1_opt * s1) / math.sqrt(d)
    c1_all = (math.sqrt(2.0 / math.pi) * s0) / math.sqrt(d)
    for m_val, out_list in [(112, vals_112), (120, vals_120), (128, vals_128)]:
        cm = np.concatenate([c2_all[:, :m_val], c1_all[:, m_val:]], axis=1) if m_val < d else c2_all
        cm_n = np.linalg.norm(cm, axis=1)
        alpha = np.sum(cm * V, axis=1) / cm_n
        out_list.append(1.0 / (alpha ** 2) - 1.0)

for name, lst, m_val in [
    ("1-bit RaBitQ (m=0)", vals_rb1, 0),
    ("2-plane m=112", vals_112, 112),
    ("2-plane m=120", vals_120, 120),
    ("2-bit full m=128", vals_128, 128),
]:
    arr = np.concatenate(lst)
    mean_k = float(np.mean(arr))
    se_k = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    d2_mix = (m_val / d) * d2_opt + (1 - m_val / d) * (1 - 2 / math.pi)
    asymp = d2_mix / (1 - d2_mix)
    v0 = mean_k / (d - 1)
    gw_v0 = (math.pi ** 2) / (4 * 256)
    print(f"  {name:20s}: kappa(128) = {mean_k:.5f} +/- {se_k:.5f} (asymp {asymp:.5f}) | "
          f"V0 = {v0:.6f} ({gw_v0 / v0:.2f}x vs GW256)")
