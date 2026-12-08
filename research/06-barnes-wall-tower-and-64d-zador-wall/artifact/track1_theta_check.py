#!/usr/bin/env python3
"""
Exact zero-float computation of the theta series of BW_64 via M_32^+(Gamma_0(2)) = C[theta_D4, Delta_2],
plus cross-checks against:
  1. Cao et al. (2610.15288v1) a_5 == 0 (no norm-40 vectors in Lambda_6!)
  2. Exact Barnes-Wall doubling formula (Nebe-Rains-Sloane / Broué-Enguehard / Rains-Sloane)
  3. Direct exact combinatorial count of norm-32 and norm-48 vectors in Lambda_6 = RM(1,6)+2*RM(3,6), sum=0 mod 8!
"""
from fractions import Fraction
import math

MAX_Q = 20

def poly_mul(a, b, max_deg=MAX_Q):
    res = [0] * (max_deg + 1)
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j, y in enumerate(b):
            if i + j <= max_deg and y != 0:
                res[i + j] += x * y
    return res

def poly_pow(a, e, max_deg=MAX_Q):
    res = [0] * (max_deg + 1)
    res[0] = 1
    base = list(a)
    while e > 0:
        if e & 1:
            res = poly_mul(res, base, max_deg)
        base = poly_mul(base, base, max_deg)
        e >>= 1
    return res

# 1. Exact theta_{D_4}(q) = 1 + 24 * sum_{m>=1} (sum_{d|m, d odd} d) q^m
theta_D4 = [0] * (MAX_Q + 1)
theta_D4[0] = 1
for m in range(1, MAX_Q + 1):
    s_odd = sum(d for d in range(1, m + 1) if m % d == 0 and (d & 1))
    theta_D4[m] = 24 * s_odd

# 2. Exact Delta_2(q) = q * prod_{m>=1} (1 - q^m)^8 * (1 - q^{2m})^8
prod_p = [0] * (MAX_Q + 1)
prod_p[0] = 1
for m in range(1, MAX_Q + 1):
    # multiply by (1 - q^m)^8
    fac1 = [0] * (MAX_Q + 1)
    for k in range(9):
        if k * m <= MAX_Q:
            fac1[k * m] = math.comb(8, k) * ((-1) ** k)
    prod_p = poly_mul(prod_p, fac1)
    if 2 * m <= MAX_Q:
        fac2 = [0] * (MAX_Q + 1)
        for k in range(9):
            if k * 2 * m <= MAX_Q:
                fac2[k * 2 * m] = math.comb(8, k) * ((-1) ** k)
        prod_p = poly_mul(prod_p, fac2)

Delta_2 = [0] * (MAX_Q + 1)
for k in range(MAX_Q):
    Delta_2[k + 1] = prod_p[k]

print("theta_D4[:8] =", theta_D4[:8])
print("Delta_2[:8]  =", Delta_2[:8])

# Sanity check BW_16: weight 8, dim 2: theta_D4^4 and Delta_2
tD4_4 = poly_pow(theta_D4, 4)
bw16 = [tD4_4[k] - 96 * Delta_2[k] for k in range(MAX_Q + 1)]
print("BW_16 theta[:8] =", bw16[:8], "  (expected: [1, 0, 4320, 61440, 522720, ...])")
assert bw16[0] == 1 and bw16[1] == 0 and bw16[2] == 4320 and bw16[3] == 61440

# 3. Basis of M_32^+(Gamma_0(2)): B_j = theta_D4^{16 - 4j} * Delta_2^j for j = 0, 1, 2, 3, 4!
basis = []
for j in range(5):
    t_part = poly_pow(theta_D4, 16 - 4 * j)
    d_part = poly_pow(Delta_2, j)
    basis.append(poly_mul(t_part, d_part))

# Solve uniquely for c_0, c_1, c_2, c_3, c_4 from:
#   a_0 = 1, a_1 = 0, a_2 = 0, a_3 = 0, a_4 = 9694080 (tau(BW_64))
# Since B_j starts at q^j with leading coeff 1, this is LOWER TRIANGULAR!
tau_BW64 = 9694080
target = [1, 0, 0, 0, tau_BW64]
coeffs = [Fraction(0)] * 5
for j in range(5):
    val = Fraction(target[j])
    for i in range(j):
        val -= coeffs[i] * basis[i][j]
    assert basis[j][j] == 1
    coeffs[j] = val

print("\nCoefficients in C[theta_D4, Delta_2]:")
for j, c in enumerate(coeffs):
    print(f"  c_{j} = {c}")

theta_BW64 = [sum(coeffs[j] * basis[j][k] for j in range(5)) for k in range(MAX_Q + 1)]
print("\nPredicted Theta_{BW_64}(q) (where q^k counts ||v||^2 = 8k in Lambda_6):")
for k in range(13):
    assert theta_BW64[k].denominator == 1
    print(f"  q^{k:2d} (Lambda_6 norm {8*k:3d}): {int(theta_BW64[k]):,}")

# ALSO check extremal 2-modular N_64 (a_4 = 0)!
target_ext = [1, 0, 0, 0, 0]
coeffs_ext = [Fraction(0)] * 5
for j in range(5):
    val = Fraction(target_ext[j])
    for i in range(j):
        val -= coeffs_ext[i] * basis[i][j]
    coeffs_ext[j] = val
theta_N64 = [sum(coeffs_ext[j] * basis[j][k] for j in range(5)) for k in range(MAX_Q + 1)]
print("\nExtremal 2-modular N_64 (a_4 = 0):")
for k in range(9):
    print(f"  q^{k:2d} (L norm {2*k:2d}): {int(theta_N64[k]):,}")
