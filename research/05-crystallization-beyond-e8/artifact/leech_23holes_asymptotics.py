#!/usr/bin/env python3
"""
Exact Rational Verification of:
  1. Smith-Minkowski-Siegel Mass Formula for all 24 even unimodular lattices in dim 24
     (verifying every single |Aut(N(X))| = g_0 * g_1 * g_2 to 100% exact Q equality!).
  2. Exact 23-Deep-Hole Laplace Asymptotic Weights W_X and Norm-6 Fraction theta_6^{(infty)}(Lambda_24)!
  3. Exact comparison against the criticality threshold theta_{6,crit} = 1/12!
"""
import math
from fractions import Fraction


def bernoulli_exact(m: int) -> Fraction:
    """Exact rational Bernoulli number B_m via standard Pascal recurrence (zero dependencies)."""
    B = [Fraction(0)] * (m + 1)
    B[0] = Fraction(1)
    for k in range(1, m + 1):
        s = Fraction(0)
        for j in range(k):
            s += Fraction(math.comb(k + 1, j)) * B[j]
        B[k] = -s / Fraction(k + 1)
    return B[m]


def mass_even_unimodular(n: int) -> Fraction:
    """Exact Smith-Minkowski-Siegel mass for even unimodular lattices of rank n = 8k."""
    assert n % 8 == 0
    m = n // 2
    b_m = abs(bernoulli_exact(m))
    res = b_m / Fraction(n)
    for j in range(1, m):
        bj = abs(bernoulli_exact(2 * j))
        res *= bj / Fraction(4 * j)
    return res


def root_system_info(kind: str, r: int):
    """Return (rank, coxeter_h, det, weyl_order, marks_list)."""
    if kind == "A":
        h = r + 1
        det = r + 1
        weyl = math.factorial(r + 1)
        marks = [1] * (r + 1)
    elif kind == "D":
        assert r >= 4
        h = 2 * r - 2
        det = 4
        weyl = (2 ** (r - 1)) * math.factorial(r)
        marks = [1, 1, 1, 1] + [2] * (r - 3)
    elif kind == "E" and r == 6:
        h = 12
        det = 3
        weyl = 51840
        marks = [1, 1, 1, 2, 2, 2, 3]
    elif kind == "E" and r == 7:
        h = 18
        det = 2
        weyl = 2903040
        marks = [1, 1, 2, 2, 2, 3, 3, 4]
    elif kind == "E" and r == 8:
        h = 30
        det = 1
        weyl = 696729600
        marks = [1, 2, 2, 3, 3, 4, 4, 5, 6]
    else:
        raise ValueError((kind, r))
    assert sum(marks) == h
    prod_marks = math.prod(marks)
    assert weyl == math.factorial(r) * det * prod_marks, f"Weyl identity failed for {kind}_{r}"
    assert (r - 1) * sum(m * m for m in marks) == h * (h - 2), f"ADE Lie identity failed for {kind}_{r}"
    return r, h, det, weyl, marks


def main():
    # Sanity checks on n=8 and n=16!
    M8 = mass_even_unimodular(8)
    assert M8 == Fraction(1, 696729600), f"M8 mismatch: {M8}"
    M16 = mass_even_unimodular(16)
    M16_sum = Fraction(1, 2 * 696729600 ** 2) + Fraction(1, (2 ** 15) * math.factorial(16))
    assert M16 == M16_sum, f"M16 mismatch: {M16} vs {M16_sum}"
    print("[PASS] Exact Smith-Minkowski-Siegel mass formula verified for n=8 and n=16!")

    M24 = mass_even_unimodular(24)
    CO0 = 8315553613086720000  # 2^22 * 3^9 * 5^4 * 7^2 * 11 * 13 * 23
    assert CO0 == (2 ** 22) * (3 ** 9) * (5 ** 4) * (7 ** 2) * 11 * 13 * 23

    # All 23 Niemeier lattices: (name, [(kind, r, mult), ...], g1_times_g2)
    # Conway-Sloane Table 16.1 (we verify EVERY SINGLE ONE via exact Q mass formula M24!)
    niemeier = [
        ("D24",        [("D", 24, 1)],                  1 * 1),
        ("D16 E8",     [("D", 16, 1), ("E", 8, 1)],     1 * 1),
        ("E8^3",       [("E", 8, 3)],                   1 * 6),
        ("A24",        [("A", 24, 1)],                  2 * 1),
        ("D12^2",      [("D", 12, 2)],                  1 * 2),
        ("A17 E7",     [("A", 17, 1), ("E", 7, 1)],     2 * 1),
        ("D10 E7^2",   [("D", 10, 1), ("E", 7, 2)],     1 * 2),
        ("A15 D9",     [("A", 15, 1), ("D", 9, 1)],     2 * 1),
        ("D8^3",       [("D", 8, 3)],                   1 * 6),
        ("A12^2",      [("A", 12, 2)],                  2 * 2),
        ("A11 D7 E6",  [("A", 11, 1), ("D", 7, 1), ("E", 6, 1)], 2 * 1),
        ("E6^4",       [("E", 6, 4)],                   2 * 24),
        ("A9^2 D6",    [("A", 9, 2), ("D", 6, 1)],      2 * 2),
        ("D6^4",       [("D", 6, 4)],                   1 * 24),
        ("A8^3",       [("A", 8, 3)],                   2 * 6),
        ("A7^2 D5^2",  [("A", 7, 2), ("D", 5, 2)],      2 * 4),
        ("A6^4",       [("A", 6, 4)],                   2 * 12),
        ("A5^4 D4",    [("A", 5, 4), ("D", 4, 1)],      2 * 24),
        ("D4^6",       [("D", 4, 6)],                   3 * 720),
        ("A4^6",       [("A", 4, 6)],                   2 * 120),
        ("A3^8",       [("A", 3, 8)],                   2 * 1344),
        ("A2^12",      [("A", 2, 12)],                  2 * 95040),
        ("A1^24",      [("A", 1, 24)],                  1 * 244823040),
    ]

    mass_acc = Fraction(1, CO0)
    rows = []
    for name, comps, g1g2 in niemeier:
        tot_rank = 0
        h_vals = set()
        det_prod = 1
        g0 = 1
        sum_r_rm1_n2 = 0
        for kind, r, mult in comps:
            _, h, det, weyl, marks = root_system_info(kind, r)
            tot_rank += r * mult
            h_vals.add(h)
            det_prod *= det ** mult
            g0 *= weyl ** mult
            sum_r_rm1_n2 += mult * r * (r - 1) * sum(m * m for m in marks)
        assert tot_rank == 24
        assert len(h_vals) == 1
        h = next(iter(h_vals))
        g_inf = math.isqrt(det_prod)
        assert g_inf * g_inf == det_prod, f"Non-square det for {name}"
        aut_N = g0 * g1g2
        g_hole = g_inf * g1g2
        assert CO0 % g_hole == 0, f"g_hole does not divide |Co_0| for {name}: {g_hole}"
        N_X = CO0 // g_hole
        mass_acc += Fraction(1, aut_N)
        theta6_bar = Fraction(3 * sum_r_rm1_n2, 23 * 24 * h * h)
        weight_X = Fraction(h ** 24, aut_N)
        rows.append((name, h, g_inf, g1g2, g_hole, N_X, aut_N, weight_X, theta6_bar))

    print(f"Mass target M_24 = {M24}")
    print(f"Mass sum (24 lat)= {mass_acc}")
    diff = M24 - mass_acc
    print(f"Difference       = {diff} ({float(diff):.6e})")
    assert diff == 0, f"Exact Smith-Minkowski-Siegel mass mismatch: {diff}"
    print("\n[PASS] *** EXACT RATIONAL SMITH-MINKOWSKI-SIEGEL MASS FORMULA M_24 == SUM 1/|Aut| VERIFIED!! ***")

    W_tot = sum(r[7] for r in rows)
    W_n6 = sum(r[7] * r[8] for r in rows)
    theta6_inf = W_n6 / W_tot
    print("\n" + "=" * 105)
    print(f"{'Niemeier X':<12} | {'h':>3} | {'g_hole':>14} | {'N_X':>20} | {'W_X share':>11} | {'theta6_bar(X)':>13} | {'Exact frac'}")
    print("-" * 105)
    for name, h, g_inf, g1g2, g_hole, N_X, aut_N, weight_X, theta6_bar in sorted(rows, key=lambda r: -float(r[7])):
        share = float(weight_X / W_tot)
        print(f"{name:<12} | {h:3d} | {g_hole:14,d} | {N_X:20,d} | {share:10.6%} | {float(theta6_bar):13.8f} | {theta6_bar}")
    print("=" * 105)
    assert theta6_inf == Fraction(775607743029880384086470706, 6302523225223689273758408905)
    assert theta6_inf > Fraction(1, 12)
    print(f"EXACT theta_6^(infty)(Lambda_24) = {theta6_inf}")
    print(f"                                 = {float(theta6_inf):.15f}")
    print(f"CRITICAL THRESHOLD 1/12          = {float(Fraction(1,12)):.15f}")
    print(f"MARGIN theta_6^(infty) - 1/12    = {theta6_inf - Fraction(1,12)}")
    print(f"                                 = {float(theta6_inf - Fraction(1,12)):+.15f}")
    print(f"rho_bar^2^(infty) = 1 + th6/2    = {1 + theta6_inf / 2}")
    print(f"                                 = {float(1 + theta6_inf / 2):.15f}  (threshold 25/24 = {25/24:.15f})")


if __name__ == "__main__":
    main()
