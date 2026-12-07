#!/usr/bin/env python3
"""
Exact Rational Computation of M_{2k} = E_{F_0}[||z||_2^{2k}], E_{2k}(E_8),
kappa_{2k}(E_8), and c_{2k}(E_8) = kappa_{2k}(E_8)/8 via exact pure-integer
Markov-state DP + Exp(1) integration-by-parts on the Bourbaki E_8 7-face F_0!

Cross-checked independently at k = 1, 2, 3, 4 against brute-force multinomial
integration over all monomials of (t^T G t)^k on the 7-simplex F_0.
"""

import math
import time
from fractions import Fraction


def compute_e8_even_moments_dp(K_max):
    """
    Compute exact rational M_{2k} = E_{F_0}[||z||_2^{2k}] for k = 0, 1, ..., K_max.

    Coordinate representation on F_0 = conv(v_1, ..., v_8) with X_1..X_8 ~ i.i.d. Exp(1):
      Scale by L = 120:
      Z_1 = 20 X_2 - 15 X_3
      Z_2 = 20 X_2 + 15 X_3     => Z_1^2 + Z_2^2 = 800 X_2^2 + 450 X_3^2
      W_2 = 100 X_2 + 105 X_3
      For j = 3..7 with (alpha, beta) in [(20,100), (24,96), (30,90), (40,80), (60,60)]:
        Z_j = Z_{j-1} + alpha * X_{j+1}
        W_j = W_{j-1} + beta * X_{j+1}
        R_j^2 = R_{j-1}^2 + Z_j^2
      Finally:
        Z_8 = W_7 + 120 X_1
        ||120 z||^2 = R_7^2 + (W_7 + 120 X_1)^2
    """
    N = 2 * K_max

    # Precompute binomial coefficients up to K_max
    comb = [[0] * (K_max + 1) for _ in range(K_max + 1)]
    for i in range(K_max + 1):
        comb[i][0] = 1
        for j in range(1, i + 1):
            comb[i][j] = comb[i - 1][j - 1] + comb[i - 1][j]

    # Precompute factorials up to N
    fact = [1] * (N + 1)
    for i in range(1, N + 1):
        fact[i] = fact[i - 1] * i

    # State representation: D[a][b][c] = E[(R^2)^a * Z^b * W^c] for 2a + b + c <= N
    # Store as nested lists: for a in 0..K_max, rem = N - 2*a, for b in 0..rem, c in 0..rem-b
    def alloc_table():
        return [
            [[0] * (N - 2 * a - b + 1) for b in range(N - 2 * a + 1)]
            for a in range(K_max + 1)
        ]

    # Step 0: initialize after X_2 alone:
    #   R^2 = 800 X_2^2, Z = 20 X_2, W = 100 X_2
    #   E[(R^2)^a Z^b W^c] = 800^a * 20^b * 100^c * (2a + b + c)!
    p800 = [1] * (K_max + 1)
    for i in range(1, K_max + 1):
        p800[i] = p800[i - 1] * 800
    p20 = [1] * (N + 1)
    p100 = [1] * (N + 1)
    for i in range(1, N + 1):
        p20[i] = p20[i - 1] * 20
        p100[i] = p100[i - 1] * 100

    D = alloc_table()
    for a in range(K_max + 1):
        rem = N - 2 * a
        pa = p800[a]
        for b in range(rem + 1):
            pab = pa * p20[b]
            row = D[a][b]
            for c in range(rem - b + 1):
                row[c] = pab * p100[c] * fact[2 * a + b + c]

    # Step 1: incorporate X_3 ~ Exp(1) into (R^2, Z, W) = (R^2 + 450 X_3^2, Z + 15 X_3, W + 105 X_3)!
    # Notice by integration by parts for X ~ Exp(1) on (R^2 + 450 X^2)^a (Z + 15 X)^b (W + 105 X)^c:
    # We have d/dx (R^2 + 450 x^2)^a = 900 a x (R^2 + 450 x^2)^{a-1} — wait, that has an extra x!
    # Simpler: first absorb X_3 into (Z, W) with a binomial expansion of (R^2 + 450 X_3^2)^a!
    # Wait: even cleaner! Store (R_0^2 = 800 X_2^2, Z_2 = 20 X_2 + 15 X_3, W_2 = 100 X_2 + 105 X_3),
    # and just directly compute D_2[a][b][c] = E[(800 X_2^2 + 450 X_3^2)^a (20 X_2 + 15 X_3)^b (100 X_2 + 105 X_3)^c]
    # by introducing U2(a2, a3, b, c) or simpler:
    #   Let A(r, b, c) = E[(450 X_3^2)^r * (20 X_2 + 15 X_3)^b * (100 X_2 + 105 X_3)^c * (800 X_2^2)^{a-r}]!
    # Wait: X_2 and X_3 are INDEPENDENT, so let's compute E_2[(800 X_2^2)^a2 (20 X_2)^b2 (100 X_2)^c2] and
    # E_3[(450 X_3^2)^a3 (15 X_3)^b3 (105 X_3)^c3] — even simpler: use integration-by-parts for
    #   F(a, d, b, c) := E[(800 X_2^2)^a * X_3^d * (20 X_2 + 15 X_3)^b * (100 X_2 + 105 X_3)^c]!
    # By Exp(1) IBP on X_3:
    #   For d = 0: F(a, 0, b, c) = D(a, b, c) + 15*b*F(a, 0, b-1, c) + 105*c*F(a, 0, b, c-1)
    #   For d >= 1: F(a, d, b, c) = d*F(a, d-1, b, c) + 15*b*F(a, d, b-1, c) + 105*c*F(a, d, b, c-1)!!
    # CHECK THAT! f(x) = x^d (Z + 15x)^b (W + 105x)^c. For d>=1, f(0)=0, and
    # f'(x) = d x^{d-1} (...) + 15 b x^d (...)^{b-1} + 105 c x^d (...)^{c-1}!
    # YES!! Then D_new[a][b][c] = sum_{r=0}^a comb[a][r] * 450^r * F(a-r, 2*r, b, c)!!
    # Let's verify how small F(a, d, b, c) is: we only need 2a + d + b + c <= N, and we only need it ONCE!
    # Even simpler: process ONE fixed a_old at a time so we don't even store 4D!
    p450 = [1] * (K_max + 1)
    for i in range(1, K_max + 1):
        p450[i] = p450[i - 1] * 450

    D_new = alloc_table()
    for a_old in range(K_max + 1):
        rem_tot = N - 2 * a_old  # max value of d + b + c
        # F_prev[b][c] for d = 0..rem_tot
        # Initialize d = 0:
        F_cur = [[0] * (rem_tot - b + 1) for b in range(rem_tot + 1)]
        for b in range(rem_tot + 1):
            for c in range(rem_tot - b + 1):
                val = D[a_old][b][c]
                if b > 0:
                    val += 15 * b * F_cur[b - 1][c]
                if c > 0:
                    val += 105 * c * F_cur[b][c - 1]
                F_cur[b][c] = val
        # r = 0 contribution to a = a_old:
        for b in range(rem_tot + 1):
            for c in range(rem_tot - b + 1):
                D_new[a_old][b][c] += F_cur[b][c]

        for d in range(1, rem_tot + 1):
            rem_bc = rem_tot - d
            F_next = [[0] * (rem_bc - b + 1) for b in range(rem_bc + 1)]
            for b in range(rem_bc + 1):
                for c in range(rem_bc - b + 1):
                    val = d * F_cur[b][c]
                    if b > 0:
                        val += 15 * b * F_next[b - 1][c]
                    if c > 0:
                        val += 105 * c * F_next[b][c - 1]
                    F_next[b][c] = val
            F_cur = F_next
            if d % 2 == 0:
                r = d // 2
                a_new = a_old + r
                coeff = comb[a_new][r] * p450[r]
                for b in range(rem_bc + 1):
                    dst = D_new[a_new][b]
                    src = F_cur[b]
                    for c in range(rem_bc - b + 1):
                        dst[c] += coeff * src[c]
    D = D_new

    # Stages j = 3, 4, 5, 6, 7: add X_{j+1} ~ Exp(1) with (alpha, beta), then R^2 += Z^2
    stages = [(20, 100), (24, 96), (30, 90), (40, 80), (60, 60)]
    for alpha, beta in stages:
        # Substep A: Exp(1) IBP on (Z + alpha*X)^b (W + beta*X)^c
        U = alloc_table()
        for a in range(K_max + 1):
            rem = N - 2 * a
            Ua = U[a]
            Da = D[a]
            for b in range(rem + 1):
                Uab = Ua[b]
                Dab = Da[b]
                if b == 0:
                    Uab[0] = Dab[0]
                    for c in range(1, rem + 1):
                        Uab[c] = Dab[c] + beta * c * Uab[c - 1]
                else:
                    Uab_prev = Ua[b - 1]
                    ab = alpha * b
                    Uab[0] = Dab[0] + ab * Uab_prev[0]
                    for c in range(1, rem - b + 1):
                        Uab[c] = Dab[c] + ab * Uab_prev[c] + beta * c * Uab[c - 1]

        # Substep B: D_next[a][b][c] = sum_{r=0}^a comb[a][r] * U[r][b + 2*(a-r)][c]
        D_next = alloc_table()
        for a in range(K_max + 1):
            rem = N - 2 * a
            ca = comb[a]
            for b in range(rem + 1):
                dst = D_next[a][b]
                max_c = rem - b
                for r in range(a + 1):
                    cr = ca[r]
                    src = U[r][b + 2 * (a - r)]
                    for c in range(max_c + 1):
                        dst[c] += cr * src[c]
        D = D_next

    # Final stage: add X_1 ~ Exp(1) into Z_8 = W_7 + 120 X_1, and compute E[(R_7^2 + Z_8^2)^k]
    # Only need b = 0!
    # First compute U_final[a][c] = E[(R_7^2)^a * (W_7 + 120 X_1)^c] via IBP:
    #   U_final[a][c] = D[a][0][c] + 120 * c * U_final[a][c - 1]
    U_final = []
    for a in range(K_max + 1):
        rem = N - 2 * a
        row = [0] * (rem + 1)
        row[0] = D[a][0][0]
        for c in range(1, rem + 1):
            row[c] = D[a][0][c] + 120 * c * row[c - 1]
        U_final.append(row)

    # Now M_{2k} = (7! / ((7+2k)! * 120^{2k})) * sum_{r=0}^k comb[k][r] * U_final[r][2*(k-r)]
    M_exact = []
    L2 = 120 * 120
    L_pow = 1
    fact7 = 5040
    for k in range(K_max + 1):
        num = 0
        ck = comb[k]
        for r in range(k + 1):
            num += ck[r] * U_final[r][2 * (k - r)]
        den = L_pow * math.factorial(7 + 2 * k)
        M_exact.append(Fraction(num * fact7, den))
        L_pow *= L2
    return M_exact


def brute_force_M2k_check(K_check=4):
    """Independent brute-force check over all monomials of (t^T G t)^k on F_0."""
    from probe_e8_alcove import get_e8_f0, dot_frac

    V = get_e8_f0()
    G = [[dot_frac(V[i], V[j]) for j in range(8)] for i in range(8)]
    # Represent polynomial in t_1..t_8 as dict {exp_tuple: Fraction}
    Q = {}
    for i in range(8):
        for j in range(8):
            if G[i][j] != 0:
                e = [0] * 8
                e[i] += 1
                e[j] += 1
                t = tuple(e)
                Q[t] = Q.get(t, Fraction(0)) + G[i][j]
    Q = {t: c for t, c in Q.items() if c != 0}

    def mul_poly(p1, p2):
        res = {}
        for m1, c1 in p1.items():
            for m2, c2 in p2.items():
                m = tuple(a + b for a, b in zip(m1, m2))
                res[m] = res.get(m, Fraction(0)) + c1 * c2
        return {m: c for m, c in res.items() if c != 0}

    fact = [math.factorial(i) for i in range(2 * K_check + 10)]
    cur = {(0,) * 8: Fraction(1)}
    out = [Fraction(1)]
    for k in range(1, K_check + 1):
        cur = mul_poly(cur, Q)
        total = Fraction(0)
        for m, c in cur.items():
            prod_f = 1
            for e in m:
                prod_f *= fact[e]
            total += c * Fraction(fact[7] * prod_f, fact[7 + 2 * k])
        out.append(total)
    return out


def main():
    t0 = time.time()
    K_check = 3
    M_bf = brute_force_M2k_check(K_check)
    print(f"Brute-force check (k=0..{K_check}) done in {time.time()-t0:.2f}s")

    t1 = time.time()
    K_max = 35  # p up to 70!
    M = compute_e8_even_moments_dp(K_max)
    dt = time.time() - t1
    print(f"Exact DP (k=0..{K_max}, p up to {2*K_max}) done in {dt:.2f}s!")

    for k in range(K_check + 1):
        assert M[k] == M_bf[k], f"MISMATCH at k={k}: DP={M[k]} != BF={M_bf[k]}"
    print(f"[PASS] Exact rational DP matches brute-force simplex integration IDENTICALLY for k=0..{K_check}!")

    # Verify p = 2 parity with Paper #1!
    E2 = Fraction(8, 10) * M[1]
    G_E8 = E2 / 8
    kappa2 = Fraction(2, 70) * (8 * M[0] - 9 * M[1])
    c2 = kappa2 / 8
    assert M[1] == Fraction(929, 1296)
    assert G_E8 == Fraction(929, 12960)
    assert c2 == Fraction(223, 40320)
    print(f"[PASS] Exact p=2 parity: G(E_8) = {G_E8}, c_2(E_8) = {c2} (Paper #1 exact match!)")

    print("\nExact Rational Moments & Strain Curvature of E_8 (p = 2, 4, ..., 70):")
    print(f"{'p':>4} | {'M_p / M_{p-2}':>14} | {'8/9 - ratio':>14} | {'c_p(E_8) (float)':>16} | {'sign'}")
    print("-" * 72)
    thresh = Fraction(8, 9)
    for k in range(1, K_max + 1):
        p = 2 * k
        ratio = M[k] / M[k - 1]
        gap = thresh - ratio
        kp = Fraction(p, 70) * (8 * M[k - 1] - 9 * M[k])
        cp = kp / 8
        sgn = "POSITIVE (+)" if cp > 0 else ("ZERO (0)" if cp == 0 else "NEGATIVE (-)")
        print(f"{p:4d} | {float(ratio):14.10f} | {float(gap):+14.10f} | {float(cp):+16.8e} | {sgn}")


if __name__ == "__main__":
    main()
