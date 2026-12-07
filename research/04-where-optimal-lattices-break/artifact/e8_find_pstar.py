#!/usr/bin/env python3
"""
Compute exact rational M_{2k} = E_{F_0}[||z||_2^{2k}] up to K_max = 90 (p <= 180),
save exact rational moments to JSON, and use the rigorous Lagrange-remainder binomial
expansion around Y = 3/4 in 80-digit mpmath.iv to pinpoint p_*(E_8) with proven
outward-rounded error bounds!
"""

import json
import math
import time
from fractions import Fraction
from pathlib import Path

import mpmath as mp
from mpmath import iv

OUT_DIR = Path(__file__).resolve().parent


def compute_e8_even_moments_dp(K_max):
    N = 2 * K_max
    comb = [[0] * (K_max + 1) for _ in range(K_max + 1)]
    for i in range(K_max + 1):
        comb[i][0] = 1
        for j in range(1, i + 1):
            comb[i][j] = comb[i - 1][j - 1] + comb[i - 1][j]

    fact = [1] * (N + 1)
    for i in range(1, N + 1):
        fact[i] = fact[i - 1] * i

    def alloc_table():
        return [
            [[0] * (N - 2 * a - b + 1) for b in range(N - 2 * a + 1)]
            for a in range(K_max + 1)
        ]

    # Step 0: X_2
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
        Da = D[a]
        for b in range(rem + 1):
            pab = pa * p20[b]
            row = Da[b]
            base = 2 * a + b
            for c in range(rem - b + 1):
                row[c] = pab * p100[c] * fact[base + c]

    # Step 1: X_3
    p450 = [1] * (K_max + 1)
    for i in range(1, K_max + 1):
        p450[i] = p450[i - 1] * 450

    D_new = alloc_table()
    for a_old in range(K_max + 1):
        rem_tot = N - 2 * a_old
        Da_old = D[a_old]
        F_cur = [[0] * (rem_tot - b + 1) for b in range(rem_tot + 1)]
        for b in range(rem_tot + 1):
            row = F_cur[b]
            drow = Da_old[b]
            if b == 0:
                row[0] = drow[0]
                for c in range(1, rem_tot + 1):
                    row[c] = drow[c] + 105 * c * row[c - 1]
            else:
                prev = F_cur[b - 1]
                b15 = 15 * b
                row[0] = drow[0] + b15 * prev[0]
                for c in range(1, rem_tot - b + 1):
                    row[c] = drow[c] + b15 * prev[c] + 105 * c * row[c - 1]
        dst_a = D_new[a_old]
        for b in range(rem_tot + 1):
            dst = dst_a[b]
            src = F_cur[b]
            for c in range(rem_tot - b + 1):
                dst[c] += src[c]

        for d in range(1, rem_tot + 1):
            rem_bc = rem_tot - d
            F_next = [[0] * (rem_bc - b + 1) for b in range(rem_bc + 1)]
            for b in range(rem_bc + 1):
                row = F_next[b]
                crow = F_cur[b]
                if b == 0:
                    row[0] = d * crow[0]
                    for c in range(1, rem_bc + 1):
                        row[c] = d * crow[c] + 105 * c * row[c - 1]
                else:
                    prev = F_next[b - 1]
                    b15 = 15 * b
                    row[0] = d * crow[0] + b15 * prev[0]
                    for c in range(1, rem_bc - b + 1):
                        row[c] = d * crow[c] + b15 * prev[c] + 105 * c * row[c - 1]
            F_cur = F_next
            if (d & 1) == 0:
                r = d >> 1
                a_new = a_old + r
                coeff = comb[a_new][r] * p450[r]
                dst_a = D_new[a_new]
                for b in range(rem_bc + 1):
                    dst = dst_a[b]
                    src = F_cur[b]
                    for c in range(rem_bc - b + 1):
                        dst[c] += coeff * src[c]
    D = D_new

    # Stages j = 3..7
    stages = [(20, 100), (24, 96), (30, 90), (40, 80), (60, 60)]
    for s_idx, (alpha, beta) in enumerate(stages, 3):
        t_s = time.time()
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

        D_next = alloc_table()
        for a in range(K_max + 1):
            rem = N - 2 * a
            ca = comb[a]
            Da_next = D_next[a]
            for b in range(rem + 1):
                dst = Da_next[b]
                max_c = rem - b
                # r = 0..a
                for r in range(a + 1):
                    cr = ca[r]
                    src = U[r][b + 2 * (a - r)]
                    if cr == 1:
                        for c in range(max_c + 1):
                            dst[c] += src[c]
                    else:
                        for c in range(max_c + 1):
                            dst[c] += cr * src[c]
        D = D_next
        print(f"  Stage {s_idx}/7 done in {time.time()-t_s:.2f}s", flush=True)

    # Final stage: X_1
    U_final = []
    for a in range(K_max + 1):
        rem = N - 2 * a
        row = [0] * (rem + 1)
        drow = D[a][0]
        row[0] = drow[0]
        for c in range(1, rem + 1):
            row[c] = drow[c] + 120 * c * row[c - 1]
        U_final.append(row)

    M_exact = []
    L2 = 14400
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


def eval_Mp_rigorous(p_iv, mu_iv, K_use):
    """
    Rigorous outward-rounded enclosure of M_p = E_{F_0}[||z||^p] for real p_iv in (0, 2*K_use)
    using Taylor series of (3/4)^s * (1 + x)^s with x = (4/3)*Y - 1 in [-1/3, 1/3]:
      |M_{2s} - (3/4)^s * sum_{m=0}^K binom(s, m) mu_m| <= |binom(s, K+1)| / 2^{s + K + 1}
    valid whenever K + 1 > s (i.e. 2*K + 2 > p).
    """
    s = p_iv / iv.mpf(2)
    assert iv.mpf(K_use + 1).a > s.b, f"Need K+1 > p/2: K={K_use}, p={p_iv}"

    # Compute binomial coefficients binom(s, m) iteratively in interval arithmetic
    acc = iv.mpf(0)
    binom = iv.mpf(1)
    for m in range(K_use + 1):
        acc = acc + binom * mu_iv[m]
        binom = binom * (s - iv.mpf(m)) / iv.mpf(m + 1)
    # Now binom == binom(s, K_use + 1)
    scale = (iv.mpf(3) / iv.mpf(4)) ** s
    main_val = scale * acc
    rem_bound = abs(binom) / (iv.mpf(2) ** (s + iv.mpf(K_use + 1)))
    err = iv.mpf((-rem_bound.b, rem_bound.b))
    return main_val + err


def main():
    t0 = time.time()
    K_max = 90
    print(f"Computing exact rational E_8 moments up to K_max={K_max} (p <= {2*K_max})...", flush=True)
    M = compute_e8_even_moments_dp(K_max)
    print(f"Total DP time: {time.time()-t0:.2f}s", flush=True)

    # Save exact moments M_{2k}
    (OUT_DIR / "e8_exact_even_moments.json").write_text(
        json.dumps([{"p": 2 * k, "num": str(M[k].numerator), "den": str(M[k].denominator)} for k in range(K_max + 1)], indent=2)
    )

    thresh = Fraction(8, 9)
    crossing_k = None
    print("\nScanning exact rational ratios M_{2k} / M_{2k-2} vs 8/9 = 0.8888888889:")
    for k in range(1, K_max + 1):
        p = 2 * k
        ratio = M[k] / M[k - 1]
        if p <= 20 or p % 10 == 0 or (crossing_k is None and ratio >= thresh) or (crossing_k is not None and k <= crossing_k + 3) or abs(float(ratio - thresh)) < 0.015:
            kp = Fraction(p, 70) * (8 * M[k - 1] - 9 * M[k])
            cp = kp / 8
            sgn = "+" if cp > 0 else ("0" if cp == 0 else "-")
            print(f"  p={p:3d}: M_p/M_{{p-2}} = {float(ratio):.12f}  gap = {float(thresh - ratio):+.12f}  c_p = {float(cp):+.8e} [{sgn}]")
        if crossing_k is None and ratio >= thresh:
            crossing_k = k

    if crossing_k is not None:
        print(f"\n>>> EXACT RATIONAL SIGN CHANGE PROVEN BETWEEN p = {2*(crossing_k-1)} (+) AND p = {2*crossing_k} (-)!! <<<")
    else:
        print(f"\nStill positive at p = {2*K_max}: ratio = {float(M[K_max]/M[K_max-1]):.12f} vs 8/9 = {float(thresh):.12f}")

    # Precompute exact rational centered moments mu_m = E[(4/3 Y - 1)^m]
    print("\nComputing exact centered moments mu_m = E[(4/3 Y - 1)^m] for 80-dps rigorous real-p evaluation...", flush=True)
    mu_exact = []
    f43 = Fraction(4, 3)
    for m in range(K_max + 1):
        val = Fraction(0)
        p43 = Fraction(1)
        for j in range(m + 1):
            c = math.comb(m, j) * p43 * ((-1) ** (m - j))
            val += c * M[j]
            p43 *= f43
        mu_exact.append(val)

    # Sanity check mu_m magnitude: must satisfy |mu_m| <= (1/3)^m!
    for m in range(K_max + 1):
        assert abs(mu_exact[m]) <= Fraction(1, 3 ** m), f"mu_{m} out of [-1/3, 1/3]^m!"
    print(f"[PASS] All {K_max+1} exact centered moments satisfy |mu_m| <= 3^(-m); mu_{K_max} = {float(mu_exact[K_max]):+.4e}")

    iv.dps = 80
    mp.mp.dps = 80
    mu_iv = [iv.mpf(x.numerator) / iv.mpf(x.denominator) for x in mu_exact]

    # Cross-check eval_Mp_rigorous against exact rational M_{2k} at p = 2, 10, 50, 100, 140
    for k_test in [1, 5, 25, 50, 70]:
        if k_test <= K_max:
            p_t = iv.mpf(2 * k_test)
            est = eval_Mp_rigorous(p_t, mu_iv, K_max)
            exact_iv = iv.mpf(M[k_test].numerator) / iv.mpf(M[k_test].denominator)
            assert est.a <= exact_iv.b and exact_iv.a <= est.b, f"Interval enclosure missed exact value at p={2*k_test}!"
            width = float(est.b - est.a)
            print(f"  [PASS] Rigorous enclosure check p={2*k_test:3d}: width = {width:.2e}")

    if crossing_k is not None:
        # Bisection in 80-digit interval arithmetic to pinpoint p_*(E_8) to 40+ digits!
        lo = mp.mpf(2 * (crossing_k - 1))
        hi = mp.mpf(2 * crossing_k)
        for _ in range(150):
            mid = (lo + hi) / 2
            p_m = iv.mpf(mid)
            mp_val = eval_Mp_rigorous(p_m, mu_iv, K_max)
            mpm2_val = eval_Mp_rigorous(p_m - iv.mpf(2), mu_iv, K_max)
            diff = iv.mpf(8) * mpm2_val - iv.mpf(9) * mp_val
            if diff.a > 0:
                lo = mid
            elif diff.b < 0:
                hi = mid
            else:
                break
        # Verify final rigorous bracket!
        diff_lo = iv.mpf(8) * eval_Mp_rigorous(iv.mpf(lo) - iv.mpf(2), mu_iv, K_max) - iv.mpf(9) * eval_Mp_rigorous(iv.mpf(lo), mu_iv, K_max)
        diff_hi = iv.mpf(8) * eval_Mp_rigorous(iv.mpf(hi) - iv.mpf(2), mu_iv, K_max) - iv.mpf(9) * eval_Mp_rigorous(iv.mpf(hi), mu_iv, K_max)
        assert diff_lo.a > 0 and diff_hi.b < 0
        print("\n" + "=" * 80)
        print("RIGOROUSLY CERTIFIED EXACT DESTABILIZATION EXPONENT p_*(E_8):")
        print(f"  p_*(E_8) in [{mp.nstr(lo, 42)},")
        print(f"               {mp.nstr(hi, 42)}]")
        print(f"  Bracket width: {mp.nstr(hi - lo, 6)}")
        print("=" * 80)


if __name__ == "__main__":
    main()
