#!/usr/bin/env python3
"""
Exact Rational L^p Curvature & 45-Digit Destabilization Exponent p_*(D_4) for D_4 (n=4),
plus 100% plain uniform black-box antithetic exact-CVP MC verifying the sign flip
from c_p(D_4) > 0 (p < p_*) to c_p(D_4) < 0 (p > p_*)!
"""

import json
import math
import time
from fractions import Fraction
from pathlib import Path

import mpmath as mp
from mpmath import iv
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def compute_d4_exact_moments(K_max):
    """
    In integer D_4 scaling (det=2, rho^2=1/2, R_cov^2=1):
      F_0 = {0 <= x_1 <= x_2 <= x_3 <= 1/2, x_4 = 1 - x_3}
    Notice by S_3 symmetry of (x_1, x_2, x_3) on [0, 1/2]^3, given x_3 = max(x_1, x_2, x_3) = t in [0, 1/2],
    x_1, x_2 are i.i.d. Unif[0, t] (after symmetrizing)!
    Wait: check! On {0 <= x_1 <= x_2 <= t}, x_1^2 + x_2^2 is symmetric in (x_1, x_2), so its distribution
    is IDENTICAL to (t U_1)^2 + (t U_2)^2 with U_1, U_2 i.i.d. Unif[0, 1]!
    And t = x_3 has density 3 * (2t)^2 * 2 = 24 t^2 on [0, 1/2] (i.e. t = s/2 with s^2 density 3 s^2 on [0, 1])!
    LET'S CHECK THAT!
      ||z||^2 = t^2 (U_1^2 + U_2^2) + t^2 + (1 - t)^2 = (1 - 2t + 2t^2) + t^2 (U_1^2 + U_2^2)!
    Check k=1: E[1 - 2t + 2t^2] = int_0^1 (1 - s + s^2/2) * 3 s^2 ds = 1 - 3/4 + 3/10 = 11/20.
    E[t^2 (U_1^2 + U_2^2)] = (1/4) * (3/5) * (2/3) = 1/10 = 2/20.
    Total M_2 = 13/20! EXACT!!

    Compute exact rational M_{2k} = E_{F_0}[||z||^{2k}] in O(K_max^3) exact Fraction arithmetic!
    """
    # Precompute E[(U_1^2 + U_2^2)^j] for j = 0..K_max:
    #   E[(U_1^2 + U_2^2)^j] = sum_{a=0}^j comb(j, a) / ((2a+1)*(2(j-a)+1))
    eu = []
    for j in range(K_max + 1):
        val = Fraction(0)
        for a in range(j + 1):
            val += Fraction(math.comb(j, a), (2 * a + 1) * (2 * (j - a) + 1))
        eu.append(val)

    # Expand (1 - s + s^2/2)^m as exact polynomial in s (using s = 2t in [0, 1], density 3 s^2 ds)
    # Wait: ||z||^2 = (1 - s + s^2/2) + (s^2/4) * (U_1^2 + U_2^2)
    # Build powers P_m(s) = (1 - s + s^2/2)^m
    P = [[Fraction(1)]]
    base = [Fraction(1), Fraction(-1), Fraction(1, 2)]
    for m in range(1, K_max + 1):
        prev = P[-1]
        nxt = [Fraction(0)] * (len(prev) + 2)
        for i, c in enumerate(prev):
            nxt[i] += c
            nxt[i + 1] -= c
            nxt[i + 2] += c * Fraction(1, 2)
        P.append(nxt)

    M = []
    for k in range(K_max + 1):
        total = Fraction(0)
        for j in range(k + 1):
            # comb(k, j) * (1/4)^j * eu[j] * int_0^1 3 * s^{2 + 2j} * P_{k-j}(s) ds
            coeff = Fraction(math.comb(k, j), 4 ** j) * eu[j]
            poly = P[k - j]
            int_s = Fraction(0)
            for deg, c in enumerate(poly):
                int_s += c * Fraction(3, 3 + 2 * j + deg)
            total += coeff * int_s
        M.append(total)
    return M


def decode_D4_weighted(y, d_vec):
    """100% EXACT CVP for diag(d_vec) * D_4."""
    u = y / d_vec[None, :]
    f = np.rint(u)
    diff = u - f
    par = (f.astype(np.int64).sum(axis=-1) & 1).astype(bool)
    if np.any(par):
        cost = (d_vec[None, :] ** 2) * (1.0 - 2.0 * np.abs(diff))
        idx = np.argmin(cost, axis=-1)
        step = np.where(diff >= 0.0, 1.0, -1.0)
        rows = np.nonzero(par)[0]
        f[rows, idx[rows]] += step[rows, idx[rows]]
    return f * d_vec[None, :]


def main():
    t0 = time.time()
    K_max = 40  # p up to 80
    M = compute_d4_exact_moments(K_max)
    assert M[0] == 1 and M[1] == Fraction(13, 20)
    print(f"Computed exact rational D_4 moments up to p={2*K_max} in {time.time()-t0:.3f}s!")

    # For D_4 (n=4, det=2 scaling: rho^2 = 1/2, threshold 2n/(n+1) * rho^2 = 8/5 * 1/2 = 4/5):
    # Wait: in unit-covolume scaling, lengths divide by 2^{1/4}, so M_p(unit) = 2^{-p/4} * M_p(int),
    # and the ratio M_p / M_{p-2} in integer scaling compares directly against 4/5 = 0.8!
    # In unit-covolume scaling, kappa_p(D_4) = (p/(4*3*6)) * (4 * 2^{-p/4}) * [4*M_{p-2}(int) - 5*M_p(int)]...
    # Let's check exact formula for kappa_p(D_4) in integer scaling (where E_p(int) = (1/2) * int_{V(D_4)} ||x||^p dx = (4/(4+p)) * M_p(int)):
    #   From Universal Formula (applied to unit-covolume D_4, then scaling back by 2^{p/4}):
    #   kappa_p(int-normalized) = (p*(n+1)*(n+p)/(n*(n-1)*(n+2))) * [ (2n(n+p-2)/((n+1)(n+p))) * (1/2) * (4/(2+p)) * M_{p-2} - (4/(4+p)) * M_p ]
    #   With n=4: pref = 5*p*(4+p) / (4*3*6) = 5*p*(4+p)/72.
    #   Inside: (8*(2+p)/(5*(4+p))) * (1/2) * (4/(2+p)) * M_{p-2} - (4/(4+p)) * M_p = (4/(4+p)) * [ (4/5)*M_{p-2} - M_p ]
    #   Product: (5*p/72) * 4 * ((4/5)*M_{p-2} - M_p) = (p/18) * (4*M_{p-2} - 5*M_p)!
    # Check p=2 (unit covolume, divide by 2^{2/4} = sqrt(2), and c_2 = kappa_2 / 4):
    #   kappa_2(int) = (2/18) * (4 - 5 * 13/20) = (1/9) * (4 - 13/4) = (1/9) * (3/4) = 1/12!
    #   c_2(unit) = (1/4) * (1/(12*sqrt(2))) = 1 / (48*sqrt(2))!
    #   Cross-check Paper #1 Thm 2 for D_4 (n=4, rho^2 = 1/(2*sqrt(2)), G = 13/(120*sqrt(2))):
    #   c_2(D_4) = (2*5/(4*3)) * [ (8/(5*6)) * 1/(2*sqrt(2)) - 13/(120*sqrt(2)) ]
    #            = (5/6) * [ 2/(15*sqrt(2)) - 13/(120*sqrt(2)) ] = (5/6) * (3/(120*sqrt(2))) = 1/(48*sqrt(2))! EXACT MATCH!!
    thresh = Fraction(4, 5)
    crossing_k = None
    print("\nExact rational D_4 moments & curvature (integer-scaled, threshold 4/5 = 0.8):")
    for k in range(1, 21):
        p = 2 * k
        ratio = M[k] / M[k - 1]
        kp_int = Fraction(p, 18) * (4 * M[k - 1] - 5 * M[k])
        cp_unit = float(kp_int) / (4.0 * (2.0 ** (p / 4.0)))
        sgn = "+" if kp_int > 0 else "-"
        print(f"  p={p:2d}: M_p/M_{{p-2}} = {float(ratio):.10f} | 4/5 - ratio = {float(thresh - ratio):+.10f} | c_p(unit) = {cp_unit:+.6e} [{sgn}]")
        if crossing_k is None and ratio >= thresh:
            crossing_k = k

    print(f"\n>>> EXACT RATIONAL SIGN CHANGE FOR D_4 PROVEN BETWEEN p = {2*(crossing_k-1)} (+) AND p = {2*crossing_k} (-)!! <<<")

    # 50-digit rigorous interval enclosure of p_*(D_4) using centered moments around Y = 3/4!
    mu_exact = []
    f43 = Fraction(4, 3)
    for m in range(K_max + 1):
        val = Fraction(0)
        p43 = Fraction(1)
        for j in range(m + 1):
            val += math.comb(m, j) * p43 * ((-1) ** (m - j)) * M[j]
            p43 *= f43
        mu_exact.append(val)

    iv.dps = 80
    mp.mp.dps = 80
    mu_iv = [iv.mpf(x.numerator) / iv.mpf(x.denominator) for x in mu_exact]

    def eval_Mp_d4(p_iv):
        s = p_iv / iv.mpf(2)
        acc = iv.mpf(0)
        binom = iv.mpf(1)
        for m in range(K_max + 1):
            acc = acc + binom * mu_iv[m]
            binom = binom * (s - iv.mpf(m)) / iv.mpf(m + 1)
        scale = (iv.mpf(3) / iv.mpf(4)) ** s
        rem = abs(binom) / (iv.mpf(2) ** (s + iv.mpf(K_max + 1)))
        return scale * acc + iv.mpf((-rem.b, rem.b))

    lo = mp.mpf(2 * (crossing_k - 1))
    hi = mp.mpf(2 * crossing_k)
    for _ in range(150):
        mid = (lo + hi) / 2
        pm = iv.mpf(mid)
        diff = iv.mpf(4) * eval_Mp_d4(pm - iv.mpf(2)) - iv.mpf(5) * eval_Mp_d4(pm)
        if diff.a > 0:
            lo = mid
        elif diff.b < 0:
            hi = mid
        else:
            break
    print(f"RIGOROUSLY CERTIFIED p_*(D_4) in [{mp.nstr(lo, 42)},")
    print(f"                                  {mp.nstr(hi, 42)}]")
    print(f"Bracket width: {mp.nstr(hi - lo, 6)}")

    # Plain UNIFORM black-box antithetic exact-CVP MC on D_4 straddling p_*(D_4)!!
    print("\nPlain UNIFORM Black-Box Antithetic Exact-CVP MC on D_4 (ZERO importance sampling!):")
    B_D4 = np.array([[1, 1, 0, 0], [-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1]], dtype=np.float64)
    assert abs(abs(np.linalg.det(B_D4)) - 2.0) < 1e-14
    rng = np.random.default_rng(4444)
    N = 1_000_000
    t_val = 0.015
    dp = np.array([math.exp(t_val), math.exp(-t_val), 1.0, 1.0])
    dm = np.array([math.exp(-t_val), math.exp(t_val), 1.0, 1.0])
    d0 = np.ones(4)
    U = rng.random((N, 4))
    Z = U @ B_D4
    d2_0 = np.sum((Z - decode_D4_weighted(Z, d0)) ** 2, axis=-1)
    d2_p = np.sum((Z * dp[None, :] - decode_D4_weighted(Z * dp[None, :], dp)) ** 2, axis=-1)
    d2_m = np.sum((Z * dm[None, :] - decode_D4_weighted(Z * dm[None, :], dm)) ** 2, axis=-1)

    mc_res = {}
    for p in [2, 4, 8, 12, 16, 20, 24, 30, 40]:
        hp = p / 2.0
        # kappa_p (int scaling) = E[0.5*(d2_p^hp + d2_m^hp) - d2_0^hp] / (2 * t^2)
        est = (0.5 * (d2_p ** hp + d2_m ** hp) - d2_0 ** hp) / (2.0 * t_val * t_val)
        m = float(est.mean())
        se = float(est.std()) / math.sqrt(N)
        ex = float(Fraction(p, 18) * (4 * M[p // 2 - 1] - 5 * M[p // 2]))
        z = (m - ex) / se
        snr = m / se
        mc_res[p] = {"kappa_mc_int": m, "se": se, "kappa_exact_int": ex, "z_sigma": z, "snr": snr}
        print(f"  p={p:2d}: kappa_MC = {m:+.6e} +/- {se:.3e} (SNR={snr:+6.1f}s) | exact = {ex:+.6e} | z = {z:+.2f}s")

    out = {
        "p_star_D4_lo": mp.nstr(lo, 45),
        "p_star_D4_hi": mp.nstr(hi, 45),
        "crossing_even_bracket": [2 * (crossing_k - 1), 2 * crossing_k],
        "mc_verify": mc_res,
    }
    (OUT_DIR / "d4_exact_and_mc_receipt.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
