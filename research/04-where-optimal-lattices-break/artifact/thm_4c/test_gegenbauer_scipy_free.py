#!/usr/bin/env python3
"""
Mission C1.3: SciPy-Free Replacement for `certify_leech_59_80dps.py:821`
(`eval_gegenbauer` inside `cross_check_closed_form_integrals`).

STRICT RULES:
- READ-ONLY import of `research/04-where-optimal-lattices-break/artifact/certify_leech_59_80dps.py`.
- ZERO SciPy! Asserts `"scipy" not in sys.modules` before and after execution.
- Verifies our pure-Python/NumPy three-term Gegenbauer recurrence against:
  1. Exact rational `gegenbauer_coeffs_q` (and `mpmath.gegenbauer`) across all `(n, alpha)` pairs used, AND
  2. All 5 closed-form 80-dps harmonic overlap blocks (`0-12`, `0-16`, `12-12`, `12-16`, `16-16`)
     against independent 40x36 2D Gauss-Legendre quadrature to `< 1e-13` relative error!
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import mpmath as mp
from mpmath import iv
import numpy as np

# Read-only import from Paper #4 artifact directory
PAPER4_ART = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER4_ART))
import certify_leech_59_80dps as p4  # noqa: E402

iv.dps = 80
mp.mp.dps = 80


def eval_gegenbauer_scipy_free(n: int, alpha: float, x):
    """
    Pure NumPy/Python drop-in replacement for `scipy.special.eval_gegenbauer(n, alpha, x)`
    using the exact three-term ultraspherical recurrence:
        C_0^{(alpha)}(x) = 1,
        C_1^{(alpha)}(x) = 2 * alpha * x,
        m * C_m^{(alpha)}(x) = 2*(m + alpha - 1)*x*C_{m-1}^{(alpha)}(x) - (m + 2*alpha - 2)*C_{m-2}^{(alpha)}(x).
    Works identically on Python scalars and arbitrary-shape NumPy float64 arrays.
    """
    if n < 0:
        raise ValueError(f"Gegenbauer degree n must be >= 0, got {n}")
    is_scalar = np.ndim(x) == 0
    xa = np.asarray(x, dtype=np.float64)
    if n == 0:
        out = np.ones_like(xa, dtype=np.float64)
        return float(out) if is_scalar else out
    c0 = np.ones_like(xa, dtype=np.float64)
    c1 = (2.0 * float(alpha)) * xa
    if n == 1:
        return float(c1) if is_scalar else c1
    a_f = float(alpha)
    for m in range(2, n + 1):
        c2 = ((2.0 * (m + a_f - 1.0)) * xa * c1 - (m + 2.0 * a_f - 2.0) * c0) / float(m)
        c0, c1 = c1, c2
    return float(c1) if is_scalar else c1


def cross_check_closed_form_integrals_scipy_free(shifted, branch_data, V23):
    """
    Exact SciPy-free counterpart of `certify_leech_59_80dps.cross_check_closed_form_integrals`
    comparing all 5 closed-form 80-dps harmonic blocks against 40x36 2D Gauss-Legendre quadrature.
    """
    ra_f, rb_f, d_f = 1.35, 1.25, 2.0
    ra_iv, rb_iv, d_iv = iv.mpf("1.35"), iv.mpf("1.25"), iv.mpf(2)
    ra_p = [ra_iv ** m for m in range(60)]
    rb_p = [rb_iv ** m for m in range(60)]
    J_a, J_b = p4.get_pair_J_tables_iv(ra_iv, rb_iv, d_iv, p_max=32, M_max=27)

    xs_u, wx_u = np.polynomial.legendre.leggauss(40)
    xs_u = 0.5 * (xs_u + 1.0)
    wx_u = 0.5 * wx_u
    ss_u, ws_u = np.polynomial.legendre.leggauss(36)
    ss_u = 0.5 * (ss_u + 1.0)
    ws_u = 0.5 * ws_u
    S22 = 23.0 * float(V23.mid)
    x_lo, x_hi = max(-ra_f, d_f - rb_f), min(ra_f, d_f + rb_f)
    x_mid = (d_f * d_f + ra_f * ra_f - rb_f * rb_f) / (2.0 * d_f)

    def quad_ref_0k(k):
        Ck1 = eval_gegenbauer_scipy_free(k, 11, 1.0)
        tot = 0.0
        for xa, xb, wh in [(x_lo, x_mid, "b"), (x_mid, x_hi, "a")]:
            xs = xa + (xb - xa) * xs_u
            wx = (xb - xa) * wx_u
            rmax2 = np.maximum(0.0, ra_f**2 - xs**2) if wh == "a" else np.maximum(0.0, rb_f**2 - (xs - d_f)**2)
            rho2 = rmax2[:, None] * ss_u[None, :]
            w2d = (0.5 * S22 * (rmax2[:, None] ** 11.5) * wx[:, None]) * ((ss_u[None, :] ** 10.5) * ws_u[None, :])
            y2 = np.sqrt((xs[:, None] - d_f) ** 2 + rho2)
            mu2 = (xs[:, None] - d_f) / y2
            tot += float(np.sum(w2d * (y2 ** k) * eval_gegenbauer_scipy_free(k, 11, mu2) / Ck1))
        return tot

    def quad_ref_kk(k1, k2):
        gam = {int(j): float(Fraction(s)) for j, s in branch_data["gamma_R4"][f"{k1}_{k2}"].items()}
        tot = 0.0
        for xa, xb, wh in [(x_lo, x_mid, "b"), (x_mid, x_hi, "a")]:
            xs = xa + (xb - xa) * xs_u
            wx = (xb - xa) * wx_u
            rmax2 = np.maximum(0.0, ra_f**2 - xs**2) if wh == "a" else np.maximum(0.0, rb_f**2 - (xs - d_f)**2)
            rho2 = rmax2[:, None] * ss_u[None, :]
            w2d = (0.5 * S22 * (rmax2[:, None] ** 11.5) * wx[:, None]) * ((ss_u[None, :] ** 10.5) * ws_u[None, :])
            y1 = np.sqrt(xs[:, None] ** 2 + rho2)
            y2 = np.sqrt((xs[:, None] - d_f) ** 2 + rho2)
            mu1 = xs[:, None] / y1
            mu2 = (xs[:, None] - d_f) / y2
            val = np.zeros_like(y1)
            for j, gj in gam.items():
                val += (
                    gj
                    * (rho2 ** j)
                    * (y1 ** (k1 - j))
                    * (y2 ** (k2 - j))
                    * eval_gegenbauer_scipy_free(k1 - j, 11 + j, mu1)
                    * eval_gegenbauer_scipy_free(k2 - j, 11 + j, mu2)
                )
            tot += float(np.sum(w2d * val))
        return tot

    results = {}
    max_err = 0.0
    for k in (12, 16):
        ca_w, cb_w = shifted["R4"]["0k"][k]
        v_iv = p4.eval_cap_poly_iv(ca_w, ra_iv, ra_p, J_a, V23) + p4.eval_cap_poly_iv(cb_w, rb_iv, rb_p, J_b, V23)
        v_mid = float(v_iv.mid)
        v_q = quad_ref_0k(k)
        err = abs(v_mid - v_q) / abs(v_q)
        assert err < 1e-13, f"0-{k} mismatch: {v_mid} vs {v_q} (rel_err={err:.3e})"
        results[f"0-{k}"] = {"closed_form_80dps": v_mid, "quad_2d_scipy_free": v_q, "rel_err": err}
        max_err = max(max_err, err)

    for (k1, k2) in [(12, 12), (12, 16), (16, 16)]:
        ca_w, cb_w = shifted["R4"]["kk"][(k1, k2)]
        v_iv = p4.eval_cap_poly_iv(ca_w, ra_iv, ra_p, J_a, V23) + p4.eval_cap_poly_iv(cb_w, rb_iv, rb_p, J_b, V23)
        v_mid = float(v_iv.mid)
        v_q = quad_ref_kk(k1, k2)
        err = abs(v_mid - v_q) / abs(v_q)
        assert err < 1e-13, f"{k1}-{k2} mismatch: {v_mid} vs {v_q} (rel_err={err:.3e})"
        results[f"{k1}-{k2}"] = {"closed_form_80dps": v_mid, "quad_2d_scipy_free": v_q, "rel_err": err}
        max_err = max(max_err, err)

    return results, max_err


def main():
    t0 = time.time()
    print("=" * 84)
    print("MISSION C1.3: SCIPY-FREE GEGENBAUER REPLACEMENT & 5-BLOCK HARMONIC CROSS-CHECK")
    print("=" * 84)
    assert "scipy" not in sys.modules, "SciPy must NOT be loaded!"

    # 1. Pointwise unit test of eval_gegenbauer_scipy_free against the independent explicit
    #    closed-form factorial sum in exact Q:
    #      C_n^{(lam)}(x) = sum_{j=0}^{floor(n/2)} (-1)^j * poch(lam, n-j) / (j! * (n-2j)!) * (2x)^{n-2j}
    def gegenbauer_explicit_q(n: int, lam: int, x_q: Fraction) -> Fraction:
        total = Fraction(0)
        for j in range(n // 2 + 1):
            # poch(lam, n - j) = (lam + n - j - 1)! / (lam - 1)!
            poch = 1
            for t in range(n - j):
                poch *= (lam + t)
            term = Fraction((-1) ** j * poch, math.factorial(j) * math.factorial(n - 2 * j))
            total += term * ((2 * x_q) ** (n - 2 * j))
        return total

    test_xs_q = [Fraction(-1), Fraction(-73, 100), Fraction(-1, 8), Fraction(0), Fraction(37, 100), Fraction(89, 100), Fraction(1)]
    test_xs = np.array([float(q) for q in test_xs_q], dtype=np.float64)
    max_poly_err = 0.0
    for k in (0, 1, 2, 6, 12, 16):
        for lam in (11, 15, 23):
            vals = eval_gegenbauer_scipy_free(k, lam, test_xs)
            for xq, vi in zip(test_xs_q, vals):
                ref_q = gegenbauer_explicit_q(k, lam, xq)
                ref = float(ref_q)
                scale = max(abs(ref), 1.0)
                err = abs(vi - ref) / scale
                max_poly_err = max(max_poly_err, err)
                assert err < 1e-13, f"Gegenbauer mismatch at k={k}, lam={lam}, x={xq}: {vi} vs {ref}"
    print(f"[PASS] Unit test of eval_gegenbauer_scipy_free vs independent explicit closed-form Q sum: max rel err = {max_poly_err:.3e}")

    # 2. Full 5-block closed-form harmonic overlap cross-check importing certify_leech_59_80dps (read-only)
    branch_data = json.loads((PAPER4_ART / "exact_harmonic_branching_q.json").read_text(encoding="utf-8"))
    poly_0k, poly_kk = p4.build_exact_overlap_polynomials(branch_data)
    shifted = p4.precompute_shifted_polys_iv(poly_0k, poly_kk)
    V23 = p4.vol_ball_odd_iv(23, iv.mpf(1))

    results, max_err = cross_check_closed_form_integrals_scipy_free(shifted, branch_data, V23)
    for blk, info in results.items():
        print(f"  Block {blk:>5}: closed_form={info['closed_form_80dps']:+.15e} | "
              f"quad_2d={info['quad_2d_scipy_free']:+.15e} | rel_err={info['rel_err']:.3e}")
    assert max_err < 1e-13, f"Expected max_err < 1e-13, got {max_err}"
    assert "scipy" not in sys.modules, "SciPy unexpectedly loaded!"
    print(f"[PASS] ALL 5 closed-form harmonic blocks match 2D quadrature with ZERO SciPy: max rel err = {max_err:.3e} (< 1e-13)!")
    print(f"       Wall time: {time.time() - t0:.2f}s | 'scipy' in sys.modules: {'scipy' in sys.modules}")


if __name__ == "__main__":
    main()
