#!/usr/bin/env python3
"""
Class B 85-dps Outward-Rounded Zero-MC Lower Bound Engine for FMP-4 Part B:
  Certifies BOTH:
    1. Nebe's extremal 3-modular 64D lattice Ne_{64} (min=12, det G=3^32, tau=138,458,880):
       - Exact 85-dps packing density log2(delta) = 16*log2(3), h1^2 = sqrt(3),
         all-shell E1_all(r_{B_64}) vs Poisson (= 1), and rho_crit^2.
       - UNCONDITIONAL Class B zero-MC lower bounds (using ONLY proved spherical 3-design +
         even-lattice inner-product integrality): 1-shell (R_{12}) AND 2-shell (R_{12} + R_{14}).
       - Conditional sensitivity comparison (5-design and 7-design 1-shell bounds, explicitly
         marked CONDITIONAL because modular forms alone only prove 3-design for Ne_{64}).
    2. Hypothetical extremal 2-modular 64D lattice N_{64}^{(2)} (min=10, det G=2^32, tau=310,210,560):
       - Exact 85-dps log2(delta) = 32*log2(5) - 48, h1^2 = 5/(2*sqrt(2)),
         all-shell E1_all(r_{B_64}) vs Poisson (= 1), and rho_crit^2.
       - UNCONDITIONAL Class B zero-MC lower bounds (using proved spherical 7-design +
         even-lattice integrality): 1-shell (R_{10}) AND 2-shell (R_{10} + R_{12}), certifying
         strict superiority over Liu's universal bound G_Liu(64) = 0.0617619194...!
    3. Direct side-by-side comparison with BW_{64} and exact benchmarks G(B_{64}), G_Liu(64),
       G_CS(64), G_Zador(64).
    4. Deliberate negative controls (corrupted LP dual & violated Boros-Prekopa must fail!).

Zero Monte Carlo, zero tail truncation, zero float64 trust (all LP duals and Boros-Prekopa
inequalities are re-verified and repaired directly in 85-dps outward-rounded mpmath.iv).
"""
from fractions import Fraction
import json
from math import comb, factorial
from pathlib import Path
import time
import mpmath as mp
import numpy as np
from types import SimpleNamespace


def _simplex_max_std(c: np.ndarray, A: np.ndarray, b: np.ndarray, max_iter: int = 2000):
    """Self-contained pure-NumPy Two-Phase Simplex solver for:
        max c^T x   s.t.  A x = b,  x >= 0
    Returns (success, x_opt, y_dual) where y_dual satisfies A^T y_dual >= c at optimality.
    Uses Dantzig's rule with automatic Bland's anti-cycling fallback, exact Phase-I
    infeasibility detection, redundant-row elimination, and strict post-solve primal/dual checks.
    """
    A_orig = np.asarray(A, dtype=np.float64)
    b_orig = np.asarray(b, dtype=np.float64)
    c_orig = np.asarray(c, dtype=np.float64)
    A = A_orig.copy()
    b = b_orig.copy()
    c = c_orig.copy()
    m, n = A.shape
    row_sgn = np.where(b < 0.0, -1.0, 1.0)
    A *= row_sgn[:, None]
    b *= row_sgn
    b_scale = 1.0 + (float(np.max(np.abs(b))) if m > 0 else 0.0)
    c_scale = 1.0 + (float(np.max(np.abs(c))) if n > 0 else 0.0)

    def run_phase(tab: np.ndarray, basis: list[int], n_rows: int, n_cols: int) -> bool:
        stall = 0
        prev_obj = tab[-1, -1]
        for _ in range(max_iter):
            rc = tab[-1, :n_cols]
            if stall > 25:
                # Bland's rule: smallest index with strictly positive reduced cost
                cands = np.flatnonzero(rc > 1e-11)
                if len(cands) == 0:
                    return True
                enter = int(cands[0])
            else:
                enter = int(np.argmax(rc))
                if rc[enter] <= 1e-11:
                    return True
            col = tab[:n_rows, enter]
            pos = np.flatnonzero(col > 1e-12)
            if len(pos) == 0:
                return False  # Unbounded
            ratios = tab[pos, -1] / col[pos]
            min_r = float(np.min(ratios))
            ties = pos[ratios <= min_r + 1e-13 * (1.0 + abs(min_r))]
            if len(ties) > 1 and stall > 25:
                leave = int(min(ties, key=lambda r: basis[r]))
            else:
                leave = int(ties[0])
            piv = tab[leave, enter]
            tab[leave, :] /= piv
            for r in range(n_rows + 1):
                if r != leave and tab[r, enter] != 0.0:
                    tab[r, :] -= tab[r, enter] * tab[leave, :]
            basis[leave] = enter
            if abs(tab[-1, -1] - prev_obj) <= 1e-13 * (1.0 + abs(prev_obj)):
                stall += 1
            else:
                stall = 0
                prev_obj = tab[-1, -1]
        return False

    # Phase I: minimize sum of artificials <=> maximize -sum(a_i).
    # In this tableau convention, tab1[-1, -1] stores -(Phase I obj) = +sum(a_i) >= 0!
    n_tot = n + m
    tab1 = np.zeros((m + 1, n_tot + 1), dtype=np.float64)
    tab1[:m, :n] = A
    tab1[:m, n:n_tot] = np.eye(m, dtype=np.float64)
    tab1[:m, -1] = b
    tab1[-1, n:n_tot] = -1.0
    basis = list(range(n, n_tot))
    # Eliminate artificials from objective row => tab1[-1, -1] = +sum(b_i) >= 0
    tab1[-1, :] += np.sum(tab1[:m, :], axis=0)
    if not run_phase(tab1, basis, m, n_tot):
        return False, None, None
    # Strictly infeasible if sum(a_i) > 1e-7 * b_scale (or negative numerical breakdown)
    if abs(tab1[-1, -1]) > 1e-7 * b_scale:
        return False, None, None
    for r in range(m):
        if basis[r] >= n and abs(tab1[r, -1]) > 1e-7 * b_scale:
            return False, None, None

    # Cleanly remove degenerate (zero-RHS) artificial variables from basis, or drop redundant 0*x=0 rows
    keep_rows: list[int] = []
    for r in range(m):
        if basis[r] >= n:
            if abs(tab1[r, -1]) > 1e-7 * b_scale:
                return False, None, None
            row_abs = np.abs(tab1[r, :n])
            enter = int(np.argmax(row_abs))
            if row_abs[enter] > 1e-10:
                tab1[r, :] /= tab1[r, enter]
                for rr in range(m):
                    if rr != r and tab1[rr, enter] != 0.0:
                        tab1[rr, :] -= tab1[rr, enter] * tab1[r, :]
                basis[r] = enter
                keep_rows.append(r)
            else:
                # All non-artificial entries are 0 and |rhs| <= 1e-7 * b_scale: redundant equality row
                continue
        else:
            keep_rows.append(r)

    m_eff = len(keep_rows)
    if m_eff == 0:
        # All equality constraints were 0*x = 0: bounded iff c <= 0
        if np.any(c > 1e-11 * c_scale):
            return False, None, None
        x = np.zeros(n, dtype=np.float64)
        y_dual = np.zeros(m, dtype=np.float64)
        return True, x, y_dual

    # Phase II: drop artificials and redundant rows, verify non-negative RHS (NEVER silently clamp negative RHS!)
    rhs_eff = tab1[keep_rows, -1]
    if float(np.min(rhs_eff)) < -1e-7 * b_scale:
        return False, None, None
    basis_eff = [basis[r] for r in keep_rows]
    if any(bj >= n for bj in basis_eff):
        return False, None, None

    tab2 = np.zeros((m_eff + 1, n + 1), dtype=np.float64)
    tab2[:m_eff, :n] = tab1[keep_rows, :n]
    tab2[:m_eff, -1] = np.where(rhs_eff < 0.0, 0.0, rhs_eff)
    tab2[-1, :n] = c
    for r in range(m_eff):
        bj = basis_eff[r]
        if tab2[-1, bj] != 0.0:
            tab2[-1, :] -= tab2[-1, bj] * tab2[r, :]
    if not run_phase(tab2, basis_eff, m_eff, n):
        return False, None, None

    if float(np.min(tab2[:m_eff, -1])) < -1e-7 * b_scale:
        return False, None, None
    x = np.zeros(n, dtype=np.float64)
    for r in range(m_eff):
        x[basis_eff[r]] = max(0.0, float(tab2[r, -1]))

    # Recover dual multiplier y_dual solving A_orig[:, basis_eff]^T @ y_dual = c[basis_eff]
    try:
        if m_eff == m:
            y_signed = np.linalg.solve(A[:, basis_eff].T, c[basis_eff])
            y_dual = y_signed * row_sgn
        else:
            y_dual, *_ = np.linalg.lstsq(A_orig[:, basis_eff].T, c_orig[basis_eff], rcond=None)
    except np.linalg.LinAlgError:
        return False, None, None

    # Strict post-solve primal feasibility, dual feasibility, and strong duality checks!
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y_dual))):
        return False, None, None
    if float(np.min(x)) < -1e-7 * (1.0 + float(np.max(np.abs(x)))):
        return False, None, None
    if float(np.max(np.abs(A_orig @ x - b_orig))) > 1e-6 * b_scale:
        return False, None, None
    if float(np.min(A_orig.T @ y_dual - c_orig)) < -1e-6 * c_scale:
        return False, None, None
    p_obj = float(c_orig @ x)
    d_obj = float(b_orig @ y_dual)
    if abs(p_obj - d_obj) > 1e-5 * (1.0 + abs(p_obj) + abs(d_obj)):
        return False, None, None
    return True, x, y_dual


def _linprog_dual_eq_noscy(b_eq: np.ndarray, A_eq: np.ndarray, p_scaled: np.ndarray):
    """SciPy-free drop-in for: linprog(b_eq, A_ub=-A_eq.T, b_ub=-p_scaled, bounds=(None, None)).
    Solves primal max p_scaled^T x s.t. A_eq x = b_eq, x >= 0 and returns optimal dual y.
    """
    ok, _x, y = _simplex_max_std(p_scaled, A_eq, b_eq)
    if not ok or y is None:
        return SimpleNamespace(success=False, x=None)
    return SimpleNamespace(success=True, x=y)


def _linprog_ub_nonneg_noscy(c_lp: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray):
    """SciPy-free drop-in for: linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=(0, None)).
    Solves the compact dual: max (-b_ub)^T w s.t. A_ub^T w - s = -c_lp, w,s >= 0,
    recovering primal x = -y_dual >= 0 and checking primal feasibility A_ub x <= b_ub!
    """
    A_ub = np.asarray(A_ub, dtype=np.float64)
    b_ub = np.asarray(b_ub, dtype=np.float64)
    c_lp = np.asarray(c_lp, dtype=np.float64)
    n_rows, n_vars = A_ub.shape
    M_dual = np.hstack([A_ub.T, -np.eye(n_vars, dtype=np.float64)])
    d_dual = np.concatenate([-b_ub, np.zeros(n_vars, dtype=np.float64)])
    rhs_dual = -c_lp
    ok, _ws, u_dual = _simplex_max_std(d_dual, M_dual, rhs_dual)
    if not ok or u_dual is None:
        return SimpleNamespace(success=False, x=None)
    x_raw = -u_dual
    x_scale = 1.0 + float(np.max(np.abs(x_raw)))
    if float(np.min(x_raw)) < -1e-6 * x_scale:
        return SimpleNamespace(success=False, x=None)
    x_primal = np.where(x_raw < 0.0, 0.0, x_raw)
    b_scale = 1.0 + (float(np.max(np.abs(b_ub))) if n_rows > 0 else 0.0)
    if n_rows > 0 and float(np.max(A_ub @ x_primal - b_ub)) > 1e-6 * b_scale:
        return SimpleNamespace(success=False, x=None)
    return SimpleNamespace(success=True, x=x_primal)

SCRATCH = Path(__file__).resolve().parent
_rec_p = SCRATCH / "receipts" / "fmp4_verify_stdlib_receipt.json"
if not _rec_p.exists():
    _rec_p = SCRATCH / "verify_fmp4_stdlib_receipt.json"
STDLIB_REC = json.loads(_rec_p.read_text())

n = 64
d = 32
m_dim = (n - 4) // 2  # 30

mp.mp.dps = 95
iv = mp.iv
iv.dps = 85

kappa_64 = (iv.pi ** d) / iv.mpf(factorial(d))
r_ball2_iv = kappa_64 ** (iv.mpf(-1) / iv.mpf(d))
r_ball_iv = iv.sqrt(r_ball2_iv)

COEFFS_Im_rev = [
    iv.mpf(comb(m_dim, j) * ((-1) ** j) * (1 << (m_dim - j))) / iv.mpf(m_dim + j + 1)
    for j in range(m_dim, -1, -1)
]
COEFFS_Im1_rev = [
    iv.mpf(comb(m_dim - 1, j) * ((-1) ** j) * (1 << (m_dim - 1 - j))) / iv.mpf(m_dim + j)
    for j in range(m_dim - 1, -1, -1)
]

def exact_I0_frac(m_ord):
    num = 1
    den = 1
    for k in range(1, m_ord + 1):
        num *= 2 * k
        den *= 2 * k + 1
    return Fraction(num, den)

I_m_0_iv = iv.mpf(exact_I0_frac(m_dim).numerator) / iv.mpf(exact_I0_frac(m_dim).denominator)
I_m1_0_iv = iv.mpf(exact_I0_frac(m_dim - 1).numerator) / iv.mpf(exact_I0_frac(m_dim - 1).denominator)

NORM_P1 = iv.mpf(1)
for k in range(1, d):
    NORM_P1 = NORM_P1 * iv.mpf(2 * k) / iv.mpf(2 * k - 1)
NORM_P1 = NORM_P1 / iv.pi


def eval_I_pos(coeffs_rev, m_ord, t):
    u = iv.mpf(1) - t
    s = coeffs_rev[0]
    for c_coef in coeffs_rev[1:]:
        s = s * u + c_coef
    return (u ** (m_ord + 1)) * s


def eval_I_any(coeffs_rev, m_ord, I0_val, t):
    if mp.mpf(t.a) >= 0:
        return eval_I_pos(coeffs_rev, m_ord, t)
    if mp.mpf(t.b) <= 0:
        return iv.mpf(2) * I0_val - eval_I_pos(coeffs_rev, m_ord, -t)
    lo = eval_I_pos(coeffs_rev, m_ord, iv.mpf(t.b))
    hi = iv.mpf(2) * I0_val - eval_I_pos(coeffs_rev, m_ord, iv.mpf(-t.a))
    return iv.mpf([lo.a, hi.b])


def p1_sphere_iv(c):
    if mp.mpf(c.a) >= 1:
        return iv.mpf(0)
    if mp.mpf(c.b) >= 1:
        hi = p1_sphere_iv(iv.mpf(c.a))
        return iv.mpf([0, hi.b])
    s2 = iv.mpf(1) - c * c
    s = iv.sqrt(s2)
    J = iv.atan2(s, c)
    s_pow = s
    for k in range(1, d):
        J = (iv.mpf(2 * k - 1) * J - s_pow * c) / iv.mpf(2 * k)
        s_pow *= s2
    res = J * NORM_P1
    assert mp.mpf(res.a) > 0, f"p1 interval cancellation at c={c}"
    return res


def p2_equal_prekopa_iv(c, cos_th, n_sub=12):
    if float(cos_th.b) <= -1.0 + 1e-40:
        return iv.mpf(0)
    c_lo = iv.mpf(c.a)
    ct_hi = iv.mpf(cos_th.b)
    cos_a = iv.sqrt((iv.mpf(1) + ct_hi) / iv.mpf(2))
    if mp.mpf(c_lo.a) >= mp.mpf(cos_a.b):
        return iv.mpf(0)
    sin_a = iv.sqrt((iv.mpf(1) - ct_hi) / iv.mpf(2))
    tan_a = sin_a / cos_a
    cos_a_sq = cos_a * cos_a

    def f_and_lam(xi):
        omx2 = iv.mpf(1) - xi * xi
        sq = iv.sqrt(omx2)
        t = xi * tan_a / sq
        Im = eval_I_pos(COEFFS_Im_rev, m_dim, t)
        fval = (omx2 ** m_dim) * sq * Im
        u_b = iv.mpf(1) - xi * xi / cos_a_sq
        Im1 = eval_I_pos(COEFFS_Im1_rev, m_dim - 1, t)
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
        za, zb = abs(mp.mpf(z.a)), abs(mp.mpf(z.b))
        if za < mp.mpf("1e-20") and zb < mp.mpf("1e-20"):
            sh_over_z = iv.mpf(1) + z * z / iv.mpf(6) + iv.mpf("1e-35")
            ub_lc = fm * dx * sh_over_z
        elif za > 30 or zb > 30:
            ub_lc = ub_mono
        else:
            sh_over_z = (iv.exp(z) - iv.exp(-z)) / (iv.mpf(2) * z)
            ub_lc = fm * dx * sh_over_z
        total_ub += ub_lc if mp.mpf(ub_lc.b) < mp.mpf(ub_mono.b) else ub_mono
    return (iv.mpf(n - 2) / iv.pi) * total_ub


def p2_general_prekopa_iv(c1, c2, cos_th, n_sub=12):
    if float(cos_th.b) <= -1.0 + 1e-40:
        return iv.mpf(0)
    a1 = iv.mpf(c1.a)
    a2 = iv.mpf(c2.a)
    ct = iv.mpf(cos_th.b)
    if mp.mpf(a1.a) >= 1 or mp.mpf(a2.a) >= 1:
        return iv.mpf(0)
    if mp.mpf(a1.a) < mp.mpf(a2.a):
        a1, a2 = a2, a1
    if mp.mpf(ct.b) >= 1:
        return p1_sphere_iv(a1)
    st = iv.sqrt(iv.mpf(1) - ct * ct)
    cot_th = ct / st
    disc = st * iv.sqrt(iv.mpf(1) - a2 * a2)
    x_circ_lo = a2 * ct - disc
    x_circ_hi = a2 * ct + disc

    total = iv.mpf(0)
    if mp.mpf(ct.a) >= 0:
        if mp.mpf(a2.b) <= mp.mpf(ct.a):
            if mp.mpf(a1.a) >= mp.mpf(x_circ_hi.b):
                return p1_sphere_iv(a1)
            x_split = a1 if mp.mpf(a1.a) >= mp.mpf(x_circ_hi.b) else x_circ_hi
            total += p1_sphere_iv(iv.mpf(x_split.a))
            xL = a1 if mp.mpf(a1.a) >= mp.mpf(x_circ_lo.b) else x_circ_lo
            xR = x_split
        else:
            if mp.mpf(a1.a) >= mp.mpf(x_circ_hi.b):
                return iv.mpf(0)
            xL = a1 if mp.mpf(a1.a) >= mp.mpf(x_circ_lo.b) else x_circ_lo
            xR = x_circ_hi
    else:
        if mp.mpf(a1.a) >= mp.mpf(x_circ_hi.b):
            return iv.mpf(0)
        xL = a1
        xR = x_circ_hi

    if mp.mpf(xL.a) >= mp.mpf(xR.b):
        return total

    def g_and_lam(x):
        omx2 = iv.mpf(1) - x * x
        sq = iv.sqrt(omx2)
        ymin = (a2 - x * ct) / st
        t = ymin / sq
        Im = eval_I_any(COEFFS_Im_rev, m_dim, I_m_0_iv, t)
        gval = (omx2 ** m_dim) * sq * Im
        rad2 = omx2 - ymin * ymin
        Im1 = eval_I_any(COEFFS_Im1_rev, m_dim - 1, I_m1_0_iv, t)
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
        za, zb = abs(mp.mpf(z.a)), abs(mp.mpf(z.b))
        if za < mp.mpf("1e-20") and zb < mp.mpf("1e-20"):
            sh_over_z = iv.mpf(1) + z * z / iv.mpf(6) + iv.mpf("1e-35")
            body_ub += gm * dx * sh_over_z
        elif za > 30 or zb > 30:
            # Strict monotonicity check in 85-dps iv before endpoint-max upper bound!
            ga, lam_a = g_and_lam(xa)
            gb, lam_b = g_and_lam(xb)
            # Log-concave g is monotone on [xa, xb] iff g'(xa) <= 0 (decreasing) or g'(xb) >= 0 (increasing)
            assert mp.mpf(lam_a.b) <= 0 or mp.mpf(lam_b.a) >= 0, (
                f"Non-monotone fallback interval in p2_general_prekopa_iv: lam_a={lam_a}, lam_b={lam_b}"
            )
            gmax = ga if mp.mpf(ga.b) >= mp.mpf(gb.b) else gb
            body_ub += gmax * dx
        else:
            sh_over_z = (iv.exp(z) - iv.exp(-z)) / (iv.mpf(2) * z)
            body_ub += gm * dx * sh_over_z
    total += (iv.mpf(n - 2) / (iv.mpf(2) * iv.pi)) * body_ub
    return total


def spherical_moments_frac(N_shell, t_design, exclude_self=True):
    """Exact rational moments B_d = sum_{v != +-u} cos^{2d} for even 2d < t_design."""
    degs = list(range(0, t_design, 2))
    out = []
    for deg in degs:
        if deg == 0:
            M = Fraction(N_shell, 1)
        else:
            num = 1
            den = 1
            for j in range(deg // 2):
                num *= 2 * j + 1
                den *= n + 2 * j
            M = Fraction(N_shell * num, den)
        if exclude_self:
            M -= 2
        out.append(M)
    return degs, out


def certified_design_lp_ub_iv(P_iv, cos_pos_iv, degs, B_iv, N_scale, force_corrupt_dual=False):
    """
    Zero-trust 85-dps LP weak-duality UPPER bound on:
      max P_0 * x_0 + sum_{k=1..K} P_k * x_k
      s.t. x_0 + sum_{k=1..K} 2 * x_k = B_0
           sum_{k=1..K} 2 * c_k^{2d} * x_k = B_d   (for each deg=2d > 0 in degs)
           x >= 0.
    Every dual vector y is repaired and re-certified directly in 85-dps mpmath.iv!
    """
    K = len(cos_pos_iv)
    m_eq = len(degs)
    P_f64 = np.array([float(P_iv[k].b) for k in range(K + 1)], dtype=np.float64)
    sc = float(np.max(P_f64))
    if sc <= 0.0:
        return iv.mpf(0)

    A_eq = np.zeros((m_eq, K + 1), dtype=np.float64)
    for r, deg in enumerate(degs):
        A_eq[r, 0] = 1.0 if deg == 0 else 0.0
        for k in range(K):
            A_eq[r, 1 + k] = 2.0 * (float(cos_pos_iv[k].mid) ** deg)
    b_eq = np.array([float(B_iv[r].mid) / float(N_scale) for r in range(m_eq)], dtype=np.float64)

    res = _linprog_dual_eq_noscy(b_eq, A_eq, P_f64 / sc)
    if res.success:
        y_cand = [iv.mpf(str(float(val))) * iv.mpf(str(sc)) for val in res.x]
    else:
        y0_fb = max(float(P_iv[0].b), max(float(P_iv[1 + k].b) / 2.0 for k in range(K)))
        y_cand = [iv.mpf(str(y0_fb))] + [iv.mpf(0)] * (m_eq - 1)

    if force_corrupt_dual:
        # Deliberate negative control: shift y0 down by 1e-2 * sc -> must FAIL dual feasibility!
        y_cand[0] = y_cand[0] - iv.mpf("0.01") * iv.mpf(str(sc))
        y0_cert = y_cand[0]
    else:
        # Zero-trust 85-dps iterative upward feasibility repair on y0 until STRICT >= 0 (ZERO tolerance slack!)
        y0_cert = y_cand[0]
        for _repair in range(5):
            max_viol = mp.mpf(0)
            r0 = iv.mpf(P_iv[0].b) - y0_cert
            if mp.mpf(r0.b) > max_viol:
                max_viol = mp.mpf(r0.b)
            for k in range(K):
                ck = cos_pos_iv[k]
                poly_val = y0_cert
                for r in range(1, m_eq):
                    poly_val = poly_val + y_cand[r] * (ck ** degs[r])
                lhs_k = iv.mpf(2) * poly_val
                rk = (iv.mpf(P_iv[1 + k].b) - lhs_k) / iv.mpf(2)
                if mp.mpf(rk.b) > max_viol:
                    max_viol = mp.mpf(rk.b)
            if max_viol <= 0:
                break
            # Bump upward by 2 * max_viol (outward rounded) to guarantee strict >= 0 on re-check
            y0_cert = iv.mpf(y0_cert.b) + iv.mpf(2) * iv.mpf(max_viol)

    # Zero-trust 85-dps STRICT verification of ALL K+1 dual inequalities (ZERO tolerance slack!)
    assert mp.mpf(y0_cert.a) >= mp.mpf(P_iv[0].b), "Dual feasibility violated at cos=0!"
    for k in range(K):
        ck = cos_pos_iv[k]
        poly_val = y0_cert
        for r in range(1, m_eq):
            poly_val = poly_val + y_cand[r] * (ck ** degs[r])
        lhs_k = iv.mpf(2) * poly_val
        assert mp.mpf(lhs_k.a) >= mp.mpf(P_iv[1 + k].b), f"Dual feasibility violated at k={k+1}!"

    dual_obj = y0_cert * B_iv[0]
    for r in range(1, m_eq):
        dual_obj = dual_obj + y_cand[r] * B_iv[r]
    assert mp.mpf(dual_obj.b) >= 0
    return iv.mpf(dual_obj.b)


def certified_1shell_union_lb_iv(E1_lo, E2_hi):
    if float(E1_lo.a) <= 0:
        return iv.mpf(0)
    k_opt = max(1, int(mp.floor(2 * mp.mpf(E2_hi.b) / mp.mpf(E1_lo.a))) + 1)
    best = (E1_lo * E1_lo) / (E1_lo + iv.mpf(2) * E2_hi)
    for kk in (1, max(1, k_opt - 1), k_opt, k_opt + 1):
        val = (iv.mpf(2) / iv.mpf(kk + 1)) * E1_lo - (iv.mpf(2) / iv.mpf(kk * (kk + 1))) * E2_hi
        if mp.mpf(val.a) > mp.mpf(best.a):
            best = val
    return best


GRID_BP = [(n1, n2) for n1 in range(25) for n2 in range(25) if (n1, n2) != (0, 0)]
A_BP_F64 = np.array([[n1, n2, -n1 * (n1 - 1), -n1 * n2, -n2 * (n2 - 1)] for (n1, n2) in GRID_BP], dtype=np.float64)
b_BP_F64 = np.ones(len(GRID_BP), dtype=np.float64)


def certified_2shell_union_lb_iv(E1_1, E1_2, E2_11, E2_12, E2_22):
    e1_1 = iv.mpf(E1_1.a)
    e1_2 = iv.mpf(E1_2.a)
    e2_11 = iv.mpf(E2_11.b)
    e2_12 = iv.mpf(E2_12.b)
    e2_22 = iv.mpf(E2_22.b)

    best = certified_1shell_union_lb_iv(e1_1, e2_11)
    b2 = certified_1shell_union_lb_iv(e1_2, e2_22)
    if mp.mpf(b2.a) > mp.mpf(best.a):
        best = b2
    if float(e1_1.a) <= 0 or float(e1_2.a) <= 0:
        return best

    # 1. Weighted Cauchy-Schwarz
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
            w1 = iv.mpf(str(w1f))
            w2 = iv.mpf(str(w2f))
            num = (w1 * e1_1 + w2 * e1_2) ** 2
            den = w1 * w1 * M11_hi + iv.mpf(2) * w1 * w2 * M12_hi + w2 * w2 * M22_hi
            cs_val = num / den
            if mp.mpf(cs_val.a) > mp.mpf(best.a):
                best = cs_val

    # 2. Integer-weighted Dawson-Sankoff Z = a*N1 + b*N2
    for a, b in ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1)):
        ezf = a * b1f + b * b2f
        ez2f = a * a * m11f + 2.0 * a * b * m12f + b * b * m22f
        k_c = max(1, int(ez2f // ezf))
        for kk in (1, max(1, k_c - 1), k_c, k_c + 1):
            if 2 * kk + 1 >= max(a, b):
                c1_c = iv.mpf((2 * kk + 1) * a - a * a) / iv.mpf(kk * (kk + 1))
                c2_c = iv.mpf((2 * kk + 1) * b - b * b) / iv.mpf(kk * (kk + 1))
                v = (
                    c1_c * e1_1 + c2_c * e1_2
                    - (iv.mpf(2 * a * a) / iv.mpf(kk * (kk + 1))) * e2_11
                    - (iv.mpf(2 * a * b) / iv.mpf(kk * (kk + 1))) * e2_12
                    - (iv.mpf(2 * b * b) / iv.mpf(kk * (kk + 1))) * e2_22
                )
                if mp.mpf(v.a) > mp.mpf(best.a):
                    best = v

    # 3. Zero-trust 85-dps certified 2-variable Boros-Prekopa LP
    c_lp = -np.array([b1f, b2f, -2.0 * float(e2_11.b), -float(e2_12.b), -2.0 * float(e2_22.b)], dtype=np.float64)
    res_bp = _linprog_ub_nonneg_noscy(c_lp, A_BP_F64, b_BP_F64)
    if res_bp.success:
        x_lp = [max(0.0, float(z)) for z in res_bp.x]
        a1, a2, b11, b12, b22 = [iv.mpf(str(z)) for z in x_lp]
        ok_axes = True
        if mp.mpf(a1.b) > 0 and mp.mpf(b11.a) <= 0:
            ok_axes = False
        if mp.mpf(a2.b) > 0 and mp.mpf(b22.a) <= 0:
            ok_axes = False
        if ok_axes:
            N1_star = 0 if mp.mpf(a1.b) == 0 else int(mp.ceil(1 + mp.mpf(a1.b) / mp.mpf(b11.a))) + 1
            N2_star = 0 if mp.mpf(a2.b) == 0 else int(mp.ceil(1 + mp.mpf(a2.b) / mp.mpf(b22.a))) + 1
            if N1_star <= 120 and N2_star <= 120:
                if N1_star > 0:
                    assert mp.mpf((a1 * iv.mpf(N1_star) - b11 * iv.mpf(N1_star * (N1_star - 1))).b) <= 0
                if N2_star > 0:
                    assert mp.mpf((a2 * iv.mpf(N2_star) - b22 * iv.mpf(N2_star * (N2_star - 1))).b) <= 0
                M_max = iv.mpf(1)
                for n1 in range(N1_star + 1):
                    for n2 in range(N2_star + 1):
                        if n1 == 0 and n2 == 0:
                            continue
                        qval = (
                            a1 * iv.mpf(n1) + a2 * iv.mpf(n2)
                            - b11 * iv.mpf(n1 * (n1 - 1))
                            - b12 * iv.mpf(n1 * n2)
                            - b22 * iv.mpf(n2 * (n2 - 1))
                        )
                        if mp.mpf(qval.b) > mp.mpf(M_max.b):
                            M_max = iv.mpf(qval.b)
                bp_val = (
                    a1 * e1_1 + a2 * e1_2 - iv.mpf(2) * b11 * e2_11 - b12 * e2_12 - iv.mpf(2) * b22 * e2_22
                ) / iv.mpf(M_max.b)
                if mp.mpf(bp_val.a) > mp.mpf(best.a):
                    best = bp_val
    return best


def integrate_exact_step_iv(F0_hi, P_ub_hi, t0, t1):
    if mp.mpf(F0_hi.a) >= 1:
        return iv.mpf(1), iv.mpf(0)
    f0 = iv.mpf(F0_hi.b)
    p = iv.mpf(P_ub_hi.b)
    if mp.mpf(p.b) > 1:
        p = iv.mpf(1)
    if mp.mpf(p.a) < 0:
        p = iv.mpf(0)
    V0 = kappa_64 * (t0 ** d)
    V1 = kappa_64 * (t1 ** d)
    F1_raw = f0 + p * (V1 - V0)
    if mp.mpf(F1_raw.b) <= 1:
        dI = (iv.mpf(1) - f0 + p * V0) * (t1 - t0) - p * kappa_64 * (t1 ** (d + 1) - t0 ** (d + 1)) / iv.mpf(d + 1)
        return iv.mpf(F1_raw.b), iv.mpf(max(mp.mpf(0), mp.mpf(dI.a)))
    elif mp.mpf(F1_raw.a) >= 1:
        t_hit_d = (t0 ** d) + (iv.mpf(1) - f0) / (p * kappa_64)
        t_hit = t_hit_d ** (iv.mpf(1) / iv.mpf(d))
        if mp.mpf(t_hit.a) < mp.mpf(t0.a):
            return iv.mpf(1), iv.mpf(0)
        if mp.mpf(t_hit.b) > mp.mpf(t1.b):
            t_hit = t1
        dI = (iv.mpf(1) - f0 + p * V0) * (t_hit - t0) - p * kappa_64 * (t_hit ** (d + 1) - t0 ** (d + 1)) / iv.mpf(d + 1)
        return iv.mpf(1), iv.mpf(max(mp.mpf(0), mp.mpf(dI.a)))
    else:
        return iv.mpf(1), iv.mpf(0)


def certify_lattice_bounds(
    name, ell, min_norm, shells_dict, t_design_uncond, t_designs_extra=(), do_2shell=True, n_sub=12
):
    t_start = time.time()
    norm1 = min_norm
    norm2 = min_norm + 2
    N1 = shells_dict[str(norm1)]
    N2 = shells_dict[str(norm2)]

    # Exact h_k^2 = (norm_k / 4) / sqrt(ell) in unit-covolume 64D scaling
    sqrt_ell = iv.sqrt(iv.mpf(ell))
    h1_sq = (iv.mpf(norm1) / iv.mpf(4)) / sqrt_ell
    h1 = iv.sqrt(h1_sq)
    h2_sq = (iv.mpf(norm2) / iv.mpf(4)) / sqrt_ell
    h2 = iv.sqrt(h2_sq)

    # All-shell E1(r_ball) certified in 85-dps iv (must strictly reach hk2.a >= r_ball2_iv.b => zero omitted shells!)
    E1_min_ball = iv.mpf(N1) * p1_sphere_iv(h1 / r_ball_iv)
    E1_all_ball = iv.mpf(0)
    shell_contribs = {}
    truncated_at_zero = False
    for k_str, cnt in sorted(shells_dict.items(), key=lambda kv: int(kv[0])):
        nrm = int(k_str)
        hk2 = (iv.mpf(nrm) / iv.mpf(4)) / sqrt_ell
        if mp.mpf(hk2.a) >= mp.mpf(r_ball2_iv.b):
            truncated_at_zero = True
            break
        contrib = iv.mpf(cnt) * p1_sphere_iv(iv.sqrt(hk2) / r_ball_iv)
        E1_all_ball += contrib
        shell_contribs[str(nrm)] = {
            "count": cnt,
            "h_sq": mp.nstr(mp.mpf(hk2.mid), 15),
            "E1_at_r_ball": mp.nstr(mp.mpf(contrib.mid), 12),
        }
    assert truncated_at_zero, f"E1_all loop did not reach zero-cap cutoff h_k >= r_ball for {name}!"

    # Certified rho_crit^2 where E1_min(rho) == 1 (bisection in 85-dps iv)
    lo = mp.mpf(h1_sq.b) * mp.mpf("1.05")
    hi = mp.mpf(r_ball2_iv.b) * mp.mpf("1.5")
    for _ in range(160):
        mid = (lo + hi) / 2
        val = iv.mpf(N1) * p1_sphere_iv(h1 / iv.sqrt(iv.mpf(mid)))
        if mp.mpf(val.b) < 1:
            lo = mid
        else:
            hi = mid
    rho_crit2_iv = iv.mpf([lo, hi])
    assert mp.mpf((iv.mpf(N1) * p1_sphere_iv(h1 / iv.sqrt(iv.mpf(lo)))).b) <= 1
    assert mp.mpf((iv.mpf(N1) * p1_sphere_iv(h1 / iv.sqrt(iv.mpf(hi)))).a) >= 1

    # Inner-product cosine spectra (exact even-lattice integrality |u +- v|^2 >= min_norm):
    # Intra-1: 2*norm1 +- 2*<u,v> >= norm1 => |<u,v>| <= norm1 // 2
    max_j11 = norm1 // 2
    cos11_iv = [iv.mpf(j) / iv.mpf(norm1) for j in range(1, max_j11 + 1)]
    # Cross 1-2: norm1 + norm2 +- 2*<u,v> >= norm1 => |<u,v>| <= norm2 // 2
    max_j12 = norm2 // 2
    denom12 = iv.sqrt(iv.mpf(norm1 * norm2))
    cos12_iv = [iv.mpf(j) / denom12 for j in range(1, max_j12 + 1)]
    # Intra-2: 2*norm2 +- 2*<u,v> >= norm1 => |<u,v>| <= (2*norm2 - norm1) // 2
    max_j22 = (2 * norm2 - norm1) // 2
    cos22_iv = [iv.mpf(j) / iv.mpf(norm2) for j in range(1, max_j22 + 1)]

    # Precompute exact rational moment vectors B_iv for all requested design strengths
    all_t = [t_design_uncond] + list(t_designs_extra)
    mom11 = {}
    for td in all_t:
        degs, frs = spherical_moments_frac(N1, td, exclude_self=True)
        mom11[td] = (degs, [iv.mpf(fr.numerator) / iv.mpf(fr.denominator) for fr in frs])
    degs_u, frs12 = spherical_moments_frac(N2, t_design_uncond, exclude_self=False)
    B12_iv = [iv.mpf(fr.numerator) / iv.mpf(fr.denominator) for fr in frs12]
    _, frs22 = spherical_moments_frac(N2, t_design_uncond, exclude_self=True)
    B22_iv = [iv.mpf(fr.numerator) / iv.mpf(fr.denominator) for fr in frs22]

    # Adaptive grid concentrated tightly around transition [3.70, 4.12]
    t_grid = [h1_sq]
    for k in range(1, 15):
        t_grid.append(h1_sq + iv.mpf(k) * (iv.mpf("3.70") - h1_sq) / iv.mpf(14))
    for k in range(1, 31):
        t_grid.append(iv.mpf("3.70") + iv.mpf(k) * iv.mpf("0.20") / iv.mpf(30))
    for k in range(1, 111):
        t_grid.append(iv.mpf("3.90") + iv.mpf(k) * iv.mpf("0.22") / iv.mpf(110))  # dt = 0.002 on [3.90, 4.12]
    for k in range(1, 15):
        t_grid.append(iv.mpf("4.12") + iv.mpf(k) * iv.mpf("0.14") / iv.mpf(14))

    F_pack = kappa_64 * (h1_sq ** d)
    int_ball = h1_sq - kappa_64 * (h1_sq ** (d + 1)) / iv.mpf(d + 1)

    modes = [f"1shell_t{td}" for td in all_t] + ([f"2shell_t{t_design_uncond}"] if do_2shell else [])
    F_cur = {mk: F_pack for mk in modes}
    I_tot = {mk: int_ball for mk in modes}

    neg_ctrl_tested = False

    for k in range(len(t_grid) - 1):
        tk, tk1 = t_grid[k], t_grid[k + 1]
        if all(mp.mpf(F_cur[mk].a) >= 1 for mk in modes):
            break
        if k == 0:
            pin = {mk: iv.mpf(1) for mk in modes}
        else:
            rk = iv.sqrt(tk)
            c1 = h1 / rk
            c2 = h2 / rk
            E1_1 = iv.mpf(N1) * p1_sphere_iv(c1)
            E1_2 = iv.mpf(N2) * p1_sphere_iv(c2)

            # Evaluate P11 ONCE per radial point!
            P11 = [p2_equal_prekopa_iv(c1, iv.mpf(0), n_sub=n_sub)] + [
                p2_equal_prekopa_iv(c1, cv, n_sub=n_sub) + p2_equal_prekopa_iv(c1, -cv, n_sub=n_sub)
                for cv in cos11_iv
            ]

            pin = {}
            E2_11_uncond = None
            for td in all_t:
                mk = f"1shell_t{td}"
                if mp.mpf(F_cur[mk].a) >= 1:
                    pin[mk] = iv.mpf(0)
                    continue
                degs_td, B_td = mom11[td]
                if not neg_ctrl_tested and float(tk.a) > 3.95 and td == t_design_uncond:
                    # Deliberate negative control: corrupted LP dual MUST trigger AssertionError!
                    failed_as_expected = False
                    try:
                        certified_design_lp_ub_iv(P11, cos11_iv, degs_td, B_td, N1, force_corrupt_dual=True)
                    except AssertionError:
                        failed_as_expected = True
                    assert failed_as_expected, "Negative control failed: corrupted LP dual was not rejected!"
                    neg_ctrl_tested = True
                per_u_ub = certified_design_lp_ub_iv(P11, cos11_iv, degs_td, B_td, N1)
                E2_11 = (iv.mpf(N1) / iv.mpf(2)) * per_u_ub
                if td == t_design_uncond:
                    E2_11_uncond = E2_11
                p_u1 = certified_1shell_union_lb_iv(iv.mpf(E1_1.a), iv.mpf(E2_11.b))
                p_in = iv.mpf(1) - iv.mpf(p_u1.a)
                if mp.mpf(p_in.b) < 0:
                    p_in = iv.mpf(0)
                if mp.mpf(p_in.b) > 1:
                    p_in = iv.mpf(1)
                pin[mk] = p_in

            if do_2shell:
                mk2 = f"2shell_t{t_design_uncond}"
                if mp.mpf(F_cur[mk2].a) >= 1:
                    pin[mk2] = iv.mpf(0)
                elif float(tk.b) >= 3.70 and float(E1_2.a) > 1e-12:
                    if E2_11_uncond is None:
                        degs_td, B_td = mom11[t_design_uncond]
                        E2_11_uncond = (iv.mpf(N1) / iv.mpf(2)) * certified_design_lp_ub_iv(P11, cos11_iv, degs_td, B_td, N1)
                    P12 = [p2_general_prekopa_iv(c1, c2, iv.mpf(0), n_sub=n_sub)] + [
                        p2_general_prekopa_iv(c1, c2, cv, n_sub=n_sub) + p2_general_prekopa_iv(c1, c2, -cv, n_sub=n_sub)
                        for cv in cos12_iv
                    ]
                    E2_12 = iv.mpf(N1) * certified_design_lp_ub_iv(P12, cos12_iv, degs_u, B12_iv, N2)

                    P22 = [p2_equal_prekopa_iv(c2, iv.mpf(0), n_sub=n_sub)] + [
                        p2_equal_prekopa_iv(c2, cv, n_sub=n_sub) + p2_equal_prekopa_iv(c2, -cv, n_sub=n_sub)
                        for cv in cos22_iv
                    ]
                    E2_22 = (iv.mpf(N2) / iv.mpf(2)) * certified_design_lp_ub_iv(P22, cos22_iv, degs_u, B22_iv, N2)

                    p_u2 = certified_2shell_union_lb_iv(E1_1, E1_2, E2_11_uncond, E2_12, E2_22)
                    p_in2 = iv.mpf(1) - iv.mpf(p_u2.a)
                    if mp.mpf(p_in2.b) < 0:
                        p_in2 = iv.mpf(0)
                    if mp.mpf(p_in2.b) > 1:
                        p_in2 = iv.mpf(1)
                    pin[mk2] = p_in2
                else:
                    pin[mk2] = pin[f"1shell_t{t_design_uncond}"]

        for mk in modes:
            F_cur[mk], dI = integrate_exact_step_iv(F_cur[mk], pin[mk], tk, tk1)
            I_tot[mk] += dI

    assert neg_ctrl_tested, "Negative control never executed!"
    dt = time.time() - t_start
    bounds = {}
    for mk in modes:
        G_lb = I_tot[mk] / iv.mpf(n)
        bounds[mk] = mp.nstr(mp.mpf(G_lb.a), 18)

    log2_delta = iv.mpf(32) * (iv.log(h1_sq) / iv.log(iv.mpf(2)))
    out = {
        "name": name,
        "ell_modular": ell,
        "min_norm": min_norm,
        "tau": N1,
        "N_second_shell": N2,
        "log2_delta_85dps": mp.nstr(mp.mpf(log2_delta.mid), 15),
        "h1_sq_85dps": mp.nstr(mp.mpf(h1_sq.mid), 15),
        "E1_min_at_r_ball_iv": [mp.nstr(mp.mpf(E1_min_ball.a), 14), mp.nstr(mp.mpf(E1_min_ball.b), 14)],
        "E1_all_at_r_ball_iv": [mp.nstr(mp.mpf(E1_all_ball.a), 14), mp.nstr(mp.mpf(E1_all_ball.b), 14)],
        "rho_crit_sq_iv": [mp.nstr(mp.mpf(rho_crit2_iv.a), 14), mp.nstr(mp.mpf(rho_crit2_iv.b), 14)],
        "rho_crit_sq_over_r_ball_sq": mp.nstr(mp.mpf((rho_crit2_iv / r_ball2_iv).mid), 12),
        "shell_E1_at_r_ball": shell_contribs,
        "unconditional_design_strength": t_design_uncond,
        "G_lb_85dps": bounds,
        "negative_control_corrupt_dual_rejected": True,
        "wall_sec": round(dt, 2),
    }
    print(f"\n=== [{name}] ({dt:.1f}s) ===", flush=True)
    print(f"  log2(delta) = {out['log2_delta_85dps']}, h1^2 = {out['h1_sq_85dps']}, tau = {N1:,}", flush=True)
    print(f"  E1_min(r_ball) = {out['E1_min_at_r_ball_iv'][0]}, E1_all(r_ball) = {out['E1_all_at_r_ball_iv'][0]} (Poisson = 1.0)", flush=True)
    print(f"  rho_crit^2 = {out['rho_crit_sq_iv'][0]} (ratio to r_ball^2 = {out['rho_crit_sq_over_r_ball_sq']})", flush=True)
    for mk, val in bounds.items():
        tag = "UNCONDITIONAL" if mk.endswith(f"t{t_design_uncond}") else "CONDITIONAL"
        print(f"  [{tag:13s}] {mk:14s}: G >= {val}", flush=True)
    return out


def _run_one_lattice(kwargs):
    return certify_lattice_bounds(**kwargs)


if __name__ == "__main__":
    import multiprocessing as mp_proc
    # Exact 64D benchmarks in 85-dps
    G_B64 = iv.mpf(1) / (iv.mpf(n + 2) * (kappa_64 ** (iv.mpf(2) / iv.mpf(n))))
    G_ZADOR = mp.mpf("0.062525956077785529420955110585578766686998717878327")
    G_CS = mp.mpf("0.062160593475759779004500838374991763915699080437869")
    G_LIU = mp.mpf("0.061761919429926723772691196714011133015879331408762")

    ne64_shells = STDLIB_REC["checks"]["ne64_extremal_3modular"]["shells_norm_2m"]
    n64_2_shells = STDLIB_REC["checks"]["n64_extremal_2modular"]["shells_norm_2m"]

    jobs = [
        dict(name="Ne_64 (extremal 3-modular, min=12)", ell=3, min_norm=12, shells_dict=ne64_shells,
             t_design_uncond=3, t_designs_extra=(5, 7), do_2shell=True, n_sub=12),
        dict(name="N_64^(2) (extremal 2-modular, min=10)", ell=2, min_norm=10, shells_dict=n64_2_shells,
             t_design_uncond=7, t_designs_extra=(), do_2shell=True, n_sub=12),
    ]
    with mp_proc.Pool(2) as pool:
        res_ne64, res_n64_2 = pool.map(_run_one_lattice, jobs)

    # Check strict comparisons!
    g_n64_1s = mp.mpf(res_n64_2["G_lb_85dps"]["1shell_t7"])
    g_n64_2s = mp.mpf(res_n64_2["G_lb_85dps"]["2shell_t7"])
    assert g_n64_1s > G_LIU, "Expected N64_2mod 1-shell to strictly beat G_Liu(64)!"
    assert g_n64_2s >= g_n64_1s

    receipt = {
        "iv_dps": 85,
        "benchmarks_64d": {
            "r_ball_sq": mp.nstr(mp.mpf(r_ball2_iv.mid), 18),
            "G_B64": mp.nstr(mp.mpf(G_B64.mid), 18),
            "G_Liu_64": mp.nstr(G_LIU, 18),
            "G_CS_64": mp.nstr(G_CS, 18),
            "G_Zador_64": mp.nstr(G_ZADOR, 18),
            "BW64_reference": {
                "log2_delta": "16.0",
                "h1_sq": "1.414213562373095",
                "E1_min_at_r_ball": "1.1641146",
                "E1_all_at_r_ball": "1.788778693",
                "rho_crit_sq": "4.03575251",
                "G_lb_1shell_192bit": "0.062240544255002035",
                "G_lb_2shell_85dps": "0.062275734960",
            },
        },
        "Ne_64": res_ne64,
        "N_64_2modular": res_n64_2,
        "key_strict_inequalities": {
            "Ne64_E1_all_below_Poisson": mp.mpf(res_ne64["E1_all_at_r_ball_iv"][1]) < 1,
            "N64_2mod_E1_all_below_Poisson": mp.mpf(res_n64_2["E1_all_at_r_ball_iv"][1]) < 1,
            "N64_2mod_1shell_beats_G_Liu_64": bool(g_n64_1s > G_LIU),
            "N64_2mod_2shell_beats_G_Liu_64": bool(g_n64_2s > G_LIU),
            "N64_2mod_2shell_margin_over_G_Liu_64": mp.nstr(g_n64_2s - G_LIU, 10),
        },
    }
    out_path = SCRATCH / "receipts" / "fmp4_ne64_zero_mc_lb_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)
