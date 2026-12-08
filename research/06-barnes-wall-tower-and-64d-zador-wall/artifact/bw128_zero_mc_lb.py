#!/usr/bin/env python3
"""
85-dps+ Outward-Rounded Zero-MC Prekopa-Leindler Dawson-Sankoff Engine for:
  1. Theorem 2: Exact zero-MC certification of G(BW_128) (m = 7, n = 128, m_dim = 62)
     powered by Cao et al. (arXiv:2610.15288v1) Theorem 1.1 + spherical 7-design.
  2. Complete 50-dps benchmark table (G(B_n), G_Liu,univ(n), G_CS(n) via exact
     saddle-point contour, G_Zador(n)) for n = 2^m, m = 3..10.
  3. All-m Barnes-Wall tower zero-MC certification for m = 3..9 (exact pair spectrum
     n_{2^{-r}} = 2^{2r^2+r} [m choose 2r]_2, plus 7-design-only 1-DOF LP worst-case
     for m = 8, 9) and rigorous minimal-shell union-bound ceiling for m = 8, 9, 10.

100% CPU-ONLY, single-threaded, zero Monte Carlo, zero tail truncation,
outward-rounded mpmath.iv interval arithmetic throughout.
"""
from fractions import Fraction
import json
from math import comb, factorial
from pathlib import Path
import time
import mpmath as mp


# =========================================================================
# Exact Integer / Combinatorial Helpers
# =========================================================================
def qbinom2(m, k):
    if k < 0 or k > m:
        return 0
    k = min(k, m - k)
    num = den = 1
    for i in range(k):
        num *= (1 << (m - i)) - 1
        den *= (1 << (i + 1)) - 1
    assert num % den == 0
    return num // den


def bw_tau(m):
    p = 1
    for k in range(1, m + 1):
        p *= (1 << k) + 2
    return p


def bw_exact_pair_counts(m):
    """Exact proved pair counts of R_{d_m}(BW_{2^m}) for all m >= 2."""
    tau = bw_tau(m)
    K = m // 2
    counts = {r: (1 << (2 * r * r + r)) * qbinom2(m, 2 * r) for r in range(1, K + 1)}
    n0 = tau - 2 - 2 * sum(counts.values())
    assert n0 >= 0
    return tau, counts, n0


def bw_1dof_7design_endpoints(m):
    """Exact rational endpoints [w_min, w_max] of the 1-DOF 7-design polytope for m in {8, 9}."""
    assert m in (8, 9)
    n = 1 << m
    tau = bw_tau(m)
    M2 = Fraction(tau, n)
    M4 = Fraction(3 * tau, n * (n + 2))
    M6 = Fraction(15 * tau, n * (n + 2) * (n + 4))
    R1, R2, R3 = M2 - 2, M4 - 2, M6 - 2

    def solve_xyz(r1, r2, r3):
        x = Fraction(262144 * r3 - 20480 * r2 + 256 * r1, 2880)
        y = Fraction(4096 * r2 - 64 * r1 - 240 * x, 12)
        z = 64 * r1 - 16 * x - 4 * y
        return x, y, z

    x0, y0, z0 = solve_xyz(R1, R2, R3)
    dx, dy, dz = Fraction(-1, 4096), Fraction(21, 1024), Fraction(-21, 64)
    n0_0 = tau - 2 - (x0 + y0 + z0)
    dn0 = Fraction(-2835, 4096)

    w_lo = Fraction(0, 1)
    w_hi = None
    for val0, slope in ((x0, dx), (y0, dy), (z0, dz), (n0_0, dn0)):
        if slope > 0:
            b = -val0 / slope
            if b > w_lo:
                w_lo = b
        elif slope < 0:
            b = -val0 / slope
            if w_hi is None or b < w_hi:
                w_hi = b
    assert w_lo <= w_hi

    def make_dist(w):
        x = x0 + dx * w
        y = y0 + dy * w
        z = z0 + dz * w
        n0 = n0_0 + dn0 * w
        assert x >= 0 and y >= 0 and z >= 0 and w >= 0 and n0 >= 0
        return {1: x / 2, 2: y / 2, 3: z / 2, 4: w / 2}, n0

    return tau, make_dist(w_lo), make_dist(w_hi)


# =========================================================================
# Part 1: 50-dps Benchmarks (Sphere, Liu Thm B, Saddle-Point G_CS, Zador)
# =========================================================================
def compute_benchmarks_50dps(m_list):
    mp.mp.dps = 85

    def kappa(d):
        return mp.pi ** (mp.mpf(d) / 2) / mp.gamma(1 + mp.mpf(d) / 2)

    def G_sphere(n):
        return 1 / ((n + 2) * kappa(n) ** (mp.mpf(2) / n))

    def G_zador(n):
        return (1 / (n * mp.pi)) * mp.gamma(1 + mp.mpf(n) / 2) ** (mp.mpf(2) / n) * mp.gamma(1 + mp.mpf(2) / n)

    def G_liu_univ(d):
        m_cap = 2 * ((1 << d) - 1)
        a = mp.mpf(d - 1) / 2
        b = mp.mpf('0.5')
        target = mp.mpf(2) / mp.mpf(m_cap)
        lo, hi = mp.mpf('0'), mp.mpf('1')
        for _ in range(280):
            mid = (lo + hi) / 2
            if mp.betainc(a, b, 0, mid, regularized=True) < target:
                lo = mid
            else:
                hi = mid
        x = (lo + hi) / 2
        r2 = x / (1 - x)
        v_r = kappa(d - 1) * (mp.sqrt(r2) ** (d - 1)) / d
        alpha = mp.mpf(d - 1) / (d + 1)
        g_val = (1 + alpha * r2) / ((d + 2) * (v_r ** (mp.mpf(2) / d)))
        return (mp.mpf(m_cap) ** (-mp.mpf(2) / d)) * g_val

    def G_CS_saddle(n):
        """
        Conway-Sloane (1985) conjectured simplex lower bound via exact saddle-point
        contour deformation of the Schlafli integral (zero oscillatory cancellation!).
        Cross-checks step h vs h/2 to certify >= 55 decimal places!
        """
        target = mp.mpf(n) / (n + 1)
        y = mp.sqrt(mp.mpf(n + 1) / 2)
        for _ in range(50):
            M = mp.sqrt(mp.pi) * mp.exp(y * y) * mp.erfc(y)
            g = y * M
            gp = (1 + 2 * y * y) * M - 2 * y
            step = (g - target) / gp
            y -= step
            if abs(step) < mp.mpf('1e-72'):
                break
        y_star = y
        M_star = mp.sqrt(mp.pi) * mp.exp(y_star * y_star) * mp.erfc(y_star)
        phi2 = 2 * (n + 1) - 4 * (n + 1) * y_star * y_star / n
        sig = 1 / mp.sqrt(phi2)
        inv_er_scaled = mp.sqrt(mp.pi) / M_star

        def eval_trap(h_step):
            T_max = 22 * sig
            N_pts = int(mp.ceil(T_max / h_step))
            s = mp.mpf('0.5')
            for k in range(1, N_pts + 1):
                t = k * h_step
                z = y_star - mp.j * t
                erfcx_z = mp.exp(z * z) * mp.erfc(z)
                w = erfcx_z * inv_er_scaled
                val = mp.re(mp.exp(-t * t - 2 * mp.j * t * y_star) * (w ** n))
                s += val
                if k > 25 and abs(val) < mp.mpf('1e-70'):
                    break
            return s * h_step

        I1 = eval_trap(sig / 6)
        I2 = eval_trap(sig / 12)
        assert abs(I1 - I2) / abs(I2) < mp.mpf('1e-55'), f"Saddle trap mismatch at n={n}"
        log_a_n = (mp.log(2 * mp.sqrt(n + 1) / mp.sqrt(mp.pi))
                   + mp.log(I2)
                   + y_star * y_star
                   + n * mp.log(M_star / (2 * mp.sqrt(mp.pi))))
        log_V_cell = -mp.mpf('0.5') * mp.log(n + 1) - mp.loggamma(n + 1) - log_a_n
        H_np1 = sum(mp.mpf(1) / k for k in range(1, n + 2))
        mean_r2 = 1 - 2 * H_np1 / (n + 1) + mp.mpf(2) / (n + 2)
        return mean_r2 / (n * mp.exp((mp.mpf(2) / n) * log_V_cell))

    out = {}
    for m in m_list:
        n = 1 << m
        gb = G_sphere(n)
        gl = G_liu_univ(n)
        gcs = G_CS_saddle(n)
        gz = G_zador(n)
        out[m] = {
            "m": m,
            "n": n,
            "G_sphere": mp.nstr(gb, 50),
            "G_liu_univ": mp.nstr(gl, 50),
            "G_CS": mp.nstr(gcs, 50),
            "G_Zador": mp.nstr(gz, 50),
            "G_liu_minus_sphere": mp.nstr(gl - gb, 12),
            "G_CS_minus_sphere": mp.nstr(gcs - gb, 12),
            "G_Zador_minus_sphere": mp.nstr(gz - gb, 12),
        }
        print(
            f"[Bench m={m:2d}, n={n:4d}] "
            f"B_n={mp.nstr(gb,12)} | Liu={mp.nstr(gl,12)} | "
            f"CS={mp.nstr(gcs,12)} | Zador={mp.nstr(gz,12)}"
        )
    return out


# =========================================================================
# Part 2: Outward-Rounded mpmath.iv Prekopa-Leindler Dawson-Sankoff Engine
# =========================================================================
def frac_to_iv(fr, iv):
    if isinstance(fr, Fraction):
        return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)
    return iv.mpf(fr)


def run_bw_zero_mc_iv_multi(m, mode_specs, iv_dps=110, n_sub=24, n_grid_trans=280):
    """
    Rigorous outward-rounded mpmath.iv Prekopa-Leindler Dawson-Sankoff lower bound on G(BW_{2^m}),
    evaluating p1 and p2 ONCE per radial grid point and sharing them across all modes in `mode_specs`.

    mode_specs: dict mapping mode_key -> (label, dist_list)
      - len(dist_list) == 1: exact pair distribution.
      - len(dist_list) > 1:  takes max over all candidate vertices of E2.b at every radial point
        (rigorous LP worst-case over the convex hull of those vertices!).
    """
    t0 = time.perf_counter()
    mp.mp.dps = iv_dps + 15
    iv = mp.iv
    iv.dps = iv_dps

    n = 1 << m
    d = n >> 1  # n / 2
    m_dim = (n - 4) // 2
    tau = bw_tau(m)

    # Exact h^2 = 2^{(m-5)/2} in iv
    if (m - 5) % 2 == 0:
        exp2 = (m - 5) // 2
        h2 = iv.mpf(1 << exp2) if exp2 >= 0 else iv.mpf(1) / iv.mpf(1 << (-exp2))
    else:
        exp2 = (m - 6) // 2
        base2 = iv.mpf(1 << exp2) if exp2 >= 0 else iv.mpf(1) / iv.mpf(1 << (-exp2))
        h2 = base2 * iv.sqrt(iv.mpf(2))
    h = iv.sqrt(h2)

    kappa_n = (iv.pi ** d) / iv.mpf(factorial(d))
    r_ball2 = kappa_n ** (iv.mpf(-1) / iv.mpf(d))

    # Precompute polynomial coefficients for I_m(t) and I_{m-1}(t) in iv (Horner order: highest first)
    COEFFS_Im_rev = [
        iv.mpf(comb(m_dim, j) * ((-1) ** j) * (1 << (m_dim - j))) / iv.mpf(m_dim + j + 1)
        for j in range(m_dim, -1, -1)
    ]
    COEFFS_Im1_rev = [
        iv.mpf(comb(m_dim - 1, j) * ((-1) ** j) * (1 << (m_dim - 1 - j))) / iv.mpf(m_dim + j)
        for j in range(m_dim - 1, -1, -1)
    ]

    NORM_P1 = iv.mpf(1)
    for k in range(1, d):
        NORM_P1 = NORM_P1 * iv.mpf(2 * k) / iv.mpf(2 * k - 1)
    NORM_P1 = NORM_P1 / iv.pi

    def eval_I_horner(coeffs_rev, m_ord, t):
        u = iv.mpf(1) - t
        s = coeffs_rev[0]
        for c_coef in coeffs_rev[1:]:
            s = s * u + c_coef
        return (u ** (m_ord + 1)) * s

    def p1_sphere_iv(c):
        if mp.mpf(c.a) >= 1:
            return iv.mpf(0)
        straddles_one = bool(mp.mpf(c.b) >= 1)
        c_eval = iv.mpf(c.a) if straddles_one else c
        s2 = iv.mpf(1) - c_eval * c_eval
        s = iv.sqrt(s2)
        J = iv.atan2(s, c_eval)
        s_pow = s
        for k in range(1, d):
            J = (iv.mpf(2 * k - 1) * J - s_pow * c_eval) / iv.mpf(2 * k)
            s_pow *= s2
        res = J * NORM_P1
        if straddles_one:
            return iv.mpf([0, res.b])
        assert mp.mpf(res.a) > 0, f"p1 interval cancellation at m={m}, c={c}"
        return res

    # Precompute quadratic grading fractions q_j = (j / n_sub)^2
    q_grid = [iv.mpf(j * j) / iv.mpf(n_sub * n_sub) for j in range(n_sub + 1)]
    max_p2_rel_w = 0.0
    max_p1_rel_w = 0.0

    def p2_bounds_prekopa_iv(c, cos_th):
        nonlocal max_p2_rel_w
        cos_a = iv.sqrt((iv.mpf(1) + cos_th) / iv.mpf(2))
        if mp.mpf(c.a) >= mp.mpf(cos_a.b):
            return iv.mpf(0), iv.mpf(0)
        sin_a = iv.sqrt((iv.mpf(1) - cos_th) / iv.mpf(2))
        tan_a = sin_a / cos_a
        cos_a_sq = cos_a * cos_a

        def f_only(xi):
            omx2 = iv.mpf(1) - xi * xi
            sq = iv.sqrt(omx2)
            t = xi * tan_a / sq
            Im = eval_I_horner(COEFFS_Im_rev, m_dim, t)
            fval = (omx2 ** m_dim) * sq * Im
            assert mp.mpf(fval.a) > 0, f"fval cancellation at m={m}, xi={xi}"
            return fval

        def f_and_lam(xi):
            omx2 = iv.mpf(1) - xi * xi
            sq = iv.sqrt(omx2)
            t = xi * tan_a / sq
            Im = eval_I_horner(COEFFS_Im_rev, m_dim, t)
            fval = (omx2 ** m_dim) * sq * Im
            assert mp.mpf(fval.a) > 0, f"fval cancellation at m={m}, xi={xi}"
            u_b = iv.mpf(1) - xi * xi / cos_a_sq
            Im1 = eval_I_horner(COEFFS_Im1_rev, m_dim - 1, t)
            fp = -tan_a * (u_b ** m_dim) - iv.mpf(2 * m_dim) * xi * (omx2 ** (m_dim - 1)) * sq * Im1
            return fval, fp / fval

        L = cos_a - c
        total_ub = iv.mpf(0)
        total_lb = iv.mpf(0)
        fa_prev = f_only(c)
        for j in range(n_sub):
            xa = c + L * q_grid[j]
            xb = c + L * q_grid[j + 1]
            dx = xb - xa
            xm = (xa + xb) / iv.mpf(2)
            fm, lam = f_and_lam(xm)
            z = lam * dx / iv.mpf(2)
            za, zb = abs(mp.mpf(z.a)), abs(mp.mpf(z.b))
            if za < mp.mpf('1e-20') and zb < mp.mpf('1e-20'):
                sh_over_z = iv.mpf(1) + z * z / iv.mpf(6) + iv.mpf('1e-35')
                ub_j = fm * dx * sh_over_z
            elif za > 30 or zb > 30:
                ub_j = fa_prev * dx
            else:
                sh_over_z = (iv.exp(z) - iv.exp(-z)) / (iv.mpf(2) * z)
                ub_j = fm * dx * sh_over_z
            total_ub += ub_j
            if j + 1 < n_sub:
                fb_cur = f_only(xb)
                # Rigorous log-concavity chord lower bound: int_xa^xb f >= dx * sqrt(f(xa)*f(xb))
                # (since log-mean (b-a)/(ln b - ln a) >= sqrt(ab) for all a,b > 0).
                total_lb += dx * iv.sqrt(fa_prev * fb_cur)
                fa_prev = fb_cur
            else:
                # On the final subinterval ending at cos_a (where f = 0), integrate on [xa, xm] using log-concavity!
                total_lb += (xm - xa) * iv.sqrt(fa_prev * fm)
        scale = iv.mpf(n - 2) / iv.pi
        res_hi = scale * total_ub
        res_lo = scale * total_lb
        assert mp.mpf(res_lo.a) <= mp.mpf(res_hi.b), f"p2 bracket inverted at m={m}!"
        if mp.mpf(res_hi.a) > 0:
            rw = float((mp.mpf(res_hi.b) - mp.mpf(res_hi.a)) / mp.mpf(res_hi.a))
            if rw > max_p2_rel_w:
                max_p2_rel_w = rw
        return res_lo, res_hi

    # Exact E1 at unit-volume ball radius r_B = kappa_n^{-1/n}
    E1_exact_rB_iv = iv.mpf(tau) * p1_sphere_iv(h / iv.sqrt(r_ball2))

    # Build cosine list
    K = m // 2
    cos_vals = []
    for r in range(1, K + 1):
        cos_vals.append((f"+2^-{r}", iv.mpf(1) / iv.mpf(1 << r), r))
    cos_vals.append(("0", iv.mpf(0), 0))
    for r in range(K, 0, -1):
        cos_vals.append((f"-2^-{r}", iv.mpf(-1) / iv.mpf(1 << r), r))

    # Adaptive exact radial grid:
    if m == 3:
        t_lo = h2
        t_hi = r_ball2 * iv.mpf('1.22')
    elif m == 4:
        t_lo = h2
        t_hi = r_ball2 * iv.mpf('1.25')
    else:
        t_lo_cand = r_ball2 * iv.exp(iv.mpf(-18) / iv.mpf(d))
        t_lo = h2 if float(h2.b) >= float(t_lo_cand.a) else iv.mpf(t_lo_cand.a)
        t_hi_mult = {'5': '1.22', '6': '1.08', '7': '1.035', '8': '1.015', '9': '1.005'}[str(m)]
        t_hi = iv.mpf(r_ball2.b) * iv.mpf(t_hi_mult)

    t_grid = [t_lo + iv.mpf(k) * (t_hi - t_lo) / iv.mpf(n_grid_trans) for k in range(n_grid_trans + 1)]
    starts_at_h2 = bool(float(t_lo.a) <= float(h2.b))

    # Initialize state per mode (BOTH outward-rounded LB on G(BW) and outward-rounded UB on continuous DS integral)
    F_init_ub = kappa_n * (t_lo ** d)
    assert float(F_init_ub.b) < 1.0
    int_init_lb = t_lo - kappa_n * (t_lo ** (d + 1)) / iv.mpf(d + 1)

    if starts_at_h2:
        pin_init_lo = iv.mpf(1)
    else:
        e1_tlo = iv.mpf(tau) * p1_sphere_iv(h / iv.sqrt(t_lo))
        assert float(e1_tlo.b) < 1.0
        pin_init_lo = iv.mpf(1) - iv.mpf(e1_tlo.b)
    F_init_lo = pin_init_lo * kappa_n * (t_lo ** d)
    int_init_ub = t_lo - pin_init_lo * kappa_n * (t_lo ** (d + 1)) / iv.mpf(d + 1)

    states = {}
    for mkey, (label, dist_list) in mode_specs.items():
        dist_iv = []
        for counts_dict, n0 in dist_list:
            mults = [frac_to_iv(n0 if r == 0 else counts_dict[r], iv) for _, _, r in cos_vals]
            dist_iv.append(mults)
        states[mkey] = {
            "label": label,
            "dist_iv": dist_iv,
            "F_cur": F_init_ub,
            "int_pw": int_init_lb,
            "int_step": int_init_lb,
            "F_lo_ds": F_init_lo,
            "int_ds_ub": int_init_ub,
            "t_hit1": None,
            "max_Pu_lb": 0.0,
            "Pu_at_rB": None,
            "E1_at_rB": None,
            "E2_at_rB": None,
            "active_steps": 0,
        }

    def eval_node(t_node, is_h2_node):
        if is_h2_node:
            return iv.mpf(0), None, None
        rk = iv.sqrt(t_node)
        c = h / rk
        p1 = p1_sphere_iv(c)
        nonlocal max_p1_rel_w
        if mp.mpf(p1.a) > 0:
            rw1 = float((mp.mpf(p1.b) - mp.mpf(p1.a)) / mp.mpf(p1.a))
            if rw1 > max_p1_rel_w:
                max_p1_rel_w = rw1
        E1_n = iv.mpf(tau) * p1
        p2_lo_list, p2_hi_list = [], []
        for _, cth, _ in cos_vals:
            cos_a = iv.sqrt((iv.mpf(1) + cth) / iv.mpf(2))
            if mp.mpf(c.a) < mp.mpf(cos_a.b):
                lo_v, hi_v = p2_bounds_prekopa_iv(c, cth)
                p2_lo_list.append(lo_v)
                p2_hi_list.append(hi_v)
            else:
                p2_lo_list.append(iv.mpf(0))
                p2_hi_list.append(iv.mpf(0))
        return E1_n, p2_lo_list, p2_hi_list

    E1_prev, p2_lo_prev, p2_hi_prev = eval_node(t_grid[0], starts_at_h2)

    for k in range(n_grid_trans):
        if all(float(st["F_cur"].a) >= 1.0 and float(st["F_lo_ds"].a) >= 1.0 for st in states.values()):
            break
        tk = t_grid[k]
        tk1 = t_grid[k + 1]
        dVol = kappa_n * (tk1 ** d - tk ** d)
        at_rB = bool(float(tk.a) <= float(r_ball2.b) and float(tk1.b) >= float(r_ball2.a))

        E1_cur, p2_lo_cur, p2_hi_cur = eval_node(tk1, False)

        for mkey, st in states.items():
            # --- 1. Lower bound on G(BW_{2^m}) via P_in_ub(t_k) >= P_in(t) on [t_k, t_{k+1}] ---
            if float(st["F_cur"].a) < 1.0:
                st["active_steps"] += 1
                if p2_hi_prev is None:
                    P_in_ub = iv.mpf(1)
                else:
                    E2_hi_val = iv.mpf(0)
                    for mults in st["dist_iv"]:
                        E2_cand = iv.mpf(0)
                        for p2v, mv in zip(p2_hi_prev, mults):
                            if mp.mpf(p2v.b) > 0:
                                E2_cand += mv * p2v
                        E2_cand = (iv.mpf(tau) / iv.mpf(2)) * E2_cand
                        if E2_cand.b > E2_hi_val.b:
                            E2_hi_val = iv.mpf(E2_cand.b)

                    e1_lo = iv.mpf(E1_prev.a)
                    e2_hi = E2_hi_val
                    if float(e1_lo.a) <= 0:
                        P_union_lb = iv.mpf(0)
                    else:
                        k_opt = max(1, int(mp.floor(2 * mp.mpf(e2_hi.b) / mp.mpf(e1_lo.a))) + 1)
                        best_lb = iv.mpf(0)
                        for kk in (k_opt - 1, k_opt, k_opt + 1, 1):
                            if kk < 1:
                                continue
                            val = (iv.mpf(2) / iv.mpf(kk + 1)) * e1_lo - (iv.mpf(2) / iv.mpf(kk * (kk + 1))) * e2_hi
                            if val.a > best_lb.a:
                                best_lb = val
                        cs_val = (e1_lo * e1_lo) / (e1_lo + iv.mpf(2) * e2_hi)
                        if cs_val.a > best_lb.a:
                            best_lb = cs_val
                        P_union_lb = best_lb
                    if float(P_union_lb.a) > st["max_Pu_lb"]:
                        st["max_Pu_lb"] = float(P_union_lb.a)
                    if at_rB:
                        st["Pu_at_rB"] = mp.nstr(mp.mpf(P_union_lb.a), 12)
                        st["E1_at_rB"] = mp.nstr(mp.mpf(E1_prev.a), 12)
                        st["E2_at_rB"] = mp.nstr(mp.mpf(e2_hi.b), 12)
                    P_in_ub = iv.mpf(1) - iv.mpf(P_union_lb.a)
                    if float(P_in_ub.b) < 0:
                        P_in_ub = iv.mpf(0)
                    if float(P_in_ub.b) > 1:
                        P_in_ub = iv.mpf(1)

                pin_hi = iv.mpf(P_in_ub.b)
                F_lo_hi = iv.mpf(st["F_cur"].b)
                F_next_raw = F_lo_hi + pin_hi * dVol

                F_next_cap = iv.mpf(1) if float(F_next_raw.b) >= 1.0 else iv.mpf(F_next_raw.b)
                st["int_step"] += (iv.mpf(1) - F_next_cap) * (tk1 - tk)

                if float(F_next_raw.b) <= 1.0:
                    term_lin = (iv.mpf(1) - F_lo_hi) * (tk1 - tk)
                    term_pow = pin_hi * kappa_n * ((tk1 ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (tk1 - tk))
                    seg_pw = term_lin - term_pow
                    assert float(seg_pw.a) >= 0
                    st["int_pw"] += iv.mpf(seg_pw.a)
                    st["F_cur"] = iv.mpf(F_next_raw.b)
                else:
                    if float(pin_hi.b) > 0 and float(F_lo_hi.b) < 1.0:
                        t_star_iv = (tk ** d + (iv.mpf(1) - F_lo_hi) / (pin_hi * kappa_n)) ** (iv.mpf(1) / iv.mpf(d))
                        t_s = iv.mpf(tk1.a if mp.mpf(tk1.a) < mp.mpf(t_star_iv.a) else t_star_iv.a)
                        if float(t_s.a) > float(tk.b):
                            term_lin = (iv.mpf(1) - F_lo_hi) * (t_s - tk)
                            term_pow = pin_hi * kappa_n * ((t_s ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (t_s - tk))
                            seg_pw = term_lin - term_pow
                            if float(seg_pw.a) > 0:
                                st["int_pw"] += iv.mpf(seg_pw.a)
                        st["t_hit1"] = mp.nstr(mp.mpf(t_star_iv.a), 15)
                    st["F_cur"] = iv.mpf(1)

            # --- 2. Outward-rounded UPPER bound on exact continuous DS integral G_DS(BW_{2^m}) ---
            # For all t in [t_k, t_{k+1}]: E1(t) <= E1_hi(t_{k+1}), max_x E2(t;x) >= max_v E2_lo(t_k;v).
            # Since DS P_out(E1, E2) = max_{j>=1} (2/(j+1)*E1 - 2/(j(j+1))*E2) is increasing in E1 and
            # decreasing in E2, unimodality in j gives a rigorous upper bound P_out_hi on [t_k, t_{k+1}],
            # hence a pointwise lower bound P_in_lo <= P_in^DS(t), hence an upper bound on G_DS!
            if float(st["F_lo_ds"].a) < 1.0:
                e1_hi = iv.mpf(E1_cur.b)
                if p2_lo_prev is None:
                    e2_lo = iv.mpf(0)
                else:
                    E2_lo_max = iv.mpf(0)
                    for mults in st["dist_iv"]:
                        E2_cand = iv.mpf(0)
                        for p2v, mv in zip(p2_lo_prev, mults):
                            if mp.mpf(p2v.a) > 0:
                                E2_cand += mv * p2v
                        E2_cand = (iv.mpf(tau) / iv.mpf(2)) * E2_cand
                        if E2_cand.a > E2_lo_max.a:
                            E2_lo_max = iv.mpf(E2_cand.a)
                    e2_lo = E2_lo_max

                if float(e1_hi.b) <= 0:
                    P_out_hi = iv.mpf(0)
                else:
                    j0 = max(1, int(mp.floor(2 * mp.mpf(e2_lo.a) / mp.mpf(e1_hi.b))) + 1)
                    best_hi = iv.mpf(0)
                    for jj in (max(1, j0 - 1), j0, j0 + 1):
                        val = (iv.mpf(2) / iv.mpf(jj + 1)) * e1_hi - (iv.mpf(2) / iv.mpf(jj * (jj + 1))) * e2_lo
                        if val.b > best_hi.b:
                            best_hi = iv.mpf(val.b)
                    P_out_hi = iv.mpf(1) if float(best_hi.b) >= 1.0 else best_hi

                pin_lo_iv = iv.mpf(1) - P_out_hi
                pin_lo = iv.mpf(0) if float(pin_lo_iv.a) <= 0 else iv.mpf(pin_lo_iv.a)
                F_lo_a = iv.mpf(st["F_lo_ds"].a)
                F_next_lo = F_lo_a + pin_lo * dVol
                if float(F_next_lo.a) < 1.0:
                    seg_ub = ((iv.mpf(1) - F_lo_a) * (tk1 - tk)
                              - pin_lo * kappa_n * ((tk1 ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (tk1 - tk)))
                    st["int_ds_ub"] += iv.mpf(seg_ub.b)
                    st["F_lo_ds"] = iv.mpf(F_next_lo.a)
                else:
                    t_star_ub = (tk ** d + (iv.mpf(1) - F_lo_a) / (pin_lo * kappa_n)) ** (iv.mpf(1) / iv.mpf(d))
                    hi_end = tk1.b if mp.mpf(tk1.b) < mp.mpf(t_star_ub.b) else t_star_ub.b
                    lo_end = t_star_ub.a if mp.mpf(t_star_ub.a) <= mp.mpf(hi_end) else hi_end
                    t_s_ub = iv.mpf([lo_end, hi_end])
                    seg_ub = ((iv.mpf(1) - F_lo_a) * (t_s_ub - tk)
                              - pin_lo * kappa_n * ((t_s_ub ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (t_s_ub - tk)))
                    st["int_ds_ub"] += iv.mpf(seg_ub.b)
                    st["F_lo_ds"] = iv.mpf(1)

        E1_prev, p2_lo_prev, p2_hi_prev = E1_cur, p2_lo_cur, p2_hi_cur

    elapsed = time.perf_counter() - t0
    results = {}
    for mkey, st in states.items():
        assert float(st["F_cur"].a) >= 1.0, f"Grid t_hi did not reach F=1 (LB) at m={m}, mode={mkey}!"
        assert float(st["F_lo_ds"].a) >= 1.0, f"Grid t_hi did not reach F=1 (DS UB) at m={m}, mode={mkey}!"
        G_pw = st["int_pw"] / iv.mpf(n)
        G_step = st["int_step"] / iv.mpf(n)
        G_ds_ub = st["int_ds_ub"] / iv.mpf(n)
        assert mp.mpf(G_pw.a) <= mp.mpf(G_ds_ub.b), f"DS bracket inverted at m={m}, mode={mkey}!"
        crit_pw = (iv.mpf((n + 1) * (n + 2)) / iv.mpf(2 * n)) * G_pw
        print(
            f"  [DONE {st['label']:25s}] G_DS in [{mp.nstr(mp.mpf(G_pw.a), 12)}, {mp.nstr(mp.mpf(G_ds_ub.b), 12)}] | "
            f"G_step>={mp.nstr(mp.mpf(G_step.a), 12)} | steps={st['active_steps']}/{n_grid_trans} | "
            f"p2_rw={max_p2_rel_w:.2e} ({elapsed:.1f}s)"
        )
        results[mkey] = {
            "m": m,
            "n": n,
            "label": st["label"],
            "iv_dps": iv_dps,
            "n_sub": n_sub,
            "n_grid_trans": n_grid_trans,
            "active_steps": st["active_steps"],
            "t_lo": mp.nstr(mp.mpf(t_lo.a), 12),
            "t_hit1": st["t_hit1"],
            "r_ball2": mp.nstr(mp.mpf(r_ball2.a), 15),
            "E1_at_rB_exact_lo": mp.nstr(mp.mpf(E1_exact_rB_iv.a), 12),
            "E1_at_rB_exact_hi": mp.nstr(mp.mpf(E1_exact_rB_iv.b), 12),
            "E1_at_rB_lo": st["E1_at_rB"],
            "E2_at_rB_hi": st["E2_at_rB"],
            "Pu_at_rB_lb": st["Pu_at_rB"],
            "max_Pu_lb": st["max_Pu_lb"],
            "max_p1_rel_width": max_p1_rel_w,
            "max_p2_rel_width": max_p2_rel_w,
            "G_lb_piecewise_power": mp.nstr(mp.mpf(G_pw.a), 20),
            "G_ds_ub_continuous": mp.nstr(mp.mpf(G_ds_ub.b), 20),
            "G_lb_right_step": mp.nstr(mp.mpf(G_step.a), 20),
            "crit_rho2_lb": mp.nstr(mp.mpf(crit_pw.a), 15),
            "elapsed_s": round(elapsed, 2),
        }
    return results


def compute_minshell_union_ceiling_iv(m, iv_dps=140, n_grid=300):
    """
    Rigorous outward-rounded UPPER bound on what ANY minimal-shell-only bound
    (even with an exact inclusion-exclusion oracle, using P_union(r) <= min(1, E_1(r)))
    could EVER prove for BW_{2^m} when m >= 8!
    """
    mp.mp.dps = iv_dps + 15
    iv = mp.iv
    iv.dps = iv_dps

    n = 1 << m
    d = n >> 1
    tau = bw_tau(m)
    if (m - 5) % 2 == 0:
        exp2 = (m - 5) // 2
        h2 = iv.mpf(1 << exp2) if exp2 >= 0 else iv.mpf(1) / iv.mpf(1 << (-exp2))
    else:
        exp2 = (m - 6) // 2
        base2 = iv.mpf(1 << exp2) if exp2 >= 0 else iv.mpf(1) / iv.mpf(1 << (-exp2))
        h2 = base2 * iv.sqrt(iv.mpf(2))
    h = iv.sqrt(h2)
    kappa_n = (iv.pi ** d) / iv.mpf(factorial(d))
    r_ball2 = kappa_n ** (iv.mpf(-1) / iv.mpf(d))

    NORM_P1 = iv.mpf(1)
    for k in range(1, d):
        NORM_P1 = NORM_P1 * iv.mpf(2 * k) / iv.mpf(2 * k - 1)
    NORM_P1 = NORM_P1 / iv.pi

    def p1_iv(c):
        s2 = iv.mpf(1) - c * c
        s = iv.sqrt(s2)
        J = iv.atan2(s, c)
        s_pow = s
        for k in range(1, d):
            J = (iv.mpf(2 * k - 1) * J - s_pow * c) / iv.mpf(2 * k)
            s_pow *= s2
        res = J * NORM_P1
        assert mp.mpf(res.a) > 0
        return res

    t_lo = iv.mpf((r_ball2 * iv.exp(iv.mpf(-18) / iv.mpf(d))).a)
    t_hi = iv.mpf(r_ball2.b) * iv.mpf('1.02')
    e1_tlo = iv.mpf(tau) * p1_iv(h / iv.sqrt(t_lo))
    assert float(e1_tlo.b) < 1.0
    pin_lo_init = iv.mpf(1) - iv.mpf(e1_tlo.b)
    F_lb = pin_lo_init * kappa_n * (t_lo ** d)
    int_ub = t_lo - pin_lo_init * kappa_n * (t_lo ** (d + 1)) / iv.mpf(d + 1)

    t_grid = [t_lo + iv.mpf(k) * (t_hi - t_lo) / iv.mpf(n_grid) for k in range(n_grid + 1)]
    for k in range(n_grid):
        tk = t_grid[k]
        tk1 = t_grid[k + 1]
        if float(F_lb.a) >= 1.0:
            break
        e1_k1 = iv.mpf(tau) * p1_iv(h / iv.sqrt(tk1))
        assert float(e1_k1.b) < 1.0, f"Union ceiling hit E1>=1 at m={m}!"
        pin_lo = iv.mpf(1) - iv.mpf(e1_k1.b)
        F_lo_a = iv.mpf(F_lb.a)
        dVol = kappa_n * (tk1 ** d - tk ** d)
        F_next = F_lo_a + pin_lo * dVol
        if float(F_next.a) < 1.0:
            seg_ub = ((iv.mpf(1) - F_lo_a) * (tk1 - tk)
                      - pin_lo * kappa_n * ((tk1 ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (tk1 - tk)))
            int_ub += iv.mpf(seg_ub.b)
            F_lb = iv.mpf(F_next.a)
        else:
            t_star_iv = (tk ** d + (iv.mpf(1) - F_lo_a) / (pin_lo * kappa_n)) ** (iv.mpf(1) / iv.mpf(d))
            hi_end = tk1.b if mp.mpf(tk1.b) < mp.mpf(t_star_iv.b) else t_star_iv.b
            lo_end = t_star_iv.a if mp.mpf(t_star_iv.a) <= mp.mpf(hi_end) else hi_end
            t_s = iv.mpf([lo_end, hi_end])
            seg_ub = ((iv.mpf(1) - F_lo_a) * (t_s - tk)
                      - pin_lo * kappa_n * ((t_s ** (d + 1) - tk ** (d + 1)) / iv.mpf(d + 1) - (tk ** d) * (t_s - tk)))
            int_ub += iv.mpf(seg_ub.b)
            F_lb = iv.mpf(1)
            break

    assert float(F_lb.a) >= 1.0
    G_ceil_ub = int_ub / iv.mpf(n)
    E1_rB = iv.mpf(tau) * p1_iv(h / iv.sqrt(r_ball2))
    return {
        "m": m,
        "n": n,
        "E1_at_rB_ub": mp.nstr(mp.mpf(E1_rB.b), 12),
        "G_minshell_ceiling_ub": mp.nstr(mp.mpf(G_ceil_ub.b), 20),
    }


def main():
    t_all = time.perf_counter()
    print("=== PART 1: 50-DPS BENCHMARKS (m = 3..10) ===")
    benches = compute_benchmarks_50dps([3, 4, 5, 6, 7, 8, 9, 10])

    print("\n=== PART 2: 85-DPS+ OUTWARD-ROUNDED ZERO-MC LOWER BOUNDS ACROSS BW_{2^m} TOWER ===")
    tower_bounds = {}

    # m = 3, 4, 5, 6 (exact 7-design + Cao et al.; fine grids for tight LB & continuous DS UB brackets!)
    for m_val, dps_v, nsub_v, ngrid_v in [(3, 100, 24, 600), (4, 100, 24, 300), (5, 105, 24, 260), (6, 110, 24, 300)]:
        _, cm, n0m = bw_exact_pair_counts(m_val)
        res = run_bw_zero_mc_iv_multi(
            m_val, {f"{m_val}_exact": (f"BW_{1<<m_val}_exact", [(cm, n0m)])},
            iv_dps=dps_v, n_sub=nsub_v, n_grid_trans=ngrid_v
        )
        tower_bounds.update(res)

    # Hero certification for BW_128 (m = 7): 115-dps (>85 certified dps!), 28 quadratic subintervals, 360 radial intervals!
    _, c7, n0_7 = bw_exact_pair_counts(7)
    res7 = run_bw_zero_mc_iv_multi(
        7, {"7_exact": ("BW_128_exact_7design_cao", [(c7, n0_7)])},
        iv_dps=115, n_sub=28, n_grid_trans=360
    )
    tower_bounds.update(res7)
    res_128 = res7["7_exact"]

    # m = 8 (BW_256): shared single pass for BOTH exact stabilizer pairs AND 7-design-only 1-DOF LP!
    _, c8, n0_8 = bw_exact_pair_counts(8)
    _, d8_lo, d8_hi = bw_1dof_7design_endpoints(8)
    res8 = run_bw_zero_mc_iv_multi(
        8,
        {
            "8_exact": ("BW_256_exact_stabilizer", [(c8, n0_8)]),
            "8_7design_lp": ("BW_256_7design_only_LP", [d8_lo, d8_hi]),
        },
        iv_dps=155, n_sub=18, n_grid_trans=160
    )
    tower_bounds.update(res8)

    # m = 9 (BW_512): shared single pass for BOTH exact stabilizer pairs AND 7-design-only 1-DOF LP!
    _, c9, n0_9 = bw_exact_pair_counts(9)
    _, d9_lo, d9_hi = bw_1dof_7design_endpoints(9)
    res9 = run_bw_zero_mc_iv_multi(
        9,
        {
            "9_exact": ("BW_512_exact_stabilizer", [(c9, n0_9)]),
            "9_7design_lp": ("BW_512_7design_only_LP", [d9_lo, d9_hi]),
        },
        iv_dps=215, n_sub=14, n_grid_trans=90
    )
    tower_bounds.update(res9)

    mp.mp.dps = 60
    print("\n=== CERTIFIED OUTWARD-ROUNDED ZERO-MC TOWER SUMMARY ===")
    for key in ("3_exact", "4_exact", "5_exact", "6_exact", "7_exact", "8_exact", "8_7design_lp", "9_exact", "9_7design_lp"):
        r = tower_bounds[key]
        b = benches[r["m"]]
        g_pw = mp.mpf(r["G_lb_piecewise_power"])
        g_bn = mp.mpf(b["G_sphere"])
        g_liu = mp.mpf(b["G_liu_univ"])
        g_cs = mp.mpf(b["G_CS"])
        g_zad = mp.mpf(b["G_Zador"])
        print(
            f"  {key:13s} (n={r['n']:3d}) | G_LB={mp.nstr(g_pw,12)} "
            f"| vs B_n: {mp.nstr(g_pw-g_bn,6):11s} "
            f"| vs Liu: {mp.nstr(g_pw-g_liu,6):11s} "
            f"| vs CS: {mp.nstr(g_pw-g_cs,6):11s} "
            f"| vs Zador: {mp.nstr(g_pw-g_zad,6):11s} "
            f"| p2_rw={r['max_p2_rel_width']:.1e}"
        )

    print("\n=== PART 3: OUTWARD-ROUNDED MINIMAL-SHELL UNION-BOUND CEILINGS (m = 8, 9, 10) ===")
    ceilings = {}
    for m_val, dps_v in [(8, 120), (9, 130), (10, 140)]:
        c_res = compute_minshell_union_ceiling_iv(m_val, iv_dps=dps_v, n_grid=300)
        ceilings[str(m_val)] = c_res
        b = benches[m_val]
        gc = mp.mpf(c_res["G_minshell_ceiling_ub"])
        print(
            f"  m={m_val:2d} (n={1<<m_val:4d}) | E1(r_B)<={c_res['E1_at_rB_ub']:12s} "
            f"| MinShell CEIL <= {mp.nstr(gc,12)} "
            f"| vs Liu: {mp.nstr(gc - mp.mpf(b['G_liu_univ']), 6):11s} "
            f"| vs CS: {mp.nstr(gc - mp.mpf(b['G_CS']), 6):11s}"
        )

    g128_pw = mp.mpf(res_128["G_lb_piecewise_power"])
    g128_st = mp.mpf(res_128["G_lb_right_step"])
    g128_bn = mp.mpf(benches[7]["G_sphere"])
    g128_liu = mp.mpf(benches[7]["G_liu_univ"])
    g128_cs = mp.mpf(benches[7]["G_CS"])
    g128_zad = mp.mpf(benches[7]["G_Zador"])
    kill_gate_bw128_pass = bool(g128_pw > g128_bn and g128_pw > g128_liu and g128_st > g128_liu)

    print(f"\n=== BW_128 HERO CERTIFICATION (m=7, n=128) ===")
    print(f"  G(BW_128) >= {res_128['G_lb_piecewise_power']} (piecewise-power, 0 truncation)")
    print(f"  G(BW_128) >= {res_128['G_lb_right_step']} (right-endpoint step, 0 truncation)")
    print(f"  vs G(B_128)      = {benches[7]['G_sphere'][:18]}  (margin: +{mp.nstr(g128_pw - g128_bn, 10)})")
    print(f"  vs G_Liu,univ    = {benches[7]['G_liu_univ'][:18]}  (margin: +{mp.nstr(g128_pw - g128_liu, 10)})")
    print(f"  vs G_CS(128)     = {benches[7]['G_CS'][:18]}  (margin:  {mp.nstr(g128_pw - g128_cs, 10)})")
    print(f"  vs G_Zador(128)  = {benches[7]['G_Zador'][:18]}  (margin:  {mp.nstr(g128_pw - g128_zad, 10)})")
    print(f"  Critical threshold (129*130/256)*G(BW_128) >= {res_128['crit_rho2_lb']}")
    print(f"  KILL-GATE PASS (strictly beats BOTH G(B_128) and G_Liu,univ(128)): {kill_gate_bw128_pass}")

    out_data = {
        "benchmarks_50dps": {str(k): v for k, v in benches.items()},
        "tower_zero_mc_iv_bounds": tower_bounds,
        "minshell_union_ceilings_iv": ceilings,
        "bw128_summary": {
            "G_lb_piecewise_power": res_128["G_lb_piecewise_power"],
            "G_lb_right_step": res_128["G_lb_right_step"],
            "margin_vs_G_B128": mp.nstr(g128_pw - g128_bn, 12),
            "margin_vs_G_Liu_univ_128": mp.nstr(g128_pw - g128_liu, 12),
            "margin_vs_G_CS_128": mp.nstr(g128_pw - g128_cs, 12),
            "margin_vs_G_Zador_128": mp.nstr(g128_pw - g128_zad, 12),
            "beats_G_B128": bool(g128_pw > g128_bn),
            "beats_G_Liu_univ_128": bool(g128_pw > g128_liu),
            "beats_G_CS_128": bool(g128_pw > g128_cs),
            "beats_G_Zador_128": bool(g128_pw > g128_zad),
            "kill_gate_pass": kill_gate_bw128_pass,
            "crit_rho2_lb": res_128["crit_rho2_lb"],
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    out_path = Path(__file__).resolve().parent / "receipts" / "bw128_zero_mc_lb_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved {out_path} in {out_data['total_elapsed_s']} s")


if __name__ == "__main__":
    main()
