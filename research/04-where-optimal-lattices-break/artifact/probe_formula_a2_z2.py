#!/usr/bin/env python3
"""
Phase-1 Independent Verification of the Universal Multi-Shell L^p Lattice Curvature Formula
on A_2 (n=2, irreducible Sym^2_0) and Z^2 (n=2, reducible Sym^2_0 -> trace average)
using 50-digit mpmath exact Voronoi polygon integration + finite differences!
"""

import mpmath as mp

mp.mp.dps = 50


def voronoi_polygon_vertices_2d(b1, b2):
    """
    Exact sorted CCW vertices of the 2D Voronoi cell V(Lambda) for lattice basis b1, b2
    using half-plane intersection over all short lattice vectors.
    """
    halfplanes = []
    for m in range(-3, 4):
        for n in range(-3, 4):
            if m == 0 and n == 0:
                continue
            vx = m * b1[0] + n * b2[0]
            vy = m * b1[1] + n * b2[1]
            rhs = (vx * vx + vy * vy) / 2
            halfplanes.append((vx, vy, rhs))

    R = mp.mpf(10)
    poly = [(-R, -R), (R, -R), (R, R), (-R, R)]

    eps = mp.mpf("1e-40")
    for vx, vy, rhs in halfplanes:
        if not poly:
            break
        new_poly = []
        n_pts = len(poly)
        for i in range(n_pts):
            p1 = poly[i]
            p2 = poly[(i + 1) % n_pts]
            d1 = vx * p1[0] + vy * p1[1] - rhs
            d2 = vx * p2[0] + vy * p2[1] - rhs
            in1 = d1 <= eps
            in2 = d2 <= eps
            if in1 and in2:
                new_poly.append(p2)
            elif in1 and not in2:
                t = d1 / (d1 - d2)
                inter = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
                new_poly.append(inter)
            elif not in1 and in2:
                t = d1 / (d1 - d2)
                inter = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
                new_poly.append(inter)
                new_poly.append(p2)
        cleaned = []
        for pt in new_poly:
            if not cleaned or (abs(pt[0] - cleaned[-1][0]) > mp.mpf("1e-35") or abs(pt[1] - cleaned[-1][1]) > mp.mpf("1e-35")):
                cleaned.append(pt)
        if len(cleaned) >= 2 and abs(cleaned[0][0] - cleaned[-1][0]) <= mp.mpf("1e-35") and abs(cleaned[0][1] - cleaned[-1][1]) <= mp.mpf("1e-35"):
            cleaned.pop()
        poly = cleaned
    return poly


def integrate_rp_triangle_2d(v1, v2, p):
    area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
    if area2 == 0:
        return mp.mpf(0)

    def f(s):
        x = (1 - s) * v1[0] + s * v2[0]
        y = (1 - s) * v1[1] + s * v2[1]
        return (x * x + y * y) ** (p / 2)

    val = mp.quad(f, [0, 1])
    return (area2 / (p + 2)) * val


def E_p_2d_lattice(b1, b2, p):
    poly = voronoi_polygon_vertices_2d(b1, b2)
    total = mp.mpf(0)
    m = len(poly)
    for i in range(m):
        total += integrate_rp_triangle_2d(poly[i], poly[(i + 1) % m], p)
    return total


def apply_exp_tA(v, A, t):
    a = A[0][0]
    b = A[0][1]
    r = mp.sqrt(a * a + b * b)
    c = mp.cosh(r * t)
    s = mp.sinh(r * t) / r
    m00 = c + s * a
    m01 = s * b
    m10 = s * b
    m11 = c - s * a
    return (m00 * v[0] + m01 * v[1], m10 * v[0] + m11 * v[1])


def E_p_A2_closed(p):
    rho = 1 / mp.sqrt(2 * mp.sqrt(3))
    val = mp.quad(lambda th: mp.cos(th) ** (-(p + 2)), [0, mp.pi / 6])
    return (12 * (rho ** (p + 2)) / (p + 2)) * val


def E_p_Z2_closed(p):
    rho = mp.mpf(1) / 2
    val = mp.quad(lambda th: mp.cos(th) ** (-(p + 2)), [0, mp.pi / 4])
    return (8 * (rho ** (p + 2)) / (p + 2)) * val


def kappa_formula(n, p, Ep, Epm2, rho2):
    return (p * (n + 1) * (n + p) / (n * (n - 1) * (n + 2))) * (
        (2 * n * (n + p - 2) / ((n + 1) * (n + p))) * rho2 * Epm2 - Ep
    )


def main():
    print("=" * 88)
    print("CHECK 1: A_2 (n=2, unit covolume) — Formula vs Direct 2D Polygon Differentiation")
    print("=" * 88)
    s = mp.sqrt(2 / mp.sqrt(3))
    a2_b1 = (s, mp.mpf(0))
    a2_b2 = (s / 2, s * mp.sqrt(3) / 2)
    rho2_a2 = 1 / (2 * mp.sqrt(3))

    A_diag = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(-1)]]
    A_shear = [[mp.mpf(0), mp.mpf(1)], [mp.mpf(1), mp.mpf(0)]]
    h = mp.mpf("1e-6")
    for p_val in [1, mp.mpf("1.5"), 2, 3, 4, 6, 8, 10, 20, 50]:
        p = mp.mpf(p_val)
        Ep = E_p_A2_closed(p)
        Epm2 = E_p_A2_closed(p - 2)
        k_form = kappa_formula(2, p, Ep, Epm2, rho2_a2)

        errs = []
        for name, A in [("diag", A_diag), ("shear", A_shear)]:
            def eval_t(t):
                b1 = apply_exp_tA(a2_b1, A, t)
                b2 = apply_exp_tA(a2_b2, A, t)
                return E_p_2d_lattice(b1, b2, p)

            e0 = eval_t(mp.mpf(0))
            ep1 = eval_t(h)
            em1 = eval_t(-h)
            ep2 = eval_t(2 * h)
            em2 = eval_t(-2 * h)
            d1 = (ep1 + em1 - 2 * e0) / (4 * h * h)
            d2 = (ep2 + em2 - 2 * e0) / (16 * h * h)
            k_num = (4 * d1 - d2) / 3
            rel_err = abs(k_num - k_form) / abs(k_form)
            errs.append((name, k_num, rel_err))

        print(
            f"  p={mp.nstr(p, 4):>4}: kappa_form = {mp.nstr(k_form, 12):>16} | "
            f"diag rel_err = {mp.nstr(errs[0][2], 3):>9} | shear rel_err = {mp.nstr(errs[1][2], 3):>9}"
        )

    print("\n" + "=" * 88)
    print("CHECK 2: Z^2 (n=2, reducible) — Trace Average of Diag & Shear vs Formula")
    print("=" * 88)
    z2_b1 = (mp.mpf(1), mp.mpf(0))
    z2_b2 = (mp.mpf(0), mp.mpf(1))
    rho2_z2 = mp.mpf(1) / 4
    for p_val in [1, 2, 3, 4, 6, 10, 20]:
        p = mp.mpf(p_val)
        Ep = E_p_Z2_closed(p)
        Epm2 = E_p_Z2_closed(p - 2)
        k_form = kappa_formula(2, p, Ep, Epm2, rho2_z2)

        ks = []
        for A in [A_diag, A_shear]:
            def eval_t(t):
                b1 = apply_exp_tA(z2_b1, A, t)
                b2 = apply_exp_tA(z2_b2, A, t)
                return E_p_2d_lattice(b1, b2, p)

            e0 = eval_t(mp.mpf(0))
            ep1 = eval_t(h)
            em1 = eval_t(-h)
            ep2 = eval_t(2 * h)
            em2 = eval_t(-2 * h)
            d1 = (ep1 + em1 - 2 * e0) / (4 * h * h)
            d2 = (ep2 + em2 - 2 * e0) / (16 * h * h)
            ks.append((4 * d1 - d2) / 3)
        k_avg = (ks[0] + ks[1]) / 2
        abs_err = abs(k_avg - k_form)
        print(
            f"  p={mp.nstr(p, 4):>4}: k_diag={mp.nstr(ks[0], 10):>14}, k_shear={mp.nstr(ks[1], 10):>14} | "
            f"avg={mp.nstr(k_avg, 12):>16} vs form={mp.nstr(k_form, 12):>16} (err={mp.nstr(abs_err, 3)})"
        )


if __name__ == "__main__":
    main()
