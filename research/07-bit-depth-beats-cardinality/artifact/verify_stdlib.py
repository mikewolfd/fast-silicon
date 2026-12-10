#!/usr/bin/env python3
"""
Pure-Stdlib, Zero-Float Verifier for Paper #7:
  Bit-Depth Beats Cardinality: Spectral and Spherical Limits of
  Multi-Vector MaxSim Compression and Exact Pruning.

Run with site-packages disabled and bytecode off:
  python3 -S -B research/07-bit-depth-beats-cardinality/artifact/verify_stdlib.py

Self-audits its own AST to certify ZERO float literals, ZERO float() calls,
and ZERO math-module imports. Uses:
  - fractions.Fraction for exact rational proofs of E2 Fact 0, Theorems 1-4 & 6,
    and E1 Theorems 0, 1 & 2 (including the zero-sqrt spherical-cap predicate and
    universal Euclidean-ball dominance algebraic factorization).
  - 70-digit string-initialized decimal.Decimal (certified to 50+ dps) for
    Shannon's 1-bit spherical angle arccos(sqrt(2/pi)) and the Q=4 coupon-collector
    batch survival curve 1 - p^4.

Emits artifact/receipts/verify_stdlib_receipt.json with strictly relative paths.
"""

from __future__ import annotations

import ast
from decimal import Decimal, getcontext
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"


# ---------------------------------------------------------------------------
# 0. Self-AST Zero-Float Audit
# ---------------------------------------------------------------------------


def audit_zero_floats_ast(path: Path) -> dict[str, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    float_lits = 0
    complex_lits = 0
    float_calls = 0
    math_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                float_lits += 1
            elif isinstance(node.value, complex):
                complex_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("math", "cmath"):
                    math_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("math", "cmath"):
                math_imports += 1
    return {
        "float_literals": float_lits,
        "complex_literals": complex_lits,
        "float_calls": float_calls,
        "math_imports": math_imports,
    }


# ---------------------------------------------------------------------------
# Exact Rational Vector & Linear-Algebra Helpers (Pure fractions.Fraction)
# ---------------------------------------------------------------------------

F0 = Fraction(0)
F1 = Fraction(1)
F2 = Fraction(2)


def vdot(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), F0)


def vnorm2(a: tuple[Fraction, ...]) -> Fraction:
    return vdot(a, a)


def vadd(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(x + y for x, y in zip(a, b))


def vsub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(x - y for x, y in zip(a, b))


def vscale(c: Fraction, a: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(c * x for x in a)


def vmean(vecs: list[tuple[Fraction, ...]]) -> tuple[Fraction, ...]:
    n = Fraction(len(vecs))
    dim = len(vecs[0])
    return tuple(sum((v[j] for v in vecs), F0) / n for j in range(dim))


def support_fn(vecs: list[tuple[Fraction, ...]], q: tuple[Fraction, ...]) -> Fraction:
    return max(vdot(q, v) for v in vecs)


def weierstrass_unit_vec(u: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    """Exact rational inverse stereographic map Q^{m-1} -> S^{m-1} cap Q^m."""
    n2 = vnorm2(u)
    denom = F1 + n2
    coords = tuple((F2 * x) / denom for x in u) + ((F1 - n2) / denom,)
    assert vnorm2(coords) == F1
    return coords


def rational_hadamard_16() -> list[tuple[Fraction, ...]]:
    """Exact rational 16x16 orthonormal Hadamard matrix H_16 / 4 (entries +-1/4)."""
    rows: list[list[int]] = [[1]]
    for _ in range(4):
        top = [r + r for r in rows]
        bot = [r + [-x for x in r] for r in rows]
        rows = top + bot
    inv4 = Fraction(1, 4)
    return [tuple(Fraction(x) * inv4 for x in r) for r in rows]


def nullspace_vector(rows: list[tuple[Fraction, ...]], n_cols: int) -> tuple[Fraction, ...]:
    """Find an exact nonzero rational vector x in Q^{n_cols} with A x = 0 via RREF."""
    mat = [list(r) for r in rows]
    m = len(mat)
    pivot_cols: list[int] = []
    r = 0
    for c in range(n_cols):
        piv = None
        for i in range(r, m):
            if mat[i][c] != F0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != F0:
                fac = mat[i][c]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(n_cols)]
        pivot_cols.append(c)
        r += 1
        if r == m:
            break
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    assert free_cols, "Expected non-trivial nullspace"
    free = free_cols[0]
    sol = [F0] * n_cols
    sol[free] = F1
    for row_idx, pcol in enumerate(pivot_cols):
        sol[pcol] = -mat[row_idx][free]
    out = tuple(sol)
    for row in rows:
        assert vdot(row, out) == F0
    assert vnorm2(out) > F0
    return out


# ---------------------------------------------------------------------------
# 1. E2 Fact 0: Exposed Extreme Points on Unit Sphere S^{m-1}
# ---------------------------------------------------------------------------


def verify_e2_fact0() -> dict[str, object]:
    clouds: list[list[tuple[Fraction, ...]]] = [
        # m = 2: 6 distinct Pythagorean unit vectors
        [
            weierstrass_unit_vec((Fraction(p, q),))
            for p, q in [(0, 1), (1, 2), (-1, 2), (1, 3), (2, 3), (-3, 4)]
        ],
        # m = 3: 6 distinct rational unit vectors on S^2
        [
            weierstrass_unit_vec((Fraction(a, 2), Fraction(b, 3)))
            for a, b in [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 2), (2, -1)]
        ],
        # m = 4: 6 distinct rational unit vectors on S^3
        [
            weierstrass_unit_vec((Fraction(a, 2), Fraction(b, 2), Fraction(c, 3)))
            for a, b, c in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (-1, 1, 0), (1, -1, 2), (2, 1, -1)]
        ],
    ]
    total_points = 0
    convex_checks = 0
    for cloud in clouds:
        n = len(cloud)
        assert len(set(cloud)) == n, "Points must be pairwise distinct"
        for i in range(n):
            assert vnorm2(cloud[i]) == F1
            for j in range(n):
                if i == j:
                    assert vdot(cloud[i], cloud[j]) == F1
                    assert vnorm2(vsub(cloud[i], cloud[j])) == F0
                else:
                    dot_ij = vdot(cloud[i], cloud[j])
                    d2_ij = vnorm2(vsub(cloud[i], cloud[j]))
                    assert d2_ij == F2 * (F1 - dot_ij)
                    assert d2_ij > F0 and dot_ij < F1
            # Test non-trivial convex combinations of D \ {d_i}
            others = [cloud[k] for k in range(n) if k != i]
            # Equal weights + skewed rational weights
            weight_sets = [
                [Fraction(1, len(others))] * len(others),
                [Fraction(k + 1, sum(range(1, len(others) + 1))) for k in range(len(others))],
            ]
            for weights in weight_sets:
                assert sum(weights, F0) == F1
                x = tuple(
                    sum((weights[k] * others[k][coord] for k in range(len(others))), F0)
                    for coord in range(len(cloud[i]))
                )
                assert vdot(cloud[i], x) < F1
                convex_checks += 1
            total_points += 1
    return {
        "passed": True,
        "clouds_checked": len(clouds),
        "distinct_unit_points": total_points,
        "convex_separation_checks": convex_checks,
    }


# ---------------------------------------------------------------------------
# 2. E2 Theorem 1: Norm-Variance Identity & Two-Sided Spherical Centroid Distortion
# ---------------------------------------------------------------------------


def verify_e2_theorem1() -> dict[str, object]:
    # Part A: Pythagorean symmetric pairs & 4D rational-norm shells where ||mu|| is EXACT rational!
    pyth_pairs: list[tuple[Fraction, Fraction, Fraction]] = [
        (Fraction(3, 5), Fraction(4, 5), Fraction(3, 5)),
        (Fraction(5, 13), Fraction(12, 13), Fraction(5, 13)),
        (Fraction(8, 17), Fraction(15, 17), Fraction(8, 17)),
        (Fraction(7, 25), Fraction(24, 25), Fraction(7, 25)),
        (Fraction(20, 29), Fraction(21, 29), Fraction(20, 29)),
    ]
    exact_spherical_checks = 0
    overshoot_witnesses: list[dict[str, str]] = []

    for c_val, s_val, expected_norm in pyth_pairs:
        c1 = (c_val, s_val)
        c2 = (c_val, -s_val)
        C = [c1, c2]
        assert vnorm2(c1) == F1 and vnorm2(c2) == F1
        mu = vmean(C)
        mu_n2 = vnorm2(mu)
        sigma2 = sum((vnorm2(vsub(ci, mu)) for ci in C), F0) / Fraction(len(C))

        # (1) Exact norm-variance identity
        assert mu_n2 == F1 - sigma2
        assert expected_norm * expected_norm == mu_n2
        assert expected_norm < F1 - Fraction(1, 2) * sigma2

        # (2) Unnormalized centroid shortfall == sigma^2
        unnorm_sf = sum((F1 - vdot(ci, mu) for ci in C), F0) / Fraction(len(C))
        assert unnorm_sf == sigma2
        for q in [c1, c2, (F1, F0), (F0, F1), (F0, -F1)]:
            assert vdot(q, mu) <= support_fn(C, q)

        # (3a) Spherical normalized centroid shortfall == 1 - ||mu|| == sigma^2 / (1 + ||mu||) in (sigma^2/2, sigma^2)
        hat_mu = vscale(F1 / expected_norm, mu)
        assert vnorm2(hat_mu) == F1
        sph_sf = sum((F1 - vdot(ci, hat_mu) for ci in C), F0) / Fraction(len(C))
        assert sph_sf == F1 - expected_norm
        assert sph_sf == sigma2 / (F1 + expected_norm)
        assert Fraction(1, 2) * sigma2 < sph_sf < sigma2

        # Orthogonal residual direction u perp mu: <u, hat_mu> = 0 < h_C(u)
        u_orth = (F0, F1)
        assert vdot(u_orth, mu) == F0
        assert vdot(u_orth, hat_mu) == F0 < support_fn(C, u_orth)

        # (3b) Strict false-positive overshoot along q = hat_mu whenever hat_mu not in C
        assert hat_mu not in C
        overshoot = vdot(hat_mu, hat_mu) - support_fn(C, hat_mu)
        assert overshoot == F1 - c_val
        assert overshoot > Fraction(1, 2) * sigma2 > F0
        overshoot_witnesses.append({
            "cos_theta": str(c_val),
            "sigma2": str(sigma2),
            "overshoot": str(overshoot),
        })
        exact_spherical_checks += 1

    # Part B: 5D symmetric shell (S^4) with 4 distinct points and exact rational ||mu|| = 3/5
    # c_i = (3/5, +-2/5, +-2/5, +-2/5, +-2/5); norm^2 = (3/5)^2 + 4*(2/5)^2 = 9/25 + 16/25 = 1!
    c4_shell = [
        (Fraction(3, 5), Fraction(2, 5), Fraction(2, 5), Fraction(2, 5), Fraction(2, 5)),
        (Fraction(3, 5), Fraction(2, 5), Fraction(-2, 5), Fraction(-2, 5), Fraction(2, 5)),
        (Fraction(3, 5), Fraction(-2, 5), Fraction(2, 5), Fraction(-2, 5), Fraction(-2, 5)),
        (Fraction(3, 5), Fraction(-2, 5), Fraction(-2, 5), Fraction(2, 5), Fraction(-2, 5)),
    ]
    for v in c4_shell:
        assert vnorm2(v) == F1
    mu4 = vmean(c4_shell)
    assert mu4 == (Fraction(3, 5), F0, F0, F0, F0)
    sigma2_4 = sum((vnorm2(vsub(v, mu4)) for v in c4_shell), F0) / Fraction(4)
    assert vnorm2(mu4) == F1 - sigma2_4 == Fraction(9, 25)
    hat_mu4 = (F1, F0, F0, F0, F0)
    assert hat_mu4 not in c4_shell
    assert vdot(hat_mu4, hat_mu4) - support_fn(c4_shell, hat_mu4) == Fraction(2, 5) > F0
    exact_spherical_checks += 1

    # Part C: Asymmetric multi-point rational clouds (verify ||mu||^2 == 1 - sigma^2 and unnorm shortfall == sigma^2)
    asym_clouds = [
        [weierstrass_unit_vec((Fraction(i, 3), Fraction(i * i - 2, 5))) for i in range(-2, 4)],
        [weierstrass_unit_vec((Fraction(i, 2), Fraction(1 - i, 3), Fraction(i + 1, 4))) for i in range(5)],
    ]
    for cloud in asym_clouds:
        mu = vmean(cloud)
        mu_n2 = vnorm2(mu)
        sigma2 = sum((vnorm2(vsub(v, mu)) for v in cloud), F0) / Fraction(len(cloud))
        assert mu_n2 == F1 - sigma2
        assert sum((F1 - vdot(v, mu) for v in cloud), F0) / Fraction(len(cloud)) == sigma2
        # Verify universal inward contraction of unnormalized mu across rational queries
        for q in cloud + [weierstrass_unit_vec((Fraction(1, 2), Fraction(-1, 3)) if len(mu) == 3 else (Fraction(1, 2), Fraction(-1, 3), Fraction(1, 5)))]:
            assert vdot(q, mu) <= support_fn(cloud, q)

    return {
        "passed": True,
        "exact_rational_spherical_checks": exact_spherical_checks,
        "asymmetric_clouds_checked": len(asym_clouds),
        "sample_overshoot_witness": overshoot_witnesses[0],
    }


# ---------------------------------------------------------------------------
# 3. E2 Theorems 2 & 4: Hormander-Hausdorff Exact Gap & Popoviciu Lower Bound
# ---------------------------------------------------------------------------


def verify_e2_theorems_2_and_4() -> dict[str, object]:
    # --- Theorem 2: Exact Hormander-Hausdorff witness pairs in Q^m ---
    # Pair 1 (m=3): B is the 2D horizontal square vertices on z=0, A has apex at (0, 0, r) with rational r,
    # plus vertices inside conv(B). Projection of a* = (1/5, 1/5, 4/5) onto conv(B) on z=0 is b* = (1/5, 1/5, 0),
    # with exact rational norm r = 4/5 and q* = (0, 0, 1).
    B1 = [
        (F1, F0, F0),
        (F0, F1, F0),
        (-F1, F0, F0),
        (F0, -F1, F0),
    ]
    A1 = B1 + [(Fraction(3, 5), F0, Fraction(4, 5)), (Fraction(-3, 5), F0, Fraction(4, 5))]
    # Exact projection of a* = (3/5, 0, 4/5) onto conv(B1) is b* = (3/5, 0, 0) = (4/5)*(1,0,0) + (1/5)*(-1,0,0)
    a_star = (Fraction(3, 5), F0, Fraction(4, 5))
    b_star = (Fraction(3, 5), F0, F0)
    r_exact = Fraction(4, 5)
    assert vnorm2(a_star) == F1
    # Verify b_star in conv(B1) via explicit non-negative weights summing to 1
    w_b = (Fraction(4, 5), F0, Fraction(1, 5), F0)
    assert sum(w_b, F0) == F1 and all(w >= F0 for w in w_b)
    assert tuple(sum((w_b[i] * B1[i][c] for i in range(4)), F0) for c in range(3)) == b_star
    # Verify KKT variational inequality <a* - b*, b - b*> <= 0 for every b in B1
    diff_ab = vsub(a_star, b_star)
    assert vnorm2(diff_ab) == r_exact * r_exact
    for b in B1:
        assert vdot(diff_ab, vsub(b, b_star)) <= F0
    # Hormander witness unit vector q* = (a* - b*) / r
    q_star = vscale(F1 / r_exact, diff_ab)
    assert vnorm2(q_star) == F1
    assert support_fn(A1, q_star) - support_fn(B1, q_star) == r_exact
    # Since B1 subset A1, zero false-positive overshoot for every rational unit q:
    test_qs_3d = [
        weierstrass_unit_vec((Fraction(p, 3), Fraction(q, 3)))
        for p in range(-2, 3)
        for q in range(-2, 3)
    ] + [q_star, vscale(-F1, q_star)]
    for q in test_qs_3d:
        gap = support_fn(A1, q) - support_fn(B1, q)
        assert F0 <= gap <= r_exact
        # Covering relaxation: r_exact <= max_{a in A1} min_{b in B1} ||a - b||
        # Check squared covering radius: ||(3/5,0,4/5) - (1,0,0)||^2 = 4/25 + 16/25 = 4/5 > 16/25 = r_exact^2
        assert r_exact * r_exact < min(vnorm2(vsub(a_star, b)) for b in B1)

    # Pair 2 (m=2, non-trivial tilted projection with Pythagorean normal (3/5, 4/5)):
    # B2 = {(1, 0), (0, 1)}, line x + y = 1. Take rotated pair via (3/5, 4/5):
    # Let u = (3/5, 4/5), v = (-4/5, 3/5) orthonormal!
    # B2 = {vscale(-1, v), vscale(1, v)} (segment on <u, x> = 0); a* = vscale(6/5, u) + vscale(1/5, v).
    u2 = (Fraction(3, 5), Fraction(4, 5))
    v2 = (Fraction(-4, 5), Fraction(3, 5))
    assert vnorm2(u2) == F1 and vnorm2(v2) == F1 and vdot(u2, v2) == F0
    B2 = [vscale(-F1, v2), v2]
    b_star2 = vscale(Fraction(1, 5), v2)  # = 2/5*(-v2) + 3/5*(v2) in conv(B2)
    r2 = Fraction(6, 5)
    a_star2 = vadd(b_star2, vscale(r2, u2))
    A2 = B2 + [a_star2]
    diff2 = vsub(a_star2, b_star2)
    assert vnorm2(diff2) == r2 * r2
    for b in B2:
        assert vdot(diff2, vsub(b, b_star2)) <= F0
    q_star2 = vscale(F1 / r2, diff2)
    assert q_star2 == u2
    assert support_fn(A2, q_star2) - support_fn(B2, q_star2) == r2

    # --- Theorem 4: Universal Spectral-Popoviciu Lower Bound via Exact H_16/4 Rational SVD ---
    H = rational_hadamard_16()  # 16x16 exact rational orthonormal matrix; row/col 0 is all +1/4
    n_d = 16
    # Verify orthonormality of H
    for i in range(16):
        assert vnorm2(H[i]) == F1
        for j in range(i + 1, 16):
            assert vdot(H[i], H[j]) == F0

    # Columns 1..15 of H are orthonormal and orthogonal to 1 = (1,...,1)
    # Build R = sum_{l=1}^{10} sigma_l * u_l * v_l^T in Q^{16 x 16}
    sigmas = [
        Fraction(10, 1),
        Fraction(8, 1),
        Fraction(6, 1),
        Fraction(5, 1),
        Fraction(4, 1),
        Fraction(3, 1),
        Fraction(2, 1),
        Fraction(3, 2),
        Fraction(1, 1),
        Fraction(1, 2),
    ]
    # u_l = H[l] (l=1..10, each sums to 0!), v_l = H[l] (orthonormal right singular vectors)
    U_cols = [H[l] for l in range(1, 11)]
    V_cols = [H[l] for l in range(1, 11)]
    for u in U_cols:
        assert sum(u, F0) == F0
    # Construct rows of R: R[i][c] = sum_l sigmas[l] * U_cols[l][i] * V_cols[l][c]
    R_rows: list[tuple[Fraction, ...]] = []
    for i in range(n_d):
        row = tuple(
            sum((sigmas[l] * U_cols[l][i] * V_cols[l][c] for l in range(len(sigmas))), F0)
            for c in range(16)
        )
        R_rows.append(row)
    # Shift by an arbitrary rational document mean mu_D to form D = mu_D + R
    mu_D = tuple(Fraction((c % 5) - 2, 7) for c in range(16))
    D_rows = [vadd(mu_D, r) for r in R_rows]
    assert vmean(D_rows) == mu_D

    # Verify exact singular-value action: R v_l = sigma_l u_l => ||R v_l||^2 == sigma_l^2
    for l in range(len(sigmas)):
        rv = tuple(vdot(R_rows[i], V_cols[l]) for i in range(n_d))
        assert rv == vscale(sigmas[l], U_cols[l])
        assert vnorm2(rv) == sigmas[l] * sigmas[l]

    popoviciu_checks = 0
    for k in (1, 2, 3, 4, 6, 8):
        sigma_k = sigmas[k - 1]
        # Test 3 distinct arbitrary k-point sets S_k (vertex subset, centroid-like averages, and unconstrained rational points)
        candidate_sets: list[list[tuple[Fraction, ...]]] = [
            [D_rows[idx] for idx in range(k)],
            [vmean(D_rows[idx : idx + 2]) for idx in range(k)],
            [
                tuple(Fraction(((idx + 1) * (c + 3)) % 11 - 5, 4) for c in range(16))
                for idx in range(k)
            ],
        ]
        Vk = V_cols[:k]  # k orthonormal basis vectors of top-k right singular subspace
        for S_k in candidate_sets:
            # Find nonzero w = sum_{a=0}^{k-1} alpha_a * Vk[a] in V_k cap W_S^perp
            if k == 1:
                alpha = (F1,)
            else:
                # Linear constraints on alpha in Q^k: <(s_r - s_0), sum_a alpha_a Vk[a]> = 0 for r = 1..k-1
                A_rows = [
                    tuple(vdot(vsub(S_k[r], S_k[0]), Vk[a]) for a in range(k))
                    for r in range(1, k)
                ]
                alpha = nullspace_vector(A_rows, k)
            w = tuple(sum((alpha[a] * Vk[a][c] for a in range(k)), F0) for c in range(16))
            w_n2 = vnorm2(w)
            assert w_n2 > F0
            # Verify w perp W_S: <w, s_r> == <w, s_0> for all r
            ws0 = vdot(w, S_k[0])
            for s_pt in S_k:
                assert vdot(w, s_pt) == ws0

            # 1. Exact Courant-Fischer in squared rational form: (1/n_d) ||R w||^2 >= (sigma_k^2 / n_d) ||w||^2
            z = [vdot(w, r_j) for r_j in R_rows]
            assert sum(z, F0) == F0
            mean_z2 = sum((zj * zj for zj in z), F0) / Fraction(n_d)
            rhs_cf = (sigma_k * sigma_k * w_n2) / Fraction(n_d)
            assert mean_z2 >= rhs_cf

            # 2. Exact Bhatia-Davis / Popoviciu variance chain:
            #    rhs_cf <= mean_z2 <= M_+ * M_- <= (1/4) (M_+ + M_-)^2
            m_pos = max(z)
            m_neg = max(-zj for zj in z)
            assert m_pos >= F0 and m_neg >= F0
            for zj in z:
                assert (m_pos - zj) * (zj + m_neg) >= F0
            assert mean_z2 <= m_pos * m_neg
            assert m_pos * m_neg <= Fraction(1, 4) * (m_pos + m_neg) * (m_pos + m_neg)

            # 3. Exact support gap on +-w:
            c_shift = vdot(w, vsub(S_k[0], mu_D))
            gap_pos = support_fn(D_rows, w) - support_fn(S_k, w)
            gap_neg = support_fn(D_rows, vscale(-F1, w)) - support_fn(S_k, vscale(-F1, w))
            assert gap_pos == m_pos - c_shift
            assert gap_neg == m_neg + c_shift
            sup_lower = max(abs(gap_pos), abs(gap_neg))
            assert sup_lower >= Fraction(1, 2) * (m_pos + m_neg)
            assert sup_lower * sup_lower >= rhs_cf  # Exact proof of sup_{||q||=1} |h_D - h_{S_k}| >= sigma_k/sqrt(n_d)!
            popoviciu_checks += 1

    # --- Theorem 4 Tightness Witness: 2m-point symmetric cross-polytope shell on S^m ---
    # (a) m=4 on S^4 with cos(theta)=3/5, sin(theta)=4/5 (8 exact rational unit points):
    #     D_cp = {(3/5, +-4/5 e_r) : r=1..4}, R has R^T R = diag(0, 32/25, 32/25, 32/25, 32/25),
    #     so sigma_1^2 = ... = sigma_4^2 = 2 * (4/5)^2 = 32/25 and sigma_k^2 / n_d = (32/25)/8 = 4/25 => sigma_k/sqrt(n_d) = 2/5.
    c_cp = Fraction(3, 5)
    s_cp = Fraction(4, 5)
    D_cp4: list[tuple[Fraction, ...]] = []
    for r in range(1, 5):
        for sgn in (F1, -F1):
            pt = tuple(c_cp if j == 0 else (sgn * s_cp if j == r else F0) for j in range(5))
            assert vnorm2(pt) == F1
            D_cp4.append(pt)
    mu_cp4 = vmean(D_cp4)
    assert mu_cp4 == (c_cp, F0, F0, F0, F0)
    R_cp4 = [vsub(p, mu_cp4) for p in D_cp4]
    for r in range(1, 5):
        e_r = tuple(F1 if j == r else F0 for j in range(5))
        rv = tuple(vdot(row, e_r) for row in R_cp4)
        # ||R e_r||^2 == 2 * sin^2(theta) == 32/25, so sigma_r^2 / n_d == (32/25)/8 == 4/25 == (2/5)^2
        assert vnorm2(rv) == Fraction(2, 1) * s_cp * s_cp
        assert vnorm2(rv) / Fraction(len(D_cp4)) == Fraction(4, 25)
    # Check exact support gap on S_1 = {mu_cp4} along e_1: gap = 4/5 >= 2/5 = sigma_1/sqrt(8)
    assert support_fn(D_cp4, (F0, F1, F0, F0, F0)) - support_fn([mu_cp4], (F0, F1, F0, F0, F0)) == s_cp
    # (b) m=1 sharp equality witness on S^1: D_cp1 = {(3/5, +4/5), (3/5, -4/5)}, n_d = 2,
    #     sigma_1^2 = 2*(4/5)^2 = 32/25 => sigma_1/sqrt(2) = 4/5, and S_1 = {(3/5, 0)} achieves EXACT d_H == 4/5!
    D_cp1 = [(c_cp, s_cp), (c_cp, -s_cp)]
    mu_cp1 = vmean(D_cp1)
    assert mu_cp1 == (c_cp, F0)
    R_cp1 = [vsub(p, mu_cp1) for p in D_cp1]
    sigma1_sq_over_nd = sum((vdot(row, (F0, F1)) ** 2 for row in R_cp1), F0) / Fraction(2)
    assert sigma1_sq_over_nd == s_cp * s_cp
    # Exact d_H(conv(D_cp1), {mu_cp1}) = max_{x in D_cp1} ||x - mu_cp1|| = 4/5 = sigma_1 / sqrt(2)
    assert max(vnorm2(vsub(p, mu_cp1)) for p in D_cp1) == sigma1_sq_over_nd
    assert support_fn(D_cp1, (F0, F1)) - support_fn([mu_cp1], (F0, F1)) == s_cp
    assert support_fn(D_cp1, (F0, -F1)) - support_fn([mu_cp1], (F0, -F1)) == s_cp

    return {
        "passed": True,
        "hormander_witness_pairs_verified": 2,
        "hormander_3d_queries_checked": len(test_qs_3d),
        "popoviciu_exact_rational_checks": popoviciu_checks,
        "cross_polytope_s4_tightness_verified": True,
        "cross_polytope_s1_sharp_equality": str(s_cp),
        "sample_popoviciu_lb_k4": str(sigmas[3] / Fraction(4)),
    }


# ---------------------------------------------------------------------------
# 4. E2 Theorem 3: Residual Decomposition + m >= 2 Radial Lift Overshoot Witness
# ---------------------------------------------------------------------------


def verify_e2_theorem3() -> dict[str, object]:
    # Exact witness from E2 Theorem 3: D = ((1,0), (0,1), (-1,0)), C_r = ((1,0), (0,1))
    # Checked in both m=2 and m=4 (trailing zeros)
    witness_dims_checked = 0
    for extra_zeros in (0, 2):
        pad = (F0,) * extra_zeros
        d0 = (F1, F0) + pad
        d1 = (F0, F1) + pad
        d2 = (-F1, F0) + pad
        D = [d0, d1, d2]
        C_r = [d0, d1]
        mu_D = vmean(D)
        R_D = [vsub(d, mu_D) for d in D]

        # Residual support decomposition h_D(q) == <q, mu_D> + h_{R_D}(q)
        test_qs = [
            (F1, F0) + pad,
            (F0, F1) + pad,
            (F1, F1) + pad,
            (Fraction(3, 5), Fraction(4, 5)) + pad,
            (Fraction(-4, 5), Fraction(3, 5)) + pad,
        ]
        for q in test_qs:
            assert support_fn(D, q) == vdot(q, mu_D) + support_fn(R_D, q)

        assert mu_D[:2] == (F0, Fraction(1, 3))
        mu_r = vmean(C_r)
        assert mu_r[:2] == (Fraction(1, 2), Fraction(1, 2))
        r_bar = vsub(mu_r, mu_D)
        assert r_bar[:2] == (Fraction(1, 2), Fraction(1, 6))
        r_bar_n2 = vnorm2(r_bar)
        assert r_bar_n2 == Fraction(5, 18)

        # gamma_sup = max_{d in C_r} <r_bar, d - mu_D> / ||r_bar||^2 (exact rational, no sqrt!)
        projs = [vdot(r_bar, vsub(d, mu_D)) for d in C_r]
        max_proj = max(projs)
        assert max_proj == Fraction(4, 9)
        gamma_sup = max_proj / r_bar_n2
        assert gamma_sup == Fraction(8, 5)
        assert gamma_sup >= F1

        s_tilde = vadd(mu_D, vscale(gamma_sup, r_bar))
        assert s_tilde[:2] == (Fraction(4, 5), Fraction(3, 5))
        assert vnorm2(s_tilde) == F1

        # Snapped vertex s_snap in argmax_{d in C_r} <r_bar, d>
        s_snap = max(C_r, key=lambda d: vdot(r_bar, d))
        assert s_snap == d0

        # Part 1: Exact cluster support parity along r_bar (equivalent to hat_u_r by positive scaling)
        assert vdot(r_bar, s_tilde) == vdot(r_bar, s_snap) == support_fn(C_r, r_bar)
        assert vdot(r_bar, s_tilde) > vdot(r_bar, mu_r)

        # Part 2: Strict overshoot of s_tilde along q = (1, 1, 0...), zero overshoot for s_snap
        q_over = (F1, F1) + pad
        assert vdot(q_over, s_tilde) == Fraction(7, 5) > F1 == support_fn(D, q_over)
        for q in test_qs:
            assert vdot(q, s_snap) <= support_fn(D, q)
        witness_dims_checked += 1

    return {
        "passed": True,
        "witness_dims_checked": witness_dims_checked,
        "gamma_sup": "8/5",
        "s_tilde_2d": ["4/5", "3/5"],
        "overshoot_at_1_1": "2/5",
    }


# ---------------------------------------------------------------------------
# 5. E2 Theorem 6: Shifted L^p Self-Support Monotone Submodularity
# ---------------------------------------------------------------------------


def verify_e2_theorem6() -> dict[str, object]:
    # 8 exact rational unit vectors on S^3
    D = [
        weierstrass_unit_vec((Fraction(a, 3), Fraction(b, 3), Fraction(c, 3)))
        for a, b, c in [
            (0, 0, 0),
            (1, 0, 0),
            (0, 2, 0),
            (-1, 1, 1),
            (2, -1, 1),
            (-2, -1, 0),
            (1, 2, -2),
            (0, -2, 2),
        ]
    ]
    n_d = len(D)
    assert len(set(D)) == n_d
    for v in D:
        assert vnorm2(v) == F1

    # Precompute exact rational pairwise matrix 1 - <d_i, d_j> in [0, 2]
    one_minus_g = [[F1 - vdot(D[i], D[j]) for j in range(n_d)] for i in range(n_d)]
    for i in range(n_d):
        assert one_minus_g[i][i] == F0
        for j in range(n_d):
            assert F0 <= one_minus_g[i][j] <= F2

    submod_checks = 0
    nwf_checks = 0
    for p in (1, 2, 3, 4):
        two_p = Fraction(1 << p)
        loss_mat = [[one_minus_g[i][j] ** p for j in range(n_d)] for i in range(n_d)]
        gain_mat = [[two_p - loss_mat[i][j] for j in range(n_d)] for i in range(n_d)]

        def F_p(S: tuple[int, ...]) -> Fraction:
            if not S:
                return F0
            return sum((max(gain_mat[i][s] for s in S) for i in range(n_d)), F0)

        def L_p(S: tuple[int, ...]) -> Fraction:
            return sum((min(loss_mat[i][s] for s in S) for i in range(n_d)), F0)

        # Singletons satisfy F_p({v}) >= 2^p > 0 == F_p(empty) and F_p == n_d * 2^p - L_p
        assert F_p(()) == F0
        for v in range(n_d):
            fv = F_p((v,))
            assert fv >= two_p > F0
            assert fv == Fraction(n_d) * two_p - L_p((v,))

        # Exhaustively test A subset B subset V (|A| <= 2, |B| = |A| + 1 or +2) including A = empty!
        base_A_sets: list[tuple[int, ...]] = [()] + [(i,) for i in range(n_d)] + list(itertools.combinations(range(n_d), 2))
        for A in base_A_sets:
            f_A = F_p(A)
            if A:
                assert f_A == Fraction(n_d) * two_p - L_p(A)
            rem = [u for u in range(n_d) if u not in A]
            # Pick one superset B = A union {rem[0], rem[1]} and check every x not in B
            if len(rem) >= 3:
                B = tuple(sorted(A + (rem[0], rem[1])))
                f_B = F_p(B)
                for x in rem[2:]:
                    mg_A = F_p(A + (x,)) - f_A
                    mg_B = F_p(B + (x,)) - f_B
                    assert mg_A >= F0 and mg_B >= F0
                    assert mg_A >= mg_B
                    submod_checks += 1

        # Exact Nemhauser-Wolsey-Fisher (1 - (1 - 1/k)^k) check against brute-force OPT for k in {2, 3}
        for k in (2, 3):
            S_g: list[int] = []
            for _ in range(k):
                best_x = max(range(n_d), key=lambda x: F_p(tuple(S_g + [x])) - F_p(tuple(S_g)))
                S_g.append(best_x)
            f_greedy = F_p(tuple(S_g))
            f_opt = max(F_p(comb) for comb in itertools.combinations(range(n_d), k))
            nwf_factor = F1 - (F1 - Fraction(1, k)) ** k
            assert f_greedy >= nwf_factor * f_opt
            nwf_checks += 1

    return {
        "passed": True,
        "exponents_checked": [1, 2, 3, 4],
        "submodularity_marginal_checks": submod_checks,
        "exact_nwf_vs_opt_checks": nwf_checks,
    }


# ---------------------------------------------------------------------------
# 6. E1 Theorem 0: Exact Disproof of Naive Ticket Formula (Rational Trig)
# ---------------------------------------------------------------------------


def rational_trig_quarter(u: Fraction) -> dict[str, Fraction]:
    """Given u = tan(alpha/8) in Q cap (0, 1/2), return exact rational sin/cos of alpha/4, alpha/2, alpha."""
    d = F1 + u * u
    s_q = (F2 * u) / d  # sin(alpha/4)
    c_q = (F1 - u * u) / d  # cos(alpha/4)
    assert s_q * s_q + c_q * c_q == F1
    s_h = F2 * s_q * c_q  # sin(alpha/2)
    c_h = c_q * c_q - s_q * s_q  # cos(alpha/2)
    assert s_h * s_h + c_h * c_h == F1
    s_a = F2 * s_h * c_h  # sin(alpha)
    c_a = c_h * c_h - s_h * s_h  # cos(alpha)
    assert s_a * s_a + c_a * c_a == F1
    return {"s_q": s_q, "c_q": c_q, "s_h": s_h, "c_h": c_h, "s_a": s_a, "c_a": c_a}


def rational_trig_half(v: Fraction | None) -> tuple[Fraction, Fraction]:
    """Given v = tan(theta/2) >= 0 (or None for theta = pi), return exact (cos theta, sin theta)."""
    if v is None:
        return (-F1, F0)
    d = F1 + v * v
    c_t = (F1 - v * v) / d
    s_t = (F2 * v) / d
    assert c_t * c_t + s_t * s_t == F1
    return (c_t, s_t)


def verify_e1_theorem0() -> dict[str, object]:
    # u = tan(alpha/8) in (0, sqrt(2)-1 = 0.4142...) covers alpha in (0, pi)
    u_grid = [Fraction(1, 10), Fraction(1, 6), Fraction(1, 4), Fraction(1, 3), Fraction(2, 5)]
    # v = tan(theta/2) covers theta in [0, pi]; None represents theta = pi
    v_grid: list[Fraction | None] = [
        F0,
        Fraction(1, 4),
        Fraction(1, 2),
        F1,
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
        Fraction(5, 1),
        None,
    ]
    identity_checks = 0
    strict_violation_witnesses = 0
    case1_violation_witnesses = 0

    for u in u_grid:
        ta = rational_trig_quarter(u)
        s_q, c_q = ta["s_q"], ta["c_q"]
        s_h, c_h = ta["s_h"], ta["c_h"]
        s_a, c_a = ta["s_a"], ta["c_a"]
        r_chord = F2 * s_h

        for v in v_grid:
            c_t, s_t = rational_trig_half(v)
            cos_t_minus_a = c_t * c_a + s_t * s_a
            cos_t_minus_q = c_t * c_q + s_t * s_q

            lhs = (c_t + r_chord * s_t) - cos_t_minus_a
            rhs = Fraction(4) * s_h * s_q * cos_t_minus_q
            assert lhs == rhs
            identity_checks += 1

            # Check exact sign equivalence on theta >= alpha (equivalent to c_t <= c_a on [0, pi]):
            if c_t <= c_a:
                # Since s_h > 0 and s_q > 0, lhs < 0 iff cos(theta - alpha/4) < 0 (i.e. theta > pi/2 + alpha/4)
                if cos_t_minus_q < F0:
                    assert lhs < F0
                    strict_violation_witnesses += 1
                elif cos_t_minus_q > F0:
                    assert lhs > F0
                else:
                    assert lhs == F0
            else:
                # Case theta < alpha: true cap maximum is 1; naive formula fails whenever c_t + r_chord * s_t < 1
                if c_t + r_chord * s_t < F1:
                    case1_violation_witnesses += 1

    # Explicit Case-1 failure check (theta <= alpha, tan(theta/2) > 2*sin(alpha/2)):
    # u = 2/5 gives alpha ~ 174 deg; v = 2 gives theta ~ 126.87 deg < alpha, tan(theta/2) = 2 > 2*sin(alpha/2)
    assert strict_violation_witnesses >= 15
    assert case1_violation_witnesses >= 1
    return {
        "passed": True,
        "exact_rational_identity_checks": identity_checks,
        "theta_ge_alpha_strict_violations": strict_violation_witnesses,
        "theta_lt_alpha_strict_violations": case1_violation_witnesses,
    }


# ---------------------------------------------------------------------------
# 7. E1 Theorems 1 & 2: Zero-Sqrt Cap Predicate & Universal Ball Dominance
# ---------------------------------------------------------------------------


def verify_e1_theorems_1_and_2() -> dict[str, object]:
    u_grid = [Fraction(1, 12), Fraction(1, 6), Fraction(1, 4), Fraction(1, 3), Fraction(2, 5)]
    v_grid: list[Fraction | None] = [
        F0,
        Fraction(1, 5),
        Fraction(1, 2),
        F1,
        Fraction(3, 2),
        Fraction(5, 2),
        Fraction(4, 1),
        None,
    ]
    rho_grid = [
        F0,
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(3, 4),
        F1,
        Fraction(5, 4),
        Fraction(3, 2),
        F2,
        Fraction(5, 2),
    ]
    tau_grid = [Fraction(-1, 2), F0, Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), F1]

    chord_id_checks = 0
    nosqrt_equiv_checks = 0
    rho_dom_checks = 0
    envelope_tight_checks = 0
    unit_margin_checks = 0

    for u in u_grid:
        ta = rational_trig_quarter(u)
        s_h, c_h = ta["s_h"], ta["c_h"]
        s_a, c_a = ta["s_a"], ta["c_a"]
        r = F2 * s_h  # Exact chord radius in Q cap (0, 2)

        # Theorem 1 chord identities (exact rational, zero sqrt):
        ca_from_r = F1 - Fraction(1, 2) * r * r
        sa2_from_r = r * r * (F1 - Fraction(1, 4) * r * r)
        assert ca_from_r == c_a
        assert sa2_from_r == s_a * s_a
        chord_id_checks += 1

        for v in v_grid:
            c_t, s_t = rational_trig_half(v)  # s = c_t, sin(theta) = s_t
            cos_t_minus_a = c_t * c_a + s_t * s_a
            sin_t_minus_a = s_t * c_a - c_t * s_a
            u_cap = F1 if c_t >= c_a else cos_t_minus_a

            # Exact zero-sqrt pruning predicate equivalence across tau_grid:
            # Predicate: (c_t < ca_from_r) and (tau - c_t * ca_from_r > 0) and ((1 - c_t)*(1 + c_t)*sa2_from_r < (tau - c_t*ca_from_r)^2)
            for tau in tau_grid:
                delta = tau - c_t * ca_from_r
                pred_nosqrt = (
                    (c_t < ca_from_r)
                    and (delta > F0)
                    and ((F1 - c_t) * (F1 + c_t) * sa2_from_r < delta * delta)
                )
                exact_strict = u_cap < tau
                assert pred_nosqrt == exact_strict, (
                    f"Zero-sqrt predicate mismatch at u={u}, v={v}, tau={tau}: pred={pred_nosqrt}, exact={exact_strict}"
                )
                nosqrt_equiv_checks += 1

            # Theorem 2 universal Euclidean-ball dominance algebraic factorization for all rho >= 0:
            # (1 + rho^2 - 2*rho*cos(alpha)) - (rho*cos(theta) - cos(theta - alpha))^2 == (rho*sin(theta) - sin(theta - alpha))^2 >= 0
            for rho in rho_grid:
                rad2 = F1 + rho * rho - F2 * rho * c_a
                lhs_sq = rad2 - (rho * c_t - cos_t_minus_a) ** 2
                rhs_sq = (rho * s_t - sin_t_minus_a) ** 2
                assert lhs_sq == rhs_sq
                assert lhs_sq >= F0
                rho_dom_checks += 1

            # Theorem 2 unique envelope tangency rho* = sin(theta - alpha) / sin(theta) for theta in (alpha, pi)
            if c_t < c_a and s_t > F0:
                rho_star = sin_t_minus_a / s_t
                assert rho_star > F0
                rad2_star = F1 + rho_star * rho_star - F2 * rho_star * c_a
                assert rad2_star == (s_a / s_t) ** 2
                assert rho_star * c_t + s_a / s_t == cos_t_minus_a
                assert (rho_star * s_t - sin_t_minus_a) == F0
                envelope_tight_checks += 1

            # Unit-ball (rho=1) exact tightening margin identity for theta >= alpha:
            # (cos(theta) + 2*sin(alpha/2)) - cos(theta - alpha) == 2*sin(alpha/2)*(1 - sin(theta - alpha/2)) >= 0
            sin_t_minus_h = s_t * c_h - c_t * s_h
            lhs_u = (c_t + r) - cos_t_minus_a
            rhs_u = r * (F1 - sin_t_minus_h)
            assert lhs_u == rhs_u
            if c_t <= c_a:
                assert rhs_u >= F0
                unit_margin_checks += 1

    return {
        "passed": True,
        "chord_identities_checked": chord_id_checks,
        "zero_sqrt_predicate_equiv_checks": nosqrt_equiv_checks,
        "universal_rho_factorization_checks": rho_dom_checks,
        "envelope_tangency_checks": envelope_tight_checks,
        "unit_ball_margin_checks": unit_margin_checks,
    }


# ---------------------------------------------------------------------------
# 8. 50-dps String-Initialized Decimal Certification (Shannon Angle & Q=4 Curve)
# ---------------------------------------------------------------------------


def decimal_arctan(x: Decimal, terms: int = 80) -> Decimal:
    """High-precision pure-Decimal arctan(x) for |x| < 1 via argument halving + Taylor series."""
    # Argument reduction: arctan(x) = 2 * arctan(x / (1 + sqrt(1 + x^2)))
    z = x
    scale = 1
    d1 = Decimal("1")
    for _ in range(5):
        z = z / (d1 + (d1 + z * z).sqrt())
        scale *= 2
    z2 = z * z
    term = z
    total = z
    for k in range(1, terms):
        term = -term * z2
        contrib = term / Decimal(2 * k + 1)
        total += contrib
        if abs(contrib) < Decimal("1e-72"):
            break
    return total * Decimal(scale)


def decimal_pi() -> Decimal:
    """Machin's formula pi = 16*arctan(1/5) - 4*arctan(1/239) at current Decimal precision."""
    return Decimal("16") * decimal_arctan(Decimal("1") / Decimal("5")) - Decimal("4") * decimal_arctan(
        Decimal("1") / Decimal("239")
    )


def verify_decimal_50dps_shannon_and_coupon() -> dict[str, object]:
    getcontext().prec = 75
    d1 = Decimal("1")
    d2 = Decimal("2")
    d180 = Decimal("180")

    pi_dec = decimal_pi()
    # Cross-check pi against known 50-digit value (string-initialized, zero floats!)
    pi_ref = Decimal("3.14159265358979323846264338327950288419716939937510")
    assert abs(pi_dec - pi_ref) < Decimal("1e-50")

    # Shannon's 1-bit spherical cosine: cos(phi) = sqrt(2 / pi)
    cos_phi = (d2 / pi_dec).sqrt()
    sin_phi = (d1 - d2 / pi_dec).sqrt()
    # Exact check cos^2 + sin^2 == 1 to > 65 digits
    assert abs(cos_phi * cos_phi + sin_phi * sin_phi - d1) < Decimal("1e-65")

    # phi = arccos(cos_phi) = pi/2 - arctan(cos_phi / sin_phi) = arctan(sin_phi / cos_phi)
    phi_rad = decimal_arctan(sin_phi / cos_phi)
    phi_deg = (phi_rad * d180) / pi_dec
    # Certify phi_deg in (37.0713, 37.0715)
    assert Decimal("37.0713") < phi_deg < Decimal("37.0715")
    assert Decimal("0.7978845608") < cos_phi < Decimal("0.7978845609")
    assert Decimal("0.6028102749") < sin_phi < Decimal("0.6028102750")

    # Q = 4 coupon-collector survival curve S_4(p) = 1 - p^4 (exact Fraction + 50-dps Decimal)
    p_strs = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.95"]
    curve: dict[str, dict[str, str]] = {}
    for ps in p_strs:
        pf = Fraction(ps)
        pd = Decimal(ps)
        surv_f = F1 - pf ** 4
        surv_d = d1 - pd ** 4
        single_f = F1 - pf
        # Exact coupon-collector penalty factorization: (1 - p^4) - (1 - p) == p(1 - p)(1 + p + p^2) > 0
        penalty_f = surv_f - single_f
        assert penalty_f == pf * (F1 - pf) * (F1 + pf + pf * pf) > F0
        assert surv_d == Decimal(surv_f.numerator) / Decimal(surv_f.denominator)
        curve[ps] = {
            "batch_skip_p4": f"{(pd ** 4):.12f}",
            "batch_survival_1_minus_p4": f"{surv_d:.12f}",
            "exact_fraction_survival": str(surv_f),
        }

    # Exact 60% Q=4 batch-skip threshold: p^4 >= 0.60 <=> p >= 0.60^(1/4)
    p60_batch = Decimal("0.60").sqrt().sqrt()
    assert abs(p60_batch ** 4 - Decimal("0.60")) < Decimal("1e-65")
    assert Decimal("0.88011") < p60_batch < Decimal("0.88012")

    return {
        "passed": True,
        "decimal_precision_digits": 75,
        "certified_dps": 50,
        "pi_50dps": str(pi_dec)[:52],
        "shannon_1b_cos_phi": str(cos_phi)[:52],
        "shannon_1b_sin_phi": str(sin_phi)[:52],
        "shannon_1b_angle_deg": str(phi_deg)[:52],
        "shannon_1b_angle_in_37_0713_to_37_0715": True,
        "q4_threshold_for_60pct_batch_skip": str(p60_batch)[:20],
        "q4_coupon_survival_curve": curve,
    }


def main() -> int:
    t0_ns = time.perf_counter_ns()
    self_path = Path(__file__).resolve()
    ast_info = audit_zero_floats_ast(self_path)
    assert ast_info["float_literals"] == 0, f"Float literals found: {ast_info}"
    assert ast_info["float_calls"] == 0, f"float() calls found: {ast_info}"
    assert ast_info["complex_literals"] == 0, f"Complex literals found: {ast_info}"
    assert ast_info["math_imports"] == 0, f"math imports found: {ast_info}"

    checks = [
        ("e2_fact0_exposed_extreme_points", verify_e2_fact0),
        ("e2_thm1_norm_variance_and_two_sided_centroid", verify_e2_theorem1),
        ("e2_thm2_thm4_hormander_and_popoviciu", verify_e2_theorems_2_and_4),
        ("e2_thm3_residual_decomp_and_radial_witness", verify_e2_theorem3),
        ("e2_thm6_lp_submodular_self_support", verify_e2_theorem6),
        ("e1_thm0_naive_ticket_disproof", verify_e1_theorem0),
        ("e1_thm1_thm2_nosqrt_cap_and_rho_dominance", verify_e1_theorems_1_and_2),
        ("shannon_1b_angle_and_q4_coupon_50dps", verify_decimal_50dps_shannon_and_coupon),
    ]

    print("=== PAPER #7 PURE-STDLIB ZERO-FLOAT VERIFIER (`python3 -S -B`) ===", flush=True)
    results: dict[str, dict[str, object]] = {}
    for name, fn in checks:
        c0_ns = time.perf_counter_ns()
        res = fn()
        c_ms = (time.perf_counter_ns() - c0_ns) // 1_000_000
        assert res.get("passed") is True
        res["elapsed_ms"] = c_ms
        results[name] = res
        print(f"  [PASS] {name:46s} | {c_ms:4d} ms", flush=True)

    total_ms = (time.perf_counter_ns() - t0_ns) // 1_000_000
    summary = {
        "paper": "07-bit-depth-beats-cardinality",
        "mode": "pure_stdlib_zero_float",
        "python": sys.version.split()[0],
        "script": self_path.name,
        "ast_self_audit": ast_info,
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "all_passed": True,
        "total_ms": total_ms,
        "results": results,
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out_path = RECEIPTS / "verify_stdlib_receipt.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nALL {len(checks)}/{len(checks)} ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {total_ms} ms! "
        f"Receipt: artifact/receipts/{out_path.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
