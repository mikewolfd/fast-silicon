#!/usr/bin/env python3
"""
Exact Symbolic Verification (SymPy) of the Universal Multi-Shell L^p Lattice Curvature Theorem:
  1. Explicit orthonormal basis {E_alpha}_{alpha=1}^D of Sym^2_0(R^n) for n = 2, 3, 4, 8:
       (a) sum_alpha (z^T E_alpha z)^2 == ((n-1)/n) * ||z||^4  identically in Q[z_1..z_n]
       (b) sum_alpha (E_alpha v)_a (E_alpha v)_b == (1/2)||v||^2 delta_ab + (1/2 - 1/n) v_a v_b
           identically in Q[v_1..v_n]
  2. Exact symbolic assembly of E_p''(0) = I_int + I_bdry => kappa_p(Lambda) in Q(n, p, E_p, E_{p-2}, rho2_bar),
     and exact symbolic parity check at p = 2 against Paper #1 Theorem 2!
  3. Exact symbolic facet form equivalence:
     kappa_p(Lambda) == (p / (n*(n-1)*(n+2))) * sum_v rho_v * int_{F_v^0} ||x||^{p-2} [(n-1) rho_v^2 - (n+1) ||y||^2] dS!
"""

import json
import time
from pathlib import Path
import sympy as sp

OUT_DIR = Path(__file__).resolve().parent


def orthonormal_sym2_0_basis(n):
    """Exact symbolic orthonormal basis of Sym^2_0(R^n) (dim D = (n-1)(n+2)/2)."""
    basis = []
    # n-1 diagonal Helmert vectors
    for k in range(1, n):
        M = sp.zeros(n, n)
        norm = sp.sqrt(k * (k + 1))
        for i in range(k):
            M[i, i] = sp.Integer(1) / norm
        M[k, k] = -sp.Integer(k) / norm
        basis.append(M)
    # n(n-1)/2 off-diagonal symmetric matrices
    inv_rt2 = sp.Integer(1) / sp.sqrt(2)
    for i in range(n):
        for j in range(i + 1, n):
            M = sp.zeros(n, n)
            M[i, j] = inv_rt2
            M[j, i] = inv_rt2
            basis.append(M)
    D = (n - 1) * (n + 2) // 2
    assert len(basis) == D
    # Verify orthonormality and tracelessness
    for a in range(D):
        assert sp.simplify(basis[a].trace()) == 0
        for b in range(a, D):
            ip = sp.simplify((basis[a] * basis[b]).trace())
            assert ip == (1 if a == b else 0), f"Not orthonormal at n={n}, ({a},{b}): {ip}"
    return basis


def verify_parseval_identities():
    checked = []
    for n in [2, 3, 4, 8]:
        basis = orthonormal_sym2_0_basis(n)
        D = len(basis)
        z = sp.Matrix(sp.symbols(f"z1:{n+1}", real=True))
        z2 = sum(zi ** 2 for zi in z)

        # Identity (a): sum_alpha (z^T E_alpha z)^2 == ((n-1)/n) * ||z||^4
        lhs_a = sp.expand(sum((z.T * E * z)[0] ** 2 for E in basis))
        rhs_a = sp.expand(sp.Rational(n - 1, n) * (z2 ** 2))
        assert sp.expand(lhs_a - rhs_a) == 0, f"Identity (a) failed at n={n}"

        # Identity (b): sum_alpha (E_alpha z)(E_alpha z)^T == (1/2)||z||^2 I + (1/2 - 1/n) z z^T
        lhs_b = sp.zeros(n, n)
        for E in basis:
            Ez = E * z
            lhs_b += Ez * Ez.T
        rhs_b = sp.Rational(1, 2) * z2 * sp.eye(n) + (sp.Rational(1, 2) - sp.Rational(1, n)) * (z * z.T)
        for i in range(n):
            for j in range(n):
                assert sp.expand(lhs_b[i, j] - rhs_b[i, j]) == 0, f"Identity (b) failed at n={n}, ({i},{j})"
        checked.append({"n": n, "D": D, "identity_a": True, "identity_b": True})
        print(f"  [PASS] n={n} (D={D:2d}): Both Frobenius-projector Parseval identities verified identically in Q[z_1..z_{n}]!")
    return checked


def verify_theorem_algebra():
    n, p = sp.symbols("n p", positive=True)
    Ep, Epm2, rho2 = sp.symbols("E_p E_{p-2} rho2_bar", real=True)
    D = (n - 1) * (n + 2) / 2

    # 1. Interior contribution to E_p''(0) / tr(A^2):
    #    I_int = (2p/n) E_p + p(p-2) * ((n-1)/(n*D)) E_p
    lam_int = (n - 1) / (n * D) * Ep
    assert sp.simplify(lam_int - 2 * Ep / (n * (n + 2))) == 0
    I_int = (2 * p / n) * Ep + p * (p - 2) * lam_int
    assert sp.simplify(I_int - 2 * p * (n + p) / (n * (n + 2)) * Ep) == 0

    # 2. Boundary contribution to E_p''(0) / tr(A^2):
    #    sum_v rho_v tr(S_v^{(p)}) = (n + p) E_p - (n + p - 2) rho2_bar E_{p-2}
    sum_rho_trS = (n + p) * Ep - (n + p - 2) * rho2 * Epm2
    lam_bdry = sum_rho_trS / D
    I_bdry = -2 * p * lam_bdry

    # 3. kappa_p = (1/2) * (I_int + I_bdry)
    kappa_p = sp.simplify((I_int + I_bdry) / 2)
    kappa_closed = (p * (n + 1) * (n + p) / (n * (n - 1) * (n + 2))) * (
        (2 * n * (n + p - 2) / ((n + 1) * (n + p))) * rho2 * Epm2 - Ep
    )
    assert sp.simplify(kappa_p - kappa_closed) == 0
    print(f"  [PASS] Exact symbolic assembly: kappa_p = {sp.factor(kappa_p)}")

    # 4. Exact p = 2 reduction to Paper #1 Theorem 2!
    G = sp.Symbol("G", real=True)
    c2_from_lp = sp.simplify((kappa_closed / n).subs({p: 2, Epm2: 1, Ep: n * G}))
    c2_paper1 = (2 * (n + 1) / (n * (n - 1))) * ((2 * n / ((n + 1) * (n + 2))) * rho2 - G)
    assert sp.simplify(c2_from_lp - c2_paper1) == 0
    print(f"  [PASS] Exact p = 2 parity: c_2(Lambda) == Paper #1 Theorem 2 identically!")

    # Check E_8 and A_2 exact values at p = 2!
    c2_e8 = sp.simplify(c2_from_lp.subs({n: 8, rho2: sp.Rational(1, 2), G: sp.Rational(929, 12960)}))
    assert c2_e8 == sp.Rational(223, 40320)
    c2_a2 = sp.simplify(c2_from_lp.subs({n: 2, rho2: 1 / (2 * sp.sqrt(3)), G: 5 / (36 * sp.sqrt(3))}))
    assert sp.simplify(c2_a2 - 1 / (12 * sp.sqrt(3))) == 0
    print(f"  [PASS] Exact substitutions: c_2(E_8) = {c2_e8}, c_2(A_2) = {c2_a2}")

    # 5. Facet-integral form equivalence!
    #    Substitute E_p = I_p / (n + p), rho2_bar * E_{p-2} = R_{p-2} / (n + p - 2)
    #    where I_p = sum_v rho_v int_{F_v^0} ||x||^p dS, R_{p-2} = sum_v rho_v^3 int_{F_v^0} ||x||^{p-2} dS
    Ip, Rpm2 = sp.symbols("I_p R_{p-2}", real=True)
    kappa_facet = sp.simplify(kappa_closed.subs({Ep: Ip / (n + p), rho2 * Epm2: Rpm2 / (n + p - 2)}))
    target_facet = (p / (n * (n - 1) * (n + 2))) * (2 * n * Rpm2 - (n + 1) * Ip)
    assert sp.simplify(kappa_facet - target_facet) == 0
    print(f"  [PASS] Exact facet-integral form: kappa_p = (p/(n(n-1)(n+2))) * [2n R_{{p-2}} - (n+1) I_p]!")

    return {
        "c2_e8_exact": str(c2_e8),
        "c2_a2_exact": str(c2_a2),
        "p2_parity_exact": True,
        "facet_form_exact": True,
    }


def main():
    t0 = time.time()
    print("=" * 84)
    print("EXACT SYMBOLIC VERIFICATION OF UNIVERSAL MULTI-SHELL L^p CURVATURE THEOREM")
    print("=" * 84)
    parseval = verify_parseval_identities()
    alg = verify_theorem_algebra()
    out = {"parseval_checks": parseval, "algebra_checks": alg, "wall_seconds": round(time.time() - t0, 3)}
    (OUT_DIR / "p3_symbolic_theorem_receipt.json").write_text(json.dumps(out, indent=2))
    print(f"\nAll exact symbolic identities PASSED in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
