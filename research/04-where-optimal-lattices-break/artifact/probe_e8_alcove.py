#!/usr/bin/env python3
"""Quick Phase-1 probe: inspect Bourbaki E_8 alcove vertices, Gram matrix, and rough p_*(E_8)."""

from fractions import Fraction
import numpy as np


def mat_inv_det_frac(M):
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        det *= pv
        inv_pv = Fraction(1) / pv
        A[col] = [x * inv_pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][c] - fac * A[col][c] for c in range(2 * n)]
    return [row[n:] for row in A], det


def dot_frac(u, v):
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def get_e8_f0():
    half = Fraction(1, 2)
    A = [
        [half, -half, -half, -half, -half, -half, -half, half],
        [Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0)],
    ]
    A_inv, _ = mat_inv_det_frac(A)
    Omega = [[A_inv[r][i] for r in range(8)] for i in range(8)]
    marks = [2, 3, 4, 6, 5, 4, 3, 2]
    V_nz = [[Omega[i][c] / marks[i] for c in range(8)] for i in range(8)]
    return V_nz


def main():
    V = get_e8_f0()
    print("F_0 vertices v_1..v_8 and squared norms:")
    for i, v in enumerate(V, 1):
        n2 = dot_frac(v, v)
        print(f"  v_{i}: {[str(c) for c in v]}  |  ||v_{i}||^2 = {n2} = {float(n2):.6f}")

    # Fast Dirichlet(1^8) MC on F_0 (1,000,000 points) to locate p_*(E_8) roughly!
    V_np = np.array([[float(c) for c in row] for row in V], dtype=np.float64)
    rng = np.random.default_rng(42)
    N = 1_000_000
    X = rng.exponential(scale=1.0, size=(N, 8))
    T = X / X.sum(axis=1, keepdims=True)
    Z = T @ V_np  # (N, 8)
    r2 = np.sum(Z * Z, axis=1)  # in [0.5, 1.0]
    print(f"\nMC sanity (N={N}): r2 min={r2.min():.6f}, max={r2.max():.6f}, mean={r2.mean():.8f} (exact 929/1296={929/1296:.8f})")

    print("\nRough scan of M_p / M_{p-2} vs threshold 8/9 = 0.88888889:")
    for p in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30, 35, 40, 50, 60, 80, 100]:
        mp = np.mean(r2 ** (p / 2.0))
        mpm2 = np.mean(r2 ** ((p - 2) / 2.0))
        ratio = mp / mpm2
        kp = (p / 70.0) * (8.0 * mpm2 - 9.0 * mp)
        print(f"  p={p:3d}: M_p={mp:.6e}, M_p/M_{{p-2}}={ratio:.7f}, kappa_p={kp:+.6e}, c_p={kp/8:+.6e}")


if __name__ == "__main__":
    main()
