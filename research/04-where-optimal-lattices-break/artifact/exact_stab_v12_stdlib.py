#!/usr/bin/env python3
"""
Standalone Zero-Dependency, Zero-Float Proof of Proposition 4.1(c):
  Stab_{Aut(BW_16)}(v_12) acts ABSOLUTELY IRREDUCIBLY on v_12^perp (dim 15),
  forcing the norm-12 facet inertia tensor S_{v_12} to be STRICTLY ISOTROPIC:
    S_{v_12} = s_12 * (I_16 - v_12 v_12^T / 12).

Trust base: Python standard library ONLY (`python3 -S`), pure `fractions.Fraction`.
Zero floats, zero third-party packages!
"""
import json
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def rm_gen(r, m):
    n = 1 << m
    rows = [[1] * n]
    for deg in range(1, r + 1):
        for comb in combinations(range(m), deg):
            rows.append([1 if all(((i >> k) & 1) for k in comb) else 0 for i in range(n)])
    return rows


def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def matT(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def matvec(A, v):
    return [sum(row[j] * v[j] for j in range(len(v))) for row in A]


def main():
    t0 = time.time()
    G14 = rm_gen(1, 4)
    G24 = rm_gen(2, 4)

    gens_int = [row[:] for row in G14]
    for j in range(1, 16):
        v = [0] * 16; v[0] = 2; v[j] = 2; gens_int.append(v)
    v4 = [0] * 16; v4[0] = 4; gens_int.append(v4)

    def in_bw16_exact(vec_frac):
        for x in vec_frac:
            if x.denominator != 1:
                return False
        vi = [x.numerator for x in vec_frac]
        b0 = [x & 1 for x in vi]
        for row in G24:
            if sum(a * b for a, b in zip(b0, row)) & 1:
                return False
        b1 = [((x - b) >> 1) & 1 for x, b in zip(vi, b0)]
        return (sum(b1) & 1) == 0

    for g in gens_int:
        assert in_bw16_exact([Fraction(x) for x in g])

    cert = json.loads((OUT_DIR / "stab_v12_4gens.json").read_text())
    v12 = cert["v12"]
    scale = cert["scale"]
    v12_q = [Fraction(x) for x in v12]
    assert in_bw16_exact(v12_q)
    assert sum(x * x for x in v12) == 12

    I16 = [[Fraction(1 if i == j else 0) for j in range(16)] for i in range(16)]
    stab_mats = [
        [[Fraction(val, scale) for val in row] for row in mat]
        for mat in cert["generators_4S"]
    ]
    assert len(stab_mats) == 4

    # 1. Verify EVERY generator S_k is exact orthogonal, preserves BW_16 on ALL 21 generators, and fixes v12!
    for k, S in enumerate(stab_mats):
        assert matmul(S, matT(S)) == I16, f"S_{k+1} not orthogonal!"
        assert matvec(S, v12_q) == v12_q, f"S_{k+1} does not fix v12!"
        for g in gens_int:
            assert in_bw16_exact(matvec(S, [Fraction(x) for x in g])), f"S_{k+1} does not preserve BW_16!"

    # 2. Solve exact Q-linear system on Sym^2(R^16) (136 unknowns):
    #      M * v12 = 0  and  S_k * M - M * S_k = 0  (k = 1..4)
    var_idx = {}
    cnt = 0
    for i in range(16):
        for j in range(i, 16):
            var_idx[(i, j)] = var_idx[(j, i)] = cnt
            cnt += 1
    assert cnt == 136

    pivots = {}

    def add_eq(row):
        r = row[:]
        for pc in sorted(pivots.keys()):
            fac = r[pc]
            if fac != 0:
                prow = pivots[pc]
                r = [r[j] - fac * prow[j] for j in range(136)]
        for c in range(136):
            if r[c] != 0:
                pv = r[c]
                if pv != 1:
                    r = [x / pv for x in r]
                pivots[c] = r
                return True
        return False

    for i in range(16):
        row = [Fraction(0)] * 136
        for j in range(16):
            if v12_q[j] != 0:
                row[var_idx[(i, j)]] += v12_q[j]
        add_eq(row)
    ranks = [len(pivots)]

    for S in stab_mats:
        for i in range(16):
            for j in range(16):
                row = [Fraction(0)] * 136
                for l in range(16):
                    if S[i][l] != 0:
                        row[var_idx[(l, j)]] += S[i][l]
                    if S[l][j] != 0:
                        row[var_idx[(i, l)]] -= S[l][j]
                if any(x != 0 for x in row):
                    add_eq(row)
        ranks.append(len(pivots))

    assert len(pivots) == 135, f"Expected exact rank 135, got {len(pivots)}"
    # Back-substitute to full RREF and verify unique nullspace vector == R * (I_16 - v12 v12^T / 12)!
    piv_cols = sorted(pivots.keys())
    free_cols = [c for c in range(136) if c not in pivots]
    assert len(free_cols) == 1
    for pc in reversed(piv_cols):
        prow = pivots[pc]
        for pc2 in piv_cols:
            if pc2 < pc and pivots[pc2][pc] != 0:
                fac = pivots[pc2][pc]
                pivots[pc2] = [pivots[pc2][j] - fac * prow[j] for j in range(136)]
    fc = free_cols[0]
    sol = [Fraction(0)] * 136
    sol[fc] = Fraction(1)
    for pc in piv_cols:
        sol[pc] = -pivots[pc][fc]

    P_perp = [[Fraction(1 if i == j else 0) - v12_q[i] * v12_q[j] / 12 for j in range(16)] for i in range(16)]
    ratio = sol[var_idx[(0, 0)]] / P_perp[0][0]
    for i in range(16):
        for j in range(i, 16):
            assert sol[var_idx[(i, j)]] == ratio * P_perp[i][j]

    elapsed = time.time() - t0
    print(f"[PASS] Proposition 4.1(c) CERTIFIED (python3 -S, ZERO third-party packages, ZERO floats, {elapsed:.3f}s)!")
    print(f"       Rank progression (M*v12=0, +S1, +S2, +S3, +S4): {ranks} (exact 135/136!)")
    print(f"       Unique Stab(v_12)-invariant symmetric tensor on v_12^perp = R * (I_16 - v_12 v_12^T / 12)")
    print(f"       ==> S_{{v_12}} IS RIGOROUSLY ISOTROPIC (ZERO ANISOTROPY)!")


if __name__ == "__main__":
    main()
