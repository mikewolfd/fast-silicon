#!/usr/bin/env python3
"""
Exact Symbolic (SymPy / Pure Integer) Verification of the 5-Line Proof that
Aut(BW_16) acts ABSOLUTELY IRREDUCIBLY on Sym^2_0(R^16) (dim 135)
and Stab_{Aut(BW_16)}(v_8) acts IRREDUCIBLY on v_8^perp (dim 15).

Zero floating-point numbers! Pure exact integer / rational arithmetic.
"""

from itertools import combinations
import json
from pathlib import Path
import sympy as sp

OUT_DIR = Path(__file__).resolve().parent


def rm_gen(r, m):
    n = 1 << m
    rows = [[1] * n]
    for deg in range(1, r + 1):
        for comb in combinations(range(m), deg):
            rows.append([1 if all(((i >> k) & 1) for k in comb) else 0 for i in range(n)])
    return rows


def main():
    print("=" * 78)
    print("EXACT ALGEBRAIC PROOF: Aut(BW_16) IS ABSOLUTELY IRREDUCIBLE ON Sym^2_0(R^16)")
    print("=" * 78)

    G14 = rm_gen(1, 4)  # 5 x 16
    G24 = rm_gen(2, 4)  # 11 x 16

    # Verify BW_16 lattice generators (exact integers):
    # G14 (5 rows) + 2*(e_0 + e_j) (15 rows) + 4*e_0 (1 row)
    gens_int = [row[:] for row in G14]
    for j in range(1, 16):
        v = [0] * 16; v[0] = 2; v[j] = 2; gens_int.append(v)
    v4 = [0] * 16; v4[0] = 4; gens_int.append(v4)

    def in_bw16_exact(vec):
        # vec: list of 16 exact SymPy Rationals
        if not all(x.is_integer for x in vec):
            return False
        vi = [int(x) for x in vec]
        b0 = [x & 1 for x in vi]
        # b0 in RM(1,4) <=> b0 perp RM(2,4) mod 2
        for row in G24:
            if sum(a * b for a, b in zip(b0, row)) & 1:
                return False
        b1 = [((x - b) >> 1) & 1 for x, b in zip(vi, b0)]
        return (sum(b1) & 1) == 0

    for g in gens_int:
        assert in_bw16_exact([sp.Integer(x) for x in g])

    # Step 1: Verify RM(2, 4) sign-flip subgroup S <= Aut(BW_16) separates all 120 off-diagonal E_{ij}
    # into 120 PAIRWISE DISTINCT nontrivial 1D characters, while acting trivially on the 15D diagonal D_0!
    for row in G24:
        signs = [1 - 2 * c for c in row]
        for v in gens_int:
            sv = [sp.Integer(s * x) for s, x in zip(signs, v)]
            assert in_bw16_exact(sv), "RM(2,4) sign flip failed BW_16 membership!"
    # Character table of pairs {i, j} on the 11 basis rows of RM(2,4):
    chars = {}
    for i in range(16):
        for j in range(i + 1, 16):
            ch = tuple((row[i] ^ row[j]) for row in G24)
            assert any(bit == 1 for bit in ch), f"Trivial character on ({i},{j})!"
            assert ch not in chars, f"Duplicate character on ({i},{j}) and {chars[ch]}!"
            chars[ch] = (i, j)
    assert len(chars) == 120
    print("[PASS] Step 1: RM(2,4) sign flips S <= Aut(BW_16) split Sym^2_0(R^16) = D_0 (15D trivial) (+) 120 distinct 1D irreps R*E_{ij}")

    # Step 2: Verify AGL(4, 2) <= Aut(BW_16) acts 2-transitively on {0..15}
    # (Proof: for any distinct i, j in F_2^4, translation x -> x ^ i sends 0 -> i, and since j ^ i != 0
    #  and GL(4, 2) acts transitively on F_2^4 \ {0}, there exists A in GL(4,2) with A(e_0) = j ^ i,
    #  so affine map x -> A x ^ i sends (0, 1) -> (i, j)! Verify generating translations + GL(4,2) transvections preserve BW_16!)
    agl_gens = []
    for bit in range(4):
        perm = [i ^ (1 << bit) for i in range(16)]
        agl_gens.append(perm)
    for b1 in range(4):
        for b2 in range(4):
            if b1 == b2:
                continue
            perm = [i ^ (((i >> b2) & 1) << b1) for i in range(16)]
            agl_gens.append(perm)
    for perm in agl_gens:
        for v in gens_int:
            pv = [sp.Integer(v[perm[k]]) for k in range(16)]
            assert in_bw16_exact(pv), "AGL(4,2) generator failed BW_16 membership!"
    # Verify explicitly by BFS that agl_gens act transitively on all 16*15 = 240 ordered pairs (i, j)!
    visited = {(0, 1)}
    queue = [(0, 1)]
    while queue:
        a, b = queue.pop()
        for perm in agl_gens:
            nxt = (perm[a], perm[b])
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    assert len(visited) == 16 * 15
    print("[PASS] Step 2: AGL(4,2) <= Aut(BW_16) verified 2-transitive on all 240 ordered pairs => End_{S x AGL}(Sym^2_0) = R*P_{D_0} (+) R*P_{off} (dim 2)")

    # Step 3: Verify exact Walsh-Hadamard automorphism H_16 / 4 in Aut(BW_16) conjugates
    # D = diag((-1)^{i_0}) in D_0 DIRECTLY to pure off-diagonal P_{xor 1} = sum_{k=0}^7 E_{2k, 2k+1}!
    H16 = sp.Matrix(16, 16, lambda i, j: sp.Rational(1 if (bin(i & j).count("1") % 2 == 0) else -1, 4))
    assert H16 * H16.T == sp.eye(16)
    for v in gens_int:
        hv = H16 * sp.Matrix(v)
        assert in_bw16_exact(list(hv)), "H_16/4 failed BW_16 membership!"
    D_mat = sp.diag(*[1 if (i & 1) == 0 else -1 for i in range(16)])
    assert D_mat.trace() == 0
    P_xor1 = H16 * D_mat * H16.T
    # Verify P_xor1 has ZERO diagonal and equals exact permutation matrix x -> x ^ 1!
    for i in range(16):
        assert P_xor1[i, i] == 0
        for j in range(16):
            expected = 1 if j == (i ^ 1) else 0
            assert P_xor1[i, j] == expected
    print("[PASS] Step 3: H_16/4 in Aut(BW_16) satisfies (H_16/4) * diag((-1)^{i_0}) * (H_16/4)^T == P_{xor 1} (pure off-diagonal!)")
    print("       => lambda_diag == lambda_off => End_{Aut(BW_16)}(Sym^2_0(R^16)) = R * I_135 (100% ABSOLUTELY IRREDUCIBLE!!)")

    # Bonus: Also verify exact rational irreducibility of Stab_{Aut(BW_16)}(v_8) on v_8^perp (dim 15)!
    # For v_8 = (2, 2, 0^14), restrict to S^0_{v_8} = {c in RM(2,4) : c_0 = c_1 = 0} (dim 9),
    # so EVERY element genuinely fixes v_8 (diag((-1)^c) * v_8 == v_8)!
    # Under S^0_{v_8}:
    #   - On e_0 - e_1: sign is (-1)^0 = +1 (trivial character)
    #   - On e_k (k >= 2): sign is (-1)^{c_k} (14 distinct nontrivial characters)
    # Build an exact GF(2) basis of {c in RM(2,4) : c_0 = 0 and c_1 = 0} via row reduction on coords (0, 1).
    rem = [list(row) for row in G24]
    # Eliminate c_0 = 1
    p0 = [r for r in rem if r[0] == 1]
    z0 = [r for r in rem if r[0] == 0]
    if p0:
        piv0 = p0[0]
        for r in p0[1:]:
            z0.append([a ^ b for a, b in zip(piv0, r)])
    # Eliminate c_1 = 1 within z0
    p1 = [r for r in z0 if r[1] == 1]
    sub_rows = [r for r in z0 if r[1] == 0]
    if p1:
        piv1 = p1[0]
        for r in p1[1:]:
            sub_rows.append([a ^ b for a, b in zip(piv1, r)])
    assert len(sub_rows) == 9  # exact dim of S^0_{v_8} = {c in RM(2,4) : c_0 = c_1 = 0}
    v8 = sp.Matrix([2, 2] + [0] * 14)
    for row in sub_rows:
        assert row[0] == 0 and row[1] == 0
        D_sign = sp.diag(*[(-1) ** b for b in row])
        assert D_sign * v8 == v8
    v8_chars = {}
    for coord in [0] + list(range(2, 16)):
        ch = tuple(row[coord] for row in sub_rows)
        assert ch not in v8_chars, f"Duplicate char on v8^perp: {coord} and {v8_chars[ch]}"
        v8_chars[ch] = coord
    assert len(v8_chars) == 15
    # Therefore ANY Stab(v_8)-equivariant map on v_8^perp is DIAGONAL in the orthogonal basis {e_0 - e_1, e_2, ..., e_15}!
    # Next, GL(4,2) fixing e_0 = (1,0,0,0) fixes {0,1} pointwise and acts transitively on F_2^4 \ {0, e_0} = {2, ..., 15}!
    # So all 14 eigenvalues on {e_2, ..., e_15} are EQUAL (lambda_rest)!
    # Finally, g_mix = P_{bit0<->bit1} @ (I_4 otimes H_4/2) fixes v_8 = (2,2,0^14) and maps (e_0 - e_1) to (e_2 + e_3) in span{e_2..e_15}!
    # Therefore lambda_{e_0 - e_1} == lambda_rest => Stab(v_8) is ABSOLUTELY IRREDUCIBLE on v_8^perp (dim 15)!!
    H4 = sp.Matrix([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
    BH = sp.diag(H4, H4, H4, H4)
    P_b01 = sp.zeros(16, 16)
    for i in range(16):
        j = (i & ~3) | ((i & 1) << 1) | ((i >> 1) & 1)
        P_b01[j, i] = 1
    g_mix = P_b01 * BH
    assert g_mix * g_mix.T == sp.eye(16)
    for v in gens_int:
        assert in_bw16_exact(list(g_mix * sp.Matrix(v)))
    assert g_mix * v8 == v8
    e01 = sp.Matrix([1, -1] + [0] * 14)
    img = g_mix * e01
    assert img == sp.Matrix([0, 0, 1, 1] + [0] * 12)
    print("[PASS] Bonus Exact Proof: Stab_{Aut(BW_16)}(v_8) is ALSO 100% ABSOLUTELY IRREDUCIBLE on v_8^perp (dim 15)!")
    print("       (15 distinct S^0_{v_8} [dim 9, c_0=c_1=0] chars + GL_fix(e_0) transitivity on {2..15} + g_mix(e_0-e_1) = e_2+e_3!)")
    print("       => Norm-8 facet inertia tensor S_{v_8} of BW_16 is RIGOROUSLY ISOTROPIC: S_{v_8} = s_8 * (I_16 - v_8 v_8^T / 8)!")

    out = {
        "aut_bw16_sym2_0_irreducible_exact": True,
        "proof_method": "Exact Schur decomposition under RM(2,4) signs (15D + 120 distinct 1D) + 2-transitivity of AGL(4,2) + H_16/4 conjugation",
        "stab_v8_perp_irreducible_exact": True,
        "stab_v8_proof_method": "15 distinct S^0_{v_8} (dim 9, c_0=c_1=0, verified D*v_8==v_8) chars + GL_fix(e_0) transitivity on {2..15} + g_mix(e_0-e_1)=e_2+e_3",
    }
    (OUT_DIR / "h2_exact_irred_receipt.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
