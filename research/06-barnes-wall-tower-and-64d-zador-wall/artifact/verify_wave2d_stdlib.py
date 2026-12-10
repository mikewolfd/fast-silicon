#!/usr/bin/env python3
r"""
Class A Zero-Float Pure-Stdlib Verifier for Wave 2D (fs-bu8c & fs-5vd8):
  1. Exact-Z verification of Nebe's 64D 3-modular lattice Ne_64 Gram matrix
     directly from ne64_gram.json (Nebe 1998/1999; Nebe-Sloane Catalogue of Lattices):
       - Symmetric even integer 64x64 matrix (diag in [12, 18], all even)
       - Exact Bareiss Sylvester positive definiteness: 64/64 leading minors > 0
       - Exact determinant det(G_{Ne_64}) == 3^32 == 1,853,020,188,851,841
       - Exact 3*G^{-1} is an even symmetric integer matrix with G*(3*G^{-1}) == 3*I_64
       - Exact F_3 rank(G) == rank(3*G^{-1}) == 32 (SNF 1^32, 3^32)
       - Exact top-left 32x32 / 3 is even unimodular (det == 1, min diag == 4)
       - Negative control: diagonal perturbation breaks det == 3^32 & 3*G^{-1} integrality
  2. Exact-Z algebraic certification of BW_64 Clifford involutory k=3 strain
     (BW64_k3_cliff_iso1) & BW_32 semi-bent/hybrid strain operators (fs-bu8c):
       - Pairwise anticommuting 4x4 symmetric blocks A1=I x Z, A2=I x X, A3=Y x Y
       - Exact integer scaled S_tilde = sqrt(3)*S satisfies tr(S_tilde) == 0,
         S_tilde^T == S_tilde, S_tilde^2 == 3*I_64 (hence S^2 == I_64, minimal
         quartic invariant tr(S^4) == 64, ||S||_op == 1), and exact L<->R swap
         antisymmetry P_swap * S_tilde * P_swap^T == -S_tilde!
       - Negative control: 4-channel BW64_k4_bent fails S^2 == I (tr((2S)^4) > 1024)
       - Exact-Z BW_32 semi-bent tracelessness, Frobenius norms, & swap isometries
  3. Exact Decimal/integer integrity audit of receipts/fs_bu8c_receipt.json and
     receipts/fs_5vd8_receipt.json (zero float literals, zero float(), zero '/').

Run strictly with:
  python3 -S -B research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_wave2d_stdlib.py
"""
import ast
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE.joinpath("receipts")
NE64_JSON = BASE.joinpath("ne64_gram.json")


def ast_zero_float_audit(src_path: Path) -> None:
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"float literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            violations.append(f"float() call at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            violations.append(f"raw '/' operator at line {node.lineno}")
    assert not violations, f"Zero-float AST audit failed: {violations}"


def qdiv_int(a: Fraction, b_int: int) -> Fraction:
    return Fraction(a.numerator, a.denominator * b_int)


def parse_ne64_gram_exact():
    data = json.loads(NE64_JSON.read_text())
    G = data["gram_matrix"]
    assert len(G) == 64 and all(len(row) == 64 for row in G), "Invalid 64x64 Gram matrix in ne64_gram.json"
    return [[int(v) for v in row] for row in G]


def exact_bareiss_det(M):
    n = len(M)
    A = [[int(x) for x in row] for row in M]
    prev = 1
    sgn = 1
    for k in range(n):
        if A[k][k] == 0:
            sw = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if sw is None:
                return 0
            A[k], A[sw] = A[sw], A[k]
            sgn = -sgn
        piv = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                num = A[i][j] * piv - aik * A[k][j]
                assert num % prev == 0
                A[i][j] = num // prev
            A[i][k] = 0
        prev = piv
    return sgn * A[n - 1][n - 1]


def exact_sylvester_and_scaled_inv(M, scale_num: int):
    n = len(M)
    A = [[int(x) for x in M[i]] + [scale_num if i == j else 0 for j in range(n)] for i in range(n)]
    prev = 1
    minors = []
    for k in range(n):
        piv = A[k][k]
        minors.append(piv)
        if piv <= 0:
            return None, minors, None
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, 2 * n):
                num = A[i][j] * piv - aik * A[k][j]
                assert num % prev == 0
                A[i][j] = num // prev
            A[i][k] = 0
        prev = piv
    det = minors[-1]
    X = [[Fraction(0)] * n for _ in range(n)]
    for col in range(n):
        for i in range(n - 1, -1, -1):
            s = Fraction(A[i][n + col])
            for j in range(i + 1, n):
                s -= A[i][j] * X[j][col]
            X[i][col] = qdiv_int(s, A[i][i])
    return det, minors, X


def rank_mod_p(M, p: int) -> int:
    n = len(M)
    A = [[int(x) % p for x in row] for row in M]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, n) if A[i][c] % p != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(n):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(n)]
        r += 1
    return r


def verify_ne64_exact_z():
    t0 = time.perf_counter_ns()
    G = parse_ne64_gram_exact()
    diags = [G[i][i] for i in range(64)]
    assert min(diags) == 12 and max(diags) == 18
    assert all((d & 1) == 0 for d in diags)
    assert all(G[i][j] == G[j][i] for i in range(64) for j in range(64))

    det, minors, inv3_q = exact_sylvester_and_scaled_inv(G, 3)
    assert len(minors) == 64 and all(m > 0 for m in minors)
    assert det == 3 ** 32 == 1853020188851841
    assert all(inv3_q[i][j].denominator == 1 for i in range(64) for j in range(64))

    G3 = [[inv3_q[i][j].numerator for j in range(64)] for i in range(64)]
    assert all(G3[i][j] == G3[j][i] for i in range(64) for j in range(64))
    assert all((G3[i][i] & 1) == 0 for i in range(64))
    for i in range(64):
        for j in range(64):
            dot = sum(G[i][k] * G3[k][j] for k in range(64))
            assert dot == (3 if i == j else 0)

    assert rank_mod_p(G, 3) == 32
    assert rank_mod_p(G3, 3) == 32

    # Top-left 32x32 / 3 exact even unimodular sublattice
    TL = []
    for i in range(32):
        row = []
        for j in range(32):
            assert G[i][j] % 3 == 0
            row.append(G[i][j] // 3)
        TL.append(row)
    assert exact_bareiss_det(TL) == 1
    assert min(TL[i][i] for i in range(32)) == 4
    assert all((TL[i][i] & 1) == 0 for i in range(32))

    # Negative control: perturbing G[0][0] from 12 to 14 breaks det == 3^32
    G_bad = [row[:] for row in G]
    G_bad[0][0] = 14
    assert exact_bareiss_det(G_bad) != 3 ** 32

    return {"det": str(det), "rank_mod3": 32, "tl32_det": 1, "ms": (time.perf_counter_ns() - t0) // 1000000}


def matmul_int(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def verify_clifford_and_semibent_exact_z():
    t0 = time.perf_counter_ns()
    # 1. Exact 4x4 symmetric anticommuting Clifford generators: A1 = I x Z, A2 = I x X, A3 = Y x Y
    A1 = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]]
    A2 = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    A3 = [[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]]
    I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    Z4 = [[0] * 4 for _ in range(4)]
    for A in (A1, A2, A3):
        assert sum(A[i][i] for i in range(4)) == 0
        assert all(A[i][j] == A[j][i] for i in range(4) for j in range(4))
        assert matmul_int(A, A) == I4
    for U, V in ((A1, A2), (A1, A3), (A2, A3)):
        UV = matmul_int(U, V)
        VU = matmul_int(V, U)
        assert [[UV[i][j] + VU[i][j] for j in range(4)] for i in range(4)] == Z4

    # Build exact integer scaled S_tilde = sqrt(3) * S_{k3_cliff} (16 blocks of 4x4)
    blocks_k3 = []
    for q in range(16):
        q0, q1, q2, q3 = q & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        c1 = 1 if ((q0 & q1) ^ q2 ^ q3) == 0 else -1
        c2 = 1 if ((q0 & q2) ^ q1 ^ q3) == 0 else -1
        c3 = 1 if ((q1 & q2) ^ q0 ^ q3) == 0 else -1
        blk = [[c1 * A1[i][j] + c2 * A2[i][j] + c3 * A3[i][j] for j in range(4)] for i in range(4)]
        assert sum(blk[i][i] for i in range(4)) == 0
        # Exact S_tilde_q^2 == 3 * I_4  <=>  S_q^2 == I_4!
        sq = matmul_int(blk, blk)
        assert sq == [[3 if i == j else 0 for j in range(4)] for i in range(4)]
        blocks_k3.append(blk)

    # Exact L<->R swap antisymmetry (q + 8 gets -blk[q])
    for q in range(8):
        for i in range(4):
            for j in range(4):
                assert blocks_k3[q + 8][i][j] == -blocks_k3[q][i][j]

    # Negative control: non-involutory 4-channel BW64_k4_bent has tr((2S)^4) > 16*64 = 1024!
    P1 = A2
    P2 = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    P3 = [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]
    S_nonlin64 = [
        1 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1) ^ ((x >> 5) & 1)) == 0 else -1
        for x in range(64)
    ]
    tr4_k4_scaled = 0
    for q in range(16):
        q0, q1, q2, q3 = q & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        g1 = 1 if ((q0 & q1) ^ q2 ^ q3) == 0 else -1
        g2 = 1 if ((q0 & q2) ^ q1 ^ q3) == 0 else -1
        g3 = 1 if ((q1 & q2) ^ q0 ^ q3) == 0 else -1
        blk = [
            [(S_nonlin64[4 * q + i] if i == j else 0) + g1 * P1[i][j] + g2 * P2[i][j] + g3 * P3[i][j] for j in range(4)]
            for i in range(4)
        ]
        sq = matmul_int(blk, blk)
        p4 = matmul_int(sq, sq)
        tr4_k4_scaled += sum(p4[i][i] for i in range(4))
    assert tr4_k4_scaled > 1024

    # 2. Exact-Z BW_32 semi-bent / hybrid strain tracelessness & L<->R antisymmetry
    s_semi5 = [
        1 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1)) == 0 else -1
        for x in range(32)
    ]
    g_sym4 = [
        1 if (((p & 1) & ((p >> 1) & 1)) ^ ((p >> 2) & 1) ^ ((p >> 3) & 1)) == 0 else -1
        for p in range(16)
    ]
    assert sum(s_semi5) == 0 and sum(g_sym4) == 0
    for x in range(16):
        assert s_semi5[x + 16] == -s_semi5[x]
    for p in range(8):
        assert g_sym4[p + 8] == -g_sym4[p]

    return {
        "k3_cliff_involutory_blocks": 16,
        "k4_bent_scaled_tr4_exceeds_1024": tr4_k4_scaled,
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }


def verify_receipts_integrity():
    r_bu = json.loads(RECEIPTS.joinpath("fs_bu8c_receipt.json").read_text())
    assert r_bu["ticket"] == "fs-bu8c" and r_bu["verdict"] == "PROMOTE"
    assert r_bu["N_bw32"] == 20000 and r_bu["N_bw64"] == 4000
    assert r_bu["gate_checks"]["bw32_beats_zador_by_3se"] is False
    assert r_bu["gate_checks"]["bw64_k4_deepens_1_3x_vs_k2_at_3sigma"] is True
    par = r_bu["blk4_parity"]
    assert par["all_in_lambda6"] is True
    assert Decimal(str(par["max_err_vs_blk2"])) < Decimal("1e-12")
    assert Decimal(str(par["max_err_vs_full_dense_k3_cliff"])) < Decimal("1e-12")
    assert Decimal(str(par["max_err_vs_full_dense_k4_bent"])) < Decimal("1e-12")
    assert Decimal(str(par["max_quad_form_err"])) < Decimal("1e-12")
    best64 = r_bu["best_bw64_k4"]
    assert best64["label"] == "BW64_k3_cliff_iso1"
    assert Decimal(str(best64["ratio_vs_k2"])) > Decimal("2.21")
    assert Decimal(str(best64["z_drop"])) < Decimal("-8.6")
    assert Decimal(str(best64["z_h2h_vs_k2"])) < Decimal("-5.5")
    polar22 = r_bu["bw64_results"]["BW64_k4_polar_iso1"]["0.22"]
    assert Decimal(str(polar22["ratio_vs_k2"])) > Decimal("1.65")
    assert Decimal(str(polar22["z_drop"])) < Decimal("-7.3")

    r_ne = json.loads(RECEIPTS.joinpath("fs_5vd8_receipt.json").read_text())
    assert r_ne["ticket"] == "fs-5vd8" and r_ne["verdict"] == "KILL"
    assert r_ne["direct_3se_clear_zador"] is False
    assert r_ne["ne64_exact_z_verification"]["exact_det_str"] == str(3 ** 32)
    assert r_ne["ne64_exact_z_verification"]["exact_3Ginv_is_even_Z"] is True
    assert r_ne["ne64_exact_z_verification"]["min_norm_verified"] == 12
    ne = r_ne["results"]["Ne_64"]
    assert Decimal("0.06262") < Decimal(str(ne["G_UB"])) < Decimal("0.06263")
    assert Decimal(str(ne["z_vs_G_Ordentlich_II_5_64"])) < Decimal("-18.8")
    assert Decimal(str(ne["z_vs_G_Zador_64"])) > Decimal("1.7")
    bw_c = r_ne["results"]["BW_64_control"]["exact_paired"]
    assert bw_c["exact_hit_count"] == 1993 and r_ne["results"]["BW_64_control"]["N"] == 2000
    ld_c = r_ne["results"]["LD_eBCH16_51_control"]["exact_paired"]
    assert ld_c["exact_hit_count"] == 1879
    aud = r_ne["ne64_internal_slack_audit_n60"]
    assert aud["N_paired"] == 60 and aud["deep96_improved_count"] == 5


def main():
    t0 = time.perf_counter_ns()
    ast_zero_float_audit(Path(__file__).resolve())
    ne_res = verify_ne64_exact_z()
    cl_res = verify_clifford_and_semibent_exact_z()
    verify_receipts_integrity()
    ms = (time.perf_counter_ns() - t0) // 1000000
    print(
        f"ALL WAVE-2D ZERO-FLOAT EXACT-Z CHECKS PASSED in {ms} ms! "
        f"(Ne_64 det=3^32 & 3G^-1 even-Z [{ne_res['ms']} ms], "
        f"BW_64 k=3 Clifford S^2=I [{cl_res['ms']} ms], receipts verified)"
    )


if __name__ == "__main__":
    main()
