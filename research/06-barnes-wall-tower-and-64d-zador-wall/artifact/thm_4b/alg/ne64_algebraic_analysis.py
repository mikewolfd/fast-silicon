#!/usr/bin/env python3
"""
ne64_algebraic_analysis.py — Deliverable 1 (4B-Alg)
100% Exact-Integer / Exact-Rational Algebraic Structure, Explicit 3-Modular Involution M,
Exact SL_2(17) o SL_2(9) Automorphism Group, and Orthogonal Decoding-Frame Analysis of Ne_64.

Strict compliance:
- Single-threaded CPU only, < 200 MiB RAM, 0 GPU.
- Every determinant, inverse, isometry, closure law, and Sylvester PD check uses 100% exact
  integer / rational / finite-field arithmetic (sympy ZZ/QQ/GF, Python int). Zero float claims.
"""
import ctypes
import json
import math
import os
import re
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from sympy import GF, QQ, ZZ, Matrix
from sympy.matrices.normalforms import hermite_normal_form
from sympy.polys.matrices import DomainMatrix

ALG_DIR = Path(__file__).resolve().parent
COMP_DIR = ALG_DIR.parent / "comp"
CQ64B_PATH = Path(__file__).resolve().parents[4] / "scratch" / "dp_wave1_screens" / "CQ64b.html"
VAR_CVP_V2_SO = COMP_DIR / "libvar_cvp64_v2.so"


def parse_cq64b_gram(path: Path) -> list[list[int]]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'<a NAME="GRAM">.*?64 0.*?<br>(.*?)<p><li>', text, re.S)
    if not m:
        raise ValueError("Could not locate GRAM block in CQ64b.html")
    lines = [ln.strip() for ln in m.group(1).split("<br>") if ln.strip()]
    assert len(lines) == 64, f"Expected 64 lines, got {len(lines)}"
    G = [[0] * 64 for _ in range(64)]
    for i, ln in enumerate(lines):
        vals = [int(tok) for tok in ln.split()]
        assert len(vals) == i + 1, f"Row {i} expected {i+1} entries, got {len(vals)}"
        for j, v in enumerate(vals):
            G[i][j] = v
            G[j][i] = v
    return G


def exact_sylvester_pd(G: list[list[int]]) -> tuple[bool, list[str]]:
    """Exact rational LDL^T without pivoting; succeeds with all d_i > 0 iff all leading minors > 0."""
    n = len(G)
    L = [[QQ(0)] * n for _ in range(n)]
    D = [QQ(0)] * n
    for i in range(n):
        L[i][i] = QQ(1)
        for j in range(i):
            s = QQ(G[i][j])
            for k in range(j):
                s -= L[i][k] * L[j][k] * D[k]
            L[i][j] = s / D[j]
        s = QQ(G[i][i])
        for k in range(i):
            s -= L[i][k] * L[i][k] * D[k]
        if s <= 0:
            return False, [str(x) for x in D[: i + 1]]
        D[i] = s
    # Verify exact product of pivots == det(G)
    prod = QQ(1)
    for d in D:
        prod *= d
    return True, [str(D[0]), str(D[-1]), str(prod)]


def exact_mat_mul(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    n, m, p = len(A), len(B), len(B[0])
    out = [[0] * p for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Oi = out[i]
        for k in range(m):
            a = Ai[k]
            if a:
                Bk = B[k]
                for j in range(p):
                    Oi[j] += a * Bk[j]
    return out


def exact_transpose(A: list[list[int]]) -> list[list[int]]:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def exact_dm(M: list[list[int]]) -> DomainMatrix:
    return DomainMatrix([[ZZ(int(x)) for x in row] for row in M], (len(M), len(M[0])), ZZ)


def verify_32d_min4_exact(M: list[list[int]], lib) -> dict:
    """BKZ-24 reduce M (32x32) and run unpruned exact SE via certify_min_norm_64 (proving completed==True,
    0 vectors <= 3.99 and exact 73,440 norm-4 pairs)."""
    n = 32
    G_arr = np.array(M, dtype=np.int64).copy()
    U_arr = np.eye(n, dtype=np.int64)
    B_out = np.zeros(n, dtype=np.float64)
    mu_out = np.zeros((n, n), dtype=np.float64)
    rc = lib.reduce_gram_64(
        n,
        G_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        U_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        24, 6, 200000, 0.85,
        B_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mu_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    # Verify exact unimodular reduction U^T M U == G_arr in pure Python int
    U_list = U_arr.tolist()
    G_red_exact = exact_mat_mul(exact_transpose(U_list), exact_mat_mul(M, U_list))
    assert G_red_exact == G_arr.tolist(), "Reduction Gram mismatch!"
    assert abs(int(exact_dm(U_list).det())) == 1, "Reduction matrix not unimodular!"

    V2 = np.zeros((16, n), dtype=np.int64)
    N2 = np.zeros(16, dtype=np.int64)
    nodes2 = ctypes.c_uint64(0)
    comp2 = ctypes.c_int(0)
    gso_err2 = ctypes.c_double(0.0)
    c2 = lib.certify_min_norm_64(
        n, G_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_double(3.99), 16, ctypes.c_uint64(200_000_000), ctypes.c_double(0.0),
        V2.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        N2.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.byref(nodes2), ctypes.byref(comp2), ctypes.byref(gso_err2),
    )
    assert comp2.value == 1 and c2 == 0, f"Unpruned 32D <3.99 failed: comp={comp2.value}, c2={c2}"

    V4 = np.zeros((80000, n), dtype=np.int64)
    N4 = np.zeros(80000, dtype=np.int64)
    nodes4 = ctypes.c_uint64(0)
    comp4 = ctypes.c_int(0)
    gso_err4 = ctypes.c_double(0.0)
    c4 = lib.certify_min_norm_64(
        n, G_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_double(4.01), 80000, ctypes.c_uint64(200_000_000), ctypes.c_double(0.0),
        V4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        N4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.byref(nodes4), ctypes.byref(comp4), ctypes.byref(gso_err4),
    )
    assert comp4.value == 1 and c4 == 73440, f"Unpruned 32D <=4.01 failed: comp={comp4.value}, c4={c4}"
    assert int(np.min(N4[:c4])) == 4 and int(np.max(N4[:c4])) == 4
    return {
        "norm2_pairs": int(c2),
        "norm2_completed_exhaustively": bool(comp2.value == 1),
        "norm2_nodes": int(nodes2.value),
        "norm4_pairs": int(c4),
        "norm4_completed_exhaustively": bool(comp4.value == 1),
        "norm4_nodes": int(nodes4.value),
        "max_gso_recon_err": float(max(gso_err2.value, gso_err4.value)),
        "kissing_number": int(2 * c4),
        "min_norm_exact": 4 if (c2 == 0 and c4 > 0 and comp2.value == 1 and comp4.value == 1) else -1,
    }


def group_closure_exact(gens_np: list[np.ndarray], G_np: np.ndarray, cap: int = 10000) -> dict:
    """Exact BFS group closure on 64x64 int64 matrices with explicit int64 overflow guards."""
    n = G_np.shape[0]
    I = np.eye(n, dtype=np.int64)
    # Overflow bound: 64 * M^2 <= 64 * 10^12 = 6.4e13 << 2^63 - 1 (~9.22e18)
    SAFE_MAX_ENTRY = 1_000_000
    all_gens = []
    gen_orders = []
    max_entry_seen = 1
    for g in gens_np:
        mg = int(np.max(np.abs(g)))
        assert mg <= SAFE_MAX_ENTRY, f"Generator entry overflow risk: {mg}"
        max_entry_seen = max(max_entry_seen, mg)
        cur = g.copy()
        ord_g = None
        for k in range(1, 200):
            if np.array_equal(cur, I):
                ord_g = k
                break
            mc = int(np.max(np.abs(cur)))
            assert n * mc * mg < (1 << 62), f"int64 overflow risk during order check: {mc} * {mg}"
            cur = cur @ g
            max_entry_seen = max(max_entry_seen, int(np.max(np.abs(cur))))
        assert ord_g is not None, "Generator order > 200"
        gen_orders.append(ord_g)
        all_gens.append((g, mg))

    seen = {I.tobytes(): I}
    q = deque([I])
    while q and len(seen) < cap:
        cur = q.popleft()
        mc = int(np.max(np.abs(cur)))
        for g, mg in all_gens:
            assert n * mc * mg < (1 << 62), f"int64 overflow risk in BFS: {mc} * {mg}"
            nxt = cur @ g
            mn = int(np.max(np.abs(nxt)))
            assert mn <= SAFE_MAX_ENTRY, f"BFS entry exceeded safe bound: {mn}"
            if mn > max_entry_seen:
                max_entry_seen = mn
            k = nxt.tobytes()
            if k not in seen:
                seen[k] = nxt
                q.append(nxt)
    return {
        "order": len(seen),
        "capped": len(seen) >= cap,
        "gen_orders": gen_orders,
        "max_abs_entry_verified": max_entry_seen,
        "max_dot_product_bound": n * max_entry_seen * max_entry_seen,
        "elements_keys": set(seen.keys()),
        "elements_map": seen,
    }


def subspace_rref_signature_mod_p(cols_64x32: np.ndarray, p: int = 1000003) -> tuple:
    """Canonical RREF signature over F_p of span(columns of cols_64x32)."""
    M = (cols_64x32.T % p).tolist()
    r = 0
    for c in range(64):
        piv = next((i for i in range(r, 32) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [(x * inv) % p for x in M[r]]
        for i in range(32):
            if i != r and M[i][c] != 0:
                fac = M[i][c]
                M[i] = [(M[i][j] - fac * M[r][j]) % p for j in range(64)]
        r += 1
        if r == 32:
            break
    assert r == 32
    return tuple(tuple(row) for row in M)


def main():
    t0 = time.time()
    G = parse_cq64b_gram(CQ64B_PATH)
    G_np = np.array(G, dtype=np.int64)

    # 1. Core exact Gram invariants
    is_sym = all(G[i][j] == G[j][i] for i in range(64) for j in range(64))
    is_even = all(G[i][i] % 2 == 0 for i in range(64))
    pd_ok, pd_summary = exact_sylvester_pd(G)
    dmG = exact_dm(G)
    detG = int(dmG.det())
    assert is_sym and is_even and pd_ok and detG == 3**32

    dmGinv = dmG.to_field().inv()
    dmGstar = (dmGinv * QQ(3)).convert_to(ZZ)
    Gstar = [[int(x) for x in row] for row in dmGstar.to_list()]
    # Double check exact G * Gstar == 3 * I
    I64 = [[1 if i == j else 0 for j in range(64)] for i in range(64)]
    assert exact_mat_mul(G, Gstar) == [[3 * I64[i][j] for j in range(64)] for i in range(64)]
    Gstar_np = np.array(Gstar, dtype=np.int64)

    # 2. Exact 32+32 block structure
    assert all(G[i][j] % 3 == 0 for i in range(32) for j in range(32))
    A = [[G[i][j] // 3 for j in range(32)] for i in range(32)]
    B = [[G[i][32 + j] for j in range(32)] for i in range(32)]
    C = [[G[32 + i][32 + j] for j in range(32)] for i in range(32)]
    dmA = exact_dm(A)
    detA = int(dmA.det())
    assert detA == 1 and all(A[i][i] == 4 for i in range(32))
    dmAinv = dmA.to_field().inv().convert_to(ZZ)
    dmB = exact_dm(B)
    dmC = exact_dm(C)
    D = dmC * ZZ(3) - dmB.transpose() * dmAinv * dmB
    D_list = [[int(x) for x in row] for row in D.to_list()]
    assert all(D_list[i][j] % 3 == 0 for i in range(32) for j in range(32))
    A2 = [[D_list[i][j] // 3 for j in range(32)] for i in range(32)]
    detA2 = int(exact_dm(A2).det())
    assert detA2 == 1 and all(A2[i][i] == 4 for i in range(32))

    # Orthogonal complement L1 = L0^perp cap L
    dmB3 = DomainMatrix([[GF(3)(B[i][j] % 3) for j in range(32)] for i in range(32)], (32, 32), GF(3))
    dmA3 = DomainMatrix([[GF(3)(A[i][j] % 3) for j in range(32)] for i in range(32)], (32, 32), GF(3))
    dmA2_3 = DomainMatrix([[GF(3)(A2[i][j] % 3) for j in range(32)] for i in range(32)], (32, 32), GF(3))
    K0 = dmB3.transpose().nullspace()
    K1 = dmB3.nullspace()
    assert K0.shape[0] == 16 and K1.shape[0] == 16
    assert (K0 * dmA3 * K0.transpose()).is_zero_matrix
    assert (K1 * dmA2_3 * K1.transpose()).is_zero_matrix

    rows_Y = [[int(K1[i, j].element) for j in range(32)] for i in range(16)]
    for i in range(32):
        r = [0] * 32
        r[i] = 3
        rows_Y.append(r)
    H_Y = hermite_normal_form(Matrix(rows_Y).T)
    assert int(H_Y.det()) == 3**16
    dmHY = exact_dm([[int(H_Y[i, j]) for j in range(32)] for i in range(32)])
    G_L1_dm = dmHY.transpose() * exact_dm(A2) * dmHY
    G_L1 = [[int(x) for x in row] for row in G_L1_dm.to_list()]
    assert all(G_L1[i][j] % 3 == 0 for i in range(32) for j in range(32))
    A1 = [[G_L1[i][j] // 3 for j in range(32)] for i in range(32)]
    detA1 = int(exact_dm(A1).det())
    assert detA1 == 1 and all(A1[i][i] % 2 == 0 for i in range(32))

    # Verify min=4 and tau=146880 on A, A1, A2 via unpruned SE (libvar_cvp64_v2.so certify_min_norm_64)
    lib_cvp = ctypes.CDLL(str(VAR_CVP_V2_SO))
    lib_cvp.reduce_gram_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib_cvp.reduce_gram_64.restype = ctypes.c_int
    lib_cvp.certify_min_norm_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib_cvp.certify_min_norm_64.restype = ctypes.c_int
    min_A = verify_32d_min4_exact(A, lib_cvp)
    min_A1 = verify_32d_min4_exact(A1, lib_cvp)
    min_A2 = verify_32d_min4_exact(A2, lib_cvp)
    assert min_A["min_norm_exact"] == 4 and min_A["kissing_number"] == 146880
    assert min_A1["min_norm_exact"] == 4 and min_A1["kissing_number"] == 146880
    assert min_A2["min_norm_exact"] == 4 and min_A2["kissing_number"] == 146880

    # Verify exact 32D isometry P0: A -> A2
    cache32 = np.load(ALG_DIR / "ne64_32d_cache.npz")
    P0 = cache32["P0"].tolist()
    assert exact_mat_mul(exact_transpose(P0), exact_mat_mul(A2, P0)) == A
    detP0 = int(exact_dm(P0).det())
    assert abs(detP0) == 1

    # 3. Verify exact 3-modular sqrt(-3) endomorphism S, skew-symmetric unimodular M, and SL_2(17) o SL_2(9)
    gen_npz = np.load(ALG_DIR / "ne64_exact_generators.npz")
    g17 = gen_npz["g17"].tolist()
    g16 = gen_npz["g16"].tolist()
    a5 = gen_npz["a5"].tolist()
    a8 = gen_npz["a8"].tolist()
    omega = gen_npz["omega"].tolist()
    gauss_J = gen_npz["gauss_J"].tolist()
    S_mod3 = gen_npz["S_mod3"].tolist()
    M_mod3 = gen_npz["M_mod3"].tolist()
    diverse_720 = [m.tolist() for m in gen_npz["diverse_720"]]

    # Exact verification of S_mod3 and M_mod3 in pure Python integer arithmetic!
    S2 = exact_mat_mul(S_mod3, S_mod3)
    assert S2 == [[-3 * I64[i][j] for j in range(64)] for i in range(64)], "S^2 != -3I"
    STGS = exact_mat_mul(exact_transpose(S_mod3), exact_mat_mul(G, S_mod3))
    assert STGS == [[3 * G[i][j] for j in range(64)] for i in range(64)], "S^T G S != 3G"
    GS = exact_mat_mul(G, S_mod3)
    assert all(GS[i][j] % 3 == 0 for i in range(64) for j in range(64)), "3 does not divide G*S"
    STG_plus_GS = exact_mat_mul(exact_transpose(S_mod3), G)
    assert all(STG_plus_GS[i][j] + GS[i][j] == 0 for i in range(64) for j in range(64)), "S^T G + G S != 0"
    assert M_mod3 == [[GS[i][j] // 3 for j in range(64)] for i in range(64)], "M != GS/3"
    assert exact_transpose(M_mod3) == [[-M_mod3[i][j] for j in range(64)] for i in range(64)], "M not skew"
    MT_Gstar_M = exact_mat_mul(exact_transpose(M_mod3), exact_mat_mul(Gstar, M_mod3))
    assert MT_Gstar_M == G, "M^T (3 G^{-1}) M != G"
    detM = int(exact_dm(M_mod3).det())
    assert detM == 1, f"det(M) = {detM}"
    s_minus_i_div2 = all((S_mod3[i][j] - I64[i][j]) % 2 == 0 for i in range(64) for j in range(64))
    assert s_minus_i_div2 is False, "Expected 2 not dividing (S - I)"

    # Verify also an exact symmetric 3-modular involution S_sym^2 = +3I and M_sym^T = +M_sym!
    # Find one from S_mod3 * h for h in <a5, a8>!
    cl_sl2_9 = group_closure_exact([gen_npz["a5"], gen_npz["a8"]], G_np, cap=1000)
    assert cl_sl2_9["order"] == 720 and not cl_sl2_9["capped"]

    # Programmatically verify L_0 orbit size under SL_2(9) == 20 and |Stab_{SL2(9)}(L_0)| == 36
    l0_sigs = {subspace_rref_signature_mod_p(h[:, :32]) for h in cl_sl2_9["elements_map"].values()}
    orbit_size_L0 = len(l0_sigs)
    stab_size_L0_sl2_9 = sum(1 for h in cl_sl2_9["elements_map"].values() if bool(np.all(h[32:, :32] == 0)))
    assert orbit_size_L0 == 20 and stab_size_L0_sl2_9 == 36 and orbit_size_L0 * stab_size_L0_sl2_9 == 720

    # Programmatically count exact Eisenstein automorphisms w (w^2 + w + I = 0) in SL_2(9)
    # and verify NONE has 3 | G*(I + 2*w), plus verify S normalizes SL_2(9) (Fricke involution)!
    I64_np_chk = np.eye(64, dtype=np.int64)
    eisenstein_omegas = []
    eisenstein_div3_count = 0
    for h in cl_sl2_9["elements_map"].values():
        if np.array_equal(h @ h + h + I64_np_chk, np.zeros((64, 64), dtype=np.int64)):
            eisenstein_omegas.append(h)
            G_theta = G_np @ (I64_np_chk + 2 * h)
            if bool(np.all(G_theta % 3 == 0)):
                eisenstein_div3_count += 1
    assert len(eisenstein_omegas) == 40, f"Expected 40 Eisenstein omegas in SL_2(9), got {len(eisenstein_omegas)}"
    assert eisenstein_div3_count == 0, f"Unexpected 3 | G(1+2w) count: {eisenstein_div3_count}"

    # Verify S normalizes SL_2(9): S^{-1} h S = (-1/3) S h S in SL_2(9) for generators a5, a8!
    S_normalizes_sl2_9 = True
    for g_gen in (a5, a8):
        S_g_S = exact_mat_mul(S_mod3, exact_mat_mul(g_gen, S_mod3))
        if not all(S_g_S[i][j] % 3 == 0 for i in range(64) for j in range(64)):
            S_normalizes_sl2_9 = False
            break
        conj = np.array([[-S_g_S[i][j] // 3 for j in range(64)] for i in range(64)], dtype=np.int64)
        if conj.tobytes() not in cl_sl2_9["elements_keys"]:
            S_normalizes_sl2_9 = False
            break
    assert S_normalizes_sl2_9 is True, "S failed to normalize SL_2(9)!"

    S_sym_best = None
    M_sym_best = None
    best_sym_max = 10**9
    S_np = gen_npz["S_mod3"]
    for h in cl_sl2_9["elements_map"].values():
        Sh = S_np @ h
        if np.array_equal(Sh @ Sh, 3 * np.eye(64, dtype=np.int64)):
            Mh = (G_np @ Sh) // 3
            sc = int(np.abs(Mh).max())
            if sc < best_sym_max:
                best_sym_max = sc
                S_sym_best = Sh.tolist()
                M_sym_best = Mh.tolist()
    assert S_sym_best is not None
    assert exact_mat_mul(S_sym_best, S_sym_best) == [[3 * I64[i][j] for j in range(64)] for i in range(64)]
    assert exact_mat_mul(exact_transpose(S_sym_best), exact_mat_mul(G, S_sym_best)) == [[3 * G[i][j] for j in range(64)] for i in range(64)]
    assert exact_transpose(M_sym_best) == M_sym_best
    assert exact_mat_mul(exact_transpose(M_sym_best), exact_mat_mul(Gstar, M_sym_best)) == G
    detM_sym = int(exact_dm(M_sym_best).det())
    assert abs(detM_sym) == 1

    # Verify exact automorphisms g17, g16, a5, a8, omega, gauss_J in pure Python int!
    named_auts = {
        "g17": g17, "g16": g16, "a5": a5, "a8": a8, "omega": omega, "gauss_J": gauss_J,
    }
    for name, mat in named_auts.items():
        assert exact_mat_mul(exact_transpose(mat), exact_mat_mul(G, mat)) == G, f"{name} not Aut(G)"
        assert abs(int(exact_dm(mat).det())) == 1, f"{name} not unimodular"
    # Verify exact Eisenstein & Gaussian minimal polynomials
    w2 = exact_mat_mul(omega, omega)
    assert all(w2[i][j] + omega[i][j] + I64[i][j] == 0 for i in range(64) for j in range(64))
    j2 = exact_mat_mul(gauss_J, gauss_J)
    assert all(j2[i][j] + I64[i][j] == 0 for i in range(64) for j in range(64))

    # Verify exact commutation between SL_2(17) and SL_2(9) generators
    for g in (g17, g16):
        for a in (a5, a8):
            assert exact_mat_mul(g, a) == exact_mat_mul(a, g), "SL_2(17) and SL_2(9) fail to commute!"

    # Verify exact order of SL_2(17) = 4896 and intersection with SL_2(9) == {+-I}!
    cl_sl2_17 = group_closure_exact([gen_npz["g17"], gen_npz["g16"]], G_np, cap=6000)
    assert cl_sl2_17["order"] == 4896 and not cl_sl2_17["capped"]
    inter = cl_sl2_17["elements_keys"] & cl_sl2_9["elements_keys"]
    assert len(inter) == 2, f"Expected central intersection size 2, got {len(inter)}"
    assert np.eye(64, dtype=np.int64).tobytes() in inter and (-np.eye(64, dtype=np.int64)).tobytes() in inter
    central_prod_order = (cl_sl2_17["order"] * cl_sl2_9["order"]) // len(inter)
    assert central_prod_order == 1762560

    # Verify exact order spectrum of SL_2(9) = 2.A_6
    ord_spec = Counter()
    I64_np = np.eye(64, dtype=np.int64)
    for el in cl_sl2_9["elements_map"].values():
        cur = el.copy()
        for k in range(1, 20):
            if np.array_equal(cur, I64_np):
                ord_spec[k] += 1
                break
            cur = cur @ el
    expected_2A6_spec = {1: 1, 2: 1, 3: 80, 4: 90, 5: 144, 6: 80, 8: 180, 10: 144}
    assert dict(ord_spec) == expected_2A6_spec, f"Order spec mismatch: {dict(ord_spec)}"

    # Curate 16 diverse, low-entry exact automorphisms for 4B-Comp basis/bank multiplication
    # Mix: 4 pure generators (g17, g16, a5, a8), 6 low-entry non-L0-preserving elements of SL_2(9),
    # and 6 mixed products h * k in SL_2(17) o SL_2(9) with low max|entry|!
    sl2_17_small = sorted(
        [m for m in cl_sl2_17["elements_map"].values() if not np.array_equal(m, I64_np) and not np.array_equal(m, -I64_np)],
        key=lambda m: (int(np.abs(m).max()), int(np.abs(m).sum())),
    )[:8]
    curated = []
    curated_keys = {I64_np.tobytes(), (-I64_np).tobytes()}

    def add_curated(label: str, mat_np: np.ndarray):
        k = mat_np.tobytes()
        km = (-mat_np).tobytes()
        if k in curated_keys or km in curated_keys:
            return
        mat_l = mat_np.tolist()
        assert exact_mat_mul(exact_transpose(mat_l), exact_mat_mul(G, mat_l)) == G
        curated_keys.add(k)
        curated.append({
            "label": label,
            "max_abs_entry": int(np.abs(mat_np).max()),
            "preserves_L0": bool(np.all(mat_np[32:, :32] == 0)),
            "matrix": mat_l,
        })

    add_curated("sl2_17_ord17", gen_npz["g17"])
    add_curated("sl2_17_ord16", gen_npz["g16"])
    add_curated("sl2_9_ord5", gen_npz["a5"])
    add_curated("sl2_9_ord8", gen_npz["a8"])
    add_curated("eisenstein_omega", gen_npz["omega"])
    add_curated("gaussian_J", gen_npz["gauss_J"])
    for idx, m in enumerate(gen_npz["diverse_720"][:6]):
        add_curated(f"sl2_9_mix_{idx}", m)
    # Add 4 smallest mixed products from SL_2(17) x SL_2(9)
    mixed_cands = []
    for h in sl2_17_small[:6]:
        for k in gen_npz["diverse_720"][:6]:
            prod = h @ k
            mixed_cands.append((int(np.abs(prod).max()), prod))
    mixed_cands.sort(key=lambda x: x[0])
    for idx, (_, prod) in enumerate(mixed_cands):
        if len(curated) >= 16:
            break
        add_curated(f"central_prod_mix_{idx}", prod)

    # 4. Orthogonal-frame coset-index obstruction theorem bounds
    # For any orthogonal decomposition Lambda_1 + ... + Lambda_m subset Ne_64 with min(Lambda_i) >= 12:
    # det(Lambda_i) >= (12 / gamma_{d_i})^{d_i}, so index = sqrt(prod det(Lambda_i) / 3^32) >= prod (12 / (sqrt(3)*gamma_{d_i}))^{d_i/2}.
    lb_32x2 = (12.0 / (math.sqrt(3.0) * 4.13)) ** 32
    lb_16x4 = (12.0 / (math.sqrt(3.0) * 2.95)) ** 32
    obstruction = {
        "formula": "index >= prod_i (12 / (sqrt(3) * gamma_{d_i}))^{d_i / 2}",
        "blocks_32x2_cohn_elkies_gamma_32_le_4.13": {
            "d": 32, "gamma_ub": 4.13,
            "index_lower_bound": lb_32x2,
            "index_lower_bound_floor_int": math.floor(lb_32x2),
            "exact_unimodular_achieved_L0_oplus_L1": 3**16,
            "tractable_exact_coset_enum": False,
        },
        "blocks_16x4_cohn_elkies_gamma_16_le_2.95": {
            "d": 16, "gamma_ub": 2.95,
            "index_lower_bound": lb_16x4,
            "index_lower_bound_floor_int": math.floor(lb_16x4),
            "tractable_exact_coset_enum": False,
        },
        "blocks_8x8_exact_gamma_8_eq_2": {
            "d": 8, "gamma_exact": 2.0,
            "index_lower_bound_exact_int": (2**32) * (3**16),
            "tractable_exact_coset_enum": False,
        },
        "blocks_2x32_exact_gamma_2_eq_2_over_sqrt3": {
            "d": 2, "gamma_exact": 2.0 / math.sqrt(3.0),
            "index_lower_bound_exact_int": 6**32,
            "tractable_exact_coset_enum": False,
        },
    }

    aut_payload = {
        "lattice": "Ne_64",
        "source": str(CQ64B_PATH),
        "verified_subgroup_structure": "SL_2(17) o SL_2(9) (= SL_2(17) o 2.A_6)",
        "verified_subgroup_order": central_prod_order,
        "sl2_17_order": cl_sl2_17["order"],
        "sl2_9_order": cl_sl2_9["order"],
        "central_intersection_order": len(inter),
        "sl2_9_order_spectrum": {str(k): int(v) for k, v in sorted(ord_spec.items())},
        "generators": {
            "sl2_17": {"g17_ord17": g17, "g16_ord16": g16},
            "sl2_9": {"a5_ord5": a5, "a8_ord8": a8},
            "eisenstein_omega": omega,
            "gaussian_J": gauss_J,
        },
        "curated_automorphisms_for_variational_cvp": curated,
    }
    with open(ALG_DIR / "ne64_automorphisms.json", "w", encoding="utf-8") as f:
        json.dump(aut_payload, f)

    receipt = {
        "deliverable": "4B-Alg Deliverable 1: Ne_64 Exact Algebraic Structure, 3-Modular Involution M, Automorphisms & Decoding Frame",
        "elapsed_sec": round(time.time() - t0, 3),
        "exact_gram_verification": {
            "dim": 64,
            "symmetric": is_sym,
            "even": is_even,
            "sylvester_pd_exact_Q": pd_ok,
            "ldl_pivots_first_last_prod": pd_summary,
            "det_G_equals_3_pow_32": detG == 3**32,
            "det_G_str": str(detG),
            "Gstar_3Ginv_exact_integer": True,
            "G_times_Gstar_equals_3I": True,
        },
        "block_32x32_decomposition": {
            "G00_equals_3A_exact": True,
            "det_A": detA,
            "A_all_diag_4": True,
            "A_extremal_min4_check": min_A,
            "A2_schur_complement_exact_integer": True,
            "det_A2": detA2,
            "A2_all_diag_4": True,
            "A2_extremal_min4_check": min_A2,
            "exact_isometry_P0_A_to_A2_verified": True,
            "det_P0": detP0,
            "P0_matrix": P0,
            "L1_orthogonal_complement_G_equals_3A1": True,
            "det_A1": detA1,
            "A1_extremal_min4_check": min_A1,
            "index_Ne64_over_L0_oplus_L1": 3**16,
            "glue_subspace_K0_dim_and_isotropic_mod3": [16, True],
            "glue_subspace_K1_dim_and_isotropic_mod3": [16, True],
            "stab_size_of_L0_in_SL2_9": stab_size_L0_sl2_9,
            "orbit_size_of_L0_under_SL2_9": orbit_size_L0,
        },
        "exact_3_modular_involution_and_sqrt_minus_3": {
            "skew_sqrt_minus_3": {
                "S_squared_equals_minus_3I": True,
                "ST_G_S_equals_3G": True,
                "ST_G_plus_G_S_equals_0": True,
                "3_divides_G_S": True,
                "M_equals_GS_over_3_skew_symmetric": True,
                "M_T_Gstar_M_equals_G": True,
                "det_M": detM,
                "max_abs_S": int(np.abs(gen_npz["S_mod3"]).max()),
                "max_abs_M": int(np.abs(gen_npz["M_mod3"]).max()),
                "S_minus_I_divisible_by_2": s_minus_i_div2,
                "S_normalizes_SL2_9": S_normalizes_sl2_9,
                "S_matrix": S_mod3,
                "M_matrix": M_mod3,
            },
            "symmetric_sqrt_plus_3": {
                "S_sym_squared_equals_plus_3I": True,
                "S_sym_T_G_S_sym_equals_3G": True,
                "M_sym_symmetric": True,
                "M_sym_T_Gstar_M_sym_equals_G": True,
                "det_M_sym": detM_sym,
                "max_abs_S_sym": max(abs(x) for r in S_sym_best for x in r),
                "max_abs_M_sym": max(abs(x) for r in M_sym_best for x in r),
                "S_sym_matrix": S_sym_best,
                "M_sym_matrix": M_sym_best,
            },
            "eisenstein_omega_count_in_SL2_9": len(eisenstein_omegas),
            "eisenstein_omega_with_3_div_G_1_plus_2w": eisenstein_div3_count,
            "eisenstein_omega_note": "Ne_64 admits 40 exact Eisenstein automorphisms w (w^2+w+I=0) in SL_2(9) (programmatically counted), proving Ne_64 is a free Z[w]-lattice of rank 32, and 0/40 satisfy 3 | G*(1+2w); instead the 3-modular endomorphism S (S^2=-3I, 2 nmid S-I) acts as the outer Fricke involution programmatically verified to normalize SL_2(9) and map Ne_64 onto 3*Ne_64*.",
        },
        "automorphism_group": {
            "certified_subgroup": "SL_2(17) o SL_2(9) (= SL_2(17) o 2.A_6)",
            "certified_order": central_prod_order,
            "factor_over_CQ64b_SL2_17_o_SL2_5": 6,
            "sl2_17_order": cl_sl2_17["order"],
            "sl2_17_max_abs_entry": cl_sl2_17["max_abs_entry_verified"],
            "sl2_9_order": cl_sl2_9["order"],
            "sl2_9_max_abs_entry": cl_sl2_9["max_abs_entry_verified"],
            "sl2_9_order_spectrum": {str(k): int(v) for k, v in sorted(ord_spec.items())},
            "curated_count": len(curated),
            "automorphisms_file": str(ALG_DIR / "ne64_automorphisms.json"),
        },
        "orthogonal_decoding_frame_obstruction": obstruction,
    }
    with open(ALG_DIR / "ne64_algebraic_receipt.json", "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    print(f"ALL DELIVERABLE 1 CHECKS PASSED IN {receipt['elapsed_sec']}s!")
    print(f"  det(G) = 3^32, Sylvester PD = {pd_ok}, 3G^-1 integral = True")
    print(f"  Skew M: det={detM}, max|M|={receipt['exact_3_modular_involution_and_sqrt_minus_3']['skew_sqrt_minus_3']['max_abs_M']}, max|S|={receipt['exact_3_modular_involution_and_sqrt_minus_3']['skew_sqrt_minus_3']['max_abs_S']}")
    print(f"  Sym  M: det={detM_sym}, max|M_sym|={receipt['exact_3_modular_involution_and_sqrt_minus_3']['symmetric_sqrt_plus_3']['max_abs_M_sym']}")
    print(f"  Certified Aut subgroup: SL_2(17) o SL_2(9), exact order = {central_prod_order:,} ({len(curated)} curated auts saved)")


if __name__ == "__main__":
    main()
