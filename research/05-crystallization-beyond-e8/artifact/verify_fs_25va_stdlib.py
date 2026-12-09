#!/usr/bin/env python3
"""
Class A Zero-Float Pure-Stdlib Verifier for fs-25va:
  1. Exact Q rank-25 ADE shallow-hole stabilization census (all 13,530 diagrams
     with W > 50, i.e. R_sh^2 > 1.98): proves 13,530/13,530 satisfy
     theta_6_bar > 1/12 and M_loc > 0, with D_25 exact invariants
     (W = 4900, R_sh^2 = 9799/4900, theta_6_bar = 338859/2400755,
     M_loc = 13373419/240075500, g1_norm_sq = 367/196) and exact Q polar-simplex
     max norm^2 scales (D_24=4324, A_24=1300, D_25=1324225/36, A_25=11700).
  2. Exact Q reconciliation of Bachoc et al. (arXiv:2502.08819v2) across all 23
     Niemeier deep holes: min |V(h)| = 25 uniquely at A_24 and D_24, with exact
     first-shell Gaussian gradient norm^2 = 1^T C(tilde R) 1 equal to 0 at A_24
     and 2 > 0 at D_24 (and 367/196 > 0 at shallow D_25).
  3. Exact Q audit of receipts/fs_25va_receipt.json (U_12..U_24 exact rational
     c_{k,4}^2 & Cauchy-Schwarz rank-1 collapse through k=22, splitting at k=24,
     plus 80-dps U_18/U_20 p_max lift 49.53965 -> 50.27013, Delta = +0.73048).
  4. Deliberate negative controls + AST zero-float self-audit.

Run strictly with:
  python3 -S -B research/05-crystallization-beyond-e8/artifact/verify_fs_25va_stdlib.py
"""
import ast
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE.joinpath("receipts")


def qdiv(a: Fraction, b: Fraction) -> Fraction:
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def qdiv_int(a: Fraction, b_int: int) -> Fraction:
    return Fraction(a.numerator, a.denominator * b_int)


def gegenbauer_coeffs_q(m: int, lam: Fraction):
    if m == 0:
        return [Fraction(1)]
    c0 = [Fraction(1)]
    c1 = [Fraction(0), 2 * lam]
    if m == 1:
        return c1
    for k in range(2, m + 1):
        ck = [Fraction(0)] * (k + 1)
        a = qdiv_int(Fraction(2) * (k + lam - 1), k)
        b = qdiv_int(Fraction(k) + 2 * lam - 2, k)
        for i in range(k):
            ck[i + 1] += a * c1[i]
        for i in range(k - 1):
            ck[i] -= b * c0[i]
        c0, c1 = c1, ck
    return c1


def poly_eval_q(coeffs, x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def dim_H_exact(n: int, j: int) -> int:
    if j == 0:
        return 1
    if j == 1:
        return n
    return math.comb(n + j - 1, j) - math.comb(n + j - 3, j - 2)


def verify_u12_to_u24_harmonics_live():
    """Live zero-float exact Q computation of c_{k,4}^2, c_{k,4}*c_{k,6}, c_{k,6}^2,
    and Cauchy-Schwarz determinant cs_det for k in {12, 14, 16, 18, 20, 22, 24}
    directly from the exact Gegenbauer recurrence and Leech R_4 / R_6 pair counts."""
    N4, N6 = 196560, 16773120
    ip44 = {4: 1, 2: 4600, 1: 47104, 0: 93150}
    ip64 = {3: 552, 2: 11178, 1: 48600, 0: 75900}
    ip66 = {6: 1, 4: 11178, 3: 257600, 2: 1536975, 1: 3934656, 0: 5292300}
    assert sum((1 if ip == 0 else 2) * cnt for ip, cnt in ip44.items()) == N4
    assert sum((1 if ip == 0 else 2) * cnt for ip, cnt in ip64.items()) == N4
    assert sum((1 if ip == 0 else 2) * cnt for ip, cnt in ip66.items()) == N6

    out = {}
    for k in (12, 14, 16, 18, 20, 22, 24):
        Ck = gegenbauer_coeffs_q(k, Fraction(11))
        Ck1 = sum(Ck)
        Pk_ev = [qdiv(Ck[2 * m], Ck1) for m in range(k // 2 + 1)]
        dk = dim_H_exact(24, k)
        s44 = sum((1 if ip == 0 else 2) * cnt * poly_eval_q(Pk_ev, Fraction(ip * ip, 16)) for ip, cnt in ip44.items())
        s64 = sum((1 if ip == 0 else 2) * cnt * poly_eval_q(Pk_ev, Fraction(ip * ip, 24)) for ip, cnt in ip64.items())
        s66 = sum((1 if ip == 0 else 2) * cnt * poly_eval_q(Pk_ev, Fraction(ip * ip, 36)) for ip, cnt in ip66.items())
        c4_sq = Fraction(dk, N4) * s44
        c4_c6 = Fraction(dk, N4) * s64
        c6_sq = Fraction(dk, N6) * s66
        cs_det = c4_sq * c6_sq - c4_c6 * c4_c6
        assert cs_det >= 0
        out[k] = {
            "dim_H24": dk,
            "c_k4_sq": c4_sq,
            "c_k4_ck6": c4_c6,
            "c_k6_sq": c6_sq,
            "cs_det_zero": (cs_det == 0),
            "r4_nonzero": (c4_sq > 0),
            "r6_nonzero": (c6_sq > 0),
        }

    # Exact assertions (k=14 vanishes; k=12,16,18,20,22 rank-1 on R4 U R6; k=24 first splits)
    assert out[14]["c_k4_sq"] == 0 and out[14]["c_k4_ck6"] == 0 and out[14]["c_k6_sq"] == 0
    assert out[12]["c_k4_sq"] == Fraction(150765, 8) and out[12]["c_k4_ck6"] == Fraction(-50255, 54)
    assert out[16]["c_k4_sq"] == Fraction(120191445, 256) and out[16]["c_k4_ck6"] == Fraction(494615, 12)
    assert out[18]["c_k4_sq"] == Fraction(721410525, 512) and out[18]["c_k4_ck6"] == Fraction(-1843604675, 7776)
    assert out[20]["c_k4_sq"] == Fraction(32889424425, 4096) and out[20]["c_k4_ck6"] == Fraction(10963141475, 15552)
    assert out[22]["c_k4_sq"] == Fraction(130444139475, 4096) and out[22]["c_k4_ck6"] == Fraction(-20935479175, 15552)
    assert out[24]["c_k4_sq"] == Fraction(2006004056625, 16384) and out[24]["c_k4_ck6"] == Fraction(11868594625, 6561)
    for k in (12, 14, 16, 18, 20, 22):
        assert out[k]["cs_det_zero"] is True
    assert out[24]["cs_det_zero"] is False

    # Negative control: perturbing ip44[2] by +1 breaks k=14 vanishing!
    Ck14 = gegenbauer_coeffs_q(14, Fraction(11))
    Ck14_1 = sum(Ck14)
    P14_ev = [qdiv(Ck14[2 * m], Ck14_1) for m in range(8)]
    s44_bad = sum((1 if ip == 0 else 2) * (cnt + (1 if ip == 2 else 0)) * poly_eval_q(P14_ev, Fraction(ip * ip, 16)) for ip, cnt in ip44.items())
    assert s44_bad != 0

    return out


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


def finite_cartan_q(typ: str, r: int):
    C = [[Fraction(2 if i == j else 0) for j in range(r)] for i in range(r)]
    if typ == "A":
        edges = [(i, i + 1) for i in range(r - 1)]
    elif typ == "D":
        assert r >= 4
        edges = [(i, i + 1) for i in range(r - 3)] + [(r - 3, r - 2), (r - 3, r - 1)]
    elif typ == "E":
        assert r in (6, 7, 8)
        edges = [(i, i + 1) for i in range(r - 2)] + [(2, r - 1)]
    else:
        raise ValueError((typ, r))
    for u, v in edges:
        C[u][v] = C[v][u] = Fraction(-1)
    return C


def extended_cartan_and_marks(typ: str, r: int):
    n = r + 1
    C = [[2 if i == j else 0 for j in range(n)] for i in range(n)]
    if typ == "A":
        if r == 1:
            C[0][1] = C[1][0] = -2
        else:
            for i in range(n):
                j = (i + 1) % n
                C[i][j] = C[j][i] = -1
        marks = [1] * n
    elif typ == "D":
        assert r >= 4
        edges = [(0, 2), (1, 2)] + [(i, i + 1) for i in range(2, r - 2)] + [(r - 2, r - 1), (r - 2, r)]
        for u, v in edges:
            C[u][v] = C[v][u] = -1
        marks = [1, 1] + [2] * (r - 3) + [1, 1]
    elif typ == "E" and r == 6:
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
        for u, v in edges:
            C[u][v] = C[v][u] = -1
        marks = [1, 2, 3, 2, 1, 2, 1]
    elif typ == "E" and r == 7:
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (3, 7)]
        for u, v in edges:
            C[u][v] = C[v][u] = -1
        marks = [1, 2, 3, 4, 3, 2, 1, 2]
    elif typ == "E" and r == 8:
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (2, 8)]
        for u, v in edges:
            C[u][v] = C[v][u] = -1
        marks = [2, 4, 6, 5, 4, 3, 2, 1, 3]
    else:
        raise ValueError((typ, r))
    # Verify C * marks == 0 exactly over Z!
    for i in range(n):
        assert sum(C[i][j] * marks[j] for j in range(n)) == 0
    return C, marks


def invert_matrix_q(A):
    n = len(A)
    M = [row[:] + [Fraction(1 if i == j else 0) for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        assert piv is not None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [qdiv(x, pv) for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[col][j] for j in range(2 * n)]
    return [row[n:] for row in M]


def verify_shallow_hole_census_and_polar_scales():
    atoms = [("A", r) for r in range(1, 26)] + [("D", r) for r in range(4, 26)] + [("E", r) for r in (6, 7, 8)]
    comp_cache = {}
    for typ, r in atoms:
        C = finite_cartan_q(typ, r)
        Cinv = invert_matrix_q(C)
        w = [sum(row) for row in Cinv]
        W = sum(w)
        sum_w2 = sum(x * x for x in w)
        if typ == "A":
            assert W == Fraction(r * (r + 1) * (r + 2), 12)
        elif typ == "D":
            assert W == Fraction(r * (r - 1) * (2 * r - 1), 6)
        else:
            assert W == {6: Fraction(78), 7: Fraction(399, 2), 8: Fraction(620)}[r]
        for i in range(r):
            assert sum(C[i][j] * w[j] for j in range(r)) == 1
        comp_cache[(typ, r)] = {"w": w, "W": W, "sum_w2": sum_w2, "Cinv": Cinv, "C": C}

    atoms.sort(key=lambda c: (qdiv(comp_cache[c]["W"], Fraction(c[1])), comp_cache[c]["W"]), reverse=True)
    max_W_by_rank = [Fraction(0)] * 26
    for rem in range(1, 26):
        best = Fraction(0)
        for t, r in atoms:
            if r <= rem:
                cand = comp_cache[(t, r)]["W"] + max_W_by_rank[rem - r]
                if cand > best:
                    best = cand
        max_W_by_rank[rem] = best

    W_min = Fraction(50)
    total = 0
    n_theta_ok = 0
    n_mloc_ok = 0
    d25_info = None
    worst_theta = None
    worst_name = None

    def dfs(start_idx: int, rem_rank: int, cur_W: Fraction, cur_sw2: Fraction, cur_comps):
        nonlocal total, n_theta_ok, n_mloc_ok, d25_info, worst_theta, worst_name
        if rem_rank == 0:
            if cur_W > W_min:
                total += 1
                theta6_bar = qdiv(Fraction(3) * (2 * cur_sw2 - cur_W), cur_W * (2 * cur_W - 1))
                R_sh_sq = Fraction(2) - qdiv(Fraction(1), cur_W)
                M_loc = Fraction(24, 25) * (theta6_bar - Fraction(1, 12)) + qdiv(Fraction(1), cur_W)
                assert M_loc == Fraction(48, 25) * (1 + theta6_bar * Fraction(1, 2)) - R_sh_sq
                if theta6_bar > Fraction(1, 12):
                    n_theta_ok += 1
                if M_loc > 0:
                    n_mloc_ok += 1
                if worst_theta is None or theta6_bar < worst_theta:
                    worst_theta = theta6_bar
                    worst_name = " ".join(f"{t}{r}" for t, r in cur_comps)
                if cur_comps == [("D", 25)]:
                    k_comp = len(cur_comps)
                    n_edges = 25 - k_comp
                    g1_sq = Fraction(50 - 2 * n_edges) - qdiv(Fraction(625), cur_W)
                    d25_info = (cur_W, R_sh_sq, theta6_bar, M_loc, g1_sq)
            return
        if cur_W + max_W_by_rank[rem_rank] <= W_min:
            return
        for i in range(start_idx, len(atoms)):
            t, r = atoms[i]
            if r > rem_rank:
                continue
            info = comp_cache[(t, r)]
            cur_comps.append((t, r))
            dfs(i, rem_rank - r, cur_W + info["W"], cur_sw2 + info["sum_w2"], cur_comps)
            cur_comps.pop()

    dfs(0, 25, Fraction(0), Fraction(0), [])

    assert total == 13530, f"Expected 13530 diagrams, got {total}"
    assert n_theta_ok == 13530 and n_mloc_ok == 13530
    assert d25_info is not None
    W_d25, R_d25, th_d25, mloc_d25, g1_d25 = d25_info
    assert W_d25 == Fraction(4900)
    assert R_d25 == Fraction(9799, 4900)
    assert th_d25 == Fraction(338859, 2400755)
    assert mloc_d25 == Fraction(13373419, 240075500)
    assert g1_d25 == Fraction(367, 196)
    assert worst_name == "A4 A4 A4 A4 A3 A3 A3" and worst_theta > Fraction(1, 12)

    # Exact Q polar-simplex max ||u||^2 scales (both closed-form & direct 24x24 solve)
    def shallow_max_u2(typ: str, r: int) -> Fraction:
        info = comp_cache[(typ, r)]
        W, w, Cinv, C = info["W"], info["w"], info["Cinv"], info["C"]
        max_u2 = Fraction(0)
        worst_b = 0
        for b in range(r):
            ratio = qdiv(W, w[b])
            u2 = ratio * ratio * Cinv[b][b] - W
            assert u2 > 0
            if u2 > max_u2:
                max_u2 = u2
                worst_b = b
        b_chk = 1 if worst_b == 0 else worst_b
        G_sub = [[C[i][j] - qdiv(Fraction(1), W) for j in range(1, r)] for i in range(1, r)]
        G_inv = invert_matrix_q(G_sub)
        beta = [qdiv(W, w[b_chk]) - 1 if i == b_chk else Fraction(-1) for i in range(1, r)]
        u2_dir = sum(beta[i] * G_inv[i][j] * beta[j] for i in range(r - 1) for j in range(r - 1))
        ratio_chk = qdiv(W, w[b_chk])
        assert u2_dir == ratio_chk * ratio_chk * Cinv[b_chk][b_chk] - W
        return max_u2

    def deep_max_u2(typ: str, r: int) -> Fraction:
        C_int, ms_int = extended_cartan_and_marks(typ, r)
        C_ext = [[Fraction(x) for x in row] for row in C_int]
        ms = [Fraction(x) for x in ms_int]
        H = sum(ms)
        n = r + 1
        max_u2 = Fraction(0)
        for a0 in ([0, 2, r // 2] if typ == "D" else [0]):
            idx = [i for i in range(n) if i != a0]
            G_sub = [[C_ext[i][j] for j in idx] for i in idx]
            G_inv = invert_matrix_q(G_sub)
            for b in idx:
                beta = [qdiv(H, ms[b]) - 1 if i == b else Fraction(-1) for i in idx]
                u2 = sum(beta[i] * G_inv[i][j] * beta[j] for i in range(r) for j in range(r))
                assert u2 > 0
                if u2 > max_u2:
                    max_u2 = u2
        return max_u2

    assert shallow_max_u2("D", 25) == Fraction(1324225, 36)
    assert shallow_max_u2("A", 25) == Fraction(11700)
    assert deep_max_u2("D", 24) == Fraction(4324)
    assert deep_max_u2("A", 24) == Fraction(1300)

    # Negative control: rank-25 A_1^25 has W = 25/2 <= 50 and theta6_bar == 0 < 1/12!
    w_a1 = comp_cache[("A", 1)]["W"]
    sw2_a1 = comp_cache[("A", 1)]["sum_w2"]
    W_nc = 25 * w_a1
    sw2_nc = 25 * sw2_a1
    assert W_nc == Fraction(25, 2) <= W_min
    assert qdiv(Fraction(3) * (2 * sw2_nc - W_nc), W_nc * (2 * W_nc - 1)) == 0

    return total


def verify_bachoc_reconciliation():
    niemeier = [
        ("D24", [("D", 24, 1)]),
        ("D16 E8", [("D", 16, 1), ("E", 8, 1)]),
        ("E8^3", [("E", 8, 3)]),
        ("A24", [("A", 24, 1)]),
        ("D12^2", [("D", 12, 2)]),
        ("A17 E7", [("A", 17, 1), ("E", 7, 1)]),
        ("D10 E7^2", [("D", 10, 1), ("E", 7, 2)]),
        ("A15 D9", [("A", 15, 1), ("D", 9, 1)]),
        ("D8^3", [("D", 8, 3)]),
        ("A12^2", [("A", 12, 2)]),
        ("A11 D7 E6", [("A", 11, 1), ("D", 7, 1), ("E", 6, 1)]),
        ("E6^4", [("E", 6, 4)]),
        ("A9^2 D6", [("A", 9, 2), ("D", 6, 1)]),
        ("D6^4", [("D", 6, 4)]),
        ("A8^3", [("A", 8, 3)]),
        ("A7^2 D5^2", [("A", 7, 2), ("D", 5, 2)]),
        ("A6^4", [("A", 6, 4)]),
        ("A5^4 D4", [("A", 5, 4), ("D", 4, 1)]),
        ("D4^6", [("D", 4, 6)]),
        ("A4^6", [("A", 4, 6)]),
        ("A3^8", [("A", 3, 8)]),
        ("A2^12", [("A", 2, 12)]),
        ("A1^24", [("A", 1, 24)]),
    ]
    rows = {}
    for name, comps in niemeier:
        n_verts = 0
        g1_sq = 0
        for typ, r, mult in comps:
            C_ext, _ = extended_cartan_and_marks(typ, r)
            n_verts += mult * (r + 1)
            g1_sq += mult * sum(sum(row) for row in C_ext)
        rows[name] = (n_verts, g1_sq)

    min_v = min(v for v, _ in rows.values())
    assert min_v == 25
    min_names = {k for k, (v, _) in rows.items() if v == min_v}
    assert min_names == {"D24", "A24"}
    assert rows["A24"][1] == 0
    assert rows["D24"][1] == 2
    # Negative control: perturbing one diagonal entry of tilde D_24 breaks C * m == 0 and 1^T C 1 == 2
    C_d24, ms_d24 = extended_cartan_and_marks("D", 24)
    C_d24[0][0] = 3
    assert sum(C_d24[0][j] * ms_d24[j] for j in range(25)) != 0
    assert sum(sum(row) for row in C_d24) == 3 != 2
    return len(rows)


def verify_receipt_consistency(live_harmonics):
    rec = json.loads(RECEIPTS.joinpath("fs_25va_receipt.json").read_text())
    assert rec["ticket"] == "fs-25va" and rec["verdict"] == "PROMOTE"
    assert rec["exact_Q_no_float_LP"] is True

    sh = rec["shallow_hole_census_Rsh2_gt_1_98"]
    assert sh["total_rank25_ade_diagrams_W_gt_50"] == 13530
    assert sh["n_theta6_gt_1_12"] == 13530 and sh["n_M_loc_gt_0"] == 13530
    assert sh["n_failing_theta6_le_1_12"] == 0 and sh["n_failing_M_loc_le_0"] == 0
    d25 = sh["D25_exact"]
    assert Fraction(d25["W"]) == 4900
    assert Fraction(d25["R_sh_sq"]) == Fraction(9799, 4900)
    assert Fraction(d25["theta6_bar_exact"]) == Fraction(338859, 2400755)
    assert Fraction(d25["M_loc_exact"]) == Fraction(13373419, 240075500)
    assert Fraction(d25["g1_norm_sq_exact"]) == Fraction(367, 196)
    ps = sh["polar_simplex_within_cell_scales_Q"]
    assert Fraction(ps["D24_deep_max_u2"]) == 4324
    assert Fraction(ps["A24_deep_max_u2"]) == 1300
    assert Fraction(ps["D25_shallow_max_u2"]) == Fraction(1324225, 36)
    assert Fraction(ps["A25_shallow_max_u2"]) == 11700

    ba = rec["bachoc_2502_08819v2_reconciliation"]
    assert ba["min_deep_hole_vertex_count"] == 25
    assert set(ba["min_vertex_orbits"]) == {"D24", "A24"}
    assert ba["D24_grad_norm_sq"] == 2 and ba["A24_grad_norm_sq"] == 0

    # Cross-check live exact-Q harmonic invariants bit-for-bit against archived receipt
    hu = rec["u18_u20_harmonics_exact_Q"]
    for k, info in live_harmonics.items():
        ks = str(k)
        assert hu[ks]["dim_H24"] == info["dim_H24"]
        assert Fraction(hu[ks]["c_k4_sq"]) == info["c_k4_sq"]
        assert Fraction(hu[ks]["c_k4_ck6"]) == info["c_k4_ck6"]
        assert hu[ks]["r4_nonzero"] is info["r4_nonzero"]
        assert hu[ks]["r6_nonzero"] is info["r6_nonzero"]
        assert hu[ks]["cs_det_zero"] is info["cs_det_zero"]

    g80 = rec["u18_u20_80dps_gram_and_pmax"]
    for sub, exp_dim in [("H0_only", 11), ("H0_12_16", 25), ("H0_12_16_18", 32), ("H0_12_16_18_20", 39)]:
        sinfo = g80["subset_gram_and_F_lb"][sub]
        assert sinfo["dim"] == exp_dim and sinfo["corr_rank_gt_1e12"] == exp_dim
    pm = g80["pmax_nopair_bm_grid200"]
    p0 = Decimal(str(pm["H0_only"]))
    p1216 = Decimal(str(pm["H0_12_16"]))
    p18 = Decimal(str(pm["H0_12_16_18"]))
    p20 = Decimal(str(pm["H0_12_16_18_20"]))
    assert p0 < p1216 < p18 < p20
    assert p20 - p1216 == Decimal("0.73048")


def main():
    t0 = time.perf_counter_ns()
    ast_zero_float_audit(Path(__file__).resolve())
    n_sh = verify_shallow_hole_census_and_polar_scales()
    n_ba = verify_bachoc_reconciliation()
    live_h = verify_u12_to_u24_harmonics_live()
    verify_receipt_consistency(live_h)
    ms = (time.perf_counter_ns() - t0) // 1000000
    print(f"[PASS] fs-25va zero-float exact Q: {n_sh}/{n_sh} rank-25 ADE shallow holes (W>50) theta6>1/12 & M_loc>0,")
    print(f"       D_25 polar norm^2=1324225/36 vs D_24=4324, {n_ba}-hole Bachoc reconciliation (A24=0, D24=2),")
    print(f"       live exact-Q U_12..U_24 c_k4^2/CS-det & 80-dps p_max lift (+0.73048) verified in {ms} ms!")


if __name__ == "__main__":
    main()
