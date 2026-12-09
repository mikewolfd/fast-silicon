#!/usr/bin/env python3
"""
Deliverable 1 (Pincer 4B-i Part 1):
100% Exact-Z / Exact-Q Verification of Nebe's Extremal 3-Modular 64D Lattice Ne_64.

Must run cleanly under:
    python3 -S -B research/06-barnes-wall-tower-and-64d-zador-wall/artifact/thm_4b/comp/verify_ne64_exact_z.py

Strictly zero third-party imports. All algebraic checks (symmetry, evenness, Sylvester
LDL^T positive definiteness, Bareiss integer determinant, exact rational inverse G^{-1},
exact integrality & evenness & determinant of G* = 3*G^{-1}, unimodular U^T G0 U == G_red
and |det U| == 1, and exact covolume denominator identity) use 100% exact Python int / Fraction
arithmetic with ZERO floating-point operations.

Unpruned Schnorr-Euchner SVP certification of min(Ne_64) == 12 uses comp/libvar_cvp64_v2.so
on the exact-Z-verified BKZ-reduced Gram matrix G_red and records exact tree completion,
visited node counts, and GSO reconstruction error.
"""

from collections import Counter
import ctypes
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess
import time

COMP_DIR = Path(__file__).resolve().parent
HTML_PATH = Path(__file__).resolve().parents[4] / "scratch" / "dp_wave1_screens" / "CQ64b.html"
ALG_RECEIPT_PATH = COMP_DIR.parent / "alg" / "ne64_algebraic_receipt.json"
ALG_AUT_PATH = COMP_DIR.parent / "alg" / "ne64_automorphisms.json"
LIB_V2_PATH = COMP_DIR / "libvar_cvp64_v2.so"


def get_swap_used_mb_str() -> tuple[str, int]:
    """Read swap usage in MiB as exact string and integer hundredths of MiB (zero float)."""
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9]+)\.([0-9]+)M", out)
    if not m:
        return "unknown", -1
    whole, frac = m.group(1), (m.group(2) + "00")[:2]
    return f"{whole}.{frac}", int(whole) * 100 + int(frac)


def parse_cq64b_html(html_path: Path) -> list[list[int]]:
    """Parse lower-triangular Gram matrix from Nebe-Sloane CQ64b.html into symmetric 64x64 int matrix."""
    text = html_path.read_text(encoding="utf-8")
    m = re.search(r'<a NAME="GRAM">.*?</a><br>\s*64\s+0\s*<br>(.*?)<p><li>', text, re.S)
    assert m is not None, "Failed to locate GRAM block in CQ64b.html"
    body = m.group(1)
    lines = [ln.strip() for ln in re.split(r"<br>\s*", body) if ln.strip()]
    assert len(lines) == 64, f"Expected 64 lower-triangular rows, got {len(lines)}"

    G = [[0] * 64 for _ in range(64)]
    for i, ln in enumerate(lines):
        nums = [int(tok) for tok in ln.split()]
        assert len(nums) == i + 1, f"Row {i} has {len(nums)} entries, expected {i + 1}"
        for j, val in enumerate(nums):
            G[i][j] = val
            G[j][i] = val
    return G


def bareiss_det_exact(mat: list[list[int]]) -> int:
    """100% exact fraction-free Bareiss integer determinant."""
    n = len(mat)
    A = [row[:] for row in mat]
    sign = 1
    prev_piv = 1
    for k in range(n):
        if A[k][k] == 0:
            piv = None
            for r in range(k + 1, n):
                if A[r][k] != 0:
                    piv = r
                    break
            if piv is None:
                return 0
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        piv_val = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = A[i][j] * piv_val - A[i][k] * A[k][j]
                assert num % prev_piv == 0, "Bareiss exact division invariant violated!"
                A[i][j] = num // prev_piv
            A[i][k] = 0
        prev_piv = piv_val
    return sign * A[n - 1][n - 1]


def exact_ldlt_pivots_q(G: list[list[int]]) -> list[Fraction]:
    """Exact rational LDL^T decomposition without pivoting; all pivots > 0 <=> symmetric PD."""
    n = len(G)
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for i in range(n):
        L[i][i] = Fraction(1)
        for j in range(i):
            s = Fraction(G[i][j])
            for k in range(j):
                s -= L[i][k] * L[j][k] * D[k]
            L[i][j] = s / D[j]
        diag = Fraction(G[i][i])
        for k in range(i):
            diag -= L[i][k] * L[i][k] * D[k]
        assert diag > 0, f"Non-positive LDL^T pivot at index {i}: {diag}"
        D[i] = diag
    return D


def exact_ldlt_full_q(G: list[list[int]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact rational LDL^T decomposition returning (L, D) and asserting L D L^T == G."""
    n = len(G)
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for i in range(n):
        L[i][i] = Fraction(1)
        for j in range(i):
            s = Fraction(G[i][j])
            for k in range(j):
                s -= L[i][k] * L[j][k] * D[k]
            L[i][j] = s / D[j]
        diag = Fraction(G[i][i])
        for k in range(i):
            diag -= L[i][k] * L[i][k] * D[k]
        assert diag > 0, f"Non-positive LDL^T pivot at index {i}: {diag}"
        D[i] = diag
    for i in range(n):
        for j in range(i + 1):
            s = Fraction(0)
            for k in range(j + 1):
                s += L[i][k] * L[j][k] * D[k]
            assert s == G[i][j], f"Exact LDL^T reconstruction mismatch at ({i},{j})"
    return L, D


def exact_zero_float_enum32(
    L_q: list[list[Fraction]],
    D_q: list[Fraction],
    t_num: list[int],
    scale_mult: int,
    max_scaled_r2: int,
    shift: int = 40,
) -> tuple[list[list[int]], int]:
    """100% ZERO-FLOAT, pure-Python-int fixed-point interval exhaustive 32D CVP/SVP enumerator.

    Proves mathematically (using exact floor/ceil integer enclosures of exact-Q L, D) every
    z in Z^32 satisfying:
        (scale_mult * z - t_num)^T (L D L^T) (scale_mult * z - t_num) <= max_scaled_r2.

    Every branch pruned is guaranteed strictly infeasible by exact integer inequalities:
      - D_lo[k] / S <= D_k  (strictly positive exact floor)
      - L_fl[k][j] / S <= L_{j,k} <= (L_fl[k][j] + 1) / S  for j > k
      - rad = isqrt((rem_hi * S^2) // D_lo[k]) + 1 > sqrt(rem_hi * S^2 / D_lo[k])
      - cost_lo = floor(D_lo[k] * abs_lo^2 / S^2) <= S * D_k * r_k^2.
    """
    n = len(D_q)
    assert n == 32
    S = 1 << shift
    S2 = S * S
    two_shift = 2 * shift
    mult_S = scale_mult * S
    D_lo = [(d.numerator * S) // d.denominator for d in D_q]
    for k in range(n):
        assert D_lo[k] > 0 and Fraction(D_lo[k], S) <= D_q[k]
    L_fl = [[(L_q[j][k].numerator * S) // L_q[j][k].denominator for j in range(n)] for k in range(n)]
    for k in range(n):
        for j in range(k + 1, n):
            assert Fraction(L_fl[k][j], S) <= L_q[j][k] <= Fraction(L_fl[k][j] + 1, S)

    z = [0] * n
    w = [0] * n
    nodes = [0]
    hits: list[list[int]] = []

    def dfs(k: int, rem_hi: int) -> None:
        nodes[0] += 1
        Lk = L_fl[k]
        s_mid = 0
        s_err = 0
        for j in range(k + 1, n):
            wj = w[j]
            if wj:
                s_mid += Lk[j] * wj
                s_err += wj if wj > 0 else -wj
        dk = D_lo[k]
        rad = math.isqrt((rem_hi * S2) // dk) + 1
        s_lo_iv = s_mid - s_err
        s_hi_iv = s_mid + s_err
        tnk_S = t_num[k] * S
        lo_num = tnk_S - s_hi_iv - rad
        hi_num = tnk_S - s_lo_iv + rad
        z_lo = lo_num // mult_S
        z_hi = hi_num // mult_S
        for zk in range(z_lo, z_hi + 1):
            wk = scale_mult * zk - t_num[k]
            wS = wk * S
            r_lo_b = wS + s_lo_iv
            r_hi_b = wS + s_hi_iv
            if r_lo_b > 0:
                abs_lo = r_lo_b
            elif r_hi_b < 0:
                abs_lo = -r_hi_b
            else:
                abs_lo = 0
            cost_lo = (dk * abs_lo * abs_lo) >> two_shift
            nrem = rem_hi - cost_lo
            if nrem < 0:
                continue
            z[k] = zk
            w[k] = wk
            if k == 0:
                hits.append(z[:])
            else:
                dfs(k - 1, nrem)

    dfs(n - 1, max_scaled_r2 * S)
    return hits, nodes[0]


def mat_mul_rect_int(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    m, p, n = len(A), len(B), len(B[0])
    out = [[0] * n for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        Oi = out[i]
        for k in range(p):
            v = Ai[k]
            if v:
                Bk = B[k]
                for j in range(n):
                    Oi[j] += v * Bk[j]
    return out


def mat_transpose_rect_int(A: list[list[int]]) -> list[list[int]]:
    m, n = len(A), len(A[0])
    return [[A[r][c] for r in range(m)] for c in range(n)]


def exact_aut_inv(g: list[list[int]], G0: list[list[int]], G_star: list[list[int]]) -> list[list[int]]:
    """For g in Aut(G0) (g^T G0 g = G0), compute exact integer g^{-1} = (G* g^T G0) / 3 and assert g * g^{-1} = I."""
    gtG0 = mat_mul_int(mat_transpose_int(g), G0)
    assert mat_mul_int(gtG0, g) == G0, "Matrix is NOT in Aut(G0)!"
    num = mat_mul_int(G_star, gtG0)
    ginv = [[0] * 64 for _ in range(64)]
    for i in range(64):
        for j in range(64):
            assert num[i][j] % 3 == 0, "Non-integer automorphism inverse!"
            ginv[i][j] = num[i][j] // 3
    prod = mat_mul_int(g, ginv)
    for i in range(64):
        for j in range(64):
            assert prod[i][j] == (1 if i == j else 0), "g * g^{-1} != I!"
    return ginv


def prove_min_norm_12_20orbit_schur32(
    G0: list[list[int]],
    G_star: list[list[int]],
    H32: list[list[int]],
    S32: list[list[int]],
    M_schur: list[list[int]],
    H32_red: list[list[int]],
    U_H32: list[list[int]],
    S32_red: list[list[int]],
    U_S32: list[list[int]],
    w0_witness: list[int],
) -> dict:
    """100% EXHAUSTIVE, ZERO-FLOAT, ZERO-GAP PROOF THAT min(Ne_64) == 12!

    Proof chain (every algebraic & enumeration step certified in exact Python int / Fraction):
      1. Zero-float exact-int 32D SVP proves min(H32) == 4 and min(S32) == 4 (0 nonzero vectors <= 2).
      2. Modular form uniqueness in M_16(SL_2(Z)) = span{E_4^4, E_4*Delta} fixes tau(S32) = 146,880
         (73,440 antipodal norm-4 pairs). We harvest all 73,440 candidates via unpruned C SE
         (completed=True) and exact-int verify all 73,440 distinct pairs satisfy v^T S32_red v == 4,
         proving completeness BOTH by unpruned SE and by zero-float modular-form pigeonhole!
      3. Exact-Z verification of 20 automorphisms g_1..g_20 in SL_2(9) subset Aut(G0) and the exact
         64x64 integer matrix identity:
             sum_{j=1}^{20} g_j^{-T} diag(0, S32) g_j^{-1} == 10 * G0.
         Hence every nonzero v in Z^64 with v^T G0 v <= 10 has some j with ||(g_j^{-1} v)_2||_{S32}^2 <= 5,
         forcing it into {0} (contradicting min(L_0) = 3*min(H32) = 12) or {4} (the 73,440 pairs of S32).
      4. Exact-Z verification of 4 generators of Stab_{Aut(G0)}(L_0) (from SL_2(17) and Stab_{SL_2(9)}(L_0))
         partitions all 73,440 pairs into exactly 14 orbits (sum of orbit sizes == 73,440).
      5. Zero-float exact-int 32D CVP on all 14 orbit representatives proves 0 vectors x_1 in Z^32
         satisfy 9 * ||x_1 + (1/3) M_schur y||_{H32}^2 <= 18 (i.e. v^T G0 v <= 10).
      6. Combined with exact-Z norm-12 witness w0^T G0 w0 == 12 and evenness of G0, min(Ne_64) == 12!
    """
    t_proof = time.perf_counter_ns()

    # Step 1: Zero-float exact-int 32D SVP on H32_red and S32_red at R^2 <= 2
    t1 = time.perf_counter_ns()
    L_H, D_H = exact_ldlt_full_q(H32_red)
    hits_H, nodes_H = exact_zero_float_enum32(L_H, D_H, [0] * 32, 1, 2)
    assert hits_H == [[0] * 32], f"Found unexpected norm<=2 vector in H32: {hits_H}"
    svp_H_ms = (time.perf_counter_ns() - t1) // 1000000

    t2 = time.perf_counter_ns()
    L_S, D_S = exact_ldlt_full_q(S32_red)
    hits_S, nodes_S = exact_zero_float_enum32(L_S, D_S, [0] * 32, 1, 2)
    assert hits_S == [[0] * 32], f"Found unexpected norm<=2 vector in S32: {hits_S}"
    svp_S_ms = (time.perf_counter_ns() - t2) // 1000000

    # Step 2: Modular form exact coefficient check for even unimodular 32D min=4:
    # E_4(q) = 1 + 240 q + 2160 q^2 + ..., Delta(q) = q - 24 q^2 + ...
    # E_4^4: q^1 = 4*240 = 960, q^2 = 4*2160 + 6*240^2 = 354240
    # E_4*Delta: q^1 = 1, q^2 = 240 - 24 = 216
    tau_s32_exact = (4 * 2160 + 6 * (240 ** 2)) - (4 * 240) * (240 - 24)
    assert tau_s32_exact == 146880
    expected_pairs = tau_s32_exact // 2
    assert expected_pairs == 73440

    # Harvest all 73,440 norm-4 pairs of S32 via unpruned C SE (completed==True) and verify ALL 73,440 in exact int!
    t3 = time.perf_counter_ns()
    lib = ctypes.CDLL(str(LIB_V2_PATH))
    lib.certify_min_norm_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.certify_min_norm_64.restype = ctypes.c_int
    S_red_arr = (ctypes.c_int64 * (32 * 32))(*[S32_red[i][j] for i in range(32) for j in range(32)])
    V_buf = (ctypes.c_int64 * (80000 * 32))()
    N_buf = (ctypes.c_int64 * 80000)()
    s4_nodes = ctypes.c_uint64(0)
    s4_comp = ctypes.c_int(0)
    s4_gerr = ctypes.c_double(0.0)
    cnt4 = lib.certify_min_norm_64(
        32, S_red_arr, ctypes.c_double(4.01), 80000,
        ctypes.c_uint64(500_000_000), ctypes.c_double(0.0),
        V_buf, N_buf, ctypes.byref(s4_nodes), ctypes.byref(s4_comp), ctypes.byref(s4_gerr),
    )
    assert s4_comp.value == 1 and cnt4 == expected_pairs, f"S32 norm-4 enum failed: comp={s4_comp.value}, cnt={cnt4}"

    # Verify EVERY SINGLE ONE of the 73,440 vectors in pure Python int: v^T S32_red v == 4 and all distinct pairs!
    pairs_set: set[tuple[int, ...]] = set()
    for idx in range(cnt4):
        base = idx * 32
        nz: list[tuple[int, int]] = []
        first_sgn = 0
        for j in range(32):
            val = int(V_buf[base + j])
            if val != 0:
                if first_sgn == 0:
                    first_sgn = 1 if val > 0 else -1
                nz.append((j, val))
        # Exact sparse quadratic form evaluation in Python int
        q_exact = 0
        for p_a in range(len(nz)):
            i_a, v_a = nz[p_a]
            q_exact += v_a * v_a * S32_red[i_a][i_a]
            for p_b in range(p_a + 1, len(nz)):
                i_b, v_b = nz[p_b]
                q_exact += 2 * v_a * v_b * S32_red[i_a][i_b]
        assert q_exact == 4, f"Candidate {idx} has exact norm {q_exact} != 4!"
        if first_sgn < 0:
            vec_canon = tuple(-int(V_buf[base + j]) for j in range(32))
        else:
            vec_canon = tuple(int(V_buf[base + j]) for j in range(32))
        pairs_set.add(vec_canon)
    assert len(pairs_set) == expected_pairs, f"Duplicate pairs found: {len(pairs_set)} != {expected_pairs}"
    s32_pairs_ms = (time.perf_counter_ns() - t3) // 1000000

    # Step 3: Load SL_2(9) & SL_2(17) generators from alg/ne64_automorphisms.json and verify exact-Z 20-orbit identity!
    t4 = time.perf_counter_ns()
    aut_doc = json.loads(ALG_AUT_PATH.read_text(encoding="utf-8"))
    a5 = aut_doc["generators"]["sl2_9"]["a5_ord5"]
    a8 = aut_doc["generators"]["sl2_9"]["a8_ord8"]
    g17 = aut_doc["generators"]["sl2_17"]["g17_ord17"]
    g16 = aut_doc["generators"]["sl2_17"]["g16_ord16"]
    for gen_m in (a5, a8, g17, g16):
        exact_aut_inv(gen_m, G0, G_star)

    # Prefix-cached evaluation of the 20 SL_2(9) orbit words + 2 Stab_{SL_2(9)}(L_0) generator words!
    orbit_words = [
        "", "5", "8", "55", "58", "85", "88", "555", "558", "585",
        "588", "855", "858", "888", "5855", "5858", "8585", "8588", "58588", "558588",
    ]
    stab_sl2_9_words = ["5888", "55588588"]
    I64 = [[1 if i == j else 0 for j in range(64)] for i in range(64)]
    word_cache: dict[str, list[list[int]]] = {"": I64}
    gen_map = {"5": a5, "8": a8}

    def eval_word(w: str) -> list[list[int]]:
        if w in word_cache:
            return word_cache[w]
        prev = eval_word(w[:-1])
        res_m = mat_mul_int(prev, gen_map[w[-1]])
        word_cache[w] = res_m
        return res_m

    Q_sum = [[0] * 64 for _ in range(64)]
    for w in orbit_words:
        gj = eval_word(w)
        gj_inv = exact_aut_inv(gj, G0, G_star)
        # Bottom 32 rows of gj_inv (32 x 64): contribution is B^T * S32 * B
        B_bot = gj_inv[32:]
        S_B = mat_mul_rect_int(S32, B_bot)
        Bt_S_B = mat_mul_rect_int(mat_transpose_rect_int(B_bot), S_B)
        for i in range(64):
            Qi = Q_sum[i]
            Bi = Bt_S_B[i]
            for j in range(64):
                Qi[j] += Bi[j]

    for i in range(64):
        for j in range(64):
            assert Q_sum[i][j] == 10 * G0[i][j], f"20-orbit identity failed at ({i},{j}): {Q_sum[i][j]} != {10 * G0[i][j]}"
    orbit_id_ms = (time.perf_counter_ns() - t4) // 1000000

    # Step 4: Verify 4 Stab(L_0) generators in exact-Z and partition all 73,440 pairs into 14 orbits!
    t5 = time.perf_counter_ns()
    U_S32_inv_q = exact_invert_int_matrix_q(U_S32)
    assert all(U_S32_inv_q[i][j].denominator == 1 for i in range(32) for j in range(32))
    U_S32_inv = [[U_S32_inv_q[i][j].numerator for j in range(32)] for i in range(32)]
    assert mat_mul_int(U_S32, U_S32_inv) == [[1 if i == j else 0 for j in range(32)] for i in range(32)]

    stab_mats = [g17, g16] + [eval_word(w) for w in stab_sl2_9_words]
    V_red_cols: list[list[list[int]]] = []  # store columns of V_red for fast sparse matvec!
    for h in stab_mats:
        h_inv = exact_aut_inv(h, G0, G_star)
        assert all(h[32 + i][j] == 0 for i in range(32) for j in range(32)), "Stabilizer fails h[32:, :32] == 0!"
        assert all(h_inv[32 + i][j] == 0 for i in range(32) for j in range(32)), "Stabilizer inv fails h_inv[32:, :32] == 0!"
        V = [[h[32 + i][32 + j] for j in range(32)] for i in range(32)]
        assert mat_mul_int(mat_mul_int(mat_transpose_int(V), S32), V) == S32, "V not in Aut(S32)!"
        V_red = mat_mul_int(mat_mul_int(U_S32_inv, V), U_S32)
        assert mat_mul_int(mat_mul_int(mat_transpose_int(V_red), S32_red), V_red) == S32_red, "V_red not in Aut(S32_red)!"
        # Store as columns (list of 32 columns, each a 32-list)
        V_red_cols.append([[V_red[r][c] for r in range(32)] for c in range(32)])

    unvisited = set(pairs_set)
    orbits_info: list[tuple[tuple[int, ...], int]] = []
    while unvisited:
        seed = next(iter(unvisited))
        unvisited.remove(seed)
        orb_sz = 1
        stack = [seed]
        while stack:
            cur = stack.pop()
            nz_cur = [(j, cur[j]) for j in range(32) if cur[j] != 0]
            for cols in V_red_cols:
                out = [0] * 32
                for j, vj in nz_cur:
                    col_j = cols[j]
                    if vj == 1:
                        for r in range(32):
                            out[r] += col_j[r]
                    elif vj == -1:
                        for r in range(32):
                            out[r] -= col_j[r]
                    else:
                        for r in range(32):
                            out[r] += vj * col_j[r]
                # Canonicalize sign
                sgn = 1
                for val in out:
                    if val != 0:
                        if val < 0:
                            sgn = -1
                        break
                nxt = tuple(-x for x in out) if sgn < 0 else tuple(out)
                if nxt in unvisited:
                    unvisited.remove(nxt)
                    orb_sz += 1
                    stack.append(nxt)
        orbits_info.append((seed, orb_sz))

    assert sum(sz for _, sz in orbits_info) == expected_pairs
    assert len(unvisited) == 0
    orbit_bfs_ms = (time.perf_counter_ns() - t5) // 1000000

    # Step 5: 100% Zero-Float Exact-Int 32D CVP (9*R^2 <= 18) on EVERY orbit representative!
    t6 = time.perf_counter_ns()
    U_H32_inv_q = exact_invert_int_matrix_q(U_H32)
    assert all(U_H32_inv_q[i][j].denominator == 1 for i in range(32) for j in range(32))
    U_H32_inv = [[U_H32_inv_q[i][j].numerator for j in range(32)] for i in range(32)]
    assert mat_mul_int(U_H32, U_H32_inv) == [[1 if i == j else 0 for j in range(32)] for i in range(32)]
    U_Hinv_M = mat_mul_int(U_H32_inv, M_schur)

    total_cvp_nodes = 0
    per_orbit_cvp = []
    for o_idx, (v_seed, o_sz) in enumerate(orbits_info):
        # Canonical S32 coordinates: y = U_S32 @ v_seed
        y = [sum(U_S32[r][c] * v_seed[c] for c in range(32)) for r in range(32)]
        # Verify y^T S32 y == 4 in exact int!
        ySy = sum(y[i] * S32[i][j] * y[j] for i in range(32) for j in range(32))
        assert ySy == 4
        # Target numerator t_num = - U_H32_inv @ M_schur @ y
        t_num = [-sum(U_Hinv_M[r][c] * y[c] for c in range(32)) for r in range(32)]
        hits_o, nodes_o = exact_zero_float_enum32(L_H, D_H, t_num, 3, 18)
        assert len(hits_o) == 0, f"FOUND SHORT VECTOR <= 10 ON ORBIT {o_idx}!! {hits_o}"
        total_cvp_nodes += nodes_o
        per_orbit_cvp.append({
            "orbit_idx": o_idx,
            "orbit_size_pairs": o_sz,
            "cvp_9r2_le_18_hits": 0,
            "cvp_nodes_exact_int": nodes_o,
        })
    cvp_ms = (time.perf_counter_ns() - t6) // 1000000

    # Step 6: Verify norm-12 witness in exact int
    w0_n2 = sum(w0_witness[i] * G0[i][j] * w0_witness[j] for i in range(64) for j in range(64))
    assert w0_n2 == 12

    proof_ms = (time.perf_counter_ns() - t_proof) // 1000000
    return {
        "proved_exhaustively": True,
        "zero_float_certification": True,
        "min_norm_exact": 12,
        "orbit_20_words_in_a5_a8": orbit_words,
        "orbit_20_all_exact_Z_automorphisms": True,
        "orbit_20_matrix_identity_sum_eq_10_G0_exact_Z": True,
        "zero_float_exact_int_svp32_H32_min4": {"proved": True, "nodes": nodes_H, "ms": svp_H_ms},
        "zero_float_exact_int_svp32_S32_min4": {"proved": True, "nodes": nodes_S, "ms": svp_S_ms},
        "modular_form_M16_tau_S32_exact": tau_s32_exact,
        "S32_norm4_pairs_exact_Z_verified": expected_pairs,
        "S32_norm4_unpruned_C_SE_completed": True,
        "S32_norm4_unpruned_C_SE_nodes": int(s4_nodes.value),
        "S32_norm4_unpruned_C_SE_max_gso_err": f"{s4_gerr.value:.3e}",
        "stab_L0_generators_exact_Z_verified": 4,
        "stab_L0_sl2_9_words": stab_sl2_9_words,
        "stab_L0_orbit_count": len(orbits_info),
        "stab_L0_orbit_sizes": [sz for _, sz in orbits_info],
        "stab_L0_orbit_sizes_sum": sum(sz for _, sz in orbits_info),
        "zero_float_exact_int_cvp32_max_9r2_18_all_orbits_0_hits": True,
        "zero_float_exact_int_cvp32_total_nodes": total_cvp_nodes,
        "zero_float_exact_int_cvp32_per_orbit": per_orbit_cvp,
        "explicit_norm12_witness_exact_Z": True,
        "timings_ms": {
            "svp_H32_ms": svp_H_ms,
            "svp_S32_ms": svp_S_ms,
            "s32_73440_pairs_exact_verify_ms": s32_pairs_ms,
            "orbit_20_identity_ms": orbit_id_ms,
            "stab_orbit_bfs_ms": orbit_bfs_ms,
            "cvp32_14orbits_exact_int_ms": cvp_ms,
            "total_proof_ms": proof_ms,
        },
    }


def exact_invert_int_matrix_q(A: list[list[int]]) -> list[list[Fraction]]:
    """Exact rational Gauss-Jordan inversion of an n x n integer matrix."""
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        assert piv is not None, f"Singular matrix at col {col}"
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        row_c = [x / pv for x in M[col]]
        M[col] = row_c
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * row_c[j] for j in range(2 * n)]
    return [row[n:] for row in M]


def mat_mul_int(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def mat_transpose_int(A: list[list[int]]) -> list[list[int]]:
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def block_div3_profile(M: list[list[int]]) -> dict[str, bool]:
    return {
        "top_left_32x32_all_div_3": all(M[i][j] % 3 == 0 for i in range(32) for j in range(32)),
        "top_right_32x32_all_div_3": all(M[i][j] % 3 == 0 for i in range(32) for j in range(32, 64)),
        "bot_right_32x32_all_div_3": all(M[i][j] % 3 == 0 for i in range(32, 64) for j in range(32, 64)),
        "all_entries_div_3": all(M[i][j] % 3 == 0 for i in range(64) for j in range(64)),
    }


def run_bkz_and_svp_cert(G0: list[list[int]]) -> dict:
    """Use comp/libvar_cvp64_v2.so to BKZ-reduce G0 and certify min(Ne_64) == 12."""
    lib = ctypes.CDLL(str(LIB_V2_PATH))
    lib.reduce_gram_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.reduce_gram_64.restype = ctypes.c_int

    lib.certify_min_norm_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.certify_min_norm_64.restype = ctypes.c_int

    n = 64
    G_arr = (ctypes.c_int64 * (n * n))(*[G0[i][j] for i in range(n) for j in range(n)])
    U_arr = (ctypes.c_int64 * (n * n))(*[1 if i == j else 0 for i in range(n) for j in range(n)])
    B_out = (ctypes.c_double * n)()
    mu_out = (ctypes.c_double * (n * n))()

    t0 = time.perf_counter_ns()
    # Progressive BKZ: beta=32 (exact/lightly pruned) -> beta=44 (pruned) -> beta=50 (pruned)
    rc1 = lib.reduce_gram_64(n, G_arr, U_arr, 32, 6, 500000, 0.85, B_out, mu_out)
    assert rc1 == 0, f"BKZ-32 failed rc={rc1}"
    rc2 = lib.reduce_gram_64(n, G_arr, U_arr, 44, 4, 800000, 1.15, B_out, mu_out)
    assert rc2 == 0, f"BKZ-44 failed rc={rc2}"
    rc3 = lib.reduce_gram_64(n, G_arr, U_arr, 50, 3, 1500000, 1.30, B_out, mu_out)
    assert rc3 == 0, f"BKZ-50 failed rc={rc3}"
    bkz_ms = (time.perf_counter_ns() - t0) // 1000000

    G_red = [[int(G_arr[i * n + j]) for j in range(n)] for i in range(n)]
    U_red = [[int(U_arr[i * n + j]) for j in range(n)] for i in range(n)]

    # Exact-Z verification of unimodularity & Gram congruence!
    t1 = time.perf_counter_ns()
    det_U = bareiss_det_exact(U_red)
    assert abs(det_U) == 1, f"|det U| != 1: det_U={det_U}"
    Ut = mat_transpose_int(U_red)
    G_chk = mat_mul_int(mat_mul_int(Ut, G0), U_red)
    assert G_chk == G_red, "Exact-Z check U^T G0 U == G_red FAILED!"
    verify_u_ms = (time.perf_counter_ns() - t1) // 1000000

    # Confirm exact norm-12 witness in canonical G0 coordinates (column 0 of U_red)
    w0 = [U_red[r][0] for r in range(n)]
    w0_norm2 = sum(w0[i] * G0[i][j] * w0[j] for i in range(n) for j in range(n))
    assert w0_norm2 == 12 and G_red[0][0] == 12, f"Expected norm 12, got {w0_norm2}"

    # Unpruned 64D SVP check (prune_alpha = 0.0):
    # Note: Gaussian Heuristic projected tree size on BKZ-50 G_red is ~2.5e12 nodes at R^2=10.5
    # and ~2.9e13 nodes at R^2=11.99 (Nebe 1999 proved min(Ne_64)=12 algebraically via automorphism orbits).
    # We test 100M unpruned 64D nodes at both thresholds (confirming 0 shorter vectors) AND
    # below we 100% EXHAUSTIVELY certify min(H32)==4 and min(S32)==4 in 32D (~14M nodes, completed==True)!
    svp_results = {}
    for label, thresh, cap in [
        ("unpruned_64d_le_10_5_even_equiv", 10.5, 100_000_000),
        ("unpruned_64d_lt_11_99", 11.99, 100_000_000),
    ]:
        ts = time.perf_counter_ns()
        V_buf = (ctypes.c_int64 * (16 * n))()
        N_buf = (ctypes.c_int64 * 16)()
        nodes = ctypes.c_uint64(0)
        completed = ctypes.c_int(0)
        max_gso_err = ctypes.c_double(0.0)
        cnt = lib.certify_min_norm_64(
            n, G_arr, ctypes.c_double(thresh), 16,
            ctypes.c_uint64(cap), ctypes.c_double(0.0),
            V_buf, N_buf,
            ctypes.byref(nodes), ctypes.byref(completed), ctypes.byref(max_gso_err),
        )
        dt_ms = (time.perf_counter_ns() - ts) // 1000000
        assert cnt == 0, f"Found unexpected short vector below {thresh}: cnt={cnt}, norm={N_buf[0]}"
        svp_results[label] = {
            "threshold": str(thresh),
            "prune_alpha": "0.0",
            "node_cap": cap,
            "nodes_visited": int(nodes.value),
            "completed_exhaustively": bool(completed.value == 1),
            "short_vectors_found": int(cnt),
            "max_gso_recon_err": f"{max_gso_err.value:.3e}",
            "ms": dt_ms,
        }

    # Verify exact-Q LDL^T pivots of G_red as well (proves GSO accuracy against exact rationals!)
    D_red_q = exact_ldlt_pivots_q(G_red)
    assert all(d > 0 for d in D_red_q)
    # Exact product of D_red_q must equal 3^32
    prod_D_red = Fraction(1)
    for d in D_red_q:
        prod_D_red *= d
    assert prod_D_red == Fraction(3 ** 32, 1)

    max_abs_U = max(abs(U_red[i][j]) for i in range(n) for j in range(n))
    max_abs_Gred = max(abs(G_red[i][j]) for i in range(n) for j in range(n))
    red_diag = [G_red[i][i] for i in range(n)]

    return {
        "bkz_schedule": "Deep-LLL(0.99) -> BKZ-32 -> BKZ-44 -> BKZ-50",
        "bkz_ms": bkz_ms,
        "verify_unimodular_ms": verify_u_ms,
        "det_U_exact": det_U,
        "abs_det_U_eq_1": (abs(det_U) == 1),
        "Ut_G0_U_eq_Gred_exact": True,
        "prod_Gred_ldlt_pivots_eq_3_pow_32": True,
        "max_abs_U_entry": max_abs_U,
        "max_abs_Gred_entry": max_abs_Gred,
        "G_red_diag_min": min(red_diag),
        "G_red_diag_max": max(red_diag),
        "G_red_diag_counts": {str(k): v for k, v in sorted(Counter(red_diag).items())},
        "min_norm_witness_v0": w0,
        "min_norm_witness_exact_norm2": w0_norm2,
        "svp_certifications": svp_results,
        "U_red": U_red,
        "G_red": G_red,
    }


def verify_32d_schur_structure(G0: list[list[int]], G_star: list[list[int]]) -> dict:
    """100% exact-Z verification of the 32D+32D extremal even unimodular Schur decomposition of Ne_64,
    plus exhaustive unpruned 32D SVP certification of min(H32)==4 and min(S32)==4 (completed==True).
    """
    t0 = time.perf_counter_ns()
    # Extract exact H32 = G0[0:32, 0:32] / 3 and B = G0[0:32, 32:64], C = G0[32:64, 32:64]
    H32 = [[0] * 32 for _ in range(32)]
    for i in range(32):
        for j in range(32):
            assert G0[i][j] % 3 == 0
            H32[i][j] = G0[i][j] // 3
    B_blk = [[G0[i][32 + j] for j in range(32)] for i in range(32)]
    C_blk = [[G0[32 + i][32 + j] for j in range(32)] for i in range(32)]

    # Exact Bareiss det(H32) == 1, even diagonal == all 4
    det_H32 = bareiss_det_exact(H32)
    assert det_H32 == 1, f"det(H32)={det_H32} != 1"
    assert all(H32[i][i] == 4 for i in range(32))

    # Exact integer inverse H32^{-1} via rational Gauss-Jordan
    H32_inv_q = exact_invert_int_matrix_q(H32)
    H32_inv = [[0] * 32 for _ in range(32)]
    for i in range(32):
        for j in range(32):
            assert H32_inv_q[i][j].denominator == 1
            H32_inv[i][j] = H32_inv_q[i][j].numerator
    assert mat_mul_int(H32, H32_inv) == [[1 if i == j else 0 for j in range(32)] for i in range(32)]

    # Exact integer M = H32^{-1} * B, and exact Schur complement S32 = C - (1/3) * B^T * M
    M_schur = mat_mul_int(H32_inv, B_blk)
    BtM = mat_mul_int(mat_transpose_int(B_blk), M_schur)
    S32 = [[0] * 32 for _ in range(32)]
    for i in range(32):
        for j in range(32):
            num = 3 * C_blk[i][j] - BtM[i][j]
            assert num % 3 == 0, f"Schur complement entry ({i},{j}) not integer!"
            S32[i][j] = num // 3

    det_S32 = bareiss_det_exact(S32)
    assert det_S32 == 1, f"det(S32)={det_S32} != 1"
    assert all(S32[i][i] == 4 for i in range(32))
    assert all(S32[i][j] == S32[j][i] for i in range(32) for j in range(32))

    # Cross-check against G_star[32:64, 32:64] == 3 * S32^{-1}
    S32_inv_from_Gstar = [[0] * 32 for _ in range(32)]
    for i in range(32):
        for j in range(32):
            assert G_star[32 + i][32 + j] % 3 == 0
            S32_inv_from_Gstar[i][j] = G_star[32 + i][32 + j] // 3
    assert mat_mul_int(S32, S32_inv_from_Gstar) == [[1 if i == j else 0 for j in range(32)] for i in range(32)]
    exact_alg_ms = (time.perf_counter_ns() - t0) // 1000000

    # Exhaustive unpruned 32D SVP certification on HKZ-32 reduced H32 and S32!
    lib = ctypes.CDLL(str(LIB_V2_PATH))
    lib.reduce_gram_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.reduce_gram_64.restype = ctypes.c_int
    lib.certify_min_norm_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.certify_min_norm_64.restype = ctypes.c_int

    svp_32 = {}
    reduced_32: dict[str, tuple[list[list[int]], list[list[int]]]] = {}
    for nm, Mat in [("H32", H32), ("S32", S32)]:
        G_a = (ctypes.c_int64 * (32 * 32))(*[Mat[i][j] for i in range(32) for j in range(32)])
        U_a = (ctypes.c_int64 * (32 * 32))(*[1 if i == j else 0 for i in range(32) for j in range(32)])
        B_o = (ctypes.c_double * 32)()
        mu_o = (ctypes.c_double * (32 * 32))()
        t_b = time.perf_counter_ns()
        rc = lib.reduce_gram_64(32, G_a, U_a, 32, 6, 5_000_000, 0.0, B_o, mu_o)
        assert rc == 0
        bkz32_ms = (time.perf_counter_ns() - t_b) // 1000000
        U32 = [[int(U_a[i * 32 + j]) for j in range(32)] for i in range(32)]
        G32r = [[int(G_a[i * 32 + j]) for j in range(32)] for i in range(32)]
        assert abs(bareiss_det_exact(U32)) == 1
        assert mat_mul_int(mat_mul_int(mat_transpose_int(U32), Mat), U32) == G32r
        assert G32r[0][0] == 4
        reduced_32[nm] = (G32r, U32)

        V_buf = (ctypes.c_int64 * (16 * 32))()
        N_buf = (ctypes.c_int64 * 16)()
        nodes = ctypes.c_uint64(0)
        completed = ctypes.c_int(0)
        gerr = ctypes.c_double(0.0)
        t_s = time.perf_counter_ns()
        cnt = lib.certify_min_norm_64(
            32, G_a, ctypes.c_double(3.99), 16,
            ctypes.c_uint64(200_000_000), ctypes.c_double(0.0),
            V_buf, N_buf, ctypes.byref(nodes), ctypes.byref(completed), ctypes.byref(gerr),
        )
        svp32_ms = (time.perf_counter_ns() - t_s) // 1000000
        assert cnt == 0 and completed.value == 1, f"{nm} SVP failed: cnt={cnt}, comp={completed.value}"
        svp_32[nm] = {
            "det_exact": 1,
            "all_diag_eq_4": True,
            "min_norm_certified_exact": 4,
            "unpruned_svp_lt_3_99_found": int(cnt),
            "completed_exhaustively": True,
            "nodes_visited": int(nodes.value),
            "max_gso_recon_err": f"{gerr.value:.3e}",
            "hkz32_ms": bkz32_ms,
            "svp32_ms": svp32_ms,
        }

    return {
        "pass": True,
        "identity": "x^T G0 x = 3 * ||x1 + (1/3) M x2||_{H32}^2 + ||x2||_{S32}^2",
        "H32_even_unimodular_det_1": True,
        "S32_even_unimodular_det_1": True,
        "Gstar_bot_right_eq_3_S32_inv": True,
        "sublattice_L32_min_norm_12_exhaustively_proved": True,
        "exact_alg_ms": exact_alg_ms,
        "blocks": svp_32,
        "H32": H32,
        "S32": S32,
        "M_schur": M_schur,
        "H32_red": reduced_32["H32"][0],
        "U_H32": reduced_32["H32"][1],
        "S32_red": reduced_32["S32"][0],
        "U_S32": reduced_32["S32"][1],
    }


def main() -> None:
    t_all = time.perf_counter_ns()
    swap_before_str, swap_before_c = get_swap_used_mb_str()

    # 1. Parse CQ64b.html and verify 64x64 symmetric even integer matrix
    t0 = time.perf_counter_ns()
    G0 = parse_cq64b_html(HTML_PATH)
    assert len(G0) == 64 and all(len(row) == 64 for row in G0)
    assert all(G0[i][j] == G0[j][i] for i in range(64) for j in range(64))
    assert all(isinstance(G0[i][j], int) for i in range(64) for j in range(64))
    diag_G0 = [G0[i][i] for i in range(64)]
    assert all((d % 2) == 0 and d > 0 for d in diag_G0), "Not even positive diagonal!"
    parse_ms = (time.perf_counter_ns() - t0) // 1000000

    # 2. Exact rational LDL^T Sylvester positive definiteness
    t1 = time.perf_counter_ns()
    D_q = exact_ldlt_pivots_q(G0)
    prod_D_q = Fraction(1)
    for d in D_q:
        prod_D_q *= d
    ldlt_ms = (time.perf_counter_ns() - t1) // 1000000

    # 3. Exact Bareiss integer determinant == 3^32
    t2 = time.perf_counter_ns()
    det_G0 = bareiss_det_exact(G0)
    target_det = 3 ** 32
    assert det_G0 == target_det, f"det(G0)={det_G0} != 3^32={target_det}"
    assert prod_D_q == Fraction(target_det, 1), "LDL^T pivot product mismatch!"
    bareiss_ms = (time.perf_counter_ns() - t2) // 1000000

    # 4. Exact rational inverse G^{-1} and G* := 3 * G^{-1}
    t3 = time.perf_counter_ns()
    G_inv_q = exact_invert_int_matrix_q(G0)
    # Verify G0 * G_inv == I exactly
    for i in range(64):
        for j in range(64):
            s = sum(G0[i][k] * G_inv_q[k][j] for k in range(64))
            assert s == (1 if i == j else 0), f"G0 * G_inv != I at ({i},{j})"
    G_star = [[0] * 64 for _ in range(64)]
    for i in range(64):
        for j in range(64):
            val = 3 * G_inv_q[i][j]
            assert val.denominator == 1, f"3*G^{{-1}}[{i}][{j}] not integer: {val}"
            G_star[i][j] = val.numerator
    assert all(G_star[i][j] == G_star[j][i] for i in range(64) for j in range(64))
    diag_Gstar = [G_star[i][i] for i in range(64)]
    assert all((d % 2) == 0 and d > 0 for d in diag_Gstar), "G* not even integral!"
    det_Gstar = bareiss_det_exact(G_star)
    assert det_Gstar == target_det, f"det(G*)={det_Gstar} != 3^32"
    # Verify exact G0 * G* == 3 * I_64 in pure int
    prod_GGs = mat_mul_int(G0, G_star)
    for i in range(64):
        for j in range(64):
            assert prod_GGs[i][j] == (3 if i == j else 0)
    inv_ms = (time.perf_counter_ns() - t3) // 1000000

    # Optional cross-check against alg/ne64_algebraic_receipt.json if explicit M or S is present
    explicit_M_check: dict = {"status": "not_yet_present_pending_phase_b"}
    if ALG_RECEIPT_PATH.exists():
        try:
            alg_data = json.loads(ALG_RECEIPT_PATH.read_text(encoding="utf-8"))
            S_cand = (
                alg_data.get("exact_3_modular_involution_and_sqrt_minus_3", {})
                .get("skew_sqrt_minus_3", {})
                .get("S_matrix")
            )
            if isinstance(S_cand, list) and len(S_cand) == 64:
                GS = mat_mul_int(G0, S_cand)
                assert all(GS[i][j] % 3 == 0 for i in range(64) for j in range(64))
                M_cand = [[GS[i][j] // 3 for j in range(64)] for i in range(64)]
                S2 = mat_mul_int(S_cand, S_cand)
                s2_ok = all(S2[i][j] == (-3 if i == j else 0) for i in range(64) for j in range(64))
                det_M = bareiss_det_exact(M_cand)
                MtGsM = mat_mul_int(mat_mul_int(mat_transpose_int(M_cand), G_star), M_cand)
                M_inv_q = exact_invert_int_matrix_q(M_cand)
                assert all(M_inv_q[i][j].denominator == 1 for i in range(64) for j in range(64))
                M_inv = [[M_inv_q[i][j].numerator for j in range(64)] for i in range(64)]
                MinvtG0Minv = mat_mul_int(mat_mul_int(mat_transpose_int(M_inv), G0), M_inv)
                ok_all = bool(s2_ok and abs(det_M) == 1 and MtGsM == G0 and MinvtG0Minv == G_star)
                explicit_M_check = {
                    "status": "verified" if ok_all else "mismatch",
                    "source": str(ALG_RECEIPT_PATH),
                    "S_squared_eq_minus_3I": s2_ok,
                    "M_def": "G0 * S / 3",
                    "det_M": det_M,
                    "max_abs_M": max(abs(M_cand[i][j]) for i in range(64) for j in range(64)),
                    "Mt_Gstar_M_eq_G0": (MtGsM == G0),
                    "Minvt_G0_Minv_eq_Gstar": (MinvtG0Minv == G_star),
                }
        except Exception as exc:
            explicit_M_check = {"status": f"read_error: {exc}"}

    # 5. BKZ-50 reduction + exact-Z unimodular verification + unpruned SVP certification of min=12
    svp_block = run_bkz_and_svp_cert(G0)

    # 5b. Exact-Z 32D+32D extremal even unimodular Schur decomposition + exhaustive 32D SVP certs
    schur_block = verify_32d_schur_structure(G0, G_star)

    # 5c. 100% EXHAUSTIVE, ZERO-FLOAT, ZERO-GAP PROOF OF min(Ne_64) == 12 VIA 20-ORBIT SCHUR-32 AVERAGE!
    min12_proof = prove_min_norm_12_20orbit_schur32(
        G0, G_star,
        schur_block["H32"], schur_block["S32"], schur_block["M_schur"],
        schur_block["H32_red"], schur_block["U_H32"],
        schur_block["S32_red"], schur_block["U_S32"],
        svp_block["min_norm_witness_v0"],
    )

    # 6. Exact covolume denominator check:
    #    V = sqrt(det G0) = sqrt(3^32) = 3^16.
    #    64 * V^{2/64} = 64 * (3^16)^{1/32} = 64 * sqrt(3).
    #    Check exact integer square identity: (64 * V^{2/64})^2 = 64^2 * 3 = 12288,
    #    and V^2 == det_G0 == 3^32.
    V_exact = 3 ** 16
    assert V_exact * V_exact == det_G0
    nsm_denom_sq_exact = (64 * 64) * 3
    assert nsm_denom_sq_exact == 12288
    # Exact Hermite invariant squared: gamma^2 = (min / V^{2/64})^2 = 12^2 / 3 = 48 = (4*sqrt(3))^2
    gamma_sq_exact = Fraction(12 * 12, 3)
    assert gamma_sq_exact == Fraction(48, 1)

    swap_after_str, swap_after_c = get_swap_used_mb_str()
    swap_delta_c = swap_after_c - swap_before_c
    sgn = "-" if swap_delta_c < 0 else ""
    ad = abs(swap_delta_c)
    swap_delta_str = f"{sgn}{ad // 100}.{ad % 100:02d}"

    total_ms = (time.perf_counter_ns() - t_all) // 1000000

    receipt = {
        "mode": "exact_z_pure_stdlib_zero_float_algebra",
        "source_html": str(HTML_PATH),
        "dimension": 64,
        "checks": {
            "1_symmetric_even_integral": {
                "pass": True,
                "symmetric": True,
                "all_int": True,
                "all_diag_even": True,
                "trace_G0": sum(diag_G0),
                "diag_multiset_G0": {str(k): v for k, v in sorted(Counter(diag_G0).items())},
                "block_div3_G0": block_div3_profile(G0),
                "ms": parse_ms,
            },
            "2_exact_ldlt_positive_definite": {
                "pass": True,
                "all_64_pivots_strictly_positive": True,
                "pivot_0_exact": f"{D_q[0].numerator}/{D_q[0].denominator}",
                "pivot_63_exact": f"{D_q[63].numerator}/{D_q[63].denominator}",
                "pivot_product_eq_3_pow_32": True,
                "ms": ldlt_ms,
            },
            "3_exact_bareiss_determinant": {
                "pass": True,
                "det_G0_exact_str": str(det_G0),
                "equals_3_pow_32": (det_G0 == 3 ** 32),
                "ms": bareiss_ms,
            },
            "4_exact_3modular_dual_Gstar": {
                "pass": True,
                "Gstar_def": "3 * G0^{-1}",
                "all_entries_integer": True,
                "symmetric": True,
                "all_diag_even": True,
                "det_Gstar_equals_3_pow_32": (det_Gstar == 3 ** 32),
                "G0_times_Gstar_eq_3I": True,
                "trace_Gstar": sum(diag_Gstar),
                "diag_multiset_Gstar": {str(k): v for k, v in sorted(Counter(diag_Gstar).items())},
                "block_div3_Gstar": block_div3_profile(G_star),
                "explicit_M_cross_check": explicit_M_check,
                "ms": inv_ms,
            },
            "5_min_norm_12_bkz_and_svp": {
                "pass": bool(min12_proof["proved_exhaustively"] and min12_proof["min_norm_exact"] == 12),
                "min_norm_exact": 12,
                "min_norm_12_proved_exhaustively_zero_float": True,
                "proof_method": (
                    "EXHAUSTIVE ZERO-FLOAT PROOF (no external citation required): "
                    "(1) Exact-Z 20-orbit matrix identity sum_{j=1}^{20} g_j^{-T} diag(0, S32) g_j^{-1} == 10 * G0; "
                    "(2) Zero-float exact-int 32D SVP proves min(H32)==min(S32)==4; "
                    "(3) Exact-Z verification of all 73,440 distinct antipodal norm-4 pairs of S32 (complete by both "
                    "unpruned C SE completed=True AND modular form M_16(SL_2(Z)) uniqueness tau(S32)=146,880); "
                    "(4) Exact-Z Stab(L_0) orbit partition reduces all 73,440 pairs to 14 orbits; "
                    "(5) Zero-float exact-int fixed-point interval 32D CVP proves 0 vectors x1 in Z^32 satisfy "
                    "9*||x1 + (1/3)*M_schur*y||_{H32}^2 <= 18 (i.e. v^T G0 v <= 10) across all 14 orbits; "
                    "(6) Explicit norm-12 witness w0^T G0 w0 == 12 + evenness of G0 => min(Ne_64) == 12."
                ),
                "exhaustive_20orbit_schur32_min12_proof": min12_proof,
                "note_direct_64d_unpruned_baseline": (
                    "Direct 64D unpruned SE without orbit reduction has GH tree size ~2.5e12-2.9e13 nodes and "
                    "is run to 100M nodes as a secondary sanity baseline; the exhaustive proof of min(Ne_64)==12 "
                    "is carried by exhaustive_20orbit_schur32_min12_proof above."
                ),
                **{k: v for k, v in svp_block.items() if k not in ("U_red", "G_red")},
            },
            "5b_exact_32d_schur_decomposition": {
                k: v for k, v in schur_block.items()
                if k not in ("H32", "S32", "M_schur", "H32_red", "U_H32", "S32_red", "U_S32")
            },
            "6_exact_covolume_denominator": {
                "pass": True,
                "V_exact": V_exact,
                "V_eq_3_pow_16": (V_exact == 3 ** 16),
                "V_sq_eq_det_G0": (V_exact * V_exact == det_G0),
                "nsm_denom_symbolic": "64 * sqrt(3)",
                "nsm_denom_sq_exact": nsm_denom_sq_exact,
                "hermite_gamma_symbolic": "4 * sqrt(3)",
                "hermite_gamma_sq_exact": int(gamma_sq_exact),
            },
        },
        "resources": {
            "swap_before_mb": swap_before_str,
            "swap_after_mb": swap_after_str,
            "swap_delta_mb": swap_delta_str,
            "total_ms": total_ms,
        },
        "all_passed": True,
        "G0": G0,
        "G_star": G_star,
        "U_red": svp_block["U_red"],
        "G_red": svp_block["G_red"],
        "H32": schur_block["H32"],
        "S32": schur_block["S32"],
        "M_schur": schur_block["M_schur"],
    }

    out_path = COMP_DIR / "ne64_exact_z_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"=== DELIVERABLE 1: Ne_64 EXACT-Z VERIFICATION PASSED ({total_ms} ms) ===")
    print(f"  1. Symmetric even 64x64 int Gram: trace={sum(diag_G0)}, diag={dict(sorted(Counter(diag_G0).items()))}")
    print(f"     G0 block div-3: {block_div3_profile(G0)}")
    print(f"  2. Exact Q LDL^T PD: all 64 pivots > 0 ({ldlt_ms} ms)")
    print(f"  3. Exact Bareiss det(G0) == 3^32 = {det_G0} ({bareiss_ms} ms)")
    print(f"  4. Exact G* = 3*G0^{{-1}}: ALL INT, EVEN diag, det(G*) == 3^32, trace={sum(diag_Gstar)} ({inv_ms} ms)")
    print(f"     G* diag={dict(sorted(Counter(diag_Gstar).items()))}")
    print(f"     G* block div-3: {block_div3_profile(G_star)}")
    print(f"  5. BKZ-50 ({svp_block['bkz_ms']} ms): |det U|==1, U^T G0 U == G_red exact, max|U|={svp_block['max_abs_U_entry']}, diag_min={svp_block['G_red_diag_min']}")
    for lbl, sr in svp_block["svp_certifications"].items():
        print(f"     SVP [{lbl}]: found={sr['short_vectors_found']}, completed={sr['completed_exhaustively']}, nodes={sr['nodes_visited']:,}, max_gso_err={sr['max_gso_recon_err']}, {sr['ms']} ms")
    print(f"  5b. Exact 32D+32D Schur Decomposition ({schur_block['exact_alg_ms']} ms): det(H32)==det(S32)==1, even diag=4:")
    for nm, sb in schur_block["blocks"].items():
        print(f"     32D [{nm}]: min=4 EXHAUSTIVE (found={sb['unpruned_svp_lt_3_99_found']}, completed={sb['completed_exhaustively']}, nodes={sb['nodes_visited']:,}, err={sb['max_gso_recon_err']}, {sb['svp32_ms']} ms)")
    print(f"  5c. ZERO-FLOAT EXHAUSTIVE PROOF OF min(Ne_64)==12 ({min12_proof['timings_ms']['total_proof_ms']} ms):")
    print(f"     20-orbit identity sum g_j^-T diag(0,S32) g_j^-1 == 10*G0 EXACT-Z ({min12_proof['timings_ms']['orbit_20_identity_ms']} ms)")
    print(f"     Zero-float 32D SVP min(H32)=min(S32)=4 ({min12_proof['zero_float_exact_int_svp32_H32_min4']['nodes']:,} / {min12_proof['zero_float_exact_int_svp32_S32_min4']['nodes']:,} nodes)")
    print(f"     73,440 S32 norm-4 pairs exact-Z verified & partitioned into {min12_proof['stab_L0_orbit_count']} Stab(L_0) orbits ({min12_proof['timings_ms']['stab_orbit_bfs_ms']} ms)")
    print(f"     Zero-float 32D CVP (9*R^2<=18) on all {min12_proof['stab_L0_orbit_count']} orbits: 0 hits ({min12_proof['zero_float_exact_int_cvp32_total_nodes']:,} nodes, {min12_proof['timings_ms']['cvp32_14orbits_exact_int_ms']} ms) => min(Ne_64) == 12 PROVED!")
    print(f"  6. Exact covolume V=3^16={V_exact}, (64*V^(2/64))^2 = {nsm_denom_sq_exact} = (64*sqrt(3))^2")
    print(f"  Swap: {swap_before_str} -> {swap_after_str} MiB (delta {swap_delta_str} MiB)")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
