#!/usr/bin/env python3
"""
Exact integer Gram matrices, unimodular BKZ ensemble builder (with exact-Z verification),
short-vector bank harvester, and exact C CVP wrappers for Ne_64, BW_64 (Delta_6), and L_D.

All writes strictly inside scratch/thm_4b_64d_wall/comp/. Single-threaded, CPU-only.
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import re
import subprocess
import time
import numpy as np

COMP_DIR = Path(__file__).resolve().parent
NE64_EXACT_RECEIPT = COMP_DIR / "ne64_exact_z_receipt.json"
LIB_V2_PATH = COMP_DIR / "libvar_cvp64_v2.so"
LIB_EXACT_PATH = COMP_DIR / "libcvp64_zador_escape2.so"

ALL1 = (1 << 64) - 1
G_ZADOR_64 = 0.062525956077785529
G_ORDENTLICH_II5_64 = 0.063715982903528477
G_B64 = 0.061685992802556267


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else float("nan")


# ---------- Exact GF(2)/GF(64) & Integer HNF / Bareiss Helpers ----------

def gf64_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(6):
        if b & 1:
            res ^= a
        hi = a & 32
        a = (a << 1) & 63
        if hi:
            a ^= 0b000011
        b >>= 1
    return res


def gf64_pow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    res, base = 1, a
    while e > 0:
        if e & 1:
            res = gf64_mul(res, base)
        base = gf64_mul(base, base)
        e >>= 1
    return res


def gf64_trace(a: int) -> int:
    t = acc = a
    for _ in range(5):
        t = gf64_mul(t, t)
        acc ^= t
    return acc & 1


def trace64(a: int, exp: int) -> int:
    return sum((1 << x) for x in range(64) if gf64_trace(gf64_mul(a, gf64_pow(x, exp))))


def gf2_rref(rows: list[int]) -> tuple[list[int], list[int]]:
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1:
                x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1:
                    basis[i] ^= x
            basis.append(x)
            pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]


def in_span(v: int, basis: list[int], pivots: list[int]) -> bool:
    x = v
    for b, p in zip(basis, pivots):
        if (x >> p) & 1:
            x ^= b
    return x == 0


def gf2_dual(basis: list[int], pivots: list[int], n: int = 64) -> tuple[list[int], list[int]]:
    piv_set = set(pivots)
    free = [j for j in range(n) if j not in piv_set]
    return gf2_rref([((1 << f) | sum((1 << p) for b, p in zip(basis, pivots) if (b >> f) & 1)) for f in free])


def build_rm(r: int, m: int = 6) -> tuple[list[int], list[int]]:
    rows = [
        sum((1 << x) for x in range(1 << m) if all((x >> k) & 1 for k in c))
        for deg in range(r + 1)
        for c in combinations(range(m), deg)
    ]
    return gf2_rref(rows)


def exact_hnf(vecs: list[list[int]]) -> tuple[list[list[int]], int, dict[int, int]]:
    M = [list(r) for r in vecs]
    piv_row = 0
    for col in range(64):
        while True:
            nz = [r for r in range(piv_row, len(M)) if M[r][col] != 0]
            if not nz:
                break
            if len(nz) == 1:
                r0 = nz[0]
                if r0 != piv_row:
                    M[piv_row], M[r0] = M[r0], M[piv_row]
                if M[piv_row][col] < 0:
                    M[piv_row] = [-x for x in M[piv_row]]
                break
            best_r = min(nz, key=lambda r: abs(M[r][col]))
            if best_r != piv_row:
                M[piv_row], M[best_r] = M[best_r], M[piv_row]
            if M[piv_row][col] < 0:
                M[piv_row] = [-x for x in M[piv_row]]
            piv_val = M[piv_row][col]
            for r in range(piv_row + 1, len(M)):
                if M[r][col] != 0:
                    q = M[r][col] // piv_val
                    for c in range(col, 64):
                        M[r][c] -= q * M[piv_row][c]
        piv_val = M[piv_row][col]
        for r in range(piv_row):
            if M[r][col] != 0:
                q = M[r][col] // piv_val
                for c in range(col, 64):
                    M[r][c] -= q * M[piv_row][c]
        piv_row += 1
    H = M[:64]
    diag = [H[i][i] for i in range(64)]
    assert all((d > 0) and ((d & (d - 1)) == 0) for d in diag)
    det_log2 = sum(d.bit_length() - 1 for d in diag)
    dc: dict[int, int] = {}
    for d in diag:
        dc[d] = dc.get(d, 0) + 1
    return H, det_log2, dc


def bareiss_det_exact(mat: list[list[int]]) -> int:
    n = len(mat)
    A = [row[:] for row in mat]
    sign = 1
    prev_piv = 1
    for k in range(n):
        if A[k][k] == 0:
            piv = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if piv is None:
                return 0
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        piv_val = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = A[i][j] * piv_val - A[i][k] * A[k][j]
                assert num % prev_piv == 0
                A[i][j] = num // prev_piv
            A[i][k] = 0
        prev_piv = piv_val
    return sign * A[n - 1][n - 1]


def invert_unimodular_exact(U_np: np.ndarray) -> np.ndarray:
    """Fast exact unimodular integer matrix inverse with exact Python bigint verification!
    Uses float64 inverse rounded to int64 + exact int verification; falls back to exact Q Gauss-Jordan if needed.
    """
    n = U_np.shape[0]
    U_list = U_np.tolist()
    # Fast path: round float64 inv and verify exact product in Python bigints!
    try:
        cand = np.rint(np.linalg.inv(U_np.astype(np.float64))).astype(np.int64)
        cand_list = cand.tolist()
        ok = True
        for i in range(n):
            for j in range(n):
                s = sum(U_list[i][k] * cand_list[k][j] for k in range(n))
                if s != (1 if i == j else 0):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return np.ascontiguousarray(cand, dtype=np.int64)
    except Exception:
        pass

    # Fallback: exact rational Gauss-Jordan
    M = [[Fraction(U_list[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        row_c = [x / pv for x in M[col]]
        M[col] = row_c
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * row_c[j] for j in range(2 * n)]
    inv_int = [[row[n + j].numerator for j in range(n)] for row in M]
    assert all(row[n + j].denominator == 1 for row in M for j in range(n))
    return np.ascontiguousarray(np.array(inv_int, dtype=np.int64), dtype=np.int64)


def verify_unimodular_gram_exact(G0_np: np.ndarray, U_np: np.ndarray, G_red_np: np.ndarray) -> np.ndarray:
    """Exact Python bigint verification that U is unimodular (returns exact U^{-1}) and U^T G0 U == G_red."""
    n = G0_np.shape[0]
    Uinv = invert_unimodular_exact(U_np)
    # Note: existence of integer inverse Uinv with U @ Uinv == I ALREADY proves |det(U)| == 1!
    G0_l = G0_np.tolist()
    U_l = U_np.tolist()
    Gr_l = G_red_np.tolist()
    # Compute G0 @ U then U^T @ (G0 @ U) in exact Python ints
    GU = [[sum(G0_l[i][k] * U_l[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i, n):
            val = sum(U_l[k][i] * GU[k][j] for k in range(n))
            assert val == Gr_l[i][j] and val == Gr_l[j][i], f"Exact Gram mismatch at ({i},{j}): {val} != {Gr_l[i][j]}"
    return Uinv


# ---------- Build Exact Canonical Bases & Gram Matrices ----------

def build_controls_and_ne64() -> dict:
    """Construct and exact-Z verify Ne_64, BW_64 (Delta_6), and L_D(eBCH16, eBCH51)."""
    # 1. Ne_64 from verified receipt
    ne_rec = json.loads(NE64_EXACT_RECEIPT.read_text(encoding="utf-8"))
    assert ne_rec["all_passed"] is True
    G_ne = np.ascontiguousarray(np.array(ne_rec["G0"], dtype=np.int64))
    H32_ne = np.ascontiguousarray(np.array(ne_rec["H32"], dtype=np.int64))
    S32_ne = np.ascontiguousarray(np.array(ne_rec["S32"], dtype=np.int64))
    M_schur_ne = np.ascontiguousarray(np.array(ne_rec["M_schur"], dtype=np.int64))

    # 2. BW_64 = Delta_6 (matching cvp64_zador_escape2.c Mode 100 & verify_64d_zador_escape_stdlib.py)
    rm0 = build_rm(0, 6)
    rm1 = build_rm(1, 6)
    rm2 = build_rm(2, 6)
    rm4 = build_rm(4, 6)
    d6_gens = (
        [[1 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm0[0]]
        + [[2 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm2[0]]
        + [[4 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm4[0]]
        + [[8 if i == k else 0 for i in range(64)] for k in range(64)]
    )
    H_bw_list, det_bw_log2, dc_bw = exact_hnf(d6_gens)
    assert det_bw_log2 == 112 and dc_bw == {1: 1, 2: 21, 4: 35, 8: 7}
    # Columns of B_bw are rows of H_bw -> B_bw = H_bw^T, G_bw = B_bw^T B_bw = H_bw @ H_bw^T
    G_bw_list = [[sum(H_bw_list[i][k] * H_bw_list[j][k] for k in range(64)) for j in range(64)] for i in range(64)]
    det_G_bw = bareiss_det_exact(G_bw_list)
    assert det_G_bw == (1 << 224), f"det(G_bw)={det_G_bw} != 2^224"
    B_bw = np.ascontiguousarray(np.array(H_bw_list, dtype=np.int64).T)
    G_bw = np.ascontiguousarray(np.array(G_bw_list, dtype=np.int64))
    scale_bw = 64.0 * 8.0 * math.sqrt(2.0)  # 64 * (2^224)^(1/64) = 64 * 2^(7/2) = 512*sqrt(2)

    # 3. L_D(eBCH_16, eBCH_51) (matching cvp64_zador_escape2.c Mode 105 & verify_64d_zador_escape_stdlib.py)
    h13_b, h13_p = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 3) for b in range(6)])
    eb51_b, eb51_p = gf2_dual(h13_b, h13_p)
    eb16_b, eb16_p = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 5, 9) for b in range(6)])
    assert len(h13_b) == 13 and len(eb51_b) == 51 and len(eb16_b) == 16
    ld_vecs = []
    cb, cp = [], []
    for v in eb16_b:
        row = [1 if ((v >> i) & 1) else 0 for i in range(64)]
        if (sum(row) % 8) == 4:
            row[0] += 4
        ld_vecs.append(row)
        cb, cp = gf2_rref(cb + [v])
    for v in eb51_b:
        if not in_span(v, cb, cp):
            row = [2 if ((v >> i) & 1) else 0 for i in range(64)]
            if (sum(row) % 8) == 4:
                row[0] += 4
            ld_vecs.append(row)
            cb, cp = gf2_rref(cb + [v])
    for k in range(1, 64):
        r = [0] * 64
        r[0] = 4
        r[k] = 4
        ld_vecs.append(r)
    r = [0] * 64
    r[0] = 8
    ld_vecs.append(r)
    H_ld_list, det_ld_log2, dc_ld = exact_hnf(ld_vecs)
    assert det_ld_log2 == 62
    G_ld_list = [[sum(H_ld_list[i][k] * H_ld_list[j][k] for k in range(64)) for j in range(64)] for i in range(64)]
    det_G_ld = bareiss_det_exact(G_ld_list)
    assert det_G_ld == (1 << 124), f"det(G_ld)={det_G_ld} != 2^124"
    B_ld = np.ascontiguousarray(np.array(H_ld_list, dtype=np.int64).T)
    G_ld = np.ascontiguousarray(np.array(G_ld_list, dtype=np.int64))
    scale_ld = 64.0 * (2.0 ** (62.0 / 32.0))

    # Auxiliary code tables for exact C CVP & membership tests
    def enum_linear_masks(basis):
        k = len(basis)
        out = np.empty(1 << k, dtype=np.uint64)
        cur = 0
        out[0] = 0
        for step in range(1, 1 << k):
            lsb = (step & -step).bit_length() - 1
            cur ^= basis[lsb]
            out[step] = cur
        return out

    rm1_masks = enum_linear_masks(rm1[0])
    rm15_col = np.ascontiguousarray(np.array([1 | (a << 1) for a in range(32)], dtype=np.uint32))
    q10_rows = [sum((1 << x) for x in range(32) if ((x >> c[0]) & 1) and ((x >> c[1]) & 1)) for c in combinations(range(5), 2)]
    q10_32 = np.array([sum((((q10_rows[k] >> a) & 1) << k) for k in range(10)) for a in range(32)], dtype=np.uint32)
    q10_64 = np.ascontiguousarray(np.concatenate([q10_32, q10_32]), dtype=np.uint32)

    h13_col = np.ascontiguousarray(np.array([sum((((h13_b[r] >> i) & 1) << r) for r in range(13)) for i in range(64)], dtype=np.uint32))
    b16_mat = np.array([[1 if ((b >> i) & 1) else 0 for i in range(64)] for b in eb16_b], dtype=np.int32)
    _idx = np.arange(1 << 16, dtype=np.uint32)
    _bits = ((_idx[:, None] >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.int32)
    ld_shifts = np.ascontiguousarray(_bits @ b16_mat, dtype=np.int32)

    def in_delta6(v: np.ndarray) -> bool:
        a = sum((1 << i) for i in range(64) if int(v[i]) & 1)
        if not in_span(a, *rm0):
            return False
        b = sum((1 << i) for i in range(64) if ((int(v[i]) - ((a >> i) & 1)) >> 1) & 1)
        if not in_span(b, *rm2):
            return False
        c = sum((1 << i) for i in range(64) if ((int(v[i]) - ((a >> i) & 1) - 2 * ((b >> i) & 1)) >> 2) & 1)
        return in_span(c, *rm4)

    def in_ld(v: np.ndarray) -> bool:
        pm = sum((1 << i) for i in range(64) if int(v[i]) & 1)
        if not in_span(pm, eb16_b, eb16_p):
            return False
        su = np.zeros(64, dtype=np.int64)
        for j, p in enumerate(eb16_p):
            if (pm >> p) & 1:
                su += b16_mat[j]
        w = (v - su) // 2
        wm = sum((1 << i) for i in range(64) if int(w[i]) & 1)
        return in_span(wm, eb51_b, eb51_p) and (int(np.sum(v)) % 8 == 0)

    return {
        "Ne_64": {
            "G0": G_ne,
            "scale": 64.0 * math.sqrt(3.0),
            "min_norm": 12,
            "det_str": str(3 ** 32),
            "H32": H32_ne,
            "S32": S32_ne,
            "M_schur": M_schur_ne,
        },
        "BW_64": {
            "G0": G_bw,
            "B": B_bw,
            "scale": scale_bw,
            "min_norm": 64,
            "det_log2": 224,
            "hnf_diag": dc_bw,
            "in_lattice": in_delta6,
            "rm1_masks": rm1_masks,
            "rm15_col": rm15_col,
            "q10_64": q10_64,
        },
        "L_D": {
            "G0": G_ld,
            "B": B_ld,
            "scale": scale_ld,
            "min_norm": 24,
            "det_log2": 124,
            "hnf_diag": dc_ld,
            "in_lattice": in_ld,
            "h13_col": h13_col,
            "ld_shifts": ld_shifts,
        },
    }


# ---------- C Library Loaders ----------

def load_var_lib():
    lib = ctypes.CDLL(str(LIB_V2_PATH))
    lib.reduce_gram_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.reduce_gram_64.restype = ctypes.c_int

    lib.harvest_short_vectors_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.harvest_short_vectors_64.restype = ctypes.c_int

    lib.decode_multibasis_batch_64_v2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_multibasis_batch_64_v2.restype = None

    lib.decode_ne64_schur32_batch.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_ne64_schur32_batch.restype = None
    return lib


def load_exact_cvp_lib():
    lib = ctypes.CDLL(str(LIB_EXACT_PATH))
    lib.decode_batch_delta6_super.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_delta6_super.restype = None

    lib.decode_batch_linear_constd.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_linear_constd.restype = None
    return lib


def exact_cvp_bw64(lib_exact, bw_info: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    N = X_c.shape[0]
    t0 = np.zeros(64, dtype=np.int32)
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32)
    nodes = np.empty(N, dtype=np.uint64)
    lib_exact.decode_batch_delta6_super(
        1, t0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bw_info["rm1_masks"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bw_info["q10_64"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        bw_info["rm15_col"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return d2, V, int(nodes.sum())


def exact_cvp_ld(lib_exact, ld_info: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32)
    nodes = np.empty(N, dtype=np.uint64)
    lib_exact.decode_batch_linear_constd(
        13, ld_info["h13_col"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, ld_info["ld_shifts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return d2, V, int(nodes.sum())


# ---------- Diverse BKZ Ensemble & Short-Vector Bank Builder ----------

def generate_bkz_ensemble(
    lib_var, G0: np.ndarray, K: int, seed: int,
    bkz_schedule: list[tuple[int, int, int, float]] | None = None,
) -> dict:
    """Build K diverse unimodularly equivalent BKZ-reduced bases, exact-Z verified."""
    n = G0.shape[0]
    if bkz_schedule is None:
        bkz_schedule = [
            (28, 6, 300_000, 0.70),
            (38, 4, 600_000, 1.05),
            (44, 3, 1_000_000, 1.25),
        ]
    rng = np.random.default_rng(seed)
    G_all = np.empty((K, n, n), dtype=np.int64)
    U_all = np.empty((K, n, n), dtype=np.int64)
    Uinv_all = np.empty((K, n, n), dtype=np.int64)
    B_all = np.empty((K, n), dtype=np.float64)

    t0 = time.perf_counter()
    # First obtain one clean BKZ-reduced seed basis so random unimodular shuffles start from small entries!
    G_seed = np.ascontiguousarray(G0.copy(), dtype=np.int64)
    U_seed = np.ascontiguousarray(np.eye(n, dtype=np.int64))
    B_tmp = np.zeros(n, dtype=np.float64)
    mu_tmp = np.zeros((n, n), dtype=np.float64)
    for beta, tours, cap, alpha in bkz_schedule:
        rc = lib_var.reduce_gram_64(
            n, G_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            U_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            beta, tours, cap, alpha,
            B_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mu_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0, f"Seed BKZ failed rc={rc}"
    Uinv_seed = verify_unimodular_gram_exact(G0, U_seed, G_seed)

    G_all[0] = G_seed
    U_all[0] = U_seed
    Uinv_all[0] = Uinv_seed
    B_all[0] = B_tmp.copy()

    for k in range(1, K):
        # Random signed permutation + light unimodular shear on G_seed -> rich basis diversity with small entries!
        perm = rng.permutation(n)
        signs = rng.choice([-1, 1], size=n)
        P = np.zeros((n, n), dtype=np.int64)
        for j in range(n):
            P[perm[j], j] = signs[j]
        # Add 16 random sparse +-1 column shears (strictly upper-triangular in permuted order -> det == +-1)
        for _ in range(16):
            a, b = sorted(rng.choice(n, size=2, replace=False))
            P[:, b] += int(rng.choice([-1, 1])) * P[:, a]

        U_k = np.ascontiguousarray(U_seed @ P, dtype=np.int64)
        G_k = np.ascontiguousarray(P.T @ G_seed @ P, dtype=np.int64)
        for beta, tours, cap, alpha in bkz_schedule:
            rc = lib_var.reduce_gram_64(
                n, G_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                U_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                beta, tours, cap, alpha,
                B_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                mu_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0, f"Basis {k} BKZ failed rc={rc}"
        Uinv_k = verify_unimodular_gram_exact(G0, U_k, G_k)
        G_all[k] = G_k
        U_all[k] = U_k
        Uinv_all[k] = Uinv_k
        B_all[k] = B_tmp.copy()

    dt = time.perf_counter() - t0
    return {
        "G_all": np.ascontiguousarray(G_all, dtype=np.int64),
        "U_all": np.ascontiguousarray(U_all, dtype=np.int64),
        "Uinv_all": np.ascontiguousarray(Uinv_all, dtype=np.int64),
        "B_all": B_all,
        "max_abs_U": int(np.max(np.abs(U_all))),
        "max_abs_Uinv": int(np.max(np.abs(Uinv_all))),
        "max_abs_G": int(np.max(np.abs(G_all))),
        "B0_mean": float(np.mean(B_all[:, 0])),
        "Blast_mean": float(np.mean(B_all[:, -1])),
        "sec": round(dt, 2),
    }


def harvest_short_bank(
    lib_var, G0: np.ndarray, ens: dict, max_norm2: float,
    per_basis_max: int = 2500, node_cap: int = 2_000_000, prune_alpha: float = 1.25,
    max_total: int = 12000,
) -> tuple[np.ndarray, dict]:
    """Harvest and deduplicate (up to +-v) short vectors in canonical G0 coordinates."""
    t0 = time.perf_counter()
    K, n, _ = ens["G_all"].shape
    seen: set[bytes] = set()
    vecs: list[np.ndarray] = []
    norm_counts: dict[int, int] = {}

    V_buf = np.empty((per_basis_max, n), dtype=np.int64)
    N_buf = np.empty(per_basis_max, dtype=np.float64)

    for k in range(K):
        cnt = lib_var.harvest_short_vectors_64(
            n, ens["G_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_double(max_norm2), per_basis_max,
            ctypes.c_uint64(node_cap), ctypes.c_double(prune_alpha),
            V_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            N_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert cnt >= 0
        Uk = ens["U_all"][k]
        # Map to canonical G0 coordinates: v_g0 = Uk @ v_red
        if cnt > 0:
            V_g0 = (V_buf[:cnt] @ Uk.T).astype(np.int64)
            for idx in range(cnt):
                v = V_g0[idx]
                # Canonical sign: first nonzero entry > 0
                nz = np.flatnonzero(v)
                if len(nz) == 0:
                    continue
                if v[nz[0]] < 0:
                    v = -v
                key = v.tobytes()
                if key not in seen:
                    # Exact integer norm2 check in G0
                    n2 = int(v @ G0 @ v)
                    if 0 < n2 <= int(round(max_norm2)):
                        seen.add(key)
                        vecs.append(v.copy())
                        norm_counts[n2] = norm_counts.get(n2, 0) + 1
                        if len(vecs) >= max_total:
                            break
        if len(vecs) >= max_total:
            break

    V_bank = np.ascontiguousarray(np.array(vecs, dtype=np.int64)) if vecs else np.zeros((0, n), dtype=np.int64)
    return V_bank, {
        "n_bank": int(len(V_bank)),
        "norm_counts": {str(k): v for k, v in sorted(norm_counts.items())},
        "sec": round(time.perf_counter() - t0, 2),
    }


def build_ne64_schur32_bases(lib_var, ne_info: dict) -> dict:
    """HKZ-32 reduce H32 and S32 and exact-Z verify unimodular U_H, U_S and their inverses."""
    out = {}
    for nm in ("H32", "S32"):
        M = ne_info[nm]
        G_r = np.ascontiguousarray(M.copy(), dtype=np.int64)
        U_r = np.ascontiguousarray(np.eye(32, dtype=np.int64))
        B_o = np.zeros(32, dtype=np.float64)
        mu_o = np.zeros((32, 32), dtype=np.float64)
        rc = lib_var.reduce_gram_64(
            32, G_r.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            U_r.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            32, 6, 5_000_000, 0.0,
            B_o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mu_o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        Uinv_r = verify_unimodular_gram_exact(M, U_r, G_r)
        out[nm] = {"G_red": G_r, "U": U_r, "Uinv": Uinv_r, "B": B_o}
    return out
