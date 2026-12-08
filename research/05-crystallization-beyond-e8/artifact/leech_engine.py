#!/usr/bin/env python3
"""
Exact 24D Leech Lattice (sqrt(8)*Lambda_24) Python Interface & Parity Oracle
wrapping libleech_cvp.so (zero approximations, zero fallbacks).
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import ctypes
import math
import time
from collections import Counter
from pathlib import Path
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form

SCRATCH = Path(__file__).resolve().parent


def build_extended_golay_code():
    """Build the [24, 12, 8] extended binary Golay code G_24 and verify exact weight enumerator."""
    # Quadratic residues mod 11: {1, 3, 4, 5, 9}
    qr = {(x * x) % 11 for x in range(1, 11)}
    assert qr == {1, 3, 4, 5, 9}
    A = np.zeros((12, 12), dtype=np.uint8)
    A[0, 1:] = 1
    A[1:, 0] = 1
    for i in range(11):
        for j in range(11):
            # Standard border-circulant: 1 if (j - i) mod 11 in {0} U non-QR, wait: test both QR and non-QR!
            diff = (j - i) % 11
            A[i + 1, j + 1] = 1 if (diff == 0 or diff not in qr) else 0
    # Check self-duality: A @ A.T == I mod 2
    assert np.all(((A @ A.T) % 2) == np.eye(12, dtype=np.uint8)), "A not orthogonal mod 2!"
    G = np.hstack([np.eye(12, dtype=np.uint8), A])
    msgs = ((np.arange(4096, dtype=np.uint32)[:, None] >> np.arange(12, dtype=np.uint32)) & 1).astype(np.uint8)
    C = (msgs @ G) & 1  # (4096, 24)
    wts = Counter(C.sum(axis=1).tolist())
    assert wts == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, f"Bad Golay weights: {wts}"
    return G, C


def build_leech_basis(G_golay):
    """Exact integer basis B24 (rows) for sqrt(8)*Lambda_24 via SymPy HNF."""
    gens = []
    # 2 * c for c in G_golay (12 rows)
    for row in G_golay:
        gens.append([2 * int(x) for x in row])
    # 4 * D_24 generators
    for j in range(1, 24):
        v = [0] * 24
        v[0] = 4; v[j] = 4
        gens.append(v)
    v = [0] * 24; v[0] = 8; gens.append(v)
    # m = 1 vector: (-3, 1^23)
    v1 = [-3] + [1] * 23
    gens.append(v1)

    H = hermite_normal_form(sp.Matrix(gens).T)
    B = np.array(H.T.tolist(), dtype=np.int64)
    # Verify det(B) == 2^36 and Gram matrix B B^T / 8 is even unimodular!
    B_sp = sp.Matrix(B.tolist())
    det_B = abs(int(B_sp.det()))
    assert det_B == (1 << 36), f"det(B) = {det_B} != 2^36!"
    G_mat = B_sp * B_sp.T
    for i in range(24):
        assert int(G_mat[i, i]) % 16 == 0, f"Row {i} norm^2 not divisible by 16!"
        for j in range(24):
            assert int(G_mat[i, j]) % 8 == 0, f"Gram ({i},{j}) not divisible by 8!"
    return B


def is_in_leech_int(x):
    """Exact membership test for integer vector x in sqrt(8)*Lambda_24 (using Golay set)."""
    x = np.asarray(x, dtype=np.int64)
    m = int(x[0] & 1)
    if np.any((x & 1) != m):
        return False
    if int(x.sum()) % 8 != 4 * m:
        return False
    c = (((x - m) >> 1) & 1).astype(np.uint8)
    return tuple(c.tolist())


class LeechCVP:
    def __init__(self):
        self.G_golay, self.C_golay = build_extended_golay_code()
        self.golay_set = {tuple(row.tolist()) for row in self.C_golay}
        self.B24 = build_leech_basis(self.G_golay)
        self.B24_f = self.B24.astype(np.float64)

        # Pack 4096 codewords into 3 bytes (LSB-first)
        bits = np.arange(8, dtype=np.uint8)
        self.b0 = np.ascontiguousarray((self.C_golay[:, 0:8] << bits[None, :]).sum(axis=1).astype(np.uint8))
        self.b1 = np.ascontiguousarray((self.C_golay[:, 8:16] << bits[None, :]).sum(axis=1).astype(np.uint8))
        self.b2 = np.ascontiguousarray((self.C_golay[:, 16:24] << bits[None, :]).sum(axis=1).astype(np.uint8))

        self.lib = ctypes.CDLL(str(SCRATCH / "libleech_cvp.so"))
        self.lib.leech_init_golay.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.leech_init_golay(
            self.b0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.b1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.b2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

        self.lib.leech_cvp_single.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        self.lib.leech_cvp_single.restype = ctypes.c_double

        self.lib.leech_cvp_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]

        self.lib.leech_ray_exit_single.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        self.lib.leech_ray_exit_single.restype = ctypes.c_int

        self.lib.leech_uniform_multishell_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.leech_uniform_multishell_batch.restype = ctypes.c_int

        self.lib.leech_antithetic_pairs_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]

    def verify_member(self, x_int):
        c_tup = is_in_leech_int(x_int)
        return (c_tup is not False) and (c_tup in self.golay_set)

    def cvp_batch(self, Y, d_vec=None, return_x=False):
        Y = np.ascontiguousarray(Y, dtype=np.float64)
        N = Y.shape[0]
        d2 = np.empty(N, dtype=np.float64)
        X = np.empty((N, 24), dtype=np.int64) if return_x else None
        d_ptr = None
        if d_vec is not None:
            d_arr = np.ascontiguousarray(d_vec, dtype=np.float64)
            d_ptr = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.lib.leech_cvp_batch(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            d_ptr,
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if return_x else None,
        )
        return (d2, X) if return_x else d2

    def ray_exit(self, x_int_scale):
        x = np.ascontiguousarray(x_int_scale, dtype=np.float64)
        thit = ctypes.c_double()
        vn2 = ctypes.c_int64()
        v = np.empty(24, dtype=np.int64)
        rc = self.lib.leech_ray_exit_single(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(thit),
            ctypes.byref(vn2),
            v.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return rc, thit.value, vn2.value, v

    def uniform_multishell_batch(self, Z):
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        N = Z.shape[0]
        x2 = np.empty(N, dtype=np.float64)
        thit = np.empty(N, dtype=np.float64)
        shell = np.empty(N, dtype=np.int32)
        n_fail = self.lib.leech_uniform_multishell_batch(
            Z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            x2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            thit.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            shell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return n_fail, x2, thit, shell

    def antithetic_pairs_batch(self, X, t_strain, n_pairs=12):
        X = np.ascontiguousarray(X, dtype=np.float64)
        N = X.shape[0]
        d2p = np.empty((N, n_pairs), dtype=np.float64)
        d2m = np.empty((N, n_pairs), dtype=np.float64)
        self.lib.leech_antithetic_pairs_batch(
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            float(t_strain),
            int(n_pairs),
            d2p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d2m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return d2p, d2m


def python_bruteforce_leech_cvp(y, C_golay, d_vec=None):
    """Independent pure-NumPy 8,192-coset oracle to cross-check C library to 1e-13."""
    if d_vec is None:
        d_vec = np.ones(24, dtype=np.float64)
    u = y / d_vec
    d2_best = float("inf")
    for m in (0, 1):
        # Compute for all 4096 codewords in vectorized numpy
        r = m + 2 * C_golay  # (4096, 24)
        q = np.rint((u[None, :] - r) * 0.25)
        v0 = r + 4.0 * q
        diff0 = u[None, :] - v0
        e0 = (d_vec[None, :] ** 2) * (diff0 ** 2)
        base = e0.sum(axis=1)
        par = (q.astype(np.int64).sum(axis=1) & 1)
        v1 = v0 + np.where(diff0 >= 0.0, 4.0, -4.0)
        e1 = (d_vec[None, :] ** 2) * ((u[None, :] - v1) ** 2)
        pen = np.min(np.maximum(e1 - e0, 0.0), axis=1)
        tot = base + np.where(par != m, pen, 0.0)
        mn = float(np.min(tot))
        if mn < d2_best:
            d2_best = mn
    return d2_best


def main():
    t0 = time.time()
    eng = LeechCVP()
    print(f"[PASS] Built exact Golay G_24 & Leech HNF basis B24 (det=2^36) in {time.time()-t0:.2f}s!")

    # 1. Cross-check C CVP against independent NumPy 8,192-coset brute force (unstrained + strained)!
    rng = np.random.default_rng(20260419)
    Y_test = rng.random((40, 24)) @ eng.B24_f
    d2_c, X_c = eng.cvp_batch(Y_test, return_x=True)
    max_err_un = 0.0
    for i in range(40):
        assert eng.verify_member(X_c[i]), f"Decoded vector {i} NOT in sqrt(8)*Lambda_24!"
        d2_chk = float(np.sum((Y_test[i] - X_c[i]) ** 2))
        assert abs(d2_chk - d2_c[i]) < 1e-12
        d2_py = python_bruteforce_leech_cvp(Y_test[i], eng.C_golay)
        max_err_un = max(max_err_un, abs(d2_c[i] - d2_py))
    assert max_err_un < 1e-12, f"Unstrained CVP mismatch: {max_err_un}"

    d_strain = np.ones(24); d_strain[0] = math.exp(0.05); d_strain[1] = math.exp(-0.05); d_strain[7] = 1.07; d_strain[13] = 0.93
    d2_cs, X_cs = eng.cvp_batch(Y_test, d_vec=d_strain, return_x=True)
    max_err_st = 0.0
    for i in range(40):
        assert eng.verify_member(X_cs[i]), f"Strained decoded vector {i} NOT in sqrt(8)*Lambda_24!"
        d2_chk = float(np.sum((Y_test[i] - d_strain * X_cs[i]) ** 2))
        assert abs(d2_chk - d2_cs[i]) < 1e-12
        d2_py = python_bruteforce_leech_cvp(Y_test[i], eng.C_golay, d_vec=d_strain)
        max_err_st = max(max_err_st, abs(d2_cs[i] - d2_py))
    assert max_err_st < 1e-12, f"Strained CVP mismatch: {max_err_st}"
    print(f"[PASS] 100% Exact C vs NumPy 8,192-coset parity: unstrained max_err={max_err_un:.2e}, strained max_err={max_err_st:.2e}!")

    # Check standard A1^24 deep hole h = (4, 0^23) has dist^2 = 16 (unit covolume 2.0)
    h_a1 = np.zeros((1, 24)); h_a1[0, 0] = 4.0
    d2_a1 = eng.cvp_batch(h_a1)[0]
    assert abs(d2_a1 - 16.0) < 1e-13, f"A1^24 hole norm^2 = {d2_a1} != 16"
    print(f"[PASS] A1^24 deep hole (4,0^23) verified: ||h||^2 = {d2_a1/8.0:.12f} == 2.0 exact!")

    # 2. Speed & uniform multishell test (N = 20,000)
    N = 20000
    Z = rng.random((N, 24)) @ eng.B24_f
    t1 = time.time()
    n_fail, x2, thit, shell = eng.uniform_multishell_batch(Z)
    dt = time.time() - t1
    assert n_fail == 0, f"Ray-exit failures: {n_fail}"
    assert float(x2.max()) <= 2.0 + 1e-12
    G_est = float(x2.mean()) / 24.0
    G_se = float(x2.std()) / (24.0 * math.sqrt(N))
    th6_est = float(np.mean(shell == 6))
    th6_se = math.sqrt(th6_est * (1.0 - th6_est) / N)
    print(f"[PASS] N={N:,} exact Leech CVP + ray-exit in {dt:.2f}s ({N/dt:,.0f} pts/s, 0 failures!)")
    print(f"       G(Lambda_24)     = {G_est:.8f} +/- {G_se:.8f}  (McCullough exact = 0.06575238, z={(G_est-0.06575238)/G_se:+.2f}s)")
    print(f"       theta_6^(2)      = {th6_est:.6f} +/- {th6_se:.6f}  (norm-6 pyramid volume fraction!)")
    print(f"       max ||x||^2 seen = {x2.max():.6f} (R_cov^2 = 2.0)")


if __name__ == "__main__":
    main()
