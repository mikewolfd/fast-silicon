#!/usr/bin/env python3
"""
Exact 16D Barnes-Wall Lattice (BW_16, integer coords det=4096) Python Interface & Parity Oracle
wrapping libbw16_cvp.so (zero approximations, zero fallbacks).
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import ctypes
import math
import time
from itertools import combinations
from pathlib import Path
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form

SCRATCH = Path(__file__).resolve().parent


def build_rm14_and_bw16_basis():
    """Construct RM(1,4) (32 codewords) and exact integer HNF basis B16 (det=4096) of BW_16."""
    idx = np.arange(16, dtype=np.uint32)
    vs = np.array([(idx >> k) & 1 for k in range(4)], dtype=np.uint8)
    rows = [np.ones(16, dtype=np.uint8)] + [vs[k] for k in range(4)]
    G14 = np.array(rows, dtype=np.uint8)
    msgs = ((np.arange(32, dtype=np.uint32)[:, None] >> np.arange(5, dtype=np.uint32)) & 1).astype(np.uint8)
    CW14 = np.ascontiguousarray(((msgs @ G14) & 1).astype(np.uint8))

    gens = [list(G14[r].astype(int)) for r in range(5)]
    for j in range(1, 16):
        v = [0] * 16; v[0] = 2; v[j] = 2; gens.append(v)
    for j in range(16):
        v = [0] * 16; v[j] = 4; gens.append(v)
    H = hermite_normal_form(sp.Matrix(gens).T)
    B16 = np.array(H.T.tolist(), dtype=np.int64)
    assert abs(int(sp.Matrix(B16.tolist()).det())) == 4096
    return CW14, B16


class BW16CVP:
    def __init__(self):
        self.CW14, self.B16 = build_rm14_and_bw16_basis()
        self.B16_f = self.B16.astype(np.float64)
        self.rm14_set = {tuple(row.tolist()) for row in self.CW14}

        self.lib = ctypes.CDLL(str(SCRATCH / "libbw16_cvp.so"))
        self.lib.bw16_init_rm14.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self.lib.bw16_init_rm14(self.CW14.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

        self.lib.bw16_cvp_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        self.lib.bw16_ray_exit_single.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        self.lib.bw16_ray_exit_single.restype = ctypes.c_int

        self.lib.bw16_uniform_multishell_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.bw16_uniform_multishell_batch.restype = ctypes.c_int

        self.lib.bw16_antithetic_pairs_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]

    def verify_member(self, x_int):
        x = np.asarray(x_int, dtype=np.int64)
        c = tuple((x & 1).tolist())
        if c not in self.rm14_set:
            return False
        z = (x - (x & 1)) >> 1
        return (int(z.sum()) & 1) == 0

    def cvp_batch(self, Y, d_vec=None, return_x=False):
        Y = np.ascontiguousarray(Y, dtype=np.float64)
        N = Y.shape[0]
        d2 = np.empty(N, dtype=np.float64)
        X = np.empty((N, 16), dtype=np.int64) if return_x else None
        d_ptr = None
        if d_vec is not None:
            d_arr = np.ascontiguousarray(d_vec, dtype=np.float64)
            d_ptr = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.lib.bw16_cvp_batch(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            d_ptr,
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if return_x else None,
        )
        return (d2, X) if return_x else d2

    def ray_exit(self, x_int):
        x = np.ascontiguousarray(x_int, dtype=np.float64)
        thit = ctypes.c_double()
        vn2 = ctypes.c_int64()
        v = np.empty(16, dtype=np.int64)
        rc = self.lib.bw16_ray_exit_single(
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
        n_fail = self.lib.bw16_uniform_multishell_batch(
            Z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            x2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            thit.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            shell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return n_fail, x2, thit, shell

    def antithetic_pairs_batch(self, X, t_strain, n_pairs=8):
        X = np.ascontiguousarray(X, dtype=np.float64)
        N = X.shape[0]
        d2p = np.empty((N, n_pairs), dtype=np.float64)
        d2m = np.empty((N, n_pairs), dtype=np.float64)
        self.lib.bw16_antithetic_pairs_batch(
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            float(t_strain),
            int(n_pairs),
            d2p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d2m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return d2p, d2m


def python_bruteforce_bw16_cvp(y, CW14, d_vec=None):
    if d_vec is None:
        d_vec = np.ones(16, dtype=np.float64)
    u = y / d_vec
    r = CW14.astype(np.float64)
    q = np.rint((u[None, :] - r) * 0.5)
    v0 = r + 2.0 * q
    diff0 = u[None, :] - v0
    e0 = (d_vec[None, :] ** 2) * (diff0 ** 2)
    base = e0.sum(axis=1)
    par = (q.astype(np.int64).sum(axis=1) & 1)
    v1 = v0 + np.where(diff0 >= 0.0, 2.0, -2.0)
    e1 = (d_vec[None, :] ** 2) * ((u[None, :] - v1) ** 2)
    pen = np.min(np.maximum(e1 - e0, 0.0), axis=1)
    tot = base + np.where(par != 0, pen, 0.0)
    return float(np.min(tot))


def main():
    t0 = time.time()
    eng = BW16CVP()
    rng = np.random.default_rng(20261616)

    # 1. Parity against NumPy 32-coset oracle (unstrained & strained)
    Y_t = rng.random((100, 16)) @ eng.B16_f
    d2_c, X_c = eng.cvp_batch(Y_t, return_x=True)
    max_err_u = 0.0
    for i in range(100):
        assert eng.verify_member(X_c[i])
        max_err_u = max(max_err_u, abs(d2_c[i] - python_bruteforce_bw16_cvp(Y_t[i], eng.CW14)))
    d_st = np.ones(16); d_st[0] = math.exp(0.04); d_st[1] = math.exp(-0.04); d_st[5] = 1.09; d_st[11] = 0.91
    d2_s, X_s = eng.cvp_batch(Y_t, d_vec=d_st, return_x=True)
    max_err_s = 0.0
    for i in range(100):
        assert eng.verify_member(X_s[i])
        max_err_s = max(max_err_s, abs(d2_s[i] - python_bruteforce_bw16_cvp(Y_t[i], eng.CW14, d_st)))
    assert max_err_u < 1e-12 and max_err_s < 1e-12
    print(f"[PASS] Exact BW_16 C vs NumPy 32-coset parity: unstrained={max_err_u:.2e}, strained={max_err_s:.2e}!")

    # 2. Parity against 100% EXACT RATIONAL p=2 moments in f12_exact_moments.json!
    N = 400_000
    Z = rng.random((N, 16)) @ eng.B16_f
    t1 = time.time()
    n_fail, x2, thit, shell = eng.uniform_multishell_batch(Z)
    dt = time.time() - t1
    assert n_fail == 0, f"BW16 ray-exit failures: {n_fail}"
    assert float(x2.max()) <= 6.0 + 1e-12

    E2_ex = 64.0 * 207049815983.0 / 4287303820800.0
    th12_ex = 58176427.0 / 1751349600.0
    Ey2_12_ex = 245855135.0 / 349058562.0
    Ey2_8_ex = 126880298350.0 / 86351831823.0

    E2_mc = float(x2.mean()); E2_se = float(x2.std()) / math.sqrt(N)
    is12 = (shell == 12)
    th12_mc = float(is12.mean()); th12_se = math.sqrt(th12_mc * (1 - th12_mc) / N)
    # On facet F_v: ||z||^2 = thit^2 * x2 = rho_v^2 + ||y||^2 => ||y||^2 = thit^2 * x2 - rho_v^2!
    z2 = (thit ** 2) * x2
    y2_12 = z2[is12] - 3.0
    y2_8 = z2[~is12] - 2.0
    Ey12_mc = float(y2_12.mean()); Ey12_se = float(y2_12.std()) / math.sqrt(len(y2_12))
    Ey8_mc = float(y2_8.mean()); Ey8_se = float(y2_8.std()) / math.sqrt(len(y2_8))

    print(f"[PASS] N={N:,} exact BW_16 CVP + ray-exit in {dt:.2f}s ({N/dt:,.0f} pts/s, 0 failures!)")
    print(f"       E_2 (int)     = {E2_mc:.8f} +/- {E2_se:.8f} | exact = {E2_ex:.8f} (z={(E2_mc-E2_ex)/E2_se:+.2f}s)")
    print(f"       theta_12^(2)  = {th12_mc:.8f} +/- {th12_se:.8f} | exact = {th12_ex:.8f} (z={(th12_mc-th12_ex)/th12_se:+.2f}s)")
    print(f"       E_F12[||y||^2]= {Ey12_mc:.8f} +/- {Ey12_se:.8f} | exact = {Ey2_12_ex:.8f} (z={(Ey12_mc-Ey2_12_ex)/Ey12_se:+.2f}s)")
    print(f"       E_F8[||y||^2] = {Ey8_mc:.8f} +/- {Ey8_se:.8f} | exact = {Ey2_8_ex:.8f} (z={(Ey8_mc-Ey2_8_ex)/Ey8_se:+.2f}s)")
    print(f"       max ||x||^2   = {x2.max():.6f} (R_cov^2 = 6.0)")


if __name__ == "__main__":
    main()
