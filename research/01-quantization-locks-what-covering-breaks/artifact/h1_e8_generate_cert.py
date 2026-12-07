#!/usr/bin/env python3
"""
H1 Part 2: Generate Exact Rational Binary-Bisection Certificate for
M(k) = sum_{v in Phi^+(E_8)} (1 - cos(2*pi*k.v)) (4817 vv^T - 562 I_8) > mu * I_8
across 100% of the W(E_8) fundamental alcove A (outside the 6-design analytic ball B(0, 11/20)).

NOTE: Floating-point arithmetic here is used ONLY as an untrusted search heuristic to
construct the binary split tree. Rigorous verification is performed independently by
h1_e8_verify_cert.py using pure exact Fractions + 30-digit outward-rounded mpmath.iv
Interval Cholesky factorization (zero floating-point trust!).
"""

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

OUT_DIR = Path(__file__).resolve().parent


def build_e8_geometry():
    A = sp.Matrix([
        [sp.Rational(1, 2), sp.Rational(-1, 2), sp.Rational(-1, 2), sp.Rational(-1, 2),
         sp.Rational(-1, 2), sp.Rational(-1, 2), sp.Rational(-1, 2), sp.Rational(1, 2)],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 0, 0, 0, 0, 0],
        [0, -1, 1, 0, 0, 0, 0, 0],
        [0, 0, -1, 1, 0, 0, 0, 0],
        [0, 0, 0, -1, 1, 0, 0, 0],
        [0, 0, 0, 0, -1, 1, 0, 0],
        [0, 0, 0, 0, 0, -1, 1, 0],
    ])
    Omega = A.inv().T
    marks = [2, 3, 4, 6, 5, 4, 3, 2]
    V_mat = sp.Matrix([Omega.row(i) / marks[i] for i in range(8)])
    V_np = np.vstack([np.zeros((1, 8)), np.array(V_mat.tolist(), dtype=np.float64)])

    all_roots = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [sp.Integer(0)] * 8
                    v[i] = sp.Integer(si)
                    v[j] = sp.Integer(sj)
                    all_roots.append(v)
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            all_roots.append([
                sp.Rational(1, 2) if ((mask >> i) & 1) == 0 else sp.Rational(-1, 2)
                for i in range(8)
            ])
    A_inv = A.inv()
    pos_roots = [r for r in all_roots if all(c >= 0 for c in (sp.Matrix([r]) * A_inv))]
    R_np = np.array([[float(x) for x in r] for r in pos_roots], dtype=np.float64)
    return V_np, R_np


def main():
    t0 = time.time()
    V0, R_np = build_e8_geometry()
    VV = R_np[:, :, None] * R_np[:, None, :]  # (120, 8, 8)
    I8 = np.eye(8)

    # Analytic ball radius r_0 = 11/20 = 0.55 (strictly proved in h1_e8_symbolic_proof.py)
    r0 = 11.0 / 20.0
    r0_sq_safe = (r0 ** 2) - 1e-9  # slight inward cushion so exact rational check always passes!
    # Certified global eigenvalue floor outside ball: mu_loew = 15,000!
    # (Wait: since lambda_min(M(k)) > 86,600 * ||k||^2 on 0 < ||k|| <= 0.55,
    #  at r = 0.55 we have 86,600 * 0.3025 = 26,196; so mu_loew = 15,000 gives a huge uniform floor!)
    mu_loew = 15000
    safety_margin = 500.0  # float heuristic requires lb > mu_loew + 500 so interval Cholesky has huge margin!

    def eval_M(p):
        w = 1.0 - np.cos(2.0 * np.pi * (R_np @ p))
        return np.tensordot(w, 4817.0 * VV, axes=(0, 0)) - 562.0 * w.sum() * I8

    def loewner_lb(S):
        dots = S @ R_np.T  # (9, 120)
        a = np.clip(dots.min(axis=0), 0.0, 1.0)
        b = np.clip(dots.max(axis=0), 0.0, 1.0)
        delta2 = (b - a) ** 2
        ca = np.cos(2.0 * np.pi * a)
        cb = np.cos(2.0 * np.pi * b)
        cmin = np.where((a <= 0.5) & (b >= 0.5), -1.0, np.minimum(ca, cb))
        cmax = np.maximum(ca, cb)
        M_plus = 4.0 * (np.pi ** 2) * np.maximum(0.0, cmax)
        m_neg = 4.0 * (np.pi ** 2) * np.maximum(0.0, -cmin)
        c_vv = (4536.0 * M_plus - 281.0 * m_neg) * (delta2 / 8.0)
        c_I = (562.0 / 8.0) * np.sum(m_neg * delta2)
        E_S = np.tensordot(c_vv, VV, axes=(0, 0)) + c_I * I8
        mins = [float(np.linalg.eigvalsh(eval_M(S[j]) - E_S)[0]) for j in range(9)]
        return min(mins)

    stats = {"ball": 0, "loewner": 0, "splits": 0, "max_depth": 0, "min_float_lb": float("inf")}

    def build_tree(S, depth):
        if depth > stats["max_depth"]:
            stats["max_depth"] = depth
        norms2 = np.sum(S ** 2, axis=1)
        if norms2.max() <= r0_sq_safe:
            stats["ball"] += 1
            return ["B"]
        if norms2.min() > 1e-12:
            lb = loewner_lb(S)
            if lb > mu_loew + safety_margin:
                stats["loewner"] += 1
                if lb < stats["min_float_lb"]:
                    stats["min_float_lb"] = lb
                return ["L"]
        # Bisect longest Euclidean edge of simplex S
        D2 = np.sum((S[:, None, :] - S[None, :, :]) ** 2, axis=-1)
        idx = int(np.argmax(D2))
        i, j = divmod(idx, 9)
        if i > j:
            i, j = j, i
        mid = 0.5 * (S[i] + S[j])
        S_left = S.copy()
        S_left[j] = mid
        S_right = S.copy()
        S_right[i] = mid
        stats["splits"] += 1
        left = build_tree(S_left, depth + 1)
        right = build_tree(S_right, depth + 1)
        return [i, j, left, right]

    tree = build_tree(V0, 0)
    elapsed = time.time() - t0
    cert = {
        "schema": "e8_alcove_binary_bisection_cert_v1",
        "r0_num": 11,
        "r0_den": 20,
        "mu_loew": mu_loew,
        "stats_generator": {
            "ball_leaves": stats["ball"],
            "loewner_leaves": stats["loewner"],
            "total_leaves": stats["ball"] + stats["loewner"],
            "internal_splits": stats["splits"],
            "max_depth": stats["max_depth"],
            "min_float_loewner_lb": round(stats["min_float_lb"], 3),
            "generation_seconds": round(elapsed, 3),
        },
        "tree": tree,
    }
    cert_path = OUT_DIR / "e8_alcove_cert.json"
    cert_path.write_text(json.dumps(cert, separators=(",", ":")))
    size_kb = cert_path.stat().st_size / 1024.0
    print(f"Generated {cert_path.name} ({size_kb:.1f} KB) in {elapsed:.3f}s:")
    print(f"  r0 = 11/20, mu_loew = {mu_loew}")
    print(f"  Total leaves = {stats['ball'] + stats['loewner']} (ball={stats['ball']}, loewner={stats['loewner']}), max_depth={stats['max_depth']}")
    print(f"  Min float Loewner LB = {stats['min_float_lb']:.2f} (> {mu_loew})")


if __name__ == "__main__":
    main()
