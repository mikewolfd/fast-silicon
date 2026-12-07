#!/usr/bin/env python3
"""
Phase-1 probe: Inspect BW_16 norm-12 relevant vectors, Stab(v_12),
and the exact geometry (facets, vertices, symmetry) of the 15D facet F_{v_12}.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import time
from collections import Counter
from itertools import combinations
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form


def rm_gen(r, m):
    n = 1 << m
    idx = np.arange(n, dtype=np.uint32)
    vs = np.array([(idx >> k) & 1 for k in range(m)], dtype=np.uint8)
    rows = [np.ones(n, dtype=np.uint8)]
    for deg in range(1, r + 1):
        for comb in combinations(range(m), deg):
            v = np.ones(n, dtype=np.uint8)
            for k in comb:
                v &= vs[k]
            rows.append(v)
    return np.array(rows, dtype=np.uint8)


def enumerate_bw16_relevant_vectors():
    G14 = rm_gen(1, 4)
    msgs = ((np.arange(32, dtype=np.uint32)[:, None] >> np.arange(5, dtype=np.uint32)) & 1).astype(np.uint8)
    CW14 = ((msgs @ G14) & 1).astype(np.int64)

    gens = [list(G14[r].astype(int)) for r in range(5)]
    for j in range(1, 16):
        v = [0] * 16; v[0] = 2; v[j] = 2; gens.append(v)
    for j in range(16):
        v = [0] * 16; v[j] = 4; gens.append(v)
    H = hermite_normal_form(sp.Matrix(gens).T)
    B16 = np.array(H.T.tolist(), dtype=np.int64)
    assert round(abs(np.linalg.det(B16.astype(float)))) == 4096

    bits = ((np.arange(1, 65536, dtype=np.uint32)[:, None] >> np.arange(16, dtype=np.uint32)) & 1).astype(np.int64)
    X_all = bits @ B16

    min_norm2 = np.full(65535, 10 ** 9, dtype=np.int64)
    min_mult = np.zeros(65535, dtype=np.int64)
    best_v = np.zeros((65535, 16), dtype=np.int64)

    for c_idx in range(32):
        c0 = CW14[c_idx]
        U = X_all - 2 * c0[None, :]
        q = U >> 2
        rem = U & 3
        d0 = np.where(rem == 3, q + 1, q)
        err0 = np.where(rem == 0, 0, np.where(rem == 2, 4, 1))
        base_d2 = err0.sum(axis=1)
        n_half = (rem == 2).sum(axis=1)
        par_odd = (d0.sum(axis=1) & 1).astype(bool)

        c_d2 = base_d2.copy()
        c_mult = np.ones(65535, dtype=np.int64)
        has_half = n_half >= 1
        c_mult[has_half] = np.left_shift(1, np.minimum(n_half[has_half] - 1, 20))

        need_flip = (~has_half) & par_odd
        n_13 = ((rem == 1) | (rem == 3)).sum(axis=1)
        nf_13 = need_flip & (n_13 > 0)
        nf_0 = need_flip & (n_13 == 0)
        c_d2[nf_13] += 8
        c_mult[nf_13] = n_13[nf_13]
        c_d2[nf_0] += 16
        c_mult[nf_0] = 32

        better = c_d2 < min_norm2
        tied = c_d2 == min_norm2
        min_mult[tied] += c_mult[tied]
        min_norm2[better] = c_d2[better]
        min_mult[better] = c_mult[better]

        if np.any(better):
            idx_b = np.nonzero(better)[0]
            d_sel = d0[idx_b].copy()
            rem_b = rem[idx_b]
            par_b = par_odd[idx_b]
            for k_i in range(len(idx_b)):
                if par_b[k_i]:
                    rrow = rem_b[k_i]
                    h2 = np.nonzero(rrow == 2)[0]
                    if len(h2):
                        d_sel[k_i, h2[0]] += 1
                    else:
                        h13 = np.nonzero((rrow == 1) | (rrow == 3))[0]
                        if len(h13):
                            j = h13[0]
                            d_sel[k_i, j] += (1 if rrow[j] == 1 else -1)
                        else:
                            d_sel[k_i, 0] += 1
            best_v[idx_b] = U[idx_b] - 4 * d_sel

    rel8_half = best_v[(min_norm2 == 8) & (min_mult == 2)]
    rel12_half = best_v[(min_norm2 == 12) & (min_mult == 2)]
    return B16, CW14, rel8_half, rel12_half


def main():
    t0 = time.time()
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])
    print(f"Enumerated R8={len(R8)}, R12={len(R12)} in {time.time()-t0:.2f}s")

    prof8 = Counter(tuple(sorted(np.abs(v).tolist(), reverse=True)) for v in R8)
    prof12 = Counter(tuple(sorted(np.abs(v).tolist(), reverse=True)) for v in R12)
    print("\nR8 coordinate profiles:")
    for k, c in prof8.most_common():
        print(f"  {k}: {c}")
    print("\nR12 coordinate profiles:")
    for k, c in prof12.most_common():
        print(f"  {k}: {c}")

    print("\nSample R12 vectors per profile:")
    seen = set()
    v12_best = None
    for v in R12:
        p = tuple(sorted(np.abs(v).tolist(), reverse=True))
        if p not in seen:
            seen.add(p)
            print(f"  {p}: {v.tolist()}")
            if v12_best is None or np.count_nonzero(v) < np.count_nonzero(v12_best):
                v12_best = v.copy()

    print(f"\nChosen v12 = {v12_best.tolist()}, ||v12||^2 = {int(np.dot(v12_best, v12_best))}")

    dots8 = R8 @ v12_best
    dots12 = R12 @ v12_best
    print("\nInner products v12 . w for w in R8:")
    for d, c in sorted(Counter(dots8.tolist()).items(), reverse=True):
        print(f"  dot={d:3d}, b_w = (8-dot)/2 = {(8-d)/2:4.1f}, count={c}")
    print("\nInner products v12 . w for w in R12:")
    for d, c in sorted(Counter(dots12.tolist()).items(), reverse=True):
        print(f"  dot={d:3d}, b_w = (12-dot)/2 = {(12-d)/2:4.1f}, count={c}")

    print("\nClosest hyperplanes to center y=0 of F_{v12} (ranked by h_w^2 = b_w^2 / ||w_perp||^2):")
    groups = {}
    for shell_name, W, n2 in [("R8", R8, 8), ("R12", R12, 12)]:
        dots = W @ v12_best
        for d in sorted(set(dots.tolist()), reverse=True):
            if shell_name == "R12" and d == 12:
                continue
            w_perp2 = n2 - (d * d) / 12.0
            bw = (n2 - d) / 2.0
            h2 = float("inf") if w_perp2 < 1e-12 else (bw * bw) / w_perp2
            cnt = int(np.sum(dots == d))
            groups[(h2, shell_name, d, bw, w_perp2)] = cnt
    for (h2, shell_name, d, bw, w_perp2), cnt in sorted(groups.items())[:15]:
        print(f"  {shell_name:3s} dot={d:3d}: b_w={bw:4.1f}, ||w_perp||^2={w_perp2:7.4f}, h_w^2={h2:8.5f}, count={cnt}")

    for shell_name, W, n2 in [("R8", R8, 8), ("R12", R12, 12)]:
        dots = W @ v12_best
        mx = int(np.max(dots[dots < n2])) if shell_name == "R12" else int(np.max(dots))
        W_top = W[dots == mx]
        print(f"\nTop {shell_name} (dot={mx}, count={len(W_top)}):")
        for k in range(min(10, len(W_top))):
            print(f"  {W_top[k].tolist()}")
        W_perp = W_top - np.outer(W_top @ v12_best / 12.0, v12_best)
        svals = np.linalg.svd(W_perp, compute_uv=False)
        rk = int(np.sum(svals > 1e-9))
        print(f"  rank(W_perp) = {rk}, distinct singular values = {np.unique(np.round(svals[svals > 1e-9], 5))}")


if __name__ == "__main__":
    main()
