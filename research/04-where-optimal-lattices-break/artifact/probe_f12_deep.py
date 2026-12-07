#!/usr/bin/env python3
"""
Phase-1b deep probe (pure numpy + sympy, zero scipy):
1. Check exact Gram matrix of the 72 vectors W72 = {w in R8 : w . v12 = 6} projected to v12^perp.
2. Solve LP over P_72 = {y in v12^perp : |y . (2*u_i)| <= 2} via exact active-set simplex!
3. Check whether P_72 == F_{v12} or if R8(4)/R12(8) cut P_72!
4. Compute exact Stab_{Aut(BW_16)}(v12) and test whether it acts IRREDUCIBLY on v12^perp (dim 15)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import time
from collections import Counter
import numpy as np
import sympy as sp

from probe_f12 import enumerate_bw16_relevant_vectors, rm_gen


def lp_max_origin_feasible(c, A, b, tol=1e-10, max_iter=500):
    """
    Maximize c^T x subject to A x <= b, where x=0 is strictly feasible (b > 0).
    Clean primal active-set / simplex method (works cleanly for small d=15, m=72..800).
    Starts at x=0, walks along c until hitting a constraint, adds to active set,
    then walks along projected c in nullspace of active constraints until d=15 active (a vertex),
    then runs simplex vertex pivoting until optimal!
    """
    m, d = A.shape
    x = np.zeros(d, dtype=np.float64)
    active = []  # list of constraint indices with linearly independent rows

    # Phase A: reach a vertex (d linearly independent active constraints)
    for _ in range(d + 50):
        if len(active) == d:
            break
        if len(active) == 0:
            direction = c.copy()
        else:
            Aa = A[active]  # (k, d)
            # Project c onto nullspace of Aa
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            direction = c - Q_a @ (Q_a.T @ c)
        if np.linalg.norm(direction) < tol:
            # Objective lies in row space of active constraints; pick a random nullspace direction to reach a vertex
            rng_local = np.random.default_rng(12345 + len(active))
            r = rng_local.normal(size=d)
            if len(active) > 0:
                Q_a, _ = np.linalg.qr(A[active].T, mode="reduced")
                r = r - Q_a @ (Q_a.T @ r)
            direction = r
        Ad = A @ direction
        slacks = b - A @ x
        # Find tightest forward constraint
        pos = np.nonzero(Ad > tol)[0]
        assert len(pos) > 0, "Polytope unbounded in direction!"
        ratios = slacks[pos] / Ad[pos]
        # Avoid re-picking already active
        best_step = np.min(ratios)
        # Pick the constraint among minimizers that is linearly independent of active
        cand = pos[ratios <= best_step + 1e-11]
        x = x + best_step * direction
        added = False
        if len(active) == 0:
            active.append(int(cand[0]))
            added = True
        else:
            Aa = A[active]
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            for idx in cand:
                if idx in active:
                    continue
                v = A[idx] - Q_a @ (Q_a.T @ A[idx])
                if np.linalg.norm(v) > 1e-8:
                    active.append(int(idx))
                    added = True
                    break
        if not added:
            # Degenerate vertex reached? Check all tight constraints
            tight = np.nonzero(b - A @ x < 1e-8)[0]
            Aa = A[active]
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            for idx in tight:
                if idx in active:
                    continue
                v = A[idx] - Q_a @ (Q_a.T @ A[idx])
                if np.linalg.norm(v) > 1e-8:
                    active.append(int(idx))
                    added = True
                    break
            if not added:
                break

    assert len(active) == d, f"Failed to reach vertex, got {len(active)} active constraints"

    # Phase B: Simplex pivoting on basis `active` (size d)
    # At vertex x = A_B^{-1} b_B, dual multipliers y_dual = (A_B^T)^{-1} c.
    # Optimal iff all y_dual >= -tol!
    # Otherwise, pick most negative y_dual[j] (or Bland's rule to prevent cycling), move along -col_j(A_B^{-1})!
    for it in range(max_iter):
        AB = A[active]
        x = np.linalg.solve(AB, b[active])
        AB_inv = np.linalg.inv(AB)
        duals = AB_inv.T @ c
        neg = np.nonzero(duals < -1e-9)[0]
        if len(neg) == 0:
            return float(c @ x), x, active
        # Bland's rule on active index to avoid degeneracy cycling
        leave_pos = min(neg, key=lambda p: active[p]) if it > 30 else int(np.argmin(duals))
        direction = -AB_inv[:, leave_pos]  # A[active[leave_pos]] . direction = -1 < 0, others 0
        Ad = A @ direction
        slacks = b - A @ x
        slacks[slacks < 0] = 0.0
        pos = np.nonzero(Ad > 1e-10)[0]
        assert len(pos) > 0, "Unbounded in simplex pivot!"
        ratios = slacks[pos] / Ad[pos]
        min_r = np.min(ratios)
        cands = pos[ratios <= min_r + 1e-11]
        # Bland's rule: smallest constraint index
        enter_idx = int(np.min(cands))
        active[leave_pos] = enter_idx
    raise RuntimeError("Simplex did not converge in max_iter")


def main():
    t0 = time.time()
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])

    v12 = np.array([-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    assert any(np.array_equal(v, v12) for v in R12)

    # 1. Inspect W72 = {w in R8 : w . v12 == 6}
    W72 = R8[R8 @ v12 == 6]
    assert len(W72) == 72
    W72_set = {tuple(w.tolist()) for w in W72}
    for w in W72:
        assert tuple((v12 - w).tolist()) in W72_set
    print("[PASS] All 72 vectors in W72 pair up as w <-> v12 - w (36 antipodal pairs in v12^perp!)")

    U72_2 = 2 * W72 - v12[None, :]  # integer vectors, ||2u||^2 = 20
    assert np.all(U72_2 @ v12 == 0)
    assert np.all(np.sum(U72_2 ** 2, axis=1) == 20)
    G72 = U72_2 @ U72_2.T
    print("Gram matrix entries of (2*u_i).(2*u_j) across all 72x72 pairs:")
    for val, cnt in sorted(Counter(G72.flatten().tolist()).items()):
        print(f"  dot = {val:3d} (u_i.u_j = {val/4:5.2f}): count = {cnt} (per vec: {cnt//72})")

    seen = set()
    U36_2 = []
    for row in U72_2:
        t = tuple(row.tolist())
        nt = tuple((-row).tolist())
        if t not in seen and nt not in seen:
            seen.add(t)
            U36_2.append(row)
    U36_2 = np.array(U36_2, dtype=np.int64)
    assert len(U36_2) == 36

    # 2. Orthonormal basis Q (16 x 15) of v12^perp
    v12_f = v12.astype(np.float64)
    _, _, Vt = np.linalg.svd(v12_f[None, :], full_matrices=True)
    Q = Vt[1:].T  # 16 x 15

    A72 = np.vstack([U36_2 @ Q, -(U36_2 @ Q)])
    b72 = np.full(72, 2.0)

    W8_4 = R8[R8 @ v12 == 4]
    W12_8 = R12[R12 @ v12 == 8]
    print(f"\nChecking LP max of y.w over P_72 (72 inequalities |y.(2u)| <= 2):")
    for name, W_grp, b_val in [
        ("R8  dot=4 (378)", W8_4, 2.0),
        ("R12 dot=8 (378)", W12_8, 2.0),
        ("R12 dot=6 (2240)", R12[R12 @ v12 == 6][:30], 3.0),
        ("R8  dot=2 (1080)", R8[R8 @ v12 == 2][:30], 3.0),
    ]:
        max_vals = []
        lim = min(len(W_grp), 40)
        for k in range(lim):
            c = W_grp[k].astype(np.float64) @ Q
            val, yq, _ = lp_max_origin_feasible(c, A72, b72)
            max_vals.append(val)
        mx = max(max_vals)
        mn = min(max_vals)
        status = "REDUNDANT (P_72 <= F_v12!)" if mx <= b_val + 1e-8 else f"ACTIVE!! CUTS P_72 BY {mx - b_val:.6f}!!"
        print(f"  {name:20s}: max(y.w) over P_72 in [{mn:.6f}, {mx:.6f}] vs b_w = {b_val:.1f} -> {status}")

    # Sample extreme points of P_72!
    rng = np.random.default_rng(42)
    verts = {}
    for trial in range(400):
        c = rng.normal(size=15)
        _, yq, _ = lp_max_origin_feasible(c, A72, b72)
        y = Q @ yq
        key = tuple(np.round(y * 12).astype(int).tolist())
        y2 = float(np.dot(y, y))
        if key not in verts:
            verts[key] = (y, y2)
    print(f"\nRandom LP vertex sampling of P_72 (400 trials): found {len(verts)} distinct vertices!")
    norms = Counter(round(v[1], 6) for v in verts.values())
    print("Vertex ||y||^2 distribution on P_72:")
    for n2, cnt in sorted(norms.items()):
        print(f"  ||y||^2 = {n2:.6f} (||x||^2 = {3+n2:.6f}): {cnt} sampled")
    print("Sample vertices y of P_72:")
    for idx, (key, (y, y2)) in enumerate(list(verts.items())[:8]):
        x = 0.5 * v12_f + y
        slacks = 2.0 - np.abs(U36_2 @ y)
        n_tight = int(np.sum(slacks < 1e-7))
        s8 = 4.0 - (R8 @ x)
        s12 = 6.0 - (R12 @ x)
        print(f"  v[{idx}]: ||y||^2={y2:.6f}, tight_P72={n_tight}, min_slack_R8={s8.min():.6f}, min_slack_R12={s12.min():.6f}, 12*y={np.round(12*y, 2).tolist()}")

    # 3. Check Stab_{Aut(BW_16)}(v12) irreducibility on v12^perp!
    G24 = rm_gen(2, 4)
    G14 = rm_gen(1, 4)

    def in_bw16(V):
        Vr = np.rint(V)
        if np.max(np.abs(V - Vr)) > 1e-9:
            return False
        Vi = Vr.astype(np.int64)
        b0 = Vi & 1
        if np.any((b0 @ G24.T) & 1):
            return False
        b1 = ((Vi - b0) >> 1) & 1
        if np.any(b1.sum(axis=-1) & 1):
            return False
        return True

    gens_bw16 = [G14[r].astype(float) for r in range(5)]
    for j in range(1, 16):
        v = np.zeros(16); v[0] = 2; v[j] = 2; gens_bw16.append(v)
    gens_bw16.append(np.array([4.0] + [0.0] * 15))
    G_bw16 = np.array(gens_bw16)

    aut_gens = []
    for bit in range(4):
        P = np.zeros((16, 16))
        for i in range(16): P[i ^ (1 << bit), i] = 1.0
        aut_gens.append(P)
    for b1 in range(4):
        for b2 in range(4):
            if b1 == b2: continue
            P = np.zeros((16, 16))
            for i in range(16): P[i ^ (((i >> b2) & 1) << b1), i] = 1.0
            aut_gens.append(P)
    for r in range(G24.shape[0]):
        aut_gens.append(np.diag(1.0 - 2.0 * G24[r].astype(float)))
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float) / 2.0
    BH = np.kron(np.eye(4), H4)
    H16 = np.array([[1 if (bin(i & j).count("1") % 2 == 0) else -1 for j in range(16)] for i in range(16)], dtype=float) / 4.0
    aut_gens.extend([BH, H16])
    Phi = np.zeros((16, 16))
    for k in range(8):
        Phi[2 * k, 2 * k] = 1; Phi[2 * k, 2 * k + 1] = -1
        Phi[2 * k + 1, 2 * k] = 1; Phi[2 * k + 1, 2 * k + 1] = 1
    Phi_orth = Phi / np.sqrt(2.0)
    for g in list(aut_gens):
        gc = Phi_orth.T @ g @ Phi_orth
        if in_bw16(G_bw16 @ gc.T):
            aut_gens.append(gc)

    uniq_gens = []
    for g in aut_gens:
        if not any(np.allclose(g, u, atol=1e-9) for u in uniq_gens):
            uniq_gens.append(g)
    print(f"\nAut(BW_16) generator set size: {len(uniq_gens)}")

    t_bfs = time.time()
    v0_key = tuple(v12.tolist())
    parent = {v0_key: None}
    queue = [v0_key]
    idx_q = 0
    stab_gen_pairs = []
    # Use a compact subset of 18 diverse generators for fast BFS, then check orbit size!
    # Actually let's use all uniq_gens but only test 12 until queue empties, then check rest
    while idx_q < len(queue):
        cur = queue[idx_q]
        idx_q += 1
        v_cur = np.array(cur, dtype=np.float64)
        for g_idx, g in enumerate(uniq_gens):
            vn = np.rint(g @ v_cur).astype(np.int64)
            nkey = tuple(vn.tolist())
            if nkey not in parent:
                parent[nkey] = (cur, g_idx)
                queue.append(nkey)
            elif len(stab_gen_pairs) < 80:
                stab_gen_pairs.append((cur, g_idx, nkey))
    print(f"BFS orbit of v12: size = {len(parent)} (expected 61440!) in {time.time()-t_bfs:.2f}s")

    def get_rep(key):
        chain = []
        k = key
        while parent[k] is not None:
            pk, gi = parent[k]
            chain.append(gi)
            k = pk
        M = np.eye(16)
        for gi in reversed(chain):
            M = uniq_gens[gi] @ M
        return M

    stab_gens = []
    for cur in queue[::1000]:
        v_cur = np.array(cur, dtype=np.float64)
        for g_idx in range(min(15, len(uniq_gens))):
            vn = np.rint(uniq_gens[g_idx] @ v_cur).astype(np.int64)
            nkey = tuple(vn.tolist())
            stab_gen_pairs.append((cur, g_idx, nkey))
    for cur, gi, nkey in stab_gen_pairs[:120]:
        M_cur = get_rep(cur)
        M_nxt = get_rep(nkey)
        S = M_nxt.T @ uniq_gens[gi] @ M_cur
        assert np.allclose(S @ v12_f, v12_f, atol=1e-9)
        if not np.allclose(S, np.eye(16), atol=1e-9):
            if not any(np.allclose(S, u, atol=1e-8) for u in stab_gens):
                stab_gens.append(S)
    print(f"Extracted {len(stab_gens)} distinct Schreier generators of Stab(v12)!")

    R15 = [Q.T @ S @ Q for S in stab_gens]
    X0 = rng.normal(size=(15, 15))
    X = 0.5 * (X0 + X0.T)
    for it in range(300):
        Xn = np.zeros_like(X)
        for R in R15:
            Xn += R @ X @ R.T
        X = Xn / len(R15)
        if (it + 1) % 25 == 0:
            ev = np.linalg.eigvalsh(X)
            if ev[-1] - ev[0] < 1e-13:
                break
    ev = np.linalg.eigvalsh(X)
    print(f"Reynolds test on Stab(v12) acting on v12^perp (dim 15, {it+1} iters):")
    print(f"  eigenvalues = {np.round(ev, 8).tolist()}")
    print(f"  spread = {ev[-1] - ev[0]:.3e}")
    if ev[-1] - ev[0] > 1e-6:
        uniq_ev = np.unique(np.round(ev, 5), return_counts=True)
        print(f"  DECOMPOSES into invariant subspaces: {list(zip(uniq_ev[0].tolist(), uniq_ev[1].tolist()))}")
    else:
        print("  *** IRREDUCIBLE ON v12^perp (dim 15)!! S_{v12} IS STRICTLY ISOTROPIC!! ***")


if __name__ == "__main__":
    main()
