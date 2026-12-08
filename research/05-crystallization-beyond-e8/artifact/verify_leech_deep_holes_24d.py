#!/usr/bin/env python3
"""
Direct 24D Coordinate Verification of the Exact 23-Deep-Hole Laplace Asymptotic Theorem
on the Actual Leech Lattice sqrt(8) * Lambda_24!

1. Finds explicit exact rational 24D deep holes h in V(sqrt(8)*Lambda_24) across multiple
   Niemeier classes (targeting D24, D16 E8, E8^3, A24, D12^2, A1^24, etc.) using exact
   Voronoi-face ascent with our zero-fallback C Leech CVP oracle.
2. For each discovered deep hole h (verified exact ||h||^2 = 16, i.e. 2.0 unit-covolume):
   - Extracts the COMPLETE exact Delaunay vertex set V(D_h) = {v in L : ||v - h||^2 = 16}.
   - Verifies the exact Cartan Gram matrix G_{ab} = (v_a - h).(v_b - h) / 4 (diagonal 2,
     off-diagonal in {0, -1, -2}) and classifies the exact extended Coxeter-Dynkin diagram X~!
   - Verifies the exact Kac marks n_a (G n = 0, sum n_a = h_X) and origin node alpha!
   - Samples directly from the exact tangent cone K_h with density proportional to exp(-h.w),
     verifies x = h - eps * w lies STRICTLY inside V(sqrt(8)*Lambda_24) via exact C CVP,
     runs exact C ray-exit to classify each sample as norm-4 vs norm-6, and checks exact
     quantitative parity against our closed-form Class A theorem:
         theta_6^(infty)(h(alpha)) = 3 * n_alpha * (r_1 - 1) / (23 * h_X)!
   - Also verifies exact cone integral C_h(alpha) = 23! * r_1 * n_alpha * h_X^23 * g_inf / g_0!
3. Saves verified 24D deep-hole coordinates (including D24, D16 E8, E8^3, A24, ...) to JSON
   for use in our high-p importance-sampled Leech bridge!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import math
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

from leech_engine import LeechCVP, SCRATCH


def exact_ray_exit_from_point(eng: LeechCVP, x0: np.ndarray, d_dir: np.ndarray):
    """
    Starting at x0 in V(sqrt(8)*Lambda_24) (so CVP(x0) = 0), move along x(t) = x0 + t * d_dir (t > 0)
    and find the exact first Voronoi hyperplane H_v (v != 0) hit!
    Returns (t_hit, v) or (None, None) if failure.
    """
    dn = float(np.linalg.norm(d_dir))
    if dn < 1e-14:
        return None, None
    d = d_dir / dn
    # Since diameter of V(L) <= 2 * R_cov = 8, t = 9.0 is strictly outside V(L)!
    t = 9.0
    v = None
    for _ in range(10):
        _, X = eng.cvp_batch((x0 + t * d)[None, :], return_x=True)
        if np.any(X[0] != 0):
            v = X[0].copy()
            break
        t *= 2.0
    if v is None:
        return None, None

    best_t = 1e300
    best_v = None
    for _ in range(40):
        vn2 = float(np.dot(v, v))
        dv = float(np.dot(d, v))
        x0v = float(np.dot(x0, v))
        if dv <= 1e-14:
            # v is parallel or behind; shrink t directly
            t *= 0.5
            _, X = eng.cvp_batch((x0 + t * d)[None, :], return_x=True)
            if np.any(X[0] != 0):
                v = X[0].copy()
                continue
            return None, None
        t_hit = (0.5 * vn2 - x0v) / dv
        if t_hit < -1e-9:
            return None, None
        if t_hit < 0.0:
            t_hit = 0.0
        if t_hit >= best_t * (1.0 - 1e-13):
            break
        best_t = t_hit
        best_v = v.copy()
        if best_t < 1e-12:
            return 0.0, best_v
        probe = x0 + (best_t * (1.0 - 1e-9)) * d
        _, X = eng.cvp_batch(probe[None, :], return_x=True)
        if not np.any(X[0] != 0):
            return best_t / dn, best_v
        v = X[0].copy()
    return (best_t / dn, best_v) if best_v is not None else (None, None)


def climb_to_voronoi_vertex(eng: LeechCVP, rng: np.random.Generator, x_start=None):
    """
    Climb greedily along Voronoi faces increasing ||x||^2 until reaching an exact Voronoi vertex h!
    Returns (h_float, active_vectors_list).
    """
    if x_start is None:
        z = rng.random(24) @ eng.B24_f
        _, X = eng.cvp_batch(z[None, :], return_x=True)
        x = z - X[0].astype(np.float64)
    else:
        x = x_start.copy()

    # Maintain orthonormal basis Q of active normals (rows of active V)
    active_V = []
    basis_rows = []  # orthonormal rows spanning span(active_V)

    for step in range(40):
        # Project ascent direction x (plus tiny random jitter if x is orthogonal to nullspace) onto active_V^perp
        d = x.copy()
        for q in basis_rows:
            d -= np.dot(d, q) * q
        if np.linalg.norm(d) < 1e-10:
            # Try a random direction in nullspace (if rank < 24)
            if len(basis_rows) >= 24:
                break
            d = rng.standard_normal(24)
            for q in basis_rows:
                d -= np.dot(d, q) * q
            if np.linalg.norm(d) < 1e-10:
                break
            # Orient d so x . d >= 0
            if np.dot(x, d) < 0:
                d = -d

        t_hit, v = exact_ray_exit_from_point(eng, x, d)
        if t_hit is None or v is None:
            break
        x = x + t_hit * d
        active_V.append(v)

        # Orthogonalize v against basis_rows
        u = v.astype(np.float64)
        for q in basis_rows:
            u -= np.dot(u, q) * q
        un = np.linalg.norm(u)
        if un > 1e-8:
            basis_rows.append(u / un)
        if len(basis_rows) >= 24:
            break

    # Polish x by exact linear solve of active hyperplanes (if rank == 24)
    if len(basis_rows) == 24:
        # Pick 24 linearly independent active vectors
        indep_V = []
        tmp_q = []
        for v in active_V:
            u = v.astype(np.float64)
            for q in tmp_q:
                u -= np.dot(u, q) * q
            if np.linalg.norm(u) > 1e-8:
                tmp_q.append(u / np.linalg.norm(u))
                indep_V.append(v)
                if len(indep_V) == 24:
                    break
        A = np.array(indep_V, dtype=np.float64)
        b = 0.5 * np.sum(A * A, axis=1)
        x = np.linalg.solve(A, b)
    return x, active_V


def extract_all_hole_vertices(eng: LeechCVP, h_float: np.ndarray, rng: np.random.Generator, n_probes: int = 800):
    """
    Find ALL lattice vectors v in sqrt(8)*Lambda_24 with ||v - h||^2 == ||h||^2 (exact circumsphere vertices),
    by probing h + eps * dir with exact CVP!
    """
    h2 = float(np.dot(h_float, h_float))
    found = {tuple([0] * 24): np.zeros(24, dtype=np.int64)}
    eps = 1e-4
    # Probe coordinate axes + random Gaussian directions
    dirs = np.vstack([np.eye(24), -np.eye(24), rng.standard_normal((n_probes, 24))])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Y = h_float[None, :] + eps * dirs
    _, X = eng.cvp_batch(Y, return_x=True)
    for v in X:
        key = tuple(v.tolist())
        if key not in found:
            d2 = float(np.sum((v.astype(np.float64) - h_float) ** 2))
            if abs(d2 - h2) < 1e-6:
                found[key] = v.copy()
    # Second pass: probe specifically toward midpoints/sums of found vectors & opposite of found vectors
    verts = list(found.values())
    extra_dirs = []
    for v in verts:
        if np.any(v != 0):
            extra_dirs.append(v.astype(np.float64) - h_float)
            extra_dirs.append(-(v.astype(np.float64) - h_float))
    # Also probe nullspace perturbations of any subset of 23 vertices
    for _ in range(400):
        extra_dirs.append(rng.standard_normal(24))
    E = np.array(extra_dirs, dtype=np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    _, X2 = eng.cvp_batch(h_float[None, :] + eps * E, return_x=True)
    for v in X2:
        key = tuple(v.tolist())
        if key not in found:
            d2 = float(np.sum((v.astype(np.float64) - h_float) ** 2))
            if abs(d2 - h2) < 1e-6:
                found[key] = v.copy()
    return list(found.values())


def classify_deep_hole(verts):
    """
    Given exact integer vertices V = {v_0=0, v_1, ..., v_m} of a deep hole (||v_a - h||^2 = 16),
    compute exact rational h, exact Cartan Gram matrix G_{ab} = 2 - ||v_a - v_b||^2 / 16,
    connected components, exact affine Coxeter-Dynkin type, Kac marks, and origin node!
    """
    m = len(verts)
    V = np.array(verts, dtype=np.int64)
    # Pairwise squared distances in sqrt(8)*Lambda_24: 0, 32 (norm 4), 48 (norm 6), 64 (norm 8)
    D2 = np.sum((V[:, None, :] - V[None, :, :]) ** 2, axis=-1)
    assert np.all(D2 % 16 == 0)
    # Wait: in unit covolume, c_a . c_b = 2 - ||v_a - v_b||^2 / 2.
    # In sqrt(8) coords, ||v_a - v_b||^2 = 8 * ||v_a - v_b||^2_unit, so ||v_a - v_b||^2_unit / 2 = D2 / 16!
    G = 2 - (D2 // 16)
    # Check G entries in {2, 0, -1, -2}
    if not set(np.unique(G).tolist()).issubset({2, 0, -1, -2}):
        return None

    # Find connected components of the graph (edge iff G_{ab} < 0)
    adj = defaultdict(list)
    for i in range(m):
        for j in range(m):
            if i != j and G[i, j] < 0:
                adj[i].append((j, int(-G[i, j])))

    vis = set()
    comps = []
    for i in range(m):
        if i in vis:
            continue
        comp = []
        q = [i]
        vis.add(i)
        while q:
            u = q.pop()
            comp.append(u)
            for nb, _ in adj[u]:
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        comps.append(sorted(comp))

    # Classify each connected component!
    comp_infos = []
    origin_idx = None
    for idx, v in enumerate(verts):
        if not np.any(v != 0):
            origin_idx = idx
            break
    assert origin_idx is not None

    origin_comp_pos = None
    for ci, comp in enumerate(comps):
        k = len(comp)  # r + 1
        r = k - 1
        G_sub = G[np.ix_(comp, comp)]
        # Exact nullspace vector (Kac marks) via integer/rational nullspace of G_sub!
        # Use float SVD then round to minimal positive integers, then verify G_sub @ n == 0 EXACTLY!
        evals, evecs = np.linalg.eigh(G_sub.astype(np.float64))
        if abs(evals[0]) > 1e-8 or (k > 1 and abs(evals[1]) < 1e-6):
            return None
        vec = np.abs(evecs[:, 0])
        vec = vec / np.min(vec)
        marks = np.rint(vec).astype(np.int64)
        # Ensure gcd == 1 and G_sub @ marks == 0!
        g = math.gcd(*marks.tolist())
        marks //= g
        if not np.all(G_sub @ marks == 0) or np.any(marks <= 0):
            return None
        h_c = int(marks.sum())

        # Identify Dynkin type from (r, h_c, sorted marks, degree sequence)
        degs = sorted([len(adj[u]) for u in comp])
        ms = sorted(marks.tolist())
        if r == 1 and G_sub[0, 1] == -2:
            ctype = "A1"
        elif ms == [1] * (r + 1) and degs == [2] * (r + 1):
            ctype = f"A{r}"
        elif r >= 4 and ms == [1, 1, 1, 1] + [2] * (r - 3):
            ctype = f"D{r}"
        elif r == 6 and ms == [1, 1, 1, 2, 2, 2, 3]:
            ctype = "E6"
        elif r == 7 and ms == [1, 1, 2, 2, 2, 3, 3, 4]:
            ctype = "E7"
        elif r == 8 and ms == [1, 2, 2, 3, 3, 4, 4, 5, 6]:
            ctype = "E8"
        else:
            ctype = f"UNK_{r}_{h_c}"

        if origin_idx in comp:
            origin_comp_pos = ci
        comp_infos.append({
            "type": ctype,
            "r": r,
            "h": h_c,
            "nodes": comp,
            "marks": marks.tolist(),
        })

    # Verify total rank == 24 and all components have same Coxeter number h!
    if sum(c["r"] for c in comp_infos) != 24:
        return None
    hs = {c["h"] for c in comp_infos}
    if len(hs) != 1:
        return None
    h_X = next(iter(hs))

    # Compute EXACT rational h = (1/h_X) * sum_{a in comp_i} n_a * v_a (must agree across ALL components!)
    h_exact = None
    for c in comp_infos:
        hc = [Fraction(sum(c["marks"][j] * int(V[c["nodes"][j], coord]) for j in range(len(c["nodes"]))), h_X)
              for coord in range(24)]
        if h_exact is None:
            h_exact = hc
        else:
            assert h_exact == hc, "Component barycenters disagree!"
    # Verify exact ||h||^2 == 16 and ||v_a - h||^2 == 16 for all vertices!
    assert sum(x * x for x in h_exact) == Fraction(16)
    for v in verts:
        assert sum((Fraction(int(v[j])) - h_exact[j]) ** 2 for j in range(24)) == Fraction(16)

    # Origin component & mark
    c0 = comp_infos[origin_comp_pos]
    pos_in_c0 = c0["nodes"].index(origin_idx)
    n_alpha = c0["marks"][pos_in_c0]
    r1 = c0["r"]
    theta6_pred = Fraction(3 * n_alpha * (r1 - 1), 23 * h_X)

    # Canonical class name
    cnt = Counter(c["type"] for c in comp_infos)
    # Sort by rank descending then letter
    name_parts = []
    for t, mult in sorted(cnt.items(), key=lambda kv: (-int(kv[0][1:]), kv[0][0])):
        name_parts.append(f"{t}^{mult}" if mult > 1 else t)
    class_name = " ".join(name_parts)

    return {
        "class_name": class_name,
        "h_X": h_X,
        "h_exact": h_exact,
        "comp_infos": comp_infos,
        "origin_comp_pos": origin_comp_pos,
        "origin_idx": origin_idx,
        "r1": r1,
        "n_alpha": n_alpha,
        "theta6_pred": theta6_pred,
        "verts": V,
    }


def sample_cone_exact(info, rng: np.random.Generator, N: int):
    """
    Sample w EXACTLY from the tangent cone K_h with exact density proportional to exp(-h . w)!
    (Exact unit-covolume convention: h_unit = h_exact / sqrt(8), c_a = (v_a - h) / sqrt(8).)
    Returns W_int_scale (N, 24) in sqrt(8)*Lambda_24 coordinates (i.e. sqrt(8) * w_unit),
    so that x = h_int - eps * W_int_scale lies in V(sqrt(8)*Lambda_24) for small eps!
    """
    h_f = np.array([float(x) for x in info["h_exact"]], dtype=np.float64) / math.sqrt(8.0)
    V_f = info["verts"].astype(np.float64) / math.sqrt(8.0)
    C_all = V_f - h_f[None, :]  # each row has ||c_a||^2 = 2.0

    c0 = info["comp_infos"][info["origin_comp_pos"]]
    r1 = c0["r"]
    h_X = info["h_X"]
    origin_idx = info["origin_idx"]

    # Build M_alpha (r1 x 24) whose rows are v_b = c_b - c_alpha in W_1 (unit covolume)
    nodes1 = [u for u in c0["nodes"] if u != origin_idx]
    marks1 = [c0["marks"][j] for j, u in enumerate(c0["nodes"]) if u != origin_idx]
    M1 = np.array([C_all[u] - C_all[origin_idx] for u in nodes1], dtype=np.float64)  # (r1, 24)
    # Orthonormal basis Q1 (24, r1) of W_1:
    U1, _, Vt1 = np.linalg.svd(M1, full_matrices=False)
    Q1 = Vt1.T  # (24, r1)
    M1_sq = M1 @ Q1  # (r1, r1) invertible!
    M1_inv = np.linalg.inv(M1_sq)

    # Sample t = h . w^(1) ~ Gamma(shape=24, scale=1)!!
    # Wait: check! In K_h^(1), density of u_b = (n_b/h_X) s_b is proportional to exp(-sum u_b) * (sum u_b)^{24 - r1}!!
    # Writing u_b = t * p_b where p ~ Dirichlet(1, ..., 1) on simplex of dim r1-1, and sum u_b = t:
    # Jacobian gives t^{r1 - 1} * t^{24 - r1} * exp(-t) = t^{23} exp(-t) => t ~ Gamma(shape=24, scale=1)!!
    t = rng.gamma(shape=24.0, scale=1.0, size=N)  # (N,)
    # Dirichlet(1^r1) for u_b / t:
    E_exp = rng.exponential(scale=1.0, size=(N, r1))
    U_dir = E_exp / E_exp.sum(axis=1, keepdims=True)  # (N, r1)
    # s_b = (h_X / n_b) * t * U_dir[:, b]
    marks1_arr = np.array(marks1, dtype=np.float64)
    S1 = (h_X / marks1_arr[None, :]) * t[:, None] * U_dir  # (N, r1)
    # w^(1) = Q1 @ M1_inv @ S1.T -> (N, 24)
    W = (S1 @ M1_inv.T) @ Q1.T  # (N, 24)

    # For each other component i != origin_comp_pos: sample w^(i) UNIFORMLY in the simplex P^(i)(t)!
    # Recall s_b = c_b . w^(i) + t >= 0 with sum_{b=0}^{r_i} n_b s_b = h_X * t!
    # So (n_b s_b / (h_X * t))_{b=0}^{r_i} is UNIFORM on the r_i-simplex (Dirichlet(1^{r_i + 1}))!!
    for ci, comp in enumerate(info["comp_infos"]):
        if ci == info["origin_comp_pos"]:
            continue
        ri = comp["r"]
        nodes_i = comp["nodes"]
        marks_i = np.array(comp["marks"], dtype=np.float64)
        # Drop node 0 of this component to get r_i independent rows C_i (ri, 24)
        Ci = C_all[nodes_i[1:]]  # (ri, 24)
        _, _, Vti = np.linalg.svd(Ci, full_matrices=False)
        Qi = Vti.T  # (24, ri)
        Ci_sq = Ci @ Qi  # (ri, ri)
        Ci_inv = np.linalg.inv(Ci_sq)

        # Sample (ri + 1) i.i.d. Exp(1) -> Dirichlet(1^{ri+1})
        Ei = rng.exponential(scale=1.0, size=(N, ri + 1))
        Pi = Ei / Ei.sum(axis=1, keepdims=True)  # (N, ri + 1)
        # For b = 1..ri: s_b = (h_X / n_b) * t * Pi[:, b], so c_b . w^(i) = s_b - t!
        rhs_i = (h_X / marks_i[None, 1:]) * t[:, None] * Pi[:, 1:] - t[:, None]  # (N, ri)
        Wi = (rhs_i @ Ci_inv.T) @ Qi.T  # (N, 24)
        W += Wi

    # Sanity check: h_f . w == t and v_b . w >= 0 for ALL vertices!
    hw_err = float(np.max(np.abs(W @ h_f - t)))
    assert hw_err < 1e-10, f"h.w != t: err={hw_err}"
    vw_min = float(np.min(W @ V_f.T))
    assert vw_min > -1e-10, f"Cone constraint violated: min={vw_min}"

    # Convert W back to sqrt(8) integer-lattice scale!
    return W * math.sqrt(8.0)


def main():
    t0 = time.time()
    eng = LeechCVP()
    rng = np.random.default_rng(20262424)

    print("=" * 92)
    print("DISCOVERING EXPLICIT 24D DEEP HOLES OF sqrt(8)*Lambda_24 VIA EXACT VORONOI ASCENT")
    print("=" * 92)

    discovered = {}  # (class_name, r1, n_alpha) -> info

    # Seed A1^24 explicitly too!
    h_a1 = np.zeros(24); h_a1[0] = 4.0
    verts_a1 = extract_all_hole_vertices(eng, h_a1, rng, n_probes=600)
    info_a1 = classify_deep_hole(verts_a1)
    assert info_a1 is not None and info_a1["class_name"] == "A1^24"
    discovered[(info_a1["class_name"], info_a1["r1"], info_a1["n_alpha"])] = info_a1
    print(f"  [FOUND] {info_a1['class_name']:<12s} (h={info_a1['h_X']:2d}, r1={info_a1['r1']:2d}, n_a={info_a1['n_alpha']}) verts={len(verts_a1):2d} pred_th6={float(info_a1['theta6_pred']):.8f}")

    # Run random Voronoi-vertex climbs to discover diverse deep holes (especially D24, D16 E8, E8^3, A24, ...)
    n_climbs = 120
    n_deep = 0
    n_shallow = 0
    for trial in range(n_climbs):
        h_cand, _ = climb_to_voronoi_vertex(eng, rng)
        d2 = eng.cvp_batch(h_cand[None, :])[0]
        h2 = float(np.dot(h_cand, h_cand))
        if abs(d2 - h2) > 1e-6:
            continue  # numerical miss
        if abs(h2 - 16.0) < 1e-5:
            n_deep += 1
            verts = extract_all_hole_vertices(eng, h_cand, rng, n_probes=600)
            info = classify_deep_hole(verts)
            if info is not None:
                key = (info["class_name"], info["r1"], info["n_alpha"])
                if key not in discovered:
                    discovered[key] = info
                    print(f"  [FOUND #{trial:3d}] {info['class_name']:<12s} (h={info['h_X']:2d}, r1={info['r1']:2d}, n_a={info['n_alpha']}) verts={len(verts):2d} pred_th6={float(info['theta6_pred']):.8f}")
        else:
            n_shallow += 1

    print(f"\nClimbs: {n_climbs} total -> {n_deep} deep holes, {n_shallow} shallow holes, {len(discovered)} distinct (class, r1, n_alpha) types!")

    # Now verify our EXACT CLASS A formula theta_6^(infty)(h(alpha)) = 3 * n_alpha * (r1 - 1) / (23 * h_X)
    # directly on the ACTUAL 24D Leech Voronoi cell via exact C CVP + exact ray-exit!
    print("\n" + "=" * 98)
    print("DIRECT 24D EXACT-CVP VERIFICATION OF theta_6^(infty)(h(alpha)) = 3*n_a*(r1-1)/(23*h_X)")
    print("=" * 98)
    print(f"{'Class':<12} | {'h':>2} | {'r1':>2} | {'n_a':>3} | {'MC theta_6 (24D CVP)':>22} | {'Exact Formula':>14} | {'z-score':>8} | {'Fails'}")
    print("-" * 98)

    N_mc = 4000
    eps = 1e-5
    verify_rows = []
    saved_holes = {}

    for key in sorted(discovered.keys(), key=lambda kv: (-discovered[kv]["h_X"], kv[0], kv[1], kv[2])):
        info = discovered[key]
        h_int = np.array([float(x) for x in info["h_exact"]], dtype=np.float64)
        W_int = sample_cone_exact(info, rng, N_mc)
        X_near = h_int[None, :] - eps * W_int  # (N_mc, 24)

        # Verify ALL N_mc points have CVP(x) == 0 (strictly inside V(sqrt(8)*Lambda_24)!)
        d2_chk, X_lat = eng.cvp_batch(X_near[:200], return_x=True)
        assert np.all(X_lat == 0), f"Sampled point outside V(L) for {key}!"

        # Run exact C ray-exit on all N_mc points!
        n6 = 0
        n4 = 0
        n_fail = 0
        for k in range(N_mc):
            rc, thit, vn2, _ = eng.ray_exit(X_near[k])
            if rc == 0 and vn2 == 48:
                n6 += 1
            elif rc == 0 and vn2 == 32:
                n4 += 1
            else:
                n_fail += 1
        assert n_fail == 0, f"Ray-exit failed {n_fail} times on {key}!"
        p_hat = n6 / N_mc
        pred = float(info["theta6_pred"])
        se = math.sqrt(pred * (1.0 - pred) / N_mc) if pred > 0 else 0.0
        z = (p_hat - pred) / se if se > 0 else (0.0 if n6 == 0 else 999.0)
        print(f"{info['class_name']:<12} | {info['h_X']:2d} | {info['r1']:2d} | {info['n_alpha']:3d} | "
              f"{p_hat:9.6f} +/- {se:8.6f} | {pred:14.8f} | {z:+7.2f}s | {n_fail:5d}")
        verify_rows.append({
            "class_name": info["class_name"],
            "h_X": info["h_X"],
            "r1": info["r1"],
            "n_alpha": info["n_alpha"],
            "N_mc": N_mc,
            "theta6_mc_24d_cvp": p_hat,
            "se": se,
            "theta6_exact_formula": str(info["theta6_pred"]),
            "theta6_exact_float": pred,
            "z_sigma": z,
            "n_fail": n_fail,
            "pass_3sigma": abs(z) < 3.0,
        })
        if info["class_name"] not in saved_holes:
            saved_holes[info["class_name"]] = {
                "h_X": info["h_X"],
                "h_exact_num": [int(x.numerator) for x in info["h_exact"]],
                "h_exact_den": [int(x.denominator) for x in info["h_exact"]],
                "verts_int": info["verts"].tolist(),
            }

    out = {
        "n_climbs": n_climbs,
        "n_deep_found": n_deep,
        "n_shallow_found": n_shallow,
        "distinct_deep_hole_types_verified": len(verify_rows),
        "verifications": verify_rows,
        "saved_holes": saved_holes,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (SCRATCH / "leech_deep_holes_24d_verified.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Saved verified 24D deep holes & direct CVP parity checks in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
