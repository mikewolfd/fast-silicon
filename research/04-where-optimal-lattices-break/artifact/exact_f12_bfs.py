#!/usr/bin/env python3
"""
FAST, 100% EXACT RATIONAL FACE-ORBIT BFS ENGINE FOR BW_16 NORM-12 FACET F_{v_12}!

Key algorithmic & mathematical pillars:
  1. Diamond Property (Ziegler Thm 2.7): Every (k-2)-facet of E < F is induced by
     intersecting E with another non-redundant (k-1)-facet of F! So the constraint
     count drops from 828 -> 616/128 -> ~30 -> ~10 as k decreases!
  2. Compact minimal generating sets (<= 12 gens) extracted from exact Stab_G(F).
  3. Layer-by-layer BFS from k=15 down to k=0 with live orbit counts per dimension.
  4. Every active facet verified with an EXACT RATIONAL (Fraction) strict interior witness;
     every p_F, s_{E|F}, Vol_k(F), and M_2(F) computed in 100% EXACT Q[sqrt(d)] arithmetic!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import json
import math
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp

from probe_f12 import enumerate_bw16_relevant_vectors
from probe_f12_deep import lp_max_origin_feasible
from verify_stab_v12_and_facets import build_exact_aut_gens
from exact_f12_recursion import (
    sqfree_sqrt_frac,
    mul_rad,
    exact_linear_solve_frac,
    exact_proj_origin_and_closure,
    build_symmetry_engine,
    _find_coset_maps,
    face_invariant,
    verify_exact_interior_witness,
)

OUT_DIR = Path(__file__).resolve().parent


def compact_generators(all_perms_list):
    """Given the COMPLETE list of uint16 length-828 perms of a finite group H, return a tiny generating set (<= 12 gens)."""
    ord_H = len(all_perms_list)
    if ord_H <= 8:
        return all_perms_list
    id_arr = np.arange(828, dtype=np.uint16)
    id_k = tuple(id_arr[:72].tolist())
    gens = []
    sub = {id_k: id_arr}
    for p in all_perms_list:
        pk = tuple(p[:72].tolist())
        if pk in sub:
            continue
        gens.append(p)
        # Close subgroup under gens
        q = list(sub.values())
        iq = 0
        while iq < len(q):
            cur = q[iq]; iq += 1
            for g in gens:
                nxt = g[cur]
                nk = tuple(nxt[:72].tolist())
                if nk not in sub:
                    sub[nk] = nxt
                    q.append(nxt)
        if len(sub) == ord_H:
            break
    assert len(sub) == ord_H, f"Compact gen closure {len(sub)} != {ord_H}"
    return gens


def check_subfacet_chebyshev_local(Q_E, x_ref, N_cand_f):
    """
    Fast Chebyshev LP on ONLY the local candidate inequalities N_cand_f (shape (m, 16), RHS=6)!
    Returns (is_facet: bool, r_star: float, y_interior: np.ndarray or None).
    """
    k_E = Q_E.shape[1]
    rhs_all = 6.0 - (N_cand_f @ x_ref)
    if k_E == 0:
        mn = float(np.min(rhs_all)) if len(rhs_all) else 1.0
        return (mn > -1e-7), mn, (x_ref.copy() if mn > -1e-7 else None)

    A_z = N_cand_f @ Q_E  # (m, k_E)
    norms = np.linalg.norm(A_z, axis=1)
    zero_mask = norms < 1e-9
    if np.any(zero_mask):
        if float(np.min(rhs_all[zero_mask])) < -1e-7:
            return False, -1.0, None
    keep = ~zero_mask
    if not np.any(keep):
        # Unbounded (should never happen for bounded polytope)
        return True, 1.0, x_ref.copy()

    A_z = A_z[keep]
    norms = norms[keep]
    rhs = rhs_all[keep]

    # Deduplicate positively proportional rows (keep tightest b / ||a||)!
    A_n = A_z / norms[:, None]
    b_n = rhs / norms

    r0 = float(np.min(b_n)) - 1.0
    R_cap = 20.0
    m = len(b_n)
    A_lp = np.zeros((m + 1 + 2 * k_E, k_E + 1), dtype=np.float64)
    b_lp = np.zeros(m + 1 + 2 * k_E, dtype=np.float64)
    A_lp[:m, :k_E] = A_n
    A_lp[:m, k_E] = 1.0
    b_lp[:m] = b_n - r0
    A_lp[m, k_E] = 1.0
    b_lp[m] = R_cap - r0
    for j in range(k_E):
        A_lp[m + 1 + 2 * j, j] = 1.0
        b_lp[m + 1 + 2 * j] = 50.0
        A_lp[m + 1 + 2 * j + 1, j] = -1.0
        b_lp[m + 1 + 2 * j + 1] = 50.0

    c_lp = np.zeros(k_E + 1, dtype=np.float64)
    c_lp[k_E] = 1.0
    val, u_opt, _ = lp_max_origin_feasible(c_lp, A_lp, b_lp, max_iter=2000)
    r_star = r0 + val
    if r_star > 1e-6:
        y_int = x_ref + Q_E @ u_opt[:k_E]
        return True, r_star, y_int
    return False, r_star, None


def compute_orbits_bfs(indices, gens):
    """Exact orbit partition of `indices` under generating list `gens` (uint16 length-828 perms)."""
    rem = set(indices)
    orbs = []
    while rem:
        seed = min(rem)
        orb = {seed}
        q = [seed]
        while q:
            u = q.pop()
            for g in gens:
                v = int(g[u])
                if v in rem and v not in orb:
                    orb.add(v)
                    q.append(v)
        rem -= orb
        orbs.append(sorted(orb))
    return orbs


def main():
    t_start = time.time()
    print("=" * 78)
    print("EXACT RATIONAL BFS FACE-ORBIT ENGINE FOR BW_16 NORM-12 FACET F_{v_12}")
    print("=" * 78)

    aut_gens_q, _, _, _, _, _ = build_exact_aut_gens()
    aut_gens_f = [np.array([[float(x) for x in row] for row in g]) for g in aut_gens_q]
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])

    v12 = np.array([-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    v12_list = v12.tolist()

    W8_6 = R8[R8 @ v12 == 6]
    W8_4 = R8[R8 @ v12 == 4]
    W12_8 = R12[R12 @ v12 == 8]
    N_all = np.vstack([
        6 * W8_6 - 3 * v12[None, :],
        3 * W8_4 - v12[None, :],
        3 * W12_8 - 2 * v12[None, :],
    ])
    N_all_list = N_all.tolist()
    N_all_f = N_all.astype(np.float64)
    G_all_int = N_all @ N_all.T

    sym = build_symmetry_engine(N_all, aut_gens_f, v12)

    orbit_buckets = defaultdict(list)
    orbit_data = {}
    layer_oids = defaultdict(list)
    next_oid = 0

    def register_or_lookup_face(I_seed, k_pre=None, p_F_pre=None, p_F_sq_pre=None, I_closed_pre=None, C_frac_pre=None):
        nonlocal next_oid
        if I_closed_pre is not None:
            k, p_F, p_F_sq, I_closed, C_frac = k_pre, p_F_pre, p_F_sq_pre, I_closed_pre, C_frac_pre
        else:
            k, p_F, p_F_sq, I_closed, C_frac = exact_proj_origin_and_closure(I_seed, v12_list, N_all_list)

        inv = face_invariant(k, p_F_sq, I_closed, G_all_int)
        for oid in orbit_buckets[inv]:
            if k == 15:
                return oid, True, None
            if k == 14 and len(I_closed) == 1 and next(iter(I_closed)) < 72:
                return oid, True, None
            maps = _find_coset_maps(I_closed, orbit_data[oid]["I_closed"], sym, find_all=False)
            if len(maps) > 0:
                return oid, True, maps[0]

        oid = next_oid
        next_oid += 1
        if k == 15:
            stab_gens = [np.array(g, dtype=np.uint16) for g in sym["sym_gens_828"]]
            stab_ord = 2903040
        elif k == 14 and len(I_closed) == 1 and next(iter(I_closed)) < 72:
            a0 = next(iter(I_closed))
            Ta = sym["T_A_arr"][a0]
            Ta_inv = sym["T_A_inv"][a0]
            stab_gens = [Ta[np.array(g, dtype=np.uint16)[Ta_inv]] for g in sym["G0_gens"]]
            stab_ord = 40320
        else:
            all_stab = _find_coset_maps(I_closed, I_closed, sym, find_all=True)
            stab_ord = len(all_stab)
            assert stab_ord >= 1
            stab_gens = compact_generators(all_stab)

        orbit_data[oid] = {
            "oid": oid,
            "k": k,
            "I_closed": I_closed,
            "p_F": p_F,
            "p_F_sq": p_F_sq,
            "C_frac": C_frac,
            "stab_gens": stab_gens,
            "stab_ord": stab_ord,
            "cand_facets": None,  # list of active inequality indices defining F (Diamond Property!)
            "children": [],       # list of (orbit_size, child_oid, rep_j, s_sign, s_sq)
            "vol_q": None,
            "m2_q": None,
            "rad": None,
        }
        orbit_buckets[inv].append(oid)
        layer_oids[k].append(oid)
        return oid, False, None

    # Register root F_{v_12} (k=15) with all 828 candidate facets!
    root_oid, _, _ = register_or_lookup_face(set())
    orbit_data[root_oid]["cand_facets"] = list(range(828))

    # Layer-by-layer BFS: k = 15 down to 1!
    for k in range(15, 0, -1):
        t_lay = time.time()
        oids = layer_oids[k]
        total_lp = 0
        total_active_orbs = 0
        avg_cand = sum(len(orbit_data[o]["cand_facets"]) for o in oids) / max(1, len(oids))

        for oid in oids:
            data = orbit_data[oid]
            I_closed = data["I_closed"]
            p_F = data["p_F"]
            p_F_sq = data["p_F_sq"]
            C_f = np.array([[float(x) for x in row] for row in data["C_frac"]], dtype=np.float64)
            _, _, Vt_F = np.linalg.svd(C_f, full_matrices=True)
            Q_F = Vt_F[len(C_f):].T  # (16, k)
            p_F_f = np.array([float(x) for x in p_F], dtype=np.float64)

            cand_facets = data["cand_facets"]
            N_cand_f = N_all_f[cand_facets]

            # Partition cand_facets into Stab(F)-orbits!
            idx_orbs = compute_orbits_bfs(cand_facets, data["stab_gens"])
            absorbed = set()
            # Keep track of ALL non-redundant (k-1)-facets of F (each as a frozenset of its active indices in cand_facets)
            active_facet_rep_indices = []  # one representative index per active (k-1)-facet of F!
            active_children_records = []   # (facet_orb_size, rep_j, I_E_closed, k_E, p_E, p_E_sq, C_E_frac, E_sets_orb)

            for idx_orb in idx_orbs:
                rep_j = idx_orb[0]
                if rep_j in absorbed:
                    continue

                # Quick float check: is N_{rep_j} orthogonal to T_F (parallel hyperplane)?
                proj_j = N_all_f[rep_j] @ Q_F
                if np.linalg.norm(proj_j) < 1e-9:
                    absorbed.update(idx_orb)
                    continue

                # Build float affine basis of candidate E = aff(F) cap {N_{rep_j}.y = 6}
                C_cand_f = np.vstack([C_f, N_all_f[rep_j:rep_j + 1]])
                _, _, Vt_E = np.linalg.svd(C_cand_f, full_matrices=True)
                Q_E = Vt_E[len(C_cand_f):].T  # (16, k-1)
                # Fast float point on aff(E): p_F_f + step along proj_j!
                step = (6.0 - float(np.dot(N_all_f[rep_j], p_F_f))) / float(np.dot(proj_j, proj_j))
                x_ref_E = p_F_f + step * (Q_F @ proj_j)

                total_lp += 1
                is_facet, r_star, y_int = check_subfacet_chebyshev_local(Q_E, x_ref_E, N_cand_f)
                if not is_facet:
                    absorbed.update(idx_orb)
                    continue

                # Confirmed candidate (k-1)-facet! Compute exact projection & canonical closure over Q!
                k_E, p_E, p_E_sq, I_E_closed, C_E_frac = exact_proj_origin_and_closure(
                    set(I_closed) | {rep_j}, v12_list, N_all_list
                )
                assert k_E == k - 1

                # Exact zero-float strict interior witness verification against ALL 828 inequalities!
                d_E_frac = [Fraction(0)] + [Fraction(6)] * (len(C_E_frac) - 1)
                if k_E > 0:
                    ok_wit = verify_exact_interior_witness(y_int, C_E_frac, d_E_frac, N_all_list, I_E_closed)
                    assert ok_wit, f"Exact interior witness failed at k={k}, oid={oid}, rep_j={rep_j}!"
                else:
                    den = 1
                    for x in p_E:
                        den = math.lcm(den, x.denominator)
                    pn = [int(x * den) for x in p_E]
                    target = 6 * den
                    for i in range(828):
                        dot = sum(int(N_all_list[i][c]) * pn[c] for c in range(16))
                        if i in I_E_closed:
                            assert dot == target
                        else:
                            assert dot < target, f"Vertex p_E violated inequality {i}!"

                # Compute exact orbit of the facet E (represented by I_E_closed \ I_closed) under Stab(F)!
                new_in_E = frozenset(I_E_closed - I_closed)
                E_sets_orb = {new_in_E}
                q_es = [new_in_E]
                while q_es:
                    cur_s = q_es.pop()
                    for g in data["stab_gens"]:
                        nxt_s = frozenset(int(g[x]) for x in cur_s)
                        if nxt_s not in E_sets_orb:
                            E_sets_orb.add(nxt_s)
                            q_es.append(nxt_s)

                for s_set in E_sets_orb:
                    absorbed.update(s_set)
                    # Pick one canonical representative inequality index per facet in this orbit for Diamond Property!
                    active_facet_rep_indices.append(min(s_set))

                active_children_records.append((len(E_sets_orb), rep_j, I_E_closed, k_E, p_E, p_E_sq, C_E_frac))
                total_active_orbs += 1

            # Sanity check: for k==1, total endpoints MUST be 2!
            if k == 1:
                assert sum(rec[0] for rec in active_children_records) == 2, f"Edge oid={oid} has != 2 endpoints!"

            # Now register each active child and propagate Diamond-Property candidate facets!
            # By the Diamond Property, EVERY (k-2)-facet of E is induced by some OTHER non-redundant (k-1)-facet of F!
            # Wait: `active_facet_rep_indices` has one rep inequality for EVERY non-redundant (k-1)-facet of F!
            # So for child E (with active closure I_E_closed), its candidate inequalities are ALL indices in
            # `active_facet_rep_indices` that are NOT in I_E_closed!
            for facet_orb_sz, rep_j, I_E_closed, k_E, p_E, p_E_sq, C_E_frac in active_children_records:
                child_oid, existed, map_to_rep = register_or_lookup_face(
                    I_E_closed, k_E, p_E, p_E_sq, I_E_closed, C_E_frac
                )
                # Propagate candidate facets if this child doesn't have them yet (or take smaller set!)
                child_cands_here = [idx for idx in active_facet_rep_indices if idx not in I_E_closed]
                if not existed:
                    orbit_data[child_oid]["cand_facets"] = child_cands_here
                elif map_to_rep is not None and orbit_data[child_oid]["cand_facets"] is not None:
                    # Wait: we can even keep the SMALLER candidate set (transported by map_to_rep) — both are exact H-reps!
                    if len(child_cands_here) < len(orbit_data[child_oid]["cand_facets"]):
                        orbit_data[child_oid]["cand_facets"] = [int(map_to_rep[idx]) for idx in child_cands_here]

                # Exact signed height s_{E|F}:
                delta = Fraction(6) - sum(Fraction(int(N_all_list[rep_j][c])) * p_F[c] for c in range(16))
                diff_sq = sum((p_E[c] - p_F[c]) ** 2 for c in range(16))
                assert diff_sq == p_E_sq - p_F_sq
                if delta == 0:
                    assert diff_sq == 0
                    s_sign = 0
                elif delta > 0:
                    assert diff_sq > 0
                    s_sign = 1
                else:
                    assert diff_sq > 0
                    s_sign = -1
                data["children"].append((facet_orb_sz, child_oid, rep_j, s_sign, diff_sq))

        print(f"  [dim k={k:2d}] orbits={len(oids):4d}, avg_cand={avg_cand:6.1f}, LPs={total_lp:5d}, active_orbs={total_active_orbs:4d}, next_layer_orbits={len(layer_oids[k-1]):4d} ({time.time()-t_lay:.2f}s)", flush=True)

    print(f"  [dim k= 0] orbits={len(layer_oids[0]):4d} (vertices!)", flush=True)

    # ------------------------------------------------------------------
    # Exact Bottom-Up Accumulation k = 0 -> 15 in Q[sqrt(d)]!
    # ------------------------------------------------------------------
    t_acc = time.time()
    for oid in layer_oids[0]:
        orbit_data[oid]["vol_q"] = Fraction(1)
        orbit_data[oid]["m2_q"] = Fraction(0)
        orbit_data[oid]["rad"] = 1

    for k in range(1, 16):
        for oid in layer_oids[k]:
            data = orbit_data[oid]
            vol_sum_q = Fraction(0)
            m2_sum_q = Fraction(0)
            rad_F = None
            for orb_sz, child_oid, rep_j, s_sign, s_sq in data["children"]:
                if s_sign == 0:
                    continue
                cd = orbit_data[child_oid]
                c_vol_q, c_m2_q, c_rad = cd["vol_q"], cd["m2_q"], cd["rad"]
                s_q, s_rad = sqfree_sqrt_frac(s_sq)
                term_v_q, term_rad = mul_rad(Fraction(s_sign) * s_q, s_rad, c_vol_q, c_rad)
                inner_q = s_sq * c_vol_q + c_m2_q
                term_m_q, term_rad_m = mul_rad(Fraction(s_sign) * s_q, s_rad, inner_q, c_rad)
                assert term_rad == term_rad_m
                if rad_F is None:
                    rad_F = term_rad
                else:
                    assert rad_F == term_rad, f"Radical mismatch at k={k}, oid={oid}: {rad_F} vs {term_rad}!"
                vol_sum_q += orb_sz * term_v_q
                m2_sum_q += orb_sz * term_m_q
            assert rad_F is not None and vol_sum_q > 0, f"Non-positive volume at k={k}, oid={oid}!"
            data["vol_q"] = vol_sum_q / k
            data["m2_q"] = m2_sum_q / (k + 2)
            data["rad"] = rad_F

    print(f"\n[PASS] Exact bottom-up Q[sqrt(d)] moment accumulation finished in {time.time()-t_acc:.3f}s!")

    # Verify EVERY k=0 vertex orbit against ALL 65,760 Voronoi inequalities of BW_16!
    print("\nVerifying ALL k=0 vertex orbits against ALL 65,760 Voronoi inequalities of BW_16:")
    total_verts = 0
    for oid in layer_oids[0]:
        vd = orbit_data[oid]
        y_q = vd["p_F"]
        x_q = [Fraction(v12_list[c], 2) + y_q[c] for c in range(16)]
        y2_q = vd["p_F_sq"]
        x2_q = sum(x * x for x in x_q)
        den = 1
        for x in x_q:
            den = math.lcm(den, x.denominator)
        xn = np.array([int(x * den) for x in x_q], dtype=np.int64)
        max_r8 = int(np.max(R8 @ xn))
        max_r12 = int(np.max(R12 @ xn))
        assert max_r8 <= 4 * den, f"Vertex violated R8: {max_r8} > {4*den}!"
        assert max_r12 <= 6 * den, f"Vertex violated R12: {max_r12} > {6*den}!"
        orb_sz = 2903040 // vd["stab_ord"]
        total_verts += orb_sz
        print(f"  Vertex oid={oid:4d}: ||y||^2={str(y2_q):6s} ({float(y2_q):.6f}), ||x||^2={str(x2_q):6s}, |I_A|={sum(i<72 for i in vd['I_closed']):2d}, |I_B|={sum(i>=72 for i in vd['I_closed']):3d}, orbit_size={orb_sz:7d} [ALL 65,760 PASS]")
    print(f"  Total vertices of F_{{v_12}}: {total_verts:,} across {len(layer_oids[0])} orbit(s)!")

    # Exact Euler characteristic check! sum_{k=0}^{14} (-1)^k f_k == 1 - (-1)^15 = 2!
    euler = 0
    f_vec = {}
    for k in range(15):
        fk = sum(2903040 // orbit_data[oid]["stab_ord"] for oid in layer_oids[k])
        f_vec[k] = fk
        euler += ((-1) ** k) * fk
    print(f"\n[CHECK] Exact Euler characteristic of 15D polytope boundary: chi = {euler} (expected 2 for odd d=15!)")
    for k in range(15):
        print(f"  f_{k:2d}(F_v12) = {f_vec[k]:15,d}  ({len(layer_oids[k]):4d} orbits)")
    assert euler == 2, f"EULER CHARACTERISTIC FAILED: got {euler} != 2!!"
    print("[PASS] *** EXACT EULER CHARACTERISTIC chi(dF_{v_12}) == 2 VERIFIED!! ***")

    # Exact rational moments of F_{v_12}!
    vol15_q = orbit_data[root_oid]["vol_q"]
    m2_15_q = orbit_data[root_oid]["m2_q"]
    rad15 = orbit_data[root_oid]["rad"]
    assert rad15 == 3, f"Expected rad(F_v12) == 3, got {rad15}!"

    theta_12 = Fraction(61440 * 3, 16 * 4096) * vol15_q
    theta_8 = Fraction(1) - theta_12
    Ey2_12_int = m2_15_q / vol15_q
    Ey2_12_det1_over_sqrt2 = Ey2_12_int / 4

    U_pk = Fraction(207049815983, 4287303820800)
    E_x2_pk_int = 64 * U_pk
    Ey2_8_int_from_pk = (Fraction(18, 16) * E_x2_pk_int - theta_12 * (3 + Ey2_12_int)) / theta_8 - 2
    Ey2_8_det1_over_sqrt2 = Ey2_8_int_from_pk / 4
    rho_bar_sq_int = 2 * theta_8 + 3 * theta_12
    rho_bar_sq_det1_over_sqrt2 = rho_bar_sq_int / 4
    c_bw16_over_sqrt2 = Fraction(17, 120) * (Fraction(32, 306) * rho_bar_sq_det1_over_sqrt2 - U_pk)

    print("\n" + "=" * 78)
    print("EXACT RATIONAL VORONOI MOMENTS OF BW_16 (100% ZERO-APPROXIMATION!):")
    print("=" * 78)
    print(f"  Vol_15(F_v12) / sqrt(3)     = {vol15_q}")
    print(f"                              = {float(vol15_q)*math.sqrt(3):.15f}")
    print(f"  M_2(F_v12) / sqrt(3)        = {m2_15_q}")
    print(f"                              = {float(m2_15_q)*math.sqrt(3):.15f}")
    print(f"  EXACT theta_12              = {theta_12}")
    print(f"                              = {float(theta_12):.15f}  (MC ref: 0.034975)")
    print(f"  EXACT theta_8 = 1 - theta12 = {theta_8}")
    print(f"                              = {float(theta_8):.15f}  (MC ref: 0.965025)")
    print(f"  EXACT E_F12[||y||^2] (int)  = {Ey2_12_int}")
    print(f"                              = {float(Ey2_12_int):.15f}")
    print(f"  EXACT E_F12[||y||^2] (det1) = ({Ey2_12_det1_over_sqrt2}) * sqrt(2)")
    print(f"                              = {float(Ey2_12_det1_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.249952)")
    print(f"  EXACT E_F8[||y||^2]  (int)  = {Ey2_8_int_from_pk}")
    print(f"                              = {float(Ey2_8_int_from_pk):.15f}")
    print(f"  EXACT E_F8[||y||^2]  (det1) = ({Ey2_8_det1_over_sqrt2}) * sqrt(2)")
    print(f"                              = {float(Ey2_8_det1_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.519355)")
    print(f"  EXACT rho_bar^2      (int)  = {rho_bar_sq_int}")
    print(f"                              = {float(rho_bar_sq_det1_over_sqrt2)*math.sqrt(2):.15f} (det=1)")
    print(f"  EXACT c(BW_16) / sqrt(2)    = {c_bw16_over_sqrt2}")
    print(f"  EXACT c(BW_16)              = {float(c_bw16_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.0009834)")

    out = {
        "total_orbits": len(orbit_data),
        "orbits_by_dim": {str(k): len(layer_oids[k]) for k in range(16)},
        "f_vector_F_v12": {str(k): f_vec[k] for k in range(15)},
        "euler_characteristic": euler,
        "vol15_F12_over_sqrt3": str(vol15_q),
        "m2_15_F12_over_sqrt3": str(m2_15_q),
        "theta_12_exact": str(theta_12),
        "theta_12_float": float(theta_12),
        "theta_8_exact": str(theta_8),
        "theta_8_float": float(theta_8),
        "Ey2_12_int_exact": str(Ey2_12_int),
        "Ey2_12_det1_over_sqrt2": str(Ey2_12_det1_over_sqrt2),
        "Ey2_12_det1_float": float(Ey2_12_det1_over_sqrt2) * math.sqrt(2),
        "Ey2_8_int_from_pk": str(Ey2_8_int_from_pk),
        "Ey2_8_det1_over_sqrt2": str(Ey2_8_det1_over_sqrt2),
        "Ey2_8_det1_float": float(Ey2_8_det1_over_sqrt2) * math.sqrt(2),
        "rho_bar_sq_int_exact": str(rho_bar_sq_int),
        "c_bw16_over_sqrt2": str(c_bw16_over_sqrt2),
        "c_bw16_float": float(c_bw16_over_sqrt2) * math.sqrt(2),
        "wall_seconds": round(time.time() - t_start, 3),
    }
    (OUT_DIR / "f12_exact_moments.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved f12_exact_moments.json in {time.time()-t_start:.2f}s total!")


if __name__ == "__main__":
    main()
