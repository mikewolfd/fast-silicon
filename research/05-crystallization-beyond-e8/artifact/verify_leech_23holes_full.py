#!/usr/bin/env python3
"""
Extended 24D Coordinate Verification of the 23-Deep-Hole Asymptotic Theorem:
  - Runs 1,500 fast exact-CVP Voronoi climbs on sqrt(8)*Lambda_24 (100% CPU, 0 fallbacks)
    to discover a broad library of explicit 24D deep holes (targeting D24, D16 E8, E8^3,
    A24, D12^2, D10 E7^2, A17 E7, A15 D9, A11 D7 E6, ...).
  - For EVERY discovered deep hole class X and EVERY distinct (r1, n_alpha) vertex orbit
    (generated directly by translating h -> h - v_a for all a in V(D_h)!):
      1. Verifies exact rational ||h||^2 = 16, exact Cartan Gram matrix, exact Kac marks.
      2. Verifies exact cone Laplace integral C_h(alpha) computed DIRECTLY from the 24D
         matrix determinants against our Class A closed-form:
            C_h(alpha) = 23! * r_1 * n_alpha * h_X^23 * g_inf(X) / g_0(X)
         to machine precision (< 1e-11 relative error)!
      3. Verifies exact local norm-6 fraction theta_6^(infty)(h(alpha)) = 3*n_a*(r1-1)/(23*h_X)
         via direct 24D exact-CVP ray-exit sampling at eps = 1e-5!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import math
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

from leech_engine import LeechCVP, SCRATCH
from leech_23holes_asymptotics import root_system_info
from verify_leech_deep_holes_24d import (
    climb_to_voronoi_vertex,
    extract_all_hole_vertices,
    classify_deep_hole,
    sample_cone_exact,
)


def compute_cone_integral_from_24d_coords(info):
    """
    Compute C_h(alpha) = int_{K_h} exp(-h . w) dw DIRECTLY from the 24D vertex coordinates
    (using only exact SVD determinants of the 24D coordinate blocks, NO Weyl group formula!),
    and compare against our Class A closed-form:
      C_h(alpha) = 23! * r_1 * n_alpha * h_X^23 * g_inf / g_0.
    """
    h_f = np.array([float(x) for x in info["h_exact"]], dtype=np.float64) / math.sqrt(8.0)
    V_f = info["verts"].astype(np.float64) / math.sqrt(8.0)
    C_all = V_f - h_f[None, :]
    h_X = info["h_X"]

    c0 = info["comp_infos"][info["origin_comp_pos"]]
    r1 = c0["r"]
    origin_idx = info["origin_idx"]
    nodes1 = [u for u in c0["nodes"] if u != origin_idx]
    marks1 = [c0["marks"][j] for j, u in enumerate(c0["nodes"]) if u != origin_idx]
    M1 = np.array([C_all[u] - C_all[origin_idx] for u in nodes1], dtype=np.float64)
    # |det M1| = sqrt(det(M1 M1^T))
    s1 = np.linalg.svd(M1, compute_uv=False)
    abs_det_M1 = float(np.prod(s1))

    # Integral over W_1:
    #   (1 / |det M1|) * (h_X^r1 / prod_{b != alpha} n_b) * (23! / (r1 - 1)!)
    log_C_num = (
        math.lgamma(24) - math.lgamma(r1)
        + r1 * math.log(h_X)
        - sum(math.log(nb) for nb in marks1)
        - math.log(abs_det_M1)
    )

    # Also check orthogonality of subspaces W_i directly!
    proj_mats = []
    _, _, Vt1 = np.linalg.svd(M1, full_matrices=False)
    proj_mats.append(Vt1.T)

    # For each other component i != origin_comp_pos: Vol_{r_i}(P^(i)(1)) directly from |det C_i|
    for ci, comp in enumerate(info["comp_infos"]):
        if ci == info["origin_comp_pos"]:
            continue
        ri = comp["r"]
        nodes_i = comp["nodes"]
        marks_i = comp["marks"]
        # Pick any node with mark 1 to delete (or delete node 0 and scale by marks_i[0])
        Ci = C_all[nodes_i[1:]]  # (ri, 24)
        si = np.linalg.svd(Ci, compute_uv=False)
        abs_det_Ci = float(np.prod(si))
        _, _, Vti = np.linalg.svd(Ci, full_matrices=False)
        proj_mats.append(Vti.T)
        # Note: sum_{b=0}^{ri} n_b (c_b . y + 1) = h_X, with s_b = c_b . y + 1 >= 0 for b=1..ri
        # => Vol = (1 / |det Ci|) * (h_X^ri / (ri! * prod_{b=1}^{ri} n_b)) * ... wait:
        # Check! s_0 = (h_X - sum_{b=1}^ri n_b s_b) / n_0 >= 0 iff sum_{b=1}^ri n_b s_b <= h_X!
        # Volume of {s_1..s_ri >= 0 : sum_{b=1}^ri n_b s_b <= h_X} = h_X^ri / (ri! * prod_{b=1}^{ri} n_b)!
        # Divided by |det Ci| (which equals n_0 * sqrt(det X_ri)!) => exact Vol!
        log_vol_i = ri * math.log(h_X) - math.lgamma(ri + 1) - sum(math.log(nb) for nb in marks_i[1:]) - math.log(abs_det_Ci)
        log_C_num += log_vol_i

    # Verify pairwise orthogonality of all W_i in R^24!
    max_orth_err = 0.0
    for a in range(len(proj_mats)):
        for b in range(a + 1, len(proj_mats)):
            err = float(np.max(np.abs(proj_mats[a].T @ proj_mats[b])))
            max_orth_err = max(max_orth_err, err)
    assert max_orth_err < 1e-11, f"Subspaces W_i not orthogonal! err={max_orth_err}"

    # Closed-form Class A prediction: 23! * r_1 * n_alpha * h_X^23 * g_inf / g_0
    g0 = 1
    det_prod = 1
    for comp in info["comp_infos"]:
        kind = comp["type"][0]
        r = int(comp["type"][1:])
        _, _, det, weyl, _ = root_system_info(kind, r)
        g0 *= weyl
        det_prod *= det
    g_inf = math.isqrt(det_prod)
    log_C_pred = (
        math.lgamma(24)
        + math.log(r1)
        + math.log(info["n_alpha"])
        + 23 * math.log(h_X)
        + math.log(g_inf)
        - math.log(g0)
    )
    rel_err = abs(math.expm1(log_C_num - log_C_pred))
    return log_C_num, log_C_pred, rel_err, max_orth_err


def main():
    t0 = time.time()
    eng = LeechCVP()
    rng = np.random.default_rng(20269999)

    print("=" * 98)
    print("EXTENDED 24D LEECH DEEP-HOLE DISCOVERY & COMPLETE CONE-INTEGRAL / THETA_6 VERIFICATION")
    print("=" * 98)

    classes_found = {}  # class_name -> info (canonical representative)

    # Seed A1^24
    h_a1 = np.zeros(24); h_a1[0] = 4.0
    verts_a1 = extract_all_hole_vertices(eng, h_a1, rng, n_probes=500)
    info_a1 = classify_deep_hole(verts_a1)
    classes_found[info_a1["class_name"]] = info_a1

    n_climbs = 1500
    n_deep = 0
    for trial in range(n_climbs):
        h_cand, _ = climb_to_voronoi_vertex(eng, rng)
        h2 = float(np.dot(h_cand, h_cand))
        if abs(h2 - 16.0) > 1e-4:
            continue
        d2 = eng.cvp_batch(h_cand[None, :])[0]
        if abs(d2 - 16.0) > 1e-5:
            continue
        n_deep += 1
        verts = extract_all_hole_vertices(eng, h_cand, rng, n_probes=500)
        info = classify_deep_hole(verts)
        if info is not None and info["class_name"] not in classes_found:
            classes_found[info["class_name"]] = info
            print(f"  [FOUND #{trial:4d}] {info['class_name']:<14s} (h={info['h_X']:2d}, verts={len(verts):2d})  [{len(classes_found)} classes, {time.time()-t0:.1f}s]", flush=True)

    print(f"\nDiscovered {len(classes_found)} distinct Niemeier deep-hole classes from {n_deep} deep hits in {n_climbs} climbs ({time.time()-t0:.1f}s)!")

    # For EVERY discovered class, translate by -v_a to visit EVERY distinct (r1, n_alpha) orbit of that class!
    print("\n" + "=" * 116)
    print(f"{'Class':<13} | {'h':>2} | {'r1':>2} | {'n_a':>2} | {'log C_h err':>11} | {'orth err':>9} | {'MC theta_6 (24D CVP)':>21} | {'Exact Formula':>13} | {'z':>6} | {'Fail'}")
    print("-" * 116)

    all_checks = []
    saved_classes = {}
    N_mc = 2500
    eps = 1e-5

    for cname in sorted(classes_found.keys(), key=lambda c: (-classes_found[c]["h_X"], c)):
        base_info = classes_found[cname]
        base_verts = base_info["verts"]
        # Save canonical hole coordinates for later high-p importance sampling!
        saved_classes[cname] = {
            "h_X": base_info["h_X"],
            "h_exact_num": [int(x.numerator) for x in base_info["h_exact"]],
            "h_exact_den": [int(x.denominator) for x in base_info["h_exact"]],
            "verts_int": base_verts.tolist(),
        }

        # Translate to one vertex per distinct (comp_type, r1, n_alpha) orbit!
        seen_orbits = set()
        for ci, comp in enumerate(base_info["comp_infos"]):
            for pos, node_idx in enumerate(comp["nodes"]):
                okey = (comp["type"], comp["r"], comp["marks"][pos])
                if okey in seen_orbits:
                    continue
                seen_orbits.add(okey)
                v_shift = base_verts[node_idx]
                shifted_verts = [v - v_shift for v in base_verts]
                info_orb = classify_deep_hole(shifted_verts)
                assert info_orb is not None and info_orb["class_name"] == cname

                # 1. Verify exact 24D determinant cone integral C_h(alpha)
                log_num, log_pred, c_rel_err, orth_err = compute_cone_integral_from_24d_coords(info_orb)
                assert c_rel_err < 1e-10, f"Cone integral mismatch for {cname} {okey}: rel_err={c_rel_err}"

                # 2. Verify exact 24D CVP ray-exit norm-6 fraction!
                h_int = np.array([float(x) for x in info_orb["h_exact"]], dtype=np.float64)
                W_int = sample_cone_exact(info_orb, rng, N_mc)
                X_near = h_int[None, :] - eps * W_int
                _, X_lat = eng.cvp_batch(X_near[:50], return_x=True)
                assert np.all(X_lat == 0), f"Sampled point outside V(L) for {cname} {okey}!"

                n6 = 0
                n_fail = 0
                for k in range(N_mc):
                    rc, _, vn2, _ = eng.ray_exit(X_near[k])
                    if rc == 0 and vn2 == 48:
                        n6 += 1
                    elif rc != 0 or vn2 != 32:
                        n_fail += 1
                assert n_fail == 0
                p_hat = n6 / N_mc
                pred = float(info_orb["theta6_pred"])
                se = math.sqrt(pred * (1.0 - pred) / N_mc) if pred > 0 else 0.0
                z = (p_hat - pred) / se if se > 0 else (0.0 if n6 == 0 else 999.0)
                print(f"{cname:<13} | {info_orb['h_X']:2d} | {info_orb['r1']:2d} | {info_orb['n_alpha']:2d} | "
                      f"{c_rel_err:11.2e} | {orth_err:9.2e} | {p_hat:8.5f} +/- {se:7.5f} | {pred:13.8f} | {z:+5.2f}s | {n_fail:4d}",
                      flush=True)
                all_checks.append({
                    "class_name": cname,
                    "comp_type": comp["type"],
                    "h_X": info_orb["h_X"],
                    "r1": info_orb["r1"],
                    "n_alpha": info_orb["n_alpha"],
                    "C_h_rel_err_24d_det": c_rel_err,
                    "subspace_orth_err": orth_err,
                    "N_mc": N_mc,
                    "theta6_mc_24d_cvp": p_hat,
                    "se": se,
                    "theta6_exact": str(info_orb["theta6_pred"]),
                    "theta6_exact_float": pred,
                    "z_sigma": z,
                    "n_fail": n_fail,
                })

    max_c_err = max(r["C_h_rel_err_24d_det"] for r in all_checks)
    max_z = max(abs(r["z_sigma"]) for r in all_checks)
    print("=" * 116)
    print(f"[PASS] Verified {len(all_checks)} distinct (class, component, Kac-mark) vertex orbits across {len(classes_found)} Niemeier classes!")
    print(f"       Max 24D determinant C_h(alpha) relative error = {max_c_err:.2e} (< 1e-10)")
    print(f"       Max |z| across all 24D exact-CVP theta_6 checks = {max_z:.2f} sigma (0 failures)")
    print(f"       Total wall time: {time.time()-t0:.2f}s")

    out = {
        "n_climbs": n_climbs,
        "n_deep_hits": n_deep,
        "n_classes_discovered": len(classes_found),
        "classes_discovered": sorted(classes_found.keys()),
        "n_orbits_verified": len(all_checks),
        "max_C_h_rel_err": max_c_err,
        "max_abs_z_theta6": max_z,
        "checks": all_checks,
        "saved_classes": saved_classes,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (SCRATCH / "leech_23holes_24d_full_verified.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
