#!/usr/bin/env python3
r"""
Part 3B (Class C): Comprehensive Adversarial 24D Exterior Global Sweep of
M_{Lambda_24}(k) across V(Lambda_24^*) \ {0} (ALL 16,969,680 Voronoi facets EXACT!).

Evaluates:
  1. ALL 3 exact 2-torsion Co_0-orbits (100% of all 16,777,215 nonzero 2-torsion cosets):
       (1/2) v_4 (98,280), (1/2) v_6 (8,386,560), (1/2) v_8 = A_1^24 deep holes (8,292,375).
  2. Exact Niemeier Deep Holes (d^2 == 2.000000 unim) across all discovered Coxeter orders
     h (via explicit constructions + 1,000 exact-CVP Voronoi vertex ascents) AND Shallow Holes!
  3. 3/4/5/6-torsion vectors & high-symmetry Golay/coordinate/shell rays.
  4. 2,000 uniform random Brillouin-zone points reduced via exact C CVP.
  5. 60 multi-start Adversarial Hellmann-Feynman Gradient-Descent trajectories minimizing
     BOTH lambda_min(M(k)) (exterior ||k|| >= 1.15) AND lambda_min(M(k)) / ||k_BZ||^2,
     followed by EXACT full R_4 + R_6 Hellmann-Feynman polishing on the top 12 minima!
  6. Zero-MC Polytope Stress Test: checks lambda_min(M(k)) across ALL 8 extreme vertices
     of Paper #4's zero-MC polytope (theta_6 in [0, 1]) at all top adversarial minima!
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import ctypes
import json
import math
import time
from collections import Counter
from pathlib import Path
import numpy as np

from leech_golay_fast import build_g24_tables
from measure_facets_and_oracle import load_leech_cvp, build_leech_hnf_basis
from certify_leech_ball_11design_50dps import exact_zero_mc_polytope_vertices, weights_frac

OUT_DIR = Path(__file__).resolve().parent
SQRT8 = math.sqrt(8.0)
TWO_PI_OVER_SQRT8 = 2.0 * math.pi / SQRT8
I24 = np.eye(24, dtype=np.float64)


class FastCBlochEngine:
    def __init__(self, cws):
        self.lib = ctypes.CDLL(str(OUT_DIR / "libleech_bloch.dylib"))
        self.lib.bloch_init.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        self.lib.bloch_eval_shells_int.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.bloch_eval_r4_mat_int.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.bloch_grad_uMu_theta.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        cws_arr = np.array(cws, dtype=np.uint32)
        self.lib.bloch_init(cws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))

    def eval_shells_unim(self, k_unim):
        th = np.ascontiguousarray(TWO_PI_OVER_SQRT8 * k_unim, dtype=np.float64)
        s04 = ctypes.c_double(); s06 = ctypes.c_double()
        S24 = np.empty((24, 24), dtype=np.float64)
        S26 = np.empty((24, 24), dtype=np.float64)
        self.lib.bloch_eval_shells_int(
            th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(s04), S24.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(s06), S26.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return s04.value, S24, s06.value, S26

    @staticmethod
    def assemble_M(s04, S24, s06, S26, cvv4, cI4, cvv6, cI6):
        w4 = 0.5 * (196560.0 - s04)
        w6 = 0.5 * (16773120.0 - s06)
        M = (
            cvv4 * (16380.0 * I24 - 0.0625 * S24)
            + cvv6 * (2096640.0 * I24 - 0.0625 * S26)
            - (cI4 * w4 + cI6 * w6) * I24
        )
        return 0.5 * (M + M.T)

    def eval_M_full(self, k_unim, cvv4, cI4, cvv6, cI6):
        s04, S24, s06, S26 = self.eval_shells_unim(k_unim)
        return self.assemble_M(s04, S24, s06, S26, cvv4, cI4, cvv6, cI6)

    def eval_M_r4(self, k_unim, cvv4, cI4):
        th = np.ascontiguousarray(TWO_PI_OVER_SQRT8 * k_unim, dtype=np.float64)
        s04 = ctypes.c_double()
        S24 = np.empty((24, 24), dtype=np.float64)
        self.lib.bloch_eval_r4_mat_int(
            th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(s04), S24.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        w4 = 0.5 * (196560.0 - s04.value)
        M = cvv4 * (16380.0 * I24 - 0.0625 * S24) - (cI4 * w4) * I24
        return 0.5 * (M + M.T)

    def grad_lmin_k_unim(self, k_unim, u, cvv4, cI4, cvv6, cI6, full_r6=True):
        th = np.ascontiguousarray(TWO_PI_OVER_SQRT8 * k_unim, dtype=np.float64)
        ua = np.ascontiguousarray(u, dtype=np.float64)
        g_th = np.empty(24, dtype=np.float64)
        self.lib.bloch_grad_uMu_theta(
            th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ua.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cvv4, cI4, cvv6, cI6,
            1 if full_r6 else 0,
            g_th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return TWO_PI_OVER_SQRT8 * g_th


def main():
    t0 = time.time()
    print("=" * 84)
    print("PART 3B (CLASS C): COMPREHENSIVE 24D ADVERSARIAL BLOCH-HESSIAN STABILITY SWEEP")
    print("=" * 84)

    # Load measured facet parameters from Part 3A
    fac = json.loads((OUT_DIR / "facets_and_oracle_receipt.json").read_text())
    hc = fac["unimodular_hessian_coeffs"]
    cvv4 = hc["cvv4"]
    cI4 = hc["cI4"]
    cvv6 = hc["cvv6"]
    cI6 = hc["cI6"]
    alpha_perp = hc["alpha_perp"]
    quad_limit_0 = 2.0 * (math.pi ** 2) * alpha_perp  # lim_{k->0} lambda_min(M(k)) / ||k||^2
    print(f"Loaded exact-CVP unimodular Hessian coeffs:")
    print(f"  cvv4={cvv4:.6e}, cI4={cI4:.6e}, cvv6={cvv6:.6e}, cI6={cI6:.6e}")
    print(f"  k->0 transverse limit: lambda_min(M(k))/||k||^2 -> 2*pi^2*alpha_perp = {quad_limit_0:.6f}")

    cws, cw_bits, b_signs, octads, dodecads, _, _ = build_g24_tables()
    lib_cvp, _, _ = load_leech_cvp()
    B24 = build_leech_hnf_basis([cws[1 << k] for k in range(12)]).astype(np.float64)
    eng = FastCBlochEngine(cws)

    def cvp_one_int(x_int):
        xa = np.ascontiguousarray(x_int, dtype=np.float64)
        p = np.empty(24, dtype=np.int32)
        d2 = np.empty(1, dtype=np.float64)
        lib_cvp.leech_cvp_batch(
            1,
            xa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            -1,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return p.astype(np.float64), float(d2[0])

    def reduce_to_BZ_unim(k_unim):
        """Exact CVP reduction into the 24D Brillouin zone V(Lambda_24^*) = V(Lambda_24)."""
        x_int = SQRT8 * k_unim
        p_int, _ = cvp_one_int(x_int)
        return (x_int - p_int) / SQRT8

    def eval_point(k_unim, label=""):
        kbz = reduce_to_BZ_unim(k_unim)
        kn = float(np.linalg.norm(kbz))
        M = eng.eval_M_full(kbz, cvv4, cI4, cvv6, cI6)
        ev = np.linalg.eigvalsh(M)
        lmin = float(ev[0])
        lmax = float(ev[-1])
        ratio = lmin / (kn * kn) if kn > 1e-12 else quad_limit_0
        return {"label": label, "k": kbz, "knorm": kn, "lmin": lmin, "lmax": lmax, "ratio": ratio}

    # ------------------------------------------------------------------
    # 1. ALL 3 Exact 2-Torsion Co_0-Orbits (100% of 16,777,215 cosets!)
    # ------------------------------------------------------------------
    print("\n[1] EXACT 2-TORSION EXHAUSTION (ALL 16,777,215 nonzero cosets = 3 Co_0-orbits!):")
    # Representatives in unimodular coords:
    #   (1/2) v_4: (4, 4, 0^22) / (2*sqrt(8))      [||k|| = 1.000000, 98,280 cosets]
    #   (1/2) v_6: (1^23, 5) / (2*sqrt(8))         [||k|| = sqrt(3/2)=1.224745, 8,386,560 cosets]
    #   (1/2) v_8: (8, 0^23) / (2*sqrt(8)) = (4,0^23)/sqrt(8) [||k|| = sqrt(2)=1.414214, A_1^24 deep hole, 8,292,375 cosets]
    k_2t_v4 = np.zeros(24); k_2t_v4[0] = 2.0 / SQRT8; k_2t_v4[1] = 2.0 / SQRT8
    k_2t_v6 = np.array([0.5] * 23 + [2.5]) / SQRT8
    k_2t_v8 = np.zeros(24); k_2t_v8[0] = 4.0 / SQRT8

    tor2_results = []
    for nm, kv, n_cos in [
        ("2tor_v4 (||k||=1.000, 98,280 cosets)", k_2t_v4, 98280),
        ("2tor_v6 (||k||=1.225, 8,386,560 cosets)", k_2t_v6, 8386560),
        ("2tor_v8 / A_1^24 deep hole (||k||=1.414, 8,292,375 cosets)", k_2t_v8, 8292375),
    ]:
        r = eval_point(kv, nm)
        r["coset_count"] = n_cos
        tor2_results.append(r)
        print(f"  {nm:58s}: ||k||={r['knorm']:.6f}, lmin={r['lmin']:+.6f}, lmax={r['lmax']:+.6f}, lmin/||k||^2={r['ratio']:+.6f}")

    # Verify Co_0 orbit invariance sanity check on a DIFFERENT shape of each 2-torsion orbit!
    k_2t_v4_alt = np.array([0.5] * 23 + [-1.5]) / SQRT8  # (1/2)(-3, 1^23)
    k_2t_v6_alt = np.zeros(24); k_2t_v6_alt[dodecads[0]] = 1.0 / SQRT8  # (1/2)(2^12, 0^12)
    r4a = eval_point(k_2t_v4_alt, "2tor_v4_alt")
    r6a = eval_point(k_2t_v6_alt, "2tor_v6_alt")
    assert abs(r4a["lmin"] - tor2_results[0]["lmin"]) < 1e-11
    assert abs(r6a["lmin"] - tor2_results[1]["lmin"]) < 1e-11
    print("  [PASS] Co_0-orbit invariance cross-check on alternate shapes of (1/2)v_4 and (1/2)v_6 (< 1e-11)!")

    # ------------------------------------------------------------------
    # 2. Exact Niemeier Deep Holes & Shallow Holes via 1,200 Vertex Ascents!
    # ------------------------------------------------------------------
    print("\n[2] DISCOVERING EXACT NIEMEIER DEEP HOLES (d^2 == 2.0) & SHALLOW HOLES (1,200 ascents)...")
    t_h = time.time()
    rng = np.random.default_rng(20261207)

    def find_hole_int():
        x0 = rng.random(24) @ B24
        p0, _ = cvp_one_int(x0)
        x = x0 - p0
        A = []
        for _ in range(42):
            if A:
                Q, _ = np.linalg.qr(np.array(A).T)
                if Q.shape[1] >= 24:
                    break
                d = x - Q @ (Q.T @ x)
                if np.linalg.norm(d) < 1e-10:
                    rv = rng.normal(size=24)
                    d = rv - Q @ (Q.T @ rv)
                    if np.linalg.norm(d) < 1e-10:
                        break
            else:
                d = x.copy()
            d /= np.linalg.norm(d)
            t = 4.5
            best_p = None; best_t = t
            for _ in range(24):
                p, _ = cvp_one_int(x + t * d)
                if np.dot(p, p) < 0.5:
                    break
                denom = 2.0 * float(np.dot(d, p))
                if denom <= 1e-11:
                    break
                t_new = (float(np.dot(p, p)) - 2.0 * float(np.dot(x, p))) / denom
                if t_new < -1e-9:
                    t_new = 0.0
                best_p = p; best_t = t_new
                t = max(0.0, t_new - 1e-9)
            if best_p is None:
                break
            x = x + best_t * d
            if not A or np.linalg.matrix_rank(np.array(A + [best_p]), tol=1e-6) > len(A):
                A.append(best_p)
            if len(A) >= 24:
                break
        p_chk, _ = cvp_one_int(x)
        xf = x - p_chk
        return xf, float(np.dot(xf, xf))

    deep_by_h = {2: [k_2t_v8]}  # include exact A_1^24 (h=2)
    shallow_holes = []
    n_deep_hits = 0
    for _ in range(1200):
        xh, d2 = find_hole_int()
        ku = xh / SQRT8
        if abs(d2 - 16.0) < 1e-4:
            n_deep_hits += 1
            h_found = 0
            for h in range(2, 50):
                _, dh = cvp_one_int(h * xh)
                if dh < 1e-6:
                    h_found = h
                    break
            deep_by_h.setdefault(h_found, [])
            if len(deep_by_h[h_found]) < 5:
                deep_by_h[h_found].append(ku)
        else:
            if len(shallow_holes) < 120:
                shallow_holes.append((d2 / 8.0, ku))

    print(f"  Completed 1,200 vertex ascents in {time.time()-t_h:.2f}s: {n_deep_hits} exact deep holes across {len(deep_by_h)} Coxeter orders h={sorted(deep_by_h.keys())}!")

    all_records = list(tor2_results)
    deep_summary = []
    print("  Evaluating EXACT full R_4+R_6 M(k) on all discovered deep-hole Coxeter classes:")
    for h in sorted(deep_by_h.keys()):
        reps = deep_by_h[h]
        evals_h = [eval_point(ku, f"deep_hole_h{h}_#{i}") for i, ku in enumerate(reps)]
        all_records.extend(evals_h)
        min_r = min(evals_h, key=lambda r: r["lmin"])
        max_r = max(evals_h, key=lambda r: r["lmin"])
        deep_summary.append({
            "coxeter_h": h,
            "n_reps_tested": len(reps),
            "min_lmin": min_r["lmin"],
            "max_lmin": max_r["lmin"],
            "min_ratio": min_r["ratio"],
        })
        print(f"    h={h:2d} ({len(reps)} reps): lmin in [{min_r['lmin']:+.6f}, {max_r['lmin']:+.6f}], min lmin/||k||^2 = {min_r['ratio']:+.6f}")

    # Evaluate 80 distinct shallow holes
    shallow_holes.sort(key=lambda t: -t[0])
    for idx, (d2u, ku) in enumerate(shallow_holes[:80]):
        all_records.append(eval_point(ku, f"shallow_hole_{idx}_d2_{d2u:.4f}"))

    # ------------------------------------------------------------------
    # 3. 3/4/5/6-Torsion + High-Symmetry Rays (Coordinate, Octad, Dodecad, Shells)
    # ------------------------------------------------------------------
    print("\n[3] EVALUATING 3/4/5/6-TORSION & HIGH-SYMMETRY RAYS...")
    v4_1 = np.zeros(24); v4_1[0] = 4.0; v4_1[1] = 4.0
    v4_2 = np.zeros(24); v4_2[octads[0]] = 2.0
    v4_3 = np.array([1.0] * 23 + [-3.0])
    v6_1 = np.array([1.0] * 23 + [5.0])
    v6_2 = np.zeros(24); v6_2[dodecads[0]] = 2.0
    v8_1 = np.zeros(24); v8_1[0] = 8.0
    v8_2 = np.zeros(24); v8_2[:4] = 4.0

    struct_dirs = [
        ("axis_e0", np.eye(24)[0]),
        ("pair_11", np.eye(24)[0] + np.eye(24)[1]),
        ("all_ones", np.ones(24)),
        ("octad", np.eye(24)[octads[0]].sum(axis=0)),
        ("dodecad", np.eye(24)[dodecads[0]].sum(axis=0)),
        ("v4_44", v4_1),
        ("v4_28", v4_2),
        ("v4_31", v4_3),
        ("v6_51", v6_1),
        ("v6_212", v6_2),
        ("v8_4444", v8_2),
    ]
    # Add rays of first 4 deep holes too
    for h in sorted(deep_by_h.keys())[:5]:
        struct_dirs.append((f"ray_deep_h{h}", deep_by_h[h][0]))

    for nm, vec in struct_dirs:
        vn = vec / np.linalg.norm(vec)
        for r_val in [0.50, 0.80, 1.00, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.414]:
            all_records.append(eval_point(r_val * vn, f"ray_{nm}_r{r_val:.3f}"))

    # Explicit m-torsion points (m = 3, 4, 5, 6)
    base_lat = [v4_1, v4_2, v4_3, v6_1, v6_2, v8_1, v8_2, v4_1 + v4_2, v4_1 + v6_1, v4_3 + v6_2]
    for m in (3, 4, 5, 6):
        for bi, bv in enumerate(base_lat):
            for mult in range(1, m // 2 + 1):
                ku = (mult / m) * (bv / SQRT8)
                all_records.append(eval_point(ku, f"{m}tor_b{bi}_x{mult}"))

    # ------------------------------------------------------------------
    # 4. 2,000 Uniform Random Brillouin-Zone Points (via Exact C CVP!)
    # ------------------------------------------------------------------
    N_rand = 2000
    print(f"\n[4] EVALUATING {N_rand:,} UNIFORM RANDOM BRILLOUIN-ZONE POINTS (EXACT FULL R_4+R_6)...")
    t_rnd = time.time()
    X_rnd_int = (rng.random((N_rand, 24)) @ B24)
    P_rnd = np.empty((N_rand, 24), dtype=np.int32)
    D2_rnd = np.empty(N_rand, dtype=np.float64)
    lib_cvp.leech_cvp_batch(
        N_rand,
        np.ascontiguousarray(X_rnd_int, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        -1,
        P_rnd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        D2_rnd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    K_rnd_unim = (X_rnd_int - P_rnd.astype(np.float64)) / SQRT8
    for i in range(N_rand):
        ku = K_rnd_unim[i]
        kn = float(np.linalg.norm(ku))
        M = eng.eval_M_full(ku, cvv4, cI4, cvv6, cI6)
        ev = np.linalg.eigvalsh(M)
        lmin = float(ev[0]); lmax = float(ev[-1])
        all_records.append({
            "label": f"rand_BZ_{i}",
            "k": ku,
            "knorm": kn,
            "lmin": lmin,
            "lmax": lmax,
            "ratio": lmin / (kn * kn) if kn > 1e-12 else quad_limit_0,
        })
    print(f"  Done {N_rand:,} random BZ points in {time.time()-t_rnd:.2f}s!")

    ext_stage1 = [r for r in all_records if r["knorm"] >= 1.1499]
    s1_min_ext = min(ext_stage1, key=lambda r: r["lmin"])
    s1_min_rat = min(all_records, key=lambda r: r["ratio"])
    print(f"\n  Stage-1 summary ({len(all_records):,} exact full R4+R6 points):")
    print(f"    Lowest exterior (||k||>=1.15) lmin:  {s1_min_ext['lmin']:+.6f} at ||k||={s1_min_ext['knorm']:.6f} ({s1_min_ext['label']})")
    print(f"    Lowest global lmin/||k||^2 ratio:    {s1_min_rat['ratio']:+.6f} (lmin={s1_min_rat['lmin']:+.6f}, ||k||={s1_min_rat['knorm']:.6f}, {s1_min_rat['label']})")

    # ------------------------------------------------------------------
    # 5. Adversarial Multi-Start Hellmann-Feynman Gradient-Descent Attacks!
    #    Stage 5a: 60 starts x 50 steps using fast exact R_4 + FD gradient
    #    Stage 5b: Top 12 deepest minima polished with EXACT full R_4 + R_6 GD!
    # ------------------------------------------------------------------
    print("\n[5] ADVERSARIAL MULTI-START HELLMANN-FEYNMAN GRADIENT-DESCENT ATTACKS...")
    t_gd = time.time()

    # Build 60 diverse adversarial starts:
    #   - top 12 lowest exterior lmin from Stage 1
    #   - top 12 lowest ratio from Stage 1
    #   - all 3 2-torsion orbits + 8 deep holes + 25 fresh random exterior points
    top_ext = sorted(ext_stage1, key=lambda r: r["lmin"])[:12]
    top_rat = sorted(all_records, key=lambda r: r["ratio"])[:12]
    starts = []
    for r in top_ext:
        starts.append(("ext_" + r["label"], r["k"].copy(), "lmin_ext"))
    for r in top_rat:
        starts.append(("rat_" + r["label"], r["k"].copy(), "ratio"))
    for h in sorted(deep_by_h.keys())[:8]:
        starts.append((f"deep_h{h}", deep_by_h[h][0].copy(), "lmin_ext"))
    for i in range(28):
        kv = K_rnd_unim[i]
        mode = "lmin_ext" if i < 14 else "ratio"
        starts.append((f"fresh_rand_{i}", kv.copy(), mode))

    def run_gd(k_init, mode, full_r6=False, n_steps=45, lr0=0.06):
        k = reduce_to_BZ_unim(k_init)
        best_val = float("inf")
        best_k = k.copy()
        lr = lr0
        for step in range(n_steps):
            if mode == "lmin_ext":
                kn = float(np.linalg.norm(k))
                if kn < 1.15:
                    k = k * (1.15 / max(kn, 1e-12))
            M = eng.eval_M_full(k, cvv4, cI4, cvv6, cI6) if full_r6 else eng.eval_M_r4(k, cvv4, cI4)
            ev, vecs = np.linalg.eigh(M)
            lmin = float(ev[0]); u = vecs[:, 0]
            kn = float(np.linalg.norm(k))
            val = lmin if mode == "lmin_ext" else (lmin / (kn * kn) if kn > 1e-6 else quad_limit_0)
            if val < best_val:
                best_val = val
                best_k = k.copy()
            g_lmin = eng.grad_lmin_k_unim(k, u, cvv4, cI4, cvv6, cI6, full_r6=full_r6)
            if mode == "lmin_ext":
                g = g_lmin
            else:
                # grad(lmin / ||k||^2) = (g_lmin * ||k||^2 - 2 * lmin * k) / ||k||^4
                k2 = max(kn * kn, 1e-8)
                g = (g_lmin * k2 - 2.0 * lmin * k) / (k2 * k2)
            gn = float(np.linalg.norm(g))
            if gn < 1e-9:
                break
            # Normalized step with Armijo-like decay
            k_new = reduce_to_BZ_unim(k - lr * (g / gn))
            if mode == "lmin_ext":
                kn_new = float(np.linalg.norm(k_new))
                if kn_new < 1.15:
                    k_new = k_new * (1.15 / max(kn_new, 1e-12))
            elif float(np.linalg.norm(k_new)) < 0.05:
                # Don't collapse into k=0 where ratio is known analytically!
                k_new = k_new * (0.05 / max(float(np.linalg.norm(k_new)), 1e-12))
            k = k_new
            lr *= 0.94
        return best_k

    # Stage 5a: fast R4 GD on all 60 starts, then exact R4+R6 evaluation!
    gd_candidates_ext = []
    gd_candidates_rat = []
    for nm, k_init, mode in starts:
        k_end = run_gd(k_init, mode, full_r6=False, n_steps=45, lr0=0.06)
        rec = eval_point(k_end, f"GD_r4_{mode}({nm})")
        all_records.append(rec)
        if mode == "lmin_ext" and rec["knorm"] >= 1.1499:
            gd_candidates_ext.append(rec)
        else:
            gd_candidates_rat.append(rec)
    print(f"  Stage 5a (60 R4-GD starts + exact R4+R6 eval) done in {time.time()-t_gd:.2f}s!")

    # Stage 5b: EXACT FULL R_4 + R_6 Hellmann-Feynman GD polishing on top 6 exterior + top 6 ratio!
    t_pol = time.time()
    gd_candidates_ext.sort(key=lambda r: r["lmin"])
    gd_candidates_rat.sort(key=lambda r: r["ratio"])
    polished = []
    for idx, r in enumerate(gd_candidates_ext[:6]):
        k_pol = run_gd(r["k"], "lmin_ext", full_r6=True, n_steps=18, lr0=0.02)
        rp = eval_point(k_pol, f"GD_FULL_ext_{idx}({r['label']})")
        all_records.append(rp)
        polished.append(rp)
    for idx, r in enumerate(gd_candidates_rat[:6]):
        k_pol = run_gd(r["k"], "ratio", full_r6=True, n_steps=18, lr0=0.02)
        rp = eval_point(k_pol, f"GD_FULL_rat_{idx}({r['label']})")
        all_records.append(rp)
        polished.append(rp)
    print(f"  Stage 5b (12 EXACT full R4+R6 GD polishes) done in {time.time()-t_pol:.2f}s!")

    # Global winners across ALL points!
    ext_all = [r for r in all_records if r["knorm"] >= 1.15 - 1e-9]
    glob_min_ext = min(ext_all, key=lambda r: r["lmin"])
    glob_min_rat = min(all_records, key=lambda r: r["ratio"])
    glob_min_lmin_any_r1 = min([r for r in all_records if r["knorm"] >= 1.0 - 1e-9], key=lambda r: r["lmin"])

    # Exact Brillouin-zone mean M_bar = (cvv4*16380 - cI4*98280 + cvv6*2096640 - cI6*8386560) * I_24
    M_bar_scalar = (cvv4 * 16380.0 - cI4 * 98280.0) + (cvv6 * 2096640.0 - cI6 * 8386560.0)
    R6_max_neg_global = 2.0 * cI6 * 8386560.0  # worst-case global negative shift from ALL 16.77M R_6 vectors!

    print("\n" + "=" * 84)
    print("GLOBAL 24D ADVERSARIAL SWEEP RESULTS (EXACT ALL 16,969,680 FACETS)")
    print("=" * 84)
    print(f"  Total exact full R_4+R_6 points evaluated: {len(all_records):,}")
    print(f"  Exact Brillouin-zone mean M_bar * I_24:    {M_bar_scalar:+.8f}")
    print(f"  Global worst-case R_6 negative bound:     -{R6_max_neg_global:.8f} ({100*R6_max_neg_global/M_bar_scalar:.3f}% of M_bar!)")
    print(f"  Lowest lmin on exterior ||k|| >= 1.15:     {glob_min_ext['lmin']:+.8f}  ({100*glob_min_ext['lmin']/M_bar_scalar:.2f}% of M_bar! ||k||={glob_min_ext['knorm']:.6f}, src={glob_min_ext['label']})")
    print(f"  Lowest lmin on exterior ||k|| >= 1.00:     {glob_min_lmin_any_r1['lmin']:+.8f}  ({100*glob_min_lmin_any_r1['lmin']/M_bar_scalar:.2f}% of M_bar! ||k||={glob_min_lmin_any_r1['knorm']:.6f}, src={glob_min_lmin_any_r1['label']})")
    print(f"  Lowest global ratio lmin / ||k||^2:        {glob_min_rat['ratio']:+.8f}  (lmin={glob_min_rat['lmin']:+.8f}, ||k||={glob_min_rat['knorm']:.6f}, src={glob_min_rat['label']})")
    print(f"  Compare k->0 quadratic floor 2*pi^2*a_perp:{quad_limit_0:+.8f}")
    strictly_pd = (glob_min_ext["lmin"] > 0.0) and (glob_min_rat["ratio"] > 0.0)
    print(f"  STRICTLY POSITIVE DEFINITE EVERYWHERE PROBED: {strictly_pd} !!")

    # ------------------------------------------------------------------
    # 6. Zero-MC Polytope Stress Test (ALL 8 extreme vertices of P_zero_mc!)
    # ------------------------------------------------------------------
    print("\n[6] ZERO-MC POLYTOPE STRESS TEST (ALL 8 EXTREME VERTICES, theta_6 in [0, 1]):")
    verts_zmc = exact_zero_mc_polytope_vertices()
    stress_pts = [
        ("glob_min_ext", glob_min_ext["k"]),
        ("glob_min_rat", glob_min_rat["k"]),
        ("2tor_v4", k_2t_v4),
        ("2tor_v6", k_2t_v6),
        ("2tor_v8_A1_24", k_2t_v8),
    ]
    # Add lowest deep hole
    deep_recs = [r for r in all_records if r["label"].startswith("deep_hole_")]
    if deep_recs:
        min_dh = min(deep_recs, key=lambda r: r["lmin"])
        stress_pts.append(("lowest_deep_hole", min_dh["k"]))

    stress_results = []
    worst_zmc_lmin = float("inf")
    for p_name, kv in stress_pts:
        s04, S24, s06, S26 = eng.eval_shells_unim(kv)
        v_lmins = []
        for (G_q, th6_q, eta6_q) in verts_zmc:
            Wvv4, WI4, Wvv6, WI6 = [float(w) for w in weights_frac(G_q, th6_q, eta6_q)]
            M_v = eng.assemble_M(
                s04, S24, s06, S26,
                Wvv4 / 98280.0, WI4 / 98280.0, Wvv6 / 8386560.0, WI6 / 8386560.0
            )
            lm = float(np.linalg.eigvalsh(M_v)[0])
            v_lmins.append(lm)
        mn = min(v_lmins); mx = max(v_lmins)
        worst_zmc_lmin = min(worst_zmc_lmin, mn)
        stress_results.append({"point": p_name, "knorm": float(np.linalg.norm(kv)), "min_across_zmc_polytope": mn, "max_across_zmc_polytope": mx})
        print(f"  {p_name:20s} (||k||={float(np.linalg.norm(kv)):.5f}): lmin across ALL 8 zero-MC vertices in [{mn:+.6f}, {mx:+.6f}]")

    receipt = {
        "class": "Class C (Exact Golay-factored 16.97M-facet 24D Adversarial Global Sweep)",
        "total_exact_full_points": len(all_records),
        "strictly_positive_definite_everywhere_probed": strictly_pd,
        "brillouin_zone_mean_M_bar_scalar": M_bar_scalar,
        "R6_global_worst_case_neg_bound": R6_max_neg_global,
        "k_to_0_quad_limit_2pi2_alpha_perp": quad_limit_0,
        "two_torsion_all_3_orbits": [
            {k: v for k, v in r.items() if k != "k"} for r in tor2_results
        ],
        "deep_holes_by_coxeter_h": deep_summary,
        "global_min_exterior_r_ge_1_15": {
            "label": glob_min_ext["label"],
            "knorm": glob_min_ext["knorm"],
            "lmin": glob_min_ext["lmin"],
            "lmax": glob_min_ext["lmax"],
            "ratio": glob_min_ext["ratio"],
            "k_unim": glob_min_ext["k"].tolist(),
        },
        "global_min_exterior_r_ge_1_00": {
            "label": glob_min_lmin_any_r1["label"],
            "knorm": glob_min_lmin_any_r1["knorm"],
            "lmin": glob_min_lmin_any_r1["lmin"],
            "ratio": glob_min_lmin_any_r1["ratio"],
        },
        "global_min_ratio_lmin_over_k2": {
            "label": glob_min_rat["label"],
            "knorm": glob_min_rat["knorm"],
            "lmin": glob_min_rat["lmin"],
            "lmax": glob_min_rat["lmax"],
            "ratio": glob_min_rat["ratio"],
            "k_unim": glob_min_rat["k"].tolist(),
        },
        "zero_mc_polytope_stress_test": stress_results,
        "worst_zmc_lmin_at_stress_pts": worst_zmc_lmin,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "adversarial_sweep_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSweep completed in {time.time()-t0:.2f}s! Receipt -> adversarial_sweep_receipt.json")


if __name__ == "__main__":
    main()
