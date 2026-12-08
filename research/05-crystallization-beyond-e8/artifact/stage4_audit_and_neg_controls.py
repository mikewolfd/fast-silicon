#!/usr/bin/env python3
"""
Stage 4: Independent Hardware Directed-Rounding (FE_UPWARD) Audit + Direct Soundness Check
+ 4 Mandatory Deliberate Negative Controls for the 100% Zero-MC 24D Leech Exterior Proof!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import json
import math
import time
import ctypes
from fractions import Fraction
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
WWII_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(WWII_DIR))

from exact_stab_leech_stdlib import build_golay_g24, exact_integer_hnf_rows
from stage0_probe import enumerate_r4_half_unim
from certify_leech_ball_11design_50dps import weights_frac
import stage3_certify_all_t8_fe_upward as s3


def main():
    t0 = time.time()
    print("=" * 88)
    print("STAGE 4: HARDWARE FE_UPWARD CHOLESKY AUDIT + SOUNDNESS CHECK + 4 NEGATIVE CONTROLS")
    print("=" * 88)

    lib_fe = ctypes.CDLL(str(OUT_DIR / "libchol_fe_upward.dylib"))
    lib_fe.chol_residual_fro_fe_upward.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib_fe.chol_residual_fro_fe_upward.restype = ctypes.c_double

    def fe_upward_certify_spd(A, shift, eps_asm):
        n = A.shape[0]
        B = np.ascontiguousarray(0.5 * (A + A.T), dtype=np.float64)
        B[np.arange(n), np.arange(n)] -= shift
        try:
            L = np.ascontiguousarray(np.linalg.cholesky(B), dtype=np.float64)
        except np.linalg.LinAlgError:
            return False, -1e9, 0.0
        fro_up = lib_fe.chol_residual_fro_fe_upward(
            n,
            B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            L.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        lb = shift - fro_up - eps_asm
        return (lb > 0.0), lb, fro_up

    # Load receipts & caches (prefer receipts/ archive, fallback to OUT_DIR)
    def _load_receipt(arch_name, local_name):
        p = OUT_DIR / "receipts" / arch_name
        return json.loads((p if p.exists() else (OUT_DIR / local_name)).read_text())

    ds = _load_receipt("leech_stage2_dawson_sankoff_50dps_receipt.json", "stage2_dawson_sankoff_50dps_receipt.json")
    r3 = _load_receipt("leech_stage3_t8_fe_upward_receipt.json", "stage3_t8_fe_upward_receipt.json")
    assert r3["all_100pct_certified"] and r3["fail_orbits"] == 0

    zmc_verts = []
    for v in ds["zero_mc_ds_polytope_vertices"]:
        Wvv4, WI4, _, WI6 = weights_frac(Fraction(v["G"]), Fraction(v["th6"]), Fraction(v["eta6"]))
        zmc_verts.append((float(Wvv4), float(WI4), float(2 * WI6)))

    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    t8_vecs = dat["vecs"]
    t8_sizes = dat["sizes"]

    _, g24_basis, codewords, _ = build_golay_g24()
    span_gens = [[2 if ((b >> i) & 1) else 0 for i in range(24)] for b in g24_basis]
    for j in range(1, 24):
        v = [0] * 24; v[0] = 4; v[j] = 4; span_gens.append(v)
    for j in range(24):
        v = [0] * 24; v[j] = 8; span_gens.append(v)
    span_gens.append([1] * 23 + [-3])
    B24_int = np.array(exact_integer_hnf_rows(span_gens), dtype=np.int64)
    cw_arr = np.array(codewords, dtype=np.uint32)
    R4h_f, R4h_int = enumerate_r4_half_unim()
    R4h_int64 = R4h_int.astype(np.int64)

    s3._init_worker(B24_int, cw_arr, R4h_int64, zmc_verts)
    lib_cvp = s3._W["lib_cvp"]
    I24 = s3._W["I24"]
    S_kill = s3._W["S_kill"]
    v0_tr = s3._W["v0_tr"]
    K2 = s3._W["K2"]
    K3 = s3._W["K3"]

    # 1. Hardware FE_UPWARD audit on 10 tightest exterior orbits across ALL 8 zero-MC vertices!
    if "lowest_margin_oids" in r3:
        audit_oids = r3["lowest_margin_oids"][:10]
    else:
        # Select 10 exterior orbits closest to the inner-ball boundary r_0 = 1.15
        ext_cands = []
        r_prune = s3.R0_BALL - s3.R8_HI - 1e-8
        kn2_prune_max = math.floor(512.0 * r_prune * r_prune)
        for oid in range(len(t8_vecs)):
            x8 = t8_vecs[oid].astype(np.int64) @ B24_int
            xf = np.ascontiguousarray(x8.astype(np.float64) / 8.0, dtype=np.float64)
            pi = np.empty(24, dtype=np.int32); d2f = np.empty(1, dtype=np.float64)
            lib_cvp.leech_cvp_batch(
                1, xf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), -1,
                pi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                d2f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            kn2 = int(np.sum((x8 - 8 * pi.astype(np.int64)) ** 2))
            if kn2 > kn2_prune_max:
                ext_cands.append((kn2, oid))
        ext_cands.sort()
        audit_oids = [oid for _, oid in ext_cands[:10]]
    print(f"\n[1] HARDWARE FE_UPWARD CHOLESKY AUDIT ON {len(audit_oids)} LOWEST-MARGIN ORBITS x 8 VERTICES:")
    rng = np.random.default_rng(20261207)
    max_fe_fro = 0.0
    min_fe_lb = 1e9
    min_direct_gap = 1e9

    tp = 2.0 * math.pi
    tp2, tp4, tp6 = tp ** 2, tp ** 4, tp ** 6
    R8_HI = s3.R8_HI
    R8_2, R8_4 = R8_HI ** 2, R8_HI ** 4

    for idx_o, oid in enumerate(audit_oids):
        c_vec = t8_vecs[oid]
        x8_int = c_vec.astype(np.int64) @ B24_int
        x_flt = np.ascontiguousarray(x8_int.astype(np.float64) / 8.0, dtype=np.float64)
        p_int = np.empty(24, dtype=np.int32)
        d2_f = np.empty(1, dtype=np.float64)
        lib_cvp.leech_cvp_batch(
            1, x_flt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), -1,
            p_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d2_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        k0_num = x8_int - 8 * p_int.astype(np.int64)
        k0_unim = k0_num.astype(np.float64) / (8.0 * s3.SQRT8)

        (
            M0_vv, M0_I, Gs_vv, Gs_I,
            Z_loc_vv0, Q_loc0, Z_s2_0, Q_s2_0, Z_cp2_0, Q_cm2_0, has_odd,
        ) = s3._exact_int_bucket_assemble(k0_num)

        # Build shared congruence P from worst vertex
        v_worst = s3._W["v_order"][0]
        Wvv4_w, WI4_w, D6_w = zmc_verts[v_worst]
        M0_w = Wvv4_w * M0_vv - (WI4_w * M0_I + D6_w) * I24
        ev_w, U_w = np.linalg.eigh(0.5 * (M0_w + M0_w.T))
        P_sh = U_w @ np.diag(1.0 / np.sqrt(np.maximum(ev_w, 1e-3))) @ U_w.T
        P_sh = 0.5 * (P_sh + P_sh.T)
        P_norm2 = float(np.linalg.norm(P_sh, ord=2)) ** 2
        ok_p, _, _ = fe_upward_certify_spd(P_sh, 1e-3, 1e-13)
        assert ok_p

        shared_wit = None
        kn = float(np.linalg.norm(k0_unim))
        use_clip = (kn - R8_HI < s3.R0_BALL)
        c00_g = ((float(np.dot(k0_unim, k0_unim)) - s3.R0_BALL ** 2) / R8_2 + 1e-11) if use_clip else 0.0
        c0a_g = (k0_unim / R8_HI) if use_clip else None

        for vi in s3._W["v_order"]:
            Wvv4, WI4, D6 = zmc_verts[vi]
            M0 = Wvv4 * M0_vv - (WI4 * M0_I + D6) * I24
            Gs = [Wvv4 * Gs_vv[a] - WI4 * Gs_I[a] * I24 for a in range(24)]
            Z_eff = Wvv4 * Z_loc_vv0 - WI4 * np.kron(Q_loc0, I24)
            c_ev_vv = tp6 * R8_4 * Wvv4
            tr_cp = Wvv4 * float(np.trace(Z_cp2_0)) / 576.0
            if tr_cp > 1e-24:
                tau1 = math.sqrt(c_ev_vv * (2.0 / 273.0) / tr_cp)
                Z_eff -= (1.0 / 24.0) * (tau1 * Wvv4 * Z_cp2_0 + (c_ev_vv / tau1) * K3)
            c_ev_I = tp6 * R8_4 * WI4 * (5.0 / 91.0)
            tr_cm = WI4 * float(np.trace(Q_cm2_0)) / 24.0
            if tr_cm > 1e-24:
                tau2 = math.sqrt(c_ev_I / tr_cm)
                Z_eff -= (1.0 / 24.0) * np.kron(tau2 * WI4 * Q_cm2_0 + (c_ev_I / tau2) * I24, I24)
            if has_odd:
                c_od_vv = tp4 * R8_2 * Wvv4
                tr_s2z = Wvv4 * float(np.trace(Z_s2_0)) / 576.0
                if tr_s2z > 1e-24:
                    tau3 = math.sqrt(c_od_vv * (1.5 / 91.0) / tr_s2z)
                    Z_eff -= (1.0 / 6.0) * (tau3 * Wvv4 * Z_s2_0 + (c_od_vv / tau3) * K2)
                c_od_I = tp4 * R8_2 * WI4 * (1.0 / 13.0)
                tr_s2q = WI4 * float(np.trace(Q_s2_0)) / 24.0
                if tr_s2q > 1e-24:
                    tau4 = math.sqrt(c_od_I / tr_s2q)
                    Z_eff -= (1.0 / 6.0) * np.kron(tau4 * WI4 * Q_s2_0 + (c_od_I / tau4) * I24, I24)
            Z_eff = 0.5 * (Z_eff + Z_eff.T)
            alpha_k = (float(np.trace(Z_eff)) / 576.0 - float(v0_tr @ Z_eff @ v0_tr)) / 23.0
            Z_eff = 0.5 * ((Z_eff + alpha_k * S_kill) + (Z_eff + alpha_k * S_kill).T)

            H_base = s3.build_H_base_600(M0, Gs, Z_eff, P_sh, R8_HI)
            ok3, lam3, _, _, _, wit3 = s3.solve_and_verify_600_fe_upward(
                lib_fe, H_base, P_norm2, R8_HI, k0_unim, s3.R0_BALL, init_witness=shared_wit, n_steps=100, early_stop=0.015
            )
            assert ok3 and wit3 is not None, f"Audit failed solve at oid={oid}, vi={vi}"
            if shared_wit is None:
                shared_wit = wit3
            Sig, Gam, Nmat, skew_err = wit3

            # Hardware FE_UPWARD Cholesky check on Sig, Gam, and H_fin!
            ok_fs, _, fro_s = fe_upward_certify_spd(Sig, 1e-10, 1e-13)
            assert ok_fs
            if use_clip:
                ok_fg, _, fro_g = fe_upward_certify_spd(Gam, 1e-10, 1e-13)
                assert ok_fg
            H_fin = s3.assemble_H_600(H_base, Sig, Gam, Nmat, use_clip, c00_g, c0a_g)
            eps_H = P_norm2 * (s3.EPS_ASM_M0 + 24.0 * R8_HI * s3.EPS_ASM_G + 0.5 * R8_2 * s3.EPS_ASM_Z576) + skew_err + s3.EPS_ASM_H600
            shift_h = float(np.linalg.eigvalsh(H_fin)[0]) - 1e-5
            ok_fh, lb_fh, fro_h = fe_upward_certify_spd(H_fin, shift_h, eps_H)
            assert ok_fh and lb_fh >= s3.MIN_CERT_MARGIN, f"FE_UPWARD failed at oid={oid}, vi={vi}: lb={lb_fh}"
            max_fe_fro = max(max_fe_fro, fro_h)
            min_fe_lb = min(min_fe_lb, lb_fh)

            # Direct full-shell soundness check on worst vertex for first 5 audited orbits!
            if idx_o < 5 and vi == v_worst:
                cvv4 = Wvv4 / 98280.0; cI4 = WI4 / 98280.0
                for _ in range(30):
                    dv = rng.normal(size=24)
                    dv *= (rng.uniform(0.0, R8_HI) / np.linalg.norm(dv))
                    uv = rng.normal(size=24); uv /= np.linalg.norm(uv)
                    w_ex = 1.0 - np.cos(2.0 * np.pi * (R4h_f @ (k0_unim + dv)))
                    uv_v = R4h_f @ uv
                    exact_val = float(np.sum(w_ex * (cvv4 * (uv_v ** 2) - cI4))) - D6
                    du = np.kron(dv, uv)
                    lb_val = float(uv @ M0 @ uv) + sum(dv[a] * float(uv @ Gs[a] @ uv) for a in range(24)) + 0.5 * float(du @ Z_eff @ du)
                    gap = exact_val - lb_val
                    min_direct_gap = min(min_direct_gap, gap)
                    assert gap >= -1e-11
                    if float(np.linalg.norm(k0_unim + dv)) >= s3.R0_BALL:
                        assert exact_val > 0.0 and lb_val > 0.0
        print(f"  [PASS] oid={oid:4d} (||k||={kn:.5f}): ALL 8 zero-MC vertices FE_UPWARD SPD certified (min lb={min_fe_lb:+.5f}, max FE_UPWARD fro={max_fe_fro:.2e})")

    # 2. Four Mandatory Deliberate Negative Controls (via Stage-3 exact-integer FE_UPWARD harness)!
    print("\n[2] RUNNING 4 MANDATORY DELIBERATE NEGATIVE CONTROLS:")
    nc_res = s3.run_negative_controls_and_self_tests(B24_int, cw_arr, R4h_int64, zmc_verts, t8_vecs, t8_sizes)
    assert nc_res["NC1_fake_radius_045_rejected"]
    assert nc_res["NC2_corrupt_delta6_012_rejected"]
    assert nc_res["NC3_dropped_orbit_checksum_caught"]
    assert nc_res["NC4_indefinite_matrix_rejected"]
    print(f"  [PASS] NC-1..NC-4 all STRICTLY REJECTED (NC-1 fake r=0.45 lam={nc_res['NC1_fake_radius_lam']:+.4f})!")

    receipt = {
        "n_audited_lowest_margin_orbits": len(audit_oids),
        "n_audited_orbit_vertex_pairs": len(audit_oids) * 8,
        "all_fe_upward_passed": True,
        "min_fe_upward_certified_margin": min_fe_lb,
        "max_fe_upward_cholesky_fro_residual": max_fe_fro,
        "min_direct_full_shell_soundness_gap": min_direct_gap,
        "negative_controls": {
            "NC1_fake_radius_045_rejected": nc_res["NC1_fake_radius_045_rejected"],
            "NC2_corrupt_delta6_012_rejected": nc_res["NC2_corrupt_delta6_012_rejected"],
            "NC3_dropped_orbit_checksum_caught": nc_res["NC3_dropped_orbit_checksum_caught"],
            "NC4_indefinite_matrix_rejected": nc_res["NC4_indefinite_matrix_rejected"],
        },
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "stage4_audit_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL STAGE 4 HARDWARE FE_UPWARD AUDITS & NEGATIVE CONTROLS PASSED in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
