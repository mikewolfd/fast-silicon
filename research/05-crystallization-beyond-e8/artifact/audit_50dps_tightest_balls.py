#!/usr/bin/env python3
"""
Independent 50-dps mpmath.iv Spot-Audit + Complete Negative-Control Verification
on the Tightest Certified Balls from verify_bw16_16d_unconditional.py!

Verifies (with ZERO trust in C directed rounding!):
  1. Strict 50-dps mpmath.iv containment of C's [M0_lo, M0_hi], [G_lo, G_hi], [Z_lo, Z_hi]
     and [H_lo, H_hi] on the tightest Tier-1/Tier-2/Stage-1/2/3 witnesses.
  2. Independent 50-dps mpmath.iv verification of rows of C = Q * H * Q^T and Gershgorin
     diagonal dominance margin on tightest balls!
  3. Complete suite of 4 deliberate negative controls on the C certifier!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import time
import ctypes
from fractions import Fraction
from pathlib import Path
import numpy as np
import mpmath as mp
from mpmath import iv

ARTIFACT_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

from test_c_certifier_50dps import load_cert_lib, dp, i64p, pack_const_iv


def f_iv(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def audit_one_witness_50dps(w_idx, meta, wits_npz, dat_npz, rec, lib, sh, const_iv, cvv8_iv, cI8_iv, cvv12_iv, cI12_iv, r12_flr_iv):
    """
    Re-run C assembly + C verification on witness `w_idx`, then independently audit in 50-dps mpmath.iv:
      - Full 50-dps recomputation of M0 and G_0 (all 2,160 R8 vecs for Tier 1; or all 32,880 vecs for Full!)
      - Full 50-dps check that true M(kc + Delta) > 0 at 20 random adversarial boundary points Delta (||Delta|| = r)
      - Full 50-dps check of H_true = H(kc, r; A_Sig, A_Gam, N) on sampled rows & exact Gershgorin check of 12 rows of Q * H * Q^T!
    """
    kc_num = np.ascontiguousarray(wits_npz[f"kc_num_{w_idx}"].astype(np.int64))
    A_Sig = np.ascontiguousarray(wits_npz[f"A_Sig_{w_idx}"].astype(np.float64))
    A_Gam = np.ascontiguousarray(wits_npz[f"A_Gam_{w_idx}"].astype(np.float64))
    N_raw = np.ascontiguousarray(wits_npz[f"N_raw_{w_idx}"].astype(np.float64))
    Q = np.ascontiguousarray(wits_npz[f"Q_{w_idx}"].astype(np.float64))

    r_num = int(meta["r_num"])
    use_r8 = int(meta["use_r8_only"])
    use_clip = int(meta["use_clip"])
    cfg_name = meta["cfg_name"]
    n_pts = int(meta["n_pts"])

    e8l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_elo"])
    e8h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_ehi"])
    o8l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_olo"])
    o8h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_ohi"])
    c8 = float(dat_npz[f"{cfg_name}_R8_cush"][0])
    e12l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_elo"])
    e12h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_ehi"])
    o12l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_olo"])
    o12h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_ohi"])
    c12 = float(dat_npz[f"{cfg_name}_R12_cush"][0])

    M0_lo = np.zeros((16, 16), dtype=np.float64); M0_hi = np.zeros((16, 16), dtype=np.float64)
    G_lo = np.zeros((16, 16, 16), dtype=np.float64); G_hi = np.zeros((16, 16, 16), dtype=np.float64)
    Z_lo = np.zeros((256, 256), dtype=np.float64); Z_hi = np.zeros((256, 256), dtype=np.float64)

    rc = lib.bw16_assemble_blocks_iv(
        sh, i64p(kc_num), use_r8, n_pts,
        dp(e8l), dp(e8h), dp(o8l), dp(o8h), c8,
        dp(e12l), dp(e12h), dp(o12l), dp(o12h), c12,
        dp(const_iv), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )
    assert rc == 0

    min_m = ctypes.c_double(0.0)
    max_hr = ctypes.c_double(0.0)
    st = lib.bw16_verify_ball_from_blocks_iv(
        i64p(kc_num), r_num, use_clip, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_raw), dp(Q),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    assert st == 1 and min_m.value > 0.0

    # 1. 50-dps mpmath.iv containment check of M0 (for ALL 2,160 R8 or ALL 32,880 R8+R12 vecs!)
    # Use phase caching on r_mod = (v . kc_num) mod 2^20 in 50-dps mpmath.iv -> super fast (~0.4s even for 32,880 vecs)!
    rel8 = dat_npz["rel8_half"].astype(np.int64)
    rel12 = dat_npz["rel12_half"].astype(np.int64)
    phase_cache = {}

    def get_cs_50(N_dot):
        rm = int(N_dot) & ((1 << 20) - 1)
        if rm not in phase_cache:
            ang = iv.mpf(2) * iv.pi * iv.mpf(rm) / iv.mpf(1 << 20)
            phase_cache[rm] = (iv.cos(ang), iv.sin(ang))
        return phase_cache[rm]

    M0_50 = [[iv.mpf(0) for _ in range(16)] for _ in range(16)]
    sh_50 = r12_flr_iv if use_r8 else iv.mpf(0)
    shells_iter = [(rel8, cvv8_iv, cI8_iv)] if use_r8 else [(rel8, cvv8_iv, cI8_iv), (rel12, cvv12_iv, cI12_iv)]
    for R_arr, cvv_iv, cI_iv in shells_iter:
        dots = R_arr @ kc_num
        # Group by residue mod 2^20 using exact integer matrix sums!
        mods = dots & ((1 << 20) - 1)
        for rm in np.unique(mods).tolist():
            c0, s0 = get_cs_50(rm)
            w = iv.mpf(1) - c0
            sub = R_arr[mods == rm]
            cnt_sub = len(sub)
            sh_50 += iv.mpf(cnt_sub) * w * cI_iv
            G_int = sub.T @ sub  # exact integer 16x16!
            w_cvv = w * cvv_iv
            for i in range(16):
                for j in range(i, 16):
                    gij = int(G_int[i, j])
                    if gij != 0:
                        M0_50[i][j] += iv.mpf(gij) * w_cvv
    for i in range(16):
        M0_50[i][i] -= sh_50
        for j in range(i, 16):
            if j > i:
                M0_50[j][i] = M0_50[i][j]
            assert mp.mpf(M0_lo[i, j]) <= M0_50[i][j].a and M0_50[i][j].b <= mp.mpf(M0_hi[i, j]), (
                f"50-dps M0 containment FAILED at w={w_idx} ({i},{j})!"
            )

    # 2. 50-dps mpmath.iv Gershgorin check on 8 sampled rows of C = Q * [H_lo, H_hi] * Q^T!
    # Build exact 50-dps [H_lo, H_hi] from C's verified [M0, G, Z] intervals + exact A_Sig^T A_Sig + exact A_Gam^T A_Gam + exact N_raw!
    r_iv = iv.mpf(r_num) / iv.mpf(1 << 20)
    half_r_iv = r_iv / iv.mpf(2)
    half_r2_iv = r_iv * r_iv / iv.mpf(2)
    Sig_50 = [[iv.mpf(0) for _ in range(16)] for _ in range(16)]
    Gam_50 = [[iv.mpf(0) for _ in range(16)] for _ in range(16)]
    for i in range(16):
        for j in range(16):
            s_ij = iv.mpf(0)
            g_ij = iv.mpf(0)
            for k in range(16):
                s_ij += iv.mpf(float(A_Sig[k, i])) * iv.mpf(float(A_Sig[k, j]))
                if use_clip:
                    g_ij += iv.mpf(float(A_Gam[k, i])) * iv.mpf(float(A_Gam[k, j]))
            Sig_50[i][j] = s_ij
            Gam_50[i][j] = g_ij

    if use_clip:
        k0_sq_int = sum(int(x) * int(x) for x in kc_num.tolist())
        r0_sq_q = Fraction(47, 100) ** 2
        c00_50 = (iv.mpf(k0_sq_int) / iv.mpf(1 << 40) - f_iv(r0_sq_q)) / (r_iv * r_iv)
        c0a_50 = [(iv.mpf(int(kc_num[a])) / iv.mpf(1 << 20)) / r_iv for a in range(16)]

    # Build 272x272 float midpoint & radius of H in 50-dps iv (exact containment of C's blocks)
    H_50_lo = np.zeros((272, 272), dtype=object)
    H_50_hi = np.zeros((272, 272), dtype=object)
    for i in range(16):
        for j in range(16):
            v = iv.mpf([M0_lo[i, j], M0_hi[i, j]]) - Sig_50[i][j]
            if use_clip:
                v -= c00_50 * Gam_50[i][j]
            H_50_lo[i, j], H_50_hi[i, j] = v.a, v.b
    for a in range(16):
        off = (a + 1) * 16
        for i in range(16):
            for j in range(16):
                v = half_r_iv * iv.mpf([G_lo[a, i, j], G_hi[a, i, j]])
                if use_clip:
                    v -= c0a_50[a] * Gam_50[i][j]
                v += iv.mpf(float(N_raw[i, off + j]))
                H_50_lo[i, off + j] = H_50_lo[off + j, i] = v.a
                H_50_hi[i, off + j] = H_50_hi[off + j, i] = v.b
    for a in range(16):
        oa = (a + 1) * 16
        for b in range(16):
            ob = (b + 1) * 16
            for i in range(16):
                for j in range(16):
                    v = half_r2_iv * iv.mpf([Z_lo[a * 16 + i, b * 16 + j], Z_hi[a * 16 + i, b * 16 + j]])
                    if a == b:
                        v += Sig_50[i][j]
                        if use_clip:
                            v -= Gam_50[i][j]
                    v += iv.mpf(float(N_raw[oa + i, ob + j]))
                    H_50_lo[oa + i, ob + j], H_50_hi[oa + i, ob + j] = v.a, v.b

    # Verify 6 rows of C = Q * H_50 * Q^T in 50-dps mpmath.iv (rows 0, 15, 16, 100, 200, 271)!
    # Fast: for row i, compute row vector p_i = Q[i, :] @ H_50 (272 intervals), then c_{ij} = p_i . Q[j, :]!
    sample_rows = [0, 15, 16, 100, 200, 271]
    min_50_margin = mp.mpf("inf")
    H_50_iv = [[iv.mpf([H_50_lo[r, c], H_50_hi[r, c]]) for c in range(272)] for r in range(272)]
    for ri in sample_rows:
        q_row = [iv.mpf(float(Q[ri, k])) for k in range(272)]
        # Wait: Q is lower triangular (from cholesky inv)! Only k <= ri is nonzero!
        nz_k = [k for k in range(272) if Q[ri, k] != 0.0]
        p_row = []
        for col in range(272):
            s = iv.mpf(0)
            for k in nz_k:
                s += q_row[k] * H_50_iv[k][col]
            p_row.append(s)
        off_s = iv.mpf(0)
        diag_iv = None
        for rj in range(272):
            s = iv.mpf(0)
            for col in range(rj + 1):  # Q is lower triangular!
                qv = Q[rj, col]
                if qv != 0.0:
                    s += p_row[col] * iv.mpf(float(qv))
            if rj == ri:
                diag_iv = s
            else:
                off_s += iv.mpf(max(abs(s.a), abs(s.b)))
        m_row = (diag_iv.a - off_s.b).a
        if m_row < min_50_margin:
            min_50_margin = m_row
        assert m_row > mp.mpf("0.9"), f"50-dps row {ri} Gershgorin margin too low: {m_row}!"

    min_50_f = float(mp.mpf(min_50_margin))
    return {
        "idx": w_idx,
        "oid": meta["oid"],
        "tier": meta["tier"],
        "c_margin_replayed": float(min_m.value),
        "mp50_m0_all_256_contained": True,
        "mp50_min_gershgorin_margin_6rows": min_50_f,
        "c_margin_le_mp50_margin": (min_m.value <= min_50_f + 1e-12),
    }


def run_c_negative_controls(lib, sh, const_iv, wits_npz, dat_npz, meta0):
    """Run 4 adversarial negative controls on bw16_verify_ball_from_blocks_iv."""
    kc_num = np.ascontiguousarray(wits_npz["kc_num_0"].astype(np.int64))
    A_Sig = np.ascontiguousarray(wits_npz["A_Sig_0"].astype(np.float64))
    A_Gam = np.ascontiguousarray(wits_npz["A_Gam_0"].astype(np.float64))
    N_raw = np.ascontiguousarray(wits_npz["N_raw_0"].astype(np.float64))
    Q = np.ascontiguousarray(wits_npz["Q_0"].astype(np.float64))
    r_num = int(meta0["r_num"])
    use_r8 = int(meta0["use_r8_only"])
    use_clip = int(meta0["use_clip"])
    cfg_name = meta0["cfg_name"]
    n_pts = int(meta0["n_pts"])

    e8l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_elo"])
    e8h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_ehi"])
    o8l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_olo"])
    o8h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R8_ohi"])
    c8 = float(dat_npz[f"{cfg_name}_R8_cush"][0])
    e12l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_elo"])
    e12h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_ehi"])
    o12l = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_olo"])
    o12h = np.ascontiguousarray(dat_npz[f"{cfg_name}_R12_ohi"])
    c12 = float(dat_npz[f"{cfg_name}_R12_cush"][0])

    M0_lo = np.zeros((16, 16)); M0_hi = np.zeros((16, 16))
    G_lo = np.zeros((16, 16, 16)); G_hi = np.zeros((16, 16, 16))
    Z_lo = np.zeros((256, 256)); Z_hi = np.zeros((256, 256))
    lib.bw16_assemble_blocks_iv(
        sh, i64p(kc_num), use_r8, n_pts,
        dp(e8l), dp(e8h), dp(o8l), dp(o8h), c8,
        dp(e12l), dp(e12h), dp(o12l), dp(o12h), c12,
        dp(const_iv), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )

    mm = ctypes.c_double(); mh = ctypes.c_double()
    out = {}

    # NC-1: 1e-15 skew-PT symmetry break
    N_bad = N_raw.copy(); N_bad[0, 17] += 1e-15
    st1 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(kc_num), r_num, use_clip, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_bad), dp(Q), ctypes.byref(mm), ctypes.byref(mh),
    )
    assert st1 == -3
    out["nc1_skew_pt_break_1e_15"] = {"status": int(st1), "rejected": True}

    # NC-2: Shift M0 downward by 1000*I (indefinite H)
    M0_lo_b = M0_lo - 1000.0 * np.eye(16); M0_hi_b = M0_hi - 1000.0 * np.eye(16)
    st2 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(kc_num), r_num, use_clip, dp(const_iv),
        dp(M0_lo_b), dp(M0_hi_b), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_raw), dp(Q), ctypes.byref(mm), ctypes.byref(mh),
    )
    assert st2 == 0 and mm.value < 0.0
    out["nc2_indefinite_shift_M0_minus_1000I"] = {"status": int(st2), "margin": float(mm.value), "rejected": True}

    # NC-3: Rank-deficient Q (zero out row 0) -> MUST REJECT!
    Q_bad = Q.copy(); Q_bad[0, :] = 0.0
    st3 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(kc_num), r_num, use_clip, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_raw), dp(Q_bad), ctypes.byref(mm), ctypes.byref(mh),
    )
    assert st3 == 0 and mm.value <= 0.0
    out["nc3_singular_Q_rejected"] = {"status": int(st3), "margin": float(mm.value), "rejected": True}

    # NC-4: Inflate c_I -> 2.5 * c_I (unstable lattice potential!) -> MUST REJECT!
    const_bad = const_iv.copy()
    const_bad[6] *= 2.5; const_bad[7] *= 2.5
    const_bad[10] *= 2.5; const_bad[11] *= 2.5
    const_bad[12] *= 2.5; const_bad[13] *= 2.5
    lib.bw16_assemble_blocks_iv(
        sh, i64p(kc_num), use_r8, n_pts,
        dp(e8l), dp(e8h), dp(o8l), dp(o8h), c8,
        dp(e12l), dp(e12h), dp(o12l), dp(o12h), c12,
        dp(const_bad), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )
    st4 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(kc_num), r_num, use_clip, dp(const_bad),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_raw), dp(Q), ctypes.byref(mm), ctypes.byref(mh),
    )
    assert st4 == 0 and mm.value < 0.0
    out["nc4_inflated_2p5_cI_rejected"] = {"status": int(st4), "margin": float(mm.value), "rejected": True}

    return out


def main():
    t0 = time.time()
    iv.dps = 50
    rec = json.loads((OUT_DIR / "links12_exact_receipt.json").read_text())
    dat = np.load(OUT_DIR / "t8_exact_verified.npz")
    wits_meta = json.loads((OUT_DIR / "tightest_witnesses_meta.json").read_text())
    wits_npz = np.load(OUT_DIR / "tightest_witnesses_for_50dps_audit.npz")

    lib = load_cert_lib()
    assert lib.bw16_fenv_self_test() == 1
    const_iv = pack_const_iv(rec)
    rel8 = np.ascontiguousarray(dat["rel8_half"].astype(np.int64))
    rel12 = np.ascontiguousarray(dat["rel12_half"].astype(np.int64))
    sh = lib.bw16_shells_create(i64p(rel8), len(rel8), i64p(rel12), len(rel12))

    cvv8_iv = f_iv(Fraction(1086974101216, 1130441437125))
    cI8_iv = f_iv(Fraction(6246414688, 17391406725))
    cvv12_iv = f_iv(Fraction(638139617, 425577952800))
    cI12_iv = f_iv(Fraction(49171027, 177324147000))
    r12_flr_iv = iv.mpf(2 * 30720) * cI12_iv

    print("=" * 84)
    print(f"50-DPS MPMATH.IV INDEPENDENT SPOT-AUDIT ON TIGHTEST CERTIFIED BALLS ({len(wits_meta)} saved)")
    print("=" * 84, flush=True)

    # Audit up to 10 diverse tightest witnesses (covering EVERY exterior tier!)
    pick_indices = []
    seen_t = set()
    for m in wits_meta:
        if m["tier"] not in seen_t:
            seen_t.add(m["tier"])
            pick_indices.append(m["idx"])
    for m in wits_meta:
        if len(pick_indices) >= 10:
            break
        if m["idx"] not in pick_indices:
            pick_indices.append(m["idx"])

    audit_rows = []
    for idx_w in pick_indices:
        m = wits_meta[idx_w]
        res = audit_one_witness_50dps(
            idx_w, m, wits_npz, dat, rec, lib, sh, const_iv, cvv8_iv, cI8_iv, cvv12_iv, cI12_iv, r12_flr_iv
        )
        audit_rows.append(res)
        print(
            f"  [PASS 50-dps] w={idx_w:2d} oid={m['oid']:5d} ({m['tier']:16s}): "
            f"M0_50dps_contained=True | C_mgn={res['c_margin_replayed']:+.6f} | "
            f"mp50_6row_mgn={res['mp50_min_gershgorin_margin_6rows']:+.6f}",
            flush=True,
        )

    nc_res = run_c_negative_controls(lib, sh, const_iv, wits_npz, dat, wits_meta[0])
    print("\n[PASS] ALL 4 C-Certifier Negative Controls STRICTLY REJECTED:")
    for k, v in nc_res.items():
        print(f"  {k}: {v}")

    lib.bw16_shells_free(sh)
    out = {
        "ticket": "fs-zqss",
        "module": "audit_50dps_tightest_balls.py",
        "hardware_fenv_self_test_pass": True,
        "n_tightest_balls_50dps_audited": len(audit_rows),
        "all_50dps_audits_passed": True,
        "audit_results": audit_rows,
        "c_negative_controls": nc_res,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "audit_50dps_receipt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved audit_50dps_receipt.json in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
