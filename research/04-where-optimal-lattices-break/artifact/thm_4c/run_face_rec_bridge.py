#!/usr/bin/env python3
"""
Mission C2.2: Exact-Q -> 80-dps mpmath.iv Outward-Rounded DAG Exporter,
Hardware-Directed-Rounding C Compiler/0-FMA Auditor, Continuous Real-p Bridge Runner
(up to p = 2 * N_max >= 100,000), Exact-Q & PT-MCMC Cross-Checker, and Negative Control Suite.

STRICT RULES:
- ZERO SciPy! Pure Python stdlib + mpmath (iv.dps = 80) + C (hardware FE_DOWNWARD/FE_UPWARD).
- CPU-only (1 core), < 250 MiB RAM.
- Tier C (307-Hole-Census-Backed, Zero-MC; McCullough Prop. 4: |Co_0| + 21 stabilizer bounds).
"""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import mpmath as mp
from mpmath import iv

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

iv.dps = 80
mp.mp.dps = 80

SCRATCH = Path(__file__).resolve().parent
EXTRACTED = SCRATCH / "mccullough_zenodo" / "extracted" / "LEECH_VORONOI_MOMENTS"
CENSUS_PATH = EXTRACTED / "data" / "leech_hole_census.json"
MOMENTS_CSV = EXTRACTED / "data" / "leech_moments.csv"
THETA6_EXACT_JSON = SCRATCH / "theta6_exact_q_receipt.json"
PT_BRIDGE_JSON = Path(__file__).resolve().parents[3] / "research" / "05-crystallization-beyond-e8" / "artifact" / "receipts" / "leech_pt_allp_bridge.json"

C_SRC = SCRATCH / "face_rec_iv.c"
C_BIN = SCRATCH / "face_rec_iv"
DAG_BIN = SCRATCH / "dag_iv.bin"
DAG_CORRUPT_BIN = SCRATCH / "dag_iv_corrupt.bin"
OUT_RECEIPT = SCRATCH / "face_rec_bridge_receipt.json"

sys.path.insert(0, str(EXTRACTED / "code"))
import face_recursion as fr  # noqa: E402

DAG_MAGIC = 0x34434652


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lo_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.a._mpi_[0])


def hi_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.b._mpi_[1])


def frac_to_f64_iv(q: Fraction, iv_check: bool = True):
    """
    Convert an exact nonnegative rational q = Fraction(a, b) into a 100%-rigorous
    IEEE-754 binary64 outward enclosure (lo, hi) satisfying:
        0.0 <= Fraction(lo) <= q <= Fraction(hi),
    and optionally cross-check against 80-dps mpmath.iv!
    Width is 0 ULPs when q is an exact binary64 float, and exactly 1 ULP otherwise.
    """
    assert q >= 0, f"Expected nonnegative rational, got {q}"
    if q == 0:
        return 0.0, 0.0
    f = float(q)
    assert math.isfinite(f) and f >= 0.0
    fq = Fraction(f)
    if fq == q:
        lo, hi = f, f
    elif fq < q:
        lo = f
        hi = math.nextafter(f, math.inf)
    else:
        lo = math.nextafter(f, -math.inf)
        hi = f
    assert 0.0 <= lo <= hi and math.isfinite(hi)
    # Exact rational enclosure proof (zero float trust!)
    assert Fraction(lo) <= q <= Fraction(hi), f"Enclosure failed for {q}: [{lo}, {hi}]"
    if iv_check:
        q_iv = iv.mpf(q.numerator) / iv.mpf(q.denominator)
        assert mp.mpf(lo) <= hi_mpf(q_iv) and lo_mpf(q_iv) <= mp.mpf(hi)
    return lo, hi


def compile_and_audit_c():
    """Compile face_rec_iv.c with strict rounding flags and verify 0 FMA instructions via objdump."""
    cmd = [
        "cc", "-O2", "-frounding-math", "-fno-fast-math", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror",
        "-o", str(C_BIN), str(C_SRC), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dis = subprocess.run(["objdump", "-d", str(C_BIN)], capture_output=True, text=True, check=True).stdout
    fma_pat = re.compile(r"\b(fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|fmlal|fmlsl)\b", re.IGNORECASE)
    fma_hits = fma_pat.findall(dis)
    assert len(fma_hits) == 0, f"Found {len(fma_hits)} FMA instructions in binary: {fma_hits[:10]}"
    # Verify separate sweep_step / cont_cert_down / set_round_checked symbols and imported fesetround/fegetround
    assert "<_sweep_step>:" in dis, "Missing _sweep_step symbol in disassembly!"
    assert "<_cont_cert_down>:" in dis, "Missing _cont_cert_down symbol in disassembly!"
    assert "<_set_round_checked>:" in dis, "Missing _set_round_checked symbol in disassembly!"
    nm_out = subprocess.run(["nm", "-u", str(C_BIN)], capture_output=True, text=True, check=True).stdout
    assert "fesetround" in nm_out and "fegetround" in nm_out, "Missing fesetround/fegetround imports!"
    return {
        "compile_cmd": " ".join(cmd),
        "compiler_warnings": res.stderr.strip(),
        "fma_instruction_count": len(fma_hits),
        "has_noinline_sweep_step": True,
        "has_noinline_cont_cert_down": True,
        "has_fesetround_and_fegetround_imports": True,
    }


def export_dag_binary(S, out_path: Path, corrupt_edge_idx=None, corrupt_scale=1.0):
    """Export 24,334-node / 274,846-edge face DAG to binary with exact-Q + 80-dps mpmath.iv enclosures."""
    t0 = time.time()
    order = S["order"]
    idx = {k: i for i, k in enumerate(order)}
    M = len(order)
    top_idx = S["top"]
    idx_a1a1 = idx[(("a", 1), ("a", 1))]
    idx_a2 = idx[(("a", 2),)]

    d_arr = S["d"]
    s_arr = S["s"]
    term = S["term"]
    src = S["src"]
    links = S["links"]

    s_lo = [0.0] * M
    s_hi = [0.0] * M
    half_s_lo = [0.0] * M
    half_s_hi = [0.0] * M
    term_lo = [0.0] * M
    term_hi = [0.0] * M
    b_lo = [0.0] * M
    b_hi = [0.0] * M

    # Check every node with exact rational proof + 80-dps mpmath.iv!
    for i in range(M):
        s_lo[i], s_hi[i] = frac_to_f64_iv(s_arr[i], iv_check=True)
        half_s_lo[i], half_s_hi[i] = frac_to_f64_iv(s_arr[i] / 2, iv_check=True)
        if i in term:
            term_lo[i], term_hi[i] = frac_to_f64_iv(term[i], iv_check=True)
        if i in src:
            b_lo[i], b_hi[i] = frac_to_f64_iv(src[i], iv_check=True)

    # CSR edges (sorted by target column e for cache locality; verify e < i)
    row_ptr = [0] * (M + 1)
    edge_col = []
    c_lo = []
    c_hi = []
    exact_edge_count = 0
    for i in range(M):
        row_ptr[i] = len(edge_col)
        for e in sorted(links[i].keys()):
            assert e < i, f"Topological order violated: e={e} >= i={i}"
            lo, hi = frac_to_f64_iv(links[i][e], iv_check=True)
            if lo == hi:
                exact_edge_count += 1
            edge_col.append(e)
            c_lo.append(lo)
            c_hi.append(hi)
    row_ptr[M] = len(edge_col)
    E = len(edge_col)

    if corrupt_edge_idx is not None:
        c_lo[corrupt_edge_idx] *= corrupt_scale
        c_hi[corrupt_edge_idx] *= corrupt_scale

    with out_path.open("wb") as f:
        f.write(struct.pack("<8I", DAG_MAGIC, 1, M, E, top_idx, idx_a1a1, idx_a2, 0))
        f.write(struct.pack(f"<{M}i", *d_arr))
        f.write(struct.pack(f"<{M}d", *s_lo))
        f.write(struct.pack(f"<{M}d", *s_hi))
        f.write(struct.pack(f"<{M}d", *half_s_lo))
        f.write(struct.pack(f"<{M}d", *half_s_hi))
        f.write(struct.pack(f"<{M}d", *term_lo))
        f.write(struct.pack(f"<{M}d", *term_hi))
        f.write(struct.pack(f"<{M}d", *b_lo))
        f.write(struct.pack(f"<{M}d", *b_hi))
        f.write(struct.pack(f"<{M + 1}I", *row_ptr))
        f.write(struct.pack(f"<{E}I", *edge_col))
        f.write(struct.pack(f"<{E}d", *c_lo))
        f.write(struct.pack(f"<{E}d", *c_hi))

    return {
        "M": M,
        "E": E,
        "exact_f64_edges": exact_edge_count,
        "top_idx": top_idx,
        "idx_a1a1": idx_a1a1,
        "idx_a2": idx_a2,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "export_seconds": round(time.time() - t0, 3),
    }


def run_c_engine(dag_path: Path, n_max: int, out_tsv: Path, extra_args=()):
    t0 = time.time()
    cmd = [str(C_BIN), str(dag_path), str(n_max), str(out_tsv)] + list(extra_args)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt = time.time() - t0
    summary = json.loads(res.stdout)
    summary["wall_seconds"] = round(dt, 3)
    summary["stderr"] = res.stderr.strip()
    return summary


def load_tsv_samples(tsv_path: Path):
    by_n = {}
    with tsv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            n = int(row["n"])
            by_n[n] = {k: (int(v) if k in ("n", "p") else float(v)) for k, v in row.items()}
    return by_n


def load_moments_csv():
    out = {}
    with MOMENTS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[int(row["n"])] = Fraction(int(row["numerator"]), int(row["denominator"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-max", type=int, default=50000, help="Max step n (p_max = 2 * n_max)")
    parser.add_argument("--skip-export", action="store_true", help="Reuse existing dag_iv.bin if present")
    args = parser.parse_args()

    t_all = time.time()
    print("=" * 88)
    print(f"MISSION C2.2: HARDWARE-DIRECTED-ROUNDING C FACE-RECURSION BRIDGE (p <= {2*args.n_max:,})")
    print("=" * 88)

    audit = compile_and_audit_c()
    print(f"[PASS] Compiled face_rec_iv.c with -frounding-math -fno-fast-math -ffp-contract=off")
    print(f"       objdump -d FMA count = {audit['fma_instruction_count']} (ZERO FMA verified!)")

    S = None
    if args.skip_export and DAG_BIN.is_file():
        dag_info = {
            "reused": True,
            "bytes": DAG_BIN.stat().st_size,
            "sha256": sha256_file(DAG_BIN),
        }
        print(f"[INFO] Reusing existing {DAG_BIN} ({dag_info['bytes']:,} bytes, sha256={dag_info['sha256'][:16]}...)")
    else:
        print("Building face DAG in exact Q and exporting exact-Q + 80-dps mpmath.iv binary...")
        S = fr.build(str(CENSUS_PATH))
        dag_info = export_dag_binary(S, DAG_BIN)
        print(f"[PASS] Exported {DAG_BIN.name}: M={dag_info['M']}, E={dag_info['E']} "
              f"({dag_info['exact_f64_edges']} exact binary64 edges, {dag_info['bytes']:,} bytes, {dag_info['export_seconds']}s)")

    # Main production run
    samples_tsv = SCRATCH / "face_rec_samples.tsv"
    print(f"\nRunning hardware-directed-rounding C bridge to N_max = {args.n_max:,} (p_max = {2*args.n_max:,})...")
    main_sum = run_c_engine(DAG_BIN, args.n_max, samples_tsv)
    print(f"  {main_sum['stderr']}")
    print(f"[PASS] C bridge finished in {main_sum['wall_seconds']}s ({args.n_max / max(main_sum['wall_seconds'], 1e-6):.1f} steps/s)!")
    print(f"       Continuous intervals [2k, 2k+2] certified: {main_sum['cont_pass_count']:,} / {main_sum['cont_intervals_total']:,} "
          f"(failures = {main_sum['cont_fail_count']})")
    print(f"       Global min continuous M_true lower bound on [2, {2*args.n_max:,}]: "
          f"{main_sum['min_M_cont_lo']:.15f} (on [{main_sum['min_M_cont_interval_p_lo']}, {main_sum['min_M_cont_interval_p_lo']+2}])")
    print(f"       Exact M_1sh(2n) zero crossing: positive at p={main_sum['last_M1sh_pos_even_p']}, "
          f"negative at p={main_sum['first_M1sh_neg_even_p']}!")
    print(f"       Max relative interval width: E_tilde={main_sum['max_rel_width_E']:.3e}, J6_tilde={main_sum['max_rel_width_J6']:.3e}")
    print(f"       Min normal values: E_tilde_lo={main_sum['min_E_tilde_lo']:.3e}, J6_tilde_lo={main_sum['min_J6_tilde_lo']:.3e}")

    assert main_sum["cont_fail_count"] == 0, f"Continuous certification failed at p={main_sum['first_cont_fail_p_lo']}!"
    assert main_sum["cont_pass_count"] == args.n_max - 1

    samples = load_tsv_samples(samples_tsv)

    # CROSS-CHECK 1: Exact Q enclosure against ALL 101 McCullough moments mu_0..mu_100
    mu_csv = load_moments_csv()
    max_rw_mu_0_100 = 0.0
    for n in range(101):
        row = samples[n]
        exact_tilde = mu_csv[n] / Fraction(1 << n)
        lo_q = Fraction(row["E_tilde_lo"])
        hi_q = Fraction(row["E_tilde_hi"])
        assert lo_q <= exact_tilde <= hi_q, (
            f"EXACT ENCLOSURE VIOLATION at n={n}: lo={row['E_tilde_lo']} exact={float(exact_tilde)} hi={row['E_tilde_hi']}"
        )
        max_rw_mu_0_100 = max(max_rw_mu_0_100, row["rel_width_E"])
    print(f"\n[PASS] Cross-check 1: LITERAL EXACT-Q ENCLOSURE lo <= mu_n/2^n <= hi for ALL 101 McCullough moments (n=0..100)!")
    print(f"       Max relative width on n=0..100: {max_rw_mu_0_100:.3e}")

    # CROSS-CHECK 2: Exact Q enclosure against ALL 21 exact theta_6^(2n+2) & J_6(2n) (n=0..20)
    th6_rec = json.loads(THETA6_EXACT_JSON.read_text(encoding="utf-8"))
    max_rw_j6_0_20 = 0.0
    for r in th6_rec["rows_n_0_to_20"]:
        n = r["n"]
        j6_exact_tilde = Fraction(int(r["J6_2n_num"]), int(r["J6_2n_den"])) / Fraction(1 << n)
        th6_exact = Fraction(int(r["theta6_p_num"]), int(r["theta6_p_den"]))
        row_n = samples[n]
        row_np1 = samples[n + 1]
        assert Fraction(row_n["J6_tilde_lo"]) <= j6_exact_tilde <= Fraction(row_n["J6_tilde_hi"]), (
            f"J6 exact enclosure violated at n={n}!"
        )
        assert Fraction(row_np1["th6_lo"]) <= th6_exact <= Fraction(row_np1["th6_hi"]), (
            f"theta_6 exact enclosure violated at p={2*n+2}!"
        )
        max_rw_j6_0_20 = max(max_rw_j6_0_20, row_n["rel_width_J6"])
    print(f"[PASS] Cross-check 2: LITERAL EXACT-Q ENCLOSURE for ALL 21 exact J_6(2n) & theta_6^(2n+2) (n=0..20, p=2..42)!")
    print(f"       Max relative width on J6 (n=0..20): {max_rw_j6_0_20:.3e}")

    # CROSS-CHECK 3: Compare against ALL 25 rungs of Paper #5 PT-MCMC bridge (p in [2, 10000])
    pt_data = json.loads(PT_BRIDGE_JSON.read_text(encoding="utf-8"))
    pt_table_comp = []
    print("\nCross-check 3: Directed-Rounding C Exact Bridge vs Paper #5 PT-MCMC (all 25 rungs p=2..10000):")
    print(f"  {'p':>6} | {'E_p/E_{p-2} (C)':>15} | {'theta_6 (C)':>12} | {'M_1sh (C)':>12} | {'M_true (C)':>12} | {'z(th6)':>7} | {'z(Mt)':>7}")
    for pt in pt_data["table"]:
        p = int(round(pt["p"]))
        n = p // 2
        row = samples[n]
        re_mid = 0.5 * (row["ratio_lo"] + row["ratio_hi"])
        th_mid = 0.5 * (row["th6_lo"] + row["th6_hi"])
        m1_mid = 0.5 * (row["M1sh_lo"] + row["M1sh_hi"])
        mt_mid = 0.5 * (row["Mtrue_lo"] + row["Mtrue_hi"])
        z_th = (pt["theta_6"] - th_mid) / pt["theta_6_se"]
        z_mt = (pt["margin_true"] - mt_mid) / pt["margin_true_se"]
        z_re = (pt["Ep_over_Epm2"] - re_mid) / pt["Ep_over_Epm2_se"]
        print(f"  {p:6d} | {re_mid:15.10f} | {th_mid:12.8f} | {m1_mid:+12.8f} | {mt_mid:+12.8f} | {z_th:+7.2f} | {z_mt:+7.2f}")
        pt_table_comp.append({
            "p": p,
            "Ep_over_Epm2_iv": [row["ratio_lo"], row["ratio_hi"]],
            "theta6_iv": [row["th6_lo"], row["th6_hi"]],
            "M1sh_iv": [row["M1sh_lo"], row["M1sh_hi"]],
            "Mtrue_iv": [row["Mtrue_lo"], row["Mtrue_hi"]],
            "M_cont_prev_lo": row["M_cont_prev_lo"],
            "pt_mc_theta6": pt["theta_6"],
            "pt_mc_Mtrue": pt["margin_true"],
            "z_Ep_over_Epm2": round(z_re, 3),
            "z_theta6": round(z_th, 3),
            "z_Mtrue": round(z_mt, 3),
        })

    # Asymptotic convergence check at p = 200, 1000, 10000, 50000, 100000, ...
    theta6_inf = 775607743029880384086470706 / 6302523225223689273758408905
    Mtrue_inf = (24.0 / 25.0) * (theta6_inf - 1.0 / 12.0)
    print(f"\nMilestone table & asymptotic convergence (exact theta_6(inf)={theta6_inf:.10f}, M_true(inf)={Mtrue_inf:.10f}):")
    print(f"  {'p':>8} | {'theta_6_lo':>13} | {'M_1sh_hi':>12} | {'M_true_lo':>13} | {'M_cont_lo':>13} | {'rw(E)':>9} | {'rw(J6)':>9}")
    milestones = []
    for p in (200, 692, 694, 696, 698, 700, 1000, 10000, 20000, 40000, 50000, 60000, 80000, 100000, 150000, 200000, 250000, 300000, 500000, 1000000):
        n = p // 2
        if n in samples:
            r = samples[n]
            print(f"  {p:8d} | {r['th6_lo']:13.10f} | {r['M1sh_hi']:+12.8f} | {r['Mtrue_lo']:+13.10f} | "
                  f"{r['M_cont_prev_lo']:+13.10f} | {r['rel_width_E']:9.2e} | {r['rel_width_J6']:9.2e}")
            milestones.append({
                "p": p,
                "theta6_iv": [r["th6_lo"], r["th6_hi"]],
                "M1sh_iv": [r["M1sh_lo"], r["M1sh_hi"]],
                "Mtrue_iv": [r["Mtrue_lo"], r["Mtrue_hi"]],
                "M_cont_prev_lo": r["M_cont_prev_lo"],
                "rel_width_E": r["rel_width_E"],
                "rel_width_J6": r["rel_width_J6"],
                "E_tilde_lo": r["E_tilde_lo"],
                "J6_tilde_lo": r["J6_tilde_lo"],
            })

    # NEGATIVE CONTROLS (ALL 4 MUST FAIL CLOSED!)
    print("\nRunning 4 deliberate negative controls (ALL MUST FAIL CLOSED!):")
    nc_tsv = SCRATCH / "_nc_tmp.tsv"

    # NC-1: Drop J6 (single-shell only) up to N=500 (p=1000) -> MUST fail above p ~ 698!
    nc1 = run_c_engine(DAG_BIN, 500, nc_tsv, ["--drop-j6"])
    assert nc1["cont_fail_count"] > 0 and 690 <= nc1["first_cont_fail_p_lo"] <= 706, f"NC-1 unexpected: {nc1}"
    print(f"  [PASS] NC-1 (--drop-j6): single-shell fails closed starting at interval "
          f"[{nc1['first_cont_fail_p_lo']}, {nc1['first_cont_fail_p_lo']+2}] ({nc1['cont_fail_count']} failed intervals up to p=1000)")

    # NC-2: Multiply a_{24,p} threshold by 0.95 up to N=1000 (p=2000) -> MUST fail closed!
    nc2 = run_c_engine(DAG_BIN, 1000, nc_tsv, ["--a-scale", "0.95"])
    assert nc2["cont_fail_count"] > 0, f"NC-2 failed to catch 0.95 threshold!"
    print(f"  [PASS] NC-2 (--a-scale 0.95): reduced threshold fails closed starting at interval "
          f"[{nc2['first_cont_fail_p_lo']}, {nc2['first_cont_fail_p_lo']+2}] (min M_cont_lo = {nc2['min_M_cont_lo']:+.6f} < 0)")

    # NC-3: Halve J6 (--j6-scale 0.5 -> theta_6_inf = 0.0615 < 1/12) up to N=5000 (p=10000) -> MUST fail closed!
    nc3 = run_c_engine(DAG_BIN, 5000, nc_tsv, ["--j6-scale", "0.5"])
    assert nc3["cont_fail_count"] > 0, f"NC-3 failed to catch halved theta_6!"
    print(f"  [PASS] NC-3 (--j6-scale 0.5, theta_6 < 1/12): fails closed starting at interval "
          f"[{nc3['first_cont_fail_p_lo']}, {nc3['first_cont_fail_p_lo']+2}] (min M_cont_lo = {nc3['min_M_cont_lo']:+.6f} < 0)")

    # NC-4: Perturb one top edge coefficient downward by 1% in corrupted DAG -> MUST violate exact Q mu_n enclosure!
    if S is None:
        S = fr.build(str(CENSUS_PATH))
    # Corrupt the last edge (one of the two edges entering top_idx!) by 0.99
    export_dag_binary(S, DAG_CORRUPT_BIN, corrupt_edge_idx=sum(len(l) for l in S["links"]) - 1, corrupt_scale=0.99)
    nc4 = run_c_engine(DAG_CORRUPT_BIN, 20, nc_tsv)
    nc4_samples = load_tsv_samples(nc_tsv)
    nc4_caught = False
    nc4_first_viol_n = None
    for n in range(21):
        exact_tilde = mu_csv[n] / Fraction(1 << n)
        if not (Fraction(nc4_samples[n]["E_tilde_lo"]) <= exact_tilde <= Fraction(nc4_samples[n]["E_tilde_hi"])):
            nc4_caught = True
            nc4_first_viol_n = n
            break
    assert nc4_caught, "NC-4 failed to detect corrupted edge coefficient!"
    print(f"  [PASS] NC-4 (1% downward perturbation on top edge): immediately caught by exact-Q mu_n enclosure at n={nc4_first_viol_n}!")

    # Clean up temporary negative-control files
    nc_tsv.unlink(missing_ok=True)
    DAG_CORRUPT_BIN.unlink(missing_ok=True)

    assert "scipy" not in sys.modules, "SciPy must NOT be loaded!"
    receipt = {
        "mission": "C2.2",
        "dependency_tier": "Tier C (307-Hole-Census-Backed, Zero-MC; McCullough Prop. 4: |Co_0| + 21 stabilizer upper bounds g_0(P) <= g(P))",
        "zero_scipy": True,
        "zero_monte_carlo": True,
        "compiler_audit": audit,
        "dag_export": dag_info,
        "c_engine_summary": main_sum,
        "continuous_certified_range": [2.0, float(2 * args.n_max)],
        "union_with_c1_range": [0.0, float(2 * args.n_max)],
        "range_note": (
            f"Standalone face_rec_iv certifies [2.0, {2 * args.n_max:.1f}] via {args.n_max - 1:,} intervals "
            "[2k, 2k+2] (k = 1..N_max-1); (0, 2] is certified separately by Mission C1 "
            "(certify_mccullough_cont_80dps.py) and unconditionally by Paper #4 Theorem 3(b)."
        ),
        "exact_q_enclosure_checks": {
            "mccullough_mu_0_to_100_all_enclosed": True,
            "max_rel_width_E_n_0_to_100": max_rw_mu_0_100,
            "theta6_exact_q_n_0_to_20_all_enclosed": True,
            "max_rel_width_J6_n_0_to_20": max_rw_j6_0_20,
        },
        "asymptotic_reference": {
            "theta6_inf_exact": theta6_inf,
            "Mtrue_inf_exact": Mtrue_inf,
            "M1sh_inf_exact": -0.08,
        },
        "milestones": milestones,
        "pt_mcmc_bridge_25_rungs_comparison": pt_table_comp,
        "negative_controls": {
            "nc1_drop_j6": {
                "first_cont_fail_p_lo": nc1["first_cont_fail_p_lo"],
                "cont_fail_count_to_1000": nc1["cont_fail_count"],
                "passed": True,
            },
            "nc2_a_scale_0p95": {
                "first_cont_fail_p_lo": nc2["first_cont_fail_p_lo"],
                "min_M_cont_lo": nc2["min_M_cont_lo"],
                "passed": True,
            },
            "nc3_j6_scale_0p5": {
                "first_cont_fail_p_lo": nc3["first_cont_fail_p_lo"],
                "min_M_cont_lo": nc3["min_M_cont_lo"],
                "passed": True,
            },
            "nc4_corrupt_top_edge_0p99": {
                "first_exact_q_enclosure_violation_n": nc4_first_viol_n,
                "passed": True,
            },
            "all_passed": True,
        },
        "total_wall_seconds": round(time.time() - t_all, 3),
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL CHECKS & NEGATIVE CONTROLS PASSED! Saved receipt: {OUT_RECEIPT} (total={receipt['total_wall_seconds']}s)")


if __name__ == "__main__":
    main()
