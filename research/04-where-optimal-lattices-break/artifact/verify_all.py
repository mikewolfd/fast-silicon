#!/usr/bin/env python3
"""
Unified Reproducibility Suite for Paper #4:
"Where Optimal Lattices Break"

Runs:
  1. `python3 -S -B verify_stdlib.py` (8 zero-float pure-stdlib checks: E_8, BW_16, BW_32,
     L_5 cosets & exact |Aut(L_5)| = 10,158,080 / Sym^2_0 = D_0(31) (+) O(496),
     Lambda_24 exact p -> inf Case A deep-hole limit & pure-Q U_12/U_16 branching, and
     narrow-sense sister twin L_5^(x^5) non-isometry & isospectrality)
  2. `p3_symbolic_theorem_verify.py` (exact SymPy Universal Multi-Shell L^p Theorem)
  3. `p3_a2_z2_verify.py` (50-dps A_2 direct polygon check)
  4. `p3_e8_continuous_and_exact_table.py` (45-digit certified p_*(E_8))
  5. `p3_leech_lp_certify.py` (50-dps zero-MC Brunn-Minkowski Lambda_24 baseline p in (0, 34.0])
  6. `audit_hnf_and_invariants.py` (exact 32x32 SymPy HNF det(B_5)=2^43 + independent U@B_5 check)

Pass `--fast` to skip steps 5-6 (completes in ~25s).
Pass `--cert50` to also run the heavy Tier-2B 50-dps zero-MC certification suite
`certify_50dps_zero_mc.py` (~1-4 min: Lambda_24 radial (0, 41.5] & G in [0.065652, 0.066484],
BW_32 G >= 0.064854, 2-line covering bounds, zero-truncation G upper bounds, and 32D Poisson barrier).
Pass `--cert80` to also run the Tier-2C 80-dps zero-MC solid-harmonic certification suite
`certify_leech_59_80dps.py` (~5-6 min: U_12+U_16 extension of Lambda_24 to (0, 59.0] and
G(Lambda_24) <= 0.06618729).
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def run_step(name, cmd):
    t0 = time.perf_counter()
    print(f"\n--- [{name}] ---")
    subprocess.run(cmd, cwd=str(HERE), check=True)
    dt = round(time.perf_counter() - t0, 3)
    print(f"[DONE] {name} ({dt:.2f}s)")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="Skip 26s Leech baseline and 31s HNF audit")
    ap.add_argument("--cert50", action="store_true", help="Also run Tier-2B 50-dps certifier (~1-4 min)")
    ap.add_argument("--cert80", action="store_true", help="Also run Tier-2C 80-dps U_12+U_16 Leech certifier (~5-6 min)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    py = sys.executable
    timings = {}
    timings["verify_stdlib"] = run_step("1. Pure-stdlib zero-float suite (8 checks)", [py, "-S", "-B", "verify_stdlib.py"])
    timings["p3_symbolic"] = run_step("2. SymPy Universal L^p Curvature Theorem", [py, "p3_symbolic_theorem_verify.py"])
    timings["p3_a2_50dps"] = run_step("3. 50-dps A_2 direct polygon check", [py, "p3_a2_z2_verify.py"])
    timings["p3_e8_pstar"] = run_step("4. 45-digit certified p_*(E_8)", [py, "p3_e8_continuous_and_exact_table.py"])
    if not args.fast:
        timings["p3_leech_50dps"] = run_step("5. 50-dps zero-MC Leech Lambda_24 baseline", [py, "p3_leech_lp_certify.py"])
        timings["h1_l5_hnf_audit"] = run_step("6. SymPy 32x32 HNF & independent U@B_5 audit of L_5", [py, "audit_hnf_and_invariants.py"])
    if args.cert50:
        timings["certify_50dps_zero_mc"] = run_step(
            "7. Tier-2B 50-dps zero-MC suite (Lambda_24 (0, 41.5], BW_32 G_lb, 32D covering & G_ub)",
            [py, "certify_50dps_zero_mc.py"],
        )
    if args.cert80:
        timings["certify_leech_59_80dps"] = run_step(
            "8. Tier-2C 80-dps zero-MC U_12+U_16 Leech suite (Lambda_24 (0, 59.0] & G <= 0.06618729)",
            [py, "certify_leech_59_80dps.py"],
        )

    total = round(time.perf_counter() - t0, 3)
    mode_parts = ["fast" if args.fast else "full"]
    if args.cert50:
        mode_parts.append("cert50")
    if args.cert80:
        mode_parts.append("cert80")
    mode = "+".join(mode_parts)
    receipt = {"mode": mode, "timings_seconds": timings, "total_seconds": total, "status": "ALL_PASSED"}
    (HERE / "verify_all_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL PAPER #4 VERIFICATION CHECKS PASSED ({receipt['mode']}) in {total:.2f}s!")


if __name__ == "__main__":
    main()
