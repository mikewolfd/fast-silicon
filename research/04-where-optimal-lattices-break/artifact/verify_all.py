#!/usr/bin/env python3
"""
Unified Reproducibility Suite for Paper #4:
"Where Optimal Lattices Break"

Runs:
  1. `python3 -S verify_stdlib.py` (zero third-party deps, zero floats)
  2. `p3_symbolic_theorem_verify.py` (exact SymPy Universal Multi-Shell L^p Theorem)
  3. `p3_a2_z2_verify.py` (50-dps A_2 direct polygon check)
  4. `p3_e8_continuous_and_exact_table.py` (45-digit certified p_*(E_8))
  5. `p3_leech_lp_certify.py` (50-dps zero-MC Brunn-Minkowski Lambda_24 certification p in (0, 34.0])
  6. `audit_hnf_and_invariants.py` (exact 32x32 SymPy HNF det(B_5)=2^43 + independent U@B_5 check)

Pass `--fast` to skip steps 5-6 (completes in ~12s).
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
    ap.add_argument("--fast", action="store_true", help="Skip 26s Leech 50-dps and 31s HNF audit")
    args = ap.parse_args()

    t0 = time.perf_counter()
    py = sys.executable
    timings = {}
    timings["verify_stdlib"] = run_step("1. Pure-stdlib zero-float suite", [py, "-S", "verify_stdlib.py"])
    timings["p3_symbolic"] = run_step("2. SymPy Universal L^p Curvature Theorem", [py, "p3_symbolic_theorem_verify.py"])
    timings["p3_a2_50dps"] = run_step("3. 50-dps A_2 direct polygon check", [py, "p3_a2_z2_verify.py"])
    timings["p3_e8_pstar"] = run_step("4. 45-digit certified p_*(E_8)", [py, "p3_e8_continuous_and_exact_table.py"])
    if not args.fast:
        timings["p3_leech_50dps"] = run_step("5. 50-dps zero-MC Leech Lambda_24 L^p certification", [py, "p3_leech_lp_certify.py"])
        timings["h1_l5_hnf_audit"] = run_step("6. SymPy 32x32 HNF & independent U@B_5 audit of L_5", [py, "audit_hnf_and_invariants.py"])

    total = round(time.perf_counter() - t0, 3)
    receipt = {"mode": "fast" if args.fast else "full", "timings_seconds": timings, "total_seconds": total, "status": "ALL_PASSED"}
    (HERE / "verify_all_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL PAPER #4 VERIFICATION CHECKS PASSED ({receipt['mode']}) in {total:.2f}s!")


if __name__ == "__main__":
    main()
