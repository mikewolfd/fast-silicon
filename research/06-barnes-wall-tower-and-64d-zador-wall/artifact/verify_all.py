#!/usr/bin/env python3
"""
Tier-2 Deterministic + High-Precision Verification Suite for Paper #6.

Default (~116 s, requires mpmath + C compiler for split-WE check):
  python3 research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_all.py

With heavy 85-dps / 100-215-dps zero-MC interval re-certification (~45-60 min):
  python3 research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_all.py --cert-heavy
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"


def run_step(cmd, label):
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    proc = subprocess.run(cmd, cwd=str(BASE), env=env, capture_output=True, text=True, check=False)
    dt = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        print(f"[FAIL] {label} ({dt}s)\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"  [PASS] {label:42s} | {dt:6.2f} s", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert-heavy", action="store_true", help="Also replay 100-215-dps BW_128 tower and 85-dps 2-shell BW_64 (~45-60 min)")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print("=== PAPER #6 FULL DETERMINISTIC VERIFICATION SUITE ===", flush=True)
    rec = {"cert_heavy": args.cert_heavy, "steps": {}}

    rec["steps"]["verify_stdlib"] = run_step([sys.executable, "-S", "-B", str(BASE / "verify_stdlib.py")], "Tier-1 pure-stdlib zero-float (7/7 modules)")
    rec["steps"]["benchmarks_50dps"] = run_step([sys.executable, str(BASE / "ordentlich_liu_benchmarks_50dps.py")], "50-dps saddle CS + Ordentlich + Liu bounds")
    rec["steps"]["bw64_cross_pairs"] = run_step([sys.executable, str(BASE / "track1_exact_cross_pairs.py")], "BW_64 7-design proof & (R_32, R_48) pairs")
    rec["steps"]["ne64_n64_zero_mc_85dps"] = run_step([sys.executable, str(BASE / "ne64_zero_mc_lb.py")], "85-dps zero-MC Ne_64 & N_64^(2) bounds")
    rec["steps"]["nondiag_oracle_parity"] = run_step([sys.executable, str(BASE / "test_oracle_parity.py")], "8/8 non-diagonal C CVP oracle parity")
    rec["steps"]["blk4_oracle_parity"] = run_step([sys.executable, str(BASE / "run_fs_bu8c.py"), "--parity-only"], "BW_64 blk4 vs blk2/full-dense C CVP parity")

    # Clean duplicate emitted JSONs/compiled binaries from BASE while keeping canonical receipts/ and source files
    for tmp in [
        "benchmarks_50dps.json",
        "bw64_exact_shell_and_cross_pairs.json",
        "librm26_split_we.so",
        "libcvp64_nondiag.so",
        "libcvp64_ref.so",
        "libbw32_blk2_cvp.so",
        "libbw64_blk4_cvp.so",
        "libvar_cvp64.so",
    ]:
        p = BASE / tmp
        if p.exists():
            p.unlink()

    if args.cert_heavy:
        rec["steps"]["bw128_zero_mc_115dps"] = run_step([sys.executable, str(BASE / "bw128_zero_mc_lb.py")], "115-dps zero-MC BW_128 & all-m tower")
        rec["steps"]["bw64_2shell_85dps"] = run_step([sys.executable, str(BASE / "bw64_2shell_85dps.py")], "85-dps 2-shell R_32+R_48 zero-MC BW_64")
        for tmp in ["bw128_zero_mc_lb_receipt.json", "track1_2shell_85dps_receipt.json"]:
            p = BASE / tmp
            if p.exists():
                p.unlink()

    rec["total_sec"] = round(time.perf_counter() - t_all, 2)
    rec["all_passed"] = True
    out = RECEIPTS / "verify_all_receipt.json"
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nALL TIER-2 CHECKS PASSED in {rec['total_sec']} s! Receipt: {out}", flush=True)


if __name__ == "__main__":
    main()
