#!/usr/bin/env python3
"""
Deterministic + 50-Digit Class B Master Verifier for Paper #5:
  "Crystallization Beyond E_8: Unconditional Periodic Local Optimality of BW_16
   and Lambda_24 and the Complete All-p L^p Phase Diagram"

Usage:
  python3 research/05-crystallization-beyond-e8/artifact/verify_all.py

Runs (~1 min on CPU, <= 2 cores):
  [1] Pure-stdlib zero-float Class A core (python3 -S -B verify_stdlib.py).
  [2] Hardware directed-rounding C self-tests (compiles bw16_cert_iv.c and
      chol_fe_upward.c + chol_fe_kernel.c with -frounding-math -fno-fast-math
      -ffp-contract=off into a temp directory, verifies 0 FMA instructions on BOTH
      shared libraries via objdump -d, scalar + AArch64 NEON FE_UPWARD/FE_DOWNWARD
      liveness, and bit-for-bit equality of fast 3-fesetround NEON kernel vs scalar
      reference across n in {2, 13, 24}).
  [3] Live 50-dps mpmath.iv spherical 6-design BW_16 full punctured ball
      (0 < ||k|| <= 3/10 Taylor + overlapping concave annulus [3/10, 47/100];
      rejects annulus-only near k=0 and fake r=50/100).
  [4] Live 50-dps mpmath.iv spherical 11-design Leech ball + annulus
      (r_1 = 1.15 zero-MC / 1.16 CVP; rejects fake r_0 = 1.20).
  [5] Live 50-dps mpmath.iv Co_3 Dawson-Sankoff zero-MC bound on theta_6 & eta_6
      (552 = 2*276 equiangular lines; theta_6 < 12/125, eta_6 < 43/1000; rejects 1/100).
  [6] Live 50-dps mpmath.iv extended Leech L^p certification on (0, 44.0] (with R_4 pairs,
      58 boxes incl. kappa_p/p > 0 on (0, 0.01]) and (0, 40.5] (zero pair counts, 53 boxes).
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent


def run_step(title, cmd, cwd=None):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88, flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(cwd or HERE), check=True)
    dt = time.time() - t0
    print(f"[PASS] {title} ({dt:.2f}s)", flush=True)
    return dt


def verify_c_hardware_fenv():
    print("\n" + "=" * 88)
    print("[2] COMPILING & TESTING HARDWARE FE_UPWARD/FE_DOWNWARD C VERIFIERS (0 FMA)")
    print("=" * 88, flush=True)
    t0 = time.time()
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler found on PATH.")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        bw_lib_path = tmp_p / f"libbw16_cert_iv{ext}"
        subprocess.run(
            [
                cc, "-O3", "-Wall", "-Wextra", "-Werror",
                "-frounding-math", "-fno-fast-math", "-ffp-contract=off",
                "-fPIC", shared_flag, str(HERE / "bw16_cert_iv.c"),
                "-o", str(bw_lib_path), "-lm",
            ],
            check=True,
        )
        lib_bw = ctypes.CDLL(str(bw_lib_path))
        lib_bw.bw16_fenv_self_test.restype = ctypes.c_int
        assert lib_bw.bw16_fenv_self_test() == 1, "bw16_fenv_self_test FAILED!"
        print("  [PASS] bw16_cert_iv.c: scalar + NEON FE_UPWARD & FE_DOWNWARD self-test PASSED!")

        chol_obj = tmp_p / "chol_fe_upward.o"
        kern_obj = tmp_p / "chol_fe_kernel.o"
        chol_lib_path = tmp_p / f"libchol_fe_upward{ext}"
        subprocess.run(
            [cc, "-O2", "-frounding-math", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-c", str(HERE / "chol_fe_upward.c"), "-o", str(chol_obj)],
            check=True,
        )
        subprocess.run(
            [cc, "-O3", "-frounding-math", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-c", str(HERE / "chol_fe_kernel.c"), "-o", str(kern_obj)],
            check=True,
        )
        subprocess.run(
            [cc, shared_flag, str(chol_obj), str(kern_obj), "-o", str(chol_lib_path), "-lm"],
            check=True,
        )

        # Verify 0 FMA instructions on BOTH shared libraries if objdump is available
        objdump = shutil.which("objdump")
        if objdump:
            for lbl, lib_p in (("libbw16_cert_iv", bw_lib_path), ("libchol_fe_upward", chol_lib_path)):
                dis = subprocess.run([objdump, "-d", str(lib_p)], capture_output=True, text=True, check=True).stdout
                fma_hits = re.findall(r"\b(?:fmadd|fmsub|fmla|fmls|fnmadd|fnmsub)\b", dis)
                assert len(fma_hits) == 0, f"Unexpected FMA instructions in {lbl}: {fma_hits[:5]}"
                print(f"  [PASS] {lbl}: objdump -d verified 0 FMA instructions!")

        import numpy as np
        lib_fe = ctypes.CDLL(str(chol_lib_path))
        lib_fe.fe_upward_liveness_diff.restype = ctypes.c_double
        live_diff = lib_fe.fe_upward_liveness_diff()
        assert live_diff > 0.0, f"fe_upward_liveness_diff FAILED: {live_diff}"
        print(f"  [PASS] libchol_fe_upward: fe_upward_liveness_diff() = {live_diff:.3e} > 0!")

        lib_fe.chol_residual_fro_fe_upward.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        lib_fe.chol_residual_fro_fe_upward.restype = ctypes.c_double
        lib_fe.chol_residual_fro_fe_upward_ref.argtypes = lib_fe.chol_residual_fro_fe_upward.argtypes
        lib_fe.chol_residual_fro_fe_upward_ref.restype = ctypes.c_double

        # Exercise scalar-only (n=2), NEON + scalar tail (n=13), and full NEON 4x4 path (n=24)!
        rng = np.random.default_rng(20261207)
        for n_test in (2, 13, 24):
            L = np.tril(rng.uniform(0.1, 1.0, size=(n_test, n_test))) / 3.0
            L[np.arange(n_test), np.arange(n_test)] += 1.0 / 7.0
            L = np.ascontiguousarray(L, dtype=np.float64)
            B = np.ascontiguousarray(L @ L.T, dtype=np.float64)
            fro_fast = lib_fe.chol_residual_fro_fe_upward(
                n_test, B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            )
            fro_ref = lib_fe.chol_residual_fro_fe_upward_ref(
                n_test, B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            )
            assert fro_fast > 0.0 and fro_fast == fro_ref, f"FE_UPWARD mismatch at n={n_test}: fast={fro_fast}, ref={fro_ref}"
            print(f"  [PASS] libchol_fe_upward (n={n_test:2d}): fro_up = {fro_fast:.16e} > 0 (bit-equal to scalar ref!)")

    print(f"[PASS] Hardware directed-rounding C self-tests ({time.time() - t0:.2f}s)", flush=True)


def main():
    t_all = time.time()
    py = sys.executable

    run_step(
        "[1] PURE-STDLIB CLASS A ZERO-FLOAT MASTER VERIFIER",
        [py, "-S", "-B", str(HERE / "verify_stdlib.py")],
    )
    verify_c_hardware_fenv()

    # Run all four live 50-dps Class B verifiers cleanly without overwriting canonical receipts/
    run_step(
        "[3] LIVE 50-DPS SPHERICAL 6-DESIGN BW_16 FULL PUNCTURED BALL (0 < ||k|| <= 47/100)",
        [py, "-B", str(HERE / "certify_bw16_ball_6design_50dps.py"), "--no-write"],
    )
    run_step(
        "[4] LIVE 50-DPS SPHERICAL 11-DESIGN LEECH BALL + ANNULUS (r_1 = 1.15 ZERO-MC)",
        [py, "-B", str(HERE / "certify_leech_ball_11design_50dps.py")],
    )
    run_step(
        "[5] LIVE 50-DPS CO_3 DAWSON-SANKOFF ZERO-MC BOUND (theta_6 < 12/125, eta_6 < 43/1000)",
        [py, "-B", str(HERE / "stage2_dawson_sankoff_50dps.py")],
    )
    run_step(
        "[6] LIVE 50-DPS EXTENDED LEECH L^p CERTIFICATION ((0, 44.0] WITH R_4 PAIRS)",
        [py, "-B", str(HERE / "certify_leech_50dps_extended.py"), "--no-write"],
    )

    # Remove regenerated scratch copies in HERE (canonical copies live in receipts/)
    for tmp_json in (
        "ball_11design_50dps_receipt.json",
        "stage2_dawson_sankoff_50dps_receipt.json",
        "leech_50dps_extended_cert.json",
    ):
        p = HERE / tmp_json
        if p.exists():
            p.unlink()

    print("\n" + "=" * 88)
    print(f"ALL PAPER #5 CLASS A + CLASS B 50-DPS + C HARDWARE FENV CHECKS PASSED IN {time.time() - t_all:.2f}s!")
    print("=" * 88)


if __name__ == "__main__":
    main()
