#!/usr/bin/env python3
"""
Unified Zero-Dependency, Zero-Float Pure-Stdlib Verifier for Paper #6:
  The Barnes-Wall Quantizer Tower Beyond Dimension 32:
  All-m Strain Rigidity, Zero-Monte-Carlo Bounds from the Norm Spectrum,
  Bent-Strain Escape, and the 64D Zador-Poisson Floor.

Run with site-packages disabled and bytecode off:
  python3 -S -B research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_stdlib.py

Executes 7 modular zero-float pure-stdlib verifiers in isolated `python3 -S -B`
subprocesses, AST-audits each module for zero floating-point literals or float()
calls, and records a consolidated receipt in receipts/verify_stdlib_receipt.json.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"

MODULES = [
    ("bw64_hardened_and_192bit_zero_mc", "verify_64d_stdlib_hardened.py"),
    ("bw_tower_all_m_and_bw128", "verify_bw_tower_stdlib.py"),
    ("64d_zador_escape_bs64_ld_g6", "verify_64d_zador_escape_stdlib.py"),
    ("64d_delta6_schur_rigidity", "verify_64d_delta6_stdlib.py"),
    ("bw64_modular_theta_series", "track1_theta_check.py"),
    ("64d_nondiag_and_ne64_modular", "verify_fmp4_stdlib.py"),
    ("wave2d_ne64_exact_z_and_clifford", "verify_wave2d_stdlib.py"),
]


def audit_zero_floats_ast(path: Path) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    float_lits = 0
    float_calls = 0
    true_divs = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            float_calls += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            true_divs += 1
    return {
        "float_literals": float_lits,
        "float_calls": float_calls,
        "true_divisions_in_ast": true_divs,
    }


def main() -> int:
    t_all = time.perf_counter()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"

    summary = {
        "mode": "unified_zero_float_pure_stdlib",
        "python": sys.version.split()[0],
        "modules": {},
        "all_passed": False,
    }

    print("=== UNIFIED PAPER #6 PURE-STDLIB ZERO-FLOAT VERIFIER (`python3 -S -B`) ===", flush=True)
    for key, filename in MODULES:
        script = BASE / filename
        if not script.is_file():
            raise FileNotFoundError(f"Missing verifier module: {script}")
        ast_info = audit_zero_floats_ast(script)
        assert ast_info["float_literals"] == 0, f"{filename} has float literals: {ast_info}"
        assert ast_info["float_calls"] == 0, f"{filename} has float() calls: {ast_info}"

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-S", "-B", str(script)],
            cwd=str(BASE),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        if proc.returncode != 0:
            print(f"[FAIL] {key} ({filename}) exit={proc.returncode} in {elapsed_ms} ms", flush=True)
            print(proc.stdout[-2000:], flush=True)
            print(proc.stderr[-2000:], flush=True)
            return proc.returncode

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        summary["modules"][key] = {
            "script": filename,
            "pass": True,
            "elapsed_ms": elapsed_ms,
            "ast_audit": ast_info,
            "tail": tail,
        }
        print(f"  [PASS] {key:34s} | {elapsed_ms:5d} ms | {tail[:96]}", flush=True)

    # Archive freshly verified FMP-4 stdlib receipt into receipts/ before cleaning BASE
    fmp4_emitted = BASE / "verify_fmp4_stdlib_receipt.json"
    if fmp4_emitted.exists():
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        (RECEIPTS / "fmp4_verify_stdlib_receipt.json").write_text(fmp4_emitted.read_text())
        fmp4_emitted.unlink()

    # Clean up per-module scratch receipts emitted into BASE (archived canonicals live in receipts/)
    for emitted in [
        "verify_64d_stdlib_hardened_receipt.json",
        "verify_bw_tower_stdlib_receipt.json",
        "verify_64d_zador_escape_stdlib_receipt.json",
        "verify_64d_delta6_stdlib_receipt.json",
    ]:
        p = BASE / emitted
        if p.exists():
            p.unlink()

    total_ms = round((time.perf_counter() - t_all) * 1000)
    summary["total_ms"] = total_ms
    summary["all_passed"] = True
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out_path = RECEIPTS / "verify_stdlib_receipt.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL {len(MODULES)}/{len(MODULES)} ZERO-FLOAT PURE-STDLIB MODULES PASSED in {total_ms} ms! Receipt: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
