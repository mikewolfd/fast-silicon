#!/usr/bin/env python3
"""Tier-2 High-Volume NumPy Verification for Paper #8.

Verifies:
1. Theorem 1 (Sharp Softmax TV Envelope Phi(alpha, Delta_z)):
   - 15,000 NumPy softmax TV perturbation trials (5,000 random distributions x 3 modes:
     continuous uniform, extreme binary +/- Delta_z, uniform +Delta_z).
   - Exact 2-point attainment across a 49-point (alpha, Delta_z) grid.
2. Theorem 1 Part 2 (Gated Attention Output Perturbation Bound):
   - 2,000 NumPy trials with random sigmoid gates sigma(g_t), value perturbations Delta_V,
     and logit perturbations Delta_z.
3. Emits `artifact/receipts/verify_all_receipt.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


def exact_phi_tv(alpha: float, delta_z: float) -> float:
    if alpha <= 0.0 or delta_z <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return math.tanh(0.5 * delta_z)
    a = math.exp(delta_z)
    b = math.exp(-delta_z)
    d = a - b

    c0 = (1.0 - alpha) + alpha * b
    x1 = min(alpha, max(0.0, (math.sqrt(a * c0) - c0) / d))
    f1 = (a * x1) / (c0 + d * x1) - x1

    c1 = (1.0 - alpha) + alpha * a
    y2 = min(alpha, max(0.0, (c1 - math.sqrt(b * c1)) / d))
    g2 = y2 * (1.0 - b / (c1 - d * y2))
    return max(f1, g2)


def verify_theorem1_numpy(seed: int = 20261209) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_dist = 5000  # 5000 x 3 modes = 15,000 TV trials
    max_tv_violation = -1.0
    max_tv_ratio = 0.0
    n_tv_trials = 0

    for _ in range(n_dist):
        n_vis = int(rng.integers(2, 32))
        n_txt = int(rng.integers(1, 32))
        z = rng.normal(0.0, 2.0, size=n_vis + n_txt)
        p = np.exp(z - np.max(z))
        p /= np.sum(p)
        alpha = float(np.sum(p[:n_vis]))
        dz = float(rng.uniform(0.05, 4.5))
        bound = exact_phi_tv(alpha, dz)

        for mode in range(3):
            n_tv_trials += 1
            if mode == 0:
                delta = rng.uniform(-dz, dz, size=n_vis)
            elif mode == 1:
                delta = np.where(rng.random(n_vis) < 0.5, dz, -dz)
            else:
                delta = np.full(n_vis, dz)
            z2 = z.copy()
            z2[:n_vis] += delta
            p2 = np.exp(z2 - np.max(z2))
            p2 /= np.sum(p2)
            tv = 0.5 * float(np.sum(np.abs(p2 - p)))
            viol = tv - bound
            if viol > max_tv_violation:
                max_tv_violation = viol
            if bound > 1e-12:
                max_tv_ratio = max(max_tv_ratio, tv / bound)

    worst_tightness_gap = 0.0
    n_tightness_pts = 0
    for alpha in (0.005, 0.02, 0.1, 0.25, 0.5, 0.85, 1.0):
        for dz in (0.05, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0):
            n_tightness_pts += 1
            bound = exact_phi_tv(alpha, dz)
            a, b = math.exp(dz), math.exp(-dz)
            d = a - b
            nonvis = max(0.0, 1.0 - alpha)

            c0 = nonvis + alpha * b
            x1 = min(alpha, max(0.0, (math.sqrt(a * c0) - c0) / d))
            p_base1 = np.array([x1, alpha - x1, nonvis], dtype=np.float64)
            w_pert1 = np.array([x1 * a, (alpha - x1) * b, nonvis], dtype=np.float64)
            tv1 = 0.5 * float(np.sum(np.abs(w_pert1 / np.sum(w_pert1) - p_base1)))

            c1 = nonvis + alpha * a
            y2 = min(alpha, max(0.0, (c1 - math.sqrt(b * c1)) / d))
            p_base2 = np.array([alpha - y2, y2, nonvis], dtype=np.float64)
            w_pert2 = np.array([(alpha - y2) * a, y2 * b, nonvis], dtype=np.float64)
            tv2 = 0.5 * float(np.sum(np.abs(w_pert2 / np.sum(w_pert2) - p_base2)))

            worst_tightness_gap = max(worst_tightness_gap, abs(bound - max(tv1, tv2)))

    n_gated_trials = 2000
    max_gated_violation = -1.0
    max_gated_ratio = 0.0
    for _ in range(n_gated_trials):
        n_vis, n_txt, dim = 12, 12, 32
        z = rng.normal(0.0, 1.5, size=n_vis + n_txt)
        v = rng.normal(0.0, 1.0, size=(n_vis + n_txt, dim))
        g_sig = 1.0 / (1.0 + np.exp(-rng.normal(0.0, 2.0, size=dim)))
        g_inf = float(np.max(g_sig))

        dz = float(rng.uniform(0.05, 2.5))
        dv = float(rng.uniform(0.05, 1.5))
        z2 = z.copy()
        z2[:n_vis] += rng.uniform(-dz, dz, size=n_vis)
        v2 = v.copy()
        dirs = rng.normal(0.0, 1.0, size=(n_vis, dim))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
        v2[:n_vis] += dirs * rng.uniform(0.0, dv, size=(n_vis, 1))
        m_v = max(
            float(np.max(np.linalg.norm(v, axis=-1))),
            float(np.max(np.linalg.norm(v2, axis=-1))),
        )

        p1 = np.exp(z - np.max(z))
        p1 /= np.sum(p1)
        p2 = np.exp(z2 - np.max(z2))
        p2 /= np.sum(p2)
        y1 = g_sig * (p1 @ v)
        y2 = g_sig * (p2 @ v2)
        diff = float(np.linalg.norm(y1 - y2))
        alpha1 = float(np.sum(p1[:n_vis]))
        alpha2 = float(np.sum(p2[:n_vis]))
        rhs = g_inf * (alpha2 * dv + 2.0 * m_v * exact_phi_tv(alpha1, dz))
        viol = diff - rhs
        if viol > max_gated_violation:
            max_gated_violation = viol
        if rhs > 1e-12:
            max_gated_ratio = max(max_gated_ratio, diff / rhs)

    passed = bool(
        max_tv_violation <= 1e-12
        and worst_tightness_gap <= 1e-12
        and max_gated_violation <= 1e-12
    )
    return {
        "n_tv_trials": n_tv_trials,
        "max_tv_violation": max_tv_violation,
        "max_tv_ratio_observed": round(max_tv_ratio, 6),
        "n_tightness_grid_points": n_tightness_pts,
        "worst_tightness_gap": worst_tightness_gap,
        "n_gated_output_trials": n_gated_trials,
        "max_gated_output_violation": max_gated_violation,
        "max_gated_output_ratio_observed": round(max_gated_ratio, 6),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-2 NumPy Monte Carlo verifier for Theorem 1 TV envelope and gated output bound."
    )
    parser.add_argument(
        "--check",
        "--no-write",
        dest="check_only",
        action="store_true",
        help="Read-only audit: verify parity against committed receipt without modifying disk.",
    )
    args = parser.parse_args()

    this_file = Path(__file__).resolve()
    t1 = verify_theorem1_numpy(seed=20261209)
    receipt = {
        "verifier": "verify_all.py",
        "numpy_version": np.__version__,
        "theorem1_numpy_monte_carlo": t1,
        "all_passed": bool(t1["passed"]),
    }
    receipts_dir = this_file.parent / "receipts"
    out_path = receipts_dir / "verify_all_receipt.json"
    assert receipt["all_passed"], "Tier-2 NumPy verification failed!"
    if args.check_only:
        if not out_path.is_file():
            sys.stderr.write(f"[FAIL] Missing committed receipt: {out_path}\n")
            sys.exit(1)
        committed = json.loads(out_path.read_text(encoding="utf-8"))
        # Exact parity on all verification metrics (and all_passed)
        if committed.get("theorem1_numpy_monte_carlo") != receipt["theorem1_numpy_monte_carlo"] or committed.get("all_passed") != receipt["all_passed"]:
            sys.stderr.write("[FAIL] verify_all_receipt.json drifted from recomputed receipt!\n")
            sys.exit(1)
        print(json.dumps(receipt, indent=2))
        print("[PASS] --check verified exact parity with committed verify_all_receipt.json (read-only).")
        return

    receipts_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
