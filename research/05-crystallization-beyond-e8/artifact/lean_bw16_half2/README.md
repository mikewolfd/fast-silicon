# Paper #5 Half-2 Pure-Kernel Lean 4.36 Canary Stack (`lean_bw16_half2`, `fs-qq05`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization, 67-shard manifest, 4-layer mechanical audit receipts, and fresh-context Blind Referee report for the **Paper #5 Half-2 ($BW_{16}$ Exterior Bloch--Hessian PSD) Phase-C Canary Stack (`fs-qq05`)**.

## Verification Status (`PHASE_C_CANARY_ACCEPT_ALL_4_LAYERS_PASS`)

- **Compiled Modules (`6`):** `BW16Half2Core`, `BW16Half2Defs`, `BW16Half2Envelopes`, `BW16Half2CertKernel`, `BW16Half2InnerBallData`, `BW16Half2CertCanary` (plus unmodified frozen challenge draft `BW16Half2Spec.lean`).
- **Public Theorems (`22`):** `14` in `BW16Half2Defs` (`BW16` membership, Voronoi $L_5$ dot bound, inner-ball cover $\|k\|^2 \le 3/32$, dyadic weights, AM-GM), `1` in `BW16Half2Envelopes` (phase reflection symmetry), `3` in `BW16Half2CertKernel` (`eqBaseBlocks34_eq`, `checkBaseSum4Eq_eq`, `checkOrbitCertFWHT_of_parts_and_bands`), `2` in `BW16Half2InnerBallData` (all `9` exact inner-ball $L_5$ orbits), and `2` in `BW16Half2CertCanary` (exterior canary orbits `oid = 192` and `oid = 235`, discharged via `20` pure-kernel `decide +kernel` steps).
- **Axioms & Unsafe Scan:** `22/22` public theorems strictly within `[propext, Classical.choice, Quot.sound]` (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `unsafe`/`partial`/`opaque`).
- **4-Layer Independent Kernel Verification (`verify/verify_bw16_half2_receipt.json`):**
  - Layer 1 (static + opaque-conclusion vacuity probes + `#print axioms`): **PASS** (`6/6` modules, `0` errors/warnings, `6/6` vacuity probes cleanly rejected).
  - Layer 2 (`lake env leanchecker`) & Layer 3 (`lake env leanchecker-paranoid`): **PASS** across all `6/6` modules (`0` swaps).
  - Layer 4 (independent Rust kernel `nanoda_bin 0.4.17` via `leanexport`): **PASS** across all `6/6` modules and all `20` canary slices (`0` typechecker errors, `0` swaps, peak RSS `<= 2.71 GiB`, canary `nanoda_bin` wall `376.6 s`).
- **Blind-Referee Audit (`verify/BLIND_REFEREE_PHASE_C_REPORT.md`):** Fresh-context comment-stripped back-translation verdict **`ACCEPT`** (`0 P0`, `0 P1`, `1` non-blocking `P2` on `IsExactHalfShell` universal exhaustiveness, `2` dead-code `NIT`s), with independent plain-Python exact-integer verification confirming `orbitCert192` (`min(diag - off) = 571,408,015,504`, `min(diag/off) = 1.353012`) and `orbitCert235` (`min(diag - off) = 6,392,130,813,472`, `min(diag/off) = 3.242286`).

## 67-Shard Scaling Telemetry (`bw16_half2_67shard_manifest.json`)

- **Total $L_5$ Orbit Decomposition:** `538` orbits = `9` inner-ball orbits (certified in `BW16Half2InnerBallData.lean`) + `529` exterior orbits partitioned into `67` shards (`8` orbits/shard, `BW16Half2CertS00`–`S66`).
- **Measured Canary Telemetry (`2` exterior orbits `oid = 192, 235`):**
  - Lean 4.36 build wall time: `234.44 s` total = **`117.22 s / orbit`** (peak RSS `2.686 GiB`, `0` swaps).
  - Independent Rust `nanoda_bin` check: `376.6 s` total = `188.3 s / orbit` (peak RSS `2.71 GiB`, `0` swaps).
  - Measured source size: `1,239.2 KB / orbit` (`~9.68 MB` per 8-orbit shard, `~640.2 MB` across all `529` exterior orbits).
  - **Projected full 67-shard (`529`-orbit) Lean build time:** `~1,033.5 min` (`~17.2 h`) single-core at `117.22 s / orbit` (exceeding the `45 min` scaling gate by `23.0x`). Per the scaling gate (`STOP_AFTER_CANARY_PHASE_C_ACCEPT`), full 67-shard emission is deferred pending pure-`Nat` kernel optimization (biased-`Nat` `BaseBlocks34` lookup and pre-indexed outer-row bands targeting `< 15 s / orbit`).

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build the 6-module Phase-C Canary stack sequentially (-j1)
lake build BW16Half2CertCanary

# 3. Replay independent kernel checkers
lake env leanchecker BW16Half2CertCanary
lake env leanchecker-paranoid BW16Half2CertCanary
```
