# Paper #5 Half-2 Pure-Kernel Lean 4.36 Bridge, Pure-`Nat` Kernel & Canary Stack (`lean_bw16_half2`, `fs-qq05`)

This directory contains the unified, self-contained pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization, 67-shard manifest, 4-layer mechanical audit receipts, and Fresh-Context Blind Referee reports for **Paper #5 Half-2 ($BW_{16}$ 16D Exterior Bloch–Hessian PSD Certification, `fs-qq05`)**.

## Verification Status (`ALL_4_LAYERS_AND_BLIND_REFEREE_ACCEPTED`)

- **Frozen Specification (`BW16Half2Spec.lean`) & Foundation (`BW16Half2Core`, `BW16Half2Defs`, `BW16Half2Envelopes`, `BW16Half2InnerBallData`):** 100% byte-identical to the frozen challenge specification (`0` signature drift).
- **Track 1 — Complete Algebraic, Analytic & `L_5` Tiling Bridge (`BW16Half2Proofs.lean`, `39/39` public theorems strictly within `[propext, Classical.choice, Quot.sound]`):**
  - **`H2-0` (`BW16Half2Shells.lean`):** Exact duplicate-free, sign-disjoint, exhaustive canonical half-shells `bw16R8Half` (`2,160`) and `bw16R12Half` (`30,720`).
  - **`H2-1` (`BW16Half2EnvelopesProof.lean`):** Unconditional formal proof in Mathlib `ℝ` of all `20` universal exact-dyadic (`D_env = 16,384`) quadratic trigonometric envelopes (`32` `Fin 8` bounds on `[-1/4, +1/4]` and `[-3/8, +3/8]`).
  - **`H2-2` (`BW16Half2Shells.lean` / `BW16Half2InnerBallData.lean`):** Exact coverage of all `9/9` inner-ball `L_5` orbits (`‖k_0 + δ‖^2 ≤ 27/128 < (47/100)^2`).
  - **`H2-3` (`BW16Half2Bridge.lean`):** Bit-exact frozen single-orbit soundness bridge `bw16_half2_orbit_cert_sound` (zero unbound hypotheses: `checkOrbitCertFWHT cert = true → 0 < blochHessianQuad bw16R8Half bw16R12Half (k_0 + δ) u`).
  - **`H2-4` Reduction (`BW16Half2CoveringRadius.lean`, `BW16Half2TilingData.lean`, `BW16Half2Tiling.lean`, `BW16Half2Proofs.lean`):** Formal proofs of `cov_BW16_le_6`, `inVoronoiL5_normSqR_le_3_128`, all `39` `Aut(BW_16)` generators, `3,783`-node orbit DAG, `L_4`/`L_5` Burnside checksums (`8^{16}`), canonical `529`-orbit list `bw16L5ExteriorOrbits`, and `bw16_half2_master_exterior_psd_of_map_eq` reducing frozen `H2-4` (`bw16_half2_master_exterior_psd`) directly to `all529Certs.map OrbitCert.k0Num32 = bw16L5ExteriorOrbits` and `∀ c ∈ all529Certs, checkOrbitCertFWHT c = true`.
- **Track 2 — Pure-`Nat` Kernel, `Nat ↔ Int` Soundness Bridge & 9-Slice Canaries (`BW16Half2CanaryVerified.lean`, `13` pure-`Init` modules, `0` Mathlib imports):**
  - `BW16Half2CertKernelNat.lean` (`1,466` lines) + 5-module 0-`sorry` soundness bridge (`BW16Half2NatBridge{,Kron,Body,Base,Final}.lean`, `9,073` lines) proving `BW16Half2.checkOrbitCertFWHT_of_nat : checkOrbitCertNat cert = true → checkOrbitCertFWHT cert = true`.
  - 9-slice RSS-bounded closure (`BW16Half2NatSlices.lean`) proving `checkOrbitCertFWHT_of_nat_sliced` and both exterior canary theorems `orbitCert192_fwht_valid` and `orbitCert235_fwht_valid` (which compose directly with `H2-1` + `H2-3` to prove strict Bloch–Hessian PSD on `oid = 192` and `oid = 235` end-to-end in Lean).
  - Note: `BW16Half2CertKernel.lean` unifies Track 2's visibility export (removing `private ` from `296` internal helpers with `0` body/type/constant changes) with Track 1's pure-`Init` spec appendix (`checkOrbitCertFWHT_spec`, `assembleBaseBlocks34FWHT_spec`, `matMulATA16Opt_spec`).
- **4-Layer Independent Verification & Blind Referees (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` custom axioms, `0` swaps):**
  - **Track 1 (`verify/verify_bridge_receipt.json`):** `12/12` `audit_lean_proof.py` PASS + `4/4` `--spec` PASS, `39/39` standard axioms, `9/9` vacuity probes rejected, `8/8` `leanchecker` & `leanchecker-paranoid` PASS, `10/10` `leanexport` + Rust `nanoda_bin` (`RAYON_NUM_THREADS=1`) PASS (`BW16Half2Proofs`: `6,710,968` NDJSON lines, `33,756` decls, `0` errors, `351.7 s`, `7.57 GiB` RSS, `0` swaps), Fresh-Context Blind Referee **`ACCEPT`** (`0 P0`, `0 P1`).
  - **Track 2 (`verify/verify_nat_receipt.json`):** `13/13` `audit_lean_proof.py`, `leanchecker`, and `leanchecker-paranoid` PASS, `4/4` vacuity probes rejected, `4/4` `leanexport` + Rust `nanoda_bin` PASS (`<= 2.84 GiB` RSS, `0` swaps, `1.95×` net speedup `188.3 s → 96.78 s/orbit`; `2.04×–3.38×` unsliced), Fresh-Context Blind Referee **`ACCEPT`** (`0 P0`, `0 P1`).
  - **Phase-C Canary Baseline (`verify/verify_bw16_half2_receipt.json`, `verify/BLIND_REFEREE_PHASE_C_REPORT.md`):** Preserved verbatim (`BW16Half2CertCanary.lean`).

## 67-Shard (`529`-Orbit) Scaling Telemetry (`bw16_half2_67shard_manifest.json`)

- **Total $L_5$ Orbit Decomposition:** `538` orbits = `9` inner-ball orbits (`BW16Half2InnerBallData.lean`, proved in `H2-2`) + `529` exterior orbits (`bw16L5ExteriorOrbits` in `BW16Half2TilingData.lean`) partitioned into `67` shards (`8` orbits/shard).
- **Pure-`Nat` WHNF Scaling Floor:** Eliminating `Int` arithmetic achieves `2.04×–3.38×` unsliced speedup (`40–57 s/orbit` at `> 5.5 GiB` RSS) and `1.95×` net `nanoda_bin` speedup under the verified 9-slice `<= 2.84 GiB` RSS pipeline (`107.34 s` Lean + `96.78 s` net `nanoda_bin` per orbit → `29.99 core-hours` across all `529` orbits, or `~5.0 h` across 6 multi-Mac slots). Full `529`-orbit discharge closing `H2-4` unconditionally is ready for multi-machine shard execution without modifying any kernel or bridge module.

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build complete Track 1 bridge + Track 2 pure-Nat verified canaries (-j1)
lake build BW16Half2Proofs BW16Half2CanaryVerified

# 3. Replay independent kernel checkers
lake env leanchecker BW16Half2Proofs BW16Half2CanaryVerified
lake env leanchecker-paranoid BW16Half2Proofs BW16Half2CanaryVerified
```
