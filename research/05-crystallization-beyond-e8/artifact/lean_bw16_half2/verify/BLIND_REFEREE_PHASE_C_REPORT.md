# Blind Phase-C Formal Verification Referee Report — Paper #5 Half-2 (`BW₁₆` Canary Stack)

- **Reviewer:** Fresh-context Blind Referee (`e89c6a53-818a-413e-bbb8-f5a16d77b760`, read-only audit of comment-stripped `.stripped.lean` files only)
- **Verdict:** **`ACCEPT`** (`0 P0_CRITICAL`, `0 P1_MAJOR`, `1 P2_MINOR`, `2 NIT`)

## Executive Summary

All 6 compiled comment-stripped modules (`BW16Half2Core`, `BW16Half2Defs`, `BW16Half2Envelopes`, `BW16Half2CertKernel`, `BW16Half2InnerBallData`, `BW16Half2CertCanary`) are mathematically sound, free of kernel-opaque/unsafe constructs, free of lane-bleed or overflow across all SWAR/Kronecker encodings, and cleanly aligned with `H2-0..H2-3` in `BW16Half2Spec.stripped.lean`. Both canary certificates (`orbitCert192`, `orbitCert235`) and all 9 inner-ball orbits were additionally verified independently using plain (non-Kronecker, non-SWAR) exact integer arithmetic.

## Findings Table

| Severity | Location | Finding |
| :--- | :--- | :--- |
| **`P2_MINOR`** | `BW16Half2Core.stripped.lean:144-148`, `BW16Half2Spec.stripped.lean:25-27` | `IsExactHalfShell vecs L2 N` verifies `length = N`, `Nodup`, `∀ v ∈ vecs, InBW16 v ∧ dot16 v v = L2`, and `∀ v ∈ vecs, v.neg ∉ vecs`. This proves `vecs ∪ (-vecs) ⊆ S_{L2}(BW16)` of size `2N`, rather than explicit exhaustiveness `∀ v, InBW16 v → dot16 v v = L2 → v ∈ vecs ∨ v.neg ∈ vecs`. The concrete lists `bw16R8Half` (2,160) and `bw16R12Half` (30,720) *are* genuinely exhaustive (`|S_8| = 4320`, `|S_{12}| = 61440`) and `bw16_half2_master_exterior_psd` references them directly, so this is non-blocking; adding exhaustiveness (or proving `|S_8| = 4320, |S_{12}| = 61440`) during `H2-0` will make `bw16_half2_canonical_shells_exact` fully self-contained. |
| **`NIT`** | `BW16Half2CertKernel.stripped.lean:209` | `private def cancelP2` is unused dead code. |
| **`NIT`** | `BW16Half2CertKernel.stripped.lean:170, 843` | `sort4` and `BaseBlocks34.getS4` are unused by `checkOrbitCertFWHT` (which calls `sort4ABLe` / `getS4ABLe`, valid since `aIdx ≤ bIdx` at every call site); benign public API. |

## Verified Soundness & Headroom Summary

- **Unsafe/opaque scan (6 compiled modules):** `0` `sorry`, `0` `admit`, `0` `axiom`, `0` `native_decide`, `0` `Nat.xor`, `0` `WellFounded`/`termination_by`, `0` `Array.set!`, `0` `unsafe`/`partial`/`implemented_by`/`extern`/`opaque`.
- **Differential base assembly:** `assembleBaseBlocks34FWHT` matches brute-force summation over all `2,160 + 30,720` vectors bit-for-bit across all `70,161` tensor entries on `orbitCert192`, `orbitCert235`, and an asymmetric `L5` point.
- **Bit-width & lane-bleed headroom:**
  - `dotKronCancel` (base `2^56`): `≤ 1.744e13 < 2^44` (`>12 bits` headroom).
  - `SWAR16` / `PackedBase34` (`PB_BIAS_NAT = 2^55`): worst-case full 30-support sum `≤ 6.642e14` (`1.84%` of `2^55`, `>5.7 bits` headroom).
  - `matMulATA16Opt` (base `2^44`): `< 16 * 2^38 = 2^42 < 2^44` (`2 bits` headroom).
  - `groupNBlocks` (25-bit signed, `a < b`, `i < j`): exact `IsSkewPTInt N`, zero underflow.
  - Kronecker `Rᵀ R` (base `2^46`, `L ≤ 272`): `< 272 * 2^36 ≈ 1.87e13 < 2^44.09 < 2^46` (`>1.9 bits` headroom).
- **Compositional closure:** `eqBaseBlocks34_eq`, `checkBaseSum4Eq_eq` (pure-`Nat` biased-lane `eqSum4Vec16I_eq`), `procOuterRows_add`, `peelRAll_add`, and `checkOrbitCertFWHT_of_parts_and_bands` (`2+2+2+2+3+6 = 17` outer rows) verified 100% sound with zero extra hypotheses.
- **Independent canary matrix check:**
  - `orbitCert192`: `min(diag - off) = 571,408,015,504`, `min(diag/off) = 1.353012`.
  - `orbitCert235`: `min(diag - off) = 6,392,130,813,472`, `min(diag/off) = 3.242286`.
