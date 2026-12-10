# Paper #4 Pure-Kernel Lean 4.36 Formalization (`4C-Lean`, `fs-25va`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization and 4-layer audit receipts discharging all **12 frozen theorems** for the Leech lattice $\Lambda_{24}$ uncounted 21-orbit stabilizer bounds and McCullough Proposition 4 completeness squeeze (`fs-25va`).

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 12 theorems (`0 sorry`, `0 admit`, `0 native_decide`, `0 Lean.ofReduceBool`, `0` custom axioms).
- **Spec-to-Proof Match:** `12/12` bit-for-bit identical raw Lean kernel `Expr` between frozen `Leech4CSpec.lean` and `Leech4CProofs.lean`.
- **Independent Kernel Verification:**
  - `lake env leanchecker Leech4CProofs`: **PASS**
  - `lake env leanchecker-paranoid Leech4CProofs`: **PASS**
  - Independent Rust kernel `nanoda_bin 0.4.17`: **PASS** (`12,670` declarations, `1,456,613` NDJSON lines, `0` typechecker errors).
- **Blind-Referee Audit:** Fresh-context comment-stripped back-translation **PASS** (`verify/4C_LEAN_REFEREE_REPORT.md`, `verify/verify_4c_lean_receipt.json`, `SCOPE.md`).

## Frozen Theorem Inventory (12 Theorems)

1. `g24_parameters`
2. `leech24_even_unimodular_no_roots`
3. `deep_hole_A1_24_empty_sphere_and_stab`
4. `groupI_5orbits_bounds`
5. `co0_order_ge`
6. `groupII_4orbits_bounds`
7. `groupIII_4orbits_bounds`
8. `groupIV_6orbits_bounds`
9. `groupV_2orbits_bounds`
10. `all_21_uncounted_bounds_match_census`
11. `census_307_vol_sum_and_21_share`
12. `mccullough_prop4_completeness_squeeze`

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build all pure-kernel modules sequentially (-j1)
lake build Leech4CProofs

# 3. Replay independent kernel checkers
lake env leanchecker Leech4CProofs
lake env leanchecker-paranoid Leech4CProofs
```
