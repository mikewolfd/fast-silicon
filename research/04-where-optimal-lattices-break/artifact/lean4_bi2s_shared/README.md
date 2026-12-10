# Wave-2B 77-Theorem Pure-Kernel Lean 4.36 Verification Pack (`fs-bi2s`)

This shared directory archives the 4-layer mechanical audit script, machine-readable verification receipt, and fresh-context comment-stripped blind referee report covering all **77 / 77 frozen theorems** across 5 paper suites (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`).

## Suite Index (5 Papers, 77 Frozen Theorems)

| Paper | Suite | Theorems | Location (repo-relative) | Kernel & Referee Status |
|---|---|---:|---|---|
| **Paper #3** | `Paper3Complete` | `19` | `research/03-keys-arent-spheres/artifact/lean4_complete/` | 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` **PASS** (`4,938,255` NDJSON lines) |
| **Paper #4** | `Paper4Barriers` | `10` | `research/04-where-optimal-lattices-break/artifact/lean4_barriers/` | 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` **PASS** (`1,616,199` NDJSON lines) |
| **Paper #6** | `Paper6Alg` | `15` | `research/06-barnes-wall-tower-and-64d-zador-wall/artifact/lean4_alg/` | 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` **PASS** (`3,029,355` NDJSON lines) |
| **Paper #7** | `Paper7MaxSim` | `19` | `research/07-bit-depth-beats-cardinality/artifact/lean4_maxsim/` | 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` **PASS** (`1,479,940` NDJSON lines) |
| **Paper #8** | `Paper8OCR` | `14` | `research/08-gated-vlms-attention-hallucination/artifact/lean4_ocr/` | 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` **PASS** (`1,420,724` NDJSON lines) |

## Verification Summary

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all `77/77` theorems (`0 sorry`, `0 admit`, `0 native_decide`, `0 Lean.ofReduceBool`, `0` custom axioms).
- **Spec-to-Proof Match:** `77/77` bit-for-bit identical raw Lean kernel `Expr` between frozen `*Spec.lean` and `*Proofs.lean`.
- **Exhaustive Opaque-Conclusion Vacuity Audit:** `77/77` theorems cleanly reject opaque conclusions with `0` out-of-span errors.
- **Blind-Referee Audit (Layer D):** `PASS WITH P2 NOTES` (`0 P0`, `0 P1`, `77/77` passed; see `WAVE2B_REFEREE_REPORT.md` and `verify_bi2s_all5_receipt.json`).

## Replay Instructions

Each paper suite folder (`lean4_complete/`, `lean4_barriers/`, `lean4_alg/`, `lean4_maxsim/`, `lean4_ocr/`) includes its own pinned `lean-toolchain`, `lakefile.toml`, and `lake-manifest.json` for standalone replay:

```bash
cd <suite_dir>
lake exe cache get
lake build
lake env leanchecker <SuitePrefix>Proofs
lake env leanchecker-paranoid <SuitePrefix>Proofs
```
