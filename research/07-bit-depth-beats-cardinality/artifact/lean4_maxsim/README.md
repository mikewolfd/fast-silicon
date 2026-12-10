# Paper #7 Pure-Kernel MaxSim Geometry Theorems (`Paper7MaxSim`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **19 frozen theorems** (spherical-cap pruning, min-trace ellipsoid KKT, peeled-subspace dominance, Bhatia–Davis centered enclosure, DC-MaxSim separation, Popoviciu spectral coreset wall, shifted-$L_p$ submodularity) for Paper #7 (*Bit Depth Beats Cardinality*).

- **Status:** `19/19` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS**.
- **Shared Audit Receipts:** `research/04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper7MaxSimProofs && lake env leanchecker-paranoid Paper7MaxSimProofs`.
