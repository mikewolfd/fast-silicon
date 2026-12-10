# Paper #6 Pure-Kernel Algebraic Theorems (`Paper6Alg`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **15 frozen algebraic theorems** (Clifford strain group, antithetic variance, Eisenstein carry/CRT, Serre–Oesterlé genus, $\Delta_6$ Hadamard isometry, variational NSM bound) for Paper #6 (*Barnes–Wall Tower and the 64D Zador Wall*).

- **Status:** `15/15` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS**.
- **Shared Audit Receipts:** `research/04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper6AlgProofs && lake env leanchecker-paranoid Paper6AlgProofs`.
