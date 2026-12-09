# 4-Layer Mechanical Soundness Audit Receipt (`4D-Verify`)

**Date:** 2026-12-09
**Auditor:** `4D-Verify` (independent, strictly read-only auditor; all audit scripts and receipts confined to `scratch/thm_4d_lean4/verify/`)
**Toolchain:** `leanprover/lean4:v4.36.0` (commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`, Lake `5.0.0`, cached Mathlib `v4.36.0`)
**Scope:**
- `Thm4D1Defs.lean` + `Thm4D1Proofs.lean` vs. frozen `Thm4D1Spec.lean` (29 theorems across 5 theorem groups)
- `BW16FarkasShardDefs.lean` + `BW16FarkasShardData.lean` + `BW16FarkasShard.lean` vs. frozen `BW16FarkasShardSpec.lean` (2 frozen shard theorems + 4 soundness bridges = 100 exact-integer Farkas duals)
- `D4LiuSpec.lean` static/compile/numerical sanity audit (8 intentionally frozen Wave-2 `sorry` challenge stubs)

**Overall Verdict:** **PASS (`0` P0 findings, `0` P1 findings across Layers A, B, and C)**
- **Layer A.1 (Static Forbidden Constructs, Frozen Spec Signatures, Kernel `Expr` Diff & `#print axioms`):** **PASS** — `0` forbidden constructs, `31/31` raw Lean kernel `Expr` + `levelParams` exact/alpha-equivalent matches against frozen specs (`29/29` `Thm4D1Proofs` + `2/2` `BW16FarkasShard`), `44/44` declarations strictly within `[propext, Classical.choice, Quot.sound]` (`0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
- **Layer A.2 (Independent Kernel Checkers):** **PASS** — `leanchecker` and `leanchecker-paranoid` both PASS on `Thm4D1Proofs` and `BW16FarkasShard` (`< 2.3 GiB` max RSS, `+0.06 MiB` max swap delta), PLUS independent Rust kernel `nanoda_bin 0.4.17` checked all `7,809` transitive declarations of `BW16FarkasShard` with `0` typechecker errors under `[propext, Classical.choice, Quot.sound]` (`10.40 s`, `1.675 GiB` max RSS, `+0.00 MiB` swap delta).
- **Layer B (Exhaustive Opaque-Conclusion Vacuity Audit):** **PASS (`35/35`)** — `29/29` `Thm4D1Proofs` + `2/2` `BW16FarkasShard` + `4/4` `BW16FarkasShardDefs` bridges all fail cleanly inside their own tactic proof blocks when their conclusions are replaced by opaque `_AuditVacQ : Prop` in downstream-truncated isolated probes (`0` syntax errors, `0` out-of-span errors, `0` vacuous/contradictory hypotheses).
- **Layer C (Randomized & Boundary Numerical / Property Falsification + `BW_16` Data Provenance):** **PASS (`7/7` sections, `320,020+` randomized & boundary trials, `0` failures, `24.55 s`, `211.52 MiB` peak RSS)** — including direct AST/text parsing of `BW16FarkasShardData.lean`, `100/100` bit-for-bit match vs. `comp/bw16_farkas_duals.json`, independent regeneration of `BW_16` (`4,320` norm-8 + `61,440` norm-12 relevant vectors) confirming `165/165` Lean normals belong to the true `F_{v_{12}}` normal table + `v_{12}`, and `8/8` adversarial negative-control corruptions strictly rejected.

Machine-readable receipt: [audit_4layer_receipt.json](scratch/thm_4d_lean4/verify/audit_4layer_receipt.json)

---

## Layer A.1 — Static Scan, Frozen Signatures, Kernel `Expr` Equivalence & `#print axioms`

### 1. Static & Live Elaboration Audits (`audit_lean_proof.py` + `lake env lean`)

| Module | Static Audit | Live Lean Check | Wall Time | Max RSS (`/usr/bin/time -l`) | Peak Footprint | Swap Delta |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `Thm4D1Defs.lean` | **PASS** (`0` err, `0` warn) | `lake env lean` **PASS** (exit `0`) | `13.07 s` | `2.580 GiB` (`2,770,599,936 B`) | `123.31 MiB` | `+0.00 MiB` |
| `Thm4D1Proofs.lean` vs. `Thm4D1Spec.lean` | **PASS** (`0` err, `0` warn) | `audit_lean_proof.py --spec --run-lean` **PASS** | `13.01 s` | `2.893 GiB` (`3,105,980,416 B`) | `14.75 MiB` | `+0.00 MiB` |
| `BW16FarkasShardDefs.lean` | **PASS** (`0` err, `0` warn) | `--run-lean` on qualified `BW16Farkas.*` 4 bridges **PASS** | `4.39 s` | `1.488 GiB` (`1,597,308,928 B`) | `11.61 MiB` | `+0.00 MiB` |
| `BW16FarkasShardData.lean` | **PASS** (`0` err, `0` warn) | Verified transitively via `BW16FarkasShard` & `nanoda_bin` | — | — | — | — |
| `BW16FarkasShard.lean` vs. `BW16FarkasShardSpec.lean` | **PASS** (`0` err, `0` warn) | `audit_lean_proof.py --spec --run-lean` **PASS** | `13.53 s` | `1.516 GiB` (`1,627,783,168 B`) | `11.45 MiB` | `-8.00 MiB` |
| `D4LiuSpec.lean` | **8 expected Wave-2 `sorry`s ONLY** (`0` other forbidden, `0` warn) | `lake env lean` exit `0` (8 expected `sorry` warnings at L139–187) | — | — | — | — |

### 2. Raw Lean Kernel `Expr` + `levelParams` Equivalence (Beyond Text Normalization)

Because `audit_lean_proof.py`'s text-based `find_decl_spans` stops at the first top-level `:=` (which truncates the 11 `let ... :=`-bearing signatures in `Thm4D1Spec.lean` / `Thm4D1Proofs.lean`), we dumped the exact elaborated Lean kernel `ConstantInfo.type` (`repr ci.type`) and `ConstantInfo.levelParams` directly from the compiled `.olean` environments (`verify/dump_types_*.lean`):
- **`Thm4D1Spec` vs. `Thm4D1Proofs` (`29/29` theorems):** **100% alpha-equivalent raw kernel `Expr`s and identical `levelParams`** (the sole diff across `1,034 KB` of AST dumps is Lean's module-tagged anonymous typeclass binder prefix `inst.«_@».Thm4D1Spec` vs. `inst.«_@».Thm4D1Proofs`; `diff` after normalizing the module name is completely empty).
- **`BW16FarkasShardSpec` vs. `BW16FarkasShard` (`2/2` theorems):** **Bit-for-bit identical** raw kernel `Expr`s and `levelParams`.

### 3. Exact `#print axioms` Capture (`44/44` Declarations)

All 29 frozen theorems in `Thm4D1Proofs.lean` ([axioms_thm4d1.txt](scratch/thm_4d_lean4/verify/axioms_thm4d1.txt)), both frozen theorems in `BW16FarkasShard.lean`, all 4 soundness bridge theorems, and all 9 elementary helper theorems in `BW16FarkasShardDefs.lean` ([axioms_bw16.txt](scratch/thm_4d_lean4/verify/axioms_bw16.txt)) depend **strictly** on `[propext, Classical.choice, Quot.sound]`:
- **`sorryAx`:** `0`
- **`Lean.ofReduceBool` / `Lean.trustCompiler` (`native_decide`):** `0` (pure kernel `decide +kernel` confirmed!)
- **Custom axioms:** `0`

<details>
<summary>Exact `#print axioms` output for all 29 `Thm4D1Proofs` + 2 `BW16FarkasShard` + 4 `BW16FarkasShardDefs` bridges (+ 9 helpers)</summary>

```text
-- Thm4D1Proofs (29/29)
'cH_strictMono' depends on axioms: [propext, Classical.choice, Quot.sound]
'cH_ge_one' depends on axioms: [propext, Classical.choice, Quot.sound]
'cH_lt_linear' depends on axioms: [propext, Classical.choice, Quot.sound]
'sason_verdu_pointwise_kl_hellinger' depends on axioms: [propext, Classical.choice, Quot.sound]
'softmax_likelihood_ratio_le_exp_osc' depends on axioms: [propext, Classical.choice, Quot.sound]
'softmax_kl_le_cH_hellinger' depends on axioms: [propext, Classical.choice, Quot.sound]
'chordLength_sq_le_two_chordEnergy' depends on axioms: [propext, Classical.choice, Quot.sound]
'fisher_rao_chord_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'vocab_free_softmax_kl_perturbation' depends on axioms: [propext, Classical.choice, Quot.sound]
'moe_layer_cake_integral_cap' depends on axioms: [propext, Classical.choice, Quot.sound]
'moe_single_swap_kl_lower_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'moe_router_flip_two_sided_scaling' depends on axioms: [propext, Classical.choice, Quot.sound]
'qCrit_mem_Ioc' depends on axioms: [propext, Classical.choice, Quot.sound]
'cot_subcritical_iff_positive_drift' depends on axioms: [propext, Classical.choice, Quot.sound]
'cot_inflation_exact_solution' depends on axioms: [propext, Classical.choice, Quot.sound]
'cot_inflation_satisfies_fixed_point' depends on axioms: [propext, Classical.choice, Quot.sound]
'cot_critical_no_finite_excursion' depends on axioms: [propext, Classical.choice, Quot.sound]
'cot_supercritical_derailment_prob' depends on axioms: [propext, Classical.choice, Quot.sound]
'renyi2_fisher_trace_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'renyi2_fisher_quad_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'cone_pointwise_energy_split' depends on axioms: [propext, Classical.choice, Quot.sound]
'cone_blowup_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'cone_nsr_invariance_vs_blowup' depends on axioms: [propext, Classical.choice, Quot.sound]
'sylvester_hadamard_orthogonal_and_flat' depends on axioms: [propext, Classical.choice, Quot.sound]
'block_hadamard_gate_commutator' depends on axioms: [propext, Classical.choice, Quot.sound]
'block_hadamard_commutator_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'block_hadamard_commutator_diag_entry' depends on axioms: [propext, Classical.choice, Quot.sound]
'pre_gate_inverse_fwht_contraction' depends on axioms: [propext, Classical.choice, Quot.sound]
'pre_gate_sigmoid_strict_contraction' depends on axioms: [propext, Classical.choice, Quot.sound]

-- BW16FarkasShard (2/2) & BW16FarkasShardDefs Soundness Bridges (4/4) & Helpers (9/9)
'bw16_farkas_shard100_all_valid' depends on axioms: [propext, Classical.choice, Quot.sound]
'bw16_farkas_shard100_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.checkParallelEmpty_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.checkEmptyFace_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.checkLowerDimFace_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.checkFarkasCert_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.Vec16I.eq_of_beq' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.Vec16I.eq_zero_of_isZero' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_zero' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_add' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_smul' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_of_vec16' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.int_cast_ne_zero_real' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_linCombVec_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'BW16Farkas.dot16R_linCombVec_le' depends on axioms: [propext, Classical.choice, Quot.sound]
```
</details>

---

## Layer A.2 — Independent Kernel Checkers (Strictly Sequential, `/usr/bin/time -l`)

| Independent Checker | Target Module | Result | Wall Time | Max RSS (`/usr/bin/time -l`) | Peak Footprint | Swap Before -> After (Delta) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `lake env leanchecker` | `Thm4D1Proofs` | **PASS** (`exit 0`) | `14.42 s` | `2.222 GiB` (`2,386,264,064 B`) | `123.58 MiB` | `21827.56 -> 21827.56 MiB` (`+0.00 MiB`) |
| `lake env leanchecker` | `BW16FarkasShard` | **PASS** (`exit 0`) | `14.65 s` | `1.236 GiB` (`1,327,054,848 B`) | `123.50 MiB` | `21827.56 -> 21770.06 MiB` (`-57.50 MiB`) |
| `lake env leanchecker-paranoid` | `BW16FarkasShard` | **PASS** (`exit 0`) | `11.87 s` | `1.231 GiB` (`1,321,730,048 B`) | `125.50 MiB` | `21770.06 -> 21770.12 MiB` (`+0.06 MiB`) |
| `lake env leanchecker-paranoid` | `Thm4D1Proofs` | **PASS** (`exit 0`) | `24.36 s` | `2.149 GiB` (`2,307,522,560 B`; tree `2.773 GiB`) | `124.04 MiB` | `21754.12 -> 21754.12 MiB` (`+0.00 MiB`) |
| `leanexport \| nanoda_bin 0.4.17` (Rust) | `BW16FarkasShard` (`7,809` decls) | **PASS** (`exit 0`, `0` errors) | `10.40 s` | `1.675 GiB` (`1,798,045,696 B`; pipe `2.879 GiB`) | `1.34 MiB` (`sh`) | `21746.12 -> 21746.12 MiB` (`+0.00 MiB`) |
| `lake env lean4lean` | `BW16FarkasShard` | *Toolchain skip* (`.olean` header mismatch) | `9.75 s` | `0.660 GiB` | `123.72 MiB` | `+0.00 MiB` |
| `leanexport \| nanoda_bin` (Rust) | `Thm4D1Proofs` | *Guardrail abort* (`4098.8 MiB` combined 2-proc pipe > `4096 MiB`) | `17.56 s` | `4.003 GiB` (2-proc pipe) | — | `+0.00 MiB` |

Every successful run stayed strictly `< 3.0 GiB` RSS and `< +1 MiB` swap delta (well below the `4 GiB` RSS and `+512 MiB` swap abort guardrails).

---

## Layer B — Exhaustive Opaque-Conclusion Vacuity Audit (`35 / 35` PASS)

### Tooling Edge Cases Identified & Closed During Audit
Inspecting `audit_lean_proof.py` on all 35 targets revealed three parser edge cases in the stock script (none in the proofs):
1. **Namespace qualification (`BW16FarkasShardDefs.lean`):** `BW16FarkasShardDefs.lean` wraps its declarations inside `namespace BW16Farkas ... end BW16Farkas`. Running `audit_lean_proof.py --run-lean` without `--theorem BW16Farkas.<name>` appends unqualified `#print axioms` after `end BW16Farkas`, whereas `build_vacuity_probe` looks up unqualified declaration names.
2. **Embedded `→` / `∀` in conclusions:** `build_vacuity_probe` split on `→` inside `Fin 16 → ℝ` in `checkEmptyFace_sound` and matched `∀` inside `¬ ∃ ... ∀ ...` (`checkParallelEmpty_sound`) and inside a conjunction (`sylvester_hadamard_orthogonal_and_flat`).
3. **`let ... :=` in theorem return types (`11` theorems in `Thm4D1Proofs.lean`):** `find_decl_spans` stopped at the first top-level `:=` inside `let a := ...` rather than the theorem body's `:= by`.

To guarantee zero false negatives (neither parser artifacts nor downstream theorem failures masking a vacuous target), we ran:
1. Official `audit_lean_proof.py --spec --run-lean --vacuity-check` on `BW16FarkasShard.lean` (`bw16_farkas_shard100_all_valid`, `bw16_farkas_shard100_sound`): **AUDIT PASSED (0 errors, 0 warnings)**.
2. Our isolated, downstream-truncated, indentation-aligned auditor [layer_b_vacuity_audit.py](scratch/thm_4d_lean4/verify/layer_b_vacuity_audit.py) across **all 35 theorems** (`29/29` `Thm4D1Proofs.lean` + `2/2` `BW16FarkasShard.lean` + `4/4` `BW16FarkasShardDefs.lean` bridges), verifying for every single target:
   - `returncode != 0`,
   - `out_of_span_error_count == 0` (truncated immediately after the target theorem, closing `end BW16Farkas` when needed),
   - `has_unknown_identifier == False` and `has_unexpected_token == False` (zero parse/scoping errors),
   - Failure occurs strictly inside the theorem's own tactic proof block trying to discharge `_AuditVacQ`.

**Result: `35 / 35` PASS (ZERO vacuous proofs, ZERO contradictory hypothesis sets).** Full per-theorem probe logs and error snippets are archived in [layer_b_isolated_results.json](scratch/thm_4d_lean4/verify/layer_b_isolated_results.json).

### Non-Blocking Unused-Variable Linter Notes (Informational)
Lean's unused-variable linter flagged two hypotheses in `Thm4D1Proofs.lean` that are mathematically stronger than needed (matching the paper's physical domain hypotheses, NOT vacuity bugs):
- `moe_layer_cake_integral_cap` (L963): `hf : 0 < f_max` is unused because the integral identity holds for all `f_max : ℝ` by linearity.
- `cot_critical_no_finite_excursion` (L1253): `hq_lt : q_F < 1` is unused because no positive solution `E₁` exists for any `q_F ≥ qCrit(p_det)`.

---

## Layer C — Randomized & Boundary Numerical / Property Falsification (`7 / 7` PASS)

Script: [layer_c_numerical_audit.py](scratch/thm_4d_lean4/verify/layer_c_numerical_audit.py) (`OMP_NUM_THREADS=1`, wall `24.55 s`, peak RSS `211.52 MiB` `< 512 MiB` cap). Detailed JSON: [layer_c_results.json](scratch/thm_4d_lean4/verify/layer_c_results.json).

| Section | Scope & Trial Counts | Key Quantitative Metrics | Verdict |
| :--- | :--- | :--- | :--- |
| **1. Paper #2 Thm. 1** | `50,013` `cH(t)` points (+ 60-digit Decimal near `0`), `50,000` Sason–Verdú `(p, q)` pairs (incl. sparse exact zeros & `p=q`), `20,000` softmax pairs (`±1e4`, constant shifts), `5,000` curved `C^1` Fisher–Rao paths | Sharp two-point 60-digit ratios at `ε=10^-7`: `0.9999999984` (`ω=0.1`), `0.9999999898` (`ω=1`), `0.9999999846` (`ω=3`), `0.9999999802` (`ω=10`); max random SV tightness `0.99999612`; max FR ratio `0.99964098` | **PASS** (`0` fail) |
| **2. Paper #2 Lem. 1 & Thm. 2** | `50,000` vocab-free KL perturbation trials, `10,000` layer-cake integrals (32-pt GL split at kink `σ_bar/B_η`), `5,000` two-sided `Θ(2^-R)` sandwiches | `max(osc / (√2 ‖Δz‖_2)) = 1.0` (exact tightness); `max_layer_cake_rel_err = 5.70e-16`; `max |ratio - 1|` at `R=30` = `4.02e-8` | **PASS** (`0` fail) |
| **3. Paper #2 Thm. 3 & Lem. 2** | `20,000` CoT subcritical/supercritical/boundary trials, `50,000` Rényi-2 trace & Fisher quadratic form trials | `max_cot_fixed_point_rel_err = 4.12e-16`; `max(q_res / trace) = 1.0`; `max(Var / (q_res osc^2)) = 1.0` | **PASS** (`0` fail) |
| **4. Paper #3 Thm. 1** | `20,000` pointwise energy-split & NSR invariance vs. blow-up trials, `10,000` finite-expectation blow-up trials (`d ∈ {2,4,16,64}`, `κ ∈ [0, 1e4]`) | `max_pointwise_rel_err = 3.58e-14` (condition-normalized); `max_blowup_ratio_rel_err = 1.40e-12`; `max_nsr_rel_err = 4.73e-8` | **PASS** (`0` fail) |
| **5. Paper #3 Thm. 5** | Sylvester Hadamard `s = 0..6`, `10,000` block-`g` commutator + diagonal + zero-iff trials, `20,000` pre-gate & strict sigmoid contraction trials | `sylvester_max_orth_err = 2.22e-16`; `sylvester_max_flat_err = 1.11e-16`; `max_commutator_rel_err = 4.80e-15`; `max_diag_rel_err = 4.96e-16` | **PASS** (`0` fail) |
| **6. `D4LiuSpec` Checks** | `D4Basis` (`det=2`, checkerboard on `[-2,2]^4`), `G(D_4)`, 2D hex recovery, `G_sphere(d) < G_liu_univ(d)` for `d=2..16`, 4D chain, Ajjanagadde concavity `d=2..10` | `G(D_4) = 0.0766032346`; `liuFacetBound(2,6) = 0.0801875374` (`abs_err = 1.39e-17` vs. `5/(36√3)`); `G_sphere(4) = 0.075026 < G_liu_univ(4) = 0.075796 < liuFacetBound(4,24) = 0.076093 < G(D_4) = 0.076603`; `15/15` dims `d=2..16` strictly above sphere; `max_second_diff = -1.51e-5 < 0` | **PASS** (`0` fail) |
| **7. `BW16FarkasShardData.lean` Provenance** | Direct parse of `BW16FarkasShardData.lean` (`165` normals, `100` certs across `5` chunks of `20`), bit-for-bit JSON compare, independent `BW_16` regeneration via `probe_f12.py`, exact-int check, `8` negative controls | `100/100` bit-for-bit match vs. `bw16_farkas_duals.json` (`14 parallelEmpty`, `5 emptyFace`, `81 lowerDimFace`); `165/165` Lean normals & `828/828` JSON normals verified against independently regenerated `BW_16` (`4,320` norm-8 + `61,440` norm-12 relevant vectors); `100/100` exact-int verified; **`8/8` adversarial negative controls REJECTED** | **PASS** (`0` fail) |

---

## Read-Only Compliance Check
- Zero files modified in `packages/`, `research/`, `docs/`, `.tickets/`, or `scratch/thm_4d_lean4/lean4/*.lean` (all `.lean` mtimes untouched at `05:34`–`06:07`, strictly prior to audit start at `06:08`).
- All audit scripts, helper probes, and receipts live exclusively inside `scratch/thm_4d_lean4/verify/`.
