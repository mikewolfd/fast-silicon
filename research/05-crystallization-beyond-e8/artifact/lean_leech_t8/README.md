# Paper #5 Leech $\Lambda_{24}$ $T_8$ Pure-Kernel Lean 4.36 Formalization & Exterior Canary (`lean_leech_t8`, `fs-55ym`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization, 4-layer mechanical audit receipts, and fresh-context Blind Referee report for the **Paper #5 Leech Lattice $\Lambda_{24}$ $T_8 = \frac{1}{8}\Lambda_{24}$ Exterior Crystallization Stack (`fs-55ym` Part B)**.

## Verification Status (`ACCEPT_ALL_4_LAYERS_AND_BLIND_REFEREE_PASS`)

- **Modules (`8`):** `LeechT8Core`, `LeechT8BurnsideData`, `LeechT8InnerBallData`, `LeechT8Defs`, `LeechT8CertKernel`, `LeechT8Proofs`, `LeechT8CertCanary`, plus frozen challenge specification `LeechT8Spec.lean`.
- **Public Theorems (`80/80`):**
  - `LeechT8Proofs.lean` proves all **`7/7` frozen Spec theorems (`L1–L7`)** — `leech_t8_phase8_collapse` ($P = 8$ finite-phase collapse), `leech_t8_voronoi_directional_caps` ($|\langle v/\sqrt{8}, \delta\rangle| \le 1/4$ on $R_4$, $\le 3/8$ on $R_6$), `leech_t8_burnside_checksum` (`4,951` orbits dividing $|\mathrm{Co}_0|$ and summing to $8^{24}$), `leech_t8_inner_ball_301_orbits` (`301/301` inner-ball representatives covered by $\|k_0 + \delta\|^2 \le 923/704 < (115/100)^2$), `leech_t8_zero_mc_3box_dominance` (8-vertex Dawson–Sankoff polytope covered by 3 boxes), `leech_t8_r4_half_shell_exact` (`98,280`-vector $R_4^+$ construction with `759` sorted Golay octads), and `leech_t8_orbit_cert_sound` (full algebraic soundness bridge from base-$2^{42}$ Kronecker `checkGersh600Nat` to strict Bloch–Hessian PSD) — plus `checkGersh600Nat_sound`.
  - `LeechT8CertCanary.lean` (`96` `decide +kernel` leaves + `6` pure-proof closure theorems = `102` `nanoda_bin` targets) proves `orbitCert1329Box0_valid : checkLeechOrbitNat orbitCert1329Box0 = true` for the tightest exterior orbit (`oid = 1329`, `dsBox0`, `600×600`, `shift = 2^27`, min exact integer row margin `50,801,183,591,552`, min dominance ratio `1.6739`).
- **Axioms & Unsafe Scan:** `80/80` public theorems strictly within `[propext, Classical.choice, Quot.sound]` (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `unsafe`/`partial`/`opaque`).
- **4-Layer Independent Kernel Verification (`verify/verify_leech_t8_receipt.json`):**
  - **Layer 0 (Spec Bridge):** `audit_lean_proof.py --spec LeechT8Spec.lean` PASSED (`0` errors, `0` warnings) + kernel `_sameType` bridge verified `7/7` exact type identity (`1.57 s`, `0` swaps).
  - **Layer 1 (Static + Axioms + Vacuity):** `7/7` compiled modules PASSED static audit, `80/80` standard axioms, and `10/10` opaque-conclusion vacuity probes cleanly rejected (including `orbitCert1329Box0_valid`, `0` swaps).
  - **Layer 2 (`lake env leanchecker`) & Layer 3 (`lake env leanchecker-paranoid`):** PASS across all `7/7` modules (`0` swaps; canary `328.38 s / 1.795 GiB` and `417.60 s / 1.975 GiB`).
  - **Layer 4 (Independent Rust kernel `nanoda_bin` via `leanexport`, `RAYON_NUM_THREADS=1`):** PASS across all `7/7` modules (`0` errors, `0` swaps; `LeechT8Proofs` `8/8` theorems `46.78 s`, `LeechT8CertCanary` all `102/102` targets `397.16 s`, peak RSS `2.666 GiB <= 4.0 GiB`).
- **Fresh-Context Blind Referee (`verify/BLIND_REFEREE_REPORT.md`):** Comment-stripped back-translation verdict **`ACCEPT`** (`0 P0`, `0 P1`, `3` non-blocking `P2` hygiene notes), with independent exact verification of all `4,096` Golay codewords ($d_{\min} = 8$), `98,280` distinct non-antipodal $R_4^+$ vectors, `301` incongruent inner-ball reps mod $8\Lambda_{24}$, `UniversalEnvelopesSound` margins, bit-exact `BaseMomentsExact k0_1329 base_1329`, and strict diagonal dominance on all `600` rows.

## Axiom 7 Scaling Gate & Explicit Scope Boundary

- **Canary vs. Full `4,650`-Orbit Sweep:** All `4,650` exterior orbits comprise `5,508` matrices (`4,221 × 576×576 + 1,287 × 600×600` = `5,021.4` equivalent `600×600` matrices). At `337.97 s` (Lean) / `397.16 s` (`nanoda_bin`) per `600×600` matrix, full `4,650`-orbit replay inside Lean projects to `471.4 CPU-hr` (`28,285 min`) in Lean and `554.0 CPU-hr` (`33,239 min`) in `nanoda_bin` — `628× / 739×` above the `45 min` scaling gate, and `955/4,650` exterior orbits have $|\mathrm{Stab}| \le 4$ (`475` with $|\mathrm{Stab}| = 2$, min `1`), ruling out generic $\mathrm{Co}_0$ block-diagonal compression. Per Axiom 7, full `4,650`-orbit verification remains in the `83.33 s` zero-float `Int128` certifier (`../leech_t8_8phase_int128/`) and `37,200`-check hardware `FE_UPWARD` C suite, anchored by this Lean algebraic soundness bridge, Burnside $8^{24}$ theorem, `301/301` inner-ball proof, and tightest-exterior canary.
- **Explicit Scope Caveats (see `verify/BLIND_REFEREE_REPORT.md`):**
  1. `UniversalEnvelopesSound` (32 trigonometric bounds) and `BaseMomentsExact` for `oid = 1329` are explicit hypotheses to `L7` (both independently verified exact outside Lean).
  2. Only the tightest exterior orbit-box canary (`oid = 1329`, `dsBox0`) is replayed inside `LeechT8CertCanary`.
  3. `L3`/`L4`/`L7` prove the Burnside $8^{24}$ arithmetic checksum and `301/301` inner-ball coverage without constructing the $\mathrm{Co}_0$ group action or re-proving the Conway–Parker–Sloane covering radius $\|\delta\|^2 \le 1/32$ inside Lean.
  4. `L6` proves cardinality `98,280`, sorted valid Golay octads, and `InLeechInt ∧ dot24 = 32` for all generators; pairwise distinctness, non-antipodality, and $d_{\min}(G_{24}) = 8$ are verified independently outside Lean.
  5. `L5` verifies 3-box dominance over the 8 tabulated rational Dawson–Sankoff vertices (`D_ENV = D_C = 16,384`); polytope derivation and convex-hull lift sit outside the frozen `L1–L7` spec.

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build all proof modules + tightest exterior canary (-j1)
lake build LeechT8Proofs LeechT8CertCanary

# 3. Replay independent kernel checkers
lake env leanchecker LeechT8Proofs LeechT8CertCanary
lake env leanchecker-paranoid LeechT8Proofs LeechT8CertCanary
```
