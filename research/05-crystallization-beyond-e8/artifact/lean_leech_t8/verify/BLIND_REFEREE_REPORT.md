# Fresh-Context Blind Referee Audit Report — Paper #5 (Leech Lattice `Λ₂₄` `T₈ = (1/8) Λ₂₄` Crystallization, Lean 4.36)

**Verdict: `ACCEPT`** (with explicit scope caveats and minor P2 hygiene notes; **0 P0** and **0 P1** defects in the formalization or proofs).

All 8 comment-stripped files under `verify/stripped/` were audited independently against both the frozen challenge spec (`LeechT8Spec.stripped.lean`) and mathematical first principles, supplemented by independent arbitrary-precision verification of the Golay code, `R₄⁺` half-shell, Burnside/inner-ball data, quadratic trig envelopes, and the `oid = 1329` canary certificate.

---

## Checklist Findings

### 1. Conway–Sloane `Λ₂₄` & Extended Binary Golay Code `G₂₄` (`LeechT8Core`, `LeechT8Defs`) — **PASS**
- **Golay `G₂₄` (`golayBasisMask`, `Core:161–174`):** Systematic generator `[I₁₂ | P₁₂]` (`low12(row r) = 2^r`, so `extractLow12` uniquely recovers the message `u ∈ Fin 4096`). Independently verified across all `4,096` codewords: weight enumerator is `(0:1, 8:759, 12:2576, 16:759, 24:1)`, self-dual (`G Gᵀ = 0 mod 2`), doubly-even, minimum distance `8`, all-ones at `u = 4095`. `Core` proves `golayBasis_weight_mod4`, `golayBasis_pairwise_even`, `golay_all_ones`, `golay_weight_dvd_4`, `golay_self_dual`, and `golay_complement`.
- **`InLeechInt` (`Core:618–622`):** Encodes `v_i = m + 2 c_i + 4 q_i` with `c ∈ G₂₄` and `∑ v_i - 4m = 8k` (`m ∈ {0, 1}`).
  - Even (`m = 0`): `v_i ≡ 2 c_i (mod 4)` and `∑ v_i ≡ 0 (mod 8)`.
  - Odd (`m = 1`): `v_i ≡ 1 + 2 c_i (mod 4)` (`1 mod 4` on `c_i = 0`, `3 mod 4` on `c_i = 1`, closed under negation via `1 - c ∈ G₂₄`) and `∑ v_i ≡ 4 (mod 8)`.
  - Index `[ℤ²⁴ : InLeechInt] = 2²³ · 2¹² · 2 = 2³⁶ = (√8)²⁴`, so `unimVec v = v / √8` has covolume `1`. `Defs:207–349` prove `inLeechInt_dot_dvd_8` (`v·w ∈ 8ℤ ⇒ unimVec v · unimVec w ∈ ℤ`) and `inLeechInt_normSq_dvd_16` (`v·v ∈ 16ℤ ⇒ ‖unimVec v‖² ∈ 2ℤ`). With `d_min(G₂₄) = 8`, no norm-16 (`‖v/√8‖² = 2`) vectors exist, uniquely identifying `unimVec(InLeechInt) = Λ₂₄`.
- **`isInLeechInt_sound` (`Core:634–647`):** Sound regardless of `Int` division conventions because it explicitly checks `v.beq recon` and `v.coordSum - 4 * mI == 8 * k`.

### 2. `P = 8` Finite-Phase Collapse (`L1`) & Voronoi Directional Caps (`L2`) — **PASS**
- **Phase collapse (`Core:658–662`, `Defs:354–384`):** `t8Point k0 = k0 / (8√8)` gives `inner24R (unimVec v) (t8Point k0) = (dot24 v k0 : ℝ) / 64`. With `dot24 v k0 = 8q`, `2π(unimVec v · t8Point k0) = q(π/4)`. `phase8` uses Lean 4 Euclidean `Int.ediv`/`Int.emod` (`0 ≤ q % 8 < 8` for all `q : Int`, including `q < 0`), and `Int.mul_ediv_add_emod` + `Real.cos_add_int_mul_two_pi` close `phase8_collapse` with zero sign/mod-8 bugs.
- **Voronoi caps (`Defs:390–461`):** `InVoronoiT8 δ` faithfully encodes `∀ w ∈ InLeechInt, ‖δ‖² ≤ ‖δ - t8Point w‖²` (non-vacuous: satisfied by `δ = 0`). Expanding via `normSq24R_sub_t8` (`‖δ - t8Point w‖² = ‖δ‖² - ⟨unimVec w, δ⟩/4 + dot24 w w / 512`) and applying to `v` and `-v` (via `InLeechInt.neg`) gives `|⟨unimVec v, δ⟩| ≤ dot24 v v / 128`, yielding `≤ 1/4` for `dot24 v v = 32` (`R₄`) and `≤ 3/8` for `dot24 v v = 48` (`R₆`).

### 3. Burnside `8²⁴` Checksum (`L3`) & `301/301` Inner-Ball Orbits (`L4`) — **PASS**
- **`L3` (`BurnsideData:128–144`, `Proofs:49–61`):** Verified in-kernel (`decide +kernel`) and independently: `301 + 4650 = 4951` entries, all `> 0`, every size divides `CO0_ORDER = 8,315,553,613,086,720,000 = 2²²·3⁹·5⁴·7²·11·13·23`, and exact sum `= 8²⁴ = 4,722,366,482,869,645,213,696`.
- **`L4` (`InnerBallData:320–324`, `Defs:492–512`, `Proofs:63–76`):** All 301 representatives pass `isInLeechInt k0 && dot24 k0 k0 ≤ 480` (independent check confirms all 301 are pairwise distinct and pairwise incongruent mod `8·InLeechInt`, with `dot24 ∈ [0, 480]`). The zero-sqrt Cauchy–Schwarz identity
  $$22\|k_0 + \delta\|^2 + \|2k_0 - 11\delta\|^2 = 26\|k_0\|^2 + 143\|\delta\|^2$$
  gives `‖k₀ + δ‖² ≤ (26·15/16 + 143·1/32)/22 = 923/704 < 529/400 = (115/100)²` (`923·400 = 369,200 < 372,416 = 529·704`). Completely rigorous.

### 4. Zero-MC 3-Box Dominance (`L5`) & `R₄⁺` Half-Shell (`L6`) — **PASS**
- **`L5` (`Defs:516–548`, `Proofs:78–83`):** Exact `norm_num` verification covers all 8 rational vertices of `zmcPolytopeVerts` (vertices 2,3,6,7 in `dsBox0`; 1,5 in `dsBox1`; 0,4 in `dsBox2`). Monotonicity signs in `InDSBox` (`wvvLo/D_C ≤ Wvv4`, `WI4 ≤ wiHi/D_C`, `Δ6 ≤ d6ScHi/(N_R4·D_C)`) match the exact sign of each parameter in `blochHessianQuad_Leech` (which is affine in `(Wvv4, WI4, Δ6)`).
- **`L6` (`Core:1539–1587`, `Defs:751–1364`, `Proofs:95–109`):** Proves `276·2 + 759·64 + 2048·24 = 98,280 = N_R4`, `leechOctads.length = 759`, strictly sorted valid Golay octads, and `InLeechInt v ∧ dot24 v v = 32` for all `shape1/2/3` generators.
  - **Independent half-shell check:** Exhaustive enumeration of all `98,280` generated vectors confirms `98,280` pairwise distinct vectors and `S ∩ (-S) = ∅` (first nonzero coord is `+4` for `shape1`, `+2` at `o.i0` for `shape2`, and `v_0 ∈ {+1, -3}` vs `(-v)_0 ∈ {-1, +3}` for `shape3` since `2*u` fixes Golay bit `0 = false`). Thus `S ∪ (-S)` is the exact `196,560`-vector kissing shell `R₄`.

### 5. Algebraic Soundness Bridge (`L7` + `checkGersh600Nat_sound`) — **PASS**
- **Scaling constants (verified line-by-line across `Core`, `CertKernel`, `Proofs`):**
  - `D_ENV = 16384 = 2¹⁴` (matching `D_C = 16384 = 2¹⁴`).
  - With `η = 2√8 δ` (`‖η‖² = 32‖δ‖² ≤ 1`), `y = (v/√8)·δ = (v·η)/16`, `(v/√8 · u)² = (v·u)²/8`, and multiplier `2³⁹`:
    - `2³⁹ / (D_C · D_ENV) = 2³⁹ / 2²⁸ = 2048`.
    - `wvvLo` terms: `2048/8 = 256` (`d0`), `2048/(8·16) = 16 = 8+8` (`d1`), `2048/(8·256) = 1` (`d2`).
    - `-wiHi` terms: `-2048` (`d0`), `-2048/16 = -128 = -64-64` (`d1`), `-2048/256 = -8` (`d2`).
    - `-Δ6`: `2³⁹ · N_R4 · d6ScHi / (N_R4 · 2¹⁴) = 2²⁵ · d6ScHi = 33,554,432 · d6ScHi`.
    - Ball S-procedure (`sNum : Nat`, `QMA = uᵀ Aᵀ A u ≥ 0` via `quad24_ATA_nonneg`): `-8192 · sNum · (1 - ‖η‖²) · QMA ≤ 0` (`-8192 sI` on `(0,0)`, `+8192 sI` on `(a+1, a+1)`).
    - Clip S-procedure (`gNum : Nat`, `R0_CLIP_NUM64 = 677`): `32‖k‖² - 677/16 = (dot24 k0 k0 - 677)/16 + (k0·η)/2 + ‖η‖² > 0` since `677/64 = 10.578125 < 10.58 = 8·(115/100)²` (`clip_sq_dyadic_lt`). Scaling by `-8192 · gNum · QMA ≤ 0` yields `-512 · kn2Sub · gI` on `(0,0)`, `-2048 · k0_b · gI` on `(0,b+1)` & `(a+1,0)` (`-4096` total), and `-8192 · gI` on `(a+1,a+1)`.
    - Skew partial-transpose nullspace term (`alNum : Int`): `8192 · alNum · (A_{a,i} A_{b,j} - A_{b,i} A_{a,j})` is symmetric as a `576×576` matrix and evaluates identically to `0` on `η ⊗ u` (`skewPT_NA_quad_zero`, `Defs:1622–1661`).
  - Every sign, factor of 2, and block-symmetry split matches between `vecBlochTerm_ge_env`, `BaseMomentsExact`, `H600Int`, and `H600UpperP2`.
- **Kronecker base-`2⁴²` carry-freedom (`Proofs:242–554`):**
  - `KRON_BASE = 2⁴² = 4,398,046,511,104`, `R_ENTRY_BASE = 2¹⁵ = 32,768`, `R_ENTRY_BIAS = 2¹⁴ = 16,384`, `1 ≤ len ≤ 600`.
  - Proved strict bounds: `2·M_lo ≤ 4·600·2³⁰·B^{len-2} < B^{len-1}`, `2·(P·Q_lo) < 16·2³⁰·B^{g0·len+len-2} < M`, `D ≤ 600·2³⁰ < B`. Zero carry contamination or wraparound.
  - Upper-triangularity truncation `R_dot_trunc` (`Proofs:996–1020`) and signed bias de-centering (`signedDot_of_biasedDot`) are exact.
  - `pow44` (`CertKernel:455–480`) verified exact (`2^(44k)`) for all `k = 0..23`; `sort3` and `sort4ABLe` verified exact for all valid inputs.
- **Cholesky–Gershgorin soundness (`Defs:1380–1617`, `Proofs:1800–1833`):**
  - `H600Int_symm` properly uses `BaseMomentsExact` to establish symmetry of `m0VV` and `qI`.
  - `checkGersh600Nat_sound` checks `2 * cert.bRBits ≤ 39` (preventing `Nat` underflow in `shift = 2^(39 - 2*bRBits)`) and proves `IsCholeskyGershgorinCert 600 (H600Int cert) (unpackREntry cert.rCols) shift`.
  - `cholesky_gershgorin_pos` proves `xᵀ H x = shift·‖Rx‖² + xᵀ E x ≥ ‖x‖² > 0` for `‖x‖² > 0`, and `lift600_normSq_pos` guarantees `‖lift600 u η‖² ≥ ‖u‖² > 0`.
- **Non-vacuity of external hypotheses (independently verified):**
  - `UniversalEnvelopesSound` holds rigorously on `|y| ≤ 1/4` (`R₄`) and `|y| ≤ 3/8` (`R₆`) for all `r ∈ Fin 8` (analytic proof at `r = 0`, curvature-bounded interval grid at `r = 1..7`, all margins strictly positive).
  - For `orbitCert1329Box0` (`k0_1329` with `dot24 = 496`, `normSq(t8Point) = 31/32 = 0.96875`, `dsBox0`, `sNum = 819`, `gNum = 51`, `alNum = 13`, `bRBits = 6`, `shift = 2²⁷`), independent recomputation over all `98,280` `R₄⁺` vectors confirms `BaseMomentsExact k0_1329 base_1329` holds **exact to the last bit** across `m0I`, `gI`, `qI`, `m0VV`, all `2,600` `gVV` triples, and all `17,550` `s4` 4-tuples, and exact arbitrary-precision evaluation of `E = H600Int - Rᵀ R · 2²⁷` confirms all `600` rows are strictly diagonally dominant (`min(E_ii - offAbs_i) = 50,801,183,591,552`, min dominance ratio `1.6739`).

### 6. Canary Closure Chain (`LeechT8CertCanary`) — **PASS**
- Generic chaining lemmas (`eqVec24Nat_refl`, `eqVec25Vec24Nat_refl`, `procOuterBlockCols_add`, `colsRun_add`, `checkColsChunk_chain`, `mkBand1_of_step`, `mkStep_eq_some`, `checkGershBand_of_cols_diags`, `checkGershBand_chain`, `checkGershLastBand_chain`, `CertKernel.checkGersh600Nat_of_5bands`) all unify definitionally with `procOuterBlockStep`/`gershRun` (every `let` binding in `colsRun` and `checkBlockDiags` matches `procOuterBlockStep`/`gershRun` verbatim).
- **Exact tiling audit (`Canary:3570–4132`):**
  - Total `decide +kernel` leaves: **96** (`1` `k0_ok` + `70` `checkColsChunk` across blocks `0..21` + `22` `checkBlockDiags` across blocks `0..21` + `3` direct block checks for `blk22..24`), plus **6** pure-proof closure theorems = **102** `nanoda_bin` targets, composed into `22` block lemmas, `5` band lemmas (`band0..band4`), and `orbitCert1329Box0_valid : checkLeechOrbitNat orbitCert1329Box0 = true`.
  - Every outer block `blkI = 0..24` starts from the exact output state of `blkI - 1` (`Vec25.replicate (Vec24.replicate 0)` at `blk0`), tiles `[blkI, 25)` contiguously with count `25 - blkI`, checks all 24 diagonals on the post-block state, and covers all `25·26/2 = 325` upper-triangular block-pairs with zero gaps or off-by-one errors.

### 7. Spec-to-Proof Matching & Anti-Cheating — **PASS**
- All 7 theorems `L1–L7` in `LeechT8Proofs.stripped.lean` match `LeechT8Spec.stripped.lean` character-for-character (modulo whitespace).
- Zero occurrences of `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `partial`, `implemented_by`, `extern`, `opaque`, `sorryAx`, `ofReduceBool`, custom notations/macros, or `set_option` anywhere outside `LeechT8Spec.stripped.lean`'s 7 `sorry` stubs.
- Import DAG is clean and pure-`Init` for the entire computational kernel (`LeechT8Core`, `LeechT8BurnsideData`, `LeechT8InnerBallData`, `LeechT8CertKernel`, `LeechT8CertCanary`).

---

## Explicit Scope Caveats (Not Discharged Inside Lean — Must Not Be Overclaimed)
1. **`UniversalEnvelopesSound` (`L7` hypothesis):** Assumed as an explicit hypothesis to `leech_t8_orbit_cert_sound`; the 32 transcendental trigonometric envelope bounds (`1 - cos(...)`) are not proved inside Lean (independently verified true).
2. **`BaseMomentsExact` (`L7` hypothesis / Canary):** `orbitCert1329Box0_valid` proves `checkLeechOrbitNat orbitCert1329Box0 = true` (`isInLeechInt` + `600×600` `checkGersh600Nat`), not `BaseMomentsExact k0_1329 base_1329` (independently verified exact).
3. **Single exterior orbit canary:** Only 1 exterior orbit-box pair (`oid = 1329`, `dsBox0`) is instantiated and checked in `LeechT8CertCanary`, not the full `4,650 × 3` exterior sweep.
4. **`Co₀` action, orbit distinctness, & covering radius (`L3`, `L4`, `L7`):** `L3` verifies the Burnside arithmetic checksum and `|Co₀|` divisibility of the 4,951 tabulated integers without constructing `Co₀ = Aut(Λ₂₄)` acting on `Λ₂₄ / 8Λ₂₄`; `L4` does not prove `Co₀`-inequivalence of the 301 representatives or map them to the 301 Burnside sizes; the Conway–Parker–Sloane covering-radius bound `InVoronoiT8 δ → normSq24R δ ≤ 1/32` is an explicit hypothesis rather than a Lean theorem.
5. **Half-shell distinctness/exhaustiveness & `G₂₄` min-weight (`L6`, `Core`):** Lean proves cardinality `98,280`, sortedness/validity of `leechOctads`, and `InLeechInt ∧ dot24 = 32` for all `shape1/2/3` generators, but does not formally prove pairwise distinctness, non-antipodality (`S ∩ -S = ∅`), exhaustiveness (`|R₄| = 196,560`), or `d_min(G₂₄) = 8` (no norm-2 roots) inside Lean (all independently verified true).
6. **Polytope derivation & convex-hull lift (`L5`):** `L5` verifies box coverage of the 8 tabulated rational vertices; deriving `zmcPolytopeVerts` from Paper #5's spectral constraints and lifting positivity via affineness of `blochHessianQuad_Leech` to `conv(zmcPolytopeVerts)` are outside the frozen `L1–L7` spec.

---

## Minor P2 Hygiene Notes (Non-Blocking)
- **P2-1 (Unused scaffolding):** `BTree`/`fwhtTreeP2`/`fwhtTreeP2_get_toInt`/`xorNat`/`Vec24.zipWith` (`CertKernel:103, 265–429`), `Vec24I.add`/`sub` & `Octad8.get` (`Core`), and `one_sub_cos_phase_reflect` (`Defs:468`) are defined/proved but unused by `L1–L7` and `Canary`. (`envR6Min`/`envR6Max` appear in `UniversalEnvelopesSound.2` but `L7` only uses `henv.1`.)
- **P2-2 (Documentation precision):** External descriptions should cite `D_ENV = 2¹⁴ = 16384` (matching `D_C`) and **96** `decide +kernel` leaves (+ 6 pure-proof closure theorems = 102 `nanoda_bin` targets) in `LeechT8CertCanary`.
- **P2-3 (Optional strengthening):** Adding a cheap `decide +kernel` lemma in `LeechT8Core` certifying `∀ u : Fin 4096, u.val ≠ 0 → 8 ≤ boolWeight24 (fun i => golayGenBit u.val i.val)` would formally certify `d_min(G₂₄) = 8` (and hence absence of norm-2 roots in `Λ₂₄`) inside the kernel.

**Final Verdict: `ACCEPT`** — mathematically faithful, algebraically airtight, pure-kernel, zero-`sorry` implementation of `L1–L7` and the `oid = 1329` `600×600` canary.
