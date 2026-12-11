/-
  BW16Half2CoveringRadius.lean
  ============================
  Self-contained, first-principles pure-kernel Lean 4.36 proofs of:
    1. `InBW16.add` & `isInBW16_complete` (`BW₁₆` is a lattice subgroup with decidable membership).
    2. `cov_2E8_le_4` (`R_cov(2 E₈)² ≤ 4` via the exact bilinear identity
       `(2 - a - b) A + (a + b) B ≤ -4 (b - a)(1 - (b - a)) ≤ 0`).
    3. `cov_sqrt2E8_le_2` (`R_cov(RM(1,3) + 2 ℤ⁸)² ≤ 2` via `Φ₈`).
    4. `cov_BW16_le_6` (`R_cov(BW₁₆)² ≤ 6` via the Plotkin/Turyn decomposition `(u, u + z) ∈ BW₁₆`).
    5. `inVoronoiL5_normSqR_le_3_128`: `InVoronoiL5 δ → normSqR δ ≤ 3/128`.
    6. `exists_voronoiL5_closest`: every `k : Fin 16 → ℝ` admits a closest `p ∈ BW₁₆` with
       `InVoronoiL5 (k - p/16)`.
-/
import BW16Half2Defs
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Push

namespace BW16Half2

/-! ### 1. Lattice Group Closure & Completeness of `isInBW16` -/

private theorem rm14Bit_xor (a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool) (i : Fin 16) :
    (rm14Bit a0 a1 a2 a3 a4 i + rm14Bit b0 b1 b2 b3 b4 i -
      rm14Bit (xor a0 b0) (xor a1 b1) (xor a2 b2) (xor a3 b3) (xor a4 b4) i) % 2 = 0 := by
  revert a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 i
  decide +kernel

private theorem rm14Codeword_xor_half_even (a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool) :
    ((Vec16I.sub (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4))
      (rm14Codeword (xor a0 b0) (xor a1 b1) (xor a2 b2) (xor a3 b3) (xor a4 b4))).divInt 2).coordSum % 2 = 0 := by
  revert a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  decide +kernel

private theorem rm14Codeword_xor_exact (a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool) :
    Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4) =
    Vec16I.add (rm14Codeword (xor a0 b0) (xor a1 b1) (xor a2 b2) (xor a3 b3) (xor a4 b4))
      (Vec16I.smul 2 ((Vec16I.sub (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4))
        (rm14Codeword (xor a0 b0) (xor a1 b1) (xor a2 b2) (xor a3 b3) (xor a4 b4))).divInt 2)) := by
  revert a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  decide +kernel

theorem InBW16.zero : InBW16 ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ :=
  isInBW16_sound _ (by decide +kernel)

private theorem vec16I_add_smul2_assoc (ca cb q1 q2 : Vec16I) :
    Vec16I.add (Vec16I.add ca (Vec16I.smul 2 q1)) (Vec16I.add cb (Vec16I.smul 2 q2)) =
    Vec16I.add (Vec16I.add ca cb) (Vec16I.smul 2 (Vec16I.add q1 q2)) := by
  cases ca; cases cb; cases q1; cases q2
  unfold Vec16I.add Vec16I.smul; congr 1 <;> ring

private theorem vec16I_add_smul2_merge (cab r q1 q2 : Vec16I) :
    Vec16I.add (Vec16I.add cab (Vec16I.smul 2 r)) (Vec16I.smul 2 (Vec16I.add q1 q2)) =
    Vec16I.add cab (Vec16I.smul 2 (Vec16I.add r (Vec16I.add q1 q2))) := by
  cases cab; cases r; cases q1; cases q2
  unfold Vec16I.add Vec16I.smul; congr 1 <;> ring

private theorem vec16I_sub_add_smul2_div2 (c q : Vec16I) :
    (Vec16I.sub (Vec16I.add c (Vec16I.smul 2 q)) c).divInt 2 = q := by
  cases c; cases q
  unfold Vec16I.sub Vec16I.add Vec16I.smul Vec16I.divInt
  dsimp only
  congr 1 <;> omega

private theorem rm14_c0 (a0 a1 a2 a3 a4 : Bool) : (rm14Codeword a0 a1 a2 a3 a4).c0 = if a0 then 1 else 0 := by
  revert a0 a1 a2 a3 a4; decide +kernel
private theorem rm14_c1 (a0 a1 a2 a3 a4 : Bool) : (rm14Codeword a0 a1 a2 a3 a4).c1 = if xor a0 a1 then 1 else 0 := by
  revert a0 a1 a2 a3 a4; decide +kernel
private theorem rm14_c2 (a0 a1 a2 a3 a4 : Bool) : (rm14Codeword a0 a1 a2 a3 a4).c2 = if xor a0 a2 then 1 else 0 := by
  revert a0 a1 a2 a3 a4; decide +kernel
private theorem rm14_c4 (a0 a1 a2 a3 a4 : Bool) : (rm14Codeword a0 a1 a2 a3 a4).c4 = if xor a0 a3 then 1 else 0 := by
  revert a0 a1 a2 a3 a4; decide +kernel
private theorem rm14_c8 (a0 a1 a2 a3 a4 : Bool) : (rm14Codeword a0 a1 a2 a3 a4).c8 = if xor a0 a4 then 1 else 0 := by
  revert a0 a1 a2 a3 a4; decide +kernel

theorem InBW16.add {u v : Vec16I} (hu : InBW16 u) (hv : InBW16 v) : InBW16 (Vec16I.add u v) := by
  rcases hu with ⟨a0, a1, a2, a3, a4, q1, ⟨k1, hq1⟩, rfl⟩
  rcases hv with ⟨b0, b1, b2, b3, b4, q2, ⟨k2, hq2⟩, rfl⟩
  let ca := rm14Codeword a0 a1 a2 a3 a4
  let cb := rm14Codeword b0 b1 b2 b3 b4
  let cab := rm14Codeword (xor a0 b0) (xor a1 b1) (xor a2 b2) (xor a3 b3) (xor a4 b4)
  let r := (Vec16I.sub (Vec16I.add ca cb) cab).divInt 2
  have hrEven : r.coordSum % 2 = 0 := rm14Codeword_xor_half_even a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  have hcab : Vec16I.add ca cb = Vec16I.add cab (Vec16I.smul 2 r) :=
    rm14Codeword_xor_exact a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  refine ⟨xor a0 b0, xor a1 b1, xor a2 b2, xor a3 b3, xor a4 b4,
    Vec16I.add r (Vec16I.add q1 q2), ?_, ?_⟩
  · refine ⟨r.coordSum / 2 + k1 + k2, ?_⟩
    have hsum : (Vec16I.add r (Vec16I.add q1 q2)).coordSum = r.coordSum + q1.coordSum + q2.coordSum := by
      cases r; cases q1; cases q2; unfold Vec16I.add Vec16I.coordSum; ring
    have hdiv := Int.mul_ediv_add_emod r.coordSum 2
    omega
  · rw [vec16I_add_smul2_assoc ca cb q1 q2, hcab, vec16I_add_smul2_merge cab r q1 q2]

theorem InBW16.sub {u v : Vec16I} (hu : InBW16 u) (hv : InBW16 v) : InBW16 (Vec16I.sub u v) := by
  have hsub : Vec16I.sub u v = Vec16I.add u (Vec16I.neg v) := by
    cases u; cases v; unfold Vec16I.sub Vec16I.add Vec16I.neg Vec16I.smul; congr 1 <;> ring
  rw [hsub]
  exact hu.add hv.neg

theorem isInBW16_complete {w : Vec16I} (hw : InBW16 w) : isInBW16 w = true := by
  rcases hw with ⟨a0, a1, a2, a3, a4, q, ⟨kq, hqSum⟩, rfl⟩
  unfold isInBW16
  have ha0 : (((rm14Codeword a0 a1 a2 a3 a4).c0 + 2 * q.c0) % 2 != 0) = a0 := by
    rw [rm14_c0]; cases a0 <;> simp
  have ha1 : xor a0 ((((rm14Codeword a0 a1 a2 a3 a4).c1 + 2 * q.c1) % 2) != 0) = a1 := by
    rw [rm14_c1]; cases a0 <;> cases a1 <;> simp
  have ha2 : xor a0 ((((rm14Codeword a0 a1 a2 a3 a4).c2 + 2 * q.c2) % 2) != 0) = a2 := by
    rw [rm14_c2]; cases a0 <;> cases a2 <;> simp
  have ha3 : xor a0 ((((rm14Codeword a0 a1 a2 a3 a4).c4 + 2 * q.c4) % 2) != 0) = a3 := by
    rw [rm14_c4]; cases a0 <;> cases a3 <;> simp
  have ha4 : xor a0 ((((rm14Codeword a0 a1 a2 a3 a4).c8 + 2 * q.c8) % 2) != 0) = a4 := by
    rw [rm14_c8]; cases a0 <;> cases a4 <;> simp
  dsimp only [Vec16I.add, Vec16I.smul]
  rw [ha0, ha1, ha2, ha3, ha4]
  have hq_rec := vec16I_sub_add_smul2_div2 (rm14Codeword a0 a1 a2 a3 a4) q
  change (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q)).beq
      (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2
        ((Vec16I.sub (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q))
          (rm14Codeword a0 a1 a2 a3 a4)).divInt 2))) &&
      (((Vec16I.sub (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q))
        (rm14Codeword a0 a1 a2 a3 a4)).divInt 2).coordSum ==
        2 * (((Vec16I.sub (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q))
          (rm14Codeword a0 a1 a2 a3 a4)).divInt 2).coordSum / 2)) = true
  rw [hq_rec, hqSum, Int.mul_ediv_cancel_left kq (by omega)]
  have hbeq_self : ∀ v : Vec16I, v.beq v = true := by
    intro v; cases v; simp [Vec16I.beq]
  simp [hbeq_self]

/-! ### 2. First-Principles Proof of `R_cov(2 E₈)² ≤ 4` -/

private def sum8R (f : Fin 8 → ℝ) : ℝ :=
  f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7

private def sum8I (f : Fin 8 → Int) : Int :=
  f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7

private def normSq8R (x : Fin 8 → ℝ) : ℝ :=
  sum8R (fun i => x i * x i)

private def In2E8 (z : Fin 8 → Int) : Prop :=
  (∃ r : Fin 8 → Int, sum8I r % 2 = 0 ∧ ∀ i : Fin 8, z i = 2 * r i) ∨
  (∃ r : Fin 8 → Int, sum8I r % 2 = 0 ∧ ∀ i : Fin 8, z i = 1 + 2 * r i)

private theorem exists_min_fin8 (r : Fin 8 → ℝ) : ∃ i0 : Fin 8, ∀ i : Fin 8, r i0 ≤ r i := by
  have hpair : ∀ (i j : Fin 8), ∃ k : Fin 8, r k ≤ r i ∧ r k ≤ r j := fun i j =>
    if h : r i ≤ r j then ⟨i, le_refl _, h⟩ else ⟨j, le_of_not_ge h, le_refl _⟩
  rcases hpair 0 1 with ⟨k01, h0, h1⟩
  rcases hpair 2 3 with ⟨k23, h2, h3⟩
  rcases hpair 4 5 with ⟨k45, h4, h5⟩
  rcases hpair 6 7 with ⟨k67, h6, h7⟩
  rcases hpair k01 k23 with ⟨k03, ha, hb⟩
  rcases hpair k45 k67 with ⟨k47, hc, hd⟩
  rcases hpair k03 k47 with ⟨k, he, hf⟩
  refine ⟨k, fun i => ?_⟩
  rcases i with ⟨iv, hiv⟩
  interval_cases iv
  · exact he.trans (ha.trans h0)
  · exact he.trans (ha.trans h1)
  · exact he.trans (hb.trans h2)
  · exact he.trans (hb.trans h3)
  · exact hf.trans (hc.trans h4)
  · exact hf.trans (hc.trans h5)
  · exact hf.trans (hd.trans h6)
  · exact hf.trans (hd.trans h7)

private theorem exists_max_fin8 (r : Fin 8 → ℝ) : ∃ i0 : Fin 8, ∀ i : Fin 8, r i ≤ r i0 := by
  rcases exists_min_fin8 (fun i => -r i) with ⟨i0, hi0⟩
  exact ⟨i0, fun i => by linarith [hi0 i]⟩

/-- Core algebraic inequality for `R_cov(2 E₈)² ≤ 4`:
    For all `r : Fin 8 → [0, 1]` with `a = min r` and `b = max r`,
    either `∑ r_i² - 4 b ≤ 0` or `∑ (1 - r_i)² + 4 a ≤ 4`. -/
private theorem e8_cov_core_ineq (r : Fin 8 → ℝ) (_h01 : ∀ i, 0 ≤ r i ∧ r i ≤ 1)
    {a b : ℝ} (ha : ∀ i, a ≤ r i) (hb : ∀ i, r i ≤ b)
    (ha0 : 0 ≤ a) (hab : a ≤ b) (hb1 : b ≤ 1) :
    sum8R (fun i => r i * r i) - 4 * b ≤ 0 ∨
    sum8R (fun i => (1 - r i) * (1 - r i)) + 4 * a - 4 ≤ 0 := by
  have hq : ∀ i : Fin 8, r i * r i ≤ (a + b) * r i - a * b := fun i => by
    have := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (ha i)) (sub_nonpos.mpr (hb i))
    nlinarith
  set S := sum8R r
  have hsum_sq : sum8R (fun i => r i * r i) ≤ (a + b) * S - 8 * a * b := by
    dsimp only [S]; unfold sum8R
    have e0 := hq 0; have e1 := hq 1; have e2 := hq 2; have e3 := hq 3
    have e4 := hq 4; have e5 := hq 5; have e6 := hq 6; have e7 := hq 7
    linarith
  set A := sum8R (fun i => r i * r i) - 4 * b
  set B := sum8R (fun i => (1 - r i) * (1 - r i)) + 4 * a - 4
  have hB_eq : B = 4 - 2 * S + sum8R (fun i => r i * r i) + 4 * a := by
    unfold B S sum8R; ring
  have hA_ub : A ≤ (a + b) * S - 8 * a * b - 4 * b := by linarith
  have hB_ub : B ≤ 4 + (a + b - 2) * S - 8 * a * b + 4 * a := by linarith
  have hcomb : (2 - a - b) * A + (a + b) * B ≤ -4 * (b - a) * (1 - (b - a)) := by
    have hw1 : 0 ≤ 2 - a - b := by linarith
    have hw2 : 0 ≤ a + b := by linarith
    have h1 := mul_le_mul_of_nonneg_left hA_ub hw1
    have h2 := mul_le_mul_of_nonneg_left hB_ub hw2
    have hid : (2 - a - b) * ((a + b) * S - 8 * a * b - 4 * b) +
        (a + b) * (4 + (a + b - 2) * S - 8 * a * b + 4 * a) =
        -4 * (b - a) * (1 - (b - a)) := by ring
    linarith
  have hneg : -4 * (b - a) * (1 - (b - a)) ≤ 0 := by nlinarith
  by_contra hboth
  push Not at hboth
  have hw1 : 0 ≤ 2 - a - b := by linarith
  have hw2 : 0 ≤ a + b := by linarith
  have hpos : 0 < (2 - a - b) * A + (a + b) * B := by
    rcases le_or_gt (a + b) 1 with h | h <;> nlinarith
  linarith

private theorem sum8R_update (f : Fin 8 → ℝ) (i0 : Fin 8) (v : ℝ) :
    sum8R (fun i => if i = i0 then v else f i) = sum8R f - f i0 + v := by
  fin_cases i0 <;> (dsimp [sum8R]; ring)

private theorem sum8I_update (f : Fin 8 → Int) (i0 : Fin 8) (v : Int) :
    sum8I (fun i => if i = i0 then v else f i) = sum8I f - f i0 + v := by
  fin_cases i0 <;> (dsimp [sum8I]; ring)

/-- First-principles proof of `R_cov(2 E₈)² ≤ 4`. -/
private theorem cov_2E8_le_4 (y : Fin 8 → ℝ) :
    ∃ z : Fin 8 → Int, In2E8 z ∧ normSq8R (fun i => y i - (z i : ℝ)) ≤ 4 := by
  let m : Fin 8 → Int := fun i => Int.floor ((y i + 1) / 2)
  let t : Fin 8 → ℝ := fun i => y i - 2 * (m i : ℝ)
  let r : Fin 8 → ℝ := fun i => |t i|
  let s : Fin 8 → Int := fun i => if 0 ≤ t i then 1 else -1
  have ht_b : ∀ i, -1 ≤ t i ∧ t i ≤ 1 := fun i => by
    have hfl : (m i : ℝ) ≤ (y i + 1) / 2 := Int.floor_le _
    have hlt : (y i + 1) / 2 < (m i : ℝ) + 1 := Int.lt_floor_add_one _
    dsimp [t]; constructor <;> linarith
  have hr01 : ∀ i, 0 ≤ r i ∧ r i ≤ 1 := fun i =>
    ⟨abs_nonneg _, abs_le.mpr (ht_b i)⟩
  have hts : ∀ i, t i = (s i : ℝ) * r i := fun i => by
    dsimp [s, r]; split
    · rename_i h; rw [abs_of_nonneg h]; norm_num
    · rename_i h; rw [abs_of_neg (lt_of_not_ge h)]; push_cast; ring
  have hs_pm : ∀ i, s i = 1 ∨ s i = -1 := fun i => by dsimp [s]; split <;> simp
  rcases exists_min_fin8 r with ⟨imin, hmin⟩
  rcases exists_max_fin8 r with ⟨imax, hmax⟩
  have ha0 : 0 ≤ r imin := (hr01 imin).1
  have hab : r imin ≤ r imax := hmin imax
  have hb1 : r imax ≤ 1 := (hr01 imax).2
  rcases e8_cov_core_ineq r hr01 hmin hmax ha0 hab hb1 with hA | hB
  · -- Candidate 1: `2 D₈`
    by_cases hev : sum8I m % 2 = 0
    · refine ⟨fun i => 2 * m i, Or.inl ⟨m, hev, fun _ => rfl⟩, ?_⟩
      have hsq : normSq8R (fun i => y i - ((2 * m i : Int) : ℝ)) = sum8R (fun i => r i * r i) := by
        unfold normSq8R sum8R
        have hc : ∀ i, (y i - ((2 * m i : Int) : ℝ)) * (y i - ((2 * m i : Int) : ℝ)) = r i * r i := fun i => by
          push_cast; rw [show y i - 2 * (m i : ℝ) = t i from rfl, hts i]
          rcases hs_pm i with hs | hs <;> rw [hs] <;> norm_num
        simp only [hc]
      rw [hsq]; linarith
    · -- Flip coordinate `imax`
      let m' : Fin 8 → Int := fun i => if i = imax then m imax + s imax else m i
      have hev' : sum8I m' % 2 = 0 := by
        have hu := sum8I_update m imax (m imax + s imax)
        change sum8I m' = sum8I m - m imax + (m imax + s imax) at hu
        rcases hs_pm imax with hs | hs <;> rw [hs] at hu <;> omega
      refine ⟨fun i => 2 * m' i, Or.inl ⟨m', hev', fun _ => rfl⟩, ?_⟩
      have hsq : normSq8R (fun i => y i - ((2 * m' i : Int) : ℝ)) =
          sum8R (fun i => r i * r i) - r imax * r imax + (2 - r imax) * (2 - r imax) := by
        unfold normSq8R
        have hf : (fun i => (y i - ((2 * m' i : Int) : ℝ)) * (y i - ((2 * m' i : Int) : ℝ))) =
            (fun i => if i = imax then (2 - r imax) * (2 - r imax) else r i * r i) := by
          funext i
          by_cases hi : i = imax
          · subst hi
            simp only [m', ↓reduceIte, Int.cast_mul, Int.cast_ofNat, Int.cast_add]
            have hrew : y i - 2 * ((m i : ℝ) + (s i : ℝ)) = t i - 2 * (s i : ℝ) := by dsimp [t]; ring
            rw [hrew, hts i]
            rcases hs_pm i with hs | hs <;> rw [hs] <;> push_cast <;> ring
          · simp only [m', hi, ↓reduceIte, Int.cast_mul, Int.cast_ofNat]
            rw [show y i - 2 * (m i : ℝ) = t i from rfl, hts i]
            rcases hs_pm i with hs | hs <;> rw [hs] <;> push_cast <;> ring
        rw [hf, sum8R_update]
      rw [hsq]; linarith
  · -- Candidate 2: `1 + 2 D₈`
    let bbit : Fin 8 → Int := fun i => if 0 ≤ t i then 0 else 1
    let q : Fin 8 → Int := fun i => m i - bbit i
    have hq_val : ∀ i, 1 + 2 * q i = 2 * m i + s i := fun i => by
      dsimp [q, bbit, s]; split <;> omega
    by_cases hev : sum8I q % 2 = 0
    · refine ⟨fun i => 1 + 2 * q i, Or.inr ⟨q, hev, fun _ => rfl⟩, ?_⟩
      have hsq : normSq8R (fun i => y i - ((1 + 2 * q i : Int) : ℝ)) =
          sum8R (fun i => (1 - r i) * (1 - r i)) := by
        unfold normSq8R sum8R
        have hc : ∀ i, (y i - ((1 + 2 * q i : Int) : ℝ)) * (y i - ((1 + 2 * q i : Int) : ℝ)) =
            (1 - r i) * (1 - r i) := fun i => by
          rw [hq_val i]; push_cast
          have hrew : y i - (2 * (m i : ℝ) + (s i : ℝ)) = t i - (s i : ℝ) := by dsimp [t]; ring
          rw [hrew, hts i]
          rcases hs_pm i with hs | hs <;> rw [hs] <;> push_cast <;> ring
        simp only [hc]
      rw [hsq]; linarith
    · -- Flip coordinate `imin`
      let q' : Fin 8 → Int := fun i => if i = imin then m imin - (1 - bbit imin) else q i
      have hq'_val : 1 + 2 * q' imin = 2 * m imin - s imin := by
        dsimp [q', bbit, s]; simp only [↓reduceIte]; split <;> omega
      have hev' : sum8I q' % 2 = 0 := by
        have hu := sum8I_update q imin (m imin - (1 - bbit imin))
        change sum8I q' = sum8I q - q imin + (m imin - (1 - bbit imin)) at hu
        have hdiff : (m imin - (1 - bbit imin)) - q imin = 2 * bbit imin - 1 := by dsimp [q]; omega
        omega
      refine ⟨fun i => 1 + 2 * q' i, Or.inr ⟨q', hev', fun _ => rfl⟩, ?_⟩
      have hsq : normSq8R (fun i => y i - ((1 + 2 * q' i : Int) : ℝ)) =
          sum8R (fun i => (1 - r i) * (1 - r i)) - (1 - r imin) * (1 - r imin) +
            (1 + r imin) * (1 + r imin) := by
        unfold normSq8R
        have hf : (fun i => (y i - ((1 + 2 * q' i : Int) : ℝ)) * (y i - ((1 + 2 * q' i : Int) : ℝ))) =
            (fun i => if i = imin then (1 + r imin) * (1 + r imin) else (1 - r i) * (1 - r i)) := by
          funext i
          by_cases hi : i = imin
          · subst hi
            simp only [↓reduceIte, hq'_val]; push_cast
            have hrew : y i - (2 * (m i : ℝ) - (s i : ℝ)) = t i + (s i : ℝ) := by dsimp [t]; ring
            rw [hrew, hts i]
            rcases hs_pm i with hs | hs <;> rw [hs] <;> push_cast <;> ring
          · have hqi : q' i = q i := by dsimp [q']; simp [hi]
            simp only [hi, ↓reduceIte, hqi, hq_val i]; push_cast
            have hrew : y i - (2 * (m i : ℝ) + (s i : ℝ)) = t i - (s i : ℝ) := by dsimp [t]; ring
            rw [hrew, hts i]
            rcases hs_pm i with hs | hs <;> rw [hs] <;> push_cast <;> ring
        rw [hf, sum8R_update]
      rw [hsq]; linarith

/-! ### 3. `R_cov(RM(1,3) + 2 ℤ⁸)² ≤ 2` via `Φ₈` & `R_cov(BW₁₆)² ≤ 6` via `(u, u + z)` -/

private def rm13Bit (a0 a1 a2 a3 : Bool) (i : Fin 8) : Int :=
  let b0 := i.val % 2 == 1
  let b1 := (i.val / 2) % 2 == 1
  let b2 := (i.val / 4) % 2 == 1
  if xor a0 (xor (a1 && b0) (xor (a2 && b1) (a3 && b2))) then 1 else 0

private def InSqrt2E8 (u : Fin 8 → Int) : Prop :=
  ∃ (a0 a1 a2 a3 : Bool) (q : Fin 8 → Int), ∀ i : Fin 8, u i = rm13Bit a0 a1 a2 a3 i + 2 * q i

private theorem exists_rm13_of_pair_parity (p0 p1 p2 p3 a1 : Bool)
    (heven : xor (xor p0 p1) (xor p2 p3) = false) :
    ∃ a0 a2 a3 : Bool,
      (rm13Bit a0 a1 a2 a3 0 == (if p0 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 1 == (if xor p0 a1 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 2 == (if p1 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 3 == (if xor p1 a1 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 4 == (if p2 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 5 == (if xor p2 a1 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 6 == (if p3 then 1 else 0)) &&
      (rm13Bit a0 a1 a2 a3 7 == (if xor p3 a1 then 1 else 0)) = true := by
  revert p0 p1 p2 p3 a1 heven
  decide +kernel

private def phi8R (y : Fin 8 → ℝ) (i : Fin 8) : ℝ :=
  match i.val with
  | 0 => y 0 - y 1 | 1 => y 0 + y 1
  | 2 => y 2 - y 3 | 3 => y 2 + y 3
  | 4 => y 4 - y 5 | 5 => y 4 + y 5
  | 6 => y 6 - y 7 | _ => y 6 + y 7

private def phi8InvI (z : Fin 8 → Int) (i : Fin 8) : Int :=
  match i.val with
  | 0 => (z 0 + z 1) / 2 | 1 => (z 1 - z 0) / 2
  | 2 => (z 2 + z 3) / 2 | 3 => (z 3 - z 2) / 2
  | 4 => (z 4 + z 5) / 2 | 5 => (z 5 - z 4) / 2
  | 6 => (z 6 + z 7) / 2 | _ => (z 7 - z 6) / 2

private theorem phi8InvI_in_sqrt2E8 {z : Fin 8 → Int} (hz : In2E8 z) :
    InSqrt2E8 (phi8InvI z) ∧
    ∀ i : Fin 8, (2 * (phi8InvI z i : ℝ)) =
      match i.val with
      | 0 => (z 0 : ℝ) + (z 1 : ℝ) | 1 => (z 1 : ℝ) - (z 0 : ℝ)
      | 2 => (z 2 : ℝ) + (z 3 : ℝ) | 3 => (z 3 : ℝ) - (z 2 : ℝ)
      | 4 => (z 4 : ℝ) + (z 5 : ℝ) | 5 => (z 5 : ℝ) - (z 4 : ℝ)
      | 6 => (z 6 : ℝ) + (z 7 : ℝ) | _ => (z 7 : ℝ) - (z 6 : ℝ) := by
  have hbuild : ∀ (a1 : Bool) (r : Fin 8 → Int), sum8I r % 2 = 0 →
      (∀ i, z i = (if a1 then 1 else 0) + 2 * r i) →
      InSqrt2E8 (phi8InvI z) ∧
      ∀ i : Fin 8, (2 * (phi8InvI z i : ℝ)) =
        match i.val with
        | 0 => (z 0 : ℝ) + (z 1 : ℝ) | 1 => (z 1 : ℝ) - (z 0 : ℝ)
        | 2 => (z 2 : ℝ) + (z 3 : ℝ) | 3 => (z 3 : ℝ) - (z 2 : ℝ)
        | 4 => (z 4 : ℝ) + (z 5 : ℝ) | 5 => (z 5 : ℝ) - (z 4 : ℝ)
        | 6 => (z 6 : ℝ) + (z 7 : ℝ) | _ => (z 7 : ℝ) - (z 6 : ℝ) := by
    intro a1 r hrSum hzEq
    have hval0 : phi8InvI z 0 = (if a1 then 1 else 0) + r 0 + r 1 := by
      dsimp [phi8InvI]; rw [hzEq 0, hzEq 1]; cases a1 <;> simp <;> omega
    have hval1 : phi8InvI z 1 = r 1 - r 0 := by
      dsimp [phi8InvI]; rw [hzEq 0, hzEq 1]; cases a1 <;> simp <;> omega
    have hval2 : phi8InvI z 2 = (if a1 then 1 else 0) + r 2 + r 3 := by
      dsimp [phi8InvI]; rw [hzEq 2, hzEq 3]; cases a1 <;> simp <;> omega
    have hval3 : phi8InvI z 3 = r 3 - r 2 := by
      dsimp [phi8InvI]; rw [hzEq 2, hzEq 3]; cases a1 <;> simp <;> omega
    have hval4 : phi8InvI z 4 = (if a1 then 1 else 0) + r 4 + r 5 := by
      dsimp [phi8InvI]; rw [hzEq 4, hzEq 5]; cases a1 <;> simp <;> omega
    have hval5 : phi8InvI z 5 = r 5 - r 4 := by
      dsimp [phi8InvI]; rw [hzEq 4, hzEq 5]; cases a1 <;> simp <;> omega
    have hval6 : phi8InvI z 6 = (if a1 then 1 else 0) + r 6 + r 7 := by
      dsimp [phi8InvI]; rw [hzEq 6, hzEq 7]; cases a1 <;> simp <;> omega
    have hval7 : phi8InvI z 7 = r 7 - r 6 := by
      dsimp [phi8InvI]; rw [hzEq 6, hzEq 7]; cases a1 <;> simp <;> omega
    let p0 : Bool := (phi8InvI z 0 % 2) != 0
    let p1 : Bool := (phi8InvI z 2 % 2) != 0
    let p2 : Bool := (phi8InvI z 4 % 2) != 0
    let p3 : Bool := (phi8InvI z 6 % 2) != 0
    have hev : xor (xor p0 p1) (xor p2 p3) = false := by
      unfold sum8I at hrSum
      have hmod_bool : ∀ x : Int, (if (x % 2 != 0) then (1 : Int) else 0) = x % 2 := fun x => by
        cases h : (x % 2 != 0)
        · simp at h; simp [h]
        · simp at h; simp; omega
      have hp0 : (if p0 then (1 : Int) else 0) = ((if a1 then 1 else 0) + r 0 + r 1) % 2 := by
        change (if (phi8InvI z 0 % 2 != 0) then (1 : Int) else 0) = _
        rw [hmod_bool, hval0]
      have hp1 : (if p1 then (1 : Int) else 0) = ((if a1 then 1 else 0) + r 2 + r 3) % 2 := by
        change (if (phi8InvI z 2 % 2 != 0) then (1 : Int) else 0) = _
        rw [hmod_bool, hval2]
      have hp2 : (if p2 then (1 : Int) else 0) = ((if a1 then 1 else 0) + r 4 + r 5) % 2 := by
        change (if (phi8InvI z 4 % 2 != 0) then (1 : Int) else 0) = _
        rw [hmod_bool, hval4]
      have hp3 : (if p3 then (1 : Int) else 0) = ((if a1 then 1 else 0) + r 6 + r 7) % 2 := by
        change (if (phi8InvI z 6 % 2 != 0) then (1 : Int) else 0) = _
        rw [hmod_bool, hval6]
      cases a1 <;> cases hp0c : p0 <;> cases hp1c : p1 <;> cases hp2c : p2 <;> cases hp3c : p3 <;>
        simp [hp0c, hp1c, hp2c, hp3c] at hp0 hp1 hp2 hp3 ⊢ <;> omega
    rcases exists_rm13_of_pair_parity p0 p1 p2 p3 a1 hev with ⟨a0, a2, a3, hrm⟩
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hrm
    rcases hrm with ⟨⟨⟨⟨⟨⟨⟨hm0, hm1⟩, hm2⟩, hm3⟩, hm4⟩, hm5⟩, hm6⟩, hm7⟩
    constructor
    · refine ⟨a0, a1, a2, a3, fun i => (phi8InvI z i - rm13Bit a0 a1 a2 a3 i) / 2, fun i => ?_⟩
      rcases i with ⟨iv, hiv⟩
      interval_cases iv
      · change phi8InvI z 0 = rm13Bit a0 a1 a2 a3 0 + 2 * ((phi8InvI z 0 - rm13Bit a0 a1 a2 a3 0) / 2)
        rw [hm0]; cases hp : p0 <;> (have hpd : p0 = ((phi8InvI z 0 % 2) != 0) := rfl; rw [hp] at hpd; simp at hpd ⊢; omega)
      · change phi8InvI z 1 = rm13Bit a0 a1 a2 a3 1 + 2 * ((phi8InvI z 1 - rm13Bit a0 a1 a2 a3 1) / 2)
        rw [hm1, hval1]; have hpd : p0 = ((phi8InvI z 0 % 2) != 0) := rfl
        rw [hval0] at hpd; cases a1 <;> cases hp : p0 <;> simp [hp] at hpd ⊢ <;> omega
      · change phi8InvI z 2 = rm13Bit a0 a1 a2 a3 2 + 2 * ((phi8InvI z 2 - rm13Bit a0 a1 a2 a3 2) / 2)
        rw [hm2]; cases hp : p1 <;> (have hpd : p1 = ((phi8InvI z 2 % 2) != 0) := rfl; rw [hp] at hpd; simp at hpd ⊢; omega)
      · change phi8InvI z 3 = rm13Bit a0 a1 a2 a3 3 + 2 * ((phi8InvI z 3 - rm13Bit a0 a1 a2 a3 3) / 2)
        rw [hm3, hval3]; have hpd : p1 = ((phi8InvI z 2 % 2) != 0) := rfl
        rw [hval2] at hpd; cases a1 <;> cases hp : p1 <;> simp [hp] at hpd ⊢ <;> omega
      · change phi8InvI z 4 = rm13Bit a0 a1 a2 a3 4 + 2 * ((phi8InvI z 4 - rm13Bit a0 a1 a2 a3 4) / 2)
        rw [hm4]; cases hp : p2 <;> (have hpd : p2 = ((phi8InvI z 4 % 2) != 0) := rfl; rw [hp] at hpd; simp at hpd ⊢; omega)
      · change phi8InvI z 5 = rm13Bit a0 a1 a2 a3 5 + 2 * ((phi8InvI z 5 - rm13Bit a0 a1 a2 a3 5) / 2)
        rw [hm5, hval5]; have hpd : p2 = ((phi8InvI z 4 % 2) != 0) := rfl
        rw [hval4] at hpd; cases a1 <;> cases hp : p2 <;> simp [hp] at hpd ⊢ <;> omega
      · change phi8InvI z 6 = rm13Bit a0 a1 a2 a3 6 + 2 * ((phi8InvI z 6 - rm13Bit a0 a1 a2 a3 6) / 2)
        rw [hm6]; cases hp : p3 <;> (have hpd : p3 = ((phi8InvI z 6 % 2) != 0) := rfl; rw [hp] at hpd; simp at hpd ⊢; omega)
      · change phi8InvI z 7 = rm13Bit a0 a1 a2 a3 7 + 2 * ((phi8InvI z 7 - rm13Bit a0 a1 a2 a3 7) / 2)
        rw [hm7, hval7]; have hpd : p3 = ((phi8InvI z 6 % 2) != 0) := rfl
        rw [hval6] at hpd; cases a1 <;> cases hp : p3 <;> simp [hp] at hpd ⊢ <;> omega
    · intro i
      rcases i with ⟨iv, hiv⟩
      interval_cases iv
      · change 2 * (phi8InvI z 0 : ℝ) = (z 0 : ℝ) + (z 1 : ℝ); rw [hval0, hzEq 0, hzEq 1]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 1 : ℝ) = (z 1 : ℝ) - (z 0 : ℝ); rw [hval1, hzEq 0, hzEq 1]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 2 : ℝ) = (z 2 : ℝ) + (z 3 : ℝ); rw [hval2, hzEq 2, hzEq 3]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 3 : ℝ) = (z 3 : ℝ) - (z 2 : ℝ); rw [hval3, hzEq 2, hzEq 3]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 4 : ℝ) = (z 4 : ℝ) + (z 5 : ℝ); rw [hval4, hzEq 4, hzEq 5]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 5 : ℝ) = (z 5 : ℝ) - (z 4 : ℝ); rw [hval5, hzEq 4, hzEq 5]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 6 : ℝ) = (z 6 : ℝ) + (z 7 : ℝ); rw [hval6, hzEq 6, hzEq 7]; cases a1 <;> simp <;> ring
      · change 2 * (phi8InvI z 7 : ℝ) = (z 7 : ℝ) - (z 6 : ℝ); rw [hval7, hzEq 6, hzEq 7]; cases a1 <;> simp <;> ring
  rcases hz with ⟨r, hr, hz⟩ | ⟨r, hr, hz⟩
  · exact hbuild false r hr (fun i => by simpa using hz i)
  · exact hbuild true r hr (fun i => by simpa using hz i)

private theorem cov_sqrt2E8_le_2 (y : Fin 8 → ℝ) :
    ∃ u : Fin 8 → Int, InSqrt2E8 u ∧ normSq8R (fun i => y i - (u i : ℝ)) ≤ 2 := by
  rcases cov_2E8_le_4 (phi8R y) with ⟨z, hz, hdist⟩
  rcases phi8InvI_in_sqrt2E8 hz with ⟨hu, h2u⟩
  refine ⟨phi8InvI z, hu, ?_⟩
  have hid : 2 * normSq8R (fun i => y i - (phi8InvI z i : ℝ)) =
      normSq8R (fun i => phi8R y i - (z i : ℝ)) := by
    have e0 : 2 * (phi8InvI z 0 : ℝ) = (z 0 : ℝ) + (z 1 : ℝ) := h2u 0
    have e1 : 2 * (phi8InvI z 1 : ℝ) = (z 1 : ℝ) - (z 0 : ℝ) := h2u 1
    have e2 : 2 * (phi8InvI z 2 : ℝ) = (z 2 : ℝ) + (z 3 : ℝ) := h2u 2
    have e3 : 2 * (phi8InvI z 3 : ℝ) = (z 3 : ℝ) - (z 2 : ℝ) := h2u 3
    have e4 : 2 * (phi8InvI z 4 : ℝ) = (z 4 : ℝ) + (z 5 : ℝ) := h2u 4
    have e5 : 2 * (phi8InvI z 5 : ℝ) = (z 5 : ℝ) - (z 4 : ℝ) := h2u 5
    have e6 : 2 * (phi8InvI z 6 : ℝ) = (z 6 : ℝ) + (z 7 : ℝ) := h2u 6
    have e7 : 2 * (phi8InvI z 7 : ℝ) = (z 7 : ℝ) - (z 6 : ℝ) := h2u 7
    unfold normSq8R sum8R phi8R
    have hp0 : (0 : Fin 8).val = 0 := rfl
    have hp1 : (1 : Fin 8).val = 1 := rfl
    have hp2 : (2 : Fin 8).val = 2 := rfl
    have hp3 : (3 : Fin 8).val = 3 := rfl
    have hp4 : (4 : Fin 8).val = 4 := rfl
    have hp5 : (5 : Fin 8).val = 5 := rfl
    have hp6 : (6 : Fin 8).val = 6 := rfl
    have hp7 : (7 : Fin 8).val = 7 := rfl
    simp only [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]
    linarith [
      show 2 * ((y 0 - (phi8InvI z 0 : ℝ)) * (y 0 - (phi8InvI z 0 : ℝ)) +
                (y 1 - (phi8InvI z 1 : ℝ)) * (y 1 - (phi8InvI z 1 : ℝ))) =
           (y 0 - y 1 - (z 0 : ℝ)) * (y 0 - y 1 - (z 0 : ℝ)) +
           (y 0 + y 1 - (z 1 : ℝ)) * (y 0 + y 1 - (z 1 : ℝ)) by
        have h0 : (phi8InvI z 0 : ℝ) = ((z 0 : ℝ) + (z 1 : ℝ)) / 2 := by linarith
        have h1 : (phi8InvI z 1 : ℝ) = ((z 1 : ℝ) - (z 0 : ℝ)) / 2 := by linarith
        rw [h0, h1]; ring,
      show 2 * ((y 2 - (phi8InvI z 2 : ℝ)) * (y 2 - (phi8InvI z 2 : ℝ)) +
                (y 3 - (phi8InvI z 3 : ℝ)) * (y 3 - (phi8InvI z 3 : ℝ))) =
           (y 2 - y 3 - (z 2 : ℝ)) * (y 2 - y 3 - (z 2 : ℝ)) +
           (y 2 + y 3 - (z 3 : ℝ)) * (y 2 + y 3 - (z 3 : ℝ)) by
        have h2 : (phi8InvI z 2 : ℝ) = ((z 2 : ℝ) + (z 3 : ℝ)) / 2 := by linarith
        have h3 : (phi8InvI z 3 : ℝ) = ((z 3 : ℝ) - (z 2 : ℝ)) / 2 := by linarith
        rw [h2, h3]; ring,
      show 2 * ((y 4 - (phi8InvI z 4 : ℝ)) * (y 4 - (phi8InvI z 4 : ℝ)) +
                (y 5 - (phi8InvI z 5 : ℝ)) * (y 5 - (phi8InvI z 5 : ℝ))) =
           (y 4 - y 5 - (z 4 : ℝ)) * (y 4 - y 5 - (z 4 : ℝ)) +
           (y 4 + y 5 - (z 5 : ℝ)) * (y 4 + y 5 - (z 5 : ℝ)) by
        have h4 : (phi8InvI z 4 : ℝ) = ((z 4 : ℝ) + (z 5 : ℝ)) / 2 := by linarith
        have h5 : (phi8InvI z 5 : ℝ) = ((z 5 : ℝ) - (z 4 : ℝ)) / 2 := by linarith
        rw [h4, h5]; ring,
      show 2 * ((y 6 - (phi8InvI z 6 : ℝ)) * (y 6 - (phi8InvI z 6 : ℝ)) +
                (y 7 - (phi8InvI z 7 : ℝ)) * (y 7 - (phi8InvI z 7 : ℝ))) =
           (y 6 - y 7 - (z 6 : ℝ)) * (y 6 - y 7 - (z 6 : ℝ)) +
           (y 6 + y 7 - (z 7 : ℝ)) * (y 6 + y 7 - (z 7 : ℝ)) by
        have h6 : (phi8InvI z 6 : ℝ) = ((z 6 : ℝ) + (z 7 : ℝ)) / 2 := by linarith
        have h7 : (phi8InvI z 7 : ℝ) = ((z 7 : ℝ) - (z 6 : ℝ)) / 2 := by linarith
        rw [h6, h7]; ring]
  linarith

private theorem rm13Bit_sum_even (a0 a1 a2 a3 : Bool) :
    (sum8I (fun i => rm13Bit a0 a1 a2 a3 i)) % 2 = 0 := by
  revert a0 a1 a2 a3
  decide +kernel

private theorem rm14Bit_lo_hi (a0 a1 a2 a3 a4 : Bool) (i : Fin 8) :
    rm14Bit a0 a1 a2 a3 a4 ⟨i.val, by omega⟩ = rm13Bit a0 a1 a2 a3 i ∧
    rm14Bit a0 a1 a2 a3 a4 ⟨i.val + 8, by omega⟩ =
      if a4 then 1 - rm13Bit a0 a1 a2 a3 i else rm13Bit a0 a1 a2 a3 i := by
  revert a0 a1 a2 a3 a4 i
  decide +kernel

private theorem plotkin_inBW16 {u z : Fin 8 → Int} (hu : InSqrt2E8 u) (hz : In2E8 z) :
    InBW16 ⟨u 0, u 1, u 2, u 3, u 4, u 5, u 6, u 7,
            u 0 + z 0, u 1 + z 1, u 2 + z 2, u 3 + z 3,
            u 4 + z 4, u 5 + z 5, u 6 + z 6, u 7 + z 7⟩ := by
  rcases hu with ⟨a0, a1, a2, a3, q0, huEq⟩
  rcases hz with ⟨r, hrEven, hzEq⟩ | ⟨r, hrEven, hzEq⟩
  · -- a4 = false: (u, u + 2r) = (c', c') + 2*(q0, q0 + r)
    let q : Vec16I :=
      ⟨q0 0, q0 1, q0 2, q0 3, q0 4, q0 5, q0 6, q0 7,
       q0 0 + r 0, q0 1 + r 1, q0 2 + r 2, q0 3 + r 3,
       q0 4 + r 4, q0 5 + r 5, q0 6 + r 6, q0 7 + r 7⟩
    refine ⟨a0, a1, a2, a3, false, q, ⟨sum8I q0 + sum8I r / 2, ?_⟩, ?_⟩
    · have hdiv := Int.mul_ediv_add_emod (sum8I r) 2
      dsimp only [q]
      unfold Vec16I.coordSum
      dsimp only
      unfold sum8I at hdiv hrEven ⊢; omega
    · unfold Vec16I.add Vec16I.smul rm14Codeword
      dsimp only [q]
      have h0 : rm14Bit a0 a1 a2 a3 false 0 = rm13Bit a0 a1 a2 a3 0 ∧ rm14Bit a0 a1 a2 a3 false 8 = rm13Bit a0 a1 a2 a3 0 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 0
      have h1 : rm14Bit a0 a1 a2 a3 false 1 = rm13Bit a0 a1 a2 a3 1 ∧ rm14Bit a0 a1 a2 a3 false 9 = rm13Bit a0 a1 a2 a3 1 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 1
      have h2 : rm14Bit a0 a1 a2 a3 false 2 = rm13Bit a0 a1 a2 a3 2 ∧ rm14Bit a0 a1 a2 a3 false 10 = rm13Bit a0 a1 a2 a3 2 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 2
      have h3 : rm14Bit a0 a1 a2 a3 false 3 = rm13Bit a0 a1 a2 a3 3 ∧ rm14Bit a0 a1 a2 a3 false 11 = rm13Bit a0 a1 a2 a3 3 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 3
      have h4 : rm14Bit a0 a1 a2 a3 false 4 = rm13Bit a0 a1 a2 a3 4 ∧ rm14Bit a0 a1 a2 a3 false 12 = rm13Bit a0 a1 a2 a3 4 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 4
      have h5 : rm14Bit a0 a1 a2 a3 false 5 = rm13Bit a0 a1 a2 a3 5 ∧ rm14Bit a0 a1 a2 a3 false 13 = rm13Bit a0 a1 a2 a3 5 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 5
      have h6 : rm14Bit a0 a1 a2 a3 false 6 = rm13Bit a0 a1 a2 a3 6 ∧ rm14Bit a0 a1 a2 a3 false 14 = rm13Bit a0 a1 a2 a3 6 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 6
      have h7 : rm14Bit a0 a1 a2 a3 false 7 = rm13Bit a0 a1 a2 a3 7 ∧ rm14Bit a0 a1 a2 a3 false 15 = rm13Bit a0 a1 a2 a3 7 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 false 7
      congr 1
      · rw [huEq 0, h0.1]
      · rw [huEq 1, h1.1]
      · rw [huEq 2, h2.1]
      · rw [huEq 3, h3.1]
      · rw [huEq 4, h4.1]
      · rw [huEq 5, h5.1]
      · rw [huEq 6, h6.1]
      · rw [huEq 7, h7.1]
      · rw [huEq 0, hzEq 0, h0.2]; ring
      · rw [huEq 1, hzEq 1, h1.2]; ring
      · rw [huEq 2, hzEq 2, h2.2]; ring
      · rw [huEq 3, hzEq 3, h3.2]; ring
      · rw [huEq 4, hzEq 4, h4.2]; ring
      · rw [huEq 5, hzEq 5, h5.2]; ring
      · rw [huEq 6, hzEq 6, h6.2]; ring
      · rw [huEq 7, hzEq 7, h7.2]; ring
  · -- a4 = true: (u, u + 1 + 2r) = (c', 1 - c') + 2*(q0, q0 + r + c')
    let c' : Fin 8 → Int := fun i => rm13Bit a0 a1 a2 a3 i
    let q : Vec16I :=
      ⟨q0 0, q0 1, q0 2, q0 3, q0 4, q0 5, q0 6, q0 7,
       q0 0 + r 0 + c' 0, q0 1 + r 1 + c' 1, q0 2 + r 2 + c' 2, q0 3 + r 3 + c' 3,
       q0 4 + r 4 + c' 4, q0 5 + r 5 + c' 5, q0 6 + r 6 + c' 6, q0 7 + r 7 + c' 7⟩
    have hcEven : (sum8I c') % 2 = 0 := rm13Bit_sum_even a0 a1 a2 a3
    refine ⟨a0, a1, a2, a3, true, q, ⟨sum8I q0 + sum8I r / 2 + sum8I c' / 2, ?_⟩, ?_⟩
    · have hdiv1 := Int.mul_ediv_add_emod (sum8I r) 2
      have hdiv2 := Int.mul_ediv_add_emod (sum8I c') 2
      dsimp only [q]
      unfold Vec16I.coordSum
      dsimp only
      unfold sum8I at hdiv1 hdiv2 hrEven hcEven ⊢; omega
    · unfold Vec16I.add Vec16I.smul rm14Codeword
      dsimp only [q]
      have h0 : rm14Bit a0 a1 a2 a3 true 0 = rm13Bit a0 a1 a2 a3 0 ∧ rm14Bit a0 a1 a2 a3 true 8 = 1 - rm13Bit a0 a1 a2 a3 0 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 0
      have h1 : rm14Bit a0 a1 a2 a3 true 1 = rm13Bit a0 a1 a2 a3 1 ∧ rm14Bit a0 a1 a2 a3 true 9 = 1 - rm13Bit a0 a1 a2 a3 1 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 1
      have h2 : rm14Bit a0 a1 a2 a3 true 2 = rm13Bit a0 a1 a2 a3 2 ∧ rm14Bit a0 a1 a2 a3 true 10 = 1 - rm13Bit a0 a1 a2 a3 2 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 2
      have h3 : rm14Bit a0 a1 a2 a3 true 3 = rm13Bit a0 a1 a2 a3 3 ∧ rm14Bit a0 a1 a2 a3 true 11 = 1 - rm13Bit a0 a1 a2 a3 3 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 3
      have h4 : rm14Bit a0 a1 a2 a3 true 4 = rm13Bit a0 a1 a2 a3 4 ∧ rm14Bit a0 a1 a2 a3 true 12 = 1 - rm13Bit a0 a1 a2 a3 4 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 4
      have h5 : rm14Bit a0 a1 a2 a3 true 5 = rm13Bit a0 a1 a2 a3 5 ∧ rm14Bit a0 a1 a2 a3 true 13 = 1 - rm13Bit a0 a1 a2 a3 5 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 5
      have h6 : rm14Bit a0 a1 a2 a3 true 6 = rm13Bit a0 a1 a2 a3 6 ∧ rm14Bit a0 a1 a2 a3 true 14 = 1 - rm13Bit a0 a1 a2 a3 6 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 6
      have h7 : rm14Bit a0 a1 a2 a3 true 7 = rm13Bit a0 a1 a2 a3 7 ∧ rm14Bit a0 a1 a2 a3 true 15 = 1 - rm13Bit a0 a1 a2 a3 7 := by simpa using rm14Bit_lo_hi a0 a1 a2 a3 true 7
      congr 1
      · rw [huEq 0, h0.1]
      · rw [huEq 1, h1.1]
      · rw [huEq 2, h2.1]
      · rw [huEq 3, h3.1]
      · rw [huEq 4, h4.1]
      · rw [huEq 5, h5.1]
      · rw [huEq 6, h6.1]
      · rw [huEq 7, h7.1]
      · rw [huEq 0, hzEq 0, h0.2]; dsimp [c']; ring
      · rw [huEq 1, hzEq 1, h1.2]; dsimp [c']; ring
      · rw [huEq 2, hzEq 2, h2.2]; dsimp [c']; ring
      · rw [huEq 3, hzEq 3, h3.2]; dsimp [c']; ring
      · rw [huEq 4, hzEq 4, h4.2]; dsimp [c']; ring
      · rw [huEq 5, hzEq 5, h5.2]; dsimp [c']; ring
      · rw [huEq 6, hzEq 6, h6.2]; dsimp [c']; ring
      · rw [huEq 7, hzEq 7, h7.2]; dsimp [c']; ring

/-- First-principles covering radius of `BW₁₆`: `R_cov(BW₁₆)² ≤ 6`. -/
theorem cov_BW16_le_6 (x : Fin 16 → ℝ) :
    ∃ w : Vec16I, InBW16 w ∧ normSqR (fun i => x i - (w.get i : ℝ)) ≤ 6 := by
  let x0 : Fin 8 → ℝ := fun i => x ⟨i.val, by omega⟩
  let x1 : Fin 8 → ℝ := fun i => x ⟨i.val + 8, by omega⟩
  rcases cov_2E8_le_4 (fun i => x1 i - x0 i) with ⟨z, hz, hdz⟩
  rcases cov_sqrt2E8_le_2 (fun i => (x0 i + x1 i - (z i : ℝ)) / 2) with ⟨u, hu, hdu⟩
  let w : Vec16I :=
    ⟨u 0, u 1, u 2, u 3, u 4, u 5, u 6, u 7,
     u 0 + z 0, u 1 + z 1, u 2 + z 2, u 3 + z 3,
     u 4 + z 4, u 5 + z 5, u 6 + z 6, u 7 + z 7⟩
  refine ⟨w, plotkin_inBW16 hu hz, ?_⟩
  have hid : normSqR (fun i => x i - (w.get i : ℝ)) =
      2 * normSq8R (fun i => (x0 i + x1 i - (z i : ℝ)) / 2 - (u i : ℝ)) +
      (1 / 2 : ℝ) * normSq8R (fun i => x1 i - x0 i - (z i : ℝ)) := by
    unfold normSqR inner16R normSq8R sum8R x0 x1
    have hget :
        (w.get 0 : ℝ) = (u 0 : ℝ) ∧ (w.get 1 : ℝ) = (u 1 : ℝ) ∧
        (w.get 2 : ℝ) = (u 2 : ℝ) ∧ (w.get 3 : ℝ) = (u 3 : ℝ) ∧
        (w.get 4 : ℝ) = (u 4 : ℝ) ∧ (w.get 5 : ℝ) = (u 5 : ℝ) ∧
        (w.get 6 : ℝ) = (u 6 : ℝ) ∧ (w.get 7 : ℝ) = (u 7 : ℝ) ∧
        (w.get 8 : ℝ) = (u 0 : ℝ) + (z 0 : ℝ) ∧ (w.get 9 : ℝ) = (u 1 : ℝ) + (z 1 : ℝ) ∧
        (w.get 10 : ℝ) = (u 2 : ℝ) + (z 2 : ℝ) ∧ (w.get 11 : ℝ) = (u 3 : ℝ) + (z 3 : ℝ) ∧
        (w.get 12 : ℝ) = (u 4 : ℝ) + (z 4 : ℝ) ∧ (w.get 13 : ℝ) = (u 5 : ℝ) + (z 5 : ℝ) ∧
        (w.get 14 : ℝ) = (u 6 : ℝ) + (z 6 : ℝ) ∧ (w.get 15 : ℝ) = (u 7 : ℝ) + (z 7 : ℝ) := by
      refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
              by simp [w, Vec16I.get], by simp [w, Vec16I.get],
              by simp [w, Vec16I.get], by simp [w, Vec16I.get],
              by simp [w, Vec16I.get], by simp [w, Vec16I.get],
              by simp [w, Vec16I.get], by simp [w, Vec16I.get]⟩
    rcases hget with ⟨g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15⟩
    dsimp only
    rw [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15]
    change (x 0 - (u 0 : ℝ)) * (x 0 - (u 0 : ℝ)) + (x 1 - (u 1 : ℝ)) * (x 1 - (u 1 : ℝ)) +
      (x 2 - (u 2 : ℝ)) * (x 2 - (u 2 : ℝ)) + (x 3 - (u 3 : ℝ)) * (x 3 - (u 3 : ℝ)) +
      (x 4 - (u 4 : ℝ)) * (x 4 - (u 4 : ℝ)) + (x 5 - (u 5 : ℝ)) * (x 5 - (u 5 : ℝ)) +
      (x 6 - (u 6 : ℝ)) * (x 6 - (u 6 : ℝ)) + (x 7 - (u 7 : ℝ)) * (x 7 - (u 7 : ℝ)) +
      (x 8 - ((u 0 : ℝ) + (z 0 : ℝ))) * (x 8 - ((u 0 : ℝ) + (z 0 : ℝ))) +
      (x 9 - ((u 1 : ℝ) + (z 1 : ℝ))) * (x 9 - ((u 1 : ℝ) + (z 1 : ℝ))) +
      (x 10 - ((u 2 : ℝ) + (z 2 : ℝ))) * (x 10 - ((u 2 : ℝ) + (z 2 : ℝ))) +
      (x 11 - ((u 3 : ℝ) + (z 3 : ℝ))) * (x 11 - ((u 3 : ℝ) + (z 3 : ℝ))) +
      (x 12 - ((u 4 : ℝ) + (z 4 : ℝ))) * (x 12 - ((u 4 : ℝ) + (z 4 : ℝ))) +
      (x 13 - ((u 5 : ℝ) + (z 5 : ℝ))) * (x 13 - ((u 5 : ℝ) + (z 5 : ℝ))) +
      (x 14 - ((u 6 : ℝ) + (z 6 : ℝ))) * (x 14 - ((u 6 : ℝ) + (z 6 : ℝ))) +
      (x 15 - ((u 7 : ℝ) + (z 7 : ℝ))) * (x 15 - ((u 7 : ℝ) + (z 7 : ℝ))) =
      2 * (((x 0 + x 8 - (z 0 : ℝ)) / 2 - (u 0 : ℝ)) * ((x 0 + x 8 - (z 0 : ℝ)) / 2 - (u 0 : ℝ)) +
           ((x 1 + x 9 - (z 1 : ℝ)) / 2 - (u 1 : ℝ)) * ((x 1 + x 9 - (z 1 : ℝ)) / 2 - (u 1 : ℝ)) +
           ((x 2 + x 10 - (z 2 : ℝ)) / 2 - (u 2 : ℝ)) * ((x 2 + x 10 - (z 2 : ℝ)) / 2 - (u 2 : ℝ)) +
           ((x 3 + x 11 - (z 3 : ℝ)) / 2 - (u 3 : ℝ)) * ((x 3 + x 11 - (z 3 : ℝ)) / 2 - (u 3 : ℝ)) +
           ((x 4 + x 12 - (z 4 : ℝ)) / 2 - (u 4 : ℝ)) * ((x 4 + x 12 - (z 4 : ℝ)) / 2 - (u 4 : ℝ)) +
           ((x 5 + x 13 - (z 5 : ℝ)) / 2 - (u 5 : ℝ)) * ((x 5 + x 13 - (z 5 : ℝ)) / 2 - (u 5 : ℝ)) +
           ((x 6 + x 14 - (z 6 : ℝ)) / 2 - (u 6 : ℝ)) * ((x 6 + x 14 - (z 6 : ℝ)) / 2 - (u 6 : ℝ)) +
           ((x 7 + x 15 - (z 7 : ℝ)) / 2 - (u 7 : ℝ)) * ((x 7 + x 15 - (z 7 : ℝ)) / 2 - (u 7 : ℝ))) +
      (1 / 2 : ℝ) * ((x 8 - x 0 - (z 0 : ℝ)) * (x 8 - x 0 - (z 0 : ℝ)) +
                     (x 9 - x 1 - (z 1 : ℝ)) * (x 9 - x 1 - (z 1 : ℝ)) +
                     (x 10 - x 2 - (z 2 : ℝ)) * (x 10 - x 2 - (z 2 : ℝ)) +
                     (x 11 - x 3 - (z 3 : ℝ)) * (x 11 - x 3 - (z 3 : ℝ)) +
                     (x 12 - x 4 - (z 4 : ℝ)) * (x 12 - x 4 - (z 4 : ℝ)) +
                     (x 13 - x 5 - (z 5 : ℝ)) * (x 13 - x 5 - (z 5 : ℝ)) +
                     (x 14 - x 6 - (z 6 : ℝ)) * (x 14 - x 6 - (z 6 : ℝ)) +
                     (x 15 - x 7 - (z 7 : ℝ)) * (x 15 - x 7 - (z 7 : ℝ)))
    ring
  rw [hid]
  linarith

/-- Unconditional covering radius of the `L₅ = (1/16) BW₁₆` Voronoi cell: `‖δ‖² ≤ 3/128`. -/
theorem inVoronoiL5_normSqR_le_3_128 {δ : Fin 16 → ℝ} (hV : InVoronoiL5 δ) :
    normSqR δ ≤ (3 : ℝ) / 128 := by
  rcases cov_BW16_le_6 (fun i => 16 * δ i) with ⟨w, hw, h6⟩
  have h1 := hV w hw
  have hsc : normSqR (fun i => 16 * δ i - (w.get i : ℝ)) =
      256 * normSqR (fun i => δ i - (w.get i : ℝ) / 16) := by
    unfold normSqR inner16R; dsimp only; ring
  rw [hsc] at h6
  linarith

/-! ### 4. Constructive Existence of a Closest `L₅ = (1/16) BW₁₆` Lattice Point -/

private theorem exists_list_min {α : Type} (f : α → ℝ) :
    ∀ l : List α, l ≠ [] → ∃ a ∈ l, ∀ b ∈ l, f a ≤ f b
  | [], h => absurd rfl h
  | [x], _ => ⟨x, List.mem_cons_self .., fun b hb => by simp at hb; rw [hb]⟩
  | x :: y :: rest, _ => by
    rcases exists_list_min f (y :: rest) (by simp) with ⟨m, hm, hmin⟩
    by_cases hxm : f x ≤ f m
    · refine ⟨x, List.mem_cons_self .., fun b hb => ?_⟩
      rcases List.mem_cons.mp hb with rfl | hr
      · exact le_refl _
      · exact hxm.trans (hmin b hr)
    · refine ⟨m, List.mem_cons_of_mem _ hm, fun b hb => ?_⟩
      rcases List.mem_cons.mp hb with rfl | hr
      · exact le_of_not_ge hxm
      · exact hmin b hr

private def intBox (B : Nat) : List Int :=
  (List.range (2 * B + 1)).map (fun n => Int.ofNat n - Int.ofNat B)

private theorem mem_intBox_iff (B : Nat) (z : Int) :
    z ∈ intBox B ↔ -(B : Int) ≤ z ∧ z ≤ (B : Int) := by
  unfold intBox
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨n, hn, rfl⟩; simp only [Int.ofNat_eq_natCast]; omega
  · rintro ⟨h1, h2⟩
    refine ⟨(z + B).toNat, ?_, ?_⟩
    · omega
    · simp only [Int.ofNat_eq_natCast]; omega

private def boxVecs16 (B : Nat) : List Vec16I :=
  let bx := intBox B
  let rec go : Nat → List (List Int)
    | 0 => [[]]
    | k + 1 => (go k).flatMap (fun tl => bx.map (fun x => x :: tl))
  (go 16).filterMap fun l =>
    match l with
    | [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15] =>
      let v : Vec16I := ⟨c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15⟩
      if isInBW16 v then some v else none
    | _ => none

private theorem mem_boxVecs16_iff (B : Nat) (v : Vec16I) :
    v ∈ boxVecs16 B ↔ InBW16 v ∧ ∀ i : Fin 16, -(B : Int) ≤ v.get i ∧ v.get i ≤ (B : Int) := by
  have hgo : ∀ (k : Nat) (l : List Int),
      l ∈ boxVecs16.go (intBox B) k ↔ l.length = k ∧ ∀ z ∈ l, -(B : Int) ≤ z ∧ z ≤ (B : Int) := by
    intro k
    induction k with
    | zero =>
      intro l
      simp only [boxVecs16.go, List.mem_cons, List.not_mem_nil, or_false, List.length_eq_zero_iff]
      constructor
      · rintro rfl; exact ⟨rfl, by simp⟩
      · rintro ⟨rfl, _⟩; rfl
    | succ m ih =>
      intro l
      simp only [boxVecs16.go, List.mem_flatMap, List.mem_map]
      constructor
      · rintro ⟨tl, htl, x, hx, rfl⟩
        rcases (ih tl).mp htl with ⟨hlen, hall⟩
        refine ⟨by simp [hlen], fun z hz => ?_⟩
        rcases List.mem_cons.mp hz with rfl | hrest
        · exact (mem_intBox_iff B z).mp hx
        · exact hall z hrest
      · rintro ⟨hlen, hall⟩
        cases l with
        | nil => simp at hlen
        | cons x tl =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          refine ⟨tl, (ih tl).mpr ⟨hlen, fun z hz => hall z (List.mem_cons_of_mem _ hz)⟩,
            x, (mem_intBox_iff B x).mpr (hall x (List.mem_cons_self ..)), rfl⟩
  unfold boxVecs16
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨l, hl, hsome⟩
    rcases (hgo 16 l).mp hl with ⟨hlen, hall⟩
    match l, hlen with
    | [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15], _ =>
      dsimp only at hsome
      split at hsome
      · rename_i hbw
        simp only [Option.some.injEq] at hsome
        subst hsome
        refine ⟨isInBW16_sound _ hbw, fun i => ?_⟩
        rcases i with ⟨iv, hiv⟩
        interval_cases iv
        · exact hall c0 (by simp)
        · exact hall c1 (by simp)
        · exact hall c2 (by simp)
        · exact hall c3 (by simp)
        · exact hall c4 (by simp)
        · exact hall c5 (by simp)
        · exact hall c6 (by simp)
        · exact hall c7 (by simp)
        · exact hall c8 (by simp)
        · exact hall c9 (by simp)
        · exact hall c10 (by simp)
        · exact hall c11 (by simp)
        · exact hall c12 (by simp)
        · exact hall c13 (by simp)
        · exact hall c14 (by simp)
        · exact hall c15 (by simp)
      · cases hsome
  · rintro ⟨hbw, hbd⟩
    cases v with
    | mk c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 =>
      refine ⟨[c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15], ?_, ?_⟩
      · rw [hgo 16]
        refine ⟨rfl, fun z hz => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hz
        rcases hz with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                       rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact hbd 0
        · exact hbd 1
        · exact hbd 2
        · exact hbd 3
        · exact hbd 4
        · exact hbd 5
        · exact hbd 6
        · exact hbd 7
        · exact hbd 8
        · exact hbd 9
        · exact hbd 10
        · exact hbd 11
        · exact hbd 12
        · exact hbd 13
        · exact hbd 14
        · exact hbd 15
      · dsimp only
        rw [isInBW16_complete hbw]
        rfl

private theorem coord_sq_le_normSqR (x : Fin 16 → ℝ) (i : Fin 16) : x i * x i ≤ normSqR x := by
  unfold normSqR inner16R
  have h0 := mul_self_nonneg (x 0); have h1 := mul_self_nonneg (x 1)
  have h2 := mul_self_nonneg (x 2); have h3 := mul_self_nonneg (x 3)
  have h4 := mul_self_nonneg (x 4); have h5 := mul_self_nonneg (x 5)
  have h6 := mul_self_nonneg (x 6); have h7 := mul_self_nonneg (x 7)
  have h8 := mul_self_nonneg (x 8); have h9 := mul_self_nonneg (x 9)
  have h10 := mul_self_nonneg (x 10); have h11 := mul_self_nonneg (x 11)
  have h12 := mul_self_nonneg (x 12); have h13 := mul_self_nonneg (x 13)
  have h14 := mul_self_nonneg (x 14); have h15 := mul_self_nonneg (x 15)
  rcases i with ⟨iv, hiv⟩
  interval_cases iv
  · change x 0 * x 0 ≤ _; linarith
  · change x 1 * x 1 ≤ _; linarith
  · change x 2 * x 2 ≤ _; linarith
  · change x 3 * x 3 ≤ _; linarith
  · change x 4 * x 4 ≤ _; linarith
  · change x 5 * x 5 ≤ _; linarith
  · change x 6 * x 6 ≤ _; linarith
  · change x 7 * x 7 ≤ _; linarith
  · change x 8 * x 8 ≤ _; linarith
  · change x 9 * x 9 ≤ _; linarith
  · change x 10 * x 10 ≤ _; linarith
  · change x 11 * x 11 ≤ _; linarith
  · change x 12 * x 12 ≤ _; linarith
  · change x 13 * x 13 ≤ _; linarith
  · change x 14 * x 14 ≤ _; linarith
  · change x 15 * x 15 ≤ _; linarith

/-- Every `k : Fin 16 → ℝ` admits a closest point `p/16 ∈ L₅ = (1/16) BW₁₆` such that
    `k - p/16 ∈ V(L₅)`. -/
theorem exists_voronoiL5_closest (k : Fin 16 → ℝ) :
    ∃ p : Vec16I, InBW16 p ∧ InVoronoiL5 (fun i => k i - (p.get i : ℝ) / 16) := by
  let R : ℝ := normSqR k + 1
  have hR1 : 1 ≤ R := by linarith [normSqR_nonneg k]
  let B : Nat := Nat.ceil (32 * R)
  have hB : 32 * R ≤ (B : ℝ) := Nat.le_ceil _
  let z0 : Vec16I := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  have hz0_mem : z0 ∈ boxVecs16 B := by
    rw [mem_boxVecs16_iff]
    refine ⟨InBW16.zero, fun i => ?_⟩
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> (simp only [z0, Vec16I.get]; omega)
  have hne : boxVecs16 B ≠ [] := fun he => by rw [he] at hz0_mem; cases hz0_mem
  rcases exists_list_min (fun p : Vec16I => normSqR (fun i => k i - (p.get i : ℝ) / 16))
      (boxVecs16 B) hne with ⟨pStar, hpMem, hpMin⟩
  have hpBW : InBW16 pStar := ((mem_boxVecs16_iff B pStar).mp hpMem).1
  refine ⟨pStar, hpBW, fun w hw => ?_⟩
  let q := Vec16I.add pStar w
  have hqBW : InBW16 q := hpBW.add hw
  have hq_sub : (fun i => (k i - (pStar.get i : ℝ) / 16) - (w.get i : ℝ) / 16) =
      (fun i => k i - (q.get i : ℝ) / 16) := by
    funext i
    have hadd : (q.get i : ℝ) = (pStar.get i : ℝ) + (w.get i : ℝ) := by
      cases pStar; cases w; rcases i with ⟨iv, hiv⟩
      interval_cases iv <;> simp [q, Vec16I.add, Vec16I.get]
    rw [hadd]; ring
  rw [hq_sub]
  by_cases hqBox : ∀ i : Fin 16, -(B : Int) ≤ q.get i ∧ q.get i ≤ (B : Int)
  · exact hpMin q ((mem_boxVecs16_iff B q).mpr ⟨hqBW, hqBox⟩)
  · push Not at hqBox
    rcases hqBox with ⟨i0, hi0⟩
    have hq_big : (B : ℝ) ≤ |(q.get i0 : ℝ)| := by
      by_cases hneg : -(B : Int) ≤ q.get i0
      · have hgt : (B : Int) < q.get i0 := hi0 hneg
        have hr : (B : ℝ) < (q.get i0 : ℝ) := by exact_mod_cast hgt
        rw [abs_of_pos (by linarith)]; exact hr.le
      · have hlt : q.get i0 < -(B : Int) := lt_of_not_ge hneg
        have hr : (q.get i0 : ℝ) < -(B : ℝ) := by exact_mod_cast hlt
        rw [abs_of_neg (by linarith)]; linarith
    have hk_le : |k i0| ≤ R := by
      have hsq := coord_sq_le_normSqR k i0
      rw [abs_le]
      constructor <;> nlinarith
    have hdiff_ge : R ≤ |k i0 - (q.get i0 : ℝ) / 16| := by
      have h1 : 2 * R ≤ |(q.get i0 : ℝ) / 16| := by
        rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 16)]
        linarith
      have htri := abs_sub_abs_le_abs_sub ((q.get i0 : ℝ) / 16) (k i0)
      rw [abs_sub_comm] at htri
      linarith
    have hq_gt_k : normSqR k ≤ normSqR (fun i => k i - (q.get i : ℝ) / 16) := by
      have h1 := coord_sq_le_normSqR (fun i => k i - (q.get i : ℝ) / 16) i0
      have h2 : R * R ≤ (k i0 - (q.get i0 : ℝ) / 16) * (k i0 - (q.get i0 : ℝ) / 16) := by
        have := mul_self_le_mul_self (by linarith) hdiff_ge
        simpa [abs_mul_abs_self] using this
      nlinarith
    have hp_le_k : normSqR (fun i => k i - (pStar.get i : ℝ) / 16) ≤ normSqR k := by
      have h0 := hpMin z0 hz0_mem
      have hz0_eq : (fun i => k i - (z0.get i : ℝ) / 16) = k := by
        funext i; rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [z0, Vec16I.get]
      rwa [hz0_eq] at h0
    exact hp_le_k.trans hq_gt_k

end BW16Half2
