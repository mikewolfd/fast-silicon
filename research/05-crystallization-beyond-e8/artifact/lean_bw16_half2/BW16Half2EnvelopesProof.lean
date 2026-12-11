/-
  BW16Half2EnvelopesProof.lean
  ============================
  Pure-kernel Lean 4.36 proof of Theorem H2-1 (`bw16_half2_universal_envelopes_sound`):
  All 20 universal exact-dyadic (`D_env = 16384`) 1D quadratic minorants & majorants
  of `1 - cos(r*π/4 + 2*π*y)` on `|y| ≤ 1/4` (`R₈⁺`) and `|y| ≤ 3/8` (`R₁₂⁺`) hold unconditionally.

  Proof architecture (0 `sorry`, 0 `native_decide`, 0 custom axioms):
    1. Alternating Maclaurin bounds for `Real.cos` (degrees 2..16) and `Real.sin` (degrees 1..17)
       via `HasDerivAt` + `monotoneOn_of_deriv_nonneg` on `Set.Ici 0`.
    2. Phase `r = 0`:
       - Majorants (`R₈⁺` & `R₁₂⁺`): 1-line global bound `1 - cos(2πy) ≤ 2π²y²` (`Real.pi_lt_d6`).
       - Minorants (`R₈⁺` & `R₁₂⁺`): single degree-16 alternating polynomial factor `P₁₄(z)`
         monotone decreasing on `z = (2πy)² ∈ [0, 6]` (zero subintervals!).
    3. Phases `r ∈ {1, 2, 3, 4}` (`16` envelopes):
       Pure-`Int` outward-rounded interval arithmetic at scale `S = 10⁹` (`PI_LO/PI_HI` from
       `Real.pi_gt_d20`/`Real.pi_lt_d20`, `S2_LO/S2_HI` from `nlinarith` on `√2`) evaluating
       `cos(A), sin(A)` at subinterval midpoints `m_k` and certifying quadratic Taylor positivity
       on `|t| ≤ h` across `32` (`R₈⁺`) / `64` (`R₁₂⁺`) subintervals via `decide +kernel`.
    4. Phases `r ∈ {5, 6, 7}` (`12` envelopes):
       Derived directly from `r ∈ {3, 2, 1}` via `one_sub_cos_phase_reflect`.
-/
import BW16Half2Envelopes
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

namespace BW16Half2

/-! ### 1. Alternating Maclaurin Bounds for `Real.cos` and `Real.sin` (`x ≥ 0`) -/

private theorem nonneg_of_hasDerivAt_nonneg {f f' : ℝ → ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t) (h0 : 0 ≤ f 0) (hd : ∀ t ≥ 0, 0 ≤ f' t) :
    ∀ x ≥ 0, 0 ≤ f x := by
  intro x hx
  have hmono : MonotoneOn f (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ => (hf t).continuousAt.continuousWithinAt)
      (fun t _ => (hf t).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(hf t).deriv]
        exact hd t (le_of_lt (by simpa [interior_Ici] using ht)))
  exact h0.trans (hmono (Set.mem_Ici.mpr (le_refl 0)) hx hx)

private theorem hasDerivAt_pow_div (n : ℕ) (c : ℝ) (t : ℝ) :
    HasDerivAt (fun x : ℝ => x ^ (n + 1) / c) (((n + 1 : ℝ) * t ^ n) / c) t := by
  have h := (hasDerivAt_pow (n + 1) t).div_const c
  simpa [Nat.cast_add, Nat.cast_one] using h

private noncomputable def polyCos (n : Nat) (x : ℝ) : ℝ :=
  match n with
  | 0 => 1
  | 1 => 1 - x ^ 2 / 2
  | 2 => 1 - x ^ 2 / 2 + x ^ 4 / 24
  | 3 => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720
  | 4 => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 + x ^ 8 / 40320
  | 5 => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 + x ^ 8 / 40320 - x ^ 10 / 3628800
  | 6 => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 + x ^ 8 / 40320 - x ^ 10 / 3628800 +
          x ^ 12 / 479001600
  | 7 => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 + x ^ 8 / 40320 - x ^ 10 / 3628800 +
          x ^ 12 / 479001600 - x ^ 14 / 87178291200
  | _ => 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 + x ^ 8 / 40320 - x ^ 10 / 3628800 +
          x ^ 12 / 479001600 - x ^ 14 / 87178291200 + x ^ 16 / 20922789888000

private noncomputable def polySin (n : Nat) (x : ℝ) : ℝ :=
  match n with
  | 0 => x
  | 1 => x - x ^ 3 / 6
  | 2 => x - x ^ 3 / 6 + x ^ 5 / 120
  | 3 => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040
  | 4 => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040 + x ^ 9 / 362880
  | 5 => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040 + x ^ 9 / 362880 - x ^ 11 / 39916800
  | 6 => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040 + x ^ 9 / 362880 - x ^ 11 / 39916800 +
          x ^ 13 / 6227020800
  | 7 => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040 + x ^ 9 / 362880 - x ^ 11 / 39916800 +
          x ^ 13 / 6227020800 - x ^ 15 / 1307674368000
  | _ => x - x ^ 3 / 6 + x ^ 5 / 120 - x ^ 7 / 5040 + x ^ 9 / 362880 - x ^ 11 / 39916800 +
          x ^ 13 / 6227020800 - x ^ 15 / 1307674368000 + x ^ 17 / 355687428096000

private theorem cos_le_p0 (x : ℝ) : Real.cos x ≤ polyCos 0 x := Real.cos_le_one x

private theorem sin_le_p0 {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ polySin 0 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => t - Real.sin t) (f' := fun t => 1 - Real.cos t)
    (fun t => (hasDerivAt_id t).sub (Real.hasDerivAt_sin t))
    (by simp) (fun t _ => by linarith [Real.cos_le_one t]) x hx
  simp only [polySin]; linarith

private theorem p1_le_cos {x : ℝ} (hx : 0 ≤ x) : polyCos 1 x ≤ Real.cos x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.cos t - (1 - t ^ 2 / 2))
    (f' := fun t => t - Real.sin t)
    (fun t => ((Real.hasDerivAt_cos t).sub ((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t))).congr_deriv (by ring))
    (by simp) (fun t ht => by have := sin_le_p0 ht; simp only [polySin] at this; linarith) x hx
  simp only [polyCos]; linarith

private theorem p1_le_sin {x : ℝ} (hx : 0 ≤ x) : polySin 1 x ≤ Real.sin x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.sin t - (t - t ^ 3 / 6))
    (f' := fun t => Real.cos t - polyCos 1 t)
    (fun t => ((Real.hasDerivAt_sin t).sub ((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t))).congr_deriv (by simp only [polyCos]; ring))
    (by simp) (fun t ht => by linarith [p1_le_cos ht]) x hx
  simp only [polySin]; linarith

private theorem cos_le_p2 {x : ℝ} (hx : 0 ≤ x) : Real.cos x ≤ polyCos 2 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polyCos 2 t - Real.cos t)
    (f' := fun t => Real.sin t - polySin 1 t)
    (fun t => ((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
        (hasDerivAt_pow_div 3 24 t)).sub (Real.hasDerivAt_cos t)).congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [p1_le_sin ht]) x hx
  linarith

private theorem sin_le_p2 {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ polySin 2 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polySin 2 t - Real.sin t)
    (f' := fun t => polyCos 2 t - Real.cos t)
    (fun t => ((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
        (hasDerivAt_pow_div 4 120 t)).sub (Real.hasDerivAt_sin t)).congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [cos_le_p2 ht]) x hx
  linarith

private theorem p3_le_cos {x : ℝ} (hx : 0 ≤ x) : polyCos 3 x ≤ Real.cos x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.cos t - polyCos 3 t)
    (f' := fun t => polySin 2 t - Real.sin t)
    (fun t => ((Real.hasDerivAt_cos t).sub
        ((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t))).congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [sin_le_p2 ht]) x hx
  linarith

private theorem p3_le_sin {x : ℝ} (hx : 0 ≤ x) : polySin 3 x ≤ Real.sin x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.sin t - polySin 3 t)
    (f' := fun t => Real.cos t - polyCos 3 t)
    (fun t => ((Real.hasDerivAt_sin t).sub
        ((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t))).congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [p3_le_cos ht]) x hx
  linarith

private theorem cos_le_p4 {x : ℝ} (hx : 0 ≤ x) : Real.cos x ≤ polyCos 4 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polyCos 4 t - Real.cos t)
    (f' := fun t => Real.sin t - polySin 3 t)
    (fun t => (((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t)).add
          (hasDerivAt_pow_div 7 40320 t)).sub (Real.hasDerivAt_cos t) |>.congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [p3_le_sin ht]) x hx
  linarith

private theorem sin_le_p4 {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ polySin 4 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polySin 4 t - Real.sin t)
    (f' := fun t => polyCos 4 t - Real.cos t)
    (fun t => (((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t)).add
          (hasDerivAt_pow_div 8 362880 t)).sub (Real.hasDerivAt_sin t) |>.congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [cos_le_p4 ht]) x hx
  linarith

private theorem p5_le_cos {x : ℝ} (hx : 0 ≤ x) : polyCos 5 x ≤ Real.cos x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.cos t - polyCos 5 t)
    (f' := fun t => polySin 4 t - Real.sin t)
    (fun t => ((Real.hasDerivAt_cos t).sub
        ((((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t)).add
          (hasDerivAt_pow_div 7 40320 t)).sub (hasDerivAt_pow_div 9 3628800 t))).congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [sin_le_p4 ht]) x hx
  linarith

private theorem p5_le_sin {x : ℝ} (hx : 0 ≤ x) : polySin 5 x ≤ Real.sin x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.sin t - polySin 5 t)
    (f' := fun t => Real.cos t - polyCos 5 t)
    (fun t => ((Real.hasDerivAt_sin t).sub
        ((((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t)).add
          (hasDerivAt_pow_div 8 362880 t)).sub (hasDerivAt_pow_div 10 39916800 t))).congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [p5_le_cos ht]) x hx
  linarith

private theorem cos_le_p6 {x : ℝ} (hx : 0 ≤ x) : Real.cos x ≤ polyCos 6 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polyCos 6 t - Real.cos t)
    (f' := fun t => Real.sin t - polySin 5 t)
    (fun t => ((((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t)).add
          (hasDerivAt_pow_div 7 40320 t)).sub (hasDerivAt_pow_div 9 3628800 t)).add
          (hasDerivAt_pow_div 11 479001600 t) |>.sub (Real.hasDerivAt_cos t) |>.congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [p5_le_sin ht]) x hx
  linarith

private theorem sin_le_p6 {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ polySin 6 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polySin 6 t - Real.sin t)
    (f' := fun t => polyCos 6 t - Real.cos t)
    (fun t => ((((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t)).add
          (hasDerivAt_pow_div 8 362880 t)).sub (hasDerivAt_pow_div 10 39916800 t)).add
          (hasDerivAt_pow_div 12 6227020800 t) |>.sub (Real.hasDerivAt_sin t) |>.congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [cos_le_p6 ht]) x hx
  linarith

private theorem p7_le_cos {x : ℝ} (hx : 0 ≤ x) : polyCos 7 x ≤ Real.cos x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.cos t - polyCos 7 t)
    (f' := fun t => polySin 6 t - Real.sin t)
    (fun t => ((Real.hasDerivAt_cos t).sub
        ((((((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t)).add
          (hasDerivAt_pow_div 7 40320 t)).sub (hasDerivAt_pow_div 9 3628800 t)).add
          (hasDerivAt_pow_div 11 479001600 t)).sub (hasDerivAt_pow_div 13 87178291200 t))).congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [sin_le_p6 ht]) x hx
  linarith

private theorem p7_le_sin {x : ℝ} (hx : 0 ≤ x) : polySin 7 x ≤ Real.sin x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => Real.sin t - polySin 7 t)
    (f' := fun t => Real.cos t - polyCos 7 t)
    (fun t => ((Real.hasDerivAt_sin t).sub
        ((((((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t)).add
          (hasDerivAt_pow_div 8 362880 t)).sub (hasDerivAt_pow_div 10 39916800 t)).add
          (hasDerivAt_pow_div 12 6227020800 t)).sub (hasDerivAt_pow_div 14 1307674368000 t))).congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [p7_le_cos ht]) x hx
  linarith

private theorem cos_le_p8 {x : ℝ} (hx : 0 ≤ x) : Real.cos x ≤ polyCos 8 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polyCos 8 t - Real.cos t)
    (f' := fun t => Real.sin t - polySin 7 t)
    (fun t => ((((((((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_pow_div 1 2 t)).add
          (hasDerivAt_pow_div 3 24 t)).sub (hasDerivAt_pow_div 5 720 t)).add
          (hasDerivAt_pow_div 7 40320 t)).sub (hasDerivAt_pow_div 9 3628800 t)).add
          (hasDerivAt_pow_div 11 479001600 t)).sub (hasDerivAt_pow_div 13 87178291200 t)).add
          (hasDerivAt_pow_div 15 20922789888000 t) |>.sub (Real.hasDerivAt_cos t) |>.congr_deriv (by simp only [polySin]; ring))
    (by simp [polyCos]) (fun t ht => by linarith [p7_le_sin ht]) x hx
  linarith

private theorem sin_le_p8 {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ polySin 8 x := by
  have h := nonneg_of_hasDerivAt_nonneg (f := fun t => polySin 8 t - Real.sin t)
    (f' := fun t => polyCos 8 t - Real.cos t)
    (fun t => ((((((((hasDerivAt_id t).sub (hasDerivAt_pow_div 2 6 t)).add
          (hasDerivAt_pow_div 4 120 t)).sub (hasDerivAt_pow_div 6 5040 t)).add
          (hasDerivAt_pow_div 8 362880 t)).sub (hasDerivAt_pow_div 10 39916800 t)).add
          (hasDerivAt_pow_div 12 6227020800 t)).sub (hasDerivAt_pow_div 14 1307674368000 t)).add
          (hasDerivAt_pow_div 16 355687428096000 t) |>.sub (Real.hasDerivAt_sin t) |>.congr_deriv (by simp only [polyCos]; ring))
    (by simp [polySin]) (fun t ht => by linarith [cos_le_p8 ht]) x hx
  linarith

private theorem p1_le_cos_all (x : ℝ) : polyCos 1 x ≤ Real.cos x := by
  rcases le_total 0 x with hx | hx
  · exact p1_le_cos hx
  · have := p1_le_cos (neg_nonneg.mpr hx)
    rw [Real.cos_neg] at this
    simp only [polyCos] at this ⊢; linarith

private theorem cos_le_p2_all (x : ℝ) : Real.cos x ≤ polyCos 2 x := by
  rcases le_total 0 x with hx | hx
  · exact cos_le_p2 hx
  · have := cos_le_p2 (neg_nonneg.mpr hx)
    rw [Real.cos_neg] at this
    simp only [polyCos] at this ⊢; linarith

private theorem p7_le_cos_all (x : ℝ) : polyCos 7 x ≤ Real.cos x := by
  rcases le_total 0 x with hx | hx
  · exact p7_le_cos hx
  · have := p7_le_cos (neg_nonneg.mpr hx)
    rw [Real.cos_neg] at this
    simp only [polyCos] at this ⊢; linarith

private theorem cos_le_p8_all (x : ℝ) : Real.cos x ≤ polyCos 8 x := by
  rcases le_total 0 x with hx | hx
  · exact cos_le_p8 hx
  · have := cos_le_p8 (neg_nonneg.mpr hx)
    rw [Real.cos_neg] at this
    simp only [polyCos] at this ⊢; linarith

/-! ### 2. Phase `r = 0` Universal Envelopes (Zero Subintervals!) -/

private noncomputable def p14Factor (z : ℝ) : ℝ :=
  1 / 2 - z / 24 + z ^ 2 / 720 - z ^ 3 / 40320 + z ^ 4 / 3628800 -
  z ^ 5 / 479001600 + z ^ 6 / 87178291200 - z ^ 7 / 20922789888000

private theorem p14Factor_hasDerivAt (t : ℝ) :
    HasDerivAt p14Factor
      (-1 / 24 + t / 360 - t ^ 2 / 13440 + t ^ 3 / 907200 - t ^ 4 / 95800320 +
       t ^ 5 / 14529715200 - 7 * t ^ 6 / 20922789888000) t :=
  ((((((((hasDerivAt_const t (1 / 2 : ℝ)).sub ((hasDerivAt_id t).div_const 24)).add
    (hasDerivAt_pow_div 1 720 t)).sub (hasDerivAt_pow_div 2 40320 t)).add
    (hasDerivAt_pow_div 3 3628800 t)).sub (hasDerivAt_pow_div 4 479001600 t)).add
    (hasDerivAt_pow_div 5 87178291200 t)).sub (hasDerivAt_pow_div 6 20922789888000 t)).congr_deriv (by ring)

private theorem p14Factor_antitone_on_0_6 {z1 z2 : ℝ} (h0 : 0 ≤ z1) (h12 : z1 ≤ z2) (h6 : z2 ≤ 6) :
    p14Factor z2 ≤ p14Factor z1 := by
  have hanti : AntitoneOn p14Factor (Set.Icc 0 6) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 6)
    · exact fun t _ => (p14Factor_hasDerivAt t).continuousAt.continuousWithinAt
    · exact fun t _ => (p14Factor_hasDerivAt t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      have ht0 : 0 ≤ t := le_of_lt ht.1
      have ht6 : t ≤ 6 := le_of_lt ht.2
      rw [(p14Factor_hasDerivAt t).deriv]
      have p1 : -1 / 24 + t / 360 ≤ 0 := by linarith
      have p2 : -1 / 13440 + t / 907200 ≤ 0 := by linarith
      have p3 : -1 / 95800320 + t / 14529715200 ≤ 0 := by linarith
      have h2 : t ^ 2 * (-1 / 13440 + t / 907200) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (sq_nonneg t) p2
      have h4 : t ^ 4 * (-1 / 95800320 + t / 14529715200) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by positivity) p3
      have h6' : 0 ≤ 7 * t ^ 6 / 20922789888000 := by positivity
      linarith
  exact hanti ⟨h0, le_trans h12 h6⟩ ⟨le_trans h0 h12, h6⟩ h12

private theorem env_r0_max (y : ℝ) :
    1 - Real.cos (2 * Real.pi * y) ≤ ((323409 : ℝ) * y ^ 2) / 16384 := by
  have h1 := p1_le_cos_all (2 * Real.pi * y)
  simp only [polyCos] at h1
  have hpi_lo : (0 : ℝ) < Real.pi := Real.pi_pos
  have hpi_hi : Real.pi < 3.141593 := Real.pi_lt_d6
  have hpi2 : 2 * Real.pi ^ 2 ≤ (323409 : ℝ) / 16384 := by nlinarith
  have hsq : 0 ≤ y ^ 2 := sq_nonneg y
  have hcos : 1 - Real.cos (2 * Real.pi * y) ≤ 2 * Real.pi ^ 2 * y ^ 2 := by nlinarith
  nlinarith

private theorem env_r0_min_gen {b d2 : ℝ} (_hb0 : 0 ≤ b) (hd2 : 0 ≤ d2)
    (hz6 : (2 * (3.1415926536 : ℝ) * b) ^ 2 ≤ 6)
    (hlb : d2 / 16384 ≤ (2 * (3.1415926535 : ℝ)) ^ 2 * p14Factor ((2 * (3.1415926536 : ℝ) * b) ^ 2))
    {y : ℝ} (hy : |y| ≤ b) :
    (d2 * y ^ 2) / 16384 ≤ 1 - Real.cos (2 * Real.pi * y) := by
  have hpi_lo : (3.1415926535 : ℝ) < Real.pi := by linarith [Real.pi_gt_d20]
  have hpi_hi : Real.pi < (3.1415926536 : ℝ) := by linarith [Real.pi_lt_d20]
  have hcos := cos_le_p8_all (2 * Real.pi * y)
  have hfac : 1 - polyCos 8 (2 * Real.pi * y) = (2 * Real.pi * y) ^ 2 * p14Factor ((2 * Real.pi * y) ^ 2) := by
    simp only [polyCos, p14Factor]; ring
  have hy2 : y ^ 2 ≤ b ^ 2 := by
    have := abs_le.mp hy
    nlinarith
  have hz_le : (2 * Real.pi * y) ^ 2 ≤ (2 * (3.1415926536 : ℝ) * b) ^ 2 := by
    have h1 : (2 * Real.pi) ^ 2 ≤ (2 * (3.1415926536 : ℝ)) ^ 2 := by nlinarith
    have : (2 * Real.pi * y) ^ 2 = (2 * Real.pi) ^ 2 * y ^ 2 := by ring
    have : (2 * (3.1415926536 : ℝ) * b) ^ 2 = (2 * (3.1415926536 : ℝ)) ^ 2 * b ^ 2 := by ring
    nlinarith [sq_nonneg y]
  have hp_ge : p14Factor ((2 * (3.1415926536 : ℝ) * b) ^ 2) ≤ p14Factor ((2 * Real.pi * y) ^ 2) :=
    p14Factor_antitone_on_0_6 (sq_nonneg _) hz_le hz6
  have hp_pos : 0 ≤ p14Factor ((2 * (3.1415926536 : ℝ) * b) ^ 2) := by nlinarith
  have hpi2_ge : (2 * (3.1415926535 : ℝ)) ^ 2 ≤ (2 * Real.pi) ^ 2 := by nlinarith
  have hmain : d2 / 16384 ≤ (2 * Real.pi) ^ 2 * p14Factor ((2 * Real.pi * y) ^ 2) := by
    nlinarith
  have hmul : (d2 / 16384) * y ^ 2 ≤ (2 * Real.pi) ^ 2 * p14Factor ((2 * Real.pi * y) ^ 2) * y ^ 2 :=
    mul_le_mul_of_nonneg_right hmain (sq_nonneg y)
  have hEq : (2 * Real.pi) ^ 2 * p14Factor ((2 * Real.pi * y) ^ 2) * y ^ 2 =
      (2 * Real.pi * y) ^ 2 * p14Factor ((2 * Real.pi * y) ^ 2) := by ring
  linarith

private theorem envR8_r0_sound (y : ℝ) (hy : |y| ≤ (1 : ℝ) / 4) :
    (envR8Min 0).evalR y ≤ 1 - Real.cos ((0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR8Max 0).evalR y := by
  have h0 : (0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y = 2 * Real.pi * y := by ring
  rw [h0]
  constructor
  · have h := env_r0_min_gen (b := 1 / 4) (d2 := 262142) (by norm_num) (by norm_num) (by norm_num)
      (by unfold p14Factor; norm_num) hy
    unfold QuadEnv.evalR envR8Min D_ENV
    norm_num at h ⊢
    linarith
  · have h := env_r0_max y
    unfold QuadEnv.evalR envR8Max D_ENV
    norm_num at h ⊢
    linarith

private theorem envR12_r0_sound (y : ℝ) (hy : |y| ≤ (3 : ℝ) / 8) :
    (envR12Min 0).evalR y ≤ 1 - Real.cos ((0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR12Max 0).evalR y := by
  have h0 : (0 : ℝ) * Real.pi / 4 + 2 * Real.pi * y = 2 * Real.pi * y := by ring
  rw [h0]
  constructor
  · have h := env_r0_min_gen (b := 3 / 8) (d2 := 198891) (by norm_num) (by norm_num) (by norm_num)
      (by unfold p14Factor; norm_num) hy
    unfold QuadEnv.evalR envR12Min D_ENV
    norm_num at h ⊢
    linarith
  · have h := env_r0_max y
    unfold QuadEnv.evalR envR12Max D_ENV
    norm_num at h ⊢
    linarith

/-! ### 3. Pure-`Int` Outward-Rounded Interval Arithmetic (Scale `S = 10⁹`) -/

private def SC : Int := 1000000000
private def PI_LO : Int := 3141592653
private def PI_HI : Int := 3141592654
private def S2_LO : Int := 1414213562
private def S2_HI : Int := 1414213563

private abbrev IV := Int × Int

private def flDiv (a b : Int) : Int := a / b
private def clDiv (a b : Int) : Int := -((-a) / b)

private def min4 (a b c d : Int) : Int := min (min a b) (min c d)
private def max4 (a b c d : Int) : Int := max (max a b) (max c d)

private def ivAdd (x y : IV) : IV := (x.1 + y.1, x.2 + y.2)
private def ivSub (x y : IV) : IV := (x.1 - y.2, x.2 - y.1)
private def ivNeg (x : IV) : IV := (-x.2, -x.1)
private def ivMul (x y : IV) : IV :=
  let p1 := x.1 * y.1; let p2 := x.1 * y.2
  let p3 := x.2 * y.1; let p4 := x.2 * y.2
  (flDiv (min4 p1 p2 p3 p4) SC, clDiv (max4 p1 p2 p3 p4) SC)
private def ivDivNat (x : IV) (n : Int) : IV := (flDiv x.1 n, clDiv x.2 n)
private def ivOfRat (num den : Int) : IV := (flDiv (num * SC) den, clDiv (num * SC) den)

private def ivMem (iv : IV) (x : ℝ) : Prop :=
  (iv.1 : ℝ) / (SC : ℝ) ≤ x ∧ x ≤ (iv.2 : ℝ) / (SC : ℝ)

private theorem flDiv_mul_le (a b : Int) (hb : 0 < b) : b * flDiv a b ≤ a := by
  unfold flDiv
  have h1 := Int.mul_ediv_add_emod a b
  have h2 := Int.emod_nonneg a (ne_of_gt hb)
  omega

private theorem le_clDiv_mul (a b : Int) (hb : 0 < b) : a ≤ b * clDiv a b := by
  unfold clDiv
  have h := flDiv_mul_le (-a) b hb
  unfold flDiv at h
  linarith

private theorem flDiv_le_real (a b : Int) (hb : 0 < b) : (flDiv a b : ℝ) ≤ (a : ℝ) / (b : ℝ) := by
  have hbR : (0 : ℝ) < (b : ℝ) := by exact_mod_cast hb
  rw [le_div_iff₀ hbR]
  have h : (flDiv a b : ℝ) * (b : ℝ) ≤ (a : ℝ) := by
    have hi := flDiv_mul_le a b hb
    have hr : ((b * flDiv a b : Int) : ℝ) ≤ (a : ℝ) := by exact_mod_cast hi
    push_cast at hr; linarith
  exact h

private theorem real_le_clDiv (a b : Int) (hb : 0 < b) : (a : ℝ) / (b : ℝ) ≤ (clDiv a b : ℝ) := by
  have hbR : (0 : ℝ) < (b : ℝ) := by exact_mod_cast hb
  rw [div_le_iff₀ hbR]
  have hi := le_clDiv_mul a b hb
  have hr : (a : ℝ) ≤ ((b * clDiv a b : Int) : ℝ) := by exact_mod_cast hi
  push_cast at hr; linarith

private theorem ivMem_add {ix iy : IV} {x y : ℝ} (hx : ivMem ix x) (hy : ivMem iy y) :
    ivMem (ivAdd ix iy) (x + y) := by
  rcases hx with ⟨hx1, hx2⟩; rcases hy with ⟨hy1, hy2⟩
  unfold ivMem ivAdd; push_cast
  rw [add_div, add_div]
  constructor <;> linarith

private theorem ivMem_sub {ix iy : IV} {x y : ℝ} (hx : ivMem ix x) (hy : ivMem iy y) :
    ivMem (ivSub ix iy) (x - y) := by
  rcases hx with ⟨hx1, hx2⟩; rcases hy with ⟨hy1, hy2⟩
  unfold ivMem ivSub; push_cast
  rw [sub_div, sub_div]
  constructor <;> linarith

private theorem ivMem_neg {ix : IV} {x : ℝ} (hx : ivMem ix x) : ivMem (ivNeg ix) (-x) := by
  rcases hx with ⟨hx1, hx2⟩
  unfold ivMem ivNeg; push_cast
  rw [neg_div, neg_div]
  constructor <;> linarith

private theorem ivMem_ofRat (num den : Int) (hd : 0 < den) :
    ivMem (ivOfRat num den) ((num : ℝ) / (den : ℝ)) := by
  unfold ivMem ivOfRat
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hdR : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hd
  constructor
  · have h1 := flDiv_le_real (num * SC) den hd
    rw [div_le_div_iff₀ hS hdR]
    have h2 : (flDiv (num * SC) den : ℝ) * (den : ℝ) ≤ ((num * SC : Int) : ℝ) := by
      rwa [le_div_iff₀ hdR] at h1
    push_cast at h2; linarith
  · have h1 := real_le_clDiv (num * SC) den hd
    rw [div_le_div_iff₀ hdR hS]
    have h2 : ((num * SC : Int) : ℝ) ≤ (clDiv (num * SC) den : ℝ) * (den : ℝ) := by
      rwa [div_le_iff₀ hdR] at h1
    push_cast at h2; linarith

private theorem ivMem_divNat {ix : IV} {x : ℝ} (hx : ivMem ix x) (n : Int) (hn : 0 < n) :
    ivMem (ivDivNat ix n) (x / (n : ℝ)) := by
  rcases hx with ⟨hx1, hx2⟩
  unfold ivMem ivDivNat
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  constructor
  · have h1 := flDiv_le_real ix.1 n hn
    have h2 : (flDiv ix.1 n : ℝ) / (SC : ℝ) ≤ ((ix.1 : ℝ) / (n : ℝ)) / (SC : ℝ) :=
      div_le_div_of_nonneg_right h1 hS.le
    have h3 : ((ix.1 : ℝ) / (n : ℝ)) / (SC : ℝ) = ((ix.1 : ℝ) / (SC : ℝ)) / (n : ℝ) := by ring
    rw [h3] at h2
    exact h2.trans (div_le_div_of_nonneg_right hx1 hnR.le)
  · have h1 := real_le_clDiv ix.2 n hn
    have h2 : ((ix.2 : ℝ) / (n : ℝ)) / (SC : ℝ) ≤ (clDiv ix.2 n : ℝ) / (SC : ℝ) :=
      div_le_div_of_nonneg_right h1 hS.le
    have h3 : ((ix.2 : ℝ) / (n : ℝ)) / (SC : ℝ) = ((ix.2 : ℝ) / (SC : ℝ)) / (n : ℝ) := by ring
    rw [h3] at h2
    exact (div_le_div_of_nonneg_right hx2 hnR.le).trans h2

private theorem ivMem_mul {ix iy : IV} {x y : ℝ} (hx : ivMem ix x) (hy : ivMem iy y) :
    ivMem (ivMul ix iy) (x * y) := by
  rcases hx with ⟨hx1, hx2⟩; rcases hy with ⟨hy1, hy2⟩
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hS_i : (0 : Int) < SC := by unfold SC; omega
  set a := (ix.1 : ℝ) / (SC : ℝ)
  set b := (ix.2 : ℝ) / (SC : ℝ)
  set c := (iy.1 : ℝ) / (SC : ℝ)
  set d := (iy.2 : ℝ) / (SC : ℝ)
  have hlo : min (min (a * c) (a * d)) (min (b * c) (b * d)) ≤ x * y := by
    rcases le_total 0 x with hx0 | hx0
    · have h1 : x * c ≤ x * y := mul_le_mul_of_nonneg_left hy1 hx0
      rcases le_total 0 c with hc0 | hc0
      · have h2 : a * c ≤ x * c := mul_le_mul_of_nonneg_right hx1 hc0
        exact le_trans (min_le_of_left_le (min_le_left _ _)) (h2.trans h1)
      · have h2 : b * c ≤ x * c := mul_le_mul_of_nonpos_right hx2 hc0
        exact le_trans (min_le_of_right_le (min_le_left _ _)) (h2.trans h1)
    · have h1 : x * d ≤ x * y := mul_le_mul_of_nonpos_left hy2 hx0
      rcases le_total 0 d with hd0 | hd0
      · have h2 : a * d ≤ x * d := mul_le_mul_of_nonneg_right hx1 hd0
        exact le_trans (min_le_of_left_le (min_le_right _ _)) (h2.trans h1)
      · have h2 : b * d ≤ x * d := mul_le_mul_of_nonpos_right hx2 hd0
        exact le_trans (min_le_of_right_le (min_le_right _ _)) (h2.trans h1)
  have hhi : x * y ≤ max (max (a * c) (a * d)) (max (b * c) (b * d)) := by
    rcases le_total 0 x with hx0 | hx0
    · have h1 : x * y ≤ x * d := mul_le_mul_of_nonneg_left hy2 hx0
      rcases le_total 0 d with hd0 | hd0
      · have h2 : x * d ≤ b * d := mul_le_mul_of_nonneg_right hx2 hd0
        exact (h1.trans h2).trans (le_max_of_le_right (le_max_right _ _))
      · have h2 : x * d ≤ a * d := mul_le_mul_of_nonpos_right hx1 hd0
        exact (h1.trans h2).trans (le_max_of_le_left (le_max_right _ _))
    · have h1 : x * y ≤ x * c := mul_le_mul_of_nonpos_left hy1 hx0
      rcases le_total 0 c with hc0 | hc0
      · have h2 : x * c ≤ b * c := mul_le_mul_of_nonneg_right hx2 hc0
        exact (h1.trans h2).trans (le_max_of_le_right (le_max_left _ _))
      · have h2 : x * c ≤ a * c := mul_le_mul_of_nonpos_right hx1 hc0
        exact (h1.trans h2).trans (le_max_of_le_left (le_max_left _ _))
  unfold ivMem ivMul min4 max4
  dsimp only
  constructor
  · have hf := flDiv_le_real (min (min (ix.1 * iy.1) (ix.1 * iy.2)) (min (ix.2 * iy.1) (ix.2 * iy.2))) SC hS_i
    have hcast : ((min (min (ix.1 * iy.1) (ix.1 * iy.2)) (min (ix.2 * iy.1) (ix.2 * iy.2)) : Int) : ℝ) /
        ((SC : ℝ) * (SC : ℝ)) = min (min (a * c) (a * d)) (min (b * c) (b * d)) := by
      simp only [a, b, c, d, Int.cast_min, Int.cast_mul, ← min_div_div_right (mul_nonneg hS.le hS.le)]
      congr 1 <;> congr 1 <;> ring
    have hdiv : (flDiv (min (min (ix.1 * iy.1) (ix.1 * iy.2)) (min (ix.2 * iy.1) (ix.2 * iy.2))) SC : ℝ) / (SC : ℝ) ≤
        ((min (min (ix.1 * iy.1) (ix.1 * iy.2)) (min (ix.2 * iy.1) (ix.2 * iy.2)) : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
      rw [← div_div]
      exact div_le_div_of_nonneg_right hf hS.le
    rw [hcast] at hdiv
    exact hdiv.trans hlo
  · have hc := real_le_clDiv (max (max (ix.1 * iy.1) (ix.1 * iy.2)) (max (ix.2 * iy.1) (ix.2 * iy.2))) SC hS_i
    have hcast : ((max (max (ix.1 * iy.1) (ix.1 * iy.2)) (max (ix.2 * iy.1) (ix.2 * iy.2)) : Int) : ℝ) /
        ((SC : ℝ) * (SC : ℝ)) = max (max (a * c) (a * d)) (max (b * c) (b * d)) := by
      simp only [a, b, c, d, Int.cast_max, Int.cast_mul, ← max_div_div_right (mul_nonneg hS.le hS.le)]
      congr 1 <;> congr 1 <;> ring
    have hdiv : ((max (max (ix.1 * iy.1) (ix.1 * iy.2)) (max (ix.2 * iy.1) (ix.2 * iy.2)) : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) ≤
        (clDiv (max (max (ix.1 * iy.1) (ix.1 * iy.2)) (max (ix.2 * iy.1) (ix.2 * iy.2))) SC : ℝ) / (SC : ℝ) := by
      rw [← div_div]
      exact div_le_div_of_nonneg_right hc hS.le
    rw [hcast] at hdiv
    exact hhi.trans hdiv

private theorem ivMem_one : ivMem (SC, SC) 1 := by
  unfold ivMem SC; norm_num

private theorem ivMem_zero : ivMem (0, 0) 0 := by
  unfold ivMem SC; norm_num

private theorem ivMem_pi : ivMem (PI_LO, PI_HI) Real.pi := by
  unfold ivMem PI_LO PI_HI SC
  constructor <;> linarith [Real.pi_gt_d20, Real.pi_lt_d20]

private def TWO_PI_IV : IV := (2 * PI_LO, 2 * PI_HI)
private def TWO_PI2_IV : IV := ivDivNat (ivMul TWO_PI_IV TWO_PI_IV) 2

private theorem ivMem_twoPi : ivMem TWO_PI_IV (2 * Real.pi) := by
  have h := ivMem_add ivMem_pi ivMem_pi
  unfold ivAdd at h
  have heq : (PI_LO + PI_LO, PI_HI + PI_HI) = TWO_PI_IV := by decide
  rw [heq] at h
  simpa [two_mul] using h

private theorem ivMem_sqrt2 : ivMem (S2_LO, S2_HI) (Real.sqrt 2) := by
  unfold ivMem S2_LO S2_HI SC
  have hpos : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have hsq : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  constructor <;> nlinarith

/-! ### 4. Computable `ivCos` / `ivSin` + Subinterval Quadratic Positivity Verifier -/

private def ivCos (u : IV) : IV :=
  let u2 := ivMul u u
  let t1 := ivDivNat u2 2
  let t2 := ivDivNat (ivMul t1 u2) 12
  let t3 := ivDivNat (ivMul t2 u2) 30
  let t4 := ivDivNat (ivMul t3 u2) 56
  let t5 := ivDivNat (ivMul t4 u2) 90
  let t6 := ivDivNat (ivMul t5 u2) 132
  let t7 := ivDivNat (ivMul t6 u2) 182
  let t8 := ivDivNat (ivMul t7 u2) 240
  let acc := ivSub (ivAdd (ivSub (ivAdd (ivSub (ivAdd (ivSub (SC, SC) t1) t2) t3) t4) t5) t6) t7
  (acc.1, acc.2 + max 0 t8.2)

private def ivSinNonneg (u : IV) : IV :=
  let u2 := ivMul u u
  let t1 := ivDivNat (ivMul u u2) 6
  let t2 := ivDivNat (ivMul t1 u2) 20
  let t3 := ivDivNat (ivMul t2 u2) 42
  let t4 := ivDivNat (ivMul t3 u2) 72
  let t5 := ivDivNat (ivMul t4 u2) 110
  let t6 := ivDivNat (ivMul t5 u2) 156
  let t7 := ivDivNat (ivMul t6 u2) 210
  let t8 := ivDivNat (ivMul t7 u2) 272
  let acc := ivSub (ivAdd (ivSub (ivAdd (ivSub (ivAdd (ivSub u t1) t2) t3) t4) t5) t6) t7
  (acc.1, acc.2 + max 0 t8.2)

private def ivSin (u : IV) : IV :=
  if decide (u.2 ≤ 0) then ivNeg (ivSinNonneg (ivNeg u))
  else ivSinNonneg u

private theorem ivMem_cos {u : IV} {x : ℝ} (hu : ivMem u x) : ivMem (ivCos u) (Real.cos x) := by
  have hu2 := ivMem_mul hu hu
  have ht1 := ivMem_divNat hu2 2 (by omega)
  have ht2 := ivMem_divNat (ivMem_mul ht1 hu2) 12 (by omega)
  have ht3 := ivMem_divNat (ivMem_mul ht2 hu2) 30 (by omega)
  have ht4 := ivMem_divNat (ivMem_mul ht3 hu2) 56 (by omega)
  have ht5 := ivMem_divNat (ivMem_mul ht4 hu2) 90 (by omega)
  have ht6 := ivMem_divNat (ivMem_mul ht5 hu2) 132 (by omega)
  have ht7 := ivMem_divNat (ivMem_mul ht6 hu2) 182 (by omega)
  have ht8 := ivMem_divNat (ivMem_mul ht7 hu2) 240 (by omega)
  have hacc := ivMem_sub (ivMem_add (ivMem_sub (ivMem_add (ivMem_sub (ivMem_add (ivMem_sub ivMem_one ht1) ht2) ht3) ht4) ht5) ht6) ht7
  have hp7 : (1 - x * x / (2 : ℝ) + x * x / (2 : ℝ) * (x * x) / (12 : ℝ) -
      x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) +
      x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) * (x * x) / (56 : ℝ) -
      x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) * (x * x) / (56 : ℝ) * (x * x) / (90 : ℝ) +
      x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) * (x * x) / (56 : ℝ) * (x * x) / (90 : ℝ) * (x * x) / (132 : ℝ) -
      x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) * (x * x) / (56 : ℝ) * (x * x) / (90 : ℝ) * (x * x) / (132 : ℝ) * (x * x) / (182 : ℝ)) = polyCos 7 x := by
    simp only [polyCos]; ring
  have ht8_eq : x * x / (2 : ℝ) * (x * x) / (12 : ℝ) * (x * x) / (30 : ℝ) * (x * x) / (56 : ℝ) *
      (x * x) / (90 : ℝ) * (x * x) / (132 : ℝ) * (x * x) / (182 : ℝ) * (x * x) / (240 : ℝ) =
      x ^ 16 / 20922789888000 := by ring
  have hp8 : polyCos 8 x = polyCos 7 x + x ^ 16 / 20922789888000 := by simp only [polyCos]
  have hcos_lo := p7_le_cos_all x
  have hcos_hi := cos_le_p8_all x
  unfold ivMem ivCos
  dsimp only
  set u2 := ivMul u u
  set t1 := ivDivNat u2 2
  set t2 := ivDivNat (ivMul t1 u2) 12
  set t3 := ivDivNat (ivMul t2 u2) 30
  set t4 := ivDivNat (ivMul t3 u2) 56
  set t5 := ivDivNat (ivMul t4 u2) 90
  set t6 := ivDivNat (ivMul t5 u2) 132
  set t7 := ivDivNat (ivMul t6 u2) 182
  set t8 := ivDivNat (ivMul t7 u2) 240
  rcases hacc with ⟨ha1, ha2⟩
  rcases ht8 with ⟨_, hb2⟩
  push_cast at ha1 ha2 hb2 ⊢
  rw [hp7] at ha1 ha2
  rw [ht8_eq] at hb2
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hmax2 : (t8.2 : ℝ) ≤ max (0 : ℝ) (t8.2 : ℝ) := le_max_right 0 (t8.2 : ℝ)
  constructor
  · exact ha1.trans hcos_lo
  · have hdiv : (t8.2 : ℝ) / (SC : ℝ) ≤ max (0 : ℝ) (t8.2 : ℝ) / (SC : ℝ) :=
      div_le_div_of_nonneg_right hmax2 hS.le
    rw [add_div]
    linarith

private theorem ivMem_sinNonneg {u : IV} {x : ℝ} (hu : ivMem u x) (hx : 0 ≤ x) :
    ivMem (ivSinNonneg u) (Real.sin x) := by
  have hu2 := ivMem_mul hu hu
  have ht1 := ivMem_divNat (ivMem_mul hu hu2) 6 (by omega)
  have ht2 := ivMem_divNat (ivMem_mul ht1 hu2) 20 (by omega)
  have ht3 := ivMem_divNat (ivMem_mul ht2 hu2) 42 (by omega)
  have ht4 := ivMem_divNat (ivMem_mul ht3 hu2) 72 (by omega)
  have ht5 := ivMem_divNat (ivMem_mul ht4 hu2) 110 (by omega)
  have ht6 := ivMem_divNat (ivMem_mul ht5 hu2) 156 (by omega)
  have ht7 := ivMem_divNat (ivMem_mul ht6 hu2) 210 (by omega)
  have ht8 := ivMem_divNat (ivMem_mul ht7 hu2) 272 (by omega)
  have hacc := ivMem_sub (ivMem_add (ivMem_sub (ivMem_add (ivMem_sub (ivMem_add (ivMem_sub hu ht1) ht2) ht3) ht4) ht5) ht6) ht7
  have hp7 : (x - x * (x * x) / (6 : ℝ) + x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) -
      x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) +
      x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) * (x * x) / (72 : ℝ) -
      x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) * (x * x) / (72 : ℝ) * (x * x) / (110 : ℝ) +
      x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) * (x * x) / (72 : ℝ) * (x * x) / (110 : ℝ) * (x * x) / (156 : ℝ) -
      x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) * (x * x) / (72 : ℝ) * (x * x) / (110 : ℝ) * (x * x) / (156 : ℝ) * (x * x) / (210 : ℝ)) = polySin 7 x := by
    simp only [polySin]; ring
  have ht8_eq : x * (x * x) / (6 : ℝ) * (x * x) / (20 : ℝ) * (x * x) / (42 : ℝ) * (x * x) / (72 : ℝ) *
      (x * x) / (110 : ℝ) * (x * x) / (156 : ℝ) * (x * x) / (210 : ℝ) * (x * x) / (272 : ℝ) =
      x ^ 17 / 355687428096000 := by ring
  have hp8 : polySin 8 x = polySin 7 x + x ^ 17 / 355687428096000 := by simp only [polySin]
  have hsin_lo := p7_le_sin hx
  have hsin_hi := sin_le_p8 hx
  unfold ivMem ivSinNonneg
  dsimp only
  set u2 := ivMul u u
  set t1 := ivDivNat (ivMul u u2) 6
  set t2 := ivDivNat (ivMul t1 u2) 20
  set t3 := ivDivNat (ivMul t2 u2) 42
  set t4 := ivDivNat (ivMul t3 u2) 72
  set t5 := ivDivNat (ivMul t4 u2) 110
  set t6 := ivDivNat (ivMul t5 u2) 156
  set t7 := ivDivNat (ivMul t6 u2) 210
  set t8 := ivDivNat (ivMul t7 u2) 272
  rcases hacc with ⟨ha1, ha2⟩
  rcases ht8 with ⟨_, hb2⟩
  push_cast at ha1 ha2 hb2 ⊢
  rw [hp7] at ha1 ha2
  rw [ht8_eq] at hb2
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hmax2 : (t8.2 : ℝ) ≤ max (0 : ℝ) (t8.2 : ℝ) := le_max_right 0 (t8.2 : ℝ)
  constructor
  · exact ha1.trans hsin_lo
  · have hdiv : (t8.2 : ℝ) / (SC : ℝ) ≤ max (0 : ℝ) (t8.2 : ℝ) / (SC : ℝ) :=
      div_le_div_of_nonneg_right hmax2 hS.le
    rw [add_div]
    linarith

private theorem ivMem_sin {u : IV} {x : ℝ} (hu : ivMem u x) (hsgn : u.2 ≤ 0 ∨ 0 ≤ u.1) :
    ivMem (ivSin u) (Real.sin x) := by
  unfold ivSin
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  by_cases hneg : u.2 ≤ 0
  · simp only [decide_eq_true hneg, ↓reduceIte]
    have hxle : x ≤ 0 := by
      have : (u.2 : ℝ) / (SC : ℝ) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast hneg) hS.le
      linarith [hu.2]
    have h := ivMem_neg (ivMem_sinNonneg (ivMem_neg hu) (neg_nonneg.mpr hxle))
    simpa [Real.sin_neg] using h
  · simp only [decide_eq_false hneg, Bool.false_eq_true, ↓reduceIte]
    have hu1 : 0 ≤ u.1 := by rcases hsgn with h | h; exact absurd h hneg; exact h
    have hxge : 0 ≤ x := by
      have : (0 : ℝ) ≤ (u.1 : ℝ) / (SC : ℝ) := div_nonneg (by exact_mod_cast hu1) hS.le
      linarith [hu.1]
    exact ivMem_sinNonneg hu hxge

private def crSrIV (r : Nat) : IV × IV :=
  let hS2 := ivDivNat (S2_LO, S2_HI) 2
  match r with
  | 1 => (hS2, hS2)
  | 2 => ((0, 0), (SC, SC))
  | 3 => (ivNeg hS2, hS2)
  | _ => ((-SC, -SC), (0, 0))

private theorem ivMem_crSr (r : Nat) (hr : r = 1 ∨ r = 2 ∨ r = 3 ∨ r = 4) :
    ivMem (crSrIV r).1 (Real.cos ((r : ℝ) * Real.pi / 4)) ∧
    ivMem (crSrIV r).2 (Real.sin ((r : ℝ) * Real.pi / 4)) := by
  rcases hr with rfl | rfl | rfl | rfl
  · -- r = 1
    simp only [Nat.cast_one]
    have hc : Real.cos ((1 : ℝ) * Real.pi / 4) = Real.sqrt 2 / 2 := by
      simp [Real.cos_pi_div_four]
    have hs : Real.sin ((1 : ℝ) * Real.pi / 4) = Real.sqrt 2 / 2 := by
      simp [Real.sin_pi_div_four]
    rw [hc, hs]; unfold crSrIV
    exact ⟨ivMem_divNat ivMem_sqrt2 2 (by omega), ivMem_divNat ivMem_sqrt2 2 (by omega)⟩
  · -- r = 2
    simp only [Nat.cast_ofNat]
    have h2 : (2 : ℝ) * Real.pi / 4 = Real.pi / 2 := by ring
    rw [h2, Real.cos_pi_div_two, Real.sin_pi_div_two]
    exact ⟨ivMem_zero, ivMem_one⟩
  · -- r = 3
    simp only [Nat.cast_ofNat]
    have h3 : (3 : ℝ) * Real.pi / 4 = Real.pi - Real.pi / 4 := by ring
    rw [h3, Real.cos_pi_sub, Real.sin_pi_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]
    unfold crSrIV
    exact ⟨ivMem_neg (ivMem_divNat ivMem_sqrt2 2 (by omega)), ivMem_divNat ivMem_sqrt2 2 (by omega)⟩
  · -- r = 4
    simp only [Nat.cast_ofNat]
    have h4 : (4 : ℝ) * Real.pi / 4 = Real.pi := by ring
    rw [h4, Real.cos_pi, Real.sin_pi]
    unfold crSrIV
    exact ⟨by simpa [ivNeg] using ivMem_neg ivMem_one, ivMem_zero⟩

private def checkSubinterval (bNum bDen r : Nat) (q : QuadEnv) (sgn : Int) (M k : Nat) : Bool :=
  let hDen : Int := Int.ofNat (bDen * M)
  let hIV := ivOfRat (Int.ofNat bNum) hDen
  let uh := (ivMul TWO_PI_IV hIV).2
  let uh2 := clDiv (uh * uh) SC
  let uh3 := clDiv (uh2 * uh) SC
  let uh4 := clDiv (uh3 * uh) SC
  let err := clDiv uh3 6 + clDiv uh4 24
  let mNum : Int := (2 * Int.ofNat k + 1 - Int.ofNat M) * Int.ofNat bNum
  let mDen : Int := hDen
  let mIV := ivOfRat mNum mDen
  let uM := ivMul TWO_PI_IV mIV
  if !(decide (uM.2 ≤ 0) || decide (0 ≤ uM.1)) then false
  else
    let cm := ivCos uM
    let sm := ivSin uM
    let (cr, sr) := crSrIV r
    let cA := ivSub (ivMul cr cm) (ivMul sr sm)
    let sA := ivAdd (ivMul sr cm) (ivMul cr sm)
    let q0 := ivOfRat (q.d0 * mDen * mDen + q.d1 * mNum * mDen + q.d2 * mNum * mNum) (D_ENV * mDen * mDen)
    let q1 := ivOfRat (q.d1 * mDen + 2 * q.d2 * mNum) (D_ENV * mDen)
    let q2 := ivOfRat q.d2 D_ENV
    let a0Raw := ivSub (ivSub (SC, SC) cA) q0
    let a1Raw := ivSub (ivMul TWO_PI_IV sA) q1
    let a2Raw := ivSub (ivMul TWO_PI2_IV cA) q2
    let (a0, a1, a2) := if sgn == 1 then (a0Raw, a1Raw, a2Raw) else (ivNeg a0Raw, ivNeg a1Raw, ivNeg a2Raw)
    let c0Lo := a0.1 - err
    let hLo := hIV.1
    let hHi := hIV.2
    let h2Hi := clDiv (hHi * hHi) SC
    let h2Lo := flDiv (hLo * hLo) SC
    let a1Abs := max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs)
    let okA := decide (0 ≤ c0Lo + flDiv (min 0 a2.1 * h2Hi) SC - clDiv (a1Abs * hHi) SC)
    let okB := decide (0 < a2.1) && decide (0 < c0Lo) && decide (a1Abs * a1Abs ≤ 4 * a2.1 * c0Lo)
    let okC := decide (0 < a2.1) && decide (2 * clDiv (a2.2 * hHi) SC ≤ a1.1) &&
               decide (0 ≤ c0Lo - clDiv (a1.2 * hHi) SC + flDiv (a2.1 * h2Lo) SC)
    let okD := decide (0 < a2.1) && decide (a1.2 ≤ -(2 * clDiv (a2.2 * hHi) SC)) &&
               decide (0 ≤ c0Lo + flDiv (a1.1 * hHi) SC + flDiv (a2.1 * h2Lo) SC)
    decide (0 ≤ hLo) && (okA || okB || okC || okD)

private def checkAllSubintervals (bNum bDen r : Nat) (q : QuadEnv) (sgn : Int) (M : Nat) : Nat → Bool
  | 0 => true
  | k + 1 => checkSubinterval bNum bDen r q sgn M k && checkAllSubintervals bNum bDen r q sgn M k

private theorem checkAllSubintervals_mem {bNum bDen r M : Nat} {q : QuadEnv} {sgn : Int}
    (n : Nat) (h : checkAllSubintervals bNum bDen r q sgn M n = true) :
    ∀ k < n, checkSubinterval bNum bDen r q sgn M k = true := by
  induction n with
  | zero => intro k hk; omega
  | succ m ih =>
    unfold checkAllSubintervals at h
    simp only [Bool.and_eq_true] at h
    intro k hk
    by_cases hkm : k = m
    · subst hkm; exact h.1
    · exact ih h.2 k (by omega)

/-- Core 1D trig quadratic approximation bound:
    `|(1 - cos(A + u)) - (1 - cos A + u * sin A + (u²/2) * cos A)| ≤ |u|³ / 6 + u⁴ / 24`. -/
private theorem trig_quad_approx_err (A u : ℝ) :
    |(1 - Real.cos (A + u)) - (1 - Real.cos A + u * Real.sin A + u ^ 2 / 2 * Real.cos A)| ≤
      |u| ^ 3 / 6 + u ^ 4 / 24 := by
  have hcos_add : Real.cos (A + u) = Real.cos A * Real.cos u - Real.sin A * Real.sin u :=
    Real.cos_add A u
  have hdiff : (1 - Real.cos (A + u)) - (1 - Real.cos A + u * Real.sin A + u ^ 2 / 2 * Real.cos A) =
      Real.cos A * ((1 - u ^ 2 / 2) - Real.cos u) + Real.sin A * (Real.sin u - u) := by
    rw [hcos_add]; ring
  rw [hdiff]
  have hc1 := p1_le_cos_all u
  have hc2 := cos_le_p2_all u
  simp only [polyCos] at hc1 hc2
  have hcos_err : |(1 - u ^ 2 / 2) - Real.cos u| ≤ u ^ 4 / 24 := by
    rw [abs_le]; constructor <;> linarith
  have hsin_err : |Real.sin u - u| ≤ |u| ^ 3 / 6 := by
    rw [abs_sub_comm]; exact Real.abs_sub_sin_le u
  have h1 : |Real.cos A * ((1 - u ^ 2 / 2) - Real.cos u)| ≤ u ^ 4 / 24 := by
    rw [abs_mul]
    have hca : |Real.cos A| ≤ 1 := abs_le.mpr ⟨Real.neg_one_le_cos A, Real.cos_le_one A⟩
    have := mul_le_mul hca hcos_err (abs_nonneg _) (by norm_num)
    simpa using this
  have h2 : |Real.sin A * (Real.sin u - u)| ≤ |u| ^ 3 / 6 := by
    rw [abs_mul]
    have hsa : |Real.sin A| ≤ 1 := abs_le.mpr ⟨Real.neg_one_le_sin A, Real.sin_le_one A⟩
    have := mul_le_mul hsa hsin_err (abs_nonneg _) (by norm_num)
    simpa using this
  have htri := abs_add_le (Real.cos A * ((1 - u ^ 2 / 2) - Real.cos u)) (Real.sin A * (Real.sin u - u))
  linarith

private theorem quad_pos_of_checks {c0 c1 c2 h c0Lo a1Lo a1Hi a2Lo a2Hi hLo hHi : ℝ}
    (hc0 : c0Lo ≤ c0) (hc1 : a1Lo ≤ c1 ∧ c1 ≤ a1Hi) (hc2 : a2Lo ≤ c2 ∧ c2 ≤ a2Hi)
    (hh : hLo ≤ h ∧ h ≤ hHi) (hhLo : 0 ≤ hLo) {t : ℝ} (ht : |t| ≤ h)
    (hok :
      (0 ≤ c0Lo + min 0 a2Lo * hHi ^ 2 - max |a1Lo| |a1Hi| * hHi) ∨
      (0 < a2Lo ∧ 0 < c0Lo ∧ (max |a1Lo| |a1Hi|) ^ 2 ≤ 4 * a2Lo * c0Lo) ∨
      (0 < a2Lo ∧ 2 * a2Hi * hHi ≤ a1Lo ∧ 0 ≤ c0Lo - a1Hi * hHi + a2Lo * hLo ^ 2) ∨
      (0 < a2Lo ∧ a1Hi ≤ -(2 * a2Hi * hHi) ∧ 0 ≤ c0Lo + a1Lo * hHi + a2Lo * hLo ^ 2)) :
    0 ≤ c0 + c1 * t + c2 * t ^ 2 := by
  have ht_le : -h ≤ t ∧ t ≤ h := abs_le.mp ht
  have hh0 : 0 ≤ h := le_trans hhLo hh.1
  have ht2_le : t ^ 2 ≤ h ^ 2 := by nlinarith
  have hh2_le : h ^ 2 ≤ hHi ^ 2 := by nlinarith
  have hh2_ge : hLo ^ 2 ≤ h ^ 2 := by nlinarith
  have habs_c1 : |c1| ≤ max |a1Lo| |a1Hi| := by
    rw [abs_le]
    have h1 := le_max_left |a1Lo| |a1Hi|
    have h2 := le_max_right |a1Lo| |a1Hi|
    have ha1 := neg_abs_le a1Lo
    have ha2 := le_abs_self a1Hi
    constructor <;> linarith
  rcases hok with hA | hB | hC | hD
  · -- Case A: linear/concave floor
    have hc1t : -(max |a1Lo| |a1Hi| * hHi) ≤ c1 * t := by
      have h1 : |c1 * t| ≤ max |a1Lo| |a1Hi| * hHi := by
        rw [abs_mul]
        exact mul_le_mul habs_c1 (ht.trans hh.2) (abs_nonneg _) (le_trans (abs_nonneg _) (le_max_left _ _))
      linarith [(abs_le.mp h1).1]
    have hc2t : min 0 a2Lo * hHi ^ 2 ≤ c2 * t ^ 2 := by
      have hm0 : min 0 a2Lo ≤ 0 := min_le_left _ _
      have hma : min 0 a2Lo ≤ c2 := (min_le_right _ _).trans hc2.1
      have h1 : min 0 a2Lo * t ^ 2 ≤ c2 * t ^ 2 := mul_le_mul_of_nonneg_right hma (sq_nonneg t)
      have h2 : min 0 a2Lo * hHi ^ 2 ≤ min 0 a2Lo * t ^ 2 :=
        mul_le_mul_of_nonpos_left (ht2_le.trans hh2_le) hm0
      exact h2.trans h1
    linarith
  · -- Case B: convex global discriminant
    rcases hB with ⟨ha2p, hc0p, hdisc⟩
    have hc1sq : c1 ^ 2 ≤ (max |a1Lo| |a1Hi|) ^ 2 := by
      have h1 : |c1| ^ 2 ≤ (max |a1Lo| |a1Hi|) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) habs_c1 2
      simpa [sq_abs] using h1
    have h4 : 0 ≤ 4 * a2Lo * (c0Lo + c1 * t + a2Lo * t ^ 2) := by
      have : 4 * a2Lo * (c0Lo + c1 * t + a2Lo * t ^ 2) =
          (2 * a2Lo * t + c1) ^ 2 + (4 * a2Lo * c0Lo - c1 ^ 2) := by ring
      rw [this]
      nlinarith [sq_nonneg (2 * a2Lo * t + c1)]
    have hbase : 0 ≤ c0Lo + c1 * t + a2Lo * t ^ 2 := by nlinarith
    have hc2t : a2Lo * t ^ 2 ≤ c2 * t ^ 2 := mul_le_mul_of_nonneg_right hc2.1 (sq_nonneg t)
    linarith
  · -- Case C: convex increasing on [-h, h], minimum at t = -h
    rcases hC with ⟨ha2p, hinc, hval⟩
    have h1 : c1 * (-h) + c2 * h ^ 2 ≤ c1 * t + c2 * t ^ 2 := by
      have hid : (c1 * t + c2 * t ^ 2) - (c1 * (-h) + c2 * h ^ 2) = (t + h) * (c1 + c2 * (t - h)) := by ring
      have hc2_pos : 0 < c2 := lt_of_lt_of_le ha2p hc2.1
      have hfac1 : 0 ≤ t + h := by linarith
      have hfac2 : 0 ≤ c1 + c2 * (t - h) := by
        have hth : -2 * h ≤ t - h := by linarith
        have : c2 * (-2 * h) ≤ c2 * (t - h) := mul_le_mul_of_nonneg_left hth hc2_pos.le
        have : 2 * c2 * h ≤ 2 * a2Hi * hHi := by nlinarith
        linarith
      nlinarith [mul_nonneg hfac1 hfac2]
    have ha1_pos : 0 ≤ a1Hi := by nlinarith
    have h2 : -a1Hi * hHi ≤ c1 * (-h) := by nlinarith
    have h3 : a2Lo * hLo ^ 2 ≤ c2 * h ^ 2 := by nlinarith
    linarith
  · -- Case D: convex decreasing on [-h, h], minimum at t = +h
    rcases hD with ⟨ha2p, hdec, hval⟩
    have h1 : c1 * h + c2 * h ^ 2 ≤ c1 * t + c2 * t ^ 2 := by
      have hid : (c1 * t + c2 * t ^ 2) - (c1 * h + c2 * h ^ 2) = (t - h) * (c1 + c2 * (t + h)) := by ring
      have hc2_pos : 0 < c2 := lt_of_lt_of_le ha2p hc2.1
      have hfac1 : t - h ≤ 0 := by linarith
      have hfac2 : c1 + c2 * (t + h) ≤ 0 := by
        have hth : t + h ≤ 2 * h := by linarith
        have : c2 * (t + h) ≤ c2 * (2 * h) := mul_le_mul_of_nonneg_left hth hc2_pos.le
        have : 2 * c2 * h ≤ 2 * a2Hi * hHi := by nlinarith
        linarith
      nlinarith [mul_nonneg_of_nonpos_of_nonpos hfac1 hfac2]
    have ha1_neg : a1Lo ≤ 0 := by nlinarith
    have h2 : a1Lo * hHi ≤ c1 * h := by nlinarith
    have h3 : a2Lo * hLo ^ 2 ≤ c2 * h ^ 2 := by nlinarith
    linarith

private theorem checkSubinterval_sound {bNum bDen r M k : Nat} {q : QuadEnv} {sgn : Int}
    (hbPos : 0 < bNum) (hbdPos : 0 < bDen) (hMPos : 0 < M)
    (hr : r = 1 ∨ r = 2 ∨ r = 3 ∨ r = 4) (hsgn : sgn = 1 ∨ sgn = -1)
    (hchk : checkSubinterval bNum bDen r q sgn M k = true) :
    let h : ℝ := (bNum : ℝ) / ((bDen * M : Nat) : ℝ)
    let m : ℝ := (((2 * Int.ofNat k + 1 - Int.ofNat M) * Int.ofNat bNum : Int) : ℝ) / ((bDen * M : Nat) : ℝ)
    ∀ y : ℝ, |y - m| ≤ h →
      0 ≤ (sgn : ℝ) * ((1 - Real.cos ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * y)) - q.evalR y) := by
  intro h m y hy
  unfold checkSubinterval at hchk
  dsimp only at hchk
  set hDen : Int := Int.ofNat (bDen * M)
  set hIV := ivOfRat (Int.ofNat bNum) hDen
  set uh := (ivMul TWO_PI_IV hIV).2
  set uh2 := clDiv (uh * uh) SC
  set uh3 := clDiv (uh2 * uh) SC
  set uh4 := clDiv (uh3 * uh) SC
  set err := clDiv uh3 6 + clDiv uh4 24
  set mNum : Int := (2 * Int.ofNat k + 1 - Int.ofNat M) * Int.ofNat bNum
  set mIV := ivOfRat mNum hDen
  set uM := ivMul TWO_PI_IV mIV
  have huSgnBool : (decide (uM.2 ≤ 0) || decide (0 ≤ uM.1)) = true := by
    by_contra hc
    have hf : (decide (uM.2 ≤ 0) || decide (0 ≤ uM.1)) = false := by
      cases h' : (decide (uM.2 ≤ 0) || decide (0 ≤ uM.1)) <;> simp_all
    simp [hf] at hchk
  simp only [huSgnBool, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hchk
  have huSgn : uM.2 ≤ 0 ∨ 0 ≤ uM.1 := by
    simp only [Bool.or_eq_true, decide_eq_true_eq] at huSgnBool; exact huSgnBool
  have hS : (0 : ℝ) < (SC : ℝ) := by unfold SC; norm_num
  have hS_i : (0 : Int) < SC := by unfold SC; omega
  have hhDenPos : (0 : Int) < hDen := by
    dsimp only [hDen]
    exact mul_pos (Nat.cast_pos.mpr hbdPos) (Nat.cast_pos.mpr hMPos)
  have hhMem : ivMem hIV h := by
    have := ivMem_ofRat (Int.ofNat bNum) hDen hhDenPos
    simpa [hIV, h, hDen] using this
  have hmMem : ivMem mIV m := by
    have := ivMem_ofRat mNum hDen hhDenPos
    simpa [mIV, m, mNum, hDen] using this
  have huMMem : ivMem uM (2 * Real.pi * m) := ivMem_mul ivMem_twoPi hmMem
  have hcm := ivMem_cos huMMem
  have hsm := ivMem_sin huMMem huSgn
  have hcrsr := ivMem_crSr r hr
  set A : ℝ := (r : ℝ) * Real.pi / 4 + 2 * Real.pi * m
  have hcA : ivMem (ivSub (ivMul (crSrIV r).1 (ivCos uM)) (ivMul (crSrIV r).2 (ivSin uM))) (Real.cos A) := by
    rw [show A = (r : ℝ) * Real.pi / 4 + 2 * Real.pi * m from rfl, Real.cos_add]
    exact ivMem_sub (ivMem_mul hcrsr.1 hcm) (ivMem_mul hcrsr.2 hsm)
  have hsA : ivMem (ivAdd (ivMul (crSrIV r).2 (ivCos uM)) (ivMul (crSrIV r).1 (ivSin uM))) (Real.sin A) := by
    rw [show A = (r : ℝ) * Real.pi / 4 + 2 * Real.pi * m from rfl, Real.sin_add]
    have h1 := ivMem_add (ivMem_mul hcrsr.2 hcm) (ivMem_mul hcrsr.1 hsm)
    simpa [mul_comm] using h1
  -- Polynomial shift q(m + t) = q0R + q1R * t + q2R * t^2
  set t : ℝ := y - m
  have hy_eq : y = m + t := by ring
  set q0R : ℝ := ((q.d0 * hDen * hDen + q.d1 * mNum * hDen + q.d2 * mNum * mNum : Int) : ℝ) / ((D_ENV * hDen * hDen : Int) : ℝ)
  set q1R : ℝ := ((q.d1 * hDen + 2 * q.d2 * mNum : Int) : ℝ) / ((D_ENV * hDen : Int) : ℝ)
  set q2R : ℝ := (q.d2 : ℝ) / (D_ENV : ℝ)
  have hq_shift : q.evalR y = q0R + q1R * t + q2R * t ^ 2 := by
    rw [hy_eq]
    unfold QuadEnv.evalR
    have hDenNe : (hDen : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hhDenPos
    have hDNe : (D_ENV : ℝ) ≠ 0 := by unfold D_ENV; norm_num
    have hm_rat : m = (mNum : ℝ) / (hDen : ℝ) := by
      simp only [m, mNum, hDen, Int.ofNat_eq_natCast]; push_cast; rfl
    rw [hm_rat]
    simp only [q0R, q1R, q2R, Int.cast_add, Int.cast_mul, Int.cast_ofNat]
    field_simp [hDenNe, hDNe]
    ring
  have hDPos : (0 : Int) < D_ENV := by unfold D_ENV; omega
  have hq0Mem : ivMem (ivOfRat (q.d0 * hDen * hDen + q.d1 * mNum * hDen + q.d2 * mNum * mNum) (D_ENV * hDen * hDen)) q0R :=
    ivMem_ofRat _ _ (mul_pos (mul_pos hDPos hhDenPos) hhDenPos)
  have hq1Mem : ivMem (ivOfRat (q.d1 * hDen + 2 * q.d2 * mNum) (D_ENV * hDen)) q1R :=
    ivMem_ofRat _ _ (mul_pos hDPos hhDenPos)
  have hq2Mem : ivMem (ivOfRat q.d2 D_ENV) q2R := ivMem_ofRat _ _ hDPos
  have h2pi2Mem : ivMem TWO_PI2_IV (2 * Real.pi ^ 2) := by
    have h := ivMem_divNat (ivMem_mul ivMem_twoPi ivMem_twoPi) 2 (by omega)
    have heq : (2 * Real.pi * (2 * Real.pi)) / (2 : ℝ) = 2 * Real.pi ^ 2 := by ring
    rw [show ((2 : Int) : ℝ) = 2 by norm_num, heq] at h
    exact h
  -- Bounds on a0, a1, a2
  set c0Raw : ℝ := (1 - Real.cos A) - q0R
  set c1Raw : ℝ := 2 * Real.pi * Real.sin A - q1R
  set c2Raw : ℝ := 2 * Real.pi ^ 2 * Real.cos A - q2R
  have ha0Raw := ivMem_sub (ivMem_sub ivMem_one hcA) hq0Mem
  have ha1Raw := ivMem_sub (ivMem_mul ivMem_twoPi hsA) hq1Mem
  have ha2Raw := ivMem_sub (ivMem_mul h2pi2Mem hcA) hq2Mem
  -- Error bound on |2*pi*t| <= 2*pi*h <= uh / SC
  have huhMem := ivMem_mul ivMem_twoPi hhMem
  have h2pih_le : 2 * Real.pi * h ≤ (uh : ℝ) / (SC : ℝ) := huhMem.2
  have hh0 : 0 ≤ h := by
    have : (0 : ℝ) < ((bDen * M : Nat) : ℝ) := by exact_mod_cast Nat.mul_pos hbdPos hMPos
    exact div_nonneg (Nat.cast_nonneg _) this.le
  have huh0 : (0 : ℝ) ≤ (uh : ℝ) / (SC : ℝ) :=
    le_trans (mul_nonneg (by positivity) hh0) h2pih_le
  have hu_le : |2 * Real.pi * t| ≤ (uh : ℝ) / (SC : ℝ) := by
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * Real.pi)]
    exact (mul_le_mul_of_nonneg_left hy (by positivity)).trans h2pih_le
  have herr_le : |2 * Real.pi * t| ^ 3 / 6 + (2 * Real.pi * t) ^ 4 / 24 ≤ (err : ℝ) / (SC : ℝ) := by
    have h1 : ((uh : ℝ) / (SC : ℝ)) ^ 2 ≤ (uh2 : ℝ) / (SC : ℝ) := by
      have := real_le_clDiv (uh * uh) SC hS_i
      have hdiv := div_le_div_of_nonneg_right this hS.le
      rw [div_div] at hdiv
      have heq : ((uh : ℝ) / (SC : ℝ)) ^ 2 = ((uh * uh : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
        push_cast; ring
      simpa [uh2, heq] using hdiv
    have h2 : ((uh : ℝ) / (SC : ℝ)) ^ 3 ≤ (uh3 : ℝ) / (SC : ℝ) := by
      have hmul : ((uh : ℝ) / (SC : ℝ)) ^ 3 ≤ ((uh2 : ℝ) / (SC : ℝ)) * ((uh : ℝ) / (SC : ℝ)) := by
        rw [show ((uh : ℝ) / (SC : ℝ)) ^ 3 = ((uh : ℝ) / (SC : ℝ)) ^ 2 * ((uh : ℝ) / (SC : ℝ)) by ring]
        exact mul_le_mul_of_nonneg_right h1 huh0
      have := real_le_clDiv (uh2 * uh) SC hS_i
      have hdiv := div_le_div_of_nonneg_right this hS.le
      rw [div_div] at hdiv
      have heq : ((uh2 : ℝ) / (SC : ℝ)) * ((uh : ℝ) / (SC : ℝ)) = ((uh2 * uh : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
        push_cast; ring
      exact hmul.trans (by simpa [uh3, heq] using hdiv)
    have h3 : ((uh : ℝ) / (SC : ℝ)) ^ 4 ≤ (uh4 : ℝ) / (SC : ℝ) := by
      have hmul : ((uh : ℝ) / (SC : ℝ)) ^ 4 ≤ ((uh3 : ℝ) / (SC : ℝ)) * ((uh : ℝ) / (SC : ℝ)) := by
        rw [show ((uh : ℝ) / (SC : ℝ)) ^ 4 = ((uh : ℝ) / (SC : ℝ)) ^ 3 * ((uh : ℝ) / (SC : ℝ)) by ring]
        exact mul_le_mul_of_nonneg_right h2 huh0
      have := real_le_clDiv (uh3 * uh) SC hS_i
      have hdiv := div_le_div_of_nonneg_right this hS.le
      rw [div_div] at hdiv
      have heq : ((uh3 : ℝ) / (SC : ℝ)) * ((uh : ℝ) / (SC : ℝ)) = ((uh3 * uh : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
        push_cast; ring
      exact hmul.trans (by simpa [uh4, heq] using hdiv)
    have h3_6 : |2 * Real.pi * t| ^ 3 / 6 ≤ (clDiv uh3 6 : ℝ) / (SC : ℝ) := by
      have hp := pow_le_pow_left₀ (abs_nonneg _) hu_le 3
      have hcl := real_le_clDiv uh3 6 (by omega)
      have hdiv := div_le_div_of_nonneg_right hcl hS.le
      have hre : ((uh3 : ℝ) / (6 : ℝ)) / (SC : ℝ) = ((uh3 : ℝ) / (SC : ℝ)) / 6 := by ring
      have hdiv2 : |2 * Real.pi * t| ^ 3 / 6 ≤ ((uh3 : ℝ) / (SC : ℝ)) / 6 := by linarith
      push_cast at hdiv; linarith
    have h4_24 : (2 * Real.pi * t) ^ 4 / 24 ≤ (clDiv uh4 24 : ℝ) / (SC : ℝ) := by
      have hp : (2 * Real.pi * t) ^ 4 ≤ ((uh : ℝ) / (SC : ℝ)) ^ 4 := by
        have := pow_le_pow_left₀ (abs_nonneg _) hu_le 4
        have hab4 : |2 * Real.pi * t| ^ 4 = (2 * Real.pi * t) ^ 4 := by
          rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, pow_mul, sq_abs]
        rwa [hab4] at this
      have hcl := real_le_clDiv uh4 24 (by omega)
      have hdiv := div_le_div_of_nonneg_right hcl hS.le
      have hre : ((uh4 : ℝ) / (24 : ℝ)) / (SC : ℝ) = ((uh4 : ℝ) / (SC : ℝ)) / 24 := by ring
      push_cast at hdiv; linarith
    have herr_cast : (err : ℝ) / (SC : ℝ) = (clDiv uh3 6 : ℝ) / (SC : ℝ) + (clDiv uh4 24 : ℝ) / (SC : ℝ) := by
      simp only [err]; push_cast; ring
    linarith
  -- Relate true expression to quadratic approximation minus err
  have htrig := trig_quad_approx_err A (2 * Real.pi * t)
  have hAng : (r : ℝ) * Real.pi / 4 + 2 * Real.pi * y = A + 2 * Real.pi * t := by
    rw [hy_eq]; simp only [A]; ring
  rw [hAng, hq_shift]
  have happrox : (sgn : ℝ) * ((1 - Real.cos (A + 2 * Real.pi * t)) - (q0R + q1R * t + q2R * t ^ 2)) ≥
      ((sgn : ℝ) * c0Raw - (err : ℝ) / (SC : ℝ)) + ((sgn : ℝ) * c1Raw) * t + ((sgn : ℝ) * c2Raw) * t ^ 2 := by
    have htr := abs_le.mp htrig
    have hrew : (1 - Real.cos A + 2 * Real.pi * t * Real.sin A + (2 * Real.pi * t) ^ 2 / 2 * Real.cos A) -
        (q0R + q1R * t + q2R * t ^ 2) = c0Raw + c1Raw * t + c2Raw * t ^ 2 := by
      simp only [c0Raw, c1Raw, c2Raw]; ring
    rcases hsgn with rfl | rfl <;> push_cast <;> linarith
  -- Apply `quad_pos_of_checks` using the boolean `hchk`!
  suffices hqpos : 0 ≤ ((sgn : ℝ) * c0Raw - (err : ℝ) / (SC : ℝ)) + ((sgn : ℝ) * c1Raw) * t + ((sgn : ℝ) * c2Raw) * t ^ 2 by
    linarith
  set a0Raw := ivSub (ivSub (SC, SC) (ivSub (ivMul (crSrIV r).1 (ivCos uM)) (ivMul (crSrIV r).2 (ivSin uM))))
      (ivOfRat (q.d0 * hDen * hDen + q.d1 * mNum * hDen + q.d2 * mNum * mNum) (D_ENV * hDen * hDen))
  set a1Raw := ivSub (ivMul TWO_PI_IV (ivAdd (ivMul (crSrIV r).2 (ivCos uM)) (ivMul (crSrIV r).1 (ivSin uM))))
      (ivOfRat (q.d1 * hDen + 2 * q.d2 * mNum) (D_ENV * hDen))
  set a2Raw := ivSub (ivMul TWO_PI2_IV (ivSub (ivMul (crSrIV r).1 (ivCos uM)) (ivMul (crSrIV r).2 (ivSin uM))))
      (ivOfRat q.d2 D_ENV)
  set aTup : IV × IV × IV := if sgn == 1 then (a0Raw, a1Raw, a2Raw) else (ivNeg a0Raw, ivNeg a1Raw, ivNeg a2Raw)
  set a0 : IV := aTup.1
  set a1 : IV := aTup.2.1
  set a2 : IV := aTup.2.2
  have ha0 : ivMem a0 ((sgn : ℝ) * c0Raw) := by
    rcases hsgn with rfl | rfl
    · simpa [a0, aTup, c0Raw] using ha0Raw
    · simpa [a0, aTup, c0Raw] using ivMem_neg ha0Raw
  have ha1 : ivMem a1 ((sgn : ℝ) * c1Raw) := by
    rcases hsgn with rfl | rfl
    · simpa [a1, aTup, c1Raw] using ha1Raw
    · simpa [a1, aTup, c1Raw] using ivMem_neg ha1Raw
  have ha2 : ivMem a2 ((sgn : ℝ) * c2Raw) := by
    rcases hsgn with rfl | rfl
    · simpa [a2, aTup, c2Raw] using ha2Raw
    · simpa [a2, aTup, c2Raw] using ivMem_neg ha2Raw
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hchk
  have hhLo_ok : (0 : ℝ) ≤ (hIV.1 : ℝ) / (SC : ℝ) :=
    div_nonneg (by exact_mod_cast hchk.1) hS.le
  have hc0Lo : ((a0.1 - err : Int) : ℝ) / (SC : ℝ) ≤ (sgn : ℝ) * c0Raw - (err : ℝ) / (SC : ℝ) := by
    push_cast; rw [sub_div]; linarith [ha0.1]
  apply quad_pos_of_checks hc0Lo ha1 ha2 hhMem hhLo_ok hy
  have ha1Abs_eq : ((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) : Int) : ℝ) / (SC : ℝ) =
      max |(a1.1 : ℝ) / (SC : ℝ)| |(a1.2 : ℝ) / (SC : ℝ)| := by
    have e1 : (Int.ofNat a1.1.natAbs : ℝ) = |(a1.1 : ℝ)| := by
      simp [Int.ofNat_eq_natCast]
    have e2 : (Int.ofNat a1.2.natAbs : ℝ) = |(a1.2 : ℝ)| := by
      simp [Int.ofNat_eq_natCast]
    rw [Int.cast_max, e1, e2, ← max_div_div_right hS.le, abs_div, abs_div, abs_of_pos hS]
  have hhHi_nonneg : (0 : ℝ) ≤ (hIV.2 : ℝ) / (SC : ℝ) := hhLo_ok.trans (hhMem.1.trans hhMem.2)
  rcases hchk.2 with ((hA | hB) | hC) | hD
  · left
    have hA_r : (0 : ℝ) ≤ ((a0.1 - err : Int) : ℝ) / (SC : ℝ) +
        (flDiv (min 0 a2.1 * clDiv (hIV.2 * hIV.2) SC) SC : ℝ) / (SC : ℝ) -
        (clDiv (max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) * hIV.2) SC : ℝ) / (SC : ℝ) := by
      have hi : (0 : ℝ) ≤ ((a0.1 - err + flDiv (min 0 a2.1 * clDiv (hIV.2 * hIV.2) SC) SC -
          clDiv (max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) * hIV.2) SC : Int) : ℝ) := by
        exact_mod_cast hA
      have hd := div_nonneg hi hS.le
      push_cast at hd; rw [sub_div, add_div] at hd; push_cast; rw [sub_div] at hd ⊢; linarith
    have h_m : (flDiv (min 0 a2.1 * clDiv (hIV.2 * hIV.2) SC) SC : ℝ) / (SC : ℝ) ≤
        min 0 ((a2.1 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) ^ 2 := by
      have h1 := flDiv_le_real (min 0 a2.1 * clDiv (hIV.2 * hIV.2) SC) SC hS_i
      have h2 := real_le_clDiv (hIV.2 * hIV.2) SC hS_i
      have h1d := div_le_div_of_nonneg_right h1 hS.le
      have hmin_le0 : min (0 : ℝ) ((a2.1 : ℝ) / (SC : ℝ)) ≤ 0 := min_le_left _ _
      have hmin_eq : ((min 0 a2.1 : Int) : ℝ) / (SC : ℝ) = min 0 ((a2.1 : ℝ) / (SC : ℝ)) := by
        rw [Int.cast_min, Int.cast_zero, ← min_div_div_right hS.le, zero_div]
      have h2d : ((hIV.2 : ℝ) / (SC : ℝ)) ^ 2 ≤ (clDiv (hIV.2 * hIV.2) SC : ℝ) / (SC : ℝ) := by
        have := div_le_div_of_nonneg_right h2 hS.le
        rw [div_div] at this
        have heq : ((hIV.2 : ℝ) / (SC : ℝ)) ^ 2 = ((hIV.2 * hIV.2 : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
          push_cast; ring
        rwa [← heq] at this
      have hmul := mul_le_mul_of_nonpos_left h2d hmin_le0
      have hre : ((min 0 a2.1 * clDiv (hIV.2 * hIV.2) SC : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) =
          (((min 0 a2.1 : Int) : ℝ) / (SC : ℝ)) * ((clDiv (hIV.2 * hIV.2) SC : ℝ) / (SC : ℝ)) := by
        push_cast; ring
      rw [hre, hmin_eq] at h1d
      exact h1d.trans hmul
    have h_a1 : max |(a1.1 : ℝ) / (SC : ℝ)| |(a1.2 : ℝ) / (SC : ℝ)| * ((hIV.2 : ℝ) / (SC : ℝ)) ≤
        (clDiv (max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) * hIV.2) SC : ℝ) / (SC : ℝ) := by
      have h1 := real_le_clDiv (max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) * hIV.2) SC hS_i
      have h1d := div_le_div_of_nonneg_right h1 hS.le
      rw [← ha1Abs_eq]
      have hre : ((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) * hIV.2 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) =
          (((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) : Int) : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) := by
        push_cast; ring
      rwa [hre] at h1d
    linarith
  · right; left
    rcases hB with ⟨⟨ha2p, hc0p⟩, hdisc⟩
    refine ⟨div_pos (by exact_mod_cast ha2p) hS, div_pos (by exact_mod_cast hc0p) hS, ?_⟩
    rw [← ha1Abs_eq]
    have hdR : ((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) *
        max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) : Int) : ℝ) ≤
        ((4 * a2.1 * (a0.1 - err) : Int) : ℝ) := by exact_mod_cast hdisc
    have hdiv := div_le_div_of_nonneg_right hdR (mul_nonneg hS.le hS.le)
    have hl : (((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) : Int) : ℝ) / (SC : ℝ)) ^ 2 =
        ((max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) *
          max (Int.ofNat a1.1.natAbs) (Int.ofNat a1.2.natAbs) : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
      push_cast; ring
    have hr : 4 * ((a2.1 : ℝ) / (SC : ℝ)) * (((a0.1 - err : Int) : ℝ) / (SC : ℝ)) =
        ((4 * a2.1 * (a0.1 - err) : Int) : ℝ) / ((SC : ℝ) * (SC : ℝ)) := by
      push_cast; ring
    rw [hl, hr]; exact hdiv
  · right; right; left
    rcases hC with ⟨⟨ha2p, hinc⟩, hval⟩
    refine ⟨div_pos (by exact_mod_cast ha2p) hS, ?_, ?_⟩
    · have h1 := real_le_clDiv (a2.2 * hIV.2) SC hS_i
      have hincR : ((2 * clDiv (a2.2 * hIV.2) SC : Int) : ℝ) / (SC : ℝ) ≤ (a1.1 : ℝ) / (SC : ℝ) :=
        div_le_div_of_nonneg_right (by exact_mod_cast hinc) hS.le
      have h1d := div_le_div_of_nonneg_right h1 hS.le
      have hre : 2 * ((a2.2 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) =
          2 * (((a2.2 * hIV.2 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ)) := by push_cast; ring
      have hincR2 : 2 * ((clDiv (a2.2 * hIV.2) SC : ℝ) / (SC : ℝ)) ≤ (a1.1 : ℝ) / (SC : ℝ) := by
        have : ((2 * clDiv (a2.2 * hIV.2) SC : Int) : ℝ) / (SC : ℝ) = 2 * ((clDiv (a2.2 * hIV.2) SC : ℝ) / (SC : ℝ)) := by
          push_cast; ring
        rwa [this] at hincR
      rw [hre]; linarith
    · have hvR : (0 : ℝ) ≤ ((a0.1 - err : Int) : ℝ) / (SC : ℝ) -
          (clDiv (a1.2 * hIV.2) SC : ℝ) / (SC : ℝ) +
          (flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : ℝ) / (SC : ℝ) := by
        have hi : (0 : ℝ) ≤ ((a0.1 - err - clDiv (a1.2 * hIV.2) SC +
            flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : Int) : ℝ) := by exact_mod_cast hval
        have hd := div_nonneg hi hS.le
        push_cast at hd; rw [add_div, sub_div, sub_div] at hd; push_cast; rw [sub_div]; linarith
      have h_a1 : ((a1.2 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) ≤ (clDiv (a1.2 * hIV.2) SC : ℝ) / (SC : ℝ) := by
        have := div_le_div_of_nonneg_right (real_le_clDiv (a1.2 * hIV.2) SC hS_i) hS.le
        have hre : ((a1.2 * hIV.2 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) = ((a1.2 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) := by
          push_cast; ring
        rwa [hre] at this
      have h_a2 : (flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : ℝ) / (SC : ℝ) ≤
          ((a2.1 : ℝ) / (SC : ℝ)) * ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
        have h1 := div_le_div_of_nonneg_right (flDiv_le_real (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC hS_i) hS.le
        have h2 := div_le_div_of_nonneg_right (flDiv_le_real (hIV.1 * hIV.1) SC hS_i) hS.le
        have h2' : (flDiv (hIV.1 * hIV.1) SC : ℝ) / (SC : ℝ) ≤ ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
          have hre : ((hIV.1 * hIV.1 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) = ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
            push_cast; ring
          rwa [hre] at h2
        have hre : ((a2.1 * flDiv (hIV.1 * hIV.1) SC : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) =
            ((a2.1 : ℝ) / (SC : ℝ)) * ((flDiv (hIV.1 * hIV.1) SC : ℝ) / (SC : ℝ)) := by push_cast; ring
        rw [hre] at h1
        have ha2pos : (0 : ℝ) ≤ (a2.1 : ℝ) / (SC : ℝ) := div_nonneg (by exact_mod_cast le_of_lt ha2p) hS.le
        exact h1.trans (mul_le_mul_of_nonneg_left h2' ha2pos)
      linarith
  · right; right; right
    rcases hD with ⟨⟨ha2p, hdec⟩, hval⟩
    refine ⟨div_pos (by exact_mod_cast ha2p) hS, ?_, ?_⟩
    · have h1 := real_le_clDiv (a2.2 * hIV.2) SC hS_i
      have hdecR : (a1.2 : ℝ) / (SC : ℝ) ≤ ((-(2 * clDiv (a2.2 * hIV.2) SC) : Int) : ℝ) / (SC : ℝ) :=
        div_le_div_of_nonneg_right (by exact_mod_cast hdec) hS.le
      have h1d := div_le_div_of_nonneg_right h1 hS.le
      have hre : 2 * ((a2.2 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) =
          2 * (((a2.2 * hIV.2 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ)) := by push_cast; ring
      have hdecR2 : (a1.2 : ℝ) / (SC : ℝ) ≤ -(2 * ((clDiv (a2.2 * hIV.2) SC : ℝ) / (SC : ℝ))) := by
        have : ((-(2 * clDiv (a2.2 * hIV.2) SC) : Int) : ℝ) / (SC : ℝ) = -(2 * ((clDiv (a2.2 * hIV.2) SC : ℝ) / (SC : ℝ))) := by
          push_cast; ring
        rwa [this] at hdecR
      rw [hre]; linarith
    · have hvR : (0 : ℝ) ≤ ((a0.1 - err : Int) : ℝ) / (SC : ℝ) +
          (flDiv (a1.1 * hIV.2) SC : ℝ) / (SC : ℝ) +
          (flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : ℝ) / (SC : ℝ) := by
        have hi : (0 : ℝ) ≤ ((a0.1 - err + flDiv (a1.1 * hIV.2) SC +
            flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : Int) : ℝ) := by exact_mod_cast hval
        have hd := div_nonneg hi hS.le
        push_cast at hd; rw [add_div, add_div, sub_div] at hd; push_cast; rw [sub_div]; linarith
      have h_a1 : (flDiv (a1.1 * hIV.2) SC : ℝ) / (SC : ℝ) ≤ ((a1.1 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) := by
        have := div_le_div_of_nonneg_right (flDiv_le_real (a1.1 * hIV.2) SC hS_i) hS.le
        have hre : ((a1.1 * hIV.2 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) = ((a1.1 : ℝ) / (SC : ℝ)) * ((hIV.2 : ℝ) / (SC : ℝ)) := by
          push_cast; ring
        rwa [hre] at this
      have h_a2 : (flDiv (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC : ℝ) / (SC : ℝ) ≤
          ((a2.1 : ℝ) / (SC : ℝ)) * ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
        have h1 := div_le_div_of_nonneg_right (flDiv_le_real (a2.1 * flDiv (hIV.1 * hIV.1) SC) SC hS_i) hS.le
        have h2 := div_le_div_of_nonneg_right (flDiv_le_real (hIV.1 * hIV.1) SC hS_i) hS.le
        have h2' : (flDiv (hIV.1 * hIV.1) SC : ℝ) / (SC : ℝ) ≤ ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
          have hre : ((hIV.1 * hIV.1 : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) = ((hIV.1 : ℝ) / (SC : ℝ)) ^ 2 := by
            push_cast; ring
          rwa [hre] at h2
        have hre : ((a2.1 * flDiv (hIV.1 * hIV.1) SC : Int) : ℝ) / (SC : ℝ) / (SC : ℝ) =
            ((a2.1 : ℝ) / (SC : ℝ)) * ((flDiv (hIV.1 * hIV.1) SC : ℝ) / (SC : ℝ)) := by push_cast; ring
        rw [hre] at h1
        have ha2pos : (0 : ℝ) ≤ (a2.1 : ℝ) / (SC : ℝ) := div_nonneg (by exact_mod_cast le_of_lt ha2p) hS.le
        exact h1.trans (mul_le_mul_of_nonneg_left h2' ha2pos)
      linarith

private theorem interval_cover_uniform {b : ℝ} {M : Nat} (hb : 0 < b) (hM : 0 < M)
    {y : ℝ} (hy : |y| ≤ b) :
    ∃ k < M, |y - (((2 * Int.ofNat k + 1 - Int.ofNat M : Int) : ℝ) * b / (M : ℝ))| ≤ b / (M : ℝ) := by
  have hy_b := abs_le.mp hy
  have hMR : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  -- Map y in [-b, b] to u = (y + b) * M / (2*b) in [0, M]
  let u : ℝ := (y + b) * (M : ℝ) / (2 * b)
  have hu0 : 0 ≤ u := div_nonneg (mul_nonneg (by linarith) hMR.le) (by linarith)
  have huM : u ≤ (M : ℝ) := by
    rw [div_le_iff₀ (by linarith : (0 : ℝ) < 2 * b)]
    nlinarith
  let n := Nat.floor u
  have hn_le : (n : ℝ) ≤ u := Nat.floor_le hu0
  have hu_lt : u < (n : ℝ) + 1 := Nat.lt_floor_add_one u
  let k := if n < M then n else M - 1
  have hk_lt : k < M := by
    dsimp [k]; split <;> omega
  have hk_bounds : (k : ℝ) ≤ u ∧ u ≤ (k : ℝ) + 1 := by
    dsimp [k]; split
    · exact ⟨hn_le, hu_lt.le⟩
    · rename_i hge
      have hMeq : n = M := by
        have h1 : n ≤ M := Nat.floor_le_of_le huM
        omega
      have huEq : u = (M : ℝ) := by
        have : (M : ℝ) ≤ u := by simpa [hMeq] using hn_le
        linarith
      have hcast : ((M - 1 : Nat) : ℝ) = (M : ℝ) - 1 := Nat.cast_sub (by omega)
      rw [hcast, huEq]
      constructor <;> linarith
  refine ⟨k, hk_lt, ?_⟩
  rw [abs_le]
  have hrew : ((2 * Int.ofNat k + 1 - Int.ofNat M : Int) : ℝ) = 2 * (k : ℝ) + 1 - (M : ℝ) := by
    simp only [Int.ofNat_eq_natCast]; push_cast; ring
  rw [hrew]
  have hu_def : y + b = 2 * b * u / (M : ℝ) := by
    simp only [u]
    have hbne : b ≠ 0 := ne_of_gt hb
    have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMR
    field_simp [hbne, hMne]
  have h1 : (2 * (k : ℝ) - (M : ℝ)) * b / (M : ℝ) ≤ y := by
    have : 2 * b * (k : ℝ) / (M : ℝ) ≤ 2 * b * u / (M : ℝ) :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hk_bounds.1 (by linarith)) hMR.le
    have hEq : (2 * (k : ℝ) - (M : ℝ)) * b / (M : ℝ) = 2 * b * (k : ℝ) / (M : ℝ) - b := by
      field_simp [ne_of_gt hMR]
    linarith
  have h2 : y ≤ (2 * (k : ℝ) + 2 - (M : ℝ)) * b / (M : ℝ) := by
    have : 2 * b * u / (M : ℝ) ≤ 2 * b * ((k : ℝ) + 1) / (M : ℝ) :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hk_bounds.2 (by linarith)) hMR.le
    have hEq : (2 * (k : ℝ) + 2 - (M : ℝ)) * b / (M : ℝ) = 2 * b * ((k : ℝ) + 1) / (M : ℝ) - b := by
      field_simp [ne_of_gt hMR]
    linarith
  have hL : (2 * (k : ℝ) + 1 - (M : ℝ)) * b / (M : ℝ) - b / (M : ℝ) = (2 * (k : ℝ) - (M : ℝ)) * b / (M : ℝ) := by ring
  have hR : (2 * (k : ℝ) + 1 - (M : ℝ)) * b / (M : ℝ) + b / (M : ℝ) = (2 * (k : ℝ) + 2 - (M : ℝ)) * b / (M : ℝ) := by ring
  constructor <;> linarith

private theorem checkAllSubintervals_sound {bNum bDen r M : Nat} {q : QuadEnv} {sgn : Int}
    (hbPos : 0 < bNum) (hbdPos : 0 < bDen) (hMPos : 0 < M)
    (hr : r = 1 ∨ r = 2 ∨ r = 3 ∨ r = 4) (hsgn : sgn = 1 ∨ sgn = -1)
    (hchk : checkAllSubintervals bNum bDen r q sgn M M = true) :
    ∀ y : ℝ, |y| ≤ (bNum : ℝ) / (bDen : ℝ) →
      0 ≤ (sgn : ℝ) * ((1 - Real.cos ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * y)) - q.evalR y) := by
  intro y hy
  have hb : (0 : ℝ) < (bNum : ℝ) / (bDen : ℝ) :=
    div_pos (by exact_mod_cast hbPos) (by exact_mod_cast hbdPos)
  rcases interval_cover_uniform hb hMPos hy with ⟨k, hk, hdist⟩
  have hsub := checkSubinterval_sound hbPos hbdPos hMPos hr hsgn
    (checkAllSubintervals_mem M hchk k hk) y
  have hm_eq : (((2 * Int.ofNat k + 1 - Int.ofNat M : Int) : ℝ) * ((bNum : ℝ) / (bDen : ℝ)) / (M : ℝ)) =
      (((2 * Int.ofNat k + 1 - Int.ofNat M) * Int.ofNat bNum : Int) : ℝ) / ((bDen * M : Nat) : ℝ) := by
    simp only [Int.ofNat_eq_natCast]; push_cast; ring
  have hh_eq : ((bNum : ℝ) / (bDen : ℝ)) / (M : ℝ) = (bNum : ℝ) / ((bDen * M : Nat) : ℝ) := by
    push_cast; ring
  rw [hm_eq, hh_eq] at hdist
  exact hsub hdist

/-! ### 5. Pure-Kernel `decide +kernel` Verification of All 16 Non-Zero-Phase Envelopes -/

private theorem chk_r8_1_min : checkAllSubintervals 1 4 1 (envR8Min ⟨1, by decide⟩) 1 32 32 = true := by decide +kernel
private theorem chk_r8_1_max : checkAllSubintervals 1 4 1 (envR8Max ⟨1, by decide⟩) (-1) 32 32 = true := by decide +kernel
private theorem chk_r8_2_min : checkAllSubintervals 1 4 2 (envR8Min ⟨2, by decide⟩) 1 32 32 = true := by decide +kernel
private theorem chk_r8_2_max : checkAllSubintervals 1 4 2 (envR8Max ⟨2, by decide⟩) (-1) 32 32 = true := by decide +kernel
private theorem chk_r8_3_min : checkAllSubintervals 1 4 3 (envR8Min ⟨3, by decide⟩) 1 32 32 = true := by decide +kernel
private theorem chk_r8_3_max : checkAllSubintervals 1 4 3 (envR8Max ⟨3, by decide⟩) (-1) 32 32 = true := by decide +kernel
private theorem chk_r8_4_min : checkAllSubintervals 1 4 4 (envR8Min ⟨4, by decide⟩) 1 32 32 = true := by decide +kernel
private theorem chk_r8_4_max : checkAllSubintervals 1 4 4 (envR8Max ⟨4, by decide⟩) (-1) 32 32 = true := by decide +kernel

private theorem chk_r12_1_min : checkAllSubintervals 3 8 1 (envR12Min ⟨1, by decide⟩) 1 64 64 = true := by decide +kernel
private theorem chk_r12_1_max : checkAllSubintervals 3 8 1 (envR12Max ⟨1, by decide⟩) (-1) 64 64 = true := by decide +kernel
private theorem chk_r12_2_min : checkAllSubintervals 3 8 2 (envR12Min ⟨2, by decide⟩) 1 64 64 = true := by decide +kernel
private theorem chk_r12_2_max : checkAllSubintervals 3 8 2 (envR12Max ⟨2, by decide⟩) (-1) 64 64 = true := by decide +kernel
private theorem chk_r12_3_min : checkAllSubintervals 3 8 3 (envR12Min ⟨3, by decide⟩) 1 64 64 = true := by decide +kernel
private theorem chk_r12_3_max : checkAllSubintervals 3 8 3 (envR12Max ⟨3, by decide⟩) (-1) 64 64 = true := by decide +kernel
private theorem chk_r12_4_min : checkAllSubintervals 3 8 4 (envR12Min ⟨4, by decide⟩) 1 64 64 = true := by decide +kernel
private theorem chk_r12_4_max : checkAllSubintervals 3 8 4 (envR12Max ⟨4, by decide⟩) (-1) 64 64 = true := by decide +kernel

private theorem evalR_reflect (q : QuadEnv) (y : ℝ) : q.reflect.evalR y = q.evalR (-y) := by
  unfold QuadEnv.reflect QuadEnv.evalR
  push_cast; ring

/-! ### 6. Theorem H2-1 (`bw16_half2_universal_envelopes_sound`) -/

/-- **Theorem H2-1** (bit-exact signature match to `BW16Half2Spec.bw16_half2_universal_envelopes_sound`):
    All 20 universal exact-dyadic (`D_env = 16384`) 1D quadratic minorants & majorants on
    `[-1/4, +1/4]` (`R₈⁺`) and `[-3/8, +3/8]` (`R₁₂⁺`) hold unconditionally. -/
theorem bw16_half2_universal_envelopes_sound : UniversalEnvelopesSound := by
  constructor
  · -- R8⁺ on |y| ≤ 1/4
    intro r y hy
    have hb : |y| ≤ ((1 : Nat) : ℝ) / ((4 : Nat) : ℝ) := by simpa using hy
    have hny : |-y| ≤ ((1 : Nat) : ℝ) / ((4 : Nat) : ℝ) := by rwa [abs_neg]
    rcases r with ⟨rv, hrv⟩
    match rv, hrv with
    | 0, _ => exact envR8_r0_sound y hy
    | 1, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inl rfl) chk_r8_1_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inr rfl) chk_r8_1_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 2, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inl rfl) chk_r8_2_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inr rfl) chk_r8_2_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 3, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inl rfl) chk_r8_3_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inr rfl) chk_r8_3_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 4, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inr rfl))) (Or.inl rfl) chk_r8_4_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inr rfl))) (Or.inr rfl) chk_r8_4_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 5, _ =>
      have href := one_sub_cos_phase_reflect 3 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inl rfl) chk_r8_3_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inr rfl) chk_r8_3_max (-y) hny
      have hm1 : envR8Min ⟨5, by omega⟩ = (envR8Min ⟨3, by decide⟩).reflect := rfl
      have hm2 : envR8Max ⟨5, by omega⟩ = (envR8Max ⟨3, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith
    | 6, _ =>
      have href := one_sub_cos_phase_reflect 2 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inl rfl) chk_r8_2_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inr rfl) chk_r8_2_max (-y) hny
      have hm1 : envR8Min ⟨6, by omega⟩ = (envR8Min ⟨2, by decide⟩).reflect := rfl
      have hm2 : envR8Max ⟨6, by omega⟩ = (envR8Max ⟨2, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith
    | 7, _ =>
      have href := one_sub_cos_phase_reflect 1 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inl rfl) chk_r8_1_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inr rfl) chk_r8_1_max (-y) hny
      have hm1 : envR8Min ⟨7, by omega⟩ = (envR8Min ⟨1, by decide⟩).reflect := rfl
      have hm2 : envR8Max ⟨7, by omega⟩ = (envR8Max ⟨1, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith
  · -- R12⁺ on |y| ≤ 3/8
    intro r y hy
    have hb : |y| ≤ ((3 : Nat) : ℝ) / ((8 : Nat) : ℝ) := by simpa using hy
    have hny : |-y| ≤ ((3 : Nat) : ℝ) / ((8 : Nat) : ℝ) := by rwa [abs_neg]
    rcases r with ⟨rv, hrv⟩
    match rv, hrv with
    | 0, _ => exact envR12_r0_sound y hy
    | 1, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inl rfl) chk_r12_1_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inr rfl) chk_r12_1_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 2, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inl rfl) chk_r12_2_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inr rfl) chk_r12_2_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 3, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inl rfl) chk_r12_3_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inr rfl) chk_r12_3_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 4, _ =>
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inr rfl))) (Or.inl rfl) chk_r12_4_min y hb
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inr rfl))) (Or.inr rfl) chk_r12_4_max y hb
      constructor <;> (norm_num at hlo hhi ⊢; linarith)
    | 5, _ =>
      have href := one_sub_cos_phase_reflect 3 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inl rfl) chk_r12_3_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inr (Or.inl rfl))) (Or.inr rfl) chk_r12_3_max (-y) hny
      have hm1 : envR12Min ⟨5, by omega⟩ = (envR12Min ⟨3, by decide⟩).reflect := rfl
      have hm2 : envR12Max ⟨5, by omega⟩ = (envR12Max ⟨3, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith
    | 6, _ =>
      have href := one_sub_cos_phase_reflect 2 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inl rfl) chk_r12_2_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inr (Or.inl rfl)) (Or.inr rfl) chk_r12_2_max (-y) hny
      have hm1 : envR12Min ⟨6, by omega⟩ = (envR12Min ⟨2, by decide⟩).reflect := rfl
      have hm2 : envR12Max ⟨6, by omega⟩ = (envR12Max ⟨2, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith
    | 7, _ =>
      have href := one_sub_cos_phase_reflect 1 (by omega) y
      have hlo := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inl rfl) chk_r12_1_min (-y) hny
      have hhi := checkAllSubintervals_sound (by omega) (by omega) (by omega) (Or.inl rfl) (Or.inr rfl) chk_r12_1_max (-y) hny
      have hm1 : envR12Min ⟨7, by omega⟩ = (envR12Min ⟨1, by decide⟩).reflect := rfl
      have hm2 : envR12Max ⟨7, by omega⟩ = (envR12Max ⟨1, by decide⟩).reflect := rfl
      rw [hm1, hm2, evalR_reflect, evalR_reflect]
      norm_num at href hlo hhi ⊢
      rw [href]; constructor <;> linarith

end BW16Half2
