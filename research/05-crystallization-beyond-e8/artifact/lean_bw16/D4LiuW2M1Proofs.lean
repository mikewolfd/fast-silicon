/-
  D4LiuW2M1Proofs.lean
  ====================
  Unconditional Pure-Kernel Lean 4.36 Proofs of Milestone W2-M1 from `D4LiuSpec.lean`
  (Tianle Liu, `arXiv:2611.00100v2`, "The optimal four-dimensional lattice quantizer
  and bounds from Voronoi facets"):
    1. `d4_lattice_characterization`         : covolume `2` & checkerboard characterization
    2. `d4_nsm_exact`                        : exact Lebesgue NSM `G(D_4) = 13 / (120 √2)`
    3. `liu_theorem_B_recovers_hexagon_2d`   : 2D hexagonal recovery `5 / (36 √3)`
    4. `minkowski_voronoi_facet_upper_bound` : Minkowski's universal cap `m(L) ≤ 2(2^d - 1)`

  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms;
  axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

import D4LiuDefs
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Gamma.BohrMollerup
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open scoped BigOperators Matrix
open MeasureTheory Set

/-! ### Part 1: `d4_lattice_characterization` -/

private lemma d4_det_eq : D4Basis.det = 2 := by
  rw [Matrix.det_succ_row_zero]
  simp [D4Basis, Fin.sum_univ_four, Matrix.det_fin_three, Matrix.submatrix]

private lemma d4_row_eval (z : Fin 4 → ℤ) :
    (∑ j : Fin 4, D4Basis 0 j * (z j : ℝ)) = (z 0 : ℝ) ∧
    (∑ j : Fin 4, D4Basis 1 j * (z j : ℝ)) = (z 0 : ℝ) + (z 1 : ℝ) ∧
    (∑ j : Fin 4, D4Basis 2 j * (z j : ℝ)) = (z 1 : ℝ) + (z 2 : ℝ) ∧
    (∑ j : Fin 4, D4Basis 3 j * (z j : ℝ)) = (z 2 : ℝ) + 2 * (z 3 : ℝ) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · rw [Fin.sum_univ_four]
    have h00 : D4Basis 0 0 = 1 := rfl
    have h01 : D4Basis 0 1 = 0 := rfl
    have h02 : D4Basis 0 2 = 0 := rfl
    have h03 : D4Basis 0 3 = 0 := rfl
    have h10 : D4Basis 1 0 = 1 := rfl
    have h11 : D4Basis 1 1 = 1 := rfl
    have h12 : D4Basis 1 2 = 0 := rfl
    have h13 : D4Basis 1 3 = 0 := rfl
    have h20 : D4Basis 2 0 = 0 := rfl
    have h21 : D4Basis 2 1 = 1 := rfl
    have h22 : D4Basis 2 2 = 1 := rfl
    have h23 : D4Basis 2 3 = 0 := rfl
    have h30 : D4Basis 3 0 = 0 := rfl
    have h31 : D4Basis 3 1 = 0 := rfl
    have h32 : D4Basis 3 2 = 1 := rfl
    have h33 : D4Basis 3 3 = 2 := rfl
    simp only [h00, h01, h02, h03, h10, h11, h12, h13, h20, h21, h22, h23, h30, h31, h32, h33]
    ring

theorem d4_lattice_characterization :
    latticeCovolume D4Basis = 2 ∧
    latticePoints D4Basis =
      { x | (∀ i : Fin 4, ∃ n : ℤ, x i = (n : ℝ)) ∧
            ∃ k : ℤ, (∑ i : Fin 4, x i) = 2 * (k : ℝ) } := by
  constructor
  · simp [latticeCovolume, d4_det_eq]
  · ext x
    simp only [latticePoints, Set.mem_ofPred_eq]
    constructor
    · rintro ⟨z, hz⟩
      obtain ⟨r0, r1, r2, r3⟩ := d4_row_eval z
      have h0 : x 0 = (z 0 : ℝ) := by rw [hz 0, r0]
      have h1 : x 1 = ((z 0 + z 1 : ℤ) : ℝ) := by rw [hz 1, r1]; push_cast; ring
      have h2 : x 2 = ((z 1 + z 2 : ℤ) : ℝ) := by rw [hz 2, r2]; push_cast; ring
      have h3 : x 3 = ((z 2 + 2 * z 3 : ℤ) : ℝ) := by rw [hz 3, r3]; push_cast; ring
      refine ⟨fun i => ?_, z 0 + z 1 + z 2 + z 3, ?_⟩
      · fin_cases i
        · exact ⟨z 0, h0⟩
        · exact ⟨z 0 + z 1, h1⟩
        · exact ⟨z 1 + z 2, h2⟩
        · exact ⟨z 2 + 2 * z 3, h3⟩
      · rw [Fin.sum_univ_four, h0, h1, h2, h3]
        push_cast
        ring
    · rintro ⟨hint, k, hsum⟩
      choose n hn using hint
      have hsumZ : n 0 + n 1 + n 2 + n 3 = 2 * k := by
        have hR : ((n 0 + n 1 + n 2 + n 3 : ℤ) : ℝ) = ((2 * k : ℤ) : ℝ) := by
          push_cast
          rw [Fin.sum_univ_four] at hsum
          linarith [hn 0, hn 1, hn 2, hn 3]
        exact_mod_cast hR
      let z : Fin 4 → ℤ := ![n 0, n 1 - n 0, n 2 - n 1 + n 0, k - n 0 - n 2]
      have hz0 : z 0 = n 0 := rfl
      have hz1 : z 1 = n 1 - n 0 := rfl
      have hz2 : z 2 = n 2 - n 1 + n 0 := rfl
      have hz3 : z 3 = k - n 0 - n 2 := rfl
      obtain ⟨r0, r1, r2, r3⟩ := d4_row_eval z
      refine ⟨z, fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => change x 0 = ∑ j, D4Basis 0 j * (z j : ℝ); rw [r0, hz0, hn 0]
      | ⟨1, _⟩ => change x 1 = ∑ j, D4Basis 1 j * (z j : ℝ); rw [r1, hz0, hz1, hn 1]; push_cast; ring
      | ⟨2, _⟩ => change x 2 = ∑ j, D4Basis 2 j * (z j : ℝ); rw [r2, hz1, hz2, hn 2]; push_cast; ring
      | ⟨3, _⟩ =>
        change x 3 = ∑ j, D4Basis 3 j * (z j : ℝ)
        rw [r3, hz2, hz3, hn 3]
        have h3Z : n 3 = (n 2 - n 1 + n 0) + 2 * (k - n 0 - n 2) := by omega
        have h3R : (n 3 : ℝ) = ((n 2 - n 1 + n 0 + 2 * (k - n 0 - n 2) : ℤ) : ℝ) := by
          exact_mod_cast h3Z
        push_cast at h3R ⊢
        linarith

/-! ### Part 2: `liu_theorem_B_recovers_hexagon_2d` -/

private lemma unitBallVol_one : unitBallVol 1 = 2 := by
  unfold unitBallVol
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  have hnum : Real.pi ^ ((1 : ℝ) / 2) = Real.sqrt Real.pi := by
    rw [Real.sqrt_eq_rpow]
  have hgam : Real.Gamma (1 + (1 : ℝ) / 2) = (1 / 2 : ℝ) * Real.sqrt Real.pi := by
    have h1 : (1 : ℝ) + (1 : ℝ) / 2 = (1 / 2 : ℝ) + 1 := by ring
    rw [h1, Real.Gamma_add_one (by norm_num : (1 / 2 : ℝ) ≠ 0), Real.Gamma_one_half_eq]
  have hsq : Real.sqrt Real.pi ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpi)
  rw [Nat.cast_one, hnum, hgam]
  field_simp [hsq]

private lemma unitBallVol_two : unitBallVol 2 = Real.pi := by
  unfold unitBallVol
  have h1 : (1 : ℝ) + (2 : ℝ) / 2 = 2 := by norm_num
  have h2 : ((2 : ℝ) / 2 : ℝ) = 1 := by norm_num
  rw [Nat.cast_ofNat, h1, h2, Real.rpow_one, Real.Gamma_two, div_one]

private lemma coneSolidAngle_two (r : ℝ) : coneSolidAngle 2 r = 2 * Real.arctan r := by
  unfold coneSolidAngle
  simp only [Nat.cast_ofNat, show (2 : ℕ) - 1 = 1 from rfl, show (2 : ℕ) - 2 = 0 from rfl,
    pow_zero, unitBallVol_one, intervalIntegral.integral_const, smul_eq_mul, sub_zero, mul_one]
  ring

private lemma coneRadiusOfSolidAngle_two_pi_div_three :
    coneRadiusOfSolidAngle 2 (Real.pi / 3) = 1 / Real.sqrt 3 := by
  unfold coneRadiusOfSolidAngle
  have h3pos : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hval : Real.arctan (1 / Real.sqrt 3) = Real.pi / 6 := by
    rw [← Real.tan_pi_div_six]
    exact Real.arctan_tan (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos])
  have hgreatest :
      IsGreatest { r : ℝ | 0 ≤ r ∧ coneSolidAngle 2 r ≤ Real.pi / 3 } (1 / Real.sqrt 3) := by
    refine ⟨⟨by positivity, ?_⟩, ?_⟩
    · rw [coneSolidAngle_two, hval]; linarith
    · rintro r ⟨_, hr⟩
      rw [coneSolidAngle_two] at hr
      have hat : Real.arctan r ≤ Real.arctan (1 / Real.sqrt 3) := by
        rw [hval]; linarith
      exact Real.arctan_strictMono.le_iff_le.mp hat
  exact hgreatest.csSup_eq

theorem liu_theorem_B_recovers_hexagon_2d :
    liuFacetBound 2 6 = 5 / (36 * Real.sqrt 3) := by
  unfold liuFacetBound gCone coneNSMByRadius coneVol unitSphereArea
  have h3pos : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have h3ne : Real.sqrt 3 ≠ 0 := ne_of_gt h3pos
  have hsq3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have harea : (2 : ℝ) * unitBallVol 2 / (6 : ℝ) = Real.pi / 3 := by
    rw [unitBallVol_two]; ring
  have hexp1 : -((2 : ℝ) / (2 : ℝ)) = -1 := by norm_num
  have hexp1' : -(2 : ℝ) / (2 : ℝ) = -1 := by norm_num
  have hexp2 : (2 : ℝ) / (2 : ℝ) = 1 := by norm_num
  simp only [Nat.cast_ofNat, show (2 : ℕ) - 1 = 1 from rfl, pow_one, unitBallVol_one]
  rw [harea, coneRadiusOfSolidAngle_two_pi_div_three, hexp1', hexp2, Real.rpow_neg_one, Real.rpow_one]
  have hvol : 2 * (1 / Real.sqrt 3) / 2 = 1 / Real.sqrt 3 := by ring
  rw [hvol]
  field_simp [h3ne]
  nlinarith [hsq3]

/-! ### Part 3: `minkowski_voronoi_facet_upper_bound` -/

private lemma int_coords_unique {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0)
    {z₁ z₂ : Fin d → ℤ}
    (h : ∀ i : Fin d, ∑ j : Fin d, B i j * (z₁ j : ℝ) = ∑ j : Fin d, B i j * (z₂ j : ℝ)) :
    z₁ = z₂ := by
  have hu : IsUnit B.det := isUnit_iff_ne_zero.mpr hdet
  have hmul : B.mulVec (fun j => (z₁ j : ℝ)) = B.mulVec (fun j => (z₂ j : ℝ)) := by
    ext i
    simpa [Matrix.mulVec, dotProduct] using h i
  have hinv := congrArg (B⁻¹).mulVec hmul
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul B hu,
      Matrix.one_mulVec, Matrix.one_mulVec] at hinv
  ext j
  have hj := congrFun hinv j
  exact_mod_cast hj

private lemma midpoint_mem_lattice_of_same_parity {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v₁ v₂ : EuclideanSpace ℝ (Fin d)} {z₁ z₂ : Fin d → ℤ}
    (hv₁ : ∀ i, v₁ i = ∑ j, B i j * (z₁ j : ℝ))
    (hv₂ : ∀ i, v₂ i = ∑ j, B i j * (z₂ j : ℝ))
    (hpar : ∀ j, (z₁ j % 2 != 0) = (z₂ j % 2 != 0)) :
    ((1 / 2 : ℝ) • (v₁ + v₂)) ∈ latticePoints B ∧
    ((1 / 2 : ℝ) • (v₁ - v₂)) ∈ latticePoints B := by
  have hmod : ∀ j, z₁ j % 2 = z₂ j % 2 := by
    intro j
    have h1 := Int.emod_two_eq_zero_or_one (z₁ j)
    have h2 := Int.emod_two_eq_zero_or_one (z₂ j)
    have hp := hpar j
    rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2 <;> simp [h1, h2] at hp ⊢
  constructor
  · refine ⟨fun j => (z₁ j + z₂ j) / 2, fun i => ?_⟩
    have hsum : ∀ j, (((z₁ j + z₂ j) / 2 : ℤ) : ℝ) = ((z₁ j : ℝ) + (z₂ j : ℝ)) / 2 := by
      intro j
      have hdiv : 2 * ((z₁ j + z₂ j) / 2) = z₁ j + z₂ j := by
        have := hmod j; omega
      have hR : ((2 * ((z₁ j + z₂ j) / 2) : ℤ) : ℝ) = ((z₁ j + z₂ j : ℤ) : ℝ) := by
        exact_mod_cast hdiv
      push_cast at hR
      linarith
    simp only [PiLp.smul_apply, PiLp.add_apply, smul_eq_mul, hv₁ i, hv₂ i, hsum]
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  · refine ⟨fun j => (z₁ j - z₂ j) / 2, fun i => ?_⟩
    have hsub : ∀ j, (((z₁ j - z₂ j) / 2 : ℤ) : ℝ) = ((z₁ j : ℝ) - (z₂ j : ℝ)) / 2 := by
      intro j
      have hdiv : 2 * ((z₁ j - z₂ j) / 2) = z₁ j - z₂ j := by
        have := hmod j; omega
      have hR : ((2 * ((z₁ j - z₂ j) / 2) : ℤ) : ℝ) = ((z₁ j - z₂ j : ℤ) : ℝ) := by
        exact_mod_cast hdiv
      push_cast at hR
      linarith
    simp only [PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul, hv₁ i, hv₂ i, hsub]
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

private lemma parallelogram_voronoi_conflict {d : ℕ}
    {x v₁ v₂ : EuclideanSpace ℝ (Fin d)}
    (heq : ‖x‖ = ‖x - v₁‖)
    (hnorm : ‖v₂‖ ≤ ‖v₁‖)
    (h1 : ‖x‖ < ‖x - (1 / 2 : ℝ) • (v₁ + v₂)‖)
    (h2 : ‖x‖ < ‖x - (1 / 2 : ℝ) • (v₁ - v₂)‖) : False := by
  let a := x - (1 / 2 : ℝ) • v₁
  let b₁ := (1 / 2 : ℝ) • v₁
  let b₂ := (1 / 2 : ℝ) • v₂
  have hpa1 : ‖a + b₁‖ ^ 2 + ‖a - b₁‖ ^ 2 =
      2 * (‖a‖ ^ 2 + ‖b₁‖ ^ 2) := parallelogram_law_with_norm ℝ a b₁
  have hpa2 : ‖a + b₂‖ ^ 2 + ‖a - b₂‖ ^ 2 =
      2 * (‖a‖ ^ 2 + ‖b₂‖ ^ 2) := parallelogram_law_with_norm ℝ a b₂
  have hab1p : a + b₁ = x := by simp [a, b₁]
  have hab1m : a - b₁ = x - v₁ := by
    simp only [a, b₁]; module
  have hab2p : a + b₂ = x - (1 / 2 : ℝ) • (v₁ - v₂) := by
    simp only [a, b₂]; module
  have hab2m : a - b₂ = x - (1 / 2 : ℝ) • (v₁ + v₂) := by
    simp only [a, b₂]; module
  rw [hab1p, hab1m, ← heq] at hpa1
  rw [hab2p, hab2m] at hpa2
  have hb_le : ‖b₂‖ ≤ ‖b₁‖ := by
    simp only [b₁, b₂, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    nlinarith
  have hsq1 : ‖x‖ ^ 2 < ‖x - (1 / 2 : ℝ) • (v₁ + v₂)‖ ^ 2 := by
    nlinarith [norm_nonneg x, norm_nonneg (x - (1 / 2 : ℝ) • (v₁ + v₂))]
  have hsq2 : ‖x‖ ^ 2 < ‖x - (1 / 2 : ℝ) • (v₁ - v₂)‖ ^ 2 := by
    nlinarith [norm_nonneg x, norm_nonneg (x - (1 / 2 : ℝ) • (v₁ - v₂))]
  have hb_sq : ‖b₂‖ ^ 2 ≤ ‖b₁‖ ^ 2 := by
    nlinarith [norm_nonneg b₁, norm_nonneg b₂]
  linarith

private lemma relevant_parity_nonzero {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v : EuclideanSpace ℝ (Fin d)} {z : Fin d → ℤ}
    (hv : IsVoronoiRelevant B v)
    (hz : ∀ i, v i = ∑ j, B i j * (z j : ℝ)) :
    (fun j => z j % 2 != 0) ≠ (fun _ => false) := by
  intro hall
  have hpar : ∀ j, (z j % 2 != 0) = (((0 : Fin d → ℤ) j) % 2 != 0) := by
    intro j
    have := congrFun hall j
    simpa using this
  have h0 : ∀ i, (0 : EuclideanSpace ℝ (Fin d)) i = ∑ j, B i j * ((0 : Fin d → ℤ) j : ℝ) := by
    intro i; simp
  have hhalf : ((1 / 2 : ℝ) • v) ∈ latticePoints B := by
    have := (midpoint_mem_lattice_of_same_parity B hz h0 hpar).1
    simpa using this
  rcases hv with ⟨_, hvne, x, hxe, hxstrict⟩
  have hhalf_ne0 : (1 / 2 : ℝ) • v ≠ 0 := by
    intro h
    have := congrArg ((2 : ℝ) • ·) h
    simp [smul_smul] at this
    exact hvne this
  have hhalf_nev : (1 / 2 : ℝ) • v ≠ v := by
    intro h
    have h2 : (1 / 2 : ℝ) • v - v = 0 := sub_eq_zero.mpr h
    have h3 : (-(1 / 2 : ℝ)) • v = 0 := by
      convert h2 using 1; module
    have := congrArg ((-2 : ℝ) • ·) h3
    simp [smul_smul] at this
    exact hvne this
  have hlt := hxstrict ((1 / 2 : ℝ) • v) hhalf hhalf_ne0 hhalf_nev
  have hnorm0 : ‖(0 : EuclideanSpace ℝ (Fin d))‖ ≤ ‖v‖ := by simp
  have hlt1 : ‖x‖ < ‖x - (1 / 2 : ℝ) • (v + 0)‖ := by simpa using hlt
  have hlt2 : ‖x‖ < ‖x - (1 / 2 : ℝ) • (v - 0)‖ := by simpa using hlt
  exact parallelogram_voronoi_conflict hxe hnorm0 hlt1 hlt2

private lemma relevant_same_parity_eq_or_neg {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v₁ v₂ : EuclideanSpace ℝ (Fin d)} {z₁ z₂ : Fin d → ℤ}
    (hv₁ : IsVoronoiRelevant B v₁) (hv₂ : IsVoronoiRelevant B v₂)
    (hz₁ : ∀ i, v₁ i = ∑ j, B i j * (z₁ j : ℝ))
    (hz₂ : ∀ i, v₂ i = ∑ j, B i j * (z₂ j : ℝ))
    (hpar : (fun j => z₁ j % 2 != 0) = (fun j => z₂ j % 2 != 0)) :
    v₁ = v₂ ∨ v₁ = -v₂ := by
  by_contra hne
  push_neg at hne
  rcases hne with ⟨hne1, hne2⟩
  have hpar' : ∀ j, (z₁ j % 2 != 0) = (z₂ j % 2 != 0) := fun j => congrFun hpar j
  have ⟨hwp, hwm⟩ := midpoint_mem_lattice_of_same_parity B hz₁ hz₂ hpar'
  have hw_ne : ∀ (a b : EuclideanSpace ℝ (Fin d)), a ≠ b → a ≠ -b →
      (1 / 2 : ℝ) • (a + b) ≠ 0 ∧ (1 / 2 : ℝ) • (a - b) ≠ 0 ∧
      (1 / 2 : ℝ) • (a + b) ≠ a ∧ (1 / 2 : ℝ) • (a - b) ≠ a := by
    intro a b hab habn
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro h
      have h2 := congrArg ((2 : ℝ) • ·) h
      simp [smul_smul] at h2
      exact habn (eq_neg_of_add_eq_zero_left h2)
    · intro h
      have h2 := congrArg ((2 : ℝ) • ·) h
      simp [smul_smul] at h2
      exact hab (sub_eq_zero.mp h2)
    · intro h
      have h2 := congrArg ((2 : ℝ) • ·) h
      simp [smul_smul] at h2
      have : b = a := by
        have := sub_eq_zero.mpr h2
        have h3 : b - a = 0 := by convert this using 1; module
        exact sub_eq_zero.mp h3
      exact hab this.symm
    · intro h
      have h2 := congrArg ((2 : ℝ) • ·) h
      simp [smul_smul] at h2
      have : a + b = 0 := by
        have := sub_eq_zero.mpr h2
        have h3 : -(a + b) = 0 := by convert this using 1; module
        exact neg_eq_zero.mp h3
      exact habn (eq_neg_of_add_eq_zero_left this)
  rcases le_total ‖v₂‖ ‖v₁‖ with hle | hle
  · rcases hv₁ with ⟨_, _, x, hxe, hxstrict⟩
    obtain ⟨hp0, hm0, hp1, hm1⟩ := hw_ne v₁ v₂ hne1 hne2
    exact parallelogram_voronoi_conflict hxe hle
      (hxstrict _ hwp hp0 hp1) (hxstrict _ hwm hm0 hm1)
  · rcases hv₂ with ⟨_, _, x, hxe, hxstrict⟩
    have hne1' : v₂ ≠ v₁ := Ne.symm hne1
    have hne2' : v₂ ≠ -v₁ := fun h => hne2 (by rw [h, neg_neg])
    obtain ⟨hp0, hm0, hp1, hm1⟩ := hw_ne v₂ v₁ hne1' hne2'
    have hpar_sym : ∀ j, (z₂ j % 2 != 0) = (z₁ j % 2 != 0) := fun j => (hpar' j).symm
    have ⟨hwp', hwm'⟩ := midpoint_mem_lattice_of_same_parity B hz₂ hz₁ hpar_sym
    exact parallelogram_voronoi_conflict hxe hle
      (hxstrict _ hwp' hp0 hp1) (hxstrict _ hwm' hm0 hm1)

theorem minkowski_voronoi_facet_upper_bound (d : ℕ) (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    voronoiFacetCount B ≤ 2 * (2 ^ d - 1) := by
  classical
  let S : Set (EuclideanSpace ℝ (Fin d)) := { v | IsVoronoiRelevant B v }
  let P := { f : Fin d → Bool // f ≠ (fun _ => false) }
  have hPcard : Fintype.card P = 2 ^ d - 1 := by
    have hsub : Fintype.card P = Fintype.card (Fin d → Bool) -
        Fintype.card { f : Fin d → Bool // f = (fun _ => false) } := by
      simpa [P] using Fintype.card_subtype_compl (fun f : Fin d → Bool => f = (fun _ => false))
    have htot : Fintype.card (Fin d → Bool) = 2 ^ d := by
      simp [Fintype.card_pi, Fintype.card_bool]
    have h1 : Fintype.card { f : Fin d → Bool // f = (fun _ => false) } = 1 :=
      Fintype.card_unique
    omega
  -- Map each `v ∈ S` to its nonzero parity class `parOf v : P`
  have hcoord : ∀ v : S, ∃ z : Fin d → ℤ, ∀ i, (v : EuclideanSpace ℝ (Fin d)) i =
      ∑ j, B i j * (z j : ℝ) := fun v => v.2.1
  let zOf : S → (Fin d → ℤ) := fun v => Classical.choose (hcoord v)
  have hzOf : ∀ v : S, ∀ i, (v : EuclideanSpace ℝ (Fin d)) i =
      ∑ j, B i j * (zOf v j : ℝ) := fun v => Classical.choose_spec (hcoord v)
  let parOf : S → P := fun v =>
    ⟨fun j => zOf v j % 2 != 0, relevant_parity_nonzero B v.2 (hzOf v)⟩
  -- For each `p : P` with nonempty fiber, pick a canonical representative `rep p`
  let φ : S → P × Bool := fun v =>
    (parOf v,
      if h : ∃ u : S, parOf u = parOf v then decide (v = Classical.choose h) else false)
  have hφ_inj : Function.Injective φ := by
    intro v₁ v₂ hEq
    have hp : parOf v₁ = parOf v₂ := congrArg Prod.fst hEq
    have hb : (φ v₁).2 = (φ v₂).2 := congrArg Prod.snd hEq
    have hex1 : ∃ u : S, parOf u = parOf v₁ := ⟨v₁, rfl⟩
    have hex2 : ∃ u : S, parOf u = parOf v₂ := ⟨v₂, rfl⟩
    have hpar_eq : (fun j => zOf v₁ j % 2 != 0) = (fun j => zOf v₂ j % 2 != 0) :=
      congrArg Subtype.val hp
    have hv12 := relevant_same_parity_eq_or_neg B v₁.2 v₂.2 (hzOf v₁) (hzOf v₂) hpar_eq
    rcases hv12 with hsame | hneg
    · exact Subtype.ext hsame
    · exfalso
      -- Both `v₁` and `v₂` lie in the same fiber `parOf v₁ = parOf v₂`; their second bits match
      -- against the SAME canonical representative `r = Classical.choose hex1`!
      have hchoose_eq : Classical.choose hex1 = Classical.choose hex2 := by
        congr 1
        funext u; rw [hp]
      let r : S := Classical.choose hex1
      have hr_par : parOf r = parOf v₁ := Classical.choose_spec hex1
      have hr1 : (r : EuclideanSpace ℝ (Fin d)) = v₁ ∨ (r : EuclideanSpace ℝ (Fin d)) = -v₁ :=
        relevant_same_parity_eq_or_neg B r.2 v₁.2 (hzOf r) (hzOf v₁)
          (congrArg Subtype.val hr_par)
      have hb' : decide (v₁ = r) = decide (v₂ = r) := by
        simpa [φ, dite_eq_left, hex1, hex2, hchoose_eq, r] using hb
      rcases hr1 with hr_eq1 | hr_eq_neg1
      · have hv1r : v₁ = r := Subtype.ext hr_eq1.symm
        have hv2r : v₂ = r := by
          have : decide (v₂ = r) = true := by rw [← hb', hv1r]; simp
          exact of_decide_eq_true this
        have h12 : (v₁ : EuclideanSpace ℝ (Fin d)) = v₂ := by rw [hv1r, hv2r]
        have hzero : (v₁ : EuclideanSpace ℝ (Fin d)) = 0 := by
          have h2 : (v₁ : EuclideanSpace ℝ (Fin d)) + v₁ = 0 := by
            calc (v₁ : EuclideanSpace ℝ (Fin d)) + v₁ = v₁ + v₂ := by rw [h12]
              _ = -v₂ + v₂ := by rw [hneg]
              _ = 0 := neg_add_cancel _
          have h3 : (2 : ℝ) • (v₁ : EuclideanSpace ℝ (Fin d)) = 0 := by
            rw [two_smul]; exact h2
          exact (smul_eq_zero.mp h3).resolve_left (by norm_num)
        exact v₁.2.2.1 hzero
      · have hv2r : v₂ = r := Subtype.ext (by rw [hr_eq_neg1, hneg, neg_neg])
        have hv1r : v₁ = r := by
          have : decide (v₁ = r) = true := by rw [hb', hv2r]; simp
          exact of_decide_eq_true this
        have h12 : (v₁ : EuclideanSpace ℝ (Fin d)) = v₂ := by rw [hv1r, hv2r]
        have hzero : (v₁ : EuclideanSpace ℝ (Fin d)) = 0 := by
          have h2 : (v₁ : EuclideanSpace ℝ (Fin d)) + v₁ = 0 := by
            calc (v₁ : EuclideanSpace ℝ (Fin d)) + v₁ = v₁ + v₂ := by rw [h12]
              _ = -v₂ + v₂ := by rw [hneg]
              _ = 0 := neg_add_cancel _
          have h3 : (2 : ℝ) • (v₁ : EuclideanSpace ℝ (Fin d)) = 0 := by
            rw [two_smul]; exact h2
          exact (smul_eq_zero.mp h3).resolve_left (by norm_num)
        exact v₁.2.2.1 hzero
  haveI : Finite S := Finite.of_injective φ hφ_inj
  haveI : Fintype S := Fintype.ofFinite S
  have hSfin : S.Finite := Set.toFinite S
  have hcard_le : Fintype.card S ≤ Fintype.card (P × Bool) := Fintype.card_le_of_injective φ hφ_inj
  rw [Fintype.card_prod, hPcard, Fintype.card_bool] at hcard_le
  unfold voronoiFacetCount
  change S.ncard ≤ 2 * (2 ^ d - 1)
  rw [Set.ncard_eq_toFinset_card S hSfin]
  have hft : hSfin.toFinset.card = Fintype.card S := by
    rw [← Fintype.card_coe]
    exact Fintype.card_congr (Equiv.subtypeEquivRight (fun x => Set.Finite.mem_toFinset hSfin))
  omega

/-! ### Part 4: `d4_nsm_exact` (Exact 24-Cell Lebesgue Integral `= 13 / (120 √2)`) -/

private def P24Pred (a b c d : ℝ) : Prop :=
  |a| + |b| ≤ 1 ∧ |a| + |c| ≤ 1 ∧ |a| + |d| ≤ 1 ∧
  |b| + |c| ≤ 1 ∧ |b| + |d| ≤ 1 ∧ |c| + |d| ≤ 1

private lemma d4_voronoi_cell_eq :
    voronoiCell D4Basis =
      { x : EuclideanSpace ℝ (Fin 4) | P24Pred (x 0) (x 1) (x 2) (x 3) } := by
  have hchar := d4_lattice_characterization.2
  ext x
  simp only [voronoiCell, Set.mem_setOf_eq, P24Pred]
  have hnorm_sq : ∀ u : EuclideanSpace ℝ (Fin 4),
      ‖u‖ ^ 2 = (u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 + (u 3) ^ 2 := by
    intro u
    rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_four]
    simp [Real.norm_eq_abs, sq_abs]
  constructor
  · intro hx
    have hpair : ∀ i j : Fin 4, i ≠ j → |x i| + |x j| ≤ 1 := by
      intro i j hij
      let si : ℤ := if 0 ≤ x i then 1 else -1
      let sj : ℤ := if 0 ≤ x j then 1 else -1
      let v : EuclideanSpace ℝ (Fin 4) :=
        WithLp.toLp 2 (fun k : Fin 4 => if k = i then (si : ℝ) else if k = j then (sj : ℝ) else 0)
      have hv_mem : v ∈ latticePoints D4Basis := by
        rw [hchar]
        refine ⟨fun k => ?_, (si + sj) / 2, ?_⟩
        · by_cases hki : k = i
          · exact ⟨si, by simp [v, hki]⟩
          · by_cases hkj : k = j
            · exact ⟨sj, by subst hkj; simp [v, hij.symm]⟩
            · exact ⟨0, by simp [v, hki, hkj]⟩
        · have hdiv : 2 * ((si + sj) / 2) = si + sj := by
            dsimp [si, sj]; split_ifs <;> omega
          have hsum_v : ∑ k : Fin 4, v k = (si : ℝ) + (sj : ℝ) := by
            have h1 : ∀ k : Fin 4, v k = (if k = i then (si : ℝ) else 0) + (if k = j then (sj : ℝ) else 0) := by
              intro k
              by_cases hki : k = i
              · subst hki; simp [v, hij]
              · by_cases hkj : k = j
                · subst hkj; simp [v, hki]
                · simp [v, hki, hkj]
            simp_rw [h1, Finset.sum_add_distrib, Finset.sum_ite_eq']
            simp
          rw [hsum_v]
          have hR : ((2 * ((si + sj) / 2) : ℤ) : ℝ) = ((si + sj : ℤ) : ℝ) := by
            exact_mod_cast hdiv
          push_cast at hR
          linarith
      have hle := hx v hv_mem
      have hsq : ∑ k : Fin 4, (x k) ^ 2 ≤ ∑ k : Fin 4, (x k - v k) ^ 2 := by
        have h1 : ‖x‖ ^ 2 ≤ ‖x - v‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hle 2
        rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq] at h1
        simpa only [Real.norm_eq_abs, sq_abs, PiLp.sub_apply] using h1
      have hdiff : ∑ k : Fin 4, ((x k - v k) ^ 2 - (x k) ^ 2) =
          ((x i - (si : ℝ)) ^ 2 - (x i) ^ 2) + ((x j - (sj : ℝ)) ^ 2 - (x j) ^ 2) := by
        have hterm : ∀ k : Fin 4, (x k - v k) ^ 2 - (x k) ^ 2 =
            (if k = i then (x i - (si : ℝ)) ^ 2 - (x i) ^ 2 else 0) +
            (if k = j then (x j - (sj : ℝ)) ^ 2 - (x j) ^ 2 else 0) := by
          intro k
          by_cases hki : k = i
          · subst hki; simp [v, hij]
          · by_cases hkj : k = j
            · subst hkj; simp [v, hki]
            · simp [v, hki, hkj]
        simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq']
        simp
      have hdiff_nn : 0 ≤ ∑ k : Fin 4, ((x k - v k) ^ 2 - (x k) ^ 2) := by
        rw [Finset.sum_sub_distrib]; linarith
      rw [hdiff] at hdiff_nn
      have hsi_sq : (si : ℝ) ^ 2 = 1 := by dsimp [si]; split_ifs <;> norm_num
      have hsj_sq : (sj : ℝ) ^ 2 = 1 := by dsimp [sj]; split_ifs <;> norm_num
      have hsi_mul : (si : ℝ) * x i = |x i| := by
        dsimp [si]; split_ifs with h
        · rw [abs_of_nonneg h]; ring
        · rw [abs_of_neg (lt_of_not_ge h)]; ring
      have hsj_mul : (sj : ℝ) * x j = |x j| := by
        dsimp [sj]; split_ifs with h
        · rw [abs_of_nonneg h]; ring
        · rw [abs_of_neg (lt_of_not_ge h)]; ring
      have hkey : 2 * ((si : ℝ) * x i + (sj : ℝ) * x j) ≤ (si : ℝ) ^ 2 + (sj : ℝ) ^ 2 := by
        nlinarith
      linarith
    exact ⟨hpair 0 1 (by decide), hpair 0 2 (by decide), hpair 0 3 (by decide),
           hpair 1 2 (by decide), hpair 1 3 (by decide), hpair 2 3 (by decide)⟩
  · rintro ⟨h01, h02, h03, h12, h13, h23⟩ v hv
    rw [hchar] at hv
    rcases hv with ⟨hint, k, hsum⟩
    choose n hn using hint
    have hsumZ : n 0 + n 1 + n 2 + n 3 = 2 * k := by
      have hR : ((n 0 + n 1 + n 2 + n 3 : ℤ) : ℝ) = ((2 * k : ℤ) : ℝ) := by
        push_cast; rw [Fin.sum_univ_four] at hsum; linarith [hn 0, hn 1, hn 2, hn 3]
      exact_mod_cast hR
    have hsq_goal : ‖x‖ ^ 2 ≤ ‖x - v‖ ^ 2 := by
      rw [hnorm_sq x, hnorm_sq (x - v)]
      have habs_le : ∀ (a b : ℝ), a * b ≤ |a| * |b| := fun a b => by
        calc a * b ≤ |a * b| := le_abs_self _
          _ = |a| * |b| := abs_mul a b
      -- Helper: for any integer `m` and `t` with `0 ≤ t ≤ 1/2`, `2 * t * |m| ≤ m^2`
      have hhalf : ∀ (t : ℝ) (m : ℤ), t ≤ 1 / 2 → 2 * t * |(m : ℝ)| ≤ (m : ℝ) ^ 2 := by
        intro t m ht
        have hm1 : |(m : ℝ)| ≤ (m : ℝ) ^ 2 := by
          have hZ : |m| ≤ m ^ 2 := by
            rcases lt_trichotomy m 0 with h | rfl | h
            · rw [abs_of_neg h]; nlinarith
            · simp
            · rw [abs_of_pos h]; nlinarith
          have hR : ((|m| : ℤ) : ℝ) ≤ ((m ^ 2 : ℤ) : ℝ) := by exact_mod_cast hZ
          simpa using hR
        nlinarith [abs_nonneg (m : ℝ)]
      -- Helper: when one coord `a` has `|a| ≥` the others `b, c, d`, the pair sum holds
      have hdom : ∀ (a b c d : ℝ) (na nb nc nd : ℤ),
          |b| ≤ |a| → |c| ≤ |a| → |d| ≤ |a| →
          |a| + |b| ≤ 1 → |a| + |c| ≤ 1 → |a| + |d| ≤ 1 →
          (na + nb + nc + nd) % 2 = 0 →
          2 * (|a| * |(na : ℝ)| + |b| * |(nb : ℝ)| + |c| * |(nc : ℝ)| + |d| * |(nd : ℝ)|) ≤
            (na : ℝ) ^ 2 + (nb : ℝ) ^ 2 + (nc : ℝ) ^ 2 + (nd : ℝ) ^ 2 := by
        intro a b c d na nb nc nd hba hca hda hab hac had heven
        have hb2 : |b| ≤ 1 / 2 := by linarith
        have hc2 : |c| ≤ 1 / 2 := by linarith
        have hd2 : |d| ≤ 1 / 2 := by linarith
        have ha1 : |a| ≤ 1 := by linarith [abs_nonneg b]
        have hpair_ge1 : ∀ (u : ℝ) (nu : ℤ), |u| ≤ 1 / 2 → |a| + |u| ≤ 1 → nu ≠ 0 →
            2 * |a| * 1 + 2 * |u| * |(nu : ℝ)| ≤ 1 + (nu : ℝ) ^ 2 := by
          intro u nu hu hau hne
          have hnu1 : (1 : ℝ) ≤ |(nu : ℝ)| := by
            have hZ : (1 : ℤ) ≤ |nu| := by rcases abs_cases nu with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
            have hR : ((1 : ℤ) : ℝ) ≤ ((|nu| : ℤ) : ℝ) := by exact_mod_cast hZ
            simpa using hR
          have hsqnu : |(nu : ℝ)| ^ 2 = (nu : ℝ) ^ 2 := sq_abs _
          nlinarith [abs_nonneg u]
        by_cases hna0 : na = 0
        · subst hna0
          simp only [Int.cast_zero, abs_zero, mul_zero, zero_add, ne_eq, OfNat.ofNat_ne_zero,
            not_false_eq_true, zero_pow]
          linarith [hhalf |b| nb hb2, hhalf |c| nc hc2, hhalf |d| nd hd2]
        · by_cases hna2 : 2 ≤ |na|
          · have hna_ge : (2 : ℝ) ≤ |(na : ℝ)| := by
              have hR : ((2 : ℤ) : ℝ) ≤ ((|na| : ℤ) : ℝ) := by exact_mod_cast hna2
              simpa using hR
            have hsqna : |(na : ℝ)| ^ 2 = (na : ℝ) ^ 2 := sq_abs _
            have hna_ok : 2 * |a| * |(na : ℝ)| ≤ (na : ℝ) ^ 2 := by nlinarith [abs_nonneg a]
            linarith [hhalf |b| nb hb2, hhalf |c| nc hc2, hhalf |d| nd hd2]
          · have hna1 : |(na : ℝ)| = 1 := by
              have hZ : |na| = 1 := by rcases abs_cases na with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
              have hR : ((|na| : ℤ) : ℝ) = ((1 : ℤ) : ℝ) := by exact_mod_cast hZ
              simpa using hR
            have hna_sq : (na : ℝ) ^ 2 = 1 := by
              rw [← sq_abs (na : ℝ), hna1]; norm_num
            have hother : nb ≠ 0 ∨ nc ≠ 0 ∨ nd ≠ 0 := by
              rcases abs_cases na with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
            rw [hna1, hna_sq]
            rcases hother with hnb | hnc | hnd
            · linarith [hpair_ge1 b nb hb2 hab hnb, hhalf |c| nc hc2, hhalf |d| nd hd2]
            · linarith [hpair_ge1 c nc hc2 hac hnc, hhalf |b| nb hb2, hhalf |d| nd hd2]
            · linarith [hpair_ge1 d nd hd2 had hnd, hhalf |b| nb hb2, hhalf |c| nc hc2]
      have hev0 : (n 0 + n 1 + n 2 + n 3) % 2 = 0 := by omega
      have hlin : 2 * (x 0 * (n 0 : ℝ) + x 1 * (n 1 : ℝ) + x 2 * (n 2 : ℝ) + x 3 * (n 3 : ℝ)) ≤
          (n 0 : ℝ) ^ 2 + (n 1 : ℝ) ^ 2 + (n 2 : ℝ) ^ 2 + (n 3 : ℝ) ^ 2 := by
        have hmain :
            2 * (|x 0| * |(n 0 : ℝ)| + |x 1| * |(n 1 : ℝ)| +
                 |x 2| * |(n 2 : ℝ)| + |x 3| * |(n 3 : ℝ)|) ≤
              (n 0 : ℝ) ^ 2 + (n 1 : ℝ) ^ 2 + (n 2 : ℝ) ^ 2 + (n 3 : ℝ) ^ 2 := by
          have hmax : ∃ m : Fin 4, ∀ j : Fin 4, |x j| ≤ |x m| := by
            obtain ⟨m, _, hm⟩ :=
              Finset.exists_max_image (Finset.univ : Finset (Fin 4)) (fun i => |x i|)
                ⟨0, Finset.mem_univ 0⟩
            exact ⟨m, fun j => hm j (Finset.mem_univ j)⟩
          rcases hmax with ⟨m, hm⟩
          fin_cases m
          · exact hdom (x 0) (x 1) (x 2) (x 3) (n 0) (n 1) (n 2) (n 3)
              (hm 1) (hm 2) (hm 3) h01 h02 h03 hev0
          · linarith [hdom (x 1) (x 0) (x 2) (x 3) (n 1) (n 0) (n 2) (n 3)
              (hm 0) (hm 2) (hm 3) (by linarith) h12 h13 (by omega)]
          · linarith [hdom (x 2) (x 0) (x 1) (x 3) (n 2) (n 0) (n 1) (n 3)
              (hm 0) (hm 1) (hm 3) (by linarith) (by linarith) h23 (by omega)]
          · linarith [hdom (x 3) (x 0) (x 1) (x 2) (n 3) (n 0) (n 1) (n 2)
              (hm 0) (hm 1) (hm 2) (by linarith) (by linarith) (by linarith) (by omega)]
        linarith [habs_le (x 0) (n 0 : ℝ), habs_le (x 1) (n 1 : ℝ),
                  habs_le (x 2) (n 2 : ℝ), habs_le (x 3) (n 3 : ℝ)]
      simp only [PiLp.sub_apply, hn 0, hn 1, hn 2, hn 3]
      nlinarith
    nlinarith [norm_nonneg x, norm_nonneg (x - v)]

private def e4 : (Fin 4 → ℝ) ≃ᵐ ℝ × (ℝ × (ℝ × ℝ)) :=
  (MeasurableEquiv.piFinSuccAbove (fun _ : Fin 4 => ℝ) 0).trans <|
    (MeasurableEquiv.refl ℝ).prodCongr <|
      (MeasurableEquiv.piFinSuccAbove (fun _ : Fin 3 => ℝ) 0).trans <|
        (MeasurableEquiv.refl ℝ).prodCongr <|
          (MeasurableEquiv.piFinSuccAbove (fun _ : Fin 2 => ℝ) 0).trans <|
            (MeasurableEquiv.refl ℝ).prodCongr (MeasurableEquiv.funUnique (Fin 1) ℝ)

private lemma volume_preserving_e4 : MeasurePreserving e4 volume volume := by
  unfold e4
  refine (MeasureTheory.volume_preserving_piFinSuccAbove (fun _ : Fin 4 => ℝ) 0).trans ?_
  refine (MeasurePreserving.id volume).prod ?_
  refine (MeasureTheory.volume_preserving_piFinSuccAbove (fun _ : Fin 3 => ℝ) 0).trans ?_
  refine (MeasurePreserving.id volume).prod ?_
  refine (MeasureTheory.volume_preserving_piFinSuccAbove (fun _ : Fin 2 => ℝ) 0).trans ?_
  exact (MeasurePreserving.id volume).prod (MeasureTheory.volume_preserving_funUnique (Fin 1) ℝ)

private lemma e4_apply (x : Fin 4 → ℝ) : e4 x = (x 0, (x 1, (x 2, x 3))) := by
  rfl

private lemma intervalIntegral_const_add_sq (u : ℝ) (hu : 0 ≤ u) (C : ℝ) :
    ∫ t in (0 : ℝ)..u, (C + t ^ 2) = C * u + u ^ 3 / 3 := by
  rw [intervalIntegral.integral_add intervalIntegrable_const ((continuous_pow 2).intervalIntegrable 0 u),
      intervalIntegral.integral_const, integral_pow]
  simp only [smul_eq_mul, sub_zero, zero_pow (by norm_num : 2 + 1 ≠ 0), Nat.cast_ofNat]
  ring

private lemma cap_integral_val :
    ∫ a in (1 / 2 : ℝ)..1, (a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5) = 1 / 120 := by
  have hpoly : ∀ a : ℝ, a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5 =
      1 - 5 * a + 11 * a ^ 2 - 13 * a ^ 3 + 8 * a ^ 4 - 2 * a ^ 5 := fun a => by ring
  simp_rw [hpoly]
  have hF : ∀ a : ℝ, HasDerivAt
      (fun t : ℝ => t - 5 / 2 * t ^ 2 + 11 / 3 * t ^ 3 - 13 / 4 * t ^ 4 + 8 / 5 * t ^ 5 - 1 / 3 * t ^ 6)
      (1 - 5 * a + 11 * a ^ 2 - 13 * a ^ 3 + 8 * a ^ 4 - 2 * a ^ 5) a := by
    intro a
    have h1 : HasDerivAt (fun t : ℝ => t) 1 a := hasDerivAt_id a
    have h2 : HasDerivAt (fun t : ℝ => 5 / 2 * t ^ 2) (5 / 2 * (2 * a ^ 1)) a :=
      (hasDerivAt_pow 2 a).const_mul (5 / 2 : ℝ)
    have h3 : HasDerivAt (fun t : ℝ => 11 / 3 * t ^ 3) (11 / 3 * (3 * a ^ 2)) a :=
      (hasDerivAt_pow 3 a).const_mul (11 / 3 : ℝ)
    have h4 : HasDerivAt (fun t : ℝ => 13 / 4 * t ^ 4) (13 / 4 * (4 * a ^ 3)) a :=
      (hasDerivAt_pow 4 a).const_mul (13 / 4 : ℝ)
    have h5 : HasDerivAt (fun t : ℝ => 8 / 5 * t ^ 5) (8 / 5 * (5 * a ^ 4)) a :=
      (hasDerivAt_pow 5 a).const_mul (8 / 5 : ℝ)
    have h6 : HasDerivAt (fun t : ℝ => 1 / 3 * t ^ 6) (1 / 3 * (6 * a ^ 5)) a :=
      (hasDerivAt_pow 6 a).const_mul (1 / 3 : ℝ)
    have hall := ((((h1.sub h2).add h3).sub h4).add h5).sub h6
    have heq : (1 : ℝ) - 5 / 2 * (2 * a ^ 1) + 11 / 3 * (3 * a ^ 2) - 13 / 4 * (4 * a ^ 3) +
        8 / 5 * (5 * a ^ 4) - 1 / 3 * (6 * a ^ 5) =
        1 - 5 * a + 11 * a ^ 2 - 13 * a ^ 3 + 8 * a ^ 4 - 2 * a ^ 5 := by ring
    rwa [heq] at hall
  have hcont : Continuous (fun a : ℝ => 1 - 5 * a + 11 * a ^ 2 - 13 * a ^ 3 + 8 * a ^ 4 - 2 * a ^ 5) := by
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hF x) (hcont.intervalIntegrable (1 / 2) 1)]
  norm_num

private noncomputable def fCore (a b c d : ℝ) : ℝ :=
  if a ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧ b ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧
     c ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧ d ∈ Set.Ioc (0 : ℝ) (1 / 2)
  then a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 else 0

private noncomputable def fCap0 (a b c d : ℝ) : ℝ :=
  if a ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ b ∈ Set.Ioc (0 : ℝ) (1 - a) ∧
     c ∈ Set.Ioc (0 : ℝ) (1 - a) ∧ d ∈ Set.Ioc (0 : ℝ) (1 - a)
  then a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 else 0

private noncomputable def fPos (a b c d : ℝ) : ℝ :=
  if a ∈ Set.Ioc (0 : ℝ) 1 ∧ b ∈ Set.Ioc (0 : ℝ) 1 ∧
     c ∈ Set.Ioc (0 : ℝ) 1 ∧ d ∈ Set.Ioc (0 : ℝ) 1 ∧
     a + b ≤ 1 ∧ a + c ≤ 1 ∧ a + d ≤ 1 ∧ b + c ≤ 1 ∧ b + d ≤ 1 ∧ c + d ≤ 1
  then a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 else 0

private lemma fPos_eq_decomp (a b c d : ℝ) :
    fPos a b c d =
      fCore a b c d + fCap0 a b c d + fCap0 b a c d + fCap0 c a b d + fCap0 d a b c := by
  have hCap_le_half : ∀ u v w t : ℝ,
      (u ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ v ∈ Set.Ioc (0 : ℝ) (1 - u) ∧
       w ∈ Set.Ioc (0 : ℝ) (1 - u) ∧ t ∈ Set.Ioc (0 : ℝ) (1 - u)) →
      u ∈ Set.Ioc (0 : ℝ) 1 ∧ v ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧
      w ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧ t ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧
      u + v ≤ 1 ∧ u + w ≤ 1 ∧ u + t ≤ 1 ∧ v + w ≤ 1 ∧ v + t ≤ 1 ∧ w + t ≤ 1 := by
    rintro u v w t ⟨⟨hu1, hu2⟩, ⟨hv1, hv2⟩, ⟨hw1, hw2⟩, ⟨ht1, ht2⟩⟩
    exact ⟨⟨by linarith, hu2⟩, ⟨hv1, by linarith⟩, ⟨hw1, by linarith⟩, ⟨ht1, by linarith⟩,
      by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩
  unfold fPos fCore fCap0
  by_cases hP :
      a ∈ Set.Ioc (0 : ℝ) 1 ∧ b ∈ Set.Ioc (0 : ℝ) 1 ∧
      c ∈ Set.Ioc (0 : ℝ) 1 ∧ d ∈ Set.Ioc (0 : ℝ) 1 ∧
      a + b ≤ 1 ∧ a + c ≤ 1 ∧ a + d ≤ 1 ∧ b + c ≤ 1 ∧ b + d ≤ 1 ∧ c + d ≤ 1
  · rw [if_pos hP]
    rcases hP with ⟨⟨ha0, ha1⟩, ⟨hb0, hb1⟩, ⟨hc0, hc1⟩, ⟨hd0, hd1⟩, hab, hac, had, hbc, hbd, hcd⟩
    by_cases ha : 1 / 2 < a
    · have hc0 : a ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ b ∈ Set.Ioc (0 : ℝ) (1 - a) ∧
          c ∈ Set.Ioc (0 : ℝ) (1 - a) ∧ d ∈ Set.Ioc (0 : ℝ) (1 - a) :=
        ⟨⟨ha, ha1⟩, ⟨hb0, by linarith⟩, ⟨hc0, by linarith⟩, ⟨hd0, by linarith⟩⟩
      rw [if_neg (by intro h; linarith [h.1.2]), if_pos hc0,
          if_neg (by intro h; linarith [h.1.1]), if_neg (by intro h; linarith [h.1.1]),
          if_neg (by intro h; linarith [h.1.1])]
      ring
    · by_cases hb : 1 / 2 < b
      · have hc1' : b ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ a ∈ Set.Ioc (0 : ℝ) (1 - b) ∧
            c ∈ Set.Ioc (0 : ℝ) (1 - b) ∧ d ∈ Set.Ioc (0 : ℝ) (1 - b) :=
          ⟨⟨hb, hb1⟩, ⟨ha0, by linarith⟩, ⟨hc0, by linarith⟩, ⟨hd0, by linarith⟩⟩
        rw [if_neg (by intro h; linarith [h.2.1.2]), if_neg (by intro h; linarith [h.1.1]),
            if_pos hc1', if_neg (by intro h; linarith [h.1.1]),
            if_neg (by intro h; linarith [h.1.1])]
        ring
      · by_cases hc : 1 / 2 < c
        · have hc2 : c ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ a ∈ Set.Ioc (0 : ℝ) (1 - c) ∧
              b ∈ Set.Ioc (0 : ℝ) (1 - c) ∧ d ∈ Set.Ioc (0 : ℝ) (1 - c) :=
            ⟨⟨hc, hc1⟩, ⟨ha0, by linarith⟩, ⟨hb0, by linarith⟩, ⟨hd0, by linarith⟩⟩
          rw [if_neg (by intro h; linarith [h.2.2.1.2]), if_neg (by intro h; linarith [h.1.1]),
              if_neg (by intro h; linarith [h.1.1]), if_pos hc2,
              if_neg (by intro h; linarith [h.1.1])]
          ring
        · by_cases hd : 1 / 2 < d
          · have hc3 : d ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ a ∈ Set.Ioc (0 : ℝ) (1 - d) ∧
                b ∈ Set.Ioc (0 : ℝ) (1 - d) ∧ c ∈ Set.Ioc (0 : ℝ) (1 - d) :=
              ⟨⟨hd, hd1⟩, ⟨ha0, by linarith⟩, ⟨hb0, by linarith⟩, ⟨hc0, by linarith⟩⟩
            rw [if_neg (by intro h; linarith [h.2.2.2.2]), if_neg (by intro h; linarith [h.1.1]),
                if_neg (by intro h; linarith [h.1.1]), if_neg (by intro h; linarith [h.1.1]),
                if_pos hc3]
            ring
          · have hco : a ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧ b ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧
                c ∈ Set.Ioc (0 : ℝ) (1 / 2) ∧ d ∈ Set.Ioc (0 : ℝ) (1 / 2) :=
              ⟨⟨ha0, le_of_not_gt ha⟩, ⟨hb0, le_of_not_gt hb⟩,
               ⟨hc0, le_of_not_gt hc⟩, ⟨hd0, le_of_not_gt hd⟩⟩
            rw [if_pos hco, if_neg (by intro h; linarith [h.1.1]),
                if_neg (by intro h; linarith [h.1.1]), if_neg (by intro h; linarith [h.1.1]),
                if_neg (by intro h; linarith [h.1.1])]
            ring
  · rw [if_neg hP]
    rw [if_neg (by
          rintro ⟨⟨ha0, ha2⟩, ⟨hb0, hb2⟩, ⟨hc0, hc2⟩, ⟨hd0, hd2⟩⟩
          exact hP ⟨⟨ha0, by linarith⟩, ⟨hb0, by linarith⟩, ⟨hc0, by linarith⟩, ⟨hd0, by linarith⟩,
            by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩),
        if_neg (by
          intro h; obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hCap_le_half a b c d h
          exact hP ⟨h1, ⟨h2.1, by linarith [h2.2]⟩, ⟨h3.1, by linarith [h3.2]⟩,
            ⟨h4.1, by linarith [h4.2]⟩, h5, h6, h7, h8, h9, h10⟩),
        if_neg (by
          intro h; obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hCap_le_half b a c d h
          exact hP ⟨⟨h2.1, by linarith [h2.2]⟩, h1, ⟨h3.1, by linarith [h3.2]⟩,
            ⟨h4.1, by linarith [h4.2]⟩, by linarith, h8, h9, h6, h7, h10⟩),
        if_neg (by
          intro h; obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hCap_le_half c a b d h
          exact hP ⟨⟨h2.1, by linarith [h2.2]⟩, ⟨h3.1, by linarith [h3.2]⟩, h1,
            ⟨h4.1, by linarith [h4.2]⟩, h8, by linarith, h9, by linarith, h10, h7⟩),
        if_neg (by
          intro h; obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hCap_le_half d a b c h
          exact hP ⟨⟨h2.1, by linarith [h2.2]⟩, ⟨h3.1, by linarith [h3.2]⟩,
            ⟨h4.1, by linarith [h4.2]⟩, h1, h8, h9, by linarith, h10, by linarith, by linarith⟩)]
    ring

private lemma fCore_integrable :
    Integrable (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fCore p.1 p.2.1 p.2.2.1 p.2.2.2) volume := by
  let S : Set (ℝ × (ℝ × (ℝ × ℝ))) :=
    Set.Ioc 0 (1 / 2) ×ˢ (Set.Ioc 0 (1 / 2) ×ˢ (Set.Ioc 0 (1 / 2) ×ˢ Set.Ioc 0 (1 / 2)))
  have hSmeas : MeasurableSet S :=
    measurableSet_Ioc.prod (measurableSet_Ioc.prod (measurableSet_Ioc.prod measurableSet_Ioc))
  have hEq : (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fCore p.1 p.2.1 p.2.2.1 p.2.2.2) =
      S.indicator (fun p => p.1 ^ 2 + p.2.1 ^ 2 + p.2.2.1 ^ 2 + p.2.2.2 ^ 2) := by
    ext ⟨a, b, c, d⟩; simp [fCore, S, Set.indicator]
  rw [hEq, integrable_indicator_iff hSmeas]
  have hcont : Continuous (fun p : ℝ × (ℝ × (ℝ × ℝ)) => p.1 ^ 2 + p.2.1 ^ 2 + p.2.2.1 ^ 2 + p.2.2.2 ^ 2) := by
    fun_prop
  refine IntegrableOn.mono_set (t := Set.Icc 0 (1 / 2) ×ˢ (Set.Icc 0 (1 / 2) ×ˢ (Set.Icc 0 (1 / 2) ×ˢ Set.Icc 0 (1 / 2)))) ?_ ?_
  · exact hcont.continuousOn.integrableOn_compact
      (isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)))
  · exact Set.prod_mono Set.Ioc_subset_Icc_self
      (Set.prod_mono Set.Ioc_subset_Icc_self (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self))

private lemma fCap0_integrable :
    Integrable (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fCap0 p.1 p.2.1 p.2.2.1 p.2.2.2) volume := by
  let S : Set (ℝ × (ℝ × (ℝ × ℝ))) :=
    { p | p.1 ∈ Set.Ioc (1 / 2 : ℝ) 1 ∧ p.2.1 ∈ Set.Ioc (0 : ℝ) (1 - p.1) ∧
          p.2.2.1 ∈ Set.Ioc (0 : ℝ) (1 - p.1) ∧ p.2.2.2 ∈ Set.Ioc (0 : ℝ) (1 - p.1) }
  have hSmeas : MeasurableSet S := by
    have h1 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | (1 / 2 : ℝ) < p.1 } :=
      measurableSet_lt measurable_const measurable_fst
    have h2 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | p.1 ≤ 1 } :=
      measurableSet_le measurable_fst measurable_const
    have h3 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | (0 : ℝ) < p.2.1 } :=
      measurableSet_lt measurable_const (measurable_fst.comp measurable_snd)
    have h4 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | p.2.1 ≤ 1 - p.1 } :=
      measurableSet_le (measurable_fst.comp measurable_snd) (measurable_const.sub measurable_fst)
    have h5 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | (0 : ℝ) < p.2.2.1 } :=
      measurableSet_lt measurable_const (measurable_fst.comp (measurable_snd.comp measurable_snd))
    have h6 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | p.2.2.1 ≤ 1 - p.1 } :=
      measurableSet_le (measurable_fst.comp (measurable_snd.comp measurable_snd)) (measurable_const.sub measurable_fst)
    have h7 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | (0 : ℝ) < p.2.2.2 } :=
      measurableSet_lt measurable_const (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have h8 : MeasurableSet { p : ℝ × (ℝ × (ℝ × ℝ)) | p.2.2.2 ≤ 1 - p.1 } :=
      measurableSet_le (measurable_snd.comp (measurable_snd.comp measurable_snd)) (measurable_const.sub measurable_fst)
    exact (h1.inter h2).inter ((h3.inter h4).inter ((h5.inter h6).inter (h7.inter h8)))
  have hEq : (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fCap0 p.1 p.2.1 p.2.2.1 p.2.2.2) =
      S.indicator (fun p => p.1 ^ 2 + p.2.1 ^ 2 + p.2.2.1 ^ 2 + p.2.2.2 ^ 2) := by
    ext ⟨a, b, c, d⟩; simp [fCap0, S, Set.indicator]
  rw [hEq, integrable_indicator_iff hSmeas]
  have hcont : Continuous (fun p : ℝ × (ℝ × (ℝ × ℝ)) => p.1 ^ 2 + p.2.1 ^ 2 + p.2.2.1 ^ 2 + p.2.2.2 ^ 2) := by
    fun_prop
  refine IntegrableOn.mono_set (t := Set.Icc 0 1 ×ˢ (Set.Icc 0 1 ×ˢ (Set.Icc 0 1 ×ˢ Set.Icc 0 1))) ?_ ?_
  · exact hcont.continuousOn.integrableOn_compact
      (isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)))
  · rintro ⟨a, b, c, d⟩ ⟨⟨ha1, ha2⟩, ⟨hb1, hb2⟩, ⟨hc1, hc2⟩, ⟨hd1, hd2⟩⟩
    exact ⟨⟨by linarith, ha2⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

private lemma integral_fCore :
    ∫ p : ℝ × (ℝ × (ℝ × ℝ)), fCore p.1 p.2.1 p.2.2.1 p.2.2.2 = 1 / 48 := by
  have hint := fCore_integrable
  rw [Measure.volume_eq_prod] at hint ⊢
  rw [MeasureTheory.integral_prod _ hint]
  have h1 : ∀ a, ∫ q : ℝ × (ℝ × ℝ), fCore a q.1 q.2.1 q.2.2 =
      if a ∈ Set.Ioc (0 : ℝ) (1 / 2) then a ^ 2 / 8 + 1 / 32 else 0 := by
    intro a
    by_cases ha : a ∈ Set.Ioc (0 : ℝ) (1 / 2)
    · simp only [if_pos ha]
      let g : ℝ × (ℝ × ℝ) → ℝ := fun q => fCore a q.1 q.2.1 q.2.2
      have hgi : Integrable g volume := by
        let S3 : Set (ℝ × (ℝ × ℝ)) := Set.Ioc 0 (1 / 2) ×ˢ (Set.Ioc 0 (1 / 2) ×ˢ Set.Ioc 0 (1 / 2))
        have hS3m : MeasurableSet S3 := measurableSet_Ioc.prod (measurableSet_Ioc.prod measurableSet_Ioc)
        have hEq3 : g = S3.indicator (fun q => a ^ 2 + q.1 ^ 2 + q.2.1 ^ 2 + q.2.2 ^ 2) := by
          ext ⟨b, c, d⟩; simp only [g, fCore, ha, true_and, S3, Set.indicator, Set.mem_prod]
        rw [hEq3, integrable_indicator_iff hS3m]
        exact (by fun_prop : Continuous _).continuousOn.integrableOn_compact
          (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)) |>.mono_set
          (Set.prod_mono Set.Ioc_subset_Icc_self (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self))
      change ∫ q, g q = _
      rw [Measure.volume_eq_prod] at hgi ⊢
      rw [MeasureTheory.integral_prod _ hgi]
      have h2 : ∀ b, ∫ r : ℝ × ℝ, g (b, r) =
          if b ∈ Set.Ioc (0 : ℝ) (1 / 2) then (a ^ 2 + b ^ 2) / 4 + 1 / 24 else 0 := by
        intro b
        by_cases hb : b ∈ Set.Ioc (0 : ℝ) (1 / 2)
        · simp only [if_pos hb]
          have hri : Integrable (fun r : ℝ × ℝ => g (b, r)) volume := by
            let S2 : Set (ℝ × ℝ) := Set.Ioc 0 (1 / 2) ×ˢ Set.Ioc 0 (1 / 2)
            have hEq2 : (fun r : ℝ × ℝ => g (b, r)) = S2.indicator (fun r => a ^ 2 + b ^ 2 + r.1 ^ 2 + r.2 ^ 2) := by
              ext ⟨c, d⟩; simp only [g, fCore, ha, hb, true_and, S2, Set.indicator, Set.mem_prod]
            rw [hEq2, integrable_indicator_iff (measurableSet_Ioc.prod measurableSet_Ioc)]
            exact (by fun_prop : Continuous _).continuousOn.integrableOn_compact
              (isCompact_Icc.prod isCompact_Icc) |>.mono_set
              (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self)
          rw [Measure.volume_eq_prod] at hri ⊢
          rw [MeasureTheory.integral_prod _ hri]
          have h3 : ∀ c, ∫ d : ℝ, g (b, c, d) =
              if c ∈ Set.Ioc (0 : ℝ) (1 / 2) then (a ^ 2 + b ^ 2 + c ^ 2) / 2 + 1 / 24 else 0 := by
            intro c
            by_cases hc : c ∈ Set.Ioc (0 : ℝ) (1 / 2)
            · simp only [if_pos hc]
              have hEq1 : (fun d : ℝ => g (b, c, d)) =
                  (Set.Ioc (0 : ℝ) (1 / 2)).indicator (fun d => (a ^ 2 + b ^ 2 + c ^ 2) + d ^ 2) := by
                ext d; simp only [g, fCore, ha, hb, hc, true_and, Set.indicator]
              rw [hEq1, MeasureTheory.integral_indicator measurableSet_Ioc,
                  ← intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1 / 2),
                  intervalIntegral_const_add_sq (1 / 2) (by norm_num)]
              ring
            · simp only [g, fCore, hc, and_false, false_and, ite_false, integral_zero]
          simp_rw [h3]
          have hEqC : (fun c : ℝ => if c ∈ Set.Ioc (0 : ℝ) (1 / 2) then (a ^ 2 + b ^ 2 + c ^ 2) / 2 + 1 / 24 else 0) =
              (Set.Ioc (0 : ℝ) (1 / 2)).indicator (fun c => (1 / 2 : ℝ) * ((a ^ 2 + b ^ 2 + 1 / 12) + c ^ 2)) := by
            ext c; simp only [Set.indicator]; split_ifs <;> ring
          rw [hEqC, MeasureTheory.integral_indicator measurableSet_Ioc,
              ← intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1 / 2),
              intervalIntegral.integral_const_mul,
              intervalIntegral_const_add_sq (1 / 2) (by norm_num)]
          ring
        · simp only [g, fCore, hb, and_false, false_and, ite_false, integral_zero]
      simp_rw [h2]
      have hEqB : (fun b : ℝ => if b ∈ Set.Ioc (0 : ℝ) (1 / 2) then (a ^ 2 + b ^ 2) / 4 + 1 / 24 else 0) =
          (Set.Ioc (0 : ℝ) (1 / 2)).indicator (fun b => (1 / 4 : ℝ) * ((a ^ 2 + 1 / 6) + b ^ 2)) := by
        ext b; simp only [Set.indicator]; split_ifs <;> ring
      rw [hEqB, MeasureTheory.integral_indicator measurableSet_Ioc,
          ← intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1 / 2),
          intervalIntegral.integral_const_mul,
          intervalIntegral_const_add_sq (1 / 2) (by norm_num)]
      ring
    · simp only [fCore, ha, false_and, ite_false, integral_zero]
  simp_rw [h1]
  have hEqA : (fun a : ℝ => if a ∈ Set.Ioc (0 : ℝ) (1 / 2) then a ^ 2 / 8 + 1 / 32 else 0) =
      (Set.Ioc (0 : ℝ) (1 / 2)).indicator (fun a => (1 / 8 : ℝ) * ((1 / 4 : ℝ) + a ^ 2)) := by
    ext a; simp only [Set.indicator]; split_ifs <;> ring
  rw [hEqA, MeasureTheory.integral_indicator measurableSet_Ioc,
      ← intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1 / 2),
      intervalIntegral.integral_const_mul,
      intervalIntegral_const_add_sq (1 / 2) (by norm_num)]
  norm_num

private lemma integral_fCap0 :
    ∫ p : ℝ × (ℝ × (ℝ × ℝ)), fCap0 p.1 p.2.1 p.2.2.1 p.2.2.2 = 1 / 120 := by
  have hint := fCap0_integrable
  rw [Measure.volume_eq_prod] at hint ⊢
  rw [MeasureTheory.integral_prod _ hint]
  have h1 : ∀ a, ∫ q : ℝ × (ℝ × ℝ), fCap0 a q.1 q.2.1 q.2.2 =
      if a ∈ Set.Ioc (1 / 2 : ℝ) 1 then a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5 else 0 := by
    intro a
    by_cases ha : a ∈ Set.Ioc (1 / 2 : ℝ) 1
    · simp only [if_pos ha]
      have hu : 0 ≤ 1 - a := by linarith [ha.2]
      let g : ℝ × (ℝ × ℝ) → ℝ := fun q => fCap0 a q.1 q.2.1 q.2.2
      have hgi : Integrable g volume := by
        let S3 : Set (ℝ × (ℝ × ℝ)) := Set.Ioc 0 (1 - a) ×ˢ (Set.Ioc 0 (1 - a) ×ˢ Set.Ioc 0 (1 - a))
        have hS3m : MeasurableSet S3 := measurableSet_Ioc.prod (measurableSet_Ioc.prod measurableSet_Ioc)
        have hEq3 : g = S3.indicator (fun q => a ^ 2 + q.1 ^ 2 + q.2.1 ^ 2 + q.2.2 ^ 2) := by
          ext ⟨b, c, d⟩; simp only [g, fCap0, ha, true_and, S3, Set.indicator, Set.mem_prod]
        rw [hEq3, integrable_indicator_iff hS3m]
        exact (by fun_prop : Continuous _).continuousOn.integrableOn_compact
          (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)) |>.mono_set
          (Set.prod_mono Set.Ioc_subset_Icc_self (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self))
      change ∫ q, g q = _
      rw [Measure.volume_eq_prod] at hgi ⊢
      rw [MeasureTheory.integral_prod _ hgi]
      have h2 : ∀ b, ∫ r : ℝ × ℝ, g (b, r) =
          if b ∈ Set.Ioc (0 : ℝ) (1 - a) then (a ^ 2 + b ^ 2) * (1 - a) ^ 2 + 2 / 3 * (1 - a) ^ 4 else 0 := by
        intro b
        by_cases hb : b ∈ Set.Ioc (0 : ℝ) (1 - a)
        · simp only [if_pos hb]
          have hri : Integrable (fun r : ℝ × ℝ => g (b, r)) volume := by
            let S2 : Set (ℝ × ℝ) := Set.Ioc 0 (1 - a) ×ˢ Set.Ioc 0 (1 - a)
            have hEq2 : (fun r : ℝ × ℝ => g (b, r)) = S2.indicator (fun r => a ^ 2 + b ^ 2 + r.1 ^ 2 + r.2 ^ 2) := by
              ext ⟨c, d⟩; simp only [g, fCap0, ha, hb, true_and, S2, Set.indicator, Set.mem_prod]
            rw [hEq2, integrable_indicator_iff (measurableSet_Ioc.prod measurableSet_Ioc)]
            exact (by fun_prop : Continuous _).continuousOn.integrableOn_compact
              (isCompact_Icc.prod isCompact_Icc) |>.mono_set
              (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self)
          rw [Measure.volume_eq_prod] at hri ⊢
          rw [MeasureTheory.integral_prod _ hri]
          have h3 : ∀ c, ∫ d : ℝ, g (b, c, d) =
              if c ∈ Set.Ioc (0 : ℝ) (1 - a) then (a ^ 2 + b ^ 2 + c ^ 2) * (1 - a) + (1 - a) ^ 3 / 3 else 0 := by
            intro c
            by_cases hc : c ∈ Set.Ioc (0 : ℝ) (1 - a)
            · simp only [if_pos hc]
              have hEq1 : (fun d : ℝ => g (b, c, d)) =
                  (Set.Ioc (0 : ℝ) (1 - a)).indicator (fun d => (a ^ 2 + b ^ 2 + c ^ 2) + d ^ 2) := by
                ext d; simp only [g, fCap0, ha, hb, hc, true_and, Set.indicator]
              rw [hEq1, MeasureTheory.integral_indicator measurableSet_Ioc,
                  ← intervalIntegral.integral_of_le hu,
                  intervalIntegral_const_add_sq (1 - a) hu]
            · simp only [if_neg hc, g, fCap0, hc, and_false, false_and, if_false, integral_zero]
          simp_rw [h3]
          have hEqC : (fun c : ℝ => if c ∈ Set.Ioc (0 : ℝ) (1 - a) then (a ^ 2 + b ^ 2 + c ^ 2) * (1 - a) + (1 - a) ^ 3 / 3 else 0) =
              (Set.Ioc (0 : ℝ) (1 - a)).indicator (fun c => (1 - a) * ((a ^ 2 + b ^ 2 + (1 - a) ^ 2 / 3) + c ^ 2)) := by
            ext c; simp only [Set.indicator]; split_ifs <;> ring
          rw [hEqC, MeasureTheory.integral_indicator measurableSet_Ioc,
              ← intervalIntegral.integral_of_le hu,
              intervalIntegral.integral_const_mul,
              intervalIntegral_const_add_sq (1 - a) hu]
          ring
        · simp only [if_neg hb, g, fCap0, hb, and_false, false_and, if_false, integral_zero]
      simp_rw [h2]
      have hEqB : (fun b : ℝ => if b ∈ Set.Ioc (0 : ℝ) (1 - a) then (a ^ 2 + b ^ 2) * (1 - a) ^ 2 + 2 / 3 * (1 - a) ^ 4 else 0) =
          (Set.Ioc (0 : ℝ) (1 - a)).indicator (fun b => (1 - a) ^ 2 * ((a ^ 2 + 2 / 3 * (1 - a) ^ 2) + b ^ 2)) := by
        ext b; simp only [Set.indicator]; split_ifs <;> ring
      rw [hEqB, MeasureTheory.integral_indicator measurableSet_Ioc,
          ← intervalIntegral.integral_of_le hu,
          intervalIntegral.integral_const_mul,
          intervalIntegral_const_add_sq (1 - a) hu]
      ring
    · simp only [if_neg ha, fCap0, ha, false_and, if_false, integral_zero]
  simp_rw [h1]
  have hEqA : (fun a : ℝ => if a ∈ Set.Ioc (1 / 2 : ℝ) 1 then a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5 else 0) =
      (Set.Ioc (1 / 2 : ℝ) 1).indicator (fun a => a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5) := by
    ext a; simp [Set.indicator]
  rw [hEqA, MeasureTheory.integral_indicator measurableSet_Ioc,
      ← intervalIntegral.integral_of_le (by norm_num : (1 / 2 : ℝ) ≤ 1)]
  exact cap_integral_val

private def swap01Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.prodAssoc.symm).trans <|
    ((MeasurableEquiv.prodComm).prodCongr (MeasurableEquiv.refl (ℝ × ℝ))).trans
      MeasurableEquiv.prodAssoc

private lemma swap01_preserving : MeasurePreserving swap01Equiv volume volume :=
  ((MeasureTheory.measurePreserving_prodAssoc volume volume volume).symm).trans <|
    ((Measure.measurePreserving_swap).prod (MeasurePreserving.id _)).trans
      (MeasureTheory.measurePreserving_prodAssoc volume volume volume)

private def swap12Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.refl ℝ).prodCongr <|
    (MeasurableEquiv.prodAssoc.symm).trans <|
      ((MeasurableEquiv.prodComm).prodCongr (MeasurableEquiv.refl ℝ)).trans
        MeasurableEquiv.prodAssoc

private lemma swap12_preserving : MeasurePreserving swap12Equiv volume volume :=
  (MeasurePreserving.id volume).prod <|
    ((MeasureTheory.measurePreserving_prodAssoc volume volume volume).symm).trans <|
      ((Measure.measurePreserving_swap).prod (MeasurePreserving.id _)).trans
        (MeasureTheory.measurePreserving_prodAssoc volume volume volume)

private def swap23Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.refl ℝ).prodCongr ((MeasurableEquiv.refl ℝ).prodCongr MeasurableEquiv.prodComm)

private lemma swap23_preserving : MeasurePreserving swap23Equiv volume volume :=
  (MeasurePreserving.id volume).prod ((MeasurePreserving.id volume).prod Measure.measurePreserving_swap)

private def perm20Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  swap12Equiv.trans swap01Equiv

private def perm30Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  swap23Equiv.trans perm20Equiv

private lemma integral_fPos :
    ∫ p : ℝ × (ℝ × (ℝ × ℝ)), fPos p.1 p.2.1 p.2.2.1 p.2.2.2 = 13 / 240 := by
  have h10 : MeasurePreserving swap01Equiv volume volume := swap01_preserving
  have h20 : MeasurePreserving perm20Equiv volume volume := swap01_preserving.comp swap12_preserving
  have h30 : MeasurePreserving perm30Equiv volume volume := h20.comp swap23_preserving
  let gCap : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => fCap0 p.1 p.2.1 p.2.2.1 p.2.2.2
  have hi0 : Integrable gCap volume := fCap0_integrable
  have hi1 : Integrable (fun p => gCap (swap01Equiv p)) volume :=
    (h10.integrable_comp_emb swap01Equiv.measurableEmbedding).mpr hi0
  have hi2 : Integrable (fun p => gCap (perm20Equiv p)) volume :=
    (h20.integrable_comp_emb perm20Equiv.measurableEmbedding).mpr hi0
  have hi3 : Integrable (fun p => gCap (perm30Equiv p)) volume :=
    (h30.integrable_comp_emb perm30Equiv.measurableEmbedding).mpr hi0
  have hI1 : ∫ p, gCap (swap01Equiv p) = 1 / 120 := by
    rw [h10.integral_comp swap01Equiv.measurableEmbedding gCap, integral_fCap0]
  have hI2 : ∫ p, gCap (perm20Equiv p) = 1 / 120 := by
    rw [h20.integral_comp perm20Equiv.measurableEmbedding gCap, integral_fCap0]
  have hI3 : ∫ p, gCap (perm30Equiv p) = 1 / 120 := by
    rw [h30.integral_comp perm30Equiv.measurableEmbedding gCap, integral_fCap0]
  have hdecomp : (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fPos p.1 p.2.1 p.2.2.1 p.2.2.2) =
      (fun p => fCore p.1 p.2.1 p.2.2.1 p.2.2.2 + gCap p +
        gCap (swap01Equiv p) + gCap (perm20Equiv p) + gCap (perm30Equiv p)) := by
    ext ⟨a, b, c, d⟩; exact fPos_eq_decomp a b c d
  let gCore : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => fCore p.1 p.2.1 p.2.2.1 p.2.2.2
  have h12 : Integrable (fun p => gCore p + gCap p) volume := fCore_integrable.add hi0
  have h123 : Integrable (fun p => (gCore p + gCap p) + gCap (swap01Equiv p)) volume := h12.add hi1
  have h1234 : Integrable (fun p => ((gCore p + gCap p) + gCap (swap01Equiv p)) + gCap (perm20Equiv p)) volume :=
    h123.add hi2
  rw [hdecomp]
  change ∫ p, (((gCore p + gCap p) + gCap (swap01Equiv p)) + gCap (perm20Equiv p)) + gCap (perm30Equiv p) = _
  rw [integral_add h1234 hi3, integral_add h123 hi2, integral_add h12 hi1, integral_add fCore_integrable hi0]
  rw [show ∫ p, gCore p = 1 / 48 from integral_fCore,
      show ∫ p, gCap p = 1 / 120 from integral_fCap0, hI1, hI2, hI3]
  norm_num

private noncomputable def fFull (a b c d : ℝ) : ℝ :=
  open Classical in
  if P24Pred a b c d then a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 else 0

private def negEquiv : ℝ ≃ᵐ ℝ :=
  MeasurableEquiv.neg ℝ

private def flip0Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  negEquiv.prodCongr (MeasurableEquiv.refl _)

private def flip1Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.refl _).prodCongr (negEquiv.prodCongr (MeasurableEquiv.refl _))

private def flip2Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.refl _).prodCongr ((MeasurableEquiv.refl _).prodCongr (negEquiv.prodCongr (MeasurableEquiv.refl _)))

private def flip3Equiv : (ℝ × (ℝ × (ℝ × ℝ))) ≃ᵐ (ℝ × (ℝ × (ℝ × ℝ))) :=
  (MeasurableEquiv.refl _).prodCongr ((MeasurableEquiv.refl _).prodCongr ((MeasurableEquiv.refl _).prodCongr negEquiv))

private lemma integral_fFull :
    ∫ p : ℝ × (ℝ × (ℝ × ℝ)), fFull p.1 p.2.1 p.2.2.1 p.2.2.2 = 13 / 15 := by
  have hneg : MeasurePreserving negEquiv volume volume := Measure.measurePreserving_neg volume
  have hf0 : MeasurePreserving flip0Equiv volume volume := hneg.prod (MeasurePreserving.id _)
  have hf1 : MeasurePreserving flip1Equiv volume volume := (MeasurePreserving.id _).prod (hneg.prod (MeasurePreserving.id _))
  have hf2 : MeasurePreserving flip2Equiv volume volume := (MeasurePreserving.id _).prod ((MeasurePreserving.id _).prod (hneg.prod (MeasurePreserving.id _)))
  have hf3 : MeasurePreserving flip3Equiv volume volume := (MeasurePreserving.id _).prod ((MeasurePreserving.id _).prod ((MeasurePreserving.id _).prod hneg))
  let gPos : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => fPos p.1 p.2.1 p.2.2.1 p.2.2.2
  have hiPos : Integrable gPos volume := by
    let gCap : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => fCap0 p.1 p.2.1 p.2.2.1 p.2.2.2
    have h10 : MeasurePreserving swap01Equiv volume volume := swap01_preserving
    have h20 : MeasurePreserving perm20Equiv volume volume := swap01_preserving.comp swap12_preserving
    have h30 : MeasurePreserving perm30Equiv volume volume := h20.comp swap23_preserving
    have hdecomp : gPos = (fun p => fCore p.1 p.2.1 p.2.2.1 p.2.2.2 + gCap p +
        gCap (swap01Equiv p) + gCap (perm20Equiv p) + gCap (perm30Equiv p)) := by
      ext ⟨a, b, c, d⟩; exact fPos_eq_decomp a b c d
    rw [hdecomp]
    exact (((fCore_integrable.add fCap0_integrable).add
        ((h10.integrable_comp_emb swap01Equiv.measurableEmbedding).mpr fCap0_integrable)).add
        ((h20.integrable_comp_emb perm20Equiv.measurableEmbedding).mpr fCap0_integrable)).add
        ((h30.integrable_comp_emb perm30Equiv.measurableEmbedding).mpr fCap0_integrable)
  let g1 : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => gPos p + gPos (flip3Equiv p)
  let g2 : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => g1 p + g1 (flip2Equiv p)
  let g3 : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => g2 p + g2 (flip1Equiv p)
  let g4 : ℝ × (ℝ × (ℝ × ℝ)) → ℝ := fun p => g3 p + g3 (flip0Equiv p)
  have hi1 : Integrable g1 volume :=
    hiPos.add ((hf3.integrable_comp_emb flip3Equiv.measurableEmbedding).mpr hiPos)
  have hi2 : Integrable g2 volume :=
    hi1.add ((hf2.integrable_comp_emb flip2Equiv.measurableEmbedding).mpr hi1)
  have hi3 : Integrable g3 volume :=
    hi2.add ((hf1.integrable_comp_emb flip1Equiv.measurableEmbedding).mpr hi2)
  have hI1 : ∫ p, g1 p = 2 * (13 / 240) := by
    change ∫ p, gPos p + (gPos ∘ flip3Equiv) p = _
    rw [integral_add hiPos ((hf3.integrable_comp_emb flip3Equiv.measurableEmbedding).mpr hiPos)]
    change (∫ p, gPos p) + (∫ p, gPos (flip3Equiv p)) = _
    rw [hf3.integral_comp flip3Equiv.measurableEmbedding gPos, integral_fPos]; ring
  have hI2 : ∫ p, g2 p = 4 * (13 / 240) := by
    change ∫ p, g1 p + (g1 ∘ flip2Equiv) p = _
    rw [integral_add hi1 ((hf2.integrable_comp_emb flip2Equiv.measurableEmbedding).mpr hi1)]
    change (∫ p, g1 p) + (∫ p, g1 (flip2Equiv p)) = _
    rw [hf2.integral_comp flip2Equiv.measurableEmbedding g1, hI1]; ring
  have hI3 : ∫ p, g3 p = 8 * (13 / 240) := by
    change ∫ p, g2 p + (g2 ∘ flip1Equiv) p = _
    rw [integral_add hi2 ((hf1.integrable_comp_emb flip1Equiv.measurableEmbedding).mpr hi2)]
    change (∫ p, g2 p) + (∫ p, g2 (flip1Equiv p)) = _
    rw [hf1.integral_comp flip1Equiv.measurableEmbedding g2, hI2]; ring
  have hI4 : ∫ p, g4 p = 13 / 15 := by
    change ∫ p, g3 p + (g3 ∘ flip0Equiv) p = _
    rw [integral_add hi3 ((hf0.integrable_comp_emb flip0Equiv.measurableEmbedding).mpr hi3)]
    change (∫ p, g3 p) + (∫ p, g3 (flip0Equiv p)) = _
    rw [hf0.integral_comp flip0Equiv.measurableEmbedding g3, hI3]; norm_num
  have hae : (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fFull p.1 p.2.1 p.2.2.1 p.2.2.2) =ᵐ[volume] g4 := by
    have hnz : ∀ᵐ p : ℝ × (ℝ × (ℝ × ℝ)) ∂volume,
        p.1 ≠ 0 ∧ p.2.1 ≠ 0 ∧ p.2.2.1 ≠ 0 ∧ p.2.2.2 ≠ 0 := by
      have h0 : ∀ᵐ x : ℝ ∂volume, x ≠ 0 := by rw [ae_iff]; simp
      have h0' : ∀ᵐ p : ℝ × (ℝ × (ℝ × ℝ)) ∂volume, p.1 ≠ 0 :=
        QuasiMeasurePreserving.ae Measure.quasiMeasurePreserving_fst h0
      have h1' : ∀ᵐ p : ℝ × (ℝ × (ℝ × ℝ)) ∂volume, p.2.1 ≠ 0 :=
        QuasiMeasurePreserving.ae (Measure.quasiMeasurePreserving_fst.comp Measure.quasiMeasurePreserving_snd) h0
      have h2' : ∀ᵐ p : ℝ × (ℝ × (ℝ × ℝ)) ∂volume, p.2.2.1 ≠ 0 :=
        QuasiMeasurePreserving.ae (Measure.quasiMeasurePreserving_fst.comp (Measure.quasiMeasurePreserving_snd.comp Measure.quasiMeasurePreserving_snd)) h0
      have h3' : ∀ᵐ p : ℝ × (ℝ × (ℝ × ℝ)) ∂volume, p.2.2.2 ≠ 0 :=
        QuasiMeasurePreserving.ae (Measure.quasiMeasurePreserving_snd.comp (Measure.quasiMeasurePreserving_snd.comp Measure.quasiMeasurePreserving_snd)) h0
      filter_upwards [h0', h1', h2', h3'] with p ha hb hc hd using ⟨ha, hb, hc, hd⟩
    filter_upwards [hnz] with ⟨a, b, c, d⟩ ⟨ha, hb, hc, hd⟩
    have hstep : ∀ (x y z w : ℝ), x ≠ 0 → y ≠ 0 → z ≠ 0 → w ≠ 0 →
        fFull x y z w =
          (((fPos x y z w + fPos x y z (-w)) + (fPos x y (-z) w + fPos x y (-z) (-w))) +
           ((fPos x (-y) z w + fPos x (-y) z (-w)) + (fPos x (-y) (-z) w + fPos x (-y) (-z) (-w)))) +
          (((fPos (-x) y z w + fPos (-x) y z (-w)) + (fPos (-x) y (-z) w + fPos (-x) y (-z) (-w))) +
           ((fPos (-x) (-y) z w + fPos (-x) (-y) z (-w)) + (fPos (-x) (-y) (-z) w + fPos (-x) (-y) (-z) (-w)))) := by
      intro x y z w hx hy hz hw
      have habs_step : ∀ (F : ℝ → ℝ), (∀ t, t ≤ 0 → F t = 0) → ∀ t, t ≠ 0 → F t + F (-t) = F |t| := by
        intro F hF t ht
        rcases lt_or_gt_of_ne ht with h | h
        · rw [hF t (le_of_lt h), zero_add, abs_of_neg h]
        · rw [hF (-t) (by linarith), add_zero, abs_of_pos h]
      have hzero4 : ∀ u v r t, t ≤ 0 → fPos u v r t = 0 := fun u v r t h => by
        unfold fPos; rw [if_neg]; rintro ⟨_, _, _, ⟨ht, _⟩, _⟩; linarith
      have hzero3 : ∀ u v r t, r ≤ 0 → fPos u v r t = 0 := fun u v r t h => by
        unfold fPos; rw [if_neg]; rintro ⟨_, _, ⟨hr, _⟩, _⟩; linarith
      have hzero2 : ∀ u v r t, v ≤ 0 → fPos u v r t = 0 := fun u v r t h => by
        unfold fPos; rw [if_neg]; rintro ⟨_, ⟨hv, _⟩, _⟩; linarith
      have hzero1 : ∀ u v r t, u ≤ 0 → fPos u v r t = 0 := fun u v r t h => by
        unfold fPos; rw [if_neg]; rintro ⟨⟨hu, _⟩, _⟩; linarith
      have hw_s : ∀ u v r, fPos u v r w + fPos u v r (-w) = fPos u v r |w| :=
        fun u v r => habs_step (fPos u v r) (hzero4 u v r) w hw
      have hz_s : ∀ u v, fPos u v z |w| + fPos u v (-z) |w| = fPos u v |z| |w| :=
        fun u v => habs_step (fun r => fPos u v r |w|) (fun r hr => hzero3 u v r |w| hr) z hz
      have hy_s : ∀ u, fPos u y |z| |w| + fPos u (-y) |z| |w| = fPos u |y| |z| |w| :=
        fun u => habs_step (fun v => fPos u v |z| |w|) (fun v hv => hzero2 u v |z| |w| hv) y hy
      have hx_s : fPos x |y| |z| |w| + fPos (-x) |y| |z| |w| = fPos |x| |y| |z| |w| :=
        habs_step (fun u => fPos u |y| |z| |w|) (fun u hu => hzero1 u |y| |z| |w| hu) x hx
      rw [hw_s, hw_s, hw_s, hw_s, hw_s, hw_s, hw_s, hw_s,
          hz_s, hz_s, hz_s, hz_s, hy_s, hy_s, hx_s]
      have hx' : 0 < |x| := abs_pos.mpr hx
      have hy' : 0 < |y| := abs_pos.mpr hy
      have hz' : 0 < |z| := abs_pos.mpr hz
      have hw' : 0 < |w| := abs_pos.mpr hw
      unfold fFull fPos P24Pred
      simp only [Set.mem_Ioc, sq_abs]
      congr 1; apply propext
      constructor
      · rintro ⟨h1, h2, h3, h4, h5, h6⟩
        exact ⟨⟨hx', by linarith⟩, ⟨hy', by linarith⟩, ⟨hz', by linarith⟩, ⟨hw', by linarith⟩,
          h1, h2, h3, h4, h5, h6⟩
      · rintro ⟨_, _, _, _, h1, h2, h3, h4, h5, h6⟩
        exact ⟨h1, h2, h3, h4, h5, h6⟩
    have hf0_ap : ∀ u v r t, flip0Equiv (u, v, r, t) = (-u, v, r, t) := fun _ _ _ _ => rfl
    have hf1_ap : ∀ u v r t, flip1Equiv (u, v, r, t) = (u, -v, r, t) := fun _ _ _ _ => rfl
    have hf2_ap : ∀ u v r t, flip2Equiv (u, v, r, t) = (u, v, -r, t) := fun _ _ _ _ => rfl
    have hf3_ap : ∀ u v r t, flip3Equiv (u, v, r, t) = (u, v, r, -t) := fun _ _ _ _ => rfl
    change fFull a b c d = g4 (a, b, c, d)
    simp only [g4, g3, g2, g1, gPos, hf0_ap, hf1_ap, hf2_ap, hf3_ap]
    exact hstep a b c d ha hb hc hd
  rw [MeasureTheory.integral_congr_ae hae, hI4]

theorem d4_nsm_exact :
    latticeNSM 4 D4Basis = G_D4 := by
  unfold latticeNSM G_D4
  have hcov : latticeCovolume D4Basis = 2 := d4_lattice_characterization.1
  have hint_eq : (∫ x in voronoiCell D4Basis, ‖x‖ ^ 2) = 13 / 15 := by
    have hcell := d4_voronoi_cell_eq
    have hPmeas : MeasurableSet (voronoiCell D4Basis) := by
      rw [hcell]
      have hpair : ∀ i j : Fin 4, MeasurableSet { x : EuclideanSpace ℝ (Fin 4) | |x i| + |x j| ≤ 1 } :=
        fun i j => measurableSet_le
          (((continuous_abs.comp (EuclideanSpace.proj i).continuous).add
            (continuous_abs.comp (EuclideanSpace.proj j).continuous)).measurable)
          measurable_const
      exact (hpair 0 1).inter ((hpair 0 2).inter ((hpair 0 3).inter
        ((hpair 1 2).inter ((hpair 1 3).inter (hpair 2 3)))))
    rw [← MeasureTheory.integral_indicator hPmeas]
    let eFull : EuclideanSpace ℝ (Fin 4) ≃ᵐ ℝ × (ℝ × (ℝ × ℝ)) :=
      (MeasurableEquiv.toLp 2 (Fin 4 → ℝ)).symm.trans e4
    have hcomp : MeasurePreserving eFull volume volume :=
      volume_preserving_e4.comp (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp (Fin 4))
    have hfun : (voronoiCell D4Basis).indicator (fun x : EuclideanSpace ℝ (Fin 4) => ‖x‖ ^ 2) =
        fun x => fFull (eFull x).1 (eFull x).2.1 (eFull x).2.2.1 (eFull x).2.2.2 := by
      ext x
      have he : eFull x = (x 0, (x 1, (x 2, x 3))) := rfl
      rw [he, hcell]
      simp only [Set.indicator, Set.mem_ofPred_eq, fFull]
      split_ifs with h
      · rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_four]
        simp [Real.norm_eq_abs, sq_abs]
      · rfl
    rw [hfun,
        hcomp.integral_comp eFull.measurableEmbedding
          (fun p : ℝ × (ℝ × (ℝ × ℝ)) => fFull p.1 p.2.1 p.2.2.1 p.2.2.2),
        integral_fFull]
  rw [hint_eq, hcov]
  have hexp : (1 : ℝ) + (2 : ℝ) / (4 : ℝ) = 1 + (1 / 2 : ℝ) := by norm_num
  have h2pow : (2 : ℝ) ^ (1 + (2 : ℝ) / (4 : ℝ)) = 2 * Real.sqrt 2 := by
    rw [hexp, Real.rpow_add (by norm_num : (0 : ℝ) < 2), Real.rpow_one, ← Real.sqrt_eq_rpow]
  rw [Nat.cast_ofNat, h2pow]
  have hsq2 : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  field_simp [hsq2]
  ring
