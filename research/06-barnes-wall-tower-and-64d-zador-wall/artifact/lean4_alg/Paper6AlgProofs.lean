/-
  Paper6AlgProofs.lean
  ====================
  Pure-kernel Lean 4.36 machine-checked proofs for all 14 frozen theorems in
  `Paper6AlgSpec.lean` (Paper #6 64D Algebraic Core).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper6AlgDefs

open scoped BigOperators Matrix

/-! ### Private Matrix & Sign Helpers -/

private lemma paritySign_sq (b : Bool) : (paritySign b) ^ 2 = 1 := by
  cases b <;> norm_num [paritySign]

private lemma cliffC1_sq (q : Fin 16) : (cliffC1 q) ^ 2 = 1 := paritySign_sq _
private lemma cliffC2_sq (q : Fin 16) : (cliffC2 q) ^ 2 = 1 := paritySign_sq _
private lemma cliffC3_sq (q : Fin 16) : (cliffC3 q) ^ 2 = 1 := paritySign_sq _

private lemma p6_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Group 1: Clifford Cl_{3,0} Generators, S_q, Matrix Exponential & Unimodularity -/

theorem clifford_A_symmetric_traceless_anticommute :
    cliffA1ᵀ = cliffA1 ∧ cliffA2ᵀ = cliffA2 ∧ cliffA3ᵀ = cliffA3 ∧
    Matrix.trace cliffA1 = 0 ∧ Matrix.trace cliffA2 = 0 ∧ Matrix.trace cliffA3 = 0 ∧
    cliffA1 * cliffA1 = 1 ∧ cliffA2 * cliffA2 = 1 ∧ cliffA3 * cliffA3 = 1 ∧
    cliffA1 * cliffA2 + cliffA2 * cliffA1 = 0 ∧
    cliffA1 * cliffA3 + cliffA3 * cliffA1 = 0 ∧
    cliffA2 * cliffA3 + cliffA3 * cliffA2 = 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> norm_num [cliffA1]
  · ext i j; fin_cases i <;> fin_cases j <;> norm_num [cliffA2]
  · ext i j; fin_cases i <;> fin_cases j <;> norm_num [cliffA3]
  · norm_num [Matrix.trace, Matrix.diag, cliffA1, Fin.sum_univ_four]
  · norm_num [Matrix.trace, Matrix.diag, cliffA2, Fin.sum_univ_four]
  · norm_num [Matrix.trace, Matrix.diag, cliffA3, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA1, Matrix.mul_apply, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA2, Matrix.mul_apply, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA3, Matrix.mul_apply, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA1, cliffA2, Matrix.mul_apply, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA1, cliffA3, Matrix.mul_apply, Fin.sum_univ_four]
  · ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [cliffA2, cliffA3, Matrix.mul_apply, Fin.sum_univ_four]

private lemma cliff_lincomb_sq (c1 c2 c3 : ℝ)
    (h1 : c1 ^ 2 = 1) (h2 : c2 ^ 2 = 1) (h3 : c3 ^ 2 = 1) :
    let S := (Real.sqrt 3)⁻¹ • (c1 • cliffA1 + c2 • cliffA2 + c3 • cliffA3)
    S * S = 1 := by
  dsimp only
  have hA := clifford_A_symmetric_traceless_anticommute
  have hsq1 : cliffA1 * cliffA1 = 1 := hA.2.2.2.2.2.2.1
  have hsq2 : cliffA2 * cliffA2 = 1 := hA.2.2.2.2.2.2.2.1
  have hsq3 : cliffA3 * cliffA3 = 1 := hA.2.2.2.2.2.2.2.2.1
  have h21 : cliffA2 * cliffA1 = -(cliffA1 * cliffA2) :=
    eq_neg_of_add_eq_zero_right hA.2.2.2.2.2.2.2.2.2.1
  have h31 : cliffA3 * cliffA1 = -(cliffA1 * cliffA3) :=
    eq_neg_of_add_eq_zero_right hA.2.2.2.2.2.2.2.2.2.2.1
  have h32 : cliffA3 * cliffA2 = -(cliffA2 * cliffA3) :=
    eq_neg_of_add_eq_zero_right hA.2.2.2.2.2.2.2.2.2.2.2
  have h3sq : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hne3 : Real.sqrt 3 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
  have hc1 : c1 * c1 = 1 := by nlinarith [h1]
  have hc2 : c2 * c2 = 1 := by nlinarith [h2]
  have hc3 : c3 * c3 = 1 := by nlinarith [h3]
  have hMM : (c1 • cliffA1 + c2 • cliffA2 + c3 • cliffA3) *
      (c1 • cliffA1 + c2 • cliffA2 + c3 • cliffA3) =
      (3 : ℝ) • (1 : Matrix (Fin 4) (Fin 4) ℝ) := by
    simp only [add_mul, mul_add, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      hsq1, hsq2, hsq3, h21, h31, h32, smul_neg, hc1, hc2, hc3, one_smul]
    rw [mul_comm c2 c1, mul_comm c3 c1, mul_comm c3 c2]
    have h3eq : (3 : ℝ) • (1 : Matrix (Fin 4) (Fin 4) ℝ) = 1 + 1 + 1 := by
      have : (3 : ℝ) = 1 + 1 + 1 := by norm_num
      rw [this, add_smul, add_smul, one_smul]
    rw [h3eq]
    abel
  rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hMM, smul_smul]
  have hcoeff : (Real.sqrt 3)⁻¹ * (Real.sqrt 3)⁻¹ * 3 = 1 := by
    field_simp [hne3]; nlinarith [h3sq]
  rw [hcoeff, one_smul]

theorem clifford_Sq_involution_traceless_symm (q : Fin 16) :
    (cliffSq q)ᵀ = cliffSq q ∧
    Matrix.trace (cliffSq q) = 0 ∧
    cliffSq q * cliffSq q = 1 ∧
    Matrix.trace (cliffSq q * cliffSq q * cliffSq q * cliffSq q) = 4 ∧
    frobSq4 (cliffSq q) = 4 := by
  have hA := clifford_A_symmetric_traceless_anticommute
  have hsym : (cliffSq q)ᵀ = cliffSq q := by
    unfold cliffSq
    simp only [Matrix.transpose_smul, Matrix.transpose_add, hA.1, hA.2.1, hA.2.2.1]
  have htr : Matrix.trace (cliffSq q) = 0 := by
    unfold cliffSq
    simp only [Matrix.trace_smul, Matrix.trace_add, hA.2.2.2.1, hA.2.2.2.2.1, hA.2.2.2.2.2.1,
      smul_zero, add_zero]
  have hsq : cliffSq q * cliffSq q = 1 :=
    cliff_lincomb_sq (cliffC1 q) (cliffC2 q) (cliffC3 q) (cliffC1_sq q) (cliffC2_sq q) (cliffC3_sq q)
  have htr4 : Matrix.trace (cliffSq q * cliffSq q * cliffSq q * cliffSq q) = 4 := by
    have h4 : cliffSq q * cliffSq q * cliffSq q * cliffSq q = (1 : Matrix (Fin 4) (Fin 4) ℝ) := by
      rw [hsq, Matrix.one_mul, hsq]
    rw [h4]
    norm_num [Matrix.trace, Matrix.diag, Fin.sum_univ_four]
  have hfrob : frobSq4 (cliffSq q) = 4 := by
    have htr_frob : frobSq4 (cliffSq q) = Matrix.trace ((cliffSq q)ᵀ * cliffSq q) := by
      unfold frobSq4
      simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, sq]
      rw [Finset.sum_comm]
    rw [htr_frob, hsym, hsq]
    norm_num [Matrix.trace, Matrix.diag, Fin.sum_univ_four]
  exact ⟨hsym, htr, hsq, htr4, hfrob⟩

theorem clifford_block64_trace_frob_tr4 :
    (∑ q : Fin 16, Matrix.trace (cliffSq q)) = 0 ∧
    (∑ q : Fin 16, frobSq4 (cliffSq q)) = 64 ∧
    (∑ q : Fin 16, Matrix.trace (cliffSq q * cliffSq q * cliffSq q * cliffSq q)) = 64 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [fun q => (clifford_Sq_involution_traceless_symm q).2.1]
  · simp [fun q => (clifford_Sq_involution_traceless_symm q).2.2.2.2]
    norm_num
  · simp [fun q => (clifford_Sq_involution_traceless_symm q).2.2.2.1]
    norm_num

theorem clifford_exp_closed_form_group_and_ode (q : Fin 16) (ε ε₁ ε₂ : ℝ) :
    cliffAq q 0 = 1 ∧
    (cliffAq q ε)ᵀ = cliffAq q ε ∧
    cliffAq q ε₁ * cliffAq q ε₂ = cliffAq q (ε₁ + ε₂) ∧
    cliffAq q ε * cliffAq q ε = cliffMq q ε ∧
    cliffAq q ε * cliffAq q (-ε) = 1 ∧
    (∀ i j : Fin 4, HasDerivAt (fun t => cliffAq q t i j) ((cliffSq q * cliffAq q ε) i j) ε) := by
  have hS := clifford_Sq_involution_traceless_symm q
  have hSq2 : cliffSq q * cliffSq q = 1 := hS.2.2.1
  have hSsym : (cliffSq q)ᵀ = cliffSq q := hS.1
  have h0 : cliffAq q 0 = 1 := by
    simp [cliffAq, Real.cosh_zero, Real.sinh_zero]
  have hsym : (cliffAq q ε)ᵀ = cliffAq q ε := by
    simp [cliffAq, Matrix.transpose_add, Matrix.transpose_smul, hSsym]
  have hgroup : ∀ a b : ℝ, cliffAq q a * cliffAq q b = cliffAq q (a + b) := by
    intro a b
    unfold cliffAq
    rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
        Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.one_mul, Matrix.mul_one, Matrix.one_mul, hSq2]
    rw [Real.cosh_add, Real.sinh_add]
    ext i j
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  have hsq : cliffAq q ε * cliffAq q ε = cliffMq q ε := by
    rw [hgroup ε ε]
    unfold cliffAq cliffMq
    rw [two_mul]
  have hinv : cliffAq q ε * cliffAq q (-ε) = 1 := by
    rw [hgroup ε (-ε), add_neg_cancel, h0]
  have hode : ∀ i j : Fin 4,
      HasDerivAt (fun t => cliffAq q t i j) ((cliffSq q * cliffAq q ε) i j) ε := by
    intro i j
    have hprod : cliffSq q * cliffAq q ε =
        Real.sinh ε • (1 : Matrix (Fin 4) (Fin 4) ℝ) + Real.cosh ε • cliffSq q := by
      unfold cliffAq
      rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_one, hSq2, add_comm]
    rw [hprod]
    have h1 : HasDerivAt (fun t : ℝ => Real.cosh t * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j)
        (Real.sinh ε * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j) ε :=
      (Real.hasDerivAt_cosh ε).mul_const _
    have h2 : HasDerivAt (fun t : ℝ => Real.sinh t * cliffSq q i j)
        (Real.cosh ε * cliffSq q i j) ε :=
      (Real.hasDerivAt_sinh ε).mul_const _
    have hadd : HasDerivAt
        (fun t : ℝ => Real.cosh t * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j +
          Real.sinh t * cliffSq q i j)
        (Real.sinh ε * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j + Real.cosh ε * cliffSq q i j) ε :=
      h1.add h2
    have hfun : (fun t : ℝ => cliffAq q t i j) =
        (fun t : ℝ => Real.cosh t * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j +
          Real.sinh t * cliffSq q i j) := by
      ext t; simp [cliffAq]
    have hval : (Real.sinh ε • (1 : Matrix (Fin 4) (Fin 4) ℝ) + Real.cosh ε • cliffSq q) i j =
        Real.sinh ε * (1 : Matrix (Fin 4) (Fin 4) ℝ) i j + Real.cosh ε * cliffSq q i j := by
      simp
    rw [hfun, hval]
    exact hadd
  exact ⟨h0, hsym, hgroup ε₁ ε₂, hsq, hinv, hode⟩

private lemma det_clifford_template (c x y z : ℝ) :
    Matrix.det !![c + x, y, 0, -z;
                  y, c - x, z, 0;
                  0, z, c + x, y;
                  -z, 0, y, c - x] = (c ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) ^ 2 := by
  rw [Matrix.det_succ_row_zero]
  simp only [Fin.sum_univ_four, Matrix.det_fin_three, Matrix.submatrix_apply,
    Fin.succAbove_zero, Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
  norm_num [Fin.succAbove]
  ring

theorem clifford_exp_exact_unimodular (q : Fin 16) (ε : ℝ) :
    Matrix.det (cliffAq q ε) = 1 := by
  set c := Real.cosh ε
  set x := Real.sinh ε * (Real.sqrt 3)⁻¹ * cliffC1 q
  set y := Real.sinh ε * (Real.sqrt 3)⁻¹ * cliffC2 q
  set z := Real.sinh ε * (Real.sqrt 3)⁻¹ * cliffC3 q
  have hmat : cliffAq q ε =
      !![c + x, y, 0, -z;
         y, c - x, z, 0;
         0, z, c + x, y;
         -z, 0, y, c - x] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [cliffAq, cliffSq, cliffA1, cliffA2, cliffA3, c, x, y, z] <;> ring
  rw [hmat, det_clifford_template]
  have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hne3 : Real.sqrt 3 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
  have hsum_xyz : x ^ 2 + y ^ 2 + z ^ 2 = (Real.sinh ε) ^ 2 := by
    dsimp only [x, y, z]
    have h1 := cliffC1_sq q
    have h2 := cliffC2_sq q
    have h3 := cliffC3_sq q
    field_simp [hne3]
    nlinarith [h1, h2, h3, hsq3]
  have hch : c ^ 2 - (Real.sinh ε) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq ε
  have hbase : c ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 := by linarith
  rw [hbase, one_pow]

/-! ### Group 2: L ↔ R Swap Antisymmetry & Antithetic Unbiasedness -/

theorem clifford_swap_antisymmetry (q : Fin 16) (ε : ℝ) :
    swapBlock16 (swapBlock16 q) = q ∧
    cliffSq (swapBlock16 q) = -cliffSq q ∧
    cliffAq (swapBlock16 q) ε = cliffAq q (-ε) := by
  have hinv : swapBlock16 (swapBlock16 q) = q := by
    fin_cases q <;> decide
  have hc1 : cliffC1 (swapBlock16 q) = -cliffC1 q := by
    fin_cases q <;> norm_num [cliffC1, swapBlock16, blockBit, paritySign]
  have hc2 : cliffC2 (swapBlock16 q) = -cliffC2 q := by
    fin_cases q <;> norm_num [cliffC2, swapBlock16, blockBit, paritySign]
  have hc3 : cliffC3 (swapBlock16 q) = -cliffC3 q := by
    fin_cases q <;> norm_num [cliffC3, swapBlock16, blockBit, paritySign]
  have hS : cliffSq (swapBlock16 q) = -cliffSq q := by
    unfold cliffSq
    rw [hc1, hc2, hc3]
    ext i j
    simp only [Matrix.smul_apply, Matrix.add_apply, Matrix.neg_apply, smul_eq_mul]
    ring
  have hA : cliffAq (swapBlock16 q) ε = cliffAq q (-ε) := by
    unfold cliffAq
    rw [hS, Real.cosh_neg, Real.sinh_neg]
    ext i j
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul]
    ring
  exact ⟨hinv, hS, hA⟩

theorem antithetic_strain_isometry_and_variance {d N : ℕ}
    (P : Matrix (Fin d) (Fin d) ℝ) (hP : Pᵀ * P = 1)
    (A : ℝ → Matrix (Fin d) (Fin d) ℝ) (ε : ℝ)
    (hconj : P * A ε = A (-ε) * P)
    (x v : Fin d → ℝ)
    (hN : 0 < N) (X Y : Fin N → ℝ) :
    p6NormSq (fun i => P.mulVec x i - (A (-ε)).mulVec (P.mulVec v) i) =
      p6NormSq (fun i => x i - (A ε).mulVec v i) ∧
    empMean (fun i => (X i + Y i) / 2) = (empMean X + empMean Y) / 2 ∧
    empVar (fun i => (X i + Y i) / 2) = (empVar X + empVar Y + 2 * empCov X Y) / 4 ∧
    empVar (fun i => (X i + Y i) / 2) ≤ (empVar X + empVar Y) / 2 := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by positivity
  have hiso : p6NormSq (fun i => P.mulVec x i - (A (-ε)).mulVec (P.mulVec v) i) =
      p6NormSq (fun i => x i - (A ε).mulVec v i) := by
    have hvec : (fun i => P.mulVec x i - (A (-ε)).mulVec (P.mulVec v) i) =
        P.mulVec (fun i => x i - (A ε).mulVec v i) := by
      have h1 : (A (-ε)).mulVec (P.mulVec v) = P.mulVec ((A ε).mulVec v) := by
        rw [Matrix.mulVec_mulVec, ← hconj, ← Matrix.mulVec_mulVec]
      ext i
      have h2 := congr_fun h1 i
      have h3 : P.mulVec (fun j => x j - (A ε).mulVec v j) =
          P.mulVec x - P.mulVec ((A ε).mulVec v) := Matrix.mulVec_sub P x ((A ε).mulVec v)
      have h4 := congr_fun h3 i
      simpa [Pi.sub_apply, h2] using h4.symm
    rw [hvec]
    have hP1 : ∀ a b : Fin d, (∑ i : Fin d, P i a * P i b) = if a = b then 1 else 0 := by
      intro a b
      have := congr_fun (congr_fun hP a) b
      simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using this
    set w : Fin d → ℝ := fun i => x i - (A ε).mulVec v i
    unfold p6NormSq p6Dot
    calc ∑ i : Fin d, P.mulVec w i * P.mulVec w i
        = ∑ i : Fin d, ∑ a : Fin d, ∑ b : Fin d, (P i a * P i b) * (w a * w b) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          simp only [Matrix.mulVec, dotProduct]
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => ?_; ring
      _ = ∑ a : Fin d, ∑ b : Fin d, (∑ i : Fin d, P i a * P i b) * (w a * w b) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun b _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ a : Fin d, ∑ b : Fin d, (if a = b then (1 : ℝ) else 0) * (w a * w b) := by
          refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by rw [hP1 a b]
      _ = ∑ a : Fin d, w a * w a := by
          refine Finset.sum_congr rfl fun a _ => by simp
  have hmean : empMean (fun i => (X i + Y i) / 2) = (empMean X + empMean Y) / 2 := by
    unfold empMean
    rw [← p6_sum_div, Finset.sum_add_distrib]
    field_simp [hN_pos.ne']
  have hvar : empVar (fun i => (X i + Y i) / 2) = (empVar X + empVar Y + 2 * empCov X Y) / 4 := by
    unfold empVar empCov
    rw [hmean]
    have hsum : ∑ i : Fin N,
        ((X i + Y i) / 2 - (empMean X + empMean Y) / 2) *
        ((X i + Y i) / 2 - (empMean X + empMean Y) / 2) =
        ((∑ i : Fin N, (X i - empMean X) * (X i - empMean X)) +
         (∑ i : Fin N, (Y i - empMean Y) * (Y i - empMean Y)) +
         2 * (∑ i : Fin N, (X i - empMean X) * (Y i - empMean Y))) / 4 := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, p6_sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    rw [hsum]
    field_simp [hN_pos.ne']
  have hle : empVar (fun i => (X i + Y i) / 2) ≤ (empVar X + empVar Y) / 2 := by
    rw [hvar]
    have hdiff : (empVar X + empVar Y) / 2 - (empVar X + empVar Y + 2 * empCov X Y) / 4 =
        (∑ i : Fin N, ((X i - empMean X) - (Y i - empMean Y)) ^ 2) / (4 * (N : ℝ)) := by
      unfold empVar empCov
      have hnum : ∑ i : Fin N, ((X i - empMean X) - (Y i - empMean Y)) ^ 2 =
          (∑ i : Fin N, (X i - empMean X) * (X i - empMean X)) +
          (∑ i : Fin N, (Y i - empMean Y) * (Y i - empMean Y)) -
          2 * (∑ i : Fin N, (X i - empMean X) * (Y i - empMean Y)) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_; ring
      rw [hnum]
      field_simp [hN_pos.ne']; ring
    have hnn : 0 ≤ (∑ i : Fin N, ((X i - empMean X) - (Y i - empMean Y)) ^ 2) / (4 * (N : ℝ)) :=
      div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (by positivity)
    linarith
  exact ⟨hiso, hmean, hvar, hle⟩

/-! ### Group 3: Exact Eisenstein Carry-Closure Laws, Coprime CRT & Serre–Oesterlé -/

theorem eisenstein_ring_and_norm_mult (x y z : Eis) :
    Eis.add x y = Eis.add y x ∧
    Eis.mul x y = Eis.mul y x ∧
    Eis.mul x (Eis.add y z) = Eis.add (Eis.mul x y) (Eis.mul x z) ∧
    Eis.norm (Eis.mul x y) = Eis.norm x * Eis.norm y ∧
    Eis.mul Eis.theta Eis.theta = ⟨-3, 0⟩ ∧
    Eis.norm Eis.theta = 3 ∧
    0 ≤ Eis.norm x ∧
    (Eis.norm x = 0 ↔ x = Eis.zero) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · cases x; cases y; simp [Eis.add]; constructor <;> ring
  · cases x; cases y; simp [Eis.mul]; constructor <;> ring
  · cases x; cases y; cases z; simp [Eis.add, Eis.mul]; constructor <;> ring
  · cases x; cases y; simp [Eis.mul, Eis.norm]; ring
  · decide
  · decide
  · cases x with | mk a b =>
    simp only [Eis.norm]
    have h4 : 4 * (a ^ 2 - a * b + b ^ 2) = (2 * a - b) ^ 2 + 3 * b ^ 2 := by ring
    nlinarith [sq_nonneg (2 * a - b), sq_nonneg b]
  · cases x with | mk a b =>
    simp only [Eis.norm, Eis.zero]
    constructor
    · intro h0
      have h4 : (2 * a - b) ^ 2 + 3 * b ^ 2 = 0 := by nlinarith
      have hb : b = 0 := by nlinarith [sq_nonneg (2 * a - b), sq_nonneg b]
      have ha : a = 0 := by nlinarith [sq_nonneg (2 * a - b), hb]
      simp [ha, hb]
    · intro h; injection h with ha hb; simp [ha, hb]

theorem eisenstein_mod2_frobenius_schur_carry (a b : Fin 4) :
    ∃ q : Eis,
      Eis.add (phiF4 a) (phiF4 b) =
        Eis.add
          (Eis.add (phiF4 (f4Add a b))
            (Eis.smulZ 2 (phiF4 (f4Mul (f4Mul a b) (f4Mul a b)))))
          (Eis.smulZ 4 q) := by
  fin_cases a <;> fin_cases b
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨1, 1⟩, by decide⟩
  · exact ⟨⟨0, -1⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨1, 1⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨-1, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩
  · exact ⟨⟨0, -1⟩, by decide⟩
  · exact ⟨⟨-1, 0⟩, by decide⟩
  · exact ⟨⟨0, 0⟩, by decide⟩

theorem eisenstein_mod_theta3_carry_skips_level1 (a b : Fin 3) :
    Eis.add (psiF3 a) (psiF3 b) =
      Eis.add (psiF3 (f3Add a b))
        (Eis.mul (Eis.mul Eis.theta Eis.theta) (psiF3 (f3Mul (f3Mul a b) (f3Add a b)))) := by
  fin_cases a <;> fin_cases b <;> decide

theorem eisenstein_coprime_crt_intersection {n : ℕ}
    (L3 L4 : Set (Fin n → Eis))
    (hL3_add : ∀ u ∈ L3, ∀ v ∈ L3, eisVecAdd u v ∈ L3)
    (hL3_smul : ∀ (k : ℤ), ∀ u ∈ L3, eisVecSmulZ k u ∈ L3)
    (hL3_3 : ∀ w : Fin n → Eis, eisVecSmulZ 3 w ∈ L3)
    (hL4_add : ∀ u ∈ L4, ∀ v ∈ L4, eisVecAdd u v ∈ L4)
    (hL4_smul : ∀ (k : ℤ), ∀ u ∈ L4, eisVecSmulZ k u ∈ L4)
    (hL4_2 : ∀ w : Fin n → Eis, eisVecSmulZ 2 w ∈ L4)
    (x : Fin n → Eis) :
    (x ∈ L3 ∧ x ∈ L4) ↔
      ∃ u ∈ L3, ∃ v ∈ L4, x = eisVecAdd (eisVecSmulZ 2 u) (eisVecSmulZ 3 v) := by
  constructor
  · rintro ⟨hx3, hx4⟩
    refine ⟨eisVecSmulZ (-1) x, hL3_smul (-1) x hx3, x, hx4, ?_⟩
    ext i
    cases hx : x i with
    | mk xa xb =>
      simp only [eisVecAdd, eisVecSmulZ, Eis.add, Eis.smulZ, hx]
      congr 1 <;> ring
  · rintro ⟨u, hu, v, hv, rfl⟩
    exact ⟨hL3_add _ (hL3_smul 2 u hu) _ (hL3_3 v),
           hL4_add _ (hL4_2 u) _ (hL4_smul 3 v hv)⟩

theorem serre_oesterle_f4_genus_certificate (θ : ℝ) :
    1 + 2 * ((21 / 26 : ℝ) * Real.cos θ + (28 / 65 : ℝ) * Real.cos (2 * θ) +
        (8 / 65 : ℝ) * Real.cos (3 * θ)) =
      (2 / 130 : ℝ) * (1 + Real.cos θ) * (8 * Real.cos θ + 3) ^ 2 ∧
    0 ≤ (2 / 130 : ℝ) * (1 + Real.cos θ) * (8 * Real.cos θ + 3) ^ 2 ∧
    1 + (12 + (281 / 65 : ℝ)) / (137 / 260 : ℝ) = (4381 / 137 : ℝ) ∧
    (4381 / 137 : ℝ) < 32 := by
  have hcos2 : Real.cos (2 * θ) = 2 * (Real.cos θ) ^ 2 - 1 := Real.cos_two_mul θ
  have hcos3 : Real.cos (3 * θ) = 4 * (Real.cos θ) ^ 3 - 3 * Real.cos θ := by
    have h3 : 3 * θ = 2 * θ + θ := by ring
    rw [h3, Real.cos_add, Real.cos_two_mul, Real.sin_two_mul]
    have hs : Real.sin θ ^ 2 = 1 - Real.cos θ ^ 2 := by linarith [Real.sin_sq_add_cos_sq θ]
    have hgrp : 2 * Real.sin θ * Real.cos θ * Real.sin θ = 2 * (Real.sin θ ^ 2) * Real.cos θ := by ring
    rw [hgrp, hs]; ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hcos2, hcos3]; ring
  · have h1 : 0 ≤ 1 + Real.cos θ := by linarith [Real.neg_one_le_cos θ]
    positivity
  · norm_num
  · norm_num

/-! ### Group 4: Barnes–Wall Strain Curvature, Δ₆ Isometry & Variational NSM Principle -/

theorem bw_trace_zero_strain_curvature_and_quartic (n : ℕ) (hn : 2 ≤ n) (rhoBarSq G : ℝ) :
    (bwStrainCurvature n rhoBarSq G < 0 ↔ rhoBarSq < bwRhoCritSq n G) ∧
    (bwStrainCurvature n rhoBarSq G = 0 ↔ rhoBarSq = bwRhoCritSq n G) ∧
    (1 / Real.sqrt 2) ^ 4 + (1 / Real.sqrt 2) ^ 4 = (1 / 2 : ℝ) := by
  have hn2 : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hpref : 0 < 2 * ((n : ℝ) + 1) / ((n : ℝ) * ((n : ℝ) - 1)) := by
    have h1 : (0 : ℝ) < (n : ℝ) - 1 := by linarith
    positivity
  have hfac : 0 < 2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2)) := by positivity
  have hcrit : (2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2))) * bwRhoCritSq n G = G := by
    unfold bwRhoCritSq
    have h1 : (n : ℝ) ≠ 0 := by linarith
    have h2 : (n : ℝ) + 1 ≠ 0 := by linarith
    have h3 : (n : ℝ) + 2 ≠ 0 := by linarith
    field_simp [h1, h2, h3]
  refine ⟨?_, ?_, ?_⟩
  · unfold bwStrainCurvature
    constructor
    · intro hlt
      have hsub : (2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2))) * rhoBarSq - G < 0 := by
        nlinarith
      rw [← hcrit] at hsub
      nlinarith
    · intro hlt
      have hsub : (2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2))) * rhoBarSq - G < 0 := by
        rw [← hcrit]; nlinarith
      nlinarith
  · unfold bwStrainCurvature
    constructor
    · intro heq
      have hsub : (2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2))) * rhoBarSq - G = 0 := by
        rcases mul_eq_zero.mp heq with h | h
        · linarith
        · exact h
      rw [← hcrit] at hsub
      nlinarith
    · intro heq
      rw [heq, hcrit, sub_self, mul_zero]
  · have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hne2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    have h4 : (1 / Real.sqrt 2) ^ 4 = 1 / 4 := by
      have : (Real.sqrt 2) ^ 4 = ((Real.sqrt 2) ^ 2) ^ 2 := by ring
      rw [div_pow, one_pow, this, hsq2]; norm_num
    rw [h4]; norm_num

theorem delta6_hadamard_isometry :
    hadamard2ᵀ * hadamard2 = (2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) ∧
    delta6Phiᵀ * delta6Phi = (2 : ℝ) • (1 : Matrix (Fin 32 × Fin 2) (Fin 32 × Fin 2) ℝ) := by
  have h2 : hadamard2ᵀ * hadamard2 = (2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    ext i j; fin_cases i <;> fin_cases j <;>
      norm_num [hadamard2, Matrix.mul_apply, Fin.sum_univ_two]
  refine ⟨h2, ?_⟩
  ext ⟨b1, i1⟩ ⟨b2, i2⟩
  simp only [Matrix.mul_apply, Matrix.transpose_apply, delta6Phi, Matrix.of_apply,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  rw [Fintype.sum_prod_type]
  by_cases hb : b1 = b2
  · subst hb
    have hcollapse : (∑ b : Fin 32, ∑ k : Fin 2,
        (if b = b1 then hadamard2 k i1 else 0) * (if b = b1 then hadamard2 k i2 else 0)) =
        ∑ k : Fin 2, hadamard2 k i1 * hadamard2 k i2 := by
      rw [Finset.sum_eq_single b1]
      · simp
      · intro b _ hne; simp [hne]
      · intro h; exact absurd (Finset.mem_univ b1) h
    rw [hcollapse]
    have hij := congr_fun (congr_fun h2 i1) i2
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
      smul_eq_mul] at hij
    simpa [Prod.mk.injEq] using hij
  · have hzero : (∑ b : Fin 32, ∑ k : Fin 2,
        (if b = b1 then hadamard2 k i1 else 0) * (if b = b2 then hadamard2 k i2 else 0)) = 0 := by
      refine Finset.sum_eq_zero fun b _ => Finset.sum_eq_zero fun k _ => ?_
      by_cases hb1 : b = b1
      · subst hb1; simp [hb]
      · simp [hb1]
    rw [hzero]
    simp [hb]

theorem variational_nsm_one_sided_upper_bound {d N : ℕ}
    (G₀ : Matrix (Fin d) (Fin d) ℝ)
    (u : Fin N → Fin d → ℝ)
    (d_exact : Fin N → ℝ)
    (z_hat : (Fin d → ℝ) → (Fin d → ℤ))
    (normFactor : ℝ) (hN : 0 < N) (hnorm : 0 < normFactor)
    (hexact : ∀ i : Fin N, ∀ z : Fin d → ℤ,
      d_exact i ≤ p6QuadForm G₀ (fun c => u i c - (z c : ℝ))) :
    (∑ i : Fin N, d_exact i) / ((N : ℝ) * normFactor) ≤
      (∑ i : Fin N, p6QuadForm G₀ (fun c => u i c - (z_hat (u i) c : ℝ))) /
        ((N : ℝ) * normFactor) := by
  have hden : 0 < (N : ℝ) * normFactor := by positivity
  refine div_le_div_of_nonneg_right ?_ hden.le
  exact Finset.sum_le_sum fun i _ => hexact i (z_hat (u i))
