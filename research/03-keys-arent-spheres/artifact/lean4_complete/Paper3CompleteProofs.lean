/-
  Paper3CompleteProofs.lean
  =========================
  Pure-kernel Lean 4.36 machine-checked proofs for all 18 frozen theorems in
  `Paper3CompleteSpec.lean` (Paper #3: `research/03-keys-arent-spheres/main.tex`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper3CompleteDefs
import Mathlib.Analysis.Real.Pi.Bounds

open scoped BigOperators Matrix

private lemma p3_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Private Algebraic & Analytic Helpers -/

private lemma p3_sum_mul_sq_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
    (∑ i ∈ s, a i * b i) ^ 2 ≤ (∑ i ∈ s, a i ^ 2) * (∑ i ∈ s, b i ^ 2) := by
  have h0 : 0 ≤ ∑ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hid : ∑ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 =
      2 * ((∑ i ∈ s, a i ^ 2) * (∑ j ∈ s, b j ^ 2) - (∑ i ∈ s, a i * b i) ^ 2) := by
    have hexp : ∀ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 =
        a i ^ 2 * (∑ j ∈ s, b j ^ 2) - 2 * (a i * b i) * (∑ j ∈ s, a j * b j) +
        b i ^ 2 * (∑ j ∈ s, a j ^ 2) := by
      intro i _
      calc ∑ j ∈ s, (a i * b j - a j * b i) ^ 2
          = ∑ j ∈ s, (a i ^ 2 * b j ^ 2 - 2 * (a i * b i) * (a j * b j) + b i ^ 2 * a j ^ 2) := by
            refine Finset.sum_congr rfl fun j _ => ?_; ring
        _ = (∑ j ∈ s, a i ^ 2 * b j ^ 2) - (∑ j ∈ s, 2 * (a i * b i) * (a j * b j)) +
            (∑ j ∈ s, b i ^ 2 * a j ^ 2) := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
        _ = a i ^ 2 * (∑ j ∈ s, b j ^ 2) - 2 * (a i * b i) * (∑ j ∈ s, a j * b j) +
            b i ^ 2 * (∑ j ∈ s, a j ^ 2) := by
            rw [← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  linarith

private lemma p3NormSq_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p3NormSq u := by
  unfold p3NormSq p3Dot
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

private lemma p3Norm_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p3Norm u :=
  Real.sqrt_nonneg _

private lemma p3Norm_sq {d : ℕ} (u : Fin d → ℝ) : (p3Norm u) ^ 2 = p3NormSq u :=
  Real.sq_sqrt (p3NormSq_nonneg u)

private lemma p3Dot_abs_le {d : ℕ} (u v : Fin d → ℝ) :
    |p3Dot u v| ≤ p3Norm u * p3Norm v := by
  have hcs := p3_sum_mul_sq_le (Finset.univ : Finset (Fin d)) u v
  have hsq : (p3Dot u v) ^ 2 ≤ (p3Norm u * p3Norm v) ^ 2 := by
    rw [mul_pow, p3Norm_sq, p3Norm_sq]
    simpa [p3Dot, p3NormSq, sq] using hcs
  have hnn : 0 ≤ p3Norm u * p3Norm v := mul_nonneg (p3Norm_nonneg u) (p3Norm_nonneg v)
  nlinarith [sq_abs (p3Dot u v), abs_nonneg (p3Dot u v)]

private lemma p3Norm_add_le {d : ℕ} (u v : Fin d → ℝ) :
    p3Norm (fun c => u c + v c) ≤ p3Norm u + p3Norm v := by
  have hsq : p3NormSq (fun c => u c + v c) ≤ (p3Norm u + p3Norm v) ^ 2 := by
    have hdot : p3NormSq (fun c => u c + v c) = p3NormSq u + 2 * p3Dot u v + p3NormSq v := by
      simp only [p3NormSq, p3Dot]
      calc ∑ i : Fin d, (u i + v i) * (u i + v i)
          = ∑ i : Fin d, (u i * u i + 2 * (u i * v i) + v i * v i) := by
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = (∑ i : Fin d, u i * u i) + 2 * (∑ i : Fin d, u i * v i) + (∑ i : Fin d, v i * v i) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hcs := p3Dot_abs_le u v
    have hle : p3Dot u v ≤ p3Norm u * p3Norm v := (le_abs_self _).trans hcs
    rw [hdot, add_sq, p3Norm_sq, p3Norm_sq]
    linarith
  have hnn : 0 ≤ p3Norm u + p3Norm v := add_nonneg (p3Norm_nonneg u) (p3Norm_nonneg v)
  calc p3Norm (fun c => u c + v c)
      = Real.sqrt (p3NormSq (fun c => u c + v c)) := rfl
    _ ≤ Real.sqrt ((p3Norm u + p3Norm v) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = p3Norm u + p3Norm v := Real.sqrt_sq hnn

private lemma p3Norm_smul {d : ℕ} (a : ℝ) (u : Fin d → ℝ) :
    p3Norm (fun c => a * u c) = |a| * p3Norm u := by
  unfold p3Norm p3NormSq p3Dot
  have h : (∑ i : Fin d, a * u i * (a * u i)) = a ^ 2 * ∑ i : Fin d, u i * u i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_; ring
  rw [h, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

private lemma p3Norm_sum_le {ι : Type*} (s : Finset ι) {d : ℕ} (f : ι → Fin d → ℝ) :
    p3Norm (fun c => ∑ i ∈ s, f i c) ≤ ∑ i ∈ s, p3Norm (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp [p3Norm, p3NormSq, p3Dot]
  | insert a s ha ih =>
    have heq : (fun c => ∑ i ∈ insert a s, f i c) =
        (fun c => f a c + ∑ i ∈ s, f i c) := by
      ext c; exact Finset.sum_insert ha
    rw [heq, Finset.sum_insert ha]
    exact (p3Norm_add_le (f a) (fun c => ∑ i ∈ s, f i c)).trans (add_le_add le_rfl ih)

private lemma p3_ortho_dot {d : ℕ} (H : Matrix (Fin d) (Fin d) ℝ) (hH : Hᵀ * H = 1)
    (u v : Fin d → ℝ) :
    p3Dot (H.mulVec u) (H.mulVec v) = p3Dot u v := by
  have h1 : ∀ a b : Fin d, (∑ i : Fin d, H i a * H i b) = if a = b then 1 else 0 := by
    intro a b
    have := congr_fun (congr_fun hH a) b
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using this
  unfold p3Dot
  calc ∑ i : Fin d, H.mulVec u i * H.mulVec v i
      = ∑ i : Fin d, (∑ a : Fin d, H i a * u a) * (∑ b : Fin d, H i b * v b) := by
        simp [Matrix.mulVec, dotProduct]
    _ = ∑ i : Fin d, ∑ a : Fin d, ∑ b : Fin d, (H i a * H i b) * (u a * v b) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_; ring
    _ = ∑ a : Fin d, ∑ b : Fin d, (∑ i : Fin d, H i a * H i b) * (u a * v b) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_mul]
    _ = ∑ a : Fin d, ∑ b : Fin d, (if a = b then (1 : ℝ) else 0) * (u a * v b) := by
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
        rw [h1 a b]
    _ = ∑ a : Fin d, u a * v a := by
        refine Finset.sum_congr rfl fun a _ => ?_
        simp

private lemma p3_ortho_norm {d : ℕ} (H : Matrix (Fin d) (Fin d) ℝ) (hH : Hᵀ * H = 1)
    (u : Fin d → ℝ) : p3Norm (H.mulVec u) = p3Norm u := by
  unfold p3Norm p3NormSq
  rw [p3_ortho_dot H hH u u]

private lemma p3_ortho_transpose_mul {d : ℕ} (H : Matrix (Fin d) (Fin d) ℝ) (hH : Hᵀ * H = 1) :
    H * Hᵀ = 1 :=
  mul_eq_one_comm.mp hH

private lemma p3_tanh_le_self {u : ℝ} (hu : 0 ≤ u) : Real.tanh u ≤ u := by
  have hderiv_at : ∀ x : ℝ,
      HasDerivAt (fun t : ℝ => t * Real.cosh t - Real.sinh t) (x * Real.sinh x) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => t * Real.cosh t) (1 * Real.cosh x + x * Real.sinh x) x :=
      (hasDerivAt_id x).mul (Real.hasDerivAt_cosh x)
    have h2 : HasDerivAt (fun t : ℝ => Real.sinh t) (Real.cosh x) x := Real.hasDerivAt_sinh x
    convert h1.sub h2 using 1; ring
  have hmono : MonotoneOn (fun t : ℝ => t * Real.cosh t - Real.sinh t) (Set.Icc 0 u) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 u) ?_ ?_ ?_
    · exact ((continuous_id.mul Real.continuous_cosh).sub Real.continuous_sinh).continuousOn
    · intro x _
      exact (hderiv_at x).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx_mem : x ∈ Set.Icc (0 : ℝ) u := interior_subset hx
      rw [(hderiv_at x).deriv]
      exact mul_nonneg hx_mem.1 (Real.sinh_nonneg_iff.mpr hx_mem.1)
  have h0u := hmono (Set.left_mem_Icc.mpr hu) (Set.right_mem_Icc.mpr hu) hu
  simp only [zero_mul, Real.sinh_zero, sub_self] at h0u
  rw [Real.tanh_eq_sinh_div_cosh]
  exact (div_le_iff₀ (Real.cosh_pos u)).mpr (by linarith)

private lemma p3_tanh_eq_exp_ratio (u : ℝ) :
    Real.tanh u = (Real.exp (2 * u) - 1) / (Real.exp (2 * u) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp u := Real.exp_pos u
  have h2u : Real.exp (2 * u) = Real.exp u * Real.exp u := by
    rw [two_mul, Real.exp_add]
  have hne1 : Real.exp u + Real.exp (-u) ≠ 0 := by positivity
  have hne2 : Real.exp (2 * u) + 1 ≠ 0 := by positivity
  rw [Real.exp_neg, h2u]
  field_simp [hpos.ne', hne1, hne2]

/-! ### Group 1: Prop. 1 & Lemma 1 (GW Correlated Collision Law & Cone Collapse) -/

theorem gw_exponent_identity_and_bracket (φ Δθ : ℝ) (B : ℕ)
    (hΔ : 0 < Δθ) (hΔφ : Δθ ≤ φ) (hφπ : φ ≤ Real.pi) :
    gwZ φ Δθ = gwPZero φ + 2 * Real.sqrt (gwPPlus φ Δθ * gwPMinus φ Δθ) ∧
    gwExponent φ Δθ = (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) / Real.pi ∧
    Δθ ^ 2 / (2 * Real.pi * φ) ≤ gwExponent φ Δθ ∧
    gwExponent φ Δθ ≤ Δθ ^ 2 / (Real.pi * φ) ∧
    Δθ ^ 2 / (Real.pi * φ) ≤ φ / Real.pi ∧
    (gwZ φ Δθ) ^ B ≤ Real.exp (-(B : ℝ) * gwExponent φ Δθ) := by
  have hπ : 0 < Real.pi := Real.pi_pos
  have hφ : 0 < φ := lt_of_lt_of_le hΔ hΔφ
  have hpp_nn : 0 ≤ gwPPlus φ Δθ := by
    unfold gwPPlus; positivity
  have hpm_nn : 0 ≤ gwPMinus φ Δθ := by
    unfold gwPMinus; exact div_nonneg (by linarith) (by positivity)
  have hsum : gwPPlus φ Δθ + gwPMinus φ Δθ = φ / Real.pi := by
    unfold gwPPlus gwPMinus; field_simp [hπ.ne']; ring
  have hprod : gwPPlus φ Δθ * gwPMinus φ Δθ = (φ ^ 2 - Δθ ^ 2) / (4 * Real.pi ^ 2) := by
    unfold gwPPlus gwPMinus; field_simp [hπ.ne']; ring
  have hsq_nn : 0 ≤ φ ^ 2 - Δθ ^ 2 := by nlinarith
  have hsqrt_prod : Real.sqrt (gwPPlus φ Δθ * gwPMinus φ Δθ) =
      Real.sqrt (φ ^ 2 - Δθ ^ 2) / (2 * Real.pi) := by
    rw [hprod, Real.sqrt_div hsq_nn]
    have h4 : (4 * Real.pi ^ 2 : ℝ) = (2 * Real.pi) ^ 2 := by ring
    rw [h4, Real.sqrt_sq (by positivity)]
  have hE_eq : gwExponent φ Δθ = (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) / Real.pi := by
    unfold gwExponent
    rw [sub_sq, Real.sq_sqrt hpp_nn, Real.sq_sqrt hpm_nn,
        mul_assoc, ← Real.sqrt_mul hpp_nn, hsqrt_prod]
    have : gwPPlus φ Δθ - 2 * (Real.sqrt (φ ^ 2 - Δθ ^ 2) / (2 * Real.pi)) + gwPMinus φ Δθ =
        (gwPPlus φ Δθ + gwPMinus φ Δθ) - Real.sqrt (φ ^ 2 - Δθ ^ 2) / Real.pi := by
      field_simp [hπ.ne']; ring
    rw [this, hsum, sub_div]
  have hZ_eq : gwZ φ Δθ = gwPZero φ + 2 * Real.sqrt (gwPPlus φ Δθ * gwPMinus φ Δθ) := by
    unfold gwZ gwPZero
    rw [hE_eq, hsqrt_prod]
    field_simp [hπ.ne']; ring
  have hs_nn : 0 ≤ Real.sqrt (φ ^ 2 - Δθ ^ 2) := Real.sqrt_nonneg _
  have hs_le : Real.sqrt (φ ^ 2 - Δθ ^ 2) ≤ φ := by
    calc Real.sqrt (φ ^ 2 - Δθ ^ 2) ≤ Real.sqrt (φ ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      _ = φ := Real.sqrt_sq hφ.le
  have hden_pos : 0 < φ + Real.sqrt (φ ^ 2 - Δθ ^ 2) := by linarith
  have hrat : (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * (φ + Real.sqrt (φ ^ 2 - Δθ ^ 2)) = Δθ ^ 2 := by
    have hsq := Real.sq_sqrt hsq_nn
    nlinarith
  have hE_lb : Δθ ^ 2 / (2 * Real.pi * φ) ≤ gwExponent φ Δθ := by
    rw [hE_eq, div_le_div_iff₀ (by positivity) hπ]
    have h1 : Δθ ^ 2 ≤ (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * (2 * φ) :=
      calc Δθ ^ 2 = (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * (φ + Real.sqrt (φ ^ 2 - Δθ ^ 2)) := hrat.symm
        _ ≤ (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * (2 * φ) :=
            mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    nlinarith
  have hE_ub : gwExponent φ Δθ ≤ Δθ ^ 2 / (Real.pi * φ) := by
    rw [hE_eq, div_le_div_iff₀ hπ (by positivity)]
    have h1 : (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * φ ≤ Δθ ^ 2 :=
      calc (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * φ
          ≤ (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) * (φ + Real.sqrt (φ ^ 2 - Δθ ^ 2)) :=
            mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        _ = Δθ ^ 2 := hrat
    nlinarith
  have hE_ub2 : Δθ ^ 2 / (Real.pi * φ) ≤ φ / Real.pi := by
    rw [div_le_div_iff₀ (by positivity) hπ]
    nlinarith
  have hZ_nn : 0 ≤ gwZ φ Δθ := by
    rw [hZ_eq]
    have hp0 : 0 ≤ gwPZero φ := by
      unfold gwPZero
      have : φ / Real.pi ≤ 1 := (div_le_one hπ).mpr hφπ
      linarith
    have := Real.sqrt_nonneg (gwPPlus φ Δθ * gwPMinus φ Δθ)
    linarith
  have hZ_exp : (gwZ φ Δθ) ^ B ≤ Real.exp (-(B : ℝ) * gwExponent φ Δθ) := by
    have hstep : gwZ φ Δθ ≤ Real.exp (-gwExponent φ Δθ) := by
      unfold gwZ
      linarith [Real.add_one_le_exp (-gwExponent φ Δθ)]
    calc (gwZ φ Δθ) ^ B ≤ (Real.exp (-gwExponent φ Δθ)) ^ B := pow_le_pow_left₀ hZ_nn hstep B
      _ = Real.exp ((B : ℝ) * (-gwExponent φ Δθ)) := by rw [← Real.exp_nat_mul]
      _ = Real.exp (-(B : ℝ) * gwExponent φ Δθ) := by ring_nf
  exact ⟨hZ_eq, hE_eq, hE_lb, hE_ub, hE_ub2, hZ_exp⟩

theorem gw_central_binom_lower_bound (m : ℕ) :
    1 / ((4 * m + 1 : ℕ) : ℝ) ≤ ((Nat.centralBinom m : ℝ) / (2 : ℝ) ^ (2 * m)) ^ 2 := by
  have hnat : ∀ n : ℕ, 16 ^ n ≤ (4 * n + 1) * (Nat.centralBinom n) ^ 2 := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      have hrec := Nat.succ_mul_centralBinom_succ k
      have hsq : (k + 1) ^ 2 * (Nat.centralBinom (k + 1)) ^ 2 =
          4 * (2 * k + 1) ^ 2 * (Nat.centralBinom k) ^ 2 := by
        have h := congrArg (· ^ 2) hrec
        calc (k + 1) ^ 2 * (Nat.centralBinom (k + 1)) ^ 2
            = ((k + 1) * Nat.centralBinom (k + 1)) ^ 2 := by ring
          _ = (2 * (2 * k + 1) * Nat.centralBinom k) ^ 2 := h
          _ = 4 * (2 * k + 1) ^ 2 * (Nat.centralBinom k) ^ 2 := by ring
      have hineq : 4 * (k + 1) ^ 2 * (4 * k + 1) ≤ (2 * k + 1) ^ 2 * (4 * k + 5) := by
        have hdiff : (2 * k + 1) ^ 2 * (4 * k + 5) = 4 * (k + 1) ^ 2 * (4 * k + 1) + 1 := by ring
        omega
      have hmul : (k + 1) ^ 2 * 16 ^ (k + 1) ≤
          (k + 1) ^ 2 * ((4 * (k + 1) + 1) * (Nat.centralBinom (k + 1)) ^ 2) := by
        calc (k + 1) ^ 2 * 16 ^ (k + 1)
            = 16 * (k + 1) ^ 2 * 16 ^ k := by rw [pow_succ]; ring
          _ ≤ 16 * (k + 1) ^ 2 * ((4 * k + 1) * (Nat.centralBinom k) ^ 2) :=
              Nat.mul_le_mul_left _ ih
          _ = 4 * (4 * (k + 1) ^ 2 * (4 * k + 1)) * (Nat.centralBinom k) ^ 2 := by ring
          _ ≤ 4 * ((2 * k + 1) ^ 2 * (4 * k + 5)) * (Nat.centralBinom k) ^ 2 := by
              exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 4 hineq)
          _ = (4 * k + 5) * (4 * (2 * k + 1) ^ 2 * (Nat.centralBinom k) ^ 2) := by ring
          _ = (4 * k + 5) * ((k + 1) ^ 2 * (Nat.centralBinom (k + 1)) ^ 2) := by rw [hsq]
          _ = (k + 1) ^ 2 * ((4 * (k + 1) + 1) * (Nat.centralBinom (k + 1)) ^ 2) := by ring
      exact Nat.le_of_mul_le_mul_left hmul (Nat.pos_of_ne_zero (by positivity))
  have hreal : ((16 : ℝ) ^ m) ≤ ((4 * m + 1 : ℕ) : ℝ) * (Nat.centralBinom m : ℝ) ^ 2 := by
    exact_mod_cast hnat m
  have h16 : (16 : ℝ) ^ m = ((2 : ℝ) ^ (2 * m)) ^ 2 := by
    rw [← pow_mul, show (16 : ℝ) = (2 : ℝ) ^ 4 by norm_num, ← pow_mul]; ring_nf
  have hpos1 : (0 : ℝ) < ((4 * m + 1 : ℕ) : ℝ) := by positivity
  have hpos2 : (0 : ℝ) < ((2 : ℝ) ^ (2 * m)) ^ 2 := by positivity
  rw [div_pow, div_le_div_iff₀ hpos1 hpos2, one_mul, ← h16]
  linarith

theorem gw_cone_chord_angle_identity {d : ℕ} (κ : ℝ) (μ_hat u₁ u₂ : Fin d → ℝ)
    (hμ : p3NormSq μ_hat = 1) (hu₁ : p3NormSq u₁ = 1) (hu₂ : p3NormSq u₂ = 1)
    (ho₁ : p3Dot u₁ μ_hat = 0) (ho₂ : p3Dot u₂ μ_hat = 0) :
    p3NormSq (coneUnit κ μ_hat u₁) = 1 ∧
    p3NormSq (coneUnit κ μ_hat u₂) = 1 ∧
    1 - p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) =
      p3NormSq (fun i => u₁ i - u₂ i) / (2 * (κ ^ 2 + 1)) ∧
    Real.cos (2 * Real.arcsin (p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1)))) =
      p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) ∧
    2 * Real.arcsin (p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1))) / Real.pi ≤
      p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1)) := by
  have hk_pos : 0 < κ ^ 2 + 1 := by positivity
  have hsqk : (Real.sqrt (κ ^ 2 + 1)) ^ 2 = κ ^ 2 + 1 := Real.sq_sqrt hk_pos.le
  have hdot_cone : ∀ v₁ v₂ : Fin d → ℝ, p3Dot v₁ μ_hat = 0 → p3Dot v₂ μ_hat = 0 →
      p3Dot (coneUnit κ μ_hat v₁) (coneUnit κ μ_hat v₂) =
        (κ ^ 2 + p3Dot v₁ v₂) / (κ ^ 2 + 1) := by
    intro v₁ v₂ hv₁ hv₂
    have hμv : ∀ v : Fin d → ℝ, p3Dot v μ_hat = 0 → p3Dot μ_hat v = 0 := by
      intro v hv
      simpa [p3Dot, mul_comm] using hv
    unfold coneUnit p3Dot
    calc ∑ i : Fin d, (κ * μ_hat i + v₁ i) / Real.sqrt (κ ^ 2 + 1) *
            ((κ * μ_hat i + v₂ i) / Real.sqrt (κ ^ 2 + 1))
        = (∑ i : Fin d, (κ ^ 2 * (μ_hat i * μ_hat i) + κ * (μ_hat i * v₂ i) +
            κ * (v₁ i * μ_hat i) + v₁ i * v₂ i)) / (Real.sqrt (κ ^ 2 + 1)) ^ 2 := by
          rw [p3_sum_div]
          refine Finset.sum_congr rfl fun i _ => ?_; ring
      _ = (κ ^ 2 * p3NormSq μ_hat + κ * p3Dot μ_hat v₂ + κ * p3Dot v₁ μ_hat + p3Dot v₁ v₂) /
            (κ ^ 2 + 1) := by
          rw [hsqk, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
              ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
          rfl
      _ = (κ ^ 2 + p3Dot v₁ v₂) / (κ ^ 2 + 1) := by
          rw [hμ, hv₁, hμv v₂ hv₂]; ring
  have hn₁ : p3NormSq (coneUnit κ μ_hat u₁) = 1 := by
    unfold p3NormSq
    rw [hdot_cone u₁ u₁ ho₁ ho₁]
    have : p3Dot u₁ u₁ = 1 := hu₁
    rw [this]; field_simp [hk_pos.ne']
  have hn₂ : p3NormSq (coneUnit κ μ_hat u₂) = 1 := by
    unfold p3NormSq
    rw [hdot_cone u₂ u₂ ho₂ ho₂]
    have : p3Dot u₂ u₂ = 1 := hu₂
    rw [this]; field_simp [hk_pos.ne']
  have hdiff_sq : p3NormSq (fun i => u₁ i - u₂ i) = 2 - 2 * p3Dot u₁ u₂ := by
    unfold p3NormSq p3Dot
    calc ∑ i : Fin d, (u₁ i - u₂ i) * (u₁ i - u₂ i)
        = (∑ i : Fin d, u₁ i * u₁ i) - 2 * (∑ i : Fin d, u₁ i * u₂ i) +
            (∑ i : Fin d, u₂ i * u₂ i) := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_; ring
      _ = 2 - 2 * ∑ i : Fin d, u₁ i * u₂ i := by
          have h1 : ∑ i : Fin d, u₁ i * u₁ i = 1 := hu₁
          have h2 : ∑ i : Fin d, u₂ i * u₂ i = 1 := hu₂
          linarith
  have hchord : 1 - p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) =
      p3NormSq (fun i => u₁ i - u₂ i) / (2 * (κ ^ 2 + 1)) := by
    rw [hdot_cone u₁ u₂ ho₁ ho₂, hdiff_sq]
    field_simp [hk_pos.ne']; ring
  set x := p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1))
  have hx_nn : 0 ≤ x := div_nonneg (p3Norm_nonneg _) (by positivity)
  have hdot_le : -1 ≤ p3Dot u₁ u₂ := by
    have hcs := p3Dot_abs_le u₁ u₂
    have hn1 : p3Norm u₁ = 1 := by unfold p3Norm; rw [hu₁, Real.sqrt_one]
    have hn2 : p3Norm u₂ = 1 := by unfold p3Norm; rw [hu₂, Real.sqrt_one]
    rw [hn1, hn2, mul_one] at hcs
    linarith [neg_abs_le (p3Dot u₁ u₂)]
  have hδ_le : p3Norm (fun i => u₁ i - u₂ i) ≤ 2 := by
    have hle4 : p3NormSq (fun i => u₁ i - u₂ i) ≤ 2 ^ 2 := by linarith
    calc p3Norm (fun i => u₁ i - u₂ i) = Real.sqrt (p3NormSq (fun i => u₁ i - u₂ i)) := rfl
      _ ≤ Real.sqrt (2 ^ 2) := Real.sqrt_le_sqrt hle4
      _ = 2 := Real.sqrt_sq (by norm_num)
  have hsqrtk_ge : 1 ≤ Real.sqrt (κ ^ 2 + 1) := by
    calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ ≤ Real.sqrt (κ ^ 2 + 1) := Real.sqrt_le_sqrt (by nlinarith)
  have hx_le1 : x ≤ 1 := by
    rw [div_le_one (by positivity)]
    linarith
  have hcos : Real.cos (2 * Real.arcsin x) = p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) := by
    rw [Real.cos_two_mul', Real.sin_arcsin (by linarith) hx_le1]
    have hcos_sq : Real.cos (Real.arcsin x) ^ 2 = 1 - x ^ 2 := by
      have := Real.sin_sq_add_cos_sq (Real.arcsin x)
      rw [Real.sin_arcsin (by linarith) hx_le1] at this
      linarith
    have hx_sq : x ^ 2 = p3NormSq (fun i => u₁ i - u₂ i) / (4 * (κ ^ 2 + 1)) := by
      dsimp only [x]
      rw [div_pow, p3Norm_sq, mul_pow, hsqk]
      ring
    have h2x : 2 * x ^ 2 = p3NormSq (fun i => u₁ i - u₂ i) / (2 * (κ ^ 2 + 1)) := by
      rw [hx_sq]; field_simp [hk_pos.ne']; ring
    linarith [hchord, hcos_sq, h2x]
  have harcsin_le : 2 * Real.arcsin x / Real.pi ≤ x := by
    have hπ : 0 < Real.pi := Real.pi_pos
    have hy0 : 0 ≤ Real.pi / 2 * x := by positivity
    have hy1 : Real.pi / 2 * x ≤ Real.pi / 2 := by nlinarith
    have hsin := Real.mul_le_sin hy0 hy1
    have hsin' : x ≤ Real.sin (Real.pi / 2 * x) := by
      have hcancel : 2 / Real.pi * (Real.pi / 2 * x) = x := by field_simp [hπ.ne']
      linarith
    have ha : Real.arcsin x ≤ Real.pi / 2 * x :=
      (Real.arcsin_le_iff_le_sin ⟨by linarith, hx_le1⟩ ⟨by linarith, hy1⟩).mpr hsin'
    rw [div_le_iff₀ hπ]
    linarith
  exact ⟨hn₁, hn₂, hchord, hcos, harcsin_le⟩

theorem gw_norm_blindness_reversal_and_decay {k : ℕ} (E : Fin k → ℝ)
    (hE : ∀ m : Fin k, 0 < E m) :
    (∃ q k_star k_rival : Fin 2 → ℝ,
      p3NormSq q = 1 ∧ 0 < p3NormSq k_star ∧ 0 < p3NormSq k_rival ∧
      p3Dot q k_rival < p3Dot q k_star ∧
      p3Dot q k_star / p3Norm k_star < p3Dot q k_rival / p3Norm k_rival) ∧
    Filter.Tendsto (fun B : ℕ => ∑ m : Fin k, Real.exp (-(B : ℝ) * E m))
      Filter.atTop (nhds 0) := by
  constructor
  · refine ⟨![1, 0], ![3, 4], ![1, 0], ?_, ?_, ?_, ?_, ?_⟩
    · simp [p3NormSq, p3Dot, Fin.sum_univ_two]
    · norm_num [p3NormSq, p3Dot, Fin.sum_univ_two]
    · norm_num [p3NormSq, p3Dot, Fin.sum_univ_two]
    · norm_num [p3Dot, Fin.sum_univ_two]
    · have h1 : p3Norm (![3, 4] : Fin 2 → ℝ) = 5 := by
        unfold p3Norm p3NormSq p3Dot
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
        rw [show (3 : ℝ) * 3 + 4 * 4 = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      have h2 : p3Norm (![1, 0] : Fin 2 → ℝ) = 1 := by
        unfold p3Norm p3NormSq p3Dot
        rw [Fin.sum_univ_two]; norm_num
      rw [h1, h2]
      norm_num [p3Dot, Fin.sum_univ_two]
  · have hsum_tend : ∀ (s : Finset (Fin k)),
        Filter.Tendsto (fun B : ℕ => ∑ m ∈ s, Real.exp (-(B : ℝ) * E m)) Filter.atTop (nhds 0) := by
      intro s
      classical
      induction s using Finset.induction_on with
      | empty => simp
      | insert a s ha ih =>
        have hstep : Filter.Tendsto (fun B : ℕ => Real.exp (-(B : ℝ) * E a)) Filter.atTop (nhds 0) := by
          have hpow : (fun B : ℕ => Real.exp (-(B : ℝ) * E a)) =
              (fun B : ℕ => (Real.exp (-E a)) ^ B) := by
            ext B; rw [← Real.exp_nat_mul]; congr 1; ring
          rw [hpow]
          exact tendsto_pow_atTop_nhds_zero_of_lt_one (Real.exp_pos _).le
            (Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr (hE a)))
        simpa [Finset.sum_insert ha] using hstep.add ih
    exact hsum_tend Finset.univ

/-! ### Group 2: Cor. 1 (Query-Weighted Optimal Rank-1 Deflation Axis) -/

theorem query_weighted_axis_orthogonal_factorization {NQ NK d : ℕ}
    (wQ : Fin NQ → ℝ) (qs : Fin NQ → Fin d → ℝ)
    (wK : Fin NK → ℝ) (ks : Fin NK → Fin d → ℝ)
    (e : Fin d → ℝ) (he : p3NormSq e = 1) :
    (∑ i : Fin NQ, wQ i * p3NormSq (perpComponent (qs i) e)) *
      (∑ j : Fin NK, wK j * p3NormSq (perpComponent (ks j) e)) =
      queryWeightedObj (secondMomentMat wQ qs) (secondMomentMat wK ks) e := by
  have hsingle : ∀ {N : ℕ} (w : Fin N → ℝ) (xs : Fin N → Fin d → ℝ),
      (∑ i : Fin N, w i * p3NormSq (perpComponent (xs i) e)) =
        Matrix.trace (secondMomentMat w xs) - quadForm (secondMomentMat w xs) e := by
    intro N w xs
    have hperp : ∀ x : Fin d → ℝ, p3NormSq (perpComponent x e) = p3NormSq x - (p3Dot x e) ^ 2 := by
      intro x
      unfold perpComponent p3NormSq p3Dot
      calc ∑ c : Fin d, (x c - (∑ a : Fin d, x a * e a) * e c) *
              (x c - (∑ a : Fin d, x a * e a) * e c)
          = (∑ c : Fin d, x c * x c) -
            2 * (∑ a : Fin d, x a * e a) * (∑ c : Fin d, x c * e c) +
            (∑ a : Fin d, x a * e a) ^ 2 * (∑ c : Fin d, e c * e c) := by
            have h1 : 2 * (∑ a : Fin d, x a * e a) * (∑ c : Fin d, x c * e c) =
                ∑ c : Fin d, 2 * (∑ a : Fin d, x a * e a) * (x c * e c) := Finset.mul_sum _ _ _
            have h2 : (∑ a : Fin d, x a * e a) ^ 2 * (∑ c : Fin d, e c * e c) =
                ∑ c : Fin d, (∑ a : Fin d, x a * e a) ^ 2 * (e c * e c) := Finset.mul_sum _ _ _
            rw [h1, h2, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun c _ => ?_; ring
        _ = (∑ c : Fin d, x c * x c) - (∑ a : Fin d, x a * e a) ^ 2 := by
            have he' : ∑ c : Fin d, e c * e c = 1 := he
            rw [he']; ring
    have htr : Matrix.trace (secondMomentMat w xs) = ∑ i : Fin N, w i * p3NormSq (xs i) := by
      simp only [Matrix.trace, Matrix.diag, secondMomentMat, Matrix.of_apply, p3NormSq, p3Dot]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_; ring
    have hqf : quadForm (secondMomentMat w xs) e = ∑ i : Fin N, w i * (p3Dot (xs i) e) ^ 2 := by
      unfold quadForm secondMomentMat p3Dot
      simp only [Matrix.of_apply]
      calc ∑ a : Fin d, ∑ b : Fin d, e a * (∑ i : Fin N, w i * xs i a * xs i b) * e b
          = ∑ a : Fin d, ∑ b : Fin d, ∑ i : Fin N, w i * (xs i a * e a) * (xs i b * e b) := by
            refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = ∑ i : Fin N, ∑ a : Fin d, ∑ b : Fin d, w i * (xs i a * e a) * (xs i b * e b) := by
            calc ∑ a : Fin d, ∑ b : Fin d, ∑ i : Fin N, w i * (xs i a * e a) * (xs i b * e b)
                = ∑ a : Fin d, ∑ i : Fin N, ∑ b : Fin d, w i * (xs i a * e a) * (xs i b * e b) :=
                  Finset.sum_congr rfl fun _ _ => Finset.sum_comm
              _ = ∑ i : Fin N, ∑ a : Fin d, ∑ b : Fin d, w i * (xs i a * e a) * (xs i b * e b) :=
                  Finset.sum_comm
        _ = ∑ i : Fin N, w i * (∑ a : Fin d, xs i a * e a) ^ 2 := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [sq, Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun b _ => ?_; ring
    rw [htr, hqf, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hperp, mul_sub]
  unfold queryWeightedObj
  rw [hsingle wQ qs, hsingle wK ks]

theorem query_weighted_axis_beats_key_only_witness :
    ∃ (SigQ SigK : Matrix (Fin 2) (Fin 2) ℝ) (e_opt e_pc1 : Fin 2 → ℝ),
      SigQᵀ = SigQ ∧ SigKᵀ = SigK ∧
      (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigQ v) ∧
      (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigK v) ∧
      p3NormSq e_opt = 1 ∧ p3NormSq e_pc1 = 1 ∧
      (∀ v : Fin 2 → ℝ, p3NormSq v = 1 → quadForm SigK v ≤ quadForm SigK e_pc1) ∧
      queryWeightedObj SigQ SigK e_opt < queryWeightedObj SigQ SigK e_pc1 := by
  refine ⟨!![1, 0; 0, 10], !![10, 0; 0, 8], ![0, 1], ![1, 0], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> norm_num
  · ext i j; fin_cases i <;> fin_cases j <;> norm_num
  · intro v
    simp only [quadForm, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one]
    nlinarith [sq_nonneg (v 0), sq_nonneg (v 1)]
  · intro v
    simp only [quadForm, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one]
    nlinarith [sq_nonneg (v 0), sq_nonneg (v 1)]
  · norm_num [p3NormSq, p3Dot, Fin.sum_univ_two]
  · norm_num [p3NormSq, p3Dot, Fin.sum_univ_two]
  · intro v hv
    simp only [p3NormSq, p3Dot, Fin.sum_univ_two] at hv
    simp only [quadForm, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one]
    nlinarith
  · norm_num [queryWeightedObj, Matrix.trace, Matrix.diag, quadForm, Fin.sum_univ_two]

/-! ### Group 3: Thm. 2 (Sign-Rank Spectrum, Gale Polytope, Moment-Curve Collapse & Mills Ratio) -/

theorem forster_k_subset_gram_eigenvalues (N : ℕ) (k M : ℝ)
    (hN : 2 ≤ N) (hM : 0 < M) (hNeq : (N : ℝ) ≠ 2 * k) :
    (∀ j : Fin N,
      (forsterKSubsetGram N k M).mulVec (fun _ => 1) j =
        (M * ((N : ℝ) - 2 * k) ^ 2 / (N : ℝ)) * 1) ∧
    (∀ (v : Fin N → ℝ), (∑ i : Fin N, v i = 0) → ∀ j : Fin N,
      (forsterKSubsetGram N k M).mulVec v j =
        (4 * M * k * ((N : ℝ) - k) / ((N : ℝ) * ((N : ℝ) - 1))) * v j) ∧
    Real.sqrt (M * (N : ℝ) / (M * ((N : ℝ) - 2 * k) ^ 2 / (N : ℝ))) =
      (N : ℝ) / |(N : ℝ) - 2 * k| := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by positivity
  have hNm1_pos : (0 : ℝ) < (N : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    linarith
  set coff := M * (((N : ℝ) - 2 * k) ^ 2 - (N : ℝ)) / ((N : ℝ) * ((N : ℝ) - 1))
  have hmul : ∀ (v : Fin N → ℝ) (j : Fin N),
      (forsterKSubsetGram N k M).mulVec v j =
        (M - coff) * v j + coff * ∑ i : Fin N, v i := by
    intro v j
    simp only [Matrix.mulVec, dotProduct, forsterKSubsetGram, Matrix.of_apply]
    have hsplit : ∀ i : Fin N,
        (if j = i then M else coff) * v i = (if i = j then (M - coff) * v i else 0) + coff * v i := by
      intro i
      by_cases hji : j = i
      · subst hji; simp; ring
      · have hij : i ≠ j := Ne.symm hji
        simp [hji, hij]
    change ∑ i : Fin N, (if j = i then M else coff) * v i = _
    simp_rw [hsplit, Finset.sum_add_distrib]
    rw [Finset.sum_ite_eq' Finset.univ j (fun i => (M - coff) * v i), ← Finset.mul_sum]
    simp only [Finset.mem_univ, ↓reduceIte]
  refine ⟨?_, ?_, ?_⟩
  · intro j
    rw [hmul (fun _ => 1) j]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    dsimp only [coff]
    field_simp [hN_pos.ne', hNm1_pos.ne']
    ring
  · intro v hv j
    rw [hmul v j, hv, mul_zero, add_zero]
    congr 1
    dsimp only [coff]
    field_simp [hN_pos.ne', hNm1_pos.ne']
    ring
  · have hne : (N : ℝ) - 2 * k ≠ 0 := sub_ne_zero.mpr hNeq
    have hsimp : M * (N : ℝ) / (M * ((N : ℝ) - 2 * k) ^ 2 / (N : ℝ)) =
        ((N : ℝ) / |(N : ℝ) - 2 * k|) ^ 2 := by
      rw [div_pow, sq_abs]
      field_simp [hM.ne', hN_pos.ne', hne]
    rw [hsimp, Real.sqrt_sq (div_nonneg hN_pos.le (abs_nonneg _))]

theorem gale_cyclic_polytope_realizability {N : ℕ} (t : Fin N → ℝ)
    (ht : Function.Injective t) (S : Finset (Fin N)) :
    (∀ j : Fin N, j ∈ S → galePoly t S (t j) = 0) ∧
    (∀ j : Fin N, j ∉ S → galePoly t S (t j) < 0) ∧
    ∃ τ : ℝ, (∀ j : Fin N, j ∈ S → τ < galePoly t S (t j)) ∧
      (∀ j : Fin N, j ∉ S → galePoly t S (t j) < τ) := by
  have hmem : ∀ j : Fin N, j ∈ S → galePoly t S (t j) = 0 := by
    intro j hj
    unfold galePoly
    have h0 : (∏ i ∈ S, (t j - t i) ^ 2) = 0 :=
      Finset.prod_eq_zero hj (by simp)
    rw [h0, neg_zero]
  have hnmem : ∀ j : Fin N, j ∉ S → galePoly t S (t j) < 0 := by
    intro j hj
    unfold galePoly
    have hpos : 0 < ∏ i ∈ S, (t j - t i) ^ 2 := by
      refine Finset.prod_pos fun i hi => ?_
      have hne : t j ≠ t i := fun h => hj (ht h ▸ hi)
      exact sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    linarith
  refine ⟨hmem, hnmem, ?_⟩
  by_cases hSc : (Sᶜ : Finset (Fin N)).Nonempty
  · set m := (Sᶜ : Finset (Fin N)).sup' hSc (fun j => galePoly t S (t j))
    have hm_neg : m < 0 := by
      rw [Finset.sup'_lt_iff]
      intro j hj
      exact hnmem j (Finset.mem_compl.mp hj)
    refine ⟨m / 2, ?_, ?_⟩
    · intro j hj; rw [hmem j hj]; linarith
    · intro j hj
      have hle : galePoly t S (t j) ≤ m :=
        Finset.le_sup' (fun i => galePoly t S (t i)) (Finset.mem_compl.mpr hj)
      linarith
  · refine ⟨-1, ?_, ?_⟩
    · intro j hj; rw [hmem j hj]; norm_num
    · intro j hj
      exact absurd ⟨j, Finset.mem_compl.mpr hj⟩ hSc

private lemma dd4_lagrange_eq (f : ℝ → ℝ) (s1 s2 s3 s4 s5 : ℝ)
    (h12 : s1 ≠ s2) (h13 : s1 ≠ s3) (h14 : s1 ≠ s4) (h15 : s1 ≠ s5)
    (h23 : s2 ≠ s3) (h24 : s2 ≠ s4) (h25 : s2 ≠ s5)
    (h34 : s3 ≠ s4) (h35 : s3 ≠ s5) (h45 : s4 ≠ s5) :
    let d1 := fun a b => (f b - f a) / (b - a)
    let d2 := fun a b c => (d1 b c - d1 a b) / (c - a)
    let d3 := fun a b c d => (d2 b c d - d2 a b c) / (d - a)
    (d3 s2 s3 s4 s5 - d3 s1 s2 s3 s4) / (s5 - s1) = divDiff4 f s1 s2 s3 s4 s5 := by
  have hd2 : ∀ a b c : ℝ, a ≠ b → a ≠ c → b ≠ c →
      ((f c - f b) / (c - b) - (f b - f a) / (b - a)) / (c - a) =
        f a / ((a - b) * (a - c)) + f b / ((b - a) * (b - c)) + f c / ((c - a) * (c - b)) := by
    intro a b c hab hac hbc
    have hba := sub_ne_zero.mpr (Ne.symm hab)
    have hca := sub_ne_zero.mpr (Ne.symm hac)
    have hcb := sub_ne_zero.mpr (Ne.symm hbc)
    have hab' := sub_ne_zero.mpr hab
    have hac' := sub_ne_zero.mpr hac
    have hbc' := sub_ne_zero.mpr hbc
    field_simp [hab', hac', hbc', hba, hca, hcb]
    ring
  have hd3 : ∀ a b c d : ℝ, a ≠ b → a ≠ c → a ≠ d → b ≠ c → b ≠ d → c ≠ d →
      (((f d - f c) / (d - c) - (f c - f b) / (c - b)) / (d - b) -
       ((f c - f b) / (c - b) - (f b - f a) / (b - a)) / (c - a)) / (d - a) =
        f a / ((a - b) * (a - c) * (a - d)) + f b / ((b - a) * (b - c) * (b - d)) +
        f c / ((c - a) * (c - b) * (c - d)) + f d / ((d - a) * (d - b) * (d - c)) := by
    intro a b c d hab hac had hbc hbd hcd
    rw [hd2 b c d hbc hbd hcd, hd2 a b c hab hac hbc]
    have h1 : f a / ((a - b) * (a - c)) / (d - a) = -(f a / ((a - b) * (a - c) * (a - d))) := by
      have := sub_ne_zero.mpr had; have := sub_ne_zero.mpr (Ne.symm had)
      have := sub_ne_zero.mpr hab; have := sub_ne_zero.mpr hac
      field_simp; ring
    have h2 : (f b / ((b - c) * (b - d)) - f b / ((b - a) * (b - c))) / (d - a) =
        f b / ((b - a) * (b - c) * (b - d)) := by
      have := sub_ne_zero.mpr had; have := sub_ne_zero.mpr (Ne.symm had)
      have := sub_ne_zero.mpr (Ne.symm hab); have := sub_ne_zero.mpr hbc
      have := sub_ne_zero.mpr hbd
      field_simp; ring
    have h3 : (f c / ((c - b) * (c - d)) - f c / ((c - a) * (c - b))) / (d - a) =
        f c / ((c - a) * (c - b) * (c - d)) := by
      have := sub_ne_zero.mpr had; have := sub_ne_zero.mpr (Ne.symm had)
      have := sub_ne_zero.mpr (Ne.symm hac); have := sub_ne_zero.mpr (Ne.symm hbc)
      have := sub_ne_zero.mpr hcd
      field_simp; ring
    have h4 : f d / ((d - b) * (d - c)) / (d - a) = f d / ((d - a) * (d - b) * (d - c)) := by
      have := sub_ne_zero.mpr (Ne.symm had); have := sub_ne_zero.mpr (Ne.symm hbd)
      have := sub_ne_zero.mpr (Ne.symm hcd)
      field_simp
    linarith [h1, h2, h3, h4,
      (show (f b / ((b - c) * (b - d)) + f c / ((c - b) * (c - d)) + f d / ((d - b) * (d - c)) -
        (f a / ((a - b) * (a - c)) + f b / ((b - a) * (b - c)) + f c / ((c - a) * (c - b)))) / (d - a) =
        -(f a / ((a - b) * (a - c)) / (d - a)) +
        (f b / ((b - c) * (b - d)) - f b / ((b - a) * (b - c))) / (d - a) +
        (f c / ((c - b) * (c - d)) - f c / ((c - a) * (c - b))) / (d - a) +
        f d / ((d - b) * (d - c)) / (d - a) by ring)]
  dsimp only
  rw [hd3 s2 s3 s4 s5 h23 h24 h25 h34 h35 h45, hd3 s1 s2 s3 s4 h12 h13 h14 h23 h24 h34]
  unfold divDiff4
  have g1 : f s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4)) / (s5 - s1) =
      -(f s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4) * (s1 - s5))) := by
    have := sub_ne_zero.mpr h15; have := sub_ne_zero.mpr (Ne.symm h15)
    have := sub_ne_zero.mpr h12; have := sub_ne_zero.mpr h13; have := sub_ne_zero.mpr h14
    field_simp; ring
  have g2 : (f s2 / ((s2 - s3) * (s2 - s4) * (s2 - s5)) -
      f s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4))) / (s5 - s1) =
      f s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4) * (s2 - s5)) := by
    have := sub_ne_zero.mpr h15; have := sub_ne_zero.mpr (Ne.symm h15)
    have := sub_ne_zero.mpr (Ne.symm h12); have := sub_ne_zero.mpr h23
    have := sub_ne_zero.mpr h24; have := sub_ne_zero.mpr h25
    field_simp; ring
  have g3 : (f s3 / ((s3 - s2) * (s3 - s4) * (s3 - s5)) -
      f s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4))) / (s5 - s1) =
      f s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4) * (s3 - s5)) := by
    have := sub_ne_zero.mpr h15; have := sub_ne_zero.mpr (Ne.symm h15)
    have := sub_ne_zero.mpr (Ne.symm h13); have := sub_ne_zero.mpr (Ne.symm h23)
    have := sub_ne_zero.mpr h34; have := sub_ne_zero.mpr h35
    field_simp; ring
  have g4 : (f s4 / ((s4 - s2) * (s4 - s3) * (s4 - s5)) -
      f s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3))) / (s5 - s1) =
      f s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3) * (s4 - s5)) := by
    have := sub_ne_zero.mpr h15; have := sub_ne_zero.mpr (Ne.symm h15)
    have := sub_ne_zero.mpr (Ne.symm h14); have := sub_ne_zero.mpr (Ne.symm h24)
    have := sub_ne_zero.mpr (Ne.symm h34); have := sub_ne_zero.mpr h45
    field_simp; ring
  have g5 : f s5 / ((s5 - s2) * (s5 - s3) * (s5 - s4)) / (s5 - s1) =
      f s5 / ((s5 - s1) * (s5 - s2) * (s5 - s3) * (s5 - s4)) := by
    have := sub_ne_zero.mpr (Ne.symm h15); have := sub_ne_zero.mpr (Ne.symm h25)
    have := sub_ne_zero.mpr (Ne.symm h35); have := sub_ne_zero.mpr (Ne.symm h45)
    field_simp
  linarith [g1, g2, g3, g4, g5,
    (show (f s2 / ((s2 - s3) * (s2 - s4) * (s2 - s5)) + f s3 / ((s3 - s2) * (s3 - s4) * (s3 - s5)) +
      f s4 / ((s4 - s2) * (s4 - s3) * (s4 - s5)) + f s5 / ((s5 - s2) * (s5 - s3) * (s5 - s4)) -
      (f s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4)) + f s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4)) +
       f s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4)) + f s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3)))) /
      (s5 - s1) =
      -(f s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4)) / (s5 - s1)) +
      (f s2 / ((s2 - s3) * (s2 - s4) * (s2 - s5)) - f s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4))) / (s5 - s1) +
      (f s3 / ((s3 - s2) * (s3 - s4) * (s3 - s5)) - f s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4))) / (s5 - s1) +
      (f s4 / ((s4 - s2) * (s4 - s3) * (s4 - s5)) - f s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3))) / (s5 - s1) +
      f s5 / ((s5 - s2) * (s5 - s3) * (s5 - s4)) / (s5 - s1) by ring)]

theorem moment_curve_r4_margin_collapse
    (c0 c1 c2 c3 u4 s1 s2 s3 s4 s5 γ : ℝ) (N : ℕ)
    (hord : s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5)
    (hu4 : |u4| ≤ 1) (hγ : 0 ≤ γ) (hN : 5 ≤ N)
    (hL : s5 - s1 ≤ 8 / ((N : ℝ) - 4))
    (h1 : quarticPoly c0 c1 c2 c3 u4 s1 ≤ -γ)
    (h2 : γ ≤ quarticPoly c0 c1 c2 c3 u4 s2)
    (h3 : quarticPoly c0 c1 c2 c3 u4 s3 ≤ -γ)
    (h4 : γ ≤ quarticPoly c0 c1 c2 c3 u4 s4)
    (h5 : quarticPoly c0 c1 c2 c3 u4 s5 ≤ -γ) :
    divDiff4 (quarticPoly c0 c1 c2 c3 u4) s1 s2 s3 s4 s5 = u4 / 2 ∧
    γ ≤ (s5 - s1) ^ 4 / 10 ∧
    γ ≤ (4096 / 10 : ℝ) / ((N : ℝ) - 4) ^ 4 := by
  rcases hord with ⟨h12, h23, h34, h45⟩
  have h13 : s1 < s3 := lt_trans h12 h23
  have h14 : s1 < s4 := lt_trans h13 h34
  have h15 : s1 < s5 := lt_trans h14 h45
  have h24 : s2 < s4 := lt_trans h23 h34
  have h25 : s2 < s5 := lt_trans h24 h45
  have h35 : s3 < s5 := lt_trans h34 h45
  have hdd_eq : divDiff4 (quarticPoly c0 c1 c2 c3 u4) s1 s2 s3 s4 s5 = u4 / 2 := by
    rw [← dd4_lagrange_eq (quarticPoly c0 c1 c2 c3 u4) s1 s2 s3 s4 s5
      h12.ne h13.ne h14.ne h15.ne h23.ne h24.ne h25.ne h34.ne h35.ne h45.ne]
    dsimp only
    have step1 : ∀ a b : ℝ, a ≠ b →
        (quarticPoly c0 c1 c2 c3 u4 b - quarticPoly c0 c1 c2 c3 u4 a) / (b - a) =
          c1 + c2 * (b + a) + c3 * (b ^ 2 + b * a + a ^ 2) +
          (1 / 2 : ℝ) * u4 * (b ^ 3 + b ^ 2 * a + b * a ^ 2 + a ^ 3) := by
      intro a b hab
      unfold quarticPoly
      have hba : b - a ≠ 0 := sub_ne_zero.mpr (Ne.symm hab)
      field_simp [hba]; ring
    have step2 : ∀ a b c : ℝ, a ≠ b → b ≠ c → a ≠ c →
        ((quarticPoly c0 c1 c2 c3 u4 c - quarticPoly c0 c1 c2 c3 u4 b) / (c - b) -
         (quarticPoly c0 c1 c2 c3 u4 b - quarticPoly c0 c1 c2 c3 u4 a) / (b - a)) / (c - a) =
          c2 + c3 * (a + b + c) +
          (1 / 2 : ℝ) * u4 * (a ^ 2 + b ^ 2 + c ^ 2 + a * b + b * c + c * a) := by
      intro a b c hab hbc hac
      rw [step1 b c hbc, step1 a b hab]
      have hca : c - a ≠ 0 := sub_ne_zero.mpr (Ne.symm hac)
      field_simp [hca]; ring
    have step3 : ∀ a b c d : ℝ, a ≠ b → b ≠ c → c ≠ d → a ≠ c → b ≠ d → a ≠ d →
        (((quarticPoly c0 c1 c2 c3 u4 d - quarticPoly c0 c1 c2 c3 u4 c) / (d - c) -
          (quarticPoly c0 c1 c2 c3 u4 c - quarticPoly c0 c1 c2 c3 u4 b) / (c - b)) / (d - b) -
         ((quarticPoly c0 c1 c2 c3 u4 c - quarticPoly c0 c1 c2 c3 u4 b) / (c - b) -
          (quarticPoly c0 c1 c2 c3 u4 b - quarticPoly c0 c1 c2 c3 u4 a) / (b - a)) / (c - a)) / (d - a) =
          c3 + (1 / 2 : ℝ) * u4 * (a + b + c + d) := by
      intro a b c d hab hbc hcd hac hbd had
      rw [step2 b c d hbc hcd hbd, step2 a b c hab hbc hac]
      have hda : d - a ≠ 0 := sub_ne_zero.mpr (Ne.symm had)
      field_simp [hda]; ring
    rw [step3 s2 s3 s4 s5 h23.ne h34.ne h45.ne h24.ne h35.ne h25.ne,
        step3 s1 s2 s3 s4 h12.ne h23.ne h34.ne h13.ne h24.ne h14.ne]
    have h51 : s5 - s1 ≠ 0 := sub_ne_zero.mpr (Ne.symm h15.ne)
    field_simp [h51]; ring
  set L := s5 - s1
  have hL_pos : 0 < L := sub_pos.mpr h15
  have hprod4 : ∀ a b c d : ℝ, 0 < a → a ≤ L → 0 < b → b ≤ L → 0 < c → c ≤ L → 0 < d → d ≤ L →
      0 < a * b * c * d ∧ a * b * c * d ≤ L ^ 4 := by
    intro a b c d ha haL hb hbL hc hcL hd hdL
    refine ⟨by positivity, ?_⟩
    have h1 : a * b ≤ L * L := mul_le_mul haL hbL hb.le hL_pos.le
    have h2 : a * b * c ≤ L * L * L := mul_le_mul h1 hcL hc.le (by positivity)
    have h3 : a * b * c * d ≤ L * L * L * L := mul_le_mul h2 hdL hd.le (by positivity)
    simpa [pow_succ, mul_assoc] using h3
  set Q := quarticPoly c0 c1 c2 c3 u4
  have hneg_dd : 5 * γ / L ^ 4 ≤ -(divDiff4 Q s1 s2 s3 s4 s5) := by
    have hd1 := hprod4 (s2 - s1) (s3 - s1) (s4 - s1) (s5 - s1)
      (by linarith) (by linarith) (by linarith) (by linarith)
      (by linarith) (by linarith) (by linarith) (by linarith)
    have hd2 := hprod4 (s2 - s1) (s3 - s2) (s4 - s2) (s5 - s2)
      (by linarith) (by linarith) (by linarith) (by linarith)
      (by linarith) (by linarith) (by linarith) (by linarith)
    have hd3 := hprod4 (s3 - s1) (s3 - s2) (s4 - s3) (s5 - s3)
      (by linarith) (by linarith) (by linarith) (by linarith)
      (by linarith) (by linarith) (by linarith) (by linarith)
    have hd4 := hprod4 (s4 - s1) (s4 - s2) (s4 - s3) (s5 - s4)
      (by linarith) (by linarith) (by linarith) (by linarith)
      (by linarith) (by linarith) (by linarith) (by linarith)
    have hd5 := hprod4 (s5 - s1) (s5 - s2) (s5 - s3) (s5 - s4)
      (by linarith) (by linarith) (by linarith) (by linarith)
      (by linarith) (by linarith) (by linarith) (by linarith)
    have ht1 : γ / L ^ 4 ≤ -(Q s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4) * (s1 - s5))) := by
      have heq : -(Q s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4) * (s1 - s5))) =
          (-Q s1) / ((s2 - s1) * (s3 - s1) * (s4 - s1) * (s5 - s1)) := by ring
      rw [heq]
      exact (div_le_div_of_nonneg_left hγ hd1.1 hd1.2).trans
        (div_le_div_of_nonneg_right (by linarith) hd1.1.le)
    have ht2 : γ / L ^ 4 ≤ -(Q s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4) * (s2 - s5))) := by
      have hden : (s2 - s1) * (s2 - s3) * (s2 - s4) * (s2 - s5) =
          -((s2 - s1) * (s3 - s2) * (s4 - s2) * (s5 - s2)) := by ring
      rw [hden, div_neg, neg_neg]
      exact (div_le_div_of_nonneg_left hγ hd2.1 hd2.2).trans
        (div_le_div_of_nonneg_right h2 hd2.1.le)
    have ht3 : γ / L ^ 4 ≤ -(Q s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4) * (s3 - s5))) := by
      have heq : -(Q s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4) * (s3 - s5))) =
          (-Q s3) / ((s3 - s1) * (s3 - s2) * (s4 - s3) * (s5 - s3)) := by ring
      rw [heq]
      exact (div_le_div_of_nonneg_left hγ hd3.1 hd3.2).trans
        (div_le_div_of_nonneg_right (by linarith) hd3.1.le)
    have ht4 : γ / L ^ 4 ≤ -(Q s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3) * (s4 - s5))) := by
      have hden : (s4 - s1) * (s4 - s2) * (s4 - s3) * (s4 - s5) =
          -((s4 - s1) * (s4 - s2) * (s4 - s3) * (s5 - s4)) := by ring
      rw [hden, div_neg, neg_neg]
      exact (div_le_div_of_nonneg_left hγ hd4.1 hd4.2).trans
        (div_le_div_of_nonneg_right h4 hd4.1.le)
    have ht5 : γ / L ^ 4 ≤ -(Q s5 / ((s5 - s1) * (s5 - s2) * (s5 - s3) * (s5 - s4))) := by
      have heq : -(Q s5 / ((s5 - s1) * (s5 - s2) * (s5 - s3) * (s5 - s4))) =
          (-Q s5) / ((s5 - s1) * (s5 - s2) * (s5 - s3) * (s5 - s4)) := by ring
      rw [heq]
      exact (div_le_div_of_nonneg_left hγ hd5.1 hd5.2).trans
        (div_le_div_of_nonneg_right (by linarith) hd5.1.le)
    unfold divDiff4
    have h5 : 5 * γ / L ^ 4 = 5 * (γ / L ^ 4) := by ring
    linarith [ht1, ht2, ht3, ht4, ht5, h5]
  have hγ_L : γ ≤ L ^ 4 / 10 := by
    rw [hdd_eq] at hneg_dd
    have hu4_lb : -1 ≤ u4 := (abs_le.mp hu4).1
    have h1 : 5 * γ / L ^ 4 ≤ 1 / 2 := by linarith
    have hL4 : 0 < L ^ 4 := by positivity
    rw [div_le_iff₀ hL4] at h1
    linarith
  have hγ_N : γ ≤ (4096 / 10 : ℝ) / ((N : ℝ) - 4) ^ 4 := by
    have hN4 : (0 : ℝ) < (N : ℝ) - 4 := by
      have : (5 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
      linarith
    have hL4 : L ^ 4 ≤ (8 / ((N : ℝ) - 4)) ^ 4 := pow_le_pow_left₀ hL_pos.le hL 4
    have h4096 : (8 / ((N : ℝ) - 4)) ^ 4 / 10 = (4096 / 10 : ℝ) / ((N : ℝ) - 4) ^ 4 := by
      rw [div_pow]; norm_num; ring
    linarith
  exact ⟨hdd_eq, hγ_L, hγ_N⟩

theorem mills_ratio_deriv_lt_gaussian (u : ℝ) :
    HasDerivAt (fun x : ℝ => -(x / (x ^ 2 + 1)) * Real.exp (-(x ^ 2) / 2))
      (((u ^ 4 + 2 * u ^ 2 - 1) / (u ^ 2 + 1) ^ 2) * Real.exp (-(u ^ 2) / 2)) u ∧
    ((u ^ 4 + 2 * u ^ 2 - 1) / (u ^ 2 + 1) ^ 2) * Real.exp (-(u ^ 2) / 2) <
      Real.exp (-(u ^ 2) / 2) := by
  have hden : u ^ 2 + 1 ≠ 0 := by positivity
  constructor
  · have hq : HasDerivAt (fun x : ℝ => -(x / (x ^ 2 + 1)))
        (-(1 * (u ^ 2 + 1) - u * (2 * u)) / (u ^ 2 + 1) ^ 2) u := by
      have hd1 : HasDerivAt (fun x : ℝ => x ^ 2 + 1) (2 * u) u := by
        simpa using ((hasDerivAt_pow 2 u).add_const (1 : ℝ))
      have hdiv : HasDerivAt (fun x : ℝ => x / (x ^ 2 + 1))
          ((1 * (u ^ 2 + 1) - u * (2 * u)) / (u ^ 2 + 1) ^ 2) u :=
        (hasDerivAt_id u).div hd1 hden
      convert hdiv.neg using 1; ring
    have he : HasDerivAt (fun x : ℝ => Real.exp (-(x ^ 2) / 2))
        (Real.exp (-(u ^ 2) / 2) * (-u)) u := by
      have harg : HasDerivAt (fun x : ℝ => -(x ^ 2) / 2) (-u) u := by
        have := ((hasDerivAt_pow 2 u).neg).div_const (2 : ℝ)
        convert this using 1; ring
      exact harg.exp
    convert hq.mul he using 1
    field_simp [hden]; ring
  · have hexp : 0 < Real.exp (-(u ^ 2) / 2) := Real.exp_pos _
    have hfrac : (u ^ 4 + 2 * u ^ 2 - 1) / (u ^ 2 + 1) ^ 2 < 1 := by
      rw [div_lt_one (by positivity)]
      nlinarith
    nlinarith

/-! ### Group 4: Thm. 3 (Analytical Σ^{-1} Cross-Plane Whitening & Gauss–Markov Optimality) -/

theorem cross_plane_sigma2_inverse_and_psd (ρ : ℝ) (hρ : |ρ| < 1) :
    (sigma2Block ρ)ᵀ = sigma2Block ρ ∧
    sigma2Block ρ * sigma2BlockInv ρ = 1 ∧
    sigma2BlockInv ρ * sigma2Block ρ = 1 ∧
    (∀ x : Fin 2 → ℝ, 0 ≤ quadForm (sigma2Block ρ) x) ∧
    (∀ x : Fin 2 → ℝ, x ≠ 0 → 0 < quadForm (sigma2Block ρ) x) := by
  have h1m : 0 < 1 - ρ ^ 2 := by
    have hlt : ρ ^ 2 < 1 := by nlinarith [abs_lt.mp hρ]
    linarith
  have hsym : (sigma2Block ρ)ᵀ = sigma2Block ρ := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [sigma2Block]
  have hmul1 : sigma2Block ρ * sigma2BlockInv ρ = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [sigma2Block, sigma2BlockInv, Matrix.mul_apply, Fin.sum_univ_two] <;>
      field_simp [h1m.ne'] <;> ring
  have hmul2 : sigma2BlockInv ρ * sigma2Block ρ = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [sigma2Block, sigma2BlockInv, Matrix.mul_apply, Fin.sum_univ_two] <;>
      field_simp [h1m.ne'] <;> ring
  have hqf_eq : ∀ x : Fin 2 → ℝ,
      quadForm (sigma2Block ρ) x = (1 - ρ ^ 2) * (x 0) ^ 2 + (x 1 + ρ * x 0) ^ 2 := by
    intro x
    simp only [quadForm, sigma2Block, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    ring
  refine ⟨hsym, hmul1, hmul2, ?_, ?_⟩
  · intro x
    rw [hqf_eq x]
    exact add_nonneg (mul_nonneg h1m.le (sq_nonneg _)) (sq_nonneg _)
  · intro x hx
    rw [hqf_eq x]
    by_cases hx0 : x 0 = 0
    · have hx1 : x 1 ≠ 0 := by
        intro h1; apply hx; ext i; fin_cases i <;> assumption
      rw [hx0]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        mul_zero, zero_add, add_zero]
      exact sq_pos_of_ne_zero hx1
    · have hpos1 : 0 < (1 - ρ ^ 2) * (x 0) ^ 2 := mul_pos h1m (sq_pos_of_ne_zero hx0)
      linarith [sq_nonneg (x 1 + ρ * x 0)]

theorem gauss_markov_whitened_optimality {k n : ℕ}
    (Sig SigInv : Matrix (Fin n) (Fin n) ℝ)
    (Φ : Matrix (Fin k) (Fin n) ℝ)
    (Ginv : Matrix (Fin k) (Fin k) ℝ)
    (b : Fin k → ℝ)
    (hSigSym : Sigᵀ = Sig) (hSigInv : Sig * SigInv = 1)
    (hGinv : (Φ * SigInv * Φᵀ) * Ginv = 1)
    (hSigSpd : ∀ v : Fin n → ℝ, v ≠ 0 → 0 < p3Dot v (Sig.mulVec v)) :
    Φ.mulVec (whitenedWeight SigInv Φ Ginv b) = b ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b →
      p3Dot w (Sig.mulVec w) =
        p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) +
        p3Dot (fun i => w i - whitenedWeight SigInv Φ Ginv b i)
          (Sig.mulVec (fun i => w i - whitenedWeight SigInv Φ Ginv b i))) ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b →
      p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) ≤
        p3Dot w (Sig.mulVec w)) ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b → w ≠ whitenedWeight SigInv Φ Ginv b →
      p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) <
        p3Dot w (Sig.mulVec w)) := by
  set w0 := whitenedWeight SigInv Φ Ginv b
  have hfeas : Φ.mulVec w0 = b := by
    dsimp only [w0, whitenedWeight]
    rw [Matrix.mulVec_mulVec]
    have hassoc : Φ * (SigInv * Φᵀ * Ginv) = (Φ * SigInv * Φᵀ) * Ginv := by
      simp [Matrix.mul_assoc]
    rw [hassoc, hGinv, Matrix.one_mulVec]
  have hpyth : ∀ w : Fin n → ℝ, Φ.mulVec w = b →
      p3Dot w (Sig.mulVec w) =
        p3Dot w0 (Sig.mulVec w0) +
        p3Dot (fun i => w i - w0 i) (Sig.mulVec (fun i => w i - w0 i)) := by
    intro w hw
    set δ : Fin n → ℝ := fun i => w i - w0 i
    have hΦδ : Φ.mulVec δ = 0 := by
      have hsub : δ = w - w0 := rfl
      rw [hsub, Matrix.mulVec_sub, hw, hfeas, sub_self]
    have hSigw0 : Sig.mulVec w0 = (Φᵀ * Ginv).mulVec b := by
      dsimp only [w0, whitenedWeight]
      rw [Matrix.mulVec_mulVec]
      have hassoc : Sig * (SigInv * Φᵀ * Ginv) = (Sig * SigInv) * (Φᵀ * Ginv) := by
        simp [Matrix.mul_assoc]
      rw [hassoc, hSigInv, Matrix.one_mul]
    have hcross : p3Dot δ (Sig.mulVec w0) = 0 := by
      rw [hSigw0]
      set ν := Ginv.mulVec b
      have h1 : (Φᵀ * Ginv).mulVec b = Φᵀ.mulVec ν := by
        rw [Matrix.mulVec_mulVec]
      rw [h1]
      unfold p3Dot
      calc ∑ i : Fin n, δ i * Φᵀ.mulVec ν i
          = ∑ i : Fin n, ∑ j : Fin k, δ i * (Φ j i * ν j) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
        _ = ∑ j : Fin k, ν j * (∑ i : Fin n, Φ j i * δ i) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = ∑ j : Fin k, ν j * (Φ.mulVec δ j) := rfl
        _ = 0 := by simp [hΦδ]
    have hsym_cross : p3Dot w0 (Sig.mulVec δ) = p3Dot δ (Sig.mulVec w0) := by
      unfold p3Dot
      calc ∑ i : Fin n, w0 i * Sig.mulVec δ i
          = ∑ i : Fin n, ∑ j : Fin n, w0 i * (Sig i j * δ j) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
        _ = ∑ j : Fin n, ∑ i : Fin n, δ j * (Sigᵀ j i * w0 i) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
            simp only [Matrix.transpose_apply]; ring
        _ = ∑ j : Fin n, δ j * Sig.mulVec w0 j := by
            rw [hSigSym]
            refine Finset.sum_congr rfl fun j _ => ?_
            simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
    have hw_eq : w = w0 + δ := by ext i; dsimp only [δ]; simp
    have hSigw : Sig.mulVec w = Sig.mulVec w0 + Sig.mulVec δ := by
      rw [hw_eq, Matrix.mulVec_add]
    have hexpand : p3Dot w (Sig.mulVec w) =
        p3Dot w0 (Sig.mulVec w0) + p3Dot w0 (Sig.mulVec δ) + p3Dot δ (Sig.mulVec w0) +
        p3Dot δ (Sig.mulVec δ) := by
      rw [hw_eq, Matrix.mulVec_add]
      unfold p3Dot
      calc ∑ i : Fin n, (w0 i + δ i) * (Sig.mulVec w0 i + Sig.mulVec δ i)
          = ∑ i : Fin n, (w0 i * Sig.mulVec w0 i + w0 i * Sig.mulVec δ i +
              δ i * Sig.mulVec w0 i + δ i * Sig.mulVec δ i) := by
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = _ := by simp [Finset.sum_add_distrib]
    rw [hexpand, hsym_cross, hcross]; ring
  refine ⟨hfeas, hpyth, ?_, ?_⟩
  · intro w hw
    rw [hpyth w hw]
    by_cases hδ : (fun i => w i - w0 i) = 0
    · rw [hδ]; simp [p3Dot]
    · linarith [hSigSpd _ hδ]
  · intro w hw hne
    rw [hpyth w hw]
    have hδ : (fun i => w i - w0 i) ≠ 0 := by
      intro h0; apply hne; ext i
      have hi := congr_fun h0 i
      simp only [Pi.zero_apply] at hi
      linarith
    linarith [hSigSpd _ hδ]

/-! ### Group 5: Thm. 4 (Zero-Trig Partial-RoPE Energy Concentration & Subspace Variance) -/

theorem zero_trig_trig_omission_bounds {dr dn : ℕ}
    (q k_pre : Fin dr ⊕ Fin dn → ℝ) (Rr : Matrix (Fin dr) (Fin dr) ℝ)
    (hRr : Rrᵀ * Rr = 1) :
    |∑ i : Fin dr, q (Sum.inl i) *
        (Rr.mulVec (fun j => k_pre (Sum.inl j)) i - k_pre (Sum.inl i))| ≤
      2 * Real.sqrt (∑ i : Fin dr, (q (Sum.inl i)) ^ 2) *
        Real.sqrt (∑ i : Fin dr, (k_pre (Sum.inl i)) ^ 2) ∧
    (∑ i : Fin dr, (q (Sum.inl i)) ^ 2) ≤ splitNormSq q ∧
    (∑ i : Fin dr, (k_pre (Sum.inl i)) ^ 2) ≤ splitNormSq k_pre := by
  set qr : Fin dr → ℝ := fun i => q (Sum.inl i)
  set kr : Fin dr → ℝ := fun i => k_pre (Sum.inl i)
  have h1 : |p3Dot qr (fun i => Rr.mulVec kr i - kr i)| ≤
      2 * p3Norm qr * p3Norm kr := by
    have hcs := p3Dot_abs_le qr (fun i => Rr.mulVec kr i - kr i)
    have htri : p3Norm (fun i => Rr.mulVec kr i - kr i) ≤ 2 * p3Norm kr := by
      have heq : (fun i => Rr.mulVec kr i - kr i) =
          (fun i => Rr.mulVec kr i + ((-1 : ℝ) * kr i)) := by ext i; ring
      rw [heq]
      calc p3Norm (fun i => Rr.mulVec kr i + (-1 : ℝ) * kr i)
          ≤ p3Norm (Rr.mulVec kr) + p3Norm (fun i => (-1 : ℝ) * kr i) := p3Norm_add_le _ _
        _ = p3Norm kr + p3Norm kr := by
            rw [p3_ortho_norm Rr hRr kr, p3Norm_smul]; norm_num
        _ = 2 * p3Norm kr := by ring
    calc |p3Dot qr (fun i => Rr.mulVec kr i - kr i)|
        ≤ p3Norm qr * p3Norm (fun i => Rr.mulVec kr i - kr i) := hcs
      _ ≤ p3Norm qr * (2 * p3Norm kr) := mul_le_mul_of_nonneg_left htri (p3Norm_nonneg qr)
      _ = 2 * p3Norm qr * p3Norm kr := by ring
  have hsq_eq : ∀ v : Fin dr → ℝ, p3NormSq v = ∑ i : Fin dr, (v i) ^ 2 := by
    intro v; simp [p3NormSq, p3Dot, sq]
  refine ⟨?_, ?_, ?_⟩
  · simpa [p3Dot, p3Norm, hsq_eq] using h1
  · unfold splitNormSq splitDot
    have hnn : 0 ≤ ∑ j : Fin dn, q (Sum.inr j) * q (Sum.inr j) :=
      Finset.sum_nonneg fun j _ => mul_self_nonneg _
    have hsq : (∑ i : Fin dr, (q (Sum.inl i)) ^ 2) = ∑ i : Fin dr, q (Sum.inl i) * q (Sum.inl i) :=
      Finset.sum_congr rfl fun i _ => sq _
    linarith
  · unfold splitNormSq splitDot
    have hnn : 0 ≤ ∑ j : Fin dn, k_pre (Sum.inr j) * k_pre (Sum.inr j) :=
      Finset.sum_nonneg fun j _ => mul_self_nonneg _
    have hsq : (∑ i : Fin dr, (k_pre (Sum.inl i)) ^ 2) =
        ∑ i : Fin dr, k_pre (Sum.inl i) * k_pre (Sum.inl i) :=
      Finset.sum_congr rfl fun i _ => sq _
    linarith

theorem zero_trig_residual_energy_ratios {N d : ℕ}
    (w : Fin N → ℝ) (δ res : Fin N → Fin d → ℝ)
    (hw : ∀ t : Fin N, 0 ≤ w t)
    (hres : 0 < ∑ t : Fin N, w t * p3NormSq (res t)) :
    (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
      (∑ t : Fin N, w t * p3NormSq (res t)) ≤
      (1 + Real.sqrt ((∑ t : Fin N, w t * p3NormSq (δ t)) /
        (∑ t : Fin N, w t * p3NormSq (res t)))) ^ 2 ∧
    ((∑ t : Fin N, w t * p3Dot (δ t) (res t) = 0) →
      1 ≤ (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
        (∑ t : Fin N, w t * p3NormSq (res t)) ∧
      (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
        (∑ t : Fin N, w t * p3NormSq (res t)) =
        1 + (∑ t : Fin N, w t * p3NormSq (δ t)) /
          (∑ t : Fin N, w t * p3NormSq (res t))) := by
  set Eδ := ∑ t : Fin N, w t * p3NormSq (δ t)
  set Er := ∑ t : Fin N, w t * p3NormSq (res t)
  set Etot := ∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)
  set Ecross := ∑ t : Fin N, w t * p3Dot (δ t) (res t)
  have hEδ_nn : 0 ≤ Eδ := Finset.sum_nonneg fun t _ => mul_nonneg (hw t) (p3NormSq_nonneg _)
  have hexp : Etot = Eδ + 2 * Ecross + Er := by
    dsimp only [Etot, Eδ, Ecross, Er]
    have hpt : ∀ t : Fin N, p3NormSq (fun c => δ t c + res t c) =
        p3NormSq (δ t) + 2 * p3Dot (δ t) (res t) + p3NormSq (res t) := by
      intro t; unfold p3NormSq p3Dot
      calc ∑ c : Fin d, (δ t c + res t c) * (δ t c + res t c)
          = ∑ c : Fin d, (δ t c * δ t c + 2 * (δ t c * res t c) + res t c * res t c) :=
            Finset.sum_congr rfl fun c _ => by ring
        _ = (∑ c : Fin d, δ t c * δ t c) + 2 * (∑ c : Fin d, δ t c * res t c) +
            (∑ c : Fin d, res t c * res t c) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    calc ∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)
        = ∑ t : Fin N, (w t * p3NormSq (δ t) + 2 * (w t * p3Dot (δ t) (res t)) +
            w t * p3NormSq (res t)) :=
          Finset.sum_congr rfl fun t _ => by rw [hpt t]; ring
      _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  constructor
  · have hcs_cross : Ecross ≤ Real.sqrt Eδ * Real.sqrt Er := by
      have hcs1 : Ecross ≤ ∑ t : Fin N, (Real.sqrt (w t) * p3Norm (δ t)) *
          (Real.sqrt (w t) * p3Norm (res t)) := by
        refine Finset.sum_le_sum fun t _ => ?_
        have hdot := (le_abs_self _).trans (p3Dot_abs_le (δ t) (res t))
        have hsqw : Real.sqrt (w t) * Real.sqrt (w t) = w t := Real.mul_self_sqrt (hw t)
        calc w t * p3Dot (δ t) (res t)
            ≤ w t * (p3Norm (δ t) * p3Norm (res t)) := mul_le_mul_of_nonneg_left hdot (hw t)
          _ = (Real.sqrt (w t) * Real.sqrt (w t)) * (p3Norm (δ t) * p3Norm (res t)) := by
              rw [hsqw]
          _ = (Real.sqrt (w t) * p3Norm (δ t)) * (Real.sqrt (w t) * p3Norm (res t)) := by ring
      have hcs2 := p3_sum_mul_sq_le Finset.univ
        (fun t : Fin N => Real.sqrt (w t) * p3Norm (δ t))
        (fun t : Fin N => Real.sqrt (w t) * p3Norm (res t))
      have ha : (∑ t : Fin N, (Real.sqrt (w t) * p3Norm (δ t)) ^ 2) = Eδ := by
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [mul_pow, Real.sq_sqrt (hw t), p3Norm_sq]
      have hb : (∑ t : Fin N, (Real.sqrt (w t) * p3Norm (res t)) ^ 2) = Er := by
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [mul_pow, Real.sq_sqrt (hw t), p3Norm_sq]
      rw [ha, hb] at hcs2
      have hnn : 0 ≤ ∑ t : Fin N, (Real.sqrt (w t) * p3Norm (δ t)) *
          (Real.sqrt (w t) * p3Norm (res t)) :=
        Finset.sum_nonneg fun t _ =>
          mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (p3Norm_nonneg _))
            (mul_nonneg (Real.sqrt_nonneg _) (p3Norm_nonneg _))
      have hsq : (∑ t : Fin N, (Real.sqrt (w t) * p3Norm (δ t)) *
          (Real.sqrt (w t) * p3Norm (res t))) ^ 2 ≤ (Real.sqrt Eδ * Real.sqrt Er) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hEδ_nn, Real.sq_sqrt hres.le]; exact hcs2
      have hle2 : ∑ t : Fin N, (Real.sqrt (w t) * p3Norm (δ t)) *
          (Real.sqrt (w t) * p3Norm (res t)) ≤ Real.sqrt Eδ * Real.sqrt Er := by
        nlinarith [mul_nonneg (Real.sqrt_nonneg Eδ) (Real.sqrt_nonneg Er)]
      linarith
    have hEtot_le : Etot ≤ (Real.sqrt Er + Real.sqrt Eδ) ^ 2 := by
      rw [hexp, add_sq, Real.sq_sqrt hres.le, Real.sq_sqrt hEδ_nn]
      linarith
    have hdiv_sq : (Real.sqrt Er + Real.sqrt Eδ) ^ 2 / Er =
        (1 + Real.sqrt (Eδ / Er)) ^ 2 := by
      have hsr : Real.sqrt Er ≠ 0 := (Real.sqrt_pos.mpr hres).ne'
      have h1 : (Real.sqrt Er + Real.sqrt Eδ) / Real.sqrt Er = 1 + Real.sqrt (Eδ / Er) := by
        rw [Real.sqrt_div hEδ_nn, add_div, div_self hsr]
      rw [← h1, div_pow, Real.sq_sqrt hres.le]
    calc Etot / Er ≤ (Real.sqrt Er + Real.sqrt Eδ) ^ 2 / Er :=
          div_le_div_of_nonneg_right hEtot_le hres.le
      _ = (1 + Real.sqrt (Eδ / Er)) ^ 2 := hdiv_sq
  · intro hzero
    have hEq : Etot / Er = 1 + Eδ / Er := by
      rw [hexp, hzero]
      field_simp [hres.ne']; ring
    refine ⟨?_, hEq⟩
    rw [hEq]
    linarith [div_nonneg hEδ_nn hres.le]

theorem zero_trig_subspace_variance_collapse (m n κ0 c_perp : ℝ)
    (hm : 0 < m) (hn : 1 < n) (hc : c_perp ^ 2 ≤ 1) :
    (m * (m * n + m - 2) - m * (n - m)) / (n * (n - 1) * (n + 2)) =
      m * (m - 1) / (n * (n - 1)) ∧
    subspaceVarA m n κ0 * (1 - c_perp ^ 2) + subspaceVarB m n * c_perp ^ 2 ≤
      max (subspaceVarA m n κ0) (subspaceVarB m n) := by
  have hn0 : n ≠ 0 := by linarith
  have hn1 : n - 1 ≠ 0 := by linarith
  have hn2 : n + 2 ≠ 0 := by linarith
  constructor
  · field_simp [hn0, hn1, hn2]; ring
  · have h1 : 0 ≤ 1 - c_perp ^ 2 := by linarith
    have h2 : 0 ≤ c_perp ^ 2 := sq_nonneg c_perp
    have hA : subspaceVarA m n κ0 ≤ max (subspaceVarA m n κ0) (subspaceVarB m n) := le_max_left _ _
    have hB : subspaceVarB m n ≤ max (subspaceVarA m n κ0) (subspaceVarB m n) := le_max_right _ _
    nlinarith

/-! ### Group 6: Thm. 5(a)–(b) (Non-Compounding Quantized-KV Error & Group-g Quantization) -/

private lemma tvDistOn_restrictedSoftmax_le_tanh {L : ℕ}
    (S : Finset (Fin L)) (hS : S.Nonempty) (z Δz : Fin L → ℝ) :
    tvDistOn S (restrictedSoftmax S (fun i => z i + Δz i)) (restrictedSoftmax S z) ≤
      Real.tanh (oscOn S hS Δz / 4) := by
  classical
  set p := restrictedSoftmax S z
  set q := restrictedSoftmax S (fun i => z i + Δz i)
  set Zp := ∑ i ∈ S, Real.exp (z i)
  set Zq := ∑ i ∈ S, Real.exp (z i + Δz i)
  have hZp_pos : 0 < Zp := Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  have hZq_pos : 0 < Zq := Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  have hp_pos : ∀ i ∈ S, 0 < p i := fun i hi => by
    dsimp only [p, restrictedSoftmax]; simp only [hi, ↓reduceIte]; exact div_pos (Real.exp_pos _) hZp_pos
  have hp_sum : ∑ i ∈ S, p i = 1 := by
    have : ∑ i ∈ S, p i = (∑ i ∈ S, Real.exp (z i)) / Zp := by
      rw [p3_sum_div]
      refine Finset.sum_congr rfl fun i hi => ?_
      dsimp only [p, restrictedSoftmax]; simp only [hi, ↓reduceIte]; rfl
    rw [this, div_self hZp_pos.ne']
  have hq_sum : ∑ i ∈ S, q i = 1 := by
    have : ∑ i ∈ S, q i = (∑ i ∈ S, Real.exp (z i + Δz i)) / Zq := by
      rw [p3_sum_div]
      refine Finset.sum_congr rfl fun i hi => ?_
      dsimp only [q, restrictedSoftmax]; simp only [hi, ↓reduceIte]; rfl
    rw [this, div_self hZq_pos.ne']
  set A := S.filter (fun i => p i ≤ q i)
  set B := S.filter (fun i => ¬(p i ≤ q i))
  have hS_split : ∀ f : Fin L → ℝ, (∑ i ∈ S, f i) = (∑ i ∈ A, f i) + (∑ i ∈ B, f i) := by
    intro f; exact (Finset.sum_filter_add_sum_filter_not S (fun i => p i ≤ q i) f).symm
  have htv_eq : tvDistOn S q p = (∑ i ∈ A, q i) - (∑ i ∈ A, p i) := by
    unfold tvDistOn
    rw [hS_split (fun i => |q i - p i|)]
    have hA_abs : (∑ i ∈ A, |q i - p i|) = (∑ i ∈ A, q i) - (∑ i ∈ A, p i) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i hi => ?_
      exact abs_of_nonneg (sub_nonneg.mpr (Finset.mem_filter.mp hi).2)
    have hB_abs : (∑ i ∈ B, |q i - p i|) = (∑ i ∈ B, p i) - (∑ i ∈ B, q i) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i hi => ?_
      have hlt : q i < p i := not_le.mp (Finset.mem_filter.mp hi).2
      rw [abs_of_neg (sub_neg.mpr hlt)]; ring
    have htot : ((∑ i ∈ A, q i) + (∑ i ∈ B, q i)) = ((∑ i ∈ A, p i) + (∑ i ∈ B, p i)) := by
      rw [← hS_split q, ← hS_split p, hq_sum, hp_sum]
    rw [hA_abs, hB_abs]; linarith
  set ω := oscOn S hS Δz
  have hω_nn : 0 ≤ ω := by
    unfold ω oscOn
    rcases hS with ⟨i0, hi0⟩
    have h1 := Finset.inf'_le Δz hi0
    have h2 := Finset.le_sup' Δz hi0
    linarith
  have htanh_nn : 0 ≤ Real.tanh (ω / 4) := by
    rw [p3_tanh_eq_exp_ratio]
    have h1 : 1 ≤ Real.exp (2 * (ω / 4)) := Real.one_le_exp (by linarith)
    exact div_nonneg (by linarith) (by positivity)
  rw [htv_eq]
  by_cases hA_empty : A = ∅
  · rw [hA_empty]; simp [htanh_nn]
  by_cases hB_empty : B = ∅
  · have hSA : ∑ i ∈ A, p i = 1 := by
      have := hS_split p; rw [hB_empty, Finset.sum_empty, add_zero] at this; linarith
    have hQA : ∑ i ∈ A, q i = 1 := by
      have := hS_split q; rw [hB_empty, Finset.sum_empty, add_zero] at this; linarith
    linarith
  have hA_ne : A.Nonempty := Finset.nonempty_iff_ne_empty.mpr hA_empty
  have hB_ne : B.Nonempty := Finset.nonempty_iff_ne_empty.mpr hB_empty
  set PA := ∑ i ∈ A, p i
  set PB := ∑ i ∈ B, p i
  have hPA_pos : 0 < PA := Finset.sum_pos (fun i hi => hp_pos i (Finset.mem_filter.mp hi).1) hA_ne
  have hPB_pos : 0 < PB := Finset.sum_pos (fun i hi => hp_pos i (Finset.mem_filter.mp hi).1) hB_ne
  have hPAPB : PA + PB = 1 := by rw [← hS_split p]; exact hp_sum
  set m_max := S.sup' hS Δz
  set m_min := S.inf' hS Δz
  set SA := ∑ i ∈ A, p i * Real.exp (Δz i)
  set SB := ∑ i ∈ B, p i * Real.exp (Δz i)
  have hSA_pos : 0 < SA := Finset.sum_pos
    (fun i hi => mul_pos (hp_pos i (Finset.mem_filter.mp hi).1) (Real.exp_pos _)) hA_ne
  have hSB_pos : 0 < SB := Finset.sum_pos
    (fun i hi => mul_pos (hp_pos i (Finset.mem_filter.mp hi).1) (Real.exp_pos _)) hB_ne
  have hQA_eq : (∑ i ∈ A, q i) = SA / (SA + SB) := by
    have hrel : ∀ i ∈ S, Real.exp (z i + Δz i) = Zp * (p i * Real.exp (Δz i)) := by
      intro i hi
      dsimp only [p, restrictedSoftmax]
      simp only [hi, ↓reduceIte]
      rw [Real.exp_add]
      change Real.exp (z i) * Real.exp (Δz i) = Zp * (Real.exp (z i) / Zp * Real.exp (Δz i))
      field_simp [hZp_pos.ne']
    have hnum : (∑ i ∈ A, Real.exp (z i + Δz i)) = Zp * SA := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i hi => hrel i (Finset.mem_filter.mp hi).1
    have hden : Zq = Zp * (SA + SB) := by
      dsimp only [Zq]
      rw [hS_split (fun i => Real.exp (z i + Δz i)), hnum]
      have hnumB : (∑ i ∈ B, Real.exp (z i + Δz i)) = Zp * SB := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i hi => hrel i (Finset.mem_filter.mp hi).1
      rw [hnumB]; ring
    have hsumA : (∑ i ∈ A, q i) = (∑ i ∈ A, Real.exp (z i + Δz i)) / Zq := by
      rw [p3_sum_div]
      refine Finset.sum_congr rfl fun i hi => ?_
      dsimp only [q, restrictedSoftmax]
      simp only [(Finset.mem_filter.mp hi).1, ↓reduceIte]; rfl
    rw [hsumA, hnum, hden]
    field_simp [hZp_pos.ne', (add_pos hSA_pos hSB_pos).ne']
  have hSA_le : SA ≤ Real.exp m_max * PA := by
    dsimp only [SA, PA]
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have hiS := (Finset.mem_filter.mp hi).1
    have hexp : Real.exp (Δz i) ≤ Real.exp m_max := Real.exp_le_exp.mpr (Finset.le_sup' Δz hiS)
    nlinarith [hp_pos i hiS]
  have hSB_ge : Real.exp m_min * PB ≤ SB := by
    dsimp only [SB, PB]
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have hiS := (Finset.mem_filter.mp hi).1
    have hexp : Real.exp m_min ≤ Real.exp (Δz i) := Real.exp_le_exp.mpr (Finset.inf'_le Δz hiS)
    nlinarith [hp_pos i hiS]
  set t := Real.exp (ω / 2)
  have ht_ge1 : 1 ≤ t := Real.one_le_exp (by linarith)
  have ht_sq : t ^ 2 = Real.exp m_max / Real.exp m_min := by
    dsimp only [t, ω, oscOn]
    rw [← Real.exp_nat_mul, ← Real.exp_sub]
    congr 1; ring
  have hQA_le : SA / (SA + SB) ≤ (t ^ 2 * PA) / (t ^ 2 * PA + PB) := by
    have hden1 : 0 < SA + SB := add_pos hSA_pos hSB_pos
    have hden2 : 0 < t ^ 2 * PA + PB := by positivity
    rw [div_le_div_iff₀ hden1 hden2]
    have hprod : SA * PB ≤ t ^ 2 * PA * SB := by
      have h1 : SA * (Real.exp m_min * PB) ≤ (Real.exp m_max * PA) * SB :=
        mul_le_mul hSA_le hSB_ge (by positivity) (by positivity)
      have hmin_pos : 0 < Real.exp m_min := Real.exp_pos _
      rw [ht_sq]
      have h2 : SA * PB * Real.exp m_min ≤ (Real.exp m_max * PA * SB) := by linarith
      have h3 := (le_div_iff₀ hmin_pos).mpr h2
      have h4 : Real.exp m_max * PA * SB / Real.exp m_min =
          Real.exp m_max / Real.exp m_min * PA * SB := by ring
      linarith
    linarith
  have hsq_id : (t - 1) / (t + 1) - ((t ^ 2 * PA) / (t ^ 2 * PA + PB) - PA) =
      (t - 1) * ((t + 1) * PA - 1) ^ 2 / ((t + 1) * (t ^ 2 * PA + PB)) := by
    have hd1 : t + 1 ≠ 0 := by positivity
    have hd2 : t ^ 2 * PA + PB ≠ 0 := by positivity
    have hmul : (t + 1) * (t ^ 2 * PA + PB) ≠ 0 := mul_ne_zero hd1 hd2
    apply mul_right_cancel₀ hmul
    have hA : ((t - 1) / (t + 1)) * (t + 1) = t - 1 := div_mul_cancel₀ _ hd1
    have hB : ((t ^ 2 * PA) / (t ^ 2 * PA + PB)) * (t ^ 2 * PA + PB) = t ^ 2 * PA :=
      div_mul_cancel₀ _ hd2
    have hC : ((t - 1) * ((t + 1) * PA - 1) ^ 2 / ((t + 1) * (t ^ 2 * PA + PB))) *
        ((t + 1) * (t ^ 2 * PA + PB)) = (t - 1) * ((t + 1) * PA - 1) ^ 2 :=
      div_mul_cancel₀ _ hmul
    have hL : ((t - 1) / (t + 1) - ((t ^ 2 * PA) / (t ^ 2 * PA + PB) - PA)) *
        ((t + 1) * (t ^ 2 * PA + PB)) =
        (t - 1) * (t ^ 2 * PA + PB) - (t + 1) * (t ^ 2 * PA - PA * (t ^ 2 * PA + PB)) := by
      have h1 : ((t - 1) / (t + 1) - ((t ^ 2 * PA) / (t ^ 2 * PA + PB) - PA)) *
          ((t + 1) * (t ^ 2 * PA + PB)) =
          (((t - 1) / (t + 1)) * (t + 1)) * (t ^ 2 * PA + PB) -
          (t + 1) * ((((t ^ 2 * PA) / (t ^ 2 * PA + PB)) * (t ^ 2 * PA + PB)) -
            PA * (t ^ 2 * PA + PB)) := by ring
      rw [h1, hA, hB]
    rw [hL, hC]
    have hPB_eq : PB = 1 - PA := by linarith
    rw [hPB_eq]; ring
  have hsq_nn : 0 ≤ (t - 1) * ((t + 1) * PA - 1) ^ 2 / ((t + 1) * (t ^ 2 * PA + PB)) := by
    exact div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)
  have htanh_eq : Real.tanh (ω / 4) = (t - 1) / (t + 1) := by
    rw [p3_tanh_eq_exp_ratio]
    have : 2 * (ω / 4) = ω / 2 := by ring
    rw [this]
  rw [hQA_eq, htanh_eq]
  linarith

theorem softmax_tv_le_tanh_osc_div_four {V : ℕ} [NeZero V] (z Δz : Fin V → ℝ) :
    p3TVDist (p3Softmax (fun i => z i + Δz i)) (p3Softmax z) ≤
      Real.tanh (p3Osc Δz / 4) ∧
    Real.tanh (p3Osc Δz / 4) ≤ p3Osc Δz / 4 := by
  have h1 := tvDistOn_restrictedSoftmax_le_tanh Finset.univ Finset.univ_nonempty z Δz
  have heq : tvDistOn Finset.univ (restrictedSoftmax Finset.univ (fun i => z i + Δz i))
      (restrictedSoftmax Finset.univ z) =
      p3TVDist (p3Softmax (fun i => z i + Δz i)) (p3Softmax z) := by
    simp [tvDistOn, p3TVDist, restrictedSoftmax, p3Softmax]
  have hosc : oscOn Finset.univ Finset.univ_nonempty Δz = p3Osc Δz := rfl
  rw [heq, hosc] at h1
  have hω_nn : 0 ≤ p3Osc Δz / 4 := by
    unfold p3Osc
    rcases (Finset.univ_nonempty : (Finset.univ : Finset (Fin V)).Nonempty) with ⟨i0, hi0⟩
    have hinf := Finset.inf'_le Δz hi0
    have hsup := Finset.le_sup' Δz hi0
    linarith
  exact ⟨h1, p3_tanh_le_self hω_nn⟩

private lemma weighted_diff_norm_le_tv_mul_diam {L d : ℕ}
    (S : Finset (Fin L)) (hS : S.Nonempty)
    (p q : Fin L → ℝ) (V : Fin L → Fin d → ℝ)
    (hp_sum : ∑ j ∈ S, p j = 1) (hq_sum : ∑ j ∈ S, q j = 1)
    (hp_zero : ∀ j, j ∉ S → p j = 0) (hq_zero : ∀ j, j ∉ S → q j = 0) :
    p3Norm (fun c => weightedVecSum q V c - weightedVecSum p V c) ≤
      tvDistOn S q p * vecDiamOn S hS V := by
  set D := tvDistOn S q p
  have hD_nn : 0 ≤ D := mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  have hdiff_sum : ∀ c : Fin d,
      weightedVecSum q V c - weightedVecSum p V c = ∑ j ∈ S, (q j - p j) * V j c := by
    intro c
    unfold weightedVecSum
    rw [← Finset.sum_sub_distrib]
    have hsubset : (∑ j : Fin L, (q j * V j c - p j * V j c)) =
        ∑ j ∈ S, (q j * V j c - p j * V j c) := by
      refine (Finset.sum_subset (Finset.subset_univ S) ?_).symm
      intro j _ hjS
      rw [hq_zero j hjS, hp_zero j hjS]; ring
    rw [hsubset]
    exact Finset.sum_congr rfl fun j _ => by ring
  by_cases hD0 : D = 0
  · have hzero : ∀ j ∈ S, q j = p j := by
      intro j hj
      have hsum0 : ∑ i ∈ S, |q i - p i| = 0 := by unfold D tvDistOn at hD0; linarith
      have hi0 : |q j - p j| = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => abs_nonneg _)).mp hsum0 j hj
      linarith [abs_eq_zero.mp hi0]
    have hvec0 : (fun c => weightedVecSum q V c - weightedVecSum p V c) = 0 := by
      ext c; rw [hdiff_sum c]
      exact Finset.sum_eq_zero fun j hj => by rw [hzero j hj]; ring
    rw [hvec0, hD0, zero_mul]
    simp [p3Norm, p3NormSq, p3Dot]
  · have hD_pos : 0 < D := lt_of_le_of_ne hD_nn (Ne.symm hD0)
    set posPart : Fin L → ℝ := fun j => max (q j - p j) 0
    set negPart : Fin L → ℝ := fun j => max (p j - q j) 0
    have hpos_nn : ∀ j, 0 ≤ posPart j := fun j => le_max_right _ _
    have hneg_nn : ∀ j, 0 ≤ negPart j := fun j => le_max_right _ _
    have hsub_pn : ∀ j, q j - p j = posPart j - negPart j := by
      intro j; dsimp only [posPart, negPart]
      rcases le_total (p j) (q j) with h | h
      · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h)]; ring
      · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]; ring
    have habs_pn : ∀ j, |q j - p j| = posPart j + negPart j := by
      intro j; dsimp only [posPart, negPart]
      rcases le_total (p j) (q j) with h | h
      · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_left (sub_nonneg.mpr h),
            max_eq_right (sub_nonpos.mpr h)]; ring
      · rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_right (sub_nonpos.mpr h),
            max_eq_left (sub_nonneg.mpr h)]; ring
    have hbal : (∑ i ∈ S, posPart i) = (∑ j ∈ S, negPart j) := by
      have h0 : ∑ i ∈ S, (q i - p i) = 0 := by rw [Finset.sum_sub_distrib, hq_sum, hp_sum, sub_self]
      simp_rw [hsub_pn, Finset.sum_sub_distrib] at h0
      linarith
    have hsum_pos : ∑ i ∈ S, posPart i = D := by
      have h2D : ∑ i ∈ S, |q i - p i| = 2 * D := by unfold D tvDistOn; ring
      simp_rw [habs_pn, Finset.sum_add_distrib] at h2D
      linarith
    have hsum_neg : ∑ j ∈ S, negPart j = D := by linarith
    have hrep : ∀ c : Fin d, weightedVecSum q V c - weightedVecSum p V c =
        ∑ pq ∈ S ×ˢ S, (posPart pq.1 * negPart pq.2 / D) * (V pq.1 c - V pq.2 c) := by
      intro c
      rw [hdiff_sum c, Finset.sum_product]
      have hinner : ∀ i ∈ S,
          ∑ j ∈ S, (posPart i * negPart j / D) * (V i c - V j c) =
            posPart i * V i c - (posPart i / D) * ∑ j ∈ S, negPart j * V j c := by
        intro i _
        calc ∑ j ∈ S, (posPart i * negPart j / D) * (V i c - V j c)
            = (posPart i / D) * (∑ j ∈ S, negPart j) * V i c -
              (posPart i / D) * (∑ j ∈ S, negPart j * V j c) := by
              rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun j _ => ?_; ring
          _ = posPart i * V i c - (posPart i / D) * ∑ j ∈ S, negPart j * V j c := by
              rw [hsum_neg]; field_simp [hD_pos.ne']
      rw [Finset.sum_congr rfl hinner, Finset.sum_sub_distrib, ← Finset.sum_mul,
          ← p3_sum_div, hsum_pos, div_self hD_pos.ne', one_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hsub_pn i]; ring
    have heq_fn : (fun c => weightedVecSum q V c - weightedVecSum p V c) =
        (fun c => ∑ pq ∈ S ×ˢ S, (posPart pq.1 * negPart pq.2 / D) * (V pq.1 c - V pq.2 c)) :=
      funext hrep
    rw [heq_fn]
    calc p3Norm (fun c => ∑ pq ∈ S ×ˢ S, (posPart pq.1 * negPart pq.2 / D) * (V pq.1 c - V pq.2 c))
        ≤ ∑ pq ∈ S ×ˢ S, p3Norm (fun c => (posPart pq.1 * negPart pq.2 / D) * (V pq.1 c - V pq.2 c)) :=
          p3Norm_sum_le (S ×ˢ S) _
      _ = ∑ pq ∈ S ×ˢ S, (posPart pq.1 * negPart pq.2 / D) * p3Norm (fun c => V pq.1 c - V pq.2 c) := by
          refine Finset.sum_congr rfl fun pq _ => ?_
          rw [p3Norm_smul, abs_of_nonneg (div_nonneg (mul_nonneg (hpos_nn _) (hneg_nn _)) hD_pos.le)]
      _ ≤ ∑ pq ∈ S ×ˢ S, (posPart pq.1 * negPart pq.2 / D) * vecDiamOn S hS V := by
          refine Finset.sum_le_sum fun pq hpq => ?_
          exact mul_le_mul_of_nonneg_left
            (Finset.le_sup' (fun x : Fin L × Fin L => p3Norm (fun c => V x.1 c - V x.2 c)) hpq)
            (div_nonneg (mul_nonneg (hpos_nn _) (hneg_nn _)) hD_pos.le)
      _ = (∑ pq ∈ S ×ˢ S, posPart pq.1 * negPart pq.2 / D) * vecDiamOn S hS V := by
          rw [← Finset.sum_mul]
      _ = D * vecDiamOn S hS V := by
          congr 1
          rw [Finset.sum_product]
          calc ∑ i ∈ S, ∑ j ∈ S, posPart i * negPart j / D
              = (∑ i ∈ S, posPart i) * (∑ j ∈ S, negPart j) / D := by
                rw [Finset.sum_mul, p3_sum_div]
                refine Finset.sum_congr rfl fun i _ => ?_
                rw [Finset.mul_sum, p3_sum_div]
            _ = D := by rw [hsum_pos, hsum_neg]; field_simp [hD_pos.ne']

theorem quant_sketch_noncompounding_error_bound {L d : ℕ} [NeZero L]
    (S : Finset (Fin L)) (hS : S.Nonempty)
    (H : Matrix (Fin d) (Fin d) ℝ) (hH : Hᵀ * H = 1)
    (α εKS εVS : ℝ) (hα : 0 < α) (hεK : 0 ≤ εKS) (hεV : 0 ≤ εVS)
    (q : Fin d → ℝ) (K V δK δV : Fin L → Fin d → ℝ)
    (hδK : ∀ j ∈ S, p3Norm (δK j) ≤ εKS)
    (hδV : ∀ j ∈ S, p3Norm (δV j) ≤ εVS) :
    p3Norm (fun c =>
      Hᵀ.mulVec
        (weightedVecSum
          (restrictedSoftmax S (fun j => α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i)))
          (fun j i => H.mulVec (V j) i + δV j i)) c -
      weightedVecSum (p3Softmax (fun j => α * p3Dot q (K j))) V c) ≤
      tailMass S (fun j => α * p3Dot q (K j)) * vecDiamOn Finset.univ Finset.univ_nonempty V +
      Real.tanh (oscOn S hS (fun j => α * p3Dot (H.mulVec q) (δK j)) / 4) *
        vecDiamOn S hS V +
      εVS ∧
    Real.tanh (oscOn S hS (fun j => α * p3Dot (H.mulVec q) (δK j)) / 4) ≤
      (α / 2) * p3Norm q * εKS := by
  have _ : 0 ≤ εKS ∧ 0 ≤ εVS := ⟨hεK, hεV⟩
  set z : Fin L → ℝ := fun j => α * p3Dot q (K j)
  set Δz : Fin L → ℝ := fun j => α * p3Dot (H.mulVec q) (δK j)
  have hz_tilde : ∀ j : Fin L,
      α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i) = z j + Δz j := by
    intro j
    dsimp only [z, Δz]
    have hadd : p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i) =
        p3Dot (H.mulVec q) (H.mulVec (K j)) + p3Dot (H.mulVec q) (δK j) := by
      unfold p3Dot
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hadd, p3_ortho_dot H hH q (K j), mul_add]
  set p := p3Softmax z
  set pS := restrictedSoftmax S z
  set pS_tilde := restrictedSoftmax S (fun j => z j + Δz j)
  have hZp_pos : 0 < ∑ i : Fin L, Real.exp (z i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  have hZS_pos : 0 < ∑ i ∈ S, Real.exp (z i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  have hZSt_pos : 0 < ∑ i ∈ S, Real.exp (z i + Δz i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  have hp_sum : ∑ j : Fin L, p j = 1 := by
    dsimp only [p, p3Softmax]; rw [← p3_sum_div, div_self hZp_pos.ne']
  have hpS_sum : ∑ j ∈ S, pS j = 1 := by
    have : ∑ j ∈ S, pS j = (∑ j ∈ S, Real.exp (z j)) / ∑ j ∈ S, Real.exp (z j) := by
      rw [p3_sum_div]
      refine Finset.sum_congr rfl fun j hj => ?_
      dsimp only [pS, restrictedSoftmax]; simp only [hj, ↓reduceIte]
    rw [this, div_self hZS_pos.ne']
  have hpSt_sum : ∑ j ∈ S, pS_tilde j = 1 := by
    have : ∑ j ∈ S, pS_tilde j =
        (∑ j ∈ S, Real.exp (z j + Δz j)) / ∑ j ∈ S, Real.exp (z j + Δz j) := by
      rw [p3_sum_div]
      refine Finset.sum_congr rfl fun j hj => ?_
      dsimp only [pS_tilde, restrictedSoftmax]; simp only [hj, ↓reduceIte]
    rw [this, div_self hZSt_pos.ne']
  -- Step 1: Rewrite Hᵀ.mulVec (weightedVecSum ...) = weightedVecSum pS_tilde V + weightedVecSum pS_tilde (Hᵀ δV)
  have ho_tilde_eq : ∀ c : Fin d,
      Hᵀ.mulVec
        (weightedVecSum
          (restrictedSoftmax S (fun j => α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i)))
          (fun j i => H.mulVec (V j) i + δV j i)) c =
      weightedVecSum pS_tilde V c + weightedVecSum pS_tilde (fun j => Hᵀ.mulVec (δV j)) c := by
    intro c
    have hfn : restrictedSoftmax S (fun j => α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i)) =
        pS_tilde := by
      congr 1; ext j; exact hz_tilde j
    rw [hfn]
    unfold weightedVecSum
    simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    calc ∑ i : Fin d, H i c * (∑ j : Fin L, pS_tilde j * ((∑ a : Fin d, H i a * V j a) + δV j i))
        = ∑ j : Fin L, pS_tilde j * (∑ i : Fin d, H i c * (∑ a : Fin d, H i a * V j a)) +
          ∑ j : Fin L, pS_tilde j * (∑ i : Fin d, H i c * δV j i) := by
          rw [← Finset.sum_add_distrib]
          calc ∑ i : Fin d, H i c * (∑ j : Fin L, pS_tilde j * ((∑ a : Fin d, H i a * V j a) + δV j i))
              = ∑ i : Fin d, ∑ j : Fin L,
                  (pS_tilde j * (H i c * (∑ a : Fin d, H i a * V j a)) +
                   pS_tilde j * (H i c * δV j i)) := by
                refine Finset.sum_congr rfl fun i _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun j _ => ?_; ring
            _ = ∑ j : Fin L, ∑ i : Fin d,
                  (pS_tilde j * (H i c * (∑ a : Fin d, H i a * V j a)) +
                   pS_tilde j * (H i c * δV j i)) := Finset.sum_comm
            _ = _ := by
                refine Finset.sum_congr rfl fun j _ => ?_
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      _ = ∑ j : Fin L, pS_tilde j * V j c +
          ∑ j : Fin L, pS_tilde j * ∑ i : Fin d, H i c * δV j i := by
          congr 1
          refine Finset.sum_congr rfl fun j _ => ?_
          congr 1
          have hHTH : (Hᵀ * H).mulVec (V j) c = V j c := by rw [hH, Matrix.one_mulVec]
          rw [← Matrix.mulVec_mulVec] at hHTH
          rw [← hHTH]
          simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  -- Step 2: Three-term triangle decomposition: (oS - o) + (oS_tilde - oS) + errV
  set o := weightedVecSum p V
  set oS := weightedVecSum pS V
  set oSt := weightedVecSum pS_tilde V
  set errV := weightedVecSum pS_tilde (fun j => Hᵀ.mulVec (δV j))
  -- Term 1: ‖oS - o‖ ≤ tailMass S z * vecDiamOn univ V
  have hterm1 : p3Norm (fun c => oS c - o c) ≤
      tailMass S z * vecDiamOn Finset.univ Finset.univ_nonempty V := by
    have hrep1 : ∀ c : Fin d, oS c - o c =
        ∑ ij ∈ S ×ˢ Sᶜ, (pS ij.1 * p ij.2) * (V ij.1 c - V ij.2 c) := by
      intro c
      rw [Finset.sum_product]
      have h1 : ∀ j ∈ S, p j = (1 - tailMass S z) * pS j := by
        intro j hj
        have hsumS : ∑ i ∈ S, p i = 1 - tailMass S z := by
          unfold tailMass
          have hsplit := Finset.sum_add_sum_compl S p
          linarith
        dsimp only [p, pS, p3Softmax, restrictedSoftmax]
        simp only [hj, ↓reduceIte]
        have hsumS' : (∑ i ∈ S, Real.exp (z i)) / (∑ i : Fin L, Real.exp (z i)) =
            1 - tailMass S z := by
          rw [p3_sum_div]; exact hsumS
        rw [← hsumS']
        field_simp [hZp_pos.ne', hZS_pos.ne']
      have h_oS : oS c = ∑ i ∈ S, pS i * V i c := by
        unfold oS weightedVecSum
        refine (Finset.sum_subset (Finset.subset_univ S) ?_).symm
        intro j _ hj; dsimp only [pS, restrictedSoftmax]; simp only [hj, ↓reduceIte, zero_mul]
      have h_o : o c = (1 - tailMass S z) * oS c + ∑ j ∈ Sᶜ, p j * V j c := by
        unfold o weightedVecSum
        rw [← Finset.sum_add_sum_compl S (fun j => p j * V j c), h_oS, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun j hj => ?_
        rw [h1 j hj]; ring
      have hinner : ∀ i ∈ S, ∑ j ∈ Sᶜ, (pS i * p j) * (V i c - V j c) =
          tailMass S z * (pS i * V i c) - pS i * ∑ j ∈ Sᶜ, p j * V j c := by
        intro i _
        unfold tailMass
        rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_; ring
      rw [Finset.sum_congr rfl hinner, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
          ← h_oS, hpS_sum, one_mul]
      linarith
    have hfn1 : (fun c => oS c - o c) =
        (fun c => ∑ ij ∈ S ×ˢ Sᶜ, (pS ij.1 * p ij.2) * (V ij.1 c - V ij.2 c)) := funext hrep1
    rw [hfn1]
    have hpS_nn : ∀ i ∈ S, 0 ≤ pS i := fun i hi => by
      dsimp only [pS, restrictedSoftmax]; simp only [hi, ↓reduceIte]; positivity
    have hp_nn : ∀ j, 0 ≤ p j := fun j => by dsimp only [p, p3Softmax]; positivity
    calc p3Norm (fun c => ∑ ij ∈ S ×ˢ Sᶜ, (pS ij.1 * p ij.2) * (V ij.1 c - V ij.2 c))
        ≤ ∑ ij ∈ S ×ˢ Sᶜ, p3Norm (fun c => (pS ij.1 * p ij.2) * (V ij.1 c - V ij.2 c)) :=
          p3Norm_sum_le _ _
      _ = ∑ ij ∈ S ×ˢ Sᶜ, (pS ij.1 * p ij.2) * p3Norm (fun c => V ij.1 c - V ij.2 c) := by
          refine Finset.sum_congr rfl fun ij hij => ?_
          rw [p3Norm_smul, abs_of_nonneg (mul_nonneg (hpS_nn _ (Finset.mem_product.mp hij).1) (hp_nn _))]
      _ ≤ ∑ ij ∈ S ×ˢ Sᶜ, (pS ij.1 * p ij.2) * vecDiamOn Finset.univ Finset.univ_nonempty V := by
          refine Finset.sum_le_sum fun ij hij => ?_
          exact mul_le_mul_of_nonneg_left
            (Finset.le_sup' (fun x : Fin L × Fin L => p3Norm (fun c => V x.1 c - V x.2 c))
              (Finset.mem_product.mpr ⟨Finset.mem_univ _, Finset.mem_univ _⟩))
            (mul_nonneg (hpS_nn _ (Finset.mem_product.mp hij).1) (hp_nn _))
      _ = (∑ ij ∈ S ×ˢ Sᶜ, pS ij.1 * p ij.2) * vecDiamOn Finset.univ Finset.univ_nonempty V := by
          rw [← Finset.sum_mul]
      _ = tailMass S z * vecDiamOn Finset.univ Finset.univ_nonempty V := by
          congr 1
          rw [Finset.sum_product]
          calc ∑ i ∈ S, ∑ j ∈ Sᶜ, pS i * p j
              = (∑ i ∈ S, pS i) * (∑ j ∈ Sᶜ, p j) := by
                rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
            _ = tailMass S z := by rw [hpS_sum, one_mul]; rfl
  -- Term 2: ‖oSt - oS‖ ≤ tanh(oscOn S Δz / 4) * vecDiamOn S V
  have hterm2 : p3Norm (fun c => oSt c - oS c) ≤
      Real.tanh (oscOn S hS Δz / 4) * vecDiamOn S hS V := by
    have hwd := weighted_diff_norm_le_tv_mul_diam S hS pS pS_tilde V hpS_sum hpSt_sum
      (fun j hj => by dsimp only [pS, restrictedSoftmax]; simp only [hj, ↓reduceIte])
      (fun j hj => by dsimp only [pS_tilde, restrictedSoftmax]; simp only [hj, ↓reduceIte])
    have htv := tvDistOn_restrictedSoftmax_le_tanh S hS z Δz
    have hdiam_nn : 0 ≤ vecDiamOn S hS V := by
      rcases hS with ⟨i0, hi0⟩
      exact le_trans (p3Norm_nonneg _)
        (Finset.le_sup' (f := fun x : Fin L × Fin L => p3Norm (fun c => V x.1 c - V x.2 c))
          (b := (i0, i0)) (Finset.mem_product.mpr ⟨hi0, hi0⟩))
    exact hwd.trans (mul_le_mul_of_nonneg_right htv hdiam_nn)
  -- Term 3: ‖errV‖ ≤ εVS
  have hterm3 : p3Norm errV ≤ εVS := by
    have herr_eq : errV = fun c => ∑ j ∈ S, pS_tilde j * Hᵀ.mulVec (δV j) c := by
      ext c; unfold errV weightedVecSum
      refine (Finset.sum_subset (Finset.subset_univ S) ?_).symm
      intro j _ hj; dsimp only [pS_tilde, restrictedSoftmax]; simp only [hj, ↓reduceIte, zero_mul]
    rw [herr_eq]
    have hHHT : (Hᵀ)ᵀ * Hᵀ = 1 := by rw [Matrix.transpose_transpose]; exact p3_ortho_transpose_mul H hH
    have hpSt_nn : ∀ j ∈ S, 0 ≤ pS_tilde j := fun j hj => by
      dsimp only [pS_tilde, restrictedSoftmax]; simp only [hj, ↓reduceIte]; positivity
    calc p3Norm (fun c => ∑ j ∈ S, pS_tilde j * Hᵀ.mulVec (δV j) c)
        ≤ ∑ j ∈ S, p3Norm (fun c => pS_tilde j * Hᵀ.mulVec (δV j) c) := p3Norm_sum_le S _
      _ = ∑ j ∈ S, pS_tilde j * p3Norm (δV j) := by
          refine Finset.sum_congr rfl fun j hj => ?_
          rw [p3Norm_smul, abs_of_nonneg (hpSt_nn j hj), p3_ortho_norm Hᵀ hHHT (δV j)]
      _ ≤ ∑ j ∈ S, pS_tilde j * εVS :=
          Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hδV j hj) (hpSt_nn j hj)
      _ = εVS := by rw [← Finset.sum_mul, hpSt_sum, one_mul]
  constructor
  · have hsplit : (fun c =>
        Hᵀ.mulVec
          (weightedVecSum
            (restrictedSoftmax S (fun j => α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i)))
            (fun j i => H.mulVec (V j) i + δV j i)) c - o c) =
        (fun c => ((oS c - o c) + (oSt c - oS c)) + errV c) := by
      ext c; rw [ho_tilde_eq c]; ring
    rw [hsplit]
    calc p3Norm (fun c => ((oS c - o c) + (oSt c - oS c)) + errV c)
        ≤ p3Norm (fun c => (oS c - o c) + (oSt c - oS c)) + p3Norm errV := p3Norm_add_le _ _
      _ ≤ (p3Norm (fun c => oS c - o c) + p3Norm (fun c => oSt c - oS c)) + p3Norm errV :=
          add_le_add (p3Norm_add_le _ _) le_rfl
      _ ≤ _ := by linarith
  · have hosc_le : oscOn S hS Δz ≤ 2 * α * p3Norm q * εKS := by
      have hbound : ∀ j ∈ S, |Δz j| ≤ α * p3Norm q * εKS := by
        intro j hj
        dsimp only [Δz]
        rw [abs_mul, abs_of_pos hα]
        calc α * |p3Dot (H.mulVec q) (δK j)|
            ≤ α * (p3Norm (H.mulVec q) * p3Norm (δK j)) :=
              mul_le_mul_of_nonneg_left (p3Dot_abs_le _ _) hα.le
          _ = α * (p3Norm q * p3Norm (δK j)) := by rw [p3_ortho_norm H hH q]
          _ ≤ α * (p3Norm q * εKS) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left (hδK j hj) (p3Norm_nonneg q)) hα.le
          _ = α * p3Norm q * εKS := by ring
      unfold oscOn
      have hsup : S.sup' hS Δz ≤ α * p3Norm q * εKS := by
        rw [Finset.sup'_le_iff]
        intro j hj; exact (le_abs_self _).trans (hbound j hj)
      have hinf : -(α * p3Norm q * εKS) ≤ S.inf' hS Δz := by
        rw [Finset.le_inf'_iff]
        intro j hj; linarith [(abs_le.mp (hbound j hj)).1]
      linarith
    have hosc_nn : 0 ≤ oscOn S hS Δz / 4 := by
      unfold oscOn
      rcases hS with ⟨i0, hi0⟩
      linarith [Finset.inf'_le Δz hi0, Finset.le_sup' Δz hi0]
    exact (p3_tanh_le_self hosc_nn).trans (by linarith)

theorem group_affine_quantization_l2_bound {B g : ℕ} (hg : 0 < g) (b : ℕ) (hb : 1 ≤ b)
    (xH δx : Fin B → Fin g → ℝ) (M_inf : ℝ) (hM : 0 ≤ M_inf)
    (hinf : ∀ r : Fin B, ∀ i : Fin g, |xH r i| ≤ M_inf)
    (hquant : ∀ r : Fin B, ∀ i : Fin g,
      |δx r i| ≤
        (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
          Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) /
        (2 * ((2 : ℝ) ^ b - 1))) :
    (∑ r : Fin B, ∑ i : Fin g, (δx r i) ^ 2) ≤
      ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) *
        ∑ r : Fin B,
          (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
            Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) ^ 2 ∧
    ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) *
      ∑ r : Fin B,
        (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
          Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) ^ 2 ≤
      (((B * g : ℕ) : ℝ) / ((2 : ℝ) ^ b - 1) ^ 2) * M_inf ^ 2 := by
  have _ : 0 ≤ M_inf := hM
  have hne := Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)
  have h2b : (1 : ℝ) ≤ (2 : ℝ) ^ b - 1 := by
    have hpow : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ b :=
      pow_le_pow_right₀ (by norm_num) hb
    linarith [pow_one (2 : ℝ)]
  have hden_pos : (0 : ℝ) < (2 : ℝ) ^ b - 1 := by linarith
  set rng := fun r : Fin B => Finset.univ.sup' hne (xH r) - Finset.univ.inf' hne (xH r)
  have hrng_nn : ∀ r : Fin B, 0 ≤ rng r := by
    intro r; rcases hne with ⟨i0, hi0⟩
    dsimp only [rng]
    linarith [Finset.inf'_le (xH r) hi0, Finset.le_sup' (xH r) hi0]
  constructor
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun r _ => ?_
    have hinner : ∑ i : Fin g, (δx r i) ^ 2 ≤
        ∑ _i : Fin g, (rng r / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← sq_abs (δx r i)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hquant r i) 2
    calc ∑ i : Fin g, (δx r i) ^ 2
        ≤ ∑ _i : Fin g, (rng r / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 := hinner
      _ = (g : ℝ) * (rng r / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 := by
          simp [Finset.sum_const, nsmul_eq_mul]
      _ = ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) * (rng r) ^ 2 := by
          rw [div_pow, mul_pow]; ring
  · have hrng_le : ∀ r : Fin B, rng r ≤ 2 * M_inf := by
      intro r; dsimp only [rng]
      have hsup : Finset.univ.sup' hne (xH r) ≤ M_inf := by
        rw [Finset.sup'_le_iff]; intro i _; exact (le_abs_self _).trans (hinf r i)
      have hinf' : -M_inf ≤ Finset.univ.inf' hne (xH r) := by
        rw [Finset.le_inf'_iff]; intro i _; linarith [(abs_le.mp (hinf r i)).1]
      linarith
    have hsum_le : ∑ r : Fin B, (rng r) ^ 2 ≤ (B : ℝ) * (2 * M_inf) ^ 2 := by
      calc ∑ r : Fin B, (rng r) ^ 2
          ≤ ∑ _r : Fin B, (2 * M_inf) ^ 2 :=
            Finset.sum_le_sum fun r _ => pow_le_pow_left₀ (hrng_nn r) (hrng_le r) 2
        _ = (B : ℝ) * (2 * M_inf) ^ 2 := by simp [Finset.sum_const, nsmul_eq_mul]
    have hcoeff_nn : 0 ≤ (g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2) := by positivity
    calc ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) * ∑ r : Fin B, (rng r) ^ 2
        ≤ ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) * ((B : ℝ) * (2 * M_inf) ^ 2) :=
          mul_le_mul_of_nonneg_left hsum_le hcoeff_nn
      _ = (((B * g : ℕ) : ℝ) / ((2 : ℝ) ^ b - 1) ^ 2) * M_inf ^ 2 := by
          push_cast; field_simp [hden_pos.ne']; ring

/-! ### Group 7: Prop. 2(b) (Wall B B-Bit Spherical-Cap Covering-Radius Floor) -/

theorem wall_b_spherical_cap_covering_floor (d B : ℕ) (hd : 3 ≤ d) (r : ℝ)
    (hr0 : 0 < r) (hr2 : r < 2) :
    (∫ θ in (0 : ℝ)..(2 * Real.arcsin (r / 2)), (Real.sin θ) ^ (d - 2)) ≤
      r ^ (d - 1) / ((d - 1 : ℕ) : ℝ) ∧
    Real.pi / ((d - 1 : ℕ) : ℝ) ≤ (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ∧
    (∫ θ in (0 : ℝ)..(2 * Real.arcsin (r / 2)), (Real.sin θ) ^ (d - 2)) /
      (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ≤ r ^ (d - 1) / Real.pi ∧
    (2 : ℝ) ^ B * (((2 : ℝ) ^ (-(B : ℝ) / ((d - 1 : ℕ) : ℝ))) ^ (d - 1) / Real.pi) =
      1 / Real.pi ∧
    1 / Real.pi < 1 := by
  have hd1_pos : 0 < d - 1 := by omega
  have hd2_ge1 : 1 ≤ d - 2 := by omega
  have hd1_rpos : (0 : ℝ) < ((d - 1 : ℕ) : ℝ) := by positivity
  have hd1_ne : ((d - 1 : ℕ) : ℝ) ≠ 0 := hd1_rpos.ne'
  have hsub : d - 1 - 1 = d - 2 := by omega
  set θ₀ := 2 * Real.arcsin (r / 2)
  have hr2_mem : r / 2 ∈ Set.Icc (-1 : ℝ) 1 := ⟨by linarith, by linarith⟩
  have hθ0_nn : 0 ≤ θ₀ := by
    dsimp only [θ₀]
    have : 0 ≤ Real.arcsin (r / 2) := Real.arcsin_nonneg.mpr (by linarith)
    linarith
  have hθ0_le : θ₀ ≤ Real.pi := by
    dsimp only [θ₀]
    linarith [Real.arcsin_le_pi_div_two (r / 2)]
  have hf_cont : Continuous (fun θ : ℝ => (Real.sin θ) ^ (d - 2)) :=
    Real.continuous_sin.pow (d - 2)
  have hnum_ub : (∫ θ in (0 : ℝ)..θ₀, (Real.sin θ) ^ (d - 2)) ≤
      r ^ (d - 1) / ((d - 1 : ℕ) : ℝ) := by
    have hF_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) θ₀,
        HasDerivAt (fun t => (2 * Real.sin (t / 2)) ^ (d - 1) / ((d - 1 : ℕ) : ℝ))
          ((2 * Real.sin (θ / 2)) ^ (d - 2) * Real.cos (θ / 2)) θ := by
      intro θ _
      have harg : HasDerivAt (fun t : ℝ => t / 2) (1 / 2) θ := by
        simpa using (hasDerivAt_id θ).div_const (2 : ℝ)
      have hsin : HasDerivAt (fun t : ℝ => 2 * Real.sin (t / 2)) (Real.cos (θ / 2)) θ := by
        have := (harg.sin).const_mul (2 : ℝ)
        convert this using 1; ring
      have hpow := hsin.pow (d - 1)
      have hdiv := hpow.div_const ((d - 1 : ℕ) : ℝ)
      convert hdiv using 1
      rw [hsub]
      field_simp [hd1_ne]
    have hg_cont : Continuous (fun θ : ℝ => (2 * Real.sin (θ / 2)) ^ (d - 2) * Real.cos (θ / 2)) :=
      (((continuous_const.mul (Real.continuous_sin.comp (continuous_id.div_const 2))).pow (d - 2)).mul
        (Real.continuous_cos.comp (continuous_id.div_const 2)))
    have hftc : (∫ θ in (0 : ℝ)..θ₀, (2 * Real.sin (θ / 2)) ^ (d - 2) * Real.cos (θ / 2)) =
        r ^ (d - 1) / ((d - 1 : ℕ) : ℝ) := by
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hF_deriv (hg_cont.intervalIntegrable 0 θ₀)]
      have hsin0 : Real.sin (0 / 2 : ℝ) = 0 := by simp
      have hsinθ0 : 2 * Real.sin (θ₀ / 2) = r := by
        dsimp only [θ₀]
        have hhalf : 2 * Real.arcsin (r / 2) / 2 = Real.arcsin (r / 2) := by ring
        rw [hhalf, Real.sin_arcsin hr2_mem.1 hr2_mem.2]; ring
      rw [hsinθ0, hsin0, mul_zero, zero_pow hd1_pos.ne', zero_div, sub_zero]
    rw [← hftc]
    refine intervalIntegral.integral_mono_on hθ0_nn
      (hf_cont.intervalIntegrable 0 θ₀) (hg_cont.intervalIntegrable 0 θ₀) fun θ hθ => ?_
    have hdouble : Real.sin θ = (2 * Real.sin (θ / 2)) * Real.cos (θ / 2) := by
      have h2 := Real.sin_two_mul (θ / 2)
      have : 2 * (θ / 2) = θ := by ring
      rw [this] at h2
      linarith
    have hsin_nn : 0 ≤ 2 * Real.sin (θ / 2) := by
      have h1 : 0 ≤ θ / 2 := by linarith [hθ.1]
      have h2 : θ / 2 ≤ Real.pi := by linarith [hθ.2, hθ0_le]
      exact mul_nonneg (by norm_num) (Real.sin_nonneg_of_nonneg_of_le_pi h1 h2)
    have hcos_nn : 0 ≤ Real.cos (θ / 2) :=
      Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ.1, Real.pi_pos], by linarith [hθ.2, hθ0_le]⟩
    have hcos_le1 : Real.cos (θ / 2) ≤ 1 := Real.cos_le_one _
    have hpow_le : (Real.cos (θ / 2)) ^ (d - 2) ≤ Real.cos (θ / 2) := by
      calc (Real.cos (θ / 2)) ^ (d - 2) ≤ (Real.cos (θ / 2)) ^ 1 :=
            pow_le_pow_of_le_one hcos_nn hcos_le1 hd2_ge1
        _ = Real.cos (θ / 2) := pow_one _
    rw [hdouble, mul_pow]
    exact mul_le_mul_of_nonneg_left hpow_le (pow_nonneg hsin_nn _)
  have hden_lb : Real.pi / ((d - 1 : ℕ) : ℝ) ≤
      (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) := by
    have hsplit : (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) =
        (∫ θ in (0 : ℝ)..(Real.pi / 2), (Real.sin θ) ^ (d - 2)) +
        (∫ θ in (Real.pi / 2)..Real.pi, (Real.sin θ) ^ (d - 2)) :=
      (intervalIntegral.integral_add_adjacent_intervals
        (hf_cont.intervalIntegrable 0 (Real.pi / 2))
        (hf_cont.intervalIntegrable (Real.pi / 2) Real.pi)).symm
    have hhalf_eq : (∫ θ in (Real.pi / 2)..Real.pi, (Real.sin θ) ^ (d - 2)) =
        (∫ θ in (0 : ℝ)..(Real.pi / 2), (Real.sin θ) ^ (d - 2)) := by
      have hcomp := intervalIntegral.integral_comp_sub_left
        (f := fun θ : ℝ => (Real.sin θ) ^ (d - 2)) (a := Real.pi / 2) (b := Real.pi) Real.pi
      have hsym : (∫ θ in (Real.pi / 2)..Real.pi, (Real.sin (Real.pi - θ)) ^ (d - 2)) =
          (∫ θ in (Real.pi / 2)..Real.pi, (Real.sin θ) ^ (d - 2)) :=
        intervalIntegral.integral_congr fun θ _ => by rw [Real.sin_pi_sub]
      rw [← hsym, hcomp]
      have h0 : Real.pi - Real.pi = 0 := by ring
      have hp2 : Real.pi - Real.pi / 2 = Real.pi / 2 := by ring
      rw [h0, hp2]
    have hlin_cont : Continuous (fun θ : ℝ => (2 / Real.pi * θ) ^ (d - 2)) :=
      (continuous_const.mul continuous_id).pow (d - 2)
    have hG_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) (Real.pi / 2),
        HasDerivAt (fun t => (Real.pi / 2) * (2 / Real.pi * t) ^ (d - 1) / ((d - 1 : ℕ) : ℝ))
          ((2 / Real.pi * θ) ^ (d - 2)) θ := by
      intro θ _
      have hlin : HasDerivAt (fun t : ℝ => 2 / Real.pi * t) (2 / Real.pi) θ := by
        simpa using (hasDerivAt_id θ).const_mul (2 / Real.pi)
      have hpow := (hlin.pow (d - 1)).const_mul (Real.pi / 2)
      have hdiv := hpow.div_const ((d - 1 : ℕ) : ℝ)
      convert hdiv using 1
      rw [hsub]
      field_simp [hd1_ne, Real.pi_pos.ne']
    have hftc_half : (∫ θ in (0 : ℝ)..(Real.pi / 2), (2 / Real.pi * θ) ^ (d - 2)) =
        Real.pi / (2 * ((d - 1 : ℕ) : ℝ)) := by
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hG_deriv
        (hlin_cont.intervalIntegrable 0 (Real.pi / 2))]
      have hc : 2 / Real.pi * (Real.pi / 2) = 1 := by field_simp [Real.pi_pos.ne']
      rw [hc, one_pow, mul_zero, zero_pow hd1_pos.ne', mul_zero, zero_div, sub_zero, mul_one]
      ring
    have hhalf_lb : Real.pi / (2 * ((d - 1 : ℕ) : ℝ)) ≤
        (∫ θ in (0 : ℝ)..(Real.pi / 2), (Real.sin θ) ^ (d - 2)) := by
      rw [← hftc_half]
      refine intervalIntegral.integral_mono_on (by positivity)
        (hlin_cont.intervalIntegrable 0 (Real.pi / 2))
        (hf_cont.intervalIntegrable 0 (Real.pi / 2)) fun θ hθ => ?_
      exact pow_le_pow_left₀ (mul_nonneg (by positivity) hθ.1) (Real.mul_le_sin hθ.1 hθ.2) (d - 2)
    rw [hsplit, hhalf_eq]
    have h2 : 2 * (Real.pi / (2 * ((d - 1 : ℕ) : ℝ))) = Real.pi / ((d - 1 : ℕ) : ℝ) := by
      field_simp [hd1_ne]
    linarith
  have hratio_ub : (∫ θ in (0 : ℝ)..θ₀, (Real.sin θ) ^ (d - 2)) /
      (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ≤ r ^ (d - 1) / Real.pi := by
    have hpi_d_pos : 0 < Real.pi / ((d - 1 : ℕ) : ℝ) := div_pos Real.pi_pos hd1_rpos
    have hden_pos : 0 < ∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2) :=
      lt_of_lt_of_le hpi_d_pos hden_lb
    calc (∫ θ in (0 : ℝ)..θ₀, (Real.sin θ) ^ (d - 2)) /
          (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2))
        ≤ (r ^ (d - 1) / ((d - 1 : ℕ) : ℝ)) /
          (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) :=
          div_le_div_of_nonneg_right hnum_ub hden_pos.le
      _ ≤ (r ^ (d - 1) / ((d - 1 : ℕ) : ℝ)) / (Real.pi / ((d - 1 : ℕ) : ℝ)) :=
          div_le_div_of_nonneg_left (by positivity) hpi_d_pos hden_lb
      _ = r ^ (d - 1) / Real.pi := by field_simp [hd1_ne, Real.pi_pos.ne']
  refine ⟨hnum_ub, hden_lb, hratio_ub, ?_, ?_⟩
  · have hpow : ((2 : ℝ) ^ (-(B : ℝ) / ((d - 1 : ℕ) : ℝ))) ^ (d - 1) = ((2 : ℝ) ^ B)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      have hcancel : -(B : ℝ) / ((d - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) = -(B : ℝ) :=
        div_mul_cancel₀ _ hd1_ne
      rw [hcancel, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2), Real.rpow_natCast]
    rw [hpow]
    have h2B : (2 : ℝ) ^ B ≠ 0 := by positivity
    field_simp [h2B, Real.pi_pos.ne']
  · rw [div_lt_one Real.pi_pos]
    linarith [Real.pi_gt_three]
