/-
  Thm4D1Proofs.lean
  =================
  Complete pure-kernel Lean 4.36 proofs for all 29 frozen theorems in `Thm4D1Spec.lean`,
  covering all 5 core theorem groups of Deliverable 2 (`4D-1`):
    1. Paper #2 Theorem 1 (Sason–Verdú Fisher–Rao chord bound)
    2. Paper #2 Lemma 1 & Theorem 2 (Discrete-routing MoE 3 dB/bit scaling law)
    3. Paper #2 Theorem 3 & Lemma 2 (CoT backtracking phase transition & Rényi-2 trace)
    4. Paper #3 Theorem 1 (Rank-1 multiplicative cone blow-up identity & NSR invariance)
    5. Paper #3 Theorem 5 (Exact block-g Hadamard gate commutator identity & contraction)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Thm4D1Defs
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

open scoped BigOperators Matrix

/-! ============================================================================
    GROUP 1: Paper #2 Theorem 1 (Sason–Verdú Fisher–Rao Chord Bound)
    ============================================================================ -/

/-- Auxiliary Sason–Verdú integrand `f_sv(u) = 2 u^2 log u - u^2 + 1`. -/
private noncomputable def fSV (u : ℝ) : ℝ :=
  2 * u ^ 2 * Real.log u - u ^ 2 + 1

/-- Auxiliary Sason–Verdú ratio `g_sv(u) = f_sv(u) / (u - 1)^2` (`g_sv(1) = 2`). -/
private noncomputable def gSV (u : ℝ) : ℝ :=
  if u = 1 then 2 else fSV u / (u - 1) ^ 2

private lemma cH_eq_half_gSV (t : ℝ) :
    cH t = gSV (Real.exp (t / 2)) / 2 := by
  by_cases ht : t = 0
  · subst ht
    simp [cH, gSV]
  · have hexp_ne : Real.exp (t / 2) ≠ 1 := by
      intro h
      have h0 : t / 2 = 0 := Real.exp_injective (by simpa using h)
      exact ht (by linarith)
    simp only [cH, gSV, ht, hexp_ne, ↓reduceIte, fSV]
    have hsq : Real.exp (t / 2) ^ 2 = Real.exp t := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring
    rw [hsq, Real.log_exp]
    have hden : Real.exp (t / 2) - 1 ≠ 0 := sub_ne_zero.mpr hexp_ne
    field_simp [hden]

private lemma kSV_pos_of_ne_one {u : ℝ} (hu : 0 < u) (hne : u ≠ 1) :
    0 < 1 - u + u * Real.log u := by
  have hlog : Real.log (u⁻¹) < u⁻¹ - 1 :=
    Real.log_lt_sub_one_of_pos (inv_pos.mpr hu) (inv_ne_one.mpr hne)
  rw [Real.log_inv] at hlog
  have hmul := mul_lt_mul_of_pos_left hlog hu
  have hinv : u * u⁻¹ = 1 := mul_inv_cancel₀ hu.ne'
  nlinarith

private lemma continuousOn_sum_fin {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ) (t : Set ℝ)
    (hf : ∀ i ∈ s, ContinuousOn (f i) t) :
    ContinuousOn (fun x => ∑ i ∈ s, f i x) t := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using continuousOn_const
  | insert a s ha ih =>
    have hfa : ContinuousOn (f a) t := hf a (Finset.mem_insert_self a s)
    have hfs : ContinuousOn (fun x => ∑ i ∈ s, f i x) t :=
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    have heq : (fun x => ∑ i ∈ insert a s, f i x) = fun x => f a x + ∑ i ∈ s, f i x := by
      ext x; exact Finset.sum_insert ha
    rw [heq]
    exact hfa.add hfs

private lemma hasDerivAt_fSV {x : ℝ} (hx0 : x ≠ 0) :
    HasDerivAt fSV (4 * x * Real.log x) x := by
  have ha : HasDerivAt (fun y : ℝ => 2 * y ^ 2) (4 * x) x := by
    convert ((hasDerivAt_pow 2 x).const_mul (2 : ℝ)) using 1
    ring
  have h1 : HasDerivAt (fun y : ℝ => 2 * y ^ 2 * Real.log y)
      (4 * x * Real.log x + 2 * x ^ 2 * x⁻¹) x :=
    ha.fun_mul (Real.hasDerivAt_log hx0)
  have h2 : HasDerivAt (fun y : ℝ => y ^ 2) (2 * x) x := by
    simpa using hasDerivAt_pow 2 x
  have h3 : HasDerivAt (fun y : ℝ => 2 * y ^ 2 * Real.log y - y ^ 2 + 1)
      (4 * x * Real.log x + 2 * x ^ 2 * x⁻¹ - 2 * x) x :=
    (h1.fun_sub h2).add_const (1 : ℝ)
  have hval : 4 * x * Real.log x + 2 * x ^ 2 * x⁻¹ - 2 * x = 4 * x * Real.log x := by
    field_simp [hx0]; ring
  rw [hval] at h3
  exact h3

private lemma hasDerivAt_qSV {x : ℝ} (hx0 : x ≠ 0) :
    HasDerivAt (fun y : ℝ => fSV y - 2 * (y - 1) ^ 2)
      (4 * (1 - x + x * Real.log x)) x := by
  have h1 := hasDerivAt_fSV hx0
  have ha : HasDerivAt (fun y : ℝ => y - 1) 1 x := (hasDerivAt_id x).sub_const 1
  have hb : HasDerivAt (fun y : ℝ => (y - 1) ^ 2) (2 * (x - 1)) x := by
    convert ha.fun_pow 2 using 1
    ring
  have h3 : HasDerivAt (fun y : ℝ => 2 * (y - 1) ^ 2) (4 * (x - 1)) x := by
    convert hb.const_mul (2 : ℝ) using 1
    ring
  have htot := h1.fun_sub h3
  have hval : 4 * x * Real.log x - 4 * (x - 1) = 4 * (1 - x + x * Real.log x) := by ring
  rw [hval] at htot
  exact htot

private lemma fSV_lt_two_sq_on_Ioo {u : ℝ} (hu0 : 0 < u) (hu1 : u < 1) :
    fSV u < 2 * (u - 1) ^ 2 := by
  let q : ℝ → ℝ := fun x => fSV x - 2 * (x - 1) ^ 2
  have hq_cont : ContinuousOn q (Set.Icc u 1) := by
    refine ContinuousOn.sub ?_ ?_
    · refine ContinuousOn.add (ContinuousOn.sub ?_ (continuousOn_pow 2)) continuousOn_const
      refine ContinuousOn.mul (continuousOn_const.mul (continuousOn_pow 2)) ?_
      exact Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le hu0 hx.1))
    · exact continuousOn_const.mul ((continuousOn_id.sub continuousOn_const).pow 2)
  have hq_strict : StrictMonoOn q (Set.Icc u 1) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc u 1) hq_cont
    intro x hx
    rw [interior_Icc] at hx
    have hx' : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hu0 hx.1, hx.2⟩
    rw [(hasDerivAt_qSV hx'.1.ne').deriv]
    have hk := kSV_pos_of_ne_one hx'.1 hx'.2.ne
    linarith
  have hlt := hq_strict ⟨le_refl u, hu1.le⟩ ⟨hu1.le, le_refl 1⟩ hu1
  have hq1 : q 1 = 0 := by simp [q, fSV]
  linarith

private lemma two_sq_lt_fSV_on_Ioi {u : ℝ} (hu1 : 1 < u) :
    2 * (u - 1) ^ 2 < fSV u := by
  let q : ℝ → ℝ := fun x => fSV x - 2 * (x - 1) ^ 2
  have hq_cont : ContinuousOn q (Set.Icc 1 u) := by
    refine ContinuousOn.sub ?_ ?_
    · refine ContinuousOn.add (ContinuousOn.sub ?_ (continuousOn_pow 2)) continuousOn_const
      refine ContinuousOn.mul (continuousOn_const.mul (continuousOn_pow 2)) ?_
      exact Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1))
    · exact continuousOn_const.mul ((continuousOn_id.sub continuousOn_const).pow 2)
  have hq_strict : StrictMonoOn q (Set.Icc 1 u) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc 1 u) hq_cont
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_qSV (ne_of_gt (lt_trans zero_lt_one hx.1))).deriv]
    have hk := kSV_pos_of_ne_one (lt_trans zero_lt_one hx.1) (ne_of_gt hx.1)
    linarith
  have hlt := hq_strict ⟨le_refl 1, hu1.le⟩ ⟨hu1.le, le_refl u⟩ hu1
  have hq1 : q 1 = 0 := by simp [q, fSV]
  linarith

private lemma hasDerivAt_NSV {x : ℝ} (hx0 : x ≠ 0) :
    HasDerivAt (fun y : ℝ => y ^ 2 - 1 - 2 * y * Real.log y)
      (2 * (x - 1 - Real.log x)) x := by
  have h1 : HasDerivAt (fun y : ℝ => y ^ 2 - 1) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x).sub_const 1
  have ha : HasDerivAt (fun y : ℝ => 2 * y) 2 x := by
    simpa using (hasDerivAt_id x).const_mul (2 : ℝ)
  have h2 : HasDerivAt (fun y : ℝ => 2 * y * Real.log y)
      (2 * Real.log x + 2 * x * x⁻¹) x :=
    ha.fun_mul (Real.hasDerivAt_log hx0)
  have htot := h1.fun_sub h2
  have hval : 2 * x - (2 * Real.log x + 2 * x * x⁻¹) = 2 * (x - 1 - Real.log x) := by
    field_simp [hx0]; ring
  rw [hval] at htot
  exact htot

private lemma numerator_sign_Ioo {u : ℝ} (hu0 : 0 < u) (hu1 : u < 1) :
    u ^ 2 - 1 - 2 * u * Real.log u < 0 := by
  let N : ℝ → ℝ := fun x => x ^ 2 - 1 - 2 * x * Real.log x
  have hN_cont : ContinuousOn N (Set.Icc u 1) := by
    refine ContinuousOn.sub (continuousOn_pow 2 |>.sub continuousOn_const) ?_
    refine ContinuousOn.mul (continuousOn_const.mul continuousOn_id) ?_
    exact Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le hu0 hx.1))
  have hN_strict : StrictMonoOn N (Set.Icc u 1) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc u 1) hN_cont
    intro x hx
    rw [interior_Icc] at hx
    have hx' : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hu0 hx.1, hx.2⟩
    rw [(hasDerivAt_NSV hx'.1.ne').deriv]
    have hlog := Real.log_lt_sub_one_of_pos hx'.1 hx'.2.ne
    linarith
  have hlt := hN_strict ⟨le_refl u, hu1.le⟩ ⟨hu1.le, le_refl 1⟩ hu1
  have hN1 : N 1 = 0 := by simp [N]
  linarith

private lemma numerator_sign_Ioi {u : ℝ} (hu1 : 1 < u) :
    0 < u ^ 2 - 1 - 2 * u * Real.log u := by
  let N : ℝ → ℝ := fun x => x ^ 2 - 1 - 2 * x * Real.log x
  have hN_cont : ContinuousOn N (Set.Icc 1 u) := by
    refine ContinuousOn.sub (continuousOn_pow 2 |>.sub continuousOn_const) ?_
    refine ContinuousOn.mul (continuousOn_const.mul continuousOn_id) ?_
    exact Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1))
  have hN_strict : StrictMonoOn N (Set.Icc 1 u) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc 1 u) hN_cont
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_NSV (ne_of_gt (lt_trans zero_lt_one hx.1))).deriv]
    have hlog := Real.log_lt_sub_one_of_pos (lt_trans zero_lt_one hx.1) (ne_of_gt hx.1)
    linarith
  have hlt := hN_strict ⟨le_refl 1, hu1.le⟩ ⟨hu1.le, le_refl u⟩ hu1
  have hN1 : N 1 = 0 := by simp [N]
  linarith

private lemma hasDerivAt_gSV_quot {u : ℝ} (hu0 : 0 < u) (hne : u ≠ 1) :
    HasDerivAt (fun x => fSV x / (x - 1) ^ 2)
      (2 * (u ^ 2 - 1 - 2 * u * Real.log u) / (u - 1) ^ 3) u := by
  have hsub : u - 1 ≠ 0 := sub_ne_zero.mpr hne
  have hnum : HasDerivAt fSV (4 * u * Real.log u) u := hasDerivAt_fSV hu0.ne'
  have hden : HasDerivAt (fun x : ℝ => (x - 1) ^ 2) (2 * (u - 1)) u := by
    have ha : HasDerivAt (fun x : ℝ => x - 1) 1 u := (hasDerivAt_id u).sub_const 1
    convert ha.fun_pow 2 using 1
    ring
  have hq := hnum.fun_div hden (pow_ne_zero 2 hsub)
  have hval : (4 * u * Real.log u * (u - 1) ^ 2 - fSV u * (2 * (u - 1))) / ((u - 1) ^ 2) ^ 2 =
      2 * (u ^ 2 - 1 - 2 * u * Real.log u) / (u - 1) ^ 3 := by
    simp only [fSV]
    field_simp [hsub]
    ring
  rw [hval] at hq
  exact hq

private lemma gSV_strictMonoOn_Ioo : StrictMonoOn gSV (Set.Ioo (0 : ℝ) 1) := by
  have h_eq : Set.EqOn gSV (fun x => fSV x / (x - 1) ^ 2) (Set.Ioo (0 : ℝ) 1) := by
    intro x hx
    simp [gSV, hx.2.ne]
  have hstrict : StrictMonoOn (fun x => fSV x / (x - 1) ^ 2) (Set.Ioo (0 : ℝ) 1) := by
    apply strictMonoOn_of_deriv_pos (convex_Ioo (0 : ℝ) 1)
    · refine ContinuousOn.div ?_ ((continuousOn_id.sub continuousOn_const).pow 2) ?_
      · refine ContinuousOn.add (ContinuousOn.sub ?_ (continuousOn_pow 2)) continuousOn_const
        refine ContinuousOn.mul (continuousOn_const.mul (continuousOn_pow 2)) ?_
        exact Real.continuousOn_log.mono (fun x hx => hx.1.ne')
      · intro x hx; exact pow_ne_zero 2 (sub_ne_zero.mpr hx.2.ne)
    · intro x hx
      rw [interior_Ioo] at hx
      rw [(hasDerivAt_gSV_quot hx.1 hx.2.ne).deriv]
      have hN : x ^ 2 - 1 - 2 * x * Real.log x < 0 := numerator_sign_Ioo hx.1 hx.2
      have hden : (x - 1) ^ 3 < 0 := Odd.pow_neg (by decide) (sub_neg.mpr hx.2)
      exact div_pos_of_neg_of_neg (by linarith) hden
  intro a ha b hb hab
  rw [h_eq ha, h_eq hb]
  exact hstrict ha hb hab

private lemma gSV_strictMonoOn_Ioi : StrictMonoOn gSV (Set.Ioi (1 : ℝ)) := by
  have h_eq : Set.EqOn gSV (fun x => fSV x / (x - 1) ^ 2) (Set.Ioi (1 : ℝ)) := by
    intro x hx
    have hx1 : 1 < x := hx
    simp [gSV, ne_of_gt hx1]
  have hstrict : StrictMonoOn (fun x => fSV x / (x - 1) ^ 2) (Set.Ioi (1 : ℝ)) := by
    apply strictMonoOn_of_deriv_pos (convex_Ioi (1 : ℝ))
    · refine ContinuousOn.div ?_ ((continuousOn_id.sub continuousOn_const).pow 2) ?_
      · refine ContinuousOn.add (ContinuousOn.sub ?_ (continuousOn_pow 2)) continuousOn_const
        refine ContinuousOn.mul (continuousOn_const.mul (continuousOn_pow 2)) ?_
        exact Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_trans zero_lt_one hx))
      · intro x hx; exact pow_ne_zero 2 (sub_ne_zero.mpr (ne_of_gt (show 1 < x from hx)))
    · intro x hx
      rw [interior_Ioi] at hx
      have hx1 : 1 < x := hx
      rw [(hasDerivAt_gSV_quot (lt_trans zero_lt_one hx1) (ne_of_gt hx1)).deriv]
      have hN : 0 < x ^ 2 - 1 - 2 * x * Real.log x := numerator_sign_Ioi hx1
      have hden : 0 < (x - 1) ^ 3 := pow_pos (sub_pos.mpr hx1) 3
      exact div_pos (by linarith) hden
  intro a ha b hb hab
  rw [h_eq ha, h_eq hb]
  exact hstrict ha hb hab

private lemma gSV_strictMonoOn_Ici : StrictMonoOn gSV (Set.Ici (0 : ℝ)) := by
  have h0_lt_Ioo : ∀ u, 0 < u → u < 1 → gSV 0 < gSV u := by
    intro u hu0 hu1
    have hg0 : gSV 0 = 1 := by simp [gSV, fSV]
    rw [hg0]
    simp only [gSV, hu1.ne, ↓reduceIte]
    rw [one_lt_div (pow_pos (sub_ne_zero.mpr hu1.ne |> fun h => by
      have : 0 < (u - 1) ^ 2 := sq_pos_of_ne_zero h
      exact this) 1 |> fun h => by simpa using h)]
    have hk := kSV_pos_of_ne_one hu0 hu1.ne
    have hdiff : fSV u - (u - 1) ^ 2 = 2 * u * (1 - u + u * Real.log u) := by
      simp only [fSV]; ring
    nlinarith
  have hIoo_lt_1 : ∀ u, 0 < u → u < 1 → gSV u < gSV 1 := by
    intro u hu0 hu1
    simp only [gSV, hu1.ne, ↓reduceIte]
    rw [div_lt_iff₀ (sq_pos_of_ne_zero (sub_ne_zero.mpr hu1.ne))]
    exact fSV_lt_two_sq_on_Ioo hu0 hu1
  have h1_lt_Ioi : ∀ u, 1 < u → gSV 1 < gSV u := by
    intro u hu1
    simp only [gSV, ne_of_gt hu1, ↓reduceIte]
    rw [lt_div_iff₀ (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_gt hu1)))]
    exact two_sq_lt_fSV_on_Ioi hu1
  intro a ha b hb hab
  have ha0 : 0 ≤ a := ha
  by_cases ha_eq : a = 0
  · subst ha_eq
    rcases lt_trichotomy b 1 with hb1 | rfl | hb1
    · exact h0_lt_Ioo b hab hb1
    · simp [gSV, fSV]
    · exact lt_trans (by simp [gSV, fSV] : gSV 0 < gSV 1) (h1_lt_Ioi b hb1)
  · have ha_pos : 0 < a := lt_of_le_of_ne ha0 (Ne.symm ha_eq)
    rcases lt_trichotomy a 1 with ha1 | rfl | ha1
    · rcases lt_trichotomy b 1 with hb1 | rfl | hb1
      · exact gSV_strictMonoOn_Ioo ⟨ha_pos, ha1⟩ ⟨lt_trans ha_pos hab, hb1⟩ hab
      · exact hIoo_lt_1 a ha_pos ha1
      · exact lt_trans (hIoo_lt_1 a ha_pos ha1) (h1_lt_Ioi b hb1)
    · exact h1_lt_Ioi b hab
    · exact gSV_strictMonoOn_Ioi ha1 (lt_trans ha1 hab) hab

theorem cH_strictMono : StrictMonoOn cH (Set.Ici (0 : ℝ)) := by
  intro a ha b hb hab
  rw [cH_eq_half_gSV a, cH_eq_half_gSV b]
  have hlt : Real.exp (a / 2) < Real.exp (b / 2) := Real.exp_lt_exp.mpr (by linarith)
  have hg := gSV_strictMonoOn_Ici (Real.exp_pos _).le (Real.exp_pos _).le hlt
  linarith

theorem cH_ge_one (t : ℝ) (ht : 0 ≤ t) : 1 ≤ cH t := by
  by_cases h0 : t = 0
  · subst h0; simp [cH]
  · have hlt := cH_strictMono (Set.mem_Ici.mpr (le_refl 0)) ht (lt_of_le_of_ne ht (Ne.symm h0))
    have hc0 : cH 0 = 1 := by simp [cH]
    linarith

theorem cH_lt_linear (t : ℝ) (ht : 0 < t) : cH t < 1 + t / 2 := by
  rw [cH_eq_half_gSV t]
  set u := Real.exp (t / 2) with hu_def
  have hu1 : 1 < u := Real.one_lt_exp_iff.mpr (by linarith)
  have hlogu : Real.log u = t / 2 := Real.log_exp (t / 2)
  suffices hgoal : gSV u < 2 + 2 * Real.log u by linarith
  simp only [gSV, ne_of_gt hu1, ↓reduceIte]
  rw [div_lt_iff₀ (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_gt hu1)))]
  -- h(x) = (2 + 2 log x)(x - 1)^2 - fSV(x) = 3 x^2 - 4 x + 1 - 4 x log x + 2 log x
  let h : ℝ → ℝ := fun x => 3 * x ^ 2 - 4 * x + 1 - 4 * x * Real.log x + 2 * Real.log x
  let h' : ℝ → ℝ := fun x => 6 * x - 8 + 2 * x⁻¹ - 4 * Real.log x
  have hh_eq : ∀ x, (2 + 2 * Real.log x) * (x - 1) ^ 2 - fSV x = h x := by
    intro x; simp only [fSV, h]; ring
  suffices hh_pos : 0 < h u by
    have := hh_eq u
    linarith
  have hh'_deriv : ∀ x ∈ Set.Ioi (1 : ℝ),
      HasDerivAt h' (2 * (3 * x + 1) * (x - 1) / x ^ 2) x := by
    intro x hx
    have hx0 : x ≠ 0 := ne_of_gt (lt_trans zero_lt_one hx)
    have d1 : HasDerivAt (fun x : ℝ => 6 * x - 8) 6 x := by
      simpa using ((hasDerivAt_id x).const_mul (6 : ℝ)).sub_const 8
    have d2 : HasDerivAt (fun x : ℝ => 2 * x⁻¹) (2 * (-(x ^ 2)⁻¹)) x := by
      exact (hasDerivAt_inv hx0).const_mul 2
    have d3 : HasDerivAt (fun x : ℝ => 4 * Real.log x) (4 * x⁻¹) x := by
      exact (Real.hasDerivAt_log hx0).const_mul 4
    convert (d1.add d2).sub d3 using 1
    field_simp [hx0]
    ring
  have hh'_cont : ContinuousOn h' (Set.Icc 1 u) := by
    refine ContinuousOn.sub (ContinuousOn.add ?_ ?_) ?_
    · exact (continuousOn_const.mul continuousOn_id).sub continuousOn_const
    · exact continuousOn_const.mul
        (continuousOn_inv₀.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1)))
    · exact continuousOn_const.mul
        (Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1)))
  have hh'_strict : StrictMonoOn h' (Set.Icc 1 u) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc 1 u) hh'_cont
    intro x hx
    rw [interior_Icc] at hx
    rw [(hh'_deriv x hx.1).deriv]
    have hx_pos : 0 < x := lt_trans zero_lt_one hx.1
    exact div_pos (by nlinarith [hx.1]) (sq_pos_of_pos hx_pos)
  have hh_deriv : ∀ x ∈ Set.Ioi (1 : ℝ), HasDerivAt h (h' x) x := by
    intro x hx
    have hx0 : x ≠ 0 := ne_of_gt (lt_trans zero_lt_one hx)
    have d1 : HasDerivAt (fun y : ℝ => 3 * y ^ 2 - 4 * y + 1) (6 * x - 4) x := by
      have a1 : HasDerivAt (fun y : ℝ => 3 * y ^ 2) (6 * x) x := by
        convert (hasDerivAt_pow 2 x).const_mul (3 : ℝ) using 1; ring
      have a2 : HasDerivAt (fun y : ℝ => 4 * y) 4 x := by
        simpa using (hasDerivAt_id x).const_mul (4 : ℝ)
      exact (a1.fun_sub a2).add_const 1
    have d2 : HasDerivAt (fun y : ℝ => 4 * y * Real.log y)
        (4 * Real.log x + (4 * x) * x⁻¹) x := by
      have a1 : HasDerivAt (fun y : ℝ => 4 * y) 4 x := by
        simpa using (hasDerivAt_id x).const_mul (4 : ℝ)
      exact a1.fun_mul (Real.hasDerivAt_log hx0)
    have d3 : HasDerivAt (fun y : ℝ => 2 * Real.log y) (2 * x⁻¹) x :=
      (Real.hasDerivAt_log hx0).const_mul 2
    have htot := (d1.fun_sub d2).fun_add d3
    have hval : 6 * x - 4 - (4 * Real.log x + 4 * x * x⁻¹) + 2 * x⁻¹ = h' x := by
      simp only [h']; field_simp [hx0]; ring
    rw [hval] at htot
    exact htot
  have hh_cont : ContinuousOn h (Set.Icc 1 u) := by
    refine ContinuousOn.add (ContinuousOn.sub ?_ ?_) ?_
    · exact ((continuousOn_const.mul (continuousOn_pow 2)).sub
        (continuousOn_const.mul continuousOn_id)).add continuousOn_const
    · exact (continuousOn_const.mul continuousOn_id).mul
        (Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1)))
    · exact continuousOn_const.mul
        (Real.continuousOn_log.mono (fun x hx => ne_of_gt (lt_of_lt_of_le zero_lt_one hx.1)))
  have hh_strict : StrictMonoOn h (Set.Icc 1 u) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc 1 u) hh_cont
    intro x hx
    rw [interior_Icc] at hx
    rw [(hh_deriv x hx.1).deriv]
    have h1 : h' 1 = 0 := by simp [h']; ring
    have hlt := hh'_strict ⟨le_refl 1, hu1.le⟩ ⟨hx.1.le, hx.2.le⟩ hx.1
    linarith
  have h0 : h 1 = 0 := by simp [h]; ring
  have hlt := hh_strict ⟨le_refl 1, hu1.le⟩ ⟨hu1.le, le_refl u⟩ hu1
  linarith

theorem sason_verdu_pointwise_kl_hellinger {V : ℕ} (p q : Fin V → ℝ) (ω : ℝ)
    (hp : IsProbDist p) (hq : IsProbDist q) (hω : 0 ≤ ω)
    (hratio : ∀ y : Fin V, p y ≤ Real.exp ω * q y) :
    klDiv p q ≤ 2 * cH ω * hellingerSq p q ∧
    2 * cH ω * hellingerSq p q ≤ (2 + ω) * hellingerSq p q := by
  have h_hell_nonneg : 0 ≤ hellingerSq p q :=
    Finset.sum_nonneg (fun y _ => sq_nonneg _)
  have h_second : 2 * cH ω * hellingerSq p q ≤ (2 + ω) * hellingerSq p q := by
    have hc : 2 * cH ω ≤ 2 + ω := by
      by_cases h0 : ω = 0
      · subst h0; simp [cH]
      · have hlt := cH_lt_linear ω (lt_of_le_of_ne hω (Ne.symm h0))
        linarith
    exact mul_le_mul_of_nonneg_right hc h_hell_nonneg
  refine ⟨?_, h_second⟩
  -- Rewrite klDiv p q = ∑ y, (p y * log (p y / q y) - p y + q y)
  have hkl_shift : klDiv p q = ∑ y : Fin V, (p y * Real.log (p y / q y) - p y + q y) := by
    simp only [klDiv, Finset.sum_add_distrib, Finset.sum_sub_distrib, hp.2, hq.2]
    ring
  rw [hkl_shift, hellingerSq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro y _
  have hpy : 0 ≤ p y := hp.1 y
  have hqy : 0 ≤ q y := hq.1 y
  by_cases hqy0 : q y = 0
  · have hpy0 : p y = 0 := le_antisymm (by simpa [hqy0] using hratio y) hpy
    simp [hpy0, hqy0]
  · have hqy_pos : 0 < q y := lt_of_le_of_ne hqy (Ne.symm hqy0)
    set u := Real.sqrt (p y / q y) with hu_def
    have hu_nonneg : 0 ≤ u := Real.sqrt_nonneg _
    have hu_sq : u ^ 2 = p y / q y := Real.sq_sqrt (div_nonneg hpy hqy_pos.le)
    have hpy_eq : p y = q y * u ^ 2 := by
      rw [hu_sq]; field_simp [hqy0]
    have hterm_lhs : p y * Real.log (p y / q y) - p y + q y = q y * fSV u := by
      rw [← hu_sq, hpy_eq, fSV]
      by_cases hu0 : u = 0
      · simp [hu0]
      · rw [Real.log_pow]; push_cast; ring
    have hterm_rhs : (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2 = q y * (u - 1) ^ 2 := by
      rw [hu_def, Real.sqrt_div hpy]
      have hsq : Real.sqrt (q y) ^ 2 = q y := Real.sq_sqrt hqy_pos.le
      have hsqrt_ne : Real.sqrt (q y) ≠ 0 := (Real.sqrt_pos.mpr hqy_pos).ne'
      have : Real.sqrt (p y) - Real.sqrt (q y) = Real.sqrt (q y) * (Real.sqrt (p y) / Real.sqrt (q y) - 1) := by
        field_simp [hsqrt_ne]
      rw [this, mul_pow, hsq]
    rw [hterm_lhs, hterm_rhs]
    have hu_le : u ≤ Real.exp (ω / 2) := by
      have h1 : p y / q y ≤ Real.exp ω := (div_le_iff₀ hqy_pos).mpr (hratio y)
      have h2 : Real.exp ω = (Real.exp (ω / 2)) ^ 2 := by
        rw [← Real.exp_nat_mul]; congr 1; ring
      rw [hu_def]
      calc Real.sqrt (p y / q y) ≤ Real.sqrt (Real.exp ω) := Real.sqrt_le_sqrt h1
        _ = Real.sqrt ((Real.exp (ω / 2)) ^ 2) := by rw [h2]
        _ = Real.exp (ω / 2) := Real.sqrt_sq (Real.exp_pos _).le
    have hg_le : gSV u ≤ 2 * cH ω := by
      rw [cH_eq_half_gSV ω]
      have hmon : gSV u ≤ gSV (Real.exp (ω / 2)) :=
        gSV_strictMonoOn_Ici.monotoneOn hu_nonneg (Real.exp_pos _).le hu_le
      linarith
    have hf_le : fSV u ≤ gSV u * (u - 1) ^ 2 := by
      by_cases hu1 : u = 1
      · rw [hu1]; simp [fSV, gSV]
      · simp only [gSV, hu1, ↓reduceIte]
        rw [div_mul_cancel₀ _ (pow_ne_zero 2 (sub_ne_zero.mpr hu1))]
    have hstep : fSV u ≤ (2 * cH ω) * (u - 1) ^ 2 :=
      le_trans hf_le (mul_le_mul_of_nonneg_right hg_le (sq_nonneg _))
    have hmul := mul_le_mul_of_nonneg_left hstep hqy_pos.le
    linarith

private lemma softmax_isProbDist {V : ℕ} [NeZero V] (z : Fin V → ℝ) :
    IsProbDist (softmax z) := by
  have hZ : 0 < ∑ y : Fin V, Real.exp (z y) :=
    Finset.sum_pos (fun y _ => Real.exp_pos _) Finset.univ_nonempty
  refine ⟨fun y => div_nonneg (Real.exp_pos _).le hZ.le, ?_⟩
  simp only [softmax, ← Finset.sum_div]
  exact div_self hZ.ne'

private lemma softmax_pos {V : ℕ} [NeZero V] (z : Fin V → ℝ) (y : Fin V) :
    0 < softmax z y := by
  have hZ : 0 < ∑ y' : Fin V, Real.exp (z y') :=
    Finset.sum_pos (fun y' _ => Real.exp_pos _) Finset.univ_nonempty
  exact div_pos (Real.exp_pos _) hZ

private lemma osc_nonneg {V : ℕ} [NeZero V] (v : Fin V → ℝ) : 0 ≤ osc v := by
  unfold osc
  obtain ⟨y, hy⟩ := Finset.univ_nonempty (α := Fin V)
  have h1 : Finset.univ.inf' Finset.univ_nonempty v ≤ v y := Finset.inf'_le v hy
  have h2 : v y ≤ Finset.univ.sup' Finset.univ_nonempty v := Finset.le_sup' v hy
  linarith

theorem softmax_likelihood_ratio_le_exp_osc {V : ℕ} [NeZero V] (z Δz : Fin V → ℝ) :
    ∀ y : Fin V, softmax z y ≤ Real.exp (osc Δz) * softmax (z + Δz) y := by
  intro y
  have hZ0 : 0 < ∑ y' : Fin V, Real.exp (z y') :=
    Finset.sum_pos (fun y' _ => Real.exp_pos _) Finset.univ_nonempty
  have hZ1 : 0 < ∑ y' : Fin V, Real.exp ((z + Δz) y') :=
    Finset.sum_pos (fun y' _ => Real.exp_pos _) Finset.univ_nonempty
  simp only [softmax]
  rw [mul_div_assoc', div_le_div_iff₀ hZ0 hZ1]
  have hsum : ∑ y' : Fin V, Real.exp ((z + Δz) y') ≤
      Real.exp (osc Δz + Δz y) * ∑ y' : Fin V, Real.exp (z y') := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro y' _
    have hdiff : Δz y' - Δz y ≤ osc Δz := by
      unfold osc
      have h1 : Δz y' ≤ Finset.univ.sup' Finset.univ_nonempty Δz :=
        Finset.le_sup' Δz (Finset.mem_univ y')
      have h2 : Finset.univ.inf' Finset.univ_nonempty Δz ≤ Δz y :=
        Finset.inf'_le Δz (Finset.mem_univ y)
      linarith
    have hle : (z + Δz) y' ≤ (osc Δz + Δz y) + z y' := by
      simp only [Pi.add_apply]; linarith
    calc Real.exp ((z + Δz) y') ≤ Real.exp ((osc Δz + Δz y) + z y') := Real.exp_le_exp.mpr hle
      _ = Real.exp (osc Δz + Δz y) * Real.exp (z y') := Real.exp_add _ _
  have h1 := mul_le_mul_of_nonneg_left hsum (Real.exp_pos (z y)).le
  calc Real.exp (z y) * ∑ y' : Fin V, Real.exp ((z + Δz) y')
      ≤ Real.exp (z y) * (Real.exp (osc Δz + Δz y) * ∑ y' : Fin V, Real.exp (z y')) := h1
    _ = Real.exp (osc Δz) * Real.exp ((z + Δz) y) * ∑ y' : Fin V, Real.exp (z y') := by
        simp only [Pi.add_apply, Real.exp_add]
        ring

theorem softmax_kl_le_cH_hellinger {V : ℕ} [NeZero V] (z Δz : Fin V → ℝ) :
    klDiv (softmax z) (softmax (z + Δz)) ≤
      2 * cH (osc Δz) * hellingerSq (softmax z) (softmax (z + Δz)) :=
  (sason_verdu_pointwise_kl_hellinger (softmax z) (softmax (z + Δz)) (osc Δz)
    (softmax_isProbDist z) (softmax_isProbDist (z + Δz)) (osc_nonneg Δz)
    (softmax_likelihood_ratio_le_exp_osc z Δz)).1

private lemma isC1_z_continuousOn {X V : ℕ}
    {z₀ z₁ : Fin X → Fin V → ℝ} {z dz : Fin X → ℝ → Fin V → ℝ}
    (hpath : IsC1LogitPath z₀ z₁ z dz) (x : Fin X) (y : Fin V) :
    ContinuousOn (fun s => z x s y) (Set.uIcc (0 : ℝ) 1) := by
  intro t ht
  exact (hpath.2.2.1 x y t ht).continuousAt.continuousWithinAt

private lemma softmax_continuousOn_of_path {X V : ℕ} [NeZero V]
    {z₀ z₁ : Fin X → Fin V → ℝ} {z dz : Fin X → ℝ → Fin V → ℝ}
    (hpath : IsC1LogitPath z₀ z₁ z dz) (x : Fin X) (y : Fin V) :
    ContinuousOn (fun s => softmax (z x s) y) (Set.uIcc (0 : ℝ) 1) := by
  unfold softmax
  refine ContinuousOn.div ?_ ?_ ?_
  · exact Real.continuous_exp.comp_continuousOn (isC1_z_continuousOn hpath x y)
  · exact continuousOn_sum_fin Finset.univ (fun y' s => Real.exp (z x s y')) _ (fun y' _ =>
      Real.continuous_exp.comp_continuousOn (isC1_z_continuousOn hpath x y'))
  · intro s _
    exact (Finset.sum_pos (fun y' _ => Real.exp_pos (z x s y')) Finset.univ_nonempty).ne'

private lemma fisherSpeedSq_continuousOn {X V : ℕ} [NeZero V]
    (w : Fin X → ℝ) {z₀ z₁ : Fin X → Fin V → ℝ} {z dz : Fin X → ℝ → Fin V → ℝ}
    (hpath : IsC1LogitPath z₀ z₁ z dz) :
    ContinuousOn (fisherSpeedSq w z dz) (Set.uIcc (0 : ℝ) 1) := by
  unfold fisherSpeedSq
  refine continuousOn_sum_fin Finset.univ
    (fun x t => w x * ∑ y : Fin V, softmax (z x t) y *
      (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') ^ 2)
    (Set.uIcc (0 : ℝ) 1) (fun x _ => ?_)
  refine continuousOn_const.mul (continuousOn_sum_fin Finset.univ
    (fun y t => softmax (z x t) y *
      (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') ^ 2)
    (Set.uIcc (0 : ℝ) 1) (fun y _ => ?_))
  refine (softmax_continuousOn_of_path hpath x y).mul ?_
  refine ContinuousOn.pow (ContinuousOn.sub (hpath.2.2.2 x y) ?_) 2
  exact continuousOn_sum_fin Finset.univ
    (fun y' t => softmax (z x t) y' * dz x t y')
    (Set.uIcc (0 : ℝ) 1)
    (fun y' _ => (softmax_continuousOn_of_path hpath x y').mul (hpath.2.2.2 x y'))

private lemma fisherSpeedSq_nonneg {X V : ℕ} [NeZero V]
    (w : Fin X → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) (hw : IsProbDist w) (t : ℝ) :
    0 ≤ fisherSpeedSq w z dz t := by
  unfold fisherSpeedSq
  refine Finset.sum_nonneg (fun x _ => mul_nonneg (hw.1 x) ?_)
  refine Finset.sum_nonneg (fun y _ => mul_nonneg (softmax_pos _ _).le (sq_nonneg _))

theorem chordLength_sq_le_two_chordEnergy {X V : ℕ} [NeZero V]
    (w : Fin X → ℝ) (z₀ z₁ : Fin X → Fin V → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ)
    (hw : IsProbDist w) (hpath : IsC1LogitPath z₀ z₁ z dz) :
    (chordLength w z dz) ^ 2 ≤ 2 * chordEnergy w z dz := by
  set L := chordLength w z dz with hL_def
  have hv_sq_cont : ContinuousOn (fisherSpeedSq w z dz) (Set.uIcc (0 : ℝ) 1) :=
    fisherSpeedSq_continuousOn w hpath
  have hv_cont : ContinuousOn (fisherSpeed w z dz) (Set.uIcc (0 : ℝ) 1) :=
    Real.continuous_sqrt.comp_continuousOn hv_sq_cont
  have hv_int : IntervalIntegrable (fisherSpeed w z dz) MeasureTheory.volume 0 1 :=
    hv_cont.intervalIntegrable
  have hv_sq_int : IntervalIntegrable (fisherSpeedSq w z dz) MeasureTheory.volume 0 1 :=
    hv_sq_cont.intervalIntegrable
  have hsq_eq : ∀ t, (fisherSpeed w z dz t - L) ^ 2 =
      fisherSpeedSq w z dz t - 2 * L * fisherSpeed w z dz t + L ^ 2 := by
    intro t
    have hsq : fisherSpeed w z dz t ^ 2 = fisherSpeedSq w z dz t :=
      Real.sq_sqrt (fisherSpeedSq_nonneg w z dz hw t)
    nlinarith
  have hnonneg : 0 ≤ ∫ t in (0 : ℝ)..1, (fisherSpeed w z dz t - L) ^ 2 :=
    intervalIntegral.integral_nonneg (by norm_num) (fun t _ => sq_nonneg _)
  have heval : (∫ t in (0 : ℝ)..1, (fisherSpeed w z dz t - L) ^ 2) =
      (∫ t in (0 : ℝ)..1, fisherSpeedSq w z dz t) - L ^ 2 := by
    simp_rw [hsq_eq]
    rw [intervalIntegral.integral_add (hv_sq_int.sub (hv_int.const_mul (2 * L)))
          intervalIntegrable_const,
        intervalIntegral.integral_sub hv_sq_int (hv_int.const_mul (2 * L)),
        intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const]
    simp only [sub_zero, smul_eq_mul, one_mul]
    unfold chordLength at hL_def
    rw [← hL_def]
    ring
  rw [heval] at hnonneg
  unfold chordEnergy
  linarith

private lemma hasDerivAt_two_sqrt_softmax {X V : ℕ} [NeZero V]
    {z₀ z₁ : Fin X → Fin V → ℝ} {z dz : Fin X → ℝ → Fin V → ℝ}
    (hpath : IsC1LogitPath z₀ z₁ z dz) (x : Fin X) (y : Fin V)
    {t : ℝ} (ht : t ∈ Set.uIcc (0 : ℝ) 1) :
    HasDerivAt (fun s => 2 * Real.sqrt (softmax (z x s) y))
      (Real.sqrt (softmax (z x t) y) *
        (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y')) t := by
  have hZ : 0 < ∑ y' : Fin V, Real.exp (z x t y') :=
    Finset.sum_pos (fun y' _ => Real.exp_pos _) Finset.univ_nonempty
  have hnum : HasDerivAt (fun s => Real.exp (z x s y))
      (Real.exp (z x t y) * dz x t y) t :=
    (hpath.2.2.1 x y t ht).exp
  have hden : HasDerivAt (fun s => ∑ y' : Fin V, Real.exp (z x s y'))
      (∑ y' : Fin V, Real.exp (z x t y') * dz x t y') t :=
    HasDerivAt.fun_sum (fun y' _ => (hpath.2.2.1 x y' t ht).exp)
  have hp_deriv : HasDerivAt (fun s => softmax (z x s) y)
      (softmax (z x t) y * (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y')) t := by
    have hdiv := hnum.fun_div hden hZ.ne'
    have hval : (Real.exp (z x t y) * dz x t y * (∑ y' : Fin V, Real.exp (z x t y')) -
          Real.exp (z x t y) * (∑ y' : Fin V, Real.exp (z x t y') * dz x t y')) /
        (∑ y' : Fin V, Real.exp (z x t y')) ^ 2 =
        softmax (z x t) y * (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') := by
      simp only [softmax]
      have hsum_eq : ∑ y' : Fin V, Real.exp (z x t y') / (∑ y'' : Fin V, Real.exp (z x t y'')) * dz x t y' =
          (∑ y' : Fin V, Real.exp (z x t y') * dz x t y') / (∑ y'' : Fin V, Real.exp (z x t y'')) := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun y' _ => by ring)
      rw [hsum_eq]
      field_simp [hZ.ne']
    rw [hval] at hdiv
    exact hdiv
  have hp_pos : 0 < softmax (z x t) y := softmax_pos (z x t) y
  have hsqrt : HasDerivAt (fun s => Real.sqrt (softmax (z x s) y))
      ((softmax (z x t) y * (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y')) /
        (2 * Real.sqrt (softmax (z x t) y))) t :=
    hp_deriv.sqrt hp_pos.ne'
  have h2 := hsqrt.const_mul (2 : ℝ)
  have hval2 : 2 * (softmax (z x t) y * (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') /
        (2 * Real.sqrt (softmax (z x t) y))) =
      Real.sqrt (softmax (z x t) y) *
        (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') := by
    have hsqrt_ne : Real.sqrt (softmax (z x t) y) ≠ 0 := (Real.sqrt_pos.mpr hp_pos).ne'
    have hsq : Real.sqrt (softmax (z x t) y) ^ 2 = softmax (z x t) y := Real.sq_sqrt hp_pos.le
    field_simp [hsqrt_ne]
    rw [hsq]
    ring
  rw [hval2] at h2
  exact h2

private lemma hellinger_le_quarter_chordLength_sq {X V : ℕ} [NeZero V]
    (w : Fin X → ℝ) (z₀ z₁ : Fin X → Fin V → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ)
    (hw : IsProbDist w) (hpath : IsC1LogitPath z₀ z₁ z dz) :
    2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) ≤
      chordLength w z dz := by
  -- Define velocity field F : ℝ → EuclideanSpace ℝ (Fin X × Fin V)
  let φ' : Fin X × Fin V → ℝ → ℝ := fun ⟨x, y⟩ t =>
    Real.sqrt (w x) * (Real.sqrt (softmax (z x t) y) *
      (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y'))
  let F : ℝ → EuclideanSpace ℝ (Fin X × Fin V) := fun t =>
    (WithLp.equiv 2 (Fin X × Fin V → ℝ)).symm (fun p => φ' p t)
  have hφ'_cont : ∀ p : Fin X × Fin V, ContinuousOn (φ' p) (Set.uIcc (0 : ℝ) 1) := by
    intro ⟨x, y⟩
    refine continuousOn_const.mul ((Real.continuous_sqrt.comp_continuousOn
      (softmax_continuousOn_of_path hpath x y)).mul ?_)
    refine ContinuousOn.sub (hpath.2.2.2 x y) ?_
    exact continuousOn_sum_fin Finset.univ _ _ (fun y' _ =>
      (softmax_continuousOn_of_path hpath x y').mul (hpath.2.2.2 x y'))
  have hF_cont : ContinuousOn F (Set.uIcc (0 : ℝ) 1) := by
    have heq : F = (EuclideanSpace.equiv (Fin X × Fin V) ℝ).symm ∘ (fun t p => φ' p t) := rfl
    rw [heq]
    exact (EuclideanSpace.equiv (Fin X × Fin V) ℝ).symm.continuous.comp_continuousOn
      (continuousOn_pi.mpr hφ'_cont)
  have hF_int : IntervalIntegrable F MeasureTheory.volume 0 1 := hF_cont.intervalIntegrable
  have hnorm_F : ∀ t, ‖F t‖ = fisherSpeed w z dz t := by
    intro t
    rw [EuclideanSpace.norm_eq]
    unfold fisherSpeed fisherSpeedSq
    congr 1
    have hprod : ∑ p : Fin X × Fin V, ‖F t p‖ ^ 2 =
        ∑ x : Fin X, ∑ y : Fin V, (φ' (x, y) t) ^ 2 := by
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl (fun x _ => Finset.sum_congr rfl (fun y _ => ?_))
      simp [F, Real.norm_eq_abs, sq_abs]
    rw [hprod]
    refine Finset.sum_congr rfl (fun x _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    simp only [φ']
    have hw_sq : Real.sqrt (w x) ^ 2 = w x := Real.sq_sqrt (hw.1 x)
    have hp_sq : Real.sqrt (softmax (z x t) y) ^ 2 = softmax (z x t) y :=
      Real.sq_sqrt (softmax_pos (z x t) y).le
    have : (Real.sqrt (w x) * (Real.sqrt (softmax (z x t) y) *
        (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y'))) ^ 2 =
        Real.sqrt (w x) ^ 2 * (Real.sqrt (softmax (z x t) y) ^ 2 *
        (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') ^ 2) := by ring
    rw [this, hw_sq, hp_sq]
  have hcoord : ∀ p : Fin X × Fin V,
      (∫ t in (0 : ℝ)..1, F t) p =
        Real.sqrt (w p.1) *
          (2 * Real.sqrt (softmax (z₁ p.1) p.2) - 2 * Real.sqrt (softmax (z₀ p.1) p.2)) := by
    intro ⟨x, y⟩
    have hproj : (EuclideanSpace.proj (𝕜 := ℝ) (x, y)) (∫ t in (0 : ℝ)..1, F t) =
        ∫ t in (0 : ℝ)..1, (EuclideanSpace.proj (𝕜 := ℝ) (x, y)) (F t) :=
      (ContinuousLinearMap.intervalIntegral_comp_comm _ hF_int).symm
    change (EuclideanSpace.proj (𝕜 := ℝ) (x, y)) (∫ t in (0 : ℝ)..1, F t) = _
    rw [hproj]
    have hfun : (fun t => (EuclideanSpace.proj (𝕜 := ℝ) (x, y)) (F t)) = φ' (x, y) := rfl
    rw [hfun]
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f := fun s => Real.sqrt (w x) * (2 * Real.sqrt (softmax (z x s) y)))
      (f' := φ' (x, y))
      (fun t ht => (hasDerivAt_two_sqrt_softmax hpath x y ht).const_mul (Real.sqrt (w x)))
      (hφ'_cont (x, y)).intervalIntegrable
    rw [hftc]
    have hz0 : z x 0 = z₀ x := funext (hpath.1 x)
    have hz1 : z x 1 = z₁ x := funext (hpath.2.1 x)
    rw [hz0, hz1]
    ring
  have hnorm_int : ‖∫ t in (0 : ℝ)..1, F t‖ =
      2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) := by
    rw [EuclideanSpace.norm_eq]
    have hsum_eq : ∑ p : Fin X × Fin V, ‖(∫ t in (0 : ℝ)..1, F t) p‖ ^ 2 =
        4 * ∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)) := by
      rw [Fintype.sum_prod_type, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      unfold hellingerSq
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun y _ => ?_)
      rw [hcoord (x, y), Real.norm_eq_abs, sq_abs]
      have hw_sq : Real.sqrt (w x) ^ 2 = w x := Real.sq_sqrt (hw.1 x)
      have hcalc : (Real.sqrt (w x) *
          (2 * Real.sqrt (softmax (z₁ x) y) - 2 * Real.sqrt (softmax (z₀ x) y))) ^ 2 =
          4 * (Real.sqrt (w x) ^ 2 *
          (Real.sqrt (softmax (z₀ x) y) - Real.sqrt (softmax (z₁ x) y)) ^ 2) := by ring
      rw [hcalc, hw_sq]
    rw [hsum_eq, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h4]
  have hmink := intervalIntegral.norm_integral_le_integral_norm
    (μ := MeasureTheory.volume) (a := (0 : ℝ)) (b := 1) (f := F) (by norm_num)
  calc 2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)))
      = ‖∫ t in (0 : ℝ)..1, F t‖ := hnorm_int.symm
    _ ≤ ∫ t in (0 : ℝ)..1, ‖F t‖ := hmink
    _ = chordLength w z dz := by simp only [chordLength, hnorm_F]

theorem fisher_rao_chord_bound {X V : ℕ} [NeZero V]
    (w : Fin X → ℝ) (z₀ z₁ : Fin X → Fin V → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ)
    (ω_max : ℝ) (hw : IsProbDist w) (hpath : IsC1LogitPath z₀ z₁ z dz)
    (hω_nonneg : 0 ≤ ω_max)
    (hω : ∀ x : Fin X, osc (z₁ x - z₀ x) ≤ ω_max) :
    (∑ x : Fin X, w x * klDiv (softmax (z₀ x)) (softmax (z₁ x))) ≤
      (1 / 2 : ℝ) * cH ω_max * (geodesicDist w z₀ z₁) ^ 2 ∧
    (1 / 2 : ℝ) * cH ω_max * (geodesicDist w z₀ z₁) ^ 2 ≤
      cH ω_max * chordEnergy w z dz ∧
    cH ω_max * chordEnergy w z dz ≤
      (1 + ω_max / 2) * chordEnergy w z dz := by
  set S := { L : ℝ | ∃ z' dz', IsC1LogitPath z₀ z₁ z' dz' ∧ L = chordLength w z' dz' }
  have hS_nonempty : S.Nonempty := ⟨chordLength w z dz, z, dz, hpath, rfl⟩
  have hS_bdd : BddBelow S := by
    refine ⟨0, ?_⟩
    rintro L ⟨z', dz', _, rfl⟩
    exact intervalIntegral.integral_nonneg (by norm_num) (fun t _ => Real.sqrt_nonneg _)
  have hH_nonneg : 0 ≤ ∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)) :=
    Finset.sum_nonneg (fun x _ => mul_nonneg (hw.1 x) (Finset.sum_nonneg (fun _ _ => sq_nonneg _)))
  have h2sqrt_le_dF : 2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) ≤
      geodesicDist w z₀ z₁ := by
    apply le_csInf hS_nonempty
    rintro L ⟨z', dz', hpath', rfl⟩
    exact hellinger_le_quarter_chordLength_sq w z₀ z₁ z' dz' hw hpath'
  have hdF_nonneg : 0 ≤ geodesicDist w z₀ z₁ :=
    le_trans (by positivity) h2sqrt_le_dF
  have h4H_le_dF2 : 4 * (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) ≤
      (geodesicDist w z₀ z₁) ^ 2 := by
    have hsq := mul_self_le_mul_self (by positivity) h2sqrt_le_dF
    have h4 : (2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)))) *
        (2 * Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)))) =
        4 * (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) := by
      have : Real.sqrt (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) ^ 2 =
          ∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)) :=
        Real.sq_sqrt hH_nonneg
      nlinarith
    nlinarith
  have hcH_pos : 0 ≤ cH ω_max := le_trans (by norm_num) (cH_ge_one ω_max hω_nonneg)
  -- Step 1: expected KL ≤ (1/2) cH(ω_max) d_F^2
  have hstep1 : (∑ x : Fin X, w x * klDiv (softmax (z₀ x)) (softmax (z₁ x))) ≤
      (1 / 2 : ℝ) * cH ω_max * (geodesicDist w z₀ z₁) ^ 2 := by
    have hkl_le_H : (∑ x : Fin X, w x * klDiv (softmax (z₀ x)) (softmax (z₁ x))) ≤
        2 * cH ω_max * (∑ x : Fin X, w x * hellingerSq (softmax (z₀ x)) (softmax (z₁ x))) := by
      rw [Finset.mul_sum]
      apply Finset.sum_le_sum
      intro x _
      have hz1_eq : z₁ x = z₀ x + (z₁ x - z₀ x) := by ext y; simp
      have hklx := softmax_kl_le_cH_hellinger (z₀ x) (z₁ x - z₀ x)
      rw [← hz1_eq] at hklx
      have hcH_le : cH (osc (z₁ x - z₀ x)) ≤ cH ω_max :=
        cH_strictMono.monotoneOn (osc_nonneg _) hω_nonneg (hω x)
      have hHx : 0 ≤ hellingerSq (softmax (z₀ x)) (softmax (z₁ x)) :=
        Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      have hklx' : klDiv (softmax (z₀ x)) (softmax (z₁ x)) ≤
          2 * cH ω_max * hellingerSq (softmax (z₀ x)) (softmax (z₁ x)) :=
        le_trans hklx (by nlinarith)
      have := mul_le_mul_of_nonneg_left hklx' (hw.1 x)
      linarith
    nlinarith
  -- Step 2: (1/2) cH(ω_max) d_F^2 ≤ cH(ω_max) E_F
  have hstep2 : (1 / 2 : ℝ) * cH ω_max * (geodesicDist w z₀ z₁) ^ 2 ≤
      cH ω_max * chordEnergy w z dz := by
    have hdF_le_L : geodesicDist w z₀ z₁ ≤ chordLength w z dz :=
      csInf_le hS_bdd ⟨z, dz, hpath, rfl⟩
    have hdF2_le_L2 : (geodesicDist w z₀ z₁) ^ 2 ≤ (chordLength w z dz) ^ 2 := by
      nlinarith
    have hL2_le_2E := chordLength_sq_le_two_chordEnergy w z₀ z₁ z dz hw hpath
    nlinarith
  -- Step 3: cH(ω_max) E_F ≤ (1 + ω_max / 2) E_F
  have hstep3 : cH ω_max * chordEnergy w z dz ≤ (1 + ω_max / 2) * chordEnergy w z dz := by
    have hE_nonneg : 0 ≤ chordEnergy w z dz := by
      unfold chordEnergy
      apply mul_nonneg (by norm_num)
      exact intervalIntegral.integral_nonneg (by norm_num) (fun t _ => fisherSpeedSq_nonneg w z dz hw t)
    have hc_le : cH ω_max ≤ 1 + ω_max / 2 := by
      by_cases h0 : ω_max = 0
      · subst h0; simp [cH]
      · exact (cH_lt_linear ω_max (lt_of_le_of_ne hω_nonneg (Ne.symm h0))).le
    exact mul_le_mul_of_nonneg_right hc_le hE_nonneg
  exact ⟨hstep1, hstep2, hstep3⟩

/-! ============================================================================
    GROUP 2: Paper #2 Lemma 1 & Theorem 2 (Discrete-Routing 3 dB/bit Scaling Law)
    ============================================================================ -/

private lemma klDiv_softmax_expand {V : ℕ} [NeZero V]
    (p z : Fin V → ℝ) (hp : IsProbDist p) :
    klDiv p (softmax z) =
      (∑ y : Fin V, p y * Real.log (p y)) - (∑ y : Fin V, p y * z y) + logSumExp z := by
  have hZ : 0 < ∑ y' : Fin V, Real.exp (z y') :=
    Finset.sum_pos (fun y' _ => Real.exp_pos _) Finset.univ_nonempty
  unfold klDiv softmax logSumExp
  have hterm : ∀ y : Fin V,
      p y * Real.log (p y / (Real.exp (z y) / ∑ y' : Fin V, Real.exp (z y'))) =
      p y * Real.log (p y) - p y * z y + p y * Real.log (∑ y' : Fin V, Real.exp (z y')) := by
    intro y
    by_cases hpy : p y = 0
    · simp [hpy]
    · have hdiv_ne : Real.exp (z y) / ∑ y' : Fin V, Real.exp (z y') ≠ 0 :=
        (div_pos (Real.exp_pos _) hZ).ne'
      rw [Real.log_div hpy hdiv_ne, Real.log_div (Real.exp_pos _).ne' hZ.ne', Real.log_exp]
      ring
  simp_rw [hterm]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.2, one_mul]

theorem vocab_free_softmax_kl_perturbation {V : ℕ} [NeZero V]
    (p : Fin V → ℝ) (z₀ Δz : Fin V → ℝ) (hp : IsProbDist p) :
    |klDiv p (softmax (z₀ + Δz)) - klDiv p (softmax z₀)| ≤ osc Δz ∧
    osc Δz ≤ Real.sqrt 2 * Real.sqrt (∑ y : Fin V, (Δz y) ^ 2) := by
  set M := Finset.univ.sup' Finset.univ_nonempty Δz
  set m := Finset.univ.inf' Finset.univ_nonempty Δz
  have hm_le : ∀ y : Fin V, m ≤ Δz y := fun y => Finset.inf'_le Δz (Finset.mem_univ y)
  have hle_M : ∀ y : Fin V, Δz y ≤ M := fun y => Finset.le_sup' Δz (Finset.mem_univ y)
  constructor
  · -- Part 1: |KL(p ‖ p(z₀ + Δz)) - KL(p ‖ p(z₀))| ≤ osc Δz
    rw [klDiv_softmax_expand p (z₀ + Δz) hp, klDiv_softmax_expand p z₀ hp]
    have hdiff_eq :
        ((∑ y, p y * Real.log (p y)) - (∑ y, p y * (z₀ + Δz) y) + logSumExp (z₀ + Δz)) -
        ((∑ y, p y * Real.log (p y)) - (∑ y, p y * z₀ y) + logSumExp z₀) =
        (logSumExp (z₀ + Δz) - logSumExp z₀) - ∑ y, p y * Δz y := by
      have hlin : ∑ y : Fin V, p y * (z₀ + Δz) y =
          (∑ y : Fin V, p y * z₀ y) + (∑ y : Fin V, p y * Δz y) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun y _ => by simp [Pi.add_apply]; ring)
      rw [hlin]; ring
    rw [hdiff_eq]
    have hp_lo : m ≤ ∑ y : Fin V, p y * Δz y := by
      calc m = (∑ y : Fin V, p y) * m := by rw [hp.2, one_mul]
        _ = ∑ y : Fin V, p y * m := by rw [Finset.sum_mul]
        _ ≤ ∑ y : Fin V, p y * Δz y :=
            Finset.sum_le_sum (fun y _ => mul_le_mul_of_nonneg_left (hm_le y) (hp.1 y))
    have hp_hi : ∑ y : Fin V, p y * Δz y ≤ M := by
      calc ∑ y : Fin V, p y * Δz y
          ≤ ∑ y : Fin V, p y * M :=
            Finset.sum_le_sum (fun y _ => mul_le_mul_of_nonneg_left (hle_M y) (hp.1 y))
        _ = (∑ y : Fin V, p y) * M := by rw [← Finset.sum_mul]
        _ = M := by rw [hp.2, one_mul]
    have hZ0 : 0 < ∑ y : Fin V, Real.exp (z₀ y) :=
      Finset.sum_pos (fun y _ => Real.exp_pos _) Finset.univ_nonempty
    have hZ1 : 0 < ∑ y : Fin V, Real.exp ((z₀ + Δz) y) :=
      Finset.sum_pos (fun y _ => Real.exp_pos _) Finset.univ_nonempty
    have hpsi_lo : m ≤ logSumExp (z₀ + Δz) - logSumExp z₀ := by
      unfold logSumExp
      rw [← Real.log_div hZ1.ne' hZ0.ne', le_iff_lt_or_eq]
      have h1 : Real.exp m * (∑ y : Fin V, Real.exp (z₀ y)) ≤
          ∑ y : Fin V, Real.exp ((z₀ + Δz) y) := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum (fun y _ => ?_)
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by simp only [Pi.add_apply]; linarith [hm_le y])
      have h2 : Real.exp m ≤ (∑ y : Fin V, Real.exp ((z₀ + Δz) y)) / (∑ y : Fin V, Real.exp (z₀ y)) :=
        (le_div_iff₀ hZ0).mpr h1
      have h3 : m ≤ Real.log ((∑ y : Fin V, Real.exp ((z₀ + Δz) y)) / (∑ y : Fin V, Real.exp (z₀ y))) := by
        calc m = Real.log (Real.exp m) := (Real.log_exp m).symm
          _ ≤ _ := Real.log_le_log (Real.exp_pos m) h2
      exact lt_or_eq_of_le h3
    have hpsi_hi : logSumExp (z₀ + Δz) - logSumExp z₀ ≤ M := by
      unfold logSumExp
      rw [← Real.log_div hZ1.ne' hZ0.ne']
      have h1 : ∑ y : Fin V, Real.exp ((z₀ + Δz) y) ≤
          Real.exp M * (∑ y : Fin V, Real.exp (z₀ y)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum (fun y _ => ?_)
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by simp only [Pi.add_apply]; linarith [hle_M y])
      have h2 : (∑ y : Fin V, Real.exp ((z₀ + Δz) y)) / (∑ y : Fin V, Real.exp (z₀ y)) ≤ Real.exp M :=
        (div_le_iff₀ hZ0).mpr h1
      calc Real.log ((∑ y : Fin V, Real.exp ((z₀ + Δz) y)) / (∑ y : Fin V, Real.exp (z₀ y)))
          ≤ Real.log (Real.exp M) := Real.log_le_log (div_pos hZ1 hZ0) h2
        _ = M := Real.log_exp M
    rw [abs_le]
    unfold osc
    constructor <;> linarith
  · -- Part 2: osc Δz ≤ √2 * √(∑ y, (Δz y)^2)
    obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty Δz
    obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty Δz
    have hosc_eq : osc Δz = Δz i - Δz j := by unfold osc; rw [hi, hj]
    have hnonneg : 0 ≤ osc Δz := osc_nonneg Δz
    have hsum_nonneg : 0 ≤ ∑ y : Fin V, (Δz y) ^ 2 :=
      Finset.sum_nonneg (fun y _ => sq_nonneg _)
    have hsq : (osc Δz) ^ 2 ≤ 2 * ∑ y : Fin V, (Δz y) ^ 2 := by
      rw [hosc_eq]
      by_cases hij : i = j
      · subst hij; simp; positivity
      · have hpair : (Δz i) ^ 2 + (Δz j) ^ 2 ≤ ∑ y : Fin V, (Δz y) ^ 2 := by
          have hsub : ({i, j} : Finset (Fin V)) ⊆ Finset.univ := Finset.subset_univ _
          have hle := Finset.sum_le_sum_of_subset_of_nonneg hsub
            (fun y _ _ => sq_nonneg (Δz y))
          rw [Finset.sum_pair hij] at hle
          exact hle
        nlinarith [sq_nonneg (Δz i + Δz j)]
    calc osc Δz = Real.sqrt ((osc Δz) ^ 2) := (Real.sqrt_sq hnonneg).symm
      _ ≤ Real.sqrt (2 * ∑ y : Fin V, (Δz y) ^ 2) := Real.sqrt_le_sqrt hsq
      _ = Real.sqrt 2 * Real.sqrt (∑ y : Fin V, (Δz y) ^ 2) := Real.sqrt_mul (by norm_num) _

theorem moe_layer_cake_integral_cap (f_max σ_bar B_η R : ℝ)
    (hf : 0 < f_max) (hσ : 0 < σ_bar) (hσB : σ_bar ≤ B_η) :
    let a := 2 * σ_bar * (2 : ℝ) ^ (-R)
    let b := 2 * B_η * (2 : ℝ) ^ (-R)
    (∫ u in (0 : ℝ)..1, f_max * min b (a / u)) =
      2 * f_max * σ_bar * (1 + Real.log (B_η / σ_bar)) * (2 : ℝ) ^ (-R) := by
  intro a b
  have h2R : 0 < (2 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) (-R)
  have ha_pos : 0 < a := by positivity
  have hB_pos : 0 < B_η := lt_of_lt_of_le hσ hσB
  have hb_pos : 0 < b := by positivity
  set c := a / b with hc_def
  have hc_eq : c = σ_bar / B_η := by
    simp only [c, a, b]
    field_simp [h2R.ne']
  have hc_pos : 0 < c := div_pos ha_pos hb_pos
  have hc_le_one : c ≤ 1 := by
    rw [hc_eq, div_le_one hB_pos]; exact hσB
  have h_left_eq : ∀ u ∈ Set.Ioc (0 : ℝ) c, f_max * min b (a / u) = f_max * b := by
    intro u hu
    have hle : b ≤ a / u := by
      rw [le_div_iff₀ hu.1]
      have := mul_le_mul_of_nonneg_right hu.2 hb_pos.le
      rw [hc_def, div_mul_cancel₀ _ hb_pos.ne'] at this
      linarith
    rw [min_eq_left hle]
  have h_right_eq : ∀ u ∈ Set.Icc c 1, f_max * min b (a / u) = f_max * a * u⁻¹ := by
    intro u hu
    have hu_pos : 0 < u := lt_of_lt_of_le hc_pos hu.1
    have hle : a / u ≤ b := by
      rw [div_le_iff₀ hu_pos]
      have := mul_le_mul_of_nonneg_right hu.1 hb_pos.le
      rw [hc_def, div_mul_cancel₀ _ hb_pos.ne'] at this
      linarith
    rw [min_eq_right hle, div_eq_mul_inv]
    ring
  have h_left_int : IntervalIntegrable (fun u : ℝ => f_max * min b (a / u)) MeasureTheory.volume 0 c := by
    refine (intervalIntegrable_const (c := f_max * b)).congr_ae ?_
    filter_upwards [MeasureTheory.ae_restrict_mem measurableSet_uIoc] with u hu
    rw [Set.uIoc_of_le hc_pos.le] at hu
    exact (h_left_eq u hu).symm
  have h_right_cont : ContinuousOn (fun u : ℝ => f_max * a * u⁻¹) (Set.uIcc c 1) := by
    refine continuousOn_const.mul (continuousOn_inv₀.mono ?_)
    intro u hu
    rw [Set.uIcc_of_le hc_le_one] at hu
    exact (lt_of_lt_of_le hc_pos hu.1).ne'
  have h_right_int : IntervalIntegrable (fun u : ℝ => f_max * min b (a / u)) MeasureTheory.volume c 1 := by
    refine h_right_cont.intervalIntegrable.congr ?_
    intro u hu
    rw [Set.uIoc_of_le hc_le_one] at hu
    exact (h_right_eq u ⟨hu.1.le, hu.2⟩).symm
  rw [← intervalIntegral.integral_add_adjacent_intervals h_left_int h_right_int]
  have hI1 : (∫ u in (0 : ℝ)..c, f_max * min b (a / u)) = f_max * b * c := by
    have hcongr : (∫ u in (0 : ℝ)..c, f_max * min b (a / u)) =
        ∫ _u in (0 : ℝ)..c, f_max * b := by
      refine intervalIntegral.integral_congr_ae ?_
      filter_upwards with u hu
      rw [Set.uIoc_of_le hc_pos.le] at hu
      exact h_left_eq u hu
    rw [hcongr, intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    ring
  have hI2 : (∫ u in c..1, f_max * min b (a / u)) = f_max * a * Real.log (B_η / σ_bar) := by
    have hcongr : (∫ u in c..1, f_max * min b (a / u)) =
        ∫ u in c..1, f_max * a * u⁻¹ := by
      refine intervalIntegral.integral_congr ?_
      intro u hu
      rw [Set.uIcc_of_le hc_le_one] at hu
      exact h_right_eq u hu
    rw [hcongr, intervalIntegral.integral_const_mul, integral_inv_of_pos hc_pos zero_lt_one]
    have hinv : (1 : ℝ) / c = B_η / σ_bar := by
      rw [hc_eq]; field_simp [hσ.ne', hB_pos.ne']
    rw [hinv]
  rw [hI1, hI2, hc_def, mul_assoc f_max b (a / b), mul_div_cancel₀ _ hb_pos.ne']
  simp only [a]
  ring

theorem moe_single_swap_kl_lower_bound {V : ℕ} [NeZero V]
    (p_ref : Fin V → ℝ) (z_swap z_pert : Fin V → ℝ)
    (L_z C_θ δ_exp R : ℝ)
    (hp : IsProbDist p_ref)
    (h_kl_swap : δ_exp ≤ klDiv p_ref (softmax z_swap))
    (h_lip : Real.sqrt (∑ y : Fin V, (z_pert y - z_swap y) ^ 2) ≤ L_z * (C_θ * (2 : ℝ) ^ (-R)))
    (hR : Real.sqrt 2 * L_z * C_θ * (2 : ℝ) ^ (-R) ≤ δ_exp / 2) :
    δ_exp / 2 ≤ klDiv p_ref (softmax z_pert) := by
  have hpert := vocab_free_softmax_kl_perturbation p_ref z_swap (z_pert - z_swap) hp
  have hsum : z_swap + (z_pert - z_swap) = z_pert := by ext y; simp
  rw [hsum] at hpert
  have habs : |klDiv p_ref (softmax z_pert) - klDiv p_ref (softmax z_swap)| ≤
      Real.sqrt 2 * Real.sqrt (∑ y : Fin V, (z_pert y - z_swap y) ^ 2) :=
    le_trans hpert.1 (by simpa [Pi.sub_apply] using hpert.2)
  have hmul : Real.sqrt 2 * Real.sqrt (∑ y : Fin V, (z_pert y - z_swap y) ^ 2) ≤
      Real.sqrt 2 * L_z * C_θ * (2 : ℝ) ^ (-R) := by
    have := mul_le_mul_of_nonneg_left h_lip (Real.sqrt_nonneg 2)
    linarith
  have hle : |klDiv p_ref (softmax z_pert) - klDiv p_ref (softmax z_swap)| ≤ δ_exp / 2 :=
    le_trans habs (le_trans hmul hR)
  rw [abs_le] at hle
  linarith

theorem moe_router_flip_two_sided_scaling
    (δ_exp q_0 f_min f_max a_0 σ_bar B_η D_max C_frz R₀ : ℝ)
    (KL_free KL_frz P_flip : ℝ → ℝ)
    (hδ : 0 < δ_exp) (hq : 0 < q_0) (hfmin : 0 < f_min) (hfmax : 0 < f_max)
    (ha : 0 < a_0) (hσ : 0 < σ_bar) (hσB : σ_bar ≤ B_η)
    (hD : 0 ≤ D_max) (hCfrz : 0 ≤ C_frz)
    (h_lb : ∀ R ≥ R₀, ∀ δ, 0 < δ → δ < a_0 * (2 : ℝ) ^ (-R) →
      (δ_exp / 2) * q_0 * f_min * (a_0 * (2 : ℝ) ^ (-R) - δ) ≤ KL_free R)
    (h_ub_split : ∀ R ≥ R₀, KL_free R ≤ D_max * P_flip R + KL_frz R)
    (h_pflip : ∀ R ≥ R₀,
      P_flip R ≤ ∫ u in (0 : ℝ)..1,
        f_max * min (2 * B_η * (2 : ℝ) ^ (-R)) (2 * σ_bar * (2 : ℝ) ^ (-R) / u))
    (h_frz : ∀ R ≥ R₀, 0 ≤ KL_frz R ∧ KL_frz R ≤ C_frz * (2 : ℝ) ^ (-2 * R)) :
    let C_LB := (1 / 2 : ℝ) * δ_exp * q_0 * f_min * a_0
    let C_UB := 2 * f_max * σ_bar * (1 + Real.log (B_η / σ_bar)) * D_max
    0 < C_LB ∧
    (∀ R ≥ R₀,
      C_LB * (2 : ℝ) ^ (-R) ≤ KL_free R ∧
      KL_free R ≤ C_UB * (2 : ℝ) ^ (-R) + C_frz * (2 : ℝ) ^ (-2 * R)) ∧
    Filter.Tendsto (fun R : ℝ => (KL_free R - KL_frz R) / KL_free R) Filter.atTop (nhds 1) := by
  intro C_LB C_UB
  have hCLB_pos : 0 < C_LB := by dsimp [C_LB]; positivity
  have h_sandwich : ∀ R ≥ R₀,
      C_LB * (2 : ℝ) ^ (-R) ≤ KL_free R ∧
      KL_free R ≤ C_UB * (2 : ℝ) ^ (-R) + C_frz * (2 : ℝ) ^ (-2 * R) := by
    intro R hR
    constructor
    · -- Lower bound by letting δ → 0+
      set K := (δ_exp / 2) * q_0 * f_min
      have hK_pos : 0 < K := by positivity
      have h2R_pos : 0 < (2 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) (-R)
      apply le_of_forall_pos_le_add
      intro ε hε
      set δ := min (a_0 * (2 : ℝ) ^ (-R) / 2) (ε / K)
      have hδ_pos : 0 < δ := lt_min (by positivity) (div_pos hε hK_pos)
      have hδ_lt : δ < a_0 * (2 : ℝ) ^ (-R) :=
        lt_of_le_of_lt (min_le_left _ _) (by linarith [mul_pos ha h2R_pos])
      have hδ_le_eps : K * δ ≤ ε := by
        have h1 : δ ≤ ε / K := min_le_right _ _
        have h2 := mul_le_mul_of_nonneg_left h1 hK_pos.le
        rwa [mul_div_cancel₀ _ hK_pos.ne'] at h2
      have hmain := h_lb R hR δ hδ_pos hδ_lt
      have hCeq : C_LB * (2 : ℝ) ^ (-R) = K * (a_0 * (2 : ℝ) ^ (-R)) := by
        dsimp [C_LB, K]; ring
      linarith
    · -- Upper bound via exact layer-cake integral cap
      have hint := moe_layer_cake_integral_cap f_max σ_bar B_η R hfmax hσ hσB
      have hp1 : P_flip R ≤ 2 * f_max * σ_bar * (1 + Real.log (B_η / σ_bar)) * (2 : ℝ) ^ (-R) := by
        simpa only [hint] using h_pflip R hR
      have hDmul := mul_le_mul_of_nonneg_left hp1 hD
      have hsplit := h_ub_split R hR
      have hfrz := (h_frz R hR).2
      have hCUB_eq : D_max * (2 * f_max * σ_bar * (1 + Real.log (B_η / σ_bar)) * (2 : ℝ) ^ (-R)) =
          C_UB * (2 : ℝ) ^ (-R) := by dsimp [C_UB]; ring
      linarith
  refine ⟨hCLB_pos, h_sandwich, ?_⟩
  -- Asymptotic dominance: (KL_free R - KL_frz R) / KL_free R → 1 as R → ∞
  have h_tendsto_pow : Filter.Tendsto (fun R : ℝ => (2 : ℝ) ^ (-R)) Filter.atTop (nhds 0) := by
    have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have hmul : Filter.Tendsto (fun R : ℝ => -(Real.log 2) * R) Filter.atTop Filter.atBot :=
      Filter.Tendsto.const_mul_atTop_of_neg (neg_lt_zero.mpr hlog2) Filter.tendsto_id
    have hexp : Filter.Tendsto (fun R : ℝ => Real.exp (-(Real.log 2) * R)) Filter.atTop (nhds 0) :=
      Real.tendsto_exp_atBot.comp hmul
    refine hexp.congr (fun R => ?_)
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    congr 1; ring
  have h_lo_tendsto : Filter.Tendsto (fun R : ℝ => 1 - (C_frz / C_LB) * (2 : ℝ) ^ (-R))
      Filter.atTop (nhds 1) := by
    have h0 : Filter.Tendsto (fun R : ℝ => (C_frz / C_LB) * (2 : ℝ) ^ (-R)) Filter.atTop (nhds 0) := by
      simpa using h_tendsto_pow.const_mul (C_frz / C_LB)
    simpa using tendsto_const_nhds.sub h0
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h_lo_tendsto tendsto_const_nhds ?_ ?_
  · filter_upwards [Filter.eventually_ge_atTop R₀] with R hR
    have h2R_pos : 0 < (2 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) (-R)
    have hfree_ge : C_LB * (2 : ℝ) ^ (-R) ≤ KL_free R := (h_sandwich R hR).1
    have hfree_pos : 0 < KL_free R := lt_of_lt_of_le (mul_pos hCLB_pos h2R_pos) hfree_ge
    have hfrz_ub : KL_frz R ≤ C_frz * (2 : ℝ) ^ (-2 * R) := (h_frz R hR).2
    have hpow2 : (2 : ℝ) ^ (-2 * R) = (2 : ℝ) ^ (-R) * (2 : ℝ) ^ (-R) := by
      rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 2)]; congr 1; ring
    have hratio : KL_frz R / KL_free R ≤ (C_frz / C_LB) * (2 : ℝ) ^ (-R) := by
      calc KL_frz R / KL_free R
          ≤ (C_frz * (2 : ℝ) ^ (-2 * R)) / (C_LB * (2 : ℝ) ^ (-R)) := by
            have h1 := div_le_div_of_nonneg_right hfrz_ub hfree_pos.le
            have h2 := div_le_div_of_nonneg_left (by positivity : 0 ≤ C_frz * (2 : ℝ) ^ (-2 * R))
              (mul_pos hCLB_pos h2R_pos) hfree_ge
            exact le_trans h1 h2
        _ = (C_frz / C_LB) * (2 : ℝ) ^ (-R) := by
            rw [hpow2]; field_simp [hCLB_pos.ne', h2R_pos.ne']
    have heq : (KL_free R - KL_frz R) / KL_free R = 1 - KL_frz R / KL_free R := by
      rw [sub_div, div_self hfree_pos.ne']
    rw [heq]
    linarith
  · filter_upwards [Filter.eventually_ge_atTop R₀] with R hR
    have h2R_pos : 0 < (2 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) (-R)
    have hfree_pos : 0 < KL_free R := lt_of_lt_of_le (mul_pos hCLB_pos h2R_pos) (h_sandwich R hR).1
    have hfrz_nn : 0 ≤ KL_frz R := (h_frz R hR).1
    rw [div_le_one hfree_pos]
    linarith

/-! ============================================================================
    GROUP 3: Paper #2 Theorem 3 & Lemma 2 (CoT Phase Transition & Rényi-2 Trace)
    ============================================================================ -/

theorem qCrit_mem_Ioc (p_det : ℝ) (hp_gt : 1 / 2 < p_det) (hp_le : p_det ≤ 1) :
    0 < qCrit p_det ∧ qCrit p_det ≤ 1 / 2 := by
  unfold qCrit
  have hp_pos : 0 < p_det := by linarith
  constructor
  · have h1 : 1 / (2 * p_det) < 1 := by
      rw [div_lt_one (by linarith)]; linarith
    linarith
  · have h2 : 1 / 2 ≤ 1 / (2 * p_det) := by
      rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
    linarith

theorem cot_subcritical_iff_positive_drift (q_F p_det : ℝ) (hp : 0 < p_det) :
    q_F < qCrit p_det ↔ 1 < 2 * (1 - q_F) * p_det := by
  unfold qCrit
  constructor
  · intro h
    have h1 : 1 / (2 * p_det) < 1 - q_F := by linarith
    have h2 := mul_lt_mul_of_pos_right h1 (by linarith : 0 < 2 * p_det)
    rw [div_mul_cancel₀ _ (by linarith : 2 * p_det ≠ 0)] at h2
    linarith
  · intro h
    have h1 : 1 < (1 - q_F) * (2 * p_det) := by linarith
    have h2 : 1 / (2 * p_det) < 1 - q_F := (div_lt_iff₀ (by linarith : 0 < 2 * p_det)).mpr h1
    linarith

theorem cot_inflation_exact_solution (q_F p_det E₁ M : ℝ)
    (hp_gt : 1 / 2 < p_det) (hp_le : p_det ≤ 1)
    (hq_nonneg : 0 ≤ q_F) (hq_lt : q_F < qCrit p_det)
    (hE : E₁ = 1 + 2 * (1 - backtrackProb q_F p_det) * E₁)
    (hM : M = (1 - q_F) * 1 + q_F * (E₁ + M)) :
    E₁ = 1 / (2 * backtrackProb q_F p_det - 1) ∧
    M = cotInflation q_F p_det ∧
    1 ≤ M := by
  have hp_pos : 0 < p_det := by linarith
  have hdrift : 1 < 2 * (1 - q_F) * p_det :=
    (cot_subcritical_iff_positive_drift q_F p_det hp_pos).mp hq_lt
  have hq_le_half : qCrit p_det ≤ 1 / 2 := (qCrit_mem_Ioc p_det hp_gt hp_le).2
  have h1mq_pos : 0 < 1 - q_F := by linarith
  have hpb_drift : 0 < 2 * backtrackProb q_F p_det - 1 := by
    unfold backtrackProb; linarith
  have hE_eq : E₁ = 1 / (2 * backtrackProb q_F p_det - 1) := by
    have hlin : (2 * backtrackProb q_F p_det - 1) * E₁ = 1 := by linarith
    exact eq_div_of_mul_eq hpb_drift.ne' (by linarith)
  have hM_eq : M = cotInflation q_F p_det := by
    have hlin : (1 - q_F) * M = (1 - q_F) + q_F * E₁ := by linarith
    have hM1 : M = ((1 - q_F) + q_F * E₁) / (1 - q_F) := eq_div_of_mul_eq h1mq_pos.ne' (by linarith)
    rw [hM1, hE_eq]
    unfold cotInflation backtrackProb
    field_simp [h1mq_pos.ne', (show 2 * (1 - q_F) * p_det - 1 ≠ 0 by linarith)]
  have hM_ge : 1 ≤ M := by
    rw [hM_eq]
    unfold cotInflation
    have hden : 0 < (1 - q_F) * (2 * (1 - q_F) * p_det - 1) :=
      mul_pos h1mq_pos (by linarith)
    have hfrac : 0 ≤ q_F / ((1 - q_F) * (2 * (1 - q_F) * p_det - 1)) :=
      div_nonneg hq_nonneg hden.le
    linarith
  exact ⟨hE_eq, hM_eq, hM_ge⟩

theorem cot_inflation_satisfies_fixed_point (q_F p_det : ℝ)
    (hp_gt : 1 / 2 < p_det) (hp_le : p_det ≤ 1)
    (hq_nonneg : 0 ≤ q_F) (hq_lt : q_F < qCrit p_det) :
    let E₁ := 1 / (2 * backtrackProb q_F p_det - 1)
    let M := cotInflation q_F p_det
    0 < E₁ ∧
    E₁ = 1 + 2 * (1 - backtrackProb q_F p_det) * E₁ ∧
    M = (1 - q_F) * 1 + q_F * (E₁ + M) ∧
    1 ≤ M := by
  intro E₁ M
  have hp_pos : 0 < p_det := by linarith
  have hdrift : 1 < 2 * (1 - q_F) * p_det :=
    (cot_subcritical_iff_positive_drift q_F p_det hp_pos).mp hq_lt
  have hq_le_half : qCrit p_det ≤ 1 / 2 := (qCrit_mem_Ioc p_det hp_gt hp_le).2
  have h1mq_pos : 0 < 1 - q_F := by linarith
  have hden1 : 0 < 2 * backtrackProb q_F p_det - 1 := by unfold backtrackProb; linarith
  refine ⟨div_pos one_pos hden1, ?_, ?_, ?_⟩
  · dsimp only [E₁]
    field_simp [hden1.ne']
    ring
  · dsimp only [E₁, M, cotInflation, backtrackProb]
    field_simp [h1mq_pos.ne', (show 2 * (1 - q_F) * p_det - 1 ≠ 0 by linarith)]
    ring
  · dsimp only [M, cotInflation]
    have hden2 : 0 < (1 - q_F) * (2 * (1 - q_F) * p_det - 1) := mul_pos h1mq_pos (by linarith)
    have hfrac : 0 ≤ q_F / ((1 - q_F) * (2 * (1 - q_F) * p_det - 1)) := div_nonneg hq_nonneg hden2.le
    linarith

theorem cot_critical_no_finite_excursion (q_F p_det : ℝ)
    (hp : 0 < p_det) (hq_ge : qCrit p_det ≤ q_F) (hq_lt : q_F < 1) :
    ¬ ∃ E₁ : ℝ, 0 < E₁ ∧ E₁ = 1 + 2 * (1 - backtrackProb q_F p_det) * E₁ := by
  rintro ⟨E₁, hE_pos, hE_eq⟩
  have hnot_drift : ¬ (1 < 2 * (1 - q_F) * p_det) := by
    rw [← cot_subcritical_iff_positive_drift q_F p_det hp]
    linarith
  have hle : 2 * backtrackProb q_F p_det ≤ 1 := by
    unfold backtrackProb; linarith
  have hprod : (2 * backtrackProb q_F p_det - 1) * E₁ = 1 := by linarith
  have hnonpos : (2 * backtrackProb q_F p_det - 1) * E₁ ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg (by linarith) hE_pos.le
  linarith

theorem cot_supercritical_derailment_prob (q_F p_det : ℝ)
    (hp_gt : 1 / 2 < p_det) (hp_le : p_det ≤ 1)
    (hq_gt : qCrit p_det < q_F) (hq_lt : q_F < 1) :
    let p_b := backtrackProb q_F p_det
    0 < p_b ∧ p_b < 1 / 2 ∧
    (∀ h : ℝ, h = p_b + (1 - p_b) * h ^ 2 ↔ h = 1 ∨ h = p_b / (1 - p_b)) ∧
    1 - p_b / (1 - p_b) = (1 - 2 * p_b) / (1 - p_b) ∧
    0 < (1 - 2 * p_b) / (1 - p_b) := by
  intro p_b
  have _ := hp_le
  have hp_pos : 0 < p_det := by linarith
  have hpb_pos : 0 < p_b := mul_pos (by linarith) hp_pos
  have hpb_lt_half : 2 * p_b < 1 := by
    unfold p_b backtrackProb
    have h1 : 1 - q_F < 1 / (2 * p_det) := by unfold qCrit at hq_gt; linarith
    have h2 := mul_lt_mul_of_pos_right h1 (by linarith : 0 < 2 * p_det)
    rw [div_mul_cancel₀ _ (by linarith : 2 * p_det ≠ 0)] at h2
    linarith
  have h1mpb_pos : 0 < 1 - p_b := by linarith
  refine ⟨hpb_pos, by linarith, ?_, ?_, div_pos (by linarith) h1mpb_pos⟩
  · intro h
    have hfac : h - (p_b + (1 - p_b) * h ^ 2) = (h - 1) * (p_b - (1 - p_b) * h) := by ring
    constructor
    · intro heq
      have h0 : (h - 1) * (p_b - (1 - p_b) * h) = 0 := by linarith
      rcases mul_eq_zero.mp h0 with h1 | h2
      · left; linarith
      · right
        exact (eq_div_iff h1mpb_pos.ne').mpr (by linarith)
    · rintro (rfl | rfl)
      · ring
      · field_simp [h1mpb_pos.ne']
        ring
  · field_simp [h1mpb_pos.ne']
    ring

theorem renyi2_fisher_trace_bounds {V : ℕ} [NeZero V]
    (p : Fin V → ℝ) (y₁ : Fin V)
    (hp : IsProbDist p) (hmax : ∀ y : Fin V, p y ≤ p y₁) :
    (∑ y : Fin V, p y * (1 - p y)) = renyi2Trace p ∧
    1 - p y₁ ≤ renyi2Trace p ∧
    renyi2Trace p ≤ 2 * (1 - p y₁) := by
  have hsum_eq : (∑ y : Fin V, p y * (1 - p y)) = renyi2Trace p := by
    unfold renyi2Trace
    have : ∑ y : Fin V, p y * (1 - p y) = (∑ y : Fin V, p y) - ∑ y : Fin V, (p y) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun y _ => by ring)
    rw [this, hp.2]
  have hsq_le : ∑ y : Fin V, (p y) ^ 2 ≤ p y₁ := by
    calc ∑ y : Fin V, (p y) ^ 2
        ≤ ∑ y : Fin V, p y * p y₁ :=
          Finset.sum_le_sum (fun y _ => by
            have := mul_le_mul_of_nonneg_left (hmax y) (hp.1 y)
            simpa [sq] using this)
      _ = (∑ y : Fin V, p y) * p y₁ := by rw [← Finset.sum_mul]
      _ = p y₁ := by rw [hp.2, one_mul]
  have hsq_ge : (p y₁) ^ 2 ≤ ∑ y : Fin V, (p y) ^ 2 :=
    Finset.single_le_sum (fun y _ => sq_nonneg (p y)) (Finset.mem_univ y₁)
  refine ⟨hsum_eq, ?_, ?_⟩
  · unfold renyi2Trace; linarith
  · unfold renyi2Trace
    nlinarith [sq_nonneg (1 - p y₁)]

theorem renyi2_fisher_quad_bound {V : ℕ} [NeZero V]
    (p Δz : Fin V → ℝ) (y₁ : Fin V)
    (hp : IsProbDist p) (hmax : ∀ y : Fin V, p y ≤ p y₁) :
    (∑ y : Fin V, p y * (Δz y - ∑ y' : Fin V, p y' * Δz y') ^ 2) ≤
      (1 - p y₁) * (osc Δz) ^ 2 := by
  set μ := ∑ y' : Fin V, p y' * Δz y'
  -- Variance identity: ∑ p_y (Δz_y - a)^2 = ∑ p_y (Δz_y - μ)^2 + (μ - a)^2 ≥ ∑ p_y (Δz_y - μ)^2
  have hvar_le : (∑ y : Fin V, p y * (Δz y - μ) ^ 2) ≤
      ∑ y : Fin V, p y * (Δz y - Δz y₁) ^ 2 := by
    have hexpand : (∑ y : Fin V, p y * (Δz y - Δz y₁) ^ 2) -
        (∑ y : Fin V, p y * (Δz y - μ) ^ 2) = (μ - Δz y₁) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      have hterm : ∀ y : Fin V,
          p y * (Δz y - Δz y₁) ^ 2 - p y * (Δz y - μ) ^ 2 =
          2 * (μ - Δz y₁) * (p y * Δz y) + p y * ((Δz y₁) ^ 2 - μ ^ 2) := fun y => by ring
      simp_rw [hterm]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp.2]
      ring
    nlinarith [sq_nonneg (μ - Δz y₁)]
  have hstep2 : (∑ y : Fin V, p y * (Δz y - Δz y₁) ^ 2) ≤ (1 - p y₁) * (osc Δz) ^ 2 := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ y₁)]
    have hzero : p y₁ * (Δz y₁ - Δz y₁) ^ 2 = 0 := by ring
    rw [hzero, zero_add]
    have hsum_erase : ∑ y ∈ Finset.univ.erase y₁, p y = 1 - p y₁ := by
      have h1 := Finset.add_sum_erase Finset.univ p (Finset.mem_univ y₁)
      linarith [hp.2]
    calc ∑ y ∈ Finset.univ.erase y₁, p y * (Δz y - Δz y₁) ^ 2
        ≤ ∑ y ∈ Finset.univ.erase y₁, p y * (osc Δz) ^ 2 := by
          refine Finset.sum_le_sum (fun y _ => mul_le_mul_of_nonneg_left ?_ (hp.1 y))
          have h1 : Δz y ≤ Finset.univ.sup' Finset.univ_nonempty Δz :=
            Finset.le_sup' Δz (Finset.mem_univ y)
          have h2 : Finset.univ.inf' Finset.univ_nonempty Δz ≤ Δz y :=
            Finset.inf'_le Δz (Finset.mem_univ y)
          have h3 : Δz y₁ ≤ Finset.univ.sup' Finset.univ_nonempty Δz :=
            Finset.le_sup' Δz (Finset.mem_univ y₁)
          have h4 : Finset.univ.inf' Finset.univ_nonempty Δz ≤ Δz y₁ :=
            Finset.inf'_le Δz (Finset.mem_univ y₁)
          have habs : |Δz y - Δz y₁| ≤ osc Δz := by
            rw [abs_le]; unfold osc; constructor <;> linarith
          calc (Δz y - Δz y₁) ^ 2 = |Δz y - Δz y₁| ^ 2 := (sq_abs _).symm
            _ ≤ (osc Δz) ^ 2 := by nlinarith [abs_nonneg (Δz y - Δz y₁)]
      _ = (∑ y ∈ Finset.univ.erase y₁, p y) * (osc Δz) ^ 2 := by rw [← Finset.sum_mul]
      _ = (1 - p y₁) * (osc Δz) ^ 2 := by rw [hsum_erase]
  exact le_trans hvar_le hstep2

/-! ============================================================================
    GROUP 4: Paper #3 Theorem 1 (Rank-1 Multiplicative Cone Blow-Up Identity)
    ============================================================================ -/

private lemma dotProd_comm {d : ℕ} (u v : Fin d → ℝ) : dotProd u v = dotProd v u := by
  unfold dotProd
  refine Finset.sum_congr rfl (fun i _ => mul_comm _ _)

private lemma coneCentered_eq {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ) (i : Fin d) :
    coneCentered κ r r_bar μ_hat u i =
      (κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * μ_hat i +
      (r / Real.sqrt (κ ^ 2 + 1)) * u i := by
  unfold coneCentered coneKey coneMean
  ring

private lemma coneCentered_dot_mu {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ)
    (hμ : normSq μ_hat = 1) (horth : dotProd u μ_hat = 0) :
    dotProd (coneCentered κ r r_bar μ_hat u) μ_hat =
      κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1) := by
  unfold dotProd
  simp_rw [coneCentered_eq]
  have h1 : ∑ i : Fin d,
      ((κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * μ_hat i +
       (r / Real.sqrt (κ ^ 2 + 1)) * u i) * μ_hat i =
      (κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * normSq μ_hat +
      (r / Real.sqrt (κ ^ 2 + 1)) * dotProd u μ_hat := by
    unfold normSq dotProd
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  rw [h1, hμ, horth]
  ring

private lemma conePerp_eq {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ)
    (hμ : normSq μ_hat = 1) (horth : dotProd u μ_hat = 0) (i : Fin d) :
    conePerp κ r r_bar μ_hat u i = (r / Real.sqrt (κ ^ 2 + 1)) * u i := by
  unfold conePerp
  rw [coneCentered_dot_mu κ r r_bar μ_hat u hμ horth, coneCentered_eq]
  ring

theorem cone_pointwise_energy_split {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ)
    (hμ : normSq μ_hat = 1) (hu : normSq u = 1) (horth : dotProd u μ_hat = 0) :
    normSq (coneCentered κ r r_bar μ_hat u) = (κ ^ 2 * (r - r_bar) ^ 2 + r ^ 2) / (κ ^ 2 + 1) ∧
    normSq (conePerp κ r r_bar μ_hat u) = r ^ 2 / (κ ^ 2 + 1) := by
  have hk_pos : 0 < κ ^ 2 + 1 := by positivity
  have hsq : Real.sqrt (κ ^ 2 + 1) ^ 2 = κ ^ 2 + 1 := Real.sq_sqrt hk_pos.le
  constructor
  · unfold normSq dotProd
    simp_rw [coneCentered_eq]
    set a := κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)
    set b := r / Real.sqrt (κ ^ 2 + 1)
    have hexp : ∑ i : Fin d, (a * μ_hat i + b * u i) * (a * μ_hat i + b * u i) =
        a ^ 2 * normSq μ_hat + 2 * a * b * dotProd u μ_hat + b ^ 2 * normSq u := by
      unfold normSq dotProd
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
          ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hexp, hμ, hu, horth]
    simp only [a, b, div_pow, hsq]
    ring
  · unfold normSq dotProd
    simp_rw [conePerp_eq κ r r_bar μ_hat u hμ horth]
    have hexp : ∑ i : Fin d,
        ((r / Real.sqrt (κ ^ 2 + 1)) * u i) * ((r / Real.sqrt (κ ^ 2 + 1)) * u i) =
        (r / Real.sqrt (κ ^ 2 + 1)) ^ 2 * normSq u := by
      unfold normSq dotProd
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hexp, hu, div_pow, hsq]
    ring

theorem cone_blowup_identity {N d : ℕ} (κ : ℝ)
    (w r : Fin N → ℝ) (μ_hat : Fin d → ℝ) (u : Fin N → Fin d → ℝ)
    (hw : IsProbDist w) (hμ : normSq μ_hat = 1)
    (hu : ∀ j : Fin N, normSq (u j) = 1 ∧ dotProd (u j) μ_hat = 0)
    (hEr2 : 0 < ∑ j : Fin N, w j * (r j) ^ 2) :
    let r_bar := ∑ j : Fin N, w j * r j
    let E_r2 := ∑ j : Fin N, w j * (r j) ^ 2
    (∑ j : Fin N, w j * normSq (coneCentered κ (r j) r_bar μ_hat (u j))) /
      (∑ j : Fin N, w j * normSq (conePerp κ (r j) r_bar μ_hat (u j))) =
      1 + κ ^ 2 * (1 - r_bar ^ 2 / E_r2) := by
  intro r_bar E_r2
  have hk_pos : 0 < κ ^ 2 + 1 := by positivity
  have hvar : ∑ j : Fin N, w j * (r j - r_bar) ^ 2 = E_r2 - r_bar ^ 2 := by
    have h1 : ∀ j : Fin N, w j * (r j - r_bar) ^ 2 =
        w j * (r j) ^ 2 - 2 * r_bar * (w j * r j) + w j * r_bar ^ 2 := fun j => by ring
    simp_rw [h1]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hw.2]
    dsimp only [r_bar, E_r2]
    ring
  have hnum : (∑ j : Fin N, w j * normSq (coneCentered κ (r j) r_bar μ_hat (u j))) =
      (κ ^ 2 * (E_r2 - r_bar ^ 2) + E_r2) / (κ ^ 2 + 1) := by
    have hterm : ∀ j : Fin N, w j * normSq (coneCentered κ (r j) r_bar μ_hat (u j)) =
        (κ ^ 2 * (w j * (r j - r_bar) ^ 2) + w j * (r j) ^ 2) / (κ ^ 2 + 1) := by
      intro j
      rw [(cone_pointwise_energy_split κ (r j) r_bar μ_hat (u j) hμ (hu j).1 (hu j).2).1]
      ring
    simp_rw [hterm]
    rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hvar]
  have hden : (∑ j : Fin N, w j * normSq (conePerp κ (r j) r_bar μ_hat (u j))) =
      E_r2 / (κ ^ 2 + 1) := by
    have hterm : ∀ j : Fin N, w j * normSq (conePerp κ (r j) r_bar μ_hat (u j)) =
        (w j * (r j) ^ 2) / (κ ^ 2 + 1) := by
      intro j
      rw [(cone_pointwise_energy_split κ (r j) r_bar μ_hat (u j) hμ (hu j).1 (hu j).2).2]
      ring
    simp_rw [hterm]
    rw [← Finset.sum_div]
  rw [hnum, hden]
  have hEr2_ne : E_r2 ≠ 0 := hEr2.ne'
  field_simp [hk_pos.ne', hEr2_ne]
  ring

theorem cone_nsr_invariance_vs_blowup {d : ℕ}
    (κ r r_bar V0_mc V0_defl : ℝ) (q μ_hat u : Fin d → ℝ)
    (hμ : normSq μ_hat = 1) (hu : normSq u = 1)
    (huμ : dotProd u μ_hat = 0) (hqμ : dotProd q μ_hat = 0)
    (hq : 0 < normSq q) (hr : 0 < r) (hqu : dotProd q u ≠ 0) :
    let k := coneKey κ r μ_hat u
    let k_tilde := coneCentered κ r r_bar μ_hat u
    let k_perp := conePerp κ r r_bar μ_hat u
    let c_perp := dotProd q u / Real.sqrt (normSq q)
    let c_mc_sq := (dotProd q k_tilde) ^ 2 / (normSq q * normSq k_tilde)
    let c_perp_sq := (dotProd q k_perp) ^ 2 / (normSq q * normSq k_perp)
    dotProd q k = dotProd q k_tilde ∧
    dotProd q k = dotProd q k_perp ∧
    V0_mc * (1 - c_mc_sq) * normSq q * normSq k_tilde / (dotProd q k) ^ 2 =
      V0_mc * ((κ ^ 2 * (1 - r_bar / r) ^ 2 + 1) / c_perp ^ 2 - 1) ∧
    V0_defl * (1 - c_perp_sq) * normSq q * normSq k_perp / (dotProd q k) ^ 2 =
      V0_defl * (1 / c_perp ^ 2 - 1) := by
  intro k k_tilde k_perp c_perp c_mc_sq c_perp_sq
  have hk_pos : 0 < κ ^ 2 + 1 := by positivity
  have hsqrt_k : Real.sqrt (κ ^ 2 + 1) ≠ 0 := (Real.sqrt_pos.mpr hk_pos).ne'
  have hsq_k : Real.sqrt (κ ^ 2 + 1) ^ 2 = κ ^ 2 + 1 := Real.sq_sqrt hk_pos.le
  have hsq_q : Real.sqrt (normSq q) ^ 2 = normSq q := Real.sq_sqrt hq.le
  have hqk : dotProd q k = (r / Real.sqrt (κ ^ 2 + 1)) * dotProd q u := by
    have h1 : ∑ i : Fin d, q i * ((r / Real.sqrt (κ ^ 2 + 1)) * (κ * μ_hat i + u i)) =
        (r * κ / Real.sqrt (κ ^ 2 + 1)) * dotProd q μ_hat +
        (r / Real.sqrt (κ ^ 2 + 1)) * dotProd q u := by
      unfold dotProd
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    change ∑ i : Fin d, q i * ((r / Real.sqrt (κ ^ 2 + 1)) * (κ * μ_hat i + u i)) = _
    rw [h1, hqμ]
    ring
  have hqkt : dotProd q k_tilde = (r / Real.sqrt (κ ^ 2 + 1)) * dotProd q u := by
    have h1 : ∑ i : Fin d, q i *
        ((κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * μ_hat i +
         (r / Real.sqrt (κ ^ 2 + 1)) * u i) =
        (κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * dotProd q μ_hat +
        (r / Real.sqrt (κ ^ 2 + 1)) * dotProd q u := by
      unfold dotProd
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    have h2 : dotProd q k_tilde = ∑ i : Fin d, q i *
        ((κ * (r - r_bar) / Real.sqrt (κ ^ 2 + 1)) * μ_hat i +
         (r / Real.sqrt (κ ^ 2 + 1)) * u i) := by
      unfold dotProd k_tilde
      refine Finset.sum_congr rfl (fun i _ => by rw [coneCentered_eq])
    rw [h2, h1, hqμ]
    ring
  have hqkp : dotProd q k_perp = (r / Real.sqrt (κ ^ 2 + 1)) * dotProd q u := by
    have h2 : dotProd q k_perp = ∑ i : Fin d, q i * ((r / Real.sqrt (κ ^ 2 + 1)) * u i) := by
      unfold dotProd k_perp
      refine Finset.sum_congr rfl (fun i _ => by rw [conePerp_eq κ r r_bar μ_hat u hμ huμ])
    rw [h2]
    unfold dotProd
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  have hsplit := cone_pointwise_energy_split κ r r_bar μ_hat u hμ hu huμ
  have hkt_pos : 0 < normSq k_tilde := by
    dsimp only [k_tilde]; rw [hsplit.1]; positivity
  have hkp_pos : 0 < normSq k_perp := by
    dsimp only [k_perp]; rw [hsplit.2]; positivity
  have hqk_ne : dotProd q k ≠ 0 := by
    rw [hqk]
    exact mul_ne_zero (div_ne_zero hr.ne' hsqrt_k) hqu
  refine ⟨by rw [hqk, hqkt], by rw [hqk, hqkp], ?_, ?_⟩
  · have hsimp : V0_mc * (1 - c_mc_sq) * normSq q * normSq k_tilde / (dotProd q k) ^ 2 =
        V0_mc * (normSq q * normSq k_tilde / (dotProd q k) ^ 2 - 1) := by
      dsimp only [c_mc_sq]
      have heq : dotProd q k_tilde = dotProd q k := by rw [hqk, hqkt]
      rw [heq]
      field_simp [hq.ne', hkt_pos.ne', hqk_ne]
    rw [hsimp]
    congr 1
    dsimp only [k_tilde, c_perp]
    rw [hsplit.1, hqk, mul_pow, div_pow, div_pow, hsq_k, hsq_q]
    field_simp [hk_pos.ne', hr.ne', hq.ne', hqu]
  · have hsimp : V0_defl * (1 - c_perp_sq) * normSq q * normSq k_perp / (dotProd q k) ^ 2 =
        V0_defl * (normSq q * normSq k_perp / (dotProd q k) ^ 2 - 1) := by
      dsimp only [c_perp_sq]
      have heq : dotProd q k_perp = dotProd q k := by rw [hqk, hqkp]
      rw [heq]
      field_simp [hq.ne', hkp_pos.ne', hqk_ne]
    rw [hsimp]
    congr 1
    dsimp only [k_perp, c_perp]
    rw [hsplit.2, hqk, mul_pow, div_pow, div_pow, hsq_k, hsq_q]
    field_simp [hk_pos.ne', hr.ne', hq.ne', hqu]

/-! ============================================================================
    GROUP 5: Paper #3 Theorem 5 (Block-g Hadamard Gate Commutator & Contraction)
    ============================================================================ -/

private lemma sylvesterUnnorm_sq (s : ℕ) (i j : Fin (2 ^ s)) :
    (sylvesterUnnorm s i j) ^ 2 = 1 := by
  induction s with
  | zero =>
    simp [sylvesterUnnorm]
  | succ s ih =>
    simp only [sylvesterUnnorm]
    rw [mul_pow, ih]
    split_ifs <;> norm_num

private lemma sylvesterUnnorm_succ (s : ℕ) (i j : Fin (2 ^ (s + 1))) :
    sylvesterUnnorm (s + 1) i j =
      (if i.val / 2 ^ s = 1 ∧ j.val / 2 ^ s = 1 then (-1 : ℝ) else 1) *
        sylvesterUnnorm s ⟨i.val % 2 ^ s, Nat.mod_lt _ (Nat.two_pow_pos s)⟩
          ⟨j.val % 2 ^ s, Nat.mod_lt _ (Nat.two_pow_pos s)⟩ := rfl

private lemma sylvesterUnnorm_orth (s : ℕ) :
    (sylvesterUnnorm s)ᵀ * sylvesterUnnorm s = ((2 ^ s : ℕ) : ℝ) • (1 : Matrix (Fin (2 ^ s)) (Fin (2 ^ s)) ℝ) := by
  induction s with
  | zero =>
    ext i j
    have hi : i = ⟨0, by simp⟩ := Fin.ext (Nat.lt_one_iff.mp i.isLt)
    have hj : j = ⟨0, by simp⟩ := Fin.ext (Nat.lt_one_iff.mp j.isLt)
    subst hi; subst hj
    rw [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    rw [Finset.sum_eq_single (⟨0, by simp⟩ : Fin (2 ^ 0))]
    · rw [Matrix.transpose_apply]; simp [sylvesterUnnorm]
    · intro b _ hb
      exfalso
      exact hb (Fin.ext (Nat.lt_one_iff.mp b.isLt))
    · intro h; exact absurd (Finset.mem_univ _) h
  | succ s ih =>
    ext i j
    rw [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    set m := 2 ^ s with hm_def
    have hm_pos : 0 < m := Nat.two_pow_pos s
    have hpow : 2 ^ (s + 1) = m + m := by rw [pow_succ, hm_def]; omega
    let e : Fin (m + m) ≃ Fin (2 ^ (s + 1)) := finCongr hpow.symm
    rw [← Equiv.sum_comp e, Fin.sum_univ_add]
    set hi := i.val / m with hhi_def
    set li : Fin m := ⟨i.val % m, Nat.mod_lt _ hm_pos⟩
    set hj := j.val / m with hhj_def
    set lj : Fin m := ⟨j.val % m, Nat.mod_lt _ hm_pos⟩
    have h_low : ∀ k : Fin m,
        ((sylvesterUnnorm (s + 1))ᵀ i (e (Fin.castAdd m k))) *
          sylvesterUnnorm (s + 1) (e (Fin.castAdd m k)) j =
        (sylvesterUnnorm s)ᵀ li k * sylvesterUnnorm s k lj := by
      intro k
      rw [Matrix.transpose_apply, Matrix.transpose_apply, sylvesterUnnorm_succ, sylvesterUnnorm_succ]
      simp only [e, finCongr_apply, Fin.val_cast, Fin.val_castAdd, ← hm_def]
      have hk_div : k.val / m = 0 := Nat.div_eq_of_lt k.isLt
      have hk_fin : (⟨k.val % m, Nat.mod_lt _ hm_pos⟩ : Fin m) = k :=
        Fin.ext (Nat.mod_eq_of_lt k.isLt)
      simp only [hk_div, hk_fin, zero_ne_one, false_and, ↓reduceIte, one_mul]
      rfl
    have h_high : ∀ k : Fin m,
        ((sylvesterUnnorm (s + 1))ᵀ i (e (Fin.natAdd m k))) *
          sylvesterUnnorm (s + 1) (e (Fin.natAdd m k)) j =
        ((if hi = 1 then (-1 : ℝ) else 1) * (if hj = 1 then (-1 : ℝ) else 1)) *
          ((sylvesterUnnorm s)ᵀ li k * sylvesterUnnorm s k lj) := by
      intro k
      rw [Matrix.transpose_apply, Matrix.transpose_apply, sylvesterUnnorm_succ, sylvesterUnnorm_succ]
      simp only [e, finCongr_apply, Fin.val_cast, Fin.val_natAdd, ← hm_def]
      have hk_div : (m + k.val) / m = 1 := by
        rw [Nat.add_div_left _ hm_pos, Nat.div_eq_of_lt k.isLt]
      have hk_fin : (⟨(m + k.val) % m, Nat.mod_lt _ hm_pos⟩ : Fin m) = k :=
        Fin.ext (by dsimp only; rw [Nat.add_mod_left, Nat.mod_eq_of_lt k.isLt])
      simp only [hk_div, hk_fin, true_and]
      change ((if hi = 1 then (-1 : ℝ) else 1) * sylvesterUnnorm s k li) *
          ((if hj = 1 then (-1 : ℝ) else 1) * sylvesterUnnorm s k lj) = _
      ring
    simp_rw [h_low, h_high, ← Finset.mul_sum]
    have hih : ∑ k : Fin m, (sylvesterUnnorm s)ᵀ li k * sylvesterUnnorm s k lj =
        ((m : ℝ) * (if li = lj then 1 else 0)) := by
      have h := congr_fun (congr_fun ih li) lj
      simpa [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, ← hm_def] using h
    rw [hih]
    have hi_lt : hi < 2 := by
      have hlt : i.val < 2 * m := lt_of_lt_of_eq i.isLt (by rw [hpow]; omega)
      exact Nat.div_lt_of_lt_mul (by omega)
    have hj_lt : hj < 2 := by
      have hlt : j.val < 2 * m := lt_of_lt_of_eq j.isLt (by rw [hpow]; omega)
      exact Nat.div_lt_of_lt_mul (by omega)
    have hij_iff : i = j ↔ hi = hj ∧ li = lj := by
      constructor
      · rintro rfl; exact ⟨rfl, rfl⟩
      · rintro ⟨h1, h2⟩
        apply Fin.ext
        have h2' : i.val % m = j.val % m := congr_arg Fin.val h2
        have hi_eq : m * hi + i.val % m = i.val := Nat.div_add_mod i.val m
        have hj_eq : m * hj + j.val % m = j.val := Nat.div_add_mod j.val m
        rw [← hi_eq, ← hj_eq, h1, h2']
    by_cases h_hi : hi = hj
    · have hsign : (if hi = 1 then (-1 : ℝ) else 1) * (if hj = 1 then (-1 : ℝ) else 1) = 1 := by
        rw [h_hi]; split_ifs <;> norm_num
      rw [hsign, one_mul]
      by_cases h_li : li = lj
      · have hij : i = j := hij_iff.mpr ⟨h_hi, h_li⟩
        simp only [h_li, hij, ↓reduceIte, mul_one, hpow, Nat.cast_add]
      · have hij : i ≠ j := fun h => h_li (hij_iff.mp h).2
        simp [h_li, hij]
    · have hi_cases : hi = 0 ∨ hi = 1 := by
        rcases Nat.eq_zero_or_pos hi with h0 | hpos
        · exact Or.inl h0
        · exact Or.inr (le_antisymm (Nat.lt_succ_iff.mp hi_lt) hpos)
      have hj_cases : hj = 0 ∨ hj = 1 := by
        rcases Nat.eq_zero_or_pos hj with h0 | hpos
        · exact Or.inl h0
        · exact Or.inr (le_antisymm (Nat.lt_succ_iff.mp hj_lt) hpos)
      have hsign : (if hi = 1 then (-1 : ℝ) else 1) * (if hj = 1 then (-1 : ℝ) else 1) = -1 := by
        rcases hi_cases with hhi | hhi <;> rcases hj_cases with hhj | hhj
        · exact absurd (hhi.trans hhj.symm) h_hi
        · rw [hhi, hhj]; norm_num
        · rw [hhi, hhj]; norm_num
        · exact absurd (hhi.trans hhj.symm) h_hi
      have hij : i ≠ j := fun h => h_hi (hij_iff.mp h).1
      rw [hsign, ite_eq_right_iff.mpr (fun h => absurd h hij)]
      ring

theorem sylvester_hadamard_orthogonal_and_flat (s : ℕ) :
    (sylvesterHadamard s)ᵀ * sylvesterHadamard s = 1 ∧
    ∀ i j : Fin (2 ^ s), (sylvesterHadamard s i j) ^ 2 = 1 / ((2 ^ s : ℕ) : ℝ) := by
  have hpos : (0 : ℝ) < ((2 ^ s : ℕ) : ℝ) := by positivity
  have hsq : Real.sqrt ((2 ^ s : ℕ) : ℝ) ^ 2 = ((2 ^ s : ℕ) : ℝ) := Real.sq_sqrt hpos.le
  constructor
  · ext i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    have hterm : ∀ k : Fin (2 ^ s),
        (sylvesterHadamard s)ᵀ i k * sylvesterHadamard s k j =
        ((sylvesterUnnorm s)ᵀ i k * sylvesterUnnorm s k j) / ((2 ^ s : ℕ) : ℝ) := by
      intro k
      simp only [Matrix.transpose_apply, sylvesterHadamard]
      have h1 : (sylvesterUnnorm s k i / Real.sqrt ((2 ^ s : ℕ) : ℝ)) *
          (sylvesterUnnorm s k j / Real.sqrt ((2 ^ s : ℕ) : ℝ)) =
          (sylvesterUnnorm s k i * sylvesterUnnorm s k j) /
            Real.sqrt ((2 ^ s : ℕ) : ℝ) ^ 2 := by ring
      rw [h1, hsq]
    simp_rw [hterm]
    rw [← Finset.sum_div]
    have horth := congr_fun (congr_fun (sylvesterUnnorm_orth s) i) j
    simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul] at horth
    rw [horth]
    split_ifs <;> field_simp [hpos.ne']
  · intro i j
    simp only [sylvesterHadamard, div_pow, sylvesterUnnorm_sq, hsq]

private lemma blockHadamard_orth {B g : ℕ}
    (H_g : Matrix (Fin g) (Fin g) ℝ) (ξ : Fin B → Fin g → ℝ)
    (hH_orth : H_gᵀ * H_g = 1)
    (hξ : ∀ r : Fin B, ∀ j : Fin g, (ξ r j) ^ 2 = 1) :
    (blockHadamard H_g ξ)ᵀ * blockHadamard H_g ξ = 1 := by
  ext ⟨r₁, i⟩ ⟨r₂, j⟩
  rw [Matrix.mul_apply, Matrix.one_apply, Fintype.sum_prod_type]
  by_cases hr : r₁ = r₂
  · subst hr
    have houter : ∀ r : Fin B,
        (∑ k : Fin g, (blockHadamard H_g ξ)ᵀ (r₁, i) (r, k) *
          blockHadamard H_g ξ (r, k) (r₁, j)) =
        if r = r₁ then (ξ r₁ i * ξ r₁ j) * ∑ k : Fin g, H_gᵀ i k * H_g k j else 0 := by
      intro r
      by_cases hrr : r = r₁
      · subst hrr
        simp only [↓reduceIte, Matrix.transpose_apply, blockHadamard]
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun k _ => by ring)
      · simp only [hrr, ↓reduceIte, Matrix.transpose_apply, blockHadamard]
        simp
    simp_rw [houter]
    rw [Finset.sum_ite_eq' Finset.univ r₁]
    simp only [Finset.mem_univ, ↓reduceIte]
    have hH := congr_fun (congr_fun hH_orth i) j
    simp only [Matrix.mul_apply, Matrix.one_apply] at hH
    rw [hH]
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte, mul_one]
      have := hξ r₁ i
      nlinarith
    · simp [hij]
  · have hzero : ∀ r : Fin B, ∀ k : Fin g,
        (blockHadamard H_g ξ)ᵀ (r₁, i) (r, k) * blockHadamard H_g ξ (r, k) (r₂, j) = 0 := by
      intro r k
      simp only [Matrix.transpose_apply, blockHadamard]
      by_cases h1 : r = r₁
      · subst h1; simp [hr]
      · simp [h1]
    have hneq : (r₁, i) ≠ (r₂, j) := fun h => hr (congr_arg Prod.fst h)
    simp_rw [hzero]
    simp [hneq]

private lemma frobenius_commutator_orth {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℝ) (d : ι → ℝ) (hM : Mᵀ * M = 1) :
    let D := Matrix.diagonal d
    frobeniusNormSq (Mᵀ * D * M - D) =
      2 * (∑ i : ι, (d i) ^ 2) - 2 * ∑ a : ι, ∑ b : ι, (M a b) ^ 2 * d a * d b := by
  intro D
  have hdet : IsUnit M.det :=
    isUnit_iff_exists_inv'.mpr ⟨(Mᵀ).det, by rw [← Matrix.det_mul, hM, Matrix.det_one]⟩
  have hMMT : M * Mᵀ = 1 := by
    have hinv : M⁻¹ = Mᵀ := Matrix.inv_eq_left_inv hM
    rw [← hinv, Matrix.mul_nonsing_inv M hdet]
  set A := Mᵀ * D * M with hA_def
  have hA_symm : Aᵀ = A := by
    simp only [hA_def, D, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc]
  have hA_sq : A * A = Mᵀ * (D * D) * M := by
    calc A * A = Mᵀ * D * (M * Mᵀ) * D * M := by simp only [hA_def, Matrix.mul_assoc]
      _ = Mᵀ * (D * D) * M := by rw [hMMT, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have hfrob_A : frobeniusNormSq A = ∑ i : ι, (d i) ^ 2 := by
    have htr : frobeniusNormSq A = Matrix.trace (A * A) := by
      unfold frobeniusNormSq Matrix.trace
      simp only [Matrix.diag_apply, Matrix.mul_apply]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
      have hsym : A j i = A i j := by
        have := congr_fun (congr_fun hA_symm i) j
        simpa [Matrix.transpose_apply] using this
      rw [hsym, sq]
    rw [htr, hA_sq]
    have hcyc : Matrix.trace (Mᵀ * (D * D) * M) = Matrix.trace (D * D) := by
      rw [Matrix.trace_mul_cycle, ← Matrix.mul_assoc, hMMT, Matrix.one_mul]
    rw [hcyc]
    unfold Matrix.trace
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp [D, Matrix.diagonal_mul_diagonal, sq]
  have hfrob_D : frobeniusNormSq D = ∑ i : ι, (d i) ^ 2 := by
    unfold frobeniusNormSq
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hterm : ∀ j : ι, (D i j) ^ 2 = if i = j then (d i) ^ 2 else 0 := by
      intro j; simp [D, Matrix.diagonal_apply]
    simp_rw [hterm]
    simp
  have hcross : ∑ i : ι, ∑ j : ι, A i j * D i j = ∑ a : ι, ∑ b : ι, (M a b) ^ 2 * d a * d b := by
    have hinner : ∀ i : ι, ∑ j : ι, A i j * D i j = A i i * d i := by
      intro i
      have hterm : ∀ j : ι, A i j * D i j = if i = j then A i i * d i else 0 := by
        intro j; simp only [D, Matrix.diagonal_apply]; split_ifs with h
        · subst h; rfl
        · simp
      simp_rw [hterm]
      simp
    simp_rw [hinner]
    have hAii : ∀ i : ι, A i i = ∑ a : ι, (M a i) ^ 2 * d a := by
      intro i
      simp only [hA_def, Matrix.mul_apply, Matrix.transpose_apply, D, Matrix.diagonal_apply]
      have hmid : ∀ k : ι,
          (∑ x : ι, M x i * (if x = k then d x else 0)) * M k i = (M k i) ^ 2 * d k := by
        intro k
        have : ∑ x : ι, M x i * (if x = k then d x else 0) = M k i * d k := by
          simp
        rw [this]; ring
      simp_rw [hmid]
    simp_rw [hAii, Finset.sum_mul]
    rw [Finset.sum_comm]
  unfold frobeniusNormSq at hfrob_A hfrob_D ⊢
  have hexp : ∑ i : ι, ∑ j : ι, ((A - D) i j) ^ 2 =
      (∑ i : ι, ∑ j : ι, (A i j) ^ 2) - 2 * (∑ i : ι, ∑ j : ι, A i j * D i j) +
      (∑ i : ι, ∑ j : ι, (D i j) ^ 2) := by
    simp only [Matrix.sub_apply]
    have hpt : ∀ i j : ι, (A i j - D i j) ^ 2 = (A i j) ^ 2 - 2 * (A i j * D i j) + (D i j) ^ 2 :=
      fun _ _ => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hfrob_A, hfrob_D, hcross]
  ring

theorem block_hadamard_gate_commutator {B g : ℕ} (hg : 0 < g)
    (H_g : Matrix (Fin g) (Fin g) ℝ) (ξ : Fin B → Fin g → ℝ)
    (σ : Fin B × Fin g → ℝ)
    (hH_orth : H_gᵀ * H_g = 1)
    (hH_flat : ∀ i j : Fin g, (H_g i j) ^ 2 = 1 / (g : ℝ))
    (hξ : ∀ r : Fin B, ∀ j : Fin g, (ξ r j) ^ 2 = 1) :
    let H := blockHadamard H_g ξ
    let D_σ := Matrix.diagonal σ
    frobeniusNormSq (Hᵀ * D_σ * H - D_σ) =
      2 * ∑ r : Fin B, ∑ i : Fin g, (σ (r, i) - blockMean σ r) ^ 2 := by
  intro H D_σ
  have hg_pos : (0 : ℝ) < (g : ℝ) := Nat.cast_pos.mpr hg
  have hH_block : Hᵀ * H = 1 := blockHadamard_orth H_g ξ hH_orth hξ
  rw [frobenius_commutator_orth H σ hH_block]
  have h1 : ∑ p : Fin B × Fin g, (σ p) ^ 2 = ∑ r : Fin B, ∑ i : Fin g, (σ (r, i)) ^ 2 :=
    Fintype.sum_prod_type _
  have h2 : ∑ a : Fin B × Fin g, ∑ b : Fin B × Fin g, (H a b) ^ 2 * σ a * σ b =
      ∑ r : Fin B, (∑ i : Fin g, σ (r, i)) ^ 2 / (g : ℝ) := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    have hinner : ∀ i : Fin g,
        ∑ b : Fin B × Fin g, (H (r, i) b) ^ 2 * σ (r, i) * σ b =
        (1 / (g : ℝ)) * σ (r, i) * ∑ j : Fin g, σ (r, j) := by
      intro i
      rw [Fintype.sum_prod_type]
      have hrb : ∀ r' : Fin B,
          (∑ j : Fin g, (H (r, i) (r', j)) ^ 2 * σ (r, i) * σ (r', j)) =
          if r' = r then (1 / (g : ℝ)) * σ (r, i) * ∑ j : Fin g, σ (r, j) else 0 := by
        intro r'
        by_cases hrr : r' = r
        · rw [hrr]
          simp only [↓reduceIte, H, blockHadamard]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [mul_pow, hH_flat i j, hξ r j]
          ring
        · have hne : r ≠ r' := Ne.symm hrr
          simp only [hrr, ↓reduceIte, H, blockHadamard, hne]
          simp
      simp_rw [hrb]
      rw [Finset.sum_ite_eq' Finset.univ r]
      simp
    simp_rw [hinner]
    rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  rw [h1, h2]
  have hvar : ∀ r : Fin B,
      ∑ i : Fin g, (σ (r, i) - blockMean σ r) ^ 2 =
      (∑ i : Fin g, (σ (r, i)) ^ 2) - (∑ i : Fin g, σ (r, i)) ^ 2 / (g : ℝ) := by
    intro r
    unfold blockMean
    set S := ∑ i : Fin g, σ (r, i)
    have hpt : ∀ i : Fin g, (σ (r, i) - S / (g : ℝ)) ^ 2 =
        (σ (r, i)) ^ 2 - 2 * (S / (g : ℝ)) * σ (r, i) + (S / (g : ℝ)) ^ 2 := fun _ => by ring
    simp_rw [hpt]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hg_pos.ne']
    ring
  simp_rw [hvar]
  rw [Finset.sum_sub_distrib]
  ring

theorem block_hadamard_commutator_eq_zero_iff {B g : ℕ} (hg : 0 < g)
    (H_g : Matrix (Fin g) (Fin g) ℝ) (ξ : Fin B → Fin g → ℝ)
    (σ : Fin B × Fin g → ℝ)
    (hH_orth : H_gᵀ * H_g = 1)
    (hH_flat : ∀ i j : Fin g, (H_g i j) ^ 2 = 1 / (g : ℝ))
    (hξ : ∀ r : Fin B, ∀ j : Fin g, (ξ r j) ^ 2 = 1) :
    let H := blockHadamard H_g ξ
    let D_σ := Matrix.diagonal σ
    frobeniusNormSq (Hᵀ * D_σ * H - D_σ) = 0 ↔
      ∀ r : Fin B, ∀ i j : Fin g, σ (r, i) = σ (r, j) := by
  intro H D_σ
  rw [block_hadamard_gate_commutator hg H_g ξ σ hH_orth hH_flat hξ]
  have hg_pos : (0 : ℝ) < (g : ℝ) := Nat.cast_pos.mpr hg
  constructor
  · intro h0 r i j
    have hsum0 : ∑ r' : Fin B, ∑ i' : Fin g, (σ (r', i') - blockMean σ r') ^ 2 = 0 := by linarith
    have hr0 : ∑ i' : Fin g, (σ (r, i') - blockMean σ r) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun r' _ =>
        Finset.sum_nonneg (fun i' _ => sq_nonneg _))).mp hsum0 r (Finset.mem_univ r)
    have h_all : ∀ k : Fin g, σ (r, k) = blockMean σ r := by
      intro k
      have hk := (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => sq_nonneg _)).mp hr0 k (Finset.mem_univ k)
      have hk' : σ (r, k) - blockMean σ r = 0 := sq_eq_zero_iff.mp hk
      linarith
    rw [h_all i, h_all j]
  · intro hconst
    have hzero : ∀ r : Fin B, ∀ i : Fin g, σ (r, i) - blockMean σ r = 0 := by
      intro r i
      unfold blockMean
      have hsum : ∑ j : Fin g, σ (r, j) = (g : ℝ) * σ (r, i) := by
        calc ∑ j : Fin g, σ (r, j) = ∑ _j : Fin g, σ (r, i) :=
              Finset.sum_congr rfl (fun j _ => hconst r j i)
          _ = (g : ℝ) * σ (r, i) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [hsum, mul_div_cancel_left₀ _ hg_pos.ne', sub_self]
    simp [hzero]

theorem block_hadamard_commutator_diag_entry {B g : ℕ} (hg : 0 < g)
    (H_g : Matrix (Fin g) (Fin g) ℝ) (ξ : Fin B → Fin g → ℝ)
    (σ : Fin B × Fin g → ℝ)
    (hH_flat : ∀ i j : Fin g, (H_g i j) ^ 2 = 1 / (g : ℝ))
    (hξ : ∀ r : Fin B, ∀ j : Fin g, (ξ r j) ^ 2 = 1)
    (r : Fin B) (i : Fin g) :
    let H := blockHadamard H_g ξ
    let D_σ := Matrix.diagonal σ
    (Hᵀ * D_σ * H - D_σ) (r, i) (r, i) = blockMean σ r - σ (r, i) := by
  intro H D_σ
  simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply,
    D_σ, Matrix.diagonal_apply, ↓reduceIte]
  have hmid : ∀ x : Fin B × Fin g,
      (∑ y : Fin B × Fin g, H y (r, i) * (if y = x then σ y else 0)) * H x (r, i) =
      (H x (r, i)) ^ 2 * σ x := by
    intro x
    have : ∑ y : Fin B × Fin g, H y (r, i) * (if y = x then σ y else 0) = H x (r, i) * σ x := by
      simp
    rw [this]; ring
  simp_rw [hmid]
  rw [Fintype.sum_prod_type]
  have houter : ∀ r' : Fin B,
      (∑ a : Fin g, (H (r', a) (r, i)) ^ 2 * σ (r', a)) =
      if r' = r then blockMean σ r else 0 := by
    intro r'
    by_cases hrr : r' = r
    · rw [hrr]
      simp only [↓reduceIte, H, blockHadamard]
      unfold blockMean
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [mul_pow, hH_flat a i, hξ r i]
      ring
    · simp only [hrr, ↓reduceIte, H, blockHadamard]
      simp
  simp_rw [houter]
  rw [Finset.sum_ite_eq' Finset.univ r]
  simp

theorem pre_gate_inverse_fwht_contraction {ι : Type*} [Fintype ι] [DecidableEq ι]
    (H : Matrix ι ι ℝ) (σ o o_tilde_H : ι → ℝ) (M_σ : ℝ)
    (hM : 0 ≤ M_σ) (hσ : ∀ i : ι, |σ i| ≤ M_σ) :
    let o_tilde := Hᵀ.mulVec o_tilde_H
    let y_pre := (Matrix.diagonal σ).mulVec o_tilde
    let y_exact := (Matrix.diagonal σ).mulVec o
    (∑ i : ι, (y_pre i - y_exact i) ^ 2) ≤
      M_σ ^ 2 * (∑ i : ι, (o_tilde i - o i) ^ 2) := by
  intro o_tilde y_pre y_exact
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun i _ => ?_)
  have hy : y_pre i - y_exact i = σ i * (o_tilde i - o i) := by
    simp only [y_pre, y_exact, Matrix.mulVec_diagonal]
    ring
  rw [hy, mul_pow]
  have hsq : (σ i) ^ 2 ≤ M_σ ^ 2 := by
    have h1 := hσ i
    have h2 : |σ i| ^ 2 ≤ M_σ ^ 2 := by nlinarith [abs_nonneg (σ i)]
    rwa [sq_abs] at h2
  exact mul_le_mul_of_nonneg_right hsq (sq_nonneg _)

theorem pre_gate_sigmoid_strict_contraction {ι : Type*} [Fintype ι] [DecidableEq ι]
    (H : Matrix ι ι ℝ) (σ o o_tilde_H : ι → ℝ)
    (hσ : ∀ i : ι, 0 < σ i ∧ σ i < 1)
    (hne : Hᵀ.mulVec o_tilde_H ≠ o) :
    let o_tilde := Hᵀ.mulVec o_tilde_H
    let y_pre := (Matrix.diagonal σ).mulVec o_tilde
    let y_exact := (Matrix.diagonal σ).mulVec o
    (∑ i : ι, (y_pre i - y_exact i) ^ 2) <
      ∑ i : ι, (o_tilde i - o i) ^ 2 := by
  intro o_tilde y_pre y_exact
  have hex : ∃ i : ι, o_tilde i ≠ o i := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  obtain ⟨i₀, hi₀⟩ := hex
  apply Finset.sum_lt_sum
  · intro i _
    have hy : y_pre i - y_exact i = σ i * (o_tilde i - o i) := by
      simp only [y_pre, y_exact, Matrix.mulVec_diagonal]; ring
    rw [hy, mul_pow]
    have hsq : (σ i) ^ 2 ≤ 1 := by nlinarith [(hσ i).1, (hσ i).2]
    nlinarith [sq_nonneg (o_tilde i - o i)]
  · refine ⟨i₀, Finset.mem_univ i₀, ?_⟩
    have hy : y_pre i₀ - y_exact i₀ = σ i₀ * (o_tilde i₀ - o i₀) := by
      simp only [y_pre, y_exact, Matrix.mulVec_diagonal]; ring
    rw [hy, mul_pow]
    have hsq : (σ i₀) ^ 2 < 1 := by nlinarith [(hσ i₀).1, (hσ i₀).2]
    have hd : 0 < (o_tilde i₀ - o i₀) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hi₀)
    nlinarith
