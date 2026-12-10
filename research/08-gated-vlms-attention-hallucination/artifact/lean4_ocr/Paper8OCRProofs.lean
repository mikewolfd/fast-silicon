/-
  Paper8OCRProofs.lean
  ====================
  Pure-kernel Lean 4.36 machine-checked proofs for all 14 frozen theorems in
  `Paper8OCRSpec.lean` (Paper #8 Gated OCR VLMs, Emitted-Token Blindness,
  Single-Head Softmax TV Perturbation, Split-Conformal Risk Control `+B/(n+1)`,
  and Async ANE Overlap Latency Roofline / Spatial Conservation).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper8OCRDefs

open scoped BigOperators

private lemma p8_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Private Helpers: TV Decomposition, Norm Triangle Inequality, and Hyperbolic Identities -/

private lemma p8_tv_decomp {N : ℕ} (P₀ Q : Fin N → ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q) :
    let m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
    let a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
    let b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
    (∀ i, Q i = m i + a i) ∧
    (∀ i, P₀ i = m i + b i) ∧
    (∀ i, 0 ≤ m i ∧ 0 ≤ a i ∧ 0 ≤ b i) ∧
    (∑ i, a i = p8TVDist Q P₀) ∧
    (∑ i, b i = p8TVDist Q P₀) ∧
    (∑ i, m i = 1 - p8TVDist Q P₀) ∧
    (0 ≤ p8TVDist Q P₀ ∧ p8TVDist Q P₀ ≤ 1) := by
  dsimp only
  set m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
  set a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
  set b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
  have hQm : ∀ i, Q i = m i + a i := fun i => by
    dsimp only [m, a]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [min_eq_left h, max_eq_left (sub_nonneg.mpr h)]; ring
    · rw [min_eq_right h, max_eq_right (sub_nonpos.mpr h)]; ring
  have hPm : ∀ i, P₀ i = m i + b i := fun i => by
    dsimp only [m, b]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h)]; ring
    · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]; ring
  have hnn : ∀ i, 0 ≤ m i ∧ 0 ≤ a i ∧ 0 ≤ b i := fun i =>
    ⟨le_min (hP₀.1 i) (hQ.1 i), le_max_right _ _, le_max_right _ _⟩
  have habs : ∀ i, |Q i - P₀ i| = a i + b i := fun i => by
    dsimp only [a, b]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_left (sub_nonneg.mpr h),
          max_eq_right (sub_nonpos.mpr h)]; ring
    · rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_right (sub_nonpos.mpr h),
          max_eq_left (sub_nonneg.mpr h)]; ring
  have hsub : ∀ i, Q i - P₀ i = a i - b i := fun i => by
    rw [hQm i, hPm i]; ring
  have hbal : (∑ i : Fin N, a i) = ∑ i : Fin N, b i := by
    have h0 : ∑ i : Fin N, (Q i - P₀ i) = 0 := by
      rw [Finset.sum_sub_distrib, hQ.2, hP₀.2, sub_self]
    simp_rw [hsub, Finset.sum_sub_distrib] at h0
    linarith
  have h2tv : (∑ i : Fin N, a i) + (∑ i : Fin N, b i) = 2 * p8TVDist Q P₀ := by
    unfold p8TVDist
    rw [← Finset.sum_add_distrib]
    have : ∑ i : Fin N, |Q i - P₀ i| = ∑ i : Fin N, (a i + b i) :=
      Finset.sum_congr rfl fun i _ => habs i
    linarith
  have hsum_a : ∑ i : Fin N, a i = p8TVDist Q P₀ := by linarith
  have hsum_b : ∑ i : Fin N, b i = p8TVDist Q P₀ := by linarith
  have hsum_m : ∑ i : Fin N, m i = 1 - p8TVDist Q P₀ := by
    have hQsum : ∑ i : Fin N, Q i = (∑ i : Fin N, m i) + ∑ i : Fin N, a i := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => hQm i
    linarith [hQ.2]
  have htv_nn : 0 ≤ p8TVDist Q P₀ := by
    rw [← hsum_a]; exact Finset.sum_nonneg fun i _ => (hnn i).2.1
  have htv_le1 : p8TVDist Q P₀ ≤ 1 := by
    have hm_nn : 0 ≤ ∑ i : Fin N, m i := Finset.sum_nonneg fun i _ => (hnn i).1
    linarith
  exact ⟨hQm, hPm, hnn, hsum_a, hsum_b, hsum_m, htv_nn, htv_le1⟩

private lemma p8_tanh_eq_exp_ratio (u : ℝ) :
    Real.tanh u = (Real.exp (2 * u) - 1) / (Real.exp (2 * u) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp u := Real.exp_pos u
  have h2u : Real.exp (2 * u) = Real.exp u * Real.exp u := by rw [two_mul, Real.exp_add]
  have hne1 : Real.exp u + Real.exp (-u) ≠ 0 := by positivity
  have hne2 : Real.exp (2 * u) + 1 ≠ 0 := by positivity
  rw [Real.exp_neg, h2u]
  field_simp [hpos.ne', hne1, hne2]

private lemma p8_amgm_opt (K u u₀ : ℝ) (_hK : 0 < K) (hu : 0 < u) (_hu0 : 0 < u₀)
    (hsq : u₀ ^ 2 = K) :
    2 * u₀ ≤ u + K / u := by
  have h : (u - u₀) ^ 2 / u = u + K / u - 2 * u₀ := by
    rw [← hsq]; field_simp [hu.ne']; ring
  have hnn : 0 ≤ (u - u₀) ^ 2 / u := div_nonneg (sq_nonneg _) hu.le
  linarith

private lemma p8_u_plus_K_div_u_monotone (K u₁ u₂ : ℝ) (_hK : 0 ≤ K) (h1 : 0 < u₁)
    (h12 : u₁ ≤ u₂) (hbound : K ≤ u₁ * u₂) :
    u₁ + K / u₁ ≤ u₂ + K / u₂ := by
  have h2 : 0 < u₂ := lt_of_lt_of_le h1 h12
  have hdiff : (u₂ + K / u₂) - (u₁ + K / u₁) = (u₂ - u₁) * (u₁ * u₂ - K) / (u₁ * u₂) := by
    field_simp [h1.ne', h2.ne']; ring
  have hnn : 0 ≤ (u₂ - u₁) * (u₁ * u₂ - K) / (u₁ * u₂) :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  linarith

private lemma p8_u_plus_K_div_u_antitone (K u₁ u₂ : ℝ) (h1 : 0 < u₁)
    (h12 : u₁ ≤ u₂) (hbound : u₁ * u₂ ≤ K) :
    u₂ + K / u₂ ≤ u₁ + K / u₁ := by
  have h2 : 0 < u₂ := lt_of_lt_of_le h1 h12
  have hdiff : (u₁ + K / u₁) - (u₂ + K / u₂) = (u₂ - u₁) * (K - u₁ * u₂) / (u₁ * u₂) := by
    field_simp [h1.ne', h2.ne']; ring
  have hnn : 0 ≤ (u₂ - u₁) * (K - u₁ * u₂) / (u₁ * u₂) :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  linarith

private lemma p8Norm_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p8Norm u := Real.sqrt_nonneg _

private lemma p8Norm_sq {d : ℕ} (u : Fin d → ℝ) : (p8Norm u) ^ 2 = ∑ c : Fin d, (u c) ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma p8Norm_add_le {d : ℕ} (u v : Fin d → ℝ) :
    p8Norm (fun c => u c + v c) ≤ p8Norm u + p8Norm v := by
  have hcs : (∑ c : Fin d, u c * v c) ^ 2 ≤ (∑ c : Fin d, (u c) ^ 2) * (∑ c : Fin d, (v c) ^ 2) := by
    have h0 : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hid : ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
        2 * ((∑ i : Fin d, (u i) ^ 2) * (∑ j : Fin d, (v j) ^ 2) - (∑ i : Fin d, u i * v i) ^ 2) := by
      have hexp : ∀ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
          (u i) ^ 2 * (∑ j : Fin d, (v j) ^ 2) - 2 * (u i * v i) * (∑ j : Fin d, u j * v j) +
          (v i) ^ 2 * (∑ j : Fin d, (u j) ^ 2) := fun i => by
        calc ∑ j : Fin d, (u i * v j - u j * v i) ^ 2
            = ∑ j : Fin d, ((u i) ^ 2 * (v j) ^ 2 - 2 * (u i * v i) * (u j * v j) +
                (v i) ^ 2 * (u j) ^ 2) := Finset.sum_congr rfl fun j _ => by ring
          _ = _ := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                  ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
      rw [Finset.sum_congr rfl fun i _ => hexp i, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
      ring
    linarith
  have hdot : ∑ c : Fin d, u c * v c ≤ p8Norm u * p8Norm v := by
    have hsq : (∑ c : Fin d, u c * v c) ^ 2 ≤ (p8Norm u * p8Norm v) ^ 2 := by
      rw [mul_pow, p8Norm_sq, p8Norm_sq]; exact hcs
    nlinarith [mul_nonneg (p8Norm_nonneg u) (p8Norm_nonneg v)]
  have hsq_add : ∑ c : Fin d, (u c + v c) ^ 2 ≤ (p8Norm u + p8Norm v) ^ 2 := by
    have hexp : ∑ c : Fin d, (u c + v c) ^ 2 =
        (∑ c : Fin d, (u c) ^ 2) + 2 * (∑ c : Fin d, u c * v c) + (∑ c : Fin d, (v c) ^ 2) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun c _ => by ring
    rw [hexp, add_sq, p8Norm_sq, p8Norm_sq]
    linarith
  calc p8Norm (fun c => u c + v c) = Real.sqrt (∑ c : Fin d, (u c + v c) ^ 2) := rfl
    _ ≤ Real.sqrt ((p8Norm u + p8Norm v) ^ 2) := Real.sqrt_le_sqrt hsq_add
    _ = p8Norm u + p8Norm v := Real.sqrt_sq (add_nonneg (p8Norm_nonneg u) (p8Norm_nonneg v))

private lemma p8Norm_smul {d : ℕ} (a : ℝ) (u : Fin d → ℝ) :
    p8Norm (fun c => a * u c) = |a| * p8Norm u := by
  unfold p8Norm
  have h : (∑ c : Fin d, (a * u c) ^ 2) = a ^ 2 * ∑ c : Fin d, (u c) ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun c _ => by ring
  rw [h, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

private lemma p8Norm_sum_le {ι : Type*} (s : Finset ι) {d : ℕ} (f : ι → Fin d → ℝ) :
    p8Norm (fun c => ∑ i ∈ s, f i c) ≤ ∑ i ∈ s, p8Norm (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [p8Norm]
  | insert a s ha ih =>
    have heq : (fun c => ∑ i ∈ insert a s, f i c) = (fun c => f a c + ∑ i ∈ s, f i c) := by
      ext c; exact Finset.sum_insert ha
    rw [heq, Finset.sum_insert ha]
    exact (p8Norm_add_le (f a) (fun c => ∑ i ∈ s, f i c)).trans (add_le_add le_rfl ih)

/-! ### Group 1: Emitted-Token Blindness (Theorem 1 Parts 1–3 & Corollary 1.2) -/

theorem le_cam_silent_recall_floor {N : ℕ} (P₀ Q φ : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hφ0 : ∀ i : Fin N, 0 ≤ φ i) (hφ1 : ∀ i : Fin N, φ i ≤ 1)
    (htv : p8TVDist Q P₀ ≤ η) :
    (∑ i : Fin N, Q i * φ i) ≤ min 1 ((∑ i : Fin N, P₀ i * φ i) + η) := by
  have hd := p8_tv_decomp P₀ Q hP₀ hQ
  rcases hd with ⟨hQm, hPm, hnn, hsum_a, _, _, _, _⟩
  refine le_min ?_ ?_
  · calc ∑ i : Fin N, Q i * φ i ≤ ∑ i : Fin N, Q i * 1 :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hφ1 i) (hQ.1 i)
      _ = 1 := by simp [hQ.2]
  · have hdiff : (∑ i : Fin N, Q i * φ i) - (∑ i : Fin N, P₀ i * φ i) ≤ p8TVDist Q P₀ := by
      rw [← Finset.sum_sub_distrib, ← hsum_a]
      refine Finset.sum_le_sum fun i _ => ?_
      have h1 : Q i * φ i - P₀ i * φ i = (Q i - P₀ i) * φ i := by ring
      rw [h1]
      have h2 : Q i - P₀ i ≤ max (Q i - P₀ i) 0 := le_max_left _ _
      calc (Q i - P₀ i) * φ i ≤ max (Q i - P₀ i) 0 * φ i :=
            mul_le_mul_of_nonneg_right h2 (hφ0 i)
        _ ≤ max (Q i - P₀ i) 0 * 1 :=
            mul_le_mul_of_nonneg_left (hφ1 i) (le_max_right _ _)
        _ = max (Q i - P₀ i) 0 := mul_one _
    linarith

theorem emitted_token_blindness_auroc_ceiling {N : ℕ} (s P₀ Q : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hη1 : η ≤ 1) (htv : p8TVDist Q P₀ ≤ η) :
    aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
  have hd := p8_tv_decomp P₀ Q hP₀ hQ
  rcases hd with ⟨hQm, hPm, hnn, hsum_a, hsum_b, hsum_m, htv_nn, htv_le1⟩
  set m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
  set a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
  set b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
  set δ := p8TVDist Q P₀
  have hK_sym : ∀ x y : ℝ, aurocKernel x y + aurocKernel y x = 1 := by
    intro x y; unfold aurocKernel
    rcases lt_trichotomy x y with h | rfl | h
    · simp only [h, not_lt.mpr h.le, h.ne', ↓reduceIte]; norm_num
    · simp only [lt_irrefl x, ↓reduceIte]; norm_num
    · simp only [h, not_lt.mpr h.le, h.ne', ↓reduceIte]; norm_num
  have hK_le1 : ∀ x y : ℝ, aurocKernel x y ≤ 1 := by
    intro x y; unfold aurocKernel
    split_ifs <;> norm_num
  have h_mm : ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j) =
      (1 / 2 : ℝ) * (1 - δ) ^ 2 := by
    have htwice : 2 * (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) =
        (∑ i : Fin N, m i) ^ 2 := by
      have hswap : ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j) =
          ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s j) (s i) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      calc 2 * (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j))
          = (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) +
            (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s j) (s i)) := by linarith
        _ = ∑ i : Fin N, ∑ j : Fin N, m i * m j * (aurocKernel (s i) (s j) + aurocKernel (s j) (s i)) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ i : Fin N, ∑ j : Fin N, m i * m j := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [hK_sym, mul_one]
        _ = (∑ i : Fin N, m i) ^ 2 := by
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    rw [hsum_m] at htwice
    linarith
  have h_bound : ∀ u v : Fin N → ℝ, (∀ i, 0 ≤ u i) → (∀ j, 0 ≤ v j) →
      ∑ i : Fin N, ∑ j : Fin N, u i * v j * aurocKernel (s i) (s j) ≤
        (∑ i : Fin N, u i) * (∑ j : Fin N, v j) := by
    intro u v hu hv
    calc ∑ i : Fin N, ∑ j : Fin N, u i * v j * aurocKernel (s i) (s j)
        ≤ ∑ i : Fin N, ∑ j : Fin N, u i * v j * 1 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hK_le1 _ _) (mul_nonneg (hu i) (hv j))
      _ = (∑ i : Fin N, u i) * (∑ j : Fin N, v j) := by
          simp_rw [mul_one]; rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  have h_ma := h_bound m a (fun i => (hnn i).1) (fun j => (hnn j).2.1)
  have h_bm := h_bound b m (fun i => (hnn i).2.2) (fun j => (hnn j).1)
  have h_ba := h_bound b a (fun i => (hnn i).2.2) (fun j => (hnn j).2.1)
  rw [hsum_m, hsum_a] at h_ma
  rw [hsum_b, hsum_m] at h_bm
  rw [hsum_b, hsum_a] at h_ba
  have hexpand : aurocScore s P₀ Q =
      (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, m i * a j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, b i * m j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, b i * a j * aurocKernel (s i) (s j)) := by
    unfold aurocScore
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hPm i, hQm j]; ring
  have hδ_bound : aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + δ - δ ^ 2 / 2 := by
    rw [hexpand, h_mm]; linarith
  have hmono : (1 / 2 : ℝ) + δ - δ ^ 2 / 2 ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
    have hdiff : ((1 / 2 : ℝ) + η - η ^ 2 / 2) - ((1 / 2 : ℝ) + δ - δ ^ 2 / 2) =
        (η - δ) * (1 - (η + δ) / 2) := by ring
    have hnn' : 0 ≤ (η - δ) * (1 - (η + δ) / 2) := mul_nonneg (by linarith) (by linarith)
    linarith
  exact hδ_bound.trans hmono

theorem emitted_token_blindness_3point_attainment (η : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    p8IsProbDist (![0, 1 - η, η] : Fin 3 → ℝ) ∧
    p8IsProbDist (![η, 1 - η, 0] : Fin 3 → ℝ) ∧
    p8TVDist (![η, 1 - η, 0] : Fin 3 → ℝ) ![0, 1 - η, η] = η ∧
    aurocScore (![2, 1, 0] : Fin 3 → ℝ) ![0, 1 - η, η] ![η, 1 - η, 0] =
      (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨fun i => ?_, ?_⟩
    · fin_cases i <;> simp <;> linarith
    · simp [Fin.sum_univ_three]
  · refine ⟨fun i => ?_, ?_⟩
    · fin_cases i <;> simp <;> linarith
    · simp [Fin.sum_univ_three]
  · unfold p8TVDist
    rw [Fin.sum_univ_three]
    simp [abs_of_nonneg hη0, abs_neg]
    ring
  · unfold aurocScore
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, aurocKernel]
    norm_num
    ring

theorem emitted_token_blindness_mixture_ceiling {N : ℕ}
    (s P₀ P₁_vis P₁_sil : Fin N → ℝ) (π_sil η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hPv : p8IsProbDist P₁_vis) (hPs : p8IsProbDist P₁_sil)
    (hπ0 : 0 ≤ π_sil) (hπ1 : π_sil ≤ 1) (hη1 : η ≤ 1)
    (htv : p8TVDist P₁_sil P₀ ≤ η) :
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil ∧
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) ≤
      1 - (π_sil / 2) * (1 - η) ^ 2 := by
  have hlin : aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil := by
    unfold aurocScore
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hvis_le1 : aurocScore s P₀ P₁_vis ≤ 1 := by
    unfold aurocScore
    have hK_le1 : ∀ x y : ℝ, aurocKernel x y ≤ 1 := fun x y => by
      unfold aurocKernel; split_ifs <;> norm_num
    calc ∑ i : Fin N, ∑ j : Fin N, P₀ i * P₁_vis j * aurocKernel (s i) (s j)
        ≤ ∑ i : Fin N, ∑ j : Fin N, P₀ i * P₁_vis j * 1 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hK_le1 _ _) (mul_nonneg (hP₀.1 i) (hPv.1 j))
      _ = (∑ i : Fin N, P₀ i) * (∑ j : Fin N, P₁_vis j) := by
          simp_rw [mul_one]; rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
      _ = 1 := by rw [hP₀.2, hPv.2, mul_one]
  have hsil_le := emitted_token_blindness_auroc_ceiling s P₀ P₁_sil η hP₀ hPs hη1 htv
  refine ⟨hlin, ?_⟩
  rw [hlin]
  nlinarith

theorem emitted_token_blindness_fpr_and_escalation_floor
    (π_sil p_err R TPR_vis TPR_sil β η : ℝ)
    (hπ : 0 < π_sil) (hπ1 : π_sil ≤ 1) (hp0 : 0 ≤ p_err) (hp1 : p_err ≤ 1)
    (hR : R = (1 - π_sil) * TPR_vis + π_sil * TPR_sil)
    (hvis : TPR_vis ≤ 1) (hsil : TPR_sil ≤ β + η) :
    1 - (1 - R) / π_sil - η ≤ β ∧
    p_err * R + (1 - p_err) * (1 - (1 - R) / π_sil - η) ≤
      p_err * R + (1 - p_err) * β := by
  have _ : 0 ≤ p_err := hp0
  have h1 : 1 - R ≥ π_sil * (1 - β - η) := by
    have hbound : R ≤ (1 - π_sil) * 1 + π_sil * (β + η) := by nlinarith
    nlinarith
  have hdiv : 1 - β - η ≤ (1 - R) / π_sil := (le_div_iff₀ hπ).mpr (by linarith)
  have hβ : 1 - (1 - R) / π_sil - η ≤ β := by linarith
  exact ⟨hβ, by nlinarith⟩

/-! ### Group 2: Single-Head Softmax TV Perturbation (`fs-2vja` Thm. 1 & T2B Thm. 1 Part 4) -/

private lemma phiBranchF_le_opt {a b α x : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α < 1)
    (hx0 : 0 ≤ x) (hxα : x ≤ α) :
    phiBranchF a b α x ≤
      phiBranchF a b α (min α (max 0 ((Real.sqrt (a * ((1 - α) + α * b)) - ((1 - α) + α * b)) / (a - b)))) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set c0 := (1 - α) + α * b
  set d := a - b
  have hc0_pos : 0 < c0 := by dsimp only [c0]; nlinarith
  set u0 := Real.sqrt (a * c0)
  have hu0_pos : 0 < u0 := Real.sqrt_pos.mpr (mul_pos (by linarith) hc0_pos)
  have hu0_sq : u0 ^ 2 = a * c0 := Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le
  set x1 := min α (max 0 ((u0 - c0) / d))
  have hx1_0 : 0 ≤ x1 := le_min hα0.le (le_max_left _ _)
  have hrew : ∀ t : ℝ, 0 ≤ t → phiBranchF a b α t = (a + c0) / d - (c0 + d * t + a * c0 / (c0 + d * t)) / d := by
    intro t ht
    unfold phiBranchF
    change a * t / (c0 + d * t) - t = (a + c0) / d - (c0 + d * t + a * c0 / (c0 + d * t)) / d
    have hden : 0 < c0 + d * t := by nlinarith
    field_simp [hd_pos.ne', hden.ne']; ring
  rw [hrew x hx0, hrew x1 hx1_0]
  suffices hgoal : c0 + d * x1 + a * c0 / (c0 + d * x1) ≤ c0 + d * x + a * c0 / (c0 + d * x) by
    have := div_le_div_of_nonneg_right hgoal hd_pos.le; linarith
  set u := c0 + d * x
  set u1 := c0 + d * x1
  have hu_pos : 0 < u := by dsimp only [u]; nlinarith
  have hu1_pos : 0 < u1 := by dsimp only [u1]; nlinarith
  by_cases hlow : u0 ≤ c0
  · have hx1_eq : x1 = 0 := by
      dsimp only [x1]
      have hneg : (u0 - c0) / d ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hd_pos.le
      rw [max_eq_left hneg, min_eq_right hα0.le]
    have hu1_eq : u1 = c0 := by dsimp only [u1]; rw [hx1_eq]; ring
    have hu1_le_u : u1 ≤ u := by rw [hu1_eq]; dsimp only [u]; nlinarith
    have hK_le : a * c0 ≤ u1 * u := by
      rw [← hu0_sq]; nlinarith [hu1_eq, hu1_le_u, hlow]
    exact p8_u_plus_K_div_u_monotone (a * c0) u1 u (by positivity) hu1_pos hu1_le_u hK_le
  · have hlow' : c0 < u0 := lt_of_not_ge hlow
    by_cases hhigh : c0 + d * α ≤ u0
    · have hx1_eq : x1 = α := by
        dsimp only [x1]
        have hge : α ≤ (u0 - c0) / d := (le_div_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
      have hu1_eq : u1 = c0 + d * α := by dsimp only [u1]; rw [hx1_eq]
      have hu_le_u1 : u ≤ u1 := by rw [hu1_eq]; dsimp only [u]; nlinarith
      have hle_K : u * u1 ≤ a * c0 := by
        rw [← hu0_sq]; nlinarith [hu1_eq, hu_le_u1, hhigh]
      exact p8_u_plus_K_div_u_antitone (a * c0) u u1 hu_pos hu_le_u1 hle_K
    · have hhigh' : u0 < c0 + d * α := lt_of_not_ge hhigh
      have hx1_eq : x1 = (u0 - c0) / d := by
        dsimp only [x1]
        have hpos : 0 ≤ (u0 - c0) / d := div_nonneg (by linarith) hd_pos.le
        have hle : (u0 - c0) / d ≤ α := (div_le_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right hpos, min_eq_right hle]
      have hu1_eq : u1 = u0 := by
        dsimp only [u1]; rw [hx1_eq]; field_simp [hd_pos.ne']; ring
      rw [hu1_eq]
      have hmin_eq : u0 + a * c0 / u0 = 2 * u0 := by
        rw [← hu0_sq]; field_simp [hu0_pos.ne']; ring
      rw [hmin_eq]
      exact p8_amgm_opt (a * c0) u u0 (by positivity) hu_pos hu0_pos hu0_sq

private lemma phiBranchG_le_opt {a b α y : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α < 1)
    (hy0 : 0 ≤ y) (hyα : y ≤ α) :
    phiBranchG a b α y ≤
      phiBranchG a b α (min α (max 0 (((1 - α) + α * a - Real.sqrt (b * ((1 - α) + α * a))) / (a - b)))) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set c1 := (1 - α) + α * a
  set d := a - b
  have hc1_pos : 0 < c1 := by dsimp only [c1]; nlinarith
  have hc1_sub_pos : ∀ t : ℝ, t ≤ α → 0 < c1 - d * t := fun t ht => by
    dsimp only [c1, d]; nlinarith
  set v0 := Real.sqrt (b * c1)
  have hv0_pos : 0 < v0 := Real.sqrt_pos.mpr (mul_pos hb_pos hc1_pos)
  have hv0_sq : v0 ^ 2 = b * c1 := Real.sq_sqrt (mul_pos hb_pos hc1_pos).le
  set y2 := min α (max 0 ((c1 - v0) / d))
  have hy2_α : y2 ≤ α := min_le_left _ _
  have hrew : ∀ t : ℝ, t ≤ α → phiBranchG a b α t = (c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d := by
    intro t ht
    unfold phiBranchG
    change t * (1 - b / (c1 - d * t)) = (c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d
    have hden := hc1_sub_pos t ht
    have hmul : d * (c1 - d * t) ≠ 0 := mul_ne_zero hd_pos.ne' hden.ne'
    apply mul_right_cancel₀ hmul
    have hA : (b / (c1 - d * t)) * (c1 - d * t) = b := div_mul_cancel₀ _ hden.ne'
    have hB : (b * c1 / (c1 - d * t)) * (c1 - d * t) = b * c1 := div_mul_cancel₀ _ hden.ne'
    have hC : ((c1 + b) / d) * d = c1 + b := div_mul_cancel₀ _ hd_pos.ne'
    have hD : ((c1 - d * t + b * c1 / (c1 - d * t)) / d) * d = c1 - d * t + b * c1 / (c1 - d * t) :=
      div_mul_cancel₀ _ hd_pos.ne'
    have hL : t * (1 - b / (c1 - d * t)) * (d * (c1 - d * t)) = t * d * (c1 - d * t - b) := by
      have : t * (1 - b / (c1 - d * t)) * (d * (c1 - d * t)) =
          t * d * ((c1 - d * t) - (b / (c1 - d * t)) * (c1 - d * t)) := by ring
      rw [this, hA]
    have hR : ((c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d) * (d * (c1 - d * t)) =
        (c1 + b) * (c1 - d * t) - ((c1 - d * t) ^ 2 + b * c1) := by
      have h1 : ((c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d) * (d * (c1 - d * t)) =
          (((c1 + b) / d) * d) * (c1 - d * t) -
          (((c1 - d * t + b * c1 / (c1 - d * t)) / d) * d) * (c1 - d * t) := by ring
      rw [h1, hC, hD]
      have h2 : (c1 - d * t + b * c1 / (c1 - d * t)) * (c1 - d * t) =
          (c1 - d * t) ^ 2 + (b * c1 / (c1 - d * t)) * (c1 - d * t) := by ring
      rw [h2, hB]
    rw [hL, hR]; ring
  rw [hrew y hyα, hrew y2 hy2_α]
  suffices hgoal : c1 - d * y2 + b * c1 / (c1 - d * y2) ≤ c1 - d * y + b * c1 / (c1 - d * y) by
    have := div_le_div_of_nonneg_right hgoal hd_pos.le; linarith
  set v := c1 - d * y
  set v2 := c1 - d * y2
  have hv_pos : 0 < v := hc1_sub_pos y hyα
  have hv2_pos : 0 < v2 := hc1_sub_pos y2 hy2_α
  by_cases hlow : c1 ≤ v0
  · have hy2_eq : y2 = 0 := by
      dsimp only [y2]
      have hneg : (c1 - v0) / d ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hd_pos.le
      rw [max_eq_left hneg, min_eq_right hα0.le]
    have hv2_eq : v2 = c1 := by dsimp only [v2]; rw [hy2_eq]; ring
    have hv_le_v2 : v ≤ v2 := by rw [hv2_eq]; dsimp only [v]; nlinarith
    have hle_K : v * v2 ≤ b * c1 := by
      rw [← hv0_sq]; nlinarith [hv2_eq, hv_le_v2, hlow]
    exact p8_u_plus_K_div_u_antitone (b * c1) v v2 hv_pos hv_le_v2 hle_K
  · have hlow' : v0 < c1 := lt_of_not_ge hlow
    by_cases hhigh : v0 ≤ c1 - d * α
    · have hy2_eq : y2 = α := by
        dsimp only [y2]
        have hge : α ≤ (c1 - v0) / d := (le_div_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
      have hv2_eq : v2 = c1 - d * α := by dsimp only [v2]; rw [hy2_eq]
      have hv2_le_v : v2 ≤ v := by rw [hv2_eq]; dsimp only [v]; nlinarith
      have hK_le : b * c1 ≤ v2 * v := by
        rw [← hv0_sq]; nlinarith [hv2_eq, hv2_le_v, hhigh]
      exact p8_u_plus_K_div_u_monotone (b * c1) v2 v (by positivity) hv2_pos hv2_le_v hK_le
    · have hhigh' : c1 - d * α < v0 := lt_of_not_ge hhigh
      have hy2_eq : y2 = (c1 - v0) / d := by
        dsimp only [y2]
        have hpos : 0 ≤ (c1 - v0) / d := div_nonneg (by linarith) hd_pos.le
        have hle : (c1 - v0) / d ≤ α := (div_le_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right hpos, min_eq_right hle]
      have hv2_eq : v2 = v0 := by
        dsimp only [v2]; rw [hy2_eq]; field_simp [hd_pos.ne']; ring
      rw [hv2_eq]
      have hmin_eq : v0 + b * c1 / v0 = 2 * v0 := by
        rw [← hv0_sq]; field_simp [hv0_pos.ne']; ring
      rw [hmin_eq]
      exact p8_amgm_opt (b * c1) v v0 (by positivity) hv_pos hv0_pos hv0_sq

private lemma phiBranch_le_tanh {a b α t : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ht0 : 0 ≤ t) (htα : t ≤ α) :
    phiBranchF a b α t ≤ (a - 1) / (a + 1) ∧ phiBranchG a b α t ≤ (a - 1) / (a + 1) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  have h1a : 0 < a + 1 := by linarith
  have ha0 : a ≠ 0 := by linarith
  have h1a0 : a + 1 ≠ 0 := h1a.ne'
  constructor
  · -- f(t; α) ≤ f(t; 1) ≤ (a - 1)/(a + 1)
    have hc0_ge : b ≤ (1 - α) + α * b := by nlinarith
    have hden1 : 0 < b + (a - b) * t := by nlinarith
    have hden2 : 0 < (1 - α) + α * b + (a - b) * t := by linarith
    have hf_le1 : phiBranchF a b α t ≤ (a * t) / (b + (a - b) * t) - t := by
      unfold phiBranchF; dsimp only
      have hdiv := div_le_div_of_nonneg_left (mul_nonneg (by linarith : (0 : ℝ) ≤ a) ht0)
        hden1 (by linarith : b + (a - b) * t ≤ (1 - α) + α * b + (a - b) * t)
      linarith
    have hsq : (a - 1) / (a + 1) - ((a * t) / (b + (a - b) * t) - t) =
        (a - 1) * ((a + 1) * t - 1) ^ 2 / (a * (a + 1) * (b + (a - b) * t)) := by
      field_simp [h1a0, hden1.ne', ha0]
      have hid : a * ((a - 1) * (b + (a - b) * t) - (a + 1) * (a * t - t * (b + (a - b) * t))) -
          (a - 1) * ((a + 1) * t - 1) ^ 2 =
          (a * b - 1) * ((a - 1) + 2 * t - (a + 1) * t ^ 2) := by ring
      rw [hab] at hid; linarith
    have hnn : 0 ≤ (a - 1) * ((a + 1) * t - 1) ^ 2 / (a * (a + 1) * (b + (a - b) * t)) :=
      div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)
    linarith
  · -- g(t; α) ≤ g(t; 1) ≤ (a - 1)/(a + 1)
    have hc1_le : (1 - α) + α * a ≤ a := by nlinarith
    have hden1 : 0 < (1 - α) + α * a - (a - b) * t := by nlinarith
    have hden2 : 0 < a - (a - b) * t := by linarith
    have hg_le1 : phiBranchG a b α t ≤ t * (1 - b / (a - (a - b) * t)) := by
      unfold phiBranchG; dsimp only
      have hdiv : b / (a - (a - b) * t) ≤ b / ((1 - α) + α * a - (a - b) * t) :=
        div_le_div_of_nonneg_left hb_pos.le hden1 (by linarith)
      nlinarith
    have hsq : (a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t)) =
        (a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t)) := by
      have hmul : a * (a + 1) * (a - (a - b) * t) ≠ 0 := by positivity
      apply mul_right_cancel₀ hmul
      have hA : ((a - 1) / (a + 1)) * (a + 1) = a - 1 := div_mul_cancel₀ _ h1a0
      have hB : (b / (a - (a - b) * t)) * (a - (a - b) * t) = b := div_mul_cancel₀ _ hden2.ne'
      have hC : ((a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t))) *
          (a * (a + 1) * (a - (a - b) * t)) = (a - 1) * ((a + 1) * t - a) ^ 2 :=
        div_mul_cancel₀ _ hmul
      have hL : ((a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t))) *
          (a * (a + 1) * (a - (a - b) * t)) =
          a * ((a - 1) * (a - (a - b) * t) - (a + 1) * (t * (a - (a - b) * t - b))) := by
        have h1 : ((a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t))) *
            (a * (a + 1) * (a - (a - b) * t)) =
            (((a - 1) / (a + 1)) * (a + 1)) * (a * (a - (a - b) * t)) -
            a * (a + 1) * t * ((a - (a - b) * t) - (b / (a - (a - b) * t)) * (a - (a - b) * t)) := by ring
        rw [h1, hA, hB]; ring
      rw [hL, hC]
      have hid : a * ((a - 1) * (a - (a - b) * t) - (a + 1) * (t * (a - (a - b) * t - b))) -
          (a - 1) * ((a + 1) * t - a) ^ 2 =
          (a * b - 1) * (2 * a * t - (a + 1) * t ^ 2) := by ring
      rw [hab] at hid; linarith
    have hnn : 0 ≤ (a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t)) :=
      div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)
    linarith

private lemma phiEnvelope_of_nonpos {α Δ : ℝ} (h : α ≤ 0 ∨ Δ ≤ 0) :
    phiEnvelope α Δ = 0 := by
  unfold phiEnvelope; simp [h]

private lemma phiEnvelope_of_ge_one {α Δ : ℝ} (hα : 0 < α) (hΔ : 0 < Δ) (h1 : 1 ≤ α) :
    phiEnvelope α Δ = Real.tanh (Δ / 2) := by
  unfold phiEnvelope
  have hc1 : ¬(α ≤ 0 ∨ Δ ≤ 0) := by rintro (h | h) <;> linarith
  simp [hc1, h1]

private lemma phiEnvelope_of_interior {α Δ : ℝ} (hα : 0 < α) (hα1 : α < 1) (hΔ : 0 < Δ) :
    phiEnvelope α Δ =
      let a := Real.exp Δ
      let b := Real.exp (-Δ)
      let c0 := (1 - α) + α * b
      let c1 := (1 - α) + α * a
      let d := a - b
      let x1 := min α (max 0 ((Real.sqrt (a * c0) - c0) / d))
      let y2 := min α (max 0 ((c1 - Real.sqrt (b * c1)) / d))
      max (phiBranchF a b α x1) (phiBranchG a b α y2) := by
  unfold phiEnvelope
  have hc1 : ¬(α ≤ 0 ∨ Δ ≤ 0) := by rintro (h | h) <;> linarith
  have hc2 : ¬(1 ≤ α) := by linarith
  simp [hc1, hc2]

theorem phi_envelope_boundary_and_monotone (α₁ α₂ Δ : ℝ)
    (hα1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (hα2 : α₂ ≤ 1) (hΔ : 0 ≤ Δ) :
    phiEnvelope 0 Δ = 0 ∧
    phiEnvelope α₁ 0 = 0 ∧
    phiEnvelope 1 Δ = Real.tanh (Δ / 2) ∧
    phiEnvelope α₁ Δ ≤ phiEnvelope α₂ Δ := by
  have h0 : phiEnvelope 0 Δ = 0 := phiEnvelope_of_nonpos (Or.inl le_rfl)
  have hΔ0 : phiEnvelope α₁ 0 = 0 := phiEnvelope_of_nonpos (Or.inr le_rfl)
  have h1 : phiEnvelope 1 Δ = Real.tanh (Δ / 2) := by
    by_cases hΔz : Δ ≤ 0
    · have hEq : Δ = 0 := le_antisymm hΔz hΔ
      rw [hEq, phiEnvelope_of_nonpos (Or.inr le_rfl)]; simp [Real.tanh_eq_sinh_div_cosh]
    · exact phiEnvelope_of_ge_one (by norm_num) (not_le.mp hΔz) le_rfl
  refine ⟨h0, hΔ0, h1, ?_⟩
  by_cases hΔz : Δ ≤ 0
  · have hEq : Δ = 0 := le_antisymm hΔz hΔ
    subst hEq
    rw [phiEnvelope_of_nonpos (Or.inr le_rfl), phiEnvelope_of_nonpos (Or.inr le_rfl)]
  have hΔ_pos : 0 < Δ := not_le.mp hΔz
  have ha : 1 < Real.exp Δ := Real.one_lt_exp_iff.mpr hΔ_pos
  have hab : Real.exp Δ * Real.exp (-Δ) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have htanh_eq : Real.tanh (Δ / 2) = (Real.exp Δ - 1) / (Real.exp Δ + 1) := by
    rw [p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
  have hphi_nn : ∀ α : ℝ, 0 ≤ α → α ≤ 1 → 0 ≤ phiEnvelope α Δ := by
    intro α _ _
    by_cases hαz : α ≤ 0
    · rw [phiEnvelope_of_nonpos (Or.inl hαz)]
    · by_cases hαone : 1 ≤ α
      · rw [phiEnvelope_of_ge_one (not_le.mp hαz) hΔ_pos hαone, htanh_eq]
        exact div_nonneg (by linarith) (by linarith)
      · rw [phiEnvelope_of_interior (not_le.mp hαz) (not_le.mp hαone) hΔ_pos]; dsimp only
        have hF0 : phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α 0 = 0 := by
          unfold phiBranchF; simp
        have hle := phiBranchF_le_opt ha hab (not_le.mp hαz) (not_le.mp hαone) le_rfl (not_le.mp hαz).le
        rw [hF0] at hle
        exact hle.trans (le_max_left _ _)
  by_cases hα1z : α₁ ≤ 0
  · have hEq : α₁ = 0 := le_antisymm hα1z hα1
    rw [hEq, h0]; exact hphi_nn α₂ (hα1.trans h12) hα2
  have hα1_pos : 0 < α₁ := not_le.mp hα1z
  have hα2_pos : 0 < α₂ := lt_of_lt_of_le hα1_pos h12
  by_cases hα1_one : 1 ≤ α₁
  · have heq : α₁ = α₂ := le_antisymm h12 (hα2.trans hα1_one)
    rw [heq]
  have hα1_lt1 : α₁ < 1 := not_le.mp hα1_one
  by_cases hα2_one : 1 ≤ α₂
  · have heq2 : α₂ = 1 := le_antisymm hα2 hα2_one
    rw [heq2, h1, htanh_eq, phiEnvelope_of_interior hα1_pos hα1_lt1 hΔ_pos]; dsimp only
    exact max_le
      (phiBranch_le_tanh ha hab hα1_pos hα1_lt1.le (le_min hα1_pos.le (le_max_left _ _)) (min_le_left _ _)).1
      (phiBranch_le_tanh ha hab hα1_pos hα1_lt1.le (le_min hα1_pos.le (le_max_left _ _)) (min_le_left _ _)).2
  have hα2_lt1 : α₂ < 1 := not_le.mp hα2_one
  rw [phiEnvelope_of_interior hα1_pos hα1_lt1 hΔ_pos, phiEnvelope_of_interior hα2_pos hα2_lt1 hΔ_pos]
  dsimp only
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set x1 := min α₁ (max 0 ((Real.sqrt (a * ((1 - α₁) + α₁ * b)) - ((1 - α₁) + α₁ * b)) / (a - b)))
  set y1 := min α₁ (max 0 (((1 - α₁) + α₁ * a - Real.sqrt (b * ((1 - α₁) + α₁ * a))) / (a - b)))
  have hx1_0 : 0 ≤ x1 := le_min hα1_pos.le (le_max_left _ _)
  have hx1_1 : x1 ≤ α₁ := min_le_left _ _
  have hy1_0 : 0 ≤ y1 := le_min hα1_pos.le (le_max_left _ _)
  have hy1_1 : y1 ≤ α₁ := min_le_left _ _
  have hF_mono : phiBranchF a b α₁ x1 ≤ phiBranchF a b α₂ x1 := by
    unfold phiBranchF; dsimp only
    have hden2 : 0 < (1 - α₂) + α₂ * b + (a - b) * x1 := by
      have h1 : 0 < (1 - α₂) + α₂ * b := by nlinarith
      have h2 : 0 ≤ (a - b) * x1 := mul_nonneg hd_pos.le hx1_0
      linarith
    have hden_le : (1 - α₂) + α₂ * b + (a - b) * x1 ≤ (1 - α₁) + α₁ * b + (a - b) * x1 := by nlinarith
    have hdiv := div_le_div_of_nonneg_left (mul_nonneg (by linarith : (0 : ℝ) ≤ a) hx1_0) hden2 hden_le
    linarith
  have hG_mono : phiBranchG a b α₁ y1 ≤ phiBranchG a b α₂ y1 := by
    unfold phiBranchG; dsimp only
    have hden1 : 0 < (1 - α₁) + α₁ * a - (a - b) * y1 := by
      have h1 : (1 - α₁) + α₁ * b ≤ (1 - α₁) + α₁ * a - (a - b) * y1 := by nlinarith
      nlinarith
    have hden_le : (1 - α₁) + α₁ * a - (a - b) * y1 ≤ (1 - α₂) + α₂ * a - (a - b) * y1 := by nlinarith
    have hdiv := div_le_div_of_nonneg_left hb_pos.le hden1 hden_le
    nlinarith
  exact max_le
    ((hF_mono.trans (phiBranchF_le_opt ha hab hα2_pos hα2_lt1 hx1_0 (hx1_1.trans h12))).trans (le_max_left _ _))
    ((hG_mono.trans (phiBranchG_le_opt ha hab hα2_pos hα2_lt1 hy1_0 (hy1_1.trans h12))).trans (le_max_right _ _))

theorem softmax_subset_tv_le_phi_envelope {V : ℕ} [NeZero V]
    (S : Finset (Fin V)) (z Δz : Fin V → ℝ) (Δ : ℝ) (hΔ : 0 ≤ Δ)
    (hzero : ∀ j : Fin V, j ∉ S → Δz j = 0)
    (hbound : ∀ j : Fin V, j ∈ S → |Δz j| ≤ Δ) :
    p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) ≤
      phiEnvelope (∑ j ∈ S, p8Softmax z j) Δ := by
  set p := p8Softmax z
  set q := p8Softmax (fun j => z j + Δz j)
  set α := ∑ j ∈ S, p j
  have hZp_pos : 0 < ∑ i : Fin V, Real.exp (z i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp_pos : ∀ j : Fin V, 0 < p j := fun j => div_pos (Real.exp_pos _) hZp_pos
  have hp_sum : ∑ j : Fin V, p j = 1 := by
    dsimp only [p, p8Softmax]; rw [← p8_sum_div, div_self hZp_pos.ne']
  have hα_nn : 0 ≤ α := Finset.sum_nonneg fun j _ => (hp_pos j).le
  have hα_le1 : α ≤ 1 := by
    rw [← hp_sum]; exact Finset.sum_le_univ_sum_of_nonneg fun j => (hp_pos j).le
  by_cases hΔ0 : Δ = 0
  · subst hΔ0
    have hΔz0 : ∀ j : Fin V, Δz j = 0 := by
      intro j
      by_cases hj : j ∈ S
      · exact abs_nonpos_iff.mp (hbound j hj)
      · exact hzero j hj
    have hqp : q = p := by
      dsimp only [q, p]; congr 1; ext j; rw [hΔz0 j, add_zero]
    rw [hqp]
    have htv0 : p8TVDist p p = 0 := by simp [p8TVDist]
    rw [htv0, phiEnvelope_of_nonpos (Or.inr le_rfl)]
  have hΔ_pos : 0 < Δ := lt_of_le_of_ne hΔ (Ne.symm hΔ0)
  by_cases hS_empty : S = ∅
  · subst hS_empty
    have hΔz0 : ∀ j : Fin V, Δz j = 0 := fun j => hzero j (Finset.notMem_empty j)
    have hqp : q = p := by
      dsimp only [q, p]; congr 1; ext j; rw [hΔz0 j, add_zero]
    rw [hqp]
    have htv0 : p8TVDist p p = 0 := by simp [p8TVDist]
    have hα0 : α = 0 := by simp [α]
    rw [htv0, hα0, phiEnvelope_of_nonpos (Or.inl le_rfl)]
  have hS_ne : S.Nonempty := Finset.nonempty_iff_ne_empty.mpr hS_empty
  have hα_pos : 0 < α := Finset.sum_pos (fun j _ => hp_pos j) hS_ne
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  set d := a - b
  have ha : 1 < a := Real.one_lt_exp_iff.mpr hΔ_pos
  have hab : a * b = 1 := by dsimp only [a, b]; rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < d := by dsimp only [d]; linarith
  -- Express q j = p j * c j / Z' where c j = exp (Δz j) ∈ [b, a] for j ∈ S, c j = 1 for j ∉ S
  set c : Fin V → ℝ := fun j => Real.exp (Δz j)
  set Z' := ∑ j : Fin V, p j * c j
  have hc_pos : ∀ j, 0 < c j := fun j => Real.exp_pos _
  have hc_bounds : ∀ j ∈ S, b ≤ c j ∧ c j ≤ a := fun j hj =>
    ⟨Real.exp_le_exp.mpr (abs_le.mp (hbound j hj)).1,
     Real.exp_le_exp.mpr (abs_le.mp (hbound j hj)).2⟩
  have hc_out : ∀ j, j ∉ S → c j = 1 := fun j hj => by
    dsimp only [c]; rw [hzero j hj, Real.exp_zero]
  have hZ'_pos : 0 < Z' := Finset.sum_pos (fun j _ => mul_pos (hp_pos j) (hc_pos j)) Finset.univ_nonempty
  have hq_eq : ∀ j : Fin V, q j = p j * c j / Z' := by
    intro j
    have hrel : ∀ i : Fin V, Real.exp (z i + Δz i) = (∑ k : Fin V, Real.exp (z k)) * (p i * c i) := by
      intro i; dsimp only [p, p8Softmax, c]; rw [Real.exp_add]; field_simp [hZp_pos.ne']
    dsimp only [q, p8Softmax]
    rw [hrel j]
    have hsum : ∑ i : Fin V, Real.exp (z i + Δz i) = (∑ k : Fin V, Real.exp (z k)) * Z' := by
      dsimp only [Z']; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => hrel i
    rw [hsum]; field_simp [hZp_pos.ne', hZ'_pos.ne']
  -- Step 1: Jensen split of each j ∈ S into binary mass at {a, b}
  set wp : Fin V → ℝ := fun j => p j * (c j - b) / d
  set wm : Fin V → ℝ := fun j => p j * (a - c j) / d
  set αp := ∑ j ∈ S, wp j
  set αm := ∑ j ∈ S, wm j
  have hwp_nn : ∀ j ∈ S, 0 ≤ wp j := fun j hj =>
    div_nonneg (mul_nonneg (hp_pos j).le (sub_nonneg.mpr (hc_bounds j hj).1)) hd_pos.le
  have hwm_nn : ∀ j ∈ S, 0 ≤ wm j := fun j hj =>
    div_nonneg (mul_nonneg (hp_pos j).le (sub_nonneg.mpr (hc_bounds j hj).2)) hd_pos.le
  have hαp_nn : 0 ≤ αp := Finset.sum_nonneg hwp_nn
  have hαm_nn : 0 ≤ αm := Finset.sum_nonneg hwm_nn
  have hab_ne : a - b ≠ 0 := hd_pos.ne'
  have hα_sum : αp + αm = α := by
    dsimp only [αp, αm, α, wp, wm]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [d]; field_simp [hab_ne]; ring
  have hαp_le : αp ≤ α := by linarith
  have hαm_le : αm ≤ α := by linarith
  have hZ'_split : Z' = (1 - α) + a * αp + b * αm := by
    have hsplit_univ := Finset.sum_add_sum_compl S (fun j => p j * c j)
    have hout : ∑ j ∈ Sᶜ, p j * c j = 1 - α := by
      have h1 : ∑ j ∈ Sᶜ, p j * c j = ∑ j ∈ Sᶜ, p j :=
        Finset.sum_congr rfl fun j hj => by rw [hc_out j (Finset.mem_compl.mp hj), mul_one]
      rw [h1]
      have h2 := Finset.sum_add_sum_compl S p
      linarith
    have hin : ∑ j ∈ S, p j * c j = a * αp + b * αm := by
      dsimp only [αp, αm, wp, wm]
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      dsimp only [d]; field_simp [hab_ne]; ring
    dsimp only [Z']; linarith
  have hZ'_ge_b : b ≤ Z' := by rw [hZ'_split]; nlinarith
  have hZ'_le_a : Z' ≤ a := by rw [hZ'_split]; nlinarith
  -- Step 2: Pointwise triangle inequality yields TV ≤ 2-point TV
  have htv_le_2pt : p8TVDist q p ≤
      (1 / 2 : ℝ) * (αp * |a / Z' - 1| + αm * |b / Z' - 1| + (1 - α) * |1 / Z' - 1|) := by
    unfold p8TVDist
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [← Finset.sum_add_sum_compl S (fun j => |q j - p j|)]
    have hS_le : ∑ j ∈ S, |q j - p j| ≤ αp * |a / Z' - 1| + αm * |b / Z' - 1| := by
      dsimp only [αp, αm]
      rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j hj => ?_
      have hlin : q j - p j = wp j * (a / Z' - 1) + wm j * (b / Z' - 1) := by
        rw [hq_eq j]; dsimp only [wp, wm, d]; field_simp [hab_ne, hZ'_pos.ne']; ring
      rw [hlin]
      calc |wp j * (a / Z' - 1) + wm j * (b / Z' - 1)|
          ≤ |wp j * (a / Z' - 1)| + |wm j * (b / Z' - 1)| := abs_add_le _ _
        _ = wp j * |a / Z' - 1| + wm j * |b / Z' - 1| := by
            rw [abs_mul, abs_mul, abs_of_nonneg (hwp_nn j hj), abs_of_nonneg (hwm_nn j hj)]
    have hSc_eq : ∑ j ∈ Sᶜ, |q j - p j| = (1 - α) * |1 / Z' - 1| := by
      have hpt : ∀ j ∈ Sᶜ, |q j - p j| = p j * |1 / Z' - 1| := fun j hj => by
        rw [hq_eq j, hc_out j (Finset.mem_compl.mp hj), mul_one]
        have h1 : p j / Z' - p j = p j * (1 / Z' - 1) := by ring
        rw [h1, abs_mul, abs_of_nonneg (hp_pos j).le]
      rw [Finset.sum_congr rfl hpt, ← Finset.sum_mul]
      have h2 := Finset.sum_add_sum_compl S p
      have hSc_sum : ∑ j ∈ Sᶜ, p j = 1 - α := by linarith
      rw [hSc_sum]
    linarith
  -- Step 3: Exact sign-regime evaluation reduces 2-point TV to phiBranchF or phiBranchG
  have h2pt_le_max :
      (1 / 2 : ℝ) * (αp * |a / Z' - 1| + αm * |b / Z' - 1| + (1 - α) * |1 / Z' - 1|) ≤
        max (phiBranchF a b α αp) (phiBranchG a b α αm) := by
    have haZ : 0 ≤ a / Z' - 1 := by rw [sub_nonneg, one_le_div hZ'_pos]; exact hZ'_le_a
    have hbZ : b / Z' - 1 ≤ 0 := by rw [sub_nonpos, div_le_one hZ'_pos]; exact hZ'_ge_b
    rw [abs_of_nonneg haZ, abs_of_nonpos hbZ]
    by_cases hZ1 : 1 ≤ Z'
    · have h1Z : 1 / Z' - 1 ≤ 0 := by rw [sub_nonpos, div_le_one hZ'_pos]; exact hZ1
      rw [abs_of_nonpos h1Z]
      have hZ_c0 : Z' = (1 - α) + α * b + (a - b) * αp := by
        rw [hZ'_split]; nlinarith [hα_sum]
      have heq : (1 / 2 : ℝ) * (αp * (a / Z' - 1) + αm * -(b / Z' - 1) + (1 - α) * -(1 / Z' - 1)) =
          phiBranchF a b α αp := by
        unfold phiBranchF; dsimp only
        rw [← hZ_c0]
        have hsum_Z : αp * a + αm * b + (1 - α) = Z' := by linarith [hZ'_split]
        have hZmul : αp * Z' + αm * Z' = α * Z' := by rw [← add_mul, hα_sum]
        field_simp [hZ'_pos.ne']
        linarith [hsum_Z, hZmul]
      rw [heq]; exact le_max_left _ _
    · have hZ1' : Z' ≤ 1 := le_of_not_ge hZ1
      have h1Z : 0 ≤ 1 / Z' - 1 := by rw [sub_nonneg, one_le_div hZ'_pos]; exact hZ1'
      rw [abs_of_nonneg h1Z]
      have hZ_c1 : Z' = (1 - α) + α * a - (a - b) * αm := by
        rw [hZ'_split]; nlinarith [hα_sum]
      have heq : (1 / 2 : ℝ) * (αp * (a / Z' - 1) + αm * -(b / Z' - 1) + (1 - α) * (1 / Z' - 1)) =
          phiBranchG a b α αm := by
        unfold phiBranchG; dsimp only
        rw [← hZ_c1]
        have hsum_Z : αp * a + αm * b + (1 - α) = Z' := by linarith [hZ'_split]
        have hZmul : αp * Z' + αm * Z' = α * Z' := by rw [← add_mul, hα_sum]
        field_simp [hZ'_pos.ne']
        linarith [hsum_Z, hZmul]
      rw [heq]; exact le_max_right _ _
  -- Step 4: Bound max(f(αp), g(αm)) by phiEnvelope α Δ
  have hmax_le_phi : max (phiBranchF a b α αp) (phiBranchG a b α αm) ≤ phiEnvelope α Δ := by
    by_cases hαone : 1 ≤ α
    · rw [phiEnvelope_of_ge_one hα_pos hΔ_pos hαone]
      have htanh : Real.tanh (Δ / 2) = (a - 1) / (a + 1) := by
        rw [p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
      rw [htanh]
      exact max_le
        (phiBranch_le_tanh ha hab hα_pos hα_le1 hαp_nn hαp_le).1
        (phiBranch_le_tanh ha hab hα_pos hα_le1 hαm_nn hαm_le).2
    · have hα_lt1 : α < 1 := not_le.mp hαone
      rw [phiEnvelope_of_interior hα_pos hα_lt1 hΔ_pos]; dsimp only
      exact max_le
        ((phiBranchF_le_opt ha hab hα_pos hα_lt1 hαp_nn hαp_le).trans (le_max_left _ _))
        ((phiBranchG_le_opt ha hab hα_pos hα_lt1 hαm_nn hαm_le).trans (le_max_right _ _))
  exact (htv_le_2pt.trans h2pt_le_max).trans hmax_le_phi

theorem single_head_softmax_tv_perturbation {V : ℕ} [NeZero V]
    (P_miss P_kept : Finset (Fin V)) (hdisj : Disjoint P_miss P_kept)
    (z₀ z₁ : Fin V → ℝ) (εA Δ_miss δ_kept : ℝ)
    (hε1 : εA ≤ 1) (hΔ : 0 ≤ Δ_miss) (hδ : 0 ≤ δ_kept)
    (hmass : ∑ j ∈ P_miss, p8Softmax z₀ j ≤ εA)
    (hfixed : ∀ j : Fin V, j ∉ P_miss → j ∉ P_kept → z₁ j = z₀ j)
    (hmiss : ∀ j : Fin V, j ∈ P_miss → |z₁ j - z₀ j| ≤ Δ_miss)
    (hkept : ∀ j : Fin V, j ∈ P_kept → |z₁ j - z₀ j| ≤ δ_kept) :
    p8TVDist (p8Softmax z₁) (p8Softmax z₀) ≤
      phiEnvelope εA Δ_miss + Real.tanh (δ_kept / 2) := by
  classical
  -- Reversed intermediate logit vector: shift P_miss first, then P_kept!
  set zhat : Fin V → ℝ := fun j => if j ∈ P_miss then z₁ j else z₀ j
  have htri : p8TVDist (p8Softmax z₁) (p8Softmax z₀) ≤
      p8TVDist (p8Softmax z₁) (p8Softmax zhat) + p8TVDist (p8Softmax zhat) (p8Softmax z₀) := by
    unfold p8TVDist
    rw [← mul_add, ← Finset.sum_add_distrib]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) (by norm_num)
    exact abs_sub_le (p8Softmax z₁ j) (p8Softmax zhat j) (p8Softmax z₀ j)
  -- Leg 1: z₀ -> zhat (only P_miss shifts)
  have hleg1 : p8TVDist (p8Softmax zhat) (p8Softmax z₀) ≤ phiEnvelope εA Δ_miss := by
    have heq : zhat = fun j => z₀ j + (zhat j - z₀ j) := by ext j; ring
    rw [heq]
    have h1 := softmax_subset_tv_le_phi_envelope P_miss z₀ (fun j => zhat j - z₀ j) Δ_miss hΔ
      (fun j hj => by dsimp only [zhat]; simp only [hj, ↓reduceIte, sub_self])
      (fun j hj => by dsimp only [zhat]; simp only [hj, ↓reduceIte]; exact hmiss j hj)
    have hZp_pos : 0 < ∑ i : Fin V, Real.exp (z₀ i) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hmass_nn : 0 ≤ ∑ j ∈ P_miss, p8Softmax z₀ j :=
      Finset.sum_nonneg fun j _ => div_nonneg (Real.exp_pos _).le hZp_pos.le
    have hmono := (phi_envelope_boundary_and_monotone (∑ j ∈ P_miss, p8Softmax z₀ j) εA Δ_miss
      hmass_nn hmass hε1 hΔ).2.2.2
    exact h1.trans hmono
  -- Leg 2: zhat -> z₁ (only P_kept shifts)
  have hleg2 : p8TVDist (p8Softmax z₁) (p8Softmax zhat) ≤ Real.tanh (δ_kept / 2) := by
    have heq : z₁ = fun j => zhat j + (z₁ j - zhat j) := by ext j; ring
    rw [heq]
    have h2 := softmax_subset_tv_le_phi_envelope P_kept zhat (fun j => z₁ j - zhat j) δ_kept hδ
      (fun j hj => by
        dsimp only [zhat]
        by_cases hjm : j ∈ P_miss
        · simp only [hjm, ↓reduceIte, sub_self]
        · simp only [hjm, ↓reduceIte, hfixed j hjm hj, sub_self])
      (fun j hj => by
        have hjm : j ∉ P_miss := Finset.disjoint_right.mp hdisj hj
        dsimp only [zhat]; simp only [hjm, ↓reduceIte]; exact hkept j hj)
    have hZh_pos : 0 < ∑ i : Fin V, Real.exp (zhat i) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hkn : 0 ≤ ∑ j ∈ P_kept, p8Softmax zhat j :=
      Finset.sum_nonneg fun j _ => div_nonneg (Real.exp_pos _).le hZh_pos.le
    have hk1 : ∑ j ∈ P_kept, p8Softmax zhat j ≤ 1 := by
      have htot : ∑ j : Fin V, p8Softmax zhat j = 1 := by
        unfold p8Softmax; rw [← p8_sum_div, div_self hZh_pos.ne']
      rw [← htot]
      exact Finset.sum_le_univ_sum_of_nonneg fun j => div_nonneg (Real.exp_pos _).le hZh_pos.le
    have hmono := phi_envelope_boundary_and_monotone (∑ j ∈ P_kept, p8Softmax zhat j) 1 δ_kept
      hkn hk1 le_rfl hδ
    rw [hmono.2.2.1] at hmono
    exact h2.trans hmono.2.2.2
  linarith

theorem gated_attention_output_perturbation_bound {V d : ℕ}
    (S_vis : Finset (Fin V)) (p₁ p₂ : Fin V → ℝ)
    (v₁ v₂ : Fin V → Fin d → ℝ) (g : Fin d → ℝ)
    (g_tilde M_V Δ_V : ℝ)
    (hp2_nn : ∀ j : Fin V, 0 ≤ p₂ j)
    (hg : ∀ c : Fin d, |g c| ≤ g_tilde) (hg_nn : 0 ≤ g_tilde)
    (hM : ∀ j : Fin V, p8Norm (v₁ j) ≤ M_V)
    (hΔ : ∀ j ∈ S_vis, p8Norm (fun c => v₂ j c - v₁ j c) ≤ Δ_V)
    (hfix : ∀ j : Fin V, j ∉ S_vis → v₂ j = v₁ j) :
    p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤
      g_tilde * ((∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁) := by
  set diff : Fin d → ℝ := fun c => (∑ j : Fin V, p₂ j * v₂ j c) - (∑ j : Fin V, p₁ j * v₁ j c)
  have hg_scale : p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) -
      g c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤ g_tilde * p8Norm diff := by
    have hsq : ∑ c : Fin d, (g c * (∑ j : Fin V, p₂ j * v₂ j c) -
        g c * (∑ j : Fin V, p₁ j * v₁ j c)) ^ 2 ≤ (g_tilde * p8Norm diff) ^ 2 := by
      rw [mul_pow, p8Norm_sq, Finset.mul_sum]
      refine Finset.sum_le_sum fun c _ => ?_
      have hfac : g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c) =
          g c * diff c := by dsimp only [diff]; ring
      rw [hfac, mul_pow]
      have hg2 : (g c) ^ 2 ≤ g_tilde ^ 2 := by
        rw [← sq_abs (g c)]; exact pow_le_pow_left₀ (abs_nonneg _) (hg c) 2
      exact mul_le_mul_of_nonneg_right hg2 (sq_nonneg _)
    calc p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c))
        ≤ Real.sqrt ((g_tilde * p8Norm diff) ^ 2) := Real.sqrt_le_sqrt hsq
      _ = g_tilde * p8Norm diff := Real.sqrt_sq (mul_nonneg hg_nn (p8Norm_nonneg diff))
  have hdiff_split : diff = fun c =>
      (∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) + (∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c) := by
    ext c; dsimp only [diff]
    have hsub : (∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) =
        ∑ j : Fin V, p₂ j * (v₂ j c - v₁ j c) := by
      refine Finset.sum_subset (Finset.subset_univ S_vis) fun j _ hj => ?_
      rw [hfix j hj, sub_self, mul_zero]
    rw [hsub, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hterm1 : p8Norm (fun c => ∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) ≤
      (∑ j ∈ S_vis, p₂ j) * Δ_V := by
    calc p8Norm (fun c => ∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c))
        ≤ ∑ j ∈ S_vis, p8Norm (fun c => p₂ j * (v₂ j c - v₁ j c)) := p8Norm_sum_le S_vis _
      _ = ∑ j ∈ S_vis, p₂ j * p8Norm (fun c => v₂ j c - v₁ j c) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [p8Norm_smul, abs_of_nonneg (hp2_nn j)]
      _ ≤ ∑ j ∈ S_vis, p₂ j * Δ_V :=
          Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hΔ j hj) (hp2_nn j)
      _ = (∑ j ∈ S_vis, p₂ j) * Δ_V := (Finset.sum_mul _ _ _).symm
  have hterm2 : p8Norm (fun c => ∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c) ≤
      2 * M_V * p8TVDist p₂ p₁ := by
    calc p8Norm (fun c => ∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c)
        ≤ ∑ j : Fin V, p8Norm (fun c => (p₂ j - p₁ j) * v₁ j c) := p8Norm_sum_le Finset.univ _
      _ = ∑ j : Fin V, |p₂ j - p₁ j| * p8Norm (v₁ j) :=
          Finset.sum_congr rfl fun j _ => p8Norm_smul _ _
      _ ≤ ∑ j : Fin V, |p₂ j - p₁ j| * M_V :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hM j) (abs_nonneg _)
      _ = (∑ j : Fin V, |p₂ j - p₁ j|) * M_V := (Finset.sum_mul _ _ _).symm
      _ = 2 * M_V * p8TVDist p₂ p₁ := by unfold p8TVDist; ring
  have hdiff_le : p8Norm diff ≤ (∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁ := by
    rw [hdiff_split]
    exact (p8Norm_add_le _ _).trans (add_le_add hterm1 hterm2)
  exact hg_scale.trans (mul_le_mul_of_nonneg_left hdiff_le hg_nn)

/-! ### Group 3: Exact Split-Conformal Risk Control `+B/(n+1)` Under Arbitrary Ties -/

theorem split_crc_finite_sample_exchangeable_bound (n : ℕ)
    (s l : Fin (n + 1) → ℝ) (α B : ℝ)
    (hl0 : ∀ i : Fin (n + 1), 0 ≤ l i)
    (hlB : ∀ i : Fin (n + 1), l i ≤ B)
    (hα : 0 ≤ α) :
    (∑ k : Fin (n + 1),
      crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)) /
      ((n + 1 : ℕ) : ℝ) ≤ α := by
  classical
  have hm_pos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  rw [div_le_iff₀ hm_pos]
  set rhs := ((n + 1 : ℕ) : ℝ) * α
  -- Case 1: Total loss across all n+1 points is already ≤ (n+1)α
  by_cases htot : ∑ i : Fin (n + 1), l i ≤ rhs
  · have hle : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) ≤ l k := by
      intro k
      cases crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact le_rfl
      | negInf => exact hl0 k
      | finite u =>
        unfold crcEvalStrictLt; dsimp only
        split_ifs
        · exact le_rfl
        · exact hl0 k
    exact (Finset.sum_le_sum fun k _ => hle k).trans (by linarith)
  -- Case 2: Total loss > (n+1)α, so no leave-one-out calibration ever outputs posInf!
  have htot' : rhs < ∑ i : Fin (n + 1), l i := lt_of_not_ge htot
  -- Define symmetric oracle feasible set S_full = {u ∈ image(s) : ∑_{i, s i < u} l i ≤ rhs}
  set S_full := (Finset.univ.image s).filter (fun u =>
    ∑ i ∈ Finset.univ.filter (fun j => s j < u), l i ≤ rhs)
  -- Every finite threshold u returned by crcCalibrateLeftCont(erase k) belongs to S_full!
  have hmem_full : ∀ (k : Fin (n + 1)) (u : ℝ),
      crcCalibrateLeftCont (Finset.univ.erase k) s l α B = CRCLambda.finite u → u ∈ S_full := by
    intro k u hcal
    unfold crcCalibrateLeftCont at hcal
    dsimp only at hcal
    have hnot_pos : ¬((∑ i ∈ Finset.univ.erase k, l i) + B ≤ ((n + 1 : ℕ) : ℝ) * α) := by
      have hsum_split : (∑ i ∈ Finset.univ.erase k, l i) + l k = ∑ i : Fin (n + 1), l i :=
        Finset.sum_erase_add Finset.univ l (Finset.mem_univ k)
      dsimp only [rhs] at htot'
      linarith [hlB k]
    split_ifs at hcal with hfk
    · have hu_eq : _ = u := CRCLambda.finite.inj hcal
      have hu_mem := hu_eq ▸ Finset.max'_mem _ hfk
      have hu_filt := Finset.mem_filter.mp hu_mem
      have hu_img : u ∈ Finset.univ.image s :=
        Finset.image_subset_image (Finset.erase_subset k Finset.univ) hu_filt.1
      refine Finset.mem_filter.mpr ⟨hu_img, ?_⟩
      -- Bound ∑_{s j < u} l j ≤ (∑_{j ≠ k, s j < u} l j) + B ≤ rhs
      have hsum_le : ∑ i ∈ Finset.univ.filter (fun j => s j < u), l i ≤
          (∑ i ∈ (Finset.univ.erase k).filter (fun j => s j < u), l i) + B := by
        have hfilt_eq : (Finset.univ.erase k).filter (fun j => s j < u) =
            (Finset.univ.filter (fun j => s j < u)).erase k := by
          ext j; simp [and_comm]
        rw [hfilt_eq]
        by_cases hku : s k < u
        · have hk_mem : k ∈ Finset.univ.filter (fun j => s j < u) :=
            Finset.mem_filter.mpr ⟨Finset.mem_univ k, hku⟩
          have hadd := Finset.sum_erase_add (Finset.univ.filter (fun j => s j < u)) l hk_mem
          linarith [hlB k]
        · have hk_nmem : k ∉ Finset.univ.filter (fun j => s j < u) := by
            simp [hku]
          rw [Finset.erase_eq_of_notMem hk_nmem]
          linarith [hl0 k, hlB k]
      exact hsum_le.trans hu_filt.2
  have hnot_posInf : ∀ k : Fin (n + 1),
      crcCalibrateLeftCont (Finset.univ.erase k) s l α B ≠ CRCLambda.posInf := by
    intro k hcal
    unfold crcCalibrateLeftCont at hcal
    dsimp only at hcal
    have hnot_pos : ¬((∑ i ∈ Finset.univ.erase k, l i) + B ≤ ((n + 1 : ℕ) : ℝ) * α) := by
      have hsum_split := Finset.sum_erase_add Finset.univ l (Finset.mem_univ k)
      dsimp only [rhs] at htot'
      linarith [hlB k]
    split_ifs at hcal
  by_cases hSf : S_full.Nonempty
  · set u_max := S_full.max' hSf
    have hu_max_bound : ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i ≤ rhs :=
      (Finset.mem_filter.mp (Finset.max'_mem S_full hSf)).2
    have hpoint : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) ≤
          if s k < u_max then l k else 0 := by
      intro k
      cases hcal : crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact absurd hcal (hnot_posInf k)
      | negInf =>
        unfold crcEvalStrictLt; dsimp only
        split_ifs
        · exact hl0 k
        · exact le_rfl
      | finite u =>
        have hu_le : u ≤ u_max := Finset.le_max' S_full u (hmem_full k u hcal)
        unfold crcEvalStrictLt; dsimp only
        split_ifs with h1 h2
        · exact le_rfl
        · exact absurd (lt_of_lt_of_le h1 hu_le) h2
        · exact hl0 k
        · exact le_rfl
    have hsum_ite : (∑ k : Fin (n + 1), if s k < u_max then l k else 0) =
        ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i := by
      rw [Finset.sum_filter]
    calc ∑ k : Fin (n + 1),
          crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)
        ≤ ∑ k : Fin (n + 1), (if s k < u_max then l k else 0) :=
          Finset.sum_le_sum fun k _ => hpoint k
      _ = ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i := hsum_ite
      _ ≤ rhs := hu_max_bound
      _ = α * ((n + 1 : ℕ) : ℝ) := by dsimp only [rhs]; ring
  · -- S_full empty => every calibration returns negInf => total loss = 0 ≤ rhs
    have hzero_all : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) = 0 := by
      intro k
      cases hcal : crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact absurd hcal (hnot_posInf k)
      | negInf => rfl
      | finite u => exact absurd ⟨u, hmem_full k u hcal⟩ hSf
    simp_rw [hzero_all, Finset.sum_const_zero]
    exact mul_nonneg hα hm_pos.le

theorem split_crc_negative_controls_violate :
    (1 / 4 : ℝ) <
      (∑ k : Fin 2,
        crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) k) ((![0, 1] : Fin 2 → ℝ) k)
          (crcCalibrateLeftCont (Finset.univ.erase k) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0)) / 2 ∧
    (1 / 2 : ℝ) <
      (∑ k : Fin 2,
        crcEvalNonStrictLe ((![0, 0] : Fin 2 → ℝ) k) ((![1, 1] : Fin 2 → ℝ) k)
          (crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1)) / 2 := by
  classical
  constructor
  · -- At k = 1, cal = {0}, l 0 = 0, so (∑_{i ∈ {0}} l i) + 0 = 0 ≤ 2 * (1/4) = 1/2 => posInf!
    -- Thus test loss at k = 1 is l 1 = 1, giving average risk ≥ 1/2 > 1/4!
    have h1_cal : crcCalibrateLeftCont (Finset.univ.erase (1 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0 =
        CRCLambda.posInf := by
      unfold crcCalibrateLeftCont
      have herase : (Finset.univ.erase (1 : Fin 2)) = {0} := by decide
      rw [herase]
      simp only [Finset.sum_singleton, Matrix.cons_val_zero, add_zero]
      split_ifs with h
      · rfl
      · norm_num at h
      · norm_num at h
    have h0_nn : 0 ≤ crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) 0) ((![0, 1] : Fin 2 → ℝ) 0)
        (crcCalibrateLeftCont (Finset.univ.erase (0 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0) := by
      cases crcCalibrateLeftCont (Finset.univ.erase (0 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0 with
      | posInf => norm_num [crcEvalStrictLt]
      | negInf => norm_num [crcEvalStrictLt]
      | finite u => unfold crcEvalStrictLt; dsimp only; split_ifs <;> norm_num
    have h1_val : crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) 1) ((![0, 1] : Fin 2 → ℝ) 1)
        CRCLambda.posInf = 1 := rfl
    rw [Fin.sum_univ_two, h1_cal, h1_val]
    linarith [h0_nn]
  · -- Negative control 1 (right-continuous sup under non-strict ≤ with tied scores):
    -- For both k = 0 (cal = {1}) and k = 1 (cal = {0}), sum(cal) + B = 1 + 1 = 2 > 2*(1/2) = 1,
    -- B = 1 ≤ 1, and u = 0 is the unique violating calibration score, so
    -- crcCalibrateRightContSup returns CRCLambda.finite 0; then non-strict 0 ≤ 0 triggers loss 1!
    have hcal_rc : ∀ k : Fin 2,
        crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1 =
          CRCLambda.finite 0 := by
      intro k
      unfold crcCalibrateRightContSup
      have hcard1 : ∃ j : Fin 2, Finset.univ.erase k = {j} := by
        fin_cases k
        · exact ⟨1, by decide⟩
        · exact ⟨0, by decide⟩
      rcases hcard1 with ⟨j, hj⟩
      rw [hj]
      have hlj : (![1, 1] : Fin 2 → ℝ) j = 1 := by fin_cases j <;> rfl
      have hsj : (![0, 0] : Fin 2 → ℝ) j = 0 := by fin_cases j <;> rfl
      dsimp only
      have hsum_eq : (∑ i ∈ ({j} : Finset (Fin 2)), (![1, 1] : Fin 2 → ℝ) i) = 1 := by
        rw [Finset.sum_singleton, hlj]
      have hnot1 : ¬((∑ i ∈ ({j} : Finset (Fin 2)), (![1, 1] : Fin 2 → ℝ) i) + 1 ≤
          ((2 : ℕ) : ℝ) * (1 / 2 : ℝ)) := by
        rw [hsum_eq]; norm_num
      have hnot2 : ¬(((2 : ℕ) : ℝ) * (1 / 2 : ℝ) < 1) := by norm_num
      have hviol : (({j} : Finset (Fin 2)).image (![0, 0] : Fin 2 → ℝ)).filter (fun u =>
          ((2 : ℕ) : ℝ) * (1 / 2 : ℝ) <
            (∑ i ∈ ({j} : Finset (Fin 2)).filter (fun j' => (![0, 0] : Fin 2 → ℝ) j' ≤ u),
              (![1, 1] : Fin 2 → ℝ) i) + 1) = {0} := by
        rw [Finset.image_singleton, hsj]
        ext u
        simp only [Finset.mem_filter, Finset.mem_singleton]
        constructor
        · exact fun h => h.1
        · intro hu; subst hu
          refine ⟨rfl, ?_⟩
          have hf : ({j} : Finset (Fin 2)).filter (fun j' => (![0, 0] : Fin 2 → ℝ) j' ≤ 0) = {j} := by
            ext x; simp only [Finset.mem_filter, Finset.mem_singleton]
            exact ⟨fun h => h.1, fun hx => ⟨hx, by rw [hx, hsj]⟩⟩
          rw [hf, hsum_eq]; norm_num
      simp only [hnot1, hnot2, ↓reduceIte, hviol, Finset.singleton_nonempty, ↓reduceDIte,
        Finset.min'_singleton]
    rw [Fin.sum_univ_two, hcal_rc 0, hcal_rc 1]
    simp [crcEvalNonStrictLe]
    norm_num

/-! ### Group 4: Async ANE Overlap Latency Roofline & Spatial Conservation Lemmas -/

theorem async_ane_overlap_roofline (T_ipc T_gpu T_ane T_cpu η_bw γ_ane M : ℝ) :
    asyncANELatency T_ipc T_gpu T_ane T_cpu 0 M =
      T_ipc + max T_gpu (M * T_ane) + T_cpu ∧
    (γ_ane * T_ane ≤ (1 + η_bw) * T_gpu →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane =
        T_ipc + (1 + η_bw) * T_gpu + T_cpu) ∧
    (T_ipc + T_cpu + η_bw * T_gpu < T_ane ∧
      T_ipc + T_cpu + γ_ane * T_ane < T_gpu + T_ane →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane < T_gpu + T_ane) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold asyncANELatency; ring_nf
  · intro hhide
    unfold asyncANELatency
    rw [max_eq_left hhide]
  · rintro ⟨h1, h2⟩
    unfold asyncANELatency
    rcases le_total ((1 + η_bw) * T_gpu) (γ_ane * T_ane) with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith

theorem raw_multiset_deficit_antitone {W : ℕ} (nA nO₁ nO₂ : Fin W → ℝ)
    (hle : ∀ w : Fin W, nO₁ w ≤ nO₂ w) :
    rawMultisetDeficit nA nO₂ ≤ rawMultisetDeficit nA nO₁ := by
  unfold rawMultisetDeficit
  refine Finset.sum_le_sum fun w _ => ?_
  exact max_le_max_left 0 (sub_le_sub_left (hle w) (nA w))

theorem catalan_dyck_subcritical_bound (L p₀ : ℝ) (k Δ : ℕ)
    (hL : 0 ≤ L) (hp₀ : 0 ≤ p₀) (hk : 2 ≤ k) (hΔ : 2 ≤ Δ) :
    (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k ≤
      (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k := by
  have hcb_nat : Nat.centralBinom (k - 1) ≤ 4 ^ (k - 1) := Nat.centralBinom_le_four_pow (k - 1)
  have hcb : (Nat.centralBinom (k - 1) : ℝ) ≤ (4 : ℝ) ^ (k - 1) := by exact_mod_cast hcb_nat
  have hk_pos : (0 : ℝ) < (k : ℝ) := by positivity
  have hΔm1_pos : (0 : ℝ) < (Δ : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (Δ : ℝ) := by exact_mod_cast hΔ
    linarith
  have hrhs : (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k =
      (L / (k : ℝ)) * ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
        (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k := by
    have h4k : (4 : ℝ) ^ k = 4 * (4 : ℝ) ^ (k - 1) := by
      have : k = (k - 1) + 1 := by omega
      conv_lhs => rw [this, pow_succ]
      ring
    have hΔk : ((Δ : ℝ) - 1) ^ k = ((Δ : ℝ) - 1) ^ 2 * ((Δ : ℝ) - 1) ^ (k - 2) := by
      rw [← pow_add]; congr 1; omega
    rw [mul_pow, mul_pow, h4k, hΔk]
    field_simp [hk_pos.ne', hΔm1_pos.ne']
  rw [hrhs]
  have hcoef : 0 ≤ (L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k := by positivity
  have hdiv : (Nat.centralBinom (k - 1) : ℝ) / (k : ℝ) ≤ (4 : ℝ) ^ (k - 1) / (k : ℝ) :=
    div_le_div_of_nonneg_right hcb hk_pos.le
  have h1 : (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k =
      ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
        ((L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k) := by ring
  have h2 : (L / (k : ℝ)) * ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k =
      ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
        ((L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k) := by ring
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right hdiv hcoef
