/-
  Paper7MaxSimProofs.lean
  =======================
  Pure-kernel Lean 4.36 machine-checked proofs for all 18 frozen theorems in
  `Paper7MaxSimSpec.lean` (Paper #7 `MaxSim`, `.vpack`, Min-Trace Ellipsoids,
  INT8 Quantized-Frame Re-Enclosure, Patched Thm. 4.2(3), `DC-MaxSim`, and
  Q=4 Coupon-Collector / Bit-Depth Core).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper7MaxSimDefs

open scoped BigOperators Matrix

/-! ### Private Euclidean & Cauchy–Schwarz Helpers -/

private lemma p7_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

private lemma p7_sum_mul_sq_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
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
          = ∑ j ∈ s, (a i ^ 2 * b j ^ 2 - 2 * (a i * b i) * (a j * b j) + b i ^ 2 * a j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by ring
        _ = _ := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  linarith

private lemma p7NormSq_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p7NormSq u := by
  unfold p7NormSq p7Dot
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

private lemma p7Norm_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p7Norm u :=
  Real.sqrt_nonneg _

private lemma p7Norm_sq {d : ℕ} (u : Fin d → ℝ) : (p7Norm u) ^ 2 = p7NormSq u :=
  Real.sq_sqrt (p7NormSq_nonneg u)

private lemma p7Dot_abs_le {d : ℕ} (u v : Fin d → ℝ) :
    |p7Dot u v| ≤ p7Norm u * p7Norm v := by
  have hcs := p7_sum_mul_sq_le (Finset.univ : Finset (Fin d)) u v
  have hsq : (p7Dot u v) ^ 2 ≤ (p7Norm u * p7Norm v) ^ 2 := by
    rw [mul_pow, p7Norm_sq, p7Norm_sq]
    simpa [p7Dot, p7NormSq, sq] using hcs
  have hnn : 0 ≤ p7Norm u * p7Norm v := mul_nonneg (p7Norm_nonneg u) (p7Norm_nonneg v)
  nlinarith [sq_abs (p7Dot u v), abs_nonneg (p7Dot u v)]

private lemma p7Dot_comm {d : ℕ} (u v : Fin d → ℝ) : p7Dot u v = p7Dot v u :=
  Finset.sum_congr rfl fun _ _ => mul_comm _ _

private lemma p7_ortho_decomp {r d : ℕ} (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (x : Fin d → ℝ) :
    let xPerp : Fin d → ℝ := fun c => x c - ∑ a : Fin r, p7Dot x (U a) * U a c
    (∀ a : Fin r, p7Dot xPerp (U a) = 0) ∧
    p7NormSq xPerp = p7NormSq x - ∑ a : Fin r, (p7Dot x (U a)) ^ 2 := by
  dsimp only
  set xPerp : Fin d → ℝ := fun c => x c - ∑ a : Fin r, p7Dot x (U a) * U a c
  have horth : ∀ b : Fin r, p7Dot xPerp (U b) = 0 := by
    intro b
    unfold p7Dot
    dsimp only [xPerp]
    calc ∑ c : Fin d, (x c - ∑ a : Fin r, p7Dot x (U a) * U a c) * U b c
        = (∑ c : Fin d, x c * U b c) -
          ∑ c : Fin d, ∑ a : Fin r, p7Dot x (U a) * (U a c * U b c) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [sub_mul, Finset.sum_mul]
          congr 1; refine Finset.sum_congr rfl fun a _ => by ring
      _ = p7Dot x (U b) - ∑ a : Fin r, p7Dot x (U a) * p7Dot (U a) (U b) := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [← Finset.mul_sum]; rfl
      _ = p7Dot x (U b) - ∑ a : Fin r, p7Dot x (U a) * (if a = b then 1 else 0) := by
          congr 1; refine Finset.sum_congr rfl fun a _ => by rw [hU a b]
      _ = 0 := by simp
  have hnorm : p7NormSq xPerp = p7NormSq x - ∑ a : Fin r, (p7Dot x (U a)) ^ 2 := by
    have hsplit : p7NormSq xPerp = p7Dot xPerp x := by
      unfold p7NormSq p7Dot
      calc ∑ c : Fin d, xPerp c * xPerp c
          = (∑ c : Fin d, xPerp c * x c) -
            ∑ a : Fin r, p7Dot x (U a) * p7Dot xPerp (U a) := by
            have : ∀ a : Fin r, p7Dot x (U a) * p7Dot xPerp (U a) =
                ∑ c : Fin d, xPerp c * (p7Dot x (U a) * U a c) := fun a => by
              unfold p7Dot; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun c _ => by ring
            simp_rw [this]
            rw [Finset.sum_comm, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun c _ => ?_
            rw [← Finset.mul_sum]; dsimp only [xPerp]; ring
        _ = ∑ c : Fin d, xPerp c * x c := by simp [horth]
    rw [hsplit]
    unfold p7Dot p7NormSq
    dsimp only [xPerp]
    calc ∑ c : Fin d, (x c - ∑ a : Fin r, p7Dot x (U a) * U a c) * x c
        = (∑ c : Fin d, x c * x c) -
          ∑ c : Fin d, ∑ a : Fin r, p7Dot x (U a) * (x c * U a c) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [sub_mul, Finset.sum_mul]; congr 1
          refine Finset.sum_congr rfl fun a _ => by ring
      _ = (∑ c : Fin d, x c * x c) - ∑ a : Fin r, (p7Dot x (U a)) ^ 2 := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [← Finset.mul_sum, sq]; rfl
  exact ⟨horth, hnorm⟩

/-! ### Group 1: E1 Thms. 1–2 & T2A Thms. 1, 1.3, 1.4, Prop. 1.1 -/

theorem spherical_cap_chord_identities (α : ℝ) :
    Real.cos α = 1 - (2 * Real.sin (α / 2)) ^ 2 / 2 ∧
    (Real.sin α) ^ 2 = (2 * Real.sin (α / 2)) ^ 2 * (1 - (2 * Real.sin (α / 2)) ^ 2 / 4) := by
  have hcos : Real.cos α = 1 - 2 * (Real.sin (α / 2)) ^ 2 := by
    have h2 := Real.cos_two_mul' (α / 2)
    have hsc := Real.sin_sq_add_cos_sq (α / 2)
    have hhalf : 2 * (α / 2) = α := by ring
    rw [hhalf] at h2
    linarith
  have hsin : Real.sin α = 2 * Real.sin (α / 2) * Real.cos (α / 2) := by
    have h2 := Real.sin_two_mul (α / 2)
    have hhalf : 2 * (α / 2) = α := by ring
    rw [hhalf] at h2
    exact h2
  constructor
  · linarith
  · have hsc := Real.sin_sq_add_cos_sq (α / 2)
    rw [hsin]; nlinarith

theorem spherical_cap_maxsim_upper_bound {d : ℕ} (q c v : Fin d → ℝ) (α : ℝ)
    (hq : p7NormSq q = 1) (hc : p7NormSq c = 1) (hv : p7NormSq v = 1)
    (hα0 : 0 ≤ α) (hαπ : α ≤ Real.pi)
    (hcap : Real.cos α ≤ p7Dot c v) :
    p7Dot q v ≤ sphericalCapUB (p7Dot q c) α := by
  unfold sphericalCapUB
  have hqn : p7Norm q = 1 := by unfold p7Norm; rw [hq, Real.sqrt_one]
  have hcn : p7Norm c = 1 := by unfold p7Norm; rw [hc, Real.sqrt_one]
  have hvn : p7Norm v = 1 := by unfold p7Norm; rw [hv, Real.sqrt_one]
  by_cases hcase : Real.cos α ≤ p7Dot q c
  · simp only [hcase, ↓reduceIte]
    have hcs := p7Dot_abs_le q v
    rw [hqn, hvn, mul_one] at hcs
    exact (le_abs_self _).trans hcs
  · simp only [hcase, ↓reduceIte]
    set s := p7Dot q c
    set t := p7Dot c v
    have hs_abs : |s| ≤ 1 := by simpa [s, hqn, hcn] using p7Dot_abs_le q c
    have ht_abs : |t| ≤ 1 := by simpa [t, hcn, hvn] using p7Dot_abs_le c v
    set qPerp : Fin d → ℝ := fun i => q i - s * c i
    set vPerp : Fin d → ℝ := fun i => v i - t * c i
    have hq_norm : p7NormSq qPerp = 1 - s ^ 2 := by
      unfold p7NormSq p7Dot; dsimp only [qPerp]
      calc ∑ i : Fin d, (q i - s * c i) * (q i - s * c i)
          = p7NormSq q - 2 * s * p7Dot q c + s ^ 2 * p7NormSq c := by
            unfold p7NormSq p7Dot
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = 1 - s ^ 2 := by rw [hq, hc]; dsimp only [s]; ring
    have hv_norm : p7NormSq vPerp = 1 - t ^ 2 := by
      unfold p7NormSq p7Dot; dsimp only [vPerp]
      calc ∑ i : Fin d, (v i - t * c i) * (v i - t * c i)
          = p7NormSq v - 2 * t * p7Dot c v + t ^ 2 * p7NormSq c := by
            unfold p7NormSq p7Dot
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_; ring
        _ = 1 - t ^ 2 := by rw [hv, hc]; dsimp only [t]; ring
    have hdot_split : p7Dot q v = s * t + p7Dot qPerp vPerp := by
      have hexp : p7Dot qPerp vPerp =
          p7Dot q v - t * p7Dot q c - s * p7Dot c v + s * t * p7NormSq c := by
        unfold p7NormSq p7Dot; dsimp only [qPerp, vPerp]
        rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
            ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_; ring
      rw [hexp, hc]; dsimp only [s, t]; ring
    have hcs_perp : p7Dot qPerp vPerp ≤ Real.sqrt (1 - s ^ 2) * Real.sqrt (1 - t ^ 2) := by
      have h := (le_abs_self _).trans (p7Dot_abs_le qPerp vPerp)
      simpa [p7Norm, hq_norm, hv_norm] using h
    set θ := Real.arccos s
    set β := Real.arccos t
    have hθ_mem : θ ∈ Set.Icc (0 : ℝ) Real.pi := ⟨Real.arccos_nonneg s, Real.arccos_le_pi s⟩
    have hβ_mem : β ∈ Set.Icc (0 : ℝ) Real.pi := ⟨Real.arccos_nonneg t, Real.arccos_le_pi t⟩
    have hcosθ : Real.cos θ = s := Real.cos_arccos (abs_le.mp hs_abs).1 (abs_le.mp hs_abs).2
    have hsinθ : Real.sin θ = Real.sqrt (1 - s ^ 2) := Real.sin_arccos s
    have hcosβ : Real.cos β = t := Real.cos_arccos (abs_le.mp ht_abs).1 (abs_le.mp ht_abs).2
    have hsinβ : Real.sin β = Real.sqrt (1 - t ^ 2) := Real.sin_arccos t
    have hβ_le_α : β ≤ α := by
      have h1 := Real.arccos_le_arccos hcap
      rw [Real.arccos_cos hα0 hαπ] at h1
      exact h1
    have hα_le_θ : α ≤ θ := by
      have h1 := Real.arccos_le_arccos (le_of_lt (not_le.mp hcase))
      rw [Real.arccos_cos hα0 hαπ] at h1
      exact h1
    have hcos_mono : Real.cos (θ - β) ≤ Real.cos (θ - α) :=
      Real.strictAntiOn_cos.antitoneOn
        ⟨by linarith [hα_le_θ], by linarith [hθ_mem.2, hα0]⟩
        ⟨by linarith [hβ_le_α, hα_le_θ], by linarith [hθ_mem.2, hβ_mem.1]⟩
        (by linarith [hβ_le_α])
    rw [Real.cos_sub, Real.cos_sub, hcosθ, hsinθ, hcosβ, hsinβ] at hcos_mono
    linarith

theorem spherical_cap_zero_sqrt_predicate_iff (s α τ : ℝ)
    (hs1 : -1 ≤ s) (hs2 : s ≤ 1) (hα0 : 0 ≤ α) (hαπ : α ≤ Real.pi) (hτ : τ ≤ 1) :
    sphericalCapUB s α < τ ↔
      s < Real.cos α ∧ 0 < τ - s * Real.cos α ∧
      (1 - s ^ 2) * (Real.sin α) ^ 2 < (τ - s * Real.cos α) ^ 2 := by
  unfold sphericalCapUB
  have h1s : 0 ≤ 1 - s ^ 2 := by nlinarith
  have hsin_nn : 0 ≤ Real.sin α := Real.sin_nonneg_of_nonneg_of_le_pi hα0 hαπ
  have hprod_nn : 0 ≤ Real.sqrt (1 - s ^ 2) * Real.sin α :=
    mul_nonneg (Real.sqrt_nonneg _) hsin_nn
  have hprod_sq : (Real.sqrt (1 - s ^ 2) * Real.sin α) ^ 2 = (1 - s ^ 2) * (Real.sin α) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt h1s]
  constructor
  · intro hlt
    by_cases hsc : Real.cos α ≤ s
    · simp only [hsc, ↓reduceIte] at hlt; linarith
    · simp only [hsc, ↓reduceIte] at hlt
      have hs_lt : s < Real.cos α := not_le.mp hsc
      have hδ_pos : 0 < τ - s * Real.cos α := by linarith
      have hlt' : Real.sqrt (1 - s ^ 2) * Real.sin α < τ - s * Real.cos α := by linarith
      have hsq : (Real.sqrt (1 - s ^ 2) * Real.sin α) ^ 2 < (τ - s * Real.cos α) ^ 2 :=
        sq_lt_sq' (by linarith) hlt'
      rw [hprod_sq] at hsq
      exact ⟨hs_lt, hδ_pos, hsq⟩
  · rintro ⟨hs_lt, hδ_pos, hsq⟩
    simp only [not_le.mpr hs_lt, ↓reduceIte]
    rw [← hprod_sq] at hsq
    have hlt' : Real.sqrt (1 - s ^ 2) * Real.sin α < τ - s * Real.cos α := by
      nlinarith
    linarith

theorem spherical_cap_dominates_all_euclidean_balls (ρ θ α : ℝ) :
    (1 + ρ ^ 2 - 2 * ρ * Real.cos α) - (ρ * Real.cos θ - Real.cos (θ - α)) ^ 2 =
      (ρ * Real.sin θ - Real.sin (θ - α)) ^ 2 ∧
    0 ≤ (1 + ρ ^ 2 - 2 * ρ * Real.cos α) - (ρ * Real.cos θ - Real.cos (θ - α)) ^ 2 ∧
    (0 < Real.sin θ →
      (1 + (Real.sin (θ - α) / Real.sin θ) ^ 2 -
        2 * (Real.sin (θ - α) / Real.sin θ) * Real.cos α) -
      ((Real.sin (θ - α) / Real.sin θ) * Real.cos θ - Real.cos (θ - α)) ^ 2 = 0) := by
  have hid : ∀ r : ℝ,
      (1 + r ^ 2 - 2 * r * Real.cos α) - (r * Real.cos θ - Real.cos (θ - α)) ^ 2 =
        (r * Real.sin θ - Real.sin (θ - α)) ^ 2 := by
    intro r
    have h1 := Real.sin_sq_add_cos_sq θ
    have h2 := Real.sin_sq_add_cos_sq (θ - α)
    have h3 : Real.cos θ * Real.cos (θ - α) + Real.sin θ * Real.sin (θ - α) = Real.cos α := by
      have := Real.cos_sub θ (θ - α)
      have hsub : θ - (θ - α) = α := by ring
      rw [hsub] at this; exact this.symm
    calc (1 + r ^ 2 - 2 * r * Real.cos α) - (r * Real.cos θ - Real.cos (θ - α)) ^ 2
        = (Real.sin (θ - α) ^ 2 + Real.cos (θ - α) ^ 2) +
          r ^ 2 * (Real.sin θ ^ 2 + Real.cos θ ^ 2) -
          2 * r * (Real.cos θ * Real.cos (θ - α) + Real.sin θ * Real.sin (θ - α)) -
          (r * Real.cos θ - Real.cos (θ - α)) ^ 2 := by rw [h1, h2, h3]; ring
      _ = (r * Real.sin θ - Real.sin (θ - α)) ^ 2 := by ring
  refine ⟨hid ρ, ?_, ?_⟩
  · rw [hid ρ]; exact sq_nonneg _
  · intro hsin
    rw [hid (Real.sin (θ - α) / Real.sin θ), div_mul_cancel₀ _ hsin.ne', sub_self, zero_pow two_ne_zero]

private lemma oracle_and_ellipsoid_core {r d : ℕ}
    (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μ dj q : Fin d → ℝ) (hq : p7NormSq q = 1)
    (hE1 : mahalanobisSq U lam rhoPerp μ dj ≤ 1) :
    p7Dot q dj ≤ oracleInlierBound U μ dj q ∧
    oracleInlierBound U μ dj q ≤ p7Dot q μ + ellipsoidRadius U lam rhoPerp q := by
  have hqdec := p7_ortho_decomp U hU q
  have hvdec := p7_ortho_decomp U hU (fun i => dj i - μ i)
  set qPerp : Fin d → ℝ := fun c => q c - ∑ a : Fin r, p7Dot q (U a) * U a c
  set vPerp := residualPerp U μ dj
  have hqPerp_norm : p7NormSq qPerp = 1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2 := by
    have := hqdec.2; rw [hq] at this; exact this
  have h1m_nn : 0 ≤ 1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2 := by
    rw [← hqPerp_norm]; exact p7NormSq_nonneg qPerp
  have hdot_expand : p7Dot q (fun i => dj i - μ i) =
      (∑ a : Fin r, p7Dot q (U a) * p7Dot (fun i => dj i - μ i) (U a)) + p7Dot qPerp vPerp := by
    have hv_orth : ∀ a : Fin r, p7Dot vPerp (U a) = 0 := hvdec.1
    have hq_dot_vPerp : p7Dot q vPerp = p7Dot qPerp vPerp := by
      have hdiff : p7Dot qPerp vPerp =
          p7Dot q vPerp - ∑ a : Fin r, p7Dot q (U a) * p7Dot vPerp (U a) := by
        unfold p7Dot; dsimp only [qPerp]
        calc ∑ c : Fin d, (q c - ∑ a : Fin r, p7Dot q (U a) * U a c) * vPerp c
            = (∑ c : Fin d, q c * vPerp c) -
              ∑ c : Fin d, ∑ a : Fin r, p7Dot q (U a) * (vPerp c * U a c) := by
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [sub_mul, Finset.sum_mul]; congr 1
              refine Finset.sum_congr rfl fun a _ => by ring
          _ = (∑ c : Fin d, q c * vPerp c) -
              ∑ a : Fin r, p7Dot q (U a) * (∑ c : Fin d, vPerp c * U a c) := by
              congr 1; rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
      rw [hdiff]; simp [hv_orth]
    rw [← hq_dot_vPerp]
    have hexp : p7Dot q vPerp =
        p7Dot q (fun i => dj i - μ i) -
          ∑ a : Fin r, p7Dot q (U a) * p7Dot (fun i => dj i - μ i) (U a) := by
      unfold vPerp residualPerp p7Dot
      calc ∑ c : Fin d, q c * ((dj c - μ c) -
            ∑ a : Fin r, p7Dot (fun i => dj i - μ i) (U a) * U a c)
          = (∑ c : Fin d, q c * (dj c - μ c)) -
            ∑ c : Fin d, ∑ a : Fin r,
              p7Dot (fun i => dj i - μ i) (U a) * (q c * U a c) := by
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun c _ => ?_
            rw [mul_sub, Finset.mul_sum]; congr 1
            refine Finset.sum_congr rfl fun a _ => by ring
        _ = (∑ c : Fin d, q c * (dj c - μ c)) -
            ∑ a : Fin r, p7Dot q (U a) * p7Dot (fun i => dj i - μ i) (U a) := by
            congr 1; rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [← Finset.mul_sum, mul_comm]; rfl
    linarith
  have hpart1 : p7Dot q dj ≤ oracleInlierBound U μ dj q := by
    have hsplit : p7Dot q dj = p7Dot q μ + p7Dot q (fun i => dj i - μ i) := by
      unfold p7Dot; rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hcs : p7Dot qPerp vPerp ≤ p7Norm vPerp * Real.sqrt (1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2) := by
      have h := (le_abs_self _).trans (p7Dot_abs_le qPerp vPerp)
      rw [mul_comm] at h
      simpa [p7Norm, hqPerp_norm] using h
    unfold oracleInlierBound
    linarith
  have hpart2 : oracleInlierBound U μ dj q ≤ p7Dot q μ + ellipsoidRadius U lam rhoPerp q := by
    unfold oracleInlierBound ellipsoidRadius
    -- Cauchy-Schwarz in ℝ^{r+1}
    set S1 := ∑ a : Fin r, p7Dot q (U a) * p7Dot (fun i => dj i - μ i) (U a)
    set S2 := p7Norm vPerp * Real.sqrt (1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2)
    have hcs_r := p7_sum_mul_sq_le (Finset.univ : Finset (Fin r))
      (fun a => p7Dot (fun i => dj i - μ i) (U a) / lam a)
      (fun a => lam a * p7Dot q (U a))
    have hS1_eq : (∑ a : Fin r, (p7Dot (fun i => dj i - μ i) (U a) / lam a) *
        (lam a * p7Dot q (U a))) = S1 := by
      refine Finset.sum_congr rfl fun a _ => ?_
      field_simp [(hlam a).ne']
    rw [hS1_eq] at hcs_r
    set A1 := ∑ a : Fin r, (p7Dot (fun i => dj i - μ i) (U a)) ^ 2 / (lam a) ^ 2
    set B1 := ∑ a : Fin r, (lam a) ^ 2 * (p7Dot q (U a)) ^ 2
    have hA1_eq : (∑ a : Fin r, (p7Dot (fun i => dj i - μ i) (U a) / lam a) ^ 2) = A1 :=
      Finset.sum_congr rfl fun a _ => div_pow _ _ 2
    have hB1_eq : (∑ a : Fin r, (lam a * p7Dot q (U a)) ^ 2) = B1 :=
      Finset.sum_congr rfl fun a _ => mul_pow _ _ 2
    rw [hA1_eq, hB1_eq] at hcs_r
    set A2 := p7NormSq vPerp / rhoPerp ^ 2
    set B2 := rhoPerp ^ 2 * (1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2)
    have hA1_nn : 0 ≤ A1 := Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) (sq_nonneg _)
    have hB1_nn : 0 ≤ B1 := Finset.sum_nonneg fun a _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
    have hA2_nn : 0 ≤ A2 := div_nonneg (p7NormSq_nonneg _) (sq_nonneg _)
    have hB2_nn : 0 ≤ B2 := mul_nonneg (sq_nonneg _) h1m_nn
    have hS1_le : S1 ≤ Real.sqrt A1 * Real.sqrt B1 := by
      have hsq : S1 ^ 2 ≤ (Real.sqrt A1 * Real.sqrt B1) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hA1_nn, Real.sq_sqrt hB1_nn]; exact hcs_r
      nlinarith [mul_nonneg (Real.sqrt_nonneg A1) (Real.sqrt_nonneg B1)]
    have hS2_eq : S2 = Real.sqrt A2 * Real.sqrt B2 := by
      dsimp only [S2, A2, B2, p7Norm]
      rw [Real.sqrt_div (p7NormSq_nonneg _), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hrho.le]
      field_simp [hrho.ne']
    have h2d : (Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2 ≤
        (A1 + A2) * (B1 + B2) := by
      have hdiff : (A1 + A2) * (B1 + B2) -
          (Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2 =
          (Real.sqrt A1 * Real.sqrt B2 - Real.sqrt A2 * Real.sqrt B1) ^ 2 := by
        have h1 := Real.sq_sqrt hA1_nn
        have h2 := Real.sq_sqrt hA2_nn
        have h3 := Real.sq_sqrt hB1_nn
        have h4 := Real.sq_sqrt hB2_nn
        nlinarith
      nlinarith [sq_nonneg (Real.sqrt A1 * Real.sqrt B2 - Real.sqrt A2 * Real.sqrt B1)]
    have hAB_le : (A1 + A2) * (B1 + B2) ≤ B1 + B2 := by
      have hsum_le : A1 + A2 ≤ 1 := hE1
      nlinarith
    have hsum_le_rad : S1 + S2 ≤ Real.sqrt (B1 + B2) := by
      have h1 : S1 + S2 ≤ Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2 := by
        rw [hS2_eq]; linarith
      have h2 : Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2 ≤ Real.sqrt (B1 + B2) := by
        have hnn : 0 ≤ Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2 := by positivity
        calc Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2
            = Real.sqrt ((Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2) :=
              (Real.sqrt_sq hnn).symm
          _ ≤ Real.sqrt (B1 + B2) := Real.sqrt_le_sqrt (h2d.trans hAB_le)
      linarith
    linarith
  exact ⟨hpart1, hpart2⟩

theorem ellipsoid_support_bound_sound {r d : ℕ}
    (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μ dj q : Fin d → ℝ) (hq : p7NormSq q = 1) (hdj : p7NormSq dj = 1)
    (hE1 : mahalanobisSq U lam rhoPerp μ dj ≤ 1) :
    p7Dot q dj ≤ min 1 (p7Dot q μ + ellipsoidRadius U lam rhoPerp q) := by
  have hcs := p7Dot_abs_le q dj
  have hqn : p7Norm q = 1 := by unfold p7Norm; rw [hq, Real.sqrt_one]
  have hdn : p7Norm dj = 1 := by unfold p7Norm; rw [hdj, Real.sqrt_one]
  rw [hqn, hdn, mul_one] at hcs
  have hle1 : p7Dot q dj ≤ 1 := (le_abs_self _).trans hcs
  have hcore := oracle_and_ellipsoid_core U hU lam hlam rhoPerp hrho μ dj q hq hE1
  exact le_min hle1 (hcore.1.trans hcore.2)

theorem peeled_subspace_oracle_dominates_ellipsoid {r d : ℕ}
    (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μ dj q : Fin d → ℝ) (hq : p7NormSq q = 1)
    (hE1 : mahalanobisSq U lam rhoPerp μ dj ≤ 1) :
    p7Dot q dj ≤ oracleInlierBound U μ dj q ∧
    oracleInlierBound U μ dj q ≤ p7Dot q μ + ellipsoidRadius U lam rhoPerp q :=
  oracle_and_ellipsoid_core U hU lam hlam rhoPerp hrho μ dj q hq hE1

theorem naive_box_semi_axis_unsound_witness :
    ∃ (d1 d2 u1 q : Fin 3 → ℝ),
      p7NormSq d1 = 1 ∧ p7NormSq d2 = 1 ∧ p7NormSq u1 = 1 ∧ p7NormSq q = 1 ∧
      max (|p7Dot d1 u1|) (|p7Dot d2 u1|) = 1 / Real.sqrt 2 ∧
      max (p7Norm (fun c => d1 c - p7Dot d1 u1 * u1 c))
          (p7Norm (fun c => d2 c - p7Dot d2 u1 * u1 c)) = 1 / Real.sqrt 2 ∧
      Real.sqrt ((1 / Real.sqrt 2) ^ 2 * (p7Dot q u1) ^ 2 +
        (1 / Real.sqrt 2) ^ 2 * (1 - (p7Dot q u1) ^ 2)) < max (p7Dot q d1) (p7Dot q d2) := by
  set invs := 1 / Real.sqrt 2
  have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hpos2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hinv_pos : 0 < invs := by positivity
  have hinv_sq : invs ^ 2 = 1 / 2 := by
    dsimp only [invs]; rw [div_pow, one_pow, hsq2]
  refine ⟨![invs, invs, 0], ![-invs, invs, 0], ![1, 0, 0], ![invs, invs, 0],
    ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [p7NormSq, p7Dot, Fin.sum_univ_three]; nlinarith [hinv_sq]
  · simp [p7NormSq, p7Dot, Fin.sum_univ_three]; nlinarith [hinv_sq]
  · simp [p7NormSq, p7Dot, Fin.sum_univ_three]
  · simp [p7NormSq, p7Dot, Fin.sum_univ_three]; nlinarith [hinv_sq]
  · have h1 : p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0] = invs := by
      simp [p7Dot, Fin.sum_univ_three]
    have h2 : p7Dot (![-invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0] = -invs := by
      simp [p7Dot, Fin.sum_univ_three]
    rw [h1, h2, abs_neg, abs_of_pos hinv_pos, max_self]
  · have h1 : p7Norm (fun c => (![invs, invs, 0] : Fin 3 → ℝ) c -
        p7Dot ![invs, invs, 0] ![1, 0, 0] * (![1, 0, 0] : Fin 3 → ℝ) c) = invs := by
      unfold p7Norm p7NormSq p7Dot
      simp [Fin.sum_univ_three, ← sq, Real.sqrt_sq hinv_pos.le]
    have h2 : p7Norm (fun c => (![-invs, invs, 0] : Fin 3 → ℝ) c -
        p7Dot ![-invs, invs, 0] ![1, 0, 0] * (![1, 0, 0] : Fin 3 → ℝ) c) = invs := by
      unfold p7Norm p7NormSq p7Dot
      simp [Fin.sum_univ_three, ← sq, Real.sqrt_sq hinv_pos.le]
    rw [h1, h2, max_self]
  · have hrad : Real.sqrt ((1 / Real.sqrt 2) ^ 2 *
        (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0]) ^ 2 +
        (1 / Real.sqrt 2) ^ 2 * (1 - (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0]) ^ 2)) =
        invs := by
      have : (1 / Real.sqrt 2) ^ 2 * (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0]) ^ 2 +
          (1 / Real.sqrt 2) ^ 2 * (1 - (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![1, 0, 0]) ^ 2) =
          invs ^ 2 := by dsimp only [invs]; ring
      rw [this, Real.sqrt_sq hinv_pos.le]
    have hmax : max (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![invs, invs, 0])
        (p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![-invs, invs, 0]) = 1 := by
      have hd1 : p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![invs, invs, 0] = 1 := by
        simp [p7Dot, Fin.sum_univ_three]; nlinarith [hinv_sq]
      have hd2 : p7Dot (![invs, invs, 0] : Fin 3 → ℝ) ![-invs, invs, 0] = 0 := by
        simp [p7Dot, Fin.sum_univ_three]
      rw [hd1, hd2]; norm_num
    rw [hrad, hmax]
    have hlt : invs ^ 2 < 1 ^ 2 := by rw [hinv_sq]; norm_num
    nlinarith

theorem min_trace_ellipsoid_duality_and_kkt {m K : ℕ}
    (c : Fin K → ℝ) (hc : ∀ k : Fin K, 0 < c k)
    (P : Fin m → Fin K → ℝ) (hP : ∀ j k, 0 ≤ P j k)
    (p : Fin m → ℝ) (hp_nn : ∀ j, 0 ≤ p j) (hp_sum : ∑ j : Fin m, p j = 1)
    (s : Fin K → ℝ) (hs_pos : ∀ k, 0 < s k)
    (hs_feas : ∀ j : Fin m, (∑ k : Fin K, P j k / s k) ≤ 1) :
    (minTraceDualF c P p) ^ 2 ≤ ∑ k : Fin K, c k * s k ∧
    (∑ k : Fin K, c k * minTracePrimalS c P p k) = (minTraceDualF c P p) ^ 2 := by
  constructor
  · have hcs := p7_sum_mul_sq_le (Finset.univ : Finset (Fin K))
      (fun k => Real.sqrt (c k * s k))
      (fun k => Real.sqrt ((∑ j : Fin m, p j * P j k) / s k))
    have hprod_eq : ∀ k : Fin K,
        Real.sqrt (c k * s k) * Real.sqrt ((∑ j : Fin m, p j * P j k) / s k) =
          Real.sqrt (c k * ∑ j : Fin m, p j * P j k) := by
      intro k
      have hsum_nn : 0 ≤ ∑ j : Fin m, p j * P j k :=
        Finset.sum_nonneg fun j _ => mul_nonneg (hp_nn j) (hP j k)
      rw [← Real.sqrt_mul (mul_nonneg (hc k).le (hs_pos k).le)]
      congr 1; field_simp [(hs_pos k).ne']
    have ha_sq : (∑ k : Fin K, (Real.sqrt (c k * s k)) ^ 2) = ∑ k : Fin K, c k * s k :=
      Finset.sum_congr rfl fun k _ => Real.sq_sqrt (mul_nonneg (hc k).le (hs_pos k).le)
    have hb_sq : (∑ k : Fin K, (Real.sqrt ((∑ j : Fin m, p j * P j k) / s k)) ^ 2) ≤ 1 := by
      have h1 : (∑ k : Fin K, (Real.sqrt ((∑ j : Fin m, p j * P j k) / s k)) ^ 2) =
          ∑ k : Fin K, (∑ j : Fin m, p j * P j k) / s k :=
        Finset.sum_congr rfl fun k _ => Real.sq_sqrt
          (div_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (hp_nn j) (hP j k)) (hs_pos k).le)
      rw [h1]
      calc ∑ k : Fin K, (∑ j : Fin m, p j * P j k) / s k
          = ∑ k : Fin K, ∑ j : Fin m, p j * (P j k / s k) := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [p7_sum_div]; refine Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ j : Fin m, p j * (∑ k : Fin K, P j k / s k) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
        _ ≤ ∑ j : Fin m, p j * 1 :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hs_feas j) (hp_nn j)
        _ = 1 := by simp [hp_sum]
    have hcs_nn : 0 ≤ ∑ k : Fin K, c k * s k :=
      Finset.sum_nonneg fun k _ => mul_nonneg (hc k).le (hs_pos k).le
    calc (minTraceDualF c P p) ^ 2
        = (∑ k : Fin K, Real.sqrt (c k * s k) * Real.sqrt ((∑ j : Fin m, p j * P j k) / s k)) ^ 2 := by
          unfold minTraceDualF; congr 1; exact (Finset.sum_congr rfl fun k _ => hprod_eq k).symm
      _ ≤ (∑ k : Fin K, c k * s k) *
          (∑ k : Fin K, (Real.sqrt ((∑ j : Fin m, p j * P j k) / s k)) ^ 2) := by
          rw [← ha_sq]; exact hcs
      _ ≤ (∑ k : Fin K, c k * s k) * 1 := mul_le_mul_of_nonneg_left hb_sq hcs_nn
      _ = ∑ k : Fin K, c k * s k := mul_one _
  · unfold minTracePrimalS
    have hterm : ∀ k : Fin K,
        c k * (minTraceDualF c P p * Real.sqrt ((∑ j : Fin m, p j * P j k) / c k)) =
          minTraceDualF c P p * Real.sqrt (c k * ∑ j : Fin m, p j * P j k) := by
      intro k
      have hsum_nn : 0 ≤ ∑ j : Fin m, p j * P j k :=
        Finset.sum_nonneg fun j _ => mul_nonneg (hp_nn j) (hP j k)
      have hck : c k * Real.sqrt ((∑ j : Fin m, p j * P j k) / c k) =
          Real.sqrt (c k * ∑ j : Fin m, p j * P j k) := by
        rw [Real.sqrt_div hsum_nn, Real.sqrt_mul (hc k).le]
        have hne : Real.sqrt (c k) ≠ 0 := (Real.sqrt_pos.mpr (hc k)).ne'
        apply mul_left_cancel₀ hne
        have h1 : Real.sqrt (c k) * (c k * (Real.sqrt (∑ j : Fin m, p j * P j k) / Real.sqrt (c k))) =
            c k * Real.sqrt (∑ j : Fin m, p j * P j k) := by field_simp [hne]
        have h2 : Real.sqrt (c k) * (Real.sqrt (c k) * Real.sqrt (∑ j : Fin m, p j * P j k)) =
            c k * Real.sqrt (∑ j : Fin m, p j * P j k) := by
          rw [← mul_assoc, Real.mul_self_sqrt (hc k).le]
        rw [h1, h2]
      rw [← mul_assoc, mul_comm (c k), mul_assoc, hck]
    calc ∑ k : Fin K, c k * (minTraceDualF c P p * Real.sqrt ((∑ j : Fin m, p j * P j k) / c k))
        = ∑ k : Fin K, minTraceDualF c P p * Real.sqrt (c k * ∑ j : Fin m, p j * P j k) :=
          Finset.sum_congr rfl fun k _ => hterm k
      _ = minTraceDualF c P p * minTraceDualF c P p := by rw [← Finset.mul_sum]; rfl
      _ = (minTraceDualF c P p) ^ 2 := (sq _).symm

/-! ### Group 2: T2A Thm. 1.5 (INT8 / FP16 Quantized-Frame Re-Enclosure) -/

theorem gram_le_one_inv_ge_one {r : ℕ}
    (G Ginv : Matrix (Fin r) (Fin r) ℝ)
    (hGsym : Gᵀ = G) (hGinv : G * Ginv = 1)
    (hGpsd : ∀ x : Fin r → ℝ, 0 ≤ p7Dot x (G.mulVec x))
    (hGle1 : ∀ x : Fin r → ℝ, p7Dot x (G.mulVec x) ≤ p7NormSq x)
    (y : Fin r → ℝ) :
    p7NormSq y ≤ p7Dot y (Ginv.mulVec y) := by
  set v := Ginv.mulVec y
  have hGv : G.mulVec v = y := by
    dsimp only [v]; rw [Matrix.mulVec_mulVec, hGinv, Matrix.one_mulVec]
  have hsym : ∀ a b : Fin r → ℝ, p7Dot a (G.mulVec b) = p7Dot b (G.mulVec a) := by
    intro a b; unfold p7Dot
    calc ∑ i : Fin r, a i * G.mulVec b i
        = ∑ i : Fin r, ∑ j : Fin r, a i * (G i j * b j) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
      _ = ∑ j : Fin r, ∑ i : Fin r, b j * (Gᵀ j i * a i) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
          simp only [Matrix.transpose_apply]; ring
      _ = ∑ j : Fin r, b j * G.mulVec a j := by
          rw [hGsym]; refine Finset.sum_congr rfl fun j _ => ?_
          simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
  -- Cauchy–Schwarz for PSD bilinear form ⟨a, b⟩_G = aᵀ G b on (v, y):
  have hcsG : (p7Dot y y) ^ 2 ≤ p7Dot v (G.mulVec v) * p7Dot y (G.mulVec y) := by
    by_cases hGy0 : p7Dot y (G.mulVec y) = 0
    · -- For all t, 0 ≤ ⟨v + t y, v + t y⟩_G = ⟨v, v⟩_G + 2 t ⟨v, y⟩_G
      have hlin : ∀ t : ℝ, 0 ≤ p7Dot v (G.mulVec v) + 2 * t * p7Dot y y := by
        intro t
        have h := hGpsd (fun i => v i + t * y i)
        have hmul : G.mulVec (fun i => v i + t * y i) =
            fun i => G.mulVec v i + t * G.mulVec y i := by
          have : (fun i => v i + t * y i) = v + t • y := rfl
          rw [this, Matrix.mulVec_add, Matrix.mulVec_smul]; rfl
        rw [hmul] at h
        have hexp : p7Dot (fun i => v i + t * y i) (fun i => G.mulVec v i + t * G.mulVec y i) =
            p7Dot v (G.mulVec v) + t * p7Dot v (G.mulVec y) +
            t * p7Dot y (G.mulVec v) + t ^ 2 * p7Dot y (G.mulVec y) := by
          unfold p7Dot
          calc ∑ i : Fin r, (v i + t * y i) * (G.mulVec v i + t * G.mulVec y i)
              = ∑ i : Fin r, (v i * G.mulVec v i + t * (v i * G.mulVec y i) +
                  t * (y i * G.mulVec v i) + t ^ 2 * (y i * G.mulVec y i)) :=
                Finset.sum_congr rfl fun i _ => by ring
            _ = _ := by
                rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
                    ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
        rw [hexp, hsym v y, hGv, hGy0] at h
        rw [hGv]
        linarith
      have hy0 : p7Dot y y = 0 := by
        by_contra hne
        have h := hlin (-(p7Dot v (G.mulVec v) + 1) / (2 * p7Dot y y))
        have h2 : 2 * (-(p7Dot v (G.mulVec v) + 1) / (2 * p7Dot y y)) * p7Dot y y =
            -(p7Dot v (G.mulVec v) + 1) := by field_simp [hne]
        linarith
      rw [hy0, zero_pow two_ne_zero]
      exact mul_nonneg (hGpsd v) (hGpsd y)
    · have hGy_pos : 0 < p7Dot y (G.mulVec y) := lt_of_le_of_ne (hGpsd y) (Ne.symm hGy0)
      set t := -(p7Dot y y) / p7Dot y (G.mulVec y)
      have h := hGpsd (fun i => v i + t * y i)
      have hmul : G.mulVec (fun i => v i + t * y i) =
          fun i => G.mulVec v i + t * G.mulVec y i := by
        have : (fun i => v i + t * y i) = v + t • y := rfl
        rw [this, Matrix.mulVec_add, Matrix.mulVec_smul]; rfl
      rw [hmul] at h
      have hexp : p7Dot (fun i => v i + t * y i) (fun i => G.mulVec v i + t * G.mulVec y i) =
          p7Dot v (G.mulVec v) + t * p7Dot v (G.mulVec y) +
          t * p7Dot y (G.mulVec v) + t ^ 2 * p7Dot y (G.mulVec y) := by
        unfold p7Dot
        calc ∑ i : Fin r, (v i + t * y i) * (G.mulVec v i + t * G.mulVec y i)
            = ∑ i : Fin r, (v i * G.mulVec v i + t * (v i * G.mulVec y i) +
                t * (y i * G.mulVec v i) + t ^ 2 * (y i * G.mulVec y i)) :=
              Finset.sum_congr rfl fun i _ => by ring
          _ = _ := by
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
                  ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
      rw [hexp, hsym v y, hGv] at h
      have hmul_pos := mul_nonneg h hGy_pos.le
      have hsimp : (p7Dot v y + t * p7Dot y y + t * p7Dot y y + t ^ 2 * p7Dot y (G.mulVec y)) *
          p7Dot y (G.mulVec y) = p7Dot v y * p7Dot y (G.mulVec y) - (p7Dot y y) ^ 2 := by
        dsimp only [t]; field_simp [hGy_pos.ne']; ring
      rw [hGv]
      linarith
  have hv_eq : p7Dot v (G.mulVec v) = p7Dot y (Ginv.mulVec y) := by
    rw [hGv, p7Dot_comm]
  rw [hv_eq] at hcsG
  have hy_nn : 0 ≤ p7NormSq y := p7NormSq_nonneg y
  have hv_nn : 0 ≤ p7Dot y (Ginv.mulVec y) := by rw [← hv_eq]; exact hGpsd v
  by_cases hy0 : p7NormSq y = 0
  · linarith
  · have hy_pos : 0 < p7NormSq y := lt_of_le_of_ne hy_nn (Ne.symm hy0)
    have hstep : (p7NormSq y) ^ 2 ≤ p7Dot y (Ginv.mulVec y) * p7NormSq y :=
      hcsG.trans (mul_le_mul_of_nonneg_left (hGle1 y) hv_nn)
    nlinarith

theorem quantized_frame_re_enclosure_sound {r d : ℕ}
    (Ubar : Matrix (Fin d) (Fin r) ℝ)
    (Ginv : Matrix (Fin r) (Fin r) ℝ)
    (hGinv : (Ubarᵀ * Ubar) * Ginv = 1)
    (hUbar_le1 : ∀ x : Fin r → ℝ, p7NormSq (Ubar.mulVec x) ≤ p7NormSq x)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μtilde dj q : Fin d → ℝ) (hq : p7NormSq q = 1)
    (hre :
      (∑ a : Fin r, ((Ginv.mulVec (Ubarᵀ.mulVec (fun i => dj i - μtilde i))) a) ^ 2 / (lam a) ^ 2) +
      p7NormSq (fun i => (dj i - μtilde i) -
        (Ubar.mulVec (Ginv.mulVec (Ubarᵀ.mulVec (fun k => dj k - μtilde k)))) i) / rhoPerp ^ 2 ≤ 1) :
    p7Dot q dj ≤
      p7Dot q μtilde +
      Real.sqrt
        ((∑ a : Fin r, (lam a) ^ 2 * ((Ubarᵀ.mulVec q) a) ^ 2) +
         rhoPerp ^ 2 * (1 - p7NormSq (Ubarᵀ.mulVec q))) := by
  set G := Ubarᵀ * Ubar
  have hadj : ∀ (u : Fin d → ℝ) (x : Fin r → ℝ), p7Dot u (Ubar.mulVec x) = p7Dot (Ubarᵀ.mulVec u) x := by
    intro u x; unfold p7Dot
    calc ∑ i : Fin d, u i * Ubar.mulVec x i
        = ∑ i : Fin d, ∑ a : Fin r, u i * (Ubar i a * x a) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
      _ = ∑ a : Fin r, (∑ i : Fin d, Ubar i a * u i) * x a := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ a : Fin r, Ubarᵀ.mulVec u a * x a := by
          refine Finset.sum_congr rfl fun a _ => ?_
          simp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  have hGquad : ∀ x : Fin r → ℝ, p7Dot x (G.mulVec x) = p7NormSq (Ubar.mulVec x) := by
    intro x
    dsimp only [G, p7NormSq]
    rw [hadj (Ubar.mulVec x) x, Matrix.mulVec_mulVec, p7Dot_comm]
  have hGsym : Gᵀ = G := by dsimp only [G]; rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  have hGpsd : ∀ x : Fin r → ℝ, 0 ≤ p7Dot x (G.mulVec x) := fun x => by
    rw [hGquad x]; exact p7NormSq_nonneg _
  have hGle1 : ∀ x : Fin r → ℝ, p7Dot x (G.mulVec x) ≤ p7NormSq x := fun x => by
    rw [hGquad x]; exact hUbar_le1 x
  set y := Ubarᵀ.mulVec q
  set αbar := Ginv.mulVec (Ubarᵀ.mulVec (fun i => dj i - μtilde i))
  set vPerp : Fin d → ℝ := fun i => (dj i - μtilde i) - (Ubar.mulVec αbar) i
  set qPerp : Fin d → ℝ := fun i => q i - (Ubar.mulVec (Ginv.mulVec y)) i
  have hUvPerp : Ubarᵀ.mulVec vPerp = 0 := by
    have hsub : vPerp = (fun i => dj i - μtilde i) - Ubar.mulVec αbar := rfl
    rw [hsub, Matrix.mulVec_sub]
    have h1 : Ubarᵀ.mulVec (Ubar.mulVec αbar) = (G * Ginv).mulVec (Ubarᵀ.mulVec (fun i => dj i - μtilde i)) := by
      dsimp only [αbar, G]; rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    rw [h1, hGinv, Matrix.one_mulVec, sub_self]
  have hqPerp_norm : p7NormSq qPerp = 1 - p7Dot y (Ginv.mulVec y) := by
    set w := Ginv.mulVec y
    have hGw : G.mulVec w = y := by dsimp only [w]; rw [Matrix.mulVec_mulVec, hGinv, Matrix.one_mulVec]
    have h1 : p7NormSq (Ubar.mulVec w) = p7Dot y w := by
      rw [← hGquad w, hGw, p7Dot_comm]
    have h2 : p7Dot q (Ubar.mulVec w) = p7Dot y w := hadj q w
    unfold p7NormSq p7Dot; dsimp only [qPerp]
    calc ∑ i : Fin d, (q i - Ubar.mulVec w i) * (q i - Ubar.mulVec w i)
        = p7NormSq q - 2 * p7Dot q (Ubar.mulVec w) + p7NormSq (Ubar.mulVec w) := by
          unfold p7NormSq p7Dot
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_; ring
      _ = 1 - p7Dot y w := by rw [hq, h1, h2]; ring
  have hqPerp_le : p7NormSq qPerp ≤ 1 - p7NormSq y := by
    rw [hqPerp_norm]
    linarith [gram_le_one_inv_ge_one G Ginv hGsym hGinv hGpsd hGle1 y]
  have h1my_nn : 0 ≤ 1 - p7NormSq y := (p7NormSq_nonneg qPerp).trans hqPerp_le
  have hdot_split : p7Dot q (fun i => dj i - μtilde i) = p7Dot y αbar + p7Dot qPerp vPerp := by
    have hq_vPerp : p7Dot q vPerp = p7Dot qPerp vPerp := by
      have h0 : p7Dot (Ubar.mulVec (Ginv.mulVec y)) vPerp = 0 := by
        rw [p7Dot_comm, hadj vPerp _, hUvPerp]; simp [p7Dot]
      unfold p7Dot at h0 ⊢; dsimp only [qPerp]
      calc ∑ i : Fin d, q i * vPerp i
          = (∑ i : Fin d, (q i - Ubar.mulVec (Ginv.mulVec y) i) * vPerp i) +
            ∑ i : Fin d, Ubar.mulVec (Ginv.mulVec y) i * vPerp i := by
            rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
        _ = _ := by rw [h0, add_zero]
    rw [← hq_vPerp, ← hadj q αbar]
    unfold p7Dot; dsimp only [vPerp]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  -- Cauchy-Schwarz in ℝ^{r+1}
  set A1 := ∑ a : Fin r, (αbar a) ^ 2 / (lam a) ^ 2
  set B1 := ∑ a : Fin r, (lam a) ^ 2 * (y a) ^ 2
  set A2 := p7NormSq vPerp / rhoPerp ^ 2
  set B2 := rhoPerp ^ 2 * (1 - p7NormSq y)
  have hA1_nn : 0 ≤ A1 := Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) (sq_nonneg _)
  have hB1_nn : 0 ≤ B1 := Finset.sum_nonneg fun a _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have hA2_nn : 0 ≤ A2 := div_nonneg (p7NormSq_nonneg _) (sq_nonneg _)
  have hB2_nn : 0 ≤ B2 := mul_nonneg (sq_nonneg _) h1my_nn
  have hcs1 : p7Dot y αbar ≤ Real.sqrt A1 * Real.sqrt B1 := by
    have hcs := p7_sum_mul_sq_le (Finset.univ : Finset (Fin r))
      (fun a => αbar a / lam a) (fun a => lam a * y a)
    have hdot_eq : (∑ a : Fin r, (αbar a / lam a) * (lam a * y a)) = p7Dot y αbar := by
      unfold p7Dot; refine Finset.sum_congr rfl fun a _ => ?_; field_simp [(hlam a).ne']
    have ha : (∑ a : Fin r, (αbar a / lam a) ^ 2) = A1 :=
      Finset.sum_congr rfl fun a _ => div_pow _ _ 2
    have hb : (∑ a : Fin r, (lam a * y a) ^ 2) = B1 :=
      Finset.sum_congr rfl fun a _ => mul_pow _ _ 2
    rw [hdot_eq, ha, hb] at hcs
    have hsq : (p7Dot y αbar) ^ 2 ≤ (Real.sqrt A1 * Real.sqrt B1) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hA1_nn, Real.sq_sqrt hB1_nn]; exact hcs
    nlinarith [mul_nonneg (Real.sqrt_nonneg A1) (Real.sqrt_nonneg B1)]
  have hcs2 : p7Dot qPerp vPerp ≤ Real.sqrt A2 * Real.sqrt B2 := by
    have h1 := (le_abs_self _).trans (p7Dot_abs_le qPerp vPerp)
    have h2 : p7Norm qPerp ≤ Real.sqrt (1 - p7NormSq y) := Real.sqrt_le_sqrt hqPerp_le
    have h3 : Real.sqrt A2 * Real.sqrt B2 = Real.sqrt (1 - p7NormSq y) * p7Norm vPerp := by
      dsimp only [A2, B2, p7Norm]
      rw [Real.sqrt_div (p7NormSq_nonneg _), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hrho.le]
      field_simp [hrho.ne']
    rw [h3]
    exact h1.trans (mul_le_mul_of_nonneg_right h2 (p7Norm_nonneg vPerp))
  have h2d : (Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2 ≤
      (A1 + A2) * (B1 + B2) := by
    have hdiff : (A1 + A2) * (B1 + B2) -
        (Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2 =
        (Real.sqrt A1 * Real.sqrt B2 - Real.sqrt A2 * Real.sqrt B1) ^ 2 := by
      nlinarith [Real.sq_sqrt hA1_nn, Real.sq_sqrt hA2_nn, Real.sq_sqrt hB1_nn, Real.sq_sqrt hB2_nn]
    nlinarith [sq_nonneg (Real.sqrt A1 * Real.sqrt B2 - Real.sqrt A2 * Real.sqrt B1)]
  have hrad : Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2 ≤ Real.sqrt (B1 + B2) := by
    have hAB : (A1 + A2) * (B1 + B2) ≤ B1 + B2 := by
      have : A1 + A2 ≤ 1 := hre
      nlinarith
    have hnn : 0 ≤ Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2 := by positivity
    calc Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2
        = Real.sqrt ((Real.sqrt A1 * Real.sqrt B1 + Real.sqrt A2 * Real.sqrt B2) ^ 2) :=
          (Real.sqrt_sq hnn).symm
      _ ≤ Real.sqrt (B1 + B2) := Real.sqrt_le_sqrt (h2d.trans hAB)
  have hqd_eq : p7Dot q dj = p7Dot q μtilde + p7Dot q (fun i => dj i - μtilde i) := by
    unfold p7Dot; rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  linarith

/-! ### Group 3: T2A Patched Thm. 4.2(2)–(4) (DC Envelopes, Bhatia–Davis & Multi-Clause Separation) -/

theorem dc_sound_envelopes_and_unsound_trap (hPos hNeg LPos UPos LNeg UNeg α : ℝ)
    (hα : 0 < α) (hLPos : LPos ≤ hPos) (hUPos : hPos ≤ UPos)
    (hLNeg : LNeg ≤ hNeg) (hUNeg : hNeg ≤ UNeg) :
    LPos - α * UNeg ≤ hPos - α * hNeg ∧
    hPos - α * hNeg ≤ UPos - α * LNeg ∧
    (∃ hP hN UP UN : ℝ, hP ≤ UP ∧ hN < UN ∧ UP - α * UN < hP - α * hN) := by
  refine ⟨by nlinarith, by nlinarith, ⟨1, 0, 1, 1, le_rfl, zero_lt_one, by nlinarith⟩⟩

theorem bhatia_davis_variance_inequality {m : ℕ} (hm : 0 < m)
    (X : Fin m → ℝ) (m_min M : ℝ)
    (hmin : ∀ j : Fin m, m_min ≤ X j) (hmax : ∀ j : Fin m, X j ≤ M) :
    (∑ j : Fin m, (X j - (∑ i : Fin m, X i) / (m : ℝ)) ^ 2) / (m : ℝ) ≤
      (M - (∑ i : Fin m, X i) / (m : ℝ)) * ((∑ i : Fin m, X i) / (m : ℝ) - m_min) := by
  set μ := (∑ i : Fin m, X i) / (m : ℝ)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by positivity
  have hsum_X : ∑ j : Fin m, X j = (m : ℝ) * μ := by
    dsimp only [μ]; field_simp [hm_pos.ne']
  have hsum_zero : ∑ j : Fin m, (X j - μ) = 0 := by
    rw [Finset.sum_sub_distrib, hsum_X]
    simp [Finset.sum_const, nsmul_eq_mul]
  have hid : ∑ j : Fin m, (M - X j) * (X j - m_min) =
      (m : ℝ) * ((M - μ) * (μ - m_min)) - ∑ j : Fin m, (X j - μ) ^ 2 := by
    have hpt : ∀ j : Fin m, (M - X j) * (X j - m_min) =
        (M - μ) * (μ - m_min) + (M + m_min - 2 * μ) * (X j - μ) - (X j - μ) ^ 2 := fun j => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hsum_zero]
    simp [Finset.sum_const, nsmul_eq_mul]; ring
  have hnn : 0 ≤ ∑ j : Fin m, (M - X j) * (X j - m_min) :=
    Finset.sum_nonneg fun j _ => mul_nonneg (sub_nonneg.mpr (hmax j)) (sub_nonneg.mpr (hmin j))
  rw [div_le_iff₀ hm_pos]
  linarith

theorem bhatia_davis_centered_enclosure_lower_bound {m r d : ℕ} (hm : 0 < m)
    (D : Fin m → Fin d → ℝ)
    (U : Fin r → Fin d → ℝ) (sigSq : Fin r → ℝ)
    (AqNorm : ℝ) (q : Fin d → ℝ)
    (hD_unit : ∀ j : Fin m, p7NormSq (D j) = 1) (hq : p7NormSq q = 1)
    (hU : IsOrthonormalFrame U)
    (hH2_eig : ∀ a : Fin r, (sampleCovMat D).mulVec (U a) = fun i => sigSq a * U a i)
    (hsig_nn : ∀ a : Fin r, 0 ≤ sigSq a)
    (hH3_enc : ∀ j : Fin m, p7Dot q (sampleMeanVec D) - AqNorm ≤ p7Dot q (D j)) :
    p7Dot q (sampleMeanVec D) ≤ bhatiaDavisInlierLB (sampleMeanVec D) U sigSq AqNorm q ∧
    bhatiaDavisInlierLB (sampleMeanVec D) U sigSq AqNorm q ≤
      supportFn Finset.univ (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hm)) D q := by
  have hne := Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hm)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by positivity
  set μbar := sampleMeanVec D
  set X : Fin m → ℝ := fun j => p7Dot q (D j)
  set μ := p7Dot q μbar
  set M := supportFn Finset.univ hne D q
  set m_min := Finset.univ.inf' hne X
  have hμ_eq : (∑ j : Fin m, X j) / (m : ℝ) = μ := by
    dsimp only [X, μ, μbar, sampleMeanVec, p7Dot]
    rw [Finset.sum_comm, p7_sum_div]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← Finset.mul_sum]; ring
  have hX_ge_neg1 : ∀ j : Fin m, -1 ≤ X j := by
    intro j
    have hcs := p7Dot_abs_le q (D j)
    have hqn : p7Norm q = 1 := by unfold p7Norm; rw [hq, Real.sqrt_one]
    have hdn : p7Norm (D j) = 1 := by unfold p7Norm; rw [hD_unit j, Real.sqrt_one]
    rw [hqn, hdn, mul_one] at hcs
    exact (abs_le.mp hcs).1
  have hm_min_ge1 : -1 ≤ m_min := (Finset.le_inf'_iff _ _).mpr fun j _ => hX_ge_neg1 j
  have hm_min_ge2 : μ - AqNorm ≤ m_min := (Finset.le_inf'_iff _ _).mpr fun j _ => hH3_enc j
  have hm_min_le_μ : m_min ≤ μ := by
    have hle : ∑ j : Fin m, m_min ≤ ∑ j : Fin m, X j :=
      Finset.sum_le_sum fun j _ => Finset.inf'_le X (Finset.mem_univ j)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hle
    have hsum_X : ∑ j : Fin m, X j = (m : ℝ) * μ := by rw [← hμ_eq]; field_simp [hm_pos.ne']
    nlinarith
  have hμ_le_M : μ ≤ M := by
    have hle : ∑ j : Fin m, X j ≤ ∑ j : Fin m, M :=
      Finset.sum_le_sum fun j _ => Finset.le_sup' X (Finset.mem_univ j)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hle
    have hsum_X : ∑ j : Fin m, X j = (m : ℝ) * μ := by rw [← hμ_eq]; field_simp [hm_pos.ne']
    nlinarith
  have hgap_nn : 0 ≤ μ - m_min := sub_nonneg.mpr hm_min_le_μ
  have hgap_le_den : μ - m_min ≤ min (1 + μ) AqNorm :=
    le_min (by linarith) (by linarith)
  have hden_nn : 0 ≤ min (1 + μ) AqNorm := hgap_nn.trans hgap_le_den
  -- Step 1: Variance identity qᵀ Σ_D q = V
  have hcov_quad : ∀ v : Fin d → ℝ,
      p7Dot v ((sampleCovMat D).mulVec v) =
        (∑ j : Fin m, (p7Dot v (fun c => D j c - μbar c)) ^ 2) / (m : ℝ) := by
    intro v
    unfold sampleCovMat p7Dot
    simp only [Matrix.mulVec, dotProduct, Matrix.of_apply]
    calc ∑ a : Fin d, v a * ∑ b : Fin d, ((∑ j : Fin m, (D j a - μbar a) * (D j b - μbar b)) / (m : ℝ)) * v b
        = (∑ j : Fin m, ∑ a : Fin d, ∑ b : Fin d,
            (v a * (D j a - μbar a)) * (v b * (D j b - μbar b))) / (m : ℝ) := by
          rw [p7_sum_div]
          calc ∑ a : Fin d, v a * ∑ b : Fin d,
                ((∑ j : Fin m, (D j a - μbar a) * (D j b - μbar b)) / (m : ℝ)) * v b
              = ∑ a : Fin d, ∑ b : Fin d, ∑ j : Fin m,
                  ((v a * (D j a - μbar a)) * (v b * (D j b - μbar b))) / (m : ℝ) := by
                refine Finset.sum_congr rfl fun a _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun b _ => ?_
                rw [p7_sum_div, Finset.sum_mul, Finset.mul_sum]
                refine Finset.sum_congr rfl fun j _ => ?_; ring
            _ = ∑ a : Fin d, ∑ j : Fin m, ∑ b : Fin d,
                  ((v a * (D j a - μbar a)) * (v b * (D j b - μbar b))) / (m : ℝ) :=
                Finset.sum_congr rfl fun _ _ => Finset.sum_comm
            _ = ∑ j : Fin m, ∑ a : Fin d, ∑ b : Fin d,
                  ((v a * (D j a - μbar a)) * (v b * (D j b - μbar b))) / (m : ℝ) :=
                Finset.sum_comm
            _ = _ := by
                refine Finset.sum_congr rfl fun j _ => ?_
                rw [p7_sum_div]
                refine Finset.sum_congr rfl fun a _ => (p7_sum_div _ _ _).symm
      _ = (∑ j : Fin m, (∑ a : Fin d, v a * (D j a - μbar a)) ^ 2) / (m : ℝ) := by
          congr 1; refine Finset.sum_congr rfl fun j _ => ?_
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
  have hcov_psd : ∀ v : Fin d → ℝ, 0 ≤ p7Dot v ((sampleCovMat D).mulVec v) := fun v => by
    rw [hcov_quad v]; exact div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) hm_pos.le
  have hcov_sym : (sampleCovMat D)ᵀ = sampleCovMat D := by
    ext a b; simp only [Matrix.transpose_apply, sampleCovMat, Matrix.of_apply]
    congr 1; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  -- Step 2: By (H2), orthogonal decomposition q = ∑_a ⟨q, u_a⟩ u_a + q_⊥ kills ALL cross terms!
  set qPerp : Fin d → ℝ := fun c => q c - ∑ a : Fin r, p7Dot q (U a) * U a c
  have hqPerp_orth : ∀ a : Fin r, p7Dot qPerp (U a) = 0 := (p7_ortho_decomp U hU q).1
  have hspec_lb : ∑ a : Fin r, sigSq a * (p7Dot q (U a)) ^ 2 ≤
      p7Dot q ((sampleCovMat D).mulVec q) := by
    set qPar : Fin d → ℝ := fun c => ∑ a : Fin r, p7Dot q (U a) * U a c
    have hSigqPar : (sampleCovMat D).mulVec qPar =
        fun i => ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * U a i := by
      ext i
      simp only [Matrix.mulVec, dotProduct, qPar]
      calc ∑ j : Fin d, sampleCovMat D i j * ∑ a : Fin r, p7Dot q (U a) * U a j
          = ∑ a : Fin r, p7Dot q (U a) * ((sampleCovMat D).mulVec (U a) i) := by
            have h1 : ∀ j : Fin d, sampleCovMat D i j * ∑ a : Fin r, p7Dot q (U a) * U a j =
                ∑ a : Fin r, p7Dot q (U a) * (sampleCovMat D i j * U a j) := fun j => by
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
            simp_rw [h1]; rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [← Finset.mul_sum]; rfl
        _ = ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * U a i := by
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [hH2_eig a]; ring
    have hcross : p7Dot qPerp ((sampleCovMat D).mulVec qPar) = 0 := by
      rw [hSigqPar]; unfold p7Dot
      calc ∑ i : Fin d, qPerp i * ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * U a i
          = ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * p7Dot qPerp (U a) := by
            have h1 : ∀ i : Fin d, qPerp i * ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * U a i =
                ∑ a : Fin r, (p7Dot q (U a) * sigSq a) * (qPerp i * U a i) := fun i => by
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
            simp_rw [h1]; rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
        _ = 0 := by simp [hqPerp_orth]
    have hpar_quad : p7Dot qPar ((sampleCovMat D).mulVec qPar) =
        ∑ a : Fin r, sigSq a * (p7Dot q (U a)) ^ 2 := by
      rw [hSigqPar]; unfold p7Dot; dsimp only [qPar]
      calc ∑ i : Fin d, (∑ a : Fin r, p7Dot q (U a) * U a i) *
              (∑ b : Fin r, (p7Dot q (U b) * sigSq b) * U b i)
          = ∑ a : Fin r, ∑ b : Fin r,
              (p7Dot q (U a) * (p7Dot q (U b) * sigSq b)) * p7Dot (U a) (U b) := by
            have h1 : ∀ i : Fin d,
                (∑ a : Fin r, p7Dot q (U a) * U a i) *
                  (∑ b : Fin r, (p7Dot q (U b) * sigSq b) * U b i) =
                ∑ a : Fin r, ∑ b : Fin r,
                  (p7Dot q (U a) * (p7Dot q (U b) * sigSq b)) * (U a i * U b i) := fun i => by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun b _ => by ring
            simp_rw [h1]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [← Finset.mul_sum]; rfl
        _ = ∑ a : Fin r, ∑ b : Fin r,
              (p7Dot q (U a) * (p7Dot q (U b) * sigSq b)) * (if a = b then 1 else 0) := by
            refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by rw [hU a b]
        _ = ∑ a : Fin r, sigSq a * (p7Dot q (U a)) ^ 2 := by
            refine Finset.sum_congr rfl fun a _ => ?_; simp; ring
    have hsym_cross : p7Dot qPar ((sampleCovMat D).mulVec qPerp) =
        p7Dot qPerp ((sampleCovMat D).mulVec qPar) := by
      unfold p7Dot
      calc ∑ i : Fin d, qPar i * (sampleCovMat D).mulVec qPerp i
          = ∑ i : Fin d, ∑ j : Fin d, qPar i * (sampleCovMat D i j * qPerp j) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
        _ = ∑ j : Fin d, ∑ i : Fin d, qPerp j * ((sampleCovMat D)ᵀ j i * qPar i) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
            simp only [Matrix.transpose_apply]; ring
        _ = ∑ j : Fin d, qPerp j * (sampleCovMat D).mulVec qPar j := by
            rw [hcov_sym]; refine Finset.sum_congr rfl fun j _ => ?_
            simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
    have hq_eq : q = qPar + qPerp := by ext i; simp only [Pi.add_apply, qPar, qPerp]; ring
    have hsplit : p7Dot q ((sampleCovMat D).mulVec q) =
        p7Dot qPar ((sampleCovMat D).mulVec qPar) +
        p7Dot qPar ((sampleCovMat D).mulVec qPerp) +
        p7Dot qPerp ((sampleCovMat D).mulVec qPar) +
        p7Dot qPerp ((sampleCovMat D).mulVec qPerp) := by
      rw [hq_eq, Matrix.mulVec_add]; unfold p7Dot
      calc ∑ i : Fin d, (qPar i + qPerp i) *
              ((sampleCovMat D).mulVec qPar i + (sampleCovMat D).mulVec qPerp i)
          = ∑ i : Fin d, (qPar i * (sampleCovMat D).mulVec qPar i +
              qPar i * (sampleCovMat D).mulVec qPerp i +
              qPerp i * (sampleCovMat D).mulVec qPar i +
              qPerp i * (sampleCovMat D).mulVec qPerp i) :=
            Finset.sum_congr rfl fun i _ => by ring
        _ = _ := by simp [Finset.sum_add_distrib]
    rw [hsplit, hpar_quad, hsym_cross, hcross]
    linarith [hcov_psd qPerp]
  -- Step 3: Combine Bhatia–Davis with hspec_lb (handling 0/0 := 0 cleanly!)
  set num := ∑ a : Fin r, sigSq a * (p7Dot q (U a)) ^ 2
  have hnum_nn : 0 ≤ num := Finset.sum_nonneg fun a _ => mul_nonneg (hsig_nn a) (sq_nonneg _)
  have hV_eq : p7Dot q ((sampleCovMat D).mulVec q) =
      (∑ j : Fin m, (X j - μ) ^ 2) / (m : ℝ) := by
    rw [hcov_quad q]
    congr 1; refine Finset.sum_congr rfl fun j _ => ?_
    congr 1; unfold X μ p7Dot; rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  have hBD := bhatia_davis_variance_inequality hm X m_min M
    (fun j => Finset.inf'_le X (Finset.mem_univ j))
    (fun j => Finset.le_sup' X (Finset.mem_univ j))
  rw [hμ_eq] at hBD
  have hnum_le_BD : num ≤ (M - μ) * (μ - m_min) :=
    hspec_lb.trans (hV_eq ▸ hBD)
  unfold bhatiaDavisInlierLB
  constructor
  · linarith [div_nonneg hnum_nn hden_nn]
  · by_cases hgap0 : μ - m_min = 0
    · have hnum0 : num = 0 := by nlinarith
      change μ + num / min (1 + μ) AqNorm ≤ M
      rw [hnum0, zero_div, add_zero]
      exact hμ_le_M
    · have hgap_pos : 0 < μ - m_min := lt_of_le_of_ne hgap_nn (Ne.symm hgap0)
      have hden_pos : 0 < min (1 + μ) AqNorm := lt_of_lt_of_le hgap_pos hgap_le_den
      have hdiv_le : num / min (1 + μ) AqNorm ≤ M - μ := by
        calc num / min (1 + μ) AqNorm
            ≤ num / (μ - m_min) := div_le_div_of_nonneg_left hnum_nn hgap_pos hgap_le_den
          _ ≤ M - μ := (div_le_iff₀ hgap_pos).mpr hnum_le_BD
      linarith

theorem single_max_linear_hybrid_impossibility {m d : ℕ}
    (S_clean S_hybrid : Finset (Fin m)) (hSc : S_clean.Nonempty) (hSh : S_hybrid.Nonempty)
    (hsub : S_clean ⊆ S_hybrid) (D : Fin m → Fin d → ℝ) (qPos qNeg : Fin d → ℝ) (α : ℝ) :
    singleMaxLinearDiff S_clean hSc D qPos qNeg α ≤
      singleMaxLinearDiff S_hybrid hSh D qPos qNeg α := by
  unfold singleMaxLinearDiff supportFn
  exact Finset.sup'_mono (fun j => p7Dot (fun c => qPos c - α * qNeg c) (D j)) hsub hSc

theorem dc_maxsim_multi_clause_separation_witness (α : ℝ) (hα : 0 < α) :
    ∃ (D : Fin 2 → Fin 2 → ℝ) (qPos qNeg : Fin 2 → ℝ),
      p7NormSq (D 0) = 1 ∧ p7NormSq (D 1) = 1 ∧ p7NormSq qPos = 1 ∧ p7NormSq qNeg = 1 ∧
      singleMaxLinearDiff {0} (Finset.singleton_nonempty 0) D qPos qNeg α =
        singleMaxLinearDiff Finset.univ Finset.univ_nonempty D qPos qNeg α ∧
      dcScore Finset.univ Finset.univ_nonempty D qPos qNeg α + α =
        dcScore {0} (Finset.singleton_nonempty 0) D qPos qNeg α := by
  refine ⟨![![1, 0], ![0, 1]], ![1, 0], ![0, 1], ?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [p7NormSq, p7Dot, Fin.sum_univ_two]
  · norm_num [p7NormSq, p7Dot, Fin.sum_univ_two]
  · norm_num [p7NormSq, p7Dot, Fin.sum_univ_two]
  · norm_num [p7NormSq, p7Dot, Fin.sum_univ_two]
  · unfold singleMaxLinearDiff supportFn
    have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
    simp only [huniv, Finset.sup'_singleton]
    have h0 : p7Dot (fun c => (![1, 0] : Fin 2 → ℝ) c - α * (![0, 1] : Fin 2 → ℝ) c) ![1, 0] = 1 := by
      simp [p7Dot, Fin.sum_univ_two]
    have h1 : p7Dot (fun c => (![1, 0] : Fin 2 → ℝ) c - α * (![0, 1] : Fin 2 → ℝ) c) ![0, 1] = -α := by
      simp [p7Dot, Fin.sum_univ_two]
    change (p7Dot (fun c => (![1, 0] : Fin 2 → ℝ) c - α * (![0, 1] : Fin 2 → ℝ) c) ![1, 0]) =
      (p7Dot (fun c => (![1, 0] : Fin 2 → ℝ) c - α * (![0, 1] : Fin 2 → ℝ) c) ![1, 0]) ⊔
      (p7Dot (fun c => (![1, 0] : Fin 2 → ℝ) c - α * (![0, 1] : Fin 2 → ℝ) c) ![0, 1])
    rw [h0, h1, sup_eq_left.mpr (by linarith)]
  · unfold dcScore supportFn
    have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
    simp only [huniv, Finset.sup'_singleton]
    have hp0 : p7Dot (![1, 0] : Fin 2 → ℝ) ![1, 0] = 1 := by simp [p7Dot, Fin.sum_univ_two]
    have hp1 : p7Dot (![1, 0] : Fin 2 → ℝ) ![0, 1] = 0 := by simp [p7Dot, Fin.sum_univ_two]
    have hn0 : p7Dot (![0, 1] : Fin 2 → ℝ) ![1, 0] = 0 := by simp [p7Dot, Fin.sum_univ_two]
    have hn1 : p7Dot (![0, 1] : Fin 2 → ℝ) ![0, 1] = 1 := by simp [p7Dot, Fin.sum_univ_two]
    change (p7Dot (![1, 0] : Fin 2 → ℝ) ![1, 0] ⊔ p7Dot (![1, 0] : Fin 2 → ℝ) ![0, 1]) -
        α * (p7Dot (![0, 1] : Fin 2 → ℝ) ![1, 0] ⊔ p7Dot (![0, 1] : Fin 2 → ℝ) ![0, 1]) + α =
      p7Dot (![1, 0] : Fin 2 → ℝ) ![1, 0] - α * p7Dot (![0, 1] : Fin 2 → ℝ) ![1, 0]
    rw [hp0, hp1, hn0, hn1, sup_eq_left.mpr zero_le_one, sup_eq_right.mpr zero_le_one]
    ring

/-! ### Group 4: T2A Thm. 2 & E2 Thms. 1, 4, 6 (Q=4 Coupon-Collector & Bit-Depth Core) -/

theorem coupon_collector_q4_jensen_and_breakeven {N : ℕ} (hN : 0 < N)
    (pD : Fin N → ℝ)
    (nbar r p p_skip p_subvec : ℝ) (hnbar : 0 < nbar) :
    ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 4 ≤ (∑ i : Fin N, (pD i) ^ 4) / (N : ℝ) ∧
    (3 / 5 : ℝ) ^ 4 = (81 / 625 : ℝ) ∧
    1 - (1 - (3 / 5 : ℝ)) ^ 4 = (609 / 625 : ℝ) ∧
    ((1 + r + p) / 4 + (1 - p_skip) * nbar / 4 < nbar / 4 ↔ (1 + r + p) / nbar < p_skip) ∧
    ((1 + r + p) / 4 + (1 - p_subvec) * nbar < nbar / 4 ↔
      3 / 4 + (1 + r + p) / (4 * nbar) < p_subvec) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by positivity
  have hcs1 : ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 2 ≤ (∑ i : Fin N, (pD i) ^ 2) / (N : ℝ) := by
    have h := p7_sum_mul_sq_le (Finset.univ : Finset (Fin N)) pD (fun _ => 1)
    simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul] at h
    rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hN_pos) hN_pos]
    nlinarith
  have hcs2 : ((∑ i : Fin N, (pD i) ^ 2) / (N : ℝ)) ^ 2 ≤ (∑ i : Fin N, (pD i) ^ 4) / (N : ℝ) := by
    have h := p7_sum_mul_sq_le (Finset.univ : Finset (Fin N)) (fun i => (pD i) ^ 2) (fun _ => 1)
    simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul] at h
    have hpow4 : (∑ i : Fin N, ((pD i) ^ 2) ^ 2) = ∑ i : Fin N, (pD i) ^ 4 :=
      Finset.sum_congr rfl fun i _ => by ring
    rw [hpow4] at h
    rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hN_pos) hN_pos]
    nlinarith
  have hjensen : ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 4 ≤ (∑ i : Fin N, (pD i) ^ 4) / (N : ℝ) := by
    have hnn : 0 ≤ ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 2 := sq_nonneg _
    have hpow : ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 4 =
        (((∑ i : Fin N, pD i) / (N : ℝ)) ^ 2) ^ 2 := by ring
    rw [hpow]
    exact (pow_le_pow_left₀ hnn hcs1 2).trans hcs2
  refine ⟨hjensen, by norm_num, by norm_num, ?_, ?_⟩
  · rw [div_lt_iff₀ hnbar]
    constructor <;> intro h <;> linarith
  · have h4n : 0 < 4 * nbar := by positivity
    constructor
    · intro h
      have h1 : (1 + r + p) < (4 * p_subvec - 3) * nbar := by linarith
      have h2 : (1 + r + p) / (4 * nbar) < p_subvec - 3 / 4 := by
        rw [div_lt_iff₀ h4n]; linarith
      linarith
    · intro h
      have h1 : (1 + r + p) / (4 * nbar) < p_subvec - 3 / 4 := by linarith
      rw [div_lt_iff₀ h4n] at h1
      linarith

theorem spherical_centroid_norm_variance_and_shortfall {m d : ℕ} (hm : 0 < m)
    (D : Fin m → Fin d → ℝ) (hunit : ∀ j : Fin m, p7NormSq (D j) = 1) :
    p7NormSq (sampleMeanVec D) =
      1 - (∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ) ∧
    (∑ j : Fin m, (1 - p7Dot (D j) (sampleMeanVec D))) / (m : ℝ) =
      (∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ) ∧
    (0 < p7Norm (sampleMeanVec D) →
      1 - p7Norm (sampleMeanVec D) =
        ((∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ)) /
          (1 + p7Norm (sampleMeanVec D)) ∧
      ((∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ)) / 2 ≤
        1 - p7Norm (sampleMeanVec D) ∧
      1 - p7Norm (sampleMeanVec D) ≤
        (∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ)) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by positivity
  set μ := sampleMeanVec D
  have hsum_dot : (∑ j : Fin m, p7Dot (D j) μ) / (m : ℝ) = p7NormSq μ := by
    unfold p7NormSq p7Dot
    rw [Finset.sum_comm, p7_sum_div]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← Finset.sum_mul]
    dsimp only [μ, sampleMeanVec]; ring
  have hsig_eq : (∑ j : Fin m, p7NormSq (fun c => D j c - μ c)) / (m : ℝ) = 1 - p7NormSq μ := by
    have hpt : ∀ j : Fin m, p7NormSq (fun c => D j c - μ c) =
        1 - 2 * p7Dot (D j) μ + p7NormSq μ := by
      intro j; unfold p7NormSq p7Dot
      calc ∑ c : Fin d, (D j c - μ c) * (D j c - μ c)
          = p7NormSq (D j) - 2 * p7Dot (D j) μ + p7NormSq μ := by
            unfold p7NormSq p7Dot
            rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun c _ => ?_; ring
        _ = 1 - 2 * p7Dot (D j) μ + p7NormSq μ := by rw [hunit j]
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    have hdot_m : ∑ j : Fin m, p7Dot (D j) μ = (m : ℝ) * p7NormSq μ := by
      rw [← hsum_dot]; field_simp [hm_pos.ne']
    rw [hdot_m]
    field_simp [hm_pos.ne']; ring
  have hnv : p7NormSq μ = 1 - (∑ j : Fin m, p7NormSq (fun c => D j c - μ c)) / (m : ℝ) := by
    linarith
  have hsf : (∑ j : Fin m, (1 - p7Dot (D j) μ)) / (m : ℝ) =
      (∑ j : Fin m, p7NormSq (fun c => D j c - μ c)) / (m : ℝ) := by
    rw [hsig_eq, Finset.sum_sub_distrib, sub_div, hsum_dot]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    rw [div_self hm_pos.ne']
  refine ⟨hnv, hsf, ?_⟩
  intro hμ_pos
  set σ2 := (∑ j : Fin m, p7NormSq (fun c => D j c - μ c)) / (m : ℝ)
  have hσ2_nn : 0 ≤ σ2 := div_nonneg (Finset.sum_nonneg fun _ _ => p7NormSq_nonneg _) hm_pos.le
  have hμ_le1 : p7Norm μ ≤ 1 := by
    have hsq_le : p7NormSq μ ≤ 1 := by linarith
    calc p7Norm μ = Real.sqrt (p7NormSq μ) := rfl
      _ ≤ Real.sqrt 1 := Real.sqrt_le_sqrt hsq_le
      _ = 1 := Real.sqrt_one
  have hid : 1 - p7Norm μ = σ2 / (1 + p7Norm μ) := by
    have h1p : 0 < 1 + p7Norm μ := by linarith
    rw [eq_div_iff h1p.ne']
    have hsq : (p7Norm μ) ^ 2 = 1 - σ2 := by rw [p7Norm_sq]; exact hnv
    nlinarith
  refine ⟨hid, ?_, ?_⟩
  · rw [hid]
    exact div_le_div_of_nonneg_left hσ2_nn (by linarith) (by linarith)
  · rw [hid]
    exact div_le_self hσ2_nn (by linarith)

theorem popoviciu_spectral_coreset_wall {m : ℕ} (hm : 0 < m)
    (z : Fin m → ℝ) (hmean : ∑ j : Fin m, z j = 0)
    (mPos mNeg cShift : ℝ)
    (hupper : ∀ j : Fin m, z j ≤ mPos) (hlower : ∀ j : Fin m, -mNeg ≤ z j) :
    (∑ j : Fin m, (z j) ^ 2) / (m : ℝ) ≤ mPos * mNeg ∧
    mPos * mNeg ≤ ((mPos + mNeg) / 2) ^ 2 ∧
    (mPos + mNeg) / 2 ≤ max (mPos - cShift) (mNeg + cShift) := by
  have hbd := bhatia_davis_variance_inequality hm z (-mNeg) mPos hlower hupper
  rw [hmean, zero_div] at hbd
  simp only [sub_zero, zero_sub, neg_neg] at hbd
  refine ⟨hbd, ?_, ?_⟩
  · nlinarith [sq_nonneg (mPos - mNeg)]
  · have h1 := le_max_left (mPos - cShift) (mNeg + cShift)
    have h2 := le_max_right (mPos - cShift) (mNeg + cShift)
    linarith

theorem shifted_lp_self_support_monotone_submodular {n : ℕ} (C : ℝ)
    (L : Fin n → Fin n → ℝ) (hL : ∀ i j, L i j ≤ C)
    (A B : Finset (Fin n)) (hAB : A ⊆ B) (x : Fin n) :
    0 ≤ shiftedGain C L (insert x B) - shiftedGain C L B ∧
    shiftedGain C L (insert x B) - shiftedGain C L B ≤
      shiftedGain C L (insert x A) - shiftedGain C L A := by
  have hgain_nn : ∀ i j : Fin n, 0 ≤ C - L i j := fun i j => sub_nonneg.mpr (hL i j)
  have hterm : ∀ (S : Finset (Fin n)) (i : Fin n),
      let val := fun T : Finset (Fin n) =>
        if h : T.Nonempty then T.sup' h (fun s => C - L i s) else 0
      0 ≤ val (insert x S) - val S := by
    intro S i; dsimp only
    by_cases hS : S.Nonempty
    · simp only [Finset.insert_nonempty x S, hS, ↓reduceDIte]
      have hle : S.sup' hS (fun s => C - L i s) ≤
          (insert x S).sup' (Finset.insert_nonempty x S) (fun s => C - L i s) :=
        Finset.sup'_mono (fun s => C - L i s) (Finset.subset_insert x S) hS
      linarith
    · simp only [Finset.insert_nonempty x S, hS, ↓reduceDIte, sub_zero]
      exact (hgain_nn i x).trans
        (Finset.le_sup' (fun s => C - L i s) (Finset.mem_insert_self x S))
  have hval_sum : ∀ S : Finset (Fin n),
      shiftedGain C L S = ∑ i : Fin n,
        (if h : S.Nonempty then S.sup' h (fun s => C - L i s) else 0) := by
    intro S; unfold shiftedGain
    by_cases hS : S.Nonempty
    · simp only [hS, ↓reduceDIte]
    · simp only [hS, ↓reduceDIte, Finset.sum_const_zero]
  rw [hval_sum (insert x B), hval_sum B, hval_sum (insert x A), hval_sum A,
      ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  constructor
  · exact Finset.sum_nonneg fun i _ => hterm B i
  · refine Finset.sum_le_sum fun i _ => ?_
    set gx := C - L i x
    by_cases hA : A.Nonempty
    · have hB : B.Nonempty := hA.mono hAB
      simp only [Finset.insert_nonempty x B, hB, Finset.insert_nonempty x A, hA, ↓reduceDIte]
      have hsupA : (insert x A).sup' (Finset.insert_nonempty x A) (fun s => C - L i s) =
          max gx (A.sup' hA (fun s => C - L i s)) :=
        Finset.sup'_insert hA (fun s => C - L i s)
      have hsupB : (insert x B).sup' (Finset.insert_nonempty x B) (fun s => C - L i s) =
          max gx (B.sup' hB (fun s => C - L i s)) :=
        Finset.sup'_insert hB (fun s => C - L i s)
      have hAB_le : A.sup' hA (fun s => C - L i s) ≤ B.sup' hB (fun s => C - L i s) :=
        Finset.sup'_mono (fun s => C - L i s) hAB hA
      rw [hsupA, hsupB]
      rcases le_total gx (A.sup' hA (fun s => C - L i s)) with h1 | h1
      · rw [max_eq_right h1, max_eq_right (h1.trans hAB_le)]; linarith
      · rw [max_eq_left h1]
        rcases le_total gx (B.sup' hB (fun s => C - L i s)) with h2 | h2
        · rw [max_eq_right h2]; linarith
        · rw [max_eq_left h2]; linarith
    · have hA_empty : A = ∅ := Finset.not_nonempty_iff_eq_empty.mp hA
      simp only [Finset.insert_nonempty x A, hA, ↓reduceDIte, sub_zero]
      have hAx : (insert x A).sup' (Finset.insert_nonempty x A) (fun s => C - L i s) = gx := by
        subst hA_empty; simp [gx]
      rw [hAx]
      by_cases hB : B.Nonempty
      · simp only [Finset.insert_nonempty x B, hB, ↓reduceDIte]
        rw [Finset.sup'_insert hB]
        have hB_nn : 0 ≤ B.sup' hB (fun s => C - L i s) := by
          rcases hB with ⟨b, hb⟩
          exact (hgain_nn i b).trans (Finset.le_sup' (fun s => C - L i s) hb)
        rcases le_total gx (B.sup' hB (fun s => C - L i s)) with h1 | h1
        · rw [sup_eq_right.mpr h1]; linarith [hgain_nn i x]
        · rw [sup_eq_left.mpr h1]; linarith
      · simp only [Finset.insert_nonempty x B, hB, ↓reduceDIte, sub_zero]
        have hB_empty : B = ∅ := Finset.not_nonempty_iff_eq_empty.mp hB
        subst hB_empty; simp [gx]
