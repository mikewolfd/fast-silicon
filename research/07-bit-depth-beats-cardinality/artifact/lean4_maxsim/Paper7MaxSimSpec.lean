/-
  Paper7MaxSimSpec.lean
  =====================
  Frozen challenge signatures for Paper #7 (`MaxSim`, `.vpack`, Min-Trace Ellipsoids,
  INT8 Quantized-Frame Re-Enclosure, Patched Thm. 4.2(3) Bhatia–Davis Bound, `DC-MaxSim`,
  Q=4 Coupon-Collector Roofline, and Bit-Depth vs Cardinality core inequalities).

  Matches `Paper7MaxSimProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper7MaxSimDefs

open scoped BigOperators Matrix

/-! ### Group 1: E1 Thms. 1–2 & T2A Thms. 1, 1.3, 1.4, Prop. 1.1 (Spherical-Cap & Ellipsoids) -/

theorem spherical_cap_chord_identities (α : ℝ) :
    Real.cos α = 1 - (2 * Real.sin (α / 2)) ^ 2 / 2 ∧
    (Real.sin α) ^ 2 = (2 * Real.sin (α / 2)) ^ 2 * (1 - (2 * Real.sin (α / 2)) ^ 2 / 4) := by sorry

theorem spherical_cap_maxsim_upper_bound {d : ℕ} (q c v : Fin d → ℝ) (α : ℝ)
    (hq : p7NormSq q = 1) (hc : p7NormSq c = 1) (hv : p7NormSq v = 1)
    (hα0 : 0 ≤ α) (hαπ : α ≤ Real.pi)
    (hcap : Real.cos α ≤ p7Dot c v) :
    p7Dot q v ≤ sphericalCapUB (p7Dot q c) α := by sorry

theorem spherical_cap_zero_sqrt_predicate_iff (s α τ : ℝ)
    (hs1 : -1 ≤ s) (hs2 : s ≤ 1) (hα0 : 0 ≤ α) (hαπ : α ≤ Real.pi) (hτ : τ ≤ 1) :
    sphericalCapUB s α < τ ↔
      s < Real.cos α ∧ 0 < τ - s * Real.cos α ∧
      (1 - s ^ 2) * (Real.sin α) ^ 2 < (τ - s * Real.cos α) ^ 2 := by sorry

theorem spherical_cap_dominates_all_euclidean_balls (ρ θ α : ℝ) :
    (1 + ρ ^ 2 - 2 * ρ * Real.cos α) - (ρ * Real.cos θ - Real.cos (θ - α)) ^ 2 =
      (ρ * Real.sin θ - Real.sin (θ - α)) ^ 2 ∧
    0 ≤ (1 + ρ ^ 2 - 2 * ρ * Real.cos α) - (ρ * Real.cos θ - Real.cos (θ - α)) ^ 2 ∧
    (0 < Real.sin θ →
      (1 + (Real.sin (θ - α) / Real.sin θ) ^ 2 -
        2 * (Real.sin (θ - α) / Real.sin θ) * Real.cos α) -
      ((Real.sin (θ - α) / Real.sin θ) * Real.cos θ - Real.cos (θ - α)) ^ 2 = 0) := by sorry

theorem ellipsoid_support_bound_sound {r d : ℕ}
    (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μ dj q : Fin d → ℝ) (hq : p7NormSq q = 1) (hdj : p7NormSq dj = 1)
    (hE1 : mahalanobisSq U lam rhoPerp μ dj ≤ 1) :
    p7Dot q dj ≤ min 1 (p7Dot q μ + ellipsoidRadius U lam rhoPerp q) := by sorry

theorem naive_box_semi_axis_unsound_witness :
    ∃ (d1 d2 u1 q : Fin 3 → ℝ),
      p7NormSq d1 = 1 ∧ p7NormSq d2 = 1 ∧ p7NormSq u1 = 1 ∧ p7NormSq q = 1 ∧
      max (|p7Dot d1 u1|) (|p7Dot d2 u1|) = 1 / Real.sqrt 2 ∧
      max (p7Norm (fun c => d1 c - p7Dot d1 u1 * u1 c))
          (p7Norm (fun c => d2 c - p7Dot d2 u1 * u1 c)) = 1 / Real.sqrt 2 ∧
      Real.sqrt ((1 / Real.sqrt 2) ^ 2 * (p7Dot q u1) ^ 2 +
        (1 / Real.sqrt 2) ^ 2 * (1 - (p7Dot q u1) ^ 2)) < max (p7Dot q d1) (p7Dot q d2) := by sorry

theorem min_trace_ellipsoid_duality_and_kkt {m K : ℕ}
    (c : Fin K → ℝ) (hc : ∀ k : Fin K, 0 < c k)
    (P : Fin m → Fin K → ℝ) (hP : ∀ j k, 0 ≤ P j k)
    (p : Fin m → ℝ) (hp_nn : ∀ j, 0 ≤ p j) (hp_sum : ∑ j : Fin m, p j = 1)
    (s : Fin K → ℝ) (hs_pos : ∀ k, 0 < s k)
    (hs_feas : ∀ j : Fin m, (∑ k : Fin K, P j k / s k) ≤ 1) :
    (minTraceDualF c P p) ^ 2 ≤ ∑ k : Fin K, c k * s k ∧
    (∑ k : Fin K, c k * minTracePrimalS c P p k) = (minTraceDualF c P p) ^ 2 := by sorry

theorem peeled_subspace_oracle_dominates_ellipsoid {r d : ℕ}
    (U : Fin r → Fin d → ℝ) (hU : IsOrthonormalFrame U)
    (lam : Fin r → ℝ) (hlam : ∀ a : Fin r, 0 < lam a)
    (rhoPerp : ℝ) (hrho : 0 < rhoPerp)
    (μ dj q : Fin d → ℝ) (hq : p7NormSq q = 1)
    (hE1 : mahalanobisSq U lam rhoPerp μ dj ≤ 1) :
    p7Dot q dj ≤ oracleInlierBound U μ dj q ∧
    oracleInlierBound U μ dj q ≤ p7Dot q μ + ellipsoidRadius U lam rhoPerp q := by sorry

/-! ### Group 2: T2A Thm. 1.5 (INT8 / FP16 Quantized-Frame Re-Enclosure) -/

theorem gram_le_one_inv_ge_one {r : ℕ}
    (G Ginv : Matrix (Fin r) (Fin r) ℝ)
    (hGsym : Gᵀ = G) (hGinv : G * Ginv = 1)
    (hGpsd : ∀ x : Fin r → ℝ, 0 ≤ p7Dot x (G.mulVec x))
    (hGle1 : ∀ x : Fin r → ℝ, p7Dot x (G.mulVec x) ≤ p7NormSq x)
    (y : Fin r → ℝ) :
    p7NormSq y ≤ p7Dot y (Ginv.mulVec y) := by sorry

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
         rhoPerp ^ 2 * (1 - p7NormSq (Ubarᵀ.mulVec q))) := by sorry

/-! ### Group 3: T2A Patched Thm. 4.2(2)–(4) (DC Envelopes, Bhatia–Davis & Multi-Clause Separation) -/

theorem dc_sound_envelopes_and_unsound_trap (hPos hNeg LPos UPos LNeg UNeg α : ℝ)
    (hα : 0 < α) (hLPos : LPos ≤ hPos) (hUPos : hPos ≤ UPos)
    (hLNeg : LNeg ≤ hNeg) (hUNeg : hNeg ≤ UNeg) :
    LPos - α * UNeg ≤ hPos - α * hNeg ∧
    hPos - α * hNeg ≤ UPos - α * LNeg ∧
    (∃ hP hN UP UN : ℝ, hP ≤ UP ∧ hN < UN ∧ UP - α * UN < hP - α * hN) := by sorry

theorem bhatia_davis_variance_inequality {m : ℕ} (hm : 0 < m)
    (X : Fin m → ℝ) (m_min M : ℝ)
    (hmin : ∀ j : Fin m, m_min ≤ X j) (hmax : ∀ j : Fin m, X j ≤ M) :
    (∑ j : Fin m, (X j - (∑ i : Fin m, X i) / (m : ℝ)) ^ 2) / (m : ℝ) ≤
      (M - (∑ i : Fin m, X i) / (m : ℝ)) * ((∑ i : Fin m, X i) / (m : ℝ) - m_min) := by sorry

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
      supportFn Finset.univ (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hm)) D q := by sorry

theorem single_max_linear_hybrid_impossibility {m d : ℕ}
    (S_clean S_hybrid : Finset (Fin m)) (hSc : S_clean.Nonempty) (hSh : S_hybrid.Nonempty)
    (hsub : S_clean ⊆ S_hybrid) (D : Fin m → Fin d → ℝ) (qPos qNeg : Fin d → ℝ) (α : ℝ) :
    singleMaxLinearDiff S_clean hSc D qPos qNeg α ≤
      singleMaxLinearDiff S_hybrid hSh D qPos qNeg α := by sorry

theorem dc_maxsim_multi_clause_separation_witness (α : ℝ) (hα : 0 < α) :
    ∃ (D : Fin 2 → Fin 2 → ℝ) (qPos qNeg : Fin 2 → ℝ),
      p7NormSq (D 0) = 1 ∧ p7NormSq (D 1) = 1 ∧ p7NormSq qPos = 1 ∧ p7NormSq qNeg = 1 ∧
      singleMaxLinearDiff {0} (Finset.singleton_nonempty 0) D qPos qNeg α =
        singleMaxLinearDiff Finset.univ Finset.univ_nonempty D qPos qNeg α ∧
      dcScore Finset.univ Finset.univ_nonempty D qPos qNeg α + α =
        dcScore {0} (Finset.singleton_nonempty 0) D qPos qNeg α := by sorry

/-! ### Group 4: T2A Thm. 2 & E2 Thms. 1, 4, 6 (Q=4 Coupon-Collector & Bit-Depth Core) -/

theorem coupon_collector_q4_jensen_and_breakeven {N : ℕ} (hN : 0 < N)
    (pD : Fin N → ℝ)
    (nbar r p p_skip p_subvec : ℝ) (hnbar : 0 < nbar) :
    ((∑ i : Fin N, pD i) / (N : ℝ)) ^ 4 ≤ (∑ i : Fin N, (pD i) ^ 4) / (N : ℝ) ∧
    (3 / 5 : ℝ) ^ 4 = (81 / 625 : ℝ) ∧
    1 - (1 - (3 / 5 : ℝ)) ^ 4 = (609 / 625 : ℝ) ∧
    ((1 + r + p) / 4 + (1 - p_skip) * nbar / 4 < nbar / 4 ↔ (1 + r + p) / nbar < p_skip) ∧
    ((1 + r + p) / 4 + (1 - p_subvec) * nbar < nbar / 4 ↔
      3 / 4 + (1 + r + p) / (4 * nbar) < p_subvec) := by sorry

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
        (∑ j : Fin m, p7NormSq (fun c => D j c - sampleMeanVec D c)) / (m : ℝ)) := by sorry

theorem popoviciu_spectral_coreset_wall {m : ℕ} (hm : 0 < m)
    (z : Fin m → ℝ) (hmean : ∑ j : Fin m, z j = 0)
    (mPos mNeg cShift : ℝ)
    (hupper : ∀ j : Fin m, z j ≤ mPos) (hlower : ∀ j : Fin m, -mNeg ≤ z j) :
    (∑ j : Fin m, (z j) ^ 2) / (m : ℝ) ≤ mPos * mNeg ∧
    mPos * mNeg ≤ ((mPos + mNeg) / 2) ^ 2 ∧
    (mPos + mNeg) / 2 ≤ max (mPos - cShift) (mNeg + cShift) := by sorry

theorem shifted_lp_self_support_monotone_submodular {n : ℕ} (C : ℝ)
    (L : Fin n → Fin n → ℝ) (hL : ∀ i j, L i j ≤ C)
    (A B : Finset (Fin n)) (hAB : A ⊆ B) (x : Fin n) :
    0 ≤ shiftedGain C L (insert x B) - shiftedGain C L B ∧
    shiftedGain C L (insert x B) - shiftedGain C L B ≤
      shiftedGain C L (insert x A) - shiftedGain C L A := by sorry
