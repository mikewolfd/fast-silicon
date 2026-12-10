/-
  Paper4BarriersSpec.lean
  =======================
  Frozen challenge signatures for Paper #4 32D Algebraic Barriers
  (`scratch/thm_4a_32d_zador/PROOF_THEOREM_4A.md`):
    - Theorem 4A.1 (two-half duality, w=3/4/5 flip cost lemmas, pure w ≤ 4 bound ≤ 28,
      pure-ℚ sharpened w₃ + w₅ certificate for L_5 and L_5^(x^5))
    - Theorem 4A.3(1) (proper-sublattice sphere-bound floor)
    - Theorem 4A.3(2) (Griesmer trellis midpoint & universal 16+16 sequential fiber floor)
    - Theorem 4A.3(3) (Aut(L)-symmetrization dominance for W2 second-moment kernels)
    - Theorem 4A.3(5) (Markov–Krein odd-moment collapse & 3-ball → 2-ball collapse)

  Matches `Paper4BarriersProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper4BarriersDefs

open scoped BigOperators Polynomial

/-! ### Group 1: Theorem 4A.1 (Covering-Radius Tightening & Pure-ℚ Certificate) -/

theorem two_half_duality_sum_le_16 (X : Fin 32 → ℝ) (hX : ∀ i : Fin 32, |X i| ≤ 2) :
    (∀ i : Fin 32, halfDist0 (X i) + halfDist1 (X i) = 1) ∧
    (∀ i : Fin 32, 0 ≤ halfDist0 (X i) ∧ halfDist0 (X i) ≤ 1) ∧
    (∀ i : Fin 32, 0 ≤ halfDist1 (X i) ∧ halfDist1 (X i) ≤ 1) ∧
    min (∑ i : Fin 32, halfDist0 (X i)) (∑ i : Fin 32, halfDist1 (X i)) ≤ 16 := by sorry

theorem flip_cost_lemmas_w3_w4_w5 (z1 z2 z3 z4 z5 : ℝ)
    (h0 : 0 ≤ z1) (h12 : z1 ≤ z2) (h23 : z2 ≤ z3) (h34 : z3 ≤ z4) (h45 : z4 ≤ z5) (h5 : z5 ≤ 1) :
    z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ 3 * (z2 + z3 - z1) ^ 2 ∧
    flipCost3 z1 z2 z3 ≤ 12 - (4 / Real.sqrt 3) * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) ∧
    z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 ≤ (z2 + z3 + z4 - z1) ^ 2 ∧
    flipCost4 z1 z2 z3 z4 ≤ 16 - 4 * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2) ∧
    flipCost5 z1 z2 z3 z4 z5 ≤ 20 - (12 / 5 : ℝ) * (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 + z5 ^ 2) := by sorry

theorem thm_4a1_pure_w4_covering_radius_le_28 (Z : Fin 32 → ℝ) (Zmax : ℝ)
    (hZ0 : ∀ i : Fin 32, 0 ≤ Z i) (hZmax : ∀ i : Fin 32, Z i ≤ Zmax) (hZmax1 : Zmax ≤ 1)
    (hsum : ∑ i : Fin 32, Z i ≤ 16) :
    (∑ i : Fin 32, (Z i) ^ 2) ≤ 16 * Zmax ∧
    (∑ i : Fin 32, (Z i) ^ 2) + (16 - 8 * Zmax) ≤ 24 ∧
    (∀ z1 : ℝ, 0 ≤ z1 → z1 ≤ 1 → (∑ i : Fin 32, (Z i) ^ 2) + 4 + 4 * z1 ≤ 24) ∧
    (∀ z1 z2 : ℝ, 0 ≤ z1 → z1 ≤ z2 → z2 ≤ 1 →
      (∑ i : Fin 32, (Z i) ^ 2) + 8 - 4 * (z2 - z1) ≤ 24) ∧
    (∀ z1 z2 z3 : ℝ, 0 ≤ z1 → z1 ≤ z2 → z2 ≤ z3 →
      (∑ i : Fin 32, (Z i) ^ 2) + flipCost3 z1 z2 z3 ≤ 28) ∧
    (∑ i : Fin 32, (Z i) ^ 2) + 16 - 4 * Real.sqrt ((∑ i : Fin 32, (Z i) ^ 2) / 8) ≤
      32 - 4 * Real.sqrt 2 ∧
    32 - 4 * Real.sqrt 2 < 28 := by sorry

theorem thm_4a1_sharpened_pure_q_certificate (a B q1 q2 : ℝ)
    (ha : 0 < a) (ha1 : a ≤ 1) (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hsum : q1 + q2 ≤ 16)
    (hB28 : B ≤ 28)
    (hcert : 36 - 16 * a + a * ((15 / 16 : ℝ) * (28 - B) ^ 2) ≤ B) :
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - a) * q2) ≤ B := by sorry

theorem thm_4a1_l5_and_ns_pure_q_bounds (q1 q2 : ℝ)
    (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hsum : q1 + q2 ≤ 16) :
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - (9 / 16 : ℝ)) * q2) ≤ B_gold_cert ∧
    32 - 4 * Real.sqrt 2 ≤ B_gold_cert ∧
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - (108 / 185 : ℝ)) * q2) ≤ B_ns_cert ∧
    32 - 4 * Real.sqrt 2 ≤ B_ns_cert := by sorry

/-! ### Group 2: Theorem 4A.3(1)–(2) (Proper Sublattice & 16+16 Sequential Projection-Fiber Floors) -/

theorem thm_4a3_proper_sublattice_floor (m : ℕ) (hm : 2 ≤ m) (G_sub G_B32 : ℝ)
    (hB : 0 < G_B32) (hsp : G_B32 ≤ G_sub) :
    (2 : ℝ) ^ (1 / 16 : ℝ) * G_B32 ≤ (m : ℝ) ^ (1 / 16 : ℝ) * G_sub := by sorry

theorem thm_4a3_griesmer_trellis_and_seq16_floor (d_past d_fut : ℕ) (G_B16 : ℝ)
    (hpast : d_past ≤ 1) (hfut : d_fut ≤ 1) (hG : 0 < G_B16)
    (e_fut : ℝ) (hefut : 27 ≤ e_fut) :
    9 ≤ 11 - d_past - d_fut ∧
    (1 / 2 : ℝ) * G_B16 *
      ((2 : ℝ) ^ ((43 - e_fut) / 8) + (2 : ℝ) ^ (e_fut / 8)) / (2 : ℝ) ^ (43 / 16 : ℝ) =
      G_B16 * Real.cosh ((e_fut - 43 / 2) * Real.log 2 / 8) ∧
    G_B16 * Real.cosh (11 * Real.log 2 / 16) ≤
      G_B16 * Real.cosh ((e_fut - 43 / 2) * Real.log 2 / 8) := by sorry

/-! ### Group 3: Theorem 4A.3(3) (Aut(L)-Symmetrization Dominance for W2 Kernels) -/

theorem aut_symmetrization_w2_dominance {M N : ℕ} (hM : 0 < M)
    (w : Fin N → ℝ) (hw : ∀ y : Fin N, 0 ≤ w y)
    (S : Fin M → Fin N → ℝ) (I E2 : ℝ)
    (hE2_eq : ∀ g : Fin M, weightedSecondMoment w (S g) = E2)
    (hpos : 0 < weightedSecondMoment w (orbitAvgKernel S)) :
    weightedSecondMoment w (orbitAvgKernel S) ≤ E2 ∧
    I ^ 2 / E2 ≤ I ^ 2 / weightedSecondMoment w (orbitAvgKernel S) := by sorry

/-! ### Group 4: Theorem 4A.3(5) (Markov–Krein Odd-Moment / 3-Ball Collapse) -/

theorem markov_krein_odd_moment_collapse (q : Polynomial ℝ) (d : ℕ)
    (hdeg : q.natDegree = 2 * d + 1)
    (hq0 : q.eval 0 = 1)
    (hnn : ∀ n : ℕ, 0 ≤ q.eval (n : ℝ)) :
    ∃ (α : ℝ) (r : Polynomial ℝ),
      0 < α ∧
      r.natDegree = 2 * d ∧
      r.eval 0 = 1 ∧
      q = (1 + Polynomial.C α * Polynomial.X) * r ∧
      (∀ n : ℕ, 0 ≤ r.eval (n : ℝ) ∧ r.eval (n : ℝ) ≤ q.eval (n : ℝ)) := by sorry

theorem markov_krein_3ball_collapses_to_2ball {K : ℕ}
    (p : Fin K → ℝ) (hp : ∀ i : Fin K, 0 ≤ p i)
    (cnt : Fin K → ℕ) (q : Polynomial ℝ)
    (hdeg : q.natDegree = 3)
    (hq0 : q.eval 0 = 1)
    (hnn : ∀ n : ℕ, 0 ≤ q.eval (n : ℝ)) :
    ∃ r : Polynomial ℝ,
      r.natDegree = 2 ∧
      r.eval 0 = 1 ∧
      (∀ n : ℕ, 0 ≤ r.eval (n : ℝ)) ∧
      (∑ i : Fin K, p i * (1 - q.eval (cnt i : ℝ))) ≤
        (∑ i : Fin K, p i * (1 - r.eval (cnt i : ℝ))) := by sorry
