/-
  Paper4BarriersProofs.lean
  =========================
  Pure-kernel Lean 4.36 machine-checked proofs for all 10 frozen theorems in
  `Paper4BarriersSpec.lean` (Paper #4 32D Algebraic Barriers).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper4BarriersDefs
import Mathlib.Topology.Algebra.Polynomial

open scoped BigOperators Polynomial

private lemma p4_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Group 1: Theorem 4A.1 (Covering-Radius Tightening & Pure-ℚ Certificate) -/

theorem two_half_duality_sum_le_16 (X : Fin 32 → ℝ) (hX : ∀ i : Fin 32, |X i| ≤ 2) :
    (∀ i : Fin 32, halfDist0 (X i) + halfDist1 (X i) = 1) ∧
    (∀ i : Fin 32, 0 ≤ halfDist0 (X i) ∧ halfDist0 (X i) ≤ 1) ∧
    (∀ i : Fin 32, 0 ≤ halfDist1 (X i) ∧ halfDist1 (X i) ≤ 1) ∧
    min (∑ i : Fin 32, halfDist0 (X i)) (∑ i : Fin 32, halfDist1 (X i)) ≤ 16 := by
  have hsum1 : ∀ i : Fin 32, halfDist0 (X i) + halfDist1 (X i) = 1 := by
    intro i; unfold halfDist0 halfDist1
    set a := |X i|
    have ha0 : 0 ≤ a := abs_nonneg _
    have ha2 : a ≤ 2 := hX i
    rcases le_total a 1 with h | h
    · rw [min_eq_left (by linarith), abs_of_nonpos (by linarith)]; ring
    · rw [min_eq_right (by linarith), abs_of_nonneg (by linarith)]; ring
  have h0_bounds : ∀ i : Fin 32, 0 ≤ halfDist0 (X i) ∧ halfDist0 (X i) ≤ 1 := by
    intro i; unfold halfDist0
    have ha0 : 0 ≤ |X i| := abs_nonneg _
    have ha2 : |X i| ≤ 2 := hX i
    refine ⟨le_min ha0 (by linarith), ?_⟩
    rcases le_total |X i| 1 with h | h
    · exact (min_le_left _ _).trans h
    · exact (min_le_right _ _).trans (by linarith)
  have h1_bounds : ∀ i : Fin 32, 0 ≤ halfDist1 (X i) ∧ halfDist1 (X i) ≤ 1 := by
    intro i
    have h0 := h0_bounds i
    have hs := hsum1 i
    exact ⟨by linarith, by linarith⟩
  have htot : (∑ i : Fin 32, halfDist0 (X i)) + (∑ i : Fin 32, halfDist1 (X i)) = 32 := by
    rw [← Finset.sum_add_distrib]
    have : ∑ i : Fin 32, (halfDist0 (X i) + halfDist1 (X i)) = ∑ _i : Fin 32, (1 : ℝ) :=
      Finset.sum_congr rfl fun i _ => hsum1 i
    rw [this]; norm_num
  refine ⟨hsum1, h0_bounds, h1_bounds, ?_⟩
  rcases le_total (∑ i : Fin 32, halfDist0 (X i)) (∑ i : Fin 32, halfDist1 (X i)) with h | h
  · rw [min_eq_left h]; linarith
  · rw [min_eq_right h]; linarith

theorem flip_cost_lemmas_w3_w4_w5 (z1 z2 z3 z4 z5 : ℝ)
    (h0 : 0 ≤ z1) (h12 : z1 ≤ z2) (h23 : z2 ≤ z3) (h34 : z3 ≤ z4) (h45 : z4 ≤ z5) (h5 : z5 ≤ 1) :
    z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ 3 * (z2 + z3 - z1) ^ 2 ∧
    flipCost3 z1 z2 z3 ≤ 12 - (4 / Real.sqrt 3) * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) ∧
    z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 ≤ (z2 + z3 + z4 - z1) ^ 2 ∧
    flipCost4 z1 z2 z3 z4 ≤ 16 - 4 * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2) ∧
    flipCost5 z1 z2 z3 z4 z5 ≤ 20 - (12 / 5 : ℝ) * (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 + z5 ^ 2) := by
  have hw3_sq : z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ 3 * (z2 + z3 - z1) ^ 2 := by
    set a := z2 - z1
    set b := z3 - z1
    have ha : 0 ≤ a := by linarith
    have hb : 0 ≤ b := by linarith
    have hid : 3 * (z2 + z3 - z1) ^ 2 - (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) =
        2 * a ^ 2 + 2 * b ^ 2 + 6 * a * b + 4 * z1 * a + 4 * z1 * b := by
      dsimp only [a, b]; ring
    nlinarith [sq_nonneg a, sq_nonneg b]
  have hw3_cost : flipCost3 z1 z2 z3 ≤ 12 - (4 / Real.sqrt 3) * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) := by
    unfold flipCost3
    have hsqrt3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
    have hlin_nn : 0 ≤ z2 + z3 - z1 := by linarith
    have hsq_le : Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) ≤ Real.sqrt 3 * (z2 + z3 - z1) := by
      have h1 : Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) ≤ Real.sqrt (3 * (z2 + z3 - z1) ^ 2) :=
        Real.sqrt_le_sqrt hw3_sq
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3), Real.sqrt_sq hlin_nn] at h1
      exact h1
    have hdiv : Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) / Real.sqrt 3 ≤ z2 + z3 - z1 :=
      (div_le_iff₀ hsqrt3_pos).mpr (by linarith)
    have hrew : (4 / Real.sqrt 3) * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) =
        4 * (Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) / Real.sqrt 3) := by ring
    linarith
  have hw4_sq : z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 ≤ (z2 + z3 + z4 - z1) ^ 2 := by
    set a2 := z2 - z1
    set a3 := z3 - z1
    set a4 := z4 - z1
    have ha2 : 0 ≤ a2 := by linarith
    have ha3 : 0 ≤ a3 := by linarith
    have ha4 : 0 ≤ a4 := by linarith
    have hid : (z2 + z3 + z4 - z1) ^ 2 - (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2) =
        2 * z1 * (a2 + a3 + a4) + 2 * (a2 * a3 + a2 * a4 + a3 * a4) := by
      dsimp only [a2, a3, a4]; ring
    nlinarith
  have hw4_cost : flipCost4 z1 z2 z3 z4 ≤ 16 - 4 * Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2) := by
    unfold flipCost4
    have hlin_nn : 0 ≤ z2 + z3 + z4 - z1 := by linarith
    have hsq_le : Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2) ≤ z2 + z3 + z4 - z1 := by
      calc Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2)
          ≤ Real.sqrt ((z2 + z3 + z4 - z1) ^ 2) := Real.sqrt_le_sqrt hw4_sq
        _ = z2 + z3 + z4 - z1 := Real.sqrt_sq hlin_nn
    linarith
  have hw5_cost : flipCost5 z1 z2 z3 z4 z5 ≤
      20 - (12 / 5 : ℝ) * (z1 ^ 2 + z2 ^ 2 + z3 ^ 2 + z4 ^ 2 + z5 ^ 2) := by
    unfold flipCost5
    have hsq1 : z1 ^ 2 ≤ z1 := by nlinarith
    have hsq2 : z2 ^ 2 ≤ z2 := by nlinarith
    have hsq3 : z3 ^ 2 ≤ z3 := by nlinarith
    have hsq4 : z4 ^ 2 ≤ z4 := by nlinarith
    have hsq5 : z5 ^ 2 ≤ z5 := by nlinarith
    have hz1_avg : 5 * z1 ≤ z1 + z2 + z3 + z4 + z5 := by linarith
    linarith
  exact ⟨hw3_sq, hw3_cost, hw4_sq, hw4_cost, hw5_cost⟩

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
    32 - 4 * Real.sqrt 2 < 28 := by
  set Q := ∑ i : Fin 32, (Z i) ^ 2
  have hZmax_nn : 0 ≤ Zmax := (hZ0 0).trans (hZmax 0)
  have hQ_nn : 0 ≤ Q := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hQ_le_16Z : Q ≤ 16 * Zmax := by
    calc Q = ∑ i : Fin 32, Z i * Z i := Finset.sum_congr rfl fun i _ => sq _
      _ ≤ ∑ i : Fin 32, Zmax * Z i :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hZmax i) (hZ0 i)
      _ = Zmax * ∑ i : Fin 32, Z i := (Finset.mul_sum _ _ _).symm
      _ ≤ Zmax * 16 := mul_le_mul_of_nonneg_left hsum hZmax_nn
      _ = 16 * Zmax := mul_comm _ _
  have hQ_le16 : Q ≤ 16 := by nlinarith
  have hw4 : Q + 16 - 4 * Real.sqrt (Q / 8) ≤ 32 - 4 * Real.sqrt 2 := by
    set t := Real.sqrt Q
    have ht_nn : 0 ≤ t := Real.sqrt_nonneg _
    have ht_sq : t ^ 2 = Q := Real.sq_sqrt hQ_nn
    have ht_le4 : t ≤ 4 := by
      calc t = Real.sqrt Q := rfl
        _ ≤ Real.sqrt (4 ^ 2) := Real.sqrt_le_sqrt (by linarith)
        _ = 4 := Real.sqrt_sq (by norm_num)
    have hsqrt_div : 4 * Real.sqrt (Q / 8) = Real.sqrt 2 * t := by
      have h8 : (8 : ℝ) = 4 * 2 := by norm_num
      have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      have hpos2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
      have hlhs_nn : 0 ≤ 4 * Real.sqrt (Q / 8) := by positivity
      have hrhs_nn : 0 ≤ Real.sqrt 2 * t := by positivity
      have hsq_eq : (4 * Real.sqrt (Q / 8)) ^ 2 = (Real.sqrt 2 * t) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (div_nonneg hQ_nn (by norm_num)), mul_pow, hsq2, ht_sq]; ring
      nlinarith
    rw [hsqrt_div, ← ht_sq]
    have hsqrt2_le4 : Real.sqrt 2 ≤ 4 := by
      calc Real.sqrt 2 ≤ Real.sqrt (4 ^ 2) := Real.sqrt_le_sqrt (by norm_num)
        _ = 4 := Real.sqrt_sq (by norm_num)
    -- t^2 - √2 t ≤ 16 - 4 √2 ↔ (4 - t)(4 + t - √2) ≥ 0
    have hfac : (32 - 4 * Real.sqrt 2) - (t ^ 2 + 16 - Real.sqrt 2 * t) =
        (4 - t) * (4 + t - Real.sqrt 2) := by ring
    have hnn : 0 ≤ (4 - t) * (4 + t - Real.sqrt 2) := mul_nonneg (by linarith) (by linarith)
    linarith
  have hlt28 : 32 - 4 * Real.sqrt 2 < 28 := by
    have h1 : (1 : ℝ) < Real.sqrt 2 := by
      rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    linarith
  refine ⟨hQ_le_16Z, by linarith, ?_, ?_, ?_, hw4, hlt28⟩
  · intro z1 _ hz1; linarith
  · intro z1 z2 _ h12 _; linarith
  · intro z1 z2 z3 _ h12 h23; unfold flipCost3; linarith

theorem thm_4a1_sharpened_pure_q_certificate (a B q1 q2 : ℝ)
    (ha : 0 < a) (ha1 : a ≤ 1) (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hsum : q1 + q2 ≤ 16)
    (hB28 : B ≤ 28)
    (hcert : 36 - 16 * a + a * ((15 / 16 : ℝ) * (28 - B) ^ 2) ≤ B) :
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - a) * q2) ≤ B := by
  have _ : 0 ≤ q1 ∧ 0 ≤ q2 := ⟨hq1, hq2⟩
  set q1Star := (15 / 16 : ℝ) * (28 - B) ^ 2
  by_cases hq : q1Star ≤ q1
  · refine (min_le_left _ _).trans ?_
    have h28B_nn : 0 ≤ 28 - B := by linarith
    have hsq : ((28 - B) / 4) ^ 2 ≤ q1 / 15 := by
      dsimp only [q1Star] at hq; linarith
    have hrt : (28 - B) / 4 ≤ Real.sqrt (q1 / 15) := by
      calc (28 - B) / 4 = Real.sqrt (((28 - B) / 4) ^ 2) := (Real.sqrt_sq (by linarith)).symm
        _ ≤ Real.sqrt (q1 / 15) := Real.sqrt_le_sqrt hsq
    linarith
  · refine (min_le_right _ _).trans ?_
    have hq_le : q1 ≤ q1Star := le_of_not_ge hq
    have h1 : 20 + q1 + (1 - a) * q2 ≤ 20 + q1 + (1 - a) * (16 - q1) := by nlinarith
    have h2 : 20 + q1 + (1 - a) * (16 - q1) = 36 - 16 * a + a * q1 := by ring
    nlinarith

theorem thm_4a1_l5_and_ns_pure_q_bounds (q1 q2 : ℝ)
    (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hsum : q1 + q2 ≤ 16) :
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - (9 / 16 : ℝ)) * q2) ≤ B_gold_cert ∧
    32 - 4 * Real.sqrt 2 ≤ B_gold_cert ∧
    min (28 - 4 * Real.sqrt (q1 / 15)) (20 + q1 + (1 - (108 / 185 : ℝ)) * q2) ≤ B_ns_cert ∧
    32 - 4 * Real.sqrt 2 ≤ B_ns_cert := by
  have hsqrt2_lb : ∀ B : ℝ, B ≤ 32 → (32 - B) ^ 2 ≤ 32 → 32 - 4 * Real.sqrt 2 ≤ B := by
    intro B hB32 hsq
    have h4sq : (4 * Real.sqrt 2) ^ 2 = 32 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num)]; norm_num
    have hnn : 0 ≤ 32 - B := by linarith
    have hle : 32 - B ≤ 4 * Real.sqrt 2 := by nlinarith [Real.sqrt_nonneg 2]
    linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact thm_4a1_sharpened_pure_q_certificate (9 / 16) B_gold_cert q1 q2
      (by norm_num) (by norm_num) hq1 hq2 hsum (by unfold B_gold_cert; norm_num) (by unfold B_gold_cert; norm_num)
  · exact hsqrt2_lb B_gold_cert (by unfold B_gold_cert; norm_num) (by unfold B_gold_cert; norm_num)
  · exact thm_4a1_sharpened_pure_q_certificate (108 / 185) B_ns_cert q1 q2
      (by norm_num) (by norm_num) hq1 hq2 hsum (by unfold B_ns_cert; norm_num) (by unfold B_ns_cert; norm_num)
  · exact hsqrt2_lb B_ns_cert (by unfold B_ns_cert; norm_num) (by unfold B_ns_cert; norm_num)

/-! ### Group 2: Theorem 4A.3(1)–(2) (Proper Sublattice & 16+16 Sequential Projection-Fiber Floors) -/

theorem thm_4a3_proper_sublattice_floor (m : ℕ) (hm : 2 ≤ m) (G_sub G_B32 : ℝ)
    (hB : 0 < G_B32) (hsp : G_B32 ≤ G_sub) :
    (2 : ℝ) ^ (1 / 16 : ℝ) * G_B32 ≤ (m : ℝ) ^ (1 / 16 : ℝ) * G_sub := by
  have hm_r : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hrpow : (2 : ℝ) ^ (1 / 16 : ℝ) ≤ (m : ℝ) ^ (1 / 16 : ℝ) :=
    Real.rpow_le_rpow (by norm_num) hm_r (by norm_num)
  have h2pos : 0 ≤ (2 : ℝ) ^ (1 / 16 : ℝ) := Real.rpow_nonneg (by norm_num) _
  exact mul_le_mul hrpow hsp hB.le (h2pos.trans hrpow)

theorem thm_4a3_griesmer_trellis_and_seq16_floor (d_past d_fut : ℕ) (G_B16 : ℝ)
    (hpast : d_past ≤ 1) (hfut : d_fut ≤ 1) (hG : 0 < G_B16)
    (e_fut : ℝ) (hefut : 27 ≤ e_fut) :
    9 ≤ 11 - d_past - d_fut ∧
    (1 / 2 : ℝ) * G_B16 *
      ((2 : ℝ) ^ ((43 - e_fut) / 8) + (2 : ℝ) ^ (e_fut / 8)) / (2 : ℝ) ^ (43 / 16 : ℝ) =
      G_B16 * Real.cosh ((e_fut - 43 / 2) * Real.log 2 / 8) ∧
    G_B16 * Real.cosh (11 * Real.log 2 / 16) ≤
      G_B16 * Real.cosh ((e_fut - 43 / 2) * Real.log 2 / 8) := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  refine ⟨by omega, ?_, ?_⟩
  · set x := (e_fut - 43 / 2) * Real.log 2 / 8
    have hpos_rpow : (2 : ℝ) ^ (e_fut / 8) / (2 : ℝ) ^ (43 / 16 : ℝ) = Real.exp x := by
      rw [← Real.rpow_sub h2pos, Real.rpow_def_of_pos h2pos]
      congr 1; dsimp only [x]; ring
    have hneg_rpow : (2 : ℝ) ^ ((43 - e_fut) / 8) / (2 : ℝ) ^ (43 / 16 : ℝ) = Real.exp (-x) := by
      rw [← Real.rpow_sub h2pos, Real.rpow_def_of_pos h2pos]
      congr 1; dsimp only [x]; ring
    rw [Real.cosh_eq]
    have hsplit : (1 / 2 : ℝ) * G_B16 * ((2 : ℝ) ^ ((43 - e_fut) / 8) + (2 : ℝ) ^ (e_fut / 8)) /
        (2 : ℝ) ^ (43 / 16 : ℝ) =
        G_B16 * (((2 : ℝ) ^ (e_fut / 8) / (2 : ℝ) ^ (43 / 16 : ℝ) +
          (2 : ℝ) ^ ((43 - e_fut) / 8) / (2 : ℝ) ^ (43 / 16 : ℝ)) / 2) := by ring
    rw [hsplit, hpos_rpow, hneg_rpow]
  · refine mul_le_mul_of_nonneg_left ?_ hG.le
    set x1 := 11 * Real.log 2 / 16
    set x2 := (e_fut - 43 / 2) * Real.log 2 / 8
    have hx1_nn : 0 ≤ x1 := by dsimp only [x1]; positivity
    have hx12 : x1 ≤ x2 := by
      dsimp only [x1, x2]
      have h1 : (11 / 16 : ℝ) ≤ (e_fut - 43 / 2) / 8 := by linarith
      nlinarith
    -- cosh x2 - cosh x1 = (e^x2 - e^x1)(1 - e^{-(x1+x2)}) / 2 ≥ 0 for 0 ≤ x1 ≤ x2
    rw [Real.cosh_eq, Real.cosh_eq]
    have he12 : Real.exp x1 ≤ Real.exp x2 := Real.exp_le_exp.mpr hx12
    have he_inv : Real.exp (-x2) ≤ Real.exp (-x1) := Real.exp_le_exp.mpr (by linarith)
    have hprod : 1 ≤ Real.exp (x1 + x2) := Real.one_le_exp (by linarith)
    have hdiff : (Real.exp x2 + Real.exp (-x2)) - (Real.exp x1 + Real.exp (-x1)) =
        (Real.exp x2 - Real.exp x1) * (1 - Real.exp (-(x1 + x2))) := by
      have h1 : Real.exp (-x1) = Real.exp x2 * Real.exp (-(x1 + x2)) := by
        rw [← Real.exp_add]; congr 1; ring
      have h2 : Real.exp (-x2) = Real.exp x1 * Real.exp (-(x1 + x2)) := by
        rw [← Real.exp_add]; congr 1; ring
      linarith
    have hinv_le1 : Real.exp (-(x1 + x2)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    have hnn : 0 ≤ (Real.exp x2 - Real.exp x1) * (1 - Real.exp (-(x1 + x2))) :=
      mul_nonneg (by linarith) (by linarith)
    linarith

/-! ### Group 3: Theorem 4A.3(3) (Aut(L)-Symmetrization Dominance for W2 Kernels) -/

theorem aut_symmetrization_w2_dominance {M N : ℕ} (hM : 0 < M)
    (w : Fin N → ℝ) (hw : ∀ y : Fin N, 0 ≤ w y)
    (S : Fin M → Fin N → ℝ) (I E2 : ℝ)
    (hE2_eq : ∀ g : Fin M, weightedSecondMoment w (S g) = E2)
    (hpos : 0 < weightedSecondMoment w (orbitAvgKernel S)) :
    weightedSecondMoment w (orbitAvgKernel S) ≤ E2 ∧
    I ^ 2 / E2 ≤ I ^ 2 / weightedSecondMoment w (orbitAvgKernel S) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := by positivity
  -- Pointwise Cauchy-Schwarz: ((∑_g S g y) / M)^2 ≤ (∑_g (S g y)^2) / M
  have hpt : ∀ y : Fin N, (orbitAvgKernel S y) ^ 2 ≤ (∑ g : Fin M, (S g y) ^ 2) / (M : ℝ) := by
    intro y
    unfold orbitAvgKernel
    have hcs : (∑ g : Fin M, S g y) ^ 2 ≤ (M : ℝ) * ∑ g : Fin M, (S g y) ^ 2 := by
      have h0 : 0 ≤ ∑ g1 : Fin M, ∑ g2 : Fin M, (S g1 y - S g2 y) ^ 2 :=
        Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hid : ∑ g1 : Fin M, ∑ g2 : Fin M, (S g1 y - S g2 y) ^ 2 =
          2 * ((M : ℝ) * (∑ g : Fin M, (S g y) ^ 2) - (∑ g : Fin M, S g y) ^ 2) := by
        have hexp : ∀ g1 : Fin M, ∑ g2 : Fin M, (S g1 y - S g2 y) ^ 2 =
            (M : ℝ) * (S g1 y) ^ 2 - 2 * S g1 y * (∑ g2 : Fin M, S g2 y) +
            ∑ g2 : Fin M, (S g2 y) ^ 2 := fun g1 => by
          calc ∑ g2 : Fin M, (S g1 y - S g2 y) ^ 2
              = ∑ g2 : Fin M, ((S g1 y) ^ 2 - 2 * S g1 y * S g2 y + (S g2 y) ^ 2) :=
                Finset.sum_congr rfl fun g2 _ => by ring
            _ = (∑ _g2 : Fin M, (S g1 y) ^ 2) - 2 * S g1 y * (∑ g2 : Fin M, S g2 y) +
                ∑ g2 : Fin M, (S g2 y) ^ 2 := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
            _ = _ := by simp [Finset.sum_const, nsmul_eq_mul]
        rw [Finset.sum_congr rfl fun g1 _ => hexp g1, Finset.sum_add_distrib, Finset.sum_sub_distrib,
            ← Finset.mul_sum, ← Finset.sum_mul, ← Finset.mul_sum,
            Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      linarith
    rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hM_pos) hM_pos]
    nlinarith
  have hle : weightedSecondMoment w (orbitAvgKernel S) ≤ E2 := by
    unfold weightedSecondMoment
    calc ∑ y : Fin N, w y * (orbitAvgKernel S y) ^ 2
        ≤ ∑ y : Fin N, w y * ((∑ g : Fin M, (S g y) ^ 2) / (M : ℝ)) :=
          Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (hpt y) (hw y)
      _ = (∑ g : Fin M, weightedSecondMoment w (S g)) / (M : ℝ) := by
          unfold weightedSecondMoment
          rw [p4_sum_div]
          calc ∑ y : Fin N, w y * ((∑ g : Fin M, (S g y) ^ 2) / (M : ℝ))
              = ∑ y : Fin N, ∑ g : Fin M, (w y * (S g y) ^ 2) / (M : ℝ) := by
                refine Finset.sum_congr rfl fun y _ => ?_
                rw [p4_sum_div, Finset.mul_sum]
                refine Finset.sum_congr rfl fun g _ => by ring
            _ = ∑ g : Fin M, ∑ y : Fin N, (w y * (S g y) ^ 2) / (M : ℝ) := Finset.sum_comm
            _ = ∑ g : Fin M, (∑ y : Fin N, w y * (S g y) ^ 2) / (M : ℝ) :=
                Finset.sum_congr rfl fun g _ => (p4_sum_div _ _ _).symm
      _ = (∑ _g : Fin M, E2) / (M : ℝ) := by
          congr 1; exact Finset.sum_congr rfl fun g _ => hE2_eq g
      _ = E2 := by
          simp [Finset.sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ hM_pos.ne']
  exact ⟨hle, div_le_div_of_nonneg_left (sq_nonneg I) hpos hle⟩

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
      (∀ n : ℕ, 0 ≤ r.eval (n : ℝ) ∧ r.eval (n : ℝ) ≤ q.eval (n : ℝ)) := by
  have hq_ne : q ≠ 0 := by
    intro h0; rw [h0, Polynomial.eval_zero] at hq0; norm_num at hq0
  have hdeg_pos : 0 < q.degree := by
    rw [Polynomial.natDegree_pos_iff_degree_pos.symm]; omega
  -- Step 1: leadingCoeff q > 0 (otherwise q(n) → -∞ as n → +∞, contradicting hnn)
  have hlc_pos : 0 < q.leadingCoeff := by
    by_contra hle
    have hnonpos : q.leadingCoeff ≤ 0 := le_of_not_gt hle
    have htend : Filter.Tendsto q.eval Filter.atTop Filter.atBot :=
      q.tendsto_atBot_of_leadingCoeff_nonpos hdeg_pos hnonpos
    have hev : ∀ᶠ x : ℝ in Filter.atTop, q.eval x < 0 := htend.eventually_lt_atBot 0
    rcases Filter.eventually_atTop.mp hev with ⟨M, hM⟩
    obtain ⟨n, hn⟩ := exists_nat_ge M
    linarith [hM (n : ℝ) hn, hnn n]
  -- Step 2: Consider p := q.comp (-X). Its degree is 2d+1 (odd) and leadingCoeff = -lc(q) < 0,
  -- so p(x) → -∞ as x → +∞, giving some M > 0 with q(-M) < 0.
  set p : Polynomial ℝ := q.comp (-Polynomial.X)
  have hp_deg : p.natDegree = 2 * d + 1 := by
    dsimp only [p]
    rw [Polynomial.natDegree_comp, Polynomial.natDegree_neg, Polynomial.natDegree_X, mul_one, hdeg]
  have hp_deg_pos : 0 < p.degree := by
    rw [Polynomial.natDegree_pos_iff_degree_pos.symm]; omega
  have hp_lc : p.leadingCoeff = -q.leadingCoeff := by
    dsimp only [p]
    rw [Polynomial.leadingCoeff_comp (by simp [Polynomial.natDegree_X]),
        Polynomial.leadingCoeff_neg, Polynomial.leadingCoeff_X, hdeg]
    have hodd : (-1 : ℝ) ^ (2 * d + 1) = -1 := by
      rw [pow_succ, pow_mul]; norm_num
    rw [hodd]; ring
  have hp_tend : Filter.Tendsto p.eval Filter.atTop Filter.atBot :=
    p.tendsto_atBot_of_leadingCoeff_nonpos hp_deg_pos (by linarith)
  have hev_neg : ∀ᶠ x : ℝ in Filter.atTop, p.eval x < 0 := hp_tend.eventually_lt_atBot 0
  rcases Filter.eventually_atTop.mp hev_neg with ⟨M₀, hM₀⟩
  set M := max M₀ 1
  have hM_pos : 0 < M := lt_of_lt_of_le zero_lt_one (le_max_right _ _)
  have hq_negM : q.eval (-M) < 0 := by
    have hpM := hM₀ M (le_max_left _ _)
    simpa [p, Polynomial.eval_comp, Polynomial.eval_neg, Polynomial.eval_X] using hpM
  -- Step 3: Intermediate Value Theorem on [-M, 0] yields a strictly negative root r₀ < 0
  have h0_mem : (0 : ℝ) ∈ Set.Icc (q.eval (-M)) (q.eval 0) := ⟨hq_negM.le, by linarith⟩
  have hivt := intermediate_value_Icc (by linarith : -M ≤ (0 : ℝ)) (Polynomial.continuous q).continuousOn h0_mem
  rcases hivt with ⟨r₀, hr₀_mem, hr₀_root⟩
  dsimp only at hr₀_root
  have hr₀_ne0 : r₀ ≠ 0 := by
    intro h0; rw [h0, hq0] at hr₀_root; norm_num at hr₀_root
  have hr₀_neg : r₀ < 0 := lt_of_le_of_ne hr₀_mem.2 hr₀_ne0
  -- Step 4: Factor q = (X - C r₀) * r₁ = (1 + C α * X) * r with α = -1 / r₀ > 0
  have hdvd : Polynomial.X - Polynomial.C r₀ ∣ q :=
    Polynomial.dvd_iff_isRoot.mpr hr₀_root
  rcases hdvd with ⟨r₁, hr₁⟩
  set α : ℝ := -1 / r₀
  have hα_pos : 0 < α := div_pos_of_neg_of_neg (by norm_num) hr₀_neg
  set r : Polynomial ℝ := Polynomial.C (-r₀) * r₁
  have hlin_fac : Polynomial.X - Polynomial.C r₀ =
      (1 + Polynomial.C α * Polynomial.X) * Polynomial.C (-r₀) := by
    have hmul : Polynomial.C α * Polynomial.C (-r₀) = (1 : Polynomial ℝ) := by
      rw [← map_mul]; dsimp only [α]
      have : -1 / r₀ * -r₀ = 1 := by field_simp [hr₀_ne0]
      rw [this, map_one]
    calc Polynomial.X - Polynomial.C r₀
        = Polynomial.C (-r₀) + (Polynomial.C α * Polynomial.C (-r₀)) * Polynomial.X := by
          rw [hmul, one_mul, map_neg]; ring
      _ = (1 + Polynomial.C α * Polynomial.X) * Polynomial.C (-r₀) := by ring
  have hq_fac : q = (1 + Polynomial.C α * Polynomial.X) * r := by
    dsimp only [r]
    rw [hr₁, hlin_fac, mul_assoc]
  have hr0 : r.eval 0 = 1 := by
    have hev0 := congrArg (fun f : Polynomial ℝ => f.eval 0) hq_fac
    simp only [hq0, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_one,
      Polynomial.eval_C, Polynomial.eval_X, mul_zero, add_zero, one_mul] at hev0
    exact hev0.symm
  have hr_ne : r ≠ 0 := by
    intro h0; rw [h0, Polynomial.eval_zero] at hr0; norm_num at hr0
  have hlin_deg : (1 + Polynomial.C α * Polynomial.X).natDegree = 1 := by
    have hdeg1 : (Polynomial.C α * Polynomial.X).natDegree = 1 := by
      rw [Polynomial.natDegree_C_mul hα_pos.ne', Polynomial.natDegree_X]
    rw [add_comm, Polynomial.natDegree_add_eq_left_of_natDegree_lt]
    · exact hdeg1
    · rw [Polynomial.natDegree_one, hdeg1]; omega
  have hlin_ne : (1 + Polynomial.C α * Polynomial.X) ≠ 0 := by
    intro h0; rw [h0, Polynomial.natDegree_zero] at hlin_deg; omega
  have hr_deg : r.natDegree = 2 * d := by
    have hmul_deg := Polynomial.natDegree_mul hlin_ne hr_ne
    rw [← hq_fac, hdeg, hlin_deg] at hmul_deg
    omega
  refine ⟨α, r, hα_pos, hr_deg, hr0, hq_fac, ?_⟩
  intro n
  have hevn := congrArg (fun f : Polynomial ℝ => f.eval (n : ℝ)) hq_fac
  simp only [Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_one,
    Polynomial.eval_C, Polynomial.eval_X] at hevn
  have hfac_ge1 : (1 : ℝ) ≤ 1 + α * (n : ℝ) := by
    have : 0 ≤ α * (n : ℝ) := mul_nonneg hα_pos.le (Nat.cast_nonneg n)
    linarith
  have hrn_nn : 0 ≤ r.eval (n : ℝ) := by
    have hqn := hnn n
    rw [hevn] at hqn
    nlinarith
  have hrn_le : r.eval (n : ℝ) ≤ q.eval (n : ℝ) := by
    rw [hevn]; nlinarith
  exact ⟨hrn_nn, hrn_le⟩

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
        (∑ i : Fin K, p i * (1 - r.eval (cnt i : ℝ))) := by
  rcases markov_krein_odd_moment_collapse q 1 (by omega) hq0 hnn with
    ⟨_, r, _, hr_deg, hr0, _, hr_bounds⟩
  refine ⟨r, hr_deg, hr0, fun n => (hr_bounds n).1, ?_⟩
  refine Finset.sum_le_sum fun i _ => ?_
  exact mul_le_mul_of_nonneg_left (by linarith [(hr_bounds (cnt i)).2]) (hp i)
